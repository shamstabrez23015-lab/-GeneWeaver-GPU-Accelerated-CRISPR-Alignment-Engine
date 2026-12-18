"""GeneWeaver end-to-end execution pipeline integrating Dask, CPU/GPU alignment, and scoring."""

from __future__ import annotations

import copy
import importlib
import inspect
import logging
import os
from typing import Any, Callable, Optional

from Bio import SeqIO

try:
    from src.alignment_report import flatten_alignment_results, summarize_alignment_results
    from src.benchmark_comparison import compare_alignment_performance
    from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from src.cpu_alignment import find_off_targets, find_off_targets_in_records, validate_dna_sequence
    from src.dask_processing import execute_distributed_sequence_alignment
    from src.dask_scheduler import DaskSchedulerManager
    from src.gpu_environment import get_gpu_info
    from src.memory_audit import estimate_alignment_memory
    from src.system_report import generate_system_report
except (ImportError, ModuleNotFoundError):
    from alignment_report import flatten_alignment_results, summarize_alignment_results
    from benchmark_comparison import compare_alignment_performance
    from config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from cpu_alignment import find_off_targets, find_off_targets_in_records, validate_dna_sequence
    from dask_processing import execute_distributed_sequence_alignment
    from dask_scheduler import DaskSchedulerManager
    from gpu_environment import get_gpu_info
    from memory_audit import estimate_alignment_memory
    from system_report import generate_system_report

# Optional teammate modules (available after branch integration)
try:
    from src.genomic_parser import parse_fasta as _external_parse_fasta
except (ImportError, ModuleNotFoundError):
    _external_parse_fasta = None

try:
    from src.cuda_alignment import find_off_targets_gpu_chunked, is_cuda_available
except (ImportError, ModuleNotFoundError):
    find_off_targets_gpu_chunked = None
    is_cuda_available = None

try:
    from src.cuda_diagnostics import get_cuda_diagnostics
except (ImportError, ModuleNotFoundError):
    get_cuda_diagnostics = None

logger = logging.getLogger(__name__)

_SCORING_MODULE_CANDIDATES = (
    "src.scoring",
    "scoring",
    "src.biological_scoring",
    "biological_scoring",
    "src.off_target_scoring",
    "off_target_scoring",
    "src.crispr_scoring",
    "crispr_scoring",
)
_SCORE_FUNC_NAMES = (
    "score_off_targets",
    "score_alignment_matches",
    "score_matches",
    "score_results",
    "compute_off_target_scores",
)
_RANK_FUNC_NAMES = (
    "rank_off_targets",
    "rank_alignment_matches",
    "rank_matches",
    "rank_results",
)


def parse_fasta_records(fasta_path: str) -> list[dict[str, Any]]:
    """Parse a FASTA file into ordered record dictionaries.

    Delegates to ``src.genomic_parser.parse_fasta`` when available on the
    branch, or parses with BioPython ``SeqIO`` and ``validate_dna_sequence``
    preserving the exact same record dictionary contract and error semantics.
    """
    if _external_parse_fasta is not None:
        return _external_parse_fasta(fasta_path)

    if not isinstance(fasta_path, str) or not fasta_path.strip():
        raise FileNotFoundError(f"Invalid FASTA file path: {fasta_path!r}.")
    if not os.path.isfile(fasta_path):
        raise FileNotFoundError(f"FASTA file not found: '{fasta_path}'.")

    records: list[dict[str, Any]] = []
    with open(fasta_path, "r", encoding="utf-8") as handle:
        for seq_record in SeqIO.parse(handle, "fasta"):
            cleaned_seq = validate_dna_sequence(str(seq_record.seq))
            if not cleaned_seq:
                raise ValueError(
                    f"Invalid DNA sequence in record '{seq_record.id}': "
                    "DNA sequence is empty after cleaning."
                )
            records.append({
                "record_id": seq_record.id,
                "description": seq_record.description,
                "sequence": cleaned_seq,
            })

    if not records:
        raise ValueError(
            f"No FASTA records found in file: '{fasta_path}'. "
            "The file may be empty or malformed."
        )

    return records


def _collect_gpu_diagnostics() -> dict[str, Any]:
    """Retrieve CUDA diagnostics using cuda_diagnostics when present, else gpu_environment."""
    if get_cuda_diagnostics is not None:
        return get_cuda_diagnostics()

    env_info = get_gpu_info()
    return {
        "available": bool(env_info.get("available", False)),
        "device_name": env_info.get("device_name"),
        "free_bytes": None,
        "total_bytes": None,
        "used_bytes": None,
        "message": str(env_info.get("message", "CUDA diagnostics unavailable.")),
    }


def _discover_scoring_callables(
    scoring_function: Optional[Callable[..., Any]],
    ranking_function: Optional[Callable[..., Any]],
) -> tuple[Optional[Callable[..., Any]], Optional[Callable[..., Any]], Optional[str]]:
    """Locate scoring and ranking functions from explicit args or installed modules."""
    if scoring_function is not None and not callable(scoring_function):
        raise ValueError("scoring_function must be callable when provided.")
    if ranking_function is not None and not callable(ranking_function):
        raise ValueError("ranking_function must be callable when provided.")

    if scoring_function is not None or ranking_function is not None:
        source_name = getattr(
            scoring_function or ranking_function, "__module__", "custom_callable"
        )
        return scoring_function, ranking_function, source_name

    for mod_name in _SCORING_MODULE_CANDIDATES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue

        found_score = None
        for attr in _SCORE_FUNC_NAMES:
            cand = getattr(mod, attr, None)
            if callable(cand):
                found_score = cand
                break

        found_rank = None
        for attr in _RANK_FUNC_NAMES:
            cand = getattr(mod, attr, None)
            if callable(cand):
                found_rank = cand
                break

        if found_score is not None or found_rank is not None:
            return found_score, found_rank, mod_name

    return None, None, None


def _invoke_scoring_callable(
    func: Callable[..., Any],
    records_results: list[dict[str, Any]],
    guide_sequence: str,
) -> Any:
    """Invoke a scoring or ranking callable without altering input record formats."""
    payload = copy.deepcopy(records_results)
    try:
        sig = inspect.signature(func)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)
        ]
        accepts_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        params = []
        accepts_varargs = True

    if accepts_varargs or len(params) >= 2:
        try:
            return func(payload, guide_sequence)
        except TypeError:
            return func(payload)
    return func(payload)


def _run_scoring_integration(
    alignment_results: list[dict[str, Any]],
    guide_sequence: str,
    alignment_status: str,
    partial_failure: bool,
    enable_scoring: bool,
    scoring_function: Optional[Callable[..., Any]],
    ranking_function: Optional[Callable[..., Any]],
) -> dict[str, Any]:
    """Connect collected alignment results to biological scoring & ranking if available."""
    score_fn, rank_fn, source_module = _discover_scoring_callables(
        scoring_function, ranking_function
    )

    if not enable_scoring:
        return {
            "available": score_fn is not None or rank_fn is not None,
            "executed": False,
            "scored_results": None,
            "ranked_results": None,
            "module": source_module,
            "partial_input": partial_failure,
            "message": "Biological scoring disabled by caller.",
        }

    if alignment_status == "Failed":
        return {
            "available": score_fn is not None or rank_fn is not None,
            "executed": False,
            "scored_results": None,
            "ranked_results": None,
            "module": source_module,
            "partial_input": True,
            "message": "Biological scoring skipped because alignment execution failed.",
        }

    if score_fn is None and rank_fn is None:
        return {
            "available": False,
            "executed": False,
            "scored_results": None,
            "ranked_results": None,
            "module": None,
            "partial_input": partial_failure,
            "message": (
                "Biological scoring module is unavailable in this environment; "
                "scoring skipped."
            ),
        }

    try:
        scored_results = (
            _invoke_scoring_callable(score_fn, alignment_results, guide_sequence)
            if score_fn is not None
            else None
        )

        if rank_fn is not None:
            rank_input = scored_results if scored_results is not None else alignment_results
            ranked_results = _invoke_scoring_callable(
                rank_fn, rank_input, guide_sequence
            )
        else:
            ranked_results = None

        msg = "Biological scoring completed successfully."
        if partial_failure:
            msg = (
                "Biological scoring ran on partial alignment results because one or "
                "more distributed tasks failed."
            )

        return {
            "available": True,
            "executed": True,
            "scored_results": scored_results,
            "ranked_results": ranked_results,
            "module": source_module,
            "partial_input": partial_failure,
            "message": msg,
        }
    except Exception as err:
        logger.warning("Biological scoring integration failed: %s", err)
        return {
            "available": True,
            "executed": False,
            "scored_results": None,
            "ranked_results": None,
            "module": source_module,
            "partial_input": partial_failure,
            "message": f"Biological scoring failed: {err}.",
        }


def run_geneweaver_pipeline(
    fasta_path: str,
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    use_gpu: bool = True,
    use_dask: bool = True,
    dask_config: Optional[DaskSchedulerConfig | dict[str, Any]] = None,
    scheduler: Optional[DaskSchedulerManager] = None,
    max_retries: int = 0,
    recover_with_cpu: bool = False,
    fail_on_error: bool = False,
    enable_scoring: bool = True,
    scoring_function: Optional[Callable[..., Any]] = None,
    ranking_function: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """Execute the end-to-end GeneWeaver CRISPR alignment, Dask, and scoring pipeline.

    Orchestrates:
        1. Input parameter and guide DNA sequence validation.
        2. FASTA file parsing (via ``genomic_parser`` when present, else BioPython).
        3. Distributed Dask sequence partitioning/execution with CPU fallback (when
           ``use_dask=True``) or direct sequential CPU alignment (when ``use_dask=False``).
        4. CUDA diagnostics and optional chunked GPU alignment when available.
        5. Memory audit estimation.
        6. CPU vs GPU benchmark comparison (only when GPU execution succeeded).
        7. Optional biological scoring and off-target ranking integration.
        8. Consolidated system report generation.

    Never fabricates alignment, GPU, or scoring results when modules or hardware
    are unavailable or when distributed tasks fail.
    """
    # -------------------------------------------------------------------------
    # 1. Parameter & Guide Validation
    # -------------------------------------------------------------------------
    if isinstance(max_mismatches, bool) or not isinstance(max_mismatches, int) or max_mismatches < 0:
        raise ValueError(f"max_mismatches must be non-negative, got {max_mismatches}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    # Pre-validate scoring callables before running work
    _discover_scoring_callables(scoring_function, ranking_function)

    # -------------------------------------------------------------------------
    # 2. FASTA Parsing
    # -------------------------------------------------------------------------
    records = parse_fasta_records(fasta_path)

    # -------------------------------------------------------------------------
    # 3. Sequence Alignment (Dask Distributed with CPU Fallback, or Sequential CPU)
    # -------------------------------------------------------------------------
    status_parts: list[str] = []
    distributed_outcome: Optional[dict[str, Any]] = None

    if use_dask:
        distributed_outcome = execute_distributed_sequence_alignment(
            sequences_or_records=records,
            guide_sequence=cleaned_guide,
            max_mismatches=max_mismatches,
            chunk_size=chunk_size,
            config=dask_config,
            scheduler=scheduler,
            fail_on_error=fail_on_error,
            max_retries=max_retries,
            recover_with_cpu=recover_with_cpu,
        )
        cpu_results = distributed_outcome["records"]
        flattened_results = distributed_outcome["flattened_matches"]
        alignment_summary = distributed_outcome["summary"]
        alignment_status = distributed_outcome["status"]
        is_complete = distributed_outcome["is_complete"]
        partial_failure = distributed_outcome["partial_failure"]
        status_parts.append(
            f"Distributed alignment ({distributed_outcome['execution_mode']}): "
            f"{distributed_outcome['message']}"
        )
    else:
        cpu_results = find_off_targets_in_records(
            records=records,
            guide_sequence=cleaned_guide,
            max_mismatches=max_mismatches,
        )
        flattened_results = flatten_alignment_results(cpu_results)
        alignment_summary = summarize_alignment_results(cpu_results)
        alignment_status = "Completed"
        is_complete = True
        partial_failure = False
        status_parts.append("Sequential CPU alignment completed.")

    # -------------------------------------------------------------------------
    # 4. CUDA Diagnostics & Availability
    # -------------------------------------------------------------------------
    gpu_diagnostics = _collect_gpu_diagnostics()
    cuda_callable_ready = (
        find_off_targets_gpu_chunked is not None and is_cuda_available is not None
    )
    cuda_is_supported = (
        cuda_callable_ready
        and bool(gpu_diagnostics.get("available", False))
        and bool(is_cuda_available())
    )

    # -------------------------------------------------------------------------
    # 5. Optional GPU Chunked Alignment
    # -------------------------------------------------------------------------
    gpu_results = None
    gpu_execution_succeeded = False

    if not use_gpu:
        status_parts.append("GPU execution skipped by user request.")
    elif not cuda_callable_ready:
        status_parts.append(
            "GPU alignment module is unavailable in this branch; GPU execution skipped."
        )
    elif not cuda_is_supported:
        status_parts.append(
            f"GPU execution unavailable: {gpu_diagnostics.get('message', 'No compatible CUDA GPU detected')}."
        )
    else:
        try:
            gpu_results = []
            for record in records:
                matches = find_off_targets_gpu_chunked(
                    genome_sequence=record["sequence"],
                    guide_sequence=cleaned_guide,
                    max_mismatches=max_mismatches,
                    chunk_size=chunk_size,
                )
                gpu_results.append({
                    "record_id": record["record_id"],
                    "matches": matches,
                })
            gpu_execution_succeeded = True
            status_parts.append("GPU alignment completed successfully.")
        except Exception as err:
            logger.warning("GPU execution error: %s", err)
            gpu_results = None
            gpu_execution_succeeded = False
            status_parts.append(f"GPU execution failed ({err}); fell back to CPU results.")

    # -------------------------------------------------------------------------
    # 6. Memory Audit Estimation
    # -------------------------------------------------------------------------
    combined_sequence = "".join(r["sequence"] for r in records)
    memory_estimate = estimate_alignment_memory(
        genome_sequence=combined_sequence,
        guide_sequence=cleaned_guide,
        chunk_size=chunk_size,
        bytes_per_base=1,
    )

    # -------------------------------------------------------------------------
    # 7. CPU vs GPU Benchmark Comparison
    # -------------------------------------------------------------------------
    benchmark_results = None
    if gpu_execution_succeeded and len(combined_sequence) > 0:
        try:
            def _cpu_bench_fn(genome: str, guide: str, mismatches: int) -> list:
                return find_off_targets(genome, guide, mismatches)

            def _gpu_bench_fn(genome: str, guide: str, mismatches: int) -> list:
                return find_off_targets_gpu_chunked(
                    genome, guide, mismatches, chunk_size=chunk_size
                )

            benchmark_results = compare_alignment_performance(
                genome_sequence=combined_sequence,
                guide_sequence=cleaned_guide,
                cpu_function=_cpu_bench_fn,
                gpu_function=_gpu_bench_fn,
                max_mismatches=max_mismatches,
                repeats=3,
            )
            status_parts.append(
                f"Benchmark speedup: {benchmark_results.get('speedup', 'N/A')}x."
            )
        except Exception as err:
            logger.warning("Benchmark comparison failed: %s", err)
            benchmark_results = None
            status_parts.append(f"Benchmark comparison skipped due to error: {err}.")
    else:
        status_parts.append(
            "Benchmark comparison skipped (GPU alignment was not performed)."
        )

    # -------------------------------------------------------------------------
    # 8. Biological Scoring & Off-Target Ranking Integration
    # -------------------------------------------------------------------------
    scoring_results = _run_scoring_integration(
        alignment_results=cpu_results,
        guide_sequence=cleaned_guide,
        alignment_status=alignment_status,
        partial_failure=partial_failure,
        enable_scoring=enable_scoring,
        scoring_function=scoring_function,
        ranking_function=ranking_function,
    )
    status_parts.append(scoring_results["message"])

    # -------------------------------------------------------------------------
    # 9. Consolidated System Report
    # -------------------------------------------------------------------------
    system_report = generate_system_report(
        benchmark_results=benchmark_results,
        memory_estimate=memory_estimate,
        gpu_diagnostics=gpu_diagnostics,
        distributed_results=distributed_outcome,
    )

    overall_status = alignment_status

    return {
        "records": records,
        "parsed_records": records,
        "cpu_results": cpu_results,
        "cpu_alignment_results": cpu_results,
        "distributed_results": distributed_outcome,
        "gpu_results": gpu_results,
        "gpu_alignment_results": gpu_results,
        "flattened_results": flattened_results,
        "alignment_summary": alignment_summary,
        "scoring_results": scoring_results,
        "benchmark_results": benchmark_results,
        "memory_estimate": memory_estimate,
        "gpu_diagnostics": gpu_diagnostics,
        "system_report": system_report,
        "consolidated_system_report": system_report,
        "status": overall_status,
        "pipeline_status": overall_status,
        "overall_pipeline_status": overall_status,
        "is_complete": is_complete,
        "message": " ".join(status_parts),
    }
