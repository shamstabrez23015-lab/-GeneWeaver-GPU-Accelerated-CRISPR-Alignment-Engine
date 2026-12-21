"""GeneWeaver end-to-end execution pipeline integrating Dask, CPU/GPU alignment, and scoring."""

from __future__ import annotations

import copy
import importlib
import inspect
import logging
import os
import time
from typing import Any, Callable, Optional

from Bio import SeqIO

try:
    from src.alignment_report import flatten_alignment_results, summarize_alignment_results
    from src.benchmark_comparison import compare_alignment_performance
    from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from src.cpu_alignment import find_off_targets, find_off_targets_in_records, validate_dna_sequence
    from src.dask_processing import (
        execute_distributed_cuda_alignment,
        execute_distributed_sequence_alignment,
        partition_workload_for_dask,
        select_execution_mode,
    )
    from src.dask_scheduler import DaskSchedulerManager
    from src.gpu_environment import get_gpu_info
    from src.memory_audit import estimate_records_memory, recommend_chunk_size_for_vram
    from src.system_report import generate_system_report
except (ImportError, ModuleNotFoundError):
    from alignment_report import flatten_alignment_results, summarize_alignment_results
    from benchmark_comparison import compare_alignment_performance
    from config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from cpu_alignment import find_off_targets, find_off_targets_in_records, validate_dna_sequence
    from dask_processing import (
        execute_distributed_cuda_alignment,
        execute_distributed_sequence_alignment,
        partition_workload_for_dask,
        select_execution_mode,
    )
    from dask_scheduler import DaskSchedulerManager
    from gpu_environment import get_gpu_info
    from memory_audit import estimate_records_memory, recommend_chunk_size_for_vram
    from system_report import generate_system_report

# Optional teammate modules (available after branch integration)
try:
    from src.genomic_parser import parse_fasta as _external_parse_fasta
except (ImportError, ModuleNotFoundError):
    _external_parse_fasta = None

try:
    from src.cuda_alignment import (
        find_off_targets_gpu,
        find_off_targets_gpu_chunked,
        is_cuda_available,
    )
except (ImportError, ModuleNotFoundError):
    find_off_targets_gpu = None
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


def _resolve_pipeline_gpu_aligner(
    gpu_aligner: Optional[Callable[..., Any]],
    chunk_size: int,
) -> Optional[Callable[[str, str, int], list[Any]]]:
    """Resolve a chunk-compatible GPU aligner from args or module globals."""
    if gpu_aligner is not None:
        if not callable(gpu_aligner):
            raise ValueError("gpu_aligner must be callable when provided.")
        return gpu_aligner
    if find_off_targets_gpu is not None:
        return find_off_targets_gpu
    if find_off_targets_gpu_chunked is not None:
        def _chunked_gpu_wrapper(genome: str, guide: str, max_mm: int) -> list[Any]:
            return find_off_targets_gpu_chunked(
                genome_sequence=genome,
                guide_sequence=guide,
                max_mismatches=max_mm,
                chunk_size=chunk_size,
            )

        return _chunked_gpu_wrapper
    return None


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
    execution_mode: str = "auto",
    gpu_aligner: Optional[Callable[..., Any]] = None,
    allow_cpu_fallback: bool = True,
) -> dict[str, Any]:
    """Execute the end-to-end GeneWeaver CRISPR alignment, Dask, CUDA, and scoring pipeline.

    Orchestrates:
        1. Input parameter, execution mode, and guide DNA sequence validation.
        2. FASTA file parsing (via ``genomic_parser`` when present, else BioPython).
        3. Execution mode selection (CUDA when compatible GPU + module are available,
           or CPU fallback with explicit reporting of fallback reasons).
        4. Sequence alignment via Dask distributed chunks (CPU or CUDA) or sequential
           CPU/GPU execution.
        5. Memory audit estimation.
        6. CPU vs GPU benchmark comparison (only when GPU execution succeeded).
        7. Optional biological scoring and off-target ranking integration.
        8. Actual pipeline performance monitoring metrics and consolidated system report.

    Never fabricates alignment, GPU, performance, or scoring results when modules,
    hardware, or distributed tasks are unavailable or fail.
    """
    pipeline_start = time.perf_counter()

    # -------------------------------------------------------------------------
    # 1. Parameter & Guide Validation
    # -------------------------------------------------------------------------
    if isinstance(max_mismatches, bool) or not isinstance(max_mismatches, int) or max_mismatches < 0:
        raise ValueError(f"max_mismatches must be non-negative, got {max_mismatches}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    if not isinstance(allow_cpu_fallback, bool):
        raise ValueError(f"allow_cpu_fallback must be a bool, got {type(allow_cpu_fallback).__name__}.")

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    # Pre-validate scoring callables and execution mode before parsing/execution
    _discover_scoring_callables(scoring_function, ranking_function)
    resolved_gpu_aligner = _resolve_pipeline_gpu_aligner(gpu_aligner, chunk_size)

    # -------------------------------------------------------------------------
    # 2. FASTA Parsing
    # -------------------------------------------------------------------------
    records = parse_fasta_records(fasta_path)

    # -------------------------------------------------------------------------
    # 3. CUDA Diagnostics & Execution Mode Selection
    # -------------------------------------------------------------------------
    try:
        gpu_diagnostics = _collect_gpu_diagnostics()
    except Exception as err:
        gpu_diagnostics = {
            "available": False,
            "device_name": None,
            "free_bytes": None,
            "total_bytes": None,
            "used_bytes": None,
            "message": f"CUDA diagnostics check failed: {err}",
        }

    mode_selection = select_execution_mode(
        use_gpu=use_gpu,
        execution_mode=execution_mode,
        gpu_aligner=resolved_gpu_aligner,
        gpu_diagnostics=gpu_diagnostics,
        cuda_available_check=is_cuda_available,
    )

    requested_mode = mode_selection["requested_mode"]
    selected_mode = mode_selection["selected_mode"]
    fallback_occurred = mode_selection["fallback_occurred"]
    fallback_reason = mode_selection["fallback_reason"]

    if requested_mode == "cuda" and selected_mode != "cuda" and not allow_cpu_fallback:
        raise RuntimeError(fallback_reason or "CUDA execution requested but unavailable.")

    # Compute memory estimate without concatenating full genome sequences
    available_vram = gpu_diagnostics.get("free_bytes") if isinstance(gpu_diagnostics, dict) else None
    vram_guidance = recommend_chunk_size_for_vram(
        guide_length=len(cleaned_guide),
        requested_chunk_size=chunk_size,
        available_vram_bytes=available_vram,
        bytes_per_base=1,
    )
    effective_chunk_size = (
        vram_guidance["recommended_chunk_size"] if selected_mode == "cuda" else chunk_size
    )
    memory_estimate = estimate_records_memory(
        records=records,
        guide_sequence=cleaned_guide,
        chunk_size=effective_chunk_size,
        bytes_per_base=1,
        available_vram_bytes=available_vram,
    )

    # -------------------------------------------------------------------------
    # 4. Sequence Alignment Execution (Dask Distributed or Sequential, CUDA or CPU)
    # -------------------------------------------------------------------------
    status_parts: list[str] = [mode_selection["reason"]]
    if selected_mode == "cuda" and vram_guidance["adjusted_for_vram"]:
        status_parts.append(
            f"Adjusted GPU chunk_size from {chunk_size} to {effective_chunk_size} to fit VRAM budget."
        )

    distributed_outcome: Optional[dict[str, Any]] = None
    cpu_results: Optional[list[dict[str, Any]]] = None
    gpu_results: Optional[list[dict[str, Any]]] = None
    gpu_execution_succeeded = False
    cpu_duration_seconds: Optional[float] = None
    gpu_duration_seconds: Optional[float] = None
    processed_chunks = 0
    total_chunks = 0

    alignment_stage_start = time.perf_counter()

    if use_dask:
        if selected_mode == "cuda":
            distributed_outcome = execute_distributed_cuda_alignment(
                sequences_or_records=records,
                guide_sequence=cleaned_guide,
                max_mismatches=max_mismatches,
                chunk_size=effective_chunk_size,
                config=dask_config,
                scheduler=scheduler,
                gpu_aligner=resolved_gpu_aligner,
                gpu_diagnostics=gpu_diagnostics,
                cuda_available_check=is_cuda_available,
                use_gpu=use_gpu,
                execution_mode=execution_mode,
                allow_cpu_fallback=allow_cpu_fallback,
                max_retries=max_retries,
                fail_on_error=fail_on_error,
                balance_workload=True,
            )
            selected_mode = distributed_outcome["alignment_mode"]
            if distributed_outcome.get("fallback_occurred"):
                fallback_occurred = True
                fallback_reason = distributed_outcome.get("fallback_reason")
                if fallback_reason and fallback_reason not in status_parts:
                    status_parts.append(fallback_reason)

            if selected_mode == "cuda":
                gpu_results = distributed_outcome["records"]
                gpu_execution_succeeded = distributed_outcome["status"] != "Failed"
                gpu_duration_seconds = distributed_outcome.get("gpu_duration_seconds")
                alignment_results = gpu_results
            else:
                cpu_results = distributed_outcome["records"]
                cpu_duration_seconds = distributed_outcome.get("cpu_duration_seconds")
                alignment_results = cpu_results
        else:
            distributed_outcome = execute_distributed_sequence_alignment(
                sequences_or_records=records,
                guide_sequence=cleaned_guide,
                max_mismatches=max_mismatches,
                chunk_size=effective_chunk_size,
                config=dask_config,
                scheduler=scheduler,
                fail_on_error=fail_on_error,
                max_retries=max_retries,
                recover_with_cpu=recover_with_cpu,
            )
            cpu_results = distributed_outcome["records"]
            cpu_duration_seconds = distributed_outcome.get("processing_duration_seconds")
            alignment_results = cpu_results

        flattened_results = distributed_outcome["flattened_matches"]
        alignment_summary = distributed_outcome["summary"]
        alignment_status = distributed_outcome["status"]
        is_complete = distributed_outcome["is_complete"]
        partial_failure = distributed_outcome["partial_failure"]
        processed_chunks = int(distributed_outcome.get("processed_chunks", distributed_outcome.get("completed_tasks", 0)))
        total_chunks = int(distributed_outcome.get("chunk_count", 0))
        task_completion = dict(distributed_outcome.get("task_completion", {}))
        distributed_mode_label = distributed_outcome["execution_mode"]
        worker_status_snapshot = distributed_outcome.get("worker_monitoring")
        released_chunk_buffers = int(distributed_outcome.get("released_chunk_buffers", 0))
        status_parts.append(
            f"Distributed alignment ({distributed_outcome['execution_mode']}, {selected_mode}): "
            f"{distributed_outcome['message']}"
        )
    else:
        planned_chunks = partition_workload_for_dask(
            inputs=records,
            chunk_size=effective_chunk_size,
            guide_length=len(cleaned_guide),
        )
        total_chunks = len(planned_chunks)
        del planned_chunks
        distributed_mode_label = "sequential"
        worker_status_snapshot = None
        released_chunk_buffers = 0

        if selected_mode == "cuda":
            gpu_start = time.perf_counter()
            try:
                gpu_results = []
                for record in records:
                    if find_off_targets_gpu_chunked is not None:
                        matches = find_off_targets_gpu_chunked(
                            genome_sequence=record["sequence"],
                            guide_sequence=cleaned_guide,
                            max_mismatches=max_mismatches,
                            chunk_size=effective_chunk_size,
                        )
                    elif resolved_gpu_aligner is not None:
                        matches = resolved_gpu_aligner(
                            record["sequence"],
                            cleaned_guide,
                            max_mismatches,
                        )
                    else:
                        raise RuntimeError("No CUDA alignment function available.")
                    gpu_results.append({
                        "record_id": record["record_id"],
                        "matches": matches,
                    })
                gpu_duration_seconds = time.perf_counter() - gpu_start
                gpu_execution_succeeded = True
                alignment_results = gpu_results
                processed_chunks = total_chunks
                status_parts.append("Sequential CUDA alignment completed successfully.")
            except Exception as err:
                logger.warning("CUDA alignment failed (%s); checking CPU fallback.", err)
                gpu_results = None
                gpu_duration_seconds = None
                gpu_execution_succeeded = False
                if not allow_cpu_fallback:
                    raise
                fallback_occurred = True
                fallback_reason = f"CUDA execution failed ({err}); fell back to CPU alignment."
                selected_mode = "cpu"
                status_parts.append(fallback_reason)

        if selected_mode == "cpu":
            cpu_start = time.perf_counter()
            cpu_results = find_off_targets_in_records(
                records=records,
                guide_sequence=cleaned_guide,
                max_mismatches=max_mismatches,
            )
            cpu_duration_seconds = time.perf_counter() - cpu_start
            alignment_results = cpu_results
            processed_chunks = total_chunks
            status_parts.append("Sequential CPU alignment completed.")

        flattened_results = flatten_alignment_results(alignment_results)
        alignment_summary = summarize_alignment_results(alignment_results)
        alignment_status = "Completed"
        is_complete = True
        partial_failure = False
        task_completion = {
            "total_tasks": total_chunks,
            "completed_tasks": processed_chunks,
            "recovered_tasks": 0,
            "failed_tasks": 0,
            "missing_tasks": 0,
            "completion_rate": 1.0,
            "is_complete": True,
            "status": "Completed",
        }

    alignment_duration_seconds = time.perf_counter() - alignment_stage_start

    # -------------------------------------------------------------------------
    # 5. CPU vs GPU Benchmark Comparison (only when GPU actually executed)
    # -------------------------------------------------------------------------
    benchmark_results = None
    if gpu_execution_succeeded and memory_estimate["genome_length"] > 0:
        try:
            def _cpu_bench_fn(genome: str, guide: str, mismatches: int) -> list:
                return find_off_targets(genome, guide, mismatches)

            bench_gpu_fn = (
                (lambda genome, guide, mismatches: find_off_targets_gpu_chunked(
                    genome, guide, mismatches, chunk_size=effective_chunk_size
                ))
                if find_off_targets_gpu_chunked is not None
                else resolved_gpu_aligner
            )
            bench_sequence = (
                records[0]["sequence"]
                if len(records) == 1
                else "".join(r["sequence"] for r in records)
            )

            benchmark_results = compare_alignment_performance(
                genome_sequence=bench_sequence,
                guide_sequence=cleaned_guide,
                cpu_function=_cpu_bench_fn,
                gpu_function=bench_gpu_fn,
                max_mismatches=max_mismatches,
                repeats=3,
            )
            if cpu_duration_seconds is None and benchmark_results.get("cpu_average_seconds") is not None:
                cpu_duration_seconds = benchmark_results["cpu_average_seconds"]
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
    # 6. Biological Scoring & Off-Target Ranking Integration
    # -------------------------------------------------------------------------
    scoring_results = _run_scoring_integration(
        alignment_results=alignment_results,
        guide_sequence=cleaned_guide,
        alignment_status=alignment_status,
        partial_failure=partial_failure,
        enable_scoring=enable_scoring,
        scoring_function=scoring_function,
        ranking_function=ranking_function,
    )
    status_parts.append(scoring_results["message"])

    # -------------------------------------------------------------------------
    # 7. Performance Monitoring & Consolidated System Report
    # -------------------------------------------------------------------------
    pipeline_duration_seconds = time.perf_counter() - pipeline_start
    mode_selection_report = {
        "requested_mode": requested_mode,
        "selected_mode": selected_mode,
        "gpu_available": mode_selection["gpu_available"],
        "cuda_module_available": mode_selection["cuda_module_available"],
        "fallback_occurred": fallback_occurred,
        "fallback_reason": fallback_reason,
        "reason": fallback_reason if fallback_occurred and fallback_reason else mode_selection["reason"],
    }

    performance_metrics = {
        "execution_mode": selected_mode,
        "requested_mode": requested_mode,
        "distributed_mode": distributed_mode_label,
        "fallback_occurred": fallback_occurred,
        "fallback_reason": fallback_reason,
        "pipeline_duration_seconds": pipeline_duration_seconds,
        "alignment_duration_seconds": alignment_duration_seconds,
        "cpu_duration_seconds": cpu_duration_seconds,
        "gpu_duration_seconds": gpu_duration_seconds,
        "processed_chunks": processed_chunks,
        "failed_chunks": task_completion.get("failed_tasks", 0),
        "total_chunks": total_chunks,
        "task_completion": task_completion,
        "worker_status": worker_status_snapshot,
        "memory_management": {
            "effective_chunk_size": effective_chunk_size,
            "adjusted_for_vram": vram_guidance["adjusted_for_vram"],
            "vram_budget_bytes": vram_guidance["vram_budget_bytes"],
            "released_chunk_buffers": released_chunk_buffers,
            "estimated_peak_device_input_bytes": memory_estimate["estimated_peak_device_input_bytes"],
        },
    }

    system_report = generate_system_report(
        benchmark_results=benchmark_results,
        memory_estimate=memory_estimate,
        gpu_diagnostics=gpu_diagnostics,
        distributed_results=distributed_outcome,
        performance_metrics=performance_metrics,
    )

    overall_status = alignment_status

    return {
        "records": records,
        "parsed_records": records,
        "alignment_results": alignment_results,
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
        "execution_mode": selected_mode,
        "mode_selection": mode_selection_report,
        "performance_metrics": performance_metrics,
        "system_report": system_report,
        "consolidated_system_report": system_report,
        "status": overall_status,
        "pipeline_status": overall_status,
        "overall_pipeline_status": overall_status,
        "is_complete": is_complete,
        "message": " ".join(status_parts),
    }
