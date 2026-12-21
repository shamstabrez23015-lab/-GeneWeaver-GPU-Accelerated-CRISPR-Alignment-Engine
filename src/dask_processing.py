"""Dask distributed sequence partitioning, task submission, and result collection."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Iterable, Optional

try:
    from src.alignment_report import flatten_alignment_results, summarize_alignment_results
    from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from src.cpu_alignment import find_off_targets, validate_dna_sequence
    from src.dask_scheduler import (
        DaskSchedulerManager,
        LocalFuture,
        initialize_dask_scheduler,
        shutdown_dask_scheduler,
    )
    from src.distributed_workload import prepare_workload_chunks, process_sequence_chunk
    from src.gpu_environment import get_gpu_info
    from src.memory_audit import estimate_alignment_memory, estimate_records_memory
    from src.models import AlignmentMatch
    from src.system_report import generate_system_report
except (ImportError, ModuleNotFoundError):
    from alignment_report import flatten_alignment_results, summarize_alignment_results
    from config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from cpu_alignment import find_off_targets, validate_dna_sequence
    from dask_scheduler import (
        DaskSchedulerManager,
        LocalFuture,
        initialize_dask_scheduler,
        shutdown_dask_scheduler,
    )
    from distributed_workload import prepare_workload_chunks, process_sequence_chunk
    from gpu_environment import get_gpu_info
    from memory_audit import estimate_alignment_memory, estimate_records_memory
    from models import AlignmentMatch
    from system_report import generate_system_report

try:
    from src.cuda_alignment import (
        find_off_targets_gpu as _cuda_find_off_targets_gpu,
        find_off_targets_gpu_chunked as _cuda_find_off_targets_gpu_chunked,
        is_cuda_available as _cuda_is_available,
    )
except (ImportError, ModuleNotFoundError):
    _cuda_find_off_targets_gpu = None
    _cuda_find_off_targets_gpu_chunked = None
    _cuda_is_available = None

try:
    from src.cuda_diagnostics import get_cuda_diagnostics as _external_cuda_diagnostics
except (ImportError, ModuleNotFoundError):
    _external_cuda_diagnostics = None

logger = logging.getLogger(__name__)


def partition_sequence_into_chunks(
    sequence: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = 0,
    record_id: str = "record_0",
    metadata: Optional[dict[str, Any]] = None,
    chunker: Optional[Callable[[str, int, int], list[Any]]] = None,
) -> list[dict[str, Any]]:
    """Divide a single DNA sequence into independent overlapping chunk payloads.

    Preserves global 0-based start/end offsets and sequence metadata so each chunk
    can be processed independently by Dask workers and reassembled accurately.

    Args:
        sequence: DNA sequence string to partition.
        chunk_size: Number of non-overlapping base pairs per chunk (must be >= 1).
        overlap: Number of overlapping right-flank bases added to each non-final
            chunk to cover boundary matches (typically ``guide_length - 1``).
        record_id: Identifier of the parent genomic record.
        metadata: Optional extra metadata dictionary (e.g., FASTA description).
        chunker: Optional external chunking callable ``(sequence, chunk_size, overlap)``
            for integrating with existing genomic chunking modules.

    Returns:
        List of normalized workload chunk dictionaries. Returns ``[]`` when
        ``sequence`` is empty after whitespace removal.

    Raises:
        ValueError: If parameters, ``record_id``, or DNA characters are invalid.
    """
    if not isinstance(sequence, str):
        raise ValueError(f"sequence must be a string, got {type(sequence).__name__}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError(f"overlap must be an integer >= 0, got {overlap!r}.")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record_id must be a non-empty string.")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"metadata must be a dict or None, got {type(metadata).__name__}.")
    if chunker is not None and not callable(chunker):
        raise ValueError("chunker must be callable when provided.")

    cleaned = validate_dna_sequence(sequence)
    if not cleaned:
        return []

    extra_meta = dict(metadata) if metadata else {}

    if chunker is not None:
        external_chunks = chunker(cleaned, chunk_size, overlap)
        raw_items: list[dict[str, Any]] = []
        for idx, item in enumerate(external_chunks):
            if isinstance(item, dict):
                merged = dict(extra_meta)
                merged.update(item)
                merged.setdefault("record_id", record_id)
                merged.setdefault("chunk_id", idx)
                raw_items.append(merged)
            elif isinstance(item, str):
                raw_items.append({
                    **extra_meta,
                    "record_id": record_id,
                    "chunk_id": idx,
                    "start": idx * chunk_size,
                    "end": idx * chunk_size + len(item),
                    "sequence": item,
                    "overlap": overlap,
                })
            else:
                raise ValueError(
                    f"External chunker returned unsupported item type: {type(item).__name__}."
                )
        prepared = prepare_workload_chunks(raw_items, default_record_id=record_id)
        total = len(prepared)
        for chunk in prepared:
            chunk["metadata"]["total_chunks"] = total
        return prepared

    seq_len = len(cleaned)
    raw_chunks: list[dict[str, Any]] = []
    start = 0
    chunk_idx = 0

    while start < seq_len:
        end = min(start + chunk_size + overlap, seq_len)
        subseq = cleaned[start:end]
        raw_chunks.append({
            **extra_meta,
            "record_id": record_id,
            "chunk_id": chunk_idx,
            "start": start,
            "end": end,
            "sequence": subseq,
            "overlap": overlap,
        })
        if end == seq_len:
            break
        start += chunk_size
        chunk_idx += 1

    prepared = prepare_workload_chunks(raw_chunks, default_record_id=record_id)
    total = len(prepared)
    for chunk in prepared:
        chunk["metadata"]["total_chunks"] = total
    return prepared


def partition_workload_for_dask(
    inputs: Iterable[str | dict[str, Any]] | str,
    chunk_size: Optional[int] = None,
    guide_length: Optional[int] = None,
    overlap: Optional[int] = None,
    config: Optional[DaskSchedulerConfig] = None,
    default_record_id: str = "record_0",
    chunker: Optional[Callable[[str, int, int], list[Any]]] = None,
) -> list[dict[str, Any]]:
    """Partition sequences, FASTA record dicts, or pre-chunked inputs for Dask.

    Divides large sequences into smaller independent tasks while preserving
    ``record_id``, chunk positions, and metadata. Avoids duplicating FASTA file
    parsing by operating on in-memory records, strings, or existing chunk outputs.

    Args:
        inputs: A single DNA sequence string, an iterable of DNA strings,
            FASTA record dictionaries, or pre-chunked dictionaries.
        chunk_size: Maximum non-overlapping base pairs per chunk. Defaults to
            ``config.chunk_size`` or ``DEFAULT_CHUNK_SIZE``.
        guide_length: Optional guide length used to derive ``overlap = guide_length - 1``
            when ``overlap`` is not explicitly given.
        overlap: Explicit right-flank chunk overlap in base pairs.
        config: Optional ``DaskSchedulerConfig`` providing default ``chunk_size``.
        default_record_id: Base record ID used when inputs lack ``record_id``.
        chunker: Optional external chunking callable ``(sequence, chunk_size, overlap)``.

    Returns:
        Ordered list of independent workload chunk dictionaries with sequential ``task_id``.

    Raises:
        ValueError: If inputs or partitioning arguments are invalid.
    """
    if isinstance(inputs, dict):
        raise ValueError(
            "inputs must be a DNA string or an iterable of records/chunks, not a single dict."
        )
    if not isinstance(default_record_id, str) or not default_record_id.strip():
        raise ValueError("default_record_id must be a non-empty string.")

    effective_chunk_size = (
        chunk_size
        if chunk_size is not None
        else (config.chunk_size if config is not None else DEFAULT_CHUNK_SIZE)
    )
    if isinstance(effective_chunk_size, bool) or not isinstance(effective_chunk_size, int) or effective_chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {effective_chunk_size!r}.")

    if overlap is not None:
        if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
            raise ValueError(f"overlap must be an integer >= 0, got {overlap!r}.")
        effective_overlap = overlap
    elif guide_length is not None:
        if isinstance(guide_length, bool) or not isinstance(guide_length, int) or guide_length < 1:
            raise ValueError(f"guide_length must be an integer >= 1, got {guide_length!r}.")
        effective_overlap = guide_length - 1
    else:
        effective_overlap = 0

    if isinstance(inputs, str):
        return partition_sequence_into_chunks(
            sequence=inputs,
            chunk_size=effective_chunk_size,
            overlap=effective_overlap,
            record_id=default_record_id,
            chunker=chunker,
        )

    if isinstance(inputs, bytes) or not isinstance(inputs, Iterable):
        raise ValueError(
            f"inputs must be a DNA string or an iterable of records/chunks, got {type(inputs).__name__}."
        )

    item_list = list(inputs)
    if not item_list:
        return []

    all_chunks: list[dict[str, Any]] = []

    for idx, item in enumerate(item_list):
        if isinstance(item, str):
            rec_id = default_record_id if len(item_list) == 1 else f"{default_record_id}_{idx}"
            all_chunks.extend(
                partition_sequence_into_chunks(
                    sequence=item,
                    chunk_size=effective_chunk_size,
                    overlap=effective_overlap,
                    record_id=rec_id,
                    chunker=chunker,
                )
            )
            continue

        if not isinstance(item, dict):
            raise ValueError(
                f"Input item at index {idx} must be a str or dict, got {type(item).__name__}."
            )

        # Detect whether item is already an explicit chunk (has start/chunk_id)
        is_pre_chunked = any(
            key in item and item[key] is not None
            for key in ("chunk_id", "chunk_index", "index", "start", "start_index", "start_pos", "offset")
        )
        if is_pre_chunked:
            normalized = prepare_workload_chunks([item], default_record_id=default_record_id)
            chunk = normalized[0]
            # If the pre-chunk is still larger than chunk_size + overlap, sub-partition it
            if len(chunk["sequence"]) > effective_chunk_size + effective_overlap:
                sub_chunks = partition_sequence_into_chunks(
                    sequence=chunk["sequence"],
                    chunk_size=effective_chunk_size,
                    overlap=effective_overlap,
                    record_id=chunk["record_id"],
                    metadata=chunk["metadata"],
                    chunker=chunker,
                )
                base_offset = chunk["start"]
                for sub in sub_chunks:
                    sub["start"] += base_offset
                    sub["end"] += base_offset
                all_chunks.extend(sub_chunks)
            else:
                all_chunks.append(chunk)
        else:
            # Standard FASTA record dictionary (e.g. {"record_id": ..., "sequence": ...})
            normalized_record = prepare_workload_chunks([item], default_record_id=default_record_id)[0]
            all_chunks.extend(
                partition_sequence_into_chunks(
                    sequence=normalized_record["sequence"],
                    chunk_size=effective_chunk_size,
                    overlap=effective_overlap,
                    record_id=normalized_record["record_id"],
                    metadata=normalized_record["metadata"],
                    chunker=chunker,
                )
            )

    for task_idx, chunk in enumerate(all_chunks):
        chunk["task_id"] = task_idx

    return all_chunks


def plan_balanced_chunk_distribution(
    workload_chunks: list[dict[str, Any]],
    workers: list[dict[str, Any]],
    prefer_gpu: bool = False,
) -> dict[str, Any]:
    """Assign sequence chunks across eligible workers using LPT load balancing.

    When ``prefer_gpu=True`` and workers declare explicit GPU resource metadata
    (``has_gpu`` or ``resources``), only GPU-capable workers are selected so
    CPU-only workers are not assigned GPU tasks. Does not assume every worker
    in a cluster has a GPU.
    """
    if not workload_chunks or not workers:
        return {
            "assignments": {},
            "worker_loads": {w["worker"]: 0 for w in workers if isinstance(w, dict) and "worker" in w},
            "worker_chunk_counts": {w["worker"]: 0 for w in workers if isinstance(w, dict) and "worker" in w},
            "eligible_workers": [],
            "gpu_workers_available": 0,
            "cpu_workers_available": 0,
            "coordination_mode": "empty",
        }

    normalized_workers: list[tuple[str, int, Optional[bool]]] = []
    for w in workers:
        if isinstance(w, dict) and isinstance(w.get("worker"), str) and w["worker"]:
            raw_threads = w.get("nthreads")
            threads = raw_threads if isinstance(raw_threads, int) and not isinstance(raw_threads, bool) and raw_threads > 0 else 1
            gpu_flag = w.get("has_gpu")
            if gpu_flag is None and isinstance(w.get("resources"), dict):
                for key in ("GPU", "gpu", "CUDA", "cuda"):
                    if key in w["resources"]:
                        val = w["resources"][key]
                        if isinstance(val, bool):
                            gpu_flag = val
                        elif isinstance(val, (int, float)):
                            gpu_flag = val > 0
                        break
            normalized_workers.append((w["worker"], threads, gpu_flag))

    if not normalized_workers:
        return {
            "assignments": {},
            "worker_loads": {},
            "worker_chunk_counts": {},
            "eligible_workers": [],
            "gpu_workers_available": 0,
            "cpu_workers_available": 0,
            "coordination_mode": "none",
        }

    has_explicit_gpu_info = any(flag is not None for _, _, flag in normalized_workers)
    gpu_pool = [(addr, thr) for addr, thr, flag in normalized_workers if flag is True]
    cpu_pool = [(addr, thr) for addr, thr, flag in normalized_workers if flag is not True]

    if prefer_gpu and has_explicit_gpu_info:
        eligible_workers = gpu_pool
        coordination_mode = "gpu_targeted" if gpu_pool else "no_gpu_workers"
    elif prefer_gpu:
        eligible_workers = [(addr, thr) for addr, thr, _ in normalized_workers]
        coordination_mode = "gpu_unannotated_pool"
    else:
        eligible_workers = [(addr, thr) for addr, thr, _ in normalized_workers]
        coordination_mode = "cpu_balanced"

    if not eligible_workers:
        return {
            "assignments": {},
            "worker_loads": {addr: 0 for addr, _, _ in normalized_workers},
            "worker_chunk_counts": {addr: 0 for addr, _, _ in normalized_workers},
            "eligible_workers": [],
            "gpu_workers_available": len(gpu_pool),
            "cpu_workers_available": len(cpu_pool),
            "coordination_mode": coordination_mode,
        }

    worker_loads: dict[str, int] = {addr: 0 for addr, _ in eligible_workers}
    worker_chunk_counts: dict[str, int] = {addr: 0 for addr, _ in eligible_workers}
    worker_threads: dict[str, int] = dict(eligible_workers)

    # Sort chunk indices by descending sequence length (Longest Processing Time First)
    indexed_lengths = sorted(
        enumerate(workload_chunks),
        key=lambda pair: (-len(pair[1].get("sequence", "")) if isinstance(pair[1], dict) else 0, pair[0]),
    )

    assignments: dict[int, str] = {}
    for orig_idx, chunk in indexed_lengths:
        seq_len = len(chunk.get("sequence", "")) if isinstance(chunk, dict) else 0
        # Pick worker with minimal normalized load (bases / nthreads), breaking ties by chunk count
        target_worker = min(
            worker_loads.keys(),
            key=lambda addr: (
                worker_loads[addr] / worker_threads[addr],
                worker_chunk_counts[addr],
                addr,
            ),
        )
        assignments[orig_idx] = target_worker
        worker_loads[target_worker] += seq_len
        worker_chunk_counts[target_worker] += 1

    return {
        "assignments": assignments,
        "worker_loads": worker_loads,
        "worker_chunk_counts": worker_chunk_counts,
        "eligible_workers": [addr for addr, _ in eligible_workers],
        "gpu_workers_available": len(gpu_pool),
        "cpu_workers_available": len(cpu_pool),
        "coordination_mode": coordination_mode,
    }


def monitor_distributed_workload(
    scheduler: DaskSchedulerManager,
    submitted_tasks: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Inspect live worker availability and task execution progress via Dask."""
    if not isinstance(scheduler, DaskSchedulerManager):
        raise ValueError(
            f"scheduler must be a DaskSchedulerManager, got {type(scheduler).__name__}."
        )
    return scheduler.get_workload_monitor_snapshot(submitted_tasks)


def _build_slim_worker_payload(chunk_task: dict[str, Any]) -> dict[str, Any]:
    """Strip non-essential metadata to minimize Dask serialization and transfer overhead."""
    return {
        "task_id": chunk_task.get("task_id", 0),
        "record_id": chunk_task.get("record_id", "record_0"),
        "chunk_id": chunk_task.get("chunk_id", 0),
        "start": chunk_task["start"],
        "end": chunk_task.get("end", chunk_task["start"] + len(chunk_task["sequence"])),
        "sequence": chunk_task["sequence"],
    }


def _submit_chunk_with_optional_worker(
    scheduler: DaskSchedulerManager,
    chunk_task: dict[str, Any],
    cleaned_guide: str,
    max_mismatches: int,
    aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]],
    assigned_worker: Optional[str],
    strict_worker_affinity: bool = False,
) -> Any:
    """Submit one slimmed chunk task, passing Dask worker affinity only when supported."""
    worker_payload = _build_slim_worker_payload(chunk_task)
    if assigned_worker is not None and scheduler.is_active:
        try:
            return scheduler.submit(
                process_sequence_chunk,
                worker_payload,
                cleaned_guide,
                max_mismatches,
                aligner,
                workers=[assigned_worker],
                allow_other_workers=not strict_worker_affinity,
            )
        except TypeError:
            # Fallback if a custom/mocked Dask client does not accept worker-placement kwargs
            pass

    return scheduler.submit(
        process_sequence_chunk,
        worker_payload,
        cleaned_guide,
        max_mismatches,
        aligner,
    )


def submit_distributed_alignment_tasks(
    scheduler: DaskSchedulerManager,
    workload_chunks: list[dict[str, Any]],
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]] = None,
    fallback_to_cpu_on_error: Optional[bool] = None,
    balance_workload: bool = True,
    prefer_gpu_workers: bool = False,
) -> list[dict[str, Any]]:
    """Submit partitioned sequence chunks to Dask workers with GPU/CPU coordination.

    Checks scheduler health and worker capabilities once upfront per batch,
    routes GPU workloads exclusively to GPU-capable workers when annotated
    (without assuming every worker has a GPU), slims chunk payloads to cut
    data transfer overhead, and handles unavailable workers or errors safely.
    """
    if not isinstance(scheduler, DaskSchedulerManager):
        raise ValueError(
            f"scheduler must be a DaskSchedulerManager, got {type(scheduler).__name__}."
        )
    if not isinstance(workload_chunks, list):
        raise ValueError(
            f"workload_chunks must be a list, got {type(workload_chunks).__name__}."
        )
    if isinstance(max_mismatches, bool) or not isinstance(max_mismatches, int) or max_mismatches < 0:
        raise ValueError(f"max_mismatches must be a non-negative integer, got {max_mismatches!r}.")
    if aligner is not None and not callable(aligner):
        raise ValueError("aligner must be callable when provided.")
    if not scheduler.is_active and not scheduler.is_cpu_fallback:
        raise RuntimeError(
            f"Scheduler must be started before submitting tasks (current mode: '{scheduler.mode}')."
        )

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    if not workload_chunks:
        return []

    use_cpu_fallback = (
        scheduler.config.allow_cpu_fallback
        if fallback_to_cpu_on_error is None
        else bool(fallback_to_cpu_on_error)
    )

    # Validate all chunks upfront before contacting workers
    for idx, chunk_task in enumerate(workload_chunks):
        if not isinstance(chunk_task, dict) or "sequence" not in chunk_task or "start" not in chunk_task:
            raise ValueError(
                f"Workload chunk at index {idx} is malformed; expected dict with 'sequence' and 'start'."
            )

    # Check scheduler & worker health once for the batch to avoid per-chunk RPC overhead
    unavailable_reason: Optional[str] = None
    workers: list[dict[str, Any]] = []
    strict_gpu_affinity = False
    if scheduler.is_active:
        health = scheduler.check_health()
        if not health["healthy"]:
            unavailable_reason = health["reason"] or "Dask workers are unavailable."
            if use_cpu_fallback:
                scheduler.recover_to_cpu_fallback(unavailable_reason)
        else:
            workers = scheduler.get_worker_details()

    # Plan balanced worker assignments (routing GPU tasks only to GPU-capable workers if annotated)
    assignments: dict[int, str] = {}
    if scheduler.is_active and unavailable_reason is None and workers:
        if prefer_gpu_workers:
            plan = plan_balanced_chunk_distribution(workload_chunks, workers, prefer_gpu=True)
            if plan["coordination_mode"] == "no_gpu_workers":
                unavailable_reason = (
                    "No GPU-capable Dask workers are available in the cluster."
                )
                if use_cpu_fallback:
                    scheduler.recover_to_cpu_fallback(unavailable_reason)
            else:
                assignments = plan["assignments"]
                strict_gpu_affinity = plan["coordination_mode"] == "gpu_targeted"
        elif balance_workload and len(workers) > 1:
            plan = plan_balanced_chunk_distribution(workload_chunks, workers, prefer_gpu=False)
            assignments = plan["assignments"]
        elif len(workers) == 1:
            only_worker = workers[0]["worker"]
            assignments = {idx: only_worker for idx in range(len(workload_chunks))}

    submissions: list[dict[str, Any]] = []

    for idx, chunk_task in enumerate(workload_chunks):
        task_id = chunk_task.get("task_id", idx)
        record_id = chunk_task.get("record_id", "record_0")
        chunk_id = chunk_task.get("chunk_id", idx)
        start = chunk_task["start"]
        end = chunk_task.get("end", start + len(chunk_task["sequence"]))
        assigned_worker = assignments.get(idx)

        base_meta = {
            "task_id": task_id,
            "record_id": record_id,
            "chunk_id": chunk_id,
            "start": start,
            "end": end,
            "assigned_worker": assigned_worker,
            "estimated_load_bases": len(chunk_task["sequence"]),
            "chunk_task": chunk_task,
            "guide_sequence": cleaned_guide,
            "max_mismatches": max_mismatches,
            "aligner": aligner,
            "attempts": 1,
        }

        if unavailable_reason is not None and not scheduler.is_cpu_fallback:
            submissions.append({
                **base_meta,
                "future": None,
                "status": "submission_failed",
                "error": unavailable_reason,
            })
            continue

        try:
            future = _submit_chunk_with_optional_worker(
                scheduler=scheduler,
                chunk_task=chunk_task,
                cleaned_guide=cleaned_guide,
                max_mismatches=max_mismatches,
                aligner=aligner,
                assigned_worker=assigned_worker,
                strict_worker_affinity=strict_gpu_affinity,
            )
            status = "cpu_fallback" if isinstance(future, LocalFuture) else "submitted"
            submissions.append({
                **base_meta,
                "future": future,
                "status": status,
                "error": None,
            })
        except Exception as err:
            logger.warning(
                "Task submission failed for record '%s' chunk %s: %s",
                record_id,
                chunk_id,
                err,
            )
            if use_cpu_fallback:
                try:
                    fallback_res = process_sequence_chunk(
                        chunk_task, cleaned_guide, max_mismatches, aligner
                    )
                    fallback_future: Any = LocalFuture(value=fallback_res)
                except Exception as cpu_err:
                    fallback_future = LocalFuture(error=cpu_err)

                submissions.append({
                    **base_meta,
                    "assigned_worker": "cpu_fallback",
                    "future": fallback_future,
                    "status": "cpu_fallback_after_error",
                    "error": str(err),
                })
            else:
                submissions.append({
                    **base_meta,
                    "future": None,
                    "status": "submission_failed",
                    "error": str(err),
                })

    return submissions


def _resolve_single_future(scheduler: DaskSchedulerManager, future: Any) -> Any:
    """Resolve one submitted future safely via scheduler.gather or future.result."""
    if isinstance(future, LocalFuture):
        return future.result()
    if scheduler.is_active:
        gathered = scheduler.gather([future])
        if not gathered:
            raise RuntimeError("Missing task result returned by scheduler.gather().")
        return gathered[0]
    if hasattr(future, "result"):
        return future.result()
    raise RuntimeError("Task future is invalid or missing result() method.")


def _is_valid_chunk_payload(payload: Any) -> bool:
    """Check whether a resolved task payload contains valid match output."""
    return (
        isinstance(payload, dict)
        and "matches" in payload
        and payload["matches"] is not None
        and isinstance(payload["matches"], (list, tuple))
    )


def _attempt_task_recovery(
    scheduler: DaskSchedulerManager,
    task_entry: dict[str, Any],
    max_retries: int,
    recover_with_cpu: bool,
) -> tuple[bool, Any, Optional[str], str]:
    """Attempt bounded Dask retries and optional CPU re-execution for a failed task.

    Never fabricates alignment results; only returns True when actual computation
    succeeds and yields a valid chunk payload.
    """
    chunk_task = task_entry.get("chunk_task")
    guide_sequence = task_entry.get("guide_sequence")
    max_mismatches = task_entry.get("max_mismatches", DEFAULT_MAX_MISMATCHES)
    aligner = task_entry.get("aligner")

    if not isinstance(chunk_task, dict) or not isinstance(guide_sequence, str):
        return False, None, None, "missing_chunk_context"

    last_err: Optional[str] = None

    # 1. Bounded retries on Dask workers when scheduler is healthy
    if max_retries > 0 and scheduler.is_active:
        health = scheduler.check_health()
        if health["healthy"]:
            for _ in range(max_retries):
                task_entry["attempts"] = task_entry.get("attempts", 1) + 1
                try:
                    retry_fut = scheduler.submit(
                        process_sequence_chunk,
                        chunk_task,
                        guide_sequence,
                        max_mismatches,
                        aligner,
                    )
                    retry_res = _resolve_single_future(scheduler, retry_fut)
                    if _is_valid_chunk_payload(retry_res):
                        task_entry["future"] = retry_fut
                        task_entry["status"] = "completed"
                        return True, retry_res, None, "recovered_dask_retry"
                    last_err = "Retry returned missing or malformed result payload."
                except Exception as retry_exc:
                    last_err = str(retry_exc)
        else:
            last_err = health["reason"]

    # 2. Optional CPU re-execution recovery when permitted
    if recover_with_cpu and scheduler.config.allow_cpu_fallback:
        task_entry["attempts"] = task_entry.get("attempts", 1) + 1
        try:
            cpu_res = process_sequence_chunk(
                chunk_task, guide_sequence, max_mismatches, aligner
            )
            if _is_valid_chunk_payload(cpu_res):
                task_entry["future"] = LocalFuture(value=cpu_res)
                task_entry["status"] = "recovered_cpu"
                return True, cpu_res, None, "recovered_cpu"
            last_err = "CPU recovery returned malformed result payload."
        except Exception as cpu_exc:
            last_err = str(cpu_exc)

    return False, None, last_err, "unrecovered"


def collect_distributed_alignment_results(
    scheduler: DaskSchedulerManager,
    submitted_tasks: list[dict[str, Any]],
    deduplicate: bool = True,
    fail_on_error: bool = False,
    max_retries: int = 0,
    recover_with_cpu: bool = False,
) -> dict[str, Any]:
    """Collect results from distributed tasks with batch optimization, ordering, and recovery.

    Optimizes collection by gathering all Dask futures in a single batched RPC
    when healthy, automatically falling back to per-task isolation if any task in
    the batch fails or errors. Preserves original sequence/chunk order, tracks
    per-record completeness, and never fabricates results on failure.
    """
    if not isinstance(scheduler, DaskSchedulerManager):
        raise ValueError(
            f"scheduler must be a DaskSchedulerManager, got {type(scheduler).__name__}."
        )
    if not isinstance(submitted_tasks, list):
        raise ValueError(
            f"submitted_tasks must be a list, got {type(submitted_tasks).__name__}."
        )
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}.")

    if not submitted_tasks:
        empty_records: list[dict[str, Any]] = []
        return {
            "records": empty_records,
            "flattened_matches": [],
            "summary": summarize_alignment_results(empty_records),
            "chunk_results": [],
            "total_tasks": 0,
            "completed_tasks": 0,
            "recovered_tasks": 0,
            "failed_tasks": 0,
            "missing_tasks": 0,
            "errors": [],
            "partial_failure": False,
            "is_complete": True,
            "record_statuses": {},
            "successful_records": [],
            "incomplete_records": [],
            "worker_monitoring": scheduler.get_workload_monitor_snapshot([]),
            "status": "Empty",
            "message": "No distributed tasks were submitted.",
        }

    ordered_tasks = sorted(
        enumerate(submitted_tasks),
        key=lambda pair: pair[1].get("task_id", pair[0]) if isinstance(pair[1], dict) else pair[0],
    )

    # Batch gather optimization: resolve all Dask futures in one round-trip when possible
    batch_results_by_pos: dict[int, Any] = {}
    if scheduler.is_active:
        dask_positions: list[int] = []
        dask_futures: list[Any] = []
        for pos, (_, entry) in enumerate(ordered_tasks):
            if isinstance(entry, dict):
                fut = entry.get("future")
                if fut is not None and not isinstance(fut, LocalFuture):
                    dask_positions.append(pos)
                    dask_futures.append(fut)

        if dask_futures:
            try:
                gathered_batch = scheduler.gather(dask_futures)
                if len(gathered_batch) == len(dask_futures):
                    for pos, val in zip(dask_positions, gathered_batch):
                        batch_results_by_pos[pos] = val
            except Exception as batch_err:
                logger.warning(
                    "Batched Dask gather failed (%s); falling back to per-task isolation.",
                    batch_err,
                )

    chunk_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    grouped: dict[str, list[AlignmentMatch]] = {}
    record_order: list[str] = []
    record_counts: dict[str, dict[str, int]] = {}

    completed_tasks = 0
    recovered_tasks = 0
    failed_tasks = 0
    missing_tasks = 0
    released_chunk_buffers = 0

    def _ensure_record(rec_id: str) -> None:
        if rec_id not in grouped:
            grouped[rec_id] = []
            record_order.append(rec_id)
            record_counts[rec_id] = {
                "completed": 0,
                "recovered": 0,
                "failed": 0,
                "missing": 0,
            }

    for pos, (idx, task_entry) in enumerate(ordered_tasks):
        if not isinstance(task_entry, dict):
            missing_tasks += 1
            err_msg = f"Malformed submission entry at index {idx}: expected dict."
            errors.append({
                "task_id": idx,
                "record_id": None,
                "chunk_id": idx,
                "stage": "collection",
                "error": err_msg,
            })
            continue

        task_id = task_entry.get("task_id", idx)
        record_id = task_entry.get("record_id", "record_0")
        chunk_id = task_entry.get("chunk_id", idx)
        future = task_entry.get("future")

        _ensure_record(record_id)

        resolved_payload: Any = None
        initial_error: Optional[str] = None
        failure_stage = "execution"
        is_missing_issue = False

        if future is None:
            if task_entry.get("status") == "submission_failed":
                initial_error = task_entry.get("error") or "Task submission failed."
                failure_stage = "submission"
            else:
                initial_error = task_entry.get("error") or "Task future is missing."
                failure_stage = "collection"
                is_missing_issue = True
        else:
            try:
                if pos in batch_results_by_pos:
                    candidate = batch_results_by_pos[pos]
                else:
                    candidate = _resolve_single_future(scheduler, future)

                if _is_valid_chunk_payload(candidate):
                    resolved_payload = candidate
                else:
                    initial_error = "Task returned missing or malformed result payload."
                    failure_stage = "collection"
                    is_missing_issue = True
            except Exception as err:
                initial_error = str(err)
                failure_stage = "execution"

        # Attempt bounded retry / optional CPU recovery if the initial execution failed
        if resolved_payload is None and (max_retries > 0 or recover_with_cpu):
            recovered_ok, rec_payload, rec_err, rec_kind = _attempt_task_recovery(
                scheduler=scheduler,
                task_entry=task_entry,
                max_retries=max_retries,
                recover_with_cpu=recover_with_cpu,
            )
            if recovered_ok:
                matches = list(rec_payload["matches"])
                grouped[record_id].extend(matches)
                completed_tasks += 1
                recovered_tasks += 1
                record_counts[record_id]["completed"] += 1
                record_counts[record_id]["recovered"] += 1
                chunk_results.append({
                    "task_id": task_id,
                    "record_id": record_id,
                    "chunk_id": chunk_id,
                    "start": rec_payload.get("start", task_entry.get("start", 0)),
                    "end": rec_payload.get("end", task_entry.get("end", 0)),
                    "matches": matches,
                    "status": rec_kind,
                    "error": None,
                })
                if task_entry.pop("chunk_task", None) is not None:
                    released_chunk_buffers += 1
                continue
            if rec_err:
                initial_error = f"{initial_error} (recovery failed: {rec_err})"

        if resolved_payload is not None:
            matches = list(resolved_payload["matches"])
            grouped[record_id].extend(matches)
            completed_tasks += 1
            record_counts[record_id]["completed"] += 1
            final_status = (
                "cpu_fallback"
                if task_entry.get("status") in ("cpu_fallback", "cpu_fallback_after_error")
                else "completed"
            )
            task_entry["status"] = final_status
            chunk_results.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "start": resolved_payload.get("start", task_entry.get("start", 0)),
                "end": resolved_payload.get("end", task_entry.get("end", 0)),
                "matches": matches,
                "status": final_status,
                "error": None,
            })
            if task_entry.pop("chunk_task", None) is not None:
                released_chunk_buffers += 1
        else:
            if is_missing_issue:
                missing_tasks += 1
                record_counts[record_id]["missing"] += 1
                chunk_status = "missing"
            else:
                failed_tasks += 1
                record_counts[record_id]["failed"] += 1
                chunk_status = "failed"
                task_entry["status"] = "failed"

            errors.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "stage": failure_stage,
                "error": initial_error,
            })
            chunk_results.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "start": task_entry.get("start", 0),
                "end": task_entry.get("end", 0),
                "matches": [],
                "status": chunk_status,
                "error": initial_error,
            })
            if task_entry.pop("chunk_task", None) is not None:
                released_chunk_buffers += 1

    if fail_on_error and (failed_tasks > 0 or missing_tasks > 0):
        raise RuntimeError(
            f"Distributed alignment failed with {failed_tasks} failed and "
            f"{missing_tasks} missing task(s): {errors[0]['error']}"
        )

    records: list[dict[str, Any]] = []
    record_statuses: dict[str, dict[str, Any]] = {}
    successful_records: list[str] = []
    incomplete_records: list[str] = []

    for rec_id in record_order:
        matches = sorted(grouped[rec_id], key=lambda m: (m.start, m.end))
        if deduplicate and matches:
            seen: set[tuple[int, int, str]] = set()
            unique_matches: list[AlignmentMatch] = []
            for match in matches:
                key = (match.start, match.end, match.matched_sequence)
                if key not in seen:
                    seen.add(key)
                    unique_matches.append(match)
            matches = unique_matches

        records.append({
            "record_id": rec_id,
            "matches": matches,
        })

        counts = record_counts[rec_id]
        rec_complete = (counts["failed"] == 0 and counts["missing"] == 0)
        if rec_complete:
            rec_state = "completed"
            successful_records.append(rec_id)
        elif counts["completed"] > 0:
            rec_state = "partial"
            incomplete_records.append(rec_id)
        else:
            rec_state = "failed"
            incomplete_records.append(rec_id)

        record_statuses[rec_id] = {
            "record_id": rec_id,
            "complete": rec_complete,
            "completed_chunks": counts["completed"],
            "recovered_chunks": counts["recovered"],
            "failed_chunks": counts["failed"],
            "missing_chunks": counts["missing"],
            "status": rec_state,
        }

    total_tasks = len(submitted_tasks)
    partial_failure = (failed_tasks > 0 or missing_tasks > 0)
    is_complete = not partial_failure

    if not partial_failure:
        overall_status = "Completed"
        message = f"All {completed_tasks} distributed task(s) completed successfully."
        if recovered_tasks > 0:
            message += f" ({recovered_tasks} recovered)."
    elif completed_tasks > 0:
        overall_status = "CompletedWithErrors"
        message = (
            f"Partial completion: {completed_tasks}/{total_tasks} task(s) succeeded, "
            f"{failed_tasks} failed, {missing_tasks} missing. Incomplete records: {incomplete_records}."
        )
    else:
        overall_status = "Failed"
        message = (
            f"All {total_tasks} distributed task(s) failed or returned missing results "
            f"({failed_tasks} failed, {missing_tasks} missing)."
        )

    worker_monitoring = scheduler.get_workload_monitor_snapshot(submitted_tasks)

    return {
        "records": records,
        "flattened_matches": flatten_alignment_results(records),
        "summary": summarize_alignment_results(records),
        "chunk_results": chunk_results,
        "total_tasks": total_tasks,
        "completed_tasks": completed_tasks,
        "recovered_tasks": recovered_tasks,
        "failed_tasks": failed_tasks,
        "missing_tasks": missing_tasks,
        "released_chunk_buffers": released_chunk_buffers,
        "errors": errors,
        "partial_failure": partial_failure,
        "is_complete": is_complete,
        "record_statuses": record_statuses,
        "successful_records": successful_records,
        "incomplete_records": incomplete_records,
        "worker_monitoring": worker_monitoring,
        "status": overall_status,
        "message": message,
    }


def resolve_cuda_chunk_aligner(
    gpu_aligner: Optional[Callable[..., Any]] = None,
) -> Optional[Callable[[str, str, int], list[AlignmentMatch]]]:
    """Return a chunk-compatible CUDA alignment callable if available.

    Prefers an explicitly supplied ``gpu_aligner``, then ``find_off_targets_gpu``
    or ``find_off_targets_gpu_chunked`` from ``src.cuda_alignment`` when present.
    """
    if gpu_aligner is not None:
        if not callable(gpu_aligner):
            raise ValueError("gpu_aligner must be callable when provided.")
        return gpu_aligner

    if _cuda_find_off_targets_gpu is not None:
        return _cuda_find_off_targets_gpu

    if _cuda_find_off_targets_gpu_chunked is not None:
        def _chunked_wrapper(genome: str, guide: str, max_mismatches: int) -> list[AlignmentMatch]:
            return _cuda_find_off_targets_gpu_chunked(genome, guide, max_mismatches)

        return _chunked_wrapper

    return None


def select_execution_mode(
    use_gpu: bool = True,
    execution_mode: str = "auto",
    gpu_aligner: Optional[Callable[..., Any]] = None,
    gpu_diagnostics: Optional[dict[str, Any]] = None,
    cuda_available_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Select CPU or CUDA execution mode with explicit reporting of fallback reasons.

    Never switches silently between CUDA and CPU; always returns ``selected_mode``,
    ``fallback_occurred``, ``fallback_reason``, and ``reason``.
    """
    if not isinstance(use_gpu, bool):
        raise ValueError(f"use_gpu must be a bool, got {type(use_gpu).__name__}.")
    if not isinstance(execution_mode, str):
        raise ValueError(f"execution_mode must be a string, got {type(execution_mode).__name__}.")

    normalized = execution_mode.strip().lower()
    if normalized == "gpu":
        normalized = "cuda"
    if normalized not in ("auto", "cpu", "cuda"):
        raise ValueError(
            f"Invalid execution_mode {execution_mode!r}. Expected 'auto', 'cpu', or 'cuda'."
        )

    if not use_gpu and normalized == "cuda":
        raise ValueError(
            "Conflicting configuration: use_gpu=False cannot be combined with execution_mode='cuda'."
        )

    effective_request = "cpu" if not use_gpu else normalized

    # Query diagnostics safely
    diag = gpu_diagnostics
    diag_error: Optional[str] = None
    if diag is None:
        try:
            if _external_cuda_diagnostics is not None:
                diag = _external_cuda_diagnostics()
            else:
                env = get_gpu_info()
                diag = {
                    "available": bool(env.get("available", False)),
                    "device_name": env.get("device_name"),
                    "free_bytes": None,
                    "total_bytes": None,
                    "used_bytes": None,
                    "message": str(env.get("message", "CUDA diagnostics unavailable.")),
                }
        except Exception as err:
            diag_error = str(err)
            diag = {
                "available": False,
                "device_name": None,
                "free_bytes": None,
                "total_bytes": None,
                "used_bytes": None,
                "message": f"CUDA initialization check failed: {err}",
            }

    resolved_aligner = resolve_cuda_chunk_aligner(gpu_aligner)

    if effective_request == "cpu":
        reason = (
            "CPU execution mode explicitly requested (GPU disabled)."
            if not use_gpu
            else "CPU execution mode explicitly selected."
        )
        return {
            "requested_mode": effective_request,
            "selected_mode": "cpu",
            "gpu_available": bool(diag.get("available", False)),
            "cuda_module_available": resolved_aligner is not None,
            "fallback_occurred": False,
            "fallback_reason": None,
            "reason": reason,
            "gpu_diagnostics": diag,
            "gpu_aligner": None,
        }

    # CUDA requested ("auto" or "cuda")
    if diag_error is not None:
        reason = f"CUDA initialization failed ({diag_error}); falling back to CPU execution."
        return {
            "requested_mode": effective_request,
            "selected_mode": "cpu",
            "gpu_available": False,
            "cuda_module_available": resolved_aligner is not None,
            "fallback_occurred": True,
            "fallback_reason": reason,
            "reason": reason,
            "gpu_diagnostics": diag,
            "gpu_aligner": None,
        }

    if not bool(diag.get("available", False)):
        diag_msg = diag.get("message") or "no compatible CUDA device detected"
        reason = f"CUDA unavailable ({diag_msg}); falling back to CPU execution."
        return {
            "requested_mode": effective_request,
            "selected_mode": "cpu",
            "gpu_available": False,
            "cuda_module_available": resolved_aligner is not None,
            "fallback_occurred": True,
            "fallback_reason": reason,
            "reason": reason,
            "gpu_diagnostics": diag,
            "gpu_aligner": None,
        }

    # Check runtime availability callable if supplied or imported
    runtime_check = cuda_available_check if cuda_available_check is not None else _cuda_is_available
    if runtime_check is not None:
        try:
            runtime_ok = bool(runtime_check())
        except Exception as err:
            reason = f"CUDA runtime initialization failed ({err}); falling back to CPU execution."
            return {
                "requested_mode": effective_request,
                "selected_mode": "cpu",
                "gpu_available": False,
                "cuda_module_available": resolved_aligner is not None,
                "fallback_occurred": True,
                "fallback_reason": reason,
                "reason": reason,
                "gpu_diagnostics": diag,
                "gpu_aligner": None,
            }
        if not runtime_ok:
            reason = "CUDA runtime reported unavailable; falling back to CPU execution."
            return {
                "requested_mode": effective_request,
                "selected_mode": "cpu",
                "gpu_available": False,
                "cuda_module_available": resolved_aligner is not None,
                "fallback_occurred": True,
                "fallback_reason": reason,
                "reason": reason,
                "gpu_diagnostics": diag,
                "gpu_aligner": None,
            }

    if resolved_aligner is None:
        reason = (
            "CUDA alignment module is unavailable in this environment; "
            "falling back to CPU execution."
        )
        return {
            "requested_mode": effective_request,
            "selected_mode": "cpu",
            "gpu_available": True,
            "cuda_module_available": False,
            "fallback_occurred": True,
            "fallback_reason": reason,
            "reason": reason,
            "gpu_diagnostics": diag,
            "gpu_aligner": None,
        }

    device_label = diag.get("device_name") or "CUDA GPU"
    return {
        "requested_mode": effective_request,
        "selected_mode": "cuda",
        "gpu_available": True,
        "cuda_module_available": True,
        "fallback_occurred": False,
        "fallback_reason": None,
        "reason": f"CUDA execution mode selected on {device_label}.",
        "gpu_diagnostics": diag,
        "gpu_aligner": resolved_aligner,
    }


def _build_task_completion_metrics(collected: dict[str, Any]) -> dict[str, Any]:
    """Derive actual task completion metrics from a distributed collection result."""
    total_tasks = int(collected.get("total_tasks", 0))
    completed_tasks = int(collected.get("completed_tasks", 0))
    recovered_tasks = int(collected.get("recovered_tasks", 0))
    failed_tasks = int(collected.get("failed_tasks", 0))
    missing_tasks = int(collected.get("missing_tasks", 0))
    status = str(collected.get("status", "Completed"))
    is_complete = bool(collected.get("is_complete", False))

    if total_tasks > 0:
        completion_rate = float(completed_tasks) / float(total_tasks)
    elif status in ("Empty", "Completed"):
        completion_rate = 1.0
    else:
        completion_rate = 0.0

    return {
        "total_tasks": total_tasks,
        "completed_tasks": completed_tasks,
        "recovered_tasks": recovered_tasks,
        "failed_tasks": failed_tasks,
        "missing_tasks": missing_tasks,
        "completion_rate": completion_rate,
        "is_complete": is_complete,
        "status": status,
    }


def execute_distributed_sequence_alignment(
    sequences_or_records: Iterable[str | dict[str, Any]] | str,
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    chunk_size: Optional[int] = None,
    config: Optional[DaskSchedulerConfig | dict[str, Any]] = None,
    scheduler: Optional[DaskSchedulerManager] = None,
    aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]] = None,
    chunker: Optional[Callable[[str, int, int], list[Any]]] = None,
    default_record_id: str = "record_0",
    fail_on_error: bool = False,
    max_retries: int = 0,
    recover_with_cpu: bool = False,
    balance_workload: bool = True,
    prefer_gpu_workers: bool = False,
) -> dict[str, Any]:
    """Run Dask partitioning, balanced submission, monitoring, and collection end to end."""
    if isinstance(max_mismatches, bool) or not isinstance(max_mismatches, int) or max_mismatches < 0:
        raise ValueError(f"max_mismatches must be a non-negative integer, got {max_mismatches!r}.")

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    stage_start = time.perf_counter()

    effective_config = (
        scheduler.config
        if scheduler is not None
        else (
            config
            if isinstance(config, DaskSchedulerConfig)
            else (DaskSchedulerConfig(**config) if isinstance(config, dict) else DaskSchedulerConfig())
        )
    )

    # Track any empty-sequence record dictionaries without redundant full-sequence cleaning
    empty_record_ids: list[str] = []
    if not isinstance(sequences_or_records, (str, bytes, dict)) and isinstance(sequences_or_records, Iterable):
        materialized = list(sequences_or_records)
        for item in materialized:
            if isinstance(item, dict) and isinstance(item.get("record_id"), str) and isinstance(item.get("sequence"), str):
                if not item["sequence"].strip():
                    empty_record_ids.append(item["record_id"])
        partition_input: Any = materialized
    else:
        partition_input = sequences_or_records

    workload_chunks = partition_workload_for_dask(
        inputs=partition_input,
        chunk_size=chunk_size,
        guide_length=len(cleaned_guide),
        config=effective_config,
        default_record_id=default_record_id,
        chunker=chunker,
    )

    owns_scheduler = scheduler is None
    active_scheduler = scheduler if scheduler is not None else initialize_dask_scheduler(effective_config)

    try:
        submissions = submit_distributed_alignment_tasks(
            scheduler=active_scheduler,
            workload_chunks=workload_chunks,
            guide_sequence=cleaned_guide,
            max_mismatches=max_mismatches,
            aligner=aligner,
            balance_workload=balance_workload,
            prefer_gpu_workers=prefer_gpu_workers,
        )
        collected = collect_distributed_alignment_results(
            scheduler=active_scheduler,
            submitted_tasks=submissions,
            deduplicate=True,
            fail_on_error=fail_on_error,
            max_retries=max_retries,
            recover_with_cpu=recover_with_cpu,
        )

        # Preserve empty-sequence records if any were supplied alongside non-empty records
        if empty_record_ids:
            existing_ids = {r["record_id"] for r in collected["records"]}
            for empty_id in empty_record_ids:
                if empty_id not in existing_ids:
                    collected["records"].append({"record_id": empty_id, "matches": []})
                    collected["record_statuses"][empty_id] = {
                        "record_id": empty_id,
                        "complete": True,
                        "completed_chunks": 0,
                        "recovered_chunks": 0,
                        "failed_chunks": 0,
                        "missing_chunks": 0,
                        "status": "completed",
                    }
                    collected["successful_records"].append(empty_id)
            collected["flattened_matches"] = flatten_alignment_results(collected["records"])
            collected["summary"] = summarize_alignment_results(collected["records"])

        processing_duration = time.perf_counter() - stage_start
        post_status = active_scheduler.get_status()
        backend_mode = "cuda" if aligner is not None and aligner is not find_off_targets else "cpu"

        collected["execution_mode"] = post_status["mode"]
        collected["alignment_backend"] = backend_mode
        collected["fallback_used"] = post_status["fallback_active"]
        collected["scheduler_status"] = post_status
        collected["chunk_count"] = len(workload_chunks)
        collected["processed_chunks"] = collected["completed_tasks"]
        collected["processing_duration_seconds"] = processing_duration
        collected["task_completion"] = _build_task_completion_metrics(collected)
        collected["load_balance_summary"] = {
            "balanced": balance_workload,
            "per_worker_assigned_tasks": collected["worker_monitoring"]["per_worker_assigned_tasks"],
        }
        return collected
    finally:
        if owns_scheduler:
            shutdown_dask_scheduler(active_scheduler)


def _is_gpu_memory_error(error_text: str) -> bool:
    """Return True if an error message indicates GPU VRAM exhaustion or OOM."""
    lowered = error_text.lower()
    return any(
        marker in lowered
        for marker in ("out of memory", "oom", "cuda_error_out_of_memory", "memoryerror")
    )


def execute_distributed_cuda_alignment(
    sequences_or_records: Iterable[str | dict[str, Any]] | str,
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    chunk_size: Optional[int] = None,
    config: Optional[DaskSchedulerConfig | dict[str, Any]] = None,
    scheduler: Optional[DaskSchedulerManager] = None,
    gpu_aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]] = None,
    gpu_diagnostics: Optional[dict[str, Any]] = None,
    cuda_available_check: Optional[Callable[[], bool]] = None,
    use_gpu: bool = True,
    execution_mode: str = "auto",
    allow_cpu_fallback: bool = True,
    max_retries: int = 0,
    fail_on_error: bool = False,
    balance_workload: bool = True,
    retry_smaller_chunk_on_oom: bool = True,
) -> dict[str, Any]:
    """Execute distributed Dask alignment with CUDA worker coordination and CPU fallback.

    Selects CUDA when a compatible GPU and aligner are available, routes chunks
    to GPU-capable Dask workers (without assuming every worker has a GPU),
    retries with smaller chunks on GPU OOM when possible, and falls back to CPU
    alignment with an explicit reason if CUDA is unavailable or fails.
    """
    mode_info = select_execution_mode(
        use_gpu=use_gpu,
        execution_mode=execution_mode,
        gpu_aligner=gpu_aligner,
        gpu_diagnostics=gpu_diagnostics,
        cuda_available_check=cuda_available_check,
    )

    selected_mode = mode_info["selected_mode"]
    fallback_occurred = mode_info["fallback_occurred"]
    fallback_reason = mode_info["fallback_reason"]

    if mode_info["requested_mode"] == "cuda" and selected_mode != "cuda" and not allow_cpu_fallback:
        raise RuntimeError(fallback_reason or "CUDA execution requested but unavailable.")

    if selected_mode == "cuda":
        active_gpu_aligner = mode_info["gpu_aligner"]
        effective_chunk = chunk_size if chunk_size is not None else (
            scheduler.config.chunk_size if scheduler is not None else (
                config.chunk_size if isinstance(config, DaskSchedulerConfig) else DEFAULT_CHUNK_SIZE
            )
        )
        try:
            outcome = execute_distributed_sequence_alignment(
                sequences_or_records=sequences_or_records,
                guide_sequence=guide_sequence,
                max_mismatches=max_mismatches,
                chunk_size=effective_chunk,
                config=config,
                scheduler=scheduler,
                aligner=active_gpu_aligner,
                fail_on_error=False,
                max_retries=max_retries,
                recover_with_cpu=allow_cpu_fallback,
                balance_workload=balance_workload,
                prefer_gpu_workers=True,
            )

            # Retry once with halved chunk_size if GPU OOM occurred and smaller chunks are possible
            if (
                outcome["status"] == "Failed"
                and retry_smaller_chunk_on_oom
                and effective_chunk > 1
                and any(_is_gpu_memory_error(e.get("error", "")) for e in outcome.get("errors", []))
            ):
                reduced_chunk = max(1, effective_chunk // 2)
                logger.warning(
                    "GPU memory error encountered at chunk_size=%s; retrying with reduced chunk_size=%s.",
                    effective_chunk,
                    reduced_chunk,
                )
                outcome = execute_distributed_sequence_alignment(
                    sequences_or_records=sequences_or_records,
                    guide_sequence=guide_sequence,
                    max_mismatches=max_mismatches,
                    chunk_size=reduced_chunk,
                    config=config,
                    scheduler=scheduler,
                    aligner=active_gpu_aligner,
                    fail_on_error=False,
                    max_retries=max_retries,
                    recover_with_cpu=allow_cpu_fallback,
                    balance_workload=balance_workload,
                    prefer_gpu_workers=True,
                )

            # Check if CUDA chunk execution recovered some/all chunks via CPU or failed completely
            if outcome["status"] == "Failed":
                first_err = (
                    outcome["errors"][0]["error"]
                    if outcome.get("errors")
                    else "All CUDA distributed tasks failed."
                )
                if not allow_cpu_fallback:
                    if fail_on_error:
                        raise RuntimeError(first_err)
                    outcome["alignment_mode"] = "cuda"
                    outcome["requested_mode"] = mode_info["requested_mode"]
                    outcome["fallback_occurred"] = False
                    outcome["fallback_reason"] = None
                    outcome["mode_selection"] = mode_info
                    outcome["cpu_duration_seconds"] = None
                    outcome["gpu_duration_seconds"] = outcome["processing_duration_seconds"]
                    return outcome

                # Full fallback to CPU distributed alignment with explicit reporting
                fallback_reason = f"CUDA chunk execution failed ({first_err}); fell back to CPU execution."
                fallback_occurred = True
                selected_mode = "cpu"
            else:
                # Some chunks might have used CPU recovery during _attempt_task_recovery
                if outcome.get("recovered_tasks", 0) > 0:
                    fallback_occurred = True
                    fallback_reason = (
                        f"{outcome['recovered_tasks']} chunk(s) failed on CUDA and were "
                        "recovered using CPU fallback."
                    )
                if fail_on_error and outcome.get("partial_failure"):
                    raise RuntimeError(outcome["message"])

                outcome["alignment_mode"] = "cuda"
                outcome["requested_mode"] = mode_info["requested_mode"]
                outcome["fallback_occurred"] = fallback_occurred
                outcome["fallback_reason"] = fallback_reason
                outcome["mode_selection"] = mode_info
                outcome["gpu_duration_seconds"] = outcome["processing_duration_seconds"]
                outcome["cpu_duration_seconds"] = None
                return outcome
        except Exception as err:
            if not allow_cpu_fallback:
                raise
            fallback_reason = f"CUDA distributed execution failed ({err}); fell back to CPU execution."
            fallback_occurred = True
            selected_mode = "cpu"

    # CPU mode (requested or fallback)
    cpu_outcome = execute_distributed_sequence_alignment(
        sequences_or_records=sequences_or_records,
        guide_sequence=guide_sequence,
        max_mismatches=max_mismatches,
        chunk_size=chunk_size,
        config=config,
        scheduler=scheduler,
        aligner=None,
        fail_on_error=fail_on_error,
        max_retries=max_retries,
        recover_with_cpu=False,
        balance_workload=balance_workload,
        prefer_gpu_workers=False,
    )
    cpu_outcome["alignment_mode"] = "cpu"
    cpu_outcome["requested_mode"] = mode_info["requested_mode"]
    cpu_outcome["fallback_occurred"] = fallback_occurred
    cpu_outcome["fallback_reason"] = fallback_reason
    cpu_outcome["mode_selection"] = mode_info
    cpu_outcome["cpu_duration_seconds"] = cpu_outcome["processing_duration_seconds"]
    cpu_outcome["gpu_duration_seconds"] = None
    return cpu_outcome


def integrate_distributed_results_with_pipeline(
    distributed_outcome: dict[str, Any],
    parsed_records: Optional[list[dict[str, Any]]] = None,
    memory_estimate: Optional[dict[str, Any]] = None,
    benchmark_results: Optional[dict[str, Any]] = None,
    gpu_diagnostics: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Format collected distributed results into the standard GeneWeaver pipeline payload.

    Preserves record order, ``AlignmentMatch`` structures, and task failure status
    so downstream consumers (such as ``system_report`` and ``dashboard``) can
    distinguish complete vs incomplete alignments cleanly.
    """
    if not isinstance(distributed_outcome, dict) or "records" not in distributed_outcome:
        raise ValueError(
            "distributed_outcome must be a result dict returned by collect_distributed_alignment_results()."
        )

    records_matches = distributed_outcome["records"]
    flattened = distributed_outcome.get("flattened_matches")
    if flattened is None:
        flattened = flatten_alignment_results(records_matches)

    summary = distributed_outcome.get("summary")
    if summary is None:
        summary = summarize_alignment_results(records_matches)

    system_report = generate_system_report(
        benchmark_results=benchmark_results,
        memory_estimate=memory_estimate,
        gpu_diagnostics=gpu_diagnostics,
        distributed_results=distributed_outcome,
    )

    task_status_summary = {
        "total_tasks": distributed_outcome.get("total_tasks", 0),
        "completed_tasks": distributed_outcome.get("completed_tasks", 0),
        "recovered_tasks": distributed_outcome.get("recovered_tasks", 0),
        "failed_tasks": distributed_outcome.get("failed_tasks", 0),
        "missing_tasks": distributed_outcome.get("missing_tasks", 0),
        "partial_failure": distributed_outcome.get("partial_failure", False),
        "is_complete": distributed_outcome.get("is_complete", True),
        "successful_records": list(distributed_outcome.get("successful_records", [])),
        "incomplete_records": list(distributed_outcome.get("incomplete_records", [])),
        "record_statuses": dict(distributed_outcome.get("record_statuses", {})),
        "errors": list(distributed_outcome.get("errors", [])),
    }

    return {
        "records": parsed_records if parsed_records is not None else records_matches,
        "cpu_results": records_matches,
        "distributed_results": records_matches,
        "flattened_results": flattened,
        "alignment_summary": summary,
        "task_status_summary": task_status_summary,
        "worker_monitoring": distributed_outcome.get("worker_monitoring"),
        "memory_estimate": memory_estimate,
        "benchmark_results": benchmark_results,
        "gpu_diagnostics": gpu_diagnostics,
        "system_report": system_report,
        "status": distributed_outcome.get("status", "Completed"),
        "is_complete": distributed_outcome.get("is_complete", True),
        "execution_mode": distributed_outcome.get("execution_mode"),
        "fallback_used": distributed_outcome.get("fallback_used", False),
        "message": distributed_outcome.get("message", ""),
    }


def run_distributed_pipeline_stage(
    records: list[dict[str, Any]],
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    chunk_size: Optional[int] = None,
    config: Optional[DaskSchedulerConfig | dict[str, Any]] = None,
    scheduler: Optional[DaskSchedulerManager] = None,
    max_retries: int = 0,
    recover_with_cpu: bool = False,
    fail_on_error: bool = False,
    benchmark_results: Optional[dict[str, Any]] = None,
    gpu_diagnostics: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Execute distributed alignment over parsed FASTA records and integrate pipeline outputs."""
    if not isinstance(records, list):
        raise ValueError(f"records must be a list of FASTA record dicts, got {type(records).__name__}.")

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    effective_chunk_size = (
        chunk_size
        if chunk_size is not None
        else (
            scheduler.config.chunk_size
            if scheduler is not None
            else (
                config.chunk_size
                if isinstance(config, DaskSchedulerConfig)
                else DEFAULT_CHUNK_SIZE
            )
        )
    )

    distributed_outcome = execute_distributed_sequence_alignment(
        sequences_or_records=records,
        guide_sequence=cleaned_guide,
        max_mismatches=max_mismatches,
        chunk_size=effective_chunk_size,
        config=config,
        scheduler=scheduler,
        fail_on_error=fail_on_error,
        max_retries=max_retries,
        recover_with_cpu=recover_with_cpu,
    )

    memory_estimate = estimate_records_memory(
        records=records,
        guide_sequence=cleaned_guide,
        chunk_size=effective_chunk_size,
        bytes_per_base=1,
        available_vram_bytes=gpu_diagnostics.get("free_bytes") if isinstance(gpu_diagnostics, dict) else None,
    )

    return integrate_distributed_results_with_pipeline(
        distributed_outcome=distributed_outcome,
        parsed_records=records,
        memory_estimate=memory_estimate,
        benchmark_results=benchmark_results,
        gpu_diagnostics=gpu_diagnostics,
    )
