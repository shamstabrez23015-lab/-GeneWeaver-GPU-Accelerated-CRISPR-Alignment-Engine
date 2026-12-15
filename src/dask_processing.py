"""Dask distributed sequence partitioning, task submission, and result collection."""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable, Optional

try:
    from src.alignment_report import flatten_alignment_results, summarize_alignment_results
    from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from src.cpu_alignment import validate_dna_sequence
    from src.dask_scheduler import (
        DaskSchedulerManager,
        LocalFuture,
        initialize_dask_scheduler,
        shutdown_dask_scheduler,
    )
    from src.distributed_workload import prepare_workload_chunks, process_sequence_chunk
    from src.memory_audit import estimate_alignment_memory
    from src.models import AlignmentMatch
    from src.system_report import generate_system_report
except (ImportError, ModuleNotFoundError):
    from alignment_report import flatten_alignment_results, summarize_alignment_results
    from config import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from cpu_alignment import validate_dna_sequence
    from dask_scheduler import (
        DaskSchedulerManager,
        LocalFuture,
        initialize_dask_scheduler,
        shutdown_dask_scheduler,
    )
    from distributed_workload import prepare_workload_chunks, process_sequence_chunk
    from memory_audit import estimate_alignment_memory
    from models import AlignmentMatch
    from system_report import generate_system_report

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


def submit_distributed_alignment_tasks(
    scheduler: DaskSchedulerManager,
    workload_chunks: list[dict[str, Any]],
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]] = None,
    fallback_to_cpu_on_error: Optional[bool] = None,
) -> list[dict[str, Any]]:
    """Submit partitioned sequence chunks to Dask workers with failure handling.

    Uses the existing ``DaskSchedulerManager`` and its ``DaskSchedulerConfig``.
    Supports local distributed execution, remote clusters, and CPU fallback
    if task submission fails and fallback is enabled.

    Args:
        scheduler: Started ``DaskSchedulerManager`` instance.
        workload_chunks: Partitioned chunk dictionaries from ``partition_workload_for_dask``.
        guide_sequence: Query CRISPR guide DNA sequence.
        max_mismatches: Maximum allowable base mismatches (default: 3).
        aligner: Optional custom alignment function matching ``find_off_targets``.
        fallback_to_cpu_on_error: Override ``scheduler.config.allow_cpu_fallback``
            when handling individual task submission errors.

    Returns:
        List of submission tracking dictionaries preserving input chunk order.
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

    submissions: list[dict[str, Any]] = []

    for idx, chunk_task in enumerate(workload_chunks):
        if not isinstance(chunk_task, dict) or "sequence" not in chunk_task or "start" not in chunk_task:
            raise ValueError(
                f"Workload chunk at index {idx} is malformed; expected dict with 'sequence' and 'start'."
            )

        task_id = chunk_task.get("task_id", idx)
        record_id = chunk_task.get("record_id", "record_0")
        chunk_id = chunk_task.get("chunk_id", idx)
        start = chunk_task["start"]
        end = chunk_task.get("end", start + len(chunk_task["sequence"]))

        try:
            future = scheduler.submit(
                process_sequence_chunk,
                chunk_task,
                cleaned_guide,
                max_mismatches,
                aligner,
            )
            status = "cpu_fallback" if isinstance(future, LocalFuture) else "submitted"
            submissions.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "start": start,
                "end": end,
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
                    "task_id": task_id,
                    "record_id": record_id,
                    "chunk_id": chunk_id,
                    "start": start,
                    "end": end,
                    "future": fallback_future,
                    "status": "cpu_fallback_after_error",
                    "error": str(err),
                })
            else:
                submissions.append({
                    "task_id": task_id,
                    "record_id": record_id,
                    "chunk_id": chunk_id,
                    "start": start,
                    "end": end,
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


def collect_distributed_alignment_results(
    scheduler: DaskSchedulerManager,
    submitted_tasks: list[dict[str, Any]],
    deduplicate: bool = True,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Collect results from distributed tasks, preserving order and handling failures.

    Gathers per-task outputs safely so an individual failed or missing task does
    not crash collection of healthy chunks. Produces record-grouped results,
    flattened dashboard rows, and alignment summary metrics ready for the
    existing GeneWeaver alignment pipeline.

    Args:
        scheduler: ``DaskSchedulerManager`` used for the tasks.
        submitted_tasks: List of submission dicts from ``submit_distributed_alignment_tasks``.
        deduplicate: Remove duplicate boundary matches across overlapping chunks.
        fail_on_error: If True, raise ``RuntimeError`` when any task failed or is missing.

    Returns:
        Dictionary containing:
            - records (list[dict]): ``[{"record_id": ..., "matches": [AlignmentMatch, ...]}]``
            - flattened_matches (list[dict]): Output of ``flatten_alignment_results(records)``
            - summary (dict): Output of ``summarize_alignment_results(records)``
            - chunk_results (list[dict]): Ordered per-chunk execution records
            - total_tasks (int)
            - completed_tasks (int)
            - failed_tasks (int)
            - missing_tasks (int)
            - errors (list[dict])
            - partial_failure (bool)
            - status (str): ``"Completed"``, ``"CompletedWithErrors"``, ``"Failed"``, or ``"Empty"``
    """
    if not isinstance(scheduler, DaskSchedulerManager):
        raise ValueError(
            f"scheduler must be a DaskSchedulerManager, got {type(scheduler).__name__}."
        )
    if not isinstance(submitted_tasks, list):
        raise ValueError(
            f"submitted_tasks must be a list, got {type(submitted_tasks).__name__}."
        )

    if not submitted_tasks:
        empty_records: list[dict[str, Any]] = []
        return {
            "records": empty_records,
            "flattened_matches": [],
            "summary": summarize_alignment_results(empty_records),
            "chunk_results": [],
            "total_tasks": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "missing_tasks": 0,
            "errors": [],
            "partial_failure": False,
            "status": "Empty",
        }

    ordered_tasks = sorted(
        enumerate(submitted_tasks),
        key=lambda pair: pair[1].get("task_id", pair[0]) if isinstance(pair[1], dict) else pair[0],
    )

    chunk_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    grouped: dict[str, list[AlignmentMatch]] = {}
    record_order: list[str] = []

    completed_tasks = 0
    failed_tasks = 0
    missing_tasks = 0

    for idx, task_entry in ordered_tasks:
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

        if record_id not in grouped:
            grouped[record_id] = []
            record_order.append(record_id)

        if future is None:
            if task_entry.get("status") == "submission_failed":
                failed_tasks += 1
                err_msg = task_entry.get("error") or "Task submission failed."
                stage = "submission"
            else:
                missing_tasks += 1
                err_msg = task_entry.get("error") or "Task future is missing."
                stage = "collection"

            errors.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "stage": stage,
                "error": err_msg,
            })
            chunk_results.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "start": task_entry.get("start", 0),
                "end": task_entry.get("end", 0),
                "matches": [],
                "status": "failed" if stage == "submission" else "missing",
                "error": err_msg,
            })
            continue

        try:
            res = _resolve_single_future(scheduler, future)
            if not isinstance(res, dict) or "matches" not in res or res["matches"] is None:
                missing_tasks += 1
                err_msg = "Task returned missing or malformed result payload."
                errors.append({
                    "task_id": task_id,
                    "record_id": record_id,
                    "chunk_id": chunk_id,
                    "stage": "collection",
                    "error": err_msg,
                })
                chunk_results.append({
                    "task_id": task_id,
                    "record_id": record_id,
                    "chunk_id": chunk_id,
                    "start": task_entry.get("start", 0),
                    "end": task_entry.get("end", 0),
                    "matches": [],
                    "status": "missing",
                    "error": err_msg,
                })
                continue

            matches = list(res["matches"])
            grouped[record_id].extend(matches)
            completed_tasks += 1
            chunk_results.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "start": res.get("start", task_entry.get("start", 0)),
                "end": res.get("end", task_entry.get("end", 0)),
                "matches": matches,
                "status": "completed",
                "error": None,
            })
        except Exception as err:
            failed_tasks += 1
            err_msg = str(err)
            errors.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "stage": "execution",
                "error": err_msg,
            })
            chunk_results.append({
                "task_id": task_id,
                "record_id": record_id,
                "chunk_id": chunk_id,
                "start": task_entry.get("start", 0),
                "end": task_entry.get("end", 0),
                "matches": [],
                "status": "failed",
                "error": err_msg,
            })

    if fail_on_error and (failed_tasks > 0 or missing_tasks > 0):
        raise RuntimeError(
            f"Distributed alignment failed with {failed_tasks} failed and "
            f"{missing_tasks} missing task(s): {errors[0]['error']}"
        )

    records: list[dict[str, Any]] = []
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

    total_tasks = len(submitted_tasks)
    partial_failure = (failed_tasks > 0 or missing_tasks > 0)

    if not partial_failure:
        overall_status = "Completed"
    elif completed_tasks > 0:
        overall_status = "CompletedWithErrors"
    else:
        overall_status = "Failed"

    return {
        "records": records,
        "flattened_matches": flatten_alignment_results(records),
        "summary": summarize_alignment_results(records),
        "chunk_results": chunk_results,
        "total_tasks": total_tasks,
        "completed_tasks": completed_tasks,
        "failed_tasks": failed_tasks,
        "missing_tasks": missing_tasks,
        "errors": errors,
        "partial_failure": partial_failure,
        "status": overall_status,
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
) -> dict[str, Any]:
    """Run Day 2 Dask partitioning, task submission, and result collection end to end.

    Reuses ``DaskSchedulerConfig``, ``DaskSchedulerManager``, and the existing
    alignment/reporting interfaces while keeping CPU fallback available.
    """
    if isinstance(max_mismatches, bool) or not isinstance(max_mismatches, int) or max_mismatches < 0:
        raise ValueError(f"max_mismatches must be a non-negative integer, got {max_mismatches!r}.")

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    effective_config = (
        scheduler.config
        if scheduler is not None
        else (
            config
            if isinstance(config, DaskSchedulerConfig)
            else (DaskSchedulerConfig(**config) if isinstance(config, dict) else DaskSchedulerConfig())
        )
    )

    workload_chunks = partition_workload_for_dask(
        inputs=sequences_or_records,
        chunk_size=chunk_size,
        guide_length=len(cleaned_guide),
        config=effective_config,
        default_record_id=default_record_id,
        chunker=chunker,
    )

    owns_scheduler = scheduler is None
    active_scheduler = scheduler if scheduler is not None else initialize_dask_scheduler(effective_config)

    try:
        scheduler_status = active_scheduler.get_status()
        submissions = submit_distributed_alignment_tasks(
            scheduler=active_scheduler,
            workload_chunks=workload_chunks,
            guide_sequence=cleaned_guide,
            max_mismatches=max_mismatches,
            aligner=aligner,
        )
        collected = collect_distributed_alignment_results(
            scheduler=active_scheduler,
            submitted_tasks=submissions,
            deduplicate=True,
            fail_on_error=fail_on_error,
        )
        collected["execution_mode"] = scheduler_status["mode"]
        collected["fallback_used"] = scheduler_status["fallback_active"]
        collected["scheduler_status"] = scheduler_status
        collected["chunk_count"] = len(workload_chunks)
        return collected
    finally:
        if owns_scheduler:
            shutdown_dask_scheduler(active_scheduler)
