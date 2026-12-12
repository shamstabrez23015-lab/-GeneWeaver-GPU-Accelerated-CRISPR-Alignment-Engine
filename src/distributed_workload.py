"""Distributed DNA sequence workload preparation, submission, and collection."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

try:
    from src.config import DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from src.cpu_alignment import find_off_targets, validate_dna_sequence
    from src.dask_scheduler import (
        DaskSchedulerManager,
        initialize_dask_scheduler,
        shutdown_dask_scheduler,
    )
    from src.models import AlignmentMatch
except (ImportError, ModuleNotFoundError):
    from config import DEFAULT_MAX_MISMATCHES, DaskSchedulerConfig
    from cpu_alignment import find_off_targets, validate_dna_sequence
    from dask_scheduler import (
        DaskSchedulerManager,
        initialize_dask_scheduler,
        shutdown_dask_scheduler,
    )
    from models import AlignmentMatch


_SEQUENCE_KEYS = ("sequence", "chunk_sequence", "chunk", "seq")
_START_KEYS = ("start", "start_index", "start_pos", "offset")
_END_KEYS = ("end", "end_index", "end_pos")
_CHUNK_ID_KEYS = ("chunk_id", "chunk_index", "index")


def _extract_first_key(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first present non-None value for any key in ``keys``, else None."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _normalize_single_chunk(
    raw_chunk: str | dict[str, Any],
    task_index: int,
    default_record_id: str,
) -> dict[str, Any]:
    """Normalize a raw sequence string or chunk dictionary into a worker payload."""
    if isinstance(raw_chunk, str):
        cleaned_seq = validate_dna_sequence(raw_chunk)
        seq_len = len(cleaned_seq)
        return {
            "task_id": task_index,
            "record_id": default_record_id,
            "chunk_id": task_index,
            "start": 0,
            "end": seq_len,
            "sequence": cleaned_seq,
            "original_length": seq_len,
            "metadata": {},
        }

    if not isinstance(raw_chunk, dict):
        raise ValueError(
            f"Chunk at index {task_index} must be a str or dict, "
            f"got {type(raw_chunk).__name__}."
        )

    raw_seq = _extract_first_key(raw_chunk, _SEQUENCE_KEYS)
    if raw_seq is None or not isinstance(raw_seq, str):
        raise ValueError(
            f"Chunk at index {task_index} is missing a valid string sequence field "
            f"(expected one of {_SEQUENCE_KEYS})."
        )

    cleaned_seq = validate_dna_sequence(raw_seq)
    seq_len = len(cleaned_seq)

    record_id = raw_chunk.get("record_id")
    if record_id is None:
        record_id = default_record_id
    elif not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(
            f"Chunk at index {task_index} has invalid 'record_id': {record_id!r}."
        )

    raw_chunk_id = _extract_first_key(raw_chunk, _CHUNK_ID_KEYS)
    if raw_chunk_id is None:
        chunk_id = task_index
    elif isinstance(raw_chunk_id, bool) or not isinstance(raw_chunk_id, int) or raw_chunk_id < 0:
        raise ValueError(
            f"Chunk at index {task_index} has invalid chunk identifier: {raw_chunk_id!r}."
        )
    else:
        chunk_id = raw_chunk_id

    raw_start = _extract_first_key(raw_chunk, _START_KEYS)
    if raw_start is None:
        start = 0
    elif isinstance(raw_start, bool) or not isinstance(raw_start, int) or raw_start < 0:
        raise ValueError(
            f"Chunk at index {task_index} has invalid start offset: {raw_start!r}."
        )
    else:
        start = raw_start

    raw_end = _extract_first_key(raw_chunk, _END_KEYS)
    if raw_end is None:
        end = start + seq_len
    elif isinstance(raw_end, bool) or not isinstance(raw_end, int) or raw_end < start:
        raise ValueError(
            f"Chunk at index {task_index} has invalid end offset: {raw_end!r}."
        )
    else:
        end = raw_end

    reserved = set(_SEQUENCE_KEYS) | set(_START_KEYS) | set(_END_KEYS) | set(_CHUNK_ID_KEYS) | {"record_id"}
    metadata = {k: v for k, v in raw_chunk.items() if k not in reserved}

    return {
        "task_id": task_index,
        "record_id": record_id,
        "chunk_id": chunk_id,
        "start": start,
        "end": end,
        "sequence": cleaned_seq,
        "original_length": seq_len,
        "metadata": metadata,
    }


def prepare_workload_chunks(
    chunks: Iterable[str | dict[str, Any]],
    default_record_id: str = "record_0",
) -> list[dict[str, Any]]:
    """Prepare DNA sequence chunks for independent distributed processing.

    Accepts chunk outputs from an existing chunking module (chunk dicts, FASTA
    record dicts, or plain sequence strings), validates DNA sequences using
    ``validate_dna_sequence()``, and produces self-contained task dictionaries
    without mutating the input data.

    Args:
        chunks: Iterable of DNA chunk dicts or DNA sequence strings.
        default_record_id: Fallback record identifier if a chunk omits ``record_id``.

    Returns:
        List of normalized, picklable workload chunk dictionaries.

    Raises:
        ValueError: If ``chunks`` is not iterable (or is a bare string/dict),
                    if ``default_record_id`` is empty, or if any chunk is malformed
                    or contains invalid DNA characters.
    """
    if isinstance(chunks, (str, bytes, dict)):
        raise ValueError(
            f"chunks must be a sequence/iterable of chunks, not a single {type(chunks).__name__}."
        )
    if not isinstance(default_record_id, str) or not default_record_id.strip():
        raise ValueError("default_record_id must be a non-empty string.")

    chunk_list = list(chunks)
    if not chunk_list:
        return []

    return [
        _normalize_single_chunk(item, idx, default_record_id)
        for idx, item in enumerate(chunk_list)
    ]


def process_sequence_chunk(
    chunk_task: dict[str, Any],
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]] = None,
) -> dict[str, Any]:
    """Execute sequence alignment for a single independent workload chunk.

    Reuses ``src.cpu_alignment.find_off_targets()`` (or a supplied ``aligner``)
    and offsets match coordinates back into global record coordinates.

    Args:
        chunk_task: Normalized workload chunk dictionary from ``prepare_workload_chunks``.
        guide_sequence: Query CRISPR guide sequence.
        max_mismatches: Maximum allowable mismatches (default: 3).
        aligner: Optional alignment callable matching ``find_off_targets`` signature.

    Returns:
        Dictionary containing ``task_id``, ``record_id``, ``chunk_id``, ``start``,
        ``end``, and global-coordinate ``matches`` (list of ``AlignmentMatch``).
    """
    if not isinstance(chunk_task, dict):
        raise ValueError(f"chunk_task must be a dict, got {type(chunk_task).__name__}.")
    if "sequence" not in chunk_task or "start" not in chunk_task:
        raise ValueError("chunk_task must contain 'sequence' and 'start' fields.")

    align_fn = aligner if aligner is not None else find_off_targets
    if not callable(align_fn):
        raise ValueError("aligner must be callable when provided.")

    chunk_start = int(chunk_task["start"])
    local_matches = align_fn(
        chunk_task["sequence"],
        guide_sequence,
        max_mismatches,
    )

    global_matches = [
        AlignmentMatch(
            start=chunk_start + match.start,
            end=chunk_start + match.end,
            matched_sequence=match.matched_sequence,
            mismatch_count=match.mismatch_count,
            mismatch_positions=list(match.mismatch_positions),
        )
        for match in local_matches
    ]

    return {
        "task_id": chunk_task.get("task_id", 0),
        "record_id": chunk_task.get("record_id", "record_0"),
        "chunk_id": chunk_task.get("chunk_id", 0),
        "start": chunk_start,
        "end": int(chunk_task.get("end", chunk_start + len(chunk_task["sequence"]))),
        "matches": global_matches,
    }


def submit_sequence_workload(
    scheduler: DaskSchedulerManager,
    workload_chunks: list[dict[str, Any]],
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]] = None,
) -> list[Any]:
    """Submit normalized sequence chunk tasks to a DaskSchedulerManager.

    Args:
        scheduler: Started ``DaskSchedulerManager`` instance (Dask or CPU fallback).
        workload_chunks: List of chunk dictionaries from ``prepare_workload_chunks()``.
        guide_sequence: Query CRISPR guide DNA sequence.
        max_mismatches: Maximum allowable mismatches (default: 3).
        aligner: Optional custom alignment function for each chunk.

    Returns:
        List of submitted task futures (Dask Futures or ``LocalFuture``s).

    Raises:
        ValueError: If inputs, guide sequence, or mismatch threshold are invalid.
        RuntimeError: If the scheduler is not started and not in fallback mode.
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

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    if not workload_chunks:
        return []

    futures: list[Any] = []
    for chunk_task in workload_chunks:
        future = scheduler.submit(
            process_sequence_chunk,
            chunk_task,
            cleaned_guide,
            max_mismatches,
            aligner,
        )
        futures.append(future)

    return futures


def collect_workload_results(
    scheduler: DaskSchedulerManager,
    futures: list[Any],
    merge_by_record: bool = True,
    deduplicate: bool = True,
) -> list[dict[str, Any]]:
    """Gather completed chunk alignment results and aggregate them safely.

    When ``merge_by_record`` is True (the default), results are grouped by
    ``record_id`` in original record order, sorted by genomic position, and
    deduplicated across overlapping chunk boundaries—matching the output structure
    of ``find_off_targets_in_records()``.

    Args:
        scheduler: ``DaskSchedulerManager`` used to submit the futures.
        futures: List of futures returned by ``submit_sequence_workload()``.
        merge_by_record: If True, merge chunk matches per ``record_id``.
        deduplicate: If True while merging, remove duplicate boundary matches.

    Returns:
        Aggregated list of record dictionaries ``[{"record_id": ..., "matches": [...]}]``
        (or per-chunk result dictionaries if ``merge_by_record=False``).
    """
    if not isinstance(scheduler, DaskSchedulerManager):
        raise ValueError(
            f"scheduler must be a DaskSchedulerManager, got {type(scheduler).__name__}."
        )
    if not isinstance(futures, list):
        raise ValueError(f"futures must be a list, got {type(futures).__name__}.")
    if not futures:
        return []

    chunk_results = scheduler.gather(futures)
    ordered_chunks = sorted(chunk_results, key=lambda item: item.get("task_id", 0))

    if not merge_by_record:
        return ordered_chunks

    grouped: dict[str, list[AlignmentMatch]] = {}
    record_order: list[str] = []

    for chunk_res in ordered_chunks:
        rec_id = chunk_res["record_id"]
        if rec_id not in grouped:
            grouped[rec_id] = []
            record_order.append(rec_id)
        grouped[rec_id].extend(chunk_res.get("matches", []))

    merged_results: list[dict[str, Any]] = []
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

        merged_results.append({
            "record_id": rec_id,
            "matches": matches,
        })

    return merged_results


def run_distributed_alignment(
    chunks: Iterable[str | dict[str, Any]],
    guide_sequence: str,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    config: Optional[DaskSchedulerConfig | dict[str, Any]] = None,
    scheduler: Optional[DaskSchedulerManager] = None,
    aligner: Optional[Callable[[str, str, int], list[AlignmentMatch]]] = None,
    default_record_id: str = "record_0",
) -> dict[str, Any]:
    """High-level helper to prepare, submit, and collect distributed sequence alignment.

    Reuses an existing ``scheduler`` if supplied; otherwise initializes a temporary
    ``DaskSchedulerManager`` using ``config`` and shuts it down upon completion.
    """
    if isinstance(max_mismatches, bool) or not isinstance(max_mismatches, int) or max_mismatches < 0:
        raise ValueError(f"max_mismatches must be a non-negative integer, got {max_mismatches!r}.")

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    workload_chunks = prepare_workload_chunks(chunks, default_record_id=default_record_id)

    owns_scheduler = scheduler is None
    active_scheduler = scheduler if scheduler is not None else initialize_dask_scheduler(config)

    try:
        status = active_scheduler.get_status()
        if not workload_chunks:
            return {
                "results": [],
                "chunk_count": 0,
                "task_count": 0,
                "execution_mode": status["mode"],
                "fallback_used": status["fallback_active"],
                "scheduler_status": status,
            }

        futures = submit_sequence_workload(
            scheduler=active_scheduler,
            workload_chunks=workload_chunks,
            guide_sequence=cleaned_guide,
            max_mismatches=max_mismatches,
            aligner=aligner,
        )
        results = collect_workload_results(active_scheduler, futures)

        return {
            "results": results,
            "chunk_count": len(workload_chunks),
            "task_count": len(futures),
            "execution_mode": status["mode"],
            "fallback_used": status["fallback_active"],
            "scheduler_status": status,
        }
    finally:
        if owns_scheduler:
            shutdown_dask_scheduler(active_scheduler)
