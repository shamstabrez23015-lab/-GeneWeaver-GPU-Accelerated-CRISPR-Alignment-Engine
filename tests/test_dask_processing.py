"""Unit tests for Week 3 Day 2 Dask distributed sequence processing."""

import copy
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path when running pytest directly without python -m
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from src.config import DaskSchedulerConfig
from src.cpu_alignment import find_off_targets_in_records
from src.dask_processing import (
    collect_distributed_alignment_results,
    execute_distributed_sequence_alignment,
    partition_sequence_into_chunks,
    partition_workload_for_dask,
    submit_distributed_alignment_tasks,
)
from src.dask_scheduler import DaskSchedulerManager, LocalFuture
from src.models import AlignmentMatch


# ============================================================================
# TASK 1 Tests: Sequence Partitioning
# ============================================================================


def test_partition_sequence_into_chunks_with_overlap():
    """Test dividing a sequence into overlapping chunks while preserving positions."""
    seq = "ATGCATGCATGCATGCATGCATGCA"  # length 25
    chunks = partition_sequence_into_chunks(
        sequence=seq,
        chunk_size=10,
        overlap=3,
        record_id="chr1",
        metadata={"description": "Test chromosome 1"},
    )

    assert len(chunks) == 3
    assert [(c["start"], c["end"]) for c in chunks] == [(0, 13), (10, 23), (20, 25)]
    assert [c["chunk_id"] for c in chunks] == [0, 1, 2]
    assert all(c["record_id"] == "chr1" for c in chunks)
    assert all(c["metadata"]["total_chunks"] == 3 for c in chunks)
    assert all(c["metadata"]["description"] == "Test chromosome 1" for c in chunks)
    for c in chunks:
        assert c["sequence"] == seq[c["start"] : c["end"]]


def test_partition_workload_multiple_records_preserves_order():
    """Test partitioning multiple FASTA-style record dicts in original order."""
    records = [
        {"record_id": "chr_alpha", "description": "Alpha", "sequence": "ATGCATGCAT"},
        {"record_id": "chr_beta", "description": "Beta", "sequence": "GGGGCCCC"},
    ]
    snapshot = copy.deepcopy(records)

    chunks = partition_workload_for_dask(
        inputs=records,
        chunk_size=6,
        guide_length=4,  # overlap = 3
    )

    assert records == snapshot
    assert [c["task_id"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0]["record_id"] == "chr_alpha"
    assert chunks[-1]["record_id"] == "chr_beta"
    assert chunks[0]["metadata"]["description"] == "Alpha"
    assert chunks[-1]["metadata"]["description"] == "Beta"


def test_partition_with_external_chunker_integration():
    """Test integrating an external chunking callable without duplicating FASTA logic."""
    def mock_external_chunker(sequence: str, chunk_size: int, overlap: int) -> list[dict]:
        return [
            {"chunk_id": 0, "start": 0, "end": 6, "sequence": sequence[0:6]},
            {"chunk_id": 1, "start": 4, "end": 8, "sequence": sequence[4:8]},
        ]

    chunks = partition_workload_for_dask(
        inputs=[{"record_id": "contig_9", "sequence": "ATGCATGC"}],
        chunk_size=4,
        guide_length=3,
        chunker=mock_external_chunker,
    )

    assert len(chunks) == 2
    assert chunks[0]["record_id"] == "contig_9"
    assert chunks[0]["start"] == 0 and chunks[0]["end"] == 6
    assert chunks[1]["start"] == 4 and chunks[1]["end"] == 8


def test_partition_oversized_pre_chunked_input():
    """Test that oversized pre-chunked inputs are further partitioned with preserved offsets."""
    pre_chunk = [{"record_id": "chr2", "chunk_id": 0, "start": 100, "sequence": "A" * 15}]
    chunks = partition_workload_for_dask(pre_chunk, chunk_size=10, overlap=2)

    assert len(chunks) == 2
    assert (chunks[0]["start"], chunks[0]["end"]) == (100, 112)
    assert (chunks[1]["start"], chunks[1]["end"]) == (110, 115)


def test_partition_empty_and_invalid_inputs():
    """Test empty sequences and invalid partitioning arguments."""
    assert partition_sequence_into_chunks("") == []
    assert partition_sequence_into_chunks("   \n\t ") == []
    assert partition_workload_for_dask("") == []
    assert partition_workload_for_dask([]) == []

    with pytest.raises(ValueError):
        partition_sequence_into_chunks("ATGC", chunk_size=0)

    with pytest.raises(ValueError):
        partition_sequence_into_chunks("ATGC", overlap=-1)

    with pytest.raises(ValueError):
        partition_sequence_into_chunks("ATGCX")

    with pytest.raises(ValueError):
        partition_workload_for_dask({"record_id": "chr1", "sequence": "ATGC"})  # bare dict

    with pytest.raises(ValueError):
        partition_workload_for_dask([{"record_id": "chr1"}])  # missing sequence

    with pytest.raises(ValueError):
        partition_workload_for_dask("ATGC", guide_length=0)


# ============================================================================
# TASK 2 Tests: Distributed Task Submission
# ============================================================================


def test_submit_multiple_tasks_to_mocked_dask_workers():
    """Test submitting multiple sequence chunks using DaskSchedulerConfig."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")

    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {"workers": {"w1": {}, "w2": {}}}

    def _fake_submit(fn, *args, **kwargs):
        fut = MagicMock()
        fut._result = fn(*args, **kwargs)
        return fut

    mock_client.submit.side_effect = _fake_submit
    mock_client.gather.side_effect = lambda futs: [f._result for f in futs]

    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    chunks = partition_workload_for_dask(
        inputs=[{"record_id": "chr1", "sequence": "ATGCATGCATGC"}],
        chunk_size=6,
        guide_length=4,
    )
    cfg = DaskSchedulerConfig.for_local_dev(n_workers=2)

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        with DaskSchedulerManager(cfg) as scheduler:
            submissions = submit_distributed_alignment_tasks(
                scheduler=scheduler,
                workload_chunks=chunks,
                guide_sequence="ATGC",
                max_mismatches=0,
            )

            assert len(submissions) == len(chunks)
            assert all(s["status"] == "submitted" for s in submissions)
            assert mock_client.submit.call_count == len(chunks)

            collected = collect_distributed_alignment_results(scheduler, submissions)

    assert collected["status"] == "Completed"
    assert collected["completed_tasks"] == len(chunks)
    assert [(m.start, m.end) for m in collected["records"][0]["matches"]] == [
        (0, 4),
        (4, 8),
        (8, 12),
    ]


def test_submit_handles_submission_failure_with_cpu_fallback_and_strict():
    """Test handling task submission failures both with CPU fallback and without."""
    chunks = partition_workload_for_dask("ATGCATGC", chunk_size=4, guide_length=4)

    mock_scheduler = DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True))
    mock_scheduler.mode = "local_dask"
    mock_scheduler.client = MagicMock()
    # First chunk succeeds on worker, second chunk raises during submit
    mock_fut_0 = LocalFuture(
        value={
            "task_id": 0,
            "record_id": "record_0",
            "chunk_id": 0,
            "start": 0,
            "end": 7,
            "matches": [AlignmentMatch(0, 4, "ATGC", 0, [])],
        }
    )

    def _flaky_submit(fn, chunk_task, *args, **kwargs):
        if chunk_task["chunk_id"] == 1:
            raise RuntimeError("Worker disconnected during serialization")
        return mock_fut_0

    mock_scheduler.submit = _flaky_submit  # type: ignore[method-assign]

    # Case 1: fallback enabled -> recovers via CPU execution
    subs_fb = submit_distributed_alignment_tasks(
        scheduler=mock_scheduler,
        workload_chunks=chunks,
        guide_sequence="ATGC",
        max_mismatches=0,
        fallback_to_cpu_on_error=True,
    )
    assert subs_fb[0]["status"] == "cpu_fallback"
    assert subs_fb[1]["status"] == "cpu_fallback_after_error"
    assert "Worker disconnected" in subs_fb[1]["error"]

    # Case 2: fallback disabled -> marks submission_failed without crashing
    subs_strict = submit_distributed_alignment_tasks(
        scheduler=mock_scheduler,
        workload_chunks=chunks,
        guide_sequence="ATGC",
        max_mismatches=0,
        fallback_to_cpu_on_error=False,
    )
    assert subs_strict[1]["status"] == "submission_failed"
    assert subs_strict[1]["future"] is None


def test_submit_validation_errors():
    """Test submission rejects unstarted schedulers, empty guides, and bad thresholds."""
    unstarted = DaskSchedulerManager()
    chunks = partition_workload_for_dask("ATGC", chunk_size=4)

    with pytest.raises(RuntimeError):
        submit_distributed_alignment_tasks(unstarted, chunks, "ATGC")

    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        with DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True)) as sched:
            assert submit_distributed_alignment_tasks(sched, [], "ATGC") == []

            with pytest.raises(ValueError):
                submit_distributed_alignment_tasks(sched, chunks, "")

            with pytest.raises(ValueError):
                submit_distributed_alignment_tasks(sched, chunks, "ATGC", max_mismatches=-1)


# ============================================================================
# TASK 3 Tests: Distributed Result Collection & Ordering
# ============================================================================


def test_collect_preserves_original_sequence_and_chunk_order():
    """Test that out-of-order futures are reassembled in original record and task order."""
    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        with DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True)) as sched:
            # Supply tasks out of order by task_id
            submitted_out_of_order = [
                {
                    "task_id": 2,
                    "record_id": "chr_second",
                    "chunk_id": 0,
                    "start": 0,
                    "end": 4,
                    "future": LocalFuture({
                        "task_id": 2,
                        "record_id": "chr_second",
                        "chunk_id": 0,
                        "start": 0,
                        "end": 4,
                        "matches": [AlignmentMatch(0, 4, "ATGC", 0, [])],
                    }),
                },
                {
                    "task_id": 1,
                    "record_id": "chr_first",
                    "chunk_id": 1,
                    "start": 10,
                    "end": 18,
                    "future": LocalFuture({
                        "task_id": 1,
                        "record_id": "chr_first",
                        "chunk_id": 1,
                        "start": 10,
                        "end": 18,
                        "matches": [AlignmentMatch(12, 16, "ATGC", 0, [])],
                    }),
                },
                {
                    "task_id": 0,
                    "record_id": "chr_first",
                    "chunk_id": 0,
                    "start": 0,
                    "end": 10,
                    "future": LocalFuture({
                        "task_id": 0,
                        "record_id": "chr_first",
                        "chunk_id": 0,
                        "start": 0,
                        "end": 10,
                        "matches": [AlignmentMatch(2, 6, "ATGC", 0, [])],
                    }),
                },
            ]

            collected = collect_distributed_alignment_results(sched, submitted_out_of_order)

    assert collected["status"] == "Completed"
    assert [r["record_id"] for r in collected["records"]] == ["chr_first", "chr_second"]
    assert [(m.start, m.end) for m in collected["records"][0]["matches"]] == [(2, 6), (12, 16)]
    assert [c["task_id"] for c in collected["chunk_results"]] == [0, 1, 2]
    assert len(collected["flattened_matches"]) == 3
    assert collected["summary"]["total_records"] == 2
    assert collected["summary"]["total_matches"] == 3


def test_collect_handles_failed_and_missing_task_results_safely():
    """Test partial failures, missing futures, malformed payloads, and strict fail_on_error."""
    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        with DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True)) as sched:
            tasks = [
                {
                    "task_id": 0,
                    "record_id": "chr1",
                    "chunk_id": 0,
                    "start": 0,
                    "end": 4,
                    "future": LocalFuture({
                        "task_id": 0,
                        "record_id": "chr1",
                        "chunk_id": 0,
                        "start": 0,
                        "end": 4,
                        "matches": [AlignmentMatch(0, 4, "ATGC", 0, [])],
                    }),
                },
                {
                    "task_id": 1,
                    "record_id": "chr1",
                    "chunk_id": 1,
                    "start": 4,
                    "end": 8,
                    "future": LocalFuture(error=RuntimeError("Worker crashed")),
                },
                {
                    "task_id": 2,
                    "record_id": "chr2",
                    "chunk_id": 0,
                    "start": 0,
                    "end": 4,
                    "future": None,
                    "status": "missing",
                },
                {
                    "task_id": 3,
                    "record_id": "chr3",
                    "chunk_id": 0,
                    "start": 0,
                    "end": 4,
                    "future": LocalFuture(value={"unexpected": "payload"}),
                },
            ]

            collected = collect_distributed_alignment_results(sched, tasks)

            assert collected["status"] == "CompletedWithErrors"
            assert collected["partial_failure"] is True
            assert collected["total_tasks"] == 4
            assert collected["completed_tasks"] == 1
            assert collected["failed_tasks"] == 1
            assert collected["missing_tasks"] == 2
            assert len(collected["errors"]) == 3
            # Healthy chunk 0 result is preserved
            assert len(collected["records"][0]["matches"]) == 1

            with pytest.raises(RuntimeError):
                collect_distributed_alignment_results(sched, tasks, fail_on_error=True)


def test_collect_empty_and_all_failed_tasks():
    """Test collecting empty submission lists and all-failed task batches."""
    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        with DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True)) as sched:
            empty = collect_distributed_alignment_results(sched, [])
            assert empty["status"] == "Empty"
            assert empty["records"] == []
            assert empty["flattened_matches"] == []
            assert empty["summary"]["total_matches"] == 0

            all_failed = collect_distributed_alignment_results(
                sched,
                [
                    {
                        "task_id": 0,
                        "record_id": "chr1",
                        "chunk_id": 0,
                        "future": None,
                        "status": "submission_failed",
                        "error": "No workers available",
                    }
                ],
            )
            assert all_failed["status"] == "Failed"
            assert all_failed["failed_tasks"] == 1
            assert all_failed["completed_tasks"] == 0


def test_end_to_end_distributed_processing_matches_cpu_baseline():
    """Verify Day 2 distributed processing matches Week 1 CPU alignment results."""
    records = [
        {"record_id": "chr1", "description": "Chr 1", "sequence": "TTATGCGGACGCATGCAA"},
        {"record_id": "chr2", "description": "Chr 2", "sequence": "GGGGGGGG"},
    ]
    guide = "ATGC"
    max_mismatches = 1

    expected = find_off_targets_in_records(records, guide, max_mismatches=max_mismatches)

    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        outcome = execute_distributed_sequence_alignment(
            sequences_or_records=records,
            guide_sequence=guide,
            max_mismatches=max_mismatches,
            chunk_size=6,  # Forces multiple overlapping chunks across chr1 and chr2
        )

    assert outcome["status"] == "Completed"
    assert outcome["fallback_used"] is True
    assert outcome["chunk_count"] > 2
    assert outcome["records"] == expected
    assert outcome["summary"]["total_records"] == 2
    assert outcome["summary"]["total_matches"] == sum(len(r["matches"]) for r in expected)
