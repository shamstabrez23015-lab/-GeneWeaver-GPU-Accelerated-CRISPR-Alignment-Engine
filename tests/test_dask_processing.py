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
        fut._result = fn(*args)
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


# ============================================================================
# Day 3 & Day 4 Tests: Balancing, Monitoring, Recovery, Optimization, Pipeline
# ============================================================================


def test_plan_balanced_chunk_distribution_avoids_overloading_single_worker():
    """Test LPT load balancing spreads large and small chunks evenly across workers."""
    from src.dask_processing import plan_balanced_chunk_distribution

    chunks = [
        {"task_id": 0, "record_id": "chr1", "sequence": "A" * 100},
        {"task_id": 1, "record_id": "chr1", "sequence": "A" * 100},
        {"task_id": 2, "record_id": "chr2", "sequence": "A" * 50},
        {"task_id": 3, "record_id": "chr2", "sequence": "A" * 50},
    ]
    workers = [
        {"worker": "tcp://w1:1", "nthreads": 1},
        {"worker": "tcp://w2:1", "nthreads": 1},
    ]

    plan = plan_balanced_chunk_distribution(chunks, workers)
    assert plan["worker_loads"]["tcp://w1:1"] == 150
    assert plan["worker_loads"]["tcp://w2:1"] == 150
    assert plan["worker_chunk_counts"]["tcp://w1:1"] == 2
    assert plan["worker_chunk_counts"]["tcp://w2:1"] == 2
    assert len(plan["assignments"]) == 4


def test_batched_gather_optimization_and_worker_balancing_with_mocked_dask():
    """Test batched gather (single RPC) and balanced worker placement on mocked Dask."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")

    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {
        "workers": {
            "tcp://w1:8001": {"name": "w1", "nthreads": 1},
            "tcp://w2:8002": {"name": "w2", "nthreads": 1},
        }
    }

    submitted_workers = []

    def _fake_submit(fn, *args, **kwargs):
        submitted_workers.append(kwargs.get("workers"))
        fut = MagicMock(status="finished")
        fut._result = fn(*args)
        return fut

    mock_client.submit.side_effect = _fake_submit
    mock_client.gather.side_effect = lambda futs: [f._result for f in futs]
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    records = [
        {"record_id": "chr1", "sequence": "ATGCATGCATGCATGC"},
    ]

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        outcome = execute_distributed_sequence_alignment(
            sequences_or_records=records,
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=6,
            balance_workload=True,
        )

    assert outcome["status"] == "Completed"
    assert outcome["is_complete"] is True
    assert mock_client.submit.call_count == outcome["total_tasks"]
    # Multiple chunks were submitted across both workers rather than overloading one
    flat_workers = [w[0] for w in submitted_workers if w]
    assert set(flat_workers) == {"tcp://w1:8001", "tcp://w2:8002"}
    # Batched gather optimization: 1 gather call for all chunks in healthy run
    assert mock_client.gather.call_count == 1
    assert outcome["worker_monitoring"]["completed_tasks"] == outcome["total_tasks"]
    assert outcome["worker_monitoring"]["workers_available"] == 2


def test_batched_gather_error_isolates_failed_task_and_preserves_healthy_chunks():
    """Test that a batch gather failure falls back to isolation without losing healthy tasks."""
    from src.dask_processing import monitor_distributed_workload

    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {
        "workers": {"tcp://w1:8001": {"name": "w1", "nthreads": 1}}
    }

    def _fake_submit(fn, chunk_task, *args, **kwargs):
        fut = MagicMock()
        if chunk_task["chunk_id"] == 1:
            fut.status = "error"
            fut._error = RuntimeError("Worker OOM on chunk 1")
        else:
            fut.status = "finished"
            fut._error = None
            fut._result = fn(chunk_task, *args)
        return fut

    def _fake_gather(futs):
        out = []
        for f in futs:
            if getattr(f, "_error", None) is not None:
                raise f._error
            out.append(f._result)
        return out

    mock_client.submit.side_effect = _fake_submit
    mock_client.gather.side_effect = _fake_gather
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    chunks = partition_workload_for_dask("ATGCGGGGATGC", chunk_size=4, guide_length=4)

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        with DaskSchedulerManager(DaskSchedulerConfig(n_workers=1, allow_cpu_fallback=False)) as sched:
            subs = submit_distributed_alignment_tasks(sched, chunks, "ATGC", max_mismatches=0)
            pre_monitor = monitor_distributed_workload(sched, subs)
            assert pre_monitor["workers_available"] == 1
            assert pre_monitor["failed_tasks"] == 1

            collected = collect_distributed_alignment_results(sched, subs)

    assert collected["status"] == "CompletedWithErrors"
    assert collected["partial_failure"] is True
    assert collected["is_complete"] is False
    assert collected["completed_tasks"] == 2
    assert collected["failed_tasks"] == 1
    assert collected["incomplete_records"] == ["record_0"]
    assert collected["record_statuses"]["record_0"]["complete"] is False
    assert collected["record_statuses"]["record_0"]["status"] == "partial"
    # Healthy chunk results are still preserved without inventing chunk 1 results
    assert [(m.start, m.end) for m in collected["records"][0]["matches"]] == [(0, 4), (8, 12)]


def test_task_retry_and_cpu_recovery():
    """Test recovering failed tasks via bounded Dask retry and CPU re-execution."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {
        "workers": {"tcp://w1:8001": {"name": "w1", "nthreads": 1}}
    }

    attempts_by_chunk = {}

    def _flaky_submit(fn, chunk_task, *args, **kwargs):
        cid = chunk_task["chunk_id"]
        attempts_by_chunk[cid] = attempts_by_chunk.get(cid, 0) + 1
        fut = MagicMock()
        if cid == 1 and attempts_by_chunk[cid] == 1:
            fut.status = "error"
            fut._error = RuntimeError("Transient network blip")
        else:
            fut.status = "finished"
            fut._error = None
            fut._result = fn(chunk_task, *args)
        return fut

    def _fake_gather(futs):
        out = []
        for f in futs:
            if getattr(f, "_error", None) is not None:
                raise f._error
            out.append(f._result)
        return out

    mock_client.submit.side_effect = _flaky_submit
    mock_client.gather.side_effect = _fake_gather
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        # 1. Transient failure recovered via Dask retry
        res_retry = execute_distributed_sequence_alignment(
            sequences_or_records="ATGCATGC",
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=4,
            max_retries=1,
        )
        assert res_retry["status"] == "Completed"
        assert res_retry["is_complete"] is True
        assert res_retry["recovered_tasks"] == 1
        assert [(m.start, m.end) for m in res_retry["records"][0]["matches"]] == [(0, 4), (4, 8)]

        # 2. Persistent worker failure recovered via CPU fallback execution
        mock_client.submit.side_effect = lambda fn, chunk_task, *a, **kw: MagicMock(
            status="error", _error=RuntimeError("Persistent worker crash")
        )
        res_cpu_rec = execute_distributed_sequence_alignment(
            sequences_or_records="ATGCATGC",
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=4,
            max_retries=0,
            recover_with_cpu=True,
            config=DaskSchedulerConfig(allow_cpu_fallback=True),
        )
        assert res_cpu_rec["status"] == "Completed"
        assert res_cpu_rec["is_complete"] is True
        assert res_cpu_rec["recovered_tasks"] == res_cpu_rec["total_tasks"]
        assert [(m.start, m.end) for m in res_cpu_rec["records"][0]["matches"]] == [(0, 4), (4, 8)]


def test_unavailable_workers_handled_during_submission():
    """Test unavailable workers (0 workers) trigger CPU fallback or fail cleanly."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {"workers": {}}
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    chunks = partition_workload_for_dask("ATGC", chunk_size=4, guide_length=4)

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        # Fallback allowed -> transitions to CPU fallback cleanly
        with DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True)) as sched_fb:
            subs_fb = submit_distributed_alignment_tasks(sched_fb, chunks, "ATGC", max_mismatches=0)
            assert subs_fb[0]["status"] == "cpu_fallback"
            assert sched_fb.is_cpu_fallback is True
            col_fb = collect_distributed_alignment_results(sched_fb, subs_fb)
            assert col_fb["status"] == "Completed"

        # Fallback disabled -> marks submission_failed without fabricating results
        with DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=False)) as sched_strict:
            subs_strict = submit_distributed_alignment_tasks(sched_strict, chunks, "ATGC", max_mismatches=0)
            assert subs_strict[0]["status"] == "submission_failed"
            col_strict = collect_distributed_alignment_results(sched_strict, subs_strict)
            assert col_strict["status"] == "Failed"
            assert col_strict["is_complete"] is False
            assert col_strict["records"][0]["matches"] == []


def test_pipeline_integration_and_empty_record_preservation():
    """Test run_distributed_pipeline_stage integrates memory audit, report, and empty records."""
    from src.dask_processing import run_distributed_pipeline_stage

    records = [
        {"record_id": "chr1", "description": "Non-empty", "sequence": "TTATGCGG"},
        {"record_id": "chr_empty", "description": "Empty", "sequence": ""},
    ]

    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        pipeline_out = run_distributed_pipeline_stage(
            records=records,
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=4,
        )

    assert pipeline_out["status"] == "Completed"
    assert pipeline_out["is_complete"] is True
    assert [r["record_id"] for r in pipeline_out["distributed_results"]] == ["chr1", "chr_empty"]
    assert len(pipeline_out["distributed_results"][0]["matches"]) == 1
    assert pipeline_out["distributed_results"][1]["matches"] == []
    assert pipeline_out["flattened_results"][0]["record_id"] == "chr1"
    assert pipeline_out["alignment_summary"]["total_records"] == 2
    assert pipeline_out["memory_estimate"]["genome_length"] == 8
    assert pipeline_out["system_report"]["distributed_execution_summary"]["is_complete"] is True


# ============================================================================
# Week 4 Day 6 Tests: CUDA + Dask Integration, Mode Selection & Metrics
# ============================================================================


def test_select_execution_mode_cases():
    """Test execution mode selection across CUDA available, unavailable, init error, and explicit modes."""
    from src.dask_processing import select_execution_mode

    mock_gpu_fn = lambda genome, guide, max_mm: []

    # 1. Explicit CPU mode
    cpu_mode = select_execution_mode(
        use_gpu=False,
        execution_mode="auto",
        gpu_aligner=mock_gpu_fn,
        gpu_diagnostics={"available": True, "device_name": "RTX 4090"},
    )
    assert cpu_mode["selected_mode"] == "cpu"
    assert cpu_mode["fallback_occurred"] is False
    assert "disabled" in cpu_mode["reason"].lower()

    # 2. CUDA available and aligner ready
    cuda_mode = select_execution_mode(
        use_gpu=True,
        execution_mode="auto",
        gpu_aligner=mock_gpu_fn,
        gpu_diagnostics={"available": True, "device_name": "Mock RTX 4090"},
        cuda_available_check=lambda: True,
    )
    assert cuda_mode["selected_mode"] == "cuda"
    assert cuda_mode["fallback_occurred"] is False
    assert cuda_mode["fallback_reason"] is None
    assert "Mock RTX 4090" in cuda_mode["reason"]

    # 3. CUDA unavailable -> CPU fallback with explicit reason
    unavail_mode = select_execution_mode(
        use_gpu=True,
        execution_mode="auto",
        gpu_aligner=mock_gpu_fn,
        gpu_diagnostics={"available": False, "message": "No CUDA device detected"},
    )
    assert unavail_mode["selected_mode"] == "cpu"
    assert unavail_mode["fallback_occurred"] is True
    assert "No CUDA device detected" in unavail_mode["fallback_reason"]

    # 4. CUDA runtime check raises -> CPU fallback with explicit reason
    def _broken_cuda_check():
        raise RuntimeError("CUDA driver mismatch")

    err_mode = select_execution_mode(
        use_gpu=True,
        execution_mode="cuda",
        gpu_aligner=mock_gpu_fn,
        gpu_diagnostics={"available": True, "device_name": "RTX"},
        cuda_available_check=_broken_cuda_check,
    )
    assert err_mode["selected_mode"] == "cpu"
    assert err_mode["fallback_occurred"] is True
    assert "CUDA driver mismatch" in err_mode["fallback_reason"]

    # 5. Conflicting or invalid mode rejected
    with pytest.raises(ValueError):
        select_execution_mode(use_gpu=False, execution_mode="cuda")
    with pytest.raises(ValueError):
        select_execution_mode(use_gpu=True, execution_mode="tpu")


def test_execute_distributed_cuda_alignment_mocked_dask_and_fallback():
    """Test distributed CUDA chunk alignment via Dask and explicit CPU fallback on CUDA failure."""
    from src.cpu_alignment import find_off_targets
    from src.dask_processing import execute_distributed_cuda_alignment

    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {
        "workers": {"tcp://w1:8001": {"name": "w1", "nthreads": 1}}
    }

    def _fake_submit(fn, *args, **kwargs):
        fut = MagicMock(status="finished")
        fut._result = fn(*args)
        return fut

    mock_client.submit.side_effect = _fake_submit
    mock_client.gather.side_effect = lambda futs: [f._result for f in futs]
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    gpu_calls = []

    def mock_gpu_aligner(seq: str, guide: str, max_mm: int):
        gpu_calls.append(seq)
        return find_off_targets(seq, guide, max_mm)

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        # 1. Successful CUDA chunk alignment on Dask
        res_cuda = execute_distributed_cuda_alignment(
            sequences_or_records=[{"record_id": "chr1", "sequence": "ATGCATGCATGC"}],
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=6,
            gpu_aligner=mock_gpu_aligner,
            gpu_diagnostics={"available": True, "device_name": "Mock GPU"},
            cuda_available_check=lambda: True,
        )
        assert res_cuda["alignment_mode"] == "cuda"
        assert res_cuda["fallback_occurred"] is False
        assert len(gpu_calls) == 2
        assert res_cuda["processed_chunks"] == 2
        assert res_cuda["gpu_duration_seconds"] >= 0.0
        assert res_cuda["cpu_duration_seconds"] is None
        assert res_cuda["task_completion"]["completion_rate"] == 1.0

        # 2. CUDA chunk runtime error -> explicit fallback to CPU without crashing
        def _failing_gpu_aligner(seq: str, guide: str, max_mm: int):
            raise RuntimeError("CUDA out of memory")

        res_fb = execute_distributed_cuda_alignment(
            sequences_or_records=[{"record_id": "chr1", "sequence": "ATGCATGC"}],
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=4,
            gpu_aligner=_failing_gpu_aligner,
            gpu_diagnostics={"available": True, "device_name": "Mock GPU"},
            cuda_available_check=lambda: True,
            allow_cpu_fallback=True,
        )
        assert res_fb["status"] == "Completed"
        assert res_fb["fallback_occurred"] is True
        assert "CPU" in res_fb["fallback_reason"]
        assert [(m.start, m.end) for m in res_fb["records"][0]["matches"]] == [(0, 4), (4, 8)]

        # 3. Empty sequence handled safely
        res_empty = execute_distributed_cuda_alignment(
            sequences_or_records="",
            guide_sequence="ATGC",
            gpu_aligner=mock_gpu_aligner,
            gpu_diagnostics={"available": True, "device_name": "Mock GPU"},
            cuda_available_check=lambda: True,
        )
        assert res_empty["status"] == "Empty"
        assert res_empty["processed_chunks"] == 0
        assert res_empty["processing_duration_seconds"] >= 0.0
