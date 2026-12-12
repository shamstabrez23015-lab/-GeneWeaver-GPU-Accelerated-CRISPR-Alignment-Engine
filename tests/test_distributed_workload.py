"""Unit tests for distributed DNA sequence workload preparation and execution."""

import copy
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path when running pytest directly without python -m
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from src.alignment_report import flatten_alignment_results, summarize_alignment_results
from src.config import DaskSchedulerConfig
from src.cpu_alignment import find_off_targets
from src.dask_scheduler import DaskSchedulerManager
from src.distributed_workload import (
    collect_workload_results,
    prepare_workload_chunks,
    process_sequence_chunk,
    run_distributed_alignment,
    submit_sequence_workload,
)
from src.models import AlignmentMatch


def test_prepare_workload_chunks_from_chunk_dicts():
    """Test normalizing chunk dictionaries with start/end coordinates and metadata."""
    raw_chunks = [
        {"record_id": "chr1", "chunk_id": 0, "start": 0, "end": 8, "sequence": " atgc atgc "},
        {"record_id": "chr1", "chunk_id": 1, "start": 5, "end": 13, "sequence": "tgcatgca", "overlap": 3},
    ]
    snapshot = copy.deepcopy(raw_chunks)

    prepared = prepare_workload_chunks(raw_chunks)
    assert raw_chunks == snapshot  # Original input must not be mutated
    assert len(prepared) == 2

    assert prepared[0]["task_id"] == 0
    assert prepared[0]["record_id"] == "chr1"
    assert prepared[0]["chunk_id"] == 0
    assert prepared[0]["start"] == 0
    assert prepared[0]["end"] == 8
    assert prepared[0]["sequence"] == "ATGCATGC"

    assert prepared[1]["task_id"] == 1
    assert prepared[1]["start"] == 5
    assert prepared[1]["end"] == 13
    assert prepared[1]["sequence"] == "TGCATGCA"
    assert prepared[1]["metadata"] == {"overlap": 3}


def test_prepare_workload_chunks_from_strings_and_fasta_records():
    """Test preserving plain sequence strings and standard FASTA record dicts."""
    prepared_strings = prepare_workload_chunks(["atgc", "ggcc"], default_record_id="contig_1")
    assert len(prepared_strings) == 2
    assert prepared_strings[0]["record_id"] == "contig_1"
    assert prepared_strings[0]["sequence"] == "ATGC"
    assert prepared_strings[1]["sequence"] == "GGCC"

    fasta_records = [
        {"record_id": "chrA", "description": "Chromosome A", "sequence": "ATGCATGC"},
    ]
    prepared_records = prepare_workload_chunks(fasta_records)
    assert prepared_records[0]["record_id"] == "chrA"
    assert prepared_records[0]["start"] == 0
    assert prepared_records[0]["end"] == 8
    assert prepared_records[0]["metadata"] == {"description": "Chromosome A"}


def test_prepare_workload_chunks_empty_and_invalid():
    """Test empty chunk lists and invalid chunk inputs."""
    assert prepare_workload_chunks([]) == []

    with pytest.raises(ValueError):
        prepare_workload_chunks("ATGC")  # Bare string instead of iterable of chunks

    with pytest.raises(ValueError):
        prepare_workload_chunks([{"record_id": "chr1"}])  # Missing sequence

    with pytest.raises(ValueError):
        prepare_workload_chunks([{"record_id": "chr1", "sequence": "ATGCX"}])  # Invalid base

    with pytest.raises(ValueError):
        prepare_workload_chunks([{"record_id": "chr1", "sequence": "ATGC", "start": -1}])


def test_process_sequence_chunk_offsets_global_coordinates():
    """Test that chunk alignment shifts match coordinates by chunk start offset."""
    chunk_task = {
        "task_id": 2,
        "record_id": "chr1",
        "chunk_id": 2,
        "start": 100,
        "end": 108,
        "sequence": "GGATGCGG",
    }
    res = process_sequence_chunk(chunk_task, guide_sequence="ATGC", max_mismatches=0)

    assert res["record_id"] == "chr1"
    assert len(res["matches"]) == 1
    match = res["matches"][0]
    assert isinstance(match, AlignmentMatch)
    assert match.start == 102
    assert match.end == 106
    assert match.matched_sequence == "ATGC"


def test_submit_and_collect_with_cpu_fallback_and_dedup():
    """Test full submit/collect workflow in CPU fallback mode with overlap deduplication."""
    # Genome: "ATGCATGC" (matches at [0,4) and [4,8))
    # Split into two overlapping chunks: [0, 6) and [3, 8)
    raw_chunks = [
        {"record_id": "chr1", "chunk_id": 0, "start": 0, "end": 6, "sequence": "ATGCAT"},
        {"record_id": "chr1", "chunk_id": 1, "start": 3, "end": 8, "sequence": "CATGC"},
        {"record_id": "chr2", "chunk_id": 0, "start": 0, "end": 4, "sequence": "GGGG"},
    ]
    workload = prepare_workload_chunks(raw_chunks)

    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        with DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True)) as scheduler:
            futures = submit_sequence_workload(
                scheduler=scheduler,
                workload_chunks=workload,
                guide_sequence="ATGC",
                max_mismatches=0,
            )
            assert len(futures) == 3

            results = collect_workload_results(scheduler, futures)

    assert len(results) == 2
    assert results[0]["record_id"] == "chr1"
    assert [(m.start, m.end) for m in results[0]["matches"]] == [(0, 4), (4, 8)]
    assert results[1]["record_id"] == "chr2"
    assert results[1]["matches"] == []

    # Verify compatibility with Week 1 reporting module
    flattened = flatten_alignment_results(results)
    summary = summarize_alignment_results(results)
    assert len(flattened) == 2
    assert summary["total_records"] == 2
    assert summary["total_matches"] == 2


def test_submit_and_collect_with_mocked_dask_cluster():
    """Test task submission and gathering through a mocked Dask LocalCluster/Client."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")

    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {"workers": {"w1": {}, "w2": {}}}

    # Simulate client.submit executing the function lazily/immediately into a mock future
    def _fake_submit(fn, *args, **kwargs):
        fut = MagicMock()
        fut._result = fn(*args, **kwargs)
        return fut

    mock_client.submit.side_effect = _fake_submit
    mock_client.gather.side_effect = lambda futs: [f._result for f in futs]

    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    chunks = [
        {"record_id": "chr1", "start": 0, "sequence": "TTATGCGG"},
    ]

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        outcome = run_distributed_alignment(
            chunks=chunks,
            guide_sequence="ATGC",
            max_mismatches=0,
            config=DaskSchedulerConfig.for_local_dev(n_workers=2),
        )

    assert outcome["execution_mode"] == "local_dask"
    assert outcome["fallback_used"] is False
    assert outcome["chunk_count"] == 1
    assert outcome["task_count"] == 1
    assert outcome["results"][0]["record_id"] == "chr1"
    assert outcome["results"][0]["matches"][0].start == 2
    assert outcome["results"][0]["matches"][0].end == 6

    # Matches CPU baseline exactly
    cpu_baseline = find_off_targets("TTATGCGG", "ATGC", max_mismatches=0)
    assert outcome["results"][0]["matches"] == cpu_baseline


def test_distributed_alignment_empty_and_invalid_inputs():
    """Test empty chunk inputs and invalid arguments in workload interfaces."""
    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        outcome = run_distributed_alignment(chunks=[], guide_sequence="ATGC")

    assert outcome["results"] == []
    assert outcome["chunk_count"] == 0
    assert outcome["task_count"] == 0
    assert outcome["fallback_used"] is True

    with pytest.raises(ValueError):
        run_distributed_alignment(chunks=["ATGC"], guide_sequence="")

    with pytest.raises(ValueError):
        run_distributed_alignment(chunks=["ATGC"], guide_sequence="ATGC", max_mismatches=-1)

    mgr = DaskSchedulerManager()
    assert submit_sequence_workload(mgr, [], "ATGC") == []
    assert collect_workload_results(mgr, []) == []
