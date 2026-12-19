"""End-to-end integration tests for the GeneWeaver pipeline."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path when running pytest directly without python -m
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from src.config import DaskSchedulerConfig
from src.models import AlignmentMatch
from src.pipeline import run_geneweaver_pipeline


@pytest.fixture
def sample_fasta_file(tmp_path):
    """Create a temporary multi-record FASTA file."""
    fasta = tmp_path / "sample.fasta"
    fasta.write_text(
        ">chr1 Chromosome 1\nTTATGCGGACGCATGC\n"
        ">chr2 Chromosome 2\nACGCGGGGATGC\n"
    )
    return str(fasta)


@pytest.fixture
def empty_fasta_file(tmp_path):
    """Create an empty FASTA file."""
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("")
    return str(fasta)


def test_end_to_end_pipeline_with_dask_cpu_fallback(sample_fasta_file):
    """Test FASTA -> chunking -> Dask CPU fallback -> reporting without physical Dask/GPU."""
    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=1,
            chunk_size=6,
            use_gpu=False,
            use_dask=True,
        )

    assert result["status"] == "Completed"
    assert result["is_complete"] is True
    assert [r["record_id"] for r in result["records"]] == ["chr1", "chr2"]
    assert result["distributed_results"]["fallback_used"] is True
    assert result["distributed_results"]["chunk_count"] > 2

    # Verify global coordinates & order preserved across chunks
    chr1_matches = result["cpu_results"][0]["matches"]
    chr2_matches = result["cpu_results"][1]["matches"]
    assert [(m.start, m.end) for m in chr1_matches] == [(2, 6), (8, 12), (12, 16)]
    assert [(m.start, m.end) for m in chr2_matches] == [(0, 4), (8, 12)]

    # Flattened and summary outputs match
    assert len(result["flattened_results"]) == 5
    assert result["alignment_summary"]["total_records"] == 2
    assert result["alignment_summary"]["total_matches"] == 5

    # Memory estimate and system report populated honestly
    assert result["memory_estimate"]["genome_length"] == 28
    assert result["system_report"]["distributed_execution_summary"]["is_complete"] is True
    assert result["benchmark_results"] is None
    assert result["scoring_results"]["executed"] is False
    assert result["scoring_results"]["available"] is False


def test_end_to_end_pipeline_with_mocked_dask_and_scoring(sample_fasta_file):
    """Test full pipeline through mocked Dask LocalCluster and biological scoring/ranking."""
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

    def _fake_submit(fn, *args, **kwargs):
        fut = MagicMock(status="finished")
        fut._result = fn(*args)
        return fut

    mock_client.submit.side_effect = _fake_submit
    mock_client.gather.side_effect = lambda futs: [f._result for f in futs]
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    def mock_score_off_targets(records_results, guide_sequence):
        scored = []
        for rec in records_results:
            for match in rec["matches"]:
                scored.append({
                    "record_id": rec["record_id"],
                    "start": match.start,
                    "end": match.end,
                    "matched_sequence": match.matched_sequence,
                    "mismatch_count": match.mismatch_count,
                    "score": 100.0 - (match.mismatch_count * 25.0),
                })
        return scored

    def mock_rank_off_targets(scored_items):
        return sorted(scored_items, key=lambda item: (-item["score"], item["start"]))

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=1,
            chunk_size=6,
            use_gpu=False,
            use_dask=True,
            scoring_function=mock_score_off_targets,
            ranking_function=mock_rank_off_targets,
        )

    assert result["status"] == "Completed"
    assert result["distributed_results"]["execution_mode"] == "local_dask"
    assert result["distributed_results"]["fallback_used"] is False
    assert result["scoring_results"]["available"] is True
    assert result["scoring_results"]["executed"] is True
    assert result["scoring_results"]["partial_input"] is False
    assert len(result["scoring_results"]["scored_results"]) == 5
    # Exact matches (score 100.0) should rank ahead of 1-mismatch matches (score 75.0)
    ranked = result["scoring_results"]["ranked_results"]
    assert ranked[0]["score"] == 100.0
    assert ranked[-1]["score"] == 75.0
    # Original cpu_results format remains AlignmentMatch instances
    assert isinstance(result["cpu_results"][0]["matches"][0], AlignmentMatch)


def test_pipeline_auto_discovers_optional_scoring_module(sample_fasta_file):
    """Test pipeline auto-discovers an available scoring module when present."""
    mock_scoring_mod = MagicMock()
    mock_scoring_mod.score_off_targets = lambda records, guide: [
        {"record_id": r["record_id"], "count": len(r["matches"])} for r in records
    ]
    mock_scoring_mod.rank_off_targets = lambda scored: list(reversed(scored))

    with patch.dict(
        sys.modules,
        {
            "dask": None,
            "distributed": None,
            "dask.distributed": None,
            "src.scoring": mock_scoring_mod,
        },
    ):
        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            use_gpu=False,
            use_dask=True,
        )

    assert result["scoring_results"]["available"] is True
    assert result["scoring_results"]["executed"] is True
    assert result["scoring_results"]["module"] == "src.scoring"
    assert result["scoring_results"]["ranked_results"] == [
        {"record_id": "chr2", "count": 1},
        {"record_id": "chr1", "count": 2},
    ]


def test_pipeline_sequential_cpu_and_mocked_gpu_compatibility(sample_fasta_file):
    """Test use_dask=False sequential CPU path and mocked GPU benchmark compatibility."""
    expected_matches = [
        AlignmentMatch(start=0, end=4, matched_sequence="ATGC", mismatch_count=0, mismatch_positions=[])
    ]
    mock_gpu_diag = {
        "available": True,
        "device_name": "Mock RTX 4090",
        "free_bytes": 20_000_000_000,
        "total_bytes": 24_000_000_000,
        "used_bytes": 4_000_000_000,
        "message": "Device operational.",
    }
    mock_bench = {
        "cpu_average_seconds": 0.05,
        "gpu_average_seconds": 0.005,
        "speedup": 10.0,
        "cpu_match_count": 3,
        "gpu_match_count": 3,
        "results_match": True,
        "gpu_available": True,
        "message": "Benchmark succeeded.",
    }

    with patch("src.pipeline.get_cuda_diagnostics", create=True, return_value=mock_gpu_diag), \
         patch("src.pipeline.is_cuda_available", create=True, return_value=True), \
         patch("src.pipeline.find_off_targets_gpu_chunked", create=True, return_value=expected_matches), \
         patch("src.pipeline.compare_alignment_performance", return_value=mock_bench):

        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            use_gpu=True,
            use_dask=False,
        )

    assert result["status"] == "Completed"
    assert result["distributed_results"] is None
    assert result["gpu_results"] is not None
    assert result["benchmark_results"]["speedup"] == 10.0
    assert result["system_report"]["overall_system_status"]["ready"] is True


def test_pipeline_unavailable_dask_workers_graceful_and_strict(sample_fasta_file):
    """Test unavailable Dask workers (0 workers) trigger CPU fallback or strict failure."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {"workers": {}}
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        # 1. With allow_cpu_fallback=True -> recovers cleanly via CPU fallback
        res_fb = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            use_gpu=False,
            use_dask=True,
            dask_config=DaskSchedulerConfig(allow_cpu_fallback=True),
        )
        assert res_fb["status"] == "Completed"
        assert res_fb["distributed_results"]["fallback_used"] is True
        assert len(res_fb["cpu_results"][0]["matches"]) == 2

        # 2. With allow_cpu_fallback=False -> fails clearly without inventing results
        res_strict = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            use_gpu=False,
            use_dask=True,
            dask_config=DaskSchedulerConfig(allow_cpu_fallback=False),
        )
        assert res_strict["status"] == "Failed"
        assert res_strict["is_complete"] is False
        assert res_strict["scoring_results"]["executed"] is False
        assert res_strict["system_report"]["overall_system_status"]["ready"] is False
        assert res_strict["system_report"]["overall_system_status"]["status"] == "distributed_failures_detected"


def test_pipeline_partial_task_failure_never_reported_as_complete(sample_fasta_file):
    """Test that partial Dask task failures surface honestly through pipeline & report."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {
        "workers": {"tcp://w1:8001": {"name": "w1", "nthreads": 1}}
    }

    def _flaky_submit(fn, chunk_task, *args, **kwargs):
        fut = MagicMock()
        if chunk_task["record_id"] == "chr2":
            fut.status = "error"
            fut._error = RuntimeError("Worker crash on chr2")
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

    score_mock = MagicMock(return_value=[{"record_id": "chr1", "score": 100.0}])

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=100,
            use_gpu=False,
            use_dask=True,
            dask_config=DaskSchedulerConfig(allow_cpu_fallback=False),
            scoring_function=score_mock,
        )

    assert result["status"] == "CompletedWithErrors"
    assert result["is_complete"] is False
    assert result["distributed_results"]["failed_tasks"] == 1
    assert result["distributed_results"]["incomplete_records"] == ["chr2"]
    assert result["scoring_results"]["partial_input"] is True
    assert result["system_report"]["overall_system_status"]["ready"] is False
    assert result["system_report"]["overall_system_status"]["status"] == "distributed_failures_detected"


def test_pipeline_empty_and_invalid_inputs(sample_fasta_file, empty_fasta_file):
    """Test missing FASTA, empty FASTA, invalid guide, and bad numeric parameters."""
    with pytest.raises(FileNotFoundError):
        run_geneweaver_pipeline("missing_file.fasta", "ATGC")

    with pytest.raises(ValueError) as exc_empty:
        run_geneweaver_pipeline(empty_fasta_file, "ATGC")
    assert "No FASTA records found" in str(exc_empty.value)

    with pytest.raises(ValueError):
        run_geneweaver_pipeline(sample_fasta_file, "")

    with pytest.raises(ValueError):
        run_geneweaver_pipeline(sample_fasta_file, "ATGCX")

    with pytest.raises(ValueError):
        run_geneweaver_pipeline(sample_fasta_file, "ATGC", max_mismatches=-1)

    with pytest.raises(ValueError):
        run_geneweaver_pipeline(sample_fasta_file, "ATGC", chunk_size=0)


def test_pipeline_with_repository_sample_fasta():
    """Smoke test running the end-to-end pipeline against sample_genome.fasta."""
    sample_path = project_root / "sample_genome.fasta"
    if not sample_path.exists():
        pytest.skip("sample_genome.fasta not present")

    result = run_geneweaver_pipeline(
        fasta_path=str(sample_path),
        guide_sequence="ACGTACGT",
        max_mismatches=1,
        chunk_size=30,
        use_gpu=False,
        use_dask=True,
    )

    assert result["status"] == "Completed"
    assert result["records"][0]["record_id"] == "demo_genome"
    assert len(result["cpu_results"][0]["matches"]) >= 1


def test_pipeline_cuda_dask_integration_and_performance_metrics(sample_fasta_file):
    """Test Dask+CUDA execution mode selection, actual metrics, and GPU benchmark integration."""
    from src.cpu_alignment import find_off_targets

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

    def _fake_submit(fn, *args, **kwargs):
        fut = MagicMock(status="finished")
        fut._result = fn(*args)
        return fut

    mock_client.submit.side_effect = _fake_submit
    mock_client.gather.side_effect = lambda futs: [f._result for f in futs]
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    mock_gpu_diag = {
        "available": True,
        "device_name": "Mock RTX 4090",
        "free_bytes": 20_000_000_000,
        "total_bytes": 24_000_000_000,
        "used_bytes": 4_000_000_000,
        "message": "Device operational.",
    }
    mock_bench = {
        "cpu_average_seconds": 0.04,
        "gpu_average_seconds": 0.004,
        "speedup": 10.0,
        "cpu_match_count": 3,
        "gpu_match_count": 3,
        "results_match": True,
        "gpu_available": True,
        "message": "Benchmark succeeded.",
    }

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ), \
         patch("src.pipeline.get_cuda_diagnostics", create=True, return_value=mock_gpu_diag), \
         patch("src.pipeline.is_cuda_available", create=True, return_value=True), \
         patch("src.pipeline.find_off_targets_gpu", create=True, side_effect=find_off_targets), \
         patch("src.pipeline.compare_alignment_performance", return_value=mock_bench):

        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=6,
            use_gpu=True,
            use_dask=True,
            execution_mode="auto",
        )

    assert result["status"] == "Completed"
    assert result["execution_mode"] == "cuda"
    assert result["mode_selection"]["selected_mode"] == "cuda"
    assert result["mode_selection"]["fallback_occurred"] is False
    assert result["gpu_results"] is not None
    assert [(m.start, m.end) for m in result["gpu_results"][0]["matches"]] == [(2, 6), (12, 16)]

    metrics = result["performance_metrics"]
    assert metrics["execution_mode"] == "cuda"
    assert metrics["distributed_mode"] == "local_dask"
    assert metrics["processed_chunks"] == metrics["total_chunks"] > 2
    assert metrics["pipeline_duration_seconds"] >= 0.0
    assert metrics["alignment_duration_seconds"] >= 0.0
    assert metrics["gpu_duration_seconds"] >= 0.0
    assert metrics["task_completion"]["is_complete"] is True
    assert metrics["task_completion"]["completion_rate"] == 1.0
    assert result["system_report"]["performance_summary"]["execution_mode"] == "cuda"


def test_pipeline_cuda_error_falls_back_to_cpu_with_explicit_reason(sample_fasta_file):
    """Test CUDA runtime error does not crash pipeline and explicitly reports CPU fallback."""
    mock_gpu_diag = {
        "available": True,
        "device_name": "Mock RTX 4090",
        "free_bytes": 20_000_000_000,
        "total_bytes": 24_000_000_000,
        "used_bytes": 4_000_000_000,
        "message": "Device operational.",
    }

    def _crashing_gpu(genome_sequence, guide_sequence, max_mismatches=3, chunk_size=100000):
        raise RuntimeError("CUDA launch failed")

    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}), \
         patch("src.pipeline.get_cuda_diagnostics", create=True, return_value=mock_gpu_diag), \
         patch("src.pipeline.is_cuda_available", create=True, return_value=True), \
         patch("src.pipeline.find_off_targets_gpu_chunked", create=True, side_effect=_crashing_gpu):

        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=10,
            use_gpu=True,
            use_dask=False,
            allow_cpu_fallback=True,
        )

    assert result["status"] == "Completed"
    assert result["execution_mode"] == "cpu"
    assert result["mode_selection"]["fallback_occurred"] is True
    assert "CUDA launch failed" in result["mode_selection"]["fallback_reason"]
    assert result["gpu_results"] is None
    assert result["cpu_results"] is not None
    assert result["performance_metrics"]["gpu_duration_seconds"] is None
    assert result["performance_metrics"]["cpu_duration_seconds"] >= 0.0
    assert result["benchmark_results"] is None


def test_pipeline_reports_cpu_fallback_when_cuda_unavailable(sample_fasta_file):
    """Test pipeline reports why it switched to CPU when CUDA is unavailable."""
    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}), \
         patch("src.pipeline.get_cuda_diagnostics", create=True, return_value={"available": False, "message": "No GPU driver"}):

        result = run_geneweaver_pipeline(
            fasta_path=sample_fasta_file,
            guide_sequence="ATGC",
            max_mismatches=0,
            chunk_size=8,
            use_gpu=True,
            use_dask=True,
        )

    assert result["status"] == "Completed"
    assert result["execution_mode"] == "cpu"
    assert result["mode_selection"]["requested_mode"] == "auto"
    assert result["mode_selection"]["selected_mode"] == "cpu"
    assert result["mode_selection"]["fallback_occurred"] is True
    assert "No GPU driver" in result["mode_selection"]["fallback_reason"]
    assert result["performance_metrics"]["processed_chunks"] > 0
    assert result["performance_metrics"]["gpu_duration_seconds"] is None
    assert result["performance_metrics"]["cpu_duration_seconds"] >= 0.0


def test_pipeline_invalid_execution_mode_raises(sample_fasta_file):
    """Test invalid or conflicting execution_mode arguments raise ValueError."""
    with pytest.raises(ValueError):
        run_geneweaver_pipeline(sample_fasta_file, "ATGC", execution_mode="invalid_mode")

    with pytest.raises(ValueError):
        run_geneweaver_pipeline(sample_fasta_file, "ATGC", use_gpu=False, execution_mode="cuda")
