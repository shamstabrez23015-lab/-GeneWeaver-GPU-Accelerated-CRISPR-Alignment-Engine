"""Unit tests for Dask scheduler configuration in GeneWeaver."""

import sys
from pathlib import Path

# Ensure project root is in sys.path when running pytest directly without python -m
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from src.config import (
    DEFAULT_ALLOW_CPU_FALLBACK,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DASK_MEMORY_LIMIT,
    DEFAULT_DASK_PROCESSES,
    DEFAULT_DASK_SCHEDULER_ADDRESS,
    DEFAULT_DASK_THREADS_PER_WORKER,
    DEFAULT_DASK_WORKERS,
    DaskSchedulerConfig,
)


def test_default_dask_configuration():
    """Test that default DaskSchedulerConfig matches shared project defaults."""
    cfg = DaskSchedulerConfig()

    assert cfg.n_workers == DEFAULT_DASK_WORKERS
    assert cfg.threads_per_worker == DEFAULT_DASK_THREADS_PER_WORKER
    assert cfg.processes == DEFAULT_DASK_PROCESSES
    assert cfg.memory_limit == DEFAULT_DASK_MEMORY_LIMIT
    assert cfg.scheduler_address == DEFAULT_DASK_SCHEDULER_ADDRESS
    assert cfg.allow_cpu_fallback == DEFAULT_ALLOW_CPU_FALLBACK
    assert cfg.chunk_size == DEFAULT_CHUNK_SIZE
    assert cfg.is_remote() is False


def test_local_dev_preset():
    """Test local development preset configuration."""
    cfg = DaskSchedulerConfig.for_local_dev(n_workers=4, threads_per_worker=2)

    assert cfg.n_workers == 4
    assert cfg.threads_per_worker == 2
    assert cfg.processes is False
    assert cfg.allow_cpu_fallback is True
    assert cfg.scheduler_address is None
    assert cfg.is_remote() is False


def test_pipeline_preset():
    """Test pipeline integration preset configuration."""
    cfg = DaskSchedulerConfig.for_pipeline(
        n_workers=3,
        chunk_size=50_000,
        allow_cpu_fallback=True,
        scheduler_address="tcp://127.0.0.1:8786",
        processes=True,
    )

    assert cfg.n_workers == 3
    assert cfg.chunk_size == 50_000
    assert cfg.allow_cpu_fallback is True
    assert cfg.scheduler_address == "tcp://127.0.0.1:8786"
    assert cfg.processes is True
    assert cfg.is_remote() is True


def test_to_local_cluster_kwargs_and_to_dict():
    """Test serialization helpers for LocalCluster and dictionary export."""
    cfg = DaskSchedulerConfig(n_workers=2, threads_per_worker=2, memory_limit="2GB")
    cluster_kwargs = cfg.to_local_cluster_kwargs()
    assert cluster_kwargs == {
        "n_workers": 2,
        "threads_per_worker": 2,
        "processes": DEFAULT_DASK_PROCESSES,
        "memory_limit": "2GB",
        "dashboard_address": None,
    }

    as_dict = cfg.to_dict()
    assert as_dict["n_workers"] == 2
    assert as_dict["allow_cpu_fallback"] is True
    assert as_dict["chunk_size"] == DEFAULT_CHUNK_SIZE


@pytest.mark.parametrize("bad_workers", [0, -1, True, "2", 1.5])
def test_invalid_n_workers_rejected(bad_workers):
    """Test that invalid worker counts raise ValueError."""
    with pytest.raises(ValueError) as exc:
        DaskSchedulerConfig(n_workers=bad_workers)
    assert "n_workers" in str(exc.value)


@pytest.mark.parametrize("bad_threads", [0, -2, False, "1", 2.5])
def test_invalid_threads_per_worker_rejected(bad_threads):
    """Test that invalid thread counts raise ValueError."""
    with pytest.raises(ValueError) as exc:
        DaskSchedulerConfig(threads_per_worker=bad_threads)
    assert "threads_per_worker" in str(exc.value)


@pytest.mark.parametrize("bad_chunk_size", [0, -100, True, "1000"])
def test_invalid_chunk_size_rejected(bad_chunk_size):
    """Test that invalid chunk sizes raise ValueError."""
    with pytest.raises(ValueError) as exc:
        DaskSchedulerConfig(chunk_size=bad_chunk_size)
    assert "chunk_size" in str(exc.value)


def test_invalid_boolean_and_string_fields_rejected():
    """Test rejection of invalid processes, fallback flags, scheduler_address, and memory_limit."""
    with pytest.raises(ValueError):
        DaskSchedulerConfig(processes="yes")

    with pytest.raises(ValueError):
        DaskSchedulerConfig(allow_cpu_fallback="no")

    with pytest.raises(ValueError):
        DaskSchedulerConfig(scheduler_address="   ")

    with pytest.raises(ValueError):
        DaskSchedulerConfig(dashboard_address="")

    with pytest.raises(ValueError):
        DaskSchedulerConfig(memory_limit="")

    with pytest.raises(ValueError):
        DaskSchedulerConfig(memory_limit=-512)

    with pytest.raises(ValueError):
        DaskSchedulerConfig(memory_limit=True)
