"""Unit tests for Dask distributed scheduler initialization and management."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path when running pytest directly without python -m
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from src.config import DaskSchedulerConfig
from src.dask_scheduler import (
    DaskSchedulerManager,
    LocalFuture,
    get_dask_status,
    initialize_dask_scheduler,
    shutdown_dask_scheduler,
)


def test_module_import_does_not_start_workers():
    """Test that importing src.dask_scheduler does not initialize any cluster or workers."""
    module_path = project_root / "src" / "dask_scheduler.py"
    spec = importlib.util.spec_from_file_location("_isolated_dask_scheduler", module_path)
    assert spec is not None and spec.loader is not None
    isolated_module = importlib.util.module_from_spec(spec)

    mock_distributed = MagicMock()
    with patch.dict(sys.modules, {"dask": MagicMock(), "dask.distributed": mock_distributed}):
        spec.loader.exec_module(isolated_module)
        mock_distributed.LocalCluster.assert_not_called()
        mock_distributed.Client.assert_not_called()


def test_get_dask_status_when_missing():
    """Test graceful handling when dask or distributed packages are missing."""
    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        status = get_dask_status()

    assert status["available"] is False
    assert status["dask_version"] is None
    assert status["distributed_version"] is None
    assert "unavailable" in status["message"].lower()


def test_get_dask_status_when_available():
    """Test detection of Dask and Distributed versions when available."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_dist.Client = MagicMock()
    mock_dist.LocalCluster = MagicMock()

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        status = get_dask_status()

    assert status["available"] is True
    assert status["dask_version"] == "2025.1.0"
    assert status["distributed_version"] == "2025.1.0"


def test_scheduler_missing_dask_falls_back_to_cpu():
    """Test that missing Dask falls back cleanly to CPU mode when allow_cpu_fallback=True."""
    cfg = DaskSchedulerConfig(allow_cpu_fallback=True)
    manager = DaskSchedulerManager(cfg)

    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        status = manager.start()

    assert status["active"] is False
    assert status["fallback_active"] is True
    assert status["mode"] == "cpu_fallback"
    assert manager.is_cpu_fallback is True

    # Tasks should still work via LocalFuture in CPU fallback mode
    future = manager.submit(lambda x, y: x + y, 3, 4)
    assert isinstance(future, LocalFuture)
    assert manager.gather([future]) == [7]

    mapped = manager.map(lambda x: x * 2, [1, 2, 3])
    assert manager.gather(mapped) == [2, 4, 6]

    manager.shutdown()
    assert manager.mode == "stopped"


def test_scheduler_missing_dask_raises_when_fallback_disabled():
    """Test that missing Dask raises RuntimeError if allow_cpu_fallback=False."""
    cfg = DaskSchedulerConfig(allow_cpu_fallback=False)
    manager = DaskSchedulerManager(cfg)

    with patch.dict(sys.modules, {"dask": None, "distributed": None, "dask.distributed": None}):
        with pytest.raises(RuntimeError) as exc:
            manager.start()
    assert "unavailable" in str(exc.value).lower()


def test_local_cluster_initialization_and_shutdown():
    """Test mocked local distributed cluster initialization, task execution, and shutdown."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")

    mock_cluster = MagicMock()
    mock_cluster.scheduler_address = "tcp://127.0.0.1:55555"
    mock_client = MagicMock()
    mock_client.scheduler_address = "tcp://127.0.0.1:55555"
    mock_client.scheduler_info.return_value = {"workers": {"w1": {}, "w2": {}}}

    mock_future = MagicMock()
    mock_client.submit.return_value = mock_future
    mock_client.gather.return_value = ["ok"]

    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    cfg = DaskSchedulerConfig(n_workers=2, threads_per_worker=1, processes=False)

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        manager = initialize_dask_scheduler(cfg)
        status = manager.get_status()

        assert status["active"] is True
        assert status["mode"] == "local_dask"
        assert status["fallback_active"] is False
        assert status["worker_count"] == 2
        assert status["scheduler_address"] == "tcp://127.0.0.1:55555"

        fut = manager.submit(lambda x: x, "hello")
        assert fut is mock_future
        assert manager.gather([fut]) == ["ok"]

        shutdown_dask_scheduler(manager)
        mock_client.close.assert_called_once()
        mock_cluster.close.assert_called_once()
        assert manager.is_active is False


def test_remote_scheduler_connection():
    """Test connecting to a remote scheduler address without creating LocalCluster."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")

    mock_client = MagicMock()
    mock_client.scheduler_address = "tcp://10.0.0.5:8786"
    mock_client.scheduler_info.return_value = {"workers": {"w1": {}, "w2": {}, "w3": {}, "w4": {}}}
    mock_dist.Client.return_value = mock_client

    cfg = DaskSchedulerConfig(scheduler_address="tcp://10.0.0.5:8786")

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        with DaskSchedulerManager(cfg) as manager:
            status = manager.get_status()
            assert status["active"] is True
            assert status["mode"] == "remote_dask"
            assert status["worker_count"] == 4
            mock_dist.LocalCluster.assert_not_called()
            mock_dist.Client.assert_called_once_with("tcp://10.0.0.5:8786")

    mock_client.close.assert_called_once()


def test_cluster_startup_failure_fallback_and_strict():
    """Test handling when LocalCluster raises an error during initialization."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")
    mock_dist.LocalCluster.side_effect = OSError("Port binding failed")

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        # Fallback enabled
        mgr_fb = DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=True))
        status = mgr_fb.start()
        assert status["fallback_active"] is True
        assert status["mode"] == "cpu_fallback"
        assert "Port binding failed" in status["last_error"]

        # Fallback disabled
        mgr_strict = DaskSchedulerManager(DaskSchedulerConfig(allow_cpu_fallback=False))
        with pytest.raises(RuntimeError) as exc:
            mgr_strict.start()
        assert "Port binding failed" in str(exc.value)


def test_invalid_manager_config_and_unstarted_submit():
    """Test invalid config types and submitting before start()."""
    with pytest.raises(ValueError):
        DaskSchedulerManager(config="invalid")

    mgr = DaskSchedulerManager()
    with pytest.raises(RuntimeError):
        mgr.submit(lambda: 1)

    with pytest.raises(ValueError):
        mgr.submit("not_callable")


def test_scheduler_health_worker_details_and_monitor_snapshot():
    """Test live worker details, health checks, recovery, and workload monitoring."""
    mock_dask = MagicMock(__version__="2025.1.0")
    mock_dist = MagicMock(__version__="2025.1.0")

    mock_cluster = MagicMock()
    mock_client = MagicMock()
    mock_client.scheduler_info.return_value = {
        "workers": {
            "tcp://127.0.0.1:4001": {"name": "w1", "nthreads": 2, "memory_limit": 1024, "status": "running"},
            "tcp://127.0.0.1:4002": {"name": "w2", "nthreads": 1, "memory_limit": 1024, "status": "running"},
        }
    }
    mock_dist.LocalCluster.return_value = mock_cluster
    mock_dist.Client.return_value = mock_client

    with patch.dict(
        sys.modules,
        {"dask": mock_dask, "distributed": mock_dist, "dask.distributed": mock_dist},
    ):
        mgr = initialize_dask_scheduler(DaskSchedulerConfig(n_workers=2, allow_cpu_fallback=True))
        health = mgr.check_health()
        assert health["healthy"] is True
        assert health["worker_count"] == 2

        workers = mgr.get_worker_details()
        assert len(workers) == 2
        assert workers[0]["nthreads"] == 2

        done_fut = MagicMock(status="finished")
        pending_fut = MagicMock(status="pending")
        err_fut = MagicMock(status="error")

        snapshot = mgr.get_workload_monitor_snapshot([
            {"task_id": 0, "assigned_worker": "tcp://127.0.0.1:4001", "future": done_fut},
            {"task_id": 1, "assigned_worker": "tcp://127.0.0.1:4002", "future": pending_fut},
            {"task_id": 2, "assigned_worker": "tcp://127.0.0.1:4001", "future": err_fut},
        ])
        assert snapshot["workers_available"] == 2
        assert snapshot["total_tasks"] == 3
        assert snapshot["completed_tasks"] == 1
        assert snapshot["successful_tasks"] == 1
        assert snapshot["pending_tasks"] == 1
        assert snapshot["failed_tasks"] == 1
        assert snapshot["per_worker_assigned_tasks"]["tcp://127.0.0.1:4001"] == 2

        # Simulate all workers disconnecting
        mock_client.scheduler_info.return_value = {"workers": {}}
        unhealthy = mgr.check_health()
        assert unhealthy["healthy"] is False
        assert "No Dask workers" in unhealthy["reason"]

        fb_status = mgr.recover_to_cpu_fallback(unhealthy["reason"])
        assert fb_status["fallback_active"] is True
        assert mgr.is_cpu_fallback is True
        shutdown_dask_scheduler(mgr)
