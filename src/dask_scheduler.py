"""Dask distributed scheduler initialization and management for GeneWeaver."""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable, Optional

try:
    from src.config import DaskSchedulerConfig
except (ImportError, ModuleNotFoundError):
    from config import DaskSchedulerConfig

logger = logging.getLogger(__name__)


class LocalFuture:
    """Lightweight Future-compatible wrapper used during CPU fallback execution."""

    def __init__(self, value: Any = None, error: Optional[BaseException] = None) -> None:
        self._value = value
        self._error = error

    def result(self) -> Any:
        """Return the computed result or re-raise the captured exception."""
        if self._error is not None:
            raise self._error
        return self._value

    def done(self) -> bool:
        """Return True because synchronous fallback tasks complete immediately."""
        return True


def get_dask_status() -> dict[str, Any]:
    """Check whether Dask and Dask Distributed are installed and importable.

    Does not start any cluster or worker processes.

    Returns:
        dict: A status dictionary containing:
            - available (bool): True if both dask and dask.distributed can be imported.
            - dask_version (str or None): Installed dask version string, or None.
            - distributed_version (str or None): Installed distributed version string, or None.
            - message (str): Diagnostic summary of dependency availability.
    """
    try:
        import dask
        import distributed
        from dask.distributed import Client, LocalCluster  # noqa: F401
    except Exception as err:
        return {
            "available": False,
            "dask_version": None,
            "distributed_version": None,
            "message": f"Dask distributed is unavailable: {err}.",
        }

    return {
        "available": True,
        "dask_version": getattr(dask, "__version__", "unknown"),
        "distributed_version": getattr(distributed, "__version__", "unknown"),
        "message": "Dask distributed is available.",
    }


def _coerce_config(config: Optional[DaskSchedulerConfig | dict[str, Any]]) -> DaskSchedulerConfig:
    """Convert None or dict configurations into a validated DaskSchedulerConfig."""
    if config is None:
        return DaskSchedulerConfig()
    if isinstance(config, DaskSchedulerConfig):
        config.validate()
        return config
    if isinstance(config, dict):
        return DaskSchedulerConfig(**config)
    raise ValueError(
        f"config must be a DaskSchedulerConfig, dict, or None, got {type(config).__name__}."
    )


class DaskSchedulerManager:
    """Manages lifecycle, task submission, and CPU fallback for a Dask scheduler.

    Workers are never started during module import or object instantiation; call
    ``start()`` or use this class as a context manager to initialize workers.
    """

    def __init__(
        self, config: Optional[DaskSchedulerConfig | dict[str, Any]] = None
    ) -> None:
        self.config: DaskSchedulerConfig = _coerce_config(config)
        self.cluster: Any = None
        self.client: Any = None
        self.mode: str = "uninitialized"
        self.last_error: Optional[str] = None
        self.submitted_task_count: int = 0
        self.submission_error_count: int = 0

    @property
    def is_active(self) -> bool:
        """Return True if a live Dask Client is connected."""
        return self.client is not None

    @property
    def is_cpu_fallback(self) -> bool:
        """Return True if the manager is operating in CPU fallback mode."""
        return self.mode == "cpu_fallback"

    def check_health(self) -> dict[str, Any]:
        """Inspect scheduler connectivity and worker availability safely.

        Returns:
            dict: Health snapshot with keys:
                - healthy (bool): True if ready to execute tasks.
                - mode (str): Current manager mode.
                - worker_count (int): Available workers (0 in CPU fallback/inactive).
                - reason (str or None): Explanation when unhealthy or degraded.
        """
        if self.mode == "cpu_fallback":
            return {
                "healthy": True,
                "mode": self.mode,
                "worker_count": 0,
                "reason": self.last_error,
            }

        if not self.is_active:
            return {
                "healthy": False,
                "mode": self.mode,
                "worker_count": 0,
                "reason": f"Scheduler is not active (current mode: '{self.mode}').",
            }

        try:
            info = self.client.scheduler_info()
            workers = info.get("workers", {}) if isinstance(info, dict) else {}
            worker_count = len(workers)
        except Exception as err:
            return {
                "healthy": False,
                "mode": self.mode,
                "worker_count": 0,
                "reason": f"Scheduler communication error: {err}",
            }

        if worker_count < 1:
            return {
                "healthy": False,
                "mode": self.mode,
                "worker_count": 0,
                "reason": "No Dask workers are currently available.",
            }

        return {
            "healthy": True,
            "mode": self.mode,
            "worker_count": worker_count,
            "reason": None,
        }

    def recover_to_cpu_fallback(self, reason: str) -> dict[str, Any]:
        """Transition an unhealthy Dask session to CPU fallback mode if permitted.

        Args:
            reason: Description of the scheduler or worker failure.

        Returns:
            Updated scheduler status dictionary.

        Raises:
            RuntimeError: If ``config.allow_cpu_fallback`` is False.
        """
        self._cleanup_handles()
        self.last_error = reason
        if self.config.allow_cpu_fallback:
            self.mode = "cpu_fallback"
            logger.warning("%s Transitioning to CPU fallback mode.", reason)
            return self.get_status()
        self.mode = "failed"
        raise RuntimeError(reason)

    def __enter__(self) -> "DaskSchedulerManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()

    def start(self) -> dict[str, Any]:
        """Initialize the Dask scheduler and workers according to configuration.

        If Dask is missing or cluster startup fails, falls back to sequential CPU
        execution when ``config.allow_cpu_fallback`` is True, or raises ``RuntimeError``
        when fallback is disabled.

        Returns:
            dict: Current scheduler status after initialization.

        Raises:
            RuntimeError: If Dask initialization fails and ``allow_cpu_fallback`` is False.
        """
        if self.is_active:
            return self.get_status()

        self.last_error = None
        dask_status = get_dask_status()

        if not dask_status["available"]:
            reason = dask_status["message"]
            self.last_error = reason
            if self.config.allow_cpu_fallback:
                self.mode = "cpu_fallback"
                logger.warning("%s Falling back to CPU execution.", reason)
                return self.get_status()
            raise RuntimeError(reason)

        try:
            from dask.distributed import Client, LocalCluster

            if self.config.is_remote():
                self.cluster = None
                self.client = Client(self.config.scheduler_address)
                self.mode = "remote_dask"
            else:
                self.cluster = LocalCluster(**self.config.to_local_cluster_kwargs())
                self.client = Client(self.cluster)
                self.mode = "local_dask"
        except Exception as err:
            self._cleanup_handles()
            self.last_error = str(err)
            if self.config.allow_cpu_fallback:
                self.mode = "cpu_fallback"
                logger.warning(
                    "Failed to initialize Dask scheduler (%s). Falling back to CPU execution.",
                    err,
                )
                return self.get_status()
            raise RuntimeError(f"Failed to initialize Dask scheduler: {err}") from err

        return self.get_status()

    def _cleanup_handles(self) -> None:
        """Safely close any active Dask client and cluster handles."""
        if self.client is not None:
            try:
                self.client.close()
            except Exception as err:
                logger.debug("Ignoring error closing Dask client: %s", err)
            finally:
                self.client = None

        if self.cluster is not None:
            try:
                self.cluster.close()
            except Exception as err:
                logger.debug("Ignoring error closing Dask cluster: %s", err)
            finally:
                self.cluster = None

    def shutdown(self) -> None:
        """Shut down active workers and close client connections cleanly."""
        self._cleanup_handles()
        self.mode = "stopped"

    def _get_worker_count(self) -> int:
        """Return the number of connected Dask workers, or 0 when inactive."""
        if self.client is None:
            return 0
        try:
            info = self.client.scheduler_info()
            workers = info.get("workers", {}) if isinstance(info, dict) else {}
            return len(workers)
        except Exception:
            return 0 if self.config.is_remote() else self.config.n_workers

    def get_worker_details(self) -> list[dict[str, Any]]:
        """Retrieve actual metadata for all currently registered Dask workers.

        Queries ``client.scheduler_info()`` without fabricating worker entries,
        including advertised GPU/CUDA resource annotations when present.
        Returns an empty list when inactive, in CPU fallback, or on error.
        """
        if self.client is None:
            return []
        try:
            info = self.client.scheduler_info()
        except Exception as err:
            logger.debug("Unable to query Dask worker details: %s", err)
            return []

        workers_map = info.get("workers", {}) if isinstance(info, dict) else {}
        if not isinstance(workers_map, dict):
            return []

        details: list[dict[str, Any]] = []
        for addr, meta in workers_map.items():
            meta_dict = meta if isinstance(meta, dict) else {}
            resources = meta_dict.get("resources", {})
            resources_dict = dict(resources) if isinstance(resources, dict) else {}

            gpu_flag: Optional[bool] = None
            if "has_gpu" in meta_dict and isinstance(meta_dict["has_gpu"], bool):
                gpu_flag = meta_dict["has_gpu"]
            elif "gpu" in meta_dict and isinstance(meta_dict["gpu"], bool):
                gpu_flag = meta_dict["gpu"]
            else:
                for res_key in ("GPU", "gpu", "CUDA", "cuda"):
                    if res_key in resources_dict:
                        val = resources_dict[res_key]
                        if isinstance(val, bool):
                            gpu_flag = val
                        elif isinstance(val, (int, float)):
                            gpu_flag = val > 0
                        break

            details.append({
                "worker": str(addr),
                "name": str(meta_dict.get("name", addr)),
                "nthreads": meta_dict.get("nthreads"),
                "memory_limit": meta_dict.get("memory_limit"),
                "status": meta_dict.get("status"),
                "resources": resources_dict,
                "has_gpu": gpu_flag,
                "metrics": dict(meta_dict.get("metrics", {}))
                if isinstance(meta_dict.get("metrics"), dict)
                else {},
            })
        return details

    def get_gpu_capable_workers(self) -> dict[str, Any]:
        """Classify workers by GPU capability without assuming every worker has a GPU.

        Returns:
            dict with:
                - explicit_annotations (bool): True if any worker declares GPU/resources metadata.
                - gpu_workers (list[dict]): Workers eligible for GPU tasks.
                - cpu_workers (list[dict]): CPU-only workers.
                - all_workers (list[dict]): Full worker list.
        """
        workers = self.get_worker_details()
        if not workers:
            return {
                "explicit_annotations": False,
                "gpu_workers": [],
                "cpu_workers": [],
                "all_workers": [],
            }

        has_explicit = any(w.get("has_gpu") is not None or bool(w.get("resources")) for w in workers)
        if not has_explicit:
            # No worker advertises per-worker resource metadata (e.g., default LocalCluster).
            # Callers must coordinate GPU usage using host CUDA availability and concurrency limits.
            return {
                "explicit_annotations": False,
                "gpu_workers": [],
                "cpu_workers": list(workers),
                "all_workers": workers,
            }

        gpu_workers = [w for w in workers if w.get("has_gpu") is True]
        cpu_workers = [w for w in workers if w.get("has_gpu") is not True]
        return {
            "explicit_annotations": True,
            "gpu_workers": gpu_workers,
            "cpu_workers": cpu_workers,
            "all_workers": workers,
        }

    def get_workload_monitor_snapshot(
        self, submitted_tasks: Optional[Iterable[dict[str, Any]]] = None
    ) -> dict[str, Any]:
        """Collect live worker availability and task execution progress metrics.

        Inspects actual Dask ``scheduler_info()`` and future states rather than
        using hardcoded estimates.
        """
        health = self.check_health()
        workers = self.get_worker_details()
        worker_count = len(workers) if self.is_active else 0
        gpu_classification = self.get_gpu_capable_workers() if self.is_active else {
            "explicit_annotations": False,
            "gpu_workers": [],
            "cpu_workers": [],
        }

        total_tasks = 0
        completed_tasks = 0
        successful_tasks = 0
        failed_tasks = 0
        pending_tasks = 0
        missing_tasks = 0
        per_worker_tasks: dict[str, int] = {w["worker"]: 0 for w in workers}

        if submitted_tasks is not None:
            for entry in submitted_tasks:
                total_tasks += 1
                if not isinstance(entry, dict):
                    missing_tasks += 1
                    continue

                assigned = entry.get("assigned_worker")
                if isinstance(assigned, str):
                    per_worker_tasks[assigned] = per_worker_tasks.get(assigned, 0) + 1

                entry_status = entry.get("status")
                future = entry.get("future")

                if entry_status in ("completed", "recovered_cpu", "cpu_fallback", "cpu_fallback_after_error"):
                    completed_tasks += 1
                    successful_tasks += 1
                    continue
                if entry_status in ("submission_failed", "failed"):
                    failed_tasks += 1
                    continue
                if entry_status == "missing":
                    missing_tasks += 1
                    continue
                if future is None:
                    missing_tasks += 1
                    continue

                if isinstance(future, LocalFuture):
                    completed_tasks += 1
                    if future._error is not None:
                        failed_tasks += 1
                    else:
                        successful_tasks += 1
                    continue

                fut_status = getattr(future, "status", None)
                if isinstance(fut_status, str):
                    lowered = fut_status.lower()
                    if lowered == "finished":
                        completed_tasks += 1
                        successful_tasks += 1
                        continue
                    if lowered in ("error", "erred", "cancelled", "lost"):
                        failed_tasks += 1
                        continue
                    if lowered in ("pending", "processing", "waiting"):
                        pending_tasks += 1
                        continue

                done_fn = getattr(future, "done", None)
                done_val = done_fn() if callable(done_fn) else None
                if isinstance(done_val, bool):
                    if done_val:
                        completed_tasks += 1
                        successful_tasks += 1
                    else:
                        pending_tasks += 1
                else:
                    pending_tasks += 1

        return {
            "scheduler_mode": self.mode,
            "healthy": health["healthy"],
            "workers_available": worker_count,
            "gpu_workers_available": len(gpu_classification["gpu_workers"]),
            "cpu_workers_available": len(gpu_classification["cpu_workers"]),
            "explicit_gpu_resources": gpu_classification["explicit_annotations"],
            "workers": workers,
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
            "pending_tasks": pending_tasks,
            "missing_tasks": missing_tasks,
            "per_worker_assigned_tasks": per_worker_tasks,
            "reason": health["reason"],
        }

    def _get_scheduler_address(self) -> Optional[str]:
        """Return the active scheduler address if connected."""
        if self.client is not None:
            addr = getattr(self.client, "scheduler_address", None)
            if addr is not None:
                return str(addr)
            if hasattr(self.client, "scheduler") and hasattr(self.client.scheduler, "address"):
                return str(self.client.scheduler.address)
        if self.cluster is not None and hasattr(self.cluster, "scheduler_address"):
            return str(self.cluster.scheduler_address)
        return self.config.scheduler_address

    def get_status(self) -> dict[str, Any]:
        """Return a structured status snapshot of the scheduler manager."""
        active = self.is_active
        worker_count = self._get_worker_count() if active else 0
        scheduler_address = self._get_scheduler_address() if active else self.config.scheduler_address

        if active:
            message = (
                f"Dask scheduler active in '{self.mode}' mode with "
                f"{worker_count} worker(s)."
            )
        elif self.mode == "cpu_fallback":
            message = (
                f"Operating in CPU fallback mode ({self.last_error or 'Dask unavailable'})."
            )
        elif self.mode == "stopped":
            message = "Dask scheduler has been shut down."
        else:
            message = "Dask scheduler is initialized but not started."

        return {
            "active": active,
            "mode": self.mode,
            "fallback_active": self.mode == "cpu_fallback",
            "worker_count": worker_count,
            "scheduler_address": scheduler_address,
            "config": self.config.to_dict(),
            "last_error": self.last_error,
            "submitted_task_count": self.submitted_task_count,
            "submission_error_count": self.submission_error_count,
            "message": message,
        }

    def submit(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Submit a task to Dask workers, or execute locally in CPU fallback mode.

        Args:
            func: Callable task function.
            *args: Positional arguments forwarded to ``func``.
            **kwargs: Keyword arguments forwarded to ``func``.

        Returns:
            A Dask Future when active, or a ``LocalFuture`` in CPU fallback mode.

        Raises:
            ValueError: If ``func`` is not callable.
            RuntimeError: If the scheduler has not been started (or was stopped) and
                is not in ``cpu_fallback`` mode.
        """
        if not callable(func):
            raise ValueError(f"Submitted task must be callable, got {type(func).__name__}.")

        if self.is_active:
            try:
                future = self.client.submit(func, *args, **kwargs)
                self.submitted_task_count += 1
                return future
            except Exception:
                self.submission_error_count += 1
                raise

        if self.mode == "cpu_fallback":
            self.submitted_task_count += 1
            try:
                return LocalFuture(value=func(*args, **kwargs))
            except Exception as err:
                return LocalFuture(error=err)

        raise RuntimeError(
            f"Cannot submit task while scheduler is in '{self.mode}' state. "
            "Call start() first."
        )

    def gather(self, futures: Iterable[Any]) -> list[Any]:
        """Collect results from submitted futures in order.

        Args:
            futures: Iterable of Dask Futures or ``LocalFuture`` objects.

        Returns:
            List of computed results matching input future order.
        """
        future_list = list(futures)
        if not future_list:
            return []

        if self.is_active and not all(isinstance(f, LocalFuture) for f in future_list):
            return list(self.client.gather(future_list))

        return [f.result() if hasattr(f, "result") else f for f in future_list]

    def map(self, func: Callable[..., Any], *iterables: Iterable[Any], **kwargs: Any) -> list[Any]:
        """Submit a function mapped over iterables, returning futures.

        Args:
            func: Callable to apply to each element tuple.
            *iterables: One or more iterables of arguments.
            **kwargs: Additional keyword arguments forwarded to Dask ``client.map``.

        Returns:
            List of Dask Futures or ``LocalFuture`` instances.
        """
        if not callable(func):
            raise ValueError(f"Mapped function must be callable, got {type(func).__name__}.")

        zipped_args = list(zip(*iterables))
        if not zipped_args:
            return []

        if self.is_active:
            return list(self.client.map(func, *iterables, **kwargs))

        if self.mode == "cpu_fallback":
            return [self.submit(func, *item_args) for item_args in zipped_args]

        raise RuntimeError(
            f"Cannot map tasks while scheduler is in '{self.mode}' state. "
            "Call start() first."
        )


def initialize_dask_scheduler(
    config: Optional[DaskSchedulerConfig | dict[str, Any]] = None,
) -> DaskSchedulerManager:
    """Create and start a DaskSchedulerManager with the given configuration."""
    manager = DaskSchedulerManager(config=config)
    manager.start()
    return manager


def shutdown_dask_scheduler(manager: Optional[DaskSchedulerManager]) -> None:
    """Safely shut down a DaskSchedulerManager instance if provided."""
    if manager is not None:
        manager.shutdown()
