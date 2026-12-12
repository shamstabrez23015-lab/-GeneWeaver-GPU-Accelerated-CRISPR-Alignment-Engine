"""Shared project configuration for GeneWeaver."""

from dataclasses import dataclass
from typing import Any, Optional

PROJECT_NAME = "GeneWeaver"

# Valid DNA nucleotide bases (including 'N' for undetermined/any base)
VALID_DNA_BASES = frozenset("ATGCN")

# Default chunk size for processing large genomic sequences (number of base pairs)
DEFAULT_CHUNK_SIZE = 100000

# Default maximum number of mismatches allowed for CRISPR alignment
DEFAULT_MAX_MISMATCHES = 3

# Default Dask distributed scheduler configuration (local development defaults)
DEFAULT_DASK_WORKERS = 2
DEFAULT_DASK_THREADS_PER_WORKER = 1
DEFAULT_DASK_PROCESSES = False
DEFAULT_DASK_MEMORY_LIMIT = "auto"
DEFAULT_DASK_SCHEDULER_ADDRESS = None
DEFAULT_DASK_DASHBOARD_ADDRESS = None
DEFAULT_ALLOW_CPU_FALLBACK = True


@dataclass
class DaskSchedulerConfig:
    """Configuration for Dask distributed scheduler and worker initialization.

    Supports local development clusters, remote Dask scheduler addresses, and
    seamless CPU fallback for pipeline integration.

    Attributes:
        n_workers: Number of local Dask workers to launch (must be >= 1).
        threads_per_worker: Number of threads per worker (must be >= 1).
        processes: Whether to use separate OS processes (True) or threads (False).
        memory_limit: Per-worker memory limit (e.g., "2GB", "auto", or None).
        scheduler_address: Optional remote scheduler address (e.g., "tcp://127.0.0.1:8786").
            If None, a local cluster configuration is used.
        dashboard_address: Optional Dask diagnostic dashboard address (e.g., ":8787" or None).
        allow_cpu_fallback: Whether to fall back to sequential CPU execution when Dask
            is unavailable or cluster initialization fails.
        chunk_size: Default genomic chunk size (in base pairs) for distributed workloads.
    """

    n_workers: int = DEFAULT_DASK_WORKERS
    threads_per_worker: int = DEFAULT_DASK_THREADS_PER_WORKER
    processes: bool = DEFAULT_DASK_PROCESSES
    memory_limit: Optional[str | int | float] = DEFAULT_DASK_MEMORY_LIMIT
    scheduler_address: Optional[str] = DEFAULT_DASK_SCHEDULER_ADDRESS
    dashboard_address: Optional[str] = DEFAULT_DASK_DASHBOARD_ADDRESS
    allow_cpu_fallback: bool = DEFAULT_ALLOW_CPU_FALLBACK
    chunk_size: int = DEFAULT_CHUNK_SIZE

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all Dask scheduler configuration fields.

        Raises:
            ValueError: If any field has an invalid type or out-of-range value.
        """
        if isinstance(self.n_workers, bool) or not isinstance(self.n_workers, int) or self.n_workers < 1:
            raise ValueError(f"n_workers must be an integer >= 1, got {self.n_workers!r}.")

        if (
            isinstance(self.threads_per_worker, bool)
            or not isinstance(self.threads_per_worker, int)
            or self.threads_per_worker < 1
        ):
            raise ValueError(
                f"threads_per_worker must be an integer >= 1, got {self.threads_per_worker!r}."
            )

        if not isinstance(self.processes, bool):
            raise ValueError(f"processes must be a bool, got {type(self.processes).__name__}.")

        if not isinstance(self.allow_cpu_fallback, bool):
            raise ValueError(
                f"allow_cpu_fallback must be a bool, got {type(self.allow_cpu_fallback).__name__}."
            )

        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int) or self.chunk_size < 1:
            raise ValueError(f"chunk_size must be an integer >= 1, got {self.chunk_size!r}.")

        if self.scheduler_address is not None:
            if not isinstance(self.scheduler_address, str) or not self.scheduler_address.strip():
                raise ValueError(
                    "scheduler_address must be a non-empty string when provided."
                )
            self.scheduler_address = self.scheduler_address.strip()

        if self.dashboard_address is not None:
            if not isinstance(self.dashboard_address, str) or not self.dashboard_address.strip():
                raise ValueError(
                    "dashboard_address must be a non-empty string when provided."
                )
            self.dashboard_address = self.dashboard_address.strip()

        if self.memory_limit is not None:
            if isinstance(self.memory_limit, bool):
                raise ValueError("memory_limit cannot be a boolean.")
            if isinstance(self.memory_limit, (int, float)):
                if self.memory_limit <= 0:
                    raise ValueError(
                        f"memory_limit must be positive when numeric, got {self.memory_limit}."
                    )
            elif isinstance(self.memory_limit, str):
                if not self.memory_limit.strip():
                    raise ValueError("memory_limit cannot be an empty string.")
                self.memory_limit = self.memory_limit.strip()
            else:
                raise ValueError(
                    f"memory_limit must be a string, positive number, or None, "
                    f"got {type(self.memory_limit).__name__}."
                )

    def is_remote(self) -> bool:
        """Return True if configured to connect to an external Dask scheduler."""
        return self.scheduler_address is not None

    def to_local_cluster_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments suitable for initializing dask.distributed.LocalCluster."""
        return {
            "n_workers": self.n_workers,
            "threads_per_worker": self.threads_per_worker,
            "processes": self.processes,
            "memory_limit": self.memory_limit,
            "dashboard_address": self.dashboard_address,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the configuration into a plain dictionary."""
        return {
            "n_workers": self.n_workers,
            "threads_per_worker": self.threads_per_worker,
            "processes": self.processes,
            "memory_limit": self.memory_limit,
            "scheduler_address": self.scheduler_address,
            "dashboard_address": self.dashboard_address,
            "allow_cpu_fallback": self.allow_cpu_fallback,
            "chunk_size": self.chunk_size,
        }

    @classmethod
    def for_local_dev(
        cls,
        n_workers: int = DEFAULT_DASK_WORKERS,
        threads_per_worker: int = DEFAULT_DASK_THREADS_PER_WORKER,
        allow_cpu_fallback: bool = True,
    ) -> "DaskSchedulerConfig":
        """Create a local development configuration using in-process threaded workers."""
        return cls(
            n_workers=n_workers,
            threads_per_worker=threads_per_worker,
            processes=False,
            memory_limit="auto",
            scheduler_address=None,
            dashboard_address=None,
            allow_cpu_fallback=allow_cpu_fallback,
            chunk_size=DEFAULT_CHUNK_SIZE,
        )

    @classmethod
    def for_pipeline(
        cls,
        n_workers: int = DEFAULT_DASK_WORKERS,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        allow_cpu_fallback: bool = True,
        scheduler_address: Optional[str] = None,
        processes: bool = DEFAULT_DASK_PROCESSES,
    ) -> "DaskSchedulerConfig":
        """Create a configuration tailored for GeneWeaver pipeline integration."""
        return cls(
            n_workers=n_workers,
            threads_per_worker=DEFAULT_DASK_THREADS_PER_WORKER,
            processes=processes,
            memory_limit=DEFAULT_DASK_MEMORY_LIMIT,
            scheduler_address=scheduler_address,
            dashboard_address=None,
            allow_cpu_fallback=allow_cpu_fallback,
            chunk_size=chunk_size,
        )

