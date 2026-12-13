"""
GeneWeaver: GPU-Accelerated CRISPR Alignment Engine
Terminal Dashboard (Week 3 Day 1)

A clean, modular terminal interface built with Textual with a structured
layout including a Header, Sidebar (system, GPU status, GPU memory, and
distributed processing status), Main Content area (processing info, progress bar,
alignment results with mismatch visualization, biological scoring results,
benchmark results), and Footer. Provides dynamic update capabilities for scan
status, progress, alignment results DataTable, biological scoring results,
distributed processing status, benchmark results, and GPU diagnostics.
"""

from __future__ import annotations

import importlib.util
import math

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container
from textual.widgets import DataTable, Footer, Header, Label, ProgressBar

# Required fields for update_alignment_results
_REQUIRED_RESULT_FIELDS = frozenset(
    {"record_id", "start", "end", "matched_sequence", "mismatch_count"}
)

# Required fields for update_gpu_diagnostics
_REQUIRED_DIAGNOSTICS_FIELDS = frozenset(
    {"available", "device_name", "free_bytes", "total_bytes", "used_bytes", "message"}
)

# Required fields for update_benchmark_results
_REQUIRED_BENCHMARK_FIELDS = frozenset(
    {
        "cpu_average_seconds",
        "gpu_average_seconds",
        "speedup",
        "cpu_match_count",
        "gpu_match_count",
        "results_match",
        "gpu_available",
        "message",
    }
)

# Required fields for update_distributed_status
_REQUIRED_DISTRIBUTED_FIELDS = frozenset(
    {"dask_available", "scheduler_available", "state"}
)

# Required fields for update_scoring_results
_REQUIRED_SCORING_FIELDS = frozenset(
    {
        "target_sequence",
        "off_target_sequence",
        "mismatch_count",
        "pam_info",
        "severity_score",
    }
)

# Demo label disclaimer
DEMO_LABEL_TEXT: str = "DEMO DATA — sample only; no real genome scan performed"

# Sample alignment results for demo purposes
DEMO_ALIGNMENT_RESULTS: list[dict] = [
    {
        "record_id": "DEMO-SITE-001",
        "start": 10500,
        "end": 10523,
        "matched_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
        "mismatch_count": 0,
        "mismatch_positions": [],
    },
    {
        "record_id": "DEMO-SITE-002",
        "start": 42100,
        "end": 42123,
        "matched_sequence": "GAGTCCGATCAGAAGAAGAATGG",
        "mismatch_count": 1,
        "mismatch_positions": [8],
    },
    {
        "record_id": "DEMO-SITE-003",
        "start": 89450,
        "end": 89473,
        "matched_sequence": "GAGTCCGATCAGAAGAAGAAGGG",
        "mismatch_count": 2,
        "mismatch_positions": [8, 20],
    },
    {
        "record_id": "DEMO-SITE-004",
        "start": 120300,
        "end": 120323,
        "matched_sequence": "GCGTCCGATCAGAAGAAGAAGGG",
        "mismatch_count": 3,
        "mismatch_positions": [1, 8, 20],
    },
]


class ProjectStatusPanel(Container):
    """Sidebar panel displaying project information and engine readiness."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "Project Status"
        self._current_status: str = "Not started"
        self.scan_status_widget = Label(
            f"[b]Scan status:[/b] {self._current_status}",
            id="scan-status",
            classes="stat-line",
        )

    def compose(self) -> ComposeResult:
        yield Label("[b]Project status:[/b] Ready", id="status-project", classes="stat-line")
        yield Label("[b]Genome file:[/b] Not loaded", id="status-genome", classes="stat-line")
        yield self.scan_status_widget
        yield Label("[b]CPU engine:[/b] Not started", id="status-cpu-engine", classes="stat-line")
        yield Label("[b]GPU engine:[/b] Not connected", id="status-gpu-engine", classes="stat-line")
        yield Label("[b]GPU memory:[/b] Not available yet", id="status-gpu-memory", classes="stat-line")

    def update_status(self, status: str) -> None:
        """Update the scan status label display."""
        self._current_status = status
        self.scan_status_widget.update(f"[b]Scan status:[/b] {status}")


class GpuStatusPanel(Container):
    """Sidebar panel displaying GPU accelerator status and device information."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "GPU Status"
        self._gpu_status: str = "Not checked"
        self._gpu_device: str = "Not detected"
        self.gpu_status_widget = Label(
            f"[b]GPU Status:[/b] {self._gpu_status}",
            id="gpu-status",
            classes="stat-line",
        )
        self.gpu_device_widget = Label(
            f"[b]GPU Device:[/b] {self._gpu_device}",
            id="gpu-device",
            classes="stat-line",
        )
        self.status_widget = self.gpu_status_widget
        self.device_widget = self.gpu_device_widget

    def compose(self) -> ComposeResult:
        yield self.gpu_status_widget
        yield self.gpu_device_widget

    def update_status(self, status: str, device_name: str | None = None) -> None:
        """Update GPU status and device name label displays."""
        self._gpu_status = status
        self.gpu_status_widget.update(f"[b]GPU Status:[/b] {status}")
        if device_name is not None:
            self._gpu_device = device_name
            self.gpu_device_widget.update(f"[b]GPU Device:[/b] {device_name}")

    def update_gpu_status(self, status: str, device_name: str | None = None) -> None:
        """Alias for update_status."""
        self.update_status(status, device_name)

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            if selector == "#gpu-status" and hasattr(self, "gpu_status_widget"):
                return self.gpu_status_widget
            if selector == "#gpu-device" and hasattr(self, "gpu_device_widget"):
                return self.gpu_device_widget
            raise


def format_bytes(num_bytes: int) -> str:
    """Format byte counts into human-readable strings with appropriate units (B, KB, MB, GB, TB).

    Uses binary prefixes (1024 bytes = 1 KB).
    """
    if num_bytes < 1024:
        return f"{num_bytes} B"
    units = ["KB", "MB", "GB", "TB", "PB"]
    val = float(num_bytes)
    for unit in units:
        val /= 1024.0
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.2f} {unit}"
    return f"{val:.2f} PB"


class GpuMemoryPanel(Container):
    """Sidebar panel displaying GPU memory utilization and capacity."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "GPU Memory"
        self._memory_status: str = "Not checked"
        self._total_memory: str = "Not available"
        self._used_memory: str = "Not available"
        self._free_memory: str = "Not available"

        self.memory_status_widget = Label(
            f"[b]GPU Memory Status:[/b] {self._memory_status}",
            id="gpu-memory-status",
            classes="stat-line",
        )
        self.total_memory_widget = Label(
            f"[b]Total GPU Memory:[/b] {self._total_memory}",
            id="gpu-memory-total",
            classes="stat-line",
        )
        self.used_memory_widget = Label(
            f"[b]Used GPU Memory:[/b] {self._used_memory}",
            id="gpu-memory-used",
            classes="stat-line",
        )
        self.free_memory_widget = Label(
            f"[b]Free GPU Memory:[/b] {self._free_memory}",
            id="gpu-memory-free",
            classes="stat-line",
        )

    def compose(self) -> ComposeResult:
        yield self.memory_status_widget
        yield self.total_memory_widget
        yield self.used_memory_widget
        yield self.free_memory_widget

    def update_memory(
        self,
        status: str,
        total: str = "Not available",
        used: str = "Not available",
        free: str = "Not available",
    ) -> None:
        """Update GPU memory labels."""
        self._memory_status = status
        self._total_memory = total
        self._used_memory = used
        self._free_memory = free

        self.memory_status_widget.update(f"[b]GPU Memory Status:[/b] {status}")
        self.total_memory_widget.update(f"[b]Total GPU Memory:[/b] {total}")
        self.used_memory_widget.update(f"[b]Used GPU Memory:[/b] {used}")
        self.free_memory_widget.update(f"[b]Free GPU Memory:[/b] {free}")

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#gpu-memory-status": self.memory_status_widget,
                "#gpu-memory-total": self.total_memory_widget,
                "#gpu-memory-used": self.used_memory_widget,
                "#gpu-memory-free": self.free_memory_widget,
            }
            if selector in mapping:
                return mapping[selector]
            raise


def detect_dask_availability(client=None) -> dict:
    """Safely check whether Dask and Dask distributed are available in the environment.

    When an active Dask ``client`` is supplied, attempts to inspect real
    ``scheduler_info()`` without inventing worker or task metrics.
    Never connects to remote clusters on its own or fabricates worker info.
    """
    has_dask = importlib.util.find_spec("dask") is not None
    has_distributed = importlib.util.find_spec("distributed") is not None
    available = has_dask and has_distributed
    if not available:
        missing = [
            name
            for name, present in (("dask", has_dask), ("distributed", has_distributed))
            if not present
        ]
        return {
            "dask_available": False,
            "scheduler_available": False,
            "state": "Unavailable",
            "workers": None,
            "running_tasks": None,
            "pending_tasks": None,
            "completed_tasks": None,
            "failed_tasks": None,
            "total_tasks": None,
            "progress": None,
            "scheduler_address": None,
            "message": f"Dask unavailable ({', '.join(missing)} not installed)",
        }

    if client is not None:
        try:
            info = client.scheduler_info()
            if not isinstance(info, dict):
                raise ValueError("Invalid scheduler_info payload")
            workers = info.get("workers")
            address = info.get("address") or getattr(client, "scheduler", None)
            addr_str = str(address) if address is not None else None
            return {
                "dask_available": True,
                "scheduler_available": True,
                "state": "Idle",
                "workers": workers if isinstance(workers, (dict, list, tuple)) else None,
                "running_tasks": None,
                "pending_tasks": None,
                "completed_tasks": None,
                "failed_tasks": None,
                "total_tasks": None,
                "progress": None,
                "scheduler_address": addr_str,
                "message": "Connected to Dask scheduler",
            }
        except Exception as exc:
            return {
                "dask_available": True,
                "scheduler_available": False,
                "state": "Unavailable",
                "workers": None,
                "running_tasks": None,
                "pending_tasks": None,
                "completed_tasks": None,
                "failed_tasks": None,
                "total_tasks": None,
                "progress": None,
                "scheduler_address": None,
                "message": f"Dask scheduler unavailable ({exc})",
            }

    return {
        "dask_available": True,
        "scheduler_available": False,
        "state": "Idle",
        "workers": None,
        "running_tasks": None,
        "pending_tasks": None,
        "completed_tasks": None,
        "failed_tasks": None,
        "total_tasks": None,
        "progress": None,
        "scheduler_address": None,
        "message": "Dask installed; no active scheduler attached",
    }


def _summarize_dask_workers(
    workers: list | tuple | dict | int | None,
) -> tuple[int | None, str, str]:
    """Summarize actual Dask worker info into (count, summary_text, details_text).

    Returns (None, 'Not reported', 'Not reported') when workers is None.
    """
    if workers is None:
        return None, "Not reported", "Not reported"

    if isinstance(workers, int):
        return workers, f"{workers} active", f"{workers} active worker(s) reported"

    entries: list[tuple[str, str | None]] = []
    if isinstance(workers, dict):
        for addr, meta in workers.items():
            if isinstance(meta, dict):
                label = str(meta.get("name") or meta.get("id") or addr)
                w_status = meta.get("status")
                threads = meta.get("nthreads")
                extra_parts = []
                if w_status is not None:
                    extra_parts.append(str(w_status))
                if threads is not None and not isinstance(threads, bool):
                    extra_parts.append(f"{threads}t")
                detail = ", ".join(extra_parts) if extra_parts else None
                entries.append((label, detail))
            else:
                entries.append((str(addr), str(meta) if meta is not None else None))
    else:
        for item in workers:
            if isinstance(item, dict):
                label = str(item.get("name") or item.get("id") or item.get("address") or "worker")
                w_status = item.get("status")
                threads = item.get("nthreads")
                extra_parts = []
                if w_status is not None:
                    extra_parts.append(str(w_status))
                if threads is not None and not isinstance(threads, bool):
                    extra_parts.append(f"{threads}t")
                detail = ", ".join(extra_parts) if extra_parts else None
                entries.append((label, detail))
            else:
                entries.append((str(item), None))

    count = len(entries)
    if count == 0:
        return 0, "0 active", "No active workers connected"

    names = [name for name, _ in entries]
    if count <= 3:
        summary = f"{count} active ({', '.join(names)})"
    else:
        summary = f"{count} active ({', '.join(names[:3])}, +{count - 3} more)"

    formatted_details = [
        f"{name} ({detail})" if detail else name for name, detail in entries[:4]
    ]
    if count > 4:
        formatted_details.append(f"+{count - 4} more")
    details = ", ".join(formatted_details)
    return count, summary, details


def _resolve_distributed_progress(
    progress: int | float | None,
    completed_tasks: int | None,
    pending_tasks: int | None,
    running_tasks: int | None,
    failed_tasks: int | None,
    total_tasks: int | None,
) -> int | None:
    """Compute a 0-100 progress percentage only when real progress data exists."""
    if progress is not None:
        if (
            isinstance(progress, bool)
            or not isinstance(progress, (int, float))
            or not math.isfinite(float(progress))
            or not (0.0 <= float(progress) <= 100.0)
        ):
            raise ValueError(
                f"'progress' must be a finite number between 0 and 100, got {progress!r}"
            )
        return int(round(float(progress)))

    if total_tasks is not None:
        if isinstance(total_tasks, bool) or not isinstance(total_tasks, int) or total_tasks < 0:
            raise ValueError("'total_tasks' must be a non-negative integer or None.")
        if total_tasks > 0 and completed_tasks is not None:
            ratio = max(0.0, min(1.0, completed_tasks / total_tasks))
            return int(round(ratio * 100))
        return None

    if completed_tasks is not None and pending_tasks is not None:
        total = completed_tasks + pending_tasks + (running_tasks or 0) + (failed_tasks or 0)
        if total > 0:
            return int(round(max(0.0, min(1.0, completed_tasks / total)) * 100))
    return None


def _resolve_mismatch_indices(
    sequence: str,
    mismatch_positions: list[int] | tuple[int, ...] | None = None,
    target_sequence: str | None = None,
) -> list[int]:
    """Return sorted unique 0-based mismatch indices within bounds of ``sequence``."""
    indices: set[int] = set()
    if mismatch_positions is not None:
        for pos in mismatch_positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and 0 <= pos < len(sequence):
                indices.add(pos)
    elif target_sequence is not None and len(target_sequence) == len(sequence):
        for idx, (t_base, m_base) in enumerate(zip(target_sequence, sequence)):
            if t_base.upper() != m_base.upper():
                indices.add(idx)
    return sorted(indices)


def _format_highlighted_sequence(sequence: str, mismatch_indices: set[int]) -> Text:
    """Build a Rich Text representation highlighting mismatch positions in a sequence."""
    text = Text(sequence)
    for idx in sorted(mismatch_indices):
        if 0 <= idx < len(sequence):
            text.stylize("bold bright_red underline", idx, idx + 1)
    return text


def _build_alignment_match_line(
    offtarget: str,
    mismatch_indices: set[int],
    target: str | None = None,
) -> Text:
    """Build a character-aligned match/mismatch indicator line for terminal display."""
    line = Text()
    match_char = "|" if target is not None else "·"
    for idx in range(len(offtarget)):
        if idx in mismatch_indices:
            line.append("^", style="bold bright_red")
        else:
            line.append(match_char, style="green" if target is not None else "dim")
    return line


class DistributedStatusPanel(Container):
    """Sidebar panel displaying Dask distributed scheduler, worker, and progress status."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "Distributed Processing"
        self._dask_status: str = "Not checked"
        self._scheduler_status: str = "Not checked"
        self._worker_availability: str = "Not checked"
        self._active_workers_count: str = "Not available"
        self._workers_display: str = "Not available"
        self._worker_details_display: str = "Not available"
        self._processing_state: str = "Not started"
        self._tasks_display: str = "Not available"
        self._pending_tasks_display: str = "Not available"
        self._progress_display: str = "Not available"
        self._details_display: str = "Not checked"

        self.dask_availability_widget = Label(
            f"[b]Dask:[/b] {self._dask_status}",
            id="distributed-dask-availability",
            classes="stat-line",
        )
        self.scheduler_status_widget = Label(
            f"[b]Scheduler:[/b] {self._scheduler_status}",
            id="distributed-scheduler-status",
            classes="stat-line",
        )
        self.worker_availability_widget = Label(
            f"[b]Worker Availability:[/b] {self._worker_availability}",
            id="distributed-worker-availability",
            classes="stat-line",
        )
        self.active_workers_count_widget = Label(
            f"[b]Active Workers:[/b] {self._active_workers_count}",
            id="distributed-active-workers-count",
            classes="stat-line",
        )
        self.workers_widget = Label(
            f"[b]Workers:[/b] {self._workers_display}",
            id="distributed-workers",
            classes="stat-line",
        )
        self.worker_details_widget = Label(
            f"[b]Worker Details:[/b] {self._worker_details_display}",
            id="distributed-worker-details",
            classes="stat-line",
        )
        self.processing_state_widget = Label(
            f"[b]Processing State:[/b] {self._processing_state}",
            id="distributed-processing-state",
            classes="stat-line",
        )
        self.task_counts_widget = Label(
            f"[b]Tasks:[/b] {self._tasks_display}",
            id="distributed-task-counts",
            classes="stat-line",
        )
        self.pending_tasks_widget = Label(
            f"[b]Pending Tasks:[/b] {self._pending_tasks_display}",
            id="distributed-pending-tasks",
            classes="stat-line",
        )
        self.distributed_progress_label = Label(
            f"[b]Distributed Progress:[/b] {self._progress_display}",
            id="distributed-progress-label",
            classes="stat-line",
        )
        self.distributed_progress_bar = ProgressBar(
            total=100,
            show_eta=False,
            id="distributed-progress-bar",
        )
        self.status_message_widget = Label(
            f"[b]Details:[/b] {self._details_display}",
            id="distributed-status-message",
            classes="stat-line",
        )

    def compose(self) -> ComposeResult:
        yield self.dask_availability_widget
        yield self.scheduler_status_widget
        yield self.worker_availability_widget
        yield self.active_workers_count_widget
        yield self.workers_widget
        yield self.worker_details_widget
        yield self.processing_state_widget
        yield self.task_counts_widget
        yield self.pending_tasks_widget
        yield self.distributed_progress_label
        yield self.distributed_progress_bar
        yield self.status_message_widget

    def update_status(
        self,
        *,
        dask_status: str,
        scheduler_status: str,
        workers_display: str,
        processing_state: str,
        tasks_display: str,
        details: str,
        worker_availability: str = "Not available",
        active_workers_count: str = "Not available",
        worker_details: str = "Not available",
        pending_tasks_display: str = "Not available",
        progress_value: int | None = None,
        progress_display: str = "Not available",
    ) -> None:
        """Update all distributed processing status, worker, and progress widgets."""
        self._dask_status = dask_status
        self._scheduler_status = scheduler_status
        self._worker_availability = worker_availability
        self._active_workers_count = active_workers_count
        self._workers_display = workers_display
        self._worker_details_display = worker_details
        self._processing_state = processing_state
        self._tasks_display = tasks_display
        self._pending_tasks_display = pending_tasks_display
        self._progress_display = progress_display
        self._details_display = details

        self.dask_availability_widget.update(f"[b]Dask:[/b] {dask_status}")
        self.scheduler_status_widget.update(f"[b]Scheduler:[/b] {scheduler_status}")
        self.worker_availability_widget.update(
            f"[b]Worker Availability:[/b] {worker_availability}"
        )
        self.active_workers_count_widget.update(
            f"[b]Active Workers:[/b] {active_workers_count}"
        )
        self.workers_widget.update(f"[b]Workers:[/b] {workers_display}")
        self.worker_details_widget.update(f"[b]Worker Details:[/b] {worker_details}")
        self.processing_state_widget.update(f"[b]Processing State:[/b] {processing_state}")
        self.task_counts_widget.update(f"[b]Tasks:[/b] {tasks_display}")
        self.pending_tasks_widget.update(f"[b]Pending Tasks:[/b] {pending_tasks_display}")
        self.distributed_progress_label.update(
            f"[b]Distributed Progress:[/b] {progress_display}"
        )
        self.distributed_progress_bar.update(
            progress=progress_value if progress_value is not None else 0
        )
        self.status_message_widget.update(f"[b]Details:[/b] {details}")

    def update_progress_only(
        self,
        *,
        processing_state: str,
        tasks_display: str,
        pending_tasks_display: str,
        progress_value: int | None,
        progress_display: str,
        details: str | None = None,
    ) -> None:
        """Update distributed sequence processing state, task counts, and progress bar."""
        self._processing_state = processing_state
        self._tasks_display = tasks_display
        self._pending_tasks_display = pending_tasks_display
        self._progress_display = progress_display

        self.processing_state_widget.update(f"[b]Processing State:[/b] {processing_state}")
        self.task_counts_widget.update(f"[b]Tasks:[/b] {tasks_display}")
        self.pending_tasks_widget.update(f"[b]Pending Tasks:[/b] {pending_tasks_display}")
        self.distributed_progress_label.update(
            f"[b]Distributed Progress:[/b] {progress_display}"
        )
        self.distributed_progress_bar.update(
            progress=progress_value if progress_value is not None else 0
        )
        if details is not None:
            self._details_display = details
            self.status_message_widget.update(f"[b]Details:[/b] {details}")

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#distributed-dask-availability": self.dask_availability_widget,
                "#distributed-scheduler-status": self.scheduler_status_widget,
                "#distributed-worker-availability": self.worker_availability_widget,
                "#distributed-active-workers-count": self.active_workers_count_widget,
                "#distributed-workers": self.workers_widget,
                "#distributed-worker-details": self.worker_details_widget,
                "#distributed-processing-state": self.processing_state_widget,
                "#distributed-task-counts": self.task_counts_widget,
                "#distributed-pending-tasks": self.pending_tasks_widget,
                "#distributed-progress-label": self.distributed_progress_label,
                "#distributed-progress-bar": self.distributed_progress_bar,
                "#distributed-status-message": self.status_message_widget,
            }
            if selector in mapping:
                return mapping[selector]
            raise


class ProcessingInfoPanel(Container):
    """Main content panel displaying genome processing and alignment progress."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "Processing Information"
        self._current_progress: int = 0
        self.progress_label = Label(
            f"[b]Alignment progress:[/b] {self._current_progress}%",
            id="label-progress",
            classes="stat-line",
        )
        self.progress_bar = ProgressBar(
            total=100,
            show_eta=False,
            id="alignment-progress",
        )

    def compose(self) -> ComposeResult:
        yield Label("[b]Genome batch:[/b] None", id="status-genome-batch", classes="stat-line")
        yield Label("[b]Sequences scanned:[/b] 0", id="status-sequences-scanned", classes="stat-line")
        yield Label("[b]Targets identified:[/b] 0", id="status-targets-identified", classes="stat-line")
        yield self.progress_label
        yield self.progress_bar

    def update_progress(self, progress: int) -> None:
        """Update the progress bar and percentage label display."""
        self._current_progress = progress
        self.progress_bar.update(progress=progress)
        self.progress_label.update(f"[b]Alignment progress:[/b] {progress}%")


class ResultsPanel(Container):
    """Main content panel displaying mismatch summary, alignment table, and sequence detail."""

    # Column definitions: (label, width) — tuned for terminal readability without truncating 23-nt PAM targets
    _COLUMNS: list[tuple[str, int]] = [
        ("Record ID", 15),
        ("Start Position", 14),
        ("End Position", 12),
        ("Matched Sequence", 25),
        ("Mismatch Count", 14),
    ]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "Alignment Results"
        self._records: list[dict] = []
        self._default_target_sequence: str | None = None
        self.mismatch_summary_label = Label(
            "[b]Mismatch counts:[/b] None recorded",
            id="status-mismatch-counts",
            classes="stat-line",
        )
        self.results_status_label = Label(
            "[b]Alignment results:[/b] No results available",
            id="status-alignment-results",
            classes="stat-line",
        )
        self.demo_label = Label(
            "",
            id="demo-data-label",
            classes="demo-label demo-data-label",
        )
        self.demo_label.display = False
        self.placeholder_label = Label(
            "Detailed alignment matches will appear here once scanning begins.",
            id="results-placeholder",
            classes="results-empty",
        )
        self.detail_header_label = Label(
            "[b]Selected Match:[/b] None selected",
            id="alignment-detail-header",
        )
        self.target_line_label = Label(
            "[b]Target    :[/b] Not provided",
            id="alignment-target-line",
        )
        self.match_line_label = Label(
            "[b]Alignment :[/b] --",
            id="alignment-match-line",
        )
        self.offtarget_line_label = Label(
            "[b]Off-Target:[/b] --",
            id="alignment-offtarget-line",
        )
        self.mismatch_info_label = Label(
            "[b]Mismatches:[/b] None recorded",
            id="alignment-mismatch-info",
        )

    def compose(self) -> ComposeResult:
        yield self.mismatch_summary_label
        yield self.results_status_label
        yield self.demo_label
        yield self.placeholder_label
        yield DataTable(
            id="alignment-results-table",
            show_cursor=True,
            cursor_type="row",
        )
        yield Container(
            self.detail_header_label,
            self.target_line_label,
            self.match_line_label,
            self.offtarget_line_label,
            self.mismatch_info_label,
            id="alignment-detail-box",
        )

    def on_mount(self) -> None:
        """Add columns to the DataTable once the app context is live."""
        table: DataTable = self.query_one("#alignment-results-table", DataTable)
        if len(table.columns) == 0:
            for label, width in self._COLUMNS:
                table.add_column(label, width=width)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Update the sequence alignment detail box as the user navigates rows."""
        if event.data_table.id == "alignment-results-table" and event.cursor_row >= 0:
            self.show_record_detail(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Update the sequence alignment detail box when a row is selected."""
        if event.data_table.id == "alignment-results-table" and event.cursor_row >= 0:
            self.show_record_detail(event.cursor_row)

    def set_alignment_records(
        self,
        records: list[dict],
        target_sequence: str | None = None,
    ) -> None:
        """Update summary labels, placeholder visibility, and selected alignment detail."""
        self._records = [dict(r) for r in records]
        self._default_target_sequence = target_sequence

        if not self._records:
            self.mismatch_summary_label.update("[b]Mismatch counts:[/b] None recorded")
            self.results_status_label.update("[b]Alignment results:[/b] No results available")
            self.placeholder_label.display = True
            self.clear_detail_view()
            return

        total_mismatches = sum(int(r["mismatch_count"]) for r in self._records)
        exact_matches = sum(1 for r in self._records if int(r["mismatch_count"]) == 0)
        mismatched_sites = len(self._records) - exact_matches

        self.mismatch_summary_label.update(
            f"[b]Mismatch counts:[/b] {total_mismatches} total "
            f"(exact: {exact_matches}, with mismatches: {mismatched_sites})"
        )
        self.results_status_label.update(
            f"[b]Alignment results:[/b] {len(self._records)} site(s) loaded"
        )
        self.placeholder_label.display = False
        self.show_record_detail(0)

    def clear_detail_view(self) -> None:
        """Reset the alignment detail view to its empty state."""
        self.detail_header_label.update("[b]Selected Match:[/b] None selected")
        self.target_line_label.update("[b]Target    :[/b] Not provided")
        self.match_line_label.update("[b]Alignment :[/b] --")
        self.offtarget_line_label.update("[b]Off-Target:[/b] --")
        self.mismatch_info_label.update("[b]Mismatches:[/b] None recorded")

    def show_record_detail(self, index: int) -> None:
        """Render target vs off-target sequence comparison for record at ``index``."""
        if not (0 <= index < len(self._records)):
            self.clear_detail_view()
            return

        record = self._records[index]
        matched_seq = str(record["matched_sequence"])
        target_seq = record.get("target_sequence")
        if target_seq is None:
            target_seq = self._default_target_sequence
        if target_seq is not None:
            target_seq = str(target_seq)

        mismatch_indices = _resolve_mismatch_indices(
            matched_seq,
            mismatch_positions=record.get("mismatch_positions"),
            target_sequence=target_seq,
        )
        mismatch_set = set(mismatch_indices)
        mismatch_count = int(record["mismatch_count"])

        self.detail_header_label.update(
            f"[b]Selected Match:[/b] {record['record_id']} "
            f"({record['start']}..{record['end']}) | Mismatches: {mismatch_count}"
        )

        if target_seq is not None:
            target_text = Text("Target    : ", style="bold")
            target_text.append(target_seq, style="cyan")
            self.target_line_label.update(target_text)
        else:
            self.target_line_label.update("[b]Target    :[/b] Not provided")

        match_text = Text("Alignment : ", style="bold")
        match_text.append_text(
            _build_alignment_match_line(matched_seq, mismatch_set, target=target_seq)
        )
        self.match_line_label.update(match_text)

        offtarget_text = Text("Off-Target: ", style="bold")
        offtarget_text.append_text(_format_highlighted_sequence(matched_seq, mismatch_set))
        self.offtarget_line_label.update(offtarget_text)

        if mismatch_indices:
            pos_0 = ", ".join(str(p) for p in mismatch_indices)
            pos_1 = ", ".join(str(p + 1) for p in mismatch_indices)
            self.mismatch_info_label.update(
                f"[b]Mismatches:[/b] 0-based [{pos_0}] | 1-based [{pos_1}]"
            )
        elif mismatch_count == 0:
            self.mismatch_info_label.update("[b]Mismatches:[/b] Exact match (0 mismatches)")
        else:
            self.mismatch_info_label.update(
                f"[b]Mismatches:[/b] {mismatch_count} recorded (positions not provided)"
            )

    def set_demo_label_visible(self, visible: bool = True) -> None:
        """Toggle visibility and text of the demo data label."""
        if visible:
            self.demo_label.update(DEMO_LABEL_TEXT)
            self.demo_label.display = True
        else:
            self.demo_label.update("")
            self.demo_label.display = False

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with alias mapping and fallback."""
        if selector in ("#demo-label", "#demo-data-label", "#demo-banner", "#status-demo"):
            selector = "#demo-data-label"
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#demo-data-label": self.demo_label,
                "#status-mismatch-counts": self.mismatch_summary_label,
                "#status-alignment-results": self.results_status_label,
                "#results-placeholder": self.placeholder_label,
                "#alignment-detail-header": self.detail_header_label,
                "#alignment-target-line": self.target_line_label,
                "#alignment-match-line": self.match_line_label,
                "#alignment-offtarget-line": self.offtarget_line_label,
                "#alignment-mismatch-info": self.mismatch_info_label,
            }
            if selector in mapping:
                return mapping[selector]
            raise


class ScoringResultsPanel(Container):
    """Main content panel displaying biological off-target scoring results."""

    _COLUMNS: list[tuple[str, int]] = [
        ("Target Sequence", 24),
        ("Off-Target Sequence", 24),
        ("Mismatch Count", 14),
        ("PAM Info", 14),
        ("Severity Score", 14),
    ]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "Biological Scoring Results"
        self._records: list[dict] = []
        self.scoring_status_widget = Label(
            "[b]Scoring Status:[/b] No scoring results available",
            id="scoring-status",
            classes="stat-line",
        )
        self.scoring_summary_widget = Label(
            "[b]Scored Sites:[/b] 0 | [b]Mismatches:[/b] -- | [b]Max Severity:[/b] Not available",
            id="scoring-summary",
            classes="stat-line",
        )
        self.scoring_empty_widget = Label(
            "No biological scoring results available yet. Connect or run the scoring module "
            "to inspect target sequence, off-target sequence, mismatch count, PAM info, and severity score.",
            id="scoring-empty-state",
            classes="results-empty",
        )
        self.scoring_table = DataTable(
            id="scoring-results-table",
            show_cursor=True,
            cursor_type="row",
        )
        self.scoring_detail_header_widget = Label(
            "[b]Selected Scored Site:[/b] None selected",
            id="scoring-detail-header",
        )
        self.scoring_detail_target_widget = Label(
            "[b]Target    :[/b] Not available",
            id="scoring-detail-target",
        )
        self.scoring_detail_offtarget_widget = Label(
            "[b]Off-Target:[/b] --",
            id="scoring-detail-offtarget",
        )
        self.scoring_detail_pam_mismatch_widget = Label(
            "[b]Mismatch & PAM:[/b] Mismatches: -- | PAM: --",
            id="scoring-detail-pam-mismatch",
        )
        self.scoring_detail_scores_widget = Label(
            "[b]Calculated Scores:[/b] Not available",
            id="scoring-detail-scores",
        )

    def compose(self) -> ComposeResult:
        yield self.scoring_status_widget
        yield self.scoring_summary_widget
        yield self.scoring_empty_widget
        yield self.scoring_table
        yield Container(
            self.scoring_detail_header_widget,
            self.scoring_detail_target_widget,
            self.scoring_detail_offtarget_widget,
            self.scoring_detail_pam_mismatch_widget,
            self.scoring_detail_scores_widget,
            id="scoring-detail-box",
        )

    def on_mount(self) -> None:
        """Add columns to the scoring DataTable once the app context is live."""
        self.ensure_columns()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Update scoring detail breakdown as the user navigates rows."""
        if event.data_table.id == "scoring-results-table" and event.cursor_row >= 0:
            self.show_scoring_detail(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Update scoring detail breakdown when a scoring row is selected."""
        if event.data_table.id == "scoring-results-table" and event.cursor_row >= 0:
            self.show_scoring_detail(event.cursor_row)

    def ensure_columns(self) -> None:
        """Ensure all five biological scoring columns exist on the table."""
        if len(self.scoring_table.columns) == 0:
            for label, width in self._COLUMNS:
                self.scoring_table.add_column(label, width=width)

    def clear_detail_view(self) -> None:
        """Reset the scoring detail box to its empty state."""
        self.scoring_detail_header_widget.update(
            "[b]Selected Scored Site:[/b] None selected"
        )
        self.scoring_detail_target_widget.update("[b]Target    :[/b] Not available")
        self.scoring_detail_offtarget_widget.update("[b]Off-Target:[/b] --")
        self.scoring_detail_pam_mismatch_widget.update(
            "[b]Mismatch & PAM:[/b] Mismatches: -- | PAM: --"
        )
        self.scoring_detail_scores_widget.update(
            "[b]Calculated Scores:[/b] Not available"
        )

    def show_scoring_detail(self, index: int) -> None:
        """Render organized mismatch, PAM, and calculated scoring details for ``index``."""
        if not (0 <= index < len(self._records)):
            self.clear_detail_view()
            return

        item = self._records[index]
        target_seq = str(item["target_sequence"])
        offtarget_seq = str(item["off_target_sequence"])
        mismatch_count = int(item["mismatch_count"])
        pam_raw = item["pam_info"]
        pam_display = str(pam_raw).strip() if pam_raw is not None and str(pam_raw).strip() else "Unavailable"
        score_raw = item["severity_score"]
        score_display = f"{float(score_raw):.4f}" if score_raw is not None else "Not available"

        mismatch_indices = _resolve_mismatch_indices(
            offtarget_seq,
            mismatch_positions=item.get("mismatch_positions"),
            target_sequence=target_seq,
        )
        mismatch_set = set(mismatch_indices)

        site_label = item.get("record_id") or f"Site #{index + 1}"
        self.scoring_detail_header_widget.update(
            f"[b]Selected Scored Site:[/b] {site_label} | Severity Score: {score_display}"
        )

        target_text = Text("Target    : ", style="bold")
        target_text.append(target_seq, style="cyan")
        self.scoring_detail_target_widget.update(target_text)

        offtarget_text = Text("Off-Target: ", style="bold")
        offtarget_text.append_text(_format_highlighted_sequence(offtarget_seq, mismatch_set))
        self.scoring_detail_offtarget_widget.update(offtarget_text)

        pos_suffix = (
            f" (pos: [{', '.join(str(p) for p in mismatch_indices)}])"
            if mismatch_indices
            else ""
        )
        self.scoring_detail_pam_mismatch_widget.update(
            f"[b]Mismatch & PAM:[/b] Mismatches: {mismatch_count}{pos_suffix} | PAM: {pam_display}"
        )

        score_parts = [f"Severity: {score_display}"]
        for key, label in (
            ("cfd_score", "CFD"),
            ("mit_score", "MIT"),
            ("off_target_score", "Off-Target Score"),
        ):
            val = item.get(key)
            if val is not None and not isinstance(val, bool) and isinstance(val, (int, float)):
                score_parts.append(f"{label}: {float(val):.4f}")
        for key, label in (
            ("severity_classification", "Classification"),
            ("risk_level", "Risk"),
        ):
            val = item.get(key)
            if val is not None and str(val).strip():
                score_parts.append(f"{label}: {str(val).strip()}")

        self.scoring_detail_scores_widget.update(
            f"[b]Calculated Scores:[/b] {' | '.join(score_parts)}"
        )

    def update_scoring(self, results: list[dict]) -> None:
        """Populate scoring summary, DataTable, and detail box, or restore empty state."""
        self.ensure_columns()
        self.scoring_table.clear()
        self._records = [dict(item) for item in results]

        if not self._records:
            self.scoring_status_widget.update(
                "[b]Scoring Status:[/b] No scoring results available"
            )
            self.scoring_summary_widget.update(
                "[b]Scored Sites:[/b] 0 | [b]Mismatches:[/b] -- | [b]Max Severity:[/b] Not available"
            )
            self.scoring_empty_widget.display = True
            self.clear_detail_view()
            return

        mismatches = [int(item["mismatch_count"]) for item in self._records]
        total_mm = sum(mismatches)
        min_mm = min(mismatches)
        max_mm = max(mismatches)
        numeric_scores = [
            float(item["severity_score"])
            for item in self._records
            if item["severity_score"] is not None
        ]
        max_severity_str = (
            f"{max(numeric_scores):.4f}" if numeric_scores else "Not available"
        )
        self.scoring_status_widget.update(
            f"[b]Scoring Status:[/b] {len(self._records)} site(s) scored"
        )
        self.scoring_summary_widget.update(
            f"[b]Scored Sites:[/b] {len(self._records)} | "
            f"[b]Mismatches:[/b] {total_mm} total ({min_mm}-{max_mm}) | "
            f"[b]Max Severity:[/b] {max_severity_str}"
        )
        self.scoring_empty_widget.display = False

        for item in self._records:
            target_seq = str(item["target_sequence"])
            offtarget_seq = str(item["off_target_sequence"])
            pam_raw = item["pam_info"]
            pam_display = (
                str(pam_raw).strip()
                if pam_raw is not None and str(pam_raw).strip()
                else "Unavailable"
            )
            score_raw = item["severity_score"]
            score_display = (
                f"{float(score_raw):.4f}" if score_raw is not None else "Not available"
            )
            mismatch_indices = set(
                _resolve_mismatch_indices(
                    offtarget_seq,
                    mismatch_positions=item.get("mismatch_positions"),
                    target_sequence=target_seq,
                )
            )
            formatted_offtarget = _format_highlighted_sequence(offtarget_seq, mismatch_indices)
            self.scoring_table.add_row(
                target_seq,
                formatted_offtarget,
                str(item["mismatch_count"]),
                pam_display,
                score_display,
            )

        self.show_scoring_detail(0)

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#scoring-status": self.scoring_status_widget,
                "#scoring-summary": self.scoring_summary_widget,
                "#scoring-empty-state": self.scoring_empty_widget,
                "#scoring-results-table": self.scoring_table,
                "#scoring-detail-header": self.scoring_detail_header_widget,
                "#scoring-detail-target": self.scoring_detail_target_widget,
                "#scoring-detail-offtarget": self.scoring_detail_offtarget_widget,
                "#scoring-detail-pam-mismatch": self.scoring_detail_pam_mismatch_widget,
                "#scoring-detail-scores": self.scoring_detail_scores_widget,
            }
            if selector in mapping:
                return mapping[selector]
            raise


class BenchmarkResultsPanel(Container):
    """Main content panel displaying CPU vs GPU benchmark timing results."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "Benchmark Results"
        self._cpu_time_widget = Label(
            "[b]CPU Average Time:[/b] Not run",
            id="cpu-benchmark-time",
            classes="stat-line",
        )
        self._gpu_time_widget = Label(
            "[b]GPU Average Time:[/b] Not run",
            id="gpu-benchmark-time",
            classes="stat-line",
        )
        self._speedup_widget = Label(
            "[b]GPU Speedup:[/b] Not available",
            id="gpu-benchmark-speedup",
            classes="stat-line",
        )
        self._status_widget = Label(
            "[b]Benchmark Status:[/b] Not run",
            id="benchmark-status",
            classes="stat-line",
        )

    def compose(self) -> ComposeResult:
        yield self._cpu_time_widget
        yield self._gpu_time_widget
        yield self._speedup_widget
        yield self._status_widget

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#cpu-benchmark-time": self._cpu_time_widget,
                "#gpu-benchmark-time": self._gpu_time_widget,
                "#gpu-benchmark-speedup": self._speedup_widget,
                "#benchmark-status": self._status_widget,
            }
            if selector in mapping:
                return mapping[selector]
            raise


class GeneWeaverApp(App):
    """Main Textual application for GeneWeaver."""

    TITLE = "GeneWeaver"
    SUB_TITLE = "GPU-Accelerated CRISPR Alignment Engine"

    BINDINGS = [
        Binding("q", "quit", "Quit", show=True),
        Binding("d", "toggle_dark", "Toggle Dark Mode", show=True),
        Binding("h", "help", "Help", show=True),
    ]

    SUPPORTED_SCAN_STATUSES = {
        "Not started",
        "Ready",
        "Scanning",
        "Completed",
        "Failed",
    }

    SUPPORTED_GPU_STATUSES = {
        "Not checked",
        "Checking",
        "Available",
        "Unavailable",
        "Error",
    }

    SUPPORTED_DISTRIBUTED_STATES = {
        "Idle",
        "Not started",
        "Running",
        "Completed",
        "Failed",
        "Unavailable",
    }

    CSS = """
    Screen {
        background: $surface;
        color: $text;
    }

    #main-container {
        width: 100%;
        height: 1fr;
        layout: horizontal;
        padding: 0 1;
    }

    #sidebar {
        width: 36;
        min-width: 30;
        max-width: 42;
        height: 100%;
        margin-right: 1;
        layout: vertical;
        overflow-y: auto;
    }

    #main-content {
        width: 1fr;
        height: 100%;
        layout: vertical;
        overflow-y: auto;
    }

    ProjectStatusPanel {
        width: 100%;
        height: auto;
        min-height: 10;
        border: round $primary;
        background: $panel;
        padding: 1 1;
        margin-bottom: 1;
    }

    GpuStatusPanel {
        width: 100%;
        height: auto;
        min-height: 5;
        border: round $success;
        background: $panel;
        padding: 1 1;
        margin-bottom: 1;
    }

    GpuMemoryPanel {
        width: 100%;
        height: auto;
        min-height: 8;
        border: round $accent;
        background: $panel;
        padding: 1 1;
        margin-bottom: 1;
    }

    DistributedStatusPanel {
        width: 100%;
        height: auto;
        min-height: 9;
        border: round $primary;
        background: $panel;
        padding: 1 1;
    }

    ProcessingInfoPanel {
        width: 100%;
        height: auto;
        border: round $accent;
        background: $panel;
        padding: 1 1;
        margin-bottom: 1;
    }

    ResultsPanel {
        width: 100%;
        height: auto;
        min-height: 16;
        border: round $secondary;
        background: $panel;
        padding: 1 1;
        margin-bottom: 1;
    }

    ScoringResultsPanel {
        width: 100%;
        height: auto;
        min-height: 10;
        border: round $success;
        background: $panel;
        padding: 1 1;
        margin-bottom: 1;
    }

    BenchmarkResultsPanel {
        width: 100%;
        height: auto;
        min-height: 8;
        border: round $warning;
        background: $panel;
        padding: 1 1;
    }

    .stat-line {
        margin-bottom: 1;
    }

    #alignment-progress,
    #alignment-progress-bar,
    #distributed-progress-bar {
        width: 100%;
        margin-top: 0;
        margin-bottom: 1;
    }

    .results-empty {
        color: $text-muted;
        margin-top: 1;
    }

    #demo-data-label,
    #demo-label,
    .demo-data-label {
        color: $warning;
        text-style: bold;
        margin-top: 1;
        margin-bottom: 0;
    }

    #alignment-results-table {
        width: 100%;
        height: auto;
        min-height: 5;
        max-height: 10;
        margin-top: 1;
    }

    #alignment-detail-box,
    #scoring-detail-box {
        width: 100%;
        height: auto;
        border: tall $primary-background-lighten-2;
        background: $surface;
        padding: 0 1;
        margin-top: 1;
    }

    #scoring-results-table {
        width: 100%;
        height: auto;
        min-height: 4;
        max-height: 9;
        margin-top: 1;
    }
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.scan_status: str = "Not started"
        self.scan_progress: int = 0
        self.is_demo_mode: bool = False
        self.gpu_memory_status: str = "Not checked"
        self.gpu_memory_total: int | None = None
        self.gpu_memory_used: int | None = None
        self.gpu_memory_free: int | None = None
        self.distributed_state: str = "Not started"
        self.dask_available: bool = False
        self.scheduler_available: bool = False
        self.active_worker_count: int | None = None
        self.worker_availability: str = "Not checked"
        self.distributed_progress: int | None = None
        self._distributed_manually_updated: bool = False
        self.scoring_results: list[dict] = []
        self.project_status_panel = ProjectStatusPanel(id="project-status-panel")
        self.gpu_status_panel = GpuStatusPanel(id="gpu-status-panel")
        self.gpu_memory_panel = GpuMemoryPanel(id="gpu-memory-panel")
        self.distributed_status_panel = DistributedStatusPanel(id="distributed-status-panel")
        self.processing_info_panel = ProcessingInfoPanel(id="processing-info-panel")
        self.results_panel = ResultsPanel(id="results-panel")
        self.scoring_results_panel = ScoringResultsPanel(id="scoring-results-panel")
        self.benchmark_results_panel = BenchmarkResultsPanel(id="benchmark-results-panel")

    def on_mount(self) -> None:
        """Initialize non-blocking environment checks once the app mounts."""
        if not self._distributed_manually_updated:
            self.refresh_distributed_status()

    @property
    def demo_label(self) -> Label:
        """Return the demo data warning label widget."""
        return self.results_panel.demo_label

    @property
    def demo_mode(self) -> bool:
        """Return True if demo results have been loaded."""
        return self.is_demo_mode

    def action_help(self) -> None:
        """Display a brief help notification."""
        self.notify(
            "GeneWeaver v0.1 | Keys: Q = Quit, D = Toggle Theme, H = Help",
            title="Help & Controls",
        )

    def compose(self) -> ComposeResult:
        """Compose the user interface elements."""
        yield Header(show_clock=True)
        yield Container(
            Container(
                self.project_status_panel,
                self.gpu_status_panel,
                self.gpu_memory_panel,
                self.distributed_status_panel,
                id="sidebar",
            ),
            Container(
                self.processing_info_panel,
                self.results_panel,
                self.scoring_results_panel,
                self.benchmark_results_panel,
                id="main-content",
            ),
            id="main-container",
        )
        yield Footer()

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with legacy alias mapping and fallback."""
        if selector == "#status-scan":
            selector = "#scan-status"
        elif selector == "#alignment-progress-bar":
            selector = "#alignment-progress"
        elif selector in ("#demo-label", "#demo-data-label", "#demo-banner", "#status-demo"):
            selector = "#demo-data-label"
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            if selector == "#scan-status" and hasattr(self, "project_status_panel"):
                return self.project_status_panel.scan_status_widget
            if selector == "#alignment-progress" and hasattr(self, "processing_info_panel"):
                return self.processing_info_panel.progress_bar
            if selector == "#label-progress" and hasattr(self, "processing_info_panel"):
                return self.processing_info_panel.progress_label
            if selector == "#project-status-panel" and hasattr(self, "project_status_panel"):
                return self.project_status_panel
            if selector == "#processing-info-panel" and hasattr(self, "processing_info_panel"):
                return self.processing_info_panel
            if selector == "#results-panel" and hasattr(self, "results_panel"):
                return self.results_panel
            if selector == "#demo-data-label" and hasattr(self, "results_panel"):
                return self.results_panel.demo_label
            if selector == "#gpu-status-panel" and hasattr(self, "gpu_status_panel"):
                return self.gpu_status_panel
            if selector == "#gpu-status" and hasattr(self, "gpu_status_panel"):
                return self.gpu_status_panel.gpu_status_widget
            if selector == "#gpu-device" and hasattr(self, "gpu_status_panel"):
                return self.gpu_status_panel.gpu_device_widget
            if selector == "#gpu-memory-panel" and hasattr(self, "gpu_memory_panel"):
                return self.gpu_memory_panel
            if selector == "#gpu-memory-status" and hasattr(self, "gpu_memory_panel"):
                return self.gpu_memory_panel.memory_status_widget
            if selector == "#gpu-memory-total" and hasattr(self, "gpu_memory_panel"):
                return self.gpu_memory_panel.total_memory_widget
            if selector == "#gpu-memory-used" and hasattr(self, "gpu_memory_panel"):
                return self.gpu_memory_panel.used_memory_widget
            if selector == "#gpu-memory-free" and hasattr(self, "gpu_memory_panel"):
                return self.gpu_memory_panel.free_memory_widget
            if selector == "#distributed-status-panel" and hasattr(self, "distributed_status_panel"):
                return self.distributed_status_panel
            if selector in (
                "#distributed-dask-availability",
                "#distributed-scheduler-status",
                "#distributed-worker-availability",
                "#distributed-active-workers-count",
                "#distributed-workers",
                "#distributed-worker-details",
                "#distributed-processing-state",
                "#distributed-task-counts",
                "#distributed-pending-tasks",
                "#distributed-progress-label",
                "#distributed-progress-bar",
                "#distributed-status-message",
            ) and hasattr(self, "distributed_status_panel"):
                return self.distributed_status_panel.query_one(selector, *args, **kwargs)
            if selector in (
                "#status-mismatch-counts",
                "#status-alignment-results",
                "#results-placeholder",
                "#alignment-detail-header",
                "#alignment-target-line",
                "#alignment-match-line",
                "#alignment-offtarget-line",
                "#alignment-mismatch-info",
            ) and hasattr(self, "results_panel"):
                return self.results_panel.query_one(selector, *args, **kwargs)
            if selector == "#scoring-results-panel" and hasattr(self, "scoring_results_panel"):
                return self.scoring_results_panel
            if selector in (
                "#scoring-status",
                "#scoring-summary",
                "#scoring-empty-state",
                "#scoring-results-table",
                "#scoring-detail-header",
                "#scoring-detail-target",
                "#scoring-detail-offtarget",
                "#scoring-detail-pam-mismatch",
                "#scoring-detail-scores",
            ) and hasattr(self, "scoring_results_panel"):
                return self.scoring_results_panel.query_one(selector, *args, **kwargs)
            if selector == "#benchmark-results-panel" and hasattr(self, "benchmark_results_panel"):
                return self.benchmark_results_panel
            if selector == "#cpu-benchmark-time" and hasattr(self, "benchmark_results_panel"):
                return self.benchmark_results_panel._cpu_time_widget
            if selector == "#gpu-benchmark-time" and hasattr(self, "benchmark_results_panel"):
                return self.benchmark_results_panel._gpu_time_widget
            if selector == "#gpu-benchmark-speedup" and hasattr(self, "benchmark_results_panel"):
                return self.benchmark_results_panel._speedup_widget
            if selector == "#benchmark-status" and hasattr(self, "benchmark_results_panel"):
                return self.benchmark_results_panel._status_widget
            raise

    def query(self, selector=None, *args, **kwargs):
        """Query for child widgets with legacy alias mapping."""
        if selector == "#status-scan":
            selector = "#scan-status"
        elif selector == "#alignment-progress-bar":
            selector = "#alignment-progress"
        elif selector in ("#demo-label", "#demo-data-label", "#demo-banner", "#status-demo"):
            selector = "#demo-data-label"
        return super().query(selector, *args, **kwargs)

    def update_gpu_status(self, status: str, device_name: str | None = None) -> None:
        """Update the GPU status and device name displayed in the GPU Status panel.

        Accepts only supported statuses:
        - Not checked
        - Checking
        - Available   (requires a non-empty device_name)
        - Unavailable
        - Error

        Args:
            status:      One of the supported GPU status strings.
            device_name: The detected GPU device name. Required when status is
                         'Available'. Ignored (and cleared) when status is
                         'Unavailable' or 'Error'. Optional otherwise.

        Raises:
            ValueError: If status is unsupported.
            ValueError: If status is 'Available' but device_name is None or empty.
        """
        if not isinstance(status, str) or status not in self.SUPPORTED_GPU_STATUSES:
            raise ValueError(
                f"Unsupported GPU status: {status!r}. "
                f"Supported statuses: {', '.join(sorted(self.SUPPORTED_GPU_STATUSES))}"
            )

        if status == "Available":
            if not device_name:
                raise ValueError(
                    "device_name must be provided and non-empty when status is 'Available'."
                )

        # Determine the device string to display
        if status in ("Unavailable", "Error"):
            display_device = "Not detected"
        elif device_name is not None:
            display_device = device_name
        else:
            display_device = None  # keep existing device label unchanged

        self.gpu_status_panel.update_status(status, display_device)

        try:
            status_widget = super().query_one("#gpu-status", Label)
            status_widget.update(f"[b]GPU Status:[/b] {status}")
        except Exception:
            pass

        if display_device is not None:
            try:
                device_widget = super().query_one("#gpu-device", Label)
                device_widget.update(f"[b]GPU Device:[/b] {display_device}")
            except Exception:
                pass

    def update_gpu_memory(
        self,
        free_bytes: int | None,
        total_bytes: int | None,
    ) -> None:
        """Update GPU memory utilization and capacity information.

        Args:
            free_bytes:  Free GPU memory in bytes, or None if unavailable.
            total_bytes: Total GPU memory in bytes, or None if unavailable.

        Raises:
            ValueError: If only one of free_bytes or total_bytes is None.
            ValueError: If byte values are negative.
            ValueError: If total_bytes is zero.
            ValueError: If free_bytes is greater than total_bytes.
            ValueError: If byte values are invalid types (e.g. bool, str, float).
        """
        if free_bytes is None and total_bytes is None:
            status = "Unavailable"
            total_str = "Not available"
            used_str = "Not available"
            free_str = "Not available"
            self.gpu_memory_status = status
            self.gpu_memory_total = None
            self.gpu_memory_used = None
            self.gpu_memory_free = None
        elif free_bytes is None or total_bytes is None:
            raise ValueError(
                "Both free_bytes and total_bytes must be provided, or both must be None."
            )
        else:
            if isinstance(free_bytes, bool) or isinstance(total_bytes, bool):
                raise ValueError("Memory byte values cannot be boolean.")
            if not isinstance(free_bytes, int) or not isinstance(total_bytes, int):
                raise ValueError(
                    f"Memory byte values must be integers, got {type(free_bytes).__name__} and {type(total_bytes).__name__}."
                )
            if free_bytes < 0 or total_bytes < 0:
                raise ValueError("Memory values cannot be negative.")
            if total_bytes == 0:
                raise ValueError("Total GPU memory cannot be zero.")
            if free_bytes > total_bytes:
                raise ValueError(
                    f"Free GPU memory ({free_bytes} bytes) cannot be greater than total GPU memory ({total_bytes} bytes)."
                )

            used_bytes = total_bytes - free_bytes
            status = "Available"
            total_str = format_bytes(total_bytes)
            used_str = format_bytes(used_bytes)
            free_str = format_bytes(free_bytes)

            self.gpu_memory_status = status
            self.gpu_memory_total = total_bytes
            self.gpu_memory_used = used_bytes
            self.gpu_memory_free = free_bytes

        self.gpu_memory_panel.update_memory(
            status=status,
            total=total_str,
            used=used_str,
            free=free_str,
        )

        try:
            self.query_one("#gpu-memory-status", Label).update(
                f"[b]GPU Memory Status:[/b] {status}"
            )
        except Exception:
            pass
        try:
            self.query_one("#gpu-memory-total", Label).update(
                f"[b]Total GPU Memory:[/b] {total_str}"
            )
        except Exception:
            pass
        try:
            self.query_one("#gpu-memory-used", Label).update(
                f"[b]Used GPU Memory:[/b] {used_str}"
            )
        except Exception:
            pass
        try:
            self.query_one("#gpu-memory-free", Label).update(
                f"[b]Free GPU Memory:[/b] {free_str}"
            )
        except Exception:
            pass

    def update_scan_status(self, status: str) -> None:
        """Update the scan status component.

        Accepts only supported statuses:
        - Not started
        - Ready
        - Scanning
        - Completed
        - Failed

        Raises:
            ValueError: If status is unsupported or not a string.
        """
        if not isinstance(status, str) or status not in self.SUPPORTED_SCAN_STATUSES:
            raise ValueError(
                f"Unsupported scan status: {status!r}. "
                f"Supported statuses: {', '.join(sorted(self.SUPPORTED_SCAN_STATUSES))}"
            )

        self.scan_status = status
        self.project_status_panel.update_status(status)

        try:
            widget = super().query_one("#scan-status", Label)
            widget.update(f"[b]Scan status:[/b] {status}")
        except Exception:
            pass

    def update_alignment_results(
        self,
        results: list[dict],
        target_sequence: str | None = None,
    ) -> None:
        """Populate the alignment results table and sequence comparison detail view.

        Each dict must contain these keys:
            - record_id         : identifier for the genomic record
            - start             : genomic start position (int)
            - end               : genomic end position (int)
            - matched_sequence  : the matched DNA sequence string
            - mismatch_count    : number of mismatches (int)
            - mismatch_positions: optional list of 0-based mismatch indices
            - target_sequence   : optional target reference sequence string

        Args:
            results: list of result dicts. An empty list clears the table.
            target_sequence: optional shared target sequence for comparison display.

        Raises:
            ValueError: if any dict is missing a required field.
        """
        # Locate the DataTable widget — may live inside ResultsPanel
        try:
            table: DataTable = super().query_one("#alignment-results-table", DataTable)
        except Exception:
            table = self.results_panel.query_one("#alignment-results-table", DataTable)

        # Ensure table columns exist if called before app mount
        if len(table.columns) == 0 and hasattr(self, "results_panel"):
            for label, width in self.results_panel._COLUMNS:
                table.add_column(label, width=width)

        # Validate all rows up-front before touching the table
        for idx, row in enumerate(results):
            missing = _REQUIRED_RESULT_FIELDS - row.keys()
            if missing:
                raise ValueError(
                    f"Result at index {idx} is missing required fields: "
                    f"{', '.join(sorted(missing))}"
                )

        # Clear previous rows, then insert new ones with mismatch highlighting
        table.clear()
        for row in results:
            matched_seq = str(row["matched_sequence"])
            row_target = row.get("target_sequence", target_sequence)
            mismatch_indices = set(
                _resolve_mismatch_indices(
                    matched_seq,
                    mismatch_positions=row.get("mismatch_positions"),
                    target_sequence=str(row_target) if row_target is not None else None,
                )
            )
            seq_cell = _format_highlighted_sequence(matched_seq, mismatch_indices)
            table.add_row(
                str(row["record_id"]),
                str(row["start"]),
                str(row["end"]),
                seq_cell,
                str(row["mismatch_count"]),
            )

        self.results_panel.set_alignment_records(results, target_sequence=target_sequence)

    def refresh_distributed_status(self, client=None) -> dict:
        """Detect Dask availability in the current environment and update the panel."""
        info = detect_dask_availability(client=client)
        self.update_distributed_status(info)
        return info

    def _format_distributed_task_and_progress(
        self,
        *,
        running_tasks: int | None,
        pending_tasks: int | None,
        completed_tasks: int | None,
        failed_tasks: int | None,
        total_tasks: int | None,
        progress: int | float | None,
    ) -> tuple[str, str, int | None, str]:
        """Validate task/progress inputs and format display strings safely."""
        for key, val in (
            ("running_tasks", running_tasks),
            ("pending_tasks", pending_tasks),
            ("completed_tasks", completed_tasks),
            ("failed_tasks", failed_tasks),
        ):
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ValueError(f"'{key}' must be a non-negative integer or None.")

        resolved_progress = _resolve_distributed_progress(
            progress=progress,
            completed_tasks=completed_tasks,
            pending_tasks=pending_tasks,
            running_tasks=running_tasks,
            failed_tasks=failed_tasks,
            total_tasks=total_tasks,
        )

        if running_tasks is None and completed_tasks is None and failed_tasks is None:
            tasks_text = "Not available"
        else:
            r_str = str(running_tasks) if running_tasks is not None else "-"
            c_str = str(completed_tasks) if completed_tasks is not None else "-"
            f_str = str(failed_tasks) if failed_tasks is not None else "-"
            tasks_text = f"Running: {r_str} | Completed: {c_str} | Failed: {f_str}"

        pending_text = str(pending_tasks) if pending_tasks is not None else "Not available"

        if resolved_progress is None:
            progress_text = "Not available"
        else:
            inferred_total = total_tasks
            if inferred_total is None and completed_tasks is not None and pending_tasks is not None:
                inferred_total = (
                    completed_tasks
                    + pending_tasks
                    + (running_tasks or 0)
                    + (failed_tasks or 0)
                )
            if inferred_total is not None and inferred_total > 0 and completed_tasks is not None:
                progress_text = f"{resolved_progress}% ({completed_tasks}/{inferred_total} tasks)"
            else:
                progress_text = f"{resolved_progress}%"

        return tasks_text, pending_text, resolved_progress, progress_text

    def update_distributed_status(self, status: dict) -> None:
        """Update the distributed processing status panel from a scheduler status dict.

        Required keys:
            - dask_available      : bool — whether Dask/distributed is installed
            - scheduler_available : bool — whether a scheduler is connected/available
            - state               : str  — one of SUPPORTED_DISTRIBUTED_STATES

        Optional keys:
            - workers             : list[str] | list[dict] | dict | int | None
                                    (must be None/empty/0 if unavailable)
            - running_tasks       : int | None
            - pending_tasks       : int | None
            - completed_tasks     : int | None
            - failed_tasks        : int | None
            - total_tasks         : int | None
            - progress            : int | float | None (0..100)
            - scheduler_address   : str | None
            - message             : str | None
        """
        if not isinstance(status, dict):
            raise ValueError(
                f"update_distributed_status expects a dict, got {type(status).__name__!r}"
            )
        missing = _REQUIRED_DISTRIBUTED_FIELDS - status.keys()
        if missing:
            raise ValueError(
                f"Distributed status dict is missing required fields: "
                f"{', '.join(sorted(missing))}"
            )

        dask_available = status["dask_available"]
        scheduler_available = status["scheduler_available"]
        state = status["state"]
        if not isinstance(dask_available, bool):
            raise ValueError("'dask_available' must be a boolean.")
        if not isinstance(scheduler_available, bool):
            raise ValueError("'scheduler_available' must be a boolean.")
        if not dask_available and scheduler_available:
            raise ValueError("'scheduler_available' cannot be True when 'dask_available' is False.")
        if not isinstance(state, str) or state not in self.SUPPORTED_DISTRIBUTED_STATES:
            raise ValueError(
                f"Unsupported distributed state: {state!r}. "
                f"Supported states: {', '.join(sorted(self.SUPPORTED_DISTRIBUTED_STATES))}"
            )

        workers = status.get("workers")
        if isinstance(workers, bool):
            raise ValueError("'workers' cannot be a boolean.")
        if workers is not None:
            if isinstance(workers, int):
                if workers < 0:
                    raise ValueError("'workers' count cannot be negative.")
                if (not dask_available or not scheduler_available) and workers > 0:
                    raise ValueError(
                        "Cannot report active workers when Dask or scheduler is unavailable."
                    )
            elif isinstance(workers, (list, tuple, dict)):
                if (not dask_available or not scheduler_available) and len(workers) > 0:
                    raise ValueError(
                        "Cannot report worker entries when Dask or scheduler is unavailable."
                    )
            else:
                raise ValueError(
                    f"'workers' must be a list/tuple/dict, int, or None, got {type(workers).__name__!r}"
                )

        tasks_text, pending_text, resolved_progress, progress_text = (
            self._format_distributed_task_and_progress(
                running_tasks=status.get("running_tasks"),
                pending_tasks=status.get("pending_tasks"),
                completed_tasks=status.get("completed_tasks"),
                failed_tasks=status.get("failed_tasks"),
                total_tasks=status.get("total_tasks"),
                progress=status.get("progress"),
            )
        )

        scheduler_address = status.get("scheduler_address")
        message = status.get("message")

        dask_text = "Available" if dask_available else "Unavailable"
        if not dask_available or not scheduler_available:
            scheduler_text = "Unavailable"
            worker_availability = "Unavailable"
            active_workers_count: int | None = None
            active_workers_str = "Not available"
            workers_text = "Not available"
            worker_details_text = "Not available"
        else:
            scheduler_text = (
                f"Available ({scheduler_address})" if scheduler_address else "Available"
            )
            active_workers_count, workers_text, worker_details_text = _summarize_dask_workers(
                workers
            )
            if active_workers_count is None:
                worker_availability = "Not reported"
                active_workers_str = "Not reported"
            elif active_workers_count > 0:
                worker_availability = "Available"
                active_workers_str = str(active_workers_count)
            else:
                worker_availability = "Unavailable"
                active_workers_str = "0"

        if message is not None and str(message).strip():
            details_text = str(message).strip()
        elif not dask_available:
            details_text = "Dask unavailable"
        elif not scheduler_available:
            details_text = "Scheduler not connected"
        else:
            details_text = "Scheduler connected"

        self._distributed_manually_updated = True
        self.dask_available = dask_available
        self.scheduler_available = scheduler_available
        self.distributed_state = state
        self.active_worker_count = active_workers_count
        self.worker_availability = worker_availability
        self.distributed_progress = resolved_progress

        self.distributed_status_panel.update_status(
            dask_status=dask_text,
            scheduler_status=scheduler_text,
            worker_availability=worker_availability,
            active_workers_count=active_workers_str,
            workers_display=workers_text,
            worker_details=worker_details_text,
            processing_state=state,
            tasks_display=tasks_text,
            pending_tasks_display=pending_text,
            progress_value=resolved_progress,
            progress_display=progress_text,
            details=details_text,
        )

    def update_distributed_progress(
        self,
        completed_tasks: int | None = None,
        pending_tasks: int | None = None,
        running_tasks: int | None = None,
        failed_tasks: int | None = None,
        total_tasks: int | None = None,
        progress: int | float | None = None,
        state: str | None = None,
        message: str | None = None,
    ) -> None:
        """Incrementally update distributed sequence processing progress and task counts.

        Preserves existing Dask/scheduler/worker state while advancing progress.
        Handles missing progress values safely by displaying 'Not available'.
        """
        target_state = self.distributed_state if state is None else state
        if not isinstance(target_state, str) or target_state not in self.SUPPORTED_DISTRIBUTED_STATES:
            raise ValueError(
                f"Unsupported distributed state: {target_state!r}. "
                f"Supported states: {', '.join(sorted(self.SUPPORTED_DISTRIBUTED_STATES))}"
            )

        tasks_text, pending_text, resolved_progress, progress_text = (
            self._format_distributed_task_and_progress(
                running_tasks=running_tasks,
                pending_tasks=pending_tasks,
                completed_tasks=completed_tasks,
                failed_tasks=failed_tasks,
                total_tasks=total_tasks,
                progress=progress,
            )
        )

        self._distributed_manually_updated = True
        self.distributed_state = target_state
        self.distributed_progress = resolved_progress

        details_text = str(message).strip() if message is not None and str(message).strip() else None
        self.distributed_status_panel.update_progress_only(
            processing_state=target_state,
            tasks_display=tasks_text,
            pending_tasks_display=pending_text,
            progress_value=resolved_progress,
            progress_display=progress_text,
            details=details_text,
        )

    def update_scoring_results(self, results: list[dict]) -> None:
        """Populate the Biological Scoring Results section from scoring module output.

        Each dict must contain:
            - target_sequence     : str — target CRISPR sequence
            - off_target_sequence : str — candidate off-target sequence
            - mismatch_count      : int — number of mismatches (>= 0)
            - pam_info            : str | None — PAM sequence or classification (e.g. 'NGG')
            - severity_score      : int | float | None — calculated severity score (>= 0)

        Optional scoring fields (displayed verbatim only when supplied):
            - cfd_score, mit_score, off_target_score, severity_classification,
              risk_level, mismatch_positions, record_id

        Passing an empty list clears the scoring table and restores the empty state.
        """
        if not isinstance(results, (list, tuple)):
            raise ValueError(
                f"update_scoring_results expects a list of dicts, got {type(results).__name__!r}"
            )

        validated: list[dict] = []
        for idx, item in enumerate(results):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Scoring result at index {idx} must be a dict, got {type(item).__name__!r}"
                )
            missing = _REQUIRED_SCORING_FIELDS - item.keys()
            if missing:
                raise ValueError(
                    f"Scoring result at index {idx} is missing required fields: "
                    f"{', '.join(sorted(missing))}"
                )

            target_seq = item["target_sequence"]
            offtarget_seq = item["off_target_sequence"]
            mismatch_count = item["mismatch_count"]
            pam_info = item["pam_info"]
            severity_score = item["severity_score"]

            if not isinstance(target_seq, str) or not target_seq.strip():
                raise ValueError(f"Scoring result at index {idx} has invalid 'target_sequence'.")
            if not isinstance(offtarget_seq, str) or not offtarget_seq.strip():
                raise ValueError(f"Scoring result at index {idx} has invalid 'off_target_sequence'.")
            if isinstance(mismatch_count, bool) or not isinstance(mismatch_count, int) or mismatch_count < 0:
                raise ValueError(
                    f"Scoring result at index {idx} 'mismatch_count' must be a non-negative integer."
                )
            if pam_info is not None and (not isinstance(pam_info, str) or not pam_info.strip()):
                raise ValueError(f"Scoring result at index {idx} has invalid 'pam_info'.")
            if severity_score is not None and (
                isinstance(severity_score, bool)
                or not isinstance(severity_score, (int, float))
                or not math.isfinite(float(severity_score))
                or float(severity_score) < 0
            ):
                raise ValueError(
                    f"Scoring result at index {idx} 'severity_score' must be a non-negative finite number."
                )
            validated.append(dict(item))

        self.scoring_results = validated
        self.scoring_results_panel.update_scoring(validated)

    def clear_scoring_results(self) -> None:
        """Clear scoring results and restore the empty state."""
        self.update_scoring_results([])

    def update_scan_progress(self, progress: int) -> None:
        """Update the scan progress component.

        Accepts integer progress from 0 to 100.

        Raises:
            ValueError: If progress is not an integer or outside [0, 100].
        """
        if isinstance(progress, bool) or not isinstance(progress, int):
            raise ValueError(
                f"Progress must be an integer, got {type(progress).__name__}: {progress!r}"
            )
        if not (0 <= progress <= 100):
            raise ValueError(
                f"Progress must be between 0 and 100, got: {progress}"
            )

        self.scan_progress = progress
        self.processing_info_panel.update_progress(progress)

        try:
            pb = super().query_one("#alignment-progress", ProgressBar)
            pb.update(progress=progress)
        except Exception:
            pass

        try:
            lbl = super().query_one("#label-progress", Label)
            lbl.update(f"[b]Alignment progress:[/b] {progress}%")
        except Exception:
            pass

    def update_benchmark_results(self, results: dict) -> None:
        """Update the benchmark results panel from a benchmark data dictionary.

        Args:
            results: dict containing benchmark data with the following keys:
                - cpu_average_seconds  : CPU average alignment time (float)
                - gpu_average_seconds  : GPU average alignment time (float or None)
                - speedup              : measured GPU speedup factor (float or None)
                - cpu_match_count      : number of CPU alignment matches (int)
                - gpu_match_count      : number of GPU alignment matches (int or None)
                - results_match        : whether CPU/GPU results agree (bool or None)
                - gpu_available        : whether GPU execution was performed (bool)
                - message              : benchmark summary message (str)

        Raises:
            ValueError: if results is not a dict or is missing required keys.
        """
        if not isinstance(results, dict):
            raise ValueError(
                f"update_benchmark_results expects a dict, got {type(results).__name__!r}"
            )
        missing = _REQUIRED_BENCHMARK_FIELDS - results.keys()
        if missing:
            raise ValueError(
                f"Benchmark results dict is missing required fields: "
                f"{', '.join(sorted(missing))}"
            )

        # --- CPU average time ---
        cpu_secs = results["cpu_average_seconds"]
        if cpu_secs is not None:
            cpu_ms = float(cpu_secs) * 1000.0
            cpu_display = f"{cpu_ms:.3f} ms"
        else:
            cpu_display = "Not run"

        # --- GPU average time ---
        gpu_available: bool = bool(results["gpu_available"])
        gpu_secs = results["gpu_average_seconds"]
        if not gpu_available:
            gpu_display = "GPU Unavailable"
        elif gpu_secs is not None:
            gpu_ms = float(gpu_secs) * 1000.0
            gpu_display = f"{gpu_ms:.3f} ms"
        else:
            gpu_display = "Not run"

        # --- GPU speedup ---
        speedup = results["speedup"]
        if not gpu_available:
            speedup_display = "GPU Unavailable"
        elif speedup is not None:
            speedup_display = f"{float(speedup):.2f}x"
        else:
            speedup_display = "Not available"

        # --- Benchmark status / message ---
        message: str = str(results["message"]) if results["message"] is not None else ""
        results_match = results["results_match"]
        if results_match is True:
            match_note = " | Results match: Yes ✓"
        elif results_match is False:
            match_note = " | Results match: No ✗"
        else:
            match_note = ""
        status_display = f"{message}{match_note}" if message else f"Not run{match_note}"

        # Update widgets
        panel = self.benchmark_results_panel
        panel._cpu_time_widget.update(f"[b]CPU Average Time:[/b] {cpu_display}")
        panel._gpu_time_widget.update(f"[b]GPU Average Time:[/b] {gpu_display}")
        panel._speedup_widget.update(f"[b]GPU Speedup:[/b] {speedup_display}")
        panel._status_widget.update(f"[b]Benchmark Status:[/b] {status_display}")

        # Also attempt live DOM updates (no-op when not mounted)
        try:
            self.query_one("#cpu-benchmark-time", Label).update(
                f"[b]CPU Average Time:[/b] {cpu_display}"
            )
        except Exception:
            pass
        try:
            self.query_one("#gpu-benchmark-time", Label).update(
                f"[b]GPU Average Time:[/b] {gpu_display}"
            )
        except Exception:
            pass
        try:
            self.query_one("#gpu-benchmark-speedup", Label).update(
                f"[b]GPU Speedup:[/b] {speedup_display}"
            )
        except Exception:
            pass
        try:
            self.query_one("#benchmark-status", Label).update(
                f"[b]Benchmark Status:[/b] {status_display}"
            )
        except Exception:
            pass

    def update_gpu_diagnostics(self, diagnostics: dict) -> None:
        """Update GPU status and memory sections from a CUDA diagnostics dictionary.

        Accepts a dictionary with the following fields (all required):
            - available    : bool  — True if GPU is detected and usable
            - device_name  : str | None  — GPU device name; must be None when unavailable
            - free_bytes   : int | None  — Free GPU memory in bytes; must be None when unavailable
            - total_bytes  : int | None  — Total GPU memory in bytes; must be None when unavailable
            - used_bytes   : int | None  — Used GPU memory in bytes; must be None when unavailable
            - message      : str  — Diagnostic message from the CUDA diagnostics module

        When ``available`` is True:
            - GPU Status is set to "Available".
            - device_name, free_bytes, total_bytes, and used_bytes must all be non-None.
            - free_bytes and total_bytes must be non-negative integers.
            - free_bytes must not exceed total_bytes.
            - used_bytes must equal total_bytes minus free_bytes.
            - All memory values are formatted and displayed.

        When ``available`` is False:
            - GPU Status is set to "Unavailable".
            - device_name, free_bytes, total_bytes, and used_bytes must all be None.
            - Memory display is cleared to "Not available".
            - Device display is cleared to "Not detected".

        Args:
            diagnostics: Dictionary matching the data contract above.

        Raises:
            ValueError: If any required field is missing.
            ValueError: If ``available`` is not a boolean.
            ValueError: If ``available`` is True but memory values are negative.
            ValueError: If ``available`` is True and free_bytes > total_bytes.
            ValueError: If ``available`` is True and used_bytes != total_bytes - free_bytes.
            ValueError: If ``available`` is False but device_name or memory values are not None.
        """
        if not isinstance(diagnostics, dict):
            raise ValueError(
                f"update_gpu_diagnostics expects a dict, got {type(diagnostics).__name__!r}"
            )

        missing = _REQUIRED_DIAGNOSTICS_FIELDS - diagnostics.keys()
        if missing:
            raise ValueError(
                f"GPU diagnostics dict is missing required fields: "
                f"{', '.join(sorted(missing))}"
            )

        available = diagnostics["available"]
        if not isinstance(available, bool):
            raise ValueError(
                f"'available' must be a boolean, got {type(available).__name__!r}: {available!r}"
            )

        device_name = diagnostics["device_name"]
        free_bytes = diagnostics["free_bytes"]
        total_bytes = diagnostics["total_bytes"]
        used_bytes = diagnostics["used_bytes"]
        message = diagnostics["message"]

        if available:
            # --- Validate memory values ---
            if isinstance(free_bytes, bool) or isinstance(total_bytes, bool) or isinstance(used_bytes, bool):
                raise ValueError("Memory byte values cannot be boolean.")
            if not isinstance(free_bytes, int) or not isinstance(total_bytes, int) or not isinstance(used_bytes, int):
                raise ValueError(
                    "free_bytes, total_bytes, and used_bytes must be integers when GPU is available."
                )
            if free_bytes < 0 or total_bytes < 0 or used_bytes < 0:
                raise ValueError("Memory values cannot be negative.")
            if free_bytes > total_bytes:
                raise ValueError(
                    f"free_bytes ({free_bytes}) cannot be greater than total_bytes ({total_bytes})."
                )
            expected_used = total_bytes - free_bytes
            if used_bytes != expected_used:
                raise ValueError(
                    f"used_bytes ({used_bytes}) does not equal total_bytes - free_bytes "
                    f"({total_bytes} - {free_bytes} = {expected_used})."
                )

            # Update GPU status to Available with device name
            self.update_gpu_status("Available", device_name=device_name)

            # Update GPU memory panel
            self.update_gpu_memory(free_bytes, total_bytes)

        else:
            # --- Validate that unavailable diagnostics carry no device/memory data ---
            if device_name is not None:
                raise ValueError(
                    "device_name must be None when GPU is unavailable."
                )
            if free_bytes is not None or total_bytes is not None or used_bytes is not None:
                raise ValueError(
                    "free_bytes, total_bytes, and used_bytes must all be None when GPU is unavailable."
                )

            # Update GPU status to Unavailable (clears device name automatically)
            self.update_gpu_status("Unavailable")

            # Clear GPU memory panel
            self.update_gpu_memory(None, None)

        # Display the diagnostic message in the benchmark status widget as a
        # convenient diagnostics outlet (does not overwrite benchmark data).
        # The message is surfaced on the GpuStatusPanel's device widget label
        # as a secondary note — but we propagate it via the memory panel status
        # widget instead so the GPU status section clearly shows it.
        # We store it on the app instance for test inspection.
        self._last_gpu_diagnostics_message: str = str(message) if message is not None else ""

    def load_demo_results(self, results: list[dict] | None = None) -> None:
        """Load sample CRISPR alignment results for demonstration.

        Updates scan status to 'Completed', scan progress to 100%,
        populates the existing alignment results table using illustrative
        sample data, and displays a clear visible label:
        'DEMO DATA — sample only; no real genome scan performed'

        Args:
            results: Optional custom list of sample result dicts.
                     Defaults to DEMO_ALIGNMENT_RESULTS.
        """
        self.is_demo_mode = True
        demo_data = [
            dict(r) for r in (results if results is not None else DEMO_ALIGNMENT_RESULTS)
        ]

        # Use existing update methods wherever possible
        self.update_scan_status("Completed")
        self.update_scan_progress(100)
        self.update_alignment_results(demo_data)

        # Display the demo data disclaimer label
        self.results_panel.set_demo_label_visible(True)
        try:
            lbl = super().query_one("#demo-data-label", Label)
            lbl.update(DEMO_LABEL_TEXT)
            lbl.display = True
        except Exception:
            pass


def main() -> None:
    """Entry point to launch the GeneWeaver dashboard."""
    app = GeneWeaverApp()
    app.run()


if __name__ == "__main__":
    main()
