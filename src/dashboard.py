"""
GeneWeaver: GPU-Accelerated CRISPR Alignment Engine
Terminal Dashboard (Week 3 Days 1-4)

A clean, modular terminal interface built with Textual with a structured
layout including a Header, Sidebar (system, GPU status, GPU memory, and
distributed processing status), Main Content area (processing info, progress bar,
alignment results with mismatch visualization, biological scoring & off-target
ranking/filtering/sorting/summary results, benchmark results), and Footer. Provides
dynamic update capabilities for scan status, progress, alignment results
DataTable, ranked off-target scoring results, interactive filtering/sorting and
summary statistics, distributed processing status and error reporting, benchmark
results, and GPU diagnostics.
"""

from __future__ import annotations

import importlib.util
import math

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal
from textual.content import Content
from textual.widgets import Button, DataTable, Footer, Header, Label, ProgressBar, Select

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
        self.project_status_widget = Label(
            "[b]Project status:[/b] Ready",
            id="status-project",
            classes="stat-line",
        )
        self.genome_widget = Label(
            "[b]Genome file:[/b] Not loaded",
            id="status-genome",
            classes="stat-line",
        )
        self.scan_status_widget = Label(
            f"[b]Scan status:[/b] {self._current_status}",
            id="scan-status",
            classes="stat-line",
        )
        self.cpu_engine_widget = Label(
            "[b]CPU engine:[/b] Not started",
            id="status-cpu-engine",
            classes="stat-line",
        )
        self.gpu_engine_widget = Label(
            "[b]GPU engine:[/b] Not connected",
            id="status-gpu-engine",
            classes="stat-line",
        )
        self.gpu_memory_widget = Label(
            "[b]GPU memory:[/b] Not available yet",
            id="status-gpu-memory",
            classes="stat-line",
        )

    def compose(self) -> ComposeResult:
        yield self.project_status_widget
        yield self.genome_widget
        yield self.scan_status_widget
        yield self.cpu_engine_widget
        yield self.gpu_engine_widget
        yield self.gpu_memory_widget

    def update_status(self, status: str) -> None:
        """Update the scan status label display."""
        self._current_status = status
        self.scan_status_widget.update(f"[b]Scan status:[/b] {status}")

    def update_genome_file(self, genome_file: str | None) -> None:
        """Update the loaded genome file label display."""
        text = genome_file.strip() if isinstance(genome_file, str) and genome_file.strip() else "Not loaded"
        self.genome_widget.update(_bold_label("Genome file: ", text))

    def update_cpu_engine(self, status: str) -> None:
        """Update the CPU engine status label display."""
        self.cpu_engine_widget.update(_bold_label("CPU engine: ", status))

    def update_gpu_engine(self, status: str) -> None:
        """Update the GPU engine status label display."""
        self.gpu_engine_widget.update(_bold_label("GPU engine: ", status))

    def update_gpu_memory_summary(self, summary: str) -> None:
        """Update the sidebar GPU memory summary label display."""
        self.gpu_memory_widget.update(_bold_label("GPU memory: ", summary))

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#status-project": self.project_status_widget,
                "#status-genome": self.genome_widget,
                "#scan-status": self.scan_status_widget,
                "#status-cpu-engine": self.cpu_engine_widget,
                "#status-gpu-engine": self.gpu_engine_widget,
                "#status-gpu-memory": self.gpu_memory_widget,
            }
            if selector in mapping:
                return mapping[selector]
            raise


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


def _first_non_empty_text(mapping: dict, keys: tuple[str, ...]) -> str | None:
    """Return the first non-None, non-blank stringified value for ``keys`` in ``mapping``."""
    for key in keys:
        val = mapping.get(key)
        if val is not None and not isinstance(val, (dict, list, tuple, set)):
            text = str(val).strip()
            if text:
                return text
    return None


def _summarize_dask_workers(
    workers: list | tuple | dict | int | None,
) -> tuple[int | None, str, str]:
    """Summarize actual Dask worker info into (count, summary_text, details_text).

    Returns (None, 'Not reported', 'Not reported') when workers is None.
    """
    if workers is None:
        return None, "Not reported", "Not reported"

    if isinstance(workers, int):
        if workers == 0:
            return 0, "0 active", "No active workers connected"
        return workers, f"{workers} active", f"{workers} active worker(s) reported"

    entries: list[tuple[str, str | None]] = []
    if isinstance(workers, dict):
        for addr, meta in workers.items():
            if isinstance(meta, dict):
                label = _first_non_empty_text(meta, ("name", "id")) or str(addr)
                w_status = meta.get("status")
                threads = meta.get("nthreads")
                extra_parts = []
                if w_status is not None and str(w_status).strip():
                    extra_parts.append(str(w_status).strip())
                if threads is not None and not isinstance(threads, bool):
                    extra_parts.append(f"{threads}t")
                resources = meta.get("resources")
                if isinstance(resources, dict) and resources:
                    res_parts = [f"{k}:{v}" for k, v in resources.items() if v is not None]
                    if res_parts:
                        extra_parts.append(", ".join(res_parts))
                detail = ", ".join(extra_parts) if extra_parts else None
                entries.append((label, detail))
            else:
                entries.append((str(addr), str(meta) if meta is not None else None))
    else:
        for item in workers:
            if isinstance(item, dict):
                label = _first_non_empty_text(item, ("name", "id", "address")) or "worker"
                w_status = item.get("status")
                threads = item.get("nthreads")
                extra_parts = []
                if w_status is not None and str(w_status).strip():
                    extra_parts.append(str(w_status).strip())
                if threads is not None and not isinstance(threads, bool):
                    extra_parts.append(f"{threads}t")
                resources = item.get("resources")
                if isinstance(resources, dict) and resources:
                    res_parts = [f"{k}:{v}" for k, v in resources.items() if v is not None]
                    if res_parts:
                        extra_parts.append(", ".join(res_parts))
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


def _clean_sequence_text(value: object) -> str | None:
    """Return stripped non-empty DNA sequence text or None if unavailable."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _resolve_mismatch_indices(
    sequence: str,
    mismatch_positions: list[int] | tuple[int, ...] | None = None,
    target_sequence: str | None = None,
) -> list[int]:
    """Return sorted unique 0-based mismatch indices within bounds of ``sequence``.

    Handles sequences of different lengths safely by comparing over the overlapping
    prefix when explicit ``mismatch_positions`` are not supplied.
    """
    indices: set[int] = set()
    if mismatch_positions is not None:
        for pos in mismatch_positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and 0 <= pos < len(sequence):
                indices.add(pos)
    elif target_sequence is not None:
        for idx, (t_base, m_base) in enumerate(zip(target_sequence, sequence)):
            if t_base.upper() != m_base.upper():
                indices.add(idx)
    return sorted(indices)


def _analyze_sequence_alignment(
    guide_sequence: object,
    target_sequence: object,
    mismatch_positions: list[int] | tuple[int, ...] | None = None,
) -> dict:
    """Analyze guide vs target/off-target sequences without fabricating missing data.

    Returns a dictionary with cleaned sequences, overlap length, length-difference flag,
    sorted mismatch indices, verified match indices, per-sequence mismatch sets, and
    base substitution tuples ``(0_based_idx, guide_base, target_base)``.
    """
    guide_seq = _clean_sequence_text(guide_sequence)
    target_seq = _clean_sequence_text(target_sequence)
    has_both = guide_seq is not None and target_seq is not None
    overlap_len = min(len(guide_seq), len(target_seq)) if has_both else 0
    max_len = max(len(guide_seq or ""), len(target_seq or ""))
    length_differs = has_both and len(guide_seq) != len(target_seq)

    if isinstance(mismatch_positions, (list, tuple)):
        valid_positions = {
            pos
            for pos in mismatch_positions
            if isinstance(pos, int)
            and not isinstance(pos, bool)
            and pos >= 0
            and (max_len == 0 or pos < max_len)
        }
        mismatch_indices = sorted(valid_positions)
    elif has_both:
        mismatch_indices = [
            idx
            for idx in range(overlap_len)
            if guide_seq[idx].upper() != target_seq[idx].upper()
        ]
    else:
        mismatch_indices = []

    mismatch_set = set(mismatch_indices)
    match_indices = (
        {idx for idx in range(overlap_len) if idx not in mismatch_set}
        if has_both
        else set()
    )
    guide_mismatch_set = (
        {idx for idx in mismatch_indices if idx < len(guide_seq)}
        if guide_seq is not None
        else set()
    )
    target_mismatch_set = (
        {idx for idx in mismatch_indices if idx < len(target_seq)}
        if target_seq is not None
        else set()
    )

    base_diffs: list[tuple[int, str | None, str | None]] = []
    for idx in mismatch_indices:
        g_base = guide_seq[idx] if guide_seq is not None and idx < len(guide_seq) else None
        t_base = target_seq[idx] if target_seq is not None and idx < len(target_seq) else None
        base_diffs.append((idx, g_base, t_base))

    return {
        "guide_seq": guide_seq,
        "target_seq": target_seq,
        "has_both": has_both,
        "overlap_len": overlap_len,
        "max_len": max_len,
        "length_differs": length_differs,
        "mismatch_indices": mismatch_indices,
        "match_indices": match_indices,
        "guide_mismatch_set": guide_mismatch_set,
        "target_mismatch_set": target_mismatch_set,
        "base_diffs": base_diffs,
    }


def _has_active_app(widget: object) -> bool:
    """Return True if ``widget`` has an active Textual app context."""
    try:
        _ = widget.app  # type: ignore[attr-defined]
        return True
    except RuntimeError:
        return False


def _format_highlighted_sequence(
    sequence: str,
    mismatch_indices: set[int],
    *,
    match_indices: set[int] | None = None,
    overlap_len: int | None = None,
) -> Content:
    """Build a Textual Content representation highlighting matching and mismatching bases.

    Preserves exact plain-text sequence string while applying green styling to verified
    matches, yellow styling to unaligned overhang positions (when lengths differ), and
    bold bright-red underline styling to mismatching positions.
    """
    content = Content(sequence)
    seq_len = len(sequence)
    if match_indices:
        for idx in sorted(match_indices):
            if 0 <= idx < seq_len and idx not in mismatch_indices:
                content = content.stylize("green", idx, idx + 1)
    if overlap_len is not None and overlap_len < seq_len:
        content = content.stylize("yellow", overlap_len, seq_len)
    for idx in sorted(mismatch_indices):
        if 0 <= idx < seq_len:
            content = content.stylize("bold bright_red underline", idx, idx + 1)
    return content


def _build_position_ruler(length: int) -> Content:
    """Build a character-aligned 1-based nucleotide position ruler for terminal display."""
    if length <= 0:
        return Content.styled("--", "dim")
    chars = ["·"] * length
    chars[0] = "1"
    for pos in range(5, length + 1, 5):
        label = str(pos)
        start = pos - len(label)
        if start > 0 and chars[start - 1] == "·" and all(c == "·" for c in chars[start:pos]):
            for offset, ch in enumerate(label):
                chars[start + offset] = ch
    return Content.styled("".join(chars), "dim")


def _build_alignment_match_line(
    offtarget: str | None,
    mismatch_indices: set[int],
    target: str | None = None,
) -> Content:
    """Build a character-aligned match/mismatch indicator line for terminal display.

    Uses ``|`` (green) for verified matches, ``^`` (bold bright red) for mismatches,
    ``?`` (bold yellow) for unaligned positions when lengths differ, and ``·`` (dim)
    when the guide sequence is unavailable.
    """
    if target is not None and offtarget is not None:
        overlap = min(len(target), len(offtarget))
        max_len = max(len(target), len(offtarget))
        parts: list[tuple[str, str]] = []
        for idx in range(max_len):
            if idx >= overlap:
                parts.append(("?", "bold yellow"))
            elif idx in mismatch_indices:
                parts.append(("^", "bold bright_red"))
            else:
                parts.append(("|", "green"))
        return Content.assemble(*parts) if parts else Content("")

    if offtarget is not None:
        parts = []
        for idx in range(len(offtarget)):
            if idx in mismatch_indices:
                parts.append(("^", "bold bright_red"))
            else:
                parts.append(("·", "dim"))
        return Content.assemble(*parts) if parts else Content("")

    return Content.styled("--", "dim")


def _format_base_diff_tokens(analysis: dict) -> list[str]:
    """Format readable per-position base difference tokens from an alignment analysis."""
    tokens: list[str] = []
    for idx, g_base, t_base in analysis["base_diffs"]:
        pos_1 = idx + 1
        if g_base is not None and t_base is not None:
            tokens.append(f"#{pos_1} {g_base}→{t_base}")
        elif t_base is not None:
            tokens.append(f"#{pos_1} Target:{t_base}")
        elif g_base is not None:
            tokens.append(f"#{pos_1} Guide:{g_base}")
    return tokens


def _format_mismatch_detail_text(mismatch_count: int | None, analysis: dict) -> str:
    """Format readable mismatch count, positions, base changes, and length difference."""
    mismatch_indices = analysis["mismatch_indices"]
    diff_tokens = _format_base_diff_tokens(analysis)
    diff_suffix = f" | Diffs: {', '.join(diff_tokens)}" if diff_tokens else ""

    if mismatch_count is None:
        base_text = "Mismatches: Not available"
        if mismatch_indices:
            pos_0 = ", ".join(str(p) for p in mismatch_indices)
            pos_1 = ", ".join(str(p + 1) for p in mismatch_indices)
            base_text += f" (pos: [{pos_0}]) | 1-based: [{pos_1}]{diff_suffix}"
    elif mismatch_indices:
        pos_0 = ", ".join(str(p) for p in mismatch_indices)
        pos_1 = ", ".join(str(p + 1) for p in mismatch_indices)
        base_text = f"Mismatches: {mismatch_count} (pos: [{pos_0}] | 1-based: [{pos_1}]{diff_suffix})"
    elif mismatch_count == 0:
        base_text = "Mismatches: 0 (Exact match)"
    else:
        base_text = f"Mismatches: {mismatch_count} (positions not provided)"

    if analysis["length_differs"]:
        g_len = len(analysis["guide_seq"])
        t_len = len(analysis["target_seq"])
        unaligned = abs(g_len - t_len)
        base_text += (
            f" | Length diff: Guide {g_len} nt vs Target {t_len} nt "
            f"({unaligned} unaligned nt)"
        )
    return base_text


def _build_sequence_comparison_lines(
    guide_sequence: object,
    target_sequence: object,
    mismatch_positions: list[int] | tuple[int, ...] | None = None,
    *,
    prefix_indent: str = "",
) -> tuple[Content, Content, Content, Content, dict]:
    """Build aligned (ruler, guide, match, target) Content lines and alignment analysis."""
    analysis = _analyze_sequence_alignment(
        guide_sequence,
        target_sequence,
        mismatch_positions=mismatch_positions,
    )
    guide_seq = analysis["guide_seq"]
    target_seq = analysis["target_seq"]
    has_both = analysis["has_both"]
    overlap_len = analysis["overlap_len"] if has_both else None
    match_indices = analysis["match_indices"] if has_both else None

    ruler_line = Content.assemble(
        (f"{prefix_indent}Position  : ", "bold dim"),
        _build_position_ruler(analysis["max_len"]),
    )

    if guide_seq is not None:
        guide_line = Content.assemble(
            (f"{prefix_indent}Guide DNA : ", "bold cyan"),
            _format_highlighted_sequence(
                guide_seq,
                analysis["guide_mismatch_set"],
                match_indices=match_indices,
                overlap_len=overlap_len,
            ),
        )
    else:
        guide_line = Content.assemble(
            (f"{prefix_indent}Guide DNA : ", "bold"),
            ("Not provided", "dim"),
        )

    match_line = Content.assemble(
        (f"{prefix_indent}Alignment : ", "bold"),
        _build_alignment_match_line(
            target_seq,
            set(analysis["mismatch_indices"]),
            target=guide_seq,
        ),
    )

    if target_seq is not None:
        target_line = Content.assemble(
            (f"{prefix_indent}Target DNA: ", "bold"),
            _format_highlighted_sequence(
                target_seq,
                analysis["target_mismatch_set"],
                match_indices=match_indices,
                overlap_len=overlap_len,
            ),
        )
    else:
        target_line = Content.assemble(
            (f"{prefix_indent}Target DNA: ", "bold"),
            ("Not available", "dim"),
        )

    return ruler_line, guide_line, match_line, target_line, analysis


def _risk_badge_style(risk_label: str) -> str:
    """Return a readable Textual style for an actual risk classification label."""
    norm = risk_label.strip().lower()
    if any(tok in norm for tok in ("high", "critical", "severe")):
        return "bold bright_red"
    if any(tok in norm for tok in ("med", "mod")):
        return "bold yellow"
    if any(tok in norm for tok in ("low", "min", "none")):
        return "green"
    return "bold cyan"


def _bold_label(prefix: str, value: str, *, style: str | None = None) -> Content:
    """Create a Textual Content label with a bold prefix and literal unparsed value."""
    return Content.assemble((prefix, "bold"), (value, style or ""))


def _is_valid_number(value: object) -> bool:
    """Return True if ``value`` is a finite int/float (excluding bool)."""
    return (
        value is not None
        and not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _extract_primary_score(item: dict) -> tuple[float | None, str | None]:
    """Return the primary numeric score and label from a scoring result dict."""
    for key, label in (
        ("severity_score", "Severity"),
        ("off_target_score", "Off-Target"),
        ("cfd_score", "CFD"),
        ("mit_score", "MIT"),
        ("score", "Score"),
        ("risk_score", "Risk"),
        ("composite_score", "Composite"),
        ("total_score", "Total"),
    ):
        val = item.get(key)
        if _is_valid_number(val):
            return float(val), label
    return None, None


def _extract_mismatch_count(item: dict) -> int | None:
    """Return non-negative mismatch count from a candidate dict, or None if unavailable."""
    for key in ("mismatch_count", "mismatches", "num_mismatches"):
        val = item.get(key)
        if val is not None and not isinstance(val, bool) and isinstance(val, int) and val >= 0:
            return val
    return None


def _extract_raw_mismatch_positions(item: dict) -> list[int]:
    """Return sorted unique non-negative mismatch positions if supplied."""
    raw = item.get("mismatch_positions")
    if not isinstance(raw, (list, tuple)):
        return []
    return sorted(
        {
            pos
            for pos in raw
            if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0
        }
    )


def _format_pam_display(item: dict, *, include_score: bool = False) -> str:
    """Format PAM-related fields from a scoring dict without inventing missing values."""
    parts: list[str] = []
    pam_info = item.get("pam_info")
    dict_valid: bool | None = None
    dict_score: float | None = None
    dict_score_label: str | None = None

    if isinstance(pam_info, dict):
        pam_type = (
            pam_info.get("pam_type")
            or pam_info.get("type")
            or pam_info.get("canonical_pam")
            or pam_info.get("expected_pam")
        )
        pam_seq = (
            pam_info.get("pam_sequence")
            or pam_info.get("sequence")
            or pam_info.get("matched_pam")
            or pam_info.get("pam")
        )
        pam_status = pam_info.get("pam_status") or pam_info.get("status")
        type_str = str(pam_type).strip() if pam_type is not None and str(pam_type).strip() else ""
        seq_str = str(pam_seq).strip() if pam_seq is not None and str(pam_seq).strip() else ""
        if type_str and seq_str:
            parts.append(f"{type_str} ({seq_str})")
        elif seq_str:
            parts.append(seq_str)
        elif type_str:
            parts.append(type_str)
        elif pam_status is not None and str(pam_status).strip():
            parts.append(str(pam_status).strip())

        for vkey in ("pam_valid", "valid", "has_valid_pam", "is_valid_pam", "pam_match", "is_canonical", "canonical"):
            if isinstance(pam_info.get(vkey), bool):
                dict_valid = pam_info[vkey]
                break
        for skey, slabel in (("pam_score", "PAM score"), ("score", "PAM score"), ("pam_penalty", "PAM penalty")):
            if _is_valid_number(pam_info.get(skey)):
                dict_score = float(pam_info[skey])
                dict_score_label = slabel
                break
    elif pam_info is not None and str(pam_info).strip():
        pam_text = str(pam_info).strip()
        extra_seq = item.get("pam_sequence") or item.get("matched_pam")
        if (
            extra_seq is not None
            and str(extra_seq).strip()
            and str(extra_seq).strip() not in pam_text
            and "(" not in pam_text
        ):
            pam_text = f"{pam_text} ({str(extra_seq).strip()})"
        parts.append(pam_text)
    else:
        pam_type = item.get("pam_type") or item.get("canonical_pam") or item.get("expected_pam")
        pam_seq = item.get("pam_sequence") or item.get("matched_pam") or item.get("pam")
        pam_status = item.get("pam_status")
        type_str = str(pam_type).strip() if pam_type is not None and str(pam_type).strip() else ""
        seq_str = str(pam_seq).strip() if pam_seq is not None and str(pam_seq).strip() else ""
        if type_str and seq_str:
            parts.append(f"{type_str} ({seq_str})")
        elif seq_str:
            parts.append(seq_str)
        elif type_str:
            parts.append(type_str)
        elif pam_status is not None and str(pam_status).strip():
            parts.append(str(pam_status).strip())

    applied_valid = False
    for valid_key in ("pam_valid", "has_valid_pam", "is_valid_pam", "pam_match", "is_canonical", "canonical"):
        valid_val = item.get(valid_key)
        if isinstance(valid_val, bool):
            validity_label = "Valid" if valid_val else "Invalid"
            if parts:
                if not (parts[-1].endswith("[Valid]") or parts[-1].endswith("[Invalid]")):
                    parts[-1] = f"{parts[-1]} [{validity_label}]"
            else:
                parts.append(f"PAM {validity_label}")
            applied_valid = True
            break
    if not applied_valid and isinstance(dict_valid, bool):
        validity_label = "Valid" if dict_valid else "Invalid"
        if parts:
            if not (parts[-1].endswith("[Valid]") or parts[-1].endswith("[Invalid]")):
                parts[-1] = f"{parts[-1]} [{validity_label}]"
        else:
            parts.append(f"PAM {validity_label}")

    if include_score:
        added_score = False
        for score_key in ("pam_score", "pam_penalty"):
            score_val = item.get(score_key)
            if _is_valid_number(score_val):
                label = "PAM score" if score_key == "pam_score" else "PAM penalty"
                parts.append(f"{label}: {float(score_val):.4f}")
                added_score = True
        if not added_score and dict_score is not None and dict_score_label is not None:
            parts.append(f"{dict_score_label}: {dict_score:.4f}")

    return " | ".join(parts) if parts else "Unavailable"


def _normalize_scoring_item(item: dict) -> dict:
    """Normalize optional/alternate scoring keys safely without inventing missing metrics."""
    normalized = dict(item)
    if "record_id" not in normalized or normalized.get("record_id") is None:
        for alt in ("seq_id", "sequence_id", "id", "site_id"):
            if normalized.get(alt) is not None and str(normalized[alt]).strip():
                normalized["record_id"] = str(normalized[alt]).strip()
                break

    if "target_sequence" not in normalized:
        for alt in ("target", "guide_sequence", "sgRNA", "query_sequence", "guide", "protospacer"):
            if isinstance(normalized.get(alt), str) and normalized[alt].strip():
                normalized["target_sequence"] = normalized[alt].strip()
                break
        else:
            normalized["target_sequence"] = None

    if "off_target_sequence" not in normalized:
        for alt in (
            "matched_sequence",
            "sequence",
            "off_target",
            "aligned_sequence",
            "site_sequence",
            "candidate_sequence",
        ):
            if isinstance(normalized.get(alt), str) and normalized[alt].strip():
                normalized["off_target_sequence"] = normalized[alt].strip()
                break
        else:
            normalized["off_target_sequence"] = None

    if "mismatch_count" not in normalized:
        normalized["mismatch_count"] = _extract_mismatch_count(normalized)

    raw_pam = normalized.get("pam_info")
    if isinstance(raw_pam, dict):
        for skey in ("pam_score", "score"):
            if "pam_score" not in normalized and _is_valid_number(raw_pam.get(skey)):
                normalized["pam_score"] = float(raw_pam[skey])
                break
        if "pam_penalty" not in normalized and _is_valid_number(raw_pam.get("pam_penalty")):
            normalized["pam_penalty"] = float(raw_pam["pam_penalty"])

    if "pam_info" not in normalized or raw_pam is None or isinstance(raw_pam, dict):
        pam_fallback = _format_pam_display(normalized, include_score=False)
        normalized["pam_info"] = None if pam_fallback == "Unavailable" else pam_fallback

    if "severity_score" not in normalized:
        normalized["severity_score"] = None

    return normalized


# Supported candidate display sort modes (consistent with scoring module semantics:
# higher primary score / fewer mismatches = higher off-target risk).
CANDIDATE_SORT_OPTIONS: dict[str, str] = {
    "highest_risk": "Highest risk first",
    "lowest_risk": "Lowest risk first",
    "mismatches_asc": "Fewest mismatches first",
    "mismatches_desc": "Most mismatches first",
}

_RISK_CLASSIFICATION_KEYS: tuple[str, ...] = (
    "severity_classification",
    "risk_level",
    "risk_classification",
    "classification",
    "risk_category",
    "off_target_risk",
    "risk_tier",
    "risk",
)


def _extract_risk_classification(item: dict) -> str | None:
    """Return the actual risk classification string from a candidate dict, or None if missing."""
    for key in _RISK_CLASSIFICATION_KEYS:
        val = item.get(key)
        if val is not None and not isinstance(val, (bool, dict, list, tuple, set)):
            text = str(val).strip()
            if text:
                return text
    return None


def get_available_risk_classifications(results: list[dict]) -> list[str]:
    """Return unique actual risk classifications present in ``results``.

    When scored candidates exist for a classification, orders categories from
    highest max primary score to lowest, preserving first-seen order on ties.
    Never invents or hardcodes risk labels when none are present.
    """
    best_scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for idx, item in enumerate(results):
        label = _extract_risk_classification(item)
        if label is None:
            continue
        if label not in first_seen:
            first_seen[label] = idx
        score, _ = _extract_primary_score(item)
        if score is not None:
            prev = best_scores.get(label)
            if prev is None or score > prev:
                best_scores[label] = score

    return sorted(
        first_seen.keys(),
        key=lambda lbl: (
            0 if lbl in best_scores else 1,
            -(best_scores.get(lbl, 0.0)),
            first_seen[lbl],
        ),
    )


def get_available_mismatch_counts(results: list[dict]) -> list[int]:
    """Return sorted unique non-negative mismatch counts present in ``results``."""
    return sorted(
        {
            mm
            for item in results
            if (mm := _extract_mismatch_count(item)) is not None
        }
    )


def filter_scoring_results(
    results: list[dict],
    *,
    risk_classification: str | None = None,
    mismatch_count: int | str | None = None,
    min_mismatches: int | None = None,
    max_mismatches: int | None = None,
) -> list[dict]:
    """Filter candidate scoring dicts using actual classification and mismatch values.

    Args:
        results: Candidate scoring dicts.
        risk_classification: Actual risk label to match (case-insensitive),
            ``"__unclassified__"`` to select candidates missing classification,
            or ``None`` / ``"all"`` for no risk filter.
        mismatch_count: Exact non-negative integer mismatch count, ``"__missing__"``
            for candidates lacking a mismatch count, or ``None`` / ``"all"`` for all.
        min_mismatches: Optional inclusive lower bound on mismatch count.
        max_mismatches: Optional inclusive upper bound on mismatch count.

    Raises:
        ValueError: If mismatch filter bounds are negative or invalid types.
    """
    risk_norm: str | None = None
    if risk_classification is not None:
        if not isinstance(risk_classification, str):
            raise ValueError(
                f"'risk_classification' must be a string or None, got {type(risk_classification).__name__!r}"
            )
        stripped = risk_classification.strip()
        if stripped and stripped.casefold() != "all":
            risk_norm = stripped

    mm_exact: int | str | None = None
    if mismatch_count is not None:
        if isinstance(mismatch_count, str):
            mm_stripped = mismatch_count.strip()
            if mm_stripped.casefold() == "all" or not mm_stripped:
                mm_exact = None
            elif mm_stripped == "__missing__":
                mm_exact = "__missing__"
            else:
                raise ValueError(
                    f"'mismatch_count' must be a non-negative integer, '__missing__', 'all', or None, got {mismatch_count!r}"
                )
        elif isinstance(mismatch_count, bool) or not isinstance(mismatch_count, int) or mismatch_count < 0:
            raise ValueError(
                f"'mismatch_count' must be a non-negative integer or None, got {mismatch_count!r}"
            )
        else:
            mm_exact = mismatch_count

    for bound_name, bound_val in (("min_mismatches", min_mismatches), ("max_mismatches", max_mismatches)):
        if bound_val is not None and (
            isinstance(bound_val, bool) or not isinstance(bound_val, int) or bound_val < 0
        ):
            raise ValueError(f"'{bound_name}' must be a non-negative integer or None, got {bound_val!r}")

    if min_mismatches is not None and max_mismatches is not None and min_mismatches > max_mismatches:
        raise ValueError(
            f"'min_mismatches' ({min_mismatches}) cannot be greater than 'max_mismatches' ({max_mismatches})."
        )

    filtered: list[dict] = []
    for item in results:
        if risk_norm is not None:
            actual_risk = _extract_risk_classification(item)
            if risk_norm == "__unclassified__":
                if actual_risk is not None:
                    continue
            elif actual_risk is None or actual_risk.casefold() != risk_norm.casefold():
                continue

        actual_mm = _extract_mismatch_count(item)
        if mm_exact is not None:
            if mm_exact == "__missing__":
                if actual_mm is not None:
                    continue
            elif actual_mm != mm_exact:
                continue

        if min_mismatches is not None:
            if actual_mm is None or actual_mm < min_mismatches:
                continue
        if max_mismatches is not None:
            if actual_mm is None or actual_mm > max_mismatches:
                continue

        filtered.append(dict(item))
    return filtered


def sort_scoring_results(
    results: list[dict],
    sort_by: str = "highest_risk",
) -> list[dict]:
    """Return a sorted copy of scoring results according to ``sort_by``.

    Sorting uses actual calculated scores and mismatch counts, keeping semantics
    consistent with the scoring module (higher primary score and fewer
    mismatches indicate higher off-target risk; missing scores/mismatches are
    placed last rather than treated as zero).

    Supported ``sort_by`` values:
        - ``"highest_risk"``: highest risk/score first (default ranking order)
        - ``"lowest_risk"``: lowest risk/score first (unscored placed last)
        - ``"mismatches_asc"``: fewest mismatches first (missing placed last)
        - ``"mismatches_desc"``: most mismatches first (missing placed last)
    """
    if not isinstance(sort_by, str) or sort_by not in CANDIDATE_SORT_OPTIONS:
        raise ValueError(
            f"Unsupported sort option: {sort_by!r}. "
            f"Supported options: {', '.join(CANDIDATE_SORT_OPTIONS.keys())}"
        )

    indexed: list[tuple[int, dict]] = [(idx, dict(item)) for idx, item in enumerate(results)]

    if sort_by == "highest_risk":
        def _key_highest(entry: tuple[int, dict]) -> tuple[int, int, int, float, float, int]:
            idx, item = entry
            explicit_rank = item.get("rank")
            has_explicit = (
                isinstance(explicit_rank, int)
                and not isinstance(explicit_rank, bool)
                and explicit_rank > 0
            )
            score, _ = _extract_primary_score(item)
            mm = _extract_mismatch_count(item)
            return (
                0 if has_explicit else 1,
                explicit_rank if has_explicit else 0,
                0 if score is not None else 1,
                -(score if score is not None else 0.0),
                float(mm) if mm is not None else float("inf"),
                idx,
            )

        indexed.sort(key=_key_highest)
        return [item for _, item in indexed]

    if sort_by == "lowest_risk":
        def _key_lowest(entry: tuple[int, dict]) -> tuple[int, float, float, int, int]:
            idx, item = entry
            score, _ = _extract_primary_score(item)
            explicit_rank = item.get("rank")
            has_explicit = (
                isinstance(explicit_rank, int)
                and not isinstance(explicit_rank, bool)
                and explicit_rank > 0
            )
            mm = _extract_mismatch_count(item)
            # Known mismatches descending (more mismatches = lower risk); missing mismatches last
            mm_desc = float(-mm) if mm is not None else float("inf")
            rank_desc = -explicit_rank if has_explicit else 0

            if score is not None:
                return (0, score, mm_desc, rank_desc, idx)
            if has_explicit:
                return (1, float(-explicit_rank), mm_desc, 0, idx)
            return (2, 0.0, mm_desc, 0, idx)

        indexed.sort(key=_key_lowest)
        return [item for _, item in indexed]

    if sort_by == "mismatches_asc":
        def _key_mm_asc(entry: tuple[int, dict]) -> tuple[int, float, int, float, int]:
            idx, item = entry
            mm = _extract_mismatch_count(item)
            score, _ = _extract_primary_score(item)
            return (
                0 if mm is not None else 1,
                float(mm) if mm is not None else 0.0,
                0 if score is not None else 1,
                -(score if score is not None else 0.0),
                idx,
            )

        indexed.sort(key=_key_mm_asc)
        return [item for _, item in indexed]

    # sort_by == "mismatches_desc"
    def _key_mm_desc(entry: tuple[int, dict]) -> tuple[int, float, int, float, int]:
        idx, item = entry
        mm = _extract_mismatch_count(item)
        score, _ = _extract_primary_score(item)
        return (
            0 if mm is not None else 1,
            float(-mm) if mm is not None else 0.0,
            0 if score is not None else 1,
            score if score is not None else 0.0,
            idx,
        )

    indexed.sort(key=_key_mm_desc)
    return [item for _, item in indexed]


def compute_candidate_summary(results: list[dict]) -> dict:
    """Compute candidate counts, risk category breakdown, mismatch stats, and score stats.

    All values are calculated strictly from actual ``results`` without inventing
    categories or filling missing metrics with fake defaults.
    """
    total = len(results)
    scored_values: list[float] = []
    mismatch_values: list[int] = []
    by_mm_count: dict[int, int] = {}
    raw_risk_counts: dict[str, int] = {}
    unclassified = 0

    for item in results:
        score, _ = _extract_primary_score(item)
        if score is not None:
            scored_values.append(score)

        mm = _extract_mismatch_count(item)
        if mm is not None:
            mismatch_values.append(mm)
            by_mm_count[mm] = by_mm_count.get(mm, 0) + 1

        risk_label = _extract_risk_classification(item)
        if risk_label is not None:
            raw_risk_counts[risk_label] = raw_risk_counts.get(risk_label, 0) + 1
        else:
            unclassified += 1

    ordered_risks = get_available_risk_classifications(results)
    risk_counts = {lbl: raw_risk_counts[lbl] for lbl in ordered_risks}
    sorted_by_mm = {mm: by_mm_count[mm] for mm in sorted(by_mm_count.keys())}

    known_mm = len(mismatch_values)
    missing_mm = total - known_mm
    if known_mm > 0:
        mm_total = sum(mismatch_values)
        mm_min = min(mismatch_values)
        mm_max = max(mismatch_values)
        mm_avg = mm_total / known_mm
        exact_matches = by_mm_count.get(0, 0)
    else:
        mm_total = None
        mm_min = None
        mm_max = None
        mm_avg = None
        exact_matches = None

    if scored_values:
        score_min = min(scored_values)
        score_max = max(scored_values)
        score_avg = sum(scored_values) / len(scored_values)
    else:
        score_min = None
        score_max = None
        score_avg = None

    return {
        "total_candidates": total,
        "scored_candidates": len(scored_values),
        "unscored_candidates": total - len(scored_values),
        "risk_counts": risk_counts,
        "unclassified_candidates": unclassified,
        "mismatch_stats": {
            "known_count": known_mm,
            "missing_count": missing_mm,
            "total": mm_total,
            "min": mm_min,
            "max": mm_max,
            "average": mm_avg,
            "exact_match_count": exact_matches,
            "by_count": sorted_by_mm,
        },
        "score_stats": {
            "min": score_min,
            "max": score_max,
            "average": score_avg,
        },
    }


def rank_scoring_results(results: list[dict]) -> list[dict]:
    """Return a ranked copy of scoring results using actual scores from the scoring module.

    Ranking order:
    1. Explicit positive integer ``rank`` (ascending) when supplied by the scoring module.
    2. Scored candidates before unscored candidates.
    3. Primary numeric score (``severity_score``, ``off_target_score``, ``cfd_score``,
       ``mit_score``, or ``score``) descending.
    4. ``mismatch_count`` ascending (tie-breaker; fewer mismatches ranked higher).
    5. Original input order (stable sort).
    """
    indexed: list[tuple[int, dict]] = [(idx, dict(item)) for idx, item in enumerate(results)]

    def _sort_key(entry: tuple[int, dict]) -> tuple[int, int, int, float, float, int]:
        idx, item = entry
        explicit_rank = item.get("rank")
        has_explicit = (
            isinstance(explicit_rank, int)
            and not isinstance(explicit_rank, bool)
            and explicit_rank > 0
        )
        score, _ = _extract_primary_score(item)
        has_score = score is not None
        mm = _extract_mismatch_count(item)
        mm_key = float(mm) if mm is not None else float("inf")
        return (
            0 if has_explicit else 1,
            explicit_rank if has_explicit else 0,
            0 if has_score else 1,
            -(score if score is not None else 0.0),
            mm_key,
            idx,
        )

    indexed.sort(key=_sort_key)

    ranked: list[dict] = []
    next_rank = 1
    for _, item in indexed:
        explicit_rank = item.get("rank")
        has_explicit = (
            isinstance(explicit_rank, int)
            and not isinstance(explicit_rank, bool)
            and explicit_rank > 0
        )
        score, _ = _extract_primary_score(item)
        if has_explicit:
            item["_display_rank"] = explicit_rank
            next_rank = max(next_rank, explicit_rank + 1)
        elif score is not None:
            item["_display_rank"] = next_rank
            item["rank"] = next_rank
            next_rank += 1
        else:
            item["_display_rank"] = None
        ranked.append(item)
    return ranked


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
        self.distributed_error_widget = Label(
            "",
            id="distributed-error-message",
            classes="error-banner",
        )
        self.distributed_error_widget.display = False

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
        yield self.distributed_error_widget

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
        error_message: str | None = None,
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
        self.status_message_widget.update(_bold_label("Details: ", details))
        if error_message and error_message.strip():
            self.distributed_error_widget.update(
                _bold_label("Alert: ", error_message.strip())
            )
            self.distributed_error_widget.display = True
        else:
            self.distributed_error_widget.update("")
            self.distributed_error_widget.display = False

    def update_progress_only(
        self,
        *,
        processing_state: str,
        tasks_display: str,
        pending_tasks_display: str,
        progress_value: int | None,
        progress_display: str,
        details: str | None = None,
        error_message: str | None = None,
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
            self.status_message_widget.update(_bold_label("Details: ", details))
        if error_message and error_message.strip():
            self.distributed_error_widget.update(
                _bold_label("Alert: ", error_message.strip())
            )
            self.distributed_error_widget.display = True
        else:
            self.distributed_error_widget.update("")
            self.distributed_error_widget.display = False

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
                "#distributed-error-message": self.distributed_error_widget,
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
        self.genome_batch_widget = Label(
            "[b]Genome batch:[/b] None",
            id="status-genome-batch",
            classes="stat-line",
        )
        self.sequences_scanned_widget = Label(
            "[b]Sequences scanned:[/b] 0",
            id="status-sequences-scanned",
            classes="stat-line",
        )
        self.targets_identified_widget = Label(
            "[b]Targets identified:[/b] 0",
            id="status-targets-identified",
            classes="stat-line",
        )
        self.processing_status_widget = Label(
            "[b]Processing Status:[/b] Ready — waiting to start",
            id="processing-status-message",
            classes="stat-line",
        )
        self.processing_error_widget = Label(
            "",
            id="processing-error-message",
            classes="error-banner",
        )
        self.processing_error_widget.display = False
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
        yield self.genome_batch_widget
        yield self.sequences_scanned_widget
        yield self.targets_identified_widget
        yield self.processing_status_widget
        yield self.processing_error_widget
        yield self.progress_label
        yield self.progress_bar

    def update_progress(self, progress: int) -> None:
        """Update the progress bar and percentage label display."""
        self._current_progress = progress
        self.progress_bar.update(progress=progress)
        self.progress_label.update(f"[b]Alignment progress:[/b] {progress}%")

    def update_processing_info(
        self,
        *,
        status_message: str | None = None,
        error_message: str | None = None,
        genome_batch: str | None = None,
        sequences_scanned: int | None = None,
        targets_identified: int | None = None,
    ) -> None:
        """Update processing metadata, status message, and error alert display."""
        if genome_batch is not None:
            self.genome_batch_widget.update(
                _bold_label("Genome batch: ", genome_batch)
            )
        if sequences_scanned is not None:
            self.sequences_scanned_widget.update(
                f"[b]Sequences scanned:[/b] {sequences_scanned}"
            )
        if targets_identified is not None:
            self.targets_identified_widget.update(
                f"[b]Targets identified:[/b] {targets_identified}"
            )
        if status_message is not None:
            self.processing_status_widget.update(
                _bold_label("Processing Status: ", status_message)
            )
        if error_message is not None:
            if error_message.strip():
                self.processing_error_widget.update(
                    _bold_label("Error / Warning: ", error_message.strip())
                )
                self.processing_error_widget.display = True
            else:
                self.processing_error_widget.update("")
                self.processing_error_widget.display = False

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#status-genome-batch": self.genome_batch_widget,
                "#status-sequences-scanned": self.sequences_scanned_widget,
                "#status-targets-identified": self.targets_identified_widget,
                "#processing-status-message": self.processing_status_widget,
                "#processing-error-message": self.processing_error_widget,
                "#label-progress": self.progress_label,
                "#alignment-progress": self.progress_bar,
            }
            if selector in mapping:
                return mapping[selector]
            raise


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

    _DEFAULT_PLACEHOLDER_TEXT: str = (
        "Detailed alignment matches will appear here once scanning begins."
    )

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
            self._DEFAULT_PLACEHOLDER_TEXT,
            id="results-placeholder",
            classes="results-empty",
        )
        self.results_table = DataTable(
            id="alignment-results-table",
            show_cursor=True,
            cursor_type="row",
        )
        self.detail_header_label = Label(
            "[b]Selected Match:[/b] None selected",
            id="alignment-detail-header",
        )
        self.ruler_line_label = Label(
            "[b]Position  :[/b] --",
            id="alignment-ruler-line",
        )
        self.target_line_label = Label(
            "[b]Guide DNA :[/b] Not provided",
            id="alignment-target-line",
        )
        self.match_line_label = Label(
            "[b]Alignment :[/b] --",
            id="alignment-match-line",
        )
        self.offtarget_line_label = Label(
            "[b]Target DNA:[/b] --",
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
        yield self.results_table
        detail_box = Container(
            self.detail_header_label,
            self.ruler_line_label,
            self.target_line_label,
            self.match_line_label,
            self.offtarget_line_label,
            self.mismatch_info_label,
            id="alignment-detail-box",
        )
        detail_box.border_title = "Selected Alignment Comparison"
        yield detail_box

    def ensure_columns(self) -> None:
        """Ensure all five alignment columns exist on the table."""
        if len(self.results_table.columns) == 0:
            for label, width in self._COLUMNS:
                self.results_table.add_column(label, width=width)

    def _populate_alignment_table(self) -> None:
        """Populate the alignment DataTable rows from ``self._records`` when mounted."""
        if not _has_active_app(self.results_table):
            return
        self.ensure_columns()
        self.results_table.clear()
        for row in self._records:
            matched_raw = row.get("matched_sequence")
            matched_clean = _clean_sequence_text(matched_raw)
            row_target = row.get("target_sequence", self._default_target_sequence)
            if matched_clean is not None:
                analysis = _analyze_sequence_alignment(
                    row_target,
                    matched_clean,
                    mismatch_positions=row.get("mismatch_positions"),
                )
                seq_cell: Content | str = _format_highlighted_sequence(
                    matched_clean,
                    analysis["target_mismatch_set"],
                    match_indices=analysis["match_indices"] if analysis["has_both"] else None,
                    overlap_len=analysis["overlap_len"] if analysis["has_both"] else None,
                )
            else:
                seq_cell = Content.styled("Not available", "dim")

            mm_count = _extract_mismatch_count(row)
            mm_display = str(mm_count) if mm_count is not None else "Not available"
            self.results_table.add_row(
                str(row.get("record_id", "--")),
                str(row.get("start", "--")),
                str(row.get("end", "--")),
                seq_cell,
                mm_display,
            )

    def on_mount(self) -> None:
        """Add columns to the DataTable once the app context is live."""
        self.ensure_columns()
        if self._records:
            self._populate_alignment_table()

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
        *,
        empty_message: str | None = None,
    ) -> None:
        """Update summary labels, placeholder visibility, and selected alignment detail."""
        self._records = [dict(r) for r in records]
        self._default_target_sequence = _clean_sequence_text(target_sequence)

        if not self._records:
            self.mismatch_summary_label.update("[b]Mismatch counts:[/b] None recorded")
            self.results_status_label.update("[b]Alignment results:[/b] No results available")
            self.placeholder_label.update(empty_message or self._DEFAULT_PLACEHOLDER_TEXT)
            self.placeholder_label.display = True
            self.clear_detail_view()
            return

        mm_values = [mm for r in self._records if (mm := _extract_mismatch_count(r)) is not None]
        if mm_values:
            total_mismatches = sum(mm_values)
            exact_matches = sum(1 for mm in mm_values if mm == 0)
            mismatched_sites = len(mm_values) - exact_matches
            self.mismatch_summary_label.update(
                f"[b]Mismatch counts:[/b] {total_mismatches} total "
                f"(exact: {exact_matches}, with mismatches: {mismatched_sites})"
            )
        else:
            self.mismatch_summary_label.update("[b]Mismatch counts:[/b] Not available")

        guide_suffix = (
            f" | [b]Guide:[/b] {self._default_target_sequence}"
            if self._default_target_sequence is not None
            else ""
        )
        self.results_status_label.update(
            f"[b]Alignment results:[/b] {len(self._records)} site(s) loaded{guide_suffix}"
        )
        self.placeholder_label.display = False
        self.show_record_detail(0)

    def clear_detail_view(self) -> None:
        """Reset the alignment detail view to its empty state."""
        self.detail_header_label.update("[b]Selected Match:[/b] None selected")
        self.ruler_line_label.update("[b]Position  :[/b] --")
        self.target_line_label.update("[b]Guide DNA :[/b] Not provided")
        self.match_line_label.update("[b]Alignment :[/b] --")
        self.offtarget_line_label.update("[b]Target DNA:[/b] --")
        self.mismatch_info_label.update("[b]Mismatches:[/b] None recorded")

    def show_record_detail(self, index: int) -> None:
        """Render guide vs target sequence comparison for record at ``index``."""
        if not (0 <= index < len(self._records)):
            self.clear_detail_view()
            return

        record = self._records[index]
        matched_seq = _first_non_empty_text(
            record,
            ("matched_sequence", "off_target_sequence", "sequence", "off_target", "aligned_sequence"),
        )
        target_seq = (
            _first_non_empty_text(
                record,
                ("target_sequence", "target", "guide_sequence", "sgRNA", "query_sequence", "guide", "protospacer"),
            )
            or self._default_target_sequence
        )
        mismatch_count = _extract_mismatch_count(record)
        mm_header = str(mismatch_count) if mismatch_count is not None else "Not available"

        ruler_line, guide_line, match_line, target_line, analysis = _build_sequence_comparison_lines(
            target_seq,
            matched_seq,
            mismatch_positions=record.get("mismatch_positions"),
        )

        self.detail_header_label.update(
            f"[b]Selected Match:[/b] {record.get('record_id', '--')} "
            f"({record.get('start', '--')}..{record.get('end', '--')}) | Mismatches: {mm_header}"
        )
        self.ruler_line_label.update(ruler_line)
        self.target_line_label.update(guide_line)
        self.match_line_label.update(match_line)
        self.offtarget_line_label.update(target_line)
        self.mismatch_info_label.update(
            Content.assemble(
                ("Mismatches: ", "bold"),
                _format_mismatch_detail_text(mismatch_count, analysis).removeprefix("Mismatches: "),
            )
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
                "#alignment-results-table": self.results_table,
                "#alignment-detail-header": self.detail_header_label,
                "#alignment-ruler-line": self.ruler_line_label,
                "#alignment-target-line": self.target_line_label,
                "#alignment-match-line": self.match_line_label,
                "#alignment-offtarget-line": self.offtarget_line_label,
                "#alignment-mismatch-info": self.mismatch_info_label,
            }
            if selector in mapping:
                return mapping[selector]
            raise


class ScoringResultsPanel(Container):
    """Main content panel displaying biological off-target scoring, filtering, sorting, and summary results."""

    _COLUMNS: list[tuple[str, int]] = [
        ("Target Sequence", 24),
        ("Off-Target Sequence", 24),
        ("Mismatch Count", 14),
        ("PAM Info", 14),
        ("Severity Score", 14),
    ]

    _DEFAULT_EMPTY_TEXT: str = (
        "No biological scoring results available yet. Connect or run the scoring module "
        "to inspect ranked off-target candidates, mismatch positions, PAM info, and severity scores."
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.border_title = "Biological Scoring Results"
        self._all_records: list[dict] = []
        self._records: list[dict] = []
        self._last_status: str | None = None
        self._last_error_message: str | None = None
        self._filter_risk: str | None = None
        self._filter_mismatch: int | str | None = None
        self._filter_min_mismatches: int | None = None
        self._filter_max_mismatches: int | None = None
        self._sort_by: str = "highest_risk"
        self._select_events_ready: bool = False
        self._summary_stats: dict = compute_candidate_summary([])
        self._filtered_summary_stats: dict = compute_candidate_summary([])

        self.scoring_status_widget = Label(
            "[b]Scoring Status:[/b] No scoring results available",
            id="scoring-status",
            classes="stat-line",
        )
        self.scoring_error_widget = Label(
            "",
            id="scoring-error-banner",
            classes="error-banner",
        )
        self.scoring_error_widget.display = False
        self.scoring_summary_widget = Label(
            "[b]Scored Sites:[/b] 0 | [b]Mismatches:[/b] -- | [b]Max Severity:[/b] Not available",
            id="scoring-summary",
            classes="stat-line",
        )
        self.summary_totals_widget = Label(
            "[b]Total Candidates:[/b] 0 | [b]Scored:[/b] 0 | [b]Score Range:[/b] Not available",
            id="scoring-summary-totals",
        )
        self.summary_risks_widget = Label(
            "[b]Risk Categories:[/b] None (no candidates loaded)",
            id="scoring-summary-risks",
        )
        self.summary_mismatches_widget = Label(
            "[b]Mismatch Stats:[/b] Not available",
            id="scoring-summary-mismatches",
        )
        self.controls_status_widget = Label(
            "[b]Active View:[/b] Risk = All | Mismatches = All | Sort = Highest risk first",
            id="scoring-controls-status",
        )
        self.risk_filter_select: Select[str] = Select(
            [("Risk: All", "all")],
            value="all",
            allow_blank=False,
            id="scoring-filter-risk",
        )
        self.mismatch_filter_select: Select[str] = Select(
            [("Mismatches: All", "all")],
            value="all",
            allow_blank=False,
            id="scoring-filter-mismatch",
        )
        self.sort_select: Select[str] = Select(
            [(f"Sort: {label}", key) for key, label in CANDIDATE_SORT_OPTIONS.items()],
            value="highest_risk",
            allow_blank=False,
            id="scoring-sort-select",
        )
        self.reset_filters_button = Button(
            "Reset Filters",
            id="scoring-reset-filters",
            variant="default",
        )
        self.scoring_ranking_header_widget = Label(
            "[b]Ranked Off-Target Candidates:[/b] None available",
            id="scoring-ranking-header",
        )
        self.scoring_ranking_list_widget = Label(
            "Ranked candidates will appear here once scoring results are produced.",
            id="scoring-ranking-list",
        )
        self.scoring_empty_widget = Label(
            self._DEFAULT_EMPTY_TEXT,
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
        self.scoring_detail_ruler_widget = Label(
            "[b]Position  :[/b] --",
            id="scoring-detail-ruler",
        )
        self.scoring_detail_target_widget = Label(
            "[b]Guide DNA :[/b] Not provided",
            id="scoring-detail-target",
        )
        self.scoring_detail_alignment_widget = Label(
            "[b]Alignment :[/b] --",
            id="scoring-detail-alignment",
        )
        self.scoring_detail_offtarget_widget = Label(
            "[b]Target DNA:[/b] --",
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
        yield self.scoring_error_widget
        yield self.scoring_summary_widget
        summary_box = Container(
            self.summary_totals_widget,
            self.summary_risks_widget,
            self.summary_mismatches_widget,
            id="scoring-summary-stats-box",
        )
        summary_box.border_title = "Summary Statistics"
        yield summary_box
        controls_box = Container(
            self.controls_status_widget,
            Horizontal(
                self.risk_filter_select,
                self.mismatch_filter_select,
                id="scoring-filter-row",
            ),
            Horizontal(
                self.sort_select,
                self.reset_filters_button,
                id="scoring-sort-row",
            ),
            id="scoring-controls-box",
        )
        controls_box.border_title = "Filter & Sort"
        yield controls_box
        ranking_box = Container(
            self.scoring_ranking_header_widget,
            self.scoring_ranking_list_widget,
            id="scoring-ranking-box",
        )
        ranking_box.border_title = "Candidate Comparison"
        yield ranking_box
        yield self.scoring_empty_widget
        yield self.scoring_table
        detail_box = Container(
            self.scoring_detail_header_widget,
            self.scoring_detail_ruler_widget,
            self.scoring_detail_target_widget,
            self.scoring_detail_alignment_widget,
            self.scoring_detail_offtarget_widget,
            self.scoring_detail_pam_mismatch_widget,
            self.scoring_detail_scores_widget,
            id="scoring-detail-box",
        )
        detail_box.border_title = "Selected Candidate Comparison"
        yield detail_box

    def _enable_select_events(self) -> None:
        """Enable interactive Select.Changed handling after initial mount settles."""
        self._select_events_ready = True

    def on_mount(self) -> None:
        """Add columns to the scoring DataTable and sync controls once mounted."""
        self.ensure_columns()
        self._sync_controls_to_ui()
        if self._records:
            self._populate_scoring_table()
        self.call_later(self._enable_select_events)

    def on_select_changed(self, event: Select.Changed) -> None:
        """Handle interactive filter and sort selection changes."""
        if not self._select_events_ready:
            return
        if event.value != event.select.value:
            return
        select_id = event.select.id
        if select_id == "scoring-filter-risk":
            val = event.value
            self._filter_risk = None if val in (None, Select.NULL, "all") else str(val)
            self._refresh_view()
        elif select_id == "scoring-filter-mismatch":
            val = event.value
            if val == "__range__":
                return
            if val in (None, Select.NULL, "all"):
                self._filter_mismatch = None
            elif val == "__missing__":
                self._filter_mismatch = "__missing__"
            elif isinstance(val, str) and val.startswith("exact:"):
                self._filter_mismatch = int(val.split(":", 1)[1])
            self._filter_min_mismatches = None
            self._filter_max_mismatches = None
            self._refresh_view()
        elif select_id == "scoring-sort-select":
            val = event.value
            if isinstance(val, str) and val in CANDIDATE_SORT_OPTIONS:
                self._sort_by = val
                self._refresh_view()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle Reset Filters button click."""
        if event.button.id == "scoring-reset-filters":
            self.reset_filters()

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
        self.scoring_detail_ruler_widget.update("[b]Position  :[/b] --")
        self.scoring_detail_target_widget.update("[b]Guide DNA :[/b] Not provided")
        self.scoring_detail_alignment_widget.update("[b]Alignment :[/b] --")
        self.scoring_detail_offtarget_widget.update("[b]Target DNA:[/b] --")
        self.scoring_detail_pam_mismatch_widget.update(
            "[b]Mismatch & PAM:[/b] Mismatches: -- | PAM: --"
        )
        self.scoring_detail_scores_widget.update(
            "[b]Calculated Scores:[/b] Not available"
        )

    def _update_ranking_display(
        self,
        records: list[dict],
        *,
        failed: bool = False,
        status: str | None = None,
    ) -> None:
        """Render a clean candidate comparison view with guide/target alignment and mismatch details."""
        if not records:
            self.scoring_ranking_header_widget.update(
                "[b]Ranked Off-Target Candidates:[/b] None available"
            )
            if failed:
                self.scoring_ranking_list_widget.update(
                    "Ranking unavailable because processing or scoring failed."
                )
            elif status == "incomplete":
                self.scoring_ranking_list_widget.update(
                    "No ranked candidates available because processing ended with incomplete results."
                )
            elif status == "completed":
                self.scoring_ranking_list_widget.update(
                    "No off-target candidates were found in this completed scan."
                )
            else:
                self.scoring_ranking_list_widget.update(
                    "Ranked candidates will appear here once scoring results are produced."
                )
            return

        scored_count = sum(1 for item in records if _extract_primary_score(item)[0] is not None)
        max_shown = 8
        shown = min(len(records), max_shown)
        sort_note = (
            "highest score first"
            if self._sort_by == "highest_risk"
            else CANDIDATE_SORT_OPTIONS[self._sort_by].lower()
        )
        if scored_count == len(records):
            prefix = "Top" if self._sort_by == "highest_risk" else "Showing"
            header_note = f"{prefix} {shown} of {len(records)} ({sort_note})"
        elif scored_count > 0:
            prefix = "Top" if self._sort_by == "highest_risk" else "Showing"
            header_note = (
                f"{prefix} {shown} of {len(records)} ({scored_count} scored, "
                f"{len(records) - scored_count} unranked; {sort_note})"
            )
        else:
            fallback_note = (
                "ordered by mismatch count"
                if self._sort_by == "highest_risk"
                else sort_note
            )
            header_note = f"{len(records)} candidate(s) (scores unavailable — {fallback_note})"
        self.scoring_ranking_header_widget.update(
            f"[b]Ranked Off-Target Candidates:[/b] {header_note}"
        )

        parts: list[str | tuple[str, str] | Content] = []
        for idx, item in enumerate(records[:max_shown]):
            if idx > 0:
                parts.append("\n\n")
            rank_val = item.get("_display_rank")
            rank_label = f"#{rank_val}" if rank_val is not None else "Unranked"
            site_label = str(item.get("record_id") or f"Site {idx + 1}")
            score_val, score_kind = _extract_primary_score(item)
            if score_val is not None:
                score_str = (
                    f"{score_val:.4f}"
                    if score_kind == "Severity"
                    else f"{score_val:.4f} ({score_kind})"
                )
            else:
                score_str = "Not available"

            mm_count = _extract_mismatch_count(item)
            mm_str = str(mm_count) if mm_count is not None else "Not available"
            pam_str = _format_pam_display(item, include_score=False)
            risk_cls = _extract_risk_classification(item)

            _, guide_line, match_line, target_line, analysis = _build_sequence_comparison_lines(
                item.get("target_sequence"),
                item.get("off_target_sequence"),
                mismatch_positions=item.get("mismatch_positions"),
                prefix_indent="   ",
            )

            parts.append((f"{rank_label} ", "bold cyan" if rank_val is not None else "bold yellow"))
            parts.append((site_label, "bold"))
            parts.append(f" | Score: {score_str}")
            if risk_cls is not None:
                parts.append(" | Risk: ")
                parts.append((risk_cls, _risk_badge_style(risk_cls)))
            parts.append(f" | Mismatches: {mm_str} | PAM: {pam_str}")
            parts.append("\n")
            parts.append(guide_line)
            parts.append("\n")
            parts.append(match_line)
            parts.append("\n")
            parts.append(target_line)

            diff_tokens = _format_base_diff_tokens(analysis)
            mm_indices = analysis["mismatch_indices"]
            diff_parts: list[str] = []
            if mm_indices:
                pos_0 = ", ".join(str(p) for p in mm_indices)
                pos_1 = ", ".join(str(p + 1) for p in mm_indices)
                diff_parts.append(f"pos: [{pos_0}] | 1-based: [{pos_1}]")
                if diff_tokens:
                    diff_parts.append(", ".join(diff_tokens))
            elif mm_count == 0:
                diff_parts.append("Exact match (0 mismatches)")
            elif mm_count is not None and mm_count > 0:
                diff_parts.append("Positions not provided")
            else:
                diff_parts.append("Position details unavailable")

            if analysis["length_differs"]:
                g_len = len(analysis["guide_seq"])
                t_len = len(analysis["target_seq"])
                diff_parts.append(f"Length diff: Guide {g_len} nt vs Target {t_len} nt")

            parts.append("\n")
            parts.append(("   Diffs     : ", "bold dim"))
            parts.append(" | ".join(diff_parts))

        if len(records) > max_shown:
            parts.append(
                (f"\n... +{len(records) - max_shown} more candidate(s) in the table below", "dim")
            )
        self.scoring_ranking_list_widget.update(Content.assemble(*parts))

    def show_scoring_detail(self, index: int) -> None:
        """Render organized rank, sequence comparison, mismatch, PAM, and scoring details for ``index``."""
        if not (0 <= index < len(self._records)):
            self.clear_detail_view()
            return

        item = self._records[index]
        mismatch_count = _extract_mismatch_count(item)
        pam_display = _format_pam_display(item, include_score=True)

        sev_raw = item.get("severity_score")
        sev_display = (
            f"{float(sev_raw):.4f}" if _is_valid_number(sev_raw) else "Not available"
        )
        primary_score, primary_label = _extract_primary_score(item)
        rank_val = item.get("_display_rank")
        total_loaded = len(self._all_records) if self._all_records else len(self._records)
        rank_prefix = f"Rank #{rank_val} of {total_loaded}" if rank_val is not None else "Unranked"

        ruler_line, guide_line, match_line, target_line, analysis = _build_sequence_comparison_lines(
            item.get("target_sequence"),
            item.get("off_target_sequence"),
            mismatch_positions=item.get("mismatch_positions"),
        )

        site_label = str(item.get("record_id") or f"Site #{index + 1}")
        coord_parts: list[str] = []
        chrom = item.get("chromosome") or item.get("chrom")
        if item.get("start") is not None and item.get("end") is not None:
            span = f"{item['start']}..{item['end']}"
            if chrom is not None and str(chrom).strip():
                coord_parts.append(f"{str(chrom).strip()}:{span}")
            else:
                coord_parts.append(span)
        if item.get("strand") is not None and str(item["strand"]).strip():
            coord_parts.append(f"strand {str(item['strand']).strip()}")
        coord_suffix = f" ({', '.join(coord_parts)})" if coord_parts else ""

        header_score_text = (
            f"Severity Score: {sev_display}"
            if _is_valid_number(sev_raw) or primary_score is None
            else f"{primary_label} Score: {primary_score:.4f}"
        )
        risk_cls = _extract_risk_classification(item)
        header_parts: list[str | tuple[str, str]] = [
            ("Selected Scored Site: ", "bold"),
            f"{rank_prefix} | {site_label}{coord_suffix} | {header_score_text}",
        ]
        if risk_cls is not None:
            header_parts.append(" | Risk: ")
            header_parts.append((risk_cls, _risk_badge_style(risk_cls)))
        self.scoring_detail_header_widget.update(Content.assemble(*header_parts))

        self.scoring_detail_ruler_widget.update(ruler_line)
        self.scoring_detail_target_widget.update(guide_line)
        self.scoring_detail_alignment_widget.update(match_line)
        self.scoring_detail_offtarget_widget.update(target_line)

        mm_detail = _format_mismatch_detail_text(mismatch_count, analysis)
        self.scoring_detail_pam_mismatch_widget.update(
            _bold_label("Mismatch & PAM: ", f"{mm_detail} | PAM: {pam_display}")
        )

        score_parts: list[str | tuple[str, str]] = [
            ("Calculated Scores: ", "bold"),
            f"Severity: {sev_display}",
        ]
        for key, label in (
            ("cfd_score", "CFD"),
            ("mit_score", "MIT"),
            ("off_target_score", "Off-Target Score"),
            ("score", "Score"),
            ("risk_score", "Risk Score"),
            ("composite_score", "Composite"),
            ("total_score", "Total"),
        ):
            val = item.get(key)
            if _is_valid_number(val):
                score_parts.append(f" | {label}: {float(val):.4f}")
        shown_risk_labels: set[str] = set()
        for key, label in (
            ("severity_classification", "Classification"),
            ("risk_level", "Risk"),
            ("risk_classification", "Classification"),
            ("classification", "Classification"),
            ("risk_category", "Risk Category"),
            ("risk", "Risk"),
        ):
            val = item.get(key)
            if (
                val is not None
                and not isinstance(val, (bool, dict, list, tuple, set))
                and str(val).strip()
            ):
                if label in shown_risk_labels:
                    continue
                shown_risk_labels.add(label)
                val_text = str(val).strip()
                score_parts.append(f" | {label}: ")
                score_parts.append((val_text, _risk_badge_style(val_text)))

        self.scoring_detail_scores_widget.update(Content.assemble(*score_parts))

    def _populate_scoring_table(self) -> None:
        """Populate the scoring DataTable rows from ``self._records`` when mounted."""
        if not _has_active_app(self.scoring_table):
            return
        self.ensure_columns()
        self.scoring_table.clear()
        for item in self._records:
            analysis = _analyze_sequence_alignment(
                item.get("target_sequence"),
                item.get("off_target_sequence"),
                mismatch_positions=item.get("mismatch_positions"),
            )
            guide_seq = analysis["guide_seq"]
            offtarget_seq = analysis["target_seq"]
            has_both = analysis["has_both"]
            overlap_len = analysis["overlap_len"] if has_both else None
            match_indices = analysis["match_indices"] if has_both else None

            if guide_seq is not None:
                formatted_guide: Content | str = _format_highlighted_sequence(
                    guide_seq,
                    analysis["guide_mismatch_set"],
                    match_indices=match_indices,
                    overlap_len=overlap_len,
                )
            else:
                formatted_guide = Content.styled("Not provided", "dim")

            if offtarget_seq is not None:
                formatted_offtarget: Content | str = _format_highlighted_sequence(
                    offtarget_seq,
                    analysis["target_mismatch_set"],
                    match_indices=match_indices,
                    overlap_len=overlap_len,
                )
            else:
                formatted_offtarget = Content.styled("Not available", "dim")

            pam_display = _format_pam_display(item, include_score=False)

            sev_raw = item.get("severity_score")
            primary_score, primary_label = _extract_primary_score(item)
            if _is_valid_number(sev_raw):
                score_display = f"{float(sev_raw):.4f}"
            elif primary_score is not None:
                score_display = f"{primary_score:.4f} ({primary_label})"
            else:
                score_display = "Not available"

            mm_count = _extract_mismatch_count(item)
            mm_display = str(mm_count) if mm_count is not None else "Not available"

            self.scoring_table.add_row(
                formatted_guide,
                formatted_offtarget,
                mm_display,
                pam_display,
                score_display,
            )
        if self.scoring_table.row_count > 0:
            self.scoring_table.move_cursor(row=0)

    def _has_active_filters(self) -> bool:
        """Return True when any candidate filter is currently active."""
        return (
            self._filter_risk is not None
            or self._filter_mismatch is not None
            or self._filter_min_mismatches is not None
            or self._filter_max_mismatches is not None
        )

    def _describe_active_filters(self) -> tuple[str, str]:
        """Return human-readable (risk_desc, mismatch_desc) for active filters."""
        if self._filter_risk is None:
            risk_desc = "All"
        elif self._filter_risk == "__unclassified__":
            risk_desc = "Unclassified"
        else:
            risk_desc = self._filter_risk

        if self._filter_mismatch == "__missing__":
            mm_desc = "Missing"
        elif self._filter_mismatch is not None:
            mm_desc = str(self._filter_mismatch)
        elif self._filter_min_mismatches is not None and self._filter_max_mismatches is not None:
            mm_desc = f"{self._filter_min_mismatches}..{self._filter_max_mismatches}"
        elif self._filter_min_mismatches is not None:
            mm_desc = f">= {self._filter_min_mismatches}"
        elif self._filter_max_mismatches is not None:
            mm_desc = f"<= {self._filter_max_mismatches}"
        else:
            mm_desc = "All"

        return risk_desc, mm_desc

    def _sync_controls_to_ui(self) -> None:
        """Synchronize Select dropdown options and values with current records/filters safely."""
        risk_options: list[tuple[str, str]] = [("Risk: All", "all")]
        summary = compute_candidate_summary(self._all_records)
        for risk_label, count in summary["risk_counts"].items():
            risk_options.append((f"Risk: {risk_label} ({count})", risk_label))
        if summary["risk_counts"] and summary["unclassified_candidates"] > 0:
            risk_options.append(
                (f"Risk: Unclassified ({summary['unclassified_candidates']})", "__unclassified__")
            )

        target_risk_val = "all"
        if self._filter_risk == "__unclassified__" and any(v == "__unclassified__" for _, v in risk_options):
            target_risk_val = "__unclassified__"
        elif self._filter_risk is not None:
            for _, opt_val in risk_options:
                if opt_val not in ("all", "__unclassified__") and opt_val.casefold() == self._filter_risk.casefold():
                    target_risk_val = opt_val
                    break

        mm_options: list[tuple[str, str]] = [("Mismatches: All", "all")]
        for mm, count in summary["mismatch_stats"]["by_count"].items():
            unit = "mismatch" if mm == 1 else "mismatches"
            mm_options.append((f"{mm} {unit} ({count})", f"exact:{mm}"))
        if summary["mismatch_stats"]["known_count"] > 0 and summary["mismatch_stats"]["missing_count"] > 0:
            mm_options.append(
                (f"Mismatches: Missing ({summary['mismatch_stats']['missing_count']})", "__missing__")
            )

        target_mm_val = "all"
        if self._filter_mismatch == "__missing__" and any(v == "__missing__" for _, v in mm_options):
            target_mm_val = "__missing__"
        elif isinstance(self._filter_mismatch, int):
            candidate_val = f"exact:{self._filter_mismatch}"
            if any(v == candidate_val for _, v in mm_options):
                target_mm_val = candidate_val
        elif self._filter_min_mismatches is not None or self._filter_max_mismatches is not None:
            _, mm_desc = self._describe_active_filters()
            mm_options.append((f"Mismatches: {mm_desc} (range)", "__range__"))
            target_mm_val = "__range__"

        if self.risk_filter_select.is_mounted:
            with self.risk_filter_select.prevent(Select.Changed):
                self.risk_filter_select.set_options(risk_options)
                self.risk_filter_select.value = target_risk_val

        if self.mismatch_filter_select.is_mounted:
            with self.mismatch_filter_select.prevent(Select.Changed):
                self.mismatch_filter_select.set_options(mm_options)
                self.mismatch_filter_select.value = target_mm_val

        if self.sort_select.is_mounted:
            with self.sort_select.prevent(Select.Changed):
                self.sort_select.value = self._sort_by

    def _update_summary_stats_display(self, overall: dict, filtered: dict) -> None:
        """Render readable candidate, risk category, and mismatch summary statistics."""
        risk_desc, mm_desc = self._describe_active_filters()
        sort_label = CANDIDATE_SORT_OPTIONS[self._sort_by]
        self.controls_status_widget.update(
            _bold_label(
                "Active View: ",
                f"Risk = {risk_desc} | Mismatches = {mm_desc} | Sort = {sort_label}",
            )
        )

        total_all = overall["total_candidates"]
        total_shown = filtered["total_candidates"]
        normalized_status = (
            self._last_status.strip().lower()
            if isinstance(self._last_status, str) and self._last_status.strip()
            else None
        )
        if total_all == 0:
            self.summary_totals_widget.update(
                "[b]Total Candidates:[/b] 0 | [b]Scored:[/b] 0 | [b]Score Range:[/b] Not available"
            )
            if normalized_status == "failed":
                empty_risk_msg = "Unavailable (processing failed)"
            elif normalized_status == "incomplete":
                empty_risk_msg = "Unavailable (incomplete results)"
            elif normalized_status == "completed":
                empty_risk_msg = "None (0 off-target candidates found)"
            else:
                empty_risk_msg = "None (no candidates loaded)"
            self.summary_risks_widget.update(
                _bold_label("Risk Categories: ", empty_risk_msg)
            )
            self.summary_mismatches_widget.update(
                "[b]Mismatch Stats:[/b] Not available"
            )
            return

        score_stats = overall["score_stats"]
        if score_stats["min"] is not None:
            score_range = (
                f"{score_stats['min']:.4f}–{score_stats['max']:.4f} "
                f"(Avg: {score_stats['average']:.4f})"
            )
        else:
            score_range = "Not available"

        has_filters = self._has_active_filters()
        showing_part = f" | Showing: {total_shown} of {total_all}" if has_filters else ""
        filtered_score_part = ""
        if has_filters and total_shown > 0 and filtered["score_stats"]["min"] is not None:
            f_stats = filtered["score_stats"]
            filtered_score_part = (
                f" | Filtered Score: {f_stats['min']:.4f}–{f_stats['max']:.4f}"
            )
        unscored_part = (
            f" ({overall['unscored_candidates']} unscored)"
            if overall["unscored_candidates"] > 0
            else ""
        )
        self.summary_totals_widget.update(
            _bold_label(
                "Total Candidates: ",
                f"{total_all}{showing_part} | Scored: {overall['scored_candidates']}{unscored_part} | "
                f"Score Range: {score_range}{filtered_score_part}",
            )
        )

        risk_counts = overall["risk_counts"]
        if risk_counts:
            risk_parts = [f"{label}: {cnt}" for label, cnt in risk_counts.items()]
            if overall["unclassified_candidates"] > 0:
                risk_parts.append(f"Unclassified: {overall['unclassified_candidates']}")
            risk_text = " | ".join(risk_parts)
        else:
            risk_text = "Not reported by scoring results"
        self.summary_risks_widget.update(_bold_label("Risk Categories: ", risk_text))

        mm_stats = overall["mismatch_stats"]
        if mm_stats["known_count"] > 0:
            dist = ", ".join(f"{mm} mm ({cnt})" for mm, cnt in mm_stats["by_count"].items())
            mm_text = (
                f"Total: {mm_stats['total']} | Min: {mm_stats['min']} | "
                f"Max: {mm_stats['max']} | Avg: {mm_stats['average']:.2f} | "
                f"Exact (0 mm): {mm_stats['exact_match_count']} | By count: {dist}"
            )
            if mm_stats["missing_count"] > 0:
                mm_text += f" | Missing: {mm_stats['missing_count']}"
        else:
            mm_text = "Not available"
        self.summary_mismatches_widget.update(_bold_label("Mismatch Stats: ", mm_text))

    def _refresh_view(self) -> None:
        """Recompute summary statistics, apply filters/sorting, and update all panel widgets."""
        overall = compute_candidate_summary(self._all_records)
        filtered = filter_scoring_results(
            self._all_records,
            risk_classification=self._filter_risk,
            mismatch_count=self._filter_mismatch,
            min_mismatches=self._filter_min_mismatches,
            max_mismatches=self._filter_max_mismatches,
        )
        sorted_records = sort_scoring_results(filtered, sort_by=self._sort_by)
        self._records = sorted_records
        filtered_summary = compute_candidate_summary(self._records)
        self._summary_stats = overall
        self._filtered_summary_stats = filtered_summary

        self._update_summary_stats_display(overall, filtered_summary)

        normalized_status = (
            self._last_status.strip().lower()
            if isinstance(self._last_status, str) and self._last_status.strip()
            else None
        )
        err_text = (
            self._last_error_message.strip()
            if isinstance(self._last_error_message, str) and self._last_error_message.strip()
            else None
        )

        if not self._all_records:
            if _has_active_app(self.scoring_table):
                self.ensure_columns()
                self.scoring_table.clear()
            if normalized_status == "failed" or (err_text is not None and normalized_status != "incomplete"):
                detail_err = err_text or "Distributed task or scoring module failure."
                self.scoring_status_widget.update(
                    _bold_label("Scoring Status: ", f"Failed — {detail_err}")
                )
                self.scoring_error_widget.update(
                    _bold_label("Error: ", detail_err)
                )
                self.scoring_error_widget.display = True
                self.scoring_empty_widget.update(
                    f"Scoring did not succeed: {detail_err}"
                )
                self._update_ranking_display([], failed=True, status="failed")
            elif normalized_status == "incomplete":
                detail_warn = err_text or "Processing stopped before scoring results were collected."
                self.scoring_status_widget.update(
                    "[b]Scoring Status:[/b] Incomplete — no scoring results produced"
                )
                self.scoring_error_widget.update(
                    _bold_label("Incomplete Results: ", detail_warn)
                )
                self.scoring_error_widget.display = True
                self.scoring_empty_widget.update(detail_warn)
                self._update_ranking_display([], failed=False, status="incomplete")
            elif normalized_status == "completed":
                self.scoring_status_widget.update(
                    "[b]Scoring Status:[/b] Completed — 0 off-target candidates found"
                )
                self.scoring_error_widget.update("")
                self.scoring_error_widget.display = False
                self.scoring_empty_widget.update(
                    "Processing completed successfully with 0 off-target candidates found."
                )
                self._update_ranking_display([], failed=False, status="completed")
            else:
                self.scoring_status_widget.update(
                    "[b]Scoring Status:[/b] No scoring results available"
                )
                self.scoring_error_widget.update("")
                self.scoring_error_widget.display = False
                self.scoring_empty_widget.update(self._DEFAULT_EMPTY_TEXT)
                self._update_ranking_display([], failed=False, status=None)

            self.scoring_summary_widget.update(
                "[b]Scored Sites:[/b] 0 | [b]Mismatches:[/b] -- | [b]Max Severity:[/b] Not available"
            )
            self.scoring_empty_widget.display = True
            self.clear_detail_view()
            return

        # Compute pipeline status and summary from all loaded records
        mismatches = [
            mm for item in self._all_records if (mm := _extract_mismatch_count(item)) is not None
        ]
        if mismatches:
            total_mm = sum(mismatches)
            min_mm = min(mismatches)
            max_mm = max(mismatches)
            mm_summary = f"{total_mm} total ({min_mm}-{max_mm})"
        else:
            mm_summary = "Not available"

        numeric_scores = [
            score
            for item in self._all_records
            if (score := _extract_primary_score(item)[0]) is not None
        ]
        max_severity_str = (
            f"{max(numeric_scores):.4f}" if numeric_scores else "Not available"
        )

        incomplete_items = sum(
            1
            for item in self._all_records
            if _extract_primary_score(item)[0] is None
            or _format_pam_display(item) == "Unavailable"
            or _extract_mismatch_count(item) is None
        )

        filter_suffix = (
            f" ({len(self._records)} shown after filtering)"
            if self._has_active_filters()
            else ""
        )

        if normalized_status == "failed" or err_text is not None:
            banner_msg = err_text or "Partial results shown after task failure."
            if incomplete_items > 0 and "missing score, PAM, or mismatch" not in banner_msg:
                banner_msg = (
                    f"{banner_msg} ({incomplete_items} candidate(s) also missing score, PAM, or mismatch fields)"
                )
            self.scoring_status_widget.update(
                _bold_label(
                    "Scoring Status: ",
                    f"Incomplete (with errors) — {len(self._all_records)} site(s) loaded{filter_suffix}",
                )
            )
            self.scoring_error_widget.update(
                _bold_label("Warning / Error: ", banner_msg)
            )
            self.scoring_error_widget.display = True
        elif incomplete_items > 0:
            self.scoring_status_widget.update(
                _bold_label(
                    "Scoring Status: ",
                    f"Incomplete scoring results — {len(self._all_records)} site(s) loaded "
                    f"({incomplete_items} missing score, PAM, or mismatch info){filter_suffix}",
                )
            )
            self.scoring_error_widget.update(
                _bold_label(
                    "Incomplete Scoring Data: ",
                    "Some candidates are missing score, PAM, or mismatch fields.",
                )
            )
            self.scoring_error_widget.display = True
        elif normalized_status == "incomplete":
            self.scoring_status_widget.update(
                _bold_label(
                    "Scoring Status: ",
                    f"Incomplete scoring results — {len(self._all_records)} partial site(s) loaded{filter_suffix}",
                )
            )
            self.scoring_error_widget.update(
                _bold_label(
                    "Incomplete Scoring Data: ",
                    "Incomplete processing; only partial scoring results were collected.",
                )
            )
            self.scoring_error_widget.display = True
        else:
            self.scoring_status_widget.update(
                _bold_label(
                    "Scoring Status: ",
                    f"{len(self._all_records)} site(s) scored and ranked{filter_suffix}",
                )
            )
            self.scoring_error_widget.update("")
            self.scoring_error_widget.display = False

        shown_suffix = f" ({len(self._records)} shown)" if self._has_active_filters() else ""
        self.scoring_summary_widget.update(
            _bold_label(
                "Scored Sites: ",
                f"{len(self._all_records)}{shown_suffix} | Mismatches: {mm_summary} | Max Severity: {max_severity_str}",
            )
        )

        if not self._records:
            if _has_active_app(self.scoring_table):
                self.ensure_columns()
                self.scoring_table.clear()
            risk_desc, mm_desc = self._describe_active_filters()
            self.scoring_empty_widget.update(
                f"No candidates match the active filter (Risk: {risk_desc}, Mismatches: {mm_desc}). "
                f"Showing 0 of {len(self._all_records)} loaded candidate(s). Reset filters to view all results."
            )
            self.scoring_empty_widget.display = True
            self.scoring_ranking_header_widget.update(
                "[b]Ranked Off-Target Candidates:[/b] 0 matching current filter"
            )
            self.scoring_ranking_list_widget.update(
                "No candidates match the active filter. Adjust or reset filters to view candidates."
            )
            self.clear_detail_view()
            return

        self.scoring_empty_widget.display = False
        self._update_ranking_display(self._records, failed=False)
        self._populate_scoring_table()
        self.show_scoring_detail(0)

    def set_filters(
        self,
        *,
        risk_classification: str | None = None,
        mismatch_count: int | str | None = None,
        min_mismatches: int | None = None,
        max_mismatches: int | None = None,
    ) -> list[dict]:
        """Apply candidate risk and mismatch filters and refresh the panel."""
        # Validate inputs using filter_scoring_results before mutating state
        filter_scoring_results(
            [],
            risk_classification=risk_classification,
            mismatch_count=mismatch_count,
            min_mismatches=min_mismatches,
            max_mismatches=max_mismatches,
        )

        if risk_classification is None or not str(risk_classification).strip() or str(risk_classification).strip().casefold() == "all":
            self._filter_risk = None
        else:
            self._filter_risk = str(risk_classification).strip()

        if mismatch_count is None:
            self._filter_mismatch = None
        elif isinstance(mismatch_count, str):
            mm_s = mismatch_count.strip()
            self._filter_mismatch = None if (not mm_s or mm_s.casefold() == "all") else mm_s
        else:
            self._filter_mismatch = mismatch_count

        self._filter_min_mismatches = min_mismatches
        self._filter_max_mismatches = max_mismatches
        self._sync_controls_to_ui()
        self._refresh_view()
        return [dict(r) for r in self._records]

    def reset_filters(self) -> list[dict]:
        """Clear all active candidate filters while keeping loaded results and sort order."""
        self._filter_risk = None
        self._filter_mismatch = None
        self._filter_min_mismatches = None
        self._filter_max_mismatches = None
        self._sync_controls_to_ui()
        self._refresh_view()
        return [dict(r) for r in self._records]

    def set_sort(self, sort_by: str) -> list[dict]:
        """Set candidate display sort order and refresh the panel."""
        if not isinstance(sort_by, str) or sort_by not in CANDIDATE_SORT_OPTIONS:
            raise ValueError(
                f"Unsupported sort option: {sort_by!r}. "
                f"Supported options: {', '.join(CANDIDATE_SORT_OPTIONS.keys())}"
            )
        self._sort_by = sort_by
        self._sync_controls_to_ui()
        self._refresh_view()
        return [dict(r) for r in self._records]

    def update_scoring(
        self,
        results: list[dict],
        *,
        status: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """Populate ranked scoring summary, controls, DataTable, and detail box."""
        self._all_records = rank_scoring_results(results)
        self._last_status = status
        self._last_error_message = error_message

        if not self._all_records:
            self._filter_risk = None
            self._filter_mismatch = None
            self._filter_min_mismatches = None
            self._filter_max_mismatches = None
        else:
            available_risks = {r.casefold() for r in get_available_risk_classifications(self._all_records)}
            has_unclassified = any(_extract_risk_classification(item) is None for item in self._all_records)
            if self._filter_risk == "__unclassified__":
                if not (available_risks and has_unclassified):
                    self._filter_risk = None
            elif self._filter_risk is not None and self._filter_risk.casefold() not in available_risks:
                self._filter_risk = None

            available_mms = set(get_available_mismatch_counts(self._all_records))
            has_missing_mm = any(_extract_mismatch_count(item) is None for item in self._all_records)
            if self._filter_mismatch == "__missing__":
                if not (available_mms and has_missing_mm):
                    self._filter_mismatch = None
            elif isinstance(self._filter_mismatch, int) and self._filter_mismatch not in available_mms:
                self._filter_mismatch = None

        self._sync_controls_to_ui()
        self._refresh_view()

    def query_one(self, selector, *args, **kwargs):
        """Query for a child widget with fallback for unmounted tests."""
        try:
            return super().query_one(selector, *args, **kwargs)
        except Exception:
            mapping = {
                "#scoring-status": self.scoring_status_widget,
                "#scoring-error-banner": self.scoring_error_widget,
                "#scoring-summary": self.scoring_summary_widget,
                "#scoring-summary-totals": self.summary_totals_widget,
                "#scoring-summary-risks": self.summary_risks_widget,
                "#scoring-summary-mismatches": self.summary_mismatches_widget,
                "#scoring-controls-status": self.controls_status_widget,
                "#scoring-filter-risk": self.risk_filter_select,
                "#scoring-filter-mismatch": self.mismatch_filter_select,
                "#scoring-sort-select": self.sort_select,
                "#scoring-reset-filters": self.reset_filters_button,
                "#scoring-ranking-header": self.scoring_ranking_header_widget,
                "#scoring-ranking-list": self.scoring_ranking_list_widget,
                "#scoring-empty-state": self.scoring_empty_widget,
                "#scoring-results-table": self.scoring_table,
                "#scoring-detail-header": self.scoring_detail_header_widget,
                "#scoring-detail-ruler": self.scoring_detail_ruler_widget,
                "#scoring-detail-target": self.scoring_detail_target_widget,
                "#scoring-detail-alignment": self.scoring_detail_alignment_widget,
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
        "Incomplete",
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
        "Incomplete",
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

    .error-banner {
        color: $error;
        text-style: bold;
        margin-top: 0;
        margin-bottom: 1;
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
    #scoring-summary-stats-box,
    #scoring-controls-box,
    #scoring-ranking-box,
    #scoring-detail-box {
        width: 100%;
        height: auto;
        border: tall $primary-background-lighten-2;
        background: $surface;
        padding: 0 1;
        margin-top: 1;
    }

    #scoring-filter-row,
    #scoring-sort-row {
        width: 100%;
        height: auto;
        margin-top: 0;
    }

    #scoring-filter-risk,
    #scoring-filter-mismatch,
    #scoring-sort-select {
        width: 1fr;
    }

    #scoring-reset-filters {
        width: auto;
        min-width: 15;
        margin-left: 1;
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
        self.distributed_error_message: str | None = None
        self.processing_error_message: str | None = None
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
            if selector in (
                "#scan-status",
                "#status-project",
                "#status-genome",
                "#status-cpu-engine",
                "#status-gpu-engine",
                "#status-gpu-memory",
            ) and hasattr(self, "project_status_panel"):
                return self.project_status_panel.query_one(selector, *args, **kwargs)
            if selector in (
                "#alignment-progress",
                "#label-progress",
                "#status-genome-batch",
                "#status-sequences-scanned",
                "#status-targets-identified",
                "#processing-status-message",
                "#processing-error-message",
            ) and hasattr(self, "processing_info_panel"):
                return self.processing_info_panel.query_one(selector, *args, **kwargs)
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
                "#distributed-error-message",
            ) and hasattr(self, "distributed_status_panel"):
                return self.distributed_status_panel.query_one(selector, *args, **kwargs)
            if selector in (
                "#status-mismatch-counts",
                "#status-alignment-results",
                "#results-placeholder",
                "#alignment-results-table",
                "#alignment-detail-header",
                "#alignment-ruler-line",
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
                "#scoring-error-banner",
                "#scoring-summary",
                "#scoring-summary-totals",
                "#scoring-summary-risks",
                "#scoring-summary-mismatches",
                "#scoring-controls-status",
                "#scoring-filter-risk",
                "#scoring-filter-mismatch",
                "#scoring-sort-select",
                "#scoring-reset-filters",
                "#scoring-ranking-header",
                "#scoring-ranking-list",
                "#scoring-empty-state",
                "#scoring-results-table",
                "#scoring-detail-header",
                "#scoring-detail-ruler",
                "#scoring-detail-target",
                "#scoring-detail-alignment",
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
        gpu_engine_summary = (
            f"Available ({display_device})"
            if status == "Available" and display_device
            else status
        )
        self.project_status_panel.update_gpu_engine(gpu_engine_summary)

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
        if status == "Available":
            self.project_status_panel.update_gpu_memory_summary(f"{used_str} / {total_str} used")
        else:
            self.project_status_panel.update_gpu_memory_summary("Unavailable")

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

    def update_scan_status(self, status: str, message: str | None = None) -> None:
        """Update the scan status component and processing status display.

        Accepts only supported statuses:
        - Not started
        - Ready
        - Scanning
        - Completed
        - Incomplete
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

        msg_text = message.strip() if isinstance(message, str) and message.strip() else None
        if status == "Failed":
            err = msg_text or "Processing failed; check distributed task or scoring error details."
            self.processing_error_message = err
            self.processing_info_panel.update_processing_info(
                status_message=f"Failed — {err}",
                error_message=err,
            )
        elif status == "Incomplete":
            warn = msg_text or "Processing finished with incomplete results."
            self.processing_error_message = warn
            self.processing_info_panel.update_processing_info(
                status_message=f"Incomplete — {warn}",
                error_message=warn,
            )
        elif status == "Completed":
            self.processing_error_message = None
            self.processing_info_panel.update_processing_info(
                status_message=msg_text or "Completed successfully",
                error_message="",
            )
        elif status == "Scanning":
            self.processing_error_message = None
            self.processing_info_panel.update_processing_info(
                status_message=msg_text or "Scanning sequences...",
                error_message="",
            )
        elif status == "Ready":
            self.processing_error_message = None
            self.processing_info_panel.update_processing_info(
                status_message=msg_text or "Ready to start",
                error_message="",
            )
        else:
            self.processing_error_message = None
            self.processing_info_panel.update_processing_info(
                status_message=msg_text or "Not started",
                error_message="",
            )

    def update_processing_status(
        self,
        *,
        status: str | None = None,
        message: str | None = None,
        error_message: str | None = None,
        genome_batch: str | None = None,
        sequences_scanned: int | None = None,
        targets_identified: int | None = None,
    ) -> None:
        """Update processing metadata, status messages, and error/warning banners."""
        if status is not None:
            self.update_scan_status(status, message=message)

        if error_message is not None:
            self.processing_error_message = (
                error_message.strip() if error_message.strip() else None
            )

        if genome_batch is not None:
            self.project_status_panel.update_genome_file(genome_batch)

        self.processing_info_panel.update_processing_info(
            status_message=message if status is None else None,
            error_message=error_message,
            genome_batch=genome_batch,
            sequences_scanned=sequences_scanned,
            targets_identified=targets_identified,
        )

    def update_alignment_results(
        self,
        results: list[dict],
        target_sequence: str | None = None,
        *,
        empty_message: str | None = None,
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
        # Validate all rows up-front before touching the table
        for idx, row in enumerate(results):
            missing = _REQUIRED_RESULT_FIELDS - row.keys()
            if missing:
                raise ValueError(
                    f"Result at index {idx} is missing required fields: "
                    f"{', '.join(sorted(missing))}"
                )

        self.results_panel.set_alignment_records(
            results,
            target_sequence=target_sequence,
            empty_message=empty_message,
        )
        self.results_panel._populate_alignment_table()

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

    def _resolve_distributed_state_and_error(
        self,
        *,
        state: str,
        completed_tasks: int | None,
        pending_tasks: int | None,
        running_tasks: int | None,
        failed_tasks: int | None,
        total_tasks: int | None,
        message: str | None,
        error_message: str | None,
        dask_available: bool | None = None,
        scheduler_available: bool | None = None,
        active_workers: int | None = None,
    ) -> tuple[str, str | None, str | None]:
        """Determine honest distributed state, message, and error banner without masking failures."""
        msg_clean = str(message).strip() if message is not None and str(message).strip() else None
        err_clean = (
            str(error_message).strip()
            if error_message is not None and str(error_message).strip()
            else None
        )

        effective_state = state
        has_failures = failed_tasks is not None and failed_tasks > 0
        has_incomplete_counts = (
            state == "Completed"
            and total_tasks is not None
            and total_tasks > 0
            and completed_tasks is not None
            and completed_tasks < total_tasks
        )
        has_pending_at_end = (
            state == "Completed"
            and pending_tasks is not None
            and pending_tasks > 0
        )
        workers_unavailable_active = (
            scheduler_available is True
            and active_workers == 0
            and (
                state in ("Running", "Incomplete", "Failed")
                or (pending_tasks is not None and pending_tasks > 0)
                or (
                    state == "Completed"
                    and total_tasks is not None
                    and total_tasks > 0
                    and (completed_tasks or 0) == 0
                )
            )
        )

        if has_failures:
            if state == "Completed":
                effective_state = "Incomplete" if (completed_tasks or 0) > 0 else "Failed"
            if err_clean is None:
                if (completed_tasks or 0) > 0:
                    err_clean = (
                        msg_clean
                        or f"{failed_tasks} distributed task(s) failed ({completed_tasks} completed); results may be incomplete."
                    )
                else:
                    err_clean = msg_clean or f"{failed_tasks} distributed task(s) failed."
        elif state == "Completed" and err_clean is not None:
            effective_state = "Incomplete" if (completed_tasks or 0) > 0 else "Failed"
        elif has_incomplete_counts or has_pending_at_end:
            effective_state = "Incomplete"
            if err_clean is None:
                if total_tasks is not None and completed_tasks is not None:
                    err_clean = (
                        msg_clean
                        or f"Incomplete processing: {completed_tasks}/{total_tasks} task(s) completed."
                    )
                else:
                    err_clean = msg_clean or "Incomplete processing: pending tasks remain."
        elif workers_unavailable_active:
            if state == "Completed":
                effective_state = "Failed"
            if err_clean is None:
                err_clean = (
                    msg_clean
                    or "No active Dask workers available; distributed tasks cannot execute."
                )
        elif state == "Failed":
            if err_clean is None:
                err_clean = msg_clean or "Distributed task execution failed."
        elif state == "Incomplete":
            if err_clean is None:
                err_clean = msg_clean or "Distributed processing incomplete; partial results may exist."

        if (
            err_clean is None
            and dask_available is not False
            and scheduler_available is True
            and active_workers == 0
            and state == "Running"
        ):
            err_clean = "No active Dask workers available; waiting for workers."

        resolved_message = msg_clean if msg_clean is not None else err_clean
        return effective_state, resolved_message, err_clean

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
            - error / error_message : str | None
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

        running_tasks = status.get("running_tasks")
        pending_tasks = status.get("pending_tasks")
        completed_tasks = status.get("completed_tasks")
        failed_tasks = status.get("failed_tasks")
        total_tasks = status.get("total_tasks")

        tasks_text, pending_text, resolved_progress, progress_text = (
            self._format_distributed_task_and_progress(
                running_tasks=running_tasks,
                pending_tasks=pending_tasks,
                completed_tasks=completed_tasks,
                failed_tasks=failed_tasks,
                total_tasks=total_tasks,
                progress=status.get("progress"),
            )
        )

        scheduler_address = status.get("scheduler_address")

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

        effective_state, resolved_message, error_banner = self._resolve_distributed_state_and_error(
            state=state,
            completed_tasks=completed_tasks,
            pending_tasks=pending_tasks,
            running_tasks=running_tasks,
            failed_tasks=failed_tasks,
            total_tasks=total_tasks,
            message=status.get("message"),
            error_message=status.get("error_message") or status.get("error"),
            dask_available=dask_available,
            scheduler_available=scheduler_available,
            active_workers=active_workers_count,
        )

        if resolved_message is not None:
            details_text = resolved_message
        elif not dask_available:
            details_text = "Dask unavailable"
        elif not scheduler_available:
            details_text = "Scheduler not connected"
        else:
            details_text = "Scheduler connected"

        self._distributed_manually_updated = True
        self.dask_available = dask_available
        self.scheduler_available = scheduler_available
        self.distributed_state = effective_state
        self.active_worker_count = active_workers_count
        self.worker_availability = worker_availability
        self.distributed_progress = resolved_progress
        self.distributed_error_message = error_banner

        self.distributed_status_panel.update_status(
            dask_status=dask_text,
            scheduler_status=scheduler_text,
            worker_availability=worker_availability,
            active_workers_count=active_workers_str,
            workers_display=workers_text,
            worker_details=worker_details_text,
            processing_state=effective_state,
            tasks_display=tasks_text,
            pending_tasks_display=pending_text,
            progress_value=resolved_progress,
            progress_display=progress_text,
            details=details_text,
            error_message=error_banner,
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
        error_message: str | None = None,
    ) -> None:
        """Incrementally update distributed sequence processing progress and task counts.

        Preserves existing Dask/scheduler/worker state while advancing progress.
        Handles missing progress values safely by displaying 'Not available'.
        Flags task failures or incomplete counts rather than showing misleading completion.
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

        effective_state, resolved_message, error_banner = self._resolve_distributed_state_and_error(
            state=target_state,
            completed_tasks=completed_tasks,
            pending_tasks=pending_tasks,
            running_tasks=running_tasks,
            failed_tasks=failed_tasks,
            total_tasks=total_tasks,
            message=message,
            error_message=error_message,
            dask_available=self.dask_available,
            scheduler_available=self.scheduler_available,
            active_workers=self.active_worker_count,
        )

        self._distributed_manually_updated = True
        self.distributed_state = effective_state
        self.distributed_progress = resolved_progress
        self.distributed_error_message = error_banner

        self.distributed_status_panel.update_progress_only(
            processing_state=effective_state,
            tasks_display=tasks_text,
            pending_tasks_display=pending_text,
            progress_value=resolved_progress,
            progress_display=progress_text,
            details=resolved_message,
            error_message=error_banner,
        )

    def update_scoring_results(
        self,
        results: list[dict],
        *,
        status: str | None = None,
        error_message: str | None = None,
        allow_incomplete: bool = False,
    ) -> None:
        """Populate Biological Scoring & Off-Target Ranking from scoring module output.

        Each dict in strict mode (``allow_incomplete=False``) must contain:
            - target_sequence     : str — target CRISPR sequence
            - off_target_sequence : str — candidate off-target sequence
            - mismatch_count      : int — number of mismatches (>= 0)
            - pam_info            : str | None — PAM sequence or classification (e.g. 'NGG')
            - severity_score      : int | float | None — calculated severity score (>= 0)

        When ``allow_incomplete=True``, missing scoring keys are handled safely
        without fabricating scores, and incomplete status is surfaced clearly.

        Optional scoring fields (displayed verbatim only when supplied):
            - rank, cfd_score, mit_score, off_target_score, score,
              severity_classification, risk_level, mismatch_positions,
              record_id, pam_sequence, pam_type, pam_valid, pam_score,
              start, end, strand

        Passing an empty list clears the scoring table and restores the empty state
        (or displays failure/incomplete/0-match status when ``status``/``error_message`` is supplied).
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

            if allow_incomplete:
                normalized = _normalize_scoring_item(item)
                target_seq = normalized.get("target_sequence")
                offtarget_seq = normalized.get("off_target_sequence")
                mismatch_count = normalized.get("mismatch_count")
                pam_info = normalized.get("pam_info")
                severity_score = normalized.get("severity_score")
            else:
                missing = _REQUIRED_SCORING_FIELDS - item.keys()
                if missing:
                    raise ValueError(
                        f"Scoring result at index {idx} is missing required fields: "
                        f"{', '.join(sorted(missing))}"
                    )
                normalized = dict(item)
                target_seq = normalized["target_sequence"]
                offtarget_seq = normalized["off_target_sequence"]
                mismatch_count = normalized["mismatch_count"]
                pam_info = normalized["pam_info"]
                severity_score = normalized["severity_score"]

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
            validated.append(normalized)

        ranked = rank_scoring_results(validated)
        self.scoring_results = ranked
        self.scoring_results_panel.update_scoring(
            ranked,
            status=status,
            error_message=error_message,
        )

    @staticmethod
    def _normalize_pipeline_alignment_row(
        row: dict,
        target_seq: str | None = None,
    ) -> dict | None:
        """Normalize a pipeline alignment or scored-coordinate dict for ResultsPanel."""
        if not isinstance(row, dict):
            return None
        record_id = _first_non_empty_text(
            row, ("record_id", "seq_id", "sequence_id", "id", "chromosome", "chrom")
        )
        start = row.get("start")
        end = row.get("end")
        seq = _first_non_empty_text(
            row,
            (
                "matched_sequence",
                "off_target_sequence",
                "sequence",
                "off_target",
                "aligned_sequence",
                "site_sequence",
            ),
        )
        mm_count = _extract_mismatch_count(row)
        if (
            record_id is None
            or isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or seq is None
            or mm_count is None
        ):
            return None
        normalized = {
            "record_id": record_id,
            "start": start,
            "end": end,
            "matched_sequence": seq,
            "mismatch_count": mm_count,
        }
        if isinstance(row.get("mismatch_positions"), (list, tuple)):
            normalized["mismatch_positions"] = list(row["mismatch_positions"])
        row_target = _first_non_empty_text(
            row,
            ("target_sequence", "target", "guide_sequence", "sgRNA", "query_sequence", "guide", "protospacer"),
        )
        if row_target is not None:
            normalized["target_sequence"] = row_target
        elif isinstance(target_seq, str) and target_seq.strip():
            normalized["target_sequence"] = target_seq.strip()
        return normalized

    @staticmethod
    def _prepare_pipeline_scoring_list(
        scoring_raw: object,
        alignment_raw: object,
        target_seq: str | None = None,
    ) -> list[dict] | None:
        """Extract and enrich scoring candidate dicts from pipeline outputs."""
        items: list | tuple | None = None
        if isinstance(scoring_raw, dict):
            for key in ("candidates", "results", "scoring_results", "scored_candidates"):
                nested = scoring_raw.get(key)
                if isinstance(nested, (list, tuple)):
                    items = nested
                    break
        elif isinstance(scoring_raw, (list, tuple)):
            items = scoring_raw
        elif isinstance(alignment_raw, (list, tuple)):
            scoring_hint_keys = {
                "severity_score",
                "cfd_score",
                "mit_score",
                "off_target_score",
                "score",
                "risk_score",
                "composite_score",
                "total_score",
                "pam_info",
                "pam_type",
                "pam_sequence",
                "severity_classification",
                "risk_level",
                "risk_classification",
                "classification",
                "risk_category",
                "off_target_risk",
                "risk_tier",
                "risk",
            }
            if any(
                isinstance(item, dict) and (scoring_hint_keys & item.keys())
                for item in alignment_raw
            ):
                items = alignment_raw

        if items is None:
            return None

        target_clean = (
            target_seq.strip()
            if isinstance(target_seq, str) and target_seq.strip()
            else None
        )
        target_keys = (
            "target_sequence",
            "target",
            "guide_sequence",
            "sgRNA",
            "query_sequence",
            "guide",
            "protospacer",
        )
        prepared: list[dict] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            copied = dict(entry)
            if target_clean is not None and not any(
                isinstance(copied.get(k), str) and copied[k].strip() for k in target_keys
            ):
                copied["target_sequence"] = target_clean
            prepared.append(copied)
        return prepared

    def update_pipeline_results(self, pipeline_result: dict) -> None:
        """Connect dashboard panels to actual pipeline, distributed, and scoring results.

        Handles complete success, empty candidate sets, incomplete/partial results,
        unavailable workers, and distributed task or scoring failures without
        displaying misleading success states.
        """
        if not isinstance(pipeline_result, dict):
            raise ValueError(
                f"update_pipeline_results expects a dict, got {type(pipeline_result).__name__!r}"
            )

        # Real pipeline output exits demo mode and hides any demo disclaimer banner.
        self.is_demo_mode = False
        self.results_panel.set_demo_label_visible(False)

        gpu_diag = pipeline_result.get("gpu_diagnostics")
        if isinstance(gpu_diag, dict) and _REQUIRED_DIAGNOSTICS_FIELDS.issubset(gpu_diag.keys()):
            self.update_gpu_diagnostics(gpu_diag)

        bench_res = pipeline_result.get("benchmark_results")
        if bench_res is None:
            bench_res = pipeline_result.get("benchmark")
        if isinstance(bench_res, dict) and _REQUIRED_BENCHMARK_FIELDS.issubset(bench_res.keys()):
            self.update_benchmark_results(bench_res)

        raw_status = (
            pipeline_result.get("status")
            or pipeline_result.get("state")
            or pipeline_result.get("pipeline_status")
        )
        raw_status_norm = str(raw_status).strip().lower() if raw_status is not None else ""
        error_msg = pipeline_result.get("error_message") or pipeline_result.get("error")
        if error_msg is None and pipeline_result.get("errors"):
            errs = pipeline_result["errors"]
            if isinstance(errs, (list, tuple)):
                error_msg = "; ".join(str(e).strip() for e in errs if str(e).strip())
            else:
                error_msg = str(errs)
        err_clean = str(error_msg).strip() if error_msg is not None and str(error_msg).strip() else None
        msg = pipeline_result.get("message") or pipeline_result.get("summary_message")
        msg_clean = str(msg).strip() if msg is not None and str(msg).strip() else None

        distributed_payload = pipeline_result.get("distributed_status")
        if distributed_payload is None:
            distributed_payload = pipeline_result.get("distributed")
        if distributed_payload is None:
            distributed_payload = pipeline_result.get("dask_status")

        completed_tasks = pipeline_result.get("completed_tasks")
        pending_tasks = pipeline_result.get("pending_tasks")
        running_tasks = pipeline_result.get("running_tasks")
        failed_tasks = pipeline_result.get("failed_tasks")
        total_tasks = pipeline_result.get("total_tasks")

        dist_raw_state = ""
        dist_msg_clean: str | None = None
        dist_unavailable = False
        workers_unavailable = False
        if isinstance(distributed_payload, dict):
            if completed_tasks is None:
                completed_tasks = distributed_payload.get("completed_tasks")
            if pending_tasks is None:
                pending_tasks = distributed_payload.get("pending_tasks")
            if running_tasks is None:
                running_tasks = distributed_payload.get("running_tasks")
            if failed_tasks is None:
                failed_tasks = distributed_payload.get("failed_tasks")
            if total_tasks is None:
                total_tasks = distributed_payload.get("total_tasks")
            if distributed_payload.get("state") is not None:
                dist_raw_state = str(distributed_payload.get("state")).strip().lower()
            dist_err = distributed_payload.get("error_message") or distributed_payload.get("error")
            if err_clean is None and dist_err is not None and str(dist_err).strip():
                err_clean = str(dist_err).strip()
            dist_msg = distributed_payload.get("message")
            if dist_msg is not None and str(dist_msg).strip():
                dist_msg_clean = str(dist_msg).strip()

            dist_unavailable = (
                dist_raw_state == "unavailable"
                or distributed_payload.get("dask_available") is False
                or distributed_payload.get("scheduler_available") is False
            )
            workers_val = distributed_payload.get("workers")
            if distributed_payload.get("scheduler_available") is True:
                if isinstance(workers_val, (list, tuple, dict)) and len(workers_val) == 0:
                    workers_unavailable = True
                elif isinstance(workers_val, int) and not isinstance(workers_val, bool) and workers_val == 0:
                    workers_unavailable = True

        target_seq = _first_non_empty_text(
            pipeline_result,
            ("target_sequence", "guide_sequence", "sgRNA", "query_sequence", "guide", "protospacer", "target"),
        )

        alignment_raw = None
        for akey in ("alignment_results", "alignments", "matches", "hits"):
            if akey in pipeline_result and pipeline_result[akey] is not None:
                alignment_raw = pipeline_result[akey]
                break

        scoring_raw_input = None
        for key in (
            "scoring_results",
            "scored_candidates",
            "off_target_candidates",
            "candidates",
            "ranked_candidates",
        ):
            if key in pipeline_result and pipeline_result[key] is not None:
                scoring_raw_input = pipeline_result[key]
                break

        scoring_list = self._prepare_pipeline_scoring_list(
            scoring_raw_input, alignment_raw, target_seq=target_seq
        )

        has_scoring_items = scoring_list is not None and len(scoring_list) > 0
        has_alignment_items = isinstance(alignment_raw, (list, tuple)) and len(alignment_raw) > 0
        has_failed_tasks = isinstance(failed_tasks, int) and not isinstance(failed_tasks, bool) and failed_tasks > 0
        has_completed_tasks = isinstance(completed_tasks, int) and not isinstance(completed_tasks, bool) and completed_tasks > 0
        has_incomplete_counts = (
            isinstance(total_tasks, int)
            and not isinstance(total_tasks, bool)
            and total_tasks > 0
            and isinstance(completed_tasks, int)
            and not isinstance(completed_tasks, bool)
            and completed_tasks < total_tasks
        )
        has_pending_tasks = isinstance(pending_tasks, int) and not isinstance(pending_tasks, bool) and pending_tasks > 0

        if raw_status_norm in ("failed", "error") or dist_raw_state == "failed":
            outcome = "incomplete" if (has_scoring_items and has_completed_tasks) else "failed"
        elif raw_status_norm in ("incomplete", "partial") or dist_raw_state == "incomplete":
            outcome = "incomplete"
        elif has_failed_tasks:
            outcome = "incomplete" if (has_completed_tasks or has_scoring_items) else "failed"
        elif err_clean is not None:
            outcome = "incomplete" if has_scoring_items else "failed"
        elif raw_status_norm in ("running", "scanning", "in_progress") or dist_raw_state == "running":
            outcome = "running"
        elif has_incomplete_counts or has_pending_tasks:
            outcome = "incomplete"
        elif raw_status_norm == "ready":
            outcome = "ready"
        elif raw_status_norm in ("not_started", "not started", "idle"):
            outcome = "not_started"
        elif raw_status_norm in ("completed", "complete", "success", "succeeded"):
            outcome = "completed"
        elif dist_unavailable or workers_unavailable:
            if has_scoring_items or has_completed_tasks or has_alignment_items:
                outcome = "incomplete"
            else:
                outcome = "failed"
        else:
            outcome = "completed"

        if outcome == "failed":
            scan_state = "Failed"
            if workers_unavailable and not err_clean and not msg_clean and not dist_msg_clean:
                effective_err = "No active Dask workers available; pipeline tasks could not execute."
            elif dist_unavailable and not err_clean and not msg_clean and not dist_msg_clean:
                effective_err = "Distributed scheduler or workers unavailable; no pipeline results produced."
            else:
                effective_err = err_clean or msg_clean or dist_msg_clean or "Pipeline execution failed."
            dist_state = "Failed"
        elif outcome == "incomplete":
            scan_state = "Incomplete"
            if err_clean:
                effective_err = err_clean
            elif has_failed_tasks:
                effective_err = (
                    msg_clean
                    or dist_msg_clean
                    or f"Incomplete results: {failed_tasks} task(s) failed ({completed_tasks or 0} completed)."
                )
            elif has_incomplete_counts:
                effective_err = (
                    msg_clean
                    or dist_msg_clean
                    or f"Incomplete results: {completed_tasks}/{total_tasks} task(s) completed."
                )
            elif workers_unavailable:
                effective_err = (
                    msg_clean
                    or dist_msg_clean
                    or "Incomplete results: no active Dask workers remain."
                )
            elif dist_unavailable:
                effective_err = (
                    msg_clean
                    or dist_msg_clean
                    or "Incomplete results: Dask scheduler unavailable."
                )
            else:
                effective_err = msg_clean or dist_msg_clean or "Pipeline produced incomplete results."
            dist_state = "Incomplete"
        elif outcome == "running":
            scan_state = "Scanning"
            effective_err = None
            dist_state = "Running"
        elif outcome == "ready":
            scan_state = "Ready"
            effective_err = None
            dist_state = "Idle"
        elif outcome == "not_started":
            scan_state = "Not started"
            effective_err = None
            dist_state = "Not started"
        else:
            scan_state = "Completed"
            effective_err = None
            dist_state = "Completed"

        if isinstance(distributed_payload, dict):
            dist_copy = dict(distributed_payload)
            if _REQUIRED_DISTRIBUTED_FIELDS.issubset(dist_copy.keys()):
                if effective_err and not dist_copy.get("error_message") and not dist_copy.get("error"):
                    dist_copy["error_message"] = effective_err
                if outcome in ("failed", "incomplete") and dist_copy.get("state") == "Completed":
                    dist_copy["state"] = dist_state
                self.update_distributed_status(dist_copy)
            else:
                self.update_distributed_progress(
                    completed_tasks=completed_tasks,
                    pending_tasks=pending_tasks,
                    running_tasks=running_tasks,
                    failed_tasks=failed_tasks,
                    total_tasks=total_tasks,
                    progress=distributed_payload.get("progress"),
                    state=dist_state,
                    message=msg_clean,
                    error_message=effective_err,
                )
        elif any(
            v is not None
            for v in (completed_tasks, pending_tasks, running_tasks, failed_tasks, total_tasks)
        ):
            self.update_distributed_progress(
                completed_tasks=completed_tasks,
                pending_tasks=pending_tasks,
                running_tasks=running_tasks,
                failed_tasks=failed_tasks,
                total_tasks=total_tasks,
                progress=pipeline_result.get("progress"),
                state=dist_state,
                message=msg_clean,
                error_message=effective_err,
            )

        normalized_alignments: list[dict] | None = None
        if isinstance(alignment_raw, (list, tuple)):
            normalized_alignments = [
                norm
                for r in alignment_raw
                if (norm := self._normalize_pipeline_alignment_row(r, target_seq=target_seq)) is not None
            ]
        elif scoring_list:
            derived_alignments = [
                norm
                for r in scoring_list
                if (norm := self._normalize_pipeline_alignment_row(r, target_seq=target_seq)) is not None
            ]
            if derived_alignments:
                normalized_alignments = derived_alignments

        if normalized_alignments is not None:
            empty_align_msg = None
            if not normalized_alignments:
                if outcome == "failed":
                    empty_align_msg = f"Alignment failed: {effective_err}"
                elif outcome == "incomplete":
                    empty_align_msg = effective_err
                elif outcome == "completed":
                    empty_align_msg = "Processing completed with 0 alignment matches found."
            self.update_alignment_results(
                normalized_alignments,
                target_sequence=target_seq,
                empty_message=empty_align_msg,
            )
        elif outcome == "failed" and not has_scoring_items:
            self.update_alignment_results(
                [],
                target_sequence=target_seq,
                empty_message=f"Alignment failed: {effective_err}",
            )

        if scoring_list is not None:
            self.update_scoring_results(
                scoring_list,
                status=outcome,
                error_message=effective_err,
                allow_incomplete=True,
            )
        elif outcome in ("failed", "incomplete") or (
            outcome == "completed" and isinstance(alignment_raw, (list, tuple)) and len(alignment_raw) == 0
        ):
            self.update_scoring_results(
                [],
                status=outcome,
                error_message=effective_err,
                allow_incomplete=True,
            )

        # Check whether scoring itself flagged missing fields on an otherwise completed run
        if outcome == "completed" and self.scoring_results:
            has_incomplete_scoring = any(
                _extract_primary_score(item)[0] is None
                or _format_pam_display(item) == "Unavailable"
                or _extract_mismatch_count(item) is None
                for item in self.scoring_results
            )
            if has_incomplete_scoring:
                outcome = "incomplete"
                scan_state = "Incomplete"
                effective_err = (
                    "Scoring output contains candidates missing score, PAM, or mismatch fields."
                )

        progress_val = pipeline_result.get("progress")
        if progress_val is None:
            progress_val = pipeline_result.get("percent_complete")
        if progress_val is None:
            if outcome == "completed":
                progress_val = 100
            elif self.distributed_progress is not None:
                progress_val = self.distributed_progress
            elif outcome == "failed" or (outcome in ("incomplete", "running") and self.scan_progress == 100):
                progress_val = 0
            elif outcome in ("ready", "not_started"):
                progress_val = 0

        if (
            progress_val is not None
            and not isinstance(progress_val, bool)
            and isinstance(progress_val, int)
            and 0 <= progress_val <= 100
        ):
            self.update_scan_progress(progress_val)

        genome_batch = _first_non_empty_text(
            pipeline_result, ("genome_batch", "genome_file", "fasta_path", "genome_path")
        )
        sequences_scanned = pipeline_result.get("sequences_scanned")
        if sequences_scanned is None:
            sequences_scanned = pipeline_result.get("total_sequences")
        if sequences_scanned is None:
            sequences_scanned = pipeline_result.get("records_scanned")
        targets_identified = pipeline_result.get("targets_identified")
        if targets_identified is None:
            targets_identified = pipeline_result.get("matches_found")
        if targets_identified is None:
            if scoring_list is not None:
                targets_identified = len(self.scoring_results)
            elif normalized_alignments is not None:
                targets_identified = len(normalized_alignments)
            elif outcome == "failed":
                targets_identified = 0

        engine_mode = _first_non_empty_text(pipeline_result, ("execution_mode", "engine", "backend"))
        if engine_mode is not None:
            mode_norm = engine_mode.lower()
            if "cpu" in mode_norm:
                self.project_status_panel.update_cpu_engine(f"Active ({engine_mode})")

        status_msg = msg_clean
        if status_msg is None:
            if outcome == "completed":
                if self.scoring_results:
                    status_msg = f"Completed successfully — {len(self.scoring_results)} candidate(s) processed"
                elif normalized_alignments:
                    status_msg = f"Completed successfully — {len(normalized_alignments)} alignment(s) found"
                else:
                    status_msg = "Completed — 0 off-target candidates found"
            elif outcome == "running":
                status_msg = "Pipeline running..."
            elif outcome == "ready":
                status_msg = "Ready to start"
            elif outcome == "not_started":
                status_msg = "Not started"
            else:
                status_msg = effective_err

        self.update_processing_status(
            status=scan_state,
            message=status_msg,
            error_message=effective_err if effective_err is not None else "",
            genome_batch=genome_batch,
            sequences_scanned=sequences_scanned if isinstance(sequences_scanned, int) and not isinstance(sequences_scanned, bool) else None,
            targets_identified=targets_identified if isinstance(targets_identified, int) and not isinstance(targets_identified, bool) else None,
        )

    @property
    def filtered_scoring_results(self) -> list[dict]:
        """Return a copy of the currently filtered and sorted scoring candidates."""
        return [dict(item) for item in self.scoring_results_panel._records]

    def set_candidate_filters(
        self,
        *,
        risk_classification: str | None = None,
        mismatch_count: int | str | None = None,
        min_mismatches: int | None = None,
        max_mismatches: int | None = None,
    ) -> list[dict]:
        """Filter displayed off-target candidates by actual risk classification and mismatch count."""
        return self.scoring_results_panel.set_filters(
            risk_classification=risk_classification,
            mismatch_count=mismatch_count,
            min_mismatches=min_mismatches,
            max_mismatches=max_mismatches,
        )

    def reset_candidate_filters(self) -> list[dict]:
        """Reset active candidate filters while preserving loaded scoring results."""
        return self.scoring_results_panel.reset_filters()

    def set_candidate_sort(self, sort_by: str) -> list[dict]:
        """Set candidate display sort order (e.g. 'highest_risk', 'lowest_risk')."""
        return self.scoring_results_panel.set_sort(sort_by)

    def get_candidate_summary(self, *, filtered: bool = False) -> dict:
        """Return summary statistics computed from actual pipeline scoring results."""
        records = (
            self.scoring_results_panel._records
            if filtered
            else self.scoring_results_panel._all_records
        )
        return compute_candidate_summary(records)

    def get_available_risk_classifications(self) -> list[str]:
        """Return unique actual risk classifications present in loaded scoring results."""
        return get_available_risk_classifications(self.scoring_results_panel._all_records)

    def get_available_mismatch_counts(self) -> list[int]:
        """Return sorted unique mismatch counts present in loaded scoring results."""
        return get_available_mismatch_counts(self.scoring_results_panel._all_records)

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

        if cpu_secs is not None:
            self.project_status_panel.update_cpu_engine(f"Completed ({cpu_display})")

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
