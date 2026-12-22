"""
Tests for the GeneWeaver terminal dashboard (Day 1, Day 2, Day 3, Day 4, Day 5, Day 6, Day 7, and Day 8).
"""

from __future__ import annotations

import asyncio as _asyncio

import pytest
from textual.containers import Container
from textual.widgets import Button, DataTable, Footer, Header, Label, ProgressBar, Select

from src.dashboard import (
    CANDIDATE_SORT_OPTIONS,
    DEMO_ALIGNMENT_RESULTS,
    DEMO_LABEL_TEXT,
    BenchmarkResultsPanel,
    DistributedStatusPanel,
    GeneWeaverApp,
    GpuMemoryPanel,
    GpuStatusPanel,
    ProcessingInfoPanel,
    ProjectStatusPanel,
    ResultsPanel,
    ScoringResultsPanel,
    _analyze_sequence_alignment,
    _build_alignment_match_line,
    _build_position_ruler,
    _format_highlighted_sequence,
    compute_candidate_summary,
    detect_dask_availability,
    filter_scoring_results,
    format_bytes,
    get_available_mismatch_counts,
    get_available_risk_classifications,
    rank_scoring_results,
    sort_scoring_results,
)


# =============================================================================
# Preserved Day 1 Tests
# =============================================================================


def test_import_gene_weaver_app() -> None:
    """Verify that GeneWeaverApp imports successfully."""
    from src.dashboard import GeneWeaverApp as ImportedApp

    assert ImportedApp is not None
    assert issubclass(ImportedApp, object)


def test_instantiate_gene_weaver_app() -> None:
    """Verify that GeneWeaverApp can be instantiated with correct metadata."""
    app = GeneWeaverApp()
    assert app is not None
    assert isinstance(app, GeneWeaverApp)
    assert app.TITLE == "GeneWeaver"
    assert app.SUB_TITLE == "GPU-Accelerated CRISPR Alignment Engine"


def test_instantiate_dashboard_panels() -> None:
    """Verify that each dashboard panel component can be instantiated."""
    project_panel = ProjectStatusPanel()
    assert project_panel is not None
    assert project_panel.border_title == "Project Status"

    proc_panel = ProcessingInfoPanel()
    assert proc_panel is not None
    assert proc_panel.border_title == "Processing Information"

    results_panel = ResultsPanel()
    assert results_panel is not None
    assert results_panel.border_title == "Alignment Results"


def test_dashboard_composition() -> None:
    """Verify that compose yields the required top-level widgets."""
    app = GeneWeaverApp()
    composed_widgets = list(app.compose())

    # Should contain Header, Main Container, and Footer
    widget_types = [type(w) for w in composed_widgets]
    assert Header in widget_types
    assert Footer in widget_types


# =============================================================================
# Preserved Day 2 Tests: Layout Structure, Widgets, and Identifiers
# =============================================================================


def test_application_initialization() -> None:
    """Verify application metadata and keyboard bindings on initialization."""
    app = GeneWeaverApp()
    assert app.TITLE == "GeneWeaver"
    assert app.SUB_TITLE == "GPU-Accelerated CRISPR Alignment Engine"

    # Verify standard keyboard bindings
    binding_keys = {b.key: b.action for b in app.BINDINGS}
    assert "q" in binding_keys
    assert binding_keys["q"] == "quit"
    assert "d" in binding_keys
    assert binding_keys["d"] == "toggle_dark"
    assert "h" in binding_keys
    assert binding_keys["h"] == "help"


def test_header_and_footer_availability() -> None:
    """Verify Header and Footer widgets are configured and returned by compose."""
    app = GeneWeaverApp()
    composed = list(app.compose())

    headers = [w for w in composed if isinstance(w, Header)]
    footers = [w for w in composed if isinstance(w, Footer)]

    assert len(headers) == 1, "Header widget must be yielded once"
    assert len(footers) == 1, "Footer widget must be yielded once"
    assert getattr(headers[0], "_show_clock", True) is True, "Header should enable clock display"


def test_sidebar_and_main_content_composition() -> None:
    """Verify separate container structure for sidebar and main content."""
    app = GeneWeaverApp()
    composed = list(app.compose())

    main_container = next(
        (w for w in composed if isinstance(w, Container) and w.id == "main-container"),
        None,
    )
    assert main_container is not None, "Top-level main-container must exist"

    # Inspect pending child containers of main-container
    children = main_container._pending_children
    sidebar = next((c for c in children if getattr(c, "id", None) == "sidebar"), None)
    main_content = next((c for c in children if getattr(c, "id", None) == "main-content"), None)

    assert sidebar is not None, "Sidebar container with id='sidebar' must exist"
    assert main_content is not None, "Main content container with id='main-content' must exist"

    # Check that sidebar contains ProjectStatusPanel
    sidebar_panels = [c for c in sidebar._pending_children if isinstance(c, ProjectStatusPanel)]
    assert len(sidebar_panels) == 1
    assert sidebar_panels[0].id == "project-status-panel"

    # Check that main content contains ProcessingInfoPanel and ResultsPanel
    main_panels = [c for c in main_content._pending_children]
    proc_panels = [c for c in main_panels if isinstance(c, ProcessingInfoPanel)]
    results_panels = [c for c in main_panels if isinstance(c, ResultsPanel)]
    assert len(proc_panels) == 1
    assert proc_panels[0].id == "processing-info-panel"
    assert len(results_panels) == 1
    assert results_panels[0].id == "results-panel"


def test_presence_of_progress_bar() -> None:
    """Verify that the progress bar widget exists and is initially at 0%."""
    proc_panel = ProcessingInfoPanel()
    composed = list(proc_panel.compose())

    progress_bars = [w for w in composed if isinstance(w, ProgressBar)]
    assert len(progress_bars) == 1, "ProcessingInfoPanel must contain a ProgressBar"

    pb = progress_bars[0]
    assert pb.id in ("alignment-progress", "alignment-progress-bar")
    assert pb.total == 100
    assert pb.progress == 0, "Progress bar should initially start at 0%"


def test_presence_of_genome_and_scan_status_widgets() -> None:
    """Verify that genome, scan, and engine status indicators display correct initial states."""
    project_panel = ProjectStatusPanel()
    project_widgets = {w.id: w for w in project_panel.compose() if getattr(w, "id", None)}

    # Project information
    assert "status-project" in project_widgets
    assert "Ready" in str(project_widgets["status-project"].render())

    # Genome file status
    assert "status-genome" in project_widgets
    assert "Not loaded" in str(project_widgets["status-genome"].render())

    # Scan status (supports stable 'scan-status' or legacy 'status-scan')
    scan_id = "scan-status" if "scan-status" in project_widgets else "status-scan"
    assert scan_id in project_widgets
    assert "Not started" in str(project_widgets[scan_id].render())

    # CPU engine status
    assert "status-cpu-engine" in project_widgets
    assert "Not started" in str(project_widgets["status-cpu-engine"].render())

    # GPU engine status
    assert "status-gpu-engine" in project_widgets
    assert "Not connected" in str(project_widgets["status-gpu-engine"].render())

    # GPU memory status
    assert "status-gpu-memory" in project_widgets
    assert "Not available yet" in str(project_widgets["status-gpu-memory"].render())

    # Alignment results and mismatch display
    results_panel = ResultsPanel()
    results_widgets = {w.id: w for w in results_panel.compose() if getattr(w, "id", None)}

    assert "status-alignment-results" in results_widgets
    assert "No results available" in str(results_widgets["status-alignment-results"].render())

    assert "status-mismatch-counts" in results_widgets
    assert "None recorded" in str(results_widgets["status-mismatch-counts"].render())


def test_dashboard_widgets_unique_ids() -> None:
    """Verify all dashboard widgets have unique, non-colliding IDs."""
    app = GeneWeaverApp()
    top_level = list(app.compose())

    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        # Traverse pending children
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        # If widget has compose method and is a custom panel, collect composed widgets
        if isinstance(widget, (ProjectStatusPanel, ProcessingInfoPanel, ResultsPanel)):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for w in top_level:
        collect_ids(w)

    assert len(all_ids) > 0, "Widgets with IDs must be present"
    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs detected: {all_ids}"

    # Verify presence of essential IDs
    expected_ids = {
        "main-container",
        "sidebar",
        "main-content",
        "project-status-panel",
        "processing-info-panel",
        "results-panel",
        "status-project",
        "status-genome",
        "status-cpu-engine",
        "status-gpu-engine",
        "status-gpu-memory",
        "label-progress",
        "status-mismatch-counts",
        "status-alignment-results",
        "results-placeholder",
        "alignment-results-table",
    }
    scan_id = "scan-status" if "scan-status" in all_ids else "status-scan"
    expected_ids.add(scan_id)
    progress_id = "alignment-progress" if "alignment-progress" in all_ids else "alignment-progress-bar"
    expected_ids.add(progress_id)

    missing_ids = expected_ids - set(all_ids)
    assert not missing_ids, f"Missing expected widget IDs: {missing_ids}"


# =============================================================================
# Day 3 Tests: Dynamic Scan Status and Progress Updates
# =============================================================================


def test_initial_scan_status_is_not_started() -> None:
    """Verify that initial scan status is 'Not started'."""
    app = GeneWeaverApp()
    assert app.scan_status == "Not started"
    status_widget = app.query_one("#scan-status")
    assert "Not started" in str(status_widget.render())

    # Verify panel component initial display
    panel = ProjectStatusPanel()
    widgets = {w.id: w for w in panel.compose() if getattr(w, "id", None)}
    assert "scan-status" in widgets
    assert "Not started" in str(widgets["scan-status"].render())


def test_initial_progress_is_zero() -> None:
    """Verify that initial progress is 0%."""
    app = GeneWeaverApp()
    assert app.scan_progress == 0
    pb = app.query_one("#alignment-progress", ProgressBar)
    assert pb.progress == 0
    assert pb.total == 100
    label = app.query_one("#label-progress")
    assert "0%" in str(label.render())

    # Verify panel component initial display
    proc_panel = ProcessingInfoPanel()
    progress_bars = [w for w in proc_panel.compose() if isinstance(w, ProgressBar)]
    assert len(progress_bars) == 1
    assert progress_bars[0].id == "alignment-progress"
    assert progress_bars[0].progress == 0


def test_update_scan_status_ready() -> None:
    """Verify updating scan status to 'Ready'."""
    app = GeneWeaverApp()
    app.update_scan_status("Ready")
    assert app.scan_status == "Ready"
    status_widget = app.query_one("#scan-status")
    assert "Ready" in str(status_widget.render())


def test_update_scan_status_scanning() -> None:
    """Verify updating scan status to 'Scanning'."""
    app = GeneWeaverApp()
    app.update_scan_status("Scanning")
    assert app.scan_status == "Scanning"
    status_widget = app.query_one("#scan-status")
    assert "Scanning" in str(status_widget.render())


def test_update_scan_status_completed() -> None:
    """Verify updating scan status to 'Completed'."""
    app = GeneWeaverApp()
    app.update_scan_status("Completed")
    assert app.scan_status == "Completed"
    status_widget = app.query_one("#scan-status")
    assert "Completed" in str(status_widget.render())


def test_update_scan_status_failed() -> None:
    """Verify updating scan status to 'Failed'."""
    app = GeneWeaverApp()
    app.update_scan_status("Failed")
    assert app.scan_status == "Failed"
    status_widget = app.query_one("#scan-status")
    assert "Failed" in str(status_widget.render())


@pytest.mark.parametrize(
    "invalid_status",
    [
        "In progress",
        "pending",
        "Complete",
        "ERROR",
        "finished",
        "Unknown",
        "",
        "ready",
        123,
        None,
    ],
)
def test_reject_unsupported_scan_status(invalid_status) -> None:
    """Verify that unsupported scan statuses raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_scan_status(invalid_status)  # type: ignore[arg-type]


@pytest.mark.parametrize("progress_val", [25, 50, 100])
def test_update_scan_progress(progress_val: int) -> None:
    """Verify updating progress to 25, 50, and 100."""
    app = GeneWeaverApp()
    app.update_scan_progress(progress_val)
    assert app.scan_progress == progress_val
    pb = app.query_one("#alignment-progress", ProgressBar)
    assert pb.progress == progress_val
    label = app.query_one("#label-progress")
    assert f"{progress_val}%" in str(label.render())


@pytest.mark.parametrize("below_zero", [-1, -5, -50, -100])
def test_reject_progress_below_zero(below_zero: int) -> None:
    """Verify that progress values below 0 raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_scan_progress(below_zero)


@pytest.mark.parametrize("above_hundred", [101, 105, 150, 200, 1000])
def test_reject_progress_above_hundred(above_hundred: int) -> None:
    """Verify that progress values above 100 raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_scan_progress(above_hundred)


@pytest.mark.parametrize("non_integer", [True, False, 25.5, "50", None, [50]])
def test_reject_non_integer_progress(non_integer) -> None:
    """Verify that non-integer progress values raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_scan_progress(non_integer)  # type: ignore[arg-type]


# =============================================================================
# Day 4 Tests: Alignment Results DataTable
# =============================================================================


def _run(coro):
    """Run an async coroutine synchronously (no external async plugin needed)."""
    return _asyncio.run(coro)


# ---------------------------------------------------------------------------
# Sample test data — manually crafted for testing only.
# These do NOT represent real genomic scan output.
# ---------------------------------------------------------------------------
_SAMPLE_RESULT_1 = {
    "record_id": "REC-001",
    "start": 100,
    "end": 123,
    "matched_sequence": "ACGTACGTACGT",
    "mismatch_count": 0,
    "mismatch_positions": [],
}
_SAMPLE_RESULT_2 = {
    "record_id": "REC-002",
    "start": 500,
    "end": 523,
    "matched_sequence": "TTGCAATTGCAA",
    "mismatch_count": 2,
    "mismatch_positions": [3, 9],
}
_SAMPLE_RESULT_3 = {
    "record_id": "REC-003",
    "start": 1050,
    "end": 1073,
    "matched_sequence": "GCGCGCGCGCGC",
    "mismatch_count": 1,
    "mismatch_positions": [6],
}


# ------------------------------------------------------------------
# Structure tests — no live app needed; inspect compose() output
# ------------------------------------------------------------------


def test_results_panel_contains_data_table() -> None:
    """Verify ResultsPanel composes a DataTable with the correct stable ID."""
    panel = ResultsPanel()
    composed = list(panel.compose())
    tables = [w for w in composed if isinstance(w, DataTable)]
    assert len(tables) == 1, "ResultsPanel must contain exactly one DataTable"
    assert tables[0].id == "alignment-results-table"


def test_results_panel_column_definitions() -> None:
    """Verify ResultsPanel declares exactly five columns with expected labels."""
    expected_labels = {
        "Record ID",
        "Start Position",
        "End Position",
        "Matched Sequence",
        "Mismatch Count",
    }
    actual_labels = {label for label, _ in ResultsPanel._COLUMNS}
    assert actual_labels == expected_labels, (
        f"Column labels mismatch.\nExpected: {expected_labels}\nGot: {actual_labels}"
    )
    assert len(ResultsPanel._COLUMNS) == 5, "ResultsPanel must define exactly 5 columns"


def test_update_alignment_results_method_exists() -> None:
    """Verify GeneWeaverApp exposes update_alignment_results as a callable."""
    app = GeneWeaverApp()
    assert hasattr(app, "update_alignment_results")
    assert callable(app.update_alignment_results)


# ------------------------------------------------------------------
# Runtime tests — driven via asyncio.run() + Textual's run_test()
# ------------------------------------------------------------------


def test_table_exists_in_running_app() -> None:
    """Verify the DataTable widget is queryable once the app is running."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            table = app.query_one("#alignment-results-table", DataTable)
            assert table is not None
    _run(_inner())


def test_table_has_five_columns() -> None:
    """Verify the alignment results table has exactly five columns."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            table = app.query_one("#alignment-results-table", DataTable)
            assert len(table.columns) == 5
    _run(_inner())


def test_table_column_labels() -> None:
    """Verify all five column labels are present and correct."""
    expected = {
        "Record ID",
        "Start Position",
        "End Position",
        "Matched Sequence",
        "Mismatch Count",
    }

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            table = app.query_one("#alignment-results-table", DataTable)
            actual = {str(col.label) for col in table.columns.values()}
            assert actual == expected
    _run(_inner())


def test_table_initially_empty() -> None:
    """Verify the alignment results table starts with zero rows."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 0
    _run(_inner())


def test_add_single_alignment_result() -> None:
    """Verify adding one result produces exactly one table row."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.update_alignment_results([_SAMPLE_RESULT_1])
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 1
    _run(_inner())


def test_add_multiple_alignment_results() -> None:
    """Verify adding three results produces exactly three table rows."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.update_alignment_results(
                [_SAMPLE_RESULT_1, _SAMPLE_RESULT_2, _SAMPLE_RESULT_3]
            )
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 3
    _run(_inner())


def test_correct_record_ids_and_positions() -> None:
    """Verify record_id and genomic positions are stored correctly in the table."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.update_alignment_results([_SAMPLE_RESULT_1, _SAMPLE_RESULT_2])
            table = app.query_one("#alignment-results-table", DataTable)

            row_keys = list(table.rows.keys())
            assert len(row_keys) == 2

            # Row 0 — REC-001
            row0 = [
                str(table.get_cell(row_keys[0], col_key))
                for col_key in table.columns
            ]
            assert "REC-001" in row0
            assert "100" in row0   # start
            assert "123" in row0   # end

            # Row 1 — REC-002
            row1 = [
                str(table.get_cell(row_keys[1], col_key))
                for col_key in table.columns
            ]
            assert "REC-002" in row1
            assert "500" in row1
            assert "523" in row1
    _run(_inner())


def test_correct_mismatch_counts() -> None:
    """Verify mismatch_count values are stored correctly in the table."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.update_alignment_results([_SAMPLE_RESULT_1, _SAMPLE_RESULT_2])
            table = app.query_one("#alignment-results-table", DataTable)

            row_keys = list(table.rows.keys())
            row0_vals = [
                str(table.get_cell(row_keys[0], col_key))
                for col_key in table.columns
            ]
            row1_vals = [
                str(table.get_cell(row_keys[1], col_key))
                for col_key in table.columns
            ]
            assert "0" in row0_vals    # REC-001: 0 mismatches
            assert "2" in row1_vals    # REC-002: 2 mismatches
    _run(_inner())


def test_updating_results_clears_previous_rows() -> None:
    """Verify calling update_alignment_results replaces, not appends, existing rows."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # First load: 3 rows
            app.update_alignment_results(
                [_SAMPLE_RESULT_1, _SAMPLE_RESULT_2, _SAMPLE_RESULT_3]
            )
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 3

            # Second load: 1 row — must replace, not append
            app.update_alignment_results([_SAMPLE_RESULT_2])
            assert table.row_count == 1
    _run(_inner())


def test_empty_results_list_leaves_table_empty() -> None:
    """Verify passing an empty list clears the table."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # Pre-populate, then clear with []
            app.update_alignment_results([_SAMPLE_RESULT_1, _SAMPLE_RESULT_2])
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 2

            app.update_alignment_results([])
            assert table.row_count == 0
    _run(_inner())


def test_missing_required_field_raises_value_error() -> None:
    """Verify a result dict missing a required field raises ValueError clearly."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            bad_result = {
                "record_id": "REC-BAD",
                "start": 10,
                # "end" is intentionally missing
                "matched_sequence": "ACGT",
                "mismatch_count": 0,
                "mismatch_positions": [],
            }
            with pytest.raises(ValueError, match="end"):
                app.update_alignment_results([bad_result])
    _run(_inner())


def test_missing_multiple_fields_raises_value_error() -> None:
    """Verify a result dict missing multiple required fields raises ValueError."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            very_bad = {"record_id": "REC-EMPTY"}
            with pytest.raises(ValueError):
                app.update_alignment_results([very_bad])
    _run(_inner())


def test_mismatch_positions_not_a_column() -> None:
    """Verify mismatch_positions is accepted as input but is NOT a table column."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            table = app.query_one("#alignment-results-table", DataTable)
            col_labels = {str(col.label) for col in table.columns.values()}
            assert "Mismatch Positions" not in col_labels
            assert "mismatch_positions" not in col_labels

            # Field must be accepted without error
            app.update_alignment_results([_SAMPLE_RESULT_2])
            assert table.row_count == 1
    _run(_inner())


def test_scan_status_and_progress_still_work_after_day4_changes() -> None:
    """Verify Day 3 dynamic update methods still function alongside Day 4 additions."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.update_scan_status("Scanning")
            assert app.scan_status == "Scanning"

            app.update_scan_progress(42)
            assert app.scan_progress == 42

            # Confirm no conflicts with the results table
            app.update_alignment_results([_SAMPLE_RESULT_1])
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 1
    _run(_inner())


# =============================================================================
# Day 5 Tests: Dashboard Sample Alignment Results Integration
# =============================================================================


def test_load_demo_results_method_exists() -> None:
    """Verify GeneWeaverApp provides load_demo_results as a callable."""
    app = GeneWeaverApp()
    assert hasattr(app, "load_demo_results")
    assert callable(app.load_demo_results)


def test_dashboard_initially_has_no_alignment_results() -> None:
    """Verify dashboard initially starts in an empty state with no results."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 0
            assert app.scan_status == "Not started"
            assert app.scan_progress == 0
            assert app.is_demo_mode is False

            demo_label = app.query_one("#demo-data-label", Label)
            assert demo_label.display is False
            assert DEMO_LABEL_TEXT not in str(demo_label.render())
    _run(_inner())


def test_calling_load_demo_results_updates_status() -> None:
    """Verify calling load_demo_results updates scan status to Completed."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()
            assert app.scan_status == "Completed"
            status_widget = app.query_one("#scan-status", Label)
            assert "Completed" in str(status_widget.render())
    _run(_inner())


def test_calling_load_demo_results_progress_becomes_100() -> None:
    """Verify calling load_demo_results sets progress to 100%."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()
            assert app.scan_progress == 100
            pb = app.query_one("#alignment-progress", ProgressBar)
            assert pb.progress == 100
            lbl = app.query_one("#label-progress", Label)
            assert "100%" in str(lbl.render())
    _run(_inner())


def test_sample_results_appear_in_table() -> None:
    """Verify sample alignment records appear properly formatted in DataTable."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == len(DEMO_ALIGNMENT_RESULTS)
            assert table.row_count > 0

            row_keys = list(table.rows.keys())
            for idx, expected_record in enumerate(DEMO_ALIGNMENT_RESULTS):
                row_vals = [
                    str(table.get_cell(row_keys[idx], col_key))
                    for col_key in table.columns
                ]
                assert str(expected_record["record_id"]) in row_vals
                assert str(expected_record["start"]) in row_vals
                assert str(expected_record["end"]) in row_vals
                assert str(expected_record["matched_sequence"]) in row_vals
                assert str(expected_record["mismatch_count"]) in row_vals
    _run(_inner())


def test_demo_label_is_visible() -> None:
    """Verify that the demo disclaimer label is clearly visible after loading demo results."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            demo_label = app.query_one("#demo-data-label", Label)
            assert demo_label.display is False

            app.load_demo_results()

            assert demo_label.display is True
            assert DEMO_LABEL_TEXT in str(demo_label.render())
            assert "DEMO DATA — sample only; no real genome scan performed" in str(demo_label.render())
            assert app.is_demo_mode is True
    _run(_inner())


def test_calling_load_demo_results_again_does_not_duplicate_rows() -> None:
    """Verify calling load_demo_results repeatedly clears old rows and prevents duplication."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()
            table = app.query_one("#alignment-results-table", DataTable)
            initial_count = table.row_count
            assert initial_count == len(DEMO_ALIGNMENT_RESULTS)

            # Second call
            app.load_demo_results()
            assert table.row_count == initial_count

            # Third call
            app.load_demo_results()
            assert table.row_count == initial_count
    _run(_inner())


def test_sample_data_format_and_required_fields() -> None:
    """Verify sample records follow the required alignment results format."""
    required_keys = {
        "record_id",
        "start",
        "end",
        "matched_sequence",
        "mismatch_count",
        "mismatch_positions",
    }
    assert len(DEMO_ALIGNMENT_RESULTS) >= 3, "Should provide a small illustrative batch of records"
    for record in DEMO_ALIGNMENT_RESULTS:
        assert required_keys.issubset(record.keys())
        assert isinstance(record["record_id"], str)
        assert isinstance(record["start"], int)
        assert isinstance(record["end"], int)
        assert record["start"] < record["end"]
        assert isinstance(record["matched_sequence"], str)
        assert len(record["matched_sequence"]) > 0
        assert isinstance(record["mismatch_count"], int)
        assert record["mismatch_count"] >= 0
        assert isinstance(record["mismatch_positions"], list)
        assert len(record["mismatch_positions"]) == record["mismatch_count"]


def test_demo_results_do_not_fabricate_gpu_metrics() -> None:
    """Verify demo results do not display fabricated GPU or hardware metrics."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()

            cpu_label = app.query_one("#status-cpu-engine", Label)
            assert "Not started" in str(cpu_label.render())

            gpu_engine_label = app.query_one("#status-gpu-engine", Label)
            assert "Not connected" in str(gpu_engine_label.render())

            gpu_mem_label = app.query_one("#status-gpu-memory", Label)
            assert "Not available yet" in str(gpu_mem_label.render())

            seq_scanned = app.query_one("#status-sequences-scanned", Label)
            assert "0" in str(seq_scanned.render())
    _run(_inner())


def test_demo_label_widget_accessors_and_aliases() -> None:
    """Verify demo label can be accessed via property and alias selectors."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()

            lbl_data = app.query_one("#demo-data-label", Label)
            lbl_alias = app.query_one("#demo-label", Label)
            assert lbl_data is lbl_alias
            assert app.demo_label is lbl_data
            assert app.demo_mode is True
    _run(_inner())


# =============================================================================
# Day 6 Tests: GPU Status Dashboard Integration
# =============================================================================


def test_gpu_status_panel_can_be_instantiated() -> None:
    """Verify GpuStatusPanel can be instantiated independently."""
    panel = GpuStatusPanel()
    assert panel is not None
    assert panel.border_title == "GPU Status"


def test_gpu_status_panel_initial_status() -> None:
    """Verify GPU status widget initially reads 'Not checked'."""
    panel = GpuStatusPanel()
    assert "Not checked" in str(panel.gpu_status_widget.render())


def test_gpu_status_panel_initial_device() -> None:
    """Verify GPU device widget initially reads 'Not detected'."""
    panel = GpuStatusPanel()
    assert "Not detected" in str(panel.gpu_device_widget.render())


def test_gpu_status_panel_compose_has_stable_ids() -> None:
    """Verify GpuStatusPanel yields widgets with stable IDs gpu-status and gpu-device."""
    panel = GpuStatusPanel()
    composed = {w.id: w for w in panel.compose() if getattr(w, "id", None)}
    assert "gpu-status" in composed, "gpu-status widget must be present"
    assert "gpu-device" in composed, "gpu-device widget must be present"


def test_app_has_gpu_status_panel() -> None:
    """Verify GeneWeaverApp creates a GpuStatusPanel instance."""
    app = GeneWeaverApp()
    assert hasattr(app, "gpu_status_panel")
    assert isinstance(app.gpu_status_panel, GpuStatusPanel)


def test_app_initial_gpu_status_is_not_checked() -> None:
    """Verify app-level GPU status widget initially shows 'Not checked'."""
    app = GeneWeaverApp()
    widget = app.query_one("#gpu-status")
    assert "Not checked" in str(widget.render())


def test_app_initial_gpu_device_is_not_detected() -> None:
    """Verify app-level GPU device widget initially shows 'Not detected'."""
    app = GeneWeaverApp()
    widget = app.query_one("#gpu-device")
    assert "Not detected" in str(widget.render())


def test_update_gpu_status_method_exists() -> None:
    """Verify GeneWeaverApp exposes update_gpu_status as a callable."""
    app = GeneWeaverApp()
    assert hasattr(app, "update_gpu_status")
    assert callable(app.update_gpu_status)


def test_update_gpu_status_to_checking() -> None:
    """Verify updating GPU status to 'Checking' is reflected in the widget."""
    app = GeneWeaverApp()
    app.update_gpu_status("Checking")
    widget = app.query_one("#gpu-status")
    assert "Checking" in str(widget.render())


def test_update_gpu_status_to_available_with_device() -> None:
    """Verify updating to 'Available' shows the device name."""
    app = GeneWeaverApp()
    app.update_gpu_status("Available", device_name="NVIDIA GeForce RTX 3080")
    status_widget = app.query_one("#gpu-status")
    device_widget = app.query_one("#gpu-device")
    assert "Available" in str(status_widget.render())
    assert "NVIDIA GeForce RTX 3080" in str(device_widget.render())


def test_update_gpu_status_to_unavailable() -> None:
    """Verify updating to 'Unavailable' sets status and shows 'Not detected' for device."""
    app = GeneWeaverApp()
    # First set a device name
    app.update_gpu_status("Available", device_name="NVIDIA GeForce RTX 3080")
    # Then go Unavailable — device should clear
    app.update_gpu_status("Unavailable")
    status_widget = app.query_one("#gpu-status")
    device_widget = app.query_one("#gpu-device")
    assert "Unavailable" in str(status_widget.render())
    assert "Not detected" in str(device_widget.render())
    assert "NVIDIA GeForce RTX 3080" not in str(device_widget.render())


def test_update_gpu_status_to_error() -> None:
    """Verify updating to 'Error' sets status and shows 'Not detected' for device."""
    app = GeneWeaverApp()
    app.update_gpu_status("Available", device_name="NVIDIA GeForce RTX 3080")
    app.update_gpu_status("Error")
    status_widget = app.query_one("#gpu-status")
    device_widget = app.query_one("#gpu-device")
    assert "Error" in str(status_widget.render())
    assert "Not detected" in str(device_widget.render())
    assert "NVIDIA GeForce RTX 3080" not in str(device_widget.render())


def test_update_gpu_status_clears_old_device_on_unavailable() -> None:
    """Verify old device name is cleared when switching to Unavailable."""
    app = GeneWeaverApp()
    app.update_gpu_status("Available", device_name="AMD Radeon RX 7900 XTX")
    device_widget = app.query_one("#gpu-device")
    assert "AMD Radeon RX 7900 XTX" in str(device_widget.render())

    app.update_gpu_status("Unavailable")
    assert "AMD Radeon RX 7900 XTX" not in str(device_widget.render())
    assert "Not detected" in str(device_widget.render())


def test_update_gpu_status_clears_old_device_on_error() -> None:
    """Verify old device name is cleared when switching to Error."""
    app = GeneWeaverApp()
    app.update_gpu_status("Available", device_name="AMD Radeon RX 7900 XTX")
    app.update_gpu_status("Error")
    device_widget = app.query_one("#gpu-device")
    assert "AMD Radeon RX 7900 XTX" not in str(device_widget.render())
    assert "Not detected" in str(device_widget.render())


@pytest.mark.parametrize(
    "bad_status",
    [
        "running",
        "active",
        "GPU Ready",
        "disabled",
        "online",
        "",
        123,
        None,
        True,
    ],
)
def test_reject_unsupported_gpu_status(bad_status) -> None:
    """Verify unsupported GPU statuses raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_gpu_status(bad_status)  # type: ignore[arg-type]


def test_reject_available_without_device_name() -> None:
    """Verify 'Available' status raises ValueError when device_name is None."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_gpu_status("Available")


def test_reject_available_with_empty_device_name() -> None:
    """Verify 'Available' status raises ValueError when device_name is an empty string."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_gpu_status("Available", device_name="")


def test_gpu_status_does_not_auto_change_on_load_demo() -> None:
    """Verify GPU status is not automatically set to Available by load_demo_results."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()
            gpu_status_widget = app.query_one("#gpu-status", Label)
            assert "Available" not in str(gpu_status_widget.render()), (
                "GPU status must not be automatically set to 'Available' by load_demo_results"
            )
            assert "Not checked" in str(gpu_status_widget.render())
    _run(_inner())


def test_gpu_status_in_running_app() -> None:
    """Verify GPU status widgets are queryable in a live running app."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            status_widget = app.query_one("#gpu-status", Label)
            device_widget = app.query_one("#gpu-device", Label)
            assert status_widget is not None
            assert device_widget is not None
            assert "Not checked" in str(status_widget.render())
            assert "Not detected" in str(device_widget.render())
    _run(_inner())


def test_update_gpu_status_in_running_app() -> None:
    """Verify update_gpu_status works correctly in a live running app."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.update_gpu_status("Checking")
            status_widget = app.query_one("#gpu-status", Label)
            assert "Checking" in str(status_widget.render())

            app.update_gpu_status("Available", device_name="NVIDIA Tesla T4")
            status_widget = app.query_one("#gpu-status", Label)
            device_widget = app.query_one("#gpu-device", Label)
            assert "Available" in str(status_widget.render())
            assert "NVIDIA Tesla T4" in str(device_widget.render())

            app.update_gpu_status("Unavailable")
            assert "Unavailable" in str(status_widget.render())
            assert "Not detected" in str(device_widget.render())
    _run(_inner())


def test_gpu_status_widgets_have_unique_ids_no_collision() -> None:
    """Verify gpu-status and gpu-device IDs do not collide with existing widget IDs."""
    app = GeneWeaverApp()
    top_level = list(app.compose())

    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(widget, (ProjectStatusPanel, GpuStatusPanel, ProcessingInfoPanel, ResultsPanel)):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for w in top_level:
        collect_ids(w)

    assert "gpu-status" in all_ids, "gpu-status widget ID must be present"
    assert "gpu-device" in all_ids, "gpu-device widget ID must be present"
    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs detected: {all_ids}"


def test_existing_dashboard_features_unaffected_by_gpu_section() -> None:
    """Verify all existing dashboard features still work after GPU section was added."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # Scan status
            app.update_scan_status("Scanning")
            assert app.scan_status == "Scanning"

            # Progress
            app.update_scan_progress(75)
            assert app.scan_progress == 75

            # Results table
            app.update_alignment_results([_SAMPLE_RESULT_1, _SAMPLE_RESULT_2])
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 2

            # Demo mode
            app.load_demo_results()
            assert app.is_demo_mode is True
            demo_lbl = app.query_one("#demo-data-label", Label)
            assert demo_lbl.display is True

            # GPU section is independent
            app.update_gpu_status("Available", device_name="NVIDIA GeForce GTX 1660")
            gpu_lbl = app.query_one("#gpu-status", Label)
            assert "Available" in str(gpu_lbl.render())
    _run(_inner())


# =============================================================================
# Day 7 Tests: Benchmark Results Panel
# =============================================================================

# ---------------------------------------------------------------------------
# Sample benchmark dictionaries — manually crafted for testing purposes only.
# These do NOT represent real benchmark measurements.
# ---------------------------------------------------------------------------

_SAMPLE_BENCH_CPU_ONLY = {
    "cpu_average_seconds": 0.250,       # 250 ms — test value only
    "gpu_average_seconds": None,        # GPU not measured
    "speedup": None,
    "cpu_match_count": 10,
    "gpu_match_count": None,
    "results_match": None,
    "gpu_available": False,
    "message": "CPU-only benchmark complete",
}

_SAMPLE_BENCH_GPU_AVAILABLE = {
    "cpu_average_seconds": 0.200,       # 200 ms — test value only
    "gpu_average_seconds": 0.040,       # 40 ms — test value only
    "speedup": 5.0,                     # test speedup value
    "cpu_match_count": 8,
    "gpu_match_count": 8,
    "results_match": True,
    "gpu_available": True,
    "message": "GPU benchmark complete",
}

_SAMPLE_BENCH_GPU_UNAVAILABLE = {
    "cpu_average_seconds": 0.180,       # 180 ms — test value only
    "gpu_average_seconds": None,
    "speedup": None,
    "cpu_match_count": 6,
    "gpu_match_count": None,
    "results_match": None,
    "gpu_available": False,
    "message": "GPU not available on this machine",
}

_SAMPLE_BENCH_RESULTS_MISMATCH = {
    "cpu_average_seconds": 0.300,       # 300 ms — test value only
    "gpu_average_seconds": 0.060,       # 60 ms — test value only
    "speedup": 5.0,                     # test speedup value
    "cpu_match_count": 10,
    "gpu_match_count": 9,
    "results_match": False,
    "gpu_available": True,
    "message": "Result mismatch detected",
}

_SAMPLE_BENCH_MISSING_GPU_VALUES = {
    "cpu_average_seconds": 0.150,       # 150 ms — test value only
    "gpu_average_seconds": None,
    "speedup": None,
    "cpu_match_count": 5,
    "gpu_match_count": None,
    "results_match": None,
    "gpu_available": True,              # GPU attempted but values missing
    "message": "GPU execution incomplete",
}


# ---------------------------------------------------------------------------
# Structure tests — no live app needed
# ---------------------------------------------------------------------------


def test_benchmark_results_panel_can_be_instantiated() -> None:
    """Verify BenchmarkResultsPanel can be instantiated independently."""
    panel = BenchmarkResultsPanel()
    assert panel is not None
    assert panel.border_title == "Benchmark Results"


def test_benchmark_results_panel_initial_cpu_time() -> None:
    """Verify CPU Average Time initially reads 'Not run'."""
    panel = BenchmarkResultsPanel()
    assert "Not run" in str(panel._cpu_time_widget.render())


def test_benchmark_results_panel_initial_gpu_time() -> None:
    """Verify GPU Average Time initially reads 'Not run'."""
    panel = BenchmarkResultsPanel()
    assert "Not run" in str(panel._gpu_time_widget.render())


def test_benchmark_results_panel_initial_speedup() -> None:
    """Verify GPU Speedup initially reads 'Not available'."""
    panel = BenchmarkResultsPanel()
    assert "Not available" in str(panel._speedup_widget.render())


def test_benchmark_results_panel_initial_status() -> None:
    """Verify Benchmark Status initially reads 'Not run'."""
    panel = BenchmarkResultsPanel()
    assert "Not run" in str(panel._status_widget.render())


def test_benchmark_results_panel_compose_stable_ids() -> None:
    """Verify BenchmarkResultsPanel yields widgets with the required stable IDs."""
    panel = BenchmarkResultsPanel()
    composed = {w.id: w for w in panel.compose() if getattr(w, "id", None)}
    assert "cpu-benchmark-time" in composed
    assert "gpu-benchmark-time" in composed
    assert "gpu-benchmark-speedup" in composed
    assert "benchmark-status" in composed


def test_app_has_benchmark_results_panel() -> None:
    """Verify GeneWeaverApp creates a BenchmarkResultsPanel instance."""
    app = GeneWeaverApp()
    assert hasattr(app, "benchmark_results_panel")
    assert isinstance(app.benchmark_results_panel, BenchmarkResultsPanel)


def test_update_benchmark_results_method_exists() -> None:
    """Verify GeneWeaverApp exposes update_benchmark_results as a callable."""
    app = GeneWeaverApp()
    assert hasattr(app, "update_benchmark_results")
    assert callable(app.update_benchmark_results)


# ---------------------------------------------------------------------------
# Initial display tests (via app query_one fallback)
# ---------------------------------------------------------------------------


def test_app_initial_cpu_benchmark_time_not_run() -> None:
    """Verify app-level CPU Average Time widget initially shows 'Not run'."""
    app = GeneWeaverApp()
    widget = app.query_one("#cpu-benchmark-time")
    assert "Not run" in str(widget.render())


def test_app_initial_gpu_benchmark_time_not_run() -> None:
    """Verify app-level GPU Average Time widget initially shows 'Not run'."""
    app = GeneWeaverApp()
    widget = app.query_one("#gpu-benchmark-time")
    assert "Not run" in str(widget.render())


def test_app_initial_gpu_benchmark_speedup_not_available() -> None:
    """Verify app-level GPU Speedup widget initially shows 'Not available'."""
    app = GeneWeaverApp()
    widget = app.query_one("#gpu-benchmark-speedup")
    assert "Not available" in str(widget.render())


def test_app_initial_benchmark_status_not_run() -> None:
    """Verify app-level Benchmark Status widget initially shows 'Not run'."""
    app = GeneWeaverApp()
    widget = app.query_one("#benchmark-status")
    assert "Not run" in str(widget.render())


# ---------------------------------------------------------------------------
# update_benchmark_results tests (CPU-only / GPU available / GPU unavailable)
# ---------------------------------------------------------------------------


def test_update_benchmark_cpu_time_displayed_in_ms() -> None:
    """Verify CPU average time is formatted in milliseconds after update."""
    app = GeneWeaverApp()
    # _SAMPLE_BENCH_CPU_ONLY has cpu_average_seconds=0.250 → 250.000 ms
    app.update_benchmark_results(_SAMPLE_BENCH_CPU_ONLY)
    widget = app.query_one("#cpu-benchmark-time")
    rendered = str(widget.render())
    assert "250.000 ms" in rendered


def test_update_benchmark_gpu_time_when_available() -> None:
    """Verify GPU average time is shown in ms when GPU benchmark ran successfully."""
    app = GeneWeaverApp()
    # _SAMPLE_BENCH_GPU_AVAILABLE has gpu_average_seconds=0.040 → 40.000 ms
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
    widget = app.query_one("#gpu-benchmark-time")
    rendered = str(widget.render())
    assert "40.000 ms" in rendered


def test_update_benchmark_gpu_time_not_shown_when_gpu_unavailable() -> None:
    """Verify GPU Average Time shows 'GPU Unavailable' when gpu_available is False."""
    app = GeneWeaverApp()
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_UNAVAILABLE)
    widget = app.query_one("#gpu-benchmark-time")
    rendered = str(widget.render())
    assert "GPU Unavailable" in rendered
    # Must NOT display a fabricated time value
    assert "ms" not in rendered


def test_update_benchmark_gpu_speedup_when_available() -> None:
    """Verify GPU Speedup is shown when a valid measured speedup is provided."""
    app = GeneWeaverApp()
    # _SAMPLE_BENCH_GPU_AVAILABLE has speedup=5.0
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
    widget = app.query_one("#gpu-benchmark-speedup")
    rendered = str(widget.render())
    assert "5.00x" in rendered


def test_update_benchmark_gpu_speedup_unavailable_when_gpu_not_run() -> None:
    """Verify GPU Speedup shows 'GPU Unavailable' when gpu_available is False."""
    app = GeneWeaverApp()
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_UNAVAILABLE)
    widget = app.query_one("#gpu-benchmark-speedup")
    rendered = str(widget.render())
    assert "GPU Unavailable" in rendered


def test_update_benchmark_gpu_time_not_run_when_missing_values() -> None:
    """Verify GPU Average Time shows 'Not run' when gpu_available but values missing."""
    app = GeneWeaverApp()
    app.update_benchmark_results(_SAMPLE_BENCH_MISSING_GPU_VALUES)
    widget = app.query_one("#gpu-benchmark-time")
    rendered = str(widget.render())
    # gpu_available=True but gpu_average_seconds=None → "Not run"
    assert "Not run" in rendered
    # Must NOT fabricate a timing value
    assert "ms" not in rendered


def test_update_benchmark_speedup_not_available_when_missing_values() -> None:
    """Verify GPU Speedup shows 'Not available' when gpu_available but speedup is None."""
    app = GeneWeaverApp()
    app.update_benchmark_results(_SAMPLE_BENCH_MISSING_GPU_VALUES)
    widget = app.query_one("#gpu-benchmark-speedup")
    rendered = str(widget.render())
    assert "Not available" in rendered


def test_update_benchmark_status_message_shown() -> None:
    """Verify benchmark message is reflected in the status widget."""
    app = GeneWeaverApp()
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
    widget = app.query_one("#benchmark-status")
    rendered = str(widget.render())
    assert "GPU benchmark complete" in rendered


def test_update_benchmark_results_match_indicated() -> None:
    """Verify results_match=True is clearly indicated in the status widget."""
    app = GeneWeaverApp()
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
    widget = app.query_one("#benchmark-status")
    rendered = str(widget.render())
    assert "Yes" in rendered or "match" in rendered.lower()


def test_update_benchmark_results_mismatch_indicated() -> None:
    """Verify results_match=False is clearly indicated in the status widget."""
    app = GeneWeaverApp()
    app.update_benchmark_results(_SAMPLE_BENCH_RESULTS_MISMATCH)
    widget = app.query_one("#benchmark-status")
    rendered = str(widget.render())
    assert "No" in rendered or "mismatch" in rendered.lower() or "✗" in rendered


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


def test_update_benchmark_results_rejects_non_dict() -> None:
    """Verify update_benchmark_results raises ValueError for non-dict input."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_benchmark_results("not a dict")  # type: ignore[arg-type]


def test_update_benchmark_results_rejects_list() -> None:
    """Verify update_benchmark_results raises ValueError for a list."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_benchmark_results([])  # type: ignore[arg-type]


def test_update_benchmark_results_rejects_missing_key() -> None:
    """Verify update_benchmark_results raises ValueError when required key is missing."""
    app = GeneWeaverApp()
    incomplete = dict(_SAMPLE_BENCH_GPU_AVAILABLE)
    del incomplete["cpu_average_seconds"]
    with pytest.raises(ValueError, match="cpu_average_seconds"):
        app.update_benchmark_results(incomplete)


def test_update_benchmark_results_rejects_multiple_missing_keys() -> None:
    """Verify ValueError is raised when several required keys are missing."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_benchmark_results({"message": "incomplete"})


# ---------------------------------------------------------------------------
# No duplicate widgets / repeated updates
# ---------------------------------------------------------------------------


def test_update_benchmark_results_multiple_times_no_duplicates() -> None:
    """Verify calling update_benchmark_results multiple times replaces, not duplicates, display."""
    # Test without live app — verify widget count stays at 4 on the panel object
    app = GeneWeaverApp()
    panel = app.benchmark_results_panel

    # Compose always returns exactly 4 benchmark widgets
    initial_count = len(list(panel.compose()))
    assert initial_count == 4

    # First update
    app.update_benchmark_results(_SAMPLE_BENCH_CPU_ONLY)
    assert len(list(panel.compose())) == initial_count

    # Second update with different data
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
    assert len(list(panel.compose())) == initial_count

    # Third update
    app.update_benchmark_results(_SAMPLE_BENCH_GPU_UNAVAILABLE)
    assert len(list(panel.compose())) == initial_count

    # Widget IDs must remain unique across calls
    all_ids = [w.id for w in panel.compose() if getattr(w, "id", None)]
    assert len(all_ids) == len(set(all_ids))
    assert set(all_ids) == {
        "cpu-benchmark-time",
        "gpu-benchmark-time",
        "gpu-benchmark-speedup",
        "benchmark-status",
    }


# ---------------------------------------------------------------------------
# Widget IDs uniqueness (benchmark panel among all dashboard widgets)
# ---------------------------------------------------------------------------


def test_benchmark_widget_ids_do_not_collide() -> None:
    """Verify benchmark widget IDs do not collide with existing dashboard IDs."""
    app = GeneWeaverApp()
    top_level = list(app.compose())

    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(
            widget,
            (ProjectStatusPanel, GpuStatusPanel, ProcessingInfoPanel, ResultsPanel, BenchmarkResultsPanel),
        ):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for w in top_level:
        collect_ids(w)

    assert "cpu-benchmark-time" in all_ids
    assert "gpu-benchmark-time" in all_ids
    assert "gpu-benchmark-speedup" in all_ids
    assert "benchmark-status" in all_ids
    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs: {all_ids}"


# ---------------------------------------------------------------------------
# Existing dashboard features unaffected
# ---------------------------------------------------------------------------


def test_existing_dashboard_features_unaffected_by_benchmark_panel() -> None:
    """Verify all pre-existing dashboard features still work after adding benchmark panel."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # Scan status
            app.update_scan_status("Scanning")
            assert app.scan_status == "Scanning"

            # Progress
            app.update_scan_progress(60)
            assert app.scan_progress == 60

            # Results table
            app.update_alignment_results([_SAMPLE_RESULT_1, _SAMPLE_RESULT_2])
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 2

            # Demo mode
            app.load_demo_results()
            assert app.is_demo_mode is True
            demo_lbl = app.query_one("#demo-data-label", Label)
            assert demo_lbl.display is True

            # GPU status panel
            app.update_gpu_status("Available", device_name="NVIDIA GeForce RTX 4090")
            gpu_lbl = app.query_one("#gpu-status", Label)
            assert "Available" in str(gpu_lbl.render())

            # Benchmark panel (using test data, not real measurements)
            app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
            cpu_lbl = app.query_one("#cpu-benchmark-time", Label)
            assert "200.000 ms" in str(cpu_lbl.render())

    _run(_inner())


def test_benchmark_does_not_auto_populate_on_startup() -> None:
    """Verify benchmark fields are Not run / Not available on fresh startup."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            cpu_w = app.query_one("#cpu-benchmark-time", Label)
            gpu_w = app.query_one("#gpu-benchmark-time", Label)
            spd_w = app.query_one("#gpu-benchmark-speedup", Label)
            sta_w = app.query_one("#benchmark-status", Label)

            assert "Not run" in str(cpu_w.render())
            assert "Not run" in str(gpu_w.render())
            assert "Not available" in str(spd_w.render())
            assert "Not run" in str(sta_w.render())

    _run(_inner())


def test_load_demo_results_does_not_populate_benchmark_panel() -> None:
    """Verify calling load_demo_results does NOT auto-populate benchmark fields."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()

            cpu_w = app.query_one("#cpu-benchmark-time", Label)
            gpu_w = app.query_one("#gpu-benchmark-time", Label)
            spd_w = app.query_one("#gpu-benchmark-speedup", Label)
            sta_w = app.query_one("#benchmark-status", Label)

            assert "Not run" in str(cpu_w.render())
            assert "Not run" in str(gpu_w.render())
            assert "Not available" in str(spd_w.render())
            assert "Not run" in str(sta_w.render())

    _run(_inner())


# =============================================================================
# Day 8 Tests: GPU Memory Dashboard Integration
# =============================================================================

# ---------------------------------------------------------------------------
# Sample mock values — manually crafted for testing purposes only.
# These do NOT represent real GPU hardware measurements.
# ---------------------------------------------------------------------------
_MOCK_TOTAL_BYTES_8GB = 8 * 1024 * 1024 * 1024       # 8 GB mock test value
_MOCK_FREE_BYTES_6GB = 6 * 1024 * 1024 * 1024        # 6 GB mock test value
_MOCK_USED_BYTES_2GB = 2 * 1024 * 1024 * 1024        # 2 GB mock expected used value

_MOCK_TOTAL_BYTES_16GB = 16 * 1024 * 1024 * 1024     # 16 GB mock test value
_MOCK_FREE_BYTES_10GB = 10 * 1024 * 1024 * 1024      # 10 GB mock test value
_MOCK_USED_BYTES_6GB = 6 * 1024 * 1024 * 1024        # 6 GB mock expected used value

_MOCK_TOTAL_BYTES_500MB = 500 * 1024 * 1024          # 500 MB mock test value
_MOCK_FREE_BYTES_200MB = 200 * 1024 * 1024           # 200 MB mock test value
_MOCK_USED_BYTES_300MB = 300 * 1024 * 1024           # 300 MB mock expected used value


# ---------------------------------------------------------------------------
# Structure and panel tests — no live app needed
# ---------------------------------------------------------------------------


def test_gpu_memory_panel_can_be_instantiated() -> None:
    """Verify GpuMemoryPanel can be instantiated independently."""
    panel = GpuMemoryPanel()
    assert panel is not None
    assert panel.border_title == "GPU Memory"


def test_gpu_memory_panel_initial_display() -> None:
    """Verify GPU memory panel widgets initially read 'Not checked' and 'Not available'."""
    panel = GpuMemoryPanel()
    assert "Not checked" in str(panel.memory_status_widget.render())
    assert "Not available" in str(panel.total_memory_widget.render())
    assert "Not available" in str(panel.used_memory_widget.render())
    assert "Not available" in str(panel.free_memory_widget.render())


def test_gpu_memory_panel_compose_has_stable_ids() -> None:
    """Verify GpuMemoryPanel yields widgets with the required stable IDs."""
    panel = GpuMemoryPanel()
    composed = {w.id: w for w in panel.compose() if getattr(w, "id", None)}
    assert "gpu-memory-status" in composed
    assert "gpu-memory-total" in composed
    assert "gpu-memory-used" in composed
    assert "gpu-memory-free" in composed


def test_app_has_gpu_memory_panel() -> None:
    """Verify GeneWeaverApp creates a GpuMemoryPanel instance."""
    app = GeneWeaverApp()
    assert hasattr(app, "gpu_memory_panel")
    assert isinstance(app.gpu_memory_panel, GpuMemoryPanel)


def test_update_gpu_memory_method_exists() -> None:
    """Verify GeneWeaverApp exposes update_gpu_memory as a callable."""
    app = GeneWeaverApp()
    assert hasattr(app, "update_gpu_memory")
    assert callable(app.update_gpu_memory)


# ---------------------------------------------------------------------------
# Initial display tests (app-level query_one)
# ---------------------------------------------------------------------------


def test_initial_gpu_memory_display() -> None:
    """Verify all GPU memory widgets initially display 'Not checked' and 'Not available'."""
    app = GeneWeaverApp()
    status_w = app.query_one("#gpu-memory-status")
    total_w = app.query_one("#gpu-memory-total")
    used_w = app.query_one("#gpu-memory-used")
    free_w = app.query_one("#gpu-memory-free")

    assert "Not checked" in str(status_w.render())
    assert "Not available" in str(total_w.render())
    assert "Not available" in str(used_w.render())
    assert "Not available" in str(free_w.render())

    assert app.gpu_memory_status == "Not checked"
    assert app.gpu_memory_total is None
    assert app.gpu_memory_used is None
    assert app.gpu_memory_free is None


# ---------------------------------------------------------------------------
# Memory updates, calculations, and formatting
# ---------------------------------------------------------------------------


def test_updating_total_gpu_memory() -> None:
    """Verify updating total GPU memory formats and displays correctly."""
    app = GeneWeaverApp()
    app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)

    total_w = app.query_one("#gpu-memory-total")
    assert "8.00 GB" in str(total_w.render())
    assert app.gpu_memory_total == _MOCK_TOTAL_BYTES_8GB


def test_updating_free_gpu_memory() -> None:
    """Verify updating free GPU memory formats and displays correctly."""
    app = GeneWeaverApp()
    app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)

    free_w = app.query_one("#gpu-memory-free")
    assert "6.00 GB" in str(free_w.render())
    assert app.gpu_memory_free == _MOCK_FREE_BYTES_6GB


def test_correct_used_memory_calculation() -> None:
    """Verify used GPU memory is calculated correctly as total minus free."""
    app = GeneWeaverApp()

    # Case 1: 8 GB total - 6 GB free = 2 GB used
    app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)
    used_w = app.query_one("#gpu-memory-used")
    assert "2.00 GB" in str(used_w.render())
    assert app.gpu_memory_used == _MOCK_USED_BYTES_2GB

    # Case 2: 500 MB total - 200 MB free = 300 MB used
    app.update_gpu_memory(_MOCK_FREE_BYTES_200MB, _MOCK_TOTAL_BYTES_500MB)
    assert "300.00 MB" in str(used_w.render())
    assert app.gpu_memory_used == _MOCK_USED_BYTES_300MB

    # Case 3: 8 GB total - 8 GB free = 0 bytes used
    app.update_gpu_memory(_MOCK_TOTAL_BYTES_8GB, _MOCK_TOTAL_BYTES_8GB)
    assert "0 B" in str(used_w.render())
    assert app.gpu_memory_used == 0


def test_update_gpu_memory_sets_status_available() -> None:
    """Verify updating GPU memory sets GPU memory status to 'Available'."""
    app = GeneWeaverApp()
    app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)

    status_w = app.query_one("#gpu-memory-status")
    assert "Available" in str(status_w.render())
    assert app.gpu_memory_status == "Available"


def test_human_readable_memory_formatting() -> None:
    """Verify format_bytes utility and widget display use appropriate units such as MB or GB."""
    # Direct utility test across unit scales
    assert format_bytes(0) == "0 B"
    assert format_bytes(512) == "512 B"
    assert format_bytes(1024) == "1.00 KB"
    assert format_bytes(1536) == "1.50 KB"
    assert format_bytes(1024 * 1024) == "1.00 MB"
    assert format_bytes(500 * 1024 * 1024) == "500.00 MB"
    assert format_bytes(1024 * 1024 * 1024) == "1.00 GB"
    assert format_bytes(8 * 1024 * 1024 * 1024) == "8.00 GB"
    assert format_bytes(24 * 1024 * 1024 * 1024) == "24.00 GB"
    assert format_bytes(1024 * 1024 * 1024 * 1024) == "1.00 TB"

    # In-dashboard formatting check
    app = GeneWeaverApp()
    app.update_gpu_memory(_MOCK_FREE_BYTES_200MB, _MOCK_TOTAL_BYTES_500MB)
    assert "MB" in str(app.query_one("#gpu-memory-total").render())
    assert "MB" in str(app.query_one("#gpu-memory-free").render())
    assert "MB" in str(app.query_one("#gpu-memory-used").render())

    app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)
    assert "GB" in str(app.query_one("#gpu-memory-total").render())
    assert "GB" in str(app.query_one("#gpu-memory-free").render())
    assert "GB" in str(app.query_one("#gpu-memory-used").render())


# ---------------------------------------------------------------------------
# GPU unavailable case
# ---------------------------------------------------------------------------


def test_gpu_unavailable_case() -> None:
    """Verify update_gpu_memory(None, None) displays 'Not available' and status 'Unavailable'."""
    app = GeneWeaverApp()

    # Pre-populate with valid mock values first to ensure it actually updates to unavailable
    app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)
    assert app.gpu_memory_status == "Available"

    # Now transition to unavailable
    app.update_gpu_memory(None, None)

    status_w = app.query_one("#gpu-memory-status")
    total_w = app.query_one("#gpu-memory-total")
    used_w = app.query_one("#gpu-memory-used")
    free_w = app.query_one("#gpu-memory-free")

    assert "Unavailable" in str(status_w.render())
    assert "Not available" in str(total_w.render())
    assert "Not available" in str(used_w.render())
    assert "Not available" in str(free_w.render())

    assert app.gpu_memory_status == "Unavailable"
    assert app.gpu_memory_total is None
    assert app.gpu_memory_used is None
    assert app.gpu_memory_free is None

    # Must NOT fabricate numerical byte strings
    assert "GB" not in str(total_w.render())
    assert "GB" not in str(free_w.render())
    assert "GB" not in str(used_w.render())


# ---------------------------------------------------------------------------
# Input validation tests (ValueError cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("neg_free", [-1, -1024, -1048576, -8589934592])
def test_reject_negative_free_memory(neg_free: int) -> None:
    """Verify negative free memory values raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="negative"):
        app.update_gpu_memory(neg_free, _MOCK_TOTAL_BYTES_8GB)


@pytest.mark.parametrize("neg_total", [-1, -1024, -1048576, -8589934592])
def test_reject_negative_total_memory(neg_total: int) -> None:
    """Verify negative total memory values raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="negative"):
        app.update_gpu_memory(1024, neg_total)


def test_reject_both_negative_memory_values() -> None:
    """Verify both memory values negative raises ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="negative"):
        app.update_gpu_memory(-1024, -2048)


def test_reject_total_memory_equal_to_zero() -> None:
    """Verify total memory equal to zero raises ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="zero"):
        app.update_gpu_memory(0, 0)


def test_reject_free_memory_greater_than_total() -> None:
    """Verify free memory greater than total memory raises ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="greater than total"):
        app.update_gpu_memory(_MOCK_TOTAL_BYTES_8GB + 1024, _MOCK_TOTAL_BYTES_8GB)


def test_reject_only_one_missing_memory_value() -> None:
    """Verify providing only one None value raises ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="Both free_bytes and total_bytes"):
        app.update_gpu_memory(None, _MOCK_TOTAL_BYTES_8GB)

    with pytest.raises(ValueError, match="Both free_bytes and total_bytes"):
        app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, None)


@pytest.mark.parametrize(
    "invalid_free, invalid_total",
    [
        ("6000000000", _MOCK_TOTAL_BYTES_8GB),
        (_MOCK_FREE_BYTES_6GB, "8000000000"),
        (True, _MOCK_TOTAL_BYTES_8GB),
        (_MOCK_FREE_BYTES_6GB, False),
        (6442450944.5, _MOCK_TOTAL_BYTES_8GB),
        (_MOCK_FREE_BYTES_6GB, 8589934592.0),
        ([1024], _MOCK_TOTAL_BYTES_8GB),
        (_MOCK_FREE_BYTES_6GB, {"total": 8589934592}),
    ],
)
def test_reject_invalid_memory_types(invalid_free, invalid_total) -> None:
    """Verify non-integer/boolean memory types raise ValueError."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_gpu_memory(invalid_free, invalid_total)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Multiple updates and lifecycle
# ---------------------------------------------------------------------------


def test_updating_memory_information_multiple_times() -> None:
    """Verify update_gpu_memory can be called multiple times correctly replacing values."""
    app = GeneWeaverApp()

    # 1. First update: 8GB total, 6GB free -> 2GB used
    app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)
    assert app.gpu_memory_status == "Available"
    assert "8.00 GB" in str(app.query_one("#gpu-memory-total").render())
    assert "2.00 GB" in str(app.query_one("#gpu-memory-used").render())
    assert "6.00 GB" in str(app.query_one("#gpu-memory-free").render())

    # 2. Second update: 16GB total, 10GB free -> 6GB used
    app.update_gpu_memory(_MOCK_FREE_BYTES_10GB, _MOCK_TOTAL_BYTES_16GB)
    assert app.gpu_memory_status == "Available"
    assert "16.00 GB" in str(app.query_one("#gpu-memory-total").render())
    assert "6.00 GB" in str(app.query_one("#gpu-memory-used").render())
    assert "10.00 GB" in str(app.query_one("#gpu-memory-free").render())

    # 3. Third update: Unavailable
    app.update_gpu_memory(None, None)
    assert app.gpu_memory_status == "Unavailable"
    assert "Not available" in str(app.query_one("#gpu-memory-total").render())
    assert "Not available" in str(app.query_one("#gpu-memory-used").render())
    assert "Not available" in str(app.query_one("#gpu-memory-free").render())

    # 4. Fourth update: 500MB total, 200MB free -> 300MB used
    app.update_gpu_memory(_MOCK_FREE_BYTES_200MB, _MOCK_TOTAL_BYTES_500MB)
    assert app.gpu_memory_status == "Available"
    assert "500.00 MB" in str(app.query_one("#gpu-memory-total").render())
    assert "300.00 MB" in str(app.query_one("#gpu-memory-used").render())
    assert "200.00 MB" in str(app.query_one("#gpu-memory-free").render())


# ---------------------------------------------------------------------------
# Dashboard behavior / Isolation / Anti-fabrication tests
# ---------------------------------------------------------------------------


def test_gpu_memory_not_auto_generated_on_startup() -> None:
    """Verify GPU memory is never fabricated or auto-generated on startup."""
    app = GeneWeaverApp()
    assert app.gpu_memory_status == "Not checked"
    status_w = app.query_one("#gpu-memory-status")
    assert "Not checked" in str(status_w.render())
    assert "Available" not in str(status_w.render())

    for widget_id in ("#gpu-memory-total", "#gpu-memory-used", "#gpu-memory-free"):
        w = app.query_one(widget_id)
        assert "Not available" in str(w.render())


def test_load_demo_results_does_not_affect_gpu_memory() -> None:
    """Verify calling load_demo_results does NOT modify GPU memory values."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()

            status_w = app.query_one("#gpu-memory-status", Label)
            total_w = app.query_one("#gpu-memory-total", Label)
            used_w = app.query_one("#gpu-memory-used", Label)
            free_w = app.query_one("#gpu-memory-free", Label)

            assert "Not checked" in str(status_w.render())
            assert "Not available" in str(total_w.render())
            assert "Not available" in str(used_w.render())
            assert "Not available" in str(free_w.render())
    _run(_inner())


def test_update_gpu_status_does_not_affect_gpu_memory() -> None:
    """Verify update_gpu_status is completely independent of GPU memory section."""
    app = GeneWeaverApp()
    app.update_gpu_status("Available", device_name="NVIDIA GeForce RTX 4080")

    gpu_status_w = app.query_one("#gpu-status")
    assert "Available" in str(gpu_status_w.render())

    # GPU memory section must remain untouched
    mem_status_w = app.query_one("#gpu-memory-status")
    assert "Not checked" in str(mem_status_w.render())
    assert app.gpu_memory_status == "Not checked"


def test_gpu_memory_widget_ids_do_not_collide() -> None:
    """Verify GPU memory widget IDs do not collide with any existing dashboard IDs."""
    app = GeneWeaverApp()
    top_level = list(app.compose())

    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(
            widget,
            (
                ProjectStatusPanel,
                GpuStatusPanel,
                GpuMemoryPanel,
                ProcessingInfoPanel,
                ResultsPanel,
                BenchmarkResultsPanel,
            ),
        ):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for w in top_level:
        collect_ids(w)

    assert "gpu-memory-status" in all_ids
    assert "gpu-memory-total" in all_ids
    assert "gpu-memory-used" in all_ids
    assert "gpu-memory-free" in all_ids
    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs: {all_ids}"


# ---------------------------------------------------------------------------
# Live running app test
# ---------------------------------------------------------------------------


def test_gpu_memory_in_running_app() -> None:
    """Verify GPU memory updates and display behave correctly in a live running app."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # Check initial state
            status_w = app.query_one("#gpu-memory-status", Label)
            total_w = app.query_one("#gpu-memory-total", Label)
            used_w = app.query_one("#gpu-memory-used", Label)
            free_w = app.query_one("#gpu-memory-free", Label)

            assert "Not checked" in str(status_w.render())
            assert "Not available" in str(total_w.render())
            assert "Not available" in str(used_w.render())
            assert "Not available" in str(free_w.render())

            # Update with mock measurements
            app.update_gpu_memory(_MOCK_FREE_BYTES_6GB, _MOCK_TOTAL_BYTES_8GB)
            assert "Available" in str(status_w.render())
            assert "8.00 GB" in str(total_w.render())
            assert "2.00 GB" in str(used_w.render())
            assert "6.00 GB" in str(free_w.render())

            # Transition to unavailable
            app.update_gpu_memory(None, None)
            assert "Unavailable" in str(status_w.render())
            assert "Not available" in str(total_w.render())
            assert "Not available" in str(used_w.render())
            assert "Not available" in str(free_w.render())

    _run(_inner())


def test_existing_dashboard_features_unaffected_by_gpu_memory_section() -> None:
    """Verify all existing dashboard features work together with GPU memory section."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # 1. Scan status
            app.update_scan_status("Scanning")
            assert app.scan_status == "Scanning"

            # 2. Progress
            app.update_scan_progress(80)
            assert app.scan_progress == 80

            # 3. Results table
            app.update_alignment_results([_SAMPLE_RESULT_1])
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 1

            # 4. GPU status panel
            app.update_gpu_status("Available", device_name="NVIDIA RTX 4090")
            gpu_w = app.query_one("#gpu-status", Label)
            assert "Available" in str(gpu_w.render())

            # 5. Benchmark results panel
            app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
            cpu_bench = app.query_one("#cpu-benchmark-time", Label)
            assert "200.000 ms" in str(cpu_bench.render())

            # 6. GPU memory section
            app.update_gpu_memory(_MOCK_FREE_BYTES_10GB, _MOCK_TOTAL_BYTES_16GB)
            mem_status_w = app.query_one("#gpu-memory-status", Label)
            mem_total_w = app.query_one("#gpu-memory-total", Label)
            mem_used_w = app.query_one("#gpu-memory-used", Label)
            mem_free_w = app.query_one("#gpu-memory-free", Label)

            assert "Available" in str(mem_status_w.render())
            assert "16.00 GB" in str(mem_total_w.render())
            assert "6.00 GB" in str(mem_used_w.render())
            assert "10.00 GB" in str(mem_free_w.render())

            # 7. Demo mode
            app.load_demo_results()
            assert app.is_demo_mode is True
            demo_lbl = app.query_one("#demo-data-label", Label)
            assert demo_lbl.display is True

            # Check that GPU memory was not overwritten by demo mode
            assert "16.00 GB" in str(mem_total_w.render())

    _run(_inner())



# =============================================================================
# Day 9 Tests: GPU Diagnostics Integration
# =============================================================================

# ---------------------------------------------------------------------------
# Sample GPU diagnostics dictionaries — manually crafted for testing only.
# These do NOT represent real GPU hardware measurements.
# ---------------------------------------------------------------------------

_SAMPLE_DIAG_AVAILABLE = {
    "available": True,
    "device_name": "NVIDIA GeForce RTX 9000 (SAMPLE)",   # sample name only
    "free_bytes": 6 * 1024 * 1024 * 1024,                # 6 GB — sample value
    "total_bytes": 8 * 1024 * 1024 * 1024,               # 8 GB — sample value
    "used_bytes": 2 * 1024 * 1024 * 1024,                # 2 GB — sample value (total - free)
    "message": "GPU detected and ready (sample diagnostic)",
}

_SAMPLE_DIAG_UNAVAILABLE = {
    "available": False,
    "device_name": None,
    "free_bytes": None,
    "total_bytes": None,
    "used_bytes": None,
    "message": "No GPU detected on this machine (sample diagnostic)",
}

_SAMPLE_DIAG_AVAILABLE_ALT = {
    "available": True,
    "device_name": "AMD Radeon RX 9700 (SAMPLE)",         # sample name only
    "free_bytes": 10 * 1024 * 1024 * 1024,               # 10 GB — sample value
    "total_bytes": 16 * 1024 * 1024 * 1024,              # 16 GB — sample value
    "used_bytes": 6 * 1024 * 1024 * 1024,                # 6 GB — sample value
    "message": "Alternate GPU sample diagnostic",
}


# ---------------------------------------------------------------------------
# Method existence
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_method_exists() -> None:
    """Verify GeneWeaverApp exposes update_gpu_diagnostics as a callable."""
    app = GeneWeaverApp()
    assert hasattr(app, "update_gpu_diagnostics")
    assert callable(app.update_gpu_diagnostics)


# ---------------------------------------------------------------------------
# Initial GPU display before any diagnostics call
# ---------------------------------------------------------------------------


def test_initial_gpu_diagnostics_display() -> None:
    """Verify GPU status and memory widgets show correct initial state before update_gpu_diagnostics is called."""
    app = GeneWeaverApp()

    # GPU status panel
    status_w = app.query_one("#gpu-status")
    device_w = app.query_one("#gpu-device")
    assert "Not checked" in str(status_w.render())
    assert "Not detected" in str(device_w.render())

    # GPU memory panel
    mem_status_w = app.query_one("#gpu-memory-status")
    mem_total_w = app.query_one("#gpu-memory-total")
    mem_used_w = app.query_one("#gpu-memory-used")
    mem_free_w = app.query_one("#gpu-memory-free")
    assert "Not checked" in str(mem_status_w.render())
    assert "Not available" in str(mem_total_w.render())
    assert "Not available" in str(mem_used_w.render())
    assert "Not available" in str(mem_free_w.render())


# ---------------------------------------------------------------------------
# GPU available path
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_when_available_sets_status() -> None:
    """Verify update_gpu_diagnostics sets GPU status to Available when available=True."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)

    status_w = app.query_one("#gpu-status")
    assert "Available" in str(status_w.render())


def test_update_gpu_diagnostics_when_available_shows_device_name() -> None:
    """Verify update_gpu_diagnostics displays the correct device name when GPU is available."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)

    device_w = app.query_one("#gpu-device")
    assert "NVIDIA GeForce RTX 9000 (SAMPLE)" in str(device_w.render())


def test_update_gpu_diagnostics_when_available_shows_free_memory() -> None:
    """Verify free GPU memory is displayed correctly when GPU is available."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)

    free_w = app.query_one("#gpu-memory-free")
    assert "6.00 GB" in str(free_w.render())


def test_update_gpu_diagnostics_when_available_shows_total_memory() -> None:
    """Verify total GPU memory is displayed correctly when GPU is available."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)

    total_w = app.query_one("#gpu-memory-total")
    assert "8.00 GB" in str(total_w.render())


def test_update_gpu_diagnostics_when_available_shows_used_memory() -> None:
    """Verify used GPU memory is displayed correctly when GPU is available."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)

    used_w = app.query_one("#gpu-memory-used")
    assert "2.00 GB" in str(used_w.render())


def test_update_gpu_diagnostics_when_available_stores_message() -> None:
    """Verify the diagnostic message is stored on the app instance when GPU is available."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)

    assert hasattr(app, "_last_gpu_diagnostics_message")
    assert "GPU detected and ready (sample diagnostic)" in app._last_gpu_diagnostics_message


# ---------------------------------------------------------------------------
# GPU unavailable path
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_when_unavailable_sets_status() -> None:
    """Verify update_gpu_diagnostics sets GPU status to Unavailable when available=False."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_UNAVAILABLE)

    status_w = app.query_one("#gpu-status")
    assert "Unavailable" in str(status_w.render())


def test_update_gpu_diagnostics_when_unavailable_shows_not_detected_for_device() -> None:
    """Verify GPU device shows 'Not detected' when GPU is unavailable."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_UNAVAILABLE)

    device_w = app.query_one("#gpu-device")
    assert "Not detected" in str(device_w.render())


def test_update_gpu_diagnostics_when_unavailable_shows_not_available_for_memory() -> None:
    """Verify all memory widgets show 'Not available' when GPU is unavailable."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_UNAVAILABLE)

    total_w = app.query_one("#gpu-memory-total")
    used_w = app.query_one("#gpu-memory-used")
    free_w = app.query_one("#gpu-memory-free")

    assert "Not available" in str(total_w.render())
    assert "Not available" in str(used_w.render())
    assert "Not available" in str(free_w.render())


def test_update_gpu_diagnostics_when_unavailable_stores_message() -> None:
    """Verify the diagnostic message is stored on the app instance when GPU is unavailable."""
    app = GeneWeaverApp()
    app.update_gpu_diagnostics(_SAMPLE_DIAG_UNAVAILABLE)

    assert hasattr(app, "_last_gpu_diagnostics_message")
    assert "No GPU detected on this machine (sample diagnostic)" in app._last_gpu_diagnostics_message


def test_update_gpu_diagnostics_clears_previous_gpu_info_on_unavailable() -> None:
    """Verify switching from available to unavailable clears old GPU device name and memory."""
    app = GeneWeaverApp()

    # First mark as available
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)
    device_w = app.query_one("#gpu-device")
    assert "NVIDIA GeForce RTX 9000 (SAMPLE)" in str(device_w.render())

    # Then switch to unavailable — old info must be gone
    app.update_gpu_diagnostics(_SAMPLE_DIAG_UNAVAILABLE)

    status_w = app.query_one("#gpu-status")
    assert "Unavailable" in str(status_w.render())
    assert "NVIDIA GeForce RTX 9000 (SAMPLE)" not in str(device_w.render())
    assert "Not detected" in str(device_w.render())

    total_w = app.query_one("#gpu-memory-total")
    used_w = app.query_one("#gpu-memory-used")
    free_w = app.query_one("#gpu-memory-free")
    assert "Not available" in str(total_w.render())
    assert "Not available" in str(used_w.render())
    assert "Not available" in str(free_w.render())


# ---------------------------------------------------------------------------
# Validation: missing fields
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_rejects_missing_available_field() -> None:
    """Verify ValueError is raised when 'available' is missing from diagnostics dict."""
    app = GeneWeaverApp()
    incomplete = dict(_SAMPLE_DIAG_AVAILABLE)
    del incomplete["available"]
    with pytest.raises(ValueError, match="available"):
        app.update_gpu_diagnostics(incomplete)


def test_update_gpu_diagnostics_rejects_missing_device_name_field() -> None:
    """Verify ValueError is raised when 'device_name' is missing from diagnostics dict."""
    app = GeneWeaverApp()
    incomplete = dict(_SAMPLE_DIAG_AVAILABLE)
    del incomplete["device_name"]
    with pytest.raises(ValueError, match="device_name"):
        app.update_gpu_diagnostics(incomplete)


def test_update_gpu_diagnostics_rejects_missing_free_bytes_field() -> None:
    """Verify ValueError is raised when 'free_bytes' is missing from diagnostics dict."""
    app = GeneWeaverApp()
    incomplete = dict(_SAMPLE_DIAG_AVAILABLE)
    del incomplete["free_bytes"]
    with pytest.raises(ValueError, match="free_bytes"):
        app.update_gpu_diagnostics(incomplete)


def test_update_gpu_diagnostics_rejects_missing_total_bytes_field() -> None:
    """Verify ValueError is raised when 'total_bytes' is missing from diagnostics dict."""
    app = GeneWeaverApp()
    incomplete = dict(_SAMPLE_DIAG_AVAILABLE)
    del incomplete["total_bytes"]
    with pytest.raises(ValueError, match="total_bytes"):
        app.update_gpu_diagnostics(incomplete)


def test_update_gpu_diagnostics_rejects_missing_used_bytes_field() -> None:
    """Verify ValueError is raised when 'used_bytes' is missing from diagnostics dict."""
    app = GeneWeaverApp()
    incomplete = dict(_SAMPLE_DIAG_AVAILABLE)
    del incomplete["used_bytes"]
    with pytest.raises(ValueError, match="used_bytes"):
        app.update_gpu_diagnostics(incomplete)


def test_update_gpu_diagnostics_rejects_missing_message_field() -> None:
    """Verify ValueError is raised when 'message' is missing from diagnostics dict."""
    app = GeneWeaverApp()
    incomplete = dict(_SAMPLE_DIAG_AVAILABLE)
    del incomplete["message"]
    with pytest.raises(ValueError, match="message"):
        app.update_gpu_diagnostics(incomplete)


def test_update_gpu_diagnostics_rejects_empty_dict() -> None:
    """Verify ValueError is raised when an empty dict is passed."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics({})


# ---------------------------------------------------------------------------
# Validation: invalid 'available' values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_available", [1, 0, "true", "false", None, 1.0, [], {}])
def test_update_gpu_diagnostics_rejects_non_bool_available(bad_available) -> None:
    """Verify ValueError is raised when 'available' is not a strict boolean."""
    app = GeneWeaverApp()
    diag = dict(_SAMPLE_DIAG_AVAILABLE)
    diag["available"] = bad_available
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


# ---------------------------------------------------------------------------
# Validation: invalid memory values (available=True)
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_rejects_negative_free_bytes() -> None:
    """Verify ValueError is raised for negative free_bytes when GPU is available."""
    app = GeneWeaverApp()
    diag = dict(_SAMPLE_DIAG_AVAILABLE)
    diag["free_bytes"] = -1
    diag["used_bytes"] = diag["total_bytes"] - diag["free_bytes"]  # would be wrong anyway
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


def test_update_gpu_diagnostics_rejects_negative_total_bytes() -> None:
    """Verify ValueError is raised for negative total_bytes when GPU is available."""
    app = GeneWeaverApp()
    diag = dict(_SAMPLE_DIAG_AVAILABLE)
    diag["total_bytes"] = -1
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


def test_update_gpu_diagnostics_rejects_negative_used_bytes() -> None:
    """Verify ValueError is raised for negative used_bytes when GPU is available."""
    app = GeneWeaverApp()
    diag = dict(_SAMPLE_DIAG_AVAILABLE)
    diag["used_bytes"] = -1
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


def test_update_gpu_diagnostics_rejects_free_greater_than_total() -> None:
    """Verify ValueError is raised when free_bytes > total_bytes."""
    app = GeneWeaverApp()
    total = 4 * 1024 * 1024 * 1024    # 4 GB — sample value
    free = 6 * 1024 * 1024 * 1024     # 6 GB > total — invalid sample
    diag = {
        "available": True,
        "device_name": "Sample GPU",
        "total_bytes": total,
        "free_bytes": free,
        "used_bytes": 0,               # doesn't matter — free > total is caught first
        "message": "sample",
    }
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


# ---------------------------------------------------------------------------
# Validation: incorrect used_bytes calculation
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_rejects_incorrect_used_bytes_calculation() -> None:
    """Verify ValueError is raised when used_bytes != total_bytes - free_bytes."""
    app = GeneWeaverApp()
    total = 8 * 1024 * 1024 * 1024     # 8 GB — sample value
    free = 6 * 1024 * 1024 * 1024      # 6 GB — sample value
    wrong_used = 1 * 1024 * 1024 * 1024   # 1 GB — wrong (should be 2 GB)
    diag = {
        "available": True,
        "device_name": "Sample GPU",
        "total_bytes": total,
        "free_bytes": free,
        "used_bytes": wrong_used,       # intentionally incorrect — test value only
        "message": "sample",
    }
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


# ---------------------------------------------------------------------------
# Validation: unavailable with non-None values
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_rejects_non_none_device_when_unavailable() -> None:
    """Verify ValueError is raised when device_name is not None for an unavailable GPU."""
    app = GeneWeaverApp()
    diag = dict(_SAMPLE_DIAG_UNAVAILABLE)
    diag["device_name"] = "Some GPU"   # must be None when unavailable
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


def test_update_gpu_diagnostics_rejects_non_none_memory_when_unavailable() -> None:
    """Verify ValueError is raised when memory values are not None for an unavailable GPU."""
    app = GeneWeaverApp()
    diag = dict(_SAMPLE_DIAG_UNAVAILABLE)
    diag["free_bytes"] = 1024          # must be None when unavailable
    with pytest.raises(ValueError):
        app.update_gpu_diagnostics(diag)


# ---------------------------------------------------------------------------
# Multiple updates
# ---------------------------------------------------------------------------


def test_update_gpu_diagnostics_multiple_times() -> None:
    """Verify update_gpu_diagnostics can be called repeatedly replacing displayed values."""
    app = GeneWeaverApp()

    # 1. Available with first sample
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)
    assert "Available" in str(app.query_one("#gpu-status").render())
    assert "NVIDIA GeForce RTX 9000 (SAMPLE)" in str(app.query_one("#gpu-device").render())
    assert "8.00 GB" in str(app.query_one("#gpu-memory-total").render())

    # 2. Unavailable — clears previous info
    app.update_gpu_diagnostics(_SAMPLE_DIAG_UNAVAILABLE)
    assert "Unavailable" in str(app.query_one("#gpu-status").render())
    assert "Not detected" in str(app.query_one("#gpu-device").render())
    assert "Not available" in str(app.query_one("#gpu-memory-total").render())

    # 3. Available again with alternate sample
    app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE_ALT)
    assert "Available" in str(app.query_one("#gpu-status").render())
    assert "AMD Radeon RX 9700 (SAMPLE)" in str(app.query_one("#gpu-device").render())
    assert "16.00 GB" in str(app.query_one("#gpu-memory-total").render())
    assert "10.00 GB" in str(app.query_one("#gpu-memory-free").render())
    assert "6.00 GB" in str(app.query_one("#gpu-memory-used").render())


# ---------------------------------------------------------------------------
# Existing dashboard features unaffected
# ---------------------------------------------------------------------------


def test_existing_dashboard_features_unaffected_by_gpu_diagnostics() -> None:
    """Verify all pre-existing dashboard features still work after adding update_gpu_diagnostics."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # Scan status
            app.update_scan_status("Scanning")
            assert app.scan_status == "Scanning"

            # Progress
            app.update_scan_progress(50)
            assert app.scan_progress == 50

            # Results table
            app.update_alignment_results([_SAMPLE_RESULT_1, _SAMPLE_RESULT_2])
            table = app.query_one("#alignment-results-table", DataTable)
            assert table.row_count == 2

            # Demo mode
            app.load_demo_results()
            assert app.is_demo_mode is True
            demo_lbl = app.query_one("#demo-data-label", Label)
            assert demo_lbl.display is True

            # Benchmark panel
            app.update_benchmark_results(_SAMPLE_BENCH_GPU_AVAILABLE)
            cpu_lbl = app.query_one("#cpu-benchmark-time", Label)
            assert "200.000 ms" in str(cpu_lbl.render())

            # GPU diagnostics (available)
            app.update_gpu_diagnostics(_SAMPLE_DIAG_AVAILABLE)
            assert "Available" in str(app.query_one("#gpu-status", Label).render())
            assert "NVIDIA GeForce RTX 9000 (SAMPLE)" in str(app.query_one("#gpu-device", Label).render())
            assert "8.00 GB" in str(app.query_one("#gpu-memory-total", Label).render())

            # GPU diagnostics (unavailable) — previous info cleared
            app.update_gpu_diagnostics(_SAMPLE_DIAG_UNAVAILABLE)
            assert "Unavailable" in str(app.query_one("#gpu-status", Label).render())
            assert "Not available" in str(app.query_one("#gpu-memory-total", Label).render())

    _run(_inner())


# =============================================================================
# Week 3 Day 1 Tests: Distributed Status, Scoring Results, Alignment Layout
# =============================================================================


def test_distributed_status_panel_instantiation_and_initial_state() -> None:
    """Verify DistributedStatusPanel instantiates with safe initial states and no fake workers."""
    panel = DistributedStatusPanel()
    assert panel.border_title == "Distributed Processing"
    assert "Not checked" in str(panel.dask_availability_widget.render())
    assert "Not checked" in str(panel.scheduler_status_widget.render())
    assert "Not available" in str(panel.workers_widget.render())
    assert "Not started" in str(panel.processing_state_widget.render())
    assert "Not available" in str(panel.task_counts_widget.render())


def test_detect_dask_availability_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify detect_dask_availability reports unavailable when dask/distributed are absent."""
    monkeypatch.setattr("src.dashboard.importlib.util.find_spec", lambda name: None)
    info = detect_dask_availability()
    assert info["dask_available"] is False
    assert info["scheduler_available"] is False
    assert info["state"] == "Unavailable"
    assert info["workers"] is None
    assert "unavailable" in info["message"].lower()


def test_detect_dask_availability_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify detect_dask_availability reports available without inventing workers."""
    monkeypatch.setattr("src.dashboard.importlib.util.find_spec", lambda name: object())
    info = detect_dask_availability()
    assert info["dask_available"] is True
    assert info["scheduler_available"] is False
    assert info["state"] == "Idle"
    assert info["workers"] is None


def test_app_unavailable_dask_status_on_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify live dashboard handles unavailable Dask on launch without fake workers."""
    monkeypatch.setattr("src.dashboard.importlib.util.find_spec", lambda name: None)

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            dask_w = app.query_one("#distributed-dask-availability", Label)
            sched_w = app.query_one("#distributed-scheduler-status", Label)
            workers_w = app.query_one("#distributed-workers", Label)
            state_w = app.query_one("#distributed-processing-state", Label)

            assert "Unavailable" in str(dask_w.render())
            assert "Unavailable" in str(sched_w.render())
            assert "Not available" in str(workers_w.render())
            assert "Unavailable" in str(state_w.render())
            assert app.dask_available is False
            assert app.scheduler_available is False

    _run(_inner())


@pytest.mark.parametrize("state", ["Running", "Completed", "Failed"])
def test_update_distributed_status_processing_states(state: str) -> None:
    """Verify Running, Completed, and Failed distributed states update cleanly."""
    app = GeneWeaverApp()
    app.update_distributed_status(
        {
            "dask_available": True,
            "scheduler_available": True,
            "state": state,
            "workers": ["worker-a", "worker-b"],
            "running_tasks": 2 if state == "Running" else 0,
            "completed_tasks": 8 if state == "Completed" else 4,
            "failed_tasks": 1 if state == "Failed" else 0,
            "scheduler_address": "tcp://127.0.0.1:8786",
            "message": f"Pipeline {state.lower()}",
        }
    )

    assert state in str(app.query_one("#distributed-processing-state").render())
    assert "Available" in str(app.query_one("#distributed-dask-availability").render())
    assert "tcp://127.0.0.1:8786" in str(app.query_one("#distributed-scheduler-status").render())
    assert "2 active (worker-a, worker-b)" in str(app.query_one("#distributed-workers").render())
    assert f"Pipeline {state.lower()}" in str(app.query_one("#distributed-status-message").render())


def test_update_distributed_status_rejects_fake_workers_when_unavailable() -> None:
    """Verify active workers cannot be reported when Dask or scheduler is unavailable."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="worker"):
        app.update_distributed_status(
            {
                "dask_available": False,
                "scheduler_available": False,
                "state": "Unavailable",
                "workers": ["fake-worker-1"],
            }
        )

    with pytest.raises(ValueError, match="worker"):
        app.update_distributed_status(
            {
                "dask_available": True,
                "scheduler_available": False,
                "state": "Idle",
                "workers": 4,
            }
        )


def test_scoring_results_panel_empty_state() -> None:
    """Verify Biological Scoring Results shows an empty state initially and after clearing."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            panel = app.query_one("#scoring-results-panel", ScoringResultsPanel)
            assert panel.border_title == "Biological Scoring Results"

            status_w = app.query_one("#scoring-status", Label)
            summary_w = app.query_one("#scoring-summary", Label)
            empty_w = app.query_one("#scoring-empty-state", Label)
            table = app.query_one("#scoring-results-table", DataTable)

            assert "No scoring results available" in str(status_w.render())
            assert "Not available" in str(summary_w.render())
            assert empty_w.display is True
            assert table.row_count == 0
            assert {str(c.label) for c in table.columns.values()} == {
                "Target Sequence",
                "Off-Target Sequence",
                "Mismatch Count",
                "PAM Info",
                "Severity Score",
            }

            # Populate then clear
            app.update_scoring_results(
                [
                    {
                        "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
                        "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
                        "mismatch_count": 1,
                        "pam_info": "NGG (TGG)",
                        "severity_score": 0.425,
                    }
                ]
            )
            assert table.row_count == 1
            assert empty_w.display is False

            app.clear_scoring_results()
            assert table.row_count == 0
            assert empty_w.display is True
            assert "No scoring results available" in str(status_w.render())
            assert "Not available" in str(summary_w.render())

    _run(_inner())


def test_update_scoring_results_displays_all_fields() -> None:
    """Verify target, off-target, mismatch count, PAM info, and severity score render properly."""
    sample_scores = [
        {
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 1,
            "pam_info": "NGG (TGG)",
            "severity_score": 0.65,
        },
        {
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GCGTCCGATCAGAAGAAGAAGGG",
            "mismatch_count": 3,
            "pam_info": "NGG (GGG)",
            "severity_score": 0.125,
        },
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.update_scoring_results(sample_scores)
            table = app.query_one("#scoring-results-table", DataTable)
            assert table.row_count == 2
            row_keys = list(table.rows.keys())

            row0 = [str(table.get_cell(row_keys[0], c)) for c in table.columns]
            assert "GAGTCCGAGCAGAAGAAGAATGG" in row0
            assert "GAGTCCGATCAGAAGAAGAATGG" in row0
            assert "1" in row0
            assert "NGG (TGG)" in row0
            assert "0.6500" in row0

            summary_w = app.query_one("#scoring-summary", Label)
            assert "Scored Sites: 2" in str(summary_w.render())
            assert "0.6500" in str(summary_w.render())

    _run(_inner())


def test_update_scoring_results_validation() -> None:
    """Verify invalid scoring payloads raise ValueError without corrupting state."""
    app = GeneWeaverApp()
    with pytest.raises(ValueError, match="pam_info"):
        app.update_scoring_results(
            [
                {
                    "target_sequence": "ACGTACGT",
                    "off_target_sequence": "ACGTACGT",
                    "mismatch_count": 0,
                    "severity_score": 0.5,
                }
            ]
        )

    with pytest.raises(ValueError, match="severity_score"):
        app.update_scoring_results(
            [
                {
                    "target_sequence": "ACGTACGT",
                    "off_target_sequence": "ACGTACGT",
                    "mismatch_count": 0,
                    "pam_info": "NGG",
                    "severity_score": -0.1,
                }
            ]
        )


def test_load_demo_results_does_not_fabricate_scoring_or_workers() -> None:
    """Verify load_demo_results never invents scoring results or Dask worker counts."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            app.load_demo_results()
            assert app.query_one("#scoring-results-table", DataTable).row_count == 0
            assert app.query_one("#scoring-empty-state", Label).display is True
            assert "Not available" in str(app.query_one("#distributed-workers", Label).render())

    _run(_inner())


def test_alignment_layout_detail_and_keyboard_navigation() -> None:
    """Verify alignment detail view shows target/off-target comparison, mismatch positions, and row navigation."""
    target = "GAGTCCGAGCAGAAGAAGAATGG"
    results = [
        {
            "record_id": "SITE-A",
            "start": 100,
            "end": 123,
            "matched_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 1,
            "mismatch_positions": [8],
        },
        {
            "record_id": "SITE-B",
            "start": 250,
            "end": 273,
            "matched_sequence": "GCGTCCGATCAGAAGAAGAAGGG",
            "mismatch_count": 3,
            "mismatch_positions": [1, 8, 20],
        },
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(100, 36)) as pilot:
            app.update_alignment_results(results, target_sequence=target)

            placeholder = app.query_one("#results-placeholder", Label)
            assert placeholder.display is False
            assert "2 site(s) loaded" in str(app.query_one("#status-alignment-results", Label).render())
            assert "4 total" in str(app.query_one("#status-mismatch-counts", Label).render())

            # Initial selection shows SITE-A
            assert "SITE-A" in str(app.query_one("#alignment-detail-header", Label).render())
            assert target in str(app.query_one("#alignment-target-line", Label).render())
            assert "^" in str(app.query_one("#alignment-match-line", Label).render())
            assert "GAGTCCGATCAGAAGAAGAATGG" in str(app.query_one("#alignment-offtarget-line", Label).render())
            assert "[8]" in str(app.query_one("#alignment-mismatch-info", Label).render())

            # Navigate to second row via keyboard
            table = app.query_one("#alignment-results-table", DataTable)
            table.focus()
            await pilot.press("down")
            await pilot.pause()

            assert "SITE-B" in str(app.query_one("#alignment-detail-header", Label).render())
            assert "[1, 8, 20]" in str(app.query_one("#alignment-mismatch-info", Label).render())

            # Clear restores placeholder and resets detail view
            app.update_alignment_results([])
            assert placeholder.display is True
            assert "None selected" in str(app.query_one("#alignment-detail-header", Label).render())

            # Without target_sequence provided, Target stays 'Not provided' while mismatch markers still show
            app.update_alignment_results([results[0]])
            assert "Not provided" in str(app.query_one("#alignment-target-line", Label).render())
            assert "^" in str(app.query_one("#alignment-match-line", Label).render())

    _run(_inner())


def test_all_week3_day1_widget_ids_unique_across_all_panels() -> None:
    """Verify zero widget ID collisions across all 8 panels and alignment detail children."""
    app = GeneWeaverApp()
    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(
            widget,
            (
                ProjectStatusPanel,
                GpuStatusPanel,
                GpuMemoryPanel,
                DistributedStatusPanel,
                ProcessingInfoPanel,
                ResultsPanel,
                ScoringResultsPanel,
                BenchmarkResultsPanel,
            ),
        ):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for top_w in app.compose():
        collect_ids(top_w)

    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs detected: {all_ids}"
    assert "distributed-status-panel" in all_ids
    assert "scoring-results-panel" in all_ids
    assert "alignment-detail-box" in all_ids


@pytest.mark.parametrize("terminal_size", [(80, 24), (120, 40)])
def test_dashboard_launches_and_renders_cleanly_across_terminal_sizes(
    terminal_size: tuple[int, int],
) -> None:
    """Verify the full dashboard launches, renders all panels, and keeps unique IDs."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=terminal_size) as pilot:
            assert app.query_one("#project-status-panel", ProjectStatusPanel) is not None
            assert app.query_one("#gpu-status-panel", GpuStatusPanel) is not None
            assert app.query_one("#gpu-memory-panel", GpuMemoryPanel) is not None
            assert app.query_one("#distributed-status-panel", DistributedStatusPanel) is not None
            assert app.query_one("#processing-info-panel", ProcessingInfoPanel) is not None
            assert app.query_one("#results-panel", ResultsPanel) is not None
            assert app.query_one("#scoring-results-panel", ScoringResultsPanel) is not None
            assert app.query_one("#benchmark-results-panel", BenchmarkResultsPanel) is not None

            # Verify progress indicator and bindings remain intact
            assert app.query_one("#alignment-progress", ProgressBar).progress == 0
            await pilot.press("d")
            await pilot.pause()

    _run(_inner())


# =============================================================================
# Week 3 Day 2 Tests: Worker Info, Distributed Progress, Biological Scoring
# =============================================================================


def test_dask_worker_availability_count_and_details_display() -> None:
    """Verify worker availability, active worker count, and worker metadata render accurately."""
    app = GeneWeaverApp()
    app.update_distributed_status(
        {
            "dask_available": True,
            "scheduler_available": True,
            "state": "Running",
            "workers": {
                "tcp://10.0.0.1:4001": {"name": "gpu-worker-1", "status": "running", "nthreads": 4},
                "tcp://10.0.0.2:4002": {"name": "gpu-worker-2", "status": "idle", "nthreads": 2},
            },
            "scheduler_address": "tcp://10.0.0.1:8786",
        }
    )

    assert app.active_worker_count == 2
    assert app.worker_availability == "Available"
    assert "Available" in str(app.query_one("#distributed-worker-availability").render())
    assert "2" in str(app.query_one("#distributed-active-workers-count").render())
    details = str(app.query_one("#distributed-worker-details").render())
    assert "gpu-worker-1 (running, 4t)" in details
    assert "gpu-worker-2 (idle, 2t)" in details


def test_dask_zero_workers_and_unavailable_scheduler_handled_gracefully() -> None:
    """Verify 0 active workers and unavailable Dask scheduler show no fake worker data."""
    app = GeneWeaverApp()
    app.update_distributed_status(
        {
            "dask_available": True,
            "scheduler_available": True,
            "state": "Idle",
            "workers": [],
        }
    )
    assert app.active_worker_count == 0
    assert app.worker_availability == "Unavailable"
    assert "Unavailable" in str(app.query_one("#distributed-worker-availability").render())
    assert "0" in str(app.query_one("#distributed-active-workers-count").render())
    assert "No active workers connected" in str(
        app.query_one("#distributed-worker-details").render()
    )

    # Transition to unavailable scheduler
    app.update_distributed_status(
        {
            "dask_available": False,
            "scheduler_available": False,
            "state": "Unavailable",
        }
    )
    assert app.active_worker_count is None
    assert app.worker_availability == "Unavailable"
    assert "Not available" in str(app.query_one("#distributed-active-workers-count").render())
    assert "Not available" in str(app.query_one("#distributed-workers").render())
    assert "Not available" in str(app.query_one("#distributed-worker-details").render())


def test_detect_dask_availability_with_mock_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify detect_dask_availability inspects a supplied Dask client and handles errors."""
    monkeypatch.setattr("src.dashboard.importlib.util.find_spec", lambda name: object())

    class _GoodClient:
        def scheduler_info(self):
            return {
                "address": "tcp://127.0.0.1:8786",
                "workers": {"w1": {"name": "worker-1", "nthreads": 8}},
            }

    info = detect_dask_availability(client=_GoodClient())
    assert info["dask_available"] is True
    assert info["scheduler_available"] is True
    assert info["scheduler_address"] == "tcp://127.0.0.1:8786"
    assert "w1" in info["workers"]

    class _BrokenClient:
        def scheduler_info(self):
            raise RuntimeError("connection refused")

    err_info = detect_dask_availability(client=_BrokenClient())
    assert err_info["dask_available"] is True
    assert err_info["scheduler_available"] is False
    assert err_info["state"] == "Unavailable"
    assert err_info["workers"] is None


def test_distributed_sequence_processing_progress_updates() -> None:
    """Verify distributed progress bar, pending/completed counts, and state transitions advance."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            pb = app.query_one("#distributed-progress-bar", ProgressBar)
            prog_lbl = app.query_one("#distributed-progress-label", Label)
            pending_lbl = app.query_one("#distributed-pending-tasks", Label)
            tasks_lbl = app.query_one("#distributed-task-counts", Label)
            state_lbl = app.query_one("#distributed-processing-state", Label)

            # Initially missing progress
            assert pb.progress == 0
            assert "Not available" in str(prog_lbl.render())
            assert "Not available" in str(pending_lbl.render())

            # Advance through Running (1/4 completed -> 25%)
            app.update_distributed_progress(
                completed_tasks=1,
                pending_tasks=2,
                running_tasks=1,
                failed_tasks=0,
                total_tasks=4,
                state="Running",
            )
            assert app.distributed_progress == 25
            assert pb.progress == 25
            assert "25% (1/4 tasks)" in str(prog_lbl.render())
            assert "2" in str(pending_lbl.render())
            assert "Running: 1 | Completed: 1 | Failed: 0" in str(tasks_lbl.render())
            assert "Running" in str(state_lbl.render())

            # Advance to 75% (3/4 completed)
            app.update_distributed_progress(
                completed_tasks=3,
                pending_tasks=0,
                running_tasks=1,
                failed_tasks=0,
                total_tasks=4,
                state="Running",
            )
            assert pb.progress == 75
            assert "75% (3/4 tasks)" in str(prog_lbl.render())
            assert "0" in str(pending_lbl.render())

            # Completed (4/4 -> 100%)
            app.update_distributed_progress(
                completed_tasks=4,
                pending_tasks=0,
                running_tasks=0,
                failed_tasks=0,
                total_tasks=4,
                state="Completed",
            )
            assert pb.progress == 100
            assert "100% (4/4 tasks)" in str(prog_lbl.render())
            assert "Completed" in str(state_lbl.render())

            # Failed state
            app.update_distributed_progress(
                completed_tasks=2,
                pending_tasks=0,
                running_tasks=0,
                failed_tasks=2,
                total_tasks=4,
                state="Failed",
            )
            assert "Failed" in str(state_lbl.render())
            assert "Failed: 2" in str(tasks_lbl.render())

    _run(_inner())


def test_distributed_progress_handles_missing_information_safely() -> None:
    """Verify missing distributed progress/task fields render 'Not available' without error."""
    app = GeneWeaverApp()
    app.update_distributed_progress(state="Running")
    assert app.distributed_progress is None
    assert "Not available" in str(app.query_one("#distributed-progress-label").render())
    assert "Not available" in str(app.query_one("#distributed-pending-tasks").render())
    assert "Not available" in str(app.query_one("#distributed-task-counts").render())
    assert app.query_one("#distributed-progress-bar", ProgressBar).progress == 0

    with pytest.raises(ValueError, match="progress"):
        app.update_distributed_progress(progress=150)

    with pytest.raises(ValueError, match="pending_tasks"):
        app.update_distributed_progress(pending_tasks=-1)


def test_scoring_detail_view_values_pam_and_no_invented_classification() -> None:
    """Verify scoring detail view displays mismatch counts, PAM, supplied scores, and invents nothing."""
    sample_scores = [
        {
            "record_id": "OFF-001",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 1,
            "mismatch_positions": [8],
            "pam_info": "NGG (TGG)",
            "severity_score": 0.65,
            "cfd_score": 0.712,
        },
        {
            "record_id": "OFF-002",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GCGTCCGATCAGAAGAAGAANAG",
            "mismatch_count": 3,
            "pam_info": None,
            "severity_score": None,
        },
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(110, 40)) as pilot:
            app.update_scoring_results(sample_scores)

            # Row 0 detail view
            assert "OFF-001" in str(app.query_one("#scoring-detail-header", Label).render())
            pam_mm_text = str(app.query_one("#scoring-detail-pam-mismatch", Label).render())
            assert "Mismatches: 1" in pam_mm_text
            assert "[8]" in pam_mm_text
            assert "PAM: NGG (TGG)" in pam_mm_text

            scores_text = str(app.query_one("#scoring-detail-scores", Label).render())
            assert "Severity: 0.6500" in scores_text
            assert "CFD: 0.7120" in scores_text
            assert "Classification:" not in scores_text
            assert "Risk:" not in scores_text

            # Navigate to row 1 with missing PAM and None score
            scoring_table = app.query_one("#scoring-results-table", DataTable)
            scoring_table.focus()
            await pilot.press("down")
            await pilot.pause()

            assert "OFF-002" in str(app.query_one("#scoring-detail-header", Label).render())
            assert "PAM: Unavailable" in str(
                app.query_one("#scoring-detail-pam-mismatch", Label).render()
            )
            assert "Severity: Not available" in str(
                app.query_one("#scoring-detail-scores", Label).render()
            )

            # Clearing restores empty state and resets detail view
            app.clear_scoring_results()
            assert app.query_one("#scoring-empty-state", Label).display is True
            assert "None selected" in str(
                app.query_one("#scoring-detail-header", Label).render()
            )

    _run(_inner())


def test_all_week3_day2_widget_ids_unique() -> None:
    """Verify zero widget ID collisions across all panels including Day 2 widgets."""
    app = GeneWeaverApp()
    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(
            widget,
            (
                ProjectStatusPanel,
                GpuStatusPanel,
                GpuMemoryPanel,
                DistributedStatusPanel,
                ProcessingInfoPanel,
                ResultsPanel,
                ScoringResultsPanel,
                BenchmarkResultsPanel,
            ),
        ):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for top_w in app.compose():
        collect_ids(top_w)

    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs detected: {all_ids}"
    for expected_id in (
        "distributed-worker-availability",
        "distributed-active-workers-count",
        "distributed-worker-details",
        "distributed-pending-tasks",
        "distributed-progress-label",
        "distributed-progress-bar",
        "scoring-detail-box",
        "scoring-detail-header",
        "scoring-detail-pam-mismatch",
        "scoring-detail-scores",
    ):
        assert expected_id in all_ids


# =============================================================================
# Week 3 Day 3 Tests: Off-Target Ranking, Candidate Details, Status & Errors
# =============================================================================


def test_rank_scoring_results_orders_by_score_and_tiebreaks_by_mismatches() -> None:
    """Verify ranking sorts descending by score, ascending by mismatches on ties, and unscored last."""
    candidates = [
        {
            "record_id": "LOW-SCORE",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GCGTCCGATCAGAAGAAGAAGGG",
            "mismatch_count": 3,
            "pam_info": "NGG (GGG)",
            "severity_score": 0.15,
        },
        {
            "record_id": "UNSCORED",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGAGCAGAAGAAGAANAG",
            "mismatch_count": 1,
            "pam_info": None,
            "severity_score": None,
        },
        {
            "record_id": "TIE-MORE-MM",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 2,
            "pam_info": "NGG (TGG)",
            "severity_score": 0.75,
        },
        {
            "record_id": "TIE-FEWER-MM",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 1,
            "pam_info": "NGG (TGG)",
            "severity_score": 0.75,
        },
    ]

    ranked = rank_scoring_results(candidates)
    assert [r["record_id"] for r in ranked] == [
        "TIE-FEWER-MM",
        "TIE-MORE-MM",
        "LOW-SCORE",
        "UNSCORED",
    ]
    assert ranked[0]["_display_rank"] == 1
    assert ranked[1]["_display_rank"] == 2
    assert ranked[2]["_display_rank"] == 3
    assert ranked[3]["_display_rank"] is None


def test_offtarget_ranking_display_and_navigation_in_running_app() -> None:
    """Verify ranked leaderboard, sorted DataTable, and candidate detail updates in live app."""
    unsorted_scores = [
        {
            "record_id": "CAND-LOW",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GCGTCCGATCAGAAGAAGAAGGG",
            "mismatch_count": 3,
            "mismatch_positions": [1, 8, 20],
            "pam_info": "NGG (GGG)",
            "severity_score": 0.21,
        },
        {
            "record_id": "CAND-TOP",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 1,
            "mismatch_positions": [8],
            "pam_info": "NGG (TGG)",
            "pam_valid": True,
            "pam_score": 1.0,
            "severity_score": 0.89,
            "cfd_score": 0.91,
            "start": 10500,
            "end": 10523,
            "strand": "+",
        },
        {
            "record_id": "CAND-MID",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAGAGG",
            "mismatch_count": 2,
            "mismatch_positions": [8, 19],
            "pam_info": "NAG (AGG)",
            "pam_valid": False,
            "severity_score": 0.45,
        },
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(110, 42)) as pilot:
            app.update_scoring_results(unsorted_scores)

            # Ranking leaderboard displays #1 CAND-TOP before #2 CAND-MID and #3 CAND-LOW
            ranking_header = str(app.query_one("#scoring-ranking-header", Label).render())
            ranking_list = str(app.query_one("#scoring-ranking-list", Label).render())
            assert "Top 3 of 3" in ranking_header
            assert "#1 CAND-TOP" in ranking_list
            assert "#2 CAND-MID" in ranking_list
            assert "#3 CAND-LOW" in ranking_list
            assert ranking_list.index("#1 CAND-TOP") < ranking_list.index("#2 CAND-MID")
            assert ranking_list.index("#2 CAND-MID") < ranking_list.index("#3 CAND-LOW")

            # Table rows are sorted in ranked order
            table = app.query_one("#scoring-results-table", DataTable)
            row_keys = list(table.rows.keys())
            assert len(row_keys) == 3
            row0_cells = [str(table.get_cell(row_keys[0], c)) for c in table.columns]
            row1_cells = [str(table.get_cell(row_keys[1], c)) for c in table.columns]
            row2_cells = [str(table.get_cell(row_keys[2], c)) for c in table.columns]
            assert "0.8900" in row0_cells
            assert "0.4500" in row1_cells
            assert "0.2100" in row2_cells

            # Candidate detail view shows Rank #1, coordinates, alignment, mismatch positions, PAM, and scores
            header_txt = str(app.query_one("#scoring-detail-header", Label).render())
            align_txt = str(app.query_one("#scoring-detail-alignment", Label).render())
            pam_mm_txt = str(app.query_one("#scoring-detail-pam-mismatch", Label).render())
            scores_txt = str(app.query_one("#scoring-detail-scores", Label).render())

            assert "Rank #1 of 3" in header_txt
            assert "CAND-TOP" in header_txt
            assert "10500..10523" in header_txt
            assert "^" in align_txt
            assert "Mismatches: 1" in pam_mm_txt
            assert "[8]" in pam_mm_txt
            assert "1-based: [9]" in pam_mm_txt
            assert "NGG (TGG) [Valid]" in pam_mm_txt
            assert "PAM score: 1.0000" in pam_mm_txt
            assert "Severity: 0.8900" in scores_txt
            assert "CFD: 0.9100" in scores_txt

            # Navigate to Rank #2 candidate
            table.focus()
            await pilot.press("down")
            await pilot.pause()

            header_txt2 = str(app.query_one("#scoring-detail-header", Label).render())
            pam_mm_txt2 = str(app.query_one("#scoring-detail-pam-mismatch", Label).render())
            assert "Rank #2 of 3" in header_txt2
            assert "CAND-MID" in header_txt2
            assert "[8, 19]" in pam_mm_txt2
            assert "NAG (AGG) [Invalid]" in pam_mm_txt2

    _run(_inner())


def test_scoring_handles_missing_fields_safely_without_fabricating_scores() -> None:
    """Verify missing score, PAM, mismatch count, and sequence fields render safely with incomplete status."""
    partial_candidates = [
        {
            "record_id": "PARTIAL-CFD-ONLY",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_positions": [8],
            "cfd_score": 0.52,
        },
        {
            "record_id": "PARTIAL-NO-SCORE",
            "off_target_sequence": "GCGTCCGATCAGAAGAAGAAGGG",
            "mismatch_count": 3,
            # target_sequence, mismatch_positions, pam_info, and severity_score omitted
        },
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(110, 40)) as pilot:
            app.update_scoring_results(partial_candidates, allow_incomplete=True)

            status_txt = str(app.query_one("#scoring-status", Label).render())
            banner = app.query_one("#scoring-error-banner", Label)
            ranking_txt = str(app.query_one("#scoring-ranking-list", Label).render())
            table = app.query_one("#scoring-results-table", DataTable)

            assert "Incomplete scoring results" in status_txt
            assert banner.display is True
            assert "missing score, PAM, or mismatch fields" in str(banner.render())
            assert table.row_count == 2

            # CFD-only candidate ranks first; completely unscored candidate is marked Unranked
            assert "#1 PARTIAL-CFD-ONLY" in ranking_txt
            assert "Unranked PARTIAL-NO-SCORE" in ranking_txt
            assert "Not available" in ranking_txt
            assert "PAM: Unavailable" in ranking_txt

            # Inspect Row 0 (CFD-only, missing severity_score, mismatch_count, PAM)
            assert "CFD Score: 0.5200" in str(
                app.query_one("#scoring-detail-header", Label).render()
            )
            assert "Mismatches: Not available (pos: [8])" in str(
                app.query_one("#scoring-detail-pam-mismatch", Label).render()
            )
            assert "Severity: Not available | CFD: 0.5200" in str(
                app.query_one("#scoring-detail-scores", Label).render()
            )

            # Inspect Row 1 (no score, mismatch_count=3 without positions)
            table.focus()
            await pilot.press("down")
            await pilot.pause()

            assert "Unranked" in str(
                app.query_one("#scoring-detail-header", Label).render()
            )
            assert "positions not provided" in str(
                app.query_one("#scoring-detail-pam-mismatch", Label).render()
            )
            assert "PAM: Unavailable" in str(
                app.query_one("#scoring-detail-pam-mismatch", Label).render()
            )

    _run(_inner())


def test_empty_scoring_results_distinguishes_initial_completed_and_failed_states() -> None:
    """Verify empty results display clearly for initial, clean 0-match completion, and failure states."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test() as pilot:
            # 1. Clean completion with 0 off-target matches
            app.update_pipeline_results(
                {
                    "status": "completed",
                    "scoring_results": [],
                    "completed_tasks": 4,
                    "failed_tasks": 0,
                    "total_tasks": 4,
                }
            )
            assert app.scan_status == "Completed"
            assert app.query_one("#scoring-empty-state", Label).display is True
            assert "0 off-target candidates found" in str(
                app.query_one("#scoring-status", Label).render()
            )
            assert app.query_one("#scoring-error-banner", Label).display is False

            # 2. Failed run clears misleading completion and shows meaningful error
            app.update_pipeline_results(
                {
                    "status": "failed",
                    "error_message": "CUDA worker crashed during scoring step",
                    "completed_tasks": 0,
                    "failed_tasks": 4,
                    "total_tasks": 4,
                }
            )
            assert app.scan_status == "Failed"
            assert "Failed" in str(app.query_one("#scoring-status", Label).render())
            assert app.query_one("#scoring-error-banner", Label).display is True
            assert "CUDA worker crashed during scoring step" in str(
                app.query_one("#scoring-error-banner", Label).render()
            )
            assert "Ranking unavailable because processing or scoring failed" in str(
                app.query_one("#scoring-ranking-list", Label).render()
            )

            # 3. Explicit clear_scoring_results restores clean initial empty state
            app.clear_scoring_results()
            assert "No scoring results available" in str(
                app.query_one("#scoring-status", Label).render()
            )
            assert app.query_one("#scoring-error-banner", Label).display is False

    _run(_inner())


def test_distributed_task_failure_prevents_misleading_completed_status() -> None:
    """Verify failed or incomplete distributed task counts override misleading 'Completed' state."""
    app = GeneWeaverApp()

    # Case 1: Caller passes state="Completed" even though 2 tasks failed and 0 completed
    app.update_distributed_status(
        {
            "dask_available": True,
            "scheduler_available": True,
            "state": "Completed",
            "workers": ["w1"],
            "completed_tasks": 0,
            "failed_tasks": 2,
            "total_tasks": 2,
        }
    )
    assert app.distributed_state == "Failed"
    assert "Failed" in str(app.query_one("#distributed-processing-state").render())
    assert "Completed" not in str(app.query_one("#distributed-processing-state").render())
    assert "2 distributed task(s) failed" in str(
        app.query_one("#distributed-status-message").render()
    )
    assert app.query_one("#distributed-error-message").display is True

    # Case 2: Caller passes state="Completed" with partial completion (3 of 5 tasks)
    app.update_distributed_progress(
        completed_tasks=3,
        pending_tasks=0,
        running_tasks=0,
        failed_tasks=2,
        total_tasks=5,
        state="Completed",
    )
    assert app.distributed_state == "Incomplete"
    assert "Incomplete" in str(app.query_one("#distributed-processing-state").render())
    assert app.query_one("#distributed-error-message").display is True
    assert "2 distributed task(s) failed" in str(
        app.query_one("#distributed-error-message").render()
    )

    # Case 3: Subsequent healthy completion clears the error banner
    app.update_distributed_progress(
        completed_tasks=5,
        pending_tasks=0,
        running_tasks=0,
        failed_tasks=0,
        total_tasks=5,
        state="Completed",
        message="All 5 tasks succeeded",
    )
    assert app.distributed_state == "Completed"
    assert "Completed" in str(app.query_one("#distributed-processing-state").render())
    assert app.query_one("#distributed-error-message").display is False


def test_scan_status_failed_and_incomplete_show_processing_error_banner() -> None:
    """Verify ProcessingInfoPanel shows errors on Failed/Incomplete and clears on Completed."""
    app = GeneWeaverApp()

    app.update_scan_status("Failed", message="Worker lost connection")
    assert app.scan_status == "Failed"
    assert app.query_one("#processing-error-message").display is True
    assert "Worker lost connection" in str(
        app.query_one("#processing-error-message").render()
    )
    assert "Failed" in str(app.query_one("#processing-status-message").render())

    app.update_scan_status("Incomplete", message="2 of 5 batches timed out")
    assert app.scan_status == "Incomplete"
    assert app.query_one("#processing-error-message").display is True
    assert "2 of 5 batches timed out" in str(
        app.query_one("#processing-error-message").render()
    )

    app.update_scan_status("Completed")
    assert app.scan_status == "Completed"
    assert app.query_one("#processing-error-message").display is False
    assert "Completed successfully" in str(
        app.query_one("#processing-status-message").render()
    )


def test_all_week3_day3_widget_ids_unique() -> None:
    """Verify zero widget ID collisions including all Week 3 Day 3 widgets."""
    app = GeneWeaverApp()
    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(
            widget,
            (
                ProjectStatusPanel,
                GpuStatusPanel,
                GpuMemoryPanel,
                DistributedStatusPanel,
                ProcessingInfoPanel,
                ResultsPanel,
                ScoringResultsPanel,
                BenchmarkResultsPanel,
            ),
        ):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for top_w in app.compose():
        collect_ids(top_w)

    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs detected: {all_ids}"
    for expected_id in (
        "processing-status-message",
        "processing-error-message",
        "distributed-error-message",
        "scoring-error-banner",
        "scoring-ranking-box",
        "scoring-ranking-header",
        "scoring-ranking-list",
        "scoring-detail-alignment",
    ):
        assert expected_id in all_ids


def test_scoring_ranking_and_details_with_dict_pam_and_alt_scores() -> None:
    """Verify ranking and detail views handle dict PAM payloads, chromosome coords, and alt score keys."""
    candidates = [
        {
            "record_id": "ALT-SECOND",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 1,
            "mismatch_positions": [8],
            "pam_info": {"type": "NAG", "sequence": "AGG", "valid": False, "score": 0.25},
            "risk_score": 0.35,
            "chromosome": "chr2",
            "start": 200,
            "end": 223,
        },
        {
            "record_id": "ALT-FIRST",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "mismatch_count": 0,
            "pam_info": {"type": "NGG", "sequence": "TGG", "valid": True, "score": 1.0},
            "mit_score": 0.92,
            "chromosome": "chr17",
            "start": 41200,
            "end": 41223,
            "strand": "-",
        },
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(110, 42)) as pilot:
            app.update_scoring_results(candidates, allow_incomplete=True)

            ranking_txt = str(app.query_one("#scoring-ranking-list", Label).render())
            assert "#1 ALT-FIRST" in ranking_txt
            assert "#2 ALT-SECOND" in ranking_txt
            assert ranking_txt.index("#1 ALT-FIRST") < ranking_txt.index("#2 ALT-SECOND")
            assert "0.9200 (MIT)" in ranking_txt
            assert "NGG (TGG) [Valid]" in ranking_txt

            header_txt = str(app.query_one("#scoring-detail-header", Label).render())
            pam_mm_txt = str(app.query_one("#scoring-detail-pam-mismatch", Label).render())
            scores_txt = str(app.query_one("#scoring-detail-scores", Label).render())
            assert "chr17:41200..41223" in header_txt
            assert "strand -" in header_txt
            assert "MIT Score: 0.9200" in header_txt
            assert "NGG (TGG) [Valid] | PAM score: 1.0000" in pam_mm_txt
            assert "MIT: 0.9200" in scores_txt

    _run(_inner())


def test_pipeline_incomplete_scoring_avoids_misleading_completed_message() -> None:
    """Verify completed pipeline with missing candidate scoring fields flags Incomplete cleanly."""
    app = GeneWeaverApp()
    app.update_pipeline_results(
        {
            "status": "completed",
            "scoring_results": [
                {
                    "record_id": "SITE-INCOMPLETE",
                    "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
                    "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
                    "mismatch_count": 1,
                    "pam_info": None,
                    "severity_score": None,
                }
            ],
        }
    )

    assert app.scan_status == "Incomplete"
    proc_status = str(app.query_one("#processing-status-message", Label).render())
    assert "Incomplete" in proc_status
    assert "Completed successfully" not in proc_status
    assert app.query_one("#processing-error-message", Label).display is True


def test_pipeline_distributed_state_failed_overrides_missing_top_level_status() -> None:
    """Verify distributed_status.state='Failed' surfaces failure even without top-level status/counts."""
    app = GeneWeaverApp()
    app.update_pipeline_results(
        {
            "distributed_status": {
                "dask_available": True,
                "scheduler_available": True,
                "state": "Failed",
                "error_message": "Scheduler lost all CUDA workers",
            }
        }
    )

    assert app.scan_status == "Failed"
    assert app.distributed_state == "Failed"
    assert "Scheduler lost all CUDA workers" in str(
        app.query_one("#processing-error-message", Label).render()
    )
    assert "Scheduler lost all CUDA workers" in str(
        app.query_one("#distributed-error-message", Label).render()
    )
    assert "Scheduler lost all CUDA workers" in str(
        app.query_one("#scoring-error-banner", Label).render()
    )


def test_incomplete_partial_scoring_status_without_missing_fields() -> None:
    """Verify status='incomplete' with complete candidate fields reports partial results accurately."""
    app = GeneWeaverApp()
    app.update_scoring_results(
        [
            {
                "record_id": "PARTIAL-COMPLETE-FIELDS",
                "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
                "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
                "mismatch_count": 1,
                "pam_info": "NGG (TGG)",
                "severity_score": 0.42,
            }
        ],
        status="incomplete",
        allow_incomplete=True,
    )

    status_txt = str(app.query_one("#scoring-status", Label).render())
    banner_txt = str(app.query_one("#scoring-error-banner", Label).render())
    assert "partial site(s) loaded" in status_txt
    assert "0 missing" not in status_txt
    assert "partial scoring results" in banner_txt


def test_unmounted_pipeline_scoring_syncs_on_mount() -> None:
    """Verify pipeline scoring loaded before mount syncs into DataTable once mounted."""
    async def _inner():
        app = GeneWeaverApp()
        app.update_pipeline_results(
            {
                "status": "completed",
                "scoring_results": [
                    {
                        "record_id": "PREMOUNT-1",
                        "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
                        "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
                        "mismatch_count": 1,
                        "pam_info": "NGG (TGG)",
                        "severity_score": 0.77,
                    }
                ],
            }
        )
        async with app.run_test(size=(110, 40)) as pilot:
            table = app.query_one("#scoring-results-table", DataTable)
            assert table.row_count == 1
            assert "PREMOUNT-1" in str(app.query_one("#scoring-ranking-list", Label).render())

    _run(_inner())


# =============================================================================
# Week 3 Day 4 Tests: Candidate Filtering, Sorting, and Summary Statistics
# =============================================================================


_SAMPLE_DAY4_CANDIDATES: list[dict] = [
    {
        "record_id": "SITE-HIGH-EXACT",
        "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
        "off_target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
        "mismatch_count": 0,
        "mismatch_positions": [],
        "pam_info": "NGG (TGG)",
        "severity_score": 0.96,
        "severity_classification": "High",
    },
    {
        "record_id": "SITE-HIGH-1MM",
        "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
        "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
        "mismatch_count": 1,
        "mismatch_positions": [8],
        "pam_info": "NGG (TGG)",
        "severity_score": 0.82,
        "risk_level": "High",
    },
    {
        "record_id": "SITE-MOD-2MM",
        "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
        "off_target_sequence": "GAGTCCGATCAGAAGAAGAGAGG",
        "mismatch_count": 2,
        "mismatch_positions": [8, 19],
        "pam_info": "NAG (AGG)",
        "severity_score": 0.44,
        "severity_classification": "Moderate",
    },
    {
        "record_id": "SITE-LOW-3MM",
        "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
        "off_target_sequence": "GCGTCCGATCAGAAGAAGAAGGG",
        "mismatch_count": 3,
        "mismatch_positions": [1, 8, 20],
        "pam_info": "NGG (GGG)",
        "severity_score": 0.14,
        "risk_level": "Low",
    },
]


def test_available_risk_and_mismatch_extraction_uses_actual_results_only() -> None:
    """Verify available risk classifications and mismatch counts come strictly from actual data."""
    assert get_available_risk_classifications([]) == []
    assert get_available_mismatch_counts([]) == []

    no_risk_candidates = [
        {
            "record_id": "NO-RISK-1",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 2,
            "pam_info": "NGG",
            "severity_score": 0.5,
        }
    ]
    assert get_available_risk_classifications(no_risk_candidates) == []
    assert get_available_mismatch_counts(no_risk_candidates) == [2]

    # Orders risk classifications by highest max score down without hardcoding labels
    assert get_available_risk_classifications(_SAMPLE_DAY4_CANDIDATES) == [
        "High",
        "Moderate",
        "Low",
    ]
    assert get_available_mismatch_counts(_SAMPLE_DAY4_CANDIDATES) == [0, 1, 2, 3]


def test_filter_scoring_results_by_risk_and_mismatch_count() -> None:
    """Verify filtering by risk classification, exact mismatch count, bounds, and missing values."""
    high_only = filter_scoring_results(_SAMPLE_DAY4_CANDIDATES, risk_classification="high")
    assert [c["record_id"] for c in high_only] == ["SITE-HIGH-EXACT", "SITE-HIGH-1MM"]

    mm_one = filter_scoring_results(_SAMPLE_DAY4_CANDIDATES, mismatch_count=1)
    assert [c["record_id"] for c in mm_one] == ["SITE-HIGH-1MM"]

    zero_mm = filter_scoring_results(_SAMPLE_DAY4_CANDIDATES, mismatch_count=0)
    assert [c["record_id"] for c in zero_mm] == ["SITE-HIGH-EXACT"]

    combined = filter_scoring_results(
        _SAMPLE_DAY4_CANDIDATES, risk_classification="High", mismatch_count=1
    )
    assert [c["record_id"] for c in combined] == ["SITE-HIGH-1MM"]

    ranged = filter_scoring_results(
        _SAMPLE_DAY4_CANDIDATES, min_mismatches=1, max_mismatches=2
    )
    assert [c["record_id"] for c in ranged] == ["SITE-HIGH-1MM", "SITE-MOD-2MM"]

    partial = [
        {"record_id": "HAS-ALL", "mismatch_count": 1, "risk_level": "High", "severity_score": 0.8},
        {"record_id": "MISSING-BOTH", "mismatch_count": None, "severity_score": None},
    ]
    assert [c["record_id"] for c in filter_scoring_results(partial, risk_classification="__unclassified__")] == [
        "MISSING-BOTH"
    ]
    assert [c["record_id"] for c in filter_scoring_results(partial, mismatch_count="__missing__")] == [
        "MISSING-BOTH"
    ]

    with pytest.raises(ValueError, match="mismatch_count"):
        filter_scoring_results(_SAMPLE_DAY4_CANDIDATES, mismatch_count=-1)
    with pytest.raises(ValueError, match="min_mismatches"):
        filter_scoring_results(_SAMPLE_DAY4_CANDIDATES, min_mismatches=3, max_mismatches=1)


def test_sort_scoring_results_consistent_with_scoring_semantics() -> None:
    """Verify highest_risk, lowest_risk, and mismatch sorts honor scoring semantics and missing scores."""
    mixed = [
        {"record_id": "LOW", "mismatch_count": 3, "severity_score": 0.15},
        {"record_id": "UNSCORED", "mismatch_count": 1, "severity_score": None},
        {"record_id": "TIE-MORE-MM", "mismatch_count": 2, "severity_score": 0.75},
        {"record_id": "TIE-FEWER-MM", "mismatch_count": 1, "severity_score": 0.75},
        {"record_id": "MISSING-MM", "mismatch_count": None, "severity_score": 0.90},
    ]

    highest = sort_scoring_results(mixed, sort_by="highest_risk")
    assert [c["record_id"] for c in highest] == [
        "MISSING-MM",
        "TIE-FEWER-MM",
        "TIE-MORE-MM",
        "LOW",
        "UNSCORED",
    ]

    # Lowest risk first: lowest numeric score first, more mismatches lower risk on tie, unscored still last
    lowest = sort_scoring_results(mixed, sort_by="lowest_risk")
    assert [c["record_id"] for c in lowest] == [
        "LOW",
        "TIE-MORE-MM",
        "TIE-FEWER-MM",
        "MISSING-MM",
        "UNSCORED",
    ]

    mm_asc = sort_scoring_results(mixed, sort_by="mismatches_asc")
    assert [c["record_id"] for c in mm_asc] == [
        "TIE-FEWER-MM",
        "UNSCORED",
        "TIE-MORE-MM",
        "LOW",
        "MISSING-MM",
    ]

    mm_desc = sort_scoring_results(mixed, sort_by="mismatches_desc")
    assert [c["record_id"] for c in mm_desc] == [
        "LOW",
        "TIE-MORE-MM",
        "TIE-FEWER-MM",
        "UNSCORED",
        "MISSING-MM",
    ]

    with pytest.raises(ValueError, match="Unsupported sort option"):
        sort_scoring_results(mixed, sort_by="invalid_order")


def test_compute_candidate_summary_handles_full_partial_and_empty_results() -> None:
    """Verify summary stats calculate totals, risk counts, and mismatch stats safely."""
    empty = compute_candidate_summary([])
    assert empty["total_candidates"] == 0
    assert empty["scored_candidates"] == 0
    assert empty["risk_counts"] == {}
    assert empty["mismatch_stats"]["known_count"] == 0
    assert empty["mismatch_stats"]["total"] is None
    assert empty["mismatch_stats"]["min"] is None
    assert empty["mismatch_stats"]["max"] is None
    assert empty["mismatch_stats"]["average"] is None
    assert empty["score_stats"]["max"] is None

    full = compute_candidate_summary(_SAMPLE_DAY4_CANDIDATES)
    assert full["total_candidates"] == 4
    assert full["scored_candidates"] == 4
    assert full["unscored_candidates"] == 0
    assert full["risk_counts"] == {"High": 2, "Moderate": 1, "Low": 1}
    assert full["unclassified_candidates"] == 0
    assert full["mismatch_stats"]["known_count"] == 4
    assert full["mismatch_stats"]["total"] == 6
    assert full["mismatch_stats"]["min"] == 0
    assert full["mismatch_stats"]["max"] == 3
    assert full["mismatch_stats"]["average"] == pytest.approx(1.5)
    assert full["mismatch_stats"]["exact_match_count"] == 1
    assert full["mismatch_stats"]["by_count"] == {0: 1, 1: 1, 2: 1, 3: 1}
    assert full["score_stats"]["min"] == pytest.approx(0.14)
    assert full["score_stats"]["max"] == pytest.approx(0.96)

    partial = compute_candidate_summary(
        [
            {"record_id": "P1", "mismatch_count": 2, "severity_score": 0.5, "risk_level": "Medium"},
            {"record_id": "P2", "mismatch_count": None, "severity_score": None},
        ]
    )
    assert partial["total_candidates"] == 2
    assert partial["scored_candidates"] == 1
    assert partial["unscored_candidates"] == 1
    assert partial["risk_counts"] == {"Medium": 1}
    assert partial["unclassified_candidates"] == 1
    assert partial["mismatch_stats"]["known_count"] == 1
    assert partial["mismatch_stats"]["missing_count"] == 1
    assert partial["mismatch_stats"]["average"] == pytest.approx(2.0)


def test_dashboard_interactive_filtering_sorting_summary_and_reset() -> None:
    """Verify interactive filter/sort controls, summary labels, 0-match filter, and reset in live app."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(115, 48)) as pilot:
            # Empty initial state
            assert "Total Candidates: 0" in str(app.query_one("#scoring-summary-totals", Label).render())
            assert "None (no candidates loaded)" in str(
                app.query_one("#scoring-summary-risks", Label).render()
            )
            assert "Not available" in str(
                app.query_one("#scoring-summary-mismatches", Label).render()
            )

            # Load pipeline candidates in unsorted order
            app.update_scoring_results(list(reversed(_SAMPLE_DAY4_CANDIDATES)))
            await pilot.pause()

            table = app.query_one("#scoring-results-table", DataTable)
            assert table.row_count == 4
            totals_txt = str(app.query_one("#scoring-summary-totals", Label).render())
            risks_txt = str(app.query_one("#scoring-summary-risks", Label).render())
            mm_txt = str(app.query_one("#scoring-summary-mismatches", Label).render())
            assert "Total Candidates: 4" in totals_txt
            assert "High: 2 | Moderate: 1 | Low: 1" in risks_txt
            assert "Total: 6 | Min: 0 | Max: 3 | Avg: 1.50" in mm_txt
            assert "Exact (0 mm): 1" in mm_txt

            # Interactive sort: switch to lowest_risk via Select widget
            sort_select = app.query_one("#scoring-sort-select", Select)
            sort_select.value = "lowest_risk"
            await pilot.pause()

            assert [r["record_id"] for r in app.filtered_scoring_results] == [
                "SITE-LOW-3MM",
                "SITE-MOD-2MM",
                "SITE-HIGH-1MM",
                "SITE-HIGH-EXACT",
            ]
            assert "SITE-LOW-3MM" in str(
                app.query_one("#scoring-detail-header", Label).render()
            )
            # Biological rank #4 is preserved on lowest-risk candidate
            assert "Rank #4 of 4" in str(
                app.query_one("#scoring-detail-header", Label).render()
            )

            # Interactive risk filter: High
            risk_select = app.query_one("#scoring-filter-risk", Select)
            risk_select.value = "High"
            await pilot.pause()

            assert table.row_count == 2
            assert [r["record_id"] for r in app.filtered_scoring_results] == [
                "SITE-HIGH-1MM",
                "SITE-HIGH-EXACT",
            ]
            assert "Showing: 2 of 4" in str(
                app.query_one("#scoring-summary-totals", Label).render()
            )

            # Interactive mismatch filter creating a 0-match intersection (High + 3 mismatches)
            mm_select = app.query_one("#scoring-filter-mismatch", Select)
            mm_select.value = "exact:3"
            await pilot.pause()

            assert table.row_count == 0
            empty_lbl = app.query_one("#scoring-empty-state", Label)
            assert empty_lbl.display is True
            assert "Showing 0 of 4" in str(empty_lbl.render())
            assert "None selected" in str(
                app.query_one("#scoring-detail-header", Label).render()
            )
            # Overall pipeline risk summary remains intact
            assert "High: 2 | Moderate: 1 | Low: 1" in str(
                app.query_one("#scoring-summary-risks", Label).render()
            )

            # Click Reset Filters button
            reset_btn = app.query_one("#scoring-reset-filters", Button)
            reset_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click("#scoring-reset-filters")
            await pilot.pause()
            assert table.row_count == 4
            assert empty_lbl.display is False

    _run(_inner())


def test_dashboard_does_not_invent_risk_labels_when_missing() -> None:
    """Verify missing risk classifications never produce hardcoded labels in filters or summaries."""
    unclassified_only = [
        {
            "record_id": "UNCL-1",
            "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
            "mismatch_count": 1,
            "pam_info": "NGG (TGG)",
            "severity_score": 0.72,
        }
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(110, 42)) as pilot:
            app.update_scoring_results(unclassified_only)
            await pilot.pause()

            assert app.get_available_risk_classifications() == []
            risks_txt = str(app.query_one("#scoring-summary-risks", Label).render())
            assert "Not reported" in risks_txt
            for forbidden in ("High", "Medium", "Moderate", "Low"):
                assert forbidden not in risks_txt

            risk_select = app.query_one("#scoring-filter-risk", Select)
            # Only the All option exists; no fabricated risk categories
            assert len(risk_select._options) == 1

    _run(_inner())


def test_unmounted_filter_and_sort_persist_after_mount() -> None:
    """Verify filters and sort set before mount stay applied once the Textual app mounts."""
    async def _inner():
        app = GeneWeaverApp()
        app.update_scoring_results(_SAMPLE_DAY4_CANDIDATES)
        app.set_candidate_filters(risk_classification="High")
        app.set_candidate_sort("mismatches_desc")

        async with app.run_test(size=(115, 48)) as pilot:
            await pilot.pause()
            assert [r["record_id"] for r in app.filtered_scoring_results] == [
                "SITE-HIGH-1MM",
                "SITE-HIGH-EXACT",
            ]
            assert app.query_one("#scoring-results-table", DataTable).row_count == 2
            assert app.query_one("#scoring-filter-risk", Select).value == "High"
            assert app.query_one("#scoring-sort-select", Select).value == "mismatches_desc"

    _run(_inner())


def test_all_week3_day4_widget_ids_unique() -> None:
    """Verify zero widget ID collisions including all Week 3 Day 4 summary and control widgets."""
    app = GeneWeaverApp()
    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(
            widget,
            (
                ProjectStatusPanel,
                GpuStatusPanel,
                GpuMemoryPanel,
                DistributedStatusPanel,
                ProcessingInfoPanel,
                ResultsPanel,
                ScoringResultsPanel,
                BenchmarkResultsPanel,
            ),
        ):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for top_w in app.compose():
        collect_ids(top_w)

    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs detected: {all_ids}"
    for expected_id in (
        "scoring-summary-stats-box",
        "scoring-summary-totals",
        "scoring-summary-risks",
        "scoring-summary-mismatches",
        "scoring-controls-box",
        "scoring-controls-status",
        "scoring-filter-row",
        "scoring-sort-row",
        "scoring-filter-risk",
        "scoring-filter-mismatch",
        "scoring-sort-select",
        "scoring-reset-filters",
    ):
        assert expected_id in all_ids
    assert set(CANDIDATE_SORT_OPTIONS.keys()) == {
        "highest_risk",
        "lowest_risk",
        "mismatches_asc",
        "mismatches_desc",
    }


# =============================================================================
# Week 4 Day 6 Tests: DNA Mismatch Visualization, Mismatch Details & Comparison
# =============================================================================


def test_dna_mismatch_visualization_matching_and_mismatching_highlights() -> None:
    """Verify matching and mismatching positions are highlighted in both guide and target."""
    from textual.content import Content

    guide = "GAGTCCGAGCAGAAGAAGAATGG"
    target = "GCGTCCGATCAGAAGAAGAAGGG"  # diffs at 1 (A->C), 8 (G->T), 20 (T->G)

    analysis = _analyze_sequence_alignment(guide, target)
    assert analysis["mismatch_indices"] == [1, 8, 20]
    assert analysis["match_indices"] == set(range(len(guide))) - {1, 8, 20}
    assert analysis["base_diffs"] == [(1, "A", "C"), (8, "G", "T"), (20, "T", "G")]

    styled_guide = _format_highlighted_sequence(
        guide,
        analysis["guide_mismatch_set"],
        match_indices=analysis["match_indices"],
        overlap_len=analysis["overlap_len"],
    )
    styled_target = _format_highlighted_sequence(
        target,
        analysis["target_mismatch_set"],
        match_indices=analysis["match_indices"],
        overlap_len=analysis["overlap_len"],
    )
    assert str(styled_guide) == guide
    assert str(styled_target) == target
    assert any(span.style == "green" for span in styled_guide.spans)
    assert any("bright_red" in str(span.style) for span in styled_guide.spans)
    assert any(span.style == "green" for span in styled_target.spans)
    assert any("bright_red" in str(span.style) for span in styled_target.spans)

    match_line = _build_alignment_match_line(target, set(analysis["mismatch_indices"]), target=guide)
    assert str(match_line) == "|^||||||^|||||||||||^||"
    assert any(span.style == "green" for span in match_line.spans)
    assert any("bright_red" in str(span.style) for span in match_line.spans)

    ruler = _build_position_ruler(len(guide))
    assert len(str(ruler)) == len(guide)
    assert str(ruler).startswith("1")
    assert "5" in str(ruler)
    assert "10" in str(ruler)
    assert "20" in str(ruler)

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(115, 45)) as pilot:
            app.update_scoring_results(
                [
                    {
                        "record_id": "HL-1",
                        "target_sequence": guide,
                        "off_target_sequence": target,
                        "mismatch_count": 3,
                        "pam_info": "NGG (GGG)",
                        "severity_score": 0.42,
                    }
                ]
            )
            table = app.query_one("#scoring-results-table", DataTable)
            row_key = list(table.rows.keys())[0]
            col_keys = list(table.columns.keys())
            guide_cell = table.get_cell(row_key, col_keys[0])
            target_cell = table.get_cell(row_key, col_keys[1])
            assert isinstance(guide_cell, Content)
            assert isinstance(target_cell, Content)
            assert str(guide_cell) == guide
            assert str(target_cell) == target
            assert any(s.style == "green" for s in guide_cell.spans)
            assert any("bright_red" in str(s.style) for s in guide_cell.spans)
            assert any(s.style == "green" for s in target_cell.spans)
            assert any("bright_red" in str(s.style) for s in target_cell.spans)

    _run(_inner())


def test_mismatch_position_details_and_base_diffs() -> None:
    """Verify mismatch count, 0/1-based positions, and base differences render for each candidate."""
    guide = "GAGTCCGAGCAGAAGAAGAATGG"
    candidates = [
        {
            "record_id": "CAND-EXACT",
            "target_sequence": guide,
            "off_target_sequence": guide,
            "mismatch_count": 0,
            "pam_info": "NGG (TGG)",
            "severity_score": 0.98,
            "risk_level": "High",
        },
        {
            "record_id": "CAND-DIFFS",
            "target_sequence": guide,
            "off_target_sequence": "GAGTCCGATCAGAAGAAGAAGGG",  # derived: 8 (G->T), 20 (T->G)
            "mismatch_count": 2,
            # mismatch_positions intentionally omitted to verify derivation from guide vs target
            "pam_info": "NGG (GGG)",
            "severity_score": 0.55,
            "risk_level": "Moderate",
        },
    ]

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(115, 48)) as pilot:
            app.update_scoring_results(candidates)

            ranking_txt = str(app.query_one("#scoring-ranking-list", Label).render())
            # Both candidates display guide and target alongside mismatch details
            assert "#1 CAND-EXACT" in ranking_txt
            assert "#2 CAND-DIFFS" in ranking_txt
            assert "Guide DNA : GAGTCCGAGCAGAAGAAGAATGG" in ranking_txt
            assert "Target DNA: GAGTCCGATCAGAAGAAGAAGGG" in ranking_txt
            assert "|||||||||||||||||||||||" in ranking_txt
            assert "||||||||^|||||||||||^||" in ranking_txt
            assert "Exact match (0 mismatches)" in ranking_txt
            assert "pos: [8, 20] | 1-based: [9, 21]" in ranking_txt
            assert "#9 G→T, #21 T→G" in ranking_txt
            assert "Risk: High" in ranking_txt
            assert "Risk: Moderate" in ranking_txt

            # Navigate to second row and inspect detail box
            table = app.query_one("#scoring-results-table", DataTable)
            table.focus()
            await pilot.press("down")
            await pilot.pause()

            assert "Guide DNA : GAGTCCGAGCAGAAGAAGAATGG" in str(
                app.query_one("#scoring-detail-target", Label).render()
            )
            assert "||||||||^|||||||||||^||" in str(
                app.query_one("#scoring-detail-alignment", Label).render()
            )
            assert "Target DNA: GAGTCCGATCAGAAGAAGAAGGG" in str(
                app.query_one("#scoring-detail-offtarget", Label).render()
            )
            pam_mm_txt = str(app.query_one("#scoring-detail-pam-mismatch", Label).render())
            assert "Mismatches: 2" in pam_mm_txt
            assert "[8, 20]" in pam_mm_txt
            assert "1-based: [9, 21]" in pam_mm_txt
            assert "#9 G→T, #21 T→G" in pam_mm_txt
            assert "Risk: Moderate" in str(
                app.query_one("#scoring-detail-scores", Label).render()
            )

            # ResultsPanel detail view also shows ruler, guide/target, and base diffs
            app.update_alignment_results(
                [
                    {
                        "record_id": "ALN-1",
                        "start": 10,
                        "end": 33,
                        "matched_sequence": "GAGTCCGATCAGAAGAAGAAGGG",
                        "mismatch_count": 2,
                    }
                ],
                target_sequence=guide,
            )
            assert "Guide: GAGTCCGAGCAGAAGAAGAATGG" in str(
                app.query_one("#status-alignment-results", Label).render()
            )
            assert "1···5···10" in str(
                app.query_one("#alignment-ruler-line", Label).render()
            )
            assert "Guide DNA : GAGTCCGAGCAGAAGAAGAATGG" in str(
                app.query_one("#alignment-target-line", Label).render()
            )
            assert "||||||||^|||||||||||^||" in str(
                app.query_one("#alignment-match-line", Label).render()
            )
            mm_info = str(app.query_one("#alignment-mismatch-info", Label).render())
            assert "pos: [8, 20]" in mm_info
            assert "#9 G→T, #21 T→G" in mm_info

    _run(_inner())


def test_different_sequence_lengths_handled_safely() -> None:
    """Verify sequences of different lengths compare overlapping prefix and flag overhang safely."""
    # Case 1: 20-nt guide vs 23-nt target+PAM without explicit mismatch_positions
    guide_short = "GAGTCCGAGCAGAAGAAGAA"
    target_long = "GAGTCCGATCAGAAGAAGAATGG"
    analysis_1 = _analyze_sequence_alignment(guide_short, target_long)
    assert analysis_1["overlap_len"] == 20
    assert analysis_1["length_differs"] is True
    assert analysis_1["mismatch_indices"] == [8]
    assert analysis_1["base_diffs"] == [(8, "G", "T")]

    match_line_1 = _build_alignment_match_line(
        target_long, set(analysis_1["mismatch_indices"]), target=guide_short
    )
    assert str(match_line_1) == "||||||||^|||||||||||???"

    # Case 2: 23-nt guide vs 18-nt truncated target with explicit out-of-range position for target
    guide_long = "GAGTCCGAGCAGAAGAAGAATGG"
    target_short = "GAGTCCGATCAGAAGAAG"
    analysis_2 = _analyze_sequence_alignment(
        guide_long, target_short, mismatch_positions=[8, 20]
    )
    assert analysis_2["guide_mismatch_set"] == {8, 20}
    assert analysis_2["target_mismatch_set"] == {8}
    assert analysis_2["length_differs"] is True

    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(115, 48)) as pilot:
            app.update_scoring_results(
                [
                    {
                        "record_id": "LEN-SHORT-GUIDE",
                        "target_sequence": guide_short,
                        "off_target_sequence": target_long,
                        "mismatch_count": 1,
                        "pam_info": "NGG (TGG)",
                        "severity_score": 0.61,
                    },
                    {
                        "record_id": "LEN-SHORT-TARGET",
                        "target_sequence": guide_long,
                        "off_target_sequence": target_short,
                        "mismatch_count": 2,
                        "mismatch_positions": [8, 20],
                        "pam_info": "Unavailable",
                        "severity_score": 0.30,
                    },
                ]
            )
            ranking_txt = str(app.query_one("#scoring-ranking-list", Label).render())
            assert "||||||||^|||||||||||???" in ranking_txt
            assert "Length diff: Guide 20 nt vs Target 23 nt" in ranking_txt
            assert "||||||||^|||||||||?????" in ranking_txt
            assert "Length diff: Guide 23 nt vs Target 18 nt" in ranking_txt

            pam_mm_txt = str(app.query_one("#scoring-detail-pam-mismatch", Label).render())
            assert "#9 G→T" in pam_mm_txt
            assert "Length diff: Guide 20 nt vs Target 23 nt (3 unaligned nt)" in pam_mm_txt

    _run(_inner())


def test_missing_sequence_and_alignment_data_safely() -> None:
    """Verify missing guide, target, or mismatch data renders safely without fabricating info."""
    async def _inner():
        app = GeneWeaverApp()
        async with app.run_test(size=(115, 48)) as pilot:
            app.update_scoring_results(
                [
                    {
                        "record_id": "NO-GUIDE",
                        "target_sequence": None,
                        "off_target_sequence": "GAGTCCGATCAGAAGAAGAATGG",
                        "mismatch_count": 1,
                        "mismatch_positions": [8],
                        "severity_score": 0.50,
                    },
                    {
                        "record_id": "NO-TARGET",
                        "target_sequence": "GAGTCCGAGCAGAAGAAGAATGG",
                        "off_target_sequence": None,
                        "mismatch_count": None,
                        "mismatch_positions": [8],
                        "severity_score": 0.40,
                    },
                    {
                        "record_id": "NO-SEQS",
                        "severity_score": None,
                    },
                ],
                allow_incomplete=True,
            )
            ranking_txt = str(app.query_one("#scoring-ranking-list", Label).render())
            assert "Guide DNA : Not provided" in ranking_txt
            assert "Target DNA: Not available" in ranking_txt
            assert "········^··············" in ranking_txt
            assert "Position details unavailable" in ranking_txt

            # ResultsPanel also handles None/empty matched_sequence safely
            app.update_alignment_results(
                [
                    {
                        "record_id": "ALN-MISSING",
                        "start": 0,
                        "end": 0,
                        "matched_sequence": None,
                        "mismatch_count": None,
                    }
                ]
            )
            assert "Target DNA: Not available" in str(
                app.query_one("#alignment-offtarget-line", Label).render()
            )
            assert "Mismatches: Not available" in str(
                app.query_one("#alignment-mismatch-info", Label).render()
            )

    _run(_inner())


def test_all_week4_day6_widget_ids_unique() -> None:
    """Verify zero widget ID collisions including Week 4 Day 6 alignment ruler widgets."""
    app = GeneWeaverApp()
    all_ids: list[str] = []

    def collect_ids(widget) -> None:
        if getattr(widget, "id", None):
            all_ids.append(widget.id)
        for child in getattr(widget, "_pending_children", []):
            collect_ids(child)
        if isinstance(
            widget,
            (
                ProjectStatusPanel,
                GpuStatusPanel,
                GpuMemoryPanel,
                DistributedStatusPanel,
                ProcessingInfoPanel,
                ResultsPanel,
                ScoringResultsPanel,
                BenchmarkResultsPanel,
            ),
        ):
            for composed_child in widget.compose():
                collect_ids(composed_child)

    for top_w in app.compose():
        collect_ids(top_w)

    assert len(all_ids) == len(set(all_ids)), f"Duplicate widget IDs detected: {all_ids}"
    assert "alignment-ruler-line" in all_ids
    assert "scoring-detail-ruler" in all_ids
