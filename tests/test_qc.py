"""The QC snapshot: what it refuses to read, and what it refuses to summarise.

Same rule as `test_benchmarks.py` -- no number the audit decides is asserted here.
57 datasets flagged `Fail` on something and 36 on nothing are facts about the
corpus, and restating them in a test would mean re-running the audit failed the
suite rather than changed a published table. What is asserted is that the reader
stops on a file that cannot be a rollup of this shape, that `Unknown` and a blank
stay distinct all the way to the panel, and that the snapshot and the registry
cover the same benchmarks -- which is the join the QC line is rendered from, and
the one thing here that is about this repository rather than about the audit.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, qc

REPO = Path(__file__).resolve().parents[1]


def a_row(**overrides) -> dict[str, str]:
    """One snapshot row, valid, with fields overridable."""
    row = {column: "" for column in qc.SNAPSHOT_COLUMNS}
    row.update(
        {
            "collection": "GUE_v2",
            "dataset_name": "a_dataset",
            "overall_verdict": "Warning",
            "worst_class_flag": "Warning",
            "n_checks_failed": "0",
            "n_checks_warning": "1",
            "n_checks_unknown": "0",
            "n_checks_reported": "9",
            "n_checks_scored": "9",
            "strongest_probe": "Per sequence GC content",
            "max_probe_auroc": "0.61",
            "max_probe_accuracy": "0.58",
            "max_leaked_test_pct": "0.0",
            "max_leaked_train_pct": "0.0",
            "worst_leakage_comparison": "train vs test",
            "n_split_comparisons": "2",
            "max_probe_auroc: test": "0.60",
            "max_probe_auroc: train": "0.61",
        }
    )
    for name in qc.CHECKS:
        row[f"flag: {name}"] = "Pass"
    row["flag: Per sequence GC content"] = "Warning"
    row.update(overrides)
    return row


def write_snapshot(directory: Path, *rows: dict[str, str]) -> Path:
    path = directory / "dataset_level_summary.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=qc.SNAPSHOT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows or [a_row()])
    return path


def test_the_snapshot_covers_exactly_the_registry():
    """The join the renderer makes, asserted as a set rather than as a count.

    A benchmark the registry has and the snapshot does not is a table published
    with no QC line above it; a panel with no benchmark is a row nothing reads and
    nobody notices is stale. Both are silent, so this is where they are loud.

    Asserted over all 93 rather than over the scored ten, because widening the
    scored set should not be the thing that discovers the snapshot is short.
    """
    panels = set(qc.panels())
    registry = set(benchmarks.registry())
    assert panels == registry, (
        f"the QC snapshot and the registry disagree. Only in the registry: "
        f"{sorted(registry - panels)}. Only in the snapshot: "
        f"{sorted(panels - registry)}. Refresh one of them -- "
        f"scripts/regenerate_qc_snapshot.py or scripts/regenerate_frozen_splits.py."
    )


def test_every_panel_names_all_ten_checks():
    """Nine class-distribution checks and the leakage scan, on every entry."""
    for panel in qc.panels().values():
        assert tuple(check.name for check in panel.checks) == qc.CHECKS
        assert len(panel.class_checks) == 9
        assert panel.leakage_scan.name == qc.LEAKAGE_SCAN


def test_a_check_that_did_not_run_is_not_a_pass(tmp_path):
    """A blank cell means nothing to run on, and must not read as screened.

    `miRBench:AGO2_eCLIP_Klimentova2022` is test-only, so the leakage scan has no
    train split to compare against. Reading its blank as `Pass` would claim that
    dataset was screened for leakage when it was not, which is the one misreading
    a panel of ten green cells makes easy.
    """
    path = write_snapshot(
        tmp_path,
        a_row(**{"flag: Split leakage": "", "worst_leakage_comparison": ""}),
    )
    panel = next(iter(qc.read(path).values()))
    assert panel.leakage_scan.flag is None
    assert panel.leakage_scan.was_run is False


def test_unknown_is_not_ranked_against_the_other_three():
    """A check that could not be scored is not a middling result.

    Putting `Unknown` on the Pass/Warning/Fail scale would let it be summarised
    into whichever neighbour it sat next to. It is reported beside the worst flag
    instead, as `n_checks_unknown`.
    """
    assert qc.worst_flag(["Pass", "Unknown"]) == "Pass"
    assert qc.worst_flag(["Fail", "Unknown", "Warning"]) == "Fail"
    assert qc.worst_flag(["Unknown"]) is None
    assert qc.worst_flag([None, ""]) is None


def test_a_fifth_flag_stops_the_read(tmp_path):
    """The tool emits four flags. A fifth value means the file was edited."""
    path = write_snapshot(tmp_path, a_row(**{"flag: Unique bases": "Skipped"}))
    with pytest.raises(qc.SnapshotInvalid, match="Skipped"):
        qc.read(path)


def test_a_summary_that_disagrees_with_its_own_flags_stops_the_read(tmp_path):
    """Both headline fields are recomputed rather than trusted.

    They are what a reader sees first, and an edit that moved one flag and left
    them alone would render a panel contradicting the checks printed under it.
    """
    path = write_snapshot(
        tmp_path, a_row(**{"flag: Unique bases": "Fail", "overall_verdict": "Warning"})
    )
    with pytest.raises(qc.SnapshotInvalid, match="overall_verdict"):
        qc.read(path)

    path = write_snapshot(
        tmp_path,
        a_row(
            **{
                "flag: Split leakage": "Fail",
                "overall_verdict": "Fail",
                "worst_class_flag": "Fail",
            }
        ),
    )
    with pytest.raises(qc.SnapshotInvalid, match="worst_class_flag"):
        qc.read(path)


def test_the_leakage_scan_does_not_reach_the_class_summary(tmp_path):
    """`worst_class_flag` is the worst of nine, and the tenth is a different run.

    The leakage scan is `evaluate-splits` over split pairs; the other nine are
    `evaluate-classes` within a split. Folding the scan into the class summary
    would report a dataset with clean class distributions and leaked rows as
    though one check had found both.
    """
    path = write_snapshot(
        tmp_path,
        a_row(
            **{
                "flag: Split leakage": "Fail",
                "overall_verdict": "Fail",
                "worst_class_flag": "Warning",
            }
        ),
    )
    panel = next(iter(qc.read(path).values()))
    assert panel.overall_verdict == "Fail"
    assert panel.worst_class_flag == "Warning"
    assert [check.name for check in panel.checks if check.flag == "Fail"] == [
        qc.LEAKAGE_SCAN
    ]


def test_a_duplicated_dataset_stops_the_read(tmp_path):
    path = write_snapshot(tmp_path, a_row(), a_row())
    with pytest.raises(qc.SnapshotInvalid, match="twice"):
        qc.read(path)


def test_a_snapshot_with_the_wrong_columns_stops_the_read(tmp_path):
    path = tmp_path / "dataset_level_summary.csv"
    path.write_text("collection,dataset_name\nGUE_v2,a_dataset\n", encoding="utf-8")
    with pytest.raises(qc.SnapshotInvalid, match="unexpected columns"):
        qc.read(path)


def test_a_probe_that_did_not_run_on_a_split_reports_nothing_for_it(tmp_path):
    """`None`, never a fall back to the maximum over the other splits.

    Seven datasets carry no `test` measurement because the audit found no test
    split. `max_probe_auroc` is the maximum over every split that was measured, so
    falling back to it would print a figure computed on `train` under a table
    scored on `test`. `test_render.py` is where that obligation is checked; this is
    where the reader refuses to make it possible.
    """
    path = write_snapshot(tmp_path, a_row(**{"max_probe_auroc: test": ""}))
    panel = next(iter(qc.read(path).values()))
    assert panel.probe_auroc_on("test") is None
    assert panel.probe_auroc_on("train") == pytest.approx(0.61)
    assert panel.max_probe_auroc is not None


def test_the_projection_drops_what_the_registry_already_carries():
    """Two copies of `task_category` are two copies that can disagree."""
    rollup = {
        "collection": "GUE_v2",
        "dataset": "a_dataset",
        "task_category": "Regulatory Element Prediction",
        "molecular_level": "DNA",
        "species": "Mus musculus",
        "n_split_comparisons": "2.0",
    }
    rollup.update(
        {
            column: ""
            for column in qc.SNAPSHOT_COLUMNS
            if column not in ("collection", "dataset_name", "n_split_comparisons")
        }
    )
    projected = qc.project([rollup])[0]
    assert set(projected) == set(qc.SNAPSHOT_COLUMNS)
    assert projected["dataset_name"] == "a_dataset"
    assert "task_category" not in projected
    # `2.0` is what pandas wrote once one row went blank; the column counts
    # split pairs and there is no half of one.
    assert projected["n_split_comparisons"] == "2"


def test_a_rollup_missing_a_column_the_panel_reads_stops_the_projection():
    with pytest.raises(qc.SnapshotInvalid, match="max_probe_auroc"):
        qc.project([{"collection": "GUE_v2", "dataset": "a_dataset"}])


def test_the_provenance_names_the_run_the_snapshot_came_from():
    """A panel that cannot say which audit run produced it is not reproducible.

    The same rule `results/README.md` states for a scored row. Asserted as fields
    present and self-consistent, not as a particular run label: refreshing the
    snapshot is a normal thing to do and must not fail the suite.
    """
    recorded = qc.provenance()
    for field in (
        "pipeline",
        "run_label",
        "source",
        "source_sha256",
        "snapshotted",
        "generated_by",
    ):
        assert recorded.get(field), f"provenance.json has no {field}"
    assert len(recorded["source_sha256"]) == 64
    assert recorded["snapshot_columns"] == len(qc.SNAPSHOT_COLUMNS)
    assert recorded["snapshot_rows"] == len(qc.panels())
    assert json.loads(qc.PROVENANCE.read_text(encoding="utf-8")) == recorded
