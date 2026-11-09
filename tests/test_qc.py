"""The QC reader: what it takes from the two Zenodo tables, and what it refuses.

No number the QC decides is asserted here, so a new QC record changes a published
sentence rather than failing the suite. The tables are synthetic, in the columns
the published ones have. What is asserted is that every figure is kept with the
split it was measured on, that `Unknown` and a blank stay distinct, and that a
table which cannot be a QC output stops the read.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from gb_leaderboard import qc

CLASS_COLUMNS = ("collection", "dataset_name", "split", "accuracy", "au_pr", "au_roc", "check", "flag")
SPLIT_COLUMNS = (
    "collection",
    "dataset_name",
    "statistic",
    "check",
    "flag",
    "percentage_of_leaked_queries",
    "percentage_of_leaked_targets",
    "test_split",
    "train_split",
)


def a_class_row(split: str, check: str, flag: str = "Pass", au_roc: str = "") -> dict:
    return {
        "collection": "C",
        "dataset_name": "one",
        "split": split,
        "accuracy": "",
        "au_pr": "",
        "au_roc": au_roc,
        "check": check,
        "flag": flag,
    }


def a_comparison(query: str, found: str, of: str, flag: str = "Warning") -> dict:
    return {
        "collection": "C",
        "dataset_name": "one",
        "statistic": "",
        "check": qc.LEAKAGE_CHECK,
        "flag": flag,
        "percentage_of_leaked_queries": found,
        "percentage_of_leaked_targets": of,
        "test_split": query,
        "train_split": "train",
    }


SUMMARY = {
    "collection": "C",
    "dataset_name": "one",
    "statistic": "Split leakage (percentage_of_leaked_queries)",
    "check": "",
    "flag": "Fail",
    "percentage_of_leaked_queries": "",
    "percentage_of_leaked_targets": "",
    "test_split": "",
    "train_split": "",
}


def write(path: Path, columns, rows) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def tables(tmp_path: Path):
    def make(class_rows, split_rows):
        return (
            write(tmp_path / "classes.csv", CLASS_COLUMNS, class_rows),
            write(tmp_path / "splits.csv", SPLIT_COLUMNS, split_rows),
        )

    return make


def every_check(split: str, **flags) -> list[dict]:
    return [a_class_row(split, name, flags.get(name, "Pass")) for name in qc.CLASS_CHECKS]


def test_figures_stay_with_the_split_they_were_measured_on(tables):
    classes, splits = tables(
        [
            *every_check("train"),
            *every_check("test", **{qc.PROBE_CHECKS[2]: "Warning"}),
            a_class_row("train", qc.PROBE_CHECKS[0], au_roc="0.70"),
            a_class_row("test", qc.PROBE_CHECKS[1], au_roc="0.61"),
        ],
        [a_comparison("test", "0.40%", "0.16%"), SUMMARY],
    )
    panels = qc.read(classes, splits)

    test = panels[("C:one", "test")]
    assert test.flags[qc.PROBE_CHECKS[2]] == "Warning"
    assert test.strongest_probe() == (qc.PROBE_CHECKS[1], 0.61)
    assert test.strongest_probe("train") == (qc.PROBE_CHECKS[0], 0.70)
    assert test.leakage == qc.Leakage("train", "Warning", 0.40, 0.16)

    train = panels[("C:one", "train")]
    assert set(train.flags.values()) == {"Pass"}
    assert train.leakage is None, "train is the target side, not a compared split"


def test_the_summary_rows_are_not_read_as_a_comparison(tables):
    classes, splits = tables(every_check("test"), [SUMMARY])
    assert qc.read(classes, splits)[("C:one", "test")].leakage is None


def test_a_tie_goes_to_the_probe_the_tool_reports_first(tables):
    classes, splits = tables(
        [
            a_class_row("test", qc.PROBE_CHECKS[5], au_roc="0.533"),
            a_class_row("test", qc.PROBE_CHECKS[4], au_roc="0.533"),
        ],
        [],
    )
    panel = qc.read(classes, splits)[("C:one", "test")]
    assert panel.strongest_probe() == (qc.PROBE_CHECKS[4], 0.533)


def test_unknown_is_kept_and_never_ranked(tables):
    classes, splits = tables(every_check("test", **{qc.PROBE_CHECKS[0]: "Unknown"}), [])
    panel = qc.read(classes, splits)[("C:one", "test")]
    assert panel.flags[qc.PROBE_CHECKS[0]] == "Unknown"
    assert panel.worst_flag == "Pass"


def test_the_worst_flag_includes_the_leakage_comparison(tables):
    classes, splits = tables(every_check("test"), [a_comparison("test", "2.00%", "1.00%", "Fail")])
    assert qc.read(classes, splits)[("C:one", "test")].worst_flag == "Fail"


def test_worst_flag_ignores_unknown_and_blanks():
    assert qc.worst_flag(["Pass", "Unknown"]) == "Pass"
    assert qc.worst_flag(["Fail", "Unknown", "Warning"]) == "Fail"
    assert qc.worst_flag(["Unknown"]) is None
    assert qc.worst_flag([None, ""]) is None


def test_a_flag_outside_the_tool_s_four_stops_the_read(tables):
    classes, splits = tables([a_class_row("test", qc.PROBE_CHECKS[0], "Skipped")], [])
    with pytest.raises(qc.QCInvalid, match="Skipped"):
        qc.read(classes, splits)


def test_a_check_the_tool_does_not_run_stops_the_read(tables):
    classes, splits = tables([a_class_row("test", "Vibes")], [])
    with pytest.raises(qc.QCInvalid, match="Vibes"):
        qc.read(classes, splits)


def test_a_split_compared_twice_stops_the_read(tables):
    comparison = a_comparison("test", "0.40%", "0.16%")
    classes, splits = tables([], [comparison, comparison])
    with pytest.raises(qc.QCInvalid, match="more than once"):
        qc.read(classes, splits)


def test_a_percentage_that_is_not_one_stops_the_read(tables):
    classes, splits = tables([], [a_comparison("test", "a lot", "0.16%")])
    with pytest.raises(qc.QCInvalid, match="not a percentage"):
        qc.read(classes, splits)


def test_the_record_is_linked_by_its_doi():
    assert qc.record_url("23324188") == "https://doi.org/10.5281/zenodo.23324188"
