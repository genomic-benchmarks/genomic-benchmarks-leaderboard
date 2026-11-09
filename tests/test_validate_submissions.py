"""`scripts/validate_submissions.py` — which directories a diff touched.

The report itself is the validator's, already covered by `tests/test_validate.py`.
What is new here, and what a workflow cannot check for itself, is the step in
front of it: turning `git diff --name-status` output into a list of submission
directories. That is where this can be wrong in the way that matters — a
submission silently not validated reads as a green tick.

The script is loaded by path rather than imported, because `scripts/` is not a
package and should not become one to be tested.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.conftest import a_submission, write_submission

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "validate_submissions", REPO / "scripts" / "validate_submissions.py"
    )
    module = importlib.util.module_from_spec(spec)
    # Before `exec_module`, because `@dataclass` resolves its annotations through
    # `sys.modules[cls.__module__]` and a module that is not there yet is a None
    # three frames down.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load()


def diff(*lines: str) -> list:
    return script.touched([line + "\n" for line in lines])


# --- reading the diff ------------------------------------------------------


def test_an_added_directory_is_one_entry_however_many_files_it_has():
    entries = diff(
        "A\tsubmissions/2026-09-02-kmer-logreg/submission.yaml",
        "A\tsubmissions/2026-09-02-kmer-logreg/predictions/run_0.csv.gz",
        "A\tsubmissions/2026-09-02-kmer-logreg/predictions/run_1.csv.gz",
    )
    assert [entry.name for entry in entries] == ["2026-09-02-kmer-logreg"]
    assert entries[0].edited == []
    assert len(entries[0].added) == 3


def test_submissions_own_files_are_not_submissions():
    """`submissions/README.md` is the repository's, and naming it as a malformed
    submission would be a confident wrong answer."""
    assert diff("M\tsubmissions/README.md") == []
    assert diff("M\tREADME.md", "A\tscorer/gb_leaderboard/build.py") == []


def test_an_edited_file_is_recorded_apart_from_an_added_one():
    entries = diff(
        "A\tsubmissions/2026-09-02-kmer-logreg/predictions/run_1.csv.gz",
        "M\tsubmissions/2026-09-02-kmer-logreg/submission.yaml",
        "D\tsubmissions/2026-09-02-kmer-logreg/predictions/run_0.csv.gz",
    )
    assert entries[0].added == ["predictions/run_1.csv.gz"]
    assert sorted(entries[0].edited) == [
        "predictions/run_0.csv.gz",
        "submission.yaml",
    ]


def test_a_rename_is_a_directory_that_moved():
    """The workflow passes `--no-renames`, so this is belt and braces — but a
    submission that moved is a published result that moved, and both ends of the
    move are worth naming."""
    entries = diff(
        "R100\tsubmissions/2026-09-02-old/submission.yaml"
        "\tsubmissions/2026-09-02-new/submission.yaml"
    )
    assert [entry.name for entry in entries] == ["2026-09-02-new", "2026-09-02-old"]
    assert entries[0].added == ["submission.yaml"]
    assert entries[1].edited == ["submission.yaml"]


def test_entries_come_back_in_directory_order_and_blank_lines_do_not():
    entries = diff(
        "A\tsubmissions/2026-09-03-second/submission.yaml",
        "",
        "A\tsubmissions/2026-09-01-first/submission.yaml",
    )
    assert [entry.name for entry in entries] == ["2026-09-01-first", "2026-09-03-second"]


# --- the report ------------------------------------------------------------


@pytest.fixture
def checkout(tmp_path: Path, small_core_set) -> Path:
    """A checkout-shaped tree holding one valid submission."""
    write_submission(
        tmp_path / "submissions" / "2026-09-02-kmer-logreg", a_submission()
    )
    return tmp_path


def test_a_valid_submission_reports_what_it_is(checkout: Path):
    body, ok = script.markdown(diff("A\tsubmissions/2026-09-02-kmer-logreg/submission.yaml"), checkout)
    assert ok
    assert script.MARKER in body
    assert "2 scoring splits across 2 Core Set benchmarks · 1 run(s) · 2,299 ids per run" in body
    assert "— ok" in body


def test_an_invalid_submission_carries_every_problem(checkout: Path):
    write_submission(
        checkout / "submissions" / "2026-09-04-broken",
        a_submission(runs=9, contact="not-an-email"),
    )
    body, ok = script.markdown(diff("A\tsubmissions/2026-09-04-broken/submission.yaml"), checkout)
    assert not ok
    assert "problem(s)" in body
    assert "not-an-email" in body
    assert "declares runs: 9" in body


PUBLISHED = {"2026-09-02-kmer-logreg", "2026-08-01-vanished"}


def test_a_modified_published_submission_is_a_finding_even_when_it_still_validates(checkout: Path):
    """Published results do not move. The submission is fine and the pull request
    is not, and the report has to say the second thing rather than `ok`."""
    body, ok = script.markdown(
        diff("M\tsubmissions/2026-09-02-kmer-logreg/submission.yaml"), checkout, PUBLISHED
    )
    assert not ok
    assert "modified, not added" in body
    assert "never an edit to an existing one" in body


def test_a_removed_published_submission_is_a_finding(checkout: Path):
    body, ok = script.markdown(
        diff("D\tsubmissions/2026-08-01-vanished/submission.yaml"), checkout, PUBLISHED
    )
    assert not ok
    assert "— removed" in body


def test_an_unpublished_submission_may_be_corrected_or_withdrawn(checkout: Path):
    """Nothing was published from it, so nothing published moves."""
    body, ok = script.markdown(
        diff(
            "M\tsubmissions/2026-09-02-kmer-logreg/submission.yaml",
            "D\tsubmissions/2026-08-01-vanished/submission.yaml",
        ),
        checkout,
        set(),
    )
    assert ok
    assert "— withdrawn" in body
    assert "modified, not added" not in body


def test_published_submissions_are_read_from_a_results_file(tmp_path: Path):
    results = tmp_path / "results.json"
    results.write_text(
        '{"results": [{"submission": "a"}, {"submission": "a"}, {"submission": "b"}]}',
        encoding="utf-8",
    )
    assert script.published_submissions(results) == {"a", "b"}
    assert script.published_submissions(tmp_path / "absent.json") == set()


def test_a_pull_request_that_touches_no_submission_says_so(checkout: Path):
    body, ok = script.markdown(diff("M\tsubmissions/README.md"), checkout)
    assert ok
    assert "nothing" in body
