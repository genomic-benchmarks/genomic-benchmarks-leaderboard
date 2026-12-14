"""The submissions that are actually committed, held to a stranger's checks.

The maintainer random baseline is three things at once -- the first row in every
table, the worked example `CONTRIBUTING.md` points at, and this fixture -- and the
third is what stops the first two rotting. A pin that moves, a Core Set that
changes or a changed ID scheme lands here as a failure naming the file, rather
than as a submission that quietly stops validating.

None of this needs the corpus: validation is offline, and the predictions are a
seeded draw over ID sets the pin regenerates. No metric is asserted; what the
baseline scores is computed on merge.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, build, validate

REPO = Path(__file__).resolve().parents[1]
SUBMISSIONS = REPO / "submissions"


def _load(name: str):
    """A `scripts/` module, by path. See `tests/test_validate_submissions.py`."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


baseline = _load("make_random_baseline")

COMMITTED = build.submission_dirs(SUBMISSIONS)


@pytest.fixture(scope="module")
def validated() -> dict[str, validate.ValidatedSubmission]:
    """Every committed submission, validated once against the real Core Set."""
    out = {}
    for directory in COMMITTED:
        found, problems = validate.check(directory)
        assert not problems, f"{directory.name}:\n{validate.report(problems)}"
        out[directory.name] = found
    return out


def test_there_is_at_least_one_committed_submission():
    """The tests below iterate over a directory listing, and an empty listing is
    zero assertions passing rather than one failing."""
    assert COMMITTED


def test_every_committed_submission_validates_and_covers_the_core_set(validated):
    targets = [
        (benchmark.benchmark_id, split.split) for benchmark, split in benchmarks.scoring_targets()
    ]
    for submission in validated.values():
        assert [entry.key for entry in submission.entries] == targets
        assert all(len(entry.runs) == submission.n_runs for entry in submission.entries)


# --- the maintainer baseline -----------------------------------------------


def test_the_baseline_is_one_submission_over_eleven_scoring_splits(validated):
    """Ten benchmarks, eleven tables: `AGO2_eCLIP_Manakov2022` has two scoring splits."""
    submission = validated[baseline.directory_name()]
    assert len(submission.entries) == 11
    assert len({entry.benchmark_id for entry in submission.entries}) == 10
    assert submission.n_runs == 3


def test_the_baseline_declares_itself_a_maintainer_baseline(validated):
    """Declared rather than inferred from the author list."""
    document = validated[baseline.directory_name()].document
    assert document["submission_type"] == "maintainer_baseline"
    assert document["training_data"] == "none"
    assert document["pretraining_corpus"] == "none"
    assert document["param_count"] == 0


def test_the_committed_files_are_what_the_seeds_produce():
    """`notes` states the call that reproduces the predictions, and this is what
    makes that statement true."""
    assert baseline.drift(SUBMISSIONS) == []
