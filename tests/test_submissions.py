"""The submissions that are actually committed, held to a stranger's checks.

Plan step A6 put the first entries in `submissions/`: the maintainer random
baseline, one directory per scoring split. They are three things at once — the
first row in every table, the worked example `CONTRIBUTING.md` points at, and this
fixture — and the third is what stops the first two rotting. A pin that moves, a
renamed collection or a changed ID scheme all land here as a failure naming the
file, rather than as a submission that quietly stops validating.

None of this needs the corpus. Validation is offline by construction and the
predictions are a seeded draw over an ID set the pin regenerates, so the whole
file runs on a checkout with no network and no data package — which is also what
lets it run in the offline CI job rather than in the `contract` one.

No metric is asserted. What the baseline scores is the corpus's business and is
computed on merge; what is asserted here is that it is a valid submission, that it
covers every table, and that it is what its own generator writes.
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


def test_there_is_at_least_one_committed_submission():
    """The file below is parametrised over a directory listing, and an empty
    listing is zero tests passing rather than one failing."""
    assert COMMITTED


@pytest.mark.parametrize("directory", COMMITTED, ids=lambda path: path.name)
def test_every_committed_submission_validates(directory: Path):
    validated, problems = validate.check(directory)
    assert not problems, validate.report(problems)
    assert validated is not None


@pytest.mark.parametrize("directory", COMMITTED, ids=lambda path: path.name)
def test_every_committed_submission_is_on_a_benchmark_with_a_table(directory: Path):
    """A row for a benchmark with no table would be scored and never rendered."""
    validated = validate.load(directory)
    assert validated.benchmark_id in benchmarks.launch_set()


# --- the maintainer baseline -----------------------------------------------


def test_the_baseline_covers_every_scoring_split():
    """Eleven, not ten. `AGO2_eCLIP_Manakov2022` has two scoring splits and they
    are never silently one, so a baseline that covered ten would leave one table
    with nothing in it and nothing to say why."""
    wanted = {
        (benchmark.benchmark_id, split.split)
        for benchmark, split in baseline.scoring_splits()
    }
    found = {
        (validated.benchmark_id, validated.scoring_split)
        for validated in (
            validate.load(directory)
            for directory in COMMITTED
            if directory.name.startswith(f"{baseline.DATE}-{baseline.METHOD_SLUG}-")
        )
    }
    assert found == wanted
    assert len(wanted) == 11


def test_the_baseline_declares_itself_a_maintainer_baseline():
    """Declared rather than inferred from the author list. The distinction is
    published on the row and two of the seven audited collections are ours."""
    for directory in COMMITTED:
        if not directory.name.startswith(f"{baseline.DATE}-{baseline.METHOD_SLUG}-"):
            continue
        document = validate.load(directory).document
        assert document["submission_type"] == "maintainer_baseline"
        assert document["training_data"] == "none"
        assert document["pretraining_corpus"] == "none"
        assert document["param_count"] == 0


def test_the_committed_files_are_what_the_seeds_produce():
    """The predictions are a seeded draw, so they are checkable rather than
    merely present: `notes` on every row states the one call that reproduces
    them, and this is what makes that statement true. A hand-edited prediction
    file is a published number nothing can be traced to."""
    assert baseline.drift(SUBMISSIONS) == []
