"""`gb-leaderboard validate`: what a submission has to survive before it is scored.

A submission is one method evaluated on the whole Core Set. The checks:

1. The directory is named `<YYYY-MM-DD>-<method-slug>`; the date is published.
2. `submission.yaml` parses and passes `schemas/submission.schema.json`.
3. `predictions/` holds `run_0.csv.gz` .. `run_<n-1>.csv.gz`, and `runs` (and
   `seeds`, when given) agree with how many there are.
4. Every file has an `id` and a `prediction` column, every prediction is numeric
   and finite, and no ID repeats.
5. **Every file's IDs are exactly the union of the Core Set scoring splits' ID
   sets**: each split covered completely, nothing else present.

Nothing here downloads anything. The ID sets regenerate from the pinned row
counts, and a file for the wrong split or a stale major version is diagnosed from
its ID prefix rather than reported as thousands of unexpected rows.

Every problem is collected before the validator gives up, so a contributor learns
about all of their mistakes in one round trip.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path

import yaml

from . import benchmarks, predictions
from .errors import Problem, SubmissionInvalid

SUBMISSION_FILE = "submission.yaml"
PREDICTIONS_DIR = "predictions"

# `<YYYY-MM-DD>-<method-slug>`, the convention `submissions/README.md` states.
# Checked rather than trusted because the date is published as a column: it is
# not in `submission.yaml`, deliberately, since a date in a file a submitter
# writes is a date a submitter can get wrong about their own pull request. The
# directory name is what git records.
#
# The slug is lower-case alphanumeric with single hyphens. Not a style rule --
# `results.json` keys a row by this string, and a directory whose name differs
# only in case is two rows on a case-insensitive filesystem and one on ours.
DIRECTORY_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})-([a-z0-9]+(?:-[a-z0-9]+)*)$")

# The schema lives in `schemas/` at the repository root and not inside this
# package, on purpose: it is a published artefact that a contributor reads and the
# site serves at the `$id` in its own header, not an implementation detail of the
# scorer. There is exactly one copy, which is the point — a schema duplicated into
# the package is a schema that can disagree with the one contributors were shown.
#
# So it is found by looking, in this order:
#
#   1. `GB_LEADERBOARD_SCHEMA`, for a caller that knows better than this search.
#   2. The checkout this module was imported from. This is the case that matters:
#      validation runs on a pull request (5.2), where the schema and the
#      submission being validated arrive in the same checkout.
#   3. A copy shipped inside the package, if some future build step puts one
#      there. Nothing puts one there today, and `setuptools` cannot include a file
#      from outside the package directory, so an install that discards the tree
#      cannot validate. That is a real limitation and it is stated rather than
#      papered over: it needs a build hook, and nothing in the plan installs this
#      package away from its checkout.
_SCHEMA_NAME = "submission.schema.json"
_SCHEMA_ENV = "GB_LEADERBOARD_SCHEMA"


def schema_path() -> Path:
    """Where the submission schema was found. Raises if it was not."""
    override = os.environ.get(_SCHEMA_ENV)
    if override:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"{_SCHEMA_ENV}={override!r} is not a file")
        return path

    from_tree = Path(__file__).resolve().parents[2] / "schemas" / _SCHEMA_NAME
    if from_tree.is_file():
        return from_tree

    packaged = resources.files(__package__).joinpath("schemas", _SCHEMA_NAME)
    if packaged.is_file():
        with resources.as_file(packaged) as path:
            return path

    raise FileNotFoundError(
        f"cannot find {_SCHEMA_NAME}. It lives in schemas/ at the root of a "
        f"genomic-benchmarks-leaderboard checkout, and this package was imported "
        f"from {Path(__file__).resolve().parents[2]}, where there is none. Point "
        f"{_SCHEMA_ENV} at it, or run from a checkout."
    )


def schema() -> dict:
    """`schemas/submission.schema.json`, as a dict."""
    return json.loads(schema_path().read_text(encoding="utf-8"))


@dataclass
class Entry:
    """One scoring split of a validated submission: its predictions, one per run."""

    benchmark: benchmarks.Benchmark
    split: benchmarks.Split
    runs: list[predictions.PredictionFile] = field(default_factory=list)

    @property
    def benchmark_id(self) -> str:
        return self.benchmark.benchmark_id

    @property
    def scoring_split(self) -> str:
        return self.split.split

    @property
    def key(self) -> tuple[str, str]:
        return (self.benchmark_id, self.scoring_split)


@dataclass
class ValidatedSubmission:
    """A submission that passed, and everything the scorer needs from it.

    The scorer takes this rather than a path, so that scoring an unvalidated
    submission is not expressible. `entries` holds one `Entry` per Core Set
    scoring split, in table order.
    """

    path: Path
    document: dict
    entries: list[Entry] = field(default_factory=list)

    @property
    def score_scale(self) -> str:
        return self.document["score_scale"]

    @property
    def seeds(self) -> list[int] | None:
        return self.document.get("seeds")

    @property
    def n_runs(self) -> int:
        return self.document["runs"]

    @property
    def n_ids(self) -> int:
        """IDs per run file, across every scoring split."""
        return sum(entry.split.n_rows for entry in self.entries)

    @property
    def directory(self) -> str:
        """The submission directory's own name, which is its published identity."""
        return self.path.name

    @property
    def submitted(self) -> str:
        """The submission date, `YYYY-MM-DD`, off the directory name."""
        match = DIRECTORY_NAME.match(self.path.name)
        assert match is not None, self.path.name
        return match.group(1)

    @property
    def slug(self) -> str:
        """The method slug off the directory name."""
        match = DIRECTORY_NAME.match(self.path.name)
        assert match is not None, self.path.name
        return match.group(2)


def check(path: str | Path) -> tuple[ValidatedSubmission | None, list[Problem]]:
    """Validate a submission directory. Never raises for a bad submission.

    Returns the validated submission, or `None`, and every problem found.
    `load()` is the raising wrapper.
    """
    directory = Path(path)
    problems: list[Problem] = []

    if not directory.is_dir():
        return None, [Problem(str(directory), "is not a directory")]

    problems += _check_directory_name(directory)

    document, parse_problems = _read_document(directory / SUBMISSION_FILE)
    problems += parse_problems
    if document is None:
        return None, problems

    problems += _check_schema(document)

    found, file_problems = predictions.run_files(directory / PREDICTIONS_DIR)
    problems += file_problems

    declared = document.get("runs")
    if isinstance(declared, int) and found and declared != len(found):
        problems.append(
            Problem(
                SUBMISSION_FILE,
                f"declares runs: {declared} but predictions/ holds {len(found)} "
                f"file(s). The count is published as a column, so it is checked "
                f"rather than trusted.",
            )
        )

    seeds = document.get("seeds")
    if isinstance(seeds, list) and found and len(seeds) != len(found):
        problems.append(
            Problem(
                SUBMISSION_FILE,
                f"lists {len(seeds)} seed(s) for {len(found)} run file(s). Seeds "
                f"are recorded against run order, so a partial list has no "
                f"defined meaning.",
            )
        )

    targets = benchmarks.scoring_targets()
    entries = [Entry(benchmark=benchmark, split=split) for benchmark, split in targets]
    by_key = {entry.key: entry for entry in entries}
    for run, file_path in found:
        prediction_file, read_problems = predictions.read(file_path, run)
        problems += read_problems
        if prediction_file is None:
            continue
        divided, split_problems = predictions.split_by_target(prediction_file, targets)
        problems += split_problems
        for key, part in divided.items():
            by_key[key].runs.append(part)

    validated = ValidatedSubmission(path=directory, document=document, entries=entries)
    return (None if problems else validated), problems


def load(path: str | Path) -> ValidatedSubmission:
    """Validate, or raise `SubmissionInvalid` carrying every problem."""
    validated, problems = check(path)
    if validated is None:
        raise SubmissionInvalid(str(path), problems)
    return validated


def _check_directory_name(directory: Path) -> list[Problem]:
    """`<YYYY-MM-DD>-<method-slug>`, and a date that is a date.

    Two failures, reported apart. A name the pattern does not match is a
    convention problem and the message shows the shape. A name that matches and
    carries `2026-02-30` is a different mistake, and it matters because the date
    is published: `RESULTS.md` sorts on it and a reader reads it.
    """
    name = directory.name
    match = DIRECTORY_NAME.match(name)
    if match is None:
        return [
            Problem(
                name,
                f"is not named <YYYY-MM-DD>-<method-slug>. The date is the "
                f"submission date and the slug names the method, lower case with "
                f"single hyphens -- `2026-09-03-kmer-logreg`. Both are in the "
                f"directory name because that is what git records, and the date "
                f"is published as a column.",
            )
        ]
    try:
        date.fromisoformat(match.group(1))
    except ValueError:
        return [
            Problem(
                name,
                f"has {match.group(1)!r} where the submission date goes, which is "
                f"not a date.",
            )
        ]
    return []


def _read_document(path: Path) -> tuple[dict | None, list[Problem]]:
    if not path.is_file():
        return None, [Problem(SUBMISSION_FILE, "is missing")]
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        return None, [Problem(SUBMISSION_FILE, f"is not valid YAML: {error}")]
    if document is None:
        return None, [Problem(SUBMISSION_FILE, "is empty")]
    if not isinstance(document, dict):
        return None, [
            Problem(
                SUBMISSION_FILE,
                f"is a {type(document).__name__}, not a mapping of fields",
            )
        ]
    return document, []


def _check_schema(document: dict) -> list[Problem]:
    """Every schema violation, each pointing at its own field.

    `best_match` would report one; a contributor filling in a new file usually has
    several, and the round trip is the expensive part.
    """
    from jsonschema import Draft202012Validator, FormatChecker

    validator = Draft202012Validator(schema(), format_checker=FormatChecker())
    problems = []
    for error in sorted(validator.iter_errors(document), key=lambda e: list(e.path)):
        where = SUBMISSION_FILE
        if error.path:
            where = f"{SUBMISSION_FILE}:{'.'.join(str(part) for part in error.path)}"
        problems.append(Problem(where, error.message))
    return problems


def report(problems: list[Problem]) -> str:
    """The problems, one per line, grouped by where they were found."""
    lines: list[str] = []
    seen: list[str] = []
    for problem in problems:
        if problem.where not in seen:
            seen.append(problem.where)
    for where in seen:
        lines.append(f"{where}")
        for problem in problems:
            if problem.where == where:
                lines.append(f"    {problem.message}")
    return "\n".join(lines)
