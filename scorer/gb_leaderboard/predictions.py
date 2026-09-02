"""Reading a prediction file.

`id,prediction` CSV, gzipped, one file per run. The column is `prediction` rather
than `score` because it carries a class score or a continuous value depending on
the task; for classification it is the score for the benchmark's `positive_label`.

Two rules the existing prediction files argue for, and both are implemented here
rather than left to the caller:

**Extra columns are ignored, not rejected.** Both baseline pipelines in
`GenBench2_paper` write `collection,dataset,split,seq_index,label,score,...`. A
contributor should be able to submit a richer file without stripping it, so only a
missing `id` or `prediction` is a failure.

**A prediction is not necessarily a probability.** The CNN in `model_experiment`
writes logits — one file's first rows are `-3.75` and `1.66` — so nothing here
requires [0, 1]. `score_scale` on the submission is what decides which metrics may
be computed; the file itself is checked only for being numeric and finite.
"""

from __future__ import annotations

import csv
import gzip
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import Problem

ID_COLUMN = "id"
PREDICTION_COLUMN = "prediction"

# `run_0.csv.gz`, `run_1.csv.gz`. Enforced rather than merely documented, because
# `seeds` is defined as parallel to the run files and a directory holding
# `final.csv.gz` and `final_v2.csv.gz` has no defined order to be parallel to.
RUN_FILE = re.compile(r"^run_(\d+)\.csv\.gz$")

# The comparison is on the major version only — exactly the part that, when it
# changes, invalidates existing results (CONTRACT.md section 3).
_MAJOR = re.compile(r"^(v\d+)")


def major_version(version: str) -> str:
    """`v1.2` -> `v1`. Raises on anything that is not a `v` number."""
    match = _MAJOR.match(str(version))
    if match is None:
        raise ValueError(
            f"version {version!r} does not start with a major version like `v1`"
        )
    return match.group(1)


@dataclass
class PredictionFile:
    """One run's predictions, read into memory and keyed by ID.

    Held as a dict rather than streamed because the ID set has to be compared for
    equality and every prediction has to be looked up by ID at scoring time. The
    largest scoring split in the corpus is `AGO2_eCLIP_Manakov2022` test at 324,171
    rows, so this is tens of megabytes at worst.
    """

    path: Path
    run: int
    values: dict[str, float]
    columns: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.path.name


def run_files(directory: Path) -> tuple[list[tuple[int, Path]], list[Problem]]:
    """The `run_<n>.csv.gz` files, in numeric run order, and what was wrong.

    Numeric rather than lexicographic: `run_10.csv.gz` sorts before `run_2.csv.gz`
    as a string, and `seeds` is defined positionally against this order.
    """
    problems: list[Problem] = []
    if not directory.is_dir():
        return [], [Problem("predictions/", "directory is missing")]

    found: list[tuple[int, Path]] = []
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue
        match = RUN_FILE.match(path.name)
        if match is None:
            hint = (
                " Gzip it: prediction files are `.csv.gz`."
                if path.name.endswith(".csv")
                else ""
            )
            problems.append(
                Problem(
                    f"predictions/{path.name}",
                    f"is not named run_<n>.csv.gz.{hint}",
                )
            )
            continue
        found.append((int(match.group(1)), path))

    found.sort(key=lambda item: item[0])
    if not found and not problems:
        problems.append(
            Problem("predictions/", "holds no run_<n>.csv.gz file; at least one is required")
        )

    numbers = [run for run, _ in found]
    if numbers and numbers != list(range(len(numbers))):
        problems.append(
            Problem(
                "predictions/",
                f"run numbers are {numbers}; they must be 0..{len(numbers) - 1} "
                f"with no gaps, because `seeds` is recorded against this order",
            )
        )
    return found, problems


def read(path: Path, run: int) -> tuple[PredictionFile | None, list[Problem]]:
    """Read one prediction file. Returns what could be read and what was wrong."""
    where = f"predictions/{path.name}"
    problems: list[Problem] = []
    values: dict[str, float] = {}

    try:
        handle = gzip.open(path, "rt", newline="", encoding="utf-8")
    except OSError as error:  # pragma: no cover - filesystem
        return None, [Problem(where, f"cannot be opened: {error}")]

    with handle:
        try:
            reader = csv.DictReader(handle)
            columns = tuple(reader.fieldnames or ())
        except (OSError, csv.Error, UnicodeDecodeError) as error:
            return None, [
                Problem(where, f"is not readable as gzipped CSV: {error}")
            ]

        missing = [
            column
            for column in (ID_COLUMN, PREDICTION_COLUMN)
            if column not in columns
        ]
        if missing:
            extra = [column for column in columns if column not in (ID_COLUMN, PREDICTION_COLUMN)]
            note = ""
            if "score" in extra:
                note = " The column is `prediction`, not `score`."
            elif "seq_index" in extra:
                note = (
                    " A `seq_index` column is not an `id`: the ID is "
                    "<collection>:<dataset>:<version>:<split>:<index>."
                )
            return None, [
                Problem(
                    where,
                    f"has no {' or '.join(repr(name) for name in missing)} column. "
                    f"Found {list(columns)}.{note}",
                )
            ]

        duplicates: list[str] = []
        unreadable: list[tuple[int, str, str]] = []
        try:
            rows = enumerate(reader, start=2)
            for line, row in rows:
                identifier = (row.get(ID_COLUMN) or "").strip()
                if not identifier:
                    unreadable.append((line, "", "the id is empty"))
                    continue
                raw = row.get(PREDICTION_COLUMN)
                try:
                    value = float("" if raw is None else raw)
                except (TypeError, ValueError):
                    unreadable.append((line, identifier, f"prediction {raw!r} is not a number"))
                    continue
                if not math.isfinite(value):
                    unreadable.append((line, identifier, f"prediction is {raw!r}"))
                    continue
                if identifier in values:
                    duplicates.append(identifier)
                    continue
                values[identifier] = value
        except (OSError, csv.Error, UnicodeDecodeError) as error:
            return None, [Problem(where, f"stops being readable: {error}")]

    if unreadable:
        described = [
            "line {} ({}): {}".format(line, identifier or "no id", why)
            for line, identifier, why in unreadable
        ]
        problems.append(
            Problem(
                where,
                f"{len(unreadable)} row(s) have no usable prediction; "
                f"{_examples(described)}",
            )
        )
    if duplicates:
        problems.append(
            Problem(
                where,
                f"{len(duplicates)} id(s) appear more than once; "
                f"{_examples(duplicates)}",
            )
        )
    return PredictionFile(path=path, run=run, values=values, columns=columns), problems


def check_id_set(
    file: PredictionFile,
    expected_prefix: str,
    n_rows: int,
    expected: set[str],
) -> list[Problem]:
    """Whether the file's IDs are exactly the scoring split's ID set.

    The prefix check runs first and on its own. A file submitted against the wrong
    benchmark, or against a superseded major version, differs from the expected set
    in every single row, and reporting that as `3,680 missing, 3,680 unexpected` is
    technically true and useless. Both are plain string comparisons against
    `<collection>:<dataset>:<version>:<split>:`, so neither needs the dataset.
    """
    where = f"predictions/{file.name}"
    found = set(file.values)
    if not found:
        return [Problem(where, "holds no rows")]

    mismatched = {
        identifier.rsplit(":", 1)[0] + ":"
        for identifier in found
        if not identifier.startswith(expected_prefix)
    }
    if len(mismatched) == 1 and len(mismatched) == len(
        {identifier.rsplit(":", 1)[0] + ":" for identifier in found}
    ):
        # Every row disagrees, and they all disagree the same way: this is one
        # file for one other benchmark or version, not a corrupted ID set.
        (actual,) = mismatched
        return [
            Problem(
                where,
                f"every id begins {actual!r}, but this submission declares a "
                f"benchmark and split whose ids begin {expected_prefix!r}. "
                f"{_prefix_diagnosis(actual, expected_prefix)}",
            )
        ]

    problems: list[Problem] = []
    if len(found) != n_rows or found != expected:
        unexpected = sorted(found - expected)
        absent = sorted(expected - found)
        detail = []
        if absent:
            detail.append(f"{len(absent)} missing, {_examples(absent)}")
        if unexpected:
            detail.append(f"{len(unexpected)} not in the split, {_examples(unexpected)}")
        problems.append(
            Problem(
                where,
                f"holds {len(found)} of the split's {n_rows} ids: " + "; ".join(detail),
            )
        )
    return problems


def _prefix_diagnosis(actual: str, expected: str) -> str:
    """Say which of the four fields disagrees, when exactly one does."""
    actual_parts = actual.split(":")
    expected_parts = expected.split(":")
    if len(actual_parts) != len(expected_parts):
        return "The ids are not in <collection>:<dataset>:<version>:<split>:<index> form."
    names = ("collection", "dataset", "dataset_version", "scoring_split")
    differing = [
        (name, mine, theirs)
        for name, mine, theirs in zip(names, actual_parts, expected_parts)
        if mine != theirs
    ]
    if len(differing) == 1:
        name, mine, theirs = differing[0]
        if name == "dataset_version":
            return (
                f"The file is for {mine}, the submission declares {theirs}. A major "
                f"version bump regenerates every id from zero, so a {mine} file "
                f"cannot be scored against {theirs} even where the row counts match."
            )
        return f"The {name} is {mine!r} in the file and {theirs!r} in the submission."
    return "More than one field disagrees; the file is for a different benchmark."


def _examples(items, limit: int = 3) -> str:
    """`first: a, b, c (and 4 more)` — enough to act on, short enough to read."""
    items = list(items)
    shown = ", ".join(str(item) for item in items[:limit])
    if len(items) > limit:
        return f"first: {shown} (and {len(items) - limit} more)"
    return f"namely: {shown}"
