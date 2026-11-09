"""Reading a prediction file, and dividing it among the Core Set scoring splits.

`id,prediction` CSV, gzipped, one file per run. Each file covers the whole Core
Set: one row per ID of every scoring split. Sequence IDs are globally unique and
carry their collection, dataset, version and split, so the rows divide among the
splits by ID prefix with no other column needed.

The column is `prediction` rather than `score` because it carries a class score or
a continuous value depending on the task; for classification it is the score for
the benchmark's `positive_label`.

Two rules:

**Extra columns are ignored, not rejected.** Only a missing `id` or `prediction`
is a failure, so a contributor can submit a richer file without stripping it.

**A prediction is not necessarily a probability.** Nothing here requires [0, 1];
`score_scale` on the submission decides which metrics may be computed, and the
file is checked only for being numeric and finite.
"""

from __future__ import annotations

import csv
import gzip
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import benchmarks
from .errors import Problem

ID_COLUMN = "id"
PREDICTION_COLUMN = "prediction"

# `run_0.csv.gz`, `run_1.csv.gz`. Enforced rather than merely documented, because
# `seeds` is defined as parallel to the run files and a directory holding
# `final.csv.gz` and `final_v2.csv.gz` has no defined order to be parallel to.
RUN_FILE = re.compile(r"^run_(\d+)\.csv\.gz$")

@dataclass
class PredictionFile:
    """One run's predictions, read into memory and keyed by ID.

    Held as a dict rather than streamed because each ID set has to be compared for
    equality and every prediction has to be looked up by ID at scoring time. A
    whole-Core-Set file is about 357,000 rows, so this is tens of megabytes.
    `split_by_target()` divides one into a `PredictionFile` per scoring split.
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


def split_by_target(
    file: PredictionFile,
    targets: Sequence[tuple[benchmarks.Benchmark, benchmarks.Split]],
) -> tuple[dict[tuple[str, str], PredictionFile], list[Problem]]:
    """Divide one run file among the scoring splits, checking each ID set exactly.

    Returns a `PredictionFile` per `(benchmark_id, split)` that the file has rows
    for, and every problem. Rows are grouped by ID prefix first, so a block of rows
    for a split that is not scored -- a train split, a stale major version, a
    benchmark outside the Core Set -- is one problem naming what is wrong with the
    prefix, not thousands of unexpected IDs.
    """
    where = f"predictions/{file.name}"
    if not file.values:
        return {}, [Problem(where, "holds no rows")]

    by_prefix: dict[str, dict[str, float]] = {}
    for identifier, value in file.values.items():
        by_prefix.setdefault(_prefix_of(identifier), {})[identifier] = value

    wanted = {split.id_prefix: (benchmark, split) for benchmark, split in targets}
    problems: list[Problem] = []

    for prefix in sorted(set(by_prefix) - set(wanted)):
        count = len(by_prefix[prefix])
        problems.append(
            Problem(
                where,
                f"{count:,} id(s) begin {prefix!r}, which is not a Core Set "
                f"scoring split. {_prefix_diagnosis(prefix, targets)}",
            )
        )

    found: dict[tuple[str, str], PredictionFile] = {}
    for prefix, (benchmark, split) in wanted.items():
        label = f"{benchmark.benchmark_id} [{split.split}]"
        values = by_prefix.get(prefix, {})
        if not values:
            problems.append(
                Problem(
                    where,
                    f"has no predictions for {label}; every run file covers every "
                    f"Core Set scoring split, here {split.n_rows:,} ids beginning "
                    f"{prefix!r}.",
                )
            )
            continue
        expected = split.id_set()
        if len(values) != split.n_rows or values.keys() != expected:
            unexpected = sorted(values.keys() - expected)
            absent = sorted(expected - values.keys())
            detail = []
            if absent:
                detail.append(f"{len(absent):,} missing, {_examples(absent)}")
            if unexpected:
                detail.append(
                    f"{len(unexpected):,} not in the split, {_examples(unexpected)}"
                )
            problems.append(
                Problem(
                    where,
                    f"holds {len(values):,} of {label}'s {split.n_rows:,} ids: "
                    + "; ".join(detail),
                )
            )
            continue
        found[(benchmark.benchmark_id, split.split)] = PredictionFile(
            path=file.path, run=file.run, values=values, columns=file.columns
        )
    return found, problems


def _prefix_of(identifier: str) -> str:
    """`GUE_v2:x:v1:test:0000142` -> `GUE_v2:x:v1:test:`."""
    return identifier.rsplit(":", 1)[0] + ":"


def _prefix_diagnosis(
    prefix: str, targets: Sequence[tuple[benchmarks.Benchmark, benchmarks.Split]]
) -> str:
    """Say what is wrong with a prefix that matches no scoring split."""
    parts = prefix[:-1].split(":")
    if len(parts) != 4:
        return "The ids are not in <collection>:<dataset>:<version>:<split>:<index> form."
    collection, dataset_name, version, split_name = parts
    benchmark_id = f"{collection}:{dataset_name}"

    same_benchmark = [
        split for benchmark, split in targets if benchmark.benchmark_id == benchmark_id
    ]
    if not same_benchmark:
        try:
            benchmarks.get(benchmark_id)
        except KeyError:
            return f"{benchmark_id} is not a benchmark in the corpus."
        return f"{benchmark_id} is in the corpus but not in the Core Set, so it is not scored."

    scored_names = [split.split for split in same_benchmark]
    if split_name not in scored_names:
        return (
            f"{benchmark_id} is scored on {', '.join(f'`{name}`' for name in scored_names)}, "
            f"not on `{split_name}`."
        )
    frozen = next(split for split in same_benchmark if split.split == split_name)
    if version != frozen.major_version:
        return (
            f"The ids are for {version}; this split is frozen at "
            f"{frozen.major_version}. A major version bump regenerates every id "
            f"from zero, so a {version} file cannot be scored against "
            f"{frozen.major_version} even where the row counts match."
        )
    return "The prefix differs from the scoring split's in a way this check does not name."


def _examples(items, limit: int = 3) -> str:
    """`first: a, b, c (and 4 more)` — enough to act on, short enough to read."""
    items = list(items)
    shown = ", ".join(str(item) for item in items[:limit])
    if len(items) > limit:
        return f"first: {shown} (and {len(items) - limit} more)"
    return f"namely: {shown}"
