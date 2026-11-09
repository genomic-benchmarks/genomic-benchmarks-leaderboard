"""What `genomic-benchmarks-qc` measured on each split: the line above every table.

Read from the QC results published on Zenodo, fetched through
`genomic-benchmarks-data` (`truth.qc_tables()`): one table of the nine
class-distribution checks per split, one of leakage comparisons between splits.
Nothing is copied into this repository. The package commit `pyproject.toml` pins
names the Zenodo record, and a published record's files do not change, so the
render is reproducible from the pin.

Everything here is about one split. A table scored on `test` is read against the
flags the checks received on `test`, the strongest single probe's AUROC on `test`,
and how much of `test` is also in `train`.

Two distinctions the reader has to keep, because collapsing either one would
misreport what was measured:

`Unknown` is not a blank.
    `Unknown` is the tool's fourth flag — a check that ran and could not be
    scored — and it renders as itself. A blank is a check that had nothing to run
    on: a split with no comparison against `train` was not screened for leakage,
    and reading that as `Pass` would claim it was.

The worst flag is not a verdict on the dataset.
    A `Pass` establishes only that these ten checks do not separate the classes,
    which makes every number here a lower bound on what a learned model could
    recover. `VOCABULARY.md` governs how a flag reaches a reader.
"""

from __future__ import annotations

import csv
import functools
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from . import truth

# The nine class-distribution checks `evaluate-classes` runs, in the order the
# tool reports them: six probes and three integrity checks (VOCABULARY.md).
PROBE_CHECKS = (
    "Sequence lengths",
    "Per sequence GC content",
    "Per sequence nucleotide content",
    "Per sequence dinucleotide content",
    "Per position nucleotide content",
    "Per position reversed nucleotide content",
)
INTEGRITY_CHECKS = (
    "Unique bases",
    "Sequence Duplications within Labels",
    "Duplicate Sequences between Labels",
)
CLASS_CHECKS = PROBE_CHECKS + INTEGRITY_CHECKS

# The comparison rows of the split-QC table. Its other rows are one summary per
# dataset, which the line does not use: it reads the comparison for its own split.
LEAKAGE_CHECK = "Data Leakage"

FLAGS = ("Pass", "Warning", "Fail", "Unknown")

# `Unknown` is deliberately absent. It is a real state and not a middling one --
# a check that could not be scored is not worse than `Warning` and not better
# than `Pass`, and putting it on this scale would let it be summarised away.
_SEVERITY = {"Pass": 0, "Warning": 1, "Fail": 2}


class QCInvalid(ValueError):
    """A QC table holds something the published tables cannot hold."""


@dataclass(frozen=True)
class Leakage:
    """One split compared with another, in both directions."""

    against: str
    flag: str
    pct_found_in_against: float
    pct_of_against_found: float


@dataclass(frozen=True)
class Panel:
    """What the QC measured on one split of one dataset."""

    benchmark_id: str
    split: str
    flags: dict[str, str]
    probe_aurocs: dict[str, dict[str, float]]
    leakage: Leakage | None

    def strongest_probe(self, split: str | None = None) -> tuple[str, float] | None:
        """The probe with the highest AUROC on a split, this panel's by default.

        Ties go to the probe the tool reports first, so the name is stable.
        """
        measured = self.probe_aurocs.get(split or self.split, {})
        names = [name for name in PROBE_CHECKS if name in measured]
        if not names:
            return None
        name = max(names, key=measured.__getitem__)
        return name, measured[name]

    @property
    def worst_flag(self) -> str | None:
        """The worst flag over the nine checks and the leakage comparison."""
        leakage = [self.leakage.flag] if self.leakage else []
        return worst_flag([*self.flags.values(), *leakage])


def worst_flag(flags: Iterable[str | None]) -> str | None:
    """The worst of `Pass`/`Warning`/`Fail`, ignoring `Unknown` and blanks."""
    ranked = [flag for flag in flags if flag in _SEVERITY]
    if not ranked:
        return None
    return max(ranked, key=lambda flag: _SEVERITY[flag])


def _flag(value: str, where: str) -> str:
    if value not in FLAGS:
        raise QCInvalid(f"{where}: flag {value!r} is not one of {', '.join(FLAGS)}")
    return value


def _percentage(value: str, where: str) -> float:
    try:
        return float(value.strip().rstrip("%"))
    except ValueError as exc:
        raise QCInvalid(f"{where}: {value!r} is not a percentage") from exc


def read(classes: Path | str, splits: Path | str) -> dict[tuple[str, str], Panel]:
    """Every split the QC measured, keyed `(benchmark ID, split)`."""
    flags: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    probes: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    with Path(classes).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            benchmark_id = f"{row['collection']}:{row['dataset_name']}"
            where = f"{benchmark_id} [{row['split']}] {row['check']}"
            if row["check"] not in CLASS_CHECKS:
                raise QCInvalid(f"{where}: not one of the nine class-distribution checks")
            flags[(benchmark_id, row["split"])][row["check"]] = _flag(row["flag"], where)
            if row["check"] in PROBE_CHECKS and row["au_roc"]:
                probes[benchmark_id][row["split"]][row["check"]] = float(row["au_roc"])

    leakage: dict[tuple[str, str], Leakage] = {}
    with Path(splits).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["check"] != LEAKAGE_CHECK:
                continue
            key = (f"{row['collection']}:{row['dataset_name']}", row["test_split"])
            where = f"{key[0]} [{key[1]}] {LEAKAGE_CHECK}"
            if key in leakage:
                raise QCInvalid(f"{where}: compared more than once")
            leakage[key] = Leakage(
                against=row["train_split"],
                flag=_flag(row["flag"], where),
                pct_found_in_against=_percentage(row["percentage_of_leaked_queries"], where),
                pct_of_against_found=_percentage(row["percentage_of_leaked_targets"], where),
            )

    return {
        key: Panel(
            benchmark_id=key[0],
            split=key[1],
            flags=dict(flags.get(key, {})),
            probe_aurocs={split: dict(values) for split, values in probes[key[0]].items()},
            leakage=leakage.get(key),
        )
        for key in sorted(set(flags) | set(leakage))
    }


@functools.lru_cache(maxsize=1)
def published() -> tuple[dict[tuple[str, str], Panel], str]:
    """The published QC results and the Zenodo record they come from."""
    classes, splits, record = truth.qc_tables()
    return read(classes, splits), record


def record_url(record: str) -> str:
    """The DOI link of a Zenodo record."""
    return f"https://doi.org/10.5281/zenodo.{record}"
