"""The audit's answer about each dataset: ten checks, ninety-three times.

This module reads one file — `qc/dataset_level_summary.csv` — and turns it into
what `gb-leaderboard render` prints above a benchmark's table: the worst flag over
the checks that scored, the strongest single probe and the AUROC it reaches on its
own, and how much of the scoring split is also in train.

**Ninety-three rows for ten tables, deliberately.** The Core Set is defined as the
datasets nothing was flagged `Fail` on, so almost everything the audit found sits
outside the scored ten and none of it renders here. The other 83 rows are read by
`genomic-benchmarks-audit`, which is where the catalogue and the browsable reports
live; the snapshot is kept whole rather than filtered to ten so that widening the
scored set is a change to `core_set.csv` and nothing else.

**A snapshot, and rendered from the snapshot.** The audit runs in
`GenBench2_paper`, writes into a `runs/` tree that is gitignored there, and
publishes its summary tables to Zenodo. Calling out at render time would make
every render depend on a network fetch; reading the upstream `runs/` tree would
make it depend on a checkout no runner has. So the rollup is copied here, with its
provenance recorded beside it, and the render is offline and byte-reproducible.
`qc/README.md` says what refreshes it.

**Not in `scorer/gb_leaderboard/data/`, deliberately.** The three files there are
pins of what `genomic-benchmarks-data` states, and the `contract` job checks every
one of them against the package. This one has no such check available: the audit
output is not in the package, and its source is a private repository CI cannot
reach. Filing it beside them would make that directory mean two things and would
ship, inside the wheel, a table the scorer never reads. It is a render input, so
it sits at the top level and this module takes a path.

Two distinctions the reader has to keep, because collapsing either one would
misreport what was measured:

`Unknown` is not a blank.
    `Unknown` is the tool's fourth flag — a check that ran and could not be
    scored — and it renders as itself. A blank is a check that had nothing to run
    on: `miRBench:AGO2_eCLIP_Klimentova2022` is test-only, so the leakage scan has
    no train split to compare against and its cell is empty rather than `Pass`.
    A blank read as `Pass` would claim a dataset was screened for leakage when it
    was not.

The worst flag is not a verdict on the dataset.
    `overall_verdict` keeps the name it has upstream because it is a column in an
    archived table. What it holds is the worst flag received across the ten
    checks, and `VOCABULARY.md` is what governs how that reaches a reader. A
    `Pass` establishes only that these ten checks do not separate the classes,
    which makes every number here a lower bound on what a learned model could
    recover.
"""

from __future__ import annotations

import csv
import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

REPO = Path(__file__).resolve().parents[2]
SNAPSHOT = REPO / "qc" / "dataset_level_summary.csv"
PROVENANCE = REPO / "qc" / "provenance.json"

# The nine class-distribution checks `evaluate-classes` runs, in the order the
# audit reports them, then the leakage scan `evaluate-splits` runs. Six probes and
# three integrity checks make the nine (VOCABULARY.md); the split is kept because
# the panel groups by it and because "integrity" and "probe" are the words the
# convention settled on.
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
LEAKAGE_SCAN = "Split leakage"
CHECKS = CLASS_CHECKS + (LEAKAGE_SCAN,)

FLAGS = ("Pass", "Warning", "Fail", "Unknown")

# `Unknown` is deliberately absent. It is a real state and not a middling one --
# a check that could not be scored is not worse than `Warning` and not better
# than `Pass`, and putting it on this scale would let it be summarised away.
_SEVERITY = {"Pass": 0, "Warning": 1, "Fail": 2}

# The columns of the snapshot, which is a projection of the rollup rather than a
# copy of it. `qc/README.md` says what was dropped and why.
SNAPSHOT_COLUMNS = (
    "collection",
    "dataset_name",
    "overall_verdict",
    "worst_class_flag",
    "n_checks_failed",
    "n_checks_warning",
    "n_checks_unknown",
    "n_checks_reported",
    "n_checks_scored",
    "strongest_probe",
    "max_probe_auroc",
    "max_probe_accuracy",
    "max_leaked_test_pct",
    "max_leaked_train_pct",
    "worst_leakage_comparison",
    "n_split_comparisons",
    *(f"flag: {name}" for name in CHECKS),
    "max_probe_auroc: test",
    "max_probe_auroc: test_leftout",
    "max_probe_auroc: train",
    "max_probe_auroc: val",
)

# The splits the rollup carries a per-split probe maximum for. `max_probe_auroc`
# is the maximum over all of them, which is the wrong denominator for
# `auroc_over_probe`: a submission scored on `test` has to be compared against the
# probe on `test`, not against a probe that did better on `train`.
PROBE_SPLITS = ("test", "test_leftout", "train", "val")

_PROJECTION = {
    "dataset_name": "dataset",
    **{column: column for column in SNAPSHOT_COLUMNS if column != "dataset_name"},
}


class SnapshotInvalid(ValueError):
    """The snapshot does not say what a snapshot of this rollup can say.

    Raised on read rather than tolerated, because every failure it catches is a
    file that was edited by hand: a flag outside the tool's four, an
    `overall_verdict` that is not the worst of the ten flags beside it, a dataset
    listed twice. The panel is the strongest single claim the site makes, and a
    hand-edited number reaching it is worse than a build that stops.
    """


@dataclass(frozen=True)
class Check:
    """One of the ten checks, on one dataset."""

    name: str
    flag: str | None

    @property
    def kind(self) -> str:
        """`probe`, `integrity` or `leakage scan` -- the words VOCABULARY.md uses."""
        if self.name in PROBE_CHECKS:
            return "probe"
        if self.name in INTEGRITY_CHECKS:
            return "integrity"
        return "leakage scan"

    @property
    def was_run(self) -> bool:
        """False for a check with nothing to run on. See the module docstring."""
        return self.flag is not None


@dataclass(frozen=True)
class Panel:
    """One dataset's row of the rollup, as the renderer reads it.

    Every field is a column of the rollup; none is computed here. More fields than
    the QC line prints, because the snapshot is read whole and validated whole —
    `read()` recomputes the two summary columns against the ten flags beside them,
    and it can only do that with all of them.

    What reaches a reader is quantities rather than a single chip, because a chip
    would not carry information: the worst flag over the ten checks is `Warning` or
    `Fail` on 88 of the 93 included datasets, and a badge reading `Fail` above
    nearly every table is one a reader learns to skip. "GC content alone reaches
    AUROC 0.909 here" is a sentence a reader can act on.
    """

    collection: str
    dataset_name: str
    overall_verdict: str
    worst_class_flag: str
    checks: tuple[Check, ...]
    n_checks_failed: int
    n_checks_warning: int
    n_checks_unknown: int
    n_checks_reported: int
    n_checks_scored: int
    strongest_probe: str | None
    max_probe_auroc: float | None
    max_probe_accuracy: float | None
    max_leaked_test_pct: float | None
    max_leaked_train_pct: float | None
    worst_leakage_comparison: str | None
    n_split_comparisons: int | None
    probe_auroc_by_split: dict[str, float]

    @property
    def benchmark_id(self) -> str:
        return f"{self.collection}:{self.dataset_name}"

    @property
    def class_checks(self) -> tuple[Check, ...]:
        """The nine `evaluate-classes` runs, without the leakage scan."""
        return tuple(check for check in self.checks if check.name != LEAKAGE_SCAN)

    @property
    def leakage_scan(self) -> Check:
        """The tenth check, which is a different tool run against split pairs."""
        return next(check for check in self.checks if check.name == LEAKAGE_SCAN)

    @property
    def flagged_fail(self) -> tuple[str, ...]:
        """Which checks flagged `Fail`. The Core Set criterion is this being empty."""
        return tuple(check.name for check in self.checks if check.flag == "Fail")

    def flag(self, check: str) -> str | None:
        """The flag for one named check. `None` means the check was not run."""
        for candidate in self.checks:
            if candidate.name == check:
                return candidate.flag
        raise KeyError(
            f"{check!r} is not one of the ten checks: {', '.join(CHECKS)}"
        )

    def probe_auroc_on(self, split: str) -> float | None:
        """The strongest probe's AUROC on one split, or `None` if it has none.

        Seven datasets have no `test` measurement because the audit found no test
        split to measure, and one has a `test_leftout` because it has two scoring
        splits. Returning `None` rather than falling back to `max_probe_auroc`
        keeps `auroc_over_probe` from quietly comparing a submission against a
        probe run on different rows.
        """
        return self.probe_auroc_by_split.get(split)

    def auroc_over_probe(self, auroc: float, split: str) -> float | None:
        """How far a submission beat the strongest single feature on that split.

        The best column the site can carry, and the reason a panel is a scoring
        axis rather than an asterisk: on a dataset where one hand-crafted feature
        reaches 0.90, an entry at 0.91 and an entry at 0.99 are different results
        and the raw AUROC alone does not say so. `None` where the probe was not
        measured on that split, because a difference against nothing is not zero.
        """
        probe = self.probe_auroc_on(split)
        return None if probe is None else auroc - probe


def worst_flag(flags: Iterable[str | None]) -> str | None:
    """The worst of `Pass`/`Warning`/`Fail`, ignoring `Unknown` and blanks.

    `Unknown` is skipped rather than ranked, which is why `n_checks_unknown` is
    rendered beside the worst flag rather than folded into it: "worst of what
    scored, and how many did not" is two numbers because it is two facts.
    """
    ranked = [flag for flag in flags if flag in _SEVERITY]
    if not ranked:
        return None
    return max(ranked, key=lambda flag: _SEVERITY[flag])


def _optional_float(value: str, column: str, where: str) -> float | None:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise SnapshotInvalid(f"{where}.{column}: {value!r} is not a number") from exc


def _optional_int(value: str, column: str, where: str) -> int | None:
    if value == "":
        return None
    try:
        # The rollup writes these as floats -- `2.0` -- because one row is blank
        # and pandas widened the column. The projection normalises it, and this
        # accepts either so a re-projected snapshot and an older one both read.
        number = float(value)
    except ValueError as exc:
        raise SnapshotInvalid(f"{where}.{column}: {value!r} is not a count") from exc
    if number != int(number):
        raise SnapshotInvalid(f"{where}.{column}: {value!r} is not a whole number")
    return int(number)


def _panel(row: dict[str, str]) -> Panel:
    where = f"{row['collection']}:{row['dataset_name']}"

    checks = []
    for name in CHECKS:
        flag = row[f"flag: {name}"]
        if flag not in FLAGS and flag != "":
            raise SnapshotInvalid(
                f"{where}: {name!r} is flagged {flag!r}, which is not one of "
                f"{', '.join(FLAGS)}. The four flags are the tool's output and a "
                f"fifth value means the snapshot was edited."
            )
        checks.append(Check(name=name, flag=flag or None))
    checks = tuple(checks)

    # Both summaries are recomputed rather than trusted. They are the two fields
    # the site puts in front of a reader first, and the rollup states them, so an
    # edit to a flag that left them alone would render a panel disagreeing with
    # itself.
    stated_overall = row["overall_verdict"]
    recomputed = worst_flag(check.flag for check in checks)
    if stated_overall != (recomputed or ""):
        raise SnapshotInvalid(
            f"{where}: overall_verdict is {stated_overall!r} but the worst of the "
            f"ten flags is {recomputed!r}."
        )
    stated_class = row["worst_class_flag"]
    recomputed_class = worst_flag(
        check.flag for check in checks if check.name != LEAKAGE_SCAN
    )
    if stated_class != (recomputed_class or ""):
        raise SnapshotInvalid(
            f"{where}: worst_class_flag is {stated_class!r} but the worst of the "
            f"nine class-distribution checks is {recomputed_class!r}."
        )

    probe_auroc_by_split = {}
    for split in PROBE_SPLITS:
        value = _optional_float(row[f"max_probe_auroc: {split}"], split, where)
        if value is not None:
            probe_auroc_by_split[split] = value

    return Panel(
        collection=row["collection"],
        dataset_name=row["dataset_name"],
        overall_verdict=stated_overall,
        worst_class_flag=stated_class,
        checks=checks,
        n_checks_failed=_optional_int(row["n_checks_failed"], "n_checks_failed", where) or 0,
        n_checks_warning=_optional_int(row["n_checks_warning"], "n_checks_warning", where) or 0,
        n_checks_unknown=_optional_int(row["n_checks_unknown"], "n_checks_unknown", where) or 0,
        n_checks_reported=_optional_int(row["n_checks_reported"], "n_checks_reported", where) or 0,
        n_checks_scored=_optional_int(row["n_checks_scored"], "n_checks_scored", where) or 0,
        strongest_probe=row["strongest_probe"] or None,
        max_probe_auroc=_optional_float(row["max_probe_auroc"], "max_probe_auroc", where),
        max_probe_accuracy=_optional_float(
            row["max_probe_accuracy"], "max_probe_accuracy", where
        ),
        max_leaked_test_pct=_optional_float(
            row["max_leaked_test_pct"], "max_leaked_test_pct", where
        ),
        max_leaked_train_pct=_optional_float(
            row["max_leaked_train_pct"], "max_leaked_train_pct", where
        ),
        worst_leakage_comparison=row["worst_leakage_comparison"] or None,
        n_split_comparisons=_optional_int(
            row["n_split_comparisons"], "n_split_comparisons", where
        ),
        probe_auroc_by_split=probe_auroc_by_split,
    )


def read(path: Path | str = SNAPSHOT) -> dict[str, Panel]:
    """Every panel in the snapshot, keyed by benchmark ID.

    Takes a path rather than resolving package data, because the snapshot is a
    repository file and not something the wheel carries -- see the module
    docstring. `panels()` is the cached call for the committed one.
    """
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if header != SNAPSHOT_COLUMNS:
            raise SnapshotInvalid(
                f"{path.name}: unexpected columns. Regenerate it with "
                f"scripts/regenerate_qc_snapshot.py rather than editing it; "
                f"missing {sorted(set(SNAPSHOT_COLUMNS) - set(header))}, "
                f"unexpected {sorted(set(header) - set(SNAPSHOT_COLUMNS))}."
            )
        panels: dict[str, Panel] = {}
        for row in reader:
            panel = _panel(row)
            if panel.benchmark_id in panels:
                raise SnapshotInvalid(
                    f"{panel.benchmark_id} appears twice in {path.name}."
                )
            panels[panel.benchmark_id] = panel
    if not panels:
        raise SnapshotInvalid(f"{path.name} has a header and no rows.")
    return panels


@functools.lru_cache(maxsize=1)
def panels() -> dict[str, Panel]:
    """The committed snapshot, read once."""
    return read(SNAPSHOT)


@functools.lru_cache(maxsize=1)
def provenance() -> dict:
    """Where the snapshot came from: run label, source, date, digest.

    A published QC line that cannot say which audit run produced it is not
    reproducible, which is the same rule `results/README.md` states for a scored
    row. The digest is of the upstream rollup, so a refresh that changes nothing
    is visible as a refresh that changes nothing.
    """
    return json.loads(PROVENANCE.read_text(encoding="utf-8"))


def project(rows: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """The rollup's 42 columns, as the snapshot's 30.

    Sorted by collection and dataset so a refresh is a diff of values rather than
    a reshuffle, and `n_split_comparisons` normalised from `2.0` to `2`.
    """
    projected = []
    for row in rows:
        missing = [
            source for source in _PROJECTION.values() if source not in row
        ]
        if missing:
            raise SnapshotInvalid(
                f"the rollup has no {', '.join(sorted(missing))}. The audit's "
                f"output moved; read what changed before re-projecting."
            )
        out = {
            column: row[source].strip() for column, source in _PROJECTION.items()
        }
        count = out["n_split_comparisons"]
        if count:
            out["n_split_comparisons"] = str(int(float(count)))
        projected.append(out)
    projected.sort(key=lambda row: (row["collection"], row["dataset_name"]))
    return projected


def snapshot_drift(
    stated: Sequence[dict[str, str]], pinned: Sequence[dict[str, str]]
) -> str | None:
    """What moved between the upstream rollup and the committed snapshot.

    Gained and lost datasets are reported apart from changed values, because they
    are different events: the audit covering a dataset it did not cover is an
    ingest, and a value moving on a dataset it already covered is a re-run.
    """
    ours = {(row["collection"], row["dataset_name"]): row for row in pinned}
    theirs = {(row["collection"], row["dataset_name"]): row for row in stated}

    gained = sorted(theirs.keys() - ours.keys())
    lost = sorted(ours.keys() - theirs.keys())
    moved = []
    for key in sorted(ours.keys() & theirs.keys()):
        for column in SNAPSHOT_COLUMNS:
            if ours[key][column] != theirs[key][column]:
                moved.append(
                    f"{key[0]}:{key[1]}.{column}: snapshot {ours[key][column]!r}, "
                    f"the run says {theirs[key][column]!r}"
                )

    parts = []
    if gained:
        parts.append(
            f"{len(gained)} dataset(s) the snapshot does not have: "
            + ", ".join(f"{c}:{d}" for c, d in gained[:5])
        )
    if lost:
        parts.append(
            f"{len(lost)} dataset(s) the run no longer has: "
            + ", ".join(f"{c}:{d}" for c, d in lost[:5])
        )
    if moved:
        parts.append(
            f"{len(moved)} value(s) moved:\n  " + "\n  ".join(moved[:20])
            + (f"\n  ... and {len(moved) - 20} more" if len(moved) > 20 else "")
        )
    return "; ".join(parts) if parts else None
