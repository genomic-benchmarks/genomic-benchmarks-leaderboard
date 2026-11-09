"""The benchmark registry: 93 identifiers, pinned, and never typed by hand.

Every benchmark name in this repository comes from here, and everything here
resolves offline, from three files in `data/`:

`frozen_splits.csv`
    What the corpus froze: 234 splits, their row counts, their ID digests, their
    `split_hash`, and whether the split may be redistributed. Regenerate it with
    `scripts/regenerate_frozen_splits.py`; never edit it.

`core_set.csv`
    The Core Set: which benchmarks the leaderboard scores. Membership is the data
    package's `core_set` flag. Regenerate it with `scripts/regenerate_core_set.py`.

`dataset_info_snapshot.csv`
    `gbd.get_dataset_info()` for all 93 datasets: task type, sequence and label
    columns, classes, positive label, scoring splits and scoring metric.
    Regenerate it with `scripts/regenerate_dataset_info.py`.

All three are copies of what `genomic-benchmarks-data` states, pinned so that
validating a pull request needs no install, and compared against the package by
the `contract` job.

Because the snapshot carries `n_rows`, `id_prefix` and `ids_sha256` per split and
the ID scheme is positional, a split's entire ID set regenerates from CSV. So the
validator's hardest check -- the submitted IDs are exactly the scoring splits' ID
sets -- needs no package, no network and no download.
"""

from __future__ import annotations

import csv
import functools
import json
from dataclasses import dataclass
from importlib import resources
from typing import Iterable, Iterator, Sequence

from . import ids

# `Binary classification` and `Regression` are the only two spellings among the 93
# included datasets. Four collections wrote `Binary classification` and two wrote
# `Binary Classification` earlier in the corpus's life, which is why comparing raw
# strings is not safe and why this mapping is keyed on a normalized form.
# Multiclass and multi-label are out of scope for v1 (CONTRACT.md 1) and are
# absent from the included set, but they are named here so an out-of-scope task
# arrives as a stated exclusion rather than a KeyError.
_TASKS = {
    "binary classification": "binary_classification",
    "regression": "regression",
    "multiclass classification": "multiclass_classification",
    "multi-class classification": "multiclass_classification",
    "multilabel classification": "multilabel_classification",
    "multi-label classification": "multilabel_classification",
}

IN_SCOPE_TASKS = frozenset({"binary_classification", "regression"})

# Every metric the scorer computes, per task. The public one is the dataset's
# `scoring_metric` in the data package's metadata; the rest are secondary, computed
# and stored for every submission and not rendered by default. Not private:
# `results.json` is committed to a public repository.
METRICS = {
    "binary_classification": (
        "auroc",
        "auprc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "mcc",
        "brier",
    ),
    "regression": ("spearman", "pearson", "r2", "mse", "mae"),
}

# The package's spelling of a `scoring_metric`, normalized, to the scorer's name.
# A spelling not listed here stops the build rather than scoring a metric the
# package did not ask for.
SCORING_METRICS = {
    "average precision score": "auprc",
    "spearman correlation": "spearman",
}

# Meaningless on a logit, so computed only when `score_scale: probability` is
# declared. Silently computing Brier on a logit publishes a number that looks like
# a finding and is not one; a CNN's raw output is a logit such as -3.75 or 1.66.
CALIBRATION_SENSITIVE = frozenset({"accuracy", "balanced_accuracy", "f1", "mcc", "brier"})

# Three values, from the corpus's licence audit. `permitted` means the split file
# itself is republished and carries its ID column; `denied` and `unknown` mean it
# is not, so a consumer fetches from the original source and composes the index
# from row order, checking `split_hash` before any ID is handed out.
REDISTRIBUTION_TIERS = frozenset({"permitted", "denied", "unknown"})


def normalize_task(task_type: str) -> str:
    """`Binary classification` -> `binary_classification`.

    Raises on an unrecognised spelling rather than passing it through: a task type
    the leaderboard has no public metric for must stop the build.
    """
    key = " ".join(str(task_type).strip().lower().split())
    try:
        return _TASKS[key]
    except KeyError:
        raise ValueError(
            f"task type {task_type!r} is not one of the four in CONTRACT.md "
            f"section 2. Known spellings: {sorted(_TASKS)}"
        ) from None


@dataclass(frozen=True)
class Split:
    """One frozen split of one benchmark."""

    split: str
    major_version: str
    n_rows: int
    id_prefix: str
    ids_sha256: str
    split_hash: str
    redistribution: str
    id_in_file: bool

    @property
    def redistributable(self) -> bool:
        """Whether our own copy of this split's file may be published.

        `unknown` is treated as `denied`. It is an unanswered question rather than
        a refusal — 24 mRNABench splits whose upstream licence is unstated — but
        the safe reading of an unanswered licence question is the restrictive one.
        """
        return self.redistribution == "permitted"

    def id_set(self) -> set[str]:
        """Every ID in this split, regenerated from its row count.

        No file is read. `verify_ids()` is what says the regeneration is right.
        """
        return set(self.iter_ids())

    def iter_ids(self) -> Iterator[str]:
        """Every ID in this split, in row order, streamed."""
        for index in range(self.n_rows):
            yield f"{self.id_prefix}{index:0{ids.INDEX_WIDTH}d}"

    def verify_ids(self) -> bool:
        """Whether the regenerated ID list still hashes to the pinned digest."""
        collection, dataset_name, major_version, split, _ = ids.parse(
            f"{self.id_prefix}{0:0{ids.INDEX_WIDTH}d}"
        )
        return (
            ids.ids_sha256(collection, dataset_name, split, self.n_rows, major_version)
            == self.ids_sha256
        )


@dataclass(frozen=True)
class Benchmark:
    """One benchmark: a dataset, with the target folded into its name.

    `CONTRACT.md` section 2 — a dataset is a benchmark, there is no separate
    row-set level, and the ID is `<collection>:<dataset>`.
    """

    collection: str
    dataset_name: str
    splits: dict[str, Split]
    scoring_splits: tuple[str, ...]
    task_type_raw: str | None = None
    task_category: str | None = None
    molecular_level: str | None = None
    species: str | None = None
    seq_col: tuple[str, ...] = ()
    label_col: str | None = None
    label_categories: dict[str, str] | None = None
    stated_positive_label: str | None = None
    stated_scoring_metric: str | None = None

    @property
    def benchmark_id(self) -> str:
        return f"{self.collection}{ids.SEPARATOR}{self.dataset_name}"

    @property
    def major_version(self) -> str:
        """The dataset's major version. One per dataset, shared by its splits."""
        versions = {split.major_version for split in self.splits.values()}
        if len(versions) != 1:
            raise ValueError(
                f"{self.benchmark_id}: splits disagree on major version "
                f"{sorted(versions)}. Versions are per dataset (CONTRACT.md 4), "
                f"so this is a corrupt snapshot rather than a supported state."
            )
        return versions.pop()

    @property
    def task(self) -> str:
        """The normalized task type. Raises when the snapshot has no task type."""
        if self.task_type_raw is None:
            raise SpecUnavailable(self.benchmark_id, "task_type")
        return normalize_task(self.task_type_raw)

    @property
    def redistribution(self) -> str:
        """The most restrictive tier across this benchmark's splits.

        A benchmark whose splits disagree reports the restrictive one: the scoring
        split is what has to be fetchable, and a mixed benchmark is not a simple
        case to route. `unknown` sorts as restrictive for the reason
        `Split.redistributable` gives -- an unanswered licence question is not a
        yes.
        """
        tiers = {split.redistribution for split in self.splits.values()}
        for tier in ("denied", "unknown", "permitted"):
            if tier in tiers:
                return tier
        raise ValueError(f"{self.benchmark_id}: no redistribution tier recorded")

    @property
    def public_metric(self) -> str:
        """The metric a table publishes: the package's `scoring_metric`."""
        if self.stated_scoring_metric is None:
            raise SpecUnavailable(self.benchmark_id, "scoring_metric")
        key = " ".join(self.stated_scoring_metric.strip().lower().split())
        metric = SCORING_METRICS.get(key)
        if metric is None:
            raise ValueError(
                f"{self.benchmark_id}: scoring_metric {self.stated_scoring_metric!r} "
                f"is not one the scorer knows. Known spellings: {sorted(SCORING_METRICS)}"
            )
        if metric not in METRICS[self.task]:
            raise ValueError(
                f"{self.benchmark_id}: scoring_metric {self.stated_scoring_metric!r} "
                f"is not a metric for {self.task}"
            )
        return metric

    @property
    def positive_label(self) -> str:
        """Which `label_categories` key a prediction is the score for.

        The data package's `positive_label` (CONTRACT.md 6). Raises when it is
        missing or names no class, because guessing which class a prediction
        scores is silently wrong rather than loudly wrong.
        """
        if self.task != "binary_classification":
            raise ValueError(
                f"{self.benchmark_id} is {self.task}, which has no positive label"
            )
        if self.stated_positive_label is None:
            raise SpecUnavailable(self.benchmark_id, "positive_label")
        if self.stated_positive_label not in (self.label_categories or {}):
            raise ValueError(
                f"{self.benchmark_id}: positive_label {self.stated_positive_label!r} "
                f"is not a key of label_categories {self.label_categories!r}."
            )
        return self.stated_positive_label

    def scoring_split(self, requested: str | None = None) -> Split:
        """The split to score against, checking the request is one of ours.

        `requested` may be omitted only where there is no choice, which is every
        benchmark except `AGO2_eCLIP_Manakov2022`.
        """
        if requested is None:
            if len(self.scoring_splits) != 1:
                raise ValueError(
                    f"{self.benchmark_id} has {len(self.scoring_splits)} scoring "
                    f"splits {list(self.scoring_splits)}, so `scoring_split` is "
                    f"required on the submission."
                )
            requested = self.scoring_splits[0]
        if requested not in self.scoring_splits:
            raise ValueError(
                f"{self.benchmark_id}: {requested!r} is not a scoring split. "
                f"Scored splits are {list(self.scoring_splits)}; the split does "
                f"{'' if requested in self.splits else 'not '}exist in the corpus."
            )
        return self.splits[requested]


class SpecUnavailable(LookupError):
    """A field the data package owns is not reachable yet.

    Distinct from a missing benchmark. Raised where the leaderboard's stand-in
    snapshot has no value and the real API cannot be called, so the message can
    name the package and the step rather than surfacing as a None three calls down.
    """

    def __init__(self, benchmark_id: str, field_name: str):
        super().__init__(
            f"{benchmark_id}: {field_name} is not in data/dataset_info_snapshot.csv. "
            f"It comes from genomic-benchmarks-data via get_dataset_info(); "
            f"regenerate the snapshot from the package."
        )
        self.benchmark_id = benchmark_id
        self.field_name = field_name


def _data_file(name: str) -> str:
    return resources.files(__package__).joinpath("data", name).read_text(encoding="utf-8")


def core_set_order(member: tuple[str, str]) -> tuple[str, str]:
    """The sort key for Core Set members: alphabetical, ignoring case."""
    collection, dataset_name = member
    return collection.casefold(), dataset_name.casefold()


@functools.lru_cache(maxsize=1)
def _read_core_set() -> tuple[str, ...]:
    """The pinned Core Set as benchmark IDs, alphabetically.

    The members are checked to be distinct, so a hand-edited file fails here
    rather than losing a benchmark quietly.
    """
    rows = list(csv.DictReader(_data_file("core_set.csv").splitlines()))
    members = sorted(
        ((row["collection"], row["dataset_name"]) for row in rows), key=core_set_order
    )
    benchmark_ids = tuple(
        f"{collection}{ids.SEPARATOR}{dataset_name}" for collection, dataset_name in members
    )
    if len(set(benchmark_ids)) != len(benchmark_ids):
        raise ValueError(
            f"core_set.csv names the same benchmark twice: {list(benchmark_ids)}. "
            f"Regenerate it with scripts/regenerate_core_set.py."
        )
    return benchmark_ids


def _read_frozen_splits() -> dict[tuple[str, str], dict[str, Split]]:
    rows = csv.DictReader(_data_file("frozen_splits.csv").splitlines())
    out: dict[tuple[str, str], dict[str, Split]] = {}
    for row in rows:
        tier = row["redistribution"]
        if tier not in REDISTRIBUTION_TIERS:
            raise ValueError(
                f"{row['collection']}/{row['dataset_name']} split {row['split']}: "
                f"redistribution {tier!r} is not one of {sorted(REDISTRIBUTION_TIERS)}"
            )
        split = Split(
            split=row["split"],
            major_version=row["major_version"],
            n_rows=int(row["n_rows"]),
            id_prefix=row["id_prefix"],
            ids_sha256=row["ids_sha256"],
            split_hash=row["split_hash"],
            redistribution=tier,
            id_in_file=row["id_in_file"] == "true",
        )
        out.setdefault((row["collection"], row["dataset_name"]), {})[split.split] = split
    return out


def _read_dataset_info() -> dict[tuple[str, str], dict[str, object]]:
    """The stand-in for `gbd.get_dataset_info()`. See `data/README.md`."""
    info: dict[tuple[str, str], dict[str, object]] = {}
    for row in csv.DictReader(_data_file("dataset_info_snapshot.csv").splitlines()):
        info[(row["collection"], row["dataset_name"])] = {
            "task_type": row["task_type"] or None,
            "task_category": row["task_category"] or None,
            "molecular_level": row["molecular_level"] or None,
            "species": row["species"] or None,
            "seq_col": tuple(part for part in row["seq_col"].split("|") if part),
            "label_col": row["label_col"] or None,
            "label_categories": json.loads(row["label_categories"]) if row["label_categories"] else None,
            "positive_label": row["positive_label"] or None,
            "scoring_splits": tuple(part for part in row["scoring_splits"].split("|") if part),
            "scoring_metric": row["scoring_metric"] or None,
        }
    return info


@functools.lru_cache(maxsize=1)
def registry() -> dict[str, Benchmark]:
    """Every benchmark the leaderboard knows about, keyed by benchmark ID.

    93 of them. Built from the pins, so it resolves with nothing installed and no
    network — which is what makes the validator runnable on a pull request that
    touches one prediction file.
    """
    frozen = _read_frozen_splits()
    info = _read_dataset_info()

    out: dict[str, Benchmark] = {}
    for (collection, dataset_name), splits in frozen.items():
        benchmark_id = f"{collection}{ids.SEPARATOR}{dataset_name}"
        spec = info.get((collection, dataset_name), {})
        scoring = spec.get("scoring_splits", ())
        missing = [name for name in scoring if name not in splits]
        if missing:
            raise ValueError(
                f"{benchmark_id}: the package scores {missing}, which the frozen "
                f"snapshot does not have. Its splits are {sorted(splits)}."
            )
        out[benchmark_id] = Benchmark(
            collection=collection,
            dataset_name=dataset_name,
            splits=splits,
            scoring_splits=scoring,
            task_type_raw=spec.get("task_type"),
            task_category=spec.get("task_category"),
            molecular_level=spec.get("molecular_level"),
            species=spec.get("species"),
            seq_col=spec.get("seq_col", ()),
            label_col=spec.get("label_col"),
            label_categories=spec.get("label_categories"),
            stated_positive_label=spec.get("positive_label"),
            stated_scoring_metric=spec.get("scoring_metric"),
        )
    return out


def list_benchmarks(collection: str | None = None) -> list[str]:
    """Benchmark IDs, sorted. Optionally one collection's."""
    return sorted(
        benchmark_id
        for benchmark_id, benchmark in registry().items()
        if collection is None or benchmark.collection == collection
    )


def list_collections() -> list[str]:
    return sorted({benchmark.collection for benchmark in registry().values()})


def get(benchmark_id: str) -> Benchmark:
    """One benchmark, or a `KeyError` that says what was close.

    The near-miss list is the point: `GUE_v2:H3K4me3` and a stale
    `genomic-benchmarks_v1:human_ocr_ensembl` should both come back with the name
    that exists, not with a bare KeyError.
    """
    known = registry()
    if benchmark_id in known:
        return known[benchmark_id]
    collection, _, dataset = str(benchmark_id).partition(ids.SEPARATOR)
    near = [
        candidate
        for candidate in known
        if dataset and dataset in candidate
    ] or list_benchmarks(collection if collection in list_collections() else None)
    raise KeyError(
        f"unknown benchmark {benchmark_id!r}. It must be one of the 93 in "
        f"gb_leaderboard/data/frozen_splits.csv, written "
        f"<collection>:<dataset>. Closest: {sorted(near)[:5]}"
    )


@functools.lru_cache(maxsize=1)
def launch_set() -> tuple[str, ...]:
    """The Core Set benchmarks, alphabetically.

    Read from `data/core_set.csv`, a pin of the data package's `core_set` flags
    that `test_contract.py` compares against the package. A pin rather than a live
    call so that the scored set resolves offline and does not move with whichever
    build of the package is installed.
    """
    benchmark_ids = _read_core_set()
    for benchmark_id in benchmark_ids:
        get(benchmark_id)
    return benchmark_ids


def scoring_targets() -> tuple[tuple[Benchmark, Split], ...]:
    """Every Core Set scoring split, as `(benchmark, split)`, in table order.

    What a submission has to cover: one prediction per ID of each of these. Core
    Set order, then each benchmark's own scoring-split order.
    """
    return tuple(
        (benchmark, benchmark.splits[name])
        for benchmark in (get(benchmark_id) for benchmark_id in launch_set())
        for name in benchmark.scoring_splits
    )


def core_set_drift(stated: Iterable[tuple[str, str]]) -> str | None:
    """How the pinned Core Set's membership differs from the package's, or `None`.

    Takes the package's answer rather than fetching it, so this module stays
    offline.
    """
    pinned = set(_read_core_set())
    now = {
        f"{collection}{ids.SEPARATOR}{dataset_name}"
        for collection, dataset_name in stated
    }
    if pinned == now:
        return None

    parts = []
    gained = sorted(now - pinned)
    lost = sorted(pinned - now)
    if gained:
        parts.append(
            f"the package flags {len(gained)} the pin does not have "
            f"({', '.join(gained)})"
        )
    if lost:
        parts.append(
            f"the pin holds {len(lost)} the package no longer flags "
            f"({', '.join(lost)}); a submission covers every Core Set benchmark, "
            f"so every published entry was scored on these"
        )
    return "; ".join(parts) + ". Regenerate data/core_set.csv and read the diff."


# The pin's columns, in file order.
FROZEN_SPLIT_COLUMNS = (
    "collection",
    "dataset_name",
    "split",
    "major_version",
    "n_rows",
    "id_prefix",
    "ids_sha256",
    "split_hash",
    "redistribution",
    "id_in_file",
)

# The columns the data package's metadata states, which is what the pin can be
# compared against without downloading anything. `id_prefix` and `ids_sha256`
# derive from `major_version` and `n_rows`; `split_hash` is checked against the
# served rows every time a split is scored.
STATED_SPLIT_COLUMNS = ("major_version", "n_rows", "redistribution", "id_in_file")

def frozen_splits_drift(stated: Sequence[dict[str, str]]) -> str | None:
    """How the pin differs from what the package now states, or `None`.

    Compares `STATED_SPLIT_COLUMNS`. Three kinds of difference, reported apart
    because they are different events:

    a split gained or lost
        The corpus grew or dropped one.

    `n_rows` moved
        The rows changed, so every result computed against them is stale. That is
        a major version bump in the corpus, not a regeneration of the pin.

    a delivery column moved
        `redistribution`, `id_in_file` or `major_version`: a licence was looked
        up, a file gained a column, or a version was bumped. Regenerate.
    """
    pinned = {
        (row["collection"], row["dataset_name"], row["split"]): row
        for row in csv.DictReader(_data_file("frozen_splits.csv").splitlines())
    }
    now = {
        (row["collection"], row["dataset_name"], row["split"]): row for row in stated
    }

    gained = sorted(key for key in now if key not in pinned)
    lost = sorted(key for key in pinned if key not in now)

    identity: list[str] = []
    delivery: list[str] = []
    for key in sorted(set(pinned) & set(now)):
        for column in STATED_SPLIT_COLUMNS:
            was, is_now = pinned[key][column], str(now[key][column])
            if was != is_now:
                where = "/".join(key[:2]) + f" [{key[2]}]"
                sentence = f"{where} {column} {was!r} -> {is_now!r}"
                if column == "n_rows":
                    identity.append(sentence)
                else:
                    delivery.append(sentence)

    if not (gained or lost or identity or delivery):
        return None

    parts = []
    if gained:
        parts.append(
            f"the package states {len(gained)} split(s) the pin does not have "
            f"({', '.join('/'.join(key) for key in gained[:5])}"
            f"{', ...' if len(gained) > 5 else ''})"
        )
    if lost:
        parts.append(
            f"the pin holds {len(lost)} split(s) the package no longer states "
            f"({', '.join('/'.join(key) for key in lost[:5])}"
            f"{', ...' if len(lost) > 5 else ''})"
        )
    if identity:
        parts.append(
            f"{len(identity)} split(s) changed row count, which means the rows "
            f"changed and every result computed against them was computed "
            f"against different data; that is a version bump in the corpus, "
            f"not a regeneration: {'; '.join(identity[:5])}"
            f"{'; ...' if len(identity) > 5 else ''}"
        )
    if delivery:
        parts.append(
            f"{len(delivery)} split(s) changed how they are delivered, which "
            f"moves no number: {'; '.join(delivery[:5])}"
            f"{'; ...' if len(delivery) > 5 else ''}"
        )
    return "; ".join(parts) + "."
