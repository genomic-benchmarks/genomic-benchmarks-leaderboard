"""The benchmark registry: 93 identifiers, pinned, and never typed by hand.

Step 2.10. Every benchmark name in this repository comes from here. The authority
is `data/frozen_splits.csv`, a snapshot of the corpus's own freeze fixture, so a
renamed collection is a one-line diff in one file rather than a search through
prose. The rename that motivated it — `genomic-benchmarks_v1` to
`genomic-benchmarks`, which rewrites every sequence ID in that collection — was
found in 24 places by a grep that a first pass had missed.

Four files, and the difference between them is who decides:

`frozen_splits.csv`
    What the corpus froze: 234 splits, their row counts, their ID digests, their
    `split_hash`, and whether the split may be redistributed. Not ours to decide,
    and not ours to edit — regenerate it from `datasets/frozen_ids.csv`.

`core_set.csv`
    Which ten the leaderboard launches on, in selection rank order. Also not ours
    to decide: the Core Set is the audit's selection over the corpus and the data
    package states it through `gbd.list_core_set()`, so this is a pin of that
    answer — regenerate it with `scripts/regenerate_core_set.py`.

`leaderboard.toml`
    What the leaderboard decided: which splits are scored and which class is
    positive where the data does not say. Ours, and deliberately not asked of the
    data package (DATA_PACKAGE.md 4.4, 4.5).

`dataset_info_snapshot.csv`
    A stand-in for `gbd.get_dataset_info()`, which cannot run yet. **Temporary.**
    See `data/README.md` for what deletes it.

Identity here is offline by construction: because the snapshot carries `n_rows`,
`id_prefix` and `ids_sha256` per split and the ID scheme is positional, a split's
entire ID set regenerates from 234 rows of CSV. So the validator's hardest check —
the submitted IDs are exactly the scoring split's ID set — needs no package, no
network and none of the 1.1 GB corpus.
"""

from __future__ import annotations

import csv
import functools
import json
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from typing import Iterator, Sequence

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

# Derived from task type once, here, and never stored per dataset: writing
# `public_metric: auroc` into 93 metadata entries is 93 chances to drift
# (CONTRACT.md 6). AUROC because it is threshold-free and is the statistic
# `genomic-benchmarks-qc` reports, so the QC panel and the table above it speak the
# same units; Spearman because it is rank-based and needs no agreement on output
# scale across targets that vary by orders of magnitude.
PUBLIC_METRIC = {
    "binary_classification": "auroc",
    "regression": "spearman",
}

# Computed and stored for every submission, not rendered by default. Not private:
# `results.json` is committed to a public repository.
SECONDARY_METRICS = {
    "binary_classification": (
        "auprc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "mcc",
        "brier",
    ),
    "regression": ("pearson", "r2", "mse", "mae"),
}

# Meaningless on a logit, so computed only when `score_scale: probability` is
# declared. Silently computing Brier on a logit publishes a number that looks like
# a finding and is not one; the CNN in `model_experiment` writes -3.75 and 1.66.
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
    positive_label_choice: str | None = field(default=None, repr=False)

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
        return PUBLIC_METRIC[self.task]

    @property
    def secondary_metrics(self) -> tuple[str, ...]:
        return SECONDARY_METRICS[self.task]

    @property
    def is_pair(self) -> bool:
        """Two sequence columns rather than one.

        miRBench pairs a gene fragment with a non-coding RNA; six GUE_v2
        enhancer-promoter datasets pair two regulatory elements. Derived from
        `seq_col`, which is already a list (DATA_PACKAGE.md 4.6).
        """
        return len(self.seq_col) > 1

    @property
    def positive_label(self) -> str:
        """Which `label_categories` key a prediction is the score for.

        The convention and the field are the same thing: a prediction is the score
        for `positive_label` (CONTRACT.md 6). Read off the class names where one of
        them is literally `positive`, which covers 71 of 75; taken from
        `leaderboard.toml` for the four where the choice is ours; and raising
        otherwise, because a benchmark whose classes are `sensitive` and
        `resistant` must stop the build rather than have a class picked for it.
        """
        if self.task != "binary_classification":
            raise ValueError(
                f"{self.benchmark_id} is {self.task}, which has no positive label"
            )
        if self.positive_label_choice is not None:
            return self.positive_label_choice
        categories = self.label_categories or {}
        named = [key for key, value in categories.items() if str(value).lower() == "positive"]
        if len(named) == 1:
            return named[0]
        raise ValueError(
            f"{self.benchmark_id}: label_categories {categories!r} does not name a "
            f"`positive` class, and no choice is recorded in leaderboard.toml. "
            f"Which class a prediction scores is not derivable here, and guessing "
            f"is silently wrong rather than loudly wrong. Add an entry under "
            f"[positive_label] and state the choice on the benchmark page."
        )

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
            f"{benchmark_id}: {field_name} is not available. It comes from "
            f"genomic-benchmarks-data via get_dataset_info(); see DATA_PACKAGE.md "
            f"section 2.1 for why that call cannot run yet, and "
            f"gb_leaderboard/data/README.md for the stand-in."
        )
        self.benchmark_id = benchmark_id
        self.field_name = field_name


def _data_file(name: str) -> str:
    return resources.files(__package__).joinpath("data", name).read_text(encoding="utf-8")


@functools.lru_cache(maxsize=1)
def config() -> dict:
    """The leaderboard's own decisions, parsed."""
    return tomllib.loads(_data_file("leaderboard.toml"))


@functools.lru_cache(maxsize=1)
def _read_core_set() -> tuple[str, ...]:
    """The pinned Core Set as benchmark IDs, in selection rank order.

    The ranks are checked to be exactly 1..N and the members to be distinct. Both
    are properties of what `gbd.list_core_set()` returns, so a file that fails
    either was hand-edited rather than regenerated — and a duplicated rank would
    otherwise resolve to whichever row sorted first and lose a benchmark quietly.
    """
    rows = list(csv.DictReader(_data_file("core_set.csv").splitlines()))
    ranks = [int(row["selection_rank"]) for row in rows]
    if sorted(ranks) != list(range(1, len(rows) + 1)):
        raise ValueError(
            f"core_set.csv has {len(rows)} rows and selection ranks {sorted(ranks)}, "
            f"which are not 1..{len(rows)}. It is a pin, not a list to edit: "
            f"regenerate it with scripts/regenerate_core_set.py."
        )
    ordered = sorted(rows, key=lambda row: int(row["selection_rank"]))
    benchmark_ids = tuple(
        f"{row['collection']}{ids.SEPARATOR}{row['dataset_name']}" for row in ordered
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
        }
    return info


@functools.lru_cache(maxsize=1)
def registry() -> dict[str, Benchmark]:
    """Every benchmark the leaderboard knows about, keyed by benchmark ID.

    93 of them. Built from the pinned snapshot plus this repository's own config,
    so it resolves with nothing installed and no network — which is what makes the
    validator runnable on a pull request that touches one prediction file.
    """
    frozen = _read_frozen_splits()
    info = _read_dataset_info()
    settings = config()
    default_scoring = tuple(settings["scoring"]["default"])
    per_benchmark = settings["scoring"].get("per_benchmark", {})
    positive = settings.get("positive_label", {})

    out: dict[str, Benchmark] = {}
    for (collection, dataset_name), splits in frozen.items():
        benchmark_id = f"{collection}{ids.SEPARATOR}{dataset_name}"
        scoring = tuple(per_benchmark.get(benchmark_id, default_scoring))
        missing = [name for name in scoring if name not in splits]
        if missing:
            raise ValueError(
                f"{benchmark_id}: leaderboard.toml scores {missing}, which the "
                f"frozen snapshot does not have. Its splits are {sorted(splits)}."
            )
        spec = info.get((collection, dataset_name), {})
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
            positive_label_choice=positive.get(benchmark_id),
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
    """The ten Core Set benchmarks, in selection rank order.

    Read from `data/core_set.csv`, which is a pin and not a list this repository
    maintains: the Core Set is the audit's selection over the corpus, the data
    package states it through `gbd.list_core_set()`, and `test_contract.py` is
    what fails when the two stop agreeing. Regenerate the pin rather than editing
    it — `scripts/regenerate_core_set.py`.

    The pin exists rather than a live call for the same reason `frozen_splits.csv`
    does: pinning the package has to keep pinning the exact set of benchmarks the
    leaderboard scores (DATA_PACKAGE.md 5), and `registry()` resolves with nothing
    installed and no network. Membership that followed whichever wheel happened to
    be installed would also make removal automatic, which CONTRACT.md 8 says it
    is not.

    Not sorted: rank 1 is `transcription_factor_prediction_mouse_2` and the order
    carries the facet-coverage argument (CONTRACT.md 8).
    """
    benchmark_ids = _read_core_set()
    for benchmark_id in benchmark_ids:
        get(benchmark_id)
    return benchmark_ids


def core_set_drift(stated: Sequence[tuple[str, str]]) -> str | None:
    """How the pin differs from what the package now states, or `None`.

    Takes the package's answer rather than fetching it, so this module stays
    offline and `gb_leaderboard.truth` stays the only importer of
    `genomic_benchmarks_data`. Both `test_contract.py` and
    `scripts/regenerate_core_set.py` report through here, so a developer and CI
    read the same sentence.

    The two directions are not the same change and the message says which is
    which (CONTRACT.md 8). A benchmark the package gained is routine: regenerate
    and ship. A benchmark the package no longer names is not, because results
    computed against it stay up under the version they were computed on — so that
    difference needs a decision about the site before the pin moves. Rank alone
    moving is the third case: the set is unchanged and the order that carries the
    facet-coverage argument is not, which is a regenerate.
    """
    pinned = _read_core_set()
    now = tuple(
        f"{collection}{ids.SEPARATOR}{dataset_name}"
        for collection, dataset_name in stated
    )
    if pinned == now:
        return None

    was, is_now = set(pinned), set(now)
    gained = [entry for entry in now if entry not in was]
    lost = [entry for entry in pinned if entry not in is_now]

    if not gained and not lost:
        return (
            f"the Core Set holds the same {len(pinned)} benchmarks and their "
            f"selection ranks have moved. Pinned order {list(pinned)}; the "
            f"package now states {list(now)}. Regenerate the pin."
        )

    parts = []
    if gained:
        parts.append(
            f"the package states {len(gained)} the pin does not have "
            f"({', '.join(gained)}) — a routine addition, so regenerate the pin"
        )
    if lost:
        parts.append(
            f"the pin holds {len(lost)} the package no longer states "
            f"({', '.join(lost)}) — removing a benchmark is not routine "
            f"(CONTRACT.md 8), because results computed against it stay up under "
            f"the version they were computed on. Decide what the site does with "
            f"those results before regenerating"
        )
    return "; ".join(parts) + "."


def redistribution_tier(benchmark_id: str, split: str | None = None) -> str:
    """The tier that decides how a consumer gets this benchmark's bytes.

    Per split, because the tier is recorded per split. The whole-benchmark answer
    is `Benchmark.redistribution`; this is the same thing reached by ID, for
    callers that have one rather than a resolved benchmark.
    """
    benchmark = get(benchmark_id)
    if split is not None:
        return benchmark.splits[split].redistribution
    return benchmark.redistribution


# The pin's columns, in file order. Named once because three things need the same
# list: the drift comparison below, the regeneration script that writes the file,
# and `_read_frozen_splits()` above, which is the reader they both have to keep
# satisfied.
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

# The three that say what a split *is*, as opposed to how it may be delivered.
# Separated because the two kinds of drift are not the same event: a split_hash
# that moved means the rows changed and every result computed against them is
# stale, while a redistribution that moved means a licence was looked up and only
# the delivery route changes. `frozen_splits_drift()` reports them apart so the
# difference survives into the message a maintainer reads.
_IDENTITY_COLUMNS = ("n_rows", "ids_sha256", "split_hash")


def frozen_splits_drift(stated: Sequence[dict[str, str]]) -> str | None:
    """How the pin differs from what the package now states, or `None`.

    Takes the package's answer rather than fetching it, for the reason
    `core_set_drift()` does: this module stays offline and `gb_leaderboard.truth`
    stays the only importer of `genomic_benchmarks_data`. `tests/test_contract.py`
    and `scripts/regenerate_frozen_splits.py` both report through here.

    Three kinds of difference, reported separately because they are three
    different events (`data/README.md`):

    a split gained or lost
        The corpus grew or dropped one. Regenerating is right; a lost split wants
        the same thought a lost benchmark does (`CONTRACT.md` section 8), because
        results computed against it stay up.

    an identity column moved
        `n_rows`, `ids_sha256` or `split_hash`. The rows themselves changed, so
        every published result on that split was computed against different data.
        This is the one that is not a regeneration — it is a version bump
        (`CONTRACT.md` section 4), and regenerating the pin without one silently
        repoints old results at new rows.

    a delivery column moved
        `redistribution`, `id_in_file`, `major_version`, `id_prefix`. A licence
        was looked up or a file gained a column. Regenerate.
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
        for column in FROZEN_SPLIT_COLUMNS[3:]:
            was, is_now = pinned[key][column], str(now[key][column])
            if was != is_now:
                where = "/".join(key[:2]) + f" [{key[2]}]"
                sentence = f"{where} {column} {was!r} -> {is_now!r}"
                if column in _IDENTITY_COLUMNS:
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
            f"{', ...' if len(lost) > 5 else ''}) — results computed against a "
            f"split that has gone stay up under the version they were computed "
            f"on (CONTRACT.md 8), so decide what the site does with them first"
        )
    if identity:
        parts.append(
            f"{len(identity)} split(s) changed identity, which means the rows "
            f"changed and every result computed against them was computed "
            f"against different data — this is a version bump (CONTRACT.md 4) "
            f"and not a regeneration: {'; '.join(identity[:5])}"
            f"{'; ...' if len(identity) > 5 else ''}"
        )
    if delivery:
        parts.append(
            f"{len(delivery)} split(s) changed how they are delivered, which "
            f"moves no number: {'; '.join(delivery[:5])}"
            f"{'; ...' if len(delivery) > 5 else ''}"
        )
    return "; ".join(parts) + "."
