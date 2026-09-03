"""Where ground truth comes from, and what to do while it cannot come from there.

`CONTRACT.md` section 6: the leaderboard holds no benchmark data and learns
everything it knows about a benchmark through the `genomic-benchmarks-data` API.
This module is the whole of that dependency. Nothing else in this package imports
`genomic_benchmarks_data`, so the surface the two repositories have to agree on is
one file long.

The calls it uses, and they are the real names rather than the ones
`CONTRACT.md` section 6 still lists:

    gbd.get_dataset_info(collection, dataset_name)
    gbd.load_dataset(collection, dataset_name, split)
    gbd.schema_version()
    gbd.list_core_set()
    gbd.list_collections()
    gbd.list_datasets(collection)
    gbd.get_split_info(collection, dataset_name, split)
    gbd.id_prefix(collection, dataset_name, split, major_version)
    gbd.sequence_ids(collection, dataset_name, split, n_rows, major_version)
    gbd.ids_digest(identifiers)

The last six arrived with `frozen_splits()` below, which is what lets
`data/frozen_splits.csv` be regenerated from the package rather than from a
checkout of `GenBench2_paper` that CI cannot reach. They are all already public
names in the package, but they do widen the surface the two repositories have to
agree on, and `CONTRACT.md` section 6 has not been amended to list them.

`list_core_set()` is here rather than in `benchmarks` for the reason this module
exists: it is the fourth call, not a fourth importer. What reads it is the
contract test, comparing the package's answer to `data/core_set.csv` — the
leaderboard never takes its launch set live off whichever wheel is installed
(`benchmarks.launch_set()` says why).

`benchmark_spec()`, `list_benchmarks()`, `load_split_ids()` and `qc_results()` are
in the contract and not in the package; four of the eleven contract edits in
`DATA_PACKAGE.md` section 3 are about exactly that, and the withdrawal reasoning is
in section 4. The leaderboard's adapter assembles the spec itself, which is why
`get_dataset_info()` — a public API, not a metadata file — is a fair thing to depend
on. `(collection, dataset_name)` rather than one identifier is fine too:
`split(":", 1)` is unambiguous and total, since no name in the corpus contains a
colon and the freeze asserts it stays that way.

**The blocking condition named through the rest of this file has cleared.** Per
`DATA_PACKAGE.md` section 2.1 the package bundled no metadata, so
`import genomic_benchmarks_data` succeeded and every call through it raised. It
now ships seven collection files inside the wheel, and `get_dataset_info()`,
`schema_version()` and `list_core_set()` answer.

`load_dataset()` answers too now, though not yet off the published corpus. Against
Hugging Face the upload is still the blocker rather than the package: on
2026-09-03 every Core Set split checked served bytes whose SHA-256 is not the one
the bundled metadata records, so `download_dataset()` deletes the file and raises
`Checksum mismatch`. The rows were the right rows — `split_hash` matched exactly —
but the published `.csv.gz` also carried no `id` column where the metadata's
`all_columns` says it does, and `_from_rows` below refuses a split it cannot join
on ID.

What changed is that the package now has a local-mirror mode of its own:
`GENOMIC_BENCHMARKS_LOCAL_MIRROR`, pointed at a `GenBench2_paper` checkout, makes
it resolve a fetch to the frozen file on disk instead of to the URL, with every
check it would otherwise make still running. So the `package` route above works
end to end today — all eleven Core Set scoring splits load through it — and it is
the production code path, not a stand-in for it. Only the bytes' origin differs,
which is what `_package_source()` records so the difference reaches the result
row. `data/README.md` says what deletes each stand-in.

That leaves `local_corpus` for the one case the mirror cannot cover: the package
not being installed at all. It is still not on PyPI, which is why it is an
optional dependency here rather than a required one, and why
`package_available()` tests a call rather than an import.

So there are three routes, tried in order, and every result row records which one
it took:

`package`
    The real thing, and nothing has to change when the upload lands. Recorded as
    `package+local_mirror` when the package was serving a checkout rather than
    the published corpus — same code, same checks, same rows, and not
    reproducible by anyone else, which is the part a published row has to say.

`local_corpus`
    `GB_LEADERBOARD_LOCAL_CORPUS` pointing at a checkout of the frozen corpus —
    the `datasets/` tree in `GenBench2_paper`, whose layout is the `dataset_path`
    column of the freeze fixture. Note the difference from the package's mirror,
    which wants the repository root rather than the `datasets/` tree, because it
    also serves the QC results from `runs/`. **Maintainer-only.** It is what
    makes the scorer checkable against
    `runs/qc_baseline/published/tables/baseline_results.csv` before anything is
    published, which is the order the plan asks for: scoring code first,
    published numbers after the upload. A row scored this way is marked
    `truth_source: local_corpus` and must not be published as reproducible,
    because nobody outside this machine can fetch what it was scored against.

nothing
    `NotAvailableYet`, naming the package, the call and the document that tracks
    it. Never `SubmissionInvalid`: it is not the submitter's fault.

What is *not* here is step 2.9 — resolving a benchmark to a download route by its
redistribution tier, and verifying `split_hash` after a third-party fetch. It
lands on one of the ten launch benchmarks, `nucleotide_benchmarks:splice_sites_donors`:
the other non-`permitted` one was `mRNABench:translation-efficiency-mouse`, whose
licence was looked up on 2026-09-03 and turned out to permit redistribution. This
module checks the ID set of whatever it loads, and refuses to score on a mismatch
rather than warning, which is the same discipline at a narrower scope.
"""

from __future__ import annotations

import csv
import gzip
import os
from dataclasses import dataclass
from pathlib import Path

from . import benchmarks
from .errors import NotAvailableYet

LOCAL_CORPUS_ENV = "GB_LEADERBOARD_LOCAL_CORPUS"

# What `dataset_path` in the freeze fixture looks like: `./BEACON/CRISPROnTarget_test.csv.gz`.
_LOCAL_LAYOUT = "{collection}/{dataset_name}_{split}.csv.gz"

# The column the freeze materialises the sequence ID into. `curation/utils.py`
# names it, the released split files carry it, and `id_in_file` is true for all
# 234 splits today. The `row_index` column beside it is deliberately not named
# here: the join is on the ID and never on row position, so a constant for the
# position column would be a constant for something nothing is allowed to use.
ID_COLUMN = "id"


@dataclass
class Truth:
    """One scoring split's labels or targets, keyed by sequence ID."""

    benchmark_id: str
    split: str
    values: dict[str, float]
    source: str
    label_col: str

    def aligned(self, ids_in_order: list[str]) -> list[float]:
        """The truth for these IDs, in this order.

        The join is on the ID and never on row position. `row_index` is equivalent
        today and will stay equivalent for as long as nothing is re-sorted, which
        is exactly the assumption that should fail loudly rather than quietly
        score shuffled rows.
        """
        missing = [identifier for identifier in ids_in_order if identifier not in self.values]
        if missing:
            raise NotAvailableYet(
                f"{self.benchmark_id} [{self.split}]: {len(missing)} id(s) have no "
                f"truth value, first {missing[0]!r}. The loaded split does not "
                f"cover the scoring split's ID set, so nothing here can be scored."
            )
        return [self.values[identifier] for identifier in ids_in_order]


def package_available() -> bool:
    """Whether `genomic_benchmarks_data` both imports and can answer a call.

    Import alone is not the test. The package imports fine today and raises on
    every call, which is a worse failure than an ImportError because it surfaces
    three frames deep in something that looks like scoring.
    """
    try:
        import genomic_benchmarks_data as gbd
    except ImportError:
        return False
    try:
        gbd.list_collections()
    except Exception:
        return False
    return True


def package_version() -> str:
    """The installed `genomic-benchmarks-data` version, for the result row.

    Recorded in every published row beside the dataset version, because the pair is
    what answers `why do these two results differ` (CONTRACT.md section 4).
    """
    from importlib.metadata import PackageNotFoundError, version

    for name in ("genomic-benchmarks-data", "genomic_benchmarks_data"):
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    raise NotAvailableYet(
        "genomic-benchmarks-data is not installed, so its version cannot be "
        "recorded. It is not on PyPI yet; install it from a checkout of "
        "genomic-benchmarks-data/genomic-benchmarks-data/."
    )


def core_set() -> tuple[tuple[str, str], ...]:
    """`gbd.list_core_set()` — the ten, in the package's own selection rank order.

    What `data/core_set.csv` is a pin of. Returned as `(collection, dataset_name)`
    pairs because that is what the package returns; `benchmarks.core_set_drift()`
    is what turns them into benchmark IDs and compares.

    The `hasattr` check is not defensive habit. The package is not on PyPI and its
    version has not moved since `list_core_set()` was added, so no dependency
    floor can express "a build that has it" — this is what says so instead, rather
    than an `AttributeError` from inside a test.
    """
    if not package_available():
        raise NotAvailableYet(
            "gbd.list_core_set() cannot be called: genomic-benchmarks-data is not "
            "installed, or is installed and cannot answer. Install it from a "
            "checkout of genomic-benchmarks-data/genomic-benchmarks-data/."
        )
    import genomic_benchmarks_data as gbd

    if not hasattr(gbd, "list_core_set"):
        raise NotAvailableYet(
            f"genomic-benchmarks-data {package_version()} is installed and has no "
            f"list_core_set(), so the Core Set pin in data/core_set.csv cannot be "
            f"checked against anything. It is exported from that package's "
            f"shared/core/core_set.py; upgrade to a build that carries it."
        )
    return tuple((collection, dataset) for collection, dataset in gbd.list_core_set())


def frozen_splits() -> tuple[dict[str, str], ...]:
    """Every split the package knows, in the columns `data/frozen_splits.csv` pins.

    What `benchmarks.frozen_splits_drift()` compares the pin against and what
    `scripts/regenerate_frozen_splits.py` writes. Sorted by collection, dataset
    and split, which is the order the pin is already in, so a regeneration is a
    diff of the values rather than a reshuffle.

    **The digests come from the package, deliberately.** `ids_sha256` and
    `id_prefix` could be computed here — `gb_leaderboard.ids` implements the same
    positional scheme and is asserted byte-identical to the freeze's. Computing
    them locally would make `Split.verify_ids()` check the pin against the
    function that wrote it, which is a tautology wearing a test's clothes. Taken
    from `gbd.sequence_ids()` and `gbd.ids_digest()` instead, the pin is the
    package's answer and `verify_ids()` stays what it is for: two independent
    implementations of `CONTRACT.md` section 3 agreeing on 234 digests.

    `redistribution` is per split here because that is how the pin records it,
    even though the package resolves it from the dataset's licence — the tier
    decides how a consumer gets a split's bytes, and the split is what gets
    fetched. `gbd.get_split_info()` does that derivation, so the leaderboard does
    not hold a second copy of the licence tiers that could disagree with it.
    """
    if not package_available():
        raise NotAvailableYet(
            "the frozen splits cannot be read: genomic-benchmarks-data is not "
            "installed, or is installed and cannot answer. Install it from a "
            "checkout of genomic-benchmarks-data/genomic-benchmarks-data/."
        )
    import genomic_benchmarks_data as gbd

    missing = [
        name
        for name in ("get_split_info", "id_prefix", "sequence_ids", "ids_digest")
        if not hasattr(gbd, name)
    ]
    if missing:
        raise NotAvailableYet(
            f"genomic-benchmarks-data {package_version()} is installed and has no "
            f"{', '.join(missing)}, so data/frozen_splits.csv cannot be checked "
            f"against anything. The pin's identity columns come from those calls; "
            f"upgrade to a build that carries them."
        )

    rows = []
    for collection in sorted(gbd.list_collections()):
        datasets = gbd.list_datasets(collection).get(collection, {})
        for dataset_name in sorted(datasets):
            info = gbd.get_dataset_info(collection, dataset_name)
            major_version = info["major_version"]
            for split in sorted(info["splits"]):
                split_info = gbd.get_split_info(collection, dataset_name, split)
                n_rows = int(split_info["dataset_size"])
                identifiers = gbd.sequence_ids(
                    collection, dataset_name, split, n_rows, major_version
                )
                rows.append(
                    {
                        "collection": collection,
                        "dataset_name": dataset_name,
                        "split": split,
                        "major_version": major_version,
                        "n_rows": str(n_rows),
                        "id_prefix": gbd.id_prefix(
                            collection, dataset_name, split, major_version
                        ),
                        "ids_sha256": gbd.ids_digest(identifiers),
                        "split_hash": split_info["split_hash"],
                        "redistribution": split_info["redistribution"],
                        "id_in_file": str(
                            ID_COLUMN in split_info["all_columns"]
                        ).lower(),
                    }
                )
    return tuple(rows)


def metadata_schema_version() -> str:
    """`gbd.schema_version()`, which is what step 2.6 pins against."""
    if not package_available():
        raise NotAvailableYet(
            "gbd.schema_version() cannot be called: genomic-benchmarks-data is "
            "not installed, or is installed and cannot answer. Install it from a "
            "checkout of genomic-benchmarks-data/genomic-benchmarks-data/."
        )
    import genomic_benchmarks_data as gbd

    return gbd.schema_version()


def dataset_info(collection: str, dataset_name: str) -> tuple[dict, str]:
    """`gbd.get_dataset_info()`, or the pinned stand-in, and which it was.

    The stand-in is `data/dataset_info_snapshot.csv` and it is temporary; see
    `data/README.md` for what deletes it. The contract test (2.6) is where the two
    get compared field by field, so a value that moved is a test failure naming the
    field rather than a silently different published number.
    """
    if package_available():
        import genomic_benchmarks_data as gbd

        return gbd.get_dataset_info(collection, dataset_name), "package"

    benchmark = benchmarks.get(f"{collection}:{dataset_name}")
    if benchmark.task_type_raw is None:
        raise NotAvailableYet(
            f"{collection}:{dataset_name}: no dataset info. The package cannot "
            f"answer and the pinned snapshot has no row for it."
        )
    return (
        {
            "dataset_name": benchmark.dataset_name,
            "task_type": benchmark.task_type_raw,
            "task_category": benchmark.task_category,
            "molecular_level": benchmark.molecular_level,
            "species": benchmark.species,
            "seq_col": list(benchmark.seq_col),
            "label_col": benchmark.label_col,
            "label_categories": benchmark.label_categories,
        },
        "snapshot",
    )


def load(benchmark: benchmarks.Benchmark, split: benchmarks.Split) -> Truth:
    """One scoring split's truth, by whichever route is available.

    Refuses rather than warns on any disagreement about identity: the loaded row
    count must equal the frozen `n_rows`, and the loaded IDs must be exactly the
    split's ID set. A scorer that quietly proceeds through either of those is a
    scorer that can publish a number for the wrong rows.
    """
    if package_available():
        return _from_package(benchmark, split)

    root = os.environ.get(LOCAL_CORPUS_ENV)
    if root:
        return _from_local_corpus(benchmark, split, Path(root))

    raise NotAvailableYet(
        f"cannot load truth for {benchmark.benchmark_id} [{split.split}].\n"
        f"  genomic-benchmarks-data is not installed, or is installed and cannot "
        f"answer a call. It is optional here because it is not on PyPI: install "
        f"it from a checkout of genomic-benchmarks-data/genomic-benchmarks-data/, "
        f"which is the route that produces a publishable row.\n"
        f"  Failing that, set {LOCAL_CORPUS_ENV} to a checkout of the frozen "
        f"corpus — the datasets/ tree in GenBench2_paper — to score locally. A row "
        f"scored that way is marked truth_source: local_corpus and is not "
        f"reproducible by anyone else, which is why the plan puts scoring code "
        f"first and published numbers after the corpus is uploaded."
    )


def _package_source() -> str:
    """`package`, or `package+local_mirror` when the package is serving a checkout.

    `genomic-benchmarks-data` grew a local-mirror mode for the same reason this
    module has `local_corpus`: the corpus is frozen but not uploaded, so a fetch
    can be pointed at a `GenBench2_paper` checkout instead of at Hugging Face.
    Every check the package makes still runs — the split is verified against
    `split_hash`, the row count and the frozen IDs exactly as a downloaded one
    is — so this route is the real one and the rows are the right rows.

    What it is not is reproducible off that machine, which is the only thing
    `truth_source` is in the row to answer. A mirrored row is `package` for the
    code path and `local_corpus` for the publishability, and recording it as
    plain `package` would put it in `results.json` looking fetched. So it is
    recorded as both, and `results/README.md` reads anything carrying
    `local_mirror` the way it reads `local_corpus`.
    """
    import genomic_benchmarks_data as gbd

    # Absent on a build older than the mirror; the package still answers, and a
    # build with no mirror mode cannot be serving one.
    root = getattr(gbd, "local_mirror_root", lambda: None)()

    return "package" if root is None else "package+local_mirror"


def _from_package(benchmark: benchmarks.Benchmark, split: benchmarks.Split) -> Truth:
    import genomic_benchmarks_data as gbd

    info, _ = dataset_info(benchmark.collection, benchmark.dataset_name)
    label_col = info.get("label_col")
    if not label_col:
        raise NotAvailableYet(
            f"{benchmark.benchmark_id}: the package reports no label_col, so there "
            f"is no column to score against."
        )
    frame = gbd.load_dataset(benchmark.collection, benchmark.dataset_name, split.split)
    return _from_rows(
        benchmark,
        split,
        rows=frame.to_dict("records"),
        label_col=label_col,
        source=_package_source(),
        columns=list(frame.columns),
    )


def _from_local_corpus(
    benchmark: benchmarks.Benchmark, split: benchmarks.Split, root: Path
) -> Truth:
    info, _ = dataset_info(benchmark.collection, benchmark.dataset_name)
    label_col = info.get("label_col")
    if not label_col:
        raise NotAvailableYet(
            f"{benchmark.benchmark_id}: no label_col is recorded, so there is no "
            f"column to score against."
        )
    path = root / _LOCAL_LAYOUT.format(
        collection=benchmark.collection,
        dataset_name=benchmark.dataset_name,
        split=split.split,
    )
    if not path.is_file():
        raise NotAvailableYet(
            f"{benchmark.benchmark_id} [{split.split}]: {LOCAL_CORPUS_ENV} is set "
            f"to {root}, and {path} is not there. The layout is the dataset_path "
            f"column of the freeze fixture: <collection>/<dataset>_<split>.csv.gz."
        )
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or ())
        rows = list(reader)
    return _from_rows(
        benchmark,
        split,
        rows=rows,
        label_col=label_col,
        source="local_corpus",
        columns=columns,
    )


def _from_rows(
    benchmark: benchmarks.Benchmark,
    split: benchmarks.Split,
    *,
    rows: list[dict],
    label_col: str,
    source: str,
    columns: list[str],
) -> Truth:
    where = f"{benchmark.benchmark_id} [{split.split}]"
    if len(rows) != split.n_rows:
        raise NotAvailableYet(
            f"{where}: the loaded split has {len(rows)} rows and the corpus froze "
            f"{split.n_rows}. Refusing to score: a row count that has moved means "
            f"the ids have moved with it, and this is what a major version bump is "
            f"for."
        )
    if label_col not in columns:
        raise NotAvailableYet(
            f"{where}: no {label_col!r} column in the loaded split. Columns are "
            f"{columns}."
        )

    if ID_COLUMN in columns:
        values = {
            str(row[ID_COLUMN]): _as_float(row[label_col], where, row[ID_COLUMN])
            for row in rows
        }
    else:
        # `id_in_file` is false for this split, which means its file is not ours to
        # republish and the ID has to be composed from row order. That is the point
        # at which `split_hash` has to be verified before any ID is handed out —
        # step 2.9. Composing without that check is deriving an ID, which is the one
        # thing freezing exists to stop, so it is refused here rather than done.
        raise NotAvailableYet(
            f"{where}: the loaded split has no {ID_COLUMN!r} column, so ids would "
            f"have to be composed from row order. That is only safe behind a "
            f"split_hash check against {split.split_hash[:12]}..., which is step "
            f"2.9 and is not written yet. Refusing rather than deriving: a "
            f"composed id that is not hash-checked is exactly the silent failure "
            f"freezing the corpus was for."
        )

    expected = split.id_set()
    if set(values) != expected:
        unexpected = sorted(set(values) - expected)[:3]
        absent = sorted(expected - set(values))[:3]
        raise NotAvailableYet(
            f"{where}: the loaded split's ids are not the frozen ids. "
            f"{len(unexpected)} unexpected (e.g. {unexpected}), "
            f"{len(absent)} missing (e.g. {absent}). Refusing to score."
        )

    return Truth(
        benchmark_id=benchmark.benchmark_id,
        split=split.split,
        values=values,
        source=source,
        label_col=label_col,
    )


def _as_float(value, where: str, identifier) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise NotAvailableYet(
            f"{where}: the truth value for {identifier!r} is {value!r}, which is "
            f"not a number. v1 is binary classification and regression only "
            f"(CONTRACT.md section 1)."
        ) from None
