"""Where ground truth comes from. The only module that imports `genomic_benchmarks_data`.

The leaderboard holds no benchmark data and no QC results. Everything it learns
about the corpus comes through the package's public API, and these are the calls it
makes:

    gbd.list_collections()                               the availability probe
    gbd.load_metadata()                                  schema version, licences
    gbd.list_datasets(core_set=True)                     Core Set membership
    gbd.list_datasets(collection)                        the datasets in a collection
    gbd.get_dataset_info(collection, dataset_name)       task type, label column, classes
    gbd.get_split_info(collection, dataset_name, split)  row count, columns
    gbd.load_dataset(collection, dataset_name, split)    the rows, with their `id` column
    gbd.download_qc_csv("class" | "split")               the QC results, from Zenodo

Every call takes `(collection, dataset_name)`; a benchmark ID is split on its first
colon, which is unambiguous because no name in the corpus contains one.

Two routes to a split's rows, tried in order, and every scored row records which
one it took as `truth_source`:

`package`
    `gbd.load_dataset()`. Publishable: anyone can install the same package and
    fetch the same rows.

`local_corpus`
    `GB_LEADERBOARD_LOCAL_CORPUS` pointing at a local copy of the corpus, laid out
    `<collection>/<dataset>_<split>.csv.gz`. For tests and offline checks;
    `build` refuses to publish a row scored this way.

Whichever route, a split is scored only when its row count, its `split_hash` and
its ID set all match `data/frozen_splits.csv`. The ID check alone is not enough:
IDs are positional, so a re-split that keeps the row count keeps every ID, and
only the hash over the sequences notices.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import benchmarks, ids
from .errors import NotAvailableYet

DISTRIBUTION = "genomic-benchmarks-data"

LOCAL_CORPUS_ENV = "GB_LEADERBOARD_LOCAL_CORPUS"

_LOCAL_LAYOUT = "{collection}/{dataset_name}_{split}.csv.gz"

# The column every served split carries its sequence ID in. The join is on this
# column and never on row position.
ID_COLUMN = "id"

_INSTALL_HINT = (
    "Install it with `pip install -e .[data]`, which pins the commit of "
    "github.com/genomic-benchmarks/genomic-benchmarks-data this repository was "
    "built against."
)


@dataclass
class Truth:
    """One scoring split's labels or targets, keyed by sequence ID."""

    benchmark_id: str
    split: str
    values: dict[str, float]
    source: str
    label_col: str

    def aligned(self, ids_in_order: list[str]) -> list[float]:
        """The truth for these IDs, in this order. Refuses an ID it does not hold."""
        missing = [identifier for identifier in ids_in_order if identifier not in self.values]
        if missing:
            raise NotAvailableYet(
                f"{self.benchmark_id} [{self.split}]: {len(missing)} id(s) have no "
                f"truth value, first {missing[0]!r}. The loaded split does not "
                f"cover the scoring split's ID set, so nothing here can be scored."
            )
        return [self.values[identifier] for identifier in ids_in_order]


def package_available() -> bool:
    """Whether `genomic_benchmarks_data` both imports and answers a call."""
    try:
        import genomic_benchmarks_data as gbd
    except ImportError:
        return False
    try:
        gbd.list_collections()
    except Exception:
        return False
    return True


def _require_package(call: str):
    if not package_available():
        raise NotAvailableYet(
            f"{call} cannot be called: {DISTRIBUTION} is not installed, or is "
            f"installed and cannot answer. {_INSTALL_HINT}"
        )
    import genomic_benchmarks_data as gbd

    return gbd


def package_version() -> str:
    """The installed `genomic-benchmarks-data` version."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(DISTRIBUTION)
    except PackageNotFoundError:
        raise NotAvailableYet(
            f"{DISTRIBUTION} is not installed, so its version cannot be recorded. "
            f"{_INSTALL_HINT}"
        ) from None


def package_provenance() -> dict[str, str | None] | None:
    """Which build of the package served the truth: version and, if any, git commit.

    The version alone does not identify a build while the package is installed
    from GitHub, so the commit pip recorded in `direct_url.json` goes beside it.
    `None` when the package is not installed.
    """
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution(DISTRIBUTION)
    except PackageNotFoundError:
        return None
    commit = None
    raw = dist.read_text("direct_url.json")
    if raw:
        commit = json.loads(raw).get("vcs_info", {}).get("commit_id")
    return {"version": dist.version, "commit": commit}


def core_set() -> frozenset[tuple[str, str]]:
    """The datasets the package flags `core_set`, as `(collection, dataset_name)`."""
    gbd = _require_package("gbd.list_datasets(core_set=True)")
    return frozenset(
        (collection, dataset_name)
        for collection, datasets in gbd.list_datasets(core_set=True).items()
        for dataset_name in datasets
    )


def qc_tables() -> tuple[Path, Path, str]:
    """The combined class-QC and split-QC tables, and the Zenodo record they are from.

    Downloaded through the package, which names the record and caches the files.
    A published Zenodo record's files do not change, so the pinned package commit
    pins the QC results too.
    """
    gbd = _require_package("gbd.download_qc_csv()")
    try:
        classes = Path(gbd.download_qc_csv("class"))
        splits = Path(gbd.download_qc_csv("split"))
    except Exception as exc:
        raise NotAvailableYet(
            f"the QC results could not be fetched through {DISTRIBUTION}: {exc}"
        ) from exc
    return classes, splits, str(gbd.qc.QC_ZENODO_RECORD_ID)


def metadata_schema_versions() -> frozenset[str]:
    """The metadata schema version each collection file declares, deduplicated."""
    gbd = _require_package("gbd.load_metadata()")
    return frozenset(
        str(collection["schema_version"]) for collection in gbd.load_metadata().values()
    )


def frozen_splits() -> tuple[dict[str, str], ...]:
    """Every split the package knows, in the columns it states for the pin.

    `benchmarks.STATED_SPLIT_COLUMNS`: `major_version`, `n_rows`,
    `redistribution` and `id_in_file`. The pin's other columns are not stated by
    the package's metadata: `id_prefix` and `ids_sha256` derive from these, and
    `split_hash` is verified against the served rows by `load()`.

    `redistribution` is the dataset's licence tier where the dataset declares a
    licence, and the collection's otherwise.
    """
    gbd = _require_package("gbd.get_split_info()")
    metadata = gbd.load_metadata()

    rows = []
    for collection in sorted(gbd.list_collections()):
        collection_licence = metadata[collection].get("licence") or {}
        datasets = gbd.list_datasets(collection).get(collection, {})
        for dataset_name in sorted(datasets):
            info = gbd.get_dataset_info(collection, dataset_name)
            licence = info.get("licence") or collection_licence
            for split in sorted(info["splits"]):
                split_info = gbd.get_split_info(collection, dataset_name, split)
                rows.append(
                    {
                        "collection": collection,
                        "dataset_name": dataset_name,
                        "split": split,
                        "major_version": info["major_version"],
                        "n_rows": str(int(split_info["dataset_size"])),
                        "redistribution": str(licence.get("redistribution")),
                        "id_in_file": str(
                            ID_COLUMN in split_info.get("all_columns", [])
                        ).lower(),
                    }
                )
    return tuple(rows)


def served_split_hash(benchmark: benchmarks.Benchmark, split: benchmarks.Split) -> str:
    """`split_hash` over the rows the package serves for this split."""
    gbd = _require_package("gbd.load_dataset()")
    frame = _load_from_package(gbd, benchmark, split)
    return ids.split_hash(frame[list(benchmark.seq_col)].itertuples(index=False, name=None))


def dataset_info(collection: str, dataset_name: str) -> tuple[dict, str]:
    """`gbd.get_dataset_info()`, or the pinned snapshot, and which it was."""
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
            "positive_label": benchmark.stated_positive_label,
            "scoring_splits": list(benchmark.scoring_splits),
            "scoring_metric": benchmark.stated_scoring_metric,
        },
        "snapshot",
    )


def load(benchmark: benchmarks.Benchmark, split: benchmarks.Split) -> Truth:
    """One scoring split's truth, by whichever route is available.

    Refuses rather than warns when the row count, the `split_hash` or the ID set
    disagrees with the pin: a scorer that proceeds through any of those publishes
    a number for the wrong rows.
    """
    if package_available():
        import genomic_benchmarks_data as gbd

        frame = _load_from_package(gbd, benchmark, split)
        return _from_rows(
            benchmark,
            split,
            rows=frame.to_dict("records"),
            source="package",
            columns=list(frame.columns),
        )

    root = os.environ.get(LOCAL_CORPUS_ENV)
    if root:
        return _from_local_corpus(benchmark, split, Path(root))

    raise NotAvailableYet(
        f"cannot load truth for {benchmark.benchmark_id} [{split.split}]. "
        f"{DISTRIBUTION} is not installed, or is installed and cannot answer a "
        f"call. {_INSTALL_HINT} A maintainer can instead set {LOCAL_CORPUS_ENV} to "
        f"the frozen corpus to score locally; such rows are marked "
        f"truth_source: local_corpus and are never published."
    )


def _load_from_package(gbd, benchmark: benchmarks.Benchmark, split: benchmarks.Split):
    """`gbd.load_dataset()`, with any failure to serve reported as not available.

    A checksum mismatch, a network error or a missing file is never the
    submitter's fault, so it surfaces as `NotAvailableYet` (exit 3) rather than as
    a traceback that reads like a bad submission.
    """
    try:
        return gbd.load_dataset(benchmark.collection, benchmark.dataset_name, split.split)
    except Exception as error:
        raise NotAvailableYet(
            f"{benchmark.benchmark_id} [{split.split}]: {DISTRIBUTION} could not "
            f"serve this split: {type(error).__name__}: {error}"
        ) from error


def _from_local_corpus(
    benchmark: benchmarks.Benchmark, split: benchmarks.Split, root: Path
) -> Truth:
    path = root / _LOCAL_LAYOUT.format(
        collection=benchmark.collection,
        dataset_name=benchmark.dataset_name,
        split=split.split,
    )
    if not path.is_file():
        raise NotAvailableYet(
            f"{benchmark.benchmark_id} [{split.split}]: {LOCAL_CORPUS_ENV} is set "
            f"to {root}, and {path} is not there. The layout is "
            f"<collection>/<dataset>_<split>.csv.gz."
        )
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or ())
        rows = list(reader)
    return _from_rows(benchmark, split, rows=rows, source="local_corpus", columns=columns)


def _from_rows(
    benchmark: benchmarks.Benchmark,
    split: benchmarks.Split,
    *,
    rows: list[dict],
    source: str,
    columns: list[str],
) -> Truth:
    where = f"{benchmark.benchmark_id} [{split.split}]"
    label_col = benchmark.label_col
    if not label_col:
        raise NotAvailableYet(f"{where}: no label_col is recorded, so there is nothing to score against.")

    if len(rows) != split.n_rows:
        raise NotAvailableYet(
            f"{where}: the loaded split has {len(rows)} rows and the pin has "
            f"{split.n_rows}. A row count that moved means the ids moved with it, "
            f"which is a major version bump, not something to score through."
        )
    for column in (ID_COLUMN, label_col, *benchmark.seq_col):
        if column not in columns:
            raise NotAvailableYet(
                f"{where}: no {column!r} column in the loaded split. Columns are "
                f"{columns}."
            )

    found_hash = ids.split_hash(
        tuple(row[column] for column in benchmark.seq_col) for row in rows
    )
    if found_hash != split.split_hash:
        raise NotAvailableYet(
            f"{where}: the loaded rows hash to split_hash {found_hash[:12]}... and "
            f"the pin has {split.split_hash[:12]}.... The sequences are not the "
            f"frozen ones, or not in the frozen order, even where the ids agree. "
            f"Refusing to score."
        )

    values = {
        str(row[ID_COLUMN]): _as_float(row[label_col], where, row[ID_COLUMN])
        for row in rows
    }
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
            f"not a number. The leaderboard scores binary classification and "
            f"regression only."
        ) from None
