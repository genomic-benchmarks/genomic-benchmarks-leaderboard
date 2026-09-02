"""The one module that touches `genomic-benchmarks-data` — step 2.5.

The package cannot answer a call today, so what is tested here is the whole of the
`local_corpus` route and every refusal. The refusals are the point: a scorer that
proceeds through a disagreement about identity is a scorer that can publish a
number for the wrong rows.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, truth
from gb_leaderboard.errors import NotAvailableYet
from tests.conftest import CLASSIFICATION

BENCHMARK = benchmarks.get(CLASSIFICATION)
SPLIT = BENCHMARK.scoring_split()


def write_corpus(
    root: Path,
    *,
    n_rows: int | None = None,
    id_column: bool = True,
    label_col: str = "label",
    ids=None,
    values=None,
) -> Path:
    """A frozen split file in the layout the freeze fixture's `dataset_path` names."""
    n_rows = SPLIT.n_rows if n_rows is None else n_rows
    directory = root / BENCHMARK.collection
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{BENCHMARK.dataset_name}_{SPLIT.split}.csv.gz"
    identifiers = list(SPLIT.iter_ids())[:n_rows] if ids is None else list(ids)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        columns = (["id"] if id_column else []) + ["row_index", "sequence", label_col]
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for index in range(n_rows):
            label = index % 2 if values is None else values[index]
            row = ([identifiers[index]] if id_column else []) + [index, "ACGT", label]
            writer.writerow(row)
    return path


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "datasets"
    write_corpus(root)
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    return root


def test_the_local_corpus_route_loads_and_says_where_it_came_from(corpus: Path):
    loaded = truth.load(BENCHMARK, SPLIT)
    assert loaded.source == "local_corpus"
    assert loaded.label_col == "label"
    assert len(loaded.values) == SPLIT.n_rows
    assert loaded.values[f"{SPLIT.id_prefix}0000000"] == 0.0


def test_the_join_is_on_the_id_and_in_the_order_asked_for(corpus: Path):
    loaded = truth.load(BENCHMARK, SPLIT)
    order = list(SPLIT.iter_ids())
    forwards = loaded.aligned(order)
    backwards = loaded.aligned(order[::-1])
    assert forwards == backwards[::-1]
    assert len(forwards) == SPLIT.n_rows


def test_aligning_an_id_with_no_truth_refuses(corpus: Path):
    loaded = truth.load(BENCHMARK, SPLIT)
    with pytest.raises(NotAvailableYet, match="have no truth value"):
        loaded.aligned([f"{SPLIT.id_prefix}9999999"])


def test_with_no_package_and_no_local_corpus_it_names_the_gap(monkeypatch):
    monkeypatch.delenv(truth.LOCAL_CORPUS_ENV, raising=False)
    with pytest.raises(NotAvailableYet) as raised:
        truth.load(BENCHMARK, SPLIT)
    message = str(raised.value)
    assert "genomic-benchmarks-data" in message
    assert "DATA_PACKAGE.md section 2.1" in message
    assert truth.LOCAL_CORPUS_ENV in message


def test_a_row_count_that_moved_is_refused_not_scored(tmp_path: Path, monkeypatch):
    """A row count that moved means the ids moved with it."""
    root = tmp_path / "datasets"
    write_corpus(root, n_rows=SPLIT.n_rows - 1)
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    with pytest.raises(NotAvailableYet, match="Refusing to score"):
        truth.load(BENCHMARK, SPLIT)


def test_an_id_that_is_not_the_frozen_id_is_refused(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    shifted = [
        identifier.replace(":test:", ":train:") for identifier in SPLIT.iter_ids()
    ]
    write_corpus(root, ids=shifted)
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    with pytest.raises(NotAvailableYet, match="not the frozen ids"):
        truth.load(BENCHMARK, SPLIT)


def test_a_split_with_no_id_column_is_refused_rather_than_derived(tmp_path: Path, monkeypatch):
    """Composing an ID from row order without a `split_hash` check is step 2.9.

    Doing it here would be deriving an ID, which is the one thing freezing the
    corpus exists to stop, so it refuses and names the step.
    """
    root = tmp_path / "datasets"
    write_corpus(root, id_column=False)
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    with pytest.raises(NotAvailableYet) as raised:
        truth.load(BENCHMARK, SPLIT)
    assert "step 2.9" in str(raised.value)
    assert SPLIT.split_hash[:12] in str(raised.value)


def test_a_missing_file_names_the_layout(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(tmp_path / "empty"))
    with pytest.raises(NotAvailableYet, match="dataset_path"):
        truth.load(BENCHMARK, SPLIT)


def test_a_non_numeric_truth_value_is_refused(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    write_corpus(root, values=["promoter"] * SPLIT.n_rows)
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    with pytest.raises(NotAvailableYet, match="not a number"):
        truth.load(BENCHMARK, SPLIT)


def test_a_missing_label_column_names_the_columns(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    write_corpus(root, label_col="target")
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    with pytest.raises(NotAvailableYet, match="no 'label' column"):
        truth.load(BENCHMARK, SPLIT)


def test_dataset_info_falls_back_to_the_snapshot_and_says_so():
    info, source = truth.dataset_info(BENCHMARK.collection, BENCHMARK.dataset_name)
    assert source == "snapshot"
    assert info["task_type"] == "Binary classification"
    assert info["label_col"] == "label"


def test_the_package_is_not_pretended_to_be_available():
    """`import` succeeding is not the test; answering a call is."""
    assert truth.package_available() is False
    with pytest.raises(NotAvailableYet, match="section 2.1"):
        truth.metadata_schema_version()
    with pytest.raises(NotAvailableYet, match="not on PyPI"):
        truth.package_version()
