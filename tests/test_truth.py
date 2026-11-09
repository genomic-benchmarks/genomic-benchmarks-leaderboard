"""`gb_leaderboard.truth`: the `local_corpus` route and every refusal.

The refusals are the point. A scorer that proceeds through a disagreement about
identity -- row count, `split_hash`, ID set -- can publish a number for the wrong
rows, and each refusal is a property of the rows rather than of the route they
came by.

The route is pinned rather than observed: `truth.load()` prefers the package when
it can answer, and a route test that took a different route depending on what was
installed would be two tests wearing one name. Whether the package still agrees
with the pins is `test_contract.py`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, truth
from gb_leaderboard.errors import NotAvailableYet
from tests.conftest import CLASSIFICATION, adopt_split_hash, write_frozen_split

BENCHMARK = benchmarks.get(CLASSIFICATION)

# Captured before anything patches it, so the one test that is *about*
# `package_available` can put the real function back.
_package_available = truth.package_available


def split():
    """The scoring split as the registry holds it now, after any adopted hash."""
    return benchmarks.get(CLASSIFICATION).scoring_split()


@pytest.fixture(autouse=True)
def local_route_only(monkeypatch):
    monkeypatch.setattr(truth, "package_available", lambda: False)


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "datasets"
    adopt_split_hash(monkeypatch, CLASSIFICATION, write_frozen_split(root, CLASSIFICATION))
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    return root


def use(root: Path, monkeypatch) -> None:
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))


def test_the_local_corpus_route_loads_and_says_where_it_came_from(corpus: Path):
    loaded = truth.load(BENCHMARK, split())
    assert loaded.source == "local_corpus"
    assert loaded.label_col == "label"
    assert len(loaded.values) == split().n_rows


def test_the_join_is_on_the_id_and_in_the_order_asked_for(corpus: Path):
    loaded = truth.load(BENCHMARK, split())
    order = list(split().iter_ids())
    assert loaded.aligned(order[:4]) == [0.0, 1.0, 0.0, 1.0]
    assert loaded.aligned(list(reversed(order[:4]))) == [1.0, 0.0, 1.0, 0.0]


def test_aligning_an_id_with_no_truth_refuses(corpus: Path):
    loaded = truth.load(BENCHMARK, split())
    with pytest.raises(NotAvailableYet, match="no truth value"):
        loaded.aligned([f"{CLASSIFICATION}:v1:test:9999999"])


def test_with_no_package_and_no_local_corpus_it_names_both_routes(monkeypatch):
    monkeypatch.delenv(truth.LOCAL_CORPUS_ENV, raising=False)
    with pytest.raises(NotAvailableYet) as raised:
        truth.load(BENCHMARK, split())
    message = str(raised.value)
    assert "genomic-benchmarks-data" in message
    assert "pip install -e .[data]" in message
    assert truth.LOCAL_CORPUS_ENV in message
    assert "never published" in message


def test_a_row_count_that_moved_is_refused_not_scored(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    write_frozen_split(root, CLASSIFICATION, n_rows=split().n_rows - 1)
    use(root, monkeypatch)
    with pytest.raises(NotAvailableYet, match="major version bump"):
        truth.load(BENCHMARK, split())


def test_the_same_ids_over_different_sequences_are_refused(tmp_path: Path, monkeypatch):
    """A re-split that keeps the row count keeps every ID; only the hash notices."""
    root = tmp_path / "datasets"
    adopt_split_hash(monkeypatch, CLASSIFICATION, write_frozen_split(root, CLASSIFICATION))
    write_frozen_split(root, CLASSIFICATION, sequence=lambda index: f"TTTT{index}")
    use(root, monkeypatch)
    with pytest.raises(NotAvailableYet, match="not the frozen ones"):
        truth.load(BENCHMARK, split())


def test_the_same_sequences_in_another_order_are_refused(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    adopt_split_hash(monkeypatch, CLASSIFICATION, write_frozen_split(root, CLASSIFICATION))
    n_rows = split().n_rows
    write_frozen_split(root, CLASSIFICATION, sequence=lambda index: f"ACGT{n_rows - 1 - index}")
    use(root, monkeypatch)
    with pytest.raises(NotAvailableYet, match="split_hash"):
        truth.load(BENCHMARK, split())


def test_an_id_that_is_not_the_frozen_id_is_refused(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    shifted = [identifier.replace(":test:", ":train:") for identifier in split().iter_ids()]
    adopt_split_hash(monkeypatch, CLASSIFICATION, write_frozen_split(root, CLASSIFICATION, identifiers=shifted))
    use(root, monkeypatch)
    with pytest.raises(NotAvailableYet, match="not the frozen ids"):
        truth.load(BENCHMARK, split())


def test_a_split_with_no_id_column_is_refused(tmp_path: Path, monkeypatch):
    """The join is on the ID, so a split without one has nothing to join on."""
    root = tmp_path / "datasets"
    adopt_split_hash(monkeypatch, CLASSIFICATION, write_frozen_split(root, CLASSIFICATION, id_column=False))
    use(root, monkeypatch)
    with pytest.raises(NotAvailableYet, match="no 'id' column"):
        truth.load(BENCHMARK, split())


def test_a_missing_file_names_the_layout(tmp_path: Path, monkeypatch):
    use(tmp_path / "empty", monkeypatch)
    with pytest.raises(NotAvailableYet, match="<collection>/<dataset>_<split>.csv.gz"):
        truth.load(BENCHMARK, split())


def test_a_non_numeric_truth_value_is_refused(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    labels = ["promoter"] * split().n_rows
    adopt_split_hash(monkeypatch, CLASSIFICATION, write_frozen_split(root, CLASSIFICATION, labels))
    use(root, monkeypatch)
    with pytest.raises(NotAvailableYet, match="not a number"):
        truth.load(BENCHMARK, split())


def test_a_missing_label_column_names_the_columns(tmp_path: Path, monkeypatch):
    root = tmp_path / "datasets"
    adopt_split_hash(monkeypatch, CLASSIFICATION, write_frozen_split(root, CLASSIFICATION, label_col="target"))
    use(root, monkeypatch)
    with pytest.raises(NotAvailableYet, match="no 'label' column"):
        truth.load(BENCHMARK, split())


def test_a_package_that_cannot_serve_a_split_is_not_available_rather_than_a_traceback(monkeypatch):
    """A checksum mismatch is never the submitter's fault."""
    monkeypatch.setattr(truth, "package_available", lambda: True)

    def load_dataset(*args, **kwargs):
        raise ValueError("Checksum mismatch for 'x' split 'test'.")

    stub = types.ModuleType("genomic_benchmarks_data")
    stub.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "genomic_benchmarks_data", stub)
    with pytest.raises(NotAvailableYet, match="could not serve this split: ValueError: Checksum mismatch"):
        truth.load(BENCHMARK, split())


def test_dataset_info_falls_back_to_the_snapshot_and_says_so():
    info, source = truth.dataset_info(BENCHMARK.collection, BENCHMARK.dataset_name)
    assert source == "snapshot"
    assert info["task_type"] == "Binary classification"
    assert info["label_col"] == "label"


def test_availability_is_a_call_and_not_an_import(monkeypatch):
    """`import` succeeding is not the test; answering a call is."""
    monkeypatch.setattr(truth, "package_available", _package_available)

    def raises(*args, **kwargs):
        raise FileNotFoundError("no metadata directory")

    stub = types.ModuleType("genomic_benchmarks_data")
    stub.list_collections = raises
    monkeypatch.setitem(sys.modules, "genomic_benchmarks_data", stub)

    assert truth.package_available() is False
    with pytest.raises(NotAvailableYet, match="cannot answer"):
        truth.metadata_schema_versions()
    with pytest.raises(NotAvailableYet, match="cannot answer"):
        truth.core_set()
