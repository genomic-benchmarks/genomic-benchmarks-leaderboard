"""The catalogue document: what the site reads, and what stops it being built.

No count the corpus decides is asserted here, for the reason `test_benchmarks.py`
gives. What is asserted is that the committed file is the one the pins produce,
that the two inputs have to cover the same benchmarks, and that the three things
a reader could be misled by -- a check that did not run, a benchmark that shares
its rows with another, an entry the scorer cannot fully resolve -- survive the
join in the shape the page needs them in.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, catalogue, qc

REPO = Path(__file__).resolve().parents[1]
COMMITTED = REPO / "docs" / "data" / "catalogue.json"


def a_split(name: str, split_hash: str, n_rows: int = 100) -> benchmarks.Split:
    return benchmarks.Split(
        split=name,
        major_version="v1",
        n_rows=n_rows,
        id_prefix=f"C:d:v1:{name}:",
        ids_sha256="0" * 64,
        split_hash=split_hash,
        redistribution="permitted",
        id_in_file=True,
    )


def a_benchmark(dataset_name: str, **splits: str) -> benchmarks.Benchmark:
    return benchmarks.Benchmark(
        collection="C",
        dataset_name=dataset_name,
        splits={name: a_split(name, digest) for name, digest in splits.items()},
        scoring_splits=("test",),
        task_type_raw="Binary classification",
        task_category="Regulatory Element Prediction",
        molecular_level="DNA",
        species="Homo sapiens",
        seq_col=("seq",),
        label_col="label",
        label_categories={"0": "negative", "1": "positive"},
    )


def a_panel(collection: str, dataset_name: str, **overrides) -> qc.Panel:
    fields = {
        "collection": collection,
        "dataset_name": dataset_name,
        "overall_verdict": "Pass",
        "worst_class_flag": "Pass",
        "checks": tuple(qc.Check(name=name, flag="Pass") for name in qc.CHECKS),
        "n_checks_failed": 0,
        "n_checks_warning": 0,
        "n_checks_unknown": 0,
        "n_checks_reported": 9,
        "n_checks_scored": 9,
        "strongest_probe": "Per sequence GC content",
        "max_probe_auroc": 0.61,
        "max_probe_accuracy": 0.58,
        "max_leaked_test_pct": 0.0,
        "max_leaked_train_pct": 0.0,
        "worst_leakage_comparison": "train vs test",
        "n_split_comparisons": 2,
        "probe_auroc_by_split": {"test": 0.6},
    }
    fields.update(overrides)
    return qc.Panel(**fields)


def test_the_committed_catalogue_is_the_one_the_pins_build():
    """The site reads this file directly, so a stale copy is a page of stale numbers.

    The same comparison `scripts/build_catalogue.py --check` makes, here so that
    an ordinary test run catches it. Everything it reads is committed, so unlike
    the QC snapshot this one is checkable without a private checkout.
    """
    assert COMMITTED.exists(), (
        "docs/data/catalogue.json is missing. Run scripts/build_catalogue.py."
    )

    # Compared as digests rather than as strings. The file is a quarter of a
    # megabyte, and a failing `==` on two of those prints a diff nobody reads
    # instead of the one sentence that says what to do.
    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    assert digest(COMMITTED.read_text(encoding="utf-8")) == digest(
        catalogue.render(catalogue.build())
    ), (
        "docs/data/catalogue.json is not what the pins build. Run "
        "scripts/build_catalogue.py and commit the result -- the site reads this "
        "file directly, so a stale copy is a page showing numbers the pins no "
        "longer state."
    )


def test_building_twice_produces_the_same_bytes():
    """No build timestamp, deliberately. A diff of the file is a diff of the data."""
    assert catalogue.render(catalogue.build()) == catalogue.render(catalogue.build())


def test_the_scored_entries_are_the_launch_set():
    """`scored` is what decides whether an entry links to a ranking table (4.2)."""
    document = json.loads(COMMITTED.read_text(encoding="utf-8"))
    scored = {row["benchmark_id"] for row in document["datasets"] if row["scored"]}
    assert scored == set(benchmarks.launch_set())


def test_a_benchmark_without_a_panel_stops_the_build():
    """An entry with an empty QC section renders, and that is the problem.

    Both directions are silent failures: a benchmark with no panel is a catalogue
    row missing the thing the catalogue is for, and a panel with no benchmark is a
    row that never appears and nobody notices is stale.
    """
    registry = {"C:one": a_benchmark("one", test="a")}
    with pytest.raises(ValueError, match="No panel for"):
        catalogue.build(registry=registry, panels={})

    with pytest.raises(ValueError, match="No benchmark for"):
        catalogue.build(registry={}, panels={"C:one": a_panel("C", "one")})


def test_rows_shared_between_two_benchmarks_are_named_on_both_sides():
    """Step 0.7's derived field, and the reason it is derived rather than listed.

    Two datasets share rows exactly when a split of one hashes to a split of the
    other. Recording it by hand would mean remembering it when a fourth target
    lands; deriving it also found a pair nobody had listed.
    """
    registry = {
        "C:one": a_benchmark("one", test="shared", train="a"),
        "C:two": a_benchmark("two", test="shared", train="b"),
        "C:three": a_benchmark("three", test="c"),
    }
    panels = {
        benchmark_id: a_panel("C", benchmark_id.split(":")[1]) for benchmark_id in registry
    }
    rows = {
        row["benchmark_id"]: row
        for row in catalogue.build(registry=registry, panels=panels)["datasets"]
    }
    assert rows["C:one"]["shares_rows_with"] == ["C:two"]
    assert rows["C:two"]["shares_rows_with"] == ["C:one"]
    assert rows["C:three"]["shares_rows_with"] == []

    # And per split, because which rows are shared is the part a reader needs:
    # these two share a test split and not a train split.
    by_split = {split["split"]: split for split in rows["C:one"]["splits"]}
    assert by_split["test"]["shares_rows_with"] == [
        {"benchmark_id": "C:two", "split": "test"}
    ]
    assert by_split["train"]["shares_rows_with"] == []


def test_one_benchmark_holding_the_same_rows_twice_stops_the_build():
    """Total overlap between two splits of one dataset is leakage, not a coincidence."""
    registry = {"C:one": a_benchmark("one", test="same", train="same")}
    with pytest.raises(ValueError, match="two splits with the same rows"):
        catalogue.shared_rows(registry)


def test_a_check_that_did_not_run_reaches_the_json_as_null():
    """`null`, not `"Pass"` and not absent.

    The page has to render it as an absence. Dropping the check would leave a
    panel of nine where every other panel has ten, which reads as a rendering
    slip rather than as a check that had nothing to run on.
    """
    checks = tuple(
        qc.Check(name=name, flag=None if name == qc.LEAKAGE_SCAN else "Pass")
        for name in qc.CHECKS
    )
    registry = {"C:one": a_benchmark("one", test="a")}
    panels = {"C:one": a_panel("C", "one", checks=checks)}
    document = catalogue.build(registry=registry, panels=panels)
    rendered = json.loads(catalogue.render(document))
    entry = rendered["datasets"][0]["qc"]["checks"]
    assert [check["name"] for check in entry] == list(qc.CHECKS)
    assert entry[-1] == {"name": qc.LEAKAGE_SCAN, "flag": None}


def test_the_check_kinds_are_stated_once_at_the_top():
    """Ten names and their kinds, rather than the same pair on all 93 entries."""
    document = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert [check["name"] for check in document["checks"]] == list(qc.CHECKS)
    kinds = {check["name"]: check["kind"] for check in document["checks"]}
    assert kinds[qc.LEAKAGE_SCAN] == "leakage scan"
    assert set(kinds.values()) == {"probe", "integrity", "leakage scan"}


def test_an_entry_the_scorer_cannot_resolve_still_renders():
    """One unresolvable benchmark should be a field missing, not a blank page.

    `task` and `public_metric` come from `task_type`, which the metadata snapshot
    can lack. The validator is where that has to be an error; the catalogue is a
    page, and taking all 93 entries down over one missing field is the wrong
    trade.
    """
    benchmark = a_benchmark("one", test="a")
    benchmark = benchmarks.Benchmark(
        **{
            **{
                field: getattr(benchmark, field)
                for field in (
                    "collection",
                    "dataset_name",
                    "splits",
                    "scoring_splits",
                    "task_category",
                    "molecular_level",
                    "species",
                    "seq_col",
                    "label_col",
                    "label_categories",
                )
            },
            "task_type_raw": None,
        }
    )
    row = catalogue.entry(benchmark, a_panel("C", "one"), {})
    assert row["task"] is None
    assert row["public_metric"] is None
    assert row["task_category"] == "Regulatory Element Prediction"


def test_the_facets_are_the_values_the_entries_carry():
    """The page groups on these, so a facet naming a value no row has is a dead group."""
    document = json.loads(COMMITTED.read_text(encoding="utf-8"))
    for facet, values in document["facets"].items():
        present = {
            row[facet] for row in document["datasets"] if row[facet] is not None
        }
        assert sorted(present) == values, facet


def test_the_document_records_which_audit_run_the_panels_came_from():
    document = json.loads(COMMITTED.read_text(encoding="utf-8"))
    provenance = document["provenance"]
    assert provenance["qc_run_label"] == qc.provenance()["run_label"]
    assert provenance["scorer_version"]
