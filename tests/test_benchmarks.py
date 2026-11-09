"""The registry: how a benchmark resolves, and no name typed by hand anywhere else.

What the registry *contains* is not asserted here. The counts that used to live in
this file -- 93 benchmarks, 75/18 by task, 48/43/1/1 by split shape, 178/32/24 by
licence tier -- restated `data/frozen_splits.csv` back to itself, so a corpus
regeneration failed them without anything being wrong. The one assertion holding up
the pin is `test_ids.py::test_every_frozen_split_regenerates_its_pinned_digest`: if
our copy of the corpus's facts stopped being the corpus's facts, 234 digests move.

So the tests here are about behaviour over whatever the pin contains, and a new one
should not name a number the corpus decides.
"""

from __future__ import annotations

import dataclasses

import pytest

from gb_leaderboard import benchmarks


def test_no_collection_name_carries_a_version():
    """`genomic-benchmarks`, never `genomic-benchmarks_v1`.

    A collection rename rewrites every sequence ID in it, so this is not cosmetic.
    """
    for collection in benchmarks.list_collections():
        assert not collection.endswith("_v1"), collection


def test_only_manakov_has_two_scoring_splits():
    multiple = {
        benchmark_id: benchmark.scoring_splits
        for benchmark_id, benchmark in benchmarks.registry().items()
        if len(benchmark.scoring_splits) > 1
    }
    assert multiple == {"miRBench:AGO2_eCLIP_Manakov2022": ("test", "test_leftout")}


def test_scoring_split_is_required_only_where_there_is_a_choice():
    assert benchmarks.get("BEACON:CRISPROnTarget").scoring_split().split == "test"
    with pytest.raises(ValueError, match="scoring_split` is required"):
        benchmarks.get("miRBench:AGO2_eCLIP_Manakov2022").scoring_split()


def test_a_train_split_is_not_scorable():
    with pytest.raises(ValueError, match="not a scoring split"):
        benchmarks.get("BEACON:CRISPROnTarget").scoring_split("train")


def test_a_regression_benchmark_has_no_positive_label():
    with pytest.raises(ValueError, match="no positive label"):
        benchmarks.get("BEACON:MeanRibosomeLoading").positive_label


def test_the_positive_label_is_the_package_s():
    """Including where the class names do not say which class is positive."""
    assert benchmarks.get("genomic-benchmarks:demo_coding_vs_intergenomic_seqs").positive_label == "1"


def test_normalize_task_absorbs_the_capitalisation_that_bit_twenty_datasets():
    assert benchmarks.normalize_task("Binary classification") == "binary_classification"
    assert benchmarks.normalize_task("Binary Classification") == "binary_classification"
    with pytest.raises(ValueError, match="not one of the four"):
        benchmarks.normalize_task("Ranking")


def test_the_public_metric_is_the_package_s_scoring_metric():
    assert benchmarks.get("GUE_v2:epigenetic_marks_prediction_H3K4me3").public_metric == "auprc"
    assert benchmarks.get("mRNABench:rnahl-human").public_metric == "spearman"


def test_a_scoring_metric_the_scorer_does_not_know_stops_the_build():
    benchmark = benchmarks.get("mRNABench:rnahl-human")
    with pytest.raises(ValueError, match="not one the scorer knows"):
        dataclasses.replace(benchmark, stated_scoring_metric="Kendall tau").public_metric
    with pytest.raises(ValueError, match="not a metric for regression"):
        dataclasses.replace(benchmark, stated_scoring_metric="Average precision score").public_metric


def _split(redistribution: str) -> benchmarks.Split:
    """A Split with nothing real in it but the tier under test."""
    return benchmarks.Split(
        split="test",
        major_version="v1",
        n_rows=1,
        id_prefix="C:d:v1:test:",
        ids_sha256="",
        split_hash="",
        redistribution=redistribution,
        id_in_file=True,
    )


def test_only_permitted_is_redistributable():
    """An unanswered licence question reads as restrictive, not as a yes.

    Constructed rather than read from the pin, because the tier of any particular
    split is the licence audit's answer and it changes: the `unknown` tier held 24
    splits when this was written and reached zero on 2026-09-03, when those 24
    mRNABench splits were found to be `permitted`. It stays a tier the code
    handles, because a tier with no members is not a tier that cannot return --
    the next collection ingested has an unanswered licence until someone answers
    it. What must not change is that anything other than `permitted` stays
    unpublishable.
    """
    assert _split("permitted").redistributable
    assert not _split("denied").redistributable
    assert not _split("unknown").redistributable
    assert benchmarks.REDISTRIBUTION_TIERS == {"permitted", "denied", "unknown"}


def test_unknown_benchmark_names_a_near_miss():
    with pytest.raises(KeyError, match="human_ocr_ensembl"):
        benchmarks.get("genomic-benchmarks_v1:human_ocr_ensembl")


def test_every_benchmark_resolves_what_scoring_needs():
    """No counts, on purpose -- the invariant, not the census.

    Whatever the pin holds, the scorer reads three things off every entry, and each
    has a route that raises rather than guessing. `positive_label` is the one that
    matters: a binary benchmark the package states no positive class for must stop
    the build rather than score whichever class sorts first.
    """
    for benchmark in benchmarks.registry().values():
        assert benchmark.task in benchmarks.IN_SCOPE_TASKS, benchmark.benchmark_id
        assert benchmark.public_metric, benchmark.benchmark_id
        assert benchmark.scoring_splits, benchmark.benchmark_id
        if benchmark.task == "binary_classification":
            assert benchmark.positive_label in (benchmark.label_categories or {}), (
                benchmark.benchmark_id
            )


def test_id_set_regenerates_offline():
    split = benchmarks.get("BEACON:CRISPROnTarget").scoring_split()
    identifiers = split.id_set()
    assert len(identifiers) == split.n_rows == 416
    assert "BEACON:CRISPROnTarget:v1:test:0000000" in identifiers
    assert "BEACON:CRISPROnTarget:v1:test:0000415" in identifiers
    assert "BEACON:CRISPROnTarget:v1:test:0000416" not in identifiers


def test_the_launch_set_is_the_pin_and_every_member_resolves():
    """No names and no count -- the pin decides both, and it is a pin.

    What is asserted is that reading it cannot go quietly wrong: every benchmark
    it names exists in the registry, no benchmark is named twice, and the order
    is alphabetical. Whether those are the right nine is not a question this
    repository can answer, and `test_contract.py` is where it is asked of the
    package that can.
    """
    launch = benchmarks.launch_set()
    assert launch
    assert len(set(launch)) == len(launch)
    for benchmark_id in launch:
        assert benchmarks.get(benchmark_id).benchmark_id == benchmark_id
    assert launch == benchmarks._read_core_set()
    assert list(launch) == sorted(launch, key=str.casefold)


def test_a_hand_edited_core_set_pin_is_refused(monkeypatch):
    """The pin is regenerated, never edited, so the shape that only a hand can
    produce is the one worth refusing: the same benchmark twice.
    """
    def edited(name: str) -> str:
        if name != "core_set.csv":
            raise AssertionError(name)
        return (
            "collection,dataset_name\n"
            "BEACON,CRISPROnTarget\n"
            "BEACON,CRISPROnTarget\n"
        )

    monkeypatch.setattr(benchmarks, "_data_file", edited)
    benchmarks._read_core_set.cache_clear()
    try:
        with pytest.raises(ValueError, match="regenerate"):
            benchmarks._read_core_set()
    finally:
        monkeypatch.undo()
        benchmarks._read_core_set.cache_clear()
