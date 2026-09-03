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


def test_normalize_task_absorbs_the_capitalisation_that_bit_twenty_datasets():
    assert benchmarks.normalize_task("Binary classification") == "binary_classification"
    assert benchmarks.normalize_task("Binary Classification") == "binary_classification"
    with pytest.raises(ValueError, match="CONTRACT.md"):
        benchmarks.normalize_task("Ranking")


def test_public_metric_is_derived_not_stored():
    assert benchmarks.get("GUE_v2:epigenetic_marks_prediction_H3K4me3").public_metric == "auroc"
    assert benchmarks.get("mRNABench:rnahl-human").public_metric == "spearman"


def test_is_pair_comes_from_seq_col():
    assert benchmarks.get("miRBench:AGO2_eCLIP_Manakov2022").is_pair
    assert not benchmarks.get("BEACON:CRISPROnTarget").is_pair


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
    matters: a binary benchmark whose classes are `sensitive` and `resistant` must
    stop the build, and if `leaderboard.toml` lost one of the recorded choices
    nothing else here would notice.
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
    survives the read. Whether those are the right ten is not a question this
    repository can answer, and `test_contract.py` is where it is asked of the
    package that can.
    """
    launch = benchmarks.launch_set()
    assert launch
    assert len(set(launch)) == len(launch)
    for benchmark_id in launch:
        assert benchmarks.get(benchmark_id).benchmark_id == benchmark_id
    assert launch == benchmarks._read_core_set()


def test_a_hand_edited_core_set_pin_is_refused(monkeypatch):
    """A duplicated rank would otherwise drop a benchmark on a sort.

    The pin is regenerated, never edited, so the shapes that only a hand can
    produce are the ones worth refusing: ranks that are not 1..N, and the same
    benchmark twice.
    """
    def edited(name: str) -> str:
        if name != "core_set.csv":
            raise AssertionError(name)
        return (
            "selection_rank,collection,dataset_name\n"
            "1,BEACON,CRISPROnTarget\n"
            "1,BEACON,MeanRibosomeLoading\n"
        )

    monkeypatch.setattr(benchmarks, "_data_file", edited)
    benchmarks._read_core_set.cache_clear()
    try:
        with pytest.raises(ValueError, match="regenerate"):
            benchmarks._read_core_set()
    finally:
        monkeypatch.undo()
        benchmarks._read_core_set.cache_clear()
