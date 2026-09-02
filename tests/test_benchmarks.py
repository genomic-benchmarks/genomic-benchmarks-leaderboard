"""The registry: 93 benchmarks, and no name typed by hand anywhere else."""

from __future__ import annotations

import pytest

from gb_leaderboard import benchmarks


def test_ninety_three_benchmarks_across_seven_collections():
    assert len(benchmarks.list_benchmarks()) == 93
    assert benchmarks.list_collections() == [
        "BEACON",
        "GUE_v2",
        "OmniGenBench",
        "genomic-benchmarks",
        "mRNABench",
        "miRBench",
        "nucleotide_benchmarks",
    ]


def test_no_collection_name_carries_a_version():
    """`genomic-benchmarks`, never `genomic-benchmarks_v1`.

    A collection rename rewrites every sequence ID in it, so this is not cosmetic.
    """
    for collection in benchmarks.list_collections():
        assert not collection.endswith("_v1"), collection


def test_the_corpus_splits_into_the_four_shapes_the_contract_names():
    shapes: dict[tuple[str, ...], int] = {}
    for benchmark in benchmarks.registry().values():
        key = tuple(sorted(benchmark.splits))
        shapes[key] = shapes.get(key, 0) + 1
    assert shapes == {
        ("test", "train", "val"): 48,
        ("test", "train"): 43,
        ("test",): 1,
        ("test", "test_leftout", "train"): 1,
    }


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


def test_every_binary_benchmark_resolves_a_positive_label():
    """71 by convention, four by recorded choice, none by guess."""
    by_route = {"convention": 0, "recorded": 0}
    for benchmark in benchmarks.registry().values():
        if benchmark.task != "binary_classification":
            continue
        label = benchmark.positive_label
        assert label in (benchmark.label_categories or {})
        by_route["recorded" if benchmark.positive_label_choice else "convention"] += 1
    assert by_route == {"convention": 71, "recorded": 4}


def test_a_regression_benchmark_has_no_positive_label():
    with pytest.raises(ValueError, match="no positive label"):
        benchmarks.get("BEACON:MeanRibosomeLoading").positive_label


def test_tasks_are_in_scope_and_split_seventy_five_eighteen():
    tasks: dict[str, int] = {}
    for benchmark in benchmarks.registry().values():
        tasks[benchmark.task] = tasks.get(benchmark.task, 0) + 1
    assert tasks == {"binary_classification": 75, "regression": 18}
    assert set(tasks) <= benchmarks.IN_SCOPE_TASKS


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


def test_launch_set_is_ten_and_every_member_resolves():
    launch = benchmarks.launch_set()
    assert len(launch) == 10
    assert launch[0] == "GUE_v2:transcription_factor_prediction_mouse_2"
    assert len(set(launch)) == 10
    tasks = [benchmarks.get(b).task for b in launch]
    assert tasks.count("binary_classification") == 6
    assert tasks.count("regression") == 4
    assert len({benchmarks.get(b).collection for b in launch}) == 7


def test_two_of_the_ten_cannot_be_republished_by_us():
    """The reason step 2.9 cannot be deferred past the launch."""
    tiers = {b: benchmarks.redistribution_tier(b) for b in benchmarks.launch_set()}
    assert tiers["nucleotide_benchmarks:splice_sites_donors"] == "denied"
    assert tiers["mRNABench:translation-efficiency-mouse"] == "unknown"
    assert sum(1 for tier in tiers.values() if tier != "permitted") == 2


def test_redistribution_counts_match_the_licence_audit():
    counts: dict[str, int] = {}
    for benchmark in benchmarks.registry().values():
        for split in benchmark.splits.values():
            counts[split.redistribution] = counts.get(split.redistribution, 0) + 1
    assert counts == {"permitted": 178, "denied": 32, "unknown": 24}


def test_unknown_is_not_treated_as_permitted():
    """An unanswered licence question reads as restrictive, not as a yes."""
    split = benchmarks.get("mRNABench:translation-efficiency-mouse").scoring_split()
    assert split.redistribution == "unknown"
    assert not split.redistributable


def test_every_split_carries_its_id_column_today():
    """`id_in_file` is true for all 234, which is what the freeze achieved.

    It is still read rather than assumed: the `denied` and `unknown` splits are
    the ones whose published file is not ours, so this can stop being true.
    """
    assert all(
        split.id_in_file
        for benchmark in benchmarks.registry().values()
        for split in benchmark.splits.values()
    )


def test_unknown_benchmark_names_a_near_miss():
    with pytest.raises(KeyError, match="human_ocr_ensembl"):
        benchmarks.get("genomic-benchmarks_v1:human_ocr_ensembl")


def test_id_set_regenerates_offline():
    split = benchmarks.get("BEACON:CRISPROnTarget").scoring_split()
    identifiers = split.id_set()
    assert len(identifiers) == split.n_rows == 416
    assert "BEACON:CRISPROnTarget:v1:test:0000000" in identifiers
    assert "BEACON:CRISPROnTarget:v1:test:0000415" in identifiers
    assert "BEACON:CRISPROnTarget:v1:test:0000416" not in identifiers
