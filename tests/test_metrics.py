"""The metrics and the intervals — step 2.5.

Two kinds of test here. Most are ordinary: a metric with a known value, a skip
rule, a NaN that has to survive as `null`. The ones that matter more are about the
bootstrap, because an interval is only comparable to another interval if both were
drawn the same way, and the thing that makes these comparable to the ones
`qc_baseline` published is the order in which the generator is consumed.
"""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

from gb_leaderboard import metrics

# A perfectly separable toy: eight rows, four of each class, scores in class order.
LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])
SEPARABLE = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
REVERSED = 1.0 - SEPARABLE


def test_auroc_on_a_separable_toy():
    assert metrics.auroc(LABELS, SEPARABLE) == 1.0
    assert metrics.auroc(LABELS, REVERSED) == 0.0
    assert metrics.auroc(LABELS, np.full(8, 0.5)) == 0.5


def test_auroc_is_nan_not_an_exception_on_a_single_class_split():
    """A scoring split with one class in it is a fact about a dataset."""
    assert math.isnan(metrics.auroc(np.ones(8), SEPARABLE))
    assert math.isnan(metrics.auprc(np.ones(8), SEPARABLE))


def test_auroc_is_indifferent_to_scale_but_brier_is_not():
    """Why `score_scale` exists at all."""
    logits = np.log(SEPARABLE / (1 - SEPARABLE))
    assert metrics.auroc(LABELS, logits) == metrics.auroc(LABELS, SEPARABLE)
    assert metrics.brier(LABELS, logits) != pytest.approx(metrics.brier(LABELS, SEPARABLE))


def test_thresholded_metrics_cut_at_a_half():
    assert metrics.accuracy(LABELS, SEPARABLE) == 1.0
    assert metrics.f1(LABELS, SEPARABLE) == 1.0
    assert metrics.mcc(LABELS, SEPARABLE) == 1.0
    assert metrics.balanced_accuracy(LABELS, SEPARABLE) == 1.0
    assert metrics.accuracy(LABELS, REVERSED) == 0.0


def test_f1_does_not_divide_by_zero_on_an_all_negative_prediction():
    assert metrics.f1(LABELS, np.zeros(8)) == 0.0


def test_spearman_ignores_a_monotone_transform_and_pearson_does_not():
    """The reason the public regression metric is rank-based.

    Target ranges across the corpus vary by orders of magnitude, and a submitter
    predicting log-expression where raw values were expected should not be
    destroyed for it.
    """
    targets = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    assert metrics.spearman(targets, np.log(targets)) == pytest.approx(1.0)
    assert metrics.pearson(targets, np.log(targets)) < 0.95


def test_r2_goes_negative_for_a_model_worse_than_the_mean():
    targets = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.r2(targets, targets) == pytest.approx(1.0)
    assert metrics.r2(targets, np.full(4, targets.mean())) == pytest.approx(0.0)
    assert metrics.r2(targets, targets[::-1]) < 0


def test_mse_mae_and_rmse_agree_with_each_other():
    targets = np.array([1.0, 2.0, 3.0, 4.0])
    predictions = np.array([1.5, 2.5, 2.5, 3.5])
    assert metrics.mae(targets, predictions) == pytest.approx(0.5)
    assert metrics.mse(targets, predictions) == pytest.approx(0.25)
    assert metrics.rmse(targets, predictions) == pytest.approx(0.5)


def test_a_correlation_needs_three_points_and_a_spread():
    assert math.isnan(metrics.spearman([1.0, 2.0], [1.0, 2.0]))
    assert math.isnan(metrics.pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


def test_compute_declines_the_calibration_sensitive_secondaries_on_a_logit():
    values, skipped = metrics.compute(
        "binary_classification", LABELS, SEPARABLE, score_scale="unbounded"
    )
    assert set(values) == {"auprc"}
    assert set(skipped) == {"accuracy", "balanced_accuracy", "f1", "mcc", "brier"}
    assert all("calibrated probability" in reason for reason in skipped.values())


def test_compute_computes_everything_on_a_declared_probability():
    values, skipped = metrics.compute(
        "binary_classification", LABELS, SEPARABLE, score_scale="probability"
    )
    assert set(values) == {"auprc", "accuracy", "balanced_accuracy", "f1", "mcc", "brier"}
    assert skipped == {}


def test_regression_has_nothing_to_decline():
    """Pearson, R^2, MSE and MAE are all meaningful on an unbounded prediction."""
    targets = np.arange(10.0)
    values, skipped = metrics.compute(
        "regression", targets, targets * 3 - 7, score_scale="unbounded"
    )
    assert set(values) == {"pearson", "r2", "mse", "mae"}
    assert skipped == {}


def test_the_public_metric_is_not_repeated_in_the_secondaries():
    """One number per row, so the two fields cannot disagree."""
    for task, truth, predictions in (
        ("binary_classification", LABELS, SEPARABLE),
        ("regression", np.arange(10.0), np.arange(10.0)),
    ):
        values, skipped = metrics.compute(
            task, truth, predictions, score_scale="probability"
        )
        from gb_leaderboard import benchmarks

        public = benchmarks.PUBLIC_METRIC[task]
        assert public not in values
        assert public not in skipped


# ---------------------------------------------------------------------------
# The bootstrap
# ---------------------------------------------------------------------------


def reference_stratified_draws(labels, draws, seed):
    """`qc_baseline/bin/metrics.py:bootstrap_auroc`, transcribed.

    Written out here rather than imported — that module lives in a private
    curation repository — so that the property under test is visible: the
    generator is consumed one draw at a time, positives then negatives.
    """
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels != 1)
    return np.stack(
        [
            np.concatenate(
                [
                    rng.choice(positives, positives.size, replace=True),
                    rng.choice(negatives, negatives.size, replace=True),
                ]
            )
            for _ in range(draws)
        ]
    )


def test_draw_indices_consumes_the_generator_in_the_published_order():
    """The property that makes these intervals the *same* intervals.

    A vectorised `rng.choice(positives, (draws, size))` is statistically
    equivalent and numerically different, and the difference is visible in the
    second decimal of a published interval. On
    `GUE_v2:transcription_factor_prediction_mouse_2` test, the order asserted here
    reproduces `baseline_results.csv`'s `auroc_lo` 0.8277782941701368 and
    `auroc_hi` 0.9011377156454492 exactly; the vectorised form gives 0.8246 and
    0.9015. This test is what stops that being refactored away.
    """
    labels = np.array([1] * 30 + [0] * 70)
    # Stacked here and nowhere in the scorer: this test wants random access to
    # compare against the reference, and `draw_indices` yields one draw at a time
    # so that the largest split does not need 5.2 GB of them at once.
    mine = np.stack(list(metrics.draw_indices("binary_classification", labels, draws=25, seed=0)))
    assert np.array_equal(mine, reference_stratified_draws(labels, 25, 0))

    rng = np.random.default_rng(0)
    positives = np.flatnonzero(labels == 1)
    vectorised_first = rng.choice(positives, (25, positives.size), replace=True)
    assert not np.array_equal(mine[:, : positives.size], vectorised_first)


def test_a_stratified_draw_always_holds_both_classes():
    """So a draw cannot come back with no AUROC to report."""
    labels = np.array([1] * 3 + [0] * 97)
    for take in metrics.draw_indices("binary_classification", labels, draws=200, seed=0):
        assert set(np.unique(labels[take])) == {0, 1}


def test_a_regression_draw_resamples_rows_freely():
    indices = list(metrics.draw_indices("regression", np.arange(50.0), draws=10, seed=0))
    assert len(indices) == 10
    assert all(take.shape == (50,) for take in indices)


def test_draw_indices_holds_one_draw_at_a_time():
    """What stops 2000 x 324,171 int64 being materialised again.

    Stacked, that is 5.2 GB for `miRBench:AGO2_eCLIP_Manakov2022` test alone, and
    a GitHub-hosted runner has 7 GB in total — so scoring the largest split on
    merge depends on this staying a generator. Measured end to end on that split
    with `/usr/bin/time -v`: 10.5 GB peak resident stacked, 944 MB yielded.

    The numbers do not move either way. This is the same generator consumed in the
    same order, which is what the test above pins.
    """
    drawing = metrics.draw_indices("regression", np.arange(50.0), draws=2000, seed=0)
    assert isinstance(drawing, types.GeneratorType)
    take = next(drawing)
    assert take.shape == (50,)


def test_a_single_class_split_compares_as_nothing_rather_than_as_zero():
    """No draws, and no observed difference to report either.

    A paired difference of two undefined AUROCs is not 0.0, and `crosses_zero:
    None` is how the row says the comparison was not made rather than made and
    inconclusive.
    """
    result = metrics.paired_bootstrap(
        "binary_classification", np.ones(8), SEPARABLE, REVERSED, draws=50
    )
    assert result["difference"] is None
    assert result["low"] is None and result["high"] is None
    assert result["crosses_zero"] is None


def test_a_single_class_split_yields_no_draws_and_a_nan_interval():
    interval = metrics.bootstrap(
        "binary_classification", np.ones(8), SEPARABLE, draws=50
    )
    assert interval.as_dict()["low"] is None
    assert interval.as_dict()["high"] is None


def test_the_interval_is_labelled_for_what_it_is():
    interval = metrics.bootstrap("binary_classification", LABELS, SEPARABLE, draws=50)
    assert interval.label == "95% CI (test resampling)"
    assert interval.kind == "stratified by class"
    assert metrics.bootstrap("regression", np.arange(20.0), np.arange(20.0), draws=50).kind == "rows"


def test_the_interval_is_deterministic():
    first = metrics.bootstrap("binary_classification", LABELS, SEPARABLE, draws=100)
    second = metrics.bootstrap("binary_classification", LABELS, SEPARABLE, draws=100)
    assert first.as_dict() == second.as_dict()


def test_a_different_seed_moves_the_interval_and_is_recorded():
    other = metrics.bootstrap(
        "binary_classification", LABELS, SEPARABLE, draws=100, seed=7
    )
    assert other.seed == 7


def test_the_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(3)
    labels = np.array([0] * 200 + [1] * 200)
    scores = np.concatenate([rng.normal(0, 1, 200), rng.normal(1, 1, 200)])
    point = metrics.auroc(labels, scores)
    interval = metrics.bootstrap("binary_classification", labels, scores, draws=400)
    assert interval.low < point < interval.high


def test_several_runs_are_resampled_together():
    """The published value is the mean over runs, so the interval is on that mean."""
    rng = np.random.default_rng(1)
    labels = np.array([0] * 100 + [1] * 100)
    runs = [
        np.concatenate([rng.normal(0, 1, 100), rng.normal(1, 1, 100)]) for _ in range(3)
    ]
    interval = metrics.bootstrap("binary_classification", labels, runs, draws=200)
    mean_point = float(np.mean([metrics.auroc(labels, run) for run in runs]))
    assert interval.low < mean_point < interval.high


def test_seed_std_needs_more_than_one_run():
    assert math.isnan(metrics.seed_std([0.9]))
    assert metrics.seed_std([0.9, 0.9, 0.9]) == 0.0
    assert metrics.seed_std([0.8, 0.9]) == pytest.approx(0.0707106781, abs=1e-9)


def test_seed_std_skips_a_run_whose_metric_was_nan():
    assert metrics.seed_std([0.8, 0.9, float("nan")]) == pytest.approx(0.0707106781, abs=1e-9)


# ---------------------------------------------------------------------------
# The paired bootstrap
# ---------------------------------------------------------------------------


def test_a_method_compared_with_itself_has_a_zero_difference():
    result = metrics.paired_bootstrap(
        "binary_classification", LABELS, SEPARABLE, SEPARABLE, draws=200
    )
    assert result["difference"] == 0.0
    assert result["low"] == 0.0 and result["high"] == 0.0
    assert result["crosses_zero"] is True
    assert result["kind"] == "paired, stratified by class"


def test_a_real_difference_is_detected_where_marginal_intervals_overlap():
    """The reason the comparison is paired and not two intervals read for overlap.

    Two methods that agree on most rows and differ consistently on a few: their
    own intervals overlap heavily, because most of each interval's width is
    variation in which rows are easy — and that variation cancels in the
    difference.
    """
    rng = np.random.default_rng(11)
    labels = np.array([0] * 300 + [1] * 300)
    shared = np.concatenate([rng.normal(0, 1, 300), rng.normal(0.9, 1, 300)])
    better = shared + np.where(labels == 1, 0.12, -0.12)

    a = metrics.bootstrap("binary_classification", labels, better, draws=400)
    b = metrics.bootstrap("binary_classification", labels, shared, draws=400)
    assert a.low < b.high, "the marginal intervals should overlap for this to be a test"

    paired = metrics.paired_bootstrap(
        "binary_classification", labels, better, shared, draws=400
    )
    assert paired["difference"] > 0
    assert paired["low"] > 0
    assert paired["crosses_zero"] is False
    assert paired["p_two_sided"] < 0.05


def test_the_paired_difference_is_antisymmetric():
    rng = np.random.default_rng(5)
    labels = np.array([0] * 100 + [1] * 100)
    a = np.concatenate([rng.normal(0, 1, 100), rng.normal(1, 1, 100)])
    b = np.concatenate([rng.normal(0, 1, 100), rng.normal(0.5, 1, 100)])
    forward = metrics.paired_bootstrap("binary_classification", labels, a, b, draws=200)
    backward = metrics.paired_bootstrap("binary_classification", labels, b, a, draws=200)
    assert forward["difference"] == pytest.approx(-backward["difference"])
    assert forward["low"] == pytest.approx(-backward["high"])
    assert forward["p_two_sided"] == pytest.approx(backward["p_two_sided"])


def test_a_paired_comparison_works_on_regression_too():
    rng = np.random.default_rng(2)
    targets = rng.normal(0, 1, 400)
    good = targets + rng.normal(0, 0.3, 400)
    poor = targets + rng.normal(0, 3.0, 400)
    result = metrics.paired_bootstrap("regression", targets, good, poor, draws=300)
    assert result["difference"] > 0
    assert result["crosses_zero"] is False
    assert result["kind"] == "paired, rows"


# ---------------------------------------------------------------------------


def test_a_nan_reaches_json_as_null():
    """`results.json` is committed, and `NaN` is not JSON."""
    import json

    assert metrics.jsonable(float("nan")) is None
    assert metrics.jsonable(0.5) == 0.5
    assert json.loads(json.dumps({"v": metrics.jsonable(float("nan"))})) == {"v": None}
