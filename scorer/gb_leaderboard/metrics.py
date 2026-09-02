"""The metrics, and the interval around the one that gets published.

`CONTRACT.md` section 1 fixes one public metric per task type — AUROC for binary
classification, Spearman rho for regression — so any two entries on a benchmark are
directly comparable. AUROC because it is threshold-free and is the statistic
`genomic-benchmarks-qc` reports, so the QC panel and the table above it speak the
same units. Spearman because it is rank-based and so needs no agreement on output
scale: target ranges across the corpus vary by orders of magnitude, and a submitter
predicting log-expression where raw values were expected earns a catastrophic MSE
and a fine Spearman.

**Most of this is not new code.** `workflows/qc_baseline/bin/metrics.py` in
`GenBench2_paper` computes the same statistics and its output is validated: every
recomputed feature reproduces the AUROC the QC run published, 4,028 of them on
`human_ocr_ensembl` alone, failing past 0.001. So the implementations here are
deliberately identical to that module's — the same `sklearn` calls on the same
conventions, the same 2,000 bootstrap draws stratified within class, the same
percentile interval at 2.5 and 97.5 — which is what lets the scorer be checked
against `runs/qc_baseline/published/tables/baseline_results.csv` offline, before
anything is published.

Three properties are built in here rather than added later:

**Deterministic.** Every interval takes a seed and defaults to 0. A published
number that moves when it is recomputed is not a result.

**Labelled honestly.** The interval is `95% CI (test resampling)`, never
`uncertainty`. Resampling the test set answers *how much would this move on a
different test set of this size*; seed variance answers *how much would this move
on a retrain*. The bootstrap interval is usually the narrower of the two and the
table must not imply it stands in for the other.

**Paired.** Comparing two marginal intervals for overlap is a conservative test
that misses real differences. `paired_bootstrap` resamples the same rows for both
entries and reports the interval on the difference, and it is what stops
"0.912 beats 0.908" being read as a result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# 2,000 draws, not 10,000. The interval is reported at two decimals and the
# smallest scoring split in the corpus is 212 sequences, so the draw count stops
# mattering long before 10,000. The same number `qc_baseline` used, so the two sets
# of intervals are the same kind of object.
N_BOOTSTRAP = 2000

# Fixed, and part of the published record. Changing it changes every interval.
BOOTSTRAP_SEED = 0

CI_LABEL = "95% CI (test resampling)"

# Where accuracy, F1 and MCC cut a probability. Only reachable when
# `score_scale: probability` is declared, so 0.5 is the calibrated midpoint rather
# than an arbitrary choice about a logit.
PROBABILITY_THRESHOLD = 0.5

NAN = float("nan")


@dataclass
class Interval:
    """A percentile bootstrap interval, and what it is an interval over."""

    low: float
    high: float
    label: str = CI_LABEL
    draws: int = N_BOOTSTRAP
    seed: int = BOOTSTRAP_SEED
    kind: str = "percentile"

    def as_dict(self) -> dict:
        return {
            "low": jsonable(self.low),
            "high": jsonable(self.high),
            "label": self.label,
            "draws": self.draws,
            "seed": self.seed,
            "kind": self.kind,
        }


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def auroc(labels, scores) -> float:
    """AUROC, or NaN when the split holds one class.

    Not an exception. A scoring split with one class in it is a fact about a
    dataset and belongs in the table beside the datasets that have a score, rather
    than stopping a build.
    """
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    if np.unique(labels).size < 2:
        return NAN
    return float(roc_auc_score(labels, np.asarray(scores, dtype=float)))


def auprc(labels, scores) -> float:
    """Average precision, not the trapezoidal area under the PR curve.

    The same choice `genomic-benchmarks-qc` makes, and for its reason: trapezoidal
    interpolation fills the gap between two curve points with a line no classifier
    achieves.
    """
    from sklearn.metrics import average_precision_score

    labels = np.asarray(labels)
    if np.unique(labels).size < 2:
        return NAN
    return float(average_precision_score(labels, np.asarray(scores, dtype=float)))


def accuracy(labels, probabilities, threshold: float = PROBABILITY_THRESHOLD) -> float:
    from sklearn.metrics import accuracy_score

    predicted = np.asarray(probabilities, dtype=float) >= threshold
    return float(accuracy_score(np.asarray(labels), predicted.astype(int)))


def balanced_accuracy(labels, probabilities, threshold: float = PROBABILITY_THRESHOLD) -> float:
    from sklearn.metrics import balanced_accuracy_score

    predicted = np.asarray(probabilities, dtype=float) >= threshold
    return float(balanced_accuracy_score(np.asarray(labels), predicted.astype(int)))


def f1(labels, probabilities, threshold: float = PROBABILITY_THRESHOLD) -> float:
    from sklearn.metrics import f1_score

    predicted = np.asarray(probabilities, dtype=float) >= threshold
    return float(f1_score(np.asarray(labels), predicted.astype(int), zero_division=0))


def mcc(labels, probabilities, threshold: float = PROBABILITY_THRESHOLD) -> float:
    from sklearn.metrics import matthews_corrcoef

    predicted = np.asarray(probabilities, dtype=float) >= threshold
    return float(matthews_corrcoef(np.asarray(labels), predicted.astype(int)))


def brier(labels, probabilities) -> float:
    """Mean squared error of a probability against a 0/1 label.

    Only meaningful on a probability, which is why it and the four thresholded
    metrics above are computed only when `score_scale: probability` is declared.
    On a logit it is a number that looks like a finding and is not one.
    """
    labels = np.asarray(labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    return float(np.mean((probabilities - labels) ** 2))


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def spearman(targets, predictions) -> float:
    """Rank correlation of the prediction against the continuous target."""
    from scipy.stats import spearmanr

    targets, predictions, usable = _usable(targets, predictions)
    if usable < 3:
        return NAN
    return float(spearmanr(targets, predictions).statistic)


def pearson(targets, predictions) -> float:
    """Linear correlation against the raw target."""
    targets, predictions, usable = _usable(targets, predictions)
    if usable < 3:
        return NAN
    if targets.std() == 0 or predictions.std() == 0:
        return NAN
    return float(np.corrcoef(targets, predictions)[0, 1])


def r2(targets, predictions) -> float:
    """The coefficient of determination, `1 - SS_res/SS_tot`.

    Comparable across datasets whose targets are on wildly different scales, and
    negative for a model worse than predicting the mean. That is a real outcome and
    is reported as it comes rather than clipped at zero.
    """
    targets, predictions, usable = _usable(targets, predictions)
    if usable < 2:
        return NAN
    residual = float(np.sum((targets - predictions) ** 2))
    total = float(np.sum((targets - targets.mean()) ** 2))
    return 1.0 - residual / total if total > 0 else NAN


def mse(targets, predictions) -> float:
    targets, predictions, usable = _usable(targets, predictions)
    if usable < 1:
        return NAN
    return float(np.mean((targets - predictions) ** 2))


def mae(targets, predictions) -> float:
    targets, predictions, usable = _usable(targets, predictions)
    if usable < 1:
        return NAN
    return float(np.mean(np.abs(targets - predictions)))


def rmse(targets, predictions) -> float:
    value = mse(targets, predictions)
    return math.sqrt(value) if math.isfinite(value) else NAN


# ---------------------------------------------------------------------------
# What gets computed, for which task, under which declaration
# ---------------------------------------------------------------------------

_CLASSIFICATION = {
    "auroc": auroc,
    "auprc": auprc,
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "f1": f1,
    "mcc": mcc,
    "brier": brier,
}

_REGRESSION = {
    "spearman": spearman,
    "pearson": pearson,
    "r2": r2,
    "mse": mse,
    "mae": mae,
}

FUNCTIONS = {
    "binary_classification": _CLASSIFICATION,
    "regression": _REGRESSION,
}


def compute(task: str, truth, predictions, *, score_scale: str) -> tuple[dict, dict]:
    """The secondary metrics for `task`, and the ones deliberately not computed.

    Returns `(values, skipped)`. `skipped` maps a metric name to the reason, so a
    result row records that Brier was declined rather than leaving a hole a reader
    has to guess at — and so the site can say why a column is empty for one entry
    and full for the next.

    The public metric is not in either dict. It is one number per row, it is what
    the table sorts on, and `score` carries it as `public_value`; repeating it here
    would put AUROC in two fields of every classification row and invite them to
    disagree.
    """
    from . import benchmarks

    functions = FUNCTIONS[task]
    values: dict[str, float] = {}
    skipped: dict[str, str] = {}
    for name in benchmarks.SECONDARY_METRICS[task]:
        if score_scale != "probability" and name in benchmarks.CALIBRATION_SENSITIVE:
            skipped[name] = (
                "not computed: score_scale is "
                f"{score_scale!r}, and this metric is only meaningful on a "
                "calibrated probability"
            )
            continue
        values[name] = functions[name](truth, predictions)
    return values, skipped


def public_value(task: str, truth, predictions) -> float:
    """The one metric that gets published for this task."""
    from . import benchmarks

    return FUNCTIONS[task][benchmarks.PUBLIC_METRIC[task]](truth, predictions)


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------


def draw_indices(task: str, truth, draws: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED):
    """The row indices of every bootstrap draw, as one array of shape (draws, n).

    Materialised rather than generated per metric, and this is the load-bearing
    detail for two of the four properties: the same indices are reused across the
    runs of a multi-run entry and across the two entries of a comparison, which is
    what makes the seed spread and the paired difference paired rather than merely
    both bootstrapped.

    **Drawn one row at a time rather than as one vectorised call**, which looks
    like a pessimisation and is not. It is the order `qc_baseline` consumes the
    generator in, and consuming it in that order is what makes the interval this
    returns the *same* interval that run published rather than a statistically
    equivalent one. Checked: on `GUE_v2:transcription_factor_prediction_mouse_2`
    test this reproduces `auroc_lo` 0.8277782941701368 and `auroc_hi`
    0.9011377156454492 from `baseline_results.csv` exactly, where the vectorised
    form gives 0.8246 and 0.9015. Both are honest intervals; only one of them lets
    a leaderboard row and a manuscript figure be compared without a caveat.
    """
    truth = np.asarray(truth)
    rng = np.random.default_rng(seed)
    n = truth.size
    if task == "binary_classification":
        positives = np.flatnonzero(truth == 1)
        negatives = np.flatnonzero(truth != 1)
        if positives.size == 0 or negatives.size == 0:
            return np.empty((0, n), dtype=np.int64)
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
    return np.stack([rng.choice(n, n, replace=True) for _ in range(draws)])


def bootstrap(
    task: str,
    truth,
    predictions,
    *,
    draws: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    indices=None,
) -> Interval:
    """A percentile interval for the public metric, resampling scoring-split rows.

    `predictions` may be one run's predictions or a list of several. With several,
    the statistic resampled is the mean of the per-run metric — the same statistic
    the table publishes — and every run sees the same resampled rows in a draw.
    """
    truth = np.asarray(truth)
    runs = _as_runs(predictions)
    if indices is None:
        indices = draw_indices(task, truth, draws=draws, seed=seed)
    indices = np.asarray(indices)
    if indices.size == 0:
        return Interval(NAN, NAN, draws=draws, seed=seed, kind=_kind(task))

    metric = FUNCTIONS[task]
    from . import benchmarks

    function = metric[benchmarks.PUBLIC_METRIC[task]]

    values = np.empty(len(indices))
    for draw, take in enumerate(indices):
        per_run = [function(truth[take], run[take]) for run in runs]
        values[draw] = float(np.mean(per_run))
    usable = values[np.isfinite(values)]
    if usable.size == 0:
        return Interval(NAN, NAN, draws=draws, seed=seed, kind=_kind(task))
    return Interval(
        float(np.percentile(usable, 2.5)),
        float(np.percentile(usable, 97.5)),
        draws=draws,
        seed=seed,
        kind=_kind(task),
    )


def paired_bootstrap(
    task: str,
    truth,
    predictions_a,
    predictions_b,
    *,
    draws: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """The interval on the difference `a - b`, resampling the same rows for both.

    This is the comparison the leaderboard reports and the marginal intervals are
    not. Two entries whose own intervals overlap can still differ reliably, because
    most of the width of each interval is variation in which rows are easy — shared
    variation, which cancels in the difference.

    `p_two_sided` is the bootstrap proportion of draws on the far side of zero,
    doubled: a descriptive figure, not a hypothesis test with a multiple-comparison
    correction. `crosses_zero` is what the site should render.
    """
    truth = np.asarray(truth)
    runs_a = _as_runs(predictions_a)
    runs_b = _as_runs(predictions_b)
    indices = draw_indices(task, truth, draws=draws, seed=seed)

    from . import benchmarks

    function = FUNCTIONS[task][benchmarks.PUBLIC_METRIC[task]]

    if indices.size == 0:
        return {
            "difference": NAN,
            "low": NAN,
            "high": NAN,
            "label": CI_LABEL,
            "draws": draws,
            "seed": seed,
            "kind": f"paired, {_kind(task)}",
            "crosses_zero": None,
            "p_two_sided": NAN,
        }

    differences = np.empty(len(indices))
    for draw, take in enumerate(indices):
        held = truth[take]
        a = float(np.mean([function(held, run[take]) for run in runs_a]))
        b = float(np.mean([function(held, run[take]) for run in runs_b]))
        differences[draw] = a - b
    usable = differences[np.isfinite(differences)]

    observed = float(
        np.mean([function(truth, run) for run in runs_a])
        - np.mean([function(truth, run) for run in runs_b])
    )
    if usable.size == 0:
        low = high = NAN
        p_value = NAN
        crosses = None
    else:
        low = float(np.percentile(usable, 2.5))
        high = float(np.percentile(usable, 97.5))
        tail = min(
            float(np.mean(usable <= 0)),
            float(np.mean(usable >= 0)),
        )
        p_value = min(1.0, 2 * tail)
        crosses = bool(low <= 0 <= high)
    return {
        "difference": jsonable(observed),
        "low": jsonable(low),
        "high": jsonable(high),
        "label": CI_LABEL,
        "draws": draws,
        "seed": seed,
        "kind": f"paired, {_kind(task)}",
        "crosses_zero": crosses,
        "p_two_sided": jsonable(p_value),
    }


def seed_std(values) -> float:
    """Sample standard deviation across runs, or NaN from a single run.

    Answers a different question from the bootstrap interval — how much would this
    move on a retrain, rather than on a different test set of this size — and the
    table reports both rather than letting either stand in for the other.
    """
    values = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if values.size < 2:
        return NAN
    return float(values.std(ddof=1))


# ---------------------------------------------------------------------------


def _kind(task: str) -> str:
    return "stratified by class" if task == "binary_classification" else "rows"


def _as_runs(predictions) -> list:
    """Accept one run or several, and always return a list of arrays."""
    array = np.asarray(predictions, dtype=float)
    if array.ndim == 1:
        return [array]
    return [np.asarray(run, dtype=float) for run in array]


def _usable(a, b):
    """Both arrays restricted to positions finite in both, and how many that is."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep], int(keep.sum())


def jsonable(value: float):
    """`None` for a NaN, because JSON has no NaN and `results.json` is committed.

    Public, and used by `score`: a metric that could not be computed has to reach
    `results.json` as `null` rather than as the string `NaN`, which is what
    `json.dump` writes by default and what no JSON parser reads back.
    """
    value = float(value)
    return None if not math.isfinite(value) else value
