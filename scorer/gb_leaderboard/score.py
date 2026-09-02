"""`gb-leaderboard score` — step 2.5.

Takes a submission that has already passed 2.4, resolves the benchmark at an
explicit version and scoring split, joins the predictions to the truth **on the
ID**, and computes the public and secondary metrics for the declared task type with
a bootstrap interval on the published one.

Four properties, built in now rather than retrofitted:

**Deterministic** given the same inputs, including a fixed bootstrap seed. A
published number that moves when it is recomputed is not a result.

**Self-describing.** Every row records the scorer's own version, the dataset
version, the data package version, the `split_hash`, the scoring split, the run
count, and where the truth came from. The `manifest.json` written beside every
prediction file in `GenBench2_paper` is the model: a number that cannot say what
produced it is not reproducible.

**Intervals labelled for what they are.** `95% CI (test resampling)`, never
"uncertainty". A seed standard deviation is reported separately when there is more
than one run, and neither stands in for the other.

**Paired comparison.** `--against` runs a paired bootstrap on the difference.
Reading two marginal intervals for overlap is a conservative test that misses real
differences, and it is what stops "0.912 beats 0.908" being read as a result.

The join is written against the ID column even though `row_index` is equivalent
today, so that the day a split is re-sorted the scorer fails loudly instead of
quietly scoring shuffled rows.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from . import __version__, metrics, truth as truth_module
from .errors import NotAvailableYet
from .validate import ValidatedSubmission


def score_submission(
    submission: ValidatedSubmission,
    *,
    against: ValidatedSubmission | None = None,
    draws: int = metrics.N_BOOTSTRAP,
    seed: int = metrics.BOOTSTRAP_SEED,
) -> dict:
    """One result row, ready to be appended to `results/results.json`."""
    benchmark = submission.benchmark
    split = submission.split
    task = benchmark.task

    loaded = truth_module.load(benchmark, split)

    # Row order of the frozen split, so the arrays are in the corpus's own order
    # and two runs of this scorer agree byte for byte. Every ID is looked up; none
    # is assumed to be at its own index.
    order = list(split.iter_ids())
    held = np.asarray(loaded.aligned(order), dtype=float)
    runs = [_predictions_in_order(run, order) for run in submission.runs]

    per_run_public = [metrics.public_value(task, held, run) for run in runs]
    indices = metrics.draw_indices(task, held, draws=draws, seed=seed)
    interval = metrics.bootstrap(
        task, held, runs, draws=draws, seed=seed, indices=indices
    )

    # The published value is the mean over runs, which for a single run is that
    # run. The interval resamples the same statistic, so the two are about the
    # same number rather than about two nearby ones.
    public = float(np.mean(per_run_public))

    secondary_per_run = []
    skipped: dict[str, str] = {}
    for run in runs:
        values, skipped = metrics.compute(
            task, held, run, score_scale=submission.score_scale
        )
        secondary_per_run.append(values)
    secondary = {
        name: metrics.jsonable(float(np.mean([values[name] for values in secondary_per_run])))
        for name in (secondary_per_run[0] if secondary_per_run else {})
    }

    document = submission.document
    row = {
        "benchmark_id": benchmark.benchmark_id,
        "collection": benchmark.collection,
        "dataset_name": benchmark.dataset_name,
        "task": task,
        "scoring_split": split.split,
        "method_name": document["method_name"],
        "authors": document["authors"],
        "submission_type": document["submission_type"],
        "score_scale": submission.score_scale,
        "param_count": document["param_count"],
        "training_data": document["training_data"],
        "pretraining_corpus": document["pretraining_corpus"],
        "code_url": document["code_url"],
        "paper_url": document.get("paper_url"),
        "notes": document.get("notes"),
        "contact": document["contact"],
        "public_metric": benchmark.public_metric,
        "public_value": metrics.jsonable(public),
        "confidence_interval": interval.as_dict(),
        "runs": len(runs),
        "seeds": submission.seeds,
        "per_run": [metrics.jsonable(value) for value in per_run_public],
        "seed_std": metrics.jsonable(metrics.seed_std(per_run_public)),
        "secondary": secondary,
        "secondary_not_computed": skipped,
        # --- what produced this row -------------------------------------------
        "dataset_version": document["dataset_version"],
        "dataset_major_version": split.major_version,
        "data_package_version": document["data_package_version"],
        "split_hash": split.split_hash,
        "split_n_rows": split.n_rows,
        "redistribution": split.redistribution,
        "scorer_version": __version__,
        "truth_source": loaded.source,
        "truth_label_col": loaded.label_col,
        "scored_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "submission_path": str(submission.path),
    }
    if task == "binary_classification":
        row["positive_label"] = benchmark.positive_label

    if against is not None:
        row["comparison"] = _compare(submission, against, held, order, draws, seed)
    return row


def _compare(
    submission: ValidatedSubmission,
    against: ValidatedSubmission,
    held: np.ndarray,
    order: list[str],
    draws: int,
    seed: int,
) -> dict:
    """A paired bootstrap against a second entry on the same rows."""
    if against.benchmark_id != submission.benchmark_id:
        raise ValueError(
            f"cannot compare {submission.benchmark_id} with {against.benchmark_id}: "
            f"a paired bootstrap resamples one set of rows, so the two entries have "
            f"to be on the same benchmark."
        )
    if against.scoring_split != submission.scoring_split:
        raise ValueError(
            f"cannot compare across scoring splits "
            f"({submission.scoring_split} and {against.scoring_split}): the paired "
            f"bootstrap resamples one set of rows."
        )
    mine = [_predictions_in_order(run, order) for run in submission.runs]
    theirs = [_predictions_in_order(run, order) for run in against.runs]
    result = metrics.paired_bootstrap(
        submission.benchmark.task, held, mine, theirs, draws=draws, seed=seed
    )
    result["against"] = {
        "method_name": against.document["method_name"],
        "submission_path": str(against.path),
        "runs": len(against.runs),
    }
    return result


def _predictions_in_order(run, order: list[str]) -> np.ndarray:
    """One run's predictions, joined to the split's row order on the ID.

    2.4 has already established that the key sets are equal, so a `KeyError` here
    means the scorer was handed something that did not pass validation — which is
    why the message says that rather than naming the missing ID.
    """
    try:
        return np.asarray([run.values[identifier] for identifier in order], dtype=float)
    except KeyError as error:
        raise NotAvailableYet(
            f"{run.name}: no prediction for {error.args[0]!r}. Score only accepts a "
            f"submission that passed validate; this one did not."
        ) from None


def summarise(row: dict) -> str:
    """The result row as a few lines a human reads in a terminal."""
    interval = row["confidence_interval"]
    lines = [
        f"{row['benchmark_id']} [{row['scoring_split']}]  {row['method_name']}",
        f"  {row['public_metric']} {_number(row['public_value'])}"
        f"  {interval['label']} [{_number(interval['low'])}, {_number(interval['high'])}]",
        f"  runs {row['runs']}"
        + (f"   seed sd {_number(row['seed_std'])}" if row["runs"] > 1 else ""),
    ]
    if row["secondary"]:
        rendered = "  ".join(
            f"{name} {_number(value)}" for name, value in sorted(row["secondary"].items())
        )
        lines.append(f"  {rendered}")
    for name, reason in sorted(row["secondary_not_computed"].items()):
        lines.append(f"  {name}: {reason}")
    lines.append(
        f"  dataset {row['dataset_version']}  package {row['data_package_version']}"
        f"  split_hash {row['split_hash'][:12]}  truth {row['truth_source']}"
        f"  scorer {row['scorer_version']}"
    )
    comparison = row.get("comparison")
    if comparison:
        verdict = (
            "the interval on the difference crosses zero"
            if comparison["crosses_zero"]
            else "the interval on the difference excludes zero"
        )
        lines.append(
            f"  vs {comparison['against']['method_name']}: "
            f"{_number(comparison['difference'])} "
            f"[{_number(comparison['low'])}, {_number(comparison['high'])}] "
            f"({comparison['kind']}) — {verdict}"
        )
    return "\n".join(lines)


def _number(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"
