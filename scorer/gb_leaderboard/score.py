"""`gb-leaderboard score`: a validated submission becomes one result row per scoring split.

For each Core Set scoring split, loads the truth, joins the predictions to it **on
the ID**, and computes the public metric the data package states for the dataset,
with a bootstrap interval, and the task type's secondary metrics.

**Deterministic** given the same inputs, including a fixed bootstrap seed. A
published number that moves when it is recomputed is not a result.

**Self-describing.** Every row records the scorer's version, the dataset's major
version, the `split_hash`, the data package version the submitter declared and the
build of the package that served the truth, the run count, and the route the
truth came by.

**Intervals labelled for what they are.** `95% CI (test resampling)`, never
"uncertainty". A seed standard deviation is reported separately when there is more
than one run, and neither stands in for the other.

**Paired comparison.** `--against` runs a paired bootstrap on the difference for
every scoring split, because reading two marginal intervals for overlap misses
real differences.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from . import __version__, benchmarks, metrics, truth as truth_module
from .errors import NotAvailableYet
from .predictions import PredictionFile
from .validate import ValidatedSubmission


def score_submission(
    submission: ValidatedSubmission,
    *,
    against: ValidatedSubmission | None = None,
    draws: int = metrics.N_BOOTSTRAP,
    seed: int = metrics.BOOTSTRAP_SEED,
) -> list[dict]:
    """One result row per scoring split, in table order."""
    theirs = {entry.key: entry for entry in against.entries} if against else {}
    described = _describe(submission)
    rows = []
    for entry in submission.entries:
        other = theirs.get(entry.key)
        row = {
            **described,
            **evaluate(
                entry.benchmark,
                entry.split,
                entry.runs,
                score_scale=submission.score_scale,
                against=None if other is None else other.runs,
                draws=draws,
                seed=seed,
            ),
        }
        if against is not None:
            row["comparison"]["against"] = {
                "method_name": against.document["method_name"],
                "submission_path": str(against.path),
                "runs": len(other.runs),
            }
        rows.append(row)
    return rows


def evaluate(
    benchmark: benchmarks.Benchmark,
    split: benchmarks.Split,
    runs: list[PredictionFile],
    *,
    score_scale: str,
    against: list[PredictionFile] | None = None,
    draws: int = metrics.N_BOOTSTRAP,
    seed: int = metrics.BOOTSTRAP_SEED,
) -> dict:
    """The metrics for one scoring split, and what the truth was and where it came from."""
    task = benchmark.task
    loaded = truth_module.load(benchmark, split)

    # Row order of the frozen split, so two runs of this scorer agree byte for
    # byte. Every ID is looked up; none is assumed to be at its own index.
    order = list(split.iter_ids())
    held = np.asarray(loaded.aligned(order), dtype=float)
    arrays = [_predictions_in_order(run, order) for run in runs]

    metric = benchmark.public_metric
    per_run_public = [metrics.public_value(task, held, run, metric=metric) for run in arrays]
    interval = metrics.bootstrap(task, held, arrays, metric=metric, draws=draws, seed=seed)
    # The mean over runs, which for one run is that run. The interval resamples
    # the same statistic, so the two describe the same number.
    public = float(np.mean(per_run_public))

    secondary_per_run = []
    skipped: dict[str, str] = {}
    for run in arrays:
        values, skipped = metrics.compute(
            task, held, run, score_scale=score_scale, public=metric
        )
        secondary_per_run.append(values)
    secondary = {
        name: metrics.jsonable(float(np.mean([values[name] for values in secondary_per_run])))
        for name in (secondary_per_run[0] if secondary_per_run else {})
    }

    row = {
        "benchmark_id": benchmark.benchmark_id,
        "collection": benchmark.collection,
        "dataset_name": benchmark.dataset_name,
        "task": task,
        "scoring_split": split.split,
        "public_metric": metric,
        "public_value": metrics.jsonable(public),
        "confidence_interval": interval.as_dict(),
        "runs": len(arrays),
        "per_run": [metrics.jsonable(value) for value in per_run_public],
        "seed_std": metrics.jsonable(metrics.seed_std(per_run_public)),
        "secondary": secondary,
        "secondary_not_computed": skipped,
        "dataset_major_version": split.major_version,
        "split_hash": split.split_hash,
        "split_n_rows": split.n_rows,
        "redistribution": split.redistribution,
        "truth_source": loaded.source,
        "truth_label_col": loaded.label_col,
        "truth_package": (
            truth_module.package_provenance() if loaded.source == "package" else None
        ),
    }
    if task == "binary_classification":
        row["positive_label"] = benchmark.positive_label
    if against is not None:
        theirs = [_predictions_in_order(run, order) for run in against]
        row["comparison"] = metrics.paired_bootstrap(
            task, held, arrays, theirs, metric=metric, draws=draws, seed=seed
        )
    return row


def _describe(submission: ValidatedSubmission) -> dict:
    """The fields every row of one submission shares."""
    document = submission.document
    return {
        "method_name": document["method_name"],
        "authors": document["authors"],
        "contact": document["contact"],
        "submission_type": document["submission_type"],
        "score_scale": submission.score_scale,
        "param_count": document["param_count"],
        "training_data": document["training_data"],
        "pretraining_corpus": document["pretraining_corpus"],
        "code_url": document["code_url"],
        "paper_url": document.get("paper_url"),
        "notes": document.get("notes"),
        "seeds": submission.seeds,
        "data_package_version": document["data_package_version"],
        "scorer_version": __version__,
        "scored_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "submission_path": str(submission.path),
    }


def _predictions_in_order(run, order: list[str]) -> np.ndarray:
    """One run's predictions, joined to the split's row order on the ID.

    Validation has already established that the key sets are equal, so a
    `KeyError` here means the scorer was handed something that did not pass it.
    """
    try:
        return np.asarray([run.values[identifier] for identifier in order], dtype=float)
    except KeyError as error:
        raise NotAvailableYet(
            f"{run.name}: no prediction for {error.args[0]!r}. Score only accepts a "
            f"submission that passed validate; this one did not."
        ) from None


def summarise(rows: list[dict]) -> str:
    """The result rows as a few lines each, for a terminal."""
    return "\n\n".join(_summarise_row(row) for row in rows)


def _summarise_row(row: dict) -> str:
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
        f"  dataset {row['dataset_major_version']}  split_hash {row['split_hash'][:12]}"
        f"  truth {row['truth_source']}  scorer {row['scorer_version']}"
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
