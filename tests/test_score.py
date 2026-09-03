"""`gb-leaderboard score` — step 2.5.

Uses the `local_corpus` route against a synthetic frozen split, so the whole path
from `submission.yaml` to a result row is exercised without the package and
without the 1.1 GB corpus. The route is pinned rather than left to the
environment: `truth.load()` prefers the package where it can answer, so on a
machine with the package installed these would quietly become network tests
downloading the real split — see `test_truth.py` for the same fixture and the
same reason. What is checked is the orchestration and the four
properties the plan asks for: deterministic, self-describing, honestly labelled,
and paired when two entries are compared.

The metric values themselves are checked in `test_metrics.py`. They are also
checked against numbers `qc_baseline` actually published — `auroc`
0.8666716240333135 and its interval [0.8277782941701368, 0.9011377156454492] on
`GUE_v2:transcription_factor_prediction_mouse_2` test — by
`test_reproduces_a_published_auroc` below, which needs the two runs on disk and so
skips unless they are pointed at.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, metrics, score, truth, validate
from gb_leaderboard.errors import NotAvailableYet
from tests.conftest import CLASSIFICATION, REGRESSION, a_submission, write_submission

DRAWS = 100  # enough to have an interval, few enough to keep the suite quick


def frozen_split(root: Path, benchmark_id: str, targets: list[float]) -> Path:
    """A frozen split file carrying `targets` as its label column, in row order."""
    benchmark = benchmarks.get(benchmark_id)
    split = benchmark.scoring_split()
    directory = root / benchmark.collection
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{benchmark.dataset_name}_{split.split}.csv.gz"
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["id", "row_index", "sequence", benchmark.label_col])
        for index, (identifier, target) in enumerate(zip(split.iter_ids(), targets)):
            writer.writerow([identifier, index, "ACGT", target])
    return path


def alternating_labels(n: int) -> list[float]:
    return [float(index % 2) for index in range(n)]


@pytest.fixture(autouse=True)
def local_route_only(monkeypatch):
    """Pin every test in this file to the `local_corpus` route."""
    monkeypatch.setattr(truth, "package_available", lambda: False)


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "datasets"
    n_classification = benchmarks.get(CLASSIFICATION).scoring_split().n_rows
    n_regression = benchmarks.get(REGRESSION).scoring_split().n_rows
    frozen_split(root, CLASSIFICATION, alternating_labels(n_classification))
    frozen_split(root, REGRESSION, [index / 10.0 for index in range(n_regression)])
    monkeypatch.setenv("GB_LEADERBOARD_LOCAL_CORPUS", str(root))
    return root


def a_run(benchmark_id: str, transform) -> dict[str, float]:
    split = benchmarks.get(benchmark_id).scoring_split()
    return {
        identifier: transform(index)
        for index, identifier in enumerate(split.iter_ids())
    }


def scored(tmp_path: Path, name: str, document: dict, runs: list[dict], **kwargs) -> dict:
    # `name` is the method slug; the date is added here so every test can name
    # what it is testing and none of them has to restate the directory
    # convention, which `test_validate.py` is what checks.
    directory = write_submission(tmp_path / f"2026-09-02-{name}", document, predictions=runs)
    validated = validate.load(directory)
    return score.score_submission(validated, draws=DRAWS, **kwargs)


# ---------------------------------------------------------------------------


def test_a_perfect_classifier_scores_one(tmp_path: Path, corpus: Path):
    row = scored(
        tmp_path,
        "perfect",
        a_submission(),
        [a_run(CLASSIFICATION, lambda index: float(index % 2))],
    )
    assert row["public_metric"] == "auroc"
    assert row["public_value"] == 1.0
    assert row["task"] == "binary_classification"


def test_a_coin_flip_scores_a_half(tmp_path: Path, corpus: Path):
    row = scored(
        tmp_path, "flat", a_submission(), [a_run(CLASSIFICATION, lambda index: 0.5)]
    )
    assert row["public_value"] == 0.5
    assert row["confidence_interval"]["low"] == row["confidence_interval"]["high"] == 0.5


def test_regression_publishes_spearman(tmp_path: Path, corpus: Path):
    row = scored(
        tmp_path,
        "monotone",
        a_submission(benchmark_id=REGRESSION, score_scale="unbounded"),
        [a_run(REGRESSION, lambda index: math.log1p(index))],
    )
    assert row["public_metric"] == "spearman"
    assert row["public_value"] == pytest.approx(1.0)
    assert "positive_label" not in row


def test_the_join_is_on_the_id_not_on_row_position(tmp_path: Path, corpus: Path):
    """A run written in reverse ID order must score the same.

    `row_index` is equivalent to row order today. Writing the join against the ID
    is what makes the day a split is re-sorted a loud failure rather than a quietly
    shuffled score.
    """
    forwards = a_run(CLASSIFICATION, lambda index: float(index % 2))
    backwards = dict(reversed(list(forwards.items())))
    first = scored(tmp_path, "forwards", a_submission(), [forwards])
    second = scored(tmp_path, "backwards", a_submission(), [backwards])
    assert first["public_value"] == second["public_value"] == 1.0


def test_the_row_says_everything_that_produced_it(tmp_path: Path, corpus: Path):
    row = scored(
        tmp_path,
        "described",
        a_submission(data_package_version="0.2.1", notes="a note"),
        [a_run(CLASSIFICATION, lambda index: float(index % 2))],
    )
    split = benchmarks.get(CLASSIFICATION).scoring_split()
    assert row["scorer_version"]
    assert row["dataset_version"] == "v1"
    assert row["dataset_major_version"] == "v1"
    assert row["data_package_version"] == "0.2.1"
    assert row["split_hash"] == split.split_hash
    assert row["split_n_rows"] == split.n_rows
    assert row["scoring_split"] == "test"
    assert row["runs"] == 1
    assert row["truth_source"] == "local_corpus"
    assert row["redistribution"] == "permitted"
    assert row["positive_label"] == "1"
    assert row["notes"] == "a note"
    assert row["scored_at"].endswith("+00:00")


def test_the_row_is_json_with_no_nan_in_it(tmp_path: Path, corpus: Path):
    """`results.json` is committed, so every field has to survive a round trip."""
    row = scored(
        tmp_path,
        "single-class-ish",
        a_submission(),
        [a_run(CLASSIFICATION, lambda index: 0.5)],
    )
    text = json.dumps(row, allow_nan=False)
    assert json.loads(text)["public_value"] == 0.5


def test_scoring_is_deterministic(tmp_path: Path, corpus: Path):
    run = a_run(CLASSIFICATION, lambda index: (index % 7) / 7.0)
    first = scored(tmp_path, "a", a_submission(), [run])
    second = scored(tmp_path, "b", a_submission(), [run])
    for field in ("public_value", "confidence_interval", "secondary"):
        assert first[field] == second[field]


def test_the_interval_is_recorded_with_its_seed_and_draw_count(tmp_path: Path, corpus: Path):
    row = scored(
        tmp_path, "ci", a_submission(), [a_run(CLASSIFICATION, lambda index: (index % 5) / 5.0)]
    )
    interval = row["confidence_interval"]
    assert interval["label"] == "95% CI (test resampling)"
    assert interval["seed"] == metrics.BOOTSTRAP_SEED
    assert interval["draws"] == DRAWS
    assert interval["kind"] == "stratified by class"


def test_several_runs_get_a_mean_and_a_seed_standard_deviation(tmp_path: Path, corpus: Path):
    runs = [
        a_run(CLASSIFICATION, lambda index, offset=offset: float((index + offset) % 2))
        for offset in (0, 0, 1)
    ]
    row = scored(
        tmp_path, "three", a_submission(runs=3, seeds=[0, 1, 2]), runs
    )
    assert row["runs"] == 3
    assert row["seeds"] == [0, 1, 2]
    assert row["per_run"] == [1.0, 1.0, 0.0]
    assert row["public_value"] == pytest.approx(2 / 3)
    assert row["seed_std"] == pytest.approx(0.5773502691896257)


def test_one_run_has_no_seed_standard_deviation(tmp_path: Path, corpus: Path):
    """One run is a complete submission, and the field says so rather than lying."""
    row = scored(
        tmp_path, "one", a_submission(), [a_run(CLASSIFICATION, lambda index: float(index % 2))]
    )
    assert row["runs"] == 1
    assert row["seed_std"] is None


def test_a_logit_submission_declines_the_calibration_sensitive_secondaries(
    tmp_path: Path, corpus: Path
):
    row = scored(
        tmp_path,
        "logits",
        a_submission(score_scale="unbounded"),
        [a_run(CLASSIFICATION, lambda index: -3.75 if index % 2 == 0 else 1.66)],
    )
    assert row["public_value"] == 1.0
    assert set(row["secondary"]) == {"auprc"}
    assert set(row["secondary_not_computed"]) == {
        "accuracy",
        "balanced_accuracy",
        "f1",
        "mcc",
        "brier",
    }


def test_a_probability_submission_computes_them(tmp_path: Path, corpus: Path):
    row = scored(
        tmp_path,
        "probabilities",
        a_submission(),
        [a_run(CLASSIFICATION, lambda index: 0.9 if index % 2 else 0.1)],
    )
    assert row["secondary"]["brier"] == pytest.approx(0.01)
    assert row["secondary"]["accuracy"] == 1.0
    assert row["secondary_not_computed"] == {}


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def test_a_paired_comparison_is_attached_when_asked_for(tmp_path: Path, corpus: Path):
    good = write_submission(
        tmp_path / "2026-09-02-good-method",
        a_submission(method_name="good"),
        predictions=[a_run(CLASSIFICATION, lambda index: float(index % 2))],
    )
    poor = write_submission(
        tmp_path / "2026-09-02-poor-method",
        a_submission(method_name="poor"),
        predictions=[a_run(CLASSIFICATION, lambda index: float((index + 1) % 2))],
    )
    row = score.score_submission(
        validate.load(good), against=validate.load(poor), draws=DRAWS
    )
    comparison = row["comparison"]
    assert comparison["difference"] == 1.0
    assert comparison["crosses_zero"] is False
    assert comparison["kind"] == "paired, stratified by class"
    assert comparison["against"]["method_name"] == "poor"
    assert "good" in score.summarise(row)
    assert "excludes zero" in score.summarise(row)


def test_a_comparison_across_benchmarks_is_refused(tmp_path: Path, corpus: Path):
    """A paired bootstrap resamples one set of rows, so there has to be one set."""
    mine = write_submission(
        tmp_path / "2026-09-02-mine",
        a_submission(),
        predictions=[a_run(CLASSIFICATION, lambda index: 0.5)],
    )
    theirs = write_submission(
        tmp_path / "2026-09-02-theirs",
        a_submission(benchmark_id=REGRESSION, score_scale="unbounded"),
        predictions=[a_run(REGRESSION, lambda index: float(index))],
    )
    with pytest.raises(ValueError, match="same benchmark"):
        score.score_submission(
            validate.load(mine), against=validate.load(theirs), draws=DRAWS
        )


# ---------------------------------------------------------------------------


def test_without_truth_it_raises_not_available_rather_than_invalid(
    tmp_path: Path, monkeypatch
):
    monkeypatch.delenv("GB_LEADERBOARD_LOCAL_CORPUS", raising=False)
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    validated = validate.load(directory)
    with pytest.raises(NotAvailableYet):
        score.score_submission(validated, draws=DRAWS)


def test_the_cli_scores_and_can_emit_json(tmp_path: Path, corpus: Path, capsys):
    from gb_leaderboard.cli import main

    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(),
        predictions=[a_run(CLASSIFICATION, lambda index: float(index % 2))],
    )
    assert main(["score", str(directory), "--json"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["public_value"] == 1.0

    assert main(["score", str(directory)]) == 0
    assert "95% CI (test resampling)" in capsys.readouterr().out


def test_the_cli_reports_a_missing_package_as_exit_three(tmp_path: Path, monkeypatch, capsys):
    """Not the submitter's fault, so not exit 1."""
    from gb_leaderboard.cli import main

    monkeypatch.delenv("GB_LEADERBOARD_LOCAL_CORPUS", raising=False)
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    assert main(["score", str(directory)]) == 3
    assert "genomic-benchmarks-data" in capsys.readouterr().err


# ---------------------------------------------------------------------------

QC_BASELINE_ENV = "GB_LEADERBOARD_QC_BASELINE"


@pytest.mark.skipif(
    not (os.environ.get(QC_BASELINE_ENV) and os.environ.get("GB_LEADERBOARD_LOCAL_CORPUS")),
    reason=(
        f"needs {QC_BASELINE_ENV} pointing at runs/qc_baseline/published and "
        f"GB_LEADERBOARD_LOCAL_CORPUS at the frozen corpus, neither of which is "
        f"public yet"
    ),
)
def test_reproduces_a_published_auroc():
    """The check the plan asks for: score end to end, match `baseline_results.csv`.

    Not an ingestion. The submission is assembled in a temporary directory and
    thrown away; nothing from `qc_baseline` becomes a leaderboard entry. What is
    being tested is that this scorer, on a file whose AUROC is already published,
    computes the published AUROC and the published interval — to the last decimal,
    which is only possible because the bootstrap consumes its generator in the same
    order (see `metrics.draw_indices`).
    """
    import tempfile

    published = {
        "auroc": 0.8666716240333135,
        "auroc_lo": 0.8277782941701368,
        "auroc_hi": 0.9011377156454492,
        "aupr": 0.8737723835948001,
    }
    run = Path(os.environ[QC_BASELINE_ENV])
    path = run / "predictions" / "GUE_v2__transcription_factor_prediction_mouse_2__predictions.csv"
    if not path.is_file():  # pragma: no cover - depends on the run pointed at
        pytest.skip(f"{path} is not there")

    split = benchmarks.get(CLASSIFICATION).scoring_split()
    with path.open(newline="", encoding="utf-8") as handle:
        values = {
            f"{split.id_prefix}{int(row['seq_index']):0{7}d}": float(row["score"])
            for row in csv.DictReader(handle)
            if row["split"] == split.split
        }
    assert len(values) == split.n_rows

    with tempfile.TemporaryDirectory() as workspace:
        directory = write_submission(
            Path(workspace) / "2026-08-30-qc-features",
            a_submission(
                method_name="qc single-feature classifier",
                submission_type="maintainer_baseline",
                param_count=426,
            ),
            predictions=[values],
        )
        row = score.score_submission(validate.load(directory))

    assert row["public_value"] == pytest.approx(published["auroc"], abs=1e-12)
    assert row["confidence_interval"]["low"] == pytest.approx(published["auroc_lo"], abs=1e-12)
    assert row["confidence_interval"]["high"] == pytest.approx(published["auroc_hi"], abs=1e-12)
    assert row["secondary"]["auprc"] == pytest.approx(published["aupr"], abs=1e-12)
