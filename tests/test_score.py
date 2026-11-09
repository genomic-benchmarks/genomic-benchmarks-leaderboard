"""`gb-leaderboard score`: one row per Core Set scoring split.

Scores through the `local_corpus` route against `synthetic_corpus`, so the whole
path from `submission.yaml` to result rows runs without the package and without
the corpus. What is checked is the orchestration and the four properties the
scorer promises: deterministic, self-describing, honestly labelled, and paired
when two entries are compared. The metric arithmetic is `test_metrics.py`'s.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, metrics, score, validate
from gb_leaderboard.errors import NotAvailableYet
from tests.conftest import CLASSIFICATION, REGRESSION, a_run, a_submission, write_submission

pytestmark = pytest.mark.usefixtures("small_core_set")

DRAWS = 100  # enough to have an interval, few enough to keep the suite quick

_CLASSIFIER = benchmarks.get(CLASSIFICATION).dataset_name
_REGRESSOR = benchmarks.get(REGRESSION).dataset_name


def run(classification=lambda index: float(index % 2), regression=lambda index: index / 10):
    """One run over the small Core Set; by default it predicts every label exactly."""
    return a_run(**{_CLASSIFIER: classification, _REGRESSOR: regression})


def scored(tmp_path: Path, name: str, document: dict, runs: list[dict], **kwargs) -> dict[str, dict]:
    """Score a submission and return its rows keyed by benchmark ID."""
    directory = write_submission(tmp_path / f"2026-09-02-{name}", document, predictions=runs)
    rows = score.score_submission(validate.load(directory), draws=DRAWS, **kwargs)
    return {row["benchmark_id"]: row for row in rows}


# ---------------------------------------------------------------------------


def test_one_row_per_scoring_split_in_table_order(tmp_path: Path, synthetic_corpus: Path):
    directory = write_submission(tmp_path / "2026-09-02-rows", predictions=[run()])
    rows = score.score_submission(validate.load(directory), draws=DRAWS)
    assert [(row["benchmark_id"], row["scoring_split"]) for row in rows] == [
        (CLASSIFICATION, "test"),
        (REGRESSION, "test"),
    ]


def test_a_perfect_classifier_scores_one(tmp_path: Path, synthetic_corpus: Path):
    row = scored(tmp_path, "perfect", a_submission(), [run()])[CLASSIFICATION]
    assert row["public_metric"] == "auprc"
    assert row["public_value"] == 1.0
    assert row["task"] == "binary_classification"


def test_a_coin_flip_scores_the_no_information_value(tmp_path: Path, synthetic_corpus: Path):
    """Average precision at the positive class's share of the split, AUROC at a half.

    The draws are stratified by class, so every draw holds that share and the
    interval has no width.
    """
    row = scored(tmp_path, "flat", a_submission(), [run(classification=lambda index: 0.5)])[CLASSIFICATION]
    n_rows = benchmarks.get(CLASSIFICATION).scoring_split().n_rows
    share = sum(index % 2 for index in range(n_rows)) / n_rows
    assert row["public_value"] == pytest.approx(share)
    assert row["confidence_interval"]["low"] == pytest.approx(share)
    assert row["confidence_interval"]["high"] == pytest.approx(share)
    assert row["secondary"]["auroc"] == 0.5


def test_regression_publishes_spearman(tmp_path: Path, synthetic_corpus: Path):
    row = scored(
        tmp_path,
        "monotone",
        a_submission(score_scale="unbounded"),
        [run(regression=lambda index: math.log1p(index))],
    )[REGRESSION]
    assert row["public_metric"] == "spearman"
    assert row["public_value"] == pytest.approx(1.0)
    assert "positive_label" not in row


def test_the_join_is_on_the_id_not_on_row_position(tmp_path: Path, synthetic_corpus: Path):
    """A run written in reverse ID order must score the same."""
    forwards = run()
    backwards = dict(reversed(list(forwards.items())))
    first = scored(tmp_path, "forwards", a_submission(), [forwards])
    second = scored(tmp_path, "backwards", a_submission(), [backwards])
    for benchmark_id in (CLASSIFICATION, REGRESSION):
        assert first[benchmark_id]["public_value"] == second[benchmark_id]["public_value"]


def test_the_row_says_everything_that_produced_it(tmp_path: Path, synthetic_corpus: Path):
    row = scored(
        tmp_path,
        "described",
        a_submission(data_package_version="0.2.1", notes="a note"),
        [run()],
    )[CLASSIFICATION]
    split = benchmarks.get(CLASSIFICATION).scoring_split()
    assert row["scorer_version"]
    assert row["dataset_major_version"] == "v1"
    assert row["data_package_version"] == "0.2.1"
    assert row["split_hash"] == split.split_hash
    assert row["split_n_rows"] == split.n_rows
    assert row["scoring_split"] == "test"
    assert row["runs"] == 1
    assert row["truth_source"] == "local_corpus"
    assert row["truth_package"] is None
    assert row["redistribution"] == "permitted"
    assert row["positive_label"] == "1"
    assert row["notes"] == "a note"
    assert row["scored_at"].endswith("+00:00")


def test_the_rows_are_json_with_no_nan_in_them(tmp_path: Path, synthetic_corpus: Path):
    """`results.json` is committed, so every field has to survive a round trip."""
    rows = scored(tmp_path, "flat", a_submission(), [run(classification=lambda index: 0.5)])
    text = json.dumps(list(rows.values()), allow_nan=False)
    assert json.loads(text) == list(rows.values())


def test_scoring_is_deterministic(tmp_path: Path, synthetic_corpus: Path):
    runs = [run(classification=lambda index: (index % 7) / 7.0)]
    first = scored(tmp_path, "a", a_submission(), runs)
    second = scored(tmp_path, "b", a_submission(), runs)
    for benchmark_id in (CLASSIFICATION, REGRESSION):
        for field in ("public_value", "confidence_interval", "secondary"):
            assert first[benchmark_id][field] == second[benchmark_id][field]


def test_the_interval_is_recorded_with_its_seed_and_draw_count(tmp_path: Path, synthetic_corpus: Path):
    row = scored(
        tmp_path, "ci", a_submission(), [run(classification=lambda index: (index % 5) / 5.0)]
    )[CLASSIFICATION]
    interval = row["confidence_interval"]
    assert interval["label"] == "95% CI (test resampling)"
    assert interval["seed"] == metrics.BOOTSTRAP_SEED
    assert interval["draws"] == DRAWS
    assert interval["kind"] == "stratified by class"


def test_several_runs_get_a_mean_and_a_seed_standard_deviation(tmp_path: Path, synthetic_corpus: Path):
    runs = [
        run(classification=lambda index, offset=offset: float((index + offset) % 2))
        for offset in (0, 0, 1)
    ]
    row = scored(tmp_path, "three", a_submission(runs=3, seeds=[0, 1, 2]), runs)[CLASSIFICATION]
    assert row["runs"] == 3
    assert row["seeds"] == [0, 1, 2]
    assert row["per_run"][:2] == [1.0, 1.0]
    assert row["per_run"][2] < 1.0
    assert row["public_value"] == pytest.approx(statistics.mean(row["per_run"]))
    assert row["seed_std"] == pytest.approx(statistics.stdev(row["per_run"]))


def test_one_run_has_no_seed_standard_deviation(tmp_path: Path, synthetic_corpus: Path):
    row = scored(tmp_path, "one", a_submission(), [run()])[CLASSIFICATION]
    assert row["runs"] == 1
    assert row["seed_std"] is None


def test_a_logit_submission_declines_the_calibration_sensitive_secondaries(
    tmp_path: Path, synthetic_corpus: Path
):
    row = scored(
        tmp_path,
        "logits",
        a_submission(score_scale="unbounded"),
        [run(classification=lambda index: -3.75 if index % 2 == 0 else 1.66)],
    )[CLASSIFICATION]
    assert row["public_value"] == 1.0
    assert set(row["secondary"]) == {"auroc"}
    assert set(row["secondary_not_computed"]) == {
        "accuracy",
        "balanced_accuracy",
        "f1",
        "mcc",
        "brier",
    }


def test_a_probability_submission_computes_them(tmp_path: Path, synthetic_corpus: Path):
    row = scored(
        tmp_path,
        "probabilities",
        a_submission(),
        [run(classification=lambda index: 0.9 if index % 2 else 0.1)],
    )[CLASSIFICATION]
    assert row["secondary"]["brier"] == pytest.approx(0.01)
    assert row["secondary"]["accuracy"] == 1.0
    assert row["secondary_not_computed"] == {}


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def test_a_paired_comparison_is_attached_to_every_row(tmp_path: Path, synthetic_corpus: Path):
    good = write_submission(
        tmp_path / "2026-09-02-good-method",
        a_submission(method_name="good"),
        predictions=[run()],
    )
    poor = write_submission(
        tmp_path / "2026-09-02-poor-method",
        a_submission(method_name="poor"),
        predictions=[
            run(
                classification=lambda index: float((index + 1) % 2),
                regression=lambda index: -index / 10,
            )
        ],
    )
    rows = score.score_submission(validate.load(good), against=validate.load(poor), draws=DRAWS)
    by_benchmark = {row["benchmark_id"]: row for row in rows}

    n_rows = benchmarks.get(CLASSIFICATION).scoring_split().n_rows
    poor_value = metrics.auprc(
        [index % 2 for index in range(n_rows)], [(index + 1) % 2 for index in range(n_rows)]
    )
    classification = by_benchmark[CLASSIFICATION]["comparison"]
    assert classification["difference"] == pytest.approx(1.0 - poor_value)
    assert classification["crosses_zero"] is False
    assert classification["kind"] == "paired, stratified by class"
    assert classification["against"]["method_name"] == "poor"

    regression = by_benchmark[REGRESSION]["comparison"]
    assert regression["difference"] == pytest.approx(2.0)

    summary = score.summarise(rows)
    assert "good" in summary
    assert "excludes zero" in summary


# ---------------------------------------------------------------------------


def test_without_truth_it_raises_not_available_rather_than_invalid(
    tmp_path: Path, monkeypatch
):
    from gb_leaderboard import truth

    monkeypatch.setattr(truth, "package_available", lambda: False)
    monkeypatch.delenv("GB_LEADERBOARD_LOCAL_CORPUS", raising=False)
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    with pytest.raises(NotAvailableYet):
        score.score_submission(validate.load(directory), draws=DRAWS)


def test_the_cli_scores_and_can_emit_json(tmp_path: Path, synthetic_corpus: Path, capsys):
    from gb_leaderboard.cli import main

    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run()])
    assert main(["score", str(directory), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["benchmark_id"] for row in rows] == [CLASSIFICATION, REGRESSION]
    assert rows[0]["public_value"] == 1.0

    assert main(["score", str(directory)]) == 0
    assert "95% CI (test resampling)" in capsys.readouterr().out


def test_the_cli_reports_a_missing_package_as_exit_three(tmp_path: Path, monkeypatch, capsys):
    """Not the submitter's fault, so not exit 1."""
    from gb_leaderboard import truth
    from gb_leaderboard.cli import main

    monkeypatch.setattr(truth, "package_available", lambda: False)
    monkeypatch.delenv("GB_LEADERBOARD_LOCAL_CORPUS", raising=False)
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    assert main(["score", str(directory)]) == 3
    assert "genomic-benchmarks-data" in capsys.readouterr().err

