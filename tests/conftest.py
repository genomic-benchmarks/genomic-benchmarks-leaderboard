"""Fixtures shared by the schema, validator and scorer tests.

Two benchmarks, both from the launch set and both deliberately small:
`GUE_v2:transcription_factor_prediction_mouse_2` (328 test rows, binary) and
`BEACON:CRISPROnTarget` (416, regression). Real identifiers and real row counts —
the ID sets come out of the pinned snapshot — so a test that passes here is a test
against the corpus's actual shape rather than against a toy.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks

CLASSIFICATION = "GUE_v2:transcription_factor_prediction_mouse_2"
REGRESSION = "BEACON:CRISPROnTarget"


def a_submission(**overrides) -> dict:
    """A `submission.yaml` document that passes, with fields overridable.

    Written as a function rather than a fixture so a test can ask for two.
    """
    document = {
        "benchmark_id": CLASSIFICATION,
        "dataset_version": "v1",
        "data_package_version": "0.1.0",
        "method_name": "3-mer logistic regression",
        "authors": ["A Contributor"],
        "contact": "contributor@example.org",
        "code_url": "https://github.com/example/kmer-baseline",
        "param_count": 65,
        "training_data": "the benchmark's own train split, unmodified",
        "pretraining_corpus": "none",
        "submission_type": "community",
        "score_scale": "probability",
        "runs": 1,
    }
    document.update(overrides)
    return {key: value for key, value in document.items() if value is not _ABSENT}


class _Absent:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<absent>"


_ABSENT = _Absent()
ABSENT = _ABSENT
"""Sentinel for `a_submission(field=ABSENT)`, meaning leave the key out."""


def write_submission(
    directory: Path,
    document: dict | None = None,
    predictions: list[dict[str, float]] | None = None,
    *,
    extra_columns: bool = False,
) -> Path:
    """Materialise a submission directory and return it.

    `predictions` is a list of `{id: prediction}` mappings, one per run. When it is
    omitted the scoring split's full ID set is written with a constant prediction,
    which is a valid file and a useless model — exactly what a format test wants.
    """
    document = a_submission() if document is None else document
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "submission.yaml").write_text(
        _as_yaml(document), encoding="utf-8"
    )

    if predictions is None:
        benchmark = benchmarks.get(document["benchmark_id"])
        split = benchmark.scoring_split(document.get("scoring_split"))
        predictions = [{identifier: 0.5 for identifier in split.iter_ids()}]

    run_dir = directory / "predictions"
    run_dir.mkdir(exist_ok=True)
    for run, mapping in enumerate(predictions):
        path = run_dir / f"run_{run}.csv.gz"
        with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
            columns = ["id", "prediction"]
            if extra_columns:
                columns += ["split", "seq_index", "label"]
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            for identifier, value in mapping.items():
                row = [identifier, value]
                if extra_columns:
                    row += ["test", identifier.rsplit(":", 1)[1], 0]
                writer.writerow(row)
    return directory


def _as_yaml(document: dict) -> str:
    """Serialise without importing yaml, so a fixture cannot mask a parse bug.

    JSON is a subset of YAML 1.2, which is what `yaml.safe_load` implements, so a
    JSON document is a valid `submission.yaml`. Real submissions are written by
    hand in block style; `tests/test_validate.py` covers that separately.
    """
    return json.dumps(document, indent=2) + "\n"


@pytest.fixture
def submission(tmp_path: Path) -> Path:
    """A valid single-run classification submission on disk."""
    return write_submission(tmp_path / "2026-09-02-kmer-logreg")
