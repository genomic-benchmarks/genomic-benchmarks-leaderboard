"""Fixtures shared by the schema, validator, scorer and build tests.

A submission covers the whole Core Set, which is 357,228 IDs per run file. Most
tests are about the format rather than about which benchmarks are in the Core
Set, so `small_core_set` narrows it to two real Core Set benchmarks, both small:
`GUE_v2:transcription_factor_prediction_mouse_4` (1,883 test rows, binary) and
`BEACON:CRISPROnTarget` (416, regression). Real identifiers and real row counts,
so a test that passes here is a test against the corpus's actual shape.
`tests/test_submissions.py` runs the committed submissions against the real one.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import json
from pathlib import Path
from typing import Callable, Sequence

import pytest

from gb_leaderboard import benchmarks, ids, truth

CLASSIFICATION = "GUE_v2:transcription_factor_prediction_mouse_4"
REGRESSION = "BEACON:CRISPROnTarget"
SMALL_CORE_SET = (CLASSIFICATION, REGRESSION)


@pytest.fixture
def small_core_set(monkeypatch):
    """Narrow the Core Set to `SMALL_CORE_SET` for one test."""
    monkeypatch.setattr(benchmarks, "launch_set", lambda: SMALL_CORE_SET)


def ids_of(benchmark_id: str, split: str | None = None) -> list[str]:
    """Every ID of one split, in row order; the scoring split when none is named."""
    benchmark = benchmarks.get(benchmark_id)
    chosen = benchmark.scoring_split() if split is None else benchmark.splits[split]
    return list(chosen.iter_ids())


def a_run(
    value: float | Callable[[str, int], float] = 0.5,
    **per_benchmark: Callable[[int], float],
) -> dict[str, float]:
    """One run's predictions over every current Core Set scoring split.

    `value` is a constant or a function of `(benchmark_id, index)`. A keyword
    named after a benchmark's dataset overrides it there with a function of the
    index alone, so `a_run(CRISPROnTarget=float)` changes one benchmark only.
    """
    values: dict[str, float] = {}
    for benchmark, split in benchmarks.scoring_targets():
        override = per_benchmark.get(benchmark.dataset_name)
        for index, identifier in enumerate(split.iter_ids()):
            if override is not None:
                values[identifier] = override(index)
            elif callable(value):
                values[identifier] = value(benchmark.benchmark_id, index)
            else:
                values[identifier] = value
    return values


def a_submission(**overrides) -> dict:
    """A `submission.yaml` document that passes, with fields overridable."""
    document = {
        "data_package_version": "0.0.1 (e64ec00)",
        "method_name": "3-mer logistic regression",
        "authors": ["A Contributor"],
        "contact": "contributor@example.org",
        "code_url": "https://github.com/example/kmer-baseline",
        "param_count": 65,
        "training_data": "each benchmark's own train split, unmodified",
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
    omitted, one run of `a_run()` is written: a valid file and a useless model.
    """
    document = a_submission() if document is None else document
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "submission.yaml").write_text(_as_yaml(document), encoding="utf-8")

    if predictions is None:
        predictions = [a_run()]

    run_dir = directory / "predictions"
    run_dir.mkdir(exist_ok=True)
    for run, mapping in enumerate(predictions):
        write_run(run_dir / f"run_{run}.csv.gz", mapping, extra_columns=extra_columns)
    return directory


def write_run(path: Path, mapping: dict[str, float], *, extra_columns: bool = False) -> None:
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


def _as_yaml(document: dict) -> str:
    """Serialise without importing yaml, so a fixture cannot mask a parse bug.

    JSON is a subset of YAML 1.2, which is what `yaml.safe_load` implements.
    `tests/test_validate.py` covers block-style YAML separately.
    """
    return json.dumps(document, indent=2) + "\n"


def write_frozen_split(
    root: Path,
    benchmark_id: str,
    labels: Sequence[object] | None = None,
    *,
    split: str | None = None,
    n_rows: int | None = None,
    identifiers: Sequence[str] | None = None,
    id_column: bool = True,
    label_col: str | None = None,
    sequence: Callable[[int], str] = lambda index: f"ACGT{index}",
) -> str:
    """A synthetic frozen split in the local-corpus layout. Returns its `split_hash`.

    Sequences are synthetic, so the hash is not the pinned one; `adopt_split_hash`
    pins it for a test that wants the split to load.
    """
    benchmark = benchmarks.get(benchmark_id)
    chosen = benchmark.scoring_split(split)
    n_rows = chosen.n_rows if n_rows is None else n_rows
    identifiers = list(chosen.iter_ids())[:n_rows] if identifiers is None else list(identifiers)
    labels = [index % 2 for index in range(n_rows)] if labels is None else list(labels)
    label_col = benchmark.label_col if label_col is None else label_col

    directory = root / benchmark.collection
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{benchmark.dataset_name}_{chosen.split}.csv.gz"
    sequences = [[sequence(index) for _ in benchmark.seq_col] for index in range(n_rows)]
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow((["id"] if id_column else []) + ["row_index", *benchmark.seq_col, label_col])
        for index in range(n_rows):
            writer.writerow(
                ([identifiers[index]] if id_column else [])
                + [index, *sequences[index], labels[index]]
            )
    return ids.split_hash(sequences)


def adopt_split_hash(monkeypatch, benchmark_id: str, split_hash: str, split: str | None = None) -> None:
    """Pin `split_hash` for one split of the registry, for the length of a test."""
    benchmark = benchmarks.get(benchmark_id)
    chosen = benchmark.scoring_split(split)
    monkeypatch.setitem(
        benchmark.splits, chosen.split, dataclasses.replace(chosen, split_hash=split_hash)
    )


@pytest.fixture
def synthetic_corpus(tmp_path: Path, monkeypatch, small_core_set) -> Path:
    """The small Core Set's scoring splits as a local corpus, scored by that route only.

    Labels alternate 0/1 on the classification benchmark and are `index / 10` on
    the regression one, so a prediction of the label itself scores 1.
    """
    monkeypatch.setattr(truth, "package_available", lambda: False)
    root = tmp_path / "datasets"
    for benchmark, split in benchmarks.scoring_targets():
        if benchmark.task == "binary_classification":
            labels = [index % 2 for index in range(split.n_rows)]
        else:
            labels = [index / 10 for index in range(split.n_rows)]
        split_hash = write_frozen_split(root, benchmark.benchmark_id, labels, split=split.split)
        adopt_split_hash(monkeypatch, benchmark.benchmark_id, split_hash, split.split)
    monkeypatch.setenv(truth.LOCAL_CORPUS_ENV, str(root))
    return root


@pytest.fixture
def submission(tmp_path: Path, small_core_set) -> Path:
    """A valid single-run submission on disk, against the small Core Set."""
    return write_submission(tmp_path / "2026-09-02-kmer-logreg")
