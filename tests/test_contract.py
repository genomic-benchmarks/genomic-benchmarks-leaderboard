"""What this repository pinned, against what `genomic-benchmarks-data` states and serves.

Every other test runs offline against the pins, which is what makes the validator
usable on a pull request. That is also the weakness: a pin is a copy, and a copy
is only as good as the thing that fails when it stops being true. This file is
that thing, and the only place the package is called during a test run.

Three kinds of check. The metadata ones compare the pins with what the package
states and need no download. `test_every_core_set_scoring_split_is_served_as_pinned`
loads each Core Set scoring split through the package -- about 80 MB, cached after
the first run -- and holds the served rows to the pin's row count, `split_hash`
and IDs, which is the check that the corpus behind the metadata is the frozen one.
The QC ones fetch the published QC results the tables are headed by, from the
Zenodo record the package names, and render the committed tables from them.

Skipped when the package cannot answer a call. A skip here is not a pass, which is
why the `contract` job in `ci.yml` runs the three `scripts/regenerate_*.py --check`
first: they exit non-zero rather than skip.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, cli, qc, truth
from gb_leaderboard.errors import NotAvailableYet

REPO = Path(__file__).resolve().parents[1]

needs_package = pytest.mark.skipif(
    not truth.package_available(),
    reason=(
        "genomic-benchmarks-data cannot answer a call. Install it with "
        "`pip install -e .[data]` to run the contract test."
    ),
)


@needs_package
def test_the_pinned_core_set_is_the_package_s_core_set():
    """`data/core_set.csv` against the package's `core_set` flags, as sets."""
    drift = benchmarks.core_set_drift(truth.core_set())
    assert drift is None, f"data/core_set.csv has drifted from the package: {drift}"


@needs_package
def test_the_pinned_dataset_info_is_still_the_package_s_dataset_info():
    """The largest copy: 93 benchmarks times ten fields.

    `data/dataset_info_snapshot.csv` is what `registry()` reads, so these fields
    decide which metric is public for a benchmark, which column holds its label,
    which class a prediction is the score for, which splits are scored and which
    metric they publish.

    Reported all at once rather than one assertion per benchmark. A field that
    was renamed upstream moves on many rows at the same time, and reading that as
    one line is the difference between "the package renamed `task_type`" and 93
    failures that each look like their own problem.
    """
    wrong = []
    for benchmark in benchmarks.registry().values():
        info, route = truth.dataset_info(benchmark.collection, benchmark.dataset_name)
        assert route == "package", (
            f"{benchmark.benchmark_id}: truth.dataset_info() answered from the "
            f"{route}, so this test would be comparing the pin against itself."
        )
        pinned = {
            "task_type": benchmark.task_type_raw,
            "task_category": benchmark.task_category,
            "molecular_level": benchmark.molecular_level,
            "species": benchmark.species,
            "seq_col": tuple(benchmark.seq_col),
            "label_col": benchmark.label_col,
            "label_categories": benchmark.label_categories,
            "positive_label": benchmark.stated_positive_label,
            "scoring_splits": benchmark.scoring_splits,
            "scoring_metric": benchmark.stated_scoring_metric,
        }
        for field, ours in pinned.items():
            theirs = info.get(field)
            if field in ("seq_col", "scoring_splits"):
                theirs = tuple(theirs or ())
            if ours != theirs:
                wrong.append(
                    f"{benchmark.benchmark_id}.{field}: pinned {ours!r}, "
                    f"package says {theirs!r}"
                )

    assert not wrong, (
        f"data/dataset_info_snapshot.csv has drifted from gbd.get_dataset_info() "
        f"on {len(wrong)} fields:\n  " + "\n  ".join(wrong[:20]) + (
            f"\n  ... and {len(wrong) - 20} more" if len(wrong) > 20 else ""
        ) + "\nThe snapshot is a copy of the package and the package wins."
    )


@needs_package
def test_the_metadata_schema_version_is_one_the_leaderboard_understands():
    """`schemas/spec_schema_version.json` is a pin in the same sense.

    The point is the failure message: "metadata schema moved from 1.0 to 1.1"
    rather than a `KeyError` three calls deep in whatever read the field that went
    away.
    """
    pin = json.loads(
        (REPO / "schemas" / "spec_schema_version.json").read_text(encoding="utf-8")
    )
    stated = truth.metadata_schema_versions()
    assert stated <= set(pin["supported"]), (
        f"the package's collections declare metadata schema {sorted(stated)} and "
        f"this repository understands {pin['supported']}. Read what moved before "
        f"widening the pin."
    )


@needs_package
def test_the_package_build_is_recordable():
    """Every package-scored row records which build served its truth."""
    provenance = truth.package_provenance()
    assert provenance is not None
    assert provenance["version"] == truth.package_version()


def test_the_core_set_call_refuses_rather_than_returns_nothing():
    """With no package, asking for the Core Set is an error and not an empty set,
    so the drift check can be trusted to have compared against something."""
    if truth.package_available():
        assert truth.core_set()
        return
    with pytest.raises(NotAvailableYet, match="core_set"):
        truth.core_set()


@needs_package
def test_the_pinned_frozen_splits_are_still_the_package_s_frozen_splits():
    """All 234 splits, on the columns the package's metadata states."""
    drift = benchmarks.frozen_splits_drift(truth.frozen_splits())
    assert drift is None, (
        f"data/frozen_splits.csv has drifted from the package: {drift} Run "
        f"scripts/regenerate_frozen_splits.py and read the diff."
    )


@needs_package
@pytest.mark.parametrize(
    "benchmark, split",
    benchmarks.scoring_targets(),
    ids=lambda value: getattr(value, "benchmark_id", None) or getattr(value, "split", None),
)
def test_every_core_set_scoring_split_is_served_as_pinned(benchmark, split):
    """The rows the package serves are the frozen rows.

    `truth.load()` refuses on a row count, `split_hash` or ID set that disagrees
    with the pin, so a load that returns is the assertion. The IDs it checks are
    `gb_leaderboard.ids`', so this is also where the leaderboard's implementation
    of the ID scheme is held to the package's.
    """
    loaded = truth.load(benchmark, split)
    assert loaded.source == "package"
    assert len(loaded.values) == split.n_rows


@needs_package
def test_every_core_set_scoring_split_has_qc_results():
    """The line above every table, from the published QC results."""
    panels, record = qc.published()
    assert record
    missing = [
        f"{benchmark.benchmark_id} [{split.split}]"
        for benchmark, split in benchmarks.scoring_targets()
        if (benchmark.benchmark_id, split.split) not in panels
    ]
    assert not missing, f"the QC record {record} has no results for {missing}"


@needs_package
def test_a_core_set_split_without_a_probe_auroc_is_the_corpus_s_state():
    """So the renderer's branch for it is not dead code."""
    panels, _ = qc.published()
    without = [
        benchmark.benchmark_id
        for benchmark, split in benchmarks.scoring_targets()
        if panels[(benchmark.benchmark_id, split.split)].strongest_probe() is None
    ]
    assert without


@needs_package
def test_the_committed_tables_are_what_results_json_renders():
    """The `render --check` gate CI runs, as a test, so a local suite catches it too."""
    assert cli.main(["render", "--check"]) == 0
