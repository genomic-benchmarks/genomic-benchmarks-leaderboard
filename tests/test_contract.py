"""Step 2.6: what this repository pinned, against what the package now states.

Every other test here runs offline against the pins, which is what makes the
validator usable on a pull request. That is also the weakness: a pin is a copy,
and a copy is only as good as the thing that fails when it stops being true.
This file is that thing. It is the only place `genomic-benchmarks-data` is
called during a test run, and it asserts nothing about the corpus itself -- only
that our copy of the corpus's answers is still the corpus's answers.

Skipped when the package cannot answer a call, because it is an optional
dependency and not on PyPI. A skip here is not a pass: `python -m pytest` on a
machine without it proves nothing about drift, which is why
`scripts/regenerate_core_set.py --check` exists as the same comparison with an
exit code, for whatever runs it with the package installed.

Not covered: whether the corpus behind the metadata is fetchable. Nothing here
calls `load_dataset()`, so a green run says the answers still agree and says
nothing about the bytes -- see `DATA_PACKAGE.md` for where that stands.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, truth
from gb_leaderboard.errors import NotAvailableYet

REPO = Path(__file__).resolve().parents[1]

needs_package = pytest.mark.skipif(
    not truth.package_available(),
    reason=(
        "genomic-benchmarks-data cannot answer a call. It is optional and not on "
        "PyPI; install it from a checkout of "
        "genomic-benchmarks-data/genomic-benchmarks-data/ to run the contract "
        "test."
    ),
)


@needs_package
def test_the_pinned_core_set_is_still_the_package_s_core_set():
    """The one assertion the Core Set pin exists to make.

    `data/core_set.csv` is a copy of `gbd.list_core_set()`, taken at some version
    of the package and read by `benchmarks.launch_set()` ever since. Nothing else
    notices when the audit reselects: `gbd.schema_version()` does not move when
    the membership does, because the shape of the metadata is unchanged. So this
    is the drift detector, and the failure names which of the two changes it is
    -- an addition is routine and a removal is not (CONTRACT.md 8).
    """
    drift = benchmarks.core_set_drift(truth.core_set())
    assert drift is None, (
        f"data/core_set.csv has drifted from gbd.list_core_set(): {drift} "
        f"Regenerate with scripts/regenerate_core_set.py rather than editing the "
        f"pin by hand."
    )


@needs_package
def test_the_pinned_dataset_info_is_still_the_package_s_dataset_info():
    """The other copy, and the larger one: 93 benchmarks times seven fields.

    `data/dataset_info_snapshot.csv` is what `registry()` reads, so these seven
    fields decide which metric is public for a benchmark, which column holds its
    label and which class a prediction is the score for. Every published number
    is computed through them. They are a copy of `gbd.get_dataset_info()` taken
    by hand, and until this test there was nothing that failed when the copy
    stopped being true.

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
        }
        for field, ours in pinned.items():
            theirs = info.get(field)
            if field == "seq_col":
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
        ) + f"\nThe snapshot is a stand-in for the package and the package wins. "
        f"See data/README.md for what deletes it."
    )


@needs_package
def test_the_metadata_schema_version_is_one_the_leaderboard_understands():
    """`schemas/spec_schema_version.json` is a pin in exactly the same sense.

    The point of asserting it is the failure message: "metadata schema moved from
    1.0 to 1.1" rather than a `KeyError` three calls deep in whatever read the
    field that went away. A minor bump only needs `supported` widened; a major
    one can make a reader written for the previous major misread a document, and
    needs reading before it is accepted.
    """
    pin = json.loads(
        (REPO / "schemas" / "spec_schema_version.json").read_text(encoding="utf-8")
    )
    assert truth.metadata_schema_version() in pin["supported"], (
        f"the package reports metadata schema "
        f"{truth.metadata_schema_version()} and this repository understands "
        f"{pin['supported']}. Read what moved before widening the pin."
    )


@needs_package
def test_the_package_version_is_recordable():
    """Every published row records it, so it has to be answerable.

    The pin says which Core Set the leaderboard scores; this says which build of
    the package a given number was computed against, and the pair is what answers
    `why do these two results differ` (CONTRACT.md 4) without archaeology.
    """
    assert truth.package_version()


def test_the_core_set_call_refuses_rather_than_returns_nothing():
    """With no package, asking for the Core Set is an error and not an empty set.

    Runs either way, and it is the reason the drift check can be trusted to have
    compared against something: a `core_set()` that answered `()` when the package
    was missing would report ten benchmarks lost.
    """
    if truth.package_available():
        assert truth.core_set()
        return
    with pytest.raises(NotAvailableYet, match="list_core_set"):
        truth.core_set()


@needs_package
def test_the_pinned_frozen_splits_are_still_the_package_s_frozen_splits():
    """The largest pin: 234 splits times seven columns of identity and delivery.

    `data/frozen_splits.csv` is what `registry()` builds every benchmark from and
    what the validator checks a submission's ID set against, offline, without
    reading a byte of the corpus. So a split whose `n_rows` or `ids_sha256` moved
    silently repoints the hardest check in the validator at the wrong ID set, and
    a `split_hash` that moved means a published number was computed against rows
    that no longer exist.

    The failure distinguishes those from a `redistribution` that was looked up,
    because only the first kind is a version bump (CONTRACT.md 4). Regenerating
    the pin is the right response to the second and the wrong one to the first.
    """
    drift = benchmarks.frozen_splits_drift(truth.frozen_splits())
    assert drift is None, (
        f"data/frozen_splits.csv has drifted from the package: {drift} "
        f"Regenerate with scripts/regenerate_frozen_splits.py rather than editing "
        f"the pin by hand -- but read the message first, because an identity "
        f"column that moved is a version bump and not a regeneration."
    )


@needs_package
def test_the_id_scheme_round_trips_against_the_package():
    """`seq_142_test` <-> `<collection>:<dataset>:v1:test:0000142`, both ways.

    HANDOFF constraint 1, and the assertion step 2.6 was always specified to
    carry. The equivalence is a promise rather than a convention: three consumers
    depend on it -- the `genomic-benchmarks-qc` hit tables and both sets of
    prediction files -- and it is what makes a leaked held-out sequence
    identifiable individually rather than merely countable.

    Asserted across the two implementations rather than within one. The
    leaderboard composes and parses IDs in `gb_leaderboard.ids` and the package
    does the same in its own `identity` module, and neither imports the other:
    `DATA_PACKAGE.md` records that reaching into the package's `_core` would be
    worse than the duplication, because a duplicate guarded by a test fails
    loudly. This is that test. Without it the two could drift apart on padding,
    on separator or on the 0-based index, and the first symptom would be a
    scored submission joining to nothing.
    """
    import genomic_benchmarks_data as gbd

    from gb_leaderboard import ids

    checked = 0
    for split in truth.frozen_splits():
        collection = split["collection"]
        dataset_name = split["dataset_name"]
        name = split["split"]
        major_version = split["major_version"]

        # Both ends of the split and one in the middle. The whole corpus is
        # 6.67 M IDs and the property is positional, so three per split over 234
        # splits exercises every boundary that can differ without the run costing
        # minutes.
        n_rows = int(split["n_rows"])
        for index in {0, n_rows // 2, n_rows - 1}:
            identifier = f"{split['id_prefix']}{index:0{ids.INDEX_WIDTH}d}"

            # The package composes the same string.
            assert gbd.id_prefix(collection, dataset_name, name, major_version) == (
                split["id_prefix"]
            )

            # Both parsers read it back to the same five fields, and the package
            # returns them in the order CONTRACT.md section 3 states.
            ours = ids.parse(identifier)
            assert (
                ours.collection,
                ours.dataset_name,
                ours.major_version,
                ours.split,
                ours.index,
            ) == (collection, dataset_name, major_version, name, index), (
                f"{identifier!r} did not parse back to what composed it"
            )
            assert gbd.parse_sequence_id(identifier) == (
                collection,
                dataset_name,
                major_version,
                name,
                index,
            ), f"the package parsed {identifier!r} differently than we composed it"

            # And the QC query name that names the same row resolves to it.
            assert (
                ids.from_qc_query_name(
                    f"seq_{index}_{name}", collection, dataset_name, major_version
                )
                == identifier
            ), f"seq_{index}_{name} did not round-trip to {identifier!r}"
            checked += 1

    assert checked > 600, f"only {checked} IDs round-tripped, expected 3 per split"
