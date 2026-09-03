"""The ID contract, checked against the corpus's own freeze.

`CONTRACT.md` section 3 is the clause the most existing code depends on, so these
tests assert against the 234 recorded digests rather than against examples: if
this module composed IDs any differently from the freeze, 234 hashes would move.

Most of this file goes away with `gb_leaderboard.ids` itself -- see that module's
docstring for why it exists and what deletes it. The one test that survives the move
is `test_every_frozen_split_regenerates_its_pinned_digest`: it is the only assertion
under the claim that the offline ID check is correct, and once the data package
exports `sequence_ids()` publicly it becomes a package-against-pin conformance check
rather than a check of this module against itself.
"""

from __future__ import annotations

import pytest

from gb_leaderboard import benchmarks, ids


def test_round_trip_to_qc_query_name():
    identifier = "GUE_v2:transcription_factor_prediction_mouse_2:v1:test:0000142"
    parsed = ids.parse(identifier)
    assert parsed.index == 142
    assert parsed.qc_query_name == "seq_142_test"
    assert str(parsed) == identifier
    assert (
        ids.from_qc_query_name("seq_142_test", parsed.collection, parsed.dataset_name)
        == identifier
    )


def test_round_trip_survives_an_underscore_in_the_split():
    """`test_leftout` is a split name with an underscore in it.

    A naive rsplit on `_` reads the split as `leftout`, which is the one benchmark
    with two scoring splits and so the one where it would matter.
    """
    identifier = ids.from_qc_query_name(
        "seq_7_test_leftout", "miRBench", "AGO2_eCLIP_Manakov2022"
    )
    assert identifier == "miRBench:AGO2_eCLIP_Manakov2022:v1:test_leftout:0000007"
    assert ids.parse(identifier).split == "test_leftout"


def test_benchmark_id_is_a_literal_prefix():
    parsed = ids.parse("BEACON:CRISPROnTarget:v1:test:0000415")
    assert parsed.benchmark_id == "BEACON:CRISPROnTarget"
    assert str(parsed).startswith(parsed.benchmark_id + ":")


def test_index_width_is_seven_and_fixed():
    assert ids.INDEX_WIDTH == 7
    assert ids.compose("C", "d", "test", 0).endswith("0000000")
    # Sorting lexicographically must agree with sorting by row order, which is the
    # only reason the width is global rather than per dataset.
    composed = [ids.compose("C", "d", "test", i) for i in (0, 9, 10, 100, 999999)]
    assert composed == sorted(composed)


@pytest.mark.parametrize(
    "bad",
    [
        "GUE_v2:d:v1:test",                       # four fields
        "GUE_v2:d:v1:test:0000142:extra",         # six
        "GUE_v2:d:v1:test:142",                   # unpadded
        "GUE_v2:d:v1:test:00001420",              # eight digits
        "GUE_v2:d:v1:test:00000ab",               # not digits
    ],
)
def test_parse_rejects_and_says_what(bad):
    with pytest.raises(ValueError, match="sequence ID"):
        ids.parse(bad)


def test_a_colon_in_a_name_is_rejected_where_the_name_is_minted():
    with pytest.raises(ValueError, match="separator"):
        ids.prefix("GUE:v2", "d", "test")


def test_index_must_fit_the_width():
    with pytest.raises(ValueError, match="INDEX_WIDTH"):
        ids.compose("C", "d", "test", 10**ids.INDEX_WIDTH)


def test_every_frozen_split_regenerates_its_pinned_digest():
    """The whole offline story rests on this.

    234 splits, 6,673,838 IDs, one digest each. If this passes, then `n_rows` plus
    `id_prefix` is enough to reconstruct any split's exact ID set without the
    corpus — which is what makes the 2.4 validator runnable in CI.

    It also subsumes the `id_prefix`-agrees-with-composition check that used to sit
    below it: `verify_ids()` recomposes from the pinned prefix and compares against a
    digest the freeze computed from its own, so a wrong collection, dataset, version
    or row count in that column moves the hash. Measured, not assumed — corrupting
    the version, the dataset name or `n_rows` each turns this False.
    """
    checked = 0
    for benchmark in benchmarks.registry().values():
        for split in benchmark.splits.values():
            assert split.verify_ids(), (
                f"{benchmark.benchmark_id} {split.split}: regenerated IDs do not "
                f"hash to the pinned ids_sha256"
            )
            checked += 1
    assert checked == 234

