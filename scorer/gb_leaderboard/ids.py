"""Sequence IDs: composing them, parsing them, and the round trip that matters.

`CONTRACT.md` section 3. A sequence ID is

    <collection>:<dataset>:<major version>:<split>:<zero-padded index>
    GUE_v2:transcription_factor_prediction_mouse_2:v1:test:0000142

and the index is the 0-based row order of the frozen split file — not a freshly
assigned counter. That is what makes

    GUE_v2:...:v1:test:0000142   <->   seq_142_test

string surgery with no lookup, and it is the promise three existing consumers
already depend on: the `genomic-benchmarks-qc` hit tables, 92 `qc_baseline`
prediction files and 123 `model_experiment` prediction files.

Nothing here reads a dataset. The two checks a validator needs most — this file was
submitted against the wrong benchmark, this file is stale against a new major
version — are prefix comparisons, so they run before a single row is downloaded.

This module is scheduled for deletion, and the plan is worth writing down
--------------------------------------------------------------------------

There are three implementations of this scheme. `curation/utils.py` in
`GenBench2_paper` computed every `id` and `split_hash` in the corpus;
`shared/core/identity.py` in `genomic-benchmarks-data` reimplements it for the
download path; this is the third. That is two copies too many, and the data
package's own docstring names the risk: they "have to agree byte for byte or every
check here fails, and nothing in either repository enforces that."

**Delete this module once `genomic-benchmarks-data` exports its identity surface
publicly.** That is item 2.14 in the data package plan — a re-export of
`ID_INDEX_WIDTH`, `ID_SEPARATOR`, `id_prefix`, `sequence_ids` and
`parse_sequence_id` from `__init__.py`, five lines, and the code already ships in
the wheel. Until then `__all__` exports 19 names and none of them come from
`_core.identity`.

Do **not** short-circuit that by importing from `_core` directly. It is private by
name, so it can be restructured without a version bump, and a private-path import
fails at import time on someone else's refactor. A duplicate guarded by 234 pinned
digests fails loudly in a test that names the disagreement, which is the better of
two bad options — so the duplication is deliberate, and temporary.

When the names are public, the deletion is mechanical:

- `SEPARATOR`, `INDEX_WIDTH` -> `ID_SEPARATOR`, `ID_INDEX_WIDTH`.
- `parse()` -> `parse_sequence_id()`. Its only caller in this package is
  `benchmarks.Split.verify_ids()`, which is itself only called from a test.
- `prefix()`, `compose()`, `id_range()`, `assert_id_safe()` have no caller. Names
  are minted by the freeze, which does its own colon assertion.
- `ids_sha256()` and `_DIGEST_ROW_SEPARATOR` move into the one test that uses them.
  Computed there over the package's `sequence_ids()`, the check stops being a
  self-check and becomes a package-against-pin conformance check, which is what it
  was always standing in for.
- `SequenceId` and `from_qc_query_name()` have no caller yet. They come back with
  step 4.3 if the QC panel needs the `seq_<index>_<split>` join -- and they come
  back *here* rather than being asked for, because the package has no QC-query form
  and that join is the leaderboard's concern, not a fact about the data.

What does not move is the reason any of this can run offline: `id_prefix`, `n_rows`
and `ids_sha256` come from `data/frozen_splits.csv`, so ID checking needs the
package *installed*, never the corpus *downloaded*.

The values themselves are part of the contract either way: a change to any of them
is a change to `CONTRACT.md` section 3, not an implementation detail.
`tests/test_ids.py` asserts they still agree with the pinned corpus.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterator, NamedTuple

# The ID is parsed by splitting on this, so no collection or dataset name may
# contain it. None does, across all 147 audited entries including the excluded
# ones, and the freeze asserts it at the point a new name is minted.
SEPARATOR = ":"

# Fixed globally, not per dataset. The largest split in the corpus is
# miRBench:AGO2_eCLIP_Manakov2022 train at 2,495,535 rows; a constant width means
# IDs sort lexicographically across datasets, not only within one.
INDEX_WIDTH = 7

# Five fields, so a name may contain anything except the separator.
FIELD_COUNT = 5

# `seq_<index>_<split>` — how `genomic-benchmarks-qc` names an MMseqs2 query. The
# split is last and may itself contain an underscore (`test_leftout`), so the
# pattern is anchored and greedy on the tail rather than a naive rsplit.
_QC_QUERY = re.compile(r"^seq_(\d+)_(?P<split>.+)$")


class SequenceId(NamedTuple):
    """A parsed sequence ID.

    `index` is an int because it is a row position and gets compared to one. The
    zero padding is presentation, and `str(SequenceId(...))` puts it back.
    """

    collection: str
    dataset_name: str
    major_version: str
    split: str
    index: int

    def __str__(self) -> str:
        return compose(
            self.collection,
            self.dataset_name,
            self.split,
            self.index,
            self.major_version,
        )

    @property
    def benchmark_id(self) -> str:
        """`<collection>:<dataset>` — the leaderboard's benchmark identifier."""
        return f"{self.collection}{SEPARATOR}{self.dataset_name}"

    @property
    def qc_query_name(self) -> str:
        """`seq_142_test` — the other half of the round trip in section 3."""
        return f"seq_{self.index}_{self.split}"


def assert_id_safe(name: str, what: str = "name") -> str:
    """Reject a name that would make an ID unparseable."""
    if SEPARATOR in str(name):
        raise ValueError(
            f"{what} {name!r} contains {SEPARATOR!r}, the sequence ID separator. "
            f"IDs are parsed by splitting on it, so this name would produce IDs "
            f"that cannot be read back."
        )
    return str(name)


def prefix(collection: str, dataset_name: str, split: str, major_version: str = "v1") -> str:
    """Everything up to and including the last separator.

    A literal prefix of every ID in the split, which is what lets the validator
    reject a wrong-benchmark or stale-version file by string comparison alone.
    """
    for value, what in (
        (collection, "collection"),
        (dataset_name, "dataset_name"),
        (split, "split"),
        (major_version, "major_version"),
    ):
        assert_id_safe(value, what)
    return SEPARATOR.join([collection, dataset_name, major_version, split, ""])


def compose(
    collection: str,
    dataset_name: str,
    split: str,
    index: int,
    major_version: str = "v1",
) -> str:
    """The ID of one row, by its 0-based position in the frozen split file."""
    if index < 0:
        raise ValueError(f"index must not be negative, got {index}")
    if index >= 10**INDEX_WIDTH:
        raise ValueError(
            f"index {index} does not fit in INDEX_WIDTH={INDEX_WIDTH} digits. "
            f"Widening it renumbers every ID in the corpus, so it is a major "
            f"version bump for every dataset, not a patch."
        )
    return f"{prefix(collection, dataset_name, split, major_version)}{index:0{INDEX_WIDTH}d}"


def parse(identifier: str) -> SequenceId:
    """`GUE_v2:tf_mouse_2:v1:test:0000142` -> SequenceId(..., index=142).

    Raises `ValueError` with the offending string in the message. A validation
    failure should be a diff, not a debate.
    """
    parts = str(identifier).split(SEPARATOR)
    if len(parts) != FIELD_COUNT:
        raise ValueError(
            f"sequence ID {identifier!r} has {len(parts)} fields, expected "
            f"{FIELD_COUNT}: <collection>:<dataset>:<major version>:<split>:<index>"
        )
    collection, dataset_name, major_version, split, index = parts
    if len(index) != INDEX_WIDTH or not index.isdigit():
        raise ValueError(
            f"sequence ID {identifier!r} ends in {index!r}, which is not "
            f"{INDEX_WIDTH} digits"
        )
    return SequenceId(collection, dataset_name, major_version, split, int(index))


def from_qc_query_name(
    query: str,
    collection: str,
    dataset_name: str,
    major_version: str = "v1",
) -> str:
    """`seq_142_test` -> `GUE_v2:...:v1:test:0000142`.

    The half of the round trip that needs telling which benchmark it belongs to: a
    QC query name carries the index and the split and nothing else, because within
    one QC run there is only ever one dataset.
    """
    match = _QC_QUERY.match(str(query))
    if match is None:
        raise ValueError(
            f"QC query name {query!r} is not seq_<index>_<split>"
        )
    return compose(
        collection,
        dataset_name,
        match.group("split"),
        int(match.group(1)),
        major_version,
    )


def id_range(
    collection: str,
    dataset_name: str,
    split: str,
    n_rows: int,
    major_version: str = "v1",
) -> Iterator[str]:
    """Every ID of a split of `n_rows`, in row order.

    A generator: the corpus holds 6,673,838 IDs and the largest single split is
    2,495,535, so the validator streams rather than materialising twice.
    """
    if n_rows < 0:
        raise ValueError(f"n_rows must not be negative, got {n_rows}")
    if n_rows > 10**INDEX_WIDTH:
        raise ValueError(
            f"{collection}/{dataset_name} split {split} has {n_rows} rows, which "
            f"does not fit in INDEX_WIDTH={INDEX_WIDTH} digits"
        )
    stem = prefix(collection, dataset_name, split, major_version)
    for index in range(n_rows):
        yield f"{stem}{index:0{INDEX_WIDTH}d}"


# Record separator. Cannot occur in a sequence ID, so no two ID lists can hash
# alike by concatenation. The same byte the freeze uses, which is what makes the
# digest below comparable to the `ids_sha256` column of the pinned snapshot.
_DIGEST_ROW_SEPARATOR = "\x1e"


def ids_sha256(
    collection: str,
    dataset_name: str,
    split: str,
    n_rows: int,
    major_version: str = "v1",
) -> str:
    """SHA-256 over a split's ID list in order.

    Lets the leaderboard prove it regenerated the same IDs the corpus froze,
    against 234 recorded digests rather than 6.67 M strings. Byte-for-byte the
    computation `freeze_split_ids.ids_digest()` performs, and the test asserts the
    results still match for all 234 splits.
    """
    digest = hashlib.sha256()
    for identifier in id_range(collection, dataset_name, split, n_rows, major_version):
        digest.update(f"{identifier}{_DIGEST_ROW_SEPARATOR}".encode())
    return digest.hexdigest()
