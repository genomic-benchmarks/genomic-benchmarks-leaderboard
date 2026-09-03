#!/usr/bin/env python3
"""Rewrite `data/frozen_splits.csv` from what `genomic-benchmarks-data` states.

The 234 frozen splits are the corpus's own record of what it froze -- row counts,
ID digests, `split_hash`, and whether a split may be redistributed. None of it is
this repository's to decide, and none of it is this repository's to edit.

This repository pins the answer rather than calling it at runtime, for the reason
`data/README.md` gives: the registry has to resolve on a pull request with nothing
installed and no network, because that is what makes `gb-leaderboard validate`
runnable on a fork PR. So the pin is a copy, and a copy needs something that fails
when it stops being true -- `tests/test_contract.py`, and `--check` here, which is
the same comparison with an exit code.

**Regenerate rather than edit.** A hand edit that makes a test pass has hidden
exactly the drift the pin exists to catch.

**It reads the package, not `GenBench2_paper`.** `data/README.md` used to describe
this file as a projection of `datasets/frozen_ids.csv`, which it is -- but that
file lives in a private repository no CI runner can reach, so a regenerator
reading it would leave `--check` un-runnable in the `contract` job and the pin
checked by nothing. The package answers for all ten columns, and was verified
against the freeze on 2026-09-03 to reproduce every one of them across all 234
splits. Reading the package is also what makes the check meaningful in the
direction that matters: the pin's job is to agree with the package the scorer
loads through, not with a checkout on one machine.

`ids_sha256` and `id_prefix` come from `gbd.sequence_ids()` and
`gbd.ids_digest()` rather than from `gb_leaderboard.ids`, which implements the
same scheme. `truth.frozen_splits()` says why: computing them locally would make
`Split.verify_ids()` check the pin against the function that wrote it.

Not every drift is a regeneration. A `split_hash`, `n_rows` or `ids_sha256` that
moved means the rows changed, which is a version bump (`CONTRACT.md` section 4)
and not something to paper over by rewriting the pin -- results already published
were computed against the old rows. `--check` names that case separately from a
licence tier being looked up, which moves no number.

Usage:
    scripts/regenerate_frozen_splits.py            # rewrite the pin
    scripts/regenerate_frozen_splits.py --check    # exit 1 if the pin has drifted
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIN = REPO / "scorer" / "gb_leaderboard" / "data" / "frozen_splits.csv"

# Ahead of anything installed, so a checkout regenerates its own pin rather than
# reading one out of site-packages. `benchmarks` resolves the file through
# `importlib.resources`, which answers with whichever `gb_leaderboard` won.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import benchmarks, truth  # noqa: E402
from gb_leaderboard.errors import NotAvailableYet  # noqa: E402


def render(stated: tuple[dict[str, str], ...]) -> str:
    """The pin file's text for these splits."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(benchmarks.FROZEN_SPLIT_COLUMNS)
    for row in stated:
        writer.writerow([row[column] for column in benchmarks.FROZEN_SPLIT_COLUMNS])
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="report drift and exit 1 instead of rewriting the pin",
    )
    args = parser.parse_args()

    try:
        stated = truth.frozen_splits()
    except NotAvailableYet as exc:
        print(f"regenerate_frozen_splits: {exc}", file=sys.stderr)
        return 2

    try:
        drift = benchmarks.frozen_splits_drift(stated)
    except ValueError as exc:
        # A pin that does not parse cannot be compared to anything, and running
        # this script is what fixes it. So it fails --check and is not a reason to
        # refuse to write.
        drift = str(exc)

    if drift is None:
        print(
            f"regenerate_frozen_splits: {PIN.name} states the package's "
            f"{len(stated)} frozen splits, clear"
        )
        return 0

    print(f"regenerate_frozen_splits: {drift}", file=sys.stderr)

    if args.check:
        print(
            "regenerate_frozen_splits: run without --check to rewrite the pin, "
            "then read the diff before committing it.",
            file=sys.stderr,
        )
        return 1

    PIN.write_text(render(stated), encoding="utf-8")
    benchmarks.registry.cache_clear()
    print(f"regenerate_frozen_splits: rewrote {PIN.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
