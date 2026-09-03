#!/usr/bin/env python3
"""Rewrite `data/core_set.csv` from what `genomic-benchmarks-data` states.

The Core Set is the audit's selection over the corpus, not a decision of this
repository's: ten datasets that `genomic-benchmarks-qc` flagged no `Fail` on,
picked for facet coverage at no more than two per collection. The package holds
the definition and exports it as `gbd.list_core_set()`.

This repository pins the answer rather than calling it at runtime, for the same
reason it pins `frozen_splits.csv`: pinning the package must keep pinning the
exact set of benchmarks the leaderboard scores (DATA_PACKAGE.md 5), and the
registry has to resolve on a pull request with nothing installed and no network.
So the pin is a copy, and a copy needs something that fails when it stops being
true -- `tests/test_contract.py`, and `--check` here, which is the same
comparison with an exit code.

**Regenerate rather than edit.** A hand edit that makes the contract test pass
has hidden exactly the drift the pin exists to catch, which is the rule
`data/README.md` states for `frozen_splits.csv` and the reason the ranks are
validated on read.

Removing a benchmark is not the same change as adding one. Adding is routine;
removing is not, because results computed against a benchmark stay up under the
version they were computed on (CONTRACT.md 8). `--check` says which happened, and
a removal wants a decision about the site before this script is run.

Usage:
    scripts/regenerate_core_set.py            # rewrite the pin
    scripts/regenerate_core_set.py --check    # exit 1 if the pin has drifted
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIN = REPO / "scorer" / "gb_leaderboard" / "data" / "core_set.csv"

# Ahead of anything installed, so a checkout regenerates its own pin rather than
# reading one out of site-packages. `benchmarks` resolves the file through
# `importlib.resources`, which answers with whichever `gb_leaderboard` won.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import benchmarks, truth  # noqa: E402
from gb_leaderboard.errors import NotAvailableYet  # noqa: E402

COLUMNS = ("selection_rank", "collection", "dataset_name")


def render(stated: tuple[tuple[str, str], ...]) -> str:
    """The pin file's text for this Core Set."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for rank, (collection, dataset_name) in enumerate(stated, start=1):
        writer.writerow([rank, collection, dataset_name])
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
        stated = truth.core_set()
    except NotAvailableYet as exc:
        print(f"regenerate_core_set: {exc}", file=sys.stderr)
        return 2

    try:
        drift = benchmarks.core_set_drift(stated)
    except ValueError as exc:
        # A pin that does not parse cannot be compared to anything, and running
        # this script is what fixes it. So it fails --check and is not a reason to
        # refuse to write.
        drift = str(exc)

    if drift is None:
        print(f"regenerate_core_set: {PIN.name} states the package's Core Set, clear")
        return 0

    print(f"regenerate_core_set: {drift}", file=sys.stderr)

    if args.check:
        print(
            "regenerate_core_set: run without --check to rewrite the pin, then "
            "read the diff before committing it.",
            file=sys.stderr,
        )
        return 1

    PIN.write_text(render(stated), encoding="utf-8")
    benchmarks._read_core_set.cache_clear()
    benchmarks.launch_set.cache_clear()
    print(f"regenerate_core_set: rewrote {PIN.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
