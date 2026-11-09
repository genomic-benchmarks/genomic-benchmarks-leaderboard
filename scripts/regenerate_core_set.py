#!/usr/bin/env python3
"""Rewrite `data/core_set.csv` from the Core Set `genomic-benchmarks-data` states.

Membership is each dataset's `core_set` flag in the package's metadata. The pin
lists the members alphabetically, which is the order the tables are published in.

**Regenerate rather than edit.** A hand edit that makes the contract test pass has
hidden exactly the drift the pin exists to catch.

Usage:
    scripts/regenerate_core_set.py            # rewrite the pin
    scripts/regenerate_core_set.py --check    # exit 1 if membership has drifted
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIN = REPO / "scorer" / "gb_leaderboard" / "data" / "core_set.csv"

# Ahead of anything installed, so a checkout regenerates its own pin.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import benchmarks, truth  # noqa: E402
from gb_leaderboard.errors import NotAvailableYet  # noqa: E402

COLUMNS = ("collection", "dataset_name")


def render(members) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(sorted(members, key=benchmarks.core_set_order))
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="report membership drift against the package and exit 1 instead of rewriting",
    )
    args = parser.parse_args()

    try:
        stated = truth.core_set()
    except NotAvailableYet as exc:
        print(f"regenerate_core_set: {exc}", file=sys.stderr)
        return 2

    if args.check:
        try:
            drift = benchmarks.core_set_drift(stated)
        except ValueError as exc:
            drift = str(exc)
        if drift is None:
            print(f"regenerate_core_set: {PIN.name} holds the package's {len(stated)} Core Set benchmarks")
            return 0
        print(f"regenerate_core_set: {drift}", file=sys.stderr)
        return 1

    PIN.write_text(render(stated), encoding="utf-8")
    benchmarks._read_core_set.cache_clear()
    benchmarks.launch_set.cache_clear()
    print(f"regenerate_core_set: wrote {PIN.relative_to(REPO)}, {len(stated)} benchmarks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
