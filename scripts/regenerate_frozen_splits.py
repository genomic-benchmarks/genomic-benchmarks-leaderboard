#!/usr/bin/env python3
"""Rewrite `data/frozen_splits.csv` from what `genomic-benchmarks-data` states.

The 234 frozen splits are the corpus's own record of what it froze. This
repository pins them so that the registry resolves on a pull request with nothing
installed and no network, and `--check` here and `tests/test_contract.py` are what
fail when the pin stops agreeing with the package.

Where each column comes from:

`major_version`, `n_rows`, `redistribution`, `id_in_file`
    Stated by the package's metadata (`truth.frozen_splits()`); these are what
    `--check` compares.

`id_prefix`, `ids_sha256`
    Derived from `major_version` and `n_rows` by `gb_leaderboard.ids`.

`split_hash`
    Kept from the existing pin. For a split the pin does not have yet, or a
    benchmark named with `--rehash`, computed over the rows the package serves,
    which downloads that split.

**Regenerate rather than edit.** And not every drift is a regeneration: a split
whose `n_rows` moved has different rows, so results computed on it are stale and
the corpus owes a major version bump.

A re-split that keeps every row count states nothing `--check` compares, so only
`split_hash` changes. `tests/test_contract.py` sees it on a Core Set scoring
split; `--rehash` recomputes it.

Usage:
    scripts/regenerate_frozen_splits.py            # rewrite the pin
    scripts/regenerate_frozen_splits.py --check    # exit 1 if the pin has drifted
    scripts/regenerate_frozen_splits.py --rehash mRNABench:rnahl-mouse
                                                   # recompute that benchmark's split_hash
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIN = REPO / "scorer" / "gb_leaderboard" / "data" / "frozen_splits.csv"

# Ahead of anything installed, so a checkout regenerates its own pin.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import benchmarks, ids, truth  # noqa: E402
from gb_leaderboard.errors import NotAvailableYet  # noqa: E402


def complete(
    stated: tuple[dict[str, str], ...], rehash: frozenset[str] = frozenset()
) -> list[dict[str, str]]:
    """The stated columns, plus the derived ones and `split_hash`.

    `rehash` names benchmarks whose `split_hash` is recomputed even where the pin
    has one.
    """
    with PIN.open(encoding="utf-8", newline="") as handle:
        pinned = {
            (row["collection"], row["dataset_name"], row["split"]): row
            for row in csv.DictReader(handle)
        }

    rows = []
    for row in stated:
        key = (row["collection"], row["dataset_name"], row["split"])
        benchmark_id = f"{row['collection']}:{row['dataset_name']}"
        n_rows = int(row["n_rows"])
        previous = pinned.get(key)
        if (
            previous is not None
            and int(previous["n_rows"]) == n_rows
            and benchmark_id not in rehash
        ):
            split_hash = previous["split_hash"]
        else:
            benchmark = benchmarks.get(benchmark_id)
            placeholder = benchmarks.Split(
                split=row["split"],
                major_version=row["major_version"],
                n_rows=n_rows,
                id_prefix="",
                ids_sha256="",
                split_hash="",
                redistribution=row["redistribution"],
                id_in_file=row["id_in_file"] == "true",
            )
            split_hash = truth.served_split_hash(benchmark, placeholder)
        rows.append(
            {
                **row,
                "id_prefix": ids.prefix(*key, row["major_version"]),
                "ids_sha256": ids.ids_sha256(*key, n_rows, row["major_version"]),
                "split_hash": split_hash,
            }
        )
    return rows


def render(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(benchmarks.FROZEN_SPLIT_COLUMNS)
    for row in rows:
        writer.writerow([row[column] for column in benchmarks.FROZEN_SPLIT_COLUMNS])
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="report drift and exit 1 instead of rewriting the pin",
    )
    mode.add_argument(
        "--rehash",
        action="append",
        default=[],
        metavar="BENCHMARK",
        help="recompute split_hash for every split of this benchmark from the rows "
        "the package serves; repeat for more than one",
    )
    args = parser.parse_args()

    try:
        stated = truth.frozen_splits()
    except NotAvailableYet as exc:
        print(f"regenerate_frozen_splits: {exc}", file=sys.stderr)
        return 2

    unknown = set(args.rehash) - {f"{row['collection']}:{row['dataset_name']}" for row in stated}
    if unknown:
        parser.error(f"--rehash names no benchmark in the package: {', '.join(sorted(unknown))}")

    try:
        drift = benchmarks.frozen_splits_drift(stated)
    except ValueError as exc:
        drift = str(exc)

    if drift is None and not args.rehash:
        print(
            f"regenerate_frozen_splits: {PIN.name} agrees with the package's "
            f"{len(stated)} frozen splits"
        )
        return 0

    if drift is not None:
        print(f"regenerate_frozen_splits: {drift}", file=sys.stderr)
    if args.check:
        print(
            "regenerate_frozen_splits: run without --check to rewrite the pin, "
            "then read the diff before committing it.",
            file=sys.stderr,
        )
        return 1

    PIN.write_text(render(complete(stated, frozenset(args.rehash))), encoding="utf-8")
    benchmarks.registry.cache_clear()
    print(f"regenerate_frozen_splits: rewrote {PIN.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
