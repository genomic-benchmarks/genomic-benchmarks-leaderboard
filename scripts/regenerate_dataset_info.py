#!/usr/bin/env python3
"""Rewrite `data/dataset_info_snapshot.csv` from `gbd.get_dataset_info()`.

The fields of the package's dataset metadata the scorer reads, for every dataset
in the corpus: the task type decides which metrics are computed, `scoring_metric`
which one is published, `seq_col` which columns `split_hash` covers, `label_col`
where the truth is, `positive_label` which class a prediction is the score for, and
`scoring_splits` which splits carry a published number.

**Regenerate rather than edit.** A hand edit that makes the contract test pass has
hidden exactly the drift the pin exists to catch.

Usage:
    scripts/regenerate_dataset_info.py            # rewrite the pin
    scripts/regenerate_dataset_info.py --check    # exit 1 if the pin has drifted
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIN = REPO / "scorer" / "gb_leaderboard" / "data" / "dataset_info_snapshot.csv"

# Ahead of anything installed, so a checkout regenerates its own pin.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import benchmarks, truth  # noqa: E402
from gb_leaderboard.errors import NotAvailableYet  # noqa: E402

COLUMNS = (
    "collection",
    "dataset_name",
    "task_type",
    "task_category",
    "molecular_level",
    "species",
    "seq_col",
    "label_col",
    "label_categories",
    "positive_label",
    "scoring_splits",
    "scoring_metric",
)


def _cell(column: str, value) -> str:
    if value is None:
        return ""
    if column in ("seq_col", "scoring_splits"):
        return "|".join(value)
    if column == "label_categories":
        return json.dumps(value)
    return str(value)


def render() -> str:
    datasets = sorted({(row["collection"], row["dataset_name"]) for row in truth.frozen_splits()})
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for collection, dataset_name in datasets:
        info, route = truth.dataset_info(collection, dataset_name)
        if route != "package":
            raise NotAvailableYet(f"{collection}:{dataset_name} was answered from the {route}")
        info = {**info, "collection": collection, "dataset_name": dataset_name}
        writer.writerow([_cell(column, info.get(column)) for column in COLUMNS])
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="report drift against the package and exit 1 instead of rewriting",
    )
    args = parser.parse_args()

    try:
        stated = render()
    except NotAvailableYet as exc:
        print(f"regenerate_dataset_info: {exc}", file=sys.stderr)
        return 2

    pinned = PIN.read_text(encoding="utf-8") if PIN.exists() else ""
    if args.check:
        if stated == pinned:
            print(f"regenerate_dataset_info: {PIN.name} is what the package states")
            return 0
        moved = sorted(set(stated.splitlines()) ^ set(pinned.splitlines()))
        print(
            f"regenerate_dataset_info: {PIN.name} has drifted from the package on "
            f"{len(moved)} line(s):\n  " + "\n  ".join(moved[:20]),
            file=sys.stderr,
        )
        return 1

    PIN.write_text(stated, encoding="utf-8")
    benchmarks.registry.cache_clear()
    print(f"regenerate_dataset_info: wrote {PIN.relative_to(REPO)}, {len(stated.splitlines()) - 1} datasets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
