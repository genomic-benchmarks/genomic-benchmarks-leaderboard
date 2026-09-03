#!/usr/bin/env python3
"""Write `docs/data/catalogue.json` — every included dataset, and its QC panel.

Step 4.6. Joins the registry the scorer carries (`data/frozen_splits.csv`,
`data/core_set.csv`, `data/dataset_info_snapshot.csv`, `leaderboard.toml`) to the
QC snapshot in `qc/`, and writes what the site reads. Every input is a committed
file, so this runs offline, produces the same bytes for the same commit, and can
be checked in CI — which is the difference from `regenerate_qc_snapshot.py`, and
the reason `--check` here is a gate rather than a maintainer convenience.

The artefact is committed rather than generated at deploy time, for the reason  <!-- vocab-ok: artefact # a build product of ours, not a claim about data -->
`results/README.md` gives for `results.json`: the site is static and reads the
file directly, and a committed build product means every change to a published
number is diffable in git history.

Usage:
    scripts/build_catalogue.py            # write it
    scripts/build_catalogue.py --check    # exit 1 if the committed copy is stale
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "docs" / "data" / "catalogue.json"

# Ahead of anything installed, for the reason the regenerators give: a checkout
# should build from its own pins rather than from a copy in site-packages.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import catalogue  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="report a stale file and exit 1 instead of writing it",
    )
    args = parser.parse_args()

    try:
        document = catalogue.build()
        rendered = catalogue.render(document)
    except (ValueError, OSError) as exc:
        print(f"build_catalogue: {exc}", file=sys.stderr)
        return 2

    current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else None
    if current == rendered:
        print(
            f"build_catalogue: {OUTPUT.relative_to(REPO)} is current, "
            f"{len(document['datasets'])} datasets"
        )
        return 0

    if args.check:
        print(
            f"build_catalogue: {OUTPUT.relative_to(REPO)} is "
            + ("absent" if current is None else "stale")
            + ". Run scripts/build_catalogue.py and commit the result -- the "
            "site reads this file directly, so a stale copy is a page showing "
            "numbers the pins no longer state.",
            file=sys.stderr,
        )
        return 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(rendered, encoding="utf-8")
    print(f"build_catalogue: wrote {OUTPUT.relative_to(REPO)} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
