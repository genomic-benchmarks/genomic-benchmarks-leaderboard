#!/usr/bin/env python3
"""Rewrite `qc/dataset_level_summary.csv` from a published `dataset_audit` run.

The audit that produced these numbers runs in `GenBench2_paper` and writes into a
`runs/` tree that is gitignored there, so a committed copy in this repository is
the only version a site build can rely on. Step 4.3 asks for exactly that: copy
the rollup in, record the run label it came from, and render from the copy so a
Zenodo outage or a missing checkout cannot fail a build.

**This one cannot run in CI, and that is the difference from the other two.**
`regenerate_core_set.py` and `regenerate_frozen_splits.py` read
`genomic-benchmarks-data`, which the `contract` job installs, so `--check` there
is a real gate. The audit output is not in that package and its source is a
private repository no runner can reach. So `--check` here is a maintainer
command: it exits 2 when it cannot see the run, rather than reporting no drift
against nothing.

**Regenerate rather than edit**, the same rule as the pins. `gb_leaderboard.qc`
recomputes `overall_verdict` and `worst_class_flag` from the ten flags beside
them on every read, so a hand edit that moved a flag and left the summaries alone
is a build that stops rather than a panel that disagrees with itself.

The snapshot is a projection, not a copy: 30 of the rollup's 42 columns, because
the other twelve are facets the registry already carries and two copies of
`task_category` are two copies that can disagree. `qc/README.md` lists them.

Usage:
    scripts/regenerate_qc_snapshot.py --source PATH   # rewrite the snapshot
    scripts/regenerate_qc_snapshot.py --check         # exit 1 if it has drifted

PATH may be the rollup CSV, the run directory that holds it, or a
`GenBench2_paper` checkout; `$GB_LEADERBOARD_AUDIT_RUN` is used when it is
omitted. The run label is read off whichever directory the `published` symlink
resolves to, so it records the run that was actually copied.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SNAPSHOT = REPO / "qc" / "dataset_level_summary.csv"
PROVENANCE = REPO / "qc" / "provenance.json"

# Ahead of anything installed, for the reason the other regenerators give: a
# checkout should refresh its own files rather than read one out of site-packages.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import qc  # noqa: E402

PIPELINE = "dataset_audit"
ROLLUP = Path("runs") / PIPELINE / "published" / "audit" / "dataset_level_summary.csv"
ENV_VAR = "GB_LEADERBOARD_AUDIT_RUN"


class SourceUnreachable(RuntimeError):
    """The audit run is not where we were told to look."""


def locate(source: str | None) -> Path:
    """The rollup CSV, from a CSV, a run directory or a repository checkout."""
    if not source:
        raise SourceUnreachable(
            f"no audit run given. Pass --source, or set ${ENV_VAR} to a "
            f"GenBench2_paper checkout, to the published run directory, or to "
            f"{ROLLUP.name} itself. There is nothing to read it from otherwise: "
            f"the audit's runs/ tree is gitignored upstream and its summary "
            f"tables are not in genomic-benchmarks-data."
        )
    path = Path(source).expanduser()
    candidates = [path, path / "audit" / ROLLUP.name, path / ROLLUP]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SourceUnreachable(
        f"{path} holds no {ROLLUP.name}. Looked at:\n  "
        + "\n  ".join(str(c) for c in candidates)
    )


def run_label(rollup: Path) -> str:
    """The name of the run directory, after following `published`.

    Read off the resolved path rather than off the symlink, because `published`
    is a pointer and the label is what a reader needs to find the run again.
    """
    # <run>/audit/dataset_level_summary.csv -> <run>
    return rollup.resolve().parent.parent.name


def read_rollup(rollup: Path) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    with rollup.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), tuple(reader.fieldnames or ())


def render(rows: list[dict[str, str]]) -> str:
    """The snapshot file's text for these panels."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(qc.SNAPSHOT_COLUMNS)
    for row in rows:
        writer.writerow([row[column] for column in qc.SNAPSHOT_COLUMNS])
    return buffer.getvalue()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        default=os.environ.get(ENV_VAR),
        help=f"the audit run to copy from; defaults to ${ENV_VAR}",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report drift and exit 1 instead of rewriting the snapshot",
    )
    args = parser.parse_args()

    try:
        rollup = locate(args.source)
    except SourceUnreachable as exc:
        print(f"regenerate_qc_snapshot: {exc}", file=sys.stderr)
        return 2

    rows, columns = read_rollup(rollup)
    try:
        projected = qc.project(rows)
    except qc.SnapshotInvalid as exc:
        print(f"regenerate_qc_snapshot: {exc}", file=sys.stderr)
        return 2

    label = run_label(rollup)
    source_sha256 = digest(rollup)

    pinned: list[dict[str, str]] = []
    recorded: dict = {}
    if SNAPSHOT.exists():
        with SNAPSHOT.open(encoding="utf-8", newline="") as handle:
            pinned = list(csv.DictReader(handle))
    if PROVENANCE.exists():
        recorded = json.loads(PROVENANCE.read_text(encoding="utf-8"))

    drift = qc.snapshot_drift(projected, pinned) if pinned else "the snapshot is absent"
    # Reported even when no rendered value moved. A re-run that changed only
    # dropped columns still means the committed provenance names a run that is no
    # longer the published one, and provenance nobody refreshed is provenance
    # nobody can trust.
    stale = [
        f"{field}: recorded {recorded.get(field)!r}, the run says {value!r}"
        for field, value in (
            ("run_label", label),
            ("source_sha256", source_sha256),
        )
        if recorded.get(field) != value
    ]

    if drift is None and not stale:
        print(
            f"regenerate_qc_snapshot: {SNAPSHOT.name} states run {label}, "
            f"{len(projected)} datasets, clear"
        )
        return 0

    for line in ([drift] if drift else []) + stale:
        print(f"regenerate_qc_snapshot: {line}", file=sys.stderr)

    if args.check:
        print(
            "regenerate_qc_snapshot: run without --check to rewrite the "
            "snapshot, then read the diff before committing it.",
            file=sys.stderr,
        )
        return 1

    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(render(projected), encoding="utf-8")
    PROVENANCE.write_text(
        json.dumps(
            {
                "pipeline": PIPELINE,
                "run_label": label,
                "source": str(ROLLUP).replace(os.sep, "/"),
                "source_sha256": source_sha256,
                "source_rows": len(rows),
                "source_columns": len(columns),
                "snapshot_rows": len(projected),
                "snapshot_columns": len(qc.SNAPSHOT_COLUMNS),
                "snapshotted": datetime.date.today().isoformat(),
                "generated_by": "scripts/regenerate_qc_snapshot.py",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    qc.panels.cache_clear()
    qc.provenance.cache_clear()
    print(
        f"regenerate_qc_snapshot: rewrote {SNAPSHOT.relative_to(REPO)} and "
        f"{PROVENANCE.relative_to(REPO)} from run {label}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
