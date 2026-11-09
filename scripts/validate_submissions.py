#!/usr/bin/env python3
"""Validate the submission directories a pull request touched, as a comment.

Plan step A5. `.github/workflows/validate.yml` runs this; the logic is here
rather than in the workflow so that it can be tested, which the shape of the
answer needs -- deciding *which* directories a diff touched is where this can be
wrong in a way that reads as green.

**It executes nothing the submitter wrote.** The job installs this package and
then parses two kinds of file, `submission.yaml` and gzipped `id,prediction` CSV.
That is the whole security model of this submission format, it is worth more than
any feature that would erode it, and it is why the workflow needs no secret and no
network. Do not later teach this to import a module, unpickle weights or run a
notebook.

Two things are reported, and they are different kinds of finding:

**A submission that does not validate.** `gb_leaderboard.validate` collects every
problem before giving up, so one round trip teaches a contributor all of their
mistakes rather than the first. Reported verbatim.

**A published submission that was modified or removed.** `CONTRIBUTING.md` states
it as a rule: resubmission is a new directory, never an edit to an existing one,
because published results do not move. A submission is published when the base
branch's `results/results.json` holds rows for it; one that was never scored can
still be withdrawn or corrected.

Usage:
    scripts/validate_submissions.py --changed changed.txt --published base.json --report report.md
    scripts/validate_submissions.py submissions/2026-11-09-some-method

`--changed` reads `git diff --name-status --no-renames` output, one line per file,
or `-` for stdin. `--published` is the base branch's `results/results.json`;
without it, the checkout's own copy is read. Exit 0 when every touched submission
is valid, 1 when one is not.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUBMISSIONS = "submissions"

# Ahead of anything installed, for the reason the other scripts give.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import validate  # noqa: E402

# The comment is edited in place rather than added to, so the workflow that posts
# it needs a way to find the one it wrote last time.
MARKER = "<!-- gb-leaderboard: validate -->"

INTRO = (
    "`gb-leaderboard validate` ran on {count}. It downloads nothing and runs "
    "nothing from this pull request: it parses `submission.yaml` and gzipped "
    "`id,prediction` CSV, and that is the whole security model of this submission "
    "format."
)
NOTHING = (
    "No submission directory changed in this pull request, so there was nothing "
    "to validate."
)
FOOTER = (
    "Every problem is collected before the validator gives up, so a report lists "
    "all of them rather than the first. `gb-leaderboard validate "
    "submissions/<your-directory>` is the same check, and it runs offline: each "
    "scoring split's ID set is regenerated from a pinned row count rather than "
    "downloaded. Scoring happens on merge, not here."
)
IMMUTABLE = (
    "was modified rather than added, and its rows are published. Resubmission is "
    "a new directory, never an edit to an existing one, because published results "
    "do not move (CONTRIBUTING.md). Add a new directory with its own date and "
    "leave this one as it is."
)
REMOVED = (
    "was removed. Published results do not move, and a row in "
    "`results/results.json` whose submission is no longer in the repository can "
    "be checked against nothing."
)
WITHDRAWN = (
    "was removed before any of its rows were published, which is allowed."
)


@dataclass
class Touched:
    """One submission directory a diff touched, and how."""

    name: str
    added: list[str] = field(default_factory=list)
    edited: list[str] = field(default_factory=list)

    @property
    def path(self) -> str:
        return f"{SUBMISSIONS}/{self.name}"


def touched(lines) -> list[Touched]:
    """Parse `git diff --name-status` output into one entry per submission directory.

    A path is a submission's only when it sits *inside* a directory under
    `submissions/` -- `submissions/README.md` is the repository's own file and
    naming it as a malformed submission would be a confident wrong answer.

    Renames are handled although the workflow passes `--no-renames`: git reports
    them as `R100<TAB>old<TAB>new`, and treating the destination as an addition
    and the source as an edit is what the rule above means by a directory that
    moved.
    """
    found: dict[str, Touched] = {}

    def record(path: str, added: bool) -> None:
        parts = path.split("/")
        if len(parts) < 3 or parts[0] != SUBMISSIONS:
            return
        entry = found.setdefault(parts[1], Touched(parts[1]))
        (entry.added if added else entry.edited).append("/".join(parts[2:]))

    for line in lines:
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 2 or not fields[0]:
            continue
        status = fields[0][0]
        if status in ("R", "C") and len(fields) >= 3:
            record(fields[1], added=False)
            record(fields[2], added=True)
            continue
        record(fields[1], added=status == "A")

    return [found[name] for name in sorted(found)]


def published_submissions(path: Path) -> set[str]:
    """The submission directories with rows in a `results.json`, or none if unreadable."""
    if not path.is_file():
        return set()
    try:
        rows = json.loads(path.read_text(encoding="utf-8")).get("results", [])
    except json.JSONDecodeError:
        return set()
    return {row["submission"] for row in rows if "submission" in row}


def review(
    entries: list[Touched], root: Path, published: set[str] | None = None
) -> tuple[list[str], bool]:
    """The report body, and whether everything passed."""
    published = set() if published is None else published
    if not entries:
        return [NOTHING], True

    count = (
        "1 submission directory"
        if len(entries) == 1
        else f"{len(entries)} submission directories"
    )
    lines = [INTRO.format(count=f"the {count} this pull request touches"), ""]
    ok = True

    for entry in entries:
        directory = root / SUBMISSIONS / entry.name

        is_published = entry.name in published

        # A directory that is gone is only one finding, and it subsumes whatever
        # the diff said about the files inside it.
        if not directory.is_dir():
            if is_published:
                ok = False
                lines += [f"### `{entry.path}` — removed", "", f"`{entry.path}/` {REMOVED}", ""]
            else:
                lines += [f"### `{entry.path}` — withdrawn", "", f"`{entry.path}/` {WITHDRAWN}", ""]
            continue

        validated, problems = validate.check(directory)
        labels = []
        if problems:
            labels.append(f"{len(problems)} problem(s)")
        if entry.edited and is_published:
            labels.append("modified, not added")
        ok = ok and not labels
        lines += [f"### `{entry.path}` — {' · '.join(labels) if labels else 'ok'}", ""]

        if problems:
            lines += ["```text", validate.report(problems), "```", ""]
        else:
            assert validated is not None
            n_benchmarks = len({item.benchmark_id for item in validated.entries})
            lines += [
                f"{len(validated.entries)} scoring splits across {n_benchmarks} "
                f"Core Set benchmarks · {validated.n_runs} run(s) · "
                f"{validated.n_ids:,} ids per run",
                "",
            ]

        if entry.edited and is_published:
            lines += [
                f"`{entry.path}/` {IMMUTABLE}",
                "",
                "Files it changed or removed:",
                *[f"- `{name}`" for name in sorted(entry.edited)],
                "",
            ]

    lines.append(FOOTER)
    return lines, ok


def markdown(
    entries: list[Touched], root: Path, published: set[str] | None = None
) -> tuple[str, bool]:
    """The whole comment, marker included."""
    body, ok = review(entries, root, published)
    return "\n".join([MARKER, "## Submission validator", "", *body]).rstrip() + "\n", ok


def _from_changed(source: str) -> list[Touched]:
    if source == "-":
        return touched(sys.stdin.readlines())
    return touched(Path(source).read_text(encoding="utf-8").splitlines())


def _from_paths(paths: list[str]) -> list[Touched]:
    """Directories named on the command line, as though the diff had added them."""
    entries = []
    for raw in paths:
        name = Path(raw.rstrip("/")).name
        entries.append(Touched(name, added=["submission.yaml"]))
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "paths",
        nargs="*",
        help="submission directories to validate, when there is no diff to read",
    )
    parser.add_argument(
        "--changed",
        metavar="FILE",
        help="`git diff --name-status --no-renames` output, or `-` for stdin",
    )
    parser.add_argument(
        "--published",
        metavar="FILE",
        help="the base branch's results/results.json (default: the checkout's own)",
    )
    parser.add_argument(
        "--report",
        metavar="FILE",
        help="write the markdown report here as well as to stdout",
    )
    parser.add_argument(
        "--root",
        metavar="DIR",
        default=None,
        help=f"the checkout the submissions are in (default: {REPO})",
    )
    args = parser.parse_args()

    if bool(args.changed) == bool(args.paths):
        parser.error("pass either --changed or one or more submission directories")

    root = REPO if args.root is None else Path(args.root)
    entries = _from_changed(args.changed) if args.changed else _from_paths(args.paths)
    published_path = (
        Path(args.published) if args.published else root / "results" / "results.json"
    )
    body, ok = markdown(entries, root, published_submissions(published_path))

    if args.report:
        Path(args.report).write_text(body, encoding="utf-8")
    print(body)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
