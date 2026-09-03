"""`gb-leaderboard build` — every submission, scored, in one file.

Walks `submissions/`, runs each directory through 2.4 and 2.5, and writes
`results/results.json`, which is committed. That file is the only input
`gb-leaderboard render` reads, so everything a published table says has to be in
it and nothing a published table says can be typed anywhere else.

Three properties, all of them load-bearing rather than tidy.

**It refuses to publish a row nobody else could reproduce.** Every scored row
records `truth_source`, and only `package` means the truth came from a corpus a
reader can fetch. `package+local_mirror` and `local_corpus` both mean a checkout on
a maintainer's machine. Without `--allow-local` an unpublishable row stops the
build; with it, the document may only be written somewhere the renderer does not
read. Both halves are enforced here rather than left to whoever runs the command,
because the difference between the two paths is the difference between a citable
number and an unverifiable one, and `results/README.md` has stated that rule since
before there was anything to write.

**It is deterministic.** Same submissions in, byte-identical JSON out, so `--check`
is a CI gate: a `results.json` that is not what the submissions build is a published
table disagreeing with the repository it was published from. Two consequences that
look like omissions and are not:

- *No build timestamp anywhere.* A row records `submitted`, which is the date in
  the submission's directory name and therefore a fact git holds, rather than
  `scored_at`, which is a wall clock and would make every build differ from the
  last. What replaces the timestamp is provenance — the scorer's version, the
  dataset version, the data package version, the `split_hash` and `truth_source`
  are all on the row, and those are what a reader needs to find the number again.
- *Rows are ordered by identity, not by score.* Benchmark, then scoring split, then
  the submission directory. Ranking is the renderer's job; if this file sorted by
  metric then one good submission would reshuffle a table's worth of diff and a
  reviewer would have to read all of it to find the one new line.

**One file, not one per benchmark.** Ten benchmarks and a handful of rows each does
not need sharding, and the renderer reads them all at once anyway. Revisit at a
hundred entries, not before.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import benchmarks, metrics, validate
from .errors import NotAvailableYet, Problem, SubmissionInvalid
from .score import score_submission

REPO = Path(__file__).resolve().parents[2]
SUBMISSIONS = REPO / "submissions"
RESULTS = REPO / "results" / "results.json"

# Where `--allow-local` is allowed to write, and the reason it is a second path
# rather than a field in the first one. `render` reads `results.json` and nothing
# else, so a file at this name cannot reach a published table by being overlooked;
# a flag inside `results.json` could. It is gitignored, because a row that is not
# publishable is not something to commit either.
LOCAL_RESULTS = REPO / "results" / "results.local.json"

# Bumped when a consumer written for the previous shape would misread this one.
SCHEMA_VERSION = 1

# The one value of `truth_source` that means a reader can fetch what the row was
# scored against. See `truth.py` for the other two and why they are distinct.
PUBLISHABLE_TRUTH = frozenset({"package"})

# Dropped from a scored row on the way into the published file.
#
# `scored_at` is a wall clock and would defeat `--check`; see the module
# docstring. `submission_path` is whatever path the caller happened to type, so
# two builds from different working directories would disagree about the same
# submission -- `submission`, the directory's own name, replaces it and is also
# what the renderer links to.
_DROPPED = ("scored_at", "submission_path")


def submission_dirs(root: Path | str | None = None) -> list[Path]:
    """Every submission directory under `root`, in directory-name order.

    Files are skipped, which is how `submissions/README.md` stays where it is. A
    dotted or underscored directory is skipped too, so a work-in-progress can sit
    in the tree as `_draft-something` without being published; anything else is a
    submission and is validated rather than ignored, because a directory silently
    passed over is a submission that never appears and nobody is told why.
    """
    root = SUBMISSIONS if root is None else Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    return sorted(
        (path for path in root.iterdir() if path.is_dir() and path.name[0] not in "._"),
        key=lambda path: path.name,
    )


def row(validated: validate.ValidatedSubmission, *, draws: int | None = None) -> dict:
    """One published result row: what `score` computed, minus the clock.

    `draws` is a passthrough so the suite can afford to run this end to end;
    `None` means the published default. It is safe to expose because the interval
    records its own seed and draw count, so a row built with fewer draws says so
    on its face rather than looking like a published one.
    """
    scored = score_submission(
        validated, draws=metrics.N_BOOTSTRAP if draws is None else draws
    )
    published = {key: value for key, value in scored.items() if key not in _DROPPED}
    published["submission"] = validated.directory
    published["submitted"] = validated.submitted
    return published


def build(root: Path | str | None = None, *, draws: int | None = None) -> dict:
    """Score every submission under `root` and return the document.

    Raises `SubmissionInvalid` naming every problem in every bad submission, so a
    maintainer with three broken directories learns about all three. Raises
    `NotAvailableYet` when the truth cannot be reached at all, which is not the
    submitter's fault and is a different exit code.

    An empty `submissions/` is not an error. It returns a document with no rows,
    which is what lets the tables be published empty -- every one of them still
    carries the QC line, and that is a measured floor a submission has to beat.
    """
    rows = [row(validated, draws=draws) for validated in validated_submissions(root)]
    # Identity, not score. See the module docstring.
    rows.sort(key=lambda r: (r["benchmark_id"], r["scoring_split"], r["submission"]))
    return {"schema_version": SCHEMA_VERSION, "results": rows}


def validated_submissions(root: Path | str | None = None) -> list[validate.ValidatedSubmission]:
    """Every submission under `root`, validated, or `SubmissionInvalid` for all of them.

    Every directory is validated before any is scored, and that order is the point
    rather than a detail. Scoring is what needs a corpus, so a build against an
    unreachable one would otherwise stop at the first submission and report `not
    available yet` while a malformed directory further down went unmentioned. The
    submitter's mistake outranks ours: exit 1 before exit 3, which is what
    `cli.py` says the codes mean.
    """
    root = SUBMISSIONS if root is None else root
    problems: list[Problem] = []
    validated: list[validate.ValidatedSubmission] = []
    for directory in submission_dirs(root):
        found_submission, found = validate.check(directory)
        if found:
            problems += [
                Problem(f"{directory.name}/{problem.where}", problem.message)
                for problem in found
            ]
            continue
        assert found_submission is not None
        validated.append(found_submission)

    if problems:
        raise SubmissionInvalid(str(Path(root)), problems)
    return validated


def membership(
    root: Path | str | None = None, path: Path | str | None = None
) -> tuple[list[str], list[str]]:
    """What `--check` can still establish when nothing can be scored.

    Returns `(orphaned, awaiting)`: rows in the committed file that no submission
    produces, and submissions the file has no row for. Validation is offline by
    construction -- the ID check regenerates from the pin -- so this answers on a
    checkout with no corpus, no package and no network, which is exactly where
    `build()` cannot.

    The asymmetry between the two is deliberate and is the prototype's own
    boundary (`Leaderboard_prototype_plan.md` section 5). An orphaned row is a
    defect however the build was run: it names a submission that is not in the
    repository, so nobody can check the number against anything. A submission with
    no row is the ordinary state of a merged entry that is waiting for a corpus a
    reader can fetch, and calling that stale would make the offline job red for as
    long as the prototype is honest about not publishing a score.
    """
    keys = {_key(_identity(validated)) for validated in validated_submissions(root)}
    rows = {_key(row) for row in published(path)}
    return sorted(rows - keys), sorted(keys - rows)


def published(path: Path | str | None = None) -> list[dict]:
    """The rows in the committed file, or none when there is no readable file.

    Tolerant on purpose, and only here: the caller is `membership()`, which runs
    where nothing can be scored and whose job is to report rather than to raise.
    `render.read_results()` is the strict reader, and it is the one a published
    table is built through.
    """
    path = RESULTS if path is None else Path(path)
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("results", [])
    except json.JSONDecodeError:
        return []


def unpublishable(document: dict) -> list[tuple[str, str]]:
    """`(submission, truth_source)` for every row a reader could not reproduce."""
    return [
        (row["submission"], row["truth_source"])
        for row in document["results"]
        if row["truth_source"] not in PUBLISHABLE_TRUTH
    ]


def render(document: dict) -> str:
    """The document as the bytes that get committed.

    `sort_keys` and a trailing newline: the file is reviewed as a diff, so the
    only thing that may move between two builds is a value that moved.
    """
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write(
    document: dict, path: Path | str | None = None, *, allow_local: bool = False
) -> Path:
    """Write the document, or refuse to.

    Two refusals, and the second one is the point. Without `allow_local` an
    unpublishable row stops the write. *With* it, the write is still refused if the
    destination is `results/results.json` -- the flag makes an unpublishable row
    inspectable, never publishable, and a maintainer who passes both the flag and
    the published path has asked for something this function does not do.
    """
    # Resolved here and not in the signature: a default captured at import time
    # is a default nothing can point somewhere else, which the suite has to.
    path = RESULTS if path is None else Path(path)
    offenders = unpublishable(document)
    if offenders:
        listed = ", ".join(f"{name} ({source})" for name, source in offenders)
        if not allow_local:
            raise NotAvailableYet(
                f"{len(offenders)} row(s) were scored against a corpus nobody else "
                f"can fetch and will not be published: {listed}. Only "
                f"truth_source `package` is publishable -- see results/README.md. "
                f"Pass --allow-local to write them to "
                f"{LOCAL_RESULTS.name} for inspection instead."
            )
        if path.resolve() == RESULTS.resolve():
            raise ValueError(
                f"--allow-local cannot write to {RESULTS.name}: that is the file "
                f"the renderer reads and the file that gets committed. It exists "
                f"so an unpublishable row can be looked at, not published. Rows "
                f"in question: {listed}."
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(document), encoding="utf-8")
    return path


def stale(document: dict, path: Path | str | None = None) -> str | None:
    """How the file on disk differs from what the submissions build, or `None`.

    Reports what moved rather than that something did. A count of rows gained and
    lost is a different event from a value changing on a row that was already
    there -- the first is a submission arriving, the second is the scorer or a pin
    having moved under a number that is already published.
    """
    path = RESULTS if path is None else Path(path)
    if not path.is_file():
        return f"{path.name} does not exist"

    wanted = render(document)
    on_disk = path.read_text(encoding="utf-8")
    if on_disk == wanted:
        return None

    try:
        committed = json.loads(on_disk)
    except json.JSONDecodeError as error:
        return f"{path.name} is not readable JSON: {error}"

    ours = {_key(row): row for row in document["results"]}
    theirs = {_key(row): row for row in committed.get("results", [])}
    gained = sorted(ours.keys() - theirs.keys())
    lost = sorted(theirs.keys() - ours.keys())
    moved = [
        f"{key}.{field}: committed {theirs[key].get(field)!r}, "
        f"the build says {ours[key].get(field)!r}"
        for key in sorted(ours.keys() & theirs.keys())
        for field in sorted(set(ours[key]) | set(theirs[key]))
        if ours[key].get(field) != theirs[key].get(field)
    ]

    parts = []
    if gained:
        parts.append(f"{len(gained)} row(s) not in the file: " + ", ".join(gained))
    if lost:
        parts.append(f"{len(lost)} row(s) the build does not produce: " + ", ".join(lost))
    if moved:
        parts.append(
            f"{len(moved)} value(s) moved:\n  " + "\n  ".join(moved[:20])
            + (f"\n  ... and {len(moved) - 20} more" if len(moved) > 20 else "")
        )
    if committed.get("schema_version") != document["schema_version"]:
        parts.append(
            f"schema_version is {committed.get('schema_version')!r} and this build "
            f"writes {document['schema_version']!r}"
        )
    # Equal content, different bytes: the file was edited by hand or written by
    # something other than `render`, and saying so is more useful than "no changes".
    return "; ".join(parts) if parts else f"{path.name} holds the same rows, formatted differently"


def _key(row: dict) -> str:
    return f"{row['benchmark_id']}[{row['scoring_split']}]/{row['submission']}"


def _identity(validated: validate.ValidatedSubmission) -> dict:
    """The three fields `_key` reads, off a submission that has not been scored."""
    return {
        "benchmark_id": validated.benchmark_id,
        "scoring_split": validated.scoring_split,
        "submission": validated.directory,
    }


def core_set_without_rows(document: dict) -> list[str]:
    """Which Core Set benchmarks have no row yet. Not an error; a fact to report."""
    scored = {row["benchmark_id"] for row in document["results"]}
    return [
        benchmark_id
        for benchmark_id in benchmarks.launch_set()
        if benchmark_id not in scored
    ]
