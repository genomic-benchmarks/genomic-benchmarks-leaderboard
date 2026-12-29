"""The `gb-leaderboard` command line interface.

Five subcommands, in the order a submission moves through them:

    gb-leaderboard validate   # schema, ID set, numeric predictions
    gb-leaderboard score      # public + secondary metrics, bootstrap CIs
    gb-leaderboard build      # walk submissions/, write results/results.json
    gb-leaderboard render     # results.json -> RESULTS.md and the README table
    gb-leaderboard site       # results.json -> the web page, in site/

The exit codes carry a distinction the messages would otherwise have to make on
their own: 1 means the submission is bad, 3 means this repository cannot do it yet
— most often a corpus nobody else can fetch — and 4 means a committed generated
file is not what its inputs build. `errors.py` states all four.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .errors import (
    EXIT_INVALID,
    EXIT_NOT_IMPLEMENTED,
    EXIT_OK,
    EXIT_STALE,
    EXIT_USAGE,
    NotAvailableYet,
    SubmissionInvalid,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gb-leaderboard",
        description="Validate, score and publish Genomic Benchmarks leaderboard submissions.",
    )
    parser.add_argument("--version", action="version", version=f"gb-leaderboard {__version__}")
    sub = parser.add_subparsers(
        dest="command", metavar="{validate,score,build,render,site}"
    )

    p_validate = sub.add_parser(
        "validate",
        help="check one submission directory against the schema and the scoring split",
    )
    p_validate.add_argument(
        "submission",
        help="path to a submissions/<YYYY-MM-DD>-<method-slug>/ directory",
    )

    p_score = sub.add_parser("score", help="score one validated submission")
    p_score.add_argument("submission", help="path to a submission directory")
    p_score.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="write the result row to stdout as JSON rather than as a summary",
    )
    p_score.add_argument(
        "--against",
        metavar="SUBMISSION",
        help=(
            "a second submission; adds a paired bootstrap on the difference for "
            "every scoring split, which is the only honest way to read one entry "
            "as beating another"
        ),
    )

    p_build = sub.add_parser(
        "build", help="score every submission and write results/results.json"
    )
    p_build.add_argument(
        "--submissions",
        metavar="DIR",
        default=None,
        help="where the submission directories are (default: submissions/)",
    )
    p_build.add_argument(
        "--out",
        metavar="FILE",
        default=None,
        help="where to write (default: results/results.json)",
    )
    p_build.add_argument(
        "--check",
        action="store_true",
        help=(
            "write nothing; exit 4 saying what moved if the committed file is not "
            "what the submissions build"
        ),
    )
    p_build.add_argument(
        "--allow-local",
        action="store_true",
        help=(
            "keep rows scored against a maintainer's checkout, and write them to "
            "results/results.local.json, which the renderer does not read. Never "
            "to the published file"
        ),
    )

    p_render = sub.add_parser(
        "render",
        help="turn results/results.json into RESULTS.md and the README table",
    )
    p_render.add_argument(
        "--check",
        action="store_true",
        help=(
            "write nothing; exit 4 if either published file is not what "
            "results.json renders"
        ),
    )

    p_site = sub.add_parser(
        "site",
        help="turn results/results.json into the web page GitHub Pages serves",
    )
    p_site.add_argument(
        "--out",
        metavar="DIR",
        default=None,
        help="where to write the page and its assets (default: site/, not committed)",
    )

    return parser


def _validate(path: str) -> int:
    from .validate import check, report

    validated, problems = check(path)
    if problems:
        print(f"{path}: {len(problems)} problem(s)", file=sys.stderr)
        print(report(problems), file=sys.stderr)
        return EXIT_INVALID
    assert validated is not None
    n_benchmarks = len({entry.benchmark_id for entry in validated.entries})
    print(
        f"{path}: ok — {len(validated.entries)} scoring splits across "
        f"{n_benchmarks} benchmarks, {validated.n_runs} run(s), "
        f"{validated.n_ids:,} ids per run"
    )
    return EXIT_OK


def _score(path: str, against: str | None, as_json: bool) -> int:
    from .score import score_submission, summarise
    from .validate import check, report

    validated, problems = check(path)
    if problems:
        print(f"{path}: {len(problems)} problem(s)", file=sys.stderr)
        print(report(problems), file=sys.stderr)
        return EXIT_INVALID
    assert validated is not None

    other = None
    if against is not None:
        other, other_problems = check(against)
        if other_problems:
            print(f"{against}: {len(other_problems)} problem(s)", file=sys.stderr)
            print(report(other_problems), file=sys.stderr)
            return EXIT_INVALID

    rows = score_submission(validated, against=other)
    if as_json:
        json.dump(rows, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print(summarise(rows))
    return EXIT_OK


def _build(
    submissions: str | None, out: str | None, check: bool, allow_local: bool
) -> int:
    from . import build as build_module

    root = build_module.SUBMISSIONS if submissions is None else submissions

    try:
        document = build_module.build(root)
    except SubmissionInvalid as invalid:
        print(
            f"{invalid.submission}: {len(invalid.problems)} problem(s)", file=sys.stderr
        )
        for problem in invalid.problems:
            print(f"  {problem}", file=sys.stderr)
        return EXIT_INVALID
    except NotAvailableYet as unavailable:
        # Only `--check` has anything left to do without a corpus. A build that
        # was asked to write a file has to reach the truth, and saying so with
        # exit 3 is the whole point of that code.
        if not check:
            raise
        return _check_membership(root, unavailable)

    rows = document["results"]

    if check:
        # Against the published file always, whatever --allow-local would have
        # written. There is nothing to check about a file that is not committed.
        difference = build_module.stale(document, build_module.RESULTS)
        if difference is None:
            print(f"{build_module.RESULTS.name}: up to date — {len(rows)} row(s)")
            return EXIT_OK
        print(
            f"{build_module.RESULTS.name} is not what submissions/ builds: "
            f"{difference}\n"
            f"  run `gb-leaderboard build` and commit the result.",
            file=sys.stderr,
        )
        return EXIT_STALE

    default_out = build_module.LOCAL_RESULTS if allow_local else build_module.RESULTS
    written = build_module.write(
        document, default_out if out is None else out, allow_local=allow_local
    )
    print(f"{written}: {len(rows)} row(s)")
    missing = build_module.core_set_without_rows(document)
    if missing:
        # Stated rather than warned: an empty table is a launch state, and it
        # still carries its QC line.
        print(
            f"  {len(missing)} Core Set benchmark(s) with no entry: "
            f"{', '.join(missing)}"
        )
    return EXIT_OK


def _check_membership(root: str, unavailable: NotAvailableYet) -> int:
    """`build --check` on a checkout that cannot score, which is most of them.

    Every published number needs a corpus, so on a fork's pull request nothing can
    be recomputed and the gate has to say what it did check rather than pass
    quietly. What survives is membership: `results.json` may hold no row that no
    submission produces. The other direction is not a failure: a merged submission
    with no row yet is waiting for `score.yml` to score it.
    """
    from . import build as build_module

    orphaned, awaiting = build_module.membership(root)
    if orphaned:
        print(
            f"{build_module.RESULTS.name} holds {len(orphaned)} row(s) that no "
            f"submission produces: {', '.join(orphaned)}\n"
            f"  Published results do not move, so a row whose submission is not in "
            f"the repository cannot be checked against anything.",
            file=sys.stderr,
        )
        return EXIT_STALE

    unscored = sorted({key.rsplit("/", 1)[1] for key in awaiting})
    print(
        f"{build_module.RESULTS.name}: {len(build_module.published())} published row(s), "
        f"{len(unscored)} submission(s) not scored yet ({len(awaiting)} row(s))"
    )
    # Loud rather than silent, for the reason the `contract` job in ci.yml gives
    # about a skip: a check that ran against nothing must not read as one that
    # passed. Only the first line of the reason — the rest names install routes
    # that are not this job's to take.
    print(
        f"  Nothing was scored, so no published value was recompared: "
        f"{str(unavailable).splitlines()[0]}"
    )
    for name in unscored:
        print(f"    awaiting a score: {name}")
    return EXIT_OK


def _render(check: bool) -> int:
    from . import render as render_module

    document = render_module.read_results()

    if check:
        difference = render_module.stale(document)
        if difference is None:
            print("RESULTS.md and README.md: up to date")
            return EXIT_OK
        print(
            f"the published tables are not what results.json renders: "
            f"{difference}\n"
            f"  run `gb-leaderboard render` and commit the result.",
            file=sys.stderr,
        )
        return EXIT_STALE

    for written in render_module.write(document):
        print(written)
    return EXIT_OK


def _site(out: str | None) -> int:
    from . import page as page_module

    print(page_module.write(out=out))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help(sys.stderr)
        return EXIT_USAGE

    try:
        if args.command == "validate":
            return _validate(args.submission)
        if args.command == "score":
            return _score(args.submission, args.against, args.as_json)
        if args.command == "build":
            return _build(args.submissions, args.out, args.check, args.allow_local)
        if args.command == "render":
            return _render(args.check)
        return _site(args.out)
    except NotAvailableYet as error:
        # Never the submitter's fault, so it must not read as a validation
        # failure. The two things that raise it are a corpus nobody can fetch and
        # a data package that is not installed, and from CI's point of view both
        # are "not yet" rather than "wrong".
        print(f"gb-leaderboard {args.command}: {error}", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED


if __name__ == "__main__":
    raise SystemExit(main())
