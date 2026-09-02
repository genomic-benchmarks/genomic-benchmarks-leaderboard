"""The `gb-leaderboard` command line interface.

Three subcommands, in the order a submission moves through them:

    gb-leaderboard validate   # 2.4 — schema, ID set, numeric predictions
    gb-leaderboard score      # 2.5 — public + secondary metrics, bootstrap CIs
    gb-leaderboard build      # 2.7 — walk submissions/, write results/results.json

`score` and `build` are not written yet and exit 3 naming the step that fills each
in, so "this command does not exist yet" stays distinguishable from "your
submission is bad" (exit 1) and from a usage error (exit 2).
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .errors import (
    EXIT_INVALID,
    EXIT_NOT_IMPLEMENTED,
    EXIT_OK,
    EXIT_USAGE,
    NotAvailableYet,
)

_PENDING = {
    "score": (
        "2.5",
        "resolve the benchmark through gbd at an explicit version and scoring "
        "split, join predictions to truth on the ID, and compute the public and "
        "secondary metrics with bootstrap confidence intervals",
    ),
    "build": (
        "2.7",
        "walk submissions/, score everything, and write results/results.json",
    ),
}


def _pending(command: str) -> int:
    step, what = _PENDING[command]
    print(
        f"gb-leaderboard {command}: not implemented yet.\n"
        f"  step {step} fills this in — it will {what}.\n"
        f"  see Leaderboard_plan.html, step {step}.",
        file=sys.stderr,
    )
    return EXIT_NOT_IMPLEMENTED


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gb-leaderboard",
        description="Validate, score and publish Genomic Benchmarks leaderboard submissions.",
    )
    parser.add_argument("--version", action="version", version=f"gb-leaderboard {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="{validate,score,build}")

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

    sub.add_parser("build", help="score every submission and write results/results.json")

    return parser


def _validate(path: str) -> int:
    from .validate import check, report

    validated, problems = check(path)
    if problems:
        print(f"{path}: {len(problems)} problem(s)", file=sys.stderr)
        print(report(problems), file=sys.stderr)
        return EXIT_INVALID
    assert validated is not None
    print(
        f"{path}: ok — {validated.benchmark_id} "
        f"[{validated.scoring_split}] {len(validated.runs)} run(s), "
        f"{validated.split.n_rows} ids"
    )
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
        return _pending(args.command)
    except NotAvailableYet as error:
        # Never the submitter's fault, so it must not read as a validation
        # failure. Exit 3, the same code as an unimplemented command, because
        # from CI's point of view that is what it is.
        print(f"gb-leaderboard {args.command}: {error}", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED


if __name__ == "__main__":
    raise SystemExit(main())
