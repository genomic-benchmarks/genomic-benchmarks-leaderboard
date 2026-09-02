"""The `gb-leaderboard` command line interface.

The three subcommands are wired here and implemented in later steps. Each one exits
with EXIT_NOT_IMPLEMENTED and names the step that fills it in, so the skeleton is
runnable and self-describing rather than a traceback.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__

# Distinct from argparse's own 2 (usage error) and from 1 (a real validation failure),
# so a caller — and CI — can tell "this command does not exist yet" apart from "this
# submission is bad".
EXIT_NOT_IMPLEMENTED = 3

_PENDING = {
    "validate": (
        "2.4",
        "check submission.yaml against schemas/submission.schema.json, that the "
        "prediction IDs match the scoring split's ID set exactly, and that every "
        "prediction is numeric and finite",
    ),
    "score": (
        "2.5",
        "resolve the benchmark through gbd at an explicit version and scoring split, "
        "join predictions to truth on the ID column, and compute the public and "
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help(sys.stderr)
        return 2

    return _pending(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
