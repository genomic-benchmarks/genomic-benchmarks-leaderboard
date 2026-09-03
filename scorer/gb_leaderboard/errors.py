"""What a failure looks like.

A validation failure should be a diff, not a debate. So a problem carries where it
was found and what specifically was wrong, and the validator collects every problem
it can before giving up rather than stopping at the first — a contributor should
learn about four mistakes in one round trip, not four.

Four exit codes, and the distinction is the point. `1` is a real validation
failure: the submission is bad and the message says how. `2` is a usage error and
belongs to argparse. `3` is something this repository depends on not being
reachable — an unwritten command, or a corpus nobody can fetch — so CI can tell
`we cannot do this yet` from `your submission is wrong` without reading prose. `4`
is a committed generated file not being what its inputs build, which is neither of
the above: every submission can be good and the file still be from before the last
one arrived.
"""

from __future__ import annotations

from dataclasses import dataclass

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_USAGE = 2
EXIT_NOT_IMPLEMENTED = 3
EXIT_STALE = 4


@dataclass(frozen=True)
class Problem:
    """One thing wrong, and where.

    `where` is a path relative to the submission directory, or a dotted field name
    within `submission.yaml`. Rendered as `where: message`, so a reader can go
    straight to the file rather than searching for the phrase.
    """

    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


class SubmissionInvalid(Exception):
    """A submission failed validation. Carries every problem found."""

    def __init__(self, submission: str, problems: list[Problem]):
        self.submission = submission
        self.problems = problems
        count = len(problems)
        super().__init__(
            f"{submission}: {count} problem{'' if count == 1 else 's'}\n"
            + "\n".join(f"  {problem}" for problem in problems)
        )


class NotAvailableYet(RuntimeError):
    """Something this repository depends on is not reachable yet.

    Separate from `SubmissionInvalid` because it is never the submitter's fault,
    and separate from a bare `ImportError` because the message has to name the
    package, the call and the document that tracks it. A number computed against a
    stand-in must not be published as though it were computed against the package,
    so this is raised rather than warned wherever the difference would reach a
    published row.
    """
