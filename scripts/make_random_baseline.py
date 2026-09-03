#!/usr/bin/env python3
"""Write the maintainer random baseline: one submission per scoring split.

Plan step A6. The leaderboard launches with eleven tables, and eleven tables with
nothing in them is a mechanism rather than a leaderboard. This writes the first
entry in every one of them, through the project's own submission format, so the
result is at once the first row, the worked example `CONTRIBUTING.md` points at,
and a fixture `tests/test_submissions.py` runs the validator against.

**What it is.** One uniform draw in [0, 1] per sequence ID, from a stated seed. It
reads no sequence, fits nothing and has no parameters, so its AUROC is 0.5 and its
Spearman rho is 0 up to sampling noise. That is the floor: the number a method has
to clear before it has shown anything at all, and the one entry on a table whose
arithmetic a reader can check without running anything.

It is deliberately weaker than the floor the QC line above each table already
states. The strongest single probe separates the classes at AUROC 0.533 to 0.685
depending on the benchmark, and that is the interesting floor. This is the floor at
zero information, and carrying both is what makes the distance between them
legible.

**What it is not.** Not the 215 `qc_baseline` and `model_experiment` prediction
files in `GenBench2_paper`. Those are instrumentation -- a single-feature
classifier exists to measure separability, not to compete -- and publishing them
as entries would present them as methods somebody proposed. That was settled when
plan step 2.8 was withdrawn, and wanting rows does not reopen it.

**Why it needs no corpus.** The predictions depend on the scoring split's ID set
and on nothing else, and the ID scheme is positional, so the whole set regenerates
from `data/frozen_splits.csv`. This script therefore runs on any checkout with no
network, no data package and none of the 1.1 GB corpus -- which is also what lets
`--check` be a gate in the offline CI job rather than a maintainer command.

**Reproducing one file, exactly.** For run `r` of a split with `n` rows:

    numpy.random.default_rng(r).random(n)

taken in the split's own ID order and written to six decimal places. The same
three seeds are used on every split, which is why `seeds: [0, 1, 2]` in each
`submission.yaml` is literally the argument to pass.

Usage:
    scripts/make_random_baseline.py            # write the submission directories
    scripts/make_random_baseline.py --check    # exit 1 if a committed file is not
                                               # what these seeds produce
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
import textwrap
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SUBMISSIONS = REPO / "submissions"

# Ahead of anything installed, for the reason the regenerators give: a checkout
# should write its own files from its own pins rather than from site-packages.
sys.path.insert(0, str(REPO / "scorer"))

from gb_leaderboard import benchmarks  # noqa: E402

# The submission date, pinned rather than `date.today()`. It is half of every
# directory name and it is published as a column, so a second run of this script
# must not move it -- a resubmission is a new directory, never a renamed one.
DATE = "2026-09-04"

METHOD_SLUG = "random-baseline"
METHOD_NAME = "Random baseline"

# One seed per run, and the seed is the argument to `default_rng`. Three rather
# than one because the method is stochastic and that is the whole of what it is:
# the seed standard deviation reported beside the mean is how far pure noise
# wobbles on this split, which is worth reading next to the bootstrap interval
# and is not the same quantity.
SEEDS = (0, 1, 2)

# Six decimal places. Enough that no two draws collide and ties never have to be
# broken by row order, which would make AUROC depend on the ID order.
PLACES = 6

# What the predictions were made against. Not the data package -- this method
# never loads a split -- but the ID sets in `data/frozen_splits.csv`, which
# `scripts/regenerate_frozen_splits.py` wrote from this build of the package.
# The field is required on every submission and a version that names something
# real is better than one that names the method's own indifference to it.
DATA_PACKAGE_VERSION = "0.0.1"

AUTHORS = ("Katarina Gresova",)
CONTACT = "katarina.gresova@mdc-berlin.de"
CODE_URL = (
    "https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard"
    "/blob/main/scripts/make_random_baseline.py"
)

NOTES = (
    "Uniform draws in [0, 1] from numpy.random.default_rng(seed).random(n_rows), "
    "taken in the scoring split's own ID order, one file per seed. The method "
    "reads no sequence, fits nothing and has no parameters, so its AUROC is 0.5 "
    "and its Spearman rho is 0 up to sampling noise. It is here as the floor a "
    "method has to clear before it has shown anything at all, and as the worked "
    "example of the submission format. score_scale is unbounded rather than "
    "probability because a uniform draw is not a calibrated probability: only the "
    "rank-based public metric means anything on it, and the metrics that read the "
    "values rather than their ranks are declined with that reason recorded."
)

HEADER = """\
# Generated by scripts/make_random_baseline.py -- regenerate rather than edit.
# What this method is, and what it is deliberately not, is in that script's
# header. The three prediction files beside this one are three seeds of the same
# uniform draw and carry no information about the sequences at all.
"""


def slug(text: str) -> str:
    """`GUE_v2:transcription_factor_prediction_mouse_2` -> the same, sluggable.

    The directory name is the submission's published identity and the validator
    holds it to lower-case alphanumerics with single hyphens, so a benchmark ID
    reaches it through here rather than by being retyped.
    """
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def directory_name(benchmark_id: str, split: str) -> str:
    """The submission directory for one scoring split.

    The split is in the name on every benchmark rather than only on the one with
    a choice. `AGO2_eCLIP_Manakov2022` renders as two tables and would otherwise
    be the only pair of directories that had to be told apart by reading inside
    them, and a naming rule with one exception is a naming rule nobody applies.
    """
    return f"{DATE}-{METHOD_SLUG}-{slug(benchmark_id)}-{slug(split)}"


def submission_yaml(benchmark: benchmarks.Benchmark, split: benchmarks.Split) -> str:
    """The `submission.yaml` for one scoring split, as text.

    Written as text rather than dumped, because a submission is a file a
    contributor reads as an example. Block style, comments intact, and the two
    values that could drift -- the benchmark's own scoring split and the major
    version the corpus is frozen at -- come off the pin rather than being typed.
    """
    seeds = "\n".join(f"  - {seed}" for seed in SEEDS)
    # Folded rather than one long line: a folded scalar joins its lines with
    # single spaces, so the text a reader sees is wrapped and the value the
    # parser sees is unchanged. This file is read as an example before it is
    # read as data.
    # `break_on_hyphens` off: a fold joins its lines with a space, so a break
    # inside `rank-based` would reach the parser as `rank- based`.
    notes = textwrap.fill(
        NOTES,
        width=76,
        initial_indent="  ",
        subsequent_indent="  ",
        break_on_hyphens=False,
    )
    authors = "\n".join(f"  - {author}" for author in AUTHORS)
    return f"""{HEADER}
benchmark_id: {benchmark.benchmark_id}
scoring_split: {split.split}
dataset_version: {split.major_version}
data_package_version: {DATA_PACKAGE_VERSION}

method_name: {METHOD_NAME}
authors:
{authors}
contact: {CONTACT}
code_url: {CODE_URL}

submission_type: maintainer_baseline
param_count: 0
training_data: none
pretraining_corpus: none

score_scale: unbounded
runs: {len(SEEDS)}
seeds:
{seeds}

notes: >-
{notes}
"""


def prediction_lines(split: benchmarks.Split, seed: int) -> list[str]:
    """One run's `id,prediction` rows, in the split's own ID order.

    The draw is taken in one call and then zipped against the IDs, so the value at
    a given row is a property of the seed and the row count alone. Drawing inside
    the loop would make it a property of the iteration order as well, and the file
    would stop being reproducible from the two numbers this script publishes.
    """
    values = np.random.default_rng(seed).random(split.n_rows)
    lines = ["id,prediction"]
    lines += [
        f"{identifier},{value:.{PLACES}f}"
        for identifier, value in zip(split.iter_ids(), values)
    ]
    return lines


def _write_gz(path: Path, lines: list[str]) -> None:
    """Write gzipped text with no timestamp and no stored filename.

    Both default to something that changes between two runs of the same script,
    and a generated file that is committed should differ only when its content
    does.
    """
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    with path.open("wb") as handle:
        with gzip.GzipFile(fileobj=handle, mode="wb", compresslevel=9, mtime=0) as gz:
            gz.write(payload)


def _read_gz(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return handle.read().splitlines()


def scoring_splits() -> list[tuple[benchmarks.Benchmark, benchmarks.Split]]:
    """Every scoring split the leaderboard publishes a table for, in Core Set order."""
    pairs = []
    for benchmark_id in benchmarks.launch_set():
        benchmark = benchmarks.get(benchmark_id)
        for name in benchmark.scoring_splits:
            pairs.append((benchmark, benchmark.scoring_split(name)))
    return pairs


def write(root: Path) -> list[Path]:
    """Write every submission directory and return them."""
    written = []
    for benchmark, split in scoring_splits():
        directory = root / directory_name(benchmark.benchmark_id, split.split)
        (directory / "predictions").mkdir(parents=True, exist_ok=True)
        (directory / "submission.yaml").write_text(
            submission_yaml(benchmark, split), encoding="utf-8"
        )
        for run, seed in enumerate(SEEDS):
            _write_gz(
                directory / "predictions" / f"run_{run}.csv.gz",
                prediction_lines(split, seed),
            )
        written.append(directory)
    return written


def drift(root: Path) -> list[str]:
    """How the committed submissions differ from what these seeds produce.

    Content, not bytes: two zlib builds can compress the same rows differently and
    a report that said so would be reporting on the compressor. What is checked is
    every line of every prediction file and the whole of every `submission.yaml`.
    """
    problems: list[str] = []
    expected: set[str] = set()

    for benchmark, split in scoring_splits():
        name = directory_name(benchmark.benchmark_id, split.split)
        expected.add(name)
        directory = root / name
        if not directory.is_dir():
            problems.append(f"{name}/ is missing")
            continue

        document = directory / "submission.yaml"
        wanted = submission_yaml(benchmark, split)
        if not document.is_file():
            problems.append(f"{name}/submission.yaml is missing")
        elif document.read_text(encoding="utf-8") != wanted:
            problems.append(f"{name}/submission.yaml is not what this script writes")

        for run, seed in enumerate(SEEDS):
            path = directory / "predictions" / f"run_{run}.csv.gz"
            if not path.is_file():
                problems.append(f"{name}/predictions/run_{run}.csv.gz is missing")
                continue
            found = _read_gz(path)
            wanted_lines = prediction_lines(split, seed)
            if found == wanted_lines:
                continue
            if len(found) != len(wanted_lines):
                problems.append(
                    f"{name}/predictions/run_{run}.csv.gz has {len(found)} line(s), "
                    f"seed {seed} on {split.n_rows} rows writes {len(wanted_lines)}"
                )
                continue
            first = next(
                index
                for index, (a, b) in enumerate(zip(found, wanted_lines))
                if a != b
            )
            problems.append(
                f"{name}/predictions/run_{run}.csv.gz line {first + 1} is "
                f"{found[first]!r}, seed {seed} writes {wanted_lines[first]!r}"
            )

    # A directory this script no longer writes but that is still committed. It
    # would keep being scored and published under a method name whose generator
    # does not produce it, which is the drift that would be hardest to notice.
    for directory in sorted(root.glob(f"{DATE}-{METHOD_SLUG}-*")):
        if directory.is_dir() and directory.name not in expected:
            problems.append(
                f"{directory.name}/ is committed and this script does not write it"
            )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 naming every file that is not what these seeds produce",
    )
    parser.add_argument(
        "--submissions",
        metavar="DIR",
        default=None,
        help=f"where to write (default: {SUBMISSIONS})",
    )
    args = parser.parse_args()
    root = SUBMISSIONS if args.submissions is None else Path(args.submissions)

    if args.check:
        problems = drift(root)
        if not problems:
            print(
                f"{len(scoring_splits())} submission(s): "
                f"what seeds {', '.join(str(seed) for seed in SEEDS)} produce"
            )
            return 0
        print(
            f"{len(problems)} committed file(s) are not what "
            f"scripts/make_random_baseline.py writes:",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    root.mkdir(parents=True, exist_ok=True)
    for directory in write(root):
        print(directory.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
