#!/usr/bin/env python3
"""Read the pins back out of an installed wheel.

`gb_leaderboard` reaches its four data files through `importlib.resources`, and
whether those files are in the wheel is decided by `[tool.setuptools.package-data]`
in pyproject.toml — a list of four names rather than a glob, deliberately, so that
a fifth file cannot ship by accident. The cost of naming them is that one can be
left out, and no test can catch it: pytest puts `scorer/` on the path, so every
test reads the files out of the source tree whether or not the build copied them.
A missing entry is a package that installs, imports, and raises on the first call
to `registry()`.

So this is the check that has to run against an installed wheel, and it reads the
pins the only way that proves anything — through the public calls that a scorer
makes, on a path where the source tree is not.

The counts live here rather than in the workflow file so that they sit next to
the calls that read them, and so that one command reproduces a CI failure. They
are also what a truncated file fails: a half-copied CSV still parses, still
builds a registry, and is only wrong by being short. `tests/test_benchmarks.py`
names no counts on purpose — that rule is about the suite, where a count is a
second copy of the pin. Here it is the check.

Refuses a source-tree import rather than working around it. A check that passes
by reading the very files it was meant to prove were copied proves nothing:

    python -m build --wheel --outdir dist .
    pip install dist/*.whl
    cd "$(mktemp -d)" && python /path/to/scripts/check_wheel.py
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import textwrap
import traceback
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent

MODULE = "gb_leaderboard"

# The corpus as `data/frozen_splits.csv` and `data/dataset_info_snapshot.csv`
# describe it, which is also what the data package's own wheel check counts.
BENCHMARKS = 93
SPLITS = 234

# The Core Set, as `data/core_set.csv` pins it. Whether it is still the package's
# Core Set is a different question, asked by tests/test_contract.py against an
# installed genomic-benchmarks-data; this only asks whether the pin arrived.
LAUNCH_SET = 10
FIRST_LAUNCH_MEMBER = "GUE_v2:transcription_factor_prediction_mouse_2"

CONFIG_SECTIONS = {"corpus", "scoring", "positive_label"}


class Report:
    """Collects failures so one run reports every one of them."""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def require(self, condition: object, message: str) -> None:
        """Record `message` unless `condition` holds."""
        if not condition:
            self.failures.append(message)


def load(module: str):
    """Import the installed package, refusing the source tree.

    The package sits under `scorer/` rather than at the root of the checkout, so
    the case this catches is not a stray working directory: it is an editable
    install, or `scorer/` on PYTHONPATH — which is how the test suite runs, and so
    the state a developer's machine is most likely to be in.

    Located before it is imported, rather than after. Importing first and reading
    `__file__` back would refuse the same cases, but only once the source tree had
    already answered — and by then the interesting failure has been hidden by a
    call that succeeded for the wrong reason.
    """
    spec = importlib.util.find_spec(module)

    if spec is None:
        raise SystemExit(
            f"{module} is not installed. This reads what a built wheel carries, so "
            f"there has to be one: `python -m build --wheel` and install it first."
        )

    if spec.origin is None:
        raise SystemExit(
            f"{module} resolves to a namespace package with no __init__.py, at "
            f"{list(spec.submodule_search_locations)}. That is a directory shadowing "
            f"the installed package, not the installed package."
        )

    location = Path(spec.origin).resolve()

    if REPOSITORY in location.parents:
        raise SystemExit(
            f"{module} resolves to {location}, inside the repository at {REPOSITORY}. "
            f"This has to read an installed wheel, so run it from outside the "
            f"checkout — `cd \"$(mktemp -d)\"` and give this script an absolute path."
        )

    return importlib.import_module(f"{module}.benchmarks")


def check_registry(benchmarks, report: Report) -> dict:
    """`frozen_splits.csv` and `dataset_info_snapshot.csv`, through `registry()`.

    The task type is checked for every benchmark and not just for some, because
    a short snapshot does not raise: it leaves `task_type_raw` as None on whatever
    it did not reach, and the scorer only finds out when it is asked for that
    benchmark's public metric.
    """
    registry = benchmarks.registry()
    report.require(
        len(registry) == BENCHMARKS,
        f"{len(registry)} benchmarks, expected {BENCHMARKS}",
    )

    splits = sum(len(benchmark.splits) for benchmark in registry.values())
    report.require(splits == SPLITS, f"{splits} splits, expected {SPLITS}")

    untyped = sorted(
        benchmark_id
        for benchmark_id, benchmark in registry.items()
        if benchmark.task_type_raw is None
    )
    report.require(
        not untyped,
        f"{len(untyped)} benchmarks have no task type, so the snapshot is short "
        f"where the frozen splits are not: {untyped[:5]}",
    )

    return {"registry": registry, "splits": splits}


def check_launch_set(benchmarks, report: Report) -> dict:
    """`core_set.csv`, through `launch_set()`.

    `launch_set()` resolves each member against the registry as it goes, so a pin
    naming a benchmark the corpus does not have raises here rather than reaching
    a scoring run as a launch set that is quietly one short.
    """
    launch_set = benchmarks.launch_set()
    report.require(
        len(launch_set) == LAUNCH_SET,
        f"{len(launch_set)} in the launch set, expected {LAUNCH_SET}: {launch_set}",
    )

    # In selection rank order, not sorted: the order is what the pin records, and
    # a reader that sorted it would still have ten of the right benchmarks.
    report.require(
        launch_set[:1] == (FIRST_LAUNCH_MEMBER,),
        f"the launch set does not open on {FIRST_LAUNCH_MEMBER}, so the pin is not "
        f"in selection rank order: {launch_set[:1]}",
    )

    return {"launch_set": launch_set}


def check_config(benchmarks, report: Report) -> dict:
    """`leaderboard.toml`, through `config()`."""
    config = benchmarks.config()
    missing = sorted(CONFIG_SECTIONS - set(config))
    report.require(not missing, f"leaderboard.toml has no {missing}")

    return {"config": config}


# In the order they read: the corpus, then the ten of it that launch, then this
# repository's judgements about them.
CHECKS = (
    ("registry", check_registry),
    ("launch set", check_launch_set),
    ("config", check_config),
)


def main() -> int:
    benchmarks = load(MODULE)
    report = Report()
    facts: dict = {}

    # Each check runs even if an earlier one raised. A wheel missing one data file
    # is described by more than one of these, and the first traceback is not
    # necessarily the informative one.
    for name, check in CHECKS:
        try:
            facts.update(check(benchmarks, report))
        except Exception:
            report.failures.append(
                f"the {name} check raised:\n"
                + textwrap.indent(traceback.format_exc().rstrip(), " " * 9)
            )

    if report.failures:
        print(f"{MODULE}: {len(report.failures)} checks failed", file=sys.stderr)
        for failure in report.failures:
            print(f"  FAILED {failure}", file=sys.stderr)
        return 1

    print(
        f"{MODULE}: {len(facts['registry'])} benchmarks over {facts['splits']} splits, "
        f"{len(facts['launch_set'])} in the launch set, corpus "
        f"{facts['config']['corpus']['default_major_version']}, all read out of the "
        f"installed wheel"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
