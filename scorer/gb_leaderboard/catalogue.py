"""The catalogue: one entry per included dataset, ten of which have a table.

Step 4.6. Joins the registry the scorer carries to the QC snapshot beside it and
writes what the site reads. Nothing here reaches the network, opens a results
file or looks at a submission, so the largest page on the site can be built and
reviewed before the first result exists.

**The 83 without a table are the point.** The Core Set is defined as the datasets
nothing was flagged `Fail` on, so almost everything the audit found sits outside
it. A site showing only the scored ten would publish the ten panels with nothing
flagged on them. The absence of a ranking table on an entry is information too:
it is how a reader sees that the scored set is a selection, and what it was
selected from.

The document is deliberately free of a build timestamp. Everything in it comes
from a pinned file, so two builds of the same commit produce the same bytes and a
diff of `docs/data/catalogue.json` is a diff of what changed rather than of when
it ran. What replaces a timestamp is provenance: the scorer's version and the
audit run the panels came from, which is what a reader needs to find the numbers
again.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Mapping

from . import __version__, benchmarks, qc

# Bumped when a consumer written for the previous shape would misread this one.
# The site is the only consumer today and lives in the same repository, so this
# exists for the case where it stops being: a page cached by a browser, or a
# script someone wrote against the JSON.
SCHEMA_VERSION = 1

# The facets the page groups by. A launch requirement rather than a growth one
# (4.1): 93 rows is where grouping starts to matter, and the catalogue renders all
# 93 from day one.
FACETS = ("collection", "task_category", "molecular_level", "species")


def shared_rows(
    registry: Mapping[str, benchmarks.Benchmark],
) -> dict[tuple[str, str], tuple[dict[str, str], ...]]:
    """Which splits are the same rows as which other splits.

    Derived at build time rather than recorded, which is what step 0.7 asks for:
    a field someone has to remember is a field nobody updates when a fourth target
    lands. The plan proposed deriving it from `dataset_path`, which
    `frozen_splits.csv` drops because it names a file on a curation machine.
    `split_hash` is the better key anyway -- it is content identity rather than
    storage identity, so it holds for two datasets built from one library even if
    the curation step wrote them to separate files.

    It also finds more than the case the plan knew about. The three
    `mrl-sample-egfp-*` targets share all three splits, as recorded; so do the
    `test` splits of `OmniGenBench:terminator_strength_leaf` and
    `terminator_strength_protoplast`, which nothing had noticed. That is the
    argument for deriving in one sentence.
    """
    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for benchmark_id, benchmark in registry.items():
        for name, split in benchmark.splits.items():
            by_hash[split.split_hash].append(
                {"benchmark_id": benchmark_id, "split": name}
            )

    for members in by_hash.values():
        owners = {member["benchmark_id"] for member in members}
        if len(owners) < len(members):
            # Two splits of one benchmark holding the same rows is total overlap
            # between them, and it would reach a reader as a coincidence of
            # hashes rather than as the leakage it is. Nothing in the corpus does
            # this; the assertion is here so that stays true.
            raise ValueError(
                f"a benchmark has two splits with the same rows: "
                f"{sorted(m['benchmark_id'] + ':' + m['split'] for m in members)}"
            )

    return {
        (member["benchmark_id"], member["split"]): tuple(
            other for other in members if other is not member
        )
        for members in by_hash.values()
        for member in members
    }


def _split_entry(split: benchmarks.Split, shares: tuple[dict[str, str], ...]) -> dict:
    return {
        "split": split.split,
        "n_rows": split.n_rows,
        "redistribution": split.redistribution,
        "shares_rows_with": list(shares),
    }


def _qc_entry(panel: qc.Panel) -> dict:
    """The panel, as the site renders it: quantities first, flags beside them.

    `checks` keeps all ten in the audit's own order and carries `null` for a check
    that had nothing to run on, which the page must render as an absence rather
    than as a `Pass` -- see `qc.py` for the dataset that has one. Each carries its
    name so one dataset's panel reads on its own; which of the ten are probes and
    which are integrity checks is stated once, at the top of the document, rather
    than 93 times.
    """
    return {
        "overall_verdict": panel.overall_verdict,
        "worst_class_flag": panel.worst_class_flag,
        "n_checks_failed": panel.n_checks_failed,
        "n_checks_warning": panel.n_checks_warning,
        "n_checks_unknown": panel.n_checks_unknown,
        "n_checks_reported": panel.n_checks_reported,
        "n_checks_scored": panel.n_checks_scored,
        "strongest_probe": panel.strongest_probe,
        "max_probe_auroc": panel.max_probe_auroc,
        "max_probe_accuracy": panel.max_probe_accuracy,
        "max_leaked_test_pct": panel.max_leaked_test_pct,
        "max_leaked_train_pct": panel.max_leaked_train_pct,
        "worst_leakage_comparison": panel.worst_leakage_comparison,
        "n_split_comparisons": panel.n_split_comparisons,
        "probe_auroc_by_split": dict(sorted(panel.probe_auroc_by_split.items())),
        "checks": [
            {"name": check.name, "flag": check.flag} for check in panel.checks
        ],
    }


def entry(
    benchmark: benchmarks.Benchmark,
    panel: qc.Panel,
    shares: Mapping[tuple[str, str], tuple[dict[str, str], ...]],
) -> dict:
    """One catalogue row.

    `task` and `public_metric` are `None` where the snapshot has no task type
    rather than raising, because one benchmark the scorer cannot resolve should
    render as an entry missing a field and not take the whole page down with it.
    Everything the validator needs is in the registry and is checked there.
    """
    try:
        task: str | None = benchmark.task
        metric: str | None = benchmark.public_metric
    except benchmarks.SpecUnavailable:
        task = metric = None

    scored = benchmark.benchmark_id in benchmarks.launch_set()
    return {
        "benchmark_id": benchmark.benchmark_id,
        "collection": benchmark.collection,
        "dataset_name": benchmark.dataset_name,
        "major_version": benchmark.major_version,
        "task_category": benchmark.task_category,
        "task_type": benchmark.task_type_raw,
        "task": task,
        "molecular_level": benchmark.molecular_level,
        "species": benchmark.species,
        "is_pair": benchmark.is_pair,
        "scored": scored,
        "scoring_splits": list(benchmark.scoring_splits),
        "public_metric": metric,
        "redistribution": benchmark.redistribution,
        "n_rows": sum(split.n_rows for split in benchmark.splits.values()),
        "splits": [
            _split_entry(
                benchmark.splits[name],
                shares.get((benchmark.benchmark_id, name), ()),
            )
            for name in sorted(benchmark.splits)
        ],
        # The benchmarks this one is not independent evidence against. Presenting
        # three entries over one library as three results is the overstatement
        # this project exists to catch (4.2), and the page needs the fact to say
        # so. Sorted and deduplicated across splits: `shares_rows_with` on the
        # split says which rows, this says which entries.
        "shares_rows_with": sorted(
            {
                other["benchmark_id"]
                for name in benchmark.splits
                for other in shares.get((benchmark.benchmark_id, name), ())
            }
        ),
        "qc": _qc_entry(panel),
    }


def build(
    registry: Mapping[str, benchmarks.Benchmark] | None = None,
    panels: Mapping[str, qc.Panel] | None = None,
) -> dict:
    """The whole document. Raises when the two inputs do not cover the same set.

    A benchmark with no panel would render an entry with an empty QC section, and
    a panel with no benchmark is a row that never appears and that nobody notices
    is stale. Both are silent, so neither is tolerated: refresh whichever of the
    two pins is behind.
    """
    registry = benchmarks.registry() if registry is None else registry
    panels = qc.panels() if panels is None else panels

    missing = sorted(set(registry) - set(panels))
    extra = sorted(set(panels) - set(registry))
    if missing or extra:
        raise ValueError(
            f"the registry and the QC snapshot do not cover the same benchmarks. "
            f"No panel for: {missing}. No benchmark for: {extra}. Refresh one of "
            f"them with scripts/regenerate_qc_snapshot.py or "
            f"scripts/regenerate_frozen_splits.py."
        )

    shares = shared_rows(registry)
    entries = [
        entry(registry[benchmark_id], panels[benchmark_id], shares)
        for benchmark_id in sorted(registry)
    ]

    recorded = qc.provenance()
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "scorer_version": __version__,
            "qc_pipeline": recorded.get("pipeline"),
            "qc_run_label": recorded.get("run_label"),
            "qc_source": recorded.get("source"),
            "qc_snapshotted": recorded.get("snapshotted"),
        },
        "checks": [
            {"name": name, "kind": qc.Check(name=name, flag=None).kind}
            for name in qc.CHECKS
        ],
        "facets": {
            facet: sorted(
                {value for row in entries if (value := row[facet]) is not None}
            )
            for facet in FACETS
        },
        "datasets": entries,
    }


def render(document: dict) -> str:
    """The file's text. Two-space indent and a trailing newline, so it diffs."""
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"
