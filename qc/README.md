# The QC snapshot

One table, copied in: `dataset_level_summary.csv`, 93 datasets by 30 columns, the
rollup of a published `dataset_audit` run. `provenance.json` records which run,
when it was copied, and the SHA-256 of the file it was copied from.

It is what `gb-leaderboard render` reads for the QC line above every table in
`RESULTS.md`: the worst flag over the checks that scored, the strongest single
probe and the AUROC it reaches alone, and how much of the scoring split is also in
train.

Ninety-three rows for ten tables. The Core Set is defined as the datasets nothing
was flagged `Fail` on, so almost everything the audit found is on the 83 that no
table renders — those are `genomic-benchmarks-audit`'s to publish. The snapshot is
kept whole rather than filtered to ten so that widening the scored set is a change
to `core_set.csv` and nothing else, and so `tests/test_qc.py` can assert the
snapshot and the registry cover the same benchmarks.

## Why a copy

The audit runs in `GenBench2_paper` and writes into a `runs/` tree that is
gitignored there. Its two combined summary tables go to Zenodo rather than into
`genomic-benchmarks-data`, because the QC output is 249 KB of summary beside
434 MB of reports and full table, and bundling the small half would not have made
the large half fetchable.

So there is no call to make at render time that does not reach the network, and
no path to read that does not assume a checkout. A committed copy is the only
version a site build can rely on, and it makes the build offline and
byte-reproducible — a Zenodo outage cannot turn a page into a stack trace.

## Why not in `scorer/gb_leaderboard/data/`

The three pins there are copies of what `genomic-benchmarks-data` states, and the
`contract` job checks every one of them against the package on each run. This
table has no such check available: the audit output is not in the package, and
its source is a private repository no CI runner can reach. Filing it beside them
would make that directory mean two things at once, and would ship a table inside
the wheel that the scorer never reads.

`gb_leaderboard/qc.py` takes a path for the same reason. It is a site build
input, not package data.

## What refreshes it

    scripts/regenerate_qc_snapshot.py --source PATH   # rewrite it
    scripts/regenerate_qc_snapshot.py --check         # exit 1 if it has drifted

`PATH` may be the rollup CSV, the run directory holding it, or a `GenBench2_paper`
checkout; `$GB_LEADERBOARD_AUDIT_RUN` is used when `--source` is omitted. Without
one it exits 2 rather than reporting no drift against nothing, which is the
distinction the other two regenerators make when the package is missing.

**Regenerate rather than edit.** `qc.read()` recomputes `overall_verdict` and
`worst_class_flag` from the ten flags beside them on every read, so an edit that
moved a flag and left the summaries alone stops the build instead of rendering a
panel that disagrees with itself.

## It is a projection, not a copy

Thirty of the rollup's 42 columns. Twelve are dropped, all for one reason: the
registry already carries them, and two copies of `task_category` are two copies
that can disagree.

| Dropped | Where it lives instead |
|---|---|
| `task_category`, `molecular_level`, `task_type`, `species`, `n_species` | `data/dataset_info_snapshot.csv`, and the contract test compares it against `gbd.get_dataset_info()` field by field |
| `train_size`, `total_size` | `data/frozen_splits.csv`, per split rather than per dataset, which is what a table's header line states |
| `min_seq_length`, `max_seq_length` | not rendered |
| `task_category_grouped`, `reference_split`, `has_reference_split` | the audit's own working columns |

Two other changes, both recorded so a diff against the upstream file stays
legible: `dataset` is renamed `dataset_name`, so the join key is spelled the same
here as in the two pins, and `n_split_comparisons` is written `2` rather than
`2.0`, which is what the column meant before one blank row widened it to a float.

## Reading the table

**`Unknown` is not a blank.** `Unknown` is the tool's fourth flag — a check that
ran and could not be scored — and it renders as itself. A blank is a check that
had nothing to run on. There is one: `miRBench:AGO2_eCLIP_Klimentova2022` is
test-only, so the leakage scan had no train split to compare against. Read as
`Pass` it would claim that dataset was screened for leakage when it was not.

**`overall_verdict` is a column name, not a claim.** It holds the worst flag
received across the ten checks. `VOCABULARY.md` governs how that reaches a
reader, and the constraint that matters most here is the symmetric one: a `Pass`
establishes only that these ten checks do not separate the classes, so every
separability number on this page is a lower bound on what a learned model could
recover.

**The counts are the point, not a chip.** The worst flag across the ten checks is
`Warning` or `Fail` on 88 of the 93 included datasets, so a three-value badge
above nearly every entry is one a reader learns to skip. What carries information
is `max_probe_auroc` with `strongest_probe` — naming the feature is what tells a
modeller what to control for — and `max_leaked_test_pct`, where the difference
between 0.73% and 100% is the difference between a caveat and a disqualification.

**`n_checks_scored` reads 9 of 9 on all 93 today, and `n_checks_unknown` reads
0.** Those columns count the nine class-distribution checks; the leakage scan is
tallied separately, in `n_split_comparisons`. The 66 `Unknown` occurrences the
audit recorded are per split within a check, and this rollup does not carry them
— they are in the combined tables, which is the next paragraph.

## What still waits on the upload

Narrower than the whole panel, which is why this ships in two stages rather than
none:

- **Per-check `au_roc` on expand.** The rollup carries the maximum across probes
  and the flag for each check; the AUROC behind each individual check is in the
  combined tables on Zenodo.
- **The link to the per-dataset report archive**, built as
  `<collection>-<dataset>.zip` and self-contained HTML.

Both are additions to a panel that already renders. Neither is vendored here: the
343 MB full table and the report archives stay linked.
