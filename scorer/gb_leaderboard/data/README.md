# Pinned data

Four files. None of them is benchmark data — there is no ground truth anywhere in
this repository, and there will not be: the corpus is 6.67 M rows across 234 split
files and it belongs to `genomic-benchmarks-data`. What is here is 337 rows of
identity and decision, which is what lets `gb-leaderboard validate` run on a pull
request with nothing installed and no network.

| File | Rows | Who decides | Permanent? |
|---|---|---|---|
| `frozen_splits.csv` | 234 | the corpus | yes, as a pin |
| `core_set.csv` | 10 | the corpus | yes, as a pin |
| `leaderboard.toml` | — | this repository | yes |
| `dataset_info_snapshot.csv` | 93 | the corpus | **no — see below** |

## `frozen_splits.csv` — a pin, not a source of truth

A projection of `datasets/frozen_ids.csv` in `GenBench2_paper`, which the freeze
step writes and CI re-derives. Ten of its thirteen columns; `first_id` and
`last_id` are dropped because they follow from `id_prefix` and `n_rows`, and
`dataset_path` because it names a file on a curation machine that no consumer of
this package can reach.

It is a pin in the same sense as `schemas/spec_schema_version.json`: this
repository states what it was built against, and the contract test (step 2.6) is
what fails when the corpus moves. Regenerate it rather than editing it — a hand
edit that makes a test pass has hidden exactly the drift the file exists to catch.

    scripts/regenerate_frozen_splits.py            # rewrite it
    scripts/regenerate_frozen_splits.py --check    # exit 1 if it has drifted

It reads `genomic-benchmarks-data` rather than `datasets/frozen_ids.csv`, even
though the freeze is where these facts originate. The freeze lives in a private
repository no CI runner can reach, so a regenerator reading it would leave
`--check` un-runnable in the `contract` job and this file checked by nothing. The
package answers for all ten columns and was verified against the freeze on
2026-09-03 to reproduce every one of them across all 234 splits. It is also the
comparison that matters: the pin's job is to agree with the package the scorer
loads through.

Not every drift is a regeneration, which is why `--check` reports two kinds
apart. `n_rows`, `ids_sha256` or `split_hash` moving means the rows themselves
changed, so every published number on that split was computed against different
data — that is a version bump (`CONTRACT.md` section 4), and rewriting the pin
would silently repoint old results at new rows. `redistribution`, `id_in_file`,
`major_version` and `id_prefix` moving is a licence being looked up or a file
gaining a column, and moves no number.

What earns its keep is `n_rows`, `id_prefix` and `ids_sha256`. Because the ID
scheme is positional (`CONTRACT.md` section 3), those three regenerate a split's
entire ID set, and `ids_sha256` proves the regeneration was right. So the
validator's hardest check — the submitted IDs are exactly the scoring split's ID
set, no extras and nothing missing — is a set comparison against 234 rows of CSV
rather than a download of 324,171.

`redistribution` is the other load-bearing column: `permitted` for 202 splits and
`denied` for 32, all of the latter `nucleotide_benchmarks`. It decides how a
consumer gets the bytes, and step 2.9 is where the scorer learns to route on it.

`unknown` has no members as of 2026-09-03 — the 24 mRNABench splits that carried
it had licences nobody had looked up, and looking them up made them `permitted`.
It stays a tier the code accepts, because a tier with no members is not a tier
that cannot return: the next collection ingested has an unanswered licence until
someone answers it, and `Split.redistributable` reads an unanswered question as
restrictive.

## `core_set.csv` — the second pin, and the only one with a live counterpart

The ten benchmarks v1 launches on, in selection rank order, read by
`benchmarks.launch_set()`.

This list used to be `[launch]` in `leaderboard.toml`, and it was in the wrong
file. That file's first line says everything in it is a judgement about the
leaderboard rather than a property of the data, and Core Set membership is not:
it is the audit's selection over the corpus — no `Fail` on any of the ten
`genomic-benchmarks-qc` checks in any split, then greedy facet coverage at no more
than two per collection. `genomic-benchmarks-data` owns that fact and states it as
`gbd.list_core_set()`. Two copies of a list of ten names is two copies that can
disagree about which benchmarks v1 launched on.

**So why a copy at all?** For the reason `frozen_splits.csv` is one. Pinning the
package has to keep pinning the exact set of benchmarks the leaderboard scores
(`DATA_PACKAGE.md` section 5), and `benchmarks.registry()` resolves with nothing
installed. A membership that followed whichever wheel happened to be installed
would also make removal automatic, and `CONTRACT.md` section 8 says it is not:
adding a benchmark is routine, removing one is not, because results computed
against it stay up under the version they were computed on.

What a version pin on the dependency would *not* do is keep the launch set still.
The pin here is what does that; the version floor in `pyproject.toml` only makes
sure there is something to compare against, and it is deliberately a floor rather
than `==`.

**Regenerate rather than edit**, the same rule as above:

    scripts/regenerate_core_set.py            # rewrite it
    scripts/regenerate_core_set.py --check    # exit 1 if it has drifted

`tests/test_contract.py` is the same comparison inside the test suite, and it is
the only thing that notices when the audit reselects: `gbd.schema_version()` does
not move when the membership does, because the shape of the metadata is unchanged.
It skips when the package is not installed, which is why `--check` exists as the
same comparison with an exit code: the `contract` job in `.github/workflows/ci.yml`
runs both, `--check` first, so that a half-finished install shows up as an exit
code rather than as a file of tests that all skipped and left the job green. The
failure message says which of the two changes happened, because an addition and a
removal are not the same change.

## `leaderboard.toml` — the decisions that are ours

Scoring splits and the positive class where the data does not name one. Each of
these was asked of the data package in a first draft and withdrawn, because what
the leaderboard scores is a judgement about the leaderboard: see
`DATA_PACKAGE.md` sections 4.4 and 4.5. The launch set was in here too and is not
any more — see above for why it was the one item in the file that did not belong.

## `dataset_info_snapshot.csv` — a stand-in, and what deletes it

**This file is temporary.** It carries the seven fields of `gbd.get_dataset_info()`
that the scorer reads: `task_type` decides the public metric, `label_categories`
decides which class a prediction is the score for, and the rest describe the
benchmark. They were taken by hand from the seven collection JSONs in
`GenBench2_paper/datasets/*/`.

It was written when the package could not answer at all — `load_metadata()` read a
`metadata/` directory that was gitignored and absent from the wheel, so
`import genomic_benchmarks_data` succeeded and every call through it raised.
**That has cleared.** The package ships seven collection files inside the wheel and
`get_dataset_info()` answers for all 93 datasets. Two of the three things that were
waiting on it have happened:

1. `truth.dataset_info()` resolves through `gbd.get_dataset_info()` when the package
   is installed, with no change to its callers, and returns which route it took.
2. The contract test compares the two field by field — 93 benchmarks by seven
   fields — so a value that moved is a failure naming the benchmark and the field
   rather than a silently different published number. It passes as of writing,
   which means deleting this file would not move any number the scorer produces.

The third is to **delete this file** and the `_read_dataset_info()` fallback with
it, and it has not happened, for a different reason than the one written here
originally. `benchmarks.registry()` reads this snapshot, and reading it with
nothing installed is what makes `gb-leaderboard validate` runnable on a pull
request. Deleting it makes the data package a hard dependency of building the
registry at all. That is correct once the package *is* an ordinary dependency, and
today it is not: it is private, not on PyPI, and CI reaches it only with a token
(`.github/workflows/ci.yml`). So the precondition for deletion is that the package
is installable like any other, not that its metadata landed.

Until then, every number this repository computes is computed through a copy of the
package's metadata rather than through the package. The difference from where this
file started is that the copy is now compared: it is a pin like the two above, and
the same job that checks those checks this.
