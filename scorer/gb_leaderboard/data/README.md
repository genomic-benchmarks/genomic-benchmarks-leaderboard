# Pinned data

Three files. None of them is benchmark data — there is no ground truth anywhere in
this repository: the corpus is 6.67 M rows across 234 split files and it belongs to
`genomic-benchmarks-data`. What is here is a copy of what that package states about
the corpus, which is what lets `gb-leaderboard validate` run on a pull request with
nothing installed and no network.

| File | Rows | Compared against the package by |
|---|---|---|
| `frozen_splits.csv` | 234 | `scripts/regenerate_frozen_splits.py --check`, `tests/test_contract.py` |
| `core_set.csv` | 10 | `scripts/regenerate_core_set.py --check`, `tests/test_contract.py` |
| `dataset_info_snapshot.csv` | 93 | `scripts/regenerate_dataset_info.py --check`, `tests/test_contract.py` |

The `contract` job in `.github/workflows/ci.yml` installs the package at the version
`pyproject.toml` pins and runs all of these. **Regenerate the pins rather than editing
them** — a hand edit that makes a test pass has hidden exactly the drift the file
exists to catch.

## `frozen_splits.csv`

Every split in the corpus: its major version, row count, ID prefix, ID digest,
`split_hash`, redistribution tier, and whether the served file carries its `id`
column.

`n_rows`, `id_prefix` and `ids_sha256` are what earn their keep. The ID scheme is
positional, so those three regenerate a split's entire ID set and `ids_sha256` proves
the regeneration was right. That makes the validator's hardest check — the submitted
IDs are exactly the scoring splits' ID sets — a set comparison against CSV rather than
a download.

`split_hash` is the hash over a split's sequences in row order. IDs are positional, so
a re-split that keeps the row count keeps every ID; only `split_hash` notices. Every
time a split is scored, `truth.load()` recomputes it from the rows it was served and
refuses to score on a mismatch. `--check` does not see such a re-split, because the
package states nothing it compares that moved; `--rehash` recomputes `split_hash` for
a named benchmark.

    scripts/regenerate_frozen_splits.py                       # rewrite it
    scripts/regenerate_frozen_splits.py --check               # exit 1 if it has drifted
    scripts/regenerate_frozen_splits.py --rehash BENCHMARK    # recompute its split_hash

`--check` compares the columns the package's metadata states: `major_version`,
`n_rows`, `redistribution` and `id_in_file`. Not every drift is a regeneration. A
moved `n_rows` means the rows changed, so every published number on that split was
computed against different data — that is a major version bump in the corpus, and
rewriting the pin would silently repoint old results at new rows.

`redistribution` is `permitted` for 202 splits and `denied` for 32, all of the latter
`nucleotide_benchmarks`, whose licensor declined republication. `unknown` has no
members; it stays a tier the code accepts, because the next collection ingested may
arrive with an unanswered licence, and `Split.redistributable` reads an unanswered
question as restrictive.

## `core_set.csv`

The Core Set: the benchmarks the leaderboard scores, read by `benchmarks.launch_set()`.
Every submission covers all of them. Membership is each dataset's `core_set` flag in
the package's metadata; the members are listed alphabetically, which is the order the
tables are published in.

    scripts/regenerate_core_set.py            # rewrite it
    scripts/regenerate_core_set.py --check    # exit 1 if membership has drifted

A pin rather than a live call, so that the scored set resolves with nothing installed
and does not move with whichever build of the package happens to be installed.

## `dataset_info_snapshot.csv`

The fields of `gbd.get_dataset_info()` the scorer reads, for all 93 datasets:
`task_type` decides which metrics are computed, `scoring_metric` which one is
published, `seq_col` which columns `split_hash` covers, `label_col` where the truth is,
`positive_label` which class a prediction is the score for, `scoring_splits` which
splits carry a published number, and the rest describe the benchmark.
`benchmarks.registry()` reads it, so the registry resolves offline.

    scripts/regenerate_dataset_info.py            # rewrite it
    scripts/regenerate_dataset_info.py --check    # exit 1 if it has drifted
