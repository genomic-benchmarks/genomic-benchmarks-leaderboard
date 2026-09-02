# Pinned data

Three files. None of them is benchmark data — there is no ground truth anywhere in
this repository, and there will not be: the corpus is 6.67 M rows across 234 split
files and it belongs to `genomic-benchmarks-data`. What is here is 327 rows of
identity and decision, which is what lets `gb-leaderboard validate` run on a pull
request with nothing installed and no network.

| File | Rows | Who decides | Permanent? |
|---|---|---|---|
| `frozen_splits.csv` | 234 | the corpus | yes, as a pin |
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

What earns its keep is `n_rows`, `id_prefix` and `ids_sha256`. Because the ID
scheme is positional (`CONTRACT.md` section 3), those three regenerate a split's
entire ID set, and `ids_sha256` proves the regeneration was right. So the
validator's hardest check — the submitted IDs are exactly the scoring split's ID
set, no extras and nothing missing — is a set comparison against 234 rows of CSV
rather than a download of 324,171.

`redistribution` is the other load-bearing column: `permitted` for 178 splits,
`denied` for 32 and `unknown` for 24. It decides how a consumer gets the bytes, and
step 2.9 is where the scorer learns to route on it.

## `leaderboard.toml` — the decisions that are ours

Scoring splits, the positive class where the data does not name one, and the ten
launch benchmarks. Each of these was asked of the data package in a first draft and
withdrawn, because what the leaderboard scores is a judgement about the
leaderboard: see `DATA_PACKAGE.md` sections 4.4 and 4.5.

## `dataset_info_snapshot.csv` — a stand-in, and what deletes it

**This file is temporary and should not outlive the next release of
`genomic-benchmarks-data`.**

The scorer needs `task_type` to know its public metric and `label_categories` to
know which class a prediction scores. Both come from `gbd.get_dataset_info()`, and
that call cannot run today: `load_metadata()` reads
`Path(__file__).parent.parent / "metadata"`, `metadata/` is in that repository's
`.gitignore`, `shared/metadata/` is absent from disk, and the wheel force-includes
only `../shared/core`. So `import genomic_benchmarks_data` succeeds and every call
through it raises.

Rather than leave 2.4 and 2.5 unwritten until that lands, this file carries the
seven fields the scorer reads, taken verbatim from the seven collection JSONs in
`GenBench2_paper/datasets/*/` — which are the same files
`DATA_PACKAGE.md` section 2.1 asks to be committed into the package.

`gb_leaderboard.truth` prefers the real API and falls back to this snapshot,
loudly. Three things happen when the metadata lands:

1. `truth.dataset_info()` starts resolving through `gbd.get_dataset_info()`, with
   no change to its callers.
2. The contract test (step 2.6) compares the two field by field, so a value that
   moved is a test failure naming the field rather than a silently different
   published number.
3. **Delete this file** and the `_read_dataset_info()` fallback with it.

Until then, every number this repository computes is computed against a snapshot
of metadata rather than against the package, and no published result row should
claim otherwise. That is the reason the plan puts scoring code first and published
numbers after the upload.
