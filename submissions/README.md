# Submissions

One directory per submission, and one submission is one method evaluated on the
whole Core Set:

```
submissions/<YYYY-MM-DD>-<method-slug>/
├── submission.yaml          # metadata, see schemas/submission.schema.json
└── predictions/
    ├── run_0.csv.gz         # id,prediction for every Core Set scoring split
    ├── run_1.csv.gz         # one file per run; several means seed spread is reported
    └── …
```

The date is the submission date and the slug names the method. Both are part of the
directory name so the history reads chronologically and two submissions of the same
method never collide.

The name is checked, not just conventional: `gb-leaderboard validate` refuses a
directory it cannot read a date and a slug out of. The date is published as a column and
it is deliberately *not* a field in `submission.yaml`, because a date somebody types
about their own pull request is a date that can disagree with the pull request. The slug
is lower case, alphanumeric, single hyphens.

A directory starting with `_` or `.` is skipped, so a draft can sit in the tree without
being published. Anything else is validated — a directory quietly passed over is a
submission that never appears and whose author is never told why.

Prediction files are `id,prediction` CSV, gzipped, each holding a prediction for every
ID of every Core Set scoring split and nothing else. Sequence IDs name their collection,
dataset, version and split, so rows may come in any order. The column is `prediction`
rather than `score` because it carries a class score or a continuous value depending on
the task; for classification it is the score for the benchmark's `positive_label`. Extra
columns are ignored rather than rejected — only a missing `id` or `prediction` is a
failure.

Nothing here is scored by hand. `gb-leaderboard validate` runs in CI on the pull
request, holding no credential and executing nothing you wrote; on merge,
`gb-leaderboard build` scores everything, one row per scoring split, writes
`results/results.json`, and `gb-leaderboard render` turns that into `RESULTS.md`.

[CONTRIBUTING.md](../CONTRIBUTING.md) is how to actually submit. The two directories
here are maintainer baselines. The random baseline is a uniform random draw over every
scoring split, written by `scripts/make_random_baseline.py` and regenerated from its
seeds by CI, so a hand-edited prediction fails the build rather than getting published.
It is the floor a method has to clear, and the worked example of everything above. The
QC-feature baseline is one gradient-boosted model per benchmark over the features of the
four per-sequence probe checks of `genomic-benchmarks-qc`, read together. Its code is at
the `code_url` in its `submission.yaml`, not in this repository.
