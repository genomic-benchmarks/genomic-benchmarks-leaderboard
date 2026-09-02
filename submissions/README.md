# Submissions

One directory per submission:

```
submissions/<YYYY-MM-DD>-<method-slug>/
├── submission.yaml          # metadata — fields settled in step 2.3
└── predictions/
    ├── run_0.csv.gz         # id,prediction
    ├── run_1.csv.gz         # one file per run; several means seed spread is reported
    └── …
```

The date is the submission date and the slug names the method. Both are part of the
directory name so the history reads chronologically and two submissions of the same
method never collide.

Prediction files are `id,prediction` CSV, gzipped. The column is `prediction` rather
than `score` because it carries a class score or a continuous value depending on the
task; for classification it is the score for the benchmark's `positive_label`. Extra
columns are ignored rather than rejected — a richer file is a valid file, and only a
missing `id` or `prediction` is a failure.

Nothing here is scored by hand. `gb-leaderboard validate` and `gb-leaderboard score`
run in CI on the pull request, and `gb-leaderboard build` writes `results/results.json`.

How to actually submit is written up in Phase 5, and no submissions are open yet.
