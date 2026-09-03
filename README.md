# genomic-benchmarks-leaderboard

A leaderboard for the [Genomic Benchmarks](https://genomic-benchmarks.github.io/)
corpus — 93 benchmarks curated and audited across seven collections — with the QC panel
shown above every table.

Submissions are scored on the ten Core Set benchmarks. All 93 are catalogued with their
QC panel, scored or not, because most of what the audit found is outside the scored
ten.

Contributors submit predictions on a public test split and we score them. No submitted
code is ever executed.

## What makes this leaderboard different

Above each benchmark's table sits what `genomic-benchmarks-qc` measured about that
dataset: the percentage of the test split that leaks from training, and the strongest
single hand-crafted feature that recovers the class label on its own.

So a score is never read alone. It is read next to the measurement of how much of it a
single feature could have recovered.

It matters because the numbers are not small. Of the 93 included datasets, 57 were
flagged `Fail` on at least one of its ten checks, and six have half or more of their
test split also present in train. Even the ten launch benchmarks — chosen precisely
because no check flagged them `Fail` — are separable at a median AUROC of 0.740 when
those ten checks are read jointly, and `nucleotide_benchmarks:splice_sites_donors`
reaches 0.997. A `Pass` establishes only that these ten checks do not separate the
classes; every separability number is a lower bound on what a learned model could
recover.

## How it works

1. You open a pull request adding one directory under `submissions/` — a
   `submission.yaml` describing your method, and one gzipped `id,prediction` CSV per run.
2. CI validates it: your IDs must match the scoring split's ID set exactly, and every
   prediction must be numeric and finite. A failure names the specific mismatch.
3. CI scores it against the pinned dataset version and writes the result into
   `results/results.json`, which is committed and diffable.
4. The static site rebuilds.

One public metric per task type, so any two entries on a benchmark are directly
comparable: **AUROC** for binary classification, **Spearman ρ** for regression.
Secondary metrics are computed and stored for every submission, whether or not the
table renders them.

Every entry carries a 95% confidence interval from resampling the test set, and a
standard deviation across seeds when a submission supplies more than one run. Seeds are
not required — requiring three would exclude exactly the expensive fine-tuned
genomic-LM submissions this leaderboard most wants to see. A `runs` column states how
many prediction files an entry averaged; it is never sorted by, because a deterministic
model with one run is not worse than a stochastic one with three.

## Two things to know before you submit

**Test labels are public.** Contributors need them to know what they are predicting,
and for 85 of the corpus's 234 split files the labels are published upstream anyway.
There is no withheld-label path, so this leaderboard runs on trust plus disclosure:
every submission declares its training data and its pretraining corpus, and those
declarations are published with the score.

**Declare your pretraining corpus honestly.** A DNA foundation model pretrained on the
whole human genome has, in a meaningful sense, already seen the test set. That cannot be
solved, only made visible — and it is a grouping variable worth reading, since
"pretrained on human, evaluated on cassava" is a different claim from the same model on
a human promoter set.

## The two repositories

| Repository | Owns |
|---|---|
| `genomic-benchmarks-data` | Collections, datasets, sequence IDs, versions, ground truth, QC results |
| `genomic-benchmarks-leaderboard` (here) | Submissions, scoring, the public table |

The dependency runs one way. This repository holds no ground truth and no benchmark
data — the corpus is 6.67 M rows across 234 split files, and it lives in the data
package. Everything this repository knows about a benchmark it learns through the `gbd`
API.

What the two agree on is the return type of the data package's `benchmark_spec()`, not a
file. This repository never reads the data repository's metadata directly, which is what
lets the corpus reshape its metadata without invalidating a single published result. A
contract test in CI asserts the two have not drifted apart.

## Layout

```
submissions/<date>-<slug>/      # submission.yaml + predictions/run_*.csv.gz
results/results.json            # generated, committed — the site reads this
scorer/                         # gb-leaderboard validate | score | build
schemas/                        # submission schema, pinned spec_schema_version
scripts/                        # regenerate a pin, or read one back out of a wheel
docs/                           # the site
.github/workflows/ci.yml        # the offline suite, the wheel, the contract test
```

## Status

Pre-launch: nothing is deployed and submissions are not open yet. The leaderboard will
launch scoring ten benchmarks spanning all seven collections, six binary and four
regression, alongside a catalogue of all 93 included datasets.

## License

MIT — see [LICENSE](LICENSE).
