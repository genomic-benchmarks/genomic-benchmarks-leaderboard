# genomic-benchmarks-leaderboard

A leaderboard for the [Genomic Benchmarks](https://genomic-benchmarks.github.io/)
corpus — 93 benchmarks curated and audited across seven collections — with what the
audit measured printed above every table.

Submissions are scored on the ten Core Set benchmarks. All 93 are catalogued with their
QC panel in `genomic-benchmarks-audit`, scored or not, because most of what the audit
found is outside the scored ten.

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

[CONTRIBUTING.md](CONTRIBUTING.md) is the full route, including what a submission has
to disclose and what the line above each table does and does not claim.

1. You open a pull request adding one directory under `submissions/` — a
   `submission.yaml` describing your method, and one gzipped `id,prediction` CSV per run.
2. CI validates it: your IDs must match the scoring split's ID set exactly, and every
   prediction must be numeric and finite. A failure names the specific mismatch.
3. On merge, CI scores it against the pinned dataset version and writes the result
   into `results/results.json`, which is committed and diffable.
4. The same job regenerates [RESULTS.md](RESULTS.md) and the table below from that
   file, and commits them. Nothing is published by hand.

One public metric per task type, so any two entries on a benchmark are directly
comparable: **AUROC** for binary classification, **Spearman ρ** for regression.
Secondary metrics are computed and stored for every submission, whether or not the
table renders them.

## The tables

<!-- results:begin -->
| Benchmark | Task | Scored on | Entries | Best public metric |
|---|---|---|---|---|
| [GUE_v2:transcription_factor_prediction_mouse_2](RESULTS.md#gue_v2transcription_factor_prediction_mouse_2) | Binary classification | `test` | 0 | — |
| [mRNABench:rnahl-human](RESULTS.md#mrnabenchrnahl-human) | Regression | `test` | 0 | — |
| [GUE_v2:epigenetic_marks_prediction_H3K4me3](RESULTS.md#gue_v2epigenetic_marks_prediction_h3k4me3) | Binary classification | `test` | 0 | — |
| [genomic-benchmarks:human_ocr_ensembl](RESULTS.md#genomic-benchmarkshuman_ocr_ensembl) | Binary classification | `test` | 0 | — |
| [BEACON:MeanRibosomeLoading](RESULTS.md#beaconmeanribosomeloading) | Regression | `test` | 0 | — |
| [nucleotide_benchmarks:splice_sites_donors](RESULTS.md#nucleotide_benchmarkssplice_sites_donors) | Binary classification | `test` | 0 | — |
| [BEACON:CRISPROnTarget](RESULTS.md#beaconcrisprontarget) | Regression | `test` | 0 | — |
| [OmniGenBench:pro_seq_m_esculenta](RESULTS.md#omnigenbenchpro_seq_m_esculenta) | Binary classification | `test` | 0 | — |
| [miRBench:AGO2_eCLIP_Manakov2022](RESULTS.md#mirbenchago2_eclip_manakov2022--test) | Binary classification | `test` | 0 | — |
| [miRBench:AGO2_eCLIP_Manakov2022](RESULTS.md#mirbenchago2_eclip_manakov2022--test_leftout) | Binary classification | `test_leftout` | 0 | — |
| [mRNABench:translation-efficiency-mouse](RESULTS.md#mrnabenchtranslation-efficiency-mouse) | Regression | `test` | 0 | — |

Generated from `results/results.json`; the full tables, each with the line the audit measured above it, are in [RESULTS.md](RESULTS.md).
<!-- results:end -->

Every entry carries a 95% confidence interval from resampling the test set, and a
standard deviation across seeds when a submission supplies more than one run. Seeds are
not required — requiring three would exclude exactly the expensive fine-tuned
genomic-LM submissions this leaderboard most wants to see. A `runs` column states how
many prediction files an entry averaged; it is never sorted by, because a deterministic
model with one run is not worse than a stochastic one with three.

## Two things to know before you submit

**Test labels are public.** Contributors need them to know what they are predicting,
and for 85 of the corpus's 234 split files the labels are published upstream anyway.
There is no withheld-label path, so a submitter can tune against the test split and we
cannot detect it. What stands in for detection is disclosure: every submission declares
its training data and its pretraining corpus, and those declarations are published with
the score.

**Declare your pretraining corpus honestly.** A DNA foundation model pretrained on the
whole human genome has, in a meaningful sense, already seen the test set. That cannot be
solved, only made visible — and it is a grouping variable worth reading, since
"pretrained on human, evaluated on cassava" is a different claim from the same model on
a human promoter set.

## Where things live

Four repositories, and the boundary between them is what event makes each one change.

| Repository | Owns | Changes when |
|---|---|---|
| `genomic-benchmarks-qc` | The instrument: ten checks, their thresholds and flags, the report renderer | A check is added or a threshold moves |
| `genomic-benchmarks-data` | The corpus: datasets, splits, sequence IDs, versions, ground truth, and each dataset's QC results beside its rows | A dataset is added, re-versioned or re-split |
| `genomic-benchmarks-audit` | One pinned run of the instrument over the corpus: the 93-entry catalogue, the browsable reports, the numbers the paper cites | The audit is re-run |
| `genomic-benchmarks-leaderboard` (here) | Submissions, scoring, published results | Someone submits |

The tool measures, the package serves, the audit is one run, the leaderboard compares.

The dependency runs one way. This repository holds no ground truth and no benchmark
data — the corpus is 6.67 M rows across 234 split files, and it lives in the data
package. Everything this repository knows about a benchmark it learns through the `gbd`
API. The one thing it keeps a copy of is the audit's per-dataset rollup, in `qc/`, so
that the line above a table is diffable here and does not depend on another site being
up.

What the two agree on is the return type of the data package's `benchmark_spec()`, not a
file. This repository never reads the data repository's metadata directly, which is what
lets the corpus reshape its metadata without invalidating a single published result. A
contract test in CI asserts the two have not drifted apart.

## Layout

```
submissions/<date>-<slug>/      # submission.yaml + predictions/run_*.csv.gz
results/results.json            # generated, committed — the one input to RESULTS.md
RESULTS.md                      # generated, committed — the published tables
CONTRIBUTING.md                 # how to submit, and what a score does not claim
scorer/                         # gb-leaderboard validate | score | build | render
schemas/                        # submission schema, pinned spec_schema_version
qc/                             # the audit's rollup, pinned, one line of it per table
scripts/                        # regenerate a pin, or read one back out of a wheel
.github/workflows/ci.yml        # the offline suite, the wheel, the contract test
```

## Status

Pre-launch: submissions are not open yet. The leaderboard will launch scoring ten
benchmarks spanning all seven collections, six binary and four regression.

A score is published only once the corpus it was computed against is fetchable by the
person reading it. Until then `gb-leaderboard build` refuses to write a row scored
against a maintainer's checkout, so the tables can be empty but not misleading. The
only submission that exists is the maintainer random baseline under `submissions/` —
the floor, and the worked example of the format — and it is that rule, not an empty
`submissions/`, that keeps its scores out of the tables.

## License

MIT — see [LICENSE](LICENSE).
