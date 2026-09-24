<!-- The generic Genomic Benchmarks wordmark, to be replaced by a
     leaderboard-specific one. Referenced by raw URL rather than a relative path
     so it also renders where the file is not checked out beside the README; it
     resolves once the repository is public. -->
<img src="https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard/blob/main/assets/genomic-benchmarks-text.png?raw=True" alt="Genomic Benchmarks logo" width="500" />

[![CI](https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard/actions/workflows/ci.yml/badge.svg)](https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Status](https://img.shields.io/badge/status-pre--launch-orange)](#the-tables)

### Know what the benchmark gave away.

A leaderboard for the [Genomic Benchmarks](https://genomic-benchmarks.github.io/)
corpus — 93 benchmarks curated and audited across seven collections, with
submissions scored on ten. Every table is headed by what `genomic-benchmarks-qc`
measured on that dataset, so a score is never read alone: it is read next to how
much of it a single feature could have recovered.

Contributors submit predictions on a public test split and we score them. No
submitted code is ever executed. Submissions are not open yet: a score is
published only once the corpus it was computed against is fetchable by the person
reading it, so the tables below are empty by rule rather than by accident.

Everything you need is below. [CONTRIBUTING.md](CONTRIBUTING.md) is the full
route — what a submission has to disclose, and what the line above each table
does and does not claim. The per-check detail behind that line, for all 93
datasets rather than the scored ten, is `genomic-benchmarks-audit`.

## The line above every table

This is not a caveat in small print at the bottom of the page. It is the first
thing on the table, rendered from a pinned audit run, and here it is verbatim:

> ### mRNABench:rnahl-human
>
> Regression · 9,057 train rows · scored on `test` (1,940 rows) · dataset version v1
>
> > Flagged `Warning` on one of the nine class-distribution checks.
> > The strongest single probe, sequence length, reaches AUROC 0.628 on the `test` split from that feature alone.
> > 0.10% of the rows in `test` were also found in `train`.
> > The same comparison the other way: 0.04% of the rows in `train` were found in `test`.
> > Measured by `genomic-benchmarks-qc`, audit run `2026-08-27_corpus-rollups`.

So before you read a single submitted number on this benchmark, you know that
**sequence length alone reaches AUROC 0.628** on the split being scored, and that
one test row in a thousand is a training row. Every separability number is a
lower bound on what a learned model could recover, which makes the line a floor
to clear rather than a footnote to skip.

## Why that line is there

The measurements are not small, and none of them is visible from a benchmark's
own documentation:

- **One hand-crafted feature already gets a long way.** Across the 93 datasets
  the median strongest single probe reaches **AUROC 0.672**, and **40 of them sit
  above 0.700**. That is the number a new method is actually being compared
  against.
- **Some test splits are largely the training split.** Six datasets have half or
  more of their test rows also present in train — five of them at **100%**. None
  is in the scored ten, and you would not have known without measuring.
- **57 of the 93 were flagged `Fail`** on at least one of the ten checks.
- **A `Pass` is a screen, not a certificate.** The ten Core Set benchmarks were
  chosen precisely because no check flagged them `Fail`. Read jointly rather than
  one at a time, the same ten checks separate them at a median **AUROC 0.740** —
  0.149 above each dataset's own strongest single check — and
  `nucleotide_benchmarks:splice_sites_donors` reaches **0.997**. A `Pass`
  establishes only that these ten checks, read one at a time, do not separate the
  classes.

All 93 are catalogued with their QC panel in `genomic-benchmarks-audit`, scored
or not, because most of what the audit found is outside the scored ten.

## How it works

1. You open a pull request adding one directory under `submissions/` — a
   `submission.yaml` describing your method, and one gzipped `id,prediction` CSV
   per run.
2. CI validates it: your IDs must match the scoring split's ID set exactly, and
   every prediction must be numeric and finite. A failure names the specific
   mismatch. It runs offline, holds no credential, and executes nothing you wrote.
3. On merge, CI scores it against the pinned dataset version and writes the
   result into `results/results.json`, which is committed and diffable.
4. The same job regenerates [RESULTS.md](RESULTS.md) and the table below from
   that file, and commits them. Nothing is published by hand.

One public metric per task type, so any two entries on a benchmark are directly
comparable: **AUROC** for binary classification, **Spearman ρ** for regression.
Secondary metrics are computed and stored for every submission, whether or not
the table renders them.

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
standard deviation across seeds when a submission supplies more than one run. Seeds
are not required — requiring three would exclude exactly the expensive fine-tuned
genomic-LM submissions this leaderboard most wants to see. A `runs` column states
how many prediction files an entry averaged; it is never sorted by, because a
deterministic model with one run is not worse than a stochastic one with three.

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

## Citation

The instrument, the corpus, the audit and this leaderboard are described in one
manuscript, **in preparation**:

> **Automated quality control for genomic sequence benchmarks
> reveals pervasive single-feature separability and train–test leakage.**
> In preparation.


Until it has a DOI, the four repositories stand on their own:

| | |
|---|---|
| [`genomic-benchmarks-qc`](https://github.com/genomic-benchmarks/genomic-benchmarks-qc) | The instrument: ten checks, their thresholds and flags, the report renderer |
| `genomic-benchmarks-data` | The corpus: datasets, splits, sequence IDs, versions and ground truth |
| `genomic-benchmarks-audit` | One pinned run of the instrument over all 93 datasets, with browsable reports |
| `genomic-benchmarks-leaderboard` | Here: submissions, scoring, published results |


<!-- TODO: replace the manuscript entry with its DOI and BibTeX on publication,
     and add a CITATION.cff. Held until there is a DOI to point at — a citation
     block that resolves to nothing is worse than the repository URL it
     replaced. -->

## Contributions & Support

Bug reports, corrections to a QC line, and submissions are all welcome. Open an
[issue](https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard/issues/new),
and see [CONTRIBUTING.md](CONTRIBUTING.md) for how a submission travels from a pull
request to a row in the table.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
