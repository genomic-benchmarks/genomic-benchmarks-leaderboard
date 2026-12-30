<!-- The generic Genomic Benchmarks wordmark, to be replaced by a
     leaderboard-specific one. Referenced by raw URL rather than a relative path
     so it also renders where the file is not checked out beside the README; it
     resolves once the repository is public. -->
<img src="https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard/blob/main/assets/genomic-benchmarks-text.png?raw=True" alt="Genomic Benchmarks logo" width="500" />

[![CI](https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard/actions/workflows/ci.yml/badge.svg)](https://github.com/genomic-benchmarks/genomic-benchmarks-leaderboard/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Status](https://img.shields.io/badge/status-live-brightgreen)](#the-tables)

### Know what the benchmark gave away.

A leaderboard for the [Genomic Benchmarks](https://genomic-benchmarks.github.io/)
corpus — 93 benchmarks curated and audited across seven collections, with
submissions scored on the ten of them in the Core Set. Every table is headed by what `genomic-benchmarks-qc`
measured on that dataset, so a score is never read alone: it is read next to how
much of it a single feature could have recovered.

Every submission against every benchmark is also on a
[web page](https://genomic-benchmarks.github.io/genomic-benchmarks-leaderboard/):
a row per submission, a column per table, each column sortable.

Contributors submit one method's predictions on the public test splits of the
whole Core Set, and we score them. No submitted code is ever executed. Every score
is computed against [`genomic-benchmarks-data`](https://github.com/genomic-benchmarks/genomic-benchmarks-data),
so the rows behind it are ones the person reading it can fetch.

Everything you need is below. [CONTRIBUTING.md](CONTRIBUTING.md) is the full
route — what a submission has to disclose, and what the line above each table
does and does not claim. The per-check results behind that line, for all 93
datasets rather than the scored ten, are [on Zenodo](https://doi.org/10.5281/zenodo.23324188).

## The line above every table

This is not a caveat in small print at the bottom of the page. It is the first
thing on the table, rendered from the QC results published on Zenodo, and here it
is verbatim:

> ### OmniGenBench:promoter_strength_protoplast
>
> Regression · 8,000 train rows · scored on `test` (1,000 rows) · dataset version v1
>
> > Flagged `Warning` on two of the nine class-distribution checks.
> > The strongest single probe, per-sequence dinucleotide content, reaches AUROC 0.608 on the `test` split from that feature alone.
> > 0.70% of the rows in `test` were also found in `train`.
> > The same comparison the other way: 0.29% of the rows in `train` were found in `test`.
> > Measured by `genomic-benchmarks-qc`. The per-check results and a report for every dataset are in [Zenodo record 23324188](https://doi.org/10.5281/zenodo.23324188).

So before you read a single submitted number on this benchmark, you know that
**per-sequence dinucleotide content alone reaches AUROC 0.608** on the split being
scored, and that seven test rows in a thousand are training rows. Every
separability number is a lower bound on what a learned model could recover, which
makes the line a floor to clear rather than a footnote to skip.

## Why that line is there

The measurements are not small, and none of them is visible from a benchmark's
own documentation:

- **One hand-crafted feature already gets a long way.** On the test split of the
  86 datasets where a probe was measured there, the median strongest single probe
  reaches **AUROC 0.684**, and **37 of them sit above 0.700**. That is the
  separability a new method is actually being compared against.
- **Some test splits are largely the training split.** Six datasets have half or
  more of their test rows also present in train — five of them at **100%**. None
  is in the scored ten, and you would not have known without measuring.
- **57 of the 93 were flagged `Fail`** on at least one check of their reference
  split (61 on at least one split).
- **A `Pass` is a screen, not a certificate.** No check flagged any of the ten
  Core Set benchmarks `Fail`. That establishes only that these ten checks, read
  one at a time, do not separate the classes.

The QC results for all 93, scored or not, are
[on Zenodo](https://doi.org/10.5281/zenodo.23324188), because most of what the QC
found is outside the scored ten.

## How it works

1. You open a pull request adding one directory under `submissions/` — a
   `submission.yaml` describing your method, and one gzipped `id,prediction` CSV
   per run, each covering every Core Set scoring split.
2. CI validates it: your IDs must match the scoring splits' ID sets exactly, and
   every prediction must be numeric and finite. A failure names the specific
   mismatch. It runs offline, holds no credential, and executes nothing you wrote.
3. On merge, CI scores it against the pinned dataset version and writes one row
   per scoring split into `results/results.json`, which is committed and
   diffable.
4. The same job regenerates [RESULTS.md](RESULTS.md) and the table below from
   that file, and commits them. Nothing is published by hand.

One public metric per benchmark, the `scoring_metric` `genomic-benchmarks-data`
states for the dataset, so any two entries on a benchmark are directly comparable:
today **average precision** for binary classification and **Spearman ρ** for
regression. Secondary metrics are computed and stored for every submission, and a
classification table also shows each entry's AUROC, in the same units as the probe
AUROC in the QC line above it.

## The tables

<!-- results:begin -->
| Benchmark | Task | Scored on | Entries | Best public metric |
|---|---|---|---|---|
| [BEACON:CRISPROnTarget](RESULTS.md#beaconcrisprontarget) | Regression | `test` | 3 | Spearman ρ 0.3525 |
| [BEACON:MeanRibosomeLoading](RESULTS.md#beaconmeanribosomeloading) | Regression | `test` | 3 | Spearman ρ 0.8119 |
| [genomic-benchmarks:drosophila_enhancers_stark](RESULTS.md#genomic-benchmarksdrosophila_enhancers_stark) | Binary classification | `test` | 3 | Average precision 0.6621 |
| [GUE_v2:epigenetic_marks_prediction_H3K4me3](RESULTS.md#gue_v2epigenetic_marks_prediction_h3k4me3) | Binary classification | `test` | 3 | Average precision 0.7032 |
| [GUE_v2:transcription_factor_prediction_mouse_4](RESULTS.md#gue_v2transcription_factor_prediction_mouse_4) | Binary classification | `test` | 3 | Average precision 0.8358 |
| [miRBench:AGO2_eCLIP_Manakov2022](RESULTS.md#mirbenchago2_eclip_manakov2022--test) | Binary classification | `test` | 3 | Average precision 0.7848 |
| [miRBench:AGO2_eCLIP_Manakov2022](RESULTS.md#mirbenchago2_eclip_manakov2022--test_leftout) | Binary classification | `test_leftout` | 3 | Average precision 0.7804 |
| [mRNABench:rnahl-mouse](RESULTS.md#mrnabenchrnahl-mouse) | Regression | `test` | 3 | Spearman ρ 0.4424 |
| [mRNABench:translation-efficiency-mouse](RESULTS.md#mrnabenchtranslation-efficiency-mouse) | Regression | `test` | 3 | Spearman ρ 0.4882 |
| [OmniGenBench:pro_seq_m_esculenta](RESULTS.md#omnigenbenchpro_seq_m_esculenta) | Binary classification | `test` | 3 | Average precision 0.7559 |
| [OmniGenBench:promoter_strength_protoplast](RESULTS.md#omnigenbenchpromoter_strength_protoplast) | Regression | `test` | 3 | Spearman ρ 0.7599 |

Generated from `results/results.json`; the full tables, each headed by what `genomic-benchmarks-qc` measured on its split, are in [RESULTS.md](RESULTS.md).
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
| [`genomic-benchmarks-audit`](https://github.com/genomic-benchmarks/genomic-benchmarks-audit) | One pinned run of the instrument over all 93 datasets, with [browsable reports](https://genomic-benchmarks.github.io/genomic-benchmarks-audit/) |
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
