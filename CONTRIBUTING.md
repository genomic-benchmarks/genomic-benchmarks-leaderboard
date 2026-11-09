# Submitting to the leaderboard

You open a pull request adding one directory. Nothing you write is executed — CI
reads two kinds of file, `submission.yaml` and gzipped `id,prediction` CSV, and
that is the whole security model of this format. It is worth more than any feature
that would erode it, so predictions are never notebooks, containers or weights.

**A submission is one method evaluated on the whole Core Set.** One directory, and
in it one prediction file per run, each holding a prediction for every ID of every
Core Set scoring split. The maintainer random baseline under `submissions/` came
through exactly this route.

## The route

1. **Fork this repository.**
2. **Add one directory** under `submissions/`, named
   `<YYYY-MM-DD>-<method-slug>` — the submission date and a lower-case,
   hyphenated method name:

   ```
   submissions/2026-11-12-kmer-logreg/
   ├── submission.yaml
   └── predictions/
       ├── run_0.csv.gz
       └── run_1.csv.gz
   ```

   The date is published as a column and is deliberately not a field inside
   `submission.yaml`: a date you type about your own pull request is a date that
   can disagree with the pull request, and the directory name is what git records.

3. **Write `submission.yaml`.** Copy
   [schemas/example-submission.yaml](schemas/example-submission.yaml), which is a
   real file with every field filled in and is validated against the schema on
   every test run. What each field means is in
   [schemas/submission.schema.json](schemas/submission.schema.json); why the
   format is shaped this way is in [schemas/README.md](schemas/README.md).

4. **Write the predictions.** One gzipped CSV per run, `run_0.csv.gz` upward,
   numbered contiguously, each covering every Core Set scoring split:

   ```
   id,prediction
   GUE_v2:transcription_factor_prediction_mouse_4:v1:test:0000000,0.0412
   GUE_v2:transcription_factor_prediction_mouse_4:v1:test:0000001,0.9931
   ...
   BEACON:CRISPROnTarget:v1:test:0000415,0.3307
   ...
   miRBench:AGO2_eCLIP_Manakov2022:v1:test_leftout:0020053,0.7741
   ```

   Every sequence ID names its collection, dataset, version and split, so the rows
   need no other column and may come in any order. The rows to predict come from
   [`genomic-benchmarks-data`](https://github.com/genomic-benchmarks/genomic-benchmarks-data),
   which serves each split with its `id` column:

   ```python
   import genomic_benchmarks_data as gbd

   for collection, datasets in gbd.list_datasets(core_set=True).items():
       for dataset_name in datasets:
           info = gbd.get_dataset_info(collection, dataset_name)
           for split in info["scoring_splits"]:
               rows = gbd.load_dataset(collection, dataset_name, split)  # id, sequence(s), label
   ```

   The column is `prediction` rather than `score` because it carries a class score
   or a continuous value depending on the task; for binary classification it is the
   score for the benchmark's `positive_label`, which the table states. Extra
   columns are ignored rather than rejected — a richer file is a valid file, and
   only a missing `id` or `prediction` is a failure.

   Each file's IDs must be **exactly** the Core Set scoring splits' ID sets: every
   split covered, no extras, none missing. They are regenerated positionally from
   pinned row counts, so you can check this yourself with no network and no corpus:

   ```
   pip install -e .
   gb-leaderboard validate submissions/2026-11-09-random-baseline
   ```

   That path is a real directory — the maintainer baseline — so the command runs
   before you have written anything, and shows you what the validator says about a
   submission it accepts.

5. **Open the pull request.** CI runs the same `validate` and comments its report.
   It collects every problem before giving up, so one round trip tells you about <!-- vocab-ok: flaw # the validator's own term for a malformed submission file, not a claim about a dataset -->
   all of them rather than the first.

6. **On merge** the tables regenerate. `gb-leaderboard build` scores every
   submission into `results/results.json`, `gb-leaderboard render` turns that into
   [RESULTS.md](RESULTS.md) and the table in the README, and both are committed.
   Nobody publishes anything by hand.

Scoring happens on merge rather than on the pull request: scoring on every push
would download every scoring split, the largest 324,171 rows, each time. Merge is
where that cost is paid once.

## Which benchmarks a submission covers

All nine Core Set benchmarks, the datasets `genomic-benchmarks-data` marks
`core_set`: those `genomic-benchmarks-qc` flagged no `Fail` on, then selected to
span the corpus. They are listed in [RESULTS.md](RESULTS.md), ten tables for nine
benchmarks because `miRBench:AGO2_eCLIP_Manakov2022` is scored on both `test` and
`test_leftout`.

**Every submission covers all of them.** A method that cannot be run on one of the
nine cannot be submitted, and that is deliberate: a method that appears only on the
benchmarks it does well on is selective reporting, and the tables would no longer
compare like with like.

The QC results for the other 84 datasets are [on Zenodo](https://doi.org/10.5281/zenodo.22288543) with the rest. Rows
for one of them are refused by name rather than as unknown, because "not scored"
and "not a benchmark" are different answers.

## What a submission has to disclose, and why

### Test labels are public

Contributors need them to know what they are predicting, and for 85 of the corpus's
234 split files the labels are published upstream anyway. There is no withheld-label
path and there is no plan for one.

So this has to be said plainly: **a submitter can tune against the test split and
we cannot detect it.** No validation catches it, no metric reveals it, and nothing
in this repository claims otherwise. What stands in for detection is disclosure —
every submission declares its training data and its pretraining corpus, and those
declarations are published beside the score for a reader to weigh.

### Declare your pretraining corpus

A DNA foundation model pretrained on the whole human genome has, in a meaningful
sense, already seen the test set. That cannot be solved, only made visible, and
`pretraining_corpus` is where it becomes visible. It is also a grouping variable
worth reading: "pretrained on human, evaluated on cassava" is a different claim
from the same model on a human promoter set.

`none` is a real and respectable answer. A model fitted only on each benchmark's own
train split should say so.

### Some of the corpus is ours

Two of the seven audited collections were curated by this project rather than by a
third party, `genomic-benchmarks` among them. A leaderboard whose maintainers wrote
both the benchmark and the baseline should say so where a reader will see it rather
than leave it to be worked out from an author list. Every row also states whether
it is a `maintainer baseline` or a `community` submission, and the two are never
blurred.

Each collection has its own citation, so a number reported on a benchmark should
credit the collection that built it as well as this project.

## What the line above each table claims

Every table in [RESULTS.md](RESULTS.md) carries what `genomic-benchmarks-qc`
measured on the split it scores. Six sentences on how to read it, because a reader who
sees `Fail` above a table will ask whether the dataset is bad and deserves the
honest answer rather than an inference:

1. A **flag** is the tool's output on one of ten checks, never a judgement about
   the dataset. Say "flagged `Fail` on dinucleotide content", not "failed".
2. A **probe** is one hand-crafted feature used as a single-feature classifier.
   Its AUROC measures that the class label is recoverable from that feature alone.
3. It does **not** establish that the dataset is defective. A compositional
   difference between classes may be genuine biology — promoters really are
   GC-rich — and measurement cannot tell the two apart.
4. What it does establish is stronger and is about your score: if a label is
   recoverable from feature F alone, a number on this benchmark cannot distinguish
   a model that has learned biology from one that computes F.
5. **Train–test leakage is different** and needs no hedge. Rows of one split
   present in another is a defect, and the percentage is stated with both splits
   named.
6. **A `Pass` is not a certificate.** It establishes only that these ten checks do
   not separate the classes. Every separability number is a lower bound on what a
   learned model could recover, and a dataset passing every check is unscreened
   with respect to everything the checks do not measure. The launch set is called
   the Core Set for exactly this reason, and not something warmer.

The per-check results and a report for every dataset are in the
[QC record on Zenodo](https://doi.org/10.5281/zenodo.22288543), which each table links. `VOCABULARY.md` is the
convention all of this copy is bound by.

## Rules

**Resubmission is a new directory, never an edit to an existing one.** Published
results do not move. A revised method is a new entry with its own date, and the old
row stays where it is under the version it was computed on.

**One public metric per benchmark**, the `scoring_metric` `genomic-benchmarks-data`
states for the dataset, so any two entries on a benchmark are directly comparable:
today average precision for binary classification and Spearman ρ for regression.
Secondary metrics are computed and stored for every submission, and a
classification table also shows each entry's AUROC, in the same units as the probe
AUROC in the QC line above it. It is never the sort key.

**Seeds are not required.** Requiring three would exclude exactly the expensive
fine-tuned genomic-LM submissions this leaderboard most wants to see. One run is a
complete submission. Where there is more than one, the mean is published and a seed
standard deviation is reported beside it — and the `runs` column is never sorted by,
because a deterministic model with one run is not worse than a stochastic one with
three.

**No entry is bolded as a winner.** Rank is a row number. Two entries whose
intervals overlap have not been separated, and `gb-leaderboard score --against`
runs a paired bootstrap on the difference, which is the comparison that can be read
as one.

**A code link is required.** A number nobody can trace to the code that produced it
is not a result. A paper link is optional — a method may be submitted before it is
written up.

**On a dataset version bump.** Versions are per dataset. A minor bump carries
existing results over: the rows are the same rows and the IDs do not move. A major
bump regenerates every ID from zero, so results computed on the previous version
cannot be compared with the new ones and the table is archived under the version it
belongs to. The major version is part of every sequence ID, and `validate` refuses
IDs carrying a version the corpus is not frozen at.

## Why your dataset might not be in the corpus

The corpus is 93 datasets of 147 assessed. A dataset is included when it meets all
six criteria:

1. **The task is binary classification or regression.** One label column, either
   two classes or a continuous target.
2. **The input is sequence only.** A model must be able to predict from the
   sequence columns alone. Several sequence columns are fine — miRBench pairs a
   gene fragment with a non-coding RNA, and both are sequences.
3. **Both classes are present in every split.** AUROC is undefined otherwise.
4. **The training data is large enough to train on.** At least 500 examples per
   class in train; for regression, per group after binarising the target at its
   median. Below that, differences between methods are dominated by variance. A
   dataset with no train split of its own is not excluded by this — being
   evaluation-only is a legitimate thing to be, and it is why `training_data` is a
   required field.
5. **The licence permits redistribution**, since this project publishes copies.
6. **At least one split can be scored.** Beyond that no particular split structure
   is required.

Of the 54 exclusions, 43 are criterion 1. What is left out is overwhelmingly what
this format cannot yet express — Gene Ontology term prediction, subcellular
localisation, nucleotide-level annotation, multi-variable regression — rather than
datasets judged to be poor. Criterion 1 is the one most likely to change; relaxing
it alone would readmit 43 benchmarks.

**A `Fail` flag is not an exclusion.** A dataset a single feature separates, or
whose splits share near-identical sequences, stays in with its measurements
published above it. Removing flagged benchmarks would hide the measurement;
publishing it lets you decide what a result there is worth.

An exclusion is recorded against a dataset version and is reversible: a later
version can be included, arriving like any other included dataset. The full
147-dataset census is the paper's to publish.

## Questions

Open an issue. If a published number of ours turns out to be wrong, say so — the
`contact` field on every row exists so that the same courtesy runs both ways.
