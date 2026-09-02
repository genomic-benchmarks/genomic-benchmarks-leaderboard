# The site

GitHub Pages serves this directory. It is empty because the site is built in Phase 4 —
nothing is deployed and no submissions are open.

What goes here:

- one table per benchmark, with **the QC panel above it** rather than beside it: the
  leakage percentage and the strongest single-feature probe for that dataset, so a
  submitted score is read next to the measurement of how much of it a single feature
  could have recovered
- the rules page, including the disclosure that test labels are public and that the
  leaderboard therefore runs on trust
- the inclusion criteria as published policy: 147 datasets assessed, 93 included, and
  the reason each of the other 54 is out

Because the organisation site is a user page, this repository publishes to
`genomic-benchmarks.github.io/genomic-benchmarks-leaderboard/` with no cross-repo
deploy step.

## Copy here is bound by the vocabulary

Every page in this directory is scanned by `tools/vocab_check.py`, which reads
`VOCABULARY.md`. Run it before publishing copy. The rules that bite hardest on a
leaderboard page: claim what was measured and not what caused it; `Pass`, `Warning`,
`Fail` and `Unknown` are the tool's flags, capitalised, never a judgement about the
dataset; `Pass` never licenses `clean`, because every separability number is a lower
bound on what a learned model could recover.
