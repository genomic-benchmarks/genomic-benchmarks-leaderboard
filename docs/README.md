# The site

GitHub Pages serves this directory. Nothing is deployed yet and no submissions are
open; what is here is the first build product the site reads.

## `data/catalogue.json`

Every included dataset, with its facets, its splits and its QC panel — the catalogue
of step 4.6 and the panel of step 4.3, in one file. Built by
`scripts/build_catalogue.py` from the pins in `scorer/gb_leaderboard/data/` joined to
the snapshot in `qc/`, and **committed**, for the reason `results/README.md` gives for
`results.json`: the site is static and reads the file directly, so a committed build
product means every change to a published number is diffable in git history.

    scripts/build_catalogue.py            # write it
    scripts/build_catalogue.py --check    # exit 1 if the committed copy is stale

Every input is a committed file, so the build is offline and produces the same bytes
for the same commit. There is no build timestamp in it, deliberately — a diff of the
file is then a diff of what changed rather than of when it ran. What replaces one is
the `provenance` block: the scorer version and the audit run the panels came from.

Ten of the 93 entries are `scored` and link to a ranking table; 83 do not, and that
absence is information. It is how a reader sees that the scored set is a selection,
and what it was selected from.

Two fields the page must not flatten. A check's `flag` is `null` where the check had
nothing to run on, which is not `Pass` — one dataset is test-only, so the leakage scan
had no train split to compare against. And `shares_rows_with` names the entries built
from the same rows: three `mRNABench:mrl-sample-egfp-*` targets over one library, and
the two `OmniGenBench:terminator_strength_*` datasets, whose test splits are the same
1,000 sequences. Presenting those as independent evidence is the overstatement this
project exists to catch.

## What else goes here

- the catalogue page itself, rendering `data/catalogue.json`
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
