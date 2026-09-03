"""The Genomic Benchmarks leaderboard scorer.

Four commands, in the order a submission moves through them:

    gb-leaderboard validate   # schema, ID set, numeric predictions
    gb-leaderboard score      # public + secondary metrics, bootstrap CIs
    gb-leaderboard build      # walk submissions/, write results/results.json
    gb-leaderboard render     # results.json -> RESULTS.md and the README table

This package holds no ground truth and no benchmark data. Everything it knows about a
benchmark it learns through two things and nothing else:

- `gb_leaderboard.benchmarks`, the pinned registry of the 93 benchmark identifiers,
  their splits and their licence tiers, plus this repository's own decisions about
  what is scored. Offline, and small enough to commit.
- `gb_leaderboard.truth`, the only module in the package that imports
  `genomic_benchmarks_data`. That keeps the surface the two repositories have to
  agree on one file long, and it is where the gap between `CONTRACT.md` section 6
  and the API the package actually exposes is recorded.

One thing it reads that is not package data: `gb_leaderboard.qc` takes a path to
`qc/dataset_level_summary.csv`, the pinned rollup of one audit run. It is a
repository file rather than something the wheel carries, because the scorer never
reads it -- only the renderer does, for the line above each table.
"""

# The scorer's own version. It is recorded in every result row it writes (CONTRACT.md
# section 5 of the plan's step 2.5: the scorer must be self-describing), so a bump here
# is visible in the published results and must not be made casually.
__version__ = "0.0.0"
