"""The Genomic Benchmarks leaderboard scorer.

Three commands, in the order a submission moves through them:

    gb-leaderboard validate   # 2.4 — schema, ID set, numeric predictions
    gb-leaderboard score      # 2.5 — public + secondary metrics, bootstrap CIs
    gb-leaderboard build      # 2.7 — walk submissions/, write results/results.json

This package holds no ground truth and no benchmark data. Everything it knows about a
benchmark it learns through the `gbd` API described in CONTRACT.md section 6.
"""

# The scorer's own version. It is recorded in every result row it writes (CONTRACT.md
# section 5 of the plan's step 2.5: the scorer must be self-describing), so a bump here
# is visible in the published results and must not be made casually.
__version__ = "0.0.0"
