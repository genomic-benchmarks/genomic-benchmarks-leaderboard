# Schemas

| File | What | Step |
|---|---|---|
| `spec_schema_version.json` | The `genomic-benchmarks-data` metadata schema versions the leaderboard understands. Gives the contract test something concrete to assert against. | 2.2 |
| `submission.schema.json` | The submission metadata schema — 17 fields, 13 of them required. | 2.3 |

`submission.schema.json` was held back until the format questions had answers, and it
now has them. The plan's route to those answers was step 2.8, converting the 215
existing prediction files into submission directories; that step is not being taken,
because those runs are QC instrumentation rather than methods anyone proposed as a
baseline, and ingesting them would publish them as one. What they are still good for is
the shape of a real prediction file, and the four questions were settled by reading
them:

- **Logits.** `model_experiment`'s CNN writes `-3.75` and `1.66`. Hence `score_scale`,
  and hence calibration-sensitive secondaries only when `probability` is declared.
- **Extra columns.** Both pipelines write
  `collection,dataset,split,seq_index,label,score,…`. Hence: ignore extra columns,
  reject only a missing `id` or `prediction`.
- **Multi-seed runs.** 123 files across learners and seeds. Hence `runs` and optional
  `seeds`, with one file a complete submission.
- **Two scoring splits.** `AGO2_eCLIP_Manakov2022` has `test` and `test_leftout`. Hence
  `scoring_split`, required only where there is a choice — which the schema cannot
  express, because the condition is a property of the benchmark.

Three checks are the validator's (2.4) and not the schema's, all for the same reason: a
schema that enumerated the 93 benchmark IDs would be a second copy of
`gb_leaderboard/data/frozen_splits.csv` and would go stale the first time one was
renamed. So `benchmark_id` is pattern-checked here and resolved there, `scoring_split`
is a free string here and checked against the benchmark's scoring splits there, and
`runs` is a positive integer here and compared to the number of files there.

The contract this pins against is `CONTRACT.md` §6: the leaderboard learns everything it
knows about a benchmark through the `gbd` API and never reads the data repository's
metadata files.

**The pin now names a real version.** It reads 1.0, which is what the data repository
publishes and what `gbd.schema_version()` returns: the repository numbers its own schema,
requires the version on every collection file and pins it there with `const`, so the
number and the shape it names cannot drift apart. The earlier 1.7 was invented here
before any of that existed and nothing was ever published against it.

**The assertion still cannot run**, for a reason outside this file. Per `DATA_PACKAGE.md`
§2.1, the package bundles no metadata — `metadata/` is gitignored, absent from disk, and
not force-included into the wheel — so `gbd.schema_version()` raises today rather than
returning. When those seven JSONs are committed and resolve in an installed wheel, 2.6
asserts against this file unchanged.

Two wordings this outruns, both waiting on decisions recorded elsewhere. `CONTRACT.md`
§6 still calls the field `spec_schema_version` and still carries it on a
`benchmark_spec()` return type; the field is `schema_version` on the metadata and
`benchmark_spec()` is withdrawn, which are two of the eleven contract edits in the data
package plan §3.7. The file keeps its name until that edit is taken.
