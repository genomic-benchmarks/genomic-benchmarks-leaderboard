# Schemas

| File | What | Step |
|---|---|---|
| `spec_schema_version.json` | The `genomic-benchmarks-data` metadata schema versions the leaderboard understands. Gives the contract test something concrete to assert against. | 2.2 |
| `submission.schema.json` | The submission metadata schema. **Not written yet.** | 2.3 |

`submission.schema.json` is deliberately absent. The field list is settled in step 2.3,
and step 2.8 comes first: converting the 215 existing prediction files into submission
directories is what answers the format questions — logits, extra columns, multi-seed
runs, two scoring splits on `AGO2_eCLIP_Manakov2022` — against files that were not
written with the schema in mind. Freezing the schema before that would be guessing.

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
