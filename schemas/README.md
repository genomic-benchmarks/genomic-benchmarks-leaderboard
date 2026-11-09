# Schemas

| File | What |
|---|---|
| `spec_schema_version.json` | The `genomic-benchmarks-data` metadata schema versions the leaderboard understands. `tests/test_contract.py` asserts that every collection file the installed package ships declares one of them. |
| `submission.schema.json` | The submission metadata schema — 14 fields, 11 of them required. |
| `example-submission.yaml` | Every field filled in; validated against the schema on every test run. |

A submission is one method evaluated on the whole Core Set, so `submission.yaml`
names no benchmark, split or dataset version. Every sequence ID names its collection,
dataset, major version and split, which is what lets one prediction file cover every
scoring split and lets the validator diagnose a file for the wrong split or a stale
version from the ID prefix alone.

The format was shaped by reading the prediction files the project's own pipelines
write:

- **Logits.** A CNN writes `-3.75` and `1.66`. Hence `score_scale`, and
  calibration-sensitive secondaries only when `probability` is declared.
- **Extra columns.** The pipelines write `collection,dataset,split,seq_index,label,score,…`.
  Hence: ignore extra columns, reject only a missing `id` or `prediction`.
- **Multi-seed runs.** Hence `runs` and optional `seeds`, with one file a complete
  submission.

What the schema does not check is checked by the validator against the pinned registry
rather than listed here, because a schema that enumerated the Core Set would be a second
copy of `gb_leaderboard/data/core_set.csv`: that every file covers every Core Set scoring
split exactly, and that `runs` and `seeds` agree with the files present.

The leaderboard learns what it knows about a benchmark through the
`genomic-benchmarks-data` API and never reads that repository's metadata files
directly; `gb_leaderboard/truth.py` is the only module that imports it.
