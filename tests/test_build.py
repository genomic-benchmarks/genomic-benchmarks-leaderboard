"""`gb-leaderboard build` — the walk, the refusal, and byte-identical output.

Scores through the `local_corpus` route against a synthetic frozen split, the same
fixture and for the same reason as `test_score.py`: the whole path from a directory
on disk to a committed file, without the package and without the 1.1 GB corpus.

That choice makes the refusal easy to test and the happy path awkward, which is the
right way round. `local_corpus` is exactly what must never be published, so it is
what the fixture produces by default; a publishable row is manufactured by
`publishable`, below, which rewrites nothing but `truth_source`.

No metric value is asserted here. What is asserted is that the file is what the
submissions build, that it says so identically twice, and that a row nobody else
could reproduce has no route into it.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import json
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, build, cli, truth, validate
from gb_leaderboard.errors import NotAvailableYet, SubmissionInvalid
from tests.conftest import CLASSIFICATION, REGRESSION, a_submission, write_submission


@pytest.fixture(autouse=True)
def local_route_only(monkeypatch):
    """Pin to `local_corpus`, so a machine with the package does not download."""
    monkeypatch.setattr(truth, "package_available", lambda: False)


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    """A frozen split on disk for both fixture benchmarks."""
    root = tmp_path / "datasets"
    for benchmark_id, target in ((CLASSIFICATION, None), (REGRESSION, None)):
        benchmark = benchmarks.get(benchmark_id)
        split = benchmark.scoring_split()
        directory = root / benchmark.collection
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{benchmark.dataset_name}_{split.split}.csv.gz"
        with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["id", "row_index", "sequence", benchmark.label_col])
            for index, identifier in enumerate(split.iter_ids()):
                value = index % 2 if benchmark.task == "binary_classification" else index / 10
                writer.writerow([identifier, index, "ACGT", value])
    monkeypatch.setenv("GB_LEADERBOARD_LOCAL_CORPUS", str(root))
    return root


@pytest.fixture
def publishable(monkeypatch):
    """Make the fixture's rows look fetched, so the happy path is reachable.

    Only `truth_source` changes -- same rows, same values, same everything else.
    It stands in for the state after the corpus is uploaded, which is the only
    state in which `build` is allowed to write `results/results.json`.
    """
    real = truth.load
    monkeypatch.setattr(
        truth, "load", lambda *args, **kwargs: dataclasses.replace(real(*args, **kwargs), source="package")
    )


DRAWS = 100  # enough to have an interval, few enough to keep the suite quick


def a_run(benchmark_id: str, offset: float = 0.0) -> dict[str, float]:
    """Predictions that vary with row, so no metric is handed a constant column.

    `offset` shifts them, which is enough to make two submissions different
    without this file caring what either scores.
    """
    split = benchmarks.get(benchmark_id).scoring_split()
    return {
        identifier: (index % 7) / 7 + offset
        for index, identifier in enumerate(split.iter_ids())
    }


def submissions(tmp_path: Path, *names_and_documents) -> Path:
    """A `submissions/`-shaped directory holding the given submissions."""
    root = tmp_path / "submissions"
    root.mkdir(exist_ok=True)
    for name, document in names_and_documents:
        write_submission(
            root / name, document, predictions=[a_run(document["benchmark_id"])]
        )
    return root


# --- the walk --------------------------------------------------------------


def test_an_empty_submissions_directory_builds_a_document_with_no_rows(tmp_path: Path):
    """Not an error, deliberately. Empty tables are the launch state.

    Ten tables with nothing in them is still a leaderboard worth publishing,
    because every one of them carries the QC line above it and that is a measured
    floor a submission has to beat. Refusing to build here would mean the whole
    render path stayed untested until the first entry arrived.
    """
    root = tmp_path / "submissions"
    root.mkdir()
    document = build.build(root, draws=DRAWS)
    assert document == {"schema_version": build.SCHEMA_VERSION, "results": []}
    assert len(build.core_set_without_rows(document)) == 10


def test_the_walk_skips_files_and_drafts_and_nothing_else(tmp_path: Path):
    root = tmp_path / "submissions"
    root.mkdir()
    (root / "README.md").write_text("not a submission", encoding="utf-8")
    (root / "_draft-kmer").mkdir()
    (root / ".ipynb_checkpoints").mkdir()
    (root / "2026-09-02-kmer-logreg").mkdir()
    (root / "2026-09-01-earlier").mkdir()
    assert [path.name for path in build.submission_dirs(root)] == [
        "2026-09-01-earlier",
        "2026-09-02-kmer-logreg",
    ]


def test_a_directory_that_is_not_a_submission_is_reported_not_ignored(tmp_path: Path):
    """The failure mode this avoids is silence.

    A directory the walk skipped is a submission that never appears in a table and
    whose author is never told why. So anything not named as a draft is validated,
    and a directory holding nothing fails as a submission holding nothing.
    """
    root = tmp_path / "submissions"
    (root / "2026-09-02-empty").mkdir(parents=True)
    with pytest.raises(SubmissionInvalid) as raised:
        build.build(root, draws=DRAWS)
    assert any("submission.yaml" in problem.where for problem in raised.value.problems)


def test_every_bad_submission_is_reported_in_one_pass(tmp_path: Path):
    root = submissions(
        tmp_path,
        ("2026-09-02-one", a_submission(runs=9)),
        ("2026-09-03-two", a_submission(param_count=-1)),
    )
    with pytest.raises(SubmissionInvalid) as raised:
        build.build(root, draws=DRAWS)
    where = {problem.where.split("/")[0] for problem in raised.value.problems}
    assert where == {"2026-09-02-one", "2026-09-03-two"}


# --- what a published row says ---------------------------------------------


def test_the_row_carries_no_clock_and_no_caller_path(tmp_path: Path, corpus, publishable):
    """The two fields dropped on the way in, and what replaces them.

    A wall clock would make every build differ from the last, which is what
    `--check` exists to detect; a path would differ between two machines building
    the same submission. What a reader needs instead is provenance, and every
    piece of it is still on the row.
    """
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    row = build.build(root, draws=DRAWS)["results"][0]
    assert "scored_at" not in row
    assert "submission_path" not in row
    assert row["submission"] == "2026-09-02-kmer-logreg"
    assert row["submitted"] == "2026-09-02"
    for field in (
        "scorer_version",
        "dataset_version",
        "data_package_version",
        "split_hash",
        "truth_source",
    ):
        assert row[field], field


def test_rows_are_ordered_by_identity_and_not_by_score(tmp_path: Path, corpus, publishable):
    """So one new entry is one new line in the diff.

    Ranking is the renderer's job. If this file sorted by metric, a good
    submission would reshuffle a table's worth of rows and a reviewer would have
    to read all of them to find the one that arrived.
    """
    root = tmp_path / "submissions"
    root.mkdir()
    write_submission(
        root / "2026-09-03-second",
        a_submission(),
        predictions=[a_run(CLASSIFICATION, 0.9)],
    )
    write_submission(
        root / "2026-09-01-first",
        a_submission(),
        predictions=[a_run(CLASSIFICATION, 0.1)],
    )
    write_submission(
        root / "2026-09-02-regression",
        a_submission(benchmark_id=REGRESSION),
        predictions=[a_run(REGRESSION, 0.5)],
    )
    rows = build.build(root, draws=DRAWS)["results"]
    assert [(row["benchmark_id"], row["submission"]) for row in rows] == [
        (REGRESSION, "2026-09-02-regression"),
        (CLASSIFICATION, "2026-09-01-first"),
        (CLASSIFICATION, "2026-09-03-second"),
    ]


def test_two_builds_of_the_same_submissions_are_byte_identical(
    tmp_path: Path, corpus, publishable
):
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    assert build.render(build.build(root, draws=DRAWS)) == build.render(build.build(root, draws=DRAWS))


# --- the refusal -----------------------------------------------------------


def test_a_local_corpus_row_is_not_written(tmp_path: Path, corpus):
    """The rule `results/README.md` has stated since before there was a file.

    A number scored against a filesystem in this building is not reproducible by
    the person reading it, so it is not a published result. This is where that
    stops being a convention.
    """
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    document = build.build(root, draws=DRAWS)
    assert build.unpublishable(document) == [("2026-09-02-kmer-logreg", "local_corpus")]

    out = tmp_path / "results.json"
    with pytest.raises(NotAvailableYet, match="nobody else can fetch"):
        build.write(document, out)
    assert not out.exists()


def test_a_mirrored_row_is_refused_for_the_same_reason(tmp_path: Path, corpus, monkeypatch):
    """`package+local_mirror` is the production code path and still unfetchable.

    It is a distinct value rather than folded into `local_corpus` because the two
    are not equally close to the real thing -- `truth.py` argues that. Neither is
    publishable, which is the only thing this has to hold.
    """
    real = truth.load
    monkeypatch.setattr(
        truth,
        "load",
        lambda *a, **k: dataclasses.replace(real(*a, **k), source="package+local_mirror"),
    )
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    document = build.build(root, draws=DRAWS)
    assert build.unpublishable(document) == [
        ("2026-09-02-kmer-logreg", "package+local_mirror")
    ]


def test_allow_local_writes_somewhere_the_renderer_does_not_read(tmp_path: Path, corpus):
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    out = tmp_path / "results.local.json"
    build.write(build.build(root, draws=DRAWS), out, allow_local=True)
    assert json.loads(out.read_text())["results"][0]["truth_source"] == "local_corpus"


def test_allow_local_still_cannot_write_the_published_file(tmp_path: Path, corpus, monkeypatch):
    """The half of the guard that matters more than the flag.

    A maintainer who passes both `--allow-local` and the published path has asked
    for something that would put an unverifiable number in front of a reader, and
    the flag does not mean that.
    """
    monkeypatch.setattr(build, "RESULTS", tmp_path / "results.json")
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    with pytest.raises(ValueError, match="cannot write to"):
        build.write(build.build(root, draws=DRAWS), build.RESULTS, allow_local=True)
    assert not build.RESULTS.exists()


def test_a_publishable_document_writes_to_the_published_file(tmp_path: Path, corpus, publishable):
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    out = tmp_path / "results.json"
    build.write(build.build(root, draws=DRAWS), out)
    assert json.loads(out.read_text())["results"][0]["truth_source"] == "package"


# --- staleness -------------------------------------------------------------


def test_an_absent_file_is_stale(tmp_path: Path):
    root = tmp_path / "submissions"
    root.mkdir()
    assert build.stale(build.build(root, draws=DRAWS), tmp_path / "nothing.json") == (
        "nothing.json does not exist"
    )


def test_a_file_that_matches_is_not_stale(tmp_path: Path, corpus, publishable):
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    document = build.build(root, draws=DRAWS)
    out = build.write(document, tmp_path / "results.json")
    assert build.stale(document, out) is None


def test_staleness_names_the_row_that_arrived(tmp_path: Path, corpus, publishable):
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    out = build.write(build.build(root, draws=DRAWS), tmp_path / "results.json")
    write_submission(
        root / "2026-09-03-second", a_submission(), predictions=[a_run(CLASSIFICATION)]
    )
    difference = build.stale(build.build(root, draws=DRAWS), out)
    assert difference is not None
    assert "2026-09-03-second" in difference


def test_staleness_names_the_value_that_moved(tmp_path: Path, corpus, publishable):
    """A different event from a row arriving, and reported as one.

    A row gained is a submission being merged. A value moving on a row that was
    already there is the scorer or a pin having changed under a number that is
    already published, which is the one that needs reading before it is committed.
    """
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    out = build.write(build.build(root, draws=DRAWS), tmp_path / "results.json")
    document = json.loads(out.read_text())
    document["results"][0]["public_value"] = 0.999
    out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    difference = build.stale(build.build(root, draws=DRAWS), out)
    assert difference is not None and "public_value" in difference


def test_the_same_rows_formatted_differently_says_so(tmp_path: Path, corpus, publishable):
    """`--check` compares bytes, so it has to explain a difference of only bytes."""
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    document = build.build(root, draws=DRAWS)
    out = tmp_path / "results.json"
    out.write_text(json.dumps(document, indent=4, sort_keys=True) + "\n", encoding="utf-8")
    assert build.stale(document, out) == (
        "results.json holds the same rows, formatted differently"
    )


# --- the command -----------------------------------------------------------


def test_the_cli_exit_codes(tmp_path: Path, corpus, publishable, monkeypatch, capsys):
    """0 built, 1 bad submission, 3 nothing anyone can fetch, 4 stale.

    Through `cli.main`, so at the published draw count -- the command has no knob
    for it and should not grow one. It is the slowest test in the file and it is
    the one that covers the whole path a merge takes.
    """
    published = tmp_path / "results.json"
    monkeypatch.setattr(build, "RESULTS", published)
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))

    assert cli.main(["build", "--submissions", str(root)]) == 0
    assert published.is_file()
    assert cli.main(["build", "--submissions", str(root), "--check"]) == 0

    write_submission(
        root / "2026-09-03-second", a_submission(), predictions=[a_run(CLASSIFICATION)]
    )
    assert cli.main(["build", "--submissions", str(root), "--check"]) == 4
    assert "run `gb-leaderboard build`" in capsys.readouterr().err

    write_submission(root / "2026-09-04-broken", a_submission(runs=9))
    assert cli.main(["build", "--submissions", str(root), "--check"]) == 1


def test_the_cli_reports_an_unpublishable_row_as_exit_three(
    tmp_path: Path, corpus, monkeypatch, capsys
):
    monkeypatch.setattr(build, "RESULTS", tmp_path / "results.json")
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    assert cli.main(["build", "--submissions", str(root)]) == 3
    assert "--allow-local" in capsys.readouterr().err
    assert not build.RESULTS.exists()


def test_the_cli_says_which_core_set_benchmarks_have_no_entry(
    tmp_path: Path, corpus, publishable, capsys
):
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    cli.main(
        ["build", "--submissions", str(root), "--out", str(tmp_path / "results.json")]
    )
    out = capsys.readouterr().out
    assert "9 Core Set benchmark(s) with no entry" in out
    assert CLASSIFICATION not in out


# --- what --check can still say when nothing can be scored -----------------
#
# The state these cover is the prototype's ordinary one and lasts until the
# corpus is fetchable (`Leaderboard_prototype_plan.md` section 5): submissions are
# in the repository, `results/results.json` has no row for them yet, and the
# offline CI job cannot score a single one. `--check` has to stay a gate through
# that without being red about it, and without quietly becoming a check of
# nothing.


@pytest.fixture
def no_corpus(monkeypatch):
    """Neither route to the truth. `local_route_only` has already refused the package."""
    monkeypatch.delenv("GB_LEADERBOARD_LOCAL_CORPUS", raising=False)


def _published(path: Path, *keys: tuple[str, str, str]) -> Path:
    """A `results.json` holding rows with these identities and nothing else."""
    path.write_text(
        json.dumps(
            {
                "schema_version": build.SCHEMA_VERSION,
                "results": [
                    {
                        "benchmark_id": benchmark_id,
                        "scoring_split": split,
                        "submission": submission,
                    }
                    for benchmark_id, split, submission in keys
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_membership_answers_without_scoring_anything(tmp_path: Path, no_corpus):
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    results = _published(tmp_path / "results.json")
    orphaned, awaiting = build.membership(root, results)
    assert orphaned == []
    assert awaiting == [f"{CLASSIFICATION}[test]/2026-09-02-kmer-logreg"]


def test_a_row_whose_submission_is_not_in_the_repository_is_orphaned(
    tmp_path: Path, no_corpus
):
    """The half of `--check` that survives with no corpus, and the reason it does.

    A published row naming a directory nobody can find cannot be checked against
    anything, and no amount of waiting for an upload changes that.
    """
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    results = _published(
        tmp_path / "results.json", (CLASSIFICATION, "test", "2026-08-01-vanished")
    )
    orphaned, awaiting = build.membership(root, results)
    assert orphaned == [f"{CLASSIFICATION}[test]/2026-08-01-vanished"]
    assert awaiting == [f"{CLASSIFICATION}[test]/2026-09-02-kmer-logreg"]


def test_check_passes_without_a_corpus_and_says_what_it_did_not_check(
    tmp_path: Path, no_corpus, monkeypatch, capsys
):
    monkeypatch.setattr(build, "RESULTS", _published(tmp_path / "results.json"))
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))

    assert cli.main(["build", "--submissions", str(root), "--check"]) == 0
    out = capsys.readouterr().out
    assert "1 submission(s) not scored yet" in out
    assert "no published value was recompared" in out
    assert "2026-09-02-kmer-logreg" in out


def test_check_without_a_corpus_still_fails_on_an_orphaned_row(
    tmp_path: Path, no_corpus, monkeypatch, capsys
):
    monkeypatch.setattr(
        build,
        "RESULTS",
        _published(
            tmp_path / "results.json", (CLASSIFICATION, "test", "2026-08-01-vanished")
        ),
    )
    root = submissions(tmp_path, ("2026-09-02-kmer-logreg", a_submission()))
    assert cli.main(["build", "--submissions", str(root), "--check"]) == 4
    assert "2026-08-01-vanished" in capsys.readouterr().err


def test_a_malformed_submission_outranks_an_unreachable_corpus(
    tmp_path: Path, no_corpus, capsys
):
    """Exit 1 before exit 3, whichever directory the walk reaches first.

    Every submission is validated before any is scored, so a build against a
    corpus nobody can fetch still reports the submitter's mistake rather than
    ours. The valid submission sorts first by name, which is what would have made
    the scorer raise before the broken one was ever read.
    """
    root = submissions(tmp_path, ("2026-09-02-fine", a_submission()))
    write_submission(root / "2026-09-03-broken", a_submission(runs=9))

    with pytest.raises(SubmissionInvalid) as raised:
        build.build(root, draws=DRAWS)
    assert {problem.where.split("/")[0] for problem in raised.value.problems} == {
        "2026-09-03-broken"
    }
    assert cli.main(["build", "--submissions", str(root), "--check"]) == 1
