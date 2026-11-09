"""`gb-leaderboard validate`.

The tests that matter are about the ID sets: every run file must hold exactly the
union of the Core Set scoring splits' IDs, checked against pinned CSV rather than a
download, exactly in both directions, and with a block of wrong rows reported as
one problem naming what is wrong rather than as thousands of unexpected IDs.

Run against `small_core_set`; `tests/test_submissions.py` uses the real one.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, validate
from gb_leaderboard.cli import main
from gb_leaderboard.errors import SubmissionInvalid
from tests.conftest import (
    CLASSIFICATION,
    REGRESSION,
    a_run,
    a_submission,
    ids_of,
    write_run,
    write_submission,
)

pytestmark = pytest.mark.usefixtures("small_core_set")


def messages(problems) -> str:
    return "\n".join(str(problem) for problem in problems)


def without(run: dict[str, float], benchmark_id: str) -> dict[str, float]:
    """`run` with every row of one benchmark taken out."""
    return {identifier: value for identifier, value in run.items() if not identifier.startswith(benchmark_id + ":")}


def test_a_good_submission_passes(submission: Path):
    validated, problems = validate.check(submission)
    assert problems == []
    assert validated is not None
    assert [entry.key for entry in validated.entries] == [
        (CLASSIFICATION, "test"),
        (REGRESSION, "test"),
    ]
    assert all(len(entry.runs) == 1 for entry in validated.entries)
    assert len(validated.entries[0].runs[0].values) == 1883
    assert len(validated.entries[1].runs[0].values) == 416
    assert validated.n_ids == 1883 + 416


def test_the_submitted_date_and_the_slug_come_off_the_directory_name(submission):
    validated, problems = validate.check(submission)
    assert problems == []
    assert validated is not None
    assert validated.submitted == "2026-09-02"
    assert validated.slug == "kmer-logreg"
    assert validated.directory == "2026-09-02-kmer-logreg"


@pytest.mark.parametrize(
    "name",
    [
        "kmer-logreg",           # no date
        "2026-9-3-kmer-logreg",  # not zero-padded
        "2026-09-02",            # no slug
        "2026-09-02-KmerLogreg", # upper case
        "2026-09-02-kmer_logreg",# underscore
        "2026-09-02--kmer",      # empty segment
    ],
)
def test_a_directory_the_convention_does_not_cover_is_a_problem(tmp_path: Path, name):
    """The submission date is published from the directory name, so a name it
    cannot be read out of is a validation failure, not a naming preference."""
    directory = write_submission(tmp_path / name)
    _, problems = validate.check(directory)
    assert [problem for problem in problems if problem.where == name], problems


def test_a_well_shaped_name_carrying_an_impossible_date_is_its_own_problem(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-02-30-kmer-logreg")
    _, problems = validate.check(directory)
    assert len(problems) == 1
    assert "is not a date" in problems[0].message


def test_load_raises_with_every_problem(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(method_name="", param_count=-1),
    )
    with pytest.raises(SubmissionInvalid) as raised:
        validate.load(directory)
    assert len(raised.value.problems) >= 2


def test_block_style_yaml_is_what_a_contributor_actually_writes(tmp_path: Path):
    directory = tmp_path / "2026-09-02-handwritten"
    (directory / "predictions").mkdir(parents=True)
    (directory / "submission.yaml").write_text(
        "\n".join(
            [
                "data_package_version: 0.0.1 (e64ec00)",
                "method_name: hand-written",
                "authors:",
                "  - A Contributor",
                "contact: contributor@example.org",
                "code_url: https://github.com/example/x",
                "param_count: 0",
                "training_data: none",
                "pretraining_corpus: none",
                "submission_type: community",
                "score_scale: unbounded",
                "runs: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    write_run(directory / "predictions" / "run_0.csv.gz", a_run(0.0))
    validated, problems = validate.check(directory)
    assert problems == []
    assert validated is not None


def test_a_missing_submission_yaml_is_named(tmp_path: Path):
    (tmp_path / "2026-09-02-a-method" / "predictions").mkdir(parents=True)
    _, problems = validate.check(tmp_path / "2026-09-02-a-method")
    assert "submission.yaml: is missing" in messages(problems)


def test_unparseable_yaml_is_not_a_traceback(tmp_path: Path):
    directory = tmp_path / "2026-09-02-a-method"
    directory.mkdir()
    (directory / "submission.yaml").write_text("method_name: [unclosed\n", encoding="utf-8")
    _, problems = validate.check(directory)
    assert "not valid YAML" in messages(problems)


def test_schema_problems_point_at_their_field(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method", a_submission(score_scale="logit"))
    _, problems = validate.check(directory)
    assert any(problem.where == "submission.yaml:score_scale" for problem in problems)


def test_a_one_benchmark_submission_is_refused(tmp_path: Path):
    """A submission is the whole Core Set: naming one benchmark is a schema
    problem, and a file holding one benchmark's rows leaves the others uncovered."""
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(benchmark_id=CLASSIFICATION),
        predictions=[without(a_run(), REGRESSION)],
    )
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "benchmark_id" in text
    assert f"has no predictions for {REGRESSION} [test]" in text


def test_a_missing_scoring_split_is_named_once(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        predictions=[without(a_run(), CLASSIFICATION)],
    )
    _, problems = validate.check(directory)
    assert len(problems) == 1
    assert f"has no predictions for {CLASSIFICATION} [test]" in problems[0].message
    assert "1,883 ids" in problems[0].message


def test_rows_for_a_split_that_is_not_scored_are_one_problem(tmp_path: Path):
    """Train predictions alongside test are a misunderstanding worth naming."""
    run = a_run()
    run.update({identifier: 0.5 for identifier in ids_of(REGRESSION, "train")})
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run])
    _, problems = validate.check(directory)
    assert len(problems) == 1
    text = problems[0].message
    assert "1,453 id(s) begin 'BEACON:CRISPROnTarget:v1:train:'" in text
    assert "is scored on `test`, not on `train`" in text


def test_a_benchmark_outside_the_core_set_says_so(tmp_path: Path):
    """The sibling of a Core Set benchmark is in the corpus and is not scored."""
    run = without(a_run(), CLASSIFICATION)
    run.update({identifier: 0.5 for identifier in ids_of("GUE_v2:transcription_factor_prediction_mouse_3")})
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run])
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "GUE_v2:transcription_factor_prediction_mouse_3 is in the corpus but not in the Core Set" in text
    assert f"has no predictions for {CLASSIFICATION} [test]" in text
    assert len(problems) == 2


def test_an_unknown_benchmark_says_so(tmp_path: Path):
    run = a_run()
    run["genomic-benchmarks_v1:human_ocr_ensembl:v1:test:0000000"] = 0.5
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run])
    _, problems = validate.check(directory)
    assert "genomic-benchmarks_v1:human_ocr_ensembl is not a benchmark in the corpus" in messages(problems)


def test_a_file_for_the_wrong_version_says_which_field_moved(tmp_path: Path):
    run = {
        identifier.replace(":v1:", ":v0:") if identifier.startswith(REGRESSION) else identifier: value
        for identifier, value in a_run().items()
    }
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run])
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "The ids are for v0; this split is frozen at v1" in text
    assert "cannot be scored against" in text


def test_ids_that_are_not_ids_say_so(tmp_path: Path):
    run = a_run()
    run["seq_142_test"] = 0.5
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run])
    _, problems = validate.check(directory)
    assert "not in <collection>:<dataset>:<version>:<split>:<index> form" in messages(problems)


def test_a_missing_id_is_reported_with_examples(tmp_path: Path):
    identifiers = ids_of(CLASSIFICATION)
    run = a_run()
    for identifier in identifiers[-3:]:
        del run[identifier]
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run])
    _, problems = validate.check(directory)
    text = messages(problems)
    assert f"holds 1,880 of {CLASSIFICATION} [test]'s 1,883 ids" in text
    assert "3 missing" in text
    assert identifiers[-3] in text


def test_an_extra_id_is_reported_too(tmp_path: Path):
    run = a_run()
    run[f"{CLASSIFICATION}:v1:test:0009999"] = 0.5
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[run])
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "1 not in the split" in text
    assert "0009999" in text


def test_extra_columns_are_ignored_not_rejected(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method", extra_columns=True)
    validated, problems = validate.check(directory)
    assert problems == []
    assert validated is not None
    assert "label" in validated.entries[0].runs[0].columns


def test_a_score_column_instead_of_prediction_says_the_column_name(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    with gzip.open(directory / "predictions" / "run_0.csv.gz", "wt", encoding="utf-8") as handle:
        handle.write("id,score\n")
        for identifier in a_run():
            handle.write(f"{identifier},0.5\n")
    _, problems = validate.check(directory)
    assert "The column is `prediction`, not `score`." in messages(problems)


def test_a_seq_index_column_is_not_an_id(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    with gzip.open(directory / "predictions" / "run_0.csv.gz", "wt", encoding="utf-8") as handle:
        handle.write("seq_index,prediction\n0,0.5\n")
    _, problems = validate.check(directory)
    assert "A `seq_index` column is not an `id`" in messages(problems)


def test_logits_are_accepted(tmp_path: Path):
    """`score_scale: unbounded` is a declaration, not an excuse for a bad file."""
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(score_scale="unbounded"),
        predictions=[a_run(lambda benchmark_id, index: [-3.75, 1.66][index % 2])],
    )
    _, problems = validate.check(directory)
    assert problems == []


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "", "high", "0.5.1"])
def test_a_prediction_that_is_not_a_finite_number_fails(tmp_path: Path, bad: str):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    with gzip.open(directory / "predictions" / "run_0.csv.gz", "wt", encoding="utf-8") as handle:
        handle.write("id,prediction\n")
        for position, identifier in enumerate(a_run()):
            handle.write(f"{identifier},{bad if position == 7 else 0.5}\n")
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "no usable prediction" in text
    assert "line 9" in text


def test_a_repeated_id_fails(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    identifiers = list(a_run())
    with gzip.open(directory / "predictions" / "run_0.csv.gz", "wt", encoding="utf-8") as handle:
        handle.write("id,prediction\n")
        for identifier in identifiers:
            handle.write(f"{identifier},0.5\n")
        handle.write(f"{identifiers[0]},0.9\n")
    _, problems = validate.check(directory)
    assert "appear more than once" in messages(problems)


def test_no_prediction_file_at_all(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[])
    _, problems = validate.check(directory)
    assert "at least one is required" in messages(problems)


def test_an_ungzipped_file_is_told_to_gzip(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method", predictions=[])
    (directory / "predictions" / "run_0.csv").write_text("id,prediction\n", encoding="utf-8")
    _, problems = validate.check(directory)
    assert "Gzip it" in messages(problems)


def test_run_numbers_must_be_contiguous(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method", a_submission(runs=2), predictions=[a_run(), a_run()]
    )
    (directory / "predictions" / "run_1.csv.gz").rename(directory / "predictions" / "run_4.csv.gz")
    _, problems = validate.check(directory)
    assert "no gaps" in messages(problems)


def test_runs_is_checked_against_the_files(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method", a_submission(runs=3))
    _, problems = validate.check(directory)
    assert "declares runs: 3 but predictions/ holds 1" in messages(problems)


def test_seeds_must_be_one_per_run(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(runs=2, seeds=[0]),
        predictions=[a_run(), a_run()],
    )
    _, problems = validate.check(directory)
    assert "1 seed(s) for 2 run file(s)" in messages(problems)


def test_several_runs_pass_and_every_split_gets_every_run(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(runs=3, seeds=[0, 1, 2]),
        predictions=[a_run(), a_run(), a_run()],
    )
    validated, problems = validate.check(directory)
    assert problems == []
    assert validated is not None
    assert [len(entry.runs) for entry in validated.entries] == [3, 3]
    assert [run.run for run in validated.entries[0].runs] == [0, 1, 2]


def test_the_entries_follow_the_core_set():
    """`scoring_targets()` is what the validator holds a file to."""
    assert [
        (benchmark.benchmark_id, split.split) for benchmark, split in benchmarks.scoring_targets()
    ] == [(CLASSIFICATION, "test"), (REGRESSION, "test")]


def test_the_schema_is_found_from_a_checkout():
    assert validate.schema_path().name == "submission.schema.json"
    assert validate.schema()["$schema"].endswith("2020-12/schema")


def test_cli_exit_codes(tmp_path: Path, capsys):
    """Validate's own three. `build`'s are in `test_build.py`."""
    good = write_submission(tmp_path / "2026-09-02-good-method")
    assert main(["validate", str(good)]) == 0
    out = capsys.readouterr().out
    assert "ok — 2 scoring splits across 2 benchmarks, 1 run(s), 2,299 ids per run" in out

    bad = write_submission(tmp_path / "2026-09-02-bad-method", a_submission(runs=9))
    assert main(["validate", str(bad)]) == 1
    assert "problem" in capsys.readouterr().err

    assert main([]) == 2
