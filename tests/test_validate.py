"""`gb-leaderboard validate` — step 2.4.

The tests that matter are the ones about the ID set, because that check is what
the whole offline story was for: it runs against 234 rows of pinned CSV rather
than against a downloaded split, and it has to be exact in both directions.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, validate
from gb_leaderboard.cli import main
from gb_leaderboard.errors import SubmissionInvalid
from tests.conftest import CLASSIFICATION, REGRESSION, a_submission, write_submission


def ids_of(benchmark_id: str, split: str | None = None) -> list[str]:
    return list(benchmarks.get(benchmark_id).scoring_split(split).iter_ids())


def messages(problems) -> str:
    return "\n".join(str(problem) for problem in problems)


def test_a_good_submission_passes(submission: Path):
    validated, problems = validate.check(submission)
    assert problems == []
    assert validated is not None
    assert validated.benchmark_id == CLASSIFICATION
    assert validated.scoring_split == "test"
    assert len(validated.runs) == 1
    assert len(validated.runs[0].values) == 328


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
    """The name is checked because the submission date is published from it.

    It is not in `submission.yaml` on purpose -- a date a submitter types about
    their own pull request is a date that can disagree with the pull request. So
    the directory name is the record, which makes a name it cannot be read out of
    a validation failure rather than a naming preference.
    """
    directory = write_submission(tmp_path / name)
    _, problems = validate.check(directory)
    assert [problem for problem in problems if problem.where == name], problems


def test_a_well_shaped_name_carrying_an_impossible_date_is_its_own_problem(tmp_path: Path):
    """Reported apart from a malformed name, because it is a different mistake."""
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
                f"benchmark_id: {CLASSIFICATION}",
                "dataset_version: v1",
                'data_package_version: "0.1.0"',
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
    with gzip.open(directory / "predictions" / "run_0.csv.gz", "wt", encoding="utf-8") as handle:
        handle.write("id,prediction\n")
        for identifier in ids_of(CLASSIFICATION):
            handle.write(f"{identifier},0.0\n")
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
    (directory / "submission.yaml").write_text("benchmark_id: [unclosed\n", encoding="utf-8")
    _, problems = validate.check(directory)
    assert "not valid YAML" in messages(problems)


def test_schema_problems_point_at_their_field(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method", a_submission(score_scale="logit"))
    _, problems = validate.check(directory)
    assert any(problem.where == "submission.yaml:score_scale" for problem in problems)


def test_an_unknown_benchmark_reports_the_nearest_real_name(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(benchmark_id="genomic-benchmarks_v1:human_ocr_ensembl"),
        predictions=[{}],
    )
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "unknown benchmark" in text
    assert "genomic-benchmarks:human_ocr_ensembl" in text


def test_scoring_split_is_required_on_the_one_benchmark_with_a_choice(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(benchmark_id="miRBench:AGO2_eCLIP_Manakov2022"),
        predictions=[{}],
    )
    _, problems = validate.check(directory)
    assert "scoring_split` is required" in messages(problems)


def test_a_submission_against_train_is_refused_by_name(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(scoring_split="train"),
        predictions=[{}],
    )
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "not a scoring split" in text
    assert "does exist in the corpus" in text


def test_a_split_that_does_not_exist_says_so(tmp_path: Path):
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(scoring_split="holdout"),
        predictions=[{}],
    )
    _, problems = validate.check(directory)
    assert "does not exist in the corpus" in messages(problems)


def test_a_stale_major_version_fails_on_the_prefix(tmp_path: Path):
    """The check the plan asks for: a v1 file against v2 must fail.

    Read the other way round here, because the corpus is at v1 — a submission
    declaring v2 is the same disagreement and is the one that can be written today.
    """
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(dataset_version="v2"),
        predictions=[{identifier: 0.5 for identifier in ids_of(CLASSIFICATION)}],
    )
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "frozen at v1" in text
    assert "regenerates every id from zero" in text


def test_a_minor_version_is_not_a_mismatch(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method", a_submission(dataset_version="v1.3"))
    _, problems = validate.check(directory)
    assert problems == []


def test_a_file_for_the_wrong_benchmark_is_one_line_not_thousands(tmp_path: Path):
    """The reason the prefix check runs before the set comparison."""
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(),
        predictions=[{identifier: 0.5 for identifier in ids_of(REGRESSION)}],
    )
    _, problems = validate.check(directory)
    id_problems = [p for p in problems if p.where.startswith("predictions/")]
    assert len(id_problems) == 1
    assert "every id begins 'BEACON:CRISPROnTarget:v1:test:'" in str(id_problems[0])
    assert "More than one field disagrees" in str(id_problems[0])


def test_a_sibling_dataset_names_the_one_field_that_differs(tmp_path: Path):
    """Two GUE_v2 datasets differ in one field, so the message can be specific."""
    sibling = ids_of("GUE_v2:transcription_factor_prediction_mouse_3")
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(),
        predictions=[{identifier: 0.5 for identifier in sibling}],
    )
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "The dataset is 'transcription_factor_prediction_mouse_3'" in text
    assert "'transcription_factor_prediction_mouse_2' in the submission" in text


def test_a_file_for_the_wrong_version_says_which_field_moved(tmp_path: Path):
    stale = [
        identifier.replace(":v1:", ":v0:") for identifier in ids_of(CLASSIFICATION)
    ]
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(),
        predictions=[{identifier: 0.5 for identifier in stale}],
    )
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "The file is for v0, the submission declares v1" in text
    assert "cannot be scored against" in text


def test_a_missing_id_is_reported_with_examples(tmp_path: Path):
    identifiers = ids_of(CLASSIFICATION)
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(),
        predictions=[{identifier: 0.5 for identifier in identifiers[:-3]}],
    )
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "holds 325 of the split's 328 ids" in text
    assert "3 missing" in text
    assert identifiers[-3] in text


def test_an_extra_id_is_reported_too(tmp_path: Path):
    values = {identifier: 0.5 for identifier in ids_of(CLASSIFICATION)}
    values[f"{CLASSIFICATION}:v1:test:0009999"] = 0.5
    directory = write_submission(tmp_path / "2026-09-02-a-method", a_submission(), predictions=[values])
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "1 not in the split" in text
    assert "0009999" in text


def test_extra_columns_are_ignored_not_rejected(tmp_path: Path):
    """Both existing baseline pipelines write six columns."""
    directory = write_submission(tmp_path / "2026-09-02-a-method", extra_columns=True)
    validated, problems = validate.check(directory)
    assert problems == []
    assert validated is not None
    assert "label" in validated.runs[0].columns


def test_a_score_column_instead_of_prediction_says_the_column_name(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    path = directory / "predictions" / "run_0.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("id,score\n")
        for identifier in ids_of(CLASSIFICATION):
            handle.write(f"{identifier},0.5\n")
    _, problems = validate.check(directory)
    assert "The column is `prediction`, not `score`." in messages(problems)


def test_a_seq_index_column_is_not_an_id(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    path = directory / "predictions" / "run_0.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("seq_index,prediction\n0,0.5\n")
    _, problems = validate.check(directory)
    assert "A `seq_index` column is not an `id`" in messages(problems)


def test_logits_are_accepted(tmp_path: Path):
    """`score_scale: unbounded` is a declaration, not an excuse for a bad file."""
    values = {
        identifier: value
        for identifier, value in zip(ids_of(CLASSIFICATION), [-3.75, 1.66] * 200)
    }
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(score_scale="unbounded"),
        predictions=[values],
    )
    _, problems = validate.check(directory)
    assert problems == []


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "", "high", "0.5.1"])
def test_a_prediction_that_is_not_a_finite_number_fails(tmp_path: Path, bad: str):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    path = directory / "predictions" / "run_0.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("id,prediction\n")
        for position, identifier in enumerate(ids_of(CLASSIFICATION)):
            handle.write(f"{identifier},{bad if position == 7 else 0.5}\n")
    _, problems = validate.check(directory)
    text = messages(problems)
    assert "no usable prediction" in text
    assert "line 9" in text


def test_a_repeated_id_fails(tmp_path: Path):
    directory = write_submission(tmp_path / "2026-09-02-a-method")
    path = directory / "predictions" / "run_0.csv.gz"
    identifiers = ids_of(CLASSIFICATION)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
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
    values = {identifier: 0.5 for identifier in ids_of(CLASSIFICATION)}
    directory = write_submission(
        tmp_path / "2026-09-02-a-method", a_submission(runs=2), predictions=[values, values]
    )
    (directory / "predictions" / "run_1.csv.gz").rename(
        directory / "predictions" / "run_4.csv.gz"
    )
    _, problems = validate.check(directory)
    assert "no gaps" in messages(problems)


def test_runs_is_checked_against_the_files(tmp_path: Path):
    values = {identifier: 0.5 for identifier in ids_of(CLASSIFICATION)}
    directory = write_submission(
        tmp_path / "2026-09-02-a-method", a_submission(runs=3), predictions=[values]
    )
    _, problems = validate.check(directory)
    assert "declares runs: 3 but predictions/ holds 1" in messages(problems)


def test_seeds_must_be_one_per_run(tmp_path: Path):
    values = {identifier: 0.5 for identifier in ids_of(CLASSIFICATION)}
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(runs=2, seeds=[0]),
        predictions=[values, values],
    )
    _, problems = validate.check(directory)
    assert "1 seed(s) for 2 run file(s)" in messages(problems)


def test_several_runs_pass(tmp_path: Path):
    values = {identifier: 0.5 for identifier in ids_of(CLASSIFICATION)}
    directory = write_submission(
        tmp_path / "2026-09-02-a-method",
        a_submission(runs=3, seeds=[0, 1, 2]),
        predictions=[values, values, values],
    )
    validated, problems = validate.check(directory)
    assert problems == []
    assert validated is not None and len(validated.runs) == 3


def test_the_schema_is_found_from_a_checkout():
    assert validate.schema_path().name == "submission.schema.json"
    assert validate.schema()["$schema"].endswith("2020-12/schema")


def test_cli_exit_codes(tmp_path: Path, capsys):
    """Validate's own three. `build`'s four are in `test_build.py`.

    Nothing here runs `build` without `--submissions`, because that walks the
    checkout and writes `results/results.json` into it. A test that writes a
    published file is a test that can commit one.
    """
    good = write_submission(tmp_path / "2026-09-02-good-method")
    assert main(["validate", str(good)]) == 0
    assert "ok" in capsys.readouterr().out

    bad = write_submission(tmp_path / "2026-09-02-bad-method", a_submission(runs=9))
    assert main(["validate", str(bad)]) == 1
    assert "problem" in capsys.readouterr().err

    assert main([]) == 2
