"""`schemas/submission.schema.json`.

Tests of the schema document itself, using `jsonschema` directly rather than going
through the validator, so a failure here is a failure of the schema and not of the
code that loads it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from tests.conftest import ABSENT, a_submission

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "submission.schema.json"


@pytest.fixture(scope="module")
def validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def errors(validator, document) -> list[str]:
    return [error.message for error in validator.iter_errors(document)]


def test_the_worked_example_passes(validator):
    assert errors(validator, a_submission()) == []


@pytest.mark.parametrize(
    "field",
    [
        "data_package_version",
        "method_name",
        "authors",
        "contact",
        "code_url",
        "param_count",
        "training_data",
        "pretraining_corpus",
        "submission_type",
        "score_scale",
        "runs",
    ],
)
def test_every_required_field_is_actually_required(validator, field):
    assert errors(validator, a_submission(**{field: ABSENT}))


@pytest.mark.parametrize("field", ["paper_url", "seeds", "notes"])
def test_the_optional_fields_are_optional(validator, field):
    assert field not in a_submission()
    assert errors(validator, a_submission()) == []


def test_a_typo_in_a_field_name_fails_rather_than_being_dropped(validator):
    document = a_submission(paper_url=ABSENT)
    document["paper_urls"] = "https://example.org/preprint"
    assert any("paper_urls" in message for message in errors(validator, document))


@pytest.mark.parametrize(
    "field, value",
    [
        ("benchmark_id", "BEACON:CRISPROnTarget"),
        ("scoring_split", "test"),
        ("dataset_version", "v1"),
    ],
)
def test_a_per_benchmark_field_is_refused(validator, field, value):
    """A submission covers the whole Core Set, so it names no benchmark or split."""
    assert any(field in message for message in errors(validator, a_submission(**{field: value})))


def test_score_scale_is_the_two_values_that_decide_the_secondaries(validator):
    assert errors(validator, a_submission(score_scale="probability")) == []
    assert errors(validator, a_submission(score_scale="unbounded")) == []
    assert errors(validator, a_submission(score_scale="logit"))


def test_submission_type_distinguishes_a_maintainer_baseline(validator):
    assert errors(validator, a_submission(submission_type="maintainer_baseline")) == []
    assert errors(validator, a_submission(submission_type="baseline"))


def test_one_run_is_a_complete_submission(validator):
    assert errors(validator, a_submission(runs=1)) == []
    assert errors(validator, a_submission(runs=0))
    assert errors(validator, a_submission(runs=3, seeds=[0, 1, 2])) == []


def test_param_count_is_an_integer_and_zero_is_legal(validator):
    assert errors(validator, a_submission(param_count=0)) == []
    assert errors(validator, a_submission(param_count=600_000_000)) == []
    assert errors(validator, a_submission(param_count="600M"))
    assert errors(validator, a_submission(param_count=-1))


def test_pretraining_corpus_cannot_be_left_blank_to_avoid_answering(validator):
    """`none` is an answer; the empty string is not."""
    assert errors(validator, a_submission(pretraining_corpus="none")) == []
    assert errors(validator, a_submission(pretraining_corpus=""))


def test_training_data_cannot_be_left_blank_either(validator):
    """`none` is an answer for an evaluation-only submission; the empty string is not."""
    assert errors(validator, a_submission(training_data="none — evaluation only")) == []
    assert errors(validator, a_submission(training_data=""))


def test_contact_must_look_like_an_address(validator):
    assert errors(validator, a_submission(contact="not an address"))


def test_urls_must_be_http(validator):
    assert errors(validator, a_submission(code_url="git@github.com:example/x.git"))
    assert errors(validator, a_submission(code_url="example.org/x"))


def test_authors_must_not_be_an_empty_list(validator):
    assert errors(validator, a_submission(authors=[]))
    assert errors(validator, a_submission(authors="A Contributor"))


def test_the_worked_example_is_valid(validator):
    """`schemas/example-submission.yaml` is what CONTRIBUTING.md sends people to.

    A worked example is only worth having if it is a real file that something
    checks. Written out in prose it would go stale the first time a field moved,
    and the contributor who copied it would find out from the validator.

    It exercises the optional fields too -- `paper_url`, `seeds` and `notes` -- so
    an example that shows every field is also an example that proves every field
    is accepted together.
    """
    import yaml

    path = Path(__file__).resolve().parents[1] / "schemas" / "example-submission.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert errors(validator, document) == []

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    required = set(schema["required"])
    optional = set(schema["properties"]) - required
    assert required <= set(document)
    assert optional <= set(document), sorted(optional - set(document))
