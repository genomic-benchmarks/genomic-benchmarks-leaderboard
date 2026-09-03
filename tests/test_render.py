"""`gb-leaderboard render` — what the published tables say, and what they refuse to.

Every number here comes from the committed snapshot and the pins, which is the
point: the tests assert the *shape* of a claim rather than its value, so re-running
the audit changes a published sentence rather than failing the suite. The two
exceptions are the two facts about the corpus this repository's own structure rests
on — eleven tables across ten benchmarks, and a `Pass` never reading as clean.

`test_qc.py` covers the snapshot reader. What is covered here is the join to it: a
probe AUROC never attributed to rows it was not measured on, a leakage percentage
never attributed to a split it is not about, and no typed number anywhere.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from gb_leaderboard import benchmarks, cli, metrics, qc, render


@pytest.fixture
def empty() -> dict:
    return {"schema_version": 1, "results": []}


def an_entry(**overrides) -> dict:
    """A published row, in the shape `build` writes."""
    row = {
        "benchmark_id": "GUE_v2:transcription_factor_prediction_mouse_2",
        "scoring_split": "test",
        "method_name": "3-mer logistic regression",
        "submission": "2026-09-02-kmer-logreg",
        "submitted": "2026-09-02",
        "submission_type": "community",
        "public_metric": "auroc",
        "public_value": 0.8123,
        "confidence_interval": {
            "label": metrics.CI_LABEL,
            "low": 0.7801,
            "high": 0.8402,
            "seed": 0,
            "draws": 2000,
        },
        "runs": 1,
        "truth_source": "package",
    }
    row.update(overrides)
    return row


def a_panel(**overrides) -> qc.Panel:
    """A panel with every field set, so a test can move exactly one."""
    fields = {
        "collection": "C",
        "dataset_name": "one",
        "overall_verdict": "Warning",
        "worst_class_flag": "Warning",
        "checks": tuple(
            qc.Check(name=name, flag="Pass") for name in qc.CLASS_CHECKS
        )
        + (qc.Check(name=qc.LEAKAGE_SCAN, flag="Warning"),),
        "n_checks_failed": 0,
        "n_checks_warning": 0,
        "n_checks_unknown": 0,
        "n_checks_reported": 9,
        "n_checks_scored": 9,
        "strongest_probe": "Per position nucleotide content",
        "max_probe_auroc": 0.62,
        "max_probe_accuracy": 0.58,
        "max_leaked_test_pct": 1.5,
        "max_leaked_train_pct": 0.2,
        "worst_leakage_comparison": "train vs test",
        "n_split_comparisons": 2,
        "probe_auroc_by_split": {"train": 0.62, "test": 0.61},
    }
    fields.update(overrides)
    return qc.Panel(**fields)


# --- the shape of the document ---------------------------------------------


def test_eleven_tables_across_ten_benchmarks(empty):
    """The one structural fact this repository is built around.

    `miRBench:AGO2_eCLIP_Manakov2022` is scored on `test` (324,171 rows) and on
    `test_leftout` (20,054). Collapsing them would publish one figure for two
    quantities of different rows.
    """
    built = render.sections(empty)
    assert len(built) == 11
    assert len({section["benchmark"].benchmark_id for section in built}) == 10
    manakov = [
        section for section in built
        if section["benchmark"].benchmark_id == "miRBench:AGO2_eCLIP_Manakov2022"
    ]
    assert [section["split"].split for section in manakov] == ["test", "test_leftout"]


def test_the_table_order_is_the_pin_and_not_the_scores(empty):
    """Rank order from `core_set.csv`, which carries the facet argument."""
    built = render.sections(empty)
    assert [section["benchmark"].benchmark_id for section in built][:2] == list(
        benchmarks.launch_set()[:2]
    )


def test_every_core_set_benchmark_gets_a_section(empty):
    ids = {section["benchmark"].benchmark_id for section in render.sections(empty)}
    assert ids == set(benchmarks.launch_set())


def test_an_empty_table_is_a_sentence_and_not_a_blank_grid(empty):
    """A blank grid reads as a rendering failure rather than as an invitation."""
    markdown = render.results_markdown(empty)
    assert "**No entries yet.**" in markdown
    assert "| # | Method |" not in markdown


def test_rendering_is_deterministic(empty):
    assert render.results_markdown(empty) == render.results_markdown(empty)


# --- the QC line -----------------------------------------------------------


def test_a_probe_is_never_attributed_to_rows_it_was_not_measured_on():
    """The distinction that made `probe_auroc_on` return `None`.

    `max_probe_auroc` is the maximum over every split the audit measured, and on
    two of the ten Core Set benchmarks the only measurement is on `train`.
    Printing it under a `test` table would attribute a number to rows it was not
    computed on -- which is the single thing a page comparing scores on those rows
    must not do.
    """
    panel = a_panel(probe_auroc_by_split={"train": 0.62}, max_probe_auroc=0.62)
    line = " ".join(render.qc_line(panel, "test", {"run_label": "r"}))
    assert "no probe AUROC for the `test` split" in line
    assert "0.620, on `train`" in line

    measured = a_panel(probe_auroc_by_split={"train": 0.62, "test": 0.61})
    line = " ".join(render.qc_line(measured, "test", {"run_label": "r"}))
    assert "0.610 on the `test` split" in line
    assert "0.620" not in line


def test_the_real_snapshot_has_two_benchmarks_the_probe_was_not_measured_on():
    """So the branch above is the corpus's state and not a hypothetical."""
    panels = qc.panels()
    without = [
        benchmark_id
        for benchmark_id in benchmarks.launch_set()
        for split in benchmarks.get(benchmark_id).scoring_splits
        if panels[benchmark_id].probe_auroc_on(split) is None
    ]
    assert without, "if this is empty the branch is dead code, not a passing test"


def test_both_splits_of_a_leakage_comparison_are_named():
    """The query side is `val` rather than `test` on a quarter of the corpus.

    So "of the test split" would be about the wrong rows on 25 of the 93 datasets.
    """
    panel = a_panel(worst_leakage_comparison="train vs val", max_leaked_test_pct=3.0)
    line = " ".join(render.qc_line(panel, "test", {"run_label": "r"}))
    assert "3.00% of the rows in `val` were also found in `train`" in line


def test_a_comparison_that_is_not_about_this_table_says_so():
    """A percentage under a table is read as being about that table.

    The snapshot carries the dataset's worst comparison, not one per split, so on
    Manakov the `train vs test_leftout` figure appears above the `test` table too.
    """
    panel = a_panel(worst_leakage_comparison="train vs test_leftout", max_leaked_test_pct=1.3)
    line = " ".join(render.qc_line(panel, "test", {"run_label": "r"}))
    assert "does not involve the `test` split this table scores" in line

    same = a_panel(worst_leakage_comparison="train vs test", max_leaked_test_pct=1.3)
    assert "does not involve" not in " ".join(
        render.qc_line(same, "test", {"run_label": "r"})
    )


def test_no_overlap_and_no_scan_are_different_sentences():
    none = a_panel(max_leaked_test_pct=0.0)
    assert "found no rows of one split present in another" in " ".join(
        render.qc_line(none, "test", {"run_label": "r"})
    )
    absent = a_panel(max_leaked_test_pct=None)
    assert "nothing to compare" in " ".join(
        render.qc_line(absent, "test", {"run_label": "r"})
    )


def test_a_pass_carries_the_note_that_stops_it_reading_as_clean():
    """`VOCABULARY.md`: a `Pass` establishes only that these ten checks do not
    separate the classes. Rendered on every table that has one, not once at the top.
    """
    passing = a_panel(
        overall_verdict="Pass",
        worst_class_flag="Pass",
        checks=tuple(qc.Check(name=name, flag="Pass") for name in qc.CHECKS),
    )
    line = " ".join(render.qc_line(passing, "test", {"run_label": "r"}))
    assert "establishes only that these ten checks do not separate the classes" in line


def test_the_flag_counts_come_off_the_flags_and_not_off_the_count_columns():
    """`qc.read()` validates the summary flags against the ten and not the counts.

    So the flags are the checked quantity. A snapshot whose `n_checks_warning`
    disagreed with its flags would render the flags, which is the half that was
    verified.
    """
    checks = tuple(
        qc.Check(name=name, flag="Warning" if index < 3 else "Pass")
        for index, name in enumerate(qc.CLASS_CHECKS)
    ) + (qc.Check(name=qc.LEAKAGE_SCAN, flag="Pass"),)
    panel = a_panel(checks=checks, n_checks_warning=0)
    line = " ".join(render.qc_line(panel, "test", {"run_label": "r"}))
    assert "`Warning` on three of the nine class-distribution checks" in line


def test_unknown_is_reported_apart_and_never_as_a_pass():
    checks = tuple(
        qc.Check(name=name, flag="Unknown" if index < 2 else "Pass")
        for index, name in enumerate(qc.CLASS_CHECKS)
    ) + (qc.Check(name=qc.LEAKAGE_SCAN, flag="Pass"),)
    panel = a_panel(checks=checks)
    line = " ".join(render.qc_line(panel, "test", {"run_label": "r"}))
    assert "`Pass` on all seven class-distribution checks" in line
    assert "two further check(s) are `Unknown`" in line
    assert "which is not a `Pass`" in line


def test_the_audit_run_is_named_on_every_table(empty):
    label = qc.provenance()["run_label"]
    markdown = render.results_markdown(empty)
    assert markdown.count(f"audit run `{label}`") == 11


# --- the table -------------------------------------------------------------


def test_entries_rank_by_the_public_metric_and_nothing_is_bolded():
    document = {
        "schema_version": 1,
        "results": [
            an_entry(submission="2026-09-01-worse", method_name="worse", public_value=0.61),
            an_entry(submission="2026-09-02-better", method_name="better", public_value=0.83),
        ],
    }
    markdown = render.results_markdown(document)
    table = [line for line in markdown.splitlines() if line.startswith("| 1 |") or line.startswith("| 2 |")]
    assert table[0].startswith("| 1 | better")
    assert table[1].startswith("| 2 | worse")
    assert "**better**" not in markdown
    assert "🥇" not in markdown


def test_a_tie_keeps_the_order_results_json_had(empty):
    """An arbitrary tiebreak, but a stable one, so two renders do not swap them."""
    document = {
        "schema_version": 1,
        "results": [
            an_entry(submission="2026-09-02-b", method_name="b"),
            an_entry(submission="2026-09-01-a", method_name="a"),
        ],
    }
    first = render.results_markdown(document)
    assert first.index("| 1 | a") < first.index("| 2 | b")
    assert first == render.results_markdown(document)


def test_the_interval_column_is_labelled_by_the_row_and_not_by_this_module():
    document = {"schema_version": 1, "results": [an_entry()]}
    assert f"| {metrics.CI_LABEL} |" in render.results_markdown(document)


def test_entries_disagreeing_about_their_interval_stop_the_render():
    """One column heading cannot describe two things."""
    other = an_entry(submission="2026-09-03-other")
    other["confidence_interval"] = {**other["confidence_interval"], "label": "90% CI"}
    document = {"schema_version": 1, "results": [an_entry(), other]}
    with pytest.raises(ValueError, match="disagree about what their interval is"):
        render.results_markdown(document)


def test_the_runs_column_is_present_and_is_not_the_sort_key():
    document = {
        "schema_version": 1,
        "results": [
            an_entry(submission="2026-09-01-one-run", method_name="one run", runs=1, public_value=0.9),
            an_entry(submission="2026-09-02-three-runs", method_name="three runs", runs=3, public_value=0.5),
        ],
    }
    markdown = render.results_markdown(document)
    assert "| Runs |" in markdown
    assert markdown.index("| 1 | one run") < markdown.index("| 2 | three runs")


def test_a_regression_table_publishes_spearman(empty):
    markdown = render.results_markdown(empty)
    assert "Spearman ρ" in markdown
    assert "AUROC" in markdown


# --- the notes -------------------------------------------------------------


def test_the_two_scoring_split_note_is_on_both_of_its_tables(empty):
    markdown = render.results_markdown(empty)
    assert markdown.count("**Two scoring splits.**") == 2


def test_a_dataset_we_may_not_redistribute_says_so(empty):
    """`nucleotide_benchmarks:splice_sites_donors` is CC BY-NC-SA and the licensor
    declined republication, so its instructions differ from the other nine."""
    markdown = render.results_markdown(empty)
    assert markdown.count("not ours to redistribute") == 1
    denied = [
        benchmark_id
        for benchmark_id in benchmarks.launch_set()
        if benchmarks.get(benchmark_id).redistribution != "permitted"
    ]
    assert denied == ["nucleotide_benchmarks:splice_sites_donors"]


# --- no typed numbers ------------------------------------------------------


def test_no_sentence_in_the_copy_block_carries_a_number():
    """The rule that keeps a count from going stale in prose.

    Every quantity a reader sees is computed at render time, so the copy holds
    placeholders and never figures. `95%` is the interval's name rather than a
    measurement, and `3′` is an end of a molecule; both are listed so adding a
    third exception is a decision rather than an accident.
    """
    allowed = {"95%", "3′"}
    offenders = []
    for key, value in COPY_STRINGS():
        text = value
        for exception in allowed:
            text = text.replace(exception, "")
        if re.search(r"\d", text):
            offenders.append((key, value))
    assert not offenders, offenders


def COPY_STRINGS():
    """Every reader-facing string in `render.COPY`, with its key."""
    def walk(prefix, value):
        if isinstance(value, str):
            yield prefix, value
        elif isinstance(value, dict):
            for key, item in value.items():
                # `numbers` is the digit-to-word map, which is all digits by
                # definition; its keys are ints and its values are words.
                if prefix == "numbers":
                    continue
                yield from walk(f"{prefix}.{key}" if prefix else str(key), item)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                yield from walk(f"{prefix}[{index}]", item)

    yield from walk("", render.COPY)


def test_an_unfilled_placeholder_stops_the_render():
    """A template a reader sees `{pct}` in is the failure this module avoids."""
    with pytest.raises(KeyError, match="has no value for it"):
        render._fill("{a} and {b}", a=1)


# --- the two files ---------------------------------------------------------


def test_the_index_links_resolve_to_headings_the_renderer_wrote(empty):
    """The anchors and the headings can only be wrong together.

    GitHub's slug rule is not something this repository can test against, so what
    is tested is that one function derives both sides.
    """
    markdown = render.results_markdown(empty)
    headings = {
        render.anchor(line[4:]) for line in markdown.splitlines() if line.startswith("### ")
    }
    targets = re.findall(r"\(RESULTS\.md#([^)]+)\)", render.index_markdown(empty))
    assert targets
    assert set(targets) <= headings, set(targets) - headings


def test_the_readme_region_is_replaced_and_nothing_else_is(empty):
    before = f"top\n\n{render.BEGIN}\nold\n{render.END}\n\nbottom\n"
    after = render.replace_region(before, "new")
    assert after.startswith("top\n\n")
    assert after.endswith("\n\nbottom\n")
    assert "old" not in after
    assert "new" in after


def test_a_readme_without_markers_is_refused_rather_than_appended_to():
    """A README that lost its markers is one somebody edited by hand."""
    with pytest.raises(render.MarkerMissing, match="no <!-- results:begin -->"):
        render.replace_region("no markers here\n", "table")


def test_write_produces_both_files(tmp_path: Path, empty):
    results_md = tmp_path / "RESULTS.md"
    readme = tmp_path / "README.md"
    readme.write_text(f"{render.BEGIN}\n{render.END}\n", encoding="utf-8")
    written = render.write(empty, results_md=results_md, readme=readme)
    assert written == [results_md, readme]
    assert "# Results" in results_md.read_text()
    assert "| Benchmark |" in readme.read_text()


def test_staleness_names_which_file_is_behind(tmp_path: Path, empty):
    results_md = tmp_path / "RESULTS.md"
    readme = tmp_path / "README.md"
    readme.write_text(f"{render.BEGIN}\n{render.END}\n", encoding="utf-8")
    render.write(empty, results_md=results_md, readme=readme)
    assert render.stale(empty, results_md=results_md, readme=readme) is None

    results_md.write_text("edited by hand\n", encoding="utf-8")
    difference = render.stale(empty, results_md=results_md, readme=readme)
    assert difference == "RESULTS.md is not what results.json renders"

    render.write(empty, results_md=results_md, readme=readme)
    readme.write_text(f"{render.BEGIN}\nstale\n{render.END}\n", encoding="utf-8")
    difference = render.stale(empty, results_md=results_md, readme=readme)
    assert difference == "README.md's results region is out of date"


def test_a_missing_results_file_says_what_writes_it(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="gb-leaderboard build"):
        render.read_results(tmp_path / "results.json")


# --- the command and the committed files -----------------------------------


def test_the_committed_files_are_what_the_committed_results_render():
    """The gate CI runs, as a test, so a local suite catches it too."""
    assert cli.main(["render", "--check"]) == 0


def test_the_command_reports_a_stale_file_as_exit_four(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(render, "RESULTS_MD", tmp_path / "RESULTS.md")
    monkeypatch.setattr(render, "README_MD", tmp_path / "README.md")
    assert cli.main(["render", "--check"]) == 4
    assert "run `gb-leaderboard render`" in capsys.readouterr().err
