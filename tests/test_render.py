"""`gb-leaderboard render` — what the published tables say, and what they refuse to.

The QC results here are synthetic panels, so the suite renders offline; the
published ones are fetched from Zenodo, and `tests/test_contract.py` is where the
committed `RESULTS.md` is checked against them. The tests assert the *shape* of a
claim rather than its value, apart from the two facts about the corpus this
repository's own structure rests on — one table per scoring split, so ten tables
across nine benchmarks, and a `Pass` never reading as clean.

`test_qc.py` covers the QC reader. What is covered here is the join to it: a probe
AUROC never attributed to rows it was not measured on, and no typed number
anywhere.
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
        "benchmark_id": "GUE_v2:transcription_factor_prediction_mouse_4",
        "scoring_split": "test",
        "method_name": "3-mer logistic regression",
        "submission": "2026-09-02-kmer-logreg",
        "submitted": "2026-09-02",
        "submission_type": "community",
        "public_metric": "auprc",
        "public_value": 0.8123,
        "confidence_interval": {
            "label": metrics.CI_LABEL,
            "low": 0.7801,
            "high": 0.8402,
            "seed": 0,
            "draws": 2000,
        },
        "runs": 1,
        "secondary": {"auroc": 0.7911, "accuracy": 0.7},
        "truth_source": "package",
    }
    row.update(overrides)
    return row


PROBE = "Per position nucleotide content"
RECORD = "12345"


def a_panel(**overrides) -> qc.Panel:
    """A panel with every field set, so a test can move exactly one."""
    fields = {
        "benchmark_id": "C:one",
        "split": "test",
        "flags": {name: "Pass" for name in qc.CLASS_CHECKS},
        "probe_aurocs": {"train": {PROBE: 0.62}, "test": {PROBE: 0.61}},
        "leakage": qc.Leakage(
            against="train", flag="Warning", pct_found_in_against=1.5, pct_of_against_found=0.2
        ),
    }
    fields.update(overrides)
    return qc.Panel(**fields)


def a_leakage(found: float, of: float, flag: str = "Pass") -> qc.Leakage:
    return qc.Leakage(against="train", flag=flag, pct_found_in_against=found, pct_of_against_found=of)


def line_for(panel: qc.Panel) -> str:
    return " ".join(render.qc_line(panel, RECORD))


@pytest.fixture(autouse=True)
def qc_results(monkeypatch):
    """A synthetic panel for every scoring split, in place of the Zenodo fetch."""
    panels = {
        (benchmark_id, split): a_panel(benchmark_id=benchmark_id, split=split)
        for benchmark_id, benchmark in benchmarks.registry().items()
        for split in benchmark.scoring_splits
    }
    monkeypatch.setattr(qc, "published", lambda: (panels, RECORD))
    return panels


# --- the shape of the document ---------------------------------------------


def test_ten_tables_across_nine_benchmarks(empty):
    """The one structural fact this repository is built around.

    `miRBench:AGO2_eCLIP_Manakov2022` is scored on `test` (324,171 rows) and on
    `test_leftout` (20,054). Collapsing them would publish one figure for two
    quantities of different rows.
    """
    built = render.sections(empty)
    assert len(built) == 10
    assert len({section["benchmark"].benchmark_id for section in built}) == 9
    manakov = [
        section for section in built
        if section["benchmark"].benchmark_id == "miRBench:AGO2_eCLIP_Manakov2022"
    ]
    assert [section["split"].split for section in manakov] == ["test", "test_leftout"]


def test_the_table_order_is_the_pin_and_not_the_scores(empty):
    """Alphabetical, from `core_set.csv`."""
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
    """Printing a `train` AUROC under a `test` table would attribute a number to
    rows it was not computed on -- the single thing a page comparing scores on
    those rows must not do. `BEACON:CRISPROnTarget` has no probe AUROC on `test`.
    """
    line = line_for(a_panel(probe_aurocs={"train": {PROBE: 0.62}}))
    assert "no probe AUROC for the `test` split" in line
    assert "On `train`, the strongest single probe" in line
    assert "AUROC 0.620" in line

    line = line_for(a_panel())
    assert "0.610 on the `test` split" in line
    assert "0.620" not in line


def test_the_leakage_sentence_is_about_this_table_s_split():
    panel = a_panel(split="test_leftout", leakage=a_leakage(1.3, 0.02))
    line = line_for(panel)
    assert "1.30% of the rows in `test_leftout` were also found in `train`" in line
    assert "0.02% of the rows in `train` were found in `test_leftout`" in line


def test_no_overlap_and_no_scan_are_different_sentences():
    assert "found no rows of `test` in `train`" in line_for(a_panel(leakage=a_leakage(0, 0)))
    assert "made no comparison for the `test` split" in line_for(a_panel(leakage=None))


def test_a_pass_carries_the_note_that_stops_it_reading_as_clean():
    """`VOCABULARY.md`: a `Pass` establishes only that these ten checks do not
    separate the classes. Rendered on every table that has one, not once at the top.
    """
    note = "establishes only that these ten checks do not separate the classes"
    assert note in line_for(a_panel(leakage=a_leakage(0, 0)))
    assert note not in line_for(a_panel())

    unknown = {**{name: "Pass" for name in qc.CLASS_CHECKS}, qc.PROBE_CHECKS[0]: "Unknown"}
    assert note not in line_for(a_panel(flags=unknown, leakage=a_leakage(0, 0)))


def test_the_flag_counts_are_the_flags_on_this_split():
    flags = {
        name: "Warning" if index < 3 else "Pass"
        for index, name in enumerate(qc.CLASS_CHECKS)
    }
    assert "`Warning` on three of the nine class-distribution checks" in line_for(
        a_panel(flags=flags)
    )


def test_unknown_is_reported_apart_and_never_as_a_pass():
    flags = {
        name: "Unknown" if index < 2 else "Pass"
        for index, name in enumerate(qc.CLASS_CHECKS)
    }
    line = line_for(a_panel(flags=flags))
    assert "`Pass` on all seven class-distribution checks" in line
    assert "Another two check(s) are `Unknown`" in line
    assert "which is not a `Pass`" in line


def test_the_zenodo_record_is_named_on_every_table(empty):
    markdown = render.results_markdown(empty)
    assert markdown.count(f"[Zenodo record {RECORD}]({qc.record_url(RECORD)})") == 10


def test_a_scoring_split_without_qc_results_stops_the_render(empty, qc_results):
    qc_results.pop(("BEACON:CRISPROnTarget", "test"))
    with pytest.raises(qc.QCInvalid, match="BEACON:CRISPROnTarget"):
        render.results_markdown(empty)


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


def test_each_table_names_the_package_s_metric():
    document = {
        "schema_version": 1,
        "results": [
            an_entry(),
            an_entry(benchmark_id="mRNABench:rnahl-human", public_metric="spearman"),
        ],
    }
    markdown = render.results_markdown(document)
    assert "| # | Method | Average precision |" in markdown
    assert "| # | Method | Spearman ρ |" in markdown


def test_a_classification_table_shows_auroc_after_the_interval():
    """In the probe's units, beside the public metric and never the sort key."""
    document = {
        "schema_version": 1,
        "results": [
            an_entry(submission="2026-09-01-high-auroc", method_name="high auroc",
                     public_value=0.6, secondary={"auroc": 0.95}),
            an_entry(submission="2026-09-02-high-ap", method_name="high ap",
                     public_value=0.9, secondary={"auroc": 0.55}),
            an_entry(submission="2026-09-03-no-auroc", method_name="no auroc",
                     public_value=0.5, secondary={}),
            an_entry(benchmark_id="mRNABench:rnahl-human", public_metric="spearman",
                     secondary={"pearson": 0.5}),
        ],
    }
    markdown = render.results_markdown(document)
    assert f"| # | Method | Average precision | {metrics.CI_LABEL} | AUROC | Runs |" in markdown
    assert f"| # | Method | Spearman ρ | {metrics.CI_LABEL} | Runs |" in markdown
    assert "| 1 | high ap | 0.9000 | 0.7801–0.8402 | 0.5500 | 1 |" in markdown
    assert "| 2 | high auroc | 0.6000 | 0.7801–0.8402 | 0.9500 | 1 |" in markdown
    assert "| 3 | no auroc | 0.5000 | 0.7801–0.8402 | n/a | 1 |" in markdown


def test_every_metric_a_table_can_show_has_a_name_here():
    shown = {name for names in render.TABLE_SECONDARY.values() for name in names}
    named = set(render.COPY["metric_names"])
    assert set(benchmarks.SCORING_METRICS.values()) | shown <= named
    for task, names in render.TABLE_SECONDARY.items():
        assert set(names) <= set(benchmarks.METRICS[task])


# --- the notes -------------------------------------------------------------


def test_the_two_scoring_split_note_is_on_both_of_its_tables(empty):
    markdown = render.results_markdown(empty)
    assert markdown.count("**Two scoring splits.**") == 2


def test_every_core_set_benchmark_may_be_redistributed(empty):
    """So no table carries the note below today."""
    assert all(
        benchmarks.get(benchmark_id).redistribution == "permitted"
        for benchmark_id in benchmarks.launch_set()
    )
    assert "not ours to redistribute" not in render.results_markdown(empty)


def test_a_dataset_we_may_not_redistribute_says_so(empty, monkeypatch):
    """`nucleotide_benchmarks` is CC BY-NC-SA and the licensor declined
    republication, so a table for one of its datasets sends readers upstream."""
    monkeypatch.setattr(
        benchmarks, "launch_set", lambda: ("nucleotide_benchmarks:splice_sites_donors",)
    )
    markdown = render.results_markdown(empty)
    assert markdown.count("not ours to redistribute") == 1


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


# --- the command -----------------------------------------------------------


def test_the_command_reports_a_stale_file_as_exit_four(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(render, "RESULTS_MD", tmp_path / "RESULTS.md")
    monkeypatch.setattr(render, "README_MD", tmp_path / "README.md")
    assert cli.main(["render", "--check"]) == 4
    assert "run `gb-leaderboard render`" in capsys.readouterr().err
