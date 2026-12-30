"""`gb-leaderboard site` — what the page shows, and what it refuses to.

The page is built from `results.json` alone, so the suite builds it offline: no
QC results, no data package, no network. The tests read the built page the way a
browser does, through an HTML parser, and assert the *shape* of a claim: every
figure in `results.json` is in its cell, a missing row is a dash, nothing is
ranked or emphasised, a figure's colour comes from the figure alone, and no
`contact` reaches the output.

`test_render.py` covers the tables the headings link to. What is covered here is
the page's own work: the join from a submission and a table to a cell, and what
the page leaves out.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from gb_leaderboard import cli, metrics, page, qc, render

CONTACT = "reviewer@example.org"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


# --- reading the built page ------------------------------------------------


class Table(HTMLParser):
    """The leaderboard as a browser reads it: its headings and a row per submission.

    A cell keeps its attributes, its visible text, the text of each classed
    `<span>` in it (`sr-only` text is not visible), its links and its tags.
    """

    def __init__(self, text: str):
        super().__init__(convert_charrefs=True)
        self.heads: list[dict] = []
        self.rows: dict[str, dict] = {}
        self._row: dict | None = None
        self._cell: dict | None = None
        self._spans: list[str] = []
        self.feed(text)

    @staticmethod
    def _new(attributes: dict) -> dict:
        return {"attributes": attributes, "text": "", "spans": {}, "links": [], "tags": []}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "tr" and "data-submission" in attributes:
            self._row = {"cells": {}, "fixed": {}}
            self.rows[attributes["data-submission"]] = self._row
        elif tag == "th" and attributes.get("scope") == "col":
            self._cell = self._new(attributes)
            self.heads.append(self._cell)
        elif tag in ("th", "td") and self._row is not None:
            self._cell = self._new(attributes)
            if "data-col" in attributes:
                self._row["cells"][attributes["data-col"]] = self._cell
            else:
                self._row["fixed"][attributes["class"].split()[0]] = self._cell
        elif self._cell is not None:
            self._cell["tags"].append(tag)
            if tag == "a":
                self._cell["links"].append(attributes)
            if tag == "span":
                self._spans.append(attributes.get("class", ""))

    def handle_data(self, data):
        if self._cell is None:
            return
        for name in self._spans:
            self._cell["spans"][name] = self._cell["spans"].get(name, "") + data
        if "sr-only" not in self._spans:
            self._cell["text"] += data

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self._cell, self._spans = None, []
        elif tag == "tr":
            self._row = None
        elif tag == "span" and self._spans:
            self._spans.pop()


class Resources(HTMLParser):
    """Everything a browser fetches on its own to show the page."""

    def __init__(self, text: str):
        super().__init__()
        self.found: list[tuple[str, str]] = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag in {"script", "img", "iframe", "source", "audio", "video", "embed", "object"}:
            self.found.append((tag, attributes.get("src") or attributes.get("data") or ""))
        elif tag == "link":
            self.found.append((tag, attributes.get("href") or ""))


def words(cell: dict) -> str:
    return " ".join(cell["text"].split())


def column(section: dict) -> str:
    """The key `page` gives a table's column: the benchmark and the split."""
    return f"{section['benchmark'].benchmark_id}[{section['split'].split}]"


def build(document: dict, out: Path) -> tuple[Table, str]:
    text = page.write(document, out=out).read_text(encoding="utf-8")
    return Table(text), text


# --- documents to build from -----------------------------------------------


def rows_for(directory: str, *, skip=(), **fields) -> list[dict]:
    """A submission's rows, one per published table, in the shape `build` writes.

    `skip` names the `(benchmark_id, split)` pairs it has no row for.
    """
    rows = []
    for section in render.sections({"results": []}):
        key = (section["benchmark"].benchmark_id, section["split"].split)
        if key in skip:
            continue
        row = {
            "benchmark_id": key[0],
            "scoring_split": key[1],
            "submission": directory,
            "method_name": directory,
            "submitted": directory[:10],
            "submission_type": "community",
            "param_count": 1000,
            "code_url": None,
            "paper_url": None,
            "contact": CONTACT,
            "authors": ["A. Nonymous"],
            "notes": "A long note nobody asked the page to repeat.",
            "public_metric": section["benchmark"].public_metric,
            "public_value": 0.5,
            "confidence_interval": {
                "label": metrics.CI_LABEL,
                "low": 0.25,
                "high": 0.75,
                "seed": 0,
                "draws": 2000,
            },
        }
        row.update(fields)
        rows.append(row)
    return rows


def document_of(*submissions: list[dict]) -> dict:
    return {"schema_version": 1, "results": [row for rows in submissions for row in rows]}


@pytest.fixture
def real() -> dict:
    return render.read_results()


@pytest.fixture
def three() -> dict:
    """Three submissions of different days, with values that differ widely."""
    return document_of(
        rows_for("2026-03-01-first", method_name="First", public_value=0.9),
        rows_for("2026-05-01-second", method_name="Second", public_value=0.1),
        rows_for("2026-05-01-another", method_name="Another", public_value=0.4),
    )


# --- one row per submission, one column per table --------------------------


def test_one_row_per_submission_and_one_column_per_published_table(real, tmp_path):
    table, _ = build(real, tmp_path)
    assert set(table.rows) == {row["submission"] for row in real["results"]}
    assert [head["attributes"].get("data-col") for head in table.heads[3:]] == [
        column(section) for section in render.sections(real)
    ]


def test_every_figure_in_results_json_is_in_its_cell(real, tmp_path):
    table, _ = build(real, tmp_path)
    assert real["results"]
    for row in real["results"]:
        cell = table.rows[row["submission"]]["cells"][
            f"{row['benchmark_id']}[{row['scoring_split']}]"
        ]
        assert words(cell) == render._value(row["public_value"])
        if row["public_value"] is not None:
            assert float(cell["attributes"]["data-v"]) == row["public_value"]


def test_the_interval_is_the_hover_text_of_its_figure(real, tmp_path):
    table, _ = build(real, tmp_path)
    for row in real["results"]:
        cell = table.rows[row["submission"]]["cells"][
            f"{row['benchmark_id']}[{row['scoring_split']}]"
        ]
        interval = row["confidence_interval"]
        assert cell["attributes"]["title"] == f"{interval['label']}: {render._interval(interval)}"


def test_a_submission_without_a_row_has_a_dash_and_the_others_do_not(tmp_path):
    first = render.sections({"results": []})[0]
    missing = (first["benchmark"].benchmark_id, first["split"].split)
    table, _ = build(
        document_of(rows_for("2026-09-02-whole"), rows_for("2026-09-03-partial", skip=[missing])),
        tmp_path,
    )
    key = f"{missing[0]}[{missing[1]}]"
    dash = table.rows["2026-09-03-partial"]["cells"][key]
    assert words(dash) == "—"
    assert dash["attributes"]["data-v"] == ""
    assert "missing" in dash["attributes"]["class"].split()
    assert dash["spans"]["sr-only"] == page.COPY["missing"]
    assert words(table.rows["2026-09-02-whole"]["cells"][key]) == "0.5000"
    others = [
        cell for name, cell in table.rows["2026-09-03-partial"]["cells"].items() if name != key
    ]
    assert others and all(words(cell) == "0.5000" for cell in others)


def test_a_figure_that_is_null_reads_n_a_and_has_no_sort_value(tmp_path):
    interval = {"label": metrics.CI_LABEL, "low": None, "high": None}
    table, _ = build(
        document_of(rows_for("2026-09-02-undefined", public_value=None, confidence_interval=interval)),
        tmp_path,
    )
    cell = next(iter(table.rows["2026-09-02-undefined"]["cells"].values()))
    assert words(cell) == "n/a"
    assert cell["attributes"]["data-v"] == ""
    assert cell["attributes"]["title"] == f"{metrics.CI_LABEL}: n/a"


def test_a_benchmark_scored_on_two_splits_has_a_column_for_each(real, tmp_path):
    table, text = build(real, tmp_path)
    manakov = [
        head for head in table.heads
        if head["attributes"].get("data-col", "").startswith("miRBench:AGO2_eCLIP_Manakov2022[")
    ]
    assert [head["spans"]["b-split"] for head in manakov] == ["test", "test_leftout"]
    assert text.count("is scored on two splits") == 1


def test_an_empty_leaderboard_says_so_and_keeps_its_columns(tmp_path):
    table, text = build({"schema_version": 1, "results": []}, tmp_path)
    assert not table.rows
    assert page.COPY["no_entries"] in text
    assert len(table.heads) == 3 + len(render.sections({"results": []}))


# --- order, and what is not ranked ------------------------------------------


def test_the_rows_start_in_the_order_of_submission_newest_first(three, tmp_path):
    """A day's submissions keep the order of their directory names."""
    table, _ = build(three, tmp_path)
    assert list(table.rows) == ["2026-05-01-another", "2026-05-01-second", "2026-03-01-first"]
    sorted_by = [head["attributes"].get("aria-sort") for head in table.heads]
    assert sorted_by.count("descending") == 1
    assert sorted_by.count(None) == len(sorted_by) - 1
    assert table.heads[1]["attributes"]["aria-sort"] == "descending"


def test_the_page_ranks_nothing(three, tmp_path):
    """No overall figure, no rank, no winner: the rule `RESULTS.md` keeps.

    The columns are three facts about a submission and one per table, so no
    column can hold an average or a rank, and every figure is set the same way.
    """
    table, text = build(three, tmp_path)
    assert [words(head) for head in table.heads[:3]] == ["Method", "Submitted", "Parameters"]
    assert len(table.heads) == 3 + len(render.sections(three))
    cells = [cell for row in table.rows.values() for cell in row["cells"].values()]
    assert len({cell["attributes"]["class"] for cell in cells}) == 1
    assert not [cell for cell in cells if cell["tags"]]
    body = text[text.index("<tbody>") : text.index("</tbody>")]
    assert not re.search(r"<(b|strong|em|mark)[ >]|[★☆🏆🥇🥈🥉]", body)
    styles = re.findall(r'style="([^"]*)"', body)
    assert styles
    assert all(re.fullmatch(r"--heat:[0-9.]+", style) for style in styles)
    assert "[data-v" not in (page.ASSETS / "site.css").read_text(encoding="utf-8")


def test_the_parameter_count_is_short_and_sorts_on_the_whole_number(three, tmp_path):
    table, _ = build(three, tmp_path)
    cell = table.rows["2026-03-01-first"]["fixed"]["params"]
    assert words(cell) == "1K"
    assert cell["attributes"]["data-v"] == "1000"


@pytest.mark.parametrize(
    ("count", "shown"),
    [
        (0, "0"),
        (65, "65"),
        (999, "999"),
        (1000, "1K"),
        (1500, "1.5K"),
        (698373, "698K"),
        (999600, "1M"),
        (1200000, "1.2M"),
        (123456789, "123M"),
        (2500000000, "2.5B"),
    ],
)
def test_short_count(count, shown):
    assert page.short_count(count) == shown


# --- the colour of a figure ---------------------------------------------------


@pytest.mark.parametrize(
    ("metric", "value", "place"),
    [
        ("spearman", 0.0, 0.0),
        ("spearman", -0.4, 0.0),
        ("spearman", 0.5, 0.5),
        ("spearman", 1.0, 1.0),
        ("auprc", 0.5, 0.0),
        ("auprc", 0.3, 0.0),
        ("auprc", 0.75, 0.5),
        ("auprc", 1.0, 1.0),
        ("auprc", 0.5156, 0.03),
    ],
)
def test_a_figure_sits_between_chance_and_perfect_on_its_own_metric(metric, value, place):
    assert page.heat(metric, value) == place


def test_no_figure_has_no_place_and_an_unknown_metric_stops_the_build():
    assert page.heat("spearman", None) is None
    with pytest.raises(KeyError):
        page.heat("mse", 0.3)


def test_the_two_metrics_share_one_scale():
    """Half way from chance to perfect is the same colour on either metric."""
    assert page.heat("spearman", 0.5) == page.heat("auprc", 0.75)


def test_every_figure_carries_its_place_and_a_missing_one_carries_none(tmp_path):
    first = render.sections({"results": []})[0]
    missing = (first["benchmark"].benchmark_id, first["split"].split)
    table, _ = build(
        document_of(
            rows_for("2026-09-02-whole", public_value=0.75),
            rows_for("2026-09-03-partial", skip=[missing]),
        ),
        tmp_path,
    )
    cells = table.rows["2026-09-02-whole"]["cells"]
    for section in render.sections({"results": []}):
        expected = page.heat(section["benchmark"].public_metric, 0.75)
        assert cells[column(section)]["attributes"]["style"] == f"--heat:{expected}"
    gap = table.rows["2026-09-03-partial"]["cells"][f"{missing[0]}[{missing[1]}]"]
    assert "style" not in gap["attributes"]


def test_a_colour_never_depends_on_another_row(tmp_path):
    """The rule that keeps the colour from ranking: add a better row, and no other
    cell changes, and a lone submission is not painted green for being alone."""
    alone, _ = build(document_of(rows_for("2026-09-02-one", public_value=0.6)), tmp_path / "a")
    crowded, _ = build(
        document_of(
            rows_for("2026-09-02-one", public_value=0.6),
            rows_for("2026-09-03-better", public_value=0.99),
            rows_for("2026-09-04-worse", public_value=0.01),
        ),
        tmp_path / "b",
    )

    def places(table):
        return {
            name: cell["attributes"]["style"]
            for name, cell in table.rows["2026-09-02-one"]["cells"].items()
        }

    assert places(alone) == places(crowded)
    assert all(place != "--heat:1.0" for place in places(alone).values())


def test_the_colour_is_an_option_that_starts_on(real, tmp_path):
    _, text = build(real, tmp_path)
    assert re.search(r'<section id="results" data-show="all" data-colour="on">', text)
    assert re.search(r'<div class="choices" data-sets="colour">', text)
    assert text.count('data-value="on"') == 1 and text.count('data-value="off"') == 1


def test_the_page_says_where_chance_is_for_each_metric(real, tmp_path):
    _, text = build(real, tmp_path)
    for metric, level in page.CHANCE.items():
        assert f"{render._number(level, 1)} for " in text, metric


# --- what the headings link to ----------------------------------------------


def test_each_heading_links_to_the_table_the_readme_index_links_to(real, tmp_path):
    table, _ = build(real, tmp_path)
    linked = [
        head["links"][0]["href"].removeprefix(page.RESULTS_URL + "#") for head in table.heads[3:]
    ]
    assert linked == re.findall(r"\(RESULTS\.md#([^)]+)\)", render.index_markdown(real))
    assert all(
        head["links"][0]["href"].startswith(page.RESULTS_URL + "#") for head in table.heads[3:]
    )


def test_each_row_links_to_its_folder_and_to_the_code_and_paper_it_names(tmp_path):
    table, _ = build(
        document_of(
            rows_for(
                "2026-09-02-linked",
                code_url="https://example.org/code?a=1&b=2",
                paper_url="https://example.org/paper",
            ),
            rows_for("2026-09-03-bare"),
        ),
        tmp_path,
    )
    linked = [link["href"] for link in table.rows["2026-09-02-linked"]["fixed"]["method"]["links"]]
    assert linked == [
        f"{page.SUBMISSIONS_URL}/2026-09-02-linked",
        "https://example.org/code?a=1&b=2",
        "https://example.org/paper",
    ]
    assert [link["href"] for link in table.rows["2026-09-03-bare"]["fixed"]["method"]["links"]] == [
        f"{page.SUBMISSIONS_URL}/2026-09-03-bare"
    ]


# --- what the page leaves out, and what it will not do ----------------------


def test_no_contact_reaches_the_page(real, tmp_path):
    """`contact` is an e-mail address. The page copies the fields it shows, one by one."""
    document = document_of(*[[row] for row in real["results"]], rows_for("2026-09-02-extra"))
    out = tmp_path / "site"
    build(document, out)
    contacts = {row["contact"] for row in document["results"]} | {CONTACT}
    files = [path for path in out.rglob("*") if path.is_file() and path.suffix in {".html", ".css", ".js"}]
    assert {path.name for path in files} == {"index.html", "site.css", "site.js"}
    leaked = [
        (path.name, contact)
        for path in files
        for contact in contacts
        if contact in path.read_text(encoding="utf-8")
    ]
    assert not leaked, f"{len(leaked)} contact value(s) reached the page"
    for path in files:
        assert not EMAIL.findall(path.read_text(encoding="utf-8")), path.name


def test_the_page_shows_only_the_fields_it_is_meant_to_show(tmp_path):
    _, text = build(document_of(rows_for("2026-09-02-quiet")), tmp_path)
    assert "A. Nonymous" not in text
    assert "A long note" not in text


def test_a_method_name_is_text_and_a_link_is_http_or_nothing(tmp_path):
    hostile = '<script>alert(1)</script> {x} & "quoted"'
    table, text = build(
        document_of(
            rows_for("2026-09-02-hostile", method_name=hostile, code_url="https://example.org/c"),
            rows_for("2026-09-03-script", code_url="javascript:alert(1)", paper_url="ftp://example.org/p"),
        ),
        tmp_path,
    )
    assert "<script>alert" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text
    name = next(link for link in table.rows["2026-09-02-hostile"]["fixed"]["method"]["links"])
    assert table.rows["2026-09-02-hostile"]["fixed"]["method"]["text"].startswith(hostile)
    assert name["href"].endswith("2026-09-02-hostile")
    hrefs = [link["href"] for link in table.rows["2026-09-03-script"]["fixed"]["method"]["links"]]
    assert hrefs == [f"{page.SUBMISSIONS_URL}/2026-09-03-script"]
    assert "javascript:" not in text


def test_the_page_asks_nobody_else_for_anything(real, tmp_path):
    """A reader's browser contacts the page's own origin and nothing else."""
    _, text = build(real, tmp_path)
    found = Resources(text).found
    assert {tag for tag, _ in found} >= {"link", "script", "img"}
    for tag, url in found:
        assert not re.match(r"([a-z]+:)?//", url), (tag, url)
    stylesheet = (tmp_path / "assets" / "site.css").read_text(encoding="utf-8")
    assert "@import" not in stylesheet
    assert not re.search(r"url\(\s*[\"']?([a-z]+:)?//", stylesheet)
    script = (tmp_path / "assets" / "site.js").read_text(encoding="utf-8")
    assert not re.search(r"https?://|fetch\(|XMLHttpRequest|sendBeacon|import\(", script)


def test_every_file_the_page_names_is_written(real, tmp_path):
    _, text = build(real, tmp_path)
    local = [
        url
        for url in re.findall(r'(?:src|href)="([^"#]+)"', text)
        if not re.match(r"([a-z]+:)?//|[a-z]+:", url)
    ]
    assert {"assets/site.css", "assets/site.js", "assets/genomic-benchmarks-text.png"} <= set(local)
    for url in local:
        assert (tmp_path / url).is_file(), url
    stylesheet = (tmp_path / "assets" / "site.css").read_text(encoding="utf-8")
    fonts = re.findall(r"url\(\s*[\"']?([^)\"']+)", stylesheet)
    assert fonts
    for url in fonts:
        assert (tmp_path / "assets" / url).is_file(), url


def test_the_page_builds_without_qc_results(real, tmp_path, monkeypatch):
    """The page reads `results.json` and the pins, and nothing from Zenodo."""

    def refuse():
        raise AssertionError("the page fetched QC results")

    monkeypatch.setattr(qc, "published", refuse)
    build(real, tmp_path)


def test_the_controls_ship_hidden_and_the_table_ships_whole(real, tmp_path):
    """Without a script the page is the static table and a count line."""
    table, text = build(real, tmp_path)
    assert re.search(r'<div class="controls" id="controls" hidden', text)
    assert len(table.rows) == len({row["submission"] for row in real["results"]})
    assert 'class="js-only"' in text
    assert re.search(r'<p class="count" id="status"[^>]*>\d+ submissions, newest first</p>', text)


# --- the copy ----------------------------------------------------------------


def test_no_sentence_in_the_copy_carries_a_number():
    """Every count a reader sees is read from the results, as in `render.COPY`.

    `Apache License 2.0` is the licence's name rather than a measurement.
    """

    def walk(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from walk(item)
        else:
            for item in value:
                yield from walk(item)

    offenders = [
        text for text in walk(page.COPY) if re.search(r"\d", text.replace("Apache License 2.0", ""))
    ]
    assert not offenders, offenders


def test_an_unfilled_placeholder_stops_the_build(monkeypatch):
    monkeypatch.setitem(page.COPY, "intro", ["A {made_up} figure."])
    with pytest.raises(KeyError, match="has no value for it"):
        page.document_html({"schema_version": 1, "results": []})


# --- the command ---------------------------------------------------------------


def test_the_command_writes_the_page_and_its_assets(tmp_path, capsys):
    assert cli.main(["site", "--out", str(tmp_path / "out")]) == cli.EXIT_OK
    assert (tmp_path / "out" / "index.html").is_file()
    assert (tmp_path / "out" / "assets" / "site.css").is_file()
    assert str(tmp_path / "out" / "index.html") in capsys.readouterr().out
