"""`gb-leaderboard site` — `results.json` becomes the page GitHub Pages serves.

One static page: a row per submission, a column per published table of
`RESULTS.md`. It reads `results/results.json` and the pins and nothing else, so
it builds wherever the test suite runs: no data package, no QC results, no
network.

It keeps the rules `RESULTS.md` keeps:

- **No overall figure.** The public metrics differ, average precision on a
  classification benchmark and Spearman ρ on a regression one, so no column
  averages across benchmarks and no column ranks the rows.
- **No winner.** No figure is bold or starred, and none is picked out for being
  the best of its column. A figure's colour is its own place between chance and
  perfect on its metric (`heat`), so no other row can change it. The rows start
  in the order of submission.
- **No contact.** A row of `results.json` carries `contact`, an e-mail address.
  `_submissions` copies the fields the page shows, one by one, and nothing else.

Every reader-facing word is in `COPY`, with no number typed in it: the counts are
read from the results.
"""

from __future__ import annotations

import html
import re
import shutil
from pathlib import Path
from urllib.parse import quote

from . import ids, render

REPO = render.REPO
ASSETS = REPO / "assets"
SITE = REPO / "site"

GITHUB = "https://github.com/genomic-benchmarks"
REPOSITORY = f"{GITHUB}/genomic-benchmarks-leaderboard"
AUDIT = "https://genomic-benchmarks.github.io/genomic-benchmarks-audit/"

RESULTS_URL = f"{REPOSITORY}/blob/main/RESULTS.md"
CONTRIBUTING_URL = f"{REPOSITORY}/blob/main/CONTRIBUTING.md"
SUBMISSIONS_URL = f"{REPOSITORY}/tree/main/submissions"

# The three columns before the benchmarks: the key the script sorts by, whether it
# is text or a number, and which way a first click goes.
FIXED_COLUMNS = (
    ("method", "text", "ascending"),
    ("submitted", "text", "descending"),
    ("parameters", "number", "descending"),
)

# Where chance sits on each public metric, for the colour of a figure: a Spearman
# correlation of no relation, and an average precision equal to the share of
# positives, which is one half on a balanced benchmark. The Core Set's
# classification benchmarks are balanced to within a few points. A metric that is
# not listed stops the build rather than being coloured on a guess.
CHANCE = {"spearman": 0.0, "auprc": 0.5}

# Every reader-facing sentence and label. `{placeholders}` are filled by this
# module; `render._fill` stops the build on one it has no value for.
COPY = {
    "title": "Genomic Benchmarks leaderboard",
    "description": (
        "Every submission against every Core Set benchmark: one row per "
        "submission, one column per table, sortable."
    ),
    "wordmark": "leaderboard",
    "eyebrow": "Leaderboard",
    "heading": "Every submission on every benchmark",
    "intro": [
        "One row per submission, one column per table of the Core Set: "
        "{n_columns} columns across {n_benchmarks} benchmarks. Each column is its "
        "own comparison, and the metrics differ, so there is no overall score and "
        "no overall rank. Rows start in the order they were submitted, newest "
        'first.<span class="js-only"> Click a column heading to sort by it, and '
        "again to reverse.</span>",
        "Hover over a figure for its interval: two entries whose intervals "
        "overlap have not been separated. The arrow on a heading opens that "
        'table in <a href="{results}">RESULTS.md</a>, headed by what '
        "<code>genomic-benchmarks-qc</code> measured on its split. To add a "
        'submission, read <a href="{contributing}">CONTRIBUTING.md</a>. The '
        'submissions, the scorer and <code>results.json</code> are in the '
        '<a href="{repository}">repository</a>.',
    ],
    "nav": {"results": "Results", "submit": "Submit", "audit": "Audit"},
    "github": "GitHub",
    "to_dark": "Switch to the dark theme",
    "to_light": "Switch to the light theme",
    "skip": "Skip to content",
    "search_label": "Search methods",
    "search_placeholder": "Search by method name",
    "columns_label": "Columns",
    "columns_all": "All",
    "table_caption": "Public metric of every submission on every benchmark",
    "method": "Method",
    "submitted": "Submitted",
    "parameters": "Parameters",
    "parameters_help": (
        "Trainable parameters in the scored model; the largest one where a "
        "model is fitted per benchmark."
    ),
    "open_table": "This table in RESULTS.md",
    "open_table_label": "{benchmark}: this table in RESULTS.md",
    "folder": "This submission's folder in the repository",
    "code": "code",
    "paper": "paper",
    "for_method": " for {method}",
    "missing": "No row",
    "no_entries": "No submissions yet.",
    "no_match": "No submission matches that search.",
    "status": "{total} submissions, newest first",
    "status_live": "{shown} of {total} submissions",
    "status_sorted": "Sorted by {column}, {direction}",
    "ascending": "ascending",
    "descending": "descending",
    "legend": "A dash means the submission has no row for that benchmark.",
    "colour_label": "Colour",
    "colour_on": "On",
    "colour_off": "Off",
    "key_low": "chance",
    "key_high": "perfect",
    "colour_note": (
        "Colour places a figure between chance and perfect on its own metric: "
        "chance is {spearman} for Spearman ρ and {auprc} for average precision, "
        "the level of a random score on a balanced benchmark. It is set by the "
        "figure alone, so no other row changes it, and it does not rank the "
        "submissions."
    ),
    "two_splits": (
        "{benchmark} is scored on {n} splits, {splits}, and each has a column "
        "of its own. They are different rows in different quantities, so a "
        "score on one is not a score on the other, and the two are never "
        "averaged or added into one figure."
    ),
    "footer": {
        "page": "This page",
        "tables": "Every table, with its QC line",
        "reading": "How to read a table",
        "submit": "How to submit",
        "data": "results.json",
        "project": "The project",
        "org": "Genomic Benchmarks",
        "audit": "The audit",
        "audit_reports": "Browsable reports for every dataset",
        "qc_results": "QC results on Zenodo",
        "source": "Source",
        "repository": "This page's repository",
        "report": "Report something wrong",
        "licence": 'Licensed under the <a href="{licence}">Apache License 2.0</a>.',
    },
}

ZENODO_URL = "https://doi.org/10.5281/zenodo.23324188"
ORG_URL = "https://genomic-benchmarks.github.io/"
PROJECT_REPOSITORIES = (
    "genomic-benchmarks",
    "genomic-benchmarks-qc",
    "genomic-benchmarks-data",
    "genomic-benchmarks-audit",
    "genomic-benchmarks-leaderboard",
)

# Set before the first paint, so a reader who chose the dark theme does not see
# the light one flash. It also marks the page as scripted: with scripting off the
# light theme applies and whatever needs the script (`js-only`) stays hidden.
THEME_BOOT = """<script>
  (function () {
    document.documentElement.classList.add("js");
    try {
      var stored = localStorage.getItem("gb-leaderboard-theme");
      var dark = stored === "dark"
        || (stored === null && window.matchMedia("(prefers-color-scheme: dark)").matches);
      document.documentElement.dataset.theme = dark ? "dark" : "light";
    } catch (error) {
      document.documentElement.dataset.theme = "light";
    }
  })();
</script>"""

ICON_SUN = (
    '<svg class="icon-sun" viewBox="0 0 20 20" aria-hidden="true"><path d="M10 2a1 1 0 011 1v1a1 1 0 11-2 0V3a1 1 0 011-1zm4 8a4 4 0 11-8 0 4 4 0 018 0zm-.464 4.95l.707.707a1 1 0 001.414-1.414l-.707-.707a1 1 0 00-1.414 1.414zm2.12-10.607a1 1 0 010 1.414l-.706.707a1 1 0 11-1.414-1.414l.707-.707a1 1 0 011.414 0zM17 11a1 1 0 100-2h-1a1 1 0 100 2h1zm-7 4a1 1 0 011 1v1a1 1 0 11-2 0v-1a1 1 0 011-1zM5.05 6.464A1 1 0 106.465 5.05l-.708-.707a1 1 0 00-1.414 1.414l.707.707zm1.414 8.486l-.707.707a1 1 0 01-1.414-1.414l.707-.707a1 1 0 011.414 1.414zM4 11a1 1 0 100-2H3a1 1 0 000 2h1z"/></svg>'
)
ICON_MOON = (
    '<svg class="icon-moon" viewBox="0 0 20 20" aria-hidden="true"><path d="M17.293 13.293A8 8 0 016.707 2.707a8.001 8.001 0 1010.586 10.586z"/></svg>'
)
ICON_GITHUB = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill-rule="evenodd" d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z" clip-rule="evenodd"/></svg>'
)
ICON_OPEN = (
    '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 11l6-6M6 5h5v5"/></svg>'
)


def _e(text: object) -> str:
    return html.escape(str(text), quote=True)


def _web_url(url: object) -> str | None:
    """A submitted URL, or `None` where it is absent or is not http(s)."""
    return url if isinstance(url, str) and re.match(r"https?://", url) else None


def short_count(count: int) -> str:
    """`698373` as `698K`, `1200000` as `1.2M`: at most three digits and a unit."""
    if count < 1000:
        return str(count)
    value = float(count)
    for unit in "KMB":
        value /= 1000
        shown = f"{value:.0f}" if value >= 100 else f"{value:.1f}".removesuffix(".0")
        if float(shown) < 1000 or unit == "B":
            return shown + unit
    raise AssertionError("unreachable")


def heat(metric: str, value: float | None) -> float | None:
    """How far a figure is from chance to perfect on its metric: 0 to 1.

    `None` where there is no figure. Both public metrics are higher-is-better and
    end at 1; a figure below chance is 0. It depends on the figure and the metric
    alone, never on another row.
    """
    if value is None:
        return None
    chance = CHANCE[metric]
    return round(min(1.0, max(0.0, (value - chance) / (1 - chance))), 2)


def _breakable(text: str) -> str:
    """Escaped, with a place to break after each separator and between camel-cased words."""
    return re.sub(
        r"([_-])|(?<=[a-z])(?=[A-Z])", lambda found: (found.group(1) or "") + "<wbr>", _e(text)
    )


def _key(section: dict) -> str:
    return f"{section['benchmark'].benchmark_id}[{section['split'].split}]"


# --- what the page shows ---------------------------------------------------


def _submissions(built: list[dict]) -> list[dict]:
    """One per submission with a row in a published table, newest first.

    Reads only the fields the page shows. Submissions of one day keep the order of
    their directory names.
    """
    found: dict[str, dict] = {}
    for index, section in enumerate(built):
        for entry in section["entries"]:
            submission = found.setdefault(
                entry["submission"],
                {
                    "directory": entry["submission"],
                    "method": entry["method_name"],
                    "type": entry["submission_type"],
                    "submitted": entry["submitted"],
                    "parameters": entry["param_count"],
                    "code": _web_url(entry.get("code_url")),
                    "paper": _web_url(entry.get("paper_url")),
                    "cells": {},
                },
            )
            submission["cells"][index] = {
                "value": entry["public_value"],
                "interval": entry["confidence_interval"],
            }
    by_directory = sorted(found.values(), key=lambda submission: submission["directory"])
    return sorted(by_directory, key=lambda submission: submission["submitted"], reverse=True)


# --- the table -------------------------------------------------------------


def _sort_head(key: str, kind: str, first: str, label: str, title: str = "") -> str:
    sorted_by = ' aria-sort="descending"' if key == "submitted" else ""
    hint = f' title="{_e(title)}"' if title else ""
    return (
        f'<th scope="col" class="fixed fixed-{key}" data-name="{_e(label)}" '
        f'data-type="{kind}" data-first="{first}"{sorted_by}{hint}>'
        f'<button type="button" class="sort">{_e(label)}'
        '<span class="arrow" aria-hidden="true"></span></button></th>'
    )


def _benchmark_head(section: dict) -> str:
    benchmark = section["benchmark"]
    metric = render.COPY["metric_names"][benchmark.public_metric]
    label = _e(COPY["open_table_label"].replace("{benchmark}", section["heading"]))
    split = (
        f'<span class="b-split"><code>{_e(section["split"].split)}</code></span>'
        if len(benchmark.scoring_splits) > 1
        else ""
    )
    return (
        f'<th scope="col" class="bench" data-col="{_e(_key(section))}" '
        f'data-name="{_e(section["heading"])}" data-task="{benchmark.task}" '
        'data-type="number" data-first="descending">'
        '<div class="head">'
        f'<a class="open" href="{RESULTS_URL}#{render.anchor(section["heading"])}" '
        f'title="{_e(COPY["open_table"])}" aria-label="{label}">{ICON_OPEN}</a>'
        '<button type="button" class="sort">'
        f'<span class="b-collection">{_e(benchmark.collection)}{ids.SEPARATOR}</span>'
        f'<span class="b-name">{_breakable(benchmark.dataset_name)}</span>'
        f"{split}"
        f'<span class="b-metric">{_e(metric)}<span class="arrow" aria-hidden="true"></span></span>'
        "</button></div></th>"
    )


def _figure(section: dict, cell: dict | None) -> str:
    attributes = (
        f'data-col="{_e(_key(section))}" data-task="{section["benchmark"].task}"'
    )
    if cell is None:
        return (
            f'<td class="val missing" {attributes} data-v="">'
            f'<span aria-hidden="true">&mdash;</span>'
            f'<span class="sr-only">{_e(COPY["missing"])}</span></td>'
        )
    value = cell["value"]
    interval = cell["interval"]
    hover = f"{interval['label']}: {render._interval(interval)}"
    place = heat(section["benchmark"].public_metric, value)
    shade = "" if place is None else f' style="--heat:{place}"'
    return (
        f'<td class="val" {attributes} data-v="{"" if value is None else value}"'
        f'{shade} title="{_e(hover)}">{render._value(value)}</td>'
    )


def _method_cell(submission: dict) -> str:
    method = _e(submission["method"])
    type_name = submission["type"]
    links = []
    for key in ("code", "paper"):
        if submission[key] is not None:
            suffix = _e(COPY["for_method"].replace("{method}", submission["method"]))
            links.append(
                f'<a href="{_e(submission[key])}">{_e(COPY[key])}'
                f'<span class="sr-only">{suffix}</span></a>'
            )
    return (
        f'<th scope="row" class="method" data-v="{_e(submission["method"].lower())}">'
        f'<a class="name" href="{SUBMISSIONS_URL}/{quote(submission["directory"])}" '
        f'title="{_e(COPY["folder"])}">{method}</a>'
        '<span class="meta">'
        f'<span class="badge badge-{_e(type_name)}">'
        f'{_e(render.COPY["submission_types"][type_name])}</span>'
        f'{"".join(links)}</span></th>'
    )


def _row(submission: dict, built: list[dict]) -> str:
    parameters = submission["parameters"]
    cells = [
        _method_cell(submission),
        f'<td class="date" data-v="{_e(submission["submitted"])}">'
        f'{_e(submission["submitted"])}</td>',
        f'<td class="params" data-v="{parameters}">{short_count(parameters)}</td>',
        *(
            _figure(section, submission["cells"].get(index))
            for index, section in enumerate(built)
        ),
    ]
    return (
        f'<tr data-submission="{_e(submission["directory"])}">' + "".join(cells) + "</tr>"
    )


def _table(built: list[dict], submissions: list[dict]) -> str:
    width = len(FIXED_COLUMNS) + len(built)
    head = "".join(
        [
            *(
                _sort_head(
                    key,
                    kind,
                    first,
                    COPY[key],
                    COPY["parameters_help"] if key == "parameters" else "",
                )
                for key, kind, first in FIXED_COLUMNS
            ),
            *(_benchmark_head(section) for section in built),
        ]
    )
    body = [_row(submission, built) for submission in submissions]
    if not submissions:
        body.append(
            f'<tr><td class="none" colspan="{width}">{_e(COPY["no_entries"])}</td></tr>'
        )
    body.append(
        f'<tr class="no-match" hidden><td class="none" colspan="{width}">'
        f'{_e(COPY["no_match"])}</td></tr>'
    )
    return (
        '<div class="table-card"><table class="results" id="leaderboard">'
        f'<caption class="sr-only">{_e(COPY["table_caption"])}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


# --- the rest of the page --------------------------------------------------


def _choice(value: str, words: str, pressed: bool) -> str:
    return (
        f'<button type="button" class="choice" data-value="{_e(value)}" '
        f'aria-pressed="{str(pressed).lower()}">{_e(words)}</button>'
    )


def _controls(built: list[dict], total: int) -> str:
    present = {section["benchmark"].task for section in built}
    tasks = [task for task in render.COPY["task_names"] if task in present]
    choices = "".join(
        _choice(task, render.COPY["task_names"][task], False) for task in tasks
    )
    return (
        '<div class="controls" id="controls" hidden '
        f'data-status="{_e(COPY["status_live"])}" '
        f'data-sorted="{_e(COPY["status_sorted"])}" '
        f'data-ascending="{_e(COPY["ascending"])}" '
        f'data-descending="{_e(COPY["descending"])}">'
        '<div class="field"><label for="search">'
        f'{_e(COPY["search_label"])}</label>'
        f'<input type="search" id="search" placeholder="{_e(COPY["search_placeholder"])}" '
        'autocomplete="off" spellcheck="false"></div>'
        f'<div class="field" role="group" aria-label="{_e(COPY["columns_label"])}">'
        f'<span class="field-label">{_e(COPY["columns_label"])}</span>'
        '<div class="choices" data-sets="show">'
        f'{_choice("all", COPY["columns_all"], True)}{choices}</div></div>'
        f'<div class="field" role="group" aria-label="{_e(COPY["colour_label"])}">'
        f'<span class="field-label">{_e(COPY["colour_label"])}</span>'
        '<div class="choices" data-sets="colour">'
        f'{_choice("on", COPY["colour_on"], True)}'
        f'{_choice("off", COPY["colour_off"], False)}'
        '<span class="key" aria-hidden="true">'
        f'<span>{_e(COPY["key_low"])}</span><span class="key-bar"></span>'
        f'<span>{_e(COPY["key_high"])}</span></span></div></div></div>'
        '<p class="count" id="status" aria-live="polite">'
        f'{_e(render._fill(COPY["status"], total=total))}</p>'
    )


def _notes(built: list[dict]) -> str:
    chance = {metric: render._number(level, 1) for metric, level in CHANCE.items()}
    notes = [
        f'<p class="fine">{_e(COPY["legend"])}</p>',
        f'<p class="fine">{_e(render._fill(COPY["colour_note"], **chance))}</p>',
    ]
    seen = set()
    for section in built:
        benchmark = section["benchmark"]
        if len(benchmark.scoring_splits) < 2 or benchmark.benchmark_id in seen:
            continue
        seen.add(benchmark.benchmark_id)
        splits = ", ".join(f"<code>{_e(name)}</code>" for name in benchmark.scoring_splits)
        sentence = render._fill(
            COPY["two_splits"],
            benchmark=f"<code>{_e(benchmark.benchmark_id)}</code>",
            n=render._spelled(len(benchmark.scoring_splits)),
            splits=splits,
        )
        notes.append(f'<p class="fine">{sentence}</p>')
    return "\n".join(notes)


def _masthead() -> str:
    return f"""<header class="masthead">
  <div class="wrap">
    <a class="wordmark" href="index.html">
      <img src="assets/genomic-benchmarks-text.png" alt="Genomic Benchmarks" width="97" height="40">
      <strong>{_e(COPY["wordmark"])}</strong>
    </a>
    <nav aria-label="Sections">
      <a href="#results" aria-current="page">{_e(COPY["nav"]["results"])}</a>
      <a href="{CONTRIBUTING_URL}">{_e(COPY["nav"]["submit"])}</a>
      <a href="{AUDIT}">{_e(COPY["nav"]["audit"])}</a>
    </nav>
    <div class="masthead-right">
      <button type="button" class="icon-button" id="theme-toggle" data-to-dark="{_e(COPY["to_dark"])}" data-to-light="{_e(COPY["to_light"])}">
        {ICON_SUN}
        {ICON_MOON}
      </button>
      <a class="gh-pill" href="{REPOSITORY}">
        {ICON_GITHUB}
        <span>{_e(COPY["github"])}</span>
      </a>
    </div>
  </div>
</header>"""


def _footer() -> str:
    copy = COPY["footer"]
    projects = "\n".join(
        f'          <li><a href="{GITHUB}/{name}">{_e(name)}</a></li>'
        for name in PROJECT_REPOSITORIES
    )
    licence = render._fill(copy["licence"], licence=f"{REPOSITORY}/blob/main/LICENSE")
    reading = render.anchor(render.COPY["reading_heading"])
    return f"""<footer class="colophon">
  <div class="wrap">
    <nav class="site-links" aria-label="Elsewhere">
      <div>
        <h2>{_e(copy["page"])}</h2>
        <ul>
          <li><a href="{RESULTS_URL}">{_e(copy["tables"])}</a></li>
          <li><a href="{RESULTS_URL}#{reading}">{_e(copy["reading"])}</a></li>
          <li><a href="{CONTRIBUTING_URL}">{_e(copy["submit"])}</a></li>
          <li><a href="{REPOSITORY}/blob/main/results/results.json">{_e(copy["data"])}</a></li>
        </ul>
      </div>
      <div>
        <h2>{_e(copy["project"])}</h2>
        <ul>
          <li><a href="{ORG_URL}">{_e(copy["org"])}</a></li>
{projects}
        </ul>
      </div>
      <div>
        <h2>{_e(copy["audit"])}</h2>
        <ul>
          <li><a href="{AUDIT}">{_e(copy["audit_reports"])}</a></li>
          <li><a href="{ZENODO_URL}">{_e(copy["qc_results"])}</a></li>
        </ul>
      </div>
      <div>
        <h2>{_e(copy["source"])}</h2>
        <ul>
          <li><a href="{REPOSITORY}">{_e(copy["repository"])}</a></li>
          <li><a href="{REPOSITORY}/issues/new">{_e(copy["report"])}</a></li>
        </ul>
      </div>
    </nav>
    <p class="fine licence">{licence}</p>
  </div>
</footer>"""


def document_html(document: dict) -> str:
    """The whole page, as the bytes that get served."""
    built = render.sections(document)
    submissions = _submissions(built)
    values = {
        "n_columns": len(built),
        "n_benchmarks": len({section["benchmark"].benchmark_id for section in built}),
        "results": RESULTS_URL,
        "contributing": CONTRIBUTING_URL,
        "repository": REPOSITORY,
    }
    intro = "\n".join(f"    <p>{render._fill(text, **values)}</p>" for text in COPY["intro"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(COPY["title"])}</title>
<meta name="description" content="{_e(COPY["description"])}">
<meta name="theme-color" content="#0f766e">
<link rel="icon" type="image/png" sizes="32x32" href="assets/favicon-32.png">
<link rel="apple-touch-icon" sizes="180x180" href="assets/apple-touch-icon.png">
{THEME_BOOT}
<link rel="stylesheet" href="assets/site.css">
</head>
<body>
<a class="skip" href="#main">{_e(COPY["skip"])}</a>

{_masthead()}

<main class="wrap" id="main">
  <section class="page-head">
    <p class="eyebrow">{_e(COPY["eyebrow"])}</p>
    <h1>{_e(COPY["heading"])}</h1>
    <div class="intro">
{intro}
    </div>
  </section>

  <section id="results" data-show="all" data-colour="on">
    {_controls(built, len(submissions))}
    {_table(built, submissions)}
    <div class="notes">
{_notes(built)}
    </div>
  </section>
</main>

{_footer()}

<script src="assets/site.js"></script>
</body>
</html>
"""


def write(document: dict | None = None, *, out: Path | str | None = None) -> Path:
    """Write the page and its assets under `out`. Returns the page.

    `out` defaults to `site/`, which is not committed. Files already in it stay.
    """
    document = render.read_results() if document is None else document
    out = SITE if out is None else Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ASSETS, out / "assets", dirs_exist_ok=True)
    page = out / "index.html"
    page.write_text(document_html(document), encoding="utf-8")
    return page
