/* The leaderboard page's script: the theme, and the table's three controls.
 *
 * Every one of them is an enhancement. The table is complete, and in its default
 * order, without any of this, and the controls ship hidden so that a search box
 * is never on a page where it does nothing.
 *
 * Every word this file writes is read out of the page: `data-` attributes on the
 * controls, put there by `gb-leaderboard site`, so that the reader-facing copy is
 * all in one place.
 */

(function () {
  "use strict";

  const root = document.documentElement;
  const fill = (template, values) =>
    template.replace(/\{(\w+)\}/g, (match, key) => values[key]);

  /* ---------------------------------------------------------------- theme --- */

  /* The attribute is already on `<html>`: the script in the page's head put it
   * there before the first paint. This moves it, records the choice, and keeps
   * the button's label saying what a click would do. A stored choice outranks the
   * system preference, which is why the head script reads the key first. */
  const toggle = document.getElementById("theme-toggle");
  if (toggle !== null) {
    const label = () => {
      const words = root.dataset.theme === "dark" ? toggle.dataset.toLight : toggle.dataset.toDark;
      toggle.setAttribute("aria-label", words);
      toggle.setAttribute("title", words);
    };
    toggle.addEventListener("click", () => {
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      try {
        localStorage.setItem("gb-leaderboard-theme", next);
      } catch (error) {
        /* private mode: the choice lasts until the page closes */
      }
      label();
    });
    label();
  }

  /* ---------------------------------------------------------------- table --- */

  const section = document.getElementById("results");
  const table = document.getElementById("leaderboard");
  const controls = document.getElementById("controls");
  if (section === null || table === null || controls === null) return;

  const body = table.tBodies[0];
  const heads = Array.from(table.tHead.rows[0].cells);
  const rows = Array.from(body.querySelectorAll("tr[data-submission]"));
  const noMatch = body.querySelector("tr.no-match");
  const search = document.getElementById("search");
  const status = document.getElementById("status");

  /* The order the page was built in is the default order, and what two equal
   * figures fall back to, so a sort never shuffles a tie. */
  rows.forEach((row, position) => {
    row.dataset.order = String(position);
  });

  const compare = (column, kind, direction) => (a, b) => {
    const x = a.cells[column].dataset.v;
    const y = b.cells[column].dataset.v;
    /* A missing figure goes last whichever way the column runs: a gap is not the
     * lowest score, and sorting it among the zeros would say it was. */
    if (x === "" || y === "") {
      if (x === y) return Number(a.dataset.order) - Number(b.dataset.order);
      return x === "" ? 1 : -1;
    }
    const order = kind === "number" ? Number(x) - Number(y) : x.localeCompare(y);
    return order === 0
      ? Number(a.dataset.order) - Number(b.dataset.order)
      : order * direction;
  };

  const report = () => {
    const shown = rows.filter((row) => !row.hidden).length;
    const head = heads.find((cell) => cell.hasAttribute("aria-sort"));
    let words = fill(controls.dataset.status, { shown, total: rows.length });
    if (head !== undefined) {
      words += ". " + fill(controls.dataset.sorted, {
        column: head.dataset.name,
        direction: controls.dataset[head.getAttribute("aria-sort")],
      });
    }
    status.textContent = words + ".";
  };

  const sortBy = (head, direction) => {
    heads.forEach((cell) => cell.removeAttribute("aria-sort"));
    head.setAttribute("aria-sort", direction);
    rows.sort(compare(head.cellIndex, head.dataset.type, direction === "ascending" ? 1 : -1));
    rows.forEach((row) => body.insertBefore(row, noMatch));
    report();
  };

  /* A first click goes the way the column's own `data-first` says; every click
   * after that reverses it. */
  heads.forEach((head) => {
    const button = head.querySelector(".sort");
    if (button === null) return;
    button.addEventListener("click", () => {
      const now = head.getAttribute("aria-sort");
      sortBy(head, now === "descending" ? "ascending" : now === "ascending" ? "descending" : head.dataset.first);
    });
  });

  search.addEventListener("input", () => {
    const query = search.value.trim().toLowerCase();
    rows.forEach((row) => {
      row.hidden = !row.cells[0].dataset.v.includes(query);
    });
    noMatch.hidden = rows.length === 0 || rows.some((row) => !row.hidden);
    report();
  });

  /* Two groups of buttons: which columns are shown, and whether the figures are
   * coloured. A click writes the button's value to the results section, under the
   * name the group gives, and the stylesheet does the rest. The columns carry
   * `data-task` for the first. */
  controls.querySelectorAll(".choices").forEach((group) => {
    const buttons = Array.from(group.querySelectorAll(".choice"));
    buttons.forEach((button) => {
      button.addEventListener("click", () => {
        section.dataset[group.dataset.sets] = button.dataset.value;
        buttons.forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
      });
    });
  });

  controls.hidden = false;
  report();
})();
