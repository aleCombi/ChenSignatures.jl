"""Reports from results: a Markdown summary and a static HTML page.

Ratios are another library's time divided by ours (ChenSignatures.jl), each
measured in the same run, so above 1 means we are faster. Only validated
results (status ``ok``) are compared; anything else is shown as its status.
What is published (the GitHub summary, the page, the history on gh-pages)
holds ratios only; absolute times appear only in local reports, with
``absolute=True``.
"""

import html
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

OURS = "ChenSignatures.jl"
ORDER = ["ChenSignatures.jl", "chen-signatures", "pySigLib", "iisignature", "sigkernel"]
COLORS = {"ChenSignatures.jl": "#4063d8", "chen-signatures": "#9558b2", "pySigLib": "#389826",
          "iisignature": "#cb3c33", "sigkernel": "#d4a017"}


def load_run(directory: Path) -> tuple[dict, list[dict]]:
    """A run's metadata and rows; for a run cut short, the rows it got to
    (unvalidated, and marked ``partial`` in the metadata)."""
    meta = json.loads((directory / "run.json").read_text())
    path = directory / "results.jsonl"
    if not path.exists() and (directory / "results.partial.jsonl").exists():
        path, meta = directory / "results.partial.jsonl", {**meta, "partial": True}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return meta, rows


def libraries(rows) -> list[str]:
    present = {r["library"] for r in rows}
    return [lib for lib in ORDER if lib in present] + sorted(present - set(ORDER))


def _status_table(rows):
    """Per library: version, counts by status, first error."""
    out = {}
    for lib in libraries(rows):
        mine = [r for r in rows if r["library"] == lib]
        counts = defaultdict(int)
        for r in mine:
            counts[r["status"]] += 1
        first = next((r for r in problems(mine)), None)
        version = next((r.get("version") for r in mine if r.get("version")), "?")
        cuda = next((r["cuda"] for r in mine if r.get("cuda")), None)
        out[lib] = {"version": version + (f", CUDA {cuda}" if cuda else ""),
                    "counts": dict(counts), "first_problem": first}
    return out


def problems(rows) -> list[dict]:
    """Rows worth reporting: errors, timeouts, out-of-memory, disputes, mismatches."""
    return [r for r in rows if r["status"] in ("error", "timeout", "oom", "disputed", "mismatch")]


def failed(rows, meta=None) -> bool:
    """A run fails if it was cut short, or on any problem but running out of
    memory, which is a library's limit at that size (recorded and reported),
    not a breakage."""
    return bool(meta and meta.get("partial")) or any(r["status"] != "oom" for r in problems(rows))


def _groups(rows):
    """Rows grouped by (op, mode, dtype, device), cases in run order."""
    groups = defaultdict(dict)
    for r in rows:
        key = (r["op"], r["mode"], r["dtype"], r["device"])
        groups[key].setdefault(r["case"], {})[r["library"]] = r
    return groups


def _params_text(row):
    return ", ".join(f"{k}={v}" for k, v in row["params"].items()
                     if not (k == "sigma" and row["params"].get("static_kernel") == "linear"))


# Not published: absolute times, and what reveals them (the repeat count is
# about the time budget over the time of one call), and memory.
TIMES = ("first_ms", "min_ms", "median_ms", "repeats", "mem_mb", "peak_mem_mb")


def ratio(cell, ours) -> float | None:
    """Their time ÷ ours, for two validated results of the same case."""
    if not cell or not ours or cell.get("status") != "ok" or ours.get("status") != "ok":
        return None
    if "ratio" in cell:  # published rows carry the ratio instead of the times
        return cell["ratio"]
    return cell["min_ms"] / ours["min_ms"]


def public_rows(rows: list[dict]) -> list[dict]:
    """The rows as published: each with its ratio to ours, and no absolute times."""
    ours = {r["case"]: r for r in rows if r["library"] == OURS}
    out = []
    for r in rows:
        q = {k: v for k, v in r.items() if k not in TIMES and k != "output"}
        x = ratio(r, ours.get(r["case"])) if r["library"] != OURS else None
        if x is not None:
            q["ratio"] = x
        out.append(q)
    return out


def _cell(cell, ours, absolute):
    if not cell:
        return "–"
    if cell["status"] != "ok":
        return cell["status"]
    if cell["library"] == OURS:
        return f"{cell['min_ms']:.3g} ms" if absolute else "ok"
    x = ratio(cell, ours)
    return f"{x:.2f}×" if x is not None else "ok"


def _shown(cases, libs, absolute):
    return [lib for lib in libs if any(lib in c and c[lib]["status"] != "unsupported"
                                       for c in cases.values())
            and (absolute or lib != OURS)]


def _group_table(cases, shown, absolute, label=None) -> list[str]:
    """A group's Markdown table: a row per case, a column per library."""
    label = label or (lambda row: _params_text(row))
    lines = ["| case | " + " | ".join(shown) + " |", "|---" * (len(shown) + 1) + "|"]
    for case in cases.values():
        any_row = next(iter(case.values()))
        lines.append(f"| {label(any_row)} | "
                     + " | ".join(_cell(case.get(lib), case.get(OURS), absolute) for lib in shown)
                     + " |")
    return lines


def markdown(meta: dict, rows: list[dict], absolute: bool = False, tables: bool = True) -> str:
    libs = libraries(rows)
    m = meta["machine"]
    cap = meta.get("memory_limit")
    lines = [f"## Benchmarks: {meta['started'][:16].replace('T', ' ')} UTC", "",
             *(["**This run was cut short: the rows below are those it got to, "
                "not validated.**", ""] if meta.get("partial") else []),
             (f"{gpu_text(m)}, with " if is_gpu_run(rows) else "")
             + f"{m.get('cpu', '?')}, {meta['threads']} thread(s); min over repeats"
             + (f"; memory capped at {cap} per library." if cap else "."), "",
             "| Library | Version | ok | unchecked | mismatch | error / timeout | out of memory "
             "| unsupported |",
             "|---|---|---|---|---|---|---|---|"]
    for lib, s in _status_table(rows).items():
        c = s["counts"]
        lines.append(f"| {lib} | {s['version']} | {c.get('ok', 0)} | "
                     f"{c.get('unvalidated', 0) + c.get('disputed', 0)} | {c.get('mismatch', 0)} | "
                     f"{c.get('error', 0) + c.get('timeout', 0)} | {c.get('oom', 0)} | "
                     f"{c.get('unsupported', 0)} |")
    problems = [(lib, s["first_problem"]) for lib, s in _status_table(rows).items()
                if s["first_problem"]]
    if problems:
        lines += ["", "**Problems** (first per library):", ""]
        for lib, r in problems:
            detail = r.get("error") or (f"relative error {r['rel_error']:.2e}"
                                        if "rel_error" in r else "no detail")
            detail = (str(detail).strip().splitlines() or ["no detail"])[0][:200]
            lines.append(f"- {lib}, `{r['case']}`: {r['status']}: {detail}")
    lines += ["", "Unchecked: no other implementation to check against, or none that agree.",
              "", (f"Cells: our time, and for other libraries their time ÷ ours "
                   if absolute else "Cells: each library's time ÷ ours ")
              + f"(above 1: {OURS} is faster), on this run's machine.", ""]
    if not tables:
        return "\n".join(lines)
    for (op, mode, dtype, device), cases in _groups(rows).items():
        shown = _shown(cases, libs, absolute)
        if shown:
            lines += [f"### {op}, {mode}, {dtype}, {device}", "",
                      *_group_table(cases, shown, absolute), ""]
    return "\n".join(lines)


# --- HTML -----------------------------------------------------------------

def _sweeps(cases: dict) -> dict[str, list[tuple]]:
    """Axis -> [(value, case)], the base case included in every axis."""
    base = next((c for c in cases.values() if next(iter(c.values())).get("label") == "base"), None)
    axes = defaultdict(list)
    for c in cases.values():
        label = next(iter(c.values())).get("label", "")
        if label.startswith("sweep "):
            axis = label.split(" ", 1)[1]
            axes[axis].append((next(iter(c.values()))["params"][axis], c))
    for axis, points in axes.items():
        if base is not None:
            points.append((next(iter(base.values()))["params"][axis], base))
        uniq = {v: c for v, c in points}
        numeric = all(isinstance(v, (int, float)) for v in uniq)
        axes[axis] = sorted(uniq.items()) if numeric else list(uniq.items())
    return axes


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    import matplotlib.pyplot as plt
    plt.close(fig)
    text = buf.getvalue()
    return text[text.index("<svg"):]


def _ratio_axis(ax):
    """Log y-axis of ratios, labelled 0.5×, 1×, 2× rather than in powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    lo, hi = min(lo, 0.8) / 1.1, max(hi, 1.25) * 1.15  # room for the outer markers
    ax.set_ylim(lo, hi)
    # Parity: above the line we are faster; the shaded band below is where they are.
    ax.axhspan(lo, 1, color="#d62728", alpha=0.07, linewidth=0, zorder=0)
    ax.axhline(1, color="black", linewidth=1.6, zorder=1)
    ax.annotate("same speed", xy=(1, 1), xycoords=("axes fraction", "data"),
                xytext=(-3, -2), textcoords="offset points", fontsize=7,
                ha="right", va="top", color="#555")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("their time ÷ ours")


def _sweep_plot(title, axis, points, libs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.6), layout="constrained")
    values = [v for v, _ in points]
    numeric = all(isinstance(v, (int, float)) for v in values)
    # Text values (a kernel's name) are categories, evenly spaced in suite order.
    where = values if numeric else list(range(len(values)))
    for lib in libs:
        if lib == OURS:
            continue
        xs, ys = [], []
        for x_at, (_, case) in zip(where, points):
            x = ratio(case.get(lib), case.get(OURS))
            if x is not None:
                xs.append(x_at)
                ys.append(x)
        if xs:
            ax.plot(xs, ys, marker="o", color=COLORS.get(lib, "gray"), label=lib)
    if numeric and min(values) > 0 and max(values) / min(values) >= 10:
        ax.set_xscale("log")
    ax.set_xticks(where, [f"{v:g}" if numeric else str(v) for v in values])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(axis)
    _ratio_axis(ax)
    ax.set_title(title, fontsize=9)
    return _svg(fig)


def _history_plot(history, op, mode, libs, cpu):
    """Ratio over time for an operation's base case, one line per library, from
    the runs on one CPU model: ratios differ between CPUs, and GitHub's runners
    come with several."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates
    import matplotlib.pyplot as plt
    series = defaultdict(list)
    for meta, rows in history:
        if meta["machine"].get("cpu") != cpu:
            continue
        base = {r["library"]: r for r in rows
                if r["op"] == op and r["mode"] == mode and r.get("label") == "base"
                and r["dtype"] == "Float64" and r["device"] == "cpu"}
        ours = base.get(OURS)
        if not ours or ours["status"] != "ok":
            continue
        for lib, r in base.items():
            x = ratio(r, ours) if lib != OURS else None
            if x is not None:
                series[lib].append((datetime.fromisoformat(meta["started"]), x))
    if not any(len(v) > 1 for v in series.values()):
        return ""
    fig, ax = plt.subplots(figsize=(3.4, 2.6), layout="constrained")
    for lib, points in series.items():
        points.sort()
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o",
                color=COLORS.get(lib, "gray"), label=lib)
    locator = matplotlib.dates.AutoDateLocator(maxticks=5)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(locator))
    _ratio_axis(ax)
    ax.set_title("base case over time, this CPU", fontsize=9)
    return _svg(fig)


def _code(text: str) -> str:
    """`x` as <code>x</code>, in text already escaped."""
    parts = text.split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def _md_table_to_html(md: str) -> str:
    out, in_table = [], False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set(line) <= set("|-"):
                continue
            tag = "th" if not in_table else "td"
            out.append("<tr>" + "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in cells) + "</tr>")
            if not in_table:
                out.insert(len(out) - 1, "<div class='scroll'><table>")
                in_table = True
        else:
            if in_table:
                out.append("</table></div>")
                in_table = False
            if line.startswith("### "):
                out.append(f"<h3>{html.escape(line[4:])}</h3>")
            elif line.startswith("## "):
                out.append(f"<h2>{html.escape(line[3:])}</h2>")
            elif line.startswith("- "):
                out.append(f"<p class='problem'>{_code(html.escape(line[2:]))}</p>")
            elif line.strip():
                out.append(f"<p>{html.escape(line).replace('**', '')}</p>")
    if in_table:
        out.append("</table></div>")
    return "\n".join(out)


METHOD = """Every library gets the same inputs (seeded Brownian paths), in Float64
unless the table says otherwise. Each result is checked before its time
counts: against iisignature for signatures and log-signatures, and against
the other libraries for kernels. A case's time is the minimum over repeated
calls after warm-up, within a time budget per case; one-off costs such as
compilation are excluded. Ratios compare libraries within the same run on
the same machine; absolute times from different machines are not comparable."""


def _short_label(cases):
    """Row labels for a group's table on the page: what differs from the base
    case (``N=100``), ``base`` for the base, a hand-picked case's name."""
    base = next((next(iter(c.values())) for c in cases.values()
                 if next(iter(c.values())).get("label") == "base"), None)

    def label(row):
        if base is None:
            return _params_text(row)
        diff = {k: v for k, v in row["params"].items() if base["params"].get(k) != v}
        if not diff:
            return "base"
        text = ", ".join(f"{k}={v}" for k, v in diff.items())
        name = row.get("label", "")
        return f"{name} ({text})" if name and not name.startswith("sweep") else text
    return label


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")


def gpu_text(m: dict) -> str:
    """The GPU, with what decides its speed and which cases fit."""
    details = [f"{m['gpu_memory']}" if m.get("gpu_memory") else None,
               f"power limit {m['gpu_power_limit']}" if m.get("gpu_power_limit")
               else f"power limit up to {m['gpu_max_power_limit']}"
               if m.get("gpu_max_power_limit") else None,
               f"max SM clock {m['gpu_max_sm_clock']}" if m.get("gpu_max_sm_clock") else None,
               f"driver {m['gpu_driver']}" if m.get("gpu_driver") else None]
    details = [d for d in details if d]
    return f"{m.get('gpu', '?')} GPU" + (f" ({', '.join(details)})" if details else "")


def is_gpu_run(rows) -> bool:
    """A run of the GPU suite: every case on the GPU."""
    return bool(rows) and all(r["device"] == "gpu" for r in rows)


def _slides(meta, rows, history, absolute, prefix=""):
    """One slide per benchmark: (title, body). The group with the base case
    gets a plot per sweep, and on CPU the base case's history."""
    libs = libraries(rows)
    slides = []
    for (op, mode, dtype, device), cases in _groups(rows).items():
        shown = _shown(cases, libs, absolute)
        if not shown:
            continue
        plots = []
        if any(r.get("label") == "base" for c in cases.values() for r in c.values()):
            plots = [_sweep_plot(f"varying {axis}", axis, points, libs)
                     for axis, points in _sweeps(cases).items()]
            if history and device == "cpu":
                plots.append(_history_plot(history, op, mode, libs, meta["machine"].get("cpu")))
        plots = [p for p in plots if p]
        table = _md_table_to_html("\n".join(_group_table(cases, shown, absolute,
                                                         _short_label(cases))))
        title = prefix + f"{op}, {mode}" + ("" if dtype == "Float64" else f", {dtype}")
        base = next((r for c in cases.values() for r in c.values()
                     if r.get("label") == "base"), None)
        body = (f"<p class='base'>Base case: {html.escape(_params_text(base))}. "
                "Each plot varies one parameter from it.</p>" if base and plots else "") \
            + (f"<div class='plots'>{''.join(plots)}</div>" if plots else "") \
            + f"<div class='table'>{table}</div>"
        slides.append((title, f"<div class='group'>{body}</div>"))
    return slides


def _gpu_overview(meta, rows, absolute) -> str:
    m = meta["machine"]
    summary = _md_table_to_html(markdown(meta, rows, absolute, tables=False).split("\n", 1)[1])
    return f"""<p>The signature-kernel Gram matrix on a GPU ({html.escape(gpu_text(m))}),
run on a laptop on {html.escape(meta['started'][:10])}: GitHub's runners have no GPU, so
this part is published from the latest such run, not from the weekly one. Every
library takes the same inputs, copied to the GPU before timing; a timed call
ends when the GPU's work does. Ratios are their time ÷ ours, both on the GPU.
Each library's version names the CUDA runtime it ran with.</p>
{summary}"""


def html_page(meta: dict, rows: list[dict], history=(), absolute: bool = False,
              gpu=None) -> str:
    """The page: a slideshow, an overview then one slide per benchmark (its plots,
    all the same size, beside its table), with contents on top; the arrow keys
    move between slides. ``gpu``, a GPU run's (meta, rows), adds its slides
    after the CPU's, labelled GPU."""
    libs = libraries(rows + (gpu[1] if gpu else []))
    slides = _slides(meta, rows, history, absolute)
    if gpu:
        slides += [("GPU", _gpu_overview(*gpu, absolute))] \
            + _slides(*gpu[:2], (), absolute, prefix="GPU: ")
    # Without the summary's heading: the slide has its own.
    overview = _md_table_to_html(markdown(meta, rows, absolute, tables=False).split("\n", 1)[1])
    overview = f"""<p>{html.escape(METHOD)}</p>
{overview}
<p>Ratios depend on the CPU, and GitHub's runners come with several: the history
plots show only runs on this one. Each slide is one benchmark; each of its plots
varies one parameter from the base case named on the slide.</p>
<p>Parameters: N points per path (M for the second path of a kernel), d the
path's dimension, m the truncation level, batch the paths per call (B1 and B2
on the two sides of a Gram matrix), dyadic_order the refinement of the
kernel's PDE grid, static_kernel the kernel applied to increments.</p>""" + (
        "<p>The GPU slides, after the CPU ones, come from a laptop run.</p>" if gpu else "")
    slides.insert(0, ("Overview", overview))
    nav = "".join(f'<a href="#{_slug(t)}">{html.escape(t)}</a>' for t, _ in slides)
    # data-slide, not id: an id would make the browser scroll to the slide.
    sections = "".join(f'<section data-slide="{_slug(t)}"><h2>{html.escape(t)}</h2>{b}</section>'
                       for t, b in slides)
    key = "".join(f'<span style="--c:{COLORS.get(lib, "gray")}">{html.escape(lib)}</span>'
                  for lib in libs if lib != OURS)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChenSignatures.jl benchmarks</title>
<style>
:root {{ --fg: #1f2328; --muted: #59636e; --line: #d0d7de; --bg: white; --problem: #9a3412;
        color-scheme: light; }}
:root.dark {{ --fg: #e6edf3; --muted: #9198a1; --line: #3d444d; --bg: #1f2424;
             --problem: #f0883e; color-scheme: dark; }}
html {{ background: var(--bg); }}
body {{ font-family: system-ui, sans-serif; max-width: 1500px; margin: 2rem auto; padding: 0 1rem;
       color: var(--fg); }}
h2 {{ font-size: 1.2rem; margin: .8rem 0; }}
.scroll {{ overflow-x: auto; max-width: 100%; }}
table {{ border-collapse: collapse; margin: 0 0 1rem; font-size: .85rem; }}
th, td {{ border: 1px solid var(--line); padding: .25rem .5rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
header {{ border-bottom: 1px solid var(--line); padding-bottom: .5rem; }}
nav {{ display: flex; flex-wrap: wrap; gap: .3rem; align-items: center; }}
nav a {{ padding: .15rem .5rem; border: 1px solid var(--line); border-radius: 1rem;
         font-size: .85rem; color: inherit; text-decoration: none; }}
nav a.current {{ background: var(--fg); color: var(--bg); border-color: var(--fg); }}
nav .hint {{ font-size: .8rem; color: var(--muted); margin-left: .5rem; }}
@media (hover: none) {{ nav .hint {{ display: none; }} }}
.key {{ display: flex; gap: 1.2rem; flex-wrap: wrap; font-size: .9rem; margin-top: .5rem; }}
.key span::before {{ content: ""; display: inline-block; width: .8rem; height: .8rem;
                     margin-right: .35rem; vertical-align: -.1rem; border-radius: 50%;
                     background: var(--c); }}
section:not(.current) {{ display: none; }}
.group {{ display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start; }}
.base {{ flex-basis: 100%; margin: 0; color: var(--muted); }}
/* Plots in 1, 2 or 3 columns by width, the table right after them. */
.plots {{ display: grid; grid-template-columns: 300px; gap: .5rem; }}
@media (min-width: 640px) {{ .plots {{ grid-template-columns: repeat(2, 300px); }} }}
@media (min-width: 1460px) {{ .plots {{ grid-template-columns: repeat(3, 300px); }} }}
.plots svg {{ width: 300px; height: auto; border-radius: 4px; }}
.problem {{ color: var(--problem); font-size: .85rem; }}
.embedded body {{ margin-top: 0; }}
.embedded h1 {{ display: none; }}
</style></head><body>
<h1>ChenSignatures.jl benchmarks</h1>
<header>
<nav>{nav}<span class="hint">← → to move</span></nav>
<div class="key">{key}</div>
</header>
{sections}
<script>
const root = document.documentElement;
// Embedded in the docs (docs/src/benchmarks.md): the docs page has the title,
// and its theme decides light or dark. Standalone, the system's setting does.
const embedded = window.self !== window.top;
if (embedded) root.classList.add("embedded");
function theme() {{
  let dark = matchMedia("(prefers-color-scheme: dark)").matches;
  try {{
    // Documenter has several themes, light and dark: go by its background,
    // which it sets on the root element.
    const d = window.parent.document;
    for (const el of [d.body, d.documentElement]) {{
      const [r, g, b, a = 1] = getComputedStyle(el).backgroundColor.match(/[\\d.]+/g).map(Number);
      if (embedded && a > 0) {{
        dark = 0.299 * r + 0.587 * g + 0.114 * b < 128;
        root.style.setProperty("--bg", `rgb(${{r}}, ${{g}}, ${{b}})`);  // the docs' own
      }}
    }}
  }} catch (e) {{}}
  root.classList.toggle("dark", dark);
}}
theme();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", theme);
try {{
  if (embedded) new MutationObserver(theme).observe(window.parent.document.documentElement,
                                                    {{attributes: true, attributeFilter: ["class"]}});
}} catch (e) {{}}

// Slides: the hash names the current one, so a slide can be linked to.
const slides = [...document.querySelectorAll("section")];
const links = [...document.querySelectorAll("nav a")];
function show() {{
  const name = location.hash.slice(1);
  const i = Math.max(0, slides.findIndex(s => s.dataset.slide === name));
  slides.forEach((s, j) => s.classList.toggle("current", j === i));
  links.forEach((a, j) => a.classList.toggle("current", j === i));
  return i;
}}
function go(i) {{
  i = Math.min(slides.length - 1, Math.max(0, i));
  // An absolute URL: Firefox resolves a relative one against the page that
  // called, which is the docs page when the keys are pressed there. Replaced,
  // not pushed: going through slides does not fill the browser's history.
  history.replaceState(null, "", new URL("#" + slides[i].dataset.slide, document.URL).href);
  show();
}}
window.benchmarksMove = by => go(show() + by);
links.forEach((a, i) => a.addEventListener("click", e => {{ e.preventDefault(); go(i); }}));
window.addEventListener("hashchange", show);
show();
document.addEventListener("keydown", e => {{
  if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
  if (e.key === "ArrowRight") benchmarksMove(1);
  else if (e.key === "ArrowLeft") benchmarksMove(-1);
  else return;
  e.preventDefault();
}});
</script>
</body></html>"""


def write(result_dir: Path, markdown_out: Path | None = None, html_out: Path | None = None,
          history_dir: Path | None = None, absolute: bool = False,
          public_out: Path | None = None) -> bool:
    meta, rows = load_run(result_dir)
    if public_out:
        public_out.mkdir(parents=True, exist_ok=True)
        (public_out / "run.json").write_text(json.dumps(meta, indent=2))
        (public_out / "results.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in public_rows(rows)))
    if markdown_out:
        markdown_out.write_text(markdown(meta, rows, absolute))
    if html_out:
        history = []
        if history_dir and history_dir.exists():
            for d in sorted(p for p in history_dir.iterdir() if (p / "run.json").exists()):
                history.append(load_run(d))
        # The GPU slides: this run if it is a GPU run, else the latest in the history.
        gpu_runs = sorted((r for r in history + [(meta, rows)] if is_gpu_run(r[1])),
                          key=lambda r: r[0]["started"])
        gpu = gpu_runs[-1] if gpu_runs else None
        if is_gpu_run(rows):
            # The CPU slides from the latest CPU run in the history, if any.
            cpu_runs = sorted((r for r in history if not is_gpu_run(r[1])),
                              key=lambda r: r[0]["started"])
            meta, rows = cpu_runs[-1] if cpu_runs else (meta, [])
        history = [r for r in history if not is_gpu_run(r[1])]
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(html_page(meta, rows, history, absolute, gpu))
    return not failed(rows, meta)
