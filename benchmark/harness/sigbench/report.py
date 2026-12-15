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
        out[lib] = {"version": next((r.get("version") for r in mine if r.get("version")), "?"),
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


def markdown(meta: dict, rows: list[dict], absolute: bool = False) -> str:
    libs = libraries(rows)
    m = meta["machine"]
    cap = meta.get("memory_limit")
    lines = [f"## Benchmarks: {meta['started'][:16].replace('T', ' ')} UTC", "",
             *(["**This run was cut short: the rows below are those it got to, "
                "not validated.**", ""] if meta.get("partial") else []),
             f"{m.get('cpu', '?')}, {meta['threads']} thread(s); min over repeats"
             + (f"; memory capped at {cap} per library." if cap else "."), "",
             "| Library | Version | ok | mismatch | error / timeout | out of memory | unsupported |",
             "|---|---|---|---|---|---|---|"]
    for lib, s in _status_table(rows).items():
        c = s["counts"]
        lines.append(f"| {lib} | {s['version']} | {c.get('ok', 0)} | {c.get('mismatch', 0)} | "
                     f"{c.get('error', 0) + c.get('timeout', 0)} | {c.get('oom', 0)} | "
                     f"{c.get('unsupported', 0)} |")
    problems = [(lib, s["first_problem"]) for lib, s in _status_table(rows).items()
                if s["first_problem"]]
    if problems:
        lines += ["", "**Problems** (first per library):", ""]
        for lib, r in problems:
            detail = (r.get("error") or f"relative error {r.get('rel_error', '?'):.2e}")
            detail = str(detail).strip().splitlines()[0][:200]
            lines.append(f"- {lib}, `{r['case']}`: {r['status']}: {detail}")
    lines += ["", (f"Cells: our time, and for other libraries their time ÷ ours "
                   if absolute else "Cells: each library's time ÷ ours ")
              + f"(above 1: {OURS} is faster), on this run's machine.", ""]
    for (op, mode, dtype, device), cases in _groups(rows).items():
        shown = [lib for lib in libs if any(lib in c and c[lib]["status"] != "unsupported"
                                            for c in cases.values())
                 and (absolute or lib != OURS)]
        if not shown:
            continue
        lines += [f"### {op}, {mode}, {dtype}, {device}", "",
                  "| case | " + " | ".join(shown) + " |", "|---" * (len(shown) + 1) + "|"]
        for case in cases.values():
            any_row = next(iter(case.values()))
            ours = case.get(OURS)
            lines.append(f"| {_params_text(any_row)} | "
                         + " | ".join(_cell(case.get(lib), ours, absolute) for lib in shown) + " |")
        lines.append("")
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
        axes[axis] = sorted(uniq.items())
    return axes


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    text = buf.getvalue()
    return text[text.index("<svg"):]


def _ratio_axis(ax):
    """Log y-axis of ratios, labelled 0.5×, 1×, 2× rather than in powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.8), max(hi, 1.25))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("their time ÷ ours")


def _sweep_plot(title, axis, points, libs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for lib in libs:
        if lib == OURS:
            continue
        xs, ys = [], []
        for value, case in points:
            x = ratio(case.get(lib), case.get(OURS))
            if x is not None:
                xs.append(value)
                ys.append(x)
        if xs:
            ax.plot(xs, ys, marker="o", color=COLORS.get(lib, "gray"), label=lib)
    values = [v for v, _ in points]
    if min(values) > 0 and max(values) / min(values) >= 20:
        ax.set_xscale("log")
    ax.set_xticks(values, [f"{v:g}" for v in values])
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
                series[lib].append((meta["started"][:16].replace("T", " "), x))
    if not any(len(v) > 1 for v in series.values()):
        return ""
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for lib, points in series.items():
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o",
                color=COLORS.get(lib, "gray"), label=lib)
    _ratio_axis(ax)
    ax.set_title("base case over time, this CPU", fontsize=9)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    return _svg(fig)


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
                out.insert(len(out) - 1, "<table>")
                in_table = True
        else:
            if in_table:
                out.append("</table>")
                in_table = False
            if line.startswith("### "):
                out.append(f"<h3>{html.escape(line[4:])}</h3>")
            elif line.startswith("## "):
                out.append(f"<h2>{html.escape(line[3:])}</h2>")
            elif line.startswith("- "):
                out.append(f"<p class='problem'>{html.escape(line[2:])}</p>")
            elif line.strip():
                out.append(f"<p>{html.escape(line).replace('**', '')}</p>")
    if in_table:
        out.append("</table>")
    return "\n".join(out)


METHOD = """Every library gets the same inputs (seeded Brownian paths), in Float64
unless the table says otherwise. Each result is checked before its time
counts: against iisignature for signatures and log-signatures, and against
the other libraries for kernels. A case's time is the minimum over repeated
calls after warm-up, within a time budget per case; one-off costs such as
compilation are excluded. Ratios compare libraries within the same run on
the same machine; absolute times from different machines are not comparable."""


def html_page(meta: dict, rows: list[dict], history=(), absolute: bool = False) -> str:
    libs = libraries(rows)
    parts = []
    groups = _groups(rows)
    for (op, mode, dtype, device), cases in groups.items():
        if dtype != "Float64" or device != "cpu":
            continue
        plots = [_sweep_plot(f"varying {axis}", axis, points, libs)
                 for axis, points in _sweeps(cases).items()]
        hist = _history_plot(history, op, mode, libs, meta["machine"].get("cpu")) if history else ""
        if plots or hist:
            parts.append(f"<h3>{html.escape(op)}, {html.escape(mode)}</h3><div class='plots'>"
                         + "".join(plots) + hist + "</div>")
    body = _md_table_to_html(markdown(meta, rows, absolute))
    key = "".join(f'<span style="--c:{COLORS.get(lib, "gray")}">{html.escape(lib)}</span>'
                  for lib in libs if lib != OURS)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChenSignatures.jl benchmarks</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem;
       color: #1f2328; }}
table {{ border-collapse: collapse; margin: .5rem 0 1.5rem; font-size: .85rem; }}
th, td {{ border: 1px solid #d0d7de; padding: .25rem .5rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.plots {{ display: flex; flex-wrap: wrap; gap: .8rem; }}
.plots svg {{ width: 255px; height: auto; }}
.problem {{ color: #9a3412; font-size: .85rem; }}
.key {{ display: flex; gap: 1.2rem; flex-wrap: wrap; font-size: .9rem; position: sticky; top: 0;
        background: white; padding: .4rem 0; border-bottom: 1px solid #d0d7de; }}
.key span::before {{ content: ""; display: inline-block; width: .8rem; height: .8rem;
                     margin-right: .35rem; vertical-align: -.1rem; border-radius: 50%;
                     background: var(--c); }}
</style></head><body>
<h1>ChenSignatures.jl benchmarks</h1>
<p>{html.escape(METHOD)}</p>
<h2>Sweeps</h2>
<p>Measured on {html.escape(meta["machine"].get("cpu", "?"))}, {meta["threads"]} thread(s),
{html.escape(meta["started"][:10])}. Ratios depend on the CPU, and GitHub's runners come with
several: the history plots show only runs on this one.</p>
<p>Each plot varies one parameter around the base case; above the line, {OURS} is faster.</p>
<div class="key">{key}</div>
{''.join(parts)}
{body}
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
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(html_page(meta, rows, history, absolute))
    return not failed(rows, meta)
