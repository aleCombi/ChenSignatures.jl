"""Reports from results: a Markdown summary and a static HTML page.

Ratios are another library's time divided by ours (ChenSignatures.jl), each
measured in the same run, so above 1 means we are faster. Only validated
results (status ``ok``) are compared; anything else is shown as its status.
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
    meta = json.loads((directory / "run.json").read_text())
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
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


def known_mismatches() -> dict[str, set[str]]:
    """Modes in which a library's results are known to be wrong (libraries.toml)."""
    import tomllib
    from .adapters import HARNESS
    with open(HARNESS / "libraries.toml", "rb") as f:
        return {lib: set(spec.get("known_mismatch", {}).get("modes", []))
                for lib, spec in tomllib.load(f).items()}


def problems(rows) -> list[dict]:
    """Rows worth reporting: errors, timeouts, out-of-memory, disputes, new mismatches."""
    known = known_mismatches()
    return [r for r in rows if r["status"] in ("error", "timeout", "oom", "disputed")
            or (r["status"] == "mismatch" and r["mode"] not in known.get(r["library"], set()))]


def failed(rows) -> bool:
    """A run fails on any problem but running out of memory, which is a
    library's limit at that size (recorded and reported), not a breakage."""
    return any(r["status"] != "oom" for r in problems(rows))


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


def _cell(cell, ours):
    if not cell:
        return "–"
    if cell["status"] != "ok":
        return cell["status"]
    if ours and ours.get("status") == "ok" and cell["library"] != OURS:
        return f"{cell['min_ms'] / ours['min_ms']:.2f}×"
    return f"{cell['min_ms']:.3g} ms"


def markdown(meta: dict, rows: list[dict]) -> str:
    libs = libraries(rows)
    m = meta["machine"]
    cap = meta.get("memory_limit")
    lines = [f"## Benchmarks: {meta['started'][:16].replace('T', ' ')} UTC", "",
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
    known = {lib: modes for lib, modes in known_mismatches().items() if modes}
    if known:
        lines += ["", "Known wrong results, reported as mismatch: " + "; ".join(
            f"{lib} in {', '.join(sorted(m))}" for lib, m in known.items()) + "."]
    lines += ["", f"Cells: our time, and for other libraries their time ÷ ours "
              f"(above 1: {OURS} is faster).", ""]
    for (op, mode, dtype, device), cases in _groups(rows).items():
        shown = [lib for lib in libs if any(lib in c and c[lib]["status"] != "unsupported"
                                            for c in cases.values())]
        if not shown:
            continue
        lines += [f"### {op}, {mode}, {dtype}, {device}", "",
                  "| case | " + " | ".join(shown) + " |", "|---" * (len(shown) + 1) + "|"]
        for case in cases.values():
            any_row = next(iter(case.values()))
            ours = case.get(OURS)
            lines.append(f"| {_params_text(any_row)} | "
                         + " | ".join(_cell(case.get(lib), ours) for lib in shown) + " |")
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
            ours, theirs = case.get(OURS), case.get(lib)
            if ours and theirs and ours["status"] == theirs["status"] == "ok":
                xs.append(value)
                ys.append(theirs["min_ms"] / ours["min_ms"])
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


def _history_plot(history, op, mode, libs):
    """Ratio over time for an operation's base case, one line per library."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = defaultdict(list)
    for meta, rows in history:
        base = {r["library"]: r for r in rows
                if r["op"] == op and r["mode"] == mode and r.get("label") == "base"
                and r["dtype"] == "Float64" and r["device"] == "cpu"}
        ours = base.get(OURS)
        if not ours or ours["status"] != "ok":
            continue
        for lib, r in base.items():
            if lib != OURS and r["status"] == "ok":
                series[lib].append((meta["started"][:10], r["min_ms"] / ours["min_ms"]))
    if not any(len(v) > 1 for v in series.values()):
        return ""
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for lib, points in series.items():
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o",
                color=COLORS.get(lib, "gray"), label=lib)
    _ratio_axis(ax)
    ax.set_title("base case over time", fontsize=9)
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


def html_page(meta: dict, rows: list[dict], history=()) -> str:
    libs = libraries(rows)
    parts = []
    groups = _groups(rows)
    for (op, mode, dtype, device), cases in groups.items():
        if dtype != "Float64" or device != "cpu":
            continue
        plots = [_sweep_plot(f"varying {axis}", axis, points, libs)
                 for axis, points in _sweeps(cases).items()]
        hist = _history_plot(history, op, mode, libs) if history else ""
        if plots or hist:
            parts.append(f"<h3>{html.escape(op)}, {html.escape(mode)}</h3><div class='plots'>"
                         + "".join(plots) + hist + "</div>")
    body = _md_table_to_html(markdown(meta, rows))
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
<p>Each plot varies one parameter around the base case; above the line, {OURS} is faster.</p>
<div class="key">{key}</div>
{''.join(parts)}
{body}
</body></html>"""


def write(result_dir: Path, markdown_out: Path | None = None, html_out: Path | None = None,
          history_dir: Path | None = None) -> bool:
    meta, rows = load_run(result_dir)
    if markdown_out:
        markdown_out.write_text(markdown(meta, rows))
    if html_out:
        history = []
        if history_dir and history_dir.exists():
            for d in sorted(p for p in history_dir.iterdir() if (p / "run.json").exists()):
                history.append(load_run(d))
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(html_page(meta, rows, history))
    return not failed(rows)
