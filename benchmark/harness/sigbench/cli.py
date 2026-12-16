"""Command line: ``sigbench run SUITE`` and ``sigbench cases SUITE``."""

import argparse
import json
import os
import signal
from datetime import datetime
from pathlib import Path

from . import cases as cases_mod
from .adapters import registry
from .run import Runner

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _summary(results: Path, times: bool = True) -> str:
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    libraries = list(dict.fromkeys(r["library"] for r in rows))
    width = max(len(c) for c in (r["case"] for r in rows)) + 2
    lines = ["case".ljust(width) + "".join(lib[:22].rjust(24) for lib in libraries)]
    for case in dict.fromkeys(r["case"] for r in rows):
        cells = {r["library"]: r for r in rows if r["case"] == case}
        out = case.ljust(width)
        for lib in libraries:
            r = cells.get(lib, {})
            mark = {"ok": "", "unvalidated": " ?", "mismatch": " MISMATCH", "disputed": " DISPUTED"}.get(r.get("status"))
            if "min_ms" in r and mark is not None and times:
                out += f"{r['min_ms']:.3f} ms{mark}".rjust(24)
            else:
                out += r.get("status", "-").rjust(24)
        lines.append(out)
    lines.append(("\nmin over repeats; " if times else "\n")
                 + "? = nothing to check against; "
                 "DISPUTED = no two libraries agree")
    return "\n".join(lines)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sigbench")
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cases", help="list the cases a suite expands to")
    c.add_argument("suite")
    r = sub.add_parser("run", help="run a suite")
    r.add_argument("suite")
    r.add_argument("--libraries", default=",".join(registry()),
                   help="comma-separated, from libraries.toml (default: all)")
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--warmup", type=int, default=3)
    r.add_argument("--repeats", type=int, default=1000,
                   help="most timed calls per case; the time budget usually stops first")
    r.add_argument("--budget", type=float, default=2.0,
                   help="seconds of timed calls per case and library; slow calls get fewer repeats")
    r.add_argument("--timeout", type=float, default=600,
                   help="seconds before a case is abandoned and its adapter restarted")
    r.add_argument("--memory-limit", default="8G",
                   help="memory cap per adapter process (systemd MemoryMax, e.g. 8G); a case "
                        "beyond it is recorded as oom. 'none' disables the cap")
    r.add_argument("--total-memory-limit", default="14G",
                   help="memory cap on all adapters together: they stay alive side by side "
                        "for the whole run. 'none' disables it")
    r.add_argument("--no-times", action="store_true",
                   help="log statuses without times or memory (for public CI logs)")
    r.add_argument("--out", help="results folder (default: benchmark/results/<timestamp>)")
    rep = sub.add_parser("report", help="write the Markdown summary and HTML page of a run")
    rep.add_argument("results", help="a run's results folder")
    rep.add_argument("--markdown", help="write the Markdown summary here")
    rep.add_argument("--html", help="write the HTML page here")
    rep.add_argument("--history", help="folder of past runs, for the over-time charts")
    rep.add_argument("--absolute", action="store_true",
                     help="show our absolute times too (local reports; never published)")
    rep.add_argument("--public", help="write the run here as published: ratios, no times")
    args = parser.parse_args(argv)

    if args.command == "report":
        from . import report
        ok = report.write(Path(args.results), Path(args.markdown) if args.markdown else None,
                          Path(args.html) if args.html else None,
                          Path(args.history) if args.history else None, args.absolute,
                          Path(args.public) if args.public else None)
        if not ok:
            print("problems found: see the summary")
            raise SystemExit(1)
        return

    cases = cases_mod.load(args.suite)
    if args.command == "cases":
        for case in cases:
            print(case.id, f"({case.label})" if case.label else "")
        print(f"{len(cases)} cases")
        return
    out = Path(args.out) if args.out else RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S")
    runner = Runner([lib.strip() for lib in args.libraries.split(",")], out.resolve(),
                    args.threads, args.warmup, args.repeats, args.budget, args.timeout,
                    None if args.memory_limit.lower() == "none" else args.memory_limit,
                    None if args.total_memory_limit.lower() == "none" else args.total_memory_limit,
                    times=not args.no_times)
    # A cancelled job or a timeout sends SIGTERM: exit through the cleanup (the
    # adapters, the memory slice) as for Ctrl-C, instead of dying on the spot.
    signal.signal(signal.SIGTERM, _interrupt)
    results = runner.run(cases)
    print()
    print(_summary(results, times=not args.no_times))
    print(f"\nresults: {os.path.relpath(results)}")


if __name__ == "__main__":
    main()
