import io
import re

from sigbench import report, run
from sigbench.adapters import Adapter
from sigbench.cases import Case

META = {"started": "2026-01-03T00:00:00+00:00", "machine": {"cpu": "CPU A"}, "threads": 1}


def row(lib, ms, status="ok", label="base", **params):
    p = {"N": 100, "d": 3, **params}
    case = "sig/" + "/".join(f"{k}={v}" for k, v in p.items()) + "/forward/Float64/cpu"
    return {"case": case, "op": "sig", "mode": "forward", "dtype": "Float64", "device": "cpu",
            "params": p, "label": label, "library": lib, "status": status, "version": "1",
            "min_ms": ms, "median_ms": ms, "first_ms": ms, "repeats": 50, "mem_mb": 10}


def test_public_rows_carry_ratios_and_no_times():
    rows = report.public_rows([row(report.OURS, 2.0), row("pySigLib", 3.0)])
    assert all(not set(report.TIMES) & set(r) for r in rows)
    assert rows[1]["ratio"] == 1.5
    # published rows published again (the publish job re-sanitises the artifact)
    assert report.public_rows(rows)[1]["ratio"] == 1.5


def test_problem_without_detail():
    rows = [row(report.OURS, 1.0), {**row("pySigLib", 1.0), "status": "error", "error": ""}]
    assert "no detail" in report.markdown(META, rows)


def test_unvalidated_rows_are_counted():
    md = report.markdown(META, [row(report.OURS, 1.0, status="unvalidated")])
    assert "| unchecked |" in md and f"| {report.OURS} | 1 | 0 | 1 |" in md


def test_page_with_a_text_sweep_and_history_in_order():
    rows = [row(report.OURS, 1.0), row("pySigLib", 2.0),
            row(report.OURS, 1.0, label="sweep d", d="rbf"),
            row("pySigLib", 2.0, label="sweep d", d="rbf")]
    def at(day, libs):
        return ({**META, "started": f"2026-01-0{day}T00:00:00+00:00"},
                report.public_rows([r for r in rows[:2] if r["library"] in libs]))
    # pySigLib missing from the first run: its dates must still come out in order
    history = [at(1, {report.OURS}), at(4, {report.OURS, "pySigLib"}),
               at(2, {report.OURS, "pySigLib"})]
    page = report.html_page(META, report.public_rows(rows), history)
    assert page.count("<svg") == 2  # the sweep over d, and the history
    assert re.search(r"Base case: N=100, d=3\.", page)
    assert "min_ms" not in page


class FakeAdapter(Adapter):
    def __init__(self, library, alive=True):
        self.library, self._alive, self.closed = library, alive, False

    def alive(self):
        return self._alive

    def close(self):
        self.closed = True


def test_adapter_dead_while_idle_is_an_error(tmp_path):
    runner = run.Runner.__new__(run.Runner)
    runner.commands = {"pySigLib": None}
    runner.total_memory_limit, runner.times, runner.log = "12G", False, lambda *a: None
    started = []

    def start(lib):
        started.append(lib)
        return FakeAdapter(lib, alive=len(started) != 1)  # the first one dies while idle
    runner._start = start
    runner._plan = lambda cases: [(c, ["pySigLib"]) for c in cases]
    runner._run_case = lambda a, case: {**runner._row(case, a.library), "status": "ok"}
    cases = [Case("sig", {"N": n, "d": 3, "m": 4, "batch": 1}, "forward", "Float64", "cpu", "") for n in (1, 2)]
    rows = runner.execute(cases, io.StringIO())
    assert [r["status"] for r in rows] == ["error", "ok"]
    assert "died while idle" in rows[0]["error"]
    assert started == ["pySigLib", "pySigLib"]  # restarted once, not twice
