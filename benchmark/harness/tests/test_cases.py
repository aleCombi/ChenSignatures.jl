import numpy as np
import pytest

from sigbench import cases, inputs
from sigbench.ops import logsig_length, sig_length

SUITE = {
    "sig": {
        "base": {"N": 100, "d": 3, "m": 4, "batch": 2, "modes": ["forward", "gradient"]},
        "sweep": {"m": [2, 4, 6]},
        "case": [{"name": "tiny", "N": 5, "batch": 1}],
    }
}


def test_lengths():
    assert sig_length(3, 4) == 3 + 9 + 27 + 81
    assert logsig_length(3, 4) == 32
    assert logsig_length(2, 5) == 2 + 1 + 2 + 3 + 6


def test_expansion_counts_base_once():
    ids = [c.id for c in cases.expand(SUITE)]
    # base, m=2, m=6 (m=4 is the base), tiny: four parameter sets, two modes each
    assert len(ids) == len(set(ids)) == 8
    assert ids[0] == "sig/N=100/d=3/m=4/batch=2/forward/Float64/cpu"


def test_ids_stable_when_cases_are_added():
    before = {c.id for c in cases.expand(SUITE)}
    bigger = {"sig": {**SUITE["sig"], "sweep": {"m": [2, 4, 6, 8]}}}
    assert before <= {c.id for c in cases.expand(bigger)}


@pytest.mark.parametrize("bad", [
    {"sig": {"sweep": {"m": [2]}}},                                        # no base
    {"sig": {"base": {"N": 10, "d": 2, "m": 2}}},                          # missing batch
    {"sig": {"base": {"N": 10, "d": 2, "m": 2, "batch": 1, "q": 1}}},      # unknown key
    {"sig": {"base": {"N": 10, "d": 2, "m": 2, "batch": 1, "modes": ["backward"]}}},
    {"nope": {"base": {}}},
])
def test_invalid_suites_are_rejected(bad):
    with pytest.raises(ValueError):
        cases.expand(bad)


def test_inputs_shared_across_dtypes_and_reproducible(tmp_path):
    f64 = cases.expand(SUITE)[0]
    f32 = cases.Case(f64.op, f64.params, f64.mode, "Float32", f64.device)
    a = np.load(inputs.prepare(f64, tmp_path / "a")["path"])
    b = np.load(inputs.prepare(f64, tmp_path / "b")["path"])
    c = np.load(inputs.prepare(f32, tmp_path / "c")["path"])
    assert a.shape == (2, 100, 3) and np.array_equal(a, b)
    assert c.dtype == np.float32 and np.allclose(a, c, atol=1e-6)
    assert np.all(a[:, 0, :] == 0)


def test_budget_fit():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters" / "python"))
    from adapter_protocol import fit
    assert fit(0.1, 3, 10, 2000) == (3, 10)     # fast: everything fits
    assert fit(500, 3, 10, 2000) == (1, 3)      # slow: fewer of each
    assert fit(5000, 3, 10, 2000) == (0, 1)     # slower than the budget: one timed call


def _rows(tmp_path, outputs):
    rows = []
    for lib, y in outputs.items():
        path = tmp_path / f"{lib}.npy"
        np.save(path, np.asarray(y, dtype=float))
        rows.append({"library": lib, "status": "unvalidated", "output": str(path)})
    return {r["library"]: r for r in rows}, rows


def test_consensus(tmp_path):
    from sigbench.run import consensus
    by, rows = _rows(tmp_path, {"a": [1.0, 2.0], "b": [1.0, 2.0 + 1e-12], "c": [1.0, 2.5]})
    consensus(rows, 1e-9)
    assert by["a"]["status"] == by["b"]["status"] == "ok"
    assert by["c"]["status"] == "mismatch"          # the two others agree
    by, rows = _rows(tmp_path, {"a": [1.0], "b": [2.0]})
    consensus(rows, 1e-9)
    assert by["a"]["status"] == by["b"]["status"] == "disputed"
    by, rows = _rows(tmp_path, {"a": [1.0]})
    consensus(rows, 1e-9)
    assert by["a"]["status"] == "unvalidated"


def test_public_rows_carry_ratios_not_times():
    from sigbench.report import OURS, TIMES, public_rows, ratio
    row = lambda lib, ms, status="ok": {  # noqa: E731
        "case": "c", "library": lib, "status": status, "min_ms": ms, "median_ms": ms,
        "first_ms": ms, "mem_mb": 1.0, "output": "/x.npy"}
    rows = [row(OURS, 2.0), row("other", 5.0), row("broken", 1.0, "mismatch")]
    pub = public_rows(rows)
    assert all(not set(TIMES) & r.keys() and "output" not in r for r in pub)
    assert pub[1]["ratio"] == 2.5 and "ratio" not in pub[0] and "ratio" not in pub[2]
    assert ratio(pub[1], pub[0]) == ratio(rows[1], rows[0]) == 2.5


def test_consensus_counts_one_implementation_once(tmp_path):
    from sigbench.run import consensus
    impl = {"jl": "chen", "py": "chen"}.get
    same = lambda lib: impl(lib, lib)  # noqa: E731
    # Our two front ends agree with each other only: nothing independent confirms them.
    by, rows = _rows(tmp_path, {"jl": [1.0, 2.0], "py": [1.0, 2.0]})
    consensus(rows, 1e-9, same)
    assert by["jl"]["status"] == by["py"]["status"] == "unvalidated"
    # An independent library disagreeing with both: no two implementations agree.
    by, rows = _rows(tmp_path, {"jl": [1.0, 2.0], "py": [1.0, 2.0], "other": [1.0, 2.5]})
    consensus(rows, 1e-9, same)
    assert {r["status"] for r in rows} == {"disputed"}
    # An independent library agreeing: all ok.
    by, rows = _rows(tmp_path, {"jl": [1.0, 2.0], "py": [1.0, 2.0], "other": [1.0, 2.0]})
    consensus(rows, 1e-9, same)
    assert {r["status"] for r in rows} == {"ok"}
