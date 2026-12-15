"""The orchestrator: runs every case on every library and records the results.

For each case the inputs are written once; the operation's reference library
runs first, and every other library's output is checked against it before its
timing is accepted. Results are JSON Lines, one row per case and library.
"""

import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import inputs as inputs_mod
from .adapters import Adapter, AdapterError, registry
from .cases import Case
from .ops import OPERATIONS, expected_shape

# Largest |output - reference| / max|reference| accepted, by dtype and mode.
# A tolerance catches wrong results; it does not rank precision (the error is
# recorded either way). Gradients are looser because the reference is less
# precise there: against ForwardDiff, iisignature's sig gradient is off by
# about 3e-8 (N=200, d=3, m=4) and its logsig gradient by about 2e-6 (N=1000,
# d=5, m=2), where ChenSignatures and pySigLib are within 1e-14 (2026-12-15).
TOLERANCE = {("Float64", "forward"): 1e-9, ("Float64", "gradient"): 1e-5,
             ("Float32", "forward"): 1e-4, ("Float32", "gradient"): 1e-4}
TOLERANCE.update({(dt, "gradient_first"): TOLERANCE[(dt, "gradient")]
                  for dt in ("Float64", "Float32")})


def machine() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        info["cpu"] = platform.processor()
    info["cpus"] = len(__import__("os").sched_getaffinity(0))
    for key, cmd in {"power_profile": ["powerprofilesctl", "get"],
                     "gpu": ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]}.items():
        try:
            info[key] = subprocess.run(cmd, capture_output=True, text=True,
                                       timeout=10).stdout.strip() or None
        except (OSError, subprocess.TimeoutExpired):
            info[key] = None
    return info


def relative_error(y: np.ndarray, ref: np.ndarray) -> float:
    scale = float(np.max(np.abs(ref))) or 1.0
    return float(np.max(np.abs(y - ref))) / scale


def consensus(rows: list[dict], tolerance: float) -> None:
    """Validate outputs against each other, for operations with no reference.

    An output agreeing with at least one other library's is ``ok``. One that
    agrees with none, while some other libraries agree among themselves, is a
    ``mismatch``. When no two outputs agree it is ``disputed``: a disagreement
    no one can settle. A lone output stays ``unvalidated``.
    """
    done = [r for r in rows if r["status"] == "unvalidated"]
    outputs = {r["library"]: np.load(r["output"]) for r in done}
    agree = {lib: [] for lib in outputs}
    errors = {lib: {} for lib in outputs}
    for a in outputs:
        for b in outputs:
            if a < b:
                scale = max(float(np.max(np.abs(outputs[a]))), float(np.max(np.abs(outputs[b])))) or 1.0
                err = float(np.max(np.abs(outputs[a] - outputs[b]))) / scale
                errors[a][b] = errors[b][a] = err
                if err <= tolerance:
                    agree[a].append(b)
                    agree[b].append(a)
    any_pair = any(agree.values())
    for r in done:
        lib = r["library"]
        r["errors_vs"] = errors[lib]
        if len(outputs) < 2:
            continue
        if agree[lib]:
            r["status"], r["agrees_with"] = "ok", agree[lib]
            r["rel_error"] = min(errors[lib][o] for o in agree[lib])
        else:
            r["status"] = "mismatch" if any_pair else "disputed"
            r["rel_error"] = min(errors[lib].values())


def _order(libraries: list[str], case: Case) -> list[str]:
    ref = OPERATIONS[case.op].reference
    return sorted(libraries, key=lambda lib: lib != ref)


class Runner:
    def __init__(self, libraries: list[str], out: Path, threads: int, warmup: int,
                 repeats: int, budget: float, timeout: float, log=print):
        known = registry()
        unknown = [lib for lib in libraries if lib not in known]
        if unknown:
            raise ValueError(f"unknown libraries {unknown}; known: {sorted(known)}")
        self.commands = {lib: known[lib] for lib in libraries}
        self.out, self.threads, self.warmup, self.repeats = out, threads, warmup, repeats
        self.budget, self.timeout, self.log = budget, timeout, log
        self.adapters: dict[str, Adapter | Exception] = {}

    def adapter(self, library: str) -> Adapter | Exception:
        a = self.adapters.get(library)
        if a is None:
            self.log(f"  starting {library} ...")
            try:
                a = Adapter(library, self.commands[library], self.threads, startup_timeout=900)
                self.log(f"  {library} {a.version}")
            except (AdapterError, TimeoutError, OSError) as e:
                a = e
                self.log(f"  {library} failed to start: {str(e).splitlines()[0]}")
            self.adapters[library] = a
        return a

    def run_case(self, case: Case, library: str, inputs: dict, ref_output) -> dict:
        row = {"case": case.id, "op": case.op, "mode": case.mode, "dtype": case.dtype,
               "device": case.device, "params": case.params, "label": case.label,
               "library": library}
        a = self.adapter(library)
        if isinstance(a, Exception):
            return {**row, "status": "error", "error": f"adapter did not start: {a}"}
        row["version"], row["threads"] = a.version, a.threads
        if not a.supported(case):
            return {**row, "status": "unsupported"}
        output = self.out / "outputs" / f"{case.id.replace('/', '_')}.{library}.npy"
        output.parent.mkdir(parents=True, exist_ok=True)
        request = {"op": case.op, "mode": case.mode, "dtype": case.dtype, "device": case.device,
                   "params": case.params, "inputs": {k: str(v) for k, v in inputs.items()},
                   "output": str(output), "warmup": self.warmup, "repeats": self.repeats,
                   "budget_s": self.budget}
        try:
            reply = a.run(request, self.timeout)
        except (TimeoutError, AdapterError) as e:
            self.adapters.pop(library, None)  # restarted for the next case
            return {**row, "status": "timeout" if isinstance(e, TimeoutError) else "error",
                    "error": str(e)[:2000]}
        if reply["status"] != "ok":
            return {**row, "status": "error", "error": reply.get("error", "")}
        times = reply["times_ms"]
        row.update(first_ms=reply["first_ms"], min_ms=min(times),
                   median_ms=statistics.median(times), repeats=len(times))
        y = np.load(output)
        if case.mode != "forward":
            y = y.reshape(-1)  # gradients are compared flattened (ops.py)
            np.save(output, y)
        shape = expected_shape(case.op, case.mode, case.params)
        if y.shape != shape:
            return {**row, "status": "mismatch", "error": f"shape {y.shape}, expected {shape}"}
        if ref_output is None:
            return {**row, "status": "unvalidated", "output": str(output)}
        err = relative_error(y, ref_output)
        status = "ok" if err <= TOLERANCE[(case.dtype, case.mode)] else "mismatch"
        return {**row, "status": status, "rel_error": err, "output": str(output)}

    def reference_output(self, case: Case, inputs: dict, results: list[dict]):
        """The reference library's output for this case, computed in Float64."""
        ref = OPERATIONS[case.op].reference
        if ref not in self.commands:
            return None
        if case.dtype == "Float64":
            row = next((r for r in results if r["library"] == ref), None)
        else:  # check lower precision against the reference's Float64 result
            ref_case = Case(case.op, case.params, case.mode, "Float64", "cpu")
            ref_inputs = inputs_mod.prepare(ref_case, self.out / "inputs")
            row = self.run_case(ref_case, ref, ref_inputs, None)
        if row and row["status"] == "unvalidated":
            return np.load(row["output"])
        return None

    def run(self, cases: list[Case]) -> Path:
        self.out.mkdir(parents=True, exist_ok=True)
        results_path = self.out / "results.jsonl"
        meta = {"started": datetime.now(timezone.utc).isoformat(), "machine": machine(),
                "threads": self.threads, "warmup": self.warmup, "repeats": self.repeats,
                "budget_s": self.budget, "timeout_s": self.timeout}
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))
        with open(results_path, "w") as f:
            for i, case in enumerate(cases, 1):
                self.log(f"[{i}/{len(cases)}] {case.id}")
                inputs = inputs_mod.prepare(case, self.out / "inputs")
                rows, ref_output = [], None
                ref = OPERATIONS[case.op].reference
                for library in _order(list(self.commands), case):
                    if ref == "consensus":
                        row = self.run_case(case, library, inputs, None)
                    elif library == ref and case.dtype == "Float64":
                        row = self.run_case(case, library, inputs, None)
                        if row["status"] == "unvalidated":
                            ref_output = np.load(row["output"])
                            row["status"], row["reference"] = "ok", True
                    else:
                        if ref_output is None and case.dtype != "Float64":
                            ref_output = self.reference_output(case, inputs, rows)
                        row = self.run_case(case, library, inputs, ref_output)
                    rows.append(row)
                    shown = f"{row['min_ms']:.3f} ms" if "min_ms" in row else ""
                    self.log(f"    {library:<20} {row['status']:<12} {shown}")
                if ref == "consensus":
                    consensus(rows, TOLERANCE[(case.dtype, case.mode)])
                    for row in rows:
                        self.log(f"    {row['library']:<20} -> {row['status']}")
                for row in rows:
                    f.write(json.dumps(row) + "\n")
                f.flush()
        for a in self.adapters.values():
            if isinstance(a, Adapter):
                a.close()
        return results_path
