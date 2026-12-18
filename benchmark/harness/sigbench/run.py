"""The orchestrator: runs every case on every library and records the results.

Each case's inputs are written once and shared. Every library runs every case
it supports, the libraries taking turns case by case; then each output is
checked, against the operation's reference library or by consensus, before its
timing is accepted.
Results are JSON Lines, one row per case and library.
"""

import json
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import inputs as inputs_mod
from .adapters import Adapter, AdapterError, MemoryGroup, OutOfMemory, implementations, registry
from .cases import Case
from .ops import OPERATIONS, expected_shape

# Largest |output - reference| / max|reference| accepted, by dtype and mode
# (why these values: docs/modules/benchmark.md).
TOLERANCE = {("Float64", "forward"): 1e-9, ("Float64", "gradient"): 1e-5,
             ("Float32", "forward"): 1e-4, ("Float32", "gradient"): 1e-4}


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
    if info.get("gpu"):
        info.update(_gpu_details())
    return info


# What decides a GPU's speed and which cases fit, beyond its model name: a laptop
# model comes with different power limits. Laptops may report no current power
# limit, only the maximum.
GPU_DETAILS = {"gpu_memory": "memory.total", "gpu_power_limit": "power.limit",
               "gpu_max_power_limit": "power.max_limit", "gpu_max_sm_clock": "clocks.max.sm",
               "gpu_driver": "driver_version"}


def _gpu_details() -> dict:
    query = ",".join(GPU_DETAILS.values())
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    values = [v.strip() for v in out.splitlines()[0].split(",")] if out.strip() else []
    return {k: v for k, v in zip(GPU_DETAILS, values) if v and v != "[N/A]"}


def relative_error(y: np.ndarray, ref: np.ndarray) -> float:
    scale = float(np.max(np.abs(ref))) or 1.0
    return float(np.max(np.abs(y - ref))) / scale


def consensus(rows: list[dict], tolerance: float, implementation=lambda lib: lib) -> None:
    """Validate outputs against each other, for operations with no reference.

    Only agreement between different implementations counts: a library and
    its wrapper (``implementation`` maps both to the same name) are one vote.
    An output agreeing with another implementation's is ``ok``. One that
    agrees with none, while other implementations agree among themselves, is
    a ``mismatch``. When no two implementations agree it is ``disputed``: a
    disagreement no one can settle. With a single implementation the outputs
    stay ``unvalidated``.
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
                if err <= tolerance and implementation(a) != implementation(b):
                    agree[a].append(b)
                    agree[b].append(a)
    any_pair = any(agree.values())
    independent = len({implementation(lib) for lib in outputs}) >= 2
    for r in done:
        lib = r["library"]
        r["errors_vs"] = errors[lib]
        if not independent:
            continue
        if agree[lib]:
            r["status"], r["agrees_with"] = "ok", agree[lib]
            r["rel_error"] = min(errors[lib][o] for o in agree[lib])
        else:
            r["status"] = "mismatch" if any_pair else "disputed"
            r["rel_error"] = min(errors[lib].values())


class Runner:
    """Runs a suite in two phases.

    Execution: every library's adapter stays alive for the whole run, and the
    libraries take turns on each case, in an order that rotates from case to
    case. A case's timings are then taken within the same stretch of time, so
    a machine that slows down for a while (heat, a busy shared runner) shifts
    every library's time alike and the ratios hold. Each adapter is capped in
    memory (``memory_limit``), and all of them together (``total_memory_limit``).
    Validation: afterwards, from the outputs on disk.
    """

    def __init__(self, libraries: list[str], out: Path, threads: int, warmup: int,
                 repeats: int, budget: float, timeout: float, memory_limit: str | None = "8G",
                 total_memory_limit: str | None = "14G", log=print, times: bool = True):
        known = registry()
        unknown = [lib for lib in libraries if lib not in known]
        if unknown:
            raise ValueError(f"unknown libraries {unknown}; known: {sorted(known)}")
        self.commands = {lib: known[lib] for lib in libraries}
        self.implementation = implementations()
        self.out, self.threads, self.warmup, self.repeats = out, threads, warmup, repeats
        self.budget, self.timeout, self.memory_limit, self.log = budget, timeout, memory_limit, log
        self.total_memory_limit = total_memory_limit if memory_limit else None
        self.group: MemoryGroup | None = None
        self.times = times  # off on GitHub, whose logs are public: ratios only

    def _start(self, library: str) -> Adapter | Exception:
        self.log(f"  starting {library} ...")
        try:
            a = Adapter(library, self.commands[library], self.threads, startup_timeout=900,
                        memory_limit=self.memory_limit,
                        group=self.group.name if self.group else None)
            self.log(f"  {library} {a.version}")
            return a
        except (AdapterError, TimeoutError, OSError) as e:
            self.log(f"  {library} failed to start: {str(e).splitlines()[0]}")
            return e

    def _row(self, case: Case, library: str) -> dict:
        return {"case": case.id, "op": case.op, "mode": case.mode, "dtype": case.dtype,
                "device": case.device, "params": case.params, "label": case.label,
                "library": library}

    def _run_case(self, a: Adapter, case: Case) -> dict:
        row = {**self._row(case, a.library), "version": a.version, "threads": a.threads}
        if case.device == "gpu" and a.cuda:
            row["cuda"] = a.cuda
        if not a.supported(case):
            return {**row, "status": "unsupported"}
        inputs = inputs_mod.prepare(case, self.out / "inputs")
        output = self.out / "outputs" / f"{case.id.replace('/', '_')}.{a.library}.npy"
        output.parent.mkdir(parents=True, exist_ok=True)
        request = {"op": case.op, "mode": case.mode, "dtype": case.dtype, "device": case.device,
                   "params": case.params, "inputs": {k: str(v) for k, v in inputs.items()},
                   "output": str(output), "warmup": self.warmup, "repeats": self.repeats,
                   "budget_s": self.budget}
        group_ooms = self.group.ooms() if self.group else 0
        a.reset_peak()
        try:
            reply = a.run(request, self.timeout)
        except OutOfMemory as e:
            if self.group and self.group.ooms() > group_ooms:
                # The total cap, not its own: the harness's limits are too tight
                # for the libraries alive together, which is not this library's doing.
                return {**row, "status": "error",
                        "error": f"killed by the total memory cap ({self.total_memory_limit}) "
                                 f"while under its own ({self.memory_limit}): raise the total cap"}
            return {**row, "status": "oom", "error": f"{e} ({self.memory_limit})"}
        except TimeoutError as e:
            return {**row, "status": "timeout", "error": str(e)}
        except AdapterError as e:
            return {**row, "status": "error", "error": str(e)[:2000]}
        if reply["status"] == "oom":  # out of GPU memory, reported by the adapter
            return {**row, "status": "oom", "error": reply.get("error", "")[:2000]}
        if reply["status"] != "ok":
            return {**row, "status": "error", "error": reply.get("error", "")}
        times = reply["times_ms"]
        row.update(first_ms=reply["first_ms"], min_ms=min(times),
                   median_ms=statistics.median(times), repeats=len(times), **a.memory_mb())
        y = np.load(output)
        if case.mode != "forward":
            y = y.reshape(-1)  # gradients are compared flattened (ops.py)
            np.save(output, y)
        shape = expected_shape(case.op, case.mode, case.params)
        if y.shape != shape:
            return {**row, "status": "mismatch", "error": f"shape {y.shape}, expected {shape}"}
        return {**row, "status": "unvalidated", "output": str(output)}

    def _plan(self, cases: list[Case]) -> list[tuple[Case, list[str]]]:
        """Each case with the libraries that run it: the suite's cases on every
        library, plus the Float64 cases that a reference library's checks of
        lower precisions need, on that library alone."""
        plan, ids = [(c, list(self.commands)) for c in cases], {c.id for c in cases}
        for c in cases:
            ref = OPERATIONS[c.op].reference
            if ref in self.commands and c.dtype != "Float64":
                r = Case(c.op, c.params, c.mode, "Float64", "cpu", "reference")
                if r.id not in ids:
                    ids.add(r.id)
                    plan.append((r, [ref]))
        return plan

    def execute(self, cases: list[Case], partial) -> list[dict]:
        adapters = {lib: self._start(lib) for lib in self.commands}
        rows = []
        try:
            for i, (case, libs) in enumerate(self._plan(cases), 1):
                k = i % len(libs)
                for lib in libs[k:] + libs[:k]:  # rotate who goes first
                    a, restarted = adapters[lib], False
                    if isinstance(a, Adapter) and not a.alive():
                        # Killed while idle, by the total cap if nothing else: the caps
                        # are too tight. An error on this case, and a fresh process.
                        adapters[lib] = a = self._start(lib)
                        restarted = True
                        row = {**self._row(case, lib), "status": "error",
                               "error": "the adapter died while idle, killed by the total "
                                        f"memory cap ({self.total_memory_limit}) or otherwise"}
                    elif isinstance(a, Exception):
                        row = {**self._row(case, lib), "status": "error",
                               "error": f"adapter did not start: {a}"}
                    else:
                        row = self._run_case(a, case)
                    rows.append(row)
                    partial.write(json.dumps(row) + "\n")
                    partial.flush()
                    shown = (f"{row['min_ms']:.3f} ms, mem {row.get('mem_mb')} MB"
                             if "min_ms" in row and self.times else row.get("error", "")[:80])
                    self.log(f"  [{i}] {lib:<18} {row['status']:<12} {case.id}  {shown}")
                    if (row["status"] in ("oom", "timeout", "error") and isinstance(a, Adapter)
                            and not restarted):
                        a.close()
                        adapters[lib] = self._start(lib)  # a fresh process for the next case
        finally:
            for a in adapters.values():
                if isinstance(a, Adapter):
                    a.close()
        return rows

    def validate(self, cases: list[Case], rows: list[dict]) -> list[dict]:
        by_case: dict[str, dict[str, dict]] = {}
        for r in rows:
            by_case.setdefault(r["case"], {})[r["library"]] = r
        results = []
        for case in cases:
            libs = by_case.get(case.id, {})
            ref = OPERATIONS[case.op].reference
            tol = TOLERANCE[(case.dtype, case.mode)]
            if ref == "consensus":
                consensus(list(libs.values()), tol, lambda lib: self.implementation.get(lib, lib))
            else:
                ref_id = Case(case.op, case.params, case.mode, "Float64", "cpu").id
                ref_row = by_case.get(ref_id, {}).get(ref)
                ref_out = np.load(ref_row["output"]) \
                    if ref_row and ref_row["status"] in ("unvalidated", "ok") else None
                for lib, r in libs.items():
                    if r["status"] != "unvalidated":
                        continue
                    if lib == ref and case.dtype == "Float64":
                        r["status"], r["reference"] = "ok", True
                    elif ref_out is not None:
                        r["rel_error"] = relative_error(np.load(r["output"]), ref_out)
                        r["status"] = "ok" if r["rel_error"] <= tol else "mismatch"
            results += [libs[lib] for lib in self.commands if lib in libs]
        return results

    def run(self, cases: list[Case]) -> Path:
        self.out.mkdir(parents=True, exist_ok=True)
        meta = {"started": datetime.now(timezone.utc).isoformat(), "machine": machine(),
                "threads": self.threads, "warmup": self.warmup, "repeats": self.repeats,
                "budget_s": self.budget, "timeout_s": self.timeout,
                "memory_limit": self.memory_limit, "total_memory_limit": self.total_memory_limit}
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))
        if self.total_memory_limit:
            self.group = MemoryGroup(self.total_memory_limit)
        try:
            with open(self.out / "results.partial.jsonl", "w") as partial:
                rows = self.execute(cases, partial)
        finally:
            if self.group:
                self.group.close()
        results_path = self.out / "results.jsonl"
        with open(results_path, "w") as f:
            for row in self.validate(cases, rows):
                f.write(json.dumps(row) + "\n")
        (self.out / "results.partial.jsonl").unlink()
        return results_path
