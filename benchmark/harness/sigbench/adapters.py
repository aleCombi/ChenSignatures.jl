"""The orchestrator side of the adapter protocol (see adapters/julia/adapter.jl)."""

import functools
import json
import os
import queue
import shutil
import subprocess
import threading
import tomllib
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]


class AdapterError(Exception):
    pass


class OutOfMemory(AdapterError):
    pass


@functools.cache
def memory_wrapper(limit: str | None, group: str | None = None) -> list[str] | None:
    """A command prefix that caps an adapter's memory, or None if unavailable.

    Each adapter runs in its own systemd scope with ``MemoryMax`` and no swap:
    a case that outgrows the cap gets its adapter killed by the kernel, inside
    that scope only, and is recorded as ``oom``, instead of exhausting the
    machine's memory. With ``group``, the scope goes in that slice, whose own
    cap (see ``MemoryGroup``) bounds all the adapters together.
    """
    if not limit or shutil.which("systemd-run") is None:
        return None
    prefix = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
              *([f"--slice={group}"] if group else []),
              "-p", f"MemoryMax={limit}", "-p", "MemorySwapMax=0", "--"]
    try:
        ok = subprocess.run(prefix + ["true"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return prefix if ok else None


class MemoryGroup:
    """A systemd slice capping the memory of all the run's adapters together.

    Adapters stay alive side by side for the whole run, so the cap per adapter
    alone would allow their sum; the slice's cap bounds the total.
    """

    def __init__(self, limit: str):
        self.name = f"sigbench-{os.getpid()}.slice"
        self.limit = limit
        done = subprocess.run(["systemctl", "--user", "set-property", "--runtime", self.name,
                               f"MemoryMax={limit}", "MemorySwapMax=0"],
                              capture_output=True, text=True, timeout=30)
        if done.returncode != 0:
            raise AdapterError(f"cannot cap total memory at {limit}: {done.stderr.strip()}")

    def close(self):
        subprocess.run(["systemctl", "--user", "stop", self.name], capture_output=True, timeout=60)


def registry() -> dict[str, list[str]]:
    with open(HARNESS / "libraries.toml", "rb") as f:
        return {name: spec["command"] for name, spec in tomllib.load(f).items()}


class Adapter:
    """A running adapter process, one per library for the whole run."""

    def __init__(self, library: str, command: list[str], threads: int, startup_timeout: float,
                 memory_limit: str | None = None, group: str | None = None):
        self.library = library
        self._command = [part.replace("{threads}", str(threads)) for part in command]
        self._capped = False
        if memory_limit:
            prefix = memory_wrapper(memory_limit, group)
            if prefix is None:
                raise AdapterError(f"cannot cap memory at {memory_limit}: systemd-run --user "
                                   "--scope is not available here (use --memory-limit none)")
            self._command = prefix + self._command
            self._capped = True
        env = {**os.environ, "SIGBENCH_THREADS": str(threads), "OMP_NUM_THREADS": str(threads),
               "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
        self._proc = subprocess.Popen(
            self._command, cwd=HARNESS, env=env, text=True, bufsize=1,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._lines: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        threading.Thread(target=self._pump, args=(self._proc.stdout, self._lines), daemon=True).start()
        threading.Thread(target=self._drain, daemon=True).start()
        hello = self._read(startup_timeout)
        if "hello" not in hello:
            raise AdapterError(f"{library}: expected a hello, got {hello}")
        self.version = hello["hello"]["version"]
        self.threads = hello["hello"].get("threads")
        self.supports = hello["hello"]["supports"]

    @staticmethod
    def _pump(stream, lines):
        for line in stream:
            lines.put(line)
        lines.put(None)

    def _drain(self):
        for line in self._proc.stderr:
            self._stderr = (self._stderr + [line])[-40:]

    def _read(self, timeout: float) -> dict:
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                self.close()
                raise TimeoutError(f"{self.library}: no answer within {timeout:.0f} s")
            if line is None:
                self._died()
            line = line.strip()
            if line.startswith("{"):  # anything else is a library printing to stdout
                return json.loads(line)

    def memory_mb(self) -> dict:
        """Memory of the adapter's whole process tree now, and its peak so far, in MB.

        Read from its cgroup (the systemd scope of a capped adapter, which is
        what the cap applies to, children included); without a cap, from the
        started process alone.
        """
        try:
            cgroup = Path(f"/proc/{self._proc.pid}/cgroup").read_text().strip().split("::", 1)[1]
            root = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
            if self._capped and (root / "memory.current").exists():
                mb = lambda f: round(int((root / f).read_text()) / 2**20, 1)  # noqa: E731
                return {"mem_mb": mb("memory.current"),
                        "peak_mem_mb": mb("memory.peak") if (root / "memory.peak").exists() else None}
            fields = dict(line.split(":", 1) for line in
                          Path(f"/proc/{self._proc.pid}/status").read_text().splitlines() if ":" in line)
            return {"mem_mb": round(int(fields["VmRSS"].split()[0]) / 1024, 1),
                    "peak_mem_mb": round(int(fields["VmHWM"].split()[0]) / 1024, 1)}
        except (OSError, IndexError, KeyError, ValueError):
            return {}

    def alive(self) -> bool:
        return self._proc.poll() is None

    def supported(self, case) -> bool:
        s = self.supports.get(case.op)
        return bool(s) and case.mode in s["modes"] and case.dtype in s["dtypes"] \
            and case.device in s["devices"]

    def run(self, request: dict, timeout: float) -> dict:
        try:
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._died()
        return self._read(timeout)

    def _died(self):
        try:
            code = self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            code = self._proc.wait()
        if self._capped and code in (-9, 137):  # SIGKILL: the scope's OOM killer
            raise OutOfMemory(f"{self.library} was killed at its memory limit")
        raise AdapterError(f"{self.library} exited (code {code}):\n" + "".join(self._stderr))

    def close(self):
        if self._proc.poll() is None:
            try:
                self._proc.stdin.write(json.dumps({"quit": True}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
                self._proc.wait()
