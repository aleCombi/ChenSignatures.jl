"""The orchestrator side of the adapter protocol (see adapters/julia/adapter.jl)."""

import functools
import json
import os
import queue
import shutil
import signal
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

    def ooms(self) -> int:
        """Times the slice's own cap was hit (not an adapter's): the ``oom`` count
        in its ``memory.events.local``."""
        try:
            cgroup = subprocess.run(["systemctl", "--user", "show", "-P", "ControlGroup", self.name],
                                    capture_output=True, text=True, timeout=30).stdout.strip()
            events = (Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "memory.events.local").read_text()
            return int(dict(line.split() for line in events.splitlines())["oom"])
        except (OSError, KeyError, ValueError, subprocess.TimeoutExpired):
            return 0

    def close(self):
        for action in ("stop", "revert"):  # revert drops the slice's runtime drop-in
            subprocess.run(["systemctl", "--user", action, self.name], capture_output=True, timeout=60)


def _libraries() -> dict:
    with open(HARNESS / "libraries.toml", "rb") as f:
        return tomllib.load(f)


def registry() -> dict[str, list[str]]:
    return {name: spec["command"] for name, spec in _libraries().items()}


def implementations() -> dict[str, str]:
    """Library -> the implementation it runs: a wrapper and the library it wraps
    share one, so they are not independent checks of each other."""
    return {name: spec.get("implementation", name) for name, spec in _libraries().items()}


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
        # Its own process group: `uv run` starts the adapter as a child, which a
        # kill of the started process alone would leave running.
        self._proc = subprocess.Popen(
            self._command, cwd=HARNESS, env=env, text=True, bufsize=1, start_new_session=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._peak_fd: int | None = None
        self._lines: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        threading.Thread(target=self._pump, args=(self._proc.stdout, self._lines), daemon=True).start()
        threading.Thread(target=self._drain, daemon=True).start()
        hello = self._read(startup_timeout)
        if "hello" not in hello:
            raise AdapterError(f"{library}: expected a hello, got {hello}")
        self.version = hello["hello"]["version"]
        self.threads = hello["hello"].get("threads")
        self.cuda = hello["hello"].get("cuda")  # CUDA runtime version, where a GPU runs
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
                self._kill()  # busy, so it would not answer a quit either
                raise TimeoutError(f"{self.library}: no answer within {timeout:.0f} s")
            if line is None:
                self._died()
            # Anything but a protocol message is a library printing to stdout.
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and ("hello" in message or "status" in message):
                return message

    def _cgroup(self) -> Path | None:
        try:
            cgroup = Path(f"/proc/{self._proc.pid}/cgroup").read_text().strip().split("::", 1)[1]
        except (OSError, IndexError):
            return None
        root = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
        return root if self._capped and (root / "memory.current").exists() else None

    def reset_peak(self):
        """Start measuring the peak memory of the next case.

        Writing to an open ``memory.peak`` resets the peak seen through that
        file descriptor (Linux 6.12 and later); elsewhere no peak is recorded.
        """
        if self._peak_fd is not None:
            os.close(self._peak_fd)
            self._peak_fd = None
        root = self._cgroup()
        if root is not None:
            try:
                fd = os.open(root / "memory.peak", os.O_RDWR)
                os.write(fd, b"reset\n")
                self._peak_fd = fd
            except OSError:
                pass

    def memory_mb(self) -> dict:
        """Memory of the adapter's whole process tree (its scope, which the cap
        applies to, children included) now, and its peak since ``reset_peak``,
        in MB. Uncapped adapters are not measured."""
        root = self._cgroup()
        if root is None:
            return {}
        try:
            out = {"mem_mb": round(int((root / "memory.current").read_text()) / 2**20, 1)}
            if self._peak_fd is not None:
                os.lseek(self._peak_fd, 0, os.SEEK_SET)
                out["peak_mem_mb"] = round(int(os.read(self._peak_fd, 64)) / 2**20, 1)
            return out
        except (OSError, ValueError):
            return {}

    def alive(self) -> bool:
        return self._proc.poll() is None

    def supported(self, case) -> bool:
        """``supports[op]`` is {"modes", "dtypes", "devices"}, every combination
        supported, or a list of such tables."""
        s = self.supports.get(case.op) or []
        return any(case.mode in t["modes"] and case.dtype in t["dtypes"]
                   and case.device in t["devices"]
                   for t in (s if isinstance(s, list) else [s]))

    def run(self, request: dict, timeout: float) -> dict:
        try:
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._died()
        return self._read(timeout)

    def _kill(self):
        try:
            os.killpg(self._proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self._proc.wait()

    def _died(self):
        try:
            code = self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._kill()
            code = self._proc.wait()
        if self._capped and code in (-9, 137):  # SIGKILL: the scope's OOM killer
            raise OutOfMemory(f"{self.library} was killed at its memory limit")
        raise AdapterError(f"{self.library} exited (code {code}):\n" + "".join(self._stderr))

    def close(self):
        if self._peak_fd is not None:
            os.close(self._peak_fd)
            self._peak_fd = None
        if self._proc.poll() is None:
            try:
                self._proc.stdin.write(json.dumps({"quit": True}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                pass
        self._kill()  # whatever is left of its process group
