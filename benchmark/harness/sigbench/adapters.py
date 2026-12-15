"""The orchestrator side of the adapter protocol (see adapters/julia/adapter.jl)."""

import json
import os
import queue
import subprocess
import threading
import tomllib
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]


def registry() -> dict[str, list[str]]:
    with open(HARNESS / "libraries.toml", "rb") as f:
        return {name: spec["command"] for name, spec in tomllib.load(f).items()}


class AdapterError(Exception):
    pass


class Adapter:
    """A running adapter process, one per library for the whole run."""

    def __init__(self, library: str, command: list[str], threads: int, startup_timeout: float):
        self.library = library
        self._command = [part.replace("{threads}", str(threads)) for part in command]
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
                raise AdapterError(f"{self.library} exited:\n{''.join(self._stderr)}")
            line = line.strip()
            if line.startswith("{"):  # anything else is a library printing to stdout
                return json.loads(line)

    def supported(self, case) -> bool:
        s = self.supports.get(case.op)
        return bool(s) and case.mode in s["modes"] and case.dtype in s["dtypes"] \
            and case.device in s["devices"]

    def run(self, request: dict, timeout: float) -> dict:
        try:
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._proc.wait(timeout=10)
            raise AdapterError(f"{self.library} exited (code {self._proc.returncode}):\n"
                               + "".join(self._stderr))
        return self._read(timeout)

    def close(self):
        if self._proc.poll() is None:
            try:
                self._proc.stdin.write(json.dumps({"quit": True}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
