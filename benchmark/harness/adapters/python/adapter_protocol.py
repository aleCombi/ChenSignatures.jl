"""The adapter side of the protocol, shared by every Python adapter.

An adapter calls ``serve(library, version, supports, task)``. ``task(request)``
does the setup for one case (outside the timed region) and returns ``(f, out)``:
``f()`` is the timed call, and ``out(result)`` turns its result into the
output array, (batch, L) for a forward pass or (batch, N, d) for a gradient.
The protocol itself is described in adapters/julia/adapter.jl.
"""

import gc
import json
import os
import sys
import time
import traceback

import numpy as np


def _reply(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def fit(first_ms: float, warmup: int, repeats: int, budget_ms: float) -> tuple[int, int]:
    """Warm-up and repeat counts that fit the case's time budget.

    A slow call gets fewer of each, down to no warm-up and one timed call, so
    a slow library costs at most about two calls per case.
    """
    fits = int(budget_ms // max(first_ms, 1e-6))
    return min(warmup, fits // 4), max(1, min(repeats, fits - min(warmup, fits // 4)))


def _run(request: dict, task) -> dict:
    f, out = task(request)
    t0 = time.perf_counter()
    y = f()
    first = (time.perf_counter() - t0) * 1e3
    # The first call can include one-off costs (chen-signatures starts Julia on
    # it); a second call estimates the cost, as in the Julia adapter.
    t0 = time.perf_counter()
    f()
    estimate = (time.perf_counter() - t0) * 1e3
    warmup, repeats = fit(estimate, request["warmup"], request["repeats"], request["budget_s"] * 1e3)
    for _ in range(warmup):
        f()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        f()
        times.append((time.perf_counter() - t0) * 1e3)
    np.save(request["output"], np.asarray(out(y), dtype=np.float64))
    return {"status": "ok", "first_ms": first, "times_ms": times}


def serve(library: str, version: str, supports: dict, task, threads: int | None = None,
          cuda: str | None = None) -> None:
    """``cuda``: the CUDA runtime version the library runs GPU cases with, if any."""
    _reply({"hello": {"library": library, "version": version, "threads": threads,
                      "supports": supports, "cuda": cuda}})
    while True:
        # Starting Julia inside the process (chen-signatures does) switches
        # stdin to non-blocking, and a non-blocking read of an empty pipe
        # looks like end of input; restore blocking before every read.
        os.set_blocking(sys.stdin.fileno(), True)
        line = sys.stdin.readline()
        if not line:
            break
        if not line.strip():
            continue
        request = json.loads(line)
        if request.get("quit"):
            break
        try:
            result = _run(request, task)
        except Exception as e:  # reported to the orchestrator, which records it
            # Out of GPU memory: the library's limit at this size, like the memory cap.
            status = "oom" if type(e).__name__ == "OutOfMemoryError" else "error"
            result = {"status": status,
                      "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"}
        _release_gpu()
        _reply(result)


def _release_gpu() -> None:
    """Return this case's cached GPU memory: the adapters share one GPU."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()
