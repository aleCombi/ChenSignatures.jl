"""Operations: what is computed, defined once for every library.

An operation names its parameters, builds its inputs from them, and states the
shape of its output. Every operation runs in two modes: ``forward``, and
``gradient``, the gradient of ``sum(output)`` with respect to the input path,
returned with the input's shape.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

MODES = ("forward", "gradient")
DTYPES = {"Float64": np.float64, "Float32": np.float32}
DEVICES = ("cpu", "gpu")


def sig_length(d: int, m: int) -> int:
    return sum(d**k for k in range(1, m + 1))


def _mobius(n: int) -> int:
    result, k, x = 1, 2, n
    while k * k <= x:
        if x % k == 0:
            x //= k
            if x % k == 0:
                return 0
            result = -result
        k += 1
    return -result if x > 1 else result


def logsig_length(d: int, m: int) -> int:
    """Number of Lyndon words of length 1..m over d letters (Witt's formula)."""
    total = 0
    for k in range(1, m + 1):
        total += sum(_mobius(k // q) * d**q for q in range(1, k + 1) if k % q == 0) // k
    return total


def brownian(rng: np.random.Generator, batch: int, N: int, d: int) -> np.ndarray:
    """Brownian paths on [0, 1], shape (batch, N, d): N points, N-1 increments."""
    steps = rng.standard_normal((batch, N - 1, d)) / np.sqrt(N - 1)
    paths = np.zeros((batch, N, d))
    paths[:, 1:, :] = np.cumsum(steps, axis=1)
    return paths


@dataclass(frozen=True)
class Operation:
    name: str
    params: tuple[str, ...]
    output_shape: Callable[[dict], tuple[int, ...]]
    reference: str  # library whose output the others are checked against

    def inputs(self, params: dict, rng: np.random.Generator, dtype) -> dict[str, np.ndarray]:
        p = params
        return {"path": brownian(rng, p["batch"], p["N"], p["d"]).astype(dtype)}


OPERATIONS = {
    "sig": Operation(
        name="sig",
        params=("N", "d", "m", "batch"),
        output_shape=lambda p: (p["batch"], sig_length(p["d"], p["m"])),
        reference="iisignature",
    ),
    "logsig": Operation(
        name="logsig",
        params=("N", "d", "m", "batch"),
        output_shape=lambda p: (p["batch"], logsig_length(p["d"], p["m"])),
        reference="iisignature",
    ),
}


def expected_shape(op: str, mode: str, params: dict) -> tuple[int, ...]:
    if mode == "gradient":
        return (params["batch"], params["N"], params["d"])
    return OPERATIONS[op].output_shape(params)
