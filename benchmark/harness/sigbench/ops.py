"""Operations: what is computed, defined once for every library.

An operation names its parameters, builds its inputs from them, and states the
shape of its output. Every operation runs in two modes: ``forward``, and
``gradient``, the gradient of ``sum(output)`` with respect to every input. A
gradient is returned flattened: the gradients with respect to each input, in the
order of ``inputs``, each in C order of that input's shape, concatenated.

Paths are (batch, N, d) arrays. The kernel operations use a static kernel,
``static_kernel = "linear"`` or ``"rbf"``; ``sigma`` is the RBF length scale,
κ(a, b) = exp(-|a - b|² / 2σ²), and is ignored by the linear kernel.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

# gradient_first: the gradient with respect to the first input only, the others
# held constant (e.g. generated paths against fixed data in an MMD loss).
MODES = ("forward", "gradient", "gradient_first")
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


def _path(p, rng):
    return {"path": brownian(rng, p["batch"], p["N"], p["d"])}


def _pairs(p, rng):
    return {"x": brownian(rng, p["batch"], p["N"], p["d"]),
            "y": brownian(rng, p["batch"], p["M"], p["d"])}


def _batches(p, rng):
    return {"X": brownian(rng, p["B1"], p["N"], p["d"]),
            "Y": brownian(rng, p["B2"], p["N"], p["d"])}


@dataclass(frozen=True)
class Operation:
    name: str
    params: tuple[str, ...]
    make_inputs: Callable
    output_shape: Callable[[dict], tuple[int, ...]]
    # Library whose output the others are checked against, or "consensus": an
    # output is accepted when it agrees with another library's (see run.py).
    reference: str

    def inputs(self, params: dict, rng: np.random.Generator, dtype) -> dict[str, np.ndarray]:
        return {k: v.astype(dtype) for k, v in self.make_inputs(params, rng).items()}

    def input_shapes(self, params: dict) -> dict[str, tuple[int, ...]]:
        rng = np.random.default_rng(0)
        return {k: v.shape for k, v in self.make_inputs(params, rng).items()}



KERNEL_PARAMS = ("dyadic_order", "static_kernel", "sigma")

OPERATIONS = {
    "sig": Operation(
        name="sig",
        params=("N", "d", "m", "batch"),
        make_inputs=_path,
        output_shape=lambda p: (p["batch"], sig_length(p["d"], p["m"])),
        reference="iisignature",
    ),
    "logsig": Operation(
        name="logsig",
        params=("N", "d", "m", "batch"),
        make_inputs=_path,
        output_shape=lambda p: (p["batch"], logsig_length(p["d"], p["m"])),
        reference="iisignature",
    ),
    # The untruncated (PDE) signature kernel of `batch` pairs of paths x[i], y[i].
    "sig_kernel": Operation(
        name="sig_kernel",
        params=("N", "M", "d", "batch") + KERNEL_PARAMS,
        make_inputs=_pairs,
        output_shape=lambda p: (p["batch"],),
        reference="consensus",
    ),
    # The Gram matrix K[i, j] = k(X[i], Y[j]) of the untruncated kernel.
    "sig_gram": Operation(
        name="sig_gram",
        params=("N", "d", "B1", "B2") + KERNEL_PARAMS,
        make_inputs=_batches,
        output_shape=lambda p: (p["B1"], p["B2"]),
        reference="consensus",
    ),
}


def expected_shape(op: str, mode: str, params: dict) -> tuple[int, ...]:
    if mode in ("gradient", "gradient_first"):
        shapes = list(OPERATIONS[op].input_shapes(params).values())
        if mode == "gradient_first":
            shapes = shapes[:1]
        return (sum(int(np.prod(s)) for s in shapes),)
    return OPERATIONS[op].output_shape(params)
