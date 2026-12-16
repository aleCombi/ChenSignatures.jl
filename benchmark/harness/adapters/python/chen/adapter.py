"""chen-signatures adapter: ChenSignatures.jl through its Python wrapper.

The NumPy API takes Julia's layout, (N, d, batch); the conversion from the
harness's (batch, N, d) is setup, outside the timed region. Gradients go
through ``chen.torch``, which is batch-first, as its users would call it.
A release whose ``sig_kernel`` takes a batch of pairs gets one call; an older
one computes one pair, and a batch of pairs is a loop, as a user would write it.
"""

import inspect
import os
import sys
from pathlib import Path

THREADS = int(os.environ.get("SIGBENCH_THREADS", "1"))
os.environ["CHEN_JULIA_THREADS"] = str(THREADS)  # read when Julia starts

import chen  # noqa: E402
import chen.torch as ct  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_protocol import serve  # noqa: E402

torch.set_num_threads(THREADS)
BATCHED_KERNEL = "threaded" in inspect.signature(chen.sig_kernel).parameters
DTYPES = {"Float64": np.float64, "Float32": np.float32}
SUPPORTS = {
    op: {"modes": ["forward", "gradient"], "dtypes": ["Float64", "Float32"], "devices": ["cpu"]}
    for op in ("sig", "logsig")
} | {
    op: {"modes": ["forward", "gradient"], "dtypes": ["Float64", "Float32"], "devices": ["cpu"]}
    for op in ("sig_kernel", "sig_gram")
}


def julia_layout(a):  # (batch, N, d) -> (N, d, batch)
    return np.ascontiguousarray(a.transpose(1, 2, 0))


def static_kernel(p):
    if p["static_kernel"] == "linear":
        return chen.LinearKernel()
    if p["static_kernel"] == "rbf":
        return chen.RBFKernel(p["sigma"])  # same convention as the harness
    raise ValueError(f"unknown static kernel {p['static_kernel']}")


def grad(fn, inputs):
    tensors = [torch.from_numpy(a) for a in inputs]

    def f():
        vs = [t.detach().requires_grad_(True) for t in tensors]
        fn(*vs).sum().backward()
        return [v.grad for v in vs]

    return f, (lambda g: np.concatenate([t.numpy().ravel() for t in g]))


def task(request):
    p, op, mode = request["params"], request["op"], request["mode"]
    dtype = DTYPES[request["dtype"]]

    def load(name):
        return np.ascontiguousarray(np.load(request["inputs"][name]), dtype=dtype)

    if op in ("sig", "logsig"):
        x = load("path")
        if op == "logsig":
            basis = chen.prepare_logsig(p["d"], p["m"])  # setup, not timed
        if mode == "forward":
            X = julia_layout(x)
            if op == "sig":
                return (lambda: chen.sig(X, p["m"])), (lambda y: y.T)
            return (lambda: chen.logsig(X, basis)), (lambda y: y.T)
        fn = (lambda v: ct.sig(v, p["m"])) if op == "sig" else (lambda v: ct.logsig(v, basis))
        return grad(fn, [x])

    kw = {"dyadic_order": p["dyadic_order"], "static_kernel": static_kernel(p)}
    a, b = (load("x"), load("y")) if op == "sig_kernel" else (load("X"), load("Y"))
    if op == "sig_kernel" and not BATCHED_KERNEL:
        if mode == "forward":
            return (lambda: np.array([chen.sig_kernel(a[i], b[i], **kw) for i in range(len(a))])), \
                (lambda y: y)
        # unbind, whose backward stacks once, rather than u[i], whose backward
        # builds a full-size tensor per pair.
        fn = lambda u, v: torch.stack([ct.sig_kernel(p, q, **kw)  # noqa: E731
                                       for p, q in zip(u.unbind(0), v.unbind(0))])
        return grad(fn, [a, b])
    if mode == "forward":
        A, B = julia_layout(a), julia_layout(b)
        f = chen.sig_kernel if op == "sig_kernel" else chen.sig_gram
        return (lambda: f(A, B, **kw)), (lambda y: y)
    f = ct.sig_kernel if op == "sig_kernel" else ct.sig_gram
    fn = lambda u, v: f(u, v, **kw)  # noqa: E731
    return grad(fn, [a, b])


if __name__ == "__main__":
    serve("chen-signatures", chen.__version__, SUPPORTS, task, threads=THREADS)
