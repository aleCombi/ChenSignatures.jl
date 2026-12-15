"""sigkernel adapter (CPU for now): the untruncated signature kernel only.

sigkernel works on torch tensors for both modes; gradients use torch autograd.
Its ``compute_kernel`` takes a batch of path pairs; ``compute_Gram`` with
``sym=False`` the Gram matrix of two batches. ``max_batch`` is set to the whole
batch so the timing is not split into chunks.
"""

import importlib.metadata
import os
import sys
from pathlib import Path

import numpy as np
import sigkernel
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_protocol import serve  # noqa: E402

THREADS = int(os.environ.get("SIGBENCH_THREADS", "1"))
torch.set_num_threads(THREADS)
DTYPES = {"Float64": torch.float64, "Float32": torch.float32}
# Its CPU solver is compiled for float64 only, and its backward pass returns the
# gradient with respect to the first input only (the second is a constant).
SUPPORTS = {
    op: {"modes": ["forward", "gradient_first"], "dtypes": ["Float64"], "devices": ["cpu"]}
    for op in ("sig_kernel", "sig_gram")
}


def static_kernel(p):
    if p["static_kernel"] == "linear":
        return sigkernel.LinearKernel()
    if p["static_kernel"] == "rbf":
        # sigkernel's RBF is exp(-|a-b|^2 / sigma): its sigma is our 2 sigma^2.
        return sigkernel.RBFKernel(2 * p["sigma"] ** 2)
    raise ValueError(f"unknown static kernel {p['static_kernel']}")


def task(request):
    p, op, mode = request["params"], request["op"], request["mode"]
    dtype = DTYPES[request["dtype"]]

    def load(name):
        return torch.from_numpy(np.load(request["inputs"][name])).to(dtype)

    a, b = (load("x"), load("y")) if op == "sig_kernel" else (load("X"), load("Y"))
    k = sigkernel.SigKernel(static_kernel(p), p["dyadic_order"])
    big = max(a.shape[0], b.shape[0])
    if op == "sig_kernel":
        fn = lambda u, v: k.compute_kernel(u, v, max_batch=big)          # noqa: E731
    else:
        fn = lambda u, v: k.compute_Gram(u, v, sym=False, max_batch=big)  # noqa: E731
    if mode == "forward":
        def f():
            with torch.no_grad():
                return fn(a, b)
        return f, (lambda y: y.numpy())

    def g():
        u = a.detach().requires_grad_(True)
        fn(u, b).sum().backward()
        return u.grad

    return g, (lambda gr: gr.numpy().ravel())


if __name__ == "__main__":
    serve("sigkernel", importlib.metadata.version("sigkernel"), SUPPORTS, task, threads=THREADS)
