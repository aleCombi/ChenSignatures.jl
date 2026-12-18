"""sigkernel adapter: the untruncated signature kernel, forward only.

Its gradients are not benchmarked: they are wrong (docs/modules/benchmark.md).
Its ``compute_kernel`` takes a batch of path pairs; ``compute_Gram`` with
``sym=False`` the Gram matrix of two batches. ``max_batch`` is set to the whole
batch so the timing is not split into chunks. On the GPU (with the ``gpu``
extra, numba-cuda) it takes CUDA tensors, and a timed call waits for the GPU.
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
try:
    import numba.cuda
    import numba_cuda  # noqa: F401  the CUDA target, from the gpu extra
    GPU = torch.cuda.is_available()
except ImportError:
    GPU = False
# Its CPU solver is compiled for float64 only; its CUDA kernels take either.
SUPPORTS = {
    op: [{"modes": ["forward"], "dtypes": ["Float64"], "devices": ["cpu"]}]
    + ([{"modes": ["forward"], "dtypes": ["Float64", "Float32"], "devices": ["gpu"]}] if GPU else [])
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

    gpu = request["device"] == "gpu"

    def load(name):  # not timed
        x = torch.from_numpy(np.load(request["inputs"][name])).to(dtype)
        return x.cuda() if gpu else x

    a, b = (load("x"), load("y")) if op == "sig_kernel" else (load("X"), load("Y"))
    k = sigkernel.SigKernel(static_kernel(p), p["dyadic_order"])
    big = max(a.shape[0], b.shape[0])
    if op == "sig_kernel":
        fn = lambda u, v: k.compute_kernel(u, v, max_batch=big)          # noqa: E731
    else:
        fn = lambda u, v: k.compute_Gram(u, v, sym=False, max_batch=big)  # noqa: E731
    def f():
        with torch.no_grad():
            y = fn(a, b)
        if gpu:
            torch.cuda.synchronize()
        return y

    return f, (lambda y: y.cpu().numpy())


if __name__ == "__main__":
    # numba-cuda launches its kernels; torch allocates the arrays.
    cuda = ".".join(map(str, numba.cuda.runtime.get_version())) if GPU else None
    serve("sigkernel", importlib.metadata.version("sigkernel"), SUPPORTS, task, threads=THREADS,
          cuda=cuda)
