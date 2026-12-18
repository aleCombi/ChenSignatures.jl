"""pySigLib adapter.

Forward passes use pySigLib's NumPy API. Gradients go through its PyTorch
autograd API, as its users would call them; the forward pass is inside the
timed region, as for every library. ``log_sig`` uses ``method=2``, the
Lyndon basis that matches iisignature's (pySigLib's default, ``method=1``,
returns Lyndon-word coefficients in a different basis). On the GPU (with the
``gpu`` extra, pysiglib-cuda), the kernels take CUDA tensors, and a timed call
waits for the GPU.
"""

import importlib.metadata
import os
import sys
from pathlib import Path

import numpy as np
import pysiglib
import pysiglib.torch_api as pt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_protocol import serve  # noqa: E402

THREADS = int(os.environ.get("SIGBENCH_THREADS", "1"))
torch.set_num_threads(THREADS)
DTYPES = {"Float64": np.float64, "Float32": np.float32}
try:
    import pysiglib_cuda  # noqa: F401  the CUDA plugin, from the gpu extra
    GPU = ["gpu"] if torch.cuda.is_available() else []
except ImportError:
    GPU = []
SUPPORTS = {
    op: {"modes": ["forward", "gradient"], "dtypes": ["Float64", "Float32"], "devices": ["cpu"]}
    for op in ("sig", "logsig")
} | {
    op: {"modes": ["forward", "gradient"], "dtypes": ["Float64", "Float32"],
         "devices": ["cpu"] + GPU}
    for op in ("sig_kernel", "sig_gram")
}


def static_kernel(p):
    if p["static_kernel"] == "linear":
        return pysiglib.LinearKernel()
    if p["static_kernel"] == "rbf":
        # pySigLib's RBF is exp(-|a-b|^2 / sigma): its sigma is our 2 sigma^2.
        return pysiglib.RBFKernel(2 * p["sigma"] ** 2)
    raise ValueError(f"unknown static kernel {p['static_kernel']}")


def kernel_task(request, load):
    p, op, mode = request["params"], request["op"], request["mode"]
    a, b = (load("x"), load("y")) if op == "sig_kernel" else (load("X"), load("Y"))
    kw = {"dyadic_order": p["dyadic_order"], "static_kernel": static_kernel(p), "n_jobs": THREADS}
    if request["device"] == "gpu":
        return gpu_kernel_task(op, mode, a, b, kw)
    if mode == "forward":
        fn = pysiglib.sig_kernel if op == "sig_kernel" else pysiglib.sig_kernel_gram
        return (lambda: fn(a, b, **kw)), (lambda y: y)
    tfn = pt.sig_kernel if op == "sig_kernel" else pt.sig_kernel_gram
    at, bt = torch.from_numpy(a), torch.from_numpy(b)

    def f():
        u, v = at.detach().requires_grad_(True), bt.detach().requires_grad_(True)
        tfn(u, v, **kw).sum().backward()
        return u.grad, v.grad

    return f, (lambda g: np.concatenate([t.numpy().ravel() for t in g]))


def gpu_kernel_task(op, mode, a, b, kw):
    at, bt = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()  # not timed
    if mode == "forward":
        fn = pysiglib.sig_kernel if op == "sig_kernel" else pysiglib.sig_kernel_gram

        def f():
            y = fn(at, bt, **kw)
            torch.cuda.synchronize()
            return y

        return f, (lambda y: y.cpu().numpy())
    tfn = pt.sig_kernel if op == "sig_kernel" else pt.sig_kernel_gram

    def f():
        u, v = at.detach().requires_grad_(True), bt.detach().requires_grad_(True)
        tfn(u, v, **kw).sum().backward()
        torch.cuda.synchronize()
        return u.grad, v.grad

    return f, (lambda g: np.concatenate([t.cpu().numpy().ravel() for t in g]))


def task(request):
    p = request["params"]
    op, mode = request["op"], request["mode"]
    dtype = DTYPES[request["dtype"]]

    def load(name):
        return np.ascontiguousarray(np.load(request["inputs"][name]), dtype=dtype)

    if op in ("sig_kernel", "sig_gram"):
        return kernel_task(request, load)
    m = p["m"]
    x = load("path")
    if op == "logsig":
        pysiglib.prepare_log_sig(p["d"], m, method=2, device="cpu")  # setup, not timed
    if mode == "forward":
        if op == "sig":
            return (lambda: pysiglib.sig(x, m, n_jobs=THREADS)), (lambda y: y)
        if op == "logsig":
            return (lambda: pysiglib.log_sig(x, m, method=2, n_jobs=THREADS)), (lambda y: y)
    else:
        xt = torch.from_numpy(x)

        def grad(fn):
            def f():
                v = xt.detach().requires_grad_(True)
                fn(v).sum().backward()
                return v.grad
            return f

        if op == "sig":
            return grad(lambda v: pt.sig(v, m, n_jobs=THREADS)), (lambda g: g.numpy())
        if op == "logsig":
            return grad(lambda v: pt.log_sig(v, m, method=2, n_jobs=THREADS)), (lambda g: g.numpy())
    raise ValueError(f"unsupported operation {op}")


if __name__ == "__main__":
    serve("pySigLib", importlib.metadata.version("pysiglib"), SUPPORTS, task, threads=THREADS,
          cuda=torch.version.cuda if GPU else None)
