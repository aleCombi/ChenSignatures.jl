"""pySigLib adapter (CPU for now).

Forward passes use pySigLib's NumPy API. Gradients go through its PyTorch
autograd API, as its users would call them; the forward pass is inside the
timed region, as for every library. ``log_sig`` uses ``method=2``, the
Lyndon basis that matches iisignature's (pySigLib's default, ``method=1``,
returns Lyndon-word coefficients in a different basis).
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
SUPPORTS = {
    op: {"modes": ["forward", "gradient"], "dtypes": ["Float64", "Float32"], "devices": ["cpu"]}
    for op in ("sig", "logsig")
}


def task(request):
    p = request["params"]
    m = p["m"]
    x = np.ascontiguousarray(np.load(request["inputs"]["path"]), dtype=DTYPES[request["dtype"]])
    op, mode = request["op"], request["mode"]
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
    serve("pySigLib", importlib.metadata.version("pysiglib"), SUPPORTS, task, threads=THREADS)
