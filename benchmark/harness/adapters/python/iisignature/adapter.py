"""iisignature adapter. CPU only; iisignature computes in Float64 whatever the input."""

import importlib.metadata
import sys
from pathlib import Path

import iisignature
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_protocol import serve  # noqa: E402

SUPPORTS = {
    op: {"modes": ["forward", "gradient"], "dtypes": ["Float64"], "devices": ["cpu"]}
    for op in ("sig", "logsig")
}


def task(request):
    p = request["params"]
    m = p["m"]
    x = np.load(request["inputs"]["path"])  # (batch, N, d)
    op, mode = request["op"], request["mode"]
    if op == "sig":
        if mode == "forward":
            return (lambda: iisignature.sig(x, m)), (lambda y: y)
        ones = np.ones((x.shape[0], iisignature.siglength(p["d"], m)))
        return (lambda: iisignature.sigbackprop(ones, x, m)), (lambda g: g)
    if op == "logsig":
        s = iisignature.prepare(p["d"], m)  # setup, outside the timed region
        if mode == "forward":
            return (lambda: iisignature.logsig(x, s)), (lambda y: y)
        ones = np.ones((x.shape[0], iisignature.logsiglength(p["d"], m)))
        return (lambda: iisignature.logsigbackprop(ones, x, s)), (lambda g: g)
    raise ValueError(f"unsupported operation {op}")


if __name__ == "__main__":
    serve("iisignature", importlib.metadata.version("iisignature"), SUPPORTS, task, threads=1)
