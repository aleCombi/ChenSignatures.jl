# chen-signatures

Fast rough path signatures for Python, powered by a high-performance Julia backend.

[![PyPI](https://img.shields.io/pypi/v/chen-signatures)](https://pypi.org/project/chen-signatures/)
[![Python](https://img.shields.io/pypi/pyversions/chen-signatures)](https://pypi.org/project/chen-signatures/)

`chen-signatures` brings the speed and numerical stability of Julia’s **ChenSignatures.jl** to Python (through a thin ctypes layer, no juliacall), offering a modern, actively maintained alternative to existing signature libraries.

---

## Installation

```bash
pip install chen-signatures
```

The first computation in a new environment installs a Julia runtime and precompiles
ChenSignatures.jl (a few minutes, **once per environment**). After that, `import chen`
is instant and Julia starts on the first computation of a process: under a second from
`import chen` to the first result. chen starts libjulia itself and calls precompiled C
entry points, so there is no JIT warm-up and no juliacall/PythonCall dependency (if
juliacall is already running in the process, chen uses it; import it before chen's
first computation).

---

## Quick Start

```python
import chen
import numpy as np

path = np.random.randn(1000, 10)

# Compute signature
signature = chen.sig(path, m=5)

# Compute log-signature (requires prepare step)
basis = chen.prepare_logsig(d=10, m=5)  # d must match path dimension
logsignature = chen.logsig(path, basis)

# Path augmentations (time/lead–lag) with convenience wrappers
augmented = chen.time_augment(path, Tspan=1.0)
leadlag = chen.lead_lag(path)
sig_time = chen.sig_time(path, m=5)
sig_leadlag = chen.sig_leadlag(path, m=5)
```

### Signature kernels

```python
X = np.random.randn(64, 3, 32)                   # (N, d, B): 32 paths
Y = np.random.randn(80, 3, 16)
K = chen.sig_gram(X, Y)                          # (32, 16), untruncated (PDE) kernel
K = chen.sig_gram(X, dyadic_order=1, static_kernel=chen.RBFKernel(0.5))
k = chen.sig_kernel(X[:, :, 0], Y[:, :, 0])      # one pair
k = chen.sig_kernel(X, np.random.randn(80, 3, 32))  # (32,): pairs X[:, :, b], Y'[:, :, b]
K4 = chen.sig_gram(X, Y, m=4)                    # kernel of signatures truncated at level 4
```

### PyTorch (autograd, CUDA)

`chen.torch` takes batch-first tensors, `(B, N, d)`, and differentiates through
ChenSignatures' handwritten adjoints:

```python
import torch, chen.torch as ct

x = torch.randn(32, 100, 3, requires_grad=True)
ct.sig(x, 4).sum().backward()
ct.logsig(x, chen.prepare_logsig(3, 4)).sum().backward()

X = torch.randn(64, 128, 3, device="cuda", requires_grad=True)
K = ct.sig_gram(X)                               # runs on the GPU, (64, 64)
K.sum().backward()
```

CUDA tensors run `sig_gram` / `sig_kernel` on the GPU without copying to the host
(linear or RBF static kernel); a batch of pairs in `sig_kernel` runs there pair by pair. This needs CUDA.jl, installed once with `chen.install_gpu()`.
The first GPU call in a process loads CUDA.jl and compiles the kernels (10–30 s).
Loading GPU support also switches torch's autograd to run backward passes on the
calling thread (`torch.autograd.set_multithreading_enabled(False)`): Julia cannot be
called from torch's per-device worker threads.

---

## API

| Function | What it computes |
|---|---|
| `sig(path, m)` | Truncated signature, levels 1..m, of an `(N, d)` path or an `(N, d, B)` batch |
| `sig_length(d, m)` | Length of that signature |
| `prepare_logsig(d, m)` | Lyndon basis for `logsig`, reusable across paths |
| `logsig(path, basis)` | Log-signature in the Lyndon basis |
| `rolling_sig(path, m, window_size)` | Signatures of rolling windows |
| `sig_kernel(x, y)`, `sig_gram(X, Y)` | Signature kernel of a pair (or of each pair of two `(N, d, B)` batches), Gram matrix of two batches |
| `LinearKernel()`, `RBFKernel(sigma)` | Static kernels for `sig_kernel` / `sig_gram` |
| `time_augment(path)`, `lead_lag(path)` | Path augmentations |
| `sig_time`, `sig_leadlag`, `logsig_time`, `logsig_leadlag` | Signature or log-signature of the augmented path |
| `install_gpu()` | Installs CUDA.jl for the GPU path, once |

`chen.torch` has `sig`, `logsig`, `sig_kernel` and `sig_gram` on torch tensors,
with autograd. Arguments, shapes and options are in each function's docstring:
`help(chen.sig)`.

---

## Supported Types

- `float32`, `float64`
- Any NumPy array-like input  
- Contiguous arrays recommended (handled automatically)

---

## Use Cases

- Financial time series and derivatives pricing
- Neural CDEs and machine learning
- Feature engineering and representation learning  

---

## Threads

Julia uses all cores by default; set `CHEN_JULIA_THREADS` (e.g. `4`) before the first
computation to change it (`PYTHON_JULIACALL_THREADS` and `JULIA_NUM_THREADS` are read
too, in that order). Ctrl-C works as usual in Python; a running Julia call
finishes before the `KeyboardInterrupt` is raised.

## Limitations

- First use in a new environment is slow (Julia installation and precompilation)
- Julia starts on the first computation of a process (under a second)
- On GPU: only `sig_gram` / `sig_kernel`, linear or RBF static kernel; the first GPU call compiles kernels

---

## Requirements

- Python ≥ 3.10
- NumPy ≥ 1.20

---

## Citation

```bibtex
@software{chen_signatures,
  author = {Combi, Alessandro},
  title = {chen-signatures: Fast rough path signatures for Python},
  year = {2025},
  url = {https://github.com/aleCombi/ChenSignatures.jl}
}
```

---

## Contributing

Issues and pull requests are welcome at https://github.com/aleCombi/ChenSignatures.jl.
For anything beyond a small fix, open an issue first.
