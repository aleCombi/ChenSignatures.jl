# ChenSignatures.jl

**ChenSignatures.jl** is a high-performance Julia library for computing **path signatures**, **log-signatures** and **signature kernels**: core tools in Rough Path Theory, stochastic analysis, and modern machine learning.

## Overview

This package efficiently computes:
- **Signatures**: Truncated iterated integrals up to any level
- **Log-signatures**: Compact representations using Lyndon bases
- **Signature kernels**: The untruncated (PDE) kernel and truncated kernels, with Gram matrices and linear or RBF static kernels
- **Batch processing**: Multi-threaded computation of multiple paths
- **Automatic differentiation**: Zygote, Enzyme and Mooncake, through handwritten adjoints
- **GPU**: Signature-kernel Gram matrices on GPU arrays, with gradients
- **Python**: The same library from NumPy and PyTorch

Path signatures are widely used in financial time series, Neural CDEs, stochastic analysis, and machine learning feature engineering.

How it compares with pySigLib, iisignature and sigkernel, measured weekly against their latest releases: [Benchmarks](benchmarks.md).

---

## What is a Path Signature?

Given a path ``\gamma : [0,T] \to \mathbb{R}^d``, the **signature** ``S(\gamma)`` is the collection of iterated integrals:

```math
S(\gamma) = \left(1, S^{(1)}(\gamma), S^{(2)}(\gamma), \ldots, S^{(m)}(\gamma)\right)
```

where each level ``k`` contains ``d^k`` tensor coefficients:

```math
S^{(k)}_{i_1, \ldots, i_k}(\gamma) = \int_{0 < t_1 < \cdots < t_k < T} d\gamma^{i_1}_{t_1} \cdots d\gamma^{i_k}_{t_k}
```

For discrete paths, these are computed recursively using **Chen's identity**:

```math
S(\gamma_{[s,t]}) = S(\gamma_{[s,u]}) \otimes S(\gamma_{[u,t]})
```

**Key property**: Signatures uniquely characterize paths up to tree-like equivalence and are naturally invariant to time reparametrization.

---

## Quick Start

### Computing Signatures

```julia
using ChenSignatures

# Create a 2D path with 100 points
path = randn(100, 2)

# Compute signature up to level 4
s = sig(path, 4)

# Output is a flattened vector: length = 2 + 4 + 8 + 16 = 30
length(s)  # 30
```

### Computing Log-Signatures

The **log-signature** is the logarithm of the signature projected onto the **Lyndon basis**, providing a minimal representation:

```julia
# Precompute Lyndon basis (dimension=3, level=4)
basis = prepare(3, 4)

# Generate a 3D path
path = randn(50, 3)

# Compute log-signature
ls = logsig(path, basis)

# Log-signature is more compact than full signature
println("Log-signature length: ", length(ls))
println("Full signature would be: ", 3 + 9 + 27 + 81, " coefficients")
```

**Tip**: Reuse the `basis` for multiple paths with the same dimension and truncation level.

### Batch Processing

Process multiple paths efficiently with built-in batching:

```julia
# Batch of 100 paths, each 50×3 (50 points, 3 dimensions)
paths = randn(50, 3, 100)

# Compute all signatures at once with multi-threading
sigs = sig(paths, 4)  # Returns matrix of size (signature_length, 100)

# Or log-signatures
basis = prepare(3, 4)
logsigs = logsig(paths, basis, threaded=true)
```

### Path Augmentations

Common preprocessing steps are built in:

```julia
aug = time_augment(path; Tspan=1.0)  # add monotone time as first coordinate
ll  = lead_lag(path)                 # standard lead–lag expansion

sig_time(path, 4)      # = sig(time_augment(path), 4)
sig_leadlag(path, 4)   # = sig(lead_lag(path), 4)
```

### Signature Kernels

The signature kernel ``k(x, y) = \langle S(x), S(y) \rangle`` compares two paths
without truncating their signatures; it is computed by solving a PDE on the grid of
their increments.

```julia
x = randn(60, 3) ./ 10
y = randn(80, 3) ./ 10
sig_kernel(x, y)                        # one pair

X = randn(40, 3, 8) ./ 10               # N × d × batch
Y = randn(30, 3, 5) ./ 10
sig_kernel(X, randn(30, 3, 8) ./ 10)    # 8 pairs (X[:, :, b], ·[:, :, b]): an 8-vector
sig_gram(X, Y)                          # 8 × 5 Gram matrix, threaded
sig_gram(X; dyadic_order = 1)           # 8 × 8, finer PDE grid
sig_gram(X; static_kernel = RBFKernel(0.5))
sig_gram(X, Y, 4)                       # kernel of signatures truncated at level 4
```

### Rolling Windows and Word Labels

`rolling_sig(path, m, window)` computes signatures over sliding windows. `sig_words`,
`sig_index` and `logsig_words` label the coordinates of `sig` and `logsig` with their
words.

---

## Python Wrapper

The Python package **chen-signatures** wraps this library: it starts Julia itself and calls precompiled entry points, with no juliacall dependency.

```bash
pip install chen-signatures
```

```python
import chen
import numpy as np

path = np.random.randn(1000, 10)
signature = chen.sig(path, m=5)
```

**Resources**:
- PyPI: [https://pypi.org/project/chen-signatures/](https://pypi.org/project/chen-signatures/)
- Python Documentation: [python/README.md](https://github.com/aleCombi/ChenSignatures.jl/blob/master/python/README.md)

It takes NumPy arrays, and PyTorch tensors with autograd, on CPU, and on CUDA for `sig_kernel` and `sig_gram`.

---

## Automatic Differentiation

Full support for automatic differentiation:

```julia
using ChenSignatures
using Zygote

path = randn(50, 3)

# Gradient with respect to path
grad = gradient(p -> sum(sig(p, 4)), path)
```

`sig`, `logsig`, `sig_kernel` and `sig_gram` have handwritten reverse passes, defined
once as ChainRules rules. Zygote (and other ChainRules backends) use them directly;
loading Enzyme or Mooncake activates a package extension that routes those backends to
the same rules. All three give the same gradients and the same memory use:

```julia
using DifferentiationInterface, Enzyme, Mooncake

f(p) = sum(sig(p, 4))
DifferentiationInterface.gradient(f, AutoEnzyme(), path)
DifferentiationInterface.gradient(f, AutoMooncake(; config=nothing), path)
```

ForwardDiff works through the generic code (no rules needed).

## GPU

Loading a GPU package such as CUDA.jl (the one it is tested on) activates a
KernelAbstractions extension: `sig_gram` on GPU arrays runs the PDE signature kernel on the device,
and its gradient runs a handwritten adjoint kernel. The grid is swept by anti-diagonals
(Salvi et al., 2021): in strips of 32 rows, one warp per pair, for the forward alone, and
one workgroup per pair with the three live diagonals in shared memory (Shmelev and Salvi,
2025) when the gradient needs the grid stored; see [References](@ref).

```julia
using CUDA, ChenSignatures, Zygote

X = CuArray(randn(Float32, 128, 3, 64))     # N × d × batch, on the GPU
Y = CuArray(randn(Float32, 128, 3, 64))
K = sig_gram(X, Y)                           # 64 × 64 CuArray
sig_gram(X; dyadic_order = 1)

W = CUDA.randn(Float32, 64, 64)
gX, gY = Zygote.gradient((x, y) -> sum(W .* sig_gram(x, y)), X, Y)
```

The rule is the same ChainRules rule as on the CPU, so Zygote, Enzyme and Mooncake all
use it. (Enzyme needs `set_runtime_activity(Reverse)` for CuArray broadcasts in the
surrounding loss, not for the kernel.)

Static kernels: `LinearKernel()` and `RBFKernel(σ)`, e.g.
`sig_gram(X, Y; static_kernel = RBFKernel(0.5))`; others raise an error. The RBF
kernel costs 1.1–1.35× the linear one in Float32 and 2–3× in Float64 (an RTX 2060
runs Float64 `exp` at 1/32 of the Float32 rate).

Limits: the shorter path may have at most 1023 increments after dyadic refinement;
the gradient stores the PDE grid, `(n+1)(m+1)` values per pair.

---

## Links

- **Julia Package**: [GitHub Repository](https://github.com/aleCombi/ChenSignatures.jl)
- **Julia README**: [README.md](https://github.com/aleCombi/ChenSignatures.jl/blob/master/README.md)
- **Python Package**: [PyPI](https://pypi.org/project/chen-signatures/)
- **Python README**: [python/README.md](https://github.com/aleCombi/ChenSignatures.jl/blob/master/python/README.md)

---

## Citation

```bibtex
@software{chen_signatures,
  author = {Combi, Alessandro},
  title = {ChenSignatures.jl: High-performance signatures and log-signatures},
  year = {2025},
  url = {https://github.com/aleCombi/ChenSignatures.jl}
}
```

---

## References

The methods this package implements, and where they come from; the
[README](https://github.com/aleCombi/ChenSignatures.jl#credits) credits them too.
It started from iisignature, the first library it learned from.

**Signatures and rough paths**
- K.-T. Chen (1957). "Integration of paths, geometric invariants and a generalized Baker-Hausdorff formula." *Annals of Mathematics* 65(1). [doi:10.2307/1969671](https://doi.org/10.2307/1969671). Chen's identity.
- T. Lyons, M. Caruana, T. Lévy (2007). *Differential Equations Driven by Rough Paths.* Lecture Notes in Mathematics 1908, Springer. [doi:10.1007/978-3-540-71285-5](https://doi.org/10.1007/978-3-540-71285-5)

**Computing signatures and log-signatures**
- P. Kidger, T. Lyons (2021). "Signatory: differentiable computations of the signature and logsignature transforms, on both CPU and GPU." ICLR 2021. [arXiv:2001.00706](https://arxiv.org/abs/2001.00706). Horner's scheme, Section 4.1.
- J. F. Reizenstein (2019). "Iterated-integral signatures in machine learning." PhD thesis, University of Warwick. [wrap.warwick.ac.uk/131162](http://wrap.warwick.ac.uk/131162). The reversible backward pass, Section 4.9.3.
- J. F. Reizenstein, B. Graham (2020). "Algorithm 1004: The iisignature Library: Efficient Calculation of Iterated-Integral Signatures and Log Signatures." *ACM Transactions on Mathematical Software* 46(1). [doi:10.1145/3371237](https://doi.org/10.1145/3371237), [arXiv:1802.08252](https://arxiv.org/abs/1802.08252). Log-signatures in the Lyndon basis, Section 5.1 of the arXiv version.
- C. Reutenauer (1993). *Free Lie Algebras.* Oxford University Press. The Lyndon basis.
- D. Shmelev, C. Salvi (2026). "Matrix Factorisation Techniques for Path Signatures." [arXiv:2612.06256](https://arxiv.org/abs/2612.06256). The prefix-suffix algorithm in its Legendre form, with its backpropagation, Sections 2.2 to 2.4.
- J.-P. Duval (1988). "Génération d'une section des classes de conjugaison et arbre des mots de Lyndon de longueur bornée." *Theoretical Computer Science* 60(3). [doi:10.1016/0304-3975(88)90113-2](https://doi.org/10.1016/0304-3975(88)90113-2). Generating Lyndon words.

**Signature kernels**
- C. Salvi, T. Cass, J. Foster, T. Lyons, W. Yang (2021). "The Signature Kernel Is the Solution of a Goursat PDE." *SIAM Journal on Mathematics of Data Science* 3(3). [doi:10.1137/20M1366794](https://doi.org/10.1137/20M1366794). The PDE and its dyadic refinement, static kernels in the PDE (Section 2.2), the anti-diagonal sweep on the GPU (Section 3.1.1).
- D. Shmelev, C. Salvi (2025). "pySigLib -- Fast Signature-Based Computations on CPU and GPU." [arXiv:2509.10613](https://arxiv.org/abs/2509.10613). The second-order scheme written out (Section 3.1), three rotating anti-diagonals in GPU shared memory (Section 3.3), backpropagation through the discrete scheme (Section 3.4).
- J. T. Day (1966). "A Runge-Kutta method for the numerical solution of the Goursat problem in hyperbolic partial differential equations." *The Computer Journal* 9(1). [doi:10.1093/comjnl/9.1.81](https://doi.org/10.1093/comjnl/9.1.81). The second-order scheme.
- A.-M. Wazwaz (1993). "On the numerical solution of the Goursat problem." *Applied Mathematics and Computation* 59(1). [doi:10.1016/0096-3003(93)90036-E](https://doi.org/10.1016/0096-3003(93)90036-E). The second-order scheme.
- F. J. Király, H. Oberhauser (2019). "Kernels for Sequentially Ordered Data." *Journal of Machine Learning Research* 20(31). [jmlr.org/papers/v20/16-314](http://jmlr.org/papers/v20/16-314.html). Static kernels.

**Path transforms**
- L. G. Gyurkó, T. Lyons, M. Kontkowski, J. Field (2013). "Extracting information from the signature of a financial data stream." [arXiv:1307.7244](https://arxiv.org/abs/1307.7244). The lead-lag transform.
