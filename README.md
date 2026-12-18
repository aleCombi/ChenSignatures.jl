# ChenSignatures.jl

[![CI](https://github.com/aleCombi/ChenSignatures.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/aleCombi/ChenSignatures.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Docs: stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://aleCombi.github.io/ChenSignatures.jl/stable/)
[![Docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://aleCombi.github.io/ChenSignatures.jl/dev/)

Fast path signatures, log-signatures and signature kernels in Julia,
differentiable with Zygote, Enzyme and Mooncake, with GPU Gram matrices
and Python bindings.

The signature of a path is the sequence of its iterated integrals, a graded
feature map that characterises the path up to reparametrisation. It is
computed incrementally via Chen's identity, one segment at a time.

## Install

```julia
] add ChenSignatures
```

## Usage

```julia
using ChenSignatures

path = randn(100, 3)              # N points × d dims

sig(path, 4)                      # 120-vector: 3 + 9 + 27 + 81

basis = prepare(3, 4)             # Lyndon basis, d = 3, level 4
logsig(path, basis)               # 32-vector

paths = randn(50, 3, 32)          # N × d × batch
sig(paths, 4)                     # 120 × 32, threaded
logsig(paths, basis)              # 32 × 32

sig_kernel(path ./ 10, randn(80, 3) ./ 10)  # untruncated signature kernel (PDE)
sig_kernel(paths ./ 10, randn(80, 3, 32) ./ 10)  # 32 pairs at once: a 32-vector
sig_gram(paths; dyadic_order=1)   # 32 × 32 Gram matrix, threaded
sig_gram(paths; static_kernel=RBFKernel(0.5))
sig_gram(paths, 4)                # truncated at level 4
```

Also available: `time_augment`, `lead_lag` (and the `sig_time`, `sig_leadlag`
shortcuts), `rolling_sig` for sliding windows, and word labels (`sig_words`,
`sig_index`, `logsig_words`). Everything above is differentiable with Zygote, Enzyme
and Mooncake, all running the same handwritten adjoints. See the
[docs](https://aleCombi.github.io/ChenSignatures.jl).

`sig_gram` also runs on GPU arrays through a KernelAbstractions extension, with
the linear and RBF static kernels and a handwritten adjoint kernel for the
gradient. It is tested on CUDA:

```julia
using CUDA
K = sig_gram(CuArray(paths))      # 32 × 32 CuArray
```

## Python

```bash
pip install chen-signatures
```

```python
import chen, numpy as np
chen.sig(np.random.randn(100, 3), m=4)   # shape (120,)
```

The first call installs a Julia runtime and precompiles the package, once per
environment. See [`python/`](./python) for the full API.

## Development

```bash
julia --project -e 'using Pkg; Pkg.test()'                     # Julia tests
julia --project=docs -e 'using Pkg; Pkg.instantiate()'         # docs, once
julia --project=docs docs/make.jl                              # build docs/build
cd python && uv sync --extra all && uv run pytest -m "not slow"  # Python tests
```

A release, on a machine with an NVIDIA GPU, plugged in (it also publishes the
GPU benchmarks):

```bash
scripts/release.sh 0.8.2 notes.md --dry-run   # the checks only
scripts/release.sh 0.8.2 notes.md             # bump, register, publish the GPU benchmarks
```

Benchmarks against the other signature libraries, and the regression suite
across revisions: see [`benchmark/`](./benchmark).

## Credits

This package started from [iisignature](https://github.com/bottler/iisignature)
(Reizenstein and Graham), the first library it learned from. The methods it
implements come from these works:

- **Chen's identity**, gluing a path's signature together one segment at a
  time: Chen [1].
- **Horner's scheme** for multiplying by a segment's exponential without
  forming it: Signatory, Kidger and Lyons [2], Section 4.1.
- **The reversible backward pass**, rebuilding earlier signatures from later
  ones instead of storing them: Reizenstein [3], Section 4.9.3, also used by
  Signatory [2] and pySigLib [6].
- **Log-signatures in the Lyndon basis**, a tensor logarithm followed by a
  triangular solve: Reutenauer [4] and iisignature [5], Section 5.1 of the
  arXiv version. The Lyndon words are generated with Duval's algorithm [12].
- **The signature kernel as the solution of a Goursat PDE**, solved on a
  dyadically refined grid: Salvi, Cass, Foster, Lyons and Yang [7].
- **The second-order scheme for that PDE**: Day [10] and Wazwaz [11], as used
  by the sigkernel library and written out by pySigLib, Shmelev and Salvi [6],
  Section 3.1.
- **Backpropagation through the discrete scheme**, rather than through an
  adjoint PDE: pySigLib [6], Section 3.4.
- **On the GPU**, sweeping the PDE grid by anti-diagonals: Salvi et al. [7],
  Section 3.1.1; keeping only the three live anti-diagonals in shared memory:
  pySigLib [6], Section 3.3.
- **Signature kernels over a static kernel** such as the RBF kernel: Király
  and Oberhauser [8]; the PDE for them, with a cell's second difference of the
  static kernel: Salvi et al. [7], Section 2.2.
- **The lead-lag transform**: Gyurkó, Lyons, Kontkowski and Field [9].
- **The Legendre moment scan**, a signature's high levels as a few matrix
  products over the segments, from Legendre moments of the prefix and suffix
  signatures: Shmelev and Salvi [13], Sections 2.2 to 2.4, as implemented in
  pySigLib's `method="ps"`.

1. K.-T. Chen, "Integration of paths, geometric invariants and a generalized
   Baker-Hausdorff formula", *Annals of Mathematics* 65(1), 1957.
   [doi:10.2307/1969671](https://doi.org/10.2307/1969671)
2. P. Kidger, T. Lyons, "Signatory: differentiable computations of the
   signature and logsignature transforms, on both CPU and GPU", ICLR 2021.
   [arXiv:2001.00706](https://arxiv.org/abs/2001.00706)
3. J. F. Reizenstein, "Iterated-integral signatures in machine learning",
   PhD thesis, University of Warwick, 2019.
   [wrap.warwick.ac.uk/131162](http://wrap.warwick.ac.uk/131162)
4. C. Reutenauer, *Free Lie Algebras*, Oxford University Press, 1993.
5. J. F. Reizenstein, B. Graham, "Algorithm 1004: The iisignature Library:
   Efficient Calculation of Iterated-Integral Signatures and Log Signatures",
   *ACM Transactions on Mathematical Software* 46(1), 2020.
   [doi:10.1145/3371237](https://doi.org/10.1145/3371237),
   [arXiv:1802.08252](https://arxiv.org/abs/1802.08252)
6. D. Shmelev, C. Salvi, "pySigLib -- Fast Signature-Based Computations on CPU
   and GPU", 2025. [arXiv:2509.10613](https://arxiv.org/abs/2509.10613)
7. C. Salvi, T. Cass, J. Foster, T. Lyons, W. Yang, "The Signature Kernel Is
   the Solution of a Goursat PDE", *SIAM Journal on Mathematics of Data
   Science* 3(3), 2021. [doi:10.1137/20M1366794](https://doi.org/10.1137/20M1366794)
8. F. J. Király, H. Oberhauser, "Kernels for Sequentially Ordered Data",
   *Journal of Machine Learning Research* 20(31), 2019.
   [jmlr.org/papers/v20/16-314](http://jmlr.org/papers/v20/16-314.html)
9. L. G. Gyurkó, T. Lyons, M. Kontkowski, J. Field, "Extracting information
   from the signature of a financial data stream", 2013.
   [arXiv:1307.7244](https://arxiv.org/abs/1307.7244)
10. J. T. Day, "A Runge-Kutta Method for the Numerical Solution of the Goursat
    Problem in Hyperbolic Partial Differential Equations", *The Computer
    Journal* 9(1), 1966. [doi:10.1093/comjnl/9.1.81](https://doi.org/10.1093/comjnl/9.1.81)
11. A.-M. Wazwaz, "On the numerical solution of the Goursat problem", *Applied
    Mathematics and Computation* 59(1), 1993.
    [doi:10.1016/0096-3003(93)90036-E](https://doi.org/10.1016/0096-3003(93)90036-E)
12. J.-P. Duval, "Génération d'une section des classes de conjugaison et arbre
    des mots de Lyndon de longueur bornée", *Theoretical Computer Science*
    60(3), 1988. [doi:10.1016/0304-3975(88)90113-2](https://doi.org/10.1016/0304-3975(88)90113-2)
13. D. Shmelev, C. Salvi, "Matrix Factorisation Techniques for Path
    Signatures", 2026. [arXiv:2612.06256](https://arxiv.org/abs/2612.06256)

## Citation

```bibtex
@software{chen_signatures,
  author = {Combi, Alessandro},
  title  = {ChenSignatures.jl: High-performance signatures and log-signatures},
  year   = {2025},
  url    = {https://github.com/aleCombi/ChenSignatures.jl}
}
```

## License

MIT, see [LICENSE](./LICENSE).
