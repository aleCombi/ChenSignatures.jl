# Design

The boundaries, invariants, and decisions this project has committed to,
and any rules it adds to [metadoc.md](metadoc.md).

## Boundaries

- **The core package** (`src/`) owns every computation on the CPU: the
  tensor algebra, `sig`, `logsig`, the signature kernels, the path
  augmentations and their adjoints. Its hard dependencies are kept to
  ChainRulesCore, StaticArrays, LinearAlgebra and PrecompileTools.
- **AD backends live in package extensions** (`ext/`). The Enzyme and
  Mooncake extensions only route those backends to the core's ChainRules
  rules; they hold no math of their own.
- **GPU code lives in a package extension**, loaded with KernelAbstractions
  and GPUArraysCore and dispatching on `AbstractGPUArray`. The core does not
  depend on any GPU package.
- **The Python package** (`python/`, published as `chen-signatures`) is a
  thin wrapper. All computation happens in Julia, reached through the C
  entry points in `ChenSignatures.PyAPI` (`src/python_api.jl`); Python holds
  no math.
- **The benchmarks** (`benchmark/`) measure the package from outside,
  against the other signature libraries; nothing in the package depends
  on them. See [modules/benchmark.md](modules/benchmark.md).
- **The user documentation** is `docs/src/`, built by Documenter and
  served by GitHub Pages from the `gh-pages` branch. The other files in
  `docs/` are internal and are not published.

## Invariants

- **The coefficient layout is fixed.** `sig` returns levels 1 to M
  flattened into one vector, with the last letter of a word varying
  fastest. `sig_words`, `sig_index`, the Python wrapper and user code all
  index into it; changing it is a breaking release.
- **A handwritten adjoint is used by every AD backend.** It is exposed as
  a ChainRules `rrule`, and the Enzyme and Mooncake extensions list each
  function with a rule. A rule missing from either list means that
  backend differentiates the forward code instead, slower or not at all.
- **Results match an independent reference.** `sig` and `logsig` are
  tested against iisignature fixtures (`test/validation/`); GPU results are
  tested against the CPU.
- **The Python entry points and their Python declarations stay in the
  same order.** `PyAPI`'s list of C names and `_SIGNATURES` in
  `python/chen/_julia.py` are matched by position; a mismatch calls the
  wrong function. Matching them by name is in [todo.md](todo.md).

## Decisions

- **A handwritten adjoint only where it is needed and demonstrably more
  correct or faster than generic AD.** Otherwise the AD backends
  differentiate the forward code. The signature backward pass is reversible: it
  rebuilds each intermediate signature from the next one instead of
  storing it, so memory does not grow with path length, where generic
  reverse-mode AD stores every intermediate signature. Enzyme also cannot
  differentiate the threaded Gram code. Functions built from these, such
  as the truncated kernels, need no rule of their own. Each adjoint is
  code to maintain, which is why they are not the default. What would
  change it: an AD system that matches these adjoints on its own.

- **A batch is the same function on an array of one more dimension.** `sig`,
  `logsig` and `sig_kernel` take one path as an `N × d` matrix and a batch
  as `N × d × B`. `sig_kernel` on two batches pairs them up,
  `k[b] = sig_kernel(X[:, :, b], Y[:, :, b])`, where `sig_gram` takes every
  pair. Julia names a concept once and lets methods differ by argument
  types, and pySigLib's `sig_kernel` also takes batches of pairs
  (2026-12-16). Rejected: a new name such as `sig_kernels`, which would
  break the pattern `sig` and `logsig` already follow. The Python wrapper
  follows it too: `chen.sig_kernel` on `(N, d, B)` arrays. What would
  change it: a shape that is ambiguous between one path and a batch.

- **GPU through KernelAbstractions with a handwritten adjoint kernel, not
  through Reactant.** Zygote, Enzyme and Mooncake all use the adjoint kernel
  through the ChainRules rule. Reactant compiles the forward kernel but
  ignores custom rules and fails to differentiate the kernel itself
  (Reactant 0.2.308, tested 2026-11-22). An array-level solver that
  Reactant can differentiate was several times slower. What would change
  it: Reactant supporting custom adjoints for kernels.

- **Float32 accuracy comes from the order of operations, not from wider
  accumulators.** The PDE kernel, on the CPU (single pair, Gram and
  batched pairs) and the GPU, runs its recurrence and its adjoint in
  increment form. Each cell adds a small
  increment to a carried difference of two neighbouring grid values, so a
  grid value is rounded once per cell, and the coefficients A, B are never
  rounded near 1. Rounding them there loses most of the digits of a small
  cell coefficient, and the same error repeats over the 4^λ refined cells
  that share it. Every rounding error in the grid carries over to the
  result with weight about 1, so this rounding sets the Float32 error. The
  signature adjoint sums each level's contribution to an increment's
  cotangent on its own before adding them up, instead of keeping one running
  sum over up to D^(M-1) terms per level.
  Measured 2026-12-16 against Float64 on the same rounded inputs (Brownian
  paths, d = 3), before and after: the CPU kernel from 3e-6 (N = 64) and
  1.5e-3 (N = 1000) to 2e-7 and 1e-6, and with dyadic order 2 from 8e-4 to
  4e-7; the GPU Gram from 3.5e-6 to 1.4e-7, and with refinement from 1e-4
  to 1e-6; kernel gradients alike. pySigLib reaches the same on the same
  inputs. The `sig` gradient at N = 200, d = 3, m = 6 went from 2.5e-6 to
  8e-7 (pySigLib 7e-7). The batched `sig_kernel` (16 pairs) from 4.7e-3
  (N = 1000) and 1.1e-3 (dyadic order 2) to 1e-6 and 5e-7, level with the
  single-pair code. The single-pair CPU kernel also got about twice as fast,
  since the carried form has a shorter dependency chain per cell. The
  batched one, already one fused multiply-add per cell, kept its speed at
  dyadic order 0 (Float32 forward +6%), lost 37% of its Float32 forward at
  order 2 (still 5x faster than pySigLib's batched kernel there) and got
  10-20% faster gradients. With refinement its sweeps that reuse a column's
  coefficients carry R A as R a + R δ, a rounded and δ = A − a exact, the
  small R δ one row late, which keeps one fused multiply-add on the chain
  without the rounding of A.
  Rejected: accumulating in Float64. It was not the cause. Rebuilding the
  signature by reversibility costs nothing over storing every state, a
  Float64 sum of the cotangent gains nothing over the per-level sums, and
  the PDE error came from the recurrence's own rounding, which only running
  the whole sweep in Float64 would remove, at Float64 speed. Also rejected:
  a carry with one fused multiply-add on its dependency chain and A rounded,
  about 20% faster on one pair, 2.5 times less accurate with refinement,
  because it rounds A near 1 again. What is left: the cotangent stored in Float32 over
  long paths, about 1e-6 to 3e-6 at N = 1000 to 10000, which pySigLib shares.
  What would change it: a use that needs more than that from Float32, which
  would take compensated sums at some cost in speed.

- **The GPU tests run on JLArrays** (KernelAbstractions' CPU backend), so
  CI covers the GPU code without a GPU. JLArrays checks bounds that
  `@inbounds` hides on a real GPU, which has already caught an
  out-of-bounds read.

- **Versioned docs, the Documenter standard.** `deploydocs` pushes every
  build to `gh-pages`: `master` to `dev/`, each release tag to its own
  version folder, and `stable/` to the latest release, where the site's
  root redirects. Readers of a release see docs that match it.
  Rejected: deploying the `master` build as a Pages artifact, which the
  repo did until 2026-12-15; it showed unreleased docs to users of the
  last release and left `gh-pages` unserved. Source: Documenter's
  "Hosting Documentation" guide. What would change it: Documenter or
  GitHub Pages changing what is standard.

- **The Python wrapper starts libjulia itself, without juliacall.** Python
  calls precompiled `@cfunction` entry points with raw pointers. This
  brought the time to a first result from about 3.8 s down to about 0.8 s,
  because juliacall and PythonCall compile their call path on first use.
  If juliacall is already running, the wrapper reuses its runtime.
  Rejected: juliacall + PythonCall, for the startup cost. What would
  change it: juliacall's first call becoming cheap.

- **The Python wrapper does not run Julia's `atexit` hook.** The hook
  tears down Julia's event loop while worker threads are still running
  during Python's shutdown, and an idle worker then segfaults. The wrapper
  only disables its entry points and flushes Julia's output.

- **The Python GPU path turns off torch's multithreaded autograd.** torch's
  autograd worker threads deadlock when they call into CUDA.jl, which
  yields to a scheduler on the blocked main thread.

## Rules

1. A commit that changes the public API updates the user documentation in
   `docs/src/` in the same commit.
2. A new handwritten adjoint ships with a benchmark or test showing it beats
   generic AD, a finite-difference test, and entries in the Enzyme and
   Mooncake extensions.
