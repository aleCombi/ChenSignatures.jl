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

- **A release is one command run on the laptop, `scripts/release.sh`.** It
  bumps the version, asks the registry to register it with its release
  notes, and runs and publishes the GPU benchmarks
  (`benchmark/publish-gpu.sh`) on the release's commit; the registry, the
  tag, the PyPI publish and the CPU benchmarks follow on GitHub. The GPU
  numbers need a GPU, which only the laptop has, and releasing from it
  makes every release publish them. Rejected: a self-hosted runner on the
  laptop, a service running CI code on a personal machine; publishing on
  each PR, which would put unreleased numbers on the page. What would
  change it: a GPU in CI.

## Rules

1. A commit that changes the public API updates the user documentation in
   `docs/src/` in the same commit.
2. A new handwritten adjoint ships with a benchmark or test showing it beats
   generic AD, a finite-difference test, and entries in the Enzyme and
   Mooncake extensions.
3. Credit is given where it is used. The README credits, with citations,
   the methods this package implements and the libraries it took them or
   its inspiration from. The benchmarks page credits every library it
   benchmarks, with a link and the paper that library asks to be cited. A
   commit that adopts a method from someone else's work, or adds a library
   to the comparison, adds its credit in the same commit.
