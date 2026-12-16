# Todo

What is not done yet. What is settled is in [design.md](design.md); where
we want to go is in [goal.md](goal.md).

## Next

<!-- Ordered: the first item is the one being worked on. An item too large
for its entry may have a plan in docs/plans/<item>.md. -->

- **GPU benchmarks in the harness, then archive `sig-benchmarks`.** A
  `suites/gpu.toml` run on the laptop with GPU adapters for
  ChenSignatures.jl, pySigLib and sigkernel, its results in a labelled
  section of the `/benchmarks/` page; it replaces `benchmark/gpu/` and
  `python/benchmarks/vs_pysiglib.py`. Then archive `sig-benchmarks` with a
  README pointing here.

- **chen-signatures leaves stdin non-blocking.** Starting Julia in the
  process sets O_NONBLOCK on stdin, so a later `input()` or
  `sys.stdin.readline()` on an empty pipe returns as if input had ended
  (found 2026-12-15 by the benchmark adapter, which works around it).
  Restore the blocking flags of the standard streams after `jl_init`,
  where chen already restores Python's SIGINT handler, and test it.

- **chen-signatures costs about 370 µs per call.** `chen.sig_kernel` on
  one pair of 100-point paths takes 425 µs where ChenSignatures.jl takes
  53 µs, so a loop over pairs is 8× slower than in Julia; batched calls
  (`sig_gram`, batched `sig`) match Julia within 1.0–1.3× (comparison
  suite, 2026-12-15). Profile where a call's time goes (array conversion,
  layout copy, the C entry point) and cut it.

## Open questions

<!-- Each: the question, and what it blocks. When it is answered, the
answer goes to design.md and the entry is deleted. -->

- **Why are our Float32 results less accurate than they could be?** The
  GPU Gram's relative error is about 5e-6, where another GPU implementation
  reaches about 2e-7 on the same inputs (2026-11-22). On the CPU, our
  Float32 `sig` gradient (N=200, d=3, m=6) is off by 1.9e-6 against
  pySigLib's 4.0e-7 (2026-12-15). Accumulating in higher precision is the
  first suspect. Blocks recommending Float32.

## Later

<!-- Work with a decision behind it and no slot yet, in no order. -->

- **Bind the Python entry points by name, not by position.** Julia exports
  the names of its C entry points with their addresses, and `_bind_table`
  in `python/chen/_julia.py` matches them by name, raising an out-of-sync
  error on any mismatch. Today they are paired by position and only the
  count is checked, so a reordered entry calls the wrong function. Removes
  the matching invariant from [design.md](design.md).
- **More static kernels** in the signature kernel: Matérn, rational
  quadratic, polynomial. On the GPU too, where only linear and RBF exist
  and the others raise.
- **`sig` and `logsig` on the GPU.** Today the GPU extension covers only
  the signature-kernel Gram.
- **Cut the GPU Gram's gradient memory.** The backward pass stores the
  whole PDE grid for every pair, which limits batch size and path length
  in Float64; checkpointing would trade memory for recomputation.
- **Faster linear-kernel GPU backward.** The RBF backward scatters its
  adjoint contributions in shared memory instead of recomputing
  neighbouring coefficients; the same trick may speed up the linear one.
- **Faster gradients for `logsig`.** pySigLib's gradients are 1.4-1.8x
  faster than ours on the comparison suite (N=1000, d=5, m=4, batch 32, 1
  thread), and up to 2.6x on small problems at 4 threads, where threading
  overhead likely dominates (2026-12-15, `benchmark/suites/comparison.toml`).
  Forward passes lead or tie, except `logsig` at d=2 (2.8x).
- **`sig` at m=6.** pySigLib is 1.4x faster forward and 1.25x on the
  gradient (N=1000, d=5, batch 32, 1 thread, laptop, 2026-12-16); every
  other `sig` case of the comparison suite leads, by 1.05-4.4x forward and
  1.1-5.5x on the gradient. At high levels pySigLib computes the top levels
  as matrix products of prefix and suffix signatures (its "prefix-suffix"
  method); our lane kernels stream the top level once per segment. The
  same matrix-product form would apply to the reverse pass.
- **Our previous release in the comparison,** pinned by version, so the
  weekly run also shows a regression between releases.
- **The last version that worked, for a library that breaks,** in the
  benchmark job summary, read from the history on `gh-pages`.
- **A batched `sig_kernel`.** On a batch of pairs pySigLib is 2x faster
  than a loop of our single-pair calls, where our `sig_gram`, which
  solves pairs together in SIMD lanes, is 2.7x faster than its Gram
  (2026-12-15, `benchmark/suites/comparison.toml`).
- **The AD backends in the regression suite.** The same gradients through
  Zygote, Enzyme and Mooncake, as a `backend` parameter in
  `benchmark/benchmarks.jl`: all three are meant to reach the same
  handwritten adjoints, so their times should match up to each backend's
  overhead. The harness uses Zygote only.
- **Neural and rough CDEs.**
