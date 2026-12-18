# Todo

What is not done yet. What is settled is in [design.md](design.md); where
we want to go is in [goal.md](goal.md).

## Next

<!-- Ordered: the first item is the one being worked on. An item too large
for its entry may have a plan in docs/plans/<item>.md. -->

- **Archive `sig-benchmarks`,** with a README pointing to `benchmark/`
  here, which now covers the GPU too.

- **chen-signatures leaves stdin non-blocking.** Starting Julia in the
  process sets O_NONBLOCK on stdin, so a later `input()` or
  `sys.stdin.readline()` on an empty pipe returns as if input had ended
  (found 2026-12-15 by the benchmark adapter, which works around it).
  Restore the blocking flags of the standard streams after `jl_init`,
  where chen already restores Python's SIGINT handler, and test it.

- **chen-signatures costs about 370 µs per call.** `chen.sig_kernel` on
  one pair of 100-point paths takes 425 µs where ChenSignatures.jl takes
  53 µs, so a loop over single pairs is 8× slower than in Julia; batched
  calls (`sig_gram`, batched `sig`) match Julia within 1.0–1.3× (comparison
  suite, 2026-12-15). Profile where a call's time goes (array conversion,
  layout copy, the C entry point) and cut it.

## Open questions

<!-- Each: the question, and what it blocks. When it is answered, the
answer goes to design.md and the entry is deleted. -->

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
- **`sig` against pySigLib in Float32.** With the Legendre moment scan
  ([algorithm page](src/algorithm.md)), back to back on mains power
  (2026-12-17, 32 paths, 1 thread, ms): Float64 is level or ahead
  (d=5 m=6 forward 51 vs 53, gradient 127 vs 120; d=16 m=4 163 vs 165 and
  373 vs 374), Float32 trails (d=5 m=6 30.5 vs 25 and 74 vs 55; d=16 m=4
  82 vs 73 and 202 vs 178). Measured causes left: the moment scans run one
  word at a time (interleaving words reached pySigLib's rate in a test),
  and their OpenBLAS build is faster in single precision on these shapes.
- **The GPU Gram forward at high dyadic orders.** pySigLib's is faster
  at `dyadic_order=2` (N=64, d=3, 128 x 128 paths, Float32 on the RTX
  2060: 114 ms against our 130 ms, GPU suite, 2026-12-18), though ours is
  5x faster at order 0 and 1.3x at order 1. Profile where the refined grid's
  time goes in `_gram_fwd!`, and compare with pySigLib's kernel.
- **Our previous release in the comparison,** pinned by version, so the
  weekly run also shows a regression between releases.
- **The last version that worked, for a library that breaks,** in the
  benchmark job summary, read from the history on `gh-pages`.
- **The batched `sig_kernel` on the GPU.** The GPU extension covers
  `sig_gram` only: `sig_kernel` on two GPU batches falls to the CPU code
  and fails on scalar indexing, and `chen.torch.sig_kernel` on CUDA
  batches loops over pairs.
- **The AD backends in the regression suite.** The same gradients through
  Zygote, Enzyme and Mooncake, as a `backend` parameter in
  `benchmark/benchmarks.jl`: all three are meant to reach the same
  handwritten adjoints, so their times should match up to each backend's
  overhead. The harness uses Zygote only.
- **Neural and rough CDEs.**
