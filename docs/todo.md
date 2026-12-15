# Todo

What is not done yet. What is settled is in [design.md](design.md); where
we want to go is in [goal.md](goal.md).

## Next

<!-- Ordered: the first item is the one being worked on. An item too large
for its entry may have a plan in docs/plans/<item>.md. -->

- **Benchmarks in this repo, run systematically.** Move `sig-benchmarks`'
  comparison suite into `benchmark/`, merge it with the existing scripts,
  and run it on a schedule against the latest releases of every library.
  Add AirspeedVelocity regression checks on PRs. GPU runs stay a local
  script. Then archive `sig-benchmarks`. Plan:
  [plans/benchmarks.md](plans/benchmarks.md).

## Open questions

<!-- Each: the question, and what it blocks. When it is answered, the
answer goes to design.md and the entry is deleted. -->

- **Why is the GPU Gram less accurate in Float32 than it could be?** Its
  relative error is about 5e-6, where another GPU implementation reaches
  about 2e-7 on the same inputs (measured 2026-11-22). Accumulating in
  higher precision is the first suspect. Blocks recommending Float32 for
  the GPU Gram.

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
- **Neural and rough CDEs.**
