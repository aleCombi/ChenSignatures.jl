# Benchmarks

`benchmark/`: the comparison of ChenSignatures.jl against the other signature
libraries, and the regression suite for AirspeedVelocity. How to run it is in
[benchmark/README.md](../../benchmark/README.md).

## Boundaries

- **The benchmarks measure the package from outside.** The Julia adapter
  uses the repo's code (a `[sources]` path); chen-signatures, like every
  other library, comes from its latest release. Nothing in `src/`, `ext/`
  or `python/` depends on `benchmark/`.
- **The harness** (`benchmark/harness/sigbench`, Python, since most
  libraries are) owns cases, inputs, timing rules, validation, memory caps
  and reports. **An adapter** (`benchmark/harness/adapters/`, one per
  library, in its own environment) only translates a request into that
  library's calls and conventions: pySigLib's and sigkernel's RBF σ is our
  2σ², pySigLib's log-signature needs `method=2` for the Lyndon basis,
  ChenSignatures.jl takes paths as (N, d, batch). Adapters speak JSON lines
  on stdin and stdout; the protocol is described at the top of
  `adapters/julia/adapter.jl`.
- **Published results live on `gh-pages` under `/benchmarks/`,** outside
  Documenter's version folders, which `deploydocs` leaves alone.
  `Benchmarks.yml` and `Documentation.yml` share one concurrency group, so
  they never push to `gh-pages` at once.

## Invariants

- **Case names are built from parameters only and never change.** A name
  such as `sig/N=1000/d=5/m=4/batch=32/gradient/Float64/cpu` keys the
  history on `gh-pages` and the AirspeedVelocity results; renaming one
  breaks its series. Adding a case never renames another.
  `benchmark/benchmarks.jl` builds its `SUITE` from `suites/regression.toml`
  with the same names.
- **Every library gets the same inputs:** one `.npy` file per case,
  seeded by the case's parameters (not its dtype, so Float32 cases see the
  Float64 path rounded).
- **A time counts only for a validated result.** A result that does not
  match is a `mismatch`, never a time.
- **Ratios are taken within one run, and published only with their CPU
  model.** Absolute times from different machines, or different runs on
  GitHub, are not comparable; ratios from different CPU models are not
  either, so the history compares runs on the same model only.

## Decisions

- **Two suites: regression on the laptop, comparison on GitHub.**
  GitHub's runners change hardware between runs and share it, so the
  comparison publishes only ratios measured within one job, with the CPU
  model; absolute times come from the laptop. What would change it: a
  dedicated benchmark machine.

- **The comparison uses the latest release of every library, no lock
  file.** It is against what users would install today. A library that
  fails to install or run, or whose results stop matching, is recorded as
  `error` or `mismatch` while the others still run; the workflow then ends
  red, and nothing is published from that run.

- **References: iisignature for `sig` and `logsig`, consensus for
  kernels.** iisignature is independent of us and runs only in Float64;
  Float32 results are checked against its Float64 output. No library is a
  trustworthy reference for kernels, so an output agreeing with another
  library's is ok, and one disagreeing with libraries that agree among
  themselves is a mismatch.

- **Tolerances catch wrong results; they do not rank precision.** Float64
  forward 1e-9, Float64 gradient 1e-5, Float32 1e-4; the error is
  recorded either way. Gradients are looser because iisignature's backprop
  is the least precise: against ForwardDiff its `sig` gradient is off by
  about 3e-8 (N=200, d=3, m=4) and its `logsig` gradient by about 2e-6
  (N=1000, d=5, m=2), where ours and pySigLib's are within 1e-14
  (2026-12-15).

- **A time budget per case (2 s), with up to 1000 repeats.** A slow call
  gets fewer warm-ups and repeats, down to one, so a slow library such as
  iisignature costs about two calls per case; fast calls repeat until the
  budget runs out. With only 10 repeats, the minimum over a 0.3 ms case
  swung by 20–40% between runs; with the budget filled, ratios moved by
  at most 8% between laptop runs (2026-12-15). The time reported is the
  minimum over repeats.

- **Memory is capped per adapter and for all adapters together.** Each
  adapter runs in its own systemd scope (8G on the laptop, 6G on GitHub),
  all of them in one slice (14G, 12G), without swap. A full run once took
  the laptop down: one Python process reached 20 GB and the kernel's OOM
  killer ended the whole session. Now a case beyond the cap kills only its
  adapter, is recorded as `oom`, and the adapter restarts. `oom` is
  reported but does not fail the run: it is a library's limit at that
  size (pySigLib's Gram gradient and sigkernel's Gram at N=500). On
  GitHub the caps need the runner user's systemd manager, started by
  enabling lingering.

- **Libraries take turns case by case,** all adapters alive for the whole
  run, the order rotating from case to case. Run one library after
  another, each library's times came from its own stretch of time: two
  GitHub runs on the same CPU model differed by 27% in speed, unevenly
  over the run, and ratios moved by up to 40% (2026-12-15). Taking turns
  puts a case's timings in the same stretch, so a slowdown shifts every
  library alike. Rejected: one library at a time, which used less memory
  but let the machine's state bias the ratios.

- **sigkernel is benchmarked forward only.** Its backward pass returns
  the gradient with respect to the first input only, and that gradient is
  wrong: it disagrees with ours and pySigLib's by about 30%, and with
  finite differences of sigkernel's own forward by over 100%
  (`compute_kernel` and `compute_Gram`, 2026-12-15). Timing it took half
  the run and compared against a wrong result. What would change it: a
  sigkernel release whose gradients pass validation.

- **One thread per library.** Every adapter pins its library to the
  run's thread count (1 by default): Julia's threads and BLAS, torch,
  OpenMP, MKL; checked by CPU time over wall time, 1.00 for every library
  (2026-12-15). Multithreaded and GPU comparisons are separate questions.

- **iisignature is built from source.** It has no Linux wheels; building
  it needs numpy at build time (declared in its adapter), a C++ compiler
  and a Python with headers, so the Python adapters use uv's Python 3.12.

- **Only ratios are published; absolute times stay on the laptop.** The
  GitHub job summary, the page and the history on `gh-pages` carry ratios,
  statuses, versions and the CPU model; local reports add our absolute
  times with `--absolute`. On a shared runner an absolute time says little,
  and the ratios are what the comparison is for. GitHub's runners come with
  several CPUs (AMD EPYC 9V74, Intel Xeon 6975P in one evening of runs,
  2026-12-15), and ratios differ between them for real: pySigLib's `sig`
  at m=6 was 0.34 of our time on the Xeon and 0.63 on the EPYC.

- **The report is static HTML with matplotlib SVG plots,** rebuilt from
  the history on `gh-pages` by each passing run: no JavaScript framework,
  no server. The same command renders a laptop run to a local folder.
