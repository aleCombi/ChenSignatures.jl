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
  library's calls and conventions (parameter scales, bases, array
  layouts). Adapters speak JSON lines
  on stdin and stdout; the protocol is described at the top of
  `adapters/julia/adapter.jl`.
- **Published results live on `gh-pages` under `/benchmarks/`,** outside
  Documenter's version folders, which `deploydocs` leaves alone.
  `Benchmarks.yml` runs the libraries in a job with read-only access and
  no stored credentials, as it installs and runs their latest releases,
  some built from source. A separate short job publishes, with write
  access: it trusts nothing from the first job but its two data files,
  rewritten as published rows, runs only the harness at its locked
  versions, and holds the token for the push alone. It retries the push
  rather than share `Documentation.yml`'s concurrency group, in which a
  docs build would cancel a waiting publish.
- **The docs embed the page; they do not build it.** `docs/src/benchmarks.md`
  shows `/benchmarks/` in a frame, so every version of the docs shows the
  latest run, and a note while none is published. It relies on three
  things of the page (`report.py`): its path, the `embedded` class the
  page sets on itself in a frame (no title of its own), and
  `benchmarksMove`, which the docs call so the arrow keys work wherever
  the focus is. The page follows the docs' light or dark theme.

## Invariants

- **Our version is the package version and the commit.** The Julia
  adapter runs the repo's code, ahead of the last release on `master`, so
  it reports both (`git describe`), and a run of `master` is not mistaken
  for the release.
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
  model** (and GPU model, for the GPU suite). Absolute times from
  different machines, or different runs on GitHub, are not comparable;
  ratios from different CPU models are not either, so the history
  compares runs on the same model only.

## Decisions

- **Three suites: regression on the laptop, comparison on GitHub, GPU on
  the laptop.** GitHub's runners change hardware between runs and share
  it, so the comparison publishes only ratios measured within one job,
  with the CPU model; absolute times come from the laptop. The GPU suite
  runs on the laptop because GitHub's free runners have no GPU (its own
  decision below). What would change it: a dedicated benchmark machine.

- **The comparison uses the latest release of every library, no lock
  file.** It is against what users would install today. A library that
  fails to install or run, or whose results stop matching, is recorded as
  `error` or `mismatch` while the others still run; the workflow then ends
  red, and nothing is published from that run. What would change it: a
  library breaking so often that pinning it is cheaper than following it.

- **References: iisignature for `sig` and `logsig`, consensus for
  kernels.** iisignature is independent of us and runs only in Float64;
  Float32 results are checked against its Float64 output. No library is a
  trustworthy reference for kernels, so an output agreeing with another
  implementation's is ok, and one disagreeing with implementations that
  agree among themselves is a mismatch. ChenSignatures.jl and
  chen-signatures are one implementation (`implementation` in
  `libraries.toml`), so they never validate each other: for kernel
  gradients pySigLib is the only independent check, and where it is out
  of memory our results stay unvalidated. What would change it: an exact
  or independent reference for the PDE kernel.

- **Tolerances catch wrong results; they do not rank precision.** Float64
  forward 1e-9, Float64 gradient 1e-5, Float32 1e-4; the error is
  recorded either way. Gradients are looser because iisignature's backprop
  is the least precise: against ForwardDiff its `sig` gradient is off by
  about 3e-8 (N=200, d=3, m=4) and its `logsig` gradient by about 2e-6
  (N=1000, d=5, m=2), where ours and pySigLib's are within 1e-14
  (2026-12-15). What would change it: a more precise reference.

- **A time budget per case (2 s), with up to 1000 repeats.** A slow call
  gets fewer warm-ups and repeats, down to one, so a slow library such as
  iisignature costs about two calls per case; fast calls repeat until the
  budget runs out. With only 10 repeats, the minimum over a 0.3 ms case
  swung by 20–40% between runs; with the budget filled, ratios moved by
  at most 8% between laptop runs (2026-12-15). The time reported is the
  minimum over repeats. What would change it: runs too long for the
  schedule, or ratios that still move by more than about 10%.

- **Memory is capped per adapter and for all adapters together.** Each
  adapter runs in its own systemd scope (8G on the laptop, 6G on GitHub),
  all of them in one slice (14G, 12G), without swap. A full run once took
  the laptop down: one Python process reached 20 GB and the kernel's OOM
  killer ended the whole session. Now a case beyond its adapter's cap
  kills that adapter (its whole process group), is recorded as `oom`, and
  the adapter restarts. `oom` is reported but does not fail the run: it
  is a library's limit at that size (pySigLib's Gram gradient and
  sigkernel's Gram at N=500). The total cap can instead kill whichever
  adapter is largest, idle or not; that is recorded as an `error` (on the
  case it was running, or the next case of an idle one), which fails the
  run, as it means the caps are too tight, not that the library is. On
  GitHub the caps need the runner user's systemd manager, started by
  enabling lingering. On the GPU, which the adapters share, each adapter
  returns its cached GPU memory after every case, and reports a case that
  runs out of GPU memory as `oom`: CUDA.jl's pool and torch's cache, kept
  between cases, held 5 GB of the laptop's 6 GB and made the other
  libraries fail (2026-12-18). What would change it: libraries whose
  large cases fit, or a machine with more memory.

- **Libraries take turns case by case,** all adapters alive for the whole
  run, the order rotating from case to case. Run one library after
  another, each library's times came from its own stretch of time: two
  GitHub runs on the same CPU model differed by 27% in speed, unevenly
  over the run, and ratios moved by up to 40% (2026-12-15). Taking turns
  puts a case's timings in the same stretch, so a slowdown shifts every
  library alike; between two interleaved laptop runs ratios against
  pySigLib moved by at most 7%. Rejected: one library at a time, which
  used less memory but let the machine's state bias the ratios. What
  would change it: memory too tight for all adapters at once.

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
  (2026-12-15). A manual run of the workflow may set another thread
  count; its summary and artifact are kept, but only 1-thread runs join
  the published history, so the page compares like with like. What would
  change it: a question about scaling with threads that needs a published
  history.

- **The GPU suite runs on the laptop and is published on each release.**
  GitHub's free hosted runners have no GPU; its GPU runners are paid and
  for organisation plans. `benchmark/publish-gpu.sh` runs and publishes
  it, and `scripts/release.sh` calls it on the release's commit (see
  design.md); it refuses a dirty tree, whose version would not be a
  commit, and a laptop on battery, whose GPU is throttled. A GPU run (every case on the GPU, `suites/gpu.toml`) joins the
  history on `gh-pages` like the weekly runs, as ratios with the CPU and
  GPU models. The GPU is described past its model name (memory, power
  limit, top clock, driver), since a laptop model ships with different
  power limits and its memory decides which cases fit, and each library
  with the CUDA runtime it ran on. The page shows the latest one as its own slides, labelled
  GPU, after the CPU slides, and the CPU history plots leave it out. It
  covers `sig_gram`, the only operation our GPU backend runs; sigkernel
  forward only, as on the CPU (its GPU gradient is wrong too: 0.2 to 0.4
  relative error in Float64, 2026-11-26). Inputs go to the GPU before
  the timed call, and a timed call ends when the GPU's work does (CUDA
  synchronisation in every adapter). This replaced the separate GPU
  scripts (`benchmark/gpu/`, `python/benchmarks/vs_pysiglib.py`); their
  Zygote, Enzyme and Mooncake timings and the cold-start rows were not
  carried over, as the harness times one AD path per library and
  steady-state calls. What would change it: a GPU runner in CI, such as
  JuliaGPU's Buildkite, which runs GPU CI for Julia packages.

- **iisignature is built from source.** It has no Linux wheels; building
  it needs numpy at build time (declared in its adapter), a C++ compiler
  and a Python with headers, so the Python adapters use uv's Python 3.12.
  What would change it: iisignature publishing Linux wheels.

- **Only ratios are published; absolute times stay on the laptop.** The
  GitHub job's log (`--no-times`) and summary, the run's artifact, the
  page and the history on `gh-pages` carry ratios, statuses, versions
  and the CPU model; not the times, nor what gives them away (the repeat
  count, which is about the time budget over one call's time), nor
  memory. Local reports add our absolute times with `--absolute`. On a
  shared runner an absolute time says little, and the ratios are what
  the comparison is for. GitHub's runners come with several CPUs (AMD
  EPYC 9V74, Intel Xeon 6975P in one evening of runs, 2026-12-15), and
  ratios differ between them for real: pySigLib's `sig` at m=6 was 0.34
  of our time on the Xeon and 0.63 on the EPYC. What would change it: a
  dedicated machine, whose absolute times would mean something. The test
  runs of 2026-12-15, before this rule, left times in old `gh-pages`
  commits; the branch's history was not rewritten for them.

- **The report is one static HTML page with matplotlib SVG plots,**
  rebuilt from the history on `gh-pages` by each passing run: no
  JavaScript framework, no server. It is a slideshow, one benchmark per
  slide with its plots (all the same size) beside its table, moved through
  with the arrow keys or its contents; a few lines of script show one
  slide at a time and name it in the URL. One page of every benchmark
  made the plots too small to read beside their tables. The same command
  renders a laptop run to a local folder. What would change it: a page
  that needs interaction static plots cannot give.
