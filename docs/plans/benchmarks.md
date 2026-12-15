# Plan: benchmarks in this repo, run systematically

The todo item: move the comparison suite of `sig-benchmarks` into this
repo, merge it with the scripts already here, run it on a schedule, and
retire `sig-benchmarks`. This plan is deleted by the commit that finishes
the item; what still holds moves to `docs/modules/benchmark.md` and
[design.md](../design.md).

## Two suites, one harness

| | Regression | Comparison |
|---|---|---|
| Question | Did a change make us slower? | Where do we stand against other libraries? |
| Compares | A branch against `master`, or a release against the last one | Our latest code and release against the latest release of each other library |
| Runs | On the laptop, by hand | On GitHub Actions, on a schedule and on each release; GPU cases on the laptop |
| Published | No | Yes, as ratios |

GitHub's hosted runners change hardware between runs and share it with
other jobs, so absolute times from different runs are not comparable.
Ratios measured within one job are, to a few percent. So the comparison
job runs every library in the same job, our previous release included,
and publishes only ratios, with the runner's CPU model. Absolute times
come only from the laptop, labelled with the machine.

## The model

**Operation**: what is computed, defined once for every library. Each
operation names its parameters, its inputs and its output convention.

| Operation | Parameters | Inputs | Output |
|---|---|---|---|
| `sig` | N, d, m, batch | path (N, d, batch) | levels 1..m, last letter fastest |
| `logsig` | N, d, m, batch | path | Lyndon-basis coordinates |
| `sig_kernel` | N, M, d, dyadic_order, static_kernel | x (N, d), y (M, d) | scalar |
| `sig_gram` | N, d, B1, B2, dyadic_order, static_kernel, symmetric | X, Y | B1 × B2 |

Every operation has two **modes**: `forward`, and `gradient` (the gradient
of `sum(output)` with respect to every input). A case also fixes `dtype`
(Float32, Float64) and `device` (cpu, gpu). One dtype per case for every
library: no per-library overrides.

**Case**: one concrete instance, with a name built from its parameters,
such as `sig/N=1000/d=5/m=4/batch=32/gradient/Float64/cpu`. Names are
stable: adding a case never renames another, so results stay comparable
over time.

**Suite**: a TOML file per suite. Each operation has a base case, sweeps
that vary one parameter at a time around it, and hand-picked cases:

```toml
[sig.base]
N = 1000
d = 5
m = 4
batch = 32
modes = ["forward", "gradient"]

[sig.sweep]
N = [100, 1000, 10000]
d = [2, 5, 10]
m = [2, 4, 6]

[[sig.case]]
name = "single-small-path"
N = 22
d = 3
m = 3
batch = 1
```

A two-parameter grid is written as explicit cases when a question needs
one.

**Adapter**: one per library. It declares which operations, modes,
dtypes and devices it supports, and translates our conventions into the
library's: pySigLib's RBF σ is our 2σ², iisignature's log-signature must
use its Lyndon basis.

**Libraries**, to start: ChenSignatures.jl (Julia, direct), chen-signatures
(Python wrapper), iisignature, pySigLib, sigkernel. Others are added when
a question needs them.

## The protocol

1. The orchestrator expands the suite into cases and, for each case,
   generates the inputs once from a fixed seed (Brownian paths), saved as
   `.npy` with a SHA-256. Every library reads the same file.
2. For each case and each library that supports it, the orchestrator
   starts the adapter in its own process with a JSON message: case,
   input file, threads, repeats.
3. The adapter times the call: one untimed first call, timed
   separately as compile or first-call time; warm-up; then the minimum
   and the median of the repeats. It returns its timings and its output
   as JSON plus an `.npy` file.
4. The orchestrator checks the output against the reference before
   accepting the timing. A result that does not match is recorded as a
   mismatch, not as a time.
5. Results go to JSON Lines, one row per case and library, with the
   machine (CPU model, threads, GPU, power mode on the laptop) and the
   versions of every library.

Memory is a separate run, as it disturbs timing.

## Keeping it current

The comparison is against what users would install today, so the
scheduled run does not use a lock file: each run resolves the latest
release of every library (`uv` without a lock, `Pkg.update` in the Julia
environment). Our own previous release is the one exception, pinned by
version. Every result row records the exact versions that ran, so a run
can be reproduced and a change in a ratio traced to a release.

A library that breaks is isolated, not fatal:

- **It fails to install, or its API changed** and the adapter raises: its
  cases are recorded as `error` with the message, and the other libraries
  still run.
- **Its output no longer matches** the reference: recorded as `mismatch`.
- **Either way the workflow ends red,** and the job summary lists each
  failing library with its error and its version against the last
  version that worked. GitHub notifies on a failed scheduled run, so a
  breaking release shows up within a week. Fixing it means updating that
  adapter, or pinning the library below the breaking version in the
  registry until the adapter is updated.

Published ratios come only from runs where every library passed, so a
broken adapter never publishes a partial or wrong comparison.

## Where the pieces go

- `benchmark/harness/`: the orchestrator (Python, since most adapters
  are Python), the case expansion and validation, adapters in
  `benchmark/harness/adapters/` with their environments (`uv` for
  Python, a `Project.toml` for Julia).
- `benchmark/suites/`: `regression.toml`, `comparison.toml`, `gpu.toml`.
- `benchmark/benchmarks.jl`: the Julia regression `SUITE` (the
  BenchmarkTools convention), run with AirspeedVelocity's `benchpkg`
  for branch against `master` on the laptop.
- `.github/workflows/Benchmarks.yml`: the comparison suite, CPU only
  (see *Scheduling*).
- `benchmark/harness/report.py`: turns results into the job summary and
  the report page (see *Report*).

## Scheduling

`Benchmarks.yml` runs on three triggers:

```yaml
on:
  schedule:
    - cron: "17 3 * * 1"   # Mondays 03:17 UTC; off the hour, which is busiest
  push:
    tags: ["v*"]           # each release, from TagBot
  workflow_dispatch:       # by hand
```

- Scheduled runs are best effort: they can start late or, rarely, be
  skipped. Only the copy of the workflow on `master` is scheduled.
- GitHub disables schedules on a public repo after 60 days without a
  push, after an email warning; re-enabling is one click.
- A failed scheduled run notifies whoever last edited the cron line.
- The job has a timeout well under the 6-hour limit.

## Report

Three levels, all produced by `report.py` from the JSON Lines results:

1. **Job summary** of every run, written to `$GITHUB_STEP_SUMMARY`: each
   library's status and version (and for a failure, its error and the
   last version that worked), a ratio table per operation, and the
   runner's CPU and threads.
2. **History**: each passing run commits its results to
   `gh-pages/benchmarks/data/<date>.jsonl`, since Actions artifacts
   expire after 90 days.
3. **Report page** at `/benchmarks/` on the site, rebuilt from the
   history on each passing run: for each operation the latest ratios
   (their time ÷ ours) per case with date and versions; a plot per sweep
   (ratio against N, d or m, a line per library); the ratio over time for
   the base cases; the methodology in a paragraph; and a separate,
   labelled section with the laptop's GPU results.

The page lives outside Documenter's versioned folders, because results
change weekly while the docs change per release; the docs navigation
links to it. Static HTML with matplotlib SVG plots: no JavaScript
framework, no server. The same script renders a laptop run to a local
folder.

Before relying on it, check that `deploydocs` leaves `/benchmarks/` on
`gh-pages` alone, and give `Benchmarks.yml` and `Documentation.yml` one
concurrency group so they never push to `gh-pages` at once.

## What it replaces

| Today | Becomes |
|---|---|
| `benchmark/benchmark.jl`, `benchmark_config.yaml` | `benchmark/benchmarks.jl` (`SUITE`) and `suites/regression.toml` |
| `benchmark/gpu/bench.jl`, `gpu/rivals/` | `suites/gpu.toml` with the Julia, pySigLib and sigkernel adapters |
| `benchmark/sig_lanes/blocked_vs_pysiglib.py` | cases in `suites/comparison.toml` |
| `python/benchmarks/vs_pysiglib.py`, `benchmark.py` | the chen-signatures and pySigLib adapters |
| `python/examples/compare_pysiglib.py`, `benchmark_batches.py` | deleted; examples no longer benchmark |
| `sig-benchmarks` repository | archived, with a README pointing here |

## Steps

1. Operation definitions, case expansion and naming, input generation,
   with tests.
2. The Julia adapter and the orchestrator loop, end to end on `sig`.
3. Validation against the reference.
4. The Python adapters: chen-signatures, iisignature, pySigLib,
   sigkernel.
5. The suites, ported from the scripts in the table above; delete those
   scripts.
6. `benchmark/benchmarks.jl` and the AirspeedVelocity command in the
   README's Development section.
7. `report.py`, `Benchmarks.yml`, the history on `gh-pages` and the
   `/benchmarks/` page, linked from the docs.
8. GPU suite on the laptop.
9. Module doc, `design.md` boundary, archive `sig-benchmarks`, delete
   this plan.

## Settled while building

- **Reference:** iisignature for `sig` and `logsig`, as an independent
  check. It only runs in Float64; Float32 results are checked against its
  Float64 output.
- **Tolerances**, by dtype and mode, catch wrong results rather than rank
  precision (the error is recorded either way): Float64 forward 1e-9,
  Float64 gradient 1e-5, Float32 1e-4. Gradients are looser because
  iisignature's backprop is the least precise of the three: against
  ForwardDiff its `sig` gradient is off by about 3e-8 (N=200, d=3, m=4)
  and its `logsig` gradient by about 2e-6 (N=1000, d=5, m=2), where ours
  and pySigLib's are within 1e-14 (2026-12-15).
- **Slow libraries:** each case has a time budget (2 s by default). A
  slow call gets fewer warm-ups and repeats, down to one timed call, so
  a slow library such as iisignature costs about two calls per case.
  The per-case timeout (600 s) stays as the hard stop. Fast calls repeat
  until the budget runs out, up to 1000 times: with only 10 repeats, the
  minimum over a 0.3 ms case swung by 20–40% between runs; with the
  budget filled, ratios moved by at most 8% on the laptop (2026-12-15).
- **Memory is capped,** per adapter (8G on the laptop, 6G on GitHub) and
  for all adapters together (14G, 12G), with systemd scopes in one slice.
  A full run once took the laptop down: one Python process reached 20 GB
  and the kernel's OOM killer ended the whole session. Now a case beyond
  the cap kills only its adapter, is recorded as `oom`, and the adapter
  restarts. The large Grams need more than 6–8G in pySigLib (gradient,
  N=500) and sigkernel (N=500); that is their limit, reported, and not a
  failure of the run. On GitHub the cap needs the runner user's systemd
  manager, started by enabling lingering.
- **Libraries take turns case by case,** all adapters alive for the
  whole run, the order rotating from case to case. Run one library after
  another, each library's times came from its own stretch of time: two
  GitHub runs on the same CPU model differed by 27% in speed, unevenly
  over the run, and ratios moved by up to 40%. Taking turns puts a case's
  timings in the same stretch, so a slowdown shifts every library alike.
- **Kernels are validated by consensus,** as no library is a trustworthy
  reference there: an output agreeing with another library's is ok, one
  disagreeing with libraries that agree among themselves is a mismatch.
- **sigkernel is benchmarked forward only.** Its backward pass returns
  the gradient with respect to the first input only, and that gradient
  is wrong: it disagrees with ours and pySigLib's by about 30%, and with
  finite differences of sigkernel's own forward by over 100%
  (`compute_kernel` and `compute_Gram`, 2026-12-15). Timing it took half
  the run and compared against a wrong result. A `gradient_first` mode
  was built for it and dropped with it. Its forward values agree, and
  its CPU solver is Float64 only.
- **iisignature has no Linux wheels;** building it needs numpy at build
  time (declared in its adapter), a C++ compiler, and a Python with
  headers, so the Python adapters use uv's Python 3.12.

## Open questions

- **One source of cases for both suites.** Should `benchmarks.jl` build
  its `SUITE` from `regression.toml`, so a case means the same thing in
  both? One source of truth, at the cost of coupling. Blocks step 6.
