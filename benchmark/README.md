# Benchmarks

ChenSignatures.jl against the other signature libraries (its Python wrapper
chen-signatures, pySigLib, iisignature and sigkernel) on the same inputs,
each result checked before its time counts. Suites are TOML files in
[`suites/`](suites); the harness in [`harness/`](harness) runs each library
through a small adapter process, all of them taking turns case by case, each
capped in memory. Every week and on each release, GitHub Actions runs the
comparison suite against the latest release of every library and publishes
the ratios at <https://aleCombi.github.io/ChenSignatures.jl/benchmarks/>.

Needs Julia, [uv](https://docs.astral.sh/uv/), a C++ compiler (iisignature
builds from source) and systemd, for the memory caps. From `benchmark/harness`:

```bash
uv run sigbench cases ../suites/comparison.toml              # list the cases
uv run sigbench run ../suites/smoke.toml                     # a quick end-to-end check
uv run sigbench run ../suites/comparison.toml                # the full comparison
uv run sigbench run ../suites/smoke.toml --libraries ChenSignatures.jl,pySigLib,iisignature
uv run sigbench report ../results/<run> --absolute --markdown summary.md --html index.html
uv run pytest                                                # the harness's tests
```

Results go to `benchmark/results/<timestamp>/` (not committed).

The regression suite, ChenSignatures.jl against itself across revisions, runs
with [AirspeedVelocity](https://github.com/MilesCranmer/AirspeedVelocity.jl)
through [`benchmarks.jl`](benchmarks.jl). From the repo root:

```bash
julia --project=@airspeed -e 'using Pkg; Pkg.add("AirspeedVelocity"); Pkg.build("AirspeedVelocity")'  # once; scripts in ~/.julia/bin
mkdir -p benchmark/results/asv
benchpkg --rev=master,dirty --script=benchmark/benchmarks.jl --add=Zygote --output-dir=benchmark/results/asv
benchpkgtable --rev=master,dirty --input-dir=benchmark/results/asv
```

The GPU suite, `sig_gram` on CUDA, runs on a machine with an NVIDIA GPU
(GitHub's runners have none). The Python adapters need their `gpu` extra once;
the Julia adapter finds the GPU through CUDA.jl. From `benchmark/harness`:

```bash
uv sync --project adapters/python/pysiglib --extra gpu     # once
uv sync --project adapters/python/sigkernel --extra gpu    # once
uv run sigbench run ../suites/gpu.toml --libraries ChenSignatures.jl,pySigLib,sigkernel
```

Its results join the page as its GPU slides, from the latest GPU run in the
history on `gh-pages`. To publish a run, as ratios like the rest:

```bash
git worktree add ../../../pages gh-pages
uv run sigbench report ../results/<run> --public ../../../pages/benchmarks/data/<YYYY-MM-DDTHHMM>-gpu \
    --html ../../../pages/benchmarks/index.html --history ../../../pages/benchmarks/data
cd ../../../pages && git add benchmarks && git commit -m "Benchmarks: GPU run" && git push
```
