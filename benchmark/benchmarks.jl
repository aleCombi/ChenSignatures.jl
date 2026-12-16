# The regression suite for AirspeedVelocity (the BenchmarkTools `SUITE`
# convention), built from suites/regression.toml: the same cases, with the
# same ids, as the harness in benchmark/harness. Run from the repo root:
#
#   mkdir -p benchmark/results/asv
#   benchpkg --rev=master,dirty --script=benchmark/benchmarks.jl --add=Zygote \
#       --output-dir=benchmark/results/asv
#   benchpkgtable --rev=master,dirty --input-dir=benchmark/results/asv

using BenchmarkTools, ChenSignatures, Random, TOML, Zygote

const PARAMS = Dict(
    "sig" => ["N", "d", "m", "batch"],
    "logsig" => ["N", "d", "m", "batch"],
    "sig_kernel" => ["N", "M", "d", "batch", "dyadic_order", "static_kernel", "sigma"],
    "sig_gram" => ["N", "d", "B1", "B2", "dyadic_order", "static_kernel", "sigma"],
)

# Expansion as in benchmark/harness/sigbench/cases.py: the base, each sweep
# value on its own, then the hand-picked cases, without duplicates.
function cases(suite)
    out, seen = [], Set{String}()
    for (op, spec) in suite
        base = spec["base"]
        specs = [base]
        for (axis, values) in get(spec, "sweep", Dict())
            append!(specs, [merge(base, Dict(axis => v)) for v in values])
        end
        append!(specs, [merge(base, c) for c in get(spec, "case", [])])
        for s in specs, mode in get(s, "modes", ["forward"]), dtype in get(s, "dtypes", ["Float64"])
            p = Dict(k => s[k] for k in PARAMS[op])
            id = string(op, "/", join(("$k=$(p[k])" for k in PARAMS[op]), "/"),
                        "/", mode, "/", dtype, "/cpu")
            id in seen || (push!(seen, id); push!(out, (; id, op, p, mode, dtype)))
        end
    end
    return out
end

brownian(rng, T, N, d, b) = T.(cumsum(vcat(zeros(1, d, b), randn(rng, N - 1, d, b) ./ sqrt(N - 1)); dims=1))
kernel(p) = p["static_kernel"] == "rbf" ? RBFKernel(p["sigma"]) : LinearKernel()

function benchmark(c)
    rng = Xoshiro(20261215)
    T = c.dtype == "Float32" ? Float32 : Float64
    p, grad = c.p, c.mode == "gradient"
    if c.op in ("sig", "logsig")
        X = brownian(rng, T, p["N"], p["d"], p["batch"])
        f = c.op == "sig" ? (x -> sig(x, p["m"])) : let b = prepare(p["d"], p["m"]); x -> logsig(x, b) end
        return grad ? @benchmarkable(Zygote.gradient(x -> sum($f(x)), $X)) : @benchmarkable($f($X))
    end
    kw = (dyadic_order = p["dyadic_order"], static_kernel = kernel(p))
    if c.op == "sig_kernel"
        X = brownian(rng, T, p["N"], p["d"], p["batch"]); Y = brownian(rng, T, p["M"], p["d"], p["batch"])
        # a revision without the batched method loops over pairs
        f = hasmethod(sig_kernel, Tuple{Array{T,3},Array{T,3}}) ?
            ((a, b) -> sum(sig_kernel(a, b; kw...))) :
            ((a, b) -> sum(map((u, v) -> sig_kernel(u, v; kw...), eachslice(a; dims=3), eachslice(b; dims=3))))
    else
        X = brownian(rng, T, p["N"], p["d"], p["B1"]); Y = brownian(rng, T, p["N"], p["d"], p["B2"])
        f = (a, b) -> sum(sig_gram(a, b; kw...))
    end
    return grad ? @benchmarkable(Zygote.gradient($f, $X, $Y)) : @benchmarkable($f($X, $Y))
end

const SUITE = BenchmarkGroup()
for c in cases(TOML.parsefile(joinpath(@__DIR__, "suites", "regression.toml")))
    SUITE[c.id] = benchmark(c)
end
