# ChenSignatures.jl adapter.
#
# Protocol (shared by every adapter): on start, one JSON line
#   {"hello": {"library", "version", "supports": {op: {"modes", "dtypes", "devices"}}, "cuda"}}
# (every combination supported; or, per op, a list of such tables)
# then, for each request line {"op", "mode", "dtype", "device", "params", "inputs",
# "output", "warmup", "repeats", "budget_s"}, one reply line
#   {"status": "ok", "first_ms", "times_ms"}  or  {"status": "error", "error"}
# ({"status": "oom", "error"} when the GPU's memory runs out).
# Inputs and outputs are .npy files in C order: paths are (batch, N, d).
# A request {"quit": true} ends the process.

using ChenSignatures, JSON, NPZ, Zygote, CUDA

# The GPU runs sig_gram only (ext/ChenSignaturesKernelAbstractionsExt.jl), on CUDA
# when a GPU is present.
const GPU = CUDA.functional()
const SUPPORTS = Dict(
    op => Dict("modes" => ["forward", "gradient"], "dtypes" => ["Float64", "Float32"],
               "devices" => op == "sig_gram" && GPU ? ["cpu", "gpu"] : ["cpu"])
    for op in ("sig", "logsig", "sig_kernel", "sig_gram"))

reply(x) = (println(stdout, JSON.json(x)); flush(stdout))

# (batch, N, d) as read from numpy -> (N, d, batch), the layout ChenSignatures takes.
to_julia(x) = permutedims(x, (2, 3, 1))
from_julia_path(g) = permutedims(g, (3, 1, 2))   # (N, d, batch) -> (batch, N, d)

# A gradient in numpy's C order, flattened, from a Julia (N, d, batch) array.
cflat(g) = vec(permutedims(g, (2, 1, 3)))

static_kernel(p) = p["static_kernel"] == "rbf" ? RBFKernel(p["sigma"]) :
                   p["static_kernel"] == "linear" ? LinearKernel() :
                   error("unknown static kernel $(p["static_kernel"])")

function kernel_task(req, T)
    p, op, mode = req["params"], req["op"], req["mode"]
    dev = req["device"] == "gpu" ? CuArray : identity
    load(name) = dev(T.(to_julia(npzread(req["inputs"][name]))))
    kw = (dyadic_order = p["dyadic_order"], static_kernel = static_kernel(p))
    if op == "sig_kernel"
        x, y = load("x"), load("y")              # batches of pairs
        mode == "forward" && return (() -> sig_kernel(x, y; kw...)), identity
        loss, a0, b0 = ((a, b) -> sig_kernel(a, b; kw...)), x, y
    else
        X, Y = load("X"), load("Y")
        mode == "forward" && return (() -> sig_gram(X, Y; kw...)), identity
        loss, a0, b0 = ((a, b) -> sig_gram(a, b; kw...)), X, Y
    end
    f = () -> Zygote.gradient((a, b) -> sum(loss(a, b)), a0, b0)
    return f, g -> vcat(cflat(Array(g[1])), cflat(Array(g[2])))
end

# A timed call on the GPU ends when the GPU's work does.
synced(f) = () -> CUDA.@sync f()

function task(req)
    p = req["params"]
    T = req["dtype"] == "Float32" ? Float32 : Float64
    op, mode = req["op"], req["mode"]
    if op in ("sig_kernel", "sig_gram")
        f, out = kernel_task(req, T)
        return req["device"] == "gpu" ? (synced(f), out) : (f, out)
    end
    m = p["m"]
    P = T.(to_julia(npzread(req["inputs"]["path"])))
    if op == "sig"
        f = mode == "forward" ? (() -> sig(P, m)) :
            (() -> Zygote.gradient(x -> sum(sig(x, m)), P)[1])
    elseif op == "logsig"
        basis = prepare(p["d"], m)   # setup, outside the timed region
        f = mode == "forward" ? (() -> logsig(P, basis)) :
            (() -> Zygote.gradient(x -> sum(logsig(x, basis)), P)[1])
    else
        error("unsupported operation $op")
    end
    out(y) = mode == "forward" ? permutedims(y, (2, 1)) : from_julia_path(y)  # -> (batch, L)
    return f, out
end

ms(t0) = (time_ns() - t0) / 1e6

# Warm-up and repeat counts that fit the case's time budget (same rule as
# adapters/python/adapter_protocol.py): a slow call gets fewer of each.
function fit(est_ms, warmup, repeats, budget_ms)
    fits = floor(Int, budget_ms / max(est_ms, 1e-6))
    w = min(warmup, fits ÷ 4)
    return w, max(1, min(repeats, fits - w))
end

function run(req)
    f, out = task(req)
    t0 = time_ns(); y = f(); first = ms(t0)
    # The first call includes compilation; a second call estimates the cost.
    t0 = time_ns(); f(); est = ms(t0)
    warmup, repeats = fit(est, req["warmup"], req["repeats"], req["budget_s"] * 1e3)
    for _ in 1:warmup
        f()
    end
    times = Float64[]
    for _ in 1:repeats
        t0 = time_ns(); f(); push!(times, ms(t0))
    end
    npzwrite(req["output"], Float64.(Array(out(y))))
    return Dict("status" => "ok", "first_ms" => first, "times_ms" => times)
end

# The package version, and the commit it runs: the benchmarks run the repo's
# code, which is ahead of the last release on master.
function our_version()
    v = string(pkgversion(ChenSignatures))
    rev = try
        readchomp(`git -C $(pkgdir(ChenSignatures)) describe --tags --always --dirty`)
    catch
        ""
    end
    return isempty(rev) ? v : "$v ($rev)"
end

reply(Dict("hello" => Dict("library" => "ChenSignatures.jl",
                           "version" => our_version(),
                           "threads" => Threads.nthreads(),
                           "cuda" => GPU ? string(CUDA.runtime_version()) : nothing,
                           "supports" => SUPPORTS)))

for line in eachline(stdin)
    isempty(strip(line)) && continue
    req = JSON.parse(line)
    get(req, "quit", false) && break
    result = try
        run(req)
    catch e
        Dict("status" => e isa CUDA.OutOfGPUMemoryError ? "oom" : "error",
             "error" => first(sprint(showerror, e), 2000))
    end
    if GPU  # return this case's GPU memory: the adapters share one GPU
        GC.gc(true)
        CUDA.reclaim()
    end
    reply(result)
end
