# ChenSignatures.jl adapter.
#
# Protocol (shared by every adapter): on start, one JSON line
#   {"hello": {"library", "version", "supports": {op: {"modes", "dtypes", "devices"}}}}
# then, for each request line {"op", "mode", "dtype", "device", "params", "inputs",
# "output", "warmup", "repeats", "budget_s"}, one reply line
#   {"status": "ok", "first_ms", "times_ms"}  or  {"status": "error", "error"}.
# Inputs and outputs are .npy files in C order: paths are (batch, N, d).
# A request {"quit": true} ends the process.

using ChenSignatures, JSON, NPZ, Zygote

const SUPPORTS = Dict(
    op => Dict("modes" => ["forward", "gradient"], "dtypes" => ["Float64", "Float32"],
               "devices" => ["cpu"])
    for op in ("sig", "logsig"))

reply(x) = (println(stdout, JSON.json(x)); flush(stdout))

# (batch, N, d) as read from numpy -> (N, d, batch), the layout ChenSignatures takes.
to_julia(x) = permutedims(x, (2, 3, 1))
from_julia_path(g) = permutedims(g, (3, 1, 2))   # (N, d, batch) -> (batch, N, d)

function task(req)
    p = req["params"]
    m = p["m"]
    T = req["dtype"] == "Float32" ? Float32 : Float64
    P = T.(to_julia(npzread(req["inputs"]["path"])))
    op, mode = req["op"], req["mode"]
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
    npzwrite(req["output"], Float64.(out(y)))
    return Dict("status" => "ok", "first_ms" => first, "times_ms" => times)
end

reply(Dict("hello" => Dict("library" => "ChenSignatures.jl",
                           "version" => string(pkgversion(ChenSignatures)),
                           "threads" => Threads.nthreads(),
                           "supports" => SUPPORTS)))

for line in eachline(stdin)
    isempty(strip(line)) && continue
    req = JSON.parse(line)
    get(req, "quit", false) && break
    result = try
        run(req)
    catch e
        Dict("status" => "error", "error" => sprint(showerror, e)[1:min(end, 2000)])
    end
    reply(result)
end
