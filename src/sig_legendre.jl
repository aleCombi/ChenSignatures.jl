# Signatures by a Legendre moment scan (docs/src/algorithm.md, "Legendre moment scan").
#
# Split every word of length k >= a at its a-th letter, a = M ÷ 2, b = M - a.
# On segment i (increment v, s in [0,1]) with prefix and suffix signatures P(s), Q(s),
#   S^w = Σ_i Σ_r κ_r E_r[P_{w_1..w_{a-1-r}}] (Π_{j=a-r}^{a+r} v^{w_j}) E_r[Q_{w_{a+r+1}..w_k}],
# E_r the mean under a Beta(r+1, r+1) weight on [0,1], κ_r = Π_{s=1}^r -1/(4(2s-1)(2s+1)).
# The centre product depends only on the multiset of its 2r+1 letters, so mode r is one
# matrix product over segments: rows (head word, centre multiset), columns every tail
# word of length 0..b-r. Levels below a are the prefix totals.
#
# Layout: moments are n × (words) matrices, segments down a column; the words of
# lengths 0..L sit side by side, length ℓ at columns offs[ℓ+1]+1 : offs[ℓ+1]+d^ℓ, a word's
# index with its last letter fastest, as in `sig`.

const _LEG_TILE = 128

struct _LegPlan
    d::Int; M::Int; a::Int; b::Int; R::Int
    offs::Vector{Int}                       # offs[ℓ+1] = d^0 + … + d^(ℓ-1)
    msets::Vector{Vector{Vector{Int}}}      # msets[r+1][g]: sorted letters of multiset g
    msidx::Vector{Vector{Int32}}            # msidx[r+1][centre word + 1] = g
    kappa::Vector{Float64}                  # kappa[r+1] = κ_r
    cpar::Vector{Vector{NTuple{3,Int}}}     # cpar[r+1][g] = (g', x, y), r ≥ 1: g = g' ∪ {x, y}
end

function _multisets(d, s)
    out = Vector{Vector{Int}}()
    cur = zeros(Int, s)
    rec(p, lo) = p > s ? push!(out, copy(cur)) : for c in lo:d; cur[p] = c; rec(p + 1, c); end
    rec(1, 1)
    return out
end

# The split a = M ÷ 2 was the fastest of every a = 1..M tried (d = 5..16, M = 4..6;
# at M = 5 it beat a = 3 by 1.5-1.9×). Any a in 1..M gives the same result.
function _LegPlan(d::Int, M::Int, a::Int=max(M ÷ 2, 1))
    b = M - a; R = min(a - 1, b)
    offs = [sum(d^t for t in 0:ℓ-1; init=0) for ℓ in 0:M+1]
    msets = Vector{Vector{Vector{Int}}}(); msidx = Vector{Vector{Int32}}()
    for r in 0:R
        s = 2r + 1
        ms = _multisets(d, s)
        lookup = Dict(m => Int32(g) for (g, m) in enumerate(ms))
        idx = Vector{Int32}(undef, d^s)
        letters = zeros(Int, s)
        for q in 0:d^s-1
            for j in 1:s
                letters[j] = (q ÷ d^(s - j)) % d + 1
            end
            idx[q+1] = lookup[sort!(letters)]
        end
        push!(msets, ms); push!(msidx, idx)
    end
    kappa = [prod((-1 / (4 * (2s - 1) * (2s + 1)) for s in 1:r); init=1.0) for r in 0:R]
    # each centre of mode r ≥ 1 is one of mode r-1 times its first and last letters
    cpar = [NTuple{3,Int}[] for _ in 0:R]
    for r in 1:R
        prev = Dict(m => g for (g, m) in enumerate(msets[r]))
        cpar[r+1] = [(prev[m[2:end-1]], m[1], m[end]) for m in msets[r+1]]
    end
    return _LegPlan(d, M, a, b, R, offs, msets, msidx, kappa, cpar)
end

_leg_rows(p::_LegPlan, r) = p.d^(p.a - 1 - r) * length(p.msets[r+1])
_leg_cols(p::_LegPlan, r) = p.offs[p.b - r + 2]

struct _LegWork{T}
    p::_LegPlan
    V::Matrix{T}                 # n × d increments
    Pm::Vector{Matrix{T}}        # Pm[r+1]: E_r of prefixes, lengths 0..a-1-r
    Qm::Vector{Matrix{T}}        # Qm[r+1]: E_r of suffixes, lengths 0..b-r
    Cm::Vector{Matrix{T}}        # Cm[r+1]: κ_r × centre products, one column per multiset
    Prod::Vector{Matrix{T}}      # Prod[r+1]: cols × rows (tails down a column)
    Lt::Matrix{T}                # tile × max rows
    tot::Vector{T}               # prefix totals: levels 1..a-1, flat
    # reverse pass
    Vb::Matrix{T}; Pb::Vector{Matrix{T}}; Qb::Vector{Matrix{T}}; Cb::Vector{Matrix{T}}
    Gb::Vector{Matrix{T}}; Lb::Matrix{T}
end

function _LegWork{T}(p::_LegPlan, n::Int; reverse::Bool=false) where {T}
    d, a, b, R = p.d, p.a, p.b, p.R
    Pm = [zeros(T, n, p.offs[a - r + 1]) for r in 0:a-1]
    Qm = [zeros(T, n, p.offs[b - r + 2]) for r in 0:b]
    Cm = [zeros(T, n, length(p.msets[r+1])) for r in 0:R]
    Prod = [zeros(T, _leg_cols(p, r), _leg_rows(p, r)) for r in 0:R]
    maxrows = maximum(_leg_rows(p, r) for r in 0:R)
    tile = min(n, _LEG_TILE)
    Lt = zeros(T, tile, maxrows)
    tot = zeros(T, p.offs[a+1] - 1)               # levels 1..a-1
    z(A) = reverse ? zero(A) : similar(A, 0, 0)
    zv(As) = reverse ? [zero(A) for A in As] : Matrix{T}[]
    V = zeros(T, n, d)
    return _LegWork{T}(p, V, Pm, Qm, Cm, Prod, Lt, tot, z(V), zv(Pm), zv(Qm), zv(Cm),
                       zv(Prod), z(Lt))
end

# --- moments --------------------------------------------------------------------

function _leg_moments!(w::_LegWork{T}, X::AbstractMatrix) where {T}
    p = w.p; d, a, b, R, offs = p.d, p.a, p.b, p.R, p.offs
    N = size(X, 1); n = N - 1
    V, Pm, Qm = w.V, w.Pm, w.Qm
    half = T(1 / 2); twelfth = T(1 / 12)
    @inbounds for c in 1:d, i in 1:n
        V[i, c] = X[i+1, c] - X[i, c]
    end
    # prefixes: length 0 and 1
    @inbounds for r in 0:a-1
        fill!(view(Pm[r+1], :, 1), one(T))
        if a - 1 - r >= 1
            for c in 1:d, i in 1:n
                Pm[r+1][i, offs[2] + c] = X[i, c] - X[1, c] + V[i, c] / 2
            end
        end
    end
    # longer prefixes w = g c' c (h = g c'): mode 0 by an exclusive scan, then modes r ≥ 1
    @inbounds for ℓ in 2:a-1, q in 0:d^ℓ-1
        c = q % d + 1; h = q ÷ d; c2 = h % d + 1; g = h ÷ d
        cw = offs[ℓ+1] + q + 1; ch = offs[ℓ] + h + 1; cg = offs[ℓ-1] + g + 1
        P0 = Pm[1]; P1 = Pm[2]
        acc = zero(T)
        for i in 1:n
            e = P0[i, ch]; vc = V[i, c]
            P0[i, cw] = muladd(vc * e, half, acc) - V[i, c2] * vc * P1[i, cg] * twelfth
            acc += vc * e
        end
        for r in 1:a-1-ℓ
            k = T(1 / (4 * (2r + 1) * (2r + 3)))
            Pr = Pm[r+1]; Pp = Pm[r]; Pn = Pm[r+2]
            for i in 1:n
                Pr[i, cw] = Pp[i, cw] - k * V[i, c2] * V[i, c] * Pn[i, cg]
            end
        end
    end
    # suffixes, mirrored: u = c c' g (u⁺ = c' g), scans run backwards
    @inbounds for r in 0:b
        fill!(view(Qm[r+1], :, 1), one(T))
        if b - r >= 1
            for c in 1:d, i in 1:n
                Qm[r+1][i, offs[2] + c] = X[N, c] - X[i+1, c] + V[i, c] / 2
            end
        end
    end
    @inbounds for ℓ in 2:b, q in 0:d^ℓ-1
        c = q ÷ d^(ℓ-1) + 1; up = q % d^(ℓ-1); c2 = up ÷ d^(ℓ-2) + 1; g = up % d^(ℓ-2)
        cw = offs[ℓ+1] + q + 1; ch = offs[ℓ] + up + 1; cg = offs[ℓ-1] + g + 1
        Q0 = Qm[1]; Q1 = Qm[2]
        acc = zero(T)
        for i in n:-1:1
            e = Q0[i, ch]; vc = V[i, c]
            Q0[i, cw] = muladd(vc * e, half, acc) - V[i, c2] * vc * Q1[i, cg] * twelfth
            acc += vc * e
        end
        for r in 1:b-ℓ
            k = T(1 / (4 * (2r + 1) * (2r + 3)))
            Qr = Qm[r+1]; Qp = Qm[r]; Qn = Qm[r+2]
            for i in 1:n
                Qr[i, cw] = Qp[i, cw] - k * V[i, c2] * V[i, c] * Qn[i, cg]
            end
        end
    end
    # centres
    # centres: mode 0 is v itself (κ_0 = 1), mode r is (κ_r/κ_{r-1}) C_{r-1} v^x v^y
    copyto!(w.Cm[1], V)
    @inbounds for r in 1:R
        ρ = T(p.kappa[r+1] / p.kappa[r]); C = w.Cm[r+1]; Cp = w.Cm[r]
        for (gi, (gp, x, y)) in enumerate(p.cpar[r+1])
            @simd for i in 1:n
                C[i, gi] = ρ * Cp[i, gp] * V[i, x] * V[i, y]
            end
        end
    end
    # prefix totals, levels 1..a-1 (level ℓ: Σ_i v^c E_0[P_h])
    a >= 2 && @inbounds for c in 1:d
        w.tot[c] = X[N, c] - X[1, c]
    end
    @inbounds for ℓ in 2:a-1, q in 0:d^ℓ-1
        c = q % d + 1; ch = offs[ℓ] + q ÷ d + 1
        s = zero(T)
        for i in 1:n
            s += V[i, c] * Pm[1][i, ch]
        end
        w.tot[offs[ℓ+1] + q] = s
    end
    return w
end

# Lt[1:tl, rows] = E_r[P_head] .* C_r[centre] for segments i0 .. i0+tl-1.
function _leg_left!(Lt::Matrix{T}, w::_LegWork{T}, r::Int, i0::Int, tl::Int) where {T}
    p = w.p
    nh = p.d^(p.a - 1 - r); h0 = p.offs[p.a - r]
    P = w.Pm[r+1]; C = w.Cm[r+1]
    @inbounds for gi in 1:length(p.msets[r+1]), h in 1:nh
        row = (gi - 1) * nh + h
        for t in 1:tl
            Lt[t, row] = P[i0 + t - 1, h0 + h] * C[i0 + t - 1, gi]
        end
    end
    return Lt
end

# Walks the words of levels a..M in order, calling f(j, PT, base + t, row) for the
# mode-r term of the word at flat position j + t (t = 1..d^tail): head, centre and
# tail are nested loops, so tails are contiguous in both the output and PT.
@inline function _leg_walk(f, p::_LegPlan, Prod)
    d, a = p.d, p.a
    o = p.offs[a+1] - 1
    @inbounds for k in a:p.M
        for r in 0:min(p.R, k - a)
            tl = k - a - r; nh = d^(a - 1 - r); dc = d^(2r + 1); dt = d^tl
            base = p.offs[tl+1]; PT = Prod[r+1]; mi = p.msidx[r+1]
            for head in 0:nh-1, centre in 0:dc-1
                row = (Int(mi[centre+1]) - 1) * nh + head + 1
                f(o + (head * dc + centre) * dt, PT, base, row, dt)
            end
        end
        o += d^k
    end
    return nothing
end

# Signature (levels 1..M) of the path X into res[:, col].
function _sig_leg!(res::AbstractMatrix{T}, col::Int, X::AbstractMatrix{T}, w::_LegWork{T}) where {T}
    p = w.p; n = size(X, 1) - 1
    _leg_moments!(w, X)
    for r in 0:p.R
        Pr = w.Prod[r+1]
        rows = size(Pr, 2)
        if p.a - 1 - r == 0           # empty head: E_r[P_∅] = 1, the left factor is C
            LinearAlgebra.mul!(Pr, transpose(w.Qm[r+1]), w.Cm[r+1])
            continue
        end
        fill!(Pr, zero(T))
        for i0 in 1:size(w.Lt, 1):n
            tl = min(size(w.Lt, 1), n - i0 + 1)
            _leg_left!(w.Lt, w, r, i0, tl)
            LinearAlgebra.mul!(Pr, transpose(view(w.Qm[r+1], i0:i0+tl-1, :)),
                               view(w.Lt, 1:tl, 1:rows), one(T), one(T))
        end
    end
    j = 0
    @inbounds for v in w.tot
        res[j += 1, col] = v
    end
    @inbounds for k in j+1:size(res, 1)
        res[k, col] = zero(T)
    end
    _leg_walk(p, w.Prod) do q0, PT, base, row, dt
        @inbounds @simd for t in 1:dt
            res[q0 + t, col] += PT[base + t, row]
        end
    end
    return res
end

# --- reverse pass ------------------------------------------------------------------

# ∂L/∂X into X̄ (overwritten) from the cotangent ȳ of the signature (levels 1..M).
function _sig_leg_vjp!(X̄::AbstractMatrix{T}, X::AbstractMatrix{T}, ȳ::AbstractVector,
                       w::_LegWork{T}) where {T}
    p = w.p; d, a, b, R, offs = p.d, p.a, p.b, p.R, p.offs
    N = size(X, 1); n = N - 1
    _leg_moments!(w, X)
    V, Pm, Qm, Cm = w.V, w.Pm, w.Qm, w.Cm
    Vb, Pb, Qb, Cb, Gb = w.Vb, w.Pb, w.Qb, w.Cb, w.Gb
    half = T(1 / 2); twelfth = T(1 / 12)
    # Qb[r+1] (r ≤ R), and Cb[r+1] of a mode with an empty head, are written by the
    # products with β = 0; the rest accumulate and start from zero
    fill!(X̄, zero(T)); fill!(Vb, zero(T))
    foreach(A -> fill!(A, zero(T)), Pb); foreach(A -> fill!(A, zero(T)), Gb)
    for r in R+1:b
        fill!(Qb[r+1], zero(T))
    end
    for r in 0:R
        a - 1 - r == 0 || fill!(Cb[r+1], zero(T))
    end
    # seed: level 1, prefix totals, then the products
    a >= 2 && @inbounds for c in 1:d
        X̄[N, c] += ȳ[c]; X̄[1, c] -= ȳ[c]
    end
    @inbounds for ℓ in 2:a-1, q in 0:d^ℓ-1
        yb = T(ȳ[offs[ℓ+1] + q])
        c = q % d + 1; ch = offs[ℓ] + q ÷ d + 1
        for i in 1:n
            Vb[i, c] += yb * Pm[1][i, ch]
            Pb[1][i, ch] += yb * V[i, c]
        end
    end
    _leg_walk(p, Gb) do q0, GT, base, row, dt
        @inbounds @simd for t in 1:dt
            GT[base + t, row] += T(ȳ[q0 + t])
        end
    end
    # products: L̄t = Q_tile Ḡᵀ, Q̄_tile += Lt Ḡ, then the Hadamard adjoint
    @inbounds for r in 0:R
        rows = size(Gb[r+1], 2)
        nh = d^(a - 1 - r); h0 = offs[a - r]
        if a - 1 - r == 0             # empty head: C̄ = Q Ḡ, Q̄ = C Ḡᵀ, nothing to P_∅
            LinearAlgebra.mul!(Cb[r+1], Qm[r+1], Gb[r+1])
            LinearAlgebra.mul!(Qb[r+1], Cm[r+1], transpose(Gb[r+1]))
            continue
        end
        for i0 in 1:size(w.Lt, 1):n
            tl = min(size(w.Lt, 1), n - i0 + 1)
            Lt = view(w.Lt, 1:tl, 1:rows); Lb = view(w.Lb, 1:tl, 1:rows)
            _leg_left!(w.Lt, w, r, i0, tl)
            Qt = view(Qm[r+1], i0:i0+tl-1, :)
            LinearAlgebra.mul!(Lb, Qt, Gb[r+1])
            LinearAlgebra.mul!(view(Qb[r+1], i0:i0+tl-1, :), Lt, transpose(Gb[r+1]))
            for gi in 1:length(p.msets[r+1]), h in 1:nh
                row = (gi - 1) * nh + h
                for t in 1:tl
                    i = i0 + t - 1
                    lb = Lb[t, row]
                    Pb[r+1][i, h0 + h] += lb * Cm[r+1][i, gi]
                    Cb[r+1][i, gi] += lb * Pm[r+1][i, h0 + h]
                end
            end
        end
    end
    # centres: the forward recursion C_r = ρ C_{r-1} v^x v^y, backwards
    @inbounds for r in R:-1:1
        ρ = T(p.kappa[r+1] / p.kappa[r]); CB = Cb[r+1]; Cp = Cm[r]; CpB = Cb[r]
        for (gi, (gp, x, y)) in enumerate(p.cpar[r+1])
            @simd for i in 1:n
                cb = ρ * CB[i, gi]
                vx = V[i, x]; vy = V[i, y]; cp = Cp[i, gp]
                CpB[i, gp] = muladd(cb * vx, vy, CpB[i, gp])
                Vb[i, x] = muladd(cb * cp, vy, Vb[i, x])
                Vb[i, y] = muladd(cb * cp, vx, Vb[i, y])
            end
        end
    end
    @inbounds for c in 1:d
        @simd for i in 1:n
            Vb[i, c] += Cb[1][i, c]
        end
    end
    # suffix moments, longest first
    @inbounds for ℓ in b:-1:2, q in 0:d^ℓ-1
        c = q ÷ d^(ℓ-1) + 1; up = q % d^(ℓ-1); c2 = up ÷ d^(ℓ-2) + 1; g = up % d^(ℓ-2)
        cw = offs[ℓ+1] + q + 1; ch = offs[ℓ] + up + 1; cg = offs[ℓ-1] + g + 1
        for r in b-ℓ:-1:1
            k = T(1 / (4 * (2r + 1) * (2r + 3)))
            for i in 1:n
                ab = Qb[r+1][i, cw]
                Qb[r][i, cw] += ab
                t = -k * ab
                e = Qm[r+2][i, cg]
                Vb[i, c2] += t * V[i, c] * e
                Vb[i, c] += t * V[i, c2] * e
                Qb[r+2][i, cg] += t * V[i, c] * V[i, c2]
            end
        end
        A = zero(T)                       # Σ_{i<j} ā_i
        for i in 1:n
            ab = Qb[1][i, cw]; vc = V[i, c]; e0 = Qm[1][i, ch]; e1 = Qm[2][i, cg]
            v2 = V[i, c2]; at = ab * twelfth
            Vb[i, c] += muladd(A, e0, muladd(ab * half, e0, -at * v2 * e1))
            Qb[1][i, ch] = muladd(muladd(ab, half, A), vc, Qb[1][i, ch])
            Vb[i, c2] -= at * vc * e1
            Qb[2][i, cg] -= at * vc * v2
            A += ab
        end
    end
    @inbounds for r in 0:b-1, c in 1:d, i in 1:n
        ab = Qb[r+1][i, offs[2] + c]
        X̄[N, c] += ab; X̄[i+1, c] -= ab; Vb[i, c] += ab * half
    end
    # prefix moments, longest first
    @inbounds for ℓ in a-1:-1:2, q in 0:d^ℓ-1
        c = q % d + 1; h = q ÷ d; c2 = h % d + 1; g = h ÷ d
        cw = offs[ℓ+1] + q + 1; ch = offs[ℓ] + h + 1; cg = offs[ℓ-1] + g + 1
        for r in a-1-ℓ:-1:1
            k = T(1 / (4 * (2r + 1) * (2r + 3)))
            for i in 1:n
                ab = Pb[r+1][i, cw]
                Pb[r][i, cw] += ab
                t = -k * ab
                e = Pm[r+2][i, cg]
                Vb[i, c2] += t * V[i, c] * e
                Vb[i, c] += t * V[i, c2] * e
                Pb[r+2][i, cg] += t * V[i, c] * V[i, c2]
            end
        end
        A = zero(T)                       # Σ_{i>j} ā_i
        for i in n:-1:1
            ab = Pb[1][i, cw]; vc = V[i, c]; e0 = Pm[1][i, ch]; e1 = Pm[2][i, cg]
            v2 = V[i, c2]; at = ab * twelfth
            Vb[i, c] += muladd(A, e0, muladd(ab * half, e0, -at * v2 * e1))
            Pb[1][i, ch] = muladd(muladd(ab, half, A), vc, Pb[1][i, ch])
            Vb[i, c2] -= at * vc * e1
            Pb[2][i, cg] -= at * vc * v2
            A += ab
        end
    end
    @inbounds for r in 0:a-2, c in 1:d, i in 1:n
        ab = Pb[r+1][i, offs[2] + c]
        X̄[i, c] += ab; X̄[1, c] -= ab; Vb[i, c] += ab * half
    end
    @inbounds for c in 1:d, i in 1:n
        X̄[i+1, c] += Vb[i, c]; X̄[i, c] -= Vb[i, c]
    end
    return X̄
end

# Plans depend only on (d, M) and are reused across calls and threads.
const _LEG_PLANS = Dict{Tuple{Int,Int},_LegPlan}()
const _LEG_PLANS_LOCK = ReentrantLock()
_leg_plan(d::Int, M::Int) = lock(() -> get!(() -> _LegPlan(d, M), _LEG_PLANS, (d, M)), _LEG_PLANS_LOCK)

# ---------------------------------------------------------------------------
# When to use it. Measured against the Horner code on a Ryzen 7 4800HS, 1 thread,
# OpenBLAS, N = 1000, batch 32, 2026-12-17 (power state shifts the balance between
# the lanes and the matrix products; these hold on battery and on mains power):
# - one path at a time (a single path, or a batch the lanes do not take): faster
#   from M = 4 and D^M ≈ 500 on, 1.2-3× (d = 16, m = 4, Float64: 161 vs 283 ms
#   forward, 351 vs 949 reverse);
# - against the lanes (sig_lanes.jl), forward: faster or equal from D^M = 10^4
#   (d = 5, m = 6: 51 vs 81 ms; d = 10, m = 5: 246 vs 731), slower at d ≤ 3,
#   m = 6 and at d ≤ 6, m = 4, mixed in between;
# - against the lanes, reverse: in Float64 faster from D^M ≈ 15 000 (d = 5, m = 6:
#   127 vs 141 ms), equal at d = 8, m = 5; in Float32 slower up to d = 12, m = 4
#   (79 vs 61 ms), faster from d = 16, m = 4 (199 vs 218).
# ---------------------------------------------------------------------------

_leg_type(::Type{T}) where {T} = T <: Union{Float32,Float64}
_leg_ok(::Type{T}, D, M) where {T} = _leg_type(T) && M >= 4 && D^M >= 512
_leg_fwd_ok(::Type{T}, D, M, W) where {T} = _leg_ok(T, D, M) && (W == 0 || D^M >= 10_000)
_leg_vjp_ok(::Type{T}, D, M, W) where {T} =
    _leg_ok(T, D, M) && (W == 0 || D^M >= (T === Float64 ? 15_000 : 50_000))

function _sig_leg_single(path::AbstractMatrix{T}, M::Int) where {T}
    N, D = size(path)
    res = Matrix{T}(undef, sum(D^k for k in 1:M), 1)
    _sig_leg!(res, 1, path, _LegWork{T}(_leg_plan(D, M), N - 1))
    return vec(res)
end

_sig_leg_vjp_single(path::AbstractMatrix{T}, ȳ::AbstractVector, M::Int) where {T} =
    _sig_leg_vjp!(similar(path, T, size(path)), path, ȳ,
                  _LegWork{T}(_leg_plan(size(path, 2), M), size(path, 1) - 1; reverse=true))

# Runs `f(tid, ntask)` on `ntask` tasks, or inline for one.
function _leg_tasks(f, B::Int, threaded::Bool)
    ntask = threaded ? min(Threads.nthreads(), B) : 1
    if ntask == 1
        f(1, 1)
    else
        @sync for t in 1:ntask
            Threads.@spawn f(t, ntask)
        end
    end
    return nothing
end

function _sig_batch_leg!(res::AbstractMatrix{T}, X::AbstractArray{T,3}, M::Int,
                         threaded::Bool) where {T}
    N, D, B = size(X)
    p = _leg_plan(D, M)
    _leg_tasks(B, threaded) do tid, ntask
        w = _LegWork{T}(p, N - 1)
        for b in tid:ntask:B
            _sig_leg!(res, b, view(X, :, :, b), w)
        end
    end
    return res
end

function _sig_leg_vjp_batch!(X̄::AbstractArray{T,3}, X::AbstractArray{T,3}, Ȳ::AbstractMatrix,
                             M::Int, threaded::Bool) where {T}
    N, D, B = size(X)
    p = _leg_plan(D, M)
    _leg_tasks(B, threaded) do tid, ntask
        w = _LegWork{T}(p, N - 1; reverse=true)
        for b in tid:ntask:B
            _sig_leg_vjp!(view(X̄, :, :, b), view(X, :, :, b), view(Ȳ, :, b), w)
        end
    end
    return X̄
end
