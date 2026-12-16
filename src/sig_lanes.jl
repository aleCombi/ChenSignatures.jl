# Lane-batched signatures: W paths at once, coefficient-major, so each SIMD register
# holds the same coefficient of W paths. Used by the batched `sig` for Float32/Float64.
#
# Per segment the update is the Horner form of S ← S ⊗ exp(z): for each level k from M
# down to 2, build (z/k)⊗((z/(k-1))⊗(... + S₁) + S_{k-2}) ... and accumulate into S_k.
# The loops are generated with constant offsets, and the increments z/j are hoisted.

# Full SIMD width on AVX2: 4 Float64 or 8 Float32 lanes per register.
_lane_width(::Type{Float64}) = 4
_lane_width(::Type{Float32}) = 8

# Code for chain k of the Horner update, with constant offsets: the factors
# Wk_i = (z/(k-i+1))(Wk_{i-1} + S_{i-1}) up to level k-2, then the last two levels
# fused, so Wk_{k-1} is never stored: for each row of level k-2,
#   a = (z/2)_{d'}(Wk_{k-2} + S_{k-2}) + S_{k-1}  and  S_k += a ⊗ z.
# Not storing Wk_{k-1}, the largest factor, saves most of the stores, which bound
# this loop: 1.2x on the forward at d = 5, m = 6 and at d = 10, m = 4 (Ryzen 7 4800HS).
function _chain_lanes_expr(k::Int, D::Int)
    off = Tuple(sum(D^j for j in 0:q-1; init=0) for q in 0:k+1)
    ex = Expr(:block)
    push!(ex.args, :(for d in 1:$D; @inbounds Wk[1 + d] = inc[$((k-1)*D) + d]; end))
    if k == 2
        s1 = off[2]; s2 = off[3]
        final = :(Base.Cartesian.@nexprs $D d -> (S[$s2 + w*$D + d] = muladd.(a, z_d, S[$s2 + w*$D + d])))
        push!(ex.args, quote
            Base.Cartesian.@nexprs $D d -> (z_d = @inbounds inc[d])
            @inbounds for w in 0:$(D-1)
                a = Wk[$(s1+1)+w] + S[$(s1+1)+w]
                $final
            end
        end)
        return ex
    end
    for i in 1:k-3
        s0 = off[i+1]; s1 = off[i+2]; cnt = s1 - s0; io = (k-i-1)*D
        push!(ex.args, quote
            Base.Cartesian.@nexprs $D d -> (c_d = @inbounds inc[$io + d])
            @inbounds for w in 0:$(cnt-1)
                a = Wk[$(s0+1)+w] + S[$(s0+1)+w]
                Base.Cartesian.@nexprs $D d -> (Wk[$s1 + w*$D + d] = a .* c_d)
            end
        end)
    end
    s0 = off[k-1]; s1 = off[k]; s2 = off[k+1]; cnt = s1 - s0
    final = :(Base.Cartesian.@nexprs $D d -> (S[$s2 + r*$D + d] = muladd.(a, z_d, S[$s2 + r*$D + d])))
    push!(ex.args, quote
        Base.Cartesian.@nexprs $D d -> (c_d = @inbounds inc[$D + d])
        Base.Cartesian.@nexprs $D d -> (z_d = @inbounds inc[d])
        @inbounds for w in 0:$(cnt-1)
            a0 = Wk[$(s0+1)+w] + S[$(s0+1)+w]
            Base.Cartesian.@nexprs $D e -> begin
                r = w*$D + e - 1
                a = muladd.(a0, c_e, S[$(s1+1) + r])
                $final
            end
        end
    end)
    return ex
end

@generated function _horner_lanes!(S, Wk, inc, ::Val{D}, ::Val{M}) where {D,M}
    ex = Expr(:block)
    for k in M:-1:2
        push!(ex.args, _chain_lanes_expr(k, D))
    end
    push!(ex.args, :(return nothing))
    ex
end

# Signatures of paths b0+1 … b0+nl (nl ≤ W) into res[:, b0+1:b0+nl]. Unused lanes
# repeat the last path, so they stay finite and are simply not written out.
function _sig_lanes!(res::AbstractMatrix{T}, X::AbstractArray{T,3}, b0::Int, nl::Int,
                     ::Val{D}, ::Val{M}, ::Val{W}, S::Vector{SVector{W,T}},
                     Wk::Vector{SVector{W,T}}, inc::Vector{SVector{W,T}}) where {T,D,M,W}
    V = SVector{W,T}
    N = size(X, 1)
    RECIP = ntuple(j -> inv(T(j)), Val(M))
    fill!(S, zero(V))
    ll = ntuple(l -> b0 + min(l, nl), Val(W))
    prev = ntuple(d -> V(ntuple(l -> @inbounds(X[1, d, ll[l]]), Val(W))), Val(D))
    @inbounds for n in 1:N-1
        cur = ntuple(d -> V(ntuple(l -> X[n+1, d, ll[l]], Val(W))), Val(D))
        for d in 1:D
            z = cur[d] - prev[d]
            for j in 1:M
                inc[(j-1)*D + d] = z * RECIP[j]
            end
        end
        _horner_lanes!(S, Wk, inc, Val(D), Val(M))
        prev = cur
        for d in 1:D
            S[1 + d] += inc[d]
        end
    end
    L = size(res, 1)
    @inbounds for l in 1:nl, j in 1:L
        res[j, b0+l] = S[j+1][l]
    end
    return res
end

# Batched signatures through the lane kernel. Full chunks of W paths go through the
# lanes; a remainder of fewer than W/2 paths is cheaper one path at a time.
function _sig_batch_lanes!(res::AbstractMatrix{T}, X::AbstractArray{T,3}, ::Val{D}, ::Val{M},
                           ::Val{W}, threaded::Bool) where {T,D,M,W}
    B = size(X, 3)
    nfull, r = divrem(B, W)
    nchunks = nfull + (2r >= W)
    L = size(res, 1) + 1
    work = function (tid, ntask)
        V = SVector{W,T}
        S = zeros(V, L); Wk = zeros(V, L); inc = zeros(V, D * M)
        for c in tid:ntask:nchunks
            b0 = (c - 1) * W
            _sig_lanes!(res, X, b0, min(W, B - b0), Val(D), Val(M), Val(W), S, Wk, inc)
        end
        # scalar tail
        if nchunks == nfull && r > 0
            out = Tensor{T,D,M}(); ws = SignatureWorkspace{T,D,M}()
            for i in (nfull * W + tid):ntask:B
                signature_path!(out, @view(X[:, :, i]), ws)
                _copy_levels!(res, i, out)
            end
        end
        return nothing
    end
    ntask = threaded ? min(Threads.nthreads(), max(nchunks, 1)) : 1
    if ntask == 1
        work(1, 1)
    else
        @sync for t in 1:ntask
            Threads.@spawn work(t, ntask)
        end
    end
    return res
end

# Lane width for the batched `sig` and its reverse pass, or 0 to compute one path at
# a time. Measured on a Ryzen 7 4800HS (AVX2, 8 cores / 16 threads) against the
# per-path code:
# - the lanes gain 1.2–7× per path on one thread, most at small d; at d = 10 in
#   Float64 1.5× forward and 2.2× reverse, and nothing forward at d = 16 (slower
#   once threaded), so Float64 stops at d = 10;
# - threaded: full width when every thread gets a group. With fewer groups, at d ≤ 4
#   half-width groups still beat the per-path code as long as at least half the
#   threads get one (like pySigLib, which also keeps lanes on few groups at small d);
#   at larger d the per-path code parallelises better.
function _lane_plan(::Type{T}, D, B, threaded) where {T}
    T <: Union{Float32,Float64} || return 0
    D <= (T === Float64 ? 10 : 16) || return 0
    W = _lane_width(T)
    B >= W || return 0
    threaded || return W
    nt = Threads.nthreads()
    cld(B, W) >= nt && return W
    D <= 4 || return 0
    return cld(B, W ÷ 2) >= max(nt ÷ 2, 1) ? W ÷ 2 : 0
end

# One path at a time, the fallback of the batched `sig`. Each task owns one tensor and
# workspace and writes into its columns of `res`, so nothing is allocated per path.
function _sig_batch_scalar!(res::AbstractMatrix{T}, X::AbstractArray{T,3}, ::Val{D}, ::Val{M},
                            threaded::Bool) where {T,D,M}
    B = size(X, 3)
    work = function (tid, ntask)
        out = Tensor{T,D,M}(); ws = SignatureWorkspace{T,D,M}()
        for i in tid:ntask:B
            signature_path!(out, @view(X[:, :, i]), ws)
            _copy_levels!(res, i, out)
        end
        return nothing
    end
    ntask = threaded ? min(Threads.nthreads(), B) : 1
    if ntask == 1
        work(1, 1)
    else
        @sync for t in 1:ntask
            Threads.@spawn work(t, ntask)
        end
    end
    return res
end

# Levels 1…M of `t` into column `i` of `res`, the layout of `_flatten_tensor`.
@inline function _copy_levels!(res::AbstractMatrix, i::Int, t::Tensor{T,D,M}) where {T,D,M}
    j = 1
    @inbounds for k in 1:M
        s = t.offsets[k+1]
        for q in 1:D^k
            res[j, i] = t.coeffs[s + q]
            j += 1
        end
    end
    return res
end

# ---------------------------------------------------------------------------
# Reverse pass in lanes: the algorithm of `sig_pullback!` (backward.jl) on W paths
# at once, each coefficient an SVector over the paths.
# ---------------------------------------------------------------------------

# Adjoint of one Horner step, as `_horner_step_adjoint!` (backward.jl) but in
# lanes, generated like `_horner_lanes!` with constant offsets. S holds S_{j-1},
# G holds G_j on entry and G_{j-1} on exit; inc[(i-1)D + d] = z_d / i. Returns z̄
# as D vectors over the paths.
@generated function _step_adjoint_lanes!(G::Vector{V}, S::Vector{V}, U::Vector{V},
                                         A1::Vector{V}, A2::Vector{V}, inc::Vector{V},
                                         ::Val{D}, ::Val{M}) where {V,D,M}
    T = eltype(V)
    off = Tuple(sum(D^j for j in 0:k-1; init=0) for k in 0:M+1)  # off[k+1]: level k
    uoff = Tuple(sum(D^q for q in 1:i-1; init=0) for i in 1:M)     # uoff[i]: u_i in U
    ex = quote
        Base.Cartesian.@nexprs $D d -> (zb_d = @inbounds G[$(off[2]) + d])
    end
    for k in 2:M
        # u_1..u_{k-1} of chain k: u_1 = z/k + S_1, u_{i+1} = (z/(k-i)) u_i + S_{i+1}
        ik = (k - 1) * D
        push!(ex.args, :(Base.Cartesian.@nexprs $D d ->
            (@inbounds U[$(uoff[1]) + d] = inc[$ik + d] + S[$(off[2]) + d])))
        for i in 1:k-2
            ic = (k - i - 1) * D; s0 = uoff[i]; s1 = uoff[i+1]; so = off[i+2]; cnt = D^i
            push!(ex.args, quote
                Base.Cartesian.@nexprs $D d -> (c_d = @inbounds inc[$ic + d])
                @inbounds for w in 0:$(cnt-1)
                    u = U[$(s0+1) + w]
                    Base.Cartesian.@nexprs $D d ->
                        (U[$s1 + w*$D + d] = muladd.(u, c_d, S[$so + w*$D + d]))
                end
            end)
        end
        # reverse sweep: v̄_k = G_k, then ping-pong in A2/A1
        src, so = :G, off[k+1]
        out, other = :A2, :A1
        for i in k-1:-1:1
            ic = (k - i - 1) * D; gi = off[i+1]; u0 = uoff[i]; len = D^i
            c = inv(T(k - i))
            push!(ex.args, quote
                Base.Cartesian.@nexprs $D d -> (c_d = @inbounds inc[$ic + d])
                Base.Cartesian.@nexprs $D d -> (a_d = zero(V))
                @inbounds for w in 0:$(len-1)
                    Base.Cartesian.@nexprs $D d -> (v_d = $src[$so + w*$D + d])
                    ub = v_1 .* c_1
                    Base.Cartesian.@nexprs $(D-1) d -> (ub = muladd.(v_{d+1}, c_{d+1}, ub))
                    ur = U[$(u0+1) + w]
                    Base.Cartesian.@nexprs $D d -> (a_d = muladd.(v_d, ur, a_d))
                    $out[w + 1] = ub
                    G[$(gi+1) + w] += ub
                end
                Base.Cartesian.@nexprs $D d -> (zb_d = muladd.(a_d, $c, zb_d))
            end)
            src, so, out, other = out, 0, other, out
        end
        ck = inv(T(k))
        push!(ex.args, :(Base.Cartesian.@nexprs $D d ->
            (zb_d = muladd.(@inbounds($src[$so + d]), $ck, zb_d))))
    end
    push!(ex.args, :(return Base.Cartesian.@ntuple $D d -> zb_d))
    return ex
end

# Scratch for the reverse pass of W paths in lanes.
struct _BackLanes{V}
    S::Vector{V}; G::Vector{V}; Wk::Vector{V}; inc::Vector{V}
    U::Vector{V}; A1::Vector{V}; A2::Vector{V}
    off::Vector{Int}; uoff::Vector{Int}
end

function _BackLanes{V}(D::Int, M::Int) where {V}
    L = sum(D^k for k in 0:M)
    off = [sum(D^j for j in 0:k-1; init=0) for k in 0:M+1]
    uoff = [sum(D^q for q in 1:i-1; init=0) for i in 1:max(M, 1)]
    nU = sum(D^i for i in 1:M-1; init=0)
    nA = D^max(M - 1, 1)
    z() = zero(V)
    return _BackLanes{V}(fill(z(), L), fill(z(), L), fill(z(), L), fill(z(), D * M),
                         fill(z(), max(nU, 1)), fill(z(), nA), fill(z(), nA), off, uoff)
end

# ∂L/∂X for paths b0+1 … b0+nl (nl ≤ W) into X̄[:, :, b0+1:b0+nl], from their
# signatures Y and cotangents Ȳ (levels 1..M per column). Needs M ≥ 2. Unused
# lanes repeat the last path and are not written out.
function _sig_vjp_lanes!(X̄::AbstractArray{T,3}, X::AbstractArray{T,3}, Y::AbstractMatrix,
                         Ȳ::AbstractMatrix, b0::Int, nl::Int, ::Val{D}, ::Val{M}, ::Val{W},
                         ws::_BackLanes{SVector{W,T}}) where {T,D,M,W}
    V = SVector{W,T}
    S, G, Wk, inc, off, uoff = ws.S, ws.G, ws.Wk, ws.inc, ws.off, ws.uoff
    N = size(X, 1)
    RECIP = ntuple(j -> inv(T(j)), Val(M))
    ll = ntuple(l -> b0 + min(l, nl), Val(W))
    S[1] = V(ntuple(_ -> one(T), Val(W))); G[1] = zero(V)
    @inbounds for j in 1:size(Y, 1)
        S[j+1] = V(ntuple(l -> T(Y[j, ll[l]]), Val(W)))
        G[j+1] = V(ntuple(l -> T(Ȳ[j, ll[l]]), Val(W)))
    end
    # x̄_{j+1} = z̄_j - z̄_{j+1}: carry z̄_{j+1} from the previous step
    znext = ntuple(_ -> zero(V), Val(D))
    cur = ntuple(d -> V(ntuple(l -> @inbounds(X[N, d, ll[l]]), Val(W))), Val(D))
    @inbounds for j in N-1:-1:1
        prev = ntuple(d -> V(ntuple(l -> X[j, d, ll[l]], Val(W))), Val(D))
        # S_j -> S_{j-1} below the top level: the adjoint never reads S_M
        for d in 1:D
            z = prev[d] - cur[d]             # -z_j
            for i in 1:M-1
                inc[(i-1)*D + d] = z * RECIP[i]
            end
        end
        _horner_lanes!(S, Wk, inc, Val(D), Val(M - 1))
        for d in 1:D
            S[1 + d] += inc[d]
        end
        for d in 1:D
            z = cur[d] - prev[d]
            for i in 1:M
                inc[(i-1)*D + d] = z * RECIP[i]
            end
        end
        zb = _step_adjoint_lanes!(G, S, ws.U, ws.A1, ws.A2, inc, Val(D), Val(M))
        for d in 1:D
            x = zb[d] - znext[d]
            for l in 1:nl
                X̄[j+1, d, b0+l] = x[l]
            end
        end
        znext = zb
        cur = prev
    end
    @inbounds for d in 1:D, l in 1:nl
        X̄[1, d, b0+l] = -znext[d][l]
    end
    return X̄
end
