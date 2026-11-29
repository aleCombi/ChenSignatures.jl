# Lane-batched signatures: W paths at once, coefficient-major, so each SIMD register
# holds the same coefficient of W paths. Used by the batched `sig` for Float32/Float64.
#
# Per segment the update is the Horner form of S ← S ⊗ exp(z): for each level k from M
# down to 2, build (z/k)⊗((z/(k-1))⊗(... + S₁) + S_{k-2}) ... and accumulate into S_k.
# The loops are generated with constant offsets, and the increments z/j are hoisted.

# Full SIMD width on AVX2: 4 Float64 or 8 Float32 lanes per register.
_lane_width(::Type{Float64}) = 4
_lane_width(::Type{Float32}) = 8

@generated function _horner_lanes!(S, Wk, inc, ::Val{D}, ::Val{M}) where {D,M}
    off = Tuple(sum(D^j for j in 0:k-1; init=0) for k in 0:M+1)
    ex = Expr(:block)
    for k in M:-1:2
        push!(ex.args, :(for d in 1:$D; @inbounds Wk[1 + d] = inc[$((k-1)*D) + d]; end))
        for i in 1:k-2
            s0 = off[i+1]; s1 = off[i+2]; cnt = s1 - s0; io = (k-i-1)*D
            push!(ex.args, quote
                Base.Cartesian.@nexprs $D d -> (c_d = @inbounds inc[$io + d])
                @inbounds for w in 0:$(cnt-1)
                    a = Wk[$(s0+1)+w] + S[$(s0+1)+w]
                    Base.Cartesian.@nexprs $D d -> (Wk[$s1 + w*$D + d] = a .* c_d)
                end
            end)
        end
        s0 = off[k]; s1 = off[k+1]; cnt = s1 - s0
        push!(ex.args, quote
            Base.Cartesian.@nexprs $D d -> (c_d = @inbounds inc[d])
            @inbounds for w in 0:$(cnt-1)
                a = Wk[$(s0+1)+w] + S[$(s0+1)+w]
                Base.Cartesian.@nexprs $D d -> (S[$s1 + w*$D + d] = muladd.(a, c_d, S[$s1 + w*$D + d]))
            end
        end)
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

# Lane width for the batched `sig`, or 0 to compute one path at a time. Measured on a
# Ryzen 7 4800HS (AVX2, 8 cores / 16 threads) against the per-path code:
# - the lanes gain 1.2–7× per path on one thread, most at small d, and nothing at
#   d = 16 in Float64 (slower once threaded), so Float64 stops at d = 8;
# - threaded: full width when every thread gets a group. With fewer groups, at d ≤ 4
#   half-width groups still beat the per-path code as long as at least half the
#   threads get one (like pySigLib, which also keeps lanes on few groups at small d);
#   at larger d the per-path code parallelises better.
function _lane_plan(::Type{T}, D, B, threaded) where {T}
    T <: Union{Float32,Float64} || return 0
    D <= (T === Float64 ? 8 : 16) || return 0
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
