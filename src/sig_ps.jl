# Prefix-suffix signatures: levels 2..M of a path's signature as one matrix product
# over its segments, for large d^M (docs/src/algorithm.md, "Prefix-suffix").
#
# With P the prefix signature before segment i (levels 0..J, J = M-2), z its
# increment and q = x_N - x_{i+1}, level k = j+2 of the signature is
#   S_k = Σ_i Σ_{y=1,2} r_{i,y} ⊗ l_{i,y,j},
#   l_{i,y,j} = Σ_{x=0..j} P_{j-x} ⊗ z^{⊗x} / (x+y)!,   r_{i,1} = z ⊗ q,  r_{i,2} = z ⊗ z.
# Stacking the l over all levels j as the rows of Lt (one column per (i, y)) and the
# r as the columns of R, the D^2 × Wd matrix Out = R * Lt' holds levels 2..M flattened
# in order (vec(Out) is the layout of `sig`). Segments are taken C at a time.

const _PS_CHUNK = 64

# Inverse factorials 1/n!, n = 0..M.
_inv_facts(::Type{T}, M) where {T} = T[inv(T(factorial(big(n)))) for n in 0:M]

struct _PSWork{T,D,J}
    P::Tensor{T,D,J}
    fws::SignatureWorkspace{T,D,J}
    Lt::Matrix{T}         # Wd × 2C
    R::Matrix{T}          # D^2 × 2C
    Out::Matrix{T}        # D^2 × Wd
    A::Vector{T}          # chain scratch, D^J each
    B::Vector{T}
    loff::Vector{Int}     # loff[j+1]: 0-based start of level j in a column of Lt
    ifact::Vector{T}      # ifact[n+1] = 1/n!
end

function _PSWork{T,D,J}(C::Int=_PS_CHUNK) where {T,D,J}
    loff = [sum(D^t for t in 0:j-1; init=0) for j in 0:J+1]
    Wd = loff[end]
    return _PSWork{T,D,J}(Tensor{T,D,J}(), SignatureWorkspace{T,D,J}(),
                          zeros(T, Wd, 2C), zeros(T, D * D, 2C), zeros(T, D * D, Wd),
                          zeros(T, D^J), zeros(T, D^J), loff, _inv_facts(T, J + 2))
end

# Column `col` of Lt: l_{y,j} for j = 0..J from the prefix P (levels 0..J) and z.
# Horner in z: v_0 = 1/(j+y)!, v_t = v_{t-1} ⊗ z + P_t / (j-t+y)!, l_{y,j} = v_j.
@inline function _ps_left!(Lt::Matrix{T}, col::Int, P::Tensor{T,D,J}, z::SVector{D,T}, y::Int,
                           A::Vector{T}, B::Vector{T}, loff::Vector{Int},
                           ifact::Vector{T}) where {T,D,J}
    p = P.coeffs; off = P.offsets
    @inbounds begin
        Lt[loff[1] + 1, col] = ifact[y + 1]
        for j in 1:J
            v0 = ifact[j + y + 1]
            src, dst = A, B
            len = 1
            for t in 1:j
                c = ifact[j - t + y + 1]
                pt = off[t+1]
                if t == j
                    lo = loff[j+1]
                    for r in 1:len
                        vr = t == 1 ? v0 : src[r]
                        base = (r - 1) * D
                        for e in 1:D
                            Lt[lo + base + e, col] = muladd(vr, z[e], c * p[pt + base + e])
                        end
                    end
                else
                    for r in 1:len
                        vr = t == 1 ? v0 : src[r]
                        base = (r - 1) * D
                        for e in 1:D
                            dst[base + e] = muladd(vr, z[e], c * p[pt + base + e])
                        end
                    end
                    src, dst = dst, src
                end
                len *= D
            end
        end
    end
    return nothing
end

# Columns 2s-1, 2s of R and Lt for segment i (the s-th of its chunk), P = P_{i-1}.
@inline function _ps_columns!(w::_PSWork{T,D,J}, s::Int, z::SVector{D,T},
                              q::SVector{D,T}) where {T,D,J}
    c1 = 2s - 1; c2 = 2s
    R = w.R
    @inbounds for a in 1:D, b in 1:D
        R[(a-1)*D + b, c1] = z[a] * q[b]
        R[(a-1)*D + b, c2] = z[a] * z[b]
    end
    _ps_left!(w.Lt, c1, w.P, z, 1, w.A, w.B, w.loff, w.ifact)
    _ps_left!(w.Lt, c2, w.P, z, 2, w.A, w.B, w.loff, w.ifact)
    return nothing
end

@inline _ps_inc(X, i, ::Val{D}) where {D} =
    SVector{D}(ntuple(d -> @inbounds(X[i+1, d] - X[i, d]), Val(D)))

# Signature of the N×D path X, levels 1..M, into res[:, col].
function _sig_ps!(res::AbstractMatrix{T}, col::Int, X::AbstractMatrix{T},
                  w::_PSWork{T,D,J}) where {T,D,J}
    N = size(X, 1)
    C = size(w.R, 2) ÷ 2
    P = w.P
    _reset_tensor!(P)
    fill!(w.Out, zero(T))
    xN = SVector{D}(ntuple(d -> @inbounds(X[N, d]), Val(D)))
    for i0 in 1:C:N-1
        n = min(C, N - i0)
        for s in 1:n
            i = i0 + s - 1
            z = _ps_inc(X, i, Val(D))
            q = xN - SVector{D}(ntuple(d -> @inbounds(X[i+1, d]), Val(D)))
            _ps_columns!(w, s, z, q)
            update_signature_horner!(P, z, w.fws.B1, w.fws.B2)
        end
        LinearAlgebra.mul!(w.Out, view(w.R, :, 1:2n), transpose(view(w.Lt, :, 1:2n)), one(T), one(T))
    end
    @inbounds for d in 1:D
        res[d, col] = X[N, d] - X[1, d]
    end
    copyto!(view(res, D+1:size(res, 1), col), vec(w.Out))
    return res
end

# ---------------------------------------------------------------------------
# Reverse pass. Prefixes are recomputed forwards from a checkpoint per chunk (no
# rewinding); chunks are processed last to first, carrying G = ∂L/∂P.
# ---------------------------------------------------------------------------

struct _PSBackWork{T,D,J}
    f::_PSWork{T,D,J}
    S::Tensor{T,D,J}
    G::Tensor{T,D,J}
    bws::SigBackwardWorkspace{T,D,J}
    Pst::Matrix{T}        # P_{i-1} of each segment of the chunk
    Lb::Matrix{T}         # cotangents of Lt, R, Out
    Rb::Matrix{T}
    Ob::Matrix{T}
    U::Vector{T}          # chain intermediates v_0..v_{J-1}, level layout
    Vb1::Vector{T}
    Vb2::Vector{T}
end

function _PSBackWork{T,D,J}(C::Int=_PS_CHUNK) where {T,D,J}
    f = _PSWork{T,D,J}(C)
    S = Tensor{T,D,J}()
    return _PSBackWork{T,D,J}(f, S, Tensor{T,D,J}(), SigBackwardWorkspace{T,D,J}(),
                              zeros(T, length(S.coeffs), C), zeros(T, size(f.Lt)),
                              zeros(T, size(f.R)), zeros(T, size(f.Out)),
                              zeros(T, max(f.loff[J+1], 1)), zeros(T, D^J), zeros(T, D^J))
end

# Adjoint of `_ps_left!` for one column: adds ∂/∂P into G and returns ∂/∂z.
@inline function _ps_left_adjoint!(G::Tensor{T,D,J}, Lb::Matrix{T}, col::Int,
                                   P::Tensor{T,D,J}, z::SVector{D,T}, y::Int,
                                   bw::_PSBackWork{T,D,J}) where {T,D,J}
    p = P.coeffs; off = P.offsets; g = G.coeffs
    loff = bw.f.loff; ifact = bw.f.ifact; U = bw.U
    zb = zero(MVector{D,T})
    @inbounds for j in 1:J
        # forward again: v_t into U[loff[t+1] + 1 : ...], t = 0..j-1
        U[1] = ifact[j + y + 1]
        len = 1
        for t in 1:j-1
            c = ifact[j - t + y + 1]
            pt = off[t+1]; so = loff[t]; dn = loff[t+1]
            for r in 1:len
                vr = U[so + r]
                base = (r - 1) * D
                for e in 1:D
                    U[dn + base + e] = muladd(vr, z[e], c * p[pt + base + e])
                end
            end
            len *= D
        end
        # backward: v̄_j = Lb level j; G_t += c v̄_t; z̄ += v̄_tᵀ v_{t-1}; v̄_{t-1} = v̄_t z
        zl = zero(MVector{D,T})
        src = bw.Vb1; dst = bw.Vb2
        lj = loff[j+1]
        for t in j:-1:1
            c = ifact[j - t + y + 1]
            gt = off[t+1]; uo = loff[t]
            for r in 1:len
                base = (r - 1) * D
                ur = U[uo + r]
                acc = zero(T)
                for e in 1:D
                    vb = t == j ? Lb[lj + base + e, col] : src[base + e]
                    g[gt + base + e] = muladd(c, vb, g[gt + base + e])
                    zl[e] = muladd(vb, ur, zl[e])
                    acc = muladd(vb, z[e], acc)
                end
                dst[r] = acc
            end
            src, dst = dst, src
            len = div(len, D)
        end
        zb .+= zl
    end
    return SVector{D,T}(zb)
end

# ∂L/∂X for the N×D path X into X̄ (overwritten), from the cotangent ȳ of its
# signature (levels 1..M).
function _sig_ps_vjp!(X̄::AbstractMatrix{T}, X::AbstractMatrix{T}, ȳ::AbstractVector,
                      bw::_PSBackWork{T,D,J}) where {T,D,J}
    N = size(X, 1)
    w = bw.f
    C = size(w.R, 2) ÷ 2
    P, S, G = w.P, bw.S, bw.G
    fill!(X̄, zero(T))
    @inbounds for d in 1:D
        X̄[N, d] += ȳ[d]
        X̄[1, d] -= ȳ[d]
    end
    @inbounds for k in eachindex(bw.Ob)
        bw.Ob[k] = T(ȳ[D + k])
    end
    xN = SVector{D}(ntuple(d -> @inbounds(X[N, d]), Val(D)))
    # checkpoints: P at the start of each chunk
    nch = cld(N - 1, C)
    ck = Matrix{T}(undef, length(P.coeffs), nch)
    _reset_tensor!(P)
    for c in 1:nch
        copyto!(view(ck, :, c), P.coeffs)
        i0 = (c - 1) * C + 1
        for i in i0:min(i0 + C - 1, N - 1)
            update_signature_horner!(P, _ps_inc(X, i, Val(D)), w.fws.B1, w.fws.B2)
        end
    end
    fill!(G.coeffs, zero(T))
    for c in nch:-1:1
        i0 = (c - 1) * C + 1
        n = min(C, N - i0)
        copyto!(P.coeffs, view(ck, :, c))
        for s in 1:n
            i = i0 + s - 1
            z = _ps_inc(X, i, Val(D))
            q = xN - SVector{D}(ntuple(d -> @inbounds(X[i+1, d]), Val(D)))
            copyto!(view(bw.Pst, :, s), P.coeffs)
            _ps_columns!(w, s, z, q)
            update_signature_horner!(P, z, w.fws.B1, w.fws.B2)
        end
        Rv = view(w.R, :, 1:2n); Lv = view(w.Lt, :, 1:2n)
        Rbv = view(bw.Rb, :, 1:2n); Lbv = view(bw.Lb, :, 1:2n)
        LinearAlgebra.mul!(Rbv, bw.Ob, Lv)
        LinearAlgebra.mul!(Lbv, transpose(bw.Ob), Rv)
        for s in n:-1:1
            i = i0 + s - 1
            z = _ps_inc(X, i, Val(D))
            q = xN - SVector{D}(ntuple(d -> @inbounds(X[i+1, d]), Val(D)))
            copyto!(S.coeffs, view(bw.Pst, :, s))
            zb = _horner_step_adjoint!(G, S, z, bw.bws)
            zb += _ps_left_adjoint!(G, bw.Lb, 2s - 1, S, z, 1, bw)
            zb += _ps_left_adjoint!(G, bw.Lb, 2s, S, z, 2, bw)
            # R columns: z ⊗ q and z ⊗ z
            zr = zero(MVector{D,T}); qb = zero(MVector{D,T})
            @inbounds for a in 1:D, b in 1:D
                r1 = bw.Rb[(a-1)*D + b, 2s - 1]
                r2 = bw.Rb[(a-1)*D + b, 2s]
                zr[a] = muladd(r1, q[b], muladd(r2, z[b], zr[a]))
                zr[b] = muladd(r2, z[a], zr[b])
                qb[b] = muladd(r1, z[a], qb[b])
            end
            zb += SVector{D,T}(zr)
            @inbounds for d in 1:D
                X̄[N, d] += qb[d]
                X̄[i+1, d] += zb[d] - qb[d]
                X̄[i, d] -= zb[d]
            end
        end
    end
    return X̄
end

# ---------------------------------------------------------------------------
# When to use it. Measured on a Ryzen 7 4800HS, 1 thread, OpenBLAS, N = 1000:
# - against the per-path Horner code (one path, or a batch the lanes do not take):
#   faster from M = 4 and D^M ≈ 3000 on, 1.3-2× at D^M = 10^4 (forward and reverse),
#   equal at D^M ≈ 1000; slower at M = 3 at every D tried (up to 16), where the
#   matrix product is too thin;
# - against the lanes (sig_lanes.jl): slower at D ≤ 10 (d = 5, m = 6: 104 vs 78 ms
#   forward, Float64, batch 32), as the product does 2 multiply-adds per top-level
#   coefficient and segment where Horner does about 1.6; faster forward from D = 12,
#   M = 4 in Float32 (1.3-1.6×), but not in reverse.
# ---------------------------------------------------------------------------

_ps_ok(::Type{T}, D, M) where {T} = T <: Union{Float32,Float64} && M >= 4 && D^M >= 3000

# For the batched forward pass, given the lane width W chosen by `_lane_plan`.
_ps_batch_ok(::Type{T}, D, M, W) where {T} = _ps_ok(T, D, M) && (W == 0 || D >= 12)

function _sig_ps_single(path::AbstractMatrix{T}, ::Val{D}, ::Val{M}) where {T,D,M}
    res = Matrix{T}(undef, sum(D^k for k in 1:M), 1)
    _sig_ps!(res, 1, path, _PSWork{T,D,M-2}())
    return vec(res)
end

# Runs `f(tid, ntask)` on `ntask` tasks, or inline for one.
function _ps_tasks(f, B::Int, threaded::Bool)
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

function _sig_batch_ps!(res::AbstractMatrix{T}, X::AbstractArray{T,3}, ::Val{D}, ::Val{M},
                        threaded::Bool) where {T,D,M}
    B = size(X, 3)
    _ps_tasks(B, threaded) do tid, ntask
        w = _PSWork{T,D,M-2}()
        for b in tid:ntask:B
            _sig_ps!(res, b, view(X, :, :, b), w)
        end
    end
    return res
end

function _sig_ps_vjp_batch!(X̄::AbstractArray{T,3}, X::AbstractArray{T,3}, Ȳ::AbstractMatrix,
                            ::Val{D}, ::Val{M}, threaded::Bool) where {T,D,M}
    B = size(X, 3)
    _ps_tasks(B, threaded) do tid, ntask
        bw = _PSBackWork{T,D,M-2}()
        for b in tid:ntask:B
            _sig_ps_vjp!(view(X̄, :, :, b), view(X, :, :, b), view(Ȳ, :, b), bw)
        end
    end
    return X̄
end
