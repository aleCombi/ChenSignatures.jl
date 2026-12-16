# Batched PDE signature kernel: k(X[:, :, b], Y[:, :, b]) for each b, pairs solved
# L at a time in SIMD lanes. Each grid row of one pair is a serial chain, so a pair
# alone is latency-bound; L independent pairs fill the vector registers instead.
# Every quantity of a lane group is an SVector{L} holding that quantity for its L
# pairs: path sources, cell coefficients, grid values and their cotangents.
#
# The grid is swept column by column along y, the inner loop running along x. The
# coefficients of one cell column are computed once and reused by its 2^λ refined
# grid columns. The recurrence is written as
#     K[i+1, j+1] = K[i+1, j] A + (K[i, j+1] A − K[i, j] B)
# so that the serial chain along i carries a single fused multiply-add.

# Most bytes of forward grids one gradient task keeps (256 MiB), lanes permitting.
const _LANE_GRID_BYTES = 1 << 28

# Lanes per group: wide enough to hide the latency of the chain, narrower when
# that leaves threads idle or lanes empty.
function _kernel_lanes(B::Int, threaded::Bool)
    nt = threaded ? Threads.nthreads() : 1
    for L in (16, 8)
        cld(B, L) >= nt && B >= L && return L
    end
    return 4
end

# ---------------------------------------------------------------------------
# Lane sources and cell columns
# ---------------------------------------------------------------------------

# S[k, p] = source row p, coordinate k, of the pairs b0+1 … b0+n; empty lanes
# repeat the last pair, so they stay finite and are not written out.
function _gather_lanes!(S::Matrix{V}, X, b0::Int, n::Int, ::LinearKernel) where {V}
    L = length(V)
    @inbounds for p in axes(S, 2), k in axes(S, 1)
        S[k, p] = V(ntuple(l -> (b = b0 + min(l, n); X[p+1, k, b] - X[p, k, b]), Val(L)))
    end
    return S
end

function _gather_lanes!(S::Matrix{V}, X, b0::Int, n::Int, ::StaticKernel) where {V}
    L = length(V)
    @inbounds for p in axes(S, 2), k in axes(S, 1)
        S[k, p] = V(ntuple(l -> X[p, k, b0 + min(l, n)], Val(L)))
    end
    return S
end

@inline _lane_ones(::Type{SVector{L,T}}) where {L,T} = SVector{L,T}(ntuple(_ -> one(T), Val(L)))

@inline function _lane_d2(xs, ys, p, q)
    v = xs[1, p] - ys[1, q]
    d2 = v .* v
    @inbounds for k in 2:size(xs, 1)
        v = xs[k, p] - ys[k, q]
        d2 = muladd.(v, v, d2)
    end
    return d2
end

# P[p] = κ(x_p, y_q), lanewise.
function _lane_points!(P, xs, ys, q, κ::_DistanceKernel)
    @inbounds for p in eachindex(P)
        P[p] = _kfun.((κ,), _lane_d2(xs, ys, p, q))
    end
    return P
end

# The cell coefficients G[p, q] of a column q, cell by cell, computed inside the
# sweeps rather than in loops of their own: LLVM vectorizes such a loop across its
# iterations, transposing the lanes, which made it several times slower.
struct _LinearCells{V}
    xs::Matrix{V}
    ys::Matrix{V}
    q::Int
end

@inline function (f::_LinearCells)(p)
    (; xs, ys, q) = f
    @inbounds begin
        c = xs[1, p] .* ys[1, q]
        for k in 2:size(xs, 1)
            c = muladd.(xs[k, p], ys[k, q], c)
        end
    end
    return c
end

# Distance kernels: the second difference of Pc[p] = κ(x_p, y_q), Pn[p] = κ(x_p, y_{q+1}).
# With `fill = :up` it computes Pn[p+1] on the way (sweeps with p rising, Pn[1] set),
# with `fill = :down` Pc[p] (p falling, Pc[end] set).
struct _PointCells{V,K,F}
    xs::Matrix{V}
    ys::Matrix{V}
    q::Int
    Pc::Vector{V}
    Pn::Vector{V}
    κ::K
end

_PointCells{F}(xs, ys, q, Pc, Pn, κ) where {F} =
    _PointCells{eltype(xs),typeof(κ),F}(xs, ys, q, Pc, Pn, κ)

@inline function (f::_PointCells{V,K,F})(p) where {V,K,F}
    (; xs, ys, q, Pc, Pn, κ) = f
    @inbounds begin
        F === :up && (Pn[p+1] = _kfun.((κ,), _lane_d2(xs, ys, p + 1, q + 1)))
        F === :down && (Pc[p] = _kfun.((κ,), _lane_d2(xs, ys, p, q)))
        return Pn[p+1] - Pc[p+1] - Pn[p] + Pc[p]
    end
end

# A and B of the scheme from the scaled cell coefficient c.
@inline function _lane_ab(c::V) where {V}
    T = eltype(V)
    c2 = (c .* c) .* T(1 / 12)
    return muladd.(c, T(1 / 2), 1 .+ c2), 1 .- c2
end

# One grid column: cur = K[:, j+1] from prev = K[:, j]. With `cells`, the column's
# coefficients come from it (and are kept in A, Bc when r > 1), else from A, Bc.
@inline function _lane_sweep!(cur, prev, A, Bc, r::Int, cells, s)
    V = eltype(cur)
    c = _lane_ones(V)
    @inbounds begin
        cur[1] = c
        pi = prev[1]
        i = 1
        for p in eachindex(A)
            if cells === nothing
                a = A[p]; b = Bc[p]
            else
                a, b = _lane_ab(cells(p) * s)
                if r > 1
                    A[p] = a; Bc[p] = b
                end
            end
            for _ in 1:r
                pn = prev[i+1]
                c = muladd.(c, a, pn .* a .- pi .* b)
                cur[i+1] = c
                pi = pn
                i += 1
            end
        end
    end
    return cur
end

# ---------------------------------------------------------------------------
# Workspace of one task
# ---------------------------------------------------------------------------

function _lane_workspace(::Type{T}, ::Val{L}, X, Y, λ::Int, κ::StaticKernel,
                         grid::Bool) where {T,L}
    V = SVector{L,T}
    N, D = size(X, 1), size(X, 2)
    M = size(Y, 1)
    nX, nY = N - 1, M - 1
    nsx = κ isa LinearKernel ? nX : N
    nsy = κ isa LinearKernel ? nY : M
    nx, ny = nX << λ, nY << λ
    P(n) = κ isa LinearKernel ? V[] : Vector{V}(undef, n)
    return (xs = Matrix{V}(undef, D, nsx), ys = Matrix{V}(undef, D, nsy),
            A = Vector{V}(undef, nX), Bc = Vector{V}(undef, nX),
            Pc = P(N), Pn = P(N),
            prev = Vector{V}(undef, nx + 1), cur = Vector{V}(undef, nx + 1),
            K = grid ? Matrix{V}(undef, nx + 1, ny + 1) : Matrix{V}(undef, 0, 0),
            x̄s = grid ? Matrix{V}(undef, D, nsx) : Matrix{V}(undef, 0, 0),
            ȳs = grid ? Matrix{V}(undef, D, nsy) : Matrix{V}(undef, 0, 0),
            Gb = grid ? Vector{V}(undef, nX) : V[],
            P̄c = grid ? P(N) : V[], P̄n = grid ? P(N) : V[])
end

# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------

# The kernel values of the pairs b0+1 … b0+n into out (unless it is nothing); with
# ws.K nonempty, the whole grid is kept in it for the backward pass.
function _lane_group_forward!(out, ws, X, Y, b0::Int, n::Int, λ::Int, κ::StaticKernel)
    (; xs, ys, A, Bc, Pc, Pn, K) = ws
    V = eltype(xs)
    T = eltype(V)
    _gather_lanes!(xs, X, b0, n, κ)
    _gather_lanes!(ys, Y, b0, n, κ)
    nY = size(Y, 1) - 1
    r = 1 << λ
    s = one(T) / T(4)^λ
    keep = !isempty(K)
    prev, cur = ws.prev, ws.cur
    fill!(prev, _lane_ones(V))
    keep && copyto!(view(K, :, 1), prev)
    κ isa _DistanceKernel && _lane_points!(Pc, xs, ys, 1, κ)
    j = 1
    for q in 1:nY
        if κ isa _DistanceKernel
            @inbounds Pn[1] = _kfun.((κ,), _lane_d2(xs, ys, 1, q + 1))
            cells = _PointCells{:up}(xs, ys, q, Pc, Pn, κ)
        else
            cells = _LinearCells(xs, ys, q)
        end
        for t in 1:r
            t == 1 ? _lane_sweep!(cur, prev, A, Bc, r, cells, s) :
                     _lane_sweep!(cur, prev, A, Bc, r, nothing, s)
            j += 1
            keep && copyto!(view(K, :, j), cur)
            prev, cur = cur, prev
        end
        κ isa _DistanceKernel && ((Pc, Pn) = (Pn, Pc))
    end
    if out !== nothing
        v = prev[end]
        @inbounds for l in 1:n
            out[b0+l] = v[l]
        end
    end
    return out
end

function _for_lane_groups(f, B::Int, L::Int, threaded::Bool)
    ng = cld(B, L)
    tasks = map(_chunks(ng, threaded)) do r
        Threads.@spawn f(r)
    end
    foreach(wait, tasks)
    return nothing
end

# The scheme is symmetric in (x, y): the inner loop runs along the shorter path, so
# the grid columns it sweeps stay small.
function _batch_kernel_forward(X, Y, λ::Int, κ::StaticKernel, threaded::Bool)
    size(X, 1) > size(Y, 1) && return _batch_kernel_forward(Y, X, λ, κ, threaded)
    T = float(promote_type(eltype(X), eltype(Y)))
    B = size(X, 3)
    out = Vector{T}(undef, B)
    B == 0 && return out
    L = _kernel_lanes(B, threaded)
    _batch_kernel_forward!(out, X, Y, λ, κ, threaded, Val(L))
end

function _batch_kernel_forward!(out::Vector{T}, X, Y, λ, κ, threaded, ::Val{L}) where {T,L}
    B = size(X, 3)
    _for_lane_groups(B, L, threaded) do groups
        ws = _lane_workspace(T, Val(L), X, Y, λ, κ, false)
        for g in groups
            b0 = (g - 1) * L
            _lane_group_forward!(out, ws, X, Y, b0, min(L, B - b0), λ, κ)
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# Backward
# ---------------------------------------------------------------------------

# Adjoint of the sweeps of cell column q, from the cotangent nb of its last grid
# column; leaves in nb the cotangent of the column before q, and in Gb the
# cotangent of the cell coefficients (unscaled). cb is scratch.
function _lane_column_adjoint!(nb, cb, Gb, K, first, rest, q::Int, r::Int, s)
    nb, cb = _lane_column_adjoint1!(nb, cb, Gb, K, first, q, r, r, s)
    for jj in r-1:-1:1
        nb, cb = _lane_column_adjoint1!(nb, cb, Gb, K, rest, q, jj, r, s)
    end
    return nb, cb
end

# One refined grid column jj of cell column q.
function _lane_column_adjoint1!(nb, cb, Gb, K, cells, q::Int, jj::Int, r::Int, s)
    V = eltype(nb)
    T = eltype(V)
    half, sixth = T(1 / 2), T(1 / 6)
    @inbounds begin
        j = (q - 1) * r + jj               # grid column j → j + 1
        i = lastindex(nb) - 1
        carry = nb[i+1]
        pend = zero(V)
        for p in lastindex(Gb):-1:1
            c = cells(p) * s               # recomputed on every refined column
            a, b = _lane_ab(c)
            # ∂A/∂c = 1/2 + c/6,  ∂B/∂c = −c/6
            db = c .* sixth
            da = half .+ db
            acc = zero(V)
            for _ in 1:r
                g = carry
                ga = g .* a
                cb[i+1] = ga .+ pend
                carry = muladd.(g, a, nb[i])
                pend = -(g .* b)
                acc = muladd.(g, muladd.(K[i+1, j] .+ K[i, j+1], da, K[i, j] .* db), acc)
                i -= 1
            end
            Gb[p] = jj == r ? acc .* s : muladd.(acc, s, Gb[p])
        end
        cb[1] = pend                       # boundary: its cotangent is unused
    end
    return cb, nb
end

# Cotangents of the sources from the cell column cotangent Gb, linear kernel.
function _lane_sources_adjoint!(ws, Gb, q::Int, ::LinearKernel)
    (; xs, ys, x̄s, ȳs) = ws
    @inbounds for p in eachindex(Gb)
        g = Gb[p]
        for k in axes(xs, 1)
            x̄s[k, p] = muladd.(g, ys[k, q], x̄s[k, p])
            ȳs[k, q] = muladd.(g, xs[k, p], ȳs[k, q])
        end
    end
    return nothing
end

# Point cotangents from the complete cotangent P̄ of the column κ(x_p, y_q).
function _lane_points_adjoint!(ws, P̄, P, q::Int, κ::_DistanceKernel)
    (; xs, ys, x̄s, ȳs) = ws
    @inbounds for p in eachindex(P)
        d2 = _lane_d2(xs, ys, p, q)
        # ∂κ(a, b)/∂a = 2 κ'(d²) (a − b)
        w = -2 .* P̄[p] .* _kderiv.((κ,), d2, P[p])
        for k in axes(xs, 1)
            v = w .* (ys[k, q] - xs[k, p])
            x̄s[k, p] += v
            ȳs[k, q] -= v
        end
    end
    return nothing
end

function _lane_group_backward!(X̄, Ȳ, ws, X, Y, w, b0::Int, n::Int, λ::Int,
                               κ::StaticKernel)
    (; xs, ys, Pc, Pn, K, x̄s, ȳs, Gb, P̄c, P̄n) = ws
    V = eltype(xs)
    T = eltype(V)
    L = length(V)
    _lane_group_forward!(nothing, ws, X, Y, b0, n, λ, κ)
    nY = size(Y, 1) - 1
    r = 1 << λ
    s = one(T) / T(4)^λ
    fill!(x̄s, zero(V)); fill!(ȳs, zero(V))
    nb, cb = ws.prev, ws.cur
    fill!(nb, zero(V))
    nb[end] = V(ntuple(l -> l <= n ? T(w[b0+l]) : zero(T), Val(L)))
    dist = κ isa _DistanceKernel
    if dist
        _lane_points!(Pn, xs, ys, nY + 1, κ)
        fill!(P̄n, zero(V))
    end
    for q in nY:-1:1
        if dist
            # Pc filled by the first refined column, read by the others
            @inbounds Pc[end] = _kfun.((κ,), _lane_d2(xs, ys, lastindex(Pc), q))
            nb, cb = _lane_column_adjoint!(nb, cb, Gb, K,
                                           _PointCells{:down}(xs, ys, q, Pc, Pn, κ),
                                           _PointCells{:none}(xs, ys, q, Pc, Pn, κ), q, r, s)
        else
            cells = _LinearCells(xs, ys, q)
            nb, cb = _lane_column_adjoint!(nb, cb, Gb, K, cells, cells, q, r, s)
        end
        if dist
            # adjoint of the second difference over the cells of column q
            fill!(P̄c, zero(V))
            @inbounds for p in eachindex(Gb)
                g = Gb[p]
                P̄n[p+1] += g; P̄n[p] -= g
                P̄c[p+1] -= g; P̄c[p] += g
            end
            _lane_points_adjoint!(ws, P̄n, Pn, q + 1, κ)   # column q+1 is complete
            P̄c, P̄n = P̄n, P̄c
            Pc, Pn = Pn, Pc
        else
            _lane_sources_adjoint!(ws, Gb, q, κ)
        end
    end
    dist && nY >= 1 && _lane_points_adjoint!(ws, P̄n, Pn, 1, κ)
    _scatter_lanes!(X̄, x̄s, b0, n, κ)
    _scatter_lanes!(Ȳ, ȳs, b0, n, κ)
    return nothing
end

function _scatter_lanes!(X̄, S̄, b0::Int, n::Int, ::LinearKernel)
    @inbounds for p in axes(S̄, 2), k in axes(S̄, 1), l in 1:n
        v = S̄[k, p][l]
        X̄[p+1, k, b0+l] += v
        X̄[p, k, b0+l] -= v
    end
    return X̄
end

function _scatter_lanes!(X̄, S̄, b0::Int, n::Int, ::StaticKernel)
    @inbounds for p in axes(S̄, 2), k in axes(S̄, 1), l in 1:n
        X̄[p, k, b0+l] += S̄[k, p][l]
    end
    return X̄
end

function _batch_kernel_vjp(X, Y, w, λ::Int, κ::StaticKernel, threaded::Bool)
    if size(X, 1) > size(Y, 1)
        Ȳ, X̄ = _batch_kernel_vjp(Y, X, w, λ, κ, threaded)
        return X̄, Ȳ
    end
    T = float(promote_type(eltype(X), eltype(Y)))
    X̄ = zeros(T, size(X)); Ȳ = zeros(T, size(Y))
    B = size(X, 3)
    B == 0 && return X̄, Ȳ
    L = _kernel_lanes(B, threaded)
    # each lane keeps its grid: fewer lanes where the grids are large
    cells = (((size(X, 1) - 1) << λ) + 1) * (((size(Y, 1) - 1) << λ) + 1)
    while L > 4 && L * cells * sizeof(T) > _LANE_GRID_BYTES
        L ÷= 2
    end
    _batch_kernel_vjp!(X̄, Ȳ, X, Y, w, λ, κ, threaded, Val(L))
    return X̄, Ȳ
end

function _batch_kernel_vjp!(X̄::Array{T}, Ȳ, X, Y, w, λ, κ, threaded, ::Val{L}) where {T,L}
    B = size(X, 3)
    # pairs b ∈ groups of one task: their slices of X̄, Ȳ are written by that task only
    _for_lane_groups(B, L, threaded) do groups
        ws = _lane_workspace(T, Val(L), X, Y, λ, κ, true)
        for g in groups
            b0 = (g - 1) * L
            _lane_group_backward!(X̄, Ȳ, ws, X, Y, w, b0, min(L, B - b0), λ, κ)
        end
    end
    return nothing
end
