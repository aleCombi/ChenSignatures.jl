using ChenSignatures, BenchmarkTools, StaticArrays
@generated _offs(::Val{D}, ::Val{M}) where {D,M} = :( $(Tuple(sum(D^j for j in 0:k-1; init=0) for k in 0:M+1)) )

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

function sig_lanes!(res::AbstractMatrix{T}, X::AbstractArray{T,3}, b0::Int, ::Val{D}, ::Val{M}, ::Val{W},
                    S::Vector{SVector{W,T}}, Wk::Vector{SVector{W,T}}, inc::Vector{SVector{W,T}}) where {T,D,M,W}
    V = SVector{W,T}
    N = size(X, 1); B = size(X, 3)
    off = _offs(Val(D), Val(M))
    nl = min(W, B - b0)
    RECIP = ntuple(j -> inv(T(j)), Val(M))
    fill!(S, zero(V))
    ll = ntuple(l -> b0 + min(l, nl), Val(W))     # padded lanes repeat the last path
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
    L = off[M+2] - 1
    @inbounds for l in 1:nl, j in 1:L
        res[j, b0+l] = S[j+1][l]
    end
    res
end
siglanes(X::AbstractArray{T,3}, m; W = 32 ÷ sizeof(T)) where T = _siglanes(X, Val(size(X,2)), Val(m), Val(W))
function _siglanes(X::AbstractArray{T,3}, ::Val{D}, ::Val{M}, ::Val{W}) where {T,D,M,W}
    B = size(X, 3); L = sum(D^k for k in 1:M)
    res = Matrix{T}(undef, L, B)
    V = SVector{W,T}
    S = zeros(V, L + 1); Wk = zeros(V, L + 1); inc = zeros(V, D*M)
    for b0 in 0:W:B-1
        sig_lanes!(res, X, b0, Val(D), Val(M), Val(W), S, Wk, inc)
    end
    res
end
for T in (Float64, Float32), (B, N, d, m) in ((32,512,8,4),(32,512,4,6),(128,256,3,5),(32,1024,2,8),(64,128,16,3))
    X = T.(0.1 .* cumsum(randn(N, d, B); dims=1))
    @assert siglanes(X, m) ≈ sig(X, m; threaded=false)
    t0 = @belapsed sig($X, $m; threaded=false)
    s = "$T B=$B N=$N d=$d m=$m  current $(round(t0*1e3, digits=2))"
    for W in (T == Float64 ? (4, 8) : (8, 16))
        t1 = @belapsed siglanes($X, $m; W=$W)
        s *= "  W=$W $(round(t1*1e3, digits=2))"
    end
    println(s); flush(stdout)
end
