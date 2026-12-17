using Test
using ChenSignatures
using LinearAlgebra
using Random

const CS = ChenSignatures

# The Horner code, bypassing the dispatch to the Legendre moment scan.
function horner_sig(X::AbstractMatrix{T}, M) where {T}
    out = Tensor{T,size(X, 2),M}()
    CS.signature_path!(out, X)
    return CS._flatten_tensor(out)
end

function horner_vjp(X::AbstractMatrix{T}, M, ȳ) where {T}
    D = size(X, 2)
    S = Tensor{T,D,M}(); G = Tensor{T,D,M}()
    ws = CS.SigBackwardWorkspace{T,D,M}()
    return CS._sig_vjp!(similar(X), X, horner_sig(X, M), ȳ, S, G, ws)
end

function leg_sig(X::AbstractMatrix{T}, M, a=max(M ÷ 2, 1)) where {T}
    N, D = size(X)
    res = zeros(T, sum(D^k for k in 1:M), 1)
    CS._sig_leg!(res, 1, X, CS._LegWork{T}(CS._LegPlan(D, M, a), N - 1))
    return vec(res)
end

function leg_vjp(X::AbstractMatrix{T}, M, ȳ, a=max(M ÷ 2, 1)) where {T}
    N, D = size(X)
    w = CS._LegWork{T}(CS._LegPlan(D, M, a), N - 1; reverse=true)
    return CS._sig_leg_vjp!(similar(X), X, ȳ, w)
end

relerr(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "Legendre moment scan" begin
    Random.seed!(11)
    tile = CS._LEG_TILE
    # every split a gives the same signature; N - 1 = tile, tile + 1 and 2 tiles + 1
    # cross the tile boundaries
    @testset "matches Horner, Float64: N=$N, d=$D, m=$M, a=$a" for (N, D, M) in
            [(2, 2, 2), (2, 3, 4), (3, 1, 5), (5, 2, 3), (10, 3, 5), (40, 3, 6),
             (tile + 1, 2, 4), (tile + 2, 3, 4), (2tile + 2, 2, 6), (30, 5, 6), (12, 2, 8)],
            a in 1:M
        X = randn(N, D) ./ 2
        ȳ = randn(sum(D^k for k in 1:M))
        @test relerr(leg_sig(X, M, a), horner_sig(X, M)) < 1e-12
        @test relerr(leg_vjp(X, M, ȳ, a), horner_vjp(X, M, ȳ)) < 1e-12
    end

    @testset "Float32 against Float64: d=$D, m=$M" for (D, M) in [(5, 5), (4, 6), (10, 4)]
        X = randn(300, D) ./ sqrt(300)
        X32 = Float32.(X); X64 = Float64.(X32)
        ȳ = randn(Float32, sum(D^k for k in 1:M))
        @test relerr(leg_sig(X32, M), horner_sig(X64, M)) < 1e-5
        @test relerr(leg_vjp(X32, M, ȳ), horner_vjp(X64, M, Float64.(ȳ))) < 1e-4
    end

    @testset "dispatch thresholds" begin
        @test !CS._leg_ok(Float64, 16, 3)          # m = 3: never
        @test !CS._leg_ok(Float64, 4, 4)           # 256 < 512
        @test CS._leg_ok(Float64, 5, 4)            # 625
        @test !CS._leg_ok(BigFloat, 10, 4)
        @test CS._leg_fwd_ok(Float64, 12, 4, 0)    # no lanes
        @test !CS._leg_fwd_ok(Float64, 8, 4, 4)    # lanes, 4096 < 10^4
        @test CS._leg_fwd_ok(Float64, 10, 4, 4)    # lanes, 10^4
        @test CS._leg_vjp_ok(Float64, 5, 6, 4)     # lanes, Float64, 15 625
        @test !CS._leg_vjp_ok(Float32, 5, 6, 8)    # lanes, Float32 below 50 000
        @test CS._leg_vjp_ok(Float32, 16, 4, 8)
    end

    # Through the public API and the reverse-pass entry points, on both sides of each
    # threshold, threaded and not.
    @testset "sig and its gradient: N=$N, d=$D, m=$M, B=$B, $T" for (N, D, M, B, T) in
            [(2, 5, 4, 1, Float64), (50, 5, 4, 1, Float32), (50, 4, 4, 1, Float64),
             (30, 12, 4, 1, Float64), (30, 12, 4, 3, Float64), (20, 5, 6, 9, Float32),
             (20, 5, 6, 4, Float64), (2, 12, 4, 2, Float64), (30, 12, 3, 3, Float64)]
        X = T.(randn(N, D, B) ./ 4)
        Y = sig(X, M)
        Yt = sig(X, M; threaded=false)
        tol = T === Float64 ? 1e-12 : 1e-5
        for b in 1:B
            ref = horner_sig(Float64.(X[:, :, b]), M)
            @test relerr(Y[:, b], ref) < tol
            @test relerr(Yt[:, b], ref) < tol
            @test relerr(sig(X[:, :, b], M), ref) < tol
        end
        Ȳ = T.(randn(size(Y)))
        for threaded in (true, false)
            X̄ = CS._sig_vjp_batch(X, Val(D), Val(M), Y, Ȳ, threaded)
            for b in 1:B
                ref = horner_vjp(Float64.(X[:, :, b]), M, Float64.(Ȳ[:, b]))
                @test relerr(X̄[:, :, b], ref) < 10tol
                x̄1 = CS._sig_vjp(X[:, :, b], Val(D), Val(M), Y[:, b], Ȳ[:, b])
                @test relerr(x̄1, ref) < 10tol
            end
        end
    end
end
