using Test
using ChenSignatures
using LinearAlgebra
using Random

const CS = ChenSignatures

# The Horner code, bypassing the dispatch to the prefix-suffix path.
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

ps_sig(X::AbstractMatrix{T}, M) where {T} = CS._sig_ps_single(X, Val(size(X, 2)), Val(M))
ps_vjp(X::AbstractMatrix{T}, M, ȳ) where {T} =
    CS._sig_ps_vjp!(similar(X), X, ȳ, CS._PSBackWork{T,size(X, 2),M-2}())

relerr(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "Prefix-suffix signatures" begin
    Random.seed!(7)
    C = CS._PS_CHUNK
    @testset "matches Horner, Float64: N=$N, d=$D, m=$M" for (N, D, M) in
            [(2, 2, 3), (2, 4, 4), (3, 3, 3), (C, 2, 5), (C + 1, 3, 4), (C + 2, 3, 4),
             (2C + 1, 2, 6), (40, 5, 6), (30, 1, 4)]
        X = randn(N, D) ./ 2
        ȳ = randn(sum(D^k for k in 1:M))
        @test relerr(ps_sig(X, M), horner_sig(X, M)) < 1e-13
        @test relerr(ps_vjp(X, M, ȳ), horner_vjp(X, M, ȳ)) < 1e-12
    end

    @testset "Float32 against Float64: d=$D, m=$M" for (D, M) in [(5, 5), (10, 4)]
        X = randn(200, D) ./ sqrt(200)
        X32 = Float32.(X); X64 = Float64.(X32)
        ȳ = randn(Float32, sum(D^k for k in 1:M))
        @test relerr(ps_sig(X32, M), ps_sig(X64, M)) < 1e-5
        @test relerr(ps_vjp(X32, M, ȳ), horner_vjp(X64, M, Float64.(ȳ))) < 1e-4
    end

    @testset "dispatch thresholds" begin
        @test !CS._ps_ok(Float64, 16, 3)       # m = 3: never
        @test !CS._ps_ok(Float64, 5, 4)        # 625 < 3000
        @test CS._ps_ok(Float64, 5, 5)         # 3125
        @test CS._ps_ok(Float32, 10, 4)
        @test !CS._ps_ok(BigFloat, 10, 4)
        @test !CS._ps_batch_ok(Float32, 10, 4, 8)   # lanes win below d = 12
        @test CS._ps_batch_ok(Float32, 12, 4, 8)
        @test CS._ps_batch_ok(Float64, 12, 4, 0)
    end

    # Through the public API, on both sides of each threshold.
    @testset "sig and its gradient: N=$N, d=$D, m=$M, B=$B, $T" for (N, D, M, B, T) in
            [(2, 5, 5, 1, Float64), (50, 5, 5, 1, Float32), (50, 6, 4, 1, Float64),
             (30, 12, 4, 1, Float64), (30, 12, 4, 3, Float64), (30, 12, 4, 9, Float32),
             (2, 12, 4, 2, Float64), (30, 12, 3, 3, Float64)]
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
        X̄ = CS._sig_vjp_batch(X, Val(D), Val(M), Y, Ȳ, true)
        for b in 1:B
            ref = horner_vjp(Float64.(X[:, :, b]), M, Float64.(Ȳ[:, b]))
            @test relerr(X̄[:, :, b], ref) < 10tol
            x̄1 = CS._sig_vjp(X[:, :, b], Val(D), Val(M), Y[:, b], Ȳ[:, b])
            @test relerr(x̄1, ref) < 10tol
        end
    end
end
