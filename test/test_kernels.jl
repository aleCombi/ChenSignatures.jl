using ChenSignatures
using ForwardDiff
using Zygote
using LinearAlgebra
using Random
using Test

@testset "signature kernels" begin
    Random.seed!(21)
    walk(n, d, b...) = 0.4 .* cumsum(randn(n, d, b...); dims=1)

    @testset "PDE kernel converges to the signature inner product" begin
        x, y = walk(10, 2), walk(7, 2)
        exact = sig_kernel(x, y, 14)
        errs = [abs(sig_kernel(x, y; dyadic_order=λ) - exact) for λ in 0:5]
        @test errs[end] < 1e-4
        # second order: once refined, each step cuts the error by about 4
        @test all(3 .< errs[end-2:end-1] ./ errs[end-1:end] .< 5)
    end

    @testset "one segment each: Σ cᵏ/(k!)²" begin
        x = [0.0 0.0; 0.3 -0.2]; y = [0.0 0.0; 0.5 0.4]
        c = dot(x[2, :], y[2, :])
        exact = sum(c^k / factorial(k)^2 for k in 0:15)
        @test sig_kernel(x, y; dyadic_order=6) ≈ exact rtol=1e-6
        @test sig_kernel(x, y, 15) ≈ exact
    end

    @testset "degenerate and invalid input" begin
        @test sig_kernel(zeros(1, 2), randn(5, 2)) == 1
        @test_throws ArgumentError sig_kernel(randn(3, 2), randn(3, 3))
        @test_throws ArgumentError sig_kernel(randn(3, 2), randn(3, 2); dyadic_order=-1)
        @test_throws ArgumentError sig_gram(randn(3, 2, 2), randn(3, 3, 2))
        # a one-point path has no cells; the adjoint must not read past them
        for x in (zeros(1, 2), randn(1, 2)), λ in (0, 1)
            gx, gy = Zygote.gradient((a, b) -> sig_kernel(a, b; dyadic_order=λ), x, randn(4, 2))
            @test iszero(gx) && iszero(gy)
        end
        @test iszero(Zygote.gradient(A -> sum(sig_gram(A, randn(4, 2, 2))), randn(1, 2, 3))[1])
    end

    @testset "Gram matrices equal pairwise kernels (threaded=$thr)" for thr in (true, false)
        X, Y = walk(9, 3, 5), walk(6, 3, 4)
        pw(λ) = [sig_kernel(X[:, :, a], Y[:, :, b]; dyadic_order=λ) for a in 1:5, b in 1:4]
        @test sig_gram(X, Y; dyadic_order=1, threaded=thr) ≈ pw(1)
        @test sig_gram(X; dyadic_order=1, threaded=thr) ≈ sig_gram(X, X; dyadic_order=1)
        @test issymmetric(sig_gram(X; threaded=thr))
        @test sig_gram(X, Y, 4; threaded=thr) ≈
              [sig_kernel(X[:, :, a], Y[:, :, b], 4) for a in 1:5, b in 1:4]
        @test sig_gram(X, 4; threaded=thr) ≈ sig_gram(X, X, 4)
    end

    # The rounding of the PDE recurrence used to cost Float32 about 1e-3 here
    # (increments small against K, refined cells sharing one coefficient).
    @testset "Float32 stays close to Float64 (λ=2)" begin
        relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
        bw(n, b...) = Float32.(cumsum(randn(n, 3, b...) ./ sqrt(n); dims=1))
        x, y = bw(100), bw(100)
        x64, y64 = Float64.(x), Float64.(y)
        @test relerr(sig_kernel(x, y; dyadic_order=2), sig_kernel(x64, y64; dyadic_order=2)) < 1e-5
        g32 = Zygote.gradient((a, b) -> sig_kernel(a, b; dyadic_order=2), x, y)
        g64 = Zygote.gradient((a, b) -> sig_kernel(a, b; dyadic_order=2), x64, y64)
        @test relerr(vcat(g32...), vcat(g64...)) < 1e-5
        X, Y = bw(100, 4), bw(100, 3)
        @test relerr(sig_gram(X, Y; dyadic_order=2), sig_gram(Float64.(X), Float64.(Y); dyadic_order=2)) < 1e-5
    end

    @testset "PDE kernel gradient matches ForwardDiff (λ=$λ)" for λ in (0, 2)
        x, y = walk(8, 3), walk(5, 3)
        gx, gy = Zygote.gradient((a, b) -> sig_kernel(a, b; dyadic_order=λ), x, y)
        @test gx ≈ ForwardDiff.gradient(a -> sig_kernel(a, y; dyadic_order=λ), x) rtol=1e-10
        @test gy ≈ ForwardDiff.gradient(b -> sig_kernel(x, b; dyadic_order=λ), y) rtol=1e-10
    end

    @testset "Gram gradients match ForwardDiff (threaded=$thr)" for thr in (true, false)
        X, Y = walk(7, 2, 4), walk(5, 2, 3)
        W, Ws = randn(4, 3), randn(4, 4)
        f(A, B) = sum(sig_gram(A, B; dyadic_order=1, threaded=thr) .* W)
        gX, gY = Zygote.gradient(f, X, Y)
        @test gX ≈ ForwardDiff.gradient(A -> f(A, Y), X) rtol=1e-10
        @test gY ≈ ForwardDiff.gradient(B -> f(X, B), Y) rtol=1e-10

        fs(A) = sum(sig_gram(A; dyadic_order=1, threaded=thr) .* Ws)
        @test Zygote.gradient(fs, X)[1] ≈ ForwardDiff.gradient(fs, X) rtol=1e-10

        ft(A) = sum(sig_gram(A, Y, 4; threaded=thr) .* W)
        @test Zygote.gradient(ft, X)[1] ≈ ForwardDiff.gradient(ft, X) rtol=1e-10
    end

    @testset "RBF static kernel" begin
        x, y = walk(9, 2), walk(6, 2)
        κ = RBFKernel(0.7)
        k = sig_kernel(x, y; static_kernel=κ)
        @test sig_kernel(x .+ 3.0, y .+ 3.0; static_kernel=κ) ≈ k     # translation invariant
        # large σ: second differences of κ tend to ⟨Δx, Δy⟩ / σ²
        σ = 1e3
        k_rbf = sig_kernel(x, y; static_kernel=RBFKernel(σ), dyadic_order=1)
        k_lin = sig_kernel(x ./ σ, y ./ σ; dyadic_order=1)
        @test (k_rbf - 1) ≈ (k_lin - 1) rtol=1e-4
        @test_throws ArgumentError RBFKernel(0.0)
        @test sig_kernel(x, y; static_kernel=LinearKernel()) == sig_kernel(x, y)
    end

    @testset "RBF Gram equals pairwise, gradients match ForwardDiff (threaded=$thr)" for thr in (true, false)
        κ = RBFKernel(0.5)
        X, Y = walk(7, 2, 5), walk(6, 2, 3)
        @test sig_gram(X, Y; static_kernel=κ, dyadic_order=1, threaded=thr) ≈
              [sig_kernel(X[:, :, a], Y[:, :, b]; static_kernel=κ, dyadic_order=1)
               for a in 1:5, b in 1:3]
        @test sig_gram(X; static_kernel=κ, threaded=thr) ≈ sig_gram(X, X; static_kernel=κ)

        x, y = X[:, :, 1], Y[:, :, 1]
        gx, gy = Zygote.gradient((a, b) -> sig_kernel(a, b; static_kernel=κ, dyadic_order=1), x, y)
        @test gx ≈ ForwardDiff.gradient(a -> sig_kernel(a, y; static_kernel=κ, dyadic_order=1), x) rtol=1e-10
        @test gy ≈ ForwardDiff.gradient(b -> sig_kernel(x, b; static_kernel=κ, dyadic_order=1), y) rtol=1e-10

        W, Ws = randn(5, 3), randn(5, 5)
        f(A, B) = sum(sig_gram(A, B; static_kernel=κ, threaded=thr) .* W)
        gX, gY = Zygote.gradient(f, X, Y)
        @test gX ≈ ForwardDiff.gradient(A -> f(A, Y), X) rtol=1e-10
        @test gY ≈ ForwardDiff.gradient(B -> f(X, B), Y) rtol=1e-10
        fs(A) = sum(sig_gram(A; static_kernel=κ, dyadic_order=1, threaded=thr) .* Ws)
        @test Zygote.gradient(fs, X)[1] ≈ ForwardDiff.gradient(fs, X) rtol=1e-10
    end

    @testset "batched kernels equal pairwise kernels (threaded=$thr)" for thr in (true, false)
        # B = 21 leaves a partly filled lane group; N < M and N > M sweep either path
        for (N, M, B) in ((9, 6, 21), (5, 11, 3), (1, 4, 2)), λ in (0, 2),
            κ in (LinearKernel(), RBFKernel(0.6))
            X, Y = walk(N, 2, B), walk(M, 2, B)
            @test sig_kernel(X, Y; dyadic_order=λ, static_kernel=κ, threaded=thr) ≈
                  [sig_kernel(X[:, :, b], Y[:, :, b]; dyadic_order=λ, static_kernel=κ)
                   for b in 1:B] rtol=1e-12
        end
        X, Y = walk(7, 3, 5), walk(6, 3, 5)
        @test sig_kernel(X, Y, 4; threaded=thr) ≈ [sig_kernel(X[:, :, b], Y[:, :, b], 4) for b in 1:5]
        @test sig_kernel(Float32.(X), Float32.(Y); threaded=thr) ≈ sig_kernel(X, Y) rtol=1e-5
        @test sig_kernel(X, Y; threaded=thr) isa Vector{Float64}
        @test sig_kernel(zeros(3, 2, 0), zeros(4, 2, 0); threaded=thr) == Float64[]
    end

    # The batched sweeps have their own copy of the recurrence: in Float32 they must
    # stay as close to Float64 as the single-pair code (both used to be off by ~1e-3
    # at dyadic order 2).
    @testset "batched and single-pair agree in Float32 (λ=$λ, $(nameof(typeof(κ))))" for
            λ in (0, 2), κ in (LinearKernel(), RBFKernel(0.5))
        relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
        B = 5
        X = Float32.(cumsum(randn(100, 3, B) ./ 10; dims=1))
        Y = Float32.(cumsum(randn(100, 3, B) ./ 10; dims=1))
        X64, Y64 = Float64.(X), Float64.(Y)
        kw = (dyadic_order=λ, static_kernel=κ)
        kb = sig_kernel(X, Y; kw...)
        ks = [sig_kernel(X[:, :, b], Y[:, :, b]; kw...) for b in 1:B]
        k64 = sig_kernel(X64, Y64; kw...)
        @test kb isa Vector{Float32}
        @test relerr(kb, k64) < 1e-5
        @test relerr(kb, ks) < 1e-5
        w = randn(Float32, B)
        gb = Zygote.gradient((A, C) -> sum(w .* sig_kernel(A, C; kw...)), X, Y)
        gs = Zygote.gradient((A, C) -> sum(w[b] * sig_kernel(A[:, :, b], C[:, :, b]; kw...) for b in 1:B), X, Y)
        g64 = Zygote.gradient((A, C) -> sum(w .* sig_kernel(A, C; kw...)), X64, Y64)
        @test relerr(vcat(vec.(gb)...), vcat(vec.(g64)...)) < 1e-5
        @test relerr(vcat(vec.(gb)...), vcat(vec.(gs)...)) < 1e-5
    end

    @testset "batched kernel: invalid input" begin
        @test_throws ArgumentError sig_kernel(randn(3, 2, 4), randn(3, 2, 5))
        @test_throws ArgumentError sig_kernel(randn(3, 2, 4), randn(3, 2, 5), 3)
        @test_throws ArgumentError sig_kernel(randn(3, 2, 4), randn(3, 3, 4))
        @test_throws ArgumentError sig_kernel(randn(3, 2, 4), randn(3, 2, 4); dyadic_order=-1)
        # an empty batch gives an empty result, with or without a truncation level
        @test sig_kernel(zeros(3, 2, 0), zeros(4, 2, 0)) == Float64[]
        @test sig_kernel(zeros(3, 2, 0), zeros(4, 2, 0), 2) == Float64[]
    end

    @testset "batched kernel gradients match ForwardDiff (threaded=$thr)" for thr in (true, false)
        for (N, M, B) in ((7, 5, 19), (4, 8, 3)), λ in (0, 1),
            κ in (LinearKernel(), RBFKernel(0.5))
            X, Y = walk(N, 2, B), walk(M, 2, B)
            w = randn(B)
            f(A, C) = sum(w .* sig_kernel(A, C; dyadic_order=λ, static_kernel=κ, threaded=thr))
            gX, gY = Zygote.gradient(f, X, Y)
            @test gX ≈ ForwardDiff.gradient(A -> f(A, Y), X) rtol=1e-10
            @test gY ≈ ForwardDiff.gradient(C -> f(X, C), Y) rtol=1e-10
        end
        X, Y = walk(6, 2, 4), walk(5, 2, 4)
        ft(A) = sum(abs2, sig_kernel(A, Y, 3; threaded=thr))
        @test Zygote.gradient(ft, X)[1] ≈ ForwardDiff.gradient(ft, X) rtol=1e-10
        _, back = Zygote.pullback(A -> sig_kernel(A, Y; threaded=thr), X)
        @test iszero(back(zeros(4))[1])
        # grids past the memory budget fall back to one pair at a time
        X, Y, w = walk(7, 2, 9), walk(5, 2, 9), randn(9)
        for λ in (0, 1), κ in (LinearKernel(), RBFKernel(0.5))
            lanes = ChenSignatures._batch_kernel_vjp(X, Y, w, λ, κ, thr)
            pairs = ChenSignatures._batch_kernel_vjp(X, Y, w, λ, κ, thr; budget=0)
            @test lanes[1] ≈ pairs[1] rtol=1e-12
            @test lanes[2] ≈ pairs[2] rtol=1e-12
        end
    end

    @testset "kernel ridge on a Gram matrix" begin
        X = walk(12, 2, 30)
        K = sig_gram(X; dyadic_order=1)
        @test isposdef(Symmetric(K + 1e-8I))
        @test isposdef(Symmetric(sig_gram(X; static_kernel=RBFKernel(0.5)) + 1e-8I))
    end
end
