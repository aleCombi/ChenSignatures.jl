# The KernelAbstractions extension (GPU sig_gram) run on JLArrays, the CPU reference
# implementation of the GPU array interface, so CI covers it without a GPU.
using JLArrays, KernelAbstractions, GPUArraysCore, ChainRulesCore, Zygote, Random, Test

struct _OtherKernel <: ChenSignatures.StaticKernel end

@testset "GPU sig_gram (KernelAbstractions ext, JLArrays)" begin
    Random.seed!(7)
    paths(N, d, B) = 0.1 .* cumsum(randn(N, d, B); dims = 1)

    @testset "Nx=$Nx Ny=$Ny d=$d λ=$λ" for (Nx, Ny, d, λ) in
            ((10, 10, 3, 0), (13, 8, 2, 0), (7, 11, 4, 1), (6, 6, 3, 2))
        X, Y, W = paths(Nx, d, 3), paths(Ny, d, 4), randn(3, 4)
        K = sig_gram(JLArray(X), JLArray(Y); dyadic_order = λ)
        @test K isa JLArray
        @test Array(K) ≈ sig_gram(X, Y; dyadic_order = λ) rtol = 1e-12
        _, pb = ChainRulesCore.rrule(sig_gram, JLArray(X), JLArray(Y); dyadic_order = λ)
        _, X̄, Ȳ = pb(JLArray(W))
        _, pbc = ChainRulesCore.rrule(sig_gram, X, Y; dyadic_order = λ)
        _, cX̄, cȲ = pbc(W)
        @test Array(X̄) ≈ cX̄ rtol = 1e-10
        @test Array(Ȳ) ≈ cȲ rtol = 1e-10
    end

    @testset "symmetric sig_gram(X)" begin
        X, W = paths(9, 3, 4), randn(4, 4)
        @test Array(sig_gram(JLArray(X))) ≈ sig_gram(X) rtol = 1e-12
        _, pb = ChainRulesCore.rrule(sig_gram, JLArray(X))
        _, pbc = ChainRulesCore.rrule(sig_gram, X)
        @test Array(pb(JLArray(W))[2]) ≈ pbc(W)[2] rtol = 1e-10
    end

    @testset "Float32" begin
        X, Y = Float32.(paths(10, 2, 2)), Float32.(paths(12, 2, 3))
        K = sig_gram(JLArray(X), JLArray(Y))
        @test eltype(K) == Float32
        @test Array(K) ≈ sig_gram(Float64.(X), Float64.(Y)) rtol = 1e-5
    end

    @testset "Float32 stays close to Float64 (λ=2, $(nameof(typeof(κ))))" for κ in
            (LinearKernel(), RBFKernel(0.5))
        relerr(a, b) = maximum(abs.(Array(a) .- b)) / maximum(abs.(b))
        bw(n, B) = Float32.(cumsum(randn(n, 2, B) ./ sqrt(n); dims = 1))
        X, Y, W = bw(60, 2), bw(60, 2), randn(Float32, 2, 2)
        kw = (dyadic_order = 2, static_kernel = κ)
        X64, Y64 = Float64.(X), Float64.(Y)
        @test relerr(sig_gram(JLArray(X), JLArray(Y); kw...), sig_gram(X64, Y64; kw...)) < 1e-5
        _, pb = ChainRulesCore.rrule(sig_gram, JLArray(X), JLArray(Y); kw...)
        _, pbc = ChainRulesCore.rrule(sig_gram, X64, Y64; kw...)
        @test relerr(pb(JLArray(W))[2], pbc(Float64.(W))[2]) < 1e-5
    end

    @testset "Zygote through the rrule" begin
        X, Y, W = paths(8, 2, 2), paths(9, 2, 3), randn(2, 3)
        g = Zygote.gradient((x, y) -> sum(JLArray(W) .* sig_gram(x, y)), JLArray(X), JLArray(Y))
        gc = Zygote.gradient((x, y) -> sum(W .* sig_gram(x, y)), X, Y)
        @test Array(g[1]) ≈ gc[1] rtol = 1e-10
        @test Array(g[2]) ≈ gc[2] rtol = 1e-10
    end

    @testset "RBF static kernel: Nx=$Nx Ny=$Ny d=$d λ=$λ σ=$σ" for (Nx, Ny, d, λ, σ) in
            ((10, 10, 3, 0, 0.7), (13, 8, 2, 0, 1.3), (7, 11, 4, 1, 0.5), (6, 6, 3, 2, 1.0), (9, 5, 1, 1, 0.4))
        κ = RBFKernel(σ)
        X, Y, W = 3 .* paths(Nx, d, 3), 3 .* paths(Ny, d, 4), randn(3, 4)
        K = sig_gram(JLArray(X), JLArray(Y); dyadic_order = λ, static_kernel = κ)
        @test Array(K) ≈ sig_gram(X, Y; dyadic_order = λ, static_kernel = κ) rtol = 1e-12
        _, pb = ChainRulesCore.rrule(sig_gram, JLArray(X), JLArray(Y); dyadic_order = λ, static_kernel = κ)
        _, X̄, Ȳ = pb(JLArray(W))
        _, pbc = ChainRulesCore.rrule(sig_gram, X, Y; dyadic_order = λ, static_kernel = κ)
        _, cX̄, cȲ = pbc(W)
        @test Array(X̄) ≈ cX̄ rtol = 1e-10
        @test Array(Ȳ) ≈ cȲ rtol = 1e-10
    end

    @testset "RBF: symmetric and Float32" begin
        κ = RBFKernel(0.8)
        X, W = 3 .* paths(8, 2, 4), randn(4, 4)
        @test Array(sig_gram(JLArray(X); static_kernel = κ, dyadic_order = 1)) ≈
              sig_gram(X; static_kernel = κ, dyadic_order = 1) rtol = 1e-12
        _, pb = ChainRulesCore.rrule(sig_gram, JLArray(X); static_kernel = κ, dyadic_order = 1)
        _, pbc = ChainRulesCore.rrule(sig_gram, X; static_kernel = κ, dyadic_order = 1)
        @test Array(pb(JLArray(W))[2]) ≈ pbc(W)[2] rtol = 1e-10
        X32 = Float32.(X)
        K32 = sig_gram(JLArray(X32); static_kernel = κ)
        @test eltype(K32) == Float32
        @test Array(K32) ≈ sig_gram(X; static_kernel = κ) rtol = 1e-4
    end

    @testset "unsupported arguments" begin
        X = JLArray(paths(5, 2, 2))
        @test_throws ArgumentError sig_gram(X, X; static_kernel = _OtherKernel())
        @test_throws ArgumentError sig_gram(X; dyadic_order = -1)
        @test_throws DimensionMismatch sig_gram(X, JLArray(paths(5, 3, 2)))
    end
end
