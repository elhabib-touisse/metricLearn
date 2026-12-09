using Test
using LinearAlgebra
using Random
using MetricLearn

@testset "PSD utilities" begin
    rng = MersenneTwister(42)

    @testset "symmetrize & symmetrize! ($T)" for T in (Float64, Float32)
        A = randn(rng, T, 6, 6)
        S = @inferred symmetrize(A)
        @test S isa Symmetric{T, Matrix{T}}
        @test issymmetric(S)
        @test S.data == S.data'
        @test Matrix(S) == Matrix(S)'
        @test S ≈ (A + A') / T(2)

        # In-place symmetrization
        B = copy(A)
        S_ip = @inferred symmetrize!(B)
        @test S_ip isa Symmetric{T, Matrix{T}}
        @test S_ip.data === B
        @test B == B'
        @test S_ip == S

        # Empty 0×0 matrix
        E = zeros(T, 0, 0)
        SE = @inferred symmetrize(E)
        @test SE isa Symmetric{T, Matrix{T}}
        @test size(SE) == (0, 0)

        # Non-square throws DimensionMismatch
        @test_throws DimensionMismatch symmetrize(randn(rng, T, 3, 4))
        @test_throws DimensionMismatch symmetrize!(randn(rng, T, 3, 4))
    end

    @testset "symmetrize with integer input" begin
        A = [1 2 3; 4 5 6; 7 8 9]
        S = @inferred symmetrize(A)
        @test S isa Symmetric{Float64, Matrix{Float64}}
        @test S == [1.0 3.0 5.0; 3.0 5.0 7.0; 5.0 7.0 9.0]
    end

    @testset "project_psd ($T)" for T in (Float64, Float32)
        rtol = T === Float64 ? 1e-12 : 1f-5
        eig_floor = T === Float64 ? -1e-10 : -1f-5

        # Indefinite asymmetric matrix
        A = randn(rng, T, 8, 8)
        P = @inferred project_psd(A)
        @test P isa Symmetric{T, Matrix{T}}
        @test P.data == P.data'
        @test minimum(eigvals(P)) >= eig_floor

        # Idempotency
        P2 = project_psd(P)
        @test isapprox(P2, P; rtol=rtol, atol=rtol)

        # Optimality: variational inequality tr((S - P) * (Q - P)) <= 0 for PSD Q
        S = symmetrize(A)
        for _ in 1:10
            R = randn(rng, T, 8, 8)
            Q = symmetrize!(R' * R)
            @test tr((S - P) * (Q - P)) <= T(1e-4) * norm(S) * norm(Q)
            @test norm(S - P) <= norm(S - Q) + T(1e-4) * norm(S)
        end

        # Already PSD matrix is preserved identically
        G = randn(rng, T, 5, 5)
        M_psd = symmetrize!(G' * G + I)
        @test project_psd(M_psd) == M_psd

        # min_eigval floor
        eps_floor = T(0.25)
        P_floor = @inferred project_psd(A; min_eigval=eps_floor)
        @test P_floor isa Symmetric{T, Matrix{T}}
        @test minimum(eigvals(P_floor)) >= eps_floor - T(1e-5)

        # Empty 0×0 matrix
        @test size(project_psd(zeros(T, 0, 0))) == (0, 0)

        # Negative min_eigval rejected
        @test_throws ArgumentError project_psd(A; min_eigval=-one(T))
    end

    @testset "components_from_metric ($T)" for T in (Float64, Float32)
        rtol = T === Float64 ? 1e-10 : 1f-4

        # Full-rank SPD matrix
        G = randn(rng, T, 6, 6)
        M = symmetrize!(G' * G + T(0.1) * I)
        L = @inferred components_from_metric(M)
        @test L isa Matrix{T}
        @test size(L) == (6, 6)
        @test isapprox(L' * L, M; rtol=rtol, atol=rtol)

        # Rank-deficient PSD matrix with slight negative numerical noise
        U = randn(rng, T, 3, 7)
        M_low = symmetrize!(U' * U)
        eig = eigen(M_low)
        # Perturb zero eigenvalues slightly negative
        vals_noisy = copy(eig.values)
        vals_noisy[1:4] .= -T(1e-12)
        M_noisy = symmetrize!(eig.vectors * Diagonal(vals_noisy) * eig.vectors')

        L_full = @inferred components_from_metric(M_noisy)
        @test size(L_full) == (7, 7)
        @test all(isfinite, L_full)
        @test isapprox(L_full' * L_full, M_low; rtol=rtol, atol=rtol)

        # With tolerance truncation
        L_trunc = @inferred components_from_metric(M_noisy; tol=T(1e-5))
        @test size(L_trunc) == (3, 7)
        @test isapprox(L_trunc' * L_trunc, M_low; rtol=rtol, atol=rtol)

        # With max_rank
        L_r2 = @inferred components_from_metric(M; max_rank=2)
        @test size(L_r2) == (2, 6)
        # Top-2 rows should match best rank-2 PSD approximation
        eig_M = eigen(M)
        top2_vals = eig_M.values[(end - 1):end]
        top2_vecs = eig_M.vectors[:, (end - 1):end]
        M_r2 = top2_vecs * Diagonal(top2_vals) * top2_vecs'
        @test isapprox(L_r2' * L_r2, M_r2; rtol=rtol, atol=rtol)

        # Zero matrix
        L_zero = components_from_metric(zeros(T, 4, 4); tol=zero(T))
        @test size(L_zero) == (0, 4)

        # Empty 0×0 matrix
        @test size(components_from_metric(zeros(T, 0, 0))) == (0, 0)

        # Invalid kwargs
        @test_throws ArgumentError components_from_metric(M; tol=-one(T))
        @test_throws ArgumentError components_from_metric(M; max_rank=-1)
    end
end
