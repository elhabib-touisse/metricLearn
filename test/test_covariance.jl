using Test
using LinearAlgebra
using Statistics
using Random
using Distances
using StatsAPI
using FiniteDifferences
using MetricLearn

function check_metric_invariants(
    model::AbstractMetricModel,
    X::AbstractMatrix{T};
    expected_rank::Union{Nothing, Int}=nothing,
) where {T<:AbstractFloat}
    d, n = size(X)
    M = @inferred mahalanobis_matrix(model)
    L = @inferred components(model)
    dist = @inferred metric(model)
    sqdist = @inferred sqmetric(model)

    # Exact types & shapes
    @test M isa Symmetric{T, Matrix{T}}
    @test L isa Matrix{T}
    @test dist isa Mahalanobis{Matrix{T}}
    @test sqdist isa SqMahalanobis{Matrix{T}}
    @test size(M) == (d, d)
    @test size(L, 2) == d
    @test 0 <= size(L, 1) <= d
    if !isnothing(expected_rank)
        @test size(L, 1) == expected_rank
    end

    # 1. Exact symmetry of M
    @test issymmetric(M)
    @test M.data == M.data'
    @test Matrix(M) == Matrix(M)'

    # 2. Positive semidefiniteness
    λ_min = minimum(eigvals(M))
    if T === Float64
        @test λ_min >= -1e-10
    else
        scale = max(one(T), opnorm(Matrix(M)))
        @test λ_min >= -T(1e-4) * scale
    end

    # 3. Consistency L' * L ≈ M
    rtol = T === Float64 ? 1e-10 : 1f-4
    atol = T === Float64 ? 1e-10 : 1f-4
    LtL = size(L, 1) == 0 ? zeros(T, d, d) : L' * L
    @test isapprox(LtL, M; rtol=rtol, atol=atol)

    # 4. transform & pairwise_distance
    Z = @inferred transform(model, X)
    @test Z isa Matrix{T}
    @test size(Z) == (size(L, 1), n)

    D = @inferred pairwise_distance(model, X)
    @test D isa Matrix{T}
    @test size(D) == (n, n)
    @test all(>=(zero(T)), D)
    @test all(isfinite, D)
    @test isapprox(D, D'; rtol=rtol, atol=atol)
    @test all(i -> abs(D[i, i]) <= atol, 1:n)

    # 5. Coherence Euclidean()(L*x, L*y) ≈ Mahalanobis(M)(x, y)
    n_check = min(n, 8)
    for j in 1:n_check, i in 1:n_check
        x = @view X[:, i]
        y = @view X[:, j]
        lx = @inferred transform(model, x)
        ly = transform(model, y)
        d_euc = Euclidean()(lx, ly)
        # Guard against tiny negative roundoff inside Mahalanobis for equal/nullspace vectors
        sq_m = sqdist(x, y)
        @test sq_m >= -atol * max(one(T), abs(d_euc^2))
        @test isapprox(d_euc^2, max(sq_m, zero(T)); rtol=rtol, atol=atol)
        @test isapprox(D[i, j], d_euc; rtol=rtol, atol=atol)
        if sq_m > atol
            @test isapprox(d_euc, dist(x, y); rtol=rtol, atol=atol)
        end
    end

    # Two-matrix pairwise_distance (note: Euclidean() on identical columns via
    # two-arg Gram formula sqrt(max(‖a‖² + ‖b‖² - 2 a·b, 0)) has O(sqrt(eps(T))*‖a‖)
    # roundoff at distance 0 in Float32 for large d)
    if n >= 3
        X1 = X[:, 1:2]
        X2 = X[:, 2:min(n, 5)]
        D12 = @inferred pairwise_distance(model, X1, X2)
        @test D12 isa Matrix{T}
        @test size(D12) == (size(X1, 2), size(X2, 2))
        D_sub = D[1:2, 2:min(n, 5)]
        atol_d12 = T === Float64 ? atol : max(atol, sqrt(eps(T)) * max(one(T), maximum(D)))
        @test isapprox(D12 .^ 2, D_sub .^ 2; rtol=rtol, atol=atol * max(one(T), maximum(D)^2))
        @test isapprox(D12, D_sub; rtol=rtol, atol=atol_d12)
    end
end

@testset "Covariance algorithm" begin
    rng = MersenneTwister(1234)

    @testset "Invariants on full-rank data ($T)" for T in (Float64, Float32)
        d, n = 5, 60
        A = randn(rng, T, d, d)
        X = A * randn(rng, T, d, n) .+ T(3.5)

        learner = Covariance()
        model = @inferred fit(learner, X)
        @test model isa CovarianceModel{T}
        check_metric_invariants(model, X; expected_rank=d)

        # Matches direct pinv(cov(X; dims=2))
        Σ = symmetrize(cov(X; dims=2))
        M_ref = pinv(Matrix(Σ))
        rtol = T === Float64 ? 1e-10 : 1f-3
        @test isapprox(mahalanobis_matrix(model), M_ref; rtol=rtol, atol=rtol)

        # Also works when optional y is passed (ignored)
        model_y = fit(learner, X, rand(rng, 1:3, n))
        @test mahalanobis_matrix(model_y) == mahalanobis_matrix(model)
        model_nothing = fit(learner, X, nothing)
        @test mahalanobis_matrix(model_nothing) == mahalanobis_matrix(model)

        # Show methods do not error
        @test occursin("Covariance", sprint(show, learner))
        @test occursin("CovarianceModel", sprint(show, model))

        # Finite-difference gradient check: ∇_x d_M²(x, y) == 2 M (x - y)
        if T === Float64
            x = X[:, 1]
            y = X[:, 2]
            M = mahalanobis_matrix(model)
            sqd = sqmetric(model)
            fdm = central_fdm(5, 1)
            g_sq, = grad(fdm, v -> sqd(v, y), x)
            g_proj, = grad(fdm, v -> sum(abs2, transform(model, v) - transform(model, y)), x)
            @test isapprox(g_sq, 2 .* (M * (x - y)); rtol=1e-7, atol=1e-7)
            @test isapprox(g_proj, g_sq; rtol=1e-7, atol=1e-7)
        end
    end

    @testset "Centered vs non-centered invariance ($T)" for T in (Float64, Float32)
        d, n = 4, 50
        X_centered = randn(rng, T, d, n)
        X_centered .-= mean(X_centered; dims=2)
        shift = T[10.0, -25.0, 42.0, -7.5]
        X_shifted = X_centered .+ shift

        m_centered = fit(Covariance(), X_centered)
        m_shifted = fit(Covariance(), X_shifted)

        rtol = T === Float64 ? 1e-10 : 1f-3
        @test isapprox(
            mahalanobis_matrix(m_centered),
            mahalanobis_matrix(m_shifted);
            rtol=rtol,
            atol=rtol,
        )
        @test isapprox(
            pairwise_distance(m_centered, X_centered),
            pairwise_distance(m_shifted, X_shifted);
            rtol=rtol,
            atol=rtol,
        )
    end

    @testset "Collinear features / singular covariance ($T)" for T in (Float64, Float32)
        n = 40
        X_base = randn(rng, T, 3, n)
        # 5 features with rank 3: row 4 is linear combo of rows 1 & 2, row 5 is constant
        X = vcat(
            X_base,
            (T(2.0) .* X_base[1:1, :] .- T(0.5) .* X_base[2:2, :]),
            fill(T(4.2), 1, n),
        )
        model = @inferred fit(Covariance(), X)
        @test model isa CovarianceModel{T}
        check_metric_invariants(model, X; expected_rank=3)

        # Moore-Penrose pseudoinverse identities: Σ M Σ ≈ Σ and M Σ M ≈ M
        Σ = symmetrize(cov(X; dims=2))
        M = mahalanobis_matrix(model)
        rtol = T === Float64 ? 1e-10 : 1f-3
        @test isapprox(Σ * M * Σ, Σ; rtol=rtol, atol=rtol)
        @test isapprox(M * Σ * M, M; rtol=rtol, atol=rtol)
        # Constant feature (row 5) must have zero weight in M
        @test isapprox(M[5, :], zeros(T, 5); atol=rtol)
        @test isapprox(M[:, 5], zeros(T, 5); atol=rtol)
    end

    @testset "High-dimensional regime d > n ($T)" for T in (Float64, Float32)
        d, n = 20, 7
        X = randn(rng, T, d, n) .+ T(1.5)
        model = @inferred fit(Covariance(), X)
        @test model isa CovarianceModel{T}
        # Centered n samples span at most n - 1 dimensions
        check_metric_invariants(model, X; expected_rank=n - 1)

        Σ = symmetrize(cov(X; dims=2))
        M = mahalanobis_matrix(model)
        rtol = T === Float64 ? 1e-10 : 1f-3
        @test isapprox(Σ * M * Σ, Σ; rtol=rtol, atol=rtol)
        @test isapprox(M * Σ * M, M; rtol=rtol, atol=rtol)
    end

    @testset "Extreme edge cases ($T)" for T in (Float64, Float32)
        rtol = T === Float64 ? 1e-10 : 1f-4

        # 1D data (d = 1)
        X1d = randn(rng, T, 1, 25)
        m1d = fit(Covariance(), X1d)
        check_metric_invariants(m1d, X1d; expected_rank=1)
        @test isapprox(mahalanobis_matrix(m1d)[1, 1], inv(var(vec(X1d))); rtol=rtol)

        # Minimum sample count n = 2
        X_min = randn(rng, T, 4, 2)
        m_min = fit(Covariance(), X_min)
        check_metric_invariants(m_min, X_min; expected_rank=1)

        # Constant data (all observations identical -> zero covariance, rank 0)
        X_const = repeat(T[1.0, 2.0, 3.0], 1, 10)
        m_const = fit(Covariance(), X_const)
        check_metric_invariants(m_const, X_const; expected_rank=0)
        @test iszero(mahalanobis_matrix(m_const))
        @test iszero(pairwise_distance(m_const, X_const))

        # corrected=false vs corrected=true
        X = randn(rng, T, 4, 15)
        m_corr = fit(Covariance(; corrected=true), X)
        m_uncorr = fit(Covariance(; corrected=false), X)
        @test isapprox(
            mahalanobis_matrix(m_uncorr),
            (T(15) / T(14)) .* mahalanobis_matrix(m_corr);
            rtol=rtol,
        )

        # corrected=false allows n = 1 (zero variance -> rank 0)
        m_n1 = fit(Covariance(; corrected=false), randn(rng, T, 3, 1))
        @test size(components(m_n1)) == (0, 3)
        @test iszero(mahalanobis_matrix(m_n1))

        # Multi-block R-SVD regime (n > 2d with d > 64) vs direct SVD reference
        d_blk, n_blk = 70, 200
        X_blk = randn(rng, T, d_blk, n_blk) .+ T(2.5)
        m_blk = @inferred fit(Covariance(), X_blk)
        check_metric_invariants(m_blk, X_blk; expected_rank=d_blk)
        Z_ref = (X_blk .- mean(X_blk; dims=2)) ./ sqrt(T(n_blk - 1))
        F_ref = svd!(Z_ref)
        L_ref = (F_ref.U ./ F_ref.S')'
        M_ref = symmetrize!(L_ref' * L_ref)
        rtol_blk = T === Float64 ? 1e-11 : 1f-3
        @test isapprox(mahalanobis_matrix(m_blk), M_ref; rtol=rtol_blk, atol=rtol_blk)

        # Exact boundary n == 2d (direct SVD path)
        X_bnd = randn(rng, T, 10, 20)
        m_bnd = @inferred fit(Covariance(), X_bnd)
        check_metric_invariants(m_bnd, X_bnd; expected_rank=10)
    end

    @testset "Integer inputs and non-contiguous matrix views" begin
        X_int = [1 2 4 7 11; 3 1 5 2 8; 2 4 6 8 10]
        m_int = @inferred fit(Covariance(), X_int)
        @test m_int isa CovarianceModel{Float64}
        check_metric_invariants(m_int, Float64.(X_int))

        # SubArray and Adjoint inputs
        X_full = randn(rng, 10, 30)
        X_view = @view X_full[2:6, 5:25]
        m_view = fit(Covariance(), X_view)
        m_mat = fit(Covariance(), Matrix(X_view))
        @test isapprox(mahalanobis_matrix(m_view), mahalanobis_matrix(m_mat); rtol=1e-12)

        X_adj = randn(rng, 30, 4)'
        m_adj = fit(Covariance(), X_adj)
        check_metric_invariants(m_adj, Matrix(X_adj); expected_rank=4)
    end

    @testset "Input validation and error handling" begin
        @test_throws ArgumentError Covariance(; rtol=-1e-5)
        @test_throws ArgumentError Covariance(; atol=-1e-5)
        @test_throws ArgumentError fit(Covariance(), zeros(0, 5))
        @test_throws ArgumentError fit(Covariance(; corrected=true), randn(3, 1))
        @test_throws ArgumentError fit(Covariance(; corrected=false), zeros(3, 0))
        @test_throws ArgumentError fit(Covariance(), [1.0 NaN; 2.0 3.0])
        @test_throws ArgumentError fit(Covariance(), [1.0 Inf; 2.0 3.0])

        model = fit(Covariance(), randn(rng, 4, 20))
        @test_throws DimensionMismatch transform(model, randn(rng, 5, 10))
        @test_throws DimensionMismatch transform(model, randn(rng, 5))
        @test_throws DimensionMismatch pairwise_distance(model, randn(rng, 3, 10))
        @test_throws DimensionMismatch pairwise_distance(model, randn(rng, 4, 5), randn(rng, 3, 5))
    end
end
