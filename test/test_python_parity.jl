using Test
using LinearAlgebra
using Random

# Ensure CondaPkg discovers test/CondaPkg.toml inside Pkg.test()'s temporary sandbox
let test_dir = @__DIR__
    if !(test_dir in LOAD_PATH)
        push!(LOAD_PATH, test_dir)
    end
end

using PythonCall
using MetricLearn

@testset "Differential parity against Python metric_learn" begin
    np = pyimport("numpy")
    ml = pyimport("metric_learn")
    scipy_dist = pyimport("scipy.spatial.distance")

    rng = MersenneTwister(2026)

    function assert_covariance_parity(
        X_jl::Matrix{Float64},
        X_test_jl::Matrix{Float64};
        rtol_M::Float64=1e-10,
        atol_M::Float64=1e-10,
        rtol_D::Float64=1e-10,
        atol_D::Float64=1e-10,
    )
        # Julia is column-major (d, n); Python metric_learn expects (n, d)
        X_py = np.ascontiguousarray(permutedims(X_jl))
        X_test_py = np.ascontiguousarray(permutedims(X_test_jl))

        # Fit Julia and Python models
        model_jl = fit(Covariance(), X_jl)
        model_py = ml.Covariance()
        model_py.fit(X_py)

        # 1. Compare Mahalanobis matrices M
        M_jl = Matrix(mahalanobis_matrix(model_jl))
        M_py = pyconvert(Matrix{Float64}, model_py.get_mahalanobis_matrix())
        @test size(M_jl) == size(M_py)
        @test isapprox(M_jl, M_py; rtol=rtol_M, atol=atol_M)

        # 2. Compare transformed pairwise distances on training data
        D_jl = pairwise_distance(model_jl, X_jl)
        Z_py = model_py.transform(X_py)
        D_py = pyconvert(Matrix{Float64}, scipy_dist.cdist(Z_py, Z_py, metric="euclidean"))
        @test size(D_jl) == size(D_py)
        @test isapprox(D_jl, D_py; rtol=rtol_D, atol=atol_D)

        # 3. Compare transformed pairwise distances on held-out test data
        D_test_jl = pairwise_distance(model_jl, X_test_jl)
        Z_test_py = model_py.transform(X_test_py)
        D_test_py = pyconvert(
            Matrix{Float64},
            scipy_dist.cdist(Z_test_py, Z_test_py, metric="euclidean"),
        )
        @test isapprox(D_test_jl, D_test_py; rtol=rtol_D, atol=atol_D)

        # 4. Compare cross-distances between train and test sets
        D_cross_jl = pairwise_distance(model_jl, X_jl, X_test_jl)
        D_cross_py = pyconvert(
            Matrix{Float64},
            scipy_dist.cdist(Z_py, Z_test_py, metric="euclidean"),
        )
        @test isapprox(D_cross_jl, D_cross_py; rtol=rtol_D, atol=atol_D)
    end

    @testset "Full-rank Gaussian data (non-centered)" begin
        d, n = 6, 80
        A = randn(rng, d, d)
        X = A * randn(rng, d, n) .+ [1.0, -3.0, 5.5, 0.2, -10.0, 4.0]
        X_test = A * randn(rng, d, 15) .+ [1.0, -3.0, 5.5, 0.2, -10.0, 4.0]
        assert_covariance_parity(X, X_test)
    end

    @testset "Full-rank centered data" begin
        d, n = 5, 60
        X = randn(rng, d, n)
        X .-= sum(X; dims=2) ./ n
        X_test = randn(rng, d, 12)
        assert_covariance_parity(X, X_test)
    end

    @testset "Singular covariance: collinear features + constant feature" begin
        n = 50
        X_base = randn(rng, 3, n)
        X = vcat(
            X_base,
            (1.5 .* X_base[1:1, :] .- 2.0 .* X_base[2:2, :]),
            X_base[3:3, :],
            fill(7.0, 1, n),
        )
        X_test_base = randn(rng, 3, 10)
        X_test = vcat(
            X_test_base,
            (1.5 .* X_test_base[1:1, :] .- 2.0 .* X_test_base[2:2, :]),
            X_test_base[3:3, :],
            fill(7.0, 1, 10),
        )
        assert_covariance_parity(X, X_test)
    end

    @testset "High-dimensional singular regime (d > n)" begin
        d, n = 16, 6
        X = randn(rng, d, n) .+ 2.0
        X_test = randn(rng, d, 8) .+ 2.0
        assert_covariance_parity(X, X_test)
    end

    @testset "1D feature space (d = 1)" begin
        X = randn(rng, 1, 30) .+ 5.0
        X_test = randn(rng, 1, 10) .+ 5.0
        assert_covariance_parity(X, X_test)
    end

    @testset "Minimum sample size (n = 2)" begin
        X = randn(rng, 4, 2)
        X_test = randn(rng, 4, 5)
        assert_covariance_parity(X, X_test)
    end

    @testset "All-constant data (d >= 2, zero covariance)" begin
        X = repeat([1.0, -2.5, 3.0], 1, 10)
        X_test = randn(rng, 3, 5)
        assert_covariance_parity(X, X_test)
    end

    @testset "Ill-conditioned trap: σ_min / σ_max ≈ 1e-10 (λ_min / λ_max ≈ 1e-20)" begin
        d, n = 5, 60
        # Orthonormal left basis U (d × d)
        U = Matrix(qr(randn(rng, d, d)).Q)
        # Centered orthonormal right basis W (n × d) with W' * 1 = 0 and W' * W = I
        G = randn(rng, n, d)
        G .-= sum(G; dims=1) ./ n
        W = Matrix(qr(G).Q)

        # Singular values of Z = X_c / sqrt(n - 1):
        # σ_min / σ_max = 1e-10 > d * eps(Float64) ≈ 1.11e-15,
        # but λ_min / λ_max = 1e-20 < d * eps(Float64), so both Julia & Python must drop it.
        σ_target = [1.0, 0.7, 0.4, 0.2, 1e-10]
        X = sqrt(n - 1) .* (U * Diagonal(σ_target) * W') .+ [1.0, -2.0, 0.5, 3.0, -1.0]

        # Sanity-check actual singular value ratio of centered data
        Xc = X .- (sum(X; dims=2) ./ n)
        sv = svdvals(Xc ./ sqrt(n - 1))
        @test 1e-11 < sv[end] / sv[1] < 1e-9
        @test sv[end] / sv[1] > d * eps(Float64)
        @test (sv[end] / sv[1])^2 < d * eps(Float64)

        # Ensure Julia truncates the 5th direction (effective rank = 4)
        model_jl = fit(Covariance(), X)
        @test size(components(model_jl)) == (d - 1, d)

        X_test = randn(rng, d, 12)
        assert_covariance_parity(X, X_test)
    end
end
