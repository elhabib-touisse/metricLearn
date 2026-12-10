using Test
using LinearAlgebra
using Statistics
using Random
using Distances
using FiniteDifferences
using MetricLearn

# Independent textbook implementation of MLKR loss L(L) = sum_i (ŷ_i - y_i)^2
function _naive_mlkr_loss(L::AbstractMatrix, X::AbstractMatrix, y::AbstractVector)
    n = size(X, 2)
    Z = L * X
    loss = 0.0
    for i in 1:n
        d2 = [i == j ? Inf : sum(abs2, @view(Z[:, i]) .- @view(Z[:, j])) for j in 1:n]
        m = minimum(d2)
        w = [i == j ? 0.0 : exp(m - d2[j]) for j in 1:n]
        denom = sum(w)
        yh = sum(w[j] * Float64(y[j]) for j in 1:n) / denom
        diff = yh - Float64(y[i])
        loss += diff * diff
    end
    return loss
end

function _measure_mlkr_workspace_allocs(::Type{T}) where {T<:AbstractFloat}
    rng = MersenneTwister(5102)
    X = randn(rng, T, 6, 32)
    y = vec(X[1, :].^2 .+ T(0.5) .* X[2, :])
    L = T(0.5) .* randn(rng, T, 3, 6)
    Xc = MetricLearn._center_matrix(X, T)
    yc = MetricLearn._center_vector(y, T)
    ws = MetricLearn._MLKRWorkspace(Xc, yc, 3)
    G = similar(L)

    # Warm-up
    ws(one(T), G, L)
    ws(one(T), nothing, L)

    alloc_fg = @allocated begin
        ws(one(T), G, L)
        nothing
    end
    alloc_f = @allocated begin
        ws(one(T), nothing, L)
        nothing
    end
    return alloc_fg, alloc_f, ws, G, L
end

function check_mlkr_invariants(model::MLKRModel{T}, X::AbstractMatrix{T}, r::Int) where {T<:AbstractFloat}
    d, n = size(X)
    L = components(model)
    M = mahalanobis_matrix(model)
    @test eltype(L) === T
    @test eltype(M) === T
    @test size(L) == (r, d)
    @test size(M) == (d, d)
    @test all(isfinite, L)
    @test all(isfinite, M)

    # Exact symmetry
    @test M isa Symmetric{T, Matrix{T}}
    @test Matrix(M) == Matrix(M)'

    # PSD invariant
    ev = eigvals(M)
    tol_psd = T === Float64 ? -1e-10 : -1f-4
    @test minimum(ev) >= tol_psd

    # Consistency L' * L ≈ M
    rtol = T === Float64 ? 1e-11 : 1f-4
    atol = T === Float64 ? 1e-11 : 1f-4
    @test isapprox(L' * L, Matrix(M); rtol=rtol, atol=atol)

    # Transform & pairwise distance consistency
    Z = transform(model, X)
    @test eltype(Z) === T
    @test size(Z) == (r, n)
    @test isapprox(Z, L * X; rtol=rtol, atol=atol)

    D = pairwise_distance(model, X)
    D_ref = Distances.pairwise(Euclidean(sqrt(eps(T))), Z; dims=2)
    @test isapprox(D, D_ref; rtol=rtol, atol=atol)

    # Euclidean(L*x, L*y) ≈ Mahalanobis(M)(x, y)
    m_dist = metric(model)
    sq_dist = sqmetric(model)
    for i in 1:min(n, 5), j in (i + 1):min(n, 6)
        x = @view X[:, i]
        y = @view X[:, j]
        d_euc = Euclidean()(L * x, L * y)
        d_mah = m_dist(x, y)
        d_sq = sq_dist(x, y)
        @test isapprox(d_euc, d_mah; rtol=T === Float64 ? 1e-9 : 1f-3, atol=T === Float64 ? 1e-10 : 1f-3)
        @test isapprox(d_euc^2, d_sq; rtol=T === Float64 ? 1e-9 : 1f-3, atol=T === Float64 ? 1e-10 : 1f-3)
    end
end

@testset "MLKR" begin
    @testset "Analytical gradient vs FiniteDifferences (central_fdm)" begin
        fdm = central_fdm(5, 1)
        rng = MersenneTwister(5101)

        # 1. Full rank (r = d)
        X1 = randn(rng, 4, 14)
        y1 = vec(X1[1, :].^2 .- 0.5 .* X1[2, :] .+ 0.2 .* randn(rng, 14))
        L1 = 0.6 .* randn(rng, 4, 4)

        # 2. Reduced rank (r < d)
        X2 = randn(rng, 5, 16)
        y2 = vec(sin.(X2[1, :]) .+ X2[2, :] .* X2[3, :])
        L2 = 0.5 .* randn(rng, 2, 5)

        # 3. Uncentered data with huge offsets in both X and y
        X3_base = randn(rng, 4, 14)
        y3_base = vec(0.5 .* X3_base[1, :] .- 0.3 .* X3_base[2, :])
        X3 = X3_base .+ 1.0e4
        y3 = y3_base .+ 1.0e5
        L3 = 0.4 .* randn(rng, 3, 4)

        # 4. Large-scale L where log-sum-exp shift is critical
        X4 = randn(rng, 3, 12) .* 5.0
        y4 = vec(X4[1, :] .^ 2 .+ X4[2, :])
        L4 = 4.0 .* randn(rng, 3, 3)

        for (label, X, y, L) in [
            ("full rank", X1, y1, L1),
            ("reduced rank", X2, y2, L2),
            ("large offset X & y", X3, y3, L3),
            ("large scale log-sum-exp", X4, y4, L4),
        ]
            @testset "$label" begin
                r, d = size(L)
                Xc = MetricLearn._center_matrix(X, Float64)
                yc = MetricLearn._center_vector(y, Float64)
                ws = MetricLearn._MLKRWorkspace(Xc, yc, r)
                G_ana = similar(L)
                val_ws = ws(1.0, G_ana, L)
                # Evaluate naive oracle on centered (Xc, yc) so the test oracle itself
                # does not suffer catastrophic cancellation on 1e4 / 1e5 offsets.
                val_naive = _naive_mlkr_loss(L, Xc, yc)
                @test isapprox(val_ws, val_naive; rtol=1e-11, atol=1e-11)

                G_num = reshape(
                    FiniteDifferences.grad(
                        fdm,
                        v -> _naive_mlkr_loss(reshape(v, r, d), Xc, yc),
                        vec(L),
                    )[1],
                    r,
                    d,
                )
                @test isapprox(G_ana, G_num; rtol=1e-7, atol=1e-7)
            end
        end

        # Verify shift invariance directly against unshifted (X3_base, y3_base)
        @testset "Shift invariance under 1e4 X / 1e5 y offset" begin
            ws_shift = MetricLearn._MLKRWorkspace(
                MetricLearn._center_matrix(X3, Float64),
                MetricLearn._center_vector(y3, Float64),
                size(L3, 1),
            )
            ws_base = MetricLearn._MLKRWorkspace(
                MetricLearn._center_matrix(X3_base, Float64),
                MetricLearn._center_vector(y3_base, Float64),
                size(L3, 1),
            )
            G_shift = similar(L3)
            G_base = similar(L3)
            v_shift = ws_shift(1.0, G_shift, L3)
            v_base = ws_base(1.0, G_base, L3)
            @test isapprox(v_shift, v_base; rtol=1e-10, atol=1e-10)
            @test isapprox(G_shift, G_base; rtol=1e-10, atol=1e-10)
        end
    end

    @testset "Zero allocations & zero subnormals in _MLKRWorkspace" begin
        for T in (Float64, Float32)
            alloc_fg, alloc_f, ws, G, L = _measure_mlkr_workspace_allocs(T)
            @test alloc_fg == 0
            @test alloc_f == 0

            # Large scale stresses exp(-d^2) underflow: confirm zero subnormals in P
            L_big = L .* T(12)
            ws(one(T), G, L_big)
            n_sub = count(x -> !iszero(x) && abs(x) < floatmin(T), ws.P)
            @test n_sub == 0
            @test all(isfinite, G)
        end
    end

    @testset "Invariants: Float64 & Float32, all init modes" begin
        rng = MersenneTwister(5103)
        for T in (Float64, Float32)
            X = randn(rng, T, 5, 28)
            y = vec(sin.(X[1, :]) .+ T(0.5) .* X[2, :].^2 .+ T(0.2) .* randn(rng, T, 28))

            for init_mode in (:auto, :identity, :pca, :random)
                m_full = @inferred fit(
                    MLKR(; init=init_mode, max_iter=60, tol=T(1e-4), rng=MersenneTwister(11)),
                    X,
                    y,
                )
                @test m_full isa MLKRModel{T}
                check_mlkr_invariants(m_full, X, 5)

                m_low = @inferred fit(
                    MLKR(; n_components=2, init=init_mode, max_iter=60, tol=T(1e-4), rng=MersenneTwister(12)),
                    X,
                    y,
                )
                @test m_low isa MLKRModel{T}
                check_mlkr_invariants(m_low, X, 2)
            end
        end

        @test occursin("MLKR", sprint(show, MLKR()))
        X_s = randn(rng, 3, 12)
        y_s = randn(rng, 12)
        m_s = fit(MLKR(; max_iter=15), X_s, y_s)
        @test occursin("MLKRModel", sprint(show, m_s))
    end

    @testset "Nonlinear regression with noise features: loss decrease & R² / MSE improvement" begin
        rng = MersenneTwister(5104)
        # Put nonlinear signal in dims 3:4 (not 1:2!) + 4 high-variance noise features in 1,2,5,6
        function make_nonlinear_reg(rng, n::Int)
            d = 6
            X = zeros(Float64, d, n)
            for j in 1:n
                for q in 1:d
                    X[q, j] = 2.0 * randn(rng)
                end
                # Bounded signal support avoids heavy-tail k-NN extrapolation outliers
                X[3, j] = 2.0 * (rand(rng) - 0.5)
                X[4, j] = 2.0 * (rand(rng) - 0.5)
            end
            y = [sin(2.0 * X[3, j]) + 0.8 * X[4, j]^2 + 0.05 * randn(rng) for j in 1:n]
            return X, y
        end

        X_tr, y_tr = make_nonlinear_reg(rng, 140)
        X_te, y_te = make_nonlinear_reg(rng, 80)

        function knn_reg_mse_r2(D_cross, y_train, y_test; k::Int=5)
            n_te = length(y_test)
            preds = Vector{Float64}(undef, n_te)
            for j in 1:n_te
                ord = partialsortperm(@view(D_cross[:, j]), 1:k)
                preds[j] = mean(y_train[i] for i in ord)
            end
            mse = mean(abs2, preds .- y_test)
            r2 = 1.0 - sum(abs2, preds .- y_test) / sum(abs2, y_test .- mean(y_test))
            return mse, r2
        end

        mse_euc, r2_euc = knn_reg_mse_r2(
            Distances.pairwise(Euclidean(), X_tr, X_te; dims=2),
            y_tr,
            y_te,
        )

        # Full rank starting from scaled identity
        L0_full = 0.25 .* Matrix{Float64}(I, 6, 6)
        loss0 = _naive_mlkr_loss(L0_full, X_tr, y_tr)
        m_full = fit(MLKR(; init=L0_full, max_iter=300, tol=1e-5), X_tr, y_tr)
        @test m_full.objective < loss0
        mse_full, r2_full = knn_reg_mse_r2(pairwise_distance(m_full, X_tr, X_te), y_tr, y_te)
        @test mse_full < 0.4 * mse_euc
        @test r2_full > r2_euc + 0.5
        @test r2_full > 0.65

        # Low rank (n_components = 2): best of 3 random starts by training LOO objective
        # (non-convex rank-2 MLKR can hit a 1D local basin on a single unlucky random draw)
        candidates = [
            fit(
                MLKR(; n_components=2, init=:random, max_iter=300, tol=1e-5, rng=MersenneTwister(seed)),
                X_tr,
                y_tr,
            ) for seed in (42, 43, 44)
        ]
        m_low = argmin(m -> m.objective, candidates)
        @test size(components(m_low)) == (2, 6)
        mse_low, r2_low = knn_reg_mse_r2(pairwise_distance(m_low, X_tr, X_te), y_tr, y_te)
        @test mse_low < 0.4 * mse_euc
        @test r2_low > r2_euc + 0.5
        @test r2_low > 0.65
    end

    @testset "Reproducibility, edge cases & validation" begin
        rng = MersenneTwister(5105)
        X = randn(rng, 4, 20)
        y = vec(X[1, :] .- 0.5 .* X[2, :].^2)

        # Reproducibility with MersenneTwister
        m1 = fit(MLKR(; init=:random, max_iter=40, rng=MersenneTwister(77)), X, y)
        m2 = fit(MLKR(; init=:random, max_iter=40, rng=MersenneTwister(77)), X, y)
        @test components(m1) == components(m2)
        @test mahalanobis_matrix(m1) == mahalanobis_matrix(m2)
        @test m1.objective == m2.objective

        # Custom L0 not mutated
        L0 = 0.3 .* randn(rng, 2, 4)
        L0_copy = copy(L0)
        m_custom = fit(MLKR(; init=L0, max_iter=40), X, y)
        @test L0 == L0_copy
        @test size(components(m_custom)) == (2, 4)
        check_mlkr_invariants(m_custom, X, 2)

        # Constant target y: zero loss and immediate convergence
        y_const = fill(42.0, 20)
        m_const = fit(MLKR(; init=:identity, max_iter=50), X, y_const)
        @test m_const.converged
        @test m_const.objective == 0.0
        @test m_const.n_iter == 0
        check_mlkr_invariants(m_const, X, 4)

        # Duplicate points
        X_dup = copy(X)
        X_dup[:, 2] .= X_dup[:, 1]
        X_dup[:, 5] .= X_dup[:, 4]
        m_dup = fit(MLKR(; max_iter=40), X_dup, y)
        check_mlkr_invariants(m_dup, X_dup, 4)

        # Minimal n = 2
        X_two = randn(rng, 3, 2)
        y_two = [1.0, 4.0]
        m_two = fit(MLKR(; max_iter=20), X_two, y_two)
        @test isapprox(m_two.objective, 18.0; rtol=1e-12)
        check_mlkr_invariants(m_two, X_two, 3)

        # High-dimensional regime d > n
        X_hd = randn(rng, 14, 10)
        y_hd = randn(rng, 10)
        m_hd = fit(MLKR(; n_components=3, init=:auto, max_iter=30), X_hd, y_hd)
        check_mlkr_invariants(m_hd, X_hd, 3)

        # Integer input promotes cleanly to Float64
        X_int = rand(rng, -5:5, 3, 14)
        y_int = rand(rng, 1:10, 14)
        m_int = @inferred fit(MLKR(; max_iter=25), X_int, y_int)
        @test m_int isa MLKRModel{Float64}

        # Validation errors (including init = :lda rejected!)
        @test_throws ArgumentError MLKR(; init=:lda)
        @test_throws ArgumentError MLKR(; init=:unknown)
        @test_throws ArgumentError MLKR(; n_components=0)
        @test_throws ArgumentError MLKR(; max_iter=0)
        @test_throws ArgumentError MLKR(; tol=-1e-5)
        @test_throws DimensionMismatch MLKR(; n_components=3, init=ones(2, 4))
        @test_throws ArgumentError fit(MLKR(; n_components=5), X, y) # n_components > d
        @test_throws ArgumentError fit(MLKR(), randn(rng, 3, 1), [1.0])
        @test_throws DimensionMismatch fit(MLKR(), X, y[1:end-1])
        X_nan = copy(X); X_nan[1, 1] = NaN
        @test_throws ArgumentError fit(MLKR(), X_nan, y)
        y_inf = copy(y); y_inf[1] = Inf
        @test_throws ArgumentError fit(MLKR(), X, y_inf)
    end
end
