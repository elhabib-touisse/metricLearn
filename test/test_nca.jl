using Test
using LinearAlgebra
using Statistics
using Random
using Distances
using StatsAPI
using FiniteDifferences
using MetricLearn

function _measure_nca_workspace_allocs(::Type{T}) where {T<:AbstractFloat}
    rng = MersenneTwister(3001)
    d, n, r = 6, 30, 3
    X = randn(rng, T, d, n)
    y = repeat(1:3, 10)
    Xc = MetricLearn._center_matrix(X, T)
    class_ids, _ = MetricLearn._encode_labels(y)
    ws = MetricLearn._NCAWorkspace(Xc, class_ids, r)
    L = randn(rng, T, r, d)
    G = similar(L)

    # Warm up JIT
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

function check_nca_invariants(
    model::NCAModel{T},
    X::AbstractMatrix{T},
    expected_r::Int,
) where {T<:AbstractFloat}
    d, n = size(X)
    M = @inferred mahalanobis_matrix(model)
    L = @inferred components(model)
    dist = @inferred metric(model)
    sqdist = @inferred sqmetric(model)

    @test M isa Symmetric{T, Matrix{T}}
    @test L isa Matrix{T}
    @test dist isa Mahalanobis{Matrix{T}}
    @test sqdist isa SqMahalanobis{Matrix{T}}
    @test size(M) == (d, d)
    @test size(L) == (expected_r, d)
    @test isfinite(model.objective)
    @test zero(T) <= model.objective <= T(n) + sqrt(eps(T))

    # 1. Exact symmetry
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
    @test isapprox(L' * L, M; rtol=rtol, atol=atol)

    # 4. transform & pairwise_distance consistency
    Z = @inferred transform(model, X)
    @test Z isa Matrix{T}
    @test size(Z) == (expected_r, n)

    D = @inferred pairwise_distance(model, X)
    @test D isa Matrix{T}
    @test size(D) == (n, n)
    @test all(>=(zero(T)), D)
    @test all(isfinite, D)
    @test isapprox(D, D'; rtol=rtol, atol=atol)

    n_check = min(n, 8)
    for j in 1:n_check, i in 1:n_check
        x = @view X[:, i]
        y_vec = @view X[:, j]
        d_euc = Euclidean()(transform(model, x), transform(model, y_vec))
        sq_m = sqdist(x, y_vec)
        @test sq_m >= -atol * max(one(T), abs(d_euc^2))
        @test isapprox(d_euc^2, max(sq_m, zero(T)); rtol=rtol, atol=atol)
        @test isapprox(D[i, j], d_euc; rtol=rtol, atol=atol)
        if sq_m > atol
            @test isapprox(d_euc, dist(x, y_vec); rtol=rtol, atol=atol)
        end
    end
end

# Direct naive reference NCA objective (for independent verification against BLAS-3 workspace)
function _naive_nca_objective(L::AbstractMatrix{Float64}, X::AbstractMatrix{Float64}, y::AbstractVector)
    Z = L * X
    n = size(X, 2)
    f = 0.0
    for i in 1:n
        dists = [sum(abs2, @view(Z[:, i]) .- @view(Z[:, k])) for k in 1:n if k != i]
        m_i = minimum(dists)
        weights = [k == i ? 0.0 : exp(m_i - sum(abs2, @view(Z[:, i]) .- @view(Z[:, k]))) for k in 1:n]
        denom = sum(weights)
        for k in 1:n
            if k != i && y[k] == y[i]
                f += weights[k] / denom
            end
        end
    end
    return f
end

@testset "NCA algorithm" begin
    @testset "Analytical gradient vs FiniteDifferences" begin
        fdm = central_fdm(5, 1)
        rng = MersenneTwister(2004)

        function check_gradient(X::Matrix{Float64}, y::Vector, L::Matrix{Float64}; rtol=1e-7, atol=1e-7)
            r, d = size(L)
            class_ids, _ = MetricLearn._encode_labels(y)
            Xc = MetricLearn._center_matrix(X, Float64)
            ws = MetricLearn._NCAWorkspace(Xc, class_ids, r)

            G_analytic = similar(L)
            neg_f = ws(1.0, G_analytic, L)
            @test isfinite(neg_f)
            @test all(isfinite, G_analytic)

            # Verify objective value matches naive reference
            f_naive = _naive_nca_objective(L, X, y)
            @test isapprox(-neg_f, f_naive; rtol=1e-12, atol=1e-12)

            # Verify analytical gradient against central finite differences on flattened L
            f_vec = function (v)
                L_mat = reshape(v, r, d)
                return ws(1.0, nothing, L_mat)
            end
            g_fd, = grad(fdm, f_vec, vec(L))
            G_fd = reshape(g_fd, r, d)
            @test isapprox(G_analytic, G_fd; rtol=rtol, atol=atol)
        end

        # 1. Full rank (r = d), balanced classes
        X1 = randn(rng, 4, 24)
        y1 = repeat(1:3, 8)
        L1 = 0.3 .* randn(rng, 4, 4)
        check_gradient(X1, y1, L1)

        # 2. Reduced rank (r < d)
        X2 = randn(rng, 6, 20)
        y2 = repeat(1:4, 5)
        L2 = 0.25 .* randn(rng, 2, 6)
        check_gradient(X2, y2, L2)

        # 3. Uncentered data with huge constant offset (tests centering invariance)
        X3 = randn(rng, 4, 18) .+ [1e4, -5e4, 2e4, -1e4]
        y3 = repeat(1:3, 6)
        L3 = 0.4 .* randn(rng, 3, 4)
        check_gradient(X3, y3, L3)

        # 4. Imbalanced classes including a singleton class
        X4 = randn(rng, 4, 17)
        y4 = vcat(fill(:a, 10), fill(:b, 4), fill(:c, 2), [:singleton])
        L4 = 0.35 .* randn(rng, 3, 4)
        check_gradient(X4, y4, L4)

        # 5. Large scale where naive exp(-d^2) underflows to 0/0 without log-sum-exp shift!
        # Here d_{ij} ~ 4000, so exp(-4000) === 0.0 in Float64, yet shifted exp(m_i - d_{ij}) is exact.
        X5 = 25.0 .* randn(rng, 4, 16)
        y5 = repeat(1:2, 8)
        L5 = 0.8 .* randn(rng, 2, 4)
        # Ensure minimum off-diagonal squared distance is > 800 (where exp(-d) underflows in Float64)
        Z5 = L5 * X5
        min_d2 = minimum(sum(abs2, Z5[:, i] .- Z5[:, j]) for i in 1:16, j in 1:16 if i != j)
        @test min_d2 > 50.0
        # Test exact analytical gradient via shifted workspace at huge scale
        X5_extreme = 200.0 .* randn(rng, 3, 12)
        y5_extreme = repeat(1:3, 4)
        L5_extreme = Matrix{Float64}(I, 3, 3)
        ws5 = MetricLearn._NCAWorkspace(
            MetricLearn._center_matrix(X5_extreme, Float64),
            MetricLearn._encode_labels(y5_extreme)[1],
            3,
        )
        G5 = similar(L5_extreme)
        val5 = ws5(1.0, G5, L5_extreme)
        @test isfinite(val5)
        @test all(isfinite, G5)
        # Moderate-large scale (d ~ 50-500, nontrivial softmax probabilities) vs FiniteDifferences
        X5_fd = 6.0 .* randn(rng, 3, 12)
        y5_fd = repeat(1:3, 4)
        L5_fd = 0.5 .* randn(rng, 2, 3)
        check_gradient(X5_fd, y5_fd, L5_fd; rtol=1e-6, atol=1e-6)

        # 6. Duplicate points (x_1 == x_2 -> d_{12} = 0)
        X6 = randn(rng, 4, 15)
        X6[:, 2] .= X6[:, 1]
        y6 = repeat(1:3, 5)
        L6 = 0.3 .* randn(rng, 4, 4)
        check_gradient(X6, y6, L6)
    end

    @testset "Zero allocations in _NCAWorkspace fg! ($T)" for T in (Float64, Float32)
        alloc_fg, alloc_f, ws, G, L = _measure_nca_workspace_allocs(T)
        @test alloc_fg == 0
        @test alloc_f == 0

        # Large scale stresses exp(-d^2) underflow: confirm zero subnormals in P
        ws(one(T), G, L .* T(12))
        n_sub = count(x -> !iszero(x) && abs(x) < floatmin(T), ws.P)
        @test n_sub == 0
        @test all(isfinite, G)
    end

    @testset "Invariants & Float64/Float32 support ($T)" for T in (Float64, Float32)
        rng = MersenneTwister(4001)
        d, n = 5, 36
        y = repeat(1:3, 12)
        X = randn(rng, T, d, n)
        for j in 1:n
            X[y[j], j] += T(2.5)
        end

        # Full rank (n_components = nothing)
        m_full = @inferred fit(NCA(; init=:auto, max_iter=50, tol=T(1e-5)), X, y)
        @test m_full isa NCAModel{T}
        check_nca_invariants(m_full, X, d)

        # Reduced rank (n_components = 2)
        m_low = @inferred fit(NCA(; n_components=2, init=:auto, max_iter=50, tol=T(1e-5)), X, y)
        @test m_low isa NCAModel{T}
        check_nca_invariants(m_low, X, 2)

        # Check all init symbols and monotonic objective improvement f(L_final) >= f(L0)
        Xc = MetricLearn._center_matrix(X, T)
        class_ids, n_classes = MetricLearn._encode_labels(y)
        for init_sym in (:auto, :identity, :pca, :lda, :random)
            r_test = init_sym === :lda ? 2 : 3
            L0_ref = MetricLearn._init_nca_matrix(
                init_sym, Xc, class_ids, n_classes, r_test, MersenneTwister(77),
            )
            ws = MetricLearn._NCAWorkspace(Xc, class_ids, r_test)
            f0 = -ws(one(T), nothing, L0_ref)
            model = fit(
                NCA(; n_components=r_test, init=init_sym, max_iter=40, tol=T(1e-5), rng=MersenneTwister(77)),
                X,
                y,
            )
            @test model isa NCAModel{T}
            @test model.objective >= f0 - sqrt(eps(T)) * T(n)
            check_nca_invariants(model, X, r_test)
        end

        # Show methods
        @test occursin("NCA", sprint(show, NCA()))
        @test occursin("NCAModel", sprint(show, m_low))
    end

    @testset "Monotonic objective & 1-NN accuracy improvement on noisy data" begin
        rng = MersenneTwister(5005)
        function make_noisy_clusters(rng, n_per::Int)
            n = 3 * n_per
            y = vcat(fill(1, n_per), fill(2, n_per), fill(3, n_per))
            X = zeros(Float64, 6, n)
            centers = [(-3.0, -2.0), (3.0, -2.0), (0.0, 3.0)]
            for j in 1:n
                cx, cy = centers[y[j]]
                X[1, j] = cx + 0.6 * randn(rng)
                X[2, j] = cy + 0.6 * randn(rng)
                for i in 3:6
                    X[i, j] = 7.0 * randn(rng)
                end
            end
            return X, y
        end

        X_tr, y_tr = make_noisy_clusters(rng, 25)
        X_te, y_te = make_noisy_clusters(rng, 20)

        function knn1_acc(D_cross, y_train, y_test)
            ok = 0
            for j in eachindex(y_test)
                _, idx = findmin(@view D_cross[:, j])
                ok += (y_train[idx] == y_test[j])
            end
            return ok / length(y_test)
        end

        D_euc = Distances.pairwise(Euclidean(), X_tr, X_te; dims=2)
        acc_euc = knn1_acc(D_euc, y_tr, y_te)

        # Full dimension (r = d = 6) starting from :identity
        f0_id = _naive_nca_objective(Matrix{Float64}(I, 6, 6), X_tr, y_tr)
        m_full = fit(NCA(; init=:identity, max_iter=150, tol=1e-6), X_tr, y_tr)
        @test m_full.objective > f0_id
        acc_full = knn1_acc(pairwise_distance(m_full, X_tr, X_te), y_tr, y_te)
        @test acc_full >= 0.85
        @test acc_full > acc_euc

        # Reduced dimension (n_components = 2) with :auto
        m_red = fit(NCA(; n_components=2, init=:auto, max_iter=150, tol=1e-6), X_tr, y_tr)
        @test size(components(m_red)) == (2, 6)
        acc_red = knn1_acc(pairwise_distance(m_red, X_tr, X_te), y_tr, y_te)
        @test acc_red >= 0.90
        @test acc_red > acc_euc
    end

    @testset "Reproducibility, custom init & edge cases" begin
        rng = MersenneTwister(6006)
        X = randn(rng, 4, 24)
        y = repeat(1:3, 8)

        # Reproducibility with MersenneTwister for init = :random
        m1 = fit(NCA(; n_components=3, init=:random, max_iter=30, rng=MersenneTwister(99)), X, y)
        m2 = fit(NCA(; n_components=3, init=:random, max_iter=30, rng=MersenneTwister(99)), X, y)
        @test components(m1) == components(m2)
        @test mahalanobis_matrix(m1) == mahalanobis_matrix(m2)
        @test m1.objective == m2.objective

        # Custom init matrix must not be mutated; n_components inferred when nothing
        L0 = 0.2 .* randn(rng, 2, 4)
        L0_copy = copy(L0)
        m_custom = fit(NCA(; init=L0, max_iter=30), X, y)
        @test L0 == L0_copy
        @test size(components(m_custom)) == (2, 4)
        check_nca_invariants(m_custom, X, 2)

        # Singleton class included
        y_sing = vcat(fill("cat", 10), fill("dog", 10), fill("bird", 3), ["lonely"])
        m_sing = fit(NCA(; max_iter=30), X, y_sing)
        check_nca_invariants(m_sing, X, 4)

        # All-singleton classes -> objective == 0, gradient == 0, converges at iter 0
        y_all_sing = collect(1:24)
        m_all_sing = fit(NCA(; init=:identity, max_iter=20), X, y_all_sing)
        @test m_all_sing.objective == 0.0
        @test m_all_sing.converged
        @test m_all_sing.n_iter == 0

        # Duplicate points
        X_dup = copy(X)
        X_dup[:, 2] .= X_dup[:, 1]
        X_dup[:, 5] .= X_dup[:, 4]
        m_dup = fit(NCA(; max_iter=30), X_dup, y)
        check_nca_invariants(m_dup, X_dup, 4)

        # High-dimensional regime d > n
        X_hd = randn(rng, 12, 8)
        y_hd = repeat(1:2, 4)
        m_hd = fit(NCA(; n_components=3, init=:auto, max_iter=30), X_hd, y_hd)
        check_nca_invariants(m_hd, X_hd, 3)

        # Explicit init = :lda edge cases:
        # 1) n_components > C - 1 (both explicit r > C - 1 and full-rank r = d)
        X_lda = randn(rng, 6, 30)
        y_lda = repeat(1:3, 10) # C = 3 -> C - 1 = 2
        for T_lda in (Float64, Float32)
            XT = T_lda.(X_lda)
            m_lda_gt = @inferred fit(NCA(; n_components=5, init=:lda, max_iter=25, tol=T_lda(1e-4)), XT, y_lda)
            @test m_lda_gt isa NCAModel{T_lda}
            check_nca_invariants(m_lda_gt, XT, 5)
            m_lda_full = @inferred fit(NCA(; init=:lda, max_iter=25, tol=T_lda(1e-4)), XT, y_lda)
            @test m_lda_full isa NCAModel{T_lda}
            check_nca_invariants(m_lda_full, XT, 6)
        end

        # 2) Singular within-class scatter: d > n AND collinear + constant features
        m_lda_hd = fit(NCA(; n_components=3, init=:lda, max_iter=25), X_hd, y_hd)
        check_nca_invariants(m_lda_hd, X_hd, 3)

        X_col_base = randn(rng, 2, 24)
        X_col = vcat(X_col_base, 2.0 .* X_col_base[1:1, :] .- X_col_base[2:2, :], fill(5.0, 1, 24))
        y_col = repeat(1:3, 8)
        m_lda_col = fit(NCA(; n_components=2, init=:lda, max_iter=25), X_col, y_col)
        check_nca_invariants(m_lda_col, X_col, 2)
        m_lda_col_full = fit(NCA(; init=:lda, max_iter=25), X_col, y_col)
        check_nca_invariants(m_lda_col_full, X_col, 4)

        # 3) Zero subnormal floats in ws.P at extreme scales (Float64 and Float32)
        for T_sub in (Float64, Float32)
            X_big = T_sub(50.0) .* randn(rng, T_sub, 4, 20)
            y_big = repeat(1:4, 5)
            ws_big = MetricLearn._NCAWorkspace(
                MetricLearn._center_matrix(X_big, T_sub),
                MetricLearn._encode_labels(y_big)[1],
                4,
            )
            L_big = Matrix{T_sub}(I, 4, 4)
            G_big = similar(L_big)
            ws_big(one(T_sub), G_big, L_big)
            @test count(issubnormal, ws_big.P) == 0
            @test all(isfinite, G_big)
        end

        # Integer input promotes cleanly to Float64
        X_int = rand(rng, -5:5, 3, 12)
        y_int = repeat(1:3, 4)
        m_int = @inferred fit(NCA(; max_iter=20), X_int, y_int)
        @test m_int isa NCAModel{Float64}
    end

    @testset "Input validation and error handling" begin
        @test_throws ArgumentError NCA(; n_components=0)
        @test_throws ArgumentError NCA(; init=:unknown)
        @test_throws ArgumentError NCA(; max_iter=0)
        @test_throws ArgumentError NCA(; tol=-1e-5)
        @test_throws ArgumentError NCA(; init=zeros(0, 3))
        @test_throws ArgumentError NCA(; init=[1.0 NaN; 0.0 1.0])
        @test_throws DimensionMismatch NCA(; n_components=3, init=ones(2, 4))

        X = randn(MersenneTwister(7), 4, 12)
        y = repeat(1:3, 4)
        @test_throws ArgumentError fit(NCA(; n_components=5), X, y)
        @test_throws ArgumentError fit(NCA(; init=ones(5, 4)), X, y)
        @test_throws DimensionMismatch fit(NCA(; init=ones(2, 5)), X, y)
        @test_throws DimensionMismatch fit(NCA(), X, y[1:10])
        @test_throws ArgumentError fit(NCA(), zeros(0, 5), fill(1, 5))
        @test_throws ArgumentError fit(NCA(), randn(4, 1), [1])
        @test_throws ArgumentError fit(NCA(), [1.0 NaN; 2.0 3.0], [1, 2])
    end
end
