using Test
using LinearAlgebra
using Statistics
using Random
using Distances
using StatsAPI
using FiniteDifferences
using MetricLearn

function _measure_lmnn_kernel_allocs(::Type{T}) where {T<:AbstractFloat}
    rng = MersenneTwister(4009)
    d, n, r, k = 5, 30, 3, 3
    X = randn(rng, T, d, n)
    y = repeat(1:3, 10)
    class_ids, n_classes = MetricLearn._encode_labels(y)
    Xc = MetricLearn._center_matrix(X, T)
    targets = MetricLearn._find_target_neighbors(Xc, class_ids, n_classes, k)
    ws = MetricLearn._LMNNWorkspace(Xc, class_ids, targets, r)
    L = randn(rng, T, r, d)
    μ = T(0.5)

    # Warm up JIT
    MetricLearn._lmnn_eval_active!(ws, L, μ, ws.tcount_a, ws.icount_a)
    MetricLearn._lmnn_recompute_GM!(ws, μ, ws.tcount_a, ws.icount_a)
    MetricLearn._lmnn_eval_active!(ws, L .* T(1.05), μ, ws.tcount_b, ws.icount_b)
    MetricLearn._lmnn_update_GM_incremental!(
        ws, μ, ws.tcount_a, ws.tcount_b, ws.icount_a, ws.icount_b,
    )

    a_eval = @allocated begin
        MetricLearn._lmnn_eval_active!(ws, L, μ, ws.tcount_a, ws.icount_a)
        nothing
    end
    a_recomp = @allocated begin
        MetricLearn._lmnn_recompute_GM!(ws, μ, ws.tcount_a, ws.icount_a)
        nothing
    end
    a_inc = @allocated begin
        MetricLearn._lmnn_update_GM_incremental!(
            ws, μ, ws.tcount_a, ws.tcount_b, ws.icount_a, ws.icount_b,
        )
        nothing
    end
    return a_eval, a_recomp, a_inc
end

function check_lmnn_invariants(
    model::LMNNModel{T},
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
    @test model.objective >= -sqrt(eps(T))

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

# Independent naive reference LMNN objective for verification
function _naive_lmnn_objective(
    L::AbstractMatrix{Float64},
    X::AbstractMatrix{Float64},
    y::AbstractVector,
    targets::Matrix{Int},
    μ::Float64,
)
    Z = L * X
    k, n = size(targets)
    pull = 0.0
    push = 0.0
    min_abs_margin = Inf
    for i in 1:n
        for t in 1:k
            j = targets[t, i]
            dij = sum(abs2, @view(Z[:, i]) .- @view(Z[:, j]))
            pull += dij
            for l in 1:n
                y[l] == y[i] && continue
                dil = sum(abs2, @view(Z[:, i]) .- @view(Z[:, l]))
                margin = 1.0 + dij - dil
                min_abs_margin = min(min_abs_margin, abs(margin))
                if margin > 0.0
                    push += margin
                end
            end
        end
    end
    return (1.0 - μ) * pull + μ * push, min_abs_margin
end

@testset "LMNN algorithm" begin
    @testset "Analytical gradient (2 * L * G_M) vs FiniteDifferences" begin
        fdm = central_fdm(5, 1)
        rng = MersenneTwister(2009)

        function check_lmnn_gradient(
            X::Matrix{Float64},
            y::Vector{Int},
            L::Matrix{Float64},
            k::Int,
            μ::Float64,
        )
            r, d = size(L)
            class_ids, n_classes = MetricLearn._encode_labels(y)
            Xc = MetricLearn._center_matrix(X, Float64)
            targets = MetricLearn._find_target_neighbors(Xc, class_ids, n_classes, k)
            ws = MetricLearn._LMNNWorkspace(Xc, class_ids, targets, r)

            obj_ref, min_margin = _naive_lmnn_objective(L, X, y, targets, μ)
            # Ensure L is strictly away from hinge non-differentiability kinks
            @test min_margin > 1e-4

            obj_ws, n_active = MetricLearn._lmnn_eval_active!(ws, L, μ, ws.tcount_a, ws.icount_a)
            @test n_active > 0
            @test isapprox(obj_ws, obj_ref; rtol=1e-11, atol=1e-11)

            MetricLearn._lmnn_recompute_GM!(ws, μ, ws.tcount_a, ws.icount_a)
            G_analytic = 2.0 .* (L * ws.GM)

            f_vec = function (v)
                L_mat = reshape(v, r, d)
                val, _ = MetricLearn._lmnn_eval_active!(ws, L_mat, μ, ws.tcount_b, ws.icount_b)
                return val
            end
            g_fd, = grad(fdm, f_vec, vec(L))
            G_fd = reshape(g_fd, r, d)
            @test isapprox(G_analytic, G_fd; rtol=1e-6, atol=1e-6)
        end

        # 1. Full rank (r = d), μ = 0.5
        X1 = randn(rng, 4, 24)
        y1 = repeat(1:3, 8)
        L1 = 0.4 .* randn(rng, 4, 4)
        check_lmnn_gradient(X1, y1, L1, 3, 0.5)

        # 2. Reduced rank (r < d), μ = 0.2 and μ = 0.8
        X2 = randn(rng, 6, 24)
        y2 = repeat(1:3, 8)
        L2 = 0.35 .* randn(rng, 2, 6)
        check_lmnn_gradient(X2, y2, L2, 2, 0.2)
        check_lmnn_gradient(X2, y2, L2, 2, 0.8)

        # 3. Uncentered data with large constant offset
        X3 = randn(rng, 4, 20) .+ [1e4, -3e4, 2e4, -5e4]
        y3 = repeat(1:2, 10)
        L3 = 0.3 .* randn(rng, 3, 4)
        check_lmnn_gradient(X3, y3, L3, 3, 0.5)
    end

    @testset "Incremental G_M exact coherence vs full recomputation ($T)" for T in (Float64, Float32)
        rng = MersenneTwister(3009)
        d, n, r, k = 5, 36, 3, 3
        X = randn(rng, T, d, n)
        y = repeat(1:3, 12)
        for j in 1:n
            X[y[j], j] += T(1.0)
        end

        class_ids, n_classes = MetricLearn._encode_labels(y)
        Xc = MetricLearn._center_matrix(X, T)
        targets = MetricLearn._find_target_neighbors(Xc, class_ids, n_classes, k)
        ws = MetricLearn._LMNNWorkspace(Xc, class_ids, targets, r)
        L = MetricLearn._init_linear_matrix(:pca, Xc, class_ids, n_classes, r, rng)
        μ = T(0.5)

        # Initialize active set & GM
        MetricLearn._lmnn_eval_active!(ws, L, μ, ws.tcount_a, ws.icount_a)
        MetricLearn._lmnn_recompute_GM!(ws, μ, ws.tcount_a, ws.icount_a)
        prev_tc, cur_tc = ws.tcount_a, ws.tcount_b
        prev_ic, cur_ic = ws.icount_a, ws.icount_b

        total_updates = 0
        η = T(1e-4)
        for _ in 1:25
            mul!(ws.GL, L, ws.GM, T(2), zero(T))
            L .-= η .* ws.GL
            MetricLearn._lmnn_eval_active!(ws, L, μ, cur_tc, cur_ic)
            total_updates += MetricLearn._lmnn_update_GM_incremental!(
                ws, μ, prev_tc, cur_tc, prev_ic, cur_ic,
            )
            prev_tc, cur_tc = cur_tc, prev_tc
            prev_ic, cur_ic = cur_ic, prev_ic
        end

        # Verify actual triplet additions/removals occurred during incremental updates
        @test total_updates > 0
        GM_incremental = copy(ws.GM)

        # Full recompute from scratch must match incremental GM exactly
        MetricLearn._lmnn_recompute_GM!(ws, μ, prev_tc, prev_ic)
        GM_full = copy(ws.GM)

        rtol = T === Float64 ? 1e-11 : 1f-4
        atol = T === Float64 ? 1e-11 : 1f-4
        @test GM_incremental == GM_incremental'
        @test isapprox(GM_incremental, GM_full; rtol=rtol, atol=atol)
    end

    @testset "Zero allocations in hot-loop kernels ($T)" for T in (Float64, Float32)
        a_eval, a_recomp, a_inc = _measure_lmnn_kernel_allocs(T)
        @test a_eval == 0
        @test a_recomp == 0
        @test a_inc == 0
    end

    @testset "Invariants & Float64/Float32 support ($T)" for T in (Float64, Float32)
        rng = MersenneTwister(5009)
        d, n = 5, 36
        y = repeat(1:3, 12)
        X = randn(rng, T, d, n)
        for j in 1:n
            X[y[j], j] += T(2.0)
        end

        # Full rank & reduced rank
        m_full = @inferred fit(
            LMNN(; n_neighbors=3, init=:auto, max_iter=150, learn_rate=T(1e-5)),
            X,
            y,
        )
        @test m_full isa LMNNModel{T}
        check_lmnn_invariants(m_full, X, d)

        m_low = @inferred fit(
            LMNN(; n_neighbors=3, n_components=2, init=:auto, max_iter=150, learn_rate=T(1e-5)),
            X,
            y,
        )
        @test m_low isa LMNNModel{T}
        check_lmnn_invariants(m_low, X, 2)

        # Objective decreases monotonically across all init modes
        Xc = MetricLearn._center_matrix(X, T)
        class_ids, n_classes = MetricLearn._encode_labels(y)
        targets = MetricLearn._find_target_neighbors(Xc, class_ids, n_classes, 3)
        for init_sym in (:auto, :identity, :pca, :lda, :random)
            r_test = init_sym === :lda ? 2 : 3
            L0 = MetricLearn._init_linear_matrix(
                init_sym, Xc, class_ids, n_classes, r_test, MersenneTwister(88),
            )
            ws0 = MetricLearn._LMNNWorkspace(Xc, class_ids, targets, r_test)
            obj0, _ = MetricLearn._lmnn_eval_active!(ws0, L0, T(0.5), ws0.tcount_a, ws0.icount_a)
            m = fit(
                LMNN(;
                    n_neighbors=3,
                    n_components=r_test,
                    init=init_sym,
                    max_iter=120,
                    learn_rate=T(1e-5),
                    rng=MersenneTwister(88),
                ),
                X,
                y,
            )
            @test m isa LMNNModel{T}
            @test m.objective <= obj0 + sqrt(eps(T)) * max(one(T), obj0)
            check_lmnn_invariants(m, X, r_test)
        end

        @test occursin("LMNN", sprint(show, LMNN()))
        @test occursin("LMNNModel", sprint(show, m_low))
    end

    @testset "Multimodal data: objective decrease & 1-NN accuracy improvement" begin
        rng = MersenneTwister(6009)
        # Multimodal layout in dims 3:4 (each of 2 classes has 2 widely separated
        # sub-clusters along x, separated from the opposite class along y) + 6
        # high-variance noise features in dims 1, 2, 5:8.
        # Placing the signal in dims 3:4 ensures low-rank initialization cannot
        # accidentally inherit the signal subspace via leading rows of I.
        # Global unimodal methods (ITML) struggle because same-class pairs span
        # opposite modes, whereas LMNN only pulls local k-nearest target neighbors.
        function make_multimodal(rng, n_per_mode::Int)
            modes = [
                (1, (-10.0, -0.8)),
                (1, ( 10.0,  0.8)),
                (2, (-10.0,  0.8)),
                (2, ( 10.0, -0.8)),
            ]
            d = 8
            n = length(modes) * n_per_mode
            X = zeros(Float64, d, n)
            y = Vector{Int}(undef, n)
            col = 0
            for (lbl, (cx, cy)) in modes
                for _ in 1:n_per_mode
                    col += 1
                    y[col] = lbl
                    for q in 1:d
                        X[q, col] = 3.0 * randn(rng)
                    end
                    X[3, col] = cx + 0.2 * randn(rng)
                    X[4, col] = cy + 0.2 * randn(rng)
                end
            end
            return X, y
        end

        X_tr, y_tr = make_multimodal(rng, 25)
        X_te, y_te = make_multimodal(rng, 25)

        function knn1_acc(D_cross, y_train, y_test)
            ok = 0
            for j in eachindex(y_test)
                _, idx = findmin(@view D_cross[:, j])
                ok += (y_train[idx] == y_test[j])
            end
            return ok / length(y_test)
        end

        acc_euc = knn1_acc(Distances.pairwise(Euclidean(), X_tr, X_te; dims=2), y_tr, y_te)
        m_itml = fit(ITML(; gamma=1.0, max_iter=200, rng=MersenneTwister(42)), X_tr, y_tr)
        acc_itml = knn1_acc(pairwise_distance(m_itml, X_tr, X_te), y_tr, y_te)

        # Full rank starting from :identity
        Xc = MetricLearn._center_matrix(X_tr, Float64)
        cids, nc = MetricLearn._encode_labels(y_tr)
        targets = MetricLearn._find_target_neighbors(Xc, cids, nc, 3)
        obj0, _ = _naive_lmnn_objective(Matrix{Float64}(I, 8, 8), X_tr, y_tr, targets, 0.5)

        m_full = fit(
            LMNN(; n_neighbors=3, init=:identity, learn_rate=1e-5, max_iter=1000, convergence_tol=1e-4),
            X_tr,
            y_tr,
        )
        @test m_full.objective < obj0
        acc_full = knn1_acc(pairwise_distance(m_full, X_tr, X_te), y_tr, y_te)
        @test acc_full >= 0.95
        @test acc_full > acc_euc + 0.3
        @test acc_full > acc_itml + 0.25

        # Low rank (n_components = 2) from random initialization
        m_low = fit(
            LMNN(;
                n_neighbors=3,
                n_components=2,
                init=:random,
                learn_rate=1e-5,
                max_iter=1000,
                convergence_tol=1e-4,
                rng=MersenneTwister(42),
            ),
            X_tr,
            y_tr,
        )
        @test size(components(m_low)) == (2, 8)
        acc_low = knn1_acc(pairwise_distance(m_low, X_tr, X_te), y_tr, y_te)
        @test acc_low >= 0.95
        @test acc_low > acc_euc + 0.3
        @test acc_low > acc_itml + 0.25
    end

    @testset "Reproducibility, edge cases & validation" begin
        rng = MersenneTwister(7009)
        X = randn(rng, 4, 24)
        y = repeat(1:3, 8)

        # Reproducibility with MersenneTwister
        m1 = fit(LMNN(; init=:random, max_iter=60, rng=MersenneTwister(123)), X, y)
        m2 = fit(LMNN(; init=:random, max_iter=60, rng=MersenneTwister(123)), X, y)
        @test components(m1) == components(m2)
        @test mahalanobis_matrix(m1) == mahalanobis_matrix(m2)
        @test m1.objective == m2.objective

        # Custom L0 not mutated
        L0 = 0.25 .* randn(rng, 2, 4)
        L0_copy = copy(L0)
        m_custom = fit(LMNN(; init=L0, max_iter=60), X, y)
        @test L0 == L0_copy
        @test size(components(m_custom)) == (2, 4)
        check_lmnn_invariants(m_custom, X, 2)

        # Zero active impostors from start (widely separated clusters + regularization = 1.0)
        X_far = hcat(
            randn(rng, 3, 10) .* 0.05 .+ [-10.0, 0.0, 0.0],
            randn(rng, 3, 10) .* 0.05 .+ [ 10.0, 0.0, 0.0],
        )
        y_far = vcat(fill(1, 10), fill(2, 10))
        m_zero_viol = fit(
            LMNN(; n_neighbors=3, init=:identity, regularization=1.0, max_iter=50),
            X_far,
            y_far,
        )
        @test m_zero_viol.converged
        @test m_zero_viol.n_iter == 1
        @test m_zero_viol.objective == 0.0
        @test components(m_zero_viol) == Matrix{Float64}(I, 3, 3)

        # Extreme regularization = 0.0 (pure pull) & 1.0 (pure push with active violations)
        Xc_ext = MetricLearn._center_matrix(X, Float64)
        cids_ext, nc_ext = MetricLearn._encode_labels(y)
        targets_ext = MetricLearn._find_target_neighbors(Xc_ext, cids_ext, nc_ext, 2)
        L0_ext = 0.5 .* Matrix{Float64}(I, 4, 4)

        # Pure pull (μ = 0.0): shrinks L monotonically toward 0
        obj0_pull, _ = _naive_lmnn_objective(L0_ext, X, y, targets_ext, 0.0)
        m_pull = fit(
            LMNN(;
                n_neighbors=2,
                init=L0_ext,
                regularization=0.0,
                learn_rate=1e-4,
                min_iter=20,
                max_iter=150,
                convergence_tol=1e-8,
            ),
            X,
            y,
        )
        @test m_pull.objective < obj0_pull
        @test norm(components(m_pull)) < norm(L0_ext)
        check_lmnn_invariants(m_pull, X, 4)

        # Pure push (μ = 1.0) with active violations from start (small L0 on separated clusters)
        L0_small = 0.01 .* Matrix{Float64}(I, 3, 3)
        Xc_far = MetricLearn._center_matrix(X_far, Float64)
        cids_far, nc_far = MetricLearn._encode_labels(y_far)
        targets_far = MetricLearn._find_target_neighbors(Xc_far, cids_far, nc_far, 3)
        obj0_push, n_act0 = _naive_lmnn_objective(L0_small, X_far, y_far, targets_far, 1.0)
        @test n_act0 > 0
        @test obj0_push > 0.0
        m_push = fit(
            LMNN(;
                n_neighbors=3,
                init=L0_small,
                regularization=1.0,
                learn_rate=1e-5,
                min_iter=10,
                max_iter=200,
                convergence_tol=1e-8,
            ),
            X_far,
            y_far,
        )
        @test m_push.objective < obj0_push
        @test m_push.objective <= 1e-6
        @test norm(components(m_push)) > norm(L0_small)
        check_lmnn_invariants(m_push, X_far, 3)

        # Finite-difference gradient check at μ = 0.0 and μ = 1.0
        fdm_ext = central_fdm(5, 1)
        ws_ext = MetricLearn._LMNNWorkspace(Xc_ext, cids_ext, targets_ext, 4)
        for μ_ext in (0.0, 1.0)
            MetricLearn._lmnn_eval_active!(ws_ext, L0_ext, μ_ext, ws_ext.tcount_a, ws_ext.icount_a)
            MetricLearn._lmnn_recompute_GM!(ws_ext, μ_ext, ws_ext.tcount_a, ws_ext.icount_a)
            G_ana = 2.0 .* (L0_ext * ws_ext.GM)
            G_num = reshape(
                FiniteDifferences.grad(
                    fdm_ext,
                    v -> first(_naive_lmnn_objective(reshape(v, 4, 4), X, y, targets_ext, μ_ext)),
                    vec(L0_ext),
                )[1],
                4,
                4,
            )
            @test isapprox(G_ana, G_num; rtol=1e-7, atol=1e-7)
        end

        # Duplicate points (both same-class and opposite-class)
        X_dup = copy(X)
        X_dup[:, 4] .= X_dup[:, 1] # same class
        X_dup[:, 2] .= X_dup[:, 1] # opposite class
        m_dup = fit(LMNN(; n_neighbors=2, max_iter=60), X_dup, y)
        check_lmnn_invariants(m_dup, X_dup, 4)

        # High-dimensional regime d > n
        X_hd = randn(rng, 14, 10)
        y_hd = repeat(["a", "b"], 5)
        m_hd = fit(LMNN(; n_neighbors=2, n_components=3, init=:auto, max_iter=60), X_hd, y_hd)
        check_lmnn_invariants(m_hd, X_hd, 3)

        # Integer input promotes cleanly to Float64
        X_int = rand(rng, -5:5, 3, 16)
        y_int = repeat(1:2, 8)
        m_int = @inferred fit(LMNN(; n_neighbors=2, max_iter=40), X_int, y_int)
        @test m_int isa LMNNModel{Float64}

        # Validation errors
        @test_throws ArgumentError LMNN(; n_neighbors=0)
        @test_throws ArgumentError LMNN(; n_components=0)
        @test_throws ArgumentError LMNN(; init=:unknown)
        @test_throws ArgumentError LMNN(; min_iter=-1)
        @test_throws ArgumentError LMNN(; max_iter=0)
        @test_throws ArgumentError LMNN(; learn_rate=0.0)
        @test_throws ArgumentError LMNN(; learn_rate=-1e-5)
        @test_throws ArgumentError LMNN(; regularization=-0.1)
        @test_throws ArgumentError LMNN(; regularization=1.1)
        @test_throws ArgumentError LMNN(; convergence_tol=-1e-3)
        @test_throws DimensionMismatch LMNN(; n_components=3, init=ones(2, 4))

        # Class with fewer than n_neighbors + 1 samples rejected
        @test_throws ArgumentError fit(LMNN(; n_neighbors=3), randn(rng, 4, 6), [1, 1, 1, 2, 2, 2])
        @test_throws ArgumentError fit(LMNN(; n_neighbors=2), randn(rng, 4, 5), [1, 1, 2, 2, 2])
        # Single class rejected
        @test_throws ArgumentError fit(LMNN(; n_neighbors=2), randn(rng, 4, 8), fill(1, 8))
        # n_components > d rejected
        @test_throws ArgumentError fit(LMNN(; n_components=5), X, y)
        @test_throws ArgumentError fit(LMNN(; init=ones(5, 4)), X, y)
        @test_throws DimensionMismatch fit(LMNN(; init=ones(2, 5)), X, y)
        @test_throws DimensionMismatch fit(LMNN(), X, y[1:20])
        @test_throws ArgumentError fit(LMNN(), zeros(0, 8), repeat(1:2, 4))
        @test_throws ArgumentError fit(LMNN(), [1.0 NaN 2.0 3.0; 2.0 3.0 4.0 5.0], [1, 1, 2, 2])
    end
end
