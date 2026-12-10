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

    @testset "ITML strict differential parity against metric_learn.ITML" begin
        function assert_itml_parity(
            X_jl::Matrix{Float64},
            X_test_jl::Matrix{Float64},
            pairs_jl::Vector{Tuple{Int, Int}},
            y_pairs_jl::Vector{Int},
            bounds::Tuple{Float64, Float64},
            gamma::Float64,
            prior_jl,
            prior_py;
            max_iter::Int=5000,
            tol::Float64=1e-12,
            rtol_M::Float64=1e-10,
            atol_M::Float64=1e-10,
            rtol_D::Float64=1e-10,
            atol_D::Float64=1e-10,
        )
            X_py = np.ascontiguousarray(permutedims(X_jl))
            X_test_py = np.ascontiguousarray(permutedims(X_test_jl))

            # Build 0-based index array of shape (m, 2) for metric_learn.ITML with preprocessor=X_py
            m = length(pairs_jl)
            pairs_py = np.empty((m, 2), dtype=np.int64)
            for k in 1:m
                pairs_py[k - 1, 0] = pairs_jl[k][1] - 1
                pairs_py[k - 1, 1] = pairs_jl[k][2] - 1
            end
            y_pairs_py = np.asarray(y_pairs_jl, dtype=np.int64)

            learner_jl = ITML(;
                gamma=gamma,
                max_iter=max_iter,
                convergence_threshold=tol,
                bounds=bounds,
                prior=prior_jl,
            )
            model_jl = fit(learner_jl, X_jl, pairs_jl, y_pairs_jl)

            model_py = ml.ITML(;
                gamma=gamma,
                max_iter=max_iter,
                tol=tol,
                prior=prior_py,
                preprocessor=X_py,
            )
            model_py.fit(pairs_py, y_pairs_py; bounds=collect(bounds))

            M_jl = Matrix(mahalanobis_matrix(model_jl))
            M_py = pyconvert(Matrix{Float64}, model_py.get_mahalanobis_matrix())
            @test size(M_jl) == size(M_py)
            @test isapprox(M_jl, M_py; rtol=rtol_M, atol=atol_M)

            D_jl = pairwise_distance(model_jl, X_jl)
            Z_py = model_py.transform(X_py)
            D_py = pyconvert(Matrix{Float64}, scipy_dist.cdist(Z_py, Z_py, metric="euclidean"))
            @test isapprox(D_jl, D_py; rtol=rtol_D, atol=atol_D)

            D_test_jl = pairwise_distance(model_jl, X_test_jl)
            Z_test_py = model_py.transform(X_test_py)
            D_test_py = pyconvert(
                Matrix{Float64},
                scipy_dist.cdist(Z_test_py, Z_test_py, metric="euclidean"),
            )
            @test isapprox(D_test_jl, D_test_py; rtol=rtol_D, atol=atol_D)

            D_cross_jl = pairwise_distance(model_jl, X_jl, X_test_jl)
            D_cross_py = pyconvert(
                Matrix{Float64},
                scipy_dist.cdist(Z_py, Z_test_py, metric="euclidean"),
            )
            @test isapprox(D_cross_jl, D_cross_py; rtol=rtol_D, atol=atol_D)
        end

        itml_rng = MersenneTwister(4242)
        d, n = 5, 40
        y = vcat(fill(1, 20), fill(2, 20))
        X = hcat(
            randn(itml_rng, d, 20) .+ [2.0, -1.0, 0.0, 0.0, 0.0],
            randn(itml_rng, d, 20) .+ [-2.0, 1.0, 0.0, 0.0, 0.0],
        )
        X_test = randn(itml_rng, d, 10)
        c = generate_pair_constraints(y; num_constraints=40, rng=MersenneTwister(4243))
        pairs = [(c.first[k], c.second[k]) for k in 1:length(c)]
        y_pairs = Int.(c.labels)

        @testset "Identity prior (gamma = 1.0)" begin
            assert_itml_parity(X, X_test, pairs, y_pairs, (2.0, 12.0), 1.0, :identity, "identity")
        end

        @testset "Identity prior (gamma = 0.25 and gamma = 5.0)" begin
            assert_itml_parity(X, X_test, pairs, y_pairs, (2.0, 12.0), 0.25, :identity, "identity")
            assert_itml_parity(X, X_test, pairs, y_pairs, (2.0, 12.0), 5.0, :identity, "identity")
        end

        @testset "Custom SPD prior M0" begin
            G = randn(itml_rng, d, d)
            M0 = Matrix(symmetrize!(G' * G + 2.0 * I))
            M0_py = np.ascontiguousarray(M0)
            assert_itml_parity(X, X_test, pairs, y_pairs, (5.0, 40.0), 1.0, M0, M0_py)
        end

        @testset "Covariance prior" begin
            # Note: metric_learn.ITML computes prior='covariance' from the points appearing in pairs
            # when preprocessor is used, or from X; pass exact covariance M0 = mahalanobis_matrix(fit(Covariance(), X))
            # and also compare prior=:covariance when all points appear in pairs.
            M_cov_jl = Matrix(mahalanobis_matrix(fit(Covariance(), X)))
            assert_itml_parity(
                X, X_test, pairs, y_pairs, (1.5, 8.0), 1.0, :covariance, np.ascontiguousarray(M_cov_jl),
            )
        end
    end

    @testset "ITML supervised functional comparison against metric_learn.ITML_Supervised" begin
        sup_rng = MersenneTwister(9090)
        n_per = 30
        n = 3 * n_per
        y_train = vcat(fill(1, n_per), fill(2, n_per), fill(3, n_per))
        y_test = vcat(fill(1, 15), fill(2, 15), fill(3, 15))

        function make_clustered(rng, y)
            m = length(y)
            X = zeros(Float64, 6, m)
            centers = [(-3.5, -2.0), (3.5, -2.0), (0.0, 3.5)]
            for j in 1:m
                cx, cy = centers[y[j]]
                X[1, j] = cx + 0.5 * randn(rng)
                X[2, j] = cy + 0.5 * randn(rng)
                for i in 3:6
                    X[i, j] = 6.0 * randn(rng)
                end
            end
            return X
        end

        X_train = make_clustered(sup_rng, y_train)
        X_test = make_clustered(sup_rng, y_test)

        # Fit Julia supervised ITML and Python ITML_Supervised
        model_jl = fit(
            ITML(; gamma=1.0, num_constraints=180, rng=MersenneTwister(1234)),
            X_train,
            y_train,
        )
        X_train_py = np.ascontiguousarray(permutedims(X_train))
        X_test_py = np.ascontiguousarray(permutedims(X_test))
        y_train_py = np.asarray(y_train, dtype=np.int64)

        model_py = ml.ITML_Supervised(; gamma=1.0, n_constraints=180, random_state=1234)
        model_py.fit(X_train_py, y_train_py)

        # Evaluate 1-NN classification accuracy on held-out test set
        function knn1_accuracy(D_cross::Matrix{Float64}, y_tr::Vector{Int}, y_te::Vector{Int})
            correct = 0
            for j in eachindex(y_te)
                _, best_i = findmin(@view D_cross[:, j])
                correct += (y_tr[best_i] == y_te[j])
            end
            return correct / length(y_te)
        end

        D_euc = pyconvert(
            Matrix{Float64},
            scipy_dist.cdist(X_train_py, X_test_py, metric="euclidean"),
        )
        D_jl = pairwise_distance(model_jl, X_train, X_test)
        D_py = pyconvert(
            Matrix{Float64},
            scipy_dist.cdist(
                model_py.transform(X_train_py),
                model_py.transform(X_test_py),
                metric="euclidean",
            ),
        )

        acc_euc = knn1_accuracy(D_euc, y_train, y_test)
        acc_jl = knn1_accuracy(D_jl, y_train, y_test)
        acc_py = knn1_accuracy(D_py, y_train, y_test)

        # Both Julia ITML and Python ITML_Supervised must strongly outperform Euclidean 1-NN
        @test acc_jl >= 0.85
        @test acc_py >= 0.85
        @test acc_jl > acc_euc
    end

    @testset "NCA differential parity against metric_learn.NCA" begin
        function eval_nca_obj(L::Matrix{Float64}, X::Matrix{Float64}, y::Vector{Int})
            Xc = MetricLearn._center_matrix(X, Float64)
            class_ids, _ = MetricLearn._encode_labels(y)
            ws = MetricLearn._NCAWorkspace(Xc, class_ids, size(L, 1))
            return -ws(1.0, nothing, L)
        end

        function assert_nca_parity(
            X_jl::Matrix{Float64},
            X_test_jl::Matrix{Float64},
            y_jl::Vector{Int},
            L0_jl::Matrix{Float64};
            max_iter::Int=500,
            tol::Float64=1e-9,
            check_matrix_parity::Bool=true,
            rtol_M::Float64=1e-4,
            atol_M::Float64=1e-4,
        )
            r, d = size(L0_jl)
            X_py = np.ascontiguousarray(permutedims(X_jl))
            X_test_py = np.ascontiguousarray(permutedims(X_test_jl))
            y_py = np.asarray(y_jl, dtype=np.int64)
            L0_py = np.ascontiguousarray(L0_jl)

            model_jl = fit(
                NCA(; n_components=r, init=L0_jl, max_iter=max_iter, tol=tol),
                X_jl,
                y_jl,
            )
            model_py = ml.NCA(; n_components=r, init=L0_py, max_iter=max_iter, tol=tol)
            model_py.fit(X_py, y_py)

            L_jl = components(model_jl)
            L_py = pyconvert(Matrix{Float64}, model_py.components_)
            @test size(L_jl) == size(L_py)

            # Compare NCA objective f(L) evaluated by the exact same formula on L_jl and L_py
            f_jl = eval_nca_obj(L_jl, X_jl, y_jl)
            f_py = eval_nca_obj(L_py, X_jl, y_jl)
            @test isapprox(model_jl.objective, f_jl; rtol=1e-12, atol=1e-12)
            # Julia objective must match Python (or exceed it if Optim finds a better basin)
            @test f_jl >= f_py - 1e-4

            if check_matrix_parity && isapprox(f_jl, f_py; rtol=1e-6, atol=1e-6)
                M_jl = Matrix(mahalanobis_matrix(model_jl))
                M_py = pyconvert(Matrix{Float64}, model_py.get_mahalanobis_matrix())
                @test isapprox(M_jl, M_py; rtol=rtol_M, atol=atol_M)

                D_jl = pairwise_distance(model_jl, X_test_jl)
                Z_test_py = model_py.transform(X_test_py)
                D_py = pyconvert(
                    Matrix{Float64},
                    scipy_dist.cdist(Z_test_py, Z_test_py, metric="euclidean"),
                )
                @test isapprox(D_jl, D_py; rtol=rtol_M, atol=atol_M)
            end
        end

        # 1. Strict finite-interior-optimum parity (where 0 < ‖L*‖ < ∞ is unique up to O(r))
        #    Two clusters + coincident opposite-label pairs create a smooth finite interior maximum,
        #    allowing direct verification of BOTH f(L) AND M = L' * L (invariant to orthogonal Q*L).
        fin_rng = MersenneTwister(42)
        X_base = hcat(
            randn(fin_rng, 3, 8) .* 0.6 .+ [-1.5, 0.0, 0.0],
            randn(fin_rng, 3, 8) .* 0.6 .+ [ 1.5, 0.0, 0.0],
        )
        y_base = vcat(fill(1, 8), fill(2, 8))
        X_fin = hcat(
            X_base,
            [-1.0, 0.2, 0.0], [-1.0, 0.2, 0.0],
            [ 1.0, -0.2, 0.0], [ 1.0, -0.2, 0.0],
        )
        y_fin = vcat(y_base, [1, 2, 1, 2])
        X_fin_test = randn(fin_rng, 3, 10)

        @testset "Finite interior optimum: full-rank (r = d) parity on f(L), M, and distances" begin
            L0_full = 0.3 .* Matrix{Float64}(I, 3, 3)
            assert_nca_parity(
                X_fin, X_fin_test, y_fin, L0_full;
                max_iter=500, tol=1e-10, check_matrix_parity=true, rtol_M=1e-4, atol_M=1e-4,
            )
        end

        @testset "Finite interior optimum: low-rank (n_components = 2) parity on f(L), M, and distances" begin
            L0_low = 0.3 .* [1.0 0.0 0.0; 0.0 1.0 0.0]
            assert_nca_parity(
                X_fin, X_fin_test, y_fin, L0_low;
                max_iter=500, tol=1e-10, check_matrix_parity=true, rtol_M=1e-4, atol_M=1e-4,
            )
        end

        # 2. Separable 3-class Gaussian problem: compare objective quality from identical init = L0
        nca_rng = MersenneTwister(7070)
        d, n_per = 4, 15
        n = 3 * n_per
        y = vcat(fill(1, n_per), fill(2, n_per), fill(3, n_per))
        centers = [
            -1.0  1.0  0.0;
            -0.6 -0.6  1.1;
             0.0  0.0  0.0;
             0.0  0.0  0.0
        ]
        X = Matrix{Float64}(undef, d, n)
        for j in 1:n
            c = y[j]
            for i in 1:d
                X[i, j] = centers[i, c] + (i <= 2 ? 0.9 : 1.5) * randn(nca_rng)
            end
        end
        X_test = randn(nca_rng, d, 10)

        @testset "Separable 3-class full-rank NCA objective parity" begin
            L0_full = 0.25 .* Matrix{Float64}(I, d, d)
            assert_nca_parity(
                X, X_test, y, L0_full;
                max_iter=500, tol=1e-9, check_matrix_parity=false,
            )
        end
    end

    @testset "LMNN differential parity against metric_learn.LMNN" begin
        function eval_lmnn_obj(
            L::Matrix{Float64},
            X::Matrix{Float64},
            y::Vector{Int},
            k::Int,
            μ::Float64,
        )
            Xc = MetricLearn._center_matrix(X, Float64)
            cids, nc = MetricLearn._encode_labels(y)
            targets = MetricLearn._find_target_neighbors(Xc, cids, nc, k)
            ws = MetricLearn._LMNNWorkspace(Xc, cids, targets, size(L, 1))
            val, _ = MetricLearn._lmnn_eval_active!(ws, L, μ, ws.tcount_a, ws.icount_a)
            return val
        end

        function assert_lmnn_parity(
            X_jl::Matrix{Float64},
            X_test_jl::Matrix{Float64},
            y_jl::Vector{Int},
            L0_jl::Matrix{Float64};
            n_neighbors::Int=3,
            regularization::Float64=0.5,
            learn_rate::Float64=1e-5,
            min_iter::Int=50,
            max_iter::Int=400,
            convergence_tol::Float64=1e-6,
            rtol_obj::Float64=1e-9,
            rtol_M::Float64=1e-8,
            atol_M::Float64=1e-8,
        )
            r, _ = size(L0_jl)
            X_py = np.ascontiguousarray(permutedims(X_jl))
            X_test_py = np.ascontiguousarray(permutedims(X_test_jl))
            y_py = np.asarray(y_jl, dtype=np.int64)
            L0_py = np.ascontiguousarray(L0_jl)

            model_jl = fit(
                LMNN(;
                    n_neighbors=n_neighbors,
                    n_components=r,
                    init=L0_jl,
                    min_iter=min_iter,
                    max_iter=max_iter,
                    learn_rate=learn_rate,
                    regularization=regularization,
                    convergence_tol=convergence_tol,
                ),
                X_jl,
                y_jl,
            )
            # Note: MetricLearn.LMNN follows Weinberger & Saul (JMLR 2009, Eq. 11):
            # (1 - μ) * pull + μ * push, whereas metric_learn.LMNN 0.7.0 uses
            # reg * pull + (1 - reg) * push (identical at 0.5, mapped by reg_py = 1 - μ).
            model_py = ml.LMNN(;
                n_neighbors=n_neighbors,
                n_components=r,
                init=L0_py,
                min_iter=min_iter,
                max_iter=max_iter,
                learn_rate=learn_rate,
                regularization=1.0 - regularization,
                convergence_tol=convergence_tol,
            )
            model_py.fit(X_py, y_py)

            L_jl = components(model_jl)
            L_py = pyconvert(Matrix{Float64}, model_py.components_)
            @test size(L_jl) == size(L_py)

            obj_jl = eval_lmnn_obj(L_jl, X_jl, y_jl, n_neighbors, regularization)
            obj_py = eval_lmnn_obj(L_py, X_jl, y_jl, n_neighbors, regularization)
            @test isapprox(model_jl.objective, obj_jl; rtol=1e-11, atol=1e-11)
            @test isapprox(obj_jl, obj_py; rtol=rtol_obj, atol=1e-9)

            M_jl = Matrix(mahalanobis_matrix(model_jl))
            M_py = pyconvert(Matrix{Float64}, model_py.get_mahalanobis_matrix())
            @test size(M_jl) == size(M_py)
            @test isapprox(M_jl, M_py; rtol=rtol_M, atol=atol_M)

            D_jl = pairwise_distance(model_jl, X_test_jl)
            Z_test_py = model_py.transform(X_test_py)
            D_py = pyconvert(
                Matrix{Float64},
                scipy_dist.cdist(Z_test_py, Z_test_py, metric="euclidean"),
            )
            @test isapprox(D_jl, D_py; rtol=rtol_M, atol=atol_M)
        end

        lmnn_rng = MersenneTwister(8080)
        d, n_per = 4, 15
        n = 3 * n_per
        y = vcat(fill(1, n_per), fill(2, n_per), fill(3, n_per))
        centers = [
            -1.2  1.2  0.0;
            -0.8 -0.8  1.4;
             0.0  0.0  0.0;
             0.0  0.0  0.0
        ]
        X = Matrix{Float64}(undef, d, n)
        for j in 1:n, i in 1:d
            X[i, j] = centers[i, y[j]] + (i <= 2 ? 0.8 : 1.5) * randn(lmnn_rng)
        end
        X_test = randn(lmnn_rng, d, 10)

        @testset "Full-rank LMNN (regularization = 0.5)" begin
            L0_full = 0.5 .* Matrix{Float64}(I, d, d)
            assert_lmnn_parity(X, X_test, y, L0_full; regularization=0.5)
        end

        @testset "Low-rank LMNN (n_components = 2, regularization = 0.5)" begin
            L0_low = 0.5 .* [1.0 0.0 0.0 0.0; 0.0 1.0 0.0 0.0]
            assert_lmnn_parity(X, X_test, y, L0_low; regularization=0.5)
        end

        @testset "Full-rank LMNN (regularization = 0.2 and 0.8)" begin
            L0_full = 0.5 .* Matrix{Float64}(I, d, d)
            assert_lmnn_parity(X, X_test, y, L0_full; regularization=0.2)
            assert_lmnn_parity(X, X_test, y, L0_full; regularization=0.8, max_iter=800)
        end
    end

    @testset "MLKR parity (same init = L0)" begin
        function eval_mlkr_loss(L::Matrix{Float64}, X::Matrix{Float64}, y::Vector{Float64})
            Xc = MetricLearn._center_matrix(X, Float64)
            yc = MetricLearn._center_vector(y, Float64)
            ws = MetricLearn._MLKRWorkspace(Xc, yc, size(L, 1))
            return ws(1.0, nothing, L)
        end

        function assert_mlkr_parity(
            X_jl::Matrix{Float64},
            X_test_jl::Matrix{Float64},
            y_jl::Vector{Float64},
            L0_jl::Matrix{Float64};
            max_iter::Int=1000,
            tol::Float64=1e-9,
            rtol_loss::Float64=1e-9,
            rtol_M::Float64=2e-5,
            atol_M::Float64=2e-5,
        )
            r, _ = size(L0_jl)
            X_py = np.ascontiguousarray(permutedims(X_jl))
            X_test_py = np.ascontiguousarray(permutedims(X_test_jl))
            y_py = np.asarray(y_jl, dtype=np.float64)
            L0_py = np.ascontiguousarray(L0_jl)

            model_jl = fit(
                MLKR(; n_components=r, init=L0_jl, max_iter=max_iter, tol=tol),
                X_jl,
                y_jl,
            )
            model_py = ml.MLKR(; n_components=r, init=L0_py, max_iter=max_iter, tol=tol)
            model_py.fit(X_py, y_py)

            L_jl = components(model_jl)
            L_py = pyconvert(Matrix{Float64}, model_py.components_)
            @test size(L_jl) == size(L_py)

            loss_jl = eval_mlkr_loss(L_jl, X_jl, y_jl)
            loss_py = eval_mlkr_loss(L_py, X_jl, y_jl)
            @test isapprox(model_jl.objective, loss_jl; rtol=1e-12, atol=1e-12)
            @test isapprox(loss_jl, loss_py; rtol=rtol_loss, atol=1e-9)

            M_jl = Matrix(mahalanobis_matrix(model_jl))
            M_py = pyconvert(Matrix{Float64}, model_py.get_mahalanobis_matrix())
            @test size(M_jl) == size(M_py)
            @test isapprox(M_jl, M_py; rtol=rtol_M, atol=atol_M)

            D_jl = pairwise_distance(model_jl, X_test_jl)
            Z_test_py = model_py.transform(X_test_py)
            D_py = pyconvert(
                Matrix{Float64},
                scipy_dist.cdist(Z_test_py, Z_test_py, metric="euclidean"),
            )
            @test isapprox(D_jl, D_py; rtol=rtol_M, atol=atol_M)
        end

        mlkr_rng = MersenneTwister(9093)
        d, n = 4, 80
        X = randn(mlkr_rng, d, n)
        y = vec(1.2 .* X[1, :] .+ 0.5 .* X[2, :] .+ 1.0 .* randn(mlkr_rng, n))
        X_test = randn(mlkr_rng, d, 12)

        @testset "Full-rank MLKR (r = d)" begin
            L0_full = 0.3 .* Matrix{Float64}(I, d, d)
            assert_mlkr_parity(X, X_test, y, L0_full)
        end

        @testset "Low-rank MLKR (n_components = 2)" begin
            L0_low = 0.3 .* [1.0 0.0 0.0 0.0; 0.0 1.0 0.0 0.0]
            assert_mlkr_parity(X, X_test, y, L0_low)
        end
    end

    @testset "LFDA functional parity & upstream-defect verification (metric_learn 0.7.0)" begin
        # Note: As documented in NOTES.md and src/algorithms/lfda.jl, black-box invariance
        # testing shows metric_learn.LFDA 0.7.0 violates sample-permutation invariance
        # (changing M by ~26%-38% on Iris under row permutation), clamps k to n_features - 1,
        # and shifts Sb by +2*Sw. MetricLearn.LFDA strictly implements Sugiyama (JMLR 2007)
        # (verified to 1e-12 in test_lfda.jl). Here we verify functional parity across all
        # 3 embedding types (full-rank and n_components = 2) and explicitly guard the
        # upstream invariance divergence.
        sk_datasets = pyimport("sklearn.datasets")
        iris = sk_datasets.load_iris()
        X_ir_py = pyconvert(Matrix{Float64}, iris["data"]) # (150, 4)
        y_ir = pyconvert(Vector{Int}, iris["target"]) .+ 1
        X_ir = Matrix(permutedims(X_ir_py)) # (4, 150)

        # Split deterministically into train (105) / test (45)
        perm_split = randperm(MersenneTwister(2025), 150)
        tr_idx = perm_split[1:105]
        te_idx = perm_split[106:150]
        X_tr, y_tr = X_ir[:, tr_idx], y_ir[tr_idx]
        X_te, y_te = X_ir[:, te_idx], y_ir[te_idx]
        X_tr_py = np.ascontiguousarray(permutedims(X_tr))
        X_te_py = np.ascontiguousarray(permutedims(X_te))
        y_tr_py = np.asarray(y_tr, dtype=np.int64)

        function knn1_acc_lfda(D_cross, y_train, y_test)
            ok = 0
            for j in eachindex(y_test)
                _, idx = findmin(@view D_cross[:, j])
                ok += (y_train[idx] == y_test[j])
            end
            return ok / length(y_test)
        end

        for (emb_sym, emb_str) in [
            (:weighted, "weighted"),
            (:orthonormalized, "orthonormalized"),
            (:plain, "plain"),
        ]
            for r in (2, 4)
                m_jl = fit(LFDA(; n_components=r, k=2, embedding_type=emb_sym), X_tr, y_tr)
                m_py = ml.LFDA(; n_components=r, k=2, embedding_type=emb_str)
                m_py.fit(X_tr_py, y_tr_py)

                L_jl = components(m_jl)
                L_py = pyconvert(Matrix{Float64}, m_py.components_)
                @test size(L_jl) == size(L_py) == (r, 4)
                @test all(isfinite, L_jl)

                if emb_sym === :orthonormalized
                    @test isapprox(L_jl * L_jl', Matrix{Float64}(I, r, r); rtol=1e-11, atol=1e-11)
                    @test isapprox(L_py * L_py', Matrix{Float64}(I, r, r); rtol=1e-11, atol=1e-11)
                end

                # Both Julia and Python achieve strong 1-NN accuracy on Iris
                D_jl = pairwise_distance(m_jl, X_tr, X_te)
                Z_tr_py = m_py.transform(X_tr_py)
                Z_te_py = m_py.transform(X_te_py)
                D_py = pyconvert(
                    Matrix{Float64},
                    scipy_dist.cdist(Z_tr_py, Z_te_py, metric="euclidean"),
                )
                acc_jl = knn1_acc_lfda(D_jl, y_tr, y_te)
                acc_py = knn1_acc_lfda(D_py, y_tr, y_te)
                @test acc_jl >= 0.90
                @test acc_py >= 0.85
                @test acc_jl >= acc_py - 0.05
            end
        end

        # Verify MetricLearn.LFDA is strictly sample-permutation invariant on Iris,
        # while confirming metric_learn.LFDA 0.7.0 exhibits the documented upstream defect.
        perm_ir = randperm(MersenneTwister(42), 150)
        for (emb_sym, emb_str) in [
            (:weighted, "weighted"),
            (:orthonormalized, "orthonormalized"),
            (:plain, "plain"),
        ]
            M_jl_1 = Matrix(mahalanobis_matrix(fit(LFDA(; n_components=2, k=2, embedding_type=emb_sym), X_ir, y_ir)))
            M_jl_2 = Matrix(mahalanobis_matrix(fit(LFDA(; n_components=2, k=2, embedding_type=emb_sym), X_ir[:, perm_ir], y_ir[perm_ir])))
            @test isapprox(M_jl_1, M_jl_2; rtol=1e-12, atol=1e-12)

            m_py_1 = ml.LFDA(; n_components=2, k=2, embedding_type=emb_str).fit(np.ascontiguousarray(X_ir_py), np.asarray(y_ir, dtype=np.int64))
            m_py_2 = ml.LFDA(; n_components=2, k=2, embedding_type=emb_str).fit(np.ascontiguousarray(X_ir_py[perm_ir, :]), np.asarray(y_ir[perm_ir], dtype=np.int64))
            M_py_1 = pyconvert(Matrix{Float64}, m_py_1.get_mahalanobis_matrix())
            M_py_2 = pyconvert(Matrix{Float64}, m_py_2.get_mahalanobis_matrix())
            # Upstream metric-learn 0.7.0 changes M by > 20% under row permutation:
            @test norm(M_py_1 - M_py_2) / norm(M_py_1) > 0.1
        end
    end
end
