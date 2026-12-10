using Test
using Aqua
using JET
using LinearAlgebra
using Random
using MetricLearn

@testset "Code quality (Aqua.jl)" begin
    Aqua.test_all(MetricLearn)
end

@testset "Static analysis & type stability (JET.jl)" begin
    if pkgversion(JET) >= v"0.11"
        JET.test_package(MetricLearn; target_modules=(MetricLearn,))
    else
        JET.test_package(MetricLearn; target_defined_modules=true)
    end

    rng = MersenneTwister(99)
    for T in (Float64, Float32)
        X = randn(rng, T, 5, 25)
        Y = randn(rng, T, 5, 10)
        A = randn(rng, T, 5, 5)
        learner = Covariance()
        model = fit(learner, X)

        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) symmetrize(A)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) project_psd(A)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) components_from_metric(A)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(learner, X)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) components(model)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) mahalanobis_matrix(model)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) metric(model)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) sqmetric(model)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) transform(model, X)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) pairwise_distance(model, X)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) pairwise_distance(model, X, Y)))

        # ITML (weakly-supervised, supervised, constraints, and inner Bregman loop)
        y = repeat(1:5, 5)
        c = generate_pair_constraints(y; num_constraints=20, rng=MersenneTwister(101))
        pairs_vec = [(c.first[k], c.second[k]) for k in 1:length(c)]
        y_pairs = Int.(c.labels)

        itml_ws = ITML(; gamma=one(T), max_iter=50, bounds=(T(1.0), T(8.0)), rng=MersenneTwister(102))
        itml_sup = ITML(; gamma=one(T), max_iter=50, num_constraints=20, rng=MersenneTwister(103))

        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) generate_pair_constraints(y; num_constraints=20, rng=MersenneTwister(101))))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(itml_ws, X, pairs_vec, y_pairs)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(itml_ws, X, c)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(itml_sup, X, y)))

        M_work = Matrix{T}(I, 5, 5)
        M_sym = Symmetric(M_work, :U)
        λ_work = zeros(T, length(c))
        ξ_work = fill(one(T), length(c))
        v_work = Vector{T}(undef, 5)
        Mv_work = Vector{T}(undef, 5)
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._itml_bregman!(M_work, X, c, T(1.0), T(8.0), one(T), 50, T(1e-3))))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._itml_bregman_sweep!(M_work, M_sym, X, c.first, c.second, c.labels, λ_work, ξ_work, v_work, Mv_work, T(0.5), one(T))))

        # NCA (fit full-rank, low-rank, custom init, and fg! workspace)
        nca_full = NCA(; init=:auto, max_iter=10, tol=T(1e-4), rng=MersenneTwister(104))
        nca_low = NCA(; n_components=2, init=:auto, max_iter=10, tol=T(1e-4), rng=MersenneTwister(105))
        L0_nca = randn(rng, T, 2, 5)
        nca_custom = NCA(; init=L0_nca, max_iter=10, tol=T(1e-4))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(nca_full, X, y)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(nca_low, X, y)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(nca_custom, X, y)))

        Xc_nca = MetricLearn._center_matrix(X, T)
        cids_nca, _ = MetricLearn._encode_labels(y)
        ws_nca = MetricLearn._NCAWorkspace(Xc_nca, cids_nca, 2)
        G_nca = similar(L0_nca)
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) ws_nca(one(T), G_nca, L0_nca)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) ws_nca(one(T), nothing, L0_nca)))

        # LMNN (fit full-rank, low-rank, custom init, and internal kernels)
        y_lmnn = repeat(1:3, 10)
        X_lmnn = randn(rng, T, 5, 30)
        lmnn_full = LMNN(; n_neighbors=3, init=:auto, max_iter=10, learn_rate=T(1e-5), rng=MersenneTwister(106))
        lmnn_low = LMNN(; n_neighbors=3, n_components=2, init=:auto, max_iter=10, learn_rate=T(1e-5), rng=MersenneTwister(107))
        lmnn_custom = LMNN(; n_neighbors=3, init=L0_nca, max_iter=10, learn_rate=T(1e-5))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(lmnn_full, X_lmnn, y_lmnn)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(lmnn_low, X_lmnn, y_lmnn)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(lmnn_custom, X_lmnn, y_lmnn)))

        Xc_lmnn = MetricLearn._center_matrix(X_lmnn, T)
        cids_lmnn, nc_lmnn = MetricLearn._encode_labels(y_lmnn)
        targets_lmnn = MetricLearn._find_target_neighbors(Xc_lmnn, cids_lmnn, nc_lmnn, 3)
        ws_lmnn = MetricLearn._LMNNWorkspace(Xc_lmnn, cids_lmnn, targets_lmnn, 2)
        L_lmnn = copy(L0_nca)
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lmnn_eval_active!(ws_lmnn, L_lmnn, T(0.5), ws_lmnn.tcount_a, ws_lmnn.icount_a)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lmnn_recompute_GM!(ws_lmnn, T(0.5), ws_lmnn.tcount_a, ws_lmnn.icount_a)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lmnn_update_GM_incremental!(ws_lmnn, T(0.5), ws_lmnn.tcount_a, ws_lmnn.tcount_b, ws_lmnn.icount_a, ws_lmnn.icount_b)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lmnn_optimize!(L_lmnn, ws_lmnn, T(0.5), T(1e-5), 5, 10, T(1e-3))))

        # MLKR (fit full-rank, low-rank, custom init, and fg! workspace)
        y_reg = randn(rng, T, 25)
        mlkr_full = MLKR(; init=:auto, max_iter=10, tol=T(1e-4), rng=MersenneTwister(108))
        mlkr_low = MLKR(; n_components=2, init=:auto, max_iter=10, tol=T(1e-4), rng=MersenneTwister(109))
        mlkr_custom = MLKR(; init=L0_nca, max_iter=10, tol=T(1e-4))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(mlkr_full, X, y_reg)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(mlkr_low, X, y_reg)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(mlkr_custom, X, y_reg)))

        Xc_mlkr = MetricLearn._center_matrix(X, T)
        yc_mlkr = MetricLearn._center_vector(y_reg, T)
        ws_mlkr = MetricLearn._MLKRWorkspace(Xc_mlkr, yc_mlkr, 2)
        G_mlkr = similar(L0_nca)
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) ws_mlkr(one(T), G_mlkr, L0_nca)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) ws_mlkr(one(T), nothing, L0_nca)))

        # LFDA (fit for all 3 embedding types + internal scatter & GEVP kernels)
        for emb in (:weighted, :orthonormalized, :plain)
            lfda_full = LFDA(; k=3, embedding_type=emb)
            lfda_low = LFDA(; n_components=2, k=3, embedding_type=emb)
            @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(lfda_full, X_lmnn, y_lmnn)))
            @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) fit(lfda_low, X_lmnn, y_lmnn)))
        end
        Sw_lfda, Sb_lfda = MetricLearn._lfda_scatter_matrices(Xc_lmnn, cids_lmnn, nc_lmnn, 3)
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lfda_scatter_matrices(Xc_lmnn, cids_lmnn, nc_lmnn, 3)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lfda_solve_gevp(Sw_lfda, Sb_lfda, 2, :weighted)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lfda_solve_gevp(Sw_lfda, Sb_lfda, 2, :orthonormalized)))
        @test isempty(JET.get_reports(JET.@report_opt target_modules=(MetricLearn,) MetricLearn._lfda_solve_gevp(Sw_lfda, Sb_lfda, 2, :plain)))
    end
end
