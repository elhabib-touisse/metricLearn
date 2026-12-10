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
    end
end
