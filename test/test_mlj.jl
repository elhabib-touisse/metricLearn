using Test
using LinearAlgebra
using Random
using Distances
using Tables
using CategoricalArrays
import MLJModelInterface as MMI
using MetricLearn

@testset "MLJModelInterface extension (MetricLearnMLJExt)" begin
    ext = Base.get_extension(MetricLearn, :MetricLearnMLJExt)
    @test !isnothing(ext)

    @testset "Package & model scientific-type traits" begin
        all_types = (
            ext.MLJCovariance,
            ext.MLJITML,
            ext.MLJNCA,
            ext.MLJLMNN,
            ext.MLJMLKR,
            ext.MLJLFDA,
        )
        for MType in all_types
            @test MMI.is_pure_julia(MType) === true
            @test MMI.package_name(MType) == "MetricLearn"
            @test MMI.package_uuid(MType) == "57446585-ea28-4a14-bde4-786d1d5a989e"
            @test MMI.package_license(MType) == "BSD-3-Clause"
            @test MMI.input_scitype(MType) == MMI.Table(MMI.Continuous)
            @test MMI.output_scitype(MType) == MMI.Table(MMI.Continuous)
        end

        @test ext.MLJCovariance <: MMI.Unsupervised
        for MType in (ext.MLJITML, ext.MLJNCA, ext.MLJLMNN, ext.MLJLFDA)
            @test MType <: MMI.Supervised
            @test MMI.target_scitype(MType) == AbstractVector{<:MMI.Finite}
        end
        @test ext.MLJMLKR <: MMI.Supervised
        @test MMI.target_scitype(ext.MLJMLKR) == AbstractVector{MMI.Continuous}
    end

    @testset "clean! sanitization" begin
        m_cov = @test_logs (:warn, r"rtol") ext.MLJCovariance(; rtol=-1.0)
        @test isnothing(m_cov.rtol)

        m_itml = @test_logs (:warn, r"gamma") ext.MLJITML(; gamma=-2.0)
        @test m_itml.gamma == 1.0

        m_nca = @test_logs (:warn, r"max_iter") ext.MLJNCA(; max_iter=0)
        @test m_nca.max_iter == 100

        m_lmnn = @test_logs (:warn, r"regularization") ext.MLJLMNN(; regularization=1.5)
        @test m_lmnn.regularization == 0.5

        m_mlkr = @test_logs (:warn, r"lda") ext.MLJMLKR(; init=:lda)
        @test m_mlkr.init === :auto

        m_lfda = @test_logs (:warn, r"embedding_type") ext.MLJLFDA(; embedding_type=:bad)
        @test m_lfda.embedding_type === :weighted
    end

    @testset "Exact equivalence with native MetricLearn API ($T)" for T in (Float64, Float32)
        rng = MersenneTwister(9100 + (T === Float64 ? 0 : 1))
        d, n_per = 5, 10
        n = 3 * n_per
        X = randn(rng, T, d, n)
        y_int = repeat(1:3, n_per)
        for j in 1:n
            X[mod1(y_int[j], d), j] += T(2.0)
        end
        y_cat = categorical(["cls_$c" for c in y_int])
        y_reg = vec(sin.(X[1, :]) .+ T(0.5) .* X[2, :].^2 .+ T(0.1) .* randn(rng, T, n))
        X_new = randn(rng, T, d, 8)

        # Standard MLJ column-table (NamedTuple of feature vectors)
        X_tbl = NamedTuple{(:f1, :f2, :f3, :f4, :f5)}(Tuple(X[i, :] for i in 1:d))
        X_new_tbl = Tables.table(permutedims(X_new))

        function assert_mlj_native_match(mlj_m, fitresult, report, native_m, expected_rank::Int)
            fp = MMI.fitted_params(mlj_m, fitresult)
            @test haskey(fp, :components)
            @test haskey(fp, :mahalanobis_matrix)
            @test haskey(fp, :metric)
            @test haskey(fp, :sqmetric)

            @test eltype(fp.components) === T
            @test eltype(fp.mahalanobis_matrix) === T
            @test size(fp.components) == (expected_rank, d)
            @test fp.components == components(native_m)
            @test fp.mahalanobis_matrix == mahalanobis_matrix(native_m)
            @test fp.metric isa Distances.Mahalanobis
            @test fp.sqmetric isa Distances.SqMahalanobis
            @test report.input_dim == d
            @test report.rank == expected_rank

            Z_tbl = MMI.transform(mlj_m, fitresult, X_new_tbl)
            @test Tables.istable(Z_tbl)
            Z_from_mlj = Tables.matrix(Z_tbl; transpose=true)
            Z_native = MetricLearn.transform(native_m, X_new)
            @test eltype(Z_from_mlj) === T
            @test size(Z_from_mlj) == (expected_rank, size(X_new, 2))
            @test Z_from_mlj == Z_native
        end

        # 1. Covariance (unsupervised)
        cov_native_learner = Covariance()
        cov_mlj = mlj_model(cov_native_learner)
        @test cov_mlj isa ext.MLJCovariance
        fr_cov, _, rep_cov = MMI.fit(cov_mlj, 0, X_tbl)
        m_cov = MetricLearn.fit(cov_native_learner, X)
        assert_mlj_native_match(cov_mlj, fr_cov, rep_cov, m_cov, d)

        # 2. ITML (supervised classification with CategoricalVector)
        itml_native = ITML(; gamma=one(T), max_iter=80, num_constraints=40, rng=MersenneTwister(11))
        itml_mlj = mlj_model(ITML(; gamma=one(T), max_iter=80, num_constraints=40, rng=MersenneTwister(11)))
        @test itml_mlj isa ext.MLJITML
        fr_itml, _, rep_itml = MMI.fit(itml_mlj, 0, X_tbl, y_cat)
        m_itml = MetricLearn.fit(itml_native, X, y_cat)
        assert_mlj_native_match(itml_mlj, fr_itml, rep_itml, m_itml, d)
        @test rep_itml.n_iter == m_itml.n_iter
        @test rep_itml.converged == m_itml.converged

        # 3. NCA (supervised classification, reduced rank)
        nca_native = NCA(; n_components=2, init=:auto, max_iter=40, tol=T(1e-4), rng=MersenneTwister(12))
        nca_mlj = mlj_model(NCA(; n_components=2, init=:auto, max_iter=40, tol=T(1e-4), rng=MersenneTwister(12)))
        @test nca_mlj isa ext.MLJNCA
        fr_nca, _, rep_nca = MMI.fit(nca_mlj, 0, X_tbl, y_cat)
        m_nca = MetricLearn.fit(nca_native, X, y_cat)
        assert_mlj_native_match(nca_mlj, fr_nca, rep_nca, m_nca, 2)
        @test rep_nca.objective == m_nca.objective

        # 4. LMNN (supervised classification, reduced rank)
        lmnn_native = LMNN(; n_neighbors=3, n_components=3, init=:auto, min_iter=10, max_iter=40, learn_rate=T(1e-5))
        lmnn_mlj = mlj_model(lmnn_native)
        @test lmnn_mlj isa ext.MLJLMNN
        fr_lmnn, _, rep_lmnn = MMI.fit(lmnn_mlj, 0, X_tbl, y_cat)
        m_lmnn = MetricLearn.fit(lmnn_native, X, y_cat)
        assert_mlj_native_match(lmnn_mlj, fr_lmnn, rep_lmnn, m_lmnn, 3)
        @test rep_lmnn.objective == m_lmnn.objective

        # 5. MLKR (supervised continuous regression)
        mlkr_native = MLKR(; n_components=2, init=:auto, max_iter=40, tol=T(1e-4), rng=MersenneTwister(13))
        mlkr_mlj = mlj_model(MLKR(; n_components=2, init=:auto, max_iter=40, tol=T(1e-4), rng=MersenneTwister(13)))
        @test mlkr_mlj isa ext.MLJMLKR
        fr_mlkr, _, rep_mlkr = MMI.fit(mlkr_mlj, 0, X_tbl, y_reg)
        m_mlkr = MetricLearn.fit(mlkr_native, X, y_reg)
        assert_mlj_native_match(mlkr_mlj, fr_mlkr, rep_mlkr, m_mlkr, 2)
        @test rep_mlkr.objective == m_mlkr.objective

        # 6. LFDA (supervised classification, all 3 embedding types)
        for emb in (:weighted, :orthonormalized, :plain)
            lfda_native = LFDA(; n_components=2, k=3, embedding_type=emb)
            lfda_mlj = mlj_model(lfda_native)
            @test lfda_mlj isa ext.MLJLFDA
            fr_lfda, _, rep_lfda = MMI.fit(lfda_mlj, 0, X_tbl, y_cat)
            m_lfda = MetricLearn.fit(lfda_native, X, y_cat)
            assert_mlj_native_match(lfda_mlj, fr_lfda, rep_lfda, m_lfda, 2)
            @test rep_lfda.eigenvalues == m_lfda.eigenvalues
            @test rep_lfda.k == m_lfda.k
            @test rep_lfda.embedding_type === emb
        end
    end
end
