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
    end
end
