using Test
using MetricLearn

@testset "MetricLearn.jl" begin
    include("test_psd.jl")
    include("test_covariance.jl")
    include("test_itml.jl")
    include("test_nca.jl")
    include("test_lmnn.jl")
    include("test_mlkr.jl")
    include("test_lfda.jl")
    include("test_mlj.jl")
    include("test_python_parity.jl")
    include("test_quality.jl")
end
