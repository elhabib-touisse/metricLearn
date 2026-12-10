module MetricLearn

using LinearAlgebra: LinearAlgebra, BLAS, LAPACK, Symmetric, dot, eigen, eigvals, mul!, qr, rmul!, svd, svd!
using Statistics: Statistics
using Random: Random, AbstractRNG
using Distances: Distances, Euclidean, Mahalanobis, SqMahalanobis
using StatsAPI: StatsAPI, fit
using Optim: Optim

export AbstractMetricLearner,
    AbstractMetricModel,
    AbstractConstraints,
    PairConstraints,
    Covariance,
    CovarianceModel,
    ITML,
    ITMLModel,
    NCA,
    NCAModel,
    LMNN,
    LMNNModel,
    MLKR,
    MLKRModel,
    LFDA,
    LFDAModel,
    fit,
    components,
    mahalanobis_matrix,
    metric,
    sqmetric,
    transform,
    pairwise_distance,
    symmetrize,
    symmetrize!,
    project_psd,
    components_from_metric,
    generate_pair_constraints,
    validate_constraints,
    mlj_model

include("psd.jl")
include("api.jl")
include("constraints.jl")
include("init.jl")
include("algorithms/covariance.jl")
include("algorithms/itml.jl")
include("algorithms/nca.jl")
include("algorithms/lmnn.jl")
include("algorithms/mlkr.jl")
include("algorithms/lfda.jl")

end # module MetricLearn
