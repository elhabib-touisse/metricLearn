module MetricLearn

using LinearAlgebra: LinearAlgebra, BLAS, Symmetric, dot, eigen, eigvals, mul!, rmul!, svd, svd!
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
    validate_constraints

include("psd.jl")
include("api.jl")
include("constraints.jl")
include("init.jl")
include("algorithms/covariance.jl")
include("algorithms/itml.jl")
include("algorithms/nca.jl")
include("algorithms/lmnn.jl")

end # module MetricLearn
