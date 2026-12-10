module MetricLearn

using LinearAlgebra: LinearAlgebra, BLAS, Symmetric, dot, eigen, eigvals, mul!, svd!
using Statistics: Statistics
using Random: Random, AbstractRNG
using Distances: Distances, Euclidean, Mahalanobis, SqMahalanobis
using StatsAPI: StatsAPI, fit

export AbstractMetricLearner,
    AbstractMetricModel,
    AbstractConstraints,
    PairConstraints,
    Covariance,
    CovarianceModel,
    ITML,
    ITMLModel,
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
include("algorithms/covariance.jl")
include("algorithms/itml.jl")

end # module MetricLearn
