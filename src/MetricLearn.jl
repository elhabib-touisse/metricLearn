module MetricLearn

using LinearAlgebra: LinearAlgebra, Symmetric, eigen, svd!
using Statistics: Statistics
using Random: Random
using Distances: Distances, Euclidean, Mahalanobis, SqMahalanobis
using StatsAPI: StatsAPI, fit

export AbstractMetricLearner,
    AbstractMetricModel,
    Covariance,
    CovarianceModel,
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
    components_from_metric

include("psd.jl")
include("api.jl")
include("algorithms/covariance.jl")

end # module MetricLearn
