"""
    AbstractMetricLearner

Abstract supertype for metric learning algorithm configurations in `MetricLearn.jl`.

Concrete subtypes are immutable parameter structs fitted to column-major data matrices
`X` of size `(d, n)` (`d` features × `n` observations) via [`StatsAPI.fit`](@ref),
returning a concrete subtype of [`AbstractMetricModel`](@ref).
"""
abstract type AbstractMetricLearner end

"""
    AbstractMetricModel

Abstract supertype for fitted Mahalanobis metric models in `MetricLearn.jl`.

Every concrete subtype represents a positive semidefinite Mahalanobis quadratic form
`M = L' * L` (size `(d, d)`) and its linear projection `L` (size `(r, d)`).

Common interface:
- [`components`](@ref)`(model)` — projection matrix `L` of size `(r, d)`
- [`mahalanobis_matrix`](@ref)`(model)` — `Symmetric(M)` of size `(d, d)` such that `M ≈ L' * L`
- [`metric`](@ref)`(model)` — `Distances.Mahalanobis(Matrix(mahalanobis_matrix(model)); skipchecks=true)`
- [`sqmetric`](@ref)`(model)` — `Distances.SqMahalanobis(Matrix(mahalanobis_matrix(model)); skipchecks=true)`
- [`transform`](@ref)`(model, X)` — projected observations `L * X` of size `(r, n)`
- [`pairwise_distance`](@ref)`(model, X)` — pairwise Mahalanobis distances via `Distances.pairwise(Euclidean(sqrt(eps(T))), transform(model, X); dims=2)`
"""
abstract type AbstractMetricModel end

"""
    components(model::AbstractMetricModel) -> AbstractMatrix

Return the linear projection matrix `L` of size `(r, d)` associated with `model`,
where `d` is the input feature dimension and `r <= d` is the projection rank,
satisfying `L' * L ≈ mahalanobis_matrix(model)`.
"""
function components(model::AbstractMetricModel)
    throw(MethodError(components, (model,)))
end

"""
    mahalanobis_matrix(model::AbstractMetricModel) -> Symmetric

Return the exact symmetric positive semidefinite Mahalanobis matrix `Symmetric(M)`
of size `(d, d)` such that `M ≈ L' * L` where `L = components(model)`.
"""
function mahalanobis_matrix(model::AbstractMetricModel)
    L = components(model)
    d = size(L, 2)
    if size(L, 1) == 0
        T = float(eltype(L))
        return Symmetric(zeros(T, d, d))
    end
    return symmetrize!(L' * L)
end

"""
    metric(model::AbstractMetricModel) -> Distances.Mahalanobis

Return a `Distances.Mahalanobis` metric object constructed from `mahalanobis_matrix(model)`
with `skipchecks=true`.
"""
function metric(model::AbstractMetricModel)
    return Mahalanobis(Matrix(mahalanobis_matrix(model)); skipchecks=true)
end

"""
    sqmetric(model::AbstractMetricModel) -> Distances.SqMahalanobis

Return a `Distances.SqMahalanobis` squared-metric object constructed from
`mahalanobis_matrix(model)` with `skipchecks=true`.
"""
function sqmetric(model::AbstractMetricModel)
    return SqMahalanobis(Matrix(mahalanobis_matrix(model)); skipchecks=true)
end

"""
    transform(model::AbstractMetricModel, X::AbstractMatrix) -> Matrix
    transform(model::AbstractMetricModel, x::AbstractVector) -> Vector

Project column-major data `X` of size `(d, n)` into the learned Euclidean embedding
space via `L * X` of size `(r, n)`, where `L = components(model)`.
For a single observation vector `x` of length `d`, returns `L * x` of length `r`.
"""
function transform(model::AbstractMetricModel, X::AbstractMatrix)
    L = components(model)
    d = size(L, 2)
    if size(X, 1) != d
        throw(DimensionMismatch(
            "Expected input matrix with $d rows (features), got size $(size(X)).",
        ))
    end
    return L * X
end

function transform(model::AbstractMetricModel, x::AbstractVector)
    L = components(model)
    d = size(L, 2)
    if length(x) != d
        throw(DimensionMismatch(
            "Expected input vector of length $d (features), got length $(length(x)).",
        ))
    end
    return L * x
end

"""
    pairwise_distance(model::AbstractMetricModel, X::AbstractMatrix) -> Matrix
    pairwise_distance(model::AbstractMetricModel, X::AbstractMatrix, Y::AbstractMatrix) -> Matrix

Compute the pairwise Mahalanobis distances between column observations of `X` (size `(d, n)`),
or between columns of `X` (`(d, n)`) and `Y` (`(d, m)`).

Distances are evaluated via `Distances.pairwise(Euclidean(sqrt(eps(T))), transform(model, X); dims=2)`
(and likewise for two-matrix cross-distances) to guarantee non-negativity, numerical stability
for low-rank or singular metrics, and exact zero distances without Gram cancellation on
identical or nearly identical observations across BLAS/SIMD architectures.
"""
function pairwise_distance(model::AbstractMetricModel, X::AbstractMatrix)
    Z = transform(model, X)
    T = float(eltype(Z))
    return Distances.pairwise(Euclidean(sqrt(eps(T))), Z; dims=2)
end

function pairwise_distance(
    model::AbstractMetricModel,
    X::AbstractMatrix,
    Y::AbstractMatrix,
)
    ZX = transform(model, X)
    ZY = transform(model, Y)
    T = float(promote_type(eltype(ZX), eltype(ZY)))
    return Distances.pairwise(Euclidean(sqrt(eps(T))), ZX, ZY; dims=2)
end

"""
    mlj_model(learner::AbstractMetricLearner)

Wrap a native `MetricLearn` learner into its corresponding `MLJModelInterface` model
(`Unsupervised` for `Covariance`, `Supervised` for `ITML`, `NCA`, `LMNN`, `MLKR`, `LFDA`).

Requires the optional `MetricLearnMLJExt` package extension to be loaded via
`using MLJModelInterface, Tables` (or `using MLJ`).
"""
function mlj_model(::AbstractMetricLearner)
    throw(ArgumentError(
        "The MLJ extension is not loaded. Run `using MLJModelInterface, Tables` (or `using MLJ`) first.",
    ))
end
