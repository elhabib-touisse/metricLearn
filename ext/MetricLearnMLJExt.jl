module MetricLearnMLJExt

using MetricLearn
using MLJModelInterface
using Tables
using Random: Random, AbstractRNG

const MMI = MLJModelInterface

const _PKG_NAME = "MetricLearn"
const _PKG_UUID = "57446585-ea28-4a14-bde4-786d1d5a989e"
const _PKG_URL = "https://github.com/MetricLearn/MetricLearn.jl"
const _PKG_LICENSE = "BSD-3-Clause"

# ------------------------------------------------------------------------------
# Shared table <-> column-major (d, n) helpers & fitted_params
# ------------------------------------------------------------------------------

@inline function _table_to_colmajor(X)
    return Tables.matrix(X; transpose=true)
end

@inline function _colmajor_to_table(Z::AbstractMatrix)
    return Tables.table(permutedims(Z))
end

function _common_fitted_params(model::AbstractMetricModel)
    return (
        components=components(model),
        mahalanobis_matrix=mahalanobis_matrix(model),
        metric=metric(model),
        sqmetric=sqmetric(model),
    )
end

# ------------------------------------------------------------------------------
# 1. Unsupervised: MLJCovariance
# ------------------------------------------------------------------------------

"""
    MLJCovariance(; rtol=nothing)

`MLJModelInterface.Unsupervised` transformer wrapping [`MetricLearn.Covariance`](@ref).
"""
mutable struct MLJCovariance <: MMI.Unsupervised
    rtol::Union{Nothing, Real}
end

function MLJCovariance(; rtol::Union{Nothing, Real}=nothing)
    model = MLJCovariance(rtol)
    message = MMI.clean!(model)
    isempty(message) || @warn message
    return model
end

function MMI.clean!(m::MLJCovariance)
    warning = ""
    if !isnothing(m.rtol) && (!isfinite(m.rtol) || m.rtol < 0)
        warning *= "rtol must be finite and >= 0; resetting to nothing. "
        m.rtol = nothing
    end
    return warning
end

function MMI.fit(m::MLJCovariance, verbosity::Int, X)
    Xmat = _table_to_colmajor(X)
    fitted = MetricLearn.fit(MetricLearn.Covariance(; rtol=m.rtol), Xmat)
    L = components(fitted)
    report = (input_dim=size(L, 2), rank=size(L, 1))
    return (fitted, nothing, report)
end

function MMI.transform(::MLJCovariance, fitresult::CovarianceModel, Xnew)
    Z = MetricLearn.transform(fitresult, _table_to_colmajor(Xnew))
    return _colmajor_to_table(Z)
end

MMI.fitted_params(::MLJCovariance, fitresult::CovarianceModel) =
    _common_fitted_params(fitresult)

MetricLearn.mlj_model(learner::Covariance) = MLJCovariance(; rtol=learner.rtol)

# ------------------------------------------------------------------------------
# 2. Supervised (classification): MLJITML
# ------------------------------------------------------------------------------

"""
    MLJITML(; gamma=1.0, max_iter=1000, convergence_threshold=1e-3,
              bounds=nothing, prior=:identity, num_constraints=nothing,
              rng=Random.default_rng())

`MLJModelInterface.Supervised` metric-learning transformer wrapping [`MetricLearn.ITML`](@ref).
"""
mutable struct MLJITML <: MMI.Supervised
    gamma::Real
    max_iter::Int
    convergence_threshold::Real
    bounds::Union{Nothing, Tuple{Real, Real}}
    prior::Union{Symbol, AbstractMatrix{<:Real}}
    num_constraints::Union{Nothing, Int}
    rng::AbstractRNG
end

function MLJITML(;
    gamma::Real=1.0,
    max_iter::Integer=1000,
    convergence_threshold::Real=1e-3,
    bounds::Union{Nothing, Tuple{Real, Real}}=nothing,
    prior::Union{Symbol, AbstractMatrix{<:Real}}=:identity,
    num_constraints::Union{Nothing, Integer}=nothing,
    rng::AbstractRNG=Random.default_rng(),
)
    nc = isnothing(num_constraints) ? nothing : Int(num_constraints)
    model = MLJITML(gamma, Int(max_iter), convergence_threshold, bounds, prior, nc, rng)
    message = MMI.clean!(model)
    isempty(message) || @warn message
    return model
end

function MMI.clean!(m::MLJITML)
    warning = ""
    if !isfinite(m.gamma) || m.gamma <= 0
        warning *= "gamma must be positive and finite; resetting to 1.0. "
        m.gamma = 1.0
    end
    if m.max_iter < 1
        warning *= "max_iter must be >= 1; resetting to 1000. "
        m.max_iter = 1000
    end
    if !isfinite(m.convergence_threshold) || m.convergence_threshold < 0
        warning *= "convergence_threshold must be >= 0; resetting to 1e-3. "
        m.convergence_threshold = 1e-3
    end
    if !isnothing(m.num_constraints) && m.num_constraints < 1
        warning *= "num_constraints must be >= 1; resetting to nothing. "
        m.num_constraints = nothing
    end
    return warning
end

function MMI.fit(m::MLJITML, verbosity::Int, X, y)
    Xmat = _table_to_colmajor(X)
    learner = MetricLearn.ITML(;
        gamma=m.gamma,
        max_iter=m.max_iter,
        convergence_threshold=m.convergence_threshold,
        bounds=m.bounds,
        prior=m.prior,
        num_constraints=m.num_constraints,
        rng=m.rng,
    )
    fitted = MetricLearn.fit(learner, Xmat, y)
    L = components(fitted)
    report = (
        input_dim=size(L, 2),
        rank=size(L, 1),
        n_iter=fitted.n_iter,
        converged=fitted.converged,
        bounds=fitted.bounds,
    )
    return (fitted, nothing, report)
end

function MMI.transform(::MLJITML, fitresult::ITMLModel, Xnew)
    Z = MetricLearn.transform(fitresult, _table_to_colmajor(Xnew))
    return _colmajor_to_table(Z)
end

MMI.fitted_params(::MLJITML, fitresult::ITMLModel) = _common_fitted_params(fitresult)

MetricLearn.mlj_model(learner::ITML) = MLJITML(;
    gamma=learner.gamma,
    max_iter=learner.max_iter,
    convergence_threshold=learner.convergence_threshold,
    bounds=learner.bounds,
    prior=learner.prior,
    num_constraints=learner.num_constraints,
    rng=learner.rng,
)

# ------------------------------------------------------------------------------
# 3. Supervised (classification): MLJNCA
# ------------------------------------------------------------------------------

"""
    MLJNCA(; n_components=nothing, init=:auto, max_iter=100, tol=1e-5,
             rng=Random.default_rng())

`MLJModelInterface.Supervised` metric-learning transformer wrapping [`MetricLearn.NCA`](@ref).
"""
mutable struct MLJNCA <: MMI.Supervised
    n_components::Union{Nothing, Int}
    init::Union{Symbol, AbstractMatrix{<:Real}}
    max_iter::Int
    tol::Real
    rng::AbstractRNG
end

function MLJNCA(;
    n_components::Union{Nothing, Integer}=nothing,
    init::Union{Symbol, AbstractMatrix{<:Real}}=:auto,
    max_iter::Integer=100,
    tol::Real=1e-5,
    rng::AbstractRNG=Random.default_rng(),
)
    nc = isnothing(n_components) ? nothing : Int(n_components)
    model = MLJNCA(nc, init, Int(max_iter), tol, rng)
    message = MMI.clean!(model)
    isempty(message) || @warn message
    return model
end

function MMI.clean!(m::MLJNCA)
    warning = ""
    if !isnothing(m.n_components) && m.n_components < 1
        warning *= "n_components must be >= 1; resetting to nothing. "
        m.n_components = nothing
    end
    if m.max_iter < 1
        warning *= "max_iter must be >= 1; resetting to 100. "
        m.max_iter = 100
    end
    if !isfinite(m.tol) || m.tol < 0
        warning *= "tol must be finite and >= 0; resetting to 1e-5. "
        m.tol = 1e-5
    end
    return warning
end

function MMI.fit(m::MLJNCA, verbosity::Int, X, y)
    Xmat = _table_to_colmajor(X)
    learner = MetricLearn.NCA(;
        n_components=m.n_components,
        init=m.init,
        max_iter=m.max_iter,
        tol=m.tol,
        rng=m.rng,
    )
    fitted = MetricLearn.fit(learner, Xmat, y)
    L = components(fitted)
    report = (
        input_dim=size(L, 2),
        rank=size(L, 1),
        objective=fitted.objective,
        n_iter=fitted.n_iter,
        converged=fitted.converged,
    )
    return (fitted, nothing, report)
end

function MMI.transform(::MLJNCA, fitresult::NCAModel, Xnew)
    Z = MetricLearn.transform(fitresult, _table_to_colmajor(Xnew))
    return _colmajor_to_table(Z)
end

MMI.fitted_params(::MLJNCA, fitresult::NCAModel) = _common_fitted_params(fitresult)

MetricLearn.mlj_model(learner::NCA) = MLJNCA(;
    n_components=learner.n_components,
    init=learner.init,
    max_iter=learner.max_iter,
    tol=learner.tol,
    rng=learner.rng,
)

# ------------------------------------------------------------------------------
# 4. Supervised (classification): MLJLMNN
# ------------------------------------------------------------------------------

"""
    MLJLMNN(; n_neighbors=3, n_components=nothing, init=:auto, min_iter=50,
              max_iter=1000, learn_rate=1e-7, regularization=0.5,
              convergence_tol=1e-3, rng=Random.default_rng())

`MLJModelInterface.Supervised` metric-learning transformer wrapping [`MetricLearn.LMNN`](@ref).
"""
mutable struct MLJLMNN <: MMI.Supervised
    n_neighbors::Int
    n_components::Union{Nothing, Int}
    init::Union{Symbol, AbstractMatrix{<:Real}}
    min_iter::Int
    max_iter::Int
    learn_rate::Real
    regularization::Real
    convergence_tol::Real
    rng::AbstractRNG
end

function MLJLMNN(;
    n_neighbors::Integer=3,
    n_components::Union{Nothing, Integer}=nothing,
    init::Union{Symbol, AbstractMatrix{<:Real}}=:auto,
    min_iter::Integer=50,
    max_iter::Integer=1000,
    learn_rate::Real=1e-7,
    regularization::Real=0.5,
    convergence_tol::Real=1e-3,
    rng::AbstractRNG=Random.default_rng(),
)
    nc = isnothing(n_components) ? nothing : Int(n_components)
    model = MLJLMNN(
        Int(n_neighbors),
        nc,
        init,
        Int(min_iter),
        Int(max_iter),
        learn_rate,
        regularization,
        convergence_tol,
        rng,
    )
    message = MMI.clean!(model)
    isempty(message) || @warn message
    return model
end

function MMI.clean!(m::MLJLMNN)
    warning = ""
    if m.n_neighbors < 1
        warning *= "n_neighbors must be >= 1; resetting to 3. "
        m.n_neighbors = 3
    end
    if !isnothing(m.n_components) && m.n_components < 1
        warning *= "n_components must be >= 1; resetting to nothing. "
        m.n_components = nothing
    end
    if m.min_iter < 0
        warning *= "min_iter must be >= 0; resetting to 50. "
        m.min_iter = 50
    end
    if m.max_iter < 1
        warning *= "max_iter must be >= 1; resetting to 1000. "
        m.max_iter = 1000
    end
    if !isfinite(m.learn_rate) || m.learn_rate <= 0
        warning *= "learn_rate must be > 0 and finite; resetting to 1e-7. "
        m.learn_rate = 1e-7
    end
    if !isfinite(m.regularization) || m.regularization < 0 || m.regularization > 1
        warning *= "regularization must lie in [0, 1]; resetting to 0.5. "
        m.regularization = 0.5
    end
    if !isfinite(m.convergence_tol) || m.convergence_tol < 0
        warning *= "convergence_tol must be finite and >= 0; resetting to 1e-3. "
        m.convergence_tol = 1e-3
    end
    return warning
end

function MMI.fit(m::MLJLMNN, verbosity::Int, X, y)
    Xmat = _table_to_colmajor(X)
    learner = MetricLearn.LMNN(;
        n_neighbors=m.n_neighbors,
        n_components=m.n_components,
        init=m.init,
        min_iter=m.min_iter,
        max_iter=m.max_iter,
        learn_rate=m.learn_rate,
        regularization=m.regularization,
        convergence_tol=m.convergence_tol,
        rng=m.rng,
    )
    fitted = MetricLearn.fit(learner, Xmat, y)
    L = components(fitted)
    report = (
        input_dim=size(L, 2),
        rank=size(L, 1),
        objective=fitted.objective,
        n_iter=fitted.n_iter,
        converged=fitted.converged,
    )
    return (fitted, nothing, report)
end

function MMI.transform(::MLJLMNN, fitresult::LMNNModel, Xnew)
    Z = MetricLearn.transform(fitresult, _table_to_colmajor(Xnew))
    return _colmajor_to_table(Z)
end

MMI.fitted_params(::MLJLMNN, fitresult::LMNNModel) = _common_fitted_params(fitresult)

MetricLearn.mlj_model(learner::LMNN) = MLJLMNN(;
    n_neighbors=learner.n_neighbors,
    n_components=learner.n_components,
    init=learner.init,
    min_iter=learner.min_iter,
    max_iter=learner.max_iter,
    learn_rate=learner.learn_rate,
    regularization=learner.regularization,
    convergence_tol=learner.convergence_tol,
    rng=learner.rng,
)

# ------------------------------------------------------------------------------
# 5. Supervised (regression): MLJMLKR
# ------------------------------------------------------------------------------

"""
    MLJMLKR(; n_components=nothing, init=:auto, max_iter=1000, tol=1e-5,
              rng=Random.default_rng())

`MLJModelInterface.Supervised` metric-learning transformer wrapping [`MetricLearn.MLKR`](@ref)
for continuous regression targets.
"""
mutable struct MLJMLKR <: MMI.Supervised
    n_components::Union{Nothing, Int}
    init::Union{Symbol, AbstractMatrix{<:Real}}
    max_iter::Int
    tol::Real
    rng::AbstractRNG
end

function MLJMLKR(;
    n_components::Union{Nothing, Integer}=nothing,
    init::Union{Symbol, AbstractMatrix{<:Real}}=:auto,
    max_iter::Integer=1000,
    tol::Real=1e-5,
    rng::AbstractRNG=Random.default_rng(),
)
    nc = isnothing(n_components) ? nothing : Int(n_components)
    model = MLJMLKR(nc, init, Int(max_iter), tol, rng)
    message = MMI.clean!(model)
    isempty(message) || @warn message
    return model
end

function MMI.clean!(m::MLJMLKR)
    warning = ""
    if !isnothing(m.n_components) && m.n_components < 1
        warning *= "n_components must be >= 1; resetting to nothing. "
        m.n_components = nothing
    end
    if m.init === :lda
        warning *= "init = :lda is unsupported for continuous targets in MLKR; resetting to :auto. "
        m.init = :auto
    end
    if m.max_iter < 1
        warning *= "max_iter must be >= 1; resetting to 1000. "
        m.max_iter = 1000
    end
    if !isfinite(m.tol) || m.tol < 0
        warning *= "tol must be finite and >= 0; resetting to 1e-5. "
        m.tol = 1e-5
    end
    return warning
end

function MMI.fit(m::MLJMLKR, verbosity::Int, X, y)
    Xmat = _table_to_colmajor(X)
    learner = MetricLearn.MLKR(;
        n_components=m.n_components,
        init=m.init,
        max_iter=m.max_iter,
        tol=m.tol,
        rng=m.rng,
    )
    fitted = MetricLearn.fit(learner, Xmat, y)
    L = components(fitted)
    report = (
        input_dim=size(L, 2),
        rank=size(L, 1),
        objective=fitted.objective,
        n_iter=fitted.n_iter,
        converged=fitted.converged,
    )
    return (fitted, nothing, report)
end

function MMI.transform(::MLJMLKR, fitresult::MLKRModel, Xnew)
    Z = MetricLearn.transform(fitresult, _table_to_colmajor(Xnew))
    return _colmajor_to_table(Z)
end

MMI.fitted_params(::MLJMLKR, fitresult::MLKRModel) = _common_fitted_params(fitresult)

MetricLearn.mlj_model(learner::MLKR) = MLJMLKR(;
    n_components=learner.n_components,
    init=learner.init,
    max_iter=learner.max_iter,
    tol=learner.tol,
    rng=learner.rng,
)

# ------------------------------------------------------------------------------
# 6. Supervised (classification): MLJLFDA
# ------------------------------------------------------------------------------

"""
    MLJLFDA(; n_components=nothing, k=nothing, embedding_type=:weighted)

`MLJModelInterface.Supervised` metric-learning transformer wrapping [`MetricLearn.LFDA`](@ref).
"""
mutable struct MLJLFDA <: MMI.Supervised
    n_components::Union{Nothing, Int}
    k::Union{Nothing, Int}
    embedding_type::Symbol
end

function MLJLFDA(;
    n_components::Union{Nothing, Integer}=nothing,
    k::Union{Nothing, Integer}=nothing,
    embedding_type::Symbol=:weighted,
)
    nc = isnothing(n_components) ? nothing : Int(n_components)
    kv = isnothing(k) ? nothing : Int(k)
    model = MLJLFDA(nc, kv, embedding_type)
    message = MMI.clean!(model)
    isempty(message) || @warn message
    return model
end

function MMI.clean!(m::MLJLFDA)
    warning = ""
    if !isnothing(m.n_components) && m.n_components < 1
        warning *= "n_components must be >= 1; resetting to nothing. "
        m.n_components = nothing
    end
    if !isnothing(m.k) && m.k < 1
        warning *= "k must be >= 1; resetting to nothing. "
        m.k = nothing
    end
    if m.embedding_type !== :weighted &&
       m.embedding_type !== :orthonormalized &&
       m.embedding_type !== :plain
        warning *= "embedding_type must be :weighted, :orthonormalized, or :plain; resetting to :weighted. "
        m.embedding_type = :weighted
    end
    return warning
end

function MMI.fit(m::MLJLFDA, verbosity::Int, X, y)
    Xmat = _table_to_colmajor(X)
    learner = MetricLearn.LFDA(;
        n_components=m.n_components,
        k=m.k,
        embedding_type=m.embedding_type,
    )
    fitted = MetricLearn.fit(learner, Xmat, y)
    L = components(fitted)
    report = (
        input_dim=size(L, 2),
        rank=size(L, 1),
        eigenvalues=fitted.eigenvalues,
        k=fitted.k,
        embedding_type=fitted.embedding_type,
    )
    return (fitted, nothing, report)
end

function MMI.transform(::MLJLFDA, fitresult::LFDAModel, Xnew)
    Z = MetricLearn.transform(fitresult, _table_to_colmajor(Xnew))
    return _colmajor_to_table(Z)
end

MMI.fitted_params(::MLJLFDA, fitresult::LFDAModel) = _common_fitted_params(fitresult)

MetricLearn.mlj_model(learner::LFDA) = MLJLFDA(;
    n_components=learner.n_components,
    k=learner.k,
    embedding_type=learner.embedding_type,
)

# ------------------------------------------------------------------------------
# MLJModelInterface package & model metadata traits
# ------------------------------------------------------------------------------

const _ALL_MODELS = (MLJCovariance, MLJITML, MLJNCA, MLJLMNN, MLJMLKR, MLJLFDA)

MMI.metadata_pkg.(
    _ALL_MODELS;
    package_name=_PKG_NAME,
    package_uuid=_PKG_UUID,
    package_url=_PKG_URL,
    is_pure_julia=true,
    package_license=_PKG_LICENSE,
    is_wrapper=false,
)

MMI.metadata_model(
    MLJCovariance;
    input_scitype=MMI.Table(MMI.Continuous),
    output_scitype=MMI.Table(MMI.Continuous),
    load_path="MetricLearn.MetricLearnMLJExt.MLJCovariance",
    human_name="Covariance Mahalanobis Metric Learner",
)

MMI.metadata_model(
    MLJITML;
    input_scitype=MMI.Table(MMI.Continuous),
    target_scitype=AbstractVector{<:MMI.Finite},
    output_scitype=MMI.Table(MMI.Continuous),
    load_path="MetricLearn.MetricLearnMLJExt.MLJITML",
    human_name="Information-Theoretic Metric Learning (ITML)",
)

MMI.metadata_model(
    MLJNCA;
    input_scitype=MMI.Table(MMI.Continuous),
    target_scitype=AbstractVector{<:MMI.Finite},
    output_scitype=MMI.Table(MMI.Continuous),
    load_path="MetricLearn.MetricLearnMLJExt.MLJNCA",
    human_name="Neighborhood Components Analysis (NCA)",
)

MMI.metadata_model(
    MLJLMNN;
    input_scitype=MMI.Table(MMI.Continuous),
    target_scitype=AbstractVector{<:MMI.Finite},
    output_scitype=MMI.Table(MMI.Continuous),
    load_path="MetricLearn.MetricLearnMLJExt.MLJLMNN",
    human_name="Large Margin Nearest Neighbor (LMNN)",
)

MMI.metadata_model(
    MLJMLKR;
    input_scitype=MMI.Table(MMI.Continuous),
    target_scitype=AbstractVector{MMI.Continuous},
    output_scitype=MMI.Table(MMI.Continuous),
    load_path="MetricLearn.MetricLearnMLJExt.MLJMLKR",
    human_name="Metric Learning for Kernel Regression (MLKR)",
)

MMI.metadata_model(
    MLJLFDA;
    input_scitype=MMI.Table(MMI.Continuous),
    target_scitype=AbstractVector{<:MMI.Finite},
    output_scitype=MMI.Table(MMI.Continuous),
    load_path="MetricLearn.MetricLearnMLJExt.MLJLFDA",
    human_name="Local Fisher Discriminant Analysis (LFDA)",
)

end # module MetricLearnMLJExt
