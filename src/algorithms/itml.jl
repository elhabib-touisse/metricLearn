"""
    ITML(;
        gamma=1.0,
        max_iter=1000,
        convergence_threshold=1e-3,
        bounds=nothing,
        prior=:identity,
        num_constraints=nothing,
        rng=Random.default_rng(),
    )

Information-Theoretic Metric Learning (ITML) learner using cyclic LogDet Bregman
projections (Davis et al., ICML 2007).

Supports both weakly-supervised pairwise constraints and supervised class labels via
multiple dispatch:
- `fit(learner::ITML, X, pairs, y_pairs)` (or `fit(learner::ITML, X, constraints::PairConstraints)`)
- `fit(learner::ITML, X, y)` (generates balanced pairs from class labels `y` and delegates)

# Mathematical Formulation
Given column-major observations ``X \\in \\mathbb{R}^{d \\times n}``, a symmetric positive
definite prior ``M_0 \\in \\mathbb{S}_{++}^d``, pairwise constraints
``\\mathcal{S} = \\{(i_k, j_k) : y_k = +1\\}`` and
``\\mathcal{D} = \\{(i_k, j_k) : y_k = -1\\}``, distance bounds ``0 < l \\le u``, and slack
weight ``\\gamma > 0``, ITML solves the strictly convex LogDet divergence problem:

```math
\\begin{aligned}
\\min_{M \\succ 0,\\; \\xi > 0} \\quad & D_{\\ell d}(M, M_0) + \\gamma \\, D_{\\ell d}(\\operatorname{diag}(\\xi), \\operatorname{diag}(\\xi_0)) \\\\
\\text{subject to} \\quad & (x_i - x_j)^{\\top} M (x_i - x_j) \\le \\xi_k, \\quad (i, j) \\in \\mathcal{S} \\;\\; (\\xi_{0,k} = l), \\\\
& (x_i - x_j)^{\\top} M (x_i - x_j) \\ge \\xi_k, \\quad (i, j) \\in \\mathcal{D} \\;\\; (\\xi_{0,k} = u),
\\end{aligned}
```

where ``D_{\\ell d}(A, B) = \\operatorname{tr}(A B^{-1}) - \\log\\det(A B^{-1}) - d`` is the
Burg matrix (LogDet) divergence.

Cyclic Bregman projections visit each constraint ``k`` with difference vector
``v_k = x_{i_k} - x_{j_k}``, sign ``\\delta_k = y_k \\in \\{+1, -1\\}``, current squared
distance ``p = v_k^{\\top} M v_k``, slack ``\\xi_k``, and dual multiplier ``\\lambda_k \\ge 0``,
applying the Sherman–Morrison rank-1 update:

```math
\\begin{aligned}
\\alpha &= \\min\\!\\left(\\lambda_k,\\; \\delta_k \\frac{\\gamma}{\\gamma + 1}\\left(\\frac{1}{p} - \\frac{1}{\\xi_k}\\right)\\right), \\\\
\\beta &= \\frac{\\delta_k \\alpha}{1 - \\delta_k \\alpha p}, \\\\
\\xi_k &\\leftarrow \\frac{\\xi_k}{1 + \\delta_k \\alpha \\xi_k / \\gamma}, \\qquad
\\lambda_k \\leftarrow \\lambda_k - \\alpha, \\\\
M &\\leftarrow M + \\beta (M v_k)(M v_k)^{\\top}.
\\end{aligned}
```

# Hyperparameters
- `gamma::Real=1.0`: slack regularization weight (`gamma > 0`; `Inf` enforces hard constraints).
- `max_iter::Integer=1000`: maximum number of cyclic sweeps over all constraints.
- `convergence_threshold::Real=1e-3`: relative ``\\ell_1`` change threshold on the dual
  multipliers ``\\lambda`` between consecutive sweeps.
- `bounds::Union{Nothing, Tuple{Real, Real}}=nothing`: `(l, u)` bounds on squared
  Mahalanobis distances (`0 < l <= u`) for similar (`<= l`) and dissimilar (`>= u`) pairs.
  When `nothing`, estimated automatically as the 5th and 95th percentiles of squared
  distances under `prior` over random pairs from `X`.
- `prior::Union{Symbol, AbstractMatrix{<:Real}}=:identity`: initial metric matrix ``M_0``:
  `:identity` (``I_d``), `:covariance` (`mahalanobis_matrix(fit(Covariance(), X))`), or a
  user-supplied symmetric PSD matrix of size `(d, d)`.
- `num_constraints::Union{Nothing, Integer}=nothing`: number of pairs generated in
  supervised `fit(learner, X, y)` (defaults to ``20 C^2`` where ``C`` is the number of
  classes).
- `rng::AbstractRNG=Random.default_rng()`: RNG for supervised pair generation and
  automatic bounds estimation.

# References
- J. V. Davis, B. Kulis, P. Jain, S. Sra, and I. S. Dhillon (2007).
  *Information-Theoretic Metric Learning*.
  Proceedings of the 24th International Conference on Machine Learning (ICML 2007),
  pp. 209–216.

# Numerical Divergences from `metric-learn` (Python)
1. **Symmetric upper-triangular rank-1 updates (`BLAS.syr!` / `Symmetric(M, :U)`)**:
   Each Bregman step updates only the upper triangle of `M` in-place via `BLAS.syr!`
   (or a generic column-major loop for non-BLAS `AbstractFloat`) and evaluates `M * v`
   via `mul!(Mv, Symmetric(M, :U), v)`. This halves FLOPs and eliminates upper/lower
   asymmetry drift during long runs; the final matrix is mirrored via `copytri!` and
   projected onto the PSD cone via [`project_psd`](@ref).
2. **Overflow-safe slack update and scale-invariant kernel guard**:
   The slack update uses `ξk / (1 + δ * α * ξk / γ)`, avoiding overflow for large `γ`
   and supporting `γ = Inf`. Pairs with `p <= d * eps(T) * tr(M) * ‖v‖₂²` (including
   identical points `v = 0` and numerical nullspace directions `v ∈ ker(M)` where
   roundoff could otherwise yield `p ≈ +1e-17` and blow up `λ_k ~ 1/p`), zero `α`, or
   non-positive denominators are safely skipped.
3. **Prior-scaled automatic bounds**:
   When `bounds === nothing`, the 5th and 95th percentiles are computed on squared
   distances under the chosen prior `M0` (matching Euclidean squared distances for
   `prior = :identity`, and staying properly scaled when `prior = :covariance` or a
   custom `M0` is supplied).
4. **Precision genericity**:
   All internal workspaces (`M`, `v`, `Mv`, `λ`, `ξ`) match `float(eltype(X))`, enabling
   native `Float32` and `Float64` execution without implicit `Float64` promotion.
5. **Dual stopping criterion**:
   Convergence is checked via
   ``\\|\\lambda - \\lambda_{\\text{old}}\\|_1 / (\\|\\lambda\\|_1 + \\|\\lambda_{\\text{old}}\\|_1) < \\text{convergence\\_threshold}``
   (following Davis et al.'s reference formulation). At loose tolerances (e.g. `1e-3`)
   this can stop a few sweeps earlier than a single-norm denominator, while at tight
   tolerances both converge to the same unique strictly-convex optimum ``M^*``.
"""
struct ITML{
    G<:Real,
    CT<:Real,
    B<:Union{Nothing, Tuple{Real, Real}},
    P<:Union{Symbol, AbstractMatrix{<:Real}},
    NC<:Union{Nothing, Integer},
    R<:AbstractRNG,
} <: AbstractMetricLearner
    gamma::G
    max_iter::Int
    convergence_threshold::CT
    bounds::B
    prior::P
    num_constraints::NC
    rng::R

    function ITML(;
        gamma::Real=1.0,
        max_iter::Integer=1000,
        convergence_threshold::Real=1e-3,
        bounds::Union{Nothing, Tuple{Real, Real}}=nothing,
        prior::Union{Symbol, AbstractMatrix{<:Real}}=:identity,
        num_constraints::Union{Nothing, Integer}=nothing,
        rng::AbstractRNG=Random.default_rng(),
    )
        if isnan(gamma) || gamma <= zero(gamma)
            throw(ArgumentError("gamma must be strictly positive, got $gamma."))
        end
        mi = Int(max_iter)
        if mi < 1
            throw(ArgumentError("max_iter must be >= 1, got $max_iter."))
        end
        if !isfinite(convergence_threshold) || convergence_threshold < zero(convergence_threshold)
            throw(ArgumentError(
                "convergence_threshold must be finite and non-negative, got $convergence_threshold.",
            ))
        end
        bounds_norm = if isnothing(bounds)
            nothing
        else
            l, u = promote(bounds[1], bounds[2])
            if !isfinite(l) || !isfinite(u) || l <= zero(l) || u < l
                throw(ArgumentError(
                    "bounds must satisfy 0 < l <= u with finite values, got $bounds.",
                ))
            end
            (l, u)
        end
        if prior isa Symbol
            if prior !== :identity && prior !== :covariance
                throw(ArgumentError(
                    "Unknown prior :$prior. Expected :identity, :covariance, or a PSD matrix.",
                ))
            end
        else
            if size(prior, 1) != size(prior, 2)
                throw(DimensionMismatch(
                    "Prior matrix must be square, got size $(size(prior)).",
                ))
            end
            if !all(isfinite, prior)
                throw(ArgumentError("Prior matrix must contain only finite values."))
            end
        end
        if !isnothing(num_constraints) && num_constraints < 1
            throw(ArgumentError("num_constraints must be >= 1, got $num_constraints."))
        end
        return new{
            typeof(gamma),
            typeof(convergence_threshold),
            typeof(bounds_norm),
            typeof(prior),
            typeof(num_constraints),
            typeof(rng),
        }(
            gamma,
            mi,
            convergence_threshold,
            bounds_norm,
            prior,
            num_constraints,
            rng,
        )
    end
end

"""
    ITMLModel{T<:AbstractFloat} <: AbstractMetricModel

Fitted Mahalanobis metric model returned by `fit(::ITML, ...)`.

# Fields
- `M::Symmetric{T, Matrix{T}}`: exact symmetric PSD Mahalanobis matrix of size `(d, d)`.
- `L::Matrix{T}`: projection matrix of size `(r, d)` extracted via [`components_from_metric`](@ref)
  satisfying `L' * L ≈ M`.
- `bounds::Tuple{T, T}`: squared distance bounds `(l, u)` used during optimization.
- `n_iter::Int`: number of cyclic Bregman sweeps executed.
- `converged::Bool`: whether the dual convergence criterion was met within `max_iter`.
"""
struct ITMLModel{T<:AbstractFloat} <: AbstractMetricModel
    M::Symmetric{T, Matrix{T}}
    L::Matrix{T}
    bounds::Tuple{T, T}
    n_iter::Int
    converged::Bool
end

components(model::ITMLModel) = model.L
mahalanobis_matrix(model::ITMLModel) = model.M

function Base.show(io::IO, learner::ITML)
    prior_desc = learner.prior isa Symbol ? repr(learner.prior) : "Matrix($(size(learner.prior)))"
    print(
        io,
        "ITML(gamma=",
        learner.gamma,
        ", max_iter=",
        learner.max_iter,
        ", convergence_threshold=",
        learner.convergence_threshold,
        ", bounds=",
        learner.bounds,
        ", prior=",
        prior_desc,
        ", num_constraints=",
        learner.num_constraints,
        ")",
    )
end

function Base.show(io::IO, model::ITMLModel{T}) where {T}
    r, d = size(model.L)
    print(
        io,
        "ITMLModel{",
        T,
        "}(input_dim=",
        d,
        ", rank=",
        r,
        ", n_iter=",
        model.n_iter,
        ", converged=",
        model.converged,
        ")",
    )
end

# Zero-allocation symmetric upper-triangular rank-1 update: M ← M + β * w * w'
@inline function _sym_rank1_update!(
    M::Matrix{T},
    β::T,
    w::Vector{T},
) where {T<:LinearAlgebra.BlasReal}
    BLAS.syr!('U', β, w, M)
    return M
end

@inline function _sym_rank1_update!(
    M::Matrix{T},
    β::T,
    w::Vector{T},
) where {T<:AbstractFloat}
    d = length(w)
    @inbounds for j in 1:d
        βwj = β * w[j]
        for i in 1:j
            M[i, j] += βwj * w[i]
        end
    end
    return M
end

function _init_prior_matrix(
    prior::Symbol,
    X::AbstractMatrix{<:Real},
    ::Type{T},
)::Matrix{T} where {T<:AbstractFloat}
    d = size(X, 1)
    if prior === :identity
        M = zeros(T, d, d)
        @inbounds for i in 1:d
            M[i, i] = one(T)
        end
        return M
    elseif prior === :covariance
        cov_model = fit(Covariance(), X)
        return Matrix{T}(mahalanobis_matrix(cov_model))
    else
        throw(ArgumentError(
            "Unknown prior :$prior. Expected :identity, :covariance, or a PSD matrix.",
        ))
    end
end

function _init_prior_matrix(
    prior::AbstractMatrix{<:Real},
    X::AbstractMatrix{<:Real},
    ::Type{T},
)::Matrix{T} where {T<:AbstractFloat}
    d = size(X, 1)
    if size(prior, 1) != d || size(prior, 2) != d
        throw(DimensionMismatch(
            "Prior matrix has size $(size(prior)), expected ($d, $d).",
        ))
    end
    # Symmetrize into target precision T without mutating caller's matrix
    M = Matrix{T}(undef, d, d)
    half = inv(T(2))
    @inbounds for j in 1:d
        M[j, j] = T(prior[j, j])
        for i in (j + 1):d
            v = (T(prior[i, j]) + T(prior[j, i])) * half
            M[i, j] = v
            M[j, i] = v
        end
    end
    S = Symmetric(M)
    vals = eigvals(S)
    if !isempty(vals)
        scale = max(one(T), maximum(abs, vals))
        if minimum(vals) < -sqrt(eps(T)) * scale
            throw(ArgumentError(
                "Prior matrix must be positive semidefinite (minimum eigenvalue: $(minimum(vals))).",
            ))
        end
    end
    return Matrix{T}(project_psd(S))
end

function _estimate_bounds(
    X::AbstractMatrix{<:Real},
    M0::Matrix{T},
    rng::AbstractRNG,
    n_pairs::Int=1000,
)::Tuple{T, T} where {T<:AbstractFloat}
    d, n = size(X)
    v = Vector{T}(undef, d)
    Mv = Vector{T}(undef, d)
    M0_sym = Symmetric(M0, :U)
    dists = Vector{T}(undef, n_pairs)
    @inbounds for t in 1:n_pairs
        i = rand(rng, 1:n)
        j = rand(rng, 1:(n - 1))
        if j >= i
            j += 1
        end
        for r in 1:d
            v[r] = T(X[r, i]) - T(X[r, j])
        end
        mul!(Mv, M0_sym, v)
        dists[t] = max(dot(v, Mv), zero(T))
    end
    sort!(dists)
    l = T(Statistics.quantile(dists, 0.05; sorted=true))
    u = T(Statistics.quantile(dists, 0.95; sorted=true))
    if !(u > zero(T))
        return (one(T), T(2))
    end
    if !(l > zero(T))
        pos_idx = findfirst(>(zero(T)), dists)
        l = isnothing(pos_idx) ? T(0.05) * u : min(dists[pos_idx], T(0.5) * u)
    end
    if u < l
        u = l
    end
    return (l, u)
end

function _resolve_bounds(
    ::Nothing,
    X::AbstractMatrix{<:Real},
    M0::Matrix{T},
    rng::AbstractRNG,
    ::Type{T},
)::Tuple{T, T} where {T<:AbstractFloat}
    return _estimate_bounds(X, M0, rng)
end

function _resolve_bounds(
    bounds::Tuple{Real, Real},
    ::AbstractMatrix{<:Real},
    ::Matrix{T},
    ::AbstractRNG,
    ::Type{T},
)::Tuple{T, T} where {T<:AbstractFloat}
    return (T(bounds[1]), T(bounds[2]))
end

"""
    _itml_bregman_sweep!(M, M_sym, X, first_idx, second_idx, labels, λ, ξ, v, Mv, gamma_proj, inv_gamma)

Perform one allocation-free cyclic sweep of LogDet Bregman projections over all
pairwise constraints, updating the upper triangle of `M`, dual multipliers `λ`, and
slack variables `ξ` in-place.
"""
function _itml_bregman_sweep!(
    M::Matrix{T},
    M_sym::Symmetric{T, Matrix{T}},
    X::AbstractMatrix{<:Real},
    first_idx::Vector{Int},
    second_idx::Vector{Int},
    labels::Vector{Int8},
    λ::Vector{T},
    ξ::Vector{T},
    v::Vector{T},
    Mv::Vector{T},
    gamma_proj::T,
    inv_gamma::T,
) where {T<:AbstractFloat}
    d = size(M, 1)
    m = length(labels)
    p_rtol = T(d) * eps(T)
    @inbounds for k in 1:m
        i = first_idx[k]
        j = second_idx[k]
        v_norm2 = zero(T)
        trM = zero(T)
        for r in 1:d
            vr = T(X[r, i]) - T(X[r, j])
            v[r] = vr
            v_norm2 += vr * vr
            trM += M[r, r]
        end

        mul!(Mv, M_sym, v)
        p = dot(v, Mv)
        if !(p > p_rtol * trM * v_norm2) || !isfinite(p)
            continue
        end

        δ = labels[k] > Int8(0) ? one(T) : -one(T)
        ξk = ξ[k]
        λk = λ[k]

        α_unc = δ * gamma_proj * (inv(p) - inv(ξk))
        α = min(λk, α_unc)
        if iszero(α) || !isfinite(α)
            continue
        end

        δα = δ * α
        denom_β = one(T) - δα * p
        denom_ξ = one(T) + (δα * ξk) * inv_gamma
        if !(denom_β > zero(T)) || !(denom_ξ > zero(T)) ||
           !isfinite(denom_β) || !isfinite(denom_ξ)
            continue
        end

        β = δα / denom_β
        if !isfinite(β)
            continue
        end

        ξ[k] = ξk / denom_ξ
        λ[k] = max(λk - α, zero(T))
        _sym_rank1_update!(M, β, Mv)
    end
    return nothing
end

function _itml_bregman!(
    M::Matrix{T},
    X::AbstractMatrix{<:Real},
    constraints::PairConstraints,
    l::T,
    u::T,
    gamma::T,
    max_iter::Int,
    convergence_threshold::T,
)::Tuple{Int, Bool} where {T<:AbstractFloat}
    d = size(M, 1)
    first_idx = constraints.first
    second_idx = constraints.second
    labels = constraints.labels
    m = length(labels)

    v = Vector{T}(undef, d)
    Mv = Vector{T}(undef, d)
    λ = zeros(T, m)
    λ_old = zeros(T, m)
    ξ = Vector{T}(undef, m)
    @inbounds for k in 1:m
        ξ[k] = labels[k] > Int8(0) ? l : u
    end

    M_sym = Symmetric(M, :U)
    gamma_proj = isinf(gamma) ? one(T) : gamma / (gamma + one(T))
    inv_gamma = inv(gamma)

    converged = false
    n_iter = 0

    for iter in 1:max_iter
        copyto!(λ_old, λ)
        _itml_bregman_sweep!(
            M,
            M_sym,
            X,
            first_idx,
            second_idx,
            labels,
            λ,
            ξ,
            v,
            Mv,
            gamma_proj,
            inv_gamma,
        )
        n_iter = iter

        norm_diff = zero(T)
        norm_sum = zero(T)
        @inbounds for k in 1:m
            norm_diff += abs(λ[k] - λ_old[k])
            norm_sum += abs(λ[k]) + abs(λ_old[k])
        end

        if iszero(norm_sum)
            converged = true
            break
        end
        if norm_diff / norm_sum < convergence_threshold
            converged = true
            break
        end
    end

    # Mirror updated upper triangle to lower triangle for exact bit-for-bit symmetry
    LinearAlgebra.copytri!(M, 'U')
    return (n_iter, converged)
end

function StatsAPI.fit(
    learner::ITML,
    X::AbstractMatrix{S},
    constraints::PairConstraints,
) where {S<:Real}
    T = float(S)
    d, n = size(X)
    if d < 1
        throw(ArgumentError(
            "Input matrix X must have at least 1 feature (row), got size $(size(X)).",
        ))
    end
    if n < 2
        throw(ArgumentError(
            "Input matrix X must have at least 2 samples (columns), got $n.",
        ))
    end
    if !all(isfinite, X)
        throw(ArgumentError("Input matrix X must contain only finite values."))
    end
    validate_constraints(constraints, n)

    M = _init_prior_matrix(learner.prior, X, T)
    l, u = _resolve_bounds(learner.bounds, X, M, learner.rng, T)

    gamma_T = T(learner.gamma)
    tol_T = T(learner.convergence_threshold)
    n_iter, converged = _itml_bregman!(
        M,
        X,
        constraints,
        l,
        u,
        gamma_T,
        learner.max_iter,
        tol_T,
    )

    M_psd = project_psd(Symmetric(M))
    L = components_from_metric(M_psd)
    return ITMLModel{T}(M_psd, L, (l, u), n_iter, converged)
end

function StatsAPI.fit(
    learner::ITML,
    X::AbstractMatrix{<:Real},
    pairs::AbstractVector{<:Tuple{Integer, Integer}},
    y_pairs::AbstractVector{<:Real},
)
    constraints = PairConstraints(pairs, y_pairs)
    return fit(learner, X, constraints)
end

function StatsAPI.fit(
    learner::ITML,
    X::AbstractMatrix{<:Real},
    pairs::AbstractMatrix{<:Integer},
    y_pairs::AbstractVector{<:Real},
)
    constraints = PairConstraints(pairs, y_pairs)
    return fit(learner, X, constraints)
end

function StatsAPI.fit(
    learner::ITML,
    X::AbstractMatrix{<:Real},
    y::AbstractVector,
)
    n = size(X, 2)
    if length(y) != n
        throw(DimensionMismatch(
            "Length of label vector y ($(length(y))) must match number of columns in X ($n).",
        ))
    end
    constraints = generate_pair_constraints(
        y;
        num_constraints=learner.num_constraints,
        rng=learner.rng,
    )
    return fit(learner, X, constraints)
end
