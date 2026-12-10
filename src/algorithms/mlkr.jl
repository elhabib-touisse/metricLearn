"""
    MLKR(; n_components=nothing, init=:auto, max_iter=1000, tol=1e-5, rng=Random.default_rng())

Metric Learning for Kernel Regression (MLKR) supervised metric learner for continuous
targets (Weinberger & Tesauro, AISTATS 2007).

Learns a linear projection ``L \\in \\mathbb{R}^{r \\times d}`` (inducing the positive
semidefinite Mahalanobis matrix ``M = L^{\\top} L``) by directly minimizing the
leave-one-out Gaussian kernel regression squared error.

# Mathematical Formulation
Given column-major observations ``X \\in \\mathbb{R}^{d \\times n}`` and continuous
regression targets ``y \\in \\mathbb{R}^{n}``, define projected points ``z_i = L x_i`` and
squared pairwise distances ``d_{ij} = \\|z_i - z_j\\|_2^2``. The leave-one-out Nadaraya–Watson
kernel regression prediction for observation ``i`` is

```math
\\hat{y}_i = \\sum_{j \\neq i} p_{ij} y_j, \\qquad
p_{ij} = \\frac{\\exp(-d_{ij})}{\\sum_{l \\neq i} \\exp(-d_{il})} \\quad (j \\neq i),
\\qquad p_{ii} = 0.
```

MLKR minimizes the cumulative leave-one-out squared error

```math
\\mathcal{L}(L) = \\sum_{i=1}^{n} (\\hat{y}_i - y_i)^2.
```

## Analytical BLAS-3 Gradient & Numerical Hygiene
Differentiating with respect to ``L`` yields the exact gradient

```math
\\nabla_L \\mathcal{L}(L) = 2 Z \\big(\\operatorname{Diag}(S \\mathbf{1}) - S\\big) X_c^{\\top},
```

where ``X_c`` is column-centered ``X``, ``S = W + W^{\\top}``, and
``W_{ij} = 2 (\\hat{y}_i - y_i)(\\hat{y}_i - y_j) p_{ij}`` for ``i \\neq j`` (``W_{ii} = 0``).

To preserve numerical stability and achieve zero heap allocations inside L-BFGS:
- Both ``X`` and ``y`` are centered once prior to optimization (exact shift invariance
  of both ``d_{ij}`` and ``\\hat{y}_i - y_i``, eliminating cancellation on large offsets),
  and ``Z = L X_c`` is centered in-place before BLAS-3 Gram distance evaluation with
  negative roundoff truncated to ``0``.
- Each softmax column ``i`` is shifted by ``m_i = \\min_{k \\neq i} d_{ki}`` (log-sum-exp),
  and exponents below ``\\log(\\text{floatmin}(T) \\cdot n)`` are flushed directly to ``0``
  to prevent IEEE-754 subnormal slowdowns with zero precision loss.
- Optimization uses `Optim.LBFGS` with a gradient-scaled initial step
  (`InitialStatic(; alpha=one(T), scaled=true)`) and pre-allocated workspace buffers.

# Hyperparameters
- `n_components::Union{Nothing, Integer}=nothing`: target projection dimension `r`
  (`1 <= r <= d`). Defaults to `d` (or `size(init, 1)` when `init` is a matrix).
- `init::Union{Symbol, AbstractMatrix{<:Real}}=:auto`: initialization strategy (`:auto`,
  `:identity`, `:pca`, `:random`, or a custom `(r, d)` matrix). `:auto` selects `:pca`
  when `r < min(d, n)` and `:identity` otherwise. `:lda` is rejected because `y` is
  continuous.
- `max_iter::Integer=1000`: maximum number of L-BFGS iterations.
- `tol::Real=1e-5`: gradient infinity-norm stopping tolerance (`g_abstol`).
- `rng::AbstractRNG=Random.default_rng()`: RNG used when `init === :random`.

# References
- K. Q. Weinberger and G. Tesauro (2007).
  *Metric Learning for Kernel Regression*.
  Proceedings of the 11th International Conference on Artificial Intelligence and
  Statistics (AISTATS 2007), PMLR 2, 612–619.

# Numerical Divergences from `metric-learn` (Python)
1. **Optimizer**: `MetricLearn.jl` uses `Optim.LBFGS` with Hager–Zhang line search and
   gradient-scaled initial step, whereas `metric_learn.MLKR` uses SciPy's conjugate
   gradient / L-BFGS-B solver. Because the objective is non-convex, stopping trajectories
   may differ slightly on flat plateaus, while interior local minima agree closely in
   both loss ``\\mathcal{L}(L)`` and rotation-invariant ``M = L^{\\top} L``.
2. **Centering & anti-subnormal softmax**: Pre-centering ``X``, ``y``, and ``Z`` together
   with log-sum-exp shifting and subnormal flushing improves stability on large-offset
   or large-scale inputs (`X .+ 1e4`) without altering the exact mathematical objective.
"""
struct MLKR{
    NC<:Union{Nothing, Int},
    INIT<:Union{Symbol, AbstractMatrix{<:Real}},
    TOL<:Real,
    RNG<:AbstractRNG,
} <: AbstractMetricLearner
    n_components::NC
    init::INIT
    max_iter::Int
    tol::TOL
    rng::RNG
end

function MLKR(;
    n_components::Union{Nothing, Integer}=nothing,
    init::Union{Symbol, AbstractMatrix{<:Real}}=:auto,
    max_iter::Integer=1000,
    tol::Real=1e-5,
    rng::AbstractRNG=Random.default_rng(),
)
    if init === :lda
        throw(ArgumentError(
            "init = :lda is not supported for MLKR (continuous regression target). Use :auto, :identity, :pca, :random, or a custom matrix.",
        ))
    end
    _validate_linear_init(init)
    mi = Int(max_iter)
    if mi < 1
        throw(ArgumentError("max_iter must be >= 1, got $max_iter."))
    end
    if !isfinite(tol) || tol < 0
        throw(ArgumentError("tol must be finite and >= 0, got $tol."))
    end
    if isnothing(n_components)
        return MLKR(nothing, init, mi, tol, rng)
    else
        nc = Int(n_components)
        if nc < 1
            throw(ArgumentError("n_components must be >= 1, got $n_components."))
        end
        if !(init isa Symbol) && size(init, 1) != nc
            throw(DimensionMismatch(
                "init matrix has $(size(init, 1)) rows, expected n_components = $nc.",
            ))
        end
        return MLKR(nc, init, mi, tol, rng)
    end
end

"""
    MLKRModel{T<:AbstractFloat} <: AbstractMetricModel

Fitted Mahalanobis metric model returned by `fit(::MLKR, X, y)`.

Stores the learned projection matrix `L::Matrix{T}` of size `(r, d)` and its exact
symmetric positive semidefinite Mahalanobis matrix `M::Symmetric{T, Matrix{T}}`
(`M = Symmetric(L' * L)`), together with the final leave-one-out squared error
`objective = L(L)`, L-BFGS iteration count `n_iter`, and convergence status `converged`.
"""
struct MLKRModel{T<:AbstractFloat} <: AbstractMetricModel
    L::Matrix{T}
    M::Symmetric{T, Matrix{T}}
    objective::T
    n_iter::Int
    converged::Bool
end

components(model::MLKRModel) = model.L
mahalanobis_matrix(model::MLKRModel) = model.M

function Base.show(io::IO, learner::MLKR)
    init_desc = learner.init isa Symbol ? repr(learner.init) : "Matrix($(size(learner.init)))"
    print(
        io,
        "MLKR(n_components=",
        learner.n_components,
        ", init=",
        init_desc,
        ", max_iter=",
        learner.max_iter,
        ", tol=",
        learner.tol,
        ")",
    )
end

function Base.show(io::IO, model::MLKRModel{T}) where {T}
    r, d = size(model.L)
    print(
        io,
        "MLKRModel{",
        T,
        "}(input_dim=",
        d,
        ", rank=",
        r,
        ", objective=",
        round(Float64(model.objective); digits=4),
        ", n_iter=",
        model.n_iter,
        ", converged=",
        model.converged,
        ")",
    )
end

# Pre-allocated callable workspace for zero-allocation MLKR loss & BLAS-3 gradient evaluation
struct _MLKRWorkspace{T<:AbstractFloat}
    Xc::Matrix{T}      # (d, n) centered observations
    yc::Vector{T}      # (n,) centered regression targets y - mean(y)
    Z::Matrix{T}       # (r, n) projected observations L * Xc (centered in-place)
    D2::Matrix{T}      # (n, n) squared distances, reused as Lap = Diag(S * 1) - S
    P::Matrix{T}       # (n, n) column-major softmax weights P[k, i] = p_{i, k}
    ZW::Matrix{T}      # (r, n) scratch buffer for Z * Lap
    z_norm2::Vector{T} # (n,) squared norms ‖z_i‖₂²
    yhat::Vector{T}    # (n,) leave-one-out kernel regression predictions
    err::Vector{T}     # (n,) residuals yhat[i] - yc[i]
    row_sum::Vector{T} # (n,) row sums (S * 1)_i
end

function _MLKRWorkspace(
    Xc::Matrix{T},
    yc::Vector{T},
    r::Int,
) where {T<:AbstractFloat}
    n = size(Xc, 2)
    return _MLKRWorkspace{T}(
        Xc,
        yc,
        Matrix{T}(undef, r, n),
        Matrix{T}(undef, n, n),
        Matrix{T}(undef, n, n),
        Matrix{T}(undef, r, n),
        Vector{T}(undef, n),
        Vector{T}(undef, n),
        Vector{T}(undef, n),
        Vector{T}(undef, n),
    )
end

function _center_vector(y::AbstractVector{<:Real}, ::Type{T})::Vector{T} where {T<:AbstractFloat}
    n = length(y)
    s = zero(T)
    @inbounds for i in 1:n
        s += T(y[i])
    end
    μ = s / T(n)
    yc = Vector{T}(undef, n)
    @inbounds for i in 1:n
        yc[i] = T(y[i]) - μ
    end
    return yc
end

"""
    (ws::_MLKRWorkspace{T})(F, G, L)

Evaluate the MLKR leave-one-out squared error `L(L) = sum_i (ŷ_i - y_i)^2` and (when
`G !== nothing`) its analytical gradient `∇_L L(L) = 2 * Z * (Diag(S * 1) - S) * Xc'`
in-place using pre-allocated BLAS-3 buffers with zero heap allocations and zero subnormals.
"""
function (ws::_MLKRWorkspace{T})(
    F,
    G,
    L::AbstractMatrix{T},
) where {T<:AbstractFloat}
    Xc = ws.Xc
    yc = ws.yc
    Z = ws.Z
    D2 = ws.D2
    P = ws.P
    ZW = ws.ZW
    z_norm2 = ws.z_norm2
    yhat = ws.yhat
    err = ws.err
    row_sum = ws.row_sum

    r, n = size(Z)

    # 1. Project: Z = L * Xc  (r × n), centered across columns to avoid Gram cancellation
    mul!(Z, L, Xc)
    inv_n = inv(T(n))
    @inbounds for q in 1:r
        s = zero(T)
        for i in 1:n
            s += Z[q, i]
        end
        μq = s * inv_n
        for i in 1:n
            Z[q, i] -= μq
        end
    end

    # 2. Pairwise squared distances D2[j, i] = max(‖z_j - z_i‖₂², 0) via BLAS-3 Z' * Z
    @inbounds for i in 1:n
        s = zero(T)
        for q in 1:r
            zq = Z[q, i]
            s += zq * zq
        end
        z_norm2[i] = s
    end
    mul!(D2, Z', Z)
    @inbounds for i in 1:n
        zi2 = z_norm2[i]
        for j in 1:n
            if j == i
                D2[j, i] = zero(T)
            else
                val = z_norm2[j] + zi2 - T(2) * D2[j, i]
                D2[j, i] = val > zero(T) ? val : zero(T)
            end
        end
    end

    # 3. Column-wise log-sum-exp softmax P[k, i] = p_{i, k} (k != i) + LOO predictions ŷ_i
    # Flush underflow/subnormal exponents (Δ < log(floatmin(T) * n)) directly to zero(T).
    exp_cutoff = log(floatmin(T) * T(n))
    loss = zero(T)
    @inbounds for i in 1:n
        m_i = typemax(T)
        for k in 1:n
            k == i && continue
            dki = D2[k, i]
            if dki < m_i
                m_i = dki
            end
        end

        denom = zero(T)
        for k in 1:n
            Δ = m_i - D2[k, i]
            # Branchless anti-subnormal clamp avoids branch-misprediction stalls
            # when ~50% of entries fall below exp_cutoff (notably in Float32).
            e = ifelse((k == i) | (Δ < exp_cutoff), zero(T), exp(max(Δ, exp_cutoff)))
            P[k, i] = e
            denom += e
        end

        inv_denom = inv(denom)
        yh = zero(T)
        for k in 1:n
            pk = P[k, i] * inv_denom
            P[k, i] = pk
            yh += pk * yc[k]
        end
        yhat[i] = yh
        ei = yh - yc[i]
        err[i] = ei
        loss += ei * ei
    end

    # 4. Analytical gradient: ∇_L L(L) = 2 * Z * (Diag(S * 1) - S) * Xc'
    if !isnothing(G)
        Lap = D2 # reuse D2 buffer for Lap = Diag(S * 1) - S
        fill!(row_sum, zero(T))
        @inbounds for j in 1:n
            yj = yc[j]
            yhj = yhat[j]
            ej = err[j]
            Lap[j, j] = zero(T)
            for i in (j + 1):n
                # W_{ij} = 2 * (ŷ_i - y_i) * (ŷ_i - y_j) * p_{i, j}
                # W_{ji} = 2 * (ŷ_j - y_j) * (ŷ_j - y_i) * p_{j, i}
                wij = T(2) * err[i] * (yhat[i] - yj) * P[j, i]
                wji = T(2) * ej * (yhj - yc[i]) * P[i, j]
                sij = wij + wji
                Lap[i, j] = -sij
                Lap[j, i] = -sij
                row_sum[i] += sij
                row_sum[j] += sij
            end
        end
        @inbounds for i in 1:n
            Lap[i, i] = row_sum[i]
        end

        # G = 2 * (Z * Lap) * Xc'
        mul!(ZW, Z, Lap)
        mul!(G, ZW, Xc', T(2), zero(T))
    end

    if !isnothing(F)
        return loss
    end
    return nothing
end

# Concrete zero-allocation adapters for Optim.OnceDifferentiable(f, g!, fg!, x0, F0)
struct _MLKRF{T<:AbstractFloat}
    ws::_MLKRWorkspace{T}
end
(a::_MLKRF{T})(L::AbstractMatrix{T}) where {T<:AbstractFloat} = a.ws(one(T), nothing, L)::T

struct _MLKRG!{T<:AbstractFloat}
    ws::_MLKRWorkspace{T}
end
function (a::_MLKRG!{T})(G::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T<:AbstractFloat}
    a.ws(nothing, G, L)
    return G
end

struct _MLKRFG!{T<:AbstractFloat}
    ws::_MLKRWorkspace{T}
end
(a::_MLKRFG!{T})(G::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T<:AbstractFloat} =
    a.ws(one(T), G, L)::T

function StatsAPI.fit(
    learner::MLKR,
    X::AbstractMatrix{S},
    y::AbstractVector{<:Real},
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
    if length(y) != n
        throw(DimensionMismatch(
            "Length of target vector y ($(length(y))) must match number of columns in X ($n).",
        ))
    end
    if !all(isfinite, X)
        throw(ArgumentError("Input matrix X must contain only finite values."))
    end
    if !all(isfinite, y)
        throw(ArgumentError("Target vector y must contain only finite values."))
    end

    r = _resolve_projection_rank(learner.n_components, learner.init, d)
    Xc = _center_matrix(X, T)
    yc = _center_vector(y, T)
    L0 = _init_linear_matrix(learner.init, Xc, r, learner.rng)

    ws = _MLKRWorkspace(Xc, yc, r)
    od = Optim.OnceDifferentiable(_MLKRF(ws), _MLKRG!(ws), _MLKRFG!(ws), L0, zero(T))
    opts = Optim.Options(;
        iterations=learner.max_iter,
        g_abstol=T(learner.tol),
        f_reltol=zero(T),
        x_abstol=zero(T),
    )

    alg = Optim.LBFGS(; alphaguess=Optim.LineSearches.InitialStatic(; alpha=one(T), scaled=true))
    res = Optim.optimize(od, L0, alg, opts)
    L_opt = Matrix{T}(Optim.minimizer(res))
    obj_val = T(Optim.minimum(res))
    n_iter = Int(Optim.iterations(res))
    conv = Bool(Optim.converged(res))

    M_sym = symmetrize!(L_opt' * L_opt)
    return MLKRModel{T}(L_opt, M_sym, obj_val, n_iter, conv)
end
