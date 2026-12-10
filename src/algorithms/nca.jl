"""
    NCA(;
        n_components=nothing,
        init=:auto,
        max_iter=100,
        tol=1e-5,
        rng=Random.default_rng(),
    )

Neighborhood Components Analysis (NCA) supervised metric learner (Goldberger et al.,
NeurIPS 2004).

Learns a linear projection ``L \\in \\mathbb{R}^{r \\times d}`` (inducing the Mahalanobis
matrix ``M = L^{\\top} L``) that maximizes the expected leave-one-out stochastic
nearest-neighbor classification accuracy in the projected Euclidean space.

# Mathematical Formulation
Given column-major data ``X \\in \\mathbb{R}^{d \\times n}`` with labels
``y_1, \\dots, y_n``, same-class neighbor sets ``C_i = \\{j \\neq i : y_j = y_i\\}``,
and embedded points ``z_i = L x_i \\in \\mathbb{R}^r`` (``Z = L X``), the stochastic
selection probabilities are

```math
p_{ij} = \\frac{\\exp(-\\|z_i - z_j\\|_2^2)}{\\sum_{k \\neq i} \\exp(-\\|z_i - z_k\\|_2^2)}
\\quad (j \\neq i), \\qquad p_{ii} = 0,
```

with per-sample classification probability ``p_i = \\sum_{j \\in C_i} p_{ij}``.
NCA maximizes the non-convex differentiable objective

```math
f(L) = \\sum_{i=1}^{n} p_i = \\sum_{i=1}^{n} \\sum_{j \\in C_i} p_{ij} \\in [0, n],
```

solved by minimizing ``-f(L)`` via `Optim.LBFGS`.

## Numerical Stability & BLAS-3 Gradient
1. **Column-wise log-sum-exp shift**: for each anchor ``i``, squared distances are shifted
   by ``m_i = \\min_{k \\neq i} \\|z_i - z_k\\|_2^2`` before exponentiation so that
   ``\\exp(m_i - d_{ki}) \\in (0, 1]`` and ``\\sum_{k \\neq i} \\exp(m_i - d_{ki}) \\ge 1``,
   preventing overflow/underflow at arbitrary feature scales and on duplicate points.
2. **Centering invariance**: ``f(L)`` depends solely on pairwise differences ``x_i - x_j``;
   ``X`` and ``Z`` are centered before forming Gram products to prevent catastrophic
   cancellation on uncentered or large-offset datasets.
3. **BLAS-3 analytical gradient**: defining ``A_{ij} = p_{ij}(p_i - \\mathbb{I}(y_i = y_j))``
   (``A_{ii} = 0``) and the symmetric matrix ``S = A + A^{\\top}``, the gradient satisfies

```math
\\nabla_L f(L) = 2 Z \\big(\\operatorname{Diag}(S \\mathbf{1}) - S\\big) X^{\\top},
\\qquad
\\nabla_L (-f(L)) = 2 Z \\big(S - \\operatorname{Diag}(S \\mathbf{1})\\big) X^{\\top}.
```

All working buffers (`Z`, `D2`/`W`, `P`, `ZW`, `z_norm2`, `p_vec`, `row_sum`) are
pre-allocated in a concrete workspace functor evaluated once per L-BFGS step (`only_fg!`)
with zero heap allocations per evaluation.

# Hyperparameters
- `n_components::Union{Nothing, Integer}=nothing`: target projection dimension `r`
  (`1 <= r <= d`). Defaults to `d` (or `size(init, 1)` when `init` is a matrix).
- `init::Union{Symbol, AbstractMatrix{<:Real}}=:auto`: initial projection `L0`:
  - `:auto`: `:lda` when `r <= min(d, C - 1)` and `n > C`, else `:pca` when `r < min(d, n)`,
    else `:identity`;
  - `:identity`: truncated identity matrix of size `(r, d)`;
  - `:pca`: top-`r` principal directions of centered `X`;
  - `:lda`: regularized Fisher linear discriminant directions;
  - `:random`: Gaussian matrix scaled by `1 / sqrt(d)` drawn from `rng`;
  - custom `AbstractMatrix` of size `(r, d)` (never mutated).
- `max_iter::Integer=100`: maximum number of L-BFGS iterations.
- `tol::Real=1e-5`: gradient infinity-norm tolerance (`g_abstol`) for L-BFGS.
- `rng::AbstractRNG=Random.default_rng()`: RNG used when `init === :random`.

# References
- J. Goldberger, S. Roweis, G. Hinton, and R. Salakhutdinov (2004).
  *Neighbourhood Components Analysis*.
  Advances in Neural Information Processing Systems 17 (NeurIPS 2004), pp. 513–520.

# Numerical Divergences from `metric-learn` (Python)
1. **Optimizer (`Optim.LBFGS` with unit-scaled initial step vs SciPy `L-BFGS-B`)**:
   Uses `Optim.LBFGS(; alphaguess=Optim.LineSearches.InitialStatic(; scaled=true))` so
   the first step length is scaled by `1 / ‖g_0‖` (matching Nocedal & Wright / L-BFGS-B),
   preventing immediate step-1 softmax saturation when `‖∇f(L_0)‖` is large. Because
   NCA is non-convex (and approaches integer plateaus as `‖L‖ → ∞` on separable data),
   different line-search paths can stop at different scales or local basins on separable
   sets, while converging to the same objective `f(L)` and rotation-invariant matrix
   ``M = L^{\\top} L`` at finite interior optima.
2. **Column-wise shift & centering**:
   Pre-centering `X` and `Z` plus column-wise shift ``m_i = \\min_{k \\neq i} d_{ki}``
   stabilizes both `Float32` and `Float64` evaluations across extreme data scales.
3. **Zero-allocation workspace**:
   `fg!` computes both objective and gradient in a single pass using BLAS-3 GEMMs and
   pre-allocated buffers, avoiding per-iteration heap allocations.
"""
struct NCA{
    NC<:Union{Nothing, Int},
    I<:Union{Symbol, AbstractMatrix{<:Real}},
    TL<:Real,
    R<:AbstractRNG,
} <: AbstractMetricLearner
    n_components::NC
    init::I
    max_iter::Int
    tol::TL
    rng::R

    function NCA(
        n_components::NC,
        init::I,
        max_iter::Int,
        tol::TL,
        rng::R,
    ) where {
        NC<:Union{Nothing, Int},
        I<:Union{Symbol, AbstractMatrix{<:Real}},
        TL<:Real,
        R<:AbstractRNG,
    }
        return new{NC, I, TL, R}(n_components, init, max_iter, tol, rng)
    end
end

function NCA(;
    n_components::Union{Nothing, Integer}=nothing,
    init::Union{Symbol, AbstractMatrix{<:Real}}=:auto,
    max_iter::Integer=100,
    tol::Real=1e-5,
    rng::AbstractRNG=Random.default_rng(),
)
    if init isa Symbol
        if init !== :auto && init !== :identity && init !== :pca &&
           init !== :lda && init !== :random
            throw(ArgumentError(
                "Unknown init :$init. Expected :auto, :identity, :pca, :lda, :random, or a matrix.",
            ))
        end
    else
        if size(init, 1) < 1 || size(init, 2) < 1
            throw(ArgumentError(
                "init matrix must be non-empty, got size $(size(init)).",
            ))
        end
        if !all(isfinite, init)
            throw(ArgumentError("init matrix must contain only finite values."))
        end
    end
    mi = Int(max_iter)
    if mi < 1
        throw(ArgumentError("max_iter must be >= 1, got $max_iter."))
    end
    if !isfinite(tol) || tol < zero(tol)
        throw(ArgumentError("tol must be finite and non-negative, got $tol."))
    end
    if isnothing(n_components)
        return NCA(nothing, init, mi, tol, rng)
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
        return NCA(nc, init, mi, tol, rng)
    end
end

"""
    NCAModel{T<:AbstractFloat} <: AbstractMetricModel

Fitted Mahalanobis metric model returned by `fit(::NCA, X, y)`.

Stores the learned projection matrix `L::Matrix{T}` of size `(r, d)` and its exact
symmetric positive semidefinite Mahalanobis matrix `M::Symmetric{T, Matrix{T}}`
(`M = Symmetric(L' * L)`), together with the final objective value `objective = f(L)`,
L-BFGS iteration count `n_iter`, and convergence status `converged`.
"""
struct NCAModel{T<:AbstractFloat} <: AbstractMetricModel
    L::Matrix{T}
    M::Symmetric{T, Matrix{T}}
    objective::T
    n_iter::Int
    converged::Bool
end

components(model::NCAModel) = model.L
mahalanobis_matrix(model::NCAModel) = model.M

function Base.show(io::IO, learner::NCA)
    init_desc = learner.init isa Symbol ? repr(learner.init) : "Matrix($(size(learner.init)))"
    print(
        io,
        "NCA(n_components=",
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

function Base.show(io::IO, model::NCAModel{T}) where {T}
    r, d = size(model.L)
    print(
        io,
        "NCAModel{",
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

# Pre-allocated callable workspace for zero-allocation objective & BLAS-3 gradient evaluation
struct _NCAWorkspace{T<:AbstractFloat}
    Xc::Matrix{T}         # (d, n) centered observations
    class_ids::Vector{Int} # (n,) integer class indices in 1:C
    Z::Matrix{T}          # (r, n) projected observations L * Xc
    D2::Matrix{T}         # (n, n) squared distances, reused as W = S - Diag(S * 1)
    P::Matrix{T}          # (n, n) column-major softmax probabilities P[j, i] = p_{i, j}
    ZW::Matrix{T}         # (r, n) buffer for Z * W
    z_norm2::Vector{T}    # (n,) squared norms ‖z_i‖₂²
    p_vec::Vector{T}      # (n,) per-sample probabilities p_i
    row_sum::Vector{T}    # (n,) row sums (S * 1)_i
end

function _NCAWorkspace(
    Xc::Matrix{T},
    class_ids::Vector{Int},
    r::Int,
) where {T<:AbstractFloat}
    n = size(Xc, 2)
    return _NCAWorkspace{T}(
        Xc,
        class_ids,
        Matrix{T}(undef, r, n),
        Matrix{T}(undef, n, n),
        Matrix{T}(undef, n, n),
        Matrix{T}(undef, r, n),
        Vector{T}(undef, n),
        Vector{T}(undef, n),
        Vector{T}(undef, n),
    )
end

"""
    (ws::_NCAWorkspace{T})(F, G, L)

Evaluate the negated NCA objective `-f(L)` and (when `G !== nothing`) its analytical
gradient `∇_L(-f(L)) = 2 * Z * (S - Diag(S * 1)) * Xc'` in-place using pre-allocated
BLAS-3 buffers with zero heap allocations.
"""
function (ws::_NCAWorkspace{T})(
    F,
    G,
    L::AbstractMatrix{T},
) where {T<:AbstractFloat}
    Xc = ws.Xc
    class_ids = ws.class_ids
    Z = ws.Z
    D2 = ws.D2
    P = ws.P
    ZW = ws.ZW
    z_norm2 = ws.z_norm2
    p_vec = ws.p_vec
    row_sum = ws.row_sum

    r, n = size(Z)

    # 1. Project: Z = L * Xc  (r × n)
    mul!(Z, L, Xc)

    # Center Z across columns to prevent catastrophic cancellation in Gram distances
    # (invariant for both pairwise distances and Z * W * Xc' since W * 1 = 0)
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

    # 2. Pairwise squared distances D2[j, i] = ‖z_j - z_i‖₂² via BLAS-3 Z' * Z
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

    # 3. Column-wise log-sum-exp softmax: P[k, i] = p_{i, k} (k != i), P[i, i] = 0
    # Flush subnormal/underflow exponents (Δ < log(floatmin(T) * n)) directly to 0:
    # skipped terms are < n * floatmin(T) << eps(T)^2 (zero precision loss) and avoid
    # IEEE-754 subnormal penalties in exp and subsequent BLAS/loop arithmetic.
    exp_cutoff = log(floatmin(T) * T(n))
    f_val = zero(T)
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
            if k == i
                P[k, i] = zero(T)
            else
                Δ = m_i - D2[k, i]
                e = Δ < exp_cutoff ? zero(T) : exp(Δ)
                P[k, i] = e
                denom += e
            end
        end

        inv_denom = inv(denom)
        ci = class_ids[i]
        pi_val = zero(T)
        for k in 1:n
            pk = P[k, i] * inv_denom
            P[k, i] = pk
            if class_ids[k] == ci
                pi_val += pk
            end
        end
        p_vec[i] = pi_val
        f_val += pi_val
    end

    # 4. Analytical gradient for minimization: ∇_L(-f) = 2 * Z * (S - Diag(S * 1)) * Xc'
    if !isnothing(G)
        W = D2 # reuse D2 buffer for W = S - Diag(S * 1)
        fill!(row_sum, zero(T))
        @inbounds for j in 1:n
            cj = class_ids[j]
            pj = p_vec[j]
            W[j, j] = zero(T)
            for i in (j + 1):n
                same = class_ids[i] == cj ? one(T) : zero(T)
                # A_{ij} = p_{ij}(p_i - same) = P[j, i]*(p_i - same)
                # A_{ji} = p_{ji}(p_j - same) = P[i, j]*(p_j - same)
                sij = P[j, i] * (p_vec[i] - same) + P[i, j] * (pj - same)
                W[i, j] = sij
                W[j, i] = sij
                row_sum[i] += sij
                row_sum[j] += sij
            end
        end
        @inbounds for i in 1:n
            W[i, i] = -row_sum[i]
        end

        # G = 2 * (Z * W) * Xc'
        mul!(ZW, Z, W)
        mul!(G, ZW, Xc', T(2), zero(T))
    end

    if !isnothing(F)
        return -f_val
    end
    return nothing
end

# Concrete zero-allocation adapters for Optim's exported OnceDifferentiable(f, g!, fg!, x0, F0)
struct _NCAF{T<:AbstractFloat}
    ws::_NCAWorkspace{T}
end
(a::_NCAF{T})(L::AbstractMatrix{T}) where {T<:AbstractFloat} = a.ws(one(T), nothing, L)::T

struct _NCAG!{T<:AbstractFloat}
    ws::_NCAWorkspace{T}
end
function (a::_NCAG!{T})(G::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T<:AbstractFloat}
    a.ws(nothing, G, L)
    return G
end

struct _NCAFG!{T<:AbstractFloat}
    ws::_NCAWorkspace{T}
end
(a::_NCAFG!{T})(G::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T<:AbstractFloat} =
    a.ws(one(T), G, L)::T

function _encode_labels(y::AbstractVector)::Tuple{Vector{Int}, Int}
    n = length(y)
    label_to_id = Dict{eltype(y), Int}()
    class_ids = Vector{Int}(undef, n)
    n_classes = 0
    @inbounds for i in 1:n
        lbl = y[i]
        cid = get(label_to_id, lbl, 0)
        if cid == 0
            n_classes += 1
            cid = n_classes
            label_to_id[lbl] = cid
        end
        class_ids[i] = cid
    end
    return (class_ids, n_classes)
end

function _center_matrix(X::AbstractMatrix{<:Real}, ::Type{T})::Matrix{T} where {T<:AbstractFloat}
    d, n = size(X)
    μ = zeros(T, d)
    inv_n = inv(T(n))
    @inbounds for j in 1:n
        for i in 1:d
            μ[i] += T(X[i, j])
        end
    end
    @inbounds for i in 1:d
        μ[i] *= inv_n
    end
    Xc = Matrix{T}(undef, d, n)
    @inbounds for j in 1:n
        for i in 1:d
            Xc[i, j] = T(X[i, j]) - μ[i]
        end
    end
    return Xc
end

function _init_identity(r::Int, d::Int, ::Type{T})::Matrix{T} where {T<:AbstractFloat}
    L0 = zeros(T, r, d)
    @inbounds for i in 1:min(r, d)
        L0[i, i] = one(T)
    end
    return L0
end

function _init_pca(Xc::Matrix{T}, r::Int)::Matrix{T} where {T<:AbstractFloat}
    d, n = size(Xc)
    F = svd(Xc; full=(r > n))
    L0 = Matrix{T}(undef, r, d)
    @inbounds for j in 1:d
        for i in 1:r
            L0[i, j] = F.U[j, i]
        end
    end
    return L0
end

function _init_lda(
    Xc::Matrix{T},
    class_ids::Vector{Int},
    n_classes::Int,
    r::Int,
)::Matrix{T} where {T<:AbstractFloat}
    d, n = size(Xc)
    # Class means (on already globally centered Xc) and counts
    counts = zeros(Int, n_classes)
    means = zeros(T, d, n_classes)
    @inbounds for j in 1:n
        c = class_ids[j]
        counts[c] += 1
        for i in 1:d
            means[i, c] += Xc[i, j]
        end
    end
    @inbounds for c in 1:n_classes
        inv_nc = inv(T(counts[c]))
        for i in 1:d
            means[i, c] *= inv_nc
        end
    end

    # Within-class residuals Xw (d × n) and weighted between-class matrix Xb (d × C)
    Xw = Matrix{T}(undef, d, n)
    @inbounds for j in 1:n
        c = class_ids[j]
        for i in 1:d
            Xw[i, j] = Xc[i, j] - means[i, c]
        end
    end
    Xb = Matrix{T}(undef, d, n_classes)
    @inbounds for c in 1:n_classes
        w = sqrt(T(counts[c]))
        for i in 1:d
            Xb[i, c] = means[i, c] * w
        end
    end

    # Regularized whitening via full SVD of Xw: Σ_w = (1/(n - C)) Xw Xw' + λ_reg I
    dof_w = max(n - n_classes, 1)
    inv_sqrt_dof = inv(sqrt(T(dof_w)))
    rmul!(Xw, inv_sqrt_dof)
    Fw = svd(Xw; full=true)
    Uw = Fw.U
    sw = Fw.S
    p_w = length(sw)
    if p_w == 0 || sw[1]^2 <= eps(T)
        return _init_pca(Xc, r)
    end
    reg = T(1e-4) * sw[1]^2

    # Diagonal whitening inverse square roots in full d-dimensional Uw basis
    inv_std = Vector{T}(undef, d)
    @inbounds for i in 1:d
        var_i = i <= p_w ? sw[i]^2 : zero(T)
        inv_std[i] = inv(sqrt(var_i + reg))
    end

    # Whitened between-class matrix: Bw = Diag(inv_std) * Uw' * Xb  (d × C)
    Bw = Uw' * Xb
    @inbounds for c in 1:n_classes
        for i in 1:d
            Bw[i, c] *= inv_std[i]
        end
    end

    Fb = svd(Bw; full=(r > n_classes))
    # Map top-r left singular vectors back to input space: L0 = Fb.U[:, 1:r]' * Diag(inv_std) * Uw'
    Q = Matrix{T}(undef, r, d)
    @inbounds for j in 1:d
        s_j = inv_std[j]
        for i in 1:r
            Q[i, j] = Fb.U[j, i] * s_j
        end
    end
    L0 = Q * Uw'
    return L0
end

function _init_nca_matrix(
    init::Symbol,
    Xc::Matrix{T},
    class_ids::Vector{Int},
    n_classes::Int,
    r::Int,
    rng::AbstractRNG,
)::Matrix{T} where {T<:AbstractFloat}
    d, n = size(Xc)
    mode = if init === :auto
        if r <= min(d, n_classes - 1) && n > n_classes
            :lda
        elseif r < min(d, n)
            :pca
        else
            :identity
        end
    else
        init
    end

    if mode === :identity
        return _init_identity(r, d, T)
    elseif mode === :pca
        return _init_pca(Xc, r)
    elseif mode === :lda
        if n_classes >= 2 && n > n_classes
            return _init_lda(Xc, class_ids, n_classes, r)
        else
            return _init_pca(Xc, r)
        end
    elseif mode === :random
        scale = inv(sqrt(T(d)))
        L0 = randn(rng, T, r, d)
        rmul!(L0, scale)
        return L0
    else
        throw(ArgumentError(
            "Unknown init :$init. Expected :auto, :identity, :pca, :lda, :random, or a matrix.",
        ))
    end
end

function _init_nca_matrix(
    init::AbstractMatrix{<:Real},
    Xc::Matrix{T},
    ::Vector{Int},
    ::Int,
    r::Int,
    ::AbstractRNG,
)::Matrix{T} where {T<:AbstractFloat}
    d = size(Xc, 1)
    if size(init, 1) != r || size(init, 2) != d
        throw(DimensionMismatch(
            "init matrix has size $(size(init)), expected ($r, $d).",
        ))
    end
    L0 = Matrix{T}(undef, r, d)
    @inbounds for j in 1:d
        for i in 1:r
            L0[i, j] = T(init[i, j])
        end
    end
    return L0
end

function _resolve_nca_rank(
    ::Nothing,
    ::Symbol,
    d::Int,
)::Int
    return d
end

function _resolve_nca_rank(
    ::Nothing,
    init::AbstractMatrix{<:Real},
    d::Int,
)::Int
    r = size(init, 1)
    if r < 1 || r > d
        throw(ArgumentError(
            "init matrix row count ($r) must satisfy 1 <= r <= d ($d).",
        ))
    end
    return r
end

function _resolve_nca_rank(
    n_components::Int,
    ::Union{Symbol, AbstractMatrix{<:Real}},
    d::Int,
)::Int
    if n_components > d
        throw(ArgumentError(
            "n_components ($n_components) cannot exceed number of features d ($d).",
        ))
    end
    return n_components
end

function StatsAPI.fit(
    learner::NCA,
    X::AbstractMatrix{S},
    y::AbstractVector,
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
            "Length of label vector y ($(length(y))) must match number of columns in X ($n).",
        ))
    end
    if !all(isfinite, X)
        throw(ArgumentError("Input matrix X must contain only finite values."))
    end

    r = _resolve_nca_rank(learner.n_components, learner.init, d)
    class_ids, n_classes = _encode_labels(y)
    Xc = _center_matrix(X, T)
    L0 = _init_nca_matrix(learner.init, Xc, class_ids, n_classes, r, learner.rng)

    ws = _NCAWorkspace(Xc, class_ids, r)
    od = Optim.OnceDifferentiable(_NCAF(ws), _NCAG!(ws), _NCAFG!(ws), L0, zero(T))
    opts = Optim.Options(;
        iterations=learner.max_iter,
        g_abstol=T(learner.tol),
        f_reltol=zero(T),
        x_abstol=zero(T),
    )

    alg = Optim.LBFGS(; alphaguess=Optim.LineSearches.InitialStatic(; alpha=one(T), scaled=true))
    res = Optim.optimize(od, L0, alg, opts)
    L_opt = Matrix{T}(Optim.minimizer(res))
    obj_val = -T(Optim.minimum(res))
    n_iter = Int(Optim.iterations(res))
    conv = Bool(Optim.converged(res))

    M_sym = symmetrize!(L_opt' * L_opt)
    return NCAModel{T}(L_opt, M_sym, obj_val, n_iter, conv)
end
