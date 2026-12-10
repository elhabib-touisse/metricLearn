"""
    LMNN(;
        n_neighbors=3,
        n_components=nothing,
        init=:auto,
        min_iter=50,
        max_iter=1000,
        learn_rate=1e-7,
        regularization=0.5,
        convergence_tol=1e-3,
        rng=Random.default_rng(),
    )

Large Margin Nearest Neighbor (LMNN) supervised metric learner (Weinberger & Saul,
JMLR 2009).

Learns a linear projection ``L \\in \\mathbb{R}^{r \\times d}`` (inducing the PSD
Mahalanobis matrix ``M = L^{\\top} L``) so that each observation's `n_neighbors`
same-class target neighbors lie closer than differently-labeled impostors by a unit
margin.

# Mathematical Formulation
Given column-major observations ``X \\in \\mathbb{R}^{d \\times n}`` and labels
``y_1, \\dots, y_n``, for each observation ``i`` let ``j \\rightsquigarrow i`` denote its
`n_neighbors` closest same-class Euclidean neighbors (fixed prior to optimization).
With trade-off weight ``\\mu = \\text{regularization} \\in [0, 1]`` (default ``0.5``),
LMNN minimizes the pull + push hinge objective (Weinberger & Saul, JMLR 2009, Eq. 11):

```math
\\varepsilon(L) =
(1 - \\mu) \\sum_{i=1}^{n} \\sum_{j \\rightsquigarrow i} \\|L(x_i - x_j)\\|_2^2
+ \\mu \\sum_{i=1}^{n} \\sum_{j \\rightsquigarrow i} \\sum_{l:\\, y_l \\neq y_i}
\\left[1 + \\|L(x_i - x_j)\\|_2^2 - \\|L(x_i - x_l)\\|_2^2\\right]_+,
```

where ``[z]_+ = \\max(0, z)``. Larger ``\\mu`` emphasizes pushing impostors outside the
margin; smaller ``\\mu`` emphasizes pulling target neighbors closer (at ``\\mu = 0.5``,
pull and push receive equal weight).

Defining the active impostor set
``\\mathcal{N}(L) = \\{(i, j, l) : j \\rightsquigarrow i,\\; y_l \\neq y_i,\\;
1 + \\|L(x_i - x_j)\\|_2^2 - \\|L(x_i - x_l)\\|_2^2 > 0\\}`` and the symmetric matrix

```math
G_M = (1 - \\mu) \\sum_{i, j \\rightsquigarrow i} C_{ij}
    + \\mu \\sum_{(i, j, l) \\in \\mathcal{N}(L)} (C_{ij} - C_{il}),
\\qquad C_{ab} = (x_a - x_b)(x_a - x_b)^{\\top},
```

a subgradient of ``\\varepsilon`` with respect to ``L`` is ``\\nabla_L \\varepsilon(L) = 2 L G_M``.

## Algorithmic & Numerical Details
- **BLAS-3 distance evaluation**: squared distances ``D_2[l, i] = \\|z_l - z_i\\|_2^2`` are
  computed via ``Z^{\\top} Z`` on centered ``Z`` with negative roundoff truncated to
  ``0``.
- **Incremental symmetric gradient ``G_M``**: active impostor counts are tracked per
  target pair `(t, i)` and per impostor pair `(l, i)`. Accepted steps update ``G_M``
  incrementally in-place via symmetric rank-1 updates (`BLAS.syr!`) on entering/leaving
  pairs only, with periodic full BLAS-3 Laplacian recomputation (every 50 accepted steps)
  to eliminate floating-point accumulation drift.
- **Adaptive step size (bold driver)**: candidate steps ``L_{\\text{cand}} = L - \\eta G_L``
  are accepted when the objective does not increase (growing ``\\eta \\leftarrow 1.01 \\eta``)
  and rejected otherwise without mutating ``L`` or ``G_M`` (halving
  ``\\eta \\leftarrow 0.5 \\eta``), guaranteeing monotonic objective descent.
- **Target-neighbor requirement**: every class must contain at least `n_neighbors + 1`
  observations so each sample has `n_neighbors` distinct same-class target neighbors
  without self-edges.

# Hyperparameters
- `n_neighbors::Integer=3`: number of same-class target neighbors per observation (`>= 1`).
- `n_components::Union{Nothing, Integer}=nothing`: target projection dimension `r`
  (`1 <= r <= d`). Defaults to `d` (or `size(init, 1)` when `init` is a matrix).
- `init::Union{Symbol, AbstractMatrix{<:Real}}=:auto`: linear initialization (`:auto`,
  `:identity`, `:pca`, `:lda`, `:random`, or a custom `(r, d)` matrix).
- `min_iter::Integer=50`: minimum iterations before checking `convergence_tol`.
- `max_iter::Integer=1000`: maximum subgradient iterations.
- `learn_rate::Real=1e-7`: initial bold-driver step size (`> 0`).
- `regularization::Real=0.5`: pull/push trade-off ``\\mu \\in [0, 1]`` in
  ``(1 - \\mu) \\varepsilon_{\\text{pull}} + \\mu \\varepsilon_{\\text{push}}``.
- `convergence_tol::Real=1e-3`: absolute objective-change threshold after `min_iter`.
- `rng::AbstractRNG=Random.default_rng()`: RNG used when `init === :random`.

# References
- K. Q. Weinberger and L. K. Saul (2009).
  *Distance Metric Learning for Large Margin Nearest Neighbor Classification*.
  Journal of Machine Learning Research, 10, 207–244.

# Numerical Divergences from `metric-learn` (Python)
1. **Pull/push weighting convention (`regularization = μ`)**:
   Follows Weinberger & Saul (JMLR 2009, Eq. 11) directly:
   ``\\varepsilon(L) = (1 - \\mu) \\varepsilon_{\\text{pull}}(L) + \\mu \\varepsilon_{\\text{push}}(L)``
   (larger ``\\mu`` emphasizes push). In `metric-learn` 0.7.0, the parameter is inverted
   (``\\text{reg} \\cdot \\varepsilon_{\\text{pull}} + (1 - \\text{reg}) \\cdot \\varepsilon_{\\text{push}}``);
   both coincide at the default ``0.5`` and match via ``\\text{reg}_{\\text{py}} = 1 - \\mu``.
2. **Strict monotonic bold-driver backtracking**:
   Rejected steps (`obj_cand > obj`) revert to the previous iterate without modifying
   `L` or `G_M` before halving `η`, guaranteeing ``\\varepsilon(L_{t+1}) \\le \\varepsilon(L_t)``.
3. **Periodic full BLAS-3 refresh of `G_M`**:
   Incremental rank-1 updates are refreshed via exact BLAS-3 Laplacian recomputation
   every 50 accepted steps to prevent floating-point cancellation drift over long runs.
4. **Strict `n_neighbors + 1` class-size check**:
   Requires every class to have at least `n_neighbors + 1` samples (excluding self-edges)
   and at least 2 distinct classes.
5. **Precision genericity**:
   All internal workspaces (`Z`, `D2`, `GM`, `GL`, `L_cand`, `v`) preserve
   `T = float(eltype(X))` (`Float32` and `Float64`) with zero hot-loop allocations.
"""
struct LMNN{
    NC<:Union{Nothing, Int},
    I<:Union{Symbol, AbstractMatrix{<:Real}},
    LR<:Real,
    RG<:Real,
    CT<:Real,
    R<:AbstractRNG,
} <: AbstractMetricLearner
    n_neighbors::Int
    n_components::NC
    init::I
    min_iter::Int
    max_iter::Int
    learn_rate::LR
    regularization::RG
    convergence_tol::CT
    rng::R

    function LMNN(
        n_neighbors::Int,
        n_components::NC,
        init::I,
        min_iter::Int,
        max_iter::Int,
        learn_rate::LR,
        regularization::RG,
        convergence_tol::CT,
        rng::R,
    ) where {
        NC<:Union{Nothing, Int},
        I<:Union{Symbol, AbstractMatrix{<:Real}},
        LR<:Real,
        RG<:Real,
        CT<:Real,
        R<:AbstractRNG,
    }
        return new{NC, I, LR, RG, CT, R}(
            n_neighbors,
            n_components,
            init,
            min_iter,
            max_iter,
            learn_rate,
            regularization,
            convergence_tol,
            rng,
        )
    end
end

function LMNN(;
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
    k = Int(n_neighbors)
    if k < 1
        throw(ArgumentError("n_neighbors must be >= 1, got $n_neighbors."))
    end
    _validate_linear_init(init)
    mi_min = Int(min_iter)
    if mi_min < 0
        throw(ArgumentError("min_iter must be >= 0, got $min_iter."))
    end
    mi_max = Int(max_iter)
    if mi_max < 1
        throw(ArgumentError("max_iter must be >= 1, got $max_iter."))
    end
    if !isfinite(learn_rate) || learn_rate <= zero(learn_rate)
        throw(ArgumentError("learn_rate must be finite and strictly positive, got $learn_rate."))
    end
    if !isfinite(regularization) || regularization < zero(regularization) ||
       regularization > one(regularization)
        throw(ArgumentError(
            "regularization must lie in [0, 1], got $regularization.",
        ))
    end
    if !isfinite(convergence_tol) || convergence_tol < zero(convergence_tol)
        throw(ArgumentError(
            "convergence_tol must be finite and non-negative, got $convergence_tol.",
        ))
    end
    if isnothing(n_components)
        return LMNN(k, nothing, init, mi_min, mi_max, learn_rate, regularization, convergence_tol, rng)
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
        return LMNN(k, nc, init, mi_min, mi_max, learn_rate, regularization, convergence_tol, rng)
    end
end

"""
    LMNNModel{T<:AbstractFloat} <: AbstractMetricModel

Fitted Mahalanobis metric model returned by `fit(::LMNN, X, y)`.

Stores the learned projection matrix `L::Matrix{T}` of size `(r, d)` and its exact
symmetric positive semidefinite Mahalanobis matrix `M::Symmetric{T, Matrix{T}}`
(`M = Symmetric(L' * L)`), together with the final objective value `objective`,
iteration count `n_iter`, and convergence flag `converged`.
"""
struct LMNNModel{T<:AbstractFloat} <: AbstractMetricModel
    L::Matrix{T}
    M::Symmetric{T, Matrix{T}}
    objective::T
    n_iter::Int
    converged::Bool
end

components(model::LMNNModel) = model.L
mahalanobis_matrix(model::LMNNModel) = model.M

function Base.show(io::IO, learner::LMNN)
    init_desc = learner.init isa Symbol ? repr(learner.init) : "Matrix($(size(learner.init)))"
    print(
        io,
        "LMNN(n_neighbors=",
        learner.n_neighbors,
        ", n_components=",
        learner.n_components,
        ", init=",
        init_desc,
        ", regularization=",
        learner.regularization,
        ", learn_rate=",
        learner.learn_rate,
        ", max_iter=",
        learner.max_iter,
        ")",
    )
end

function Base.show(io::IO, model::LMNNModel{T}) where {T}
    r, d = size(model.L)
    print(
        io,
        "LMNNModel{",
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

function _find_target_neighbors(
    Xc::Matrix{T},
    class_ids::Vector{Int},
    n_classes::Int,
    k::Int,
)::Matrix{Int} where {T<:AbstractFloat}
    d, n = size(Xc)
    if n_classes < 2
        throw(ArgumentError(
            "LMNN requires at least 2 distinct classes, got $n_classes.",
        ))
    end

    groups = [Int[] for _ in 1:n_classes]
    @inbounds for i in 1:n
        push!(groups[class_ids[i]], i)
    end

    min_count = minimum(length, groups)
    if min_count < k + 1
        throw(ArgumentError(
            "Every class must contain at least n_neighbors + 1 = $(k + 1) samples; smallest class has $min_count.",
        ))
    end

    targets = Matrix{Int}(undef, k, n)
    for c in 1:n_classes
        idx = groups[c]
        nc = length(idx)
        Xsub = Matrix{T}(undef, d, nc)
        @inbounds for a in 1:nc
            col = idx[a]
            for q in 1:d
                Xsub[q, a] = Xc[q, col]
            end
        end

        xnorm2 = Vector{T}(undef, nc)
        @inbounds for a in 1:nc
            s = zero(T)
            for q in 1:d
                xq = Xsub[q, a]
                s += xq * xq
            end
            xnorm2[a] = s
        end

        Dc = Matrix{T}(undef, nc, nc)
        mul!(Dc, Xsub', Xsub)
        @inbounds for a in 1:nc
            xa2 = xnorm2[a]
            for b in 1:nc
                if b == a
                    Dc[b, a] = typemax(T)
                else
                    val = xnorm2[b] + xa2 - T(2) * Dc[b, a]
                    Dc[b, a] = val > zero(T) ? val : zero(T)
                end
            end
        end

        perm = Vector{Int}(undef, nc)
        @inbounds for a in 1:nc
            col_view = @view Dc[:, a]
            partialsortperm!(perm, col_view, 1:k)
            i = idx[a]
            for t in 1:k
                targets[t, i] = idx[perm[t]]
            end
        end
    end

    return targets
end

# Pre-allocated workspace for zero-allocation LMNN subgradient descent
struct _LMNNWorkspace{T<:AbstractFloat}
    Xc::Matrix{T}           # (d, n) centered observations
    class_ids::Vector{Int}  # (n,) integer class IDs in 1:C
    targets::Matrix{Int}    # (k, n) fixed same-class target neighbors
    Z::Matrix{T}            # (r, n) projected observations L * Xc
    D2::Matrix{T}           # (n, n) squared projected distances (reused as Λ for full G_M)
    z_norm2::Vector{T}      # (n,) squared norms of Z columns
    d_target::Vector{T}     # (k,) scratch target distances for anchor i
    L_cand::Matrix{T}       # (r, d) candidate iterate L - η * GL
    GL::Matrix{T}           # (r, d) gradient 2 * L * GM
    GM::Matrix{T}           # (d, d) symmetric gradient matrix ∇_M ε(M)
    XΛ::Matrix{T}           # (d, n) scratch buffer for Xc * Λ
    v::Vector{T}            # (d,) difference vector for incremental rank-1 updates
    tcount_a::Matrix{Int}   # (k, n) active impostor counts per target pair (double-buffered)
    tcount_b::Matrix{Int}   # (k, n)
    icount_a::Matrix{Int32} # (n, n) active target counts per impostor pair (double-buffered)
    icount_b::Matrix{Int32} # (n, n)
end

function _LMNNWorkspace(
    Xc::Matrix{T},
    class_ids::Vector{Int},
    targets::Matrix{Int},
    r::Int,
) where {T<:AbstractFloat}
    d, n = size(Xc)
    k = size(targets, 1)
    return _LMNNWorkspace{T}(
        Xc,
        class_ids,
        targets,
        Matrix{T}(undef, r, n),
        Matrix{T}(undef, n, n),
        Vector{T}(undef, n),
        Vector{T}(undef, k),
        Matrix{T}(undef, r, d),
        Matrix{T}(undef, r, d),
        zeros(T, d, d),
        Matrix{T}(undef, d, n),
        Vector{T}(undef, d),
        zeros(Int, k, n),
        zeros(Int, k, n),
        zeros(Int32, n, n),
        zeros(Int32, n, n),
    )
end

"""
    _lmnn_eval_active!(ws, L, μ, cur_tcount, cur_icount) -> Tuple{T, Int}

Compute projected squared distances `D2` via BLAS-3 (truncating negative roundoff to 0),
detect all active impostor triplets, populate `(cur_tcount, cur_icount)`, and return
`(objective, n_active_triplets)` with zero heap allocations.
"""
function _lmnn_eval_active!(
    ws::_LMNNWorkspace{T},
    L::AbstractMatrix{T},
    μ::T,
    cur_tcount::Matrix{Int},
    cur_icount::Matrix{Int32},
)::Tuple{T, Int} where {T<:AbstractFloat}
    Xc = ws.Xc
    class_ids = ws.class_ids
    targets = ws.targets
    Z = ws.Z
    D2 = ws.D2
    z_norm2 = ws.z_norm2
    d_target = ws.d_target

    r, n = size(Z)
    k = size(targets, 1)

    # 1. Z = L * Xc, centered across columns to avoid Gram cancellation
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

    # 2. Pairwise squared distances D2[l, i] = max(‖z_l - z_i‖₂², 0) via BLAS-3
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
        for l in 1:n
            if l == i
                D2[l, i] = zero(T)
            else
                val = z_norm2[l] + zi2 - T(2) * D2[l, i]
                D2[l, i] = val > zero(T) ? val : zero(T)
            end
        end
    end

    # 3. Evaluate pull + push objective and record active target/impostor counts
    pull_loss = zero(T)
    push_loss = zero(T)
    n_active = 0
    @inbounds for i in 1:n
        ci = class_ids[i]
        d_max = zero(T)
        for t in 1:k
            j = targets[t, i]
            dij = D2[j, i]
            d_target[t] = dij
            cur_tcount[t, i] = 0
            pull_loss += dij
            if dij > d_max
                d_max = dij
            end
        end
        margin_cap = d_max + one(T)

        for l in 1:n
            if class_ids[l] == ci
                cur_icount[l, i] = Int32(0)
                continue
            end
            dil = D2[l, i]
            if dil >= margin_cap
                cur_icount[l, i] = Int32(0)
                continue
            end
            ic = Int32(0)
            for t in 1:k
                margin = one(T) + d_target[t] - dil
                if margin > zero(T)
                    ic += Int32(1)
                    cur_tcount[t, i] += 1
                    push_loss += margin
                    n_active += 1
                end
            end
            cur_icount[l, i] = ic
        end
    end

    obj = (one(T) - μ) * pull_loss + μ * push_loss
    return (obj, n_active)
end

"""
    _lmnn_recompute_GM!(ws, μ, tcount, icount)

Recompute the exact symmetric gradient matrix `GM = ∇_M ε(M)` from scratch via a BLAS-3
graph-Laplacian factorization `GM = Xc * Λ * Xc'` (reusing `ws.D2` as `Λ`) with zero
heap allocations.
"""
function _lmnn_recompute_GM!(
    ws::_LMNNWorkspace{T},
    μ::T,
    tcount::Matrix{Int},
    icount::Matrix{Int32},
) where {T<:AbstractFloat}
    Xc = ws.Xc
    targets = ws.targets
    Λ = ws.D2 # safe to reuse D2 buffer once active counts are stored
    XΛ = ws.XΛ
    GM = ws.GM
    n = size(Xc, 2)
    k = size(targets, 1)
    one_minus_μ = one(T) - μ

    fill!(Λ, zero(T))
    @inbounds for i in 1:n
        for t in 1:k
            j = targets[t, i]
            w = one_minus_μ + μ * T(tcount[t, i])
            Λ[i, i] += w
            Λ[j, j] += w
            Λ[i, j] -= w
            Λ[j, i] -= w
        end
        for l in 1:n
            ic = icount[l, i]
            if ic != Int32(0)
                w = μ * T(ic)
                Λ[i, i] -= w
                Λ[l, l] -= w
                Λ[i, l] += w
                Λ[l, i] += w
            end
        end
    end

    mul!(XΛ, Xc, Λ)
    mul!(GM, XΛ, Xc')
    symmetrize!(GM)
    return GM
end

"""
    _lmnn_update_GM_incremental!(ws, μ, prev_tcount, cur_tcount, prev_icount, cur_icount) -> Int

Incrementally update `ws.GM` in-place via symmetric rank-1 updates (`BLAS.syr!` on the
upper triangle, mirrored with `copytri!`) for entering and leaving impostor triplets only.
Returns the number of rank-1 updates applied, with zero heap allocations.
"""
function _lmnn_update_GM_incremental!(
    ws::_LMNNWorkspace{T},
    μ::T,
    prev_tcount::Matrix{Int},
    cur_tcount::Matrix{Int},
    prev_icount::Matrix{Int32},
    cur_icount::Matrix{Int32},
)::Int where {T<:AbstractFloat}
    iszero(μ) && return 0
    Xc = ws.Xc
    targets = ws.targets
    GM = ws.GM
    v = ws.v
    d, n = size(Xc)
    k = size(targets, 1)
    n_updates = 0

    @inbounds for i in 1:n
        for t in 1:k
            Δtc = cur_tcount[t, i] - prev_tcount[t, i]
            if Δtc != 0
                j = targets[t, i]
                for q in 1:d
                    v[q] = Xc[q, i] - Xc[q, j]
                end
                _sym_rank1_update!(GM, μ * T(Δtc), v)
                n_updates += 1
            end
        end
        for l in 1:n
            Δic = Int(cur_icount[l, i]) - Int(prev_icount[l, i])
            if Δic != 0
                for q in 1:d
                    v[q] = Xc[q, i] - Xc[q, l]
                end
                _sym_rank1_update!(GM, -μ * T(Δic), v)
                n_updates += 1
            end
        end
    end

    if n_updates > 0
        LinearAlgebra.copytri!(GM, 'U')
    end
    return n_updates
end

function _lmnn_optimize!(
    L::Matrix{T},
    ws::_LMNNWorkspace{T},
    μ::T,
    η0::T,
    min_iter::Int,
    max_iter::Int,
    convergence_tol::T;
    refresh_every::Int=50,
)::Tuple{T, Int, Bool} where {T<:AbstractFloat}
    L_cand = ws.L_cand
    GL = ws.GL
    GM = ws.GM

    prev_tc = ws.tcount_a
    cur_tc = ws.tcount_b
    prev_ic = ws.icount_a
    cur_ic = ws.icount_b

    # Initial active set and exact BLAS-3 G_M
    obj, _ = _lmnn_eval_active!(ws, L, μ, prev_tc, prev_ic)
    _lmnn_recompute_GM!(ws, μ, prev_tc, prev_ic)

    η = η0
    η_min = floatmin(T) * T(16)
    η_max = T(1e10)
    r, d = size(L)

    converged = false
    n_iter = 0
    accepted_steps = 0

    for iter in 1:max_iter
        n_iter = iter

        # Subgradient G_L = 2 * L * G_M
        mul!(GL, L, GM, T(2), zero(T))

        # Check zero subgradient (exact stationary point / no pull or push forces)
        grad_max = zero(T)
        @inbounds for idx in eachindex(GL)
            ag = abs(GL[idx])
            if ag > grad_max
                grad_max = ag
            end
        end
        if iszero(grad_max)
            converged = true
            break
        end

        # Candidate step L_cand = L - η * GL
        @inbounds for j in 1:d
            for i in 1:r
                L_cand[i, j] = L[i, j] - η * GL[i, j]
            end
        end

        obj_cand, _ = _lmnn_eval_active!(ws, L_cand, μ, cur_tc, cur_ic)
        tol_accept = T(4) * eps(T) * max(one(T), abs(obj))

        if isfinite(obj_cand) && obj_cand <= obj + tol_accept
            Δobj = obj - obj_cand
            copyto!(L, L_cand)
            obj = obj_cand
            accepted_steps += 1

            # Update G_M incrementally, with periodic full BLAS-3 refresh against float drift
            if refresh_every > 0 && accepted_steps % refresh_every == 0
                _lmnn_recompute_GM!(ws, μ, cur_tc, cur_ic)
            else
                _lmnn_update_GM_incremental!(ws, μ, prev_tc, cur_tc, prev_ic, cur_ic)
            end
            prev_tc, cur_tc = cur_tc, prev_tc
            prev_ic, cur_ic = cur_ic, prev_ic

            η = min(η * T(1.01), η_max)

            if iter >= min_iter && abs(Δobj) <= convergence_tol
                converged = true
                break
            end
        else
            # Reject step (keep L, GM, prev_tc, prev_ic intact) and halve step size
            η *= T(0.5)
            if !(η > η_min)
                converged = true
                break
            end
        end
    end

    return (obj, n_iter, converged)
end

function StatsAPI.fit(
    learner::LMNN,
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

    r = _resolve_projection_rank(learner.n_components, learner.init, d)
    class_ids, n_classes = _encode_labels(y)
    Xc = _center_matrix(X, T)
    targets = _find_target_neighbors(Xc, class_ids, n_classes, learner.n_neighbors)
    L = _init_linear_matrix(learner.init, Xc, class_ids, n_classes, r, learner.rng)

    ws = _LMNNWorkspace(Xc, class_ids, targets, r)
    μ = T(learner.regularization)
    η0 = T(learner.learn_rate)
    conv_tol = T(learner.convergence_tol)

    obj, n_iter, converged = _lmnn_optimize!(
        L,
        ws,
        μ,
        η0,
        learner.min_iter,
        learner.max_iter,
        conv_tol,
    )

    M_sym = symmetrize!(L' * L)
    return LMNNModel{T}(L, M_sym, obj, n_iter, converged)
end
