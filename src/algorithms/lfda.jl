"""
    LFDA(; n_components=nothing, k=nothing, embedding_type=:weighted)

Local Fisher Discriminant Analysis (LFDA) supervised dimensionality reduction and metric
learner (Sugiyama, JMLR 2007).

Combines Fisher Discriminant Analysis (FDA) with Locality-Preserving Projections (LPP) so
that between-class separation is maximized while preserving local within-class structure—
making it well suited to multimodal classes where each class consists of multiple clusters.

# Mathematical Formulation
Given column-major observations ``X \\in \\mathbb{R}^{d \\times n}`` and class labels
``y_1, \\dots, y_n \\in \\{1, \\dots, C\\}`` with class sizes ``n_c = |\\{i : y_i = c\\}|``
(``n_c \\ge 2``), define for each observation ``i`` in class ``c`` its local scaling
parameter (Zelnik-Manor & Perona, 2004; Sugiyama, JMLR 2007, Section 3.1)

```math
\\sigma_i = \\|x_i - x_i^{(k)}\\|_2,
```

where ``x_i^{(k)}`` is the ``k``-th nearest Euclidean neighbor of ``x_i`` within the same
class ``c`` (excluding ``x_i`` itself). The local intra-class affinity matrix is

```math
A_{ij} = \\begin{cases}
\\exp\\!\\left(-\\dfrac{\\|x_i - x_j\\|_2^2}{\\sigma_i \\sigma_j}\\right) & \\text{if } y_i = y_j \\text{ and } \\sigma_i \\sigma_j > 0, \\\\
\\mathbb{I}(x_i = x_j) & \\text{if } y_i = y_j \\text{ and } \\sigma_i \\sigma_j = 0, \\\\
0 & \\text{if } y_i \\neq y_j.
\\end{cases}
```

With local scatter weights (Sugiyama, JMLR 2007, Eqs. 15–17):

```math
\\widetilde{W}^{(w)}_{ij} = \\begin{cases} A_{ij} / n_c & y_i = y_j = c, \\\\ 0 & y_i \\neq y_j, \\end{cases}
\\qquad
\\widetilde{W}^{(b)}_{ij} = \\begin{cases} A_{ij}\\left(\\frac{1}{n} - \\frac{1}{n_c}\\right) & y_i = y_j = c, \\\\ \\frac{1}{n} & y_i \\neq y_j, \\end{cases}
```

the local within-class and between-class scatter matrices are

```math
\\widetilde{S}^{(w)} = \\frac{1}{2} \\sum_{i,j=1}^n \\widetilde{W}^{(w)}_{ij} (x_i - x_j)(x_i - x_j)^{\\top},
\\qquad
\\widetilde{S}^{(b)} = \\frac{1}{2} \\sum_{i,j=1}^n \\widetilde{W}^{(b)}_{ij} (x_i - x_j)(x_i - x_j)^{\\top}.
```

Algebraically, ``\\widetilde{S}^{(w)}`` and ``\\widetilde{S}^{(b)}`` admit the manifestly
positive semidefinite, cancellation-free per-class decomposition:

```math
\\widetilde{S}^{(w)} = \\sum_{c=1}^{C} \\frac{1}{n_c} \\widetilde{X}_c L_c \\widetilde{X}_c^{\\top},
\\qquad
\\widetilde{S}^{(b)} = \\sum_{c=1}^{C} n_c (\\mu_c - \\bar{x})(\\mu_c - \\bar{x})^{\\top}
+ \\sum_{c=1}^{C} \\left(\\frac{1}{n_c} - \\frac{1}{n}\\right) \\widetilde{X}_c B_c \\widetilde{X}_c^{\\top},
```

where ``\\widetilde{X}_c`` is class-centered ``X_c``, ``L_c = \\operatorname{Diag}(A_c \\mathbf{1}) - A_c``,
and ``B_c = \\operatorname{Diag}((1 - A_c)\\mathbf{1}) - (1 - A_c)`` (with zero diagonal).
This formulation uses ``O(\\max_c n_c^2 + d^2)`` memory instead of ``O(n^2)`` and
guarantees both scatter matrices are symmetric positive semidefinite.

LFDA solves the generalized symmetric eigenproblem

```math
\\widetilde{S}^{(b)} v_j = \\lambda_j \\widetilde{S}^{(w)} v_j,
\\qquad v_j^{\\top} \\widetilde{S}^{(w)} v_j = 1,
\\qquad \\lambda_1 \\ge \\dots \\ge \\lambda_r \\ge 0,
```

via symmetric spectral whitening of ``\\widetilde{S}^{(w)}`` using a continuous spectral
floor ``\\text{floor} = \\max(10^{-3},\\, 30\\sqrt{\\varepsilon_T})\\,\\lambda_{\\max}(\\widetilde{S}^{(w)})``
(``\\tilde{\\lambda}_{w,j} = \\max(\\lambda_{w,j},\\, \\text{floor})``). Eigenvalues above the
floor are completely untouched (zero bias on well-conditioned ``\\widetilde{S}^{(w)}``),
while ill-conditioned or singular directions (``d > n``, collinear features) are stabilized
continuously without any discontinuous jump at the threshold. Letting
``V = [v_1, \\dots, v_r] \\in \\mathbb{R}^{d \\times r}``
(canonicalized for deterministic sign), the returned projection ``L \\in \\mathbb{R}^{r \\times d}``
depends on `embedding_type` (Sugiyama, JMLR 2007, Section 3.2):
- `:weighted` (default): ``L = \\operatorname{Diag}(\\sqrt{\\lambda_1}, \\dots, \\sqrt{\\lambda_r}) V^{\\top}``.
- `:orthonormalized`: ``L = Q^{\\top}`` where ``Q \\in \\mathbb{R}^{d \\times r}`` is the thin QR factor of ``V`` (``L L^{\\top} = I_r``).
- `:plain`: ``L = V^{\\top}``.

# Hyperparameters
- `n_components::Union{Nothing, Integer}=nothing`: target projection dimension `r`
  (`1 <= r <= d`). Defaults to `d`.
- `k::Union{Nothing, Integer}=nothing`: number of intra-class nearest neighbors for local
  scaling ``\\sigma_i``. Defaults to `min(7, n_min_class - 1)` (Sugiyama's ``k = 7``
  heuristic, capped so every class has a ``k``-th neighbor excluding self). Explicit values
  must satisfy `1 <= k <= n_min_class - 1`.
- `embedding_type::Symbol=:weighted`: one of `:weighted`, `:orthonormalized`, or `:plain`.

# References
- M. Sugiyama (2007).
  *Dimensionality Reduction of Multimodal Labeled Data by Local Fisher Discriminant Analysis*.
  Journal of Machine Learning Research, 8, 1027–1061.
- L. Zelnik-Manor and P. Perona (2004).
  *Self-Tuning Spectral Clustering*.
  Advances in Neural Information Processing Systems (NeurIPS 2004).

# Numerical Divergences from `metric-learn` (Python)
`MetricLearn.jl` implements Sugiyama (JMLR 2007) strictly and is invariant to sample
permutations, translations, and scaling. Black-box testing of `metric_learn.LFDA 0.7.0`
reveals upstream defects that are intentionally **not** replicated here:
1. **Sample-permutation invariance**: `metric_learn.LFDA 0.7.0` breaks sample-permutation
   invariance (e.g. changing ``M`` by ~26%–38% on Iris under row permutation and producing
   `NaN` under `:weighted` on symmetric regular simplices).
2. **Default & upper bound on `k`**: `metric_learn.LFDA 0.7.0` bounds `k` by `n_features - 1`
   rather than `n_min_class - 1`. `MetricLearn.LFDA` uses `min(7, n_min_class - 1)`.
3. **Between-class scatter ``\\widetilde{S}^{(b)}``**: `MetricLearn.LFDA` uses Sugiyama's
   exact Eq. (15) weight ``A_{ij}(1/n - 1/n_c)`` (so ``0 \\preceq \\widetilde{S}^{(b)} \\preceq S^{(t)}``).
4. **Singular ``\\widetilde{S}^{(w)}`` (`d > n`, collinear features)**: Solved stably via
   regularized spectral whitening instead of unguarded `eigsh`/`eigh`, avoiding `LinAlgError`
   and `NaN` from negative numerical eigenvalues.
"""
struct LFDA{
    NC<:Union{Nothing, Int},
    K<:Union{Nothing, Int},
} <: AbstractMetricLearner
    n_components::NC
    k::K
    embedding_type::Symbol
end

function LFDA(;
    n_components::Union{Nothing, Integer}=nothing,
    k::Union{Nothing, Integer}=nothing,
    embedding_type::Symbol=:weighted,
)
    if embedding_type !== :weighted &&
       embedding_type !== :orthonormalized &&
       embedding_type !== :plain
        throw(ArgumentError(
            "Unknown embedding_type :$embedding_type. Expected :weighted, :orthonormalized, or :plain.",
        ))
    end
    nc = isnothing(n_components) ? nothing : Int(n_components)
    if !isnothing(nc) && nc < 1
        throw(ArgumentError("n_components must be >= 1, got $n_components."))
    end
    kv = isnothing(k) ? nothing : Int(k)
    if !isnothing(kv) && kv < 1
        throw(ArgumentError("k must be >= 1, got $k."))
    end
    return LFDA(nc, kv, embedding_type)
end

"""
    LFDAModel{T<:AbstractFloat} <: AbstractMetricModel

Fitted Mahalanobis metric model returned by `fit(::LFDA, X, y)`.

Stores the projection matrix `L::Matrix{T}` of size `(r, d)`, its symmetric positive
semidefinite Mahalanobis matrix `M::Symmetric{T, Matrix{T}}` (`M = Symmetric(L' * L)`),
the top `r` generalized eigenvalues `eigenvalues::Vector{T}`, the effective neighborhood
size `k::Int`, and `embedding_type::Symbol`.
"""
struct LFDAModel{T<:AbstractFloat} <: AbstractMetricModel
    L::Matrix{T}
    M::Symmetric{T, Matrix{T}}
    eigenvalues::Vector{T}
    k::Int
    embedding_type::Symbol
end

components(model::LFDAModel) = model.L
mahalanobis_matrix(model::LFDAModel) = model.M

function Base.show(io::IO, learner::LFDA)
    print(
        io,
        "LFDA(n_components=",
        learner.n_components,
        ", k=",
        learner.k,
        ", embedding_type=",
        repr(learner.embedding_type),
        ")",
    )
end

function Base.show(io::IO, model::LFDAModel{T}) where {T}
    r, d = size(model.L)
    print(
        io,
        "LFDAModel{",
        T,
        "}(input_dim=",
        d,
        ", rank=",
        r,
        ", k=",
        model.k,
        ", embedding_type=",
        repr(model.embedding_type),
        ")",
    )
end

# Canonicalize column signs of a matrix (largest-magnitude entry positive) for deterministic L
function _canonicalize_signs!(V::Matrix{T}) where {T<:AbstractFloat}
    d, r = size(V)
    @inbounds for j in 1:r
        max_abs = zero(T)
        max_val = zero(T)
        for i in 1:d
            v = V[i, j]
            av = abs(v)
            if av > max_abs
                max_abs = av
                max_val = v
            end
        end
        if max_val < zero(T)
            for i in 1:d
                V[i, j] = -V[i, j]
            end
        end
    end
    return V
end

"""
    _lfda_scatter_matrices(Xc, class_ids, n_classes, k) -> Tuple{Symmetric{T}, Symmetric{T}}

Build the exact Sugiyama (JMLR 2007) local within-class scatter `Sw` and local
between-class scatter `Sb` in `O(sum_c n_c^2 * d)` time and `O(max_c n_c^2 + d^2)` memory
using the manifestly positive semidefinite per-class Laplacian decomposition.
"""
function _lfda_scatter_matrices(
    Xc::Matrix{T},
    class_ids::Vector{Int},
    n_classes::Int,
    k::Int,
)::Tuple{Symmetric{T, Matrix{T}}, Symmetric{T, Matrix{T}}} where {T<:AbstractFloat}
    d, n = size(Xc)

    # Group column indices by class
    counts = zeros(Int, n_classes)
    @inbounds for i in 1:n
        counts[class_ids[i]] += 1
    end
    class_cols = [Vector{Int}(undef, counts[c]) for c in 1:n_classes]
    fill!(counts, 0)
    @inbounds for i in 1:n
        c = class_ids[i]
        counts[c] += 1
        class_cols[c][counts[c]] = i
    end

    Sw = zeros(T, d, d)
    Sb = zeros(T, d, d)
    μ_c = Vector{T}(undef, d)
    inv_n = inv(T(n))

    for c in 1:n_classes
        cols = class_cols[c]
        nc = length(cols)
        inv_nc = inv(T(nc))

        # Extract class columns and compute class mean μ_c (already relative to global mean 0)
        fill!(μ_c, zero(T))
        @inbounds for j in 1:nc
            col = cols[j]
            for p in 1:d
                μ_c[p] += Xc[p, col]
            end
        end
        @inbounds for p in 1:d
            μ_c[p] *= inv_nc
        end

        # Global between-class contribution: n_c * μ_c * μ_c'
        T_nc = T(nc)
        @inbounds for q in 1:d
            mq = T_nc * μ_c[q]
            for p in 1:d
                Sb[p, q] += μ_c[p] * mq
            end
        end

        # Class-centered submatrix X̃_c (d × nc)
        X̃c = Matrix{T}(undef, d, nc)
        @inbounds for j in 1:nc
            col = cols[j]
            for p in 1:d
                X̃c[p, j] = Xc[p, col] - μ_c[p]
            end
        end

        # Intra-class squared Euclidean distances D2_c (nc × nc) via BLAS-3
        x_norm2 = Vector{T}(undef, nc)
        @inbounds for j in 1:nc
            s = zero(T)
            for p in 1:d
                xp = X̃c[p, j]
                s += xp * xp
            end
            x_norm2[j] = s
        end
        D2 = Matrix{T}(undef, nc, nc)
        mul!(D2, X̃c', X̃c)
        @inbounds for j in 1:nc
            xj2 = x_norm2[j]
            for i in 1:nc
                if i == j
                    D2[i, j] = zero(T)
                else
                    val = x_norm2[i] + xj2 - T(2) * D2[i, j]
                    D2[i, j] = val > zero(T) ? val : zero(T)
                end
            end
        end

        # Local scales σ_i = ‖x_i - x_i^(k)‖₂ (k-th nearest intra-class neighbor excluding self)
        σ = Vector{T}(undef, nc)
        col_buf = Vector{T}(undef, nc)
        k_idx = k + 1 # index 1 is self (distance 0)
        @inbounds for j in 1:nc
            for i in 1:nc
                col_buf[i] = D2[i, j]
            end
            dk2 = partialsort!(col_buf, k_idx)
            σ[j] = dk2 > zero(T) ? sqrt(dk2) : zero(T)
        end

        # Affinity matrix A_c and Laplacians L_c (for Sw) and B_c (for Sb)
        # Flush underflow/subnormal exponents cleanly to zero(T).
        exp_cutoff = log(floatmin(T) * T(nc))
        Lc = Matrix{T}(undef, nc, nc)
        Bc = Matrix{T}(undef, nc, nc)
        deg_L = zeros(T, nc)
        deg_B = zeros(T, nc)

        @inbounds for j in 1:nc
            σj = σ[j]
            Lc[j, j] = zero(T)
            Bc[j, j] = zero(T)
            for i in (j + 1):nc
                d2ij = D2[i, j]
                denom = σ[i] * σj
                aij = if denom > zero(T)
                    arg = -d2ij / denom
                    arg < exp_cutoff ? zero(T) : exp(arg)
                else
                    iszero(d2ij) ? one(T) : zero(T)
                end
                one_minus_a = one(T) - aij

                Lc[i, j] = -aij
                Lc[j, i] = -aij
                deg_L[i] += aij
                deg_L[j] += aij

                Bc[i, j] = -one_minus_a
                Bc[j, i] = -one_minus_a
                deg_B[i] += one_minus_a
                deg_B[j] += one_minus_a
            end
        end
        @inbounds for i in 1:nc
            Lc[i, i] = deg_L[i]
            Bc[i, i] = deg_B[i]
        end

        # Accumulate Sw += (1/n_c) * X̃c * Lc * X̃c' and Sb += (1/n_c - 1/n) * X̃c * Bc * X̃c'
        XL = Matrix{T}(undef, d, nc)
        mul!(XL, X̃c, Lc)
        mul!(Sw, XL, X̃c', inv_nc, one(T))

        w_b = inv_nc - inv_n
        if w_b > zero(T)
            mul!(XL, X̃c, Bc)
            mul!(Sb, XL, X̃c', w_b, one(T))
        end
    end

    return (symmetrize!(Sw), symmetrize!(Sb))
end

"""
    _lfda_solve_gevp(Sw, Sb, r, embedding_type) -> Tuple{Matrix{T}, Vector{T}}

Solve the symmetric generalized eigenproblem `Sb * v = λ * Sw * v` for the top `r`
directions via spectral whitening of `Sw` (with automatic Tikhonov stabilization when `Sw`
is singular or ill-conditioned) and construct `L` of size `(r, d)` according to
`embedding_type`.
"""
function _lfda_solve_gevp(
    Sw::Symmetric{T, Matrix{T}},
    Sb::Symmetric{T, Matrix{T}},
    r::Int,
    embedding_type::Symbol,
)::Tuple{Matrix{T}, Vector{T}} where {T<:AbstractFloat}
    d = size(Sw, 1)
    F_w = eigen(Sw)
    λ_w = F_w.values
    U_w = F_w.vectors
    λ_w_max = λ_w[d]

    V = Matrix{T}(undef, d, r)
    top_vals = Vector{T}(undef, r)

    if !(λ_w_max > zero(T))
        # Degenerate zero within-class scatter (every class consists of identical points):
        # fall back directly to top r eigenvectors of Sb.
        F_b = eigen(Sb)
        @inbounds for j in 1:r
            src = d - j + 1
            ev = F_b.values[src]
            top_vals[j] = ev > zero(T) ? ev : zero(T)
            for i in 1:d
                V[i, j] = F_b.vectors[i, src]
            end
        end
    else
        # Continuous spectral floor: well-conditioned eigenvalues (>= floor_val) are
        # untouched (zero bias), while singular / severely ill-conditioned directions
        # (d > n, collinearity) clamp smoothly with zero discontinuous jump at threshold.
        floor_frac = max(T(1e-3), T(30) * sqrt(eps(T)))
        floor_val = floor_frac * λ_w_max

        # Whitening matrix W = U_w * Diag(max(λ_w, floor_val)^(-1/2))
        W = Matrix{T}(undef, d, d)
        @inbounds for j in 1:d
            lj = λ_w[j]
            denom = lj > floor_val ? lj : floor_val
            inv_sqrt = inv(sqrt(denom))
            for i in 1:d
                W[i, j] = U_w[i, j] * inv_sqrt
            end
        end

        # Whitened symmetric between-class matrix H = symmetrize(W' * Sb * W)
        SbW = Matrix{T}(undef, d, d)
        mul!(SbW, Sb.data, W)
        H = Matrix{T}(undef, d, d)
        mul!(H, W', SbW)
        F_h = eigen(symmetrize!(H))

        # Top r eigenvectors in descending eigenvalue order
        Q_top = Matrix{T}(undef, d, r)
        @inbounds for j in 1:r
            src = d - j + 1
            ev = F_h.values[src]
            top_vals[j] = ev > zero(T) ? ev : zero(T)
            for i in 1:d
                Q_top[i, j] = F_h.vectors[i, src]
            end
        end
        mul!(V, W, Q_top)
    end

    _canonicalize_signs!(V)

    L = Matrix{T}(undef, r, d)
    if embedding_type === :plain
        @inbounds for j in 1:r
            for i in 1:d
                L[j, i] = V[i, j]
            end
        end
    elseif embedding_type === :weighted
        @inbounds for j in 1:r
            s = sqrt(top_vals[j])
            for i in 1:d
                L[j, i] = s * V[i, j]
            end
        end
    else # :orthonormalized
        F_qr = qr(V)
        Q_orth = Matrix{T}(F_qr.Q)
        _canonicalize_signs!(Q_orth)
        @inbounds for j in 1:r
            for i in 1:d
                L[j, i] = Q_orth[i, j]
            end
        end
    end

    return (L, top_vals)
end

function StatsAPI.fit(
    learner::LFDA,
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
    if n < 4
        throw(ArgumentError(
            "Input matrix X must have at least 4 samples across >= 2 classes, got $n.",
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

    r = isnothing(learner.n_components) ? d : learner.n_components
    if r > d
        throw(ArgumentError(
            "n_components ($r) cannot exceed the number of input features ($d).",
        ))
    end

    class_ids, n_classes = _encode_labels(y)
    if n_classes < 2
        throw(ArgumentError(
            "LFDA requires at least 2 distinct classes in y, got $n_classes.",
        ))
    end

    counts = zeros(Int, n_classes)
    @inbounds for i in 1:n
        counts[class_ids[i]] += 1
    end
    min_class_size = minimum(counts)
    if min_class_size < 2
        throw(ArgumentError(
            "LFDA requires at least 2 samples per class for local scaling, got minimum class size $min_class_size.",
        ))
    end

    k_eff = isnothing(learner.k) ? min(7, min_class_size - 1) : learner.k
    if k_eff < 1 || k_eff >= min_class_size
        throw(ArgumentError(
            "k ($k_eff) must satisfy 1 <= k <= min_class_size - 1 ($(min_class_size - 1)).",
        ))
    end

    Xc = _center_matrix(X, T)
    Sw, Sb = _lfda_scatter_matrices(Xc, class_ids, n_classes, k_eff)
    L, top_vals = _lfda_solve_gevp(Sw, Sb, r, learner.embedding_type)
    M_sym = symmetrize!(L' * L)

    return LFDAModel{T}(L, M_sym, top_vals, k_eff, learner.embedding_type)
end
