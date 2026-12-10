"""
    Covariance(; corrected::Bool=true, rtol=nothing, atol=nothing)

Unsupervised baseline metric learner that defines the Mahalanobis metric as the
Moore–Penrose pseudoinverse of the empirical sample covariance matrix.

# Mathematical Formulation
Given a column-major data matrix ``X \\in \\mathbb{R}^{d \\times n}`` with columns
``x_1, \\dots, x_n \\in \\mathbb{R}^d``, sample mean
``\\bar{x} = \\frac{1}{n} \\sum_{i=1}^n x_i``, and centered matrix
``X_c = X - \\bar{x}\\mathbf{1}_n^{\\top}``, the empirical covariance matrix is

```math
\\Sigma = \\frac{1}{\\nu} X_c X_c^{\\top} \\in \\mathbb{S}_+^d,
```

where ``\\nu = n - 1`` when `corrected=true` (Bessel's correction) and ``\\nu = n``
when `corrected=false`. The learned Mahalanobis metric matrix is the Moore–Penrose
pseudoinverse

```math
M = \\Sigma^{+} = \\arg\\min_{A \\in \\mathbb{R}^{d \\times d}} \\|A\\|_F
\\quad \\text{subject to} \\quad \\Sigma A \\Sigma = \\Sigma, \\; A \\Sigma A = A,
```

inducing the Mahalanobis distance ``d_M(x, y) = \\sqrt{(x - y)^{\\top} \\Sigma^{+} (x - y)}``.

Equivalently, writing the thin SVD of the scaled centered data
``Z = \\nu^{-1/2} X_c = U \\operatorname{diag}(s_1, \\dots, s_p) W^{\\top}`` with
``p = \\min(d, n)``, the eigenvalues of ``\\Sigma`` are ``\\lambda_k = s_k^2``, so

```math
M = \\sum_{s_k^2 > \\tau} s_k^{-2} u_k u_k^{\\top} = L^{\\top} L,
\\qquad
L = \\begin{bmatrix} s_1^{-1} u_1^{\\top} \\\\ \\vdots \\\\ s_r^{-1} u_r^{\\top} \\end{bmatrix} \\in \\mathbb{R}^{r \\times d},
```

where ``\\tau = \\text{atol} + \\text{rtol} \\cdot s_1^2`` with defaults
``\\text{atol} = 0`` and ``\\text{rtol} = d \\cdot \\varepsilon_T``.

# References
- P. C. Mahalanobis (1936). *On the generalised distance in statistics*.
  Proceedings of the National Institute of Sciences of India, 2(1), 49–55.
- W. de Vazelhes, C. J. Carey, Y. Tang, N. Vauquier, and A. Bellet (2020).
  *metric-learn: Metric Learning Algorithms in Python*.
  Journal of Machine Learning Research, 21(138), 1–6.

# Numerical Divergences from `metric-learn` (Python)
1. **Direct thin SVD / R-SVD of centered data instead of `scipy.linalg.pinvh(np.cov(X, rowvar=False))`**:
   Forming ``\\Sigma = Z Z^{\\top}`` explicitly squares the condition number
   ``\\kappa(\\Sigma) = \\kappa(Z)^2``. Instead, `MetricLearn.jl` computes the singular
   values and left singular vectors of ``Z = \\nu^{-1/2} X_c`` directly without ever
   forming ``Z Z^{\\top}``:
   - When ``n > 2d`` (for `Float32`/`Float64`), an exact R-SVD via blocked compact-WY QR
     factorization (`LAPACK.geqrt!` on ``Z^{\\top} \\in \\mathbb{R}^{n \\times d}``,
     without forming ``Q``) extracts the ``d \\times d`` triangular factor
     ``L_{\\text{tri}} = R^{\\top}`` satisfying ``Z Z^{\\top} = L_{\\text{tri}} L_{\\text{tri}}^{\\top}``
     and ``\\kappa(L_{\\text{tri}}) = \\kappa(Z)``, followed by a ``d \\times d`` SVD
     `svd!(L_tri)`. This avoids computing the large ``d \\times n`` right singular matrix
     ``W^{\\top}`` while strictly preserving ``\\kappa(Z)``.
   - Otherwise (including ``d > n``), `svd!(Z)` runs directly in
     ``\\mathcal{O}(d n \\min(d, n))`` time.
   In both regimes, positive semidefiniteness is guaranteed by the Gram construction
   ``M = \\operatorname{Symmetric}(L^{\\top} L)``.
2. **Compact low-rank projection `L` of size `(r, d)`**:
   When ``\\Sigma`` is singular (collinear features or ``d > n``), `components(model)`
   returns the compact rank-``r`` factor ``L \\in \\mathbb{R}^{r \\times d}`` rather
   than padding ``d - r`` zero rows. Because ``L`` is unique only up to an orthogonal
   left factor ``Q \\in O(r)``, `mahalanobis_matrix(model)` and all pairwise distances
   match `metric_learn.Covariance` to floating-point precision.
3. **Zero-variance 1D and constant-data safety**:
   `metric_learn.Covariance` special-cases ``d = 1`` with `1.0 / M`, which yields `Inf`
   when the single feature is constant. Using the SVD pseudoinverse uniformly yields
   the finite Moore–Penrose pseudoinverse ``M = 0`` (rank ``r = 0``) for all constant
   datasets regardless of ``d``.
4. **Precision-generic cutoff**:
   The default relative tolerance `rtol = d * eps(T)` matches `scipy.linalg.pinvh`'s
   cutoff for `Float64` and adapts automatically to any `T <: AbstractFloat`
   (`Float32`, `Float64`, etc.).
"""
struct Covariance{RT<:Union{Nothing, Real}, AT<:Union{Nothing, Real}} <: AbstractMetricLearner
    corrected::Bool
    rtol::RT
    atol::AT
    function Covariance(;
        corrected::Bool=true,
        rtol::RT=nothing,
        atol::AT=nothing,
    ) where {RT<:Union{Nothing, Real}, AT<:Union{Nothing, Real}}
        if !isnothing(rtol) && rtol < zero(rtol)
            throw(ArgumentError("rtol must be non-negative, got $rtol."))
        end
        if !isnothing(atol) && atol < zero(atol)
            throw(ArgumentError("atol must be non-negative, got $atol."))
        end
        return new{RT, AT}(corrected, rtol, atol)
    end
end

"""
    CovarianceModel{T<:AbstractFloat} <: AbstractMetricModel

Fitted Mahalanobis metric model returned by `fit(::Covariance, X)`.

Stores the exact symmetric Mahalanobis matrix `M::Symmetric{T, Matrix{T}}` of size
`(d, d)` and its compact projection factor `L::Matrix{T}` of size `(r, d)` satisfying
`M ≈ L' * L`.
"""
struct CovarianceModel{T<:AbstractFloat} <: AbstractMetricModel
    M::Symmetric{T, Matrix{T}}
    L::Matrix{T}
end

components(model::CovarianceModel) = model.L
mahalanobis_matrix(model::CovarianceModel) = model.M

function Base.show(io::IO, learner::Covariance)
    print(
        io,
        "Covariance(corrected=",
        learner.corrected,
        ", rtol=",
        learner.rtol,
        ", atol=",
        learner.atol,
        ")",
    )
end

function Base.show(io::IO, model::CovarianceModel{T}) where {T}
    r, d = size(model.L)
    print(io, "CovarianceModel{", T, "}(input_dim=", d, ", rank=", r, ")")
end

function _covariance_centered_svd(
    X::AbstractMatrix{<:Real},
    μ::Vector{T},
    inv_sqrt_dof::T,
    ::Type{T},
)::Tuple{Matrix{T}, Vector{T}} where {T<:LinearAlgebra.BlasReal}
    d, n = size(X)
    if n > 2 * d
        # Exact R-SVD without forming Q or Z * Z':
        # Factor Z' = Q * R (n × d) via compact-WY blocked QR (LAPACK.geqrt!),
        # then L_tri = R' (d × d) satisfies Z * Z' = L_tri * L_tri' with κ(L_tri) == κ(Z).
        Zt = Matrix{T}(undef, n, d)
        tile = 32
        @inbounds for jj in 1:tile:n
            jmax = min(jj + tile - 1, n)
            for ii in 1:tile:d
                imax = min(ii + tile - 1, d)
                for j in jj:jmax
                    for i in ii:imax
                        Zt[j, i] = (T(X[i, j]) - μ[i]) * inv_sqrt_dof
                    end
                end
            end
        end

        nb = min(div(256, sizeof(T)), d)
        Tmat = Matrix{T}(undef, nb, d)
        LAPACK.geqrt!(Zt, Tmat)

        L_tri = zeros(T, d, d)
        @inbounds for j in 1:d
            for i in 1:j
                L_tri[j, i] = Zt[i, j]
            end
        end
        F = svd!(L_tri)
        return F.U, F.S
    end

    Z = Matrix{T}(undef, d, n)
    @inbounds for j in 1:n
        for i in 1:d
            Z[i, j] = (T(X[i, j]) - μ[i]) * inv_sqrt_dof
        end
    end
    F = svd!(Z)
    return F.U, F.S
end

function _covariance_centered_svd(
    X::AbstractMatrix{<:Real},
    μ::Vector{T},
    inv_sqrt_dof::T,
    ::Type{T},
)::Tuple{Matrix{T}, Vector{T}} where {T<:AbstractFloat}
    d, n = size(X)
    Z = Matrix{T}(undef, d, n)
    @inbounds for j in 1:n
        for i in 1:d
            Z[i, j] = (T(X[i, j]) - μ[i]) * inv_sqrt_dof
        end
    end
    F = svd!(Z)
    return F.U, F.S
end

function StatsAPI.fit(learner::Covariance, X::AbstractMatrix{S}) where {S<:Real}
    T = float(S)
    d, n = size(X)
    if d < 1
        throw(ArgumentError(
            "Input matrix X must have at least 1 feature (row), got size $(size(X)).",
        ))
    end
    min_samples = learner.corrected ? 2 : 1
    if n < min_samples
        throw(ArgumentError(
            "Input matrix X must have at least $min_samples sample(s) (columns) when corrected=$(learner.corrected), got $n.",
        ))
    end
    if !all(isfinite, X)
        throw(ArgumentError("Input matrix X must contain only finite values."))
    end

    # Column-major sample mean across columns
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

    # Exact thin SVD / R-SVD of scaled centered matrix Z = (X .- μ) / sqrt(dof)
    dof = learner.corrected ? (n - 1) : n
    inv_sqrt_dof = inv(sqrt(T(dof)))
    U, σ = _covariance_centered_svd(X, μ, inv_sqrt_dof, T)

    λ_max = isempty(σ) ? zero(T) : σ[1]^2
    atol_T = isnothing(learner.atol) ? zero(T) : T(learner.atol)
    rtol_T = isnothing(learner.rtol) ? T(d) * eps(T) : T(learner.rtol)
    cutoff = atol_T + rtol_T * λ_max

    r = 0
    @inbounds for k in eachindex(σ)
        if σ[k]^2 > cutoff
            r += 1
        else
            break
        end
    end

    L = Matrix{T}(undef, r, d)
    @inbounds for k in 1:r
        inv_s = inv(σ[k])
        for i in 1:d
            L[k, i] = U[i, k] * inv_s
        end
    end

    M = r == 0 ? Symmetric(zeros(T, d, d)) : symmetrize!(L' * L)
    return CovarianceModel{T}(M, L)
end

function StatsAPI.fit(
    learner::Covariance,
    X::AbstractMatrix{<:Real},
    ::Union{Nothing, AbstractVector},
)
    return fit(learner, X)
end
