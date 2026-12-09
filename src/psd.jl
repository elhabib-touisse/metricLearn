"""
    symmetrize(M::AbstractMatrix{T}) where {T<:Real} -> Symmetric{float(T), Matrix{float(T)}}

Return a freshly allocated exact symmetric matrix `Symmetric((M + M') / 2)`.
Both triangles of the underlying dense `Matrix` are populated identically so that
`Matrix(symmetrize(M))` is bit-for-bit symmetric.
"""
function symmetrize(M::AbstractMatrix{T}) where {T<:Real}
    F = float(T)
    d = LinearAlgebra.checksquare(M)
    S = Matrix{F}(undef, d, d)
    half = inv(F(2))
    @inbounds for j in 1:d
        S[j, j] = F(M[j, j])
        for i in (j + 1):d
            v = (F(M[i, j]) + F(M[j, i])) * half
            S[i, j] = v
            S[j, i] = v
        end
    end
    return Symmetric(S)
end

"""
    symmetrize!(M::Matrix{T}) where {T<:AbstractFloat} -> Symmetric{T, Matrix{T}}

Symmetrize `M` in-place via `M[i, j] = M[j, i] = (M[i, j] + M[j, i]) / 2` and return
`Symmetric(M)`.
"""
function symmetrize!(M::Matrix{T}) where {T<:AbstractFloat}
    d = LinearAlgebra.checksquare(M)
    half = inv(T(2))
    @inbounds for j in 1:d
        for i in (j + 1):d
            v = (M[i, j] + M[j, i]) * half
            M[i, j] = v
            M[j, i] = v
        end
    end
    return Symmetric(M)
end

"""
    project_psd(M::AbstractMatrix{T}; min_eigval::Real=zero(float(T))) where {T<:Real} -> Symmetric{float(T), Matrix{float(T)}}

Compute the Euclidean (Frobenius-norm) projection of `M` onto the closed convex cone of
symmetric positive semidefinite matrices (Higham, 1988):

```math
\\Pi_{\\mathbb{S}_+^d}(M) = \\arg\\min_{X \\succeq \\varepsilon I} \\|X - M_{\\text{sym}}\\|_F
= V \\operatorname{diag}(\\max(\\lambda_i, \\varepsilon)) V^{\\top}
```

where ``M_{\\text{sym}} = \\frac{1}{2}(M + M^{\\top}) = V \\operatorname{diag}(\\lambda) V^{\\top}``
and ``\\varepsilon = \\text{min\\_eigval} \\ge 0``.

If all eigenvalues of ``M_{\\text{sym}}`` already satisfy ``\\lambda_i \\ge \\varepsilon``,
`M_sym` is returned directly without introducing reconstruction roundoff.
"""
function project_psd(
    M::AbstractMatrix{T};
    min_eigval::Real=zero(float(T)),
) where {T<:Real}
    F = float(T)
    floor_val = F(min_eigval)
    if floor_val < zero(F)
        throw(ArgumentError("min_eigval must be non-negative, got $min_eigval."))
    end
    S = symmetrize(M)
    d = size(S, 1)
    d == 0 && return S

    eig = eigen(S)
    vals = eig.values
    if minimum(vals) >= floor_val
        return S
    end

    vecs = eig.vectors
    W = Matrix{F}(undef, d, d)
    @inbounds for j in 1:d
        s = sqrt(max(vals[j], floor_val))
        for i in 1:d
            W[i, j] = vecs[i, j] * s
        end
    end
    return symmetrize!(W * W')
end

"""
    components_from_metric(
        M::AbstractMatrix{T};
        tol::Union{Nothing, Real}=nothing,
        max_rank::Union{Nothing, Integer}=nothing,
    ) where {T<:Real} -> Matrix{float(T)}

Extract a linear projection matrix `L` of size `(r, d)` from a symmetric positive
semidefinite Mahalanobis matrix `M` of size `(d, d)` such that `L' * L ≈ project_psd(M)`.

Uses the spectral decomposition of `Symmetric((M + M') / 2)` sorted by descending
eigenvalue and truncates negative numerical eigenvalues via `max(λ, zero(float(T)))`.

# Keyword Arguments
- `tol::Union{Nothing, Real}=nothing`: if provided, retain only components whose
  eigenvalue satisfies `λ > tol`. When `nothing`, all `d` components are retained
  (with negative eigenvalues clamped to zero).
- `max_rank::Union{Nothing, Integer}=nothing`: optional upper bound `r <= max_rank`
  on the number of retained leading components.
"""
function components_from_metric(
    M::AbstractMatrix{T};
    tol::Union{Nothing, Real}=nothing,
    max_rank::Union{Nothing, Integer}=nothing,
) where {T<:Real}
    F = float(T)
    S = symmetrize(M)
    d = size(S, 1)
    if !isnothing(tol) && tol < zero(tol)
        throw(ArgumentError("tol must be non-negative, got $tol."))
    end
    if !isnothing(max_rank) && max_rank < 0
        throw(ArgumentError("max_rank must be non-negative, got $max_rank."))
    end
    d == 0 && return Matrix{F}(undef, 0, 0)

    eig = eigen(S)
    vals = eig.values
    vecs = eig.vectors
    perm = sortperm(vals; rev=true)

    r = d
    if !isnothing(tol)
        tol_F = F(tol)
        r = 0
        @inbounds for k in 1:d
            if vals[perm[k]] > tol_F
                r += 1
            else
                break
            end
        end
    end
    if !isnothing(max_rank)
        r = min(r, Int(max_rank))
    end

    L = Matrix{F}(undef, r, d)
    @inbounds for k in 1:r
        idx = perm[k]
        s = sqrt(max(vals[idx], zero(F)))
        for j in 1:d
            L[k, j] = s * vecs[j, idx]
        end
    end
    return L
end
