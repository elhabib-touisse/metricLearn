# Shared label encoding, centering, and linear projection initialization utilities
# used by NCA, LMNN, and future linear metric learners.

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

function _center_matrix(
    X::AbstractMatrix{<:Real},
    ::Type{T},
)::Matrix{T} where {T<:AbstractFloat}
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

function _validate_linear_init(init::Symbol)
    if init !== :auto && init !== :identity && init !== :pca &&
       init !== :lda && init !== :random
        throw(ArgumentError(
            "Unknown init :$init. Expected :auto, :identity, :pca, :lda, :random, or a matrix.",
        ))
    end
    return nothing
end

function _validate_linear_init(init::AbstractMatrix{<:Real})
    if size(init, 1) < 1 || size(init, 2) < 1
        throw(ArgumentError(
            "init matrix must be non-empty, got size $(size(init)).",
        ))
    end
    if !all(isfinite, init)
        throw(ArgumentError("init matrix must contain only finite values."))
    end
    return nothing
end

function _resolve_projection_rank(::Nothing, ::Symbol, d::Int)::Int
    return d
end

function _resolve_projection_rank(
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

function _resolve_projection_rank(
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

function _init_linear_matrix(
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

function _init_linear_matrix(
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

# Unsupervised / regression linear initialization (used by MLKR; rejects :lda)
function _init_linear_matrix(
    init::Symbol,
    Xc::Matrix{T},
    r::Int,
    rng::AbstractRNG,
)::Matrix{T} where {T<:AbstractFloat}
    d, n = size(Xc)
    if init === :lda
        throw(ArgumentError(
            "init = :lda requires discrete class labels and is not supported for continuous targets. Use :auto, :identity, :pca, :random, or a custom matrix.",
        ))
    end
    mode = if init === :auto
        r < min(d, n) ? :pca : :identity
    else
        init
    end

    if mode === :identity
        return _init_identity(r, d, T)
    elseif mode === :pca
        return _init_pca(Xc, r)
    elseif mode === :random
        scale = inv(sqrt(T(d)))
        L0 = randn(rng, T, r, d)
        rmul!(L0, scale)
        return L0
    else
        throw(ArgumentError(
            "Unknown init :$init. Expected :auto, :identity, :pca, :random, or a matrix.",
        ))
    end
end

function _init_linear_matrix(
    init::AbstractMatrix{<:Real},
    Xc::Matrix{T},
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

# Backward-compatible internal alias used by NCA tests
const _init_nca_matrix = _init_linear_matrix
