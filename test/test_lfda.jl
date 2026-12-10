using Test
using LinearAlgebra
using Random
using Distances
using MetricLearn

# Independent textbook implementation of Sugiyama (JMLR 2007, Eqs. 15-17 & Sec. 3.2)
function _naive_sugiyama_lfda(X::Matrix{Float64}, y::AbstractVector, k::Int, r::Int, emb::Symbol)
    d, n = size(X)
    D = [norm(@view(X[:, i]) .- @view(X[:, j])) for i in 1:n, j in 1:n]
    σ = zeros(n)
    for i in 1:n
        dists = sort([D[i, j] for j in 1:n if y[j] == y[i]])
        σ[i] = dists[k + 1]
    end
    A = zeros(n, n)
    for i in 1:n, j in 1:n
        if y[i] == y[j]
            s = σ[i] * σ[j]
            A[i, j] = s > 0 ? exp(-(D[i, j]^2) / s) : (D[i, j] == 0 ? 1.0 : 0.0)
        end
    end
    counts = Dict{Any, Int}()
    for lbl in y
        counts[lbl] = get(counts, lbl, 0) + 1
    end
    Ww = zeros(n, n)
    Wb = zeros(n, n)
    for i in 1:n, j in 1:n
        if y[i] == y[j]
            nc = counts[y[i]]
            Ww[i, j] = A[i, j] / nc
            Wb[i, j] = A[i, j] * (1.0 / n - 1.0 / nc)
        else
            Wb[i, j] = 1.0 / n
        end
    end
    Sw_raw = zeros(d, d)
    Sb_raw = zeros(d, d)
    for i in 1:n, j in 1:n
        diff = X[:, i] .- X[:, j]
        Sw_raw .+= (0.5 * Ww[i, j]) .* (diff * diff')
        Sb_raw .+= (0.5 * Wb[i, j]) .* (diff * diff')
    end
    Sw = Symmetric(0.5 .* (Sw_raw .+ Sw_raw'))
    Sb = Symmetric(0.5 .* (Sb_raw .+ Sb_raw'))

    F = eigen(Sb, Sw)
    perm = sortperm(F.values; rev=true)[1:r]
    vals = max.(F.values[perm], 0.0)
    V = F.vectors[:, perm]
    # Normalize V' * Sw * V = I_r
    for j in 1:r
        V[:, j] ./= sqrt(dot(V[:, j], Sw * V[:, j]))
    end
    L = if emb === :plain
        Matrix(V')
    elseif emb === :weighted
        Matrix((V .* sqrt.(vals)')')
    else
        Matrix(Matrix(qr(V).Q)')
    end
    return Sw, Sb, L, Symmetric(0.5 .* (L' * L + (L' * L)'))
end

function check_lfda_invariants(model::LFDAModel{T}, X::AbstractMatrix{T}, r::Int) where {T<:AbstractFloat}
    d, n = size(X)
    L = components(model)
    M = mahalanobis_matrix(model)
    @test eltype(L) === T
    @test eltype(M) === T
    @test size(L) == (r, d)
    @test size(M) == (d, d)
    @test length(model.eigenvalues) == r
    @test all(isfinite, L)
    @test all(isfinite, M)
    @test all(isfinite, model.eigenvalues)
    @test all(>=(zero(T)), model.eigenvalues)
    @test issorted(model.eigenvalues; rev=true)

    # Exact symmetry & PSD
    @test M isa Symmetric{T, Matrix{T}}
    @test Matrix(M) == Matrix(M)'
    tol_psd = T === Float64 ? -1e-10 : -1f-4
    @test minimum(eigvals(M)) >= tol_psd

    # Consistency L' * L ≈ M
    rtol = T === Float64 ? 1e-11 : 1f-4
    atol = T === Float64 ? 1e-11 : 1f-4
    @test isapprox(L' * L, Matrix(M); rtol=rtol, atol=atol)

    if model.embedding_type === :orthonormalized
        @test isapprox(L * L', Matrix{T}(I, r, r); rtol=T === Float64 ? 1e-11 : 1f-4, atol=T === Float64 ? 1e-11 : 1f-4)
    end

    # Transform & pairwise distance consistency
    Z = transform(model, X)
    @test eltype(Z) === T
    @test size(Z) == (r, n)
    @test isapprox(Z, L * X; rtol=rtol, atol=atol)

    D = pairwise_distance(model, X)
    D_ref = Distances.pairwise(Euclidean(sqrt(eps(T))), Z; dims=2)
    @test isapprox(D, D_ref; rtol=rtol, atol=atol)

    m_dist = metric(model)
    sq_dist = sqmetric(model)
    for i in 1:min(n, 5), j in (i + 1):min(n, 6)
        x = @view X[:, i]
        y = @view X[:, j]
        d_euc = Euclidean()(L * x, L * y)
        d_mah = m_dist(x, y)
        d_sq = sq_dist(x, y)
        @test isapprox(d_euc, d_mah; rtol=T === Float64 ? 1e-9 : 1f-3, atol=T === Float64 ? 1e-10 : 1f-3)
        @test isapprox(d_euc^2, d_sq; rtol=T === Float64 ? 1e-9 : 1f-3, atol=T === Float64 ? 1e-10 : 1f-3)
    end
end

@testset "LFDA" begin
    @testset "Exact equivalence with textbook Sugiyama (JMLR 2007)" begin
        rng = MersenneTwister(6101)
        d = 5
        y = vcat(fill(1, 10), fill(2, 14), fill(3, 12)) # unbalanced classes
        n = length(y)
        X = randn(rng, d, n)
        for j in 1:n
            c = y[j]
            X[1, j] += (c == 1 ? -2.0 : c == 2 ? 2.0 : 0.0)
            X[2, j] += (c == 3 ? 2.5 : -1.0)
        end

        Xc = MetricLearn._center_matrix(X, Float64)
        cids, nc = MetricLearn._encode_labels(y)
        Sw_fast, Sb_fast = MetricLearn._lfda_scatter_matrices(Xc, cids, nc, 4)
        Sw_ref, Sb_ref, _, _ = _naive_sugiyama_lfda(X, y, 4, 2, :weighted)

        @test isapprox(Matrix(Sw_fast), Matrix(Sw_ref); rtol=1e-12, atol=1e-12)
        @test isapprox(Matrix(Sb_fast), Matrix(Sb_ref); rtol=1e-12, atol=1e-12)
        @test minimum(eigvals(Sw_fast)) >= -1e-12
        @test minimum(eigvals(Sb_fast)) >= -1e-12

        for emb in (:weighted, :orthonormalized, :plain)
            for r in (2, d)
                _, _, _, M_ref = _naive_sugiyama_lfda(X, y, 4, r, emb)
                m = fit(LFDA(; n_components=r, k=4, embedding_type=emb), X, y)
                @test isapprox(Matrix(mahalanobis_matrix(m)), Matrix(M_ref); rtol=1e-11, atol=1e-11)
                if emb === :plain
                    L = components(m)
                    @test isapprox(L * Matrix(Sw_fast) * L', Matrix{Float64}(I, r, r); rtol=1e-11, atol=1e-11)
                elseif emb === :weighted
                    L = components(m)
                    @test isapprox(L * Matrix(Sw_fast) * L', Diagonal(m.eigenvalues); rtol=1e-11, atol=1e-11)
                end
            end
        end
    end

    @testset "Mathematical invariances: permutation, shift, scale & symmetric simplex" begin
        rng = MersenneTwister(6102)
        d = 4
        y = vcat(fill(1, 12), fill(2, 12), fill(3, 12))
        n = length(y)
        X = randn(rng, d, n)
        for j in 1:n
            X[mod1(y[j], d), j] += 2.0
        end

        perm = randperm(MersenneTwister(7), n)
        for emb in (:weighted, :orthonormalized, :plain)
            m0 = fit(LFDA(; n_components=2, k=3, embedding_type=emb), X, y)
            M0 = Matrix(mahalanobis_matrix(m0))

            # Sample-permutation invariance
            m_perm = fit(LFDA(; n_components=2, k=3, embedding_type=emb), X[:, perm], y[perm])
            @test isapprox(Matrix(mahalanobis_matrix(m_perm)), M0; rtol=1e-12, atol=1e-12)

            # Translation invariance (large offset)
            m_shift = fit(LFDA(; n_components=2, k=3, embedding_type=emb), X .+ 1.0e4, y)
            @test isapprox(Matrix(mahalanobis_matrix(m_shift)), M0; rtol=1e-10, atol=1e-10)

            # Scale equivariance (X -> 3X)
            m_scale = fit(LFDA(; n_components=2, k=3, embedding_type=emb), 3.0 .* X, y)
            M_scale = Matrix(mahalanobis_matrix(m_scale))
            if emb === :orthonormalized
                @test isapprox(M_scale, M0; rtol=1e-12, atol=1e-12)
            else
                # Sw scales by 9, eigenvalues unchanged, so V scales by 1/3 and M scales by 1/9
                @test isapprox(M_scale, M0 ./ 9.0; rtol=1e-12, atol=1e-12)
            end
        end

        # Regular 4-simplex: isotropic within-class scatter, zero NaN, exact permutation invariance
        H = Matrix(qr(hcat(ones(5), Matrix{Float64}(I, 5, 4))).Q)[:, 2:5]
        V_sim = Matrix(H')
        X_sim = hcat(V_sim, 1.2 .* V_sim .+ [4.0, 0.0, 0.0, 0.0], 1.5 .* V_sim .+ [0.0, 4.0, 0.0, 0.0])
        y_sim = vcat(fill(1, 5), fill(2, 5), fill(3, 5))
        p_sim = randperm(MersenneTwister(19), 15)
        for emb in (:weighted, :orthonormalized, :plain)
            m1 = fit(LFDA(; n_components=2, k=2, embedding_type=emb), X_sim, y_sim)
            m2 = fit(LFDA(; n_components=2, k=2, embedding_type=emb), X_sim[:, p_sim], y_sim[p_sim])
            check_lfda_invariants(m1, X_sim, 2)
            @test isapprox(Matrix(mahalanobis_matrix(m1)), Matrix(mahalanobis_matrix(m2)); rtol=1e-12, atol=1e-12)
        end
    end

    @testset "Invariants: Float64 & Float32, all embedding_types" begin
        rng = MersenneTwister(6103)
        for T in (Float64, Float32)
            X = randn(rng, T, 5, 36)
            y = repeat(1:3, 12)
            for j in 1:36
                X[mod1(y[j], 5), j] += T(2.0)
            end
            for emb in (:weighted, :orthonormalized, :plain)
                m_full = @inferred fit(LFDA(; embedding_type=emb), X, y)
                @test m_full isa LFDAModel{T}
                @test m_full.k == 7 # default min(7, 12 - 1)
                check_lfda_invariants(m_full, X, 5)

                m_low = @inferred fit(LFDA(; n_components=2, k=4, embedding_type=emb), X, y)
                @test m_low isa LFDAModel{T}
                @test m_low.k == 4
                check_lfda_invariants(m_low, X, 2)
            end
        end

        @test occursin("LFDA", sprint(show, LFDA()))
        m_s = fit(LFDA(; n_components=2, k=2), randn(rng, 4, 16), repeat(1:2, 8))
        @test occursin("LFDAModel", sprint(show, m_s))
    end

    @testset "Multimodal separation: LFDA outperforms global Fisher LDA" begin
        rng = MersenneTwister(6104)
        # 2 classes arranged in multimodal XOR corners in dims 3:4 + 6 high-variance noise dims.
        # Global LDA has rank <= C - 1 = 1 and both class means coincide at (0, 0), so global
        # LDA collapses completely (~50% accuracy), while LFDA separates local modes cleanly!
        function make_multimodal_xor(rng, n_per_mode::Int)
            modes = [
                (1, (-4.0, -4.0)),
                (1, ( 4.0,  4.0)),
                (2, (-4.0,  4.0)),
                (2, ( 4.0, -4.0)),
            ]
            d = 8
            n = 4 * n_per_mode
            X = zeros(Float64, d, n)
            y = Vector{Int}(undef, n)
            col = 0
            for (lbl, (cx, cy)) in modes
                for _ in 1:n_per_mode
                    col += 1
                    y[col] = lbl
                    for q in 1:d
                        X[q, col] = 4.0 * randn(rng)
                    end
                    X[3, col] = cx + 0.35 * randn(rng)
                    X[4, col] = cy + 0.35 * randn(rng)
                end
            end
            return X, y
        end

        X_tr, y_tr = make_multimodal_xor(rng, 30)
        X_te, y_te = make_multimodal_xor(rng, 25)

        function knn1_acc(D_cross, y_train, y_test)
            ok = 0
            for j in eachindex(y_test)
                _, idx = findmin(@view D_cross[:, j])
                ok += (y_train[idx] == y_test[j])
            end
            return ok / length(y_test)
        end

        # Baseline global Fisher LDA (maximum genuine Fisher rank is C - 1 = 1)
        Xc_tr = MetricLearn._center_matrix(X_tr, Float64)
        cids_tr, nc_tr = MetricLearn._encode_labels(y_tr)
        L_lda = MetricLearn._init_lda(Xc_tr, cids_tr, nc_tr, nc_tr - 1)
        acc_lda = knn1_acc(
            Distances.pairwise(Euclidean(), L_lda * X_tr, L_lda * X_te; dims=2),
            y_tr,
            y_te,
        )

        for emb in (:weighted, :orthonormalized, :plain)
            m = fit(LFDA(; n_components=2, k=5, embedding_type=emb), X_tr, y_tr)
            acc_lfda = knn1_acc(pairwise_distance(m, X_tr, X_te), y_tr, y_te)
            @test acc_lfda >= 0.95
            @test acc_lfda > acc_lda + 0.4
        end
    end

    @testset "Edge cases: d > n, collinear, duplicates (σ_i = 0), validation" begin
        rng = MersenneTwister(6105)

        # High-dimensional regime d > n (Sw singular)
        X_hd = randn(rng, 18, 12)
        y_hd = repeat(["alpha", "beta"], 6)
        for emb in (:weighted, :orthonormalized, :plain)
            m_hd = fit(LFDA(; n_components=4, k=3, embedding_type=emb), X_hd, y_hd)
            check_lfda_invariants(m_hd, X_hd, 4)
        end

        # Continuous spectral floor: no cliff jump across threshold, stable at κ = 1e8 & 1e13
        Q_c = Matrix(qr(randn(MersenneTwister(6106), 6, 6)).Q)
        Sb_c = symmetrize!(Q_c * Diagonal([10.0, 6.0, 3.0, 1.5, 0.5, 0.2]) * Q_c')
        Sw_lo = symmetrize!(Q_c * Diagonal([1.0, 0.5, 0.2, 0.1, 0.05, 1.0 / 990.0]) * Q_c')
        Sw_hi = symmetrize!(Q_c * Diagonal([1.0, 0.5, 0.2, 0.1, 0.05, 1.0 / 1010.0]) * Q_c')
        L_lo, _ = MetricLearn._lfda_solve_gevp(Sw_lo, Sb_c, 3, :weighted)
        L_hi, _ = MetricLearn._lfda_solve_gevp(Sw_hi, Sb_c, 3, :weighted)
        M_lo = L_lo' * L_lo
        M_hi = L_hi' * L_hi
        @test norm(M_hi - M_lo) / norm(M_lo) < 0.05

        for κ_bad in (1e8, 1e13)
            Sw_bad = symmetrize!(Q_c * Diagonal([1.0, 0.5, 0.2, 0.1, 0.05, 1.0 / κ_bad]) * Q_c')
            for emb in (:weighted, :orthonormalized, :plain)
                L_b, vals_b = MetricLearn._lfda_solve_gevp(Sw_bad, Sb_c, 3, emb)
                M_b = symmetrize!(L_b' * L_b)
                @test all(isfinite, L_b)
                @test all(>=(0.0), vals_b)
                @test minimum(eigvals(M_b)) >= -1e-10
            end
        end

        # Collinear features + zero-variance feature (Sw singular)
        X_col = randn(rng, 5, 24)
        X_col[4, :] .= X_col[1, :] .* 2.5
        X_col[5, :] .= 3.14
        y_col = repeat(1:3, 8)
        for emb in (:weighted, :orthonormalized, :plain)
            m_col = fit(LFDA(; n_components=3, k=3, embedding_type=emb), X_col, y_col)
            check_lfda_invariants(m_col, X_col, 3)
        end

        # Duplicate points causing σ_i = 0 for some points
        X_dup = randn(rng, 4, 24)
        y_dup = vcat(fill(1, 12), fill(2, 12))
        for j in 2:5
            X_dup[:, j] .= X_dup[:, 1] # 5 identical points -> σ_i = 0 for k <= 4!
        end
        for emb in (:weighted, :orthonormalized, :plain)
            m_dup = fit(LFDA(; n_components=2, k=3, embedding_type=emb), X_dup, y_dup)
            check_lfda_invariants(m_dup, X_dup, 2)
        end

        # Degenerate Sw == 0 (all points identical within each class)
        X_deg = hcat(repeat([1.0, 0.0, 0.0], 1, 5), repeat([0.0, 2.0, 0.0], 1, 5), repeat([0.0, 0.0, 3.0], 1, 5))
        y_deg = vcat(fill(1, 5), fill(2, 5), fill(3, 5))
        for emb in (:weighted, :orthonormalized, :plain)
            m_deg = fit(LFDA(; n_components=2, k=2, embedding_type=emb), X_deg, y_deg)
            check_lfda_invariants(m_deg, X_deg, 2)
        end

        # Default k capped at min_class_size - 1 when smallest class has < 8 points
        m_smallk = fit(LFDA(; n_components=2), randn(rng, 4, 10), vcat(fill(1, 4), fill(2, 6)))
        @test m_smallk.k == 3

        # Integer input promotes cleanly to Float64
        X_int = rand(rng, -5:5, 4, 16)
        y_int = repeat(1:2, 8)
        m_int = @inferred fit(LFDA(; n_components=2, k=3), X_int, y_int)
        @test m_int isa LFDAModel{Float64}

        # Validation errors
        @test_throws ArgumentError LFDA(; n_components=0)
        @test_throws ArgumentError LFDA(; k=0)
        @test_throws ArgumentError LFDA(; embedding_type=:unknown)

        X_v = randn(rng, 4, 12)
        y_v = repeat(1:2, 6)
        @test_throws ArgumentError fit(LFDA(; n_components=5), X_v, y_v) # n_components > d
        @test_throws ArgumentError fit(LFDA(; k=6), X_v, y_v) # k >= min_class_size
        @test_throws ArgumentError fit(LFDA(), X_v, fill(1, 12)) # single class
        @test_throws ArgumentError fit(LFDA(), X_v, vcat([1], fill(2, 11))) # singleton class
        @test_throws ArgumentError fit(LFDA(), randn(rng, 4, 3), [1, 1, 2]) # n < 4
        @test_throws DimensionMismatch fit(LFDA(), X_v, y_v[1:end-1])
        X_nan = copy(X_v); X_nan[2, 2] = NaN
        @test_throws ArgumentError fit(LFDA(), X_nan, y_v)
    end
end
