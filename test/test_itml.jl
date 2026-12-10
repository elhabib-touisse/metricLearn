using Test
using LinearAlgebra
using Statistics
using Random
using Distances
using StatsAPI
using MetricLearn

function check_itml_invariants(
    model::ITMLModel{T},
    X::AbstractMatrix{T},
) where {T<:AbstractFloat}
    d, n = size(X)
    M = @inferred mahalanobis_matrix(model)
    L = @inferred components(model)
    dist = @inferred metric(model)
    sqdist = @inferred sqmetric(model)

    @test M isa Symmetric{T, Matrix{T}}
    @test L isa Matrix{T}
    @test dist isa Mahalanobis{Matrix{T}}
    @test sqdist isa SqMahalanobis{Matrix{T}}
    @test size(M) == (d, d)
    @test size(L, 2) == d

    # 1. Exact symmetry
    @test issymmetric(M)
    @test M.data == M.data'
    @test Matrix(M) == Matrix(M)'

    # 2. Positive semidefiniteness
    λ_min = minimum(eigvals(M))
    if T === Float64
        @test λ_min >= -1e-10
    else
        scale = max(one(T), opnorm(Matrix(M)))
        @test λ_min >= -T(1e-4) * scale
    end

    # 3. Consistency L' * L ≈ M
    rtol = T === Float64 ? 1e-10 : 1f-4
    atol = T === Float64 ? 1e-10 : 1f-4
    @test isapprox(L' * L, M; rtol=rtol, atol=atol)

    # 4. transform & pairwise_distance consistency
    Z = @inferred transform(model, X)
    @test Z isa Matrix{T}
    @test size(Z) == (size(L, 1), n)

    D = @inferred pairwise_distance(model, X)
    @test D isa Matrix{T}
    @test size(D) == (n, n)
    @test all(>=(zero(T)), D)
    @test all(isfinite, D)
    @test isapprox(D, D'; rtol=rtol, atol=atol)

    n_check = min(n, 8)
    for j in 1:n_check, i in 1:n_check
        x = @view X[:, i]
        y = @view X[:, j]
        d_euc = Euclidean()(transform(model, x), transform(model, y))
        sq_m = sqdist(x, y)
        @test sq_m >= -atol * max(one(T), abs(d_euc^2))
        @test isapprox(d_euc^2, max(sq_m, zero(T)); rtol=rtol, atol=atol)
        @test isapprox(D[i, j], d_euc; rtol=rtol, atol=atol)
        if sq_m > atol
            @test isapprox(d_euc, dist(x, y); rtol=rtol, atol=atol)
        end
    end
end

@testset "Constraints architecture" begin
    @testset "PairConstraints constructors & interface" begin
        c_tup = PairConstraints([(1, 2), (2, 3), (4, 5)], [1, -1, 1])
        @test c_tup isa AbstractConstraints
        @test length(c_tup) == 3
        @test !isempty(c_tup)
        @test c_tup[1] == ((1, 2), Int8(1))
        @test c_tup[2] == ((2, 3), Int8(-1))
        @test collect(c_tup) == [((1, 2), Int8(1)), ((2, 3), Int8(-1)), ((4, 5), Int8(1))]
        @test occursin("PairConstraints", sprint(show, c_tup))

        # Column-major (2, m) matrix constructor
        P_mat = [1 2 4; 2 3 5]
        c_mat = PairConstraints(P_mat, Float64[1.0, -1.0, 1.0])
        @test c_mat.first == c_tup.first
        @test c_mat.second == c_tup.second
        @test c_mat.labels == c_tup.labels

        # Separate vectors constructor
        c_vec = PairConstraints([1, 2, 4], [2, 3, 5], Int8[1, -1, 1])
        @test c_vec.first == c_tup.first
        @test c_vec.second == c_tup.second
        @test c_vec.labels == c_tup.labels

        @test validate_constraints(c_tup, 5) === nothing
        @test_throws ArgumentError validate_constraints(c_tup, 4)
        @test_throws ArgumentError validate_constraints(PairConstraints(Int[], Int[], Int8[]), 5)

        # Validation errors
        @test_throws DimensionMismatch PairConstraints([(1, 2)], [1, -1])
        @test_throws DimensionMismatch PairConstraints([1 2; 3 4; 5 6], [1, -1])
        @test_throws ArgumentError PairConstraints([(0, 2)], [1])
        @test_throws ArgumentError PairConstraints([(1, 2)], [2])
    end

    @testset "generate_pair_constraints" begin
        y = vcat(fill(1, 20), fill(2, 20), fill(3, 20))
        c1 = generate_pair_constraints(y; num_constraints=100, rng=MersenneTwister(7))
        c2 = generate_pair_constraints(y; num_constraints=100, rng=MersenneTwister(7))
        @test c1.first == c2.first
        @test c1.second == c2.second
        @test c1.labels == c2.labels
        @test length(c1) == 100
        @test count(==(Int8(1)), c1.labels) == 50
        @test count(==(Int8(-1)), c1.labels) == 50

        # Every generated pair label must match true class equality and be unique
        seen = Set{Tuple{Int, Int}}()
        for ((i, j), lbl) in c1
            @test i != j
            @test lbl == (y[i] == y[j] ? Int8(1) : Int8(-1))
            key = minmax(i, j)
            @test !(key in seen)
            push!(seen, key)
        end

        # Dense regime (request more constraints than total available pairs -> capped cleanly)
        y_small = [:a, :a, :b, :b, :b]
        c_dense = generate_pair_constraints(y_small; num_constraints=50, rng=MersenneTwister(11))
        # max similar = C(2,2) + C(3,2) = 1 + 3 = 4; max dissimilar = 2 * 3 = 6
        @test count(==(Int8(1)), c_dense.labels) == 4
        @test count(==(Int8(-1)), c_dense.labels) == 6
        @test length(c_dense) == 10

        # Default num_constraints = 20 * C^2
        c_def = generate_pair_constraints(y; rng=MersenneTwister(13))
        @test length(c_def) == 20 * 3^2

        # Validation errors
        @test_throws ArgumentError generate_pair_constraints([1])
        @test_throws ArgumentError generate_pair_constraints(fill(1, 5))
        @test_throws ArgumentError generate_pair_constraints([1, 2, 3, 4])
        @test_throws ArgumentError generate_pair_constraints(y; num_constraints=0)
        @test_throws ArgumentError generate_pair_constraints(y; same_class_ratio=1.5)
    end
end

@testset "ITML algorithm" begin
    @testset "Invariants & Float64/Float32 support ($T)" for T in (Float64, Float32)
        rng = MersenneTwister(2026)
        d, n = 5, 45
        y = vcat(fill(1, 15), fill(2, 15), fill(3, 15))
        # Separable clusters along first 2 coordinates + noise in remaining 3 coordinates
        centers = T[
            -3.0 3.0 0.0;
             0.0 0.0 3.5;
             0.0 0.0 0.0;
             0.0 0.0 0.0;
             0.0 0.0 0.0
        ]
        X = Matrix{T}(undef, d, n)
        for j in 1:n
            c = y[j]
            for i in 1:d
                scale = i <= 2 ? T(0.4) : T(3.0)
                X[i, j] = centers[i, c] + scale * randn(rng, T)
            end
        end

        constraints = generate_pair_constraints(y; num_constraints=80, rng=MersenneTwister(101))
        pairs_vec = [(constraints.first[k], constraints.second[k]) for k in 1:length(constraints)]
        pairs_mat = vcat(constraints.first', constraints.second')
        y_pairs = Int.(constraints.labels)

        # Weakly-supervised dispatch (tuples, matrix, PairConstraints)
        learner_ws = ITML(; gamma=1.0, max_iter=500, convergence_threshold=1e-4, bounds=(T(1.0), T(10.0)))
        model_tup = @inferred fit(learner_ws, X, pairs_vec, y_pairs)
        model_mat = @inferred fit(learner_ws, X, pairs_mat, y_pairs)
        model_con = @inferred fit(learner_ws, X, constraints)

        @test model_tup isa ITMLModel{T}
        @test model_tup.converged
        @test mahalanobis_matrix(model_tup) == mahalanobis_matrix(model_mat)
        @test mahalanobis_matrix(model_tup) == mahalanobis_matrix(model_con)
        check_itml_invariants(model_tup, X)

        # Supervised dispatch (X, y) with auto-bounds
        learner_sup = ITML(;
            gamma=1.0,
            max_iter=500,
            convergence_threshold=1e-4,
            num_constraints=80,
            rng=MersenneTwister(303),
        )
        model_sup = @inferred fit(learner_sup, X, y)
        @test model_sup isa ITMLModel{T}
        @test zero(T) < model_sup.bounds[1] <= model_sup.bounds[2]
        check_itml_invariants(model_sup, X)

        # Show methods
        @test occursin("ITML", sprint(show, learner_sup))
        @test occursin("ITMLModel", sprint(show, model_sup))
    end

    @testset "Constraint satisfaction & class separation on separable data" begin
        rng = MersenneTwister(55)
        n_per = 25
        n = 3 * n_per
        y = vcat(fill(1, n_per), fill(2, n_per), fill(3, n_per))

        # 2 informative dimensions (cleanly separated) + 4 high-variance noise dimensions
        X = zeros(Float64, 6, n)
        means = [(-4.0, -2.0), (4.0, -2.0), (0.0, 4.0)]
        for j in 1:n
            mx, my = means[y[j]]
            X[1, j] = mx + 0.35 * randn(rng)
            X[2, j] = my + 0.35 * randn(rng)
            for i in 3:6
                X[i, j] = 8.0 * randn(rng)
            end
        end

        constraints = generate_pair_constraints(y; num_constraints=180, rng=MersenneTwister(77))
        l, u = 1.0, 10.0

        # Measure constraint violations before (Euclidean) vs after ITML
        function count_violations(M, X, c, l, u)
            viol = 0
            total_excess = 0.0
            for ((i, j), lbl) in c
                v = X[:, i] - X[:, j]
                d2 = dot(v, M * v)
                if lbl == 1 && d2 > l
                    viol += 1
                    total_excess += d2 - l
                elseif lbl == -1 && d2 < u
                    viol += 1
                    total_excess += u - d2
                end
            end
            return viol, total_excess
        end

        viol_before, excess_before = count_violations(Matrix{Float64}(I, 6, 6), X, constraints, l, u)
        model = fit(
            ITML(; gamma=5.0, max_iter=1000, convergence_threshold=1e-5, bounds=(l, u)),
            X,
            constraints,
        )
        M = Matrix(mahalanobis_matrix(model))
        viol_after, excess_after = count_violations(M, X, constraints, l, u)

        @test viol_after < viol_before
        @test excess_after < 0.1 * excess_before

        # Signal features (1:2) should receive much larger metric weights than noise features (3:6)
        signal_weight = mean(diag(M)[1:2])
        noise_weight = mean(diag(M)[3:6])
        @test signal_weight > 10.0 * noise_weight

        # Intra-class / inter-class distance ratio must drop substantially
        D_euc = Distances.pairwise(Euclidean(), X; dims=2)
        D_itml = pairwise_distance(model, X)
        function class_ratio(D, y)
            intra = Float64[]
            inter = Float64[]
            for j in 1:length(y), i in 1:(j - 1)
                if y[i] == y[j]
                    push!(intra, D[i, j])
                else
                    push!(inter, D[i, j])
                end
            end
            return mean(intra) / mean(inter)
        end
        @test class_ratio(D_itml, y) < 0.4 * class_ratio(D_euc, y)
    end

    @testset "Reproducibility with MersenneTwister" begin
        rng = MersenneTwister(12)
        X = randn(rng, 4, 40)
        y = repeat(1:4, 10)

        m1 = fit(ITML(; num_constraints=60, rng=MersenneTwister(999)), X, y)
        m2 = fit(ITML(; num_constraints=60, rng=MersenneTwister(999)), X, y)
        @test mahalanobis_matrix(m1) == mahalanobis_matrix(m2)
        @test components(m1) == components(m2)
        @test m1.bounds == m2.bounds
        @test m1.n_iter == m2.n_iter

        # Also reproducible for auto-bounds in weakly-supervised mode
        c = generate_pair_constraints(y; num_constraints=50, rng=MersenneTwister(888))
        mw1 = fit(ITML(; rng=MersenneTwister(777)), X, c)
        mw2 = fit(ITML(; rng=MersenneTwister(777)), X, c)
        @test mahalanobis_matrix(mw1) == mahalanobis_matrix(mw2)
        @test mw1.bounds == mw2.bounds
    end

    @testset "Zero allocations in inner Bregman sweep ($T)" for T in (Float64, Float32)
        rng = MersenneTwister(404)
        d, n = 6, 30
        X = randn(rng, T, d, n)
        y = repeat(1:3, 10)
        c = generate_pair_constraints(y; num_constraints=40, rng=MersenneTwister(405))

        M = Matrix{T}(I, d, d)
        M_sym = Symmetric(M, :U)
        λ = zeros(T, length(c))
        ξ = [lbl > Int8(0) ? T(1.0) : T(8.0) for lbl in c.labels]
        v = Vector{T}(undef, d)
        Mv = Vector{T}(undef, d)
        gamma_proj = T(0.5)
        inv_gamma = one(T)

        # Warm-up JIT
        MetricLearn._itml_bregman_sweep!(
            M, M_sym, X, c.first, c.second, c.labels, λ, ξ, v, Mv, gamma_proj, inv_gamma,
        )
        allocs = @allocated MetricLearn._itml_bregman_sweep!(
            M, M_sym, X, c.first, c.second, c.labels, λ, ξ, v, Mv, gamma_proj, inv_gamma,
        )
        @test allocs == 0
    end

    @testset "Edge cases: gamma extremes, priors, duplicate points, d > n, BigFloat" begin
        rng = MersenneTwister(808)
        d, n = 4, 40
        X = randn(rng, d, n)
        y = repeat(1:2, 20)
        c = generate_pair_constraints(y; num_constraints=40, rng=MersenneTwister(809))

        # Very small gamma -> stays very close to prior M0 = I
        m_small = fit(ITML(; gamma=1e-6, bounds=(0.5, 10.0), convergence_threshold=1e-6), X, c)
        check_itml_invariants(m_small, X)
        @test norm(Matrix(mahalanobis_matrix(m_small)) - I) < 1e-3

        # Very large gamma & Inf gamma (hard constraints on feasible problem)
        X_sep = hcat(
            randn(rng, 3, 15) .* 0.1 .+ [-2.0, 0.0, 0.0],
            randn(rng, 3, 15) .* 0.1 .+ [2.0, 0.0, 0.0],
        )
        y_sep = vcat(fill(1, 15), fill(2, 15))
        c_sep = generate_pair_constraints(y_sep; num_constraints=30, rng=MersenneTwister(810))
        m_large = fit(ITML(; gamma=1e6, bounds=(0.5, 8.0), max_iter=500), X_sep, c_sep)
        check_itml_invariants(m_large, X_sep)
        m_inf = fit(ITML(; gamma=Inf, bounds=(0.5, 8.0), max_iter=500), X_sep, c_sep)
        check_itml_invariants(m_inf, X_sep)

        # prior = :covariance (full-rank and singular collinear data)
        m_cov = fit(ITML(; prior=:covariance, rng=MersenneTwister(811)), X, c)
        check_itml_invariants(m_cov, X)

        X_col = vcat(X[1:2, :], 2.0 .* X[1:1, :] .- X[2:2, :], fill(3.0, 1, n))
        m_cov_sing = fit(ITML(; prior=:covariance, rng=MersenneTwister(812)), X_col, c)
        check_itml_invariants(m_cov_sing, X_col)

        # Custom SPD prior (must not be mutated by fit)
        G = randn(rng, d, d)
        M0 = Matrix(symmetrize!(G' * G + I))
        M0_copy = copy(M0)
        m_custom = fit(ITML(; prior=M0, bounds=(1.0, 10.0)), X, c)
        @test M0 == M0_copy
        check_itml_invariants(m_custom, X)

        # Duplicate points in a pair (x_i == x_j -> p == 0 guard)
        X_dup = copy(X)
        X_dup[:, 2] = X_dup[:, 1]
        pairs_dup = [(1, 2), (1, 3), (2, 4), (3, 4)]
        y_dup = [1, -1, -1, 1]
        m_dup = fit(ITML(; bounds=(0.5, 5.0)), X_dup, pairs_dup, y_dup)
        @test pairwise_distance(m_dup, X_dup)[1, 2] == 0.0
        @test pairwise_distance(m_dup, X_dup, X_dup)[1, 2] == 0.0
        check_itml_invariants(m_dup, X_dup)

        # Singular prior with dissimilar pair v ∈ ker(M0) (even when p has +1e-17 roundoff)
        for seed in (2, 3, 5, 7, 123)
            Q = Matrix(qr(randn(MersenneTwister(seed), 4, 4)).Q)
            M0_sing = Matrix(symmetrize!(Q * Diagonal([2.0, 1.0, 0.5, 0.0]) * Q'))
            v_ker = Q[:, 4]
            X_ker = hcat(zeros(4), -v_ker, Q[:, 1], Q[:, 2], Q[:, 3], 2.0 .* Q[:, 1])
            m_with_ker = fit(
                ITML(; prior=M0_sing, bounds=(0.5, 4.0), max_iter=100),
                X_ker,
                [(1, 2), (1, 3), (3, 4), (4, 5)],
                [-1, 1, -1, 1],
            )
            m_without_ker = fit(
                ITML(; prior=M0_sing, bounds=(0.5, 4.0), max_iter=100),
                X_ker,
                [(1, 3), (3, 4), (4, 5)],
                [1, -1, 1],
            )
            @test m_with_ker.converged
            @test m_with_ker.n_iter == m_without_ker.n_iter
            @test isapprox(
                mahalanobis_matrix(m_with_ker),
                mahalanobis_matrix(m_without_ker);
                rtol=1e-12,
                atol=1e-12,
            )
        end

        # Already-satisfied constraints -> converges in 1 sweep without changing M0
        m_sat = fit(ITML(; bounds=(1e3, 2e3)), X, [(1, 2)], [1])
        @test m_sat.converged
        @test m_sat.n_iter == 1
        @test mahalanobis_matrix(m_sat) == Symmetric(Matrix{Float64}(I, d, d))

        # High-dimensional regime d > n
        X_hd = randn(rng, 15, 8)
        y_hd = repeat(1:2, 4)
        m_hd_id = fit(ITML(; prior=:identity, num_constraints=12, rng=MersenneTwister(813)), X_hd, y_hd)
        check_itml_invariants(m_hd_id, X_hd)
        m_hd_cov = fit(ITML(; prior=:covariance, num_constraints=12, rng=MersenneTwister(814)), X_hd, y_hd)
        check_itml_invariants(m_hd_cov, X_hd)

        # Generic non-BLAS AbstractFloat (BigFloat fallback in _sym_rank1_update!)
        X_small = randn(rng, 3, 10)
        y_small = repeat(1:2, 5)
        c_small = generate_pair_constraints(y_small; num_constraints=10, rng=MersenneTwister(815))
        M_f64 = Matrix{Float64}(I, 3, 3)
        M_bf = Matrix{BigFloat}(I, 3, 3)
        n64, conv64 = MetricLearn._itml_bregman!(M_f64, X_small, c_small, 0.5, 5.0, 1.0, 200, 1e-10)
        nbf, convbf = MetricLearn._itml_bregman!(
            M_bf, BigFloat.(X_small), c_small, BigFloat(0.5), BigFloat(5.0), BigFloat(1.0), 200, BigFloat(1e-10),
        )
        @test conv64 && convbf
        @test n64 == nbf
        @test M_bf == M_bf'
        @test isapprox(Float64.(M_bf), M_f64; rtol=1e-12, atol=1e-12)
    end

    @testset "Input validation and error handling" begin
        @test_throws ArgumentError ITML(; gamma=0.0)
        @test_throws ArgumentError ITML(; gamma=-1.0)
        @test_throws ArgumentError ITML(; gamma=NaN)
        @test_throws ArgumentError ITML(; max_iter=0)
        @test_throws ArgumentError ITML(; convergence_threshold=-1e-3)
        @test_throws ArgumentError ITML(; bounds=(0.0, 2.0))
        @test_throws ArgumentError ITML(; bounds=(5.0, 2.0))
        @test_throws ArgumentError ITML(; bounds=(1.0, Inf))
        @test_throws ArgumentError ITML(; prior=:unknown)
        @test_throws DimensionMismatch ITML(; prior=ones(2, 3))
        @test_throws ArgumentError ITML(; prior=[1.0 NaN; NaN 1.0])
        @test_throws ArgumentError ITML(; num_constraints=0)

        X = randn(MersenneTwister(1), 4, 10)
        y = repeat(1:2, 5)
        @test_throws DimensionMismatch fit(ITML(), X, y[1:9])
        @test_throws ArgumentError fit(ITML(), zeros(0, 5), [(1, 2)], [1])
        @test_throws ArgumentError fit(ITML(), randn(4, 1), [(1, 1)], [1])
        @test_throws ArgumentError fit(ITML(), [1.0 NaN; 2.0 3.0], [(1, 2)], [1])
        @test_throws DimensionMismatch fit(ITML(; prior=Matrix{Float64}(I, 3, 3)), X, [(1, 2)], [1])
        # Indefinite prior rejected
        @test_throws ArgumentError fit(
            ITML(; prior=Diagonal([1.0, 1.0, 1.0, -2.0])),
            X,
            [(1, 2)],
            [1],
        )
    end
end
