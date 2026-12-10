#!/usr/bin/env julia
#
# Reproducible post-JIT benchmark suite comparing all 6 v0.1 algorithms in
# MetricLearn.jl (Float64 & Float32) against Python `metric-learn 0.7.0`.
#
# Usage from repository root:
#   julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#   julia --project=benchmark benchmark/run_benchmarks.jl
#
# Pass `--write` to update `benchmark/RESULTS.md`.

using Chairmarks
using CondaPkg
using Dates
using LinearAlgebra
using Printf
using PythonCall
using Random
using Statistics
using MetricLearn

const np = pyimport("numpy")
const ml = pyimport("metric_learn")
const pytime = pyimport("time")
const sys = pyimport("sys")
const scipy = pyimport("scipy")
const sklearn = pyimport("sklearn")

struct BenchRow
    algo::String
    config::String
    jl64_ms::Float64
    jl32_ms::Float64
    py64_ms::Float64
    notes::String
end

function _bench_julia_ms(f; seconds::Float64=1.5, evals::Int=1)
    f() # explicit JIT warm-up
    b = Chairmarks.@be $f() evals=evals seconds=seconds
    return median(b).time * 1e3
end

function _bench_python_ms(run_fit; repeats::Int=7)
    # Warm-up
    run_fit()
    times = Vector{Float64}(undef, repeats)
    for rep in 1:repeats
        times[rep] = run_fit() * 1e3
    end
    return median(times)
end

function run_all_benchmarks()
    rows = BenchRow[]

    # --------------------------------------------------------------------------
    # 1. Covariance
    # --------------------------------------------------------------------------
    for (n, d, reps) in [(1000, 50, 15), (5000, 100, 9)]
        rng = MersenneTwister(1000 + n + d)
        X = randn(rng, d, n)
        X32 = Float32.(X)
        X_py = np.ascontiguousarray(permutedims(X))

        t64 = _bench_julia_ms(() -> fit(Covariance(), X); seconds=1.0)
        t32 = _bench_julia_ms(() -> fit(Covariance(), X32); seconds=1.0)
        tpy = _bench_python_ms(; repeats=reps) do
            est = ml.Covariance()
            t0 = pyconvert(Float64, pytime.perf_counter())
            est.fit(X_py)
            pyconvert(Float64, pytime.perf_counter()) - t0
        end
        push!(rows, BenchRow("`Covariance`", "`n=$n, d=$d`", t64, t32, tpy, "Exact R-SVD via compact-WY QR (preserves `κ(X)`)"))
    end

    # --------------------------------------------------------------------------
    # 2. ITML (identical pairs, bounds, prior, max_iter, tol)
    # --------------------------------------------------------------------------
    for (n, d, n_pairs, reps) in [(500, 30, 500, 9), (1000, 100, 1000, 5)]
        rng = MersenneTwister(2000 + n + d)
        y = repeat(1:5, inner=div(n, 5))
        X = randn(rng, d, n)
        for j in 1:n
            X[mod1(y[j], d), j] += 2.0
        end
        c = generate_pair_constraints(y; num_constraints=n_pairs, rng=MersenneTwister(2024))
        # Build exact (n_pairs, 2, d) array for Python ITML.fit(pairs, y_pairs)
        pairs_arr = Array{Float64}(undef, n_pairs, 2, d)
        for k in 1:n_pairs, q in 1:d
            pairs_arr[k, 1, q] = X[q, c.first[k]]
            pairs_arr[k, 2, q] = X[q, c.second[k]]
        end
        pairs_py = np.ascontiguousarray(pairs_arr)
        yp_py = np.asarray(Int.(c.labels), dtype=np.int64)

        dists = [sum(abs2, @view(X[:, c.first[k]]) .- @view(X[:, c.second[k]])) for k in 1:n_pairs]
        l_b, u_b = quantile(dists, 0.05), quantile(dists, 0.95)
        X32 = Float32.(X)
        M0 = Matrix{Float64}(I, d, d)
        M0_py = np.ascontiguousarray(M0)

        learner64 = ITML(; gamma=1.0, max_iter=200, convergence_threshold=1e-6, bounds=(l_b, u_b), prior=:identity)
        learner32 = ITML(; gamma=1f0, max_iter=200, convergence_threshold=1f-6, bounds=(Float32(l_b), Float32(u_b)), prior=:identity)

        t64 = _bench_julia_ms(() -> fit(learner64, X, c); seconds=1.5)
        t32 = _bench_julia_ms(() -> fit(learner32, X32, c); seconds=1.5)
        tpy = _bench_python_ms(; repeats=reps) do
            est = ml.ITML(; gamma=1.0, max_iter=200, tol=1e-6, prior=M0_py)
            t0 = pyconvert(Float64, pytime.perf_counter())
            est.fit(pairs_py, yp_py; bounds=pylist([l_b, u_b]))
            pyconvert(Float64, pytime.perf_counter()) - t0
        end
        push!(rows, BenchRow("`ITML`", "`n=$n, d=$d, pairs=$n_pairs`", t64, t32, tpy, "Zero-alloc Bregman + Sherman–Morrison"))
    end

    # --------------------------------------------------------------------------
    # 3. NCA (same init = L0, max_iter = 100, tol = 1e-5)
    # --------------------------------------------------------------------------
    for (n, d, r, reps) in [(300, 20, 20, 5), (300, 20, 5, 5)]
        rng = MersenneTwister(3000 + n + d + r)
        y = repeat(1:4, inner=div(n, 4))
        X = randn(rng, d, n)
        for j in 1:n
            X[mod1(y[j], d), j] += 1.5
        end
        L0 = 0.25 .* randn(rng, r, d)
        X32 = Float32.(X)
        L032 = Float32.(L0)
        X_py = np.ascontiguousarray(permutedims(X))
        y_py = np.asarray(y, dtype=np.int64)
        L0_py = np.ascontiguousarray(L0)

        learner64 = NCA(; n_components=r, init=L0, max_iter=100, tol=1e-5)
        learner32 = NCA(; n_components=r, init=L032, max_iter=100, tol=1f-5)
        m_jl = fit(learner64, X, y)
        m_py = ml.NCA(; n_components=r, init=L0_py, max_iter=100, tol=1e-5)
        m_py.fit(X_py, y_py)
        it_jl = m_jl.n_iter
        it_py = pyconvert(Int, m_py.n_iter_)

        t64 = _bench_julia_ms(() -> fit(learner64, X, y); seconds=1.5)
        t32 = _bench_julia_ms(() -> fit(learner32, X32, y); seconds=1.5)
        tpy = _bench_python_ms(; repeats=reps) do
            est = ml.NCA(; n_components=r, init=L0_py, max_iter=100, tol=1e-5)
            t0 = pyconvert(Float64, pytime.perf_counter())
            est.fit(X_py, y_py)
            pyconvert(Float64, pytime.perf_counter()) - t0
        end
        per_it_sp = @sprintf("%.2f", (tpy / max(it_py, 1)) / (t64 / max(it_jl, 1)))
        push!(rows, BenchRow("`NCA`", "`n=$n, d=$d, r=$r, max_iter=100`", t64, t32, tpy, "L-BFGS (`it`: JL=$it_jl, Py=$it_py; $(per_it_sp)×/iter), branchless `fg!`"))
    end

    # --------------------------------------------------------------------------
    # 4. LMNN (same init = L0, k = 3, regularization = 0.5)
    # --------------------------------------------------------------------------
    for (n, d, r, max_iter, lr, reps) in [
        (300, 20, 20, 200, 1e-6, 5),
        (300, 20, 5, 200, 1e-6, 5),
        (600, 50, 10, 150, 1e-7, 3),
    ]
        rng = MersenneTwister(12340 + n + d + r)
        y = repeat(1:4, inner=div(n, 4))
        X = randn(rng, d, n)
        for j in 1:n
            X[mod1(y[j], d), j] += 1.5
        end
        L0 = 0.25 .* randn(rng, r, d)
        X32 = Float32.(X)
        L032 = Float32.(L0)
        X_py = np.ascontiguousarray(permutedims(X))
        y_py = np.asarray(y, dtype=np.int64)
        L0_py = np.ascontiguousarray(L0)

        learner64 = LMNN(; n_neighbors=3, n_components=r, init=L0, min_iter=50, max_iter=max_iter, learn_rate=lr, regularization=0.5, convergence_tol=1e-4)
        learner32 = LMNN(; n_neighbors=3, n_components=r, init=L032, min_iter=50, max_iter=max_iter, learn_rate=Float32(lr), regularization=0.5f0, convergence_tol=1f-4)

        t64 = _bench_julia_ms(() -> fit(learner64, X, y); seconds=1.5)
        t32 = _bench_julia_ms(() -> fit(learner32, X32, y); seconds=1.5)
        tpy = _bench_python_ms(; repeats=reps) do
            est = ml.LMNN(; n_neighbors=3, n_components=r, init=L0_py, min_iter=50, max_iter=max_iter, learn_rate=lr, regularization=0.5, convergence_tol=1e-4)
            t0 = pyconvert(Float64, pytime.perf_counter())
            est.fit(X_py, y_py)
            pyconvert(Float64, pytime.perf_counter()) - t0
        end
        push!(rows, BenchRow("`LMNN`", "`n=$n, d=$d, r=$r, k=3, max_iter=$max_iter`", t64, t32, tpy, "Zero-alloc incremental `G_M` + BLAS-3"))
    end

    # --------------------------------------------------------------------------
    # 5. MLKR (same init = L0, max_iter = 100, tol = 1e-5)
    # --------------------------------------------------------------------------
    for (n, d, r, reps) in [(300, 20, 20, 5), (300, 20, 5, 5)]
        rng = MersenneTwister(5000 + n + d + r)
        X = randn(rng, d, n)
        y = vec(sin.(X[1, :]) .+ 0.5 .* X[2, :].^2 .+ 0.5 .* randn(rng, n))
        L0 = 0.2 .* randn(rng, r, d)
        X32 = Float32.(X)
        y32 = Float32.(y)
        L032 = Float32.(L0)
        X_py = np.ascontiguousarray(permutedims(X))
        y_py = np.asarray(y, dtype=np.float64)
        L0_py = np.ascontiguousarray(L0)

        learner64 = MLKR(; n_components=r, init=L0, max_iter=100, tol=1e-5)
        learner32 = MLKR(; n_components=r, init=L032, max_iter=100, tol=1f-5)
        m_jl = fit(learner64, X, y)
        m_py = ml.MLKR(; n_components=r, init=L0_py, max_iter=100, tol=1e-5)
        m_py.fit(X_py, y_py)
        it_jl = m_jl.n_iter
        it_py = pyconvert(Int, m_py.n_iter_)

        t64 = _bench_julia_ms(() -> fit(learner64, X, y); seconds=1.5)
        t32 = _bench_julia_ms(() -> fit(learner32, X32, y32); seconds=1.5)
        tpy = _bench_python_ms(; repeats=reps) do
            est = ml.MLKR(; n_components=r, init=L0_py, max_iter=100, tol=1e-5)
            t0 = pyconvert(Float64, pytime.perf_counter())
            est.fit(X_py, y_py)
            pyconvert(Float64, pytime.perf_counter()) - t0
        end
        push!(rows, BenchRow("`MLKR`", "`n=$n, d=$d, r=$r, max_iter=100`", t64, t32, tpy, "L-BFGS (`it`: JL=$it_jl, Py=$it_py), branchless `fg!`"))
    end

    # --------------------------------------------------------------------------
    # 6. LFDA (embedding_type = :weighted, k = 7)
    # --------------------------------------------------------------------------
    for (n, d, r, C, k, reps) in [(500, 30, 10, 5, 7, 15), (1500, 50, 10, 5, 7, 9)]
        rng = MersenneTwister(6000 + n + d + r)
        y = repeat(1:C, inner=div(n, C))
        X = randn(rng, d, n)
        for j in 1:n
            X[mod1(y[j], d), j] += 2.0
        end
        X32 = Float32.(X)
        X_py = np.ascontiguousarray(permutedims(X))
        y_py = np.asarray(y, dtype=np.int64)

        learner = LFDA(; n_components=r, k=k, embedding_type=:weighted)
        t64 = _bench_julia_ms(() -> fit(learner, X, y); seconds=1.0)
        t32 = _bench_julia_ms(() -> fit(learner, X32, y); seconds=1.0)
        tpy = _bench_python_ms(; repeats=reps) do
            est = ml.LFDA(; n_components=r, k=k, embedding_type="weighted")
            t0 = pyconvert(Float64, pytime.perf_counter())
            est.fit(X_py, y_py)
            pyconvert(Float64, pytime.perf_counter()) - t0
        end
        push!(rows, BenchRow("`LFDA`", "`n=$n, d=$d, r=$r, C=$C, k=$k`", t64, t32, tpy, "Exact Sugiyama (2007), `O(max_c n_c²)`"))
    end

    return rows
end

function format_markdown(rows::Vector{BenchRow})
    io = IOBuffer()
    py_ver = split(pyconvert(String, sys.version))[1]
    np_ver = pyconvert(String, np.__version__)
    sp_ver = pyconvert(String, scipy.__version__)
    sk_ver = pyconvert(String, sklearn.__version__)
    ml_ver = pyconvert(String, ml.__version__)
    blas_libs = join([basename(lib.libname) for lib in BLAS.get_config().loaded_libs], ", ")

    println(io, "# MetricLearn.jl v0.1 Benchmark Results")
    println(io)
    println(io, "Post-JIT median wall-clock time of `fit` comparing `MetricLearn.jl` (`Float64` and `Float32`, timed via `Chairmarks.@be` after warm-up) against Python `metric-learn` (`Float64`, timed via `time.perf_counter()` strictly around `.fit(...)` after warm-up, excluding Julia–Python conversion overhead).")
    println(io)
    println(io, "## Environment")
    println(io)
    println(io, "- **Date**: $(Dates.today())")
    println(io, "- **CPU**: `$(Sys.CPU_NAME)` ($(Sys.CPU_THREADS) threads, $(Sys.WORD_SIZE)-bit `$(Sys.ARCH)`, `$(Sys.KERNEL)`)")
    println(io, "- **Julia**: `$(VERSION)` (BLAS: `$(blas_libs)`, `BLAS.get_num_threads() = $(BLAS.get_num_threads())`)")
    println(io, "- **Python**: `$(py_ver)` (`numpy $(np_ver)`, `scipy $(sp_ver)`, `scikit-learn $(sk_ver)`, `metric-learn $(ml_ver)`)")
    println(io)
    println(io, "## Results (Median `fit` Time)")
    println(io)
    println(io, "| Algorithm | Configuration | Julia `Float64` | Julia `Float32` | Python `metric-learn` (`Float64`) | Speedup (`F64` / `F32` vs Py) | Notes |")
    println(io, "|---|---|---:|---:|---:|---:|---|")
    for r in rows
        sp64 = r.py64_ms / r.jl64_ms
        sp32 = r.py64_ms / r.jl32_ms
        @printf(
            io,
            "| %s | %s | **%.2f ms** | **%.2f ms** | %.2f ms | **%.2f×** / **%.2f×** | %s |\n",
            r.algo,
            r.config,
            r.jl64_ms,
            r.jl32_ms,
            r.py64_ms,
            sp64,
            sp32,
            r.notes,
        )
    end
    println(io)
    println(io, "## Reproduction")
    println(io)
    println(io, "```bash")
    println(io, "julia --project=benchmark -e 'using Pkg; Pkg.develop(path=\".\"); Pkg.instantiate()'")
    println(io, "julia --project=benchmark benchmark/run_benchmarks.jl --write")
    println(io, "```")
    return String(take!(io))
end

function main()
    rows = run_all_benchmarks()
    md = format_markdown(rows)
    println(md)
    if "--write" in ARGS
        outpath = joinpath(@__DIR__, "RESULTS.md")
        write(outpath, md)
        @info "Saved benchmark results" path=outpath
    end
end

main()
