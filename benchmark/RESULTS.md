# MetricLearn.jl v0.1 Benchmark Results

Post-JIT median wall-clock time of `fit` comparing `MetricLearn.jl` (`Float64` and `Float32`, timed via `Chairmarks.@be` after warm-up) against Python `metric-learn` (`Float64`, timed via `time.perf_counter()` strictly around `.fit(...)` after warm-up, excluding Julia–Python conversion overhead).

## Environment

- **Date**: 2026-12-10
- **CPU**: `apple-m1` (4 threads, 64-bit `aarch64`, `Darwin`)
- **Julia**: `1.12.5` (BLAS: `libopenblas64_.dylib`, `BLAS.get_num_threads() = 4`)
- **Python**: `3.12.14` (`numpy 1.26.4`, `scipy 1.14.1`, `scikit-learn 1.5.2`, `metric-learn 0.7.0`)

## Results (Median `fit` Time)

| Algorithm | Configuration | Julia `Float64` | Julia `Float32` | Python `metric-learn` (`Float64`) | Speedup (`F64` / `F32` vs Py) | Notes |
|---|---|---:|---:|---:|---:|---|
| `Covariance` | `n=1000, d=50` | **1.17 ms** | **1.15 ms** | 2.80 ms | **2.39×** / **2.45×** | Exact R-SVD via compact-WY QR (preserves `κ(X)`) |
| `Covariance` | `n=5000, d=100` | **13.49 ms** | **8.70 ms** | 10.78 ms | **0.80×** / **1.24×** | Exact R-SVD via compact-WY QR (preserves `κ(X)`) |
| `ITML` | `n=500, d=30, pairs=500` | **55.85 ms** | **52.49 ms** | 736.80 ms | **13.19×** / **14.04×** | Zero-alloc Bregman + Sherman–Morrison |
| `ITML` | `n=1000, d=100, pairs=1000` | **233.42 ms** | **169.72 ms** | 2032.15 ms | **8.71×** / **11.97×** | Zero-alloc Bregman + Sherman–Morrison |
| `NCA` | `n=300, d=20, r=20, max_iter=100` | **185.52 ms** | **166.50 ms** | 129.75 ms | **0.70×** / **0.78×** | L-BFGS (`it`: JL=86, Py=37; 1.63×/iter), branchless `fg!` |
| `NCA` | `n=300, d=20, r=5, max_iter=100` | **69.47 ms** | **64.66 ms** | 137.52 ms | **1.98×** / **2.13×** | L-BFGS (`it`: JL=42, Py=42; 1.98×/iter), branchless `fg!` |
| `LMNN` | `n=300, d=20, r=20, k=3, max_iter=200` | **149.26 ms** | **146.86 ms** | 984.37 ms | **6.59×** / **6.70×** | Zero-alloc incremental `G_M` + BLAS-3 |
| `LMNN` | `n=300, d=20, r=5, k=3, max_iter=200` | **414.65 ms** | **266.36 ms** | 3628.98 ms | **8.75×** / **13.62×** | Zero-alloc incremental `G_M` + BLAS-3 |
| `LMNN` | `n=600, d=50, r=10, k=3, max_iter=150` | **898.74 ms** | **840.27 ms** | 13506.89 ms | **15.03×** / **16.07×** | Zero-alloc incremental `G_M` + BLAS-3 |
| `MLKR` | `n=300, d=20, r=20, max_iter=100` | **191.10 ms** | **189.10 ms** | 334.00 ms | **1.75×** / **1.77×** | L-BFGS (`it`: JL=100, Py=101), branchless `fg!` |
| `MLKR` | `n=300, d=20, r=5, max_iter=100` | **184.41 ms** | **182.43 ms** | 273.40 ms | **1.48×** / **1.50×** | L-BFGS (`it`: JL=100, Py=112), branchless `fg!` |
| `LFDA` | `n=500, d=30, r=10, C=5, k=7` | **1.67 ms** | **1.45 ms** | 5.02 ms | **3.01×** / **3.47×** | Exact Sugiyama (2007), `O(max_c n_c²)` |
| `LFDA` | `n=1500, d=50, r=10, C=5, k=7` | **15.40 ms** | **11.81 ms** | 34.55 ms | **2.24×** / **2.92×** | Exact Sugiyama (2007), `O(max_c n_c²)` |

## Reproduction

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark benchmark/run_benchmarks.jl --write
```
