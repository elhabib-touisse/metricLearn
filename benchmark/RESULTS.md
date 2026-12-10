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
| `Covariance` | `n=1000, d=50` | **4.01 ms** | **4.28 ms** | 13.66 ms | **3.40×** / **3.19×** | Thin SVD on `X_c` (avoids squaring `κ(X)`) |
| `Covariance` | `n=5000, d=100` | **107.31 ms** | **55.96 ms** | 8.64 ms | **0.08×** / **0.15×** | Thin SVD on `(d, n)` vs Python `pinvh(cov(X))` (`d × d`) |
| `ITML` | `n=500, d=30, pairs=500` | **56.94 ms** | **53.96 ms** | 819.13 ms | **14.39×** / **15.18×** | Zero-alloc Bregman + Sherman–Morrison |
| `ITML` | `n=1000, d=100, pairs=1000` | **292.82 ms** | **216.71 ms** | 1855.45 ms | **6.34×** / **8.56×** | Zero-alloc Bregman + Sherman–Morrison |
| `NCA` | `n=300, d=20, r=20, max_iter=100` | **244.08 ms** | **213.04 ms** | 205.69 ms | **0.84×** / **0.97×** | L-BFGS (`it`: JL=86, Py=37), branchless `fg!` |
| `NCA` | `n=300, d=20, r=5, max_iter=100` | **90.03 ms** | **84.51 ms** | 202.43 ms | **2.25×** / **2.40×** | L-BFGS (`it`: JL=42, Py=42), branchless `fg!` |
| `LMNN` | `n=300, d=20, r=20, k=3, max_iter=200` | **190.21 ms** | **170.31 ms** | 1098.60 ms | **5.78×** / **6.45×** | Zero-alloc incremental `G_M` + BLAS-3 |
| `LMNN` | `n=300, d=20, r=5, k=3, max_iter=200` | **332.35 ms** | **304.18 ms** | 3917.93 ms | **11.79×** / **12.88×** | Zero-alloc incremental `G_M` + BLAS-3 |
| `LMNN` | `n=600, d=50, r=10, k=3, max_iter=150` | **1268.67 ms** | **997.91 ms** | 13339.71 ms | **10.51×** / **13.37×** | Zero-alloc incremental `G_M` + BLAS-3 |
| `MLKR` | `n=300, d=20, r=20, max_iter=100` | **272.30 ms** | **239.11 ms** | 438.75 ms | **1.61×** / **1.83×** | L-BFGS (`it`: JL=100, Py=101), branchless `fg!` |
| `MLKR` | `n=300, d=20, r=5, max_iter=100` | **219.96 ms** | **223.77 ms** | 423.80 ms | **1.93×** / **1.89×** | L-BFGS (`it`: JL=100, Py=112), branchless `fg!` |
| `LFDA` | `n=500, d=30, r=10, C=5, k=7` | **1.72 ms** | **1.48 ms** | 5.27 ms | **3.07×** / **3.56×** | Exact Sugiyama (2007), `O(max_c n_c²)` |
| `LFDA` | `n=1500, d=50, r=10, C=5, k=7` | **13.41 ms** | **14.51 ms** | 40.76 ms | **3.04×** / **2.81×** | Exact Sugiyama (2007), `O(max_c n_c²)` |

## Reproduction

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark benchmark/run_benchmarks.jl --write
```
