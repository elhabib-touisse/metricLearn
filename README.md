# MetricLearn.jl

Idiomatic, high-performance, and numerically stable Mahalanobis distance metric learning in Julia, inspired by [`scikit-learn-contrib/metric-learn`](https://github.com/scikit-learn-contrib/metric-learn) (de Vazelhes et al., JMLR 2020).

## Philosophy & Design

- **Column-major data convention**: all internal matrices `X` have shape `(d, n)` (`d` features × `n` observations, one observation per column), matching `Distances.jl` and `MultivariateStats.jl`.
- **Generic floating-point precision**: works natively across `T <: AbstractFloat` (`Float64`, `Float32`, etc.) with zero hardcoded `Float64` allocations.
- **Numerical hygiene**:
  - Factorization-based linear algebra (`svd!`, `eigen`, `qr`, spectral whitening) — never explicit `inv(A) * b`.
  - Exact symmetry `Symmetric((M + M') / 2)` on all returned Mahalanobis matrices, negative eigenvalue truncation `max(λ, zero(T))`, and low-rank pairwise distances evaluated in projected Euclidean space (`Euclidean` on `L * X`).
  - Zero-allocation hot loops (`@allocated == 0`), branchless anti-subnormal log-sum-exp softmax (`subnormals == 0`), and `JET.jl`-verified type stability.
- **Lightweight core & optional MLJ integration**: `[deps]` contains only `Distances`, `LinearAlgebra`, `Optim`, `Random`, `Statistics`, and `StatsAPI`. Optional [`MLJModelInterface`](https://github.com/JuliaAI/MLJModelInterface.jl) support is provided via a Julia package extension (`ext/MetricLearnMLJExt.jl`) with zero cost when MLJ is not loaded.
- **Differential verification**: tested against `metric-learn 0.7.0` via `PythonCall`, `FiniteDifferences`, `Aqua.jl`, and `JET.jl` (`test/Project.toml` only). See [`NOTES.md`](NOTES.md) for documented numerical trade-offs and upstream observations.

## Algorithms (v0.1)

| Algorithm | Paradigm | Formulation / Core Idea | Reference |
|---|---|---|---|
| `Covariance` | Unsupervised | Pseudo-inverse of sample covariance via exact R-SVD (`LAPACK.geqrt!`) / thin SVD on centered data (`M = Σ⁺`) | — |
| `ITML` | Weakly supervised (pairs) & supervised | LogDet divergence minimization with slack constraints via cyclic Bregman projections & Sherman–Morrison rank-1 updates | Davis et al., ICML 2007 |
| `NCA` | Supervised classification | Soft nearest-neighbor leave-one-out accuracy maximization via L-BFGS & BLAS-3 analytical gradient | Goldberger et al., NeurIPS 2004 |
| `LMNN` | Supervised classification | Pull/push large-margin hinge loss over fixed same-class target neighbors via incremental symmetric `G_M` & bold-driver descent | Weinberger & Saul, JMLR 2009 |
| `MLKR` | Supervised regression | Leave-one-out Gaussian kernel regression squared-error minimization via L-BFGS & BLAS-3 analytical gradient | Weinberger & Tesauro, AISTATS 2007 |
| `LFDA` | Supervised classification (multimodal) | Local Fisher Discriminant Analysis via local-scaling intra-class affinities, PSD per-class Laplacians & stabilized spectral whitening | Sugiyama, JMLR 2007 |

## Quick Start

### 1. Native Julia API & `Distances.jl`

```julia
using MetricLearn, Distances, Random

rng = MersenneTwister(42)
d, n = 8, 120
y = repeat(1:3, 40)
X = randn(rng, d, n)
for j in 1:n
    X[y[j], j] += 2.5
end

# Fit a low-rank supervised metric (column-major: d × n)
model = fit(LMNN(; n_neighbors=3, n_components=2, learn_rate=1e-5), X, y)

L = components(model)            # (2, 8) linear projection matrix
M = mahalanobis_matrix(model)    # Symmetric (8, 8) PSD matrix (M ≈ L' * L)
Z = transform(model, X)          # (2, 120) projected observations
D = pairwise_distance(model, X)  # (120, 120) Euclidean distances in L*X space

# Direct interoperability with Distances.jl
dist = metric(model)             # Distances.Mahalanobis(Matrix(M); skipchecks=true)
d12 = dist(X[:, 1], X[:, 2])     # ≈ Euclidean()(Z[:, 1], Z[:, 2])
```

For weakly supervised pairwise constraints with `ITML`:

```julia
pairs = [(1, 4), (2, 5), (1, 2), (3, 6)]
y_pairs = [1, 1, -1, -1]  # +1 similar, -1 dissimilar
itml_model = fit(ITML(; gamma=1.0, prior=:identity), X, pairs, y_pairs)
```

### 2. Optional `MLJModelInterface` Extension

Loading `MLJModelInterface` and `Tables` (or `MLJ`) automatically activates `MetricLearnMLJExt` without adding any required dependency to `MetricLearn.jl`:

```julia
using MetricLearn, Tables, CategoricalArrays
import MLJModelInterface as MMI

# Row-major table (n × d) as expected by MLJ
X_tbl = Tables.table(permutedims(X))
y_cat = categorical(y)

# Wrap any MetricLearn learner into an MLJ Supervised/Unsupervised transformer
mlj_lmnn = mlj_model(LMNN(; n_neighbors=3, n_components=2, learn_rate=1e-5))
fitresult, cache, report = MMI.fit(mlj_lmnn, 0, X_tbl, y_cat)

Z_tbl = MMI.transform(mlj_lmnn, fitresult, X_tbl)   # Tables.table of size (n, 2)
fp = MMI.fitted_params(mlj_lmnn, fitresult)          # (components, mahalanobis_matrix, metric, sqmetric)
```

## Benchmarks

Post-JIT median `fit` times on Apple M1 (Julia `1.12.5` via `Chairmarks.@be` vs Python `metric-learn 0.7.0` via `time.perf_counter()` strictly around `.fit(...)`, excluding conversion overhead). Full hardware/software specs, reproduction scripts, and all 13 configurations are in [`benchmark/RESULTS.md`](benchmark/RESULTS.md).

| Algorithm | Configuration | Julia `Float64` | Julia `Float32` | Python `metric-learn` (`Float64`) | Speedup (`F64` / `F32`) |
|---|---|---:|---:|---:|---:|
| `Covariance` | `n=1000, d=50` | **1.17 ms** | **1.15 ms** | 2.80 ms | **2.39×** / **2.45×** |
| `Covariance` | `n=5000, d=100` | **13.49 ms** | **8.70 ms** | 10.78 ms | **0.80×** / **1.24×** |
| `ITML` | `n=500, d=30, pairs=500` | **55.85 ms** | **52.49 ms** | 736.80 ms | **13.19×** / **14.04×** |
| `ITML` | `n=1000, d=100, pairs=1000` | **233.42 ms** | **169.72 ms** | 2032.15 ms | **8.71×** / **11.97×** |
| `NCA` | `n=300, d=20, r=5, max_iter=100` | **69.47 ms** | **64.66 ms** | 137.52 ms | **1.98×** / **2.13×** (`1.98×/iter`) |
| `LMNN` | `n=300, d=20, r=5, k=3, max_iter=200` | **414.65 ms** | **266.36 ms** | 3628.98 ms | **8.75×** / **13.62×** |
| `LMNN` | `n=600, d=50, r=10, k=3, max_iter=150` | **898.74 ms** | **840.27 ms** | 13506.89 ms | **15.03×** / **16.07×** |
| `MLKR` | `n=300, d=20, r=20, max_iter=100` | **191.10 ms** | **189.10 ms** | 334.00 ms | **1.75×** / **1.77×** |
| `LFDA` | `n=500, d=30, r=10, C=5, k=7` | **1.67 ms** | **1.45 ms** | 5.02 ms | **3.01×** / **3.47×** |
| `LFDA` | `n=1500, d=50, r=10, C=5, k=7` | **15.40 ms** | **11.81 ms** | 34.55 ms | **2.24×** / **2.92×** |

For `Covariance` in the `n > 2d` regime, `MetricLearn.jl` uses an exact R-SVD via blocked compact-WY QR (`LAPACK.geqrt!` without forming $Q$ or $X_c X_c^\top$), achieving parity with `np.cov` + `pinvh` while strictly preserving $\kappa(X)$ instead of squaring it to $\kappa(X)^2$. For `NCA`, `Optim.LBFGS` (Hager–Zhang line search) is `1.63×–1.98×` faster per L-BFGS iteration than SciPy's `L-BFGS-B` (`r = 20`: 86 vs 37 iterations; `r = 5`: 42 vs 42 iterations). See [`NOTES.md`](NOTES.md) for all documented numerical differences vs `metric-learn 0.7.0`.

## Running Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Acknowledgments

Code implementation and numerical audits for `MetricLearn.jl` were carried out with assistance from Neon.

## License & Attribution

`MetricLearn.jl` is released under the **BSD 3-Clause License** (see [`LICENSE`](LICENSE)), compatible with [`scikit-learn-contrib/metric-learn`](https://github.com/scikit-learn-contrib/metric-learn).

If you use metric learning algorithms inspired by `metric-learn`, please also cite the `metric-learn` JMLR paper alongside the original algorithm papers:

```bibtex
@article{devazelhes2020metriclearn,
  author  = {William de Vazelhes and CJ Carey and Yuan Tang and Nathalie Vauquier and Aur{\'e}lien Bellet},
  title   = {metric-learn: Metric Learning Algorithms in Python},
  journal = {Journal of Machine Learning Research},
  year    = {2020},
  volume  = {21},
  number  = {138},
  pages   = {1--6},
  url     = {http://jmlr.org/papers/v21/19-678.html}
}
```
