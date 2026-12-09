# MetricLearn.jl

Idiomatic, high-performance, and numerically stable distance metric learning in Julia,
inspired by [`scikit-learn-contrib/metric-learn`](https://github.com/scikit-learn-contrib/metric-learn) (de Vazelhes et al., JMLR 2020).

## Design Principles

- **Column-major convention**: data matrices `X` have size `(d, n)` where `d` is the number of features and `n` is the number of observations (matching `Distances.jl` and `MultivariateStats.jl`).
- **Generic floating-point precision**: supports any `T <: AbstractFloat` (`Float64`, `Float32`, etc.) without hardcoded `Float64` allocations.
- **Numerical stability**: factorization-based linear algebra (`svd!`, `eigen`, `cholesky`), exact symmetrization `Symmetric((M + M') / 2)`, negative eigenvalue truncation `max(λ, zero(T))`, and low-rank pairwise distance evaluation in the projected Euclidean space.
- **Lightweight core dependencies**: only `LinearAlgebra`, `Statistics`, `Random`, `Distances`, and `StatsAPI` in `Project.toml`. Verification dependencies (`PythonCall`, `Aqua`, `JET`, `FiniteDifferences`) live exclusively in `test/Project.toml`.

## Quick Start

```julia
using MetricLearn

# Column-major data: d = 4 features, n = 100 observations
X = randn(4, 100)

model = fit(Covariance(), X)
L = components(model)          # (r, d) projection matrix
M = mahalanobis_matrix(model)  # Symmetric (d, d) matrix with M ≈ L' * L
Z = transform(model, X)        # (r, n) projected data
D = pairwise_distance(model, X)
```

## License

BSD 3-Clause License (see `LICENSE`), compatible with `scikit-learn-contrib/metric-learn`.
