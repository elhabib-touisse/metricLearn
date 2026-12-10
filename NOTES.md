# Maintainer Notes — Numerical Divergences & Edge Cases vs `metric-learn` 0.7.0

This document records intentional numerical design decisions, edge-case behaviors,
and verified divergences between `MetricLearn.jl` and the Python reference oracle
`scikit-learn-contrib/metric-learn` (`v0.7.0`, `scipy 1.14`, `scikit-learn < 1.6`).

---

## Global Conventions

- **Memory layout**: column-major `X` of size `(d, n)` (`d` features × `n` observations),
  matching `Distances.jl` and `MultivariateStats.jl` (`metric-learn` uses row-major `(n, d)`).
- **Floating-point genericity**: all algorithms preserve `T = float(eltype(X))` (`Float32`,
  `Float64`, etc.) without implicit `Float64` promotion. Tolerances and cutoffs scale
  automatically with `eps(T)`.
- **PSD hygiene**: all returned Mahalanobis matrices are exact `Symmetric{T, Matrix{T}}`
  with identical upper/lower backing triangles; spectral extraction truncates negative
  numerical eigenvalues via `max(λ, zero(T))`.
- **Pairwise distances**: `pairwise_distance(model, X)` (and two-matrix `pairwise_distance(model, X, Y)`) evaluates
  `Distances.pairwise(Euclidean(sqrt(eps(T))), ...; dims=2)` to avoid small negative
  quadratic forms on low-rank metrics and eliminate `O(sqrt(eps(T)))` Gram cancellation
  on identical or nearly identical pairs across FMA/BLAS architectures.

---

## `Covariance` (`src/algorithms/covariance.jl`)

| Aspect | `MetricLearn.jl` | `metric-learn 0.7.0` | Rationale / Impact |
|---|---|---|---|
| **Core factorization** | Exact SVD of scaled centered data $Z = \nu^{-1/2} X_c$: for $n > 2d$ (`Float32`/`Float64`), uses exact R-SVD via compact-WY QR (`LAPACK.geqrt!` on $Z^\top$ without forming $Q$) followed by $d \times d$ `svd!(R')`; otherwise `svd!(Z)`. Yields $L$ directly and $M = \operatorname{Symmetric}(L^\top L)$. | Forms $\Sigma = \text{np.cov}(X)$ explicitly, then `scipy.linalg.pinvh(Σ)` + `components_from_metric(M)`. | Never forms $Z Z^\top$, strictly preserving $\kappa(Z)$ instead of squaring to $\kappa(Z)^2$; R-SVD eliminates computing $V^\top$ when $n \gg d$ (~9–10× faster at `n=5000, d=100`); runs in $\mathcal{O}(dn\min(d,n))$ for $d > n$ and guarantees $M \succeq 0$ by Gram construction. |
| **Singular cutoff `rtol`** | Tests $\lambda_k = \sigma_k^2 > \text{atol} + \text{rtol} \cdot \sigma_1^2$ (default `rtol = d * eps(T)`). | `scipy.linalg.pinvh` tests $|\lambda_k| > \text{atol} + (d \cdot \varepsilon) \cdot \lambda_{\max}$. | Mathematically identical rank decision, including ill-conditioned traps ($\sigma_{\min}/\sigma_{\max} \approx 10^{-10} \Rightarrow \lambda_{\min}/\lambda_{\max} \approx 10^{-20}$ dropped by both). |
| **Compact factor `L`** | Returns `L` of size `(r, d)` where `r = rank(Σ) <= min(d, n)`. | Returns `(d, d)` with zero-padded nullspace rows. | Identical `M = L' * L` and pairwise distances; faster and more stable in low rank / $d > n$. |
| **Constant 1D data (`d = 1`, zero variance)** | Uniform SVD pseudoinverse returns finite $M = [0]$, `L` of size `(0, 1)`. | Special-cases `M.size == 1` with `1.0 / M`, producing `Inf`. | Prevents division-by-zero / `Inf` propagation on degenerate 1D inputs. |

---

## `ITML` (`src/algorithms/itml.jl`)

| Aspect | `MetricLearn.jl` | `metric-learn 0.7.0` | Rationale / Impact |
|---|---|---|---|
| **Dual stopping criterion** | $\|\lambda - \lambda_{\text{old}}\|_1 / (\|\lambda\|_1 + \|\lambda_{\text{old}}\|_1) < \text{tol}$ (Davis et al., 2007). | Single-norm denominator in relative change of $\lambda$ (approx. $2\times$ larger reported residual). | At loose `tol = 1e-3`, Julia stops ~2–4 sweeps earlier ($\|M_{\text{jl}} - M_{\text{py}}\|_\infty \approx 10^{-3}$). At tight `tol = 1e-12`, both converge to the unique strictly convex optimum $M^*$ within $10^{-12}$–$10^{-11}$. |
| **Rank-1 updates & symmetry** | In-place upper-triangular `BLAS.syr!('U', β, Mv, M)` + `mul!(Mv, Symmetric(M, :U), v)` (0 allocations/sweep), mirrored with `copytri!` and guarded by `project_psd`. | Dense matrix rank-1 updates. | Halves update FLOPs, eliminates upper/lower asymmetry drift across sweeps, and preserves exact symmetry. |
| **Positive-definiteness guard** | Checks `denom_β = 1 - δα p > 0` and `isfinite(β)` before updating. | Standard Bregman step. | Algebraically $1 + \beta p = 1 / \text{denom\_}\beta > 0$, preserving $\det(M') = \det(M)/\text{denom\_}\beta > 0$; for downdates ($\beta < 0$), $\text{denom\_}\beta = 1 + |\delta\alpha| p > 1$ has zero cancellation. |
| **Nullspace / singular-prior guard (`v ∈ ker(M)`)** | Skips pairs with `p <= d * eps(T) * tr(M) * ‖v‖₂²`. | Requires SPD prior; raw `p <= 0` check alone is vulnerable to `+1e-17` roundoff in $\ker(M_0)$. | Prevents $p \approx +10^{-17}$ on dissimilar pairs in $\ker(M_0)$ from blowing up $\lambda_k \sim 1/p \approx 10^{16}$, poisoning `norm_sum` and causing premature stopping. Scale-invariant in both `X` and `M`. |
| **Overflow-safe slack update** | $\xi_k \leftarrow \xi_k / (1 + \delta\alpha \xi_k / \gamma)$ with `gamma_proj = isinf(γ) ? 1 : γ / (γ + 1)`. | $(\gamma \xi_k) / (\gamma + \delta\alpha \xi_k)$. | Avoids overflow for very large $\gamma$ (especially in `Float32`) and natively supports hard constraints (`gamma = Inf`). |
| **Automatic bounds (`bounds === nothing`)** | 5th and 95th percentiles of squared distances under prior $M_0$ over random pairs from `X`, with degenerate-zero safeguards. | 5th and 95th percentiles of pairwise distances on input points / pairs. | Identical scale to Euclidean squared distances for `prior = :identity`, and automatically scale-consistent when `prior = :covariance` or a custom SPD `M0` is used. |
| **`prior = :covariance` scope** | Computed on the entire dataset `X` via `mahalanobis_matrix(fit(Covariance(), X))`. | In pair-input mode, can be estimated from the subset of points participating in the pairs. | Consistent prior across supervised and weakly-supervised `fit` dispatches on the same dataset `X`. |
| **Non-BLAS floats (`BigFloat`)** | `_itml_bregman!` and `_sym_rank1_update!` support arbitrary `AbstractFloat`; final `project_psd` / `components_from_metric` use LAPACK `eigen` (`Float32`/`Float64`). | NumPy/SciPy `float64`/`float32`. | Full `BigFloat` end-to-end `fit` would require an external generic eigensolver (excluded to keep core `Project.toml` lightweight). |

---

## `NCA` (`src/algorithms/nca.jl`)

| Aspect | `MetricLearn.jl` | `metric-learn 0.7.0` | Rationale / Impact |
|---|---|---|---|
| **Optimizer & initial step** | `Optim.OnceDifferentiable` (public API across `Optim 1.9+ / 2.x`) with `Optim.LBFGS(; alphaguess=Optim.LineSearches.InitialStatic(; alpha=one(T), scaled=true))` and Hager–Zhang line search (`g_abstol = tol`, `f_reltol = 0`). | `scipy.optimize.minimize(..., method='L-BFGS-B')` (Moré–Thuente line search, `ftol`/`gtol`). | Scaling the first step by `1 / ‖g_0‖` is critical for NCA: an unscaled `alpha = 1` first step saturates `exp(-d^2)` into flat 1-NN plateaus (`‖∇f‖ ≈ 0`) on iteration 1. |
| **Non-convexity & scale degeneracy** | Unregularized NCA objective $f(L) = \sum_i p_i$ (Goldberger et al., 2004). | Same unregularized objective. | On linearly separable datasets, $f(c L)$ approaches an integer plateau as $c \to \infty$, so stopping norm $\|L\|$ depends on line-search path; at finite interior optima ($0 < \|L^*\| < \infty$), both converge to identical $f(L^*)$ (`~1e-13`) and identical rotation-invariant $M = L^\top L$ (`~1e-6`–`1e-5`). |
| **Log-sum-exp, subnormals & centering** | Pre-centers `X` once and centers `Z` in-place before BLAS-3 Gram distances, shifts each column by $m_i = \min_{k \neq i} d_{ki}$, and flushes exponents $\Delta < \log(\text{floatmin}(T) \cdot n)$ directly to `zero(T)`. | Row-wise shift in SciPy/NumPy. | Eliminates catastrophic cancellation on large-offset uncentered data (`X .+ 1e4`), prevents `exp` overflow/underflow, and eliminates IEEE-754 subnormal slowdowns (1.3×–1.8× faster softmax at large `‖L‖`) with zero precision loss. |
| **Gradient computation** | Pre-allocated `_NCAWorkspace` functor computing $f(L)$ and $\nabla_L(-f) = 2 Z (S - \operatorname{Diag}(S \mathbf{1})) X_c^\top$ via BLAS-3 GEMMs with `0` heap allocations per `fg!` call. | Allocates intermediate `(n, n)` / `(r, n)` arrays per objective evaluation. | Eliminates GC pressure inside L-BFGS while matching the exact analytical gradient (`FiniteDifferences` verified). |
| **`:auto` / `:lda` initialization** | Regularized SVD-based Fisher LDA (`reg = 1e-4 * σ_max²`) when `r <= min(d, C - 1)` and `n > C`, falling back cleanly to `:pca` when within-class variance is zero. | `sklearn.discriminant_analysis.LinearDiscriminantAnalysis` / `PCA`. | Works cleanly for `d > n`, collinear features, and `Float32`/`Float64` with zero extra dependencies. |

---

## `LMNN` (`src/algorithms/lmnn.jl`)

| Aspect | `MetricLearn.jl` | `metric-learn 0.7.0` | Rationale / Impact |
|---|---|---|---|
| **Pull / push weighting (`regularization = μ`)** | Follows Weinberger & Saul (JMLR 2009, Eq. 11) explicitly: $\varepsilon(L) = (1 - \mu)\,\varepsilon_{\text{pull}}(L) + \mu\,\varepsilon_{\text{push}}(L)$ with $\mu \in [0, 1]$ (larger $\mu$ = stronger push). | Docstring states only *"Relative weight between pull and push terms, with 0.5 meaning equal weight"* without giving the formula; observed behavior in `0.7.0` is the complement $\text{reg}\cdot\varepsilon_{\text{pull}} + (1 - \text{reg})\cdot\varepsilon_{\text{push}}$ (`regularization=1.0` = pure pull, `0.0` = pure push), inverted relative to Weinberger & Saul Eq. 11. | Identical at default `0.5`; for arbitrary $\mu$, `MetricLearn.LMNN(regularization = μ)` matches `metric_learn.LMNN(regularization = 1 - μ)` to `~1e-15`–`1e-10` at convergence. |
| **Target neighbors & class sizes** | Fixed Euclidean `n_neighbors` same-class neighbors per sample (excluding self-edges); requires `min_class_size >= n_neighbors + 1` and `>= 2` classes. | Checks class counts against `n_neighbors`. | Strictly avoids self-edges or degenerate single-class inputs. |
| **Incremental `G_M` + drift refresh** | Tracks per-target (`Matrix{Int}`) and per-impostor (`Matrix{Int32}`, bounded by `k`) active counts in double-buffered arrays; updates `G_M` in-place via `BLAS.syr!` on changed pairs only (short-circuited when `μ == 0`), with exact BLAS-3 Laplacian refresh every 50 accepted steps. | Incremental outer-product updates on active set changes. | Zero heap allocations in hot loop; `Int32` halves the two `n × n` count buffers (`200 MB` saved at `n = 5000`); periodic refresh prevents long-run float drift in `Float32` and `Float64`. |
| **Bold-driver backtracking & `max_iter` accounting** | Executes up to `max_iter` candidate steps with identical bold-driver factors (`× 1.01` accepted, `× 0.5` rejected with rollback of `L` and `G_M`); each rejected step counts toward `max_iter`. | Runs `1:(max_iter - 1)` (`max_iter - 2` gradient updates because iter 1 evaluates `L0`) and halves `η` in an inner backtracking loop without consuming outer iterations. | Guarantees monotonic descent $\varepsilon(L_{t+1}) \le \varepsilon(L_t)$. At convergence, both reach the exact same `M` (`~1e-15`–`1e-10`). On unconverged runs truncated at `max_iter`, the 2 extra accepted steps (at grown `η`) explain lower Julia objectives (e.g., `JL(max_iter - 2)` matches `Py(max_iter)` to `~1e-14`–`1e-11`). |
| **Shared linear initialization (`src/init.jl`)** | `NCA`, `LMNN`, and `MLKR` share identical audited `_init_linear_matrix` (`:auto`, `:identity`, `:pca`, `:lda`, `:random`, custom `L0`). | Each estimator invokes `sklearn` PCA/LDA helpers. | Consistent initialization semantics across all linear projection learners without extra dependencies. |

---

## `MLKR` (`src/algorithms/mlkr.jl`)

| Aspect | `MetricLearn.jl` | `metric-learn 0.7.0` | Rationale / Impact |
|---|---|---|---|
| **Optimizer & initial step** | `Optim.OnceDifferentiable` with `Optim.LBFGS(; alphaguess=Optim.LineSearches.InitialStatic(; alpha=one(T), scaled=true))` and Hager–Zhang line search (`g_abstol = tol`, `f_reltol = 0`). | SciPy `minimize(..., method='L-BFGS-B')` / CG. | Same gradient-scaled first step as `NCA` avoids early saturation of `exp(-d²)` into flat nearest-neighbor plateaus; at interior local minima, both converge to matching loss $\mathcal{L}(L^*)$ and rotation-invariant $M = L^\top L$. |
| **Pre-centering & anti-subnormal softmax** | Centers `X` and `y` once before optimization, centers `Z` in-place before BLAS-3 Gram distances (clamped `>= 0`), shifts each column by $m_i = \min_{k \neq i} d_{ki}$, and flushes exponents $\Delta < \log(\text{floatmin}(T) \cdot n)$ to `zero(T)`. | Standard NumPy/SciPy evaluation. | Exact shift invariance on both `X` and `y` eliminates catastrophic cancellation on large offsets (`X .+ 1e4`, `y .+ 1e5`), guarantees `0` heap allocations per `fg!` call and `0` IEEE-754 subnormals in `Float32`/`Float64`. |
| **Initialization (`init`)** | Rejects `init = :lda` with `ArgumentError` (continuous regression target); `:auto` selects `:pca` if `r < min(d, n)` else `:identity`. | Same `:auto` / `:pca` / `:identity` / `:random` / matrix rules. | Shared with `src/init.jl` with explicit validation for continuous targets. |

---

## `LFDA` (`src/algorithms/lfda.jl`)

`MetricLearn.LFDA` implements Sugiyama (JMLR 2007, Eqs. 15–17 & Section 3.2) strictly via the manifestly positive semidefinite per-class Laplacian decomposition ($O(\max_c n_c^2 + d^2)$ memory) and regularized spectral whitening. Black-box testing of `metric_learn.LFDA 0.7.0` reveals upstream defects that `MetricLearn.jl` intentionally does **not** replicate:

| Aspect | `MetricLearn.jl` | `metric-learn 0.7.0` | Rationale / Impact |
|---|---|---|---|
| **Sample-permutation invariance & local scaling $\sigma_i$** | Exact per-class $k$-th Euclidean neighbor distance $\sigma_i = \|x_i - x_i^{(k)}\|_2$ (excluding self), invariant under any sample permutation (`rel_M < 1e-12`), translation, and scaling. | Standalone Python tests (`metric_learn 0.7.0`) confirm deterministic re-fits (`~1e-15`) and invariance to swapping whole class blocks (`~1e-15`), but break invariance under intra-class row permutations even with zero distance ties and distinct eigenvalues (`rel_M = 0.06–0.23` on tie-free Gaussian `60×4`, `0.11–0.50` under class-0 reversal at `k = 1, 2`, `0.35–0.79` on deduplicated `Iris 149×4` with distinct eigenvalues `[135.63, 6.46, 4.57, 3.30]`, and `NaN` under `:weighted` on a symmetric regular 4-simplex). | Reproducing an intra-class row-order bug would violate fundamental mathematical validity; `MetricLearn.LFDA` is verified directly against textbook Sugiyama (2007) to `1e-12`. |
| **Default & upper bound on `k`** | Defaults to `min(7, min_class_size - 1)` (Sugiyama's $k = 7$ heuristic) and validates `1 <= k <= min_class_size - 1`. | Docstring and implementation bound `k` by `min(7, n_features - 1)` (number of features rather than class size), warning/clamping even when `n_c >> d`. | Local scaling is defined over intra-class samples, not feature dimensions. |
| **Between-class scatter $\widetilde{S}^{(b)}$** | Exact Sugiyama Eq. (15) intra-class weight $A_{ij}(1/n - 1/n_c)$, rewritten in cancellation-free PSD form $\sum_c n_c \mu_c \mu_c^\top + \sum_c (1/n_c - 1/n)\widetilde{X}_c B_c \widetilde{X}_c^\top$ so $0 \preceq \widetilde{S}^{(b)} \preceq S^{(t)}$. | Black-box spectral reconstruction shows $\widetilde{S}^{(b)}_{\text{py}} = S_{\text{diff}} + (1 + n_c/n)\widetilde{S}^{(w)}_{\text{py}}$ (exceeding total scatter $S^{(t)}$ on diagonal entries). | Guarantees positive semidefinite scatter matrices and exact Sugiyama generalized eigenvalues $\lambda_j \ge 0$. |
| **Singular $\widetilde{S}^{(w)}$ (`d > n`, collinear, $\sigma_i = 0$)** | Guarded affinity ($A_{ij} = \mathbb{I}(x_i = x_j)$ when $\sigma_i \sigma_j = 0$) + spectral whitening with continuous spectral floor `floor = max(1e-3, 30 * sqrt(eps(T))) * λ_max` (`denom = max(λ_w, floor)`: zero bias for well-conditioned eigenvalues, zero cliff discontinuity across the threshold); canonicalized column signs. | Unguarded `eigsh`/`eigh` can emit `LinAlgWarning`, negative eigenvalues, and `NaN` in `sqrt(vals)` under `:weighted`. | Finite, deterministic, continuous, well-conditioned PSD models in `Float32` and `Float64` across all regimes including `d > n`, $\kappa(S_w) \ge 10^{13}$, collinear features, and duplicate points. |
