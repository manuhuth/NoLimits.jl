# Multistart

Nonlinear models frequently have multiple local optima, making the estimated parameters sensitive to initialization. The `Multistart` wrapper addresses this by running multiple fits from different initial parameter values and selecting the best result. This strategy is especially important for complex models where a single optimization run provides limited confidence that the global optimum has been found.

`Multistart` operates as a method-agnostic wrapper around `fit_model`: it samples many candidate starting points, **screens** them with a cheap log-likelihood evaluation to identify the most promising ones, then fully optimizes only the top candidates. Because each optimization is independent, the runs can be executed in parallel.

The call pattern is:

```julia
res_ms = fit_model(ms, dm, method; kwargs...)
```

where `ms` is a `NoLimits.Multistart(...)` object and `method` is any fitting method, or a [chain of methods](index.md#Chains-of-Methods), which then runs from every start.

## Supported Methods

`Multistart` wraps any `FittingMethod` and has been tested with:

- `MLE`
- `MAP`
- `Laplace`
- `MCEM`
- `SAEM`
- `VEM`
- `BayesVEM`
- `VI` (see note below)
- `MCMC` (supported, but usually not recommended as a primary restart strategy)

## Recommendation

`Multistart` is most beneficial for optimization- and EM-based methods (`MLE`, `MAP`, `Laplace`, `MCEM`, `SAEM`, `VI`), where the choice of starting values strongly influences which local optimum is found.

For `MCMC`, multistart is technically supported but generally not recommended as the primary strategy. In most Bayesian workflows, tuning sampler settings and chain diagnostics is more effective than varying initial values across restarts.

## Constructor

```julia
using NoLimits
using Random
using SciMLBase

ms = NoLimits.Multistart(;
    dists=NamedTuple(),
    n_draws_used=10,                 # starts that are fitted
    n_draws_requested=10,            # candidates; more than n_draws_used turns screening on
    sampling=:random,                # :random or :lhs
    serialization=EnsembleThreads(), # controls parallelism across starts
    rng=nothing,                     # nothing: fresh Xoshiro(42) per fit_model call
    progress=true,
    screening=:prior_mean,           # :prior_mean or :ebe
    ebe_maxiters=30,
)
```

- `screening` - Phase-1 screening criterion (see [Two-Phase Workflow](#two-phase-workflow)). `:prior_mean` (default) evaluates each candidate with the random effects at their prior means; `:ebe` runs a short empirical-Bayes optimization (capped at `ebe_maxiters` iterations) and scores the Laplace approximation of the marginal log-likelihood at the resulting modes (the joint log-density plus `n_b/2 · log(2π) - ½ log det(-H)`). Individuals that share a random-effect level (nested designs) are scored together as one batch, with one mode solve and one Hessian per batch and candidate; otherwise each individual is its own batch. Support edges of bounded random effects and simplex-valued random effects are treated as in [Laplace](laplace.md). When a single individual spans several levels of a grouping column, the `:prior_mean` score is used instead, with a warning.
- `ebe_maxiters` - maximum iterations of each inner EB optimization (one per individual or batch) when `screening=:ebe`. Default `30`.
- `progress` - enables or disables the progress bar. Default `true`.

## Two-Phase Workflow

`Multistart` uses a two-phase approach to avoid running full optimizations from all sampled candidates:

**Phase 1 - Screening.** All `n_draws_requested` candidates are evaluated cheaply by computing the observation log-likelihood with the random effects at their prior means (no random-effects optimization) using a pre-compiled ODE and covariate cache. Candidates are ranked by this screening log-likelihood and the top `n_draws_used` are selected via a partial sort - no full optimization is performed during this phase.

**Phase 2 - Optimization.** The selected `n_draws_used` candidates are passed to the wrapped fitting method as independent starting points. Each run produces a full `FitResult`. The best run is returned: for `Laplace`, `FOCEI`, `SAEM`, `MCEM` and `VEM` the one with the highest marginal log-likelihood at its estimate, otherwise the one with the best final objective (see below).

If `n_draws_requested == n_draws_used`, Phase 1 is skipped entirely - no screening cache is built and all candidates proceed directly to optimization.

### Progress Logging

At the start of each `fit_model` call, a summary is logged:

```
┌ Info: Multistart
│   candidates = 20
│   selected = 5
│   varying = "a, σ"
│   screening = :prior_mean
│   best_screening_ll = -12.4
└   worst_screening_ll = -18.7
```

- `candidates` - total starting points generated (= `n_draws_requested`, after any automatic adjustment).
- `selected` - candidates forwarded to full optimization (= `n_draws_used`).
- `varying` - names of parameters whose values differ across starts (those with a prior or an entry in `dists`).
- `best_screening_ll` / `worst_screening_ll` - log-likelihood range of the selected candidates with the random effects at their prior means. With `screening = :ebe` the keys are `best_screening_laplace_ll` / `worst_screening_laplace_ll`, the range of the Laplace scores. Omitted when screening is skipped (`candidates == selected`); when all candidates produce non-finite likelihoods, only the best key is logged, with the value `"all -Inf"`.
- `screening` - the screening criterion (`:prior_mean` or `:ebe`), logged when screening runs.

### Screening and Method Direction

Screening ranks candidates by the screening log-likelihood (higher is better) for every method. Starting MCMC from a high-likelihood region also improves early mixing.

Screening uses `constants` but ignores `penalty`, `constants_re`, priors and `extra_objective`. For models without random effects, `screening=:ebe` scores the observation log-likelihood, as `:prior_mean` does.

## How Starts Are Built

Starting points are constructed as follows:

- **Start 1** is always the model's default initial fixed-effect values (it counts towards `n_draws_requested`, so `n_draws_requested - 1` candidates are sampled) (obtained via `get_θ0_untransformed`).
- **Subsequent starts** are sampled independently for each parameter, drawing from:
  - the distribution specified in `ms.dists` for that parameter name, if provided;
  - the fixed-effect prior, if one is defined;
  - otherwise, the parameter retains its default value across all starts.

Sampling distributions are bounded to the natural-scale bounds of each parameter before drawing, whether they come from `dists` or from a prior: a univariate distribution that puts mass outside the bounds is truncated to them, and a multivariate one is replaced by its per-coordinate truncated marginals (dropping the joint correlation). Both cases emit a warning naming the parameter and its bounds. If a distribution has no mass at all inside the bounds, an error is raised before fitting begins, as is any sampled value that still violates its bounds. If no parameter has a distribution, a warning says that all candidates equal the initial values.

## Distribution Inputs

The `dists` argument is a `NamedTuple` keyed by fixed-effect names. The expected distribution type depends on the parameter structure:

- **Scalar parameters**: a univariate distribution (e.g., `Normal(...)`).
- **Vector or matrix parameters**: either a single multivariate/matrix-variate distribution, or an array of element-wise univariate distributions with the shape of the parameter (entries may be `nothing` to keep the initial value).

Invalid entries raise an error naming the parameter. Sampled starts must match the parameter's stored shape and satisfy its bounds. A `ProbabilityVector` draw must be on the open simplex, a `DiscreteTransitionMatrix` draw must have probability rows on the open simplex, and a `ContinuousTransitionMatrix` draw must be a generator with positive off-diagonal rates. For `RealDiagonalMatrix`, sample the vector of diagonal entries.

For PSD matrix parameters, `Multistart` can symmetrize a sampled matrix and apply a small diagonal perturbation if needed.

## Sampling Modes

Two sampling strategies are available:

- **`sampling=:random`** - Draws are taken directly from the specified distributions.
- **`sampling=:lhs`** - Latin Hypercube Sampling is used when the distribution supports quantile-based inversion, producing more uniform coverage of the parameter space. A multivariate normal or log-normal distribution is sampled by stratifying standard-normal scores and mapping them through the Cholesky factor of the (log-scale) covariance, so its correlation is kept. For distributions where a direct LHS quantile path is unavailable, the method falls back to random draws.

## Requested vs. Used Draws

The `n_draws_requested` and `n_draws_used` parameters control the two phases:

| Parameter | Phase | Effect |
|---|---|---|
| `n_draws_requested` | Screening | Total candidates, including the model's initial values as candidate 1. More candidates give better coverage but increase screening cost. |
| `n_draws_used` | Optimization | Candidates forwarded to full optimization. Larger values improve coverage but increase runtime proportionally. |

If `n_draws_used` exceeds `n_draws_requested`, the number of requested draws is automatically increased to match and a warning is emitted.

With `n_draws_requested == n_draws_used` (the default, 10 starts) nothing is screened: all candidates proceed directly to optimization without any pre-evaluation.

## Scoring and Best-Run Selection

After all fits complete, each successful run is scored by its objective from `get_objective`. `VI` reports the final ELBO, which is maximized, so its objective is negated for the score. A non-finite objective scores `Inf`.

`Laplace`, `FOCEI`, `SAEM`, `MCEM` and `VEM` runs are scored by the negated marginal log-likelihood at each run's estimate, plus `penalty` and `extra_objective`. Their objectives are not enough to choose a run. The final complete-data Q of `SAEM` and `MCEM` is not comparable across estimates: a run near a collapsed random-effect scale can have a much larger Q and a much lower likelihood. The objectives of `Laplace` and `FOCEI` are approximations, and of many runs the one with the lowest objective is often one whose approximation error is large. The marginal log-likelihood is computed by importance sampling, batch by batch: half of the draws come from a t distribution at the empirical Bayes mode, half from the random-effect distribution, so a second mode is found as well. All runs start from the same random seeds, which makes the difference between two runs more exact than each value (least for effects drawn by rejection, as gamma effects); the standard error of the difference takes this into account. Runs that cannot be the best one keep 128 draws per batch, close runs get more, at most 1000 on average. Runs that end at the same estimate share one value, and nothing is computed when all runs do. A warning says when the approximate value prefers another run by more than 1, and when the objective of the returned `Laplace` or `FOCEI` run is more than 1 away from its marginal log-likelihood. `get_objective` still returns the objective of the method. A run whose value cannot be computed scores `Inf` and is ranked last. Models with a simplex-valued random effect (`MvLogitNormal`, `Dirichlet`) or with `re_correlation` keep the approximate value (the objective, or the Laplace approximation for `SAEM`, `MCEM` and `VEM`), because draws from the distribution of a simplex-valued effect can miss the values that fit the data without any sign, and the sampler needs independent levels. `BayesVEM` runs are scored by their bound. Use [`get_marginal_likelihood`](@ref) to compare the returned run with other fits.

The run with the lowest score is selected as the best result:

```julia
best = get_multistart_best(res_ms)
best_idx = get_multistart_best_index(res_ms)
```

If some runs throw, a warning gives their number; the errors are available from `get_multistart_errors`. If all runs throw, `Multistart` raises an error listing the distinct errors. If no run reaches a finite objective, a warning says that the returned best run is not an estimate.

## Parallelism and RNG Behavior

The `ms.serialization` field controls execution of the individual fits and defaults to `EnsembleThreads()`:

- **`EnsembleThreads()`** (default): Fits run in parallel across available threads.
- **`EnsembleSerial()`**: Fits run sequentially in a single thread.

Other ensembles (for example `EnsembleDistributed()`) are not supported, and the `Multistart` constructor raises an `ArgumentError` for them, as `fit_model` does.

Screening (Phase 1) scores the candidates one after another, independent of `ms.serialization`; only Phase 2 (the full optimizations) is parallelized. A `:prior_mean` score evaluates the individuals with the `serialization` keyword of `fit_model` (default `EnsembleThreads()`), `:ebe` scores are computed serially.

Random number generator behavior depends on how `rng` is supplied. The constructor default `rng = nothing` creates a fresh `Xoshiro(42)` at every `fit_model(ms, ...)` call, so a multistart fit is reproducible by default, also when the same `Multistart` object is reused. The starts are sampled from this generator.

Each start always receives its own internally spawned child RNG, so threaded starts never share generator state.

- If `rng` is not passed to `fit_model(ms, ...)`, the child RNGs are seeded from the `Multistart` `rng`.
- If `rng` is explicitly provided in the fit keywords, the child RNGs are seeded from that generator instead.

## Fit Keyword Forwarding

All fit keywords are forwarded to the wrapped method, with one exception:

- **`theta_0_untransformed`** is kept as an additional start 1 that bypasses screening, so `n_draws_used + 1` fits run.

All other keywords - such as `constants`, `constants_re`, `ode_args`, `ode_kwargs`, `serialization`, and `store_data_model` - are passed through unchanged.

## Multistart Result Accessors

The `MultistartFitResult` provides detailed access to both successful and failed runs:

```julia
ok_runs    = get_multistart_results(res_ms)
ok_starts  = get_multistart_starts(res_ms)

failed_runs   = get_multistart_failed_results(res_ms)   # one `nothing` per failed run
failed_starts = get_multistart_failed_starts(res_ms)
failed_errors = get_multistart_errors(res_ms)

best_run = get_multistart_best(res_ms)
best_idx = get_multistart_best_index(res_ms)
```

Post-processing also works directly on a `MultistartFitResult`, also in the `f(dm, res_ms)` form, dispatching to the best run:

```julia
theta_best = get_params(res_ms; scale=:untransformed)
obj_best   = get_objective(res_ms)

fit_summary = summarize(res_ms)
uq          = compute_uq(res_ms; method=:wald)
resid       = get_residuals(res_ms)
pred        = predict(res_ms, dm; re_mode=:population)
fig         = plot_fits(res_ms)
```

This covers the accessors, `summarize`, `compute_uq`, `get_residuals`, `predict`, `complete_data_loglikelihood`, `get_marginal_likelihood`, `compute_shrinkage`, `compare_parameters`, and every `plot_*` function. `get_multistart_best(res_ms)` is still available whenever the underlying `FitResult` itself is needed. To save memory, the runs keep their estimates and notes but not the full solution object of the optimizer; read the estimates of a run with [`get_params`](@ref).

## Example: Fixed-Effects MLE with Screening

The following example generates 20 candidates via LHS, screens them to the top 5 by log-likelihood, and runs 5 full optimizations:

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        a = RealNumber(0.2)
        sigma = RealNumber(0.5, scale=:log)
    end

    @formulas begin
        y ~ Distributions.Laplace(a, sigma)
    end
end

df = DataFrame(
    ID    = [:A, :A, :B, :B],
    t     = [0.0, 1.0, 0.0, 1.0],
    y     = [0.1, 0.2, 0.0, -0.1],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

ms = NoLimits.Multistart(;
    dists             = (; a=Normal(0.0, 1.0)),
    n_draws_requested = 20,
    n_draws_used      = 5,
    sampling          = :lhs,
)

res_ms = fit_model(ms, dm, NoLimits.MLE(; optim_kwargs=(maxiters=80,)))

best      = get_multistart_best(res_ms)
theta_best = get_params(res_ms; scale=:untransformed)
```

The logged output will look similar to:

```
┌ Info: Multistart
│   candidates = 20
│   selected = 5
│   varying = "a"
│   screening = :prior_mean
│   best_screening_ll = -2.1
└   worst_screening_ll = -8.4
```

## Example: Variational Inference with Multistart

`VI` benefits from multistart when the ELBO landscape is multimodal. The usage is identical to any other method:

```julia
using NoLimits
using DataFrames
using Distributions
using Random
import Turing

model = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        a     = RealNumber(0.0, prior=Normal(0.0, 1.0))
        sigma = RealNumber(0.5, scale=:log, prior=LogNormal(0.0, 0.5))
    end

    @formulas begin
        y ~ Normal(a, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B],
    t  = [0.0, 1.0, 0.0, 1.0],
    y  = [0.1, 0.2, 0.0, -0.1],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

ms = NoLimits.Multistart(;
    n_draws_requested = 10,
    n_draws_used      = 3,
    sampling          = :lhs,
    rng               = Random.Xoshiro(42),
)

res_ms = fit_model(
    ms, dm,
    NoLimits.VI(; turing_kwargs=(max_iter=300, family=:meanfield, progress=false)),
    rng=Random.Xoshiro(1),
)

posterior = get_variational_posterior(res_ms)
objective = get_objective(res_ms)   # final ELBO of the best run (the highest)
```

## Optional: MCMC with Multistart (Supported, Usually Not Recommended)

While multistart is primarily designed for optimization-based methods, it can be used with MCMC when a restart-style sampling workflow is explicitly desired:

```julia
using NoLimits
using DataFrames
using Distributions
import Turing

model = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        a     = RealNumber(0.2, prior=Normal(0.0, 1.0))
        sigma = RealNumber(0.5, scale=:log, prior=LogNormal(0.0, 0.2))
    end

    @formulas begin
        y ~ LogNormal(a, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B],
    t  = [0.0, 1.0, 0.0, 1.0],
    y  = [1.0, 1.1, 0.9, 1.0],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

ms = NoLimits.Multistart(; n_draws_requested=6, n_draws_used=3)

res_ms = fit_model(
    ms, dm,
    NoLimits.MCMC(; sampler=Turing.MH(), turing_kwargs=(n_samples=200, n_adapt=0, progress=false)),
)

chain_best = get_chain(res_ms)
```

Use this pattern only when a restart-style MCMC workflow is explicitly needed.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [Cross-Validation](cv.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
