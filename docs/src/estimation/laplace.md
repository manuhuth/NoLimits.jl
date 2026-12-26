# Laplace

The Laplace approximation is a widely used technique for integrating out random effects in nonlinear mixed-effects models. Rather than evaluating the marginal likelihood integral exactly - which is intractable for nonlinear models - the Laplace method approximates it via a second-order Taylor expansion around the empirical Bayes (EB) mode of each individual's random-effects vector. The resulting closed-form approximation can be optimized over the fixed effects using standard gradient-based methods, combining computational efficiency with support for complex nonlinear model structures.

## Applicability

- Requires a model with random effects.
- With every fixed effect in `constants`, `fit_model` evaluates the objective at those values
  without optimizing; [`evaluate_objective`](@ref) returns that value directly.
- Supports nonlinear models, including ODE-based models.
- Simplex-valued random effects (`MvLogitNormal`, `Dirichlet`) with `d + 1` components are
  integrated in their `d` additive-log-ratio coordinates `u_k = log(η_k / η_{d+1})`; the prior
  density in `u` includes the Jacobian of the change of variables. Empirical Bayes estimates
  are the modes in these coordinates, reported on the natural scale (they sum to 1).
- For a `Distributions.Laplace` outcome, whose log-density is piecewise linear in the location,
  the curvature of a batch is the Fisher information, as in [FOCEI](focei.md) with
  `interaction = true`, so `Laplace` and `FOCEI` have the same objective for such a model. The
  exact Hessian is not used there: its data term is 0 for a prediction that is linear in the
  random effects, and at an empirical Bayes mode on a kink (an observation with zero residual)
  it is one-sided, on a side set by rounding. A batch with an outcome family without closed-form
  Fisher information next to it, or with a `Distributions.Laplace` that is censored, truncated or
  part of a mixture or product, keeps the exact Hessian, and `fit_model` warns; use
  [SAEM](saem.md) or [MCEM](mcem.md) for such a model.
  [`get_marginal_likelihood`](@ref) and [GHQuadrature](ghquadrature.md) scale their quadrature
  rule by the Fisher-information curvature for these outcomes, and need a higher `level` than
  for smooth outcomes.
- A `Distributions.Laplace` random effect has a kink at its location, and empirical Bayes
  modes often sit exactly there. `Laplace` and `FOCEI` then split the integral at the kink;
  see [Modes at the Kink of a Laplace Random Effect](#Modes-at-the-Kink-of-a-Laplace-Random-Effect).

- Random effects with bounded support (for example `Exponential`, `Uniform`, or a
  `truncated` distribution) are handled by a one-sided approximation when an EB mode lies on
  or near the support edge; see [Modes on the Support Edge](#Modes-on-the-Support-Edge). For
  `Gamma`, `Weibull` and `Beta` random effects the density is kept exact; see
  [Power Densities at a Support Edge](#Power-Densities-at-a-Support-Edge).
- A random effect on a lag time (for example `x(max(t - lag, 0.0))`) gives the log-likelihood a
  kink where the lag passes an observation time; with a bolus dose it jumps there. `Laplace` and
  `FOCEI` fits then often stop short of the optimum. Use [SAEM](saem.md), with a bolus dose from
  several starts.

If the model has no random effects, `Laplace` will raise an error. Use a fixed-effects method such as [`MLE`](mle.md) or [`MAP`](mle.md#MAP-Estimation) instead.

## Basic Usage

The following example fits a simple nonlinear mixed-effects model with a single subject-level random effect.

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2)
        b = RealNumber(0.1)
        sigma = RealNumber(0.3, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta_id = RandomEffect(TDist(6.0); column=:ID)
    end

    @formulas begin
        mu = a + b * t + exp(eta_id)   # nonlinear in random effects
        y ~ Normal(mu, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y = [1.0, 1.3, 0.9, 1.2, 1.1, 1.5],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

res = fit_model(dm, NoLimits.Laplace(; optim_kwargs=(maxiters=100,)))
```

## Constructor Options

The `Laplace` constructor exposes options that control the outer fixed-effects optimization, the inner EB optimization, Hessian stabilization, and the computational strategy for log-determinant gradients. Most users only ever touch `optim_kwargs` and, on hard problems, the Hessian-stabilization group. The shipped defaults are:

| Keyword | Default | What it controls |
| --- | --- | --- |
| `optimizer` | `LBFGS(m = 20, linesearch = BackTracking(maxstep = 1.0))` | outer optimizer over fixed effects |
| `optim_kwargs` | `(; maxiters = 1000)`, plus `reltol = 1e-12` for an Optim.jl optimizer | outer optimizer settings |
| `adtype` | `AutoForwardDiff()` | backend for the θ-derivatives of the analytic outer gradient; `AutoEnzyme()` for reverse mode |
| `inner_optimizer` | `NewtonInner(x_abstol = 1e-8)` | optimizer for the per-batch EB modes |
| `inner_kwargs` | `NamedTuple()` | settings for the LBFGS inner path (opt-in or Newton fallback) |
| `inner_adtype` | `AutoForwardDiff()` | AD backend for the inner problem |
| `inner_grad_tol` | `:auto` | inner gradient tolerance (`1e-8` non-ODE, `1e-2` ODE) |
| `multistart_n` | `50` | EB starting points drawn per batch |
| `multistart_k` | `10` | EB starting points actually optimized |
| `multistart_grad_tol` | `inner_grad_tol` | tolerance for accepting an EB restart |
| `multistart_max_rounds` | `1` | EB restart rounds |
| `multistart_sampling` | `:lhs` | how EB starting points are drawn |
| `multistart_progress` | `false` | progress bar for evaluations in which an EB multistart can run |
| `jitter` | `1e-6` | initial diagonal jitter on `-H` |
| `max_tries` | `6` | jitter retries before giving up |
| `jitter_growth` | `10.0` | factor by which jitter grows per retry |
| `adaptive_jitter` | `true` | scale the jitter to the matrix |
| `jitter_scale` | `1e-6` | reference scale for adaptive jitter |
| `use_trace_logdet_grad` | `true` | trace-based log-determinant gradient path |
| `use_hutchinson` | `false` | deprecated; stochastic trace estimate in the log-determinant gradient |
| `hutchinson_n` | `8` | deprecated; Hutchinson probe vectors |
| `theta_tol` | `0.0` | deprecated; reuse tolerance for values at nearby θ |
| `lb` / `ub` | `nothing` | bounds on transformed fixed effects |
| `ignore_model_bounds` | `false` | disable model-declared bounds |
| `precondition` | `true` | precondition the outer problem |
| `nan_recovery` | `:backtrack` | what to do when the outer gradient is `NaN` |
| `warm_starts` | `nothing` | inner-mode warm starts: `nothing` starts from the modes of the last evaluated θ, [`AcceptedWarmStarts`](@ref) from those of the last accepted outer iterate |
| `batch_threading` | `false` | thread over the individuals inside one random-effects batch (nested random effects) |
| `second_start` | `false` | repeat a fit that did not converge once, from a moved start |

The example below overrides many of them at once purely to show the syntax; it is not a recommended configuration.

```julia
using Optimization
using OptimizationOptimJL
using OptimizationNLopt
using LineSearches

laplace_method = NoLimits.Laplace(;
    optimizer=NLopt.LN_BOBYQA(),
    optim_kwargs=(; maxiters=1000),
    adtype=Optimization.AutoForwardDiff(),
    inner_optimizer=NoLimits.NewtonInner(x_abstol=1e-8),
    inner_kwargs=NamedTuple(),
    inner_adtype=Optimization.AutoForwardDiff(),
    inner_grad_tol=:auto,
    multistart_n=50,
    multistart_k=10,
    multistart_grad_tol=:auto,
    multistart_max_rounds=1,
    multistart_sampling=:lhs,
    multistart_progress=false,
    jitter=1e-6,
    max_tries=6,
    jitter_growth=10.0,
    adaptive_jitter=true,
    jitter_scale=1e-6,
    use_trace_logdet_grad=true,
    lb=nothing,
    ub=nothing,
    ignore_model_bounds=false,
    nan_recovery=:backtrack,
    second_start=false,
)
```

Notes:

- `inner_grad_tol=:auto` uses method-specific defaults (`1e-8` for non-ODE, `1e-2` for ODE paths).
- `use_trace_logdet_grad=true` is the default gradient path for the log-determinant term.
- `lb`/`ub` are bounds on transformed fixed-effect parameters.
- `ignore_model_bounds=false` by default; set `true` to disable the model-declared parameter bounds during optimization.
- `adtype` selects how the θ-derivatives of the analytic outer gradient are taken. The default `AutoForwardDiff()` evaluates the model about (number of free parameters)/12 times per batch and gradient. With `using Enzyme`, `adtype = Optimization.AutoEnzyme()` takes them in reverse mode: one reverse pass per batch for all fixed effects, plus a forward pass over the random effects alone. A network in a random-effect mean or in `@formulas` then no longer multiplies the cost of a gradient by its number of weights. Where Enzyme cannot differentiate the observation model this way (for example under `Enzyme.API.strictAliasing!(false)`, see [Automatic differentiation for large networks](../model-building/universal-function-approximators.md#Automatic-differentiation-for-large-networks)), the fixed effects that enter `@formulas` move to the slower forward pass, as in `FOCEI`, with one warning; the failure is remembered for the Julia session. The reverse path applies to the default trace log-determinant gradient; batches on the nested (block-arrow; not crossed designs whose shared random effects are more than half of the batch), kink, support-edge or mixture paths, FOCE, models with a differential equation, and the Wald Hessian keep forward mode, and Enzyme cannot differentiate SimpleChains networks. The reverse passes run on one task, whatever `serialization` is, since concurrent Enzyme reverse passes can crash Julia 1.12 (#375); if Enzyme cannot differentiate the random-effects distributions either, the fit warns once and uses the forward-mode gradient. For small models the default is faster. A second-order outer optimizer uses the forward-mode gradient whatever `adtype` is, because its Hessian needs the same derivatives.
- `inner_kwargs` and `inner_adtype` apply to Optimization.jl inner optimizers and to the LBFGS fallback of `NewtonInner`; `NewtonInner` itself uses its own `maxiters`, `g_abstol` and `x_abstol`.

Mini-batching (a random subset of random-effect batches per optimizer iteration) is a wrapper around the method: `fit_model(dm, MiniBatch(NoLimits.Laplace(); schedule = 8))`. See [Mini-batching](minibatch.md).

See the [`Laplace`](@ref) entry in the API reference for the full signature.

### Option Groups

The constructor keywords fall into several logical groups, summarized in the table below.

| Group | Keywords | What they control |
| --- | --- | --- |
| Outer optimization | `optimizer`, `optim_kwargs`, `adtype` | Optimization over fixed effects. |
| Inner EB optimization | `inner_optimizer`, `inner_kwargs`, `inner_adtype`, `inner_grad_tol` | Optimization of batch-level EB modes used by Laplace objective/gradient evaluation. |
| EB multistart | `multistart_n`, `multistart_k`, `multistart_grad_tol`, `multistart_max_rounds`, `multistart_sampling`, `multistart_progress` | Number/selection of initial points and restart policy for EB optimization; optional progress display. |
| Hessian stabilization | `jitter`, `max_tries`, `jitter_growth`, `adaptive_jitter`, `jitter_scale` | Cholesky stabilization for `-H` in log-determinant calculations. |
| Logdet gradient strategy | `use_trace_logdet_grad`, `use_hutchinson`, `hutchinson_n` | Computational path for logdet-related derivatives (`use_hutchinson` and `hutchinson_n` are deprecated). |
| Caching | `theta_tol` | Deprecated reuse tolerance for objective, gradient and mode values across nearby fixed-effect values. |
| Bounds | `lb`, `ub`, `ignore_model_bounds` | Optional transformed-scale bounds for free fixed effects; `ignore_model_bounds` disables model-declared bounds. |
| NaN recovery | `nan_recovery` | Strategy when the outer gradient contains `NaN` values. |

### Inner vs Outer Optimizer Choices (Optimization.jl Interface)

`Laplace` uses a two-level (nested) optimization scheme. The outer level dispatches through the [Optimization.jl](https://docs.sciml.ai/Optimization/stable/) interface; the inner level does so for Optimization.jl inner optimizers and for the LBFGS fallback of the default `NewtonInner`:

- **Outer layer**: optimizes the fixed effects (`theta`) to maximize the Laplace-approximated marginal log-likelihood.
- **Inner layer**: for each outer iteration, finds the EB mode (`b*`) for each batch of random effects.

Practical implications:

- Outer optimizer (`optimizer`, `optim_kwargs`, `adtype`)
  - Runs once at the top level.
  - Defaults to the local-gradient `OptimizationOptimJL.LBFGS(m = 20, linesearch = LineSearches.BackTracking(maxstep = 1.0))`. Derivative-free methods (e.g. `NLopt.LN_BOBYQA()`) and global methods are also supported.
  - The line-search step cap matters: an uncapped unit first step can overshoot into the region where the marginal is not finite. Keep `maxstep` if you substitute another line search.
  - A second-order method, for example `OptimizationOptimJL.NewtonTrustRegion()`, gets the exact Hessian of the marginal likelihood. It is computed from the modes, factorizations and derivatives that the gradient at the same point leaves behind, so it costs a few gradient evaluations for a model with few fixed effects in the observation model. That cost grows with the square of their number, and also with that of the fixed effects in random-effects distributions that contain covariates, so LBFGS remains the better choice for networks. With a numerical ODE solver, `NewtonTrustRegion` can keep rejecting steps at the optimum until `maxiters`, because the solver's error then decides whether the objective decreases; the estimate is right, but the fit is reported as not converged. Finite differences of the gradient replace the Hessian for mini-batches, for a `Distributions.Laplace` outcome and, with a message, where it is not available (see [Wald](../uncertainty-quantification/wald.md)).
  - Note: if you switch to an NLopt optimizer, it interprets `optim_kwargs.maxiters` as a cap on the number of function *evaluations* (`maxeval`), not outer iterations; reaching it yields `retcode = MaxIters` (reported as not converged).
  - If using BlackBoxOptim (`OptimizationBBO.*`), finite bounds are required.
- Inner optimizer (`inner_optimizer`, `inner_kwargs`, `inner_adtype`, `inner_grad_tol`)
  - Runs repeatedly across batches and across outer iterations.
  - Defaults to [`NewtonInner(x_abstol = 1e-8)`](@ref NewtonInner), a damped Newton ascent on the batch log-joint with the exact AD Hessian. Its convergence is set by its own `g_abstol` and `x_abstol`; a second condition without units keeps it from stopping early when the random effects are large numbers. A stalled Newton solve, or a batch with more than `max_dim = 32` random-effect dimensions, continues on the LBFGS path from the best point found.
  - Nested random effects (e.g. subject-level inside experiment-level random effects) put every individual sharing a level into one batch. Such a batch is solved through its block-arrow structure: derivatives are taken per individual and the Newton step and log-determinant go through the Schur complement on the shared random effects, so `max_dim` bounds the random effects of one individual. Crossed designs use it too when every individual touches at most half of the random effects of the batch. `batch_threading = true` additionally threads over the individuals of such a batch (with `serialization = EnsembleThreads()`); without it, batches are the unit of threading and one large batch runs on one thread.
  - `OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking(maxstep=1.0))` (the previous default) is opt-in via `inner_optimizer`; `inner_kwargs` are passed to the `solve` call of this LBFGS path. Where a chosen optimizer stops at a point that is not stationary (for example because the units of the random effects are large), `NewtonInner` finishes the solve. `inner_grad_tol` does not change the stopping rule of either path; it is the default of `multistart_grad_tol` (an EB mode with a larger gradient norm triggers the EB multistart) and the threshold of the post-fit EB gradient warning.
  - Tighter inner tolerances can improve objective/gradient quality but increase runtime.

Repository-verified behavior:

- Default outer optimizer is `OptimizationOptimJL.LBFGS(m = 20, linesearch = LineSearches.BackTracking(maxstep = 1.0))`; the default inner optimizer is `NewtonInner(x_abstol = 1e-8)`. The outer problem is preconditioned by default (`precondition=true`), so the optimizer works in a scaled offset that starts at zero. The scale of a parameter that the model exponentiates is 1, also when it is the mean of a random effect, as `tcl` in `cl = exp(η)` with `η ~ Normal(tcl, ω)`; see the [`Laplace`](@ref) API entry.
- Outer BlackBoxOptim is supported with finite bounds (`lb`, `ub`); without bounds, an error is raised.

Examples:

```julia
using NoLimits
using OptimizationOptimJL
using OptimizationBBO
using LineSearches

# 1) Local-gradient LBFGS for both outer and inner
#    (the shipped outer default also caps the line search with maxstep=1.0;
#     the shipped inner default is NewtonInner)
laplace_local = NoLimits.Laplace(;
    optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking()),
    inner_optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking()),
)

# 2) Global outer search + local inner EB solves
#    (requires finite transformed-scale bounds for free fixed effects)
lb, ub = default_bounds_from_start(dm; margin=1.0)
laplace_global_outer = NoLimits.Laplace(;
    optimizer=OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(),
    optim_kwargs=(maxiters=80,),
    lb=lb,
    ub=ub,
    inner_optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking()),
    inner_kwargs=(maxiters=40,),
)
```

### Detailed Behavior

This section explains the behavior of the options whose effect is not obvious from their name. See the [`Laplace`](@ref) entry in the API reference for the complete keyword list and defaults.

- `inner_grad_tol=:auto` resolves to `1e-8` for non-ODE models and `1e-2` for ODE models.
- `multistart_sampling` supports `:lhs` (Latin hypercube sampling) and `:random`.
- `LogNormal` and `MvLogNormal` random effects are expanded on the log scale, where their prior is Gaussian, in `Laplace` and `FOCEI`. The fit is the one of the same model with `exp(b)` and a normal `b`. The empirical Bayes estimates are returned on the natural scale. Versions up to 0.4.0 expanded them on the natural scale. Objective values, information criteria and estimates of such models therefore differ from older versions; compare models only between fits of one version.
- Hessian jitter (`jitter`, `max_tries`, `jitter_growth`): if the Cholesky factorization of `-H` fails, it is retried with increasing diagonal jitter (`jitter * jitter_growth^attempt`). When `adaptive_jitter=true`, the initial jitter is scaled by the Hessian diagonal magnitude (`jitter_scale * mean(abs(diag(-H)))`), then bounded below by `jitter`. The jitter retry acts in the inner Newton steps and helper paths: in the marginal objective a `-H` that is not positive definite without jitter scores its batch `-Inf`, so the outer optimizer backtracks (#157).
- When the inner solve stops at a stationary point where `-H` is not positive definite (for example at the prior mean of a model that is even in the random effect), the inner multistart runs as for a large gradient. This check also covers a solve started from a warm start (the mode at an earlier `θ`), which can stay stationary after it has stopped being the mode.
- When a solve without a previous mode ends far out in the random-effect distribution, the inner multistart runs afterwards, with modes of other batches among its candidates, and the mode with the highest log joint density is kept. A fit does this after the optimizer and goes on from the better modes (next item), not at its first evaluation. Such a mode can be a second solution that fits the data equally well, for example with the absorption and elimination rates exchanged. Far out means that twice the drop of the log prior density from the center of the distribution exceeds the 90 % quantile of a chi-square distribution with as many degrees of freedom as the batch has random effects. For a distribution with several peaks, whose center can have a low density, this rarely applies.
- After the fit the empirical Bayes modes are solved again at the estimate without warm starts, and the objective is reported at these modes. If this value differs from the objective at the modes the optimizer tracked during the fit (by more than `1e-3`, plus a relative `1e-8`, plus the number of batches times the squared `inner_grad_tol`), a warning is issued and the fit is marked as not converged: the optimizer then followed modes that are not the reported ones. Before that, when the freshly solved modes give the lower objective, the optimizer is restarted from the estimate with these modes, at most 3 times and each time with the full `maxiters`; a restart that ends at a higher objective, or at an estimate with a mode near a point where it splits (next item), is discarded. Fits with `warm_starts` or mini-batching are not restarted.
- Second start. With `second_start = true`, a fit that ends with `converged = false` is repeated once from its start, moved at random by up to `log(5)` in every coordinate of the transformed scale, and the fit with the lower objective is returned. Most such fits followed modes that jump to another solution, and refitting from their end leads back to it. The time of a fit that converges does not change. The move comes from `rng`, so the result is reproducible. `get_notes(res).second_start` holds the new start and, for both fits, the objective, convergence and iterations; `used` says which one was returned. The entry is absent when no second fit ran: after `maxiters` or a time limit, for models with a network, soft tree, spline or normalizing flow and inside [`Multistart`](@ref) and [`MiniBatch`](@ref). `FOCEI` and `GHQuadrature` have no such option.
- Modes that split. When the log joint density is not log-concave in the random effects (for example `y ~ Normal(a + c * η^2, σ)`), an empirical Bayes mode can split into several modes as `θ` changes. At the splitting point `-H` is singular, so the Laplace objective grows without bound towards it and the optimizer can stop there. After the fit, a batch is flagged when the smallest generalized eigenvalue of `-H` relative to the random-effect prior precision `P = -∇²_b log p(b | θ)` is below `1e-4` (tested as `-H - 1e-4 P` not positive definite). These eigenvalues are at least 1 for a log-concave likelihood and fall towards 0 only where the data cancel the prior curvature; the test does not depend on the units of the data or of the random effects. A warning names the individuals and the fit is marked as not converged. Near such points the Gaussian approximation is not reliable. [`GHQuadrature`](ghquadrature.md) does not rely on it, but spreads its nodes by the same curvature, so refit from other starting values.
- Nearly flat modes. Where this smallest eigenvalue is between `1e-4` and `0.2`, the fit names the individuals in a warning and stays converged. The data cancel most of the prior curvature there, so the Gaussian approximation, and with it the objective and the estimates, can be inaccurate. With few random effects per individual [`GHQuadrature`](ghquadrature.md) is an option, started at this estimate with `theta_0_untransformed = get_params(res; scale = :untransformed)`. `Laplace` never switches to another method by itself. `FOCEI` has no such check, because its curvature adds a nonnegative term to that of the prior.
- Logdet gradient (`use_trace_logdet_grad`, `use_hutchinson`, `hutchinson_n`): the default uses trace-based derivatives of the logdet terms. `use_hutchinson` and `hutchinson_n` are deprecated and will be removed in the next breaking release. With `use_hutchinson=true` the trace in the gradient of the log-determinant is estimated from `hutchinson_n` Rademacher probes; the value and the Cholesky factor stay exact. With ForwardDiff this is slower than the default for every `hutchinson_n`, and the gradient becomes stochastic.
- `theta_tol` is deprecated and will be removed in the next breaking release. It is the tolerance within which objective, gradient and mode values computed at a nearby θ are reused. A positive value makes the fit unable to resolve θ below the tolerance, so it ends at a less accurate estimate; part of the comparison is on natural-scale θ, so the effect depends on the units of the data. The default `0.0` reuses values only for identical θ.
- `lb`, `ub` are interpreted on transformed parameters and applied only to free fixed effects; bounds for parameters held constant via `constants` are ignored. `ignore_model_bounds=true` additionally disables the model-declared parameter bounds.
- `nan_recovery` controls what happens when the outer fixed-effect gradient contains `NaN`. This can occur when a parameter is pushed to an extreme value during optimization (e.g., a log-scale parameter so large that the corresponding natural-scale value overflows), making certain Jacobian chain-rule products numerically undefined (`0 * Inf = NaN`), or when an ODE solve fails only with the third derivatives that the gradient needs, for example for a term `x^h` with `2 <= h < 3` in a state that starts at 0.
  - `:backtrack` (default) - reports the point as infeasible, with a zero gradient. A line search that evaluates the gradient steps back from it; the default line search evaluates the objective only, so the optimizer stops at such a point and the fit is marked as not converged.
  - `:fd` - replaces the gradient at that point by central differences of the objective on the transformed scale (two objective evaluations per free parameter, each with its inner EB solves), so the optimizer continues. `compute_uq` stops with an error if the gradient is still `NaN` at the estimate.
  - `:nan` - lets the `NaN` propagate to the optimizer as-is. BFGS will emit a warning and stop, which is an honest failure signal (as opposed to false convergence from a zero gradient); useful for debugging.

  ```julia
  # Default: a point with a NaN gradient is treated as infeasible
  res = fit_model(dm, NoLimits.Laplace())

  # Central differences where the analytic gradient is NaN
  res = fit_model(dm, NoLimits.Laplace(; nan_recovery=:fd))
  ```

### Advanced Option Containers

For more granular control, `Laplace` also accepts structured option containers that replace the corresponding keyword groups:

- `inner_options`
- `hessian_options`
- `cache_options`
- `multistart_options`

When one of these is provided, it replaces the corresponding scalar keyword bundle in that option group. They take the internal, unexported types `NoLimits.LaplaceInnerOptions`, `NoLimits.LaplaceHessianOptions`, `NoLimits.LaplaceCacheOptions` and `NoLimits.LaplaceMultistartOptions`, whose positional fields follow the source and may change; the keywords are the stable interface.

### Tuning Examples

The examples below illustrate common tuning strategies for different use cases.

```julia
# Fast exploratory run
laplace_fast = NoLimits.Laplace(;
    optim_kwargs=(maxiters=60,),
    multistart_n=0,
    multistart_k=0,
)

# More robust EB search
laplace_robust = NoLimits.Laplace(;
    inner_grad_tol=1e-4,
    multistart_n=120,
    multistart_k=24,
    multistart_max_rounds=3,
    multistart_sampling=:lhs,
)
```

## Modes on the Support Edge

A univariate random effect with bounded support (`Exponential`, `Uniform`, `truncated(...)`)
can have its EB mode on or close to the support edge. The Laplace formula integrates the
Gaussian expansion of the log joint density over the whole real line, also beyond the edge;
with an `Exponential(λ)` random effect the result grows like `-log λ` per level with a mode
on the edge as `λ → 0`, and a half-normal random effect is overestimated by up to `log 2` per
level. `Laplace` and `FOCEI` therefore integrate the expansion over the support side of the
edge only (one-sided Laplace approximation).

- It applies to every coordinate of a batch whose random-effect distribution has a finite
  support edge with a finite, positive density there. `LogNormal` and other densities that
  vanish faster than any power at the edge need no such term, and multivariate distributions
  are not treated. Batches with a `Gamma`, `Weibull` or `Beta` random effect use
  [another expansion](#Power-Densities-at-a-Support-Edge).
- The inner problem is solved as a constrained maximisation. A coordinate is *active* when
  its mode is on the edge and the slope of the log joint density points out of the
  support; the other coordinates of the batch satisfy the usual stationarity condition. An
  active coordinate is stored as the floating-point number next to the edge inside the
  support (`1e-50` inside for an edge at 0), so the reported empirical Bayes estimate
  differs from the edge in the last bit.
- With `P = -H` the curvature at the constrained mode `b*`, `σ_j² = (P⁻¹)_jj`, the
  standardized bounds `l_j = (lo_j - b*_j)/σ_j` and `h_j = (hi_j - b*_j)/σ_j` of the support
  `[lo_j, hi_j]` (infinite for a side without such an edge) and `β_j` the slope of the log
  joint density at an active coordinate times `σ_j` (0 otherwise), the term for one bounded
  coordinate is `β_j²/2 + log(Φ(h_j - β_j) - Φ(l_j - β_j))`, and the batch contribution is
  `log f(b*) + (q/2) log 2π - ½ logdet P` plus this term. Both edges of a two-sided support
  (`Uniform`, `truncated(d, lo, hi)`) enter together as one interval probability.
- A bounded coordinate *contributes* when it is active or its mode is within 8.3 posterior
  standard deviations of an edge. For one or two contributing coordinates per batch (with
  any number of unbounded random effects and of bounded ones farther from their edges) the
  term is the exact integral of the second-order expansion over the support box, so the
  value is the exact marginal when the log joint density is quadratic on the support. Two
  coordinates use their correlation under `P⁻¹` (a bivariate Gaussian box probability,
  computed as a one-dimensional adaptive Gauss-Kronrod integral of the closed-form
  conditional term, to about `1e-13` for moderate correlation and `1e-11` as `|ρ|`
  approaches 1). Three or more contributing coordinates are integrated along their nested
  structure, see [Several Coupled Coordinates](#Several-Coupled-Coordinates).
- The objective is continuous when a mode moves onto or off the edge, and continuously
  differentiable when the third derivatives of the log joint density vanish there. In batches
  without a nested structure it jumps by the error of the sum rule described below where the
  number of contributing coordinates changes between two and three. An edge `z ≥ 3` posterior standard deviations from the
  mode changes the term by at most `1.4e-3`, and by exactly zero in double precision for
  `z > 8.3`: modes farther than that from every edge, and all models without such random
  effects, keep the value of the standard formula bit for bit.
- The outer gradient is exact: active coordinates move with the edge (not at all for a fixed
  edge), free coordinates by the implicit function theorem restricted to them.

After a fit with modes on the edge at the estimate, an `@info` message names the random
effects and the number of levels concerned; the fit is not marked as not converged for this
reason, and the EBE gradient diagnostic ignores the slope of active coordinates.

If the constrained mode is not found, the standard formula is used for that level, a warning
names the random effect, and the fit is marked as not converged.
`P` can be singular at the mode, for example with two additive `Exponential` random effects,
whose log densities are linear on the support. The formula above is undefined there, and the
integral along the nested structure is used instead.

### Several Coupled Coordinates

Three or more contributing coordinates in a batch are usually the effects of individuals
nested in a site. Given the site effect they are independent, so the integral of the expansion
is a one-dimensional integral over the site effect of a product of one-dimensional integrals
in closed form. `Laplace` and `FOCEI` compute it by adaptive quadrature, without further
evaluations of the model. The log densities of the contributing coordinates enter exactly and
only the rest of the log joint density is expanded, so `P` may be singular.

The structure is read from the zeros of `P`: coordinates that couple the others are integrated
numerically, at most two inside one another. This covers two nested levels with one or two
random effects on the upper level. Other batches, for example with crossed random effects that
couple more coordinates, use the sum of the one-dimensional terms, which is exact for
coordinates that are uncorrelated under `P⁻¹`, and give `-Inf` with a warning that names the
random effects when `P` is singular. [`GHQuadrature`](ghquadrature.md) takes their correlation
into account.

A batch can have active edge coordinates and, at the same time, a mode on a kink of a
piecewise-linear outcome such as `Distributions.Laplace` (see [FOCEI](focei.md)). The outer
gradient then holds the active coordinates on their edges and the kinks active together.

## Power Densities at a Support Edge

The density of a `Gamma`, `Erlang`, `Chisq`, `Chi`, `Weibull`, `Rayleigh` or `Beta` random effect
is a power of the distance to its support edge. Near the edge no Gaussian describes it: for a
shape below 1 the joint density has no maximum, and for a shape slightly above 1 the curvature at
the mode says little about the integral. For batches with such a random effect (also shifted,
scaled or truncated) `Laplace` and `FOCEI` therefore expand only the rest of the integrand and
keep these densities exact. A truncated `Gamma` or `Beta` whose parameters are estimated cannot be
fitted, because the derivatives of its normalizing constant are not available; a truncated
`Weibull` can.

- Let `S` be the coordinates with such a density `p_j`, and `ℓ(b)` the log likelihood of the data
  plus the log densities of the other random effects. The batch contribution is the logarithm of
  `∫ Π_S p_j(b_j) exp(ℓ(m) + g'(b - m) - ½ (b - m)'P(b - m)) db` with the gradient `g` of `ℓ` at
  `m` and its curvature `P` (the negative Hessian for `Laplace`, the FOCEI curvature for
  `FOCEI`).
- The expansion point `m` is the mean of the approximating density, `m = E[b]`. Without
  coordinates in `S` this is the EB mode. It moves smoothly through a shape of 1. For very small
  shapes it can fail to exist: with `Laplace`, a `Poisson` outcome with nonzero counts and a shape
  below about 0.15, the value can be far too low or `-Inf`, with a warning. `FOCEI` gave finite
  values in these cases.
- With one coordinate in `S` the integral is computed to about `1e-10` by a one-dimensional rule
  that needs no model evaluations; the other random effects are integrated in closed form.
  Several coordinates in `S` are combined by expectation propagation: each density is replaced
  in turn by the Gaussian factor that matches mean and variance of its one-dimensional marginal.
  This is exact when `P` does not couple them, for example for individuals without shared random
  effects. `Exponential` and `Uniform` coordinates of such a batch are treated in the same way.
- The value is the exact marginal, for every shape and scale, when the outcome is Gaussian with
  a mean linear in the random effects, at most one coordinate of the batch is in `S`, and the
  other random effects of the batch are Gaussian (`Normal`, `MvNormal`). When the scale of the
  random effect in `S` goes to 0, the value tends to that of the model without it.
- For other outcomes the error is that of the second-order expansion of `ℓ`. In tests with one
  random effect and Poisson, Bernoulli, exponential-decay and saturating models, the mean error
  per level of `Laplace` for shapes from 3 to 20 was at most 0.011 in every model (up to 0.06 with
  the standard formula). It grows for smaller shapes, where the random effect can be far from its
  mean: for shapes from 0.7 to 2, 95 % of the errors in every model were below 0.1, and for a shape
  of 0.3 errors of about 1 occurred (`Weibull`). The errors of `FOCEI` are larger for Poisson and
  nonlinear Gaussian outcomes, up to 0.055 on average for shapes from 3 to 20.
- An `InverseGamma` random effect in such a batch is not in `S`: its log density is part of `ℓ` and
  is expanded to second order. In tests with six models the mean error per batch was between 0.16
  and 0.95, mostly with too low values, and the errors add up over the batches. No warning is
  given for it. Compare with [`GHQuadrature`](ghquadrature.md), raising `level` until the
  objective is stable.
- With a nonlinear outcome the curvature of `ℓ` along a coordinate in `S` can be negative, mostly
  for `Laplace`, and the parabola can then outgrow the tail of `p_j`. On an unbounded support it is
  replaced by a function with the same value, slope and curvature at `m` whose curvature part
  stays below the tail. The replacement is continuous in the parameters.
- When the integrand has several separate peaks, for example with a periodic function of the
  random effect in the mean, the value can be wrong by more than 1 per level, as with the
  standard formula. [`GHQuadrature`](ghquadrature.md) at its default `level = :auto` can be used
  as a check for batches with one random effect.
  Such a value can also jump as the parameters change, where one expansion point disappears or the
  search finds another one. This was seen mostly for `Normal((η - 2)^2, σ)` and exponential decay
  in the random effect; for the first, single values were far too low.
- Which batches are treated depends on the distributions in the model, not on the parameter
  values. The standard formula is kept for a batch that also has an outcome or random effect with
  a kink (`Distributions.Laplace`) or a random effect of a type with another support edge. There
  the value is inaccurate for a shape near 1 and `-Inf` for a mode pushed against an edge of
  infinite density. After such a fit, one warning names the random effects whose estimated error
  exceeds 0.1 for some individuals.

The empirical Bayes estimates of these random effects (`get_random_effects`, `empirical_bayes`) are
modes of the joint density, as for all other models, not the expansion points `m`. For a shape
below 1 the joint density is infinite at the edge. The estimate is then the local mode away from
the edge when the solver finds one; otherwise it is held next to the edge, like an active
coordinate above.

## Modes at the Kink of a Laplace Random Effect

The log density `-log(2s) - |b - μ|/s` of a `Distributions.Laplace(μ, s)` random effect has a
kink at μ: its slope jumps by `2/s`. For a small scale `s` the empirical Bayes mode of a
coordinate is often held exactly at μ. The Gaussian expansion at such a mode does not
describe the integrand, and the standard formula exceeds the marginal likelihood by an
amount that grows without bound as `s → 0`. `Laplace` and `FOCEI` therefore split the
integral at the kink into the two half-lines `b_j ≥ μ` and `b_j ≤ μ`, and integrate the
expansion of each branch of the log density over its own half-line.

- At a held mode the two branches have the slopes `g_s - 1/s` (above μ) and `g_s + 1/s`
  (below μ), where `g_s` is the slope of the rest of the log joint density. A coordinate
  whose mode is not held but lies within 8.3 posterior standard deviations of μ is also
  split: its own branch has slope 0 at the mode, and the other branch lies `2|b*_j - μ|/s`
  higher there, with slope `±2/s`. The pieces enter the one-sided term of
  [Modes on the Support Edge](#Modes-on-the-Support-Edge) in place of the support box, with
  the same rules for one, two and more contributing coordinates.
- The value is the exact marginal, for any scale and any number of individuals nested in a
  site, when the rest of the log joint density is quadratic in the random effects. This
  includes Laplace random effects on both levels. The value is continuous when a mode moves
  onto or off the kink, up to about 2e-6.
- For other outcomes the error of the expansion remains. With Poisson outcomes and 1 to 12
  individuals per site it was up to 0.5 per site in tests, and up to about seven times the
  error of the same model with `Normal` individual effects. No warning is given for it.
  [`GHQuadrature`](ghquadrature.md) evaluates the model at its nodes and is more accurate
  there.
- For such outcomes the slope of the objective can jump where a mode reaches or leaves a kink.
  An optimum can lie on such a point, and the fit is then marked as not converged. With Laplace
  effects on both levels the mode is not unique at isolated parameter values (for example equal
  scales), and the gradient exactly there can differ from the slopes on both sides.
- In batches with three or more correlated contributing coordinates and no nested structure
  (see [Several Coupled Coordinates](#Several-Coupled-Coordinates)) the value is not accurate.
  The sum of the differences between the exact two-dimensional terms of all pairs of
  coordinates and their one-dimensional terms serves as an error estimate. When it exceeds
  0.01, the fit warns and is marked as not converged.
- The inner solve holds a coordinate at μ while the slopes on the two sides of μ have
  opposite signs, and releases it otherwise. In the outer gradient, a held coordinate moves
  with μ; the other coordinates move by the implicit function theorem restricted to them.
- After a fit with modes held at the kink, an `@info` message gives the number of batches
  concerned; the fit is not marked as not converged for this reason.
- `truncated(Distributions.Laplace(μ, s), l, u)` with μ between `l` and `u` is treated in
  the same way: the pieces are `[l, μ]` and `[μ, u]`. A mode can be held at μ or on a
  truncation point, in which case the slope on that edge enters both pieces.
- A `MixtureModel` random effect, and a truncation or affine map of it, is integrated by
  component: with one level of the random effect in the
  batch, the marginal likelihood is the weighted sum of those of its components, each expanded
  at its own mode. With several levels, for example one per individual in a site, the
  integral is taken along the nested structure, where each level contributes the sum over its
  components. Levels fixed by `constants_re` are allowed.
  - Components that are all smooth densities on the real line (such as `Normal`), or all
    `LogNormal`: given the effects that individuals share, each individual is expanded once per
    component at the mode of that component, `LogNormal` components in log b. The integral over
    up to two shared effects is numerical, the one over more (for example crossed item effects)
    a sum over the combinations of the components of all individuals. Above 4096 combinations it
    is a sum of Laplace approximations at the modes that are found from a few starts. Except for
    these sums the value is exact for normal components and an outcome that is normal and linear
    in the effects.
  - Outcomes without a closed-form expected information (see
    [Supported Outcome Families](focei.md#Supported-Outcome-Families)), such as `Gamma` or `TDist`:
    the expansion per component is used only for `LogNormal` components and crossed effects. The
    curvature at a component that the data contradict says little there, and the value can be
    several units too high. The fit warns and is marked as not converged when the value depends on
    the expansion point by more than 0.5 in a batch, which finds most of these cases, not all.
  - Other components, FOCE, nested batches with three or more shared effects, and nested batches
    with an outcome without a closed-form expected information: the likelihood
    is expanded once for all components. This is exact for an outcome that is normal and linear
    in the effects. For other outcomes the value can be off by several units, without a warning;
    [`GHQuadrature`](ghquadrature.md) is more accurate there.
  - Mixtures that cannot be integrated by component, for example several levels of a
    multivariate mixture or of one with `Gamma` components: the whole mixture is expanded around
    one mode. The fit warns and is marked as not converged.

  For a component with a Laplace kink in batches without a nested structure
  the integral is not split: when a mode is at
  such a kink, or so close that the kink changes the value of the batch by more than 0.01,
  the fit warns and is marked as not converged. `SAEM`, `MCEM` and `MCMC` do not use this
  approximation.

## Fixing Known Random-Effect Levels (`constants_re`)

In some settings, certain random-effect levels are known a priori - for example, a reference group set to zero or a level estimated in a previous analysis. `Laplace` supports fixing selected random-effect levels to specified values while estimating the remaining levels via EB.

```julia
constants_re = (; eta_id=(; A=0.0))

res_fixed = fit_model(
    dm,
    NoLimits.Laplace(; optim_kwargs=(maxiters=100,));
    constants_re=constants_re,
)
```

Validation rules for `constants_re`:

- Keys must match random-effect names declared in `@randomEffects`.
- Level names must exist in the corresponding grouping column.
- Values must have the correct dimension (scalar for univariate RE; vector for multivariate RE).

A fixed level is conditioned on: it contributes the conditional likelihood of its observations,
and its random-effect prior density is not part of the objective.

## Accessing Results

After fitting, results are accessed through the standard accessor interface.

```julia
theta_u = get_params(res; scale=:untransformed)
theta_t = get_params(res; scale=:transformed)
obj = get_objective(res)
ok = get_converged(res)
why = get_notes(res).not_converged   # reasons for ok == false, one string each; empty when ok

re_df = get_random_effects(res)
re_df_laplace = get_laplace_random_effects(res; flatten=true, include_constants=true)

ll = get_loglikelihood(res)   # conditional log p(y | η̂, θ̂); see get_marginal_likelihood
```

`get_random_effects` and `get_laplace_random_effects` each return one `DataFrame` per random effect, with rows corresponding to the levels of the grouping column (e.g., one row per individual).

## Serialization

Laplace supports serial and threaded evaluation of individual- or batch-level computations through the `serialization` keyword:

```julia
using SciMLBase

res_serial = fit_model(dm, NoLimits.Laplace(); serialization=EnsembleSerial())
res_threads = fit_model(dm, NoLimits.Laplace(); serialization=EnsembleThreads())
```

!!! note "Bit-reproducibility"
    Threaded and serial fits are bitwise identical. Each task owns a cache slot, each batch has its own
    random-number stream, results are stored by batch index, and the objective and gradient
    are summed in batch order after the threaded loop, so the thread schedule does not change
    the order of floating-point operations.

## Bounds and BlackBoxOptim

When using a derivative-free global optimizer from BlackBoxOptim, finite bounds on all free fixed effects are required. A convenience function generates default bounds from the initial parameter values:

```julia
lb, ub = default_bounds_from_start(dm; margin=1.0)
```

These bounds are then passed directly to the `Laplace` constructor via `lb` and `ub`.

## Likelihood Weights

With `DataModel(...; likelihood_weights = :v)` Laplace maximizes the weighted marginal likelihood of [Conditional-Likelihood Weights](../data-model-construction.md#Conditional-Likelihood-Weights). The empirical Bayes modes are modes of the weighted integrand; `sample_random_effects` draws from the Laplace approximation of the unweighted conditional posterior at `θ̂`, and Wald intervals default to the sandwich covariance.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [FOCEI](focei.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
