# Estimation

Parameter estimation is the process of inferring model parameters from observed data. NoLimits.jl provides a unified, method-driven interface: you pass a `DataModel` and a method object to `fit_model`, which returns a structured `FitResult`. Because the same interface is used across all estimation methods, switching between approaches - or comparing several on the same model and data - requires changing only the method argument.

## Unified Entry Point

```julia
using NoLimits

res = fit_model(dm, NoLimits.Laplace())
```

Every `FitResult` provides a common set of accessors:

```julia
theta_u = get_params(res; scale=:untransformed)
objective = get_objective(res)
converged = get_converged(res)
summary = get_summary(res)
diagnostics = get_diagnostics(res)
```

Use `NoLimits.summarize(res)` for a compact summary table that includes the objective value, parameter estimates, and - for mixed-effects fits - random-effects summaries:

```julia
fit_summary = NoLimits.summarize(res)
fit_summary
```

## Choosing a Method

Start here. The four questions below narrow the methods down to one or two, and the table
underneath gives the trade-offs behind each answer.

1. **Does the model have random effects?** No: `MLE`, `MAP`, `VI`, or `MCMC`. Yes: continue - `MCMC` handles both cases, the others below do not.
2. **Do you want a posterior or a point estimate?** A posterior: `MCMC`. A point estimate: continue.
3. **Is the model strongly nonlinear in the random effects?** No, or only mildly: `Laplace`
   (or `FOCEI`). Yes: `SAEM`, `MCEM`, or `GHQuadrature`, which do not rely on a second-order expansion at the mode (`GHQuadrature` centers its nodes at the mode and adds nodes around it).
4. **Is the model expensive to evaluate (ODE solves, neural components)?** Then warm-start
   whatever you picked with [`pooled_init`](pooled.md) and keep the number of random effects
   small; `GHQuadrature` cost grows quickly with the number of random effects.

| Method | Random effects | Fixed-effect priors | Integration over the random effects | Relative cost | What you get |
| --- | --- | --- | --- | --- | --- |
| [`Laplace`](laplace.md) | required | not used | second-order approximation at the empirical Bayes mode | low | point estimates, EB modes, Wald UQ |
| [`FOCEI`](focei.md) | required | not used | same approximation with Fisher-information curvature | low | as `Laplace`, not faster in general |
| [`GHQuadrature`](ghquadrature.md) | required | not used | adaptive sparse-grid Gauss-Hermite quadrature, nodes centered at the empirical Bayes mode; accuracy set by the number of nodes | medium, grows fast with the number of random effects | point estimates with controllable integration error |
| [`SAEM` / `SAEMMAP`](saem.md) | required | `SAEMMAP` only | Monte Carlo with stochastic approximation | medium | point estimates, sampled random effects |
| [`MCEM` / `MCEMMAP`](mcem.md) | required | `MCEMMAP` only | Monte Carlo, no curvature assumption | high | point estimates, sampled random effects |
| [`VEM`](vem.md) | required | not used | Gaussian variational lower bound, optionally refined by importance sampling | low to medium, scales to many parameters | point estimates, variational posteriors of the random effects |
| [`BayesVEM`](bayesvem.md) | required | required | Gaussian variational lower bound; the distribution of the random effects depends on the fixed effects | low to medium | variational posteriors of fixed and random effects |
| [`MCMC`](mcmc.md) | optional | required | sampled jointly with the parameters | high | full posterior chains |
| [`Pooled` / `PooledMap`](pooled.md) | plugged in at their mean | `PooledMap` only | none | lowest | fast warm start via `pooled_init` |
| [`MLE` / `MAP`](mle.md) | not allowed | `MAP` needs at least one | not applicable | lowest | point estimates |
| [`VI`](vi.md) | not allowed | required | not applicable | low | approximate posterior |

`Multistart` wraps any optimization-based method and runs it from several starting values;
`cross_validate` + `fit_cv` compare fitted models rather than fit them.

!!! note "Two different `Laplace`s"
    `NoLimits.Laplace()` is the estimation method. `Laplace(mu, sigma)` inside `@formulas` is
    the Distributions.jl density. They are unrelated, and both appear in the example below.

## Method Pages

Each method has a dedicated page with its objective, options, and examples: [Laplace](laplace.md), [FOCEI](focei.md), [GH Quadrature](ghquadrature.md), [MCEM](mcem.md), [SAEM](saem.md), [VEM](vem.md), [BayesVEM](bayesvem.md), [Pooled / PooledMap](pooled.md), [MCMC](mcmc.md), [VI](vi.md), and [MLE / MAP](mle.md). Model comparison is covered by [Cross-Validation](cv.md) (`cross_validate` + `fit_cv`, observation-wise or subject-wise k-fold, with EBE or Monte Carlo random-effect prediction).

## Common Fit Keywords

Several keyword arguments are shared across methods (though not all apply to every method):

- `constants`: fix selected fixed effects to known values (specified on the natural, untransformed scale).
- `constants_re`: fix selected random-effect levels to known values (available for mixed-effects methods only).
- `penalty`: L2-style parameter penalties (not supported by `MCMC` or `VI`; use `MAP` for penalized estimation instead). In `SAEM` and `MCEM` a penalized parameter is updated numerically, never in closed form, and is not shifted by the automatic centering of additive random effects. A parameter with a finite user `lb`/`ub` is also excluded from that centering, and an `extra_objective` turns the centering off.
- `extra_objective`: a function of the fixed effects on the natural scale whose value is added to the objective, for example a penalty from a published study (not supported by `BayesVEM`). See [Using Published Results](#Using-Published-Results).
- `optim_kwargs` (a method constructor option of `MLE`, `MAP`, `Laplace`, `FOCEI`, `GHQuadrature` and `Pooled`): with finite bounds Optimization.jl wraps an Optim.jl optimizer in `Optim.Fminbox`, so `maxiters` limits the outer barrier rounds, not the inner iterations, and `reltol` and `abstol` act on the inner run of each round.
- `ode_args`, `ode_kwargs`: extra positional arguments (passed after the algorithm, as in `solve(prob, alg, ode_args...)`) and keyword arguments forwarded to the ODE solver during likelihood evaluation. The solver itself is chosen with `set_solver_config`. A model solved fully in closed form (linear ODE fast path) ignores both.
- `serialization`: `EnsembleSerial()` or `EnsembleThreads()` for parallel evaluation across individuals. Other ensemble algorithms (`EnsembleDistributed()`, `EnsembleSplitThreads()`) raise an `ArgumentError`.
- `rng`: random-number generator. The default is a fresh `Xoshiro(42)` per call, so stochastic estimators (`SAEM`, `MCEM`, `MCMC`, `VI`, `Multistart`, mini-batch schedules) give the same result on every run, independent of `Random.seed!`. Pass another `rng` for different draws.
- `theta_0_untransformed`: custom starting values on the natural (untransformed) scale.
- `store_data_model`: stores the `DataModel` inside the `FitResult` for use by downstream accessors (default `true`).
- `store_eb_modes`: for `MCEM`/`SAEM`/`VEM`, controls whether empirical Bayes modes are stored during fitting.

**Prior requirements by method:**

- `MCMC` requires priors on all free fixed effects.
- `VI` requires priors on all free fixed effects (fixed-effects-only models).
- `MAP` requires at least one fixed-effect prior.
- `PooledMap` requires a prior on at least one fixed effect.
- `MCEM` and `SAEM` do not incorporate fixed-effect priors in their objective; `MCEMMAP` and `SAEMMAP` add them (posterior mode) and require a prior on at least one fixed effect.

## Chains of Methods

A tuple or vector of methods is run one after the other. Each method starts from the estimate of the
one before, and the result is the ordinary `FitResult` of the last method:

```julia
res = fit_model(dm, (NoLimits.SAEM(), NoLimits.Laplace()))
get_notes(res).method_chain.stages   # method, estimate, objective, convergence, iterations, time
```

This helps when one method finds the region of the optimum and another one gives the result you
want, for example `SAEM` followed by `Laplace` for its marginal likelihood and Wald intervals. Methods are
never chained by default.

- Keywords go to every method; `theta_0_untransformed`, `pooled_init` and `re_0` go to the first only.
- The settings of all methods are checked before the first one runs. A few errors, for example when every parameter is held constant, only show when the method starts.
- Do not compare the objectives of the stages: different methods minimize different functions.
- `get_converged` refers to the last method. The convergence of the others is in the notes.
- If a later method fails, the error holds the finished fits:
  `try ... catch err; err.results; end`.
- After `MCMC`, `VI` or `BayesVEM`, the next method starts from the mean of the (variational) posterior.
- An estimate outside the declared bounds moves to the bound. One from which the next method cannot start, such
  as a standard deviation of exactly 0 or a value that a prior excludes, goes back to its value in
  `@fixedEffects`. Both give a warning. An estimate close to such an edge is used as it is, and like any
  start there it can make the next method stop early, so check `get_converged`.
- `Multistart`, `fit_cv` and `store_compiled` also accept a chain. `MiniBatch` wraps single methods inside it.

## Multistart Wrapper

For optimization-based methods, the solution found can depend on the initial parameter values. `Multistart` addresses this sensitivity by running multiple fits from different starting points and selecting the best result:

```julia
using NoLimits
using Distributions

ms = NoLimits.Multistart(;
    dists=(; a=Normal(0.0, 1.0)),
    n_draws_requested=12,
    n_draws_used=6,
    sampling=:lhs,
)

res_ms = fit_model(ms, dm, NoLimits.Laplace(; optim_kwargs=(maxiters=80,)))
res_best = get_multistart_best(res_ms)
```

Run-level inspection is available via `get_multistart_results`, `get_multistart_errors`, `get_multistart_starts`, and `get_multistart_best_index`.

## Example: Mixed-Effects Model Fitted with Multiple Methods

The following example defines a nonlinear mixed-effects model and fits it with Laplace, MCEM, SAEM, and MCMC, illustrating how the same `DataModel` can be passed to all estimators without modification:

```julia
using NoLimits
using DataFrames
using Distributions
import Turing       # MCMC needs the Turing extension (`import`, not `using`: see
                    # Optional Dependencies for the export clash)

model = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2, prior=Normal(0.0, 1.0))
        b = RealNumber(0.1, prior=Normal(0.0, 1.0))
        sigma = RealNumber(0.3, scale=:log, prior=LogNormal(0.0, 0.5))
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(TDist(6.0); column=:ID)
    end

    @formulas begin
        mu = a + b * t + exp(eta)   # nonlinear in the random effect
        y ~ Laplace(mu, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y = [1.0, 1.4, 0.8, 1.1, 1.3, 1.7],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)
```

```julia
laplace_method = NoLimits.Laplace(; optim_kwargs=(maxiters=80,))
mcem_method = NoLimits.MCEM(;
    maxiters=8,
    sample_schedule=20,
)
saem_method = NoLimits.SAEM(;
    maxiters=20,
    mcmc_steps=8,
)
mcmc_method = NoLimits.MCMC(; turing_kwargs=(n_samples=300, n_adapt=100, progress=false))

res_laplace = fit_model(dm, laplace_method)
res_mcem = fit_model(dm, mcem_method)
res_saem = fit_model(dm, saem_method)
res_mcmc = fit_model(dm, mcmc_method)
```

```julia
theta_laplace = get_params(res_laplace; scale=:untransformed)
re_laplace = get_random_effects(res_laplace)
ll_laplace = get_loglikelihood(res_laplace)

chain_mcmc = get_chain(res_mcmc)
```

## Fixing Known Random-Effect Levels

In some workflows, random-effect values are known for a subset of individuals - for instance, from a previous analysis or an external constraint. The `constants_re` keyword fixes these levels at their known values while allowing all remaining levels to be estimated normally:

```julia
constants_re = (; eta=(; A=0.0))

res_laplace_fixed = fit_model(
    dm,
    NoLimits.Laplace(; optim_kwargs=(maxiters=80,));
    constants_re=constants_re,
)
```

A fixed level is conditioned on: it contributes the conditional likelihood of its observations, and its random-effect prior density is no longer added to the objective; only whether the fixed value lies in the support of the random-effect distribution is checked.

## Using Published Results

A small study often cannot determine every parameter, in particular the standard deviations (SDs) of the random effects. A published analysis of a similar population can add information, even when its individual data are not available. The keyword `extra_objective` adds the published result to the objective as a penalty.

Use this only if you would also accept the individual data of the published study in your own fit. The penalty pulls the estimates towards the published values, also when these are wrong for your population. If the two populations have different SDs, the result can be worse than a fit to your own data alone.

### Published Estimates with Standard Errors

The example simulates an own study with 12 persons. The published numbers are invented.

```julia
using NoLimits
using DataFrames
using Distributions
using Random
using Statistics

model_pk = @Model begin
    @fixedEffects begin
        CL = RealNumber(2.0, scale=:log)
        V = RealNumber(20.0, scale=:log)
        ω_CL = RealNumber(0.5, scale=:log)
        ω_V = RealNumber(0.5, scale=:log)
        σ = RealNumber(0.3, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        η_CL = RandomEffect(Normal(0.0, ω_CL); column=:ID)
        η_V = RandomEffect(Normal(0.0, ω_V); column=:ID)
    end

    @formulas begin
        v = V * exp(η_V)
        conc = 100 / v * exp(-CL * exp(η_CL) / v * t)
        y ~ LogNormal(log(conc), σ)
    end
end

rng = Xoshiro(2)
df_pk = DataFrame(ID=Int[], t=Float64[], y=Float64[])
for id in 1:12
    cl = 3.0 * exp(0.3 * randn(rng))
    v = 30.0 * exp(0.2 * randn(rng))
    for t in [1.0, 4.0, 8.0, 12.0]
        push!(df_pk, (id, t, 100 / v * exp(-cl / v * t + 0.15 * randn(rng))))
    end
end
dm_pk = DataModel(model_pk, df_pk; primary_id=:ID, time_col=:t)

# published estimate and its relative standard error (standard error / estimate)
published = (ω_CL=(0.31, 0.12), ω_V=(0.21, 0.13))
from_paper(θ) = sum((log(θ[k] / published[k][1]) / published[k][2])^2 for k in keys(published)) / 2

res_paper = fit_model(dm_pk, NoLimits.Laplace(); extra_objective=from_paper)
```

`from_paper` is the negative log-density of a normal distribution on the log scale, without its constant. On the log scale the standard error is approximately the relative standard error. For a parameter that is not on the log scale, such as a covariate effect `b`, use `((θ.b - estimate) / se)^2 / 2`.

- **Take only the SDs of the random effects**, as in the example, unless the populations are the same in every respect. Typical values such as `CL` often differ between populations, and the residual error depends on the assay.
- **The published model must mean the same thing.** The SD of the clearance in a model with clearance and volume is not the SD of the elimination rate constant in a model with rate constants. Some publications report the variance ω² or a coefficient of variation in percent instead of the SD. Convert these values and their standard errors first.
- **The standard errors must be published.** Do not guess them from the number of persons: the confidence intervals can then be too narrow.
- The penalty ignores correlations between the published estimates. If the publication reports their covariance matrix, use the full quadratic form with its inverse instead.
- `SAEM` and `MCEM` accept `extra_objective` too. Alternatively, `SAEMMAP` and `MCEMMAP` use priors that are declared in the model.

### Compare with the Own Data

Fit the model once more without the penalty and compare the estimates of the penalized parameters:

```julia
res_alone = fit_model(dm_pk, NoLimits.Laplace())
(
    own=get_params(res_alone; scale=:untransformed),
    with_published=get_params(res_paper; scale=:untransformed),
)
```

If they differ by much more than their uncertainty explains, compare the two study populations before you use the published values. An own SD that is estimated near zero does not speak against the publication: a small study often gives such an estimate by chance. Similar estimates do not prove that the populations agree, because a small own study cannot detect every difference.

### Standard Errors

```julia
uq_paper = compute_uq(res_paper; method=:wald, vcov=:hessian)
```

`vcov=:hessian` counts the published result as data, as intended. It is what `vcov=:auto` selects for a `DataModel` without weights. The standard errors assume that the published population is the same as the own one.

!!! warning "No sandwich standard errors with published data"
    `vcov=:sandwich` counts `extra_objective` as a penalty: it adds curvature, but no variability. When it stands for data, the standard errors are too small, and `compute_uq` warns. A `DataModel` with `weights` or `likelihood_weights` accepts only `:sandwich`, so do not combine weights with published results when you need standard errors. See [Covariance Choice](../uncertainty-quantification/wald.md#Covariance-Choice).

## Fixed-Effects-Only Path

For models without random effects, use `MLE`, `MAP`, `MCMC`, or `VI`:

```julia
model_fixed = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2, prior=Normal(0.0, 1.0))
        b = RealNumber(0.1, prior=Normal(0.0, 1.0))
        sigma = RealNumber(0.3, scale=:log, prior=LogNormal(0.0, 0.5))
    end

    @covariates begin
        t = Covariate()
    end

    @formulas begin
        y ~ LogNormal(a + b * t, sigma)
    end
end

dm_fixed = DataModel(model_fixed, df; primary_id=:ID, time_col=:t)

res_mle = fit_model(dm_fixed, NoLimits.MLE(; optim_kwargs=(maxiters=120,)))
res_mcmc_fixed = fit_model(
    dm_fixed,
    NoLimits.MCMC(; turing_kwargs=(n_samples=300, n_adapt=100, progress=false)),
)

res_vi_fixed = fit_model(
    dm_fixed,
    NoLimits.VI(; turing_kwargs=(max_iter=300, progress=false)),
)
```

## Where to go next

- [Troubleshooting](../troubleshooting.md) - what to do when a fit fails or does not converge.
- [Reproducibility and Individual Order](reproducibility.md) - what is bitwise reproducible and what is not.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors, profiles, and posteriors.
- [Multi-Method Comparison](../tutorials/mixed-effects-multiple-methods.md) - the same model fitted four ways.
