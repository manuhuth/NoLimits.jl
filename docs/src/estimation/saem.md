# SAEM

The Stochastic Approximation Expectation-Maximization (SAEM) algorithm is a widely used method for parameter estimation in nonlinear mixed-effects models. Unlike standard EM, SAEM replaces the intractable E-step expectation with a stochastic approximation that is updated incrementally across iterations. Each iteration consists of three steps:

- **E-step:** MCMC sampling of random effects conditional on the current fixed-effect estimates.
- **SA-step:** stochastic smoothing of sufficient statistics (or stored latent snapshots) using a decreasing gain sequence.
- **M-step:** fixed-effect update, performed either through numerical optimization or through user-supplied closed-form expressions.

SAEM is particularly well suited to models with complex nonlinearities, including ODE-based dynamics and function-approximator components such as neural networks or soft decision trees, because its convergence properties do not require closed-form integration over the random effects.

## Applicability

SAEM is designed for models that include both fixed and random effects:

- The model must declare at least one random effect and at least one free fixed effect.
- Multiple random-effect grouping columns and multivariate random effects are fully supported.

If fixed-effect priors are defined in the model, SAEM ignores them in its objective. To use them, fit with `SAEMMAP` (below) for the posterior mode or with `MCMC` for the full posterior.

## Prior-Aware SAEM: `SAEMMAP`

`SAEMMAP` takes the same keyword arguments as `SAEM` and estimates the mode of the marginal posterior of the fixed effects,

```math
\hat\theta = \arg\max_\theta \; \log p(y \mid \theta) + \log p(\theta),
```

with the priors declared in `@fixedEffects` (at least one free fixed effect needs one, as for `MAP`). Since `log p(y | θ) + log p(θ) ≥ Q(θ | θ_k) + H_k + log p(θ)` with equality at `θ = θ_k`, the EM ascent argument carries over when the log-prior is added to the M-step objective; the E-step and the stochastic approximation are unchanged.

- The log-prior is evaluated on the natural (untransformed) scale with no Jacobian, as in `MAP`, and enters the M-step objective once per evaluation. Under `MiniBatch` it is not scaled.
- Closed-form M-step updates do not include the prior, so parameters with a prior are updated numerically with their log-prior term (as for `penalty`); parameters without one keep their closed-form updates. The centering of a fixed effect against its random effect stays on; the shift then also accounts for the prior of that fixed effect. Prior-carrying parameters are kept inside the prior support, as in `MAP`.
- The convergence test uses `Q` without the log-prior, as with `penalty`.
- The reported objective, `get_loglikelihood` and information criteria exclude the prior. `get_notes(res).log_prior` holds the log-prior at the estimate.
- Wald UQ adds the curvature of the log-prior to the Louis information or the marginal Hessian, so standard errors are those of the posterior mode. `Multistart` ranks the runs by the marginal log-likelihood plus the log-prior.
- User `suffstats`, `q_from_stats` and `mstep_closed_form` are rejected.

```julia
res = fit_model(dm, SAEMMAP(; maxiters = 600))
get_notes(res).log_prior
```

## Basic Usage

The following example demonstrates a minimal SAEM workflow with a nonlinear mixed-effects model.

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
        eta = RandomEffect(Normal(0.0, 0.4); column=:ID)
    end

    @formulas begin
        mu = exp(a + b * t + eta)   # nonlinear in random effects
        y ~ LogNormal(log(mu), sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y = [1.0, 1.25, 0.95, 1.18, 1.05, 1.42],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

method = NoLimits.SAEM(;
    sampler=SaemixMH(),
    mcmc_steps=20,
    maxiters=40,
)

res = fit_model(dm, method)
```

## Constructor Options

The full set of constructor arguments is shown below. All arguments have defaults and are keyword-only.

```julia
using NoLimits
using Optimization
using OptimizationOptimJL
using LineSearches

method = NoLimits.SAEM(;
    # M-step optimizer
    optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking(maxstep=1.0)),
    optim_kwargs=(; iterations=4, g_abstol=1e-4, f_reltol=0.0, f_abstol=1e-3),
    adtype=Optimization.AutoForwardDiff(),

    # E-step sampler
    sampler=SaemixMH(n_learned=4),
    turing_kwargs=NamedTuple(),
    warm_start=true,
    mcmc_steps=nothing,   # resolved at fit time, see below

    # SA schedule
    sa_schedule=:robbins_monro,
    sa_burnin_iters=6,
    maxiters=600,
    t0=nothing,   # resolves to maxiters ÷ 2
    kappa=0.65,
    sa_phase1_iters=200,
    sa_phase2_kappa=-1.0,
    sa_schedule_fn=nothing,

    # Multi-chain E-step
    n_chains=1,
    auto_small_n_chains=nothing,
    small_n_chain_target=50,

    # SA variance annealing
    sa_anneal_targets=NamedTuple(),
    sa_anneal_schedule=:exponential,
    sa_anneal_iters=nothing,   # resolves to t0
    sa_anneal_alpha=0.95,
    sa_anneal_fn=nothing,

    # Variance lower bound
    auto_var_lb=true,
    var_lb_value=1e-5,

    # Convergence and stopping
    rtol_theta=0.0,
    atol_theta=5e-3,
    rtol_Q=1e-3,
    atol_Q=1e-4,
    consecutive_params=4,
    convergence_window=50,

    # Adaptive Q memory policy
    q_store_max=50,
    q_store_epsilon=1e-10,
    q_store_min=0,

    # Custom statistics hooks
    suffstats=nothing,
    q_from_stats=nothing,
    mstep_closed_form=nothing,

    # Built-in statistics hooks
    builtin_stats=:auto,
    builtin_mean=:none,
    resid_var_param=:σ,
    re_cov_params=NamedTuple(),
    re_mean_params=NamedTuple(),

    # M-step variant
    mstep_sa_on_params=true,

    # E-step retry (used when mstep_sa_on_params=true)
    max_estep_retries=3,
    retry_mcmc_steps=1,

    # Verbose / progress
    verbose=false,
    progress=true,

    # Final EB modes
    ebe_optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking(maxstep=1.0)),
    ebe_optim_kwargs=NamedTuple(),
    ebe_adtype=Optimization.AutoForwardDiff(),
    ebe_grad_tol=:auto,
    ebe_multistart_n=50,
    ebe_multistart_k=1,
    ebe_multistart_max_rounds=5,
    ebe_multistart_sampling=:lhs,
    ebe_rescue_on_high_grad=false,
    ebe_rescue_multistart_n=128,
    ebe_rescue_multistart_k=32,
    ebe_rescue_max_rounds=8,
    ebe_rescue_grad_tol=:auto,   # defaults to ebe_grad_tol
    ebe_rescue_multistart_sampling=:lhs,   # defaults to ebe_multistart_sampling

    # Bounds
    lb=nothing,
    ub=nothing,

    # RE annealing (collapse REs toward fixed effects)
    anneal_to_fixed=(),
    anneal_schedule=:exponential,
    anneal_min_sd=1e-5,
    anneal_iters=nothing,      # resolves to maxiters ÷ 2

    # Diagnostics storage
    store_obsLL=false,
    obsLL_every=1,
    store_diagnostics=false,
    diagnostics_every=1,

    # Fixed-effect preconditioning of the M-step
    precondition=true,

    # Observed information for Wald UQ (Louis' identity)
    louis=:deferred,
    louis_draws=500,

    # Location step and optional parts
    location_step=:optimize,
    refinements=(:nested_sums, :mixtures, :small_units, :curvature_guard, :curvature, :step_limit),

    # Final Laplace fit
    laplace_finish=false,
)
```

## Option Groups

The constructor arguments are organized into the following functional groups.

| Group | Keywords | What they control |
| --- | --- | --- |
| M-step optimizer | `optimizer`, `optim_kwargs`, `adtype` | Fixed-effect update in each SAEM iteration via [Optimization.jl](https://docs.sciml.ai/Optimization/stable/). |
| E-step sampler | `sampler`, `turing_kwargs`, `mcmc_steps`, `warm_start` | Random-effect sampling. |
| SA schedule | `sa_schedule`, `sa_burnin_iters`, `t0`, `kappa`, `sa_phase1_iters`, `sa_phase2_kappa`, `sa_schedule_fn` | Gain sequence shape and phases. |
| Multi-chain | `n_chains`, `auto_small_n_chains`, `small_n_chain_target` | Number of parallel MCMC chains per batch. |
| SA variance annealing | `sa_anneal_targets`, `sa_anneal_schedule`, `sa_anneal_iters`, `sa_anneal_alpha`, `sa_anneal_fn` | Post-M-step variance floor that decays over iterations to prevent early collapse. |
| Variance lower bound | `auto_var_lb`, `var_lb_value` | Hard permanent floor on variance / SD parameters. |
| Convergence and stopping | `maxiters`, `rtol_theta`, `atol_theta`, `rtol_Q`, `atol_Q`, `consecutive_params`, `convergence_window` | Windowed drift test and score check for early stopping; the score check also decides on `converged` (see [Convergence and Early Stopping](#convergence-and-early-stopping)). |
| Adaptive Q memory | `q_store_max`, `q_store_epsilon`, `q_store_min` | Ring buffer capacity and adaptive pruning policy for the numerical Q path. |
| Custom statistics hooks | `suffstats`, `q_from_stats`, `mstep_closed_form` | User-defined sufficient statistics and optional closed-form M-step. |
| Built-in statistics hooks | `builtin_stats`, `builtin_mean`, `resid_var_param`, `re_cov_params`, `re_mean_params` | Automatic closed-form parameter updates for supported distribution structures. |
| M-step variant | `mstep_sa_on_params` | Use current-iteration samples (not ring buffer) with Robbins-Monro parameter update (default). |
| E-step retry | `max_estep_retries`, `retry_mcmc_steps` | Re-sample batches that yield a non-finite objective when `mstep_sa_on_params=true`. |
| Laplace finish | `laplace_finish` | Optional final Laplace fit from the SAEM estimate, kept if its sampled likelihood is not lower (see [Laplace Finish](#Laplace-Finish)). |
| Location step | `location_step` | `:optimize` or `:newton` (see [Location Step of the Random Effects](#Location-Step-of-the-Random-Effects)). |
| Optional parts | `refinements` | Parts of the algorithm that can be switched on or off one by one (see the [`SAEM`](@ref) docstring). Only `:mixture_start` is off by default: with it, the start values of a `MixtureModel` random effect come from a `Laplace` fit (see [Closed-form updates](saem-advanced.md)). |
| Final EB modes | `ebe_*`, `ebe_rescue_*` | Post-fit empirical Bayes mode optimization used by random-effects accessors. |
| Bounds | `lb`, `ub` | Optional transformed-scale bounds on free fixed effects. |
| RE annealing | `anneal_to_fixed`, `anneal_schedule`, `anneal_min_sd`, `anneal_iters` | Progressive shrinkage of selected RE prior SDs toward `anneal_min_sd` over iterations `1:anneal_iters`. `:exponential` and `:linear` reach it, collapsing those effects to fixed; `:gamma` ends at about 4% of the initial SD with the defaults. The stopping test uses only later iterations. |
| Diagnostics storage | `store_obsLL`, `obsLL_every`, `store_diagnostics`, `diagnostics_every` | Per-iteration observed-data log-likelihood and parameter histories stored in the fit diagnostics (needed by [`plot_em_trajectories`](@ref)). `obsLL_every` also sets how often the log-likelihood shown by `verbose` and the progress bar is computed. |
| Preconditioning | `precondition` | M-step optimizes a scaled offset from the start values (see the [`SAEM`](@ref) docstring). |
| Observed information | `louis`, `louis_draws` | Louis' identity information for Wald UQ (see [Observed Information Inputs](#observed-information-inputs)). |

## Constructor Input Reference

The constructor signature block above lists every keyword with its default. The [`SAEM`](@ref) entry in the API reference describes the keywords one by one. This section explains the behavior of the option groups whose effect is not obvious from their names.

### E-step Sampling Inputs

These arguments configure the MCMC sampling of random effects at each SAEM iteration.

- `sampler`
  - Sampler used for the random-effect E-step.
  - Default: `SaemixMH(n_learned = 4)`. See [Samplers](#samplers) for all available options.
- `turing_kwargs`
  - Additional keyword arguments passed to Turing sampling calls. `SaemixMH` and `AdaptiveNoLimitsMH` read only `n_samples`, the number of sweeps or steps per E-step. `n_samples` is set by `mcmc_steps`, so a value given here is overridden.
- `mcmc_steps`
  - Number of MCMC samples drawn per iteration.
  - Default: `nothing`. For `SaemixMH` (the default sampler) this resolves at fit time to `max(1, cld(n_b, 3))` sweeps, where `n_b` is the number of random-effect dimensions of the largest batch (one sweep per three dimensions, so batches with at most three dimensions use one sweep), and to one sweep for a chain whose learned proposals have replaced kernel 3. When all individuals share all levels of a second grouping column (crossed random effects) and normal effects of both columns enter as a sum, only the dimensions that belong to the same individuals count in `n_b`. For any other sampler it resolves to `80`.
  - Must be at least `1`.
- `warm_start`
  - When `true`, reuses latent-state sampler state between iterations where available.
  - When `false`, every E-step after the first starts a new chain from a prior draw. With `SaemixMH` the new chain first runs `cold_start_sweeps` (default 50) burn-in sweeps that are discarded, so each E-step costs that many sweeps more than with `warm_start = true`.

Mini-batch SAEM (the E-step on a random subset of batches per iteration) is a wrapper around the method: `fit_model(dm, MiniBatch(SAEM(); schedule = 20))`. See [Mini-batching](minibatch.md).

### M-step Optimization Inputs

When the M-step is performed numerically (i.e., no closed-form update is provided), these arguments control the fixed-effect optimization.

- `optim_kwargs`
  - Keyword arguments forwarded to `Optimization.solve`.
  - Default: `(; iterations=4, g_abstol=1e-4, f_reltol=0.0, f_abstol=1e-3)`. The inner LBFGS is capped at 4 iterations per SAEM step; the outer SA loop provides the global convergence trajectory. `f_abstol` is a change of the log-likelihood. A relative limit would depend on the units of the outcome.
- `mstep_sa_on_params`
  - When `true` (default), the M-step optimizes only the current iteration's samples and applies a Robbins-Monro parameter update: `θ_new = θ_old + γ*(θ̂ - θ_old)`. The ring buffer is capped to capacity 1, eliminating storage and reweighting overhead from previous snapshots. This is significantly more memory-efficient than the ring-buffer path and is the recommended mode.
  - The SDs of normal and log-normal outcomes without a closed-form update, for example both SDs in the combined error model `Normal(f, sqrt(s^2 + (p * f)^2))`, average their variances with a step of at most 0.3, also while γ = 1. For one set of draws such an SD can be zero at the maximum, and since the derivative vanishes there on the log scale, the fit could not leave it again. This applies to fixed effects on the `:log` scale that the SD grows with (not to a precision) and that occur nowhere else in the model, except with `builtin_mean = :glm`.
  - When `false`, the M-step minimizes the full ring-buffer Q-function and sets `θ_new = θ̂` directly. Useful as a diagnostic or when you want the classical ring-buffer SAEM behavior.

SAEM uses the SciML [Optimization.jl](https://docs.sciml.ai/Optimization/stable/) interface for numerical M-step updates.

- `adtype`
  - AD backend that differentiates the numerical M-step objective. Default: `AutoForwardDiff()`.
  - With ForwardDiff, a gradient of the M-step objective costs one model evaluation per 12 numerically optimized parameters, for each sample the M-step averages over (the current chains, or up to `q_store_max` snapshots with `mstep_sa_on_params = false`). For network weights this grows with the number of weights; fewer chains or snapshots and a smaller M-step `maxiters` in `optim_kwargs` reduce it.
  - `AutoEnzyme()` (reverse mode, after `using Enzyme`) differentiates the numeric M-step with a fixed number of model evaluations per gradient, whatever the number of parameters. The differentiated M-step objectives then run serially, whatever `serialization` is; the E-step stays threaded. SimpleChains networks cannot be differentiated by Enzyme. The fits agree with ForwardDiff fits up to the optimizer tolerance of each M-step, not bitwise: with at most 12 numerically optimized parameters, the ForwardDiff M-step uses a value-and-gradient cache and carries a BFGS preconditioner from one M-step to the next.

### Automatic Centering

When a fixed effect and a random effect enter the model only through their sum, the likelihood is invariant under `a → a + δ`, `η → η - δ`, and plain SAEM moves slowly along this ridge. SAEM detects such pairs automatically and, after every M-step that is not skipped (γ > 0, and no RE annealing via `anneal_to_fixed` active), shifts the fixed effect by `γ·δ` and the stored random-effect samples by `-γ·δ`. Here `δ` is the mean over levels and chains of `η` minus its prior mean, weighted by the batch weights (levels with weight 0 are skipped), and `γ` is the current step size, so the shift does not carry one iteration's Monte Carlo noise into the fixed effect. The estimand is unchanged; only the iteration path changes. The detected pairs are reported in an `@info` message at the start of the fit. With a `penalty` on the fixed effect, or a prior in `SAEMMAP`, `δ` maximizes the prior density of the moved draws minus the penalty plus the log-prior. With finite bounds (declared or `lb`/`ub`) it is the best shift that stays inside them. A random effect with levels pinned by `constants_re` and any fit with an `extra_objective` are not centered.

A pair `(a, η)` qualifies when `η` has a `Normal` or `MvNormal` distribution, `a` is a free scalar fixed effect that does not appear in any random-effect distribution, and in `@formulas`/`@preDifferentialEquation` both occur only as arguments of the same sum `a + η` (or `a + η[k]`), never in `@DifferentialEquation` or `@initialDE`. Brackets inside a sum do not matter, and a product `exp(a) * exp(η)` counts as `exp(a + η)`. A part of the sum can have a name of its own, as in `tv = a + b * x.w` and `v = exp(tv + η)`, also over several lines, in `@preDifferentialEquation` and inside `let` or `begin ... end`, if each name is assigned once and a name for only a part of the sum is not used in `@DifferentialEquation` or `@initialDE`. For a vector random effect, every component must be paired. `a` must either be on the identity scale (additive shift), or on the log scale and appear as `a * exp(η)` or `a * exp(η + ...)` (the shift is applied to `log a`). A `LogNormal` random effect qualifies when it enters only as `a * η` with `a` on the log scale and lower bound 0; the shift then acts on `log a` and `log η`.

If the sum also contains a normal random effect of another grouping column, as in `a + η_id + η_site` or `a * exp(η_id + η_occasion)`, SAEM and MCEM center this second effect in the same way. This includes a mean that stands in the distribution of the first effect, `η_id = RandomEffect(Normal(a, ω); column = :ID)`.

Covariate effects in the formulas, as in `exp(μ + β * x.w + η)`, are centered as well (SAEM and MCEM). Without this step the draws of `η` already contain the present effect, so with precise data `β` stays near its start value and `ω` absorbs the effect. After the M-step `β → β + γ·δ` and `η → η - γ·δ * x.w`, together with the typical value (`μ` in the sum, or the mean in the distribution of `η`). `δ` is the generalized least squares fit of `η` minus its prior mean on the covariates over levels and chains. The likelihood of the outcomes does not change, and the expected step is zero at a stationary point of the usual updates. An `@info` message names the coefficients.

This applies to a free scalar coefficient on the identity, log or logit scale that occurs only in products with covariates, each in one sum with the same `Normal` or `MvNormal` effect. A number counts as a covariate, as in `2β + η`. The covariate can be part of an expression, as in `β * log(x.WT / 70)` or `β * (x.SEX == 1)`. `(x.WT / 70)^β * exp(η)`, `- β * x.w` and a scalar `LogNormal` effect as in `η * (x.WT / 70)^β` are recognized too. Names for parts of the sum, penalties, priors (`SAEMMAP`, `MCEMMAP`) and bounds are treated as for the fixed effects above; a coefficient at its bound stays there while the others move. A covariate declared as `Covariate()` counts as constant if its values are constant on every level of `η`.

If the covariate changes within the levels of `η`, as a body weight `w` that is measured at every visit, the step uses its mean `m` on each level, `β → β + γ·δ` and `η → η - γ·δ * m`. This changes the likelihood of the outcomes a little, through `w - m`, so `δ` is one damped Newton step on the outcome log-likelihood plus the log prior density of the moved draws (and the prior or penalty of the parameters). The expected step is again zero at a stationary point of the usual updates if the outcome log-likelihood is differentiable in `η`. The step costs about one more gradient of the outcome log-likelihood per iteration, and it needs its derivative with respect to `η` (ForwardDiff); without one, these coefficients are not centered and a warning says so. It is used if at most a fifth of the variance of the covariate is within the levels. Above that the usual updates are fast enough.

Not covered are

- covariates with more than a fifth of their variance within the levels of `η`,
- a coefficient that is also used outside the sum with `η`, or in a name that is assigned twice, for example in both branches of an `if`, or in a loop,
- random effects with levels pinned by `constants_re`,
- fits with an `extra_objective`, custom `suffstats` or `anneal_to_fixed`.

In these cases SAEM can need far more iterations. If the covariate is constant within the individual, write its effect into the distribution of the random effect instead, `η = RandomEffect(Normal(μ + β * x.w, ω); column = :ID)` with `exp(η)` in the formulas. The model is the same.

### Scale Step of the Random Effects

EM and SAEM change a random-effect SD ω only slowly when it is much smaller than the residual error of an individual mean, because the draws of η then follow their prior, and they also approach an estimate ω = 0 slowly. After every M-step SAEM therefore multiplies the deviations `δ = η - E[η]` of the current draws and ω jointly by a factor α (parameter expansion, [lavielle2007parameter](@citet)). This leaves the prior density of `δ / ω` unchanged, so α is chosen from the outcome log-likelihood, minus a `penalty` and `extra_objective` at the new ω, with one damped scoring step in `log α` per random-effect component. If the outcome log-likelihood is differentiable in η, the expected step is zero exactly where the EM update of ω is stationary, so the step changes the iteration path, not the estimand. This is not certain when the outcome log-likelihood jumps in η, for example with a random lag time before a bolus dose.

The step applies to `Normal`, `LogNormal`, `MvNormal` and `MvLogNormal` random effects (for the log-normal families δ is taken on the log scale) whose spread is set by free fixed effects that occur nowhere else in the model, with a closed-form or a numeric M-step. This is tested on the distribution itself: changing the parameter must multiply the SD of some components by one common factor in all individuals and change nothing else, as ω in `Normal(μ, ω)`, `v` in `Normal(μ, sqrt(v))` or `MvNormal(μ, v * I)`, `l` in `Normal(μ, exp(l))` and the matrix in `MvNormal(μ, Ω)`. Special cases:

- Under `MiniBatch` the score comes from the batches drawn in the iteration, and all draws are rescaled.
- With custom `suffstats` and an `extra_objective` there is no step, because the averaged statistics of the user cannot be rescaled.
- A random effect in `anneal_to_fixed` has no spread to estimate. Its mean is moved jointly with its draws instead, if the mean is a free fixed effect of its own.

When ω is so small that the draws carry almost no information about α, for example after a start value far below the estimate, the scoring step has no usable signal. At the iterations `maxiters * (2, 3, 4) ÷ 8` SAEM then computes the log-likelihood with this random effect integrated out on a grid, for 13 factors from 1 to 1000, and takes the best one. This requires that the factor acts on one random-effect value per batch, so the search is not available for a random effect with several levels per batch (nested or crossed random effects) or for a variance shared by several components.

The step needs the derivative of the outcome log-likelihood with respect to η (ForwardDiff); when the model does not support that, SAEM warns and continues without the step.

### Location Step of the Random Effects

While the SD ω of a random effect is small, its draws stay close to the mean μ they were drawn with. The usual update of μ, the mean of the draws, then moves μ only slowly, and ω cannot approach its estimate as long as μ is far off, so that a fit can end far from the maximum of the likelihood. The numeric M-step therefore also moves μ together with the draws, `η → η + δ` (parameter expansion, as in the scale step), jointly with the fixed effects of the outcome model. This leaves the prior density of `η - μ` unchanged, so δ is chosen from the outcome log-likelihood, minus a `penalty` (for `SAEMMAP` also plus the log-prior) at the new μ. If the outcome log-likelihood is differentiable in η, the expected step is zero at a stationary point of the usual updates, so the step changes the iteration path, not the estimand.

The step follows the usual update of μ, closed-form or numeric, and runs only while the step size γ is 1, which with the default schedule are the first `t0` iterations after the burn-in. It brings the iterates close to the maximum; the later iterations do without it. This matters when the outcome log-likelihood jumps in η, for example with a random lag time before a bolus dose. The derivative then misses the jumps and the step can move μ in a wrong direction, which the later iterations correct.

It applies to scalar and vector fixed effects that occur only in the location of `Normal`, `LogNormal`, `MvNormal` or `MvLogNormal` random effects, for example μ in `Normal(μ, ω)` and μ and β in `Normal(μ + β * x, ω)` with a covariate `x`. For the log-normal families the draws move on the log scale. A model with only closed-form updates therefore also runs the M-step `optimizer` in these iterations, which can take most of the time of a small model. With `location_step = :newton` such a model takes one damped Newton step per iteration instead: the Hessian, from finite differences of the gradient, is kept for up to 10 iterations, and a step that does not improve the objective is halved. Models with outcome parameters that need the optimizer anyway, with more than 12 shifted means, with `lb`/`ub` or another `adtype` than ForwardDiff use the optimizer in both cases. There is no location step

- for a random effect in `anneal_to_fixed` (see the scale step), with levels pinned by `constants_re`, or whose location contains a parameter with finite bounds (the limits of a `:log` or `:logit` scale do not count),
- with an `extra_objective`, custom `suffstats`, `likelihood_weights`, `builtin_mean = :glm` or `mstep_sa_on_params = false`,
- with an `optimizer` that is not a gradient-based method of Optim.jl,
- when the outcome log-likelihood cannot be differentiated with respect to η, or this derivative is not finite, as for `exp(h * log(t))` with a random effect `h` at `t = 0`.

### E-step Retry Inputs

When `mstep_sa_on_params=true`, batches that produce a non-finite objective after an E-step update are automatically re-sampled before the M-step. This makes the mode safe to use with any sampler, including Turing-based samplers (`MH()`, `NUTS`) that can occasionally draw from low-density regions early in training.

- `max_estep_retries`
  - Maximum number of re-sampling attempts for non-finite batches per iteration.
  - Must be `≥ 0`. Setting to `0` disables the retry mechanism entirely.
  - Default: `3`.
- `retry_mcmc_steps`
  - Number of MCMC steps used in each retry attempt (per bad batch).
  - Must be `≥ 1`.
  - Default: `1`.

Only batches with a non-finite log-joint are retried; finite batches are not touched. If a batch remains non-finite after all retries, it is skipped for this iteration and the previous sample is retained.

### SA Schedule Inputs

The SA gain sequence `γ_t ∈ [0, 1]` controls how aggressively new samples update the running statistics at each iteration. SAEM supports three schedule modes selected by `sa_schedule`.

- `sa_schedule`
  - `:robbins_monro` (default): classic Robbins-Monro two-phase schedule built from `t0` and `kappa`.
  - `:two_phase`: explicit two-phase schedule built from `sa_phase1_iters` and `sa_phase2_kappa`.
  - `:custom`: user-supplied function `sa_schedule_fn(iter, opts) -> Float64`.

#### `:robbins_monro` schedule

| Phase | Condition | γ |
| --- | --- | --- |
| Burn-in | `iter ≤ sa_burnin_iters` | 0 (no SA update) |
| Stabilization | `sa_burnin_iters < iter ≤ sa_burnin_iters + t0` | 1 |
| Decay | otherwise | `((phase3_total - k3) / phase3_total)^kappa` |

where `phase3_total = maxiters - sa_burnin_iters - t0` and `k3 = iter - sa_burnin_iters - t0`.

- `sa_burnin_iters::Int = 6`: iterations before SA updates begin. During burn-in no SA smoothing is performed, no samples are stored and the M-step is skipped, so θ stays at its start value. Any iteration with γ = 0 skips the M-step, which includes the final `:robbins_monro` iteration. If `maxiters <= sa_burnin_iters` (with any schedule other than `:custom`), every iteration is burn-in: θ is returned at its start value, up to the variance-floor and `sa_anneal` clamps, and a warning is emitted.
- `t0::Union{Nothing,Int} = nothing`: length of the stabilization phase (γ = 1). `nothing` resolves to `maxiters ÷ 2` (i.e. `300` at the default `maxiters=600`). If an explicit `t0` leaves no decreasing-step phase under `:robbins_monro` (`t0 >= maxiters - sa_burnin_iters - 1`, with `maxiters > sa_burnin_iters`), the estimate is a single γ = 1 iterate and the constructor warns.
- `kappa::Float64 = 0.65`: decay exponent controlling how quickly γ falls off after stabilization.

#### `:two_phase` schedule

| Phase | Condition | γ |
| --- | --- | --- |
| Burn-in | `iter ≤ sa_burnin_iters` | 0 |
| Phase 1 | `sa_burnin_iters < iter ≤ sa_burnin_iters + sa_phase1_iters` | 1 |
| Phase 2 | otherwise | `k2^sa_phase2_kappa` |

where `k2 = iter - sa_burnin_iters - sa_phase1_iters`.

- `sa_phase1_iters::Int = 200`: length of the full-weight phase.
- `sa_phase2_kappa::Float64 = -1.0`: exponent for phase-2 decay. It must be a finite negative number; γ = `k2^sa_phase2_kappa` then decreases, faster for more negative values. A value close to 0 gives a slow decay.

#### `:custom` schedule

- `sa_schedule_fn`: a callable with signature `(iter::Int, opts::SAEMOptions) -> Float64` returning `γ ∈ [0, 1]`.

### Multi-Chain E-step

Running multiple independent MCMC chains per batch and using the samples of every chain in the sufficient statistics (the chains are not averaged, which would shrink the RE variances) reduces variance in the E-step at the cost of proportionally more likelihood evaluations.

- `n_chains::Int = 1`: number of MCMC chains run per batch per iteration.
- `auto_small_n_chains::Union{Nothing, Bool} = nothing`: `true` increases `n_chains` for small datasets so that the total number of E-step samples (`n_batches × n_chains`) reaches `small_n_chain_target`. Useful when the dataset has few individuals and few batches. The default `nothing` means `true`, except for models whose ODE is integrated numerically (not wholly in closed form), where it means `false`: there the extra chains multiply the ODE solves of the E-step. In a test fit of an indirect-response ODE model with 40 individuals (three seeds) the fit time roughly halved and the -2 log-likelihood was 0.4 to 0.8 higher. Set `true` or `false` to override.
- `small_n_chain_target::Int = 50`: target total sample count used by `auto_small_n_chains`.

With few draws per iteration (random-effect levels times chains) a weakly identified random-effect SD ω, that is, one that is small compared with the residual error of an individual mean, fluctuates strongly. The closed-form statistics of a random effect are therefore averaged with a step of at most `clamp(draws / 1000, 0.3, 1)`, also during the γ = 1 phase (see `builtin_stats`). In test fits of a random-intercept model with 200 individuals, two observations each, ω = 0.3 and residual SD 0.6 (eight data sets, 200 seeds each, `SAEM(maxiters = 300)`, the default before #637), the root mean square error of log ω was 0.2 to 0.3 standard errors (SE) with the default settings, and 0.2 to 0.4 SE with the start value ω = 0.1.

The averaging makes successive iterates similar, which the drift tests do not allow for. In five of the eight data sets the score check ended most fits, after 240 to 260 iterations on average (see [Convergence and Early Stopping](#Convergence-and-Early-Stopping)). Where ω is identified too weakly for the short check during the fit, most fits run to `maxiters`. Whether a fit has converged is decided by the check at the estimate: in this example 66 to 100 % of the fits were marked as converged, depending on the data set, and 42 to 99 % with `louis = false`.

In further test fits (six data sets, one of them with 50 individuals, four observations each and ω = 0.4) the start value 0.03 gave the same accuracy as the default, and so did the numeric M-step (`builtin_stats = :none`), a `penalty`, an `extra_objective`, custom `suffstats`, pinned levels and `anneal_to_fixed`: no fit was marked as converged with a parameter more than one SE off (21000 fits). With mini-batches of half the individuals this happened in 0.3 % of 9000 fits. In two data sets with a less precise ω (SE of log ω 0.21 and 0.40) and the numeric M-step it happened in 2 % of 1200 mini-batch fits.

ω can still stay far below its estimate in these cases:

- The [scale step](#Scale-Step-of-the-Random-Effects) does not apply, for example because one parameter sets the SD of two random effects or also occurs in `@formulas`, or with custom `suffstats` together with an `extra_objective`. Such a fit is marked as converged only under stricter limits (see [Convergence and Early Stopping](#Convergence-and-Early-Stopping)), but the estimate is not corrected: in test fits of two such models with 200 individuals and the default start value, 32 to 78 % were marked as converged, depending on the data set, and 5 to 24 % had a parameter more than one SE off, none of them marked as converged. Use a random-effect distribution whose SD has its own parameter, more chains, for example `n_chains = 5`, or another estimator.
- The start value of ω is far too small and the grid search described there is not available. Start ω at or above the expected value.

A larger `maxiters` also lengthens the γ = 1 phase and does not reliably help. `auto_small_n_chains` adds chains only below `small_n_chain_target` batches, and by default not for numerically integrated ODE models.

When the maximum likelihood estimate of ω is 0, SAEM returns a small positive ω. In test fits with two observations per individual and residual SD 0.6 the median was 0.08 with 50 individuals, 0.06 with 200 and 0.02 with 800.

### SA Variance Annealing

After each M-step, scalar variance and SD parameters for RE distributions can be clamped to a decaying lower floor. This prevents variance parameters from collapsing to near-zero too early in the run (when the E-step is still mixing poorly), while allowing them to reach their optimal value once the chain has warmed up.

The floor starts at `alpha × initial_value` and decays to zero over `sa_anneal_iters` iterations, which by default matches the SA stabilization length `t0`. Since it is proportional to the start value, it does not help when the start value itself is too small.

- `sa_anneal_targets::NamedTuple = NamedTuple()`: explicit mapping of fixed-effect name to `alpha` value, e.g., `(; τ = 0.9)`. When empty, targets are auto-detected from `re_cov_params` for the Gaussian RE families (Normal, LogNormal, and their multivariate diagonal-covariance forms MvNormal, MvLogNormal, MvLogitNormal). For multivariate covariances the floor is applied per diagonal entry; off-diagonal entries are not clamped. `alpha = 0` disables the floor.
- `sa_anneal_schedule::Symbol = :exponential`: shape of the floor decay.
  - `:exponential`: `floor = alpha × init × exp(-3 × frac)`.
  - `:linear`: `floor = alpha × init × (1 - frac)`.
- `sa_anneal_iters = nothing`: number of iterations over which the floor is active. Defaults to `nothing`, which resolves to `t0` (the SA stabilization length), so `t0 = 0` gives no floor; pass `sa_anneal_iters` to keep a floor without a stabilization phase. Must be at least `1`.
- `sa_anneal_alpha::Float64 = 0.95`: fraction of the initial parameter value used as the starting floor (auto-detection mode only; explicit `sa_anneal_targets` carry their own alpha per entry).
- `sa_anneal_fn`: reserved for future use (not active); any value other than `nothing` raises an error.

SA variance annealing is distinct from `anneal_to_fixed`. The latter collapses an RE entirely into a fixed effect by shrinking its prior SD to zero; SA variance annealing only prevents its estimated variance from hitting zero prematurely during optimization.

### Variance Lower Bound

A hard, permanent lower bound is applied to scalar RE covariance and residual SD parameters after every M-step update. Unlike SA variance annealing, this floor does not decay - it is enforced for the entire run. The bound in effect is `min(var_lb_value, anneal_min_sd)`; with the default `anneal_min_sd = 1e-5`, a larger `var_lb_value` has no effect unless `anneal_min_sd` is raised as well.

- `auto_var_lb::Bool = true`: when `true`, automatically applies the lower bound to all scalar RE cov params (Normal, LogNormal, MvNormal scalar covariance) and the residual variance parameter.
- `var_lb_value::Float64 = 1e-5`: minimum value for the targeted parameters on the natural (untransformed) scale, capped at `anneal_min_sd` as described above. With outcomes in small units the estimates can lie below `1e-5`, so the default goes down to 1 % of the smallest start value of these parameters.

### Convergence and Early Stopping

SAEM stops before `maxiters` when both the fixed effects and the Q-function have been stationary for several consecutive iterations, or when a check of the likelihood score shows that the iterates are close to the maximum. Because single-iteration changes are dominated by Monte Carlo noise, stationarity is measured on a sliding window of recent iterates: the window is split in half and the drift between the two half-window means must stay within tolerance.

At each iteration past the SA stabilization phase (outside any active SA variance annealing floor, and after `anneal_iters` when `anneal_to_fixed` is set), the current transformed fixed-effect vector and the Q value are appended to a window of length `convergence_window`. Once the window is full, two tests run every iteration:

- θ test: every coordinate's drift between the half-window means (transformed scale) must satisfy `drift ≤ max(atol_theta, rtol_theta * scale_θ, 2 * mc_se)`, where `scale_θ = max(1, ‖older-half mean‖∞)` and `mc_se` is the Monte-Carlo standard error of the half-mean difference estimated from the within-half variance of the window. This standard error treats the iterates as independent. When the statistics of a random effect are averaged (see `builtin_stats`), successive iterates are correlated, the test is stricter and passes less often, above all with multivariate normal random effects. The score check (below) does not have this limitation.
- Q test: the same rule applied to the Q history. Any non-finite Q value in the window fails the test.

The `2 * mc_se` term is what makes the test fire in practice: while the step size γ is still large, both the θ trajectory and the per-iteration Q value fluctuate at Monte-Carlo noise scale, so a drift that is statistically indistinguishable from that noise counts as stationary, while a genuine trend (drift well above the noise level) blocks the stop. Under the default `:robbins_monro` schedule γ decreases to 0 over the run and the noise decays with it, but the test usually passes earlier, when γ is still about 0.5 to 0.75. The absolute and relative tolerances act as deterministic floors on top of the statistical criterion.

Each passing test increments its streak counter; a failing test resets it to zero. Once both streaks reach `consecutive_params`, or once the score check passes, the stopping test has passed and the fit enters a terminal phase: up to `convergence_window` further iterations after the drift tests and up to `convergence_window + convergence_window ÷ 2` after the score check (fewer if `maxiters` is reached), with step size `γ_j = 1/j`, where `j` starts at `⌈1/γ⌉` for the γ at which the tests passed. The terminal phase averages the sufficient statistics over its draws, so the returned estimate has a smaller Monte-Carlo error than the iterate at which the tests passed. Its iterations are labelled `:terminal` in the `schedule_phase` diagnostics. Iterations whose M-step was skipped (non-finite optimizer result, or γ = 0 in any iteration before the last, for example from a `:custom` schedule) fail both tests, so a frozen parameter vector cannot pass the stopping test; only with `consecutive_params = 1` can the final iteration alone complete the streak. A small positive γ is not treated as a skip: with a `:custom` schedule, the stopping test states that the iterates are stationary under that schedule.

The drift tests detect stationarity only: a slow drift can pass them, and correlated iterates can fail them at the maximum. The score check estimates the distance to the maximum instead. It draws the random effects at fixed parameters, so the mean of the complete-data scores is the score `s` of the observed-data log-likelihood there (Fisher's identity), and with the observed information `A` (see [Observed Information Inputs](#Observed-Information-Inputs)) the Newton step `A⁻¹ s` estimates the distance to the maximum. Let `d` be this distance and `m` its Monte Carlo standard deviation, both per free coordinate and in standard errors. The check is used twice.

During the fit, a short check of 50 E-steps runs at the mean of the last `h = convergence_window ÷ 2` iterates, in the first iteration past stabilization and in iterations `h`, `2h`, `4h`, ... past stabilization, as long as at least `4h` iterates exist and a full terminal phase still fits (iterations 307, 331, 356, 406 and 506 with the default settings). It passes when `d ≤ 0.75` and `m ≤ 0.5` for all coordinates and when the mean of the `h` iterates that lie `3h` iterations further back is also within 1.5 standard errors of the estimated maximum. The last condition excludes fits that still move slowly towards the maximum, where the small steps of the terminal phase would stop the parameters on the way. It can also delay or prevent the early stop after a start value far above the estimate: in test fits that started with SDs far too large, the fits ran about as long as without the score check. The check works on copies of the chains and of the random-number generators, so a check that does not pass leaves the fit unchanged. The short check gives no result when the estimated Monte Carlo error of a standard error exceeds 10 %, the limit that `compute_uq` also uses, or when `A` is not positive definite (typical for a weakly identified random-effect SD); later short checks still run. After a check without finite draws or with an error, no further short check runs in that fit. Its cost grows with the number of free coordinates: in a test model each short check took 10 % of the run time of a fit with `louis = false` and 30 free coordinates. There is none with more than 30, and none during the fit when `atol_theta` and `rtol_theta`, or `atol_Q` and `rtol_Q`, are both 0. There is also none during the fit when the [scale step](#Scale-Step-of-the-Random-Effects) does not cover the spread of a random effect: the spread then moves slowly, and the terminal phase would be too short.

After the fit, the check decides on `converged`, unless the [Laplace finish](#Laplace-Finish) ran, which then decides. With `louis = :posterior` it uses the draws of that phase at the returned estimate. With `louis = :deferred` (the default), `false` or `:online` it uses a short check, which is not stored as information for `compute_uq`: the one that ended the fit if there is one, with the distance taken from the returned estimate, and otherwise a new one at the returned estimate. When the Monte Carlo error of that new check exceeds 10 %, it is repeated at the same point with 100 and then 200 E-steps. A [mini-batch fit](minibatch.md) uses the short check with every `louis` option except `false`, which leaves the check out; such a fit is never marked as converged. The fit is marked as converged when

- `d ≤ 0.75` and `m ≤ 0.5` for all coordinates, also when the fit ran to `maxiters`, or
- the stopping test passed and `d - 2m ≤ 0.5` for all coordinates.

When the stopping test passed and the check rejects the fit, a warning names the coordinate with the largest distance. A coordinate that its score holds at a bound is left out, and so is a parameter at a limit of its scale in the check and in the θ drift test, for example a mean of 0 with `scale = :log`; a message and `get_notes(res).at_limit` name it. When the likelihood rises away from that limit, the fit is not marked as converged. `get_notes(res).score_check` stores the names `coords` with their `distance` and `mc_sd`. `get_notes(res).score_checks` lists every check as `(; iter, outcome, draws)`, with `outcome` one of `:ok_pass`, `:ok_fail`, `:mc_error`, `:indefinite`, `:no_draws`, `:not_finite` and `:exception`, and `get_notes(res).not_converged` states why `converged` is `false`. With a `penalty` or an `extra_objective` their gradient and Hessian are added to the score and to `A`. Under `anneal_to_fixed`, when this matrix is not positive definite, or when a short check is needed and not available, `score_check` is `nothing` and `converged` is the result of the stopping test. Under `MiniBatch` the check runs only after the fit, with all batches, and without its result `converged` is `false`.

The rule is stricter when the spread of a normal, log-normal or logit-normal random effect (scalar or multivariate) is estimated without the [scale step](#Scale-Step-of-the-Random-Effects): `d ≤ 0.5` and `m ≤ 0.25` for all coordinates, whatever the stopping test says, so a fit whose `A` is not positive definite is not marked as converged. If the step applies but its grid search is not available, only a matrix `A` that is not positive definite has this effect. With `louis = :deferred`, `false` or `:online`, when the short check does not pass in such a model, a check from `louis_draws` E-steps decides, so the fit takes about as long as with `louis = :posterior`. Under `anneal_to_fixed`, and with `louis = :deferred`, `false` or `:online` for more than 30 free coordinates, there is no such protection.

With `louis = :posterior` the check after the fit uses `A` also when `compute_uq` later rejects its standard errors as inaccurate, and is then less reliable: at points held 1.5 to 2.5 standard errors below the maximum likelihood estimate of a random-effect SD, it accepted 19 % of the fits with an estimated Monte Carlo error above 10 %, and none of those with accurate standard errors. The short check accepted 7 of 1800 fits held 1.5 or 2.5 standard errors above or below that estimate. In these designs, where ω is weakly identified, it was available in only about half of the fits held at the estimate itself. The check is local. Where the log-likelihood is far from quadratic the Newton step can be too short, for example for a random-effect SD close to 0. Compare with a longer run or another estimator, for example [`MCEM`](@ref), when parameters are poorly identified.

A check that ended the fit is listed twice in `get_notes(res).score_checks`: at its iteration, and at the end with `draws = 0`, for the distance from the returned estimate.

- `convergence_window::Int = 50`: window length (must be ≥ 4; the compared halves have length `convergence_window ÷ 2`) and maximum length of the terminal phase after the drift tests (after the score check 1.5 times as long). The score check can first pass in the first iteration past stabilization and the drift tests after `convergence_window + consecutive_params - 1`; the terminal phase follows.
- `rtol_theta = 0.0`, `atol_theta = 5e-3`: tolerances for the θ drift test. With `rtol_theta > 0` the limit of all coordinates grows with the largest of them, and so depends on the units of the data.
- `rtol_Q = 1e-3`, `atol_Q = 1e-4`: tolerances for the Q drift test.
- `consecutive_params::Int = 4`: consecutive passing iterations required of both tests.

Set `rtol_theta = atol_theta = 0` (or the Q pair) to disable early stopping and always run the full `maxiters` iterations. The per-iteration drift values are recorded in the fit diagnostics as `drift_θ` and `drift_Q` (`NaN` until the window first fills) and are shown in the `verbose` per-iteration log.

### Laplace Finish

Monte Carlo noise leaves the SAEM estimate short of the maximum along flat directions of the likelihood. With `laplace_finish = true` (off by default) SAEM therefore ends with a [`Laplace`](@ref) fit that starts at its estimate. The marginal likelihood of Laplace is an approximation, so its estimate is kept only if the likelihood is not lower there: it is sampled at both estimates by importance sampling with the same 128 standard draws per batch. Otherwise the SAEM estimate stays.

The fit also counts as converged if the Laplace fit converged and its sampled -2 log-likelihood is at most 1 above that of the SAEM estimate; if a standard deviation is at its lower limit or the spread of a random effect has no full scale step, only the score check counts. After an accepted finish the Louis information comes from new draws at the new estimate, also with `louis = :online`. `get_notes(res).laplace_finish` stores `(; accepted, converged, m2ll_em, m2ll_laplace)`. The finish is skipped, and this note is `nothing`, for mini-batches, conditional-likelihood weights, user `suffstats`, `anneal_to_fixed`, `MixtureModel` and simplex-valued (`Dirichlet`, `MvLogitNormal`) random effects, more than 200 free parameters, and models that Laplace cannot fit.

### Custom Statistics Inputs

SAEM supports a fully user-defined sufficient-statistics pathway, allowing closed-form M-step updates for models where the sufficient statistics are known analytically.

- `suffstats`
  - Callback for user-defined sufficient statistics:
    - `suffstats(dm, batch_infos, b_current, theta_u, fixed_maps) -> s_new`
- `q_from_stats`
  - Callback for Q evaluation from smoothed statistics:
    - `q_from_stats(s, theta_u, dm) -> Real`
- `mstep_closed_form`
  - Callback for user-defined closed-form M-step:
    - `mstep_closed_form(s, dm) -> ComponentArray`
  - The closed-form M-step is activated only when both `suffstats` and `mstep_closed_form` are provided.
### Adaptive Q Memory Policy Inputs

These arguments control the ring buffer used for numerical Q evaluation (the path taken when `suffstats` is not provided).

- `q_store_max` (default `50`)
  - Ring buffer capacity: the maximum number of snapshots retained at any time.
- `q_store_epsilon` (default `1e-10`)
  - Weight pruning threshold. After each push, snapshots whose SA weight falls below
    this value are removed from the oldest end of the buffer (subject to `q_store_min`).
    During the γ=1 stabilization phase all previous snapshots are immediately pruned,
    keeping only the current iteration's sample in the buffer.
  - The retained weights are renormalized to sum to 1 before evaluating Q, so the
    objective is scale-invariant to pruning.
  - Has no effect when `suffstats` is provided; a warning is emitted if set to a
    non-default value alongside `suffstats`.
- `q_store_min` (default `0`)
  - Guaranteed minimum number of retained snapshots. When epsilon pruning would reduce
    the active count below this floor, the most-recent snapshots are kept
    unconditionally regardless of their weight.

### Built-in Update Inputs

For common distribution structures, SAEM can automatically derive closed-form updates for selected parameter blocks without requiring user-supplied callbacks.

- `builtin_stats`
  - `:auto`, `:closed_form`, or `:none`.
  - `:auto` attempts to infer compatible closed-form mappings from the model structure.
  - `:auto` skips any parameter that is also referenced outside the block whose sufficient statistics would update it, or that occurs more than once in the distribution of its random effect, for example a random-effect scale that a deterministic formula also feeds into the outcome distribution, because the closed-form update would discard that information; such parameters fall back to the numeric M-step and are named in the startup info message.
  - `:gaussian_re` is accepted as a backward-compatible alias for `:closed_form`.
  - The statistics of a multivariate normal random effect (mean and covariance) are averaged with a stochastic-approximation step of at most 0.1, also during the γ = 1 phase. Resetting a full covariance each iteration to the moments of one draw per subject drove its correlation to the rank-1 boundary, from which SAEM does not recover. On the numeric M-step (`builtin_stats = :none`) the step of the parameters that set the spread of a random effect is limited in the same way if the [scale step](#Scale-Step-of-the-Random-Effects) applies to them. Under `MiniBatch` that limit is also multiplied by the share of the batches drawn, but by no less than 1/3.
  - The statistics of all other random effects are averaged with a step of at most `clamp(n / 1000, 0.3, 1)`, where `n` is the number of random-effect levels times the number of chains (the summed weights times the number of chains with a `weights` column). From `n = 1000` on the step is not limited.
- `builtin_mean`
  - `:glm` or `:none`.
- `resid_var_param`, `re_cov_params`, `re_mean_params`
  - Specify the target parameters for built-in updates when enabled.

When `suffstats` is provided, `builtin_mean=:glm` is skipped by design to avoid conflicting updates.

### Final EB Mode Inputs

After convergence, SAEM computes empirical Bayes modal estimates of the random effects for use by downstream accessors and diagnostics, configured through the `ebe_*` keywords. When `ebe_rescue_on_high_grad=true` (default `false`), a rescue strategy governed by the `ebe_rescue_*` keywords is activated if the final EB gradient norm remains above threshold. See the [`SAEM`](@ref) API entry for the full keyword list and defaults.

SAEM warns when the shrinkage of a scalar random effect at these modes is above 90 % (see [`compute_shrinkage`](@ref)) and the modes are near its population mean, except for effects in `anneal_to_fixed`. The data then do not support this random effect, typically because its SD is estimated at about zero, and it could be dropped from the model. The estimates are not changed.

### Bound Inputs

`lb`, `ub` are optional transformed-scale bounds for the numerical M-step over the free fixed effects. They do not apply to closed-form updates: those are clamped to each fixed effect's own declared natural-scale bounds (`lower`/`upper` in `@fixedEffects`), the eigenvalues of a `RealLiePSDMatrix` are clipped to `eigenvalue_lower`/`eigenvalue_upper` (with pinned eigenvalues, or different bounds within a block, the matrix is updated numerically instead), and scalar variance/scale targets additionally respect the `auto_var_lb`/`var_lb_value` floor. A warning is emitted when a finite `lb`/`ub` entry targets such a parameter; use `builtin_stats = :none` to enforce it. A vector mean with declared bounds and a non-diagonal covariance is updated numerically, together with the covariance.

### RE Annealing Inputs

- `anneal_to_fixed`
  - A `Tuple` of RE name `Symbol`s to progressively collapse toward fixed effects.
  - Each named RE must satisfy two eligibility conditions:
    1. Its distribution must be `Normal(μ, σ)` or `MvNormal(μ, Σ)`.
    2. For `Normal`, the SD `σ` must be a plain numeric literal in the `@randomEffects` block (e.g. `Normal(a, 2.0)`). Using a fixed-effect parameter or covariate as SD (e.g. `Normal(0.0, τ)`) raises an informative error at startup. For `MvNormal`, the start SD is the largest marginal SD of the initial distribution.
  - Default: `()` (no annealing).
- `anneal_schedule`
  - Controls the shape of the SD decay curve. Supported values:
    - `:exponential` (default) - exponential decay from the initial SD to `anneal_min_sd`.
    - `:linear` - linear interpolation from the initial SD to `anneal_min_sd`.
    - `:gamma` - keeps the initial SD `sd0` for `iter ≤ tg = min(t0, anneal_iters ÷ 2)` and then decays as `sd0 * (iter - tg)^(-kappa)`, using the same `t0` and `kappa` as the main schedule and floored at `anneal_min_sd`. It ends at `sd0 * (anneal_iters - tg)^(-kappa)` (about 4% of `sd0` with the defaults), not at `anneal_min_sd`.
- `anneal_min_sd`
  - Target SD reached at the final iteration by `:exponential` and `:linear`; lower floor for `:gamma`. It also caps the variance lower bound `var_lb_value` (see [Variance Lower Bound](#variance-lower-bound)).
  - Default: `1e-5`.

### Observed Information Inputs

With `louis = :deferred` (the default), `:posterior` or `:online` the fit provides the observed Fisher information of the free fixed effects, estimated with Louis' identity [louis1982finding](@cite) from posterior draws of the random effects, and `compute_uq(res; method = :wald)` uses it in place of the FOCEI or Laplace marginal Hessian. Writing `ℓ_b` for the complete-data log-likelihood of batch `b` and `E_b`, `Var_b` for moments under its random-effect posterior, the information is `I = Σ_b (-E_b[∇²ℓ_b] - Var_b[∇ℓ_b])`, formed per batch so that Monte Carlo noise does not enter through cross-batch products. With `likelihood_weights` the weighted fit solves `Σ_b E_b[∇ℓ_{w,b}] = 0` under the unweighted posterior, and `compute_uq` uses the sandwich `A⁻¹ B A⁻ᵀ` with `A = Σ_b w_b (-E_b[∇²ℓ_{w,b}] - Cov_b(∇ℓ_{w,b}, ∇ℓ_{u,b}))` and `B = Σ_b w_b² E_b[∇ℓ_{w,b}] E_b[∇ℓ_{w,b}]ᵀ`.

Both modes follow the stochastic approximation of the information of [kuhn2005maximum](@citet).

- `:posterior` runs a post-fit phase of `louis_draws` iterations (500 by default). The parameters are frozen at the estimate, copies of the final chains continue with forked per-batch random-number generators without a new burn-in, and the integrand of every iteration enters an equal-weight average. Since the parameters are fixed, each chain runs in one call of the fit's `sampler` per batch (`louis_draws` E-steps of the same length as in the fit, the last step of each kept), so a Turing sampler is set up once per batch and chain. It resembles nlmixr2's `covMethod = "sa"`, without identical numerics. The phase is decoupled from the cooling schedule. Averaging with the step sizes γ_k of the parameter updates would leave an effective sample size of about 22 iterations at `maxiters = 600` under the default schedule, and about 76 or 51 at the earliest early stop by the score check (iteration 382) or the drift tests (iteration 409), which is too few for the score cross-products.
- `:deferred` runs the `:posterior` phase at the first `compute_uq(res; method = :wald)` that uses the information instead of in the fit, from copies of the fit's final chains and random-number generators, so the information is bitwise that of `:posterior`. The result is cached in the fit; until then `get_notes(res).louis.status` is `:deferred`. A fit with `store_data_model = false` needs `compute_uq(res; dm)` with the fitted data, and `save_fit` does not keep the deferred state.
- `:online` averages, with equal weights, over the decreasing-step iterations of the fit itself, at no extra cost. It resembles nlmixr2's `covMethod = "fim"`, without identical numerics. If fewer than 20 such iterations are available, no information is stored and `compute_uq` falls back to the marginal Hessian with a warning.
- `false` stores nothing; Wald UQ uses the marginal Hessian.

The Louis computations draw no random numbers from the fit's streams, so the estimates are bitwise identical for every value of `louis`; only the `converged` flag can depend on it (see [Convergence and Early Stopping](#Convergence-and-Early-Stopping)). No information is stored under `MiniBatch` or `anneal_to_fixed`. For an `anneal_to_fixed` fit the Wald fallback uses the marginal Hessian of the declared model, in which the annealed random effects keep their declared prior, so its standard errors are not those of the collapsed model the fit represents (see [Uncertainty Quantification of Annealed Fits](saem-advanced.md#Uncertainty-Quantification-of-Annealed-Fits)).

A fixed effect that enters the model only as an additive shift of a normal random effect (`a + η`, or `a * exp(η)` with `a` on the log scale, the pairs that SAEM also uses for centering) is handled in the shifted latent `φ = η + a`, which carries the same information with far smaller Monte Carlo error. The coefficient of a centered covariate effect is handled in the same way, with `φ = η + β * x.w`, or `φ = η * exp(β * x.w)` for a `LogNormal` effect, but not with `likelihood_weights`. With `likelihood_weights` this does not hold: the shift moves `a` from the weighted observation term into the unweighted random-effect density, so for such a parameter the computed matrix differs from the weighted matrix `A` defined above (in a Gaussian test model with unequal weights it equals the unweighted information). The shift is applied in this case as well; for other parameters the estimate subtracts the posterior variance of the score from the complete-data information. When the random effects are strongly shrunk, the two are close and the difference carries relative Monte Carlo error; increase `louis_draws` if repeated fits give visibly different standard errors. The typical case is the standard deviation of a random effect with few levels, for example a site effect with 6 levels in a nested design. If the estimated information, with the Hessian of the fit's `penalty` and `extra_objective` terms added, is not positive definite or its condition number after scaling to unit diagonal exceeds 10¹², for example when an estimated random-effect standard deviation is close to zero, it is not used: `compute_uq` warns and falls back to the marginal Hessian.

The Monte Carlo error of the Louis standard errors is estimated from the same draws by batch means. The draws of every batch are split into 10 consecutive segments; segment `j` alone gives an information matrix `A_j`, and `A` is approximately the mean of the `A_j`. With `V = A⁻¹` and `v_k` its `k`-th column, a change `dA` changes `V_kk` by `-v_kᵀ dA v_k` to first order, so the Monte Carlo variance of `V_kk` is estimated as the sample variance of `v_kᵀ A_j v_k` over the segments divided by 10, and the Monte Carlo standard deviation of `SE_k = sqrt(V_kk)` as `sd(V_kk) / (2 SE_k)`. Segments of consecutive draws also take the autocorrelation of MCEM/SAEM chains into account when a segment is long compared with the autocorrelation time. `get_notes(res).louis` stores the segment matrices `A_segments`, the Monte Carlo standard deviations `se_mc` of the standard errors of the Wald coordinates `coords` (transformed scale) and the relative errors `se_mc_rel = se_mc ./ SE`, which also hold for the natural-scale standard errors of the delta method. `compute_uq` recomputes the relative errors for the matrix it inverts (with the Hessian of `penalty` and `extra_objective` added) and reports them as `louis_se_mc_rel` in the diagnostics. When one exceeds 10 %, `compute_uq` warns and uses the FOCEI/Laplace marginal Hessian instead, as for an indefinite matrix; if that Hessian is not positive definite or numerically singular at the estimate, it keeps the Louis information and warns. Refit with a larger `louis_draws` to keep the Louis information. The estimate is computed from the same draws as the standard errors: when the draws miss the tails of the posterior, both are too small, typically for the standard deviation of a random effect with few levels.

When all relative errors are at most 10 %, the fit therefore compares each standard error with an estimated relative error above 5 % with the Laplace approximation of the marginal likelihood. With `d_k = v_k / sqrt(V_kk)` and `H` the Hessian of the negative Laplace log-likelihood (plus `penalty` and `extra_objective`), `q_k = d_kᵀ H d_k` is computed from a second difference of the objective along `d_k`, which takes `1 + 2n` objective evaluations for `n` such standard errors. For an ODE model these evaluations use solver tolerances of at most `1e-8`. `q_k = 1` when the Louis information agrees with `H` along `d_k`. The values are stored in `get_notes(res).louis.curvature`; when `sqrt(q_k)` differs from 1 by more than 15 %, `compute_uq` warns and proceeds as for a Monte Carlo error above 10 %. The comparison is as accurate as the Laplace approximation, so it can miss an error, for example with few binary observations per subject, and standard errors with an estimated error below 5 % are not compared. It is skipped when the Laplace approximation is inaccurate at the kink of a `Distributions.Laplace` random effect, for example for three or more individuals nested in a site (see [Modes at the Kink of a Laplace Random Effect](laplace.md#Modes-at-the-Kink-of-a-Laplace-Random-Effect)). It is not made for fits with `likelihood_weights` or `louis = :online`, and not used when `compute_uq` is called with another `penalty` than the fit.

`se_mc` and `se_mc_rel` refer to the standard errors of `A⁻¹` (`vcov = :hessian`); the Monte Carlo error of the sandwich meat is not included. They are `nothing` when no estimate is available: with `louis = :online` (the draws of the fit iterations are not split), with fewer than 10 draws in a batch, or when `A` alone is not positive definite (a fit with `penalty` or `extra_objective`; `compute_uq` then still reports the error for the matrix it inverts).

## Advanced usage

Samplers, random-effect annealing, and closed-form M-step updates (including custom sufficient
statistics) have their own page: [SAEM: Samplers, Annealing, and Closed-Form Updates](saem-advanced.md).

## Optimization.jl Interface Example

When the M-step is performed numerically, any optimizer supported by [Optimization.jl](https://docs.sciml.ai/Optimization/stable/) can be used.

```julia
using OptimizationOptimJL
using OptimizationOptimisers
using LineSearches

method_lbfgs = NoLimits.SAEM(;
    optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking()),
    optim_kwargs=(maxiters=120,),
)

method_adam = NoLimits.SAEM(;
    optimizer=OptimizationOptimisers.Adam(0.05),
    optim_kwargs=(maxiters=150,),
)
```

## Accessing Results

After fitting, results are accessed through the standard accessor interface. Like MCEM, SAEM returns point estimates rather than a posterior chain.

```julia
theta_u = NoLimits.get_params(res; scale=:untransformed)
obj = get_objective(res)
ok = get_converged(res)
used_closed_form = NoLimits.get_closed_form_mstep_used(res)
notes = NoLimits.get_notes(res)  # includes closed_form_mstep_mode/sources and builtin_stats_closed_form_eligibility
notes.closed_form_mstep_mode     # :closed_form_only, :hybrid or :numeric_only; the extra location step does not count
notes.at_limit                   # parameters at a limit of their scale, left out of the convergence checks

re_df = get_random_effects(res)
```

## Likelihood Weights

With `DataModel(...; likelihood_weights = :v)` the E-step draws and the final empirical Bayes modes ignore the weights; the weights enter only the Q-function and the closed-form outcome statistics. This is a weighted complete-data EM, which differs from the weighted marginal likelihood that `Laplace`, `FOCEI` and `GHQuadrature` maximize (see [Conditional-Likelihood Weights](../data-model-construction.md#Conditional-Likelihood-Weights)). User-supplied `suffstats`, `q_from_stats` and `mstep_closed_form` are rejected together with `likelihood_weights`.

## Where to go next

- [SAEM: Samplers, Annealing, and Closed-Form Updates](saem-advanced.md) - the advanced options.
- [MCEM](mcem.md) - the other stochastic-EM method, and when to prefer it.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors for a SAEM fit.
- [Troubleshooting](../troubleshooting.md) - when a fit stalls or does not converge.
