# MCEM

The Monte Carlo Expectation-Maximization (MCEM) algorithm is a likelihood-based approach for fitting nonlinear mixed-effects models when the marginal likelihood cannot be computed in closed form. It alternates between two steps:

- an **E-step** that draws samples from (or forms a weighted approximation of) the conditional distribution of random effects given the current fixed-effect estimates, and
- an **optimization-based M-step** that updates the fixed effects by maximizing the Monte Carlo approximation of the expected complete-data log-likelihood.

This formulation accommodates arbitrary nonlinear observation models, including those defined through ordinary differential equations, without requiring analytically tractable integrals over the random effects.

Fixed-effect priors are ignored by `MCEM`. `MCEMMAP` takes the same keyword arguments and adds the log-prior of the fixed effects to the M-step objective, so it estimates the mode of the marginal posterior `log p(y | θ) + log p(θ)`. The rules are those of [`SAEMMAP`](@ref): natural-scale log-prior without Jacobian, added once and not scaled under `MiniBatch`; parameters with a prior are updated numerically while the others keep their closed-form updates, and centering stays on; the convergence test uses `Q` without the log-prior, as with `penalty`; the reported objective and likelihood exclude the prior and `get_notes(res).log_prior` records it; Wald UQ includes its curvature. At least one free fixed effect needs a prior.

## E-Step Strategies

MCEM supports two E-step implementations, controlled by the `e_step` argument.

### MCMC E-step (`MCEM_MCMC`)

The default strategy. Draws samples from the exact conditional distribution `p(b | y, θ)`
with an MCMC kernel. The default kernel is the native `SaemixMH`, so this path needs no
Turing; passing a [Turing.jl](https://turinglang.org/) sampler such as `Turing.NUTS()` or
`Turing.MH()` requires `import Turing`.

```julia
NoLimits.MCEM_MCMC(;
    sampler        = SaemixMH(),
    turing_kwargs  = NamedTuple(),
    sample_schedule = 100,
    warm_start     = true,
    thin           = 4,
)
```

- `sampler` - E-step kernel. Native (no Turing): `SaemixMH()`, `AdaptiveNoLimitsMH()`.
  Turing samplers such as `Turing.MH()` or `Turing.NUTS(...)` need `import Turing` (not
  `using Turing`, which collides with the NoLimits exports `Laplace`, `MAP`, `MLE`,
  `loglikelihood`, `logprior` and `predict`). Before v0.2.3 this defaulted to `NUTS(0.75)`
  with `sample_schedule = 250`.
- `turing_kwargs` - forwarded to Turing; the key `n_adapt` is interpreted explicitly. The key `n_samples` is overridden by `sample_schedule` and is read only when `sample_schedule = nothing`. The native samplers read only `n_samples`, the number of sweeps or steps per E-step.
- `sample_schedule` - number of MCMC samples per iteration; accepts an integer, a vector (iteration-indexed), a function `iter -> n_samples`, or `nothing` (use `turing_kwargs.n_samples`, default 100).
- `warm_start` - when `true`, reuses previous latent-state values as chain initialization. When `false`, every E-step after the first starts a new chain from a prior draw; with `SaemixMH` the new chain first runs `cold_start_sweeps` (default 50) burn-in sweeps that are discarded, so each E-step costs that many sweeps more.
- `thin` - keep every `thin`-th draw for the M-step, but never fewer than 25 draws: the effective interval is `max(1, min(thin, S ÷ 25))` for `S` draws per iteration. With the default 100 samples, 25 draws are kept.

`MCEM()` without an `e_step` builds its E-step from the shorthand keywords `sampler`, `turing_kwargs`, `sample_schedule` and `warm_start`, where `sample_schedule` defaults to `25` (25 warm-started `SaemixMH` sweeps per iteration, not thinned). The shorthand thins with `thin = 4` like `MCEM_MCMC`, so a `sample_schedule` of 50 or more keeps every `min(4, S ÷ 25)`-th draw. An explicit `MCEM_MCMC()` keeps its own default of 100 samples, thinned to 25.

### Importance Sampling E-step (`MCEM_IS`)

An alternative E-step based on self-normalized importance sampling (IS). Samples are drawn from a tractable proposal `q(b)` and reweighted by `log p(y, b | θ) − log q(b)`. The weighted Q-function replaces the uniform average used by the MCMC E-step.

IS requires only independent forward passes through the log-likelihood rather than a sequential Markov chain. For the same number of draws an iteration can therefore be faster than with MCMC when the model is expensive, for example with an ODE. The defaults differ, however: `MCEM_IS()` uses up to 500 draws and searches the posterior mode of every batch, `MCEM()` runs 25 sweeps. An iteration with `MCEM_IS()` then usually takes several times as long.

```julia
NoLimits.MCEM_IS(;
    n_samples             = 500,
    proposal              = :laplace,
    adapt                 = true,
    warm_start_mcmc_iters = 0,
    mcmc_warmup           = nothing,
    ramp                  = true,
)
```

- `n_samples` - number of IS draws per E-step iteration.
- `proposal` - proposal distribution (see [Proposal Modes](@ref) below).
- `adapt` - when `true`, updates the Gaussian proposal blocks after each IS iteration using IS-weighted statistics of the current samples.
- `ramp` - when `true`, the number of draws grows linearly from `min(n_samples, max(20, n_samples ÷ 10))` at the first iteration to `n_samples` at iteration `maxiters ÷ 2`, and stays at `n_samples` afterwards. The convergence test can only stop the fit once the full sample size is reached. With `ramp = false` every iteration uses `n_samples` draws.
- `warm_start_mcmc_iters` - number of initial iterations to run with the MCMC E-step before switching to IS. Use this to pre-warm the Gaussian proposal.
- `mcmc_warmup` - an `MCEM_MCMC` configuration used during the warm-up phase (defaults to `MCEM_MCMC()` when `warm_start_mcmc_iters > 0`).

#### Proposal Modes

| `proposal` | Behavior |
|---|---|
| `:laplace` (default) | Per batch, a multivariate t distribution (ν = 4) centered at the posterior mode of the random effects, with scale matrix from the Laplace curvature at the mode (Booth & Hobert 1999). Used when every random effect of the batch is `Normal`/`MvNormal`; other batches, and batches whose mode search fails, use `:gaussian`. |
| `:prior` | Each RE level is sampled independently from its prior `p(η \| θ)`. No adaptation. |
| `:gaussian` | Adaptive block-diagonal Gaussian in the bijected (unconstrained) space. Falls back to the prior in the first iteration. The blocks are updated after each iteration using IS-weighted posterior statistics. |
| `Function` | User-supplied function with signature `(θ, batch_info, re_dists, rng, n_samples) → (samples, log_qs)`. |

The `:gaussian` proposal approximates the per-individual posterior `p(η | yᵢ, θ)` in the bijected space. Because all samples are independent, the effective sample size (ESS) is typically close to `n_samples`, and the proposal improves with each iteration.

#### MCMC Warm-up then IS

When the Gaussian proposal needs a cold start, a short MCMC warm-up can be used to initialize the blocks before switching to IS:

```julia
es = NoLimits.MCEM_IS(
    n_samples             = 200,
    proposal              = :gaussian,
    adapt                 = true,
    warm_start_mcmc_iters = 5,
    mcmc_warmup           = NoLimits.MCEM_MCMC(
        sampler         = Turing.MH(),
        sample_schedule = 50,
        turing_kwargs   = (n_adapt=0, progress=false),
    ),
)
```

Iterations 1-5 use the MCMC E-step; the Gaussian proposal is initialized from those MCMC samples (with uniform weights). From iteration 6 onward the IS E-step is used.

#### User-Supplied Proposal

```julia
function my_proposal(θ, batch_info, re_dists, rng, n_samples)
    nb = batch_info.n_b
    samples = randn(rng, nb, n_samples) .* 2.0
    log_qs  = vec(sum(logpdf.(Normal(0.0, 2.0), samples); dims=1))
    return samples, log_qs
end

es = NoLimits.MCEM_IS(n_samples=100, proposal=my_proposal)
```

The function must return:
- `samples` - matrix of shape `(n_b, n_samples)` where `n_b` is the total dimension of all RE levels in the batch.
- `log_qs` - vector of length `n_samples` containing `log q(bₘ)` for each draw.

## Applicability

MCEM is designed for models that include both fixed and random effects:

- The model must declare at least one random effect and at least one free fixed effect.
- Multiple random-effect grouping columns and multivariate random effects are fully supported.

If fixed-effect priors are defined in the model, MCEM ignores them in its objective. To incorporate priors, use `MCMC` instead.

## Basic Usage

```julia
using NoLimits
using DataFrames
using Distributions
import Turing

model = @Model begin
    @fixedEffects begin
        a     = RealNumber(0.2)
        b     = RealNumber(0.1)
        sigma = RealNumber(0.3, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, 1.0); column=:ID)
    end

    @formulas begin
        mu = a + b * t + exp(eta)
        y  ~ Normal(mu, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C],
    t  = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y  = [1.0, 1.3, 0.9, 1.2, 1.1, 1.5],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)
```

**MCMC E-step (classic):**

```julia
res = fit_model(dm, NoLimits.MCEM(
    e_step  = NoLimits.MCEM_MCMC(
        sampler         = Turing.MH(),
        sample_schedule = 50,
        turing_kwargs   = (n_adapt=0, progress=false),
    ),
    maxiters = 30,
))
```

**IS E-step with prior proposal:**

```julia
res = fit_model(dm, NoLimits.MCEM(
    e_step   = NoLimits.MCEM_IS(n_samples=200, proposal=:prior),
    maxiters = 30,
))
```

**IS E-step with adaptive Gaussian proposal:**

```julia
res = fit_model(dm, NoLimits.MCEM(
    e_step   = NoLimits.MCEM_IS(n_samples=200, proposal=:gaussian, adapt=true),
    maxiters = 30,
))
```

## Constructor Options

The full set of constructor arguments is shown below. All arguments have defaults and are keyword-only.

```julia
using Optimization
using OptimizationOptimJL
using LineSearches
import Turing

method = NoLimits.MCEM(;
    # E-step (new unified interface)
    e_step=nothing,          # or MCEM_MCMC(...), MCEM_IS(...)

    # MCMC shorthand, used to build MCEM_MCMC when e_step = nothing
    sampler=SaemixMH(),
    turing_kwargs=NamedTuple(),
    sample_schedule=25,
    warm_start=true,

    # M-step
    optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking(maxstep=1.0)),
    optim_kwargs=(; iterations=10, g_abstol=1e-4, f_reltol=1e-6),
    adtype=Optimization.AutoForwardDiff(),

    # EM convergence
    verbose=false,
    progress=true,
    maxiters=100,
    rtol_theta=1e-3,
    atol_theta=1e-4,
    rtol_Q=1e-3,
    atol_Q=1e-4,
    consecutive_params=3,
    convergence_window=20,

    # Final EB estimation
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

    # Diagnostics storage
    store_diagnostics=false,
    diagnostics_every=1,

    # Fixed-effect preconditioning of the M-step
    precondition=true,

    # Closed-form M-step
    builtin_stats=:auto,
    resid_var_param=:σ,
    re_cov_params=NamedTuple(),
    re_mean_params=NamedTuple(),

    # Observed information for Wald UQ (Louis' identity)
    louis=:deferred,
    louis_draws=500,

    # Optional parts
    refinements=(:nested_sums, :mixtures),

    # Final Laplace fit
    laplace_finish=false,
)
```

Mini-batch MCEM (the E-step on a random subset of batches per iteration) is a wrapper around the method: `fit_model(dm, MiniBatch(MCEM(); schedule = 20))`. See [Mini-batching](minibatch.md).

## Option Groups

| Group | Keywords | What they control |
| --- | --- | --- |
| E-step | `e_step` | Sampling or IS strategy for the random effects. |
| M-step optimizer | `optimizer`, `optim_kwargs`, `adtype` | Optimization of fixed effects using [Optimization.jl](https://docs.sciml.ai/Optimization/stable/). `adtype = AutoEnzyme()` (reverse mode, after `using Enzyme`) suits many numerically optimized parameters such as network weights (not SimpleChains networks). An `adtype` other than ForwardDiff or FiniteDiff evaluates the numeric M-step objective serially. |
| EM stopping | `maxiters`, `rtol_theta`, `atol_theta`, `rtol_Q`, `atol_Q`, `consecutive_params`, `convergence_window` | Iteration limit and windowed drift test for early stopping. |
| Logging | `verbose`, `progress` | Diagnostic output and progress bar. |
| Final EB estimation | `ebe_*` and `ebe_rescue_*` options | Post-fit empirical Bayes mode computation used by random-effects accessors and diagnostics. |
| Bounds | `lb`, `ub` | Optional transformed-scale bounds for free fixed effects in M-step optimization. |
| Closed-form M-step | `builtin_stats`, `resid_var_param`, `re_cov_params`, `re_mean_params` | Which parameter blocks are updated from sufficient statistics instead of by the optimizer. |
| Diagnostics storage | `store_diagnostics`, `diagnostics_every` | Per-iteration parameter history stored in the fit diagnostics (needed by [`plot_em_trajectories`](@ref)). |
| Preconditioning | `precondition` | M-step optimizes a scaled offset from the start values (see the [`MCEM`](@ref) docstring). |
| Observed information | `louis`, `louis_draws` | Louis' identity information for Wald UQ. |
| Optional parts | `refinements` | Parts of the algorithm that can be switched on or off one by one; `:mixture_start` (start values of a `MixtureModel` random effect from a `Laplace` fit, see [SAEM](saem-advanced.md)), `:small_units`, `:curvature_guard`, `:curvature` and `:step_limit` are off by default (see the [`MCEM`](@ref) docstring). |
| Laplace finish | `laplace_finish` | Optional final Laplace fit from the MCEM estimate, kept if its sampled likelihood is not lower (see [SAEM](saem.md#Laplace-Finish)). |

## Behavioral Notes

The constructor signature block above lists every keyword with its default. The [`MCEM`](@ref) entry in the API reference describes the keywords one by one. The notes below explain the behavior that is not obvious from the names.

- **EM convergence.** MCEM monitors both fixed-effect stability (`rtol_theta`, `atol_theta`) and Q-function stability (`rtol_Q`, `atol_Q`) with the same windowed drift test used by SAEM: the last `convergence_window` iterates are split into two halves, and each coordinate's drift between the half means must satisfy `drift ≤ max(atol, rtol * scale, 2 * mc_se)`, where `mc_se` is the Monte-Carlo standard error of the half-mean difference estimated from the window itself (drift indistinguishable from sampling noise counts as stationary). `consecutive_params` is the number of consecutive iterations on which both tests must pass before convergence is declared; setting `rtol` and `atol` of a test to `0` disables early stopping. A parameter at a limit of its scale, such as a mean of 0 with `scale = :log`, is left out of the test and named in a message and in `get_notes(res).at_limit`; when the likelihood rises away from the limit, the fit is not marked as converged. See the SAEM page's [Convergence and Early Stopping](saem.md#Convergence-and-Early-Stopping) section for details. With a fixed, small Monte-Carlo sample size the EM iterates keep fluctuating at sampling scale, but drift within twice its Monte-Carlo standard error passes the test, so default fits usually stop before `maxiters`: in test fits of random-intercept models with 200 and 2000 individuals the median was 22 to 60 of 100 iterations. `verbose` enables iteration-level logging of `Q`, `dtheta`, `dQ`, and the drift values.
- **Score check.** Slow EM steps pass the drift test far from the maximum. When the test passes, MCEM therefore draws the random effects at the estimate and computes the distance to the maximum in standard errors, as [SAEM](saem.md#Convergence-and-Early-Stopping) does. The check takes 50 draws per batch, and up to 200 when the information is too noisy. The fit is marked as converged when the distance is at most 0.75 with a Monte Carlo error of at most 0.5. The check does not change the estimate. The check gives no result when nearly all information about a parameter is missing, for example with few individuals, very precise data and a covariate effect in `@formulas` that is not [centered](saem.md#Automatic-Centering). EM is then very slow, so this also counts as not converged, although the estimate can be right: compare with `laplace_finish = true` or another estimator, or write the effect in the mean of the random-effect distribution. `rtol_theta = 0` and `atol_theta = 0` run all `maxiters` iterations. `get_notes(res).score_check` holds the distances, `score_checks` its outcome and `not_converged` the reasons. The check looks at one maximum only and cannot tell a local maximum from the best one. It is left out with more than 30 free coordinates.
- **Monte-Carlo error of the estimate.** MCEM returns the last iterate, not an average over iterations. With the default 25 draws its Monte-Carlo standard deviation in these test fits was up to about 0.14 standard errors of the estimated parameter, for any number of individuals. More kept draws reduce it: `e_step = MCEM_MCMC(sample_schedule = 100, thin = 1)` halved it and `e_step = MCEM_IS()` reduced it to about 0.02 standard errors. `sample_schedule = 100` alone changes little, because the draws are then thinned to 25.
- **M-step.** The default `optim_kwargs = (; iterations=10, g_abstol=1e-4, f_reltol=1e-6)` caps the numerical M-step at 10 optimizer iterations per EM iteration. The M-step is warm-started at the current iterate and only has to increase the Monte Carlo Q-function (generalized EM), so the EM fixed point is unchanged.
- **Final EB modes.** After the EM iterations complete, MCEM computes empirical Bayes (EB) modal estimates of the random effects used by downstream accessors, configured through the `ebe_*` keywords (`ebe_grad_tol=:auto` selects a data-adaptive tolerance). When `ebe_rescue_on_high_grad=true` (default `false`), a rescue multistart governed by the `ebe_rescue_*` keywords is triggered if the final EB gradient norm remains above threshold.
- **Bounds.** `lb`, `ub` are optional transformed-scale bounds for free fixed effects in the M-step optimization. Parameters held constant via the `constants` fit keyword are excluded automatically. They do not apply to closed-form updates, which are clamped to each fixed effect's own declared natural-scale bounds instead (for a `RealLiePSDMatrix`, the eigenvalues are clipped to their bounds; with pinned eigenvalues, or different bounds within a block, the matrix is updated numerically); a warning is emitted when a finite `lb`/`ub` entry targets such a parameter, and `builtin_stats = :none` enforces it. A vector mean with declared bounds and a non-diagonal covariance is updated numerically, together with the covariance.

## Closed-Form M-step

For an exponential-family block the Monte Carlo Q-function is maximized analytically, so the M-step for that block does not need an optimizer at all. `builtin_stats = :auto` (the default) detects those blocks and updates them from the sufficient statistics of the current E-step draws, using the same routing rules as [`SAEM`](@ref):

| Keyword | Default | Meaning |
| --- | --- | --- |
| `builtin_stats` | `:auto` | `:auto` infers the eligible blocks from the model, `:closed_form` (alias `:gaussian_re`) uses the maps below without inference, `:none` optimizes everything numerically. |
| `resid_var_param` | `:σ` | Fixed effect holding the residual standard deviation, or a NamedTuple of outcome column to parameter name. |
| `re_cov_params` | `NamedTuple()` | Random-effect name to covariance parameter. |
| `re_mean_params` | `NamedTuple()` | Random-effect name to mean parameter. |

Eligible blocks are Gaussian/log-normal random-effect means and covariances, `Exponential` random-effect scales, the residual scale of `Normal`/`LogNormal`/`Exponential`/`Bernoulli`/`Poisson` outcomes, and supported HMM emissions. A scalar `Normal`/`LogNormal` mean written as `β + offset`, where `β` is a fixed effect and the offset carries none (for example `CL_mean + 0.75 * log(wt / 70)`), is also eligible: the per-level offset is subtracted before the moments are formed, so the covariance update centers on the structured mean. See [Which Models Have Closed-Form M-step Updates?](saem-advanced.md#Which-Models-Have-Closed-Form-M-step-Updates?) for the full list.

Routing is hybrid. Eligible parameters are updated in closed form and held fixed for the iteration, everything else is optimized numerically exactly as before, and the numerical problem is skipped entirely when nothing is left. Two situations disable the path automatically, each with an info message: an [`MCEM_IS`](@ref) E-step (its draws are weighted while the statistics are not) and an `extra_objective` (the M-step is then not separable).

Unlike SAEM, MCEM applies no stochastic-approximation smoothing: the statistics are a plain Monte Carlo average over the current iteration's draws, which is the exact conditional Q-maximizer for that block. A covariance matrix gets at most 1e-6 of each variance added to its diagonal (a singular one a small constant), which keeps it positive definite. Because the closed-form update carries none of the optimizer's own tolerance or jitter, a fit with `builtin_stats = :auto` follows a different iterate path than the same fit with `:none` and generally stops at a different iteration. Pass `builtin_stats = :none` to reproduce the pre-0.2.10 numerical M-step exactly.

The routing is logged once at startup and recorded in the result:

```julia
res = fit_model(dm, MCEM())
NoLimits.get_closed_form_mstep_used(get_result(res))   # true when a block was updated in closed form
notes = get_notes(get_result(res))
notes.closed_form_targets    # parameters updated from sufficient statistics
notes.numeric_targets        # parameters left to the optimizer; () means it never ran
notes.closed_form_mstep_mode # :closed_form_only, :hybrid or :numeric_only
notes.builtin_stats_closed_form_eligibility.reasons   # why a block was rejected
```

## Diagnostics

The `notes` field of the fit result contains iteration-level diagnostics:

```julia
diag = get_notes(res).diagnostics
diag.Q_hist    # Vector{Float64} - Q-function value per iteration
diag.ess_hist  # Vector{Float64} - effective sample size per iteration, mean over the batches
               #   IS iterations: ESS = 1/Σwₘ² ∈ [1, n_samples]
               #   MCMC iterations: NaN
```

The ESS is a per-iteration summary of proposal quality. Values close to `n_samples` indicate that the proposal closely approximates the posterior; low values indicate weight degeneracy (proposal too wide or misaligned). The mean over the batches does not show a single batch whose draws have collapsed, for example an individual in the tail of the `:prior` proposal, although such a batch can move the estimates. The fit therefore warns and names the individuals when the ESS of a batch is below 10 in the last E-step (with at least 100 draws).

```julia
using CairoMakie, AlgebraOfGraphics
lines(diag.Q_hist;   axis = (; xlabel = "iteration", ylabel = "Q"))
lines(diag.ess_hist; axis = (; xlabel = "iteration", ylabel = "ESS"))
```

## Backward Compatibility

The legacy MCMC-only keyword interface is fully preserved. Existing code that does not use `e_step` continues to work:

```julia
# Old API - still works
method = NoLimits.MCEM(
    sampler         = Turing.MH(),
    sample_schedule = 50,
    turing_kwargs   = (n_adapt=0, progress=false),
    maxiters        = 20,
)
```

When `sampler` or `turing_kwargs` are passed without an explicit `e_step`, they are forwarded to an internally constructed `MCEM_MCMC`.

## Fit Keywords

```julia
res = fit_model(
    dm,
    method;
    constants=(a=0.2,),
    constants_re=(; eta=(; A=0.0,)),
    penalty=NamedTuple(),
    ode_args=(),
    ode_kwargs=NamedTuple(),
    serialization=EnsembleSerial(),
    rng=Xoshiro(42),
    theta_0_untransformed=nothing,
    store_eb_modes=true,
)
```

The `constants_re` argument allows specific random-effect levels to be fixed at known values while the remaining levels are estimated.

## Optimization.jl Interface (M-step and EB)

MCEM uses [Optimization.jl](https://docs.sciml.ai/Optimization/stable/) in two places:

1. The M-step optimization over fixed effects at each iteration.
2. The EB mode optimization (final or recomputed EB modes) through the `ebe_*` configuration.

Tested M-step optimizers include:

- `OptimizationOptimJL.LBFGS(...)` (default)
- `OptimizationOptimisers.Adam(...)`
- `OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited()`

When using derivative-free optimizers such as those from `OptimizationBBO`, finite bounds must be supplied:

```julia
using OptimizationBBO

lb, ub = default_bounds_from_start(dm; margin=1.0)

method_bbo = NoLimits.MCEM(;
    optimizer=OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(),
    optim_kwargs=(iterations=20,),
    e_step=NoLimits.MCEM_IS(n_samples=100, proposal=:gaussian),
    maxiters=5,
    lb=lb,
    ub=ub,
)
```

## Accessing Results

After fitting, results are accessed through the standard accessor interface.

```julia
theta_u = NoLimits.get_params(res; scale=:untransformed)
obj     = get_objective(res)
ok      = get_converged(res)

re_df   = get_random_effects(res)
```

## Observed Information

With `louis = :deferred` (the default), `:posterior` or `:online` the fit provides the observed Fisher information of the free fixed effects, estimated with Louis' identity [louis1982finding](@cite), and `compute_uq(res; method = :wald)` uses it in place of the FOCEI or Laplace marginal Hessian. The information is formed per batch, `I = Σ_b (-E_b[∇²ℓ_b] - Var_b[∇ℓ_b])`, with the same weighted sandwich as for [SAEM](saem.md) when `likelihood_weights` are set.

- `:online` uses the draws of the final E-step. They target the posterior at the previous iterate, so self-normalized importance weights move them to the estimate; `MCEM_IS` draws keep their importance weights in both the mean and the covariance. With the default 25 draws per batch the information is noisy when the random effects are strongly shrunk (in a linear Gaussian test model the standard error of the intercept varied by up to about 30% between seeds).
- `:posterior` draws `louis_draws` (500 by default) fresh samples per batch at the estimate, continuing copies of the final chains in one call of the E-step sampler per batch, with forked per-batch random-number generators.
- `:deferred` (the default) takes the draws of `:posterior` at the first `compute_uq(res; method = :wald)` that uses the information instead of in the fit, from copies of the fit's final chains (or proposals) and random-number generators, so the information is bitwise that of `:posterior`. The result is cached in the fit; until then `get_notes(res).louis.status` is `:deferred`. A fit with `store_data_model = false` needs `compute_uq(res; dm)` with the fitted data, and `save_fit` does not keep the deferred state.
- `false` stores nothing; Wald UQ uses the marginal Hessian.

The estimate subtracts the posterior variance of the score from the complete-data information. When the random effects are strongly shrunk, the two are close and the difference carries relative Monte Carlo error; increase `louis_draws` if repeated fits give visibly different standard errors. The typical case is the standard deviation of a random effect with few levels, for example a site effect with 6 levels in a nested design, where the standard error can be off by 20 to 50 % at the default 500 draws.

The Monte Carlo error of the Louis standard errors is estimated from the same draws by batch means. The draws of every batch are split into 10 consecutive segments; segment `j` alone gives an information matrix `A_j`, and `A` is approximately the mean of the `A_j`. With `V = A⁻¹` and `v_k` its `k`-th column, a change `dA` changes `V_kk` by `-v_kᵀ dA v_k` to first order, so the Monte Carlo variance of `V_kk` is estimated as the sample variance of `v_kᵀ A_j v_k` over the segments divided by 10, and the Monte Carlo standard deviation of `SE_k = sqrt(V_kk)` as `sd(V_kk) / (2 SE_k)`. Segments of consecutive draws also take the autocorrelation of MCEM/SAEM chains into account when a segment is long compared with the autocorrelation time. `get_notes(res).louis` stores the segment matrices `A_segments`, the Monte Carlo standard deviations `se_mc` of the standard errors of the Wald coordinates `coords` (transformed scale) and the relative errors `se_mc_rel = se_mc ./ SE`, which also hold for the natural-scale standard errors of the delta method. `compute_uq` recomputes the relative errors for the matrix it inverts (with the Hessian of `penalty` and `extra_objective` added) and reports them as `louis_se_mc_rel` in the diagnostics. When one exceeds 10 %, `compute_uq` warns and uses the FOCEI/Laplace marginal Hessian instead, as for an indefinite matrix; if that Hessian is not positive definite or numerically singular at the estimate, it keeps the Louis information and warns. Refit with a larger `louis_draws` to keep the Louis information. The estimate is computed from the same draws as the standard errors: when the draws miss the tails of the posterior, both are too small, typically for the standard deviation of a random effect with few levels.

When all relative errors are at most 10 %, the fit therefore compares each standard error with an estimated relative error above 5 % with the Laplace approximation of the marginal likelihood. With `d_k = v_k / sqrt(V_kk)` and `H` the Hessian of the negative Laplace log-likelihood (plus `penalty` and `extra_objective`), `q_k = d_kᵀ H d_k` is computed from a second difference of the objective along `d_k`, which takes `1 + 2n` objective evaluations for `n` such standard errors. For an ODE model these evaluations use solver tolerances of at most `1e-8`. `q_k = 1` when the Louis information agrees with `H` along `d_k`. The values are stored in `get_notes(res).louis.curvature`; when `sqrt(q_k)` differs from 1 by more than 15 %, `compute_uq` warns and proceeds as for a Monte Carlo error above 10 %. The comparison is as accurate as the Laplace approximation, so it can miss an error, for example with few binary observations per subject, and standard errors with an estimated error below 5 % are not compared. It is skipped when the Laplace approximation is inaccurate at the kink of a `Distributions.Laplace` random effect, for example for three or more individuals nested in a site (see [Modes at the Kink of a Laplace Random Effect](laplace.md#Modes-at-the-Kink-of-a-Laplace-Random-Effect)). It is not made for fits with `likelihood_weights`, and not used when `compute_uq` is called with another `penalty` than the fit.

`se_mc` and `se_mc_rel` refer to the standard errors of `A⁻¹` (`vcov = :hessian`); the Monte Carlo error of the sandwich meat is not included. They are `nothing` when no estimate is available: with fewer than 10 draws in a batch, or when `A` alone is not positive definite (a fit with `penalty` or `extra_objective`; `compute_uq` then still reports the error for the matrix it inverts).

The estimates are bitwise identical for every value of `louis`. If the estimated information, with the Hessian of the fit's `penalty` and `extra_objective` terms added, is not positive definite or its condition number after scaling to unit diagonal exceeds 10¹², for example when an estimated random-effect standard deviation is close to zero, it is not used: `compute_uq` warns and falls back to the marginal Hessian.

## Likelihood Weights

With `DataModel(...; likelihood_weights = :v)` the E-step draws, the importance weights of `MCEM_IS` and the final empirical Bayes modes ignore the weights; each individual's conditional log-likelihood in the Q-function and the closed-form outcome statistics are multiplied by its weight. This is a weighted complete-data EM, which differs from the weighted marginal likelihood that `Laplace`, `FOCEI` and `GHQuadrature` maximize (see [Conditional-Likelihood Weights](../data-model-construction.md#Conditional-Likelihood-Weights)).

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [SAEM](saem.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
