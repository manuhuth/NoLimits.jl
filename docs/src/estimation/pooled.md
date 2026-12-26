# Pooled / PooledMap

Pooled estimation is the simplest way to fit a model that contains random effects: instead
of integrating the random effects out, each individual's random-effect vector is replaced
by a single **plug-in value** drawn from its random-effect distribution, and the data
log-likelihood alone is optimized over the free fixed effects. It is fast, requires no
inner optimization or sampling, and is most useful as a quick exploratory fit, a sanity
check, or a warm start for a full mixed-effects method. It is the naive-pooled member of
the nonlinear mixed-effects toolbox surveyed by [davidian2003nonlinear](@citet).

## The Plug-In Objective

For each individual ``i`` the random effects are fixed at the plug-in value of their
distribution ``p_\eta(\cdot \mid \theta)``:

```math
\tilde\eta_i(\theta) = \mathbb{E}[\eta_i \mid \theta],
```

the distributional **mean** (falling back to the **median** when the mean is undefined,
and to a fixed-draw **Monte-Carlo mean** for normalizing-flow random effects). The mean of
`LogitNormal` and `MvLogitNormal` has no closed form. A scalar `LogitNormal(μ, ω)` random
effect uses the median, `logistic(μ)`, which does not depend on `ω` and differs from the mean
that `predict(re_mode = :population)` and `fit_cv` use for other methods. An `MvLogitNormal`
random effect has no median and uses the mean from a fixed Gauss-Hermite rule, the same value
as `predict(re_mode = :population)`. Bounds of a
truncation that truncate nothing (`±Inf`, absent, or outside the support) are dropped
before the plug-in is evaluated, and a `Normal` truncated on one side uses the closed-form
truncated mean, so `truncated(Normal(μ, ω), 0.0, Inf)` and `truncated(Normal(μ, ω); lower = 0.0)`
both use the mean. If the Jacobian of the plug-in with respect to the parameters is not
finite (for example the median of a truncated `Gamma`, whose quantile function does not
accept ForwardDiff numbers), the plug-in is demoted along this sequence and ends at the
**zero** plug-in, which keeps the distribution parameters at
their starting values. Each demotion, and a zero plug-in chosen at the start because neither
a finite mean nor a finite median exists, is reported by a warning and in `get_notes(res).plugin`. The
population parameters are then estimated by maximizing the data likelihood with the
plug-in substituted:

```math
\hat\theta = \arg\max_{\theta} \sum_{i=1}^{N} \log p_{y}\!\left(y_i \mid \tilde\eta_i(\theta), \theta\right).
```

The plug-in ``\tilde\eta_i(\theta)`` is a function of the fixed effects and is **recomputed
at every objective evaluation**. Consequently, any parameter that shifts the plug-in - for
example a population mean located *inside* the random-effect distribution - is estimated
normally. The random-effect prior itself is never evaluated.

## Automatic Freezing of Non-Contributing Parameters

Because the random effects are fixed at their mean, parameters that only control the
*spread* of the random-effect distribution carry no signal in the pooled objective.
NoLimits.jl detects and holds constant exactly those fixed effects with **no detectable
likelihood contribution**:

- **Dispersion-only** parameters whose plug-in sensitivity (the mean-Jacobian) is zero at
  the start and at jittered probe points, cross-checked against a spread measure
  (variance / IQR) and an end-to-end objective-invariance test.
- **Collinear** parameters whose plug-in effect is redundant given the remaining free
  parameters at every probe point (for example, only the ratio of a `Beta(α, β)` is
  identified from its mean). The parameter that changes the spread most per change of the
  plug-in is held, also with a prior or `penalty`: for `LogNormal(log(V), ω)` this is `ω`,
  and `V` is estimated.
- A random-effect parameter that parameters outside the random-effect distributions can
  compensate, for example the mean of a random effect next to an additive intercept, is
  **collinear** as well. Parameters with a prior (`PooledMap`; a flat `Uniform` does not count)
  or a `penalty` do not compensate: with a prior on the intercept the mean stays free. So does
  a mean with its own prior or `penalty`, or one that `extra_objective` tells from the others.
  This holds only for a parameter that shifts the random effect without changing its spread, or
  that scales a random effect which is always positive, as `V` in `LogNormal(log(V), ω)`. All
  others are held in these cases too: the `ω` of `V * k` with `k ~ LogNormal(0, ω)` is treated
  like that of `LogNormal(log(V), ω)`.

Limits of these rules:

- Some typical values change mean and spread in another way and are therefore held next to an
  intercept or factor even if that has a prior or ends on a bound, without a warning: `μ` of
  `Normal(μ, 0.3 * μ)`, `InverseGaussian(μ, λ)` or a truncated `Normal(μ, ω)`, the shape of a
  `Gamma`, and the parameters of a normalizing flow. Use `force_free` to estimate them.
- The units of outcomes, random effects and parameters do not matter, as long as one outcome
  column holds one quantity. If it holds two, told apart by an indicator covariate, whose values
  differ by a factor of about a million or more, a parameter of the smaller one can be held.
- In unusual parameterizations an `ω` can change the mean more than the spread. In
  `LogNormal(log(V) - ω^2, ω)` with a start value of `ω` above 0.83, `V` is held and `ω` is fitted to
  the mean, with a warning. Fix `ω` with `constants` to estimate `V`.

If a parameter that should compensate a held one ends on a bound, it can no longer do so. For a held
mean or typical value, or a held shape of `Beta(α, β)`, the fit then warns and names the held
parameter in `get_notes(res).postfit_violations`, and `refreeze_check = :refit` continues the fit with
that parameter free. There is no warning for

- the `ω` next to the `V` of `LogNormal(log(V), ω)`, the shape next to the scale of a `Weibull` and
  similar pairs: the held parameter is not fitted to the mean;
- the parameters named in the first limit above, and the `ω` of a truncated `Normal(μ, ω)` with
  `μ > 0`;
- a few exact start values, such as `Beta(0.4, 0.6)`, at which a shape changes only the mean.

The freeze classification - which parameters were held constant and why - is reported in
[`get_notes`](@ref):

```julia
res = fit_model(dm, NoLimits.Pooled())
get_notes(res)   # explains the auto-freeze decisions
```

!!! warning "Pooled estimation ignores between-subject variability"
    The dispersion/variance parameters of the random-effect distribution are not
    identifiable from the pooled objective and are held at their initial values. To
    estimate variance components, use a full mixed-effects method such as
    [Laplace](laplace.md), [FOCEI](focei.md), [SAEM](saem.md), or [MCEM](mcem.md).

## Basic Usage

In the model below, `base` is the population mean *inside* the random-effect distribution,
so it shifts the plug-in and is estimated; `omega` is the random-effect standard deviation
and is automatically frozen; `slope` and `sigma` enter the data likelihood directly and
are estimated.

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @fixedEffects begin
        base  = RealNumber(1.0)               # mean of the RE distribution -> estimated
        slope = RealNumber(0.2)
        sigma = RealNumber(0.3, scale=:log)
        omega = RealNumber(0.4, scale=:log)   # RE spread -> auto-frozen
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(base, omega); column=:ID)
    end

    @formulas begin
        mu = eta + slope * t
        y ~ Normal(mu, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :A, :B, :B, :B, :C, :C, :C],
    t  = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    y  = [1.0, 1.3, 1.5, 0.8, 1.0, 1.2, 1.2, 1.4, 1.7],
)

dm  = DataModel(model, df; primary_id=:ID, time_col=:t)
res = fit_model(dm, NoLimits.Pooled())

theta_u = get_params(res; scale=:untransformed)
get_notes(res)
```

## Constructor Options

```julia
using NoLimits
using Optimization
using OptimizationOptimJL
using LineSearches

method = NoLimits.Pooled(;
    optimizer=OptimizationOptimJL.LBFGS(linesearch=LineSearches.BackTracking(maxstep=1.0)),
    optim_kwargs=NamedTuple(),
    adtype=Optimization.AutoForwardDiff(),
    force_free=Symbol[],        # parameters to exempt from auto-freezing
    refreeze_check=:warn,       # :warn records violations; :refit unfreezes and continues
    identifiable_only=true,     # freeze plug-in-collinear parameters
    n_probes=3,                 # probe points for the sensitivity analysis
    mc_draws=256,               # base draws for the flow plug-in mean
    lb=nothing,
    ub=nothing,
    ignore_model_bounds=false,
    precondition=true,          # optimize a scaled offset from the start
)
```

| Keyword | Default | Description |
| --- | --- | --- |
| `optimizer`, `optim_kwargs`, `adtype` | `LBFGS`, `()`, `AutoForwardDiff()` | Optimization over the free fixed effects via [Optimization.jl](https://docs.sciml.ai/Optimization/stable/). |
| `force_free` | `Symbol[]` | Parameter names exempted from auto-freezing (kept free even if classified as non-contributing). |
| `refreeze_check` | `:warn` | Post-fit re-check of the held parameters at the optimum. `:warn` names violations in a warning and in the notes; `:refit` unfreezes violators and continues from the current optimum, with parameters on a bound back at their start value. |
| `identifiable_only` | `true` | Freeze plug-in-collinear parameters via pivoted redundancy elimination; `false` keeps all contributing parameters free. |
| `n_probes` | `3` | Number of probe points (start + jittered) for the transformed-scale sensitivity analysis. |
| `mc_draws` | `256` | Fixed base draws for the Monte-Carlo plug-in mean of normalizing-flow random effects. |
| `lb`, `ub`, `ignore_model_bounds` | `nothing`, `nothing`, `false` | Optional transformed-scale bounds for free fixed effects; `ignore_model_bounds` disables model-declared bounds. |
| `precondition` | `true` | Optimize the scaled offset `z` with `θ_transformed = θ0 + s .* z` instead of the transformed vector; `s` is 1 for log/logit coordinates and for `:identity` parameters that the model exponentiates (also as the mean of a random effect), and `max(abs(θ0), 1)` for other `:identity` coordinates. `false` optimizes the transformed vector directly. |

## MAP Regularization: `PooledMap`

[`PooledMap`](@ref) is identical to `Pooled` but adds the log-prior of the fixed effects to
the objective (a MAP estimate on the data likelihood with the random effects plugged in at
their distributional means). It requires a prior on at least one fixed effect. As for
[`MAP`](mle.md#MAP-Estimation), the finite support of a univariate prior on a scalar
parameter, and of each univariate element prior of a `RealVector`, is added to the optimizer
box (also with `ignore_model_bounds = true`), so such fits use the box-constrained optimizer;
when an estimate lies on an edge of the prior support, a warning names the parameter. Auto-frozen
parameters are held constant, and their priors contribute a constant offset to the reported
objective.

```julia
model_map = @Model begin
    @fixedEffects begin
        base  = RealNumber(1.0,             prior=Normal(1.0, 0.5))
        slope = RealNumber(0.2,             prior=Normal(0.0, 1.0))
        sigma = RealNumber(0.3, scale=:log, prior=LogNormal(log(0.3), 0.5))
        omega = RealNumber(0.4, scale=:log, prior=LogNormal(log(0.4), 0.5))
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(base, omega); column=:ID)
    end

    @formulas begin
        mu = eta + slope * t
        y ~ Normal(mu, sigma)
    end
end

dm_map  = DataModel(model_map, df; primary_id=:ID, time_col=:t)
res_map = fit_model(dm_map, NoLimits.PooledMap())
```

## Float32 precision

`fit_model(dm, NoLimits.Pooled(); precision=Float32)` (also `PooledMap`) evaluates the data
log-likelihood of the optimization in Float32, while the parameters, the plug-in values, the
priors and the freezing decisions stay Float64. As for `MLE`, a fit that stops on a zero step
at Float32 resolution is continued in Float64 (`float32_polish = true`); see
[Float32 precision](mle.md#Float32-precision) for the scope.

For a network with many weights use `adtype = AutoEnzyme()`. With 33,537 weights and 24
observations one Enzyme gradient of the pooled likelihood took 0.64 ms and allocated 5.6 MB in
Float64, and 0.40 ms and 3.3 MB in Float32. A ForwardDiff gradient took 6.1 s (5.6 GB) in Float64
and 9.3 s (7.7 GB) in Float32, because the Float64 duals of all weights are cast on every
evaluation.

## Use as a Warm Start

Because it is cheap, a quick pooled pre-fit is an effective way to initialize a full
mixed-effects estimation. Pass `pooled_init=true` to [`fit_model`](@ref) to run a short
`Pooled` (or `PooledMap`) fit first and start the requested method from its estimate:

```julia
res = fit_model(dm, NoLimits.Laplace(); pooled_init=true)
```

Inside [`Multistart`](multistart.md) the pre-fit runs once per starting point. Pass a
custom `Pooled`/`PooledMap` instance instead of `true` for full control of the pre-fit, and
use `fit_options_pooled_init` to override its keywords. The warm start requires random
effects and is not available when the fitted method is itself `Pooled`/`PooledMap`; a
failing pre-fit warns and falls back to the unmodified start. The pre-fit gives no warning about
held parameters that matter at its optimum, because the main fit estimates them.

The pre-fit is a local optimisation from the initial values, and the main fit continues from
its result without comparing it with the original start. In models with first-order
absorption (oral dosing), the absorption rate constant and the elimination rate constant
can be exchanged with a rescaled volume (flip-flop) and give nearly the same concentration
curve. Started from uninformative values (for example `ka = CL = V = 1`), the pre-fit can
end in the flip-flop mirror solution, and the main fit started there can remain in that
local optimum even when its marginal log-likelihood is clearly worse. For such models
compare the result with a fit without `pooled_init`, for example by
[`get_marginal_likelihood`](@ref).

## Uncertainty Quantification

Wald confidence intervals for the free (non-frozen) parameters are available through
[`compute_uq`](@ref); see [Uncertainty Quantification](../uncertainty-quantification/index.md).

With the default `vcov = :hessian` the covariance is the inverse Hessian of the plug-in
objective, which treats all observations as independent given the fixed effects. It does not
account for the variation between individuals, so these intervals are generally not valid
for the population parameters and are typically too narrow. `vcov = :sandwich` uses the
scores of the individuals and accounts for the correlation of the observations within an
individual. Both refer to the plug-in estimator, which for a model that is nonlinear in the
random effects is in general a biased estimator of the population parameters.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [Multistart](multistart.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
