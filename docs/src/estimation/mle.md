# MLE

Maximum likelihood estimation (MLE) is the standard frequentist approach to parameter estimation. It finds the fixed-effect values that make the observed data most probable under the assumed model. In NoLimits.jl, MLE supports nonlinear models, ODE-based dynamics, and non-Gaussian outcome distributions, provided that the model contains only fixed effects (no random effects).

## Applicability

- Applicable only to models without random effects.
- The model must declare at least one fixed effect.
- At least one fixed effect must remain free (i.e., not all parameters may be held constant via `constants`).

If the model includes random effects, `MLE` will raise an error. Use a mixed-effects method such as `Laplace`, `SAEM`, or `MCEM` instead.

## Basic Usage

The following example defines a simple nonlinear model with an exponential mean function and fits it to a small dataset.

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @covariates begin
        t = Covariate()
        z = Covariate()
    end

    @fixedEffects begin
        a = RealNumber(0.1)
        b = RealNumber(0.2)
        sigma = RealNumber(0.5, scale=:log)
    end

    @formulas begin
        mu = exp(a + b * z)
        y ~ Exponential(mu * sigma)
    end
end

df = DataFrame(
    ID = [1, 1, 2, 2],
    t = [0.0, 1.0, 0.0, 1.0],
    z = [0.0, 0.5, 1.0, 1.5],
    y = [1.0, 1.1, 1.3, 1.7],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)
res = fit_model(dm, NoLimits.MLE())
```

## Constructor Options

The `MLE` constructor exposes options for the optimizer, automatic differentiation backend, and optional parameter bounds.

```julia
using NoLimits
using Optimization
using OptimizationOptimJL
using LineSearches

method = NoLimits.MLE(;
    optimizer=OptimizationOptimJL.LBFGS(m=20, linesearch=LineSearches.BackTracking(maxstep=1.0)),
    optim_kwargs=NamedTuple(),
    adtype=Optimization.AutoForwardDiff(),
    lb=nothing,
    ub=nothing,
    ignore_model_bounds=false,
    precondition=true,
)
```

## Option Groups

| Group | Keywords | Description |
| --- | --- | --- |
| Optimization | `optimizer`, `optim_kwargs`, `adtype` | Controls fixed-effect objective optimization via [Optimization.jl](https://docs.sciml.ai/Optimization/stable/). |
| Bounds | `lb`, `ub`, `ignore_model_bounds` | Optional transformed-scale bounds for free fixed effects; `ignore_model_bounds` disables model-declared bounds. |
| Preconditioning | `precondition` | With `true` (default) the optimizer works on the scaled offset `z` with `θ_transformed = θ0 + s .* z`, where `s` is 1 for log/logit coordinates and for `:identity` parameters that the model exponentiates, and `max(abs(θ0), 1)` for other `:identity` coordinates; `false` optimizes the transformed vector directly. |

With finite bounds (declared in the model or passed as `lb`/`ub`), Optimization.jl wraps an Optim.jl optimizer such as `LBFGS` in `Optim.Fminbox`. The `maxiters` entry of `optim_kwargs` then limits the outer barrier rounds of Fminbox, not the inner iterations: `maxiters = 2` allows two barrier rounds of many inner iterations (`local_maxiters` limits the iterations of a round). `reltol` and `abstol` act on the inner run of each round, not on the rounds. The same holds for `Laplace`, `FOCEI`, `GHQuadrature` and `Pooled`.

`ignore_model_bounds` defaults to `false`. Setting it to `true` disables the parameter bounds declared in the model during optimization. This keyword also applies to [`MAP`](#MAP-Estimation), which shares the `MLE` constructor options.

Mini-batching over individuals (each individual is one batch) is a wrapper around the method: `fit_model(dm, MiniBatch(MLE(); schedule = 5))` uses 5 random individuals per optimizer iteration. It also applies to `MAP`, whose log-prior is never scaled. See [Mini-batching](minibatch.md).

## Optimization.jl Interface

`MLE` delegates numerical optimization to the SciML [Optimization.jl](https://docs.sciml.ai/Optimization/stable/) ecosystem. Any optimizer compatible with that interface can, in principle, be used. The following have been tested:

- `OptimizationOptimJL.LBFGS` (default)
- `Optim.BFGS`
- `Optim.NelderMead`
- `OptimizationOptimisers.Adam`
- `OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited()`

## Bounds and BlackBoxOptim

User-supplied bounds (`lb`, `ub`) operate on the transformed scale of the free parameters. Bound entries for parameters held fixed via `constants` are ignored automatically.

Derivative-free optimizers from BlackBoxOptim require finite lower and upper bounds for every free parameter. The convenience function `default_bounds_from_start(dm; margin=1.0)` constructs default box bounds on the transformed scale, centered on the initial values.

## Objective and Penalty

The `MLE` objective is the negative log-likelihood of the data given the model parameters. An optional L2-style penalty can be added through the `penalty` keyword of `fit_model`. The penalty is applied parameter-wise and supports both scalar and vector parameter blocks.

## Fit Keywords

The following keyword arguments are accepted by `fit_model(dm, NoLimits.MLE(...); ...)`:

- `constants` - named tuple of fixed-effect values to hold constant during optimization.
- `penalty` - named tuple of per-parameter penalty weights (L2, on the natural scale).
- `extra_objective` - function `θu -> Real` of the natural-scale parameters, added as a cost to the negative log-likelihood (default `nothing`).
- `ode_args`, `ode_kwargs` - extra positional arguments (passed after the algorithm, as in `solve(prob, alg, ode_args...)`) and keyword arguments forwarded to the ODE solver. The solver itself is chosen with `set_solver_config`. A model solved fully in closed form (linear ODE fast path) ignores both.
- `serialization` - ensemble algorithm controlling parallelism (e.g., `EnsembleThreads()`).
- `rng` - random number generator, used where stochastic initialization is needed.
- `theta_0_untransformed` - custom starting values on the natural (untransformed) scale.
- `store_data_model` - whether to store the `DataModel` in the result (default: `true`).
- `precision` - `Float64` (default) or `Float32`; see [Float32 precision](#Float32-precision).
- `float32_polish` - with `precision = Float32`, continue the fit in Float64 from the Float32 estimate when the Float32 phase stopped on a zero step (default: `true`); see [Float64 polish](#Float64-polish).

The keyword `constants_re` does not apply to `MLE`, as this method does not involve random effects.

## Float32 precision

For models whose free parameters are mostly network weights, `precision = Float32` evaluates the conditional likelihood in single precision:

```julia
res = fit_model(dm, NoLimits.MLE(); precision=Float32)
```

`MLE` and `MAP` support it for models without random effects, and [`Pooled`](pooled.md), `PooledMap`, `VEM`, `SAEM`, `MCEM`, `SAEMMAP` and `MCEMMAP` for models with random effects. The model must not have a `@DifferentialEquation` block, and its parameter blocks must be `RealNumber`, `RealVector`, `RealPSDMatrix`, `RealDiagonalMatrix`, `NNParameters` (Lux, SimpleChains or `FFNNParameters`), `SoftTreeParameters` or `SplineParameters`. `Laplace`, `FOCEI` and `GHQuadrature` stay in Float64 by design: their inner mode solves and log-determinants need it. They, `MCMC` and the other estimators, a differential equation, `DataModel` weights, dynamic covariates and other parameter blocks raise an `ArgumentError`, as do `pooled_init`, [`MiniBatch`](minibatch.md) and, outside `MLE`/`MAP`, `adtype = AutoFiniteDiff()`.

When the fit starts, `fit_model` builds a Float32 copy of the fixed effects (values and network weights) and of the data (observations, array outcome cells, covariates and the time column); the `DataModel` passed in is not changed. A constant in `@formulas` that would still evaluate in Float64 raises an error when the fit starts, for example `Normal(μ, 0.1)`, which is written `Normal(μ, 0.1f0)` instead. For `MLE`, `MAP`, `Pooled` and `PooledMap`, unless `optim_kwargs` sets `g_abstol`, the gradient tolerance of Optim.jl optimizers in the Float32 phase is `sqrt(eps(Float32))` instead of `1e-8`. What else runs in Float32 depends on the method and its `adtype`:

- `MLE` and `MAP` under ForwardDiff (the default): the whole fit runs on the Float32 copy. The optimizer iterate, bounds, priors, `constants`, `penalty` and the ForwardDiff duals are Float32, which halves the memory of the gradient. Priors must convert to Float32 (univariate families, vectors or products of them, `MvNormal`); other priors raise an `ArgumentError`. [`get_raw`](@ref) returns the Float32 optimizer state, or the Float64 state of the polish when it ran.
- `MLE` and `MAP` under `AutoEnzyme()`, and the methods for models with random effects: the precision is mixed. For `Pooled` and `PooledMap` only the optimization runs on the Float32 copy; the automatic freezing of parameters is decided in Float64, so it is the same as in a Float64 fit. Each evaluation of the likelihood casts the current parameters, random effects and their ForwardDiff duals to Float32 (`Dual{T, Float32, N}`), evaluates the networks and the observation densities on the Float32 copy, and returns each individual's log-likelihood in Float64. The optimizer state, the sum over individuals, priors, `penalty`, `extra_objective`, the random-effect distributions and draws, and all linear algebra (Cholesky factors, log-determinants, M-step curvature, the SAEM sample store) stay Float64. Random-effect distributions such as `Normal(0.0, ω)` need no change. With ForwardDiff this path seeds Float64 duals of all parameters, so it saves memory only where the network evaluation is large compared with the number of parameters; Enzyme gradients keep the Float32 saving.

The result holds parameters and the objective in Float64 and refers to the `DataModel` passed in, so summaries, uncertainty quantification, predictions and plots work as for a Float64 fit and run in Float64.

### Float64 polish

Float32 resolves the objective to about 7 significant digits. Near an optimum of a slowly converging network fit the line search of L-BFGS then finds no decrease that the Float32 objective can resolve, and the optimizer stops with no change in the parameters or the objective although the gradient test is not met. Tighter tolerances do not change this. For `MLE`, `MAP`, `Pooled` and `PooledMap` the fit then continues in Float64 from the Float32 estimate (`float32_polish = true`, the default). The polish runs only after such a zero-step stop; a Float32 phase that converged or stopped on `maxiters` is returned as it is. [`get_notes`](@ref) reports the `float32_phase` (`iterations`, `time`, `objective`, `zero_step`) and the `float64_polish` (`ran`, `reason`, `iterations`, `time`); `reason` is `:zero_step` when the polish ran, `:no_zero_step` when the Float32 phase did not stop on a zero step, and `:disabled` when it did but `float32_polish = false`. [`get_iterations`](@ref) returns the sum of both phases. The polish uses the method's `optim_kwargs`, so `maxiters` applies to each phase. With `float32_polish = false` the Float32 estimate is returned, with a warning when it stopped on a zero step. The same continuation by hand:

```julia
res32 = fit_model(dm, NoLimits.MLE(); precision=Float32, float32_polish=false)
res = fit_model(dm, NoLimits.MLE(); theta_0_untransformed=get_params(res32; scale=:untransformed))
```

`VEM`, `SAEM` and `MCEM` have no polish phase: their Monte Carlo error is far above the Float32 resolution of the likelihood.

## ODE Example

Models that include ordinary differential equations are handled transparently - no special configuration is needed beyond specifying the ODE system. The example below fits a scalar ODE with a quadratic nonlinearity.

```julia
using NoLimits
using DataFrames
using Distributions

model_ode = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2)
        sigma = RealNumber(0.3, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @DifferentialEquation begin
        D(x1) ~ -a * x1^2
    end

    @initialDE begin
        x1 = 1.0
    end

    @formulas begin
        y ~ Erlang(3, log1p(x1(t)^2) + sigma)
    end
end

df_ode = DataFrame(
    ID = [1, 1],
    t = [0.0, 1.0],
    y = [1.0, 1.05],
)

model_saveat = set_solver_config(model_ode; saveat_mode=:saveat)
dm_ode = DataModel(model_saveat, df_ode; primary_id=:ID, time_col=:t)
res_ode = fit_model(dm_ode, NoLimits.MLE())
```

## Non-Gaussian Outcome Example

NoLimits.jl supports any outcome distribution from `Distributions.jl` whose `logpdf` is differentiable with the chosen AD backend. The default backend is `Optimization.AutoForwardDiff()`. For models with many free parameters, such as large networks, reverse mode with Enzyme is described in [Automatic differentiation for large networks](../model-building/universal-function-approximators.md#Automatic-differentiation-for-large-networks).

The known exception is the Rmath-backed family, `NoncentralT`, `NoncentralF`, `NoncentralChisq`, `NoncentralBeta` and `StudentizedRange`. Their `logpdf` calls the Rmath C library, which cannot accept dual numbers, so they only work when none of their parameters is estimated. `fit_model` detects this before optimizing and raises an `ArgumentError` naming the workaround: pick a non-ForwardDiff backend,

```julia
fit_model(dm, MLE(; adtype = Optimization.AutoFiniteDiff()))
```

or use a differentiable distribution.

The following example uses a Poisson likelihood for count data.

```julia
using NoLimits
using DataFrames
using Distributions

model_pois = @Model begin
    @covariates begin
        t = Covariate()
        z = Covariate()
    end

    @fixedEffects begin
        a = RealNumber(0.1)
        b = RealNumber(0.2)
    end

    @formulas begin
        lambda = exp(a + b * z)
        y ~ Poisson(lambda)
    end
end

df_pois = DataFrame(
    ID = [1, 1, 2, 2],
    t = [0.0, 1.0, 0.0, 1.0],
    z = [0.0, 0.5, 1.0, 1.5],
    y = [1, 1, 2, 3],
)

dm_pois = DataModel(model_pois, df_pois; primary_id=:ID, time_col=:t)
res_pois = fit_model(dm_pois, NoLimits.MLE())
```

## HMM Example (Fixed-Effects-Only)

Hidden Markov models (HMMs) with discrete states and discrete time steps can also be estimated via `MLE`. The dedicated parameter types `ProbabilityVector` and `DiscreteTransitionMatrix` handle all simplex and row-stochastic constraints automatically, with full AD support through the logistic stick-breaking parameterization.

```julia
using NoLimits
using DataFrames
using Distributions

model_hmm = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        pi0 = ProbabilityVector([0.6, 0.4])
        P   = DiscreteTransitionMatrix([0.9 0.1; 0.2 0.8])
        p1  = RealNumber(0.2, scale=:logit)
        p2  = RealNumber(0.8, scale=:logit)
    end

    @formulas begin
        y ~ DiscreteTimeDiscreteStatesHMM(
            P,
            (Bernoulli(p1), Bernoulli(p2)),
            Categorical(pi0),
        )
    end
end

df_hmm = DataFrame(
    ID = [1, 1, 1, 2, 2, 2],
    t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    y = [0, 1, 1, 1, 0, 1],
)

dm_hmm = DataModel(model_hmm, df_hmm; primary_id=:ID, time_col=:t)
res_hmm = fit_model(dm_hmm, NoLimits.MLE(optim_kwargs=(iterations=5,)))
```

## MAP Estimation

Maximum a posteriori (`MAP`) estimation extends `MLE` by incorporating prior information about the fixed effects into the objective. Where `MLE` minimizes the negative log-likelihood alone, `MAP` minimizes the negative log-likelihood plus the negative log-prior of the fixed effects. It is the natural choice for fixed-effects-only models when substantive domain knowledge is available as priors.

`MAP` shares every `MLE` constructor option and `fit_model` keyword; switching between the two requires changing only the method argument. It requires at least one fixed effect to carry a prior (a non-`Priorless` distribution); otherwise `fit_model` raises an error. A parameter with explicit finite `lower` and `upper` bounds but no `prior` gets an implicit `Uniform(lower, upper)` prior. When these implicit priors are the only ones, `MAP` runs with a warning and returns the `MLE` estimates, with the objective shifted by a constant. Priors are assigned per parameter with the `prior` keyword in [`@fixedEffects`](../model-building/fixed-effects.md). The support of a univariate prior on a scalar parameter acts as a bound, and so does the support of each univariate element prior of a `RealVector` (a vector of univariate distributions or a product distribution such as `product_distribution([Uniform(0.0, 1.0), Normal()])`): where it is tighter than the declared bounds (for example `prior = Uniform(0.0, 2.0)` without `lower`/`upper`), `MAP` adds it to the optimizer box, so a posterior mode on the edge of the prior support is found. Such fits run the box-constrained optimizer (Optim.jl optimizers inside `Optim.Fminbox`, where `maxiters` limits the outer barrier rounds and `reltol` and `abstol` act on the inner run of each round), also when the mode is interior; `Newton`-type optimizers are rejected as with declared bounds. With `ignore_model_bounds = true` the declared bounds are dropped, but the prior support stays in the box. This includes the `Uniform(lower, upper)` prior implied by declared bounds, so for such a parameter the flag leaves the box unchanged and `Newton`-type optimizers stay rejected. Under [`MiniBatch`](@ref) the prior is a global term and is applied once, unscaled, regardless of which individuals are selected.

```julia
using NoLimits
using DataFrames
using Distributions

model_map = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2, prior=Normal(0.0, 1.0))
        sigma = RealNumber(0.5, scale=:log, prior=LogNormal(0.0, 0.5))
    end

    @covariates begin
        t = Covariate()
    end

    @formulas begin
        y ~ Pareto(exp(a), sigma)
    end
end

df_map = DataFrame(
    ID = [1, 1, 2, 2],
    t = [0.0, 1.0, 0.0, 1.0],
    y = [1.0, 1.1, 0.9, 1.0],
)

dm_map = DataModel(model_map, df_map; primary_id=:ID, time_col=:t)
res_map = fit_model(dm_map, NoLimits.MAP(; optim_kwargs=(maxiters=80,)))
```

Because the two methods share the same interface, the same data model can be fit both ways to assess how the prior influences the estimates:

```julia
res_mle = fit_model(dm_map, NoLimits.MLE())
res_map = fit_model(dm_map, NoLimits.MAP())
```

The prior regularization can improve estimation stability when data are sparse or when certain parameters are weakly identified by the likelihood alone.

## Accessing Results

After fitting, use the standard accessor functions to retrieve parameter estimates, the final objective value, convergence status, and diagnostics.

```julia
theta_u = get_params(res; scale=:untransformed)
theta_t = get_params(res; scale=:transformed)
obj = get_objective(res)
ok = get_converged(res)
diag = get_diagnostics(res)
```

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [Pooled / PooledMap](pooled.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
