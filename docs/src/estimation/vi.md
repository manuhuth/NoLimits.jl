# VI

Variational inference (VI) provides approximate Bayesian inference by optimizing a parameterized posterior family instead of drawing Markov chains. In NoLimits.jl, `VI` is integrated through Turing + AdvancedVI and supports **fixed-effects-only** models.

Compared with `MCMC`, VI is often faster and easier to scale, but it returns an approximation whose quality depends on the selected variational family.

!!! note "Turing is an optional dependency"
    NoLimits does not install or load Turing for you. Run `Pkg.add("Turing")` and
    `import Turing` alongside NoLimits; without it, `fit_model(dm, VI())` raises an error
    naming what to install. Use `import`, not `using`: `using Turing` collides with the
    NoLimits exports `Laplace`, `MAP`, `MLE`, `loglikelihood`, `logprior` and `predict`.
    See [Optional Dependencies](../installation.md#Optional-Dependencies).

!!! note "VI is fixed-effects only"
    VI is not supported for models with random effects. For full Bayesian inference on
    mixed-effects models use [`MCMC`](mcmc.md) instead, or [`BayesVEM`](bayesvem.md) for a
    fast variational approximation. For a worked fixed-effects VI
    example, see the [Fixed-Effects VI tutorial](../tutorials/fixed-effects-vi.md).

## Applicability

The following conditions must hold to use `VI`:

- The model must not have random effects.
- All free fixed effects must have priors.
- At least one fixed effect must remain free (not held constant).
- `penalty` is not supported.
- `DiscreteTransitionMatrix` and `ContinuousTransitionMatrix` parameters must be held in `constants`, unless their prior is a user-defined distribution on transition matrices.

`VI` samples on the natural (untransformed) parameter scale. As for [`MCMC`](mcmc.md#Applicability), declared bounds, including `eigenvalue_lower`/`eigenvalue_upper` of a `RealLiePSDMatrix` and `sd_lower`/`sd_upper` of a `RealSDCorrelationMatrix`, are not enforced; `VI` warns when the prior extends beyond them, and for every bound on an eigenvalue or standard deviation. `fix_sds` is not supported.

## Basic Usage (Fixed Effects)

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
        a = RealNumber(0.0, prior=Normal(0.0, 1.0))
        b = RealNumber(0.3, prior=Normal(0.0, 1.0))
        sigma = RealNumber(0.2, scale=:log, prior=LogNormal(-1.5, 0.3))
    end

    @formulas begin
        y ~ Normal(a + b * t, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y = [0.1, 0.45, -0.05, 0.22, 0.02, 0.32],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

res = fit_model(
    dm,
    NoLimits.VI(; turing_kwargs=(max_iter=300, family=:meanfield, progress=false)),
    rng=Random.Xoshiro(1),
)
```

## Constructor Options

```julia
using NoLimits

method = NoLimits.VI(; turing_kwargs=NamedTuple())
```

`turing_kwargs` are forwarded to `Turing.vi` after NoLimits consumes VI-specific control keys:

- `max_iter::Int` (default `1000`)
- `family::Symbol` (`:meanfield` or `:fullrank`, default `:meanfield`)
- `q_init` (optional variational family function `(rng, ldf; kwargs...) -> q`, e.g. `Turing.q_meanfield_gaussian`; a distribution is rejected)
- `adtype` (default `Turing.AutoForwardDiff()`)
- `progress` / `show_progress` (default `false`)
- `algorithm` (optional AdvancedVI algorithm)
- `convergence_window`, `convergence_rtol`, `convergence_atol`, `convergence_qtol` (NoLimits convergence rule)
- `callback` (optional, called after every iteration as in `AdvancedVI.optimize`; NoLimits wraps it to record the variational distribution)

The convergence flag is `true` when the optimization stops before `max_iter`, or when the run has at least ten times `convergence_window` iterations and two stationarity tests pass over the last `convergence_window` iterations (default `20`, at least `4`). Both tests split the window into two halves and compare the half means.

- ELBO: the difference of the half means must not exceed twice its Monte Carlo standard error plus `convergence_atol + convergence_rtol * |ELBO|` (defaults `1e-6` and `0`).
- Variational distribution: after each of the last `max(convergence_window, 4)` iterations NoLimits records the marginal mean and the marginal standard deviation of each coordinate of the variational distribution (for the default algorithm, of the averaged iterate, which is the distribution the fit returns). For each of these values, the difference of the half means must not exceed `convergence_qtol` (default `0.05`) times the marginal standard deviation of that coordinate, or twice its standard error if that is larger. Means and standard deviations are those of the variational distribution on the unconstrained scale on which VI runs (for example of `log σ` for a parameter whose prior has positive support). The tolerance is relative to the posterior standard deviations, so it does not depend on the units of the parameters. `convergence_qtol = Inf` turns this test off. It is skipped for a variational family that does not define `mean` and `var`.

The second test is needed because the ELBO changes little with the scale of the variational distribution: a run whose scale is still adapting can have a stationary ELBO trace. `get_diagnostics(res).notes.q_drift` is the largest difference of the half means in the second test, in units of the marginal standard deviations. Both tests check stationarity over the last window only. A drift that stays below the tolerance within one window can pass, so the flag does not certify that the variational distribution is at its optimum, and a share of stationary runs is flagged `false`. NoLimits does not stop the optimization on this rule.

A key that is not one of the keys above but is within two edits of one (for example `max_iters`) raises a warning, since `Turing.vi` ignores unknown keywords.

## Fit Keywords

`fit_model(dm, NoLimits.VI(...); ...)` supports:

- `constants` for fixed effects
- `ode_args`, `ode_kwargs`
- `serialization`
- `rng`
- `theta_0_untransformed` (centres the default variational family on this start; ignored, with only a debug message, when `turing_kwargs` provides `q_init`, so a `Multistart` over `VI` with a custom `q_init` starts every run from the same `q_init`)
- `store_data_model`

Not supported:

- `penalty`
- `constants_re` (VI is fixed-effects only)

## Accessing VI Outputs

`VI` does not return an MCMC chain. Use VI-specific accessors instead:

```julia
objective = get_objective(res)                    # final ELBO
converged = get_converged(res)                    # NoLimits convergence flag
trace = get_vi_trace(res)                         # per-iteration trace entries
state = get_vi_state(res)                         # final optimizer state
posterior = get_variational_posterior(res)        # variational posterior object

draws = sample_posterior(
    res;
    n_draws=200,
    rng=Random.Xoshiro(3),
    return_names=true,
)
```

You can inspect compact summaries with:

```julia
fit_summary = NoLimits.summarize(res)
fit_summary
```

## Uncertainty Quantification with VI

For VI fits, use `compute_uq(...; method=:chain)` to build intervals from posterior samples drawn from the variational posterior:

```julia
uq = compute_uq(
    res;
    method=:chain,
    level=0.95,
    mcmc_draws=150,
    rng=Random.Xoshiro(4),
)
```

`mcmc_warmup` is ignored for VI because there is no chain adaptation phase.

## Multistart with VI

`VI` is fully compatible with `Multistart`. Use it when the ELBO landscape may be multimodal or when sensitivity to initialization is a concern:

```julia
using NoLimits
using Random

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
objective = get_objective(res_ms)   # final ELBO of the best run
```

The screening phase evaluates the observation log-likelihood of each candidate (VI models have no random effects) before running any VI optimization. The best run is selected by the final ELBO value (`get_objective`). See the [Multistart](multistart.md) page for full details on the two-phase workflow and logging.

## Practical Notes

- A structured `RealLiePSDMatrix` (`blocks` or `fix_eigenvalues`) is approximated on its free coordinates, with its matrix prior restricted to the structured matrices, as for `MCMC`; see [Structured `RealLiePSDMatrix` blocks](mcmc.md#Structured-Lie-Covariance-Blocks). Its draws are named `name[1]`, ..., `name[d]`, and the ELBO omits the normalizing constant of the restricted prior. The rotation coefficient of a 2x2 block is restricted to an interval of length ``\pi`` (the variational family acts on its logit-linked value); a block of 3 or more dimensions with a free rotation is not supported and raises an error (use `MCMC`). `get_params` is the mean of the matrices over posterior draws.
- Start with `family=:meanfield` for speed, then compare with `:fullrank` when posterior correlations are expected.
- Check `get_vi_trace(res)` and downstream predictive diagnostics (`plot_fits`, residual plots, VPC) to assess approximation quality.
- For highly multimodal or strongly non-Gaussian posteriors, `MCMC` remains the more faithful Bayesian baseline.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [MLE / MAP](mle.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
