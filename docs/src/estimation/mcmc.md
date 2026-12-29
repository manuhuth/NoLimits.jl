# MCMC

Markov chain Monte Carlo (MCMC) methods provide a principled approach to Bayesian inference by drawing samples from the posterior distribution of model parameters. Rather than returning a single point estimate, the `MCMC` method in NoLimits.jl produces a full set of posterior samples, enabling rich uncertainty characterization. This is particularly valuable when the posterior landscape is complex, multimodal, or when downstream analyses require propagating parameter uncertainty into predictions. NoLimits interfaces with [Turing.jl](https://turinglang.org/) for all MCMC sampling.

`MCMC` supports both:

- **Mixed-effects models** with random effects jointly sampled alongside fixed effects
- **Fixed-effects-only models** where only population-level parameters are inferred

!!! note "Turing is an optional dependency"
    NoLimits does not install or load Turing for you. Run `Pkg.add("Turing")` and
    `import Turing` alongside NoLimits; without it, `fit_model(dm, MCMC())` raises an
    error naming what to install. Use `import`, not `using`: `using Turing` collides with
    the NoLimits exports `Laplace`, `MAP`, `MLE`, `loglikelihood`, `logprior` and
    `predict`. See [Optional Dependencies](../installation.md#Optional-Dependencies).

## Applicability

The following conditions must hold to use `MCMC`:

- `Turing` must be installed and loaded.
- All free fixed effects must have prior distributions assigned.
- At least one parameter must be sampled: either a free fixed effect, or random effects in a mixed-effects model (even if all fixed effects are held constant via `constants`).
- Penalty terms are not supported; use `MAP` for penalized estimation instead.

Note that `MCMC` samples on the natural (untransformed) parameter scale. The parameter transforms used by optimization-based methods (such as `MLE` or `Laplace`) do not apply during sampling.

Declared bounds are not enforced either: `lower`/`upper` of a scalar or vector parameter, `eigenvalue_lower`/`eigenvalue_upper` of a `RealLiePSDMatrix`, and `sd_lower`/`sd_upper` of a `RealSDCorrelationMatrix`. Draws and posterior means can lie outside them wherever the prior has mass there, and `MCMC` warns in that case (for bounds on eigenvalues and standard deviations always). For scalars, use a prior restricted to the bounds, for example `truncated(prior, lower, upper)`. For the last two, choose a matrix prior with little mass outside them, or use a method that enforces them, such as `MAP`, `Laplace` or `FOCEI`. `fix_eigenvalues` and `blocks` are respected; `fix_sds` of a `RealSDCorrelationMatrix` is not supported and throws an `ArgumentError`.

A `ProbabilityVector` always sums to 1 and a `RealDiagonalMatrix` stays diagonal: a prior on a larger space, such as a vector of `Beta` priors or a `Wishart`, is restricted to these values. `DiscreteTransitionMatrix` and `ContinuousTransitionMatrix` parameters need `sampler = :bayesvem` (see below): Distributions.jl has no distribution on transition matrices, and Turing's samplers would treat all entries as free. With another sampler `MCMC` throws an `ArgumentError`, unless the matrix is held in `constants` or has a user-defined prior whose draws are transition matrices.

## Basic Usage (Mixed Effects, Nonlinear in Random Effects)

```julia
using NoLimits
using DataFrames
using Distributions
import Turing

model = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2, prior=Normal(0.0, 1.0))
        b = RealNumber(0.1, prior=Normal(0.0, 1.0))
        tau = RealNumber(0.4, scale=:log, prior=LogNormal(log(0.4), 0.5))
        sigma = RealNumber(0.3, scale=:log, prior=LogNormal(log(0.3), 0.5))
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, tau); column=:ID)
    end

    @formulas begin
        mu = exp(a + b * t + eta)   # nonlinear in random effects
        y ~ LogNormal(log(mu), sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y = [1.00, 1.26, 0.93, 1.12, 1.08, 1.37],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

res = fit_model(dm, NoLimits.MCMC())
```

## Default Sampler

`MCMC()` runs one chain of Turing's NUTS (the no-U-turn sampler), `NUTS(0.75)`, with 500 warm-up
iterations and 1000 kept draws. The chain starts at the initial values declared in `@fixedEffects` or at
`theta_0_untransformed`, for example the estimate of another fit, and random effects start at draws from their
distribution.

## Sampler from a BayesVEM Fit

For a model with random effects, `MCMC(; sampler = :bayesvem)` first fits [`BayesVEM`](bayesvem.md) and
then samples with NUTS in coordinates taken from that fit:

1. The fit gives a Gaussian approximation of the posterior: of the fixed effects on their
   transformed scale, and of the random effects of each batch of individuals given the fixed effects.
2. Four chains start at draws of this approximation. Each runs `n_adapt ÷ 3` warm-up iterations and
   `n_adapt ÷ 3` pilot iterations. The pilot draws of all chains correct location, scale and
   correlations of the coordinates.
3. Each chain adapts its step size in the corrected coordinates for the rest of `n_adapt` (300 in
   total by default) and then keeps `n_samples` draws (1000 by default).

The draws follow the exact posterior also where the approximation is poor; a poor approximation only
costs time. The time per gradient grows linearly with the number of individuals. The chains run in
parallel if Julia has several threads (`julia -t 4`), unless `turing_kwargs` has
`parallel = MCMCSerial()` or `serialization` is `EnsembleSerial()`.
`get_notes(res).time_fit` is the time of the BayesVEM fit in seconds.

An `ArgumentError` names the reason if this sampler cannot be used. It needs

- a model with random effects, with at least one free fixed effect and one free level,
- no `adtype`, no `extra_objective`, no `weights` other than 1, and no key of `turing_kwargs` other than
  `n_samples`, `n_adapt`, `n_chains`, `nchains`, `parallel` (`MCMCSerial()` or `MCMCThreads()`),
  `progress` and `verbose`,
- no `RealLiePSDMatrix` with `blocks` or `fix_eigenvalues`,
- priors without mass outside the domain of the parameter's scale, so for example no `Normal`
  prior with `scale = :log`,
- at most 50 random effects in each batch of individuals that share some (no large crossed designs),
- a BayesVEM fit that succeeds.

## Convergence

`get_converged(res)` is `true` if the largest R-hat of the fixed effects is at most 1.05 and their
smallest effective sample size (bulk and tail) is at least 400 (Vehtari et al. 2021). Otherwise it is
`false` and a warning gives both numbers, which `get_diagnostics(res).convergence` stores as `rhat`
and `ess`. A run with fewer than 10 kept draws is never converged, and neither is one in which a parameter never moved.

R-hat compares the halves of all chains. With a single chain, the default, it finds a chain that still drifts, but it
cannot show that the chain has missed a part of the posterior. Run several chains for results that
matter: `MCMC(; turing_kwargs = (; n_chains = 4))`. Chains that all start at the same values
can still miss the same mode and agree. Compare fits from different `theta_0_untransformed` if you expect several modes.

## Constructor Options

The `MCMC` constructor accepts the following keyword arguments, which control the sampler, the number of draws, and the automatic differentiation backend:

```julia
using NoLimits
import Turing

method = NoLimits.MCMC(;
    sampler=Turing.NUTS(0.75),
    turing_kwargs=NamedTuple(),
    adtype=Turing.AutoForwardDiff(),
    progress=false,
)
```

## Sampler-Dependent Defaults

When `n_samples` and `n_adapt` are not explicitly provided in `turing_kwargs`, NoLimits applies sampler-specific defaults:

| Sampler kind | Default `n_samples` | Default `n_adapt` |
| --- | --- | --- |
| `NUTS` (the default) | `1000` | `500` |
| `:bayesvem` | `1000` | `300` |
| `HMC` | `1500` | `0` |
| `MH` | `2500` | `0` |
| Other | `1000` | `0` |

`NUTS` and `HMCDA` adapt their step size; static `HMC` and `MH` do not. `n_adapt` applies to `NUTS` only: NoLimits passes it to `Turing.sample` as `nadapts`, so the default of `500` also replaces the adaptation count of a sampler built as `NUTS(n_adapts, δ)`. To keep that count, set `n_adapt` (or `nadapts`) in `turing_kwargs`. `HMCDA` adapts for its own `n_adapts`, or for `nadapts` if given; `n_adapt` has no effect on it, and setting it with `HMCDA` raises a warning. With `NUTS`, `n_samples = 1` requires `n_adapt >= 1`; static `HMC` requires `n_samples >= 2`.

Turing discards the adaptation iterations by default. If they are kept (`discard_adapt = false`, or `discard_initial` smaller than the adaptation count), NoLimits records how many rows of each returned chain were drawn during adaptation, after `thinning`, and posterior means, chain-based UQ and summaries skip those rows.

## Turing.jl Interface

`MCMC` interfaces directly with [Turing.jl](https://turinglang.org/). The interaction between NoLimits and Turing is as follows:

- `sampler` is passed directly to `Turing.sample`. For `NUTS`, the adaptation count comes from `n_adapt` (see above), not from the sampler.
- `turing_kwargs` are forwarded to `Turing.sample` after removing `n_samples`, `n_adapt`, `n_chains`, `nchains` and `parallel`, which NoLimits handles explicitly. A key within two edits of `n_samples`, `n_adapt`, `n_chains` or `progress` (for example `n_sample`) raises a warning, since `Turing.sample` ignores unknown keywords.
- `n_chains` (alias `nchains`) runs several chains through Turing's multi-chain `sample` method, with `parallel` as the ensemble algorithm (default `MCMCSerial()`, or `MCMCThreads()`/`MCMCDistributed()`). The default is one chain, and four with `sampler = :bayesvem`. The chain then has one slice per chain, and posterior means, chain-based UQ and summaries pool all chains. A `theta_0_untransformed` start is used for every chain.
- The free fixed effects start at `theta_0_untransformed` or, without it, at the initial values declared in `@fixedEffects`; the random effects start at draws from their distribution. If a declared value lies outside the support of its prior, Turing starts at random (uniform on (-2, 2) in the unconstrained space).
- If `progress` is not set in `turing_kwargs`, NoLimits uses the value from `MCMC(progress=...)`.
- If `verbose` is not set in `turing_kwargs`, the default is `false`.
- `adtype` sets the automatic differentiation backend of the default `NUTS(0.75)` sampler. A gradient-based sampler you pass carries its own backend (e.g. `NUTS(0.75; adtype = AutoForwardDiff())`); an `adtype` that differs from it raises an error, and a gradient-free sampler ignores it with a warning.

## Fit Keywords

The call `fit_model(dm, NoLimits.MCMC(...); ...)` accepts the following keyword arguments:

- **`constants`** - Fixes selected fixed effects to known values on the natural scale, removing them from the sampled parameter set.
- **`constants_re`** - For mixed-effects models, fixes specific random-effect levels to known values while the remaining levels continue to be sampled. Level existence and dimensionality are validated. A fixed level is conditioned on, as for the other estimators: it contributes the likelihood of its observations, and its random-effect prior density is not added to the posterior; only whether the fixed value lies in the support of the random-effect distribution is checked.
- **`ode_args`, `ode_kwargs`** - Forwarded to ODE solvers used during likelihood evaluation.
- **`serialization`** - Controls whether likelihood evaluation proceeds via `EnsembleSerial()` or `EnsembleThreads()`.
- **`rng`** - Random number generator used for sampling.
- **`theta_0_untransformed`** - When provided (and `turing_kwargs` does not already include `initial_params`), this value initializes the free fixed effects: of the BayesVEM fit with [`sampler = :bayesvem`](#Sampler-from-a-BayesVEM-Fit), of every chain otherwise. For Turing's samplers each value must lie in the support of its prior; otherwise an `ArgumentError` is raised. Samplers that work in the unconstrained space (NUTS, HMC, HMCDA) also reject a value exactly on a bound of the support, for example an estimate that ended on that bound; `MH()` accepts it.
- **`store_data_model`** - If `true`, stores the `DataModel` inside the `FitResult` for use by downstream accessor functions.

Not supported:

- **`penalty`** - Raises an error. Use `MAP` for penalized inference.

## Pattern: Fix Known Random-Effect Levels (`constants_re`)

In some workflows, certain random-effect levels are known a priori - for example, from a previous analysis or by experimental design. These can be held fixed while the remaining levels are sampled:

```julia
constants_re = (; eta=(; A=0.0))

res_fixed_levels = fit_model(
    dm,
    NoLimits.MCMC(; sampler=Turing.NUTS(0.75), turing_kwargs=(n_samples=300, n_adapt=150, progress=false));
    constants_re=constants_re,
)
```

## Pattern: Sample Random Effects with All Fixed Effects Held Constant

For mixed-effects models, it can be useful to fix all population-level parameters and sample only the individual-level random effects. This is valid because random effects are treated as sampled parameters in the Bayesian framework:

```julia
res_re_only = fit_model(
    dm,
    NoLimits.MCMC(; sampler=Turing.MH(), turing_kwargs=(n_samples=400, n_adapt=0, progress=false));
    constants=(a=0.2, b=0.1, tau=0.4, sigma=0.3),
)
```

## Fixed-Effects-Only Example

When the model contains no random effects, `MCMC` samples only the fixed effects. The following example illustrates Bayesian inference for a Poisson regression model with count outcomes:

```julia
using NoLimits
using DataFrames
using Distributions
import Turing

model_fixed = @Model begin
    @covariates begin
        t = Covariate()
        z = Covariate()
    end

    @fixedEffects begin
        a = RealNumber(0.0, prior=Normal(0.0, 1.0))
        b = RealNumber(0.2, prior=Normal(0.0, 1.0))
    end

    @formulas begin
        lambda = exp(a + b * z)
        y ~ Poisson(lambda)
    end
end

df_fixed = DataFrame(
    ID = [1, 1, 2, 2, 3, 3],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    z = [0.0, 0.2, 0.5, 0.7, 1.0, 1.2],
    y = [1, 1, 2, 2, 2, 3],
)

dm_fixed = DataModel(model_fixed, df_fixed; primary_id=:ID, time_col=:t)

res_fixed = fit_model(
    dm_fixed,
    NoLimits.MCMC(; sampler=Turing.MH(), turing_kwargs=(n_samples=300, n_adapt=0, progress=false)),
)
```

## HMM Example (Mixed Effects)

Hidden Markov models (HMMs) with subject-level random effects can also be estimated via MCMC. In the following example, random effects enter the emission probabilities nonlinearly:

```julia
using NoLimits
using DataFrames
using Distributions
import Turing

model_hmm = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        p1_r = RealNumber(0.0, prior=Normal(0.0, 1.0))
        p2_r = RealNumber(0.0, prior=Normal(0.0, 1.0))
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, 1.0); column=:ID)
    end

    @formulas begin
        p1 = 0.8 / (1 + exp(-(p1_r + eta))) + 0.1  # nonlinear in random effects
        p2 = 0.8 / (1 + exp(-p2_r)) + 0.1
        P = [0.9 0.1; 0.2 0.8]
        y ~ DiscreteTimeDiscreteStatesHMM(
            P,
            (Bernoulli(p1), Bernoulli(p2)),
            Categorical([0.6, 0.4]),
        )
    end
end

df_hmm = DataFrame(
    ID = [:A, :A, :A, :B, :B, :B],
    t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    y = [0, 1, 1, 1, 0, 1],
)

dm_hmm = DataModel(model_hmm, df_hmm; primary_id=:ID, time_col=:t)

res_hmm = fit_model(
    dm_hmm,
    NoLimits.MCMC(; sampler=Turing.MH(), turing_kwargs=(n_samples=200, n_adapt=0, progress=false)),
)
```

## Accessing Results

Because `MCMC` produces posterior samples rather than a single point estimate, some result accessors differ from those of optimization-based methods:

```julia
chain = get_chain(res)
sampler_used = get_sampler(res)
n_samples = get_n_samples(res)
observed = get_observed(res)
diagnostics = get_diagnostics(res)
```

There is no single optimized objective value: `get_objective(res)` returns the mean negative log posterior density over the post-warm-up draws (lower is better, as for the optimization methods; `NaN` if the sampler records no log-density). `get_converged(res)` is described under [Convergence](#Convergence).

The point estimate `get_params(res)` and the one reported by `summarize(res)` is the posterior mean (for a structured `RealLiePSDMatrix` with pinned eigenvalues mapped back into the structured set, see [Structured Lie Covariance Blocks](#Structured-Lie-Covariance-Blocks)). For chain-based UQ (`compute_uq(res; method = :chain)`), `get_uq_estimates(uq; scale = :transformed)` returns means of the transformed draws, which generally differ from the transform of the natural-scale means.

## Structured Lie Covariance Blocks

A `RealLiePSDMatrix` with `blocks` (more than one label) or `fix_eigenvalues` describes a set
``S`` of positive-definite matrices of dimension ``d``, smaller than ``n(n+1)/2``: block-diagonal
matrices, or matrices with pinned eigenvalues. `MCMC`, `VI` and `compute_uq(...; method = :mcmc_refit)`
sample such a block on its ``d`` free coordinates ``z`` (the free eigenvalue coordinates ``\mu_i = \log(\lambda_i)/2``, then the
within-block rotation coefficients for the index pairs ``(i, j)``, ``i < j``, in lexicographic
order), the same coordinates the optimizers use, so every draw lies in ``S``.

When two or more fixed eigenvalues of one block are equal, rotations between their dimensions
leave ``\Sigma`` unchanged, and the rotation coefficients of these pairs are not among the free
coordinates. `MCMC`, `VI` and `:mcmc_refit` support this case when the block has at most one
other dimension, and raise an error otherwise.

The matrix prior ``p`` of the block (for example `InverseWishart`, a density with respect to
Lebesgue measure on the ``n(n+1)/2`` distinct entries) is restricted to ``S``: the prior is ``p``
on ``S``, normalized with respect to the ``d``-dimensional surface measure of ``S``. In the free
coordinates its log-density is

```math
\log \pi(z) = \log p(\Sigma(z)) + \tfrac{1}{2} \log \det\big(J(z)^\top J(z)\big) - \log Z,
\qquad J(z) = \frac{\partial\, \operatorname{vech} \Sigma(z)}{\partial z},
```

with a constant ``Z`` that is not computed. With `blocks` only, ``S`` is the set of
block-diagonal matrices and the restricted prior is ``p`` conditioned on the cross-block entries
being zero. For `InverseWishart(ν, Ψ)` with block-diagonal ``Ψ`` it is the product of independent
`InverseWishart(ν + n - n_b, Ψ_b)` priors on the blocks of size ``n_b``. This is not the
marginal of the dense prior, under which block ``b`` has `InverseWishart(ν - n + n_b, Ψ_b)`;
choose ``ν`` accordingly. Unstructured blocks are sampled as before, as dense matrices from their
prior.

The matrix ``\Sigma(z)`` is periodic in the rotation coefficients (a 2x2 block is unchanged when
its coefficient moves by ``\pi``), so on all of ``\mathbb{R}^d`` this density has no finite
normalizing constant. The rotation of each block is therefore restricted to a bounded domain
on which every matrix in ``S`` has the same finite number of preimages when the fixed
eigenvalues within each block are distinct: the coefficient of a
2x2 block lies in the interval of length ``\pi`` centered at its value in ``z_0`` (the free
coordinates of the block's initial value), and the antisymmetric generator of a block of 3 or
more dimensions has spectral norm at most ``\pi``. On this domain the target is proper, and
the matrices ``\Sigma(z)`` of the draws follow the restricted prior (times the likelihood).

If two fixed eigenvalues in one block are equal, rotations within their common eigenspace
leave ``\Sigma(z)`` unchanged. Then ``J(z)`` does not have full rank, ``\det(J^\top J) = 0``,
and the computed volume term is ``-\infty`` or a value determined by rounding errors. Such
blocks are not rejected; use distinct fixed eigenvalues within a block with `MCMC`, `VI` and
`:mcmc_refit`.

Turing draws the eigenvalue coordinates from ``N(z_{0,k}, 1)`` and a 2x2 rotation coefficient from the
uniform distribution on its interval (sampled through a logit link, so it never leaves the
interval), and adds the difference between ``\log \pi`` and this density to the log density, so
the target is exact. `MH()` with its default proposal, which proposes from the prior, therefore proposes
``z`` from these distributions. The domain of a larger block is enforced by a log density of
``-\infty`` outside it; `VI` does not support such blocks and raises an error. A
`theta_0_untransformed` start is mapped to ``z``, with a 2x2 rotation coefficient moved by a
multiple of ``\pi`` into its interval.

Outputs differ from a dense block:

- The chain columns (and the `VI` draws) of the block are `name[1]`, ..., `name[d]` and hold
  ``z``, instead of the matrix entries `name[i, j]`.
- `get_params(res)` is the posterior mean of the matrix, the mean of ``\Sigma(z_i)`` over the
  draws, mapped back into ``S`` when eigenvalues are pinned (the mean of matrices with a
  pinned eigenvalue need not have it). It is not ``\Sigma(\bar z)`` at the mean ``\bar z`` of
  the free coordinates, which depends on the rotation domain.
- With `calculate_se = true`, chain UQ and `:mcmc_refit` report the natural coordinates used by
  Wald and profile UQ: the eigenvalue ``\exp(2 z_k)`` for an eigenvalue slot and the
  coefficient ``z_k`` for a rotation slot; the transformed-scale draws are ``z``. A rotation
  slot is bounded by its domain; when the data do not identify the rotation (for example a
  block with nearly equal eigenvalues), its draws cover the whole domain.

## Batch and Likelihood Weights

With `DataModel(...; weights = :w)` each individual's conditional log-likelihood is multiplied by its weight; the priors are not weighted. A `DataModel` with `likelihood_weights` is rejected with an `ArgumentError`, also by `compute_uq(...; method = :mcmc_refit)`.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [VI](vi.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
