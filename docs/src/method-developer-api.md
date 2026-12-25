# Method-Developer API

This page is for researchers who want to implement a *new* estimation method for nonlinear
mixed-effects models on top of NoLimits.jl, rather than use one of the built-in fitters. It
exposes the statistical building blocks the built-in methods are made of - the complete-data
likelihood, the random-effect prior, the joint and marginal densities, empirical-Bayes modes
and covariances, and posterior sampling - as composable, documented, semver-stable functions.

For using the package to fit models, see the [Quickstart](quickstart.md) and
[Estimation](estimation/index.md) pages. For a step-by-step walkthrough that builds two working
estimators from these primitives - a Monte-Carlo EM and a closed-form-posterior EM - see the
[Building Custom Estimators](tutorials/building-custom-estimators.md) tutorial. For contributing
to the package internals, see the [Developers Guide](developers-guide.md).

## Two contracts

Every function here obeys two conventions:

1. **Natural-scale parameters.** Fixed effects `θ` and random effects `η` are passed as
   natural-scale (constrained, human-readable) `ComponentArray`s. The unconstrained optimizer
   scale is reached only through the transform primitives (`ForwardTransform`,
   `InverseTransform`, `apply_inv_jacobian_T`, and the change-of-variables companion
   `logabsdetjac`). PSD-matrix parameters are symmetrized for you at each public call.
2. **Batches are the random-effect currency.** Individuals that share a random-effect level
   (for example a crossed `ID` x `SITE` design) are grouped into a *batch* by a transitive
   union-find. The canonical per-batch random-effect argument `b` is a flat natural-scale
   vector of length `get_batch_re_dim(batch)`; `build_re_batch_infos(dm, constants_re)` returns
   the batch descriptors, and `build_eta_individual` / `eta_from_modes` map `b` back to per-
   individual `η`. Independent-subject models are simply the special case of one individual per
   batch.

The public functions check their arguments once per call. A `b` of another length, a wrong
number of values in `resolve_fitted_parameters`, and draws or modes whose batch count or
per-batch row count does not match `build_re_batch_infos(dm, constants_re)` raise a
`DimensionMismatch`; an individual or batch index outside the data, an unknown `scale`, a
`level` that is not a positive integer or a NamedTuple of them, `n_samples < 1`, a
`constants_re` passed to `mcem_e_step` that differs from the one of its state, and draws without
any positive importance weight passed to `saem_sufficient_statistics` raise an `ArgumentError`; an unknown constant name in `free_parameter_layout` raises an error naming it.
The internal kernels the fits use are not checked.

## The primitives

| Layer | Functions |
|---|---|
| Data / batching | `build_re_batch_infos`, `get_batch_individuals`, `get_batch_re_info`, `get_batch_re_dim`, `build_eta_individual`, `eta_from_modes`, `build_likelihood_cache` |
| Forward map | `solve_individual`, `obs_distributions`, `hmm_filter_step!` |
| Densities | `conditional_loglikelihood`, `complete_data_loglikelihood`, `re_logprior`, `complete_data_loglikelihood_gradient`, `complete_data_loglikelihood_hessian` |
| Posterior / empirical Bayes | `empirical_bayes`, `empirical_bayes_covariance`, `sample_random_effect_draws` |
| MCEM and SAEM steps | `mcem_e_step`, `mcem_q_partition`, `mcem_q_objective_and_gradient`, `saem_closed_form_eligibility`, `saem_sufficient_statistics`, `saem_closed_form_mstep`, `em_centering_pairs`, `em_centering_sums`, `em_centering_step`, `em_center!` |
| Marginals | `laplace_marginal`, `laplace_marginal_gradient`, `ghq_marginal` |
| Curvature seam | `AbstractCurvature`, `ExactHessianCurvature`, `FisherInformationCurvature`, `inner_curvature` |
| Fitting drivers | `fit_method`, `fit_fixed_effects`, `fit_laplace_family` |
| Value + gradient | `objective_and_gradient` |
| Transforms | `ForwardTransform`, `InverseTransform`, `apply_inv_jacobian_T`, `logabsdetjac` |

Full signatures are in the [Reference](#Reference) section below. The identity `complete_data_loglikelihood ==
conditional_loglikelihood + re_logprior` holds at batch scale. `empirical_bayes` returns the
posterior modes alone (no Hessian is computed), and `empirical_bayes_covariance` adds the
curvature covariance `Σ = (−H)⁻¹` at those modes - together the Laplace approximation
`N(b*, Σ)` to the random-effect posterior.

## Objective value and gradient together

`objective_and_gradient(method, dm, θ)` returns `(value, gradient)` for an estimator's
log-objective in one pass, dispatching on the fitting method:

```julia
value, grad = objective_and_gradient(Laplace(), dm, θ)                       # natural scale
value, grad = objective_and_gradient(Laplace(), dm, θ; scale = :transformed) # optimizer scale
value, grad, H = objective_and_gradient(GHQuadrature(; level = 3), dm, θ; hessian = true)
```

`value` is the method's core log-objective, higher is better, matching the scalar covers
(`laplace_marginal`, `ghq_marginal`, `loglikelihood`); the optimizer-side negation,
preconditioning and free/constant merging stay in the fit. The gradient is a `ComponentArray`
on θ's axes (or the transformed axes), and each dispatch reuses the route its own fit
differentiates, so the gradient vanishes at that method's own optimum. `Laplace` and `FOCEI`
forward to the analytic `laplace_marginal_gradient` kernel with their own curvature;
`GHQuadrature` sweeps the quadrature sum and differentiates the adaptive centers and scale as
well, exactly as its fit does; `Pooled` differentiates through the plug-in `η(θ)`; `MLE` and `MAP` sweep the
log-likelihood, with MAP's log-priors included. Penalties are opt-in
(`include_penalty = true`, `penalty = (; a = 100.0)`).

`hessian = true` adds the symmetric Hessian as a `Matrix` in the gradient's flat coordinate
order: central finite differences over the analytic gradient for `Laplace`/`FOCEI` (2p gradient
evaluations, roughly five to six digits), a second-order ForwardDiff sweep elsewhere. Marginal
methods also have per-batch forms (`objective_and_gradient(method, dm, θ, batch, b_star; …)` for
`Laplace`/`FOCEI`, `objective_and_gradient(method, dm, θ, batch; …)` for `GHQuadrature`)
and `MLE` a per-individual form, whose value and gradient pairs sum to the population pair -
the property federated aggregation and per-subject clipping rely on. These pairs are
unweighted: with `DataModel(...; weights)`, multiply each by its batch (individual) weight
before summing.

A user-defined `FittingMethod` joins this protocol by adding its own `objective_and_gradient`
method; sampling-based methods (SAEM, MCEM, MCMC, VI) have no deterministic θ-objective and
deliberately have none.

Inside a loop that evaluates the objective many times at different θ - a custom optimizer, or a
federated round trip - pass a `FitContext` instead of the `DataModel` and the θ-independent
setup is reused instead of rebuilt per call:

```julia
ctx = build_fit_context(dm)                       # once per fit
value, grad = laplace_marginal_gradient(ctx, θ)   # == the dm form, caches reused
value, grad = objective_and_gradient(Laplace(), ctx, θ; scale = :transformed)
value, grad, H = objective_and_gradient(GHQuadrature(; level = 3), ctx, θ; hessian = true)
```

The context forms exist for `Laplace`, `FOCEI`, `GHQuadrature`, `MLE`, `MAP` and `Pooled`, take
the same keywords, and return identical results. `Pooled`, `MLE` and `MAP` reuse only the
likelihood cache: they have no free random effects to batch, and `Pooled` recalibrates its
plug-in `strategies` at every θ by construction. Keywords the context already fixed at build
time (`constants_re`, `ode_args`, `ode_kwargs`, and the caches themselves) are rejected with an
error rather than silently diverging from the cached state - set them in `build_fit_context`, or
use the `dm` form when they must vary per call.

## Building a new fitting method

A new estimator is a `struct MyMethod <: FittingMethod` plus one method,
`fit_method(dm, ::MyMethod, ...)`, which the public `fit_model` dispatches to. Implementing it
means `fit_model`, `Multistart`, and every result accessor (`get_params`, `get_objective`,
`get_random_effects`, `get_loglikelihood`) work automatically, because the shared drivers below
build the same result types the built-in methods use. Wald uncertainty quantification needs one
more line, the `uq_family` trait (e.g. `NoLimits.uq_family(::MyMethod) = :wald_re`); without it
`compute_uq` raises an error.

One contract to honour: `Multistart` and `pooled_init` deliver their starting points through the
`theta_0_untransformed` keyword of `fit_method`. The shared drivers handle it for you; a
hand-rolled `fit_method` that swallows it in `kwargs...` silently ignores every start, so accept
it and use it as the initial `θ` (see the tutorial's `ClosedFormEM`).

### The quick path: `FitContext`

For a hand-rolled iterative method, `build_fit_context(dm; constants_re)` performs the setup
every fitting loop needs, once: the random-effect batch structure (`build_re_batch_infos`), the
constant-RE cache, and the likelihood evaluation cache (`build_likelihood_cache`). The context
is θ-independent - build it once per fit and reuse it across all iterations; parameters flow
through every call. With a context, the primitives lose their cache keywords and address batches
by index, `optimize_parameters` runs an M-step from an objective written purely in natural-scale
parameters (the transformed-scale round trip and PSD symmetrisation are handled), and
`build_fit_result(ctx, …)` fills `eb_modes` automatically:

```julia
NoLimits.uq_family(::MyEM) = :wald_re                  # opt into Wald UQ

function NoLimits.fit_method(dm, m::MyEM, args...; theta_0_untransformed = nothing, kwargs...)
    ctx = build_fit_context(dm)
    θ = something(theta_0_untransformed, initial_parameters(ctx))
    sol = nothing
    for _ in 1:m.n_iter
        modes = empirical_bayes(ctx, θ)                     # E-step: posterior modes ...
        covs = empirical_bayes_covariance(ctx, θ, modes)    # ... and their covariance
        θ, sol = optimize_parameters(ctx; θ_start = θ) do θn  # M-step, natural scale
            -sum(complete_data_loglikelihood(ctx, bi, θn, modes[bi]) +
                 0.5 * tr(covs[bi] * complete_data_loglikelihood_hessian(ctx, bi, θn, modes[bi]))
                 for bi in eachindex(get_batch_infos(ctx)))
        end
    end
    return build_fit_result(ctx, m, θ; kind = :frequentist_re,
        objective = -laplace_marginal(ctx, θ),
        converged = SciMLBase.successful_retcode(sol))
end
```

`build_fit_result` defaults `converged` to `missing`, so an estimator that omits it reports
"unknown" rather than claiming success; pass the retcode of the solution `optimize_parameters`
returns, as above.

Every context call is a thin cover forwarding to the corresponding cache-explicit primitive
with the context's stored objects - results are identical, and the explicit layer below remains
the full-control path (own caches per thread, `BatchThetaContext` amortisation, custom bounds).
Note that the population primitives called with a bare `dm` (e.g. `empirical_bayes(dm, θ)`)
rebuild the caches on every call, and so do the forms for one individual or one batch without
`cache` - inside a loop, prefer the context forms or the explicit
layer. The gradient-bearing primitives take a context too: `laplace_marginal_gradient(ctx, θ)`
and `objective_and_gradient(method, ctx, θ)`, described above. See the [Building Custom Estimators](tutorials/building-custom-estimators.md) tutorial
for the full walkthrough.

### A fixed-effects method

Delegate to `fit_fixed_effects` with a natural-scale `objective_term` added to the negative
log-likelihood. Here is a ridge-penalized MLE:

```julia
using NoLimits, Optimization, OptimizationOptimJL

struct RidgeMLE{O, K, A, L, U} <: FittingMethod
    λ::Float64
    optimizer::O
    optim_kwargs::K
    adtype::A
    lb::L
    ub::U
    ignore_model_bounds::Bool
end
RidgeMLE(; λ = 1.0, optimizer = LBFGS(), optim_kwargs = (;),
    adtype = AutoForwardDiff(), lb = nothing, ub = nothing, ignore_model_bounds = false) =
    RidgeMLE(λ, optimizer, optim_kwargs, adtype, lb, ub, ignore_model_bounds)

function NoLimits.fit_method(dm, m::RidgeMLE, args...; kwargs...)
    ridge(θu) = m.λ * sum(abs2, θu)          # natural-scale penalty
    # kwargs carries constants, penalty, extra_objective, ... from fit_model
    return fit_fixed_effects(dm, m; objective_term = ridge, fit_args = args, kwargs...)
end

res = fit_model(dm, RidgeMLE(λ = 2.0))       # get_params/get_objective/... all work
```

### A random-effects method

A new marginal method is a custom curvature plugged into `fit_laplace_family`. A curvature is a
`struct <: AbstractCurvature` with one method, `inner_curvature`, returning the raw
`H = ∇²_b log f`; everything downstream (empirical-Bayes solve, the marginal, the analytic
θ-gradient, threading) is inherited. Here is a diagonal-Hessian Laplace variant:

```julia
using NoLimits, LinearAlgebra

struct DiagonalCurvature <: AbstractCurvature end
function NoLimits.inner_curvature(::DiagonalCurvature, dm, batch, θ, b, cc, cache, ws;
        ctx = "", tctx = nothing)
    H = inner_curvature(ExactHessianCurvature(), dm, batch, θ, b, cc, cache, ws;
        ctx = ctx, tctx = tctx)
    return Matrix(Diagonal(diag(H)))
end

struct DiagonalLaplace <: FittingMethod
    base::Laplace
end
DiagonalLaplace(; kwargs...) = DiagonalLaplace(Laplace(; kwargs...))

function NoLimits.fit_method(dm, m::DiagonalLaplace, args...; kwargs...)
    fit_kwargs = NamedTuple(kwargs)
    return fit_laplace_family(dm, m.base, DiagonalCurvature(), args, fit_kwargs, _ -> nothing;
        nan_recovery = m.base.nan_recovery, kwargs...)
end

res = fit_model(dm, DiagonalLaplace())       # get_random_effects/get_loglikelihood all work
```

Because `fit_laplace_family` returns a `FrequentistREResult`, the method is first-class across the
random-effects accessors without any further wiring.

### A Bayesian method

A Bayesian estimator produces a posterior *chain* rather than a point estimate, so it packages
its result with the chain method of `build_fit_result`. The estimator brings its own chain (from
whatever sampler it runs); `build_fit_result` wraps it in the same result a built-in `MCMC` fit
returns, so `get_chain`, chain-based uncertainty (`compute_uq(res; method=:chain)`),
posterior-predictive plotting, and `summarize` (which reports `inference: bayesian`) all work -
the method keeps its own type.

```julia
struct MyBayes <: FittingMethod end

function NoLimits.fit_method(dm, m::MyBayes, args...; kwargs...)
    chain = run_my_sampler(dm)                      # your sampler returns an MCMCChains.Chains
    return build_fit_result(dm, m, chain; sampler = :my_sampler, n_samples = size(chain, 1))
end

res = fit_model(dm, MyBayes())                       # get_chain / compute_uq(:chain) / summarize
```

As with the built-in `MCMC` fit, the point-estimate `get_params` slot holds the posterior mean; the posterior
summaries (medians, credible intervals) are computed from the chain by `summarize` and
`compute_uq`.

## Assembling an objective directly

For a method that does not fit the fixed-effects or marginal-RE templates, build the objective
from the density primitives. A sketch of a from-scratch empirical-Bayes objective:

```julia
θ = get_θ0_untransformed(get_fixed(get_model(dm)))
_, batches, const_cache = build_re_batch_infos(dm, NamedTuple())
cache = build_likelihood_cache(dm)

# per-batch empirical-Bayes mode and Laplace marginal at θ
b_stars = empirical_bayes(dm, θ)
marginal = sum(laplace_marginal(dm, θ, batches[i], b_stars[i];
                                const_cache = const_cache, cache = cache)
               for i in eachindex(batches))
```

`complete_data_loglikelihood_gradient` / `complete_data_loglikelihood_hessian` give the inner `∇_b` / `∇²_b`,
and `sample_random_effect_draws` draws from the random-effect posterior (Laplace-Gaussian importance sampling by
default, or `method = :mcmc` for a Turing sampler).

Simplex-valued random effects (`MvLogitNormal`, `Dirichlet`) with `d + 1` components have no
mode or curvature in their natural coordinates, so the mode-based primitives work in the `d`
additive-log-ratio coordinates `u_k = log(η_k / η_{d+1})`. The batch vector `b` is passed and
returned on the natural scale in every function. `empirical_bayes` returns the mode in `u`
mapped to the simplex; `laplace_marginal` integrates over `u`, and so does `ghq_marginal` for
`MvLogitNormal` (`Dirichlet` random effects are not supported by `ghq_marginal`, as for
`GHQuadrature`). A batch vector whose simplex part has a negative entry or does not sum to 1
raises an `ArgumentError` in the functions below. The batch
forms of `complete_data_loglikelihood` and `re_logprior` return the densities in `u`,
`log p(y, u | θ) = log p(y, η | θ) + Σ_k log η_k` and `log p(u | θ) = log p(η | θ) + Σ_k log η_k`;
`complete_data_loglikelihood_gradient` and `complete_data_loglikelihood_hessian` return the
derivatives of `log p(y, u | θ)` with respect to `u` (`d` entries or rows per simplex level
instead of `d + 1`); `empirical_bayes_covariance` returns the inverse of the negative Hessian
in `u`, so `tr(Σ * H) = -d` holds as for normal random effects (for `LogNormal` and `MvLogNormal`
effects `Σ` refers to `log(η)` and `H` to `η`; `η_j H_jk η_k`, plus `η_j g_j` on the diagonal with the
gradient `g`, is the Hessian in `log(η)`); and the `:importance` proposal
of `sample_random_effect_draws` is Gaussian in `u`, with draws returned on the simplex. The
per-individual and population forms of `complete_data_loglikelihood` and `re_logprior` take
`η` and return the density with respect to `η_1, ..., η_d`.

## Stability

The names on this page are the semver-stable method-developer API: a breaking change to any of
them requires a major version bump. Underscore-prefixed symbols are internal and may change at
any release.

## Reference

Docstrings for the primitives described above.

### Contracts and transforms

```@docs
ForwardTransform
InverseTransform
apply_inv_jacobian_T
symmetrize_psd_parameters
logabsdetjac
```

### Random-effect batching

```@docs
build_re_batch_infos
REBatchInfo
get_batch_individuals
get_batch_re_info
get_batch_re_dim
build_eta_individual
eta_from_modes
build_likelihood_cache
```

### Density primitives

```@docs
solve_individual
obs_distributions
hmm_filter_step!
conditional_loglikelihood
complete_data_loglikelihood
complete_data_loglikelihood_per_individual
re_logprior
complete_data_loglikelihood_gradient
complete_data_loglikelihood_hessian
NoLimits.loglikelihood
```

### Posterior, empirical Bayes, and sampling

```@docs
empirical_bayes
empirical_bayes_covariance
laplace_marginal
laplace_marginal_gradient
ghq_marginal
sample_random_effect_draws
RandomEffectPosteriorSample
NoLimits.get_draws
NoLimits.get_log_weights
NoLimits.get_ess
EBEOptions
```

### MCEM and SAEM steps

One E-step and the parts of the M-step of the `MCEM` and `SAEM` fits. The Q-function and the
sufficient statistics add over the batches, so several sites can compute them separately.
The centering step of both fits (a paired fixed effect moved along its `a + η` ridge after
each M-step) is split the same way: sites compute additive sums, the coordinator solves for
the shifts, and sites apply them to their draws and E-step state.

```@docs
mcem_e_step
mcem_q_partition
mcem_q_objective_and_gradient
saem_closed_form_eligibility
saem_sufficient_statistics
saem_closed_form_mstep
em_centering_pairs
em_centering_sums
em_centering_step
em_center!
```

### Curvature seam

```@docs
AbstractCurvature
ExactHessianCurvature
FisherInformationCurvature
inner_curvature
CurvatureWorkspace
NoLimits.expected_information
NoLimits.outcome_parameters
NoLimits.dispersion_indices
NoLimits.has_expected_information
```

### Fitting drivers and objective factory

```@docs
fit_method
fit_fixed_effects
fit_laplace_family
objective_and_gradient
free_parameter_layout
NLFreeLayout
resolve_fitted_parameters
build_fit_result
uq_family
```

### Fit context (convenience layer)

```@docs
FitContext
build_fit_context
get_batch_infos
initial_parameters
optimize_parameters
```

### Sparse-grid quadrature

```@docs
GHQuadratureNodes
NoLimits.get_nodes
NoLimits.get_logweights
NoLimits.get_signs
NoLimits.get_dimension
NoLimits.get_level
build_sparse_grid
get_sparse_grid
build_tensor_product_grid
get_anisotropic_grid
n_ghq_points
```
