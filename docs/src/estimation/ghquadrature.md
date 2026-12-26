# GH Quadrature

Gauss-Hermite Quadrature (`GHQuadrature`) is a deterministic numerical integration method for approximating the marginal likelihood in nonlinear mixed-effects models. Like [`Laplace`](laplace.md), it targets the integral

$$\log L(\theta) = \sum_\text{batch} \log \int p(y_\text{batch} \mid b, \theta)\, p(b \mid \theta)\, db$$

but instead of approximating the integrand by a Gaussian, it evaluates it at quadrature nodes centered and scaled at the empirical-Bayes mode of each batch and sums the weighted values. More nodes at higher accuracy levels lead to a more faithful approximation of the true marginal likelihood.

## What It Is

The method applies a change of variables that maps the random-effects vector $b$ to a standard-normal reference variable $z$, then uses a **Smolyak sparse-grid** construction of Gauss-Hermite (GH) nodes to approximate the resulting integral:

$$\log L(\theta) \approx \text{signed-logsumexp}_r \bigl[\log |w_r| + \textstyle\sum_i \ell_i(b_r, \theta) + \log c(b_r, z_r)\bigr]$$

where $\{(z_r, w_r)\}$ are the Smolyak-GH nodes and weights, $b_r = T(z_r)$ is the node in natural parameter space via a transport map $T$, and $\log c$ is a log-correction factor that accounts for the change of measure.

The rule is adaptive. For random effects supported on the whole real line, $b_r = b^* + S z_r$, where $b^*$ is the empirical-Bayes mode of the batch and $S$ is the lower Cholesky factor of $(-H)^{-1}$, with $H$ the Hessian of $\log p(y, b \mid \theta)$ in $b$ at $b^*$ (prior included). The correction is then $\log c = \log p(b_r \mid \theta) + \log|\det S| + \tfrac{1}{2}\|z_r\|^2 + \tfrac{d}{2}\log 2\pi$. If $-H$ is not positive definite, the batch uses the prior-centered rule of the transport maps below. Bounded-support random effects are centered in the reference variable of their transport map; see [Adaptive and Prior-Centered Rules](#Adaptive-and-Prior-Centered-Rules).

The **Smolyak construction** controls the curse of dimensionality: rather than forming the full tensor product of one-dimensional GH rules (which grows exponentially in the number of random effects), Smolyak grids include only a judiciously chosen subset of tensor-product points. This keeps the number of nodes manageable even for moderately high-dimensional random-effects vectors while preserving the accuracy of the approximation.

The `level` parameter controls the trade-off between accuracy and cost. Level 1 is a single node at the center of the rule; under the mode-centered rule its value is the Laplace approximation. Each additional level adds more nodes at the cost of more likelihood evaluations.

### Transport Maps for Non-Gaussian Random Effects

When random effects follow non-Gaussian distributions, `GHQuadrature` applies a distribution-specific transport map $T: \mathbb{R} \to \text{support}$ before placing nodes:

| RE distribution | Transport | Notes |
| --- | --- | --- |
| `Normal`, `MvNormal` | Identity ($b = \mu + Lz$) | Prior absorbed into GH weights exactly; log-correction = 0 |
| `LogNormal` | Exponential ($b = e^{\mu + \sigma z}$) | Push-forward is LogNormal; log-correction = 0 |
| `Beta` | Scaled logistic | Log-correction is non-zero |
| `Gamma`, `Exponential`, `Weibull` | Exponential ($b = e^z$) | Log-correction is non-zero |
| `Pareto`, any lower bound $a$ | Shifted exponential ($b = a + e^z$) | Log-correction is non-zero |
| Support $(-\infty, b_{\max})$ | Mirrored exponential ($b = b_{\max} - e^z$) | Log-correction is non-zero |
| `TDist` | Identity | Log-correction accounts for heavier tails |
| `MvLogitNormal` ($d + 1$ components) | Softmax of the additive-log-ratio coordinates ($u = \mu + Lz \in \mathbb{R}^d$, $b = \operatorname{softmax}(u, 0)$) | Integrated over the $d$ coordinates $u$, whose prior is `MvNormal`; log-correction = 0 |
| `NormalizingPlanarFlow` | Bijector flow | Jacobian cancels; log-correction = 0 for the default base `N(0, I)`, else $\log q_0(z) - \log \varphi(z)$ for the base $q_0$ |
| Any `ContinuousUnivariateDistribution` | By support shape | Generic fallback; log-correction is non-zero |

Every interval support is covered, with either bound finite or infinite.

The table gives the prior-centered form of each map, with $z$ the standard-normal nodes. The adaptive rules below center and scale the nodes at a mode instead, in $b$ for random effects supported on the whole real line and in the reference variable of the map otherwise, and the log-correction changes accordingly.

Discrete distributions (`Poisson`, `Bernoulli`, etc.) are not supported and raise an error at validation time. Continuous univariate distributions whose `logpdf` calls the Rmath C library (`NoncentralT`, `NoncentralF`, `NoncentralChisq`, `NoncentralBeta`, `StudentizedRange`) are also rejected: that `logpdf` is not ForwardDiff-compatible, so no gradient-based marginal estimator (`GHQuadrature`, `Laplace`, `FOCEI`) can use them. For a `Distributions.Laplace` outcome the `GHQuadrature` fit objective scales its rule by the exact Hessian, while [`get_marginal_likelihood`](@ref) scales it by the Fisher information, so the two values can differ.

A `Distributions.Laplace(μ, s)` random effect has a kink at its location μ. When an empirical Bayes mode sits there (common for a small scale `s`), or within 8.3 posterior standard deviations of it, the mode-centered rule is split at the kink into two rules, one per side, which are summed. On each piece the nodes are mapped to a normal distribution truncated to the side of the piece and tilted by the slope of the log joint density on that side. For one such coordinate the rule is exact at every level when the rest of the log joint density is quadratic in the random effect.

In a batch with two or more Laplace random-effect coordinates and a nested structure (individuals in sites, with one or two random effects per site), the nodes follow the integral that `Laplace` uses for these batches (see [Several Coupled Coordinates](laplace.md#Several-Coupled-Coordinates)): the site effect is mapped through the distribution function of its marginal density, and the individual effects through those given the site effect. The rule is exact at every level when the rest of the log joint density is quadratic in the random effects, also for truncated Laplace distributions, for Laplace effects on both levels, and next to a `Gamma(1, g)` or `Exponential` effect.

Other batches, for example with crossed random effects, use conditional independence. Given the other random effects (for example the effect of a site, for individuals nested in sites), the Laplace coordinates that are not coupled with each other have one-dimensional conditional densities, and their nodes are mapped through both sides of their kinks at once. The Laplace coordinates that couple the others are split jointly, into `2^K` pieces for `K` such coordinates, up to `K = 6`. With more of them the coordinates are mapped one after the other, each through an approximation of its density given the previous ones. These two rules are not exact. In tests with two crossed Laplace effects (3 by 8 and 4 by 5 levels, Normal outcome) the error at level 5 was at most 0.01 for a scale of up to 0.3 and up to 0.5 for a scale of 1; with 7 by 7 levels it was below 0.001 at level 3 for a scale of 0.05 or less, but reached several units for a scale of 0.3 or more. The values at levels 2 and 3 are compared at the estimate, and a difference above 0.05 gives the warning described below.

The rule is also split for `truncated(Distributions.Laplace(μ, s), l, u)` with μ between `l` and `u`, where the pieces end at the truncation points. In a batch with another bounded-support random effect (see below), the split is made in the reference space of its transport map. With μ outside the truncation interval or on one of its ends the density has no kink inside its support, and the batch takes the rule for bounded support (see below), which is less accurate at low levels and does not warn about it: in a test with μ on the lower end and modes next to it, the log marginal was off by up to 1.2 % at level 1 and 0.4 % at level 5.

A `MixtureModel` random effect, and a truncation or affine map of it, is integrated by component: with one level of the random effect in the batch, the marginal likelihood is the weighted sum of those of its components, each with its own mode and rule. With several levels, for example one per individual in a site, one-dimensional rules along the nested structure are used, and each level is integrated per component. Levels fixed by `constants_re` are allowed. Several levels need components with a normal, Laplace, uniform or exponential density, also truncated. For other components, such as `LogNormal`, one rule around one mode takes the whole mixture, which can be far off: the fit warns and is marked as not converged. Write such an effect as `exp(b)` with a mixture of normals for `b`.

The rule stays unsplit for modes held at a kink at which the rest of the log joint density is not concave. The unsplit rule converges slowly there: its error falls roughly like one over the level. When a mode of such a batch is at the kink, or so close that the kink changes the Laplace approximation of the batch by more than 0.01, the fit warns and is marked as not converged, and [`get_marginal_likelihood`](@ref) warns as well. Fits with modes held at a kink where the rule is split report them with an `@info` message.

## Adaptive and Prior-Centered Rules

On every objective evaluation, `GHQuadrature` first solves the empirical-Bayes (EB) mode of each batch with the inner optimizer (warm-started from the previous evaluation). How the nodes are then placed depends on the support of the batch's random effects.

**Random effects supported on the whole real line: mode-centered AGHQ.** For batches whose random effects are all `Normal`/`MvNormal`, `TDist`, or a composite of marginals supported on the whole real line, the nodes are centered and whitened at the EB mode, as `Laplace` does. At level 1 this rule's value and gradient equal those of the Laplace approximation, except in batches whose rule is split at the kink of a `Distributions.Laplace` random effect (see above); use `level ≥ 3` for a more accurate marginal likelihood. In a batch with a `Distributions.Laplace` outcome the rule is whitened by the Fisher-information curvature that [`Laplace`](laplace.md) and [`FOCEI`](focei.md) use for such a batch, because the exact Hessian is one-sided at a mode on a kink of the log-density (an observation with zero residual). Such a model needs a higher `level` than one with smooth outcomes. A batch that also has an outcome family without closed-form Fisher information, such as a censored, truncated or mixed `Distributions.Laplace`, keeps the exact Hessian, and `fit_model` warns: the objective can then jump between neighbouring parameter values. For a batch that also has a bounded-support random effect, see [Kinked Outcomes with Bounded-Support Random Effects](#Kinked-Outcomes-with-Bounded-Support-Random-Effects).

**Simplex-valued random effects: mode-centered AGHQ in the additive-log-ratio coordinates.** A `MvLogitNormal` random effect with `d + 1` components is integrated over its `d` coordinates `u_k = log(η_k / η_{d+1})`, in which its prior is `MvNormal`. The EB mode is solved in `u`, and the nodes are centered and whitened there, exactly as for an `MvNormal` random effect and as [`Laplace`](laplace.md) does. The rule has `d` dimensions per level of the random effect. The empirical Bayes estimates returned by `get_random_effects` are the modes in `u`, reported on the natural scale (they sum to 1), the same convention as for `Laplace` fits. `level = :auto` starts at 5 for these models when every batch has at most 3 random-effect dimensions. `Dirichlet` random effects are not supported.

**Bounded-support and normalizing-flow random effects: adaptive in the reference space.** For a batch with at least one bounded-support random effect (`LogNormal`, `Gamma`, `Beta`, `Weibull`, ..., except the truncated Laplace distributions above), centering in `b` would place nodes outside the support. The rule is instead made adaptive in the standard-normal reference variable `z` of the transport map: the mode of the integrand in `z` (found by a damped Newton search warm-started from the EB mode) becomes the center, and the curvature there the scale. The change of variables is exact, so only the node placement changes. A batch with a `NormalizingPlanarFlow` random effect uses the same rule, with the flow's input as the reference variable, because the flow density can be far from Gaussian in `b`. This rule needs a higher `level` than the mode-centered one for the same accuracy, which is why `level = :auto` starts at 5 for models with a bounded-support random effect when every batch has at most 3 random-effect dimensions (the exact rule is given under `level` in the constructor options).

**`Gamma`, `Exponential`, `Weibull` and `Beta` random effects, and affine maps of them.** The density of these distributions is a power of the distance `d` to the edge of the support. In `log d` the integrand falls linearly towards the edge and exponentially away from it, so nodes that are centered and scaled linearly converge slowly. For these coordinates each node `z` is therefore mapped to the point at which an approximation of the log integrand has fallen by `z² / 2` from its maximum. The approximation uses the exact terms of the prior density and a quadratic expansion of the other terms in the random effect. The other random effects of the batch are centered conditionally on these coordinates. With an integer `level` L, the one-dimensional rules of these coordinates have up to `4L - 3` nodes when the batch has one such coordinate and up to `2L - 1` when it has several; with a `NamedTuple`, `level` applies unchanged. The map from nodes to random effects assumes that the approximation has a single maximum in each such coordinate. With two `Weibull` random effects in a batch and small shape parameters this assumption can fail; the map is then not one-to-one, and the rule is not an exact change of variables. In tests with one such random effect and up to three `Normal` ones per batch, the log marginal of a batch was off by at most 0.02 at `level = :auto`. Batches with several `Weibull` random effects of shape below about 0.5 that share another random effect are less accurate: errors of up to 0.25 per batch remained at `level = :auto` and at level 7.

Where the objective is differentiable, the outer gradient is its exact gradient: the center and scale are differentiated with respect to the fixed effects by the implicit function theorem, as the empirical-Bayes mode is in `Laplace`. If the mode or its curvature is not available (the integrand is not finite at the start of the search, or the negative Hessian is not positive definite), the batch keeps the prior-centered rule: nodes are placed around the prior through the transport map above. That rule can miss the region of highest likelihood when the data are informative, and the signed sum can then turn negative; see [Numerical Stability](#Numerical-Stability). When the mode of such a batch is more than one standard deviation of `z` away from the center of the rule, the fit (at the estimate) and `ghq_marginal` warn.

**Modes that split.** When an empirical Bayes mode at the estimate is near a point where it splits into several modes, the fit warns and is marked as not converged, as a [`Laplace`](laplace.md) fit is. The curvature that spreads the nodes vanishes there, so no `level` is accurate. With `level = :auto` or a vector of levels the next fit starts from the starting values instead of such an estimate. Models with bounded-support random effects are not checked.

### Kinked Outcomes with Bounded-Support Random Effects

For a `Distributions.Laplace` outcome in a batch with a bounded-support random effect, the `GHQuadrature` objective is not continuous in the fixed effects, and its value converges only slowly as the level rises. Such a batch takes the rule that is adaptive in the reference space, scaled by the exact Hessian. The empirical Bayes mode often lies on a kink of the outcome log-density (an observation with zero residual). The Hessian there belongs to one side of the kink, and rounding selects the side, so the node scale changes between neighbouring parameter values; where `-H` of the selected side is not positive definite, the batch falls back to the prior-centered rule. The integrand has a kink at every observation, so a mode-centered Gauss-Hermite rule converges slowly. In smoke runs on one data set (a linear prediction with a truncated `Normal` random effect), the log-likelihood changed by up to 1.9 between parameter values 1e-6 apart at level 3, and its error against a reference integral (adaptive quadrature split at the kinks) was 7.1 at level 3, 4.0 at level 9 and 1.7 at level 25. Estimates, objective values and model comparisons from `GHQuadrature` are therefore not reliable for this model class, and `fit_model` warns at the start of such a fit. Use [`Laplace`](laplace.md), whose curvature for a `Distributions.Laplace` outcome is the Fisher information, or [`SAEM`](saem.md) or [`MCEM`](mcem.md) instead.

## When to Use It

`GHQuadrature` is a good choice when:

- You want a **more accurate marginal likelihood than Laplace** for Gaussian random effects. The adaptive rule refines the Laplace approximation with extra nodes around the EB mode.
- For bounded-support random effects, you want a more faithful marginal likelihood than Laplace at a controlled cost; the reference-space adaptive rule needs a higher `level` than for Gaussian random effects.
- You want to **cross-check Laplace results**. At the same optimum, a consistent GHQuadrature estimate (especially at level ≥ 2) provides evidence that the Laplace approximation is adequate.
- You are fitting models with **non-Gaussian random effects** and want a quadrature-based alternative to Laplace without the approximation error of a Gaussian envelope.

Consider [`Laplace`](laplace.md) or [`MCEM`](mcem.md) / [`SAEM`](saem.md) if the model is high-dimensional in random effects, or if the conditional distribution of the random effects is far from Gaussian around the mode, where the signed Smolyak sum can be inaccurate (see [Numerical Stability](#Numerical-Stability)).

## Applicability

- Requires a model with random effects.
- Requires at least one free fixed effect.
- Supports every continuous univariate RE distribution with an interval support, plus `MvNormal`, `MvLogNormal`, `MvLogitNormal`, `NormalizingPlanarFlow` and multivariate distributions with known marginals (copulas, with the marginals named in [Copula Distributions](../model-building/copulas.md)).
- Does not support discrete RE distributions, nor the Rmath-backed noncentral families (`NoncentralT`, `NoncentralF`, `NoncentralChisq`, `NoncentralBeta`, `StudentizedRange`), whose `logpdf` is not ForwardDiff-compatible.
- Supports nonlinear models, including ODE-based models.

## Basic Usage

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
        eta = RandomEffect(Normal(0.0, 1.0); column=:ID)
    end

    @formulas begin
        mu = a + b * t + eta
        y ~ Normal(mu, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C],
    t  = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y  = [1.0, 1.3, 0.9, 1.2, 1.1, 1.5],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

res = fit_model(dm, NoLimits.GHQuadrature())
```

## Constructor Options

```julia
NoLimits.GHQuadrature(;
    level = :auto,
    optimizer = OptimizationOptimJL.LBFGS(m=20, linesearch=LineSearches.BackTracking(maxstep=1.0)),
    optim_kwargs = nothing,   # reltol = 1e-12 for an Optim.jl optimizer
    adtype = Optimization.AutoForwardDiff(),
    inner_optimizer = NoLimits.NewtonInner(x_abstol=1e-8),   # EB modes
    inner_kwargs = NamedTuple(),
    inner_adtype = Optimization.AutoForwardDiff(),
    inner_grad_tol = :auto,
    multistart_n = 50,
    multistart_k = 10,
    multistart_grad_tol = :auto,
    multistart_max_rounds = 1,
    multistart_sampling = :lhs,
    lb = nothing,
    ub = nothing,
    ignore_model_bounds = false,
    precondition = true,
    scale_fallback = :prior,
    jitter = 1e-6, max_tries = 6, jitter_growth = 10.0, adaptive_jitter = true, jitter_scale = 1e-6,
    laplace_start = false,
)
```

Mini-batching is a wrapper around the method: `fit_model(dm, MiniBatch(GHQuadrature(); schedule = 8))`. See [Mini-batching](minibatch.md).

### `level`

Controls the accuracy of the Smolyak-GH quadrature. Can be:

- **`:auto`** (default): each random-effect coordinate gets the `L`-point Gauss-Hermite rule (the one-dimensional rule of Smolyak level `L`), with `L = 5` when some random effect has a distribution other than `Normal`, `MvNormal`, `TDist` and `NormalizingPlanarFlow` and every batch has at most 3 random-effect dimensions, and `L = 3` otherwise. The test uses the name of the outermost call in the `RandomEffect` declaration, so it covers the bounded-support distributions (for example `LogNormal`, `Beta`, `Gamma`), but also `Cauchy`, `Logistic`, `Distributions.Laplace`, `MvLogitNormal`, `truncated(...)` and copulas, and a distribution passed through a variable. With a `Gamma`, `Exponential`, `Weibull` or `Beta` random effect, or an affine map of one, `L = 7` when the largest batch has 2 dimensions and `L = 4` when it has 4. A batch of `d ≥ 2` random effects uses the full tensor grid of these rules when it has at most 2000 nodes (`L^d`, for example 9, 27, 81 and 729 nodes for `d = 2, 3, 4, 6` at `L = 3`; the coordinates of `Gamma`, `Exponential`, `Weibull` and `Beta` random effects take their finer rules), and the Smolyak grid of level `L` otherwise (at `L = 3` from `d = 7` on). When every random-effect batch is scalar, the marginal log-likelihood at the estimate is then recomputed with the next finer rule (level `2L + 1`); while the two values differ by more than 0.01 (whole data set), the fit is refined from the estimate at the finer level. At most 4 refinements are made, and refinement stops before a rule would need more than 2000 nodes per batch. When the rule after the last refinement still differs from the next finer one by more than 0.01, the fit warns. Batches of higher dimension keep the starting level. After such a fit, [`get_marginal_likelihood`](@ref) with its default `level = :auto` uses full tensor grids up to 10,000 nodes per batch instead of 2000, raises the level until the value settles and checks every batch with importance-sampling draws, so it can take longer than one evaluation of the objective. Where the draws show that the value is too low, for example because of a second mode, the sampled value is returned with a warning. With [`MCIntegrator`](@ref) the chain behind the proposal has 5000 steps by default; a warning reports when a few draws carry the whole weight of a batch.
- **`Int`** (isotropic): the same level is applied to all RE groups. Levels 1-3 are numerically stable; higher levels can exhibit cancellation in the signed logsumexp for non-Gaussian posteriors. For random effects of bounded support (`Exponential`, `Gamma`, `Beta`, `Uniform`, `truncated(...)`), keep `:auto`: an integer level can be less accurate than `Laplace`, also at higher levels, and a fit warns about it. `objective_and_gradient` and `ghq_marginal` do not warn.
- **`NamedTuple`** (anisotropic): a different level per RE group, e.g. `level = (eta_id = 3, eta_site = 2)` for a model with the random effects `eta_id` and `eta_site`. RE groups not mentioned default to level 1. Useful when different random effects are expected to need different quadrature accuracy.
- **`Vector{Int}`** (progressive refinement): runs optimization sequentially through the listed levels, warm-starting each from the previous result. For example, `level = [1, 2]` first optimizes at level 1 and then refines at level 2 starting from the level-1 estimates. This can improve stability when starting values are uncertain.

```julia
# Automatic level (default)
res = fit_model(dm, NoLimits.GHQuadrature())

# Isotropic level 3
res = fit_model(dm, NoLimits.GHQuadrature(level=3))

# Anisotropic: a level per RE group (the model above has the single group `eta`)
res = fit_model(dm, NoLimits.GHQuadrature(level=(eta=3,)))

# Progressive: start at level 1 for stability, refine at level 2
res = fit_model(dm, NoLimits.GHQuadrature(level=[1, 2]))
```

### Option Groups

| Group | Keywords | What they control |
| --- | --- | --- |
| Outer optimization | `optimizer`, `optim_kwargs`, `adtype` | Optimization over fixed effects. |
| Inner EB | `inner_optimizer`, `inner_kwargs`, `inner_adtype`, `inner_grad_tol`, `multistart_*` | Inner optimizer for the EB modes. It runs on every objective evaluation (the modes center the adaptive rule, or warm-start the reference-space mode search for bounded-support random effects) and cold-started at the optimum for `get_random_effects`, `get_loglikelihood` and the Wald and profile intervals of `compute_uq`. |
| Bounds | `lb`, `ub`, `ignore_model_bounds` | Box bounds on transformed fixed-effect parameters. |
| Node scale | `scale_fallback`, `jitter`, `max_tries`, `jitter_growth`, `adaptive_jitter`, `jitter_scale` | Node scale of a batch whose `-H` at the EB mode is not positive definite (random effects with support on the whole real line). `:prior` (default) uses the prior-centered rule for that batch. `:jitter` keeps the nodes at the mode and scales them by `(-H + jI)^{-1}`, with the jitter `j` from the jitter keywords, which have the meaning they have in [`Laplace`](laplace.md). `:gauss_newton` scales them by the Gauss-Newton curvature plus the prior precision, the curvature `FOCEI` uses, with the same jitter if that is not definite either. If no jittered matrix factorizes, both use the prior covariance (Gaussian random effects only) and otherwise the prior-centered rule. The change of variables `b = b* + S z` is exact for every invertible `S`, so only the accuracy of the rule changes; the level-1 value of such a batch is no longer the Laplace approximation. |
| Start | `laplace_start` | First fit `Laplace` with the same optimizer, inner options, bounds, constants, penalty and start, and start the quadrature fit from its estimate (default `false`). If the Laplace fit fails or ends at a non-finite objective, the given start is used. `get_notes(res).laplace_start` holds `used`, `laplace_objective` and `laplace_iterations`. With `Multistart` each start has its own Laplace fit; with `level = :auto` or a vector `level` it runs once, before the first level. Skipped for `level = 1` and with mini-batching. It can help ODE models whose quadrature fit does not reach the optimum from the given start. When the Laplace estimate is close to the quadrature optimum, the quadrature optimizer may stop after one or two iterations and report that it did not converge. |

The default outer optimizer is `OptimizationOptimJL.LBFGS(m = 20, linesearch = LineSearches.BackTracking(maxstep = 1.0))`. The default inner optimizer is [`NewtonInner(x_abstol = 1e-8)`](@ref NewtonInner), as for `Laplace`; see the [Laplace](laplace.md) page for the inner options.

For models with an ODE, a tighter ODE tolerance than the default (`abstol = 1e-8`, `reltol = 1e-6`), for example `fit_model(dm, GHQuadrature(); ode_kwargs = (; reltol = 1e-8))`, reduces the number of fits that end as not converged.

!!! note "Inner optimization during fitting"
    Like `Laplace`, `GHQuadrature` solves the EB modes on every objective evaluation; they center the adaptive rule for random effects supported on the whole real line, and warm-start the reference-space mode search for bounded-support random effects. The modes are solved once more, cold-started, at the optimum for `get_random_effects`.

## Accessing Results

```julia
theta_u    = get_params(res; scale=:untransformed)
theta_t    = get_params(res; scale=:transformed)
obj        = get_objective(res)
converged  = get_converged(res)
re         = get_random_effects(res)   # empirical Bayes mode estimates
ll         = get_loglikelihood(res)   # sparse-grid marginal log-likelihood
```

## Numerical Stability

The Smolyak weights alternate in sign at higher levels (inclusion-exclusion construction). When the integrand is not well approximated by the Gaussian reference of the rule, the positive and negative contributions can nearly cancel, producing a numerically small or negative result from the signed logsumexp. When the signed sum of a batch is not positive and finite, that batch falls back to the single-node level-1 rule (weight 1, so it cannot be negative; under the adaptive rule its value is the Laplace approximation), and a warning is emitted once. This applies to adaptive and prior-centered batches alike. The batch log-likelihood is `-Inf` only if the level-1 value is not finite either.

A positive signed sum can be inaccurate as well, and with several random effects per batch the error need not decrease monotonically in the level. After a fit with an integer `level` or with `level = :auto`, and at least one batch with two or more random effects, the marginal log-likelihood at the estimate is recomputed with the next finer rule (`level + 2`, for `:auto` the rules of `L + 2`); a warning is emitted when the two differ by more than 0.5, or when a batch uses the level-1 fallback at the estimate. The values and the fallback batches are stored in `get_notes(res).rule_check`.

Practical guidance:

- Levels 1-3 are numerically stable for most NLME models with moderate data.
- If instability appears at level 2, try `level = [1, 2]` (progressive refinement) to reach a better starting region first.
- If instability persists, fall back to `Laplace`, which avoids this issue by design.
- For heavily non-Gaussian posteriors, `MCEM` or `SAEM` may be more appropriate.

## Serialization

```julia
using SciMLBase

res_threads = fit_model(dm, NoLimits.GHQuadrature(level=2); serialization=EnsembleThreads())
```

## Likelihood Weights

With `DataModel(...; likelihood_weights = :v)` the quadrature integrates the weighted integrand of [Conditional-Likelihood Weights](../data-model-construction.md#Conditional-Likelihood-Weights), and the adaptive rule is centered at its mode. `sample_random_effects` draws from the Laplace approximation of the unweighted conditional posterior at `θ̂`, and Wald intervals default to the sandwich covariance.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [MCEM](mcem.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
