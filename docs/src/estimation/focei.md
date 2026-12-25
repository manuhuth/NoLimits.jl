# FOCEI

First-Order Conditional Estimation with Interaction (FOCEI) is a workhorse algorithm for
nonlinear mixed-effects models, introduced by [lindstrom1990nonlinear](@citet) and analyzed
in the pharmacometric setting by [wang2007derivation](@citet). Like the
[Laplace](laplace.md) approximation, FOCEI integrates out the random effects through a
second-order expansion of the log-joint density around each individual's empirical Bayes
(EB) mode. The two methods differ only in how the inner curvature (the negative Hessian of
the log-joint) is formed.

## How FOCEI Differs from Laplace

The Laplace marginal-likelihood approximation requires the negative Hessian of the
individual log-joint with respect to the random effects, evaluated at the EB mode. FOCEI
replaces this exact Hessian with the **expected-information (Gauss-Newton) form**

```math
H_i(\theta) \;=\; \sum_{j} J_{ij}^{\top}\, \mathcal{I}(\phi_{ij})\, J_{ij} \;-\; \nabla_{\eta}^2 \log p_\eta(\hat\eta_i \mid \theta),
```

where ``J_{ij} = \partial \phi_{ij}/\partial \eta`` is the first-order Jacobian of the
outcome-distribution parameters ``\phi_{ij}`` with respect to the random effects, and
``\mathcal{I}(\phi_{ij})`` is the closed-form Fisher information of the outcome family.

This has two consequences:

- The per-subject curvature drops from **second-order to first-order** automatic
  differentiation, which is more numerically stable. It does not make a fit faster in general:
  with few random effects, a `FOCEI` fit often takes longer than a `Laplace` fit.
- The data term of the curvature is **positive semidefinite by construction**. With `Normal`,
  `MvNormal`, `LogNormal` and `MvLogNormal` random effects the whole curvature is therefore
  positive definite, avoiding the Hessian stabilization that the exact Laplace path may require.
  The prior term of other densities can be negative (for example of a `TDist` far from its
  center), so there the curvature can be indefinite.

The `interaction` flag controls whether the dependence of dispersion-type parameters
(e.g. a residual-error standard deviation) on the random effects is retained:

- `interaction=true` (default) - full FOCEI; the interaction between random effects and
  the residual model is kept.
- `interaction=false` - FOCE; dispersion-type parameters are evaluated at the random-effects
  prior mean ``m_i(\theta)``, location-type parameters at ``\eta``. This defines the FOCE
  log-joint
  ```math
  \log f_i^{\mathrm{FOCE}}(\eta) = \sum_j \log p\bigl(y_{ij} \mid \phi^{\mathrm{loc}}_{ij}(\eta),\, \phi^{\mathrm{disp}}_{ij}(m_i(\theta))\bigr) + \log p_\eta(\eta \mid \theta),
  ```
  and the EB mode, the conditional log-likelihood term of the marginal approximation and the
  curvature (the rows of ``J_{ij}`` for dispersion parameters are zero) are all taken from it.
  The objective therefore cannot improve by inflating the dispersion at the prior mean. The
  prior mean is the mean of each random-effect distribution (for `LogNormal(μ, σ)`, which is
  expanded on the log scale, it is `exp(μ)`); FOCE raises an `ArgumentError` when it is not finite, for example for a
  `Cauchy` random effect. Families without a dispersion parameter (`Poisson`, `Bernoulli`,
  `Binomial`, `Geometric`, `Exponential`, `Gamma`, `Beta`) give the same result under FOCE
  and FOCEI. A residual model whose dispersion depends on the random effects (for example a
  proportional error on the individual prediction) is evaluated at the prior-mean prediction
  under FOCE, so its estimates can differ from FOCEI and Laplace; use FOCEI for such models.

`LogNormal` and `MvLogNormal` random effects are expanded on the log scale, as in
[`Laplace`](laplace.md). Objective values and estimates of models with such effects therefore
differ from versions up to 0.4.0, which expanded them on the natural scale.

## Supported Outcome Families

FOCEI requires a registered closed-form Fisher information for each outcome distribution.
The supported families are:

`Normal`, `LogNormal`, `Laplace`, `Cauchy`, `Exponential`, `Poisson`, `Bernoulli`,
`Binomial`, `Geometric`, `Gamma`, `Beta`, and `MvNormal`.

An `MvNormal` outcome with isotropic (`MvNormal(μ, σ^2 * I)`) or diagonal (`MvNormal(μ, Diagonal(s))`)
covariance costs O(k) per observation of dimension k. For a dense covariance the expected
information grows like k⁴; it is accepted up to dimension 32, and above that `fit_model` raises
an error that points to Laplace.

!!! warning "Unsupported outcome models"
    Hidden Markov / Markov outcome models and any distribution without a registered Fisher
    information are **not** supported by FOCEI. Use the [Laplace](laplace.md) approximation
    for those models - it makes no closed-form-information assumption.

## Applicability

- Requires a model with random effects.
- With every fixed effect in `constants`, `fit_model` evaluates the objective at those values
  without optimizing; [`evaluate_objective`](@ref) returns that value directly.
- The outcome distribution must be one of the supported families above.
- For a random effect on a lag time use [SAEM](saem.md); [Laplace](laplace.md) describes why.
- EB modes on or near the support edge of a bounded univariate random effect (for example
  `Exponential` or a `truncated` distribution) use the one-sided approximation described
  under [Modes on the Support Edge](laplace.md#Modes-on-the-Support-Edge), with the FOCEI
  curvature in place of the exact Hessian. `Gamma`, `Weibull` and `Beta` random effects are treated as
  described under [Power Densities at a Support Edge](laplace.md#Power-Densities-at-a-Support-Edge).
- Simplex-valued random effects (`MvLogitNormal`, `Dirichlet`) are integrated in their
  additive-log-ratio coordinates, as in [Laplace](laplace.md). With `interaction = false` the
  dispersion parameters are evaluated at the centre of these coordinates (the mean of the
  inner normal for `MvLogitNormal`, the log-ratios of the prior mean for `Dirichlet`).
- For a `Distributions.Laplace` outcome, whose log-density is piecewise linear in the location,
  [Laplace](laplace.md) uses the Fisher-information curvature of FOCEI as well, so both methods
  have the same objective: the exact data Hessian is 0 for a prediction that is linear in the
  random effects and one-sided at a kink. [`get_marginal_likelihood`](@ref) and
  [GHQuadrature](ghquadrature.md) use the same curvature to scale their quadrature rule for such
  outcomes and need a higher `level` than for smooth outcomes.
  The empirical Bayes mode of such a model typically lies on a kink of the log-joint (an
  observation with zero residual). The analytic outer gradient of FOCEI, FOCE and Laplace then
  uses the derivative of the mode along the active kinks, so it matches the objective, and
  the post-fit check of the empirical Bayes modes tests their stationarity on the active
  kinks (the gradient of the log-joint is not zero there). The objective itself is not differentiable at parameter values where the set of active kinks
  changes, and a fit can stop at such a point.

## Basic Usage

The following example fits a nonlinear mixed-effects model with a subject-level random
effect and a Normal residual model. Because the residual standard deviation `sigma` is a
dispersion parameter and the conditional mean depends on `eta`, this model exercises the
interaction term.

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @fixedEffects begin
        a     = RealNumber(1.0)
        b     = RealNumber(0.2, scale=:log)
        sigma = RealNumber(0.3, scale=:log)
        omega = RealNumber(0.4, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, omega); column=:ID)
    end

    @formulas begin
        mu = a * exp(-b * t) + eta   # nonlinear in t, conditional on eta
        y ~ Normal(mu, sigma)
    end
end

df = DataFrame(
    ID = [:A, :A, :A, :B, :B, :B, :C, :C, :C],
    t  = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    y  = [1.9, 1.2, 0.8, 2.1, 1.5, 1.0, 1.7, 1.1, 0.7],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

res = fit_model(dm, NoLimits.FOCEI())
```

To estimate without the interaction term (FOCE), use `FOCE()`, an alias for
`FOCEI(; interaction=false)`. It accepts the same keywords as `FOCEI` except `interaction`:

```julia
res_foce = fit_model(dm, NoLimits.FOCE())
# equivalent: fit_model(dm, NoLimits.FOCEI(; interaction=false))
```

## Constructor Options

Most keyword arguments of `FOCEI` match those of [`Laplace`](laplace.md): the outer
fixed-effects optimizer, the inner EB optimization, the EB multistart policy, caching (`theta_tol` is deprecated) and
bounds behave identically. Of the Hessian options, `FOCEI` takes only the jitter keywords
(`jitter`, `max_tries`, `jitter_growth`, `adaptive_jitter`, `jitter_scale`). The
Laplace-only keywords `nan_recovery`, `use_trace_logdet_grad`, `use_hutchinson` and
`hutchinson_n` are not accepted. The only addition is `interaction::Bool=true`. See the
[Laplace](laplace.md) page for the shared option groups, and the [`FOCEI`](@ref) API entry
for the complete keyword list. One difference: the check that restarts the inner multistart at a stationary point where the exact `-H` is not positive definite runs for a warm-started solve only when the solve returns the mode of the previous evaluation unchanged (as at a point held by a symmetry of the model, for example `η = 0` when the log joint density is even in `η`), since the Fisher-information curvature is positive definite at such a point and does not show it. The comparison of the objective at the tracked and at the freshly solved modes after the fit applies to `FOCEI` as well; the check for modes that split does not, because the Fisher-information log-determinant stays finite there. Near such points the Gaussian approximation is still not reliable; [`GHQuadrature`](ghquadrature.md) does not rely on it. As for `Laplace`, `adtype = AutoEnzyme()` takes the θ-derivatives of the analytic outer
gradient in reverse mode (FOCEI only, not FOCE; models with a differential equation keep forward mode). Unlike `Laplace`, `FOCEI` keeps the fixed effects that enter `@formulas` in the forward pass it shares with the random effects, so a network in the observation model still costs about (number of weights)/12 model evaluations per individual. As there, the reverse passes run on one task (#375), and a model whose random-effects distributions Enzyme cannot differentiate falls back to the forward-mode gradient with a warning. Any other backend gives the default forward-mode gradient, so `FOCEI(; adtype = AutoFiniteDiff())` gives the same result as the default.

As with `Laplace`, the **outer** fixed-effects optimizer defaults to
`OptimizationOptimJL.LBFGS(m = 20, linesearch = LineSearches.BackTracking(maxstep = 1.0))`, and the outer
problem is preconditioned by default (`precondition=true`). A second-order outer optimizer gets the
exact Hessian of the FOCEI objective, as for `Laplace`. The inner EB optimization defaults
to the Gauss-Newton variant of [`NewtonInner`](@ref),
`NewtonInner(curvature = FisherInformationCurvature(true), x_abstol = 1e-8)`, which uses the
same Fisher-information curvature as the FOCEI approximation and needs first-order AD only. A
stalled Newton solve continues on the LBFGS path; LBFGS as the inner optimizer is opt-in via
`inner_optimizer`. If you switch the outer optimizer to NLopt, note that NLopt interprets
`optim_kwargs.maxiters` as a cap on the number of function *evaluations* (`maxeval`);
reaching it yields `retcode = MaxIters` (reported as not converged).

Mini-batching over random-effect batches is a wrapper around the method:
`fit_model(dm, MiniBatch(FOCEI(); schedule = 8))`. See [Mini-batching](minibatch.md).

```julia
using NoLimits
using Optimization
using OptimizationOptimJL
using OptimizationNLopt
using LineSearches

method = NoLimits.FOCEI(;
    interaction=true,
    optimizer=NLopt.LN_BOBYQA(),
    optim_kwargs=(maxiters=1000,),
    adtype=Optimization.AutoForwardDiff(),
    inner_grad_tol=:auto,
    multistart_n=50,
    multistart_k=10,
)
```

## Accessing Results

FOCEI fits expose the standard accessor interface, including empirical Bayes estimates of
the random effects and the FOCEI-approximated marginal log-likelihood.

```julia
theta_u = get_params(res; scale=:untransformed)
obj     = get_objective(res)
ok      = get_converged(res)

re_df   = get_random_effects(res)
ll      = get_loglikelihood(res)   # conditional log p(y | η̂, θ̂); see get_marginal_likelihood
```

Residual diagnostics (quantile, PIT, raw, Pearson and log-score residuals) are available
through [`get_residuals`](@ref) and the residual-plot functions; see
[Plotting](../plotting/index.md). Conditional weighted residuals (CWRES)
[hooker2007conditional](@cite) are not implemented.

## Uncertainty Quantification

Wald confidence intervals from the inverse observed-information matrix are available for
FOCEI fits through [`compute_uq`](@ref); see
[Uncertainty Quantification](../uncertainty-quantification/index.md).

## Likelihood Weights

With `DataModel(...; likelihood_weights = :v)` FOCEI and FOCE scale the expected information and the score of each observation by its individual's weight and maximize the weighted marginal likelihood of [Conditional-Likelihood Weights](../data-model-construction.md#Conditional-Likelihood-Weights). The empirical Bayes modes are modes of the weighted integrand; `sample_random_effects` draws from the Laplace approximation of the unweighted conditional posterior at `θ̂`, and Wald intervals default to the sandwich covariance.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [GH Quadrature](ghquadrature.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
