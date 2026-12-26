# Wald

The Wald method is the most widely used approach to uncertainty quantification for maximum likelihood and related estimators. It approximates the log-likelihood surface as locally quadratic at the optimum, yielding a Gaussian approximation to the sampling distribution of the parameter estimates. This approximation is computationally inexpensive and accurate when the model is well-identified and the sample size is adequate.

In NoLimits.jl, Wald UQ is accessed via `compute_uq(...; method=:wald)`. It constructs an approximate variance-covariance matrix for eligible fixed-effect coordinates and reports `estimate ± z * SE` intervals on the transformed scale, back-transformed exactly for coordinates whose transform is monotone. Draws from the implied Gaussian distribution are also returned and cover the remaining coordinates.

For visualization of Wald-based densities, closed-form curves are used when available:

- **Transformed scale:** Normal distribution (closed form).
- **Natural scale:** Normal for identity-scale coordinates; LogNormal for log-scale coordinates; LogitNormal (rescaled to the bounds) for logit-scale coordinates.
- **Other cases:** draw-based kernel density estimation (KDE) is used as a fallback.

## Applicability

Wald UQ is supported for results from the following estimation methods:

- Fixed-effects fits: `MLE`, `MAP`, `Pooled`, and `PooledMap`
- Mixed-effects fits: `Laplace`, `FOCEI`, `MCEM`, `SAEM`, `GHQuadrature`, and `VEM`

## Minimal Usage

```julia
using NoLimits

uq = compute_uq(
    res;
    method=:wald,
    level=0.95,
    vcov=:hessian,
    n_draws=2000,
)
```

## Covariance Choice

The `vcov` argument selects the variance-covariance estimator.

- `vcov=:hessian`: computes the covariance as the inverse of the observed information (Hessian) matrix. This is the standard choice when the model is correctly specified.
- `vcov=:sandwich`: computes the sandwich (robust) covariance estimator, which provides consistent standard errors even under mild model misspecification. They are too small with few individuals. An `extra_objective` of the fit is counted as a penalty: it enters the Hessian but not the scores, so the standard errors are too small when it stands for data, and `compute_uq` warns.
- `vcov=:cr2` and `vcov=:cr3`: sandwich estimators corrected for the leverage of each batch, for fits with few individuals (see [Few Individuals](#Few-Individuals)).
- `vcov=:auto` (default): `:sandwich` when the `DataModel` has `weights` or `likelihood_weights` (the inverse Hessian of a weighted objective is not a covariance estimate), `:hessian` otherwise.

```julia
uq_hessian = compute_uq(res; method=:wald, vcov=:hessian, n_draws=1000)
uq_sandwich = compute_uq(res; method=:wald, vcov=:sandwich, n_draws=1000)
```

The sandwich treats the `weights` of a `DataModel` as sampling weights. If a weight counts identical individuals, the sandwich standard errors are too large (see [Batch Weights](../data-model-construction.md#Batch-Weights)).

### Few Individuals

With few individuals the sandwich standard errors are too small. A batch of individuals that share random effects (usually one individual) pulls the estimate towards itself, so its score at the estimate is smaller than at the true parameters. `vcov=:cr2` and `vcov=:cr3` correct each score for the leverage of its batch. With the gradient ``g_b`` and the Hessian ``H_b`` of the negative log-likelihood of batch ``b`` on the transformed scale, ``A = \sum_b H_b = L L^\top`` and ``M_b = L^{-1} H_b L^{-\top}``, the covariance is

```math
V = c \sum_b \psi_b \psi_b^\top, \qquad \psi_b = -L^{-\top} (I - M_b)^{-p} L^{-1} g_b,
```

with ``p = 1/2, c = 1`` for `:cr2` [the correction of clustered linear regression, [Pustejovsky and Tipton 2018](https://doi.org/10.1080/07350015.2016.1247004)] and ``p = 1, c = (N - 1)/N`` for `:cr3`, a one-step version of the jackknife over the ``N`` batches. Eigenvalues of ``M_b`` above 0.95 are set to 0.95, because a batch that alone identifies a parameter has leverage 1. The intervals use quantiles of the t distribution with ``N - 1`` degrees of freedom.

If the log-likelihoods are quadratic with fixed Hessians and the model is correct, `:cr2` is unbiased as long as no eigenvalue is cut, and `:cr3` is unbiased when all batches have the same Hessian. For nonlinear mixed-effects models both statements hold only approximately. `:cr3` is the more cautious choice, in particular for an effect that rests on a small group of individuals. Neither repairs the bias of the estimates themselves, for example of variances estimated from few individuals.

Both options are available for `MLE`, `Laplace`, `FOCEI` and `GHQuadrature` fits. They throw an error for other methods, for fits with weights, a penalty or an `extra_objective`, and when the Hessian is not positive definite. The diagnostics report the degrees of freedom (`df`) and the largest leverage before the cut (`max_leverage`). The Wald density plots and the natural-scale covariance still use the normal approximation.

```julia
uq_cr2 = compute_uq(res; method=:wald, vcov=:cr2)
```

## Numerical Robustness Controls

When the Hessian is poorly conditioned - for example, because the log-likelihood surface is locally flat along certain parameter directions - the following controls can improve numerical stability:

- `pseudo_inverse`: use the Moore-Penrose pseudo-inverse when direct matrix inversion is numerically unstable.
- `hessian_backend`: choose the differentiation strategy - `:auto`, `:forwarddiff`, `:ad_gradient`, or `:fd_gradient`. `:auto` uses `:forwarddiff` for `MLE`, `MAP`, `Pooled`, `PooledMap` and `GHQuadrature` fits and `:ad_gradient` otherwise.
  - `:ad_gradient` is the exact Hessian of the Laplace or FOCEI marginal likelihood, for `Laplace` and `FOCEI` fits and for the Laplace or FOCEI approximation of `MCEM`, `SAEM` and `VEM` fits. It includes the dependence of the empirical Bayes modes on the parameters [vandebeek2026exact, vandebeek2026adjoint](@cite) and has no step size. `vcov=:hessian` and `vcov=:sandwich` both use it. The first call for a model takes longer than with `:fd_gradient`, because it compiles higher-order derivatives.
  - `:fd_gradient` takes finite differences of the exact marginal gradient, with the modes re-solved at every evaluation. `:auto` uses it for a `Distributions.Laplace` outcome, whose marginal likelihood is only piecewise smooth, and, with a message, where the exact Hessian is not available: for random effects whose density has an edge or a kink (`Gamma`, `Beta`, `Exponential`, `Uniform`, truncated and `Distributions.Laplace` ones), with `use_hutchinson=true` or `use_trace_logdet_grad=false`, or when a derivative is not finite or an ODE solve fails with the additional derivatives.
  - `:forwarddiff` is rejected with an `ArgumentError` for these fits: automatic differentiation of the objective holds the modes fixed, so the standard errors would be wrong.
- `fd_abs_step`: absolute step size of `:fd_gradient`.
- `fd_rel_step`: relative step size of `:fd_gradient`.
- `fd_max_tries`: maximum number of retry attempts for finite-difference gradient and Hessian evaluations. `GHQuadrature` with `vcov=:sandwich` uses these three settings for its batch scores too.

```julia
uq_robust = compute_uq(
    res;
    method=:wald,
    pseudo_inverse=true,
    hessian_backend=:fd_gradient,
    fd_abs_step=1e-4,
    fd_rel_step=1e-3,
    fd_max_tries=8,
    n_draws=1500,
)
```

A fixed effect that the data do not determine gives a singular Hessian, and `compute_uq` stops with an error that names the parameters. If rounding errors or an estimate that is not exactly at the optimum leave a little curvature in such a direction, it returns very large standard errors instead. With `pseudo_inverse=true` it returns a covariance in which these directions have a very large variance on the transformed scale. For `vcov=:sandwich` this holds only where the curvature is zero up to rounding errors; otherwise the standard errors can be far too small, and a warning recommends `vcov=:hessian`. On the natural scale, the variances of the undetermined entries of a covariance matrix and all intervals of this matrix are `NaN`. A warning and the diagnostics (`undetermined_covariance`) name the entries, and the standard errors of the other entries come from the delta method. With `vcov=:cr2` or `vcov=:cr3`, all natural-scale variances of this matrix are `NaN`. When a matrix has such an entry, another entry counts as undetermined too if the directions without curvature (below `1e-8` of the largest, after scaling) add more than 1 % to its variance. Simplify the random effects in this case, for example with a diagonal matrix.

### Hessian That Is Not Positive Definite

A Wald covariance exists only at an interior local minimum of the objective. When the Hessian at the estimate has a negative eigenvalue, for example because the fit stopped early or a random-effect standard deviation was estimated near zero, `compute_uq` reports `NaN` for the standard errors, covariances, intervals and draws of the parameters affected by that direction. The other parameters keep finite values. `compute_uq` warns on every call and names the affected parameters, and the diagnostics list them as `indefinite_parameters`. This applies to `vcov=:hessian` and `vcov=:sandwich`. Check the convergence of the fit, or use the profile or MCMC-refit backend for these parameters.

The decision is made on the Hessian ``H`` after scaling, ``H_{ij} / (d_i d_j)`` with ``d_i = \sqrt{|H_{ii}|}`` (at least 1 for coordinates without units, such as log- and logit-scale ones), so it does not depend on the units of the parameters:

- An eigenvalue below ``-10^{-6}`` times the largest absolute eigenvalue counts as negative. A negative eigenvalue closer to zero is numerical noise of a flat direction; its absolute value is used, which gives a large finite standard error.
- A parameter is affected when its squared loading on the eigenvector of a negative eigenvalue exceeds 1 % of the largest one, or when that direction contributes more than 1 % of its variance (for the sandwich, 1 % of its standard deviation), computed with the absolute eigenvalues.
- On the natural scale, an entry of a structured parameter (such as a covariance matrix or a probability vector) is `NaN` when it depends on an affected transformed coordinate.

A positive definite covariance matrix is returned as computed. When rounding errors make a projection to a positive semi-definite matrix necessary, this is reported in the diagnostics (`vcov_projected`). The projection and the eigenvalues in the diagnostics (`vcov_min_eig_raw`, `vcov_min_eig_used`, `vcov_min_eig_rel`) refer to the matrix scaled to unit diagonal, so they do not depend on the units of the parameters.

The Wald interval assumes an interior estimate. A coordinate whose estimate lies on a finite bound (of the model or of the fit's `lb`/`ub`) is listed in the diagnostics as `at_bound` with a warning. Its interval is not clipped and is not valid there, and the intervals of parameters correlated with it are affected as well; use the profile backend instead. A `:log` or `:logit` coordinate with a transformed-scale standard error above 10 (for example a random-effect standard deviation estimated near zero; with `vcov=:sandwich`, the standard error from the Hessian counts as well) is listed as `at_support_boundary`; its natural-scale variance is reported as `NaN`, while its interval keeps the closed-form transformation of the transformed-scale interval.

The `Laplace`, `FOCEI` or `GHQuadrature` objective of a model with a `Distributions.Laplace` outcome is piecewise smooth, and the estimate can lie on a kink, where the gradient of the objective jumps and no Hessian exists. The coordinates in which the gradient jumps at the estimate are listed in the diagnostics as `at_kink` with a warning. Their standard errors depend on how the Hessian is computed (`hessian_backend`, finite-difference step) and are not valid, and those of correlated parameters are affected; use the profile backend (`MLE`, `MAP`, `Laplace` and `GHQuadrature` fits) or the MCMC-refit backend instead.

The log-likelihood of an `MLE`, `MAP`, `Pooled` or `PooledMap` fit with a `Distributions.Laplace` outcome is piecewise linear in the location, so its Hessian holds no information about it. Each such observation, also as a component of a `product_distribution`, enters the Hessian with its Fisher information instead, ``1/b^2`` for the location and for the scale ``b``; other outcomes, priors, `penalty` and `extra_objective` enter with their Hessian. These standard errors assume that the errors are Laplace distributed: for another distribution, their density at zero differs from ``1/(2b)``. `vcov=:sandwich`, `:cr2` and `:cr3` allow for correlation within individuals but use the same Hessian, so they do not repair this, and `compute_uq` warns. A Laplace distribution inside another distribution, such as a truncated, censored, mixture or hidden Markov outcome, is not recognized; use the profile backend for it.

## MCEM/SAEM Approximation Controls

For fits obtained with `MCEM` or `SAEM`, the marginal likelihood is not available in closed form, so the Hessian cannot be computed directly from the EM objective. By default these fits provide the observed Fisher information estimated with Louis' identity from posterior draws of the random effects, computed at the first Wald call (`louis = :deferred` for SAEM and MCEM, see [SAEM](../estimation/saem.md) and [MCEM](../estimation/mcem.md)), and the Wald backend uses it (`approximation_method = :louis`); with `vcov = :sandwich` the meat is built from the per-batch expected scores. Penalty and `extra_objective` terms of the fit are added to it. The diagnostics report the estimated relative Monte Carlo error of each standard error as `louis_se_mc_rel`. When one exceeds 10 %, or when a standard error with an estimated error between 5 and 10 % disagrees with the curvature of the Laplace marginal likelihood by more than 15 % (computed with the information, see [SAEM](../estimation/saem.md)), `compute_uq` warns and uses the marginal Hessian described next instead, unless that Hessian is not positive definite or numerically singular at the estimate, in which case it keeps the Louis information and warns. Otherwise, or when `re_approx`, `re_approx_method`, `constants` or `constants_re` is passed explicitly, the Wald backend uses a random-effects approximation method during the Hessian evaluation. For an SAEM fit with `anneal_to_fixed` this Hessian is that of the declared model, in which the annealed random effects keep their declared prior, not of the collapsed model the fit represents; refit the collapsed model for final standard errors (see [Uncertainty Quantification of Annealed Fits](../estimation/saem-advanced.md#Uncertainty-Quantification-of-Annealed-Fits)).

- `re_approx=:auto` (the default) selects `FOCEI`, or `Laplace` when an outcome distribution has no closed-form Fisher information (for example hidden-Markov outcomes). `re_approx=:focei` and `re_approx=:laplace` select one explicitly.
- `re_approx_method` allows passing an explicit `Laplace` or `FOCEI` instance for finer control.

The approximation used is stored as `approximation_method` in the diagnostics of the result.

```julia
if @isdefined(res_saem) && res_saem !== nothing
    uq_saem = compute_uq(
        res_saem;
        method=:wald,
        re_approx=:laplace,
        n_draws=800,
    )
end

if @isdefined(res_mcem) && res_mcem !== nothing
    uq_mcem_custom = compute_uq(
        res_mcem;
        method=:wald,
        re_approx_method=NoLimits.Laplace(; multistart_n=0, multistart_k=0),
        n_draws=800,
    )
end
```

### Choosing `n_draws`

The `n_draws` parameter controls the number of Monte Carlo samples drawn from the Wald Gaussian approximation. These draws are used for draw-based summaries (accessible via `get_uq_draws`) and for the parts of the natural-scale covariance matrix that have no closed form. Intervals of identity-, log- and logit-scale coordinates, and the natural-scale variances and covariances of identity- and log-scale coordinates and of the eigenvalue slots of a structured `RealLiePSDMatrix`, are computed in closed form and do not depend on `n_draws` or on the seed. Natural-scale intervals of structured parameters (`ProbabilityVector`, `DiscreteTransitionMatrix`, `ContinuousTransitionMatrix`, `RealPSDMatrix`, and `RealLiePSDMatrix` without `blocks` or `fix_eigenvalues`) are quantiles of the draws. `RealDiagonalMatrix` entries are log-scale coordinates and have closed-form intervals. The same holds for the slots of a block-structured `RealLiePSDMatrix` (with `blocks` or `fix_eigenvalues`): an eigenvalue slot is ``\exp(2\mu)`` of its own coordinate ``\mu`` (the log of the square root of the eigenvalue) and a rotation slot is its own rotation coefficient, so their intervals and variances are closed forms (lognormal and normal). Slot ``k`` is the eigenvalue attached to the ``k``-th eigenvector of the block in the fitted parameterization, not the ``k``-th smallest eigenvalue, and the rotation coefficient is not reduced modulo ``\pi``; profile intervals of these slots are the images of the transformed endpoints in the same way.

Importantly, `n_draws` does not affect the transformed-scale covariance matrix itself (`get_uq_vcov(...; scale=:transformed)`), which is derived directly from the Hessian or sandwich calculation.

Guidelines for setting `n_draws`:

- **Lower values** (e.g., a few hundred): faster computation, but with greater Monte Carlo variability in the draw-based quantities (intervals of structured parameters, natural-scale variances of logit-scale and structured coordinates, `get_uq_draws`, density plots).
- **Higher values** (e.g., several thousand): more stable draw-based quantities at the cost of additional computation.

A model whose free parameters are all identity-, log- or logit-scale scalars has intervals that do not change with `n_draws`.

The value `n_draws=800` used in examples above represents a practical middle ground for interactive exploration. For final reporting with structured parameters, it is advisable to increase `n_draws` and verify stability by rerunning with a different `rng` seed.

For density visualization via `plot_uq_distributions`, the distinction between closed-form and draw-based densities becomes relevant:

- Identity-, log- and logit-scale coordinates use closed-form Normal, LogNormal or LogitNormal density curves, independent of `n_draws`.
- Coordinates requiring nontrivial inverse transforms (e.g., PSD matrix elements parameterized via `:cholesky` or `:expm`) rely on draw-based KDE, making the draw count important for plot quality.

## Parameter Inclusion Rules

Wald UQ is computed only on the subset of free fixed-effect coordinates that are eligible for uncertainty calculation.

A coordinate is excluded when:

- its fixed effect is held constant via `constants`,
- its parameter block has `calculate_se=false`, or
- an `SAEM` or `MCEM` fit ended at a limit of its scale, such as a mean of 0 with `scale = :log` (`get_notes(res).at_limit`). It is held there, and the standard errors of the other parameters are conditional on it.

If no eligible coordinates remain after exclusion, Wald UQ raises an error.

Wald and profile UQ hold a block with `calculate_se = false` at its estimate, so the standard errors and intervals of the other parameters are conditional on that block, not marginal. A conditional standard error is never larger than the marginal one, and it is smaller when the parameter is correlated with the held block. `compute_uq` names the held blocks in an `@info` message. Covariance blocks have `calculate_se = false` by default, so the standard errors of a mixed-effects model with a `RealPSDMatrix` are conditional on that matrix unless it is set to `calculate_se = true`. Marginal standard errors over learned-function blocks would need the Hessian over all their coefficients, which is costly.

```julia
fe = @fixedEffects begin
    a = RealNumber(0.2, calculate_se=true)                 # included
    b = RealNumber(0.1, calculate_se=false)                # excluded
    sigma = RealNumber(0.3, scale=:log, calculate_se=true) # included
end

uq = compute_uq(res; method=:wald, constants=(; a=0.2))
```

In this example, `a` is also excluded because it is fixed by `constants`, leaving only `sigma` in the UQ computation.

## Fit-Kwarg Forwarding

`compute_uq(...; method=:wald)` accepts overrides for fit-related settings that may differ from those used during the original estimation:

- `constants`
- `constants_re`
- `penalty`
- `ode_args`, `ode_kwargs`
- `serialization`
- `rng`

When these are omitted, the values stored from the original fit are used, except `rng`, which defaults to `Xoshiro(42)`.

## Returned Quantities

Wald UQ returns a `UQResult` with backend `:wald`. The full set of accessor functions is shown below.

```julia
backend = get_uq_backend(uq)                 # :wald
source = get_uq_source_method(uq)            # original fit method symbol
names = get_uq_parameter_names(uq)

est_nat = get_uq_estimates(uq; scale=:natural)
est_tr = get_uq_estimates(uq; scale=:transformed)

ints_nat = get_uq_intervals(uq; scale=:natural)
ints_tr = get_uq_intervals(uq; scale=:transformed)

V_nat = get_uq_vcov(uq; scale=:natural)
V_tr = get_uq_vcov(uq; scale=:transformed)

draws_nat = get_uq_draws(uq; scale=:natural)
draws_tr = get_uq_draws(uq; scale=:transformed)

diag = get_uq_diagnostics(uq)
```

## Where to go next

- [Uncertainty Quantification overview](index.md) - the three approaches side by side.
- [Profile likelihood](profile-likelihood.md) - the next approach.
- [Multi-Method Comparison](../tutorials/mixed-effects-multiple-methods.md) - UQ on four fits of one model.
