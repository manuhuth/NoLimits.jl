# Changelog

## Unreleased

### Breaking

- `RealLiePSDMatrix` (`:lie` scale): the eigenvalue coordinates of the transformed vector
  are now `μ = log(eigenvalue) / 2`, the logs of the square roots of the eigenvalues
  (`Σ = exp(A) diag(exp(2μ)) exp(A)ᵀ`), instead of the log-eigenvalues. This scales them
  like the log-diagonal of a Cholesky factor and reduced optimizer iterations in
  benchmarks. Transformed-scale values of Lie blocks change (eigenvalue slots are halved):
  transformed-scale `lb`/`ub`, transformed-scale UQ output, and transformed-scale MCMC and
  VI draws of structured Lie blocks. Fits saved with earlier versions store both scales;
  their transformed values and structured-Lie chains use the old coordinates. Natural-scale
  values, eigenvalue bounds, `fix_eigenvalues`, the `log_eigenvalues` keyword of the direct
  constructor (still the log of the eigenvalue) and natural-scale results are unaffected.

- Event rows that use the NONMEM columns `ADDL` or `SS` without `addl_col`, `ii_col` and `ss_col` in
  `DataModel` stop with an error, also when an old saved fit is loaded with such data (#753).
- A random-effect distribution that names a signal, a node or an outcome of the model is an error.
  A global variable of the same name was used without a message (#753).

### Changes

- New scale `RealPSDMatrix(...; scale = :cholesky_sinh)`: a Cholesky factor whose diagonal is close to linear in its
  coordinate below `sinh_width` (default 0.1) and logarithmic above it, so a vanishing standard deviation is reached in few
  steps. The default scale stays `:cholesky`.
- `Laplace` and `FOCEI` check the random-effect covariances after the solve, on every covariance scale and for diagonal
  covariances and scalar standard deviations. A fit that stopped at a standard deviation far too small, or at a Cholesky factor
  with a diagonal entry that wants to change its sign, goes on with that entry moved away from zero (at most three times).
  Estimates of such fits change.
- `Laplace` and `FOCEI` with 5 or more correlated random effects compile much faster: with 6 effects the first fit
  needed 7 minutes, now about 40 seconds.
- New parameter block `RealSDCorrelationMatrix`: a covariance matrix with standard deviations that are fixed
  (`fix_sds`) or bounded (`sd_lower`, `sd_upper`) and free correlations, stored as partial correlations.
- `fit_cv` takes a `Multistart` as first argument, as `fit_model` does. Every fold runs its own multistart on
  its training data and is scored with the best run. The cost is folds times starts.
- `fit_model` accepts a tuple or vector of methods, e.g. `fit_model(dm, (SAEM(), Laplace()))`. Each method
  starts from the estimate of the one before, and the result is the fit of the last one, with a record
  of all of them in `get_notes(res).method_chain`. Also in `Multistart`, `fit_cv` and `store_compiled`.
- New in `DataModel`: steady-state and additional doses with `ss_col`, `ii_col` and `addl_col`
  (#753). `ADDL = n` repeats the dose `n` times every `II`. `SS = 1` can stand on any dose row; the
  states are set to the steady state of the dose, and earlier doses, running infusions and pending
  `ADDL` doses end there. The equations must not read `t`. `SS = 2` and `AutoEnzyme()` are not
  supported. Without a steady state the log-likelihood is `-Inf`, with a warning.
- A parameter can switch an ODE (`t > T1`, `t1 < t < t2`) and has exact derivatives when `t` stands
  alone on one side of the comparison in `@DifferentialEquation`; the solver stops at the switch
  (ForwardDiff only). Before, the derivative was 0. Estimated delays such as `x(t - tau)` have
  correct first and second derivatives (#753).
- Switching times in `@DifferentialEquation` can be elements of a parameter vector (`t > T[1]`).
- `GHQuadrature` warns when an integer `level` is used with random effects of bounded support, where it
  can be less accurate than `Laplace`, and recommends `level = :auto`.
- ODE models without a closed form compile faster, with `AutoEnzyme()` several times faster, and the
  first `GHQuadrature` fit and the functions after it compile less code.
- New model types (#753):
  - mixtures of random effects (`MixtureModel`) are integrated component by component by `Laplace`,
    `FOCEI` and `GHQuadrature`, and `SAEM` and `MCEM` update mixtures of normal or log-normal
    components in closed form. Results of such models change, and fits with well-separated groups took
    1.2 to 8 times as long in test runs;
  - `LatentClass(p)`: a hidden class of each level as a random effect;
  - `CAR1(μ, σ, τ, t; noise)`: a normal outcome with autocorrelated residuals (not with `FOCE`);
  - `DataModel(...; re_correlation = (; a = (levels, K)))`: a known correlation matrix between the
    levels of a scalar normal random effect (`Laplace`, `FOCEI`, `Pooled`; Wald and profile
    uncertainty only);
  - recursions over the rows of an individual with the helpers `recursion_start` and
    `recursion_update`;
  - `censored` and `truncated` `Gamma`, `Beta`, `TDist`, `Poisson`, `NegativeBinomial` and `Binomial`
    outcomes have derivatives, so that the methods with automatic differentiation fit them
    (`FOCEI` rejects them). Before, they needed `AutoFiniteDiff()` or could not be fitted.
- `SAEM` finds the best solution more often, `MCEM` for nested random effects; seeded
  results change (#753, #754):
  - `SAEM` uses `SaemixMH(n_learned = 4)`, which also proposes all random effects of an individual
    from a normal distribution learned from the chain, and draws the shift between two grouping
    levels that enter as a sum;
  - centering of nested sums, updates for mixtures, limits and tolerances that follow the
    units of the outcome, and guards of the curvature of the numeric M-step. In `MCEM` only the
    part for nested sums has an effect by default. The default `rtol_theta`, `atol_theta` and M-step `optim_kwargs` of `SAEM` changed;
  - changed default: `SAEM` and `MCEM` no longer run a `Laplace` fit for the start values of a `MixtureModel` random
    effect. `:mixture_start` in `refinements` switches it on; without it, compare several starts;
  - `refinements = ()` and `SaemixMH(level_shift = false)` switch these parts off; `n_learned` is 0
    in a sampler that you construct yourself;
  - `SAEM(; location_step = :newton)`: one damped Newton step per iteration for the location of the
    random effects, instead of the optimizer;
  - `laplace_finish = true` (`SAEM`, `MCEM`; off by default): a final `Laplace` fit from the estimate,
    kept if the sampled likelihood is not lower;
  - a move of more than 1 on the transformed scale in one numeric M-step is taken back when the
    objective of that step is then less than 0.1 worse, and not worse than at its start (`:step_limit` in `refinements`), so that
    parameters that the data do not determine rarely run off;
  - a parameter at a limit of its scale, for example a mean of 0 with `scale = :log`, no longer
    prevents convergence, unless the likelihood rises away from the limit;
    `get_notes(res).at_limit` names it.
- `SAEM` and `MCEM` move the coefficient of a covariate effect in `@formulas`, as in `exp(μ + β * x.w + η)`,
  together with the draws of the random effect. Before, such a coefficient could stay near its start
  value when the data were precise, with `converged = true`. Results of such models change.
  This includes a covariate declared as `Covariate()` that is constant or changes only a little within the
  individuals (or the levels of the random effect), such as a body weight measured at every visit. Not used if
  more than a fifth of its variance is within them, where the usual updates are fast enough.
- This step, and the one for a typical value (`μ + η`), of `SAEM` and `MCEM` now also apply when a part of the
  sum has a name of its own (`tv = μ + β * x.w`, then `v = exp(tv + η)`, also in `let` and `begin` blocks), and
  to parameters with a `penalty`, finite bounds or a prior (`SAEMMAP`, `MCEMMAP`). The coefficients can be on
  the log or logit scale. Results of such models change.
- `MCEM` is marked as converged only when the score check of `SAEM` puts the estimate close to the
  maximum of the likelihood. Before, slow EM steps could end a fit far from the maximum with
  `converged = true`, for example with few individuals and very precise data. Such a fit now warns, and
  `get_notes(res).not_converged` gives the reason. The estimates are unchanged. Where the check gives no
  result, a right estimate can also be marked as not converged.
- The first `compute_uq` after a `Laplace` or `FOCEI` fit compiles less code, in particular for models
  with occasions, where it uses the same split of the random effects as the fit (#753).
- `GHQuadrature` gives the mean of a random effect that the model exponentiates (`cl = exp(η)`,
  `η ~ Normal(tcl, ω)`) the step size of a parameter on the log scale, so that one step no longer moves
  it by its own value. Fits can end at other points.
- New option `Laplace(second_start = true)`, off by default: a fit that did not converge is repeated
  once from a moved start, and the fit with the lower objective is returned.
  `get_notes(res).second_start` describes both fits.
- `Laplace` and `FOCEI` name the individuals whose log-density is nearly flat at the mode of the random
  effects, where the approximation can be poor, and suggest `GHQuadrature`. Messages for models with
  occasions name the levels of all grouping columns (#753).
- `Laplace` and `FOCEI` expand `LogNormal` and `MvLogNormal` random effects on the log scale, where
  their prior is Gaussian. Objective values and estimates of such models differ from older versions.
  Estimates of the random effects stay on the natural scale. For own estimators,
  `empirical_bayes_covariance` of such an effect now refers to its logarithm, while
  `complete_data_loglikelihood_hessian` still refers to the effect itself (#753).
- The default optimizer of `Laplace` and `FOCEI` ends with a second-order phase (a trust region on a
  Hessian from differences of the gradient, up to 20 parameters). Fits can end at other points (#753).
- Faster repeated `Laplace` and `FOCEI` fits (#753): for random effects inside an individual
  (occasions, items), for `FOCEI` on models without a differential equation, and for linear ODE
  models with 3 to 8 states, which are now solved in closed form, also with a stepwise covariate in a
  rate.
- `MCMC` starts the fixed effects at the values declared in `@fixedEffects` instead of at random
  values, and `get_converged` is `true` or `false` from the split R-hat (at most 1.05) and the
  effective sample size (at least 400), with a warning when a limit is missed. For one chain a message
  says that this cannot show whether the whole posterior was reached (#753).
- New sampler `MCMC(; sampler = :bayesvem)` for models with random effects, also
  `compute_uq(res; method = :mcmc_refit, mcmc_sampler = :bayesvem)`: four NUTS chains from a
  `BayesVEM` fit, with time per gradient that grows linearly with the number of individuals. The
  default sampler is unchanged (#753).
- `Multistart` runs 10 starts without screening by default, instead of screening 100 candidates for
  50 starts. A warning says when the sampled likelihoods cannot separate a run from the returned
  one (#753).
- Networks and soft trees (#753):
  - `scale_inputs(dm)` centres and scales their inputs;
  - `penalty = (; ζ = :auto)` estimates the strength of the quadratic penalty, and `:cv` chooses it by
    leaving individuals out; a penalty can also be a vector with one weight per element;
  - `Multistart` warns when network weights have no penalty;
  - faster gradients, in particular for networks in a differential equation. Seeded fits of large
    networks without a penalty can end at another optimum.
- Shorter first fit (#753): in test runs 46 instead of 68 s on average over 18 model and method
  combinations, with later fits up to a few percent slower. Installation takes 1.5 to 3.5 minutes
  longer and more memory. On Julia 1.12 or newer, functions that run once are interpreted, so
  Julia's profiler and coverage do not see them.
- New `store_compiled(dm, method)` (Julia 1.11 or newer): stores the compiled code of a model for
  later sessions (#753).
- Symbolics is no longer a dependency, so NoLimits loads faster; closed forms are detected without it.
  An expression such as `y - y` now counts as a use of `y`, so that such a state can be solved
  numerically (#747). LinearSolve 4 or 5 is a new direct dependency.
- New `vcov = :cr2` and `:cr3` in `compute_uq` for fits with few individuals: sandwich covariances
  corrected for the leverage of each batch, with t quantiles with N - 1 degrees of freedom for N
  batches. For `MLE`, `Laplace`, `FOCEI` and `GHQuadrature` fits without weights, penalty and
  `extra_objective`. In a simulation study with two models (14 and 15 parameters; a two-compartment
  PK model in closed form and a PK/PD model with differential equations), 500 data sets per
  scenario and N = 10 and 20, the 95 % intervals of `:cr2` covered 95 to 96 % (mean over the fixed
  effects) and 95 to 97 % (variance parameters), those of `:sandwich` 83 to 92 % and 83 to 90 %, and
  those of `:cr3` 97 to 99 %. Data sets with a collapsed standard deviation or without convergence
  were left out (#743).
- ODE solves use `abstol = 1e-8` and `reltol = 1e-6` when neither the model
  (`set_solver_config(model; kwargs)`) nor `ode_kwargs` sets them, instead of the OrdinaryDiffEq
  defaults `abstol = 1e-6`, `reltol = 1e-3` (#728). Estimates, objectives and simulations of
  numerically integrated models change; closed-form models are unaffected. On 17 benchmark
  problems with numerically integrated ODE models, 36 of 153 fits that converged at the new
  default ended as not converged at the old one, and FOCEI and FOCE fits were 1.7 and 1.35 times
  faster at the new default. Pass the old values through `kwargs` or `ode_kwargs` to restore the
  previous behaviour.
- ODE models without a named solver use `Tsit5()`, and the previous default pair
  `AutoTsit5(Rodas5P())` only where it is needed: for a model whose solves are stiff at the start
  values of `@fixedEffects`, and to repeat a failed solve. The first attempt gets a fifth of the
  step budget `maxiters`. Compilation and later solves are faster (19 fits: 83 instead of 111 s).
  Results of ODE models change in the last digits, and `SAEM` can take another random path.
  Gradients with `AutoEnzyme()` use the pair as before, and `alg` in `set_solver_config` selects a
  solver as before (#748).
- `SAEM` moves the mean of a random effect together with its draws in the numeric M-step while the
  step size is 1 (location step, parameter expansion as in the scale step). It applies to fixed
  effects without finite bounds that occur only in the location of normal and log-normal random
  effects, scalar and multivariate, for example `μ` in `Normal(μ, ω)`. Before, the mean moved only
  as fast as its draws, and with a small SD a fit could end far from the maximum. In 81 benchmark
  problems with 3 seeds each, the fits that end more than 20 units of -2 log-likelihood above the
  best known fit fall from 18 to 3 of 243, those above 5 units from 28 to 9 (together with the
  `SAEM` bug fixes below). A fit takes 15 % longer in the median, and more than twice as long in 6
  of 87 problems. Parameters that the data do not determine can end at more extreme values than
  before. Models with only closed-form updates now also run the M-step `optimizer` in these
  iterations. Seeded SAEM results change (#744).
- Wald standard errors of `Laplace` and `FOCEI` fits, with `vcov = :hessian` and with
  `vcov = :sandwich`, use the exact Hessian of the marginal likelihood instead of finite
  differences of its gradient (#737, #742). The same holds for `MCEM`, `SAEM` and `VEM` fits whose
  Wald covariance uses the Laplace or FOCEI approximation. The new
  `hessian_backend = :ad_gradient` is what `:auto` selects; `:fd_gradient` still selects the
  previous computation. `:auto` keeps it for a `Distributions.Laplace` outcome and, with a
  message, where the exact Hessian is not available, for example for random effects whose density
  has an edge or a kink (`Gamma`, `Beta`, `Exponential`). There is no step size to choose any
  more, and the Hessian stays accurate next to a singular covariance matrix of normal random
  effects, where the finite differences could be far off. For a model with few fixed effects in
  the observation model it takes the time of a few gradients instead of two per parameter; the
  cost grows with the square of their number. The first call for a model compiles longer.
- A fixed effect that the data do not determine could get a finite standard error made of
  finite-difference noise, for example one that acts only on an ODE state that is not observed.
  The exact Hessian is singular there: `compute_uq` stops with the error that names such
  parameters, or returns very large standard errors where rounding errors or an estimate that is
  not exactly at the optimum leave a little curvature. With `pseudo_inverse = true` it returns a
  very large variance for them (#737, #742).
- Wald `vcov = :sandwich` for `Laplace` and `FOCEI` fits computes the per-batch scores by
  automatic differentiation instead of finite differences (11 percent faster in benchmarks).
  Standard errors change by up to about 0.3 percent at the default ODE tolerances and agree to
  about 1e-6 at tight tolerances (#728).
- The search for the modes of the random effects (`Laplace`, `FOCEI`, `GHQuadrature`,
  `evaluate_objective` and the empirical Bayes estimates of the other methods) searches again when
  a solve without a previous mode ends far out in the random-effect distribution, from modes of
  other individuals and from draws. Such a mode can be a second solution that fits the data equally
  well, for example with exchanged absorption and elimination rates. Fits could end with such modes
  and report convergence (#753).
- `MCMC` with random effects takes the gradient of the likelihood in one pass per individual
  instead of one pass over all individuals per 12 sampled coordinates: with 120 individuals a
  gradient took 0.9 instead of 10.9 ms, and 120 NUTS iterations 12 to 13 instead of 81 to 87 s.
  The gradient is rounded differently, so the same seed gives another chain (#748).
- `MCIntegrator`: `n_warmup`, the length of the chain behind the proposal, is 5000 instead of 500
  by default. With several correlated random effects the short chain did not cover the posterior,
  and the log-likelihood was too low by hundreds of units without a message. A warning reports
  when a few draws carry the whole weight of a batch (#748).
- `get_marginal_likelihood` and `get_loglikelihood_quadrature` with `level = :auto` use the full
  tensor grid for several random effects up to 10 000 instead of 2000 nodes. The slowest benchmark
  problems took up to 2.7 times longer per value (#748).
- `plot_vpc` of an `MCMC` or `VI` fit draws new random effects from the fitted distribution for
  every simulated dataset, as for the other methods, so that a wrong random-effects distribution
  shows; before, it used the sampled random effects of the observed individuals. For a `Pooled`
  fit, which estimates no spread of the random effects, it uses the plug-in values instead of
  draws with the start values of the spreads (#748).
- `Multistart` ranks `Laplace`, `FOCEI`, `SAEM`, `MCEM` and `VEM` runs by the marginal
  log-likelihood at their estimates, computed by importance sampling with the same random seeds for
  all runs, instead of by the objective or, for `SAEM` and `MCEM`, by the Laplace approximation.
  Models with a simplex-valued random effect or with `re_correlation` keep the old ranking.
  With 4 starts, the run with the best `Laplace` or `FOCEI` objective was more than 1
  log-likelihood unit worse than the best run in 173 of 845 test rankings on six benchmark models; with
  the new ranking this happens in one. It takes 2 % of the time of the fits, and nothing when all runs
  end at the same estimate. The returned run and the scores in the result can change. A run whose
  objective cannot be computed at its estimate is ranked last.
  Warnings say when the approximate value prefers a run that is more than 1 worse, and when the
  objective of the returned `Laplace` or `FOCEI` run is more than 1 away from its marginal
  log-likelihood.
- `get_marginal_likelihood` and `get_loglikelihood_quadrature` with `level = :auto` check the
  quadrature with importance-sampling draws. Where the quadrature around one mode per batch misses
  part of the integral, for example with a mixture random effect, or does not settle and is clearly
  too low, they return the sampled value with a warning that gives its standard error. In 139 test fits
  of two models with a mixture random effect, 22 values were more than 1 log-likelihood unit too low
  before, by up to 13.5; the largest error is now 0.3. They also warn when the objective of a `Laplace`
  or `FOCEI` fit is more than 1 away from the result.
- `fit_cv` with `unseen_re_mode = :montecarlo` computes the log-likelihood of a test individual with
  a new random-effect level by importance sampling around its mode, with a standard error of
  about 0.05, instead of from `n_mc_samples` draws of the random-effect distribution. A warning
  counts the individuals that are still scored from the draws, such as those that share a new level. The mean over 100
  such draws was too low by more than 1 per individual on 10 of 22 benchmark problems, and by 22 on one.
- `VEM` reports `converged = false` when the quadrature rule is not accurate at the estimate;
  before, it only warned (#748). `get_notes(res).not_converged` gives the reason why a fit is not
  converged, as for `Laplace`, `FOCEI` and the other methods (#646).
- `SAEM` repeats the short score check at the returned estimate with 2 and 4 times the E-steps
  when the Monte Carlo error of its SEs exceeds 10 %, and a check without result (that error, or
  an information that is not positive definite) no longer stops the later checks or the final
  check at the estimate. Fits can stop earlier, and the converged flag can change in both
  directions. `get_notes(res).score_checks` records the outcome of every check, and
  `get_notes(res).not_converged` why the fit is not converged.
- `Multistart` results keep the parameters and notes of every start, but no longer its likelihood
  and mode caches (1.1 instead of 65 MiB for 50 starts with 400 individuals). `solution` of a
  start is the optimizer's final point instead of its solution object; `get_params` gives the
  estimates (#748).
- `fit_cv` warns about folds whose training fit did not converge, and `CVFoldResult` has a field
  `converged` (#748).
- Faster statistics in `SAEM` and `MCEM`, a faster per-batch gradient of `VEM`, a shorter search
  for the centre of a batch in `GHQuadrature` with bounded random effects, and sandwich standard
  errors of `Pooled` whose cost grows linearly with the number of individuals. Estimates of `VEM`
  and of `GHQuadrature` with bounded random effects change slightly (#748).
- `SAEM` and `MCEM` update the generator of a `ContinuousTimeDiscreteStatesHMM` without
  the numeric optimizer, from the expected numbers of jumps and the expected times in each
  state, both exact given the random effects:
  - a `ContinuousTransitionMatrix` passed directly and used nowhere else: rate i → j =
    expected jumps i → j divided by the expected time in i;
  - a generator built in `@formulas` with log rates linear in fixed effects, for example
    `exp(a + b * x + η)` or a `ContinuousTransitionMatrix` scaled by `exp(η)`: random
    effects and covariates enter as known offsets or regressors, and the fixed effects are
    updated by a Poisson regression on these statistics (closed form when every rate has
    its own parameter, a few Newton steps otherwise; no likelihood evaluation). The structure
    is detected numerically at the start of the fit; the generator must be constant within
    an individual and none of its fixed effects may be used elsewhere, bounded, penalized
    or a constant.
  Normal and Poisson emission parameters of continuous-time HMMs are updated in closed form
  as in discrete time. Compared with the numeric M-step the fits reach a higher marginal
  likelihood and need more iterations.
- New method `BayesVEM`: variational Bayes for models with random effects (#734, #740). It fits
  Gaussian distributions of the free fixed effects on their transformed scale `z` and of the
  random effects of each batch given `z` by maximizing the lower bound of `log p(y)` with the
  priors and the Jacobian of the transform. The random effects follow the parameters of their
  distribution exactly and the other fixed effects through fitted slopes, so posterior standard
  deviations of the fixed effects are close to those of MCMC on most models. They can still be too
  small, for example for weakly identified variance parameters and for networks with many weights.
  The fit starts from the empirical Bayes modes, rescales `z` to unit posterior curvature and
  doubles its number of draws (64 to 512) while the gradient of the bound on fresh draws is large.
  A fit that still depends on the draws is reported as not converged. `get_params` is the fixed
  effects at the mean of `q(z)`, `get_objective` the negative bound, and `sample_posterior` and
  `compute_uq` use draws from `q(z)`.
- `compute_uq(res; method = :importance)` for `BayesVEM` fits (#734, #740): posterior draws of the
  fixed effects weighted with their exact posterior density (importance sampling squared), with
  the log evidence `log p(y)` and its standard error. A warning says when the weights are not
  reliable (Pareto k-hat of 0.7 or more, or less than 30 % effective draws).
- New methods `SAEMMAP` and `MCEMMAP` (#733): prior-aware SAEM and MCEM that estimate the mode of
  the marginal posterior `log p(y | θ) + log p(θ)` with the fixed-effect priors of
  `@fixedEffects`. They take the keyword arguments of `SAEM`/`MCEM` and require a prior on at
  least one free fixed effect, like `MAP`. The E-step is unchanged; the natural-scale log-prior
  (no Jacobian, as in `MAP`) is added once to the M-step objective and is not scaled under
  `MiniBatch`. Parameters with a prior leave the closed-form updates and are updated numerically;
  the others keep them, and the centering of fixed effects stays on. The reported objective and
  likelihood exclude the prior; `get_notes(res).log_prior` records it. Wald UQ adds the curvature
  of the log-prior, and `Multistart` ranks the runs by the marginal log-likelihood plus the log-prior.
  `SAEM` and `MCEM` still ignore priors.
- A second-order outer optimizer of `Laplace` and `FOCEI`, for example
  `OptimizationOptimJL.NewtonTrustRegion()`, gets the exact Hessian instead of finite differences
  of the gradient (#737, #742). It is built from the modes, factorizations and derivatives that
  the gradient at the same point leaves behind. `LBFGS` stays the default optimizer (with the
  second-order end described above). `KrylovTrustRegion`
  gets products with that Hessian; before, its curvature held the empirical Bayes modes fixed. Its
  default `optim_kwargs` now include `x_abstol = 1e-8`, without which it does not stop after a
  rejected step.
- New outcome distributions `CategoricalLogits(logits)` and
  `CategoricalLogitsSequence(logits)` for categorical outcomes given by unnormalised
  log-probabilities, for example a decoder network without a final softmax. The first is
  `Categorical(softmax(logits))` for one category per row; the second scores a vector cell
  of token ids against a `(V, L)` logits matrix, one column per position. Their `logpdf`
  needs one `logsumexp` per position and builds no probability vector; on a decoder with
  100 categories a Laplace gradient took about 2.5 times less time than with
  `Categorical(softmax(...))`. `CategoricalLogits` computes its normaliser once, so
  `product_distribution(fill(CategoricalLogits(logits), L))` scores tokens that share one
  set of logits with one `logsumexp`. `simulate_data`,
  `get_residuals` and `get_loglikelihood` support both; `FOCEI` refuses them as it
  refuses `Categorical`. The documentation gains a section on text and other categorical
  sequences as outcomes (#717).
- Image and array outcomes (#719). A vector or array outcome cell may have `missing` elements: for
  `product_distribution` of univariate components, `CategoricalLogitsSequence` (padded token
  sequences) and `MvNormal` with isotropic or diagonal covariance the log-likelihood uses the
  observed elements only, in every estimator, `get_loglikelihood`, `FOCEI`'s Fisher information,
  residuals (missing raw residuals, `logscore` over the observed elements) and simulation (the
  elements stay `missing`). `DataModel` computes the masks once. A dense-covariance `MvNormal`
  refuses such cells with an error that says so; before, every partially observed cell outside
  multivariate HMMs was refused. An `MvNormal` outcome accepts a matrix or higher-rank cell and
  compares it through `vec`, which raised a `DimensionMismatch` before; residuals treat any array
  cell as multivariate. `SAEM` and `MCEM` update in closed form a scalar fixed effect shared by
  all elements of a cell: `σ` of `MvNormal(μ, σ^2 * I)`, `MvNormal(μ, Diagonal(fill(σ^2, n)))` (or
  the deprecated `MvNormal(μ, σ)`) and of `product_distribution(Normal.(m, σ))`, and the
  parameters of products of `LogNormal`, `Exponential`, `Bernoulli` and `Poisson`, with the
  formula of the scalar outcome summed over the observed elements. Before, these were in the
  numeric M-step, so estimates of models with such an outcome change. The function-approximator
  page has a new section "Images as outcomes".
- `FOCEI` handles isotropic and diagonal `MvNormal` outcomes in O(k) per observation and
  raises an error naming Laplace for a dense-covariance `MvNormal` above dimension 32 (#718).
- Vector outcomes (#711): `get_residuals` gives component residuals for a
  `product_distribution` of univariate distributions, and `summarize(dm)` pools a vector
  outcome with more than 10 components into one row.
- Network inputs (#707): a `Covariate` or `ConstantCovariate` cell may hold an array that is
  passed to a network as `NN(x, ζ)`; `DataModel` checks vector cells against the network's
  input length. Integer token ids reach a Lux `Embedding` first layer unconverted, a Lux
  `Conv` first layer gets a missing trailing batch dimension added (other ranks raise a
  `DimensionMismatch` naming the layout), and `FFNNParameters` called with a matrix raises an
  `ArgumentError` pointing to `vec`.
- `fit_model(dm, MLE(); precision = Float32)` (also `MAP`) evaluates the objective and its
  gradient in Float32 for models without random effects and without a `@DifferentialEquation`
  block: parameters, network weights (Lux, SimpleChains, `FFNNParameters`), bounds, priors, data
  (array outcome cells included), ForwardDiff duals and Enzyme reverse passes are Float32, and the
  log-likelihood is summed in Float32. The model and data are converted once when the fit starts;
  the `DataModel` passed in is not changed. Results are returned in Float64, so UQ and plotting
  run in Float64. Estimators not named here or in the next two entries, a differential equation,
  weights, dynamic covariates, other parameter blocks and Float64 constants in `@formulas` raise
  an `ArgumentError`. Optim.jl optimizers default to `g_abstol = sqrt(eps(Float32))` in this mode.
  The default is `precision = Float64` (#412).
- `precision = Float32` also supports `VEM`, `SAEM` and `MCEM`, and `RealPSDMatrix` and
  `RealDiagonalMatrix` blocks (#412). These fits, and `MLE`/`MAP` with `adtype = AutoEnzyme()`,
  keep the optimizer iterate, the sum over individuals, priors, penalties, random-effect state and
  the linear algebra in Float64 and evaluate the log-likelihood on a Float32 copy of the model and
  data. `MLE`/`MAP` under ForwardDiff keep the Float32 iterate. When the Float32 phase of an
  `MLE`/`MAP` fit stops on a zero step, the fit continues in Float64 from its estimate
  (`float32_polish = true`, the default; with `false` a warning is raised instead). `get_notes`
  records `float32_phase` and `float64_polish = (; ran, reason, iterations, time)`. `Laplace`,
  `FOCEI`, `GHQuadrature` and `MCMC` still raise an `ArgumentError`.
- `precision = Float32` also supports `Pooled` and `PooledMap`: the optimization evaluates the
  log-likelihood on the Float32 copy, the parameters, plug-in values, priors and freezing
  decisions stay Float64, and the Float64 polish applies as for `MLE`. `Laplace`, `FOCEI` and
  `GHQuadrature` stay in Float64 by design, since their mode solves and log-determinants need it.
  Outside `MLE`/`MAP`, `adtype = AutoFiniteDiff()` with `precision = Float32` now raises an
  `ArgumentError` (#412).
- `Laplace` and `FOCEI` use `adtype`: with `using Enzyme`, `adtype = Optimization.AutoEnzyme()`
  takes the fixed-effect derivatives of the analytic outer gradient in reverse mode (#709). The
  gradient formula is unchanged; its Jacobians with respect to the fixed effects are replaced by
  vector-Jacobian products, one reverse pass per batch, while the fixed effects that enter
  `@formulas` or the ODE blocks keep the forward pass they share with the random effects (for
  `Laplace` see the next entry). The log-determinant term takes one model evaluation per random
  effect of the batch, not one per entry of their Hessian (#737, #742). A network in a
  random-effect mean no longer multiplies the cost of a gradient by its number of weights: on a
  head with 6,161 weights over 768-dimensional embeddings, 100 individuals, a Laplace gradient
  makes 3 network calls per individual instead of 516 and agrees with the default gradient to
  about 1e-16 relative. The default `AutoForwardDiff()` remains faster for small models. Batches
  on the nested (block-arrow; not crossed designs whose shared random effects are more than half
  of the batch), kink, support-edge or mixture paths, FOCE, the Hutchinson log-determinant
  gradient and the Wald Hessian keep forward mode. The reverse passes run on one task (#375), and
  an Enzyme error falls back to the forward-mode gradient with one warning. `GHQuadrature` still
  supports forward mode only, which its docstring now states.
- `Laplace` with `adtype = AutoEnzyme()` also takes the derivatives with respect to the
  fixed effects that enter `@formulas` in reverse mode (#709): the reverse pass now carries
  the log-determinant and mode-correction terms of the whole log-density, as it did for the
  random-effects distributions, and the forward pass runs over the random effects alone. A
  network in the observation model (a decoder, or a head on a per-row covariate) no longer
  multiplies the cost of a gradient by its number of weights: for a decoder on one random
  effect and a covariate, 20 individuals with 5 observations, one `objective_and_gradient`
  call (inner mode solve included) took 0.70 s and 669 network calls per individual in
  forward mode against 0.011 s and 184 calls in reverse mode at 1,185 weights, and 9.4 s and
  4,566 calls against 0.076 s and 196 calls at 10,501 weights, with the gradients equal to
  about 1e-16 relative. Where Enzyme cannot differentiate the observation model this way
  (for example under `Enzyme.API.strictAliasing!(false)`, which models with a numerical ODE
  need), those fixed effects move to the forward pass with one warning, and the failure is
  remembered for the Julia session so that it is not compiled again on every gradient;
  `FOCEI` keeps them in the forward pass. Scalar random effects in `@formulas` are now read
  through a static index instead of the bounds-checked `getproperty`, on which Enzyme failed
  in the per-row likelihood loops ("Illegal replace ficticious phi"); results are unchanged.
- `SAEM` accepts `adtype = AutoEnzyme()` when parameters are optimized numerically in the M-step
  (#715); it raised an `ArgumentError` before (#527). Reverse mode makes the M-step for network
  weights evaluate the model a fixed number of times per gradient instead of once per 12 weights.
  Two causes are fixed: the Q1 M-step objective, a closure, wrote the active parameters into a
  captured variable, so the gradient that OptimizationBase obtains from Enzyme was zero and the
  optimizer returned the start values; and the current-sample Q evaluation called the density on
  an abstractly typed batch, which Enzyme rejected with `EnzymeNoTypeError`. As in `MCEM`, the
  differentiated M-step objectives run serially under Enzyme. `MCEM` with `AutoEnzyme()` is now
  covered by tests for network weights and documented.
- `fit_model` raises an `ArgumentError` for `adtype = AutoEnzyme()` with a SimpleChains
  network, and SimpleChains calls no longer copy their input and weights (#710).
- With the default `adtype` and more than 1000 free parameters, `fit_model` prints one
  `@info` naming the reverse-mode option; `objective_and_gradient` for `MLE` and `MAP` uses
  the method's `adtype` (#716).
- `SAEM` warns after the fit when the data do not support a scalar random effect (shrinkage above
  90 %, with all modes near the population mean), for example because its SD is estimated at about
  zero. The warning does not change the estimates (#744).
- `MCMC` and `VI` warn when a sampled `RealLiePSDMatrix` has eigenvalue bounds, which they do not
  enforce: draws and posterior means can have eigenvalues outside
  `eigenvalue_lower`/`eigenvalue_upper`. Only the warning is new (#745).
- Developer API: the centering step of the `SAEM` and `MCEM` fits (a fixed effect paired
  with an additive random effect moved along the `a + η` ridge after each M-step) is exposed
  for federated fits. `em_centering_pairs` returns the pairs the fits detect,
  `em_centering_sums` the additive per-site sums at given draws, `em_centering_step` the
  shifts and the shifted parameters on the coordinator, and `em_center!` applies the shifts
  to the draws and the `mcem_e_step` state of a site. The pooled fits are unchanged.
- The first fit of a session is faster: code for rare cases (nested designs, kinks, bounded random
  effects) is compiled only when a model needs it, and the likelihood is no longer compiled two or
  three times. With the next entry, loading the package, building the model and the first
  `Laplace` fit took 55 instead of 137 s for a one-compartment model with an explicit formula and,
  with the new default solver, 127 instead of 353 s for a model with a numerical ODE solution (one
  thread, single measurements) (#748).
- A `Laplace` and a `SAEM` fit of a small model run when the package is precompiled, which takes
  15 to 29 s off the first fit of a session. Precompiling NoLimits itself took 251 instead of 100
  s and 5.5 instead of 2.3 GB of memory. The PrecompileTools preference
  `precompile_workload = false` switches the workload off (#748).
- The first `VEM` fit of a model compiles faster (17 percent less time over five benchmark
  models): its derivatives share their ForwardDiff tags, so the likelihood is compiled once
  instead of once per closure (#734, #740).
- `Laplace` with ODE models and two or more random effects per batch (not in batches that use the
  block structure of nested and crossed designs) computes the third derivatives only along the
  directions that the gradient of the log-determinant needs, and `FOCEI` takes the gradient of the
  log-likelihood from the pass that computes the curvature, which saves one ODE solve per
  gradient. On 16 benchmark problems the fits took 24 percent (`Laplace`) and 4 percent (`FOCEI`)
  less time (median). Estimates agree to the solver tolerance (#748).
- Designs with crossed random effects take the Hessian of the inner problem from one small block
  per individual. One gradient took 0.35 instead of 17 ms in a test with crossed effects (#748).
- `Laplace` and `FOCEI`: the gradient of a `RealLiePSDMatrix` is mapped to the transformed scale
  with one matrix exponential instead of the full Jacobian of the transform. This step is about 5
  times faster for a 3x3 matrix and 95 times for 10x10. Results are unchanged up to rounding
  (#746).
- The refinement of `VEM` uses 5, 3² or 3³ quadrature nodes (or 9, 5² or 5³) instead of 21, 9² or
  7³ for its L-BFGS stage, the curvature of its Newton finish and the check after the fit, where
  the marginal log-likelihoods of both rules agree to 0.5. The Newton finish still uses all nodes,
  so the estimate is the optimum of the same objective as before (#734, #740).
- The line search of the default optimizer of `VEM` stops after 30 step sizes instead of 1000. On
  models with a numerical ODE solution it tried hundreds of steps close to the optimum (#734,
  #740).
- `VEM` with a refinement stops the joint stage once an iteration gains less than 1e-3 in the
  objective; if the fit then ends not converged, it is redone without this stop
  (`get_notes(res).joint_gain_stop`, `joint_gain_fallback`). On 88 benchmark problems the
  estimates were unchanged and the median fit time fell by 7 percent (#728).
- `VEM` uses the split per-batch gradient also when it needs as many ForwardDiff passes as
  the joint gradient; on ODE models this saved 0 to 11 percent of the fit time.
- `VEM` refinement: when the objective is finite but its ForwardDiff gradient is not (an
  overflow at a tail quadrature node), the gradient is taken by central finite differences;
  the count is in `get_notes(res).refine_fd_gradients`. Before, the refinement stopped
  without an iteration and the fit was reported as not converged.
- Network calls in `@formulas` that depend only on fixed effects and covariates are
  evaluated once per individual: a Lux network on a per-row covariate (for example one
  embedding per observation) runs once on the stacked inputs of all rows of the individual
  instead of once per row, and `Laplace`, `SAEM`, `MCEM` and the `AutoEnzyme` path
  of `VEM` reuse these values, and those of calls on constant covariates, across all
  random-effect evaluations at one parameter vector (#406). A network whose stacked output
  differs from the per-row output at the initial parameters is called per row as before.
- These network calls are now stacked across individuals (#406): one call per network and
  weight vector for all individuals of the active batches, in blocks of at most 4,096
  samples, in `Laplace`, `FOCEI`, `GHQuadrature`, `SAEM`, `MCEM`, `VEM`, `MLE`, `MAP` and
  `Pooled`. Sites whose values are not numeric (for example a flow returning a
  distribution) keep the per-individual evaluation, and `MLE`/`MAP` with an `adtype` other
  than ForwardDiff, FiniteDiff or AutoEnzyme evaluate without the stacked values. The forward-mode
  `Laplace` and `FOCEI` gradients differentiate each batch in the stacked network outputs
  instead of the network weights and map the output derivatives to the weights with one
  gradient of the stacked call. This applies to weights read in `@formulas` only through
  such calls and not in `@randomEffects`, for models without `@DifferentialEquation` blocks,
  `FOCEI` with interaction, and batches with at least 10 weights per network output;
  otherwise the gradient is computed as before. The gradients agree with the unsplit ones
  to 1e-10 relative or better in the tests.
- With `adtype = AutoEnzyme()`, the reverse-mode gradients of `MLE`, `MAP`, `Pooled`, `VEM`
  and the numeric M-steps of `SAEM` and `MCEM` use the calls stacked across individuals as
  well (#406): one reverse pass differentiates the objective in the fixed effects and the
  stacked network outputs, a second one the stacked calls alone. With 100 individuals and a
  network of 24,641 weights one gradient took a third to a fifth of the time (single thread,
  one measurement on a busy machine). It applies to models without differential equations from
  16 free fixed-effect parameters on (`VEM`: more than 50), in `Float64`, when no input of
  such a call depends on a fixed effect; otherwise, and if Enzyme fails on it, the gradient is
  computed as before.
- Lux networks (`NNParameters`) no longer copy their weights on each Float64 call: outside
  Enzyme the layers read views of the flat parameter vector, and a vector input is passed
  as a column without a copy. A network weight block used only as a model-function argument
  in `@randomEffects` is no longer copied either. The allocation of one call no longer grows
  with the number of weights (for example 209 kB to 0.6 kB for a 768-32-1 network, and an
  `Embedding(5000 => 32)` text model went from 23 µs to 1.7 µs per call). Under Enzyme the
  layers still receive owned arrays (#708).
- A wide row-varying `CovariateVector` no longer builds a NamedTuple per row (#712).
- `VEM` with an Enzyme `adtype` runs its reverse-mode gradient passes serially, whatever
  `serialization` is; value-only evaluations stay threaded. Threaded reverse passes
  intermittently crashed Julia 1.12 with heap corruption (#375).
- Optimization 5.7 and newer are supported. `Pkg.add("NoLimits")` in a project with a newer
  Optimization selected NoLimits 0.2.0, the last version without an upper bound.
  LikelihoodProfiler needs version 1.5.4 or newer (#748).
- `Laplace`, `FOCEI`, `GHQuadrature`, `SAEM`, `MCEM` and `VEM`: the joint density of a batch no longer
  looks at the random-effect levels of all individuals, so the time of a fit grows with the number
  of individuals and not with its square (#751).
- The check for singular modes after a `Laplace` fit uses the block structure of crossed designs
  (#751).
- A random effect whose distribution uses another random effect, a variable of
  `@preDifferentialEquation` or an ODE state is rejected with an error that names the way out. If a
  global variable of the same name existed, its value was used without a message (#751).
- `get_params`, `get_θ0_untransformed`, `get_θ0_transformed` and the functions that return bounds
  return copies. Changing the result changed the start values of the model or the stored estimate
  of a fit (#751).
- New warnings (#751):
  - `fit_model`, when all hidden states of a Markov outcome start with the same emission
    distribution, because the gradient cannot separate them;
  - `@Model`, when a parameter moves a switch in `@DifferentialEquation` in a form whose derivative
    is 0, for example `t - T1 > 0`;
  - `compute_uq` with `vcov = :sandwich`, when the fit has an `extra_objective`. It counts as a
    penalty, so the standard errors are too small if it stands for data.
- The type of a model no longer changes with a parameter named like a `Base` function, a global
  variable of the same name or a comprehension over a range, so precompiled model code is reused in
  these cases too (#751).

### Documentation

- New tutorials "Event Times and Joint Models" and "Delays and Growth Curves Without a Numerical
  Solver" (#753).
- New passages on multiple imputation of missing covariates, on adding published results through
  `extra_objective`, on threads and on compiled code with CSV.jl, and a corrected statement on
  interval-censored observations (#753).
- The `pooled_init` docstring and the Pooled page state that the pooled pre-fit can end in
  the flip-flop mirror solution of an oral absorption model, where the main fit can stay
  at a worse marginal log-likelihood, and that the result should be compared with a fit
  without `pooled_init` (#726).
- The function-approximator page has sections on arrays (embeddings, token sequences,
  images) as network inputs and on reverse-mode AD for large networks (#707, #716). The
  SimpleChains tip is corrected (#710), the `CovariateVector` docs point to vector-valued
  cells (#712), and the FOCEI page describes `MvNormal` outcome support (#718).
- Two tutorials fit networks on text and on images inside the mean of a random effect with
  `VEM` and Enzyme reverse mode.
- The MCMC, VI and fixed-effects pages state that declared bounds are not enforced while sampling
  (#745). The page on precompiling models describes the workload of NoLimits itself, and its
  example caches the method type that the analysis uses (#748).
- New or corrected statements (#751): when the curvature of `FOCEI` is positive definite, and that
  `FOCEI` is not faster than `Laplace` in general; `SAEM` for a random lag time; events with exactly
  known times in Markov outcomes; what `weights` mean for standard errors; scaled inputs for
  networks and soft trees; missing constant covariates; which methods an outcome distribution of
  your own needs; that `BayesVEM` estimates the
  standard deviations of random effects slightly too low; what `maxiters` and the tolerances do in
  a fit with bounds; and the Monte Carlo score of `fit_cv`, which is too low with few draws.

### Bug fixes

- The numeric M-step of MCEM could stay at its first result without a message. A far trial point in the first M-step
  spoiled the curvature that is carried to the next M-steps, so that the optimizer did not move any more. For example,
  the residual SD stayed near its start value. The curvature is now dropped when the optimizer hardly moves with it.
- `SAEM` and `MCEM`: the observed information of the score check and of `compute_uq` had a large Monte Carlo
  error for a covariate coefficient in `@formulas` when the data were precise. The coefficient is now
  shifted into the random effect there, as the fixed effect in `a + η` was before. The `converged` flag and the
  standard errors of such models can change. `SAEM` fits can also stop earlier, because the check can now end
  them, so that their estimates change slightly; those of `MCEM` do not. Not with `likelihood_weights`.
- `MCEM(louis = :online)` weighted the draws after the centering steps had moved them, which gave wrong
  weights. It now uses the draws from before these steps.
- `fit_cv` ignored `constants_re` without a message for `HMMEM`, `Pooled` and other methods that were not
  on an internal list. Now `HMMEM` uses it, and a method that cannot use it stops with an error.

- `adtype = AutoEnzyme()` gave wrong gradients without a message, so fits with it stopped at worse
  parameters. Earlier results of the affected models should be recomputed; ForwardDiff (the default)
  was right.
  - Outcomes whose parameters are the same in all rows (`Bernoulli`, `Poisson`, `Exponential`,
    `Geometric`, `Weibull`, `InverseGaussian`, `Laplace`, `Cauchy`) lost rows in the reverse-mode
    gradient, also beside another outcome and with random effects.
  - The shape of a censored or truncated `Gamma` had a wrong derivative, and a truncation at `Inf` or
    at the edge of the support gave a gradient of `NaN`.
  - Under `Enzyme.API.strictAliasing!(false)`, which models with a `@DifferentialEquation` need,
    `CAR1` outcomes and recursions over the rows had wrong gradients, and mixtures and some censored
    counts ended the Julia process.

- Found in a review of the code that #755 did not change:
  - Sums and comprehensions over two or more indices (`for i in a, j in b`) in model blocks used
    only paired indices, so likelihoods and fits of such models were silently wrong and earlier
    results of affected models should be recomputed; tuple targets and nested `for` clauses there no
    longer crash.
  - A `begin ... end` block in `@formulas` that depends on the row and assigns a name (e.g. `k = k *
    w` or `k += t`) could be evaluated with the original value, inside the block and in calls beside
    it such as `exp(k)`, giving silently wrong likelihoods.
  - In `@formulas` and `@randomEffects`, a `begin ... end` block that assigned the name of a
    parameter, covariate or other line (e.g. `cl = begin k = k * w; 2k end`) changed that name in
    some of the other lines, which could give silently wrong likelihoods and gradients; this is now
    an error that suggests `let k = ...`.
  - `@initialDE` missed such names when they were changed with `+=`, `.=` or `v[i] = ...`, so other
    initial values could be silently wrong; this is now the same error.
  - A model-function call (neural network, soft tree or spline) in a `begin ... end` block of a
    random-effect distribution that changes one of its inputs (e.g. `begin Age = Age / 70; NN([Age,
    1.0], z)[1] end`) used the original covariate in `Laplace`, `FOCEI`, `SAEM` and `MCEM`, giving
    silently wrong likelihoods, gradients and fits.
  - Models with `exp.(v) .* t`, `v[end - 1] * t`, a `do` block or `try` in a row-dependent
    `@formulas` expression no longer fail at the first likelihood.
  - Indexed sums such as `sum(v[i] for i in 1:2)` are no longer rejected with 'Unknown symbol' in
    `@DifferentialEquation`, also around broadcasts such as `sum(sum(exp.(v .* i)) for i in 1:2)`.
  - In `@DifferentialEquation`, a comparison such as `t > k` inside `sum(k -> (t > k) * d, T)` used
    the parameter `k` instead of the function argument when the model has a parameter of that name,
    which silently moved the switching times.
  - The warning about parameters whose derivative in a time comparison is 0 now also names a vector
    that is compared element by element, as in `sum((t > q) * d for q in T)`.
  - A `let` or generator that reuses a parameter name (`let k = k * w`) no longer fails with
    `UndefVarError` in model blocks.
  - A parameter or random effect named `_v` was silently overwritten by a covariate in `@formulas`;
    `_v` and `_h` now work, and `prede`, `varying_covariates`, `constant_covariates_i` and
    `sol_accessors` are rejected with a clear message.
  - Model extensions (`@Model base begin ... end`) can now remove a differential-equation state with
    `x = nothing`, and a removal that matches nothing is now an error instead of being ignored.
  - Model extensions silently dropped the solver configuration of the base model; it is now kept.
  - `fit_cv` with observation folds deleted the held-out rows of observed-state Markov outcomes and
    of hidden Markov models built in a helper function, so the training fit joined rows that are not
    consecutive and gave biased transition probabilities and wrong scores.
  - `fit_cv` with observation folds could change the integration start or end of a model with a
    differential equation by deleting a held-out row, for example a row before `t0`, which gave
    wrong parameters and scores.
  - `fit_cv` with observation folds stopped with an error for users whose `ConstantCovariate` is
    recorded only on some rows of an individual.
  - `fit_cv` with observation folds gave wrong estimates or a misleading message about missing
    covariate values when an outcome column is also read as a covariate and the model needs its
    held-out rows (Markov outcome, dynamic covariate, or a first observation before `t0` with a
    differential equation); it now stops and asks for a copy of the column.
  - `simulate_data` with `EnsembleThreads()` could silently lose draws of a vector outcome stored
    over number placeholders, and integer placeholders made a vector or labelled outcome fail with a
    conversion error.
  - `simulate_data` overwrote data columns (for example grouping or covariate columns) that had the
    name of a random effect; it now leaves them, does not attach that random effect, with a warning,
    and refuses such a table as `random_effects`.
  - `simulate_data` took the group labels as the random effects when it was given the output of
    `get_random_effects` for a random effect that has the name of its numeric grouping column.
  - `DataModel` could not be built for a model with a differential equation and an observed-state
    Markov outcome.
  - `compute_uq` of an `SAEM` or `MCEM` fit with a parameter at a limit of its scale
    (`get_notes(res).at_limit`) computed the last probability of a `ProbabilityVector` or
    `DiscreteTransitionMatrix` declared after that parameter from the wrong parameters, or stopped
    with a `BoundsError`; this is repaired.
  - Wald standard errors of `MLE`, `MAP`, `Pooled` and `PooledMap` fits with a
    `Distributions.Laplace` outcome, also as a component of a `product_distribution`, were far too
    large or `NaN`, because the Hessian holds no information about the location; these outcomes now
    enter with their Fisher information, which assumes Laplace distributed errors also with `vcov =
    :sandwich`, `:cr2` and `:cr3` (`compute_uq` warns there).
  - `MCMC`, `VI` and `compute_uq(res; method = :mcmc_refit)` no longer warn that a joint prior such
    as `product_distribution([...])` or `MvLogNormal` extends beyond the bounds of a `RealVector`
    when it lies inside them.
  - `MCMC`, `VI` and `method = :mcmc_refit` sampled a `ProbabilityVector` with a vector of
    univariate priors (for example `Beta`) with entries that do not sum to 1; they now sample
    probability vectors.
  - `MCMC` and `VI` sampled the entries of a `DiscreteTransitionMatrix` or
    `ContinuousTransitionMatrix` with a matrix-variate prior freely, so that the rows were not
    valid; they now throw an `ArgumentError` that names the alternatives `MCMC(; sampler =
    :bayesvem)`, `BayesVEM` and `MAP`.
  - `MCMC` and `VI` did not work for a `RealDiagonalMatrix` with a matrix-variate prior such as
    `InverseWishart` (`MCMC` stopped with an unrelated error); they now sample its diagonal.
  - `BayesVEM` could report far too small posterior standard deviations in a converged fit without
    any message when a prior ends inside the range of its parameter's scale (for example a
    half-normal prior on the identity scale, or `Uniform(0, 1)` priors of a `RealDiagonalMatrix`);
    it now warns when the mean of `q` is less than 4.5 standard deviations away from such an edge
    along a coordinate, for all parameter types and forms of priors.
  - `get_marginal_likelihood` and `get_loglikelihood_quadrature` with `MCIntegrator()` returned
    `-Inf` without a warning for models with `Dirichlet` or `MvLogitNormal` random effects; they now
    return the log-likelihood, and a batch in which no draw has any weight gives the warning about
    the effective sample size.
  - Copula outcomes (`SklarDist`) with `DiscreteNonParametric` marginals on values other than whole
    numbers got the probability of the wrong cell or an error; they are now scored correctly, and
    other discrete marginals off the whole numbers, such as `0.5 * Poisson(λ)`, are rejected with an
    error.
  - Copula outcomes with a discrete marginal truncated between two counts, such as
    `truncated(Poisson(λ), 0.5, 6.5)`, were scored wrongly, with most copulas as impossible.
  - A refit or `fit_cv` with `get_method(res)` of a `GHQuadrature(laplace_start = true)` fit stopped
    with a `MethodError` for models with two or more random effects per batch.
  - Models with a copula (`SklarDist`) that has `Gamma`, `Beta` or `TDist` marginals, as random
    effect or as outcome, stopped in the methods that use ForwardDiff derivatives, such as
    `Laplace`, `FOCEI`, `GHQuadrature`, `VEM`, `MCMC` and `MLE`; they can now be fitted.
  - Fits with a copula random effect that has a marginal such as `truncated(Normal(μ, σ), 0.0, Inf)`
    with estimated parameters stayed at the start values with a warning in `Laplace` and
    `GHQuadrature`, because the gradient was NaN; they now run.
  - `GHQuadrature` stopped for copula random effects with a bounded marginal when only some of the
    marginals had estimated parameters.
  - The ODE solver stops at fixed times that an equation compares with `t` (`24.0 < t < 24.5`, also
    with dots); before, it could step over a short window without a message when the states were at
    rest, so that an input or effect in that window was ignored.
  - Linear ODE models solved in closed form with a very large constant input (for example a
    production in cells per litre) lost digits of their rate constants, so that likelihoods could be
    wrong and fits could fail to converge.
  - Derived signals that are not used are no longer evaluated, neither while the ODE is solved nor
    when `@formulas` reads another signal; before, an undefined value such as `log10` of a state
    slightly below 0 could make the likelihood `-Inf`.
  - A dynamic covariate with the name of a function of Base, Distributions or NoLimits (`length`,
    `mean`, `median`) was read as that function in `@DifferentialEquation`, mostly without a
    message, and a `function_name` such as `:rate` or `:scale` failed in `@randomEffects`,
    `@preDifferentialEquation`, `@initialDE` and `@DifferentialEquation`; now the name of the model
    counts.
  - ODE states named `vars`, `funs`, `p`, `sol` or `pc` could give an error or, next to a
    vector-valued state, wrong values of derived signals.
  - `SmoothedConstantInterpolation` did not smooth at times that stand on two rows with the same
    value, for example a dose row and an observation row, so that the same data in long and in wide
    format gave different fits.
  - For users of the SciMLStructures interface: new values for the parameters of `build_de_params`
    gave an error in the function returned by `canonicalize`, and `SciMLStructures.replace` gave an
    error or a plain vector.
  - After an `MCMC` fit, diagnostics called with another `DataModel` or with other `constants_re`
    gave persons the random effects of other persons; random effects are now matched by the name of
    the level, and a level that the fit did not have is an error.
  - For `MCMC` fits with `constants_re`, the pinned levels were counted as estimates in
    `compute_shrinkage` and in the random-effect plots, and `get_random_effects` ignored
    `include_constants = false`.
  - For ODE models, many plots ignored the `ode_args` and `ode_kwargs` of the fit, so persons could
    be missing from a figure or values could differ from `get_residuals`.
  - `get_residuals` and the residual plots rebuilt a plot cache made with `cache_obs_dists = false`
    and thereby lost its `params`, `constants_re` and solver options; they now use the cache as it
    is, and `ode_args` or `ode_kwargs` next to a cache are an error.
  - A plot cache built for another `DataModel` was combined with the data of the fit or of the call
    by the position of the persons; a call without `dm` now uses the data of the cache, and a call
    with another `dm` is an error.
  - For random-effects fits, a `params` override in a diagnostic on the fitted data kept the
    empirical Bayes modes of the fitted parameters; the modes are now estimated again at the given
    parameters.
  - For `MCMC` and `VI` fits, `get_residuals`, `plot_fits` and `plot_observation_distributions`
    ignored the `cache` argument without a message; they now warn.
  - `predict` on an `MCMC` fit ignored `mcmc_warmup` and `mcmc_draws`; the warmup is now used, and
    `mcmc_draws` is an error that points to `marginal_draws`.
  - After a fit with `constants_re`, many diagnostics and accessors stopped on data without the
    pinned level, among them `plot_fits`, `plot_vpc`, `get_random_effects`, `sample_random_effects`,
    `get_loglikelihood`, `get_marginal_likelihood`, `complete_data_loglikelihood` and, after `MCMC`,
    the random-effect plots; the absent level is now left out with a warning.
  - `plot_dv_pred` and `plot_wres_pred` reported missing observations for `CAR1` outcomes and for t
    outcomes with at most 2 degrees of freedom; both now work for `CAR1`, and for such t outcomes
    `plot_dv_pred` works and `plot_wres_pred` says that the standard deviation is not finite.
  - For models without an ODE, `plot_vpc` stopped when the first person had only event rows, and
    `plot_fits` and `plot_fits_comparison` stopped when the empty panel of such a person was alone
    in a row or column of the figure, for example with 3 persons; `plot_hidden_states` stopped in
    the same way for a person without observed values.
  - PIT values and quantile residuals of mixtures of censored distributions were not randomized at
    the censoring bound.
  - `plot_random_effect_distributions` labelled the levels of every grouping column with the name of
    the primary ID column.
  - The docstring of `plot_multistart_waterfall` described an outdated ranking score.
  - `RealLiePSDMatrix` with `fix_eigenvalues`: in a block with two or more free eigenvalues, these
    are now assigned to the dimensions by the closest eigenvector, as documented; before, they were
    assigned in ascending order, so `eigenvalue_lower` and `eigenvalue_upper` could act on the wrong
    eigenvalue and the names in `summarize` and `compute_uq` could belong to another dimension.
  - `RealLiePSDMatrix` with `fix_eigenvalues`: a start value or a constant is no longer turned into
    another matrix without a message, which could happen when the pinned and the other eigenvalues
    belonged to swapped dimensions.
  - `constants` for a `RealLiePSDMatrix` with `blocks` or `fix_eigenvalues` must now have the
    declared blocks and pinned eigenvalues; before, any other matrix was replaced without a message
    by one of the declared structure.
  - `Multistart` with `sampling = :lhs` now keeps the dependence of multivariate log-normal and
    copula distributions; before, their coordinates were drawn independently.
  - `Multistart` now checks an explicit `theta_0_untransformed` as a single fit does; before, an
    estimate at a bound, a start outside the bounds with `ignore_model_bounds = true`, or a value
    that `constants` replaces stopped the run.
  - `precision = Float32` no longer merges individuals or groups with large numeric IDs such as
    201904001.0, which stopped the fit with a `BoundsError`.
  - `SAEM` with its default sampler gave biased estimates, reported as converged, for `Dirichlet`
    and `MvLogitNormal` random effects with informative data; `SaemixMH` (also the default of
    `MCEM`) now moves such effects in their log-ratios, and results of these models change.
  - `SAEM` and `MCEM` stopped with a `DomainError` for random effects with an `InverseGamma`
    distribution.
  - `SAEM` and `MCEM` with the default sampler evaluated the model at values that a positive or
    bounded random effect (for example `Gamma`, `Weibull` or `LogitNormal`) cannot take, which gave
    a false warning about a numeric error or stopped the fit.
  - `SAEM` and `MCEM` with the default sampler stopped with an error for every random effect with a
    copula distribution.
  - `SAEM`, `MCEM` and `get_marginal_likelihood` could stop with a `BoundsError` for models that use
    a `LatentClass` as an index; values outside the classes now count as zero likelihood, and an
    index error with a valid class still stops.
  - `Pooled` and `PooledMap` no longer hold a parameter that the data identify at its start value when
    outcomes or random effects have units about a million or more apart, for example fluorescence
    counts next to a concentration; such fits reported convergence with wrong estimates and no
    warning.
  - `PooledMap`, and `Pooled` with `penalty` or `extra_objective`, now estimate the typical value of a
    random effect when such a term acts on it or on the parameter outside the random effect that
    should compensate it, for example an intercept with a prior; before, it was held at its start
    value and the fit missed the optimum without a warning. Only parameters that shift the random
    effect, or scale one that is always positive, are concerned; others,
    such as the `ω` of `V * LogNormal(0, ω)`, are held next to such a term as before.
  - `Pooled` and `PooledMap` warn when they hold a typical value and fit a parameter of the spread to the
    mean instead, for example for `LogNormal(log(V) - ω^2, ω)` with `ω = 1.2`; before, this was silent.
  - `Pooled` and `PooledMap` with a hidden Markov outcome no longer hold a parameter that only the
    transitions of rows with a missing outcome identify.
  - `Pooled` and `PooledMap` now warn, or free the parameter with `refreeze_check = :refit`, when the
    parameter that should compensate a held typical value, or a held shape of `Beta(α, β)`, ends on a
    declared bound; before, the estimates could be far from the optimum without a message.
  - `MAP` and `PooledMap` with a log-scale parameter whose bound is not reproduced exactly by
    `exp(log(x))`, such as 0.1, 3, 10 or 100, treated the prior as zero on that bound, so
    `NLopt.LN_BOBYQA` could report convergence at a wrong point and a constant or start value on the
    bound stopped with an error.
  - After a `SAEM` or `MCEM` fit with `Turing.MH()` in the E-step, or with the keyword `sampler =
    MH()`, every draw of `sample_random_effects` and of `fit_cv(...; seen_re_mode = :conditional)`
    was the empirical Bayes mode, and `NUTS` and `HMC` stopped with an error; the draws now come
    from one chain per batch, whose first `n_adapt` steps are discarded.
  - `sample_random_effects(res; warm_start = false)` with `AdaptiveNoLimitsMH` or `Turing.MH` drew
    nearly from the random-effect distribution instead of the distribution given the data; it now
    runs one chain per batch and discards its first `n_adapt` steps.
  - `sample_random_effect_draws(...; method = :mcmc)` returned the start of the chain, a draw from
    the random-effect distribution, and the steps right after it as draws, which biased custom EM
    estimators built on it; the first `n_adapt` steps are now discarded (`NUTS` was not affected).
  - After a `VEM` or `BayesVEM` fit, `sample_random_effects(dm, res)` with other data of the same
    layout returned draws for the persons of the fit; for other data or other `constants_re` it now
    draws from the Laplace approximation, and `get_variational_distributions(dm, res)` stops with an
    error for them.
  - `complete_data_loglikelihood(res; constants_re = ...)` and
    `complete_data_loglikelihood_per_individual` kept the modes of the fit for random effects that
    share data with a fixed level, which gave a too low value for models with crossed or nested
    random effects.
  - The result of `reestimate_ebes(res; constants_re = ...)` did not keep these constants, so
    `get_random_effects`, `get_loglikelihood` and `predict` ignored them or mixed them with those of
    the fit; the result now carries them.
  - For a fit with `constants_re`, `get_random_effects`, `get_loglikelihood`,
    `get_marginal_likelihood`, `sample_random_effects`, `complete_data_loglikelihood` and
    `compute_shrinkage` stopped with an error on data without one of the fixed levels; this constant
    is now left out, as `predict` does.
  - `loglikelihood(dm, θ, η)` and `conditional_loglikelihood(dm, θ, η)` with one `NamedTuple` per
    individual stopped with an error for models with a vector-valued random effect.
  - `SAEM` and `MCEM` estimated a too large standard deviation for a random effect in small units,
    or much smaller than the other effects of the same `MvNormal`, `MvLogNormal` or `MvLogitNormal`
    covariance matrix (`MCEM` with `converged = true`), because the closed-form update added at
    least 1.5e-8, or 1e-8 times the mean variance, to every variance; it now adds at most 1e-6 of
    each variance.
  - `GHQuadrature` with a further random effect of bounded support in the batch, `VEM`, `BayesVEM`
    and `get_marginal_likelihood` added 1e-12 to every variance of an `MvNormal` random effect with
    a diagonal covariance, so that standard deviations of about 1e-5 or smaller gave wrong
    likelihoods and estimates without a warning.
  - `SAEM` and `MCEM` announced the transition matrix of multivariate hidden Markov outcomes, their
    emission parameters and `Bernoulli` emissions of `ContinuousTimeDiscreteStatesHMM` as
    closed-form updates but estimated them numerically, so that `lb`/`ub` were wrongly reported as
    ignored, `SAEM` fits at such a bound were marked as not converged, and other hidden Markov
    outcomes of the model lost their closed-form updates; now only the `Bernoulli` emission
    parameters of `MVDiscreteTimeDiscreteStatesHMM` have a closed-form update, for which `lb`/`ub`
    are ignored with a warning unless `builtin_stats = :none`, and the others are announced as
    numerical.
  - `MCEM` with `MCEM_IS` gave no warning when a few importance draws carried the whole weight of
    one individual, for example in the tail of the `:prior` proposal, although this can move the
    estimates; it now warns and names the individuals when the effective sample size of a batch is
    below 10 in the last E-step.
  - `mcem_q_objective_and_gradient` stopped with an error for all batches when
    `sample_random_effect_draws` had returned no draws for one of them; it now returns `-Inf` with a
    zero gradient for that batch, as documented.
  - `VEM` with a `Distributions.Laplace` random effect could end at a scale near 0 with a far too
    low objective on noisy data (marked as not converged), because the quadrature rule of its
    refinement does not hold at the kink of the density; such models are now fitted without the
    refinement, with a warning that points to `GHQuadrature`.
  - Models with a hidden or observed Markov outcome beside a `CAR1` outcome, or with a recursion
    over the rows (`recursion_start`, `recursion_update`), could be built and simulated, but every
    fit stopped with an error; they can now be fitted, also with random effects that change within a
    person.
  - `FOCEI` and `FOCE`, and all gradient-based fits of hidden Markov models with `Poisson`
    emissions, could not fit counts with a row of rate 0 (no exposure, or time 0): the gradient was
    `NaN` and the fit returned its start values with a warning.
  - A `Geometric` outcome with `p = 1` (mean 0, for example at time 0) and a count of 0 was scored
    as impossible by all estimators, although its log-likelihood is 0.
  - `get_residuals` and `predict` stopped with an error for `coarsed(...)` outcomes whose state
    labels are not numbers, and `logscore` was `missing` without a message for observed-state Markov
    models with such labels.
  - The empirical Bayes modes of random effects that are large numbers (a standard deviation above
    about 1e7 in the units of the data, for example cells per mL) were found only roughly or left at
    their start value without a message, so `Laplace` and `FOCEI` could return wrong values and a
    variance of zero with `converged = true`, and the empirical Bayes estimates of the other methods
    were wrong as well; the search now also needs a small Newton decrement, which has no units, and
    this includes modes on the edge of a bounded random effect.
  - `Laplace`, `FOCEI` and the empirical Bayes modes could be wrong by up to a few log-likelihood
    units, or `-Inf`, for random effects of about 1e-8 or smaller, because the inner solve stopped on
    a step below `x_abstol = 1e-8`; the Newton decrement must now be small as well.
  - With a bounded random effect on its edge, `Laplace` could return `-Inf` for a person whose data
    are far more precise than the population, and the fit then kept its start values; the search
    along the edge now also passes regions where the curvature is indefinite.
  - `Laplace` and `FOCEI` returned `-Inf`, or a wrong value with a `NaN` gradient, for a random
    effect with a truncated `Exponential` or truncated `Distributions.Laplace` distribution as soon
    as one person had no information on it, for example a placebo person with a random dose effect.
  - `Laplace` and `GHQuadrature` now warn when an outcome is a censored, truncated, mixed or product
    `Distributions.Laplace`, for which their values and estimates are inaccurate; before, no message
    named the outcome or pointed to `SAEM` or `MCEM`.
  - PIT values of censored outcomes took the density at the end of the support as a probability when
    this end is not a censoring bound.
  - The logarithm of a prior on the edge of its support, for example `Gamma(1, 2)` at 0, could have
    a `NaN` derivative.
  - `Poisson` outcomes with rate 0 and a negative derivative of the rate were scored as impossible
    in gradients.
  - In `@DifferentialEquation`, a loop variable or argument named `t` was taken for the time in
    comparisons such as `sum((t > b) for t in T)`.
- Found in the review of #755:
  - Mixtures of random effects: fits, `get_random_effects` and the functions after a fit use the most
    probable component of each level, and the sampled marginal log-likelihood (`Multistart`, `fit_cv`,
    `get_marginal_likelihood`) no longer misses components. `Laplace` and `FOCEI` expand every
    component on its own when the levels share another effect (sites, crossed items), and all modes of
    the shared effects count. Mixtures that cannot be integrated by component, or whose value depends
    on the expansion point, give a warning, and the fit is marked as not converged.
  - `predict` with `re_mode = :population`, `complete_data_loglikelihood(eta = :mean)`, `Pooled` and
    `fit_cv` with `unseen_re_mode = :mean` stop for a `LatentClass` instead of using the mean of the
    class numbers. `VEM` and `BayesVEM` warn about it.
  - `SAEM` and `MCEM`: declared bounds on the parameters of a mixture could give wrong standard
    deviations or a collapsed start, reported as converged. An effect `Normal()` in a sum with an
    effect of another column stopped the fit.
  - `Laplace` and `FOCEI` used a wrong gradient when a signal that the formulas read compares the
    output of a network with a number, for example `ifelse(NN(x)[1] > 0, NN(x)[1], 0.0)`.
  - A state read at a time that comes from a recursion over the rows used the wrong times in fits. A
    recursion state that is not declared as `Covariate()` is an error.
  - `sample_random_effects` and the `:conditional` mode of `fit_cv` drew with the prior standard
    deviation next to a `Distributions.Laplace` outcome.
  - Censored and truncated `Gamma`, `Beta`, `TDist`, `Poisson`, `Binomial` and `NegativeBinomial` outcomes:
    fits stopped, or got a log-likelihood of `-Inf`, when a start value was far from the data. Censored
    outcomes of a truncated distribution of these families can be fitted.
  - `BayesVEM`, `MCMC(; sampler = :bayesvem)` and `compute_uq(...; method = :importance)`: right posterior
    when the random-effect distribution has a kink in the parameters, for example a change point in a
    covariate. An `MCMC` fit in which a parameter never moved is not converged. Random effects
    `truncated(d, lower, Inf)` work with the default sampler.
  - `compute_uq` (Wald): a parameter at a limit of its scale is held there, and the others get standard
    errors.
  - `penalty = (; ζ = :auto)` and `:cv` stopped when an estimate was at a bound or a constant outside
    its bounds.
  - `Laplace` and `FOCEI`: a very small common weight ended the search early. `FOCEI` warned about
    correct empirical Bayes modes in models with occasions or several grouping levels.
  - `store_compiled` accepts models with `a ? b : c`, anonymous functions and scaled inputs. `CAR1` works
    with `precision = Float32`. `load_fit(path; model)` no longer warns after a `DataModel` with a whole
    number as `t0`.
- `SAEM` and `MCEM`: an asymmetric start covariance matrix no longer changes or stops a fit
  (#754).
- `SAEMMAP` and `MCEMMAP`: the step that moves a mean together with its draws could lower the
  objective when the prior is not log-concave (#753).
- `Laplace` and `FOCEI` no longer report convergence when the optimizer never saw a finite
  objective (#753).
- `compute_uq(...; pseudo_inverse = true)` reported a standard error of 0 or a huge one for entries of a
  covariance matrix that the data do not determine. They are now `NaN`, with a message, and listed in
  the diagnostics as `undetermined_covariance`; so are the other entries of that matrix to whose
  variance the undetermined directions add more than 1 % (#753).
- `simulate_data` of ODE models could step over a short input window, could not simulate rows that
  read the solution at several times, and differed from the likelihood for a negative state to a
  negative whole-number power (#753).
- Hidden Markov outcomes (#748):
  - nested derivatives dropped the derivatives of the transition matrix and of the initial
    probabilities where the emissions carried more nested levels than these. The gradient was
    therefore wrong for a transition matrix that depends on random effects only (#742, #748);
  - the gradient was `NaN` for an emission probability of exactly 0, and `Bernoulli(1.0)` emissions
    gave `-Inf` in gradient calls;
  - second derivatives, and with them a `Laplace` fit, could be `NaN` when a hidden state had a very
    small weight (#751);
  - a state more than 700 log units behind the best one (87 with `precision = Float32`) was dropped
    for good, also when a later row needs it, for example in a chain that only moves forward. Such
    records are now filtered in log space. Records with several hidden Markov outcomes, with random
    effects that vary within the record, or in continuous time with a generator that differs between
    rows, still drop the state, as do the held-out scores of `fit_cv`, residuals, plots and
    hidden-state probabilities;
  - in continuous time, rounding errors of the matrix exponential gave impossible transitions a
    probability of about 1e-17. In models with an absorbing state, the log-likelihood and its
    gradient could be wrong when an observation contradicts the path. Such transitions now have
    probability 0, except within `AutoEnzyme()` gradients. A stationary probability of this size
    could be negative, which gave a log-likelihood of `-Inf`.
- Higher derivatives of a continuous-time Markov outcome with an acyclic generator lost their
  digits when two exit rates were nearly equal (`propagation_mode = :auto`). The matrix
  exponential now takes over earlier, the more so the higher the derivative. This also concerns
  the gradient of a `Laplace` fit, which takes third derivatives, at rates within a few percent.
  At nearly equal rates the derivatives of a path-sum coefficient that is exactly zero were
  dropped as well (#742).
- `Bool`, integer and tuple values of `@preDifferentialEquation` kept the value of their first
  evaluation in every later ODE solve of the likelihood (#748).
- `@formulas` evaluated calls in branches that are not taken, for example `log(WT / 70)` in
  `WT > 0 ? log(WT / 70) : 0.0`, which gave a log-likelihood of `-Inf` (#748).
- Parallel `Multistart` fits shared the covariate interpolants of the `DataModel`. Lagrange
  interpolation stores state while it is evaluated, so log-likelihoods could be wrong (#748).
- `SAEM` could estimate a residual SD as zero in models with two residual error terms, such as the
  combined error model `Normal(f, sqrt(s^2 + (p * f)^2))`. For one set of draws such an SD can be zero
  at the maximum, and since the derivative vanishes there on the log scale, the fit could not leave
  it again. The SDs of normal and log-normal outcomes without a closed-form update now average their
  variances with a step of at most 0.3. Fits of such models change (#744).
- The numeric M-step of `SAEM` and `MCEM` could almost stop moving on models with a numerically
  solved ODE. It carries an estimate of the curvature from one iteration to the next. The last, very
  short steps of a long line search put solver noise into this estimate, which could make it many
  orders of magnitude too large. These steps are now left out (#744).
- `SAEM` and `MCEM`: the closed-form update of a spread used the free maximizer of the mean also
  when the mean is a constant or held by a bound. The spread is now taken about the mean that the
  fit keeps, also for `re_cov_params` alone when the mean has a penalty or a prior. The mean of a
  `LogNormal` outcome is no longer updated in closed form when the standard deviation differs
  between rows. A parameter that occurs twice in the distribution of a random effect, such as the
  mean of `MvNormal([μ, μ], Diagonal([v1, v2]))`, got the update of the last component; it is now
  estimated by the numeric M-step. So is a parameter named in `re_cov_params` or `re_mean_params`
  that also sets something else in the model or whose update is not the maximizer, with a warning.
  Not noticed before were `m` in `Normal(m + β * x, ω)` with `β = 0` at the start, variances next to
  a covariance, and a mean whose spread differs between levels. A vector mean with declared bounds
  and a non-diagonal covariance is now estimated numerically, together with the covariance.
  `saem_closed_form_mstep` returns values inside the declared bounds, and its `θ` must hold the
  values of the constants (#748).
- `SAEM` and `MCEM` (also `SAEMMAP` and `MCEMMAP`) now respect the eigenvalue bounds of a
  `RealLiePSDMatrix`. The closed-form covariance update ignored them, and in `SAEM` the scale step
  and the variance floor of the annealing phase could move the matrix out of its bounds even with
  `builtin_stats = :none`. With one eigenvalue interval per block the closed-form update now clips
  the eigenvalues, which is the constrained maximizer; with pinned eigenvalues or different bounds
  within a block the matrix is updated numerically. Matrices without eigenvalue bounds, blocks or
  pins are updated as before (#741).
- `MiniBatch(SAEM(); em_variant = :scaled)` averaged the sums of the closed-form updates over the
  iterations but not the counts. With individuals of different size, the residual standard
  deviation depended on the last mini-batch, also through an outcome without a row in it that
  shares the parameter. The mean and spread of a random effect were off when mini-batches differ
  in their number of levels or their weights: in a test with weights 5 and 1, the mean was 0.46
  instead of 0.59. Sums and counts are now both averaged (#748).
- `SAEM` and `MCEM` with a hidden Markov outcome set the emission of a state that is never visited
  to mean 0 and standard deviation 1.5e-8, or a Bernoulli probability to about 2e-16. All emission
  parameters of such a state now keep their current values (#748).
- `Pooled` could freeze the wrong parameter when the outcome has small units, or depending on the
  order in which the parameters are declared, and still report convergence. Of the parameters that
  the plug-in value cannot tell apart, it now holds the one that changes the spread of the random
  effect most, for example `ω` of `LogNormal(log(V), ω)` (#748).
- `get_marginal_likelihood` and `get_loglikelihood_quadrature` could be off by thousands of units
  when the curvature at the mode of one individual nearly vanishes, because all quadrature nodes
  except the centre missed the integrand. The scale of the nodes is now at most about two prior
  standard deviations (#748).
- `get_marginal_likelihood` and `GHQuadrature`: a log-likelihood about one unit per individual or
  more too high when the standard deviation of a random effect is smaller than the rounding of its
  mean (about 1e-16 of it) (#748).
- The search for the empirical Bayes modes after `SAEM`, `MCEM` and `VEM`, and in
  `get_marginal_likelihood`, could stop far from the mode when random effects have large units or
  one standard deviation is much smaller than the others. Newton steps, which do not depend on the
  units, now finish it, also after an `inner_optimizer` chosen by the user (#748).
- `Laplace` returned the objective `Inf` for nested random effects of very different size. The
  diagonal shift of the inner Newton steps is now relative to each diagonal entry (#748).
- `Laplace` on ODE models: where a solve failed only with the third derivatives of the outer
  gradient, that gradient was silently zero for the batch in the fixed effects of the observation
  model, for example for a term `x^h` with `2 <= h < 3` in a state that starts at 0. It is `NaN`
  there now, which `nan_recovery` handles: by default the fit stops and is marked as not
  converged, and with `nan_recovery = :fd` it continues with finite differences (#742).
- Wald `vcov = :sandwich` of `MLE`, `MAP`, `Pooled` and `PooledMap` fits took the scores of the
  individuals by finite differences without a message, because automatic differentiation failed on
  a type conversion. They are exact now (#742, #748).
- Wald `vcov = :sandwich` with `pseudo_inverse = true` gave a small standard error for a direction
  without curvature: the scores vanish along it, so the sandwich product did too. The large
  variance of the pseudo-inverse is kept now, as for `vcov = :hessian`, where the curvature is
  zero up to rounding errors. Where a little curvature is left, rounding errors of the product
  could give wrong or negative variances; it is formed from the scores now. A variance estimated
  at zero is also recognized as a boundary estimate with `vcov = :sandwich` (#742).
- `RealLiePSDMatrix`: for a non-diagonal start value the eigenpairs are ordered by
  dimension (eigenvalue `i` belongs to the eigenvector closest to axis `i`) instead of
  ascending, so `eigenvalue_lower`/`eigenvalue_upper` and `fix_eigenvalues` refer to the
  dimension as documented, and the start rotation is close to the identity. The matrix is
  unchanged. A start value with an eigenvalue outside its bounds is now an error.
- `SAEM` moved a constant outside the declared bounds of its parameter to the bound. It is now
  used as given, as the warning says (#748).
- `Laplace` and `FOCEI` fits with `warm_starts = AcceptedWarmStarts(multistart_every = k)` could
  stop with a failed line search right after the multistart at an accepted iterate had replaced an
  empirical Bayes mode (#731). The mode with the higher log-joint can have the larger objective
  term, and the optimizer then compared every trial point with a value it could no longer reach.
  If a replacement raises the objective by more than 1e-4, the fit now starts a new solve from
  that iterate with the new modes; iterations, `maxiters` and `multistart_every` count over all
  solves of the fit. Optimizers that support `:refresh` re-evaluate as before, and
  `refresh = false` still continues with the old values. A mode is replaced only for a gain in the
  log-joint above 1e-3 instead of 1e-8, which solving the same mode again could reach on ODE
  models, and a batch whose replacements took part in two raises keeps its mode for the rest of
  the fit. The once-per-session warning about stale values is gone. Only fits with `warm_starts`
  are concerned.
- Closed-form ODE solutions with nearly equal rates were inaccurate in the fourth derivatives,
  which the exact Hessian of a `Laplace` fit needs (#742).
- `SAEM` no longer throws during setup when a fixed effect enters a random-effect distribution
  through a function with a restricted domain, for example `log(Emax)` with a start below 0.105
  (#725). The setup probes that look for parameters scaling a random effect moved the natural
  value by a factor or a shift without regard to its declared bounds. They now stay inside the
  bounds (moving the other way, or by 1%, where needed), and a probe the model cannot evaluate
  counts as no scale effect. Where the probes stayed inside the bounds before, the same parameters
  are detected as before; a parameter whose bounds leave no room even for a 1% move is no longer
  rescaled by the scale step.
- One failed ODE solve stopped `simulate_data` and `plot_vpc` with an error. The affected cells
  are now `NaN`, with one warning (#748).
- `x.WT` of a `ConstantCovariateVector` threw an error in the right-hand side of a numerically
  solved ODE (#748).
- Ctrl-C stops threaded loops after the running items, and `compute_uq` no longer swallows it
  (#748).
- ODE models with long dosing records: the default budget of 5000 solver steps covered the whole
  record, and with the tolerances of #728 a record with about 80 or more doses ran out of steps,
  which gave a log-likelihood of `-Inf`. The default is now 5000 steps plus 500 per event and
  covariate knot; an explicit `maxiters` replaces this default. This affected the development
  version and no release (#748).
- `simulate_data` with threads could keep observed values of an integer-valued outcome in the
  simulated data, without a message, because one task replaced the column while others wrote to
  it. This affected the development version and no release (#748).
- `SAEMMAP` and `MCEMMAP`: a spread that reached its bound or the edge of its prior support froze
  the other parameters. This affected the development version and no release (#748).
- `Laplace` with `adtype = AutoEnzyme()` failed with a `MethodError`, or gave a wrong
  gradient without a warning, when `@formulas` concatenates a scalar random effect with
  numbers of another type, for example `NN(vcat(η, t), ζ)` or `NN(vcat(η + a, 1), ζ)`.
  Enzyme's reverse rule for such a `vcat` or `hcat` does not handle dual numbers; the Enzyme
  extension now has one that does (#709).
- `Laplace` and `FOCEI` with `adtype = AutoEnzyme()` gave wrong gradients, without a
  warning, for batches with 3 or more random-effect coordinates (a vector random effect, or
  random effects on two grouping levels): the reverse pass paired the Hessian weights with
  the Hessian entries in a different order. This affected the development version since the
  reverse-mode outer gradient (#709) and no release.
- `Pooled`, `MCEM` and the dev-API log-likelihood gradients with `adtype = AutoEnzyme()`
  threw an `EnzymeNoTypeError` for a network in `@formulas` under Enzyme's default strict
  aliasing: the cross-individual stacking (#406) is now skipped inside Enzyme. This affected
  the development version and no release.
- `precision = Float32` with `float32_polish = false`: a fit whose Float32 phase stopped on
  a zero step now reports `get_converged` as `false`, as its warning says (#412).
- `Laplace`, `FOCEI` and `GHQuadrature` (#751):
  - with nested or crossed random effects, the search for the empirical Bayes modes could end in
    worse modes than the search without block structure. This is repaired for batches with at most
    `max_dim` (32) random effects; larger batches keep the previous step;
  - `FOCEI` used a gradient of 0 when only the ODE solve with derivatives failed. The gradient is
    now `NaN`, and the fit is reported as not converged;
  - `Laplace` and `FOCEI` could report the internal value of an infeasible point as the objective,
    which then also entered AIC and BIC. They now report `Inf` when no finite value exists;
  - `GHQuadrature` marks a fit as not converged when a mode is near a point where it splits in two,
    as `Laplace` does;
  - `get_marginal_likelihood` and `GHQuadrature` could run forever when the Hessian at a mode is
    not finite;
  - a start value that is moved away from an infeasible point stays inside the bounds, and
    `GHQuadrature` moves a start with an invalid random-effect scale instead of stopping.
- `MiniBatch(SAEM())` used random effects of zero for individuals that had not been drawn yet, which
  could stop the fit or end far from the optimum, and still reported convergence. It now draws every
  individual before the first M-step, and reports convergence only if the score at the estimate
  confirms it. Without this check (`louis = false`, `anneal_to_fixed` or more than 30 free
  coordinates) such a fit is always reported as not converged (#751).
- `MCMC` with `theta_0_untransformed` stopped with a `MethodError` for a covariance matrix with an
  inverse Wishart prior (#751).
- `plot_vpc` of a `BayesVEM` fit simulates from draws of the posterior, as for `MCMC` and `VI`, and
  not from the estimate alone; `mcmc_draws` (1000 by default) replaces `n_simulations` there (#751).
- `SAEM` and `MCEM` used closed-form updates in two cases in which they are wrong: for a residual
  standard deviation that is multiplied by a random effect or a covariate effect, and for emission
  parameters of hidden Markov outcomes that the update does not fit, for example one mean shared by
  two states. These parameters are now estimated numerically (#751).
- ODE models whose solves need the default solver pair for stiff problems could save wrong states
  just before a dose or another event. The cause is an error of OrdinaryDiffEqCore before 4.20,
  which NoLimits now avoids (#751).
- A solver step with time `NaN` stopped the fit of an ODE model with a stepwise covariate with an
  `InexactError`. The point now counts as infeasible (#751).
- `simulate_data` with several threads lost vector-valued draws of an outcome column in which every
  value was missing (#751).
- Models built in parallel threads in one module could overwrite each other (#751).
- The gradient of outcomes such as `truncated(Geometric(p); lower = 0)` was `NaN` (#751).
- A start vector of probabilities, or a row of a transition matrix, with almost empty last states
  stopped with a `DomainError`. Transformed start values of such parameters can change in the last
  digits (#751).
- `objective_and_gradient` failed for a model with `@helpers` that was built in the same function
  call (#751).
- Clearer messages for a failed ODE solve whose right-hand side is not finite, for random effects
  that vary within an individual of an ODE model, for a missing constant covariate and for an
  outcome distribution without a `rand` method (#751).

## v0.4.0

### Breaking

This release changes the plotting API without deprecation paths:

- The plotting extension is drawn with AlgebraOfGraphics (#383). It now loads only when
  a Makie backend **and** AlgebraOfGraphics are loaded: write
  `using CairoMakie, AlgebraOfGraphics` (AlgebraOfGraphics is a new weak dependency,
  compat 0.13.2; Makie compat raised to 0.24.4). Calling a `plot_*` function without
  them raises a `MethodError` hint naming both packages.
- `return_panel = true` returns an AlgebraOfGraphics-based panel for `combine_plots`;
  the closure-based `MakiePanel` layer is removed and `combine_plots` accepts only such
  panels (anything else raises an `ArgumentError`).
- Removed keywords (passing them now raises a `MethodError` like any unknown keyword):
  `ncols` of `plot_emission_distributions` (the figure is always an individuals x
  states grid) and of `plot_random_effect_pairplot` (the matrix layout follows the
  number of variables); `rng` of the `DataModel` methods of `plot_hidden_states` and
  `plot_emission_distributions` (they draw nothing at random).
- Keyword names: the `plot_path` alias of `save_path` is removed from every plot
  function (use `save_path`); `plot_vpc`'s `kwargs_plot` is renamed `kwargs_layout`, as in
  every other plot function. `plot_shrinkage`, `plot_multistart_waterfall` and
  `plot_multistart_fixed_effect_variability` gain `kwargs_layout` (Figure attributes);
  the figure `size` of `plot_multistart_fixed_effect_variability` moves from
  `kwargs_subplot` to `kwargs_layout`. Passing a removed keyword raises a `MethodError`.
- Histogram scale: a histogram drawn on the same axis as a density curve is now a
  density (area 1, y axis "Density") instead of a probability histogram:
  `plot_residual_distribution(...; residual = :quantile)` (with the N(0,1) density),
  the diagonal of `plot_random_effect_pairplot` when `kde_bandwidth` is given,
  `plot_random_effect_standardized` with `show_hist = true, show_kde = true`, and the
  normalizing-flow histograms (`flow_plot = :hist`) of `plot_random_effects_pdf` and
  `plot_random_effect_distributions`, which stand for the PDF on a "Probability
  Density" axis. Histograms without an overlaid density keep probability
  normalisation (bar heights sum to 1).
- `plot_vpc` legend and line styles: colour marks the source (observed / simulated),
  line style the percentile. The median is solid and each pair of outer percentiles
  dashed (inner pairs dash-dotted, then dotted), with one legend entry per group:
  `obs median`, `obs 5–95%`, `sim median`, `sim 5–95%` (named after the requested
  percentiles) instead of one entry per percentile (`sim 5.0%`, `sim 50.0%`, ...). The
  observed percentile lines of the default kernel method now have legend entries too.
- Figure layout and order (see Changes): one figure legend instead of per-panel
  legends, linked shared axes, facet titles as figure labels instead of `ax.title`,
  individuals in data order.

### Deprecations

- `Laplace`/`FOCEI`/`FOCE` keyword `theta_tol` is deprecated and will be removed in the
  next breaking release (#588). A positive value reuses objective, gradient and mode
  values within the tolerance, so the fit cannot resolve θ below it and ends at a less
  accurate estimate. Setting a nonzero value emits a deprecation warning; the behaviour is
  unchanged. The docstring now describes what the option does.
- `Laplace` keywords `use_hutchinson` and `hutchinson_n` (also of
  `laplace_marginal_gradient`) are deprecated and will be removed in the next breaking
  release (#588). With ForwardDiff the Hutchinson trace estimate is slower than the exact
  default for every `hutchinson_n` and makes the gradient stochastic. A non-default value
  emits a deprecation warning; the behaviour is unchanged. The docs example using them is
  removed.
- Keyword `jitter` of `get_loglikelihood_quadrature` and `get_marginal_likelihood` is
  deprecated and will be removed in the next breaking release (#594). It has no effect;
  setting it emits a deprecation warning.

### Changes

- New estimator `HMMEM` for models with an HMM outcome and random effects: an SAEM
  phase (MCMC over the random effects, closed-form Baum–Welch M-step where possible),
  then MCEM from the SAEM estimate. It reuses the SAEM and MCEM drivers; the result is
  the MCEM fit.
- Hidden Markov models are faster and scale to more states and parameters:
  - `DiscreteTimeDiscreteStatesHMM` and `ContinuousTimeDiscreteStatesHMM` accept a vector
    of emission distributions besides a tuple; a vector keeps compilation short for many
    states.
  - ForwardDiff gradients and Hessians of the HMM likelihood use a hand-written reverse
    pass of the forward filter for univariate and multivariate HMM outcomes (one HMM
    outcome per model). Its value-level work is
    shared across ForwardDiff chunks, and emissions that are equal on every row are
    differentiated in their own parameters. Results equal the previous ones up to
    rounding.
  - `@formulas` nodes and subexpressions that do not depend on the row (fixed effects,
    random effects, constant covariates) are evaluated once per individual instead of on
    every row.
  - The continuous-time forward filter checks the generator's graph once per individual
    instead of on every row; uniformization stops after as many terms as the graph needs
    instead of at least one per state, with a vectorized inner loop. Values are equal up to
    rounding. Laplace's inner η-Hessian uses the generic Dual filter for continuous-time
    HMMs whose generator does not depend on the random effects (the hand-written gradient
    made it several times slower there). When a Δt repeats within an individual (regular
    sampling), the forward filter builds the transition matrix exp(QΔt) once and applies it
    at each step (1.6–4× faster filter for K = 5–50).
  - Transition and generator matrices are validated on their values, once per matrix
    object, instead of on every row with all derivative parts.
  - Comprehensions over a literal range in `@formulas` (`[f(k) for k in 1:K]`) compile to
    a typed loop; before, their result was untyped and every use of it was dispatched at
    run time. An empty range now gives `Any[]`.
  - `pooled_init` accepts an `SAEM` instance as pre-fit. For HMM outcomes the closed-form
    SAEM is fast, and `Laplace` started from it converges in far fewer iterations.
  - SAEM detects closed-form Baum–Welch M-steps for `DiscreteTransitionMatrix`
    transition matrices and for Normal (mean, also with an additive random-effect offset,
    and SD), Poisson and Bernoulli emission parameters of discrete-time HMM outcomes.

- Default behaviour: the inner solve of `Laplace`, `FOCEI`, FOCE and `GHQuadrature` now stops
  on a step of `1e-8` instead of `1e-10` (`NewtonInner(x_abstol = 1e-8)`, #683). With
  `1e-10` most solves stopped only after repeated step halving at the noise floor of log f,
  and some fell back to LBFGS. In smoke runs a Laplace fit of a transit-compartment model and
  a FOCEI fit of a three-compartment model took about half the time, with the -2LL changed by
  at most 0.002. Pass `inner_optimizer = NewtonInner(x_abstol = 1e-10)` (FOCEI:
  `NewtonInner(curvature = FisherInformationCurvature(true), x_abstol = 1e-10)`) for the
  previous default. The finite-difference Wald Hessian of `Laplace`/`FOCEI` solves its inner
  problems with `x_abstol = 1e-12` (unless the fit set a tighter value), as the mode error of
  a step-stopped solve would be divided by the difference step.
- `VEM` gains `refine_tol = 5e-4` (Refs #685): the L-BFGS stage of the refinement hands over
  to the Newton finish as soon as one iteration lowers the objective, the negative marginal
  log-likelihood, by less than `refine_tol` (1e-3 in -2 log-likelihood). This is a normal
  stop, not `refine_stalled`; the Newton finish decides convergence as before, and the
  restarts for a collapsed random-effect standard deviation run without the stop. In smoke
  runs (seed 1, 4 threads) on two ODE models it removed the last two L-BFGS iterations; the
  warm fit time went from 81 s to 69 s and from 141 s to 126 s, with -2 log-likelihoods
  within 0.002 of the previous default. `refine_tol = 0` restores the previous rule.
- Closed-form linear ODEs (#675): a two-state system in the `:linear` (matrix-exponential)
  mode, and a forced `:bateman` segment, now advance by scalar formulas instead of a matrix
  exponential. With `closed_form = :all`, the ForwardDiff gradient of a two-compartment
  model was slower than the numerical ODE solution and is now faster than it; the value
  pass is also faster. Results agree with the previous closed form to rounding error. Systems with three or more states still use the matrix exponential.
- Default change: `closed_form = :auto` (the default) now also solves a whole two-state
  constant-coefficient linear system in closed form, such as a two-compartment IV model
  (Refs #675). Before, only diagonal systems and the two-state Bateman (one-compartment
  oral) case took the closed form, and other linear systems were integrated numerically.
  In smoke runs the ForwardDiff gradient of such models is 3 to 5 times faster. These
  models now ignore `alg`, `fallback_alg`, the solver `kwargs` and `ode_kwargs`; use
  `closed_form = :off` for the numerical solve. Linear systems with three or more states
  stay on the numerical path under `:auto`.
- `Laplace`, `FOCEI` and FOCE fits keep the empirical Bayes modes of the lowest objective the
  optimizer evaluated, together with its parameters (#674). Where these belong to the returned
  estimate, the post-fit check compares them with the freshly solved modes and, per individual,
  starts the final solve from the mode with the higher log-joint density. Fits with
  `warm_starts` or mini-batching are unchanged, as are fits where the fresh modes are already
  the better ones.
- `Laplace`, `FOCEI` and FOCE: a gap between the objective at the tracked and at the freshly
  solved modes is reported with the freshly solved modes and marks the fit as not converged
  (Refs #674).

- Default behaviour: `SAEM(auto_small_n_chains)` defaults to `nothing` (Refs #684), which
  keeps the automatic chain increase for few individuals except for models with a
  numerically integrated ODE (not wholly closed form), which now run `n_chains` chains. On an
  indirect-response ODE model with 40 individuals (test fits, three seeds) this halved the
  fit time; the -2 log-likelihood was 0.4 to 0.8 higher. `true` restores the previous
  behaviour; models without an ODE or with a closed-form ODE are unchanged.
- Default behaviour: `SAEM` and `MCEM` default to the new `louis = :deferred` (#642). The
  post-fit Louis phase (`louis_draws` E-steps or draws, about half of the warm fit time on
  small ODE problems) now runs at the first `compute_uq(res; method = :wald)` that uses it,
  from copies of the fit's final chains and random-number streams, so the information and
  the Wald results are bitwise those of `louis = :posterior`; the result is cached in the
  fit. Estimates are unchanged. Differences from the old default `:posterior`, which stays
  available: `get_notes(res).louis.status` is `:deferred` after the fit; SAEM decides
  `converged` (and `get_notes(res).score_check`) with the 50-E-step check that
  `louis = false` uses, so `get_converged` can differ from the old default for the same seed;
  a fit made with `store_data_model = false` needs `compute_uq(res; dm)` with the fitted
  data; `save_fit` drops the deferred state. `MCEM(louis = :online)` stays eager.
- The closed-form M-step of `SAEM` and `MCEM` (also through the `saem_*` and `mcem_*`
  primitives) now covers the residual SD of a Normal outcome with a proportional standard
  deviation, `Normal(f, σ * g)` such as `Normal(f, σ * f)`: σ² is the mean of
  `(y - f)² / g²` over the draws, as in saemix (#642). It applies to an autodetected `σ`
  that occurs nowhere else, and only while no parameter of the numeric M-step enters
  `@formulas` or the differential-equation blocks; a model with an RE-distribution mean for
  every structural parameter then needs no numeric M-step and no derivative of the model.
  An iteration with a draw at `g = 0` adds no statistic (the first such iteration uses the
  numeric M-step). Seeded `SAEM` and `MCEM` results of such models change within Monte
  Carlo error.
- `SAEM` with the `SaemixMH` sampler: the likelihood pass for the progress value
  (`progress`, `verbose` or `store_obsLL`) also provides the start of the next E-step for
  the first chain, which saves one likelihood pass per iteration (#642). Estimates are
  unchanged. The value shown and stored in `obsLL_hist` is now evaluated at the state of
  the first chain; it differs from the value before in iterations in which the scale or
  centering step moved the random effects.
- Default change: `SAEM` runs up to `maxiters = 600` iterations instead of 300 (#637).
  `t0` and `anneal_iters` stay `maxiters ÷ 2`, so the stabilization phase has 300
  iterations instead of 150. The convergence check runs in iterations 307, 331, 356, 406
  and 506 (before 157, 181 and 206), and the earliest early stop is at iteration 382
  (before 232). A fit that does not stop early takes about twice as long. Seeded `SAEM`
  results change; `SAEM(maxiters = 300)` gives the schedule from before.
- `RealLiePSDMatrix` with `fix_eigenvalues`: when two or more fixed eigenvalues of one block
  are equal (log-eigenvalues within `sqrt(eps())`, which are then set to one value), the
  rotation coefficients between these dimensions are no longer free parameters (#630).
  Rotations between them leave the matrix unchanged, so the Jacobian of the map from the
  free coordinates to the matrix was rank-deficient: optimizers had a flat direction, and
  the `MCMC` log prior was `-Inf` or decided by rounding. Such a block has one free
  coordinate fewer per pair of equal fixed eigenvalues, which changes the length of its
  transformed vector and bounds, its chain columns `name[1]`, ..., `name[d]` and its UQ
  slots; an identity start with two fixed eigenvalues is such a case. Blocks without equal
  fixed eigenvalues are unchanged. `MCMC`, `VI` and `:mcmc_refit` raise an error for a block
  that holds equal fixed eigenvalues together with two or more other dimensions, or several
  groups of equal fixed eigenvalues.
- `logabsdetjac` for a `RealLiePSDMatrix` with fixed eigenvalues returns the volume element
  `log(det(J'J)) / 2` of the structured set, the term of the restricted `MCMC` prior
  (#633). Before, it returned the log determinant of a square sub-Jacobian on a QR-pivoted
  subset of the matrix entries, which differs from it by a parameter-dependent amount. Other
  blocks are unchanged.
- Wald `compute_uq` at an estimate whose Hessian is not positive definite returns `NaN`
  standard errors, covariances, intervals and draws for the parameters that load on the
  negative directions, and finite values for the others (#602). Before, the negative
  eigenvalues of the covariance were set to zero and these parameters got standard errors
  close to zero; with `vcov = :sandwich` there was no warning either. A warning on every
  call names the parameters, the diagnostics list them as `indefinite_parameters`, and
  `summarize` and `plot_uq_distributions` report them. Results at a positive definite
  Hessian are unchanged.
- Wald standard errors, draws and the check for a degenerate sandwich no longer depend on
  the units of the parameters (#608). Before, when the standard errors of correlated
  parameters differed by a factor of about 1e7 or more, the smaller ones could be wrong. A
  positive definite covariance is now returned as computed, and a projection works on the
  matrix scaled to unit diagonal. The eigenvalues in the diagnostics (`vcov_min_eig_raw`,
  `vcov_min_eig_used`, `vcov_min_eig_rel`) refer to that scaled matrix.
- `SAEM` with `anneal_to_fixed` on a random effect shared by several individuals (e.g. a
  site-level effect) no longer fails with a `BoundsError` in the final EBE pass (#540). The
  last E-step draws used as EBE multistart candidates are mapped onto the batches of that
  pass, which pins the annealed levels and so splits the SAEM batches.
- `SAEM` `anneal_to_fixed` ends at the new keyword `anneal_iters` (default `maxiters ÷ 2`)
  and keeps the final SD afterwards (#540). Before,
  `:exponential` and `:linear` reached `anneal_min_sd` only at `maxiters`, and the annealed
  prior moved Q until then, so an annealed fit never passed the drift stopping test. The
  stopping test now uses only iterations after `anneal_iters`, and annealed fits stop early
  with the default tolerances. Annealed estimates change. `:gamma` now decays from
  `tg = min(t0, anneal_iters ÷ 2)` and ends at `sd0 * (anneal_iters - tg)^(-kappa)`
  instead of `sd0 * (maxiters - t0)^(-kappa)`.
- `MCEM` with the `MCEM_IS` E-step no longer warns that `lb`/`ub` are ignored for
  closed-form parameters: that E-step disables the closed-form M-step, so the bounds apply.
- `simulate_data` draws each individual from its own child rng seeded from `rng`
  (#497), so seeded output is the same for `EnsembleSerial()` and `EnsembleThreads()`
  and for any thread count. This changes seeded `simulate_data` output once, serial
  runs included. Errors in the threaded loop are rethrown unwrapped, as in the serial path.
- `crossing_time`/`crossing_rootval` detect a crossing that returns within one solver
  step, and a state that starts exactly on the level has crossed at `t0` in both
  directions (#482). Both functions now have docstrings.
- `Laplace`, `FOCEI` and `FOCE` outer gradients are correct for `Distributions.Laplace`
  outcomes whose empirical Bayes modes lie on a kink of the log-joint (an observation
  with zero residual) (#510). The mode derivative and the envelope term now follow the
  active kinks; before, the gradients of location parameters had relative errors of
  0.4 to 0.96, so gradient-based fits stopped at non-stationary points. Objective values
  are unchanged, as are models without such outcomes.
- The post-fit check of the empirical Bayes modes (`Laplace`, `FOCEI`, `FOCE`,
  `GHQuadrature`, the final EBEs of `SAEM` and `MCEM`) judges a mode on a kink of a
  `Distributions.Laplace` outcome on its active kinks (#510). The gradient of the log-joint
  is not zero there, so the warning "do not satisfy the EBE gradient tolerance" and the
  final-EBE rescue multistart fired for correct modes; they now fire only for a mode that
  is not stationary on its kinks. Coordinates held on a support edge are judged together
  with the kinks, and the warning mentions the bounded support of a random effect only when
  a failing mode lies near its support edge.
- Batches of nested random effects whose modes lie on kinks of a `Distributions.Laplace`
  outcome take the structured per-individual gradient path of `Laplace` and `FOCEI`
  instead of the dense one (#510); on a two-level example the gradient is 3 to 24 times
  faster. Values are unchanged.
- `Laplace` uses the Fisher-information curvature of `FOCEI` in a batch with a
  `Distributions.Laplace` outcome (#628). The exact Hessian at an empirical Bayes mode on a
  kink of such an outcome (an observation with zero residual) is one-sided, on the side
  given by the sign of a residual of about 1e-15, so the objective moved by up to 0.75
  between parameter values 1e-6 apart and was `-Inf` on one side for some models.
  `Laplace()` now has the objective and gradient of `FOCEI()` for these models, also where
  the prediction is linear in the random effects, so their `Laplace` objective values and
  estimates change, and the warning of #468 is no longer given for them.
  `laplace_marginal`, `laplace_marginal_gradient` and `objective_and_gradient` with
  `Laplace()` do the same, also when `curvature = ExactHessianCurvature()` is passed. A
  batch that also has an outcome family without closed-form Fisher information keeps the
  exact Hessian, and `fit_model` warns.
- `GHQuadrature` scales the rule of a batch with a `Distributions.Laplace` outcome by the
  same Fisher-information curvature (#665), in the value and in the gradient, which carries
  the derivative of a mode held on a kink. The rule was scaled by the exact Hessian, which
  is one-sided at such a mode, so the objective moved by up to 0.70 at level 3 between
  parameter values 1e-6 apart. `GHQuadrature` objective values and estimates of these
  models change, as do `ghq_marginal` and `objective_and_gradient` with `GHQuadrature`, and
  the warning of #468 is no longer given for them. A batch that also has an outcome family
  without closed-form Fisher information, or a bounded-support random effect, keeps the
  exact Hessian, and `fit_model` warns; in a batch of the first kind the gradient now
  carries the derivative of a mode held on a kink as well, and `get_marginal_likelihood`
  takes the exact Hessian, where it raised an error.
- `GHQuadrature` (#692): a batch whose empirical-Bayes mode is not stationary is lifted to
  the outer Duals, so the gradient carries the derivative of the mode. `level = :auto` uses
  the full tensor grid of the one-dimensional rules for a batch of several random effects
  when it has at most 2000 nodes, and the Smolyak grid otherwise. New keywords:
  `scale_fallback = :prior` (default; `:jitter` and `:gauss_newton` scale the nodes of a
  batch whose `-H` at the mode is not positive definite) and `laplace_start = false`
  (`true` starts the quadrature fit from a `Laplace` fit, noted in
  `get_notes(res).laplace_start`). Fits with `level = :auto` and several random effects per
  batch change their objective value and estimate.
- `get_re_indices(dm, i::Int)` looks `i` up as a primary-id value first and as a
  position only otherwise, as `get_individual` does (#488).
- `simulate_data` uses eager interpolants for lazy Vern solvers on dense solves with
  infusions (#479).
- `Laplace` and `FOCEI` take `multistart_progress = true` (#443): a progress bar over the
  individuals for each objective evaluation in which the inner EBE multistart can run (no
  usable warm start, e.g. the first evaluation, and the `AcceptedWarmStarts` multistarts),
  with the gradient norm and `log f` before and after the multistart, starts evaluated,
  rounds and the total `log f` gain. Results are unchanged.
- Nested random effects (#408): a random-effects batch with several individuals and a
  small shared block (e.g. subject-level REs inside experiment-level REs) is now solved
  through its block-arrow structure. Gradients and Hessians of the log-joint are taken
  per individual, and the inner Newton step, the log-determinant and its gradient go
  through the Schur complement on the shared random effects. This applies to Laplace,
  FOCEI and the mode solves of GHQuadrature and MCEM. Such batches now use `NewtonInner`
  whenever one individual's and the shared random effects each fit in `max_dim`, where
  they previously fell back to LBFGS above 32 dimensions. Results agree with the dense
  path to rounding. The new `Laplace`/`FOCEI` keyword `batch_threading = false` spreads
  the per-individual work of such a batch over all threads (with
  `serialization = EnsembleThreads()`); results are bitwise identical either way.
- New scale `Logit(a, b)` for `RealNumber` and `RealVector`: the logit transform on a
  finite open interval `(a, b)`, usable per element in mixed `RealVector` scales.
  `Logit(0, 1)` is identical to `:logit`. Wald intervals and densities use the closed
  logit-normal form mapped to `(a, b)`.
- `:logit` (and `Logit(a, b)`) parameters now reject a finite `lower`/`upper` outside the
  domain `[0, 1]` (`[a, b]`) with an error. Such bounds were previously ignored silently.
- Plot layout defaults (#383), the same for every `plot_*` function: one figure-level
  legend below the panels that wraps into several rows when it does not fit the figure
  width (no per-panel `axislegend`; no legend for a single unlabelled series); shared
  axes are linked with inner tick labels and
  repeated axis labels hidden; panels wrap row-wise `ncols` wide; individuals and other
  categories appear in the order they first occur in the data (before, string ids were
  drawn `s1, s10, s11, ..., s2`), an explicit `individuals_idx` keeps the given order;
  `kwargs_subplot` (Axis) and `kwargs_layout` (Figure) attributes win over the
  defaults. Facet titles are figure labels, not `ax.title`. `calculate_plot_size` no
  longer shrinks panels below half of the base panel size when many panels are drawn
  (50 individuals at `ncols = 1` got 48 px per panel). `combine_plots` gains
  `link_x`/`link_y`. `plot_dv_pred` gains `return_panel`. Fonts, facet labels and the
  legend of figures larger than about 800 units grow with the figure (by the square
  root of the size ratio, at most 1.5x), so tall grids stay readable when viewed scaled
  down; explicit sizes in `kwargs_subplot` win. A function with nothing to draw returns
  the message on an empty figure instead of an empty 0..10 axis. PIT histograms
  (`plot_random_effect_pit`, `plot_residual_pit`,
  `plot_residual_distribution(...; residual = :pit)`) use uniform bins on [0, 1] and
  x limits [0, 1]. The multistart waterfall draws near-equal objectives as offsets from
  the best value in units of a power of ten (best value in the subtitle).

- Plotting bugs fixed in the port (#383):
  - residual and random-effect plots failed for any `kwargs_subplot` (it was splatted
    positionally into the axis constructor);
  - `plot_fits(...; plot_func = median)` on vector-valued observables raised a
    `BoundsError` (a statistic undefined for a multivariate distribution is now a gap),
    and shared y limits of `:vector` marginal figures used all components instead of
    the plotted ones;
  - `plot_fits` density heatmaps painted the whole grid where the density is zero (the
    colormap now starts transparent);
  - `plot_random_effects_pdf` accepted invalid `levels`/`individuals_idx`;
    `plot_random_effect_pairplot` and the other random-effect plots did not validate
    `ncols`; histogram bars lost per-panel bin widths; pairplot blocks of different
    size were misaligned; Greek random-effect names were uppercased (`η` shown as `H`);
    panels without data are dropped instead of left empty;
  - HMM plots raised a raw `FieldError` for an unknown observable (now an
    `ArgumentError`, also for non-HMM and univariate observables); emission
    distribution panel titles overlapped (now state column and individual/time row
    labels); `figure_layout = :vector` honours `kwargs_layout`;
  - non-finite residuals (e.g. an `Inf` logscore) produced infinite axis limits (now
    dropped with a warning); `ncols`, `bins` and `kde_bandwidth` are validated up front;
  - `plot_uq_distributions` on profile-likelihood UQ errored (now draws the interval
    spans and estimates; histogram mode gives a clear error); `plot_vpc` validates
    `observables` and `ncols` up front; `plot_observation_distributions` keeps separate
    y labels for PMF and PDF panels;
  - `plot_em_trajectories` failed on fits reloaded with `load_fit` and labelled the
    iteration axis "(xk)" (now uses the true iteration); user `kwargs_subplot` limits
    were overridden in `plot_dv_pred`/`plot_dv_ipred`/`plot_wres_pred`, which now also
    support logarithmic axes; the multistart waterfall title was clipped and its tick
    labels collapsed when objectives agree to many digits; the FE-variability
    `:quantiles` mode had no legend;
  - user `limits` in `kwargs_subplot` were overwritten by the computed facet limits;
    shared limits on logarithmic axes could reach <= 0 (now padded multiplicatively
    on the positive values) in `plot_fits`, `plot_data`, `plot_fits_comparison` and
    `plot_residuals`;
  - PIT histograms were binned over the data range (very thin bars, and the `1 / bins`
    reference line of `plot_residual_distribution(...; residual = :pit)` was wrong);
  - `plot_observation_distributions` defaulted to the first id in sorted order instead
    of the first individual in the data; `plot_fits_comparison` with a model named
    `"data"` merged it with the observed data (now an error); `plot_vpc` drew the
    median line dotted for percentile lists whose middle value is not 50.

- `load_fit` rebuilds the DynamicPPL model of a VI fit from its `DataModel` when the
  Turing extension is loaded, so `sample_posterior` on a reloaded VI fit returns
  natural-scale draws (before: linked-scale draws, e.g. `log σ`). Without Turing, or
  when the rebuild fails, a warning says the draws stay on the linked scale.

- SAEM and MCEM results record `diagnostics_every` (the stride of
  `diagnostics.θ_hist`) in their notes, so EM trajectories of reloaded fits have exact
  iteration numbers (inferred for files saved before this change).

- `Laplace` and `FOCEI` use a one-sided Laplace approximation near the support edge of a
  bounded univariate random effect whose density is finite and positive at the edge
  (`Exponential`, `Uniform`, `truncated(...)`) (#525). Modes pushed against the edge are
  solved as a constrained maximisation, and each such coordinate adds
  `u²/2 + log Φ(z - u)` to the batch term (`z`: distance of the mode from the edge, `u`:
  outward slope on the edge, both in posterior standard deviations), the Gaussian integral
  over the support side of the edge, with an exact outer gradient. This changes the
  objective of fits with modes on the edge (it was unbounded for an `Exponential` random
  effect) and with interior modes within about 8 posterior standard deviations of such an
  edge (the standard formula overestimated them by up to `log 2` per level; the change
  is below `1.4e-3` beyond 3 standard deviations). All other values are unchanged bit for
  bit. After the fit an `@info` message names the random effects with modes on the edge.
  Where the approximation cannot be applied, a warning names the random effect and the
  fit is marked as not converged; the EBE gradient warning names bounded-support random
  effects. `laplace_marginal`, `laplace_marginal_gradient` and `objective_and_gradient`
  follow. A bounded random effect whose modes all lie on the support edges (e.g.
  `Uniform(-1, 1)` with data far outside) is now fitted with this approximation; the
  infeasible-fit result reported for that case since #247 (objective at the infeasibility
  wall, not converged, a note in the summary) no longer occurs there (#525). A stored
  mode on an edge is the floating-point number next to the edge inside the support (`1e-50`
  inside for an edge at 0).
- `Laplace` and `FOCEI` keep the density of a `Gamma`, `Erlang`, `Chisq`, `Chi`, `Weibull`,
  `Rayleigh` or `Beta` random effect (also shifted, scaled or truncated) exact and expand only the
  rest of the integrand, at the mean of the approximating density (#609, #601). The value is the
  exact marginal for a Gaussian outcome that is linear in one such effect, for every shape. Before,
  the objective was `-Inf` for a shape below 1 with a mode at the edge, jumped at shape 1, was wrong by
  1.3 per level at a shape of 1.01 and by more closer to 1, and favoured a collapsing `Weibull` scale
  by up to 0.07 per level. Objectives and estimates of all models with such random effects change,
  also for shapes far from 1. For other outcomes an approximation error remains, which grows for
  shapes below 2 (about 1 per level in the worst tested cases with a monotone mean, at a shape of 0.3).
  Batches that also have a `Distributions.Laplace` outcome or random effect, or a random effect with
  another support edge such as a truncated `Normal`, keep the standard formula and warn when its
  estimated error exceeds 0.1 for an individual.
- The empirical Bayes estimate of a random effect whose density is infinite at its support edge
  (`Gamma`, `Weibull` or `Beta` with a shape below 1) is held next to the edge when the mode solve runs
  into it, and counts as converged. `GHQuadrature` no longer warns about such modes (#594).
- `GHQuadrature`, `ghq_marginal` and `get_marginal_likelihood` are accurate at low levels for
  `Gamma`, `Exponential`, `Weibull` and `Beta` random effects and affine maps of them, also with
  several random effects per batch (#617). The nodes of these random effects are now placed by
  an approximation of the log integrand that contains the exact prior terms, and their
  one-dimensional rules are finer. For models with such random effects `level = :auto` is 7
  (before: 5) when the largest batch has 2 dimensions and 4 (before: 3) when it has 4. Before, the log marginal of one batch at the default level
  was off by 0.06 to 0.47 for values near the support edge and the errors added up over the
  batches: in a simulation of 40 individuals with a `Gamma` slope and a `Normal` intercept, the
  objective of the default fit was 3.3 too large and the estimated shape was 1.16 (simulated:
  0.5). It is now off by less than 0.001, with an estimate of 0.50. Objectives and estimates of models with such
  random effects change; all other models are unaffected.
- `GHQuadrature` fits models whose random effect has an estimated scale, such as
  `0.2 + b * Gamma(k, 1.0)` or `a + b * TDist(5.0)` (#620). Before, the gradient stopped with
  "unsupported support for distribution LocationScale".
- `GHQuadrature`, `ghq_marginal` and `get_loglikelihood_quadrature` center the rule at the mode
  for random effects that are bounded only from above, such as
  `truncated(Normal(m, s); upper = 0.0)` or `c + (-b) * Gamma(k, 1.0)` (#619). The start of the
  mode search was not found for these, so the search started at the prior and could end away
  from the mode or keep the prior-centered rule: marginal log-likelihoods were off by any
  amount, without a warning. The results now equal those of the mirrored model. `ghq_marginal`
  and `GHQuadrature` fits warn when a batch keeps the prior-centered rule although its mode is
  more than one standard deviation of the reference variable away from the center.
- With `warm_starts = AcceptedWarmStarts(...)`, a mode that the multistart at an accepted
  iterate finds on the support edge of a bounded random effect is held just inside
  the edge, as in the inner solve (#525). Before, it was stored where the unconstrained
  local run stopped (e.g. exactly on the edge), so the one-sided approximation did not
  treat it as an edge mode and the EBE gradient warning fired.
- `MAP` and `PooledMap` add the finite support of a univariate prior on a scalar
  parameter to the optimizer box (#525), so a posterior mode on the edge of the prior
  support is found without declared bounds. Every such fit now runs the box-constrained
  optimizer (`Optim.Fminbox` for Optim.jl optimizers), also when the mode is interior:
  iteration paths, the meaning of `maxiters` and run time change, estimates agree to
  optimizer tolerance. `PooledMap` warns when an estimate lies on an edge of the prior
  support.

- `predict` returns the observed value of each row in a new column `y` (the `y` column
  of `get_residuals`), between `observable` and `prediction`. Rows without an
  observation, for example in new data, hold `missing`. This applies to every
  `re_mode` and to MCMC/VI fits (#383).
- `Laplace` and `FOCEI` (and `FOCEI(interaction = false)`) integrate simplex-valued random
  effects (`MvLogitNormal`, `Dirichlet`) in their additive-log-ratio coordinates
  `u_k = log(η_k / η_{d+1})`, with the Jacobian of the change of variables in the prior
  density (#509). Before, the inner problem ran over the `d + 1` natural coordinates,
  where the density is `-Inf` off the simplex: the objective was not a Laplace
  approximation (about 14 nats off in a small example), its gradient did not match it,
  and estimates were biased. Objective values, gradients, estimates and Wald/profile
  results of such models change. EB modes are still reported on the natural scale and now
  sum to 1 exactly; this also holds for `empirical_bayes` and for the final EB modes of
  SAEM and MCEM fits, whose objectives are unchanged. The final EB modes of SAEM and MCEM
  fits with a simplex random effect are now the modes in the additive-log-ratio
  coordinates, mapped to the simplex, so their values change. Models without simplex
  random effects are not affected.
- `GHQuadrature` integrates an `MvLogitNormal` random effect with `d + 1` components over
  its `d` additive-log-ratio coordinates, with the mode-centered rule used for `MvNormal`
  random effects (#509). Before, the empirical-Bayes modes were solved in the `d + 1`
  natural coordinates, where the density has no mode: the fit warned about the EBE
  gradient tolerance and stored modes off the simplex. The stored EB modes of such fits
  change: they are the modes in the additive-log-ratio coordinates, reported on the
  natural scale (they sum to 1), as for `Laplace`. At a fixed `level` the quadrature rule
  is the same, so objective values, `get_loglikelihood`, `ghq_marginal` and Wald/profile
  results change only by rounding. A batch now has `d` instead of `d + 1` dimensions:
  `level = :auto` therefore refines a fit with `d = 1` (its level, objective value and
  estimates change), and the `rule_check` note is no longer computed for `d = 1`.
- Method-developer API, random effects with a support edge of finite density (#589):
  - `laplace_marginal(ctx, θ)` and the batch forms of `laplace_marginal`,
    `laplace_marginal_gradient` and `objective_and_gradient(Laplace()/FOCEI(), ...)` apply
    the one-sided term of #525 to a mode on the edge, or within `1e-12` of it. Before, they
    did so only at the floating-point number next to the edge, so `laplace_marginal(ctx, θ)`
    and the sum over the batches at the `empirical_bayes` modes were too high (0.4 to 2 nats
    per individual with a mode on the edge).
  - `empirical_bayes` returns modes on an edge as the `Laplace` objective holds them, at the
    floating-point number next to the edge inside the support (a change of about `1e-16`).
  - A mode outside the support of its random effect raises an `ArgumentError` in these batch
    forms and in `empirical_bayes_covariance`.
- Method-developer API (#591): the batch forms of `laplace_marginal` and
  `empirical_bayes_covariance`, `empirical_bayes`, the `FitContext` forms of
  `laplace_marginal` and `ghq_marginal`, and the value of
  `mcem_q_objective_and_gradient` infer concrete types. Its gradient infers as
  `ComponentVector{Float64, Vector{Float64}}`; the axes depend on the run-time value of
  `free_names` and are not inferred.
- Method-developer API, simplex-valued random effects (`MvLogitNormal`, `Dirichlet`) with
  `d + 1` components (#509): the batch-level primitives refer to the `d`
  additive-log-ratio coordinates `u`, and the batch vector `b` is still passed on the
  natural scale. Output shapes change: `complete_data_loglikelihood_gradient` returns `d`
  entries per simplex level instead of `d + 1`, and `complete_data_loglikelihood_hessian`
  and `empirical_bayes_covariance` return `d` rows and columns per level, so
  `empirical_bayes_covariance` is the inverse of the negative Hessian. The batch forms of
  `complete_data_loglikelihood` and `re_logprior` return the densities in `u`, which
  include the term `Σ_k log η_k` of the change of variables; their per-individual and
  population forms are unchanged. The `:importance` proposal of
  `sample_random_effect_draws` is Gaussian in `u`, with draws returned on the simplex;
  before, its covariance was singular. A batch vector whose simplex part has a negative
  entry or does not sum to 1 (tolerance `1e-6`) raises an `ArgumentError`; before, the
  mode-based primitives evaluated it at its normalization or raised a `DomainError`.
- `get_marginal_likelihood` (`get_loglikelihood_quadrature`) integrates an `MvLogitNormal`
  random effect in the same `d` coordinates (#509). Values at a fixed `level` are unchanged
  up to rounding; the node count is smaller, and `level = :auto` uses the level search of
  scalar random effects for `d = 1`.
- `ghq_marginal`, `objective_and_gradient(GHQuadrature(), ...)` and
  `get_marginal_likelihood` report a random-effect distribution that the quadrature does not
  support (discrete, `Dirichlet`, noncentral families) with the message of the
  `GHQuadrature` fit instead of an internal error. Random effects whose levels are all fixed
  through `constants_re` are not checked.

- `get_loglikelihood` of a `GHQuadrature` fit, its Wald and profile intervals in
  `compute_uq`, and the method-developer `ghq_marginal` solve the empirical-Bayes modes
  with the method's inner solver (`NewtonInner` by default, the defaults of
  `GHQuadrature()` for `ghq_marginal`) instead of a fixed LBFGS (#529). Values change
  within the mode tolerance; the evaluation is 1.7 to 3.6 times faster in the measured
  cases.

- Performance of Laplace, FOCEI and GHQuadrature (#529, #515): a `DataModel` holds its
  model, configuration and grouping data behind one pointer, so closures and dynamic calls
  no longer copy about 1 kB per capture; a FOCEI Gauss-Newton step evaluates a model
  without ODE once instead of twice and reuses its observed values and ForwardDiff
  configurations; the adaptive GHQ rule for bounded random effects forms its nodes in
  place. Values are unchanged.
  The log-density of an `MvNormal` random effect or outcome with up to four dimensions
  allocates nothing (#515). Before, the mode-centered GHQ rule of a two-dimensional
  `MvNormal` random effect allocated 168 B per node. In three and four dimensions the
  values can change in the last bit.
  The mode-centered GHQ rule forms its nodes without BLAS calls (#515); values can change
  by rounding.
- Models in which an individual has several levels of a random effect (e.g. one per
  occasion) evaluate the likelihood faster (#582): the random effects of a row are selected
  with a layout that the `DataModel` stores. In the example of the issue a `SAEM` iteration
  with the default sweeps takes 75 ms instead of 387 ms. Values, gradients and seeded fits
  are unchanged.

- The empirical-Bayes multistart of `Laplace`/`FOCEI` (and the draws of
  `AcceptedWarmStarts`) seeds each batch's random stream from the master `rng` (or `seed`)
  and a stable hash of the ID labels of the batch's individuals, instead of the batch's
  position in the data (#532). A batch keeps its stream when other individuals are
  reordered, renamed, added or removed. Seeded results in which the multistart runs
  change once.

- `Pooled`, `PooledMap` and `VEM` fits with `adtype = AutoEnzyme()` no longer fail with an
  Enzyme `IllegalTypeAnalysisException` or `EnzymeNoTypeError`: the Laplace log-joint and
  the pooled plug-in random effects infer concrete types, also for crossed grouping
  columns and heterogeneous random-effect shapes, and the VEM reverse-mode batch objective
  passes the parameter transform as a constant (#527). This includes VEM with
  `AutoEnzyme(function_annotation = Enzyme.Duplicated)` on models whose random-effect
  distributions depend on constant covariates.
  The random-effect prior of a single-individual batch evaluated without a precomputed
  parameter context also infers concrete types; Enzyme failed there with
  `EnzymeNoTypeError` (#527). For batches of several individuals (nested or crossed random
  effects) the prior reads each level's distribution without copying the distributions of
  all random effects. Enzyme forward and reverse mode failed there with
  `EnzymeNoTypeError`, and the prior is now faster under ForwardDiff.

- `objective_and_gradient(Laplace()/FOCEI(), ...)` and `laplace_marginal_gradient` under an
  outer ForwardDiff pass (Jacobian of the analytic gradient) no longer throw
  `MethodError: no method matching Float64(::ForwardDiff.Dual)` with an inner optimizer that
  reports no gradient residual (e.g. NLopt) or with an EBE `rescue` (#538). The modes are
  solved in a Float64 cache there, and the per-batch b-gradient used for the inner
  convergence checks is the Float64 gradient at the values; before, a cache with Dual
  elements returned uninitialised memory (about 0) on a cache hit.

- Fits store the box their optimizer searched (`fit_bounds`, by name on the transformed
  scale; MLE, MAP, Pooled, PooledMap, Laplace, FOCEI, GHQuadrature, VEM, SAEM, MCEM), and
  Wald and profile UQ use it (#507). For SAEM and MCEM, `lb`/`ub` enter the box only for
  parameters of the numeric M-step; parameters with a closed-form update keep their
  declared bounds, as in the fit (UQ applied `lb`/`ub` to them before). A Pooled
  plain-vector `lb`/`ub` with one entry per fixed effect not fixed by `constants`
  (auto-frozen ones included) is mapped by name, and
  UQ no longer replaces it by the declared bounds without notice. Where a stored fit has
  no `fit_bounds` and its plain-vector bound cannot be assigned to parameters,
  `compute_uq` raises an `ArgumentError`.
- Pooled and PooledMap keep a random-effect dispersion parameter free when `penalty` or
  `extra_objective` depends on it (#507); the `pooled_init` pre-fit still freezes on the
  data term alone. Pooled and VEM warn when the objective was never finite.
- `compute_uq` and `identifiability_report` check `constants` (names, shapes, domains)
  and `penalty` (names, weights) as `fit_model` does, `identifiability_report` also the
  shape and domain of a custom `at` point and `fd_abs_step`, `fd_rel_step`,
  `fd_max_tries`. Invalid input raises an `ArgumentError` naming the option (#507).
  Unknown names in UQ `constants` were ignored before.
- `identifiability_report` away from a stationary point (gradient entry above 0.1
  standard errors, e.g. the default `at = :start`) warns and bases the verdict on the
  outer product of the per-individual (per-batch) scores plus the Hessian of the prior,
  penalty and `extra_objective` terms, a valid information matrix there (#516). Before,
  it used the observed Hessian, whose residual-weighted curvature can fill a
  non-identifiable direction. Only positive eigenvalues count towards the rank, a
  negative one is a null direction, and the new field `positive_definite` reports
  whether the scaled Hessian is positive definite. `settings` records `information`,
  `stationary` and `scaled_gradient`. With fewer individuals than free coordinates the
  Hessian is kept.
- Wald and profile UQ emit an `@info` naming the blocks with `calculate_se = false`,
  whose estimates are held fixed, so the other standard errors are conditional on them
  (#532). The `calculate_se` docstrings and the UQ pages say so. Values are unchanged.

- `ContinuousTransitionMatrix` rejects a zero off-diagonal rate in its constructor with an
  `ArgumentError` that names the entry `Q[i,j]` (#526). Such a start was already rejected
  later by `@fixedEffects`, with a flat-index label.

- An explicit `propagation_mode = :pathsum` throws an error when the path sum is
  ill-conditioned, i.e. when its round-off bound exceeds `1e-8` times a state probability
  (short gaps or nearly equal exit rates), instead of returning inaccurate probabilities.
  The error also stops a fit (it is not scored as an infeasible point). The message names
  `:auto` and `:expv`; `:auto` already switches to the matrix exponential in this case
  (#508).

- The log-likelihood of `SklarDist` outcomes with discrete margins integrates cells with
  mass below `1e-6` along one margin instead of taking the four-term inclusion-exclusion,
  which cancelled to `-Inf` or kept few digits for tiny cells (bivariate Gaussian and
  Archimedean copulas). Joe and Frank generators use cancellation-free derivatives; when
  the integral has no finite node, the four-term mass is used (#508).

- Off-simplex `ProbabilityVector` and `DiscreteTransitionMatrix` values in `constants`,
  `theta_0_untransformed` and `simulate_data(...; theta_untransformed)` raise an
  `ArgumentError` when an entry lies outside `[0, 1]` or a vector (row) sum differs from 1
  by more than `1e-6`, the tolerance of the constructors. Before, the last entry was
  silently replaced by one minus the others (#533).

- The generator check of `ContinuousTimeDiscreteStatesHMM`,
  `MVContinuousTimeDiscreteStatesHMM` and `ContinuousTimeObservedStatesMarkovModel` is
  relative: each row must sum to zero within `1e-8` times its largest absolute entry. The
  absolute `1e-6` accepted non-generators with small rates in one time unit and rejected
  them in another (#533).

- Multivariate hidden-state HMM outcomes mask a row with missing components once, into
  concrete values and an observed mask; a missing component adds `zero(T)`. Enzyme reverse
  mode no longer aborts the process on such rows. Values and ForwardDiff derivatives are
  unchanged (#527).

- Enzyme forward mode with runtime activity returned HMM log-likelihood gradients shifted
  by a constant. The hidden-state propagation no longer calls BLAS where Enzyme
  differentiates it: the discrete-time HMM and Markov families use a loop for `Pᵀp`, and
  the continuous-time families use the Padé path instead of `expv` while Enzyme
  differentiates. Outside Enzyme the continuous-time propagation is unchanged (#539).

- `SklarDist` outcomes with discrete margins: BB3, BB6 and BB7 copulas evaluate their cdf
  and cell integrand in log space, and `IndependentCopula` uses the product of the margin
  pmfs. Cells of these copulas were `-Inf` or inaccurate (up to the leading digit) for
  strong dependence or in the upper tails (#508).

- SAEM and MCEM with `warm_start = false` and the `SaemixMH` sampler run a burn-in of
  `cold_start_sweeps` sweeps (new `SaemixMH` keyword, default 50) each time an E-step
  chain is restarted from a prior draw, and discard it (#530). Before, the restarted
  chain ran only the recorded sweeps, and SAEM estimates were about 30 standard errors
  off. Results of `warm_start = false` fits change, and each of their E-steps costs 50
  sweeps more; `warm_start = true` (the default) is unchanged.
- The default E-step sampler `SaemixMH` adapts its random-walk steps with a gain that
  decreases with the number of adaptations, instead of a constant one (#612). With the
  constant gain the variance of the draws was up to 1 % too large, and SAEM and MCEM
  estimates were off by a fixed percentage, about 0.3 standard errors with 2000 individuals.
  Seeded SAEM and MCEM results change. `stepsize_rw` is now the initial gain.
- SAEM averages the closed-form statistics of a random effect with a step of at most
  `clamp(n / 1000, 0.3, 1)`, also while γ = 1, where `n` is the number of random-effect
  levels times chains (#613). Multivariate normal random effects keep their limit of 0.1.
  Before, one draw per individual replaced the statistics in each iteration, and a weakly
  identified SD could collapse: in test fits with 200 individuals the error of log ω falls
  from 0.5 to 1.4 standard errors to 0.3 to 0.5, at the same run time. Seeded SAEM results
  change for random effects with fewer than 1000 draws per iteration.
  `saem_closed_form_mstep` applies the same limit.
- After each M-step SAEM rescales the deviations of the random effects from their mean
  jointly with their SD or covariance, by a factor chosen from the outcome log-likelihood
  (parameter expansion, Lavielle and Meza 2007; #613). It applies to normal and log-normal
  random effects, scalar and multivariate, whose spread has its own free parameter, with the
  closed-form and the numeric M-step, a `penalty`, an `extra_objective`, custom `suffstats`
  (not together with an `extra_objective`), pinned levels and mini-batches. An SD that starts
  too small now grows to its estimate: in test fits with 200 individuals, true SD 0.3 and
  start value 0.1 the error of log ω falls from 1.4 to 2.1 standard errors to 0.2, and with
  the default start value from 0.3 to 0.4 to 0.2. If the SD is so small that the draws carry no information on it (start value 0.03),
  larger values are compared on a grid, with the random effect integrated out. An SD whose
  maximum likelihood estimate is 0 is approached faster (median 0.06 instead of 0.13 in test
  fits with 200 individuals and residual SD 0.6). Seeded SAEM results change. A fit takes
  about 5 % longer at most, and up to 13 % for cheap models with `louis = false`. With the
  numeric M-step, a `penalty`, an `extra_objective`, custom `suffstats`, pinned levels,
  `anneal_to_fixed` or mini-batches it takes 6 to 21 % longer.
- With `anneal_to_fixed` SAEM moves the mean of the annealed random effect jointly with its
  draws (#613). Before, the mean stopped moving when the annealed SD became small, and was
  0.5 to 5 standard errors off in test fits; now 0.2.
- SAEM centers a fixed effect `a` and a `LogNormal` random effect that enter as `a * η`, as
  MCEM does (#613). Before, SAEM moved slowly along this ridge: in test fits (four data sets)
  4 to 44 % converged and 8.5 % were marked as converged with an error above one standard
  error; now 99 % converge and none of these is. Seeded results of such models change.
- SAEM and MCEM: the centering shift of a fixed effect on its additive random effect (`a + η`,
  `a * exp(η)`, `a * η` with a log-normal `η`) weights every level of the random effect by its
  prior precision (#660). Before, it was the plain mean of `η - μ` over the levels, which is
  zero at the maximum likelihood estimate only when all levels share one scale. With a scale
  that differs between levels, for example `Normal(0.0, ω * x.c)`, the fits converged to
  another value: in the example of the issue to 0.97, the plain mean of the subject means,
  where the estimate is 0.08. For a vector random effect whose covariance differs between
  levels the shift is solved jointly over its components. Models whose random effect has one
  covariance for all levels give the same results as before.
- SAEM: the scale and centering steps of the random effects moved the draws of the first chain
  twice, because the current random effects of a batch are the same vector as that chain. Every
  chain is now moved once. Seeded SAEM results of models with an active scale or centering step
  change within Monte Carlo error.
- Louis information with `likelihood_weights` that differ between the individuals on one level
  of a random effect (#661): a fixed effect that can only be paired with such a random effect
  is now differentiated in the shifted latent as well. Its row takes a constant per level and,
  for the remaining part of the weights, the derivative of the conditional log-likelihood in
  the fixed effect (one more Hessian of the observation part per draw). Before, the unshifted
  form was used for it, which has the same expectation. A random effect on whose levels the
  weights agree is still paired first. SAEM and MCEM still do not center a fixed effect on a
  random effect with such a level.
- `get_converged` of a SAEM fit is decided at the returned estimate (#614). The score and the
  information from the Louis draws, or with `louis = false` and `:online` from a short sample
  of 50 E-steps that is not stored, give the
  distance to the maximum of the likelihood in standard errors, stored in
  `get_notes(res).score_check`. Before, only the drift of the last iterates counted, which
  slow drift could pass and correlated iterates could fail. Together with the rescaling above,
  the share of test fits marked as converged although a parameter was more than one standard
  error off falls from 12.5 % to 0.5 % (7600 fits, 42 settings), and fits with a multivariate
  normal random effect are marked as converged in at least 90 % of the cases with the default
  start value, instead of 1 to 12 %. A fit that passed the drift test but is rejected gives a
  warning. A `penalty` and an `extra_objective` are part of the score and the information.
  With mini-batches or `anneal_to_fixed`, and with `louis = false` or `:online` also when the
  information from the short sample is too inaccurate or the model has more than 30 free
  coordinates, the flag is the drift test as before.
  Where the rescaling above does not cover the spread of a normal-type random effect, for
  example one SD for two random effects, the limits are stricter and the drift test is not
  sufficient (#613). With `louis = false` or `:online` a check from `louis_draws` E-steps
  decides there when the short one does not pass, so such a fit takes about as long as one
  with the default `louis = :posterior`.
- The same check from 50 E-steps also runs during a SAEM fit, by default in iterations 157,
  181 and 206, the first one at the end of the stabilization phase (#614). When it passes, a
  terminal averaging phase of `1.5 * convergence_window` iterations starts. The iterates of 76
  to 100 iterations before must also be close to the estimated maximum, so that a fit which
  still moves slowly is not stopped. Before, fits with correlated iterates used almost all of
  `maxiters`. In the example of the issue all 60 fits with `louis = false` are marked as
  converged instead of 2, after 244 instead of 299 iterations on average. In 61320 test fits
  (158 settings) the number marked as converged with an error above one standard error is not
  higher than without this check (5 and 23). Seeded SAEM results change for fits that now stop
  earlier; other fits are unchanged. With `louis = false`, fits that stop late or not at all
  take 3 to 15 % longer in test models with 40 to 200 individuals, up to 27 % with 2000
  individuals, and about 10 % or more with 30 free coordinates.
  `atol_theta = rtol_theta = 0` still disables early stopping.
- When the SAEM drift test passes, the fit runs a terminal phase of up to
  `convergence_window` more iterations with step size `γ_j = 1/j` (from `j = ⌈1/γ⌉`)
  before it returns (#530). Before, it returned the iterate at the current step size,
  typically 0.5 to 0.75, with about twice the Monte-Carlo error of the full schedule.
  Early-stopped fits take up to `convergence_window` more iterations and their
  estimates change; the terminal iterations are labelled `:terminal` in
  `schedule_phase`.
- `Multistart` ranks SAEM and MCEM runs by the Laplace approximation of the marginal
  log-likelihood at each run's estimate instead of the final Q estimate, which favoured
  runs with a collapsed random-effect scale (#531). The returned run and the stored run
  scores change; `get_objective` still returns Q. A run whose Laplace evaluation fails is
  ranked last with a warning.
- `Multistart(screening = :ebe)` scores the Laplace approximation of the marginal
  log-likelihood at the EBEs, i.e. the joint log-density plus the Laplace
  log-determinant term (#531). Before, the score grew without bound as a random-effect
  scale went to 0, and the screen kept the worst candidates. The kept candidates and the
  logged screening range (now `best_screening_laplace_ll`) change.
- The Laplace values by which `Multistart` ranks SAEM and MCEM runs and scores
  `screening = :ebe` candidates are those of the `Laplace` objective (#550): modes on the
  support edge of a bounded random effect get the one-sided term, the integral over a
  `Distributions.Laplace` random effect is split at its location, simplex-valued random
  effects (`MvLogitNormal`, `Dirichlet`) are integrated in their additive-log-ratio
  coordinates, and `:ebe` scores individuals that share a random-effect level as one batch
  instead of integrating the shared level once per individual. `:ebe` scores of models with
  `LogitNormal` random effects, all `-Inf` before, are finite. The ranking also includes
  `penalty` and `extra_objective`, and with `likelihood_weights` it uses the modes of the
  weighted integrand. The returned run, the run scores and the kept candidates can change
  for these models; other models are unchanged.
- `Multistart(screening = :prior_mean)` evaluates the candidates at the population mean that
  `predict(re_mode = :population)` uses, as documented. Before, `LogitNormal`,
  `MvLogitNormal`, normalizing-flow and one-dimensional `MvNormal` random effects were set
  to 0, so parameters of their distribution did not affect the score. The start of the
  `:ebe` solves changes in the same way. The kept candidates can change for these models;
  random effects whose mean was already used are unchanged.
- `Multistart(screening = :ebe)` gives finite scores for a one-dimensional `MvNormal` random
  effect, equal to those of the scalar `Normal` one; every candidate scored `-Inf` before.
  `complete_data_loglikelihood(...; eta = :mean)` and the per-individual `re_logprior` with
  a scalar value raised a `MethodError` for the same reason and now work.
- `SaemixMH` starts the random-walk step of a one-dimensional `MvNormal` or `MvLogNormal`
  random effect at its prior standard deviation, as for `Normal` and `LogNormal`, instead of
  at 1. Seeded `SAEM` and `MCEM` results of such models change within Monte Carlo error.
- `Multistart(serialization = ...)` raises an `ArgumentError` for ensembles other than
  `EnsembleSerial()` and `EnsembleThreads()`, as `fit_model` does (#531); they used to
  run the starts serially without notice.
- `SAEM(adtype = AutoEnzyme())` raises an `ArgumentError` at fit time when the M-step
  optimizes parameters numerically, instead of an internal Enzyme error (#527).
  Fits whose parameters all have closed-form updates keep working with Enzyme.

- The model functions of `NNParameters` (Lux and SimpleChains) and `SoftTreeParameters`
  check the length of the parameter vector on every call and raise a `DimensionMismatch`
  naming the parameter, the given and the expected length, as `FFNN` and splines do
  (#533). A too-long vector, whose extra entries were ignored, is now an error, and a
  short vector no longer reads past the end of the array (SimpleChains).
- Every estimator constructor (`MLE`, `MAP`, `Pooled`, `PooledMap`, `Laplace`, `FOCEI`,
  `GHQuadrature`, `SAEM`, `MCEM`, `VEM`, `MiniBatch`) raises an `ArgumentError` when
  `optim_kwargs` is not a NamedTuple (or a Dict with Symbol or String keys); before, the
  fit failed with a `MethodError` (#533).
- `VEM` rejects at fit time an integer `n_samples` for which the sample-average ELBO has
  no maximum: `n_samples <= n_b` for the dense family and planar flows, `n_samples = 1`
  for the diagonal family, in any batch that uses Monte Carlo draws. Such fits returned
  `converged = true` with meaningless variational distributions (#533).
- `VEM(; family = PlanarFlowFamily(K), expectation = :quadrature)` raises an
  `ArgumentError` pointing to `:auto`/`:mc`: on fixed quadrature nodes the flow ELBO is
  unbounded and was reported far above log p(y | θ) (#533).
- `VEM` computes the ELBO of batches with 2 or 3 random effects with a tensor
  Gauss-Hermite rule (5 and 4 nodes per dimension, 25 and 64 nodes) instead of a Smolyak
  rule of level 5 and 4 (53 and 69 nodes). The Smolyak rule has negative weights: the joint
  fit moved such a node to where the log joint density falls steeply (exponential terms in
  the model), so the ELBO rose without limit (6.9e164 against a log marginal likelihood
  of -10408 for a growth model with 3 random effects), the refinement started from that
  point and the fit was reported as converged. In addition, a fit whose joint ELBO is not
  finite, or exceeds the quadrature log marginal likelihood at the same fixed effects by
  more than max(1, 0.1%), warns and returns `converged = false`, also after a converged
  refinement; the comparison is made when all batches use the quadrature rule.
  `notes.n_nodes` changes, and for models that are not linear Gaussian `notes.elbo` and
  the estimates of fits without refinement change within the accuracy of the rules
  (#664).

- The method-developer primitives check their arguments once per call (#533): a batch
  random-effect vector `b` whose length differs from `get_batch_re_dim(batch)` raises a
  `DimensionMismatch` (extra entries were ignored and the functions returned values),
  as does a wrong number of values in `resolve_fitted_parameters`; an individual or
  `FitContext` batch index out of range, a `level` of `ghq_marginal` that is not a
  positive integer, a NamedTuple of them or `:auto`, and `n_samples < 1` raise an
  `ArgumentError`; `free_parameter_layout` rejects unknown
  constant names; `laplace_marginal_gradient` accepts `scale` as a String, as
  `objective_and_gradient` does.

- `@Model` rejects a DE state name on the right-hand side of `@initialDE` or
  `@preDifferentialEquation` (#533). Such a name bound to a same-named global of the
  calling module (`B = A + 1.0` used the script's `A`), and without such a global the
  `@preDifferentialEquation` case failed only at evaluation.

- `get_marginal_likelihood` / `get_loglikelihood_quadrature` with the default
  `level = :auto` use a new stopping rule (#533, #595). With scalar random effects they compare
  level L with 2L + 1, as the `GHQuadrature(level = :auto)` fit does; with
  multi-dimensional batches they compare level L with L + 2 and stop once that change is
  at most 0.01 nats and smaller than the previous one, and levels L + 1 and L + 2 agree
  within 0.01 nats as well; otherwise they warn. The old test (two neighbouring levels within 0.01)
  stopped on algebraically converging rules up to 0.4 nats from the converged value.
  The refinement stops at the new keyword `max_level` (default 255 with scalar random
  effects, 15 with multi-dimensional batches) or at 10 000 nodes per batch, and then
  warns with the last change between levels.
  Returned values and the number of quadrature evaluations of default calls change.

- Formula times that `DataModel` can compute from the data (`x(t - 0.5)`, and times
  built from `t`, numbers and covariates such as `x(t + dt)`) are checked per outcome,
  on the rows where that outcome is observed (#512). A multi-outcome model whose lagged
  outcome is missing at the early rows is no longer rejected; on rows where an outcome is
  missing such times are clamped into the integration span. A time before the start on
  an observed row is still rejected, and the error names the outcome. Covariate times now
  extend the end of the span as literal offsets do (#533); before, a numerical solution
  was extrapolated past its end without warning. A time that depends on parameters
  (`x(t + τ)`) past the end of a numerical solve raises a `DomainError` (scored `-Inf`)
  in estimation, as a time before the start already did; closed-form solutions are not
  affected. Plotting, prediction and simulation (`plot_fits`, `plot_vpc`, `predict`,
  `get_residuals`, `simulate_data`, dense `solve_individual`) evaluate such times at the
  given parameters and solve up to the end they need (models with crossings excepted).

- `compute_shrinkage` (and `plot_shrinkage`) standardise each random-effect residual by
  the standard deviation of its own level when that standard deviation differs between
  levels (a covariate in the scale, or in the mean of a family such as `Gamma`):
  shrinkage = 1 - SD(η_i / ω_i). Before, the residuals were divided by the SD of the last
  level visited, so the value depended on the order of the individuals. Values for a
  common SD are unchanged. In the heterogeneous case `sigma` is `NaN` and `eta_std` is
  SD(η_i / ω_i), so `shrinkage = 1 - eta_std / sigma` no longer holds there (#528).

- `plot_vpc` bins the observed percentiles by default, on the same bins as the simulated
  ones: `obs_percentiles_method` defaults to `nothing`, which means `:quantile` when
  `bandwidth = nothing` and `:kernel` otherwise. Before, the default kernel-smoothed the
  observed percentiles (bandwidth range/10) while binning the simulated ones, so correctly
  specified models looked misfitted. `obs_percentiles_method = :kernel` keeps the old
  observed lines (#532).

- `MCMC`, `VI` and `compute_uq(...; method = :mcmc_refit)` sample a structured
  `RealLiePSDMatrix` (`blocks` with more than one label, or `fix_eigenvalues`) on its free
  coordinates, as MAP does, so cross-block entries stay 0 and fixed eigenvalues stay fixed
  in every draw. Before, they sampled an unconstrained dense matrix. The matrix prior is
  restricted to the structured matrices (density normalised with respect to the surface
  measure of that set); for `blocks` with an `InverseWishart` this is the prior
  conditioned on zero cross-block entries, not its marginal. Chain and VI columns change
  from `name[i, j]` to `name[1]`, ..., `name[d]` (the free coordinates). Chain UQ now
  supports such blocks with `calculate_se = true` and reports eigenvalues and rotation
  coefficients, as Wald does. Unstructured blocks are unchanged (#532).

- `x_axis_feature` applies to models with a `@DifferentialEquation` block in
  `get_residuals`, `plot_residuals`, `plot_fits`, `plot_vpc` (observed and simulated
  values) and the other plot functions: the x values are the covariate on the
  observation rows (before: always time, under the covariate's axis label). Names that
  are not a varying covariate or the time column raise the same error as for models
  without differential equations (#532).

- `DataModel` reads a `ConstantCovariate`/`ConstantCovariateVector` from the individual's
  non-missing rows: its cells may be `missing` on some rows (e.g. dose records), the
  non-missing values must agree within the individual and every `constant_on` group, and
  each individual needs at least one non-missing value per column. Before, a `missing` on
  any row was rejected and the value was read from the first row. Varying covariates
  (`Covariate`, `CovariateVector`) are checked for finite values on observation rows only,
  like their missing check, so a `NaN` on an event row is no longer rejected. Dynamic
  covariates are still checked on all rows (#536).

- `summarize(dm)`: every `sd` of `DescriptiveStats` is the population standard deviation
  (divisor `n`), now documented, and is `0.0` instead of `NaN` for a single value (#536).

- `summarize(dm)` counts the random-effect levels the DataModel's individuals use (a level
  that occurs only on event rows of a model without a DE is no longer listed) and counts
  duplicate (ID, time) observations per outcome, as the DataModel warning does, so
  long-format multi-outcome rows are no longer reported as duplicates (#536).

- The first `fit_cv` call in a fresh Julia session no longer spends more than 20 minutes
  in type inference (#537). Each fold's fit and scoring are compiled for the fold's
  `DataModel` type instead of being inferred for every estimator at abstract types.
  `CVSpec` gains a type parameter for its `DataModel`. Results are unchanged.

- Wald and profile UQ report the natural-scale slots of a structured `RealLiePSDMatrix`
  (`blocks` with more than one label, or `fix_eigenvalues`) as `exp` of the free
  log-eigenvalue coordinate and as the free rotation coefficient itself, as chain UQ
  already did (#572). Before, they were recomputed from the matrix through a block
  eigendecomposition, which orders the eigenvalues and reduces the rotation modulo `π`:
  intervals of a block near equal eigenvalues, or with equal variances and positive
  covariance, could be far too wide, have lower above upper, or be NaN. Natural
  intervals and variances of these slots are now closed forms (lognormal for
  eigenvalues, normal for rotations) and no longer depend on `n_draws` or the seed.
  Point estimates are unchanged.

- `fit_cv` takes unseen random-effect levels at the population mean that
  `predict(re_mode = :population)` uses (#603). Before, a `LogitNormal` random effect was
  set to its median and an `MvLogitNormal` one to the zero vector, which is not on the
  simplex, so cross-validation scores of such models change. `Pooled` and `PooledMap` use
  the Gauss-Hermite mean for `MvLogitNormal` instead of the zero vector, so its parameters
  can be estimated, and warn when a zero plug-in is chosen at the start. `Pooled` with a
  scalar `LogitNormal` keeps the median, which the documentation now states.

- `MCMC` with NUTS, HMC or another sampler that works in the unconstrained space raises an
  `ArgumentError` for a `theta_0_untransformed` value on a bound of its prior support
  (#605). It names the parameter, the value and the bound; before, Turing failed with
  "failed to find valid initial parameters". `MH()` still accepts such a start.

- `MCMC`, `VI` and `:mcmc_refit` restrict the rotation coefficients of a structured
  `RealLiePSDMatrix` to a bounded domain (#561). The matrix is periodic in them, so the
  sampled density in the free coordinates had no finite normalizing constant: NUTS ran
  at the maximum tree depth, the VI ELBO had no maximum, and rotation slots drifted over
  many periods. A 2x2 block's coefficient now lies in an interval of length `π` around
  its start (a bounded base distribution, linked by Turing); a larger block's generator
  has spectral norm at most `π` (log density `-Inf` outside). `VI` raises an error for a
  free rotation in a block of 3 or more dimensions. `get_params` of such a block is the
  mean of the matrices over the draws (mapped back into the structured set when
  eigenvalues are pinned) instead of the matrix at the mean of the free coordinates.

- `Laplace`, `FOCEI` and `GHQuadrature` split the integral at the location of a
  `Distributions.Laplace` random effect, where its log density has a kink (#595). The
  Gaussian expansion at a mode held there overstated the marginal likelihood without bound
  as the scale goes to 0. Objective values, gradients and estimates of models with such
  random effects change. Fits with held modes log an info message and keep their
  convergence flag. In batches with several such coordinates, for example individuals nested
  in sites, the nodes of `GHQuadrature` follow the conditional densities of the coordinates,
  and the rule is exact at every level when the rest of the log joint density is quadratic.
  Crossed Laplace random effects are covered by an approximate rule; a fit warns and is marked
  as not converged when its values at levels 2 and 3 differ by more than 0.05.

- The inner solve of `Laplace`, `FOCEI` and `GHQuadrature` releases a Laplace random effect
  from its kink when the slopes on both sides have the same sign (#618). With individuals
  nested in a site it could stop at a point that is not the mode, which gave wrong empirical
  Bayes estimates and marginal likelihoods without a warning.

- `Laplace` and `FOCEI` integrate the expansion of batches with three or more coupled random
  effects near a kink or a support edge along their nested structure, for example individuals
  in a site (#618). The sum of one-dimensional terms used before was up to 11 too low per site.
  Laplace random effects on both levels, and additive random effects such as two `Exponential`
  ones, no longer give an objective of `-Inf`. Objective values, gradients and estimates of such
  models change. For batches without this structure, for example with crossed random effects,
  the sum or `-Inf` remains, with a warning.

- The constrained inner solve no longer stops at its starting point when the last Newton steps
  change the log joint density by less than its rounding error. Warm-started solves with Laplace
  or bounded random effects could return a point that is not the mode, so fits could end early
  and without convergence.

- `Laplace`, `FOCEI` and `GHQuadrature` fits, their developer-API functions,
  `get_marginal_likelihood` and the Laplace ranking of `Multistart` recognize the kinks of
  `truncated` and `MixtureModel` random effects with a `Distributions.Laplace` component
  (#607). Before, values and gradients were wrong at such modes, and fits could report
  convergence at a wrong estimate. The integral over a truncated Laplace random effect is
  now split at the kink, as for `Distributions.Laplace`, and mixtures (also truncated or
  affine ones) are integrated by component, which changes objective values and estimates of
  such models. This includes several levels of a mixture in a batch with a nested structure and
  levels fixed by `constants_re`. Without such a structure, a mode at or near the kink of a
  mixture still gives a warning, and the fit is marked as not converged. `GHQuadrature` does the
  same where the rest of the log joint density is not concave at the kink.

- `Laplace`, `FOCEI` and `GHQuadrature` use the correct component weights for a truncated
  `MixtureModel` random effect with a `Distributions.Laplace` component whose components are
  themselves truncated (#629). Before, the weight of such a component was multiplied by the mass
  of its own truncation interval, so the log density of the random effect was wrong (by 0.23 in a
  test) without a warning; objective values and estimates of such models change. A component
  that lies outside the outer truncation bounds is dropped; before, it raised an error.

- `GHQuadrature` splits its rule at the kink of a Laplace random effect also in a batch with
  another random effect of bounded support (`LogNormal`, `Beta`, ...), and next to one whose
  density is positive on the edge of its support, such as `Gamma(1, θ)`.

- `Laplace` and `FOCEI` no longer lose batches with two `Distributions.Laplace` random
  effects whose mode lies several posterior standard deviations from a steep kink: the
  two-coordinate term could raise a `DomainError` there, which fits score as `-Inf` (#607).

- `Laplace` and `FOCEI` find the empirical Bayes mode of a batch in which one random effect
  lies on an edge of its support and another at the location of its `Distributions.Laplace`
  distribution (#607). Before, the constrained solve could fail there, with wrong objective
  values and gradients (more than 2 nats for one individual in a test) and without a warning;
  results of such models change. A mode found by the inner multistart is now also moved onto
  a support edge or a kink next to it.

- The convergence flag of `VI` also requires that the marginal means and standard
  deviations of the variational distribution are stationary over the last
  `convergence_window` iterations (#563), so some fits that were flagged converged no
  longer are. The new `turing_kwargs` entry `convergence_qtol` (default `0.05` marginal
  standard deviations) sets the tolerance; `Inf` turns the test off. Estimates are
  unchanged.

- Wald UQ with the Louis information falls back to the marginal Hessian when the estimated
  relative Monte Carlo error of the Louis standard errors exceeds 10 % (#584); before, it
  only warned. If that Hessian is not positive definite or numerically singular, the Louis
  information is kept, with a warning. `louis = :online` is unchanged. The error estimate
  comes from the same draws and can be too small, so `SAEM` and `MCEM` fits also compare
  standard errors with an estimated error of 5 to 10 % with the curvature of the Laplace
  marginal likelihood; `compute_uq` falls back in the same way when they differ by more than
  15 %. Estimates are unchanged. A few inaccurate standard errors can still go undetected.

- `predict(re_mode = :population)` and `complete_data_loglikelihood(eta = :mean)` use a
  fixed Gauss-Hermite quadrature for the mean of `LogitNormal` and `MvLogitNormal` random
  effects instead of a Monte Carlo mean, which changes their values slightly (#592). The
  `eta = :mean` value and gradient under ForwardDiff are now correct for priors whose mean
  depends on the fixed effects; before, the mean was silently replaced by 0.

- Developer API (#591): `mcem_e_step` applies the `MCEM_IS` sample-size ramp of the fit and
  returns `new_state.ramp_full`; `saem_sufficient_statistics` uses the importance weights of
  the draws instead of treating them as equally weighted.

- `MiniBatch(MCEM(...))` with a `sample_schedule` that changes the number of draws: the
  closed-form M-step averages the draws within each batch, as the Q-function does. Before,
  batches with more draws had a larger weight.

- `VEM` warns when an unrefined planar-flow fit ends at the iteration cap and names the
  remedies (#565). Results are unchanged.

- `@Model` warns when a bare `RealDiagonalMatrix` parameter is the covariance argument of
  `MvNormal`, `MvLogNormal` or `MvLogitNormal` (#502). The value is a vector in the model
  blocks, so its entries are used as standard deviations. Write `Diagonal(Ω)` for variances,
  or `Diagonal(Ω .^ 2)` to keep the present results. Existing models compute the same values
  as before, and the docs now describe the value as a vector.

- `SAEM` and `MCEM` no longer write variances into a parameter that the model reads as
  standard deviations when an explicit `re_cov_params` names it, as in `MvNormal(μ, ω)` or
  `MvNormal(μ, Diagonal(ω .^ 2))` (#502). Such a parameter is estimated by the numeric M-step,
  with a warning. The automatic detection already did this for `MvNormal(μ, ω)`.

- `SAEM` and `MCEM` apply the same check to every random-effect target named in
  `re_cov_params` or `re_mean_params` (#621). Before, the closed-form update wrote a standard
  deviation into the variance `v` of `Normal(μ, sqrt(v))` or `LogNormal(μ, sqrt(v))`, a
  covariance into `V` of `MvNormal(μ, V * V)`, and a mean into `m` of `Normal(exp(m), ω)`, so
  the estimates were wrong without a warning. `v` in `MvNormal(μ, v * I)` was updated from the
  first component only, and `v` in `MvNormal(μ, Diagonal([v, v]))` from the last one, the
  latter also with default settings. Results of models whose parameters hold what the update
  writes do not change.
- `SAEM` and `MCEM` also check the outcome parameter of the closed-form M-step,
  `resid_var_param` and its default `:σ` (#621). With `builtin_stats = :closed_form` the update
  wrote a standard deviation into a variance such as `σ` in `y ~ Normal(μ, sqrt(σ))`. Such a
  parameter is now estimated by the numeric M-step, with a warning. Outcomes that share one
  parameter update it from their pooled statistics; before, the last outcome overwrote the
  others.
- With `builtin_stats = :closed_form` and only `re_cov_params`, the spread of a random effect is
  computed about the mean of each level (#621). Before, the variation of a covariate-dependent
  mean was added to it, and the estimated variance was up to three times too large in test
  fits with a scalar random effect. Seeded results also change slightly where that mean is a
  known constant.

- Enzyme reverse mode gives correct gradients for formulas that read an ODE state at a
  parameter-dependent time (`x(t - τ)`) on the numerical ODE path (#568). It is still
  refused for models with crossing nodes and for systems solved partly in closed form.

- ForwardDiff gradients are correct when a probability inside a composed outcome rounds to 0
  or 1 (#604): a `Binomial` in a `product_distribution`, `MixtureModel`, `censored` outcome,
  copula margin or multivariate HMM emission was scored as impossible, and a mixture with an
  impossible component or a weight of 0 gave a `NaN` gradient or a `DomainError`. Float64
  values are unchanged.

- The refusal of `AutoEnzyme` for parameter-dependent state times in models with crossing
  nodes or a system solved partly in closed form also covers `mode = Enzyme.Forward`, which
  the optimizers run in reverse (#606), and the backends of the EBE solves, of the samplers
  and of `VI`.

- `Laplace`, `FOCEI` and FOCE fits (#639, #640, #646):
  - `a^b` with a non-literal exponent in `@formulas` and `@helpers` no longer gives a
    `NaN` gradient when the base is zero with zero derivatives, for example a state at a
    zero initial value under an estimated exponent. ForwardDiff's rule for two dual numbers
    gives `0 * Inf` there in nested derivatives; the `Laplace` gradient uses third-order
    ones, so exponents below 3 were affected, and the default optimizer stopped at such a
    point. Powers in `@DifferentialEquation` and `.^` are not covered.
  - `Laplace(; nan_recovery = :fd)`: the differences are one-sided next to an infeasible
    point.
  - `FOCEI` and FOCE restart the outer optimizer from the estimate, at most 3 times, when
    the empirical Bayes modes solved afresh there give a lower objective than the modes the
    optimizer tracked; a restart that ends at a higher objective is discarded. Fits without
    such a gap are unchanged. Not with `warm_starts` or mini-batching.
  - `get_converged` no longer reports `false` only because the line search of the outer
    Optim.jl optimizer found no further step: such a fit counts as converged when the
    gradient is finite and the objective does not decrease by more than the post-fit
    tolerance along any coordinate or along the negative gradient. The criterion is stated
    in the `Laplace` docstring. A stop at `maxiters` or on a non-finite gradient is still
    not convergence.
- `VEM`: when a scalar random-effect standard deviation ends below 10% of its start value,
  the refinement is restarted once from the estimate with that standard deviation back at
  its start value, and a converged restart with a lower objective is kept (#638). A variance
  that collapsed in the joint fit could leave the refinement at a local optimum (objective
  398.32 instead of 366.34 in a logistic growth fit). Such fits run one more refinement,
  which is abandoned as soon as these standard deviations are below 10% of their start
  values again.
- Refined `VEM` fits with a collapsed random-effect standard deviation are no longer marked
  as not converged with the warning "the objective still decreases by ..." (#638). The
  post-fit check followed the standard deviation to values where the nodes of the
  quadrature rule round to the mean and the rule overstates the likelihood.
- The `VEM` docstring states when a fit depends on the seed (#644): with at most 3 random
  effects per batch and default options the estimates and the objective are the same for
  every `rng`.
- `NewtonInner` (the default inner solver of `Laplace`, `FOCEI` and `GHQuadrature`): where
  the negative Hessian of the log-joint is not positive definite, the Newton step now takes
  its absolute eigenvalues in the coordinates scaled by its diagonal, instead of a multiple
  of the identity added in raw coordinates (#650). With random effects of very different
  magnitudes (for example `LogNormal` effects near 2e4 and 5e-3) the shifted step did not
  move along the directions of small curvature, the solve stopped away from the mode, and
  the objective was reported as infinite: the Laplace fit of the left-censored viral-load
  tutorial stayed at its starting values with objective `1e10`. Steps where the negative
  Hessian is positive definite are unchanged. Block-arrow batches keep the diagonal shift.
  The step is at most one unit long in the scaled coordinates (#678): a longer step along a
  direction of small or negative curvature could land on another, lower stationary point of
  the log-joint, so the modes tracked during the fit and those solved afresh at the estimate
  differed and default `Laplace` fits of small closed-form growth models ended far from the
  optimum, not converged.
- `Laplace`, `FOCEI` and FOCE fits store why `get_converged` is `false` (#646):
  `get_notes(res).not_converged` is a vector of strings, one per reason (optimizer return
  code, post-fit descent probe, parameter checks, empirical Bayes modes on a support edge
  or at a kink, the tracked/fresh mode gap, modes that split, a non-finite or infeasible
  objective), and is empty for a converged fit. `get_notes` of these fits returned an
  empty `NamedTuple` before. Estimates, flags and warnings are unchanged.
- `Laplace` restarts the outer optimizer from the estimate, at most 3 times, when the
  empirical Bayes modes solved afresh there give a lower objective than the modes the
  optimizer tracked, as `FOCEI` and FOCE already do (#639, #646). This includes fits whose
  batches with `Distributions.Laplace` outcomes use the Fisher-information curvature. A
  restart is discarded when it ends at a higher objective or at an estimate where an
  empirical Bayes mode is near a point where it splits (the post-fit test for such modes),
  since the Laplace objective decreases without bound towards such points. Behaviour
  change without an option: such fits ended before with the warning about tracked modes
  and `converged = false`; fits without a gap are unchanged. Not with `warm_starts` or
  mini-batching.
- `Laplace`, `FOCEI` and FOCE: the post-fit solve of the empirical Bayes modes from the
  default start can end at a local mode of an individual's log-joint. Where the mode the
  optimizer tracked has the higher log-joint at the estimate, the solve is repeated from
  that mode (#646). Behaviour change without an option: the fixed-effect estimates are the
  same, the empirical Bayes modes of the affected individuals and the reported objective
  change (the objective is lower), and the fit is no longer flagged when this was the only
  source of the tracked/fresh gap.
- FOCE (`FOCEI(interaction = false)`) is faster (#641): the outcome distributions with the
  dispersion parameters at the random-effects prior mean were collected in a boxed vector
  and narrowed again on every evaluation of the log-joint. They are now built by a typed map
  when the model has one outcome family, and `FOCEI` and FOCE skip the scan for further
  outcome types in that case. Estimates and objectives are unchanged.
- `compute_uq(res; method = :wald)` checks the `Laplace`, `FOCEI` or `GHQuadrature`
  objective of a model with a `Distributions.Laplace` outcome for a kink at the estimate
  (#670). Such an estimate can lie where the empirical Bayes mode of an individual moves
  onto or off a zero residual. The gradient of the objective jumps there and no Hessian
  exists, so the standard error depended on `hessian_backend` without notice (0.155 with
  `:forwarddiff` and 0.021 with `:fd_gradient` for a location parameter of a
  `GHQuadrature` fit). The coordinates in which the gradient jumps are now named in a
  warning and listed in the diagnostics as `at_kink`; the reported values are unchanged.
  The check compares the change of the gradient across the estimate at the
  finite-difference step and at a tenth of it (four gradient evaluations per parameter)
  and runs only for these models.
- `VEM(; expectation = :quadrature)` raises an `ArgumentError` at fit time when a batch has
  more than 3 random effects, pointing to `:auto`/`:mc` (#664). Such a batch used a Smolyak
  rule of level 4, whose weights are signed, so the ELBO had no upper bound there. Before,
  the fit ran on that rule. `expectation = :auto` (the default) is unchanged: it uses Monte
  Carlo draws for these batches.
- The VEM documentation page states when a fit depends on the seed, as the docstring does
  (#644): fits with at most 3 random effects per batch are the same for every `rng`; for
  fits from several starts it points to `Multistart`.
- The damped Newton finish of the `VEM` refinement starts its line search from a step of at
  most 30 (largest coordinate change on the transformed scale, the step cap of the default
  optimizer's line search) and tries at most 12 step sizes instead of 40 (#643). When the
  objective carries the noise of a numerical ODE solution, the finite-difference curvature
  can give a step of several hundred along which the objective does not decrease at any
  length. Such line searches ran 35 to 40 objective evaluations, the first ones at
  parameter values where the ODE solver is slow. The finish now stops there and is
  treated like a failed line search (see the entry on stalled finishes below). Smoke runs
  (seed 1, warm): 53.4 to 25.4 s and 96.4 to 79.1 s on two ODE models with unchanged
  estimates. This is a behaviour change without an option: a finish whose Newton step
  exceeds 30 or needs more than 12 step sizes ends earlier. In the smoke runs the accepted
  steps were at most 5.4 long and took at most 6 step sizes.
- A `VEM` refinement whose damped Newton finish ends on a failed line search is no longer
  marked as not converged for that reason alone (#638). Such a finish is recorded as stalled
  (`get_notes(res).refine_stalled`), and with a gradient-based optimizer other than an
  Optimisers.jl rule the post-fit check decides convergence: the fit is
  converged when the objective does not decrease by more than the post-fit tolerance along
  any coordinate or along the negative gradient. With the noise of a numerical ODE solution
  the finish cannot meet its own tolerance, so these fits were reported as not converged at
  an optimum. Behaviour change without an option: estimates and objectives are unchanged,
  only `get_converged` of such fits can change from `false` to `true`. Fits with a
  non-finite objective or an invalid joint fit stay not converged.
- `evaluate_objective(dm, method; theta)` (new export) returns the `Laplace`, `FOCEI` or
  FOCE objective at given fixed-effect values (#645). `fit_model` with every fixed effect
  in `constants` now evaluates the objective there (cold empirical Bayes solve,
  `extra_objective` included) and returns a `FitResult` with the empirical Bayes
  estimates, `get_converged == missing` and `get_iterations == 0`, instead of raising an
  error.
- `FOCEI` and FOCE: when the inner solve stops at a saddle of the log-joint in the random
  effects (`-H` indefinite but invertible), the mode derivative in the outer gradient now
  uses an un-jittered LU factorization of the exact Hessian instead of the Fisher factor,
  which gave a wrong gradient (#632). This applies to dense and block-arrow batches and to
  the Dual-θ lift of the mode, so the ForwardDiff Wald Hessian includes the mode term. A
  singular or non-finite exact Hessian keeps the previous fallback; objective values are
  unchanged.
- `SaemixMH` (the default E-step sampler of `SAEM` and `MCEM`): random effects carried by
  the same individuals form a block. Kernel 1 also proposes the block jointly from its
  priors, and kernel 3 runs its random walk over all coordinates of the block, as in
  saemix (#637). Before, both kernels acted on one random effect at a time, and models
  with several scalar random effects per individual ended at estimates with inflated
  variances. Models with one random effect per grouping are unchanged; simplex-valued
  random effects (`Dirichlet`, `MvLogitNormal`) keep their own kernels. Seeded `SAEM` and
  `MCEM` results of the other models change.
- `SAEM` and `MCEM` with `likelihood_weights`: the centering step of an `a + η` pair and
  the Louis information in the shifted random effect weight each level by the likelihood
  weight of its individuals (#626, #627). Before, both ignored the weights. A random
  effect with a level whose individuals have different weights is not paired. Unweighted
  fits and fits with all weights 1 are unchanged.
- FOCE (`FOCEI(interaction = false)`) evaluates the model at the random-effects prior mean
  once per batch and parameter value instead of at every evaluation of the log-joint, and
  reuses the model evaluation at the point a Gauss-Newton line search accepted (#641).
  Estimates and objectives are unchanged.
- `GHQuadrature` with a `Weibull` random effect on the power-edge map: when the deviance
  of a coordinate has several minima at a grid node, so that the node map is not
  one-to-one, the batch uses the affine map and its grid (#631). Weibull shapes below 1
  without saturation are checked in closed form.
- Crossing times take a third Newton step when the time carries four or more nested Dual
  layers, as in the `GHQuadrature` Wald Hessian, so their fourth derivatives are exact
  (#634).
- `SaemixMH` and `AdaptiveNoLimitsMH` set the initial step scale of a `Beta` random effect
  from the exact variance of its logit, `trigamma(a) + trigamma(b)` (#635).
- `VEM` is faster for models without a differential equation: the log-joint at each
  quadrature node and the draws use plain loops instead of BLAS calls and temporaries
  (#643). Results of these models change at floating-point level (rounding order); ODE
  models follow the previous path bitwise.

### Documentation

- The differential-equation page has a section on solver tolerances for estimation (#693):
  NoLimits sets no ODE tolerances, a loose `reltol` (even `1e-6`) can change the objective of
  stiff or sensitive individuals at the Laplace level, `reltol = 1e-8` is recommended for
  estimation, and a linear two-state system can be solved exactly in closed form.
- The tutorial outputs are regenerated with the current package, and the docs
  environment now contains every package that `docs/scripts/make_tutorial_assets.jl`
  loads, so the command in its header works (#651). The SAEM example in the estimation
  overview no longer passes `turing_kwargs`, which has no effect with its default
  sampler `SaemixMH`.
- The left-censored viral-load tutorial now has one random effect, on the log amplitude
  of the fast phase; the other amplitude and both rates are fixed effects (#650). The
  fit with random effects on all four parameters did not reach a minimum with a positive
  definite Hessian.
- Seizure-counts tutorial: the log baseline count and log age are centered, and MCEM runs
  up to 200 iterations with up to 200 samples and `louis_draws = 5000` (#687). The Wald
  intervals of both models now use the Louis information; before, it was rejected for both
  fits and the intervals came from the Laplace Hessian.
- Neural-ODE and soft-tree SAEM tutorials: the pages state that both fits stop at the default
  cap of 600 iterations with `converged = false`, without the stopping rule firing (#688).
- The VEM page states that the optimum of the Gaussian evidence lower bound can depend on
  the start values and shows a `Multistart` fit (#681).
- The GHQuadrature page states that for a `Distributions.Laplace` outcome in a batch with a
  bounded-support random effect the objective is not continuous in the fixed effects and
  converges only slowly in the level, so `Laplace`, `SAEM` or `MCEM` should be used (#669).
  The start-of-fit warning for these batches says the same.

### Bug fixes

- `get_loglikelihood_quadrature` with `level = :auto` uses the grids of
  `GHQuadrature(level = :auto)` (#695): a batch of several random effects takes the full
  tensor grid while it has at most 2000 nodes, also in the refinement, so after a
  `level = :auto` fit the reported value uses the rule of the fit. It searched Smolyak grids
  before. The `@info` line marks a tensor level as `(tensor)`.
- The internal `build_centered_re_measure` no longer accepts `jitter` and `max_tries` (#696).
  They had no effect: it returns `nothing` whenever `-H` is not positive definite, and
  `GHQuadrature(scale_fallback = :jitter)` handles such batches.
- The post-fit check of the empirical Bayes modes (the "EBE gradient tolerance" warning of
  `Laplace`, `FOCEI`, FOCE and `GHQuadrature`, and the final EBE rescue of `SAEM`/`MCEM`)
  divides each gradient coordinate by `sqrt(-H_jj)` where that exceeds 1, with `H` the
  Hessian of log f cached at the mode (#682). A random-effect scale that collapses towards 0
  has a precision near 1e17, so roundoff in the mode left a raw gradient near 10 and a false
  warning. Coordinates with curvature at most 1 are judged as before, and the inner solve is
  unchanged.
- `plot_uq_distributions` no longer throws ("start and stop must be finite") when a Wald
  variance is finite but too large for a finite plotting range, for example a log-scale
  parameter of a fit whose Hessian is nearly singular. Such a parameter, one with an Inf
  variance, and a KDE panel whose draws are partly non-finite now show the estimate only
  and are named in a warning, as parameters without a Wald standard error already were.

## v0.3.0

### Breaking

- Mini-batching is now a wrapper, `MiniBatch(method; schedule, optimizer, optim_kwargs,
  em_variant)`, used as `fit_model(dm, MiniBatch(Laplace(); schedule = 8))`. The
  `update_schedule` keyword is removed from `MLE`, `MAP`, `Laplace`, `FOCEI`,
  `GHQuadrature`, `SAEM` and `MCEM`; `schedule` takes the same values (`Int`, a callable
  `(nbatches, iter, rng) -> indices`, or `:all`). Migration:
  `Laplace(update_schedule = 8, optimizer = o, lb = l)` becomes
  `MiniBatch(Laplace(lb = l); schedule = 8, optimizer = o)`. The default Adam(0.01) still
  replaces the default LBFGS while mini-batching; an optimizer set on the wrapped method
  is kept. `VEM` gains mini-batching (stochastic VEM: unbiased gradient of the full ELBO,
  zero gradient for the variational parameters of unselected batches). `SAEM`/`MCEM` gain
  `em_variant = :scaled` (M-step on the selected batches with likelihood weights scaled by
  `nbatches / |B|`) next to the previous behaviour, `em_variant = :incremental` (the
  default: smaller error and seed spread in a screening comparison on four models, see the
  docs page; `:scaled` has lower wall time).
  New docs page "Estimation > Workflow > Mini-batching".

### Changes

- New estimator `VEM` (variational expectation maximization, Tarek and Afonso 2026), with
  the optimizer interface of `Laplace`/`MLE`: `optimizer` (any Optimization.jl optimizer,
  default `LBFGS(m = 20, linesearch = BackTracking())`), `optim_kwargs` (forwarded to
  `Optimization.solve`), `adtype`, `lb`, `ub` and `ignore_model_bounds`. The optional
  `refine` step uses the same optimizer, keywords and bounds. New docs page
  "Estimation > VEM".

- VEM honors the `serialization` keyword of `fit_model` (default `EnsembleThreads()`,
  before always serial): batch-wise ELBO/gradient, initialization, refinement,
  importance sampling and EBEs run on threads, bitwise equal to a serial fit. VEM fits
  support Wald UQ (`uq_family(::VEM) = :wald_re`), `constants_re` in `fit_cv`, and
  `sample_random_effects` / conditional CV draws from the fitted variational
  distributions. Discrete random-effect distributions are rejected up front, and only
  numeric errors at trial points count as `-Inf`: other errors in a model (e.g. a user
  `error()`) propagate instead of stalling the fit. The importance-sampling objective
  now draws from per-batch child generators of `rng`, so its value differs from before
  for the same seed.

- VEM accepts the `penalty` and `extra_objective` keywords of `fit_model` (#377; before an
  error). As for `Laplace`, both are functions of the natural-scale fixed effects and are
  added, with their ForwardDiff gradients, to the negative ELBO, to the `refine` objective
  and to the reported objective; under `MiniBatch` they are not scaled by
  `nbatches / |B|`. `notes.elbo` stays the plain ELBO.

- VEM honors `DataModel` likelihood weights (#378; before silently ignored): the ELBO term
  of each random-effect batch, and its marginal-likelihood term in `refine` and in the
  reported objective, is multiplied by the batch weight. Random-effect levels fixed through
  `constants_re` now enter the VEM objective as for `Laplace`/`GHQuadrature`: a batch
  without free levels contributes its log-likelihood at the fixed values (before, its data
  were left out), and the prior density of fixed levels is included (before, missing).
  This changes VEM fits with `constants_re`, e.g. in `fit_cv`.

- VEM rejects optimizers that need finite bounds on every coordinate (BlackBoxOptim
  methods, `ParticleSwarm`) with an error, since the variational parameters are unbounded
  (#379, #380).

- New accessor `get_variational_distributions(res)`: the fitted variational distributions
  of a VEM fit per individual, in `DataModel` order (batch, mean, Cholesky scale, space and
  the random effect, level and component of each coordinate). `notes.variational_params`
  is in random-effect batch order, which in general differs from the individual order.

- The `rng` keyword of every estimator, cross-validation and UQ entry point now defaults
  to a fresh `Xoshiro(42)` per call instead of `Random.default_rng()`. Fits with `SAEM`,
  `MCEM` (all E-steps), `MCMC`, `VI`, `VEM`, `MiniBatch` schedule draws, EBE multistarts,
  `Multistart`, `cross_validate`/`fit_cv`, `compute_uq`, `reestimate_ebes`,
  `complete_data_loglikelihood` and `identifiability_report` are therefore reproducible by
  default and no longer depend on `Random.seed!` or on earlier calls. `Multistart(; rng)`
  now defaults to `nothing`, which creates the fixed-seed generator at each
  `fit_model(ms, ...)` call, so a reused `Multistart` object gives the same starts.
  Results of fits that relied on the global RNG change. Pass an explicit `rng` for
  different draws. Simulation and sampling functions (`simulate_data`,
  `sample_random_effects`, `sample_posterior`, `sample_random_effect_draws`,
  `mcem_e_step`, `saem_sufficient_statistics`, `fixed_re_normals`) keep
  `Random.default_rng()`; plotting follows the fixed-seed default (see Bug fixes).

- Vector-valued ODE states (#376). A state whose `@initialDE` value is a vector
  (`x = zeros(4)`) is a vector state: `D(x) ~ ...` returns a vector of the same length,
  `x` is a vector inside `@DifferentialEquation`, and `x(t)` returns the vector in
  `@formulas` and in solution accessors. A state can also be written element-wise,
  `D(x[k]) ~ <scalar>` or `D(x[a:b]) ~ <vector>`, with integer literals, `begin`, `end`
  and `end - k` as indices (e.g. `D(x[2:end])`); every element must be given exactly once
  and a state is written either as a whole or element-wise. Scalar and vector states mix
  freely; the solver integrates one flat state vector whose elements are named `a` and
  `x[1]`, ..., `x[n]`. All estimators, simulation, plotting and UQ work unchanged on such
  models. Dosing addresses a compartment by name, `CMT = "c"` or `CMT = "x[2]"`; integer
  `CMT` and naming a whole vector state are errors in models with a vector state (all-
  scalar models keep integer `CMT`). Closed-form solutions stay limited to scalar states,
  so a model with a vector state is solved numerically. Broadcast right-hand sides are
  fused in place into the derivative and state slices are views, so element-wise forms
  such as a transit chain run without allocations. `summarize(model)` shows state
  lengths (`x[1:4]`) and `summarize(dm)` lists the flat elements. New tutorial
  "Vector-Valued ODE States (Laplace)": a transit-compartment chain with dosing by name
  and a latent neural ODE.

- `@DifferentialEquation` accepts broadcast calls with model parameters, e.g.
  `exp.(-k .* x)` (before, the arguments of `f.(...)` were not resolved).

- `@DifferentialEquation`, `@initialDE` and `@formulas` indices may use global constants
  of the module the model is written in (e.g. `zeros(NSTATE)`, `x[NSTATE]`,
  `x[1:(N - 1)]`). Model names take precedence over globals of the same name; before,
  such globals raised "Unknown symbol".

- Integer-valued quantities used in a `@DifferentialEquation` right-hand side (an `Int`
  constant covariate, or one of the globals above) stay exact integers instead of being
  converted to the floating-point type of the solve. Results of existing models are
  unchanged (log-likelihood and gradient bit-identical on Int-covariate test models).

- SAEM skips the M-step in iterations with step size γ = 0 (the `sa_burnin_iters` burn-in
  iterations and, under `:robbins_monro`, the final iteration). The update
  `θ_old + γ * (θ̂ - θ_old)` discards θ̂ there, so the closed-form updates and the Q2 and
  numeric M-step solves no longer run and θ stays unchanged, up to the variance-floor and
  `sa_anneal` clamps. A fit with `maxiters <= sa_burnin_iters` warns, since it returns θ at
  its start value. The E-step,
  the sample store and sufficient-statistics updates, Q and the diagnostics are computed as
  before. Iterations with γ > 0 are unchanged. Before, each burn-in iteration ran the
  numeric M-step solve and discarded its result, while the closed-form updates (from the
  statistics of the first burn-in sample) and `builtin_mean = :glm` still changed θ. Fits
  with `sa_burnin_iters > 0` (default 6) therefore differ from before: all of θ stays at
  its start value until the first γ > 0 iteration.

- `DataModel` accepts `weights = :col`, a column of per-individual likelihood weights. All
  estimators maximize `sum_b w_b * log p(y_b | θ)` over the batches of individuals that
  share random effects; weights must be equal within such a batch. SAEM/MCEM sample
  unweighted and weight only the M-step, including the closed-form updates. Wald UQ on a
  weighted fit defaults to the sandwich covariance (`compute_uq` now takes
  `vcov = :auto`), `get_loglikelihood` returns the weighted value, and `fit_cv` weights
  held-out scores unless `weighted = false`. New accessor `get_weights`.

- `@preDifferentialEquation` may now reference random effects grouped by a column coarser
  than `primary_id` (for example a site or study column), as long as that column is
  constant within every individual. preDE is evaluated once per individual, so such a random
  effect has a single value there. `DataModel` checks the constancy against the data and
  rejects a grouping column that varies within an individual with an error naming the
  offending ids. Previously any non-`primary_id` random effect in preDE was rejected, which
  ruled out nested site/individual random effects on ODE parameters.

- Threaded loops over individuals, batches, multistart runs and CV folds now hand out work
  greedily (each task pulls the next item) instead of fixed strides, which balances
  unequal per-item costs. Results are unchanged: values are still stored per item and
  reduced in a fixed order.

- SAEM's default M-step objective (`mstep_sa_on_params = true`, current-iteration samples)
  and its Q2 counterpart now run over batches on threads under `EnsembleThreads`, as the
  ring-buffer Q and the MCEM Q already did. Before, they ignored `serialization` and ran on
  one thread. The observed log-likelihood of the progress display and the E-step retry
  check are threaded the same way. Per-batch parts are summed in batch order, so threaded
  and serial results are bitwise equal. With `n_chains > 1` the per-batch grouping changes
  the serial sum at rounding level.

- `show_equations(model)` now defaults to `latex = nothing`: LaTeX when Latexify is loaded,
  plain text otherwise. Previously the default call errored without Latexify.

### Bug fixes

- `GHQuadrature` and `get_marginal_likelihood` returned `-Inf` for the whole marginal at
  level ≥ 2 when one batch's signed Smolyak sum was negative. With `d` random effects the
  level-2 weight at the mode is `-(d-1)` (`-7` for `d = 8`), so a non-Gaussian batch can
  sum to a negative value. Such a batch now falls back to the level-1 (Laplace) value with
  a warning, for adaptive and prior-centered rules alike.
- A `DynamicCovariateVector` component called inside `@DifferentialEquation`
  (`inp.i1(t)`, also in derived signals) threw `UndefVarError: inp not defined`. It now
  resolves like a scalar dynamic covariate `w(t)`.
- `get_marginal_likelihood` / `get_loglikelihood_quadrature` accepted `serialization` but
  always ran serially. `EnsembleThreads()` now parallelizes over batches, with the same
  result as `EnsembleSerial()`. Monte Carlo integration (`mc_integrator`, `fallback`) now
  draws one RNG stream per batch, so its values for a given seed differ from earlier
  releases.
- `plot_shrinkage` drew no bar for a negative shrinkage value (valid in small samples); the
  bar now extends left of 0.
- `plot_random_effect_pit(res)` warned about conflicting plot types on its own defaults;
  `show_qq` now defaults to `false`.
- The numeric random-effect grouping `@info` claimed constant random effects are
  unavailable. They work with a `Dict`, e.g. `constants_re = (; η = Dict(1 => 0.0))`, and
  the message now says so.
- The continuous-time Markov propagation (`ContinuousTimeDiscreteStatesHMM`,
  `MVContinuousTimeDiscreteStatesHMM`, `ContinuousTimeObservedStatesMarkovModel`) took a
  number of `expv` Taylor substeps proportional to the rates, so one objective evaluation
  at extreme rates (e.g. after a long optimizer step) ran for more than 20 minutes (#371).
  When the largest exit rate times `Δt` exceeds 200 and the stationary shortcut does not
  apply, `exp(QΔt)` is now computed by Padé scaling and squaring, whose cost grows with
  `log2` of the rates. Below that threshold results are unchanged. Non-finite rates throw
  a `DomainError` (an infeasible point for the estimators) instead of looping. The extreme-
  rate path works under ForwardDiff and under Enzyme forward and reverse mode: the Padé
  step and the stationary solve use plain loops instead of BLAS/LAPACK, and the
  spectral-gap test of the stationary shortcut (a branch decision on primal values) is
  marked inactive for Enzyme through a new `EnzymeCore` package extension. Enzyme forward
  mode on a DataModel log-likelihood with an HMM outcome failed at any rate
  (`EnzymeNoTypeError` in the per-row filter); the filter step now runs outside its
  `try` region, which fixes this.
- `get_sparse_grid` and `get_anisotropic_grid` filled a module-level `Dict` without a lock,
  so a threaded multistart could fail with "Multiple concurrent writes to Dict detected"
  (#371). Both caches are now safe under concurrent use (lock-free reads of an immutable
  snapshot, inserts under a lock). The Turing model caches of `MCMC`/`MCEM` and the
  `DataModel` numeric-grouping notice set are now locked too.
- Plotting drew from `Random.default_rng()` (#371). The `rng` keyword of the plotting
  functions, `build_plot_cache`, `get_residuals` and `predict` now defaults to a fresh
  `Xoshiro(42)` per call, as for the estimators, and is passed to every draw on the plotting
  path: posterior-draw subsampling in `plot_random_effects_scatter`,
  `plot_random_effect_standardized(_scatter)` and `plot_dv_ipred` (which gain an `rng`
  keyword), normalizing-flow sampling in the random-effect plots, the posterior-mean
  parameters of MCMC/VI fits, and `plot_fits_comparison`. Randomized PIT residuals and
  plots of posterior-draw fits are therefore reproducible by default and no longer depend
  on `Random.seed!`.
- VEM with an Enzyme reverse-mode `adtype` on Julia 1.12.7 returned a zero gradient for the
  off-diagonal entries of an `MvNormal` random-effect covariance at an exactly diagonal
  Cholesky factor (e.g. the default start), because `LowerTriangular \ x` there chooses the
  triangle by value (#371). Dense `MvNormal` log-densities in the random-effect prior terms
  and in the outcome likelihood (shared with `Laplace` and the other estimators) now whiten
  with the three-argument `ldiv!`; their values are unchanged bit for bit.
- VEM diagonally preconditions the fixed effects with the finite-difference curvature of
  the objective at the start. Where that curvature was not positive the scale was 1, and on
  a Beta random effect L-BFGS then drove a shape parameter to 2.7e8 (all Beta mass at 1;
  objective 263.8 vs 156.2) (#371). Those coordinates now use the BHHH information of the
  batch scores, `Σ_b w_b s_b²` with the `DataModel` weights `w_b` (a weight-2 batch counts
  like a duplicated one), plus the curvature of `penalty` and `extra_objective`.
- The VEM `refine` step kept the quadrature rule of each batch at the q fitted at the VEM
  estimate. As θ moved away from it the rule lost accuracy, and the optimizer exploited the
  error (three correlated binary random effects: objective 20 below the MLE, a variance 3.7
  vs 1.52); the reported objective after a refinement was off by 0.22 (one random effect)
  to 1.5 (three) (#371). The rule of each batch is now centered at the mode of its integrand
  and scaled by the curvature there at every θ (Newton from q's mean), and the reported
  objective uses the rule at θ̂. VEM fits with `refine` change accordingly.

### Documentation

- Corrected: the `set_solver_config` tolerance example (tolerances go in `kwargs`) and the
  default solver; `nan_recovery` is Laplace-only; `calculate_se` defaults of
  `ProbabilityVector` and the transition matrices; coarser-level random effects in ODE
  models; clamped spline knots; GHQuadrature solves EB modes at every evaluation;
  the MCMC objective and `get_converged` value; `get_loglikelihood` is the conditional
  log-likelihood for random-effects fits (use `get_marginal_likelihood` to compare models);
  missing outcomes on observation rows are allowed; unqualified Copulas names.

## v0.2.10

### Bug fixes

- The warning raised when a Wald covariance is projected to the nearest PSD matrix
  recommended `method = :profile / :mcmc`. Neither name was right for every fit: the
  keyword is `:mcmc_refit`, and profile UQ is restricted to MLE/MAP/Laplace/GHQuadrature
  results, so an MCEM or SAEM user following the advice hit
  "Profile UQ is currently supported for ...". The message now names only the backends that
  exist for the fit at hand.

- A normalizing-flow random effect could kill a whole `SAEM` fit instead of scoring the bad
  proposal `-Inf`. When the Q2 M-step drives a planar layer's weight to exactly `w = 0`,
  `Bijectors.get_u_hat` returns `u_hat = NaN` while `w'u_hat` stays finite, the `NaN`
  propagates into the next layer's `find_alpha`, and Roots rejects the resulting `[NaN, NaN]`
  bracket with `ArgumentError("The interval [a,b] is not a bracketing interval...")`. The
  random-effect prior already wraps that call intending to score it `-Inf`, but
  `_is_numeric_error` classified `ArgumentError` by message only and this message matched
  none of the alternatives, so the guard rethrew. Roots' bracketing message is now
  classified as a numeric error, which closes the same hole in `_re_logpdf_batch` and
  `_laplace_logf_batch` at once, so every estimator gets it. Only paths that previously
  threw are affected: no successful fit changes. This is not a Bijectors 0.16 regression;
  Bijectors 0.15.24 with `Roots.ITP` fails identically, and the compat bounds are unchanged.

### New features

- `MCEM` gained the closed-form M-step that `SAEM` already had, through four new keywords
  with SAEM's names, meanings and defaults: `builtin_stats` (default `:auto`),
  `resid_var_param`, `re_cov_params` and `re_mean_params`. Parameters whose Monte Carlo
  Q-maximizer is available in closed form (Gaussian/log-normal random-effect means and
  covariances, `Exponential` random-effect scales, the residual scale, supported HMM
  emissions) are updated from the sufficient statistics of the current E-step draws, and
  the remaining free parameters are optimized numerically as before. When nothing is left
  the numerical M-step is skipped entirely. Unlike SAEM there is no stochastic-approximation
  smoothing: the statistics are a plain Monte Carlo average over this iteration's draws.
  The path removes the optimizer's BLAS calls from the M-step, which is what made the same
  fit differ in its last bits between AVX-512 and AVX2/Zen machines. It disables itself for
  an `MCEM_IS` E-step (weighted draws, unweighted statistics) and when `extra_objective` is
  passed (the M-step is then not separable), each with an info message. The routing is
  logged at startup and recorded in `notes` as `closed_form_targets`, `numeric_targets`,
  `closed_form_mstep_mode` and `builtin_stats_closed_form_eligibility`, with
  `get_closed_form_mstep_used(get_result(res))` as the one-line check.
- A random-effect mean written as `β + offset`, where `β` is a fixed effect and the offset
  carries no fixed effect (for example the allometric `LogNormal(CL_mean + 0.75 * log(wt /
  70), sigma_CL)`), is now a closed-form target for both `SAEM` and `MCEM`. The per-level
  offset is subtracted before the moments are formed, so `β` is updated in closed form and
  the covariance update centers on the structured mean instead of the pooled empirical one.
  A mean with two free fixed effects in it (`μ0 + β * x`) remains ineligible.

### Behavior changes

- **`MCEM` results change for models with an exponential-family block**, because
  `builtin_stats` defaults to `:auto`. The closed-form update is the exact maximizer of the
  same Monte Carlo Q-function over those parameters, so the estimator's target is unchanged,
  but it carries none of the optimizer's tolerance or jitter: the sequence of iterates
  differs, the windowed drift test typically fires earlier, and the reported iteration count
  and objective move. Pass `MCEM(builtin_stats = :none)` to restore the previous, fully
  numerical M-step exactly.
- **`SAEM` covariance estimates change for random effects with a structured mean** of the
  `β + offset` form described above, because the covariance is now centered on that mean.
  The previous update centered on the pooled empirical mean, which absorbed the
  covariate-driven between-subject spread into the random-effect variance.
- **`SAEM` and `MCEM` closed-form variance estimates change for literal-mean random
  effects**, i.e. the common `Normal(0.0, ω)` / `LogNormal(0.0, ω)` form. The mean is known
  there, so the exact conditional maximizer is the second moment *about that mean*,
  `sqrt(Σ(η - μ)² / n)`. The previous update computed `second - mean * mean'`, subtracting
  the pooled empirical mean of the draws, which is the maximizer only when the mean is a
  free parameter estimated from those same moments. The old value was biased low by
  `E[η - μ]²`, and that bias is not always small: on the `fx_re_dm` test fixture the
  closed-form ω moves from 0.162 to 0.228 at identical draws. Only the closed-form path
  changes, so `builtin_stats = :none` reproduces the previous numbers.
- Method-level `lb`/`ub` never constrained closed-form updates (they are transformed-scale
  bounds for the optimizer); closed-form values are clamped to each fixed effect's own
  declared natural-scale bounds. The SAEM documentation claimed otherwise and has been
  corrected.

### Documentation

- The `SAEM` docstring listed `builtin_stats = :on`/`:off` and
  `builtin_mean = :additive`/`:all`, none of which exist. The accepted values are
  `:auto`/`:closed_form`/`:gaussian_re`/`:none` and `:none`/`:glm`.
- Enabling the Turing extension is now documented as `import Turing` rather than
  `using Turing`, because `using Turing` collides with the NoLimits exports `Laplace`,
  `MAP`, `MLE`, `loglikelihood`, `logprior` and `predict`.
- Backfilled the missing `## v0.2.0` heading below (its release notes were folded into the
  `v0.2.1` section when the changelog was first written).

## v0.2.9

### Bug fixes

- `extra_objective` was dropped from the fit metadata, so Wald covariances, profile
  likelihoods and the `mcmc_refit` UQ path inverted a different Hessian than the one that
  was minimized. Every estimator now records it and all three UQ paths re-add it (#331).
- Wald with a single usable natural-scale draw reported zero variance. The exact scalar
  closed form is now used directly, and only the coordinates that genuinely need sampled
  moments warn on fewer than two usable draws (#338).
- Profile UQ reconstructed the declared model box instead of resolving the estimator's
  effective `lb`/`ub`/`ignore_model_bounds`, so scan and nuisance optimization ran on the
  wrong domain (#340).
- A bound-pinned coordinate aborted every other profile interval, and the inward epsilon
  could cross the estimate, making a strictly interior estimate near a bound unprofilable
  (#341).
- `fit_cv` Monte Carlo modes dropped failed draws from the denominator instead of scoring
  them as zero probability, and the failed-draw count is now reported (#332).
- The cross-validation loss column was copied from the first draw rather than averaged,
  because `:loss in names(df)` is always false for a `String`-keyed `names` (#333).
- `fit_cv` now derives independent training and scoring RNG streams per fold and passes the
  training stream to `fit_model` (#334).
- Boundary simplex declarations are rejected with a parameter-specific message, and
  `stickbreak_forward` throws a `DomainError` on an exhausted stick instead of producing
  `0/0` NaN coordinates (#336).
- The stick-breaking pullback and the logit, elementwise and stick-breaking log-Jacobians
  now use the clamped derivative, so they agree with the clamped inverse they
  differentiate (#337).
- Turing's adaptive samplers take `nadapts`, not `adapt`, so the old keyword was absorbed
  by kwargs and never controlled adaptation. Turing also discards adaptation before
  returning, so the stored warmup is now the retained row count, the request is kept as
  `n_adapt_requested`, and posterior draws are no longer trimmed twice (#335).
- `predict(re_mode = :population)` on an MCMC or VI fit plugged in the posterior mean of
  the fixed effects instead of integrating over the posterior draws (#339).
- `GHQuadrature` laid its nodes out on the natural simplex dimension `d+1` while the
  `MvLogitNormal` transport needs `d` normal coordinates, throwing a `DimensionMismatch`
  for every such batch (#342).
- The population-moment helpers validate series shapes before their unchecked loops instead
  of silently truncating or reading out of bounds, and reject an empty observation series
  (#343).
- Two byte-identical `@Model` blocks produced different `typeof(model)` depending on the
  module they expanded in, so pkgimage-cached specializations were never reused. The
  `@randomEffects` and `@DifferentialEquation` RGFs are now tagged with `NoLimits` itself
  and their emitted closures replaced by top-level callable structs (#327).
- The Laplace empirical-Bayes cache validity flags raced under `EnsembleThreads`, and the
  numeric-error classifier masked genuine `ArgumentError`s and mis-probed MLE AD support
  (#326).

### Documentation

- Restructured navigation with new NONMEM migration, troubleshooting, reproducibility and
  advanced SAEM pages, and a split API reference.
- Added a guide to precompiling models with a `PrecompileTools` workload.

## v0.2.8

### Features

- Mini-batching (`update_schedule = :all | Int | (nbatches, iter, rng) -> Vector{Int}`) for
  `Laplace`, `FOCEI`, `MLE`, `MAP` and `GHQuadrature`, sharing the SAEM/MCEM selector
  (#281). One mini-batch per outer iteration, drawn lazily so objective and gradient of an
  iteration always share the selection; unselected batches do no EBE, quadrature or
  likelihood work. The optimizer default becomes `Optimisers.Adam(0.01)` under
  mini-batching, with bounds applied through a projected rule.
- `Laplace` and `FOCEI` now supply `fg` so the outer optimizer uses the analytic gradient.
- `summarize` shows the convergence flag, which is now honest for custom estimators, and
  the Laplace family reports an EBE gradient diagnostic (#311).

### Bug fixes

- Wald intervals and natural-scale standard errors are now closed-form where the math gives
  one, transformed-scale chain UQ is genuine rather than a relabelled natural scale, and
  unidentified directions, non-finite fits and degenerate sandwiches no longer report false
  precision (#306).
- Infusion rate state is per solve instead of a mutable buffer shared across threads, and
  closed-form ODE detection is thread-safe (#308).
- Crossing times at a coincident dose, `AMT=0` with a nonzero rate, dosing-only individuals
  and duplicate timestamps are handled or rejected explicitly (#308).
- Covariate validation gaps, the dynamic-covariate `tspan` guard and knot `tstops` (#309).
- `fit_cv` Monte Carlo modes score the per-subject joint marginal (#290).
- Model building now runs the DE symbol, crossing, solver-config and formula-order checks at
  build time, validates covariates by declaration, rejects swapped `DataModel` arguments,
  keeps the real error message in numeric warnings and reports line numbers from the block
  parsers (#312, #313, #314, #315, #316).
- Every EM M-step honours `adtype` and user bounds, bound-hungry optimizers are guarded, and
  starts are clamped into the box (#311).
- FOCEI prior-mean failure, the MvNormal FOCE freeze and the PooledMap prior gate (#284);
  three EM sampler and SAEM bugs (#283).
- Spline right-boundary knot, cross-validation `t0` anchoring and the multi-output soft-tree
  guard (#304); a warning when a fit never reaches a finite objective (#310).
- Mode-centered AGHQ for all real-supported random effects, random-effect post-processing at
  non-primary levels, `plot_hidden_states` for univariate HMM outcomes, and the
  `NormalizingPlanarFlow` rewrite in `@formulas`.
- Shared parameters are excluded from the SAEM closed-form M-step, and
  `MultistartFitResult` forwards the whole post-processing surface.

## v0.2.7

### Features

- Method-developer API for MCEM: `mcem_e_step` (state-threaded) plus the M-step Q
  primitives `mcem_q_objective_and_gradient` and `mcem_q_partition`.
- Method-developer API for SAEM: sufficient-statistics and eligibility primitives, and the
  stateful `saem_closed_form_mstep`.

## v0.2.6

### Features

- Method-dispatched `objective_and_gradient` protocol (#271) and `FitContext` forms of the
  gradient-bearing dev-API primitives (#273).
- The analytic Laplace marginal theta-gradient is now public (#269).

## v0.2.5

### Features

- `FFNNParameters`, a dependency-free feed-forward network parameter block (#261).
- Public APIs accept any Tables.jl table where a `DataFrame` is expected (#259), any
  `AbstractDict` where a `NamedTuple` is expected (#257), and strings wherever a `Symbol` is
  expected (#255).

### Bug fixes

- `predict(re_mode = :ebe)` ignored `constants_re` (#251).
- Plotting rejected a bare filename as `save_path`.

## v0.2.4

### Features

- `MCEM` gains `update_schedule` for E-step mini-batching (#233).
- Julia 1.10 (LTS) is supported again, with a 1.10 CI canary (#37).

### Bug fixes

- A large validation round across model construction, fit options, parameter constructors,
  solver config, covariate columns, crossing horizons, cross-validation, accessors,
  plotting, simulation overrides and `compute_uq`: invalid input is now rejected at the
  point of declaration with a specific message rather than surfacing as a numeric failure
  much later (#205 through #223).
- Estimation and cross-validation audit findings (#226, #229) and two further parallel
  bug-fix rounds (#235 through #239, #243 through #250), including vector-valued residual
  and prediction schemas for multivariate outcomes, the HMM value-support and state-dim
  contract, multivariate predictive density bands in `plot_fits`, and
  `NormalizingPlanarFlow` moments.
- Per-component missingness is preserved in multivariate residuals (#248).

### Documentation

- Tutorials for copula random effects and censored outcomes (#203).

### Internal

- Runic replaces JuliaFormatter as the formatting gate.

## v0.2.3

### Features

- Turing.jl is now a weak dependency (#36). `using NoLimits` no longer loads it, cutting
  load time and dependency count; `MCMC`, `VI`, the chain-based UQ refit and the Turing
  E-step samplers require an explicit `import Turing`. `MCEM`'s default E-step is now the
  Turing-free `MCEM_MCMC(sampler = SaemixMH(), sample_schedule = 100)` - pass
  `NUTS(0.75)` / `250` to restore the previous default.
- Random effects can be given a copula distribution from Copulas.jl (#177), loaded via
  the `NoLimitsCopulasExt` extension, with adaptive Gauss-Hermite quadrature support.

### Bug fixes

- `get_marginal_likelihood` omitted the prior density of random-effect levels pinned via
  `constants_re`, so likelihoods were not comparable across models pinning different
  levels (#171).
- `Laplace` (and the FOCEI/AGHQ paths sharing its marginal) stopped ~1900 nats short of
  the optimum on badly scaled data, reporting fixed effects far from the truth while
  `GHQuadrature` on the same data and start landed at it (#157). The admissibility test
  guarding the Laplace expansion rejected any empirical-Bayes Hessian with condition
  number `>= 1e8`, which a single-observation individual at a large time reaches
  legitimately (`-H = xxᵀ/σ² + Ω⁻¹` is well posed but conditioned like `t²`). Since the
  rejection is a hard `-Inf`, the outer optimizer climbed until the worst-conditioned
  individual sat exactly on the threshold and its line search had nowhere left to step.
  The test is now the un-jittered Cholesky itself - a log-det that measures data rather
  than the rescue jitter is kept, whatever its conditioning - which is the criterion the
  adaptive quadrature rule already used.

## v0.2.2

### Bug fixes

- `predict(res, dm_new; re_mode = :reestimate, reestimate_kwargs = (individuals = [...],))`
  leaked the training fit's empirical-Bayes estimates into every individual of `dm_new`
  that was not named in `individuals`, matched purely by batch position (#146). The
  stored-mode merge now applies only when the passed DataModel is the fit's own stored
  one; on any other DataModel, unrequested individuals get the population value
  (random-effect prior mean), so their predictions match `re_mode = :population`.
- `predict(res, dm_new::DataModel)` silently integrated ODEs from `t0 = 0.0` when
  `dm_new` was built without repeating the fit's `t0` (#148). The integration start is
  baked into each individual's time span at DataModel construction, so `predict` now
  raises an informative error on a `t0` mismatch instead of returning wrong numbers;
  the DataFrame path already reused the fit's `t0` (#130) and is unchanged.
- `predict(res, newdata; re_mode = :marginal)` threw an uninformative `BoundsError` on
  models with crossed random-effect groups whenever a grouping column varies within an
  individual (#152). Monte-Carlo draws are now made per free random-effect level and
  assembled per individual with the same shape logic as `re_mode = :population`, which
  also makes individuals sharing a level share its draw within a draw and keeps
  `constants_re`-fixed levels at their fixed values.

## v0.2.1

### Bug fixes

- `compute_uq(res; method = :profile)` returned all-`NaN` intervals under every
  resolvable LikelihoodProfiler version. The backend called the 0.x
  `LikelihoodProfiler.get_interval`, which 1.x removed, and the per-parameter
  `try`/`catch` turned the resulting `UndefVarError` into a silent `NaN` plus an entry
  in the `errors` diagnostic. Profile UQ now uses the 1.x
  `ProfileLikelihoodProblem` / `solve` / `endpoints` interface, and a coordinate whose
  interval cannot be computed warns instead of failing silently. `profile_method`
  selects the 1.x stepper (`:LIN_EXTRAPOL`, `:SINGLE_AXIS`, `:FIXED_STEP`); the 0.x
  values `:CICO_ONE_PASS` and `:QUADR_EXTRAPOL` are rejected with an explanatory error.
  `compute_uq`'s `profile_scan_tol` and `profile_loss_tol` are deprecated and ignored -
  they were CICO scan tolerances of the 0.x backend with no 1.x counterpart, so passing
  either warns rather than being remapped onto a different control, and both are gone
  from the profile diagnostics.
  `[compat]` now states `LikelihoodProfiler = "1.5"`; the previous `"0.3.3, 1"` range
  advertised a 0.x path that has not been resolvable since the `OptimizationNLopt`
  floor moved to NLopt 1.x.
- SAEM with more than one E-step chain collapsed every random-effect variance
  geometrically to the `1e-5` floor, independent of the data, the sampler, the
  starting values, and the M-step mode. The chains' η draws were AVERAGED into a
  single pseudo-sample (`b_current`) before the sufficient statistics and Q
  objectives were formed; the second moment of an average of `C` posterior draws is
  `Ω²·(1 − B(1 − 1/C))` (`B` = shrinkage fraction) instead of `Ω²`, whose only fixed
  point is `Ω = 0`. Because `auto_small_n_chains = true` silently raises the chain
  count whenever there are fewer than `small_n_chain_target` (50) batches, every
  small-dataset SAEM fit was affected. Chains are now consumed as separate draws
  everywhere: the closed-form sufficient statistics accumulate over all chains, the
  ring buffer stores one entry per chain with weight `γ/n_chains`,
  `Q_current`/`Q2_current` average the log-densities over chains, custom `suffstats`
  are evaluated per chain and averaged, and the E-step retry check flags a batch if
  any chain is non-finite. Single-chain fits are unchanged.
- The builtin closed-form M-step silently overwrote user-supplied `constants`
  (e.g. `constants = (; Omega = 0.6)` still updated `Omega` every iteration).
  Constants now always win over closed-form updates.
- The analytic outer gradient of the `Laplace` and `FOCEI` marginal objectives was wrong,
  which made a gradient-based outer optimizer perform far worse than the derivative-free
  default instead of better. Two independent causes, both invisible to `LN_BOBYQA`:
  - A positive-definite `-H` was factorized with the Cholesky `jitter` added
    unconditionally rather than only as a rescue. With the default
    `adaptive_jitter = true, jitter_scale = 1e-6` that jitter is proportional to
    `mean|diag(-H)|`, so the objective was `logdet(-H + δ(θ,b)·I)` while the analytic
    gradient differentiated it as if `δ` were constant, and the same regularized factor was
    reused for the implicit `db*/dθ` solve. On a badly scaled start `δ` reached 9% of
    `λmin(-H)`. `-H` is now factorized untouched whenever it is definite, so the objective
    is the actual Laplace marginal and its gradient is consistent with it. The jitter
    keywords are retained and still rescue an indefinite `-H`. This also makes the AGHQ
    quadrature scale, the conditional-covariance draws behind VPC/CV, and the inner Newton
    step exact rather than regularized.
  - `db*/dθ` was obtained by solving with whatever curvature the log-det term used. Under
    `FOCEI`/FOCE that is the Fisher-information surrogate, but `b*` is the mode of
    `log f`, so the implicit function theorem requires the exact inner Hessian. The
    surrogate is within ~1% of it, yet the correction it feeds is a difference of large
    nearly-cancelling terms, so the outer gradient came out wrong by up to 240%. FOCEI/FOCE
    now solve that system with the exact Hessian, falling back to the surrogate if the
    exact `-H` is indefinite. `Laplace` is unaffected and pays nothing; the FOCEI objective
    stays first-order and only its gradient costs ~1.4% more.
- Laplace- and FOCEI-based marginal likelihoods no longer report values obtained from a
  degenerate empirical-Bayes Hessian. When `-H` at the EB mode was positive definite only
  because the Cholesky `jitter` had been added, the `-½·logdet(-H)` term was set by the
  regularisation rather than by posterior curvature and inflated the marginal by
  `(n_b/2)·log(1/jitter)` per batch. Reported log-likelihoods could exceed the exact
  ceiling `-n/2·log(2πσ²)` that a marginal must satisfy, silently and with
  `converged = true`, which corrupted model comparison, AIC and BIC. Such a batch is now
  rejected: the fitting objectives return `-Inf` so the outer optimizer backtracks out of
  the degenerate region instead of being rewarded for finding it, `laplace_marginal`
  warns and returns `-Inf`, and `get_marginal_likelihood` falls back to MC integration.
  This complements the existing `nan_recovery` machinery, which only fires on non-finite
  values and thrown exceptions. Well-conditioned fits are bit-unchanged.
  The rejection threshold is the jitter the protected Cholesky actually adds, so with the
  default `adaptive_jitter = true` it is the curvature of `-H` relative to the problem's
  own diagonal scale. Previously it was compared against the bare `jitter`, which made
  admissibility depend on the units the data was recorded in: the same degenerate
  posterior was rejected in one unit system and accepted in another.
- The transformed `:cholesky` block occupied `n²` slots instead of `n(n+1)/2`, so the
  strict upper triangle of the log-Cholesky factor — which has no effect on the
  reconstructed matrix — was handed to the optimizer as `n(n-1)/2` exactly-flat
  directions. It now stores the lower triangle only, matching `:expm` and `:lie`. This
  changes the length and layout of the transformed vector, of `get_flat_names`, and of
  Wald UQ coordinates for `RealPSDMatrix(scale = :cholesky)` parameters.

- Wald UQ no longer returns `NaN` natural-scale summaries when a transformed-scale draw
  overflows. `wald_uq` draws from a Gaussian on the transformed scale and pushes each draw
  through the inverse transform; for a covariance parameter that transform is exponential, so
  a wide-but-legitimate transformed covariance (`max(diag) ~ 1e12` for `:cholesky` and
  `:lie`, versus `~1e4` for `:expm`) sends draws to `Inf`, and a single one poisoned every
  natural-scale interval, standard error and correlation. Non-finite draws are now excluded
  from the natural-scale summaries with a warning naming how many were dropped, recorded in
  the new `n_draws_nonfinite_natural` diagnostic, and an error is raised only if every draw
  is non-finite. `get_uq_draws` still returns all requested draws untouched. The
  transformed-scale summaries were never affected.
- `wald_uq` now errors with an actionable message instead of producing a silently meaningless
  covariance when the objective Hessian at the estimate contains non-finite entries, which
  `pinv` otherwise propagates into every reported quantity.

- `GHQuadrature` no longer throws `MethodError: no method matching Float64(::ForwardDiff.Dual)`
  when its outer optimizer uses automatic differentiation. `batch_loglik_ghq` took its
  accumulator element type from the random-effects measure alone, on the assumption that a
  Dual-tagged `θ` always yields a Dual-valued measure. That fails for a random effect declared
  with fixed hyperparameters (e.g. `RandomEffect(Normal(0.0, 1.0))`), whose measure carries no
  `θ` and stays `Float64` while the conditional log-likelihoods being summed into it are Dual.
  The accumulator is now promoted against `θ` as well. The bug predates this release but was
  unreachable while the default outer optimizer was derivative-free; it would have surfaced as
  soon as the default became gradient-based. Non-AD fits and models whose measure does depend
  on `θ` are bit-unchanged, since `promote_type` is the identity in both cases.

### Other changes

- All nine optimization-based methods (`MLE`, `MAP`, `Laplace`, `FOCEI`, `GHQuadrature`,
  `SAEM`, `MCEM`, `Pooled`, `PooledMap`) now precondition the outer problem by default,
  via a new `precondition::Bool = true` keyword. The optimizer works in a scaled offset
  `θ_transformed = θ0 + s .* z` and therefore always starts from `z = 0`, with `s = 1` for
  coordinates already in log/logit space and `s = max(abs(θ0), 1)` for genuinely
  natural-scale `:identity` coordinates. This removes a failure mode in which a coordinate
  whose starting value was near zero could not move at all, because several optimizers size
  their initial trial step relative to `abs(x0)`. Set `precondition = false` to optimize the
  transformed vector directly, which reproduces earlier results bit-for-bit. With
  preconditioning on, the optimizer object returned by `get_raw` works in `z`; `get_params`
  is unaffected. `SAEM` and `MCEM` re-anchor `θ0` at the current iterate each M-step.
- Optimization-based methods that can return a non-finite objective now hand the optimizer a
  large finite value derived from the best objective seen so far, rather than `Inf`. A line
  search cannot read a slope from `Inf`, so an overflowing trial step used to abort the fit at
  its starting value; it now backtracks out of the infeasible region.

- `Laplace` and `FOCEI` now document that a gradient-based outer optimizer must cap its
  line-search step. With the outer gradient corrected (see above) it is usable, and on the widest
  benchmark model it beats the derivative-free default by ~536 `-2LL` units - but the gradient's
  coordinates can span four orders of magnitude at a poorly scaled start, so an uncapped unit
  first step overflows into the region where the marginal is not finite. `BackTracking(maxstep =
  1.0)`, the convention the inner optimizer has always used, takes `pheno_sd` from `-2LL` 6038 to
  973.44 (the BOBYQA optimum) and converges in 91 s instead of exhausting `maxiters` in 623 s.
  Finite `lb`/`ub` are an alternative - they route through `Fminbox`, whose barrier keeps
  iterates interior - but are ~300x slower for the same answer. Do not combine a step cap with a
  shrunken `alphaguess`; the two starve each other.
- `FOCEI` accepts BlackBoxOptim optimizers, on the same terms as `Laplace`: finite bounds
  on every free parameter are required and the start is clamped into the box.
- `Optimization` is capped below 5.7. Optimization 5.7.0 stopped exporting the
  `SciMLBase` module name, and `LikelihoodProfiler` (up to its current 1.5.3) relies on
  that export: it imports only individual names via
  `@reexport import SciMLBase: ...` yet defines `SciMLBase.remake`, so it fails to
  precompile with `UndefVarError: SciMLBase not defined in LikelihoodProfiler`. That broke
  every fresh dependency resolve, including CI, the docs build and Aqua's
  persistent-tasks probe. The cap can be lifted once LikelihoodProfiler imports
  `SciMLBase` itself.

## v0.2.0

### Breaking changes

- Plotting migrated from Plots.jl to Makie/CairoMakie. All plotting functions now live in
  the `NoLimitsMakieExt` package extension, loaded by `using CairoMakie` (or another Makie
  backend). See the migration guide in the documentation. (#64, #65)
- Result accessors renamed to inference-neutral names. The seven optimization result
  structs are collapsed into a single `StandardOptimizationResult`. (#80, #83)
- `joint_loglikelihood` is replaced by `complete_data_loglikelihood`. (#60, #83)
- `posterior_moments` is split into `empirical_bayes` and `empirical_bayes_covariance`. (#83)
- Laplace and FOCEI now default the outer optimizer to `NLopt.LN_BOBYQA()` instead of a
  gradient-based method. Pass `optimizer=` to restore the previous behaviour. (#31)

### New features

- Public method-developer API for writing custom NLME estimators: likelihood, posterior
  and empirical-Bayes primitives, the `FittingMethod` framework, a `FitContext`
  convenience tier, a Bayesian build path, and a documentation reference. (#80, #82, #83)
- Closed-form fast path for linear ODE systems (diagonal, general, with events, and
  hybrid closed-form/numeric), detected automatically. (#72)
- `predict` gained a `re_mode` keyword with `:population`, `:ebe`, `:reestimate` and
  `:marginal` prediction modes. (#73)
- `RealLiePSDMatrix`, a Lie-algebraic covariance parameterization with per-eigenvalue box
  bounds, block-diagonal structure and eigenvalue fixing. (#50)
- `crossing_rootval` for root-finding on model signals, and a `t0` option for
  `DataModel`. (#53)
- Likelihood integration over multiple datasets, and a default `maxiters` for ODE
  solves. (#51)
- `RealNumber` and `RealVector` with finite bounds and no explicit prior now default to a
  uniform prior over the bounds. (#44)
- `logabsdetjac` implemented for all structured parameter scales. (#81)
- Exact second-order ForwardDiff derivatives for `:expm` and `:lie` covariance
  parameterizations. (#78)
- `complete_data_loglikelihood_per_individual` is part of the public API and rendered in
  the API reference. (#83)

### Estimation improvements

- SAEM: retuned defaults and a windowed, Monte-Carlo-noise-aware early-stopping criterion
  replacing the previous convergence test, which in practice never fired. (#68)
- SAEM: the `sa_anneal` floor now also applies on the closed-form Gaussian variance
  update path, where it was previously inert. (#70)
- MCEM: adopts the same windowed early-stopping criterion. (#69)

### Bug fixes

- `extra_objective` dropped the random-effects variance term in SAEM and MCEM and had a
  sign error in MCMC and VI. (#52)
- Fixed five latent bugs found in a code audit: Laplace penalty gradient, `constants_re`
  handling in cross-validation, HMM filtering in MCMC residuals, a SAEM skip path, and an
  inert NPF seed. (#48)
- `fit_cv` no longer throws a type error with `fold_serialization=EnsembleSerial()`. (#40)
- `summarize` uses fixed 4-decimal numeric formatting. (#62)
- Fixed a plotting issue for crossing computations. (#53)

### Performance

- Type-stability and allocation fixes on the estimation hot path, including the
  closed-form ODE path. (#75, #76)
- Laplace shares the level-to-index map across random-effect batches, reducing setup from
  O(N^2) to O(N). (#57)
- Removed dead code and duplicate helpers across estimation and plotting. (#48, #55, #59,
  #63, #74)

### Dependencies

- Lifted the OrdinaryDiffEq v7 and Roots v3 compat caps. (#66)
- Allow DataInterpolations v9 and DiffEqBase v7.6. (#71)
- Dropped the Parameters.jl dependency. (#49)

## v0.1.0

Initial release.
