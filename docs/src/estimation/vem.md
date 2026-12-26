# VEM

Variational expectation maximization (VEM, Tarek and Afonso 2026, arXiv:2604.26160)
replaces the marginal likelihood of a mixed-effects model by the evidence lower bound

```math
\sum_i \mathrm{ELBO}_i(\theta, \kappa_i), \qquad
\mathrm{ELBO}_i = \mathbb{E}_{q(\eta;\kappa_i)}\big[\log p(y_i, \eta \mid \theta)\big] + H\big(q(\cdot;\kappa_i)\big),
```

with one Gaussian variational distribution ``q(\eta; \kappa_i)`` per random-effect batch.
The fixed effects ``\theta`` and all variational parameters ``\kappa`` are optimized
jointly. The expectation uses a fixed rule per fit: a Gauss-Hermite rule with positive weights for batches
with at most three random effects, otherwise a fixed set of standard-normal draws. The
objective is therefore deterministic and admits quasi-Newton steps and line searches.

VEM needs no inner mode finding or Hessian per objective evaluation, unlike
[Laplace](laplace.md) and [FOCEI](focei.md), so it scales to models with many fixed
effects (e.g. neural networks) and many random effects.

## Applicability

- Requires a model with random effects and at least one free fixed effect.
- `penalty`, `extra_objective` and the batch and likelihood weights of the `DataModel` are supported (see
  [Penalties and Weights](#Penalties-and-Weights));
  fixed-effect priors are ignored.
- Any continuous random-effect distribution is supported with the default `adtype`
  (the same set as [GHQuadrature](ghquadrature.md)); discrete random effects are rejected.
  A non-ForwardDiff `adtype` (reverse mode) requires Gaussian (`Normal`/`MvNormal`)
  random effects. A `Distributions.Laplace` random effect, whose density has a kink, is fitted
  without the refinement and with a warning; `GHQuadrature` is more accurate for it.

## Basic Usage

```julia
using NoLimits
using DataFrames
using Distributions
using Random

model = @Model begin
    @fixedEffects begin
        a = RealNumber(0.0)
        b = RealNumber(0.0)
        σ = RealNumber(0.5; scale = :log)
        Ω = RealPSDMatrix([0.3 0.0; 0.0 0.3]; scale = :cholesky)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
    end
    @formulas begin
        y ~ Normal((a + η[1]) + (b + η[2]) * t, σ)
    end
end

# df: a DataFrame with columns ID, t and y
dm = DataModel(model, df; primary_id = :ID, time_col = :t)
res = fit_model(dm, NoLimits.VEM(); rng = Random.Xoshiro(1))
get_params(res; scale = :untransformed)
```

## Optimizer Interface

VEM takes the same optimizer keywords as [`Laplace`](@ref) and [`MLE`](@ref):

- `optimizer`: any Optimization.jl optimizer. The default is
  `LBFGS(m = 20, linesearch = BackTracking(maxstep = 30.0, iterations = 30))` from OptimizationOptimJL.
- `optim_kwargs`: keyword arguments forwarded to `Optimization.solve`. With the default
  (`nothing`) VEM uses `(; maxiters = 1000)`, plus `g_abstol = 1e-5`, `reltol = 1e-8` and
  `allow_f_increases = false` for an Optim.jl optimizer (`reltol = 1e-12` for a
  `PlanarFlowFamily`, whose ill-conditioned joint problem `1e-8` stopped early). A
  NamedTuple you pass replaces these defaults.
- `adtype`: the default `AutoForwardDiff()` differentiates batch by batch in forward mode.
  Reverse mode through Enzyme differentiates each batch's ELBO over the fixed effects and
  that batch's variational parameters in one pass and pays off for roughly 100 or more
  fixed-effect coordinates. The reverse passes run one after another on the calling task
  (see below).
- `lb`, `ub`, `ignore_model_bounds`: bounds on the transformed fixed-effect scale, resolved
  as for the other methods (model-declared bounds by default). The variational parameters
  are unbounded, so optimizers that need finite bounds on every coordinate
  (BlackBoxOptim methods, `ParticleSwarm`) are rejected with an error.

The optimizer receives the objective value and its analytic gradient in one call, on a
diagonally rescaled offset of the fixed effects. The optional refinement step (`refine`)
uses the same optimizer, `optim_kwargs` and bounds.

```julia
using OptimizationOptimJL

res = fit_model(
    dm,
    NoLimits.VEM(; optimizer = OptimizationOptimJL.BFGS(), optim_kwargs = (; maxiters = 300));
    rng = Random.Xoshiro(1),
)
get_iterations(res)
```

Reverse mode with Enzyme (load Enzyme first):

```julia
using Enzyme

ad = NoLimits.Optimization.AutoEnzyme(;
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Duplicated,
)
res = fit_model(dm, NoLimits.VEM(; adtype = ad); rng = Random.Xoshiro(1))
```

Which estimators offer reverse mode, and the compile time of a first Enzyme fit, are described in [Automatic differentiation for large networks](../model-building/universal-function-approximators.md#Automatic-differentiation-for-large-networks).

## Penalties and Weights

The `penalty` and `extra_objective` keywords of [`fit_model`](@ref) work as for
[Laplace](laplace.md). Both are functions of the fixed effects on the natural scale; they
are added to the negative ELBO of the joint fit, to the objective of the `refine` step and to
the reported objective, and their gradients (ForwardDiff) enter the optimizer's gradient.
Under [`MiniBatch`](@ref) they are added once per iteration and are not multiplied by
`nbatches / |B|`. The ELBO in the notes of `get_result(res)` excludes them.

```julia
res = fit_model(
    dm, NoLimits.VEM();
    penalty = (; a = 10.0),                       # adds 10 a²
    extra_objective = θ -> 5.0 * (θ.b + 0.5)^2,   # any differentiable function of θ
    rng = Random.Xoshiro(1),
)
```

Batch weights of the `DataModel` (`DataModel(...; weights = :w)`) multiply the ELBO
term of each random-effect batch, and its marginal-likelihood term in the `refine` step and
in the reported objective, so a weight of 2 is equivalent to a duplicated individual. The
optimal variational distribution of a batch does not depend on its weight. Random-effect
levels fixed through `constants_re` are conditioned on, as for Laplace: they contribute the
conditional likelihood of their observations, their prior density is not added (only whether
the fixed value lies in the support of the random-effect distribution is checked), and a batch
without free levels (and hence without variational distribution) contributes its
log-likelihood at the fixed values. Batches of weight zero do not enter the objective; their reported variational
distribution is the Laplace approximation at ``\hat\theta``.

With `DataModel(...; likelihood_weights = :v)` each individual's conditional log-likelihood in the ELBO is multiplied by its weight, so `q` approximates the posterior of the weighted integrand of [Conditional-Likelihood Weights](../data-model-construction.md#Conditional-Likelihood-Weights). `sample_random_effects` therefore does not draw from `q` in this case but from the Laplace approximation of the unweighted conditional posterior at ``\hat\theta``.

## Variational Options

- `family = :dense`: full lower-triangular scale; `:diagonal` gives a mean-field family,
  which cannot represent posterior correlations between random effects.
- `expectation = :auto`, `n_samples = :auto`: quadrature for batches with at most three
  random effects, otherwise `n_samples` fixed draws (`:auto` uses max(16, 4 n_b), and
  max(64, 8 n_b) for a `PlanarFlowFamily`). With
  fewer draws than n_b + 1 (dense family and `PlanarFlowFamily`) or a single draw (diagonal
  family) the sample-average ELBO has no maximum, and `fit_model` raises an `ArgumentError`.
  An explicit `expectation = :quadrature` is rejected in the same way when a batch has more
  than three random effects (the sparse rule for such a batch has signed weights, over which
  the ELBO has no upper bound).
  A `PlanarFlowFamily` always uses Monte Carlo draws; `expectation = :quadrature` is rejected
  for it. Each planar layer scales the density by at most a factor 11 (wᵀû ≤ 10), which
  keeps the sample-average ELBO of the flow family bounded. The bound does not give a
  maximum: a flow family optimizes the ELBO against fixed base draws, and the optimizer can
  keep fitting layers to single draws, so the ELBO of a flow fit is biased upward and the
  parameters can keep drifting. A fit without refinement (`refine = false`, or when `:auto`
  does not refine) can therefore end at the iteration cap; it then keeps `converged = false`
  and VEM warns. In that case use more draws (`n_samples`), fewer layers, or a Gaussian
  family (`:dense` or `:diagonal`).
- `init = :laplace`: start each q at the Laplace approximation of the batch posterior at
  the starting values; `:prior` starts from the random-effect prior.
- `refine = :auto`, `refine_nodes = 64`: after the joint fit, maximize an adaptive
  quadrature (or importance-sampled) marginal likelihood over the fixed effects, with the
  rule of each batch re-centered at the mode of its integrand at every θ. This removes the
  bias of the Gaussian family. `:auto` refines for at most 50 free fixed-effect
  coordinates and at most three random effects per batch. When a 10 times larger standard
  deviation of a Normal or LogNormal random effect lowers that objective, the refinement
  restarts from there, since the gradient in log scale vanishes near zero variance and a fit
  from a tiny start could stop at a collapsed variance (scalar standard deviations only).
  Without a refinement, and with `n_is > 0`, VEM warns in that case. A model with a kink in the
  density of a random effect (`Distributions.Laplace`, also truncated or in a mixture) is never
  refined: the rule does not hold there and exceeds the marginal likelihood without limit as the
  scale goes to 0.
- `refine_tol = 5e-4`: the L-BFGS stage of the refinement hands over to its Newton finish
  as soon as one iteration lowers the objective (the negative marginal log-likelihood) by
  less than `refine_tol`, which is 1e-3 in -2 log-likelihood. This is a normal stop, not
  `get_notes(res).refine_stalled`; the Newton finish decides convergence as before. On ODE
  models the last L-BFGS iterations took up to 10 s each and gained less than 1e-4. The
  restarts for a collapsed standard deviation run without this stop. `refine_tol = 0` keeps
  the previous rule.
- `n_is = 1000`, `is_df = 5.0`: importance-sampling draws and t degrees of freedom of the
  reported objective, an estimate of ``-\log p(y \mid \hat\theta)``, for batches with more
  than three random effects. Batches with one to three random effects use adaptive
  Gauss-Hermite quadrature around q (the `refine` rule; after a refinement centered at the
  mode at the estimate) instead. The rule starts with 21, 9² or 7³ nodes. With an Optim.jl optimizer
  and at most 50 fixed-effect coordinates, the refinement does most of its work with 5, 3² or 3³
  nodes (or 9, 5² or 5³) where their marginal log-likelihood at its start agrees with the full rule
  to 0.5. Its final Newton steps use all nodes, so the estimate is the optimum of the full rule. As for
  `GHQuadrature(level = :auto)`, when every batch has one random effect the number of nodes
  is raised (n → 2n + 1, at most 4 times, refitting a refinement from the estimate) until the
  marginal log-likelihood at the estimate changes by at most 0.01 between two rules; a
  random effect on a half-line (`Exponential`, `Gamma`, `truncated(Normal(μ, ω), 0, Inf)`)
  with posterior mass near the edge needs more than 21 nodes, since the transport
  ``\eta = a + \exp(z)`` gives the integrand an exponential tail in ``z``. For batches with two or
  three random effects, the full rule is compared at the estimate with the fewer nodes of the
  refinement or, if there are none or they differ by more than 0.5, with the next finer rule
  (11² or 9³ nodes). When these two differ by more than 0.5, the fit warns and reports
  `converged = false`. The values and node counts of the last comparison are in
  `get_notes(res).rule_check`.
  `n_is = 0` reports the negative ELBO instead.
  `get_result(res).notes.elbo` is the ELBO of the joint fit (its fixed effects and fitted
  q, also after a refinement). With Monte Carlo draws it is the sample average over the
  fixed draws the fit optimized, biased upward, so it can exceed ``\log p(y \mid \theta)``.
  A fit whose joint ELBO is not finite, or (when all batches use the quadrature rule)
  exceeds the quadrature log marginal likelihood at the same fixed effects by more than
  max(1, 0.1%), is reported with a warning and `converged = false`, also after a converged
  refinement.
- `ebe_*`: options of the empirical Bayes modes computed after the fit.

## Results and Reproducibility

`get_objective` returns the quadrature or importance-sampling estimate of the negative marginal
log-likelihood (plus `penalty` and `extra_objective`), `get_iterations` the iterations of the
joint fit and `get_converged` whether the joint fit (and an accepted refinement) ended with a
successful return code. The notes of `get_result(res)` hold the final ELBO, the number of
refinement iterations and the fitted variational parameters in random-effect batch order.

[`get_variational_distributions`](@ref) returns the fitted variational distributions per
individual, in the order of the individuals of the `DataModel`: the batch, mean and
Cholesky scale factor of ``q``, whether ``q`` is a distribution of the random effects
themselves (`:natural`, Gaussian random effects) or of the standardized variables of the
prior transport (`:standardized`), and the random effect, level and component of each
coordinate. Individuals linked by a shared random-effect level share one joint ``q``.

```julia
vd = get_variational_distributions(res)
vd.mean[1]          # q mean of the first individual
vd.coordinates[1]   # [(re = :η, level = 1, component = 1), (re = :η, level = 1, component = 2)]
```

All randomness comes from the `rng` keyword of `fit_model`, as for [SAEM](saem.md) and
[MCEM](mcem.md). The default is a fresh `Xoshiro(42)` per call, so fits are reproducible by
default. Whether another seed changes the fit depends on the parts that draw from it:

- Batches with at most three random effects (default `expectation`, Gaussian family): the
  ELBO, the refinement and the reported objective use fixed quadrature nodes, and the fit
  starts from the model's initial values (or `theta_0_untransformed`). The estimates and the
  objective are the same for every seed.
- Batches with more than three random effects, `expectation = :mc` or a `PlanarFlowFamily`:
  the ELBO uses `n_samples` Monte Carlo draws, a refinement of such batches uses
  multivariate-t nodes, and their reported objective is an importance-sampling estimate.
  The estimates and the objective depend on the seed.
- [`MiniBatch`](minibatch.md) draws its batch subsets from the `rng`.
- The start repair (only when the start has no finite log-likelihood) and the multistart of
  the empirical Bayes modes also draw from the `rng`; they do not change the fixed-effect
  estimates of a fit from a valid start.

Seeds therefore replicate the Monte Carlo error of the draws where draws are used; they do
not vary the start values. For fits from several starts wrap the method in
[`Multistart`](multistart.md) or pass `theta_0_untransformed`.

The `serialization` keyword of `fit_model` (default `EnsembleThreads()`) parallelizes the
per-batch work (ELBO and gradient, initialization, refinement, importance sampling and
EBEs) over Julia threads, except the Enzyme reverse-mode gradient passes described below;
`EnsembleSerial()` runs it on one thread. Random draws are made
before the threaded loops and batch results are summed in batch order, so a threaded fit is
bitwise equal to a serial one with the same `rng`, for every `adtype`.

With an Enzyme `adtype` the reverse-mode gradient passes always run serially on the task
that calls `fit_model`, whatever `serialization` is; only the value-only evaluations are
threaded. Threaded Enzyme reverse passes intermittently corrupted the Julia heap on Julia
1.12 (a segmentation fault or "GC error (probable corruption)" after tens to hundreds of
fits, issue #375). The guard does not cover fits that run concurrently or on a task that
can move between threads: `Multistart` with its default `EnsembleThreads()`, or a fit inside
`Threads.@spawn`. Use `Multistart(...; serialization = EnsembleSerial())` with Enzyme.

Stochastic VEM (a random subset of batches per optimizer iteration) is a wrapper around the method: `fit_model(dm, MiniBatch(VEM(); schedule = 50))`. See [Mini-batching](minibatch.md).

## Start Values

The optimum of the Gaussian evidence lower bound that VEM reaches can depend on the start
values of the fixed effects. On four benchmark problems, VEM fits from a single start ended
at points whose -2 log-likelihood was 1.4 to 14.2 above the best value found for the same
problem. Fit VEM from several starts with [`Multistart`](multistart.md), with sampling
distributions in `dists` for the parameters whose start values are uncertain. A parameter
without an entry in `dists` is drawn from its prior, if it has one, and otherwise keeps its
initial value. For the model of [Basic Usage](#Basic-Usage):

```julia
ms = NoLimits.Multistart(;
    dists = (; a = Normal(0.0, 1.0), b = Normal(0.0, 1.0)),
    n_draws_requested = 20,
    n_draws_used = 5,
)
res_ms = fit_model(ms, dm, NoLimits.VEM(); rng = Random.Xoshiro(1))
```

`get_multistart_best(res_ms)` returns the run with the highest Laplace approximation of the
marginal log-likelihood at its estimate; accessors called on `res_ms` use that run.

## Downstream Analysis

- Wald uncertainty quantification (`compute_uq(res; method = :wald)`) uses the marginal
  Hessian of the FOCEI approximation at the VEM estimate (of the Laplace approximation when
  FOCEI does not support the outcome distributions), as SAEM and MCEM do without Louis
  information.
- [`sample_random_effects`](@ref) and the `:conditional` mode of [`fit_cv`](@ref) draw
  from the fitted variational distribution of each batch, ``b = m_i + L_i \xi`` with
  ``\xi \sim N(0, I)`` (through the prior transport for non-Gaussian random effects). For a
  `PlanarFlowFamily` the draws come from its moment-matched Gaussian; batches of weight zero
  are drawn from the Laplace approximation at ``\hat\theta``, and so are all batches when
  `sample_random_effects` gets other data or another `constants_re` than the fit. Fits restored
  with `load_fit` sample the same way.
- [`fit_cv`](@ref) passes `constants_re` to the VEM training fits.

## API

```@docs
VEM
PlanarFlowFamily
get_variational_distributions
```

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [Laplace](laplace.md) - the deterministic approximation VEM is often compared with.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
