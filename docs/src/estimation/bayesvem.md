# BayesVEM

BayesVEM is variational Bayes for mixed-effects models with priors on all free fixed
effects. It approximates the joint posterior of the fixed effects and the random effects by
Gaussian distributions. One fit needs far fewer model evaluations than [MCMC](mcmc.md).

```math
p(y, b, \theta) = p(\theta) \prod_i p(y_i \mid b_i, \theta)\, p(b_i \mid \theta), \qquad
p(z, b \mid y) \approx q(z) \prod_i q(b_i \mid z).
```

`z` are the free fixed effects on their transformed (unconstrained) scale, `θ = θ(z)`, and `b_i` are
the random effects of batch `i` (one individual, or individuals that share random effects).

## Variational Family

- `q(z)` is Gaussian.
- `q(b_i | z)` is the random-effect distribution at `z` times a Gaussian factor for the data:

```math
q(b_i \mid z) \propto p(b_i \mid \theta(z))\,
\exp\Big(a(z) \Big[(h_i + G_i \delta)^\top (b_i - m_i)
    - \tfrac12 (b_i - m_i)^\top \Lambda_i (b_i - m_i)\Big]\Big),
\qquad a(z) = e^{c^\top \delta}.
```

`δ` is the change of `z` from a reference point in the coordinates that enter the likelihood
itself. The parameters of the random-effect distribution act through `p(b_i | θ(z))` exactly, the
other fixed effects through the fitted slopes `G_i` and `c` (for at most 200 coordinates, smallest
parameter blocks first). `Λ_i` is positive semidefinite, so `q(b_i | z)` is a proper distribution
for every `z`.

This dependence of `b_i` on `z` matters for the uncertainty of the fixed effects. With a
`q(b_i)` that ignores `z`, the posterior standard deviations of the fixed effects are too
small. For a linear Gaussian model with fixed effects on the identity scale and one residual
standard deviation on the log scale, the family contains the exact conditional posterior of
`b_i`.

Random effects that are not Gaussian use the same form on the standardized scale of their
prior transport, where the prior is `N(0, I)`.

## Objective

BayesVEM maximizes the lower bound

```math
\log p(y) \ge \mathbb{E}_{q(z)}\Big[\log p(\theta(z))
    + \log\Big|\det \frac{\partial \theta}{\partial z}\Big|
    + \sum_i w_i \Big(\mathbb{E}_{q(b_i \mid z)}\big[\log p(y_i \mid b_i, \theta(z))\big]
    - \mathrm{KL}\big(q(b_i \mid z) \,\|\, p(b_i \mid \theta(z))\big)\Big)\Big]
    + H\big[q(z)\big]
```

with the batch weights `w_i` of the `DataModel`. The Jacobian term is needed because `q` lives on
`z` and the prior on the natural scale. ([MAP](mle.md#MAP-Estimation) maximizes the prior on the natural scale
and has no such term.)

1. **Start.** With `z` at a point, the fit starts from the empirical Bayes modes at the start
   values and alternates short optimizer runs with a rescaling of `z` to unit posterior curvature.
2. **Joint fit.** `q(z)` and all `q(b_i | z)` are fitted on `n_theta_draws` fixed joint draws. These are
   antithetic Latin hypercube draws with zero mean and identity covariance, so quadratic
   functions are integrated exactly.
3. **Check.** The bound and its gradient are evaluated on fresh draws. If the gradient exceeds 0.25
   posterior standard deviations, the number of draws is doubled, up to 512.

With more than 256 free coordinates, `q` would adapt to a fixed set of draws. By default the joint
fit then consists of `maxiters` steps (default 1000) of Adam with 16 new draws in every step. With more than
256 network weights, the start is also limited to 20 iterations: a longer one overfits the weights.

A fit whose final gradient on fresh draws exceeds 0.5 posterior standard deviations is
reported as not converged (`get_converged(res) == false`): its result still depends on the draws.
`get_notes(res).not_converged` gives the reason. Typical causes are likelihoods with jumps in the
random effects, such as lag times, and networks with many weights.

The bound can have several optima, and one fit finds only one of them, also when it is reported as
converged. [Multistart](multistart.md) runs the fit from several starting points and keeps the one with
the highest bound.

## Applicability

- Requires random effects and a prior on every free fixed effect.
- `penalty`, `extra_objective` and `precision = Float32` are rejected.
- `lb`, `ub` and model bounds act on the mean of `q(z)` only.
- With [MiniBatch](minibatch.md), the start uses all batches and the joint fit the minibatches.
- `adtype = AutoEnzyme(...)` requires Gaussian random effects. It is faster than the default from
  several hundred network weights on; for smaller models its long first compilation does not pay off.

## Basic Usage

```julia
using NoLimits
using DataFrames
using Distributions
using Random

model = @Model begin
    @fixedEffects begin
        a = RealNumber(0.0; prior = Normal(0.0, 2.0))
        ω = RealNumber(0.5; scale = :log, prior = LogNormal(log(0.5), 0.5))
        σ = RealNumber(0.5; scale = :log, prior = LogNormal(log(0.5), 0.5))
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end

# df: a DataFrame with columns ID, t and y
dm = DataModel(model, df; primary_id = :ID, time_col = :t)
res = fit_model(dm, NoLimits.BayesVEM(); rng = Random.Xoshiro(1))
```

## Options

- `theta_family = :auto`: covariance of `q(z)`. `:auto` takes the correlations from the
  posterior curvature of the start stage and fits the scales. The weights of neural networks
  (`NNParameters`) get no correlations: their posterior is far from Gaussian, and correlations from
  its curvature at one point led to worse bounds. `:dense` fits the full
  covariance, which takes longer with many coordinates. `:diagonal` uses no correlations.
- `n_theta_draws = :auto`: number of joint draws. `:auto` starts with 64, or with twice the number of
  free coordinates plus random effects of a batch if that is more (up to 512), and doubles them as
  described above, or takes new draws in every step with more than 256 free coordinates. An even
  integer fixes the number.
- `optimizer`, `optim_kwargs`, `adtype`, `lb`, `ub`, `ignore_model_bounds` and `ebe_*` work as for
  [VEM](vem.md). An Optimisers.jl rule such as `Optimisers.Adam(0.01)` applies to the joint fit and
  takes new draws in every step.

## Results

- `get_params(res)` is `θ` at the mean of `q(z)`.
- `get_objective(res)` is the negative bound on the fresh draws, which is also stored as
  `get_notes(res).elbo`. `get_loglikelihood` is not defined for BayesVEM fits.
- `get_notes(res).theta_q` holds `q(z)`: `mean` and lower-triangular `scale` on the
  transformed scale of the free fixed effects, and `family`.
- `sample_posterior(res; n_draws)` draws natural-scale fixed effects from `q`.
- `compute_uq(res)` gives posterior intervals from these draws (`method = :chain`).
- `get_variational_distributions(res)` gives the mean and covariance factor of the random effects of
  each batch, averaged over `q(z)`.
- The empirical Bayes modes and `save_fit`/`load_fit` work as for VEM.

## Importance Weighting

`compute_uq(res; method = :importance)` corrects the Gaussian approximation of the fixed effects. It
draws them from a wider version of `q(z)` and weights every draw with its exact posterior density.
A few draws of the random effects estimate the likelihood of each group of random effects
(importance sampling squared, [Tran, Scharth, Pitt and Kohn 2013](https://arxiv.org/abs/1309.3339)).
The weighted draws follow the exact posterior up to Monte Carlo error. The proposal is adapted in
up to 3 rounds.

```julia
uq = compute_uq(res; method = :importance, rng = Random.Xoshiro(2))

diag = get_uq_diagnostics(uq)
diag.accepted                              # false: do not use uq
diag.khat, diag.ess                        # Pareto k-hat and effective number of draws
diag.log_evidence, diag.log_evidence_se    # log p(y) and its standard error
get_uq_intervals(uq)
```

The result is a [`UQResult`](@ref) as for MCMC draws. The diagnostics also hold `rounds` and
`random_effect_draws`. The weights are accepted if the Pareto k-hat is below 0.7 (Vehtari et al.
2024) and at least 30 % of the draws are effective. Otherwise a warning is given: do not use the
result, use [MCMC](mcmc.md) with several chains, which warns if they disagree. Its sampler `:bayesvem` starts from
such a fit: `fit_model(dm, MCMC(; sampler = :bayesvem))` or
`compute_uq(res; method = :mcmc_refit, mcmc_sampler = :bayesvem)`.

- Only the fixed effects are corrected, not the random effects.
- Parameters with `calculate_se = false` are part of the weights but are not reported.
- `DataModel` `weights` other than 0 and 1 are not supported. With `likelihood_weights` the log
  evidence is that of the weighted likelihood.
- The checks cannot detect with certainty a part of the posterior that no draw reached.

## What BayesVEM Is Not

- The approximation is Gaussian on the transformed scale. For skewed or multimodal posteriors, for
  example of weakly identified variance parameters, means and standard deviations can differ
  clearly from those of the posterior, and the standard deviations are usually too small.
- When the outcome is not normal or the random effects enter nonlinearly, the standard deviations
  of the random effects are estimated slightly too low. More individuals do not reduce this
  error, but the posterior gets narrower, so with many individuals the error can exceed the
  reported posterior standard deviation.
- `q(z)` covers the whole transformed scale. If the support of a prior ends inside that scale and the posterior
  is near this edge, `q(z)` shrinks to avoid the edge, and the standard deviations of all parameters can be
  far too small, also in a converged fit. Examples are `truncated(Normal(0, 1), 0, Inf)`, and `lower` and
  `upper` without a prior (which give a `Uniform` prior), on the identity scale. The fit warns if the mean of
  `q(z)` is less than 4.5 standard deviations away from an edge along a coordinate of `z`. Use a scale that
  matches the support: `:log` for `(0, Inf)`, `Logit(a, b)` for `(a, b)`. Where the type of a parameter fixes
  its scale, use a prior that covers the whole scale: for example `LogNormal` instead of `Uniform` priors for a
  `RealDiagonalMatrix`, and `Dirichlet` for a `ProbabilityVector`.
- The bound is a lower bound of `log p(y)`, not an estimate of it. [Importance weighting](#Importance-Weighting)
  estimates it.
- The slopes `G_i` and `c` cover at most 200 coordinates, smaller parameter blocks first. In
  networks with more weights, `q(b_i | z)` does not follow the weights, and their standard
  deviations are too small.

Importance weighting corrects the fixed effects or warns that it cannot. For full posterior
uncertainty, also of the random effects, use [MCMC](mcmc.md).

## API

```@docs
BayesVEM
```
