# BayesVEM

Variational Bayes EM (BayesVEM) is full variational Bayes for mixed-effects models with priors
on all free fixed effects. It extends [VEM](vem.md) by a Gaussian variational
distribution of the fixed effects. Model and family:

```math
p(y, b, \theta) = p(\theta) \prod_i p(y_i \mid b_i, \theta)\, p(b_i \mid \theta), \qquad
q(\theta) \prod_i q(b_i \mid \theta; \kappa_i).
```

`q(θ)` is Gaussian on the transformed (unconstrained) scale `z` of the free fixed
effects, `θ = θ(z)`, and `q(b_i | θ; κ_i)` is the variational distribution of VEM, whose
mean follows paired fixed effects such as `a` in `a + η`. BayesVEM maximizes the lower bound

```math
\log p(y) \ge \mathbb{E}_{q(z)}\Big[\sum_i w_i\, \mathrm{ELBO}_i(\theta(z), \kappa_i)
    + \log p(\theta(z)) + \log\Big|\det \frac{\partial \theta}{\partial z}\Big|\Big]
    + H\big[q(z)\big],
```

with `ELBO_i` the batch bound of VEM and `w_i` the batch weights of the `DataModel`.

- The Jacobian term is needed because `q` lives on `z` and the prior on the natural
  scale. (MAP, which maximizes the prior on the natural scale, has no such term.)
- The prior, the Jacobian and the entropy enter once. Batch weights and [MiniBatch](minibatch.md) scaling apply only to the data term.
- The expectation over `q(z)` uses `n_theta_draws` fixed draws, standardized to zero
  mean and an identity sample covariance. If a `:diagonal` family has no more draws than
  coordinates, each coordinate is instead scaled to a unit second moment. With raw draws,
  the fitted variance of a quadratic integrand would be off by the sample second moment of
  the draws (about 25% at 30 draws). A dense family with no more draws than coordinates
  would also make the objective unbounded, so it is rejected.

## Applicability

- Requires random effects and a prior on every free fixed effect.
- `penalty`, `extra_objective`, `refine`, `n_is`, a [`PlanarFlowFamily`](@ref) and
  `precision = Float32` are rejected.
- Every other [VEM](vem.md) option applies, including `adtype = AutoEnzyme(...)`, the
  Optimization.jl `optimizer`/`optim_kwargs`, and [MiniBatch](minibatch.md).
- `lb`, `ub` and model bounds act on the mean of `q(z)` only. A draw outside the
  support of a prior makes the objective infinite, so the line search backs off.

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

- `theta_family = :diagonal`: `:diagonal` or `:dense` Gaussian `q(z)`.
- `n_theta_draws = :auto`: 30 for `:diagonal` and `max(30, 2p)` for `:dense`, with `p`
  the number of free transformed coordinates. `:dense` needs more than `p` draws.
- All other keywords are VEM keywords (`family` of `q(b)`, `n_samples`, `optimizer`, ...).

## Results

- `get_params(res)` is `θ` at the mean of `q(z)`.
- `get_objective(res)` is the negative bound, which is also stored as `get_notes(res).elbo`.
  `get_loglikelihood` is not defined for BayesVEM fits.
- `get_notes(res).theta_q` holds `q(z)`: `mean` and lower-triangular `scale` on the
  transformed scale of the free fixed effects, and `family`.
- `sample_posterior(res; n_draws)` draws natural-scale fixed effects from `q`.
- `compute_uq(res)` gives posterior intervals from these draws (`method = :chain`).
- `get_variational_distributions`, the empirical Bayes modes and `save_fit`/`load_fit`
  work as for VEM.

## What BayesVEM Is Not

The factorization `q(θ) q(b | θ)` keeps the posterior mean, but the variances of `θ` are
typically too small. On a random-intercept model, BayesVEM gives the exact posterior mean and
the following variances:

```math
y_{ij} = a + b_i + e_{ij}, \quad b_i \sim N(0, \omega^2), \quad e_{ij} \sim N(0, \sigma^2),
\quad a \sim N(0, \tau^2),
```

with `N` individuals of `n` observations each and `ω`, `σ` known. There, the variance of
`q(a)` is

```math
\operatorname{Var}_q(a) = \Big(\frac{N}{\omega^2} + \frac{1}{\tau^2}\Big)^{-1}
\quad\text{instead of}\quad
\operatorname{Var}(a \mid y) = \Big(\frac{N}{\omega^2 + \sigma^2 / n} + \frac{1}{\tau^2}\Big)^{-1}.
```

For full posterior uncertainty, use [MCMC](mcmc.md).

## API

```@docs
BayesVEM
```
