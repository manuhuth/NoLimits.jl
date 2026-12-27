# Cross-Validation

Cross-validation (CV) is the standard way to estimate out-of-sample predictive performance. For mixed-effects models the key design choice is how to handle random effects for test individuals: a subject who appeared in training has a posterior `p(b | y_train, θ̂)` to draw from, while a completely held-out subject must fall back on the prior.

NoLimits.jl provides a two-step CV workflow:

1. **Build a split** with [`cross_validate`](@ref), which returns a [`CVSpec`](@ref) storing row indices into the original DataFrame (not copies of the data).
2. **Fit and evaluate** with [`fit_cv`](@ref), which trains the model on each fold's training set, predicts on the held-out test set, and aggregates per-observation log-likelihoods.

## Split Kinds

Two splitting strategies are available via the `kind` keyword:

| `kind` | Description |
|--------|-------------|
| `:id` | Whole individuals are assigned to folds. Test individuals are entirely absent from training - the unseen-individual prediction strategy applies to all of them. |
| `:observation` | Observations from each individual are distributed across folds using a floor/ceiling round-robin. Event rows (dosing, resets) are always included in both train and test, so the ODE can be integrated correctly on either subset. Models with a differential equation, a dynamic covariate, hidden Markov or observed-state Markov outcomes, or missing cells in a constant covariate keep the held-out rows in the training data with their outcomes missing. An outcome column that is also read as a covariate cannot be masked: its rows are deleted, and a model that needs them (Markov outcome, dynamic covariate, a first observation before `t0`) stops with an error. |

`:id`-wise CV measures generalization to new subjects; `:observation`-wise CV measures how well the model interpolates within a subject's time series given a subset of their observations.

## Random-Effects Prediction Modes

For models with random effects, two separate modes control prediction for seen and unseen test individuals:

**`seen_re_mode`** - individuals who appear in the training set:

- `:ebe` (default) - plug in the empirical Bayes estimate (EBE, MAP of the conditional posterior) obtained from the training fit. Fast and the standard approach in pharmacometrics.
- `:conditional` - draw `n_mc_samples` samples from the training conditional posterior `p(b | y_train, θ̂)` using the Laplace approximation (for `Laplace`, `FOCEI` and `GHQuadrature`; restricted to the support of bounded random effects such as `Gamma`, so a draw outside it is redrawn; `Laplace` and `FOCEI` draw `LogNormal` effects on the log scale) or MCMC sweeps (for `MCEM`/`SAEM`), then score each individual by its joint predictive marginal `log( (1/S) Σ_s Π_r p(y_r | b_s) )`, that is the sum of the individual's observation log-likelihoods within a draw followed by a `logsumexp` across draws. Predicted means are averaged arithmetically. Because the score is a per-individual quantity, `obs_scores` carries it on the individual's first row with `0.0` on the remaining rows, so sums and per-fold totals stay correct while single rows are no longer per-observation densities.

**`unseen_re_mode`** - individuals or random-effect levels absent from training (individuals with `kind=:id`, occasion levels also with observation folds):

- `:mean` (default) - set the random effect to the prior mean (zero for zero-mean priors), the value of `predict(re_mode = :population)`. This is the typical-individual prediction `p(y | b = E[b])`, not the marginal likelihood `∫ p(y | b) p(b) db`; use `:montecarlo` for the marginal.
- `:montecarlo` - draw `n_mc_samples` samples from the RE prior `p(b | θ̂)` and aggregate them the same way as `:conditional`, giving the per-individual joint predictive marginal log-likelihood. For an individual with a new random-effect level this log-likelihood is computed by importance sampling around the mode of the individual (standard error about 0.05), with its trained levels at their training modes, because draws from the prior alone miss the narrow posterior of an individual with many observations; the `n_mc_samples` draws then only give the predicted means and losses. The draws are still used, with a warning, for individuals that share a new level, for partly scored individuals, for simplex-valued random effects, and for individuals with a trained level when `seen_re_mode = :conditional`. With few draws such a score is too low on average, because it is the logarithm of a mean over the draws, so compare it with that of a larger `n_mc_samples`.

## Usage

### Step 1 - Build the Split

```julia
using NoLimits
using Random

cv = cross_validate(dm, 5; kind=:observation, rng=MersenneTwister(1))
```

### Step 2 - Fit and Evaluate

```julia
res_cv = fit_cv(cv, NoLimits.Laplace())
```

All keyword arguments accepted by [`fit_model`](@ref) are forwarded to the per-fold fits. CV-specific options are passed as additional keywords:

```julia
using SciMLBase: EnsembleSerial

res_cv = fit_cv(cv, NoLimits.Laplace();
    seen_re_mode   = :ebe,       # or :conditional
    unseen_re_mode = :mean,      # or :montecarlo
    n_mc_samples   = 100,        # draws used when either mode is MC-based
    store_results  = false,      # set true to keep per-fold FitResult objects
    loss           = nothing,    # optional (dist, y) -> scalar loss
    fold_serialization = EnsembleSerial(),  # or EnsembleThreads()
    rng            = Xoshiro(42),  # default: fixed seed, reproducible folds and refits
)
```

### Step 3 - Inspect Results

```julia
# Aggregate statistics
res_cv.mean_test_loglikelihood
res_cv.std_test_loglikelihood

# Per-observation scores (one row per held-out observation)
os = get_obs_scores(res_cv)
# Columns: :fold, :individual, :time, :outcome, :obs, :loglikelihood, :predicted_mean

# Per-fold breakdown
for fr in get_fold_results(res_cv)
    println("Fold $(fr.fold): LL = $(fr.test_loglikelihood), converged = $(fr.converged)")
end
```

`fit_cv` warns about folds whose training fit did not converge; their scores are included.

## Result Types

```@docs
CVSpec
CVFoldResult
CVResult
```

## Functions

```@docs
cross_validate
fit_cv
```

## Accessors

```@docs
get_fold_results
get_obs_scores
get_spec
get_mean_obs_loglikelihood
get_n_scored_obs
```

## Example: Fixed-Effects MLE

```julia
using NoLimits
using DataFrames
using Distributions
using Random

model = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.5, scale=:log)
    end
    @covariates begin
        t = Covariate()
    end
    @formulas begin
        y ~ Normal(a, σ)
    end
end

df = DataFrame(
    ID = repeat(1:6, inner=3),
    t  = repeat([0.0, 1.0, 2.0], 6),
    y  = 1.0 .+ 0.1 .* randn(18),
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

# 3-fold observation-wise CV
cv     = cross_validate(dm, 3; kind=:observation, rng=MersenneTwister(1))
res_cv = fit_cv(cv, NoLimits.MLE())

println("Mean test LL: ", res_cv.mean_test_loglikelihood)
println("Std  test LL: ", res_cv.std_test_loglikelihood)
```

## Example: Mixed-Effects Laplace with EBE Prediction

This example runs 3-fold observation-wise CV. Because all subjects appear in
every training fold, the EBE from the training fit is used for every test
individual.

```julia
using NoLimits
using DataFrames
using Distributions
using Random

model = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.5, scale=:log)
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, 1.0); column=:ID)
    end
    @covariates begin
        t = Covariate()
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end

df = DataFrame(
    ID = repeat(1:6, inner=3),
    t  = repeat([0.0, 1.0, 2.0], 6),
    y  = 1.0 .+ 0.1 .* randn(18),
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)

cv     = cross_validate(dm, 3; kind=:observation, rng=MersenneTwister(1))
res_cv = fit_cv(cv, NoLimits.Laplace();
    seen_re_mode = :ebe,
    rng          = MersenneTwister(2),
)

# Inspect per-observation predictive log-likelihoods
os = get_obs_scores(res_cv)
println(first(os, 5))
```

## Example: ID-Wise CV with Monte Carlo Marginalization for Unseen Subjects

When `kind=:id`, every held-out subject is absent from training. The default
plugs in the prior mean of the random effects for these subjects. To instead
marginalize over the random-effect prior (the 50 draws only give the predicted means and losses,
see above):

```julia
cv = cross_validate(dm, 3; kind=:id, rng=MersenneTwister(1))

res_cv = fit_cv(cv, NoLimits.Laplace();
    unseen_re_mode = :montecarlo,
    n_mc_samples   = 50,
    rng            = MersenneTwister(2),
)
```

Whether a random effect counts as seen is decided per grouping level. In this
model `η` is grouped by `:ID`, so under `kind=:id` no held-out level occurs in
training and `seen_re_mode` has no effect. It matters only for random effects
grouped by another column (for example a site) whose level also occurs in the
training folds.

## Example: Comparing Models with a User-Supplied Loss

A custom loss function (here, squared error) is applied to every held-out
observation and stored in the `:loss` column of `obs_scores`:

```julia
rmse_loss(dist, y) = (y - mean(dist))^2

cv = cross_validate(dm, 3; kind=:observation, rng=MersenneTwister(1))

res_cv = fit_cv(cv, NoLimits.Laplace();
    seen_re_mode = :ebe,
    loss         = rmse_loss,
)

os = get_obs_scores(res_cv)
println("RMSE: ", sqrt(mean(os.loss)))
```

## Notes on Computation Time

`fit_cv` runs one full `fit_model` call per fold. With three folds and SAEM, the
total computation is approximately three times the cost of a single fit. Use
`fold_serialization=EnsembleThreads()` to run folds concurrently if memory allows:

```julia
using SciMLBase: EnsembleThreads

res_cv = fit_cv(cv, NoLimits.SAEM();
    fold_serialization = EnsembleThreads(),
)
```

## Multistart in Every Fold

A [`Multistart`](multistart.md) goes first, as in `fit_model`. Every fold then runs its own multistart on its training data only and is scored with the best run, so the cost is folds times starts.

```julia
ms = NoLimits.Multistart(; dists = (; a = Normal(0.0, 2.0)), n_draws_used = 5)
res_cv = fit_cv(ms, cv, NoLimits.Laplace(); store_results = true)

get_multistart_results(get_fold_results(res_cv)[1].fit_result)  # all runs of fold 1
```

The starts are sampled with the `rng` of the `Multistart` and are the same in every fold and call. With `n_draws_requested > n_draws_used` every fold ranks them on its own training data, so the ones that are fitted can differ. `MCMC` and `penalty = :cv` are not available with a `Multistart`.

## Batch and Likelihood Weights

With `weights` or `likelihood_weights` the fold totals multiply each held-out individual's scores by `w_b v_i` (`weighted = false` gives unweighted totals). The per-row scores and the `:conditional` draws of seen individuals ignore `likelihood_weights`.

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [Saving & Loading](saving-and-loading.md) - the next method.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
