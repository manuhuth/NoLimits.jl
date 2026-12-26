# Data Model Construction

The `DataModel` constructor binds a `@Model` specification to a tabular dataset, producing the per-individual data structures required by estimation, simulation, and plotting workflows.

At construction time, `DataModel` validates that the dataset schema is consistent with the model definition, splits rows by individual identifier, builds observation and covariate series, prepares random-effect group mappings, and - for ODE models with event columns - assembles event callback metadata.

## Constructor

```julia
using NoLimits

dm = DataModel(
    model,
    df;
    primary_id=:ID,
    time_col=:t,
)
```

The key constructor arguments are:

- `primary_id` (default `nothing`): the column that identifies individual trajectories (e.g., subject ID). See the inference note below.
- `time_col` (default `:TIME`): the column used for longitudinal time indexing.
- `evid_col` (default `nothing`): enables event-table parsing for ODE models (see below).
- `amt_col` (default `:AMT`), `rate_col` (default `:RATE`), `cmt_col` (default `:CMT`): event-related columns, used when `evid_col` is set.
- `ss_col`, `ii_col`, `addl_col` (default `nothing`): columns with the steady-state flag, the dosing interval and the number of additional doses, see [Steady State and Additional Doses](#Steady-State-and-Additional-Doses).
- `serialization` (default `EnsembleSerial()`): stored with the DataModel and used as the default ensemble of [`simulate_data_model`](@ref); DataModels rebuilt by cross-validation and prediction carry it over. It does not control estimation: `loglikelihood`, `fit_model` and the other evaluation functions take their own `serialization` keyword, which defaults to `EnsembleThreads()`. Pass `serialization = EnsembleSerial()` to those calls for single-threaded evaluation.
- `weights` (default `nothing`): a column of per-individual batch weights, see [Batch Weights](#Batch-Weights).
- `likelihood_weights` (default `nothing`): a column of per-individual conditional-likelihood weights that may differ within a batch, see [Conditional-Likelihood Weights](#Conditional-Likelihood-Weights).
- `re_correlation` (default `nothing`): known correlation (or relationship) matrix between the levels of scalar `Normal` random effects, see [Known Correlation Between Levels](#Known-Correlation-Between-Levels).

The examples below always pass these explicitly, but if you omit them the defaults above apply (so a dataset whose time column is named `TIME` and whose event columns are named `AMT`/`RATE`/`CMT` needs no overrides).

If `primary_id` is omitted, it is inferred automatically when the model uses exactly one random-effect grouping column. When multiple grouping columns are present, `primary_id` must be specified explicitly.

## Example: Non-ODE DataModel

This example builds a `DataModel` for a model without differential equations, featuring two random-effect grouping levels and a non-Gaussian observation distribution:

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2)
        sigma = RealNumber(0.4, scale=:log)
    end

    @covariates begin
        t = Covariate()
        z = Covariate()
    end

    @randomEffects begin
        eta_id = RandomEffect(TDist(6.0); column=:ID)
        eta_site = RandomEffect(Gamma(2.0, 1.0); column=:SITE)
    end

    @formulas begin
        mu = a + z + tanh(eta_id) + eta_site^2
        y ~ Laplace(mu, sigma)
    end
end

df = DataFrame(
    ID   = [1, 1, 2, 2],
    SITE = [:A, :A, :B, :B],
    t    = [0.0, 1.0, 0.0, 1.0],
    z    = [0.2, 0.3, -0.1, 0.0],
    y    = [0.5, 0.6, 0.1, 0.2],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)
```

## Example: ODE DataModel (No Events)

For models with differential equations but no dosing or reset events, the constructor requires only the standard arguments:

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @fixedEffects begin
        k = RealNumber(0.3)
        sigma = RealNumber(0.2, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(TDist(5.0); column=:ID)
    end

    @DifferentialEquation begin
        D(x1) ~ -k * x1 + eta^2
    end

    @initialDE begin
        x1 = 1.0
    end

    @formulas begin
        y ~ Normal(x1(t), sigma)
    end
end

df = DataFrame(
    ID = [1, 1, 1],
    t  = [0.0, 0.5, 1.0],
    y  = [1.0, 0.9, 0.8],
)

dm = DataModel(model, df; primary_id=:ID, time_col=:t)
```

## Example: ODE DataModel with Event Columns

For models where external inputs (e.g., doses, stimuli, or resets) modify the ODE state during integration, use the `evid_col` argument to activate event parsing. The supported event types are:

- `EVID = 0`: observation row (the default for ordinary measurement rows; the likelihood and the validation of varying covariates operate on these, see the validation rules below).
- `EVID = 1`: input event (instantaneous bolus if `RATE = 0`, or constant-rate infusion if `RATE ≠ 0`). An infusion lasts `AMT / RATE`, so `RATE` must have the sign of `AMT`: a negative `RATE` with a negative `AMT` is a constant-rate removal. `RATE ≠ 0` with `AMT = 0` is rejected.
- `EVID = 2`: reset event (sets the specified compartment to the `AMT` value). This differs from NONMEM, where `EVID = 2` is an "other-type" record without a state change and resets are `EVID = 3`/`4`; recode such rows before use. `EVID = 3`, `EVID = 4` and NONMEM's modelled rate or duration (`RATE = -1`/`-2`) are not supported. The NONMEM columns `ADDL`, `II` and `SS` are read with `addl_col`, `ii_col` and `ss_col`, see [Steady State and Additional Doses](#Steady-State-and-Additional-Doses).

```julia
using NoLimits
using DataFrames
using Distributions

model = @Model begin
    @fixedEffects begin
        ka = RealNumber(0.5)
        kel = RealNumber(0.2)
        sigma = RealNumber(0.3, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(TDist(6.0); column=:ID)
    end

    @DifferentialEquation begin
        D(depot) ~ -ka * depot
        D(center) ~ ka * depot - kel * center + eta^2
    end

    @initialDE begin
        depot = 0.0
        center = 0.0
    end

    @formulas begin
        y ~ LogNormal(center(t), sigma)
    end
end

df = DataFrame(
    ID   = [1, 1, 1, 1],
    t    = [0.0, 0.0, 1.0, 2.0],
    EVID = [1, 0, 0, 0],
    AMT  = [10.0, 0.0, 0.0, 0.0],
    RATE = [0.0, 0.0, 0.0, 0.0],
    CMT  = ["depot", "depot", "center", "center"],
    y    = [missing, 0.05, 2.1, 1.8],
)

dm = DataModel(
    model,
    df;
    primary_id=:ID,
    time_col=:t,
    evid_col=:EVID,
    amt_col=:AMT,
    rate_col=:RATE,
    cmt_col=:CMT,
)
```

The `CMT` column can contain either integer indices or state names (`String`/`Symbol`), but the format must be consistent within the DataFrame.

With vector-valued states (see [Vector-Valued States](model-building/differential-equation.md#Vector-Valued-States)) a compartment is one element of a state and must be given by name: a scalar state by its name (`"depot"`), an element of a vector state by `"x[k]"` (`"transit[1]"`). Integer `CMT` values are rejected for such models, because the position of a compartment in the flat state vector depends on the lengths of the vector states; names keep a dataset valid when a length changes. Naming a whole vector state (`"transit"`) is also an error, since it does not identify one compartment. Models with only scalar states accept integer `CMT` as before. Boluses (`RATE = 0`), infusions (`RATE ≠ 0`) and resets (`EVID = 2`) all use this addressing; `summarize(dm)` lists the compartment names.

### Event Timing Conventions

An observation recorded at the same time as a dose is always scored against the **pre-dose** state, regardless of the order of the rows in the DataFrame. This differs from NONMEM, where the record order decides. The convention is the right one for the common pre-dose trough sample; if a sample is drawn just after the dose, give it a slightly later time (for example `t = 1.0 + 1e-6`) so that it is scored against the post-dose state.

Each individual's integration starts at `min(t0, first row time)`: `t0` (by default `0.0`) lowers the start below the first row, while rows before `t0` move the start, and with it the initial conditions, down to the first row.

Events at the integration start (by default `t0 = 0.0`) are the exception: boluses and resets at `t0` are applied to the initial state before the solve, so an observation recorded at `t0` is scored against the post-dose state. To score a baseline sample before a dose at `t0`, record the dose at a slightly later time or pass an earlier `t0`.

A reset event (`EVID = 2`) recorded at the integration start time replaces the `@initialDE` value for that compartment rather than being added to it. Two resets of the same compartment at the same time with different values are rejected.

An infusion whose stop time (`t + AMT / RATE`) falls after the end of an individual's integration span is truncated at the end of the span, so less than `AMT` is delivered. `DataModel` warns when this happens.

### Steady State and Additional Doses

Repeated doses need no row of their own. Three more columns describe them on the row of one dose (`EVID = 1`):

- `addl_col`: number of further doses. `ADDL = n` repeats the dose at `t + II`, ..., `t + n * II`.
- `ss_col`: `SS = 1` sets the states to the steady state of this dose given every `II`, and then gives the dose. `SS = 0` means none, and so does `SS = 99` with `II = 0`.
- `ii_col`: the dosing interval `II`, needed by both.

The columns are read only when they are named. Without the keywords, event rows with `ADDL > 0`, or with `SS = 1` and `II > 0`, stop with an error. On observation rows the three columns are not used.

```julia
using NoLimits
using DataFrames
using Distributions
using Random

model = @Model begin
    @fixedEffects begin
        lcl = RealNumber(1.0)
        lv = RealNumber(3.0)
        omega = RealNumber(0.3, scale=:log)
        sigma = RealNumber(0.1, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, omega); column=:ID)
    end

    @DifferentialEquation begin
        D(central) ~ -exp(lcl + eta - lv) * central
    end

    @initialDE begin
        central = 0.0
    end

    @formulas begin
        c = central(t) / exp(lv)
        y ~ Normal(c, sigma * c)
    end
end

# steady state of 100 units every 12 h at t = 0, then two further doses at 12 h and 24 h
person(id) = DataFrame(
    ID   = id,
    t    = [0.0, 2.0, 11.0, 26.0, 40.0],
    EVID = [1, 0, 0, 0, 0],
    AMT  = [100.0, 0.0, 0.0, 0.0, 0.0],
    RATE = 0.0,
    CMT  = 1,
    SS   = [1, 0, 0, 0, 0],
    II   = [12.0, 0.0, 0.0, 0.0, 0.0],
    ADDL = [2, 0, 0, 0, 0],
    y    = [missing, 1.0, 1.0, 1.0, 1.0],
)
events = (; primary_id=:ID, time_col=:t, evid_col=:EVID, ss_col=:SS, ii_col=:II, addl_col=:ADDL)
dm = DataModel(model, reduce(vcat, [person(id) for id in 1:12]); events...)
dm = simulate_data_model(dm; rng=Xoshiro(1))
res = fit_model(dm, NoLimits.FOCEI())
```

A dose with `SS = 1` can be on any event row. From its time on, earlier doses no longer count: running infusions and pending `ADDL` doses end there. An observation at the same time as such a dose reads the state before it, as for every dose after the start.

The steady state is computed at the current parameters in every evaluation, with its derivatives. All estimators accept it. Its limits:

- `SS = 2` is not supported, an infusion must not be longer than `II`, and an individual can have only one dose with `SS = 1` at a time.
- The equations must not depend on `t`, also not through a switch such as `t > T1` or a dynamic covariate `w(t)`.
- If repeated doses do not settle, the likelihood is `-Inf`, and simulation and plots stop with an error. This also happens when an amount never leaves the system, such as a total that is conserved. A state that no equation reads, such as an area under the curve, has no steady state and keeps its value.
- Models with `SS` are always solved numerically. Enzyme is not supported.
- An additional dose whose time equals that of a data row up to rounding is given at the time of the row.

## Dynamic Covariates and Interpolation

`DynamicCovariate` and `DynamicCovariateVector` default to `LinearInterpolation`. To name an interpolation type explicitly, the `DataInterpolations` package must be loaded in the user environment:

```julia
using DataInterpolations
```

`DataModel` requires that time values are sorted within each individual and enforces minimum observation counts per interpolation type:

| Interpolation | Minimum observations per individual |
| --- | --- |
| `ConstantInterpolation` | 1 |
| `SmoothedConstantInterpolation` | 2 |
| `LinearInterpolation` | 2 |
| `LagrangeInterpolation` | 2 |
| `AkimaInterpolation` | 2 |
| `QuadraticInterpolation` | 3 |
| `QuadraticSpline` | 3 |
| `CubicSpline` | 3 |

Rows of one individual may share a time, for example a dose row and an observation row. The polynomial and spline types (`LagrangeInterpolation`, `AkimaInterpolation`, `QuadraticInterpolation`, `QuadraticSpline`, `CubicSpline`) are built on the distinct times, so rows at one time must have the same covariate value, and their minimum counts above refer to distinct times. The constant and linear types use every row as a node, so two different values at one time give a jump at that time. A row that repeats the time and the value of the row before changes nothing.

## Coarsed Observed-State Markov Outcomes

For outcomes modeled with `DiscreteTimeObservedStatesMarkovModel` or
`ContinuousTimeObservedStatesMarkovModel`, coarsed/set-valued observations must be
declared explicitly in the model using `coarsed(...)`.

`DataModel` enforces a strict model-data contract:

- If the model uses `coarsed(...)`, all non-missing entries of the corresponding
  observation column must be `AbstractVector`s.
- If the model does not use `coarsed(...)`, non-missing entries must be scalar labels
  (not vectors).

This prevents accidental interpretation changes from mixed scalar/vector encodings and
ensures coarsed-state likelihoods are used only when explicitly requested.

## Validation Rules

`DataModel` validates the model and data at construction time to catch specification and data inconsistencies early. The checks include:

- **Schema validation**: `primary_id`, `time_col`, and outcome columns referenced in `@formulas` must exist in the DataFrame. Neither `primary_id` nor `time_col` may contain missing values.
- **Time column declaration**: `time_col` must be declared in `@covariates` as `Covariate()` or `DynamicCovariate()`.
- **Event columns**: when `evid_col` is set, event columns (`AMT`, `RATE`, `CMT`) are required and validated for completeness on event rows.
- **Missing values**: outcome columns may be `missing` on observation rows (`EVID == 0`); that row is skipped for that outcome only, so a multi-outcome model uses whichever outcomes are observed.
- **Covariate values**: every declared covariate is checked, whether or not `@formulas` uses it. Non-finite values (`NaN`, `Inf`) are rejected wherever a value is checked.
    - Varying covariates (`Covariate`, `CovariateVector`) must be non-missing and finite on observation rows; with `evid_col`, their cells on event rows (`EVID != 0`) are not checked or used.
    - Constant covariates (`ConstantCovariate`, `ConstantCovariateVector`) may be `missing` on some rows of an individual, for example on dose records. The value is taken from the individual's non-missing rows, which must agree (see below); each individual needs at least one non-missing value in every column. Non-missing values must be finite on all rows.
    - Dynamic covariates (`DynamicCovariate`, `DynamicCovariateVector`) must be non-missing and finite on all rows, event rows included, because they are interpolated over the whole time span.
- **Coarsed observed-state Markov outcomes**: for observed-state Markov outcome distributions, vector-valued observations require `coarsed(...)`; conversely, `coarsed(...)` requires vector-valued non-missing observations.
- **Grouping consistency**: random-effect grouping columns cannot contain missing values. For ODE models, grouping columns other than `primary_id` must remain constant within each `primary_id`. For non-ODE models, including discrete-time and continuous-time HMM outcomes, non-`primary_id` grouping columns may vary within an individual; in that case, the random effect is selected row by row from the observed grouping value.
- **Numeric random-effect grouping levels**: if any random-effect grouping column uses numeric levels, `DataModel` emits an informational `@info` message (not an error). Numbers cannot be `NamedTuple` keys, so fix such levels with `constants_re` passed as a `Dict`, for example `constants_re = (; η = Dict(1 => 0.0, 2 => 0.1))`.
- **Constant covariate consistency**: constant covariates must be constant over their non-missing rows within `primary_id` and within all declared `constant_on` groups. Every `constant_on` column must exist in the DataFrame.
- **Random-effect covariate dependencies**: random-effect distributions that use covariates require those covariates to be `ConstantCovariate` or `ConstantCovariateVector`.
- **Formula time offsets**: formula times that `DataModel` can compute from the data (literal offsets such as `x1(t - 0.5)`, and expressions of `t`, numbers and covariates such as `x1(t + dt)`) are checked per outcome, on the observation rows where that outcome is observed. A time before the start of the integration (`min(t0, first record time)`, or the first record time with `t0 = nothing`) is rejected; a later time extends the integration window. On rows where the outcome is missing, the likelihood clamps such times into the integration window (such rows are not scored); plotting, prediction and simulation solve up to them instead, except before the start and when `@DifferentialEquation` uses a dynamic covariate, where the time stays clamped. Times that depend on parameters (e.g., `x1(t - τ)`) are checked when the formulas are evaluated, by the same rule: on a row where an outcome that uses the time is observed, a time outside the integration window raises a `DomainError` on the numerical ODE path (before the start also on the closed-form path), which estimation scores as `-Inf`; on a row where all these outcomes are missing, the time is clamped into the window (a time that no outcome uses is always checked). Sequential outcomes (hidden Markov and observed-state Markov models) count as observed on every row. Plotting, prediction and simulation (`plot_fits`, `plot_vpc`, `predict`, `simulate_data`) instead solve up to the end such a time needs at the given parameters, also for models with `crossing_time` or `crossing_rootval` nodes, whose values keep the horizon of the integration window; before the start the time stays clamped on rows with a missing outcome, and on the dense time grid of `plot_fits` a time before the start reads the initial state. Non-constant offsets require `saveat_mode = :dense`; `:auto` resolves to `:dense` for them. Shifted calls of a dynamic covariate in `@formulas` (`w(t - 1.0)`, literal offsets outside `?:`, `if`, `&&` and `||` branches) are checked against the covariate support per outcome on the rows where that outcome is observed, and clamped into the support on the other rows, also in prediction and simulation.
- **Batch and likelihood weights**: a `weights` column must be numeric, finite, nonnegative, constant within each individual, contain a positive value, and be equal within each batch of individuals that share random-effect levels. A `likelihood_weights` column has the same requirements except the equality within a batch.
- **PreDE random-effect constraint**: random effects used in `@preDifferentialEquation` must be constant within each `primary_id` group. Grouping by `primary_id` or by a coarser level (e.g. a site column that never changes within an individual) is allowed. A grouping column that varies within an individual is rejected.

## Batch Weights

`DataModel(model, df; weights = :w)` attaches a weight `w_i` to each individual. Every estimator then maximizes the weighted objective

```math
\sum_b w_b \, \ln p(y_b \mid \theta),
```

where `b` runs over the batches of individuals that share random-effect levels (for independent individuals a batch is one individual). The column must be constant within each individual, finite and nonnegative, with at least one positive value, and equal for all individuals in a batch. Weights are not normalized. An integer weight `k` gives the same objective, and therefore the same estimates, as `k` copies of the individual. The sandwich covariance of `compute_uq` (see below) does not share this property: a batch of weight `k` enters its meat once with factor `k²`, whereas `k` copies enter it `k` times with factor 1. If all weights equal `k`, the sandwich standard errors equal those of the unweighted fit (`vcov = :sandwich`) and are larger by the factor `sqrt(k)` than those of a fit to `k` copies of the data. A weight that counts identical individuals therefore gives the right estimates but standard errors that are too large; enter these individuals one by one when you need standard errors. In the same way, the sandwich counts individuals that were simulated from a published model and weighted down (`k < 1`) as fully observed ones, and the standard errors are too small. `get_weights(dm)` returns the per-individual weights, or `nothing` without a weight column.

How the methods use the weights:

- `Laplace`, `FOCEI`, `GHQuadrature`, `MLE`, `MAP`, `Pooled`: each batch contribution to the marginal (or conditional) log-likelihood is multiplied by its weight, including the log-determinant terms. The empirical Bayes modes are unaffected, since the weight of a batch does not change its optimum.
- `VEM`: the ELBO term of each batch is multiplied by its weight, as is its marginal log-likelihood term in the refinement step and in the reported objective. The fitted variational distributions are unaffected, since the weight of a batch does not change its optimum.
- `MCMC`, `VI`: each individual's conditional log-likelihood is multiplied by its weight, inside the sampled posterior; the priors on fixed and random effects are not weighted. The random-effect density is therefore not multiplied, whereas all other estimators multiply the whole log marginal likelihood of each batch.
- `SAEM`, `MCEM`: the E-step samples from the unweighted conditional distributions. The M-step objective weights each batch, and the closed-form updates use weighted sufficient statistics divided by the summed weights. User-supplied `suffstats` functions receive the `DataModel` and must apply `get_weights(dm)` themselves.
- `get_loglikelihood` and the marginal likelihood accessors return the weighted value. `complete_data_loglikelihood` and `complete_data_loglikelihood_per_individual` multiply each individual's term, including the random-effect prior it carries, by its weight; the batch-level method-developer functions (`complete_data_loglikelihood(dm, batch, θ, b)`) stay unweighted.
- `Multistart(; screening = :ebe)` weights the Laplace term of each batch in the screening score.
- An individual (or batch) of weight 0 is skipped before it is evaluated, so it is equivalent to removing it even when its log-likelihood is not finite.
- `compute_uq(res; method = :wald)` uses the sandwich covariance `H^{-1} B H^{-1}` with `B = \sum_b w_b^2 g_b g_b^T` when the data model is weighted (`vcov = :auto` selects it). The inverse Hessian of a weighted objective is not a covariance estimate, so `vcov = :hessian` and `method = :profile` (whose likelihood-ratio cutoff relies on it) throw an `ArgumentError`. The valid options for a weighted data model are `method = :wald` with `vcov = :sandwich` or `:auto`, `method = :mcmc_refit`, and `method = :chain` for `MCMC`/`VI`/`BayesVEM` fits.
- `fit_cv` adds a `:weight` column to `get_obs_scores` and weights each held-out individual's scores by its weight in the fold totals; `mean_obs_loglikelihood` divides the weighted sum by the summed weights of the scored observations. The per-row `:loglikelihood` values stay unweighted. Pass `weighted = false` for unweighted totals. The training fits are weighted either way.

## Conditional-Likelihood Weights

`weights` multiplies the log marginal likelihood of a batch and therefore has to be equal for all individuals that share a random-effect level. `DataModel(model, df; likelihood_weights = :v)` attaches a weight `v_i` to the conditional likelihood of each individual instead, and `v_i` may differ within a batch. The objective of the marginal-likelihood methods is

```math
\sum_b w_b \, \ln \int \prod_{i \in b} p(y_i \mid \eta, \theta)^{v_i} \, p(\eta \mid \theta) \, d\eta,
```

with `w_b = 1` when no `weights` column is given. Each individual's conditional likelihood is raised to the power `v_i` inside the integral; the random-effect density and the priors are not weighted. An integer weight `k` gives the same objective as `k` copies of the individual that share its random-effect levels (all grouping columns except `primary_id`), and `v_i = 0` removes the individual's observations while its random-effect levels stay in the model. The column must be constant within each individual, finite and nonnegative, with at least one positive value. `get_likelihood_weights(dm)` returns the per-individual weights, or `nothing`. The two keywords can be combined.

How the methods use `likelihood_weights`:

- `Laplace` (every curvature), `FOCEI`/`FOCE`, `GHQuadrature`, `MLE`, `MAP`, `Pooled`, `VEM`, `VI`: the objective above. The empirical Bayes modes, the inner curvature and the variational distributions are those of the weighted integrand, so they change with `v_i`. `FOCEI` scales the expected information and the score of each observation by its individual's `v_i`.
- `SAEM`, `MCEM`: the E-step samples (and the importance weights of `MCEM_IS`) target the unweighted conditional distribution `p(η | y, θ)`. The weights enter only the M-step: the Q-function is `Σ_b w_b E[Σ_{i∈b} v_i ln p(y_i | η, θ) + ln p(η | θ)]` and the closed-form outcome statistics are scaled by `w_b v_i` (for example `σ² = Σ v_i SS_i / Σ v_i n_i`), while the random-effect statistics carry only `w_b`. This is a weighted complete-data EM, an estimating equation that differs from the maximizer of the objective above. If the weights differ within a level of a second grouping column, as in `a + η_id + η_site` with different weights in one site, the mean `a` and the SD of `η_site` can run away and the fit does not converge; write the mean into the distribution instead, `η_id = RandomEffect(Normal(a, ω); column = :ID)`, or use a method above. User-supplied `suffstats`, `q_from_stats` and `mstep_closed_form` are rejected with `likelihood_weights`. The final empirical Bayes modes (`get_random_effects`) are the modes of the unweighted conditional posterior at `θ̂`, and `get_loglikelihood` evaluates `Σ_i w_i v_i ln p(y_i | η̂, θ̂)` at these modes.
- `MCMC` and `compute_uq(...; method = :mcmc_refit)`: not supported, an `ArgumentError` is thrown.
- `Multistart` ranks `Laplace`, `FOCEI`, `SAEM`, `MCEM` and `VEM` runs by the objective above, computed by importance sampling; the modes stored with each run stay those of the unweighted posterior.
- `get_loglikelihood`, `complete_data_loglikelihood` and the method-developer functions (`conditional_loglikelihood`, `laplace_marginal`, ...) return values with `v_i` applied, so the reported log-likelihood is a weighted pseudo log-likelihood `Σ_i w_i v_i ln p(y_i | η̂, θ̂)` for the conditional methods. `sample_random_effect_draws` and `mcem_e_step` draw from the unweighted conditional distribution, as the SAEM/MCEM E-step does.
- Post-fit draws of the random effects (`sample_random_effects`, the `:conditional` mode of `fit_cv`) ignore `likelihood_weights` for every method. For `Laplace`, `FOCEI` and `GHQuadrature` they come from the Laplace approximation of the unweighted conditional posterior at `θ̂` (its mode is recomputed); for `VEM` the same Laplace approximation is used, since the fitted `q` approximates the weighted integrand; `SAEM`/`MCEM` use their unweighted E-step sampler.
- `compute_uq(res; method = :wald)` defaults to the sandwich covariance, as for `weights`, with batch scores `g_b` of the `v_i`-weighted batch log-likelihood. `vcov = :hessian` and `method = :profile` throw an `ArgumentError`, so with `likelihood_weights` the sandwich Wald covariance is the only UQ backend.
- `fit_cv` weights each held-out individual's scores by `w_b v_i` in the fold totals (`weighted = true`); the per-row scores stay unweighted.
- Simulation (`simulate_data`, VPCs, predictive draws) ignores `likelihood_weights`: for given `θ` and `η` the simulated data are the same with and without the column.

## Known Correlation Between Levels

The levels of a random effect are independent by default. For related animals, genotypes or neighbouring locations, `re_correlation` gives the known correlation (or relationship) matrix `K` between them: the effects `a` of all levels then have the joint covariance `σ_a^2 K`. The matrix is data, so it is passed to `DataModel` and not written in the model.

```julia
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra
using Random

model = @Model begin
    @fixedEffects begin
        mu = RealNumber(1.0)
        sigma_a = RealNumber(0.5, scale=:log)
        sigma = RealNumber(0.5, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        a = RandomEffect(Normal(0.0, sigma_a); column=:LINE)
    end

    @formulas begin
        y ~ Normal(mu + a, sigma)
    end
end

lines = ["line$i" for i in 1:20]
K = [0.7^abs(i - j) for i in 1:20, j in 1:20]     # row i belongs to lines[i]
rng = Xoshiro(1)
a = 0.8 .* (cholesky(Symmetric(K)).L * randn(rng, 20))
df = DataFrame(LINE=repeat(lines; inner=4), t=repeat(1.0:4.0, 20))
df.y = 2.0 .+ repeat(a; inner=4) .+ 0.3 .* randn(rng, 80)

dm = DataModel(model, df; primary_id=:LINE, time_col=:t, re_correlation=(; a=(lines, K)))
res = fit_model(dm, NoLimits.Laplace())
```

The entry of an effect is `(levels, K)`. `K` must be symmetric and positive definite, and `levels` must contain every level that occurs in the data, with the same type of number or string. It may contain more levels and may have its own order. Levels with identical rows of `K`, such as clones, must share one level.

- **Estimators**: `Laplace`, `FOCEI`, `Pooled` and `PooledMap`. The others need independent levels and stop with an error. The pooled methods set the effects to their mean, so the correlation does not enter there.
- **Uncertainty**: `compute_uq` with `method = :wald` and the Hessian, or for `Laplace` with `method = :profile`. All individuals form one batch, so there is no sandwich covariance.
- **Not supported**: `simulate_data`, `plot_vpc`, `fit_cv`, `sample_random_effects`, `compute_shrinkage`, `get_marginal_likelihood`, `identifiability_report`, plots of the random-effect distributions, `constants_re` for the correlated effect, and `predict` with a `re_mode` other than `:population`. They stop with an error.
- If the levels do not follow `K` exactly, add a second, independent effect on the same column.
- The correlated effect must be a scalar `Normal`. Other effects of the model can be of any type without a bounded support or a kink, so mixtures, `Gamma` or `Distributions.Laplace` effects cannot stand beside it.

## DataModel Summary

Use `NoLimits.summarize(dm)` for a compact structural overview:

```julia
dm_summary = NoLimits.summarize(dm)
dm_summary
```

## Accessors

After construction, several accessor functions are available for diagnostics, custom tooling, and low-level inspection:

```julia
individuals = get_individuals(dm)
ind1 = get_individual(dm, 1)
batches = get_batches(dm)
batch_ids = get_batch_ids(dm)
row_groups = get_row_groups(dm)
re_info = get_re_group_info(dm)
re_idx_obs = get_re_indices(dm, 1)               # observation rows
re_idx_all = get_re_indices(dm, 1; obs_only=false)
```

When a grouping column varies within an individual in a supported non-ODE model, `get_re_indices` returns the row-level random-effect level ids in observation-row order (or all-row order when `obs_only=false`).

## Where to go next

- [Choosing a method](estimation/index.md#Choosing-a-Method) - fitting the DataModel you just built.
- [Coming from NONMEM / Monolix / nlmixr2](coming-from-nonmem.md) - event-table conventions in familiar terms.
- [Plotting](plotting/index.md) - inspecting the data before you fit it.
