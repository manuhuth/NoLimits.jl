# Count Outcomes: Poisson & NegativeBinomial (MCEM)

Count outcomes - seizures, infections, adverse events - are non-negative integers whose variance grows with the mean, so a Normal likelihood can predict negative counts and biased errors. The Poisson and Negative Binomial distributions respect this structure. This tutorial fits and compares both as nonlinear mixed-effects models on the Thall and Vail (1990) epilepsy trial (59 patients, progabide vs placebo, four two-week periods). The two share the same predictor and random intercept and differ only in the outcome: Poisson fixes the variance to the mean, while Negative Binomial adds a dispersion parameter for overdispersion. The random effect enters through an exponential rate, so both are nonlinear in the random effects - a natural fit for Monte Carlo Expectation-Maximization (MCEM).

## Learning Goals

- Reshape the MASS `epil` dataset into NoLimits' long format with subject- and time-level covariates.
- Specify Poisson and Negative Binomial mixed-effects models with a log-link and random intercept.
- Fit both with MCEM.
- Diagnose with fit and observation-distribution plots, and quantify uncertainty with Wald intervals.
- Compare the two models by their marginal log-likelihoods.

## Step 1: Data Setup

We load the MASS `epil` dataset (one row per subject-period) and derive the analysis variables: a binary treatment indicator, log baseline count and age (to stabilize the predictor scale), a centered period, and a treatment-by-period interaction.

```julia
using NoLimits
using CairoMakie, AlgebraOfGraphics
using CSV
using DataFrames
using Distributions
using Downloads
using LinearAlgebra
using Random
using SciMLBase

include(joinpath(@__DIR__, "_data_loaders.jl"))

Random.seed!(2026)

function build_epilepsy_long_df(tbl::DataFrame)
    df = DataFrame(
        Subject=Int.(tbl.subject),
        Period=Int.(tbl.period),
        Trt=string.(tbl.trt),
        Base=Int.(tbl.base),
        Age=Int.(tbl.age),
        seizures=Int.(tbl.y),
    )

    sort!(df, [:Subject, :Period])
    df.trt_active = ifelse.(df.Trt .== "progabide", 1.0, 0.0)
    df.base_log = log1p.(float.(df.Base))
    df.age_log = log1p.(float.(df.Age))
    df.period_f = float.(df.Period)
    df.period_centered = df.period_f .- 1.0
    df.trt_period_centered = df.trt_active .* df.period_centered

    return df
end

epil_df = load_epil()
df = build_epilepsy_long_df(epil_df)
first(df, 10)
```

<!- injected:t5-dfhead ->
```text
10×12 DataFrame
 Row │ Subject  Period  Trt       Base   Age    seizures  trt_active  base_log  age_log  period_f  period_centered  trt_period_centered
     │ Int64    Int64   String15  Int64  Int64  Int64     Float64     Float64   Float64  Float64   Float64          Float64
─────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
   1 │       1       1  placebo      11     31         5         0.0   2.48491  3.46574       1.0              0.0                  0.0
   2 │       1       2  placebo      11     31         3         0.0   2.48491  3.46574       2.0              1.0                  0.0
   3 │       1       3  placebo      11     31         3         0.0   2.48491  3.46574       3.0              2.0                  0.0
   4 │       1       4  placebo      11     31         3         0.0   2.48491  3.46574       4.0              3.0                  0.0
   5 │       2       1  placebo      11     30         3         0.0   2.48491  3.43399       1.0              0.0                  0.0
   6 │       2       2  placebo      11     30         5         0.0   2.48491  3.43399       2.0              1.0                  0.0
   7 │       2       3  placebo      11     30         3         0.0   2.48491  3.43399       3.0              2.0                  0.0
   8 │       2       4  placebo      11     30         3         0.0   2.48491  3.43399       4.0              3.0                  0.0
   9 │       3       1  placebo       6     25         2         0.0   1.94591  3.2581        1.0              0.0                  0.0
  10 │       3       2  placebo       6     25         4         0.0   1.94591  3.2581        2.0              1.0                  0.0
```

## Step 2: Poisson Mixed-Effects Model

The Poisson model uses a log-linear predictor: the log seizure rate is a linear combination of covariates plus a subject random intercept `eta`, which captures unmeasured heterogeneity in baseline propensity. Because `eta` sits inside the exponential mapping to the rate `lambda`, the model is nonlinear in the random effects. The `@helpers` block defines `linpred` (covariate·coefficient dot product) and `safe_exp` (overflow-guarded exponential).

```julia
model_poisson = @Model begin
    @helpers begin
        safe_exp(x) = exp(clamp(x, -20.0, 20.0))
        linpred(x, β) = dot(
            [x.base_log, x.age_log, x.trt_active, x.period_centered, x.trt_period_centered],
            β,
        )
    end

    @covariates begin
        period_f = Covariate()
        x = CovariateVector([:base_log, :age_log, :trt_active, :period_centered, :trt_period_centered])
    end

    @fixedEffects begin
        beta0 = RealNumber(0.1, calculate_se=true)
        beta = RealVector([0.5, -0.1, -0.2, -0.05, -0.04], calculate_se=true)
        omega = RealNumber(0.5, scale=:log, calculate_se=true)
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, omega); column=:Subject)
    end

    @formulas begin
        log_rate = beta0 + linpred(x, beta) + eta
        lambda = safe_exp(log_rate)
        seizures ~ Poisson(lambda)
    end
end

NoLimits.summarize(model_poisson)
```

<!- injected:t5-modelp ->
```text
ModelSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  model type                          : non-ODE
  fixed-effect blocks                 : 3
  fixed-effect scalar values          : 7
  random effects                      : 1
  random-effect grouping columns      : 1
  covariates (declared)               : 2
  formulas (deterministic / outcomes) : 2 / 1
  requires DE accessors               : false

Structure blocks
  helpers              : true
  fixed effects        : true
  random effects       : true
  covariates           : true
  preDE                : false
  DifferentialEquation : false
  initialDE            : false

Covariate classes
  varying  : 2
  constant : 0
  dynamic  : 0

Fixed-effects declarations
  name   type        size  se  prior      scale       bounds                              details
  ------------------------------------------------------------------------------------------------------------
  beta0  RealNumber     1  yes  Priorless  identity    finite lower 0/1, finite upper 0/1  -
  beta   RealVector     5  yes  Priorless  identityx5  finite lower 0/5, finite upper 0/5  -
  omega  RealNumber     1  yes  Priorless  log         finite lower 1/1, finite upper 0/1  -

Random-effects declarations
  name  group    dist  
  -----------------------
  eta   Subject  Normal

Covariate declarations
  name      kind             columns                   constant_on           interpolation
  -------------------------------------------------------------------------------------------------
  period_f  Covariate        period_f                  -                     -
  x         CovariateVector  base_log, age_log, trt_active, period_centered, trt_period_centered  -                     -

Formulas
  deterministic names : log_rate, lambda
  outcome names       : seizures
  required DE states  : (none)
  required DE signals : (none)
  declared DE states  : (none)
  declared DE signals : (none)
Outcome distribution types
  seizures => Poisson

Helper functions
  names : safe_exp, linpred
```

### Build `DataModel` and Configure `MCEM`

The `DataModel` validates the data and groups observations by subject. MCEM's `sample_schedule` grows the E-step sample count across iterations (see [MCEM](../estimation/mcem.md)); the compact settings here keep runtime short - production runs would use more iterations and larger samples.

```julia
dm_poisson = DataModel(model_poisson, df; primary_id=:Subject, time_col=:period_f)

mcem_method = NoLimits.MCEM(;
    maxiters=4,
    sample_schedule=i -> min(20 + 10 * (i - 1), 60),
    optim_kwargs=(maxiters=80,),
    progress=false,
)

serialization = SciMLBase.EnsembleThreads()

NoLimits.summarize(dm_poisson)
```

<!- injected:t5-dmp ->
```text
DataModelSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  model type                 : non-ODE
  event-aware                : false
  individuals                : 59
  rows (total / obs / event) : 236 / 236 / 0
  fixed effects (top-level)  : 3
  outcomes                   : 1
  covariates (declared)      : 2
  random effects             : 1

Covariate classes
  varying  : 2
  constant : 0
  dynamic  : 0

Outcome distribution types
  seizures => Poisson

Random-effect distribution types
  eta => Normal

Individual design diagnostics
  individuals with one observation              : 0
  global observed time range                    : 1.0000 to 4.0000
  unique observed time points                   : 4
  duplicate (ID, time) observation rows         : 0
  monotonic-time violations (observation order) : 0

Observations per individual
  metric       n          mean            sd           min           q25        median           q75           max
  ----------------------------------------------------------------------------------------------------------------
  count       59        4.0000        0.0000        4.0000        4.0000        4.0000        4.0000        4.0000

Time span per individual
  metric       n          mean            sd           min           q25        median           q75           max
  ----------------------------------------------------------------------------------------------------------------
  span        59        3.0000        0.0000        3.0000        3.0000        3.0000        3.0000        3.0000

Median sampling interval per individual
  metric          n          mean            sd           min           q25        median           q75           max
  -------------------------------------------------------------------------------------------------------------------
  median_dt      59        1.0000        0.0000        1.0000        1.0000        1.0000        1.0000        1.0000

Outcome descriptive statistics (observation rows)
  Variable       n          mean            sd           min           q25        median           q75           max
  ------------------------------------------------------------------------------------------------------------------
  seizures     236        8.2627       12.3302        0.0000        2.7500        4.0000        9.0000      102.0000

Outcome coverage (observation rows)
  seizures : observed 236, missing 0, unit row

Declared covariates
  name      kind             columns
  -----------------------------------------------
  period_f  Covariate        period_f
  x         CovariateVector  base_log, age_log, trt_active, period_centered, trt_period_centered

Covariate descriptive statistics (observation rows; constant covariates per individual)
  Variable                    n          mean            sd           min           q25        median           q75           max
  -------------------------------------------------------------------------------------------------------------------------------
  period_f.period_f         236        2.5000        1.1180        1.0000        1.7500        2.5000        3.2500        4.0000
  x.base_log                236        3.2071        0.7117        1.9459        2.5649        3.1355        3.7377        5.0239
  x.age_log                 236        3.3561        0.2141        2.9444        3.1781        3.3673        3.4965        3.7612
  x.trt_active              236        0.5254        0.4994        0.0000        0.0000        1.0000        1.0000        1.0000
  x.period_centered         236        1.5000        1.1180        0.0000        0.7500        1.5000        2.2500        3.0000
  x.trt_period_centered     236        0.7881        1.1036        0.0000        0.0000        0.0000        2.0000        3.0000

Per-random-effect summary
  random effect  group    dist      levels  rows/level min        median           max
  ----------------------------------------------------------------------------------
  eta            Subject  Normal        59          4.0000        4.0000        4.0000
```

### Fit, Summarize, Plot, and UQ (Poisson)

Fitting runs the full MCEM loop; the summary shows the estimated parameters:

```julia
res_poisson = fit_model(
    dm_poisson,
    mcem_method;
    serialization=serialization,
    rng=Random.Xoshiro(21),
)

NoLimits.summarize(res_poisson)
```

<!- injected:t5-resp ->
```text
FitResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  method                                   : mcem
  inference                                : frequentist
  scale                                    : natural
  objective                                : -666.2616
  converged                                : false
  iterations                               : 4
  free parameters shown (reported / total) : 7 / 7

Parameter estimates
  parameter      Estimate
  -----------------------
  beta0            0.0241
  beta_1           0.5956
  beta_2          -0.0323
  beta_3          -0.2317
  beta_4          -0.0428
  beta_5          -0.0315
  omega            0.6402

Outcome data coverage
  outcome        n_obs   n_missing          unit
  ----------------------------------------------
  seizures         236           0           row
  TOTAL            236           0              

Empirical Bayes random effects summary (across RE levels)
  random effect       n          mean            sd           q25        median           q75
  ---------------------------------------------------------------------------
  eta                59        0.0398        0.5737       -0.2531       -0.0027        0.2490
```

Fitted values vs observed data for the first two subjects, plus the predicted distribution at selected points - especially informative for counts, where distribution shape matters, not just the mean.

```julia
p_fit_poisson = plot_fits(
    res_poisson;
    observable=:seizures,
    individuals_idx=[1, 2],
    ncols=2,
    shared_x_axis=true,
    shared_y_axis=true,
)

p_obs_poisson = plot_observation_distributions(
    res_poisson;
    observables=:seizures,
    individuals_idx=1,
    obs_rows=[1, 2],
)

p_fit_poisson
```

<!- injected:t5-pfitp ->
![Fitted Poisson seizure-rate trajectories for the first two subjects.](figures/t5/p_fit_poisson.png)

The observation-distribution plot shows the predicted probability mass at individual time points.

```julia
p_obs_poisson
```

<!- injected:t5-pobsp ->
![Predicted Poisson probability mass at the first two observations of the first subject.](figures/t5/p_obs_poisson.png)

Wald intervals use the log-likelihood curvature at the optimum to give standard errors and 95% CIs without extra fits (see [Wald UQ](../uncertainty-quantification/wald.md)).

```julia
uq_poisson = compute_uq(
    res_poisson;
    method=:wald,
    n_draws=100,
    level=0.95,
    rng=Random.Xoshiro(151),
)

NoLimits.summarize(uq_poisson)
```

<!- injected:t5-uqp ->
```text
UQResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  backend                                  : wald
  source_method                            : mcem
  inference                                : frequentist
  scale                                    : natural
  objective                                : -
  interval level                           : 0.9500
  free parameters shown (reported / total) : 7 / 7

Parameter uncertainty summary
  parameter      Estimate    Std. Error      CI Lower      CI Upper
  -----------------------------------------------------------------
  beta0            0.0241        1.7878       -3.4800        3.5282
  beta_1           0.5956        0.1896        0.2240        0.9671
  beta_2          -0.0323        0.4448       -0.9040        0.8395
  beta_3          -0.2317        0.1896       -0.6033        0.1399
  beta_4          -0.0428        0.0289       -0.0994        0.0138
  beta_5          -0.0315        0.0406       -0.1111        0.0481
  omega            0.6402        0.1088        0.4619        0.8872
```

Combine estimates and uncertainty into one table for reporting:

```julia
NoLimits.summarize(res_poisson, uq_poisson)
```

<!- injected:t5-resuqp ->
```text
UQResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  backend                                  : wald
  source_method                            : mcem
  inference                                : frequentist
  scale                                    : natural
  objective                                : -666.2616
  interval level                           : 0.9500
  free parameters shown (reported / total) : 7 / 7

Parameter uncertainty summary
  parameter      Estimate    Std. Error      CI Lower      CI Upper
  -----------------------------------------------------------------
  beta0            0.0241        1.7878       -3.4800        3.5282
  beta_1           0.5956        0.1896        0.2240        0.9671
  beta_2          -0.0323        0.4448       -0.9040        0.8395
  beta_3          -0.2317        0.1896       -0.6033        0.1399
  beta_4          -0.0428        0.0289       -0.0994        0.0138
  beta_5          -0.0315        0.0406       -0.1111        0.0481
  omega            0.6402        0.1088        0.4619        0.8872

Outcome data coverage
  outcome        n_obs   n_missing          unit
  ----------------------------------------------
  seizures         236           0           row
  TOTAL            236           0              

Empirical Bayes random effects summary (across RE levels)
  random effect       n          mean            sd           q25        median           q75
  ---------------------------------------------------------------------------
  eta                59        0.0398        0.5737       -0.2531       -0.0027        0.2490
```

Visualize the Wald sampling distributions of the parameters:

```julia
plot_uq_distributions(uq_poisson)
```

<!- injected:t5-puqp ->
![Wald approximate parameter distributions for the Poisson model.](figures/t5/p_uq_poisson.png)

## Step 3: Negative Binomial Mixed-Effects Model

The Poisson fixes the variance to the mean, but trial counts are often *overdispersed* - more variable than Poisson allows. The Negative Binomial adds a dispersion parameter `r`: large `r` recovers the Poisson, small `r` means strong overdispersion, so comparing the two reveals whether overdispersion matters.

The model keeps the Poisson predictor and random intercept, adding `log_r` (log scale for positivity) and the lines that convert `lambda` and `r` into the `(r, p)` form `Distributions.NegativeBinomial` expects.

```julia
model_nb = @Model begin
    @helpers begin
        safe_exp(x) = exp(clamp(x, -20.0, 20.0))
        linpred(x, β) = dot(
            [x.base_log, x.age_log, x.trt_active, x.period_centered, x.trt_period_centered],
            β,
        )
    end

    @covariates begin
        period_f = Covariate()
        x = CovariateVector([:base_log, :age_log, :trt_active, :period_centered, :trt_period_centered])
    end

    @fixedEffects begin
        beta0 = RealNumber(0.1, calculate_se=true)
        beta = RealVector([0.5, -0.1, -0.2, -0.05, -0.04], calculate_se=true)
        omega = RealNumber(0.5, scale=:log, calculate_se=true)
        log_r = RealNumber(log(5.0), calculate_se=true)
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, omega); column=:Subject)
    end

    @formulas begin
        log_rate = beta0 + linpred(x, beta) + eta
        lambda = safe_exp(log_rate)
        r = exp(log_r) + 1e-6
        p = clamp(r / (r + lambda), 1e-8, 1.0 - 1e-8)
        seizures ~ NegativeBinomial(r, p)
    end
end

NoLimits.summarize(model_nb)
```

<!- injected:t5-modelnb ->
```text
ModelSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  model type                          : non-ODE
  fixed-effect blocks                 : 4
  fixed-effect scalar values          : 8
  random effects                      : 1
  random-effect grouping columns      : 1
  covariates (declared)               : 2
  formulas (deterministic / outcomes) : 4 / 1
  requires DE accessors               : false

Structure blocks
  helpers              : true
  fixed effects        : true
  random effects       : true
  covariates           : true
  preDE                : false
  DifferentialEquation : false
  initialDE            : false

Covariate classes
  varying  : 2
  constant : 0
  dynamic  : 0

Fixed-effects declarations
  name   type        size  se  prior      scale       bounds                              details
  ------------------------------------------------------------------------------------------------------------
  beta0  RealNumber     1  yes  Priorless  identity    finite lower 0/1, finite upper 0/1  -
  beta   RealVector     5  yes  Priorless  identityx5  finite lower 0/5, finite upper 0/5  -
  omega  RealNumber     1  yes  Priorless  log         finite lower 1/1, finite upper 0/1  -
  log_r  RealNumber     1  yes  Priorless  identity    finite lower 0/1, finite upper 0/1  -

Random-effects declarations
  name  group    dist  
  -----------------------
  eta   Subject  Normal

Covariate declarations
  name      kind             columns                   constant_on           interpolation
  -------------------------------------------------------------------------------------------------
  period_f  Covariate        period_f                  -                     -
  x         CovariateVector  base_log, age_log, trt_active, period_centered, trt_period_centered  -                     -

Formulas
  deterministic names : log_rate, lambda, r, p
  outcome names       : seizures
  required DE states  : (none)
  required DE signals : (none)
  declared DE states  : (none)
  declared DE signals : (none)
Outcome distribution types
  seizures => NegativeBinomial

Helper functions
  names : safe_exp, linpred
```

### Build `DataModel`, Fit, Summarize, Plot, and UQ (Negative Binomial)

Same workflow as the Poisson, with identical MCEM settings - so differences reflect model adequacy, not tuning:

```julia
dm_nb = DataModel(model_nb, df; primary_id=:Subject, time_col=:period_f)

res_nb = fit_model(
    dm_nb,
    mcem_method;
    serialization=serialization,
    rng=Random.Xoshiro(22),
)

NoLimits.summarize(dm_nb)
NoLimits.summarize(res_nb)
```

<!- injected:t5-resnb ->
```text
FitResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  method                                   : mcem
  inference                                : frequentist
  scale                                    : natural
  objective                                : -631.5837
  converged                                : false
  iterations                               : 4
  free parameters shown (reported / total) : 8 / 8

Parameter estimates
  parameter      Estimate
  -----------------------
  beta0           -1.2161
  beta_1           0.8047
  beta_2           0.1475
  beta_3          -0.2758
  beta_4          -0.0449
  beta_5          -0.0159
  omega            0.5519
  log_r            2.0960

Outcome data coverage
  outcome        n_obs   n_missing          unit
  ----------------------------------------------
  seizures         236           0           row
  TOTAL            236           0              

Empirical Bayes random effects summary (across RE levels)
  random effect       n          mean            sd           q25        median           q75
  ---------------------------------------------------------------------------
  eta                59        0.0194        0.4579       -0.2093        0.0017        0.2307
```

The same diagnostics as before; comparing with the Poisson shows whether the Negative Binomial's wider intervals better capture the observed variability.

```julia
p_fit_nb = plot_fits(
    res_nb;
    observable=:seizures,
    individuals_idx=[1, 2],
    ncols=2,
    shared_x_axis=true,
    shared_y_axis=true,
)

p_obs_nb = plot_observation_distributions(
    res_nb;
    observables=:seizures,
    individuals_idx=1,
    obs_rows=[1, 2],
)

p_fit_nb
```

<!- injected:t5-pfitnb ->
![Fitted Negative Binomial seizure-rate trajectories for the first two subjects.](figures/t5/p_fit_nb.png)

Compare the predicted probability mass with the Poisson version - the Negative Binomial should give more weight to extreme counts.

```julia
p_obs_nb
```

<!- injected:t5-pobsnb ->
![Predicted Negative Binomial probability mass at the first two observations of the first subject.](figures/t5/p_obs_nb.png)

Wald uncertainty for the Negative Binomial, with standalone and combined tables:

```julia
uq_nb = compute_uq(
    res_nb;
    method=:wald,
    n_draws=100,
    level=0.95,
    rng=Random.Xoshiro(152),
)

NoLimits.summarize(uq_nb)
NoLimits.summarize(res_nb, uq_nb)
```

<!- injected:t5-resuqnb ->
```text
UQResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  backend                                  : wald
  source_method                            : mcem
  inference                                : frequentist
  scale                                    : natural
  objective                                : -631.5837
  interval level                           : 0.9500
  free parameters shown (reported / total) : 8 / 8

Parameter uncertainty summary
  parameter      Estimate    Std. Error      CI Lower      CI Upper
  -----------------------------------------------------------------
  beta0           -1.2161        1.4921       -4.1406        1.7084
  beta_1           0.8047        0.1310        0.5479        1.0614
  beta_2           0.1475        0.3958       -0.6283        0.9234
  beta_3          -0.2758        0.1910       -0.6502        0.0985
  beta_4          -0.0449        0.0455       -0.1341        0.0443
  beta_5          -0.0159        0.0650       -0.1433        0.1116
  omega            0.5519        0.0802        0.4169        0.7304
  log_r            2.0960        0.2408        1.6242        2.5679

Outcome data coverage
  outcome        n_obs   n_missing          unit
  ----------------------------------------------
  seizures         236           0           row
  TOTAL            236           0              

Empirical Bayes random effects summary (across RE levels)
  random effect       n          mean            sd           q25        median           q75
  ---------------------------------------------------------------------------
  eta                59        0.0194        0.4579       -0.2093        0.0017        0.2307
```

These distributions now include `log_r`, whose magnitude quantifies the overdispersion absent from the Poisson.

```julia
plot_uq_distributions(uq_nb)
```

<!- injected:t5-puqnb ->
![Wald approximate parameter distributions for the Negative Binomial model, including the dispersion parameter.](figures/t5/p_uq_nb.png)

## Step 4: Comparing Poisson and Negative Binomial by Marginal Likelihood

The objective reported by an MCEM fit is the final Monte Carlo estimate of the Q-function that MCEM maximizes, not a marginal log-likelihood, so the objectives of two fits are not comparable. `get_marginal_likelihood` integrates the random intercept out by adaptive Gauss-Hermite quadrature at the fitted parameters and gives the marginal log-likelihood of each model on the same data:

```julia
ll_poisson = get_marginal_likelihood(res_poisson)
ll_nb = get_marginal_likelihood(res_nb)

(
    poisson_loglik = ll_poisson,
    nb_loglik = ll_nb,
    difference = ll_nb - ll_poisson,
)
```

<!- injected:t5-obj ->
```text
(poisson_loglik = -675.3141408188691, nb_loglik = -628.8748057360543, difference = 46.43933508281475)
```

Both values are marginal log-likelihoods at the parameters returned by the short MCEM runs above (`maxiters = 4`, reported as not converged), so they are lower bounds for the maximized values. The Negative Binomial model has one free parameter more than the Poisson model (`log_r`), and its marginal log-likelihood is higher by about 46. The difference is far larger than the one log-likelihood unit that an additional parameter costs under AIC, which supports the overdispersed model; a formal comparison would first run both fits to convergence. The Poisson model is a limiting case of the Negative Binomial ($r \to \infty$) rather than a parameter restriction at an interior point, so the standard likelihood-ratio test with a $\chi^2_1$ reference distribution does not apply; cross-validation (see [Cross-Validation](../estimation/cv.md)) is an alternative check.

## Where to go next

- [Left-Censored Nonlinear Model (Laplace)](mixed-effects-left-censored-virload50-laplace.md) - the next tutorial.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
