# Left-Censored Nonlinear Model (Laplace)

In many biomedical assays, measurements below the lower limit of quantification (LLOQ) are *left-censored*: the value is known only to lie below a threshold. HIV viral load is the canonical case - assays report "undetectable" below ~50 copies/mL (≈1.7 on the log10 scale), and 30 to 40% of measurements can be censored in well-treated patients. Dropping these rows or substituting the limit biases estimates; the principled fix is a *censored likelihood*, where uncensored points contribute their density and censored points the cumulative probability of falling below the limit. This tutorial fits a bi-exponential decay model (fast then slow viral decline) to the `virload50` dataset (50 patients), with a random effect on the log amplitude of the fast phase that enters the mean nonlinearly, using `censored(...)` from `Distributions.jl` and the Laplace approximation.

If your outcome is a discrete observed-state Markov model with ambiguous/set-valued state
labels, use `coarsed(...)` instead of `censored(...)`. See the formulas documentation:
[`Example: Coarsed Observed-State Markov Model`](../model-building/formulas.md#Example:-Coarsed-Observed-State-Markov-Model).

## Learning Goals

- Flag left-censored observations and pin them at the detection limit.
- Specify a log-scale random effect driving a bi-exponential mean.
- Encode left-censoring with `censored(Normal(mu, sigma), lower=1.7, upper=Inf)`.
- Estimate with Laplace, and diagnose with fits, observation distributions, and Wald intervals.

## Step 1: Data Setup

The `virload50` dataset has four columns: `ID`, `Time`, log10 viral load `Log_VL`, and a censoring flag `cens` (1 at or below the detection limit of 1.7). We enforce types and sort by subject and time; the printed summary reports the dataset size and the censored fraction.

```julia
using NoLimits
using CairoMakie, AlgebraOfGraphics
using CSV
using DataFrames
using Distributions
using Downloads
using Random
using SciMLBase

include(joinpath(@__DIR__, "_data_loaders.jl"))

Random.seed!(2026)

df = load_virload50()
select!(df, [:ID, :Time, :Log_VL, :cens])
df.ID = string.(df.ID)
df.Time = Float64.(df.Time)
df.Log_VL = Float64.(df.Log_VL)
df.cens = Int.(df.cens)
sort!(df, [:ID, :Time])

(
    n_rows = nrow(df),
    n_subjects = length(unique(df.ID)),
    n_censored = count(==(1), df.cens),
)
```

<!- injected:t6-data ->
```text
(n_rows = 300, n_subjects = 50, n_censored = 131)
```

## Step 2: Define the Nonlinear Left-Censored Mixed-Effects Model

The bi-exponential decay captures two phases of viral dynamics - rapid initial clearance, then slower decline. For subject $i$ at time $t$:

```math
V_i(t) = A_i e^{-k_1 t} + B e^{-k_2 t},
\qquad \mu_{it} = \log_{10}(V_i(t)).
```

Only the amplitude of the fast phase varies between subjects: $\log A_i$ is `Normal` with mean `beta_A` and standard deviation `omega_A`, and $A_i = \exp(\log A_i)$. The amplitude $B$ and the rates $k_1$ and $k_2$ are fixed effects, written as $B = \exp(\beta_B)$, $k_1 = \exp(\beta_{k1})$ and $k_2 = \exp(\beta_{k2})$; the exponentials keep amplitudes and rates positive.

`censored(Normal(mu, sigma), lower=1.7, upper=Inf)` does the rest: above 1.7 an observation contributes the Normal density, and at the pinned value 1.7 it contributes the cumulative probability $\Phi\bigl((1.7 - \mu) / \sigma\bigr)$ that the true value lies below the limit. This is statistically exact, unlike imputation or deletion (see [formulas](../model-building/formulas.md)).

```julia
model = @Model begin
    @covariates begin
        Time = Covariate()
    end

    @fixedEffects begin
        beta_A = RealNumber(9.9, calculate_se=true)
        beta_B = RealNumber(5.0, calculate_se=true)
        beta_k1 = RealNumber(-1.9, calculate_se=true)
        beta_k2 = RealNumber(-5.3, calculate_se=true)

        omega_A = RealNumber(0.40, scale=:log, calculate_se=true)

        sigma = RealNumber(0.25, scale=:log, calculate_se=true)
    end

    @randomEffects begin
        logA_i = RandomEffect(Normal(beta_A, omega_A); column=:ID)
    end

    @formulas begin
        V_i = exp(logA_i) * exp(-exp(beta_k1) * Time) + exp(beta_B) * exp(-exp(beta_k2) * Time)
        mu = log10(V_i)

        Log_VL ~ censored(Normal(mu, sigma), lower=1.7, upper=Inf)
    end
end

NoLimits.summarize(model)
```

<!- injected:t6-model ->
```text
ModelSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  model type                          : non-ODE
  fixed-effect blocks                 : 6
  fixed-effect scalar values          : 6
  random effects                      : 1
  random-effect grouping columns      : 1
  covariates (declared)               : 1
  formulas (deterministic / outcomes) : 2 / 1
  requires DE accessors               : false

Structure blocks
  helpers              : false
  fixed effects        : true
  random effects       : true
  covariates           : true
  preDE                : false
  DifferentialEquation : false
  initialDE            : false

Covariate classes
  varying  : 1
  constant : 0
  dynamic  : 0

Fixed-effects declarations
  name     type        size  se  prior      scale     bounds                              details
  ------------------------------------------------------------------------------------------------------------
  beta_A   RealNumber     1  yes  Priorless  identity  finite lower 0/1, finite upper 0/1  -
  beta_B   RealNumber     1  yes  Priorless  identity  finite lower 0/1, finite upper 0/1  -
  beta_k1  RealNumber     1  yes  Priorless  identity  finite lower 0/1, finite upper 0/1  -
  beta_k2  RealNumber     1  yes  Priorless  identity  finite lower 0/1, finite upper 0/1  -
  omega_A  RealNumber     1  yes  Priorless  log       finite lower 1/1, finite upper 0/1  -
  sigma    RealNumber     1  yes  Priorless  log       finite lower 1/1, finite upper 0/1  -

Random-effects declarations
  name    group  dist  
  -----------------------
  logA_i  ID     Normal

Covariate declarations
  name  kind       columns                   constant_on           interpolation
  ---------------------------------------------------------------------------------------
  Time  Covariate  Time                      -                     -

Formulas
  deterministic names : V_i, mu
  outcome names       : Log_VL
  required DE states  : (none)
  required DE signals : (none)
  declared DE states  : (none)
  declared DE signals : (none)
Outcome distribution types
  Log_VL => censored

Helper functions
  names : (none)
```

## Step 3: Build `DataModel` and Configure `Laplace`

After building the `DataModel`, we configure Laplace, which integrates out the random effects with a second-order expansion around each subject's empirical-Bayes mode (see [Laplace](../estimation/laplace.md)). `optim_kwargs` is passed to the outer fixed-effects optimization; the per-subject random-effects modes are found by the default inner optimizer `NewtonInner`. Multistart is off here for speed.

```julia
dm = DataModel(model, df; primary_id=:ID, time_col=:Time)

laplace_method = NoLimits.Laplace(;
    optim_kwargs=(maxiters=400,),
    multistart_n=0,
    multistart_k=0,
)

serialization = SciMLBase.EnsembleThreads()

NoLimits.summarize(dm)
```

<!- injected:t6-dm ->
```text
DataModelSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  model type                 : non-ODE
  event-aware                : false
  individuals                : 50
  rows (total / obs / event) : 300 / 300 / 0
  fixed effects (top-level)  : 6
  outcomes                   : 1
  covariates (declared)      : 1
  random effects             : 1

Covariate classes
  varying  : 1
  constant : 0
  dynamic  : 0

Outcome distribution types
  Log_VL => censored

Random-effect distribution types
  logA_i => Normal

Individual design diagnostics
  individuals with one observation              : 0
  global observed time range                    : 0.0000 to 168.0000
  unique observed time points                   : 6
  duplicate (ID, time) observation rows         : 0
  monotonic-time violations (observation order) : 0

Observations per individual
  metric       n          mean            sd           min           q25        median           q75           max
  ----------------------------------------------------------------------------------------------------------------
  count       50        6.0000        0.0000        6.0000        6.0000        6.0000        6.0000        6.0000

Time span per individual
  metric       n          mean            sd           min           q25        median           q75           max
  ----------------------------------------------------------------------------------------------------------------
  span        50      168.0000        0.0000      168.0000      168.0000      168.0000      168.0000      168.0000

Median sampling interval per individual
  metric          n          mean            sd           min           q25        median           q75           max
  -------------------------------------------------------------------------------------------------------------------
  median_dt      50       28.0000        0.0000       28.0000       28.0000       28.0000       28.0000       28.0000

Outcome descriptive statistics (observation rows)
  Variable       n          mean            sd           min           q25        median           q75           max
  ------------------------------------------------------------------------------------------------------------------
  Log_VL       300        2.3780        1.0243        1.7000        1.7000        1.8850        2.6525        6.2800

Outcome coverage (observation rows)
  Log_VL : observed 300, missing 0, unit row

Declared covariates
  name  kind       columns
  -------------------------------------
  Time  Covariate  Time

Covariate descriptive statistics (observation rows; constant covariates per individual)
  Variable        n          mean            sd           min           q25        median           q75           max
  -------------------------------------------------------------------------------------------------------------------
  Time.Time     300       74.6667       55.2167        0.0000       28.0000       70.0000      112.0000      168.0000

Per-random-effect summary
  random effect  group  dist      levels  rows/level min        median           max
  --------------------------------------------------------------------------------
  logA_i         ID     Normal        50          6.0000        6.0000        6.0000
```

## Step 4: Fit and Inspect Core Summary

The fit alternates an inner loop (empirical-Bayes random effects per subject) with an outer loop (fixed effects against the Laplace-approximated marginal likelihood). The summary reports the estimates and the final objective:

```julia
res = fit_model(
    dm,
    laplace_method;
    serialization=serialization,
    rng=Random.Xoshiro(7003),
)

NoLimits.summarize(res)
```

<!- injected:t6-res ->
```text
FitResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  method                                   : laplace
  inference                                : frequentist
  scale                                    : natural
  objective                                : 203.7202
  converged                                : true
  iterations                               : 30
  free parameters shown (reported / total) : 6 / 6

Parameter estimates
  parameter      Estimate
  -----------------------
  beta_A           9.8184
  beta_B           4.8200
  beta_k1         -1.8495
  beta_k2         -4.3923
  omega_A          1.9008
  sigma            0.4111

Outcome data coverage
  outcome       n_obs   n_missing          unit
  ---------------------------------------------
  Log_VL          300           0           row
  TOTAL           300           0              

Empirical Bayes random effects summary (across RE levels)
  random effect       n          mean            sd           q25        median           q75
  ---------------------------------------------------------------------------
  logA_i             50        9.8739        1.7325        8.7566       10.0837       10.8918
```

## Step 5: Fitted Trajectories (First 2 Individuals)

Overlaying fitted trajectories on the data checks model adequacy. Near the detection limit, a good fit predicts values at or near 1.7 at censored time points, reflecting that the true value lies below the threshold.

```julia
p_fit = plot_fits(
    res;
    observable=:Log_VL,
    individuals_idx=[1, 2],
    ncols=2,
    shared_x_axis=true,
    shared_y_axis=true,
)

p_fit
```

<!- injected:t6-pfit ->
![Fitted bi-exponential viral-load trajectories for the first two subjects (Laplace).](figures/t6/p_fit.png)

## Step 6: Observation Distribution Diagnostic (First Individual)

The predicted distribution at selected time points: a Normal density for uncensored observations, and for censored ones the mass below 1.7 collapsed into a point mass at the limit - a check that the censored likelihood behaves as intended.

```julia
p_obs = plot_observation_distributions(
    res;
    observables=:Log_VL,
    individuals_idx=1,
    obs_rows=[1, 2],
)

p_obs
```

<!- injected:t6-pobs ->
![Predicted observation distributions at the first two observations of the first subject, including the left-censored region.](figures/t6/p_obs.png)

## Step 7: Wald Uncertainty Quantification

Wald 95% intervals come from the observed Fisher information (the log-likelihood curvature at the optimum) - cheap, and a first read on identifiability: wide intervals flag parameters the data barely constrain (see [Wald UQ](../uncertainty-quantification/wald.md)).

```julia
uq = compute_uq(
    res;
    method=:wald,
    n_draws=800,
    level=0.95,
    rng=Random.Xoshiro(153),
)

NoLimits.summarize(uq)
```

<!- injected:t6-uq ->
```text
UQResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  backend                                  : wald
  source_method                            : laplace
  inference                                : frequentist
  scale                                    : natural
  objective                                : -
  interval level                           : 0.9500
  free parameters shown (reported / total) : 6 / 6

Parameter uncertainty summary
  parameter      Estimate    Std. Error      CI Lower      CI Upper
  -----------------------------------------------------------------
  beta_A           9.8184        0.3049        9.2209       10.4159
  beta_B           4.8200        0.2478        4.3344        5.3056
  beta_k1         -1.8495        0.0741       -1.9947       -1.7043
  beta_k2         -4.3923        0.1977       -4.7798       -4.0048
  omega_A          1.9008        0.2359        1.4944        2.4176
  sigma            0.4111        0.0295        0.3574        0.4728
```

Passing both the fit and the UQ object to `summarize` gives a consolidated estimate-plus-uncertainty table:

```julia
NoLimits.summarize(res, uq)
```

<!- injected:t6-resuq ->
```text
UQResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  backend                                  : wald
  source_method                            : laplace
  inference                                : frequentist
  scale                                    : natural
  objective                                : 203.7202
  interval level                           : 0.9500
  free parameters shown (reported / total) : 6 / 6

Parameter uncertainty summary
  parameter      Estimate    Std. Error      CI Lower      CI Upper
  -----------------------------------------------------------------
  beta_A           9.8184        0.3049        9.2209       10.4159
  beta_B           4.8200        0.2478        4.3344        5.3056
  beta_k1         -1.8495        0.0741       -1.9947       -1.7043
  beta_k2         -4.3923        0.1977       -4.7798       -4.0048
  omega_A          1.9008        0.2359        1.4944        2.4176
  sigma            0.4111        0.0295        0.3574        0.4728

Outcome data coverage
  outcome       n_obs   n_missing          unit
  ---------------------------------------------
  Log_VL          300           0           row
  TOTAL           300           0              

Empirical Bayes random effects summary (across RE levels)
  random effect       n          mean            sd           q25        median           q75
  ---------------------------------------------------------------------------
  logA_i             50        9.8739        1.7325        8.7566       10.0837       10.8918
```

On the natural scale, the log-scale parameters (`omega`, `sigma`) are back-transformed before plotting, so the densities are on the interpretable scale:

```julia
plot_uq_distributions(uq; scale=:natural, plot_type=:density, show_legend=false)
```

<!- injected:t6-puq ->
![Wald approximate parameter distributions on the natural scale.](figures/t6/p_uq.png)

## Interpretation Notes

- **Why Laplace.** The random effect enters the bi-exponential trajectory through $\exp(\log A_i)$, so the model is nonlinear in the random effects - the case the Laplace approximation is built for.
- **Why the censored likelihood matters.** Censored rows contribute the cumulative probability of falling below 1.7, not a density at the pinned value - essential for unbiased estimation under detection limits.
- **One random effect.** Between-subject variation is placed on the amplitude of the fast phase only; in fits with random effects also on $B$, $k_1$ and $k_2$, the estimated standard deviations of those effects were close to zero. The estimate of `omega_A` is 1.90 with standard error 0.24. The rates are $k_1 = \exp(-1.85) \approx 0.157$ and $k_2 = \exp(-4.39) \approx 0.0124$ per time unit, so the slow phase decays about 13 times more slowly than the fast phase.
- **Reusable template.** The same `censored(...)` syntax generalizes to higher censoring fractions and other patterns. For observations binned into intervals rather than pinned at a limit, see the [interval-censored outcomes tutorial](mixed-effects-interval-censored-binned-laplace.md).

## Where to go next

- [Interval-Censored Outcomes (Laplace)](mixed-effects-interval-censored-binned-laplace.md) - the next tutorial.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
