# Soft-Tree Differential Equations (SAEM)

This tutorial mirrors the [Neural ODE tutorial](mixed-effects-nn-saem.md) but swaps the neural networks for soft decision trees as the rate-function approximators. Soft trees approximate arbitrary nonlinear mappings, and for the low-dimensional inputs typical of scientific rate functions (a single state, or time) they can match neural-network flexibility with fewer parameters and a more inspectable, piecewise-smooth structure. We build the same two-compartment ODE for the Theophylline data and fit it with Stochastic Approximation Expectation-Maximization (SAEM), with subject-level random effects on each tree's parameters.

## Learning Goals

- Declare `SoftTreeParameters` blocks and wire their callables (e.g. `STA1`) into `@DifferentialEquation`.
- Couple each tree's parameters to subject-level random effects via `MvNormal`.
- Fit with default SAEM, stable at high random-effect dimension.
- Diagnose the fitted trajectories and observation distributions.

## Step 1: Data Setup

We use the Theophylline dataset (12 subjects) in a flat format where the dose `d` enters as a constant covariate - a two-compartment transfer system (depot → central → cleared).

```julia
using NoLimits
using CairoMakie, AlgebraOfGraphics
using CSV
using DataFrames
using Distributions
using Downloads
using Random
using LinearAlgebra
using OrdinaryDiffEq
using SciMLBase
import Turing

include(joinpath(@__DIR__, "_data_loaders.jl"))

Random.seed!(654)

theoph_df = load_theoph()

function build_theoph_non_event_df(tbl::DataFrame)
    df = DataFrame(
        ID=Int.(tbl.Subject),
        t=Float64.(tbl.Time),
        y=Float64.(tbl.conc),
        d=Float64.(tbl.Wt .* tbl.Dose),
    )
    sort!(df, [:ID, :t])
    return df
end

df = build_theoph_non_event_df(theoph_df)
first(df, 10)
```

```text
10×4 DataFrame
 Row │ ID     t        y        d
     │ Int64  Float64  Float64  Float64
─────┼──────────────────────────────────
   1 │     1     0.0      0.74  319.992
   2 │     1     0.25     2.84  319.992
   3 │     1     0.57     6.57  319.992
   4 │     1     1.12    10.5   319.992
   5 │     1     2.02     9.66  319.992
   6 │     1     3.82     8.58  319.992
   7 │     1     5.1      8.36  319.992
   8 │     1     7.03     7.47  319.992
   9 │     1     9.05     6.89  319.992
  10 │     1    12.12     5.94  319.992
```

## Step 2: Define SoftTree-Driven ODE Mixed-Effects Model

As in the Neural ODE tutorial, data-driven approximators learn the rate functions - here soft decision trees. Each `SoftTreeParameters` block declares a tree of given input dimension and depth (`depth_st`: a depth-`d` tree has `2^d` leaves); its flattened parameters join the fixed-effects vector and expose a callable (e.g. `STA1`) (see [function approximators](../model-building/universal-function-approximators.md)). Four trees drive the two-compartment system: `fA1`/`fA2` for the depot, `fC1`/`fC2` for the central compartment.

Each tree's parameters are paired with a subject-level random-effect vector drawn from an `MvNormal` centered on the population parameters, giving every individual a personalized version of the dynamics.

```julia
using NoLimits
using Distributions
using LinearAlgebra
using OrdinaryDiffEq

depth_st = 2

model_raw = @Model begin
    @helpers begin
        softplus(u) = u > 20 ? u : log1p(exp(u))
    end

    @covariates begin
        t = Covariate()
        d = ConstantCovariate(constant_on=:ID)
    end

    @fixedEffects begin
        sigma = RealNumber(1.0, scale=:log, prior=LogNormal(log(1.0), 0.5), calculate_se=true)

        gA1 = SoftTreeParameters(1, depth_st; function_name=:STA1, calculate_se=false)
        gA2 = SoftTreeParameters(1, depth_st; function_name=:STA2, calculate_se=false)
        gC1 = SoftTreeParameters(1, depth_st; function_name=:STC1, calculate_se=false)
        gC2 = SoftTreeParameters(1, depth_st; function_name=:STC2, calculate_se=false)
    end

    @randomEffects begin
        etaA1 = RandomEffect(MvNormal(gA1, Diagonal(ones(length(gA1)))); column=:ID)
        etaA2 = RandomEffect(MvNormal(gA2, Diagonal(ones(length(gA2)))); column=:ID)
        etaC1 = RandomEffect(MvNormal(gC1, Diagonal(ones(length(gC1)))); column=:ID)
        etaC2 = RandomEffect(MvNormal(gC2, Diagonal(ones(length(gC2)))); column=:ID)
    end

    @DifferentialEquation begin
        a_A(t) = softplus(depot)
        x_C(t) = softplus(center)

        fA1(t) = softplus(STA1([t / 24], etaA1)[1])
        fA2(t) = softplus(STA2([a_A(t)], etaA2)[1])
        fC1(t) = -softplus(STC1([x_C(t)], etaC1)[1])
        fC2(t) = softplus(STC2([t / 24], etaC2)[1])

        D(depot) ~ -d * fA1(t) - fA2(t)
        D(center) ~ d * fA1(t) + fA2(t) + fC1(t) + d * fC2(t)
    end

    @initialDE begin
        depot = d
        center = 0.0
    end

    @formulas begin
        y ~ Normal(center(t), sigma)
    end
end

model = set_solver_config(
    model_raw;
    saveat_mode=:saveat,
    alg=AutoTsit5(Rosenbrock23()),
    kwargs=(abstol=1e-2, reltol=1e-2),
)
```

### Model Summary

`summarize` confirms the blocks are wired correctly:

```julia
model_summary = NoLimits.summarize(model)
model_summary
```

```text
ModelSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  model type                          : ODE
  fixed-effect blocks                 : 5
  fixed-effect scalar values          : 41
  random effects                      : 4
  random-effect grouping columns      : 1
  covariates (declared)               : 2
  formulas (deterministic / outcomes) : 0 / 1
  requires DE accessors               : true

Structure blocks
  helpers              : true
  fixed effects        : true
  random effects       : true
  covariates           : true
  preDE                : false
  DifferentialEquation : true
  initialDE            : true

Covariate classes
  varying  : 1
  constant : 1
  dynamic  : 0

Fixed-effects declarations
  name   type                size  se  prior      scale  bounds                                details
  -----------------------------------------------------------------------------------------------------------------
  sigma  RealNumber             1  yes  LogNormal  log    finite lower 1/1, finite upper 0/1    -
  gA1    SoftTreeParameters    10  no  Priorless  n/a    finite lower 0/10, finite upper 0/10  function=STA1, input_dim=1, depth=2, outputs=1, weights=10
  gA2    SoftTreeParameters    10  no  Priorless  n/a    finite lower 0/10, finite upper 0/10  function=STA2, input_dim=1, depth=2, outputs=1, weights=10
  gC1    SoftTreeParameters    10  no  Priorless  n/a    finite lower 0/10, finite upper 0/10  function=STC1, input_dim=1, depth=2, outputs=1, weights=10
  gC2    SoftTreeParameters    10  no  Priorless  n/a    finite lower 0/10, finite upper 0/10  function=STC2, input_dim=1, depth=2, outputs=1, weights=10

Random-effects declarations
  name   group  dist    
  ------------------------
  etaA1  ID     MvNormal
  etaA2  ID     MvNormal
  etaC1  ID     MvNormal
  etaC2  ID     MvNormal

Covariate declarations
  name  kind               columns                   constant_on           interpolation
  -----------------------------------------------------------------------------------------------
  t     Covariate          t                         -                     -
  d     ConstantCovariate  d                         ID                    -

Formulas
  deterministic names : (none)
  outcome names       : y
  required DE states  : center
  required DE signals : (none)
  declared DE states  : depot, center
  declared DE signals : a_A, x_C, fA1, fA2, fC1, fC2
Outcome distribution types
  y => Normal

Helper functions
  names : softplus
```

## Step 3: Build `DataModel` and Configure SAEM

After building the `DataModel`, we fit with default SAEM (`NoLimits.SAEM()`): a Metropolis-Hastings E-step (the saemix-style `SaemixMH` sampler) samples the random effects, a stochastic-approximation (Robbins-Monro) M-step updates the population parameters (see [SAEM](../estimation/saem.md)). No tuning is needed despite the high random-effect dimension - a full tree-parameter vector per subject.

```julia
dm = DataModel(model, df; primary_id=:ID, time_col=:t)

saem_method = NoLimits.SAEM()

serialization = SciMLBase.EnsembleThreads()
```

### DataModel Summary

Confirm individuals, covariates, and grouping structures:

```julia
dm_summary = NoLimits.summarize(dm)
dm_summary
```

```text
DataModelSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  model type                 : ODE
  event-aware                : false
  individuals                : 12
  rows (total / obs / event) : 132 / 132 / 0
  fixed effects (top-level)  : 5
  outcomes                   : 1
  covariates (declared)      : 2
  random effects             : 4
ODE states
  states            : depot, center
  flat elements (2) : depot, center

Covariate classes
  varying  : 1
  constant : 1
  dynamic  : 0

Outcome distribution types
  y => Normal

Random-effect distribution types
  etaA1 => MvNormal
  etaA2 => MvNormal
  etaC1 => MvNormal
  etaC2 => MvNormal

Individual design diagnostics
  individuals with one observation              : 0
  global observed time range                    : 0.0000 to 24.6500
  unique observed time points                   : 78
  duplicate (ID, time) observation rows         : 0
  monotonic-time violations (observation order) : 0

Observations per individual
  metric       n          mean            sd           min           q25        median           q75           max
  ----------------------------------------------------------------------------------------------------------------
  count       12       11.0000        0.0000       11.0000       11.0000       11.0000       11.0000       11.0000

Time span per individual
  metric       n          mean            sd           min           q25        median           q75           max
  ----------------------------------------------------------------------------------------------------------------
  span        12       24.1992        0.2439       23.7000       24.1100       24.1950       24.3550       24.6500

Median sampling interval per individual
  metric          n          mean            sd           min           q25        median           q75           max
  -------------------------------------------------------------------------------------------------------------------
  median_dt      12        1.5092        0.0277        1.4450        1.4975        1.5075        1.5312        1.5500

Outcome descriptive statistics (observation rows)
  Variable       n          mean            sd           min           q25        median           q75           max
  ------------------------------------------------------------------------------------------------------------------
  y            132        4.9605        2.8564        0.0000        2.8775        5.2750        7.1400       11.4000

Outcome coverage (observation rows)
  y : observed 132, missing 0, unit row

Declared covariates
  name  kind               columns
  ---------------------------------------------
  t     Covariate          t
  d     ConstantCovariate  d

Covariate descriptive statistics (observation rows; constant covariates per individual)
  Variable       n          mean            sd           min           q25        median           q75           max
  ------------------------------------------------------------------------------------------------------------------
  t.t          132        5.8946        6.8997        0.0000        0.5950        3.5300        9.0000       24.6500
  d.d           12      315.4398       14.3601      267.8400      319.3650      319.8400      319.9940      320.6500

Per-random-effect summary
  random effect  group  dist        levels  rows/level min        median           max
  ----------------------------------------------------------------------------------
  etaA1          ID     MvNormal        12         11.0000       11.0000       11.0000
  etaA2          ID     MvNormal        12         11.0000       11.0000       11.0000
  etaC1          ID     MvNormal        12         11.0000       11.0000       11.0000
  etaC2          ID     MvNormal        12         11.0000       11.0000       11.0000
```

## Step 4: Fit and Inspect Core Result Summary

With defaults, SAEM runs up to 600 iterations. We extract the final objective and parameter count as a sanity check.

```julia
res_saem = fit_model(
    dm,
    saem_method;
    serialization=serialization,
    rng=Random.Xoshiro(31),
)

(
    objective=NoLimits.get_objective(res_saem),
    n_params=length(NoLimits.get_params(res_saem; scale=:untransformed)),
)
```

```text
(objective = -780.1248399675117, n_params = 41)
```

`summarize` gives parameter estimates and convergence diagnostics:

```julia
fit_summary_saem = NoLimits.summarize(res_saem)
fit_summary_saem
```

```text
FitResultSummary
════════════════════════════════════════════════════════════════════════════════════════════════
Overview
  method                                   : saem
  inference                                : frequentist
  scale                                    : natural
  objective                                : -780.1248
  converged                                : false
  iterations                               : 600
  free parameters shown (reported / total) : 1 / 41

Parameter estimates
  parameter      Estimate
  -----------------------
  sigma            0.5710

Outcome data coverage
  outcome       n_obs   n_missing          unit
  ---------------------------------------------
  y               132           0           row
  TOTAL           132           0

Empirical Bayes random effects summary (across RE levels)
  random effect  component       n          mean            sd           q25        median           q75
  --------------------------------------------------------------------------------------------------
  etaA1          etaA1_1        12       -2.7717        0.0081       -2.7715       -2.7698       -2.7685
  etaA1          etaA1_2        12        0.5241        0.0023        0.5229        0.5230        0.5238
  etaA1          etaA1_3        12        5.4408        0.0222        5.4307        5.4336        5.4414
  etaA1          etaA1_4        12       -2.0723        0.0221       -2.0848       -2.0658       -2.0543
  etaA1          etaA1_5        12       -0.5271        0.0147       -0.5230       -0.5223       -0.5217
  etaA1          etaA1_6        12        0.9039        0.0571        0.8560        0.8869        0.9437
  etaA1          etaA1_7        12       -2.7231        0.0016       -2.7238       -2.7227       -2.7220
  etaA1          etaA1_8        12      -10.7372        0.0496      -10.7401      -10.7231      -10.7074
  etaA1          etaA1_9        12       -1.2058        0.0101       -1.2047       -1.2025       -1.2006
  etaA1          etaA1_10       12       -1.0510        0.0097       -1.0553       -1.0496       -1.0456
  etaA2          etaA2_1        12        1.9360        0.0075        1.9339        1.9348        1.9348
  etaA2          etaA2_2        12        1.8434        0.0031        1.8432        1.8433        1.8436
  etaA2          etaA2_3        12        1.2865        0.0077        1.2884        1.2888        1.2888
  etaA2          etaA2_4        12       -0.3537        0.0029       -0.3528       -0.3525       -0.3525
  etaA2          etaA2_5        12        0.9750        0.0051        0.9764        0.9772        0.9772
  etaA2          etaA2_6        12       -0.5576        0.0015       -0.5584       -0.5580       -0.5580
  etaA2          etaA2_7        12       -4.3347        0.0227       -4.3494       -4.3457       -4.3311
  etaA2          etaA2_8        12       -2.0621        0.0060       -2.0645       -2.0645       -2.0633
  etaA2          etaA2_9        12       -2.0816        0.0113       -2.0791       -2.0781       -2.0780
  etaA2          etaA2_10       12       -1.7710        0.0050       -1.7706       -1.7704       -1.7704
  etaC1          etaC1_1        12        1.1362        0.2485        0.9622        1.1254        1.2761
  etaC1          etaC1_2        12        2.4335        0.0163        2.4283        2.4284        2.4289
  etaC1          etaC1_3        12       -2.4419        0.2518       -2.5949       -2.5686       -2.3838
  etaC1          etaC1_4        12       -9.7855        0.1597       -9.8117       -9.7716       -9.7324
  etaC1          etaC1_5        12       -2.1559        0.0013       -2.1559       -2.1558       -2.1555
  etaC1          etaC1_6        12        3.5719        0.0920        3.5057        3.5440        3.6059
  etaC1          etaC1_7        12       16.4244        0.1872       16.3614       16.3641       16.3747
  etaC1          etaC1_8        12       -3.6837        0.0472       -3.7028       -3.6720       -3.6436
  etaC1          etaC1_9        12       -0.4375        0.0037       -0.4390       -0.4388       -0.4381
  etaC1          etaC1_10       12       -0.7680        0.2725       -0.8399       -0.7332       -0.6006
  etaC2          etaC2_1        12        5.7523        0.0549        5.7121        5.7501        5.7685
  etaC2          etaC2_2        12        8.2487        0.1084        8.1782        8.2069        8.2883
  etaC2          etaC2_3        12        0.5729        0.0608        0.5419        0.5652        0.5718
  etaC2          etaC2_4        12       -0.0523        0.1865       -0.1452       -0.0801        0.0088
  etaC2          etaC2_5        12       -1.1375        0.2753       -1.3720       -1.2119       -0.9172
  etaC2          etaC2_6        12        0.9377        0.4643        0.8887        1.0330        1.2184
  etaC2          etaC2_7        12      -10.7271        0.0838      -10.7788      -10.7435      -10.6641
  etaC2          etaC2_8        12       -4.2975        0.2389       -4.4885       -4.3008       -4.1809
  etaC2          etaC2_9        12       -1.1198        0.2214       -1.2860       -1.1264       -1.0723
  etaC2          etaC2_10       12       -0.2309        0.2325       -0.3586       -0.2908       -0.2384
```

The fit stops at the default cap of 600 iterations with `converged = false`, that is, the windowed stopping rule has not fired.


## Step 5: Fitted Trajectories (First 2 Individuals)

Overlaying predictions on the data for the first two subjects checks whether the trees capture the timing and magnitude of the response.

```julia
p_fit_saem = plot_fits(
    res_saem;
    observable=:y,
    individuals_idx=[1, 2],
    ncols=2,
    shared_x_axis=true,
    shared_y_axis=true,
)

p_fit_saem
```

![Fitted trajectories for the first two subjects (SAEM, default settings).](figures/t4/p_fit_saem.png)

## Step 6: Observation Distribution Diagnostic

The predicted observation distribution at one data point for the first individual shows whether the residual variance is well-calibrated.

```julia
p_obs_saem = plot_observation_distributions(
    res_saem;
    observables=:y,
    individuals_idx=1,
    obs_rows=1,
)

p_obs_saem
```

![Predicted observation distribution at the first observation of the first subject.](figures/t4/p_obs_saem.png)

## Interpretation Notes

- **Hybrid mechanistic-tree ODE.** The compartments encode known structure; the trees learn the unknown rate functions, so you keep interpretable structure without specifying rate-law forms.
- **Trees vs networks.** Soft trees can be more parameter-efficient for the low-dimensional inputs common in rate functions, and their piecewise-smooth form is easier to inspect; both embed in the same framework with minimal code change (compare the [Neural ODE tutorial](mixed-effects-nn-saem.md)).
- **Default SAEM suffices** even at high random-effect dimension. For finer control, use closed-form Gaussian block updates via `builtin_stats=:closed_form` with `re_mean_params`.
- **Settings are modest for speed.** For production, use deeper trees, raise `maxiters` and sample counts, and tighten the ODE solver tolerances.

## Where to go next

- [Fixed-Effects: MLE & MAP](fixed-effects-nonlinear-mle-map.md) - the next tutorial.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
