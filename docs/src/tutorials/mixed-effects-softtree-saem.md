# Soft-Tree Differential Equations (SAEM)

This tutorial mirrors the [Neural ODE tutorial](mixed-effects-nn-saem.md) but swaps the neural networks for soft decision trees as the rate-function approximators. Soft trees approximate arbitrary nonlinear mappings, and for the low-dimensional inputs typical of scientific rate functions (a single state, or time) they can match neural-network flexibility with fewer parameters and a more inspectable, piecewise-smooth structure. We build the same two-compartment ODE for the Theophylline data and fit it with Stochastic Approximation Expectation-Maximization (SAEM), with subject-level random effects on each tree's parameters.

## Learning Goals

- Declare `SoftTreeParameters` blocks and wire their callables (e.g. `STA1`) into `@DifferentialEquation`.
- Couple each tree's parameters to subject-level random effects via `MvNormal`.
- Fit with SAEM at default settings apart from the iteration cap, stable at high random-effect dimension.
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

After building the `DataModel`, we fit with SAEM at its default settings except for the iteration cap (`NoLimits.SAEM(; maxiters=1200)`): a Metropolis-Hastings E-step (the saemix-style `SaemixMH` sampler) samples the random effects, a stochastic-approximation (Robbins-Monro) M-step updates the population parameters (see [SAEM](../estimation/saem.md)). No other setting is changed despite the high random-effect dimension (a full tree-parameter vector per subject). The cap is raised from the default of 600 iterations because the fit had not converged at 600.

```julia
dm = DataModel(model, df; primary_id=:ID, time_col=:t)

saem_method = NoLimits.SAEM(; maxiters=1200)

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

SAEM runs up to 1200 iterations here. The stopping rule has not fired at 1200 iterations, so the summary below reports the fit as not converged. We extract the final objective and parameter count as a sanity check.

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
(objective = -764.9655241720974, n_params = 41)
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
  objective                                : -764.9655
  converged                                : false
  iterations                               : 1200
  free parameters shown (reported / total) : 1 / 41

Parameter estimates
  parameter      Estimate
  -----------------------
  sigma            0.5387

Outcome data coverage
  outcome       n_obs   n_missing          unit
  ---------------------------------------------
  y               132           0           row
  TOTAL           132           0              

Empirical Bayes random effects summary (across RE levels)
  random effect  component       n          mean            sd           q25        median           q75
  --------------------------------------------------------------------------------------------------
  etaA1          etaA1_1        12       10.8186        0.0492       10.7929       10.8316       10.8527
  etaA1          etaA1_2        12        9.6171        0.0773        9.6103        9.6365        9.6552
  etaA1          etaA1_3        12       -0.0718        0.0116       -0.0715       -0.0670       -0.0650
  etaA1          etaA1_4        12       -1.4999        0.2390       -1.6285       -1.5429       -1.4102
  etaA1          etaA1_5        12       -1.4560        0.4233       -1.7044       -1.5045       -1.1730
  etaA1          etaA1_6        12        0.1873        0.0818        0.1961        0.2067        0.2282
  etaA1          etaA1_7        12      -12.4910        0.0814      -12.5539      -12.5175      -12.4604
  etaA1          etaA1_8        12       -3.4285        0.3605       -3.7690       -3.3025       -3.1905
  etaA1          etaA1_9        12       -1.5956        0.1186       -1.6790       -1.6049       -1.5198
  etaA1          etaA1_10       12       -3.3036        0.3118       -3.5763       -3.1891       -3.1059
  etaA2          etaA2_1        12       -2.9460        0.0147       -2.9403       -2.9403       -2.9403
  etaA2          etaA2_2        12        0.1539        0.0193        0.1617        0.1617        0.1617
  etaA2          etaA2_3        12        1.0193        0.0063        1.0163        1.0163        1.0174
  etaA2          etaA2_4        12        0.2843        0.0147        0.2882        0.2882        0.2882
  etaA2          etaA2_5        12        0.4099        0.0053        0.4074        0.4074        0.4086
  etaA2          etaA2_6        12        0.3149        0.0010        0.3148        0.3148        0.3148
  etaA2          etaA2_7        12       -1.2473        0.0030       -1.2469       -1.2469       -1.2467
  etaA2          etaA2_8        12       -5.4819        0.0195       -5.4871       -5.4820       -5.4729
  etaA2          etaA2_9        12       -1.0159        0.0133       -1.0117       -1.0117       -1.0117
  etaA2          etaA2_10       12       -4.6082        0.0140       -4.6121       -4.6121       -4.6118
  etaC1          etaC1_1        12       -4.0154        0.0028       -4.0163       -4.0159       -4.0153
  etaC1          etaC1_2        12        0.0845        0.0020        0.0843        0.0844        0.0845
  etaC1          etaC1_3        12        1.0349        0.2285        0.8835        1.0183        1.2279
  etaC1          etaC1_4        12       -2.0011        0.0120       -2.0065       -2.0059       -2.0054
  etaC1          etaC1_5        12        0.7071        0.0079        0.7081        0.7082        0.7082
  etaC1          etaC1_6        12       -9.0039        0.2637       -9.1374       -8.9498       -8.8117
  etaC1          etaC1_7        12        0.7728        0.0078        0.7749        0.7759        0.7760
  etaC1          etaC1_8        12       20.2505        0.0847       20.2202       20.2246       20.2442
  etaC1          etaC1_9        12        1.8776        0.0035        1.8788        1.8788        1.8789
  etaC1          etaC1_10       12       -1.3701        0.2225       -1.5660       -1.3946       -1.2598
  etaC2          etaC2_1        12        7.1923        0.0610        7.1688        7.1706        7.1726
  etaC2          etaC2_2        12        4.1012        0.0149        4.1019        4.1023        4.1029
  etaC2          etaC2_3        12       -0.1089        0.0117       -0.1093       -0.1091       -0.1091
  etaC2          etaC2_4        12        0.2790        0.4996        0.3292        0.4269        0.4981
  etaC2          etaC2_5        12        1.9839        0.0836        1.9780        2.0065        2.0207
  etaC2          etaC2_6        12        1.0816        0.0738        1.0584        1.0589        1.0605
  etaC2          etaC2_7        12      -12.5248        0.0474      -12.5499      -12.5376      -12.5205
  etaC2          etaC2_8        12       -1.2016        0.3207       -1.3068       -1.2957       -1.2880
  etaC2          etaC2_9        12       -4.0726        0.0123       -4.0784       -4.0761       -4.0730
  etaC2          etaC2_10       12       -1.6054        0.0866       -1.6351       -1.6325       -1.6266
```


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

![Fitted trajectories for the first two subjects (SAEM).](figures/t4/p_fit_saem.png)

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
- **SAEM at default settings, with a larger iteration cap,** works at high random-effect dimension. For finer control, use closed-form Gaussian block updates via `builtin_stats=:closed_form` with `re_mean_params`.
- **Settings are modest for speed.** For production, use deeper trees, raise `maxiters` and sample counts, and tighten the ODE solver tolerances.

## Where to go next

- [Fixed-Effects: MLE & MAP](fixed-effects-nonlinear-mle-map.md) - the next tutorial.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
