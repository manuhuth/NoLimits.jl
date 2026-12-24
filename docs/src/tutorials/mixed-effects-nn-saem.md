# Neural Differential Equations (SAEM)

Often we know a dynamical system's structure - compartments and transfer pathways - but not the exact rate laws. Neural ODEs close that gap by embedding small neural networks inside the ODE right-hand side, letting the data shape the unknown functional forms while the compartmental structure stays interpretable. This tutorial builds a two-compartment Neural ODE for the Theophylline data and fits it with Stochastic Approximation Expectation-Maximization (SAEM), with subject-level random effects on the network weights so each individual gets a personalized version of the dynamics.

## Learning Goals

- Declare `NNParameters` blocks and wire them into `@DifferentialEquation`.
- Couple network weights to subject-level random effects via `MvNormal`.
- Fit with default SAEM, stable even at high random-effect dimension.
- Diagnose the fitted trajectories and observation distributions.

!!! note "Packages this tutorial needs"
    Besides NoLimits, the code below loads SimpleChains (the neural-network backend), CairoMakie and AlgebraOfGraphics (plotting), CSV (reading the dataset) and Turing. All are [optional dependencies](../installation.md#Optional-Dependencies), so install them first: `using Pkg; Pkg.add(["SimpleChains", "CairoMakie", "AlgebraOfGraphics", "CSV", "Turing"])`.

## Step 1: Data Setup

We use the Theophylline dataset (12 subjects, concentration over time) in a flat format where the dose `d` enters as a constant covariate - a two-compartment transfer system (depot → central → cleared).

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
using SimpleChains
import Turing

include(joinpath(@__DIR__, "_data_loaders.jl"))

Random.seed!(321)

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

## Step 2: Define the Neural ODE Mixed-Effects Model

Instead of closed-form rate laws, neural networks learn the rate functions from data. Each `NNParameters` block declares a small feedforward network whose flattened weights join the fixed-effects vector and expose a callable (e.g. `NNA1`) usable inside `@DifferentialEquation` (see [function approximators](../model-building/universal-function-approximators.md)). Four networks drive the two-compartment system: `fA1`/`fA2` for the depot, `fC1`/`fC2` for the central compartment.

!!! tip "The same architecture without SimpleChains"
    A plain multilayer perceptron needs no neural-network backend at all: `FFNNParameters`
    takes the layer sizes directly and its forward pass lives in NoLimits.

    ```julia
    zA1 = FFNNParameters((1, width_nn, 1); activation=:tanh, output_activation=:identity,
        function_name=:NNA1, calculate_se=false)
    ```

    It returns an `NNParameters` block, so call sites, priors and random effects on the
    weights are unchanged. See
    [function approximators](../model-building/universal-function-approximators.md).

Each network's weights are paired with a subject-level random-effect vector (`etaA1`, `etaA2`, `etaC1`, `etaC2`) drawn from an `MvNormal` centered on the population weights, so every individual gets a personalized network around shared population structure.

```julia
using NoLimits
using Distributions
using LinearAlgebra
using OrdinaryDiffEq
using SimpleChains

width_nn = 2
chain_A1 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))
chain_A2 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))
chain_C1 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))
chain_C2 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))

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

        zA1 = NNParameters(chain_A1; function_name=:NNA1, calculate_se=false)
        zA2 = NNParameters(chain_A2; function_name=:NNA2, calculate_se=false)
        zC1 = NNParameters(chain_C1; function_name=:NNC1, calculate_se=false)
        zC2 = NNParameters(chain_C2; function_name=:NNC2, calculate_se=false)
    end

    @randomEffects begin
        etaA1 = RandomEffect(MvNormal(zA1, Diagonal(ones(length(zA1)))); column=:ID)
        etaA2 = RandomEffect(MvNormal(zA2, Diagonal(ones(length(zA2)))); column=:ID)
        etaC1 = RandomEffect(MvNormal(zC1, Diagonal(ones(length(zC1)))); column=:ID)
        etaC2 = RandomEffect(MvNormal(zC2, Diagonal(ones(length(zC2)))); column=:ID)
    end

    @DifferentialEquation begin
        a_A(t) = softplus(depot)
        x_C(t) = softplus(center)

        fA1(t) = softplus(NNA1([t / 24], etaA1)[1])
        fA2(t) = softplus(NNA2([a_A(t)], etaA2)[1])
        fC1(t) = -softplus(NNC1([x_C(t)], etaC1)[1])
        fC2(t) = softplus(NNC2([t / 24], etaC2)[1])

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

`summarize` confirms the blocks assembled correctly:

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
  fixed-effect scalar values          : 29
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
  name   type          size  se  prior      scale  bounds                              details
  ---------------------------------------------------------------------------------------------------------
  sigma  RealNumber       1  yes  LogNormal  log    finite lower 1/1, finite upper 0/1  -
  zA1    NNParameters     7  no  Priorless  n/a    finite lower 0/7, finite upper 0/7  function=NNA1, weights=7
  zA2    NNParameters     7  no  Priorless  n/a    finite lower 0/7, finite upper 0/7  function=NNA2, weights=7
  zC1    NNParameters     7  no  Priorless  n/a    finite lower 0/7, finite upper 0/7  function=NNC1, weights=7
  zC2    NNParameters     7  no  Priorless  n/a    finite lower 0/7, finite upper 0/7  function=NNC2, weights=7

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

## Step 3: Build the `DataModel` and Configure SAEM

After building the `DataModel`, we fit with default SAEM (`NoLimits.SAEM()`): a Metropolis-Hastings E-step (the saemix-style `SaemixMH` sampler) samples the random effects, a stochastic-approximation (Robbins-Monro) M-step updates the population parameters (see [SAEM](../estimation/saem.md)). No tuning is needed despite the high random-effect dimension - four network-weight vectors per subject.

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

## Step 4: Fit the Model and Inspect Results

With defaults, SAEM runs up to 600 iterations. We extract the final objective and parameter count as a sanity check.

```julia
res_saem = fit_model(
    dm,
    saem_method;
    serialization=serialization,
    rng=Random.Xoshiro(21),
)

(
    objective=NoLimits.get_objective(res_saem),
    n_params=length(NoLimits.get_params(res_saem; scale=:untransformed)),
)
```

```text
(objective = -543.6836387768302, n_params = 29)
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
  objective                                : -543.6836
  converged                                : false
  iterations                               : 600
  free parameters shown (reported / total) : 1 / 29

Parameter estimates
  parameter      Estimate
  -----------------------
  sigma            0.5184

Outcome data coverage
  outcome       n_obs   n_missing          unit
  ---------------------------------------------
  y               132           0           row
  TOTAL           132           0

Empirical Bayes random effects summary (across RE levels)
  random effect  component       n          mean            sd           q25        median           q75
  --------------------------------------------------------------------------------------------------
  etaA1          etaA1_1        12       -1.0884        0.0012       -1.0880       -1.0878       -1.0878
  etaA1          etaA1_2        12       -2.3868        0.0013       -2.3869       -2.3868       -2.3867
  etaA1          etaA1_3        12       -3.0258        0.0015       -3.0264       -3.0262       -3.0260
  etaA1          etaA1_4        12       -1.5838        0.0064       -1.5854       -1.5847       -1.5807
  etaA1          etaA1_5        12        4.4414        0.0131        4.4341        4.4355        4.4465
  etaA1          etaA1_6        12        3.2068        0.0130        3.1997        3.2018        3.2088
  etaA1          etaA1_7        12       -4.7428        0.0126       -4.7445       -4.7376       -4.7362
  etaA2          etaA2_1        12       -2.9159        0.0011       -2.9156       -2.9156       -2.9156
  etaA2          etaA2_2        12       -0.1172        0.0031       -0.1184       -0.1184       -0.1184
  etaA2          etaA2_3        12        0.2147        0.0010        0.2143        0.2143        0.2143
  etaA2          etaA2_4        12       -0.4145        0.0012       -0.4146       -0.4146       -0.4146
  etaA2          etaA2_5        12        1.9613        0.0032        1.9604        1.9620        1.9634
  etaA2          etaA2_6        12       -0.1324        0.0025       -0.1330       -0.1323       -0.1309
  etaA2          etaA2_7        12       -3.6793        0.0029       -3.6814       -3.6799       -3.6784
  etaC1          etaC1_1        12        0.8259        0.1688        0.6838        0.8229        1.0014
  etaC1          etaC1_2        12        3.3044        0.1505        3.2861        3.3549        3.3935
  etaC1          etaC1_3        12       -6.9154        0.1042       -6.9785       -6.8861       -6.8639
  etaC1          etaC1_4        12       -4.1400        0.0733       -4.1693       -4.1161       -4.0872
  etaC1          etaC1_5        12        8.3577        0.1117        8.2893        8.3271        8.3987
  etaC1          etaC1_6        12        3.4517        0.0774        3.4065        3.4659        3.4905
  etaC1          etaC1_7        12        4.0417        0.1022        3.9782        4.0509        4.1099
  etaC2          etaC2_1        12       -8.9161        0.1093       -9.0065       -8.9141       -8.8256
  etaC2          etaC2_2        12       -3.4008        0.0020       -3.4015       -3.4015       -3.4003
  etaC2          etaC2_3        12        1.7550        0.4104        1.5682        1.7696        1.9312
  etaC2          etaC2_4        12       -3.1379        0.0170       -3.1463       -3.1393       -3.1279
  etaC2          etaC2_5        12        4.4328        0.2571        4.2866        4.3573        4.4654
  etaC2          etaC2_6        12        4.4501        0.2450        4.4094        4.4638        4.6167
  etaC2          etaC2_7        12       -2.9630        0.2473       -3.1321       -2.9780       -2.9232
```

The fit stops at the default cap of 600 iterations with `converged = false`, that is, the windowed stopping rule has not fired; a run with 1200 iterations did not converge either.

## Step 5: Visualize Fitted Trajectories

Overlaying predictions on the data for the first two subjects shows the neural ODE tracking the two-compartment rise-and-decay, with subject variation from the random effects.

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

![Fitted trajectories for the first two subjects (SAEM, default settings).](figures/t3/p_fit_saem.png)

## Step 6: Inspect the Observation Distribution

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

![Predicted observation distribution at the first observation of the first subject.](figures/t3/p_obs_saem.png)

## Interpretation Notes

- **Hybrid mechanistic-neural ODE.** The compartments encode known structure (mass conservation, transfer); the networks fill in the unknown rate functions. This applies wherever the topology is known but the governing laws are not.
- **Default SAEM suffices** even at high random-effect dimension. For finer control, SAEM also exposes closed-form Gaussian block updates via `builtin_stats=:closed_form` with the `re_mean_params` mapping.
- **Settings are modest for speed.** For production, widen the networks, raise `maxiters` and sample counts, and tighten the ODE solver tolerances.

## Where to go next

- [Soft-Tree Differential Equations (SAEM)](mixed-effects-softtree-saem.md) - the next tutorial.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
