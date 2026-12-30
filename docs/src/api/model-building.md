# Model Building API

Macros, parameter types, covariates, random effects, and the `Model` struct itself.

!!! note "Some entries need an optional dependency"
    Parts of this API are implemented in package extensions and become available only once the
    corresponding package is loaded. Calling one without its package raises an error naming what
    to install. See [Optional Dependencies](../installation.md#Optional-Dependencies).

## Macros

```@docs
@Model
@helpers
@fixedEffects
@covariates
@randomEffects
@preDifferentialEquation
@DifferentialEquation
@initialDE
@formulas
```

## Threshold Crossings

Deterministic nodes usable inside `@formulas` for time-to-event outcomes defined by an ODE
state crossing a level.

```@docs
crossing_time
crossing_rootval
```

## Parameter Types

```@docs
RealNumber
RealVector
Logit
RealPSDMatrix
RealLiePSDMatrix
RealSDCorrelationMatrix
RealDiagonalMatrix
ProbabilityVector
DiscreteTransitionMatrix
ContinuousTransitionMatrix
NNParameters
FFNNParameters
scale_inputs
NPFParameter
SoftTreeParameters
SplineParameters
Priorless
```

## Covariate Types

```@docs
Covariate
CovariateVector
ConstantCovariate
ConstantCovariateVector
DynamicCovariate
DynamicCovariateVector
```

## Random Effects

```@docs
RandomEffect
```

## Model Struct and Solver Configuration

```@docs
Model
ODESolverConfig
ClosedFormPlan
set_solver_config
get_model_funs
get_helper_funs
get_solver_config
get_source
get_fixed
get_random
get_de
get_prede
get_initial
get_formulas
NoLimits.get_covariates
```

## Model Component Structs

These structs hold the parsed, compiled form of each model block. They are constructed
automatically by the block macros and stored inside `Model`.

```@docs
FixedEffects
NoLimits.logprior
Covariates
finalize_covariates
RandomEffects
PreDifferentialEquation
DifferentialEquation
InitialDE
get_initialde_builder
Formulas
get_formulas_builders
```

## Parameter Transforms

```@docs
liepsd_forward
liepsd_inverse
stickbreak_forward
stickbreak_inverse
lograterows_forward
lograterows_inverse
rowsoftmax
```

## Model Display

```@docs
show_equations
```

## Where to go next

- [Model Building guide](../model-building/index.md) - the prose behind these names.
- [Data Binding](data.md) - the next API page.
- [API overview](../api.md) - all seven reference pages.
