# `@covariates`

Covariates encode subject-level attributes, time-varying measurements, and externally observed signals that inform model dynamics and observation distributions. The `@covariates` block declares all covariates used by formulas, random-effect distributions, and differential equation components.

NoLimits distinguishes three covariate classes, each with distinct semantics for how values are resolved at evaluation time:

- **Varying covariates** (`Covariate`, `CovariateVector`) - values that change across observations and are accessed row-by-row from the data.
- **Constant covariates** (`ConstantCovariate`, `ConstantCovariateVector`) - values that remain fixed within a grouping level (e.g., per subject or per site) and are extracted once per group.
- **Dynamic covariates** (`DynamicCovariate`, `DynamicCovariateVector`) - time-series values that are converted into continuous interpolating functions, enabling evaluation at arbitrary time points within differential equations and formulas.

## Core Syntax

Inside `@covariates`, each line is an assignment that maps a name to a covariate constructor. No other statement forms are permitted.

```julia
using DataInterpolations

cov = @covariates begin
    t = Covariate()
    x = ConstantCovariateVector([:Age, :BMI]; constant_on=:ID)
    w = DynamicCovariate(; interpolation=LinearInterpolation)
end
```

## Constructor Reference

Six constructor forms are available within `@covariates`: the scalar/vector pairs
`Covariate`/`CovariateVector` (varying), `ConstantCovariate`/`ConstantCovariateVector`
(constant within a group), and `DynamicCovariate`/`DynamicCovariateVector` (interpolated).
See the [Covariate Types](../api/model-building.md#Covariate-Types) section of the API reference for full
constructor signatures and keyword arguments.

Note the following macro-level conventions:

- For scalar constructors (`Covariate`, `ConstantCovariate`, `DynamicCovariate`), the left-hand side name determines the DataFrame column that will be read. Passing an explicit column name to these constructors is not supported.
- For vector constructors, the column names are specified in the first positional argument.
- `Covariate` and `CovariateVector` accept no keyword arguments.
- A long vector such as an embedding can be stored as one vector per cell of a single `Covariate` or `ConstantCovariate` column instead of one column per entry of a `CovariateVector` or `ConstantCovariateVector`; see [Images, embeddings and token sequences as network inputs](universal-function-approximators.md#Images,-embeddings-and-token-sequences-as-network-inputs).

## Supported Interpolation Types

Dynamic covariates construct interpolating functions from observed time-value pairs using [DataInterpolations.jl](https://docs.sciml.ai/DataInterpolations/stable/). The supported interpolation methods are `ConstantInterpolation`, `SmoothedConstantInterpolation`, `LinearInterpolation`, `QuadraticInterpolation`, `LagrangeInterpolation`, `QuadraticSpline`, `CubicSpline`, and `AkimaInterpolation` (see [Dynamic Covariates and Interpolation](../data-model-construction.md#Dynamic-Covariates-and-Interpolation) for the per-method minimum-observation requirements).

When no interpolation is specified, `DynamicCovariate` defaults to `LinearInterpolation`. To use a non-default method, ensure that `DataInterpolations` is loaded in the model-definition environment (e.g., `using DataInterpolations`).

## Example: Mixed Covariate Specification

The following example demonstrates all three covariate classes used together, including scalar and vector variants.

```julia
using NoLimits
using DataInterpolations

cov = @covariates begin
    t = Covariate()
    z = CovariateVector([:z1, :z2, :z3])

    x = ConstantCovariateVector([:Age, :BMI]; constant_on=:ID)
    center = ConstantCovariate(; constant_on=:SITE)

    w1 = DynamicCovariate(; interpolation=CubicSpline)
    w2 = DynamicCovariateVector(
        [:u1, :u2];
        interpolations=[LinearInterpolation, AkimaInterpolation],
    )
end
```

## Example: Covariates in a Nonlinear Model

Covariates can appear in random-effect distributions and observation formulas, enabling covariate-dependent distributional parameters. In the model below, subject-level attributes modulate both the random-effect distribution and the outcome probability.

```julia
using NoLimits
using Distributions
using DataInterpolations

model = @Model begin
    @fixedEffects begin
        b0 = RealNumber(0.2)
        sη = RealNumber(0.5, scale=:log)
    end

    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:Age, :BMI]; constant_on=:ID)
        w = DynamicCovariate(; interpolation=QuadraticSpline)
    end

    @randomEffects begin
        η = RandomEffect(LogNormal(b0 + 0.01 * x.Age^2 + log1p(abs(x.BMI)), sη); column=:ID)
    end

    @formulas begin
        p = 1 / (1 + exp(-(0.3 + tanh(η) + 0.02 * w(t)^2 + 0.001 * x.BMI^2)))
        y ~ Bernoulli(p)
    end
end
```

## `constant_on` and Random-Effect Grouping

Constant covariates that appear inside random-effect distributions must be invariant within the corresponding grouping level. The following rules apply:

- If there is exactly one random-effect grouping column, a missing `constant_on` keyword is automatically set to that column.
- If there are multiple random-effect grouping columns, `constant_on` must be specified explicitly.
- A constant covariate used in a random-effect distribution must declare `constant_on` for (at least) that random effect's grouping column.

## Covariate Rules in Differential Equations

Covariates used within `@DifferentialEquation` are subject to restrictions that reflect the continuous-time nature of ODE integration:

- **Constant covariates** may appear as ordinary variables (they do not depend on time).
- **Dynamic covariates** must be called as functions of time, e.g., `w(t)` or with a shifted time such as `w(t - c)`. Referencing a dynamic covariate without `(t)` is rejected.
- **Varying covariates** (`Covariate`, `CovariateVector`) are not permitted in differential equations, as they lack a continuous-time representation. Use `DynamicCovariate` with an appropriate interpolation instead.
- Calling a constant covariate as a function (e.g., `x(t)`) is rejected.

## Data-Model Validation

When a `DataModel` is constructed, the covariate declarations are validated against the supplied DataFrame:

- The configured `time_col` must be declared as `Covariate()` or `DynamicCovariate()` in the `@covariates` block.
- All declared covariate columns must be present in the DataFrame.
- Missing values: varying covariates must be non-missing on observation rows (with `evid_col`, their cells on event rows are not checked); dynamic covariates must be non-missing on all rows; constant covariates may be `missing` on some rows of an individual, but each individual needs at least one non-missing value.
- Constant covariates are checked for consistency: the non-missing values must be identical within each level of the `primary_id` column and within each declared `constant_on` group.

See [Data Model Construction](../data-model-construction.md) for the complete rules.

### Missing Values of a Constant Covariate

`DataModel` stops with an error when a constant covariate is missing on every row of an individual. There are two ways out:

- Leave out these individuals. The estimates become less precise, and they can be biased when the gaps depend on the outcome.
- Impute the values. Create several completed data sets with an imputation model that also uses the outcome, fit each of them and combine the estimates (multiple imputation). Filling in the mean of the covariate is simpler, but it biases covariate effects and random-effect standard deviations.

## Where to go next

- [@randomEffects](random-effects.md) - the next block in a model definition.
- [Model Building overview](index.md) - how the blocks fit together.
- [Model Building API](../api/model-building.md) - full constructor signatures.
- [Quickstart](../quickstart.md) - the whole workflow end to end.
