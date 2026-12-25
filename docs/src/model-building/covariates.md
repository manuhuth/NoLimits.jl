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

| Situation | What to do |
| --- | --- |
| Few individuals have a gap, and the gaps do not depend on the outcome | Leave them out. The loss of precision is small. |
| Many individuals have a gap, or the gaps depend on the outcome or on other covariates | Multiple imputation with the outcome in the imputation model. |
| The gaps depend on the missing value itself, for example because heavy persons refuse to be weighed | Do not use the recipe below: it is biased. Leaving out the individuals is still valid if the gaps depend on the covariates only and not on the outcome. |

The data alone cannot show which situation holds, because the missing values are unknown. The recipe is for constant covariates. It does not cover gaps in covariates that change over time.

#### Example: Multiple Imputation

The example simulates a study in which 60 persons receive the same intravenous dose. The covariate `w` is the logarithm of body weight divided by 70 kg, and the clearance depends on it. The weight is missing more often in persons with high concentrations, so the gaps depend on the outcome.

```julia
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra
using Random
using Statistics

model = @Model begin
    @fixedEffects begin
        CL = RealNumber(2.0, scale=:log)       # clearance at 70 kg
        V = RealNumber(20.0, scale=:log)       # volume
        b = RealNumber(0.0)                    # effect of w on log clearance
        ω = RealNumber(0.5, scale=:log)        # standard deviation of the random effect
        σ = RealNumber(0.3, scale=:log)        # residual error on the log scale
    end

    @covariates begin
        t = Covariate()
        w = ConstantCovariate()
    end

    @randomEffects begin
        logCL = RandomEffect(Normal(log(CL) + b * w, ω); column=:ID)
    end

    @formulas begin
        conc = 100 / V * exp(-exp(logCL) / V * t)
        y ~ LogNormal(log(conc), σ)
    end
end

rng = Xoshiro(1)
times = [1.0, 4.0, 8.0, 12.0]
n = 60
w_true = 0.25 .* randn(rng, n)
logCL_true = log(3.0) .+ 0.75 .* w_true .+ 0.3 .* randn(rng, n)
logy = [log(100 / 30) - exp(l) / 30 * t + 0.15 * randn(rng) for l in logCL_true, t in times]

# the weight is missing more often in persons with a high mean log concentration
s = vec(mean(logy; dims=2))
gap = rand(rng, n) .< 1 ./ (1 .+ exp.(1.0 .- 2.0 .* (s .- mean(s)) ./ std(s)))
w = [gap[i] ? missing : w_true[i] for i in 1:n]
```

The imputation model needs a summary of the outcome with one value per person. A good summary is the individual log clearance from a fit without the covariate, because the covariate acts linearly on it. Here the covariate is set to 0 for all persons and its effect is held at 0.

```julia
function completed_data(w_full)
    df = DataFrame(
        ID=repeat(1:n; inner=length(times)),
        t=repeat(times; outer=n),
        w=repeat(w_full; inner=length(times)),
        y=exp.(vec(permutedims(logy))),
    )
    return DataModel(model, df; primary_id=:ID, time_col=:t)
end

fit0 = fit_model(completed_data(zeros(n)), NoLimits.Laplace(); constants=(; b=0.0))
summary0 = get_random_effects(fit0).logCL.logCL_1     # one row per person, in the order of the data
Z = [ones(n) summary0]                                # further complete covariates: more columns
```

The imputation model is a linear regression of the covariate on this summary, fitted to the persons whose covariate is known. For every completed data set the regression coefficients and the residual standard deviation are drawn first and the missing values second. The first draw carries the uncertainty of the regression into the result. This is Bayesian imputation under the normal linear model [rubin1987multiple](@cite), given as Algorithm 3.1 by [vanbuuren2018flexible](@citet).

```julia
function impute(rng, w, Z)
    known = .!ismissing.(w)
    X = Z[known, :]
    β = X \ Float64.(w[known])
    r = w[known] .- X * β
    τ = sqrt(sum(abs2, r) / rand(rng, Chisq(length(r) - size(X, 2))))
    β = β .+ τ .* (cholesky(Symmetric(X' * X)).U \ randn(rng, length(β)))
    return [known[i] ? Float64(w[i]) : dot(Z[i, :], β) + τ * randn(rng) for i in 1:length(w)]
end

M = 10
fits = [fit_model(completed_data(impute(rng, w, Z)), NoLimits.Laplace()) for _ in 1:M]
all(get_converged, fits) || @warn "not every fit converged"
uqs = [compute_uq(f; method=:wald, vcov=:hessian) for f in fits]
```

Rubin's rules [rubin1987multiple, vanbuuren2018flexible](@cite) combine the fits. For one parameter, let ``\hat\theta_m`` be the estimate and ``u_m`` the squared standard error from completed data set ``m = 1, \dots, M``. Then

```math
\bar\theta = \frac1M \sum_m \hat\theta_m, \quad
U = \frac1M \sum_m u_m, \quad
B = \frac{1}{M-1} \sum_m (\hat\theta_m - \bar\theta)^2, \quad
T = U + \left(1 + \frac1M\right) B.
```

The combined estimate is ``\bar\theta`` and its standard error is ``\sqrt T``. ``U`` is the usual uncertainty of a fit, and ``B`` is the additional uncertainty because the values are missing. The average of the standard errors alone would be too small. Confidence intervals use a t distribution with ``\nu = (M-1)\,\bigl(1 + U / ((1 + 1/M) B)\bigr)^2`` degrees of freedom.

Combine the estimates on the transformed scale (here the log scale for `CL`, `V`, `ω` and `σ`), where the normal approximation is better, and transform the result back.

```julia
function rubin(estimates, variances; level=0.95)   # one row per fit, one column per parameter
    M = size(estimates, 1)
    est = vec(mean(estimates; dims=1))
    U = vec(mean(variances; dims=1))
    B = vec(var(estimates; dims=1))
    T = U .+ (1 + 1 / M) .* B
    ν = (M - 1) .* (1 .+ U ./ ((1 + 1 / M) .* B)) .^ 2
    q = quantile.(TDist.(ν), (1 + level) / 2)
    return (; est, se=sqrt.(T), lower=est .- q .* sqrt.(T), upper=est .+ q .* sqrt.(T), mc_error=sqrt.(B ./ M))
end

estimates = reduce(vcat, [get_uq_estimates(u; scale=:transformed, as_component=false)' for u in uqs])
variances = reduce(vcat, [diag(get_uq_vcov(u; scale=:transformed))' for u in uqs])
pooled = rubin(estimates, variances)

result = DataFrame(; parameter=get_uq_parameter_names(uqs[1]; scale=:transformed), pooled...)
```

The rows of `CL`, `V`, `ω` and `σ` are on the log scale: `exp.` of `est`, `lower` and `upper` gives the natural scale. The row of `b` needs no transformation.

#### Rules for the Imputation Model

- **Include the outcome** [moons2006outcome](@cite). Without it, the imputed values are unrelated to the outcome, and the covariate effect is pulled towards zero. Use one column per random effect whose distribution contains a covariate.
- **Use a summary on which the covariate acts linearly.** In the example this is the log clearance. A summary that is curved in the log clearance, such as the mean log concentration, pulls the covariate effect towards zero, because the regression is then wrong for the persons with extreme values. Also avoid raw concentrations when doses or sampling times differ between persons.
- **Do not use the recipe when the number of samples differs strongly between persons.** The individual estimates are shrunk towards the typical value, and more strongly for persons with few samples. One regression line then does not fit all persons.
- **Include every other covariate of the model** as a column of `Z`. The columns of `Z` must have no gaps. When several covariates have gaps, impute them together, for example with a multivariate normal model or with chained equations [white2011multiple](@cite).
- **Choose a suitable distribution.** The function `impute` assumes that the covariate is normal around the regression line. Transform a skewed covariate first, as with the logarithm above. For a yes/no covariate use a logistic regression.
- **Check the number of fits.** The column `mc_error` is the random error of the combined estimate that remains because `M` is finite. If it is not small compared with `se`, increase `M`. 10 fits are a starting point; many individuals with gaps need more.

!!! warning "Do not combine objectives"
    Rubin's rules are for estimates and their variances. Do not average objective values, and do not compare models by the objective of one completed data set. The completed data sets differ, and so do their likelihoods.

## Where to go next

- [@randomEffects](random-effects.md) - the next block in a model definition.
- [Model Building overview](index.md) - how the blocks fit together.
- [Model Building API](../api/model-building.md) - full constructor signatures.
- [Quickstart](../quickstart.md) - the whole workflow end to end.
