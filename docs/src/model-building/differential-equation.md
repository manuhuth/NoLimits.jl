# `@DifferentialEquation`

Many longitudinal processes are naturally described by systems of ordinary differential equations (ODEs). The `@DifferentialEquation` block specifies the dynamics of such systems, defining how model states evolve over time and optionally declaring derived signals that depend on time and the current state.

Within `@Model`, this block is optional. When present, the companion `@initialDE` block is required to supply initial conditions.

## Core Syntax

Statements inside `@DifferentialEquation` take one of two forms:

- **State dynamics:** `D(state) ~ rhs_expression` - defines the time derivative of a state variable.
- **Derived signals:** `signal(t) = expression` (or `signal(\xi) = expression`) - defines an auxiliary quantity computed within the ODE, useful for intermediate calculations that appear in multiple state equations.

```julia
de = @DifferentialEquation begin
    s(t) = sin(t)
    D(x1) ~ -a * x1 + s(t)
    D(x2) ~ a * x1 - b * x2
end
```

The ordering of `D(state)` declarations determines the state indexing in the solver's `u` and `du` vectors.

## Parsing and Validation Rules

The following constraints are enforced at parse time:

- The block must be wrapped in `begin ... end`.
- Only `D(state) ~ expr` and `signal(t) = expr` / `signal(\xi) = expr` forms are permitted.
- State names and signal names must be unique across the block.
- `D(...)` must contain exactly one symbolic state name, or one element `x[k]` of a
  vector-valued state (see [Vector-Valued States](#Vector-Valued-States)).
- Derived signals must always be referenced as function calls (`s(t)` or `s(\xi)`), never as bare symbols (`s`).
- Unresolved symbols or functions in DE expressions raise an error during compilation.

A parameter can move a switch in an equation, see
[Estimated Switching Times](#Estimated-Switching-Times).

## Symbol and Function Resolution

NoLimits resolves symbols appearing in DE expressions from the following sources:

**Variable-like symbols** are drawn from:
- Fixed effects
- Random effects
- Constant covariates
- PreDE outputs (`@preDifferentialEquation`)

**Function-like calls** are drawn from:
- Dynamic covariates (e.g., `w(t)`)
- Helper functions (`@helpers`)
- Model functions from learned parameter blocks (e.g., neural network, soft tree, or spline functions)

Note that time-varying (non-dynamic) covariates are not available inside the ODE, since their values are defined only at observation times. Use dynamic covariates with an appropriate interpolation method for continuous-time access.

## Example: Standalone DE Compilation and Evaluation

The `@DifferentialEquation` macro can be used outside of `@Model` for testing or prototyping. The following demonstrates direct compilation and evaluation of a single-state ODE.

```julia
using NoLimits
using ComponentArrays

de = @DifferentialEquation begin
    s(t) = sin(t)
    D(x1) ~ -a * x1^2 + s(t) + w(t) + pre
end

ctx = (
    fixed_effects = ComponentArray(a = 0.3),
    random_effects = ComponentArray(),
    constant_covariates = NamedTuple(),
    varying_covariates = (w = t -> 0.2 * t,),
    helpers = NamedTuple(),
    model_funs = NamedTuple(),
    preDE = (pre = 0.5,),
)

pc = get_de_compiler(de)(ctx)
u = [1.0]
du = similar(u)
get_de_f!(de)(du, u, pc, 0.4)
```

## Example: Nonlinear Mixed-Effects ODE Model

This example illustrates a complete model in which random effects enter both the ODE dynamics and the observation distribution. The derived signal `s(t)` encapsulates a nonlinear transformation of a dynamic covariate and a preDE quantity, keeping the state equation concise.

```julia
using NoLimits
using Distributions

model = @Model begin
    @helpers begin
        sat(u) = u / (1 + abs(u))
    end

    @fixedEffects begin
        a = RealNumber(0.4)
        b = RealNumber(0.2)
        sigma = RealNumber(0.3, scale=:log)
    end

    @covariates begin
        t = Covariate()
        w = DynamicCovariate()
    end

    @randomEffects begin
        eta = RandomEffect(TDist(6.0); column=:ID)
    end

    @preDifferentialEquation begin
        pre = exp(a + eta^2)
    end

    @DifferentialEquation begin
        s(t) = sat(w(t) + pre)
        D(x1) ~ -(b + tanh(eta)) * x1 + s(t)^2
    end

    @initialDE begin
        x1 = pre
    end

    @formulas begin
        y ~ Normal(log1p(abs(x1(t)) + eta^2), sigma)
    end
end
```

## Example: Learned Right-Hand Side with Neural Networks and Soft Trees

When the functional form of the ODE right-hand side is unknown or difficult to specify mechanistically, learned components such as neural networks and soft decision trees can be embedded directly into the dynamics. In this example, the transfer and elimination rates of a two-state system are parameterized by neural networks and soft trees, with individual-level random effects on the learned parameters.

```julia
using NoLimits
using Distributions
using Lux
using LinearAlgebra

chain_A1 = Chain(Dense(1, 4, tanh), Dense(4, 1))
chain_A2 = Chain(Dense(1, 4, tanh), Dense(4, 1))
depth_st = 2

model = @Model begin
    @helpers begin
        softplus(u) = u > 20 ? u : log1p(exp(u))
    end

    @covariates begin
        t = Covariate()
        d = ConstantCovariate(; constant_on=:ID)
    end

    @fixedEffects begin
        sigma = RealNumber(0.3, scale=:log)

        zA1 = NNParameters(chain_A1; function_name=:NNA1, calculate_se=false)
        zA2 = NNParameters(chain_A2; function_name=:NNA2, calculate_se=false)
        gC1 = SoftTreeParameters(1, depth_st; function_name=:STC1, calculate_se=false)
        gC2 = SoftTreeParameters(1, depth_st; function_name=:STC2, calculate_se=false)
    end

    @randomEffects begin
        etaA1 = RandomEffect(MvNormal(zA1, Diagonal(ones(length(zA1)))); column=:ID)
        etaA2 = RandomEffect(MvNormal(zA2, Diagonal(ones(length(zA2)))); column=:ID)
        etaC1 = RandomEffect(MvNormal(gC1, Diagonal(ones(length(gC1)))); column=:ID)
        etaC2 = RandomEffect(MvNormal(gC2, Diagonal(ones(length(gC2)))); column=:ID)
    end

    @DifferentialEquation begin
        a_A(t) = softplus(depot)
        x_C(t) = softplus(center)

        fA1(t) = softplus(NNA1([t / 24], etaA1)[1])
        fA2(t) = softplus(NNA2([a_A(t)], etaA2)[1])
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
        y ~ LogNormal(center(t), sigma)
    end
end
```

## Estimated Switching Times

An equation can change at a time that is a parameter, for example at the unknown start of an effect. The switch is written as a comparison of `t` with that time in the equation itself:

```julia
using NoLimits
using DataFrames
using Distributions
using Random

model = @Model begin
    @fixedEffects begin
        T1 = RealNumber(3.4)
        kin = RealNumber(1.0, scale=:log)
        kout = RealNumber(0.3, scale=:log)
        omega = RealNumber(0.2, scale=:log)
        sigma = RealNumber(0.2, scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, omega); column=:ID)
    end

    @DifferentialEquation begin
        D(x) ~ ifelse(t > T1, kin * exp(eta), 0.0) - kout * x
    end

    @initialDE begin
        x = 1.0
    end

    @formulas begin
        y ~ Normal(x(t), sigma)
    end
end

df = DataFrame(ID=repeat(1:12; inner=8), t=repeat(1.0:8.0, 12), y=0.0)
dm = simulate_data_model(DataModel(model, df; primary_id=:ID, time_col=:t); rng=Xoshiro(1))
res = fit_model(dm, NoLimits.FOCEI())
```

The solver stops at `T1`, and the derivatives with respect to it are exact. This holds for `>`, `>=`, `<` and `<=`, for windows such as `T1 < t < T2`, and for a time that is a parameter, random effect, constant covariate or `@preDifferentialEquation` variable, an element of such a vector with a literal index (`T[1]`), or an expression of these with `+`, `-`, `*`, `/`, `^`, `exp`, `log` or `sqrt`. All estimators accept such a model. Its limits:

- `t` must stand alone on one side of the comparison. In another form, such as `t - T1 > 0`, or inside a helper function, the derivative is 0. The model gives a warning, and a fit leaves the time at its start value. `max(t - T1, 0.0)` has a right gradient, but a wrong second derivative without a warning.
- The solver also stops at a number that is compared with `t` alone (`24.0 < t < 24.5`, also with dots). It does not stop for `t - 24.0 > 0`, for `mod(t, 24.0) < 0.5`, for a comparison inside a helper function or for dots with a name or an expression (`t .> T1`), and can then step over a short window without a message. Write such times out, and names without dots (`t > T1`), also in the equation of a vector state.
- The objective can have kinks where the switching time passes a time in the data, above all if every individual has its own switching time. Use several starts (see [Multistart](../estimation/multistart.md)).
- When two switches coincide, or a switch falls on a dose or an observation, the derivative is one-sided.
- Models with such a comparison are always solved numerically. Enzyme is not supported, and `SS = 1` cannot be combined with a switch.

A delay between a state and the observation needs no switch, see [Estimated Delays](formulas.md#Example:-Estimated-Delay).

## Vector-Valued States

A state becomes a vector when its `@initialDE` value is a vector. One `D(x) ~ ...` line
then describes all of its elements, which keeps models with many similar states short:
latent or neural ODEs whose dimension is a hyperparameter, or a chain of transit
compartments whose length is a modelling choice.

```julia
const NSTATE = 4

model = @Model begin
    @fixedEffects begin
        sigma = RealNumber(0.2, scale = :log)
        omega = RealNumber(0.2, scale = :log)
        z = FFNNParameters((NSTATE, 8, NSTATE); activation = :tanh, function_name = :NN)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        eta = RandomEffect(Normal(0.0, omega); column = :ID)
    end
    @DifferentialEquation begin
        D(x) ~ exp(eta) * NN(x, z) .- 0.1 .* x      # x is a vector of length NSTATE
    end
    @initialDE begin
        x = vcat(1.0, zeros(NSTATE - 1))
    end
    @formulas begin
        y ~ Normal(x(t)[NSTATE], sigma)               # x(t) returns the vector
    end
end
```

Rules:

- The length of a vector state is the length of its `@initialDE` value. It must be the
  same for every individual and parameter value, and `D(x)` must return a vector of that
  length (otherwise a `DimensionMismatch` is raised).
- Inside `@DifferentialEquation` the state is a vector (`x[2]`, `x[end]`, `x ./ 100`,
  `NN(x, z)`); in `@formulas` and in solution accessors `x(t)` returns the vector.
- Scalar and vector states can be mixed. The solver integrates one flat state vector that
  holds the states in declaration order; its elements are named `a` for a scalar state
  and `x[1]`, ..., `x[n]` for a vector state. Dosing (`CMT`), summaries and error
  messages use these names (see [Data Model Construction](../data-model-construction.md)).
- A state can also be written element-wise: a single element `D(x[k]) ~ <scalar>` or a
  range `D(x[a:b]) ~ <vector>`. Indices are integer literals, `begin`, `end` and
  `end - k`, so `D(x[2:end])` works whatever the length of `x` (also when the length
  comes from a global constant). Over all lines of a state every element must be given
  exactly once: gaps, overlaps, indices outside the state and right-hand sides of the
  wrong length are errors (with literal indices at model definition, with `end` when
  the model is solved). A state is written either as a whole or element-wise, not both.
- Global constants of the module the model is written in (such as `NSTATE` above) can be
  used in `@initialDE`, in right-hand sides (including indices such as `x[NSTATE]` and
  ranges such as `x[1:(NSTATE - 1)]`) and in `@formulas` indices. Model names
  (fixed effects, random effects, covariates, preDE variables) take precedence over a
  global of the same name.
- Closed-form solutions (`closed_form` in `set_solver_config`) are used only for systems
  of scalar states; a model with a vector state is always solved numerically. With the
  default `closed_form = :auto`, a system whose right-hand sides are linear in the states
  with constant coefficients and constant forcing is solved in closed form when it is
  diagonal, has two states (for example one-compartment oral or two-compartment IV
  models), or has three to eight states without larger or one-way loops (for example
  two-compartment oral models and transit chains, but not enterohepatic recycling); doses,
  infusions and resets are applied between closed-form segments. Dynamic covariates with
  `ConstantInterpolation` may enter such a system. Other time-varying coefficients or forcing
  and models with crossing nodes are solved numerically;
  `closed_form = :all` also solves the other linear systems and the
  linear part of a linear/nonlinear split in closed form, and `closed_form = :off`
  always solves numerically. A closed-form solve ignores `alg`, `fallback_alg`,
  `kwargs` and `ode_kwargs`.

A transit-compartment chain with a fixed number of compartments:

```julia
const NTR = 5

@DifferentialEquation begin
    D(depot) ~ -ktr * depot
    D(transit[1]) ~ ktr * (depot - transit[1])
    D(transit[2:end]) ~ ktr .* (transit[1:(end - 1)] .- transit[2:end])
    D(central) ~ ktr * transit[end] - ke * central
end
@initialDE begin
    depot = 0.0
    transit = zeros(NTR)
    central = 0.0
end
```

The same chain as one line, `D(transit) ~ ktr .* (vcat(depot, transit[1:(end - 1)]) .- transit)`,
gives identical results but allocates a temporary vector (`vcat`) in every right-hand-side
evaluation.

Performance: a right-hand side that is a broadcast expression (`.*`, `.-`, `f.(...)`) is
written into the derivative in place, fused, without temporary vectors; slices of a state
such as `x[2:end]` are views, not copies. Calls that build new vectors (`vcat`, `[...]`
with more than 8 elements, functions returning vectors such as a neural network) still
allocate. In `@formulas`, `x(t)` at an observation time is a view into the solution.

## Solver and Tolerances for Estimation

Without `alg` in [`set_solver_config`](@ref), NoLimits solves with `Tsit5()` and repeats a failed
solve with `AutoTsit5(Rodas5P(); dtfac = 1)`, which switches to a stiff method when needed. Models
that are stiff at the start values of `@fixedEffects`, and gradients with `AutoEnzyme()`, use this
pair directly. The step budget `maxiters` is 5000, plus 500 for each event and
covariate knot, unless you set it; the attempt with `Tsit5()` gets a fifth of it. If a model is
stiff only at other parameter values, name the pair as `alg` to avoid the failed attempts.
Keep `dtfac = 1`: without it, OrdinaryDiffEqCore before version 4.20 can return wrong states just
before a dose or another event.

Without `kwargs` in [`set_solver_config`](@ref) or `ode_kwargs` in `fit_model`, NoLimits solves
with `abstol = 1e-8` and `reltol = 1e-6`, tighter than the OrdinaryDiffEq defaults
(`abstol = 1e-6`, `reltol = 1e-3`). Every evaluation of the objective solves the ODE for each
individual, so the solver error enters the objective. On 17 benchmark problems with numerically
integrated ODE models, fits at the OrdinaryDiffEq defaults ended as not converged in 36 of 153 fits
that converged at 1e-8/1e-6, and FOCEI and FOCE fits took longer. For
stiff or sensitive individuals, even `reltol = 1e-6` can change the contribution of an
individual to the objective at the level of the Laplace approximation; `Laplace` and
`GHQuadrature` fits can then end at different optima, and the starts of a multistart fit can
disagree. For estimation with ODE models, `reltol = 1e-8` is recommended, set on the model or
per fit (`ode_kwargs` overrides the model setting):

```julia
model = set_solver_config(model; kwargs = (; abstol = 1.0e-8, reltol = 1.0e-8))
res = fit_model(dm, Laplace(); ode_kwargs = (; reltol = 1.0e-8))
```

A looser tolerance can still be used while exploring a model (see
[Troubleshooting](../troubleshooting.md)). Linear systems with constant coefficients that are
diagonal or have two states (for example one-compartment oral or two-compartment IV), and most of
those with three to eight states, are already solved in closed form with the default
`closed_form = :auto`; `closed_form = :all` also covers the other linear systems (see
[`ClosedFormPlan`](@ref)).

## DE Accessors for States and Signals

After ODE integration, accessor functions provide callable trajectories for each state and derived signal. These are the same accessors that formula evaluation uses internally when outcomes reference `x1(t)` or `s(t)`.

```julia
if @isdefined(sol) && @isdefined(compiled_de_context)
    accessors = get_de_accessors_builder(model.de.de)(sol, compiled_de_context)

    x1_at_12 = accessors.x1(1.2)
    s_at_12 = accessors.s(1.2)
end
```

## Related APIs

Lower-level access to the DE subsystem is provided by `get_de_states`/`get_de_signals` (enumerate declared states and signals), `get_de_compiler`/`get_de_f!`/`get_de_f` (the compiled ODE function and its context builder), `get_de_accessors_builder` (constructs solution accessors from an ODE solution), and `build_de_params` (assembles ODE parameters; its `tunable` keyword selects which parameters are tunable and accepts `:θ`, `:η`, or `:both`, default `:both`). Full signatures are in the [API reference](../api.md).

## Where to go next

- [@initialDE](initial-de.md) - the next block in a model definition.
- [Model Building overview](index.md) - how the blocks fit together.
- [Model Building API](../api/model-building.md) - full constructor signatures.
- [Quickstart](../quickstart.md) - the whole workflow end to end.
