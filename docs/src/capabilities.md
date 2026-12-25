# Capabilities

NoLimits.jl provides a broad set of modeling, estimation, and diagnostic capabilities for nonlinear mixed-effects analysis. All features listed below are implemented and tested in the current package.

## Modeling

- **Nonlinear mixed-effects models** for longitudinal data, with one or multiple random-effect grouping structures (e.g., subject-level and site-level variability in a single model).
- **Fixed-effects-only models** for settings where random effects are not needed.
- **ODE-based and non-ODE models** within the same modeling framework: algebraic structural models and mechanistic ODE systems share the same specification language.
- **Multiple outcomes** in one model, including mixed outcome types (e.g., continuous and count outcomes jointly).
- **Markov outcome models** in discrete and continuous time, covering both hidden Markov models, where the state is latent and drives an emission distribution (`DiscreteTimeDiscreteStatesHMM`, `ContinuousTimeDiscreteStatesHMM`, and the multivariate `MVDiscreteTimeDiscreteStatesHMM` / `MVContinuousTimeDiscreteStatesHMM`), and observed-state Markov models, where the state itself is the observation (`DiscreteTimeObservedStatesMarkovModel`, `ContinuousTimeObservedStatesMarkovModel`), including coarsed/set-valued observations (`CoarsedObservedStatesMarkovModel`). Dedicated parameter types `ProbabilityVector`, `DiscreteTransitionMatrix`, and `ContinuousTransitionMatrix` provide AD-compatible, automatically constrained representations of initial-state distributions and transition or rate matrices.
- **Censored and truncated observations**: values beyond a limit through [`censored(...)` and `truncated(...)`](model-building/formulas.md#Example:-Censored-and-Truncated-Outcomes) in the observation model. Interval-censored observations need `interval_censored(...)` of CensoredDistributions.jl or an outcome type written by the user.
- **Dosing events**: boluses, infusions, resets, [additional doses and steady state](data-model-construction.md#Steady-State-and-Additional-Doses).
- **Estimated times**: [switching times](model-building/differential-equation.md#Estimated-Switching-Times) in the equations and [delays](model-building/formulas.md#Example:-Estimated-Delay) of the observation, with derivatives.
- **Dependence between rows**: [autocorrelated residuals](model-building/formulas.md#Example:-Autocorrelated-Residuals) with `CAR1` and [recursions over the rows](model-building/formulas.md#Example:-Recursion-over-the-Rows).

## Random-Effects Flexibility

- [Mixture distributions and hidden classes](model-building/random-effects.md#Example:-Mixtures-and-Hidden-Classes) of individuals.
- [Known correlation between the levels](data-model-construction.md#Known-Correlation-Between-Levels), for example of related animals or neighbouring locations.
- Univariate and multivariate random effects.
- Multiple grouping columns, including row-varying non-`primary_id` group membership for models without a `@DifferentialEquation` block.
- Random-effect distributions beyond the Gaussian family: heavy-tailed (`TDist`), skewed (`SkewNormal`), positive-valued (`LogNormal`, `Gamma`), and other distributions from `Distributions.jl`.
- Flow-based random effects via `NormalizingPlanarFlow` for highly flexible latent distributions.
- Random-effect distributions parameterized by covariates, neural networks, soft decision trees, or spline functions - enabling covariate-dependent heterogeneity that goes beyond standard variance models.

## Machine-Learning Integration

- **Neural-network parameter blocks** (`NNParameters`, backed by either a Lux `Chain` or a SimpleChains `SimpleChain`) can be embedded in formulas, ODE dynamics, initial conditions, and random-effect distribution parameterizations. Neural-ODE-style models arise naturally when learned components appear inside `@DifferentialEquation`. The SimpleChains backend is faster and lower-allocation under ForwardDiff (the default AD). Lux and SimpleChains are [optional dependencies](installation.md#Optional-Dependencies), installed and loaded by the user.
- **Soft decision tree parameter blocks** (`SoftTreeParameters`) provide an alternative differentiable function approximator with the same integration points as neural networks.
- **Spline parameter blocks** (`SplineParameters`) for smooth, learnable basis-function expansions.
- All learned components can be used at the population level (fixed effects only) or individualized through full-parameter random effects.

## Covariate Handling

- **Time-varying covariates** that change across observations within an individual.
- **Constant covariates** that are fixed within a grouping level (e.g., baseline age, treatment arm).
- **Dynamic (interpolated) covariates** that provide continuous-time access within ODE integration, with support for eight interpolation methods from `DataInterpolations.jl`.

## Estimation Methods

All methods share one `fit_model` interface, covering mixed-effects, naive-pooled, and
fixed-effects-only models in both frequentist and Bayesian form. The
[decision table](estimation/index.md#Choosing-a-Method) is the canonical list: it gives each
method's assumptions, cost, and output side by side.

## Uncertainty Quantification

- **Wald-based intervals** from Hessian or sandwich covariance estimates.
- **Profile-likelihood intervals** via `LikelihoodProfiler.jl`.
- **Posterior-draw intervals** from MCMC chains or VI variational posteriors (direct or refit).
- A unified `compute_uq` interface across all backends.

## Diagnostics and Visualization

- Fitted-trajectory plots overlaid on observed data.
- Visual predictive checks (VPCs).
- Residual diagnostics: QQ plots, PIT histograms, autocorrelation plots.
- Random-effects diagnostics: marginal density plots, pairwise scatter, standardized EBE distributions.
- Observation-distribution plots showing full predictive distributions at selected data points.
- Uncertainty distribution plots for estimated parameters.
- Multistart objective waterfalls and parameter stability summaries.

## Composability

A defining feature of NoLimits.jl is that the capabilities above are freely composable. A single model can simultaneously use ODE dynamics, multiple learned function approximators, several random-effect grouping levels with non-Gaussian distributions, covariates at different temporal resolutions, and multiple outcome types. These combinations are exercised throughout the test suite.

## Where to go next

- [Quickstart](quickstart.md) - the shortest path from install to a fitted model.
- [Model Building](model-building/index.md) - the specification language behind these capabilities.
- [Tutorials](tutorials/index.md) - each capability in a complete analysis.
