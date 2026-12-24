<p align="center">
  <img src="docs/src/assets/logo.png" width="200" alt="NoLimits.jl logo"/>
</p>

<h1 align="center">NoLimits.jl</h1>

<p align="center">
  <strong>NoLimits</strong> stands for <strong>NO</strong>n <strong>LI</strong>near <strong>MI</strong>xed effec<strong>TS</strong>.
</p>

<p align="center">
  <em>Nonlinear mixed-effects modeling for longitudinal data: mechanistic ODEs, Markov models,<br/>
  differentiable machine learning components, and frequentist and Bayesian estimation,<br/>
  composed in one framework and fit through one interface.</em>
</p>

<p align="center">
  <a href="https://github.com/manuhuth/NoLimits.jl/actions/workflows/CI.yml">
    <img src="https://github.com/manuhuth/NoLimits.jl/actions/workflows/CI.yml/badge.svg?branch=main" alt="CI"/>
  </a>
  <a href="https://manuhuth.github.io/NoLimits.jl/dev/">
    <img src="https://img.shields.io/badge/docs-dev-blue.svg" alt="Documentation"/>
  </a>
  <a href="https://manuhuth.github.io/NoLimits.jl/stable/">
    <img src="https://img.shields.io/badge/docs-stable-blue.svg" alt="Documentation (stable)"/>
  </a>
  <a href="https://codecov.io/gh/manuhuth/NoLimits.jl">
    <img src="https://codecov.io/gh/manuhuth/NoLimits.jl/branch/main/graph/badge.svg" alt="Coverage"/>
  </a>
  <a href="https://github.com/JuliaTesting/Aqua.jl">
    <img src="https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg" alt="Aqua QA"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"/>
  </a>
  <a href="https://julialang.org">
    <img src="https://img.shields.io/badge/Julia-1.10%2B-9558B2.svg?logo=julia&logoColor=white" alt="Julia 1.10+"/>
  </a>
  <a href="https://www.repostatus.org/#active">
    <img src="https://www.repostatus.org/badges/latest/active.svg" alt="Project Status: Active"/>
  </a>
</p>

NoLimits.jl is an open-source framework for building, estimating, and diagnosing hierarchical
models of longitudinal data, aimed at life-science applications such as pharmacometrics and
systems biology where population variability and mechanistic dynamics must be modeled together.
It is developed and maintained by the
[Hasenauer Lab](https://www.mathematics-and-life-sciences.uni-bonn.de/en/research/hasenauer-group)
at the University of Bonn, with
[Manuel Huth](https://www.mathematics-and-life-sciences.uni-bonn.de/en/group-members/people/hasenauer-group-members/manuel-huth)
as lead developer.

## Why NoLimits.jl?

Nonlinear mixed-effects (NLME) models are the standard tool for longitudinal analysis in the
biomedical sciences, but existing software forces trade-offs between *expressiveness*,
*estimation flexibility*, and *machine-learning integration*: mechanistic ODE tools rarely
support latent-state outcomes or learned components, general mixed-effects packages do not
handle ODE systems, and probabilistic programming languages leave the NLME machinery to the user.

NoLimits.jl provides a single, composable modeling language in which mechanistic structure,
learned components, flexible random-effect distributions, and diverse outcome types coexist in
one specification, and can be estimated with several inference paradigms without rewriting the
model. It is built for mixed-effects models but works equally for fixed-effects-only analysis.

## Key Features

### Composable model specification

A model is assembled from freely composable blocks: a structural model (algebraic functions,
ODE systems via OrdinaryDiffEq.jl, and derived signals); differentiable machine-learning
components (neural networks, soft decision trees, B-splines) embeddable in formulas, ODE
right-hand sides, initial conditions, or random-effect distributions; univariate and
multivariate random effects over multiple grouping structures (e.g. subject and site) with
Gaussian, non-Gaussian, or normalizing-flow distributions; outcomes from any `Distributions.jl`
family as well as observed-state and hidden Markov models; time-varying, constant, and
interpolated covariates; and likelihood-based handling of missing and censored data. A single
model can use all of these at once.

### One model, many estimators

Every method shares a single `fit_model` interface, so inference paradigms can be compared
directly on the same model and dataset without rewriting it.

| Inference paradigm | Methods |
|---|---|
| **Fixed effects** | MLE, MAP, MCMC, VI |
| **Mixed effects** | Laplace, FOCEI, GHQuadrature, MCEM, SAEM, MCEMMAP, SAEMMAP, VEM, BayesVEM, MCMC |
| **Pooled (mixed effects)** | Pooled, PooledMap |
| **Cross-method** | Multistart, [MiniBatch](https://manuhuth.github.io/NoLimits.jl/dev/estimation/minibatch) |

### Uncertainty quantification

A unified `compute_uq` interface exposes:

- Wald intervals (Hessian or sandwich covariance)
- Profile-likelihood intervals (LikelihoodProfiler.jl)
- Posterior intervals from MCMC chains or VI variational posteriors

### Diagnostics and visualization

Visual predictive checks (VPCs); residual diagnostics (QQ, PIT, ACF); random-effects
distribution diagnostics; observation-level predictive plots; UQ parameter distributions; and
cross-validation with principled random-effects predictions for seen and unseen individuals.

### Also included

- [Cross-validation](https://manuhuth.github.io/NoLimits.jl/dev/estimation/cv) (`cross_validate`), simulation and prediction ([`simulate_data`, `predict`](https://manuhuth.github.io/NoLimits.jl/dev/api/uncertainty))
- [Dosing and event columns](https://manuhuth.github.io/NoLimits.jl/dev/data-model-construction) and closed-form linear ODEs ([`@DifferentialEquation`](https://manuhuth.github.io/NoLimits.jl/dev/model-building/differential-equation))
- [Copulas](https://manuhuth.github.io/NoLimits.jl/dev/model-building/copulas), [count](https://manuhuth.github.io/NoLimits.jl/dev/tutorials/mixed-effects-seizure-counts-poisson-nb-mcem) and multi-outcome models

See [Capabilities](https://manuhuth.github.io/NoLimits.jl/dev/capabilities) for the complete list.

## Installation

NoLimits.jl supports Julia 1.10 (the current LTS), 1.11, and 1.12. It is registered in the Julia General Registry, so
you can install it with:

```julia
using Pkg
Pkg.add("NoLimits")
```

or from the REPL package mode (press `]`):

```
pkg> add NoLimits
```

To install the latest development version directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/manuhuth/NoLimits.jl")
```

### Optional dependencies

Model building, the likelihood-based estimation methods and cross-validation work with the
packages above. Several features are kept out of the default install so they do not slow
down loading or enlarge every environment. Each lives in a package extension: install the
package and `using` it alongside NoLimits, and the feature appears.

| Feature | Load |
|---|---|
| All plotting (`plot_fits`, `plot_vpc`, `plot_residuals`, ...) | `CairoMakie` (or any Makie backend) and `AlgebraOfGraphics` |
| Neural networks in models (`NNParameters`) | `Lux`, or `SimpleChains` |
| Saving and loading fits (`save_fit`, `load_fit`) | `JLD2` |
| Bayesian sampling and variational inference (`MCMC`, `VI`, chain-based UQ, Turing samplers in `SAEM`/`MCEM`) | `Turing` |
| Profile-likelihood UQ (`compute_uq(...; method=:profile)`) | `LikelihoodProfiler` and `OptimizationNLopt` |
| LaTeX equations (`show_equations(...; latex=true)`) | `Latexify` |
| Bundled example data (`load_warfarin_from_monolix`) | `CSV` |
| Copula random effects (`Copulas.SklarDist`) | `Copulas` |
| Reverse-mode AD through an ODE (`AutoEnzyme`) | `SciMLSensitivity` |

Calling one of these without its package raises an error naming exactly what to install, so
nothing fails silently. For example:

```julia
julia> save_fit("fit.jld2", res)
ERROR: save_fit requires JLD2.jl, which NoLimits declares as an optional dependency
and therefore does not install or load for you.

    using Pkg; Pkg.add(["JLD2"])
    using JLD2
```

## Quickstart

This example fits an exponential-decay model with a subject-level random intercept by Laplace
approximation. The snippet is self-contained: copy it into a Julia session and run.

```julia
using NoLimits, DataFrames, Distributions, CairoMakie, AlgebraOfGraphics

model = @Model begin
    @fixedEffects begin
        A0    = RealNumber(10.0, scale=:log)   # population baseline
        k     = RealNumber(0.5,  scale=:log)   # population decay rate
        omega = RealNumber(0.3,  scale=:log)   # between-subject SD
        sigma = RealNumber(0.5,  scale=:log)   # residual SD
    end

    @covariates begin
        time = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, omega); column=:ID)
    end

    @formulas begin
        pred = A0 * exp(eta) * exp(-k * time)
        y ~ Normal(pred, sigma)
    end
end

df = DataFrame(
    ID   = repeat([:s1, :s2, :s3, :s4], inner=4),
    time = repeat([0.0, 1.0, 2.0, 4.0], outer=4),
    y    = [10.2, 6.1, 3.6, 1.4, 12.5, 7.8, 4.9, 1.9,
             8.1, 4.9, 3.0, 1.1, 11.0, 6.5, 4.1, 1.6],
)

dm  = DataModel(model, df; primary_id=:ID, time_col=:time)
res = fit_model(dm, NoLimits.Laplace())

get_params(res; scale=:untransformed)   # population estimates
get_random_effects(res)                 # per-subject effects
compute_uq(res; method=:wald)           # uncertainty
plot_fits(res)                          # fit vs. data
```

Swapping the estimator is a one-line change: `fit_model(dm, SAEM())` and `fit_model(dm, MCEM())`
fit the *same* model. `fit_model(dm, MCMC())` (with `import Turing`) additionally needs a prior on each
fixed effect, e.g. `RealNumber(10.0, scale=:log, prior=LogNormal(log(10.0), 1.0))`. More examples (neural-ODE models, Markov-model
outcomes, normalizing-flow random effects, count outcomes, censored data, and multi-method
comparison) are in the [Tutorials](https://manuhuth.github.io/NoLimits.jl/dev/tutorials/mixed-effects-multiple-methods).

## R and Python interfaces

NoLimits is fully usable from R and Python. Two thin wrapper packages,
[NoLimitsR](https://github.com/manuhuth/NoLimitsR) and
[NoLimitsPy](https://github.com/manuhuth/NoLimitsPy), expose every exported NoLimits.jl name
dynamically, so there is no per-function glue code and new features are available as soon as
the Julia package is updated. Models are written as strings, native data frames go straight
into `DataModel`, and results come back as `data.frame`s or pandas `DataFrame`s.

```r
remotes::install_github("manuhuth/NoLimitsR"); NoLimitsR::install_nolimits()
nl <- NoLimitsR::nolimits()
dm <- nl$DataModel(nl_model(model_string), nl_data(df),
                   primary_id = "ID", time_col = "time")
res <- nl$fit_model(dm, nl$Laplace())
head(nl_collect(nl$predict(res, nl_data(df))))
```

```python
# pip install git+https://github.com/manuhuth/NoLimitsPy.git
import NoLimitsPy as nl
dm = nl.DataModel(nl.model(model_string), df,
                  primary_id="ID", time_col="time")
res = nl.fit_model(dm, nl.Laplace())
print(nl.collect(nl.predict(res, df)).head())
```

See the
[Using NoLimits from R and Python](https://manuhuth.github.io/NoLimits.jl/dev/tutorials/r-and-python)
tutorial for installation, the full quickstart in both languages, and how Julia concepts such as
Symbols and NamedTuples map onto native R and Python ones.

## Federated learning (experimental)

NoLimits exposes per-site [MCEM and SAEM primitives](https://manuhuth.github.io/NoLimits.jl/dev/method-developer-api) (`mcem_*`, `saem_*`) for federated estimation, where several sites fit one shared model without pooling their data. [NoLimitsFlowerDemo](https://github.com/manuhuth/NoLimitsFlowerDemo) is a public showcase that runs this over [Flower](https://flower.ai), matches the equivalent pooled fit, and adds optional secure aggregation and differential privacy. It is under active development and not yet a released package, so its interfaces may change.

## Built on the Julia ecosystem

NoLimits.jl builds directly on established Julia packages, so their interfaces stay familiar:
[OrdinaryDiffEq.jl](https://github.com/SciML/OrdinaryDiffEq.jl) for ODE solving,
[Distributions.jl](https://github.com/JuliaStats/Distributions.jl) for outcome and random-effect
distributions, [Turing.jl](https://github.com/TuringLang/Turing.jl) for MCMC and variational
inference, [Lux.jl](https://github.com/LuxDL/Lux.jl) and
[SimpleChains.jl](https://github.com/PumasAI/SimpleChains.jl) for neural-network components,
[ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl) for automatic differentiation, and
[Optimization.jl](https://github.com/SciML/Optimization.jl) for optimization, among others.

## Documentation

Full documentation is hosted at **[manuhuth.github.io/NoLimits.jl](https://manuhuth.github.io/NoLimits.jl/dev/)**.

| Start here | |
|---|---|
| [Installation](https://manuhuth.github.io/NoLimits.jl/dev/installation) · [Quickstart](https://manuhuth.github.io/NoLimits.jl/dev/quickstart) | Get up and running |
| [Capabilities](https://manuhuth.github.io/NoLimits.jl/dev/capabilities) | A concise overview of what the package can do |
| [NLME Methodology](https://manuhuth.github.io/NoLimits.jl/dev/nlme-methodology) | The mathematical foundations |
| [Model Building](https://manuhuth.github.io/NoLimits.jl/dev/model-building/) · [Estimation](https://manuhuth.github.io/NoLimits.jl/dev/estimation/) · [Uncertainty Quantification](https://manuhuth.github.io/NoLimits.jl/dev/uncertainty-quantification/) | Reference guides |
| [Tutorials](https://manuhuth.github.io/NoLimits.jl/dev/tutorials/mixed-effects-multiple-methods) | Hands-on, end-to-end examples |
| [API](https://manuhuth.github.io/NoLimits.jl/dev/api) | Full function reference |
| [Coming from NONMEM / Monolix / nlmixr2](https://manuhuth.github.io/NoLimits.jl/dev/coming-from-nonmem) · [Troubleshooting](https://manuhuth.github.io/NoLimits.jl/dev/troubleshooting) | Migration and common problems |
| [Method-Developer API](https://manuhuth.github.io/NoLimits.jl/dev/method-developer-api) | Primitives for building custom estimators |

## Getting help & contributing

- **Questions and ideas**: open a [GitHub Discussion](https://github.com/manuhuth/NoLimits.jl/discussions).
- **Bugs and feature requests**: open an [issue](https://github.com/manuhuth/NoLimits.jl/issues);
  a minimal reproducible example helps enormously.
- **Contributions** are welcome. See the
  [How to Contribute](https://manuhuth.github.io/NoLimits.jl/dev/how-to-contribute) and
  [Developers Guide](https://manuhuth.github.io/NoLimits.jl/dev/developers-guide) pages before
  opening a pull request.

## Citation

If you use NoLimits.jl in published work, please cite the paper. GitHub's **"Cite this repository"**
button (from [`CITATION.cff`](CITATION.cff)) provides APA and BibTeX exports:

```bibtex
@misc{huth2026nolimits,
  title         = {{NoLimits.jl}: Flexible and Composable Nonlinear Mixed-Effects Modeling in Julia},
  author        = {Huth, Manuel and Arruda, Jonas and Schmid, Nina and Gusinow, Roy and Wieland, Vincent and Peiter, Clemens and Hasenauer, Jan},
  year          = {2026},
  eprint        = {2606.24427},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/2606.24427}
}
```

## Development and AI assistance

NoLimits.jl was developed with substantial assistance from large language models, primarily
Anthropic's Claude (via Claude Code) and OpenAI's Codex, for code generation, refactoring, test authoring, and
documentation. All contributions were reviewed, tested, and are understood by the maintainers,
who take full responsibility for the package - disclosed per the Julia General Registry's
guidance on AI-assisted packages.

## License

NoLimits.jl is released under the MIT License. See [LICENSE](LICENSE) for details.
