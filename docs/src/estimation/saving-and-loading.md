# Saving and Loading Fit Results

Fit results can be persisted to disk using `save_fit` and reloaded with `load_fit`. Results are stored as [JLD2](https://github.com/JuliaIO/JLD2.jl) files. Because the `DataModel` contains runtime-generated closures (from the `@Model` macro) that cannot be serialized, these are stripped on save and must be reconstructed on load. All numerical content - parameters, objectives, chains, empirical Bayes modes - is preserved exactly. Reconstructing the model in a new session recompiles the generated code; see [Precompiling Models](precompiling-models.md) for how to cache that compilation across sessions.

!!! note "JLD2 is an optional dependency"
    NoLimits uses a package extension to read and write JLD2 files. Install JLD2 with
    `using Pkg; Pkg.add("JLD2")` once, then run `using JLD2` alongside
    `using NoLimits`. Calling either function without it raises an error saying so.

## Basic Usage

```julia
using NoLimits
using JLD2          # enables save_fit / load_fit

res = fit_model(dm, NoLimits.Laplace())

# Save to disk
save_fit("my_fit.jld2", res)

# Load in the same session - supply dm so RE/plotting accessors work
res2 = load_fit("my_fit.jld2"; dm=dm)

get_params(res2; scale=:untransformed)
get_random_effects(res2)
```

Results can be loaded without a DataModel. Accessors such as `get_random_effects` and `get_loglikelihood` require one.

## Reloading in a New Session

Pass `include_data=true` to embed the original `DataFrame` and `DataModelConfig` in the file. When loading, only the `model` is then required - the `DataModel` is reconstructed automatically.

```julia
# Save with data embedded
save_fit("my_fit.jld2", res; include_data=true)

# --- new Julia session ---
include("model.jl")          # defines build_model(...)
model = build_model(...)

res2 = load_fit("my_fit.jld2"; model=model)
dm2  = get_data_model(res2)  # reconstructed from saved DataFrame

get_params(res2; scale=:untransformed)
get_random_effects(res2)
```

A supplied `dm` takes precedence over the saved `DataFrame`. Use the DataModel from the original fit. On load, NoLimits checks the fixed-effect names, the batch count when EB modes are available, and the ID column, time column, and individual IDs when the file includes data.

## Multistart Results

`save_fit` and `load_fit` work identically for `MultistartFitResult`. All individual run results are preserved.

```julia
# Start values are drawn from the fixed-effect priors; for parameters without a prior,
# pass sampling distributions with `dists=(; name=Distribution, ...)`.
ms = NoLimits.Multistart(n_draws_requested=10, n_draws_used=4)
res_ms = fit_model(ms, dm, NoLimits.Laplace())
save_fit("multistart.jld2", res_ms; include_data=true)

# --- new Julia session ---
model   = build_model(...)
res_ms2 = load_fit("multistart.jld2"; model=model)

best = get_multistart_best(res_ms2)
get_params(best; scale=:untransformed)
plot_multistart_waterfall(res_ms2)
```

Note: `get_multistart_errors` returns `Vector{String}` after loading rather than `Vector{Exception}`, since exception objects are not serializable.

## What Is Preserved

| Accessor | After loading |
| --- | --- |
| `get_params`, `get_objective`, `get_converged`, `get_iterations` | Fully preserved |
| `get_chain` (MCMC) | Fully preserved |
| `get_random_effects`, `get_loglikelihood`, plots that need data | Require a DataModel. Pass `dm` or load a file saved with `include_data=true` using `model`. |
| `compute_uq` (default method) | Requires a DataModel. Supports Wald UQ for MLE and VEM and posterior UQ for MCMC and VI. Refit with the original method for other fits. |
| `get_raw` | Returns `nothing` - the optimization solver cache is not serializable |
| `get_sampler` (MCMC) | Returns a `_SavedSamplerStub` recording the sampler kind (`:nuts`, `:mh`, …) |
| `get_multistart_errors` | `Vector{String}` instead of `Vector{Exception}` |
| `plot_em_trajectories` (SAEM/MCEM) | Works when the fit was run with `store_diagnostics=true`: the stored Q-function and parameter histories are part of the saved notes |

`save_fit` warns when it omits an `extra_objective` function. Refit with the original function to recompute Wald uncertainty for such fits.

## API

```julia
save_fit(path, res; include_data=false) -> path::String
load_fit(path; model=nothing, dm=nothing) -> FitResult or MultistartFitResult
```

## Where to go next

- [Choosing a method](index.md#Choosing-a-Method) - how this compares with the alternatives.
- [Uncertainty Quantification](../uncertainty-quantification/index.md) - standard errors and intervals for a fit.
- [Troubleshooting](../troubleshooting.md) - when a fit fails or does not converge.
