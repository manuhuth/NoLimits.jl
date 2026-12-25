# Precompiling Models

## Why

Every distinct `@Model` block generates code that is specialized to that model, so the
first `fit_model` call in a fresh Julia session pays a compilation cost that can
dominate a small analysis (tens of seconds for an ODE model). That cost can be cached
across sessions by defining the model inside a small user package with a
[PrecompileTools](https://github.com/JuliaLang/PrecompileTools.jl) workload.

This works because the functions NoLimits generates are `RuntimeGeneratedFunction`s
whose *types* are keyed by a content hash of the model expressions. The cached
specializations therefore remain valid in a new session as long as the model text is
unchanged, and since [PR #328](https://github.com/manuhuth/NoLimits.jl/pull/328) the
`Model` type no longer depends on where or how often the block is expanded, with two
exceptions: a model with `@helpers` gets a new type at every expansion, and a model that uses
functions or global variables of the surrounding module is tied to that module. Build such a
model only in the package, as in the recipe below; the same `@Model` block in a script does
not use the stored code.

## Short way: `store_compiled`

`store_compiled` needs Julia 1.11 or newer. After the first fit of a model that you will use again, call

```julia
store_compiled(dm, NoLimits.Laplace())
```

This runs the fit once more in a new Julia process and stores the compiled code. It takes one to several
minutes and needs several GB of memory; a `DataModel` with a few individuals of your data is enough.
From then on, your script loads the code as soon as it reaches the same `@Model` block, without any change
to the script. If you change the model, it compiles as usual.

- Load the packages of your script (such as `CSV`) before you call `store_compiled`, because
  packages that are loaded later can make compiled code invalid. The code is only used in sessions that
  have loaded these packages before `@Model`.
- Julia checks the stored code before each use. After an update of Julia, NoLimits or one of the
  loaded packages it is not used any more; call `store_compiled` again.
- The code is stored for the method, the options and the number of threads of the call.
- The folder `nolimits_code` in the first Julia depot can only be opened by you. It keeps the 20 newest
  entries (20 to 200 MB each), contains no data and may be deleted at any time.
- Models that have a `@helpers` block or use functions or constants of your script cannot be stored. For them, use the recipe below.

## Recipe

Create a package (`Pkg.generate("MyModels")`, then `Pkg.develop(path = "MyModels")` to
use it from your analysis environment) and add `NoLimits`, `DataFrames`,
`Distributions`, and `PrecompileTools` to it with `Pkg.add`.

`MyModels/src/MyModels.jl`:

```julia
module MyModels

using NoLimits, DataFrames, Distributions, PrecompileTools

function build_model()
    m = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ -a * exp(η) * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    return set_solver_config(m; saveat_mode = :saveat)
end

build_dm(df) = DataModel(build_model(), df; primary_id = :ID, time_col = :t)

fit(dm) = fit_model(dm, NoLimits.Laplace(); serialization = NoLimits.EnsembleSerial())

@compile_workload begin
    df = DataFrame(
        ID = repeat(1:6, inner = 3),
        t = repeat([0.0, 1.0, 2.0], 6),
        y = [exp(-0.3 * t) + 0.05 * i / 6 for (i, t) in zip(repeat(1:6, inner = 3), repeat([0.0, 1.0, 2.0], 6))]
    )
    dm = build_dm(df)
    fit(dm)
end

end
```

The workload runs `fit` on a tiny synthetic dataset. What gets cached is the code specialized
to the model and the estimator, so the data values do not matter, but the option types do:
`optim_kwargs = (maxiters = 3,)` would cache another `Laplace` type than the one `fit` uses.
In your analysis:

```julia
using MyModels

dm = MyModels.build_dm(real_df)
res = MyModels.fit(dm)
```

### Standard errors

The first `compute_uq` of a session compiles a lot of code too. If you need standard errors, add
them to the workload by replacing its line `fit(dm)` by

```julia
    res = fit(dm)
    compute_uq(res; method = :wald)
```

and call `compute_uq` with the same options in your analysis. The price is paid when the package is
stored: this takes much longer and needs much more memory, possibly more than a small computer
has.

## What is cached and what is not

- Cached: every estimator and data path the workload exercises, such as `DataModel`
  construction and `fit_model` for that estimator type. Use the same estimator and
  `serialization` types you will use later; a different estimator or option type
  compiles anew on its first call.
- Changing fixed-effect initial values, bounds, or the covariate data does not
  invalidate the cache. Changing any expression inside `@formulas`,
  `@DifferentialEquation`, `@initialDE`, `@preDifferentialEquation`, or a
  `@randomEffects` distribution changes the generated code and triggers recompilation
  of that model. That includes literals, for example `Normal(0.0, 1.0)` to
  `Normal(0.0, 0.7)`.
- Not cached: `MCMC`, `VI`, and `MCEM`/`SAEM` with a Turing sampler define their
  Turing model with `eval` at run time, so it is compiled once per session. The default
  `SaemixMH` sampler of `MCEM` and `SAEM` needs no Turing.

Measured on Julia 1.12 for the small ODE model above with `Laplace`:

| | First fit in a fresh session | Pkgimage size |
| --- | --- | --- |
| Without workload | more than 10 s | - |
| With workload | < 0.5 s | 15 MB |

These times hold for a session in which CSV.jl is not loaded. The next section explains why this
matters.

## CSV.jl and other packages can make stored code useless

If the session also loads CSV.jl, the first fit takes several seconds again, although the model
package has a workload. CSV.jl and the packages it needs add methods to common functions such as
`string`. Stored code that was compiled without knowing these methods may now be wrong, so Julia
discards it and compiles it again. This is called invalidation.

The remedy is to load CSV.jl inside the model package, after NoLimits. Add CSV.jl to `MyModels` with
`Pkg.add`, and replace the `using` line at the top of the module by these two lines:

```julia
using NoLimits, DataFrames, Distributions, PrecompileTools
@recompile_invalidations import CSV
```

The rest of the module stays the same. The order matters: NoLimits first, then CSV.jl. The workload
then runs with CSV.jl loaded, so it stores code that stays valid with CSV.jl.
`@recompile_invalidations` comes from PrecompileTools. It also compiles and stores again the code of
NoLimits that CSV.jl made invalid and that the workload does not call.

In the analysis script, load the model package before CSV.jl:

```julia
using MyModels, CSV, DataFrames

real_df = CSV.read("data.csv", DataFrame)
dm = MyModels.build_dm(real_df)
@time res = MyModels.fit(dm)
```

We measured the first fit of the small model above with `Laplace` (Julia 1.12, 4 threads, a fresh
session each time). With the unchanged recipe and CSV.jl in the session it took a few seconds, and
nearly all of this was recompilation. With the two lines it took well below one second, as fast as
without CSV.jl. If the script loaded CSV.jl before NoLimits and the model package, most of this
gain was lost. For this small model, `import CSV` after NoLimits without the macro was as fast.

Other packages can have the same effect. `@time` shows it: if the first fit reports that a part of
the compilation time "was recompilation", a package that was loaded later has made stored code
invalid. Add this package to the line with the macro in the same way, for example
`@recompile_invalidations import CSV, OtherPackage`.

Do not use this if your sessions do not load CSV.jl or a similar package, or if you keep one Julia
session open for all fits. The remedy has a price: storing the model package takes longer
and needs more disk space, and this is repeated whenever the package or one of its dependencies
changes.

## The workload of NoLimits itself

NoLimits runs a small `Laplace` and a small `SAEM` fit while it is precompiled. This makes the
first fit of every session faster, but needs about 5.5 GB of memory. To switch it off, for
example on a small machine, put this in the `LocalPreferences.toml` next to the
`Project.toml` of your environment:

```toml
[NoLimits]
precompile_workload = false
```

## Tips

- Keep model packages small, ideally one package per model family, so editing one model
  only re-precompiles that package.
- [`save_fit`/`load_fit`](saving-and-loading.md) complement this: the fit result carries
  the numbers, the model package supplies the code.
- `get_source(model)` returns the stored block expressions, which is a convenient
  starting point for generating such a package from a model you already have.
