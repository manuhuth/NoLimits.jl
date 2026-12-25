# Troubleshooting

What to do when a fit fails, stalls, or returns something implausible. Each entry names the
symptom first, so you can scan for yours.

## `get_converged(res)` is `false`

`get_converged` reports how the optimizer stopped, corrected by checks at the returned point
(for `Laplace` and `FOCEI` the criterion is in the [`Laplace`](@ref) docstring). It is not a
statement about the quality of the fit: a fit can stop at `maxiters` with perfectly usable
estimates, and a fit can report success at a poor local optimum. Treat it as one signal among
several, never as a gate.

Check, in this order:

1. `get_objective(res)` - is it finite and better than at the starting values?
2. `NoLimits.summarize(res)` - do the estimates sit on a bound, or at an implausible order of magnitude?
3. `plot_fits(res)` - do the predictions track the data? A picture settles most of these questions faster than any number.

```julia
get_objective(res)              # finite, and better than at the starting values?
NoLimits.summarize(res)         # estimates on a bound, or implausible in magnitude?
plot_fits(res)                  # do the predictions track the data?
```

If the optimizer simply ran out of budget, raise it:

```julia
res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (; maxiters = 5000)))
```

## The fit stops at a poor optimum

Nonlinear mixed-effects objectives are routinely multimodal. Two remedies, cheapest first:

- **Warm-start from a pooled fit** - a fast naive-pooled fit hands its estimates to the real
  estimator. See [Pooled / PooledMap](estimation/pooled.md).

  ```julia
  res = fit_model(dm, NoLimits.Laplace(); pooled_init = true)
  ```

  The pre-fit can itself end in a local optimum of its own objective, for example the
  flip-flop mirror of an oral absorption model, so compare the result with a fit without
  `pooled_init` (see [Use as a Warm Start](estimation/pooled.md#Use-as-a-Warm-Start)).

- **Search from several starting points** - see [Multistart](estimation/multistart.md).

  ```julia
  ms = NoLimits.Multistart(; dists = (; A0 = LogNormal(log(10.0), 0.5)), n_draws_requested = 12, n_draws_used = 6)
  res = fit_model(ms, dm, NoLimits.Laplace())
  ```

Poor scaling is the other common cause. Parameters that differ by many orders of magnitude make
the objective badly conditioned; declare them with `scale = :log` in `@fixedEffects` so the
optimizer works on a comparable scale.

## The objective is `NaN` or `-Inf`

Usually the model was evaluated somewhere it is not defined: a negative variance, a `log` of a
non-positive prediction, or an ODE solve that failed. Fixes:

- Constrain the parameter with `scale = :log` (or model bounds) instead of letting the optimizer
  step into the invalid region.
- Guard the formula itself, for example with a softplus on a quantity that must stay positive.
- Where the objective is finite and only its gradient is `NaN`, such a point is treated as
  infeasible and the default optimizer stops there. `Laplace(; nan_recovery = :fd)` uses a
  finite-difference gradient at that point instead (`FOCEI` does not take the option). A
  frequent source is a nested derivative that multiplies an infinite factor by a zero
  derivative. `a^b` in `@formulas` and `@helpers` is protected against this for a base
  that is zero with zero derivatives; for other functions, ForwardDiff's `nansafe_mode`
  preference removes this class of `NaN`.

## Laplace or FOCEI reports a non-positive-definite Hessian

The Laplace approximation needs a positive-definite negative Hessian `-H` of the log-joint at
the empirical-Bayes mode. In the marginal objective a batch whose `-H` is not positive definite
without jitter scores `-Inf`, and the outer optimizer backtracks away from that parameter value;
no jitter is added there, because a jitter in the factor would bias `log det(-H)` and make the
analytic gradient inconsistent with the objective. The jitter options `jitter`, `max_tries`,
`jitter_growth`, `adaptive_jitter` and `jitter_scale` (see [Laplace](estimation/laplace.md)
for the shipped defaults) act only in the inner Newton steps and in helper paths (the
method-developer API, the exact Hessian of FOCEI, the post-fit quadrature), so changing them does
not change the marginal objective:

```julia
res = fit_model(dm, NoLimits.Laplace(; jitter = 1.0e-5, max_tries = 10, jitter_growth = 20.0))
```

Persistent non-positive-definiteness is usually a modeling signal rather than a numerical one:
the model is close to unidentified in the random effects at those parameter values. Reducing the
number of random effects, or fixing one of them with `constants_re`, is often the real fix.

## The ODE solver fails or the fit is very slow

- **Stiffness.** By default, NoLimits solves with `Tsit5()` and repeats a failed solve with
  `AutoTsit5(Rodas5P(); dtfac = 1)`, which switches to a stiff method when the problem needs it.
  A model that is stiff at the start values declared in `@fixedEffects` uses this pair
  directly. Name it as `alg` if the model is stiff only at other values. To pick a different
  solver, as in the
  [Neural Differential Equations](tutorials/mixed-effects-nn-saem.md) tutorial, pass it with the
  solver tolerances in `kwargs`:

  ```julia
  model = set_solver_config(model; alg = AutoTsit5(Rosenbrock23(); dtfac = 1), kwargs = (; abstol = 1.0e-6, reltol = 1.0e-6))
  ```

  Each keyword call rebuilds the whole solver configuration from the defaults, so pass every
  setting you want (`alg`, `kwargs`, `saveat_mode`, ...) in one call.
- **Solves that fail only far from the optimum.** A fast non-stiff method with a step budget
  can be combined with a stiff fallback that re-solves only the failed solves:

  ```julia
  model = set_solver_config(model; alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P(); dtfac = 1),
                            kwargs = (; maxiters = 10^4, abstol = 1.0e-8, reltol = 1.0e-8))
  ```

  The first attempt fails silently; only a failed fallback solve gives the -Inf warning.
  Solves that are stiff from the start skip the first attempt (`stiffness_check = 2.0e4`, the
  default): when the spectral radius ρ of the state Jacobian ∂f/∂u at the initial state, times
  the integration interval, exceeds the threshold, the fallback solves directly. For gradient
  (ForwardDiff) solves that pass this test, a Float64 solve with `alg` decides first, so a
  failing attempt is never run with dual numbers. `stiffness_check = nothing` restores the
  plain retry.
- **Tolerances.** Tight `abstol`/`reltol` on an ODE model dominates the runtime. Loosen them
  through `set_solver_config(model; kwargs = (; abstol, reltol))` while exploring, then tighten
  for the final fit.
- **Parallelism.** Evaluate individuals in parallel, and start Julia with `-t auto`:

  ```julia
  res = fit_model(dm, NoLimits.Laplace(); serialization = SciMLBase.EnsembleThreads())
  ```

  `NoLimits.EnsembleThreads()` is the same object and works without loading SciMLBase.
  On a machine with many cores, `-t auto` can be too many threads for one fit, see
  [More threads do not make the fit faster](#More-threads-do-not-make-the-fit-faster).
- **Method cost.** `MCEM` is the most expensive of the mixed-effects methods; `SAEM` reaches a
  comparable answer for far less work on most models. See
  [Choosing a method](estimation/index.md#Choosing-a-Method).

## More threads do not make the fit faster

With `serialization = NoLimits.EnsembleThreads()` the threads of one Julia process share the
individuals of a fit. This helps up to a point. With more than about 16 threads, the same fit can
take longer than with 16, even with thousands of individuals. This was seen in test runs of
`Laplace` and `FOCEI` with Julia 1.12; other models, machines and Julia versions can behave
differently. There are two reasons:

- **Garbage collection.** This is the step in which Julia frees memory that is no longer used.
  The computing threads wait during most of it. By default Julia uses as many threads for
  the collection as for the computation, and with many threads the collection itself gets slower.
  Models with an ordinary differential equation (ODE) are affected most, because each solve
  needs new memory.
- **The matrix library.** Julia passes matrix factorizations to the library OpenBLAS. In
  Julia 1.12, OpenBLAS takes one global lock in every Cholesky factorization, even for a 3 × 3
  matrix. Only one thread at a time can hold this lock. `Laplace` and `FOCEI` factorize a small
  matrix for every individual, again and again, so many threads wait for each other. Models with an
  explicit formula are affected most, because the rest of their work is short. Setting OpenBLAS to
  one thread does not remove the lock.

**Compare thread counts first.** Start Julia with 8 and with 16 threads and time the second fit.
The first one also contains compilation:

```julia
fit_model(dm, NoLimits.Laplace(); serialization = NoLimits.EnsembleThreads())         # compiles
@time fit_model(dm, NoLimits.Laplace(); serialization = NoLimits.EnsembleThreads())   # time and "gc time"
```

**Use fewer threads for the garbage collection.** If `@time` reports a large share of `gc time`
and you want to use many threads (about 48 or more) for one fit, start Julia with

```bash
julia --threads=48 --gcthreads=8,1 my_fit.jl
```

Then 8 threads search for unused memory, and 1 more thread frees it while the fit goes on. The
option does not change the estimates. It has to be set when Julia starts. With 16 threads or
fewer, expect little or no gain. The option does not remove the lock of the matrix library.

**Run several fits as separate processes.** For several data sets, starting points or models,
several processes with few threads each usually use a large machine better than one process with
many threads, because each process has its own garbage collection and its own lock. This example fits one
model to several data sets. `MyModels` is the model package from
[Precompiling Models](estimation/precompiling-models.md), so the processes do not have to compile
the whole model again:

```julia
using Distributed
addprocs(4; exeflags = "--threads=8")          # 4 processes with 8 threads each

@everywhere using MyModels, NoLimits

@everywhere function fit_one(df)
    dm = MyModels.build_dm(df)
    res = fit_model(dm, NoLimits.Laplace(); serialization = NoLimits.EnsembleThreads())
    return (;
        objective = get_objective(res),
        converged = get_converged(res),
        params = NoLimits.get_params(res; scale = :untransformed),
    )
end

results = pmap(fit_one, data_sets)             # one data frame per fit
rmprocs(workers())
```

Processes times threads should not exceed the number of cores. `fit_one` returns only the numbers
that are needed, because everything it returns is copied between the processes.

Do not use separate processes in these cases:

- **Short fits.** Every process first loads NoLimits and compiles what is not stored. For a few
  short fits this takes longer than the fits.
- **Little memory.** Every process holds its own copy of the packages and of its data.
- **One single fit.** NoLimits cannot spread one fit over several processes:
  `serialization = EnsembleDistributed()` raises an error.

## An error names a package I have not installed

Plotting, Turing-based estimation, JLD2 serialization, profile-likelihood UQ, and several other
features live in package extensions. Calling one without its package raises an error that names
exactly what to install. Add it once with `Pkg.add`, then `using` it. The full list is in
[Optional Dependencies](installation.md#Optional-Dependencies).

## Between-subject variance collapses towards zero

An `omega` estimate at the lower edge of its range means the data do not support the random
effect at that level: too few individuals, too few observations per individual, or a random
effect that is not identifiable given the structural model. Refit without that random effect and
compare objectives before concluding that the variance is genuinely small.

## The same fit gives slightly different numbers

Per-individual quantities are bitwise reproducible; the population objective is reproducible only
up to floating-point summation order, and the fitted parameters only up to the conditioning of the
problem. [Reproducibility and Individual Order](estimation/reproducibility.md) gives the measured
magnitudes and the tolerances to use when comparing fits.

## Still stuck

Open an issue at [github.com/manuhuth/NoLimits.jl](https://github.com/manuhuth/NoLimits.jl/issues)
with the model definition, a minimal data frame that reproduces the problem, and the output of:

```julia
NoLimits.summarize(dm)
```
