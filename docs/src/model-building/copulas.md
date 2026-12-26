# Copula Distributions

[Copulas.jl](https://github.com/lrnv/Copulas.jl) separates a multivariate distribution into its marginals and the dependence structure linking them. A `SklarDist(copula, marginals)` behaves as an ordinary `Distributions.jl` multivariate distribution, so NoLimits accepts one in either of the two places a distribution can appear: as a random-effect distribution in `@randomEffects`, and as an outcome distribution in `@formulas`.

Both require `Copulas` to be loaded alongside NoLimits, since it is an optional dependency:

```julia
using Pkg; Pkg.add("Copulas")
using NoLimits, Copulas, Distributions, DataFrames, Random
```

## Copula as a Random-Effect Distribution

Multivariate random effects are usually given an `MvNormal`, which forces both the marginals and the dependence to be Gaussian. A copula decouples the two: below, the two random effects keep Normal marginals whose means are estimated, while a Clayton copula imposes lower-tail dependence, so subjects low in one effect tend to be low in the other more strongly than a Gaussian correlation would allow.

```julia
model = @Model begin
    @fixedEffects begin
        mu1 = RealNumber(0.2; prior=Normal(0.0, 2.0))
        mu2 = RealNumber(-0.3; prior=Normal(0.0, 2.0))
        s = RealNumber(0.7; scale=:log, prior=LogNormal(0.0, 1.0))
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        D = RandomEffect(
            Copulas.SklarDist(Copulas.ClaytonCopula(2, 3.0),
                (Normal(mu1, 0.9), Normal(mu2, 0.6)));
            column=:ID)
    end

    @formulas begin
        y ~ Normal(D[1] + 0.5 * D[2], s)
    end
end
```

`D` is a two-element random effect and is indexed as `D[1]`, `D[2]` exactly like an `MvNormal` one. The copula parameter can be estimated too: declare it as a fixed effect on the log scale and pass it in, as `thc` does in the outcome example below.

!!! note "Resolution of Copulas names in `@randomEffects`"
    Names in a random-effect distribution, such as `SklarDist` and `ClaytonCopula`, are resolved in the module that calls the macro, at macro expansion. The bare names therefore work when `using Copulas` precedes the model definition in that module. A name that is not defined in that module at expansion is looked up in NoLimits, which does not provide the Copulas names, and the distribution cannot be built. The qualified forms `Copulas.SklarDist` and `Copulas.ClaytonCopula` need only the name `Copulas` in the calling module. The outcome example below uses the short names in `@formulas`.

Estimation works with `Laplace`, `GHQuadrature`, `Pooled`, `MCMC` and the other random-effects methods. Three internals are worth knowing about, because they are what makes the marginals matter more than the copula itself:

- `GHQuadrature` centers its quadrature nodes at the empirical Bayes mode when all marginals are supported on the whole real line; otherwise it transports them through the marginal quantile functions and centers them at the mode in that reference space. `MCMC` samples in a product-of-marginals base space. Both read the marginals out of the `SklarDist` through the `NoLimits._re_marginals` hook that the `Copulas` extension provides.
- `Pooled` plugs the random effect in at its mean. A copula never shifts its marginals, so the marginal means are the exact plug-in value; `get_notes(res).plugin.D` reports `:mean` rather than a Monte Carlo fallback.
- `get_random_effects` returns one column per dimension, here `D_1` and `D_2`.

The copula density takes the marginal cdfs, so estimation needs marginals whose cdf has derivatives. `Normal`, `LogNormal`, `LogitNormal`, `Gamma`, `Beta`, `TDist`, `Weibull`, `Logistic`, `Cauchy`, `Gumbel` and shifted or scaled versions of them work, for random effects and for outcomes. `Chisq`, `Erlang`, `InverseGamma`, `FDist` and `SkewNormal` do not; write `Chisq(ν)` as `Gamma(ν / 2, 2)` and `Erlang(k, θ)` as `Gamma(k, θ)`. Turing's `NUTS`, the default sampler of `MCMC`, stops with a `MethodError` in Bijectors for shifted or scaled `LogNormal`, `Gamma` and `Weibull` random effects, also without a copula; put the shift and the scale into `@formulas` instead. `Exponential`, `Uniform` and `truncated` marginals of a random effect can have modes on the edge of their support, for which `Laplace` and `FOCEI` have [no correction in multivariate distributions](../estimation/laplace.md#Modes-on-the-Support-Edge).

### Simulating from the Model and Fitting It

A quick check that a copula random effect is wired up correctly is to simulate from the model at known values and fit the result back. Declare the model at the values you want to treat as truth, build a `DataModel` over a template frame with the intended design, and let `simulate_data_model` return a new `DataModel` carrying simulated outcomes:

```julia
truth_model = @Model begin
    @fixedEffects begin
        mu1 = RealNumber(0.8)
        mu2 = RealNumber(-0.5)
        s = RealNumber(0.4; scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        D = RandomEffect(
            Copulas.SklarDist(Copulas.ClaytonCopula(2, 3.0),
                (Normal(mu1, 0.9), Normal(mu2, 0.6)));
            column=:ID)
    end

    @formulas begin
        y ~ Normal(D[1] + 0.5 * D[2], s)
    end
end

n_id, n_t = 150, 6
template = DataFrame(ID=repeat(1:n_id, inner=n_t),
                     t=repeat(collect(0.0:(n_t - 1)), n_id),
                     y=zeros(n_id * n_t))

dm_truth = DataModel(truth_model, template; primary_id=:ID, time_col=:t)
dm_sim = simulate_data_model(dm_truth; rng=Xoshiro(20))

res = fit_model(dm_sim, NoLimits.Laplace())
NoLimits.get_params(res; scale=:untransformed)
```

The template's `y` column is a placeholder; only its type and the design columns matter, since `simulate_data_model` overwrites it. With 150 subjects at six time points this fit takes roughly a minute and returns:

| parameter | truth | estimate |
|---|---|---|
| `mu1` | 0.8 | 0.783 |
| `mu2` | -0.5 | -0.509 |
| `mu1 + 0.5 * mu2` | 0.55 | 0.528 |
| `s` | 0.4 | 0.392 |

Two things to keep in mind when reading this fit. A copula does not depend on the locations of its marginals, so `D = (mu1, mu2) + D0` with `D0` free of `mu1` and `mu2`, and the outcome `Normal(D[1] + 0.5 * D[2], s)` depends on the two locations only through `mu1 + 0.5 * mu2`. The likelihood is constant along the line on which this combination is fixed, so `mu1` and `mu2` are not identified separately at any number of subjects: the fit returns one point on that line, and which point depends on the start values. Only `mu1 + 0.5 * mu2` and `s` are estimated. To identify both locations, fix one of them or let `D[1]` and `D[2]` enter separate outcomes. Second, the Clayton dependence parameter is held fixed at 3.0 here. To estimate it, declare it as a fixed effect on the log scale and pass it into the copula, as `thc` does in the next section.

## Copula as an Outcome Distribution

When each observation is a vector of jointly measured quantities, a copula outcome models their dependence without forcing joint normality. The observation column holds vector-valued cells, one vector per row, matching the copula's dimension.

```julia
model = @Model begin
    @fixedEffects begin
        nu1 = RealNumber(0.0)
        nu2 = RealNumber(1.0)
        w1 = RealNumber(1.0; scale=:log)
        w2 = RealNumber(1.0; scale=:log)
        thc = RealNumber(1.5; scale=:log)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, 0.3); column=:ID)
    end

    @formulas begin
        y ~ SklarDist(ClaytonCopula(2, thc), (Normal(nu1 + eta, w1), Normal(nu2, w2)))
    end
end
```

Here `thc` is the Clayton dependence parameter, estimated on the log scale alongside the marginal locations and scales, and the subject-level `eta` shifts the first marginal only. Building the `DataModel` needs a `y` column whose cells are two-element vectors:

```julia
using Random
rng = Xoshiro(7)
truth = SklarDist(ClaytonCopula(2, 2.0), (Normal(0.3, 0.8), Normal(1.2, 0.5)))
df = DataFrame(vec([(ID=i, t=Float64(j), y=rand(rng, truth)) for i in 1:6, j in 1:4]))

dm = DataModel(model, df; primary_id=:ID, time_col=:t)
res = fit_model(dm, NoLimits.Laplace())
```

`get_loglikelihood`, `simulate_data` and `cross_validate` all work on the result, and `simulate_data` returns a `y` column of two-element vectors matching the input shape. `get_residuals` returns one row per observation as usual, with vector-valued cells: `y`, `fitted`, `res_raw`, `res_pearson`, `pit` and `res_quantile` hold one entry per outcome component, while `logscore` is the scalar joint score `-logpdf(dist, y)`. The component `pit` and `res_quantile` use the copula's own margins, so they are the usual per-dimension PIT values.

Copulas.jl scores a `SklarDist` by the marginal log-densities plus the copula log-density, which is a valid density only for continuous marginals. When all marginals are discrete (for example `Poisson` counts), NoLimits instead scores an observation `y` by the copula probability of the cell between the marginal cdf values just below `y` and at `y`, which is the correct joint probability mass. The marginals take whole numbers, or are of type `DiscreteNonParametric`, which can have any support. Other marginals, such as `0.5 * Poisson(λ)`, are rejected; rescale the outcome to whole numbers. The supported copulas are `IndependentCopula`, a bivariate `GaussianCopula`, bivariate Archimedean copulas (for example `ClaytonCopula`, `GumbelCopula`, `FrankCopula`, `JoeCopula`, `AMHCopula` and the BB families), `FGMCopula` in any dimension, and `ClaytonCopula` with `θ >= 0` in any dimension. For the bivariate `GaussianCopula` NoLimits evaluates the bivariate normal cdf by Gauss-Legendre quadrature (Drezner-Wesolowsky, as in Genz 2004). Copulas.jl evaluates elliptical copula cdfs numerically (by randomized quasi-Monte Carlo for `GaussianCopula`), so `GaussianCopula` in more than two dimensions and `TCopula` are rejected with discrete marginals, as are copulas that mix discrete and continuous marginals. Other copulas, such as Archimedean copulas other than Clayton in more than two dimensions or `PlackettCopula`, are rejected with an `ArgumentError`, because the inclusion-exclusion sum of their cdf values cancels for cells of small probability and no accurate evaluator is available. Cells with probability below `1e-6` of a bivariate Gaussian or Archimedean copula are integrated along one margin, because the four-term inclusion-exclusion of cdf values cancels there. For `ClaytonCopula` in more than two dimensions such cells are computed from its gamma frailty representation, a one-dimensional integral over the frailty, and for `FGMCopula` every cell probability is computed in closed form from the marginal probability masses. The BB3, BB6 and BB7 copulas evaluate their cdf and this integrand in log space, and under `IndependentCopula` the cell probability is the product of the marginal probability masses. The joint `logscore` column of `get_residuals` uses the same cell probability.

Note that `FOCEI` builds its Fisher-information surrogate from a fixed list of outcome families and rejects a `SklarDist` outcome. Use `Laplace`, which makes no distributional assumption beyond a twice-differentiable log-density. This restriction applies to the outcome distribution only; a copula random effect is fine under `FOCEI`.

With an Archimedean copula (for example `ClaytonCopula`, `FrankCopula`, `GumbelCopula` or `JoeCopula`) whose parameter is estimated, use the default ForwardDiff backend. Enzyme reverse mode cannot differentiate the construction of these Copulas.jl copulas from an active parameter, so `adtype = AutoEnzyme()` fails with a `MethodError`. A constant copula parameter and `GaussianCopula` work with `AutoEnzyme()`.

## Related Pages

- [Copula random effects tutorial](../tutorials/mixed-effects-copula-random-effects-laplace.md) for a full simulate-and-recover walkthrough with figures.
- [`@randomEffects`](random-effects.md) for the general random-effect declaration syntax.
- [`@formulas`](formulas.md) for outcome distributions, including third-party distributions in general.
- [Installation](../installation.md) for the full list of optional dependencies.

## Where to go next

- [@preDifferentialEquation](pre-differential-equation.md) - the next block in a model definition.
- [Model Building overview](index.md) - how the blocks fit together.
- [Model Building API](../api/model-building.md) - full constructor signatures.
- [Quickstart](../quickstart.md) - the whole workflow end to end.
