# Images as Network Input in a Mixed-Effects Model

A covariate cell can hold an array, so each subject can carry an image that a convolutional network maps to an individual parameter. This tutorial simulates growth curves whose rate depends on a small grey-scale image per subject, places a Lux CNN in the mean of a random effect, and fits the model with variational EM (VEM) and reverse-mode automatic differentiation by Enzyme.

## What You Will Learn

- How to store one image per subject in a `ConstantCovariate` and pass it to a `Conv` layer.
- How to place a network output in the location of a random-effect distribution.
- How to fit the network weights jointly with the population parameters using `VEM` with `AutoEnzyme`.
- How to evaluate the fitted network on new images.

!!! note "Packages this tutorial needs"
    Besides NoLimits, the code loads Lux (network), Enzyme (reverse-mode derivatives), DataFrames, Distributions, and CairoMakie with AlgebraOfGraphics (plotting): `using Pkg; Pkg.add(["Lux", "Enzyme", "DataFrames", "Distributions", "CairoMakie", "AlgebraOfGraphics"])`. Start Julia with threads, e.g. `julia -t 4`.

## Step 1: Simulate Images and Growth Curves

Each of 150 subjects has a 16x16 image with a Gaussian blob of radius `r` between 1 and 3 pixels, a random centre offset, and pixel noise. The log growth rate `η` has mean `-2.6 + 0.5 r` and standard deviation `ω = 0.1`, and the outcome follows `y = A (1 - exp(-exp(η) t))` plus Normal noise with `σ = 0.3`. Each image is a `(16, 16, 1)` array (width, height, channel), repeated on every row of its subject.

```julia
using NoLimits, Lux, Enzyme, DataFrames, Distributions, Random
using CairoMakie, AlgebraOfGraphics

rng = Xoshiro(2026)
N, W = 150, 16
times = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

function blob_image(rng, r)
    cx, cy = 8.5 + randn(rng), 8.5 + randn(rng)
    img = [exp(-((i - cx)^2 + (j - cy)^2) / (2r^2)) for i in 1:W, j in 1:W]
    return reshape(img .+ 0.05 .* randn(rng, W, W), W, W, 1)
end

radius = rand(rng, Uniform(1.0, 3.0), N)
images = [blob_image(rng, r) for r in radius]
mu_true = -2.6 .+ 0.5 .* radius
eta_true = mu_true .+ 0.1 .* randn(rng, N)
A_true, ω_true, σ_true = 10.0, 0.1, 0.3

idx = repeat(1:N, inner = length(times))
df = DataFrame(
    ID = string.("S", lpad.(idx, 3, "0")),
    t = repeat(times, N),
    img = images[idx],
)
df.y = A_true .* (1 .- exp.(-exp.(eta_true[idx]) .* df.t)) .+ σ_true .* randn(rng, nrow(df))
first(df[:, [:ID, :t, :y]], 6)
```

```text
6×3 DataFrame
 Row │ ID      t        y
     │ String  Float64  Float64
─────┼──────────────────────────
   1 │ S001        0.5  1.07597
   2 │ S001        1.0  2.1987
   3 │ S001        2.0  3.62192
   4 │ S001        4.0  6.01195
   5 │ S001        8.0  8.71057
   6 │ S001       16.0  9.59031
```

Five images ordered by blob radius:

```julia
fig = Figure(size = (800, 260))
for (k, i) in enumerate(sortperm(radius)[round.(Int, range(1, N; length = 5))])
    ax = Axis(fig[1, k]; aspect = DataAspect(), title = "r = $(round(radius[i]; digits = 2))")
    hidedecorations!(ax)
    heatmap!(ax, images[i][:, :, 1]; colormap = :grays)
end
fig
```

![Five simulated images, ordered by blob radius.](figures/timage/p_images.png)

## Step 2: Define the Model

The chain has one convolution with four 3x3 filters, 7x7 mean pooling and a dense output layer, 57 weights in total. The image cell is passed to `NN` as it is: for a chain whose first layer is `Conv`, a `(W, H, C)` cell receives the batch dimension automatically. The network output is the location of `η`, so `ω` is the variation in the log growth rate that the image does not explain.

```julia
chain = Chain(
    Conv((3, 3), 1 => 4, tanh),
    MeanPool((7, 7)),
    FlattenLayer(),
    Dense(2 * 2 * 4 => 1),
)

model = @Model begin
    @fixedEffects begin
        A = RealNumber(8.0; scale = :log)
        ω = RealNumber(0.3; scale = :log)
        σ = RealNumber(1.0; scale = :log)
        ζ = NNParameters(chain; function_name = :NN, seed = 1, calculate_se = false)
    end
    @covariates begin
        t = Covariate()
        img = ConstantCovariate(; constant_on = :ID)
    end
    @randomEffects begin
        η = RandomEffect(Normal(NN(img, ζ)[1], ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(A * (1 - exp(-exp(η) * t)), σ)
    end
end

dm = DataModel(model, df; primary_id = :ID, time_col = :t)
θ0 = get_params(dm; scale = :untransformed)
(n_params = length(θ0), loglik_start = complete_data_loglikelihood(dm, θ0; eta = :mean))
```

```text
(n_params = 60, loglik_start = -3398.082134104299)
```

## Step 3: Fit with VEM and Reverse-Mode Derivatives

`VEM` maximises the evidence lower bound jointly over the fixed effects and one Gaussian variational distribution per subject. With `AutoEnzyme` the gradient over the 60 fixed effects and the variational parameters is computed in reverse mode.

```julia
adtype = AutoEnzyme(;
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Duplicated,
)
t_fit = @elapsed res = fit_model(dm, NoLimits.VEM(; adtype = adtype); rng = Xoshiro(1))
(seconds = round(t_fit; digits = 1), iterations = get_iterations(res), converged = get_converged(res))
```

```text
(seconds = 188.0, iterations = 934, converged = true)
```

The time includes compilation (see Practical Notes). The optimiser converged after 934 L-BFGS iterations; the default limit is 1000. The population parameters against the values used in the simulation:

```julia
θ̂ = get_params(res; scale = :untransformed)
DataFrame(
    parameter = ["A", "ω", "σ"],
    truth = [A_true, ω_true, σ_true],
    estimate = round.([θ̂.A, θ̂.ω, θ̂.σ]; digits = 3),
)
```

```text
3×3 DataFrame
 Row │ parameter  truth    estimate
     │ String     Float64  Float64
─────┼──────────────────────────────
   1 │ A             10.0    10.008
   2 │ ω              0.1     0.107
   3 │ σ              0.3     0.297
```

All three population parameters are close to the simulation values.

## Step 4: Network Output against the Truth

`get_model_funs(model).NN` is the network as a function of an image and the weights, so the fitted network can be applied to any image. The comparison uses the 150 fitted subjects and 50 new images from the same generator.

```julia
NNfit = get_model_funs(model).NN
mu_hat = [NNfit(x, θ̂.ζ)[1] for x in images]

rng_new = Xoshiro(7)
r_new = rand(rng_new, Uniform(1.0, 3.0), 50)
img_new = [blob_image(rng_new, r) for r in r_new]
mu_new_true = -2.6 .+ 0.5 .* r_new
mu_new = [NNfit(x, θ̂.ζ)[1] for x in img_new]

rmse(a, b) = sqrt(sum(abs2, a .- b) / length(a))
(
    rmse_fitted = round(rmse(mu_hat, mu_true); digits = 3),
    rmse_new = round(rmse(mu_new, mu_new_true); digits = 3),
    cor_new = round(cor(mu_new, mu_new_true); digits = 3),
)
```

```text
(rmse_fitted = 0.038, rmse_new = 0.027, cor_new = 0.994)
```

The error on new images is not larger than the error on the fitted subjects, and both are less than half the random-effect standard deviation of 0.1.

```julia
fig = Figure(size = (800, 500))
ax = Axis(fig[1, 1]; xlabel = "true image-dependent mean of η", ylabel = "network output NN(img, ζ̂)")
scatter!(ax, mu_true, mu_hat; label = "fitted subjects", color = (:steelblue, 0.7))
scatter!(ax, mu_new_true, mu_new; label = "new images", color = (:darkorange, 0.8), marker = :utriangle)
ablines!(ax, 0, 1; color = :grey40, linestyle = :dash)
axislegend(ax; position = :lt)
fig
```

![Network output against the true image-dependent mean of η, for the fitted subjects and for 50 new images. The dashed line is the identity.](figures/timage/p_network.png)

## Step 5: Fitted Trajectories

`plot_fits` works on the VEM result as on any other fit.

```julia
p = plot_fits(res; observable = :y, individuals_idx = [1, 2, 3, 4], ncols = 4)
resize!(p, 800, 300)
p
```

![Observed and fitted growth curves of the first four subjects.](figures/timage/p_fits.png)

## Practical Notes

The following was measured on a laptop (Apple silicon, 4 Julia threads) with Julia 1.12; timings are single runs.

- **Cell layouts.** For a chain whose first layer is a 2-D `Conv`, cells of size `(W, H, C)` and `(W, H, C, 1)` give the same log-likelihood. A `(W, H)` cell fails at the first likelihood evaluation with `DimensionMismatch: The first Conv layer takes an input of rank 3 (spatial dimensions..., channels), e.g. (W, H, C) for a 2-D convolution, or of rank 4 with a trailing batch dimension of 1; got size (16, 16).` An image in a row-varying `Covariate()` is passed in the same way.
- **Reverse mode.** `VEM(; adtype = AutoEnzyme(...))` requires Gaussian random effects. Its `refine` step uses forward mode and is skipped for models with more than 50 free fixed-effect coordinates, as here.
- **Compile time.** The first fit took 188.0 s and a second, identical fit in the same session 59.7 s, so about 130 s of the first fit is compilation. During compilation Enzyme prints 16 warnings of the form `Enzyme: Cannot deduce type of store`; the fit is not affected.
- **Memory.** The whole script reached a peak memory footprint of 3.4 GB (maximum resident set size 5.4 GB).
- **Threads.** The fits used the default `serialization = EnsembleThreads()` with 4 threads; no crash occurred in any run for this tutorial. `VEM` with an Enzyme `adtype` now runs its reverse-mode gradient passes serially whatever `serialization` is, and threads only the value-only evaluations, because threaded reverse passes intermittently crashed Julia 1.12 (see [VEM](../estimation/vem.md)). The timings in these notes were measured before this change, with threaded reverse passes.
- **Network size.** With 2x2 pooling (196 features, 237 weights) a 3000-iteration fit gave ω = 0.046 and an error of 0.124 on new images, against 0.094 after 1000 iterations: the larger network fits subject-level variation. A `relu` convolution with 7x7 pooling ended at a constant network output (ω = 0.296). For the model above, a higher iteration limit changes nothing, because the fit converges before the default limit:

```julia
res_long = fit_model(dm, NoLimits.VEM(; adtype = adtype,
        optim_kwargs = (; maxiters = 3000, g_abstol = 1.0e-5, reltol = 1.0e-8, allow_f_increases = false));
    rng = Xoshiro(1))
θl = get_params(res_long; scale = :untransformed)
mu_new_long = [NNfit(x, θl.ζ)[1] for x in img_new]
(iterations = get_iterations(res_long), converged = get_converged(res_long),
    A = round(θl.A; digits = 3), ω = round(θl.ω; digits = 3), σ = round(θl.σ; digits = 3),
    rmse_new = round(rmse(mu_new_long, mu_new_true); digits = 3))
```

```text
(iterations = 934, converged = true, A = 10.008, ω = 0.107, σ = 0.297, rmse_new = 0.027)
```

## Where to go next

- [Neural Differential Equations (SAEM)](mixed-effects-nn-saem.md) - networks inside an ODE.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.
