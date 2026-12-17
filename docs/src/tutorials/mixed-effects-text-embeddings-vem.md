# Text as Network Input in a Mixed-Effects Model

Free text recorded once per subject, such as a baseline note, can carry information on an individual parameter. This tutorial simulates longitudinal data in which the words of each subject's note shift the subject's response level, and recovers that relation with a network inside the random-effect distribution. Part A feeds token ids to a Lux `Embedding` layer, Part B feeds a fixed sentence-embedding vector to a linear head. Both models are fitted with variational EM (`VEM`) and Enzyme reverse-mode gradients.

## What You Will Learn

- How to store a token sequence or an embedding vector per subject as a `ConstantCovariate` and pass it to a network.
- How to place a network output in the mean of a random effect.
- How to fit network weights with `VEM` and an `AutoEnzyme` gradient.
- How to check what the network learned against the simulation truth.

!!! note "Packages this tutorial needs"
    Besides NoLimits, the code loads Lux (network layers), Enzyme (reverse-mode gradients), DataFrames, Distributions, CairoMakie and AlgebraOfGraphics (plots). Install them with `using Pkg; Pkg.add(["Lux", "Enzyme", "DataFrames", "Distributions", "CairoMakie", "AlgebraOfGraphics"])`.

## Step 1: Simulate Data with Known Truth

The vocabulary has 50 tokens. Each token `v` has a fixed vector `E[:, v]` of length 32 and an effect `w_v` on the log response level. A subject's note has 4 to 12 tokens, and the mean token effect of the note, `μᵢ`, is the location of the subject's random effect `ηᵢ ~ Normal(μᵢ, ω)`. The response decays as `exp(ηᵢ - k t)` and is observed with Normal noise at five times.

```julia
using NoLimits, Lux, DataFrames, Distributions, Random, Statistics

rng = Xoshiro(2026)
V, D, N = 50, 32, 200                    # vocabulary, embedding dimension, subjects
times = [0.25, 0.5, 1.0, 2.0, 4.0]
E = randn(rng, D, V) ./ sqrt(D)          # one fixed vector per token
β = randn(rng, D)
w = E' * β                               # effect of each token on the log level
ω_true, k_true, σ_true = 0.1, 0.4, 0.05

texts = [rand(rng, 1:V, rand(rng, 4:12)) for _ in 1:N]
μ_true = [mean(w[s]) for s in texts]
η_true = μ_true .+ ω_true .* randn(rng, N)

ids = string.("s", lpad.(1:N, 3, "0"))
df = DataFrame(ID = repeat(ids, inner = length(times)), t = repeat(times, N))
df.tok = repeat(texts, inner = length(times))
df.y = [exp(η_true[i] - k_true * t) + σ_true * randn(rng) for (i, t) in zip(repeat(1:N, inner = length(times)), df.t)]
first(df, 6)
```

```text
6×4 DataFrame
 Row │ ID      t        tok                                y
     │ String  Float64  Array…                             Float64
─────┼──────────────────────────────────────────────────────────────
   1 │ s001       0.25  [20, 38, 39, 1, 32, 7, 39, 1]      0.765945
   2 │ s001       0.5   [20, 38, 39, 1, 32, 7, 39, 1]      0.711232
   3 │ s001       1.0   [20, 38, 39, 1, 32, 7, 39, 1]      0.588161
   4 │ s001       2.0   [20, 38, 39, 1, 32, 7, 39, 1]      0.339244
   5 │ s001       4.0   [20, 38, 39, 1, 32, 7, 39, 1]      0.16829
   6 │ s002       0.25  [45, 16, 5, 33, 4, 44, 10, 9, 44]  1.14534
```

The token column holds a `Vector{Int}` per row; the cell is the same for all rows of a subject.

## Part A: Token Ids and an Embedding Layer

### Step 2: Define the Model

The network maps each token to a vector of length 4, averages these vectors over the note and maps the average to one number. `NN(tok, ζ)[1]` is the location of the random effect, so the network replaces a population intercept and a covariate model at once. The network has 205 weights.

```julia
d = 4
chain_tok = Chain(Embedding(V => d), WrappedFunction(x -> mean(x; dims = 2)), Dense(d => 1))

model_tok = @Model begin
    @fixedEffects begin
        k = RealNumber(0.5; scale = :log)
        ω = RealNumber(0.3; scale = :log)
        σ = RealNumber(0.2; scale = :log)
        ζ = NNParameters(chain_tok; function_name = :NN, seed = 1)
    end
    @covariates begin
        t = Covariate()
        tok = ConstantCovariate(; constant_on = :ID)
    end
    @randomEffects begin
        η = RandomEffect(Normal(NN(tok, ζ)[1], ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(exp(η - k * t), σ)
    end
end

dm_tok = DataModel(model_tok, df; primary_id = :ID, time_col = :t)
θ0 = get_params(dm_tok; scale = :untransformed)
length(θ0.ζ), complete_data_loglikelihood(dm_tok, θ0; eta = :mean)
```

```text
(205, -502.9329754727387)
```

### Step 3: Fit with VEM and Enzyme

`VEM` maximises the evidence lower bound jointly over the fixed effects and one Gaussian distribution per subject, and needs no inner mode search. With `AutoEnzyme` the gradient over all weights comes from one reverse pass per subject. The fit runs with `serialization = NoLimits.EnsembleSerial()`. With an Enzyme `adtype`, `VEM` runs its reverse-mode gradient passes serially in any case, because threaded reverse passes intermittently crashed Julia 1.12 (see [Practical Notes](#Practical-Notes)); with the default `EnsembleThreads()` only the value-only evaluations are threaded. The second, identical fit shows the cost without compilation.

```julia
using Enzyme

ad = NoLimits.Optimization.AutoEnzyme(;
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Duplicated,
)
vem = NoLimits.VEM(; adtype = ad)

t_first = @elapsed res_tok = fit_model(dm_tok, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
t_second = @elapsed fit_model(dm_tok, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
(first_fit_s = round(t_first; digits = 1), second_fit_s = round(t_second; digits = 1),
    iterations = get_iterations(res_tok))
```

```text
(first_fit_s = 134.3, second_fit_s = 4.8, iterations = 250)
```

### Step 4: Compare with the Truth

The structural parameters are close to the values used in the simulation. The estimate of `ω` is somewhat below 0.1; the linear head of Part B, with 33 weights instead of 205, estimates it closer to the truth.

```julia
θ_tok = get_params(res_tok; scale = :untransformed)
DataFrame(parameter = ["k", "ω", "σ"], truth = [k_true, ω_true, σ_true],
    estimate = round.([θ_tok.k, θ_tok.ω, θ_tok.σ]; digits = 4))
```

```text
3×3 DataFrame
 Row │ parameter  truth    estimate
     │ String     Float64  Float64
─────┼──────────────────────────────
   1 │ k             0.4     0.3995
   2 │ ω             0.1     0.0854
   3 │ σ             0.05    0.0494
```

The network output at the estimated weights is the predicted individual location from the text alone. It is compared with the true `μᵢ` for the 200 fitted subjects and for 500 new notes drawn from the same vocabulary, which the fit has not seen. The empirical Bayes estimates of `ηᵢ` would be a weaker check, since they follow the longitudinal data of each subject even when the network has learned nothing.

```julia
NN_tok = get_model_funs(model_tok).NN
μ_tok = [NN_tok(s, θ_tok.ζ)[1] for s in texts]

rng_new = Xoshiro(7)
texts_new = [rand(rng_new, 1:V, rand(rng_new, 4:12)) for _ in 1:500]
μ_new = [mean(w[s]) for s in texts_new]
μ_tok_new = [NN_tok(s, θ_tok.ζ)[1] for s in texts_new]
(cor_fitted_subjects = round(cor(μ_tok, μ_true); digits = 3),
    cor_new_texts = round(cor(μ_tok_new, μ_new); digits = 3))
```

```text
(cor_fitted_subjects = 0.983, cor_new_texts = 0.977)
```

## Part B: Precomputed Sentence Embeddings

### Step 5: Add an Embedding Vector per Subject

In practice a frozen text encoder turns each note into a fixed vector once, before the fit. Here these vectors are simulated stand-ins for an encoder's output: the average of the token vectors `E[:, v]` of the note plus small noise. The vector cell is passed to the network as it is, `NN(emb, ζ)`. A linear head, `FFNNParameters((D, 1))` with 33 weights, maps the 32 numbers to the location of the random effect.

```julia
emb = [vec(mean(E[:, s]; dims = 2)) .+ 0.01 .* randn(rng, D) for s in texts]
df.emb = repeat(emb, inner = length(times))

model_emb = @Model begin
    @fixedEffects begin
        k = RealNumber(0.5; scale = :log)
        ω = RealNumber(0.3; scale = :log)
        σ = RealNumber(0.2; scale = :log)
        ζ = FFNNParameters((D, 1); function_name = :NN, seed = 1)
    end
    @covariates begin
        t = Covariate()
        emb = ConstantCovariate(; constant_on = :ID)
    end
    @randomEffects begin
        η = RandomEffect(Normal(NN(emb, ζ)[1], ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(exp(η - k * t), σ)
    end
end

dm_emb = DataModel(model_emb, df; primary_id = :ID, time_col = :t)
length(get_params(dm_emb; scale = :untransformed).ζ)
```

```text
33
```

### Step 6: Fit and Compare

The same `VEM` settings are used. The true locations are a linear function of the embedding up to the added noise, so the linear head can represent them.

```julia
t_first_emb = @elapsed res_emb = fit_model(dm_emb, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
t_second_emb = @elapsed fit_model(dm_emb, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
θ_emb = get_params(res_emb; scale = :untransformed)
NN_emb = get_model_funs(model_emb).NN
μ_emb = [NN_emb(e, θ_emb.ζ)[1] for e in emb]
emb_new = [vec(mean(E[:, s]; dims = 2)) .+ 0.01 .* randn(rng_new, D) for s in texts_new]
μ_emb_new = [NN_emb(e, θ_emb.ζ)[1] for e in emb_new]
(first_fit_s = round(t_first_emb; digits = 1), second_fit_s = round(t_second_emb; digits = 1),
    k = round(θ_emb.k; digits = 4), ω = round(θ_emb.ω; digits = 4), σ = round(θ_emb.σ; digits = 4),
    cor_fitted_subjects = round(cor(μ_emb, μ_true); digits = 3),
    cor_new_texts = round(cor(μ_emb_new, μ_new); digits = 3))
```

```text
(first_fit_s = 40.6, second_fit_s = 2.3, k = 0.3995, ω = 0.0978, σ = 0.0495, cor_fitted_subjects = 0.979, cor_new_texts = 0.974)
```

## Step 7: Plots

The scatter plots show the network output against the true location for each fitted subject.

```julia
using CairoMakie, AlgebraOfGraphics

fig = Figure(size = (800, 450))
for (j, (μ̂, title)) in enumerate(((μ_tok, "Token ids, Embedding"), (μ_emb, "Sentence embeddings, linear head")))
    ax = Axis(fig[1, j]; title, xlabel = "true μᵢ", ylabel = j == 1 ? "network output NN(textᵢ)" : "")
    lines!(ax, collect(extrema(μ_true)), collect(extrema(μ_true)); color = :grey60)
    scatter!(ax, μ_true, μ̂; markersize = 6, color = (:steelblue, 0.7))
end
fig
```

![Network output against the true individual location, for token ids with an Embedding layer (left) and for sentence embeddings with a linear head (right).](figures/ttext/p_recovery.png)

`plot_fits` works for this model as for any other: it shows data and individual predictions at the empirical Bayes estimates.

```julia
fig_fits = plot_fits(res_tok; individuals_idx = 1:4, ncols = 4)
resize!(fig_fits, 800, 300)
fig_fits
```

![Observed responses and individual fits for the first four subjects of Part A.](figures/ttext/p_fits.png)

## Practical Notes

Versions used: Julia 1.12.2, Lux 1.31.6, Enzyme 0.13.224, 4 threads.

- **Layout for an `Embedding` first layer.** A `Vector{Int}` cell reaches `Embedding` as integers, and the layer returns a `d × L` matrix for a note of `L` tokens. Pooling over tokens is therefore `mean(x; dims = 2)`. Notes of different lengths (4 to 12 tokens here) can be mixed in one data set.
- **Other first layers.** The integer pass-through applies only when `Embedding` is the first layer of the chain. For any other first layer a vector cell is converted to the floating-point type of the weights and passed as one column, a `L × 1` matrix.
- **Vector cells.** A `ConstantCovariate` whose cell is a vector, such as `emb` above, is passed to `FFNNParameters` directly as `NN(emb, ζ)`, without reshaping.
- **Reverse mode.** `MLE`, `MAP`, `Pooled`, `PooledMap`, `VEM`, `SAEM`, `MCEM`, `Laplace` and `FOCEI` accept a reverse-mode `adtype` such as `AutoEnzyme` (see [Automatic differentiation for large networks](../model-building/universal-function-approximators.md#Automatic-differentiation-for-large-networks)). For a network of the size in Part A, `NoLimits.Laplace()` with its defaults is a fast alternative: in a separate run on the same data it reached the same estimates of `k`, `ω` and `σ` in 42 s for the first fit and 1.7 s for the second.
- **Threads.** In one exploratory run of `VEM` with `AutoEnzyme` and the default threaded evaluation the Julia process ended with `Segmentation fault: 11` and no stack trace; a later threaded run completed. Since then `VEM` with an Enzyme `adtype` runs its reverse-mode gradient passes serially whatever `serialization` is, and threads only the value-only evaluations (see [VEM](../estimation/vem.md)). The fits above use `serialization = NoLimits.EnsembleSerial()`; the timings in these notes were measured before this change.
- **Compile time.** The first `VEM` fit with `AutoEnzyme` took 134.3 s in a fresh session, the identical second fit 4.8 s. The first fit of the Part B model took 40.6 s, as Enzyme compiles the new network again. During the first fit Enzyme prints warnings of the form `Enzyme: Cannot deduce type of store` for LAPACK routines; the fits completed normally.

## Where to go next

- [VEM](../estimation/vem.md) - the estimator used here.
- [Function approximators](../model-building/universal-function-approximators.md) - network blocks in NoLimits.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.
