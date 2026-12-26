# Function Approximators: Neural Networks and Soft Trees

Nonlinear mixed-effects models often require flexible functional forms to capture relationships that cannot be specified a priori. This page focuses on two classes of learnable function approximators - neural networks and soft decision trees - that can be embedded directly into any model block. Their parameters are estimated jointly with all other model parameters during fitting.

The supported parameter constructors are:

- `FFNNParameters(...)` - a plain feed-forward network (multilayer perceptron) given by its layer sizes and activations. Needs no optional dependency.
- `NNParameters(...)` - wraps a [Lux.jl](https://github.com/LuxDL/Lux.jl) `Chain` **or** a [SimpleChains.jl](https://github.com/PumasAI/SimpleChains.jl) `SimpleChain` neural-network architecture.
- `SoftTreeParameters(...)` - constructs a differentiable soft decision tree.

Both are declared in `@fixedEffects` and exposed as callable model functions through the `function_name` keyword argument.

!!! note "Lux and SimpleChains are optional dependencies"
    `SoftTreeParameters`, `SplineParameters` and `NPFParameter` need nothing extra, but the
    two neural-network backends live in package extensions and are not installed with
    NoLimits. Add the one you want and load it alongside NoLimits:
    `using Pkg; Pkg.add("Lux")` then `using Lux` (or the same for `SimpleChains`).
    Constructing `NNParameters` without a backend loaded raises an error saying so.

!!! note "Other learnable function approximators"
    Neural networks and soft trees are not the only learnable function-approximator
    parameter blocks. B-splines (`SplineParameters`) and normalizing planar flows
    (`NPFParameter`) are declared the same way - in `@fixedEffects`, with a
    `function_name` (for splines) and used through `@randomEffects` (for flows). They are
    documented in [`@fixedEffects`](@ref) and [`@randomEffects`](@ref); full constructor
    signatures are in the [Parameter Types](../api/model-building.md#Parameter-Types) section of the API
    reference.

### A feed-forward network without any dependency

For the common case - a plain multilayer perceptron - `FFNNParameters` takes the layer sizes and the activations directly, and its forward pass lives in NoLimits itself:

```julia
z_nn = FFNNParameters((2, 8, 8, 1); activation=:tanh, function_name=:NN1, calculate_se=false)
```

The block it returns is an `NNParameters` block, so call sites (`NN1(u, z_nn)[1]` with the input vector `u`), priors, `calculate_se`, random effects on the weights and every estimator behave exactly as with a Lux or SimpleChains network. `activation` and `output_activation` accept a `Symbol`, a `String`, or any callable; the registry is `:tanh`, `:relu`, `:sigmoid` (alias `:logistic`), `:softplus`, `:identity`, `:gelu`, `:swish`, plus the output-only `:softmax`. Weights start from a Glorot-uniform draw (deterministic given `seed`) and biases from zero.

Reach for `NNParameters` with a Lux `Chain` or a SimpleChains `SimpleChain` when the architecture goes beyond a plain MLP. The tutorials that build networks with a backend, [Neural Differential-Equation Components](../tutorials/mixed-effects-nn-saem.md) and [Building Custom Estimators](../tutorials/building-custom-estimators.md), note the equivalent `FFNNParameters` call where the chain is introduced.

!!! tip "Lux vs. SimpleChains backend for `NNParameters`"
    `NNParameters` accepts either a Lux `Chain` or a SimpleChains `SimpleChain`. The call
    convention and output are identical, so the two are drop-in interchangeable.
    `SimpleChain` is written for small CPU networks. In one measurement on a 768-32-1 chain
    its forward pass took about 2 µs without allocation with `Float64` weights, against about
    5 µs for `FFNNParameters` and 40 to 85 µs for Lux, and about 43 µs with `Dual` weights,
    against about 50 µs and 85 to 100 µs. It works with every ForwardDiff-based estimator
    (MLE, MAP, Laplace, FOCEI, SAEM, MCEM, …), but not with `adtype = AutoEnzyme()`:
    `fit_model` rejects such a fit before it starts, so use `FFNNParameters` or a Lux
    `Chain` for reverse mode (see
    [Automatic differentiation for large networks](#Automatic-differentiation-for-large-networks)).
    Fits that differentiate the network
    more deeply than SimpleChains' own nested-`Dual` support reaches - a Laplace or FOCEI
    marginal gradient under an implicit ODE solver, a Wald standard error on top of one, or the
    exact Hessian of a `Laplace` fit (Wald standard errors, second-order optimizers) -
    evaluate it through an equivalent plain-Julia pass instead. That covers `TurboDense` and
    `Activation` chains; for any other SimpleChains layer, use a Lux `Chain` in those fits.
    Without it, the Hessian of a `Laplace` fit is taken by finite differences, with a message.

    ```julia
    using SimpleChains
    # Equivalent to Lux.Chain(Lux.Dense(2, 4, tanh), Lux.Dense(4, 1)):
    chain = SimpleChain(static(2), TurboDense(tanh, 4), TurboDense(identity, 1))
    z_nn = NNParameters(chain; function_name=:NN1, calculate_se=false)
    ```

### Scale the inputs, penalize the weights

A network starts with weights that suit inputs of size 1, and it has more weights than most data sets
can determine. Two steps make a fit from one start reliable:

```julia
dm = scale_inputs(DataModel(model, df; primary_id = :ID, time_col = :t))
res = fit_model(dm, FOCEI(); penalty = (; ζ = :auto))
get_notes(res).auto_penalty                    # strength λ and effective number of weights
dm_new = DataModel(get_model(dm), df_new; primary_id = :ID, time_col = :t)   # keeps the scaling
```

[`scale_inputs`](@ref) centres each input of every network and soft tree and divides it by twice its
standard deviation, both fixed numbers from the data. `penalty = (; ζ = :auto)` adds `λ/2 Σ ζ²` with one
`λ` for each layer of an `FFNNParameters` network, one for a whole Lux or SimpleChains network, and one each
for the splits and the leaves of a soft tree, and estimates them from the same data. Use both together: with scaled inputs and no
penalty a network can overfit far more than with raw ones. The penalty expects outputs of the network near
size 1, so subtract the mean of an outcome with large values and divide it by its standard deviation.
Without a penalty, do not choose among several starts by the objective: the lowest one often overfits most.

The estimate of `λ` trusts the rest of the model. If covariates differ between individuals and the random
effects are too simple, the network can learn the individuals. With few individuals use
`penalty = (; ζ = :cv)`: it multiplies `λ` by 0.1, 10 or 100 if this predicts left-out individuals clearly
better, and takes about 25 fits. Then compare with the model without the network ([`fit_cv`](@ref)).

## Where They Can Be Used

Model functions created from `NNParameters` and `SoftTreeParameters` are available throughout the model specification. Specifically, they can appear in:

- `@randomEffects` - parameterizing the distributions of random effects
- `@preDifferentialEquation` - computing time-constant derived quantities
- `@DifferentialEquation` - within the right-hand side of ODE systems
- `@initialDE` - setting initial conditions
- `@formulas` - constructing the observation model

## Scale the Inputs

Bring every input of a network or soft tree to about mean 0 and standard deviation 1, and write the constants into the model, as in the examples of this page:

```julia
u = [(x.Age - 50) / 15, (x.BMI - 27) / 5]
```

The initial weights are made for inputs of this size. With raw values, for example an age in years, the optimizer often stops far from the optimum or misses the effect of the input. An offset that is large compared with the spread of the input does most of the harm. Keep the same constants for predictions on new data. With few individuals a network on scaled inputs can overfit; a `penalty` on its weights (see [Estimation](../estimation/index.md)) helps against that.

## Pattern 1: Population-Level Approximators with Separate Random Effects

In this pattern, the approximator parameters are shared across all individuals (population-level fixed effects), while between-subject variability is captured by separate, additive random effects. This is the simplest way to introduce flexible nonlinearity without dramatically increasing the dimensionality of the random-effects space.

```julia
using NoLimits
using Distributions
using Lux

chain = Lux.Chain(Lux.Dense(2, 4, tanh), Lux.Dense(4, 1))

model = @Model begin
    @fixedEffects begin
        sigma = RealNumber(0.3, scale=:log)
        z_nn = NNParameters(chain; function_name=:NN1, calculate_se=false)
        z_st = SoftTreeParameters(2, 2; function_name=:ST1, calculate_se=false)
    end

    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:Age, :BMI]; constant_on=:ID)
    end

    @randomEffects begin
        eta = RandomEffect(Normal(0.0, 1.0); column=:ID)
    end

    @formulas begin
        u = [(x.Age - 50) / 15, (x.BMI - 27) / 5]
        mu = NN1(u, z_nn)[1] + ST1(u, z_st)[1] + tanh(eta) + eta^2
        y ~ Gamma(abs(mu) + 1e-6, sigma)
    end
end
```

## Pattern 2: Full-Parameter Individualization via Random Effects

When the functional form itself is expected to vary across individuals, the entire parameter vector of an approximator can be treated as a random effect. Each individual receives a personalized set of network or tree weights drawn from a multivariate distribution centered on the population-level parameters. This enables fully individualized nonlinear mappings at the cost of a high-dimensional random-effects distribution. The random-effect vector must have exactly the length of the approximator's parameter vector (`length(zA1)` below); a model function called with a vector of another length raises a `DimensionMismatch`.

```julia
using NoLimits
using Distributions
using Lux
using LinearAlgebra

chain_A1 = Lux.Chain(Lux.Dense(1, 4, tanh), Lux.Dense(4, 1))
chain_A2 = Lux.Chain(Lux.Dense(1, 4, tanh), Lux.Dense(4, 1))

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
        gC1 = SoftTreeParameters(1, 2; function_name=:STC1, calculate_se=false)
        gC2 = SoftTreeParameters(1, 2; function_name=:STC2, calculate_se=false)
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

## Pattern 3: Hybrid Models Combining Both Strategies

A single model can combine population-level and fully individualized approximators. For instance, one network may capture a shared population-level transformation while another is individualized through random effects. This provides a principled way to decompose variation into components that are common across individuals and components that are subject-specific.

```julia
using NoLimits
using Distributions
using Lux
using LinearAlgebra

chain = Lux.Chain(Lux.Dense(1, 4, tanh), Lux.Dense(4, 1))

model = @Model begin
    @covariates begin
        t = Covariate()
        c = ConstantCovariate(; constant_on=:ID)
    end

    @fixedEffects begin
        sigma = RealNumber(0.3, scale=:log)
        z_fix = NNParameters(chain; function_name=:NNfix, calculate_se=false)
        g_mix = SoftTreeParameters(1, 2; function_name=:STmix, calculate_se=false)
    end

    @randomEffects begin
        eta_g = RandomEffect(MvNormal(g_mix, Diagonal(ones(length(g_mix)))); column=:ID)
    end

    @DifferentialEquation begin
        D(x1) ~ -abs(NNfix([t / 24], z_fix)[1]) * x1 + abs(STmix([t / 24], eta_g)[1])
    end

    @initialDE begin
        x1 = c
    end

    @formulas begin
        y ~ Exponential(log1p(x1(t)^2) + sigma)
    end
end
```

## Images, embeddings and token sequences as network inputs

A `Covariate` or `ConstantCovariate` cell may hold an array instead of a number, for example a precomputed embedding vector, a sequence of token ids or an image. The covariate symbol then holds the array, and `NN(x, ζ)` passes it to the network unchanged. The examples below use one array per individual in a `ConstantCovariate` column; a `Covariate` column holds one array per row in the same way. Two tutorials fit such models end to end: [Text as Network Input](../tutorials/mixed-effects-text-embeddings-vem.md) (token ids and sentence embeddings) and [Images as Network Input](../tutorials/mixed-effects-image-cnn-vem.md) (a convolutional network).

### Embedding vectors

```julia
using NoLimits, Distributions, DataFrames, Lux

model = @Model begin
    @fixedEffects begin
        σ = RealNumber(0.5; scale=:log)
        ζ = FFNNParameters((16, 8, 1); function_name=:NN)
    end
    @covariates begin
        t = Covariate()
        emb = ConstantCovariate(; constant_on=:ID)
    end
    @formulas begin
        y ~ Normal(NN(emb, ζ)[1], σ)
    end
end

ids = repeat(1:4; inner=3)
embs = [randn(16) for _ in 1:4]   # one length-16 vector per individual
df = DataFrame(ID=ids, t=repeat([1.0, 2.0, 3.0], 4), y=randn(12), emb=embs[ids])
dm = DataModel(model, df; primary_id=:ID, time_col=:t)
res = fit_model(dm, MLE())
```

A Lux chain whose first layer is `Dense` is used the same way:

```julia
ζ = NNParameters(Chain(Dense(16 => 8, tanh), Dense(8 => 1)); function_name=:NN)
```

`DataModel` checks the cells against the input length of the network: a cell of another length, or a scalar cell, raises an error that names the covariate and the expected length.

### Token sequences

A cell of type `Vector{Int}` holds token ids for a Lux `Embedding` layer:

```julia
ζ = NNParameters(
    Chain(Embedding(100 => 8), WrappedFunction(x -> sum(x; dims=2)), Dense(8 => 1));
    function_name=:NN,
)
# in @covariates:  tokens = ConstantCovariate(; constant_on=:ID)
# in @formulas:    y ~ Normal(NN(tokens, ζ)[1], σ)
# data column:     tokens = [rand(1:100, L) for each row], L may differ between individuals
```

The ids reach `Embedding` as integers only when it is the first layer of the chain. A cell of `L` tokens gives a `(d, L)` matrix after the embedding (here `d = 8`); the `WrappedFunction` sums over the tokens, so the sequences may have different lengths. The output of the chain is then a `1×1` matrix, which `[1]` indexes.

### Images

A cell of size `(W, H, C)` (width, height, channels) is the input of a chain whose first layer is a `Conv`:

```julia
ζ = NNParameters(
    Chain(Conv((3, 3), 1 => 4, tanh), FlattenLayer(), Dense(144 => 1));
    function_name=:NN,
)
# in @covariates:  img = ConstantCovariate(; constant_on=:ID)
# in @formulas:    y ~ Normal(NN(img, ζ)[1], σ)
# data column:     img = [rand(8, 8, 1) for each row]
```

The trailing batch dimension is added automatically, and a cell of size `(W, H, C, 1)` is accepted as well. A cell of any other rank raises a `DimensionMismatch` that names the expected layout when the network is evaluated.

### Arrays and `FFNNParameters`

`FFNNParameters` takes one input vector. A matrix or another array raises an `ArgumentError`; flatten the cell in the call instead, for example `NN(vec(img), ζ)` with `FFNNParameters((64, 4, 1); ...)` for an `8×8` image.

### Batched evaluation of network calls

A network call in `@formulas` whose arguments depend only on fixed effects, covariates, helper functions and deterministic nodes built from these, and not on random effects, preDE values, ODE states or random numbers, is evaluated by the package as follows. No change to the model is needed.

- If its input changes between the rows of an individual (a `Covariate` cell such as one embedding per observation), a Lux network is applied once to the inputs of all rows of the individual, stacked in a trailing batch dimension, instead of once per row. This applies to inputs without a batch dimension of equal size: vectors, token-id vectors for an `Embedding` first layer, and arrays of rank N - 1 for an N-dimensional `Conv` first layer.
- `Laplace`, `FOCEI`, `GHQuadrature`, `SAEM`, `MCEM`, `MLE`, `MAP` and `Pooled` evaluate such calls, of any model function and also on constant covariates, once per parameter vector for all individuals of the active random-effects batches, `VEM` once per parameter vector and batch. A Lux network gets one call per weight array for the inputs of all rows of these individuals, in blocks of at most 4096 samples. The values are reused across the evaluations at different random-effect values at that parameter vector (inner optimisation steps, MCMC proposals, variational draws). Inside a derivative with respect to the fixed effects they are computed once per evaluation and derivative chunk. The same holds for a network call in `@randomEffects` whose arguments depend only on fixed effects and constant covariates. FOCE (`FOCEI(interaction = false)`) evaluates the outcome distributions at the random-effects prior mean without the reuse.
- The forward-mode `Laplace` and `FOCEI` gradient of a model without differential equations treats the weights of a network separately when they appear in `@formulas` only as the weight argument of such calls and not in `@randomEffects`. Each random-effects batch is then differentiated with respect to the network outputs of its individuals instead of the weights, and one derivative of the stacked call over all individuals maps these output derivatives to the weights (chain rule). This is used when the network has more than ten times as many weights as the batch has network outputs.
- With `adtype = AutoEnzyme()`, `MLE`, `MAP`, `Pooled`, `PooledMap`, `VEM`, `BayesVEM` and the numeric M-steps of `SAEM`, `MCEM`, `SAEMMAP` and `MCEMMAP` use the same chain rule in reverse mode: one reverse pass differentiates the objective in the fixed effects and the stacked network outputs, a second one differentiates the stacked calls alone. This applies to models without `@preDifferentialEquation`, `@DifferentialEquation` and `@initialDE` blocks and at least 16 free fixed-effect coordinates (`VEM` and `BayesVEM`: more than 50), in `Float64`. If the input of one such call depends on a fixed effect, or Enzyme fails on the stacked calls (with a warning), the network is called per individual inside the reverse pass.

A chain need not treat the samples of a batch separately, for example a `WrappedFunction` that pools over the last dimension. Before the fit, the stacked output is therefore compared with the per-row outputs at the initial parameter values for every individual; where they differ (relative tolerance `1e-10`) or the inputs of the rows have different sizes, the network is called once per row as before. Calls inside `if`/`? :` branches, generators and anonymous functions, calls whose input is the output of another network, and model functions other than Lux networks (`FFNNParameters`, `SoftTreeParameters`, `SplineParameters`, SimpleChains networks) are not stacked. The stacking across individuals is checked in the same way for each call site. Stacked and per-row evaluation can differ in the last digits, because the matrix products are computed in a different order.

## Text and other categorical sequences as outcomes

A network that outputs one unnormalised log-probability (logit) per category, without a final softmax layer, defines a categorical outcome through [`CategoricalLogits`](@ref). It equals `Categorical(softmax(logits))`, but it computes `logpdf` as `logits[k] - logsumexp(logits)` and builds no probability vector. With a decoder of 100 categories and one token per row, a `Laplace` gradient took about 2.5 times less time than with `Categorical(softmax(...))`:

```julia
# in @formulas:  token ~ CategoricalLogits(DEC(vcat(η, t / L), ζ))
# data column:   token = one token id in 1:V per row
```

For text, one vector cell of token ids per text is the efficient form: the decoder then runs once per text instead of once per token row. When all positions share one set of logits, a product of one `CategoricalLogits` computes the normaliser once:

```julia
# in @formulas:  tokens ~ product_distribution(fill(CategoricalLogits(DEC(η, ζ)), L))
# data column:   tokens = [rand(1:V, L) for each row]
```

When the logits depend on the position, [`CategoricalLogitsSequence`](@ref) scores the whole cell from a `(V, L)` logits matrix with one column per position:

```julia
ζ = NNParameters(Chain(Dense(2 => 16, tanh), Dense(16 => V * L)); function_name=:DEC)
# in @formulas:  tokens ~ CategoricalLogitsSequence(reshape(DEC(η, ζ), V, L))
```

Its `logpdf` is the sum of the per-position log-probabilities and equals the `product_distribution` of the per-position `Categorical(softmax(...))` distributions. All cells of the column must have length `L`. For position-independent logits, `CategoricalLogitsSequence(repeat(logits, 1, L))` gives the same values but copies the logits and computes `L` normalisers, so the product form above is faster there. `simulate_data` returns a vector of ids per cell, and `get_residuals` reports per-position raw and Pearson residuals, PIT and quantile residuals from the per-position marginals, and the joint logscore.

`Laplace`, `GHQuadrature`, `SAEM`, `MCEM` and `VEM` accept both distributions. `FOCEI` refuses them, as it refuses `Categorical`, because no closed-form Fisher information is registered for them. With `AutoEnzyme()`, `Laplace` and `VEM` differentiate a decoder in the observation model in reverse mode, which pays off for large decoders, while `FOCEI` keeps it in forward mode (see below).

## Images as outcomes

An outcome cell may also hold an array, for example an image, with a network as the decoder of a low-dimensional random effect. The outcome distribution is then an `MvNormal` with isotropic (`MvNormal(μ, σ^2 * I)`) or diagonal (`MvNormal(μ, Diagonal(s))`) covariance, or a `product_distribution` of univariate components, for example `product_distribution(Bernoulli.(p))` for binary pixels. For token sequences, `CategoricalLogitsSequence` scores a cell of token ids with `missing` at padded positions on the observed positions only.

```julia
using NoLimits, Distributions, DataFrames, Lux, LinearAlgebra, Random

dec = Chain(Dense(3 => 16, tanh), Dense(16 => 64))
model = @Model begin
    @fixedEffects begin
        σ = RealNumber(0.3; scale=:log)
        Ω = RealDiagonalMatrix([1.0, 1.0])
        ζ = NNParameters(dec; function_name=:D, calculate_se=false)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        z = RandomEffect(MvNormal(zeros(2), Diagonal(Ω)); column=:ID)
    end
    @formulas begin
        img ~ MvNormal(D(vcat(z, t), ζ), σ^2 * I)
    end
end

rng = Xoshiro(1)
df = DataFrame(ID=repeat(1:10; inner=3), t=repeat([1.0, 2.0, 3.0], 10))
df.img = [rand(rng, 8, 8) for _ in 1:nrow(df)]   # one 8×8 image per row
dm = DataModel(model, df; primary_id=:ID, time_col=:t)
res = fit_model(dm, VEM(; optim_kwargs=(; maxiters=50)))
get_residuals(res; residuals=[:raw, :logscore])
```

An `MvNormal` outcome compares a matrix or higher-rank cell with its mean through `vec`, in column-major order, so an `8×8` cell and the same values as a vector of length 64 give the same log-likelihood. The decoder therefore returns a vector. A decoder that ends in a convolution ends with a `FlattenLayer()`:

```julia
dec = Chain(
    Dense(3 => 32, tanh), ReshapeLayer((4, 4, 2)),
    ConvTranspose((2, 2), 2 => 1; stride=2), FlattenLayer(),
)
```

Without the `FlattenLayer()` the output keeps the trailing batch dimension (`8×8×1×1` here), and `vec(D(vcat(z, t), ζ))` in `@formulas` is needed instead.

### Partially observed images

Unobserved elements of a cell (an occluded region, a cropped field of view, padding) are marked by `missing` entries. The log-likelihood then uses the observed elements only: for the distributions above the elements are independent given the random effects, so the observed ones keep their marginal densities. The column must have an element type that admits `missing`:

```julia
df.img = [Matrix{Union{Missing, Float64}}(x) for x in df.img]
df.img[1][1:3, 1:3] .= missing
dm = DataModel(model, df; primary_id=:ID, time_col=:t)
```

The masks are computed once by `DataModel`. The log-likelihood of every estimator, `get_loglikelihood`, `FOCEI`'s Fisher information and the `SAEM` statistics use the observed elements only; `get_residuals` reports `missing` raw residuals for the unobserved elements and a `logscore` over the observed ones, and `simulate_data` keeps them `missing` unless `replace_missings = true`. A cell with every element `missing` is skipped, as before. An `MvNormal` with a dense covariance refuses a partially observed cell: marginalising it over the missing elements is possible but not implemented.

`SAEM` and `MCEM` update a scalar fixed effect that all elements of a cell share in closed form, with the formula of the scalar outcome summed over the observed elements:

| Outcome | Closed-form target |
| --- | --- |
| `MvNormal(μ, σ^2 * I)`, `MvNormal(μ, Diagonal(fill(σ^2, n)))`, `MvNormal(μ, σ)` (deprecated by Distributions.jl) | `σ` |
| `product_distribution(Normal.(m, σ))` | `σ` |
| `product_distribution(LogNormal.(μ, σ))` | `μ` and `σ`, or `σ` with a numeric `μ` |
| `product_distribution(Exponential.(θ))` | `θ` |
| `product_distribution(Bernoulli.(p))` | `p` |
| `product_distribution(Poisson.(λ))` | `λ` |

A product may also be written as a comprehension, such as `product_distribution([Normal(m[i], σ) for i in 1:16])`. The variance may also be written `abs2(σ)`, and the diagonal as `fill(σ, n) .^ 2`, `σ^2 .* ones(n)` or `σ^2 * I(n)` with an integer or `length(...)` as `n`. Other spellings, parameters that differ between elements (a parameter vector, probabilities from a network) and parameters that also occur elsewhere in the model are estimated by the numeric M-step.

### Choice of estimator

`VEM` with `adtype = AutoEnzyme(...)` (see the next section) is the recommended estimator for image outcomes: the cost of a gradient does not grow with the number of decoder weights. Its reverse passes run on one task, whatever `serialization` is. `Laplace` with `AutoEnzyme()` also takes the outer gradient of a decoder in reverse mode, `FOCEI` keeps it in forward mode, and `SAEM` and `MCEM` evaluate the decoder many times per iteration. With many pixels, request `residuals = [:raw, :logscore]` from `get_residuals`: quantile and PIT residuals need the component marginals of every observation and are slower.

## Automatic differentiation for large networks

Every estimator differentiates with ForwardDiff by default (`adtype = AutoForwardDiff()`). Forward mode suits networks of up to a few hundred weights; its gradient cost grows with the square of the number of free parameters, and for larger networks reverse mode is faster. With the default `adtype` and more than 1000 free parameters, `fit_model` prints one `@info` message that names the reverse-mode option.

Reverse mode uses Enzyme, a weak dependency that is activated with `using Enzyme`. `MLE`, `MAP`, `Pooled`, `PooledMap`, `VEM` (Gaussian random effects only), `SAEM` and `MCEM` (both for the numeric M-step), `Laplace` and `FOCEI` accept `adtype = AutoEnzyme(...)`.

```julia
using Enzyme

AE = NoLimits.Optimization.AutoEnzyme(;
    mode=Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation=Enzyme.Duplicated,
)
res = fit_model(dm, MLE(; adtype=AE))
```

With ForwardDiff, the numeric M-step of `SAEM` and `MCEM` evaluates the model once per 12 network weights for each sample it averages over (for `SAEM` the current chains, or up to `q_store_max` snapshots with `mstep_sa_on_params = false`), so its cost grows with the number of weights; fewer chains or snapshots and a smaller M-step `maxiters` reduce it. With `AutoEnzyme()` the number of model evaluations per gradient does not depend on the number of weights. Both estimators then evaluate the differentiated M-step objective serially.

`Laplace` and `FOCEI` compute the outer gradient analytically; with `AutoEnzyme()` its derivatives with respect to the fixed effects are taken in reverse mode. `Laplace` takes all of them in reverse mode, so a network in a random-effect mean (for example a head on image or text embeddings) and a network in the observation model (a decoder, or a head on a per-row covariate) are both covered. `FOCEI` keeps the fixed effects that enter `@formulas` in forward mode and covers only the former. Where Enzyme cannot differentiate the observation model in this way, `Laplace` also keeps those fixed effects in the slower forward pass and warns once; the failure is remembered for the model and backend in the Julia session, so later gradients do not compile again. Models with a differential equation keep forward mode with both estimators. `GHQuadrature` has no reverse-mode option and rejects `AutoEnzyme()`. SimpleChains networks cannot be differentiated by Enzyme (see the tip above).

Enzyme's `strictAliasing` setting applies to the whole Julia process. Reverse mode on a model with a `@DifferentialEquation` block needs `Enzyme.API.strictAliasing!(false)`, because the ODE interpolation in OrdinaryDiffEq uses union types that Enzyme cannot analyse under the default. The full reverse-mode `Laplace` gradient for a network in `@formulas` needs the default `Enzyme.API.strictAliasing!(true)`; under `false` it can fall back to the slower forward pass for the fixed effects in `@formulas`, with the warning above. Fit models of the two kinds in separate Julia sessions, or set the flag before the first Enzyme gradient of a model.

Enzyme cannot differentiate Archimedean copulas with an estimated parameter and, under the default `strictAliasing`, a hidden Markov outcome that starts in a later row; both stop with an error from Enzyme. Under `strictAliasing!(false)`, `Laplace` with a censored `Beta` whose shape is estimated can end the Julia process.

The first fit with Enzyme compiles for several minutes: 50 to 530 s per estimator and network architecture were measured, and a changed layer width compiles again. For `MLE` and `MAP`, `objective_and_gradient(MLE(; adtype=AE), dm, θ)` computes the gradient with the method's `adtype` as the fit does; with `hessian=true` it uses ForwardDiff.

The likelihood of `MLE` and `MAP` fits (models without random effects) and of `Pooled`, `PooledMap`, `VEM`, `SAEM` and `MCEM` fits can be evaluated in single precision with `precision=Float32`; see [Float32 precision](../estimation/mle.md#Float32-precision) for the scope. Network weights, data and the network evaluation are then Float32. Under ForwardDiff, `MLE` and `MAP` also keep the optimizer iterate and the duals in Float32; under `AutoEnzyme()`, and for the methods for models with random effects, the optimizer state and the sum over individuals stay Float64. For a Lux network with 33,538 weights (three hidden layers of width 128) and 24 observations, a ForwardDiff gradient took 9.0 s in both precisions and allocated 15.3 GiB in Float64 and 7.2 GiB with the Float32 iterate. One Enzyme gradient took 0.82 ms and allocated 5.9 MiB in Float64, and 0.49 ms and 3.7 MiB with `precision = Float32`. A `VEM` fit of a network with 1,187 weights and 240 observations (30 iterations, ForwardDiff) allocated 126 GiB in Float64 and 78 GiB with `precision = Float32`.

## Practical Notes

- The `function_name` keyword controls the callable name used to invoke the approximator in model expressions. Each approximator must have a unique function name.
- Learned parameter blocks are typically declared with `calculate_se=false`, since standard error computation for high-dimensional parameter vectors is often neither feasible nor informative.
- The same `@Model` DSL is used for fixed-effects-only and mixed-effects workflows; only the presence and structure of `@randomEffects` determines whether individualization occurs.

## Where to go next

- [Model Building overview](index.md) - how the blocks fit together.
- [Model Building API](../api/model-building.md) - full constructor signatures.
- [Quickstart](../quickstart.md) - the whole workflow end to end.
