using Test
using NoLimits
using Lux
# Import ONLY the SimpleChains symbols we use — a bare `using SimpleChains` would put its
# exports (e.g. `relu`, which Lux also exports) into Main, and because the batch runner shares
# one process across files, that makes `relu`/etc. ambiguous for every later test file that
# uses them unqualified. (Same rationale as the `using Turing: MH` note in fixtures.jl.)
using SimpleChains: SimpleChain, static, TurboDense, Activation, Flatten, numparam
using DataFrames
using Distributions
using ComponentArrays
using LinearAlgebra
using ForwardDiff
using FiniteDifferences
import JLD2
using Random
using Statistics

# NNParameters accepts a SimpleChains.SimpleChain as a drop-in alternative to a Lux.Chain.
# SimpleChains parameters are natively a flat vector and the forward pass `chain(x, θ)` is
# ForwardDiff-compatible, so the SimpleChain backend works with every ForwardDiff-based fit
# (it is NOT Enzyme-differentiable — that is the documented limitation, Lux covers Enzyme).

@testset "SimpleChains NNParameters construction" begin
    chain = SimpleChain(static(2), TurboDense(tanh, 4), TurboDense(identity, 1))
    nn = NNParameters(chain; name = :nn, function_name = :NN1, seed = 0)
    @test nn.name == :nn
    @test nn.function_name == :NN1
    @test nn.chain isa SimpleChain
    @test nn.value isa Vector{Float64}
    @test length(nn.value) == numparam(chain)
    @test length(nn.value) > 0
    @test all(isinf, nn.lower) && all(<(0), nn.lower)
    @test all(isinf, nn.upper) && all(>(0), nn.upper)

    # Deterministic init by seed.
    nn_a = NNParameters(chain; function_name = :NNa, seed = 3)
    nn_b = NNParameters(chain; function_name = :NNb, seed = 3)
    nn_c = NNParameters(chain; function_name = :NNc, seed = 4)
    @test nn_a.value == nn_b.value
    @test nn_a.value != nn_c.value

    # Prior validation mirrors the Lux backend (length-based via _check_nn_prior).
    n = length(nn.value)
    nn_pv = NNParameters(chain; function_name = :NN2, seed = 0, prior = fill(Normal(), n))
    @test nn_pv.prior isa AbstractVector{<:Distribution}
    @test_throws ArgumentError NNParameters(
        chain; function_name = :NN3, prior = :not_a_prior
    )
    @test_throws ArgumentError NNParameters(
        chain; function_name = :NN4, prior = fill(Normal(), n - 1)
    )
    nn_mvn = NNParameters(
        chain; function_name = :NN5, seed = 0, prior = MvNormal(zeros(n), I)
    )
    @test nn_mvn.prior isa Distribution
    @test_throws ArgumentError NNParameters(
        chain; function_name = :NN6, prior = MvNormal(zeros(n - 1), I)
    )
end

@testset "SimpleChains model_fun plumbing + output shape" begin
    chain = SimpleChain(static(2), TurboDense(tanh, 4), TurboDense(identity, 1))
    fe = @fixedEffects begin
        σ = RealNumber(0.4)
        ζ = NNParameters(chain; function_name = :NN1, seed = 1, calculate_se = false)
    end
    mf = get_model_funs(fe)
    @test haskey(mf, :NN1)
    θ0 = get_θ0_untransformed(fe)
    p = collect(θ0.ζ)
    x = [0.3, -0.2]

    # The model function must faithfully call the SimpleChain on (x, params).
    direct = chain(x, p)
    out = mf.NN1(x, p)
    @test out isa AbstractVector            # indexable like the Lux Vector output
    @test length(out) == 1
    @test isapprox(out[1], direct[1]; rtol = 1.0e-10)
    @test mf.NN1(x, p)[1] isa Real          # `NN1(...)[1]` is a scalar usable in formulas

    # Inputs of the right eltype are not copied, a Float64 input is not promoted for Dual
    # weights, and outputs are bitwise those of the promoted call (#710).
    wide = SimpleChain(static(64), TurboDense(tanh, 4), TurboDense(identity, 1))
    few = @fixedEffects begin
        ζ = NNParameters(wide; function_name = :NNW, seed = 1)
    end
    nnw = get_model_funs(few).NNW
    θv = get_θ0_untransformed(few).ζ               # a view, as inside a model
    xw = collect(range(-1.0, 1.0; length = 64))
    @test nnw(xw, θv) == wide(xw, collect(θv))
    D = ForwardDiff.Dual{Nothing, Float64, 2}
    θd = [D(v, ForwardDiff.Partials((1.0, v))) for v in θv]
    @test nnw(xw, θd) == wide(D.(xw), θd)
    allocs(f, x, θ) = (f(x, θ); @allocated f(x, θ))
    @test allocs(nnw, xw, θv) <= 512            # a copy of θ alone is over 2 kB
    @test allocs(nnw, xw, θd) <= 512
end

@testset "SimpleChains ForwardDiff correctness" begin
    chain = SimpleChain(static(2), TurboDense(tanh, 5), TurboDense(identity, 1))
    fe = @fixedEffects begin
        ζ = NNParameters(chain; function_name = :NN1, seed = 2, calculate_se = false)
    end
    mf = get_model_funs(fe)
    p = collect(get_θ0_untransformed(fe).ζ)
    x = [0.4, -0.1]

    # Gradient w.r.t. the NN parameters matches finite differences.
    g_fd = ForwardDiff.gradient(v -> mf.NN1(x, v)[1], p)
    g_num = FiniteDifferences.grad(central_fdm(5, 1), v -> mf.NN1(x, v)[1], p)[1]
    @test all(isfinite, g_fd)
    @test isapprox(g_fd, g_num; rtol = 1.0e-5, atol = 1.0e-7)

    # Gradient w.r.t. the input also works (Duals flow through both arguments).
    gx_fd = ForwardDiff.gradient(xx -> mf.NN1(xx, p)[1], x)
    gx_num = FiniteDifferences.grad(central_fdm(5, 1), xx -> mf.NN1(xx, p)[1], x)[1]
    @test isapprox(gx_fd, gx_num; rtol = 1.0e-5, atol = 1.0e-7)
end

@testset "SimpleChains end-to-end MLE + Laplace" begin
    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        Age = [0.3, 0.3, -0.2, -0.2, 0.1, 0.1], BMI = [0.1, 0.1, 0.4, 0.4, -0.3, -0.3],
        y = [1.0, 1.1, 0.9, 1.0, 1.2, 1.05]
    )

    # Fixed-effects-only NN model -> MLE (ForwardDiff default).
    chain_mle = SimpleChain(static(2), TurboDense(tanh, 4), TurboDense(identity, 1))
    model_mle = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5, scale = :log)
            ζ = NNParameters(chain_mle; function_name = :NN1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI])
        end
        @formulas begin
            μ = NN1([x.Age, x.BMI], ζ)[1]
            y ~ Normal(μ, σ)
        end
    end
    dm_mle = DataModel(model_mle, df; primary_id = :ID, time_col = :t)
    res_mle = fit_model(dm_mle, NoLimits.MLE(optim_kwargs = (; iterations = 10)))
    @test isfinite(NoLimits.get_objective(res_mle))
    # precision = Float32 (#412): SimpleChains weights and Dual{Float32} gradients
    res32 = fit_model(dm_mle, NoLimits.MLE(optim_kwargs = (; iterations = 10)); precision = Float32)
    # Float32 iterate under ForwardDiff, Float64 after the polish (#412)
    @test eltype(NoLimits.get_raw(res32).minimizer) === (NoLimits.get_notes(res32).float64_polish.ran ? Float64 : Float32)
    @test isfinite(NoLimits.get_objective(res32))
    dm32 = NoLimits._float32_data_model(dm_mle)
    fe32 = NoLimits.get_fixed(NoLimits.get_model(dm32))
    it32 = NoLimits.get_inverse_transform(fe32)
    g32 = ForwardDiff.gradient(
        v -> -NoLimits.loglikelihood(dm32, it32(v), ComponentArray(); serialization = NoLimits.EnsembleSerial()),
        NoLimits.get_θ0_transformed(fe32)
    )
    @test eltype(g32) === Float32
    # AutoEnzyme cannot differentiate SimpleChains' kernels: refused at fit_model entry (#710).
    mle_enz = NoLimits._with_fields(
        NoLimits.MLE(), (; adtype = NoLimits.Optimization.AutoEnzyme())
    )
    @test_throws "cannot differentiate the SimpleChains network(s) ζ" fit_model(dm_mle, mle_enz)

    # NN + random effect -> Laplace (exercises the Empirical-Bayes ForwardDiff path).
    chain_lap = SimpleChain(static(1), TurboDense(tanh, 4), TurboDense(identity, 1))
    model_lap = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5, scale = :log)
            σ_η = RealNumber(0.5, scale = :log)
            ζ = NNParameters(chain_lap; function_name = :NN1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, σ_η); column = :ID)
        end
        @formulas begin
            μ = NN1([x.Age], ζ)[1] + η
            y ~ Normal(μ, σ)
        end
    end
    dm_lap = DataModel(model_lap, df; primary_id = :ID, time_col = :t)
    res_lap = fit_model(dm_lap, NoLimits.Laplace(optim_kwargs = (; iterations = 10)))
    @test isfinite(NoLimits.get_objective(res_lap))

    # calculate_formulas_obs returns the expected observation distribution.
    θ = get_θ0_untransformed(model_lap.fixed.fixed)
    obs = calculate_formulas_obs(
        model_lap, θ, ComponentArray((η = 0.1,)),
        (x = (Age = 0.3,),), (t = 0.0,)
    )
    @test obs.y isa Normal
end

@testset "SimpleChains and Lux NN backends coexist" begin
    @test_throws "NN parameter zero_width has non-finite initial parameters" NNParameters(
        Lux.Chain(Lux.Dense(1 => 0, tanh), Lux.Dense(0 => 1));
        name = :zero_width, function_name = :NN0
    )

    # Both backends usable in one session; the Lux path is unchanged.
    sc = SimpleChain(static(2), TurboDense(tanh, 3), TurboDense(identity, 1))
    lx = Lux.Chain(Lux.Dense(2, 3, tanh), Lux.Dense(3, 1))
    fe = @fixedEffects begin
        ζ_sc = NNParameters(sc; function_name = :SC, seed = 0, calculate_se = false)
        ζ_lx = NNParameters(lx; function_name = :LX, seed = 0, calculate_se = false)
    end
    mf = get_model_funs(fe)
    θ0 = get_θ0_untransformed(fe)
    x = [0.2, 0.5]
    @test mf.SC(x, collect(θ0.ζ_sc))[1] isa Real
    @test mf.LX(x, collect(θ0.ζ_lx))[1] isa Real

    # Both backends check the parameter length exactly; SimpleChains read past a short vector (#533).
    p_sc, p_lx = collect(θ0.ζ_sc), collect(θ0.ζ_lx)
    @test_throws "ζ_sc: SC was called with a parameter vector of length 9; it expects 13" mf.SC(x, p_sc[1:9])
    @test_throws DimensionMismatch mf.SC(x, [p_sc; 1.0])
    @test_throws "ζ_lx: LX was called with a parameter vector of length 12; it expects 13" mf.LX(x, p_lx[1:12])
    @test_throws DimensionMismatch mf.LX(x, [p_lx; 1.0])
    @test_throws DimensionMismatch ForwardDiff.gradient(v -> mf.SC(x, v)[1], p_sc[1:9])
end

# Regression: SimpleChains returns its output as a value only while the forward scratch fits in
# its MAXSTACK; past that it returns a view over a per-task buffer that the next call to the same
# chain reallocates. Both triggers below are silently wrong without `_sc_value`: a wide output
# needs no AD at all, and ForwardDiff nesting inflates the scratch as 8*prod(N_i+1).
@testset "SimpleChains output does not alias the reused scratch buffer" begin
    cases = (
        (SimpleChain(static(1), TurboDense(tanh, 6), TurboDense(identity, 64)), 1),
        (SimpleChain(static(8), TurboDense(tanh, 2048), TurboDense(identity, 1)), 8),
    )
    for (chain, nin) in cases
        fe = @fixedEffects begin
            zeta = NNParameters(chain; function_name = :NN1, seed = 0, calculate_se = false)
        end
        mf = get_model_funs(fe)
        p = collect(get_θ0_untransformed(fe).zeta)

        held = mf.NN1(fill(0.5, nin), p)
        snapshot = collect(held)
        mf.NN1(fill(-2.0, nin), p)          # reuses (and may reallocate) the scratch buffer
        @test collect(held) == snapshot     # the earlier result must still be its own value
    end
end

@testset "SimpleChains nested-AD agreement with a plain reference" begin
    # 1 -> 6 tanh -> 1 tanh over SimpleChains' flat layout [vec(W1); b1; vec(W2); b2].
    chain = SimpleChain(static(1), TurboDense(tanh, 6), TurboDense(tanh, 1))
    fe = @fixedEffects begin
        zeta = NNParameters(chain; function_name = :NN1, seed = 5, calculate_se = false)
    end
    mf = get_model_funs(fe)
    p = collect(get_θ0_untransformed(fe).zeta)
    reference = function (z, theta)
        W1 = reshape(view(theta, 1:6), 6, 1)
        W2 = reshape(view(theta, 13:18), 1, 6)
        h = tanh.(W1 * [z] .+ view(theta, 7:12))
        return tanh.(W2 * h .+ view(theta, 19:19))[1]
    end
    @test isapprox(mf.NN1([0.7], p)[1], reference(0.7, p); rtol = 1.0e-10)

    # Nested derivatives to the depth a Laplace outer gradient under an implicit solver reaches.
    nest(f, n) = n == 0 ? f : (z -> ForwardDiff.derivative(nest(f, n - 1), z))
    for n in 1:4
        got = nest(z -> mf.NN1([z], p)[1], n)(0.7)
        want = nest(z -> reference(z, p), n)(0.7)
        @test isfinite(got)
        @test isapprox(got, want; rtol = 1.0e-6)
    end
end

@testset "SimpleChains deep-AD fallback covers bias-free and Activation layers" begin
    cases = (
        SimpleChain(static(2), TurboDense{false}(tanh, 4), TurboDense(identity, 1)),
        SimpleChain(
            static(2), TurboDense(identity, 4), Activation(tanh),
            TurboDense(identity, 1)
        ),
    )
    nest(f, n) = n == 0 ? f : (z -> ForwardDiff.derivative(nest(f, n - 1), z))
    for chain in cases
        fe = @fixedEffects begin
            zeta = NNParameters(chain; function_name = :NN1, seed = 0, calculate_se = false)
        end
        mf = get_model_funs(fe)
        p = collect(get_θ0_untransformed(fe).zeta)
        x = [0.3, -0.2]
        # Shallow path unchanged; the build-time layout check already ran inside @fixedEffects.
        @test mf.NN1(x, p)[1] isa Real
        # Deep AD takes the fallback and must stay finite where SimpleChains does not.
        @test isfinite(nest(z -> mf.NN1(x .+ z, p)[1], 4)(0.0))
    end
end

@testset "SimpleChains architectures outside the fallback: shallow ok, deep refused" begin
    chain = SimpleChain(static(4), Flatten(1), TurboDense(identity, 1))
    fe = @fixedEffects begin
        zeta = NNParameters(chain; function_name = :NN1, seed = 0, calculate_se = false)
    end
    mf = get_model_funs(fe)
    p = collect(get_θ0_untransformed(fe).zeta)
    x = [0.1, 0.2, 0.3, 0.4]

    # Unchanged on the paths it already worked on.
    @test mf.NN1(x, p)[1] isa Real
    @test all(isfinite, ForwardDiff.gradient(v -> mf.NN1(x, v)[1], p))

    # Deep AD is refused with an actionable message rather than returning garbage.
    nest(f, n) = n == 0 ? f : (z -> ForwardDiff.derivative(nest(f, n - 1), z))
    err = try
        nest(z -> mf.NN1(x .+ z, p)[1], 4)(0.0)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing
    @test occursin("zeta", err)
    @test occursin("Lux.Chain", err)
end

# FFNNParameters: the dependency-free plain-MLP path. It wraps a core `NoLimits.FFNN`
# chain into the same `NNParameters` block, so only the forward pass and the flat layout
# are new — everything below the block is the plumbing the backends above already use.

@testset "FFNN forward pass against explicit references" begin
    # 1 -> 2 -> 1 with fixed weights; layout is [vec(W1); b1; vec(W2); b2].
    θ = [0.5, -1.5, 0.25, 0.75, 2.0, -0.5, 0.1]
    x = 0.4
    z1 = [0.5 * x + 0.25, -1.5 * x + 0.75]
    refs = (
        tanh = tanh,
        relu = z -> max(0.0, z),
        sigmoid = z -> 1 / (1 + exp(-z)),
        logistic = z -> 1 / (1 + exp(-z)),
        softplus = z -> log(1 + exp(z)),
        identity = z -> z,
        swish = z -> z / (1 + exp(-z)),
        gelu = z -> 0.5 * z * (1 + tanh(sqrt(2 / pi) * (z + 0.044715 * z^3))),
    )
    for (name, f) in Base.pairs(refs)
        net = NoLimits.FFNN((1, 2, 1), name, :identity)
        h = f.(z1)
        want = 2.0 * h[1] - 0.5 * h[2] + 0.1
        @test isapprox(net([x], θ)[1], want; rtol = 1.0e-12)
    end

    # Output activations, including the vector-valued softmax.
    net_out = NoLimits.FFNN((1, 2, 1), :identity, :logistic)
    lin = 2.0 * z1[1] - 0.5 * z1[2] + 0.1
    @test isapprox(net_out([x], θ)[1], 1 / (1 + exp(-lin)); rtol = 1.0e-12)

    θ2 = [0.5, -1.5, 0.25, 0.75, 2.0, -0.5, 1.0, 3.0, 0.1, -0.2]
    net_sm = NoLimits.FFNN((1, 2, 2), :identity, :softmax)
    out = net_sm([x], θ2)
    @test length(out) == 2
    @test isapprox(sum(out), 1.0; rtol = 1.0e-12)
    @test all(>(0), out)
    a = [2.0 * z1[1] + 1.0 * z1[2] + 0.1, -0.5 * z1[1] + 3.0 * z1[2] - 0.2]
    @test isapprox(out, exp.(a) ./ sum(exp.(a)); rtol = 1.0e-12)
    # Stable for inputs that overflow a naive exp.
    big = NoLimits.FFNN((1, 1, 2), :identity, :softmax)
    out_big = big([1.0], [1.0, 0.0, 900.0, -900.0, 0.0, 0.0])
    @test isapprox(sum(out_big), 1.0; rtol = 1.0e-12)
    @test all(isfinite, out_big)
end

@testset "FFNN activation given as Symbol, String or callable" begin
    θ = [0.5, -1.5, 0.25, 0.75, 2.0, -0.5, 0.1]
    x = [-0.3]
    from_sym = NoLimits.FFNN((1, 2, 1), :tanh, :identity)([x[1]], θ)
    @test from_sym == NoLimits.FFNN((1, 2, 1), "tanh", "identity")(x, θ)
    @test from_sym == NoLimits.FFNN((1, 2, 1), tanh, identity)(x, θ)

    # Registry misses and misplaced output-only transforms fail with actionable messages.
    err = try
        NoLimits.FFNN((1, 2, 1), :not_an_activation, :identity)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing && occursin("tanh", err) && occursin("swish", err)
    @test_throws ErrorException NoLimits.FFNN((1, 2, 1), :softmax, :identity)
    @test_throws ErrorException NoLimits.FFNN((3,), :tanh, :identity)
    @test_throws ErrorException NoLimits.FFNN((3, 0), :tanh, :identity)
    @test_throws ErrorException NoLimits.FFNN((3, 1.5), :tanh, :identity)
    # A mismatched input length is reported instead of reading past the parameters.
    @test_throws ErrorException NoLimits.FFNN((1, 2, 1), :tanh, :identity)([0.1, 0.2], θ)

    # `:logit` is no longer registered anywhere: applied to the unbounded affine output it
    # only ever threw a DomainError. Both positions report it with the same hint.
    for (a, oa) in ((:logit, :identity), (:tanh, :logit))
        err = try
            NoLimits.FFNN((1, 2, 1), a, oa)
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        @test occursin("Unknown FFNN activation :logit", err)
        @test occursin(":logistic", err) && occursin(":softmax", err)
    end

    # A wrong parameter-vector length is reported instead of being truncated (too long) or
    # raising a raw BoundsError (too short).
    net = NoLimits.FFNN((1, 2, 1), :tanh, :identity)
    for bad in (vcat(θ, 0.0), θ[1:(end - 1)])
        err = try
            net([0.1], bad)
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        @test occursin("FFNN parameter vector has length $(length(bad))", err)
        @test occursin("expects 7", err)
    end
end

@testset "FFNNParameters block, plumbing and AD" begin
    nn = FFNNParameters((2, 4, 1); name = :ζ, function_name = :NN1, seed = 0)
    @test nn isa NNParameters
    @test nn.chain isa NoLimits.FFNN
    @test length(nn.value) == 4 * (2 + 1) + 1 * (4 + 1)
    # Glorot-uniform weights, zero biases, deterministic in `seed`.
    @test all(iszero, nn.value[9:12]) && nn.value[17] == 0.0
    @test all(!iszero, nn.value[1:8]) && all(!iszero, nn.value[13:16])
    @test maximum(abs, nn.value[1:8]) <= sqrt(6 / (2 + 4))
    @test nn.value == FFNNParameters((2, 4, 1); function_name = :NNb, seed = 0).value
    @test nn.value != FFNNParameters((2, 4, 1); function_name = :NNc, seed = 1).value
    n = length(nn.value)
    @test_throws ArgumentError FFNNParameters(
        (2, 4, 1); function_name = :NNd, prior = fill(Normal(), n - 1)
    )

    fe = @fixedEffects begin
        ζ = FFNNParameters((2, 5, 1); activation = :tanh, function_name = :NN1, seed = 2)
    end
    mf = get_model_funs(fe)
    p = collect(get_θ0_untransformed(fe).ζ)
    x = [0.4, -0.1]
    @test mf.NN1(x, p) isa AbstractVector
    @test mf.NN1(x, p)[1] isa Real

    g_fd = ForwardDiff.gradient(v -> mf.NN1(x, v)[1], p)
    g_num = FiniteDifferences.grad(central_fdm(5, 1), v -> mf.NN1(x, v)[1], p)[1]
    @test isapprox(g_fd, g_num; rtol = 1.0e-6, atol = 1.0e-8)
    gx_fd = ForwardDiff.gradient(xx -> mf.NN1(xx, p)[1], x)
    gx_num = FiniteDifferences.grad(central_fdm(5, 1), xx -> mf.NN1(xx, p)[1], x)[1]
    @test isapprox(gx_fd, gx_num; rtol = 1.0e-6, atol = 1.0e-8)

    # Dual input AND Dual parameters at once, plus the nesting depth a Laplace outer
    # gradient with a Wald Hessian on top reaches (where SimpleChains returns garbage).
    mixed = ForwardDiff.derivative(
        s -> ForwardDiff.gradient(v -> mf.NN1(x .* s, v)[1], p)[1], 1.0
    )
    @test isfinite(mixed)
    nest(f, k) = k == 0 ? f : (z -> ForwardDiff.derivative(nest(f, k - 1), z))
    for k in 1:5
        @test isfinite(nest(z -> mf.NN1(x .+ z, p)[1], k)(0.0))
    end

    # A wrong call shape is caught at model-build time, as for the Lux/SimpleChains
    # backends, instead of only at fit time from inside the AD-typed objective.
    @test NoLimits._nl_fun_in_dim(nn) == 2
    err = try
        @Model begin
            @fixedEffects begin
                σ = RealNumber(0.5, scale = :log)
                ζ = FFNNParameters((2, 5, 1); function_name = :NN1, seed = 2)
            end
            @covariates begin
                t = Covariate()
            end
            @formulas begin
                μ = NN1([t], ζ)[1]
                y ~ Normal(μ, σ)
            end
        end
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing
    @test occursin("expects a length-2 input vector; got length 1", err)
end

@testset "FFNN and SimpleChains agree on identical copied weights" begin
    chain = SimpleChain(static(2), TurboDense(tanh, 3), TurboDense(identity, 1))
    fe = @fixedEffects begin
        ζ_sc = NNParameters(chain; function_name = :SC, seed = 7, calculate_se = false)
        ζ_ff = FFNNParameters((2, 3, 1); function_name = :FF, seed = 0)
    end
    mf = get_model_funs(fe)
    p = collect(get_θ0_untransformed(fe).ζ_sc)
    @test length(p) == length(get_θ0_untransformed(fe).ζ_ff)
    for x in ([0.2, 0.5], [-1.3, 0.0])
        @test isapprox(mf.FF(x, p)[1], mf.SC(x, p)[1]; rtol = 1.0e-12)
    end
    @test isapprox(
        ForwardDiff.gradient(v -> mf.FF([0.2, 0.5], v)[1], p),
        ForwardDiff.gradient(v -> mf.SC([0.2, 0.5], v)[1], p); rtol = 1.0e-10
    )
    # whole numbers as inputs are scaled, but not the tokens of an embedding; duals come from an implicit solver
    emb = get_model_funs(
        @fixedEffects begin
            ζ = NNParameters(Chain(Embedding(9 => 2), WrappedFunction(x -> sum(x; dims = 2)), Dense(2 => 1)); function_name = :EMB)
        end
    ).EMB
    for (f, scaled) in ((mf.SC, true), (mf.FF, true), (emb, false))
        r = NoLimits._InputRecorder(f)
        w = f === emb ? collect(0.1:0.1:2.1) : p
        r([3, 4], w)
        r([5, 8], w)
        if scaled
            r(ForwardDiff.Dual.([1.0, 1.0], 1.0), w)
            g = NoLimits._scaled_from_record(r, :NN)
            @test g.center == [4.0, 6.0] && g.scale == [2.0, 4.0]
        else
            @test (@test_logs (:warn, r"inputs of NN are not scaled") NoLimits._scaled_from_record(r, :NN)) === f
        end
    end
    # A covariate symbol may hold a vector cell, so `NN(emb, ζ)` passes the static check (#707).
    calls = Any[:(SC(emb, ζ_sc)[1]), :(FF(emb, ζ_ff)[1])]
    @test NoLimits._nl_check_model_fun_calls(calls, fe, NoLimits._nl_scalar_syms(fe)) === nothing
end

@testset "_dense_vjp ≡ ForwardDiff" begin
    lux = NoLimits.get_model_funs(
        @fixedEffects begin
            ζ = NNParameters(Chain(Dense(3 => 5, tanh), Dense(5 => 2; use_bias = false)); function_name = :NNL)
        end
    ).NNL
    rng = NoLimits.Random.Xoshiro(1)
    X, Ȳ = randn(rng, 3, 4), randn(rng, 2, 4)
    for (f, n) in ((lux, 30), (NoLimits.FFNN((3, 5, 4, 2), :softplus, :sigmoid), 54), (NoLimits.FFNN((3, 2), :tanh, :relu), 8))
        w0 = randn(rng, n)
        ref = ForwardDiff.gradient(w -> sum(k -> dot(Ȳ[:, k], f(X[:, k], w)), 1:4), w0)
        @test NoLimits._dense_vjp(f, X, w0, Ȳ) ≈ ref rtol = 1.0e-12
    end
    @test NoLimits._dense_layers(NoLimits.FFNN((3, 2), :tanh, :softmax)) === nothing
end

@testset "FFNNParameters end-to-end Laplace fit" begin
    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        Age = [0.3, 0.3, -0.2, -0.2, 0.1, 0.1],
        y = [1.0, 1.1, 0.9, 1.0, 1.2, 1.05]
    )
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5, scale = :log)
            σ_η = RealNumber(0.5, scale = :log)
            ζ = FFNNParameters((1, 4, 1); activation = :tanh, function_name = :NN1)
            κ = FFNNParameters((1, 100, 1); activation = :softplus, function_name = :NN2)   # above `_XSPLIT_RE_MIN`
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @randomEffects begin
            η = RandomEffect(Normal(NN2([x.Age], κ)[1], σ_η); column = :ID)
        end
        @formulas begin
            μ = NN1([x.Age], ζ)[1] + exp(η)
            y ~ Normal(μ, σ)
        end
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace(optim_kwargs = (; iterations = 10)))
    @test isfinite(NoLimits.get_objective(res))
    @test all(isfinite, collect(NoLimits.get_params(res).untransformed.ζ))

    # backpropagated networks (`_dense_layers`) against the unsplit forward-mode gradient
    θ = NoLimits.get_θ0_untransformed(model.fixed.fixed)
    llc = NoLimits.build_ll_cache(dm)
    for c in (NamedTuple(), (; η = Dict(1 => 0.1)))   # a fixed level: κ stays in θ
        _, infos, cc = NoLimits._build_re_batch_infos(dm, c)
        n = length(infos)
        s = NoLimits._xsplit_table(dm, infos, θ, cc, llc)[2]
        @test s.dense && length(s.w) == length(θ.ζ) + (isempty(c) ? length(θ.κ) : 0)
        for m in (NoLimits.Laplace(), NoLimits.FOCEI())
            inner = NoLimits._resolve_inner_options(m.inner, dm)
            og() = NoLimits._laplace_objective_and_grad(
                dm, infos, θ, cc, llc, NoLimits._init_laplace_eval_cache(n, Float64);
                inner, hessian = m.hessian, cache_opts = m.cache, rng = NoLimits.Random.Xoshiro(0),
                multistart = NoLimits._resolve_multistart_options(m.multistart, inner),
                serialization = NoLimits.EnsembleSerial(), hmode = NoLimits._dev_curvature(m)
            )
            o1, g1, _ = og()
            NoLimits._XSPLIT[] = false
            o0, g0, _ = try
                og()
            finally
                NoLimits._XSPLIT[] = true
            end
            @test o1 == o0
            @test isapprox(collect(g1), collect(g0); rtol = 1.0e-10)
        end
    end

    # the M-step of SAEM keeps the gradient of the penalty: a very large one pulls the weights to 0
    s = get_params(fit_model(dm, NoLimits.SAEM(; maxiters = 50, progress = false); penalty = (; ζ = 1.0e6, κ = 1.0e6)); scale = :untransformed)
    @test maximum(abs, [s.ζ; s.κ]) < 1.0e-3

    # inputs far from size 1
    rng = Xoshiro(3)
    age = 20 .+ 60 .* rand(rng, 25)
    sim(age) = DataFrame(
        ID = repeat(eachindex(age); inner = 4), t = repeat(0.0:3.0, length(age)), Age = repeat(age; inner = 4),
        y = repeat(sin.(age ./ 12) .+ 0.2 .* randn(rng, length(age)); inner = 4) .+ 0.2 .* randn(rng, 4 * length(age))
    )
    dm = DataModel(model, sim(age); primary_id = :ID, time_col = :t)
    @testset "scale_inputs" begin
        dms = scale_inputs(dm)
        f, g = get_model_funs(model).NN1, get_model_funs(get_model(dms)).NN1
        w = get_θ0_untransformed(get_fixed(model)).ζ
        m, s = mean(age), 2 * std(age; corrected = false)
        @test g([40.0], w) ≈ f([(40.0 - m) / s], w)
        # the stacked and the plain call agree; new data keep the numbers of the training data
        xs = [[30.0], [50.0]]
        @test NoLimits._model_fun_batch(g, xs, w, true) ≈ [g(x, w) for x in xs]
        X, Ȳ = [30.0 50.0], [1.0 -2.0]
        @test NoLimits._dense_vjp(g, X, w, Ȳ) ≈ ForwardDiff.gradient(w -> g(X[:, 1], w)[1] - 2 * g(X[:, 2], w)[1], collect(w))
        dmn = DataModel(get_model(dms), sim(age[1:3] .+ 5); primary_id = :ID, time_col = :t)
        @test get_model_funs(get_model(dmn)).NN1([40.0], w) == g([40.0], w)
        @test_throws ArgumentError scale_inputs(dms)
        # the Float32 copy of the model has the same scaling
        g32 = get_model_funs(get_model(NoLimits._float32_data_model(dms))).NN1
        @test g32(Float32[40], Float32.(w)) isa Vector{Float32}
        @test g32(Float32[40], Float32.(w)) ≈ g([40.0], w) rtol = 1.0e-5
        # an input that does not vary is centred only
        dmc = scale_inputs(DataModel(model, sim(fill(50.0, 5)); primary_id = :ID, time_col = :t))
        @test get_model_funs(get_model(dmc)).NN1([51.0], w) ≈ f([1.0], w)
    end
    @testset "penalty = :auto" begin
        # quadratic -log L: the update stops where the evidence is stationary
        A = randn(rng, 6, 4)
        H, w0 = A' * A, randn(rng, 4)
        Λ(λ) = Diagonal(λ[[1, 1, 2, 2]])
        what(λ) = (H + Λ(λ)) \ (H * w0)
        next(λ) = NoLimits._penalty_update(H, what(λ), [1:2, 3:4], λ)
        λ = [1.0, 1.0]
        foreach(_ -> λ = next(λ)[1], 1:500)
        V(λ) = (w = what(λ); dot(w - w0, H, w - w0) / 2 + dot(w, Λ(λ), w) / 2 + next(λ)[3])
        @test maximum(abs, only(FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), l -> V(exp.(l)), log.(λ)))) < 1.0e-6
        @test V(λ) < min(V(λ ./ 2), V(2 .* λ), V(λ .* [2, 1]), V(λ .* [1, 2]))
        @test next(λ)[3] ≈ (logdet(H / Λ(λ) + I) + sum(λ .- log.(λ))) / 2

        dms = scale_inputs(dm)
        constants = (; κ = zeros(length(θ.κ)))
        res = fit_model(dms, NoLimits.Laplace(); constants, penalty = (; ζ = :auto))
        a = get_notes(res).auto_penalty
        w = get_params(res; scale = :untransformed).ζ
        # one λ per layer
        @test 1 < a.edf.ζ < length(w)
        @test NoLimits.get_fit_kwargs(res).penalty.ζ == [fill(a.lambda.ζ[1] / 2, 8); fill(a.lambda.ζ[2] / 2, 5)]
        @test NoLimits._penalty_groups(SoftTreeParameters(2, 2; function_name = :ST)) == [1:9, 10:13]
        # a saved fit needs the DataModel with the same scaling
        path = NoLimits.save_fit(joinpath(mktempdir(), "fit.jld2"), res)
        @test NoLimits._data_fingerprint(scale_inputs(dm)) == NoLimits._data_fingerprint(dms)
        @test NoLimits.get_loglikelihood(NoLimits.load_fit(path; dm = scale_inputs(dm))) ≈ NoLimits.get_loglikelihood(res)
        @test_logs (:warn, r"fingerprint") match_mode = :any NoLimits.load_fit(path; dm)
        # the smooth effect of age is found
        fun(w) = [get_model_funs(get_model(dms)).NN1([x], w)[1] for x in age]
        @test cor(fun(w), sin.(age ./ 12)) > 0.9
        # also in an outcome of size 100, where the first λ is far too large
        big = sim(age)
        big.y .*= 100
        dmb = scale_inputs(DataModel(model, big; primary_id = :ID, time_col = :t))
        @test get_notes(fit_model(dmb, NoLimits.Laplace(); constants, penalty = (; ζ = :auto))).auto_penalty.edf.ζ > 2

        # :cv takes a multiple of this λ if it is clearly better
        @test NoLimits._cv_winner(([0.0, 0.0, 0.0], [1.0, 1.0, 1.2], [2.0, -Inf, 2.0])) == 2
        @test NoLimits._cv_winner(([0.0, 0.0, 0.0], [3.0, -2.0, 0.0])) == 1
        @test NoLimits._cv_winner(([0.0, NaN, 0.0], [-1.0, -2.0, 0.0])) == 2
        # a person whose solves all fail at a factor has no score there
        @test NoLimits._align_scores((Dict(1 => 0.0, 2 => 1.0), Dict(2 => 3.0))) == ([0.0, 1.0], [-Inf, 3.0])
        # nothing to choose for a block that is held constant
        rc = @test_logs (:warn, r"fixed through constants") match_mode = :any fit_model(
            dms, NoLimits.Laplace(); constants = (; constants..., ζ = w), penalty = (; ζ = :cv)
        )
        @test !haskey(get_notes(rc), :cv_penalty)
        rcv = fit_model(dms, NoLimits.Laplace(); constants, penalty = (; ζ = :cv))
        c = get_notes(rcv).cv_penalty
        @test c.scores[findfirst(==(c.factor), c.factors)] >= first(c.scores)
        @test c.lambda.ζ == c.factor .* a.lambda.ζ
        @test NoLimits.get_fit_kwargs(rcv).penalty.ζ ≈ c.factor .* NoLimits.get_fit_kwargs(res).penalty.ζ
        @test cor(fun(get_params(rcv; scale = :untransformed).ζ), sin.(age ./ 12)) > 0.9

        ms = NoLimits.Multistart(; dists = (; σ = LogNormal(-1.0, 0.5)), n_draws_requested = 1, n_draws_used = 1, progress = false)
        @test_throws ArgumentError fit_model(ms, dms, NoLimits.Laplace(); constants, penalty = (; ζ = :cv))
        r = fit_model(ms, dms, NoLimits.Laplace(); constants, penalty = (; ζ = :auto))
        @test r.scores_ok[1] ≈ get_objective(r) + get_notes(r).auto_penalty.log_volume
        @test_logs (:warn, r"no penalty") match_mode = :any fit_model(ms, dms, NoLimits.Laplace(optim_kwargs = (; iterations = 2)); constants)
        @test_throws ArgumentError fit_model(dms, NoLimits.Laplace(); penalty = (; σ = :auto))
        @test_throws ErrorException fit_model(dms, NoLimits.Laplace(); penalty = (; nope = :auto))
        @test_throws ErrorException fit_model(dms, NoLimits.Laplace(); penalty = (; ζ = [1.0, 2.0]))
        @test_throws ArgumentError fit_model(dms, NoLimits.MLE(); penalty = (; ζ = :auto))
    end
end
