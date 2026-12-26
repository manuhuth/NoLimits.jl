using Test
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra
using Lux
using ForwardDiff
using ComponentArrays

@testset "FixedEffects macro" begin
    # Full-scale example to validate parsing, names, transforms, and model_funs.
    chain1 = Chain(
        Dense(2, 8, relu),
        Dense(8, 4, relu),
        Dense(4, 1)
    )
    chain2 = Chain(
        Dense(2, 8, relu),
        Dense(8, 4, relu),
        Dense(4, 1)
    )
    knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]

    fe = @fixedEffects begin
        β_x = RealVector(
            rand(2),
            scale = [:identity, :identity],
            lower = [-Inf, -Inf], upper = [Inf, Inf],
            prior = MvNormal(zeros(2), diagm(0 => ones(2))),
            calculate_se = true
        )

        λ12 = RealNumber(
            0.05, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(0.0, 1.0), calculate_se = true
        )
        λ21 = RealNumber(
            0.05, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(0.0, 1.0), calculate_se = true
        )

        α_lp1 = RealNumber(
            5.0, scale = :identity, lower = 1.0, upper = 10.0,
            prior = Normal(5.0, 2.0), calculate_se = true
        )
        α_lp2 = RealNumber(
            5.0, scale = :identity, lower = 1.0, upper = Inf,
            prior = Normal(5.0, 2.0), calculate_se = true
        )

        α_dyn = RealVector(
            fill(1.0, 5),
            scale = fill(:log, 5),
            lower = fill(1.0e-12, 5), upper = fill(Inf, 5),
            prior = MvNormal(zeros(5), diagm(0 => ones(5))),
            calculate_se = true
        )

        β_dyn = RealVector(
            fill(0.5, 5),
            scale = fill(:log, 5),
            lower = fill(1.0e-12, 5), upper = fill(Inf, 5),
            prior = MvNormal(zeros(5), diagm(0 => ones(5))),
            calculate_se = true
        )

        κ = RealNumber(
            0.1, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(0.5), calculate_se = true
        )
        γ = RealNumber(
            0.5, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(1.0), calculate_se = true
        )
        δ = RealNumber(
            0.2, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(1.0), calculate_se = true
        )
        ϵ3 = RealNumber(
            0.01, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(0.1), calculate_se = true
        )

        ω = RealNumber(
            1.0, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(2.0), calculate_se = true
        )

        sat_scale = RealNumber(
            1.0, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(2.0), calculate_se = true
        )
        hill_K = RealNumber(
            1.0, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(2.0), calculate_se = true
        )
        hill_n = RealNumber(
            2.0, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(2.0), calculate_se = true
        )

        μ = RealVector(
            zeros(3), scale = [:identity, :identity, :identity],
            lower = [-Inf, -Inf, -Inf], upper = [Inf, Inf, Inf],
            prior = MvNormal(zeros(3), diagm(0 => ones(3))), calculate_se = true
        )

        σ_α = RealNumber(
            2.5, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(2.5), calculate_se = true
        )
        σ_β = RealNumber(
            2.5, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(2.5), calculate_se = true
        )
        σ_η = RealNumber(
            1.0, scale = :log, lower = 1.0e-12, upper = Inf,
            prior = Normal(1.0), calculate_se = true
        )

        Γ = SoftTreeParameters(2, 10; function_name = :ST, calculate_se = false)
        ζ1 = NNParameters(chain1; function_name = :NN1, calculate_se = false)
        ζ2 = NNParameters(chain2; function_name = :NN2, calculate_se = false)
        sp = SplineParameters(knots; function_name = :SP1, degree = 2, calculate_se = true)

        σ_ϵ = RealNumber(2.0, scale = :log, lower = 1.0e-12, upper = Inf, calculate_se = true)
        ψ = NPFParameter(1, 10, seed = 123, calculate_se = false)

        Ω = RealPSDMatrix(
            [1 0 0; 0 1 0; 0 0 1],
            scale = :cholesky,
            prior = Wishart(4, Matrix(I, 3, 3))
        )

        Σ_y3 = RealPSDMatrix(
            [1 0; 0 1],
            scale = :cholesky,
            prior = Wishart(3, Matrix(I, 2, 2))
        )
    end

    @test :β_x in get_names(fe)
    @test :Ω in get_names(fe)
    @test !isempty(get_flat_names(fe))
    @test length(get_se_mask(fe)) == length(get_flat_names(fe))

    # Transform/inverse round-trip for a simple component array.
    θ_un = get_inverse_transform(fe)(get_θ0_transformed(fe))
    θ_rt = get_inverse_transform(fe)(get_transform(fe)(θ_un))
    @test length(θ_rt) == length(θ_un)
    @test isapprox(θ_rt.Ω, θ_un.Ω; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(θ_rt.λ12, θ_un.λ12; rtol = 1.0e-6, atol = 1.0e-8)

    # Model function registry should include NN and SoftTree entries.
    @test haskey(get_model_funs(fe), :NN1)
    @test haskey(get_model_funs(fe), :NN2)
    @test haskey(get_model_funs(fe), :ST)
    @test haskey(get_model_funs(fe), :SP1)
    y_sp = get_model_funs(fe).SP1(0.25, NoLimits.get_params(fe).sp.value)
    @test y_sp isa Number

    # Priors are collected per block (some are proper distributions).
    @test length(keys(get_priors(fe))) == length(get_names(fe))
    @test any(p -> p isa Distribution, values(get_priors(fe)))

    # Logprior with namedtuple priors.
    priors = get_priors(fe)
end

@testset "FixedEffects edge cases" begin
    # A shared function_name used to resolve silently to the last block (F26).
    @test_throws "share the function_name NN1" @fixedEffects begin
        ζ = FFNNParameters((1, 3, 1); function_name = :NN1, seed = 1)
        ξ = FFNNParameters((1, 3, 1); activation = :relu, function_name = :NN1, seed = 2)
    end

    # A scalar named like a generated component would duplicate summary rows (#473).
    @test_throws "generated component of `beta`" @fixedEffects begin
        beta = RealVector([0.5, 0.2])
        beta_1 = RealNumber(0.9)
    end
    @test_throws "generated component of `p`" @fixedEffects begin
        p = ProbabilityVector([0.4, 0.4, 0.2])
        p_3 = RealNumber(0.9)
    end
    @test_throws "generated component of `Ω`" @fixedEffects begin
        Ω = RealPSDMatrix([1.0 0.0; 0.0 1.0])
        Ω_2_1 = RealNumber(0.9)
    end

    # Mixed-scale vector should only log-transform select elements.
    fe2 = @fixedEffects begin
        v = RealVector(
            [1.0, 2.0], scale = [:log, :identity], lower = [1.0e-6, -Inf], upper = [Inf, Inf]
        )
    end
    θt = get_transform(fe2)(get_θ0_untransformed(fe2))
    @test θt.v[1] ≈ log(1.0)
    @test θt.v[2] ≈ 2.0

    # PSD matrix should transform to a vector in transformed space.
    fe3 = @fixedEffects begin
        Ω = RealPSDMatrix([1.0 0.0; 0.0 1.0], scale = :cholesky)
    end
    θt3 = get_transform(fe3)(get_θ0_untransformed(fe3))
    @test θt3.Ω isa AbstractVector

    θrt3 = get_inverse_transform(fe3)(get_transform(fe3)(get_θ0_untransformed(fe3)))
    @test isapprox(θrt3.Ω, get_θ0_untransformed(fe3).Ω; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "FixedEffects examples" begin
    # Minimal example with mixed scales.
    fe = @fixedEffects begin
        a = RealNumber(2.0, scale = :log, lower = 1.0e-6, upper = Inf)
        b = RealVector(
            [1.0, 2.0], scale = [:identity, :log], lower = [-Inf, 1.0e-6], upper = [Inf, Inf]
        )
    end
    θt = get_transform(fe)(get_θ0_untransformed(fe))
    @test θt.a ≈ log(2.0)
    @test θt.b[1] ≈ 1.0
    @test θt.b[2] ≈ log(2.0)

    # PSD example with matrix-exponential transform.
    fe_psd = @fixedEffects begin
        Ω = RealPSDMatrix([1.2 0.1; 0.1 1.1], scale = :expm)
    end
    θt_psd = get_transform(fe_psd)(get_θ0_untransformed(fe_psd))
    @test θt_psd.Ω isa AbstractVector
    @test length(θt_psd.Ω) == 3
    θrt_psd = get_inverse_transform(fe_psd)(θt_psd)
    @test isapprox(θrt_psd.Ω, get_θ0_untransformed(fe_psd).Ω; rtol = 1.0e-6, atol = 1.0e-8)
    # `:expm` coordinates are the upper triangle column by column, and the flat names
    # must say which entry each one is (#306).
    fe_psd3 = @fixedEffects begin
        Ω = RealPSDMatrix([1.2 0.1 0.0; 0.1 1.1 0.0; 0.0 0.0 1.3], scale = :expm)
    end
    @test get_flat_names(fe_psd3) ==
        [:Ω_1_1, :Ω_1_2, :Ω_2_2, :Ω_1_3, :Ω_2_3, :Ω_3_3]
end

@testset "FixedEffects mixtures" begin
    # Defaults only: all scales identity with default bounds.
    fe_default = @fixedEffects begin
        a = RealNumber(1.0)
        v = RealVector([1.0, 2.0, 3.0])
    end
    @test get_transform(fe_default)(get_θ0_untransformed(fe_default)).a ≈ 1.0
    @test get_transform(fe_default)(get_θ0_untransformed(fe_default)).v == [1.0, 2.0, 3.0]
    @test get_params(fe_default).a.calculate_se
    @test get_params(fe_default).v.calculate_se
    @test all(get_se_mask(fe_default))

    # Mixed log + identity vector with default bounds on log entries.
    fe_mix = @fixedEffects begin
        v = RealVector([1.0, 2.0, 3.0], scale = [:log, :identity, :log])
    end
    θt_mix = get_transform(fe_mix)(get_θ0_untransformed(fe_mix))
    @test θt_mix.v[1] ≈ log(1.0)
    @test θt_mix.v[2] ≈ 2.0
    @test θt_mix.v[3] ≈ log(3.0)

    # PSD matrix with cholesky transform.
    fe_chol = @fixedEffects begin
        Ω = RealPSDMatrix([2.0 0.1; 0.1 1.0], scale = :cholesky)
    end
    θt_chol = get_transform(fe_chol)(get_θ0_untransformed(fe_chol))
    @test θt_chol.Ω isa AbstractVector
    # Lower triangle only: n(n+1)/2 free coords, not the full n^2 factor.
    @test length(θt_chol.Ω) == 3
    θrt_chol = get_inverse_transform(fe_chol)(θt_chol)
    @test isapprox(θrt_chol.Ω, get_θ0_untransformed(fe_chol).Ω; rtol = 1.0e-6, atol = 1.0e-8)
    @test !get_params(fe_chol).Ω.calculate_se

    # Diagonal matrix parameters should log-transform elementwise.
    fe_diag = @fixedEffects begin
        D = RealDiagonalMatrix([1.0, 2.0, 3.0])
    end
    θt_diag = get_transform(fe_diag)(get_θ0_untransformed(fe_diag))
    @test θt_diag.D ≈ log.([1.0, 2.0, 3.0])
    θrt_diag = get_inverse_transform(fe_diag)(θt_diag)
    @test isapprox(θrt_diag.D, [1.0, 2.0, 3.0]; rtol = 1.0e-6, atol = 1.0e-8)
    @test !get_params(fe_diag).D.calculate_se

    # Bare use as the covariance of a multivariate distribution (#502).
    sd_warn(re_exprs, formula_exprs = [], lines = []) =
        NoLimits._nl_warn_sd_diagonals(fe_diag, re_exprs, formula_exprs, lines)
    hit = (:warn, r"RealDiagonalMatrix parameter D ")
    for ex in (
            :(MvNormal(μ, D)), :(MvNormal(D)), :(MvLogNormal(μ, D)), :(MvLogitNormal(μ, D)),
            :(Distributions.MvNormal(μ, D)), :(HMM(P, (MvNormal(a, D), MvNormal(b, D)))),
        )
        @test_logs hit sd_warn([ex])
        @test_logs hit sd_warn([], [ex])
    end
    # one warning per parameter, and renaming lines are followed
    @test_logs hit sd_warn([:(MvNormal(μ, D))], [:(MvNormal(μ, D))])
    @test_logs hit sd_warn([], [:(MvNormal(μ, S2))], [:S => :D, :S2 => :S])
    for ex in (
            :(MvNormal(μ, Diagonal(D))), :(MvNormal(μ, Diagonal(D .^ 2))), :(MvNormal(D, Ω)),
            :(MvNormal(μ, D[1])), :(Normal(D[1], D[2])), :(MvNormal(μ, Ω)),
        )
        @test_logs sd_warn([ex], [ex], [:S => :(Diagonal(D))])
    end
end

@testset "FixedEffects edge coverage" begin
    # Log-scaled scalar with default bounds should not error on transform.
    fe_log = @fixedEffects begin
        a = RealNumber(2.0, scale = :log)
    end
    θt_log = get_transform(fe_log)(get_θ0_untransformed(fe_log))
    @test θt_log.a ≈ log(2.0)
    θrt_log = get_inverse_transform(fe_log)(θt_log)
    @test isapprox(θrt_log.a, 2.0; rtol = 1.0e-6, atol = 1.0e-8)

    # RealVector with mixed bounds and log scale should keep -Inf handled safely.
    fe_log_vec = @fixedEffects begin
        v = RealVector(
            [1.0, 2.0], scale = [:log, :log], lower = [-Inf, 1.0e-6], upper = [Inf, Inf]
        )
    end
    θt_lv = get_transform(fe_log_vec)(get_θ0_untransformed(fe_log_vec))

    # Include all advanced parameter types in a single block.
    chain = Chain(Dense(2, 3, relu), Dense(3, 1))
    fe_all = @fixedEffects begin
        nn = NNParameters(chain; function_name = :NNX)
        st = SoftTreeParameters(2, 2; function_name = :STX)
        npf = NPFParameter(2, 2)
        Ω = RealPSDMatrix([1.0 0.2; 0.2 1.0], scale = :cholesky)
    end
    @test haskey(get_model_funs(fe_all), :NNX)
    @test haskey(get_model_funs(fe_all), :STX)
    θt_all = get_transform(fe_all)(get_θ0_untransformed(fe_all))
    @test θt_all.Ω isa AbstractVector
end

@testset "FixedEffects model_funs and SE masks" begin
    # Verify model_funs are callable and SE mask aligns with calculate_se.
    chain = Chain(Dense(2, 3, relu), Dense(3, 1))
    knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
    fe = @fixedEffects begin
        a = RealNumber(1.0, calculate_se = true)
        b = RealNumber(2.0, calculate_se = false)
        nn = NNParameters(chain; function_name = :NNX, calculate_se = false)
        st = SoftTreeParameters(2, 2; function_name = :STX, calculate_se = true)
        sp = SplineParameters(knots; function_name = :SPX, degree = 2, calculate_se = true)
    end

    @test haskey(get_model_funs(fe), :NNX)
    @test haskey(get_model_funs(fe), :STX)
    @test haskey(get_model_funs(fe), :SPX)

    # NN model fun should run with parameter vector.
    nn_vals = NoLimits.get_params(fe).nn.value
    y_nn = get_model_funs(fe).NNX([0.1, 0.2], nn_vals)
    @test length(y_nn) == 1
    # Integer features into a Dense first layer are still converted to one float column.
    @test get_model_funs(fe).NNX([1, 2], nn_vals) ≈ get_model_funs(fe).NNX([1.0, 2.0], nn_vals)
    # A covariate symbol may hold a vector cell (#707).
    @test NoLimits._nl_check_model_fun_calls(Any[:(NNX(emb, nn)[1])], fe, NoLimits._nl_scalar_syms(fe)) === nothing

    # SoftTree model fun should run with parameter vector.
    st_vals = NoLimits.get_params(fe).st.value
    y_st = get_model_funs(fe).STX([0.1, 0.2], st_vals)
    @test length(y_st) == NoLimits.get_params(fe).st.n_output

    sp_vals = NoLimits.get_params(fe).sp.value
    y_sp = get_model_funs(fe).SPX(0.25, sp_vals)
    @test y_sp isa Number

    # SE mask should include a and st, but not b or nn.
    se_names = Set(get_se_names(fe))
    @test :a in se_names
    @test :b ∉ se_names
end

@testset "Lux NN inputs: token ids and conv images (#707)" begin
    emb_chain = Chain(Embedding(10 => 3), WrappedFunction(x -> sum(x; dims = 2)), Dense(3 => 1))
    conv_chain = Chain(Conv((2, 2), 2 => 1, tanh), FlattenLayer(), Dense(4 => 1))
    fe = @fixedEffects begin
        e = NNParameters(emb_chain; function_name = :NNE)
        c = NNParameters(conv_chain; function_name = :NNC)
    end
    mf = get_model_funs(fe)
    pe = collect(NoLimits.get_params(fe).e.value)
    pc = collect(NoLimits.get_params(fe).c.value)

    # Embedding asserts integer input, so these calls only run if the ids arrive unconverted.
    tok = [3, 1, 7, 7]
    W = reshape(pe[1:30], 3, 10)
    want = pe[31:33]' * vec(sum(W[:, tok]; dims = 2)) + pe[34]
    @test mf.NNE(tok, pe)[1] ≈ want
    @test ForwardDiff.gradient(v -> mf.NNE(tok, v)[1], pe)[31:33] ≈ vec(sum(W[:, tok]; dims = 2))
    @test mf.NNE(reshape(tok, 4, 1), pe)[1] ≈ want
    @test NoLimits._nl_fun_in_dim(NoLimits.get_params(fe).e) === nothing

    # A (W, H, C) cell gets the batch dimension; (W, H, C, 1) keeps working.
    img = reshape(collect(range(-1.0, 1.0; length = 18)), 3, 3, 2)
    y4 = mf.NNC(reshape(img, 3, 3, 2, 1), pc)
    @test mf.NNC(img, pc) ≈ y4
    @test ForwardDiff.gradient(v -> mf.NNC(img, v)[1], pc) ≈ ForwardDiff.gradient(v -> mf.NNC(reshape(img, 3, 3, 2, 1), v)[1], pc)
    @test_throws "(W, H, C)" mf.NNC(img[:, :, 1], pc)

    # Stacked evaluation (#406) equals the per-sample calls, also with dual weights.
    toks = [[3, 1, 7, 7], [2, 2, 9, 4], [10, 5, 1, 3]]
    imgs = [img, 2 .* img, img .^ 2]
    pd = ForwardDiff.Dual{Nothing}.(pc, 1.0)
    for (f, xs, w) in ((mf.NNE, toks, pe), (mf.NNC, imgs, pc), (mf.NNC, imgs, pd))
        ref = map(x -> f(x, w), xs)
        y = NoLimits._model_fun_stacked(f, xs, w)
        @test typeof(y) == typeof(ref) && all(y .≈ ref)
        @test NoLimits._model_fun_stack_ok(f, xs, w)
        @test NoLimits._model_fun_batch(f, xs, w, true) == y
        @test NoLimits._model_fun_batch(f, xs, w, false) == ref
    end
    @test !NoLimits._model_fun_stack_ok(mf.NNE, [[1, 2], [1, 2, 3]], pe)   # ragged: no stacking
    @test !NoLimits._model_fun_stack_ok(mf.NNE, toks[1:1], pe)
    # a chain mixing the samples of a batch is caught and evaluated per sample
    mix = Chain(Dense(2 => 2), WrappedFunction(x -> x .- sum(x; dims = 2)))
    fm = @fixedEffects begin
        m = NNParameters(mix; function_name = :NNM)
    end
    pm = collect(NoLimits.get_params(fm).m.value)
    xv = [[1.0, 2.0], [0.5, -1.0]]
    @test !NoLimits._model_fun_stack_ok(get_model_funs(fm).NNM, xv, pm)
    # model functions without a stacked form loop
    @test NoLimits._model_fun_stacked((x, w) -> x, xv, pm) === nothing
    @test NoLimits._model_fun_batch((x, w) -> 2 .* x, xv, pm, true) == [2 .* x for x in xv]
end

# Bytes of one call, inside a function so that no global dispatch is counted.
_fe_nn_alloc(f, x, θ) = (f(x, θ); @allocated f(x, θ))

@testset "Lux NN Float64 call does not copy the weights (#708)" begin
    ext = Base.get_extension(NoLimits, :NoLimitsLuxExt)
    allocs = Int[]
    for n in (16, 1024)
        fe = @fixedEffects begin
            ζ = NNParameters(Chain(Dense(n, 8, tanh), Dense(8, 1)); function_name = :NN)
        end
        f = get_model_funs(fe).NN
        θ = collect(NoLimits.get_params(fe).ζ.value)
        x = collect(range(-1.0, 1.0; length = n))
        # same result as the owned arrays that Enzyme gets
        owned = ext._nn_take(Float64, θ, f.plan)
        @test f(x, θ) == first(Lux.apply(f.chain, reshape(copy(x), :, 1), owned, f.st))[:, 1]
        push!(allocs, _fe_nn_alloc(f, x, θ))
    end
    # 1.2 kB of weights at n = 16, 66 kB at n = 1024: only the layer outputs are allocated
    @test allocs[2] <= allocs[1] + 1024
    @test allocs[2] <= 4096
end

@testset "Lux NN MLE and MAP fits with precision = Float32 (#412)" begin
    ext = Base.get_extension(NoLimits, :NoLimitsLuxExt)
    model = @Model begin
        @fixedEffects begin
            ζ = NNParameters(
                Chain(Dense(2, 4, tanh), Dense(4, 1)); function_name = :NN1,
                prior = fill(Normal(0.0, 2.0), 17)
            )
            σ = RealNumber(0.3, scale = :log, prior = LogNormal(-1.0, 1.0))
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @formulas begin
            y ~ Normal(NN1([t, x], ζ)[1], σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:6, inner = 4), t = repeat([0.0, 0.5, 1.0, 1.5], 6),
        x = [sin(0.7 * i) for i in 1:24]
    )
    df.y = tanh.(df.t .- df.x) .+ 0.05 .* cos.(1:24)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    dm32 = NoLimits._float32_data_model(dm)
    fe32 = NoLimits.get_fixed(NoLimits.get_model(dm32))
    f = get_model_funs(fe32).NN1
    @test f isa ext._LuxModelFun{Float32}
    θ = get_θ0_untransformed(fe32)
    @test eltype(f(Float32[0.1, 0.2], θ.ζ)) === Float32
    it = NoLimits.get_inverse_transform(fe32)
    # priors stay Float64 (evaluated on the caller's model), so only the likelihood here
    obj(v) = -NoLimits.loglikelihood(dm32, it(v), ComponentArray(); serialization = NoLimits.EnsembleSerial())
    @test eltype(ForwardDiff.gradient(obj, NoLimits.get_θ0_transformed(fe32))) === Float32
    # Network fits are not run to a unique optimum, so the Float32 fit starts at the Float64
    # estimate and must not end worse than it beyond Float32 resolution.
    for method in (NoLimits.MLE, NoLimits.MAP)
        m = method(; optim_kwargs = (; maxiters = 200))
        r64 = fit_model(dm, m)
        θ64 = NoLimits.get_params(r64; scale = :untransformed)
        r32 = fit_model(dm, m; precision = Float32, theta_0_untransformed = θ64)
        # Float32 iterate under ForwardDiff, Float64 after the polish (#412)
        @test eltype(NoLimits.get_raw(r32).minimizer) === (NoLimits.get_notes(r32).float64_polish.ran ? Float64 : Float32)
        @test NoLimits.get_objective(r32) <= NoLimits.get_objective(r64) + 1.0e-5 * abs(NoLimits.get_objective(r64))
    end
end

@testset "FixedEffects logprior" begin
    fe = @fixedEffects begin
        a = RealNumber(1.0, prior = Normal(0.0, 1.0))
        v = RealVector([1.0, 2.0], prior = MvNormal(zeros(2), I))
        d = RealDiagonalMatrix([1.0, 2.0], prior = Priorless())
    end
    θ = get_θ0_untransformed(fe)
    lp = logprior(get_priors(fe), θ)
    expected = logpdf(Normal(0.0, 1.0), θ.a) + logpdf(MvNormal(zeros(2), I), θ.v)
    @test isapprox(lp, expected; rtol = 1.0e-8, atol = 1.0e-10)

    priors = (a = Normal(0.0, 1.0), v = MvNormal(zeros(2), I), d = Priorless())
    @test isapprox(logprior(priors, θ), expected; rtol = 1.0e-8, atol = 1.0e-10)
    # prior names resolve at compile time (runtime Symbols inferred `Any`)
    @test isconcretetype(only(Base.return_types(logprior, Base.typesof(priors, θ))))

    # A value on an edge of the support keeps its density and derivatives: `a` and `v` come back
    # just outside it (exp(log(10.0)) > 10.0), the Dual of `b` compares as outside
    prior_a, prior_b = truncated(Normal(5.0, 5.0), 0.1, 10.0), truncated(Normal(), -2.0, 2.0)
    fe_e = @fixedEffects begin
        a = RealNumber(10.0, scale = :log, prior = prior_a)
        b = RealNumber(2.0, prior = prior_b)
        v = RealVector([3.0, 0.5], scale = [:log, :log], lower = [1.0, 0.1], upper = [3.0, 2.1])
    end
    lp_t(t) = logprior(fe_e, get_inverse_transform(fe_e)(t))
    θt = get_θ0_transformed(fe_e)
    @test lp_t(θt) ≈ logpdf(prior_a, 10.0) + logpdf(prior_b, 2.0) - 2 * log(2.0)
    @test collect(ForwardDiff.gradient(lp_t, θt)) ≈ [10.0 * (5.0 - 10.0) / 25, -2.0, 0.0, 0.0]
    @test Matrix(ForwardDiff.hessian(lp_t, θt)) ≈ Diagonal([10.0 * (5.0 - 20.0) / 25, -1.0, 0.0, 0.0])
    @test logprior(fe_e, ComponentArray(a = 10.1, b = 0.0, v = [3.0, 0.5])) == -Inf
    @test logprior(fe_e, ComponentArray(a = 10.0, b = 0.0, v = [3.1, 0.5])) == -Inf
    # no density at the edge, no density next to it
    @test NoLimits._logprior_eval(Beta(2.0, 2.0), nextfloat(1.0)) == -Inf
    p32 = truncated(Normal(5.0f0, 5.0f0), 0.1f0, 10.0f0)
    @test NoLimits._logprior_eval(p32, nextfloat(10.0f0)) === logpdf(p32, prevfloat(10.0f0))
    @test ForwardDiff.derivative(x -> NoLimits._logprior_eval(p32, x), 10.0f0) ≈ -0.2f0
    # a finite density on the edge with a NaN derivative
    for (pr, e, d) in ((Gamma(1.0, 2.0), 0.0, -0.5), (Chisq(2.0), 0.0, -0.5), (Beta(1.0, 3.0), 0.0, -2.0), (Beta(3.0, 1.0), 1.0, 2.0)), s in (1, -1)
        @test ForwardDiff.derivative(x -> NoLimits._logprior_eval(pr, e + s * x), 0.0) ≈ s * d
        @test ForwardDiff.gradient(x -> NoLimits._logprior_eval(product_distribution([pr, Normal()]), x), [e, 1.0]) ≈ [d, -1.0]
    end
end

@testset "_param_spec for :logit RealNumber" begin
    # Access via @fixedEffects
    fe = @fixedEffects begin
        p = RealNumber(0.3; scale = :logit)
    end
    θ0 = get_θ0_transformed(fe)
    @test isapprox(θ0.p, logit_forward(0.3); rtol = 1.0e-10)

    θ_back = get_θ0_untransformed(fe)
    @test isapprox(θ_back.p, 0.3; rtol = 1.0e-10)
end

@testset "_param_spec for uniform :logit RealVector" begin
    fe = @fixedEffects begin
        v = RealVector([0.2, 0.5, 0.8]; scale = [:logit, :logit, :logit])
    end
    θ0 = get_θ0_transformed(fe)
    @test all(isapprox.(θ0.v, logit_forward.([0.2, 0.5, 0.8]); rtol = 1.0e-10))

    θ_back = get_θ0_untransformed(fe)
    @test isapprox(θ_back.v, [0.2, 0.5, 0.8]; rtol = 1.0e-8, atol = 1.0e-10)
end

@testset "_param_spec for mixed :elementwise RealVector" begin
    fe = @fixedEffects begin
        v = RealVector([0.4, 2.0, -1.5]; scale = [:logit, :log, :identity])
    end
    θ0 = get_θ0_transformed(fe)
    @test isapprox(θ0.v[1], logit_forward(0.4); rtol = 1.0e-10)
    @test isapprox(θ0.v[2], log(2.0); rtol = 1.0e-10)
    @test isapprox(θ0.v[3], -1.5; rtol = 1.0e-10)

    θ_back = get_θ0_untransformed(fe)
    @test isapprox(θ_back.v[1], 0.4; rtol = 1.0e-8, atol = 1.0e-10)
    @test isapprox(θ_back.v[2], 2.0; rtol = 1.0e-8, atol = 1.0e-10)
    @test isapprox(θ_back.v[3], -1.5; rtol = 1.0e-10)
end

@testset "_transform_bounds Logit(a, b) — interior bounds mapped, domain edges dropped" begin
    fe = @fixedEffects begin
        p = RealNumber(4.0; scale = Logit(2, 7), lower = 3.0)
        w = RealVector([4.0, 5.0]; scale = Logit(2, 7), lower = [3.0, 2.0])
        v = RealVector([4.0, 0.5]; scale = [Logit(2, 7), :logit], lower = [3.0, 0.0], upper = [7.0, 1.0])
    end
    lb, ub = get_bounds_transformed(fe)
    l02 = logit_forward(0.2)
    @test lb.p == l02
    @test ub.p == Inf
    @test lb.w == [l02, -Inf]
    @test ub.w == [Inf, Inf]
    @test lb.v == [l02, -Inf]
    @test ub.v == [Inf, Inf]
end

@testset "_transform_bounds :logit scalar — transformed bounds are (-Inf, Inf)" begin
    fe = @fixedEffects begin
        p = RealNumber(0.3; scale = :logit)
    end
    # The forward transform maps 0.3 → logit_forward(0.3) (finite).
    θ0t = get_θ0_transformed(fe)

    # Transformed bounds should be (-Inf, Inf).
    lb, ub = get_bounds_transformed(fe)
    @test lb.p == -Inf
    @test ub.p == Inf
end

@testset "_transform_bounds :logit vector — transformed bounds are (-Inf, Inf)" begin
    fe = @fixedEffects begin
        v = RealVector([0.2, 0.5, 0.8]; scale = [:logit, :logit, :logit])
    end
    lb, ub = get_bounds_transformed(fe)
    @test all(lb.v .== -Inf)
    @test all(ub.v .== Inf)
end

@testset "_transform_bounds :elementwise — per-element bounds" begin
    # [:logit, :log, :identity]
    # logit → (-Inf, Inf), log → (log(EPSILON), Inf), identity → as-is
    fe = @fixedEffects begin
        v = RealVector([0.4, 2.0, -5.0]; scale = [:logit, :log, :identity])
    end
    lb, ub = get_bounds_transformed(fe)
    # logit element: unbounded
    @test lb.v[1] == -Inf
    @test ub.v[1] == Inf
    # log element: lower = log(EPSILON) = -Inf (EPSILON=0), upper = Inf
    @test lb.v[2] == log(NoLimits.EPSILON)
    @test ub.v[2] == Inf
    # identity element: as-is (-Inf, Inf defaults)
    @test lb.v[3] == -Inf
    @test ub.v[3] == Inf
end

@testset "_transform_bounds :log scalar — unchanged from before" begin
    fe = @fixedEffects begin
        σ = RealNumber(1.0; scale = :log)
    end
    lb, ub = get_bounds_transformed(fe)
    @test lb.σ == log(NoLimits.EPSILON)
    @test ub.σ == Inf
end

@testset "transform-domain boundary starts are rejected (#249)" begin
    # Every parameter block validates the CLOSED natural-scale constraint; the transform
    # needs the open interior. Boundary values used to become -Inf/NaN optimizer starts
    # that the fit then reported as an immediate "converged" optimum.
    @test_throws ArgumentError @fixedEffects begin
        a = RealNumber(0.0, scale = :log)
    end
    @test_throws ArgumentError @fixedEffects begin
        a = RealVector([1.0, 0.0], scale = :log)
    end
    @test_throws ArgumentError @fixedEffects begin
        a = RealPSDMatrix([1.0 0.0; 0.0 0.0], scale = :cholesky)
    end
    @test_throws ArgumentError @fixedEffects begin
        a = RealLiePSDMatrix([1.0 0.0; 0.0 0.0])
    end
    @test_throws ArgumentError @fixedEffects begin
        a = ProbabilityVector([1.0, 0.0, 0.0])
    end
    @test_throws ArgumentError @fixedEffects begin
        a = ContinuousTransitionMatrix([-0.0 0.0; 0.0 -0.0])
    end

    # Interior values still build, and the stored transformed start stays finite.
    fe = @fixedEffects begin
        a = RealNumber(0.5, scale = :log)
        b = ProbabilityVector([0.5, 0.3, 0.2])
        c = RealPSDMatrix([1.0 0.1; 0.1 1.0], scale = :cholesky)
    end
    @test all(isfinite, NoLimits.get_θ0_transformed(fe))

    # The same rule applies to a user-supplied start: the declared bounds are inclusive,
    # so `σ = 0` passes them and only the transform-domain check catches it.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end
    dm = DataModel(
        model, DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [1.0, 1.1]);
        primary_id = :ID, time_col = :t
    )
    bad = NoLimits._coerce_theta_0(dm, (; σ = 0.0))
    @test_throws ArgumentError NoLimits._validate_theta_0(dm, bad)
    @test NoLimits._validate_theta_0(dm, NoLimits._coerce_theta_0(dm, (; σ = 0.3))) === nothing
end

# Block-parser errors must name the offending statement and its source line, and a
# non-constructor right-hand side must not get a `name =` kwarg spliced in (#313).
@testset "@fixedEffects parse errors name the statement (#313)" begin
    bad_stmt = try
        @eval @fixedEffects begin
            sigma
        end
        nothing
    catch err
        err
    end
    @test occursin(
        r"Invalid statement in @fixedEffects block\. \(at .*: sigma\)",
        sprint(showerror, bad_stmt)
    )

    bad_rhs = try
        @eval @fixedEffects begin
            a = 1 + 2
        end
        nothing
    catch err
        err
    end
    @test occursin(
        r"must be a parameter-block constructor call such as RealNumber\(\.\.\.\); got `1 \+ 2`",
        sprint(showerror, bad_rhs)
    )

    # Module-qualified constructors still build.
    fe = @fixedEffects begin
        a = NoLimits.RealNumber(1.0)
    end
    @test get_names(fe) == [:a]
end
