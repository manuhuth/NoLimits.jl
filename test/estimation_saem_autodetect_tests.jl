using Test
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra
using ComponentArrays
using ForwardDiff
using Random
using SciMLBase

@inline function _auto_cfg(model, df; primary_id = :ID)
    dm = DataModel(model, df; primary_id = primary_id, time_col = :t)
    return NoLimits._saem_autodetect_gaussian_re(dm, NoLimits.get_names(model.fixed.fixed))
end

@testset "SAEM builtin_stats mode alias normalization" begin
    @test NoLimits._saem_normalize_builtin_stats_mode(:closed_form) == :closed_form
    @test NoLimits._saem_normalize_builtin_stats_mode(:gaussian_re) == :closed_form
    @test NoLimits._saem_normalize_builtin_stats_mode(:auto) == :auto
    @test NoLimits._saem_normalize_builtin_stats_mode(:none) == :none
end

@testset "SAEM auto-detect: outcome-only Normal scale" begin
    # Shared fixture model/df; inits are irrelevant to autodetect.
    auto_cfg = _auto_cfg(fx_tiny_re_model(), fx_tiny_re_df())
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == NamedTuple()
    @test auto_cfg.re_mean_params == NamedTuple()
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: scalar RE with parameterized mean and sd" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.4, scale = :log)
            τ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(a, τ); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, 0.0, -0.1]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    # `a` is the RE mean but also feeds the outcome, so its closed-form update would
    # discard the outcome likelihood; it falls back to the numeric M-step (issue #289).
    # τ follows it: its moment update would be centered on the draws, not on `a`.
    @test auto_cfg.re_cov_params == NamedTuple()
    @test auto_cfg.re_mean_params == NamedTuple()
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: MvNormal diagonal with scalar means and variances" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            μ1 = RealNumber(0.1)
            μ2 = RealNumber(0.2)
            ω1 = RealNumber(0.5, scale = :log)
            ω2 = RealNumber(0.4, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(
                MvNormal([μ1, μ2], LinearAlgebra.Diagonal([ω1, ω2])); column = :ID
            )
        end

        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.15, 0.2, 0.25, 0.05, 0.1]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; η = (:ω1, :ω2))
    @test auto_cfg.re_mean_params == (; η = (:μ1, :μ2))
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: no supported targets returns nothing" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.0)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            p = 1 / (1 + exp(-(a + η)))
            y ~ Bernoulli(p)
        end
    end

    df = DataFrame(ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0, 1, 1, 0])
    @test _auto_cfg(model, df) === nothing
end

@testset "SAEM auto-detect: multiple Normal outcomes shared σ collapse to Symbol" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.2)
            σ = RealNumber(0.4, scale = :log)
            τ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            y1 ~ Normal(a + η, σ)
            y2 ~ Normal(b + η, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = [0.1, 0.2, 0.0, -0.1],
        y2 = [0.2, 0.25, 0.05, -0.05]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; η = :τ)
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: multiple Normal outcomes separate scales keep NamedTuple" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.2)
            σ1 = RealNumber(0.4, scale = :log)
            σ2 = RealNumber(0.3, scale = :log)
            τ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            y1 ~ Normal(a + η, σ1)
            y2 ~ Normal(b + η, σ2)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = [0.1, 0.2, 0.0, -0.1],
        y2 = [0.2, 0.25, 0.05, -0.05]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.resid_var_param == (; y1 = :σ1, y2 = :σ2)
end

@testset "SAEM auto-detect: LogNormal outcome with numeric μ detects σ target" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            σ = RealNumber(0.3, scale = :log)
            τ = RealNumber(0.4, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            y ~ LogNormal(0.0, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [1.2, 0.9, 1.1, 1.0]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; η = :τ)
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: LogNormal with non-symbol μ expression skips outcome update" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.3, scale = :log)
            τ = RealNumber(0.4, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            y ~ LogNormal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [1.2, 0.9, 1.1, 1.0]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; η = :τ)
    @test auto_cfg.resid_var_param == NamedTuple()
end

@testset "SAEM auto-detect: MvNormal mean as vector Symbol + fixed diagonal expression" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            z = RealVector([0.0, 0.0])
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(MvNormal(z, Diagonal(ones(length(z)))); column = :ID)
        end

        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.2, 0.15, -0.1, -0.2]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_mean_params == (; η = :z)
    @test auto_cfg.re_cov_params == NamedTuple()
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: MvNormal diagonal vector parameter target" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            μ = RealVector([0.0, 0.0])
            ω = RealVector([1.0, 1.0], scale = [:log, :log], lower = [1.0e-6, 1.0e-6])
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(MvNormal(μ, Diagonal(ω)); column = :ID)
        end

        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.2, 0.15, -0.1, -0.2]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_mean_params == (; η = :μ)
    @test auto_cfg.re_cov_params == (; η = :ω)
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: MvNormal full covariance Symbol target (cov-only)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            Ω = RealPSDMatrix(Matrix(I, 2, 2), scale = :cholesky)
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end

        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.2, 0.15, -0.1, -0.2]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_mean_params == NamedTuple()
    @test auto_cfg.re_cov_params == (; η = :Ω)
    @test auto_cfg.resid_var_param == :σ
    # known mean [0, 0]: Ω is the second moment about it, not the centered covariance (#421)
    @test auto_cfg.re_mean_offsets == (; η = true)

    # One SAEM M-step from frozen re_0: Ω = second moment of the given η. Value columns are
    # matched by name, and an all-closed-form fit stays Float64 (#421).
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    E = [0.4, -0.2]
    F = [1.0, 0.6]
    frozen = SaemixMH(n_kern1 = 0, n_kern2 = 0, n_kern3 = 0)
    m1 = SAEM(
        louis_draws = 50,
        maxiters = 1, t0 = 1, sa_burnin_iters = 0, sampler = frozen, mcmc_steps = 1,
        progress = false, sa_anneal_alpha = 0.0
    )
    S2 = [sum(E .^ 2) sum(E .* F); sum(E .* F) sum(F .^ 2)] ./ 2
    # the developer API gives the same M-step without the scale step (#591, #613)
    draws = map(NoLimits.build_re_batch_infos(dm, NamedTuple())[2]) do b
        i = only(NoLimits.get_batch_individuals(b))
        NoLimits.RandomEffectPosteriorSample([E[i]; F[i];;], nothing, nothing, :mcmc)
    end
    θ0 = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model))
    upd, _ = NoLimits.saem_closed_form_mstep(dm, NoLimits.saem_sufficient_statistics(dm, θ0, draws), nothing, θ0, 1.0)
    @test upd.Ω ≈ S2 rtol = 1.0e-6
    # Second component in small units: every variance got at least 1.5e-8 on top. One without
    # variation still leaves Ω positive definite.
    for c in (1.0e-6, 0.0)
        d = [NoLimits.RandomEffectPosteriorSample(NoLimits.get_draws(d) .* [1, c], nothing, nothing, :mcmc) for d in draws]
        Ω = NoLimits.saem_closed_form_mstep(dm, NoLimits.saem_sufficient_statistics(dm, θ0, d), nothing, θ0, 1.0)[1].Ω
        @test isposdef(Ω)
        c > 0 && @test Ω ./ [1 c; c c^2] ≈ S2 rtol = 1.0e-5
    end
    for re0 in ((η = DataFrame(ID = [:A, :B], η_1 = E, η_2 = F),), (η = DataFrame(ID = [:A, :B], η_2 = F, η_1 = E),))
        r = fit_model(dm, m1; re_0 = re0, store_eb_modes = false)
        Ω = NoLimits.get_params(r; scale = :untransformed).Ω
        @test eltype(Ω) == Float64
        # the scale step (#613) then multiplies the row and column of η[1], the only
        # component in the outcome
        α = sqrt(Ω[1, 1] / S2[1, 1])
        @test 0.6 < α < 1.7
        @test Matrix(Ω) ≈ upd.Ω .* ([α, 1] * [α, 1]') rtol = 1.0e-6
        @test NoLimits.get_params(r; scale = :untransformed).σ ≈ upd.σ rtol = 1.0e-10
    end
    @test_throws ErrorException fit_model(
        dm, m1; re_0 = (η = DataFrame(ID = [:A, :B], u = E, v = F),), store_eb_modes = false
    )
end

@testset "SAEM auto-detect: MvNormal unrecognized covariance expression still detects means" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            μ1 = RealNumber(0.1)
            μ2 = RealNumber(-0.2)
            ω1 = RealNumber(0.5, scale = :log)
            ω2 = RealNumber(0.7, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(
                MvNormal([μ1, μ2], Diagonal([ω1 + 0.0, ω2 + 0.0])); column = :ID
            )
        end

        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.2, 0.15, -0.1, -0.2]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_mean_params == (; η = (:μ1, :μ2))
    @test auto_cfg.re_cov_params == NamedTuple()
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: MvLogNormal and MvLogitNormal mean+cov detection" begin
    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.2, 0.15, 0.3, 0.35]
    )

    # MvLogNormal with diagonal cov target
    model_ln = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            μ = RealVector([0.0, 0.0])
            ω = RealVector([1.0, 1.0], scale = [:log, :log], lower = [1.0e-6, 1.0e-6])
            σ = RealNumber(0.3, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(MvLogNormal(μ, Diagonal(ω)); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end
    cfg_ln = _auto_cfg(model_ln, df)
    @test cfg_ln !== nothing
    @test cfg_ln.re_mean_params == (; η = :μ)
    @test cfg_ln.re_cov_params == (; η = :ω)

    # MvLogitNormal with full PSD cov target
    model_lit = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            Ω = RealPSDMatrix(Matrix(I, 2, 2), scale = :cholesky)
            σ = RealNumber(0.1, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(MvLogitNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end
    cfg_lit = _auto_cfg(model_lit, df)
    @test cfg_lit !== nothing
    @test cfg_lit.re_mean_params == NamedTuple()
    @test cfg_lit.re_cov_params == (; η = :Ω)
    # known mean [0, 0]: Ω is the second moment of the ALR coordinates about it
    @test cfg_lit.re_mean_offsets == (; η = true)
    # importance-weighted draws (#591)
    for m in (model_ln, model_lit)
        @test fx_weighted_stats_agree(DataModel(m, df; primary_id = :ID, time_col = :t); re = (:η,), outcome = (:y,))
    end
end

@testset "SAEM auto-detect: supported RE still detected when another RE family is unsupported" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.3, scale = :log)
            τ = RealNumber(0.4, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
            ξ = RandomEffect(TDist(4.0); column = :SITE)
        end

        @formulas begin
            y ~ Normal(a + η + ξ, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        SITE = [:X, :X, :Y, :Y],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; η = :τ)
    @test auto_cfg.re_mean_params == NamedTuple()
    @test auto_cfg.resid_var_param == :σ
end

@testset "SAEM auto-detect: Normal RE with covariate-dependent mean stays numeric" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            x = ConstantCovariate(constant_on = :ID)
        end

        @fixedEffects begin
            μ0 = RealNumber(0.0)
            β = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            τ = RealNumber(0.4, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(μ0 + β * x, τ); column = :ID)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        x = [1.0, 1.0, 2.0, 2.0],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )
    # The second moment about the pooled mean would count β * x as RE variance.
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_mean_params == NamedTuple()
    @test auto_cfg.re_cov_params == NamedTuple()
    @test auto_cfg.resid_var_param == :σ
    # a bare covariate mean is known
    @test NoLimits._saem_parse_re_gaussian_mapping(:(Normal(x, τ)), Set([:τ])).mean_offset

    # MvNormal(μ, v) with a vector v reads v as sds: no closed-form variance update.
    # The bare RealDiagonalMatrix gives one build warning (#502).
    model_dv = @test_logs (:warn, r"RealDiagonalMatrix parameter Ω .* MvNormal .*standard deviations.*Diagonal\(Ω\).*Diagonal\(Ω \.\^ 2\)") @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            σ = RealNumber(0.3, scale = :log)
            Ω = RealDiagonalMatrix([0.3, 0.1])
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1] + η[2] * t, σ)
        end
    end
    cfg_dv = _auto_cfg(model_dv, df)
    @test cfg_dv.re_cov_params == NamedTuple()

    # An explicit re_cov_params wrote variances into the sd slot (#502).
    dm_dv = DataModel(model_dv, df; primary_id = :ID, time_col = :t)
    opts = NoLimits.SAEM(; builtin_stats = :closed_form, re_cov_params = (; η = :Ω)).saem
    cfg = @test_logs (:warn, r"re_cov_params.η = :Ω does not hold the variances") match_mode = :any NoLimits._saem_resolve_closed_form_config(dm_dv, opts)
    @test cfg.re_cov_params == NamedTuple()

    # Both explicit spellings build without a warning; the start value 1 is ambiguous.
    for (dist, target) in ((:(Diagonal(Ω)), (; η = :Ω)), (:(Diagonal(Ω .^ 2)), NamedTuple()))
        ext = @test_logs @eval @Model $model_dv begin
            @fixedEffects begin
                Ω = RealDiagonalMatrix([1.0, 1.0])
            end
            @randomEffects begin
                η = RandomEffect(MvNormal([0.0, 0.0], $dist); column = :ID)
            end
        end
        dm_ext = DataModel(ext, df; primary_id = :ID, time_col = :t)
        cfg = NoLimits._saem_resolve_closed_form_config(dm_ext, opts)
        @test cfg.re_cov_params == target
        isempty(target) || fx_check_scale_step(dm_ext, :Ω, :mvnormal)
    end

    # The scalar, matrix, exponential and mean targets need the same check: the update wrote a
    # standard deviation into the variance v (#621). Entries: distribution, cov and mean target, kept.
    for (dist, cov, mean, kept) in (
            (:(Normal(m, v)), :v, :m, true),
            (:(Normal(m, sqrt(v))), :v, nothing, false),
            (:(Normal(0.0, v * x)), :v, nothing, false),
            (:(Normal(exp(m), v)), :v, :m, false),
            (:(Normal(m + x, v)), :v, :m, false),
            (:(LogNormal(m, v)), :v, :m, true),
            (:(LogNormal(m, sqrt(v))), :v, nothing, false),
            (:(Exponential(v)), :v, nothing, true),
            (:(Exponential(1 / v)), :v, nothing, false),
            (:(MvNormal([m, 0.0], V)), :V, nothing, true),
            (:(MvNormal([m, 0.0], Symmetric(V * V))), :V, nothing, false),
            (:(MvNormal([0.0, 0.0], v * I(2))), :v, nothing, false),
            (:(MvNormal([0.0, 0.0], Diagonal([v, v]))), (:v, :v), nothing, false),
            (:(MvNormal([m, m], Diagonal([v, w]))), (:v, :w), (:m, :m), :cov),
            # at the start m = 0 the spread looks like v, and equal elements hide their order
            (:(LogNormal(m, v * exp(m))), :v, :m, false),
            (:(MvNormal([M[1], M[2]], Diagonal([D[1], D[2]]))), :D, :M, true),
            (:(MvNormal([M[2], M[1]], Diagonal([D[2], D[1]]))), :D, :M, false),
        )
        ext = @eval @Model $model_dv begin
            @covariates begin
                x = ConstantCovariate(constant_on = :ID)
            end
            @fixedEffects begin
                m = RealNumber(0.0)
                v = RealNumber(1.0, scale = :log)
                w = RealNumber(1.0, scale = :log)
                V = RealPSDMatrix([1.0 0.0; 0.0 1.0], scale = :cholesky)
                M = RealVector([0.3, 0.3])
                D = RealVector([0.5, 0.5], scale = [:log, :log])
            end
            @randomEffects begin
                η = RandomEffect($dist; column = :ID)
            end
            @formulas begin
                y ~ Normal(η[1] + Ω[1], σ)
            end
        end
        dm_ext = DataModel(ext, df; primary_id = :ID, time_col = :t)
        covs, means = (; η = cov), mean === nothing ? (;) : (; η = mean)
        kw = (; builtin_stats = :closed_form, re_cov_params = covs, re_mean_params = means)
        for (label, o) in (("SAEM", NoLimits.SAEM(; kw...).saem), ("MCEM", NoLimits._mcem_saem_opts(NoLimits.MCEM(; kw...))))
            logs, cfg = Test.collect_test_logs() do
                NoLimits._saem_resolve_closed_form_config(dm_ext, o; label = label)
            end
            @test any(l -> occursin(Regex("^$label: re_(cov|mean)_params.η = .* (does not hold the|occurs more than once)"), l.message), logs) == (kept !== true)
            @test cfg.re_cov_params == (kept === false ? (;) : covs) && cfg.re_mean_params == (kept === true ? means : (;))
            # the spread of a mean that is used twice is taken about each level's prior mean
            kept === :cov && @test haskey(cfg.re_mean_offsets, :η)
        end
        # nor is a mean shared by two components detected: each would overwrite the other's update
        mean isa Tuple && @test NoLimits._saem_resolve_closed_form_config(dm_ext, NoLimits.SAEM().saem).re_mean_params == (;)
        dist == :(Normal(m + x, v)) || continue
        # :auto subtracts the detected offset x before the update, so both targets stay
        cfg = NoLimits._saem_resolve_closed_form_config(dm_ext, NoLimits.SAEM(; kw..., builtin_stats = :auto).saem)
        @test cfg.re_cov_params == covs && cfg.re_mean_params == means && haskey(cfg.re_mean_offsets, :η)
    end

    # Without a mean target the covariance is centered on each level's mean, unless that is a
    # common free parameter (#621). Entries: distribution, centered on the level means.
    cf = NoLimits.SAEM(; builtin_stats = :closed_form, re_cov_params = (; η = :v)).saem
    for (dist, centered) in (
            (:(Normal(m, v)), false), (:(Normal(0.0, v)), true), (:(Normal(x, v)), true),
            (:(Normal(m + x, v)), true), (:(Normal(m * x, v)), true), (:(LogNormal(m * x, v)), true),
        )
        ext = @eval @Model $model_dv begin
            @covariates begin
                x = ConstantCovariate(constant_on = :ID)
            end
            @fixedEffects begin
                m = RealNumber(0.5)
                v = RealNumber(1.0, scale = :log)
            end
            @randomEffects begin
                η = RandomEffect($dist; column = :ID)
            end
            @formulas begin
                y ~ Normal(η + Ω[1], σ)
            end
        end
        dm_ext = DataModel(ext, df; primary_id = :ID, time_col = :t)
        cfg = NoLimits._saem_resolve_closed_form_config(dm_ext, cf)
        @test cfg.re_cov_params == (; η = :v) && haskey(cfg.re_mean_offsets, :η) == centered
        # a mean fixed by `constants` is known
        cfg = NoLimits._saem_resolve_closed_form_config(dm_ext, cf; constants = (; m = 0.5))
        @test haskey(cfg.re_mean_offsets, :η)
    end

    # Outcome targets: a parameter that is not what the update writes, or that is used elsewhere,
    # is left to the numeric M-step (#621). `late` differs from 1 only in the last individual.
    # Last entry: the parameters that occur only in outcome SDs. These average their variances.
    @test NoLimits._saem_sa_step([log(2.0), 1.0, -500.0], [log(4.0), 2.0, -900.0], [0.3, 0.3, 0.3], [1, 3]) ≈
        [log(0.7 * 2.0^2 + 0.3 * 4.0^2) / 2, 1.3, -500 + log(0.7) / 2]
    # An SD does not grow with a precision or a rate, so these keep the step on the log scale.
    sds, other = Set{Symbol}(), Set{Symbol}()
    NoLimits._saem_sd_syms!(sds, other, :(√(abs2(s) + (p * f)^2 + 1 / q + r^-1) * w[k]^(1 / 2) * exp(-c * t)), Dict{Symbol, Any}(:f => :(A / V)))
    @test sds == Set([:s, :p, :A, :w]) && issubset([:V, :q, :r, :k, :c, :t], other)
    df2 = DataFrame(ID = repeat(1:3, inner = 2), t = repeat([0.0, 1.0], 3), late = repeat([1.0, 1.0, 2.0], inner = 2), y = 0.1:0.1:0.6, z = 0.6:-0.1:0.1)
    for (dy, dz, target, kept, sds) in (
            (:(Normal(a + η, s)), :(Normal(a, s)), :s, :s, [:s]),
            (:(Normal(a + η, 1.0 * s)), :(Normal(a, s)), :s, :s, [:s]),
            (:(Normal(a + η, sqrt(s))), :(Normal(a, sqrt(s))), :s, (;), [:s]),
            (:(Normal(a + η, sqrt(σ))), :(Normal(a, sqrt(σ))), :σ, (;), [:σ]),
            (:(Normal(a + η, s * late)), :(Normal(a, s)), :s, (;), [:s]),
            (:(Normal(a + η + s, s)), :(Normal(a, s)), :s, (;), []),
            (:(Normal(a + η, s)), :(Normal(a, 0.5)), :s, (; y = :s), [:s]),
            (:(Normal(a + η, s)), :(Normal(a, sqrt(σ))), (; y = :s, z = :σ), (; y = :s), [:s, :σ]),
            (:(Normal(a + η, s)), :(Normal(a, s)), (; y = :s), (;), [:s]),
            (:(censored(Normal(a + η, sqrt(s)), 0.0, Inf)), :(Normal(a, σ)), (; y = :s, z = :σ), (; z = :σ), [:s, :σ]),
            (:(LogNormal(a + η, s)), :(Exponential(1 / σ)), (; y = :s, z = :σ), (; y = :s), [:s]),
            (:(Normal(a + η, s)), :(Normal(a, ω)), (; y = :s, z = :ω), (; y = :s), [:s]),
            # hidden at the prior mean of η
            (:(Normal(a, s * exp(η))), :(Normal(a, σ)), (; y = :s, z = :σ), (; z = :σ), [:s, :σ]),
            # the model fails for an `a` above its start value
            (:(Normal(a + η + sqrt(0.1 - a), 1.0 * s)), :(Normal(a, s)), :s, :s, [:s]),
        )
        ext = @eval @Model begin
            @covariates begin
                t = Covariate()
                late = ConstantCovariate(constant_on = :ID)
            end
            @fixedEffects begin
                a = RealNumber(0.1)
                ω = RealNumber(0.5, scale = :log)
                s = RealNumber(1.0, scale = :log)
                σ = RealNumber(0.3, scale = :log)
            end
            @randomEffects begin
                η = RandomEffect(Normal(0.0, ω); column = :ID)
            end
            @formulas begin
                y ~ $dy
                z ~ $dz
            end
        end
        dm_ext = DataModel(ext, df2; primary_id = :ID, time_col = :t)
        kw = (; builtin_stats = :closed_form, re_cov_params = (; η = :ω), (target === :σ ? (;) : (; resid_var_param = target))...)
        for (label, o) in (("SAEM", NoLimits.SAEM(; kw...).saem), ("MCEM", NoLimits._mcem_saem_opts(NoLimits.MCEM(; kw...))))
            logs, cfg = Test.collect_test_logs() do
                NoLimits._saem_resolve_closed_form_config(dm_ext, o; label = label)
            end
            @test cfg.resid_var_param == kept
            warned = any(l -> startswith(l.message, "$label: resid_var_param = "), logs)
            @test warned == !(kept == target || dz == :(Normal(a, 0.5)))
        end
        @test NoLimits._saem_outcome_sds(ext, [:a, :ω, :s, :σ]) == sds
        # With a step of at most 0.3: the data want s near 0.03, so one M-step from s = 1 gives s² of
        # about 0.7; the average of log(s) would be below 0.4.
        if dy == :(Normal(a + η, sqrt(s)))
            r = fit_model(
                dm_ext, NoLimits.SAEM(; maxiters = 1, t0 = 1, sa_burnin_iters = 0, progress = false, louis = false);
                rng = Random.Xoshiro(1), store_eb_modes = false
            )
            @test NoLimits.get_params(r; scale = :untransformed).s ≈ sqrt(0.7) rtol = 0.02
        end
        # Threaded statistics agree with the serial ones, also where a censored column needs draws.
        if dy.args[1] == :censored || dz == :(Normal(a, ω))
            df3 = dy.args[1] == :censored ? transform(df2, :y => ByRow(v -> max(v - 0.2, 0.0)) => :y) : df2
            dm_c = DataModel(ext, df3; primary_id = :ID, time_col = :t)
            _, infos, cc = NoLimits.build_re_batch_infos(dm_c, NamedTuple())
            thr = NoLimits.EnsembleThreads()
            llc = NoLimits.build_ll_cache(dm_c; serialization = thr, force_saveat = true)
            stats(threads) = NoLimits._saem_builtin_collect_current_stats(
                dm_c, infos, [[[0.1], [-0.2]] for _ in infos], 2, NoLimits.get_θ0_untransformed(ext.fixed.fixed), cc,
                (; y = :s, z = :σ), (;), (;), (;), (;), llc isa Vector ? llc[1] : llc, Xoshiro(1); threads
            )
            @test stats((llc, thr)) == stats(nothing)
            @test keys(stats(nothing).outcome) == (:y, :z)
        end
        # Detected sd `s * late` (#642): a closed-form target only while no parameter of the
        # numeric M-step (here `a`) enters the outcome side; z's bare `s` is dropped with it.
        if dy == :(Normal(a + η, s * late))
            prop = (; σ = :s, prop = true)
            @test NoLimits._saem_parse_outcome_builtin_target(dy, Set([:s])) == prop
            kept_prop(c) = NoLimits._saem_drop_prop_targets(dm_ext, (; y = prop), (; η = :ω), (;), (;), c)
            @test kept_prop((;)) == (;) && kept_prop((; a = 0.1)) == (; y = prop)
            @test NoLimits._saem_resolve_closed_form_config(dm_ext, NoLimits.SAEM().saem).resid_var_param == (;)
        end
    end
    # its statistic is ((y - μ) / g)² with g = sd / s; none at g = 0
    @test NoLimits._saem_push_outcome_stat(nothing, Normal(2.0, 0.6), 2.5, Float64, 0.3).s1 ≈ 0.0625
    @test NoLimits._saem_push_outcome_stat(nothing, Normal(0.0, 0.0), 2.5, Float64, 0.3) === nothing

    # two of three outcomes share s: their statistics are pooled, not overwritten
    st(s1) = (; family = :normal, s1, s2 = 0.0, ss = 0.0, n = 4)
    stats = (; outcome = (; y1 = st(4.0), y2 = st(36.0), y3 = st(16.0)), re = (;), hmm = (;))
    upd = NoLimits._saem_builtin_updates_from_smoothed_stats(
        dm_dv, ComponentArray(s = 1.0, σ = 1.0), stats, (; y1 = :s, y2 = :s, y3 = :σ), (;), (;), (;)
    )
    @test upd.s ≈ sqrt(5) && upd.σ ≈ 2
end

@testset "SAEM closed form: diagonal and product spellings of a shared scalar (#719)" begin
    NL = NoLimits
    fs = Set([:s, :m, :p])
    parse(ex) = NL._saem_parse_outcome_builtin_target(ex, fs)
    for ex in (
            :(MvNormal(x, Diagonal(fill(s^2, 3)))), :(MvNormal(x, LinearAlgebra.Diagonal(fill(abs2(s), n)))),
            :(MvNormal(x, Diagonal(fill(s, 3) .^ 2))), :(MvNormal(x, Diagonal(s^2 .* ones(3)))),
            :(MvNormal(x, Diagonal(ones(3) .* abs2(s)))), :(MvNormal(x, s^2 * I(3))), :(MvNormal(x, I(length(x)) * s^2)),
            :(product_distribution(Normal.(x, s))), :(product_distribution([Normal(x[i], s) for i in 1:3])),
            :(product_distribution(Exponential.(s))), :(product_distribution([Poisson(s) for i in 1:3])),
            :(product_distribution([Bernoulli(s) for i in 1:2, j in 1:2])),
        )
        @test parse(ex) === :s
    end
    @test parse(:(product_distribution(LogNormal.(m, s)))) == (; μ = :m, σ = :s)
    for ex in (
            :(MvNormal(x, Diagonal(fill(s, 3)))), :(MvNormal(x, Diagonal([s^2, s^2]))), :(MvNormal(x, Diagonal(fill(s^2, 3) .* w))),
            :(MvNormal(x, s^2 * I(t))), :(product_distribution(Normal.(x, s .* w))), :(product_distribution([Normal(x[i], s * w[i]) for i in 1:3])),
            :(product_distribution([Normal(0, s) for s in w])), :(product_distribution([Normal(x[i], s) for i in 1:3 if i > 1])),
            :(product_distribution(Bernoulli.(logistic.(x)))), :(product_distribution(LogNormal.(m, w))),
            :(product_distribution(Normal.(x, s), Normal())),
        )
        @test parse(ex) === nothing
    end

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            s = RealNumber(0.5; scale = :log)
            l = RealNumber(0.1)
            sl = RealNumber(0.4; scale = :log)
            θe = RealNumber(1.0; scale = :log)
            λ = RealNumber(2.0; scale = :log)
            p = RealNumber(0.4; scale = :logit)
            u = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            y1 ~ MvNormal([a + η, η, t], Diagonal(fill(s^2, 3)))
            y2 ~ product_distribution(Normal.([η, a, t], s))
            y3 ~ product_distribution([LogNormal(l, sl) for i in 1:3])
            y4 ~ product_distribution([Exponential(θe) for i in 1:3])
            y5 ~ product_distribution([Poisson(λ) for i in 1:3])
            y6 ~ product_distribution(Bernoulli.(p))
            y7 ~ product_distribution(Normal.([η, a, t], u .* [1, 2, 3]))
        end
    end
    rng = Random.Xoshiro(719)
    cells(f) = [Union{Missing, Float64}[f() for _ in 1:3] for _ in 1:8]
    df = DataFrame(ID = repeat(1:4, inner = 2), t = repeat([0.0, 1.0], 4))
    df.y1, df.y2, df.y7 = cells(() -> randn(rng)), cells(() -> randn(rng)), cells(() -> randn(rng))
    df.y3, df.y4 = cells(() -> exp(randn(rng))), cells(() -> rand(rng) + 0.1)
    df.y5, df.y6 = cells(() -> rand(rng, 0:4)), [Union{Missing, Float64}[rand(rng, 0:1)] for _ in 1:8]
    for c in (:y1, :y2, :y3, :y4, :y5)
        df[1, c][2] = missing
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    expected = (; y1 = :s, y2 = :s, y3 = (; μ = :l, σ = :sl), y4 = :θe, y5 = :λ, y6 = :p)
    cfg = NL._saem_resolve_closed_form_config(dm, NL.SAEM().saem)
    @test cfg.resid_var_param == expected
    @test NL._saem_resolve_closed_form_config(dm, NL._mcem_saem_opts(NL.MCEM()); label = "MCEM").resid_var_param == expected
    # the numeric check accepts the new forms and refuses unequal component sds
    @test NL._saem_check_outcome_targets(dm, expected) == (expected, Symbol[])
    @test NL._saem_check_outcome_targets(dm, merge(expected, (; y7 = :u))) == (expected, [:y7])
    @test NL._saem_check_outcome_targets(dm, (; y1 = :a)) == (NamedTuple(), [:y1])

    # each closed-form update maximises the log-likelihood of the observed elements at fixed η
    θ = NL.get_θ0_untransformed(model.fixed.fixed)
    ηs = [ComponentArray((η = randn(rng),)) for _ in 1:4]
    rows = reduce(vcat, [NL.obs_distributions(dm, i, θ, ηs[i]) for i in 1:4])
    function ll(θ)
        r = reduce(vcat, [NL.obs_distributions(dm, i, θ, ηs[i]) for i in 1:4])
        return sum(NL._masked_logpdf(r[k][c], NL._MaskedCell(df[k, c]), c, k) for k in 1:8, c in keys(expected))
    end
    upd = Pair{Symbol, Any}[]
    for c in keys(expected)
        st = nothing
        for k in 1:8
            st = NL._saem_push_outcome_stat(st, rows[k][c], NL._MaskedCell(df[k, c]), Float64)
        end
        # y1 and y2 share s: pooled
        if c === :y2
            for k in 1:8
                st = NL._saem_push_outcome_stat(st, rows[k].y1, NL._MaskedCell(df[k, :y1]), Float64)
            end
        end
        c === :y1 || NL._saem_outcome_update_from_stat!(upd, θ, expected[c], st, c)
    end
    θhat = copy(θ)
    for (name, v) in upd
        setproperty!(θhat, name, v)
    end
    for name in first.(upd)
        for f in (0.99, 1.01)
            θf = copy(θhat)
            setproperty!(θf, name, f * getproperty(θhat, name))
            @test ll(θf) < ll(θhat)
        end
    end

    res = fit_model(dm, NL.SAEM(; maxiters = 8, sa_burnin_iters = 2, progress = false); rng = Random.Xoshiro(1))
    @test isfinite(get_objective(res))
end

@testset "SAEM auto-detect: partial outcome mapping keeps only direct-symbol targets" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            p = RealNumber(0.6)
            τ = RealNumber(0.4, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            yb ~ Bernoulli(p)
            yp ~ Poisson(exp(a + η))
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        yb = [0, 1, 1, 0],
        yp = [1, 2, 0, 1]
    )
    auto_cfg = _auto_cfg(model, df)
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; η = :τ)
    @test auto_cfg.resid_var_param == (; yb = :p)
end

@testset "SAEM auto-detect: RE scale shared with the outcome is not closed-form" begin
    # ω drives both the RE spread and the residual sd through a deterministic formula,
    # so the RE-moment closed-form update would ignore the outcome (issue #289).
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            ω = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end

        @formulas begin
            s = 0.4 + 1.5 * ω
            y ~ Normal(a + η, s)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, 0.0, -0.1]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    fixed_names = NoLimits.get_names(model.fixed.fixed)
    @test NoLimits._saem_shared_closed_form_targets(dm, fixed_names) == Set([:ω])
    @test _auto_cfg(model, df) === nothing

    cfg = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM(; louis_draws = 50).saem)
    @test cfg.builtin_stats_mode == :none
    @test cfg.shared_excluded == [:ω]
    cf, num = NoLimits.saem_closed_form_eligibility(dm)
    @test :ω ∉ cf
    @test :ω ∈ num

    # Same model with an independent residual sd keeps the closed-form ω update.
    model_ok = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            ω = RealNumber(0.3, scale = :log)
            s = RealNumber(0.5, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, s)
        end
    end
    dm_ok = DataModel(model_ok, df; primary_id = :ID, time_col = :t)
    @test isempty(
        NoLimits._saem_shared_closed_form_targets(
            dm_ok, NoLimits.get_names(model_ok.fixed.fixed)
        )
    )
    auto_ok = _auto_cfg(model_ok, df)
    @test auto_ok.re_cov_params == (; η = :ω)
    @test auto_ok.resid_var_param == :s
    cf_ok, _ = NoLimits.saem_closed_form_eligibility(dm_ok)
    @test :ω ∈ cf_ok

    # σ also enters y2 inside an expression and the RE mean `a` also enters y1, so neither
    # σ nor τ (centered on `a`) is closed-form; a scalar MvNormal scale is an sd, so
    # ω is not a closed-form variance target either.
    model_sh = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            c = RealNumber(0.2)
            σ = RealNumber(0.4, scale = :log)
            τ = RealNumber(0.3, scale = :log)
            ω = RealNumber(0.5, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(a, τ); column = :ID)
            κ = RandomEffect(MvNormal([0.0, 0.0], ω); column = :ID)
        end

        @formulas begin
            y1 ~ Normal(η + a * t + κ[1], σ)
            y2 ~ Normal(c + η + κ[2], σ + 0.5)
        end
    end
    df_sh = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0],
        y1 = [0.1, 0.2, 0.0, -0.1], y2 = [0.2, 0.25, 0.05, -0.05]
    )
    dm_sh = DataModel(model_sh, df_sh; primary_id = :ID, time_col = :t)
    @test NoLimits._saem_shared_closed_form_targets(
        dm_sh, NoLimits.get_names(model_sh.fixed.fixed)
    ) == Set([:a, :σ])
    @test _auto_cfg(model_sh, df_sh) === nothing
end

@testset "SAEM parse: random-effect mean centring" begin
    fs = Set([:a, :b, :τ])
    parse = NoLimits._saem_parse_re_gaussian_mapping

    # `β + offset` with a fixed-effect-free offset keeps β as the closed-form mean target
    # and flags the offset, in either operand order.
    m = parse(:(LogNormal(a + 0.75 * log(wt / 70.0), τ)), fs)
    @test m.mean == :a
    @test m.cov == :τ
    @test m.mean_offset
    @test parse(:(Normal(0.75 * log(wt / 70.0) + a, τ)), fs).mean_offset
    @test parse(:(Normal(a + 1.0, τ)), fs) == (
        family = :normal, mean = :a, cov = :τ, mean_offset = true,
    )

    # A bare symbol is the plain target and needs no centring.
    @test parse(:(Normal(a, τ)), fs) == (
        family = :normal, mean = :a, cov = :τ, mean_offset = false,
    )

    # A mean with no fixed effect at all is KNOWN: no target, but still centered out, so
    # the variance update is the second moment about it.
    @test parse(:(Normal(0.0, τ)), fs) == (
        family = :normal, mean = nothing, cov = :τ, mean_offset = true,
    )
    @test parse(:(LogNormal(0.0, τ)), fs).mean_offset
    @test parse(:(Normal(log(x), τ)), fs).mean_offset
    @test parse(:(MvNormal([0.0, 0.0], τ)), fs).mean_offset
    @test parse(:(MvNormal([0.0, x], τ)), fs).mean_offset
    @test !parse(:(MvNormal([a, b], τ)), fs).mean_offset
    @test !parse(:(MvNormal([a, 0.0], τ)), fs).mean_offset

    # A mean carrying a fixed effect we cannot extract is neither a target nor centrable:
    # it stays numeric and the moments stay about the pooled empirical mean.
    for ex in (:(Normal(a + b, τ)), :(Normal(a * b, τ)), :(Normal(a + b * x, τ)))
        @test parse(ex, fs).mean === nothing
        @test !parse(ex, fs).mean_offset
    end
end

@testset "SAEM auto-detect: warfarin-style model is fully closed-form" begin
    # Three log-normal REs, allometric weight scaling on clearance, one Normal outcome:
    # all seven fixed effects are closed-form targets once the additive offset is parsed.
    model = @Model begin
        @helpers begin
            bateman(t, dose, ka, ke) = dose * ka / (ka - ke) *
                (exp(-ke * t) - exp(-ka * t))
        end

        @fixedEffects begin
            ka_mean = RealNumber(0.0)
            CL_mean = RealNumber(-0.5)
            V_mean = RealNumber(4.0)
            sigma_ka = RealNumber(2.0, scale = :log)
            sigma_CL = RealNumber(2.0, scale = :log)
            sigma_V = RealNumber(2.0, scale = :log)
            sigma_C_error = RealNumber(2.0, scale = :log)
        end

        @covariates begin
            t = Covariate()
            d = ConstantCovariate(constant_on = :id)
            wt = ConstantCovariate(constant_on = :id)
        end

        @randomEffects begin
            ka = RandomEffect(LogNormal(ka_mean, sigma_ka); column = :id)
            CL = RandomEffect(
                LogNormal(CL_mean + 0.75 * log(wt / 70.0), sigma_CL); column = :id
            )
            V = RandomEffect(LogNormal(V_mean, sigma_V); column = :id)
        end

        @formulas begin
            C ~ Normal(bateman(t, d, ka, CL / V) / V, sigma_C_error)
        end
    end

    df = DataFrame(
        id = [:A, :A, :B, :B],
        t = [1.0, 2.0, 1.0, 2.0],
        d = [100.0, 100.0, 100.0, 100.0],
        wt = [66.7, 66.7, 80.0, 80.0],
        C = [8.0, 6.0, 7.0, 5.0]
    )
    dm = DataModel(model, df; primary_id = :id, time_col = :t)

    auto_cfg = _auto_cfg(model, df; primary_id = :id)
    @test auto_cfg.re_mean_params == (; ka = :ka_mean, CL = :CL_mean, V = :V_mean)
    @test auto_cfg.re_cov_params == (; ka = :sigma_ka, CL = :sigma_CL, V = :sigma_V)
    @test auto_cfg.re_mean_offsets == (; CL = true)
    @test auto_cfg.resid_var_param == :sigma_C_error

    for opts in (NoLimits.SAEM(; louis_draws = 50).saem, NoLimits._mcem_saem_opts(NoLimits.MCEM()))
        cfg = NoLimits._saem_resolve_closed_form_config(dm, opts)
        @test cfg.builtin_stats_mode == :closed_form
        @test cfg.re_mean_offsets == (; CL = true)
        @test isempty(cfg.builtin_cf_elig.reasons)
        @test isempty(cfg.shared_excluded)
    end

    cf, num = NoLimits.saem_closed_form_eligibility(dm)
    @test Set(cf) == Set(NoLimits.get_names(model.fixed.fixed))
    @test isempty(num)
end

@testset "SAEM closed form: extra_objective clears targets in diagnostics and dev API" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            μ = RealNumber(0.1)
            ω = RealNumber(0.3, scale = :log)
            s = RealNumber(0.5, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end

        @formulas begin
            y ~ Normal(η, s)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, 0.0, -0.1]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    extra = θ -> 0.0

    # Without an extra term: μ, ω, s are closed-form targets.
    cfg = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM(; louis_draws = 50).saem)
    @test cfg.builtin_stats_mode == :closed_form
    @test cfg.builtin_cf_elig.has_any_closed_form_block
    @test !isempty(cfg.builtin_cf_elig.re_targets)
    cf, num = NoLimits.saem_closed_form_eligibility(dm)
    @test Set(cf) == Set([:μ, :ω, :s])
    @test isempty(num)

    # With an extra term nothing is applied, and the diagnostics say so.
    for opts in (NoLimits.SAEM(; louis_draws = 50).saem, NoLimits._mcem_saem_opts(NoLimits.MCEM()))
        cfg_x = NoLimits._saem_resolve_closed_form_config(dm, opts, extra)
        @test cfg_x.builtin_stats_mode == :none
        @test !cfg_x.builtin_cf_elig.has_any_closed_form_block
        @test isempty(cfg_x.builtin_cf_elig.re_targets)
        @test isempty(cfg_x.builtin_cf_elig.outcome_targets_non_hmm)
    end
    cf_x, num_x = NoLimits.saem_closed_form_eligibility(dm; extra_objective = extra)
    @test isempty(cf_x)
    @test Set(num_x) == Set([:μ, :ω, :s])

    # A penalized name is never updated in closed form; an RE loses mean and cov together (#421).
    for opts in (NoLimits.SAEM(; louis_draws = 50).saem, NoLimits._mcem_saem_opts(NoLimits.MCEM()))
        cfg_ω = NoLimits._saem_resolve_closed_form_config(dm, opts; penalty = (; ω = 1.0))
        @test cfg_ω.re_cov_params == NamedTuple()
        @test cfg_ω.re_mean_params == NamedTuple()
        @test cfg_ω.builtin_stats_mode == :closed_form   # s still is
        cfg_s = NoLimits._saem_resolve_closed_form_config(dm, opts; penalty = (; s = 1.0))
        @test cfg_s.re_cov_params == (; η = :ω)
        @test isempty(cfg_s.builtin_cf_elig.outcome_targets_non_hmm)
    end
    # The penalty also enters the numeric Q2 M-step of ω.
    sae = SAEM(louis_draws = 50, maxiters = 20, progress = false, builtin_stats = :none)
    ω_free = NoLimits.get_params(fit_model(dm, sae); scale = :untransformed).ω
    ω_pen = NoLimits.get_params(fit_model(dm, sae; penalty = (; ω = 1.0e4)); scale = :untransformed).ω
    @test ω_pen < 0.5 * ω_free
end

@testset "SAEM centering detector: transform kind, penalty, bounds, extra objective" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.0)
            mu = RealNumber(3.0, scale = Logit(2, 5), prior = Normal(3.0, 1.0))
            ω = RealNumber(0.3, scale = :log)
            s = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η + mu, s)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [3.1, 3.2, 3.0, 2.9]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    free = [:a, :mu, :ω, :s]
    detect = NoLimits._saem_detect_centering_pairs
    # a Logit(2, 5) parameter used to crash the 0.37 probe (#422)
    pairs = detect(dm, free)
    @test [(p.fe, p.re, p.mode) for p in pairs] == [(:a, :η, :add)]
    @test isempty(detect(dm, free; penalty = (; a = 1.0)))
    @test isempty(detect(dm, free; lb = (; a = -1.0)))
    @test isempty(detect(dm, free; extra_objective = θ -> 0.0))
    @test length(detect(dm, free; lb = (; ω = -5.0))) == 1
    # a pinned level of η would not be shifted with a
    @test isempty(detect(dm, free; constants_re = (; η = Dict(:A => 0.0))))
    # closed-form targets ignore user bounds: warn
    cfg = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM(; louis_draws = 50).saem)
    targets = NoLimits._em_closed_form_targets(cfg)
    @test_logs (:warn, r"lb/ub do not apply") NoLimits._em_warn_closed_form_bounds(targets, (; ω = -1.0), nothing, "SAEM")
    @test_logs NoLimits._em_warn_closed_form_bounds(targets, (; a = -1.0), nothing, "SAEM")
    θt = NoLimits.get_θ0_transformed(NoLimits.get_fixed(model))
    lbv = NoLimits._em_named_bounds([-1.0, -Inf, -Inf, -Inf], θt, free, "SAEM")
    @test lbv.a == -1.0
    @test isempty(detect(dm, free; lb = lbv))
    @test_throws ErrorException NoLimits._em_named_bounds([-1.0], θt, free, "SAEM")

    # Logit domain: default bounds are its edges, theta_0 on an edge is rejected (#422)
    fe = NoLimits.get_fixed(model)
    lo, hi = NoLimits.get_bounds_untransformed(fe)
    @test (lo.mu, hi.mu) == (2.0, 5.0)
    lot, hit = NoLimits.get_bounds_transformed(fe)
    @test (lot.mu, hit.mu) == (-Inf, Inf)
    θ0 = ComponentArray(a = 0.0, mu = 3.0, ω = 0.3, s = 0.5)
    @test NoLimits._validate_theta_0(dm, θ0) === nothing
    for v in (2.0, 5.0, 1.9)
        θ0.mu = v
        @test_throws ErrorException NoLimits._validate_theta_0(dm, θ0)
    end
    # MCMC ignores scales: a prior reaching outside (2, 5) warns; chain UQ skips such draws
    @test_logs (:warn, r"beyond the domain") match_mode = :any NoLimits._warn_if_scaled_params(fe)
    @test !NoLimits._in_scale_domain(Logit(2.0, 5.0), 1.9)
    @test NoLimits._in_scale_domain(Logit(2.0, 5.0), 3.0)
    @test !NoLimits._in_scale_domain(:log, -0.1)
end

@testset "SAEM auto-detect: no closed-form RE mean with a group-varying sd" begin
    fs = Set([:μ, :ω, :d1, :d2])
    parse = NoLimits._saem_parse_re_gaussian_mapping
    # sd depends on a covariate -> precision-weighted mean, not the plain average.
    @test parse(:(Normal(μ, exp(0.5 * (c * d1 + (1 - c) * d2)))), fs).mean === nothing
    @test parse(:(LogNormal(μ, exp(c * d1))), fs).mean === nothing
    @test parse(:(Normal(μ + log(c), sqrt(c) * ω)), fs).mean === nothing
    @test parse(:(Normal(μ, myhelper(d1))), fs).mean === nothing
    @test parse(:(MvNormal([μ, d1], Diagonal([c, 1.0]))), fs).mean === nothing
    # sd built only from fixed effects and literals is group-invariant -> target kept.
    @test parse(:(Normal(μ, ω)), fs).mean == :μ
    @test parse(:(Normal(μ, exp(0.5 * (d1 + d2)))), fs).mean == :μ
    @test parse(:(Normal(μ, 2.0)), fs).mean == :μ
    @test parse(:(MvNormal([μ, d1], Diagonal([ω, 1.0]))), fs).mean == (:μ, :d1)
    @test parse(:(MvNormal([μ, d1], LinearAlgebra.Diagonal([ω, 1.0]))), fs).mean ==
        (:μ, :d1)

    model = @Model begin
        @covariates begin
            t = Covariate()
            c = ConstantCovariate(constant_on = :ID)
        end

        @fixedEffects begin
            μ = RealNumber(0.1)
            d1 = RealNumber(-1.0)
            d2 = RealNumber(1.0)
            s = RealNumber(0.5, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(
                Normal(μ, exp(0.5 * (c * d1 + (1 - c) * d2))); column = :ID
            )
        end

        @formulas begin
            y ~ Normal(η, s)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], c = [0.0, 0.0, 1.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )
    auto = _auto_cfg(model, df)
    @test !haskey(auto.re_mean_params, :η)
    cf, num = NoLimits.saem_closed_form_eligibility(
        DataModel(model, df; primary_id = :ID, time_col = :t)
    )
    @test :μ ∈ num
    @test :μ ∉ cf
end

@testset "SAEM closed form: parameters with a second use, a penalty or a prior" begin
    model = @Model begin
        @fixedEffects begin
            m = RealVector([0.1, 0.2])
            V = RealPSDMatrix([1.0 0.0; 0.0 1.0], scale = :cholesky)
            W = RealPSDMatrix([1.0 0.0; 0.0 1.0], scale = :cholesky)
            z = RealVector([0.1, 0.2])
            v = RealVector([0.5, 0.6], scale = [:log, :log])
            μ = RealNumber(0.1)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
            p = RealVector([0.1, 0.2])
            U = RealPSDMatrix([1.0 0.0; 0.0 1.0], scale = :cholesky)
            q = RealNumber(0.1)
            lower = RealNumber(0.1)
            K = RealPSDMatrix([1.0;;], scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            a = RandomEffect(MvNormal(m, V); column = :ID)
            b = RandomEffect(MvNormal(zeros(length(m)), Diagonal([1.0, 1.0])); column = :ID)
            c = RandomEffect(MvNormal([0.0, 0.0], Symmetric(W)); column = :ID)
            d = RandomEffect(MvNormal([0.0, 0.0], Symmetric(W)); column = :ID)
            e = RandomEffect(MvNormal(z, Diagonal(ones(eltype(z), length(z)))); column = :ID)
            f = RandomEffect(MvNormal(zero(v), Diagonal(v)); column = :ID)
            g = RandomEffect(Normal(μ, ω); column = :ID)
            h = RandomEffect(MvLogNormal(MvNormal(p, U)); column = :ID)
            i = RandomEffect(Normal(q, 1.0); column = :ID)
            j = RandomEffect(Normal((u -> u * q)(1.0), 1.0); column = :ID)
            k = RandomEffect(Normal(lower, 1.0); column = :ID)
            l = RandomEffect(truncated(Normal(0.0, 1.0); lower = -5.0); column = :ID)
            n = RandomEffect(Normal(0.0, sqrt(K[1, 1])); column = :ID)
        end
        @formulas begin
            y ~ Normal(a[1] + b[1] + c[1] + d[1] + e[1] + f[1] + g + h[1] + i + j + k + l + n + p[1], σ)
        end
    end
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, -0.1, 0.0])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    resolve(; kw...) = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM(; builtin_stats = :closed_form, kw...).saem)
    # `length`, `eltype` and `zero` do not read the value: these maps are right
    maps = (; re_cov_params = (; a = :V, f = :v), re_mean_params = (; a = :m, e = :z))
    cfg = @test_logs min_level = Base.CoreLogging.Warn resolve(; maps...)
    @test cfg.re_cov_params == maps.re_cov_params && cfg.re_mean_params == maps.re_mean_params
    auto = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM().saem)
    @test auto.re_mean_params.a == :m && auto.re_mean_params.e == :z
    # `j` reads q as well; the keyword `lower` of `l` is not the parameter
    @test !haskey(auto.re_mean_params, :i) && auto.re_mean_params.k == :lower
    # W also belongs to `d`; the detection does not know `Symmetric(W)`, the check of the map must
    cfg = @test_logs (:warn, r"re_cov_params.c = :W occurs more than once") resolve(; re_cov_params = (; c = :W))
    @test cfg.re_cov_params == (;)
    # p is also in the outcome: U is taken about it, though the detection does not know this form
    maps = (; re_cov_params = (; maps.re_cov_params..., h = :U, n = :K), re_mean_params = (; maps.re_mean_params..., h = :p))
    cfg = @test_logs (:warn, r"re_mean_params.h = :p occurs more than once") resolve(; maps...)
    @test cfg.re_cov_params == maps.re_cov_params && !haskey(cfg.re_mean_params, :h) && haskey(cfg.re_mean_offsets, :h)
    # One step is the M-step: the complete-data log-likelihood has no slope in what it updates.
    rng, θ = Xoshiro(1), copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model)))
    θ.p .= [0.5, -0.3]
    dists = NoLimits.create_random_effect_distribution(NoLimits.get_random(model))(θ, (;), (;), (;))
    _, infos, cc = NoLimits.build_re_batch_infos(dm, (;))
    bs = [[reduce(vcat, [0.7 .* rand(rng, d) for d in dists]) for _ in 1:6] for _ in infos]
    stats = NoLimits._saem_builtin_collect_current_stats(
        dm, infos, bs, 6, θ, cc, cfg.resid_var_param, cfg.hmm_emission_params, cfg.re_cov_params, cfg.re_mean_params,
        cfg.re_family_map, NoLimits.build_ll_cache(dm; serialization = SciMLBase.EnsembleSerial()), rng; re_mean_offsets = cfg.re_mean_offsets
    )
    upd = NoLimits._saem_builtin_updates_from_smoothed_stats(
        dm, θ, stats, cfg.resid_var_param, cfg.hmm_emission_params, cfg.re_cov_params, cfg.re_mean_params
    )
    @test issetequal(keys(upd), (:V, :v, :U, :K, :m, :z, :σ))
    foreach(s -> setproperty!(θ, s, upd[s]), keys(upd))
    slope = ForwardDiff.gradient(θ) do θ
        sum(NoLimits.complete_data_loglikelihood(dm, infos[n], θ, b; const_cache = cc) for n in 1:2 for b in bs[n])
    end
    @test all(s -> maximum(abs, getproperty(slope, s)) < 1.0e-4, keys(upd))
    # A penalty or a prior holds μ away from the mean of the draws: ω is taken about μ.
    opts = NoLimits.SAEM(; builtin_stats = :closed_form, re_cov_params = (; g = :ω)).saem
    for (kw, about_μ) in (((;), false), ((; penalty = (; μ = 1.0)), true), ((; prior_names = [:μ]), true))
        cfg = NoLimits._saem_resolve_closed_form_config(dm, opts; kw...)
        @test cfg.re_cov_params == (; g = :ω) && haskey(cfg.re_mean_offsets, :g) == about_μ
    end
end

@testset "SAEM closed form: normal mixture of a random effect" begin
    model = @Model begin
        @fixedEffects begin
            m1 = RealNumber(0.0)
            m2 = RealNumber(3.0, upper = 10.0)
            ω = RealNumber(0.5, scale = :log)
            p = RealNumber(0.4, scale = :logit)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([Normal(m1, ω), Normal(m2, ω)], [1 - p, p]); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    x = [0.2, -0.4, 0.5, 2.6, 3.3, 1.4]
    dm = DataModel(model, DataFrame(ID = 1:6, t = zeros(6), y = x); primary_id = :ID, time_col = :t)
    fe = NoLimits.get_fixed(model)
    θ = NoLimits.get_θ0_untransformed(fe)
    mix = only(NoLimits._saem_mixture_init(dm, θ, [:m1, :m2, :ω, :p, :σ]))
    @test Set(mix.names) == Set([:m1, :m2, :ω, :p])
    @test !NoLimits._em_finish_applies(dm, :all, 5, θ)     # no Laplace finish for mixtures
    _, infos, _ = NoLimits.build_re_batch_infos(dm, NamedTuple())
    u = NoLimits._saem_mixture_update!(
        mix, dm, infos, [[[xi]] for xi in x], 1, θ, 1.0, NoLimits.get_transform(fe), NoLimits.get_inverse_transform(fe)
    )
    # one EM step for these draws, by hand
    T = [w * exp(-abs2((xi - μ) / θ.ω) / 2) for xi in x, (w, μ) in ((1 - θ.p, θ.m1), (θ.p, θ.m2))]
    T ./= sum(T; dims = 2)
    r = vec(sum(T; dims = 1))
    μ = (T' * x) ./ r
    @test [u.m1, u.m2, u.p, u.ω] ≈ [μ; r[2] / 6; sqrt(sum(T .* (x .- μ') .^ 2) / 6)] rtol = 1.0e-6

    # The same groups 8 higher: m2 stops at its bound of 10, and ω is taken about the means that are kept.
    xb, θb = x .+ 8, ComponentArray(; m1 = 8.0, m2 = 9.5, ω = 0.5, p = 0.4, σ = 0.3)
    mix.seen[] = false
    ub = NoLimits._saem_mixture_update!(
        mix, dm, infos, [[[xi]] for xi in xb], 1, θb, 1.0, NoLimits.get_transform(fe), NoLimits.get_inverse_transform(fe)
    )
    T = [w * exp(-abs2((xi - μ) / θb.ω) / 2) for xi in xb, (w, μ) in ((1 - θb.p, θb.m1), (θb.p, θb.m2))]
    T ./= sum(T; dims = 2)
    r = vec(sum(T; dims = 1))
    μ = (T' * xb) ./ r
    @test μ[2] > 10
    μ[2] = 10
    @test [ub.m1, ub.m2, ub.p, ub.ω] ≈ [μ; r[2] / 6; sqrt(sum(T .* (xb .- μ') .^ 2) / 6)] rtol = 1.0e-6

    # A free distance d of the means with 0 <= d <= 1; with r = 1 the components share their SD.
    model3 = @Model begin
        @fixedEffects begin
            m1 = RealNumber(0.0)
            d = RealNumber(1.0, lower = 0.0, upper = 1.0)
            ω = RealNumber(0.5, scale = :log, lower = 0.4)
            r = RealNumber(1.0, scale = :log)
            p = RealNumber(0.5, scale = :logit)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([Normal(m1, ω), Normal(m1 + d, ω * r)], [1 - p, p]); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    dm3 = DataModel(model3, DataFrame(ID = 1:6, t = zeros(6), y = x); primary_id = :ID, time_col = :t)
    fe3 = NoLimits.get_fixed(model3)
    function mstep3(names, θ, share, means, v)     # Q before and after, and the update
        stat = [share; share .* means; share .* (v .+ means .^ 2)]
        Q(θ) = NoLimits._saem_mixture_Q(NoLimits._saem_mixture_dists(dm3, θ).η, stat)
        u = NoLimits._saem_mixture_mstep(
            only(NoLimits._saem_mixture_init(dm3, θ, names)), stat, dm3, θ, NoLimits.get_transform(fe3), NoLimits.get_inverse_transform(fe3)
        )
        return Q(θ), Q(ComponentArray(; NamedTuple(θ)..., u...)), u
    end
    # From the best solution within the bounds the way through the means 0 and 5 ends at a worse one: no update then.
    best = ComponentArray(; m1 = 4.0, d = 1.0, ω = 4.0, r = 0.05, p = 0.7, σ = 0.3)
    q0, q1, u3 = mstep3([:m1, :d, :ω, :r, :p], best, [0.3, 0.7], [0.0, 5.0], 0.04)
    @test q1 >= q0 - 1.0e-8
    # Distance and SD leave their bounds together, but the SD belongs to means 3 apart: it is free again with d at 1.
    q0, q1, u3 = mstep3([:m1, :d, :ω, :p], ComponentArray(; m1 = 0.0, d = 0.5, ω = 2.0, r = 1.0, p = 0.4, σ = 0.3), [0.5, 0.5], [0.0, 3.0], 0.04)
    @test q1 > q0
    @test [u3.m1, u3.d, u3.ω, u3.p] ≈ [1.0, 1.0, sqrt(1.04), 0.5] rtol = 1.0e-6

    # The start finds the two groups from components far off, and keeps their order
    y = [-0.1, 0.1, 0.2, -0.2, 0.0, 0.3, 2.9, 3.1, 3.2, 2.8]
    dm2 = DataModel(model, DataFrame(ID = repeat(1:10, inner = 3), t = repeat(1.0:3.0, 10), y = repeat(y, inner = 3)); primary_id = :ID, time_col = :t)
    start(m1, m2) = NoLimits._saem_mixture_start(
        dm2, ComponentArray(; m1, m2, ω = 2.0, p = 0.1, σ = 0.3), [mix], nothing, NamedTuple(), Random.Xoshiro(1);
        constants = (; σ = 0.3), penalty = NamedTuple(), ode_args = (), ode_kwargs = NamedTuple(), serialization = EnsembleSerial()
    )
    s = start(7.0, 8.0)
    @test s.m1 ≈ 0.05 atol = 0.1
    @test s.m2 ≈ 3.0 atol = 0.1
    @test s.p ≈ 0.4 atol = 0.05
    s = start(8.0, 7.0)
    @test s.m1 ≈ 3.0 atol = 0.1
    @test s.p ≈ 0.6 atol = 0.05
    # a constant holds from the first split on, and mini-batches start from the given components
    fixed = only(NoLimits._saem_mixture_init(dm, θ, [:m2, :ω, :p, :σ]))
    split(schedule) = NoLimits._saem_mixture_start(
        dm2, ComponentArray(; m1 = 8.0, m2 = 7.0, ω = 2.0, p = 0.1, σ = 0.3), [fixed], nothing, NamedTuple(), Random.Xoshiro(1);
        constants = (; σ = 0.3, m1 = 0.05), penalty = NamedTuple(), ode_args = (), ode_kwargs = NamedTuple(),
        serialization = EnsembleSerial(), schedule
    )
    s = split(:all)
    @test s.m1 == 0.05
    @test s.m2 ≈ 3.0 atol = 0.1
    @test split(3).m1 == 8.0
    # No estimator runs another one by default: the start, which needs a Laplace fit, is an option.
    for M in (NoLimits.SAEM, NoLimits.MCEM)
        fit(; kw...) = NoLimits.get_params(
            fit_model(
                dm2, M(; maxiters = 3, progress = false, louis = false, kw...); rng = Random.Xoshiro(1), store_eb_modes = false,
                constants = (; σ = 0.3), theta_0_untransformed = ComponentArray(; m1 = 7.0, m2 = 8.0, ω = 2.0, p = 0.1, σ = 0.3)
            ); scale = :untransformed
        )
        parts = (:nested_sums, :mixtures)
        given, split_first = fit(; refinements = parts), fit(; refinements = (parts..., :mixture_start))
        @test split_first.m1 ≈ 0.05 atol = 0.2
        @test abs(given.m1 - split_first.m1) > 0.5
        M === NoLimits.MCEM && @test fit() == given     # its default parts
    end
    @test !(:mixture_start in NoLimits.SAEM().saem.refinements) && :mixtures in NoLimits.SAEM().saem.refinements
end

@testset "SAEM closed form: maps that the update does not fit" begin
    # The start values hide it: variances of 1, an identity matrix, β = 0 next to a large q.
    model = @Model begin
        @fixedEffects begin
            m = RealNumber(0.5)
            p = RealNumber(0.5)
            q = RealNumber(1.0e6)
            β = RealNumber(0.0)
            v = RealNumber(1.0, scale = :log)
            w = RealNumber(1.0, scale = :log)
            V = RealPSDMatrix([1.0 0.0; 0.0 1.0], scale = :cholesky)
            K = RealPSDMatrix([1.0;;], scale = :cholesky)
            ρ = RealNumber(0.99)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariate(constant_on = :ID)
        end
        @randomEffects begin
            a = RandomEffect(MvNormal([0.0, 0.0], [v 0.5 * sqrt(v * w); 0.5 * sqrt(v * w) w]); column = :ID)
            b = RandomEffect(MvNormal([0.0, 0.0], [V[2, 2] V[1, 2]; V[1, 2] V[1, 1]]); column = :ID)
            c = RandomEffect(Normal(m, v * exp(x)); column = :ID)
            d = RandomEffect(Normal(m, v * exp(β * m)); column = :ID)
            e = RandomEffect(Normal(q + β * x, 1.0); column = :ID)
            f = RandomEffect(Normal(0.0, K[1, 1]); column = :ID)
            g = RandomEffect(Normal(log(p / (1 - p)), 1.0); column = :ID)
            # fails at the first trial value, where ρ > 1
            h = RandomEffect(MvNormal([0.0, 0.0], [1.0 ρ; ρ 1.0]); column = :ID)
        end
        @formulas begin
            y ~ Normal(a[1] + b[1] + c + d + e + f + g + h[1], σ)
        end
    end
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], x = [0.0, 0.0, 1.0, 1.0], y = [0.1, 0.2, -0.1, 0.0])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    resolve(opt, map; kw...) = NoLimits._saem_resolve_closed_form_config(
        dm, NoLimits.SAEM(; builtin_stats = :closed_form, (; opt => map)...).saem; kw...
    )
    for (opt, map, what) in (
            (:re_cov_params, (; a = (:v, :w)), "variances"), (:re_cov_params, (; b = :V), "variances"),
            (:re_cov_params, (; d = :v), "standard deviation"), (:re_cov_params, (; f = :K), "variance"),
            (:re_mean_params, (; c = :m), "mean"), (:re_mean_params, (; d = :m), "mean"), (:re_mean_params, (; e = :q), "mean"),
            (:re_mean_params, (; g = :p), "mean"),   # moving p leaves the domain of log
        )
        cfg = @test_logs (:warn, Regex("does not hold the $what of .* and nothing else")) resolve(opt, map)
        @test getfield(cfg, opt) == (;)
    end
    # with β held at 0, q is the mean
    cfg = @test_logs min_level = Base.CoreLogging.Warn resolve(:re_mean_params, (; e = :q); constants = (; β = 0.0))
    @test cfg.re_mean_params == (; e = :q)
end

@testset "no closed-form LogNormal mean when the sd differs between rows" begin
    model = @Model begin
        @fixedEffects begin
            m = RealNumber(0.0)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            w = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
            z ~ LogNormal(m, w)
        end
    end
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], w = [0.1, 2.0, 0.1, 2.0], y = [0.1, 0.2, -0.1, 0.0], z = [1.0, 2.0, 1.5, 0.5])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cfg = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM().saem)
    @test !occursin(":m", string(cfg.resid_var_param))   # rows with different sds need a weighted mean
    @test occursin("σ", string(cfg.resid_var_param))
end
