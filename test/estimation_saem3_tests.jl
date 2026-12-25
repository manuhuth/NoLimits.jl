using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using Random
using SciMLBase
using OptimizationOptimisers
using OptimizationBBO
using LinearAlgebra
using ComponentArrays
using ForwardDiff
using JLD2

const SAEM_FAST = (maxiters = 2, t0 = 1, kappa = 0.6, mcmc_steps = 1, q_store_max = 2)

# Diagonal-MvNormal RE with parameterized means/variances — shared by the
# builtin_stats diagonal testsets (closed-form fit, variance-target unit test,
# autodetect).
const _SAEM_DIAG_MODEL = @Model begin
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
const _SAEM_DIAG_DM = DataModel(
    _SAEM_DIAG_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B, :C, :C],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.15, 0.2, 0.25, 0.05, 0.1]
    );
    primary_id = :ID, time_col = :t
)

# Two Normal outcomes with separate residual σs — shared by the separate-σ
# builtin_stats testsets (plain, missing-data regression, glm+builtin_stats).
const _SAEM_SEP_MODEL = @Model begin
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
const _SAEM_SEP_DM = DataModel(
    _SAEM_SEP_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = [0.1, 0.2, 0.0, -0.1],
        y2 = [0.2, 0.25, 0.05, -0.05]
    );
    primary_id = :ID, time_col = :t
)
const _SAEM_SEP_DM_MISSING = DataModel(
    _SAEM_SEP_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = Union{Missing, Float64}[0.1, missing, 0.0, -0.1],
        y2 = Union{Missing, Float64}[missing, 0.25, 0.05, missing]
    );
    primary_id = :ID, time_col = :t
)

@testset "SAEM builtin_stats gaussian_re (multivariate RE)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.4, scale = :log)
            Ω = RealPSDMatrix(Matrix(I, 2, 2), scale = :cholesky)
        end

        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η[1], σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η = :Ω)
        )
    )
    @test res isa FitResult

    # Full 2x2 Ω: with γ = 1 the covariance used to collapse to correlation 1, about 2 log-units
    # below the MLE (#441). The averaged MvNormal statistics keep SAEM at the closed-form MLE.
    full = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            b = RealNumber(0.0)
            Ω = RealPSDMatrix([0.2 0.0; 0.0 0.05])
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([a, b], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1] + η[2] * t, σ)
        end
    end
    rng = Random.Xoshiro(7)
    ts, L = collect(0.0:4.0), cholesky([0.25 0.06; 0.06 0.04]).L
    dff = DataFrame(ID = Int[], t = Float64[], y = Float64[])
    for i in 1:50
        ηi = [1.0, 0.3] .+ L * randn(rng, 2)
        foreach(t -> push!(dff, (i, t, ηi[1] + ηi[2] * t + 0.3 * randn(rng))), ts)
    end
    dmf = DataModel(full, dff; primary_id = :ID, time_col = :t)
    Z, ys = hcat(ones(5), ts), [dff.y[dff.ID .== i] for i in 1:50]
    margll(θ) = sum(logpdf(MvNormal(Z * [θ.a, θ.b], Symmetric(Z * Matrix(θ.Ω) * Z' + θ.σ^2 * I(5))), y) for y in ys)
    fef = NoLimits.get_fixed(full)
    Tf, Ti = NoLimits.get_transform(fef), NoLimits.get_inverse_transform(fef)
    θt0 = Tf(ComponentArray(a = 1.0, b = 0.3, Ω = [0.25 0.06; 0.06 0.04], σ = 0.3))
    negll(x) = -margll(Ti(ComponentArray(x, getaxes(θt0))))
    x = collect(θt0)
    for _ in 1:30
        x -= ForwardDiff.hessian(negll, x) \ ForwardDiff.gradient(negll, x)
    end
    rs = fit_model(dmf, NoLimits.SAEM(; louis_draws = 50, progress = false, louis = false); rng = Random.Xoshiro(1))
    θs = NoLimits.get_params(rs; scale = :untransformed)
    Ωs = Matrix(θs.Ω)
    @test Ωs[1, 2] / sqrt(Ωs[1, 1] * Ωs[2, 2]) < 0.95
    @test margll(θs) > -negll(x) - 0.5

    # Held at a small Ω the draws stay near (a, b), so their mean alone moves (a, b) by less than
    # 1 % per iteration; the location step, used while γ = 1, moves both together. The exact maximizer
    # does not depend on Ω.
    for (γ, reached) in ((1.0, true), (0.99, false))
        rh = fit_model(
            dmf,
            NoLimits.SAEM(;
                maxiters = 40, progress = false, louis = false, sa_schedule = :custom, sa_schedule_fn = (_, _) -> γ,
                laplace_finish = false
            );
            constants = (; Ω = [1.0e-4 0.0; 0.0 1.0e-5]), rng = Random.Xoshiro(1)
        )
        θh = NoLimits.get_params(rh; scale = :untransformed)
        @test isapprox([θh.a, θh.b], Z \ (sum(ys) ./ 50); atol = 0.02) == reached
    end
    # The smoothed statistics move like the draws.
    _, infos, cc = NoLimits.build_re_batch_infos(dmf, NamedTuple())
    llc = NoLimits.build_ll_cache(dmf)
    ls = NoLimits._saem_location_init(dmf, infos, (; η = :mvnormal), NoLimits.get_names(fef), nothing, nothing, ())
    θa = NoLimits.get_θ0_untransformed(fef)
    θb = copy(θa)
    θb.a += 0.7
    θb.b -= 0.2
    foreach((w, l) -> copyto!(w.loc0, l), ls.work, NoLimits._saem_locations(ls, dmf, θa, llc))
    draws = [[randn(rng, 2)] for _ in infos]
    st() = NoLimits.saem_sufficient_statistics(
        dmf, θa, [NoLimits.RandomEffectPosteriorSample(hcat(b...), nothing, nothing, :mcmc) for b in draws]
    )
    s, jac = NoLimits._saem_move_draws!(
        ls, θb, st(), dmf, infos, [copy(only(b)) for b in draws], draws, [Any[nothing] for _ in infos],
        NoLimits._init_saem_sample_store(1, 0.0, 1, infos), llc, [:η]
    )
    @test s.re.η.mean ≈ st().re.η.mean && s.re.η.second ≈ st().re.η.second && jac == 0

    # With `a` fixed by constants the maximizer of `b` depends on Ω, so neither `b` nor Ω
    # has a closed-form update; the moment update b = mean(η[2]) converged off the MLE.
    cf_c, num_c = NoLimits.saem_closed_form_eligibility(dmf; constants = (; a = 0.0))
    @test cf_c == [:σ]
    @test num_c == [:b, :Ω]
    # the federated primitives follow the same routing
    θc = NoLimits.get_θ0_untransformed(fef)
    θc.a = 0.0
    mc = NoLimits.MCEM(; sampler = MH(), turing_kwargs = (n_samples = 5, n_adapt = 5, progress = false))
    draws_c, _ = NoLimits.mcem_e_step(dmf, θc, mc, nothing; rng = Random.Xoshiro(3))
    st_c = NoLimits.saem_sufficient_statistics(dmf, θc, draws_c; constants = (; a = 0.0))
    @test !haskey(st_c.re, :η)
    upd_c = NoLimits.saem_closed_form_mstep(dmf, st_c, nothing, θc, 1.0; constants = (; a = 0.0))
    @test keys(upd_c.θ_updates) == (:σ,)
end

@testset "SAEM builtin_stats gaussian_re (multivariate diagonal + means)" begin
    res = fit_model(
        _SAEM_DIAG_DM,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            q_store_max = 2,
            maxiters = 2,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η = (:ω1, :ω2)),
            re_mean_params = (; η = (:μ1, :μ2))
        )
    )
    @test res isa FitResult
    θ = NoLimits.get_params(res; scale = :untransformed)
end

@testset "SAEM builtin_stats uses variance for MvNormal diagonal targets" begin
    dm = _SAEM_DIAG_DM
    θ = NoLimits.get_θ0_untransformed(_SAEM_DIAG_MODEL.fixed.fixed)
    stats = (;
        re = (;
            η = (
                family = :mvnormal, mean = [0.0, 0.0],
                second = [0.25 0.0; 0.0 0.04], n = 10,
            ),
        ),
        outcome = NamedTuple(),
        hmm = NamedTuple(),
    )

    updates = NoLimits._saem_builtin_updates_from_smoothed_stats(
        dm,
        θ,
        stats,
        NamedTuple(),
        NamedTuple(),
        (; η = (:ω1, :ω2)),
        NamedTuple()
    )
    @test isapprox(updates.ω1, 0.25; atol = 1.0e-12)
    @test isapprox(updates.ω2, 0.04; atol = 1.0e-12)
end

@testset "SAEM builtin_stats gaussian_re respects fixed-effect lower bounds for RE means" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            μ = RealNumber(0.2, lower = 0.0)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [-2.1, -1.8, -2.0, -1.9, -2.2, -1.7]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            q_store_max = 2,
            maxiters = 2,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η = :ω),
            re_mean_params = (; η = :μ)
        )
    )
    @test res isa FitResult
    θ = NoLimits.get_params(res; scale = :untransformed)

    # The data want μ near -2, so at the maximum μ sits at its bound 0, and ω is the spread about 0,
    # not about the mean of the draws: ω² = mean(ȳ²) - σ²/2 with σ² the pooled variance.
    rb = fit_model(
        dm, NoLimits.SAEM(; maxiters = 150, t0 = 50, progress = false, louis = false); rng = Random.Xoshiro(1)
    )
    θb = NoLimits.get_params(rb; scale = :untransformed)
    @test θb.μ < 0.02
    @test θb.ω ≈ sqrt(1.95^2 - 0.175 / 6) rtol = 0.05
    mcem = NoLimits._mcem_saem_opts(NoLimits.MCEM())
    @test NoLimits._saem_resolve_closed_form_config(dm, mcem; label = "MCEM").re_mean_params == (; η = :μ)

    # A mean fixed by `constants` is known: one frozen step from re_0 gives ω as the root
    # mean square of η about it, not about the draws' own mean.
    E = [-1.9, -2.0, -2.1]
    m1 = NoLimits.SAEM(;
        louis_draws = 50, maxiters = 1, t0 = 1, sa_burnin_iters = 0, mcmc_steps = 1,
        sampler = SaemixMH(n_kern1 = 0, n_kern2 = 0, n_kern3 = 0), progress = false,
        sa_anneal_alpha = 0.0
    )
    r1 = fit_model(
        dm, m1; constants = (; μ = 0.2), store_eb_modes = false,
        re_0 = (η = DataFrame(ID = [:A, :B, :C], η = E),)
    )
    θ1 = NoLimits.get_params(r1; scale = :untransformed)
    @test θ1.μ == 0.2
    @test θ1.ω ≈ sqrt(sum(abs2, E .- 0.2) / 3) rtol = 0.05     # up to the scale step (#613)
end

@testset "SAEM builtin_stats gaussian_re (multiple RE dists)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.4, scale = :log)
            τ_id = RealNumber(0.3, scale = :log)
            τ_site = RealNumber(0.2, scale = :log)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, τ_id); column = :ID)
            η_site = RandomEffect(Normal(0.0, τ_site); column = :SITE)
        end

        @formulas begin
            y ~ Normal(a + η_id + η_site, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        SITE = [:X, :X, :Y, :Y],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η_id = :τ_id, η_site = :τ_site)
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_stats gaussian_re (multiple normal outcomes)" begin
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

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η = :τ)
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_stats gaussian_re (multiple normal outcomes, separate σ)" begin
    res = fit_model(
        _SAEM_SEP_DM,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_stats = :closed_form,
            resid_var_param = (; y1 = :σ1, y2 = :σ2),
            re_cov_params = (; η = :τ)
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_stats skips missing normal outcomes (regression)" begin
    res = fit_model(
        _SAEM_SEP_DM_MISSING,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            q_store_max = 2,
            maxiters = 2,
            sa_burnin_iters = 0,  # burn-in iterations (γ = 0) skip the M-step
            builtin_stats = :closed_form,
            resid_var_param = (; y1 = :σ1, y2 = :σ2),
            re_cov_params = (; η = :τ)
        )
    )
    @test res isa FitResult
    notes = NoLimits.get_notes(res)
    @test notes.builtin_stats_mode_effective == :closed_form
    @test :builtin_stats in notes.closed_form_mstep_sources
    θ = NoLimits.get_params(res; scale = :untransformed)
end

@testset "SAEM builtin_stats gaussian_re falls back for non-Normal outcomes" begin
    # fx_bern_model: y ~ Bernoulli(logistic(a + η)), η ~ Normal(0, ω).
    res = fit_model(
        fx_bern_dm(),
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_stats = :closed_form,
            re_cov_params = (; η = :ω)
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_stats = :auto fit smoke (MvNormal diagonal + means)" begin
    res = fit_model(
        _SAEM_DIAG_DM,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            q_store_max = 2,
            maxiters = 2,
            builtin_stats = :auto
        )
    )
    @test res isa FitResult
end

# NOTE: the _saem_autodetect_gaussian_re config assertions (scalar RE with parameterized
# mean/sd, MvNormal diagonal + means, MvNormal symbol mean with fixed diagonal expression)
# live in estimation_saem_autodetect_tests.jl.
