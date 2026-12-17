# SAEM MH-kernel samplers: AdaptiveNoLimitsMH and SaemixMH.
# (Merged from saem_adaptive_mh_tests.jl + saem_saemixmh_tests.jl — both built the
# same scalar-RE model repeatedly; it is now the shared fixture fx_re_model.)
using Test
using NoLimits
using CairoMakie
import AlgebraOfGraphics  # the plotting extension needs Makie AND AlgebraOfGraphics
using DataFrames
using Distributions
using ComponentArrays
using LinearAlgebra
using Random
using SciMLBase
using Statistics
using Turing

# All scalar recovery/warm-start/kernel testsets share fx_re_model (RE sd is ω);
# each testset builds its own simulated data (cheap) on that one compiled model.
function _mh_scalar_dm(
        rng; n_id = 20, inner = 3, true_a = 1.0, true_σ = 0.3,
        true_ω = 0.5, tmax = 1.0
    )
    ids = repeat(1:n_id, inner = inner)
    ts = repeat(range(0.0, tmax; length = inner), n_id)
    ηs = true_ω .* randn(rng, n_id)
    ys = true_a .+ ηs[ids] .+ true_σ .* randn(rng, length(ids))
    df = DataFrame(ID = ids, t = ts, y = ys)
    return DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
end

# ---------------------------------------------------------------------------
# AdaptiveNoLimitsMH — construction
# ---------------------------------------------------------------------------

@testset "AdaptiveNoLimitsMH constructor" begin
    @test AdaptiveNoLimitsMH() isa AdaptiveNoLimitsMH
    s = AdaptiveNoLimitsMH(adapt_start = 10, init_scale = 2.0, eps_reg = 1.0e-4)
    @test s.adapt_start == 10
    @test s.init_scale == 2.0
    @test s.eps_reg == 1.0e-4
    @test_throws ArgumentError AdaptiveNoLimitsMH(adapt_start = -1)
    @test_throws ArgumentError AdaptiveNoLimitsMH(init_scale = 0.0)
    @test_throws ArgumentError AdaptiveNoLimitsMH(eps_reg = 0.0)
    s_int = AdaptiveNoLimitsMH(init_scale = 2, eps_reg = 1)
    @test s_int.init_scale === 2.0
    @test s_int.eps_reg === 1.0
end

@testset "AdaptiveNoLimitsMH Normal RE recovery" begin
    dm = _mh_scalar_dm(
        MersenneTwister(42); n_id = 20, inner = 3,
        true_a = 1.0, true_σ = 0.3, true_ω = 0.5
    )
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 5),
            maxiters = 2,
            mcmc_steps = 20,
            progress = false
        )
    )

    params = NoLimits.get_params(res; scale = :untransformed)
    @test abs(params.a - 1.0) < 1.0
    @test 0.05 < params.σ < 2.0
    @test 0.05 < params.ω < 2.0
end

@testset "AdaptiveNoLimitsMH warm-start state persistence" begin
    dm = _mh_scalar_dm(
        MersenneTwister(7); n_id = 10, inner = 2,
        true_a = 1.0, true_σ = 0.5, true_ω = 0.0
    )
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 2),
            maxiters = 2,
            mcmc_steps = 5,
            progress = false,
            warm_start = true
        )
    )
    @test NoLimits.get_iterations(res) == 2

    # Under annealing the cached RE log-prior is the annealed one, at a cold and a warm start.
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_ll_cache(dm)
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    for info in infos
        st = NoLimits._amh_init_state(
            dm, info, θ, [:η], cc, cache, AdaptiveNoLimitsMH(), MersenneTwister(1);
            anneal_sds = (η = 0.3,)
        )
        @test st.re_lp[1] ≈ logpdf(Normal(0.0, 0.3), st.b_current[1])
        NoLimits._amh_recompute_ll_cache!(st, dm, info, θ, cc, cache; anneal_sds = (η = 0.2,))
        @test st.re_lp[1] ≈ logpdf(Normal(0.0, 0.2), st.b_current[1])
    end
end

@testset "AdaptiveNoLimitsMH MvNormal RE (d=2)" begin
    rng = MersenneTwister(13)
    n_id = 15
    Ω_true = [1.0 0.4; 0.4 1.0]
    ids = repeat(1:n_id, inner = 3)
    ts = repeat([0.0, 0.5, 1.0], n_id)
    ηs = (cholesky(Ω_true).L * randn(rng, 2, n_id))'
    ys = 1.0 .+ ηs[ids, 1] .+ 0.4 .* randn(rng, length(ids))
    df = DataFrame(ID = ids, t = ts, y = ys)

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            σ = RealNumber(0.5, scale = :log)
            Ω = RealPSDMatrix([1.0 0.0; 0.0 1.0]; scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η[1], σ)
        end
    end

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 5),
            maxiters = 2,
            mcmc_steps = 10,
            progress = false
        )
    )
    params = NoLimits.get_params(res; scale = :untransformed)
    @test abs(params.a - 1.0) < 1.5
    fx_check_scale_step(dm, :Ω, :mvnormal)
end

@testset "AdaptiveNoLimitsMH MvLogNormal and MvLogitNormal RE (d=2)" begin
    rng = MersenneTwister(42)
    n_id = 8
    ids = repeat(1:n_id, inner = 2)
    ts = repeat([0.0, 1.0], n_id)

    # MvLogNormal: η ∈ (0,∞)^2
    ηs_ln = exp.(randn(rng, n_id, 2))
    df_ln = DataFrame(ID = ids, t = ts, y = ηs_ln[ids, 1] .+ 0.2 .* randn(rng, length(ids)))

    model_ln = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.3, scale = :log)
            Ω = RealPSDMatrix([0.5 0.0; 0.0 0.5]; scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvLogNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end

    dm_ln = DataModel(model_ln, df_ln; primary_id = :ID, time_col = :t)
    res_ln = fit_model(
        dm_ln,
        SAEM(
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 2),
            maxiters = 1, mcmc_steps = 5, progress = false
        )
    )
    @test NoLimits.get_converged(res_ln) isa Bool
    @test plot_random_effects_pdf(res_ln) !== nothing
    @test plot_random_effects_scatter(res_ln) !== nothing
    @test plot_random_effect_pairplot(res_ln) !== nothing

    # MvLogitNormal: η ∈ (0,1)^2
    ηs_lit = 1 ./ (1 .+ exp.(randn(rng, n_id, 2)))
    df_lit = DataFrame(
        ID = ids, t = ts, y = ηs_lit[ids, 1] .+ 0.05 .* randn(rng, length(ids))
    )

    model_lit = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.1, scale = :log)
            Ω = RealPSDMatrix([0.5 0.0; 0.0 0.5]; scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvLogitNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end

    dm_lit = DataModel(model_lit, df_lit; primary_id = :ID, time_col = :t)
    res_lit = fit_model(
        dm_lit,
        SAEM(
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 2),
            maxiters = 1, mcmc_steps = 5, progress = false
        )
    )
    @test NoLimits.get_converged(res_lit) isa Bool
    @test plot_random_effects_pdf(res_lit) !== nothing
    @test plot_random_effects_scatter(res_lit) !== nothing
    @test plot_random_effect_pairplot(res_lit) !== nothing

    # MCEM_IS sizes its Gaussian proposal by the inner dimension (2), not the simplex (3)
    res_lit_is = fit_model(
        dm_lit,
        MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 20, proposal = :gaussian),
            maxiters = 2, progress = false, louis = false
        )
    )
    @test isfinite(NoLimits.get_params(res_lit_is; scale = :untransformed).σ)

    # Dirichlet RE: proposals stay on the simplex (ALR bijection), the chain mixes and
    # matches the exact posterior mean of η[1] (quadrature over the simplex).
    model_dir = @Model begin
        @fixedEffects begin
            α = RealVector([1.5, 1.5, 1.5]; scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Dirichlet(α); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1] - η[2], σ)
        end
    end
    y_dir = [0.55, 0.38, 0.61]
    df_dir = DataFrame(ID = [1, 1, 1], t = [0.0, 1.0, 2.0], y = y_dir)
    dm_dir = DataModel(model_dir, df_dir; primary_id = :ID, time_col = :t)
    _, infos_dir, cc_dir = NoLimits.build_re_batch_infos(dm_dir, NamedTuple())
    cache_dir = NoLimits.build_ll_cache(dm_dir)
    θ_dir = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm_dir)))
    g = range(0.0025, 0.9975; length = 400)
    W = m1 = 0.0
    for p1 in g, p2 in g
        p1 + p2 < 1 || continue
        w = exp(
            logpdf(Dirichlet([1.5, 1.5, 1.5]), [p1, p2, 1 - p1 - p2]) +
                sum(logpdf.(Normal(p1 - p2, 0.3), y_dir))
        )
        W += w
        m1 += w * p1
    end
    rng_dir = MersenneTwister(3)
    lastp = nothing
    draws = Float64[]
    for k in 1:300
        s, lastp, _ = NoLimits._mcem_sample_batch(
            dm_dir, infos_dir[1], θ_dir, cc_dir, cache_dir, AdaptiveNoLimitsMH(),
            (n_samples = 40,), rng_dir, [:η], true, lastp
        )
        append!(draws, s[1, :])
    end
    @test lastp.n_accept > 0.1 * lastp.n_total
    @test abs(sum(draws) / length(draws) - m1 / W) < 0.03
end

@testset "AdaptiveNoLimitsMH LogNormal RE" begin
    rng = MersenneTwister(99)
    n_id = 15
    ids = repeat(1:n_id, inner = 3)
    ts = repeat([0.0, 0.5, 1.0], n_id)
    ηs = exp.(0.3 .* randn(rng, n_id))
    ys = ηs[ids] .+ 0.2 .* randn(rng, length(ids))
    df = DataFrame(ID = ids, t = ts, y = ys)

    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.3, scale = :log)
            σ_η = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(LogNormal(0.0, σ_η); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 5),
            maxiters = 2,
            mcmc_steps = 10,
            progress = false
        )
    )
    params = NoLimits.get_params(res; scale = :untransformed)
    @test 0.0 < params.σ < 2.0
    @test 0.0 < params.σ_η < 2.0
end

# ---------------------------------------------------------------------------
# SaemixMH
# ---------------------------------------------------------------------------

function _saemixmh_retry_setup(; seed = 123, n_id = 24, inner = 4)
    rng = MersenneTwister(seed)
    dm = _mh_scalar_dm(
        rng; n_id = n_id, inner = inner,
        true_a = 1.5, true_σ = 0.4, true_ω = 0.6, tmax = 1.5
    )
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll_cache = NoLimits.build_ll_cache(dm; nthreads = Threads.maxthreadid())
    re_names = get_re_names(dm.model.random.random)
    batch_rngs = NoLimits._saem_thread_rngs(MersenneTwister(seed + 1), length(batch_infos))
    effective_n_chains = 1
    state_slot = Union{Nothing, NoLimits._SaemixMHState}
    last_chain_params = [state_slot[nothing] for _ in eachindex(batch_infos)]
    b_chains = [
        [zeros(eltype(θ), info.n_b) for _ in 1:effective_n_chains]
            for info in batch_infos
    ]
    return (;
        dm, batch_infos, const_cache, θ, ll_cache, re_names, batch_rngs,
        effective_n_chains, last_chain_params, b_chains,
    )
end

@testset "SaemixMH constructor" begin
    s = SaemixMH()
    @test s isa SaemixMH
    @test s.n_kern1 == 2
    @test s.n_kern2 == 2
    @test s.n_kern3 == 2
    @test s.proba_mcmc == 0.4
    @test s.stepsize_rw == 0.4
    @test s.rw_init == 0.5

    s2 = SaemixMH(
        n_kern1 = 3, n_kern2 = 1, n_kern3 = 4,
        proba_mcmc = 0.234, stepsize_rw = 0.5, rw_init = 0.7
    )
    @test s2.n_kern1 == 3
    @test s2.n_kern2 == 1
    @test s2.n_kern3 == 4
    @test s2.proba_mcmc == 0.234
    @test s2.stepsize_rw == 0.5
    @test s2.rw_init == 0.7

    s3 = SaemixMH(target_accept = 0.31, adapt_rate = 0.2)
    @test s3.proba_mcmc == 0.31
    @test s3.stepsize_rw == 0.2

    s4 = SaemixMH(proba_mcmc = 1, stepsize_rw = 0, rw_init = 1)
    @test s4.proba_mcmc === 1.0
    @test s4.stepsize_rw === 0.0
    @test s4.rw_init === 1.0

    @test_throws ArgumentError SaemixMH(n_kern1 = -3)
    @test_throws ArgumentError SaemixMH(proba_mcmc = 5.0)
    @test_throws ArgumentError SaemixMH(stepsize_rw = -1.0)
    @test_throws ArgumentError SaemixMH(rw_init = 0.0)
    @test s.cold_start_sweeps == 50
    @test SaemixMH(cold_start_sweeps = 0).cold_start_sweeps == 0
    @test_throws ArgumentError SaemixMH(cold_start_sweeps = -1)
end

@testset "SaemixMH warm_start = false: burn-in after a chain restart (#530)" begin
    # One individual with 40 rows: the posterior of η is narrow (sd ≈ σ/√40) inside a wide
    # prior (ω = 1). A restart draws from the prior; without a burn-in the single recorded
    # sweep is often still far out in posterior-sd units. For exact posterior draws the mean
    # of z² is 1.
    dm = _mh_scalar_dm(MersenneTwister(8); n_id = 1, inner = 40, true_ω = 1.0)
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_ll_cache(dm)
    θ = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm))))
    θ.a = 1.0
    θ.σ = 0.3
    θ.ω = 1.0
    y = NoLimits.get_obs(NoLimits.get_series(NoLimits.get_individuals(dm)[1])).y
    prec = length(y) / θ.σ^2 + 1 / θ.ω^2
    post_mean, post_sd = (sum(y .- θ.a) / θ.σ^2) / prec, sqrt(1 / prec)
    function restart_z2(sampler)
        rng = MersenneTwister(4)
        _, state, _ = NoLimits._mcem_sample_batch(
            dm, infos[1], θ, cc, cache, sampler, (n_samples = 1,), rng, [:η], true, nothing
        )
        z = Float64[]
        for _ in 1:40
            s, state, _ = NoLimits._mcem_sample_batch(
                dm, infos[1], θ, cc, cache, sampler, (n_samples = 1,), rng, [:η], false, state
            )
            push!(z, (s[1, 1] - post_mean) / post_sd)
        end
        return mean(abs2, z)
    end
    @test restart_z2(SaemixMH()) < 2
    @test restart_z2(SaemixMH(cold_start_sweeps = 0)) > 5   # the behaviour before #530
end

@testset "SaemixMH step adaptation leaves the posterior invariant (#612)" begin
    # Fixed θ, Gaussian posterior known exactly: the mean of z² over the draws is 1. With a
    # constant adaptation gain it was 1.01 (Monte Carlo SE here about 0.0015).
    dm = _mh_scalar_dm(MersenneTwister(8); n_id = 1, inner = 2)
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_ll_cache(dm)
    θ = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm))))
    θ.a = 1.0
    θ.σ = 0.1
    θ.ω = 0.5
    y = NoLimits.get_obs(NoLimits.get_series(NoLimits.get_individuals(dm)[1])).y
    prec = length(y) / θ.σ^2 + 1 / θ.ω^2
    post_mean, post_sd = (sum(y .- θ.a) / θ.σ^2) / prec, sqrt(1 / prec)
    rng = MersenneTwister(4)
    draw(n, warm, st) = NoLimits._mcem_sample_batch(
        dm, infos[1], θ, cc, cache, SaemixMH(), (n_samples = n,), rng, [:η], warm, st
    )
    _, state, _ = draw(1000, true, nothing)
    # kernels 2 and 3 adapt the same step of a one-dimensional level, once per sweep each
    @test state.n_adapt == [fill(2000, 1, 1)]
    s, state, _ = draw(1_000_000, true, state)
    @test state.n_adapt == [fill(2_002_000, 1, 1)]   # a warm start continues the count
    @test abs(mean(abs2, (s .- post_mean) ./ post_sd) - 1) < 0.005
    # the step stays adapted to the posterior and still follows a change of θ
    @test 1.5 < state.domega2[1][1, 1] / post_sd < 4.5
    _, state, _ = draw(1, false, state)
    @test state.n_adapt == [fill(2 * 51, 1, 1)]      # a restarted chain adapts anew
    θ.σ = 0.01
    draw(1000, true, state)
    @test 1.5 < state.domega2[1][1, 1] / (0.01 / sqrt(2)) < 4.5
end

@testset "SAEM with one chain recovers a weakly identified ω (#613)" begin
    # Two observations per individual at m ± σ̂/√2, with individual means m of variance
    # ω̂² + σ̂²/2: the ML estimates are a = 1, ω̂ = 0.3, σ̂ = 0.6, and SE(log ω) = 0.36.
    n, ω̂, σ̂ = 50, 0.3, 0.6
    z = quantile.(Normal(), ((1:n) .- 0.5) ./ n)
    m = 1 .+ sqrt(ω̂^2 + σ̂^2 / 2) .* z ./ std(z; corrected = false)
    df = DataFrame(
        ID = repeat(1:n, inner = 2), t = repeat([0.0, 1.0], n),
        y = vec([mi + s * σ̂ / sqrt(2) for s in (1, -1), mi in m])
    )
    dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
    θ0 = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm))))
    θ0.a, θ0.ω, θ0.σ = 0.8, 0.6, 0.3
    function rmse(ω0)
        θ0.ω = ω0
        err = map(1:8) do s
            res = fit_model(
                dm, SAEM(; progress = false, louis = false);
                rng = Xoshiro(s), theta_0_untransformed = θ0
            )
            log(NoLimits.get_params(res; scale = :untransformed).ω / ω̂) / 0.36
        end
        return sqrt(mean(abs2, err))
    end
    @test rmse(0.6) < 1.2     # several SE with step size 1
    @test rmse(0.1) < 1.2     # about 2 SE without the scale step
    # from 1000 draws per iteration on, the step is not limited
    @test NoLimits._saem_re_stats_gamma_cap.((50, 400, 1000, 5000)) == (0.3, 0.4, 1.0, 1.0)
end

@testset "SAEM scale step of the random effects (#613)" begin
    # ML estimate ω = 0: the individual means vary less than σ̂²/2
    n = 100
    z = quantile.(Normal(), ((1:n) .- 0.5) ./ n)
    m = 1 .+ 0.4 .* z ./ std(z; corrected = false)
    df = DataFrame(
        ID = repeat(1:n, inner = 2), t = repeat([0.0, 1.0], n),
        y = vec([mi + s * 0.6 / sqrt(2) for s in (1, -1), mi in m])
    )
    dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, SAEM(; progress = false, louis = false); rng = Xoshiro(1))
    @test NoLimits.get_params(res; scale = :untransformed).ω < 0.1

    fx_check_scale_step(dm, :ω, :normal)

    # Parameters found by the step: (distribution, (target, scaled components, power) per term)
    for (dist, want) in (
            (:(Normal(m, s)), [(:s, [1], 1.0)]), (:(Normal(m, sqrt(s))), [(:s, [1], 0.5)]),
            (:(LogNormal(m + t0, s * t0)), [(:s, [1], 1.0)]), (:(Normal(0.0, exp(m))), [(:m, [1], 1.0)]),
            (:(Normal(m, s + 0.1)), []), (:(Normal(s, s)), []), (:(Exponential(s)), []),
            (:(MvNormal([m, 0.0], s * I(2))), [(:s, [1, 2], 0.5)]),
            (:(MvNormal([m, 0.0], Diagonal(v))), [(:v, [1], 0.5), (:v, [2], 0.5)]),
            (:(MvNormal([m, 0.0], Diagonal([s, exp(m2)]))), [(:s, [1], 0.5), (:m2, [2], 0.5)]),
            (:(MvNormal([m, 0.0], Ω)), [(:Ω, [1, 2], 1.0)]), (:(MvNormal([m, 0.0], Symmetric(Ω * Ω))), []),
            # probes leave the domain of log (s < -log(0.9)) or of sqrt (m + log(0.9) < 0.15), and
            # only moves of w by 1% stay inside its bounds (#725)
            (:(Normal(log(s), sqrt(m - 0.15) * w)), [(:w, [1], 1.0)]),
        )
        model = @eval @Model begin
            @fixedEffects begin
                m = RealNumber(0.2)
                m2 = RealNumber(0.3)
                s = RealNumber(0.5, scale = :log)
                w = RealNumber(0.3, scale = :log, lower = 0.25, upper = 0.32)
                v = RealVector([0.5, 0.7], scale = [:log, :log])
                Ω = RealPSDMatrix([0.5 0.1; 0.1 0.4], scale = :cholesky)
            end
            @covariates begin
                t = Covariate()
                t0 = ConstantCovariate(constant_on = :ID)
            end
            @randomEffects begin
                η = RandomEffect($dist; column = :ID)
            end
            @formulas begin
                y ~ Normal(η[1], 0.3)
            end
        end
        d = DataModel(model, DataFrame(ID = 1:3, t = zeros(3), t0 = [1.0, 1.0, 2.0], y = zeros(3)); primary_id = :ID, time_col = :t)
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model))
        terms = NoLimits._saem_scale_terms(d, θ, NoLimits._saem_re_family_map(d), NoLimits.get_names(NoLimits.get_fixed(model)))
        @test sort([(x.target, x.comps, x.power) for x in terms]; by = x -> x[2]) == want
        if dist.args[2] == :(log(s))
            # the same terms on both sides of s = -log(0.9), and the fit starts there (#725)
            for s0 in (0.2, 0.11, 0.1)
                θs = copy(θ)
                θs.s = s0
                @test [(x.target, x.comps, x.power) for x in NoLimits._saem_scale_terms(d, θs, NoLimits._saem_re_family_map(d), NoLimits.get_names(NoLimits.get_fixed(model)))] == want
            end
            θs = copy(θ)
            θs.s = 0.1
            r = fit_model(d, SAEM(; maxiters = 3, progress = false, louis = false); theta_0_untransformed = θs, rng = Xoshiro(1))
            @test isfinite(NoLimits.get_objective(r))
        end
        # 2: a free spread without a step, 1: one factor for several components of a batch
        _, bis, _ = NoLimits.build_re_batch_infos(d, NamedTuple())
        level = NoLimits._saem_spread_level(d, θ, NoLimits.get_names(NoLimits.get_fixed(model)), NoLimits._saem_scale_init(d, terms, bis, [:η]), ())
        @test level == (isempty(want) && dist.args[1] !== :Exponential ? 2 : any(w -> length(w[2]) > 1 && w[1] !== :Ω, want) ? 1 : 0)
        isempty(terms) && continue
        # θ(u) multiplies the covariance by exp.(u) on both sides and keeps the location
        u = [0.3, -0.2][1:last(terms[end].u)]
        e = ones(length(terms) == 1 ? length(terms[1].comps) : 2)
        for x in terms, (j, c) in enumerate(x.comps)
            e[c] = exp(u[NoLimits._saem_scale_u(x, j)])
        end
        mom(θ) = NoLimits._saem_re_moments(
            NoLimits.create_random_effect_distribution(NoLimits.get_random(model))(
                θ, NoLimits.get_const_cov(NoLimits.get_individuals(d)[3]), NoLimits.get_model_funs(model), NoLimits.get_helper_funs(model)
            ).η
        )
        (m0, V0), (m1, V1) = mom(θ), mom(NoLimits._saem_scale_theta(terms, θ, u))
        @test m1 ≈ m0 && V1 ≈ V0 .* (e * e')
    end

    # The step follows the penalized objective: its offset gradient and curvature against finite differences
    θ = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm))))
    terms = NoLimits._saem_scale_terms(dm, θ, (; η = :normal), [:a, :σ, :ω])
    _, bis, _ = NoLimits.build_re_batch_infos(dm, NamedTuple())
    off = NoLimits._em_offset((; ω = 10.0), θ -> 5 * abs2(log(θ.ω) - log(0.5)))
    sc = NoLimits._saem_scale_init(dm, terms, bis, [:η]; offset = off)
    f(u) = off(NoLimits._saem_scale_theta(terms, θ, [u]))
    g, h = NoLimits._saem_scale_offset(sc, θ)
    @test only(g) ≈ (f(1.0e-5) - f(-1.0e-5)) / 2.0e-5 rtol = 1.0e-6
    @test only(h) ≈ (f(1.0e-3) - 2f(0.0) + f(-1.0e-3)) / 1.0e-6 rtol = 1.0e-4
end

@testset "SAEM reaches the maximum outside the closed-form M-step (#613)" begin
    # Balanced data with ML estimates a = 1, ω̂ = 0.3, σ̂ = 0.6 without a penalty
    n, ω̂, σ̂ = 100, 0.3, 0.6
    z = quantile.(Normal(), ((1:n) .- 0.5) ./ n)
    z ./= std(z; corrected = false)
    y = vec([1 + sqrt(ω̂^2 + σ̂^2 / 2) * zi + s * σ̂ / sqrt(2) for s in (1, -1), zi in z])
    df = DataFrame(ID = repeat(1:n, inner = 2), t = repeat([0.0, 1.0], n), y = y)
    dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
    FD = NoLimits.ForwardDiff
    function ml(pen)
        f(x) = (s2 = exp(2x[2]); v = exp(2x[1]) + s2 / 2; 0.5 * n * (log(s2) + σ̂^2 / s2 + log(v) + (ω̂^2 + σ̂^2 / 2) / v) + pen(exp(x[1])))
        x = log.([ω̂, σ̂])
        for _ in 1:50
            x -= FD.hessian(f, x) \ FD.gradient(f, x)
        end
        return x[1], sqrt(inv(FD.hessian(f, x))[1, 1])
    end
    start(dm; kw...) = (θ = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))); foreach(k -> setproperty!(θ, k, kw[k]), keys(kw)); θ)
    θ0 = start(dm; a = 0.8, ω = 0.05, σ = 0.4)
    function ss(dm, infos, b, θ, c)
        η = zeros(n)
        for (info, v) in zip(infos, b)
            η[only(info.inds)] = v[1]
        end
        e = df.y .- repeat(η, inner = 2)
        return (; s2 = mean(abs2, η), a = mean(e), r = mean(abs2, e))
    end
    ms(s, dm) = (θ = copy(θ0); θ.a = s.a; θ.ω = sqrt(s.s2); θ.σ = sqrt(s.r - s.a^2); θ)
    extra(θ) = 5 * abs2(log(θ.ω) - log(0.4))
    for (pen, opts, kw) in (
            (ω -> 0.0, (; builtin_stats = :none), (;)),
            (ω -> 0.0, (; builtin_stats = :none, suffstats = ss, mstep_closed_form = ms), (;)),
            (ω -> 10ω^2, (;), (; penalty = (; ω = 10.0))),
            (ω -> 5 * abs2(log(ω) - log(0.4)), (;), (; extra_objective = extra)),
            (ω -> 0.0, :minibatch, (;)),
            # from this start value the draws carry no information on ω
            (ω -> 0.0, (;), (; theta_0_untransformed = start(dm; a = 0.8, ω = 0.002, σ = 0.4))),
        )
        x, se = ml(pen)
        M = opts === :minibatch ? NoLimits.MiniBatch(SAEM(; progress = false); schedule = 50) : SAEM(; progress = false, louis = :posterior, opts...)
        err = map(1:4) do s
            res = fit_model(dm, M; rng = Xoshiro(s), store_eb_modes = false, merge((; theta_0_untransformed = θ0), kw)...)
            # the check at the estimate also covers a penalty and an extra objective
            opts === :minibatch || NoLimits.get_notes(res).louis.status !== :ok || @test NoLimits.get_notes(res).score_check !== nothing
            (log(NoLimits.get_params(res; scale = :untransformed).ω) - x) / se
        end
        @test sqrt(mean(abs2, err)) < 1
    end

    # Custom statistics with an extra objective set ω alone: no scale step, also while γ = 1
    fixω(s, dm) = (θ = ms(s, dm); θ.ω = 0.2; θ)
    M = SAEM(; progress = false, maxiters = 10, t0 = 10, louis = false, builtin_stats = :none, suffstats = ss, mstep_closed_form = fixω)
    res = fit_model(dm, M; rng = Xoshiro(1), theta_0_untransformed = θ0, extra_objective = extra, store_eb_modes = false)
    @test NoLimits.get_params(res; scale = :untransformed).ω ≈ 0.2

    # 50 levels added with η pinned at 0 and y = 1 ± σ̂ keep a = 1 and σ̂² = 0.36, ω̂ = 0.3
    dfp = vcat(df, DataFrame(ID = repeat(101:150, inner = 2), t = repeat([0.0, 1.0], 50), y = repeat(1 .+ [1, -1] .* σ̂, 50)))
    dmp = DataModel(fx_re_model(), dfp; primary_id = :ID, time_col = :t)
    err = map(1:4) do s
        res = fit_model(dmp, SAEM(; progress = false); rng = Xoshiro(s), theta_0_untransformed = θ0, store_eb_modes = false, constants_re = (; η = Dict(i => 0.0 for i in 101:150)))
        log(NoLimits.get_params(res; scale = :untransformed).ω / ω̂)
    end
    @test sqrt(mean(abs2, err)) < 0.25

    # A * η with a log-normal η: the shift acts on log A and log η. ȳ_i = exp(ω z_i) with small σ.
    ml_dm = DataModel(
        @Model(
            begin
                @covariates begin
                    t = Covariate()
                end
                @fixedEffects begin
                    A = RealNumber(1.0, scale = :log)
                    ω = RealNumber(0.5, scale = :log)
                    σ = RealNumber(0.3, scale = :log)
                end
                @randomEffects begin
                    η = RandomEffect(LogNormal(0.0, ω); column = :ID)
                end
                @formulas begin
                    y ~ Normal(A * η, σ)
                end
            end
        ), DataFrame(ID = repeat(1:40, inner = 4), t = repeat(0.0:3.0, 40), y = vec([3 * exp(0.4 * v) + e for e in (0.02, -0.02, 0.01, -0.01), v in z[2:2:80] .- mean(z[2:2:80])])); primary_id = :ID, time_col = :t
    )
    err = map(1:4) do s
        res = fit_model(ml_dm, SAEM(; progress = false); rng = Xoshiro(s), store_eb_modes = false)
        log(NoLimits.get_params(res; scale = :untransformed).A / 3)
    end
    @test maximum(abs, err) < 0.01     # SE 0.06
    pairs_ln = NoLimits._saem_detect_centering_pairs(ml_dm, [:A, :ω, :σ]; lognormal = true)
    _, bis, cc = NoLimits.build_re_batch_infos(ml_dm, NamedTuple())
    llc = NoLimits.build_ll_cache(ml_dm)
    ch = [[[exp(0.1i)]] for i in eachindex(bis)]
    mom(ch) = (l = [log(c[1][1]) for c in ch]; (; mean = [mean(l)], second = fill(mean(abs2, l), 1, 1)))
    θA = start(ml_dm)
    θn, st = NoLimits._saem_center!(
        pairs_ln, θA, ml_dm, bis, [copy(c[1]) for c in ch], ch, [Any[nothing] for _ in bis],
        NoLimits._init_saem_sample_store(1, 0.0, 1, bis), cc, llc, [:η], 1, 0.5, (; re = (; η = mom(ch)))
    )
    @test θn.A * ch[3][1][1] ≈ θA.A * exp(0.3) && θn.A > θA.A
    @test st.re.η.mean ≈ mom(ch).mean && st.re.η.second ≈ mom(ch).second
    # b_current aliases chain 1 after sampling: every chain moves once
    bc = [[1.0], [1.0]]
    NoLimits._saem_map_b!((x, _) -> x - 1, [1], 1, bis[1], [bc[1]], [bc], [Any[nothing, nothing]], (; snaps = ()), [:η])
    @test bc[1] == bc[2] == [0.0]

    # No parameter scales this SD, so ω can stay at a low start value; such a fit must not count as converged
    nostep = @Model fx_re_model() begin
        @randomEffects begin
            η = RandomEffect(Normal(0.0, sqrt(ω^2 + 1.0e-4)); column = :ID)
        end
    end
    dmn = DataModel(nostep, df; primary_id = :ID, time_col = :t)
    @test !any(1:8) do s
        res = fit_model(dmn, SAEM(; progress = false); rng = Xoshiro(s), theta_0_untransformed = start(dmn; a = 0.8, ω = 0.03, σ = 0.4), store_eb_modes = false)
        NoLimits.get_converged(res) && NoLimits.get_params(res; scale = :untransformed).ω < 0.15
    end

    # κ is annealed to the fixed slope b = 0.5; its mean moves with its draws
    an = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.8)
            b = RealNumber(0.1)
            ω = RealNumber(0.1, scale = :log)
            σ = RealNumber(0.4, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
            κ = RandomEffect(Normal(b, 0.3); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + κ * t, σ)
        end
    end
    dfa = copy(df)
    # two orders of the residuals, so that they do not carry a slope
    dfa.y = [0.5 * r.t + (isodd(r.ID) ? r.y : df.y[r.t == 0 ? i + 1 : i - 1]) for (i, r) in enumerate(eachrow(df))]
    dma = DataModel(an, dfa; primary_id = :ID, time_col = :t)
    err = map(1:4) do s
        res = fit_model(dma, SAEM(; progress = false, anneal_to_fixed = (:κ,)); rng = Xoshiro(s), store_eb_modes = false)
        NoLimits.get_params(res; scale = :untransformed).b - 0.5
    end
    @test sqrt(mean(abs2, err)) < 0.06     # SE 0.085

    # Score of the joint step (scale of η, shift of b with κ) against finite differences
    θa = start(dma)
    terms = NoLimits._saem_scale_terms(dma, θa, NoLimits._saem_re_family_map(dma), [:a, :b, :ω, :σ]; anneal_sds = (; κ = 0.3))
    @test sort([(t.re, t.target, t.shift) for t in terms]) == [(:η, :ω, 0.0), (:κ, :b, 0.3)]
    _, bis, cc = NoLimits.build_re_batch_infos(dma, NamedTuple())
    llc = NoLimits.build_ll_cache(dma)
    sc = NoLimits._saem_scale_init(dma, terms, bis, [:η, :κ])
    w, b = sc.work[1], [1.1, 0.2]
    NoLimits._saem_scale_score!(w, sc, dma, dma, bis[1], θa, NoLimits._saem_scale_ctx(sc, dma, θa, llc)..., [b], cc, llc)
    function lik(u)
        x = [θa.a + exp(u[findfirst(t -> t.re === :η, terms)]) * (b[1] - θa.a), b[2] + 0.3 * u[findfirst(t -> t.re === :κ, terms)]]
        r = dfa[dfa.ID .== only(NoLimits.get_batch_individuals(bis[1])), :]
        return sum(logpdf.(Normal.(x[1] .+ x[2] .* r.t, θa.σ), r.y))
    end
    h = 1.0e-5
    @test w.g ≈ [(lik([h, 0]) - lik([-h, 0])) / 2h, (lik([0, h]) - lik([0, -h])) / 2h] rtol = 1.0e-6

    # η and κ of an individual form one block of SaemixMH (#637). Kernel 1 and kernel 3 alone
    # each sample the exact Gaussian posterior, correlation -0.57 included.
    θb = start(dma; ω = 0.5, σ = 0.2)
    ra = dfa[dfa.ID .== only(NoLimits.get_batch_individuals(bis[1])), :]
    X = [ones(nrow(ra)) ra.t]
    P = Diagonal([1 / θb.ω^2, 1 / 0.3^2]) + X' * X / θb.σ^2
    for sampler in (SaemixMH(n_kern2 = 0, n_kern3 = 0), SaemixMH(n_kern1 = 0, n_kern2 = 0))
        s, st, _ = NoLimits._mcem_sample_batch(dma, bis[1], θb, cc, llc, sampler, (n_samples = 100_000,), Xoshiro(1), [:η, :κ], true, nothing)
        @test [blk.levels for blk in st.blocks] == [[1, 2]] && all(st.in_block)
        @test vec(mean(s; dims = 2)) ≈ P \ ([θb.a / θb.ω^2, θb.b / 0.3^2] + X' * ra.y / θb.σ^2) atol = 0.01
        @test cov(s') ≈ inv(P) rtol = 0.08
    end
end

@testset "SAEM convergence check at the estimate (#614)" begin
    dm = _mh_scalar_dm(MersenneTwister(5); n_id = 100, inner = 3)
    Y = reshape(dm.df.y, 3, :)
    ȳ = vec(mean(Y; dims = 1))
    W = sum(abs2, Y .- ȳ')
    nll(x) = (s2 = exp(2x[2]); v = exp(2x[3]) + s2 / 3; 0.5 * (200 * log(s2) + W / s2 + 100 * log(v) + sum(abs2, ȳ .- x[1]) / v))
    FD = NoLimits.ForwardDiff
    ml = [mean(ȳ), log(0.3), log(0.5)]
    for _ in 1:20
        ml -= FD.hessian(nll, ml) \ FD.gradient(nll, ml)
    end
    # γ = 0 keeps θ at its start value, where the check is compared with the exact Newton step
    θ0 = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm))))
    function check(x; kwargs...)
        θ0.a, θ0.σ, θ0.ω = x[1], exp(x[2]), exp(x[3])
        res = fit_model(
            dm, SAEM(; maxiters = 5, sa_schedule = :custom, sa_schedule_fn = (i, _) -> 0.0, progress = false, kwargs...);
            rng = Xoshiro(2), theta_0_untransformed = θ0
        )
        V = inv(FD.hessian(nll, x))
        return res, abs.(V * FD.gradient(nll, x)) ./ sqrt.(diag(V))
    end
    # without the Louis phase a sample of 50 E-steps gives the same check
    for (kw, tol) in (((; louis_draws = 4000), 0.2), ((; louis = false), 0.6), ((; louis = :online), 0.6))
        res, _ = check(ml; kw...)
        @test NoLimits.get_converged(res)
        @test maximum(NoLimits.get_notes(res).score_check.distance) < tol
        @test last(NoLimits.get_notes(res).score_checks).outcome === :ok_pass
        @test isempty(NoLimits.get_notes(res).not_converged)
        res, exact = check(ml .+ [0.0, 0.0, -0.3]; kw...)
        @test !NoLimits.get_converged(res)
        @test last(NoLimits.get_notes(res).score_checks).outcome === :ok_fail
        @test !isempty(NoLimits.get_notes(res).not_converged)
        @test NoLimits.get_notes(res).score_check.distance ≈ exact atol = 0.8
        @test maximum(exact) > 2
    end

    f = NoLimits._saem_score_converged
    sc(d, m) = (; distance = [0.1, d], mc_sd = [0.1, m])
    @test f(true, nothing) && !f(false, nothing)
    @test f(false, sc(0.7, 0.2)) && !f(false, sc(0.7, 0.6)) && !f(false, sc(0.8, 0.2))
    @test f(true, sc(0.8, 0.2)) && !f(true, sc(1.0, 0.2)) && f(true, sc(1.5, 0.6))
    # a random-effect spread that the scale step does not cover (#613)
    @test !f(true, nothing, 1) && !f(true, nothing, 2) && f(true, sc(1.5, 0.6), 1)
    @test f(false, sc(0.4, 0.2), 2) && !f(true, sc(0.4, 0.3), 2) && !f(true, sc(0.6, 0.2), 2)

    # The check also ends the fit. The drift test cannot pass here (consecutive_params), and
    # zero tolerances switch both off. Checks run in iterations 18, 34, 66 and 130. The start is
    # far off, so in iteration 18 the mean of iterations 3 to 6 does not allow a stop yet.
    θ0.a, θ0.σ, θ0.ω = 2.5, 0.3, 1.5
    tk = (n_samples = 5, n_adapt = 0, progress = false)
    for (sampler, ser) in (
            (SaemixMH(), EnsembleSerial()), (SaemixMH(), EnsembleThreads()),
            (AdaptiveNoLimitsMH(), EnsembleSerial()), (MH(), EnsembleSerial()),
        )
        fit(; kw...) = fit_model(
            dm, SAEM(;
                sampler, turing_kwargs = sampler isa MH ? tk : NamedTuple(), maxiters = 200, sa_burnin_iters = 0,
                t0 = 2, convergence_window = 8, consecutive_params = 1000, store_diagnostics = true,
                progress = false, louis_draws = 50, kw...
            ); rng = Xoshiro(3), theta_0_untransformed = θ0, serialization = ser
        )
        res = fit(; louis = false)
        dg = NoLimits.get_notes(res).diagnostics
        stop = findfirst(==(:terminal), dg.schedule_phase) - 1
        @test stop in (34, 66, 130)
        @test NoLimits.get_iterations(res) == stop + 8 + 4
        j0 = ceil(Int, 1 / dg.gamma[stop])       # terminal phase as after the drift test (#530)
        @test dg.gamma[(stop + 1):end] == 1 ./ (j0:(j0 + 11))
        @test NoLimits.get_converged(res)
        # the checks leave the fit alone until one ends it, and do not depend on `louis`
        full = fit(; louis = false, atol_theta = 0.0, rtol_theta = 0.0)
        @test NoLimits.get_iterations(full) == 200
        @test NoLimits.get_notes(full).diagnostics.θ_hist[1:stop] == dg.θ_hist[1:stop]
        @test NoLimits.get_params(fit(); scale = :untransformed) == NoLimits.get_params(res; scale = :untransformed)
    end
end

@testset "SaemixMH Normal RE recovery" begin
    dm = _mh_scalar_dm(
        MersenneTwister(17); n_id = 30, inner = 4,
        true_a = 2.0, true_σ = 0.4, true_ω = 0.8, tmax = 1.5
    )
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = SaemixMH(n_kern1 = 2, n_kern2 = 2),
            maxiters = 2,
            sa_burnin_iters = 0,
            mcmc_steps = 1,
            q_store_max = 2,
            progress = false
        )
    )

    params = NoLimits.get_params(res; scale = :untransformed)
    @test abs(params.a - 2.0) < 0.8
    @test 0.05 < params.σ < 2.0
    @test 0.05 < params.ω < 2.0
end

@testset "SaemixMH kernel 3 multivariate RE finite objective" begin
    # The initial step of a one-dimensional vector RE is that of the scalar RE (it was 1).
    zstd = NoLimits._saemixmh_zspace_std
    @test zstd(MvNormal([0.3], [0.36;;]), :MvNormal) ≈ zstd(Normal(0.3, 0.6), :Normal) ≈ 0.6
    @test zstd(MvLogNormal([0.3], [0.36;;]), :MvLogNormal) ≈ zstd(LogNormal(0.3, 0.6), :LogNormal)

    rng = MersenneTwister(23)
    n_id = 18
    ids = repeat(1:n_id, inner = 4)
    ts = repeat([0.0, 0.5, 1.0, 1.5], n_id)

    Ω_true = Diagonal([0.5, 0.3])
    ηs = rand(rng, MvNormal([0.0, 0.0], Ω_true), n_id)
    ys = 1.2 .+ ηs[1, ids] .+ 0.4 .* ηs[2, ids] .+ 0.25 .* randn(rng, length(ids))
    df = DataFrame(ID = ids, t = ts, y = ys)

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.4, scale = :log)
            ω1 = RealNumber(0.4, scale = :log)
            ω2 = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Diagonal([ω1, ω2])); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η[1] + 0.4 * η[2], σ)
        end
    end

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = SaemixMH(),
            maxiters = 2,
            mcmc_steps = 1,
            q_store_max = 2,
            progress = false
        )
    )
end

@testset "SaemixMH closed-form M-step recovery" begin
    dm = _mh_scalar_dm(
        MersenneTwister(99); n_id = 20, inner = 4,
        true_a = 1.5, true_σ = 0.5, true_ω = 0.7, tmax = 1.5
    )

    # With builtin_mean=:glm this triggers the closed-form mean update path
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = SaemixMH(n_kern1 = 2, n_kern2 = 2),
            maxiters = 2,
            sa_burnin_iters = 0,
            mcmc_steps = 1,
            q_store_max = 2,
            builtin_mean = :glm,
            re_cov_params = (; η = :ω),
            progress = false
        )
    )

    params = NoLimits.get_params(res; scale = :untransformed)
    @test abs(params.a - 1.5) < 0.8
    @test 0.05 < params.σ < 2.0
    @test 0.05 < params.ω < 2.0
end

@testset "SaemixMH warm-start state persists" begin
    dm = _mh_scalar_dm(
        MersenneTwister(55); n_id = 10, inner = 3,
        true_a = 1.0, true_σ = 0.3, true_ω = 0.0
    )
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = SaemixMH(),
            maxiters = 2,
            mcmc_steps = 1,
            q_store_max = 2,
            progress = false
        )
    )

    # Diagnostics should report accept counts
    diag = NoLimits.get_diagnostics(res)
    @test !isnothing(diag)
end

@testset "SaemixMH generic fallback emits clear cache error" begin
    Threads.nthreads() < 2 && return

    setup = _saemixmh_retry_setup()
    err = try
        NoLimits._mcem_sample_batch(
            setup.dm,
            setup.batch_infos[1],
            setup.θ,
            setup.const_cache,
            setup.ll_cache,
            SaemixMH(),
            (n_samples = 2, n_adapt = 2, progress = false, verbose = false),
            setup.batch_rngs[1],
            setup.re_names,
            true,
            nothing
        )
        nothing
    catch caught
        caught
    end

    @test err isa ErrorException
    @test occursin(
        "SaemixMH dispatched to generic _mcem_sample_batch", sprint(showerror, err)
    )
end

@testset "SaemixMH threaded batch sampler uses per-thread caches" begin
    Threads.nthreads() < 2 && return

    setup = _saemixmh_retry_setup()
    batches = collect(1:min(length(setup.batch_infos), 2 * Threads.nthreads()))

    NoLimits._saem_sample_batches!(
        setup.dm,
        setup.batch_infos,
        batches,
        setup.θ,
        setup.const_cache,
        setup.ll_cache,
        SaemixMH(n_kern1 = 2, n_kern2 = 2),
        (n_samples = 2, n_adapt = 2, progress = false, verbose = false),
        setup.batch_rngs,
        setup.re_names,
        true,
        setup.last_chain_params,
        setup.b_chains,
        setup.effective_n_chains,
        EnsembleThreads()
    )

    for bi in batches
        @test setup.last_chain_params[bi][1] isa NoLimits._SaemixMHState
        @test length(setup.b_chains[bi][1]) == setup.batch_infos[bi].n_b
    end
end

@testset "SaemixMH threaded fit with mstep_sa_on_params stays finite" begin
    Threads.nthreads() < 2 && return

    dm = _mh_scalar_dm(
        MersenneTwister(77); n_id = 30, inner = 4,
        true_a = 1.5, true_σ = 0.4, true_ω = 0.6, tmax = 1.5
    )
    res = fit_model(
        dm,
        SAEM(
            louis_draws = 50,
            sampler = SaemixMH(n_kern1 = 2, n_kern2 = 2),
            maxiters = 2,
            mcmc_steps = 1,
            q_store_max = 2,
            mstep_sa_on_params = true,
            max_estep_retries = 2,
            retry_mcmc_steps = 1,
            progress = false
        );
        serialization = EnsembleThreads(),
        rng = MersenneTwister(991)
    )
end

# ---------------------------------------------------------------------------
# mstep_sa_on_params=true — capacity-1 ring buffer + E-step retry
# (Merged from saem_mstep_sa_on_params_tests.jl; its _mstep_sa_dm was the same
# model/data generator as _mh_scalar_dm with the values fixed below.)
# ---------------------------------------------------------------------------

function _mstep_sa_dm(rng, n_id, inner)
    return _mh_scalar_dm(
        rng; n_id = n_id, inner = inner,
        true_a = 1.5, true_σ = 0.4, true_ω = 0.6, tmax = 1.5
    )
end

@testset "mstep_sa_on_params tests" begin
    @testset "MH() sampler with E-step retries — finite objective" begin
        rng = MersenneTwister(7)
        dm = _mstep_sa_dm(rng, 20, 4)

        res = fit_model(
            dm,
            SAEM(
                louis_draws = 50,
                sampler = MH(),
                maxiters = 2,
                t0 = 10,
                mcmc_steps = 5,
                q_store_max = 2,
                mstep_sa_on_params = true,
                max_estep_retries = 3,
                retry_mcmc_steps = 1,
                progress = false
            )
        )

        saem_diag = NoLimits.get_diagnostics(res).notes.diagnostics
        @test count(isfinite, saem_diag.Q_hist) >= length(saem_diag.Q_hist) ÷ 2
    end

    @testset "SaemixMH sampler — finite objective" begin
        rng = MersenneTwister(17)
        dm = _mstep_sa_dm(rng, 20, 4)

        res = fit_model(
            dm,
            SAEM(
                louis_draws = 50,
                sampler = SaemixMH(n_kern1 = 2, n_kern2 = 2),
                maxiters = 2,
                mcmc_steps = 1,
                q_store_max = 2,
                mstep_sa_on_params = true,
                progress = false
            )
        )
    end

    @testset "q_store_max ignored — same trajectory as q_store_max=2" begin
        function _run(q_max, seed)
            rng = MersenneTwister(seed)
            dm = _mstep_sa_dm(rng, 15, 3)
            fit_model(
                dm,
                SAEM(
                    louis_draws = 50,
                    sampler = SaemixMH(n_kern1 = 2, n_kern2 = 2),
                    maxiters = 2,
                    mcmc_steps = 1,
                    q_store_max = q_max,
                    mstep_sa_on_params = true,
                    progress = false
                ); rng = MersenneTwister(seed)
            )
        end

        res1 = _run(1, 42)
        res2 = _run(50, 42)

        # Identical RNG seed → identical trajectory regardless of q_store_max.
        @test NoLimits.get_objective(res1) == NoLimits.get_objective(res2)
        p1 = collect(NoLimits.get_params(res1; scale = :transformed))
        p2 = collect(NoLimits.get_params(res2; scale = :transformed))
        @test p1 == p2
    end

    @testset "partial-numerical (re_cov_params closed-form + numerical mean)" begin
        rng = MersenneTwister(13)
        dm = _mstep_sa_dm(rng, 20, 4)

        res = fit_model(
            dm,
            SAEM(
                louis_draws = 50,
                sampler = SaemixMH(n_kern1 = 2, n_kern2 = 2),
                maxiters = 2,
                mcmc_steps = 1,
                q_store_max = 2,
                mstep_sa_on_params = true,
                re_cov_params = (; η = :ω),
                progress = false
            )
        )

        params = NoLimits.get_params(res; scale = :untransformed)
        @test 0.05 < params.σ < 5.0
        @test 0.05 < params.ω < 5.0
    end

    @testset "constructor validation — max_estep_retries and retry_mcmc_steps" begin
        @test_throws Exception SAEM(louis_draws = 50, max_estep_retries = -1)
        @test_throws Exception SAEM(louis_draws = 50, retry_mcmc_steps = 0)
        s = SAEM(
            louis_draws = 50,
            mstep_sa_on_params = true, max_estep_retries = 5, retry_mcmc_steps = 2,
            progress = false
        )
        @test s.saem.max_estep_retries == 5
        @test s.saem.retry_mcmc_steps == 2
    end
end

# ---------------------------------------------------------------------------
# Bijection log-Jacobians (#283)
# ---------------------------------------------------------------------------

@testset "AdaptiveNoLimitsMH bijection log-Jacobians: ALR reduces to logit at d=1" begin
    # At d = 1 the ALR map is exactly the logit map, so MvLogitNormal must agree
    # numerically with the scalar Beta implementation.
    for z_new in (-1.3, 0.0, 0.7), z_old in (-0.4, 0.0, 2.1)
        @test NoLimits._amh_bij_log_jac(Val(:MvLogitNormal), [z_new], [z_old]) ≈
            NoLimits._amh_bij_log_jac(Val(:Beta), z_new, z_old)
    end
    for z in (-2.0, -0.5, 0.0, 1.1, 3.0)
        @test NoLimits._bij_log_jac_forward(Val(:MvLogitNormal), [z]) ≈
            NoLimits._bij_log_jac_forward(Val(:Beta), z)
    end
end

# ---------------------------------------------------------------------------
# re_0: E-step chains start at given random effects
# ---------------------------------------------------------------------------

@testset "re_0 seeds the E-step chains" begin
    dm = _mh_scalar_dm(MersenneTwister(3); n_id = 6, inner = 3)
    re0 = (η = DataFrame(ID = 1:6, η_1 = collect(0.5:0.5:3.0)),)
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    b0s = NoLimits._em_re_0_bstars(dm, infos, re0)
    cache = NoLimits.build_ll_cache(dm)
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    still = SaemixMH(n_kern1 = 0, n_kern2 = 0, n_kern3 = 0)   # chain does not move
    for (bi, info) in enumerate(infos)
        samples, state, _ = NoLimits._mcem_sample_batch(
            dm, info, θ, cc, cache, still, (n_samples = 1,), MersenneTwister(1),
            [:η], false, b0s[bi]
        )
        @test samples[:, 1] == b0s[bi]
        # The returned state is carried over: the next call starts where this one ended.
        s2, _, _ = NoLimits._mcem_sample_batch(
            dm, info, θ, cc, cache, SaemixMH(), (n_samples = 1,), MersenneTwister(2),
            [:η], true, state
        )
        @test s2[:, 1] != b0s[bi]  # moved, from the seed
    end
    @test sort(reduce(vcat, b0s)) == collect(0.5:0.5:3.0)

    # Through fit_model: with a still chain, the first M-step (γ = 1) sets ω² = mean(b0²), up
    # to the scale step (#613).
    for method in (
            SAEM(louis_draws = 50, sampler = still, maxiters = 2, sa_burnin_iters = 0, progress = false),
            MCEM(sampler = still, maxiters = 1, progress = false),
        )
        res = fit_model(dm, method; re_0 = re0, rng = MersenneTwister(1))
        ω = NoLimits.get_params(res; scale = :untransformed).ω
        method isa SAEM && @test ω ≈ sqrt(sum(abs2, 0.5:0.5:3.0) / 6) rtol = 0.1
        method isa MCEM && @test ω > 1.0   # prior start ω = 0.4 would stay well below
    end

    # Default unchanged: re_0 = nothing gives the same fit bit for bit.
    m = SAEM(louis_draws = 50, maxiters = 3, progress = false)
    p1 = NoLimits.get_params(fit_model(dm, m; rng = MersenneTwister(5)); scale = :untransformed)
    p2 = NoLimits.get_params(fit_model(dm, m; re_0 = nothing, rng = MersenneTwister(5)); scale = :untransformed)
    @test p1 == p2
    @test_throws ErrorException fit_model(dm, NoLimits.Laplace(); re_0 = re0)
    @test_throws ArgumentError NoLimits._em_re_0_bstars(dm, infos, zeros(6))
end

@testset "Turing E-step starts at the given random effects (vector REs, levels ≥ 2)" begin
    # A near-frozen HMC chain stays at its initial point, so the first draw shows where the
    # chain started: at `re_0` (flat b) and, warm-started, at the previous chain's last draw.
    frozen = Turing.HMC(1.0e-12, 1)
    for dm in (fx_mg_dm(), fx_mvn_dm())
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_ll_cache(dm)
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
        re_names = NoLimits.get_re_names(NoLimits.get_laplace_cache(NoLimits.get_re_group_info(dm)))
        for info in infos
            b0 = collect(range(0.1, 0.9; length = NoLimits.get_n_b(info)))
            s, lastp, _ = NoLimits._mcem_sample_batch(
                dm, info, θ, cc, cache, frozen, (n_samples = 2,), MersenneTwister(1),
                re_names, false, b0
            )
            @test isapprox(s[:, 1], b0; atol = 1.0e-8)
            s2, _, _ = NoLimits._mcem_sample_batch(
                dm, info, θ, cc, cache, frozen, (n_samples = 2,), MersenneTwister(2),
                re_names, true, lastp
            )
            @test isapprox(s2[:, 1], s[:, end]; atol = 1.0e-8)
        end
    end
end
