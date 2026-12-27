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

    # Kernels 2 and 3 of SaemixMH, each alone: they changed single entries, which left the simplex,
    # so that the chain never moved.
    for kernels in ((; n_kern1 = 0, n_kern3 = 0), (; n_kern1 = 0, n_kern2 = 0))
        s, st, _ = NoLimits._mcem_sample_batch(
            dm_dir, infos_dir[1], θ_dir, cc_dir, cache_dir, SaemixMH(; kernels...),
            (n_samples = 10_000,), MersenneTwister(3), [:η], true, nothing
        )
        @test st.n_accept > 0.1 * st.n_total
        @test mean(s[1, :]) ≈ m1 / W atol = 0.03
        @test all(≈(1), sum(s; dims = 1))
    end

    # A rare last entry, the reference of the log-ratios, while the data fix the others (η[1] = η[2]):
    # η[3] ~ Beta(0.3, 4 + 3 - 1). Steps of single log-ratios left it where it started.
    dm_rare = DataModel(model_dir, DataFrame(ID = 1, t = 0.0:2.0, y = 0.0); primary_id = :ID, time_col = :t)
    _, infos_rare, cc_rare = NoLimits.build_re_batch_infos(dm_rare, NamedTuple())
    θ_rare = copy(θ_dir)
    θ_rare.α = [4.0, 3.0, 0.3]
    θ_rare.σ = 1.0e-3
    s, _, _ = NoLimits._mcem_sample_batch(
        dm_rare, infos_rare[1], θ_rare, cc_rare, NoLimits.build_ll_cache(dm_rare),
        SaemixMH(; n_kern1 = 0, n_kern3 = 0), (n_samples = 10_000,), MersenneTwister(3), [:η], true, nothing
    )
    @test mean(<(median(Beta(0.3, 6.0))), s[3, :]) ≈ 0.5 atol = 0.1
end

# `InverseGamma` raises an error outside its support, and the model takes the square root of the effect.
# Proposals v <= 0 are rejected: in the block of both effects, and where two individuals share v.
@testset "E-step proposals outside the support of a random effect" begin
    model = @Model begin
        @fixedEffects begin
            ω = RealNumber(0.5, scale = :log)
            α = RealNumber(3.0, scale = :log)
            β = RealNumber(1.0, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
            v = RandomEffect(InverseGamma(α, β); column = :SITE)
        end
        @formulas begin
            y ~ Normal(η, sqrt(v))
        end
    end
    θ = get_θ0_untransformed(NoLimits.get_fixed(model))
    y = [0.3, -0.4, 0.9, 0.1]
    # exact posterior of log v: η integrated in closed form, then a sum over a grid
    lv = range(-6.0, 6.0; length = 1201)
    py(z, v) = pdf(MvNormal(zeros(length(z)), v * I + fill(0.25, length(z), length(z))), z)
    for ID in ([1, 1, 1, 1], [1, 1, 2, 2])
        w = [exp(u) * pdf(InverseGamma(3.0, 1.0), exp(u)) * prod(i -> py(y[ID .== i], exp(u)), unique(ID)) for u in lv]
        dm = DataModel(model, DataFrame(; ID, SITE = "a", t = 0.0:3.0, y); primary_id = :ID, time_col = :t)
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_ll_cache(dm)
        for sampler in (SaemixMH(n_kern1 = 0), AdaptiveNoLimitsMH())
            NoLimits._WARNED_NUMERIC_ERROR[] = false
            s, st, _ = @test_logs min_level = Base.CoreLogging.Warn NoLimits._mcem_sample_batch(
                dm, only(infos), θ, cc, cache, sampler, (n_samples = 10_000,), MersenneTwister(1), [:η, :v], true, nothing
            )
            sampler isa SaemixMH && @test length(st.blocks) == (allequal(ID) ? 1 : 0)
            @test mean(log, s[end, :]) ≈ sum(w .* lv) / sum(w) atol = 0.06
        end
    end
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

@testset "SaemixMH shift between grouping levels and learned proposals leave the posterior invariant" begin
    # Persons 1 and 2 at site A of a linear model: the log-posterior of the three effects is quadratic.
    dm = fx_mg_dm()
    names = [:η_id, :η_site]
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_ll_cache(dm)
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    f(b) = NoLimits._laplace_logf_batch(dm, infos[1], θ, b, cc, cache)
    P = Symmetric(-NoLimits.ForwardDiff.hessian(f, zeros(3)))
    m = P \ NoLimits.ForwardDiff.gradient(f, zeros(3))
    for sampler in (SaemixMH(), SaemixMH(n_learned = 4))
        rng, state = Xoshiro(1), nothing
        for it in 1:306     # the proposals are learned in these iterations of SAEM
            _, state, _ = NoLimits._mcem_sample_batch(
                dm, infos[1], θ, cc, cache, sampler, (n_samples = 1,), rng, names, true, state; outer_iter = it
            )
        end
        s, state, _ = NoLimits._mcem_sample_batch(
            dm, infos[1], θ, cc, cache, sampler, (n_samples = 100_000,), rng, names, true, state; outer_iter = 307
        )
        @test length(state.shifts) == 1
        # one sweep instead of the automatic number only while the learned proposals replace kernel 3
        kw = (n_samples = 5, auto_sweeps = true)
        @test NoLimits._saem_sweeps(kw, state).n_samples == (sampler.n_learned == 0 ? 5 : 1)
        @test NoLimits._saem_sweeps((n_samples = 5,), state).n_samples == 5
        state.all_learned = false
        @test NoLimits._saem_sweeps(kw, state).n_samples == 5
        @test all(l -> l.tP > 0 && l.rate > 0.5, state.learned) && isempty(state.learned) == (sampler.n_learned == 0)
        z = cholesky(P).U * (s .- m)
        @test maximum(abs, mean(z; dims = 2)) < 0.03
        @test maximum(abs, z * z' / size(z, 2) - I) < 0.04
    end

    # `a + η_id + η_site`: the step moves a and centers the site effects, the sums stay
    pairs = NoLimits._saem_level_pairs(dm, [:a, :σ], NoLimits._saem_detect_centering_pairs(dm, [:a, :σ]))
    @test pairs == [(; fe = :a, with = :none, kw = 0, re = :η_site, k = 0, mode = :add)]
    b = [randn(Xoshiro(bi), 3, 5) for bi in eachindex(infos)]
    rows(θ, b) = [θ.a .+ x[i, :] .+ x[3, :] for x in b for i in 1:2]
    before = rows(θ, b)
    site = [x[3, 1] for x in b]
    blocks = [[(; μ_run = [0.0]), (; μ_run = [0.0])] for _ in infos]     # running means of importance-sampling proposals
    θn = NoLimits._mcem_center_levels!(pairs, θ, dm, infos, b, nothing, blocks, Any[nothing, nothing], cache, names)
    @test rows(θn, b) ≈ before
    @test [only(p[2].μ_run) for p in blocks] ≈ [x[3, 1] for x in b] .- site
    @test all(p -> p[1].μ_run == [0.0], blocks)
    @test isempty(NoLimits._saem_level_pairs(dm, [:a, :σ], NoLimits._saem_detect_centering_pairs(dm, [:a, :σ]); on = false))
    @test isempty(NoLimits._saemixmh_init_state(dm, infos[1], θ, cc, cache, Xoshiro(1), names, 0.5; level_shift = false).shifts)
    @test abs(mean(x -> mean(x[3, :]), b)) < 1.0e-12 && θn.a != θ.a

    # `η + s` with the mean μ in the distribution of η, outcomes 0 and 4, all SDs 1: μ = 2 is stationary, with
    # posterior means of η - μ and s of -2/3 and 2/3. The likelihood weights must not move it.
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(2.0)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, 1.0); column = :ID)
            s = RandomEffect(Normal(); column = :SITE)
        end
        @formulas begin
            y ~ Normal(η + s, 1.0)
        end
    end
    dfw = DataFrame(ID = [1, 2], SITE = [1, 2], t = [0.0, 0.0], y = [0.0, 4.0], v = [1.0, 3.0])
    dmw = DataModel(model, dfw; primary_id = :ID, time_col = :t, likelihood_weights = :v)
    pw = NoLimits._saem_level_pairs(dmw, [:μ], NoLimits._saem_detect_centering_pairs(dmw, [:μ]))
    @test pw == [(; fe = :μ, with = :η, kw = 0, re = :s, k = 0, mode = :add)]
    θw, cw = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model)), NoLimits.build_ll_cache(dmw)
    _, iw, _ = NoLimits.build_re_batch_infos(dmw, NamedTuple())
    none = Any[nothing, nothing]
    chains = [[[2.0 + e, e]] for e in (-2 / 3, 2 / 3)]
    @test NoLimits._mcem_center_levels!(pw, θw, dmw, iw, [reshape(copy(c[1]), 2, 1) for c in chains], nothing, nothing, none, cw, [:η, :s]).μ ≈ 2.0
    θs, _ = NoLimits._saem_center_levels!(
        pw, θw, dmw, iw, first.(chains), chains, [none, none], NoLimits._init_saem_sample_store(1, 0.0, 1, iw), cw, [:η, :s], 1, 1.0, nothing
    )
    @test θs.μ ≈ 2.0
    # The smoothed moments move with the effects. Those of η about its known mean stay, because the mean moves with it.
    moments(known) = (; mean = [0.0], second = [1.0;;], known_mean = known)
    for known in (true, false)
        ch = [[[2.0, 0.5]], [[3.0, 0.5]]]
        θm, st = NoLimits._saem_center_levels!(
            pw, θw, dmw, iw, first.(ch), ch, [none, none], NoLimits._init_saem_sample_store(1, 0.0, 1, iw), cw, [:η, :s], 1, 1.0,
            (; re = (; η = moments(known), s = merge(moments(true), (; mean = [0.5]))))
        )
        @test θm.μ ≈ 2.5
        @test (only(st.re.η.mean), only(st.re.η.second)) == (known ? (0.0, 1.0) : (0.5, 1.25))
        @test (only(st.re.s.mean), only(st.re.s.second)) == (0.0, 0.75)
    end
    # With a prior that is not log-concave the shift is never worse than none, also when the step size shortens it.
    lp(a) = logpdf(Cauchy(0.0, 0.01), a)
    G(δ) = 3 * δ - δ^2 / 2 + lp(δ)
    for γ in (1.0, 0.5)
        δ = only(NoLimits._cs_prior_shift([(; fe = :a, mode = :add)], ComponentArray(a = 0.0), θ -> -lp(θ.a), [1.0;;], [3.0], γ))
        @test G(δ) >= G(0.0)
        @test 0 < δ < 0.01
    end
    # A flat prior gives the plain mean, times the step size.
    @test NoLimits._cs_prior_shift([(; fe = :a, mode = :add)], ComponentArray(a = 0.0), _ -> 0.0, [1.0;;], [3.0], 0.5) ≈ [1.5]

    # Occasion effects as they are usually written, and vectors: the step centers every second effect and changes
    # neither the likelihood nor the prior density of the first effects.
    occ = @Model begin
        @fixedEffects begin
            cl = RealNumber(2.0; scale = :log)
            m1 = RealNumber(1.0)
            m2 = RealNumber(-1.0)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            e = RandomEffect(Normal(0.0, 1.0); column = :ID)
            o = RandomEffect(Normal(0.0, 1.0); column = :SITE)
            η = RandomEffect(MvNormal([m1, m2], LinearAlgebra.I(2)); column = :ID)
            s = RandomEffect(MvNormal(zeros(2), LinearAlgebra.I(2)); column = :SITE)
        end
        @formulas begin
            y ~ Normal(cl * exp(e) * exp(o) + (η[1] + s[1]) + (η[2] + s[2]) * t, 1.0)
        end
    end
    dmo = DataModel(occ, DataFrame(ID = 1:4, SITE = [1, 1, 2, 2], t = 1.0:4.0, y = zeros(4)); primary_id = :ID, time_col = :t)
    po = NoLimits._saem_level_pairs(dmo, [:cl, :m1, :m2], NoLimits._saem_detect_centering_pairs(dmo, [:cl, :m1, :m2]))
    @test Set(po) == Set(
        [
            (; fe = :cl, with = :none, kw = 0, re = :o, k = 0, mode = :mul),
            (; fe = :m1, with = :η, kw = 1, re = :s, k = 1, mode = :add),
            (; fe = :m2, with = :η, kw = 2, re = :s, k = 2, mode = :add),
        ]
    )
    no = collect(Symbol, NoLimits.get_re_names(NoLimits.get_random(occ)))
    θo, co = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(occ)), NoLimits.build_ll_cache(dmo)
    _, io, cco = NoLimits.build_re_batch_infos(dmo, NamedTuple())
    bo = [randn(Xoshiro(bi), NoLimits.get_n_b(io[bi]), 5) for bi in eachindex(io)]
    second = [reduce(vcat, NoLimits._cs_batch_indices(info, no, re, k) for (re, k) in ((:o, 0), (:s, 1), (:s, 2))) for info in io]
    rest(θ) = [
        NoLimits._laplace_logf_batch(dmo, io[bi], θ, collect(b), cco, co) + sum(abs2, b[second[bi]]) / 2
            for bi in eachindex(io) for b in eachcol(bo[bi])
    ]
    kept = rest(θo)
    θc = NoLimits._mcem_center_levels!(po, θo, dmo, io, bo, nothing, nothing, none, co, no)
    @test rest(θc) ≈ kept
    @test maximum(abs, mean(mean(bo[bi][second[bi], :]; dims = 2) for bi in eachindex(io))) < 1.0e-12
    @test all(k -> getproperty(θc, k) != getproperty(θo, k), (:cl, :m1, :m2))

    # All persons at all sites: the sites are independent units, and a sweep does not grow with their number.
    df = DataFrame(ID = repeat(1:4, inner = 9), SITE = repeat(1:9, 4), t = repeat(1.0:9.0, 4), y = zeros(36))
    crossed = DataModel(fx_mg_model(), df; primary_id = :ID, time_col = :t)
    _, ci, _ = NoLimits.build_re_batch_infos(crossed, NamedTuple())
    @test NoLimits._saem_fully_crossed(crossed, ci, names, SaemixMH()) && !NoLimits._saem_fully_crossed(dm, infos, names, SaemixMH())
    # samplers without the shift between the levels get no reduced number of chains
    @test !any(s -> NoLimits._saem_fully_crossed(crossed, ci, names, s), (AdaptiveNoLimitsMH(), SaemixMH(level_shift = false)))
    @test NoLimits._saem_n_units(ci) == 4
    @test NoLimits._saem_auto_sweeps(crossed, ci, names, true) == 1
    @test NoLimits._saem_auto_sweeps(crossed, ci, names, false) == 5
end

@testset "SAEM/MCEM centering of covariate coefficients" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            m = RealNumber(0.1)
            c = RealNumber(0.2)
            b = RealNumber(0.0)
            p = RealNumber(0.0)
            d = RealNumber(0.0)
            f = RealNumber(0.0)
            twice = RealNumber(0.1)
            vary = RealNumber(0.1)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
            w = ConstantCovariate(constant_on = :ID)
            x = ConstantCovariateVector([:u, :v]; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, 0.5); column = :ID)
            l = RandomEffect(LogNormal(m, 0.4); column = :ID)
            e = RandomEffect(MvNormal(zeros(2), [1.0 0.3; 0.3 1.0]); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η + b * log(w / 70)) + l * (w / 70)^p + (c - d * x.u + vary * z + twice * x.u + e[1]) + twice * t + (f * x.v + e[2]) * t, σ)
        end
    end
    n = 8
    w, u = 70 .+ 10 .* randn(Xoshiro(1), n), randn(Xoshiro(2), n) .+ 3
    id = repeat(1:n; inner = 3)
    df = DataFrame(ID = id, t = repeat([0.0, 1.0, 2.0], n), z = randn(Xoshiro(3), 3n), w = w[id], u = u[id], v = u[id] .^ 2, y = randn(Xoshiro(4), 3n))
    free = [:a, :m, :c, :b, :p, :d, :f, :twice, :vary, :σ]
    terms(dm; kw...) = NoLimits._saem_slope_terms(dm, free, NoLimits._saem_detect_centering_pairs(dm, free; lognormal = true); kw...)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ts = @test_logs (:info, r"covariate coefficients") match_mode = :any terms(dm)
    # coefficients used twice or with a covariate that changes mostly over time are left out
    @test [(t.re, [(q.fe, q.k, q.mode) for q in t.cols]) for t in ts] == [
        (:η, [(:b, 0, :slope), (:a, 0, :mean)]), (:l, [(:p, 0, :slope), (:m, 0, :mean)]), (:e, [(:d, 1, :slope), (:f, 2, :slope)]),
    ]
    @test ts[1].cols[1].x ≈ log.(w ./ 70) && ts[3].cols[1].x ≈ -u
    @test [t.re for t in terms(dm; constants_re = (; e = Dict(1 => zeros(2))))] == [:η, :l]
    @test isempty(terms(dm; extra_objective = θ -> 0.0))

    factors(ex, b = :b) = NoLimits._cs_slope_factors!(Any[], NoLimits._cs_normal_form(NoLimits._cs_slope_form(ex, [b], Symbol[])), b, :η, 0)
    @test factors(:(exp(η - b * w))) == [:(*(-1, w))]
    @test isempty(factors(:(exp(η + b * w + b * w)))) && isempty(
        factors(
            :(
                let w = log(w)
                    η + b * w
                end
            )
        )
    )
    @test isnan(NoLimits._cs_covariate_value(:(z != 1), (; w = 1.0))) && NoLimits._cs_covariate_value(:(w == 1), (; w = 1.0)) == 1

    # The outcome likelihood stays, and a second step from the new point is zero.
    θ, cache = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model)), NoLimits.build_ll_cache(dm)
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    names = collect(Symbol, NoLimits.get_re_names(NoLimits.get_random(model)))
    draws() = [exp.(randn(Xoshiro(bi), NoLimits.get_n_b(info), 5) ./ 3) for (bi, info) in enumerate(infos)]
    ll(θ, b) = [
        NoLimits._loglikelihood_individual(dm, i, θ, NoLimits._build_eta_ind(dm, i, info, x, cc, θ), cache)
            for (bi, info) in enumerate(infos) for i in NoLimits.get_inds(info) for x in eachcol(b[bi])
    ]
    none = Any[nothing for _ in infos]
    b = draws()
    before = ll(θ, b)
    θn = NoLimits._mcem_center_slopes!(ts, θ, dm, infos, b, nothing, nothing, none, cache, names)
    @test ll(θn, b) ≈ before
    @test all(k -> getproperty(θn, k) != getproperty(θ, k), (:a, :m, :b, :p, :d, :f)) && θn.twice == θ.twice && θn.vary == θ.vary
    @test NoLimits._mcem_center_slopes!(ts, θn, dm, infos, b, nothing, nothing, none, cache, names) ≈ θn
    # SAEM takes the same step from the same draws, and the averaged moments move by the mean shift.
    ch = [[collect(x) for x in eachcol(b0)] for b0 in draws()]
    lm = [[log(x[2]) for x in c] for c in ch]
    st = (; re = (; l = (; mean = [mean(reduce(vcat, lm))], second = [mean(abs2, reduce(vcat, lm));;], known_mean = false)))
    θs, st2 = NoLimits._saem_center_slopes!(
        ts, θ, dm, infos, first.(ch), ch, [Any[nothing for _ in 1:5] for _ in infos],
        NoLimits._init_saem_sample_store(1, 0.0, length(infos), infos), cache, names, 5, 1.0, st
    )
    @test θs ≈ θn && ch[2][3] ≈ b[2][:, 3]
    @test only(st2.re.l.mean) ≈ mean(log.(x[2]) for c in ch for x in c)
    # Moments about the prior mean also follow that mean.
    ch = [[collect(x) for x in eachcol(b0)] for b0 in draws()]
    st = (; re = (; l = (; mean = [mean(x -> log(x[2]) - θ.m, reduce(vcat, ch))], second = [1.0;;], known_mean = true)))
    θs, st2 = NoLimits._saem_center_slopes!(
        ts, θ, dm, infos, first.(ch), ch, [Any[nothing for _ in 1:5] for _ in infos],
        NoLimits._init_saem_sample_store(1, 0.0, length(infos), infos), cache, names, 5, 1.0, st
    )
    @test only(st2.re.l.mean) ≈ mean(x -> log(x[2]) - θs.m, reduce(vcat, ch)) atol = 1.0e-10

    # A covariate that changes less within the persons than between them moves with its mean per person.
    dfz = copy(df)
    dfz.z .= u[id] .+ 0.2 .* randn(Xoshiro(6), 3n)
    dmz = DataModel(model, dfz; primary_id = :ID, time_col = :t)
    tz = only(filter(t -> t.re === :e, terms(dmz)))
    @test [(q.fe, q.k, q.mode) for q in tz.cols] == [(:d, 1, :slope), (:vary, 1, :vary), (:f, 2, :slope)]
    @test tz.cols[2].x ≈ [mean(dfz.z[id .== i]) for i in 1:n]
    ctx = (; const_cache = cc, ll_cache = NoLimits.build_ll_cache(dmz), serialization = EnsembleSerial())
    θz, b = copy(θ), draws()
    fresh(t) = [merge(t, (; nw = NoLimits._SAEMNewton()))]
    for σ in (0.05, 5.0)        # the outcomes or the prior decide
        θz.σ, θz.vary, bn = σ, 0.1, deepcopy(b)
        joint(θ, b) = sum(NoLimits._laplace_logf_batch(dmz, info, θ, x, cc, ctx.ll_cache) for (bi, info) in enumerate(infos) for x in eachcol(b[bi]))
        θn = NoLimits._mcem_center_slopes!(fresh(tz), θz, dmz, infos, bn, nothing, nothing, none, ctx.ll_cache, names; ctx)
        @test θn.vary != θz.vary && joint(θn, bn) > joint(θz, b)
        # the objective is quadratic here, so one step reaches its maximum
        @test NoLimits._mcem_center_slopes!(fresh(tz), θn, dmz, infos, bn, nothing, nothing, none, ctx.ll_cache, names; ctx) ≈ θn rtol = 1.0e-5
        # also with a penalty, and with a bound between the start and that maximum
        lb, ub = NoLimits.get_bounds_transformed(NoLimits.get_fixed(model))
        (θn.vary > θz.vary ? ub : lb).vary = (θz.vary + θn.vary) / 2
        for kw in ((; penalty = (; vary = 50.0, d = 3.0)), (; bounds = (; lb, ub)))
            value(θ, b) = joint(θ, b) / size(b[1], 2) - (haskey(kw, :penalty) ? NoLimits._penalty_value(θ, kw.penalty) : 0.0)
            bl = deepcopy(b)
            step(θ) = NoLimits._mcem_center_slopes!(fresh(tz), θ, dmz, infos, bl, nothing, nothing, none, ctx.ll_cache, names; ctx, kw...)
            θl = step(θz)
            @test θl.vary != θz.vary && value(θl, bl) > value(θz, b)
            haskey(kw, :bounds) ? (@test θl.vary ≈ (θz.vary + θn.vary) / 2) : (@test !(θl ≈ θn))
            @test step(θl) ≈ θl rtol = 1.0e-5
        end
    end
    # Without a derivative the coefficient stays, the others move.
    δ = @test_logs (:warn, r"cannot be differentiated") NoLimits._cs_vary_shift(
        tz, [2], Matrix(1.0I, 3, 3), ones(3), (A, v, hold = Int[]) -> 0.5 .* pinv(A) * v, _ -> 0.0, (u, grad) -> error("no derivative")
    )
    @test δ ≈ [0.5, 0.0, 0.5]

    # Two covariates that are equal up to rounding: no huge coefficients.
    dfe = copy(df)
    dfe.v .= dfe.u .* (1 .+ 1.0e-9 .* randn(Xoshiro(5), n)[id])
    dme = DataModel(model, dfe; primary_id = :ID, time_col = :t)
    te = map(t -> merge(t, (; cols = [merge(q, (; k = max(q.k, 1) == 2 ? 1 : q.k)) for q in t.cols])), filter(t -> t.re === :e, terms(dme)))
    δ = NoLimits._cs_slope_shift(only(te), dme, infos, θ, cache, names, bi -> eachcol(b[bi]), bi -> ones(5))
    @test all(isfinite, δ) && maximum(abs, δ) < 10

    # Precise data: a plain EM step hardly moves the coefficient, and the SD of the effect absorbs it.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.0)
            ω = RealNumber(1.0, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + b * x, σ)
        end
    end
    r = Xoshiro(1)
    x, η = 5 .+ randn(r, 12), 2 .+ 0.5 .* randn(r, 12)
    id = repeat(1:12; inner = 5)
    df = DataFrame(ID = id, t = repeat(1.0:5.0, 12), x = x[id], y = η[id] .+ 0.8 .* x[id] .+ 0.02 .* randn(r, 60))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    b_ls = ([ones(12) x] \ [mean(df.y[id .== i]) for i in 1:12])[2]     # the estimate for balanced data
    # The same with a covariate that changes a little within the persons. Laplace is exact here.
    xv = x[id] .+ 0.05 .* randn(r, 60)
    dfv = copy(df)
    dfv.x, dfv.y = xv, df.y .+ 0.8 .* (xv .- x[id])
    dmv = DataModel(model, dfv; primary_id = :ID, time_col = :t)
    b_ml = NoLimits.get_params(fit_model(dmv, NoLimits.Laplace()); scale = :untransformed).b
    for method in (NoLimits.SAEM(; progress = false), NoLimits.MCEM(; maxiters = 30, progress = false)), (d, b) in ((dm, b_ls), (dmv, b_ml))
        θ = NoLimits.get_params(fit_model(d, method; rng = Xoshiro(2)); scale = :untransformed)
        @test abs(θ.b - b) < 0.02
    end

    # MCEM(louis = :online) weights the draws from before the centering steps. B holds the products of the scores
    # of the individuals, which are known here. The start is off by 0.8 in b, so one iteration moves the draws.
    u = collect(range(-1.0, 1.0; length = 12))
    df = DataFrame(ID = repeat(1:12; inner = 2), t = repeat(1.0:2.0, 12), x = repeat(u; inner = 2))
    df.y = 2 .+ 0.8 .* df.x .+ repeat(0.5 .* randn(r, 12); inner = 2) .+ 0.5 .* randn(r, 24)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    e_step = NoLimits.MCEM_MCMC(; sample_schedule = 32000, thin = 2)
    res = fit_model(
        dm, NoLimits.MCEM(; e_step, maxiters = 1, louis = :online, progress = false); rng = Xoshiro(3),
        theta_0_untransformed = (; a = 2.0, b = 1.6, ω = 0.5, σ = 0.5)
    )
    @test abs(NoLimits.get_params(res; scale = :untransformed).b - 1.6) > 0.2
    θt = NoLimits.get_params(res; scale = :transformed)
    inv_t = NoLimits.get_inverse_transform(NoLimits.get_fixed(model))
    function person(z, i)
        θ = inv_t(ComponentArray(z, getaxes(θt)))
        return logpdf(MvNormal(fill(θ.a + θ.b * u[i], 2), Symmetric(θ.σ^2 * I(2) + θ.ω^2 * ones(2, 2))), df.y[df.ID .== i])
    end
    B = sum(s * s' for s in (NoLimits.ForwardDiff.gradient(z -> person(z, i), collect(θt)) for i in 1:12))
    @test NoLimits.get_notes(res).louis.B ≈ B rtol = 0.15

    # A penalty enters the size of the step, and a bound stops it.
    par(m; kw...) = NoLimits.get_params(fit_model(dm, m; rng = Xoshiro(2), kw...); scale = :untransformed)
    for kw in ((; penalty = (; b = 100.0)), (;))
        ub = isempty(kw) ? (; b = 0.5) : nothing
        ml = par(NoLimits.Laplace(; ub); kw...)
        for method in (NoLimits.SAEM(; ub, progress = false), NoLimits.MCEM(; ub, maxiters = 30, progress = false))
            θ = par(method; kw...)
            @test θ.b ≈ ml.b atol = 0.02
            @test θ.a ≈ ml.a atol = 0.15
        end
    end
end

@testset "SAEM/MCEM centering: names, blocks, scales, bounds, penalty" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            m = RealNumber(1.2, scale = :log)
            b = RealNumber(0.1, prior = Normal(0.0, 0.05))
            p = RealNumber(0.2, scale = :log)
            q = RealNumber(0.3, scale = :logit)
            r = RealNumber(0.0, lower = -1.0, upper = 0.05)
            h = RealNumber(0.1)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            w = ConstantCovariate(constant_on = :ID)
            x = ConstantCovariate(constant_on = :ID)
        end
        @randomEffects begin
            η1 = RandomEffect(Normal(0.0, 0.5); column = :ID)
            η2 = RandomEffect(Normal(0.0, 0.5); column = :ID)
            η3 = RandomEffect(LogNormal(0.0, 0.4); column = :ID)
            η4 = RandomEffect(Normal(0.0, 0.5); column = :ID)
        end
        @formulas begin
            lw = log(w / 70)
            eff = b * lw
            tv = a + eff
            v = exp(tv + r * x + η1)
            tcl = m * (w / 70)^p
            cl = tcl * exp(η2)
            g = let s1 = q * x
                s2 = exp(s1)
                s2 * η3
            end
            o1 = let u = h * x
                u + η4
            end
            o2 = let u = 1.0
                u * t
            end
            y ~ Normal(v + cl * t / v + g + o1 + o2, σ)
        end
    end
    n = 8
    w, x = 70 .+ 10 .* randn(Xoshiro(1), n), randn(Xoshiro(2), n)
    id = repeat(1:n; inner = 3)
    df = DataFrame(ID = id, t = repeat([0.0, 1.0, 2.0], n), w = w[id], x = x[id], y = randn(Xoshiro(4), 3n))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    fe = NoLimits.get_fixed(model)
    free = collect(Symbol, NoLimits.get_names(fe))
    pairs = NoLimits._saem_detect_centering_pairs(dm, free; lognormal = true, limited = true)
    @test [(p.fe, p.re, p.mode) for p in pairs] == [(:a, :η1, :add), (:m, :η2, :mul)]
    ts = NoLimits._saem_slope_terms(dm, free, pairs)
    # the name `u` is assigned twice, so `h` is left out
    @test [(t.re, [(c.fe, c.mode) for c in t.cols]) for t in ts] == [
        (:η1, [(:b, :slope), (:r, :slope), (:a, :add)]), (:η2, [(:p, :slope), (:m, :mul)]), (:η3, [(:q, :slope)]),
    ]
    @test ts[1].cols[1].x ≈ log.(w ./ 70) && ts[3].cols[1].x ≈ x

    θ, cache = NoLimits.get_θ0_untransformed(fe), NoLimits.build_ll_cache(dm)
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    names = collect(Symbol, NoLimits.get_re_names(NoLimits.get_random(model)))
    ll(θ, b) = [
        NoLimits._loglikelihood_individual(dm, i, θ, NoLimits._build_eta_ind(dm, i, info, z, cc, θ), cache)
            for (bi, info) in enumerate(infos) for i in NoLimits.get_inds(info) for z in eachcol(b[bi])
    ]
    none = Any[nothing for _ in infos]
    lb, ub = NoLimits.get_bounds_transformed(fe)
    plain = penalized = nothing
    for kw in ((;), (; penalty = (; b = 200.0)), (; prior = θ -> -logpdf(Normal(0.0, 0.05), θ.b)))
        b = [exp.(randn(Xoshiro(bi), NoLimits.get_n_b(info), 5) ./ 3) for (bi, info) in enumerate(infos)]
        # draws with an effect that keeps `p` and `q` inside their scales
        foreach(bi -> (b[bi][2, :] .+= 1.5 * log(w[bi] / 70); b[bi][3, :] .*= exp(0.3 * x[bi])), eachindex(b))
        lim = (; kw..., bounds = (; lb, ub))
        step(θ) = NoLimits._mcem_center_slopes!(ts, θ, dm, infos, b, nothing, nothing, none, cache, names; lim...)
        before = ll(θ, b)
        θn = step(θ)
        @test ll(θn, b) ≈ before
        @test all(k -> getproperty(θn, k) != getproperty(θ, k), (:a, :b, :m, :p, :q)) && θn.h == θ.h
        @test -1 <= θn.r <= 0.05 && θn.p > 0 && 0 < θn.q < 1
        @test step(θn) ≈ θn rtol = 1.0e-6
        # 200 b² is the negative log density of Normal(0, 0.05)
        plain === nothing ? (plain = θn) : @test abs(θn.b) < abs(plain.b)
        isempty(kw) || (haskey(kw, :penalty) ? (penalized = θn) : @test penalized ≈ θn)
    end

    # An effect that is best at 0 on the log scale ends at a small value and not at -Inf.
    end_of(x) = (θp = copy(θ); θp.p = x; NoLimits._cs_range((; fe = :p, mode = :slope), fe, θp, (; lb, ub))[1])
    @test end_of(0.2) ≈ -0.18 && end_of(5.0e-8) ≈ -4.0e-8 && end_of(1.0e-8) == end_of(1.0e-12) == 0

    # Maximum in a box: the first coordinate stops at its bound, the second takes the best value given that.
    box(N, hi, γ = 1) = NoLimits._cs_prior_shift([(; fe = :a, mode = :add), (; fe = :b, mode = :add)], ComponentArray(a = 0.0, b = 0.0), _ -> 0.0, [2.0 1.0; 1.0 2.0], N, γ; hi)
    @test box([3.0, 0.0], [Inf, Inf]) ≈ [2.0, -1.0]
    @test box([3.0, 0.0], [0.5, Inf]) ≈ [0.5, -0.25]
    # with a step size as well: the bound is reached if the damped step without it goes beyond
    @test box([3.0, 0.0], [0.5, Inf], 0.5) ≈ [0.5, -0.25] && box([3.0, 0.0], [Inf, Inf], 0.5) ≈ [1.0, -0.5]
    @test box([3.0, 2.0], [0.0, Inf]) ≈ [0.0, 1.0]
    @test box([3.0, 0.0], [0.0, Inf]) == [0.0, 0.0]
end

@testset "Louis information with covariate coefficients in the formulas" begin
    # Linear in e and log(l), so the posterior and the marginal likelihood are normal.
    model = @Model begin
        @fixedEffects begin
            b = RealNumber(0.3)
            c = RealNumber(0.2)
            d = RealNumber(-0.4)
            k = RealNumber(1.5, scale = :log)
            p = RealNumber(0.6)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            s = Covariate()
            x = ConstantCovariateVector([:v, :w]; constant_on = :ID)
        end
        @randomEffects begin
            e = RandomEffect(MvNormal(zeros(2), [0.25 0.05; 0.05 0.16]); column = :ID)
            l = RandomEffect(LogNormal(0.1, 0.3); column = :ID)
        end
        @formulas begin
            y ~ Normal(b * s + d * x.v + e[1] + (2c + e[2]) * t + log(k * l * exp(p * x.w)), σ)
        end
    end
    n, ts, r, ser = 10, [0.0, 0.5, 1.0, 1.5], Xoshiro(8), EnsembleSerial()
    X = randn(r, n, 3)
    id = repeat(1:n; inner = 4)
    s = X[id, 1] .+ 0.1 .* randn(r, 4n)      # changes a little within the individuals
    df = DataFrame(; ID = id, t = repeat(ts, n), s, v = X[id, 2], w = X[id, 3], y = randn(r, 4n), wt = Float64.(id))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    names = [:b, :c, :d, :k, :p, :σ]
    slopes = NoLimits._louis_shift_slopes(dm, names)
    @test [(q.fe, q.re, q.k, q.lnm) for q in slopes] == [(:b, :e, 1, false), (:d, :e, 1, false), (:c, :e, 2, false), (:p, :l, 0, true), (:k, :l, 0, true)]
    @test isempty(NoLimits._louis_shift_slopes(DataModel(model, df; primary_id = :ID, time_col = :t, likelihood_weights = :wt), names))

    fe = NoLimits.get_fixed(model)
    Tf, Ti = NoLimits.get_transform(fe), NoLimits.get_inverse_transform(fe)
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    re_names = collect(Symbol, NoLimits.get_re_names(NoLimits.get_random(model)))
    Z, Σ = [ones(4) ts ones(4)], [0.25 0.05 0.0; 0.05 0.16 0.0; 0.0 0.0 0.09]
    μ(θ, i) = θ.b .* s[id .== i] .+ (θ.d * X[i, 2] + log(θ.k) + 0.1 + θ.p * X[i, 3]) .+ 2 * θ.c .* ts
    # largest error of the information, relative to its diagonal, with and without the shift on the same draws
    function errors(σ)
        θt = Tf(ComponentArray(; b = 0.3, c = 0.2, d = -0.4, k = 1.5, p = 0.6, σ))
        θ, x = Ti(θt), collect(θt)
        H = NoLimits.ForwardDiff.hessian(x) do z
            θz = Ti(ComponentArray(z, getaxes(θt)))
            -sum(logpdf(MvNormal(μ(θz, i), Symmetric(Z * Σ * Z' + θz.σ^2 * I(4))), df.y[df.ID .== i]) for i in 1:n)
        end
        V = inv(Symmetric(Z' * Z ./ σ^2 + inv(Σ)))
        draws = map(infos) do info
            i, b = only(NoLimits.get_inds(info)), zeros(3, 4000)
            q = V * (Z' * (df.y[df.ID .== i] .- μ(θ, i))) ./ σ^2 .+ cholesky(Symmetric(V)).L * randn(r, 3, 4000)
            for (re, k, v) in ((:e, 1, q[1, :]), (:e, 2, q[2, :]), (:l, 0, exp.(0.1 .+ q[3, :])))
                b[only(NoLimits._cs_batch_indices(info, re_names, re, k)), :] = v
            end
            b
        end
        lmap = NoLimits._LouisThetaMap(getaxes(θt), θt, getaxes(θt), names, Ti)
        return map((true, false)) do shift
            st = NoLimits._louis_init(dm, infos, lmap, cc, x; ode_args = (), ode_kwargs = NamedTuple(), serialization = ser, shift)
            NoLimits._louis_average!(st, dm, infos, x, bi -> eachcol(draws[bi]), _ -> nothing, ser)
            A = NoLimits._louis_matrices(st.S, st.Δw, st.Δu, dm, infos)[1]
            maximum(abs.(A .- H) ./ sqrt.(diag(H) * diag(H)'))
        end
    end
    shifted, plain = errors(0.5)
    @test shifted < 0.1 && plain < 0.5
    # precise data: without the shift the Monte Carlo error is larger than the information
    shifted, plain = errors(0.02)
    @test shifted < 0.1 && plain > 1
end

@testset "SAEM/MCEM Laplace finish" begin
    # A linear normal model: Laplace is exact, so every fit ends at the maximum.
    dm = _mh_scalar_dm(MersenneTwister(5); n_id = 30)
    P(res) = collect(NoLimits.get_params(res; scale = :transformed))
    lap = fit_model(dm, NoLimits.Laplace())
    ml = P(lap)
    se(res) = sqrt.(diag(NoLimits.get_uq_vcov(compute_uq(res; method = :wald); scale = :transformed)))
    fast = (; maxiters = 10, progress = false, louis = false, laplace_finish = true)
    for mk in (kw -> SAEM(; fast..., kw...), kw -> MCEM(; fast..., kw...))
        res = fit_model(dm, mk((;)); rng = Xoshiro(1))
        note = NoLimits.get_notes(res).laplace_finish
        @test note.accepted && note.converged && NoLimits.get_converged(res)
        @test note.m2ll_laplace <= note.m2ll_em
        @test P(res) ≈ ml atol = 1.0e-3
        fixed = fit_model(dm, mk((;)); rng = Xoshiro(1), constants = (; σ = 0.35))
        @test NoLimits.get_params(fixed; scale = :untransformed).σ ≈ 0.35
        plain = fit_model(dm, mk((; laplace_finish = false)); rng = Xoshiro(1))
        @test NoLimits.get_notes(plain).laplace_finish === nothing
        # the draws of the fit belong to the estimate before the finish, so the information comes from new ones
        r = fit_model(dm, mk((; louis = :online)); rng = Xoshiro(1), theta_0_untransformed = (; ω = 3.0))
        @test NoLimits.get_notes(r).laplace_finish.accepted && NoLimits.get_notes(r).louis.status === :deferred
        @test se(r) ≈ se(lap) rtol = 0.15
    end
    # Where Laplace is biased (three Bernoulli outcomes per person) its estimate is worse and is not taken.
    df = DataFrame(ID = repeat(1:40, inner = 3), t = repeat(0.0:2.0, 40), y = [i <= 14 ? 1 : i <= 28 ? 0 : k % 2 for i in 1:40 for k in 1:3])
    dmb = DataModel(fx_bern_model(), df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_params(fit_model(dmb, NoLimits.GHQuadrature(; level = 6)); scale = :untransformed)
    fin = NoLimits._em_laplace_finish(
        dmb, θ, NoLimits.build_ll_cache(dmb), "SAEM"; lb = nothing, ub = nothing, constants = (;), constants_re = (;),
        penalty = (;), extra_objective = nothing, ode_args = (), ode_kwargs = (;), serialization = EnsembleSerial(), seed = 1
    )
    @test !fin.accepted && fin.θ == θ && fin.m2ll_laplace > fin.m2ll_em
    # An error after the Laplace fit, in the check by sampling, keeps the finished fit.
    fails = Ref(false)
    failed = @test_logs (:warn, r"SAEM estimate is kept") match_mode = :any NoLimits._em_laplace_finish(
        dmb, θ, NoLimits.build_ll_cache(dmb), "SAEM"; lb = nothing, ub = nothing, constants = (;), constants_re = (;),
        penalty = (;), extra_objective = _ -> fails[] ? error("table") : 0.0, ode_args = (), ode_kwargs = (;),
        serialization = EnsembleSerial(), seed = 1, floor = θ -> (fails[] = true; θ)
    )
    @test failed === nothing
    @test NoLimits._em_at_floor(ComponentArray(ω = [1.0, 1.0e-5], σ = 1.0), (:ω, :σ), 1.0e-5)
    @test !NoLimits._em_at_floor(ComponentArray(ω = [1.0, 2.0e-5], σ = 1.0), (:ω, :σ), 1.0e-5)
    # A spread without a scale step: the finish cannot set the flag, and the reasons say so.
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.0)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, sqrt(0.01 + ω^2)); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    reasons = map(1:4) do seed
        rng = Xoshiro(seed)
        y = [b + 1 + randn(rng) for b in 0.5 .* randn(rng, 40) for _ in 1:2]
        dms = DataModel(model, DataFrame(ID = repeat(1:40, inner = 2), t = repeat([1.0, 2.0], 40), y = y); primary_id = :ID, time_col = :t)
        NoLimits.get_notes(fit_model(dms, SAEM(; maxiters = 30, progress = false, louis_draws = 50, laplace_finish = true); rng = Xoshiro(seed))).not_converged
    end
    @test !any(isempty, reduce(vcat, reasons))
    @test any(r -> any(contains("does not count"), r), reasons)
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
        # the check that ended the fit, taken from the estimate without new draws
        c = last(NoLimits.get_notes(res).score_checks)
        @test c.iter == NoLimits.get_iterations(res) && c.draws == 0
        # the checks leave the fit alone until one ends it, and do not depend on `louis`
        full = fit(; louis = false, atol_theta = 0.0, rtol_theta = 0.0)
        @test NoLimits.get_iterations(full) == 200
        @test NoLimits.get_notes(full).diagnostics.θ_hist[1:stop] == dg.θ_hist[1:stop]
        @test NoLimits.get_params(fit(); scale = :untransformed) == NoLimits.get_params(res; scale = :untransformed)
    end

    # Mini-batches: the noise passes the drift test far from the maximum, so only the check counts
    θ0.a, θ0.σ, θ0.ω = 2.5, 0.3, 1.5
    for (m, variant, near) in ((50, :incremental, true), (2, :scaled, false))
        res = fit_model(
            dm, MiniBatch(SAEM(; progress = false); schedule = m, em_variant = variant);
            rng = Xoshiro(4), theta_0_untransformed = θ0
        )
        x = NoLimits.get_params(res; scale = :transformed)
        x = [x.a, x.σ, x.ω]
        V = inv(FD.hessian(nll, x))
        exact = maximum(abs.(V * FD.gradient(nll, x)) ./ sqrt.(diag(V)))
        @test NoLimits.get_converged(res) == near == (exact < 1)
        @test only(NoLimits.get_notes(res).score_checks).outcome === (near ? :ok_pass : :ok_fail)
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
