using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using Random
using SciMLBase
using ComponentArrays
using Optimization
using OptimizationOptimisers
using OptimizationOptimJL
using OptimizationBBO
using LinearAlgebra
using ForwardDiff
using Statistics

# One scalar-RE model shared by the option/sampler/constants testsets below
# (they assert fit-option behavior, not model structure). Structure-specific
# testsets (multivariate, ODE, Poisson, covariate-RE, multi-group) use the
# shared fx_* fixtures from fixtures.jl.
const _MCEM_MODEL = fx_tiny_re_model()

const _MCEM_DM2 = fx_tiny_re_dm()

const _MCEM_DM3 = DataModel(
    _MCEM_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B, :C, :C],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.0]
    );
    primary_id = :ID, time_col = :t
)

const _MCEM_DM4 = DataModel(
    _MCEM_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B, :C, :C, :D, :D],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.0, -0.05, 0.1]
    );
    primary_id = :ID, time_col = :t
)

# `fx_re_df`'s `y` is nearly noiseless, which leaves σ and ω at the edge of
# identifiability. A noisier panel on the same model gives the closed-form and numeric
# M-steps something to agree on.
const _MCEM_CF_DM = DataModel(
    fx_re_model(),
    let rng = Xoshiro(11), nid = 10, nobs = 4
        b = randn(rng, nid) .* 0.4
        ids = repeat(1:nid, inner = nobs)
        DataFrame(
            ID = ids,
            t = repeat(collect(0.0:(nobs - 1)), nid),
            y = 0.2 .+ b[ids] .+ randn(rng, nid * nobs) .* 0.3
        )
    end;
    primary_id = :ID, time_col = :t
)

# Structured random-effect mean `cl_mean + 0.75 * log(wt / 70)`: with the additive-offset
# parser every free parameter is closed-form eligible, so the numeric M-step is empty.
const _MCEM_OFFSET_MODEL = @Model begin
    @covariates begin
        t = Covariate()
        wt = ConstantCovariate(constant_on = :ID)
    end
    @fixedEffects begin
        cl_mean = RealNumber(0.0)
        omega_cl = RealNumber(0.3, scale = :log)
        sigma_y = RealNumber(0.3, scale = :log)
    end
    @randomEffects begin
        CL = RandomEffect(
            LogNormal(cl_mean + 0.75 * log(wt / 70.0), omega_cl); column = :ID
        )
    end
    @formulas begin
        y ~ Normal(CL * t, sigma_y)
    end
end

const _MCEM_OFFSET_DM = DataModel(
    _MCEM_OFFSET_MODEL,
    DataFrame(
        ID = repeat([:A, :B, :C, :D], inner = 2),
        t = repeat([1.0, 2.0], outer = 4),
        wt = repeat([60.0, 70.0, 80.0, 90.0], inner = 2),
        y = [0.9, 1.9, 1.1, 2.2, 1.0, 2.1, 1.2, 2.3]
    );
    primary_id = :ID, time_col = :t
)

@testset "MCEM default sampler" begin
    method = NoLimits.MCEM()
    @test method.e_step isa NoLimits.MCEM_MCMC
    @test method.e_step.sampler isa SaemixMH
    @test method.louis === :deferred   # #485 draws at θ̂, taken by compute_uq (#642)
    @test method.ebe.multistart_n == 50
    @test method.ebe.multistart_k == 1
    @test method.ebe.sampling == :lhs
    @test method.ebe_rescue.sampling == :lhs
end

@testset "MCEM windowed drift test triggers early stop" begin
    # Inf tolerances make every post-window-fill check pass, so the stop point is
    # deterministic: window fill (4) + consecutive (2) - 1 = iteration 5.
    res = fit_model(
        _MCEM_DM2,
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 30, convergence_window = 4, consecutive_params = 2,
            atol_theta = Inf, rtol_theta = Inf, atol_Q = Inf, rtol_Q = Inf,
            progress = false
        )
    )
    @test res.result.iterations == 5
    @test only(NoLimits.get_notes(res).score_checks).iter == 5   # the score check decides `converged`
    diag = res.result.notes.diagnostics
    @test isnan(diag.drift_θ[1])  # window not yet full
    @test isfinite(diag.drift_θ[end])
end

@testset "MCEM slow EM steps are not convergence" begin
    # An extra objective switches the centering of `a` off, and with precise data EM then hardly moves it.
    rng, n = Xoshiro(3), 6
    b, ids = 0.5 .* randn(rng, n), repeat(1:n, inner = 4)
    df = DataFrame(ID = ids, t = repeat(0.0:3.0, n), y = 3 .+ b[ids] .+ 0.02 .* randn(rng, 4n))
    dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"passed the stopping test at iteration \d+, but the score check") match_mode = :any fit_model(
        dm, NoLimits.MCEM(; progress = false); extra_objective = _ -> 0.0
    )
    @test abs(NoLimits.get_params(res; scale = :untransformed).a - mean(df.y)) > 1
    @test !NoLimits.get_converged(res)
    notes = NoLimits.get_notes(res)
    @test first(notes.score_checks).iter < 100 && !isempty(notes.not_converged)

    ok = fit_model(_MCEM_CF_DM, NoLimits.MCEM(; progress = false))
    @test NoLimits.get_converged(ok) && isempty(NoLimits.get_notes(ok).not_converged)
    @test maximum(NoLimits.get_notes(ok).score_check.distance) <= 0.75
end

@testset "MCEM no early stop before drift window fills" begin
    res = fit_model(
        _MCEM_DM2,
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 3, convergence_window = 4, consecutive_params = 1,
            atol_theta = Inf, rtol_theta = Inf, atol_Q = Inf, rtol_Q = Inf,
            progress = false
        )
    )
    @test !NoLimits.get_converged(res)
    @test res.result.iterations == 3
end

@testset "MCEM basic (random effects)" begin
    method = NoLimits.MCEM(;
        sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        maxiters = 2
    )
    res = fit_model(_MCEM_DM2, method)
    @test res isa FitResult
    @test NoLimits.get_converged(res) isa Bool

    # The default rng has a fixed seed, independent of the global RNG.
    θ(r) = collect(NoLimits.get_params(r; scale = :untransformed))
    r0 = fit_model(fx_re_dm(), method)  # ω makes the M-step depend on the draws
    Random.seed!(987)
    @test θ(fit_model(fx_re_dm(), method)) == θ(r0)
    @test θ(fit_model(fx_re_dm(), method; rng = Xoshiro(7))) != θ(r0)
end

# NOTE: testsets shared line-for-line with SAEM (serial-vs-threaded reproducibility,
# convergence stabilization, multiple RE groups, thread caches/RNGs, EBE rescue,
# constants_re) live as parameterized "SAEM/MCEM …" loops in estimation_saem_tests.jl.

@testset "MCEM basic with NUTS" begin
    res = fit_model(
        _MCEM_DM2,
        NoLimits.MCEM(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        )
    )
    @test res isa FitResult
end

@testset "MCEM constants_re" begin
    res = fit_model(
        _MCEM_DM3,
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        );
        constants_re = (; η = (; A = 0.0))
    )
    @test res isa FitResult

    # Individuals whose REs are all pinned still enter the closed-form σ update.
    let rng = Xoshiro(17), nid = 10, nobs = 4
        ids = repeat(1:nid, inner = nobs)
        b = 0.5 .* randn(rng, nid)
        noise = [i <= 3 ? 2.0 : 0.3 for i in ids]
        df = DataFrame(
            ID = ids, t = repeat(collect(0.0:(nobs - 1)), nid),
            y = 0.2 .+ b[ids] .+ noise .* randn(rng, nid * nobs)
        )
        dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
        fitσ(bs) = NoLimits.get_params(
            fit_model(
                dm, NoLimits.MCEM(; maxiters = 15, builtin_stats = bs, progress = false);
                constants_re = (; η = Dict(1 => 0.0, 2 => 0.0, 3 => 0.0)), rng = Xoshiro(5)
            ); scale = :untransformed
        ).σ
        @test abs(log(fitσ(:auto) / fitσ(:none))) < 0.15
    end
end

@testset "MCEM constants for fixed effects" begin
    res = fit_model(
        _MCEM_DM2,
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        );
        constants = (a = 0.2,)
    )
    @test res isa FitResult
end

@testset "MCEM RE distribution with constant covariates" begin
    res = fit_model(
        fx_recov_dm(),
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        )
    )
    @test res isa FitResult
end

@testset "MCEM threaded E-step" begin
    res = fit_model(
        _MCEM_DM4,
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        );
        serialization = EnsembleThreads()
    )
    @test res isa FitResult
end

@testset "MCEM MiniBatch" begin
    @test NoLimits.MCEM().update_schedule === :all
    # 4 batches. Every schedule must still yield a finite Q: batches skipped by the
    # E-step keep their previous draws (incremental) or get weight 0 (scaled).
    for variant in (:incremental, :scaled), (sched, ser) in (
                (2, EnsembleSerial()),
                (2, EnsembleThreads()),
                ((n, it, r) -> [1 + (it % n)], EnsembleSerial()),
            )
        res = fit_model(
            _MCEM_DM4,
            NoLimits.MiniBatch(
                NoLimits.MCEM(;
                    sampler = MH(),
                    turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
                    maxiters = 3
                ); schedule = sched, em_variant = variant
            );
            serialization = ser
        )
        @test res isa FitResult
        @test isfinite(NoLimits.get_objective(res))
        @test NoLimits.get_data_model(res) === _MCEM_DM4
        @test NoLimits.get_weights(NoLimits.get_data_model(res)) === nothing
    end
    # MCEM_IS switching out of its MCMC warm-up must refresh every batch, or the IS
    # Q-function would hit batches with no importance weights.
    for variant in (:incremental, :scaled)
        res_is = fit_model(
            _MCEM_DM4,
            NoLimits.MiniBatch(
                NoLimits.MCEM(;
                    e_step = NoLimits.MCEM_IS(; n_samples = 8, warm_start_mcmc_iters = 1),
                    maxiters = 3, progress = false
                ); schedule = 2, em_variant = variant
            )
        )
        @test isfinite(NoLimits.get_objective(res_is))
    end
    @test_throws ErrorException NoLimits.MiniBatch(NoLimits.MCEM(); schedule = :nope)
    # Full batch reproduces the unwrapped fit: the schedule only adds rng draws that the
    # per-batch sampler rngs (forked before the loop) never see.
    mk(m) = fit_model(
        _MCEM_DM4, m; serialization = EnsembleSerial(), rng = MersenneTwister(3)
    )
    base = NoLimits.MCEM(; maxiters = 3, progress = false)
    r0 = mk(base)
    for variant in (:incremental, :scaled)
        r1 = mk(NoLimits.MiniBatch(base; schedule = 4, em_variant = variant))
        @test NoLimits.get_params(r1; scale = :transformed) ≈
            NoLimits.get_params(r0; scale = :transformed) rtol = 1.0e-10
        @test NoLimits.get_objective(r1) ≈ NoLimits.get_objective(r0) rtol = 1.0e-10
    end
    # Incremental variant: duplicated callable indices are ignored (they used to sample a
    # batch twice, concurrently under threads); empty or out-of-range selections error.
    m_inc = NoLimits.MCEM(; maxiters = 4, progress = false)
    dup(n, it, r) = [mod1(it, n), mod1(it, n), mod1(it + 2, n), mod1(it + 2, n)]
    ded(n, it, r) = [mod1(it, n), mod1(it + 2, n)]
    fit_s(s, ser) = NoLimits.get_params(
        fit_model(_MCEM_DM4, NoLimits.MiniBatch(m_inc; schedule = s); serialization = ser, rng = MersenneTwister(5));
        scale = :transformed
    )
    p_ded = fit_s(ded, EnsembleSerial())
    @test fit_s(dup, EnsembleSerial()) == p_ded
    @test all(_ -> fit_s(dup, EnsembleThreads()) == p_ded, 1:3)
    @test_throws r"empty batch selection" fit_model(
        _MCEM_DM4, NoLimits.MiniBatch(m_inc; schedule = (n, it, r) -> Int[])
    )
    @test_throws r"outside the valid range 1:4" fit_model(
        _MCEM_DM4, NoLimits.MiniBatch(m_inc; schedule = (n, it, r) -> [n + 1])
    )
end

@testset "MCEM multivariate RE" begin
    res = fit_model(
        fx_mvnp_dm(),
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        )
    )
    @test res isa FitResult
end

@testset "MCEM multivariate RE with NUTS" begin
    res = fit_model(
        fx_mvnp_dm(),
        NoLimits.MCEM(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        )
    )
    @test res isa FitResult
end

@testset "MCEM optimizer Adam (OptimizationOptimisers)" begin
    method = NoLimits.MCEM(
        optimizer = OptimizationOptimisers.Adam(0.05),
        optim_kwargs = (; maxiters = 2),
        sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        maxiters = 2
    )
    res = fit_model(_MCEM_DM2, method)
    @test res isa FitResult
end

@testset "MCEM optimizer BlackBoxOptim (OptimizationBBO)" begin
    lb, ub = default_bounds_from_start(_MCEM_DM2; margin = 1.0)
    method = NoLimits.MCEM(
        optimizer = OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(),
        optim_kwargs = (; iterations = 3),
        sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        maxiters = 2,
        lb = lb, ub = ub
    )
    res = fit_model(_MCEM_DM2, method)
    @test res isa FitResult
end

# #311: `ω` appears only in the RE distribution, so it is solved in the Q2-only M-step,
# which passed `nothing, nothing` where the user bounds belong and let ω run to its
# unconstrained MLE (natural ~0.29, far below exp(2)).
@testset "MCEM user bounds reach the Q2-only M-step" begin
    # `builtin_stats = :none` keeps ω on the numeric Q2 leg. The method-level lb/ub are
    # transformed-scale bounds for the optimizer, so they do not constrain a closed-form
    # update (which is clamped to the fixed effect's own declared natural-scale bounds).
    method = NoLimits.MCEM(
        sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        maxiters = 2, optim_kwargs = (; maxiters = 5),
        lb = ComponentArray(a = -10.0, σ = -10.0, ω = 2.0),
        ub = ComponentArray(a = 10.0, σ = 10.0, ω = 3.0),
        builtin_stats = :none
    )
    res = fit_model(fx_re_dm(), method)
    @test NoLimits.get_params(res; scale = :untransformed).ω >= exp(2.0) - 1.0e-6
    # the fit stores the box it searched, as the other methods do (#507)
    fb = NoLimits.get_fit_kwargs(res).fit_bounds
    @test (fb.lb.ω, fb.ub.ω, fb.lb.a, fb.ub.a) == (2.0, 3.0, -10.0, 10.0)

    # lb/ub are reported as ignored only where the closed form runs; the IS E-step turns it
    # off, so there every parameter is numeric and keeps lb/ub
    function fit_cf_warnings(m)
        logs, r = Test.collect_test_logs(() -> fit_model(fx_re_dm(), m))
        n = count(l -> l.level == Base.CoreLogging.Warn && occursin("closed-form M-step", string(l.message)), logs)
        return n, NoLimits.get_fit_kwargs(r).fit_bounds
    end
    bnd = (; lb = (; σ = -10.0), ub = (; σ = 10.0))
    n_mh, fb_mh = fit_cf_warnings(
        NoLimits.MCEM(; sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false), maxiters = 1, progress = false, bnd...)
    )
    n_is, fb_is = fit_cf_warnings(
        NoLimits.MCEM(; e_step = NoLimits.MCEM_IS(; n_samples = 4), maxiters = 1, progress = false, bnd...)
    )
    @test (n_mh, n_is) == (1, 0)
    @test fb_mh.ub.σ == Inf && fb_is.ub.σ == 10.0
end

@testset "MCEM with ODE model" begin
    res = fit_model(
        fx_ode_dm(),
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        )
    )
    @test res isa FitResult
end

@testset "MCEM non-normal Poisson outcome" begin
    res = fit_model(
        fx_pois_dm(),
        NoLimits.MCEM(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        )
    )
    @test res isa FitResult
    @test NoLimits.get_converged(res) isa Bool
end

# One scalar-RE model/DataModel shared by all IS-variant testsets below (they
# assert e-step option behavior and diagnostics, not model structure). The
# multi-RE testset uses fx_mg_dm(); the LogNormal-RE bijection testset keeps a
# bespoke model.
const _MIS_MODEL = fx_tiny_re_model()

const _MIS_DM = DataModel(
    _MIS_MODEL,
    DataFrame(
        ID = ["A", "A", "B", "B"],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.05]
    );
    primary_id = :ID, time_col = :t
)

@testset "MCEM_IS struct and MCEM_MCMC struct" begin
    es_mcmc = NoLimits.MCEM_MCMC()
    @test es_mcmc.sampler isa SaemixMH
    @test es_mcmc.warm_start == true
    @test es_mcmc.sample_schedule == 100

    es_is = NoLimits.MCEM_IS(n_samples = 2, proposal = :prior)
    @test es_is.n_samples == 2
    @test es_is.proposal === :prior
    @test es_is.adapt == true
    @test es_is.warm_start_mcmc_iters == 0
    @test es_is.mcmc_warmup === nothing

    es_is2 = NoLimits.MCEM_IS(
        n_samples = 2, proposal = :gaussian, warm_start_mcmc_iters = 3
    )
    @test es_is2.warm_start_mcmc_iters == 3
    @test es_is2.mcmc_warmup isa NoLimits.MCEM_MCMC

    # MCEM with IS e_step
    method = NoLimits.MCEM(e_step = NoLimits.MCEM_IS(n_samples = 2))
    @test method.e_step isa NoLimits.MCEM_IS
    @test method.e_step.n_samples == 2

    # Backward compat: MCEM() still creates MCEM_MCMC
    method2 = NoLimits.MCEM()
    @test method2.e_step isa NoLimits.MCEM_MCMC

    # wrongly typed E-step options fail at construction, naming the option
    @test_throws ArgumentError NoLimits.MCEM(e_step = SaemixMH())
    @test_throws ArgumentError NoLimits.MCEM_IS(warm_start_mcmc_iters = 1, mcmc_warmup = SaemixMH())
    @test_throws ErrorException NoLimits.MCEM(sample_schedule = 25.0)
    @test_throws ErrorException NoLimits.MCEM(sample_schedule = [8.0, 12.0])
    @test_throws ErrorException NoLimits._mcem_schedule(it -> 7.5, 1)
    @test NoLimits._mcem_schedule(it -> 7, 1) == 7
    @test NoLimits.MCEM(sample_schedule = it -> 10).e_step isa NoLimits.MCEM_MCMC
    @test NoLimits.MCEM(sample_schedule = [8, 12]).e_step.sample_schedule == [8, 12]
end

@testset "IS prior proposal — basic fit" begin
    res = fit_model(
        _MIS_DM,
        NoLimits.MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 2, proposal = :prior, adapt = false),
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    @test res isa NoLimits.FitResult
    @test NoLimits.get_converged(res) isa Bool
    params = NoLimits.get_params(res; scale = :untransformed)
    @test all(isfinite, collect(params))
end

@testset "IS gaussian proposal — blocks updated" begin
    res = fit_model(
        _MIS_DM,
        NoLimits.MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 2, proposal = :gaussian, adapt = true),
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    @test res isa NoLimits.FitResult
    diag = res.result.notes.diagnostics
    # ESS recorded for IS iterations (not NaN from iter 1 once gaussian proposal is used)
    @test length(diag.ess_hist) == length(diag.Q_hist)
    # After at least 2 iterations the gaussian proposal should have n_samples > 0
    # (all ess values should be finite for the IS phase)
    @test all(isfinite, diag.ess_hist)
end

@testset "IS user-provided proposal function" begin
    # User proposal: sample from N(0, 2) for all entries, return correct shapes
    function my_proposal_is_test(θ, batch_info, re_dists, rng, n_samples)
        nb = batch_info.n_b
        samples = randn(rng, nb, n_samples) .* 2.0
        # log q = sum of Normal(0, 2) logpdfs
        log_qs = vec(sum(logpdf.(Normal(0.0, 2.0), samples); dims = 1))
        return samples, log_qs
    end

    res = fit_model(
        _MIS_DM,
        NoLimits.MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 2, proposal = my_proposal_is_test),
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    @test res isa NoLimits.FitResult
    @test NoLimits.get_converged(res) isa Bool
    params = NoLimits.get_params(res; scale = :untransformed)
    @test all(isfinite, collect(params))
end

@testset "IS warm_start_mcmc_iters — MCMC then IS" begin
    es = NoLimits.MCEM_IS(
        n_samples = 2,
        proposal = :gaussian,
        adapt = true,
        warm_start_mcmc_iters = 2,
        mcmc_warmup = NoLimits.MCEM_MCMC(
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            sample_schedule = 10
        )
    )
    res = fit_model(
        _MIS_DM,
        NoLimits.MCEM(
            e_step = es,
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    @test res isa NoLimits.FitResult
    diag = res.result.notes.diagnostics
    # First 2 iterations are MCMC (ess = NaN), rest are IS (ess finite)
    @test isnan(diag.ess_hist[1])
    @test isnan(diag.ess_hist[2])
    @test all(isfinite, diag.ess_hist[3:end])
end

@testset "IS weights are finite and normalized" begin
    res = fit_model(
        _MIS_DM,
        NoLimits.MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 2, proposal = :prior),
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    diag = res.result.notes.diagnostics
    # ESS must be in [1, n_samples] for IS iters
    for ess in diag.ess_hist
        if isfinite(ess)
            @test ess >= 1.0
            @test ess <= 50.0 + 1.0e-6   # small tolerance for float arithmetic
        end
    end
end

@testset "IS ESS tracked in diagnostics" begin
    res = fit_model(
        _MIS_DM,
        NoLimits.MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 2, proposal = :prior),
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    diag = res.result.notes.diagnostics
    @test length(diag.ess_hist) == length(diag.Q_hist)
    @test all(isfinite, diag.ess_hist)  # pure IS: all finite

    # Person D lies 6 prior SDs out, where no prior draw falls: one draw carries its weight, which
    # the mean over the persons hides.
    df = DataFrame(ID = repeat(["A", "B", "C", "D"], inner = 2), t = repeat([0.0, 1.0], 4), y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.0, 6.0, 6.1])
    dm = DataModel(_MIS_MODEL, df; primary_id = :ID, time_col = :t)
    fit(proposal) = Test.collect_test_logs() do
        fit_model(
            dm, NoLimits.MCEM(e_step = NoLimits.MCEM_IS(; n_samples = 200, proposal, ramp = false), maxiters = 2, progress = false);
            constants = (; σ = 0.5), rng = Xoshiro(1), store_eb_modes = false
        )
    end
    collapsed(logs) = [l.message for l in logs if occursin("carry the whole weight", string(l.message))]
    logs, r = fit(:prior)
    @test NoLimits.get_notes(r).diagnostics.ess_hist[end] > 20
    @test occursin("of 1 batch(es)", only(collapsed(logs))) && occursin("ID: D)", only(collapsed(logs)))
    @test isempty(collapsed(fit(:laplace)[1]))
end

@testset "IS with multi-RE model" begin
    res = fit_model(
        fx_mg_dm(),
        NoLimits.MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 2, proposal = :prior),
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    @test res isa NoLimits.FitResult
    @test NoLimits.get_converged(res) isa Bool
    params = NoLimits.get_params(res; scale = :untransformed)
    @test all(isfinite, collect(params))
end

@testset "IS LogNormal RE — bijection applied" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(1.0, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(LogNormal(0.0, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(a * η, σ)
        end
    end

    df = DataFrame(
        ID = ["A", "A", "B", "B"],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.1, 0.9, 1.3, 1.2]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res = fit_model(
        dm,
        NoLimits.MCEM(
            e_step = NoLimits.MCEM_IS(n_samples = 2, proposal = :gaussian, adapt = true),
            maxiters = 2,
            consecutive_params = 1,
            progress = false
        )
    )
    @test res isa NoLimits.FitResult
    diag = res.result.notes.diagnostics
    @test all(isfinite, diag.ess_hist)
    params = NoLimits.get_params(res; scale = :untransformed)
    @test all(isfinite, collect(params))

    # One-dimensional vector REs: a 1-D MvLogNormal (non-scalar, so the vector bijection
    # applies) and an MvLogitNormal on the 2-simplex (1-D proposal space).
    model_mv1 = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            σ = RealNumber(0.3, scale = :log)
        end
        @randomEffects begin
            η_ln = RandomEffect(MvLogNormal([0.0], fill(0.25, 1, 1)); column = :ID)
            η_lt = RandomEffect(MvLogitNormal([0.0], fill(0.5, 1, 1)); column = :ID)
        end
        @formulas begin
            y ~ Normal(η_ln[1] + η_lt[1], σ)
        end
    end
    dm1 = DataModel(model_mv1, df; primary_id = :ID, time_col = :t)
    _, infos1, _ = NoLimits.build_re_batch_infos(dm1, NamedTuple())
    cache1 = NoLimits.build_ll_cache(dm1)
    θ1 = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm1)))
    re_names1 = NoLimits.get_re_names(NoLimits.get_laplace_cache(NoLimits.get_re_group_info(dm1)))
    re_types1 = NoLimits.get_re_types(NoLimits.get_random(NoLimits.get_model(dm1)))
    info1 = infos1[1]
    blocks1 = NoLimits._is_init_proposal_blocks(dm1, info1, θ1, cache1, re_names1, re_types1)
    i_ln = findfirst(==(:η_ln), re_names1)
    i_lt = findfirst(==(:η_lt), re_names1)
    @test size(blocks1[i_lt].C_chol_L) == (1, 1)
    @test length(blocks1[i_lt].μ_run) == 1
    blocks1[i_ln].μ_run .= log(2.0)
    blocks1[i_ln].C .= 1.0e-4
    blocks1[i_ln].C_chol_L .= 1.0e-2
    samples1, log_qs1 = NoLimits._is_gaussian_sample_batch(
        dm1, info1, MersenneTwister(1), 400, re_names1, re_types1, blocks1
    )
    r_ln = NoLimits.get_ranges(NoLimits.get_re_info(info1)[i_ln])[1]
    r_lt = NoLimits.get_ranges(NoLimits.get_re_info(info1)[i_lt])[1]
    @test isapprox(sum(samples1[first(r_ln), :]) / 400, 2.0; atol = 0.05)   # exp(z), not z
    @test all(s -> isapprox(sum(s), 1.0; atol = 1.0e-12), eachcol(samples1[r_lt, :]))
    @test all(isfinite, log_qs1)
    NoLimits._is_update_blocks!(blocks1, samples1, info1, re_names1, re_types1, 0, 1.0e-6)
    @test blocks1[i_lt].n_samples > 0
end

@testset "IS backward compat — MCEM() legacy kwargs still work" begin
    # Old API: sampler= and turing_kwargs= at the top level
    method = NoLimits.MCEM(
        sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        maxiters = 2,
        consecutive_params = 1,
        progress = false
    )
    @test method.e_step isa NoLimits.MCEM_MCMC
    @test method.e_step.sampler isa MH

    res = fit_model(_MIS_DM, method)
    @test res isa NoLimits.FitResult
    @test NoLimits.get_converged(res) isa Bool
end

@testset "MCEM dev_api Q primitives (partition + M-step Q value/gradient)" begin
    dm = fx_re_dm()   # a, σ obs-side (q1); ω only in RE dist (q2)
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θ = NoLimits.get_θ0_untransformed(fe)

    part = NoLimits.mcem_q_partition(dm)
    @test part.q1 == [:a, :σ]
    @test part.q2 == [:ω]
    partc = NoLimits.mcem_q_partition(dm; constants = (; σ = 0.3))
    @test partc.q1 == [:a]
    @test partc.q2 == [:ω]

    # FIXED weighted draws (importance; deterministic under a seeded rng)
    draws = NoLimits.sample_random_effect_draws(
        dm, θ; method = :importance, n_samples = 64,
        serialization = NoLimits.EnsembleSerial(), rng = MersenneTwister(20240824)
    )
    nb = length(draws)
    @test nb > 1

    for prt in (:q1, :q2), scl in (:transformed, :untransformed)
        Q, g = NoLimits.mcem_q_objective_and_gradient(
            dm, θ, draws; part = prt, scale = scl,
            serialization = NoLimits.EnsembleSerial()
        )
        Qsum = 0.0
        gsum = zeros(length(g))
        for bi in 1:nb
            Qb, gb = NoLimits.mcem_q_objective_and_gradient(
                dm, θ, draws, bi; part = prt, scale = scl,
                serialization = NoLimits.EnsembleSerial()
            )
            Qsum += Qb
            gsum .+= collect(gb)
        end
        @test isapprox(Q, Qsum; atol = 1.0e-10, rtol = 0)
        @test isapprox(collect(g), gsum; atol = 1.0e-10, rtol = 0)
    end

    # Value is bit-identical to the fit kernel `_mcem_Q` at the same arguments.
    _, bis, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; serialization = NoLimits.EnsembleSerial(), force_saveat = true)
    sbb = [NoLimits.get_draws(d) for d in draws]
    wbb = map(draws) do d
        lw = NoLimits.get_log_weights(d)
        w = exp.(lw .- maximum(lw))
        return w ./ sum(w)
    end
    Qref = NoLimits._mcem_Q(dm, bis, θ, cc, llc, sbb, wbb; serialization = NoLimits.EnsembleSerial())
    Qu, _ = NoLimits.mcem_q_objective_and_gradient(
        dm, θ, draws; part = :q1, scale = :untransformed,
        serialization = NoLimits.EnsembleSerial()
    )
    @test Qu == Qref
    Q2ref = NoLimits._mcem_Q2(dm, bis, θ, cc, llc, sbb, wbb; serialization = NoLimits.EnsembleSerial())
    Q2u, _ = NoLimits.mcem_q_objective_and_gradient(
        dm, θ, draws; part = :q2, scale = :untransformed,
        serialization = NoLimits.EnsembleSerial()
    )
    @test Q2u == Q2ref
    # A weighted batch without draws (no positive definite curvature at its mode) made every call throw.
    empty1 = [NoLimits.RandomEffectPosteriorSample(zeros(1, 0), Float64[], 0.0, :importance); draws[2:end]]
    for prt in (:q1, :q2)
        for idx in ((), (1,))
            Qe, ge = NoLimits.mcem_q_objective_and_gradient(dm, θ, empty1, idx...; part = prt)
            @test Qe == -Inf && all(iszero, ge)
        end
        @test NoLimits.mcem_q_objective_and_gradient(dm, θ, empty1, 2; part = prt) ==
            NoLimits.mcem_q_objective_and_gradient(dm, θ, draws, 2; part = prt)
    end
    # A zero-weight draw (e.g. outside the RE support) drops out of Q instead of making it Inf.
    sbb0 = [hcat(s, fill(NaN, size(s, 1))) for s in sbb]
    wbb0 = [vcat(w, 0.0) for w in wbb]
    for ser in (NoLimits.EnsembleSerial(), NoLimits.EnsembleThreads())
        @test NoLimits._mcem_Q(dm, bis, θ, cc, llc, sbb0, wbb0; serialization = ser) ≈ Qref
    end

    # Where Q is undefined (zero density: σ = 0 for the outcome, ω = 0 for the RE prior)
    # it is -Inf, not the +Inf sentinel of the minimizing fit, with a zero gradient.
    for (prt, nm) in ((:q1, :σ), (:q2, :ω)), ser in (NoLimits.EnsembleSerial(), NoLimits.EnsembleThreads())
        θbad = copy(θ)
        setproperty!(θbad, nm, 0.0)
        Qb, gb = NoLimits.mcem_q_objective_and_gradient(
            dm, θbad, draws; part = prt, scale = :untransformed, serialization = ser
        )
        @test Qb == -Inf
        @test all(iszero, gb)
        @test NoLimits.mcem_q_objective_and_gradient(
            dm, θbad, draws, 1; part = prt, scale = :untransformed
        )[1] == -Inf
    end

    # free_names subset freezes the complement; gradient is on the free axes.
    _, gsub = NoLimits.mcem_q_objective_and_gradient(dm, θ, draws; part = :q1, free_names = [:a])
    @test length(gsub) == 1
    @test_throws ArgumentError NoLimits.mcem_q_objective_and_gradient(dm, θ, draws, nb + 1; part = :q1)
    @test_throws ErrorException NoLimits.mcem_q_objective_and_gradient(dm, θ, draws; part = :bogus)
end

@testset "MCEM dev_api mcem_e_step (state-threaded E-step)" begin
    dm = fx_re_dm()
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θ0 = NoLimits.get_θ0_untransformed(fe)
    method = NoLimits.MCEM(; maxiters = 20, progress = false)

    # Determinism: same fresh seed -> bit-identical draws.
    d_a, s_a = NoLimits.mcem_e_step(dm, θ0, method, nothing; rng = MersenneTwister(11))
    d_b, s_b = NoLimits.mcem_e_step(dm, θ0, method, nothing; rng = MersenneTwister(11))
    nb = length(d_a)
    @test nb > 1
    @test all(NoLimits.get_draws(d_a[bi]) == NoLimits.get_draws(d_b[bi]) for bi in 1:nb)
    @test all(NoLimits.get_draws(d_a[bi]) isa AbstractMatrix for bi in 1:nb)
    @test s_a.iter == 2

    # State threading: a second call advances iter and uses warm-start.
    d2, s2 = NoLimits.mcem_e_step(dm, θ0, method, s_a; rng = MersenneTwister(11))
    @test s2.iter == 3
    @test length(d2) == nb

    # Draws feed straight into the M-step primitive.
    Q, g = NoLimits.mcem_q_objective_and_gradient(dm, θ0, d_a; part = :q1, serialization = NoLimits.EnsembleSerial())
    @test isfinite(Q) && all(isfinite, collect(g))

    # #590: draws follow the constants_re layout and are checked against it; a state keeps
    # the constants_re it was built with
    cre = (; η = Dict(1 => 0.05))
    d_p, s_p = NoLimits.mcem_e_step(dm, θ0, method, nothing; rng = MersenneTwister(11), constants_re = cre)
    @test [size(NoLimits.get_draws(d), 1) for d in d_p] ==
        [NoLimits.get_batch_re_dim(bi) for bi in NoLimits.build_re_batch_infos(dm, cre)[2]]
    @test isfinite(
        NoLimits.mcem_q_objective_and_gradient(
            dm, θ0, d_p; part = :q2, constants_re = cre, serialization = NoLimits.EnsembleSerial()
        )[1]
    )
    @test all(isfinite, NoLimits.saem_sufficient_statistics(dm, θ0, d_p; constants_re = cre).re.η.mean)
    @test_throws DimensionMismatch NoLimits.mcem_q_objective_and_gradient(dm, θ0, d_a; part = :q2, constants_re = cre)
    @test_throws DimensionMismatch NoLimits.saem_sufficient_statistics(dm, θ0, d_a; constants_re = cre)
    @test_throws ArgumentError NoLimits.mcem_e_step(dm, θ0, method, s_a; constants_re = cre)
    @test NoLimits.mcem_e_step(dm, θ0, method, s_p; constants_re = cre)[2].iter == 3
    @test NoLimits.mcem_e_step(dm, θ0, method, s_p)[2].iter == 3

    # #591: under MCEM_IS(ramp = true) the draw count per call follows the sizes the fit
    # records, and `ramp_full` turns true once the full size is reached
    @test s_a.ramp_full
    for ramp in (true, false)
        m_is = NoLimits.MCEM(; e_step = NoLimits.MCEM_IS(; n_samples = 60, ramp = ramp), maxiters = 8, progress = false)
        fit_S = fit_model(dm, m_is; rng = MersenneTwister(3)).result.notes.diagnostics.samples
        st, prim_S, flags = nothing, Int[], Bool[]
        for _ in 1:min(5, length(fit_S))
            d, st = NoLimits.mcem_e_step(dm, θ0, m_is, st; rng = MersenneTwister(3))
            push!(prim_S, size(NoLimits.get_draws(d[1]), 2))
            push!(flags, st.ramp_full)
        end
        @test prim_S == fit_S[eachindex(prim_S)]
        @test flags == (prim_S .== 60)
        @test ramp ? prim_S[1] == 20 : all(==(60), prim_S)
    end

    # Round trip: the federated protocol { E-step local -> M-step Q2 (LBFGS over the
    # summed grad) -> M-step Q1 -> repeat } reproduces fit_model(dm, MCEM()).
    tr = NoLimits.get_transform(fe)
    itr = NoLimits.get_inverse_transform(fe)
    mstep = function (θ, draws, part, fnames)
        θt = tr(θ)
        θf0 = ComponentArray(NamedTuple{Tuple(fnames)}(Tuple(getproperty(θt, n) for n in fnames)))
        axsf = getaxes(θf0)
        x0 = collect(ComponentArrays.getdata(θf0))
        rebuild = function (x)
            θt_loc = ComponentArray(collect(θt), getaxes(θt))
            θf = ComponentArray(x, axsf)
            for n in fnames
                setproperty!(θt_loc, n, getproperty(θf, n))
            end
            return itr(θt_loc)
        end
        f = (x, p) -> -NoLimits.mcem_q_objective_and_gradient(
            dm, rebuild(x), draws; part = part, free_names = fnames,
            scale = :transformed, serialization = NoLimits.EnsembleSerial()
        )[1]
        g! = function (G, x, p)
            gg = NoLimits.mcem_q_objective_and_gradient(
                dm, rebuild(x), draws; part = part, free_names = fnames,
                scale = :transformed, serialization = NoLimits.EnsembleSerial()
            )[2]
            G .= .-collect(gg)
            return nothing
        end
        sol = Optimization.solve(Optimization.OptimizationProblem(Optimization.OptimizationFunction(f; grad = g!), x0), OptimizationOptimJL.LBFGS(); maxiters = 50)
        return rebuild(sol.u)
    end

    res = fit_model(dm, method; rng = MersenneTwister(7))
    p_ref = NoLimits.get_params(res; scale = :untransformed)

    θ = θ0
    state = nothing
    rng_loop = MersenneTwister(7)
    for _ in 1:30
        draws, state = NoLimits.mcem_e_step(dm, θ, method, state; rng = rng_loop)
        θ = mstep(θ, draws, :q2, [:ω])
        θ = mstep(θ, draws, :q1, [:a, :σ])
    end
    @test all(isfinite, collect(θ))
    @test isapprox(θ.a, p_ref.a; atol = 0.1)
    @test isapprox(θ.σ, p_ref.σ; atol = 0.1)
    @test isapprox(θ.ω, p_ref.ω; atol = 0.1)
end

@testset "SAEM dev_api primitives (eligibility + suff-stats additivity + closed-form M-step)" begin
    dm = fx_re_dm()   # a obs-side mean (numerical q1); σ resid + ω re-cov (closed-form)
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θ = NoLimits.get_θ0_untransformed(fe)

    # Eligibility routing: σ, ω closed-form; a numerical. Constants drop from the free set.
    elig = NoLimits.saem_closed_form_eligibility(dm)
    @test elig.closed_form == [:σ, :ω]
    @test elig.numerical == [:a]
    eligc = NoLimits.saem_closed_form_eligibility(dm; constants = (; σ = 0.3))
    @test eligc.closed_form == [:ω]
    @test eligc.numerical == [:a]

    # Fixed MCMC draws (deterministic under a seeded fresh state).
    method = NoLimits.MCEM(;
        sampler = MH(),
        turing_kwargs = (n_samples = 30, n_adapt = 10, progress = false), maxiters = 200
    )
    draws, _ = NoLimits.mcem_e_step(dm, θ, method, nothing; rng = MersenneTwister(20240824))
    nb = length(draws)
    @test nb > 1

    # Per-subject/batch additivity: de-normalized RE moments and additive outcome sums add
    # up to the population form (the federated aggregation seam).
    pop = NoLimits.saem_sufficient_statistics(dm, θ, draws)
    per = [NoLimits.saem_sufficient_statistics(dm, θ, draws, i) for i in 1:nb]
    @test haskey(pop.re, :η) && haskey(pop.outcome, :y)
    sum_x = sum(p.re.η.mean .* p.re.η.n for p in per)
    sum_xx = sum(p.re.η.second .* p.re.η.n for p in per)
    n_tot = sum(p.re.η.n for p in per)
    @test n_tot == pop.re.η.n
    @test isapprox(sum_x ./ n_tot, pop.re.η.mean; atol = 1.0e-10, rtol = 0)
    @test isapprox(sum_xx ./ n_tot, pop.re.η.second; atol = 1.0e-10, rtol = 0)
    @test isapprox(sum(p.outcome.y.s1 for p in per), pop.outcome.y.s1; atol = 1.0e-8, rtol = 0)
    @test isapprox(sum(p.outcome.y.ss for p in per), pop.outcome.y.ss; atol = 1.0e-8, rtol = 0)
    @test sum(p.outcome.y.n for p in per) == pop.outcome.y.n

    # Population form is bit-identical to the fit's own current-statistics kernel.
    _, bis, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; serialization = NoLimits.EnsembleSerial(), force_saveat = true)
    cfg = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM(; louis_draws = 50).saem)
    b_chains = [[NoLimits.get_draws(draws[bi])[:, c] for c in 1:size(NoLimits.get_draws(draws[bi]), 2)] for bi in 1:nb]
    n_chains = size(NoLimits.get_draws(draws[1]), 2)
    ref = NoLimits._saem_builtin_collect_current_stats(
        dm, bis, b_chains, n_chains, NoLimits.symmetrize_psd_parameters(θ, fe), cc,
        cfg.resid_var_param, cfg.hmm_emission_params, cfg.re_cov_params,
        cfg.re_mean_params, cfg.re_family_map, llc, MersenneTwister(0)
    )
    @test pop.re.η.mean == ref.re.η.mean
    @test pop.re.η.second == ref.re.η.second
    @test pop.outcome.y.s1 == ref.outcome.y.s1

    # #591: importance weights. Equal weights give the unweighted statistics exactly.
    RPS = NoLimits.RandomEffectPosteriorSample
    eqw = [RPS(NoLimits.get_draws(d), fill(-log(n_chains), n_chains), Float64(n_chains), :importance) for d in draws]
    @test NoLimits.saem_sufficient_statistics(dm, θ, eqw) == pop
    @test NoLimits.saem_sufficient_statistics(dm, θ, eqw, 2) == per[2]
    @test fx_weighted_stats_agree(dm; re = (:η,), outcome = (:y,))
    # Exact posterior N(m_i, v) of the Gaussian model: a grid weighted by the joint density.
    # Batch 1 has a finer grid, so the draw counts differ.
    ys = [NoLimits.get_obs(NoLimits.get_series(NoLimits.get_individuals(dm)[only(NoLimits.get_batch_individuals(b))])).y for b in bis]
    v = 1 / (1 / θ.ω^2 + length(ys[1]) / θ.σ^2)
    ms = [v * sum(y .- θ.a) / θ.σ^2 for y in ys]
    grid = map(eachindex(bis)) do bi
        m = reshape(collect(range(-2.0, 3.0; length = bi == 1 ? 801 : 401)), 1, :)
        lw = [NoLimits.complete_data_loglikelihood(dm, bis[bi], θ, b; const_cache = cc, cache = llc) for b in eachcol(m)]
        return RPS(m, lw, nothing, :importance)
    end
    sg = NoLimits.saem_sufficient_statistics(dm, θ, grid)
    ss_exact = sum(sum(abs2, y .- θ.a .- m) + length(y) * v for (y, m) in zip(ys, ms))
    @test sg.re.η.mean[1] ≈ sum(ms) / nb rtol = 1.0e-9
    @test sg.re.η.second[1, 1] ≈ sum(abs2, ms) / nb + v rtol = 1.0e-9
    @test sg.re.η.n ≈ 401 * nb
    @test sg.outcome.y.s1 ≈ 401 * ss_exact rtol = 1.0e-9
    @test sg.outcome.y.n ≈ 401 * sum(length, ys)
    sg_per = [NoLimits.saem_sufficient_statistics(dm, θ, grid, i) for i in 1:nb]
    @test sum(p.re.η.mean .* p.re.η.n for p in sg_per) ./ sg.re.η.n ≈ sg.re.η.mean
    @test sum(p.outcome.y.s1 for p in sg_per) ≈ sg.outcome.y.s1
    s_eq = NoLimits.saem_sufficient_statistics(dm, θ, [RPS(NoLimits.get_draws(d), nothing, nothing, :mcmc) for d in grid])
    @test abs(s_eq.re.η.mean[1] - sum(ms) / nb) > 0.1
    # the closed-form update maximizes the weighted Q of the same draws
    upd_g, _ = NoLimits.saem_closed_form_mstep(dm, sg, nothing, θ, 1.0)
    θg = ComponentArray(merge(NamedTuple(θ), (; σ = upd_g.σ, ω = upd_g.ω)))
    for (prt, nm) in ((:q1, :σ), (:q2, :ω))
        g = NoLimits.mcem_q_objective_and_gradient(dm, θg, grid; part = prt, free_names = [nm])[2]
        @test abs(g[nm]) < 1.0e-8
    end
    # draws of an MCEM_IS E-step with a proposal far from the posterior
    m_is = NoLimits.MCEM(; e_step = NoLimits.MCEM_IS(; n_samples = 4000, proposal = :prior, ramp = false))
    dr_is, _ = NoLimits.mcem_e_step(dm, θ, m_is, nothing; rng = MersenneTwister(2))
    s_is = NoLimits.saem_sufficient_statistics(dm, θ, dr_is)
    @test s_is.re.η.mean[1] ≈ sum(ms) / nb atol = 0.01
    @test s_is.outcome.y.s1 / 4000 ≈ ss_exact rtol = 0.05
    # a batch without any usable draw is an error
    for bad in (RPS([0.1 0.2], [-Inf, -Inf], nothing, :importance), RPS([0.1 0.2], log.([0.5, 0.5]), 0.0, :importance), RPS(zeros(1, 0), Float64[], 0.0, :importance))
        @test_throws ArgumentError NoLimits.saem_sufficient_statistics(dm, θ, [bad; grid[2:end]])
    end
    # all levels of one batch pinned: its outcome statistics still count once per draw
    cre = (; η = Dict(1 => 0.05))
    bis_p = NoLimits.build_re_batch_infos(dm, cre)[2]
    for m0 in (RPS(zeros(0, 0), nothing, nothing, :mcmc), RPS(zeros(0, 30), zeros(30), 30.0, :importance))
        gp = [NoLimits.get_batch_re_dim(b) == 0 ? m0 : RPS(NoLimits.get_draws(grid[2]), NoLimits.get_log_weights(grid[2]), nothing, :importance) for b in bis_p]
        sp = NoLimits.saem_sufficient_statistics(dm, θ, gp; constants_re = cre)
        n_p = minimum(size(NoLimits.get_draws(d), 2) for d in gp if size(NoLimits.get_draws(d), 2) > 0)
        @test sp.outcome.y.n ≈ n_p * sum(length, ys)
        @test sp.re.η.n ≈ n_p * (nb - 1)
        @test sp.re.η.mean[1] ≈ ms[2] rtol = 1.0e-9
    end

    # Closed-form M-step is bit-identical to the fit's inline smooth+update internals.
    θ_re = NoLimits.symmetrize_psd_parameters(θ, fe)
    state_ref = nothing
    cf_state = nothing
    for (γ, dd) in ((1.0, draws), (0.6, draws))
        stats = NoLimits.saem_sufficient_statistics(dm, θ, dd)
        upd, cf_state = NoLimits.saem_closed_form_mstep(dm, stats, cf_state, θ, γ)
        state_ref = NoLimits._saem_builtin_smooth_stats(state_ref, stats, γ)
        upd_ref = NoLimits._saem_builtin_updates_from_smoothed_stats(
            dm, θ_re, state_ref, cfg.resid_var_param, cfg.hmm_emission_params,
            cfg.re_cov_params, cfg.re_mean_params
        )
        @test upd == upd_ref
        @test haskey(upd, :σ) && haskey(upd, :ω) && !haskey(upd, :a)
    end
    # `fx_re_dm`'s random effect is `Normal(0.0, ω)`: the mean is known, so the exact
    # conditional maximizer of ω is the second moment about that mean. The moments come
    # back already central, with no empirical-mean correction.
    @test pop.re.η.known_mean
    η_all = reduce(vcat, [vec(NoLimits.get_draws(draws[bi])) for bi in 1:nb])
    @test length(η_all) == pop.re.η.n
    m2 = sum(abs2, η_all) / length(η_all)
    @test isapprox(pop.re.η.second[1, 1], m2; rtol = 1.0e-12)
    upd_km, _ = NoLimits.saem_closed_form_mstep(dm, pop, nothing, θ, 1.0)
    @test isapprox(upd_km.ω, sqrt(m2); rtol = 1.0e-10)
    # Strictly above the pre-0.2.10 centring, which subtracted the pooled empirical mean
    # and so discarded the part of the spread that a nonzero E[η] carries.
    @test upd_km.ω > sqrt(m2 - (sum(η_all) / length(η_all))^2)

    # User constants win over closed-form updates.
    stats1 = NoLimits.saem_sufficient_statistics(dm, θ, draws)
    updc, _ = NoLimits.saem_closed_form_mstep(dm, stats1, nothing, θ, 1.0; constants = (; σ = 0.3))
    @test !haskey(updc, :σ) && haskey(updc, :ω)

    # Round trip: federated { E-step -> suff-stats -> closed-form (σ,ω) + LBFGS q1 (a) }
    # reproduces fit_model(dm, SAEM(; louis_draws = 50)) under a fixed rng.
    tr = NoLimits.get_transform(fe)
    itr = NoLimits.get_inverse_transform(fe)
    mstep_a = function (θ, draws)
        fnames = [:a]
        θt = tr(θ)
        θf0 = ComponentArray(NamedTuple{Tuple(fnames)}(Tuple(getproperty(θt, n) for n in fnames)))
        axsf = getaxes(θf0)
        x0 = collect(ComponentArrays.getdata(θf0))
        rebuild = function (x)
            θt_loc = ComponentArray(collect(θt), getaxes(θt))
            θf = ComponentArray(x, axsf)
            for n in fnames
                setproperty!(θt_loc, n, getproperty(θf, n))
            end
            return itr(θt_loc)
        end
        f = (x, p) -> -NoLimits.mcem_q_objective_and_gradient(
            dm, rebuild(x), draws; part = :q1, free_names = fnames,
            scale = :transformed, serialization = NoLimits.EnsembleSerial()
        )[1]
        g! = function (G, x, p)
            gg = NoLimits.mcem_q_objective_and_gradient(
                dm, rebuild(x), draws; part = :q1, free_names = fnames,
                scale = :transformed, serialization = NoLimits.EnsembleSerial()
            )[2]
            G .= .-collect(gg)
            return nothing
        end
        sol = Optimization.solve(
            Optimization.OptimizationProblem(Optimization.OptimizationFunction(f; grad = g!), x0),
            OptimizationOptimJL.LBFGS(); maxiters = 50
        )
        return rebuild(sol.u)
    end

    res = fit_model(dm, NoLimits.SAEM(; louis_draws = 50); rng = MersenneTwister(7))
    p_ref = NoLimits.get_params(res; scale = :untransformed)
    saem_opts = NoLimits.SAEM(; louis_draws = 50).saem
    θ_rt = θ
    state = nothing
    cfs = nothing
    rng_loop = MersenneTwister(7)
    for iter in 1:150
        draws_i, state = NoLimits.mcem_e_step(dm, θ_rt, method, state; rng = rng_loop)
        stats_i = NoLimits.saem_sufficient_statistics(dm, θ_rt, draws_i)
        γ = NoLimits._saem_gamma_schedule(iter, saem_opts)
        upd_i, cfs = NoLimits.saem_closed_form_mstep(dm, stats_i, cfs, θ_rt, γ)
        θ_rt = ComponentArray(merge(NamedTuple(θ_rt), upd_i))
        θ_rt = mstep_a(θ_rt, draws_i)
    end
    @test all(isfinite, collect(θ_rt))
    @test isapprox(θ_rt.a, p_ref.a; atol = 0.05)
    @test isapprox(θ_rt.σ, p_ref.σ; atol = 0.03)
    @test isapprox(θ_rt.ω, p_ref.ω; atol = 0.03)
end

@testset "MCEM closed-form M-step routing and agreement" begin
    tk = (n_samples = 20, n_adapt = 5, progress = false)
    mcem_cf(bs; kw...) = NoLimits.MCEM(;
        sampler = MH(), turing_kwargs = tk, maxiters = 15, progress = false,
        builtin_stats = bs, kw...
    )
    fit_cf(dm, bs; kw...) = fit_model(
        dm, mcem_cf(bs); rng = Xoshiro(3),
        serialization = NoLimits.EnsembleSerial(), kw...
    )
    notes_of(res) = NoLimits.get_notes(NoLimits.get_result(res))

    # `:auto` is the default and routes σ/ω through the closed form, `a` (obs-side) numeric.
    @test NoLimits.MCEM().builtin_stats == :auto
    res_auto = fit_cf(fx_re_dm(), :auto)
    n_auto = notes_of(res_auto)
    @test n_auto.builtin_stats_mode_effective == :closed_form
    @test n_auto.closed_form_mstep_used
    @test n_auto.closed_form_mstep_mode == :hybrid
    @test n_auto.closed_form_targets == (:σ, :ω)
    @test n_auto.numeric_targets == (:a,)
    @test isempty(n_auto.builtin_stats_closed_form_eligibility.reasons)
    @test NoLimits.get_closed_form_mstep_used(NoLimits.get_result(res_auto))

    # `:none` reproduces the pre-change path: every free parameter stays numeric.
    res_none = fit_cf(fx_re_dm(), :none)
    n_none = notes_of(res_none)
    @test n_none.builtin_stats_mode_effective == :none
    @test !n_none.closed_form_mstep_used
    @test n_none.closed_form_mstep_mode == :numeric_only
    @test n_none.closed_form_targets == ()
    @test n_none.numeric_targets == (:a, :σ, :ω)

    @test all(isfinite, collect(NoLimits.get_params(res_auto; scale = :untransformed)))

    # Same Q, two different M-steps: agreement in the limit, not bitwise.
    m_agree(bs) = NoLimits.MCEM(;
        sampler = MH(), turing_kwargs = (n_samples = 60, n_adapt = 10, progress = false),
        maxiters = 40, progress = false, builtin_stats = bs
    )
    p_auto = NoLimits.get_params(
        fit_model(
            _MCEM_CF_DM, m_agree(:auto); rng = Xoshiro(3),
            serialization = NoLimits.EnsembleSerial()
        ); scale = :untransformed
    )
    p_none = NoLimits.get_params(
        fit_model(
            _MCEM_CF_DM, m_agree(:none); rng = Xoshiro(3),
            serialization = NoLimits.EnsembleSerial()
        ); scale = :untransformed
    )
    for k in (:a, :σ, :ω)
        @test isapprox(getproperty(p_auto, k), getproperty(p_none, k); rtol = 0.15)
    end

    # A constant drops its parameter from both routes.
    res_c = fit_cf(fx_re_dm(), :auto; constants = (; σ = 0.3))
    n_c = notes_of(res_c)
    @test n_c.closed_form_targets == (:ω,)
    @test n_c.numeric_targets == (:a,)
    @test NoLimits.get_params(res_c; scale = :untransformed).σ == 0.3

    # Same rng, same closed-form M-step -> bitwise identical parameters and Q history.
    m_det = NoLimits.MCEM(;
        sampler = MH(), turing_kwargs = tk, maxiters = 8, progress = false,
        store_diagnostics = true
    )
    d1 = fit_model(
        fx_re_dm(), m_det; rng = Xoshiro(3), serialization = NoLimits.EnsembleSerial()
    )
    d2 = fit_model(
        fx_re_dm(), m_det; rng = Xoshiro(3), serialization = NoLimits.EnsembleSerial()
    )
    @test collect(NoLimits.get_params(d1; scale = :untransformed)) ==
        collect(NoLimits.get_params(d2; scale = :untransformed))
    @test notes_of(d1).diagnostics.Q_hist == notes_of(d2).diagnostics.Q_hist
    @test NoLimits.get_iterations(NoLimits.get_result(d1)) ==
        NoLimits.get_iterations(NoLimits.get_result(d2))

    # Batches with different draw counts (a partial E-step whose schedule changes the count):
    # the closed form maximizes the same Q, which averages the draws of each batch.
    m_mb(n) = NoLimits.MCEM(; sample_schedule = it -> it == 1 ? 10 : 40, maxiters = n, progress = false)
    cs = (; a = 0.2)   # σ and ω are then both closed-form
    θ1, θ2 = map(1:2) do n
        res = fit_model(fx_re_dm(), NoLimits.MiniBatch(m_mb(n); schedule = 2); constants = cs, rng = Xoshiro(3), serialization = NoLimits.EnsembleSerial())
        @test notes_of(res).closed_form_mstep_mode == :closed_form_only
        return NoLimits.get_params(res; scale = :untransformed)
    end
    # the draws of the two fit iterations, with the same rng
    rng_mb = Xoshiro(3)
    θ0_mb = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(fx_re_model()))
    es_mb = NoLimits._with_schedule(m_mb(2), 2)   # the method `MiniBatch` fits
    d1, st_mb = NoLimits.mcem_e_step(fx_re_dm(), θ0_mb, es_mb, nothing; rng = rng_mb)
    draws1 = copy.(NoLimits.get_draws.(d1))
    d2, _ = NoLimits.mcem_e_step(fx_re_dm(), θ1, es_mb, st_mb; rng = rng_mb)
    @test sort(unique(size(NoLimits.get_draws(d), 2) for d in d2)) == [10, 40]
    second(ms) = sqrt(sum(m -> sum(abs2, m) / length(m), ms) / length(ms))
    @test θ1.ω ≈ second(draws1) rtol = 1.0e-10
    @test θ2.ω ≈ second(NoLimits.get_draws.(d2)) rtol = 1.0e-10
    q_mb(x) = NoLimits.mcem_q_objective_and_gradient(
        fx_re_dm(), ComponentArray(a = 0.2, σ = exp(x[1]), ω = exp(x[2])), d2;
        free_names = [:σ, :ω], serialization = NoLimits.EnsembleSerial()
    )
    sol_mb = Optimization.solve(
        OptimizationProblem(
            OptimizationFunction((x, p) -> -q_mb(x)[1]; grad = (G, x, p) -> (G .= .-collect(q_mb(x)[2]); nothing)),
            log.([θ1.σ, θ1.ω])
        ), OptimizationOptimJL.LBFGS(); g_tol = 1.0e-10
    )
    @test [θ2.σ, θ2.ω] ≈ exp.(sol_mb.u) rtol = 1.0e-7

    # With an importance-sampling E-step the fit keeps the numeric M-step.
    res_is = fit_model(
        fx_re_dm(),
        NoLimits.MCEM(;
            e_step = NoLimits.MCEM_IS(; n_samples = 20), maxiters = 3, progress = false
        );
        rng = Xoshiro(3), serialization = NoLimits.EnsembleSerial()
    )
    @test notes_of(res_is).builtin_stats_mode_effective == :none
    @test !notes_of(res_is).closed_form_mstep_used

    # `extra_objective` makes the M-step non-separable; same fallback.
    res_eo = fit_model(
        fx_re_dm(), mcem_cf(:auto); rng = Xoshiro(3),
        serialization = NoLimits.EnsembleSerial(), extra_objective = θ -> 0.5 * θ.a^2
    )
    @test notes_of(res_eo).builtin_stats_mode_effective == :none
    @test !notes_of(res_eo).closed_form_mstep_used
end

@testset "MCEM closed-form M-step with a structured random-effect mean" begin
    tk = (n_samples = 20, n_adapt = 5, progress = false)
    notes_of(res) = NoLimits.get_notes(NoLimits.get_result(res))
    m(bs) = NoLimits.MCEM(;
        sampler = MH(), turing_kwargs = tk, maxiters = 15, progress = false,
        builtin_stats = bs
    )

    # The additive `0.75 * log(wt / 70)` offset keeps `cl_mean` a closed-form target, so
    # nothing is left for the optimizer and the empty-free-set branch carries the M-step.
    cfg = NoLimits._saem_resolve_closed_form_config(
        _MCEM_OFFSET_DM, NoLimits._mcem_saem_opts(NoLimits.MCEM())
    )
    @test cfg.re_mean_params == (; CL = :cl_mean)
    @test cfg.re_mean_offsets == (; CL = true)
    @test cfg.re_cov_params == (; CL = :omega_cl)
    @test cfg.resid_var_param == :sigma_y

    res_auto = fit_model(
        _MCEM_OFFSET_DM, m(:auto); rng = Xoshiro(3),
        serialization = NoLimits.EnsembleSerial()
    )
    n_auto = notes_of(res_auto)
    @test n_auto.closed_form_targets == (:cl_mean, :omega_cl, :sigma_y)
    @test n_auto.numeric_targets == ()
    @test n_auto.closed_form_mstep_mode == :closed_form_only
    p_auto = NoLimits.get_params(res_auto; scale = :untransformed)
    @test all(isfinite, collect(p_auto))
    @test isfinite(NoLimits.get_objective(res_auto))

    res_none = fit_model(
        _MCEM_OFFSET_DM, m(:none); rng = Xoshiro(3),
        serialization = NoLimits.EnsembleSerial()
    )
    p_none = NoLimits.get_params(res_none; scale = :untransformed)
    for k in (:cl_mean, :omega_cl, :sigma_y)
        @test isapprox(getproperty(p_auto, k), getproperty(p_none, k); rtol = 0.15)
    end
end

@testset "batch weights: MCEM/SAEM Q and closed-form M-step" begin
    ser = NoLimits.EnsembleSerial()
    model = fx_re_model()
    df = copy(fx_re_df())
    df.w1 = ones(nrow(df))
    df.w = [id == 1 ? 2.0 : 1.0 for id in df.ID]
    wr = 0.5 .+ rand(MersenneTwister(5), 6)
    df.wr = wr[df.ID]
    dup = df[df.ID .== 1, :]
    dup.ID .= 7
    mk(d; kw...) = DataModel(model, d; primary_id = :ID, time_col = :t, kw...)
    dm0, dm1, dmw, dmr = mk(df), mk(df; weights = :w1), mk(df; weights = :w), mk(df; weights = :wr)
    dmd = mk(vcat(df, dup))
    fe = NoLimits.get_fixed(model)
    θ = NoLimits.get_θ0_untransformed(fe)
    method = NoLimits.MCEM(;
        sampler = MH(), turing_kwargs = (n_samples = 30, n_adapt = 10, progress = false)
    )
    draws, _ = NoLimits.mcem_e_step(dm0, θ, method, nothing; rng = MersenneTwister(1))
    # Same draws for the duplicated individual 7 as for individual 1.
    _, bis0, _ = NoLimits.build_re_batch_infos(dm0, NamedTuple())
    _, bisd, _ = NoLimits.build_re_batch_infos(dmd, NamedTuple())
    pos = Dict(only(NoLimits.get_batch_individuals(b)) => k for (k, b) in enumerate(bis0))
    src_of(i) = i == 7 ? 1 : i
    draws_d = [draws[pos[src_of(only(NoLimits.get_batch_individuals(b)))]] for b in bisd]

    q(d, dr, part; kw...) = NoLimits.mcem_q_objective_and_gradient(
        d, θ, dr; part = part, serialization = ser, kw...
    )
    for part in (:q1, :q2)
        Q0, g0 = q(dm0, draws, part)
        Q1, g1 = q(dm1, draws, part)
        @test Q1 == Q0
        @test collect(g1) == collect(g0)
        Qw, gw = q(dmw, draws, part)
        Qd, gd = q(dmd, draws_d, part)
        @test Qw ≈ Qd rtol = 1.0e-12
        @test collect(gw) ≈ collect(gd) rtol = 1.0e-10
    end

    # SAEM Q at the same fixed chains.
    chains(dr) = [[NoLimits.get_draws(x)[:, c] for c in 1:size(NoLimits.get_draws(x), 2)] for x in dr]
    nc = size(NoLimits.get_draws(draws[1]), 2)
    function saemQ(d, dr)
        _, bis, cc = NoLimits.build_re_batch_infos(d, NamedTuple())
        llc = NoLimits.build_ll_cache(d; serialization = ser, force_saveat = true)
        return NoLimits._saem_Q_current(d, bis, θ, cc, llc, chains(dr), nc)
    end
    @test saemQ(dm1, draws) == saemQ(dm0, draws)
    @test saemQ(dmw, draws) ≈ saemQ(dmd, draws_d) rtol = 1.0e-12

    # Sufficient statistics: weights act as replication.
    sw = NoLimits.saem_sufficient_statistics(dmw, θ, draws)
    sd = NoLimits.saem_sufficient_statistics(dmd, θ, draws_d)
    @test sw.re.η.mean ≈ sd.re.η.mean rtol = 1.0e-12
    @test sw.re.η.second ≈ sd.re.η.second rtol = 1.0e-12
    @test sw.re.η.n ≈ sd.re.η.n
    @test sw.outcome.y.s1 ≈ sd.outcome.y.s1 rtol = 1.0e-12
    @test sw.outcome.y.n ≈ sd.outcome.y.n

    # Closed-form σ, ω under random weights solve the weighted Q's first-order conditions,
    # and not the unweighted ones.
    sr = NoLimits.saem_sufficient_statistics(dmr, θ, draws)
    upd, _ = NoLimits.saem_closed_form_mstep(dmr, sr, nothing, θ, 1.0)
    θcf = ComponentArray(merge(NamedTuple(θ), (; σ = upd.σ, ω = upd.ω)))
    qcf(d, part, name) = NoLimits.mcem_q_objective_and_gradient(
        d, θcf, draws; part = part, free_names = [name], scale = :untransformed,
        serialization = ser
    )[2][name]
    @test abs(qcf(dmr, :q1, :σ)) < 1.0e-6
    @test abs(qcf(dmr, :q2, :ω)) < 1.0e-6
    @test abs(qcf(dm0, :q1, :σ)) > 1.0e-3
    @test abs(qcf(dm0, :q2, :ω)) > 1.0e-4

    # Unit weights reproduce the unweighted fits exactly.
    for mfit in (
            NoLimits.SAEM(; louis_draws = 50, maxiters = 3, q_store_max = 2),
            NoLimits.MCEM(; sampler = MH(), turing_kwargs = (n_samples = 10, n_adapt = 5, progress = false), maxiters = 2, progress = false),
        )
        r0 = fit_model(dm0, mfit; serialization = ser, rng = MersenneTwister(2))
        r1 = fit_model(dm1, mfit; serialization = ser, rng = MersenneTwister(2))
        @test collect(NoLimits.get_params(r1; scale = :transformed)) ==
            collect(NoLimits.get_params(r0; scale = :transformed))
        rw = fit_model(dmr, mfit; serialization = ser, rng = MersenneTwister(2))
        @test all(isfinite, collect(NoLimits.get_params(rw; scale = :transformed)))
    end

    # The a + η centering shift maximizes the weighted RE prior: δ is the batch-weighted
    # mean of η (weight 0 removes the individual); SAEM shifts by γ δ. A level also carries the
    # likelihood weight of its individuals (#626).
    dfz = copy(df)
    dfz.wz = [id == 2 ? 0.0 : 1.0 for id in dfz.ID]
    re_names = NoLimits.get_re_names(NoLimits.get_random(model))
    for (d, wv) in (
            (dmw, [2.0, 1, 1, 1, 1, 1]), (mk(dfz; weights = :wz), [1.0, 0, 1, 1, 1, 1]),
            (mk(df; weights = :w, likelihood_weights = :wr), [2.0, 1, 1, 1, 1, 1] .* wr),
        )
        cp = NoLimits._saem_detect_centering_pairs(d, [:a, :σ, :ω])
        @test only(cp).fe === :a
        _, bis, cc = NoLimits.build_re_batch_infos(d, NamedTuple())
        llc = NoLimits.build_ll_cache(d; serialization = ser)
        ids = [only(NoLimits.get_batch_individuals(b)) for b in bis]
        vals = 0.1 .* ids
        δ = sum(wv[ids] .* vals) / sum(wv[ids])
        S = [fill(v, 1, 4) for v in vals]
        θm = NoLimits._mcem_center!(
            cp, copy(θ), d, bis, S, nothing, nothing, Any[nothing for _ in bis], cc, llc, re_names
        )
        @test θm.a ≈ θ.a + δ
        @test S[1][1, 3] ≈ vals[1] - δ
        bch = [[[v]] for v in vals]
        θs, _ = NoLimits._saem_center!(
            cp, copy(θ), d, bis, [[v] for v in vals], bch, [Any[nothing] for _ in bis],
            NoLimits._init_saem_sample_store(1, 0.0, 1, bis), cc, llc, re_names, 1, 0.25
        )
        @test θs.a ≈ θ.a + 0.25 * δ
        @test bch[1][1][1] ≈ vals[1] - 0.25 * δ
    end

    # #660: a scale that differs between levels. The shift weights the levels by their prior
    # precision (the plain mean does not vanish at the root of the score in a); with ω and σ
    # fixed, SAEM and MCEM reach the closed-form estimate of a.
    mh = @Model fx_re_model() begin
        @covariates begin
            t = Covariate()
            c = ConstantCovariate(constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω * c); column = :ID)
        end
    end
    nh, mo, rngh = 40, 3, Xoshiro(1)
    idh = repeat(1:nh, inner = mo)
    ch = [i <= 20 ? 1.0 : 4.0 for i in 1:nh]
    base = [i <= 20 ? 0.0 : 2.0 for i in 1:nh] .+ 0.3 .* randn(rngh, nh)
    dfh = DataFrame(ID = idh, t = repeat(collect(1.0:mo), nh), c = ch[idh], y = base[idh] .+ 0.5 .* randn(rngh, nh * mo))
    dmh = DataModel(mh, dfh; primary_id = :ID, time_col = :t)
    _, bish, cch = NoLimits.build_re_batch_infos(dmh, NamedTuple())
    idsh = [only(NoLimits.get_batch_individuals(b)) for b in bish]
    θmh = NoLimits._mcem_center!(
        NoLimits._saem_detect_centering_pairs(dmh, [:a]), copy(θ), dmh, bish, [fill(0.1 * i, 1, 2) for i in idsh],
        nothing, nothing, Any[nothing for _ in bish], cch, NoLimits.build_ll_cache(dmh; serialization = ser), re_names
    )
    @test θmh.a ≈ θ.a + sum(0.1 .* idsh ./ ch[idsh] .^ 2) / sum(1 ./ ch[idsh] .^ 2)
    ybar = [sum(dfh.y[dfh.ID .== i]) / mo for i in 1:nh]
    ph = 1 ./ (0.25 / mo .+ 0.25 .* ch .^ 2)
    a_ml = sum(ph .* ybar) / sum(ph)
    @test abs(sum(ybar) / nh - a_ml) > 0.5      # the plain mean converged to the mean of ybar
    for M in (NoLimits.SAEM, NoLimits.MCEM)
        r = fit_model(
            dmh, M(; progress = false, louis = false); constants = (; ω = 0.5, σ = 0.5), serialization = ser,
            rng = Xoshiro(1), store_eb_modes = false
        )
        @test NoLimits.get_params(r; scale = :untransformed).a ≈ a_ml atol = 0.05
    end
end

@testset "SAEM/MCEM M-step objectives: EnsembleThreads == EnsembleSerial" begin
    # ODE model, 8 batches with batch weights. The threaded objectives sum per-batch
    # parts in batch order, so they must be bitwise equal to the serial path, also under
    # ForwardDiff (value and gradient), and must return Inf on a non-finite batch.
    FD = NoLimits.ForwardDiff
    ids = repeat(1:8, inner = 3)
    tt = repeat([0.0, 0.5, 1.0], 8)
    df = DataFrame(ID = ids, t = tt, y = exp.(-0.3 .* tt) .+ 0.02 .* ids)
    df.wr = (0.5 .+ rand(MersenneTwister(7), 8))[df.ID]
    dm = DataModel(fx_ode_model(), df; primary_id = :ID, time_col = :t, weights = :wr)
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    x0 = collect(θ)
    θof(x) = ComponentArray(x, getaxes(θ))
    _, bis, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    nb = length(bis)
    @test nb == 8
    nc = 3
    rng = MersenneTwister(3)
    chains = [[0.3 .* randn(rng, NoLimits.get_n_b(b)) for _ in 1:nc] for b in bis]
    bad_chains = deepcopy(chains)
    bad_chains[5][2] .= NaN
    samples = [reduce(hcat, ch) for ch in chains]
    bad_samples = [reduce(hcat, ch) for ch in bad_chains]
    is_w = [(w -> w ./ sum(w))(rand(rng, nc)) for _ in 1:nb]
    ser, thr = SciMLBase.EnsembleSerial(), SciMLBase.EnsembleThreads()
    llc = Dict(
        s => NoLimits.build_ll_cache(dm; serialization = s, force_saveat = true)
            for s in (ser, thr)
    )
    store = NoLimits._init_saem_sample_store(4, 0.0, 1, bis)
    NoLimits._saem_store_push!(store, chains, 0.5, nc)
    NoLimits._saem_store_push!(store, [reverse(c) for c in chains], 0.5, nc)
    bad_store = NoLimits._init_saem_sample_store(4, 0.0, 1, bis)
    NoLimits._saem_store_push!(bad_store, bad_chains, 0.5, nc)

    objs = (
        Q_current = (s, ch) -> x -> NoLimits._saem_Q_current(
            dm, bis, θof(x), cc, llc[s], ch, nc; serialization = s
        ),
        Q2_current = (s, ch) -> x -> NoLimits._saem_Q2_current(
            dm, bis, θof(x), cc, llc[s], ch, nc; serialization = s
        ),
        Q = (s, st) -> x -> NoLimits._saem_Q(
            dm, bis, θof(x), cc, llc[s], st; serialization = s
        ),
        Q2 = (s, st) -> x -> NoLimits._saem_Q2(
            dm, bis, θof(x), cc, llc[s], st; serialization = s
        ),
        mcem_Q = (s, sm) -> x -> NoLimits._mcem_Q(
            dm, bis, θof(x), cc, llc[s], sm; serialization = s
        ),
        mcem_Q_is = (s, sm) -> x -> NoLimits._mcem_Q(
            dm, bis, θof(x), cc, llc[s], sm, is_w; serialization = s
        ),
        mcem_Q2 = (s, sm) -> x -> NoLimits._mcem_Q2(
            dm, bis, θof(x), cc, llc[s], sm; serialization = s
        ),
    )
    good = (
        Q_current = chains, Q2_current = chains, Q = store, Q2 = store,
        mcem_Q = samples, mcem_Q_is = samples, mcem_Q2 = samples,
    )
    bad = (
        Q_current = bad_chains, Q2_current = bad_chains, Q = bad_store, Q2 = bad_store,
        mcem_Q = bad_samples, mcem_Q_is = bad_samples, mcem_Q2 = bad_samples,
    )
    for k in keys(objs)
        fs, ft = objs[k](ser, good[k]), objs[k](thr, good[k])
        vs = fs(x0)
        @test isfinite(vs)
        @test ft(x0) === vs
        @test FD.gradient(ft, x0) == FD.gradient(fs, x0)
        @test objs[k](ser, bad[k])(x0) == Inf
        @test objs[k](thr, bad[k])(x0) == Inf
        @test FD.value(objs[k](thr, bad[k])(FD.Dual.(x0, 1.0))) == Inf
    end

    # Q_current is the weighted chain average of the batch log-joints.
    ref = sum(
        NoLimits._batch_weight(dm, NoLimits.get_inds(bis[bi])) * sum(
                NoLimits._laplace_logf_batch(dm, bis[bi], θ, chains[bi][c], cc, llc[ser])
                for c in 1:nc
            ) / nc for bi in 1:nb
    )
    @test objs.Q_current(ser, chains)(x0) ≈ ref rtol = 1.0e-13

    # Observed log-likelihood (progress display) and the E-step retry check.
    b_cur = [ch[1] for ch in chains]
    o(s) = NoLimits._saem_obsLL(dm, bis, θ, cc, llc[s], b_cur; serialization = s)
    @test o(thr) === o(ser)
    @test o(ser) ≈ NoLimits.loglikelihood(dm, θ, NoLimits._eta_from_eb(dm, bis, b_cur, cc, θ)) rtol = 1.0e-12
    # With SaemixMH chain states the pass syncs their per-individual log-likelihoods, and an
    # E-step at this θ and b starts from them (#642).
    rn = NoLimits.get_re_names(NoLimits.get_random(NoLimits.get_model(dm)))
    c1 = llc[ser] isa Vector ? llc[ser][1] : llc[ser]
    sts = [[NoLimits._saemixmh_init_state(dm, bis[bi], θ, cc, c1, MersenneTwister(bi), rn, 0.5; b0 = b_cur[bi])] for bi in 1:nb]
    @test NoLimits._saem_obsLL(dm, bis, θ, cc, llc[ser], b_cur; serialization = ser, chain_states = sts, dm_s = dm) === o(ser)
    @test NoLimits._saemixmh_ll_synced(sts[1][1], dm, θ)
    sts[1][1].b[1] += 0.1
    @test !NoLimits._saemixmh_ll_synced(sts[1][1], dm, θ)
    bb(s, upd) = NoLimits._saem_bad_batches(
        dm, bis, upd, θ, bad_chains, nc, cc, llc[s]; serialization = s
    )
    for upd in (collect(1:nb), [7, 5, 2], [1, 2])
        @test bb(thr, upd) == bb(ser, upd) == (5 in upd ? [5] : Int[])
    end
end

# MCEMMAP: posterior mode of log p(y | θ) + log p(θ); exact oracle on the linear Gaussian fixture (#733)
@testset "MCEMMAP matches the exact marginal posterior mode" begin

    # exact marginal of the linear Gaussian fixture: y_i ~ MvNormal(a, σ²I + ω²J)
    df = fx_re_df()
    ys = [df.y[df.ID .== i] for i in unique(df.ID)]
    lml(x) = sum(logpdf(MvNormal(fill(x[1], length(y)), exp(2x[2]) * I + exp(2x[3]) * ones(length(y), length(y))), y) for y in ys)
    lpost(x) = lml(x) + logpdf(Normal(0.0, 1.0), x[1]) + logpdf(LogNormal(0.0, 0.5), exp(x[2])) + logpdf(LogNormal(0.0, 0.5), exp(x[3]))
    function newton(f, x)
        for _ in 1:100
            g = ForwardDiff.gradient(f, x)
            step = -(ForwardDiff.hessian(f, x) \ g)
            s = 1.0
            while f(x + s * step) < f(x) && s > 1.0e-8
                s /= 2
            end
            x = x + s * step
            norm(g) < 1.0e-10 && break
        end
        return x
    end
    x_mle = newton(lml, [0.4, log(0.05), log(0.1)])
    x_map = newton(lpost, [0.4, log(0.05), log(0.1)])
    nat(x) = [x[1], exp(x[2]), exp(x[3])]
    # the prior moves σ and ω (closed-form blocks under SAEM/MCEM) far beyond the tolerance
    @test abs(exp(x_map[2]) - exp(x_mle[2])) > 0.03 && abs(exp(x_map[3]) - exp(x_mle[3])) > 0.1

    res = fit_model(fx_re_prior_dm(), MCEMMAP(; progress = false); rng = Xoshiro(2))
    θ = collect(NoLimits.get_params(res; scale = :untransformed))
    # about 1.5x the largest error over seeds 1:3 (σ +3.8%, ω +2.5%, a 2e-4; SE(a) = 0.09)
    @test isapprox(θ[2], exp(x_map[2]); rtol = 0.06)
    @test isapprox(θ[3], exp(x_map[3]); rtol = 0.04)
    @test isapprox(θ[1], x_map[1]; atol = 0.005)
    @test NoLimits.get_notes(res).fixed_effect_priors
    # Wald includes the prior curvature: compare with the exact posterior-mode and likelihood-only
    # information at the mode on the transformed scale (log σ, log ω); about 1.5x the largest
    # error over seeds 1:3 (a 5.3%, log σ 11.5%, log ω 1.9%)
    uq = compute_uq(res; method = :wald)
    v = diag(get_uq_vcov(uq; scale = :transformed))
    v_post = diag(inv(-ForwardDiff.hessian(lpost, x_map)))
    v_lik = diag(inv(-ForwardDiff.hessian(lml, x_map)))
    @test isapprox(v[1], v_post[1]; rtol = 0.08)
    @test isapprox(v[2], v_post[2]; rtol = 0.15) && v[2] < 0.7 * v_lik[2]
    @test isapprox(v[3], v_post[3]; rtol = 0.03) && v[3] < 0.7 * v_lik[3]

    r_prior = fit_model(fx_re_prior_dm(), MCEM(; progress = false, maxiters = 15); rng = Xoshiro(3))
    r_free = fit_model(fx_re_dm(), MCEM(; progress = false, maxiters = 15); rng = Xoshiro(3))
    @test collect(NoLimits.get_params(r_prior; scale = :untransformed)) == collect(NoLimits.get_params(r_free; scale = :untransformed))
    @test_throws r"MCEMMAP requires priors" fit_model(fx_re_dm(), MCEMMAP(; progress = false, maxiters = 2))
end

@testset "closed-form spread around a mean held by a bound or a constant" begin
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.5, lower = 0.0, upper = 1.0)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.5, scale = :log)
            m = RealNumber(0.0)
            τ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
            z ~ LogNormal(m, τ)
        end
    end
    rng = Xoshiro(1)
    df = DataFrame(ID = repeat(1:6; inner = 4), t = repeat(1.0:4.0, 6))
    df.y = 2.0 .+ 0.3 .* randn(rng, 24)
    df.z = exp.(1.0 .+ 0.3 .* randn(rng, 24))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    draws, _ = NoLimits.mcem_e_step(dm, θ, NoLimits.MCEM(), nothing; rng)
    stats = NoLimits.saem_sufficient_statistics(dm, θ, draws)
    upd, _ = NoLimits.saem_closed_form_mstep(dm, stats, nothing, θ, 1.0; constants = (; m = 0.0))
    η = reduce(vcat, [vec(NoLimits.get_draws(d)) for d in draws])
    @test mean(η) > 1.0 && upd.μ == 1.0   # the mean stays at its bound
    @test upd.ω ≈ sqrt(mean(abs2, η .- 1.0)) rtol = 1.0e-8
    @test upd.τ ≈ sqrt(mean(abs2, log.(df.z))) rtol = 1.0e-8
    # a constant outside the bounds is used as given, as the warning says
    res = fit_model(dm, NoLimits.SAEM(; maxiters = 3, sa_burnin_iters = 1, progress = false); constants = (; μ = 2.0), rng = Xoshiro(1))
    @test NoLimits.get_params(res; scale = :untransformed).μ == 2.0

    # only the spread in closed form: it is taken about the model's mean, not that of the draws
    config(dm; kw...) = NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM(; kw...).saem)
    @test config(dm; builtin_stats = :closed_form, re_cov_params = (; η = :ω)).re_mean_offsets == (; η = true)

    # a bound on one component of a vector mean moves the others too if the effects are correlated
    vector_means = @Model begin
        @fixedEffects begin
            μ1 = RealVector([0.5, 0.0]; upper = [1.0, Inf])
            Ω1 = RealPSDMatrix([1.0 0.3; 0.3 1.0]; scale = :cholesky)
            μ2 = RealVector([0.5, 0.0])
            Ω2 = RealPSDMatrix([1.0 0.3; 0.3 1.0]; scale = :cholesky)
            μ3 = RealVector([0.5, 0.0]; upper = [1.0, Inf])
            ω3 = RealVector([1.0, 1.0]; scale = [:log, :log])
            μ4 = RealVector([0.5, 1.0]; scale = [:log, :log])
            Ω4 = RealPSDMatrix([1.0 0.3; 0.3 1.0]; scale = :cholesky)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η1 = RandomEffect(MvNormal(μ1, Ω1); column = :ID)
            η2 = RandomEffect(MvNormal(μ2, Ω2); column = :ID)
            η3 = RandomEffect(MvNormal(μ3, Diagonal(ω3)); column = :ID)
            η4 = RandomEffect(MvNormal(μ4, Ω4); column = :ID)
        end
        @formulas begin
            y ~ Normal(sum(η1 .+ η2 .+ η3 .+ η4) * t, σ)
        end
    end
    cfg = config(DataModel(vector_means, df; primary_id = :ID, time_col = :t))
    # the log scale's own lower bound of μ4 does not count
    @test keys(cfg.re_mean_params) == keys(cfg.re_cov_params) == (:η2, :η3, :η4)
end
