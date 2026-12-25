using Test
using NoLimits
using DataFrames
using Distributions
using Random
using Turing

# ── unit tests for schedule helpers ──────────────────────────────────────────

@testset "SA schedule: _saem_gamma_schedule robbins_monro" begin
    # maxiters=2, sa_burnin_iters=0, t0=5 (t0 > maxiters, so only stabilization phase runs)
    # an explicit t0 that leaves no decreasing-step phase warns (#581); the default t0 does not
    opts = (@test_logs (:warn, r"no decreasing-step phase") NoLimits.SAEM(; louis_draws = 50, sa_burnin_iters = 0, t0 = 5, kappa = 0.65, maxiters = 2)).saem
    @test_logs NoLimits.SAEM(; louis_draws = 50, sa_burnin_iters = 0, t0 = 5, maxiters = 7)
    @test_logs NoLimits.SAEM(; louis_draws = 50, maxiters = 10)

    @test opts.sa_schedule === :robbins_monro

    # With t0=5 > maxiters=2, only stabilization phase runs — any iter ≤ t0 gives γ = 1.0
    @test NoLimits._saem_gamma_schedule(1, opts) == 1.0
    @test NoLimits._saem_gamma_schedule(2, opts) == 1.0
end

@testset "SA schedule: _saem_gamma_schedule two_phase kappa=-1" begin
    opts = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = :two_phase,
        sa_burnin_iters = 3,
        sa_phase1_iters = 5,
        sa_phase2_kappa = -1.0
    ).saem

    # Burn-in: γ = 0
    @test NoLimits._saem_gamma_schedule(1, opts) == 0.0
    @test NoLimits._saem_gamma_schedule(3, opts) == 0.0

    # Phase 1: γ = 1
    @test NoLimits._saem_gamma_schedule(4, opts) == 1.0
    @test NoLimits._saem_gamma_schedule(8, opts) == 1.0

    # Phase 2: k2^(-1) = 1/k2
    @test NoLimits._saem_gamma_schedule(9, opts) ≈ 1.0   # k2 = 1
    @test NoLimits._saem_gamma_schedule(10, opts) ≈ 0.5   # k2 = 2
    @test NoLimits._saem_gamma_schedule(11, opts) ≈ 1 / 3   # k2 = 3
    @test NoLimits._saem_gamma_schedule(18, opts) ≈ 0.1   # k2 = 10
end

@testset "SA schedule: _saem_gamma_schedule two_phase kappa=-2" begin
    opts = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = :two_phase,
        sa_burnin_iters = 0,
        sa_phase1_iters = 2,
        sa_phase2_kappa = -2.0
    ).saem

    # Phase 2 starts at iter 3 (k2 = 1)
    @test NoLimits._saem_gamma_schedule(3, opts) ≈ 1.0     # 1^(-2) = 1, clamped to 1
    @test NoLimits._saem_gamma_schedule(4, opts) ≈ 0.25    # 2^(-2)
    @test NoLimits._saem_gamma_schedule(5, opts) ≈ 1 / 9     # 3^(-2)
end

@testset "SA schedule: _saem_gamma_schedule custom" begin
    fn = (iter, _opts) -> iter == 1 ? 1.0 : 0.5
    opts = NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom, sa_schedule_fn = fn).saem

    @test NoLimits._saem_gamma_schedule(1, opts) == 1.0
    @test NoLimits._saem_gamma_schedule(2, opts) == 0.5
    @test NoLimits._saem_gamma_schedule(99, opts) == 0.5
end

@testset "SA schedule: _saem_schedule_phase labels" begin
    # Default: sa_burnin_iters=6, t0=maxiters÷2 — burn-in, stabilization, then decay
    opts_rm = NoLimits.SAEM(; louis_draws = 50).saem
    @test opts_rm.t0 == opts_rm.maxiters ÷ 2
    @test opts_rm.sa_burnin_iters == 6
    @test NoLimits._saem_schedule_phase(1, opts_rm) === :burnin
    @test NoLimits._saem_schedule_phase(opts_rm.sa_burnin_iters, opts_rm) === :burnin
    @test NoLimits._saem_schedule_phase(opts_rm.sa_burnin_iters + 1, opts_rm) ===
        :robbins_monro   # first stabilization
    @test NoLimits._saem_schedule_phase(opts_rm.sa_burnin_iters + opts_rm.t0, opts_rm) ===
        :robbins_monro   # last stabilization
    @test NoLimits._saem_schedule_phase(
        opts_rm.sa_burnin_iters + opts_rm.t0 + 1, opts_rm
    ) === :robbins_monro_decay

    opts_rm_short = NoLimits.SAEM(; louis_draws = 50, maxiters = 2, sa_burnin_iters = 0).saem
    @test opts_rm_short.t0 == 1
    @test NoLimits._saem_schedule_phase(opts_rm_short.t0, opts_rm_short) === :robbins_monro
    @test NoLimits._saem_schedule_phase(opts_rm_short.t0 + 1, opts_rm_short) ===
        :robbins_monro_decay

    # With burn-in
    opts_rm_bi = NoLimits.SAEM(; louis_draws = 50, sa_burnin_iters = 3, t0 = 5).saem
    @test NoLimits._saem_schedule_phase(1, opts_rm_bi) === :burnin
    @test NoLimits._saem_schedule_phase(3, opts_rm_bi) === :burnin
    @test NoLimits._saem_schedule_phase(4, opts_rm_bi) === :robbins_monro
    @test NoLimits._saem_schedule_phase(8, opts_rm_bi) === :robbins_monro
    @test NoLimits._saem_schedule_phase(9, opts_rm_bi) === :robbins_monro_decay

    opts_tp = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = :two_phase,
        sa_burnin_iters = 2, sa_phase1_iters = 3
    ).saem
    @test NoLimits._saem_schedule_phase(1, opts_tp) === :burnin
    @test NoLimits._saem_schedule_phase(2, opts_tp) === :burnin
    @test NoLimits._saem_schedule_phase(3, opts_tp) === :phase1
    @test NoLimits._saem_schedule_phase(5, opts_tp) === :phase1
    @test NoLimits._saem_schedule_phase(6, opts_tp) === :phase2

    opts_cu = NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom, sa_schedule_fn = (i, _) -> 1.0).saem
    @test NoLimits._saem_schedule_phase(1, opts_cu) === :custom
end

@testset "SA schedule: _saem_past_stabilization_phase" begin
    opts_rm = NoLimits.SAEM(; louis_draws = 50, sa_burnin_iters = 0, t0 = 5).saem
    @test !NoLimits._saem_past_stabilization_phase(5, opts_rm)
    @test NoLimits._saem_past_stabilization_phase(6, opts_rm)

    # Burn-in shifts the stabilization boundary
    opts_rm_bi = NoLimits.SAEM(; louis_draws = 50, sa_burnin_iters = 3, t0 = 5).saem
    @test !NoLimits._saem_past_stabilization_phase(8, opts_rm_bi)
    @test NoLimits._saem_past_stabilization_phase(9, opts_rm_bi)

    opts_tp = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = :two_phase,
        sa_burnin_iters = 2, sa_phase1_iters = 3
    ).saem
    @test !NoLimits._saem_past_stabilization_phase(5, opts_tp)  # end of phase1
    @test NoLimits._saem_past_stabilization_phase(6, opts_tp)  # first of phase2

    opts_cu = NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom, sa_schedule_fn = (i, _) -> 1.0).saem
    @test !NoLimits._saem_past_stabilization_phase(1, opts_cu)
    @test NoLimits._saem_past_stabilization_phase(2, opts_cu)
end

@testset "SA schedule: _saem_stats_update burnin guard" begin
    s = (a = 1.0, b = 2.0)
    s_new = (a = 5.0, b = 6.0)

    # γ = 0: must return s unchanged (burn-in) once seeded
    @test NoLimits._saem_stats_update(s, s_new, 0.0) === s
    # s = nothing always seeds with s_new, even at γ = 0: the M-step objective and
    # Q evaluation consume the stats from iteration 1
    @test NoLimits._saem_stats_update(nothing, s_new, 0.0) === s_new

    # γ > 0 with s=nothing: seeds with s_new (unchanged behavior)
    @test NoLimits._saem_stats_update(nothing, s_new, 1.0) === s_new

    # Normal update: linear interpolation
    result = NoLimits._saem_stats_update(s, s_new, 0.5)
    @test result.a ≈ 1.0 + 0.5 * (5.0 - 1.0)
    @test result.b ≈ 2.0 + 0.5 * (6.0 - 2.0)
end

@testset "SA schedule: _saem_store_push! burnin guard" begin
    capacity = 4
    n_batches = 2
    store = NoLimits._SAEMSampleStore(
        zeros(Float64, capacity),
        [[zeros(Float64, 1) for _ in 1:n_batches] for _ in 1:capacity],
        1, 1, 0, capacity, 1.0e-10, 0
    )
    b_chains = [[zeros(Float64, 1)], [zeros(Float64, 1)]]   # [batch][chain]

    # γ = 0: store stays empty
    NoLimits._saem_store_push!(store, b_chains, 0.0, 1)
    @test store.len == 0
    @test store.next_idx == 1

    # γ = 1: store gains one entry
    NoLimits._saem_store_push!(store, b_chains, 1.0, 1)
    @test store.len == 1
    @test store.weights[1] == 1.0
end

# ── integration tests ─────────────────────────────────────────────────────────

# Model + df + DataModel are identical to the shared fixture.
_sched_dm() = fx_tiny_re_dm()

@testset "SA schedule: default robbins_monro regression" begin
    # maxiters=2, sa_burnin_iters=0, t0=1 → stabilization iter 1, decay iter 2
    # phase3_total = 2 - 0 - 1 = 1; γ at iter 2: ((1-1)/1)^0.65 = 0
    dm = _sched_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, sa_burnin_iters = 0, t0 = 1, kappa = 0.65,
            progress = false, q_store_max = 2, builtin_stats = :none
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence

    # Phase labels
    @test conv.schedule_phase[1] === :robbins_monro
    @test conv.schedule_phase[2] === :robbins_monro_decay

    # γ values
    @test conv.gamma[1] == 1.0
    @test conv.gamma[2] ≈ 0.0   # k3=1, frac=(1-1)/1 = 0
end

@testset "SA schedule: two_phase integration" begin
    dm = _sched_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            sa_schedule = :two_phase,
            sa_burnin_iters = 1, sa_phase1_iters = 1, sa_phase2_kappa = -1.0,
            progress = false, q_store_max = 2, builtin_stats = :none
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence

    @test conv.schedule_phase[1] === :burnin
    @test conv.schedule_phase[2] === :phase1

    # γ values
    @test conv.gamma[1] == 0.0
    @test conv.gamma[2] == 1.0
end

@testset "SA schedule: custom schedule integration" begin
    dm = _sched_dm()
    constant_fn = (iter, _opts) -> 0.5
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            sa_schedule = :custom, sa_schedule_fn = constant_fn,
            progress = false, q_store_max = 2, builtin_stats = :none
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence

    @test all(p === :custom for p in conv.schedule_phase)
    @test all(γ ≈ 0.5 for γ in conv.gamma)
end

@testset "SA schedule: tiny γ at convergence skips the terminal phase" begin
    dm = _sched_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis = false, sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 30, convergence_window = 4, consecutive_params = 1,
            sa_schedule = :custom, sa_schedule_fn = (i, _) -> i <= 3 ? 1.0 : 1.0e-25,
            progress = false
        );
        rng = MersenneTwister(7)
    )
    conv = NoLimits.get_diagnostics(res).convergence
    @test NoLimits.get_converged(res) === true
    @test length(conv.gamma) < 30
    @test :terminal ∉ conv.schedule_phase
end

@testset "SA schedule: γ = 0 before the last iteration cannot report convergence (#581)" begin
    # the final iteration still counts, so a streak needs more than one iteration here
    dm = _sched_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50, sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 30, convergence_window = 4, consecutive_params = 2,
            sa_schedule = :custom, sa_schedule_fn = (i, _) -> i <= 3 ? 1.0 : 0.0,
            progress = false, laplace_finish = false
        );
        rng = MersenneTwister(7)
    )
    @test NoLimits.get_converged(res) === false
    @test length(NoLimits.get_diagnostics(res).convergence.gamma) == 30
end

@testset "SA schedule: γ = 0 skips the M-step and keeps θ" begin
    dm = _sched_dm()
    k, n = 3, 10
    # The default :robbins_monro schedule with burn-in: γ = 0 in iterations 1:k and n.
    rm_opts = NoLimits.SAEM(; louis_draws = 50, maxiters = n, sa_burnin_iters = k, t0 = 3).saem
    γs = [NoLimits._saem_gamma_schedule(i, rm_opts) for i in 1:n]
    @test all(iszero, γs[1:k]) && iszero(γs[n]) && all(>(0), γs[(k + 1):(n - 1)])

    # The schedule records the iteration, and extra_objective counts its calls per iteration.
    # Without Louis it is evaluated in the numeric M-step objective, and after the last iteration
    # by the score check at the estimate (#614).
    cur = Ref(0)
    calls = zeros(Int, n)
    eo = θu -> (calls[cur[]] += 1; zero(eltype(θu)))
    saem(m) = NoLimits.SAEM(;
        louis = false,
        sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        maxiters = m, sa_schedule = :custom,
        sa_schedule_fn = (i, _) -> (cur[] = i; γs[i]),
        progress = false, laplace_finish = false
    )
    θ0_t = NoLimits.get_θ0_transformed(dm.model.fixed.fixed)

    # Burn-in only: θ stays at θ0 and the M-step objective is never evaluated.
    res_k = fit_model(dm, saem(k); rng = MersenneTwister(7), extra_objective = eo)
    @test collect(get_params(res_k; scale = :transformed)) == collect(θ0_t)
    @test all(iszero, calls[1:(k - 1)])

    # Full run: the M-step runs exactly in the γ > 0 iterations, and the final γ = 0
    # iteration returns θ of iteration n - 1 (same seed, one iteration shorter).
    fill!(calls, 0)
    res_n = fit_model(dm, saem(n); rng = MersenneTwister(7), extra_objective = eo)
    @test all(iszero, calls[1:k])
    @test all(>(0), calls[(k + 1):(n - 1)])
    res_n1 = fit_model(dm, saem(n - 1); rng = MersenneTwister(7), extra_objective = eo)
    @test collect(get_params(res_n; scale = :transformed)) ==
        collect(get_params(res_n1; scale = :transformed))
    @test collect(get_params(res_n; scale = :transformed)) != collect(θ0_t)

    # Closed-form path (builtin σ update, no extra_objective): burn-in keeps θ0 as well.
    res_cf = fit_model(dm, saem(k); rng = MersenneTwister(7))
    @test collect(get_params(res_cf; scale = :transformed)) == collect(θ0_t)
end
