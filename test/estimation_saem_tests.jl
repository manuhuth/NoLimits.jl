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

# Part 1 of 2 (part 2: estimation_saem2_tests.jl, split for CI shard balance —
# the halves run in different shards; the HMM/LTS fixtures moved with part 2).

# ── shared DataModels (built once, reused across most testsets) ───────────────
# Small: 2 individuals — used by most basic SAEM testsets (fixture model + df)
const _SAEM_DM_S = fx_tiny_re_dm()

# Medium: 4 individuals — used by threaded/minibatch smoke fits (init-insensitive)
const _SAEM_DF_M = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C, :D, :D], t = repeat([0.0, 1.0], 4),
    y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.0, -0.05, 0.1]
)
const _SAEM_DM_M = DataModel(fx_tiny_re_model(), _SAEM_DF_M; primary_id = :ID, time_col = :t)

@testset "SAEM default sampler" begin
    method = NoLimits.SAEM(; louis_draws = 50)
    @test method.saem.sampler isa SaemixMH
    @test method.saem.ebe_multistart_n == 50
    @test method.saem.ebe_multistart_k == 1
    @test method.saem.ebe_multistart_sampling == :lhs
    @test method.saem.ebe_rescue.sampling == :lhs
end

@testset "SAEM closed-form M-step flag metadata" begin
    dm = _SAEM_DM_S

    res_numeric = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            builtin_stats = :none,
            maxiters = 2,
            progress = false,
            q_store_max = 2
        )
    )
    @test !NoLimits.get_closed_form_mstep_used(res_numeric)
    notes_numeric = NoLimits.get_notes(res_numeric)
    @test notes_numeric.closed_form_mstep_used === false
    @test notes_numeric.closed_form_mstep_mode == :numeric_only
    @test isempty(notes_numeric.closed_form_mstep_sources)

    res_builtin = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            builtin_stats = :closed_form,
            maxiters = 2,
            sa_burnin_iters = 0,  # burn-in iterations (γ = 0) skip the M-step
            progress = false,
            q_store_max = 2
        )
    )
    @test NoLimits.get_closed_form_mstep_used(res_builtin)
    notes_builtin = NoLimits.get_notes(res_builtin)
    @test notes_builtin.closed_form_mstep_used === true
    @test notes_builtin.closed_form_mstep_mode == :hybrid
    @test :builtin_stats in notes_builtin.closed_form_mstep_sources

    suffstats = (dm, batch_infos, b_current, θ, constants_re) -> begin
        s = 0.0
        for b in b_current
            s += sum(b)
        end
        return (; s)
    end
    mstep_closed_form = (s, dm) -> get_θ0_untransformed(dm.model.fixed.fixed)
    res_custom = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            builtin_stats = :none,
            suffstats = suffstats,
            mstep_closed_form = mstep_closed_form,
            maxiters = 2,
            sa_burnin_iters = 0,
            progress = false,
            q_store_max = 2
        )
    )
    @test NoLimits.get_closed_form_mstep_used(res_custom)
    notes_custom = NoLimits.get_notes(res_custom)
    @test notes_custom.closed_form_mstep_used === true
    @test notes_custom.closed_form_mstep_mode == :closed_form_only
    @test :custom_mstep_closed_form in notes_custom.closed_form_mstep_sources

    @test_logs match_mode = :any (:info, r"SAEM: numerically optimized parameters") begin
        fit_model(
            dm,
            NoLimits.SAEM(;
                louis_draws = 50,
                sampler = MH(),
                turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
                builtin_stats = :auto,
                maxiters = 2,
                progress = false,
                q_store_max = 2
            )
        )
    end
end

# ── custom suffstats/q_from_stats (merged from estimation_saem_suffstats_tests.jl) ──

@testset "SAEM sufficient stats (linear Gaussian)" begin
    dm = fx_re_dm()

    function suffstats(dm, batch_infos, b_current, θ, constants_re)
        # simple quadratic stats for demo
        s1 = 0.0
        s2 = 0.0
        for (bi, info) in enumerate(batch_infos)
            b = b_current[bi]
            s1 += sum(b)
            s2 += sum(b .* b)
        end
        return (; s1, s2)
    end

    q_from_stats = (s, θ, dm) -> -0.5 * (s.s1^2 + s.s2^2)

    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            suffstats = suffstats,
            q_from_stats = q_from_stats
        )
    )
    @test res isa FitResult
end

@testset "SAEM sufficient stats (nonlinear Gaussian)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            c = RealNumber(0.1)
            σ = RealNumber(0.5, scale = :log)
            τ = RealNumber(0.4, scale = :log)
        end

        @covariates begin
            t = Covariate()
            x = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            μ = exp(a + c * x + η)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        x = [0.1, 0.2, 0.15, 0.3],
        y = [1.0, 1.05, 1.02, 1.08]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    function suffstats(dm, batch_infos, b_current, θ, constants_re)
        s1 = 0.0
        s2 = 0.0
        for (bi, info) in enumerate(batch_infos)
            b = b_current[bi]
            s1 += sum(b)
            s2 += sum(b .* b)
        end
        return (; s1, s2)
    end

    q_from_stats = (s, θ, dm) -> -0.5 * (s.s1^2 + s.s2^2)

    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            suffstats = suffstats,
            q_from_stats = q_from_stats
        )
    )
    @test res isa FitResult
end

# MvLogNormal / MvLogitNormal models with parameterized mean + PSD covariance,
# shared by the default-sampler and builtin-stats testsets below. (Kept in the
# merge: saem_mh_kernel covers these families only with AdaptiveNoLimitsMH and
# literal means, so neither the default SaemixMH fit nor the parameterized-mean
# closed-form update is exercised elsewhere.)
const _SFX_MVLN_MODEL = @Model begin
    @fixedEffects begin
        μ = RealVector([0.0, 0.0])
        Ω = RealPSDMatrix(Matrix(I, 2, 2); scale = :cholesky)
        σ = RealNumber(0.3, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(MvLogNormal(μ, Ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(η[1], σ)
    end
end

const _SFX_MVLIT_MODEL = @Model begin
    @fixedEffects begin
        μ = RealVector([0.0, 0.0])
        Ω = RealPSDMatrix(Matrix(I, 2, 2); scale = :cholesky)
        σ = RealNumber(0.1, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(MvLogitNormal(μ, Ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(η[1], σ)
    end
end

@testset "SAEM default sampler + RealPSDMatrix: MvLogNormal and MvLogitNormal RE" begin
    n_id = 8
    ids = repeat(1:n_id, inner = 3)
    ts = repeat([0.0, 0.5, 1.0], n_id)
    Omega_true = [1.0 0.4; 0.4 1.0]

    # MvLogNormal with default SaemixMH
    etas_ln = exp.(rand(MvNormal([0.0, 0.0], Omega_true), n_id))
    df_ln = DataFrame(ID = ids, t = ts, y = etas_ln[1, ids] .+ 0.3 .* randn(length(ids)))
    dm_ln = DataModel(_SFX_MVLN_MODEL, df_ln; primary_id = :ID, time_col = :t)
    res_ln = fit_model(dm_ln, NoLimits.SAEM(louis_draws = 50, maxiters = 3, progress = false))
    @test res_ln isa FitResult
    @test isfinite(NoLimits.get_params(res_ln; scale = :untransformed).σ)

    # A start covariance that differs from its transpose in the last digit is made symmetric first.
    θa = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(_SFX_MVLN_MODEL)))
    θa.Ω = [1.0 0.3; nextfloat(0.3, 4) 1.0]
    θs = NoLimits._symmetrize_psd_params(θa, NoLimits.get_fixed(_SFX_MVLN_MODEL))
    @test !issymmetric(Matrix(θa.Ω)) && issymmetric(Matrix(θs.Ω))
    for m in (NoLimits.SAEM(; louis = false, maxiters = 3, progress = false), NoLimits.MCEM(; louis = false, maxiters = 2, progress = false))
        ra, rs = (fit_model(dm_ln, m; theta_0_untransformed = θ, rng = Xoshiro(1), store_eb_modes = false) for θ in (θa, θs))
        @test collect(NoLimits.get_params(ra; scale = :transformed)) == collect(NoLimits.get_params(rs; scale = :transformed))
    end

    # MvLogitNormal with default SaemixMH
    etas_lit = rand(MvLogitNormal([0.0, 0.0], Omega_true), n_id)
    df_lit = DataFrame(ID = ids, t = ts, y = etas_lit[1, ids] .+ 0.05 .* randn(length(ids)))
    dm_lit = DataModel(_SFX_MVLIT_MODEL, df_lit; primary_id = :ID, time_col = :t)
    # no Laplace finish: its sampled likelihood can miss the posterior of a simplex-valued effect
    res_lit = fit_model(dm_lit, NoLimits.SAEM(louis_draws = 50, maxiters = 3, progress = false, laplace_finish = true))
    @test NoLimits.get_notes(res_lit).laplace_finish === nothing
    @test res_lit isa FitResult
    @test isfinite(NoLimits.get_params(res_lit; scale = :untransformed).σ)

    # #342: GHQuadrature laid the quadrature nodes out on the natural simplex dimension
    # d+1 while the transport needs d normal coordinates, so every MvLogitNormal batch
    # threw a DimensionMismatch. Same fixture, no extra model.
    res_ghq = fit_model(
        dm_lit, NoLimits.GHQuadrature(; level = 1, optim_kwargs = (maxiters = 2,));
        serialization = SciMLBase.EnsembleSerial()
    )
    @test res_ghq isa FitResult
    @test isfinite(get_objective(res_ghq))
end

@testset "SAEM builtin stats MvLogNormal and MvLogitNormal RE" begin
    # MvLogNormal: samples in (0,∞)^d, M-step transforms with log
    df_ln = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [1.2, 1.3, 0.8, 0.9]
    )
    dm_ln = DataModel(_SFX_MVLN_MODEL, df_ln; primary_id = :ID, time_col = :t)
    res_ln = fit_model(
        dm_ln,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 2), maxiters = 3, mcmc_steps = 5, progress = false
        )
    )
    @test res_ln isa FitResult
    @test isfinite(NoLimits.get_params(res_ln; scale = :untransformed).σ)

    # MvLogitNormal: samples in (0,1)^d, M-step transforms with logit
    df_lit = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.4, 0.45, 0.55, 0.5]
    )
    dm_lit = DataModel(_SFX_MVLIT_MODEL, df_lit; primary_id = :ID, time_col = :t)
    res_lit = fit_model(
        dm_lit,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = AdaptiveNoLimitsMH(adapt_start = 2), maxiters = 3, mcmc_steps = 5, progress = false
        )
    )
    @test res_lit isa FitResult
    @test isfinite(NoLimits.get_params(res_lit; scale = :untransformed).σ)
end

@testset "SAEM/MCEM option validation (#469)" begin
    @test_throws ArgumentError NoLimits.SAEM(; builtin_stats = :bogus)
    @test_throws ArgumentError NoLimits.SAEM(; builtin_mean = :bogus)
    @test_throws ArgumentError NoLimits.SAEM(; rtol_theta = NaN)
    @test_throws ArgumentError NoLimits.SAEM(; atol_Q = -1.0)
    @test_throws ArgumentError NoLimits.SAEM(; sampler = 42)
    @test_logs (:warn, r"convergence_window") match_mode = :any NoLimits.SAEM(; maxiters = 40, convergence_window = 500)
    @test NoLimits.SAEM(; sampler = MH()).saem.sampler isa MH
    @test_throws ArgumentError NoLimits.MCEM(; builtin_stats = :bogus)
    @test_throws ArgumentError NoLimits.MCEM(; atol_theta = -1.0)
    @test_throws ArgumentError NoLimits.MCEM(; sampler = 42)
    @test_throws ArgumentError NoLimits.MCEM_MCMC(; sampler = :mh)
    @test_logs (:warn, r"never move") SaemixMH(n_kern1 = 0, n_kern2 = 0, n_kern3 = 0)

    # The default line searches cap the first step, and every constructor keyword is
    # described in the docstring.
    @test NoLimits.SAEM().optimizer.linesearch!.maxstep == 1.0
    @test NoLimits.SAEM().saem.ebe_optimizer.linesearch!.maxstep == 1.0
    for T in (NoLimits.SAEM, NoLimits.MCEM)
        doc = string(Base.Docs.doc(T))
        kws = Base.kwarg_decl(first(m for m in methods(T) if !isempty(Base.kwarg_decl(m))))
        @test isempty(filter(k -> !occursin(Regex("\\b" * string(k) * "\\b"), doc), kws))
    end

    # names are checked against the model at fit start
    dm = fx_re_dm()
    cfg(m) = NoLimits._saem_resolve_closed_form_config(dm, m.saem)
    for kw in (
            (; re_cov_params = (; zeta = :ω)), (; re_cov_params = (; η = :nope)),
            (; re_mean_params = (; η = :nope)), (; resid_var_param = :nope),
            (; sa_anneal_targets = (; nope = 0.9)),
        )
        @test_throws ArgumentError cfg(NoLimits.SAEM(; kw...))
    end
    @test_logs (:warn, r"re_mean_params\.η") match_mode = :any cfg(NoLimits.SAEM(; re_mean_params = (; η = :a)))
    @test_throws ArgumentError NoLimits._saem_resolve_closed_form_config(
        dm, NoLimits._mcem_saem_opts(NoLimits.MCEM(; re_cov_params = (; η = :nope))); label = "MCEM"
    )
    @test_throws ArgumentError fit_model(dm, NoLimits.SAEM(; maxiters = 2, progress = false, louis = false, re_cov_params = (; η = :nope)))
end

@testset "SAEM Louis information rejects an indefinite estimate (#485)" begin
    # one subject, RE sd near 0: E[-H] - Cov(score) cancels to an indefinite matrix
    dm = DataModel(
        fx_re_model(), DataFrame(ID = [1, 1, 1, 1], t = 1.0:4.0, y = [0.3, 0.9, 1.4, 0.7]);
        primary_id = :ID, time_col = :t
    )
    θ0 = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm))))
    θ0.ω = 0.01
    # about half of the seeds give an indefinite matrix: take the first one
    fits = (
        fit_model(
                dm, NoLimits.SAEM(; maxiters = 60, progress = false, louis = :posterior, louis_draws = 30);
                rng = Xoshiro(s), theta_0_untransformed = θ0
            ) for s in 1:20
    )
    r = first(Iterators.filter(f -> NoLimits.get_notes(f).louis.status !== :ok, fits))
    @test NoLimits.get_notes(r).louis.status in (:indefinite, :ill_conditioned)
    @test_logs (:warn, r"Louis information unavailable") match_mode = :any compute_uq(r; method = :wald)
end

@testset "SAEM basic (random effects)" begin
    dm = _SAEM_DM_S
    method = NoLimits.SAEM(;
        louis_draws = 50,
        sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        SAEM_FAST...
    )
    res = fit_model(dm, method)
    @test res isa FitResult
    @test NoLimits.get_converged(res) isa Bool

    # The default rng has a fixed seed, independent of the global RNG. Default sampler,
    # no burn-in and a free ω, so θ depends on the draws after two iterations.
    θ(r) = collect(NoLimits.get_params(r; scale = :untransformed))
    m0 = NoLimits.SAEM(; louis_draws = 50, SAEM_FAST..., sa_burnin_iters = 0, progress = false)
    dm_ω = fx_re_dm()
    r0 = fit_model(dm_ω, m0)
    Random.seed!(987)
    @test θ(fit_model(dm_ω, m0)) == θ(r0)
    @test θ(fit_model(dm_ω, m0; rng = Xoshiro(7))) != θ(r0)
end

@testset "SAEM/MCEM serial vs threaded is reproducible" begin
    Threads.nthreads() < 2 && return

    dm = _SAEM_DM_S
    tk = (n_samples = 2, n_adapt = 2, progress = false, verbose = false)
    for (label, method) in (
            (
                "SAEM",
                NoLimits.SAEM(;
                    louis_draws = 50,
                    sampler = MH(), turing_kwargs = tk, maxiters = 2,
                    mcmc_steps = 1, q_store_max = 2, progress = false
                ),
            ),
            (
                "MCEM",
                NoLimits.MCEM(;
                    sampler = MH(), turing_kwargs = tk, maxiters = 2,
                    progress = false
                ),
            ),
        )
        @testset "$label" begin
            res_serial = fit_model(
                dm, method; serialization = EnsembleSerial(), rng = MersenneTwister(123)
            )
            res_threads = fit_model(
                dm, method; serialization = EnsembleThreads(), rng = MersenneTwister(123)
            )
            @test res_serial.summary.objective == res_threads.summary.objective
            @test collect(NoLimits.get_params(res_serial, scale = :untransformed)) ==
                collect(NoLimits.get_params(res_threads, scale = :untransformed))
        end
    end
end

@testset "SAEM current-sample Q: serial loop equals threaded branch (#715)" begin
    # The serial branch is a plain loop (the form Enzyme differentiates); it must stay
    # bitwise equal to the threaded branch, in value and ForwardDiff gradient.
    dm = _SAEM_DM_S
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm)
    θ0 = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    bch = [[randn(Xoshiro(bi + c), max(info.n_b, 1)) for c in 1:2] for (bi, info) in enumerate(infos)]
    for qf in (NoLimits._saem_Q_current, NoLimits._saem_Q2_current)
        q(v, ser) = qf(dm, infos, NoLimits.ComponentArray(v, NoLimits.getaxes(θ0)), cc, llc, bch, 2; serialization = ser)
        v0 = collect(θ0)
        @test q(v0, EnsembleSerial()) == q(v0, EnsembleThreads())
        @test NoLimits.ForwardDiff.gradient(v -> q(v, EnsembleSerial()), v0) ==
            NoLimits.ForwardDiff.gradient(v -> q(v, EnsembleThreads()), v0)
    end
end

@testset "SAEM basic with NUTS" begin
    dm = _SAEM_DM_S
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...
        )
    )
    @test res isa FitResult
end

@testset "_half_window_test" begin
    # Flat noise: drift stays within the MC-noise floor, so the test passes.
    pass, d, s = NoLimits._half_window_test([1.0, 1.01, 0.99, 1.0], 1.0e-4, 1.0e-3)
    @test pass
    @test d ≈ 0.01
    @test s ≈ 1.005
    # Clear trend fails: drift far exceeds both tolerance and noise floor.
    pass, d, _ = NoLimits._half_window_test(collect(1.0:0.1:1.7), 1.0e-4, 1.0e-3)
    @test !pass
    @test d ≈ 0.4
    # Non-finite value: hard fail with NaN drift.
    pass, d, _ = NoLimits._half_window_test([1.0, Inf, 1.0, 1.0], 1.0e-4, 1.0e-3)
    @test !pass
    @test isnan(d)
    # atol == rtol == 0 disables the test regardless of the noise floor.
    pass, _, _ = NoLimits._half_window_test([1.0, 1.01, 0.99, 1.0], 0.0, 0.0)
    @test !pass
    # Inf tolerance always passes; odd window ignores the middle element.
    pass, d, _ = NoLimits._half_window_test([0.0, 0.0, 100.0, 1.0, 1.0], Inf, 0.0)
    @test pass
    @test d ≈ 1.0
    # Vector windows: a single noiseless trending coordinate blocks the pass.
    pass, d, s = NoLimits._half_window_test(
        [[1.0, 10.0], [1.0, 10.0], [1.0, 12.0], [1.0, 12.0]], 1.0e-4, 1.0e-3
    )
    @test !pass
    @test d ≈ 2.0
    @test s ≈ 10.0
    # A coordinate that stays infinite (a mean clamped to 0 on the log scale) does not count, one that jumps there does.
    ok = [[-Inf, 1.0], [-Inf, 1.01], [-Inf, 0.99], [-Inf, 1.0]]
    @test NoLimits._half_window_test(ok, 1.0e-4, 1.0e-3) == NoLimits._half_window_test([v[2:2] for v in ok], 1.0e-4, 1.0e-3)
    @test first(NoLimits._half_window_test(ok, 1.0e-4, 1.0e-3))
    @test first(NoLimits._half_window_test([v[1:1] for v in ok], 1.0e-4, 1.0e-3))
    @test !first(NoLimits._half_window_test([[-Inf, 10.0], [-Inf, 10.0], [-Inf, 12.0], [-Inf, 12.0]], 1.0e-4, 1.0e-3))
    @test !first(NoLimits._half_window_test([[0.0], [0.0], [-Inf], [-Inf]], 1.0e-4, 1.0e-3))
    @test !first(NoLimits._half_window_test([[-Inf, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], 1.0e-4, 1.0e-3))
    @test !first(NoLimits._half_window_test([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [-Inf, 1.0]], 1.0e-4, 1.0e-3))
    # Scale floor of 1 for small-magnitude trajectories.
    _, _, s = NoLimits._half_window_test([0.1, 0.1, 0.2, 0.2], 1.0e-4, 1.0e-3)
    @test s == 1.0
end

@testset "SAEM/MCEM: a mean at the limit of its scale, location step" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            μ = RealNumber(0.2, scale = :log)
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
    data(y) = DataModel(
        model, DataFrame(ID = repeat(1:(length(y) ÷ 2); inner = 2), t = repeat([0.0, 1.0], length(y) ÷ 2), y = y);
        primary_id = :ID, time_col = :t
    )
    P(res) = NoLimits.get_params(res; scale = :untransformed)
    # All outcomes are negative: the best mean is 0, which is -Inf on the log scale (#754).
    dm = data([-2.1, -1.8, -2.0, -1.9, -2.2, -1.7])
    for m in (NoLimits.SAEM(; progress = false), NoLimits.SAEM(; progress = false, louis = :posterior), NoLimits.MCEM(; progress = false))
        res = @test_logs (:info, r"μ ended at a limit of its scale") match_mode = :any fit_model(dm, m; rng = Xoshiro(1))
        @test P(res).μ == 0
        @test P(res).ω ≈ 1.943 rtol = 0.1
        @test NoLimits.get_converged(res)
        @test NoLimits.get_notes(res).at_limit == [:μ]
        # The other parameters keep their standard errors: Laplace is exact here, with μ held at 0.
        uq = compute_uq(res; method = :wald, n_draws = 50)
        @test NoLimits.get_uq_parameter_names(uq) == [:ω, :σ]
        nll(z) = -sum(
            logpdf(MvNormal(zeros(2), exp(2z[1]) .* ones(2, 2) + exp(2z[2]) * I), yi) for yi in ([-2.1, -1.8], [-2.0, -1.9], [-2.2, -1.7])
        )
        H = ForwardDiff.hessian(nll, log.([P(res).ω, P(res).σ]))
        @test NoLimits.get_uq_vcov(uq; scale = :transformed) ≈ inv(H) rtol = 1.0e-3
    end
    # The Newton form of the location step ends at the same estimates, here by hand (balanced linear normal model).
    y = 2 .+ [0.5, 0.7, -0.4, -0.5, 1.1, 0.8, -1.0, -0.8, 0.1, -0.1, 0.3, 0.6, -0.3, -0.1, 0.9, 0.7]
    m = mean(reshape(y, 2, :); dims = 1)
    σ2 = sum(abs2, reshape(y, 2, :) .- m) / 8
    ml = [mean(y), sqrt(mean(abs2, m .- mean(y)) - σ2 / 2), sqrt(σ2)]
    for location_step in (:optimize, :newton)
        res = fit_model(data(y), NoLimits.SAEM(; progress = false, louis = false, location_step); rng = Xoshiro(1), theta_0_untransformed = (; μ = 40.0))
        @test NoLimits.get_converged(res) && isempty(NoLimits.get_notes(res).at_limit)
        @test collect(P(res)) ≈ ml rtol = 0.1
        @test NoLimits.get_notes(res).closed_form_mstep_mode == :closed_form_only     # the location step does not count
    end
    @test_throws ArgumentError NoLimits.SAEM(; location_step = :exact)
    @test_throws ArgumentError NoLimits.SAEM(; refinements = (:mixture,))
    @test_throws ArgumentError NoLimits.MCEM(; refinements = :mixture)
    @test NoLimits.SAEM(; refinements = ()).saem.atol_theta == 1.0e-4 && NoLimits.SAEM().saem.atol_theta == 5.0e-3

    # One step on a quadratic function ends at its minimum, in any units; the step is at most 1 long, never climbs, and a
    # direction of negative curvature is followed downhill.
    A, c, s_pc = [4.0 1.0; 1.0 3.0], [0.3, -0.2], [1.0, 100.0]
    nw = NoLimits._SAEMNewton()
    f(z) = (z - c)' * A * (z - c) / 2
    step!(nw, f, z) = NoLimits._saem_newton_step!(nw, (G, z) -> (ForwardDiff.gradient!(G, f, z); f(z)), f, z, s_pc, [:a, :b])
    @test step!(nw, f, zeros(2)).u ≈ c atol = 1.0e-3
    @test step!(nw, f, zeros(2)).u ≈ c atol = 1.0e-3          # with the Hessian kept
    @test nw.age == 3
    @test maximum(abs, step!(nw, f, [9.0, 9.0]).u .- 9) ≈ 1
    @test step!(nw, f, copy(c)).u == c
    h(z) = -z[1]^2 + z[2]^4
    r = step!(NoLimits._SAEMNewton(), h, [0.1, 1.0])
    @test r.objective == h(r.u) < h([0.1, 1.0]) && r.u[1] > 0.1
    # Without curvature the optimizer takes over, and the next step computes the Hessian again.
    nw = NoLimits._SAEMNewton()
    @test step!(nw, z -> sum(abs, z .- 5), zeros(2)) === nothing && nw.age == 0
    @test step!(nw, f, zeros(2)).u ≈ c atol = 1.0e-3
    # 0 on the log scale is the maximum only if the likelihood does not rise there, whose score in log μ is 0 in any case.
    fe = NoLimits.get_fixed(model)
    θu = ComponentArray(μ = 0.0, ω = 0.5, σ = 0.3)
    θt = NoLimits.get_transform(fe)(θu)
    at(best) = NoLimits._em_limit_fails(θ -> -5 * abs2(best - θ.μ), "SAEM", fe, θt, θu, [:μ, :ω, :σ])
    @test θt.μ == -Inf
    @test (@test_logs (:warn, r"rises away") at(2.0)) == [:μ]
    @test isempty(at(-2.0))
    impossible = @test_logs (:warn, r"rises away") NoLimits._em_limit_fails(θ -> oftype(θ.μ, -Inf), "SAEM", fe, θt, θu, [:μ])
    @test impossible == [:μ]
    # A check in which a coordinate was left out at -Inf does not cover a finite value of it.
    sc = (; mc_sd = zeros(3), target = [-Inf, 1.0, 2.0], se = [Inf, Inf, 0.5])
    @test NoLimits._saem_score_at(sc, [-Inf, 1.0, 1.0]).distance == [0.0, 0.0, 2.0]
    @test NoLimits._saem_score_at(sc, [0.3, -Inf, 2.0]).distance == [Inf, Inf, 0.0]
    @test isempty(NoLimits._em_limit_fails(θ -> error("not called"), "SAEM", fe, θt, θu, [:ω, :σ]))
end

@testset "SAEM/MCEM: a parameter that the data do not determine stays in range" begin
    # A coordinate goes back to its start if the objective hardly notices, and keeps its move if it does,
    # also when only the move of two coordinates together is good.
    hold(f, z0, u) = NoLimits._em_hold_undetermined(f, z0, (; u, objective = f(u)))
    r = hold(z -> abs2(z[1] - 1) + 1.0e-3 * exp(z[2]), [-1.0, 0.0], [1.0, -4.0])
    @test r.u == [1.0, 0.0] && r.objective == 1.0e-3
    @test hold(z -> abs2(z[1] + z[2]) + abs2(z[1] - 3), [0.0, 0.0], [3.0, -3.0]).u == [3.0, -3.0]
    @test hold(z -> 0.0, [0.0], [1.0]).u == [1.0]            # small moves are never touched
    # never worse than the start of the M-step: values 0.05 at the start, 0 at the solution, 0.09 with the move taken back
    jumps(z) = z == [0.0, 0.0] ? 0.05 : z == [2.0, 0.5] ? 0.0 : 0.09
    @test hold(jumps, [0.0, 0.0], [2.0, 0.5]) == (; u = [2.0, 0.5], objective = 0.0)
    @test hold(z -> jumps(z) + 0.05 * (z == [0.0, 0.0]), [0.0, 0.0], [2.0, 0.5]) == (; u = [0.0, 0.5], objective = 0.09)
    @test hold(z -> 0.0, [0.0], [NaN]).u[1] |> isnan
    # The best slope exp(k) is 0, so the likelihood is flat for every small k.
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            μ = RealNumber(1.0)
            k = RealNumber(-1.0)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + exp(k) * t, σ)
        end
    end
    rng = Xoshiro(2)
    df = DataFrame(ID = repeat(1:20, inner = 3), t = repeat(0.0:2.0, 20))
    df.y = 2 .+ 0.5 .* randn(rng, 20)[df.ID] .- 0.1 .* df.t .+ 0.3 .* randn(rng, 60)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    all_parts = NoLimits._EM_REFINEMENTS
    without = filter(!=(:step_limit), all_parts)
    for mk in (kw -> NoLimits.SAEM(; maxiters = 100, progress = false, louis = false, kw...), kw -> NoLimits.MCEM(; maxiters = 30, progress = false, louis = false, kw...))
        k(kw) = NoLimits.get_params(fit_model(dm, mk(kw); rng = Xoshiro(1), store_eb_modes = false); scale = :untransformed).k
        held = k((; refinements = all_parts))
        @test -15 < held < -2
        @test k((; refinements = without)) < held
    end
end

@testset "SAEM/MCEM convergence requires both parameter and Q stabilization" begin
    dm = _SAEM_DM_S
    tk = (n_samples = 2, n_adapt = 2, progress = false)
    @testset "SAEM" begin
        # θ drift passes as soon as the window fills (Inf tolerance) but Q never does
        # (zero tolerance): without the Q gate this would stop at iteration 4.
        res = fit_model(
            dm,
            NoLimits.SAEM(;
                louis_draws = 50,
                sampler = MH(), turing_kwargs = tk, sa_burnin_iters = 0,
                t0 = 0, q_store_max = 2, maxiters = 8, convergence_window = 4,
                consecutive_params = 1, atol_theta = Inf, rtol_theta = Inf,
                atol_Q = 0.0, rtol_Q = 0.0
            )
        )
        @test res.result.iterations == 8
        @test !NoLimits.get_converged(res)
    end
    @testset "MCEM" begin
        # Same discrimination for MCEM: θ passes once its window fills (iteration 4)
        # but Q never does, so the fit must run to maxiters.
        res = fit_model(
            dm,
            NoLimits.MCEM(;
                sampler = MH(), turing_kwargs = tk, maxiters = 8,
                convergence_window = 4, consecutive_params = 1,
                atol_theta = Inf, rtol_theta = Inf, atol_Q = 0.0, rtol_Q = 0.0
            )
        )
        @test res.result.iterations == 8
        @test !NoLimits.get_converged(res)
    end
end

@testset "SAEM windowed drift test triggers early stop" begin
    # Inf tolerances make every post-window-fill check pass, so the stop point is
    # deterministic: stabilization (t0=5) + window fill (10) + consecutive (2) - 1.
    # The score check does not run, as maxiters leaves no room for a full terminal phase.
    res = fit_model(
        _SAEM_DM_S,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            sa_burnin_iters = 0, t0 = 5, maxiters = 20, mcmc_steps = 1,
            q_store_max = 2, convergence_window = 10, consecutive_params = 2,
            atol_theta = Inf, rtol_theta = Inf, atol_Q = Inf, rtol_Q = Inf
        )
    )
    @test NoLimits.get_converged(res)
    diag = NoLimits.get_notes(res).diagnostics
    @test isnan(diag.drift_θ[1])  # window not yet full
    @test isfinite(diag.drift_θ[end])
    @test isfinite(diag.drift_Q[end])
    # The test passes at iteration 16; a terminal phase with γ_j = 1/j, j from ⌈1/γ⌉, follows
    # (#530), which maxiters cuts short (full length: saem_mh_kernel_tests.jl, #614).
    @test res.result.iterations == 20
    @test diag.schedule_phase[16] !== :terminal
    @test all(==(:terminal), diag.schedule_phase[17:20])
    j0 = ceil(Int, 1 / diag.gamma[16])
    @test diag.gamma[17:20] == 1 ./ (j0:(j0 + 3))
end

@testset "SAEM no early stop before drift window fills" begin
    res = fit_model(
        _SAEM_DM_S,
        NoLimits.SAEM(;
            louis = false,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            sa_burnin_iters = 0, t0 = 0, maxiters = 6, mcmc_steps = 1,
            q_store_max = 2, convergence_window = 10, consecutive_params = 1,
            atol_theta = Inf, rtol_theta = Inf, atol_Q = Inf, rtol_Q = Inf
        )
    )
    diag = NoLimits.get_notes(res).diagnostics
    @test all(isnan, diag.drift_θ)
    @test !(:terminal in diag.schedule_phase)
    @test res.result.iterations == 6
end

@testset "SAEM/MCEM multiple RE groups" begin
    dm = fx_mg_dm()
    tk = (n_samples = 2, n_adapt = 2, progress = false)
    for (label, method) in (
            ("SAEM", NoLimits.SAEM(; louis_draws = 50, sampler = MH(), turing_kwargs = tk, SAEM_FAST...)),
            ("MCEM", NoLimits.MCEM(; sampler = MH(), turing_kwargs = tk, maxiters = 2)),
        )
        @testset "$label" begin
            res = fit_model(dm, method)
            @test res isa FitResult
            re = NoLimits.get_random_effects(dm, res)
            @test !isempty(re)
        end
    end
end

@testset "SAEM anneal_to_fixed on a shared RE: final EBE candidates follow the re-batching (#540)" begin
    dm = fx_mg_dm()
    # SAEM batches by site (η_site links IDs); pinning η_site splits them per ID.
    _, src, _ = NoLimits.build_re_batch_infos(dm, NamedTuple())
    _, dst, _ = NoLimits.build_re_batch_infos(dm, (; η_site = (; A = 0.0, B = 0.0)))
    @test length(src) == 2 && length(dst) == 4
    # candidate rows of η_id carry `i + c / 10` (individual i, column c); η_site rows NaN
    cands = map(src) do info
        M = fill(NaN, NoLimits.get_n_b(info), 3)
        li_info = NoLimits.get_batch_re_info(info)[1]
        for (li, i) in enumerate(NoLimits.get_re_reps(li_info)), c in 1:3
            M[NoLimits.get_re_ranges(li_info)[li], c] .= i + c / 10
        end
        M
    end
    mapped = NoLimits._remap_batch_candidates(dm, src, cands, dst)
    @test length(mapped) == 4
    for (d, info) in enumerate(dst)
        i = only(NoLimits.get_batch_individuals(info))
        @test mapped[d] == reshape([i + c / 10 for c in 1:3], 1, 3)
    end

    res = fit_model(
        dm, NoLimits.SAEM(;
            louis_draws = 50, sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            anneal_to_fixed = (:η_site,), SAEM_FAST...
        )
    )
    re = NoLimits.get_random_effects(dm, res)
    @test all(==(0.0), re.η_site.η_site_1)
    @test nrow(re.η_id) == 4 && all(isfinite, re.η_id.η_id_1)
    # Wald falls back to the declared model's marginal Hessian and says so (#579)
    @test_logs (:warn, r"Louis information unavailable.*declared model") match_mode = :any try
        compute_uq(res; method = :wald)
    catch
    end

    # The DataModel check counts batches with the annealed level pinned, as the stored modes do.
    @test length(NoLimits.get_eb_modes(NoLimits.get_result(res))) == 4
    dm2 = DataModel(fx_mg_model(), fx_mg_df(); primary_id = :ID, time_col = :t)
    @test NoLimits._check_dm_matches_fit(dm2, res, "test") === nothing
    path = tempname() * ".jld2"
    save_fit(path, res; include_data = true)
    @test NoLimits.get_random_effects(load_fit(path; dm = dm2)).η_id == re.η_id
    @test NoLimits.get_random_effects(load_fit(path; model = fx_mg_model())).η_id == re.η_id
    rm(path)

    # The annealing ends at `anneal_iters` and the stopping test uses only later
    # iterations, so an annealed fit converges with the default tolerances (#540)
    m_def = NoLimits.SAEM(; anneal_to_fixed = (:η_site,), progress = false)
    @test m_def.saem.anneal_iters == m_def.saem.maxiters ÷ 2
    @test NoLimits.get_converged(fit_model(dm, m_def))
    for sched in (:exponential, :linear), it in (150, 151, 300)
        @test NoLimits._saem_anneal_sd(0.8, 1.0e-5, it, 150, sched, 150, 0.65) ≈ 1.0e-5 rtol = 1.0e-12
    end
    # :gamma decays from min(t0, anneal_iters ÷ 2) = 75 and holds its final SD
    @test NoLimits._saem_anneal_sd(0.8, 1.0e-5, 75, 150, :gamma, 150, 0.65) == 0.8
    sd_g = NoLimits._saem_anneal_sd(0.8, 1.0e-5, 150, 150, :gamma, 150, 0.65)
    @test sd_g ≈ 0.8 * 75^(-0.65)
    @test NoLimits._saem_anneal_sd(0.8, 1.0e-5, 300, 150, :gamma, 150, 0.65) == sd_g
    @test_throws ArgumentError NoLimits.SAEM(; anneal_iters = 700)
end

@testset "SAEM constants_re" begin
    res = fit_model(
        _SAEM_DM_S,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...
        );
        constants_re = (; η = (; A = 0.0))
    )
    @test res isa FitResult
end

@testset "SAEM anneal_to_fixed with user-pinned levels of the annealed RE (#578)" begin
    dm = fx_mg_dm()
    anneal = NoLimits.SAEM(;
        louis_draws = 50, sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        anneal_to_fixed = (:η_site,), SAEM_FAST...
    )
    res = fit_model(dm, anneal)
    # one annealed level pinned by the user: the other levels keep the prior mean
    pinA = (; η_site = (; A = 0.3))
    resA = fit_model(dm, anneal; constants_re = pinA)
    for re_site in (
            NoLimits.get_random_effects(dm, resA).η_site,
            NoLimits.get_random_effects(dm, res; constants_re = pinA).η_site,
        )
        site = Dict(string.(re_site.SITE) .=> re_site.η_site_1)
        @test site["A"] == 0.3 && site["B"] == 0.0
    end

    # the level = :auto search uses the evaluated layout (annealed levels pinned): scalar
    # batches, so it compares level L with 2L + 1
    logs, _ = Test.collect_test_logs(() -> NoLimits.get_marginal_likelihood(dm, res))
    msg = only(string(l.message) for l in logs if occursin("agree", string(l.message)))
    lv = parse.(Int, match(r"levels (\d+) and (\d+) agree", msg).captures)
    @test lv[2] == 2 * lv[1] + 1
end

@testset "SAEM threaded updates" begin
    dm = _SAEM_DM_M
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...
        );
        serialization = EnsembleThreads()
    )
    @test res isa FitResult
end

@testset "SAEM minibatch updates" begin
    dm = _SAEM_DM_M
    res = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.SAEM(;
                louis_draws = 50,
                sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
                SAEM_FAST...
            ); schedule = 1
        )
    )
    @test res isa FitResult
    # SaemixMH (default sampler), both variants; the scaled one fits a private weighted
    # copy of the DataModel and reports the user's.
    fast = (maxiters = 6, sa_burnin_iters = 1, t0 = 2, kappa = 0.6, mcmc_steps = 1, progress = false)
    for variant in (:incremental, :scaled)
        r = fit_model(
            dm, NoLimits.MiniBatch(NoLimits.SAEM(; louis_draws = 50, store_diagnostics = true, fast...); schedule = 2, em_variant = variant);
            rng = MersenneTwister(1)
        )
        # the incremental M-step uses all batches, so each needs a draw before the first one
        drawn = length.(NoLimits.get_notes(r).diagnostics.batches)
        @test drawn == [variant === :incremental ? 4 : 2; fill(2, 5)]
        @test isfinite(NoLimits.get_objective(r))
        @test NoLimits.get_data_model(r) === dm
        @test NoLimits.get_method(r).saem.update_schedule == 2
    end
    # `louis = false` leaves out the check at the estimate, without which no mini-batch fit counts as converged
    r = fit_model(dm, NoLimits.MiniBatch(NoLimits.SAEM(; louis = false, fast...); schedule = 2); rng = MersenneTwister(1))
    @test !NoLimits.get_converged(r) && isempty(NoLimits.get_notes(r).score_checks)
    @test any(contains("`louis = false`"), NoLimits.get_notes(r).not_converged)
    # a draw that is impossible at the new parameters gives no statistics, a bug still stops the fit
    @test NoLimits._saem_try_stats(() -> throw(DomainError(-1.0))) == (NamedTuple(), false)
    @test_throws ErrorException NoLimits._saem_try_stats(() -> error("bug"))
    # full batch reproduces the unwrapped fit for both variants
    mk(m) = fit_model(dm, m; serialization = EnsembleSerial(), rng = MersenneTwister(3))
    r0 = mk(NoLimits.SAEM(; louis_draws = 50, fast...))
    for variant in (:incremental, :scaled)
        r1 = mk(NoLimits.MiniBatch(NoLimits.SAEM(; louis_draws = 50, fast...); schedule = 4, em_variant = variant))
        @test NoLimits.get_params(r1; scale = :transformed) ≈
            NoLimits.get_params(r0; scale = :transformed) rtol = 1.0e-10
        @test NoLimits.get_objective(r1) ≈ NoLimits.get_objective(r0) rtol = 1.0e-10
    end
    # threaded == serial under the scaled variant
    mbs = NoLimits.MiniBatch(NoLimits.SAEM(; louis_draws = 50, fast...); schedule = 2, em_variant = :scaled)
    rs = fit_model(dm, mbs; serialization = EnsembleSerial(), rng = MersenneTwister(4))
    rt = fit_model(dm, mbs; serialization = EnsembleThreads(), rng = MersenneTwister(4))
    @test NoLimits.get_params(rs; scale = :transformed) ==
        NoLimits.get_params(rt; scale = :transformed)
    # Mini-batches with the same residual variance and other row counts keep that variance:
    # the count is averaged like the sums.
    stat(n) = (; y = (family = :normal, s1 = 0.0, s2 = 0.0, ss = 0.09 * n, n = n))
    smoothed = NoLimits._saem_builtin_smooth_outcome_stats(stat(40), stat(4), 0.3).y
    @test smoothed.ss / smoothed.n ≈ 0.09
    # A column without a row in the mini-batch counts with sums of zero, as it may share its σ;
    # an empty tuple means that no statistics are available.
    two = (; stat(40)..., z = stat(10).y)
    smoothed = NoLimits._saem_builtin_smooth_outcome_stats(two, stat(4), 0.25)
    @test smoothed.z.n ≈ 7.5 && smoothed.z.ss ≈ 0.09 * 7.5 && smoothed.y.n ≈ 31.0
    @test NoLimits._saem_builtin_smooth_outcome_stats(stat(4), two, 0.25).z.n ≈ 2.5
    @test NoLimits._saem_builtin_smooth_outcome_stats(two, (;), 0.25) == two
    # At step size 1 nothing is left of that column: its own parameters stay instead of going to
    # the numeric M-step, whose objective does not depend on them.
    gone = NoLimits._saem_builtin_smooth_outcome_stats(two, stat(4), 1.0).z
    θ_cur, upd = ComponentArray(μ = 0.4, σ = 0.7), Pair{Symbol, Any}[]
    NoLimits._saem_outcome_update_from_stat!(upd, θ_cur, :σ, gone, :z)
    NoLimits._saem_outcome_update_from_stat!(upd, θ_cur, (; μ = :μ), (; gone..., family = :lognormal), :z)
    @test gone.n == 0 && upd == [:σ => 0.7, :μ => 0.4]
    # The moments of a random effect are ratios: blended so that they are ratios of blended sums.
    re(n, m, s) = (; η = (family = :normal, mean = [m], second = [s;;], n = n, known_mean = false))
    p, c, n = re(40.0, 1.0, 1.25), re(4.0, 3.0, 9.5), 0.7 * 40 + 0.3 * 4
    smoothed = NoLimits._saem_builtin_smooth_re_stats(p, c, 0.3).η
    @test smoothed.n ≈ n
    @test smoothed.mean ≈ [(0.7 * 40 * 1.0 + 0.3 * 4 * 3.0) / n]
    @test smoothed.second ≈ [(0.7 * 40 * 1.25 + 0.3 * 4 * 9.5) / n;;]
    @test NoLimits._saem_builtin_smooth_re_stats(re(4, 1.0, 1.25), re(4, 3.0, 9.5), 0.3).η.mean == [1.0 + 0.3 * 2.0]
    # Incremental variant: duplicated callable indices are ignored (they used to sample a
    # batch twice, concurrently under threads); empty or out-of-range selections error.
    m_inc = NoLimits.SAEM(; louis_draws = 50, merge(fast, (; maxiters = 10, sa_burnin_iters = 2))...)
    dup(n, it, r) = [mod1(it, n), mod1(it, n), mod1(it + 2, n), mod1(it + 2, n)]
    ded(n, it, r) = [mod1(it, n), mod1(it + 2, n)]
    fit_s(s, ser) = NoLimits.get_params(
        fit_model(dm, NoLimits.MiniBatch(m_inc; schedule = s); serialization = ser, rng = MersenneTwister(5));
        scale = :transformed
    )
    p_ded = fit_s(ded, EnsembleSerial())
    @test fit_s(dup, EnsembleSerial()) == p_ded
    @test all(_ -> fit_s(dup, EnsembleThreads()) == p_ded, 1:3)
    @test fit_s((n, it, r) -> Set([1, 3]), EnsembleSerial()) isa ComponentArray
    @test_throws r"empty batch selection" fit_model(dm, NoLimits.MiniBatch(m_inc; schedule = (n, it, r) -> Int[]))
    @test_throws r"outside the valid range 1:4" fit_model(
        dm, NoLimits.MiniBatch(m_inc; schedule = (n, it, r) -> [n + 1])
    )
end

@testset "SAEM optimizer Adam (OptimizationOptimisers)" begin
    dm = _SAEM_DM_S
    method = NoLimits.SAEM(;
        louis_draws = 50,
        optimizer = OptimizationOptimisers.Adam(0.05),
        optim_kwargs = (; maxiters = 2),
        sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        SAEM_FAST...
    )
    res = fit_model(dm, method)
    @test res isa FitResult
end

@testset "SAEM optimizer BlackBoxOptim (OptimizationBBO)" begin
    dm = _SAEM_DM_S
    lb, ub = default_bounds_from_start(dm; margin = 1.0)
    method = NoLimits.SAEM(;
        louis_draws = 50,
        optimizer = OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(),
        optim_kwargs = (; iterations = 3),
        sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        SAEM_FAST...,
        lb = lb, ub = ub
    )
    res = fit_model(dm, method)
    @test res isa FitResult
end

@testset "SAEM constants for fixed effects" begin
    dm = _SAEM_DM_S
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...
        );
        constants = (a = 0.2,)
    )
    @test res isa FitResult
end

@testset "SAEM RE distribution with constant covariates" begin
    # fx_recov: η ~ Normal(b * Age, 0.5) with Age a ConstantCovariate.
    res = fit_model(
        fx_recov_dm(),
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_stats gaussian_re (scalar RE)" begin
    # fx_re_model: η ~ Normal(0, ω) with ω a fixed effect → re_cov_params = (; η = :ω).
    res = fit_model(
        fx_re_dm(),
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η = :ω)
        )
    )
    @test res isa FitResult
end

# SAEMMAP: posterior mode of log p(y | θ) + log p(θ); exact oracle on the linear Gaussian fixture (#733)
@testset "SAEMMAP matches the exact marginal posterior mode" begin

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

    res = fit_model(fx_re_prior_dm(), SAEMMAP(; progress = false); rng = Xoshiro(2))
    θ = collect(NoLimits.get_params(res; scale = :untransformed))
    # about 1.5x the largest error over seeds 1:3 (σ -3.5%, ω +1%, a 1e-4; SE(a) = 0.09)
    @test isapprox(θ[2], exp(x_map[2]); rtol = 0.05)
    @test isapprox(θ[3], exp(x_map[3]); rtol = 0.02)
    @test isapprox(θ[1], x_map[1]; atol = 0.005)
    notes = NoLimits.get_notes(res)
    @test notes.fixed_effect_priors && notes.closed_form_mstep_mode === :numeric_only
    @test notes.log_prior ≈ NoLimits.logprior(NoLimits.get_fixed(NoLimits.get_model(fx_re_prior_dm())), NoLimits.get_params(res; scale = :untransformed))
    # Wald includes the prior curvature: compare with the exact posterior-mode and likelihood-only
    # information at the mode on the transformed scale (log σ, log ω); about 1.5x the largest
    # error over seeds 1:3 (a 1.8%, log σ 3.7%, log ω 0.7%)
    uq = compute_uq(res; method = :wald)
    v = diag(get_uq_vcov(uq; scale = :transformed))
    v_post = diag(inv(-ForwardDiff.hessian(lpost, x_map)))
    v_lik = diag(inv(-ForwardDiff.hessian(lml, x_map)))
    @test isapprox(v[1], v_post[1]; rtol = 0.03)
    @test isapprox(v[2], v_post[2]; rtol = 0.06) && v[2] < 0.7 * v_lik[2]
    @test isapprox(v[3], v_post[3]; rtol = 0.015) && v[3] < 0.7 * v_lik[3]

    # SAEM keeps ignoring the priors: bitwise the fit of the prior-free twin
    r_prior = fit_model(fx_re_prior_dm(), SAEM(; progress = false, maxiters = 40); rng = Xoshiro(3))
    r_free = fit_model(fx_re_dm(), SAEM(; progress = false, maxiters = 40); rng = Xoshiro(3))
    @test collect(NoLimits.get_params(r_prior; scale = :untransformed)) == collect(NoLimits.get_params(r_free; scale = :untransformed))
    @test NoLimits.get_objective(r_prior) == NoLimits.get_objective(r_free)

    @test_throws r"SAEMMAP requires priors" fit_model(fx_re_dm(), SAEMMAP(; progress = false, maxiters = 2))
    rmb = fit_model(fx_re_prior_dm(), NoLimits.MiniBatch(SAEMMAP(; progress = false, maxiters = 20); schedule = 3); rng = Xoshiro(1))
    @test all(isfinite, collect(NoLimits.get_params(rmb; scale = :untransformed)))
    # save/load, Multistart (ranked by Laplace + log-prior) and CV accept the method
    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = fx_re_prior_dm())
    @test NoLimits.get_params(res2).untransformed == NoLimits.get_params(res).untransformed
    @test NoLimits.get_notes(res2).log_prior == notes.log_prior
    ms = NoLimits.Multistart(dists = (; a = Normal(0.4, 0.1)), n_draws_requested = 2, n_draws_used = 2)
    rms = fit_model(ms, fx_re_prior_dm(), SAEMMAP(; progress = false, maxiters = 40))
    @test NoLimits.get_multistart_best_index(rms) in 1:2
    cv = cross_validate(fx_re_prior_dm(), 2; kind = :id, rng = MersenneTwister(1))
    @test fit_cv(cv, SAEMMAP(; progress = false, maxiters = 20); rng = MersenneTwister(2)) isa NoLimits.CVResult
end
