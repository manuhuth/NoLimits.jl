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

    # MvLogitNormal with default SaemixMH
    etas_lit = rand(MvLogitNormal([0.0, 0.0], Omega_true), n_id)
    df_lit = DataFrame(ID = ids, t = ts, y = etas_lit[1, ids] .+ 0.05 .* randn(length(ids)))
    dm_lit = DataModel(_SFX_MVLIT_MODEL, df_lit; primary_id = :ID, time_col = :t)
    res_lit = fit_model(dm_lit, NoLimits.SAEM(louis_draws = 50, maxiters = 3, progress = false))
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
    # Scale floor of 1 for small-magnitude trajectories.
    _, _, s = NoLimits._half_window_test([0.1, 0.1, 0.2, 0.2], 1.0e-4, 1.0e-3)
    @test s == 1.0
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
    fast = (maxiters = 6, t0 = 2, kappa = 0.6, mcmc_steps = 1, progress = false)
    for variant in (:incremental, :scaled)
        r = fit_model(
            dm, NoLimits.MiniBatch(NoLimits.SAEM(; louis_draws = 50, fast...); schedule = 2, em_variant = variant);
            rng = MersenneTwister(1)
        )
        @test isfinite(NoLimits.get_objective(r))
        @test NoLimits.get_data_model(r) === dm
        @test NoLimits.get_method(r).saem.update_schedule == 2
    end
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
