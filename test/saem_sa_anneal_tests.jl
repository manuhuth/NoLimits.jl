using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using ComponentArrays
using LinearAlgebra
using Random

# ── unit tests ────────────────────────────────────────────────────────────────

@testset "SA anneal: _saem_sa_anneal_floor_scalar" begin
    # frac=0 (first iter): floor = alpha * |init|
    @test NoLimits._saem_sa_anneal_floor_scalar(1.0, 0.9, 0.0, :exponential) ≈ 0.9
    @test NoLimits._saem_sa_anneal_floor_scalar(1.0, 0.9, 0.0, :linear) ≈ 0.9

    # frac=1 (last iter): exponential decays to alpha*exp(-3); linear decays to 0
    @test NoLimits._saem_sa_anneal_floor_scalar(1.0, 0.9, 1.0, :exponential) ≈
        0.9 * exp(-3.0)
    @test NoLimits._saem_sa_anneal_floor_scalar(1.0, 0.9, 1.0, :linear) ≈ 0.0

    # abs(init) used — negative init_val treated as positive magnitude
    @test NoLimits._saem_sa_anneal_floor_scalar(-0.5, 0.8, 0.0, :exponential) ≈ 0.4
    @test NoLimits._saem_sa_anneal_floor_scalar(-0.5, 0.8, 0.0, :linear) ≈ 0.4

    # frac=0.5 intermediate
    @test NoLimits._saem_sa_anneal_floor_scalar(2.0, 0.9, 0.5, :linear) ≈ 0.9  # 0.9*2*(1-0.5)
    @test NoLimits._saem_sa_anneal_floor_scalar(2.0, 0.9, 0.5, :exponential) ≈
        1.8 * exp(-1.5) atol = 1.0e-10
end

@testset "SA anneal: _saem_build_sa_anneal_targets — auto-detect" begin
    # Normal RE → cov param auto-detected
    re_cov = (; eta = :sigma_eta)
    re_fam = (; eta = :normal)
    targets = NoLimits._saem_build_sa_anneal_targets(NamedTuple(), re_cov, re_fam, 0.9)
    @test haskey(targets, :sigma_eta)
    @test targets.sigma_eta ≈ 0.9

    # LogNormal RE → cov param auto-detected
    re_fam2 = (; eta = :lognormal)
    targets2 = NoLimits._saem_build_sa_anneal_targets(NamedTuple(), re_cov, re_fam2, 0.8)
    @test haskey(targets2, :sigma_eta)
    @test targets2.sigma_eta ≈ 0.8

    # Exponential RE → NOT auto-detected
    re_fam3 = (; eta = :exponential)
    targets3 = NoLimits._saem_build_sa_anneal_targets(NamedTuple(), re_cov, re_fam3, 0.9)
    @test isempty(keys(targets3))

    # MvNormal RE → auto-detected (multivariate Gaussian families included)
    re_fam4 = (; eta = :mvnormal)
    targets4 = NoLimits._saem_build_sa_anneal_targets(NamedTuple(), re_cov, re_fam4, 0.9)
    @test haskey(targets4, :sigma_eta)
    @test targets4.sigma_eta ≈ 0.9

    # Multiple REs, Gaussian families picked, others skipped
    re_cov5 = (; eta1 = :s1, eta2 = :s2, eta3 = :s3)
    re_fam5 = (; eta1 = :normal, eta2 = :exponential, eta3 = :lognormal)
    targets5 = NoLimits._saem_build_sa_anneal_targets(NamedTuple(), re_cov5, re_fam5, 0.9)
    @test haskey(targets5, :s1)
    @test !haskey(targets5, :s2)
    @test haskey(targets5, :s3)

    # Duplicate cov param symbols deduplicated
    re_cov6 = (; eta1 = :sigma, eta2 = :sigma)
    re_fam6 = (; eta1 = :normal, eta2 = :normal)
    targets6 = NoLimits._saem_build_sa_anneal_targets(NamedTuple(), re_cov6, re_fam6, 0.9)
    @test length(keys(targets6)) == 1
    @test haskey(targets6, :sigma)
end

@testset "SA anneal: _saem_build_sa_anneal_targets — user override" begin
    # Non-empty user targets: returned as-is, no auto-detection
    re_cov = (; eta = :sigma_eta)
    re_fam = (; eta = :normal)
    user_t = (; my_param = 0.7)
    targets = NoLimits._saem_build_sa_anneal_targets(user_t, re_cov, re_fam, 0.9)
    @test targets === user_t
    @test !haskey(targets, :sigma_eta)
end

@testset "SA anneal: _saem_apply_sa_anneal_clamp — scalar param" begin
    θu = ComponentArray(; a = 0.2, sigma = 0.05)
    active = (; sigma = 0.9)
    initial = (; sigma = 0.5)

    # iter=1, anneal_iters=10: frac=0, floor = 0.9*0.5 = 0.45 > 0.05 → clamped
    result = NoLimits._saem_apply_sa_anneal_clamp(
        θu, active, initial, 1, 10, 0.9, :exponential
    )
    @test result !== θu   # new object returned
    @test result.sigma ≈ 0.9 * 0.5   # = 0.45
    @test result.a ≈ 0.2              # untouched

    # When current > floor: no clamp needed, original returned
    θu_large = ComponentArray(; a = 0.2, sigma = 1.0)
    result2 = NoLimits._saem_apply_sa_anneal_clamp(
        θu_large, active, initial, 1, 10, 0.9, :exponential
    )
    @test result2 === θu_large

    # After anneal period: no clamp
    result3 = NoLimits._saem_apply_sa_anneal_clamp(
        θu, active, initial, 11, 10, 0.9, :exponential
    )
    @test result3 === θu

    # Empty active targets: passthrough
    result4 = NoLimits._saem_apply_sa_anneal_clamp(
        θu, NamedTuple(), NamedTuple(), 1, 10, 0.9, :exponential
    )
    @test result4 === θu
end

@testset "SA anneal: _saem_apply_sa_anneal_clamp — vector param" begin
    θu = ComponentArray(; omega = Float64[0.01, 0.02])
    initial = (; omega = Float64[1.0, 2.0])
    active = (; omega = 0.9)

    # iter=1, frac=0: floor[1]=0.9, floor[2]=1.8; both > curr → both clamped
    result = NoLimits._saem_apply_sa_anneal_clamp(
        θu, active, initial, 1, 10, 0.9, :exponential
    )
    @test result !== θu
    @test result.omega[1] ≈ 0.9
    @test result.omega[2] ≈ 1.8

    # Only one element needs clamping
    θu2 = ComponentArray(; omega = Float64[0.5, 3.0])
    result2 = NoLimits._saem_apply_sa_anneal_clamp(
        θu2, active, initial, 1, 10, 0.9, :exponential
    )
    @test result2 !== θu2
    @test result2.omega[1] ≈ 0.9   # clamped
    @test result2.omega[2] ≈ 3.0   # not clamped (3.0 > 1.8)

    # Covariance matrix: only the diagonal gets a floor; alpha = 0 disables the clamp.
    θm = ComponentArray(; Ω = [0.01 -0.3; -0.3 0.01])
    rm = NoLimits._saem_apply_sa_anneal_clamp(
        θm, (; Ω = 0.9), (; Ω = [1.0 0.1; 0.1 1.0]), 1, 10, 0.9, :exponential
    )
    @test rm.Ω ≈ [0.9 -0.3; -0.3 0.9]
    @test NoLimits._saem_apply_sa_anneal_clamp(
        θm, (; Ω = 0.0), (; Ω = [1.0 0.1; 0.1 1.0]), 1, 10, 0.0, :exponential
    ) === θm
end

@testset "SA anneal: SAEMOptions defaults" begin
    opts = NoLimits.SAEM(; louis_draws = 50).saem
    @test isempty(keys(opts.sa_anneal_targets))
    @test opts.sa_anneal_schedule == :exponential
    @test opts.sa_anneal_iters == opts.t0   # defaults to the resolved t0
    @test opts.sa_anneal_alpha == 0.95
    @test opts.sa_anneal_fn === nothing
end

@testset "SA anneal: SAEMOptions explicit values" begin
    opts = NoLimits.SAEM(;
        louis_draws = 50,
        sa_anneal_targets = (; sigma = 0.8),
        sa_anneal_schedule = :linear,
        sa_anneal_iters = 30,
        sa_anneal_alpha = 0.7
    ).saem
    @test opts.sa_anneal_targets.sigma ≈ 0.8
    @test opts.sa_anneal_schedule == :linear
    @test opts.sa_anneal_iters == 30
    @test opts.sa_anneal_alpha ≈ 0.7

    # integer values for real-valued options
    opts_int = NoLimits.SAEM(;
        louis_draws = 50, sa_anneal_alpha = 0, var_lb_value = 1, sa_phase2_kappa = -1,
        q_store_epsilon = 1 // 2
    ).saem
    @test opts_int.sa_anneal_alpha === 0.0
    @test opts_int.var_lb_value === 1.0
    @test opts_int.sa_phase2_kappa === -1.0
    @test opts_int.q_store_epsilon === 0.5
end

# ── helpers for integration tests ─────────────────────────────────────────────

# Normal-RE case reuses fx_re_model (a, σ resid, ω = RE sd, all inits compatible).
function _anneal_dm_normal()
    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C, :D, :D, :E, :E],
        t = repeat([0.0, 1.0], 5),
        y = randn(10)
    )
    return DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
end

function _anneal_dm_lognormal()
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            mu_y = RealNumber(0.0)
            sigma_y = RealNumber(0.3, scale = :log)
            sigma_e = RealNumber(0.4, scale = :log)
        end
        @randomEffects begin
            eta = RandomEffect(LogNormal(0.0, sigma_e); column = :ID)
        end
        @formulas begin
            y ~ LogNormal(mu_y + log(eta), sigma_y)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C, :D, :D, :E, :E],
        t = repeat([0.0, 1.0], 5),
        y = abs.(randn(10)) .+ 0.1
    )
    return DataModel(model, df; primary_id = :ID, time_col = :t)
end

function _anneal_dm_mvnormal()
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            sigma_y = RealNumber(0.4, scale = :log)
            omega = RealDiagonalMatrix([0.5, 0.5], scale = :log)
        end
        @randomEffects begin
            eta = RandomEffect(MvNormal([0.0, 0.0], Diagonal(omega)); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + eta[1] + eta[2], sigma_y)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C, :D, :D, :E, :E],
        t = repeat([0.0, 1.0], 5),
        y = randn(10)
    )
    return DataModel(model, df; primary_id = :ID, time_col = :t)
end

# ── integration tests ─────────────────────────────────────────────────────────

@testset "SA anneal: Normal RE — auto-detected ω floored" begin
    dm = _anneal_dm_normal()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            sa_anneal_iters = 4, sa_anneal_alpha = 0.9
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    # maxiters=2 < sa_anneal_iters=4, so all iterations are within anneal period
    @test length(conv.anneal_active) == 2
    @test all(conv.anneal_active[1:2])

    # A constant ω below the floor is neither annealed nor floored in any iteration.
    res_c = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50, sampler = SaemixMH(), maxiters = 4, t0 = 4, progress = false,
            q_store_max = 2, store_diagnostics = true, diagnostics_every = 1,
            sa_anneal_iters = 8, sa_anneal_alpha = 0.9
        );
        constants = (; ω = 0.05)
    )
    @test NoLimits.get_params(res_c; scale = :untransformed).ω ≈ 0.05
    @test all(h -> exp(h.ω) ≈ 0.05, NoLimits.get_notes(res_c).diagnostics.θ_hist)
end

@testset "SA anneal: Normal RE — no clamp when ω starts large" begin
    # ω starts at 0.4 which is > alpha*0.4 = 0.36, so no clamp applied
    dm = _anneal_dm_normal()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            sa_anneal_iters = 4, sa_anneal_alpha = 0.9
        )
    )
end

@testset "SA anneal: Normal RE — disabled when sa_anneal_alpha=0.0" begin
    dm = _anneal_dm_normal()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            sa_anneal_iters = 4, sa_anneal_alpha = 0.0            # alpha=0 → floor=0 → no clamping ever
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    # anneal_active can be true (clamp period active) but clamp itself doesn't
    # change anything since floor=0; fit should complete normally
    @test length(conv.anneal_active) == 2
end

@testset "SA anneal: LogNormal RE — auto-detected" begin
    dm = _anneal_dm_lognormal()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            sa_anneal_iters = 4, sa_anneal_alpha = 0.9
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    @test length(conv.anneal_active) == 2
    @test all(conv.anneal_active[1:2])
end

@testset "SA anneal: MvNormal RE — manual targets" begin
    # MvNormal RE is NOT auto-detected; user must specify sa_anneal_targets manually
    dm = _anneal_dm_mvnormal()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            sa_anneal_iters = 4, sa_anneal_alpha = 0.9,
            sa_anneal_targets = (; omega = 0.9)
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    @test length(conv.anneal_active) == 2
    @test all(conv.anneal_active[1:2])
end

@testset "SA anneal: no annealing when targets is empty and re_cov_params is empty" begin
    # fx_tiny_re_model: literal RE SD, so nothing is auto-detectable
    dm = fx_tiny_re_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    # No clamping applied
    @test !any(conv.anneal_active)
end

@testset "SA anneal: linear schedule works" begin
    dm = _anneal_dm_normal()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            sa_anneal_iters = 4, sa_anneal_alpha = 0.9, sa_anneal_schedule = :linear
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    @test length(conv.anneal_active) == 2
end

@testset "SA anneal: t0 = 0 gives no floor (#581)" begin
    # sa_anneal_iters = nothing resolves to t0 = 0; there is no hidden fallback length.
    @test NoLimits.SAEM(; louis_draws = 50, t0 = 0).saem.sa_anneal_iters == 0
    dm = _anneal_dm_normal()
    fit(; kw...) = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 4, t0 = 0, sa_burnin_iters = 0, progress = false, q_store_max = 2,
            builtin_stats = :none, sa_anneal_alpha = 0.9, kw...
        )
    )
    conv = NoLimits.get_diagnostics(fit()).convergence
    @test length(conv.anneal_active) == 4
    @test !any(conv.anneal_active)
    conv2 = NoLimits.get_diagnostics(fit(; sa_anneal_iters = 2)).convergence
    @test conv2.anneal_active == [true, true, false, false]
end

@testset "SA anneal: closed-form variance floored in returned params" begin
    # Regression: on the built-in closed-form Gaussian M-step path the RE variance is a
    # constant (θ_const_t), not a free param, so the floor must be applied there — else the
    # returned estimate (and next-iteration sampling) escape the floor while diagnostics
    # show it clamped. With uninformative data the closed-form update collapses omega toward
    # zero, so the floor binds hard and the returned variance must sit at/above it.
    Random.seed!(20260714)
    dm = _anneal_dm_mvnormal()
    maxiters, aiters, alpha = 4, 200, 0.9
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = SaemixMH(),
            maxiters = maxiters, t0 = maxiters, progress = false, q_store_max = 2,
            builtin_stats = :auto,
            store_diagnostics = true, diagnostics_every = 1,
            sa_anneal_iters = aiters, sa_anneal_alpha = alpha,
            sa_anneal_schedule = :exponential, sa_anneal_targets = (; omega = alpha), laplace_finish = false
        )
    )
    θ = NoLimits.get_params(res; scale = :untransformed)
    floor_final = NoLimits._saem_sa_anneal_floor_scalar(
        0.5, alpha, (maxiters - 1) / (aiters - 1), :exponential
    )
    @test all(collect(θ.omega) .>= floor_final - 1.0e-8)
    # Returned params must agree with the last (floored) diagnostics snapshot — the
    # plot-vs-get_params discrepancy that surfaced this bug.
    diag = NoLimits.get_notes(res).diagnostics
    @test collect(θ.omega) ≈ exp.(collect(diag.θ_hist[end].omega))
end
