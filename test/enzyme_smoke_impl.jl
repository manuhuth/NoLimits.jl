# Loaded by enzyme_compat_proxy_tests.jl only when the opt-in gate passes.
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using ForwardDiff
using Random
using Lux
using OrdinaryDiffEq
using SciMLSensitivity
using Enzyme

Enzyme.API.strictAliasing!(false)

@testset "Enzyme smoke: joint logf gradients (SoftTree model, fwd + rev)" begin
    # SoftTree model with η feeding the tree input — exercises the positional
    # parameter rebuild, BLAS-free eval, transforms, and the laplace batch path.
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.4, scale = :log)
            ω = RealNumber(0.5, scale = :log)
            Γ = SoftTreeParameters(
                2, 2; function_name = :ST1, seed = 0, calculate_se = false
            )
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            μ = ST1([x.Age, η], Γ)[1]
            y ~ Normal(μ, σ)
        end
    end
    rng = Xoshiro(1)
    df = DataFrame(
        ID = repeat(1:4, inner = 3),
        t = repeat(collect(0.0:1.0:2.0), outer = 4),
        Age = repeat([0.3, -0.2, 0.1, 0.5], inner = 3),
        y = randn(rng, 12) .* 0.3 .+ 0.5
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NoLimits.build_ll_cache(dm)
    info = batch_infos[1]
    θu = get_θ0_untransformed(dm.model.fixed.fixed)
    b = randn(Xoshiro(42), max(info.n_b, 1)) .* 0.2

    f = let dm = dm, info = info, θu = θu, const_cache = const_cache, ll_cache = ll_cache
        bv -> NoLimits._laplace_logf_batch_impl(dm, info, θu, bv, const_cache, ll_cache)
    end
    g_fd = ForwardDiff.gradient(f, b)
    @test all(isfinite, g_fd)

    g_fwd = collect(
        Enzyme.gradient(
            set_runtime_activity(Enzyme.Forward), Const(f), copy(b)
        )[1]
    )
    @test isapprox(g_fwd, g_fd; rtol = 1.0e-6, atol = 1.0e-10)

    g_rev = collect(
        Enzyme.gradient(
            set_runtime_activity(Enzyme.Reverse), Const(f), copy(b)
        )[1]
    )
    @test isapprox(g_rev, g_fd; rtol = 1.0e-6, atol = 1.0e-10)
end

# Wraps a function so that code compiled under one strict-aliasing setting is not reused
# under the other.
struct _SmokeStrictTag{S, F}
    f::F
end
_SmokeStrictTag{S}(f::F) where {S, F} = _SmokeStrictTag{S, F}(f)
(w::_SmokeStrictTag)(x) = w.f(x)

@testset "Enzyme smoke: RE prior without a θ-context (fwd + rev) (#527)" begin
    # `_re_free_prior_logf(...; tctx = nothing)` on a single-individual (block-arrow
    # sub-)batch; a local whose type changed inside the level loop
    # (`own::Union{Nothing, ...}`) made reverse mode fail with EnzymeNoTypeError.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.4, scale = :log)
            ω = RealNumber(0.5, scale = :log)
            τ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
            κ = RandomEffect(Normal(0.0, τ); column = :SITE)
        end
        @formulas begin
            y ~ Normal(η + κ, σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:4, inner = 3), SITE = repeat([1, 1, 2, 2], inner = 3),
        t = repeat(0.0:2.0, 4), y = randn(Xoshiro(3), 12)
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm)
    θ = NoLimits.get_params(dm; scale = :untransformed)
    info = infos[1]
    sub = NoLimits._ba_sub_batch(dm, info, NoLimits.get_inds(info)[1], cc)[1]
    b = collect(range(-0.3, 0.4; length = NoLimits.get_n_b(sub)))
    f = let dm = dm, sub = sub, θ = θ, llc = llc
        bv -> NoLimits._re_free_prior_logf(dm, sub, θ, bv, llc)
    end
    g_fd = ForwardDiff.gradient(f, b)
    for mode in (Enzyme.Forward, Enzyme.Reverse)
        g = collect(Enzyme.gradient(set_runtime_activity(mode), Const(f), copy(b))[1])
        @test isapprox(g, g_fd; rtol = 1.0e-10, atol = 1.0e-12)
    end
    # multi-individual batch: the level distributions come from a table, without and with
    # a built θ-context; reading them as `values(dists)` copied a NamedTuple Enzyme's type
    # analysis could not follow. Each strict-aliasing setting gets its own function type,
    # so neither reuses code compiled under the other.
    bm = collect(range(-0.3, 0.4; length = NoLimits.get_n_b(info)))
    tctx = NoLimits._build_theta_ctx(dm, info, θ, llc)
    cases = (
        bv -> NoLimits._re_free_prior_logf(dm, info, θ, bv, llc),
        bv -> NoLimits._re_free_prior_logf(dm, info, θ, bv, llc; tctx = tctx),
        bv -> NoLimits._laplace_logf_batch_impl(dm, info, θ, bv, cc, llc; tctx = tctx),
    )
    for strict in (false, true)
        Enzyme.API.strictAliasing!(strict)
        try
            for fm in cases
                g_fd = ForwardDiff.gradient(fm, bm)
                fs = _SmokeStrictTag{strict}(fm)
                for mode in (Enzyme.Forward, Enzyme.Reverse)
                    g = collect(Enzyme.gradient(set_runtime_activity(mode), Const(fs), copy(bm))[1])
                    @test isapprox(g, g_fd; rtol = 1.0e-10, atol = 1.0e-12)
                end
            end
        finally
            Enzyme.API.strictAliasing!(false)
        end
    end
end

@testset "Enzyme smoke: diagonal closed-form ODE marginal loglik (fwd + rev)" begin
    # First real-Enzyme validation of the ODE path: a diagonal linear ODE solved in
    # closed form has NO solver/adjoint, so Enzyme differentiates pure arithmetic and
    # matches ForwardDiff to ~machine precision. (:linear/hybrid closed-form and the
    # numerical solve are NOT covered here — see the closed-form Enzyme notes.)
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.8, scale = :log)
            a = RealNumber(1.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end
        @initialDE begin
            x1 = a
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    model = set_solver_config(model; saveat_mode = :saveat, closed_form = :auto)
    df = DataFrame(
        ID = repeat(1:2, inner = 3), t = repeat([0.0, 0.5, 1.0], outer = 2),
        y = abs.(randn(Xoshiro(1), 6)) .+ 0.5
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test get_closed_form_plan(dm).mode === :diagonal
    cache = NoLimits.build_ll_cache(dm)
    θu = get_θ0_untransformed(dm.model.fixed.fixed)
    ax = getaxes(θu)
    x0 = collect(θu)
    f = let dm = dm, cache = cache, ax = ax
        xv -> NoLimits.loglikelihood(
            dm, ComponentArray(xv, ax), ComponentArray();
            cache = cache, serialization = NoLimits.EnsembleSerial()
        )
    end
    g_fd = ForwardDiff.gradient(f, x0)
    @test all(isfinite, g_fd)
    g_fwd = collect(
        Enzyme.gradient(
            set_runtime_activity(Enzyme.Forward), Const(f), copy(x0)
        )[1]
    )
    @test isapprox(g_fwd, g_fd; rtol = 1.0e-6, atol = 1.0e-9)
    g_rev = collect(
        Enzyme.gradient(
            set_runtime_activity(Enzyme.Reverse), Const(f), copy(x0)
        )[1]
    )
    @test isapprox(g_rev, g_fd; rtol = 1.0e-6, atol = 1.0e-9)

    # Numerical solve in the default dense mode (observations read at saved points, not
    # through the interpolant) and with an infusion that stops before the last
    # observation (each solve restarts from the t0 infusion rates).
    model_num = set_solver_config(
        model; saveat_mode = :dense, closed_form = :off,
        kwargs = (; abstol = 1.0e-11, reltol = 1.0e-11)
    )
    df_inf = DataFrame(
        ID = fill(1, 5), t = [0.0, 0.5, 1.0, 2.0, 3.0],
        y = Union{Missing, Float64}[missing, 1.9, 2.4, 1.6, 0.9],
        EVID = [1, 0, 0, 0, 0], AMT = [3.0, 0, 0, 0, 0], RATE = [2.0, 0, 0, 0, 0], CMT = fill(1, 5)
    )
    dms = (
        DataModel(model_num, df; primary_id = :ID, time_col = :t),
        DataModel(
            model_num, df_inf; primary_id = :ID, time_col = :t,
            evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
        ),
    )
    for dm_num in dms
        cache_num = NoLimits.build_ll_cache(dm_num)
        f_num = let dm = dm_num, cache = cache_num, ax = ax
            xv -> NoLimits.loglikelihood(
                dm, ComponentArray(xv, ax), ComponentArray();
                cache = cache, serialization = NoLimits.EnsembleSerial()
            )
        end
        # Enzyme first, on the fresh cache (the solve template is built inside the gradient)
        g_rev_num = collect(
            Enzyme.gradient(
                set_runtime_activity(Enzyme.Reverse), Const(f_num), copy(x0)
            )[1]
        )
        g_fd_num = ForwardDiff.gradient(f_num, x0)
        @test isapprox(g_rev_num, g_fd_num; rtol = 1.0e-6, atol = 1.0e-8)
    end

    # Covariate formula times `x1(t + dt)` off the observation times are stops of the dense
    # solve too, so they are not read through the interpolant either (#568).
    model_dt = @Model begin
        @fixedEffects begin
            k = RealNumber(0.8, scale = :log)
            a = RealNumber(1.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end
        @initialDE begin
            x1 = a
        end
        @formulas begin
            y ~ Normal(x1(t + dt), σ)
        end
    end
    model_dt = set_solver_config(
        model_dt; saveat_mode = :dense, closed_form = :off,
        kwargs = (; abstol = 1.0e-11, reltol = 1.0e-11)
    )
    df_dt = DataFrame(
        ID = fill(1, 4), t = [0.5, 1.0, 2.0, 3.0], dt = [0.3, 0.7, 0.45, 0.0],
        y = [0.9, 0.45, 0.3, 0.2]
    )
    dm_dt = DataModel(model_dt, df_dt; primary_id = :ID, time_col = :t)
    cache_dt = NoLimits.build_ll_cache(dm_dt)
    f_dt = let dm = dm_dt, cache = cache_dt, ax = ax
        xv -> NoLimits.loglikelihood(
            dm, ComponentArray(xv, ax), ComponentArray();
            cache = cache, serialization = NoLimits.EnsembleSerial()
        )
    end
    g_rev_dt = collect(
        Enzyme.gradient(
            set_runtime_activity(Enzyme.Reverse), Const(f_dt), copy(x0)
        )[1]
    )
    @test isapprox(g_rev_dt, ForwardDiff.gradient(f_dt, x0); rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Enzyme smoke: spline input derivative and HMM log rescaling (rev)" begin
    # Clamped knots: the Cox-de Boor triangle meets zero knot differences in every span.
    knots = [0.0, 0.0, 0.0, 0.0, 0.4, 0.7, 1.0, 1.0, 1.0, 1.0]
    coeffs = [0.3, -0.5, 1.2, 0.8, -0.2, 0.6]
    sp(z) = NoLimits.bspline_eval(z, coeffs, knots, 3)
    for x in (0.05, 0.35, 0.5, 0.8, 0.97)
        g_rev = Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), sp, x)[1]
        @test g_rev ≈ ForwardDiff.derivative(sp, x) rtol = 1.0e-10
    end
    # with Enzyme's default strict aliasing, which rejects integer power-of-two scaling
    Enzyme.API.strictAliasing!(true)
    try
        for p in (0.3, 1.0e-200)
            @test Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), NoLimits._hmm_log, p)[1] ≈
                1 / p rtol = 1.0e-12
        end
    finally
        Enzyme.API.strictAliasing!(false)
    end
end

@testset "Enzyme smoke: CategoricalLogits and CategoricalLogitsSequence logpdf (fwd + rev) (#717)" begin
    z = [0.3, -1.2, 2.0, 0.0, 0.5, 1.1, -0.4, 0.9, 0.2, -2.0]
    f1(v) = logpdf(CategoricalLogits(v), 3)
    f2(v) = logpdf(CategoricalLogitsSequence(reshape(v, 5, 2)), [1, 5])
    f3(v) = logpdf(product_distribution(fill(CategoricalLogits(v), 3)), [2, 2, 4])
    for (f, x) in ((f1, z), (f2, z), (f3, z[1:5]))
        g = ForwardDiff.gradient(f, x)
        @test Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), f, x)[1] ≈ g rtol = 1.0e-12
        @test collect(Enzyme.gradient(set_runtime_activity(Enzyme.Forward), f, x)[1]) ≈ g rtol = 1.0e-12
    end
end

@testset "Enzyme smoke: CT-HMM loglik at extreme rates (fwd + rev)" begin
    # Past max exit rate × Δt = 200 the propagation takes the stationary shortcut (gated
    # by a primal eigvals, inactive for Enzyme) or Padé scaling and squaring (plain-loop
    # solve); both must differentiate like ForwardDiff (#371).
    model = @Model begin
        @fixedEffects begin
            logK = RealNumber(0.0)
            logε = RealNumber(-3.0)
        end
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @formulas begin
            K = exp(logK)
            ε = exp(logε)
            Q = [-K K 0.0; K -(K + ε) ε; ε 0.0 -ε]
            y ~ ContinuousTimeDiscreteStatesHMM(
                Q, (Normal(0.0, 1.0), Normal(1.0, 1.0), Normal(3.0, 1.0)),
                Categorical([0.2, 0.3, 0.5]), dt
            )
        end
    end
    df = DataFrame(
        ID = repeat([1, 2], inner = 4), t = repeat([0.0, 1.0, 2.0, 4.0], 2),
        dt = repeat([1.0, 1.0, 1.0, 2.0], 2), y = [0.1, 0.4, 2.9, 3.2, 1.1, 0.8, 0.2, 2.5]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cache = NoLimits.build_ll_cache(dm)
    θu = get_θ0_untransformed(dm.model.fixed.fixed)
    ax = getaxes(θu)
    f = let dm = dm, cache = cache, ax = ax
        xv -> NoLimits.loglikelihood(
            dm, ComponentArray(xv, ax), ComponentArray();
            cache = cache, serialization = NoLimits.EnsembleSerial()
        )
    end
    # normal rates (expv), squaring path (slow return, gap·Δt < 200) at two rate scales,
    # stationary shortcut. At rate K the propagated probabilities carry rounding of order
    # eps·K·Δt, so the near-zero ∂/∂logK at K = 1e8 is compared at that level.
    for x0 in (
            [log(2.0), log(0.3)], [log(1.0e5), log(1.0e-3)], [log(1.0e8), log(1.0e-3)],
            [log(1.0e8), log(500.0)],
        )
        g_fd = ForwardDiff.gradient(f, x0)
        @test all(isfinite, g_fd)
        atol = max(1.0e-9, 8 * eps() * 2 * exp(x0[1]) * 2.0)
        for mode in (set_runtime_activity(Enzyme.Forward), set_runtime_activity(Enzyme.Reverse))
            g = collect(Enzyme.gradient(mode, Const(f), copy(x0))[1])
            @test isapprox(g, g_fd; rtol = 1.0e-6, atol = atol)
        end
    end
    # beside another outcome, where reverse mode stopped with an internal error
    beside = @Model model begin
        @formulas begin
            z ~ Normal(logK, 1.0)
        end
    end
    df.z = df.y
    dm = DataModel(beside, df; primary_id = :ID, time_col = :t)
    f = let dm = dm, cache = NoLimits.build_ll_cache(dm), ax = ax
        xv -> NoLimits.loglikelihood(
            dm, ComponentArray(xv, ax), ComponentArray();
            cache = cache, serialization = NoLimits.EnsembleSerial()
        )
    end
    x0 = [log(2.0), log(0.3)]
    g = collect(Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Const(f), copy(x0))[1])
    @test isapprox(g, ForwardDiff.gradient(f, x0); rtol = 1.0e-6)
end

@testset "Enzyme smoke: MV HMM loglik, complete and with a missing component (fwd + rev) (#527, #539)" begin
    # A partially missing observation vector aborted the process in reverse mode (#527).
    # Forward mode shifted every component by one constant: BLAS propagation (#539).
    model_ct = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @fixedEffects begin
            μ = RealNumber(1.0)
            λ2 = RealNumber(4.0)
            r = RealNumber(0.6)
        end
        @formulas begin
            Q = [-r r; 0.5 -0.5]
            y ~ MVContinuousTimeDiscreteStatesHMM(
                Q, ((Normal(μ, 1.0), Poisson(1.0)), (Normal(-1.0, 1.0), Poisson(λ2))),
                Categorical([0.5, 0.5]), dt
            )
        end
    end
    model_dt = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @fixedEffects begin
            μ = RealNumber(1.0)
            λ2 = RealNumber(4.0)
        end
        @formulas begin
            P = [0.9 0.1; 0.2 0.8]
            y ~ MVDiscreteTimeDiscreteStatesHMM(
                P, ((Normal(μ, 1.0), Poisson(1.0)), (Normal(-1.0, 1.0), Poisson(λ2))),
                Categorical([0.6, 0.4])
            )
        end
    end
    for (model, x0) in ((model_ct, [0.8, 3.5, 0.7]), (model_dt, [0.8, 3.5]))
        for ycol in (
                [[1.2, 0.0], [0.3, 2.0], [-0.8, 5.0], [-1.4, 3.0]],
                [[1.2, 0.0], [0.3, missing], [-0.8, 5.0], [-1.4, 3.0]],
            )
            df = DataFrame(ID = [1, 1, 1, 1], t = [0.0, 0.5, 1.5, 3.0], dt = [0.0, 0.5, 1.0, 1.5], y = ycol)
            dm = DataModel(model, df; primary_id = :ID, time_col = :t)
            cache = NoLimits.build_ll_cache(dm)
            ax = getaxes(get_θ0_untransformed(dm.model.fixed.fixed))
            f = let dm = dm, cache = cache, ax = ax
                xv -> NoLimits.loglikelihood(
                    dm, ComponentArray(xv, ax), ComponentArray();
                    cache = cache, serialization = NoLimits.EnsembleSerial()
                )
            end
            g_fd = ForwardDiff.gradient(f, x0)
            for mode in (set_runtime_activity(Enzyme.Forward), set_runtime_activity(Enzyme.Reverse))
                g = collect(Enzyme.gradient(mode, Const(f), copy(x0))[1])
                @test isapprox(g, g_fd; rtol = 1.0e-10, atol = 1.0e-12)
            end
        end
    end
end

@testset "Enzyme smoke: MCEM numeric M-step (rev)" begin
    # The numeric M-step differentiates its objectives with Enzyme (it threw before).
    rng = Xoshiro(2)
    ID = repeat(1:8, inner = 5)
    tt = repeat(Float64.(1:5), 8)
    df = DataFrame(; ID, t = tt, y = 1.0 .+ randn(rng, 8)[ID] .+ 0.3 .* tt .+ 0.4 .* randn(rng, 40))
    m = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            g = RealNumber(0.2)
            ω = RealNumber(0.6; scale = :log)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η + g * t, σ)
        end
    end
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    ser = NoLimits.EnsembleSerial()
    est(r) = collect(get_params(r; scale = :transformed))
    mcem(adt) = NoLimits.MCEM(; adtype = adt, maxiters = 2, builtin_stats = :none, progress = false, louis = false)
    r_fd = fit_model(dm, mcem(NoLimits.Optimization.AutoForwardDiff()); rng = Xoshiro(7), serialization = ser)
    r_en = fit_model(dm, mcem(NoLimits.Optimization.AutoEnzyme()); rng = Xoshiro(7), serialization = ser)
    # the M-step optimizer stops at slightly different points with the two gradients
    @test est(r_en) ≈ est(r_fd) rtol = 1.0e-2

    # Default (threaded) serialization: the Q2 (builtin_stats = :none) and Q1 (default
    # builtin_stats) objectives are evaluated serially under Enzyme (#583).
    for kw in ((; builtin_stats = :none), NamedTuple())
        mk = adt -> NoLimits.MCEM(; adtype = adt, maxiters = 2, progress = false, louis = false, kw...)
        f_fd = fit_model(dm, mk(NoLimits.Optimization.AutoForwardDiff()); rng = Xoshiro(7))
        f_en = fit_model(dm, mk(NoLimits.Optimization.AutoEnzyme()); rng = Xoshiro(7))
        @test est(f_en) ≈ est(f_fd) rtol = 1.0e-2
    end

    # SAEM numeric M-step (a and g) under Enzyme (#715; refused before, #527). With the
    # default 4 LBFGS iterations per M-step the fits differ by a few percent (ForwardDiff
    # with at most 12 parameters carries a BFGS preconditioner across M-steps), so the
    # M-steps are solved to convergence here.
    saem(adt; kw...) = NoLimits.SAEM(;
        adtype = adt, maxiters = 8, progress = false, louis = false,
        optim_kwargs = (; iterations = 200, g_abstol = 1.0e-9), kw...
    )
    for kw in (NamedTuple(), (; mstep_sa_on_params = false), (; builtin_stats = :none))
        s_fd = fit_model(dm, saem(NoLimits.Optimization.AutoForwardDiff(); kw...); rng = Xoshiro(7))
        s_en = fit_model(dm, saem(NoLimits.Optimization.AutoEnzyme(); kw...); rng = Xoshiro(7))
        @test est(s_en) ≈ est(s_fd) rtol = 1.0e-8
        # the silent failure of #527 left a and g at their start values
        @test abs(est(s_en)[1] - 0.5) > 0.05 && abs(est(s_en)[2] - 0.2) > 0.01
    end
    cst = (; a = 0.5, g = 0.2)
    s_fd = fit_model(dm, saem(NoLimits.Optimization.AutoForwardDiff()); constants = cst, rng = Xoshiro(7), serialization = ser)
    s_en = fit_model(dm, saem(NoLimits.Optimization.AutoEnzyme()); constants = cst, rng = Xoshiro(7), serialization = ser)
    @test est(s_en) == est(s_fd)
end


# SAEMMAP/MCEMMAP (#733): every parameter of fx_re_prior has a prior, so all are updated in the
# numeric M-step together with the log-prior.
isdefined(@__MODULE__, :fx_re_prior_dm) || include(joinpath(@__DIR__, "fixtures.jl"))

@testset "Enzyme smoke: MCEMMAP numeric M-step with priors (rev)" begin
    est(r) = collect(get_params(r; scale = :transformed))
    mk(adt) = NoLimits.MCEMMAP(; adtype = adt, maxiters = 2, progress = false, louis = false)
    ser = NoLimits.EnsembleSerial()
    r_fd = fit_model(fx_re_prior_dm(), mk(NoLimits.Optimization.AutoForwardDiff()); rng = Xoshiro(7), serialization = ser)
    r_en = fit_model(fx_re_prior_dm(), mk(NoLimits.Optimization.AutoEnzyme()); rng = Xoshiro(7), serialization = ser)
    @test est(r_en) ≈ est(r_fd) rtol = 1.0e-2
end

@testset "Enzyme smoke: SAEMMAP numeric M-step with priors (rev)" begin
    est(r) = collect(get_params(r; scale = :transformed))
    mk(adt) = NoLimits.SAEMMAP(;
        adtype = adt, maxiters = 8, progress = false, louis = false,
        optim_kwargs = (; iterations = 200, g_abstol = 1.0e-9)
    )
    s_fd = fit_model(fx_re_prior_dm(), mk(NoLimits.Optimization.AutoForwardDiff()); rng = Xoshiro(7))
    s_en = fit_model(fx_re_prior_dm(), mk(NoLimits.Optimization.AutoEnzyme()); rng = Xoshiro(7))
    @test est(s_en) ≈ est(s_fd) rtol = 1.0e-8
end

@testset "Enzyme smoke: SAEM location step with a full covariance (rev)" begin
    m = @Model begin
        @fixedEffects begin
            μ = RealVector([0.2, 0.1])
            c = RealNumber(0.05)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(μ, [ω^2 0.0; 0.0 0.01]); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η[1]) + η[2] * t + c, σ)
        end
    end
    dm = DataModel(m, fx_re_df(); primary_id = :ID, time_col = :t)
    est(adt) = collect(
        get_params(
            fit_model(
                dm, NoLimits.SAEM(;
                    adtype = adt, maxiters = 8, progress = false, louis = false,
                    optim_kwargs = (; iterations = 200, g_abstol = 1.0e-9)
                ); rng = Xoshiro(7)
            ); scale = :transformed
        )
    )
    @test est(NoLimits.Optimization.AutoEnzyme()) ≈ est(NoLimits.Optimization.AutoForwardDiff()) rtol = 1.0e-8
end

const _NL715_CH = Lux.Chain(Lux.Dense(6 => 3, tanh), Lux.Dense(3 => 1))

@testset "Enzyme smoke: SAEM and MCEM M-step for network weights (rev) (#715)" begin
    rng = Xoshiro(5)
    embs = [randn(rng, 6) for _ in 1:12]
    df = DataFrame(
        ID = repeat(1:12, inner = 4), t = repeat(1.0:4, 12),
        y = 1 .+ 0.5 .* randn(rng, 48), emb = repeat(embs, inner = 4)
    )
    m = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.0)
            σ = RealNumber(0.3; scale = :log)
            ω = RealNumber(0.5; scale = :log)
            ζ = NNParameters(_NL715_CH; function_name = :HEAD, seed = 0)
        end
        @covariates begin
            t = Covariate()
            emb = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ + HEAD(emb, ζ)[1], ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    AF, AE = NoLimits.Optimization.AutoForwardDiff(), NoLimits.Optimization.AutoEnzyme()

    # The Q1 M-step objective, differentiated the way OptimizationBase does (objective
    # passed as `Const`), equals the ForwardDiff gradient.
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm)
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θt = NoLimits.get_transform(fe)(get_θ0_untransformed(fe))
    ax = getaxes(θt)
    names = collect(keys(ax[1]))
    bch = [[randn(Xoshiro(bi + c), max(info.n_b, 1)) for c in 1:2] for (bi, info) in enumerate(infos)]
    obj = NoLimits._SAEMQ1Objective(
        z -> ComponentArray(θt .+ z, ax), NoLimits.get_inverse_transform(fe), θt, ax, names,
        dm, infos, cc, llc, bch, 2, nothing, nothing, NamedTuple(), NoLimits.EnsembleSerial(),
        nothing, nothing, true, NamedTuple(), nothing, NoLimits._SAEMMStepCurvature(),
        (θ = Ref{Union{Nothing, Vector{Float64}}}(nothing), obj = Ref(NaN)), false, nothing
    )
    z0 = 0.1 .* randn(Xoshiro(3), length(θt))
    OB = NoLimits.Optimization.OptimizationBase
    AEn = NoLimits.SAEM(; adtype = AE).adtype   # runtime activity, as in a fit
    inst = OB.instantiate_function(NoLimits._mstep_plain_optf(obj, AEn), z0, AEn, nothing; g = true)
    g_en = zeros(length(z0))
    inst.grad(g_en, z0)
    g_fd = ForwardDiff.gradient(z -> obj(z, nothing), z0)
    @test all(isfinite, g_fd) && norm(g_fd) > 0
    @test g_en ≈ g_fd rtol = 1.0e-10

    # Short fits: every free parameter except σ (closed form) is on the numeric Q2 M-step,
    # which uses the plain optimizer for both backends, so the fits agree closely.
    tr(r) = collect(get_params(r; scale = :transformed))
    θ0 = collect(θt)
    for est in (
            adt -> NoLimits.SAEM(; adtype = adt, maxiters = 9, progress = false, louis = false),
            adt -> NoLimits.MCEM(; adtype = adt, maxiters = 2, progress = false, louis = false),
        )
        r_fd = fit_model(dm, est(AF); rng = Xoshiro(1))
        r_en = fit_model(dm, est(AE); rng = Xoshiro(1))
        @test tr(r_en) ≈ tr(r_fd) rtol = 1.0e-6
        @test maximum(abs, tr(r_en)[4:end] .- θ0[4:end]) > 1.0e-3   # network weights moved
    end
end

# #432: a non-const global named like a covariate (seeded into the RE builder before the fix)
_nl432_w = [0.0]

@testset "Enzyme smoke: constant covariates in VEM and threaded MLE (#432)" begin
    rng = Xoshiro(2)
    ID = repeat(1:8, inner = 5)
    tt = repeat(Float64.(1:5), 8)
    w = 0.5 .+ 0.1 .* ID
    df = DataFrame(; ID, t = tt, _nl432_w = w, y = 1.0 .+ randn(rng, 8)[ID] .+ 0.3 .* tt .* w .+ 0.4 .* randn(rng, 40))
    ad = NoLimits.Optimization.AutoEnzyme(;
        mode = set_runtime_activity(Enzyme.Reverse), function_annotation = Enzyme.Duplicated
    )
    m = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            g = RealNumber(0.2)
            ω = RealNumber(0.6; scale = :log)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
            _nl432_w = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(g * _nl432_w, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η * _nl432_w * t, σ)
        end
    end
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    # Pooled: the plug-in η vectors come from a typed loop that walks the RE distributions
    # by position (#527; a closure capturing the element type and a runtime-Symbol RE
    # lookup made Enzyme fail)
    pooled(adt) = fit_model(
        dm, NoLimits.Pooled(; adtype = adt, optim_kwargs = (; maxiters = 30));
        serialization = NoLimits.EnsembleSerial()
    )
    pf, pe = pooled(NoLimits.Optimization.AutoForwardDiff()), pooled(NoLimits.Optimization.AutoEnzyme())
    @test collect(get_params(pe; scale = :transformed)) ≈
        collect(get_params(pf; scale = :transformed)) rtol = 1.0e-6

    fit(adt) = fit_model(
        dm, NoLimits.VEM(; adtype = adt, optim_kwargs = (; maxiters = 5)); rng = Xoshiro(1)
    )
    rf, re = fit(NoLimits.Optimization.AutoForwardDiff()), fit(ad)
    @test collect(get_params(re; scale = :transformed)) ≈
        collect(get_params(rf; scale = :transformed)) rtol = 1.0e-6

    m2 = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            b = RealNumber(0.2)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + b * t, σ)
        end
    end
    dm2 = DataModel(m2, df; primary_id = :ID, time_col = :t)
    ra = NoLimits.Optimization.AutoEnzyme(; mode = set_runtime_activity(Enzyme.Reverse))
    mle(ser) = fit_model(dm2, NoLimits.MLE(; adtype = ra, optim_kwargs = (; maxiters = 30)); serialization = ser)
    rt, rs = mle(NoLimits.EnsembleThreads()), mle(NoLimits.EnsembleSerial())
    @test collect(get_params(rt; scale = :transformed)) == collect(get_params(rs; scale = :transformed))

    # bare AutoEnzyme() is normalized to runtime activity (+ Duplicated for VEM)
    bare = NoLimits.Optimization.AutoEnzyme()
    @test NoLimits.MLE(; adtype = bare).adtype == ra
    @test NoLimits.VEM(; adtype = bare).adtype == ad
    fwd = NoLimits.Optimization.AutoEnzyme(; mode = Enzyme.Forward)
    @test NoLimits.MAP(; adtype = fwd).adtype === fwd
    rb = fit_model(dm2, NoLimits.MLE(; adtype = bare, optim_kwargs = (; maxiters = 30)))
    @test collect(get_params(rb; scale = :transformed)) == collect(get_params(rs; scale = :transformed))
    @test collect(get_params(fit(bare); scale = :transformed)) ≈
        collect(get_params(rf; scale = :transformed)) rtol = 1.0e-6

    # Laplace/FOCEI with the reverse-mode outer gradient (#709): same optimum as the default
    for M in (NoLimits.Laplace, NoLimits.FOCEI)
        rl = map((NoLimits.Optimization.AutoForwardDiff(), bare)) do adt
            fit_model(dm, M(; adtype = adt))
        end
        @test get_objective(rl[2]) ≈ get_objective(rl[1]) rtol = 1.0e-8
        @test collect(get_params(rl[2]; scale = :transformed)) ≈
            collect(get_params(rl[1]; scale = :transformed)) rtol = 1.0e-4
    end
end

@testset "Enzyme smoke: ODE state at a parameter-dependent time (rev) (#568)" begin
    # Logistic growth (numerical path only), read at t - τ exp(η): the solve also stops at
    # the parameter times. Before #568 the reverse gradient was biased in r (0.2-6 %) and,
    # with times on saved points (τ = 0.5, η = 0), lost most of the τ and η derivatives.
    m = @Model begin
        @fixedEffects begin
            r = RealNumber(0.8; scale = :log)
            τ = RealNumber(0.3)
            ω = RealNumber(0.4; scale = :log)
            σ = RealNumber(0.25; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ r * x1 * (1 - x1 / 10.0)
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t - τ * exp(η)), σ)
        end
    end
    m = set_solver_config(m; kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10))
    tt = [1.0, 1.5, 2.0, 2.5, 3.0]
    yy = [10.0 / (1 + 9.0 * exp(-0.75 * (s - 0.45))) + 0.2 * (-1)^i for (i, s) in enumerate(tt)]
    dm = DataModel(m, DataFrame(ID = 1, t = tt, y = yy); primary_id = :ID, time_col = :t)
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NoLimits.build_ll_cache(dm)
    info = batch_infos[1]
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    θ5 = copy(θ0)
    θ5.τ = 0.5
    rev = set_runtime_activity(Enzyme.Reverse)
    for (θu, b) in ((θ0, [0.2]), (θ5, [0.0]))
        fb = bv -> NoLimits._laplace_logf_batch_impl(dm, info, θu, bv, const_cache, ll_cache)
        # θ through the conditional likelihood (Enzyme cannot type the RE prior term)
        ηb = ComponentArray(η = b[1])
        fθ = v -> NoLimits._loglikelihood_individual(dm, 1, ComponentArray(v, getaxes(θu)), ηb, ll_cache)
        @test collect(Enzyme.gradient(rev, Const(fb), copy(b))[1]) ≈ ForwardDiff.gradient(fb, b) rtol = 1.0e-6
        v = collect(θu)
        @test collect(Enzyme.gradient(rev, Const(fθ), copy(v))[1]) ≈ ForwardDiff.gradient(fθ, v) rtol = 1.0e-6
    end

    # the fit-time check no longer refuses the numerical path (VEM differentiates the joint
    # objective by `adtype`)
    ad = NoLimits.Optimization.AutoEnzyme(;
        mode = rev, function_annotation = Enzyme.Duplicated
    )
    fit(adt) = fit_model(
        dm, NoLimits.VEM(; adtype = adt, optim_kwargs = (; maxiters = 5)); rng = Xoshiro(1)
    )
    rf, re = fit(NoLimits.Optimization.AutoForwardDiff()), fit(ad)
    @test collect(get_params(re; scale = :transformed)) ≈
        collect(get_params(rf; scale = :transformed)) rtol = 1.0e-5
end

# Returns 2 W'x on views of the flat weights and W'x on owned arrays, so the gradient shows
# which arrays the layers received.
struct _EnzOwnedProbe <: Lux.AbstractLuxLayer end
Lux.initialparameters(::Random.AbstractRNG, ::_EnzOwnedProbe) = (; weight = ones(2, 1))
(::_EnzOwnedProbe)(x, ps, st) = ((ps.weight isa Array ? 1.0 : 2.0) .* (ps.weight' * x), st)

@testset "Enzyme smoke: Lux network in threaded VEM reverse (#375, #708)" begin
    # Outside Enzyme the layers read views of the flat weights; under Enzyme owned arrays
    fe = @fixedEffects begin
        ζ = NNParameters(Chain(_EnzOwnedProbe()); function_name = :NNP)
    end
    nnp = get_model_funs(fe).NNP
    xp, wp = [0.3, -0.7], [1.5, 2.0]
    @test nnp(xp, wp)[1] == 2 * (wp' * xp)
    gp = Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Const(w -> nnp(xp, w)[1]), wp)[1]
    @test gp == xp

    rng = Xoshiro(3)
    N = 12
    ID = repeat(1:N, inner = 4)
    tt = repeat([0.25, 0.5, 0.75, 1.0], N)
    w = rand(rng, N)[ID]
    df = DataFrame(; ID, t = tt, w, y = sin.(2 .* tt) .+ w .+ 0.3 .* randn(rng, N)[ID] .+ 0.1 .* randn(rng, 4N))
    chain = Chain(Dense(2, 4, tanh), Dense(4, 1))
    m = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.3; scale = :log)
            ω = RealNumber(0.5; scale = :log)
            ζ = NNParameters(chain; function_name = :NN, seed = 1)
        end
        @covariates begin
            t = Covariate()
            w = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(NN([w, 0.0], ζ)[1], ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(NN([t, η], ζ)[1], σ)
        end
    end
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    ad = NoLimits.Optimization.AutoEnzyme(;
        mode = set_runtime_activity(Enzyme.Reverse), function_annotation = Enzyme.Duplicated
    )
    P(adt, ser) = collect(
        get_params(
            fit_model(dm, NoLimits.VEM(; adtype = adt, optim_kwargs = (; maxiters = 5)); rng = Xoshiro(1), serialization = ser);
            scale = :transformed
        )
    )
    Threads.nthreads() > 1 || @info "Lux threaded VEM test runs on one thread; start Julia with --threads=4 to test the threaded reverse pass."
    ps = P(ad, NoLimits.EnsembleSerial())
    @test ps ≈ P(NoLimits.Optimization.AutoForwardDiff(), NoLimits.EnsembleSerial()) rtol = 1.0e-6
    # repeated threaded fits (value-only passes threaded, reverse passes serial, #375)
    @test all(_ -> P(ad, NoLimits.EnsembleThreads()) == ps, 1:5)
end

const _NL709_CALLS = Threads.Atomic{Int}(0)
_nl709_count(x) = (Threads.atomic_add!(_NL709_CALLS, 1); x)

# Optimizer that records value and gradient near the start of each solve, and the network
# calls of one evaluation.
struct _GradTap
    g::Vector{Vector{Float64}}
    calls::Vector{Int}
end
for f in (:supports_opt_cache_interface, :has_init, :requiresgradient, :allowsfg, :allowsbounds, :allowscallback)
    @eval NoLimits.SciMLBase.$f(::_GradTap) = true
end
function NoLimits.SciMLBase.__solve(cache::NoLimits.Optimization.OptimizationBase.OptimizationCache{O}) where {O <: _GradTap}
    o = cache.opt
    u = cache.u0 .+ 0.05 .* cos.(eachindex(cache.u0))
    G = similar(u)
    n = _NL709_CALLS[]
    v = cache.f.fg(G, u)
    push!(o.calls, _NL709_CALLS[] - n)
    push!(o.g, vcat(v, G))
    return NoLimits.SciMLBase.build_solution(cache, o, u, v)
end

# Gradients of the fits `fit(adtype, optimizer)`: split (#406) ≈ unsplit ≈ ForwardDiff.
# `split = false`: a fit the split does not apply to, same gradients and calls.
function _nl406_check(fit, dm; split = true)
    AF, AE = NoLimits.Optimization.AutoForwardDiff(), NoLimits.Optimization.AutoEnzyme()
    run(ad) = (o = _GradTap(Vector{Float64}[], Int[]); fit(ad, o); o)
    s = run(AE)
    @test !any(k -> k[1] === typeof(dm) && k[3] === :split, NoLimits._REV_FAILED)
    NoLimits._XSPLIT[] = false
    u = try
        run(AE)
    finally
        NoLimits._XSPLIT[] = true
    end
    f = run(AF)
    @test length(s.g) == length(u.g) == length(f.g) > 0
    @test all(g -> all(isfinite, g) && norm(g) > 0, f.g)
    @test all(isapprox(a, b; rtol = 1.0e-8) for (a, b) in zip(s.g, u.g))
    @test all(isapprox(a, b; rtol = 1.0e-8) for (a, b) in zip(s.g, f.g))
    # (an M-step solve over few parameters keeps the plain reverse pass)
    @test split ? all(s.calls .<= u.calls) && any(s.calls .< u.calls) : s.calls == u.calls
    return nothing
end

@testset "Enzyme smoke: RE-free Lux calls in @formulas, batched per row (#406)" begin
    w64 = (init_weight = (r, d...) -> Lux.glorot_uniform(r, Float64, d...), init_bias = (r, d...) -> zeros(Float64, d...))
    chain = Chain(WrappedFunction(_nl709_count), Dense(3 => 12, tanh; w64...), Dense(12 => 1; w64...))
    m = @Model begin
        @fixedEffects begin
            ζ = NNParameters(chain; function_name = :NNB, seed = 1)
            ω = RealNumber(0.4; scale = :log)
            τ = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
            c = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.3 * NNB(c, ζ)[1], ω); column = :ID)
            s = RandomEffect(Normal(0.0, τ); column = :SITE)
        end
        @formulas begin
            y ~ Normal(NNB(z, ζ)[1] + 0.5 * NNB(c, ζ)[1] + η + s, σ)
        end
    end
    rng = Xoshiro(5)
    df = DataFrame(ID = repeat(1:6, inner = 4), t = repeat([0.0, 1.0, 2.0, 3.0], 6), SITE = repeat(["a", "b", "c"], inner = 8))
    df.z = [randn(rng, 3) for _ in 1:24]
    df.c = [randn(rng, 3) for _ in df.ID]
    for i in 1:6
        df.c[df.ID .== i] .= Ref(df.c[findfirst(==(i), df.ID)])
    end
    df.y = randn(rng, 24)
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    @test all(NoLimits.build_ll_cache(dm).rowbatch_ok)
    rev = set_runtime_activity(Enzyme.Reverse)
    # the conditional log-likelihood (the MLE/Pooled path), row stacks inside the reverse pass
    lc = NoLimits.build_ll_cache(dm)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    ηs = [ComponentArray(η = 0.1 * i, s = 0.0) for i in 1:6]
    fθ = v -> sum(NoLimits._loglikelihood_individual(dm, i, ComponentArray(v, getaxes(θ0)), ηs[i], lc) for i in 1:6)
    v0 = collect(θ0)
    @test collect(Enzyme.gradient(rev, Const(fθ), copy(v0))[1]) ≈ ForwardDiff.gradient(fθ, v0) rtol = 1.0e-8
    ad = NoLimits.Optimization.AutoEnzyme(; mode = rev, function_annotation = Enzyme.Duplicated)
    vem(adt, ser) = fit_model(
        dm, NoLimits.VEM(; n_is = 0, adtype = adt, optim_kwargs = (; maxiters = 10));
        rng = Xoshiro(1), serialization = ser
    )
    v_fd = vem(NoLimits.Optimization.AutoForwardDiff(), NoLimits.EnsembleThreads())
    v_en = vem(ad, NoLimits.EnsembleThreads())
    v_es = vem(ad, NoLimits.EnsembleSerial())
    @test collect(get_params(v_en; scale = :transformed)) ≈
        collect(get_params(v_fd; scale = :transformed)) rtol = 1.0e-5
    @test collect(get_params(v_en; scale = :transformed)) == collect(get_params(v_es; scale = :transformed))
    # Under Enzyme's default strict aliasing: the stacked table stays out of the reverse pass and
    # is differentiated by the chain-rule split
    Enzyme.API.strictAliasing!(true)
    try
        df.w = repeat(1.0 .+ (1:3) ./ 3, inner = 8)
        dmw = DataModel(m, df; primary_id = :ID, time_col = :t, weights = :w, likelihood_weights = :w)
        em = (; progress = false, louis = false, builtin_stats = :none)
        wvem(a, o; k...) = fit_model(dmw, NoLimits.VEM(; optimizer = o, adtype = a, n_is = 0, refine = false); rng = Xoshiro(1), k...)
        _nl406_check(wvem, dmw)
        # fixed levels evaluate the network directly, next to the table
        _nl406_check(dmw) do a, o
            wvem(a, o; constants = (; τ = 0.4), penalty = (; ζ = 0.1), constants_re = (; s = (; a = 0.2)))
        end
        for mk in (
                (a, o) -> NoLimits.Pooled(; optimizer = o, adtype = a),
                (a, o) -> NoLimits.MCEM(; optimizer = o, adtype = a, maxiters = 2, em...),
                (a, o) -> NoLimits.SAEM(; optimizer = o, adtype = a, maxiters = 8, em...),
            )
            _nl406_check((a, o) -> fit_model(dmw, mk(a, o); rng = Xoshiro(1)), dmw)
        end
        for mk in (
                a -> NoLimits.Pooled(; adtype = a, optim_kwargs = (; maxiters = 10)),
                a -> NoLimits.MCEM(; adtype = a, maxiters = 3),
            )
            r_en = fit_model(dm, mk(ad); rng = Xoshiro(1))
            r_fd = fit_model(dm, mk(NoLimits.Optimization.AutoForwardDiff()); rng = Xoshiro(1))
            @test get_objective(r_en) ≈ get_objective(r_fd) rtol = 1.0e-6
        end
    finally
        Enzyme.API.strictAliasing!(false)
    end
end

@testset "Enzyme smoke: Laplace and FOCEI reverse-mode outer gradient (#709)" begin
    rng = Xoshiro(709)
    N = 6
    df = DataFrame(
        ID = repeat(1:N, inner = 4), t = repeat(1.0:4.0, N), y = randn(rng, 4N),
        x1 = repeat(randn(rng, N), inner = 4), x2 = repeat(randn(rng, N), inner = 4)
    )
    # 513 weights: the forward-mode θ pass runs the network about 43 times per individual
    chain = Lux.Chain(Lux.WrappedFunction(_nl709_count), Lux.Dense(2, 128, tanh), Lux.Dense(128, 1))
    m = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.1)
            ω1 = RealNumber(0.5; scale = :log)
            ω2 = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.5; scale = :log)
            ζ = NNParameters(chain; function_name = :NN709, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:x1, :x2])
        end
        @randomEffects begin
            η1 = RandomEffect(Normal(μ + NN709([x.x1, x.x2], ζ)[1], ω1); column = :ID)
            η2 = RandomEffect(Normal(0.0, ω2); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(0.3 * η1) + μ * η2 * t / 4 + η1 * η2, σ)
        end
    end
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    θ = get_params(dm; scale = :untransformed)
    fd = NoLimits.Optimization.AutoForwardDiff()
    ae = NoLimits.Optimization.AutoEnzyme()
    for mk in (ad -> NoLimits.Laplace(; adtype = ad), ad -> NoLimits.FOCEI(; adtype = ad))
        v0, g0 = NoLimits.objective_and_gradient(mk(fd), dm, θ)
        v1, g1 = NoLimits.objective_and_gradient(mk(ae), dm, θ)
        @test v1 == v0
        @test collect(g1) ≈ collect(g0) rtol = 1.0e-8
        _, gs = NoLimits.objective_and_gradient(mk(ae), dm, θ; serialization = NoLimits.EnsembleSerial())
        @test collect(gs) == collect(g1)
        calls = map((fd, ae)) do ad
            _NL709_CALLS[] = 0
            NoLimits.objective_and_gradient(mk(ad), dm, θ)
            _NL709_CALLS[]
        end
        @test 3 * calls[2] < calls[1]
    end
    # Enzyme cannot differentiate this prior: one warning, then the forward-mode gradient
    m2 = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.1)
            ω = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ + 0.5 * sin(3μ), ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(0.3 * η) + μ, σ)
        end
    end
    dm2 = DataModel(m2, df; primary_id = :ID, time_col = :t)
    θ2 = get_params(dm2; scale = :untransformed)
    _, g0 = NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = fd), dm2, θ2)
    _, g1 = @test_logs (:warn, r"Reverse mode could not") match_mode = :any NoLimits.objective_and_gradient(
        NoLimits.Laplace(; adtype = ae), dm2, θ2
    )
    @test collect(g1) == collect(g0)
    # The failure is remembered: no second compile and no second warning
    logs, (_, g2) = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
        NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = ae), dm2, θ2)
    end
    @test !any(l -> occursin("Reverse mode could not", string(l.message)), logs)
    @test collect(g2) == collect(g0)
end

@testset "Enzyme smoke: Laplace full reverse-mode gradient for networks in @formulas (#709)" begin
    rng = Xoshiro(7091)
    N = 6
    fd = NoLimits.Optimization.AutoForwardDiff()
    ae = NoLimits.Optimization.AutoEnzyme()
    dfr = DataFrame(
        ID = repeat(1:N, inner = 6), t = repeat(1.0:6.0, N), y = randn(rng, 6N),
        x1 = randn(rng, 6N), x2 = randn(rng, 6N)
    )
    df8 = DataFrame(ID = repeat(1:N, inner = 3), t = repeat(1.0:3.0, N))
    df8.y = [randn(rng, 6) for _ in 1:(3N)]
    # 513, 1281 and 3078 weights, so that forward mode runs each network many times
    head = Lux.Chain(Lux.WrappedFunction(_nl709_count), Lux.Dense(2, 128, tanh), Lux.Dense(128, 1))
    dec = Lux.Chain(Lux.WrappedFunction(_nl709_count), Lux.Dense(3, 256, tanh), Lux.Dense(256, 1))
    dec8 = Lux.Chain(Lux.WrappedFunction(_nl709_count), Lux.Dense(9, 192, tanh), Lux.Dense(192, 6))
    # a head on per-row covariates
    m3 = @Model begin
        @fixedEffects begin
            ω = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.5; scale = :log)
            ζ = NNParameters(head; function_name = :NN709h, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            x1 = Covariate()
            x2 = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + NN709h([x1, x2], ζ)[1], σ)
        end
    end
    # a decoder on two scalar random effects
    m4 = @Model begin
        @fixedEffects begin
            ω1 = RealNumber(0.5; scale = :log)
            ω2 = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.5; scale = :log)
            ζ = NNParameters(dec; function_name = :NN709d, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            x1 = Covariate()
        end
        @randomEffects begin
            η1 = RandomEffect(Normal(0.0, ω1); column = :ID)
            η2 = RandomEffect(Normal(0.0, ω2); column = :ID)
        end
        @formulas begin
            y ~ Normal(NN709d([η1, η2, x1], ζ)[1], σ)
        end
    end
    # a decoder on an 8-dimensional latent, vector outcome
    m8 = @Model begin
        @fixedEffects begin
            ω = RealNumber(0.7; scale = :log)
            σ = RealNumber(0.5; scale = :log)
            ζ = NNParameters(dec8; function_name = :NN709v, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            z = RandomEffect(MvNormal(zeros(8), ω^2 * I); column = :ID)
        end
        @formulas begin
            y ~ MvNormal(NN709v(vcat(z, t), ζ), σ^2 * I)
        end
    end
    # `vcat` of a random effect (dual) with a Float64 covariate and an Int: Enzyme's own rule
    # threw for the first and dropped the gradient for the second
    decc = Lux.Chain(Lux.WrappedFunction(_nl709_count), Lux.Dense(2, 256, tanh), Lux.Dense(256, 1))
    mc = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            ω = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.5; scale = :log)
            ζ = NNParameters(decc; function_name = :NN709c, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            x1 = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(NN709c(vcat(η + a, x1), ζ)[1] + NN709c(vcat(η + a, 1), ζ)[1], σ)
        end
    end
    # Enzyme's default aliasing: all of θ in reverse mode, network calls do not grow with
    # the number of weights
    Enzyme.API.strictAliasing!(true)
    try
        for (name, mm, dd, k) in (
                (:m3, m3, dfr, 1), (:m4, m4, dfr, 3), (:m8, m8, df8, 2), (:mc, mc, dfr, 1),
            )
            dmm = DataModel(mm, dd; primary_id = :ID, time_col = :t)
            θm = get_params(dmm; scale = :untransformed)
            v0, g0 = NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = fd), dmm, θm)
            # Enzyme's own compile-time warnings are allowed, the fallback warning is not
            logs, (v1, g1) = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
                NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = ae), dmm, θm)
            end
            @test !any(l -> occursin("Reverse mode could not", string(l.message)), logs)
            @test !any(k -> k[1] === typeof(dmm) && k[3], NoLimits._REV_FAILED)
            @test v1 == v0
            @test collect(g1) ≈ collect(g0) rtol = 1.0e-8
            _, gs = NoLimits.objective_and_gradient(
                NoLimits.Laplace(; adtype = ae), dmm, θm; serialization = NoLimits.EnsembleSerial()
            )
            @test collect(gs) == collect(g1)
            calls = map((fd, ae)) do ad
                _NL709_CALLS[] = 0
                NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = ad), dmm, θm)
                _NL709_CALLS[]
            end
            @info "#709 network calls (ForwardDiff, Enzyme)" name calls
            # the inner mode solve dominates the reverse-mode count; for m3 forward mode
            # stacks the RE-free head across individuals and splits its weights (#406)
            @test k * calls[2] < calls[1]
        end
    finally
        Enzyme.API.strictAliasing!(false)
    end
    # Under this file's strictAliasing!(false) Enzyme may fail on a decoder (it did on m4 in
    # a fresh process). Then: one warning, θ in @formulas in the forward pass, and the
    # failure is not compiled again. A new model type, so nothing is reused from above.
    m5 = @Model begin
        @fixedEffects begin
            ω1 = RealNumber(0.5; scale = :log)
            ω2 = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.5; scale = :log)
            ζ = NNParameters(dec; function_name = :NN709e, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            x1 = Covariate()
        end
        @randomEffects begin
            η1 = RandomEffect(Normal(0.0, ω1); column = :ID)
            η2 = RandomEffect(Normal(0.0, ω2); column = :ID)
        end
        @formulas begin
            y ~ Normal(NN709e([η1, η2, x1], ζ)[1], σ)
        end
    end
    dm5 = DataModel(m5, dfr; primary_id = :ID, time_col = :t)
    θ5 = get_params(dm5; scale = :untransformed)
    _, g5 = NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = fd), dm5, θ5)
    logs, (_, g1) = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
        NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = ae), dm5, θ5)
    end
    @test collect(g1) ≈ collect(g5) rtol = 1.0e-8
    @test !any(l -> occursin("forward-mode gradient is used", string(l.message)), logs)
    fellback = any(l -> occursin("could not differentiate the observation model", string(l.message)), logs)
    @test fellback == any(k -> k[1] === typeof(dm5) && k[3], NoLimits._REV_FAILED)
    if fellback
        t2 = @elapsed logs, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
            NoLimits.objective_and_gradient(NoLimits.Laplace(; adtype = ae), dm5, θ5)
        end
        @test !any(l -> occursin("Reverse mode could not", string(l.message)), logs)
        @info "#709 call after the split fallback" t2
    end
    @info "#709 full pass under strictAliasing!(false)" fellback
end

@testset "Enzyme smoke: MLE and MAP with precision = Float32 (rev) (#412)" begin
    m = @Model begin
        @fixedEffects begin
            ζ = NNParameters(
                Chain(WrappedFunction(_nl709_count), Dense(2 => 16, tanh), Dense(16 => 1)); function_name = :NNF,
                prior = fill(Normal(0.0, 2.0), 65)
            )
            σ = RealNumber(0.3; scale = :log, prior = LogNormal(-1.0, 1.0))
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @formulas begin
            y ~ Normal(NNF([t, x], ζ)[1], σ)
        end
    end
    df = DataFrame(ID = repeat(1:6, inner = 4), t = repeat([0.0, 0.5, 1.0, 1.5], 6), x = [sin(0.7 * i) for i in 1:24])
    df.y = tanh.(df.t .- df.x) .+ 0.05 .* cos.(1:24)
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    # this model fails Enzyme type analysis without strict aliasing, in Float64 as well
    Enzyme.API.strictAliasing!(true)
    try
        for method in (NoLimits.MLE, NoLimits.MAP)
            fit(adt) = fit_model(dm, method(; adtype = adt, optim_kwargs = (; maxiters = 5)); precision = Float32, float32_polish = false)
            r = fit(NoLimits.Optimization.AutoEnzyme())
            r_fd = fit(NoLimits.Optimization.AutoForwardDiff())
            @test eltype(NoLimits.get_raw(r).minimizer) === Float64   # Enzyme: Float64 iterate (#412)
            @test eltype(NoLimits.get_raw(r_fd).minimizer) === Float32   # ForwardDiff: Float32 iterate
            @test collect(NoLimits.get_raw(r).minimizer) ≈ collect(NoLimits.get_raw(r_fd).minimizer) rtol = 1.0e-3
            @test isfinite(get_objective(r))
        end

        # Float64: chain-rule split of the stacked calls (#406)
        df.w = repeat(1.0 .+ (1:6) ./ 6, inner = 4)
        dmw = DataModel(m, df; primary_id = :ID, time_col = :t, weights = :w)
        _nl406_check((a, o) -> fit_model(dm, NoLimits.MLE(; optimizer = o, adtype = a)), dm)
        _nl406_check(dmw) do a, o
            fit_model(dmw, NoLimits.MAP(; optimizer = o, adtype = a); constants = (; σ = 0.2), penalty = (; ζ = 0.1))
        end
        _nl406_check(dmw) do a, o
            fit_model(dmw, NoLimits.MiniBatch(NoLimits.MLE(; adtype = a); schedule = 3, optimizer = o); rng = Xoshiro(1))
        end
        # a network input that depends on a fixed effect: not split
        mθ = @Model begin
            @fixedEffects begin
                ζ = NNParameters(Chain(WrappedFunction(_nl709_count), Dense(2 => 16, tanh), Dense(16 => 1)); function_name = :NNF)
                a = RealNumber(0.8)
                σ = RealNumber(0.3; scale = :log)
            end
            @covariates begin
                t = Covariate()
                x = Covariate()
            end
            @formulas begin
                y ~ Normal(NNF([t, a * x], ζ)[1], σ)
            end
        end
        dmθ = DataModel(mθ, df; primary_id = :ID, time_col = :t)
        _nl406_check((a, o) -> fit_model(dmθ, NoLimits.MLE(; optimizer = o, adtype = a)), dmθ; split = false)
    finally
        Enzyme.API.strictAliasing!(false)
    end
end

@testset "Enzyme smoke: Pooled with precision = Float32 (rev) (#412)" begin
    m = @Model begin
        @fixedEffects begin
            ζ = NNParameters(Chain(Dense(2 => 4, tanh), Dense(4 => 1)); function_name = :NNF)
            μ = RealNumber(0.1)
            ω = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(NNF([t, x], ζ)[1] + η, σ)
        end
    end
    df = DataFrame(ID = repeat(1:6, inner = 4), t = repeat([0.0, 0.5, 1.0, 1.5], 6), x = [sin(0.7 * i) for i in 1:24])
    df.y = tanh.(df.t .- df.x) .+ 0.05 .* cos.(1:24)
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    Enzyme.API.strictAliasing!(true)
    try
        fit(adt) = fit_model(dm, NoLimits.Pooled(; adtype = adt, optim_kwargs = (; maxiters = 5)); precision = Float32, float32_polish = false)
        r = fit(NoLimits.Optimization.AutoEnzyme())
        r_fd = fit(NoLimits.Optimization.AutoForwardDiff())
        @test collect(NoLimits.get_params(r; scale = :untransformed)) ≈
            collect(NoLimits.get_params(r_fd; scale = :untransformed)) rtol = 1.0e-3
        @test isfinite(get_objective(r))
    finally
        Enzyme.API.strictAliasing!(false)
    end
end

# Gradient of the log-likelihood with Enzyme against ForwardDiff, under both aliasing settings:
# models with a @DifferentialEquation block need the setting `false`, all others run with the default.
function _smoke_ll_gradients(model, df; modes = (Enzyme.Reverse,))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cache = NoLimits.build_ll_cache(dm)
    fe = dm.model.fixed.fixed
    θt = get_θ0_transformed(fe)
    ax, inv = getaxes(θt), get_inverse_transform(fe)
    x0 = collect(θt) .+ 0.05
    f(v) = NoLimits.loglikelihood(
        dm, inv(ComponentArray(v, ax)), ComponentArray(); cache = cache, serialization = NoLimits.EnsembleSerial()
    )
    g0 = ForwardDiff.gradient(f, x0)
    @test all(isfinite, g0)
    for strict in (true, false), mode in modes
        Enzyme.API.strictAliasing!(strict)
        try
            g = collect(Enzyme.gradient(set_runtime_activity(mode), Const(_SmokeStrictTag{strict}(f)), copy(x0))[1])
            @test g ≈ g0 rtol = 1.0e-8
        finally
            Enzyme.API.strictAliasing!(false)
        end
    end
    return dm
end

const _SMOKE_ROWS = (;
    ID = repeat(1:2, inner = 4), t = repeat([0.0, 1.0, 2.0, 3.5], 2),
    n = [2, 0, 1, 3, 0, 1, 2, 4], b = [1, 0, 1, 1, 0, 1, 1, 0],
    w = [0.8, 1.7, 0.4, 2.1, 0.6, 1.1, 0.9, 1.5], y = [0.2, 1.1, -0.4, 0.9, 1.5, 0.3, -0.8, 0.6],
)

@testset "Enzyme smoke: outcomes with the same parameter in all rows (rev)" begin
    # The gradient had lost rows, and the fit stayed at its start values.
    counts = @Model begin
        @fixedEffects begin
            p = RealNumber(0.3, scale = :logit)
            a = RealNumber(0.7)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            b ~ Bernoulli(p)
            n ~ Poisson(exp(a))
        end
    end
    df = DataFrame(_SMOKE_ROWS)
    allowmissing!(df, :b)
    df.b[[2, 5]] .= missing
    dm = _smoke_ll_gradients(counts, df)
    res = fit_model(dm, NoLimits.MLE(; adtype = NoLimits.Optimization.AutoEnzyme()))
    θ = get_params(res; scale = :untransformed)
    @test θ.p ≈ 5 / 6 atol = 1.0e-3
    @test θ.a ≈ log(13 / 8) atol = 1.0e-3
    alone = @Model counts begin
        @formulas begin
            w ~ Weibull(exp(a), 1 + p)
        end
    end
    _smoke_ll_gradients(alone, DataFrame(_SMOKE_ROWS))
end

@testset "Enzyme smoke: CAR1 and recursions over the rows (fwd + rev)" begin
    # Both modes were wrong under the setting that models with an ODE need.
    car1 = @Model begin
        @fixedEffects begin
            a = RealNumber(0.4)
            σ = RealNumber(0.8, scale = :log)
            τ = RealNumber(1.4, scale = :log)
            p = RealNumber(0.3, scale = :logit)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ CAR1(a, σ, τ, t; noise = 0.3)
            b ~ Bernoulli(p)
        end
    end
    _smoke_ll_gradients(car1, DataFrame(_SMOKE_ROWS); modes = (Enzyme.Forward, Enzyme.Reverse))
    recursion = @Model begin
        @helpers begin
            recursion_start(pre, cc) = (x = 0.5, v = [1.0, 1.0])
            recursion_update(s, pre, cc, row_prev, y_prev, row) = (x = 0.3 * pre.c + 0.1 * s.v[1], v = [s.v[2], pre.c])
        end
        @fixedEffects begin
            p = RealNumber(0.3, scale = :logit)
            a = RealNumber(0.7)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
            v = Covariate()
        end
        @preDifferentialEquation begin
            c = a
        end
        @formulas begin
            b ~ Bernoulli(p * x)
        end
    end
    _smoke_ll_gradients(recursion, DataFrame(; _SMOKE_ROWS..., x = 0.0, v = 0.0))
end

@testset "Enzyme smoke: mixtures, censored and truncated outcomes (rev)" begin
    # A mixture ended the process, a censored Gamma had a wrong derivative in its shape, also at
    # an integer, and a bound at Inf or at the edge of the support gave NaN.
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(1.95)
            s = RealNumber(0.8, scale = :log)
            p = RealNumber(0.3, scale = :logit)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            n ~ MixtureModel([Geometric(p), Geometric(0.6)], [0.4, 0.6])
            w ~ censored(Gamma(k, s), 0.9, 1.6)
        end
    end
    df = DataFrame(_SMOKE_ROWS)
    df.w = clamp.(df.w, 0.9, 1.6)
    _smoke_ll_gradients(model, df)
    truncations = @Model model begin
        @formulas begin
            y ~ truncated(Normal(k, s), -2.0, Inf)
            w ~ truncated(LogNormal(k, s), 0.0, 3.0)
        end
    end
    _smoke_ll_gradients(truncations, DataFrame(_SMOKE_ROWS))
end
