using Test
import Turing
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using OrdinaryDiffEq
using ForwardDiff

# x(t) = t  (D(x) = k = 1, x0 = 0); crosses `level` at t = level.
function _crossing_model()
    return @Model begin
        @fixedEffects begin
            k = RealNumber(1.0)
            σ = RealNumber(0.2, scale = :log)
            level = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
        end
        @preDifferentialEquation begin
            thr = level
        end
        @DifferentialEquation begin
            D(x) ~ k
        end
        @initialDE begin
            x = 0.0
        end
        @formulas begin
            tc = crossing_time(:x, :thr)
            rv = crossing_rootval(:x, :thr)
            y ~ Normal(x(t), σ)
            zt ~ Normal(tc, 0.5)
            rz ~ Normal(rv, 0.5)
        end
    end
end

# ind 1 crosses within its horizon (t up to 2 > 1); ind 2 does not (t up to 0.5 < 1).
function _crossing_dm()
    df = DataFrame(
        ID = [1, 1, 1, 1, 1, 2, 2, 2],
        t = [0.0, 0.5, 1.0, 1.5, 2.0, 0.0, 0.25, 0.5],
        y = [0.0, 0.5, 1.0, 1.5, 2.0, 0.0, 0.25, 0.5],
        zt = [missing, missing, missing, missing, 1.0, missing, missing, 0.5],
        rz = [missing, missing, missing, missing, 0.0, missing, missing, 0.0]
    )
    return DataModel(_crossing_model(), df; primary_id = :ID, time_col = :t)
end

@testset "crossing_rootval values (fired vs non-fired)" begin
    dm = _crossing_dm()
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ηz = NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θ)

    accs = map(1:2) do i
        ind = dm.individuals[i]
        sol, comp = NoLimits._solve_dense_individual(dm, ind, θ, ηz[i])
        NoLimits._sol_accessors_with_crossings(dm.model, sol, comp, θ, ηz[i], ind.const_cov; tend = last(ind.tspan))
    end

    # ind 1 crosses at t = level = 1 → rootvalue 0
    @test isapprox(accs[1].tc, 1.0; atol = 1.0e-4)
    @test isapprox(accs[1].rv, 0.0; atol = 1.0e-8)

    # ind 2 never crosses within [0, 0.5] → tc falls back to the horizon (0.5),
    # rootvalue = x(0.5) - level = 0.5 - 1.0 = -0.5
    @test isapprox(accs[2].tc, 0.5; atol = 1.0e-4)
    @test isapprox(accs[2].rv, -0.5; atol = 1.0e-6)
end

# A bolus at t = 0.5 jumps x from 0.5 to 1.5 across the level: the crossing IS the jump,
# so both paths must report the dose time itself and not extrapolate off the smooth
# pre-jump interpolant (#308).
# central peaks at 6.7 and crosses 3 at t ≈ 0.374 and back near t ≈ 7, between the saved
# points 0 and 40: the rootvalue must be 0 in every saveat mode (F21). `rv2` has its
# horizon tmax = 0.2 before the crossing, so it is the shortfall central(0.2) - 3, and
# `tc2` with the same horizon counts the crossing as missed and returns tmax = 0.2.
function _excursion_dm(saveat_mode)
    m = @Model begin
        @fixedEffects begin
            ka = RealNumber(1.0)
            ke = RealNumber(0.2)
            level = RealNumber(3.0)
            σ = RealNumber(0.2, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @preDifferentialEquation begin
            thr = level
        end
        @DifferentialEquation begin
            D(depot) ~ -ka * depot
            D(central) ~ ka * depot - ke * central
        end
        @initialDE begin
            depot = 10.0
            central = 0.0
        end
        @formulas begin
            rv = crossing_rootval(:central, :thr)
            rv2 = crossing_rootval(:central, :thr; tmax = 0.2)
            tc2 = crossing_time(:central, :thr; tmax = 0.2)
            y ~ Normal(central(t), σ)
            rz ~ Normal(rv, 0.5)
            rz2 ~ Normal(rv2, 0.5)
            zt2 ~ Normal(tc2, 0.5)
        end
    end
    df = DataFrame(
        ID = [1, 1, 1], t = [0.0, 40.0, 50.0], y = [0.0, 0.5, 0.4],
        rz = [missing, missing, 0.0], rz2 = [missing, missing, 0.0], zt2 = [missing, missing, 0.0]
    )
    mm = set_solver_config(m; saveat_mode = saveat_mode, closed_form = :off)
    return DataModel(mm, df; primary_id = :ID, time_col = :t)
end

@testset "crossing_rootval uses the event callback and honours tmax" begin
    rv2_ref = 12.5 * (exp(-0.2 * 0.2) - exp(-0.2)) - 3.0
    dm = _excursion_dm(:dense)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    η = ComponentArray(NamedTuple())
    ind = dm.individuals[1]
    sol, comp = NoLimits._solve_dense_individual(dm, ind, θ, η)
    acc = NoLimits._sol_accessors_with_crossings(dm.model, sol, comp, θ, η, ind.const_cov; tend = last(ind.tspan))
    @test acc.rv == 0.0
    @test isapprox(acc.rv2, rv2_ref; atol = 1.0e-5)
    @test acc.tc2 == 0.2
    ll_ref = NoLimits.loglikelihood(dm, θ, η)
    @test isfinite(ll_ref)
    for sm in (:saveat, :auto)
        @test isapprox(NoLimits.loglikelihood(_excursion_dm(sm), θ, η), ll_ref; rtol = 1.0e-6)
    end
    resid = ll_ref - sum(logpdf.(Normal.(12.5 .* (exp.(-0.2 .* [0.0, 40.0, 50.0]) .- exp.(-[0.0, 40.0, 50.0])), 0.2), [0.0, 0.5, 0.4]))
    @test isapprox(resid, logpdf(Normal(0, 0.5), 0.0) + logpdf(Normal(rv2_ref, 0.5), 0.0) + logpdf(Normal(0.2, 0.5), 0.0); atol = 1.0e-4)
end

@testset "crossing at a coincident dose" begin
    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 0.5, 1.0, 2.0],
        y = [0.0, missing, 1.5, 2.5],
        zt = [missing, missing, missing, 0.5],
        rz = [missing, missing, missing, 0.0],
        EVID = [0, 1, 0, 0],
        AMT = [0.0, 1.0, 0.0, 0.0],
        RATE = zeros(4),
        CMT = [1, 1, 1, 1]
    )
    dm = DataModel(
        _crossing_model(), df; primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ηz = NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θ)
    ind = dm.individuals[1]
    pre = NoLimits.calculate_prede(dm.model, θ, ηz[1], ind.const_cov)
    cache = NoLimits._build_ll_cache_single(dm)
    acc_ll = NoLimits._ll_solve_de(dm, 1, θ, ηz[1], cache, pre)
    sol, comp = NoLimits._solve_dense_individual(dm, ind, θ, ηz[1])
    acc_pl = NoLimits._sol_accessors_with_crossings(
        dm.model, sol, comp, θ, ηz[1], ind.const_cov; tend = last(ind.tspan)
    )
    @test isapprox(acc_ll.tc, 0.5; atol = 1.0e-6)
    @test isapprox(acc_pl.tc, 0.5; atol = 1.0e-6)

    # Rosenbrock dense output joins the pre- and post-dose states, so the jump must not be
    # located on it; a reset back below the level must not hide the smooth crossing at 0.95
    # in the step that ends at the reset.
    df_reset = DataFrame(
        ID = [1, 1, 1], t = [0.0, 1.0, 2.0], y = [0.0, missing, -4.0],
        zt = [missing, missing, 0.95], rz = [missing, missing, 0.0],
        EVID = [0, 2, 0], AMT = [0.0, -5.0, 0.0], RATE = zeros(3), CMT = [1, 1, 1]
    )
    for alg in (nothing, Rodas5P())
        m = alg === nothing ? _crossing_model() : set_solver_config(_crossing_model(); alg = alg)
        for (d, lvl, tc_ref) in ((df, 1.0, 0.5), (df_reset, 0.95, 0.95))
            dmk = DataModel(
                m, d; primary_id = :ID, time_col = :t, evid_col = :EVID,
                amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
            )
            θk = get_θ0_untransformed(dmk.model.fixed.fixed)
            θk.level = lvl
            ηk = NoLimits._default_random_effects_from_dm(dmk, NamedTuple(), θk)
            indk = dmk.individuals[1]
            prek = NoLimits.calculate_prede(dmk.model, θk, ηk[1], indk.const_cov)
            acc = NoLimits._ll_solve_de(dmk, 1, θk, ηk[1], NoLimits._build_ll_cache_single(dmk), prek)
            @test isapprox(acc.tc, tc_ref; atol = 1.0e-6)
            @test acc.rv == 0.0
        end
    end
end

@testset "crossing_rootval likelihood is finite and AD-differentiable" begin
    dm = _crossing_dm()
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ηz = NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θ)

    ll = NoLimits.loglikelihood(dm, θ, ηz; serialization = NoLimits.EnsembleSerial())
    @test isfinite(ll)

    tr = get_transform(dm.model.fixed.fixed)
    itr = get_inverse_transform(dm.model.fixed.fixed)
    f = θt -> begin
        θu = itr(θt)
        η = NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θu)
        NoLimits.loglikelihood(dm, θu, η; serialization = NoLimits.EnsembleSerial())
    end
    g = ForwardDiff.gradient(f, tr(θ))
    @test all(isfinite, g)
    # the rootvalue term keeps a gradient w.r.t. the threshold for the non-firing cell
    @test abs(g.level) > 1.0e-8
end

@testset "crossing inside one solver step (#482)" begin
    # x = sin(t) exceeds 0.99 for 0.28 time units around t = π/2; a step can span it.
    f!(du, u, p, t) = (du[1] = u[2]; du[2] = -u[1])
    prob = ODEProblem(f!, [0.0, 1.0], (0.0, 10.0))
    c = 0.99
    fired = Ref(false)
    ref = Ref(0.0)
    cb = DiscreteCallback(
        NoLimits._CrossingCondition(1, c, fired), NoLimits._CrossingAffect(1, c, ref, fired);
        save_positions = (false, false)
    )
    sol = solve(prob, Tsit5(); dt = 1.0, adaptive = false, callback = cb)
    @test fired[]
    # coarse fixed steps: the root is only as accurate as the step interpolant
    @test isapprox(ref[], asin(c); atol = 1.0e-2)
    sol_d = solve(prob, Tsit5(); dt = 1.0, adaptive = false)
    @test isapprox(NoLimits._crossing_time_from_sol(sol_d, 1, c, 10.0), ref[]; atol = 1.0e-8)
    @test NoLimits._crossing_time_from_sol(sol_d, 1, 1.01, 10.0) == 10.0

    # A state starting exactly on the level has crossed at t0 in both directions.
    for v0 in (1.0, -1.0)
        prob0 = ODEProblem(f!, [0.0, v0], (0.0, 10.0))
        fired0 = Ref(false)
        ref0 = Ref(5.0)
        cb0 = DiscreteCallback(
            NoLimits._CrossingCondition(1, 0.0, fired0), NoLimits._CrossingAffect(1, 0.0, ref0, fired0);
            save_positions = (false, false)
        )
        solve(prob0, Tsit5(); callback = cb0)
        @test fired0[] && ref0[] == 0.0
        @test NoLimits._crossing_time_from_sol(solve(prob0, Tsit5()), 1, 0.0, 10.0) == 0.0
    end
end

@testset "crossing inside one solver step is ForwardDiff-exact (#482)" begin
    # Fixed steps of 0.07: the peak 6.69 near t = 0.1 lies inside the step (0.07, 0.14),
    # whose end points both stay below the level 6.6, so tc2 comes from the excursion path.
    dm0 = _excursion_dm(:dense)
    m = set_solver_config(
        dm0.model; saveat_mode = :dense, closed_form = :off, alg = Tsit5(),
        kwargs = (; dt = 0.07, adaptive = false)
    )
    dm = DataModel(m, dm0.df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    θ.ka = 20.0
    θ.ke = 4.0
    θ.level = 6.6
    η = ComponentArray(NamedTuple())
    ind = dm.individuals[1]
    sol, comp = NoLimits._solve_dense_individual(dm, ind, θ, η)
    acc = NoLimits._sol_accessors_with_crossings(dm.model, sol, comp, θ, η, ind.const_cov; tend = last(ind.tspan))
    @test maximum(u[2] for u in sol.u) < θ.level
    @test 0.07 < acc.tc2 < 0.14
    tr = get_transform(dm.model.fixed.fixed)
    itr = get_inverse_transform(dm.model.fixed.fixed)
    f = θt -> NoLimits.loglikelihood(dm, itr(θt), η; serialization = NoLimits.EnsembleSerial())
    x = tr(θ)
    g = ForwardDiff.gradient(f, x)
    gfd = map(eachindex(x)) do k
        e = zero(x)
        e[k] = 1.0e-6
        (f(x + e) - f(x - e)) / 2.0e-6
    end
    @test isapprox(collect(g), gfd; rtol = 1.0e-5)
    @test abs(g.level) > 1.0e-3
end

@testset "estimation and plotting crossing values agree" begin
    dm = _crossing_dm()
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ηz = NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θ)
    cache = NoLimits._build_ll_cache_single(dm)
    # x(0) = level: crossed at t0 for rising and falling states, rootvalue 0 (#482)
    for k in (1.0, -1.0)
        θ0 = copy(θ)
        θ0.k = k
        θ0.level = 0.0
        ind = dm.individuals[1]
        pre = NoLimits.calculate_prede(dm.model, θ0, ηz[1], ind.const_cov)
        acc_ll = NoLimits._ll_solve_de(dm, 1, θ0, ηz[1], cache, pre)
        sol, comp = NoLimits._solve_dense_individual(dm, ind, θ0, ηz[1])
        acc_pl = NoLimits._sol_accessors_with_crossings(dm.model, sol, comp, θ0, ηz[1], ind.const_cov; tend = last(ind.tspan))
        @test acc_ll.tc == 0.0 && acc_pl.tc == 0.0
        @test acc_ll.rv == 0.0 && acc_pl.rv == 0.0
    end
    for i in 1:2
        ind = dm.individuals[i]
        pre = NoLimits.calculate_prede(dm.model, θ, ηz[i], ind.const_cov)
        acc_ll = NoLimits._ll_solve_de(dm, i, θ, ηz[i], cache, pre)
        sol, comp = NoLimits._solve_dense_individual(dm, ind, θ, ηz[i])
        acc_pl = NoLimits._sol_accessors_with_crossings(
            dm.model, sol, comp, θ, ηz[i], ind.const_cov; tend = last(ind.tspan)
        )
        @test isapprox(acc_ll.tc, acc_pl.tc; atol = 1.0e-6)
        @test isapprox(acc_ll.rv, acc_pl.rv; atol = 1.0e-6)
    end
end

# A parameter lead x(t + τ) past the span end: output paths solve up to the time it needs,
# crossing nodes keep the horizon min(tmax, span end) of the likelihood (#567). x(t) = t, span
# (0, 3), level 3.5: crossed at 3.5 only in the extended solve, so tc = tmax, rv = x(3) - 3.5.
@testset "crossing nodes keep their horizon in extended output solves" begin
    m = @Model begin
        @fixedEffects begin
            k = RealNumber(1.0)
            τ = RealNumber(0.75)
            σ = RealNumber(0.2, scale = :log)
            level = RealNumber(3.5)
        end
        @covariates begin
            t = Covariate()
        end
        @preDifferentialEquation begin
            thr = level
        end
        @DifferentialEquation begin
            D(x) ~ k
        end
        @initialDE begin
            x = 0.0
        end
        @formulas begin
            tc = crossing_time(:x, :thr; tmax = 4.5)
            rv = crossing_rootval(:x, :thr)
            y ~ Normal(x(t + τ), σ)
            zt ~ Normal(tc, 0.5)
            rz ~ Normal(rv, 0.5)
        end
    end
    tt = [0.0, 1.0, 2.0, 3.0]
    df = DataFrame(
        ID = 1, t = tt, y = tt .+ 0.75,
        zt = [missing, missing, missing, 4.5], rz = [missing, missing, missing, -0.5]
    )
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    η = ComponentArray(NamedTuple())
    ind = dm.individuals[1]
    @test ind.tspan == (0.0, 3.0)
    acc_ll = NoLimits._ll_solve_de(dm, 1, θ, η, NoLimits._build_ll_cache_single(dm), NoLimits.calculate_prede(dm.model, θ, η, ind.const_cov))
    @test acc_ll.tc == 4.5
    @test acc_ll.rv ≈ -0.5 atol = 1.0e-8
    sol, comp = NoLimits._solve_dense_individual(dm, ind, θ, η)
    @test last(sol.prob.tspan) >= 3.75
    acc = NoLimits._sol_accessors_with_crossings(dm.model, sol, comp, θ, η, ind.const_cov; tend = last(ind.tspan))
    @test acc.tc == 4.5
    @test acc.rv ≈ -0.5 atol = 1.0e-8
    sim = simulate_data(dm; noise = false)
    @test sim.y ≈ tt .+ 0.75 rtol = 1.0e-8
    @test sim.zt[4] == 4.5
    @test sim.rz[4] ≈ -0.5 atol = 1.0e-8
    r = get_residuals(dm; residuals = [:raw])
    @test r.fitted[r.observable .== :y] ≈ tt .+ 0.75 rtol = 1.0e-8
    # crossing solves take no extra stops for Enzyme reverse, so the fit refuses it (#568)
    mle_enz = NoLimits.MLE(; adtype = NoLimits.Optimization.AutoEnzyme())
    @test_throws ArgumentError NoLimits._check_enzyme_param_times(dm, mle_enz)
    @test_throws "parameter-dependent time" fit_model(dm, mle_enz)
    # Optimization.jl takes the reverse gradient also for a forward mode (#606); VEM and
    # Turing run the mode they are given.
    AE = NoLimits.Optimization.AutoEnzyme
    fwd = AE(; mode = Base.get_extension(NoLimits, :NoLimitsEnzymeCoreExt).EnzymeCore.Forward)
    check(m) = NoLimits._check_enzyme_param_times(dm, m)
    for M in (NoLimits.MLE, NoLimits.MAP, NoLimits.Pooled, NoLimits.PooledMap, NoLimits.MCEM)
        @test_throws "parameter-dependent time" check(M(; adtype = fwd))
    end
    @test_throws "parameter-dependent time" fit_model(dm, NoLimits.MLE(; adtype = fwd))
    for ad in (AE(), fwd)
        for M in (NoLimits.Laplace, NoLimits.FOCEI, NoLimits.GHQuadrature)
            @test_throws "parameter-dependent time" check(M(; inner_adtype = ad))
        end
        for M in (NoLimits.MCEM, NoLimits.SAEM, NoLimits.VEM)
            @test_throws "parameter-dependent time" check(M(; ebe_adtype = ad))
        end
        @test_throws "parameter-dependent time" NoLimits._resolve_ebe_options(EBEOptions(; adtype = ad), dm)
    end
    nuts(ad) = Turing.NUTS(5, 0.65; adtype = ad)
    given_mode(ad) = (
        NoLimits.VEM(; adtype = ad), NoLimits.MCMC(; adtype = ad), NoLimits.MCMC(; sampler = nuts(ad)),
        NoLimits.VI(; turing_kwargs = (; adtype = ad)),
        NoLimits.SAEM(; sampler = nuts(ad)), NoLimits.MCEM(; sampler = nuts(ad)),
        NoLimits.MCEM(; e_step = NoLimits.MCEM_IS(; mcmc_warmup = NoLimits.MCEM_MCMC(; sampler = nuts(ad)))),
    )
    for m in given_mode(AE())
        @test_throws "parameter-dependent time" check(m)
    end
    @test all(m -> check(m) === nothing, given_mode(fwd))
end

@testset "crossing symbols are validated at build time" begin
    mk(body) = Core.eval(
        @__MODULE__, Expr(
            :macrocall, Symbol("@Model"), LineNumberNode(0), body
        )
    )
    # Both used to be raised per individual from inside the solve (#314).
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                k = RealNumber(1.0)
                level = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
            end
            @DifferentialEquation begin
                D(x) ~ k
            end
            @initialDE begin
                x = 0.0
            end
            @formulas begin
                tc = crossing_time(:x2, :level)
                y ~ Normal(tc, 1.0)
            end
        end
    )
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                k = RealNumber(1.0)
                level = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
            end
            @DifferentialEquation begin
                D(x) ~ k
            end
            @initialDE begin
                x = 0.0
            end
            @formulas begin
                tc = crossing_time(:x, :levelz)
                y ~ Normal(tc, 1.0)
            end
        end
    )
end

@testset "crossing keywords other than tmax are rejected at build time" begin
    mk(call) = Core.eval(
        @__MODULE__, Expr(
            :macrocall, Symbol("@Model"), LineNumberNode(0), quote
                @fixedEffects begin
                    k = RealNumber(1.0)
                    level = RealNumber(1.0)
                    tmax = RealNumber(2.0)
                end
                @covariates begin
                    t = Covariate()
                end
                @DifferentialEquation begin
                    D(x) ~ k
                end
                @initialDE begin
                    x = 0.0
                end
                @formulas begin
                    tc = $call
                    y ~ Normal(tc, 1.0)
                end
            end
        )
    )
    @test mk(:(crossing_time(:x, :level; tmax = 2.0))) isa NoLimits.Model
    @test_throws "unknown keyword `tmx`" mk(:(crossing_time(:x, :level; tmx = 2.0)))
    @test_throws "unknown keyword `Tmax`" mk(:(crossing_rootval(:x, :level; Tmax = 2.0)))
    @test_throws "unknown keyword `direction`" mk(:(crossing_time(:x, :level; tmax = 2.0, direction = :up)))
    @test_throws "must be written" mk(:(crossing_time(:x, :level; tmax)))
    @test_throws "more than once" mk(:(crossing_time(:x, :level; tmax = 2.0, tmax = 3.0)))
end
