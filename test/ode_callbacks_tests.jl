using Test
using NoLimits
using DataFrames
using ComponentArrays
using OrdinaryDiffEq
using Distributions
using ForwardDiff

@testset "ODE callbacks: bolus, infusion, reset" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            σ = RealNumber(0.01)
        end

        @DifferentialEquation begin
            D(x1) ~ 0.0
        end

        @initialDE begin
            x1 = 0.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    function _ll(df; use_events::Bool)
        dm = DataModel(
            model, df;
            primary_id = :ID,
            time_col = :t,
            evid_col = use_events ? :EVID : nothing,
            amt_col = :AMT,
            rate_col = :RATE,
            cmt_col = :CMT
        )
        θ = get_θ0_untransformed(model.fixed.fixed)
        return NoLimits.loglikelihood(dm, θ, ComponentArray())
    end

    function _solve_with_callbacks(df)
        dm = DataModel(
            model, df;
            primary_id = :ID,
            time_col = :t,
            evid_col = :EVID,
            amt_col = :AMT,
            rate_col = :RATE,
            cmt_col = :CMT
        )
        θ = get_θ0_untransformed(model.fixed.fixed)
        ind = get_individuals(dm)[1]
        η = ComponentArray()
        const_cov = ind.const_cov
        pre = calculate_prede(model, θ, η, const_cov)
        pc = (;
            fixed_effects = θ,
            random_effects = η,
            constant_covariates = const_cov,
            varying_covariates = (t = ind.series.vary.t[1],),
            helpers = get_helper_funs(model),
            model_funs = get_model_funs(model),
            preDE = pre,
        )
        compiled = get_de_compiler(model.de.de)(pc)
        u0 = calculate_initial_state(model, θ, η, const_cov)
        f! = get_de_f!(model.de.de)
        cb = nothing
        infusion_rates = nothing
        if ind.callbacks !== nothing
            NoLimits._apply_initial_events!(u0, ind.callbacks)
            cb = ind.callbacks.callback
            infusion_rates = ind.callbacks.infusion_rates
            if infusion_rates !== nothing
                f! = function (du, u, p, t)
                    get_de_f!(model.de.de)(du, u, p, t)
                    @inbounds for i in eachindex(infusion_rates)
                        du[i] += infusion_rates[i]
                    end
                    return nothing
                end
            end
        end
        prob = ODEProblem(f!, u0, ind.tspan, compiled)
        sol = cb === nothing ?
            solve(prob, Tsit5(); dense = true) :
            solve(prob, Tsit5(); dense = true, callback = cb)
        return sol
    end

    @testset "Bolus" begin
        df_evt = DataFrame(
            ID = [1, 1, 1],
            t = [0.0, 1.0, 2.0],
            EVID = [0, 1, 0],
            AMT = [0.0, 3.0, 0.0],
            RATE = [0.0, 0.0, 0.0],
            CMT = [1, 1, 1],
            y = [0.0, missing, 3.0]
        )
        df_no = DataFrame(
            ID = [1, 1],
            t = [0.0, 2.0],
            y = [0.0, 3.0]
        )
        ll_evt = _ll(df_evt; use_events = true)
        ll_no = _ll(df_no; use_events = false)
        @test ll_evt > ll_no

        sol = _solve_with_callbacks(df_evt)
        @test isapprox(sol(0.0)[1], 0.0)
        @test isapprox(sol(2.0)[1], 3.0)
        @test isapprox(sol(1.1)[1], 3.0)

        # AMT on observation rows is unused, and an integer-valued Float CMT is an
        # index (F42).
        df_r = copy(df_evt)
        df_r.AMT = [NaN, 3.0, NaN]
        df_r.CMT = [1.0, 1.0, 1.0]
        @test _ll(df_r; use_events = true) == ll_evt
        # Event columns without evid_col are ignored, which is warned about (F42).
        @test_logs (:warn, r"evid_col is not set") match_mode = :any DataModel(
            model, df_evt; primary_id = :ID, time_col = :t
        )
        # Doses coded in ADDL or SS need the keywords; SS = 99 is no code.
        for (c, v, ii, none) in (
                (:ADDL, 2, 24, 0), (:ss, 1, 24, 0), (:SS, 99, 24, 0),
                (:ADDL, "2", "24", "."), (:SS, "1", "24", "."),
            )
            df_c = copy(df_evt)
            df_c.II = [none, ii, none]
            df_c[!, c] = [none, v, none]
            if v == 99
                @test _ll(df_c; use_events = true) == ll_evt
            else
                @test_throws "no keyword names these columns" _ll(df_c; use_events = true)
            end
        end
        # Non-numeric AMT/RATE on event rows (e.g. "." read as text) name the column.
        df_str = copy(df_evt)
        df_str.AMT = [".", "3", "."]
        @test_throws "Column AMT must contain numeric values" _ll(df_str; use_events = true)
        df_str = copy(df_evt)
        df_str.RATE = [".", "0", "."]
        @test_throws "Column RATE must contain numeric values" _ll(df_str; use_events = true)
    end

    @testset "Infusion" begin
        df_evt = DataFrame(
            ID = [1, 1, 1],
            t = [0.0, 0.0, 2.0],
            EVID = [0, 1, 0],
            AMT = [0.0, 1.0, 0.0],
            RATE = [0.0, 0.5, 0.0],
            CMT = [1, 1, 1],
            y = [0.0, missing, 1.0]
        )
        df_no = DataFrame(
            ID = [1, 1],
            t = [0.0, 2.0],
            y = [0.0, 1.0]
        )
        ll_evt = _ll(df_evt; use_events = true)
        ll_no = _ll(df_no; use_events = false)
        @test ll_evt > ll_no

        sol = _solve_with_callbacks(df_evt)
        @test isapprox(sol(0.0)[1], 0.0)
        @test isapprox(sol(1.0)[1], 0.5)
        @test isapprox(sol(2.0)[1], 1.0)

        # infusion_rates must be reset between solves on the same DataModel —
        # regression test: t=t0 infusion was only initialized once at construction,
        # so the second solve saw infusion_rates=[0] and subsequent solves saw negative rates
        dm_evt = DataModel(
            model, df_evt; primary_id = :ID, time_col = :t,
            evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
        )
        θ = get_θ0_untransformed(model.fixed.fixed)
        ll_first = NoLimits.loglikelihood(dm_evt, θ, ComponentArray())
        ll_second = NoLimits.loglikelihood(dm_evt, θ, ComponentArray())
        @test isfinite(ll_first)
        @test ll_first == ll_second

        # An infusion whose stop time is past the end of the integration span is
        # truncated there, so less than AMT is delivered (#308).
        df_over = copy(df_evt)
        df_over.AMT = [0.0, 2.0, 0.0]
        dm_over = @test_logs (:warn, r"truncat") match_mode = :any DataModel(
            set_solver_config(model; closed_form = :off), df_over; primary_id = :ID, time_col = :t,
            evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
        )
        # The dense plotting grid keeps the stop time (t = 4) out of the span (0, 2): a
        # numerical solution has no value there.
        ind_over = get_individual(dm_over, 1)
        @test maximum(NoLimits._dense_time_grid(ind_over)) == 2.0
        curve = NoLimits._fit_curve_from_cache(
            dm_over, NoLimits.build_plot_cache(dm_over), 1, :y, nothing, d -> d.μ
        )
        @test curve.preds ≈ 0.5 .* curve.x_fit atol = 1.0e-6

        # A RATE opposing AMT would silently reverse the dose direction (#170).
        df_bad = copy(df_evt)
        df_bad.RATE = [0.0, -0.5, 0.0]
        @test_throws ErrorException DataModel(
            model, df_bad; primary_id = :ID,
            time_col = :t, evid_col = :EVID, amt_col = :AMT, rate_col = :RATE,
            cmt_col = :CMT
        )

        # Lazy Vern interpolants re-evaluated the RHS after the solve with the final
        # (zero) infusion rate, so the dense solution was wrong inside the window (#479).
        @test !NoLimits._eager_interpolant(Vern9()).lazy
        @test NoLimits._eager_interpolant(Tsit5()) isa Tsit5
        @test !NoLimits._eager_interpolant(AutoVern7(Rodas5P())).algs[1].lazy
        df_win = DataFrame(
            ID = 1, t = [0.0, 0.5, 3.0], EVID = [0, 1, 0], AMT = [0.0, 1.0, 0.0],
            RATE = [0.0, 0.5, 0.0], CMT = 1, y = [0.0, missing, 1.0]
        )
        for alg in (Vern7(), Vern9(), AutoVern9(Rodas5P()))
            m_alg = set_solver_config(
                model; alg = alg, closed_form = :off, kwargs = (; reltol = 1.0e-10, abstol = 1.0e-10)
            )
            dm_win = DataModel(
                m_alg, df_win; primary_id = :ID, time_col = :t,
                evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
            )
            sol, _ = NoLimits._solve_dense_individual(
                dm_win, get_individuals(dm_win)[1], get_θ0_untransformed(m_alg.fixed.fixed), ComponentArray()
            )
            exact(t) = clamp(0.5 * (t - 0.5), 0.0, 1.0)
            @test maximum(abs(sol(t)[1] - exact(t)) for t in 0.0:0.05:3.0) < 1.0e-6
            # the likelihood's dense solve reads the same interpolant (#479)
            t_in = [0.0, 0.5, 0.9, 1.3, 1.7, 2.1, 3.0]
            df_in = DataFrame(
                ID = 1, t = t_in, EVID = [0, 1, 0, 0, 0, 0, 0],
                AMT = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], RATE = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                CMT = 1, y = [i == 2 ? missing : exact(t_in[i]) for i in eachindex(t_in)]
            )
            dm_in = DataModel(
                set_solver_config(m_alg; saveat_mode = :dense), df_in; primary_id = :ID,
                time_col = :t, evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
            )
            ll_in = NoLimits.loglikelihood(dm_in, get_θ0_untransformed(m_alg.fixed.fixed), ComponentArray())
            @test isapprox(ll_in, 6 * (-log(0.01) - 0.5 * log(2π)); atol = 1.0e-4)
        end
    end

    @testset "Reset" begin
        df_evt = DataFrame(
            ID = [1, 1, 1],
            t = [0.0, 1.0, 2.0],
            EVID = [0, 2, 0],
            AMT = [0.0, 2.5, 0.0],
            RATE = [0.0, 0.0, 0.0],
            CMT = [1, 1, 1],
            y = [0.0, missing, 2.5]
        )
        df_no = DataFrame(
            ID = [1, 1],
            t = [0.0, 2.0],
            y = [0.0, 2.5]
        )
        ll_evt = _ll(df_evt; use_events = true)
        ll_no = _ll(df_no; use_events = false)
        @test ll_evt > ll_no

        sol = _solve_with_callbacks(df_evt)
        @test isapprox(sol(0.0)[1], 0.0)
        @test isapprox(sol(1.1)[1], 2.5)
        @test isapprox(sol(2.0)[1], 2.5)

        # Two resets of one compartment at one time with different values (F04).
        df_dup = DataFrame(
            ID = 1, t = [1.0, 1.0, 2.0], EVID = [2, 2, 0], AMT = [1.0, 2.0, 0.0],
            RATE = 0.0, CMT = 1, y = [missing, missing, 2.0]
        )
        @test_throws r"two EVID=2 resets" _ll(df_dup; use_events = true)
        df_dup.AMT = [2.0, 2.0, 0.0]
        @test isfinite(_ll(df_dup; use_events = true))
    end

    @testset "Non-Float64 time column (F28)" begin
        df_inf = DataFrame(
            ID = 1, t = [0.0, 0.0, 1.0, 4.0], EVID = [0, 1, 0, 0], AMT = [0.0, 5.0, 0.0, 0.0],
            RATE = [0.0, 2.0, 0.0, 0.0], CMT = 1, y = [0.0, missing, 2.0, 5.0]
        )
        ll_ref = _ll(df_inf; use_events = true)
        for T in (Int, Float32)
            df_T = copy(df_inf)
            df_T.t = T.(df_T.t)
            @test _ll(df_T; use_events = true) == ll_ref
        end
    end
end

@testset "ODE initial state and solution time span (F04, F20)" begin
    # Integer @initialDE literals give a float state: t0 events add to it in place.
    @test NoLimits._de_vect((0, 1)) == [0.0, 1.0]
    @test eltype(NoLimits._de_vect((0, 1))) === Float64
    @test eltype(NoLimits._de_plain_vector([0, 1])) === Float64

    # A state requested before the integration start is a DomainError, not an
    # extrapolation of the interpolant.
    sol = solve(ODEProblem((u, p, t) -> -u, [1.0], (0.0, 1.0)), Tsit5())
    @test NoLimits._de_state_at(sol, 1, 0.5) ≈ exp(-0.5) rtol = 1.0e-3
    @test_throws DomainError NoLimits._de_state_at(sol, 1, -0.25)
    @test_throws DomainError NoLimits._de_state_at(sol, 1:1, -0.25)
end

@testset "ODE callbacks: DataModel stores callbacks for ODE models" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            σ = RealNumber(0.01)
        end

        @DifferentialEquation begin
            D(x1) ~ 0.0
        end

        @initialDE begin
            x1 = 0.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 0.5, 1.0],
        EVID = [1, 0, 0],
        AMT = [100.0, 0.0, 0.0],
        RATE = [0.0, 0.0, 0.0],
        CMT = [1, 1, 1],
        y = [missing, 1.0, 1.1]
    )

    dm = DataModel(
        model, df;
        primary_id = :ID,
        time_col = :t,
        evid_col = :EVID,
        amt_col = :AMT,
        rate_col = :RATE,
        cmt_col = :CMT
    )

    ind1 = get_individual(dm, 1)
    @test ind1.callbacks !== nothing
end
@testset "ODE callbacks: CMT name mapping" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            σ = RealNumber(0.01)
        end

        @DifferentialEquation begin
            D(x1) ~ 0.0
            D(central) ~ 0.0
        end

        @initialDE begin
            x1 = 0.0
            central = 0.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    @testset "CMT name mapping works" begin
        df = DataFrame(
            ID = [1, 1, 1],
            t = [0.0, 0.0, 1.0],
            EVID = [1, 1, 0],
            AMT = [2.0, 3.0, 0.0],
            RATE = [0.0, 0.0, 0.0],
            CMT = ["x1", "central", "x1"],
            y = [missing, missing, 1.0]
        )
        dm = DataModel(
            model, df;
            primary_id = :ID,
            time_col = :t,
            evid_col = :EVID,
            amt_col = :AMT,
            rate_col = :RATE,
            cmt_col = :CMT
        )
        ind = get_individuals(dm)[1]
        @test ind.callbacks !== nothing
    end

    @testset "CMT mixed styles error" begin
        df = DataFrame(
            ID = [1, 1, 1],
            t = [0.0, 0.0, 1.0],
            EVID = [1, 1, 0],
            AMT = [2.0, 3.0, 0.0],
            RATE = [0.0, 0.0, 0.0],
            CMT = Any["x1", 2, "x1"],
            y = [missing, missing, 1.0]
        )
        @test_throws ErrorException DataModel(
            model, df;
            primary_id = :ID,
            time_col = :t,
            evid_col = :EVID,
            amt_col = :AMT,
            rate_col = :RATE,
            cmt_col = :CMT
        )
    end

    @testset "CMT closest-match suggestion" begin
        df = DataFrame(
            ID = [1, 1],
            t = [0.0, 1.0],
            EVID = [1, 0],
            AMT = [2.0, 0.0],
            RATE = [0.0, 0.0],
            CMT = ["x2", "x1"],
            y = [missing, 1.0]
        )
        err = try
            DataModel(
                model, df;
                primary_id = :ID,
                time_col = :t,
                evid_col = :EVID,
                amt_col = :AMT,
                rate_col = :RATE,
                cmt_col = :CMT
            )
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("Available states", sprint(showerror, err))
    end
end

@testset "ODE callbacks: t=0 dose affects parameter-sensitive dynamics" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            ka = RealNumber(0.4)
            σ = RealNumber(0.1)
        end

        @DifferentialEquation begin
            D(depot) ~ -ka * depot
            D(center) ~ ka * depot
        end

        @initialDE begin
            depot = 0.0
            center = 0.0
        end

        @formulas begin
            y ~ Normal(center(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        EVID = [1, 0],
        AMT = [10.0, 0.0],
        RATE = [0.0, 0.0],
        CMT = ["depot", missing],
        y = [missing, 3.0]
    )

    dm = DataModel(
        model, df;
        primary_id = :ID,
        time_col = :t,
        evid_col = :EVID,
        amt_col = :AMT,
        rate_col = :RATE,
        cmt_col = :CMT
    )

    θ1 = get_θ0_untransformed(model.fixed.fixed)
    θ2 = copy(θ1)
    θ2.ka = θ1.ka + 1.0

    ll1 = NoLimits.loglikelihood(dm, θ1, ComponentArray())
    ll2 = NoLimits.loglikelihood(dm, θ2, ComponentArray())
    @test abs(ll2 - ll1) > 1.0e-6
end

# Regression test: a 1-day infusion in a long-tspan model (tspan ≈ 300 days)
# had a visual artifact where the dense time grid step (≈1.5 days) skipped the
# infusion stop time (t=1), making V appear to increase for ~2 days instead of 1.
# Fix: EventCallbacks.all_times stores all callback fire times; _dense_time_grid
# includes them so the stop time is never missed.
@testset "ODE callbacks: dense time grid includes infusion stop times" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            k = RealNumber(0.5)
            σ = RealNumber(0.01)
        end

        @DifferentialEquation begin
            D(V) ~ -k * V
        end

        @initialDE begin
            V = 0.0
        end

        @formulas begin
            y ~ Normal(V(t), σ)
        end
    end

    # Long tspan (300 days), 1-day infusion at t=0 (AMT=1, RATE=1).
    # Observation at t=300 so tspan=(0,300) and the default 200-point grid
    # has step ≈1.5 days — without the fix, t=1 (stop time) falls between
    # grid points and V appears to peak much later than it actually does.
    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 300.0],
        EVID = [1, 0],
        AMT = [1.0, 0.0],
        RATE = [1.0, 0.0],
        CMT = [1, 1],
        y = [missing, 0.0]
    )

    dm = DataModel(
        model, df;
        primary_id = :ID,
        time_col = :t,
        evid_col = :EVID,
        amt_col = :AMT,
        rate_col = :RATE,
        cmt_col = :CMT
    )

    ind = get_individuals(dm)[1]

    # all_times must contain the infusion stop time t=1.0
    @test ind.callbacks !== nothing
    @test 1.0 in ind.callbacks.all_times

    # _dense_time_grid must include t=1.0 so the plotting layer captures the
    # peak of V correctly (default saveat_mode is :dense, so ind.saveat is nothing)
    grid = NoLimits._dense_time_grid(ind)
    @test 1.0 in grid

    # Without the fix the grid step is 300/199 ≈ 1.508 days, so t=1 fell between
    # two grid points and V appeared to peak at t≈1.5 instead of t=1.
    # With the fix t=1 is pinned to the grid so the true maximum is captured.
    # Verify: the grid contains t=1 explicitly and no interior grid point is earlier
    # than t=1 and later than t=0 (i.e. t=1 IS the first interior grid point).
    @test minimum(filter(t -> t > 0.0, grid)) ≤ 1.0
end

@testset "ODE callbacks: dose at a first row later than t0 (#285)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            k = RealNumber(0.2)
            σ = RealNumber(0.01)
        end

        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end

        @initialDE begin
            x1 = 0.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    kk = 0.2

    function _dm(df; kwargs...)
        return DataModel(
            model, df; primary_id = :ID, time_col = :t, evid_col = :EVID,
            amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT, kwargs...
        )
    end
    _fitted(dm) = get_residuals(
        dm; params = NamedTuple(NoLimits.get_params(dm; scale = :untransformed))
    ).fitted

    @testset "Bolus" begin
        df = DataFrame(
            ID = [1, 1, 1, 1],
            t = [10.0, 11.0, 13.0, 16.0],
            EVID = [1, 0, 0, 0],
            AMT = [100.0, 0.0, 0.0, 0.0],
            RATE = [0.0, 0.0, 0.0, 0.0],
            CMT = [1, 1, 1, 1],
            y = [missing, 1.0, 1.0, 1.0]
        )
        dm = _dm(df)
        ind = get_individual(dm, 1)
        # Integration starts at t0 = 0, so the dose is a mid-solve event, not part of u0.
        @test ind.tspan == (0.0, 16.0)
        @test 10.0 in ind.callbacks.all_times
        @test ind.callbacks.init_bolus === nothing
        expected = [100.0 * exp(-kk * (tt - 10.0)) for tt in (11.0, 13.0, 16.0)]
        @test isapprox(_fitted(dm), expected; rtol = 1.0e-5)
        # `t0 = nothing` starts at the dose row, which then folds into u0.
        dm_n = _dm(df; t0 = nothing)
        @test get_individual(dm_n, 1).callbacks.init_bolus == [(1, 100.0)]
        @test isapprox(_fitted(dm_n), expected; rtol = 1.0e-5)
    end

    @testset "Infusion" begin
        # RATE = 50, AMT = 100 => infusion runs on [2, 4].
        df = DataFrame(
            ID = [1, 1, 1],
            t = [2.0, 3.0, 4.0],
            EVID = [1, 0, 0],
            AMT = [100.0, 0.0, 0.0],
            RATE = [50.0, 0.0, 0.0],
            CMT = [1, 1, 1],
            y = [missing, 1.0, 1.0]
        )
        dm = _dm(df)
        ind = get_individual(dm, 1)
        @test ind.tspan == (0.0, 4.0)
        @test 2.0 in ind.callbacks.all_times
        @test 4.0 in ind.callbacks.all_times
        @test all(iszero, ind.callbacks.init_infusion_rates)
        expected = [50.0 / kk * (1 - exp(-kk * (tt - 2.0))) for tt in (3.0, 4.0)]
        @test isapprox(_fitted(dm), expected; rtol = 1.0e-5)
    end

    @testset "Individuals starting at different times" begin
        df = DataFrame(
            ID = [1, 1, 1, 2, 2, 2],
            t = [0.0, 1.0, 3.0, 5.0, 6.0, 8.0],
            EVID = [1, 0, 0, 1, 0, 0],
            AMT = [100.0, 0.0, 0.0, 100.0, 0.0, 0.0],
            RATE = zeros(6),
            CMT = fill(1, 6),
            y = [missing, 1.0, 1.0, missing, 1.0, 1.0]
        )
        expected = [
            100.0 * exp(-kk * 1.0), 100.0 * exp(-kk * 3.0),
            100.0 * exp(-kk * 1.0), 100.0 * exp(-kk * 3.0),
        ]
        @test isapprox(_fitted(_dm(df)), expected; rtol = 1.0e-5)
        @test isapprox(_fitted(_dm(df; t0 = nothing)), expected; rtol = 1.0e-5)
    end
end

@testset "ODE callbacks: infusion rate state is per-solve (#308)" begin
    # A linear RHS would take the closed-form path (which copies the rates) and hide
    # the shared-buffer race, so the RHS here is deliberately nonlinear.
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            k = RealNumber(0.3, scale = :log)
            σ = RealNumber(1.0, scale = :log)
        end

        @DifferentialEquation begin
            D(x1) ~ -k * x1 * x1 / (1 + x1)
        end

        @initialDE begin
            x1 = 0.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        t = [1.0, 2.0, 4.0, 1.0, 2.0, 4.0],
        EVID = [1, 0, 0, 1, 0, 0],
        AMT = [10.0, 0.0, 0.0, 10.0, 0.0, 0.0],
        RATE = [5.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        CMT = [1, 1, 1, 1, 1, 1],
        y = [missing, 3.0, 2.0, missing, 2.5, 1.8]
    )
    dm = DataModel(
        model, df; primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    θ = get_θ0_untransformed(model.fixed.fixed)
    ref = NoLimits.loglikelihood(dm, θ, ComponentArray())
    @test isfinite(ref)

    n = 200
    out = fill(NaN, n)
    Threads.@threads for i in 1:n
        out[i] = NoLimits.loglikelihood(dm, θ, ComponentArray())
    end
    @test all(==(ref), out)

    # ADDL and SS against written-out doses: a dose every 2 time units, observations after
    tight = set_solver_config(model; kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10))
    obs(t0) = (t = t0 .+ [0.5, 1.0, 1.9], EVID = 0, AMT = 0.0, II = 0.0, ADDL = 0, SS = 0, y = [2.0, 1.5, 1.0])
    dose(t; addl = 0, ss = 0, ii = 2.0) = (t = t, EVID = 1, AMT = 2.0, II = ii, ADDL = addl, SS = ss, y = missing)
    table(parts...) = reduce(vcat, [DataFrame(; p...) for p in parts])
    build(df; rate = 0.0, kw...) = DataModel(
        tight, insertcols(df, :ID => 1, :CMT => 1, :RATE => rate .* (df.EVID .== 1));
        primary_id = :ID, time_col = :t, evid_col = :EVID, kw...
    )
    cols = (; ss_col = :SS, ii_col = :II, addl_col = :ADDL)
    ll(dm) = NoLimits.loglikelihood(dm, θ, ComponentArray())
    for rate in (0.0, 4.0)
        written(n) = build(table((dose(2.0 * k) for k in 0:(n - 1))..., obs(2.0 * (n - 1))); rate)
        @test ll(build(table(dose(0.0; addl = 4), obs(8.0)); rate, cols...)) == ll(written(5))
        @test ll(build(table(dose(0.0; ss = 1), obs(0.0)); rate, cols...)) ≈ ll(written(200)) atol = 1.0e-6
    end

    ss = table(dose(0.0; ss = 1), obs(0.0))
    @test_throws "ss_col = :SS" build(ss)
    @test_throws "SS = 2.0" build(table(dose(0.0; ss = 2), obs(0.0)); cols...)
    @test_throws "Column SS must contain numeric values" build(DataFrames.transform(ss, :SS => ByRow(string) => :SS); cols...)
    @test_throws "needs II > 0" build(table(dose(0.0; ss = 1, ii = 0.0), obs(0.0)); cols...)

    # SS = 1 on later rows. Each one starts anew: the dose that is still running or was given just
    # before and the pending ADDL doses at 6.0, 8.0, ... have no effect after it.
    grad(dm) = ForwardDiff.gradient(v -> NoLimits.loglikelihood(dm, ComponentArray(v, getaxes(θ)), ComponentArray()), collect(θ))
    hess(dm) = ForwardDiff.hessian(v -> NoLimits.loglikelihood(dm, ComponentArray(v, getaxes(θ)), ComponentArray()), collect(θ))
    for rate in (0.0, 4.0)
        later = build(
            table(
                dose(0.0; addl = 9), obs(4.0), dose(5.95), dose(6.0), dose(6.0; ss = 1), obs(6.0),
                dose(12.0; ss = 1, addl = 1), obs(14.0)
            ); rate, cols...
        )
        parts = (
            build(table(dose(0.0), dose(2.0), dose(4.0), obs(4.0)); rate),
            build(table((dose(2.0 * k) for k in 0:99)..., obs(198.0)); rate),
        )
        for f in (ll, grad, hess)
            @test f(later) ≈ f(parts[1]) .+ 2 .* f(parts[2]) rtol = 1.0e-5
        end
        means(dm) = filter(!ismissing, simulate_data(dm; noise = false).y)
        @test means(later) ≈ [means(parts[1]); means(parts[2]); means(parts[2])] rtol = 1.0e-6
        curve = NoLimits._solve_dense_individual(later, NoLimits.get_individuals(later)[1], θ, ComponentArray())[1]
        @test curve(7.0)[1] ≈ means(parts[2])[2] rtol = 1.0e-5
    end
    @test_throws "two doses with SS = 1" build(table(dose(0.0; ss = 1), dose(0.0; ss = 1), obs(0.0)); cols...)
    # 3 * 0.7 < 2.1: the further dose comes at the time of the row, which reads the state before it
    trough = (t = [2.1], EVID = 0, AMT = 0.0, II = 0.0, ADDL = 0, SS = 0, y = [2.0])
    @test ll(build(table(dose(0.0; addl = 3, ii = 0.7), trough); cols...)) ==
        ll(build(table(dose(0.0), dose(0.7), dose(1.4), trough, dose(2.1))))
    @test_throws "longer than II" build(ss; rate = 0.5, cols...)

    # no steady state: the sum `auc` acts back once it is large
    feedback = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            k = RealNumber(0.3)
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1 + max(0.0, auc - 1.0e4)
            D(auc) ~ x1
        end
        @initialDE begin
            x1 = 0.0
            auc = 0.0
        end
        @formulas begin
            y ~ Normal(x1(t), 1.0)
        end
    end
    events(df) = insertcols(df, :ID => 1, :CMT => 1, :RATE => 0.0)
    for df in (ss, table(dose(0.0), dose(2.0; ss = 1), obs(2.0)))
        dm = DataModel(feedback, events(df); primary_id = :ID, time_col = :t, evid_col = :EVID, cols...)
        @test ll(dm) == -Inf
    end

    # a sum that no equation reads keeps its value at a steady-state dose
    area = @Model feedback begin
        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end
    end
    dm = DataModel(area, events(table(dose(0.0), dose(4.0; ss = 1), obs(4.0))); primary_id = :ID, time_col = :t, evid_col = :EVID, cols...)
    acc = NoLimits._simulate_sol_accessors(dm, 1, ComponentArray(k = 0.3), ComponentArray())
    @test acc.auc(5.0) ≈ 2 * (1 - exp(-1.2)) / 0.3 + 2 / (1 - exp(-0.6)) * (1 - exp(-0.3)) / 0.3 rtol = 1.0e-3
end

@testset "Switching times in the equations have derivatives" begin
    model = @Model begin
        @fixedEffects begin
            T1 = RealNumber(1.2)
            T = RealVector([2.7])
            k = RealNumber(0.3)
            τ = RealNumber(0.4)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x) ~ ifelse(t > T1, 5.0, 0.0) + 2.0 * (T1 < t < T[1]) + 4.0 * (t ≥ T[1]) - k * x
        end
        @initialDE begin
            x = 1.0
        end
        @formulas begin
            y ~ Normal(x(t) + x(t - τ), 1.0)
        end
    end
    ts, ys = [1.0, 2.0, 5.0], [1.2, 5.0, 25.0]
    dm = DataModel(
        set_solver_config(model; kwargs = (; abstol = 1.0e-11, reltol = 1.0e-11)), DataFrame(ID = 1, t = ts, y = ys);
        primary_id = :ID, time_col = :t
    )
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    input(v, a, t) = t > a ? (1 - exp(-v[3] * (t - a))) / v[3] : zero(v[3])   # 1 per time unit from a on
    x(v, t) = exp(-v[3] * t) + 7 * input(v, v[1], t) + 2 * input(v, v[2], t)
    exact(v) = sum(logpdf(Normal(x(v, t) + x(v, t - v[4]), 1.0), y) for (t, y) in zip(ts, ys))
    f(v) = NoLimits.loglikelihood(dm, ComponentArray(v, getaxes(θ)), ComponentArray())
    v0 = collect(θ)
    @test f(v0) ≈ exact(v0) rtol = 1.0e-7
    @test ForwardDiff.gradient(f, v0) ≈ ForwardDiff.gradient(exact, v0) rtol = 1.0e-6
    @test ForwardDiff.hessian(f, v0) ≈ ForwardDiff.hessian(exact, v0) rtol = 1.0e-5
end

@testset "simulation, several reads per row and powers of a negative state follow the likelihood" begin
    model = @Model begin
        @fixedEffects begin
            T1 = RealNumber(10.3)
            p = RealNumber(-1.0)
            σ = RealNumber(0.1; scale = :log)
        end
        @covariates begin
            t = Covariate()
            nodes = Covariate()
        end
        @preDifferentialEquation begin
            T2 = T1 + 0.05
        end
        @DifferentialEquation begin
            D(x) ~ ifelse(T1 < t < T2, 200.0, 0.0) - 0.1 * x
            D(w) ~ ifelse(14.3 < t < 14.35, 200.0, 0.0) - 0.1 * w
            D(z) ~ -0.1 * z^p
        end
        @initialDE begin
            x = 0.0
            w = 0.0
            z = -2.0
        end
        @formulas begin
            y ~ Normal(sum(x(nodes)) / 2 + w(t) + z(t), σ)
        end
    end
    # inputs of 10 between 10.3 and 10.35 and between 14.3 and 14.35, and z^2 = 4 - 0.2 t
    x(t) = t < 10.3 ? 0.0 : 2000 * (1 - exp(-0.005)) * exp(-0.1 * (t - 10.35))
    ts = [1.0, 4.0, 8.0, 12.0, 16.0]
    nodes = [[t - 0.5, t] for t in ts]
    y = [sum(x, n) / 2 + x(t - 4) - sqrt(4 - 0.2 * t) for (n, t) in zip(nodes, ts)]
    dm = DataModel(model, DataFrame(; ID = 1, t = ts, nodes, y); primary_id = :ID, time_col = :t)
    @test NoLimits.get_tstops(get_individual(dm, 1)) == [14.3, 14.35]
    @test NoLimits._de_literal_times!(Float64[], :((t .>= 14.3) .& (14.35 .> t) .* x)) == [14.3, 14.35]
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    @test NoLimits.loglikelihood(dm, θ, ComponentArray()) ≈ 5 * logpdf(Normal(0.0, 0.1), 0.0) rtol = 1.0e-3
    @test simulate_data(dm; noise = false).y ≈ y rtol = 1.0e-3
    acc = NoLimits._simulate_sol_accessors(dm, 1, θ, ComponentArray())
    ref = Ref(-Inf)
    @test NoLimits._DETimeRecorder(acc.x, ref)([1.0, 12.0]) == [acc.x(1.0), acc.x(12.0)] && ref[] == 12.0
    @test NoLimits._de_pow(-2.0, -3.0) == -0.125
    @test ForwardDiff.derivative(u -> NoLimits._de_pow(u, -1.0), -2.0) ≈ -0.25
    @test NoLimits._de_pow(0.0, -1.0) == Inf
end

@testset "ODE step budget grows with the number of doses" begin
    nd, τ, a = 500, 24.0, 0.3
    tobs = nd * τ .+ [-23.0, -20.0, -12.0, 0.0]            # after the last dose
    df = DataFrame(
        ID = 1, t = vcat(τ .* (0:(nd - 1)), tobs), EVID = vcat(fill(1, nd), zeros(Int, 4)),
        AMT = vcat(ones(nd), zeros(4)), RATE = 0.0, CMT = 1
    )
    x(t) = exp(-a * t) + sum(exp(-a * (t - τ * k)) for k in 0:(nd - 1))
    df.y = vcat(fill(missing, nd), x.(tobs))
    dm = DataModel(
        set_solver_config(fx_ode_model(); closed_form = :off), df; primary_id = :ID, time_col = :t,
        evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    @test θ.a == a
    ll = NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray(η = 0.0); cache = build_ll_cache(dm; force_saveat = true))
    @test ll ≈ 4 * logpdf(Normal(0.0, θ.σ), 0.0) rtol = 1.0e-6
end
