using Test
using NoLimits
using DataFrames
using Distributions
using OrdinaryDiffEq
using ComponentArrays
using DataInterpolations
using Lux
using ForwardDiff

# A same-named global must not replace the DynamicCovariateVector `inp` in the DE (#427).
const inp = (i1 = t -> 100.0, i2 = t -> 0.0)

function _varying_at(ind, idx)
    pairs = Pair{Symbol, Any}[]
    vary = ind.series.vary
    for name in keys(vary)
        v = getfield(vary, name)
        if name == :t
            push!(pairs, :t => v[idx])
        elseif v isa AbstractVector
            push!(pairs, name => v[idx])
        elseif v isa NamedTuple
            sub = NamedTuple{keys(v)}(Tuple(getfield(v, k)[idx] for k in keys(v)))
            push!(pairs, name => sub)
        end
    end
    return merge(NamedTuple(pairs), ind.series.dyn)
end

@testset "DataModel ODE logpdf (basic)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 0.5, 1.0],
        y = [1.0, 0.9, 0.8]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)

    # A non-algorithm `alg` is rejected eagerly (#314); real algorithms pass.
    @test_throws ErrorException set_solver_config(model; alg = :Tsit5)
    @test set_solver_config(model; alg = Tsit5()) isa NoLimits.Model
    @test set_solver_config(model; alg = AutoTsit5(Rodas5P())) isa NoLimits.Model

    ind = get_individual(dm, 1)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η = ComponentArray()
    const_covariates_i = NamedTuple()
    varying_covariates = (t = 0.0,)

    pre = calculate_prede(model_saveat, θ, η, const_covariates_i)
    pc = (;
        fixed_effects = θ,
        random_effects = η,
        constant_covariates = const_covariates_i,
        varying_covariates = NamedTuple(),
        helpers = get_helper_funs(model_saveat),
        model_funs = get_model_funs(model_saveat),
        preDE = pre,
    )
    compiled = get_de_compiler(model_saveat.de.de)(pc)

    u0 = calculate_initial_state(model_saveat, θ, η, const_covariates_i)
    prob = ODEProblem(get_de_f!(model_saveat.de.de), u0, ind.tspan, compiled)
    sol = solve(prob, Tsit5(); saveat = ind.saveat, save_everystep = false, dense = false)
    sol_accessors = get_de_accessors_builder(model_saveat.de.de)(sol, compiled)

    loglik = 0.0
    for (i, y) in enumerate(ind.series.obs.y)
        varying_covariates = _varying_at(ind, i)
        obs = calculate_formulas_obs(
            model_saveat, θ, η, const_covariates_i, varying_covariates, sol_accessors
        )
        loglik += logpdf(obs.y, y)
    end
    @test isfinite(loglik)

    # Negative observation times are legitimate (#287): the integration starts at `t0`
    # when it is given and at the individual's first time when it is `nothing`.
    df_neg = DataFrame(ID = [1, 1, 1], t = [-6.0, -4.0, -2.0], y = [1.0, 0.9, 0.8])
    # The start is min(t0, first row time): a later t0 does not cut off earlier rows.
    for (t0_val, start) in ((nothing, -6.0), (-10.0, -10.0), (-2.0, -6.0))
        dm_neg = DataModel(
            model_saveat, df_neg; primary_id = :ID, time_col = :t, t0 = t0_val
        )
        @test get_individual(dm_neg, 1).tspan == (start, -2.0)
        mu = [exp(-0.2 * (tt - start)) for tt in df_neg.t]
        ll_ref = sum(logpdf.(Normal.(mu, 0.5), df_neg.y))
        ll_neg = NoLimits.loglikelihood(dm_neg, θ, ComponentArray())
        @test isapprox(ll_neg, ll_ref; rtol = 1.0e-5)
    end
end

@testset "DataModel ODE logpdf with time offsets" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.4)
        end

        @covariates begin
            t = Covariate()
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t) + x1(t + 0.25), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 0.9]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)

    ind = get_individual(dm, 1)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η = ComponentArray()
    const_covariates_i = NamedTuple()

    pre = calculate_prede(model_saveat, θ, η, const_covariates_i)
    pc = (;
        fixed_effects = θ,
        random_effects = η,
        constant_covariates = const_covariates_i,
        varying_covariates = NamedTuple(),
        helpers = get_helper_funs(model_saveat),
        model_funs = get_model_funs(model_saveat),
        preDE = pre,
    )
    compiled = get_de_compiler(model_saveat.de.de)(pc)

    u0 = calculate_initial_state(model_saveat, θ, η, const_covariates_i)
    prob = ODEProblem(get_de_f!(model_saveat.de.de), u0, ind.tspan, compiled)
    sol = solve(prob, Tsit5(); saveat = ind.saveat, save_everystep = false, dense = false)
    sol_accessors = get_de_accessors_builder(model_saveat.de.de)(sol, compiled)

    loglik = 0.0
    for (i, y) in enumerate(ind.series.obs.y)
        varying_covariates = _varying_at(ind, i)
        obs = calculate_formulas_obs(
            model_saveat, θ, η, const_covariates_i, varying_covariates, sol_accessors
        )
        loglik += logpdf(obs.y, y)
    end
    @test isfinite(loglik)

    # The dense plotting grid ends at the span end 1.25, where x1(t + 0.25) needs x1(1.5):
    # the numerical plotting solve extends to it (#567). Simulation keeps the `:saveat` span.
    m_off = set_solver_config(model; saveat_mode = :saveat, closed_form = :off)
    dm_off = DataModel(m_off, df; primary_id = :ID, time_col = :t)
    ind_off = get_individual(dm_off, 1)
    sol_d, _ = NoLimits._solve_dense_individual(dm_off, ind_off, θ, η)
    @test last(sol_d.prob.tspan) >= 1.5
    acc_d = NoLimits._sol_accessors_from_cached(dm_off, ind_off, sol_d, θ, η)
    obs_end = calculate_formulas_obs(m_off, θ, η, const_covariates_i, NoLimits._dense_vary(dm_off, 1.25), acc_d)
    @test mean(obs_end.y) ≈ exp(-0.3 * 1.25) + exp(-0.3 * 1.5) rtol = 1.0e-3
    @test NoLimits._simulate_sol_accessors(dm_off, 1, θ, η).x1.sol.prob.tspan == ind_off.tspan

    # DynamicCovariateVector components `w.a(t)` in DE states and signals must match
    # the equivalent scalar DynamicCovariates.
    vec_model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            inp = DynamicCovariateVector([:i1, :i2]; interpolations = [LinearInterpolation, LinearInterpolation])
        end
        @DifferentialEquation begin
            s(t) = 0.5 * inp.i2(t)
            # A lambda call head must read the fixed effect `k` (#427).
            D(x) ~ -(v -> v * k)(1.0) * x + inp.i1(t) + s(t)
        end
        @initialDE begin
            x = 1.0
        end
        @formulas begin
            y ~ Normal(x(t), σ)
        end
    end
    scalar_model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            i1 = DynamicCovariate(; interpolation = LinearInterpolation)
            i2 = DynamicCovariate(; interpolation = LinearInterpolation)
        end
        @DifferentialEquation begin
            s(t) = 0.5 * i2(t)
            D(x) ~ -k * x + i1(t) + s(t)
        end
        @initialDE begin
            x = 1.0
        end
        @formulas begin
            y ~ Normal(x(t), σ)
        end
    end
    df_vec = DataFrame(
        ID = repeat(["a", "b"]; inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 2),
        i1 = [0.1, 0.4, 0.2, 0.9, 0.3, 0.3, 0.8, 0.5],
        i2 = [1.0, 0.2, 0.6, 0.4, 0.7, 0.1, 0.9, 0.2],
        y = [1.0, 0.9, 1.1, 1.3, 0.8, 1.0, 1.2, 1.4]
    )
    dm_vec = DataModel(vec_model, df_vec; primary_id = :ID, time_col = :t)
    dm_scalar = DataModel(scalar_model, df_vec; primary_id = :ID, time_col = :t)
    θv = NoLimits.get_params(dm_vec; scale = :untransformed)
    ll_vec = complete_data_loglikelihood(dm_vec, θv)
    @test isfinite(ll_vec)
    @test ll_vec ≈ complete_data_loglikelihood(dm_scalar, θv) rtol = 1.0e-10
    g = ForwardDiff.gradient(
        p -> complete_data_loglikelihood(dm_vec, ComponentArray(p, getaxes(θv))),
        collect(θv)
    )
    @test all(isfinite, g)

    # A parameter time offset `x1(t - τ)`: `saveat_mode = :auto` resolves to `:dense`,
    # and ForwardDiff keeps the time partials on the numerical path.
    lag_model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            τ = RealNumber(0.3)
            σ = RealNumber(0.2; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end
        @initialDE begin
            x1 = 5.0
        end
        @formulas begin
            y ~ Normal(x1(t - τ), σ)
        end
    end
    tt = [0.5, 1.0, 2.0, 3.0, 5.0]
    yy = [4.4, 3.6, 2.1, 1.35, 0.45]
    df_lag = DataFrame(ID = 1, t = tt, y = yy)
    ll_an(v) = sum(logpdf(Normal(5.0 * exp(-v[1] * (s - v[2])), v[3]), y) for (s, y) in zip(tt, yy))
    v0 = [0.5, 0.3, 0.2]
    g_an = ForwardDiff.gradient(ll_an, v0)
    # A lead of 0.5 (v[2] = -τ) asks x1(2.5) on the second row, the time of a bolus of 6:
    # the pre-dose state, also with the positive time partial of ForwardDiff (#568).
    df_ev = DataFrame(
        ID = 1, t = [1.0, 2.0, 2.5, 6.0], EVID = [0, 0, 1, 1], AMT = [0.0, 0.0, 6.0, 1.0],
        RATE = 0.0, CMT = 1, y = [3.2, 2.0, missing, missing]
    )
    ll_ev(v) = sum(logpdf(Normal(5.0 * exp(-v[1] * (s + v[2])), v[3]), y) for (s, y) in zip((1.0, 2.0), (3.2, 2.0)))
    v_ev = [0.5, 0.5, 0.2]
    df_over = DataFrame(
        ID = 1, t = [1.0, 2.0, 5.0], EVID = [1, 0, 0], AMT = [4.0, 0.0, 0.0], RATE = [2.0, 0.0, 0.0],
        CMT = 1, y = [missing, 3.4, 2.5]
    )
    x_inf(k, s) = 5.0 * exp(-k * s) + 2.0 / k * (exp(-k * max(s - 3.0, 0.0)) - exp(-k * max(s - 1.0, 0.0)))
    ll_inf(v) = sum(logpdf(Normal(x_inf(v[1], s - v[2]), v[3]), y) for (s, y) in ((2.0, 3.4), (5.0, 2.5)))
    for cf in (:off, :auto)
        m = set_solver_config(
            lag_model; saveat_mode = :auto, closed_form = cf,
            kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10)
        )
        dm_lag = DataModel(m, df_lag; primary_id = :ID, time_col = :t)
        @test get_individual(dm_lag, 1).saveat === nothing
        θl = NoLimits.get_params(dm_lag; scale = :untransformed)
        f = v -> NoLimits.loglikelihood(dm_lag, ComponentArray(v, getaxes(θl)), ComponentArray())
        @test f(v0) ≈ ll_an(v0) rtol = 1.0e-7
        @test ForwardDiff.gradient(f, v0) ≈ g_an rtol = 1.0e-6
        @test ForwardDiff.derivative(τ -> f([0.5, τ, 0.2]), 0.3) ≈ g_an[2] rtol = 1.0e-6
        @test ForwardDiff.hessian(f, v0) ≈ ForwardDiff.hessian(ll_an, v0) rtol = 1.0e-6
        # a read during an infusion (2 per hour from t = 1 to 3) that is over at the end of the solve
        dm_i = DataModel(m, df_over; primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT)
        f_i = v -> NoLimits.loglikelihood(dm_i, ComponentArray(v, getaxes(θl)), ComponentArray())
        @test ForwardDiff.gradient(f_i, v0) ≈ ForwardDiff.gradient(ll_inf, v0) rtol = 1.0e-5
        # Rows where `y` is missing are not scored (#567): there a parameter time outside
        # the span is clamped (t = 0, 0.2 before the start; t = 6 after the end with a lead),
        # as a known time is (#512). On an observed row it still scores -Inf.
        df_m = DataFrame(
            ID = 1, t = [0.0, 0.2, tt..., 6.0], y = Union{Missing, Float64}[missing, missing, yy..., missing]
        )
        dm_m = DataModel(m, df_m; primary_id = :ID, time_col = :t)
        f_m = v -> NoLimits.loglikelihood(dm_m, ComponentArray(v, getaxes(θl)), ComponentArray())
        @test f_m(v0) ≈ ll_an(v0) rtol = 1.0e-7
        @test ForwardDiff.gradient(f_m, v0) ≈ g_an rtol = 1.0e-6
        @test f_m([0.5, -0.5, 0.2]) ≈ ll_an([0.5, -0.5, 0.2]) rtol = 1.0e-7
        @test f_m([0.5, 0.6, 0.2]) == -Inf
        sim_m = simulate_data(dm_m; replace_missings = true, noise = false)
        @test sim_m.y[1:2] == [5.0, 5.0]
        @test sim_m.y[end] ≈ 5.0 * exp(-0.5 * 5.7) rtol = 1.0e-6
        # Enzyme reverse mode with parameter times (#568): on the numerical path the solve
        # also stops at them and reads u(tᵢ) + u'(tᵢ) (t - tᵢ) there; the whole closed form
        # has no interpolant. Proxy for the opt-in Enzyme smoke test.
        ad_enz = NoLimits.Optimization.AutoEnzyme()
        @test NoLimits._check_enzyme_param_times(dm_lag, (; adtype = ad_enz)) === nothing
        if cf === :off
            @test NoLimits._ll_ptime_merge([0.5, 1.0], [6.0, 0.7, 1.0 + 1.0e-12, 0.0, 0.2], (0.0, 5.0)) ==
                [0.2, 0.5, 0.7, 1.0]
            sol = solve(
                ODEProblem((du, u, p, s) -> (du[1] = -0.5 * u[1]), [5.0], (0.0, 5.0)), Tsit5();
                tstops = [1.7], abstol = 1.0e-10, reltol = 1.0e-10
            )
            w = NoLimits._TaylorSol(sol)
            @test NoLimits._de_state_at(w, 1, 1.7) == sol.u[findfirst(==(1.7), sol.t)][1]
            @test NoLimits._de_slope(sol, 1, 1.7) ≈ -2.5 * exp(-0.85) rtol = 1.0e-6
            @test NoLimits._de_stop_index(sol.t, 1.7 + 1.0e-11) == findfirst(==(1.7), sol.t)
            # no stop, or a dual time: an error instead of a biased gradient
            @test_throws "no solver stop" NoLimits._de_state_at(w, 1, 1.69)
            @test_throws "no solver stop" NoLimits._de_state_at(w, 1, ForwardDiff.Dual(1.7, 1.0))
            @test !NoLimits._nl_enzyme_reverse()
        end
        r_m = get_residuals(dm_m; residuals = [:raw])
        @test r_m.fitted[r_m.time .<= 0.2] == [5.0, 5.0]
        @test r_m.fitted[r_m.time .== 2.0] ≈ [5.0 * exp(-0.5 * 1.7)] rtol = 1.0e-6
        # The dense plotting grid starts at t0 = 0, before t0 + τ: there the lagged time is
        # clamped to the start and the curve reads the initial state.
        curve = NoLimits._fit_curve_from_cache(
            dm_lag, NoLimits.build_plot_cache(dm_lag), 1, :y, nothing, mean
        )
        @test first(curve.x_fit) == 0.0
        @test curve.preds ≈ 5.0 .* exp.(-0.5 .* max.(curve.x_fit .- 0.3, 0.0)) rtol = 1.0e-7
        dm_ev = DataModel(m, df_ev; primary_id = :ID, time_col = :t, evid_col = :EVID)
        f_ev = v -> NoLimits.loglikelihood(dm_ev, ComponentArray([v[1], -v[2], v[3]], getaxes(θl)), ComponentArray())
        @test f_ev(v_ev) ≈ ll_ev(v_ev) rtol = 1.0e-7
        @test ForwardDiff.gradient(f_ev, v_ev) ≈ ForwardDiff.gradient(ll_ev, v_ev) rtol = 1.0e-6
        # Past the end of the span (t - τ = 5.5 > 5) a numerical solution would be
        # extrapolated, so the point scores -Inf (#533); the closed form is exact there.
        v_late = [0.5, -0.5, 0.2]
        if cf === :off
            @test f(v_late) == -Inf
            # Plotting, prediction and simulation solve up to the end the offset needs, so
            # a dense grid up to the last time point stays inside the solve (#533).
            θ_late = ComponentArray(v_late, getaxes(θl))
            η0 = ComponentArray()
            ind = get_individual(dm_lag, 1)
            sol, _ = NoLimits._solve_dense_individual(dm_lag, ind, θ_late, η0)
            @test last(sol.prob.tspan) >= 5.5
            acc = NoLimits._sol_accessors_from_cached(dm_lag, ind, sol, θ_late, η0)
            grid = NoLimits._dense_time_grid(ind)
            @test last(grid) == 5.0
            μ = [
                mean(
                        NoLimits.calculate_formulas_obs(
                            NoLimits.get_model(dm_lag), θ_late, η0, ind.const_cov, NoLimits._dense_vary(dm_lag, s), acc
                        ).y
                    ) for s in grid
            ]
            @test μ ≈ 5.0 .* exp.(-0.5 .* (grid .+ 0.5)) rtol = 1.0e-7
            sim_acc = NoLimits._simulate_sol_accessors(dm_lag, 1, θ_late, η0)
            @test sim_acc.x1(5.5) ≈ 5.0 * exp(-0.5 * 5.5) rtol = 1.0e-7
            # without a later time the span is left as it is
            sol0, _ = NoLimits._solve_dense_individual(dm_lag, ind, ComponentArray(v0, getaxes(θl)), η0)
            @test sol0.prob.tspan == get_individual(dm_lag, 1).tspan
        else
            @test f(v_late) ≈ ll_an(v_late) rtol = 1.0e-7
        end
        # An infusion (rate 1 on [0.75, 3.75]) that stops after the span end 3 (#567): the
        # closed form keeps the stop for the lead t - τ = 5, and both paths simulate it.
        xinf(s, k) = 5.0 * exp(-k * s) +
            (s <= 0.75 ? 0.0 : (1 - exp(-k * (min(s, 3.75) - 0.75))) / k * exp(-k * max(s - 3.75, 0.0)))
        tt_inf = [0.5, 1.0, 2.0, 3.0]
        yy_inf = [2.6, 2.45, 2.05, 1.25]
        df_inf = DataFrame(
            ID = 1, t = [0.5, 0.75, 1.0, 2.0, 3.0], EVID = [0, 1, 0, 0, 0], AMT = [0.0, 3.0, 0.0, 0.0, 0.0],
            RATE = [0.0, 1.0, 0.0, 0.0, 0.0], CMT = 1, y = Union{Missing, Float64}[2.6, missing, 2.45, 2.05, 1.25]
        )
        dm_inf = @test_logs (:warn, r"truncat") match_mode = :any DataModel(
            m, df_inf; primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT,
            rate_col = :RATE, cmt_col = :CMT
        )
        ll_inf_an(v) = sum(logpdf(Normal(xinf(s - v[2], v[1]), v[3]), y) for (s, y) in zip(tt_inf, yy_inf))
        v_inf = [0.5, -2.0, 0.2]
        f_inf = v -> NoLimits.loglikelihood(dm_inf, ComponentArray(v, getaxes(θl)), ComponentArray())
        if cf === :off
            @test f_inf(v_inf) == -Inf
        else
            @test f_inf(v_inf) ≈ ll_inf_an(v_inf) rtol = 1.0e-7
            @test ForwardDiff.gradient(f_inf, v_inf) ≈ ForwardDiff.gradient(ll_inf_an, v_inf) rtol = 1.0e-6
        end
        acc_inf = NoLimits._simulate_sol_accessors(dm_inf, 1, ComponentArray(v_inf, getaxes(θl)), ComponentArray())
        @test acc_inf.x1(5.0) ≈ xinf(5.0, 0.5) rtol = 1.0e-7
    end
end

@testset "DataModel ODE logpdf with covariate interpolation" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
            w1 = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1 + w1(t)
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t) + w1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 0.5, 1.0],
        w1 = [1.0, 1.2, 1.4],
        y = [1.0, 1.1, 1.2]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    # An amt_col that the model reads as a covariate is not an unused event column.
    @test_logs DataModel(model_saveat, df; primary_id = :ID, time_col = :t, amt_col = :w1)

    ind = get_individual(dm, 1)
    # The covariate knots are kinks in the RHS and are handed to the solver (#309).
    @test NoLimits.get_tstops(ind) == [0.0, 0.5, 1.0]
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η = ComponentArray()
    const_covariates_i = NamedTuple()

    pre = calculate_prede(model_saveat, θ, η, const_covariates_i)
    pc = (;
        fixed_effects = θ,
        random_effects = η,
        constant_covariates = const_covariates_i,
        varying_covariates = merge((t = ind.series.vary.t[1],), ind.series.dyn),
        helpers = get_helper_funs(model_saveat),
        model_funs = get_model_funs(model_saveat),
        preDE = pre,
    )
    compiled = get_de_compiler(model_saveat.de.de)(pc)

    u0 = calculate_initial_state(model_saveat, θ, η, const_covariates_i)
    prob = ODEProblem(get_de_f!(model_saveat.de.de), u0, ind.tspan, compiled)
    sol = solve(prob, Tsit5(); saveat = ind.saveat, save_everystep = false, dense = false)
    sol_accessors = get_de_accessors_builder(model_saveat.de.de)(sol, compiled)

    loglik = 0.0
    for (i, y) in enumerate(ind.series.obs.y)
        varying_covariates = _varying_at(ind, i)
        obs = calculate_formulas_obs(
            model_saveat, θ, η, const_covariates_i, varying_covariates, sol_accessors
        )
        loglik += logpdf(obs.y, y)
    end
    @test isfinite(loglik)

    # Plotting/prediction and simulation solves also stop at the covariate knots: a
    # short input pulse after a stretch at equilibrium must not be stepped over.
    knots = [0.0, 5.0, 5.1, 5.2, 10.0]
    df_pulse = DataFrame(
        ID = 1, t = knots, w1 = [0.2, 0.2, 10.2, 0.2, 0.2], y = [1.0, 1.0, 1.0, 1.5, 1.4]
    )
    wp = LinearInterpolation(df_pulse.w1, knots)
    ref_sol = solve(
        ODEProblem((du, u, p, s) -> (du[1] = -0.2 * u[1] + wp(s); nothing), [1.0], (0.0, 10.0)),
        Vern9(); abstol = 1.0e-12, reltol = 1.0e-12, tstops = knots
    )
    for m in (model, model_saveat)
        dm_p = DataModel(m, df_pulse; primary_id = :ID, time_col = :t)
        sol_p, _ = NoLimits._solve_dense_individual(dm_p, get_individual(dm_p, 1), θ, η)
        @test sol_p(10.0)[1] ≈ ref_sol(10.0)[1] rtol = 1.0e-4
        acc = solve_individual(dm_p, 1, θ, η; dense = true)
        @test acc.x1(10.0) ≈ ref_sol(10.0)[1] rtol = 1.0e-4
    end
end

@testset "DataModel ODE logpdf with NN/SoftTree/Spline + multiple RE groups (1)" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 6))

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.15)
            σ = RealNumber(0.3)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
            w = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @preDifferentialEquation begin
            pre = NN1([x.Age, x.BMI], ζ)[1] + ST1([x.Age, x.BMI], Γ)[1] +
                SP1(x.Age / 100, sp) + η_id
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1 + pre + w(t) + η_site
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 40.0, 40.0],
        BMI = [20.0, 20.0, 25.0, 25.0],
        w = [0.2, 0.4, 0.1, 0.3],
        y = [1.0, 0.9, 1.1, 1.0]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)

    ind = get_individual(dm, 1)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η = ComponentArray((η_id = 0.1, η_site = -0.05))
    const_covariates_i = ind.const_cov

    pre = calculate_prede(model_saveat, θ, η, const_covariates_i)
    pc = (;
        fixed_effects = θ,
        random_effects = η,
        constant_covariates = const_covariates_i,
        varying_covariates = merge((t = ind.series.vary.t[1],), ind.series.dyn),
        helpers = get_helper_funs(model_saveat),
        model_funs = get_model_funs(model_saveat),
        preDE = pre,
    )
    compiled = get_de_compiler(model_saveat.de.de)(pc)

    u0 = calculate_initial_state(model_saveat, θ, η, const_covariates_i)
    prob = ODEProblem(get_de_f!(model_saveat.de.de), u0, ind.tspan, compiled)
    sol = solve(prob, Tsit5(); saveat = ind.saveat, save_everystep = false, dense = false)
    sol_accessors = get_de_accessors_builder(model_saveat.de.de)(sol, compiled)

    loglik = 0.0
    for (i, y) in enumerate(ind.series.obs.y)
        varying_covariates = _varying_at(ind, i)
        obs = calculate_formulas_obs(
            model_saveat, θ, η, const_covariates_i, varying_covariates, sol_accessors
        )
        loglik += logpdf(obs.y, y)
    end
    @test isfinite(loglik)
end

@testset "DataModel ODE logpdf with NN/SoftTree/Spline + multiple RE groups (2)" begin
    chain = Chain(Dense(2, 4, tanh), Dense(4, 1))
    knots = collect(range(0.0, 1.0; length = 5))

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.25)
            σ = RealNumber(0.35)
            ζ = NNParameters(chain; function_name = :NN2, calculate_se = false)
            # names that Base or Distributions also define, as the covariate `length`
            Γ = SoftTreeParameters(2, 2; function_name = :rate, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :scale, degree = 2, calculate_se = false
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
            w = DynamicCovariate(; interpolation = CubicSpline)
            length = DynamicCovariate(; interpolation = LinearInterpolation)
            max = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(scale(x.Age / 100, sp), 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @preDifferentialEquation begin
            pre = NN2([x.Age, x.BMI], ζ)[1] + rate([x.Age, x.BMI], Γ)[1] +
                scale(x.BMI / 50, sp) + η_id
        end

        @DifferentialEquation begin
            # `max` is no covariate here: no equation calls it with `t`
            D(x1) ~ -a * max(x1, 0.0) + pre + w(t) + length(t) + η_site + η_year
        end

        @initialDE begin
            x1 = 1.0 + scale(x.BMI / 50, sp)
        end

        @formulas begin
            y ~ Normal(x1(t) + length(t) + 0.0 * max(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        SITE = [:A, :A, :A, :B, :B, :B],
        YEAR = [2020, 2020, 2020, 2021, 2021, 2021],
        t = [0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
        Age = [35.0, 35.0, 35.0, 45.0, 45.0, 45.0],
        BMI = [22.0, 22.0, 22.0, 28.0, 28.0, 28.0],
        w = [0.2, 0.45, 0.6, 0.1, 0.3, 0.4],
        length = [0.1, 0.15, 0.2, 0.05, 0.1, 0.15],
        max = [30.0, 31.0, 29.0, 30.0, 31.0, 29.0],
        y = [1.0, 0.98, 0.95, 1.05, 1.02, 1.0]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)

    # NaN in a *vector* covariate column used to slip past the finiteness guard, which
    # iterated the synthetic `x_1`/`x_2` flat names instead of Age/BMI (#309).
    df_nan = copy(df)
    df_nan.Age = [NaN, NaN, NaN, 45.0, 45.0, 45.0]
    err_nan = try
        DataModel(model_saveat, df_nan; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err_nan isa ErrorException
    @test occursin("Column Age contains the non-finite value", err_nan.msg)

    # CubicSpline is built on the distinct row times; rows at one time must agree on the
    # covariate value (#309, #543).
    df_dup = copy(df)
    df_dup.t = [0.0, 0.5, 0.5, 0.0, 0.5, 1.0]
    err_dup = try
        DataModel(model_saveat, df_dup; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err_dup isa ErrorException
    @test occursin("values 0.45 and 0.6 at time 0.5", err_dup.msg)
    @test occursin("Dynamic covariate w", err_dup.msg)

    # Equal values at a repeated time (e.g. a dose and an observation row) are accepted.
    df_rep = allowmissing(vcat(df[1:2, :], df[2:3, :], df[4:6, :]), :y)
    df_rep.y[2] = missing
    dm_rep = DataModel(model_saveat, df_rep; primary_id = :ID, time_col = :t)
    w_ref = CubicSpline([0.2, 0.45, 0.6], [0.0, 0.5, 1.0])
    w_rep = get_individual(dm_rep, 1).series.dyn.w
    @test all(w_rep(x) ≈ w_ref(x) for x in (0.1, 0.25, 0.5, 0.75, 1.0))

    ind = get_individual(dm, 1)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    θ.sp .= 1.0:length(θ.sp)
    η = ComponentArray((η_id = 0.05, η_site = -0.02, η_year = 0.01))
    const_covariates_i = ind.const_cov

    pre = calculate_prede(model_saveat, θ, η, const_covariates_i)
    pc = (;
        fixed_effects = θ,
        random_effects = η,
        constant_covariates = const_covariates_i,
        varying_covariates = merge((t = ind.series.vary.t[1],), ind.series.dyn),
        helpers = get_helper_funs(model_saveat),
        model_funs = get_model_funs(model_saveat),
        preDE = pre,
    )
    compiled = get_de_compiler(model_saveat.de.de)(pc)

    u0 = calculate_initial_state(model_saveat, θ, η, const_covariates_i)
    # Every block calls `length`, `rate` and `scale` of the model.
    funs = get_model_funs(model_saveat)
    sp(v) = funs.scale(v, θ.sp)
    re_dists = create_random_effect_distribution(model_saveat.random.random)(θ, const_covariates_i, funs, NamedTuple())
    @test mean(re_dists.η_id) ≈ sp(0.35)
    @test pre.pre ≈ funs.NN2([35.0, 22.0], θ.ζ)[1] + funs.rate([35.0, 22.0], θ.Γ)[1] + sp(0.44) + 0.05
    @test u0 ≈ [1.0 + sp(0.44)]
    @test get_de_f(model_saveat.de.de)([2.0], compiled, 0.25) ≈ [-0.25 * 2.0 + pre.pre + w_ref(0.25) + 0.125 - 0.02 + 0.01]
    prob = ODEProblem(get_de_f!(model_saveat.de.de), u0, ind.tspan, compiled)
    sol = solve(prob, Tsit5(); saveat = ind.saveat, save_everystep = false, dense = false)
    sol_accessors = get_de_accessors_builder(model_saveat.de.de)(sol, compiled)

    loglik = 0.0
    for (i, y) in enumerate(ind.series.obs.y)
        varying_covariates = _varying_at(ind, i)
        obs = calculate_formulas_obs(
            model_saveat, θ, η, const_covariates_i, varying_covariates, sol_accessors
        )
        loglik += logpdf(obs.y, y)
    end
    @test isfinite(loglik)
end

@testset "DataModel ODE logpdf with NN/SoftTree/Spline + multiple RE groups (3)" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 4))

    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.25)
            ζ = NNParameters(chain; function_name = :NN3, calculate_se = false)
            Γ = SoftTreeParameters(2, 2; function_name = :ST3, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP3, degree = 2, calculate_se = false
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
            w = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @preDifferentialEquation begin
            pre = sat(NN3([x.Age, x.BMI], ζ)[1] + ST3([x.Age, x.BMI], Γ)[1]) +
                SP3(x.Age / 100, sp) + η_id
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1 + pre + w(t) + η_year
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        YEAR = [2020, 2020, 2021, 2021],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [32.0, 32.0, 42.0, 42.0],
        BMI = [21.0, 21.0, 27.0, 27.0],
        w = [0.15, 0.35, 0.1, 0.25],
        y = [1.0, 0.92, 1.08, 1.0]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)

    ind = get_individual(dm, 1)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η = ComponentArray((η_id = 0.08, η_year = -0.03))
    const_covariates_i = ind.const_cov

    pre = calculate_prede(model_saveat, θ, η, const_covariates_i)
    pc = (;
        fixed_effects = θ,
        random_effects = η,
        constant_covariates = const_covariates_i,
        varying_covariates = merge((t = ind.series.vary.t[1],), ind.series.dyn),
        helpers = get_helper_funs(model_saveat),
        model_funs = get_model_funs(model_saveat),
        preDE = pre,
    )
    compiled = get_de_compiler(model_saveat.de.de)(pc)

    u0 = calculate_initial_state(model_saveat, θ, η, const_covariates_i)
    prob = ODEProblem(get_de_f!(model_saveat.de.de), u0, ind.tspan, compiled)
    sol = solve(prob, Tsit5(); saveat = ind.saveat, save_everystep = false, dense = false)
    sol_accessors = get_de_accessors_builder(model_saveat.de.de)(sol, compiled)

    loglik = 0.0
    for (i, y) in enumerate(ind.series.obs.y)
        varying_covariates = _varying_at(ind, i)
        obs = calculate_formulas_obs(
            model_saveat, θ, η, const_covariates_i, varying_covariates, sol_accessors
        )
        loglik += logpdf(obs.y, y)
    end
    @test isfinite(loglik)
end

@testset "DataModel ODE: coarser-level random effect in preDE" begin
    model = @Model begin
        @fixedEffects begin
            lk = RealNumber(log(0.5))
            ω = RealNumber(0.3, scale = :log)
            ψ = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.2, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
            u = RandomEffect(Normal(0.0, ψ); column = :SITE)
        end
        @preDifferentialEquation begin
            k = exp(lk + η + u)
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    df = DataFrame(
        ID = ["a", "a", "b", "b", "c", "c"],
        SITE = ["s1", "s1", "s1", "s1", "s2", "s2"],
        t = [0.5, 1.0, 0.5, 1.0, 0.5, 1.0],
        y = [0.8, 0.6, 0.75, 0.55, 0.9, 0.7]
    )
    # site constant within each individual: allowed, and the joint log density is finite
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_params(dm; scale = :untransformed)
    @test isfinite(complete_data_loglikelihood(dm, θ; eta = :mean))
    # site varying within an individual: rejected. For a DE model the general
    # within-primary check fires first, so the preDE validator is exercised directly.
    df_bad = copy(df)
    df_bad.SITE[2] = "s2"
    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)
    @test_throws "preDifferentialEquation uses random effect u" NoLimits._validate_prede_random_effects(
        model, df_bad, :ID
    )
    @test NoLimits._validate_prede_random_effects(model, df, :ID) === nothing
end

@testset "constant covariate vector in a numerically solved DE" begin
    model = @Model begin
        @fixedEffects begin
            r = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:WT, :AGE]; constant_on = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ r * (x.WT / 70) * x1 * (1 - x1 / 10)
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    ts = collect(0.0:1.0:7.0)
    mean_y = 10 ./ (1 .+ 9 .* exp.(-0.6 .* ts))
    df = DataFrame(ID = 1, t = ts, WT = 84.0, AGE = 40.0, y = mean_y .+ 0.1 .* sin.(3 .* ts))
    dm = DataModel(set_solver_config(model; alg = Tsit5()), df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    @test NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray()) ≈ sum(logpdf.(Normal.(mean_y, 0.3), df.y)) rtol = 1.0e-4
    # its values are packed like other numbers, so the dual numbers of a solve stay compressed
    @test NoLimits._slot_dual_free(NoLimits._flat_slot(ComponentArray(WT = 84.0, AGE = 40.0), 1))
end

@testset "a solve does not write to the interpolants of the DataModel" begin
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = LagrangeInterpolation)
        end
        @DifferentialEquation begin
            D(x1) ~ -k * tanh(x1) + w(t)
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    ts = collect(0.0:1.0:7.0)
    df = DataFrame(ID = fill(1, 8), t = ts, w = 1.0 .+ 0.5 .* sin.(ts), y = 1.0 .+ 0.3 .* ts)
    dm = DataModel(set_solver_config(model; alg = Tsit5()), df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    # concurrent fits share the DataModel: a solve must not write to its interpolants
    itp = NoLimits.get_dyn(NoLimits.get_series(NoLimits.get_individuals(dm)[1])).w
    fill!(itp.idxs, 0)
    @test isfinite(NoLimits._loglikelihood_individual(dm, 1, θ, ComponentArray(), build_ll_cache(dm; force_saveat = true)))
    @test all(iszero, itp.idxs)
end
