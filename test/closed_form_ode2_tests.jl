using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using OrdinaryDiffEq
using Random
using ForwardDiff
using FiniteDifferences
using LinearAlgebra
using DataInterpolations

# Two-state decoupled diagonal-linear PK-flavored model (constant forcing on x2),
# no random effects → fit with MLE. Built once, reused across the oracle tests.
function _cf_diag2_model(cf::Symbol = :auto)
    m = @Model begin
        @fixedEffects begin
            k1 = RealNumber(0.5, scale = :log)
            k2 = RealNumber(0.3, scale = :log)
            Input = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -k1 * x1
            D(x2) ~ -k2 * x2 + Input
        end
        @initialDE begin
            x1 = 1.0
            x2 = 0.5
        end
        @formulas begin
            y ~ Normal(x1(t) + x2(t), σ)
        end
    end
    return set_solver_config(m; saveat_mode = :saveat, closed_form = cf)
end

function _cf_diag2_df()
    return DataFrame(
        ID = [1, 1, 1, 2, 2, 2], t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        y = [1.5, 1.0, 0.8, 1.4, 0.95, 0.75]
    )
end

# Second half of the closed-form ODE tests (split from closed_form_ode_tests.jl
# for CI shard balance; the halves run in different shards and are
# self-contained — the _cf_diag2_* helpers above are shared by both).
@testset "closed-form fit matches numerical (single state, Laplace)" begin
    res_cf = fit_model(fx_ode_dm(), NoLimits.Laplace())
    dm_off = DataModel(
        set_solver_config(
            fx_ode_model(); saveat_mode = :saveat,
            closed_form = :off
        ),
        fx_ode_df(); primary_id = :ID, time_col = :t
    )
    res_off = fit_model(dm_off, NoLimits.Laplace())
    @test NoLimits.get_objective(res_cf) ≈ NoLimits.get_objective(res_off) rtol = 1.0e-5
    p_cf = NoLimits.get_params(res_cf; scale = :untransformed)
    p_off = NoLimits.get_params(res_off; scale = :untransformed)
    @test collect(p_cf) ≈ collect(p_off) rtol = 1.0e-4
end

@testset "closed-form fit matches numerical (two-state, MLE)" begin
    df = _cf_diag2_df()
    dm_cf = DataModel(_cf_diag2_model(:auto), df; primary_id = :ID, time_col = :t)
    dm_off = DataModel(_cf_diag2_model(:off), df; primary_id = :ID, time_col = :t)
    res_cf = fit_model(dm_cf, NoLimits.MLE())
    res_off = fit_model(dm_off, NoLimits.MLE())
    @test NoLimits.get_objective(res_cf) ≈ NoLimits.get_objective(res_off) rtol = 1.0e-5
    @test collect(
        NoLimits.get_params(
            res_cf;
            scale = :untransformed
        )
    ) ≈
        collect(NoLimits.get_params(res_off; scale = :untransformed)) rtol = 1.0e-4
    # the closed-form path reads the saveat grid on every evaluation: keep it concrete,
    # and keep `sol` out of a Core.Box in `_ll_solve_de`
    cache = NoLimits.build_likelihood_cache(dm_cf; force_saveat = true)
    @test isconcretetype(eltype(NoLimits.get_saveat_cache(cache)))
    @test isconcretetype(
        only(
            Base.return_types(
                NoLimits._ll_saveat,
                Base.typesof(cache, 1, NoLimits.get_individuals(dm_cf)[1])
            )
        )
    )
    @test !any(
        ci -> any(st -> occursin("Core.Box", string(st)), ci.code),
        code_lowered(NoLimits._ll_solve_de)
    )
end

@testset "closed-form fit matches numerical (Bateman chain, MLE)" begin
    # Sequential two-compartment chain (:bateman mode — scalar Bateman closed form).
    # Exercises the scalar chain path and its ForwardDiff gradient (fit-driven).
    function chain(cf)
        m = @Model begin
            @fixedEffects begin
                k1 = RealNumber(0.7, scale = :log)
                k2 = RealNumber(0.4, scale = :log)
                σ = RealNumber(0.3, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @DifferentialEquation begin
                D(x1) ~ -k1 * x1
                D(x2) ~ k1 * x1 - k2 * x2
            end
            @initialDE begin
                x1 = 1.0
                x2 = 0.0
            end
            @formulas begin
                y ~ Normal(x2(t), σ)
            end
        end
        set_solver_config(m; saveat_mode = :saveat, closed_form = cf)
    end
    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2], t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        y = [0.2, 0.35, 0.3, 0.25, 0.4, 0.28]
    )
    dm_cf = DataModel(chain(:auto), df; primary_id = :ID, time_col = :t)
    @test get_closed_form_plan(dm_cf).mode === :bateman
    dm_off = DataModel(chain(:off), df; primary_id = :ID, time_col = :t)
    res_cf = fit_model(dm_cf, NoLimits.MLE())
    res_off = fit_model(dm_off, NoLimits.MLE())
    @test NoLimits.get_objective(res_cf) ≈ NoLimits.get_objective(res_off) rtol = 1.0e-5
    @test collect(
        NoLimits.get_params(
            res_cf;
            scale = :untransformed
        )
    ) ≈
        collect(NoLimits.get_params(res_off; scale = :untransformed)) rtol = 1.0e-4
end

@testset "closed-form matches numerical (PKPD events)" begin
    # Mid-trajectory doses/infusions: closed form splits the trajectory at event
    # breakpoints. Compare the marginal log-likelihood at FIXED params (isolates the
    # event solve from optimizer sensitivity on sparse dosing data).
    function pk(cf)
        m = @Model begin
            @fixedEffects begin
                k = RealNumber(0.2, scale = :log)
                σ = RealNumber(5.0, scale = :log)
            end
            @covariates begin
                t = Covariate()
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
        set_solver_config(m; saveat_mode = :saveat, closed_form = cf)
    end
    kw = (;
        primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT,
        rate_col = :RATE, cmt_col = :CMT,
    )
    ll_match(df) = begin
        dm_off = DataModel(pk(:off), df; kw...)
        dm_cf = DataModel(pk(:auto), df; kw...)
        @test get_closed_form_plan(dm_cf).eligible
        r = fit_model(dm_off, NoLimits.MLE())
        NoLimits.get_loglikelihood(dm_cf, r), NoLimits.get_loglikelihood(dm_off, r)
    end
    # initial (t0) + mid-trajectory bolus
    a, b = ll_match(
        DataFrame(
            ID = [1, 1, 1, 1, 2, 2, 2, 2],
            t = [0.0, 2.0, 5.0, 8.0, 0.0, 2.0, 5.0, 8.0], EVID = [1, 0, 1, 0, 1, 0, 1, 0],
            AMT = [100.0, 0, 50.0, 0, 100.0, 0, 50.0, 0], RATE = zeros(8), CMT = fill(1, 8),
            y = [missing, 60.0, missing, 25.0, missing, 65.0, missing, 28.0]
        )
    )
    @test a ≈ b rtol = 1.0e-4
    # zero-order infusion over [0, 3]
    a, b = ll_match(
        DataFrame(
            ID = [1, 1, 1, 1, 2, 2, 2, 2],
            t = [0.0, 2.0, 4.0, 6.0, 0.0, 2.0, 4.0, 6.0], EVID = [1, 0, 0, 0, 1, 0, 0, 0],
            AMT = [30.0, 0, 0, 0, 30.0, 0, 0, 0], RATE = [10.0, 0, 0, 0, 10.0, 0, 0, 0],
            CMT = fill(1, 8), y = [missing, 15.0, 12.0, 7.0, missing, 16.0, 13.0, 8.0]
        )
    )
    @test a ≈ b rtol = 1.0e-4
end

@testset "closed-form Bateman with a forced upstream compartment (#112)" begin
    # An infusion event dosing the DEPOT adds constant forcing to the upstream state,
    # which the Bateman kernel (initial-value propagation only) cannot represent — it
    # must fall back to the matrix-exp form. Tight solver tolerances so the comparison
    # measures the closed form, not solver error.
    function oral(cf)
        m = @Model begin
            @fixedEffects begin
                ka = RealNumber(0.7, scale = :log)
                ke = RealNumber(0.2, scale = :log)
                σ = RealNumber(5.0, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @DifferentialEquation begin
                D(depot) ~ -ka * depot
                D(central) ~ ka * depot - ke * central
            end
            @initialDE begin
                depot = 0.0
                central = 0.0
            end
            @formulas begin
                y ~ Normal(central(t), σ)
            end
        end
        set_solver_config(
            m; alg = Vern9(), saveat_mode = :saveat, closed_form = cf,
            kwargs = (; reltol = 1.0e-12, abstol = 1.0e-12)
        )
    end
    # bolus at t0 (depot), infusion into the depot at t=6, reset of central at t=12
    df = DataFrame(
        ID = fill(1, 7), t = [0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0],
        EVID = [1, 0, 0, 1, 0, 2, 0], AMT = [100.0, 0, 0, 30.0, 0, 5.0, 0],
        RATE = [0.0, 0, 0, 10.0, 0, 0, 0], CMT = [1, 1, 1, 1, 1, 2, 1],
        y = [missing, 60.0, 40.0, missing, 25.0, missing, 20.0]
    )
    kw = (;
        primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT,
        rate_col = :RATE, cmt_col = :CMT,
    )
    dm_cf = DataModel(oral(:auto), df; kw...)
    dm_off = DataModel(oral(:off), df; kw...)
    @test get_closed_form_plan(dm_cf).mode === :bateman
    θ = get_θ0_untransformed(get_fixed(get_model(dm_cf)))
    η = ComponentArray(NamedTuple())
    ll_cf = NoLimits.conditional_loglikelihood(dm_cf, 1, θ, η)
    ll_off = NoLimits.conditional_loglikelihood(dm_off, 1, θ, η)
    @test ll_cf ≈ ll_off atol = 1.0e-8
    # #153: an observation at the same time as an event (here the EVID=2 reset at t=12,
    # plus a RATE dose on the DOWNSTREAM compartment) must see the PRE-event state, the
    # numerical path's convention.
    df2 = DataFrame(
        ID = fill(1, 8), t = [0.0, 2.0, 6.0, 6.0, 8.0, 12.0, 12.0, 16.0],
        EVID = [1, 0, 0, 1, 0, 0, 2, 0], AMT = [100.0, 0, 0, 30.0, 0, 0, 0.0, 0],
        RATE = [0.0, 0, 0, 15.0, 0, 0, 0, 0], CMT = [1, 1, 1, 2, 1, 1, 2, 1],
        y = [missing, 60.0, 40.0, missing, 25.0, 22.0, missing, 20.0]
    )
    dm_cf2 = DataModel(oral(:auto), df2; kw...)
    dm_off2 = DataModel(oral(:off), df2; kw...)
    @test get_closed_form_plan(dm_cf2).mode === :bateman
    @test NoLimits.conditional_loglikelihood(
        dm_cf2, 1, θ, η
    ) ≈
        NoLimits.conditional_loglikelihood(dm_off2, 1, θ, η) atol = 1.0e-8
end

@testset "closed-form/numerical split (partial)" begin
    # Linear PK compartment x1 (closed-form) driving a nonlinear PD state x2
    # (numerical, reads x1(t) from the closed form). Compare marginal loglik at
    # fixed params to the full numerical solve.
    function pkpd(cf; alg = nothing, kw...)
        m = @Model begin
            @fixedEffects begin
                k = RealNumber(0.5, scale = :log)
                kin = RealNumber(1.0)
                kout = RealNumber(0.3, scale = :log)
                σ = RealNumber(0.3, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @DifferentialEquation begin
                D(x1) ~ -k * x1
                D(x2) ~ kin * x1 - kout * x2^2
            end
            @initialDE begin
                x1 = 1.0
                x2 = 0.0
            end
            @formulas begin
                y ~ Normal(x2(t), σ)
            end
        end
        set_solver_config(m; alg = alg, saveat_mode = :saveat, closed_form = cf, kw...)
    end
    df = DataFrame(
        ID = [1, 1, 1, 1, 2, 2, 2, 2],
        t = [0.5, 1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 4.0],
        y = [0.4, 0.6, 0.7, 0.5, 0.45, 0.62, 0.68, 0.52]
    )
    # partial (linear/nonlinear split) is opt-in via :all (not in the fast :auto set)
    dm_cf = DataModel(pkpd(:all), df; primary_id = :ID, time_col = :t)
    plan = get_closed_form_plan(dm_cf)
    @test plan.eligible
    @test plan.cf_states == [1]          # only the linear PK state is closed-form
    @test length(plan.cf_states) < plan.n # partial (hybrid) solve
    @test !get_closed_form_plan(
        DataModel(
            pkpd(:auto), df; primary_id = :ID,
            time_col = :t
        )
    ).eligible          # :auto keeps the split numerical
    dm_off = DataModel(pkpd(:off), df; primary_id = :ID, time_col = :t)
    r = fit_model(dm_off, NoLimits.MLE())
    @test NoLimits.get_loglikelihood(dm_cf, r) ≈ NoLimits.get_loglikelihood(dm_off, r) rtol = 1.0e-5

    # Stiff solver: the hybrid's reduced problem uses a clock state so it stays
    # autonomous and the ForwardDiff objective gradient does not nest Duals through
    # the implicit solver's time-gradient. The fit must run (not error) and agree.
    dm_cf_s = DataModel(pkpd(:all; alg = Rodas5P()), df; primary_id = :ID, time_col = :t)
    dm_off_s = DataModel(pkpd(:off; alg = Rodas5P()), df; primary_id = :ID, time_col = :t)
    r_s = fit_model(dm_off_s, NoLimits.MLE())
    @test isfinite(NoLimits.get_objective(fit_model(dm_cf_s, NoLimits.MLE())))
    @test NoLimits.get_loglikelihood(dm_cf_s, r_s) ≈ NoLimits.get_loglikelihood(dm_off_s, r_s) rtol = 1.0e-4

    # The hybrid's numerical solve honours fallback_alg (#428): stiff kout exhausts the
    # Tsit5 step budget, the Rodas5P retry must match the stiff-solver reference.
    fbkw = (; kwargs = (; maxiters = 300, abstol = 1.0e-8, reltol = 1.0e-8))
    θs = get_θ0_untransformed(get_model(dm_cf).fixed.fixed)
    vs = collect(θs)
    vs[3] = 1.0e5
    llf(dm) = v -> NoLimits.loglikelihood(
        dm, ComponentArray(v, getaxes(θs)), NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θs)
    )
    f_nofb = llf(DataModel(pkpd(:all; alg = Tsit5(), fbkw...), df; primary_id = :ID, time_col = :t))
    f_fb = llf(DataModel(pkpd(:all; alg = Tsit5(), fallback_alg = Rodas5P(), fbkw...), df; primary_id = :ID, time_col = :t))
    f_ref = llf(DataModel(pkpd(:all; alg = Rodas5P(), fbkw...), df; primary_id = :ID, time_col = :t))
    @test f_nofb(vs) == -Inf
    @test f_fb(vs) ≈ f_ref(vs) rtol = 1.0e-8
    @test ForwardDiff.gradient(f_fb, vs) ≈ ForwardDiff.gradient(f_ref, vs) rtol = 1.0e-6

    # A dynamic covariate in the numerical part: the split solve stops at its knots and
    # never evaluates it past the last one.
    m_dyn = @Model begin
        @fixedEffects begin
            ka = RealNumber(0.9; scale = :log)
            vm = RealNumber(2.0; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = ConstantInterpolation)
        end
        @DifferentialEquation begin
            D(gut) ~ -ka * gut
            D(c) ~ ka * gut - vm * c / (1.0 + c) + w(t)
        end
        @initialDE begin
            gut = 6.0
            c = 0.5
        end
        @formulas begin
            y ~ Normal(c(t), σ)
        end
    end
    kn = [0.0, 0.8, 2.0, 3.5, 5.0, 6.5, 8.0]
    df_dyn = DataFrame(
        ID = 1, t = kn, w = [1.0, 3.0, 0.5, 2.0, 4.0, 1.0, 2.5],
        y = [0.7, 2.3, 2.9, 2.0, 2.5, 3.6, 2.4]
    )
    lls = map((:all, :off)) do cf
        m = set_solver_config(
            m_dyn; closed_form = cf, kwargs = (; abstol = 1.0e-11, reltol = 1.0e-11)
        )
        dm = DataModel(m, df_dyn; primary_id = :ID, time_col = :t)
        θd = NoLimits.get_params(dm; scale = :untransformed)
        NoLimits.loglikelihood(dm, θd, ComponentArray())
    end
    @test isfinite(lls[1])
    @test lls[1] ≈ lls[2] rtol = 1.0e-6

    # A state read at a parameter time: the split solve takes no extra stops for Enzyme
    # reverse, so the fit refuses it; the numerical path is accepted (#568).
    m_lag = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5, scale = :log)
            τ = RealNumber(0.3)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1
            D(x2) ~ x1 - k * x2^2
        end
        @initialDE begin
            x1 = 1.0
            x2 = 0.0
        end
        @formulas begin
            y ~ Normal(x2(t - τ), σ)
        end
    end
    mle_enz = NoLimits.MLE(; adtype = NoLimits.Optimization.AutoEnzyme())
    dm_lag(cf) = DataModel(set_solver_config(m_lag; closed_form = cf), df; primary_id = :ID, time_col = :t)
    plan_lag = get_closed_form_plan(dm_lag(:all))
    @test plan_lag.eligible && length(plan_lag.cf_states) < plan_lag.n
    @test_throws ArgumentError NoLimits._check_enzyme_param_times(dm_lag(:all), mle_enz)
    @test_throws "parameter-dependent time" fit_model(dm_lag(:all), mle_enz)
    @test NoLimits._check_enzyme_param_times(dm_lag(:off), mle_enz) === nothing
    # a forward mode is refused as well: the optimizer's gradient is taken in reverse (#606)
    EC = Base.get_extension(NoLimits, :NoLimitsEnzymeCoreExt).EnzymeCore
    mle_fwd = NoLimits.MLE(; adtype = NoLimits.Optimization.AutoEnzyme(; mode = EC.Forward))
    @test_throws "parameter-dependent time" fit_model(dm_lag(:all), mle_fwd)
    @test NoLimits._check_enzyme_param_times(dm_lag(:off), mle_fwd) === nothing
end

# Bidirectional two-compartment (genuinely `:linear`, so opt-in via `closed_form = :all`)
# with a random effect on clearance. The Laplace inner Hessian drives nested Duals
# through `_cf_matexp`.
function _cf_twocmt_re_model(cf::Symbol)
    m = @Model begin
        @fixedEffects begin
            k10 = RealNumber(0.5, scale = :log)
            k12 = RealNumber(0.3, scale = :log)
            k21 = RealNumber(0.2, scale = :log)
            ω = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.05, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ -(k10 * exp(η) + k12) * x1 + k21 * x2
            D(x2) ~ k12 * x1 - k21 * x2
        end
        @initialDE begin
            x1 = 1.0
            x2 = 0.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    return set_solver_config(m; saveat_mode = :saveat, closed_form = cf)
end

function _cf_twocmt_re_df()
    ts = [0.5, 1.0, 2.0]
    rates = [0.45, 0.75, 0.6, 0.95, 0.55]   # between-ID spread keeps ω identified
    noise = [
        0.01, -0.02, 0.015, -0.01, 0.02, -0.015, 0.005, 0.01, -0.02, 0.012,
        -0.008, 0.018, -0.011, 0.007, -0.016,
    ]
    return DataFrame(
        ID = repeat(1:length(rates), inner = length(ts)),
        t = repeat(ts, length(rates)),
        y = vec([0.9 * exp(-r * t) for t in ts, r in rates]) .+ noise
    )
end

@testset "closed-form :linear under nested Duals" begin
    # Derivative correctness of `_cf_matexp` at 1st and 2nd ForwardDiff order.
    A(p) = [-(p[1] + p[2]) p[3] p[4]; p[2] -p[3] 0.0; 0.0 0.0 0.0]
    w = [0.3, -0.7, 1.1, 0.2, 0.9, -0.4, 0.5, 0.15, -0.25]
    f(p) = sum(vec(NoLimits._cf_matexp(A(p) .* 1.7)) .* w)
    p0 = [0.5, 0.3, 0.2, 0.4]
    fd = central_fdm(5, 1)
    @test ForwardDiff.gradient(f, p0) ≈ FiniteDifferences.grad(fd, f, p0)[1] rtol = 1.0e-6 atol = 1.0e-9
    H = ForwardDiff.hessian(f, p0)
    H_fd = FiniteDifferences.jacobian(fd, x -> ForwardDiff.gradient(f, x), p0)[1]
    @test H ≈ H_fd rtol = 1.0e-6 atol = 1.0e-9
    @test H ≈ H'

    # Nested-Dual value and first partials match the Float64 and single-Dual paths.
    Mv = A(p0) .* 1.7
    d1 = ForwardDiff.Dual{:t1}.(Mv, 1.0)
    E2 = NoLimits._cf_matexp(ForwardDiff.Dual{:t2}.(d1, 1.0))
    @test ForwardDiff.value.(ForwardDiff.value.(E2)) ≈ exp(Mv)
    @test ForwardDiff.partials.(ForwardDiff.value.(E2), 1) ≈
        ForwardDiff.partials.(NoLimits._cf_matexp(d1), 1)

    # Finite entries whose 1-norm overflows: a numeric DomainError on every eltype path,
    # not an InexactError from the scaling-and-squaring count.
    Mo = [-1.2e308 0.0 0.0; 0.7e308 -1.0 0.0; 0.6e308 1.0 0.0]
    Mo1 = ForwardDiff.Dual{:t1}.(Mo, 1.0)
    for g in (
            () -> NoLimits._matexp_pade(Mo), () -> NoLimits._matexp(Mo),
            () -> NoLimits._cf_matexp(Mo), () -> NoLimits._cf_matexp(Mo1),
            () -> NoLimits._cf_matexp(ForwardDiff.Dual{:t2}.(Mo1, 1.0)),
        )
        @test_throws DomainError g()
    end

    # Two-state scalar kernel (#675) against the augmented-matrix exponential, through
    # every branch: confluent, near-singular, complex, stiff, forced and unforced.
    expv_ref(A, b, x0, Δ) = (NoLimits._cf_matexp(NoLimits._cf_augmented(A, b) .* Δ) * vcat(x0, one(eltype(x0))))[1:2]
    for A in (
                [-0.565 0.075; 0.19 -0.075], [-0.5 0.0; 0.5 -0.5], [-0.2 0.1; 0.2 -0.1],
                [-0.3 -0.8; 0.9 -0.2], [-50.0 0.01; 49.0 -0.02],
            ),
            Δ in (1.0e-3, 0.7, 5.0, 300.0), b in ([0.0, 0.0], [0.4, -0.2])
        x0 = [2.0, 0.5]
        @test NoLimits._cf_expv(A, b, x0, Δ) ≈ expv_ref(A, b, x0, Δ) rtol = 1.0e-10
        g(p) = sum(NoLimits._cf_expv(A .* p[1], b .* p[2], x0, Δ * p[3]) .* [0.7, -1.3])
        gr(p) = sum(expv_ref(A .* p[1], b .* p[2], x0, Δ * p[3]) .* [0.7, -1.3])
        @test ForwardDiff.gradient(g, ones(3)) ≈ ForwardDiff.gradient(gr, ones(3)) rtol = 1.0e-8 atol = 1.0e-12
        @test ForwardDiff.hessian(g, ones(3)) ≈ ForwardDiff.hessian(gr, ones(3)) rtol = 1.0e-7 atol = 1.0e-10
    end

    # Laplace fit (nested Duals in the inner Hessian) and Wald UQ on that fit.
    df = _cf_twocmt_re_df()
    dm_all = DataModel(_cf_twocmt_re_model(:all), df; primary_id = :ID, time_col = :t)
    dm_off = DataModel(_cf_twocmt_re_model(:off), df; primary_id = :ID, time_col = :t)
    @test get_closed_form_plan(dm_all).mode === :linear
    # A finite k12 whose augmented matrix overflows in 1-norm at Δ = 2: the likelihood is
    # -Inf like other failed solves, and the nested-Dual Hessian does not throw.
    θo = NoLimits.get_params(dm_all; scale = :untransformed)
    θo.k12 = 0.6e308
    _, batches_o, cc_o = NoLimits.build_re_batch_infos(dm_all, NamedTuple())
    @test complete_data_loglikelihood(dm_all, batches_o[1], θo, [0.0]; const_cache = cc_o) == -Inf
    @test complete_data_loglikelihood_hessian(dm_all, batches_o[1], θo, [0.0]; const_cache = cc_o) isa AbstractMatrix
    # k12/k21 held fixed: with only x1 observed they sit on a flat ridge, which would
    # make the two optimizer paths land far apart for no path-related reason.
    cst = (k12 = 0.3, k21 = 0.2)
    res_all = fit_model(dm_all, NoLimits.Laplace(); constants = cst)
    res_off = fit_model(dm_off, NoLimits.Laplace(); constants = cst)
    @test NoLimits.get_objective(res_all) ≈ NoLimits.get_objective(res_off) rtol = 1.0e-4
    @test collect(
        NoLimits.get_params(
            res_all;
            scale = :untransformed
        )
    ) ≈
        collect(NoLimits.get_params(res_off; scale = :untransformed)) rtol = 1.0e-2
    # Same params, both paths: isolates the closed-form solve from optimizer noise.
    @test NoLimits.get_loglikelihood(
        dm_all,
        res_off
    ) ≈ NoLimits.get_loglikelihood(dm_off, res_off) rtol = 1.0e-5
    @test compute_uq(
        res_all; method = :wald, n_draws = 20,
        rng = Random.Xoshiro(11)
    ) !== nothing
end

@testset "closed-form two-state :linear under :auto with events (#675)" begin
    # Bolus, infusion and reset on the default (:auto) closed form, against a tight
    # numerical solve at fixed parameters and η.
    df = DataFrame(
        ID = fill(1, 8), t = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
        EVID = [1, 0, 1, 0, 2, 0, 0, 0], AMT = [1.0, 0, 2.0, 0, 0.3, 0, 0, 0],
        RATE = [0.0, 0, 4.0, 0, 0, 0, 0, 0], CMT = [1, 1, 1, 1, 2, 1, 1, 1],
        y = [missing, 1.6, missing, 1.9, missing, 1.2, 1.0, 0.6]
    )
    kw = (; primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT)
    m_auto = set_solver_config(_cf_twocmt_re_model(:auto); saveat_mode = :saveat)
    m_off = set_solver_config(
        _cf_twocmt_re_model(:off); saveat_mode = :saveat, closed_form = :off,
        kwargs = (; abstol = 1.0e-12, reltol = 1.0e-12)
    )
    dm_auto = DataModel(m_auto, df; kw...)
    dm_off = DataModel(m_off, df; kw...)
    @test get_closed_form_plan(dm_auto).mode === :linear
    @test !get_closed_form_plan(dm_off).eligible
    θ = NoLimits.get_params(dm_auto; scale = :untransformed)
    lls = map((dm_auto, dm_off)) do dm
        _, b, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        complete_data_loglikelihood(dm, b[1], θ, [0.2]; const_cache = cc)
    end
    @test isfinite(lls[1])
    @test lls[1] ≈ lls[2] rtol = 1.0e-8
end

@testset "closed-form and numerical simulate agree" begin
    # Exercises the simulation consumer (and, transitively, the shared solve helper
    # on a dense/off-grid path). Same RNG → identical noise draws, so simulated
    # outcomes agree up to the closed-form vs numerical state difference.
    df = _cf_diag2_df()
    dm_cf = DataModel(_cf_diag2_model(:auto), df; primary_id = :ID, time_col = :t)
    dm_off = DataModel(_cf_diag2_model(:off), df; primary_id = :ID, time_col = :t)
    s_cf = simulate_data(dm_cf; rng = MersenneTwister(1), replace_missings = true)
    s_off = simulate_data(dm_off; rng = MersenneTwister(1), replace_missings = true)
    @test s_cf.y ≈ s_off.y rtol = 1.0e-5
end

@testset "closed form with a stepwise covariate in a rate" begin
    m = @Model begin
        @fixedEffects begin
            ka = RealNumber(1.2; scale = :log)
            ke = RealNumber(0.4; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = ConstantInterpolation)
        end
        @DifferentialEquation begin
            D(gut) ~ -ka * gut
            D(c) ~ ka * gut - ke * w(t) * c
        end
        @initialDE begin
            gut = 6.0
            c = 0.5
        end
        @formulas begin
            y ~ Normal(c(t), σ)
        end
    end
    df = DataFrame(
        ID = 1, t = [0.0, 0.8, 2.0, 3.5, 5.0, 6.5, 8.0], w = [1.0, 3.0, 0.5, 2.0, 2.0, 1.0, 2.5],
        y = [0.7, 2.3, 2.9, 1.0, 0.5, 0.3, 0.1]
    )
    dms = map((:auto, :off)) do cf
        mc = set_solver_config(m; closed_form = cf, kwargs = (; abstol = 1.0e-12, reltol = 1.0e-12))
        DataModel(mc, df; primary_id = :ID, time_col = :t)
    end
    @test get_closed_form_plan(dms[1]).eligible
    @test !get_closed_form_plan(dms[2]).eligible
    @test !NoLimits._saem_resolve_auto_chains(nothing, dms[1])     # one chain, as for the numerical solution
    θ = NoLimits.get_params(dms[1]; scale = :untransformed)
    v = collect(θ)
    f(dm) = x -> NoLimits.loglikelihood(dm, ComponentArray(x, getaxes(θ)), ComponentArray())
    @test f(dms[1])(v) ≈ f(dms[2])(v) rtol = 1.0e-8
    @test ForwardDiff.gradient(f(dms[1]), v) ≈ ForwardDiff.gradient(f(dms[2]), v) rtol = 1.0e-6
    # nor do SAEM's chains change for three to eight states, which `:all` always solved exactly
    m3 = @Model begin
        @fixedEffects begin
            ke = RealNumber(0.4; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(gut) ~ -1.2 * gut
            D(c) ~ 1.2 * gut - ke * c - 0.2 * c + 0.1 * p
            D(p) ~ 0.2 * c - 0.1 * p
        end
        @initialDE begin
            gut = 6.0
            c = 0.5
            p = 0.0
        end
        @formulas begin
            y ~ Normal(c(t), σ)
        end
    end
    for (cf, more_chains) in ((:auto, false), (:all, true))
        dm3 = DataModel(set_solver_config(m3; closed_form = cf), df; primary_id = :ID, time_col = :t)
        @test get_closed_form_plan(dm3).mode === :newton
        @test NoLimits._saem_resolve_auto_chains(nothing, dm3) == more_chains
    end
end
