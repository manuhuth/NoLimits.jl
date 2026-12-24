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

# Part 1 of 2 (part 2: closed_form_ode2_tests.jl, split for CI shard balance —
# the halves run in different shards).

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

@testset "closed-form scalar arithmetic" begin
    # x(Δ) = exp(aΔ)x0 + (b/a)(exp(aΔ)-1) for a ≠ 0
    a, b, x0, Δ = -0.7, 0.4, 1.3, 2.0
    ref = exp(a * Δ) * x0 + (b / a) * (exp(a * Δ) - 1)
    @test NoLimits._cf_state_value(a, b, x0, Δ) ≈ ref rtol = 1.0e-12
    # a → 0 limit is x0 + b·Δ (exactly, and continuously)
    @test NoLimits._cf_state_value(0.0, 0.4, 1.3, 2.0) ≈ 1.3 + 0.4 * 2.0 rtol = 1.0e-12
    @test NoLimits._cf_state_value(1.0e-10, 0.4, 1.3, 2.0) ≈ 1.3 + 0.4 * 2.0 rtol = 1.0e-6
    # Decaying tails keep relative accuracy and stay nonnegative (no x0 cancellation).
    @test NoLimits._cf_state_value(-1.0, 0.0, 100.0, 40.0) ≈ 100 * exp(-40.0) rtol = 1.0e-12
    @test NoLimits._cf_state_value(-0.75, 1.0e-14, 2.0, 48.0) ≈
        Float64(exp(big(-36.0)) * 2 + (big(1.0e-14) / big(-0.75)) * expm1(big(-36.0))) rtol = 1.0e-12
    @test all(NoLimits._cf_state_value(-k, 0.0, 7.3, 40.0) >= 0 for k in 0.75:0.01:1.25)
    @test NoLimits._phi_expm1(0.0) ≈ 1.0
    @test NoLimits._phi_expm1(1.0e-6) ≈ expm1(1.0e-6) / 1.0e-6 rtol = 1.0e-9
    @test NoLimits._phi_expm1(0.5) ≈ expm1(0.5) / 0.5 rtol = 1.0e-12
    # Fourth derivatives, as in the exact Laplace Hessian, next to the removable singularity:
    # φ⁗(z) = Σ z^j / (j! (j + 5)), and the even terms of that for sinhc.
    d(f) = z -> ForwardDiff.derivative(f, z)
    for z in (1.1e-4, 1.1e-3, 9.0e-3, 1.1e-2)
        ref(js) = sum(z^j / (factorial(j) * (j + 5)) for j in js)
        @test d(d(d(d(NoLimits._phi_expm1))))(z) ≈ ref(0:8) rtol = 1.0e-5
        @test d(d(d(d(NoLimits._sinhc))))(z) ≈ ref(0:2:8) rtol = 1.0e-5
    end
    # Bateman divided difference (e^{pΔ}-e^{qΔ})/(p-q): distinct, confluent, and
    # near-confluent (the sinh form must stay stable through p = q — no 1/(p-q)).
    p, q, Δ2 = -1.2, -0.4, 2.0
    @test NoLimits._cf_expdd(p, q, Δ2) ≈ (exp(p * Δ2) - exp(q * Δ2)) / (p - q) rtol = 1.0e-12
    @test NoLimits._cf_expdd(-0.5, -0.5, 3.0) ≈ 3.0 * exp(-0.5 * 3.0) rtol = 1.0e-12
    @test NoLimits._cf_expdd(-0.5, -0.5 + 1.0e-10, 3.0) ≈ 3.0 * exp(-0.5 * 3.0) rtol = 1.0e-6
    # Large |p - q|Δ: exp(mΔ) underflows while sinh overflows; must stay finite.
    @test NoLimits._cf_expdd(-3.0, -0.1, 720.0) ≈ exp(-72.0) / 2.9 rtol = 1.0e-12
    @test NoLimits._cf_expdd(-0.1, -3.0, 720.0) ≈ exp(-72.0) / 2.9 rtol = 1.0e-12
    @test isfinite(ForwardDiff.derivative(p -> NoLimits._cf_expdd(p, -0.1, 720.0), -3.0))
end

@testset "closed-form eligibility detection" begin
    # single-state linear + additive RE (fx_ode_model) → eligible
    dm = fx_ode_dm()
    plan = get_closed_form_plan(dm)
    @test plan.eligible
    @test plan.mode === :diagonal
    @test plan.n == 1

    # two-state decoupled diagonal with constant forcing → eligible, n = 2
    dm2 = DataModel(_cf_diag2_model(:auto), _cf_diag2_df(); primary_id = :ID, time_col = :t)
    @test get_closed_form_plan(dm2).eligible
    @test get_closed_form_plan(dm2).n == 2
    # Dense mode with an unforced cache (UQ, `build_likelihood_cache` default): same
    # values, without materializing the closed form on a plotting grid.
    dm2_dense = DataModel(
        set_solver_config(_cf_diag2_model(:auto); saveat_mode = :dense), _cf_diag2_df();
        primary_id = :ID, time_col = :t
    )
    θ2 = NoLimits.get_params(dm2; scale = :untransformed)
    c2 = build_likelihood_cache(dm2_dense)
    @test isempty(solve_individual(dm2_dense, 1, θ2, ComponentArray(); cache = c2).x1.sol.t)
    @test NoLimits.loglikelihood(dm2_dense, θ2, ComponentArray(); cache = c2) ≈
        NoLimits.loglikelihood(dm2, θ2, ComponentArray()) rtol = 1.0e-12

    df = _cf_diag2_df()
    cf_plan(m) = get_closed_form_plan(DataModel(m, df; primary_id = :ID, time_col = :t))
    ineligible(m) = !cf_plan(m).eligible

    # sequential 2-state chain, zero upstream forcing → Bateman (1-cmt oral), which
    # is scalar-fast and therefore stays in :auto.
    coupled = set_solver_config(
        (
            @Model begin
                @fixedEffects begin
                    k10 = RealNumber(0.5, scale = :log)
                    k12 = RealNumber(0.2, scale = :log)
                    k20 = RealNumber(0.3, scale = :log)
                    σ = RealNumber(0.3, scale = :log)
                end
                @covariates begin
                    t = Covariate()
                end
                @DifferentialEquation begin
                    D(x1) ~ -k10 * x1
                    D(x2) ~ k12 * x1 - k20 * x2
                end
                @initialDE begin
                    x1 = 1.0
                    x2 = 0.0
                end
                @formulas begin
                    y ~ Normal(x1(t) + x2(t), σ)
                end
            end
        ); saveat_mode = :saveat
    )
    @test cf_plan(coupled).eligible
    @test cf_plan(coupled).mode === :bateman

    # bidirectional 2-cmt (central ↔ peripheral) → genuinely :linear (not
    # triangular). Two states use the scalar kernel, so :auto takes it too (#675).
    function twocmt(cf)
        set_solver_config(
            (
                @Model begin
                    @fixedEffects begin
                        k10 = RealNumber(0.5, scale = :log)
                        k12 = RealNumber(0.3, scale = :log)
                        k21 = RealNumber(0.2, scale = :log)
                        σ = RealNumber(0.3, scale = :log)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @DifferentialEquation begin
                        D(x1) ~ -(k10 + k12) * x1 + k21 * x2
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
            );
            saveat_mode = :saveat, closed_form = cf
        )
    end
    @test cf_plan(twocmt(:all)).mode === :linear
    @test cf_plan(twocmt(:all)).eligible
    @test cf_plan(twocmt(:auto)).mode === :linear
    # :auto gate: three-state :linear and partial (split) plans stay numerical
    CFP = NoLimits.ClosedFormPlan
    @test NoLimits._cf_auto_eligible(CFP(:linear, true, 2, [1, 2]))
    @test !NoLimits._cf_auto_eligible(CFP(:linear, true, 3, [1, 2, 3]))
    @test !NoLimits._cf_auto_eligible(CFP(:linear, true, 3, [1, 2]))
    @test !NoLimits._cf_auto_eligible(CFP(:diagonal, true, 2, [1]))
    # two-state linear with a dynamic covariate as forcing or coefficient → no closed form
    for rhs1 in (:(-(k10 + k12) * x1 + k21 * x2 + w(t)), :(-(k10 * w(t) + k12) * x1 + k21 * x2))
        lines = [:(D(x1) ~ $rhs1), :(D(x2) ~ k12 * x1 - k21 * x2)]
        @test !NoLimits._cf_plan([:x1, :x2], lines, Symbol[]).eligible
    end

    # nonlinear in state
    @test ineligible(
        set_solver_config(
            (
                @Model begin
                    @fixedEffects begin
                        a = RealNumber(0.3)
                        σ = RealNumber(0.3, scale = :log)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @DifferentialEquation begin
                        D(x1) ~ -a * x1^2
                    end
                    @initialDE begin
                        x1 = 1.0
                    end
                    @formulas begin
                        y ~ Normal(x1(t), σ)
                    end
                end
            ); saveat_mode = :saveat
        )
    )

    # time-varying forcing via a signal → constant-forcing check fails
    @test ineligible(
        set_solver_config(
            (
                @Model begin
                    @fixedEffects begin
                        a = RealNumber(0.3)
                        σ = RealNumber(0.3, scale = :log)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @DifferentialEquation begin
                        s(t) = sin(t)
                        D(x1) ~ -a * x1 + s(t)
                    end
                    @initialDE begin
                        x1 = 1.0
                    end
                    @formulas begin
                        y ~ Normal(x1(t), σ)
                    end
                end
            ); saveat_mode = :saveat
        )
    )

    # a linear state that feeds FROM a nonlinear state cannot form a self-contained
    # block → no closed-form subset (fixpoint excludes it)
    @test ineligible(
        set_solver_config(
            (
                @Model begin
                    @fixedEffects begin
                        a = RealNumber(0.3)
                        σ = RealNumber(0.3, scale = :log)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @DifferentialEquation begin
                        D(x1) ~ -a * x1 + x2
                        D(x2) ~ -a * x2^2
                    end
                    @initialDE begin
                        x1 = 1.0
                        x2 = 0.5
                    end
                    @formulas begin
                        y ~ Normal(x1(t), σ)
                    end
                end
            ); saveat_mode = :saveat
        )
    )
end

# Symbolics' term caches are process-wide and not thread-safe: racing detection used to
# return a corrupted plan (wrong `mode`/`cf_states`), which under `:auto` can silently
# solve a coupled system as decoupled scalars. Reproduced on every unpatched run at 4
# threads; the plan is a pure function of the model, so every draw must match.
@testset "closed-form detection is thread-safe" begin
    if Threads.nthreads() < 2
        @info "skipped: needs Threads.nthreads() > 1"
    else
        m = _cf_diag2_model(:auto)
        ref = NoLimits._detect_closed_form(m)
        plans = Vector{Any}(undef, 400)
        Threads.@threads for i in eachindex(plans)
            plans[i] = NoLimits._detect_closed_form(m)
        end
        @test all(
            p -> p.mode === ref.mode && p.eligible == ref.eligible &&
                p.n == ref.n && p.cf_states == ref.cf_states,
            plans
        )
    end
end

@testset "closed_form = :diagonal errors on ineligible model" begin
    mnl = set_solver_config(
        (
            @Model begin
                @fixedEffects begin
                    a = RealNumber(0.3)
                    σ = RealNumber(0.3, scale = :log)
                end
                @covariates begin
                    t = Covariate()
                end
                @DifferentialEquation begin
                    D(x1) ~ -a * x1^2
                end
                @initialDE begin
                    x1 = 1.0
                end
                @formulas begin
                    y ~ Normal(x1(t), σ)
                end
            end
        ); saveat_mode = :saveat, closed_form = :diagonal
    )
    dm = DataModel(mnl, _cf_diag2_df(); primary_id = :ID, time_col = :t)
    @test_throws ErrorException get_closed_form_plan(dm)
    # every accepted mode is documented
    @test occursin(":all", string(@doc set_solver_config))
end
