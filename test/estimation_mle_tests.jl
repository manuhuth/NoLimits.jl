using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using LinearAlgebra
using Optimization
using OptimizationBBO
using OptimizationOptimisers
using OptimizationOptimJL
using OptimizationNLopt

# Shared MLE/MAP testsets: models carry priors (MLE ignores them, MAP requires them).
const MLE_MAP_METHODS = (("MLE", NoLimits.MLE()), ("MAP", NoLimits.MAP()))

# Shared exp-mean model; one @Model serves several testsets (compile-bound suite).
const MLE_EXP_MODEL = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        a = RealNumber(0.1; prior = Normal(0.0, 1.0))
        σ = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
    end

    @formulas begin
        y ~ Normal(exp(a), σ)
    end
end

function _mle_dm_basic()
    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [0.1, 0.12, 0.11]
    )
    return DataModel(MLE_EXP_MODEL, df; primary_id = :ID, time_col = :t)
end

@testset "MLE non-ODE" begin
    res = fx_mle()                        # shared no-RE MLE fit
    @test res isa FitResult
    @test NoLimits.get_params(res; scale = :untransformed) isa ComponentArray
    # #714: a 0×0 Hessian prototype keeps LBFGS from allocating two dense n×n matrices.
    # The allocation bound runs on a bare problem: ForwardDiff's own cost is also O(n²).
    @test size(res.result.solution.cache.f.hess_prototype) == (0, 0)
    let n = 2000
        optf = OptimizationFunction(
            (z, p) -> sum(abs2, z); grad = (G, z, p) -> (G .= 2 .* z; nothing),
            hess_prototype = NoLimits._hess_prototype(OptimizationOptimJL.LBFGS())
        )
        prob = OptimizationProblem(optf, fill(0.5, n))
        Optimization.solve(prob, OptimizationOptimJL.LBFGS(); maxiters = 1)
        @test @allocated(Optimization.solve(prob, OptimizationOptimJL.LBFGS(); maxiters = 1)) < n^2 * 8
    end

    # #310: a finite but overflowing observation makes the objective constant, so the fit
    # returns the starting values; it must say so and name the individual.
    df_bad = copy(fx_nore_df())
    df_bad.y[8] = 1.0e200
    dm_bad = DataModel(fx_nore_model(), df_bad; primary_id = :ID, time_col = :t)
    @test_logs (:warn, r"never became finite.*ID\): 4") match_mode = :any fit_model(
        dm_bad, NoLimits.MLE(); serialization = NoLimits.EnsembleSerial()
    )
end

let
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2; prior = Normal(0.0, 1.0))
            σ = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 0.5))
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
            y ~ Normal(log1p(x1(t)^2), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.05]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)

    for (label, method) in MLE_MAP_METHODS
        @testset "$label ODE" begin
            res = fit_model(dm, method)

            @test res isa FitResult
        end
    end
end

@testset "MLE ODE with parameterized initial state" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            ka = RealNumber(1.0, prior = Normal(1.0, 0.5))
            ke = RealNumber(0.1, prior = Normal(0.1, 0.05))
            V = RealNumber(20.0, prior = Normal(20.0, 5.0))
            D = RealNumber(320.0, prior = Normal(320.0, 50.0))
            σ = RealNumber(1.0, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @DifferentialEquation begin
            D(A) ~ -ka * A
            D(C) ~ (ka * A) / V - ke * C
        end

        @initialDE begin
            A = D
            C = 0.0
        end

        @formulas begin
            y ~ Normal(C(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = [1.0, 1.05, 0.98, 1.02]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())

    @test res isa FitResult
    @test_throws r"without a @DifferentialEquation" fit_model(dm, NoLimits.MLE(); precision = Float32)
end

@testset "MLE rejects random effects" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(exp(a + η), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.05]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test_throws ErrorException fit_model(dm, NoLimits.MLE())
end

let
    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.05]
    )

    dm = DataModel(MLE_EXP_MODEL, df; primary_id = :ID, time_col = :t)

    for (label, method) in MLE_MAP_METHODS
        @testset "$label requires a free fixed effect" begin
            @test_throws ErrorException fit_model(
                dm, method; constants = (a = 0.2, σ = 0.3)
            )
        end
    end
end

let
    model = @Model begin
        @fixedEffects begin
            β = RealVector([0.2, -0.1], prior = MvNormal(zeros(2), LinearAlgebra.I))
            σ = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @formulas begin
            μ = exp(β[1] * z + β[2] * z^2)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        z = [0.1, 0.2, 0.15, 0.3],
        y = [1.0, 1.05, 1.02, 1.08]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    for (label, method) in MLE_MAP_METHODS
        @testset "$label fixed vector parameters" begin
            res = fit_model(dm, method)

            @test res isa FitResult
        end
    end

    # wrong-size or NaN constants name the parameter up front (#465)
    @testset "constants shape and finiteness" begin
        m = NoLimits.MLE(optim_kwargs = (; iterations = 2))
        for bad in ((β = zeros(3),), (β = 0.0,), (σ = [0.3],))
            err = try
                fit_model(dm, m; constants = bad)
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin("constants.$(first(keys(bad))) must match", err.msg)
        end
        err = try
            fit_model(dm, m; constants = (β = [NaN, 0.0],))
        catch e
            e
        end
        @test occursin("constants.β contains a non-finite", err.msg)
        @test fit_model(dm, m; constants = (β = [0.2, -0.1],)) isa FitResult
    end

    # a wrongly shaped lb/ub or start entry names the option and the parameter
    @testset "lb/ub and start entry shapes" begin
        m(; kw...) = NoLimits.MLE(; optim_kwargs = (; iterations = 2), kw...)
        for (lb, ub) in (((; β = -9.0), nothing), (nothing, (; β = [9.0, 9.0, 9.0])), (ComponentArray(β = -9.0), nothing))
            opt = lb === nothing ? "ub" : "lb"
            @test_throws "$(opt) entry for `β` has" fit_model(dm, m(lb = lb, ub = ub))
        end
        @test fit_model(dm, m(lb = (; β = [-9.0, -9.0]))) isa FitResult
        for bad in ((; β = [0.1]), (; σ = [0.1, 0.2]), (; σ = "x"))
            @test_throws "theta_0_untransformed.$(first(keys(bad))) must be" fit_model(
                dm, m(); theta_0_untransformed = bad
            )
        end
        @test fit_model(dm, m(); theta_0_untransformed = (; β = (0.1, 0.2))) isa FitResult
        # without the declared-bound check the :log domain still names the parameter
        @test_throws "Value of σ in theta_0_untransformed is -1.0; scale :log" fit_model(
            dm, m(ignore_model_bounds = true); theta_0_untransformed = (; σ = -1.0)
        )
    end
end

let
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1; prior = Normal(0.0, 1.0))
            σ = RealNumber(0.5; lower = 0.3, scale = :identity, prior = LogNormal(0.0, 0.5))
        end

        @formulas begin
            y ~ Normal(exp(a), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [0.1, 0.12, 0.11]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    for (label, method) in MLE_MAP_METHODS
        @testset "$label respects bounds (σ lower bound)" begin
            res = fit_model(dm, method)

            θu = NoLimits.get_params(res; scale = :untransformed)
            @test θu.σ >= 0.3
        end
    end

    # ignore_model_bounds drops the declared σ bound also for the coordinates a partial
    # lb/ub leaves out, and box-requiring optimizers do not intersect with it
    @testset "ignore_model_bounds with partial lb/ub" begin
        fe = NoLimits.get_fixed(NoLimits.get_model(dm))
        θ0t = NoLimits.get_θ0_transformed(fe)
        rb(lb, ub; opt = OptimizationOptimJL.LBFGS(), ignore = true) = NoLimits.resolve_optimizer_bounds(
            fe, [:a, :σ], θ0t, opt, lb, ub, NamedTuple(); ignore_model_bounds = ignore
        )
        for (lb_in, ub_in) in ((nothing, (; a = 5.0)), ((; a = -5.0), nothing), (nothing, [5.0, 5.0]))
            lb, _ = rb(lb_in, ub_in)
            @test lb[2] == -Inf
        end
        @test rb(nothing, (; a = 5.0); ignore = false)[1][2] == 0.3
        lb, ub = rb([-1.0, -1.0], [1.0, 1.0]; opt = OptimizationOptimJL.ParticleSwarm())
        @test lb == [-1.0, -1.0] && ub == [1.0, 1.0]
        # a start outside the ignored declared bound is accepted, by name and in any order
        m_ign = NoLimits.MLE(ignore_model_bounds = true, optim_kwargs = (; iterations = 2))
        @test fit_model(dm, m_ign; theta_0_untransformed = (; σ = 0.2)) isa FitResult
        @test_throws "Value σ in theta_0_untransformed is 0.2, outside its declared bounds" fit_model(
            dm, NoLimits.MLE(); theta_0_untransformed = ComponentArray(σ = 0.2, a = 0.1)
        )
    end

    # a constant outside the declared bounds is used, with a warning (#465)
    @testset "constant outside declared bounds warns" begin
        res = @test_logs (:warn, r"constants.σ = 0.2 lies outside its declared bounds") match_mode = :any fit_model(
            dm, NoLimits.MLE(optim_kwargs = (; iterations = 2)); constants = (σ = 0.2,)
        )
        @test NoLimits.get_params(res; scale = :untransformed).σ == 0.2
        # the estimate of such a fit is a valid start for the next one
        θ = NoLimits.get_params(res; scale = :untransformed)
        m = NoLimits.MLE(optim_kwargs = (; iterations = 2))
        @test fit_model(dm, m; constants = (σ = 0.2,), theta_0_untransformed = θ) isa FitResult
    end

    # an estimate at a bound can lie beyond it by rounding, and is a start inside of the box
    @testset "start beyond a bound by rounding" begin
        m = NoLimits.MLE(optim_kwargs = (; iterations = 2))
        logs, res = Test.collect_test_logs() do
            fit_model(dm, m; theta_0_untransformed = (; a = 0.1, σ = prevfloat(0.3)))
        end
        @test res isa FitResult
        @test !any(l -> occursin("outside the bounds", string(l.message)), logs)
    end
end

let
    dm = _mle_dm_basic()

    for (label, method) in MLE_MAP_METHODS
        @testset "$label constants" begin
            res = fit_model(dm, method; constants = (a = 0.0,))

            θu = NoLimits.get_params(res; scale = :untransformed)
            @test θu.a == 0.0
        end
    end

    # A penalty on a parameter fixed by constants is dropped with a warning (#465).
    @testset "penalty on a constant is ignored" begin
        m = NoLimits.MLE()
        r0 = fit_model(dm, m; constants = (a = 0.5,))
        r1 = @test_logs (:warn, r"fixed through constants are ignored") match_mode = :any fit_model(
            dm, m; constants = (a = 0.5,), penalty = (a = 100.0,)
        )
        @test NoLimits.get_objective(r1) ≈ NoLimits.get_objective(r0)
    end

    # #169: invalid overrides report themselves at call time, not as a raw DomainError /
    # FieldError from deep inside the objective.
    @testset "override validation" begin
        @test_throws ErrorException fit_model(dm, NoLimits.MLE(); constants = (σ = -1.0,))
        @test_throws ErrorException fit_model(dm, NoLimits.MLE(); penalty = (bb = 1.0,))
        # #165: σ = 0 has zero LogNormal prior density; the objective's Inf short-circuit
        # would hand the optimizer a zero gradient and it would report convergence there.
        # It also sits exactly on the boundary of the :log transform, which #249 now
        # rejects first with an ArgumentError.
        @test_throws ArgumentError fit_model(
            dm, NoLimits.MAP();
            theta_0_untransformed = ComponentArray(a = 0.1, σ = 0.0)
        )
    end
end

@testset "MLE penalties" begin
    dm = _mle_dm_basic()
    res_no_penalty = fit_model(dm, NoLimits.MLE())
    res = fit_model(dm, NoLimits.MLE(); penalty = (a = 100.0,))

    θu0 = NoLimits.get_params(res_no_penalty; scale = :untransformed)
    θu = NoLimits.get_params(res; scale = :untransformed)
    @test abs(θu.a) ≤ abs(θu0.a)

    # a non-finite extra_objective at the start is named, not blamed on the prior
    for (_, m) in MLE_MAP_METHODS, v in (NaN, Inf, -Inf)
        @test_throws "extra_objective returned $(v)" fit_model(dm, m; extra_objective = θ -> v)
    end
end

@testset "MLE penalty mimics Normal prior" begin
    model_prior = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1; prior = Normal(0.0, 1.0))
        end

        @formulas begin
            y ~ Normal(exp(a), 2.0)
        end
    end

    model_penalty = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            #σ = RealNumber(0.5, scale=:log)
        end

        @formulas begin
            y ~ Normal(exp(a), 2.0)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [0.1, 0.12, 0.11]
    )

    dm_prior = DataModel(model_prior, df; primary_id = :ID, time_col = :t)
    dm_penalty = DataModel(model_penalty, df; primary_id = :ID, time_col = :t)
    res_map = fit_model(dm_prior, NoLimits.MAP())
    res_pen = fit_model(dm_penalty, NoLimits.MLE(); penalty = (a = 0.5,))

    a_map = NoLimits.get_params(res_map; scale = :untransformed).a
    a_pen = NoLimits.get_params(res_pen; scale = :untransformed).a
    @test isapprox(a_map, a_pen; rtol = 1.0e-4, atol = 1.0e-4)
end

@testset "MLE uses optim_kwargs" begin
    dm = _mle_dm_basic()
    method = NoLimits.MLE(optim_kwargs = (; iterations = 1))
    res = fit_model(dm, method)

    @test res isa FitResult
    stats = res.result.solution.stats
    @test hasproperty(stats, :iterations)
    @test stats.iterations <= 1
end

@testset "MLE accepts lb-only user bounds" begin
    dm = _mle_dm_basic()
    lb = ComponentArray((; a = -2.0, σ = -3.0))
    res = fit_model(dm, NoLimits.MLE(lb = lb))
    @test res isa FitResult
end

@testset "MLE accepts ub-only user bounds" begin
    dm = _mle_dm_basic()
    ub = ComponentArray((; a = 2.0, σ = 2.0))
    res = fit_model(dm, NoLimits.MLE(ub = ub))
    @test res isa FitResult
end

@testset "MLE bound edge cases (F09, F31, F37)" begin
    dm = fx_nore_dm()                     # a = 0.2, b = 0.1, σ = 0.3 (log), no declared bounds
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θ0t = NoLimits.get_θ0_transformed(fe)
    rb(lb, ub; opt = OptimizationOptimJL.LBFGS()) = NoLimits.resolve_optimizer_bounds(
        fe, [:a, :b, :σ], θ0t, opt, lb, ub, NamedTuple()
    )
    # partial NamedTuple bounds keep the declared bounds for the other parameters
    lb, ub = rb((; a = -1.0), (; a = 1.0))
    @test lb == [-1.0, -Inf, -Inf]
    @test ub == [1.0, Inf, Inf]
    @test_throws ArgumentError rb((; c = 0.0), nothing)
    # zero-width box: suggest constants instead of stopping at the start
    err = try
        rb([0.7, -Inf, -Inf], [0.7, Inf, Inf])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("constants", sprint(showerror, err))
    # Fminbox rejects Newton; NLopt global algorithms need a finite box
    @test_throws ArgumentError rb((; a = -1.0), nothing; opt = Optim.Newton())
    @test_throws ErrorException rb(nothing, nothing; opt = OptimizationNLopt.NLopt.GN_DIRECT())
    @test_throws ArgumentError NoLimits.MLE(adtype = :forward)

    # #548: EnzymeCore is loaded by dependencies, Enzyme is not. Every method builds with
    # `AutoEnzyme()` (Enzyme may be loaded later); a fit that differentiates with it names
    # Enzyme.jl instead of failing inside DifferentiationInterface.
    script = """
    using NoLimits, DataFrames, Distributions
    AE = NoLimits.Optimization.AutoEnzyme
    msg(f) = try f(); "built" catch e; sprint(showerror, e) end
    ms = (NoLimits.MLE, NoLimits.MAP, NoLimits.Pooled, NoLimits.PooledMap, NoLimits.VEM,
        NoLimits.MCEM, NoLimits.Laplace, NoLimits.FOCEI)
    println(all(M -> msg(() -> M(adtype = AE())) == "built", ms))
    m = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end
    dm = DataModel(m, DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.3, -0.2, 0.4]);
        primary_id = :ID, time_col = :t)
    println(occursin("requires Enzyme.jl", msg(() -> fit_model(dm, NoLimits.MLE(adtype = AE())))))
    println(occursin("requires Enzyme.jl", msg(() -> NoLimits._mstep_plain_optf((z, p) -> 0.0, AE()))))
    """
    out = readchomp(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`)
    @test split(strip(out), '\n')[(end - 2):end] == fill("true", 3)

    # a start exactly on a one-sided bound gave ±Inf estimates through Fminbox
    for (lb, ub) in (((; a = 0.2), nothing), (nothing, (; a = 0.2)))
        r = fit_model(dm, NoLimits.MLE(lb = lb, ub = ub))
        θ = NoLimits.get_params(r; scale = :untransformed)
        @test all(isfinite, collect(θ))
        @test isfinite(NoLimits.get_objective(r))
        lb === nothing ? (@test θ.a <= 0.2) : (@test θ.a >= 0.2)
    end
end

@testset "MLE BBO requires finite bounds on both sides" begin
    dm = _mle_dm_basic()
    lb = ComponentArray((; a = -2.0, σ = -3.0))
    method = NoLimits.MLE(
        optimizer = OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(),
        lb = lb, optim_kwargs = (; iterations = 5)
    )
    err = try
        fit_model(dm, method)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("finite lower and upper bounds", sprint(showerror, err))
end

@testset "MLE optimizer BFGS (Optim)" begin
    dm = _mle_dm_basic()
    method = NoLimits.MLE(optimizer = Optim.BFGS(), optim_kwargs = (;))
    res = fit_model(dm, method)
    @test res isa FitResult
end

@testset "MLE optimizer NelderMead (Optim)" begin
    dm = _mle_dm_basic()
    method = NoLimits.MLE(optimizer = Optim.NelderMead(), optim_kwargs = (;))
    res = fit_model(dm, method)
    @test res isa FitResult
    # with a box, Fminbox wraps NelderMead: warn up front (#492)
    boxed = NoLimits.MLE(
        optimizer = Optim.NelderMead(), lb = ComponentArray(a = -5.0, σ = -5.0),
        optim_kwargs = (; maxiters = 20)
    )
    @test_logs (:warn, r"Fminbox") match_mode = :any fit_model(dm, boxed)
end

@testset "MLE optimizer Adam (OptimizationOptimisers)" begin
    dm = _mle_dm_basic()
    method = NoLimits.MLE(
        optimizer = OptimizationOptimisers.Adam(0.05), optim_kwargs = (; maxiters = 2)
    )
    res = fit_model(dm, method)
    @test res isa FitResult
end

@testset "MLE optimizer BlackBoxOptim (OptimizationBBO)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1; lower = -2.0, upper = 2.0, scale = :identity)
            σ = RealNumber(0.5; lower = 0.1, upper = 2.0, scale = :identity)
        end

        @formulas begin
            y ~ Normal(exp(a), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [0.1, 0.12, 0.11]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    method = NoLimits.MLE(
        optimizer = OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(),
        optim_kwargs = (; iterations = 5)
    )
    res = fit_model(dm, method)
    @test res isa FitResult
end

@testset "MLE non-normal Poisson outcome" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.2)
        end

        @formulas begin
            λ = exp(a + b * z)
            y ~ Poisson(λ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        z = [0.0, 0.5, 1.0, 1.5],
        y = [1, 1, 2, 3]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())

    @test res isa FitResult
    θu = NoLimits.get_params(res; scale = :untransformed)
end

let
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.0, prior = Uniform(0.1, 1.0))
        end

        @formulas begin
            y ~ Poisson(a)
        end
    end

    df = DataFrame(
        ID = [1],
        t = [0.0],
        y = [1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    @testset "MLE handles +Inf objective in AD path" begin
        res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))

        @test res isa FitResult
        @test !isfinite(NoLimits.get_objective(res))
    end

    # #165: a = 0 lies outside the Uniform(0.1, 1.0) prior support, so the MAP objective is
    # +Inf with zero AD partials there - the optimizer used to read that as a converged
    # optimum. It must be refused instead of "fitted".
    @testset "MAP rejects a start outside the prior support" begin
        @test_throws ErrorException fit_model(
            dm, NoLimits.MAP(; optim_kwargs = (maxiters = 2,))
        )
    end
end

# Shared by the two validation testsets below; per-fit kwargs never mutate the model.
const MLE_VALIDATION_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        s = RealNumber(0.5, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @formulas begin
        y ~ Normal(a, s)
    end
end

@testset "fit_model starting-value validation" begin
    model = MLE_VALIDATION_MODEL
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [1.0, 1.1, 0.9, 1.0])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    # A plain NamedTuple start is accepted, like `constants`/`penalty`.
    res = fit_model(dm, NoLimits.MLE(); theta_0_untransformed = (a = 1.2, s = 0.4))
    @test res isa FitResult
    @test_throws ErrorException fit_model(
        dm, NoLimits.MLE();
        theta_0_untransformed = (a = 1.2, nope = 0.4)
    )
    @test_throws ErrorException fit_model(
        dm, NoLimits.MLE();
        theta_0_untransformed = ComponentArray(a = NaN, s = 0.3)
    )
    @test_throws ErrorException fit_model(
        dm, NoLimits.MLE();
        theta_0_untransformed = ComponentArray(a = Inf, s = 0.3)
    )
    # a start in another order is matched to the declared bounds by name
    res_perm = fit_model(dm, NoLimits.MLE(); theta_0_untransformed = ComponentArray(s = 0.4, a = 1.2))
    @test NoLimits.get_params(res_perm; scale = :untransformed).a ≈
        NoLimits.get_params(res; scale = :untransformed).a rtol = 1.0e-4

    # A non-finite objective is never reported as converged (#208/#209/#214/#215).
    summ = NoLimits.FitSummary(Inf, true, NoLimits.get_params(res), nothing)
    @test summ.converged == false
end

@testset "fit_model option validation" begin
    model = MLE_VALIDATION_MODEL
    dm = DataModel(
        model, DataFrame(ID = [1, 2], t = [0.0, 0.0], y = [0.1, 0.2]);
        primary_id = :ID, time_col = :t
    )
    K = (maxiters = 1,)
    fit(m; kw...) = fit_model(dm, m; kw...)

    # lb/ub are checked at the shared bounds resolver, so every estimator inherits it.
    @test_throws ErrorException fit(NoLimits.MLE(optim_kwargs = K, ub = [0.4]))
    @test_throws ErrorException fit(NoLimits.MLE(optim_kwargs = K, ub = [NaN, NaN]))
    @test_throws ErrorException fit(NoLimits.MLE(optim_kwargs = K, lb = Float64[]))
    @test_throws ErrorException fit(
        NoLimits.MLE(
            optim_kwargs = K, lb = [0.3, 0.3], ub = [0.2, 0.2]
        )
    )
    @test_throws ErrorException fit(NoLimits.MLE(optim_kwargs = K); constants = [1.0, 2.0])
    @test_throws ErrorException fit(NoLimits.MLE(optim_kwargs = K); penalty = (a = "x",))
    @test_throws ErrorException fit(NoLimits.MLE(optim_kwargs = K); penalty = (a = NaN,))
    @test_throws ErrorException fit(
        NoLimits.MLE(optim_kwargs = K); extra_objective = (x, y) -> 0.0
    )
    @test_throws ErrorException fit(NoLimits.MLE(optim_kwargs = K); extra_objective = 1)
    # Unknown / out-of-domain parameter overrides are named, on both entry points.
    @test_throws ErrorException fit(
        NoLimits.MLE(optim_kwargs = K);
        theta_0_untransformed = ComponentArray(a = 0.2, s = 0.3, x = 9.0)
    )
    @test_throws ErrorException simulate_data(
        dm; theta_untransformed = ComponentArray(a = 0.2, s = -1.0)
    )
    @test_throws ErrorException simulate_data(
        dm; theta_untransformed = ComponentArray(a = NaN, s = 0.3)
    )

    # #311: ParticleSwarm samples particles uniformly inside the box (an infinite edge
    # gives all-NaN estimates with a finite objective) and IPNewton is barrier-only, so
    # both are rejected instead of silently returning junk or throwing from inside Optim.
    @test_throws ErrorException fit(
        NoLimits.MLE(
            optimizer = Optim.ParticleSwarm(), optim_kwargs = (; maxiters = 5),
            lb = [-2.0, -2.0], ub = [Inf, Inf]
        )
    )
    @test_throws ErrorException fit(
        NoLimits.MLE(optimizer = Optim.IPNewton(), optim_kwargs = K)
    )
    # #311: a start outside the box used to surface as `Initial x[(1,)]=0.0 is outside of
    # [...]` in preconditioned z-coordinates, naming no number the user typed.
    @test_logs (:warn, r"clamped into the box") match_mode = :any fit(
        NoLimits.MLE(optim_kwargs = K, lb = [-1.0, -1.0], ub = [1.0, 1.0]);
        theta_0_untransformed = (a = 5.0, s = 0.5)
    )

    @test fit(NoLimits.MLE(optim_kwargs = K, lb = [-5.0, -5.0], ub = [5.0, 5.0])) isa
        FitResult
    @test fit(NoLimits.MLE(optim_kwargs = K); penalty = (a = 10.0,)) isa FitResult
end

# ── Mini-batching over individuals (#281) ────────────────────────────────────
import Optimisers
using Random: MersenneTwister

# Fixed selection, and a recorder for the (nbatches, iter, rng) contract.
struct _MLEFixedSched
    sel::Vector{Int}
end
(s::_MLEFixedSched)(nbatches::Int, iter::Int, rng) = s.sel

mutable struct _MLESchedRecorder
    nb::Vector{Int}
    it::Vector{Int}
    rngs::Vector{Any}
end
_MLESchedRecorder() = _MLESchedRecorder(Int[], Int[], Any[])
function (r::_MLESchedRecorder)(nbatches::Int, iter::Int, rng)
    push!(r.nb, nbatches)
    push!(r.it, iter)
    push!(r.rngs, rng)
    return [1, 2]
end

@testset "MLE mini-batching (#281)" begin
    NL = NoLimits
    dm = fx_nore_dm()
    n_ind = length(NL.get_individuals(dm))
    @test n_ind == 4

    @testset "constructor" begin
        MB = NL.MiniBatch
        for T in (NL.MLE, NL.MAP)
            @test !hasmethod(T, Tuple{}, (:update_schedule,))
            @test MB(T(); schedule = :all).schedule === :all
            @test MB(T(); schedule = "all").schedule === :all
            @test MB(T(); schedule = 2).schedule == 2
            f = (n, it, r) -> [1]
            @test MB(T(); schedule = f).schedule === f
            @test_throws ErrorException MB(T(); schedule = 0)
            @test_throws ErrorException MB(T(); schedule = "bogus")
            @test_throws ErrorException MB(T(); schedule = 1.5)
            @test_throws ErrorException MB(MB(T(); schedule = 2); schedule = 2)
            @test_throws ErrorException MB(T(); schedule = 2, em_variant = :bogus)

            @test T().optimizer isa OptimizationOptimJL.LBFGS
            @test MB(T(); schedule = 2).optimizer isa Optimisers.AbstractRule
            @test MB(T(); schedule = 2).optim_kwargs == (; maxiters = 1000)
            @test MB(T(); schedule = :all).optimizer === T().optimizer
            @test_logs (:warn, r"stochastic") MB(
                T(); schedule = 2, optimizer = OptimizationOptimJL.LBFGS()
            )
            @test_logs (:warn, r"stochastic") MB(
                T(; optimizer = OptimizationOptimJL.LBFGS()); schedule = 2
            )
            adam = Optimisers.Adam(0.05)
            @test (@test_logs MB(T(); schedule = 2, optimizer = adam)).optimizer === adam
            m_adam = T(; optimizer = adam, optim_kwargs = (; maxiters = 7))
            @test MB(m_adam; schedule = 2).optimizer === adam
            @test MB(m_adam; schedule = 2).optim_kwargs == (; maxiters = 7)
            lb = OptimizationOptimJL.LBFGS()
            @test (@test_logs MB(T(); schedule = :all, optimizer = lb)).optimizer === lb
        end
        @test_throws ErrorException MB(NL.Pooled(); schedule = 2)
    end

    @testset ":all is unchanged" begin
        r1 = fit_model(
            dm, NL.MLE(; optim_kwargs = (maxiters = 3,));
            serialization = NoLimits.EnsembleSerial()
        )
        r2 = fit_model(
            dm, NL.MiniBatch(NL.MLE(; optim_kwargs = (maxiters = 3,)); schedule = :all);
            serialization = NoLimits.EnsembleSerial()
        )
        @test get_objective(r1) == get_objective(r2)
        @test NL.get_params(r1; scale = :transformed) ==
            NL.get_params(r2; scale = :transformed)
        # the minibatch code path over all individuals reproduces the deterministic fit
        r3 = @test_logs (:warn, r"stochastic") fit_model(
            dm,
            NL.MiniBatch(
                NL.MLE(; optim_kwargs = (maxiters = 3,)); schedule = n_ind,
                optimizer = NL.MLE().optimizer
            );
            serialization = NoLimits.EnsembleSerial()
        )
        @test get_objective(r3) ≈ get_objective(r1) rtol = 1.0e-10
        @test NL.get_params(r3; scale = :transformed) ≈
            NL.get_params(r1; scale = :transformed) rtol = 1.0e-8
    end

    @testset "_loglikelihood_indices" begin
        θ = NL.get_θ0_untransformed(dm)
        for ser in (NoLimits.EnsembleSerial(), NoLimits.EnsembleThreads())
            full = NL.loglikelihood(dm, θ, ComponentArray(); serialization = ser)
            @test NL._loglikelihood_indices(
                dm, θ, ComponentArray(), 1:n_ind; serialization = ser
            ) == full
            part = NL._loglikelihood_indices(
                dm, θ, ComponentArray(), [2, 4]; serialization = ser
            )
            singles = sum(
                NL._loglikelihood_indices(
                        dm, θ, ComponentArray(), [i]; serialization = ser
                    ) for i in (2, 4)
            )
            @test part ≈ singles
        end
    end

    @testset "one draw per optimizer iteration" begin
        rec = _MLESchedRecorder()
        rng = MersenneTwister(1)
        fit_model(
            dm,
            NL.MiniBatch(
                NL.MLE(); schedule = rec, optimizer = Optimisers.Adam(0.05),
                optim_kwargs = (maxiters = 4,)
            );
            serialization = NoLimits.EnsembleSerial(), rng = rng
        )
        @test rec.it == collect(1:4)
        @test all(==(n_ind), rec.nb)
        @test all(r -> r === rng, rec.rngs)
    end

    @testset "final objective is the full-data objective" begin
        penalty = (; a = 100.0)
        extra = θ -> 0.5 * θ.a^2
        res = fit_model(
            dm,
            NL.MiniBatch(
                NL.MLE(); schedule = _MLEFixedSched([1, 3]),
                optimizer = Optimisers.Adam(0.05), optim_kwargs = (maxiters = 5,)
            );
            penalty = penalty, extra_objective = extra,
            serialization = NoLimits.EnsembleSerial(), rng = MersenneTwister(2)
        )
        θ̂ = NL.get_params(res; scale = :untransformed)
        expected = -NL.loglikelihood(
            dm, θ̂, ComponentArray(); serialization = NoLimits.EnsembleSerial()
        ) + NL._penalty_value(θ̂, penalty) + extra(θ̂)
        @test get_objective(res) ≈ expected

        # The optimizer itself saw the scaled subset objective, with the global terms
        # (penalty, extra_objective) added once and unscaled. Adam(0.0) freezes θ at θ0.
        res0 = fit_model(
            dm,
            NL.MiniBatch(
                NL.MLE(); schedule = _MLEFixedSched([1, 3]),
                optimizer = Optimisers.Adam(0.0), optim_kwargs = (maxiters = 1,)
            );
            penalty = penalty, extra_objective = extra,
            serialization = NoLimits.EnsembleSerial(), rng = MersenneTwister(2)
        )
        θ00 = NL.get_θ0_untransformed(dm)
        expected_sub = (n_ind / 2) * (
            -NL._loglikelihood_indices(
                dm, θ00, ComponentArray(), [1, 3];
                serialization = NoLimits.EnsembleSerial()
            )
        ) + NL._penalty_value(θ00, penalty) + extra(θ00)
        @test NL.get_result(res0).solution.objective ≈ expected_sub rtol = 1.0e-12

        # The scaled subset objective is a different (unbiased) quantity.
        θ0 = NL.get_θ0_untransformed(dm)
        sub = (n_ind / 2) * NL._loglikelihood_indices(
            dm, θ0, ComponentArray(), [1, 3];
            serialization = NoLimits.EnsembleSerial()
        )
        @test sub != NL.loglikelihood(
            dm, θ0, ComponentArray(); serialization = NoLimits.EnsembleSerial()
        )
    end

    @testset "reproducible given the same rng" begin
        mk() = fit_model(
            dm,
            NL.MiniBatch(
                NL.MLE(); schedule = 2, optimizer = Optimisers.Adam(0.05),
                optim_kwargs = (maxiters = 3,)
            );
            serialization = NoLimits.EnsembleSerial(), rng = MersenneTwister(7)
        )
        @test NL.get_params(mk(); scale = :transformed) ==
            NL.get_params(mk(); scale = :transformed)
    end

    @testset "bounds are projected for Optimisers rules" begin
        θ0_t = NL.get_θ0_transformed(dm)
        lo = (; a = θ0_t.a - 0.01, b = θ0_t.b - 0.01, σ = θ0_t.σ - 0.01)
        hi = (; a = θ0_t.a + 0.01, b = θ0_t.b + 0.01, σ = θ0_t.σ + 0.01)
        res = fit_model(
            dm,
            NL.MiniBatch(
                NL.MLE(; lb = lo, ub = hi); schedule = 2,
                optimizer = Optimisers.Adam(1.0), optim_kwargs = (maxiters = 5,)
            );
            serialization = NoLimits.EnsembleSerial(), rng = MersenneTwister(3)
        )
        θ̂t = NL.get_params(res; scale = :transformed)
        names = (:a, :b, :σ)
        @test all(
            getproperty(lo, k) - 1.0e-12 <= θ̂t[k] <= getproperty(hi, k) + 1.0e-12
                for k in names
        )
        @test any(
            min(
                    abs(θ̂t[k] - getproperty(lo, k)), abs(θ̂t[k] - getproperty(hi, k))
                ) <= 1.0e-8 for k in names
        )

        # The bounded LBFGS path is untouched.
        res_all = fit_model(
            dm, NL.MLE(; lb = lo, ub = hi, optim_kwargs = (maxiters = 3,));
            serialization = NoLimits.EnsembleSerial()
        )
        @test res_all isa FitResult
    end
end

@testset "Rmath-backed outcome is rejected under ForwardDiff (#326)" begin
    # NoncentralT's logpdf goes through the Rmath C library, which cannot take duals.
    # Before the probe this failed with a bare `MethodError: Float64(::Dual)` from
    # inside the optimizer.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ NoncentralT(5.0, a)
        end
    end
    dm = DataModel(
        model, DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [0.2, 0.4]);
        primary_id = :ID, time_col = :t
    )
    err = try
        fit_model(
            dm, NoLimits.MLE(; optim_kwargs = (maxiters = 1,));
            serialization = NoLimits.EnsembleSerial()
        )
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("not ForwardDiff-differentiable", err.msg)
    @test occursin("AutoFiniteDiff", err.msg)
    @test occursin("Rmath-backed", err.msg)
    # the same Dual MethodError from a threaded likelihood arrives wrapped (#484)
    obj_threaded(z, p) = fetch(Threads.@spawn Float64(z[1]))
    @test_throws r"not ForwardDiff-differentiable" NoLimits._probe_forwarddiff_objective(
        obj_threaded, Optimization.AutoForwardDiff(), [0.5], NoLimits.MLE()
    )
    # A wrong arity or a non-callable object is not blamed on the Dual argument.
    dual = NoLimits.ForwardDiff.Dual(1.0, 1.0)
    @test NoLimits._is_forwarddiff_dual_methoderror(MethodError(Float64, (dual,)))
    @test !NoLimits._is_forwarddiff_dual_methoderror(MethodError((x, y) -> x, (dual, 2.0, 3.0)))
    @test !NoLimits._is_forwarddiff_dual_methoderror(MethodError(Normal(), (dual,)))

    res = fit_model(
        dm,
        NoLimits.MLE(;
            adtype = Optimization.AutoFiniteDiff(), optim_kwargs = (maxiters = 1,)
        );
        serialization = NoLimits.EnsembleSerial()
    )
    @test res isa FitResult
    @test isfinite(get_objective(res))
end

@testset "Fused preconditioning merge matches the two-step merge (#716)" begin
    θc = ComponentArray(a = 0.3, b = [0.1, -0.2, 0.5], σ = log(0.4))
    axs, cvec, idx = getaxes(θc), collect(θc), [1, 2, 4, 5]
    z = [0.123, -0.7, 1.0e-3, 3.3]
    zd = NoLimits.ForwardDiff.Dual{Nothing}.(z, Ref(NoLimits.ForwardDiff.Partials((1.0, 0.5))))
    for (θ0, s) in (([0.3, 0.1, 0.5, -0.9], [1.0, 2.5, 1.0, 1.0]), (zeros(4), ones(4))), zz in (z, zd)
        two_step = NoLimits._merge_free_into_full(cvec, idx, θ0 .+ s .* zz, axs)
        fused = NoLimits._merge_free_into_full(cvec, idx, θ0, s, zz, axs)
        @test isequal(getdata(fused), getdata(two_step))
        @test getaxes(fused) == axs
    end
end

@testset "Reverse-mode hint above the parameter threshold (#716)" begin
    dm = fx_nore_dm()
    quick = (; optim_kwargs = (maxiters = 1,))
    nhint(f) = count(
        l -> occursin("forward-mode AD", string(l.message)),
        first(Test.collect_test_logs(f; min_level = Base.CoreLogging.Info))
    )
    @test nhint(() -> fit_model(dm, NoLimits.MLE(; quick...))) == 0
    thr = NoLimits._REVERSE_MODE_HINT_THRESHOLD[]
    try
        NoLimits._REVERSE_MODE_HINT_THRESHOLD[] = 0
        @test_logs (:info, r"MLE fit with \d+ free parameters uses forward-mode AD.*AutoEnzyme") match_mode = :any fit_model(
            dm, NoLimits.MLE(; quick...)
        )
        @test nhint(() -> fit_model(dm, NoLimits.MLE(; quick...))) == 1
        @test nhint(() -> fit_model(dm, NoLimits.MLE(; adtype = Optimization.AutoFiniteDiff(), quick...))) == 0
        ms = NoLimits.Multistart(dists = (; a = Normal(1.0, 0.2)), n_draws_requested = 3, n_draws_used = 3)
        @test nhint(() -> fit_model(ms, dm, NoLimits.MLE(; quick...))) == 1
        @test_logs (:info, r"GHQuadrature has no reverse-mode option") NoLimits._hint_reverse_mode(
            dm, NoLimits.GHQuadrature(), NamedTuple()
        )
        @test_logs (:info, r"Laplace fit .*AutoEnzyme\(\)` to Laplace") NoLimits._hint_reverse_mode(
            dm, NoLimits.Laplace(), NamedTuple()
        )
        @test_logs (:info, r"SAEM fit .*pass `adtype = Optimization.AutoEnzyme\(\)` to SAEM") NoLimits._hint_reverse_mode(
            dm, NoLimits.SAEM(), NamedTuple()
        )
        # constants are not free parameters
        n = length(NoLimits.get_θ0_transformed(NoLimits.get_fixed(NoLimits.get_model(dm))))
        NoLimits._REVERSE_MODE_HINT_THRESHOLD[] = n - 1
        @test_logs NoLimits._hint_reverse_mode(dm, NoLimits.MLE(), (; a = 1.0))
    finally
        NoLimits._REVERSE_MODE_HINT_THRESHOLD[] = thr
    end
end

# Records the type of a value inside the likelihood (#412).
const _NL412_SEEN = DataType[]
const _NL412_LOCK = ReentrantLock()
_nl412_probe(x) = (lock(() -> push!(_NL412_SEEN, typeof(x)), _NL412_LOCK); x)

@testset "precision = Float32 (#412)" begin
    FD = NoLimits.ForwardDiff
    dm = fx_nore_dm()
    r64 = fit_model(dm, NoLimits.MLE())
    r32 = fit_model(dm, NoLimits.MLE(); precision = Float32)
    p64 = NoLimits.get_params(r64; scale = :untransformed)
    p32 = NoLimits.get_params(r32; scale = :untransformed)
    @test eltype(p32) === Float64
    @test eltype(NoLimits.get_params(r32; scale = :transformed)) === Float64
    @test NoLimits.get_objective(r32) isa Float64
    # under ForwardDiff the optimizer iterate is Float32 (#727); the phases are reported, and
    # the polish runs only after a zero-step stop
    n32 = NoLimits.get_notes(r32)
    @test eltype(NoLimits.get_raw(r32).minimizer) === (n32.float64_polish.ran ? Float64 : Float32)
    @test n32.float32_phase.iterations + n32.float64_polish.iterations == NoLimits.get_iterations(r32)
    @test n32.float32_phase.time > 0
    @test n32.float64_polish.ran == n32.float32_phase.zero_step
    @test n32.float64_polish.reason === (n32.float64_polish.ran ? :zero_step : :no_zero_step)
    # a Float32 phase stopped on maxiters is not polished
    rmx = fit_model(dm, NoLimits.MLE(; optim_kwargs = (; maxiters = 2)); precision = Float32)
    nmx = NoLimits.get_notes(rmx)
    @test !nmx.float32_phase.zero_step && !nmx.float64_polish.ran && nmx.float64_polish.reason === :no_zero_step
    @test NoLimits.get_iterations(rmx) == nmx.float32_phase.iterations
    @test eltype(NoLimits.get_raw(rmx).minimizer) === Float32
    @test NoLimits.get_method(r32) isa NoLimits.MLE
    @test NoLimits.get_converged(r32) === true
    @test NoLimits.get_data_model(r32) === dm
    @test isapprox(collect(p32), collect(p64); atol = 1.0e-4)
    @test isapprox(NoLimits.get_objective(r32), NoLimits.get_objective(r64); rtol = 1.0e-5)
    # bounds convert to Float32 with the iterate
    ubm = NoLimits.MLE(; ub = (; a = p64.a - 0.05))
    rb = fit_model(dm, ubm; precision = Float32)
    @test NoLimits.get_params(rb; scale = :untransformed).a ≈ p64.a - 0.05 atol = 1.0e-6
    @test NoLimits.get_objective(rb) ≈ NoLimits.get_objective(fit_model(dm, ubm)) rtol = 1.0e-5
    # the explicit default is the Float64 path, bit for bit
    r64b = fit_model(dm, NoLimits.MLE(); precision = Float64)
    @test collect(NoLimits.get_params(r64b; scale = :untransformed)) == collect(p64)
    @test NoLimits.get_objective(r64b) === NoLimits.get_objective(r64)
    # post-fit tools take the Float64 result
    @test isfinite(NoLimits.loglikelihood(dm, p32, ComponentArray(); serialization = _SER))
    uq32 = compute_uq(r32; method = :wald, n_draws = 20)
    uq64 = compute_uq(r64; method = :wald, n_draws = 20)
    @test isapprox(
        collect(NoLimits.get_uq_intervals(uq32).upper), collect(NoLimits.get_uq_intervals(uq64).upper); rtol = 1.0e-2
    )
    @test summarize(r32) isa FitResultSummary

    # FFNN weights, data, objective and its ForwardDiff gradient in Float32; the probe records
    # the network output inside the likelihood
    seen = _NL412_SEEN
    model = @Model begin
        @fixedEffects begin
            ζ = FFNNParameters((2, 4, 1); function_name = :NN1, seed = 1)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @formulas begin
            y ~ Normal(_nl412_probe(NN1([t, x], ζ)[1]), σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:6, inner = 4), t = repeat([0.0, 0.5, 1.0, 1.5], 6),
        x = [sin(0.7 * i) for i in 1:24]
    )
    df.y = tanh.(df.t .- df.x) .+ 0.05 .* cos.(1:24)
    dmn = DataModel(model, df; primary_id = :ID, time_col = :t)
    # the gradient in the weights keeps the penalty: a very large one pulls them to 0
    pulled = fit_model(dmn, NoLimits.MLE(); penalty = (; ζ = 1.0e6))
    @test maximum(abs, NoLimits.get_params(pulled; scale = :untransformed).ζ) < 1.0e-3
    dm32 = NoLimits._float32_data_model(dmn)
    fe32 = NoLimits.get_fixed(NoLimits.get_model(dm32))
    θt = NoLimits.get_θ0_transformed(fe32)
    @test eltype(θt) === Float32
    @test eltype(NoLimits.get_df(dmn).t) === Float64   # the caller's DataModel is untouched
    it = NoLimits.get_inverse_transform(fe32)
    obj(θ) = -NoLimits.loglikelihood(dm32, it(θ), ComponentArray(); serialization = _SER)
    @test @inferred(obj(θt)) isa Float32
    empty!(seen)
    g = FD.gradient(obj, θt)
    @test eltype(g) === Float32
    @test !isempty(seen) && all(T -> T <: FD.Dual && FD.valtype(T) === Float32, seen)
    # the Float32 twin in the cache of the Float64 DataModel: Float64 θ and its duals are cast
    # per evaluation, the network runs in Float32, the value and gradient come back in Float64
    θn = NoLimits.get_params(dmn; scale = :untransformed)
    ctw = NoLimits.build_ll_cache(dmn; _twin = dm32)
    objtw(θ) = -NoLimits.loglikelihood(dmn, θ, ComponentArray(); cache = ctw, serialization = _SER)
    obj64(θ) = -NoLimits.loglikelihood(dmn, θ, ComponentArray(); serialization = _SER)
    @test @inferred(objtw(θn)) isa Float64
    @test objtw(θn) ≈ obj64(θn) rtol = 1.0e-5
    empty!(seen)
    gtw = FD.gradient(objtw, θn)
    @test eltype(gtw) === Float64
    @test !isempty(seen) && all(T -> T <: FD.Dual && FD.valtype(T) === Float32, seen)
    @test collect(gtw) ≈ collect(FD.gradient(obj64, θn)) rtol = 1.0e-4
    @test NoLimits._to_f32(FD.Dual{:a}(FD.Dual{:b}(1.0, 2.0), FD.Dual{:b}(3.0, 4.0))) ===
        FD.Dual{:a}(FD.Dual{:b}(1.0f0, 2.0f0), FD.Dual{:b}(3.0f0, 4.0f0))
    @test NoLimits._widen32(FD.Dual{:a, Float32, 2}) === FD.Dual{:a, Float64, 2}
    @test all(a -> NoLimits._ffnn_scalar_ok(NoLimits.FFNN([1, 2, 1], a), Float32), keys(NoLimits._FFNN_ACTIVATIONS))
    # the Float32 sum of the log-likelihood agrees with Float64 to Float32 resolution
    quick = (; optim_kwargs = (; maxiters = 200))
    f64 = fit_model(dmn, NoLimits.MLE(; quick...))
    θ64 = NoLimits.get_params(f64; scale = :untransformed)
    θ64_32 = ComponentArray(Float32.(collect(θ64)), getaxes(θ64))
    ll64 = NoLimits.loglikelihood(dmn, θ64, ComponentArray(); serialization = _SER)
    @test isapprox(NoLimits.loglikelihood(dm32, θ64_32, ComponentArray(); serialization = _SER), ll64; rtol = 1.0e-5)
    # a network fit has no unique optimum: started at the Float64 estimate, the Float32 fit
    # must not end worse than it beyond Float32 resolution
    f32 = fit_model(dmn, NoLimits.MLE(; quick...); precision = Float32, theta_0_untransformed = θ64)
    @test NoLimits.get_objective(f32) <= NoLimits.get_objective(f64) + 1.0e-5 * abs(NoLimits.get_objective(f64))
    # From the default start the Float32 phase stops on a zero step (f unchanged, gradient
    # not converged; seen on arm64); without the polish the warning appears exactly then, and
    # the polish ends at least as low.
    logs, f32n = Test.collect_test_logs() do
        fit_model(dmn, NoLimits.MLE(); precision = Float32, float32_polish = false)
    end
    stall = NoLimits._float32_zero_step(NoLimits.get_raw(f32n))
    @test any(l -> occursin("zero step", string(l.message)), logs) == stall
    f32p = fit_model(dmn, NoLimits.MLE(); precision = Float32)
    @test NoLimits.get_notes(f32p).float32_phase.zero_step == stall
    @test NoLimits.get_notes(f32p).float64_polish.ran == stall
    @test NoLimits.get_notes(f32n).float64_polish.reason === (stall ? :disabled : :no_zero_step)
    @test !stall || NoLimits.get_converged(f32n) === false
    @test NoLimits.get_notes(f32p).float32_phase.objective ≈ NoLimits.get_objective(f32n) rtol = 1.0e-6
    @test NoLimits.get_objective(f32p) <= NoLimits.get_objective(f32n)
    # the detector on an objective that is flat below its resolution, and on a smooth one
    O = NoLimits.OptimizationOptimJL.Optim
    ros(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    gr!(G, x) = (G[1] = -2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2); G[2] = 200 * (x[2] - x[1]^2))
    @test NoLimits._float32_zero_step(O.optimize(x -> Float64(Float32(1000 + ros(x))), gr!, [-1.2, 1.0], O.LBFGS()))
    @test !NoLimits._float32_zero_step(O.optimize(ros, gr!, [-1.2, 1.0], O.LBFGS()))
    @test !NoLimits._float32_zero_step(nothing)
    # Multistart forwards the keyword to every start
    ms = NoLimits.Multistart(dists = (; σ = LogNormal(log(0.3), 0.1)), n_draws_requested = 2, n_draws_used = 2)
    rms = fit_model(ms, dm, NoLimits.MLE(; optim_kwargs = (; maxiters = 20)); precision = Float32)
    @test eltype(NoLimits.get_params(rms; scale = :untransformed)) === Float64

    # supported scope
    @test_throws r"Float64 \(the default\) or Float32" fit_model(dm, NoLimits.MLE(); precision = Float16)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature())
        @test_throws r"MLE and MAP \(models without random effects\), Pooled, PooledMap, VEM.*mode solves and log-determinants.*need Float64" fit_model(fx_re_dm(), m; precision = Float32)
    end
    @test_throws r"MLE and MAP" fit_model(dm, NoLimits.MiniBatch(NoLimits.MLE(); schedule = 2); precision = Float32)
    @test_throws r"random effects" fit_model(fx_re_dm(), NoLimits.MLE(); precision = Float32)
    dfw = transform(fx_nore_df(), :ID => (id -> 1.0 .+ 0 .* id) => :w)
    dmw = DataModel(fx_nore_model(), dfw; primary_id = :ID, time_col = :t, weights = :w)
    @test_throws r"weights" fit_model(dmw, NoLimits.MLE(); precision = Float32)
end
