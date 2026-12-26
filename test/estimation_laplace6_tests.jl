using Test
using DataFrames
using DataInterpolations
using NoLimits
using JLD2
using OptimizationNLopt
using FiniteDifferences
using ForwardDiff
using LineSearches
using OptimizationBBO
using Optimization
using OptimizationOptimJL
import Optimisers
using Distributions
using ComponentArrays
using LinearAlgebra
using Random
using SciMLBase
using OrdinaryDiffEq

# Part 2 of the consolidated Laplace tests (split from
# estimation_laplace_tests.jl for CI shard balance; the three files run in
# different shards and are self-contained).

# Fresh Laplace EBE cache scaffold (shared by the Hutchinson tests).
function _make_laplace_ebe_cache(T::Type, n_batches::Int)
    bstar_cache = NoLimits._LaplaceBStarCache(
        [Vector{T}() for _ in 1:n_batches], falses(n_batches)
    )
    grad_cache = NoLimits._LaplaceGradCache(
        [Vector{T}() for _ in 1:n_batches],
        fill(T(NaN), n_batches),
        [Vector{T}() for _ in 1:n_batches],
        falses(n_batches)
    )
    ad_cache = NoLimits._init_laplace_ad_cache(n_batches)
    hess_cache = NoLimits._init_laplace_hess_cache(T, n_batches)
    return NoLimits._LaplaceCache(
        nothing, bstar_cache, grad_cache, ad_cache, hess_cache
    )
end

@testset "Hessian-based inner optimizer gets a SecondOrder adtype (#471, #587)" begin
    # OptimizationBase warned once per inner solve when the adtype was not SecondOrder.
    # fx_mg_dm has nested batches, solved on the block-arrow path (#587)
    cases = (
        (fx_re_dm(), NoLimits.Laplace, (;), OptimizationOptimJL.Newton()),
        (fx_re_dm(), NoLimits.FOCEI, (;), OptimizationOptimJL.Newton()),
        (fx_mg_dm(), NoLimits.Laplace, (;), OptimizationOptimJL.NewtonTrustRegion()),
        (fx_mg_dm(), NoLimits.FOCEI, (;), OptimizationOptimJL.NewtonTrustRegion()),
        (fx_mg_dm(), NoLimits.FOCEI, (; interaction = false), OptimizationOptimJL.Newton()),
    )
    for (dm, M, extra, inner) in cases
        logs, res = Test.collect_test_logs(min_level = Base.CoreLogging.Warn) do
            fit_model(dm, M(; extra..., inner_optimizer = inner, optim_kwargs = (maxiters = 2,)))
        end
        @test isfinite(NoLimits.get_objective(res))
        @test !any(l -> occursin("second order", string(l.message)), logs)
    end
end

@testset "Laplace objective cache only reuses valid gradients" begin
    θ = ComponentArray((a = 0.1, σ = 0.2))
    axs = getaxes(θ)
    cache = NoLimits._LaplaceObjCache{Float64, ComponentArray}(
        nothing, Inf,
        ComponentArray(zeros(Float64, length(θ)), axs), false
    )
    NoLimits._laplace_obj_cache_set_obj!(cache, θ, 1.0)
    @test NoLimits._laplace_obj_cache_lookup(cache, θ, 1.0e9) === nothing
    grad = ComponentArray([3.0, 4.0], axs)
    NoLimits._laplace_obj_cache_set_obj_grad!(cache, θ, 2.0, grad)
    hit = NoLimits._laplace_obj_cache_lookup(cache, θ, 0.0)
    @test hit !== nothing && hit[1] == 2.0 && collect(hit[2]) == collect(grad)
end

@testset "Laplace threaded cache fallback preserves ODE options" begin
    dm = fx_ode_dm()
    ll_cache = build_ll_cache(dm; ode_kwargs = (abstol = 1.0e-8, reltol = 1.0e-7))
    threaded = NoLimits._laplace_thread_caches(dm, ll_cache, 2)
    @test length(threaded) == 2
    @test all(c -> c.ode_args == ll_cache.ode_args, threaded)
    @test all(c -> c.ode_kwargs == ll_cache.ode_kwargs, threaded)
end

# Rosenbrock23 cannot carry the nested duals of the one-pass Laplace gradient (F32).
@testset "Laplace with Rosenbrock23 gives an actionable error" begin
    m = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.3, scale = :log)
            ω = RealNumber(0.3, scale = :log)
            k = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ -k * exp(η) * tanh(x1)
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:3, inner = 3), t = repeat([0.0, 0.5, 1.0], 3),
        y = [1.0, 0.8, 0.7, 1.1, 0.9, 0.7, 0.9, 0.8, 0.6]
    )
    dm = DataModel(set_solver_config(m; alg = Rosenbrock23()), df; primary_id = :ID, time_col = :t)
    err = try
        fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
        nothing
    catch e
        e
    end
    @test err !== nothing && occursin("Rodas5P", sprint(showerror, err))
end

@testset "reestimate_ebes" begin
    dm = fx_re_dm()
    n = length(get_individuals(dm))
    res_new = reestimate_ebes(fx_laplace())
    re = get_random_effects(res_new)
    @test re isa NamedTuple && haskey(re, :η) && nrow(re.η) == n
    res_nostore = fit_model(
        dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 3,)); store_data_model = false
    )
    @test nrow(get_random_effects(dm, reestimate_ebes(dm, res_nostore)).η) == n
    @test nrow(get_random_effects(reestimate_ebes(fx_laplace(); individuals = [1, 2])).η) ==
        n
    path = tempname() * ".jld2"
    save_fit(path, fx_laplace())
    @test nrow(get_random_effects(dm, reestimate_ebes(dm, load_fit(path; dm = dm))).η) == n
    re_saem = get_random_effects(reestimate_ebes(fx_saem()))
    @test re_saem isa NamedTuple && haskey(re_saem, :η) && nrow(re_saem.η) == n
end

@testset "reestimate_ebes mcmc sampling" begin
    res_new = reestimate_ebes(
        fx_laplace(); ebe_multistart_sampling = :mcmc,
        ebe_multistart_n = 5, ebe_mcmc_n_adapt = 2
    )
    re = get_random_effects(res_new)
    @test re isa NamedTuple && haskey(re, :η) &&
        nrow(re.η) == length(get_individuals(fx_re_dm()))
    # the string spelling is accepted like the other sampling options (#555)
    res_str = reestimate_ebes(
        fx_laplace(); ebe_multistart_sampling = "mcmc",
        ebe_multistart_n = 5, ebe_mcmc_n_adapt = 2
    )
    @test nrow(get_random_effects(res_str).η) == length(get_individuals(fx_re_dm()))
    @test_throws r":lhs, :random or :mcmc" reestimate_ebes(
        fx_laplace(); ebe_multistart_sampling = :sobol
    )
end

@testset "Laplace with NormalizingPlanarFlow custom base_dist" begin
    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.3, 0.25]
    )
    function make_npf_model(base)
        @Model begin
            @fixedEffects begin
                a = RealNumber(0.1)
                σ = RealNumber(0.3, scale = :log)
                ψ = NPFParameter(1, 2; seed = 1, calculate_se = false, base_dist = base)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                η = RandomEffect(NormalizingPlanarFlow(ψ); column = :ID)
            end
            @formulas begin
                y ~ Normal(a + η[1], σ)
            end
        end
    end
    res_default = fit_model(
        DataModel(make_npf_model(nothing), df; primary_id = :ID, time_col = :t),
        NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))
    )
    @test res_default isa FitResult
    res_mvn = fit_model(
        DataModel(
            make_npf_model(MvNormal([0.5], [2.0;;])), df; primary_id = :ID, time_col = :t
        ),
        NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))
    )
    @test res_mvn isa FitResult
    res_tdist = fit_model(
        DataModel(
            make_npf_model(MvTDist(5, zeros(1), ones(1, 1))),
            df; primary_id = :ID, time_col = :t
        ),
        NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))
    )
    @test res_tdist isa FitResult
    @test NoLimits.get_objective(res_default) != NoLimits.get_objective(res_tdist)

    # GHQuadrature integrates against the declared base: compare with η-grid integrals
    # of the flow's own density (marginal of the fit's reference-space rule, and the prior
    # mean under the prior-centered transport rule).
    for base in (MvNormal([0.5], [2.0;;]), MvTDist(5, zeros(1), ones(1, 1)))
        dm = DataModel(make_npf_model(base), df; primary_id = :ID, time_col = :t)
        θ = NoLimits.get_params(dm; scale = :untransformed)
        _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
        llc = NoLimits.build_ll_cache(dm; force_saveat = true)
        builder = NoLimits.create_random_effect_distribution(NoLimits.get_random(NoLimits.get_model(dm)))
        grid = range(-30.0, 30.0; length = 60_001)
        ref = 0.0
        for info in infos
            i = only(NoLimits.get_inds(info))
            flow = builder(θ, NoLimits.get_const_cov(NoLimits.get_individuals(dm)[i]), llc.model_funs, llc.helpers).η
            ys = df.y[df.ID .== unique(df.ID)[i]]
            lv = [logpdf(flow, [e]) + sum(logpdf(Normal(θ.a + e, θ.σ), y) for y in ys) for e in grid]
            m = maximum(lv)
            ref += m + log(step(grid) * sum(exp.(lv .- m)))
        end
        @test NoLimits.ghq_marginal(dm, θ; level = 15) ≈ ref atol = 1.0e-4
        if base isa MvNormal
            flow = builder(θ, NoLimits.get_const_cov(NoLimits.get_individuals(dm)[1]), llc.model_funs, llc.helpers).η
            mean_ref = step(grid) * sum(e * exp(logpdf(flow, [e])) for e in grid)
            pm = NoLimits.build_re_measure_from_batch(infos[1], θ, cc, dm, llc)
            sg = NoLimits.get_sparse_grid(1, 60)
            mean_rule = sum(
                exp(sg.logweights[r] + NoLimits.logcorrection(pm, sg.nodes[:, r])) *
                    NoLimits.transform(pm, sg.nodes[:, r])[1] for r in axes(sg.nodes, 2)
            )
            @test mean_rule ≈ mean_ref atol = 1.0e-6
        end
    end
end

@testset "Laplace penalty enters objective AND gradient" begin
    dm = fx_re_dm()
    res_unpen = fit_model(dm, NoLimits.Laplace())
    res_pen = fit_model(dm, NoLimits.Laplace(); penalty = (a = 1.0e6,))
    a_unpen = NoLimits.get_params(res_unpen; scale = :untransformed).a
    a_pen = NoLimits.get_params(res_pen; scale = :untransformed).a
    # The ridge penalty w·a² with a huge weight must pull â to ≈ 0. With the
    # historical bug the reported gradient lacked the penalty term, so the
    # optimizer stalled at (or walked toward) the unpenalized optimum.
    @test abs(a_pen) < 0.05
    @test abs(a_pen) < abs(a_unpen)
end

# ── Hutchinson logdet-gradient option (folded from estimation_hutchinson) ────

@testset "Hutchinson logdet gradient approximates trace" begin
    Random.seed!(1234)
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    pairing, batch_infos, const_cache = NoLimits._build_re_batch_infos(
        dm, NamedTuple()
    )
    ll_cache = build_ll_cache(dm)
    θu = get_θ0_untransformed(model.fixed.fixed)
    ebe_cache = _make_laplace_ebe_cache(eltype(θu), length(batch_infos))

    info = batch_infos[1]
    b = NoLimits._laplace_default_b0(dm, info, θu, const_cache, ll_cache)

    res_exact = NoLimits._laplace_grad_batch(
        dm, info, θu, b, const_cache, ll_cache, ebe_cache.ad_cache, 1;
        use_trace_logdet_grad = true,
        use_hutchinson = false
    )
    res_hutch = NoLimits._laplace_grad_batch(
        dm, info, θu, b, const_cache, ll_cache, ebe_cache.ad_cache, 1;
        use_trace_logdet_grad = true,
        use_hutchinson = true,
        hutchinson_n = 16
    )

    denom = max(norm(res_exact.grad), eps())
    rel_err = norm(res_hutch.grad - res_exact.grad) / denom
    @test rel_err < 0.6
end

@testset "Hutchinson gradients are driven by passed rng" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η1 = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η2 = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η1 + η2, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3, 4, 4],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.3, 0.2, 0.05, -0.05]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = build_ll_cache(dm)
    θu = get_θ0_untransformed(model.fixed.fixed)
    method = @test_deprecated NoLimits.Laplace(; use_hutchinson = true, hutchinson_n = 1)

    function eval_grad(global_seed::Int, rng_seed::Int)
        Random.seed!(global_seed)
        ebe_cache = _make_laplace_ebe_cache(eltype(θu), length(batch_infos))
        _, g, _ = NoLimits._laplace_objective_and_grad(
            dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
            inner = method.inner,
            hessian = method.hessian,
            cache_opts = method.cache,
            multistart = method.multistart,
            rng = MersenneTwister(rng_seed)
        )
        return collect(g)
    end

    g1 = eval_grad(1, 123)
    g2 = eval_grad(2, 123)
    g3 = eval_grad(1, 999)

    @test isapprox(g1, g2; atol = 1.0e-12, rtol = 1.0e-12)
    @test maximum(abs.(g1 .- g3)) > 1.0e-6
end

# The inner solve stops at a small step. Next to a collapsed random-effect SD such a step can be
# a whole SD long; value and outer gradient must not depend on that.
@testset "value and outer gradient with a collapsed random-effect SD" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            ω = RealNumber(0.4, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
            κ = RandomEffect(Normal(0.0, ω); column = :SITE)
        end
        @formulas begin
            y ~ Normal(η + κ, σ)
        end
    end
    id = repeat(1:6; inner = 3)
    y = [0.2 + 0.05 * i + 0.03 * j for i in 1:6 for j in 1:3]
    # one site per individual: dense batches; three individuals per site: block-arrow batches
    for site in (id, (id .+ 2) .÷ 3)
        df = DataFrame(ID = id, SITE = site, t = repeat(1.0:3.0, 6), y = y)
        dm = DataModel(model, df; primary_id = :ID, time_col = :t)
        exact(θ) = logpdf(
            MvNormal(fill(θ[1], 18), Symmetric(θ[3]^2 * I + θ[2]^2 .* ((id .== id') .+ (site .== site')))), y
        )
        for ω in (0.4, 1.0e-3, 1.0e-5), curvature in (ExactHessianCurvature(), FisherInformationCurvature(true))
            θ = ComponentArray(a = 0.5, ω = ω, σ = 0.3)
            # no multistart: the solve starts at the prior mean, at 1e-5 less than 1e-8 from the mode
            inner = NewtonInner(; curvature = curvature, x_abstol = 1.0e-8)
            opts = EBEOptions(; optimizer = inner, grad_tol = 1.0e10)
            value, grad = laplace_marginal_gradient(dm, θ; curvature = curvature, ebe_options = opts)
            @test value ≈ exact([0.5, ω, 0.3]) rtol = 1.0e-8
            # at 1e-5 the derivative for ω itself still depends on how exact the mode is
            k = ω > 1.0e-4 ? (1:3) : [1, 3]
            @test collect(grad)[k] ≈ ForwardDiff.gradient(exact, [0.5, ω, 0.3])[k] rtol = 1.0e-6
        end
        # random effects in large units: the gradient is below the tolerance also far from the mode
        U = 1.0e11
        dmU = DataModel(model, DataFrame(ID = id, SITE = site, t = df.t, y = U .* y); primary_id = :ID, time_col = :t)
        θU = ComponentArray(a = 0.5U, ω = 0.4U, σ = 0.3U)
        trust = NewtonInner(; x_abstol = 1.0e-8, globalization = :trust_region)
        lbfgs = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0))
        for m in (
                NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.Laplace(; inner_optimizer = trust),
                NoLimits.Laplace(; inner_optimizer = lbfgs),
            )
            v, g = NoLimits.objective_and_gradient(m, dmU, θU)
            @test v ≈ exact([0.5, 0.4, 0.3]) - 18 * log(U) rtol = 1.0e-10
            @test U .* collect(g) ≈ ForwardDiff.gradient(exact, [0.5, 0.4, 0.3]) rtol = 1.0e-6
        end
        # objective at x, at y2 with dual numbers, at x: the modes stored in between belong to y2
        lap = NoLimits.Laplace()
        _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
        llc = NoLimits.build_ll_cache(dm; force_saveat = true)
        ebe() = NoLimits._init_laplace_eval_cache(length(infos), Float64)
        obj(θ, e) = NoLimits._laplace_objective_only(
            dm, infos, θ, cc, llc, e; inner = lap.inner, hessian = lap.hessian, cache_opts = lap.cache,
            multistart = lap.multistart, rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial()
        )
        partials(θ, e) = ForwardDiff.gradient(v -> obj(ComponentArray(v, getaxes(θ)), e), collect(θ))
        x, y2, e = ComponentArray(a = 0.5, ω = 0.4, σ = 0.3), ComponentArray(a = 0.8, ω = 0.2, σ = 0.3), ebe()
        fx = obj(x, e)
        @test partials(x, e) ≈ partials(x, ebe())
        partials(y2, e)
        @test obj(x, e) ≈ fx rtol = 1.0e-10
    end
end

# ── NewtonInner inner optimizer (folded from estimation_newton_inner) ────────
# NewtonInner is the default inner-EBE optimizer of Laplace and FOCEI. These tests
# check that (1) NewtonInner() gives the fits of the default within inner-solver
# tolerance, (2) the `max_dim` fallback gives the objective of the default, and (3)
# its inner solutions agree with those of LBFGS, the default of
# `_laplace_solve_batch!`, at matching gradient tolerances.

function _newton_test_dm()
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.8)
            b = RealNumber(0.3)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            lin = a + b * x.Age + η
            y ~ Normal(lin, σ)
        end
    end
    rng = Xoshiro(11)
    rows = NamedTuple[]
    for i in 1:40
        age = 0.5 + 0.05 * (i % 20)
        ηi = 0.4 * randn(rng)
        for j in 1:6
            t = (j - 1) * 0.5
            y = 0.8 + 0.3 * age + ηi + 0.4 * randn(rng)
            push!(rows, (ID = i, t = t, Age = age, y = y))
        end
    end
    return DataModel(model, DataFrame(rows); primary_id = :ID, time_col = :t)
end

@testset "NewtonInner inner solver" begin
    dm = _newton_test_dm()

    @testset "inner solve agrees with the default optimizer" begin
        llc = NoLimits.build_ll_cache(dm; force_saveat = true)
        _, binfos, ccache = NoLimits._build_re_batch_infos(dm, NamedTuple())
        θ = NoLimits.get_θ0_untransformed(get_model(dm).fixed.fixed)
        adc = NoLimits._init_laplace_ad_cache(length(binfos))
        for bi in (1, 5, 17)
            info = binfos[bi]
            b0 = zeros(info.n_b)
            sol_def = NoLimits._laplace_solve_batch!(dm, info, θ, ccache, llc, adc, bi, b0)
            sol_new = NoLimits._laplace_solve_batch!(
                dm, info, θ, ccache, llc, adc, bi, b0;
                optimizer = NewtonInner()
            )
            @test sol_new isa NoLimits._NewtonSol
            @test sol_new.converged
            @test NoLimits._laplace_sol_grad_norm(sol_new) <= 1.0e-8
            @test collect(sol_new.u) ≈ collect(sol_def.u) atol = 1.0e-6
            @test NoLimits._laplace_sol_logf(sol_new) ≈ NoLimits._laplace_sol_logf(sol_def) atol = 1.0e-8
        end
    end

    # #650: -H indefinite at the start, random effects of scales 1e4 and 1e-2
    @testset "indefinite start with badly scaled random effects" begin
        t = collect(0.0:5.0)
        y = log10(5000.0) .- 0.02 .* t ./ log(10)
        f = b -> (b[1] > 0 && b[2] > 0) ?
            logpdf(LogNormal(9.9, 0.4), b[1]) + logpdf(LogNormal(-4.0, 0.4), b[2]) +
            sum(logpdf.(Normal.(log10(b[1]) .- b[2] .* t ./ log(10), 0.25), y)) : oftype(b[1], -Inf)
        b0 = [exp(9.98), exp(-3.92)]
        @test !isposdef(-ForwardDiff.hessian(f, b0))
        rc = ForwardDiff.DiffResults.HessianResult(b0)
        sol = NoLimits._newton_exact_loop(
            f, copy(b0), rc, ForwardDiff.HessianConfig(f, rc, b0), NewtonInner(x_abstol = 1.0e-10), nothing
        )
        @test sol.converged
        @test maximum(abs, ForwardDiff.gradient(f, sol.u) .* sol.u) <= 1.0e-6
        @test isposdef(-ForwardDiff.hessian(f, sol.u))
        # #678: near-zero eigenvalue of the scaled -H; the step stays at most one scaled unit
        Hs = -[1.0 1.001; 1.001 1.0]
        gs = [1.0, -1.0]
        Δs = NoLimits._newton_direction(Hs, gs)
        @test dot(gs, Δs) > 0
        @test norm(sqrt.(abs.(diag(-Hs))) .* Δs) <= 1 + 1.0e-12
    end

    @testset "Gauss-Newton curvature: one-pass gradient and mode" begin
        llc = NoLimits.build_ll_cache(dm; force_saveat = true)
        _, binfos, ccache = NoLimits._build_re_batch_infos(dm, NamedTuple())
        θ = NoLimits.get_θ0_untransformed(get_model(dm).fixed.fixed)
        adc = NoLimits._init_laplace_ad_cache(length(binfos))
        gn = NewtonInner(curvature = FisherInformationCurvature(true), x_abstol = 1.0e-12)
        for bi in (1, 5, 17)
            info = binfos[bi]
            b = fill(0.3, info.n_b)
            f = NoLimits._LaplaceLogfBatch(dm, info, θ, ccache, llc)
            g1, negH = NoLimits._focei_grad_negH_batch(dm, info, θ, b, ccache, llc; interaction = true)
            @test g1 ≈ NoLimits.ForwardDiff.gradient(f, b) rtol = 1.0e-10
            @test -negH ≈ NoLimits._build_hess_b(FisherInformationCurvature(true), dm, info, θ, b, ccache, llc, nothing, 1)
            sol_def = NoLimits._laplace_solve_batch!(dm, info, θ, ccache, llc, adc, bi, zeros(info.n_b))
            sol_gn = NoLimits._laplace_solve_batch!(dm, info, θ, ccache, llc, adc, bi, zeros(info.n_b); optimizer = gn)
            @test sol_gn isa NoLimits._NewtonSol
            @test sol_gn.converged
            @test collect(sol_gn.u) ≈ collect(sol_def.u) atol = 1.0e-6
        end
        @test_throws ErrorException NewtonInner(x_abstol = -1.0)
        @test_throws ErrorException NewtonInner(curvature = :fisher)
        # default step tolerance of the estimators' inner solves (#683)
        @test NoLimits.Laplace().inner.optimizer.x_abstol == 1.0e-8
        @test NoLimits.FOCEI().inner.optimizer.x_abstol == 1.0e-8
        @test NoLimits.GHQuadrature().inner.optimizer.x_abstol == 1.0e-8
    end

    @testset "trust-region globalization" begin
        llc = NoLimits.build_ll_cache(dm; force_saveat = true)
        _, binfos, ccache = NoLimits._build_re_batch_infos(dm, NamedTuple())
        θ = NoLimits.get_θ0_untransformed(get_model(dm).fixed.fixed)
        adc = NoLimits._init_laplace_ad_cache(length(binfos))
        @test NewtonInner().globalization === :linesearch
        @test_throws ErrorException NewtonInner(globalization = :dogleg)
        for curv in (ExactHessianCurvature(), FisherInformationCurvature(true))
            tr = NewtonInner(
                curvature = curv, x_abstol = 1.0e-10, maxiters = 1000, globalization = :trust_region
            )
            for bi in (1, 5, 17)
                info = binfos[bi]
                sol_def = NoLimits._laplace_solve_batch!(dm, info, θ, ccache, llc, adc, bi, zeros(info.n_b))
                sol_tr = NoLimits._laplace_solve_batch!(
                    dm, info, θ, ccache, llc, adc, bi, fill(3.0, info.n_b); optimizer = tr
                )
                @test sol_tr isa NoLimits._NewtonSol
                @test sol_tr.converged
                @test collect(sol_tr.u) ≈ collect(sol_def.u) atol = 1.0e-6
                @test NoLimits._laplace_sol_logf(sol_tr) ≈ NoLimits._laplace_sol_logf(sol_def) atol = 1.0e-8
            end
        end
        # at the iteration cap the solve is not converged and falls back to LBFGS (#426)
        tr1 = NewtonInner(maxiters = 1, globalization = :trust_region)
        info = binfos[1]
        raw = NoLimits._newton_tr_inner_solve(
            dm, info, θ, ccache, llc, adc, 1, fill(5.0, info.n_b), tr1
        )
        @test !raw.converged
        sol_def = NoLimits._laplace_solve_batch!(dm, info, θ, ccache, llc, adc, 1, zeros(info.n_b))
        sol_1 = NoLimits._laplace_solve_batch!(dm, info, θ, ccache, llc, adc, 1, fill(5.0, info.n_b); optimizer = tr1)
        @test collect(sol_1.u) ≈ collect(sol_def.u) atol = 1.0e-4
    end

    @testset "Laplace fit matches default within tolerance" begin
        res_def = fit_model(
            dm, NoLimits.Laplace(optim_kwargs = (maxiters = 40,));
            serialization = EnsembleSerial(), rng = Xoshiro(3)
        )
        res_new = fit_model(
            dm,
            NoLimits.Laplace(
                optim_kwargs = (maxiters = 40,),
                inner_optimizer = NewtonInner()
            );
            serialization = EnsembleSerial(), rng = Xoshiro(3)
        )
        @test isfinite(get_objective(res_new))
        @test get_objective(res_new) ≈ get_objective(res_def) rtol = 1.0e-6 atol = 1.0e-6
        # Qualified: MCMCChains (loaded by earlier files in the same batch
        # subprocess) also exports a `get_params`, making the bare name ambiguous.
        @test collect(
            NoLimits.get_params(
                res_new;
                scale = :transformed
            )
        ) ≈
            collect(NoLimits.get_params(res_def; scale = :transformed)) rtol = 1.0e-3 atol = 1.0e-3
        eta_def = get_random_effects(dm, res_def, :η)
        eta_new = get_random_effects(dm, res_new, :η)
        @test eta_new ≈ eta_def atol = 1.0e-4
    end

    @testset "FOCEI fit matches default within tolerance" begin
        res_def = fit_model(
            dm, NoLimits.FOCEI(optim_kwargs = (maxiters = 40,));
            serialization = EnsembleSerial(), rng = Xoshiro(3)
        )
        res_new = fit_model(
            dm,
            NoLimits.FOCEI(
                optim_kwargs = (maxiters = 40,),
                inner_optimizer = NewtonInner()
            );
            serialization = EnsembleSerial(), rng = Xoshiro(3)
        )
        @test isfinite(get_objective(res_new))
        @test get_objective(res_new) ≈ get_objective(res_def) rtol = 1.0e-6 atol = 1.0e-6
    end

    @testset "max_dim fallback reproduces the default path" begin
        res_def = fit_model(
            dm, NoLimits.Laplace(optim_kwargs = (maxiters = 15,));
            serialization = EnsembleSerial(), rng = Xoshiro(3)
        )
        res_fb = fit_model(
            dm,
            NoLimits.Laplace(
                optim_kwargs = (maxiters = 15,),
                inner_optimizer = NewtonInner(max_dim = 0)
            );
            serialization = EnsembleSerial(), rng = Xoshiro(3)
        )
        @test get_objective(res_fb) ≈ get_objective(res_def) rtol = 1.0e-10 atol = 1.0e-10
    end
end

# Hessian in the transformed parameters x[idx] of the marginal objective plus Σθ² (θ on the natural
# scale): the exact one as a function of the serialization, and finite differences of the gradient.
function _marginal_hess(dm, m, x; idx = eachindex(x), constants_re = NamedTuple())
    hmode = m isa NoLimits.FOCEI ? NoLimits._FOCEIHess(m.interaction) : NoLimits._ExactHess()
    _, infos, cc = NoLimits._build_re_batch_infos(dm, constants_re)
    llc = NoLimits._with_foce(NoLimits.build_ll_cache(dm; force_saveat = true), NoLimits._foce_of(hmode))
    inner = NoLimits._wald_tight_inner(NoLimits._resolve_inner_options(m.inner, dm))
    inv_transform = NoLimits.get_inverse_transform(NoLimits.get_fixed(NoLimits.get_model(dm)))
    axs = getaxes(NoLimits.get_params(dm; scale = :transformed))
    θ(z) = (v = Vector{eltype(z)}(x); v[idx] = z; inv_transform(ComponentArray(v, axs)))
    obj_grad(z, ebe; kw...) = NoLimits._laplace_objective_and_grad(
        dm, infos, θ(z), cc, llc, ebe; inner, hessian = m.hessian, hmode, rng = Xoshiro(0),
        cache_opts = NoLimits.LaplaceCacheOptions(0.0),
        multistart = NoLimits._resolve_multistart_options(m.multistart, inner), kw...
    )
    function hess(serialization)
        ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
        obj_grad(x[idx], ebe; serialization, keep_hess = true)
        return NoLimits._laplace_outer_hess(
            θu -> sum(abs2, θu), θ, x[idx], dm, infos, cc, llc, ebe; serialization, hmode
        )[1]
    end
    function ref()
        ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
        function grad(z)
            g = collect(obj_grad(z, ebe; serialization = SciMLBase.EnsembleSerial())[2]) .+ 2 .* collect(θ(z))
            return ForwardDiff.jacobian(v -> collect(θ(v)), z)' * g
        end
        return FiniteDifferences.jacobian(FiniteDifferences.central_fdm(5, 1), grad, x[idx])[1]
    end
    return hess, ref
end

# The outer derivative-free optimizers size each coordinate's first step by that
# coordinate's own value, so a correlated Ω starting at [1 ε; ε 1] leaves the second
# log-Cholesky diagonal (≈ -ε²/2) effectively frozen. Preconditioning gives every
# coordinate a first step of at least 1, so the covariance block can actually move.
@testset "preconditioning frees a near-zero transformed coordinate" begin
    model = @Model begin
        @fixedEffects begin
            tcl = RealNumber(log(0.05))
            tv = RealNumber(log(1.0))
            Ω = RealPSDMatrix([1.0 0.01; 0.01 1.0], scale = :cholesky)
            σ = RealNumber(0.2, scale = :log)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end

        @formulas begin
            cp = exp(tcl + η[1]) / exp(tv + η[2])
            y ~ Normal(cp, σ)
        end
    end

    rng = Xoshiro(7)
    ids = repeat(1:12; inner = 4)
    df = DataFrame(
        ID = ids, t = repeat([0.5, 1.0, 2.0, 4.0], 12),
        y = 0.05 .* exp.(0.4 .* randn(rng, 48))
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    # The exact Hessian next to a singular Ω, diagonal entry d of its factor (#737): it converges as
    # d², but terms as large as Ω⁻¹ cancel, and at d = 1e-4 the reference has lost all digits.
    H1, H2 = map((1.0e-2, 1.0e-4)) do d
        x = collect(NoLimits.get_params(dm; scale = :transformed))
        x[4:5] = [0.5, log(d)]
        hess, ref = _marginal_hess(dm, NoLimits.FOCEI(), x)
        H = hess(SciMLBase.EnsembleSerial())
        d == 1.0e-2 && @test H ≈ ref() rtol = 1.0e-4
        H
    end
    @test H2 ≈ H1 rtol = 1.0e-4

    # BOBYQA is pinned, not defaulted: this test exercises a DERIVATIVE-FREE pathology - such an
    # optimizer sizes each coordinate's first step by that coordinate's own value, so a
    # coordinate starting near zero never moves, and preconditioning is what frees it. The
    # default optimizer is gradient-based and does not size steps that way, so leaving the
    # optimizer implicit would silently stop testing the thing this testset is named after.
    bob = NLopt.LN_BOBYQA()
    on = fit_model(dm, NoLimits.Laplace(; optimizer = bob); rng = Xoshiro(1))
    off = fit_model(
        dm, NoLimits.Laplace(; optimizer = bob, precondition = false); rng = Xoshiro(1)
    )
    Ω_on = NoLimits.get_params(on; scale = :untransformed).Ω
    Ω_off = NoLimits.get_params(off; scale = :untransformed).Ω

    # Preconditioning must never do worse, and it must move Ω[2,2] off its start.
    @test NoLimits.get_objective(on) <= NoLimits.get_objective(off) + 1.0e-8
    @test abs(Ω_on[2, 2] - 1.0) > abs(Ω_off[2, 2] - 1.0)

    # The gradient-based default does not size steps by |x0|, so preconditioning neither frees
    # nor freezes a coordinate there - it must simply not disturb the fit. Asserted two-sided on
    # purpose: which of two optimizer parameterizations lands infinitesimally lower is arbitrary
    # (they agree to ~1e-8 relative here), so a one-sided inequality would fail on a coin flip.
    on_d = fit_model(dm, NoLimits.Laplace(); rng = Xoshiro(1))
    off_d = fit_model(dm, NoLimits.Laplace(; precondition = false); rng = Xoshiro(1))
    @test isfinite(NoLimits.get_objective(on_d))
    @test NoLimits.get_objective(on_d) ≈ NoLimits.get_objective(off_d) rtol = 1.0e-4
end

# Preconditioning rescales the outer variable, so the gradient handed to the optimizer
# must carry the per-coordinate factor: G_z[i] = s[i] * G_θ[i]. Both fits below start at
# the same θ0 (z = 0 maps to θ0), so the two gradients are taken at the identical point
# and a factor missing on any single coordinate shows up as a ratio != s[i].
@testset "preconditioned gradient carries the per-coordinate factor" begin
    model = @Model begin
        @fixedEffects begin
            tcl = RealNumber(log(0.05))
            tv = RealNumber(log(1.0))
            Ω = RealPSDMatrix([1.0 0.01; 0.01 1.0], scale = :cholesky)
            σ = RealNumber(0.2, scale = :log)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end

        @formulas begin
            cp = exp(tcl + η[1]) / exp(tv + η[2])
            y ~ Normal(cp, σ)
        end
    end

    rng = Xoshiro(11)
    df = DataFrame(
        ID = repeat(1:15; inner = 4), t = repeat([0.5, 1.0, 2.0, 4.0], 15),
        y = 0.05 .* exp.(0.3 .* randn(rng, 60))
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    lay_pc = NoLimits.free_parameter_layout(NoLimits.get_fixed(NoLimits.get_model(dm)))
    s = NoLimits._precondition_scale(
        NoLimits.get_model(dm), lay_pc.free_names, lay_pc.θ0_free_t
    )

    first_gradient = pc -> begin
        res = fit_model(
            dm,
            NoLimits.Laplace(;
                precondition = pc,
                optimizer = OptimizationOptimJL.LBFGS(
                    linesearch = LineSearches.BackTracking()
                ),
                optim_kwargs = (;
                    maxiters = 1, store_trace = true,
                    extended_trace = true,
                )
            );
            rng = Xoshiro(1)
        )
        collect(NoLimits.get_raw(res).trace[1].metadata["g(x)"])
    end

    g_off = first_gradient(false)
    g_on = first_gradient(true)
    @test length(g_on) == length(s)
    @test all(isapprox(g_on[i] / g_off[i], s[i]; rtol = 1.0e-6) for i in eachindex(g_off))
end

@testset "AD-incompatible and bounded-support RE distributions (#247)" begin
    # NoncentralT/F/Chisq/Beta and StudentizedRange reach Rmath through
    # StatsFuns.RFunctions, which converts its argument to Float64. That is an upstream
    # ForwardDiff incompatibility, so the marginal estimators reject them up front
    # instead of failing with a MethodError deep in the AD path.
    m_nct = @Model begin
        @fixedEffects begin
            a = RealNumber(0.4)
            σ = RealNumber(0.35; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Distributions.NoncentralT(5.0, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:4, inner = 3), t = repeat(0.0:2.0, 4), y = collect(1.0:12.0)
    )
    dm_nct = DataModel(m_nct, df; primary_id = :ID, time_col = :t)
    for method in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature())
        @test_throws ArgumentError fit_model(dm_nct, method)
    end
    # The parse-time distribution symbol must survive module qualification, otherwise
    # every `Distributions.X(...)` random effect is seen as `:unknown`.
    @test NoLimits.get_re_types(NoLimits.get_random(m_nct)).η === :NoncentralT

    # Every empirical Bayes mode of this bounded-support RE prior lies on a support edge.
    # The interior formula met the infeasibility wall there at every θ; the one-sided
    # approximation (#525) gives the marginal of this Gaussian integrand.
    m_unif = @Model begin
        @fixedEffects begin
            a = RealNumber(0.4)
            σ = RealNumber(0.35; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Uniform(-1.0, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df_u = DataFrame(
        ID = repeat(1:4, inner = 3), t = repeat(0.0:2.0, 4),
        y = repeat([10.0, -10.0, 10.0, -10.0], inner = 3)
    )
    dm_u = DataModel(m_unif, df_u; primary_id = :ID, time_col = :t)
    θ_u = NoLimits.get_params(dm_u; scale = :untransformed)
    # log(Φ(u) - Φ(l)) in the tails
    lΦ(l, u) = l > 0 ? lΦ(-u, -l) :
        logcdf(Normal(), u) + log1p(-exp(logcdf(Normal(), l) - logcdf(Normal(), u)))
    exact_u = sum((10.0, -10.0, 10.0, -10.0)) do yi
        r = yi - θ_u.a
        sP = sqrt(3) / θ_u.σ
        -3 / 2 * log(2π * θ_u.σ^2) - log(2) + log(2π) / 2 - log(sP) + lΦ((-1 - r) * sP, (1 - r) * sP)
    end
    v_u, _ = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_u, θ_u)
    @test isapprox(v_u, exact_u; rtol = 1.0e-8)
    # the AcceptedWarmStarts multistart holds a mode it finds on an edge one float inside the
    # support, as the inner solve does (#525)
    inner_u = NoLimits._resolve_inner_options(NoLimits.Laplace().inner, dm_u)
    _, infos_u, cc_u = NoLimits._build_re_batch_infos(dm_u, NamedTuple())
    llc_u = NoLimits.build_ll_cache(dm_u; force_saveat = true)
    ebe_u = NoLimits._init_laplace_eval_cache(length(infos_u), Float64)
    NoLimits._laplace_get_bstar!(
        ebe_u, dm_u, infos_u, θ_u, cc_u, llc_u; optimizer = inner_u.optimizer,
        optim_kwargs = inner_u.kwargs, adtype = inner_u.adtype, grad_tol = inner_u.grad_tol,
        edge = true, serialization = NoLimits.EnsembleSerial()
    )
    m0 = [b[1] for b in ebe_u.bstar_cache.b_star]
    @test all(x -> x == prevfloat(1.0) || x == nextfloat(-1.0), m0)
    foreach(b -> (b[1] = -b[1]), ebe_u.bstar_cache.b_star)   # stale modes on the other edge
    @test NoLimits._laplace_accepted_multistart!(
        ebe_u, dm_u, infos_u, θ_u, cc_u, llc_u, inner_u, AcceptedWarmStarts(; multistart_every = 1)
    )
    @test [b[1] for b in ebe_u.bstar_cache.b_star] == m0
    res_u = fit_model(dm_u, NoLimits.Laplace(; optim_kwargs = (maxiters = 3,)))
    @test NoLimits.get_objective(res_u) <= -exact_u + 1.0e-6
end

# ── Mini-batching over RE batches (#281) ─────────────────────────────────────

# Records the (nbatches, iter, rng) the schedule is called with, so the tests can
# assert it advances exactly once per optimizer iteration.
struct _MBRec
    nb::Vector{Int}
    it::Vector{Int}
    rngs::Vector{Any}
end
function (r::_MBRec)(nbatches::Int, iter::Int, rng)
    push!(r.nb, nbatches)
    push!(r.it, iter)
    push!(r.rngs, rng)
    return [1, 2]
end

struct _MBFixed
    sel::Vector{Int}
end
(f::_MBFixed)(nbatches::Int, iter::Int, rng) = f.sel

struct _MBAlternate end
(::_MBAlternate)(nbatches::Int, iter::Int, rng) = [mod1(iter, nbatches)]

@testset "Laplace/FOCEI/GHQ mini-batching constructors (#281)" begin
    MB = NoLimits.MiniBatch
    for ctor in (NoLimits.Laplace, NoLimits.FOCEI, NoLimits.GHQuadrature, NoLimits.VEM)
        @test !hasmethod(ctor, Tuple{}, (:update_schedule,))
        @test NoLimits._update_schedule(ctor()) === :all
        @test MB(ctor(); schedule = :all).schedule === :all
        @test MB(ctor(); schedule = 2).schedule == 2
        @test MB(ctor(); schedule = _MBFixed([1])).schedule isa _MBFixed
        @test NoLimits._update_schedule(NoLimits._minibatch_method(MB(ctor(); schedule = 2))) == 2
        @test_throws ErrorException MB(ctor(); schedule = 0)
        @test_throws ErrorException MB(ctor(); schedule = "bogus")
        @test_throws ErrorException MB(ctor(); schedule = 1.5)
        # a schedule typed for the default rng is accepted (#426)
        sch_x = (nb::Int, it::Int, rng::Xoshiro) -> [mod1(it, nb)]
        @test MB(ctor(); schedule = sch_x).schedule === sch_x

        @test ctor().optimizer isa OptimizationOptimJL.LBFGS
        @test MB(ctor(); schedule = 2).optimizer isa Optimisers.AbstractRule
        @test MB(ctor(); schedule = 2).optim_kwargs == (; maxiters = 1000)

        @test_logs (:warn, r"stochastic") MB(
            ctor(); schedule = 2, optimizer = OptimizationOptimJL.LBFGS()
        )
        adam = Optimisers.Adam(0.05)
        @test_logs MB(ctor(); schedule = 2, optimizer = adam)
        @test MB(ctor(); schedule = 2, optimizer = adam).optimizer === adam
        @test_logs MB(ctor(); schedule = :all, optimizer = OptimizationOptimJL.LBFGS())
    end
    for ctor in (NoLimits.SAEM, NoLimits.MCEM)
        @test !hasmethod(ctor, Tuple{}, (:update_schedule,))
        @test MB(ctor(); schedule = 2).em_variant === :incremental
        @test MB(ctor(); schedule = 2, em_variant = "scaled").em_variant === :scaled
        @test_throws ErrorException MB(ctor(); schedule = 2, optimizer = Optimisers.Adam())
        @test_throws ErrorException MB(ctor(); schedule = 2, optim_kwargs = (; maxiters = 2))
    end
    @test_throws ErrorException MB(
        NoLimits.SAEM(; louis_draws = 50, mstep_sa_on_params = false); schedule = 2, em_variant = :scaled
    )
    @test NoLimits._minibatch_method(MB(NoLimits.SAEM(; louis_draws = 50); schedule = 3)).saem.update_schedule == 3
    @test NoLimits._minibatch_method(MB(NoLimits.MCEM(); schedule = 3)).update_schedule == 3
    # AcceptedWarmStarts needs the deterministic full-batch objective
    ws = NoLimits.Laplace(; warm_starts = NoLimits.AcceptedWarmStarts())
    @test_throws ErrorException MB(ws; schedule = 2)
    @test MB(ws; schedule = :all) isa MB
end

@testset "Minibatch state machinery (#281)" begin
    sch_x = (nb::Int, it::Int, rng::Xoshiro) -> [mod1(it, nb)]
    @test NoLimits._schedule_batches!(Int[], sch_x, 4, 6, Xoshiro(1)) == [2]
    @test_throws r"rng::AbstractRNG" NoLimits._schedule_batches!(Int[], sch_x, 4, 6, MersenneTwister(1))
    @test NoLimits._minibatch_state(:all, 6, MersenneTwister(1)) === nothing
    @test NoLimits._minibatch_current!(nothing) === nothing
    @test NoLimits._minibatch_active(nothing) === nothing

    st = NoLimits._minibatch_state(2, 6, MersenneTwister(1))
    NoLimits._minibatch_current!(st)
    @test length(st.selected) == 2
    @test allunique(st.selected)
    @test issorted(st.selected)
    @test all(i -> 1 <= i <= 6, st.selected)
    @test st.scale == 3.0
    @test NoLimits._minibatch_active(st) == Set(st.selected)

    # A minibatch larger than the batch count degenerates to all batches, scale 1.
    st_all = NoLimits._minibatch_state(99, 6, MersenneTwister(1))
    NoLimits._minibatch_current!(st_all)
    @test st_all.selected == collect(1:6)
    @test st_all.scale == 1.0
end

@testset "Projected Optimisers rule respects the box (#281)" begin
    x = [0.0, 0.0]
    rule = NoLimits._ProjectedRule(Optimisers.Descent(1.0), [-1.0, -1.0], [0.5, 0.5])
    opt_state = Optimisers.setup(rule, x)
    opt_state, x = Optimisers.update!(opt_state, x, [-10.0, 10.0])
    @test x == [0.5, -1.0]

    # `:all` + a non-Optimisers optimizer is passed through untouched.
    lbfgs = OptimizationOptimJL.LBFGS()
    o, ub_flag = NoLimits._bounded_optimizer(lbfgs, true, [-1.0], [1.0])
    @test o === lbfgs
    @test ub_flag === true
end

@testset "a start moved off an infeasible point stays in the bounds" begin
    kw = (; lb = (; a = 0.5), precondition = false, optim_kwargs = (; maxiters = 2))   # declared a = 0.2
    for m in (NoLimits.Laplace(; kw...), NoLimits.GHQuadrature(; level = 1, kw...))
        res = fit_model(fx_re_dm(), m; theta_0_untransformed = (; a = 1.0e200))
        @test NoLimits.get_params(res; scale = :untransformed).a >= 0.5
    end
end

@testset "Laplace mini-batching (#281)" begin
    dm = fx_re_dm()
    ser = SciMLBase.EnsembleSerial()

    # ── 1. `:all` is bit-identical to the pre-#281 default path ──────────────
    r_def = fit_model(
        dm, NoLimits.Laplace(optim_kwargs = (; maxiters = 5)); serialization = ser
    )
    r_all = fit_model(
        dm, NoLimits.MiniBatch(NoLimits.Laplace(optim_kwargs = (; maxiters = 5)); schedule = :all);
        serialization = ser
    )
    @test NoLimits.get_objective(r_def) == NoLimits.get_objective(r_all)
    @test NoLimits.get_params(r_def; scale = :transformed) ==
        NoLimits.get_params(r_all; scale = :transformed)
    # The minibatch code path with every batch selected (and the same LBFGS) reproduces
    # the unwrapped fit; only the per-iteration cache invalidation differs.
    r_full = @test_logs (:warn, r"stochastic") match_mode = :any fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.Laplace(optim_kwargs = (; maxiters = 5)); schedule = 6,
            optimizer = NoLimits.Laplace().optimizer
        );
        serialization = ser
    )
    @test NoLimits.get_objective(r_full) ≈ NoLimits.get_objective(r_def) rtol = 1.0e-8
    @test NoLimits.get_params(r_full; scale = :transformed) ≈
        NoLimits.get_params(r_def; scale = :transformed) rtol = 1.0e-6

    # ── 2. The schedule advances once per OPTIMIZER iteration ────────────────
    rec = _MBRec(Int[], Int[], Any[])
    rng = MersenneTwister(1)
    res_rec = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.Laplace(); schedule = rec, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 4)
        );
        rng = rng, serialization = ser
    )
    @test rec.it == collect(1:4)
    @test all(==(6), rec.nb)
    @test all(x -> x === rng, rec.rngs)
    @test isfinite(NoLimits.get_objective(res_rec))

    # ── 3. Integer schedule runs and reports a finite full-data objective ────
    res_int = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.Laplace(); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        rng = MersenneTwister(7), serialization = ser
    )
    @test isfinite(NoLimits.get_objective(res_int))

    # ── 4. Reproducible given the same rng ───────────────────────────────────
    res_int2 = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.Laplace(); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        rng = MersenneTwister(7), serialization = ser
    )
    @test NoLimits.get_params(res_int; scale = :transformed) ==
        NoLimits.get_params(res_int2; scale = :transformed)

    # ── 5. Scaling: nbatches / |selected| makes the estimate unbiased ────────
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = build_ll_cache(dm)
    θu = get_θ0_untransformed(dm)
    method = NoLimits.Laplace()
    n_b = length(batch_infos)
    @test n_b == 6

    function mb_obj(sched; cache = nothing)
        st = sched === nothing ? nothing :
            NoLimits._minibatch_current!(
                NoLimits._minibatch_state(sched, n_b, MersenneTwister(3))
            )
        ebe = cache === nothing ?
            _make_laplace_ebe_cache(eltype(θu), n_b) : cache
        return NoLimits._laplace_objective_only(
            dm, batch_infos, θu, const_cache, ll_cache, ebe;
            inner = method.inner, hessian = method.hessian,
            cache_opts = method.cache, multistart = method.multistart,
            rng = MersenneTwister(11), serialization = ser, minibatch = st
        )
    end

    full = mb_obj(nothing)
    singles = [mb_obj(_MBFixed([i])) for i in 1:n_b]
    @test isapprox(sum(singles) / n_b, full; rtol = 1.0e-10)
    @test isapprox(
        mb_obj(_MBFixed([1, 3])), (singles[1] + singles[3]) / 2; rtol = 1.0e-10
    )

    # ── 6. No stale per-batch memo across a schedule advance ─────────────────
    shared = _make_laplace_ebe_cache(eltype(θu), n_b)
    invalidate! = NoLimits._LaplaceMinibatchInvalidate(nothing, shared)
    v1 = mb_obj(_MBFixed([1]); cache = shared)
    invalidate!()
    v2 = mb_obj(_MBFixed([2]); cache = shared)
    @test v1 != v2
    @test isapprox(v1, singles[1]; rtol = 1.0e-10)
    @test isapprox(v2, singles[2]; rtol = 1.0e-10)

    # ── 7. Penalty is added once and is NOT scaled by nbatches/|selected| ────
    pen = (; a = 100.0)
    res_pen = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.Laplace(); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        penalty = pen, rng = MersenneTwister(5), serialization = ser
    )
    θhat = NoLimits.get_params(res_pen; scale = :untransformed)
    data_part = NoLimits._laplace_objective_only(
        dm, batch_infos, θhat, const_cache, ll_cache,
        _make_laplace_ebe_cache(eltype(θhat), n_b);
        inner = method.inner, hessian = method.hessian,
        cache_opts = method.cache, multistart = method.multistart,
        rng = MersenneTwister(11), serialization = ser
    )
    @test isapprox(
        NoLimits.get_objective(res_pen),
        data_part + NoLimits._penalty_value(θhat, pen);
        rtol = 1.0e-8
    )

    # ── 8. Alternating single-batch schedule exercises cache invalidation ────
    res_alt = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.Laplace(); schedule = _MBAlternate(), optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        rng = MersenneTwister(2), serialization = ser
    )
    @test isfinite(NoLimits.get_objective(res_alt))

    # ── 9. Adam under active model bounds uses the projected rule ────────────
    res_proj = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.Laplace(;
                lb = (; a = -10.0, σ = -10.0, ω = -10.0),
                ub = (; a = 0.25, σ = 10.0, ω = 10.0)
            );
            schedule = 2, optimizer = Optimisers.Adam(1.0), optim_kwargs = (; maxiters = 5)
        );
        rng = MersenneTwister(4), serialization = ser
    )
    θt = NoLimits.get_params(res_proj; scale = :transformed)
    @test all(collect(θt) .>= [-10.0, -10.0, -10.0] .- 1.0e-12)
    @test all(collect(θt) .<= [0.25, 10.0, 10.0] .+ 1.0e-12)
    @test isapprox(θt.a, 0.25; atol = 1.0e-8)
end

@testset "FOCEI mini-batching (#281)" begin
    dm = fx_re_dm()
    ser = SciMLBase.EnsembleSerial()

    rec = _MBRec(Int[], Int[], Any[])
    rng = MersenneTwister(1)
    res = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.FOCEI(); schedule = rec, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 4)
        );
        rng = rng, serialization = ser
    )
    @test rec.it == collect(1:4)
    @test all(==(6), rec.nb)
    @test all(x -> x === rng, rec.rngs)
    @test isfinite(NoLimits.get_objective(res))

    mk() = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.FOCEI(); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        rng = MersenneTwister(7), serialization = ser
    )
    @test NoLimits.get_params(mk(); scale = :transformed) ==
        NoLimits.get_params(mk(); scale = :transformed)

    # every batch selected + the same LBFGS reproduces the unwrapped fit
    r_def = fit_model(dm, NoLimits.FOCEI(optim_kwargs = (; maxiters = 5)); serialization = ser)
    r_full = @test_logs (:warn, r"stochastic") match_mode = :any fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.FOCEI(optim_kwargs = (; maxiters = 5)); schedule = 6,
            optimizer = NoLimits.FOCEI().optimizer
        );
        serialization = ser
    )
    @test NoLimits.get_objective(r_full) ≈ NoLimits.get_objective(r_def) rtol = 1.0e-8
    @test NoLimits.get_params(r_full; scale = :transformed) ≈
        NoLimits.get_params(r_def; scale = :transformed) rtol = 1.0e-6
end

# Optimisers rules only call the fused AD objective, so the Float64 "last feasible
# objective" wall used to stay empty and a good fit was reported as infeasible (#281).
@testset "Laplace with an Optimisers rule is not reported infeasible (#281)" begin
    dm = fx_re_dm()
    logs, res = Test.collect_test_logs(min_level = Base.CoreLogging.Warn) do
        fit_model(
            dm,
            NoLimits.Laplace(
                optimizer = Optimisers.Adam(0.05), optim_kwargs = (; maxiters = 3)
            );
            serialization = SciMLBase.EnsembleSerial()
        )
    end
    @test !any(l -> occursin("never became finite", string(l.message)), logs)
    obj = NoLimits.get_objective(res)
    @test isfinite(obj)
    @test obj < 1.0e9
    @test NoLimits.get_summary(res).notes == NamedTuple()

    # Never finite (the residual overflows): Inf is reported, not the wall of the line search.
    df = copy(fx_re_df())
    df.y[1] = 1.0e200
    dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
    for m in (NoLimits.Laplace(), NoLimits.GHQuadrature(level = 1))
        logs, r = Test.collect_test_logs(() -> fit_model(dm, m); min_level = Base.CoreLogging.Warn)
        warned(s) = any(l -> occursin(s, string(l.message)), logs)
        @test warned("never became finite") && !warned("splits into several modes")
        @test NoLimits.get_objective(r) == Inf
        @test NoLimits.get_converged(r) === false
    end

    # Finite only in the solve after the optimizer, which saw a constant and reports success.
    dm = fx_pois_dm()
    n, from, to = Ref(0), Ref(typemax(Int)), Ref(typemax(Int))
    extra(θ) = (n[] += 1; from[] <= n[] <= to[] ? 0.0 : Inf)
    fit(m; kw...) = (n[] = 0; fit_model(dm, m; extra_objective = extra, kw...))
    m = NoLimits.Laplace()
    from[] = 0
    ref = fit(m)
    from[] = typemax(Int)
    @test !NoLimits.get_converged(fit(m))
    from[] = n[]      # its last call: the fit goes on from there
    r = fit(m)
    @test NoLimits.get_converged(r)
    @test NoLimits.get_objective(r) ≈ NoLimits.get_objective(ref) atol = 1.0e-3
    to[] = from[]     # and stops where the objective is infinite again
    logs, r = Test.collect_test_logs(() -> fit(m); min_level = Base.CoreLogging.Warn)
    @test NoLimits.get_converged(r) === false
    @test any(l -> occursin("never became finite", string(l.message)), logs)

    # The second start after a fit that did not converge: here only the first fit is infeasible.
    to[] = from[] = typemax(Int)
    @test !haskey(NoLimits.get_notes(fit(m)), :second_start)     # an option, off by default
    from[] = n[] + 1
    m2 = NoLimits.Laplace(second_start = true)
    r1, r2 = fit(m2), fit(m2)
    note = NoLimits.get_notes(r1).second_start
    @test NoLimits.get_converged(r1) && note.used && note.converged == (false, true)
    @test note.objectives == (Inf, NoLimits.get_objective(r1))
    @test NoLimits.get_objective(r1) ≈ NoLimits.get_objective(ref) atol = 1.0e-3
    t0, t1 = NoLimits.get_θ0_transformed(NoLimits.get_fixed(NoLimits.get_model(dm))), NoLimits.get_transform(NoLimits.get_fixed(NoLimits.get_model(dm)))(note.theta_0)
    @test all(0 .< abs.(t1 .- t0) .<= log(5))
    @test NoLimits.get_fit_kwargs(r1).theta_0_untransformed === nothing     # the start of the user
    # reproducible, also with an own rng
    @test NoLimits.get_params(r1).untransformed == NoLimits.get_params(r2).untransformed
    ra, rb = fit(m2; rng = Xoshiro(3)), fit(m2; rng = Xoshiro(3))
    @test NoLimits.get_notes(ra).second_start.theta_0 == NoLimits.get_notes(rb).second_start.theta_0 != note.theta_0
    # not after a fit that converged, at the iteration limit, or in a start of `Multistart`
    @test !haskey(NoLimits.get_notes(fit_model(dm, m2)), :second_start)
    @test !haskey(NoLimits.get_notes(fit_model(dm, NoLimits.Laplace(second_start = true, optim_kwargs = (; maxiters = 1)))), :second_start)
    @test !haskey(NoLimits.get_notes(fit(m2; _ad_hint = false)), :second_start)
end

# Optimization.jl builds a fused AD `fg!` from the objective whenever the
# `OptimizationFunction` carries no `fg`, silently ignoring the analytic `grad`; the fit
# then partly follows AD through the inner EBE solves and depends on `adtype`. With `fg`
# supplied, `NoAD()` - which cannot produce a gradient at all - must give the identical
# fit, because only the analytic gradient is ever used.
@testset "Laplace uses the analytic gradient (fg)" begin
    ads = (Optimization.AutoForwardDiff(), SciMLBase.NoAD())
    for ctor in (NoLimits.Laplace, NoLimits.FOCEI)
        f1, f2 = map(ads) do ad
            fit_model(
                fx_re_dm(), ctor(adtype = ad, optim_kwargs = (; maxiters = 6));
                serialization = SciMLBase.EnsembleSerial()
            )
        end
        @test NoLimits.get_params(f1; scale = :transformed) ==
            NoLimits.get_params(f2; scale = :transformed)
        @test NoLimits.get_objective(f1) == NoLimits.get_objective(f2)
        # second-order optimizer: the exact Hessian is supplied (no message about finite
        # differences), so NoAD works and the optimum matches the LBFGS one
        fitp(m) = fit_model(fx_re_dm(), m; serialization = SciMLBase.EnsembleSerial(), penalty = (; a = 5.0))
        ref = fitp(ctor())
        opts = (
            OptimizationOptimJL.Newton(), OptimizationOptimJL.NewtonTrustRegion(),
            OptimizationOptimJL.Optim.KrylovTrustRegion(),
        )
        fits = map(opts) do opt
            m = ctor(optimizer = opt, adtype = SciMLBase.NoAD(), ignore_model_bounds = true)
            logs, fn = Test.collect_test_logs(() -> fitp(m))
            @test !any(l -> occursin("exact Hessian", string(l.message)), logs)
            @test NoLimits.get_converged(fn)
            @test NoLimits.get_params(fn; scale = :transformed) ≈
                NoLimits.get_params(ref; scale = :transformed) rtol = 1.0e-6
            fn
        end
        # The Hessian and its products as the optimizer gets them, with the penalty, away from the
        # point of the last gradient.
        sol = NoLimits.get_result(last(fits)).solution
        f, z, v = sol.cache.f, sol.u .+ [0.1, -0.2, 0.15], [1.0, 2.0, -1.0]
        H, Hv = zeros(3, 3), zeros(3)
        f.hess(H, z)
        f.hv(Hv, z, v)
        grad(z) = (G = zeros(3); f.grad(G, z); G)
        @test H ≈ FiniteDifferences.jacobian(FiniteDifferences.central_fdm(5, 1), grad, z)[1] rtol = 1.0e-4
        @test Hv ≈ H * v
        # no exact Hessian without the trace gradient: a message, and finite differences instead
        if ctor === NoLimits.Laplace
            m = ctor(optimizer = first(opts), ignore_model_bounds = true, use_trace_logdet_grad = false)
            fd = @test_logs (:info, r"no exact Hessian for the optimizer") match_mode = :any fitp(m)
            @test NoLimits.get_params(fd; scale = :transformed) ≈
                NoLimits.get_params(ref; scale = :transformed) rtol = 1.0e-6
        end
    end
end

@testset "exact marginal Hessian from the gradient's state (#737)" begin
    # two individuals crossed with three sites: a dense batch of several individuals
    df_x = DataFrame(
        ID = repeat(1:2, inner = 6), SITE = repeat([:A, :B, :C], 4),
        t = repeat(0.0:5.0, 2), y = 1 .+ 0.3 .* sin.(1:12)
    )
    dm_x = DataModel(fx_mg_model(), df_x; primary_id = :ID, time_col = :t)
    df_w = copy(fx_recov_df())
    df_w.w = repeat([1.0, 2.5, 0.0, 0.7], inner = 2)
    dm_w = DataModel(fx_recov_model(), df_w; primary_id = :ID, time_col = :t, weights = :w)
    # A Gaussian next to a Student-t effect, and fixed effects in both priors and on the outcome
    # side: the gradient's derivatives mix the three.
    shared = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.3)
            τ = RealNumber(0.5, scale = :log)
            Ω = RealLiePSDMatrix([1.0 0.0; 0.0 1.0], scale = :lie)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([μ, 0.0], τ * Ω); column = :ID)
            u = RandomEffect(μ + τ * TDist(5); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1] + exp(η[2]) * u + μ * t, τ * exp(η[1] / 4))
        end
    end
    dm_s = DataModel(shared, fx_recov_df(); primary_id = :ID, time_col = :t)
    fixed_A = (; η = (; A = 0.1))
    fixed_all = (; η = (; A = 0.1, B = 0.2, C = 0.3, D = 0.4))
    for (dm, m, idx, constants_re) in (
            (fx_mvn_dm(), NoLimits.Laplace(), 1:4, NamedTuple()),                     # block-arrow batches
            (dm_x, NoLimits.FOCEI(), 1:2, NamedTuple()),
            (dm_w, NoLimits.Laplace(), 1:3, NamedTuple()),                            # covariate in the prior
            (dm_w, NoLimits.Laplace(), 2:2, NamedTuple()),                            # one free parameter
            (dm_w, NoLimits.FOCEI(), 1:3, fixed_A),                                   # a batch without random effects
            (dm_w, NoLimits.FOCEI(; interaction = false), 1:3, fixed_all),
            (fx_re_dm(), NoLimits.FOCEI(; interaction = false), 1:3, NamedTuple()),   # FOCE
            (dm_s, NoLimits.Laplace(), 1:5, NamedTuple()),
            (dm_s, NoLimits.FOCEI(; interaction = false), 1:5, NamedTuple()),
            (fx_npf_dm(), NoLimits.Laplace(), 1:2, NamedTuple()),                     # no Gaussian prior
        )
        x = collect(NoLimits.get_params(dm; scale = :transformed)) .+ 0.1
        # equal eigenvalues and angle 0: Ω's derivative in the angle vanishes, the mixed second ones do not
        dm === dm_s && (x[end] = 0.0)
        hess, ref = _marginal_hess(dm, m, x; idx, constants_re)
        H = hess(SciMLBase.EnsembleSerial())
        @test H ≈ ref() rtol = 1.0e-5
        @test hess(SciMLBase.EnsembleThreads()) == H
    end
    # next to a singular Ω, as in the preconditioning test: the Hessian converges as d²
    # (rounding grows as 1/d²: with 1e-5 the test failed on some processors)
    H1, H2 = map((1.0e-3, 1.0e-4)) do d
        x = [0.3, log(0.5), 0.1, log(d), 0.4]
        _marginal_hess(dm_s, NoLimits.Laplace(), x)[1](SciMLBase.EnsembleSerial())
    end
    @test H2 ≈ H1 rtol = 1.0e-4
    # An ODE solver under a third Dual level, as in FOCEI; the blocks (a, η) and σ have different
    # numbers of inputs to the ODE. Reference: the closed form of the same model.
    off = set_solver_config(
        fx_ode_model(); saveat_mode = :saveat, closed_form = :off, kwargs = (; abstol = 1.0e-9, reltol = 1.0e-9)
    )
    H_cf, H_ode = map((fx_ode_dm(), DataModel(off, fx_ode_df(); primary_id = :ID, time_col = :t))) do dm
        NoLimits._block_hessian([0.3, 0.1, 0.4], Matrix(1.0I, 3, 3), fill(zeros(0, 0), 3), ForwardDiff.Chunk{2}()) do y
            ForwardDiff.derivative(zero(eltype(y))) do e
                NoLimits.loglikelihood(dm, ComponentArray(a = y[1], σ = y[3]), fill(ComponentArray(η = y[2] + e), 2))
            end
        end
    end
    @test H_ode ≈ H_cf rtol = 1.0e-7
    # a failed solve is an error, which leads to finite differences, and not a zero contribution
    df_off = copy(fx_ode_df())
    df_off.ID = [17, 17, 5, 5]
    dm_off = DataModel(off, df_off; primary_id = :ID, time_col = :t)
    _, infos, cc = NoLimits._build_re_batch_infos(dm_off, NamedTuple())
    short = NoLimits.build_ll_cache(dm_off; ode_kwargs = (; maxiters = 1), force_saveat = true)
    θ_off = NoLimits.get_params(dm_off; scale = :untransformed)
    for c in (NoLimits.ExactHessianCurvature(), NoLimits.FisherInformationCurvature(true))
        @test_throws r"individual 17 .* ODE solve failed" NoLimits._hess_outcome_scalar(
            c, dm_off, first(infos), θ_off, [0.1], cc, short, [0.0], ones(1, 1), ones(1, 1)
        )
    end
    _, infos_c, cc_c = NoLimits._build_re_batch_infos(dm_off, (; η = Dict(17 => 0.1, 5 => 0.1)))
    @test_throws r"individual 17 .* ODE solve failed" NoLimits._hess_fixed_scalar(
        dm_off, first(infos_c), θ_off, Float64[], cc_c, short
    )
    # the third-order pass of the Laplace gradient: unknown, not zero
    @test all(isnan, NoLimits._onepass_J_x_inner(dm_off, first(infos), θ_off, [0.1], cc, short, 1:length(θ_off)))
    # without the derivatives it needs: `nothing`, and the callers take finite differences
    no_trace = NoLimits.Laplace(use_trace_logdet_grad = false)
    @test _marginal_hess(fx_re_dm(), no_trace, zeros(3))[1](SciMLBase.EnsembleSerial()) === nothing
end

# Issue #322: the optimizer's last objective evaluation need not be at `sol.u`, so the
# returned EB modes must be refreshed at the fitted θ, not left at a line-search trial.
@testset "returned EB modes are the modes at the fitted θ (#322)" begin
    dm = fx_re_dm()
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NoLimits.build_ll_cache(
        dm; serialization = SciMLBase.EnsembleSerial(), force_saveat = true
    )
    for maxiters in (1, 2, 3, 4)
        method = NoLimits.Laplace(; optim_kwargs = (; maxiters))
        res = fit_model(dm, method; serialization = SciMLBase.EnsembleSerial())
        @test isfinite(NoLimits.get_objective(res))
        θu = NoLimits.get_params(res; scale = :untransformed)
        cache = NoLimits._init_laplace_eval_cache(length(batch_infos), Float64)
        for (bi, b) in enumerate(res.result.eb_modes)
            cache.bstar_cache.b_star[bi] = b
            cache.bstar_cache.has_bstar[bi] = true
        end
        norms = NoLimits._ebe_grad_norms(
            cache, dm, batch_infos, θu, const_cache, ll_cache
        )
        @test maximum(norms) < 1.0e-10
        res2 = fit_model(dm, method; serialization = SciMLBase.EnsembleSerial())
        @test NoLimits.get_params(res2; scale = :transformed) ==
            NoLimits.get_params(res; scale = :transformed)
    end
end

@testset "integral over two shared effects of a site with mixtures (laplace_nest.jl)" begin
    # Slopes that differ between the components: the outermost centers move away with the second effect.
    # 13 persons, 8192 combinations, against the sum over all of them.
    rng = Random.Xoshiro(7)
    for _ in 1:4
        quads = Any[([1, 2], [(0.0, zeros(2), Matrix(1.0I, 2, 2))])]
        for _ in 1:13
            push!(
                quads, (
                    [1, 2], map(1:2) do _
                        v = [1.0, 2.0 + randn(rng)]
                        (randn(rng), 3.0 .* v .* randn(rng), 4.0 .* v .* v')
                    end,
                )
            )
        end
        r = NoLimits._mix_lattice(quads, 2)
        @test r !== nothing
        l = [first(NoLimits._mix_phi(quads, x)) for x in r[1]]
        @test maximum(l) + log(sum(exp, l .- maximum(l))) + r[2] ≈ NoLimits._mix_combinations(quads, quads, 2) rtol = 1.0e-10
    end
    # the cut of negative curvature has right first and second derivatives
    M(t) = [1.0 t; t -1.0]
    d1(f, t) = ForwardDiff.derivative(f, t)
    @test d1(s -> d1(t -> NoLimits._mix_psd(M(t))[1, 1], s), 0.0) ≈ 0.5
    K(t) = [1.0 + t 0.5 t^2; 0.5 -0.3 + t^2 0.2; t^2 0.2 -1.0 + sin(t)]
    psd(A) = (e = eigen(Symmetric(A)); e.vectors * Diagonal(max.(e.values, 0.0)) * e.vectors')
    h = 1.0e-3
    @test NoLimits._mix_psd(K(0.2)) ≈ psd(K(0.2))
    @test d1(t -> NoLimits._mix_psd(K(t)), 0.2) ≈ (psd(K(0.2 + h)) - psd(K(0.2 - h))) / 2h rtol = 1.0e-5
    @test d1(s -> d1(t -> NoLimits._mix_psd(K(t)), s), 0.2) ≈ (psd(K(0.2 + h)) - 2 * psd(K(0.2)) + psd(K(0.2 - h))) / h^2 rtol = 1.0e-4
end

@testset "small Cholesky factorization agrees with LAPACK" begin
    rng = Random.Xoshiro(1)
    for n in (1, 3, 16, 17)      # LAPACK above 16
        X = randn(rng, n, n)
        A = Matrix(Symmetric(X * X' + I))
        b = randn(rng, n)
        C, L = NoLimits._small_cholesky(Symmetric(A)), cholesky(Symmetric(A))
        @test C.info == 0 && C.U ≈ L.U
        @test NoLimits._small_ldiv(C, b) ≈ L \ b
        @test NoLimits._small_ldiv(C, A) ≈ I(n)
        for d in (-1.0, 0.0, NaN, Inf)
            A[n, n] = d
            @test NoLimits._small_cholesky(Symmetric(A)).info == cholesky(Symmetric(A); check = false).info
        end
    end
end

@testset "Laplace gradient on fixed-size arrays (laplace_static.jl)" begin
    for dm in (fx_re_dm(), fx_pois_dm(), fx_recov_dm())
        θ = NoLimits.get_params(dm; scale = :untransformed)
        _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
        cache = build_ll_cache(dm)
        plan = NoLimits._st_plan(dm, infos, θ, cc, cache)
        @test plan isa NoLimits._StPlan
        ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
        b = [0.1]      # not the mode: the first-order term of the gradient counts
        H = ForwardDiff.hessian(x -> NoLimits._laplace_logf_batch(dm, infos[2], θ, x, cc, cache), b)
        NoLimits._laplace_store_mode_hess!(ebe.hess_cache, 2, b, H, NaN, ExactHessianCurvature())
        rs = NoLimits._st_grad_term(plan, dm, infos[2], θ, b, cache, ebe, 2)
        rd = NoLimits._laplace_grad_batch(
            dm, infos[2], θ, b, cc, cache, nothing, 2; hmode = NoLimits.ExactHessianCurvature()
        )
        @test rs.logf ≈ rd.logf && rs.logdet ≈ rd.logdet
        @test collect(rs.grad) ≈ collect(rd.grad)
    end
    # shared effects take the general way
    dm = fx_mg_dm()
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    @test NoLimits._st_plan(dm, infos, NoLimits.get_params(dm; scale = :untransformed), cc, build_ll_cache(dm)) === nothing
end

@testset "second phase of the default outer optimizer (newton_end.jl)" begin
    H, g = [2.0 0.3; 0.3 1.0], [1.0, -2.0]
    p, decrease, pd = NoLimits._trust_region_step(H, g, 100.0)
    @test pd && p ≈ -(H \ g) && decrease ≈ dot(g, H \ g) / 2
    # on the boundary; the others are not convex, with (almost) no gradient along the negative curvature
    N = [-1.0 0.0; 0.0 1.0]
    for (A, g, Δ) in (
            (H, g, 0.5), ([1.0 0.0; 0.0 -0.5], g, 0.5), (N, [1.0e-10, 0.0], 1.0), (N, [0.0, 0.0], 1.0),
            (N, [0.0, 1.0], 1.0), (N, [-1.0e-20, 0.5], 2.0),
        )
        q(x) = dot(g, x) + dot(x, A * x) / 2
        p, decrease, _ = NoLimits._trust_region_step(A, g, Δ)
        @test norm(p) ≈ Δ && decrease ≈ -q(p)
        @test all(a -> q(p) <= q(Δ .* [cos(a), sin(a)]) + 1.0e-8, range(0, 2π; length = 200))
    end
    @test NoLimits._trust_region_step(N, [1.0e-10, 0.0], 1.0)[2] ≈ 0.5
    # negative curvature within the noise of the Hessian is no direction: the log of an SD at 0
    @test NoLimits._trust_region_step([-1.0e-6 0.0; 0.0 1.0], [0.0, 0.5], 1.0)[1] ≈ [0.0, -0.5] atol = 1.0e-5
    # minimum at log.(c), from a start where LBFGS needs more than 5 iterations
    c = [1.0, 20.0, 300.0]
    f(x) = sum(exp.(x) .- c .* x)
    calls = Ref(0)
    prob = OptimizationProblem(OptimizationFunction((x, _) -> f(x), Optimization.AutoForwardDiff()), zeros(3))
    sol = NoLimits._newton_end_solve(
        (cb, u) -> solve(SciMLBase.remake(prob; u0 = u), OptimizationOptimJL.LBFGS(); callback = cb, maxiters = 200),
        (G, x) -> (calls[] += 1; G .= exp.(x) .- c; f(x)), zeros(3), 200
    )
    @test SciMLBase.successful_retcode(sol) && calls[] > 3     # three for the Hessian, then the steps
    @test sol.u ≈ log.(c) atol = 1.0e-2
    @test sol.objective ≈ f(log.(c)) atol = 1.0e-4
    # started next to a saddle at 0 in its first coordinate, it does not end there
    fs(x) = x[1]^4 / 4 - x[1]^2 / 2 + sum(exp.(x[2:3]) .- c[2:3] .* x[2:3])
    gs(x) = [x[1]^3 - x[1]; exp.(x[2:3]) .- c[2:3]]
    u0 = [1.0e-10, 0.0, 0.0]
    probs = OptimizationProblem(OptimizationFunction((x, _) -> fs(x), Optimization.AutoForwardDiff()), u0)
    sol = NoLimits._newton_end_solve(
        (cb, u) -> solve(SciMLBase.remake(probs; u0 = u), OptimizationOptimJL.LBFGS(); callback = cb, maxiters = 200),
        (G, x) -> (G .= gs(x); fs(x)), u0, 200
    )
    @test abs(sol.u[1]) ≈ 1 atol = 1.0e-2
    # nor at (0, 0), where the curvature in the second coordinate turns negative after the start:
    # the first phase is replaced by its end at u0
    fv(x) = x[1]^2 / 2 + (x[1] - 0.5) * x[2]^2 + x[2]^4
    gv(x) = [x[1] + x[2]^2, 2 * (x[1] - 0.5) * x[2] + 4 * x[2]^3]
    u0 = [1.02, 1.0e-6]
    probv = OptimizationProblem(OptimizationFunction((x, _) -> fv(x), Optimization.AutoForwardDiff()), u0)
    sol = NoLimits._newton_end_solve(
        function (cb, u)
            s = solve(SciMLBase.remake(probv; u0 = u), OptimizationOptimJL.LBFGS(); callback = cb, maxiters = 200)
            u == u0 && ((cb.x, cb.g, cb.f, cb.k, cb.switched) = (copy(u), gv(u), fv(u), 5, true))
            return s
        end, (G, x) -> (G .= gv(x); fv(x)), u0, 200
    )
    @test sol.objective ≈ -0.125 atol = 1.0e-6
    # accept! gets the steps that were taken, not the points of the Hessian or rejected steps
    steps = Tuple{Vector{Float64}, Float64}[]
    sol = NoLimits._newton_end_solve(
        (cb, u) -> solve(SciMLBase.remake(prob; u0 = u), OptimizationOptimJL.LBFGS(); callback = cb, maxiters = 200),
        (G, x) -> (G .= exp.(x) .- c; f(x)), zeros(3), 200, 3, (x, v) -> push!(steps, (copy(x), v))
    )
    @test steps[end] == (sol.u, sol.objective)
    @test all(((x, v),) -> v == f(x), steps) && issorted(last.(steps); rev = true)
    # no Hessian: the optimizer alone
    calls[] = 0
    sol = NoLimits._newton_end_solve(
        (cb, u) -> solve(SciMLBase.remake(prob; u0 = u), OptimizationOptimJL.LBFGS(); callback = cb, maxiters = 200),
        (G, x) -> (calls[] += 1; f(x)), zeros(3), 200, 0
    )
    @test calls[] == 0 && sol.u ≈ log.(c)
    # a common factor on the objective (small weights) scales the amounts of gain that count
    w = 1.0e-7
    probw = OptimizationProblem(OptimizationFunction((x, _) -> w * f(x), Optimization.AutoForwardDiff()), zeros(3))
    ends = map((1.0, w)) do scale
        NoLimits._newton_end_solve(
            (cb, u) -> solve(SciMLBase.remake(probw; u0 = u), OptimizationOptimJL.LBFGS(); callback = cb, maxiters = 200),
            (G, x) -> (G .= w .* (exp.(x) .- c); w * f(x)), zeros(3), 200, 3, (x, v) -> nothing, scale
        ).u
    end
    @test ends[2] ≈ log.(c) atol = 1.0e-3
    @test maximum(abs, ends[1] .- log.(c)) > 10 * maximum(abs, ends[2] .- log.(c))
    # a whole fit against the optimizer alone
    res = fit_model(fx_pois_dm(), NoLimits.Laplace())
    ref = fit_model(fx_pois_dm(), NoLimits.Laplace(; optim_kwargs = (; maxiters = 500, reltol = 1.0e-10)))
    @test NoLimits.get_converged(res)
    @test NoLimits.get_objective(res) ≈ NoLimits.get_objective(ref) atol = 1.0e-3
end

struct _PersonCurvature <: AbstractCurvature end

@testset "random effects inside the person: one individual per combination of levels (cells.jl)" begin
    df(sites) = DataFrame(
        ID = repeat(1:3, inner = 2sites), SITE = repeat(1:(3sites), inner = 2), t = repeat(0.0:1.0, 3sites),
        y = 1 .+ 0.4 .* sin.(1.3 .* (1:(6sites))), w = 1.0
    )
    mk(sites = 8; kw...) = DataModel(fx_mg_model(), df(sites); primary_id = :ID, time_col = :t, kw...)
    dm, dmw = mk(), mk(; weights = :w)     # weights take the way per person
    cells(dm, min_effects) = NoLimits._cell_data_model(dm, (min_effects, 10))
    @test length(get_individuals(cells(dm, 7))) == 24
    @test cells(mk(4), 7) === nothing      # five effects per person: slower
    @test cells(dmw, 0) === nothing
    @test cells(fx_re_dm(), 0) === nothing
    # messages name the individuals by the columns of the user
    @test NoLimits.get_primary_id(cells(dm, 7)) === Symbol("ID, SITE")
    @test NoLimits._individual_id(cells(dm, 7), 1) == "(1, 1)"
    @test NoLimits._cell_data_model(dm, ExactHessianCurvature()) isa DataModel
    @test NoLimits._cell_data_model(dm, _PersonCurvature()) === nothing     # may index persons
    for method in (NoLimits.Laplace(), NoLimits.FOCEI())
        r, rw = fit_model(dm, method), fit_model(dmw, method)
        @test NoLimits.get_objective(r) ≈ NoLimits.get_objective(rw) rtol = 1.0e-6
        @test collect(NoLimits.get_params(r; scale = :untransformed)) ≈
            collect(NoLimits.get_params(rw; scale = :untransformed)) rtol = 1.0e-3
        re, rew = NoLimits.get_random_effects(r), NoLimits.get_random_effects(rw)
        @test keys(re) == keys(rew)
        for k in keys(re)
            @test re[k][!, 1] == rew[k][!, 1]
            @test re[k][!, end] ≈ rew[k][!, end] rtol = 1.0e-3
        end
        # standard errors at the same estimate: by person, and from the exact likelihood
        θ̂ = NoLimits.get_params(r; scale = :untransformed)
        V(d; kw...) = NoLimits.get_uq_vcov(
            compute_uq(NoLimits.build_fit_result(d, method, θ̂; objective = 1.0); n_draws = 2, kw...); scale = :transformed
        )
        @test V(dm; vcov = :sandwich) ≈ V(dmw; vcov = :sandwich) rtol = 1.0e-5
        d = df(8)
        S = (d.ID .== d.ID') .+ (d.SITE .== d.SITE')
        exact(x) = -logpdf(MvNormal(fill(x[1], length(d.y)), Symmetric(exp(2 * x[2]) * I + S)), d.y)
        @test V(dm) ≈ inv(ForwardDiff.hessian(exact, [θ̂.a, log(θ̂.σ)])) rtol = 1.0e-6
    end
    # no effect of the person (P), so the combinations are batches of their own: the sandwich sums
    # its scores per person
    person(d) = (d.P = (d.ID .+ 1) .÷ 2; d)
    dp = DataModel(
        fx_mg_model(), person(vcat(df(8), DataFrames.transform(df(8), :ID => (x -> x .+ 3) => :ID, :SITE => (x -> x .+ 24) => :SITE)));
        primary_id = :P, time_col = :t
    )
    curv = ExactHessianCurvature()
    @test NoLimits._cells_or_persons(dp, curv, NamedTuple()) !== dp
    @test NoLimits._cells_or_persons(dp, curv, NamedTuple(), true) === dp
    @test NoLimits._cells_or_persons(dm, curv, NamedTuple(), true) !== dm
    @test NoLimits._cells_or_persons(dmw, curv, NamedTuple()) === dmw
end
