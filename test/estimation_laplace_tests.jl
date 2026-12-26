using Test
using DataFrames
using DataInterpolations
using NoLimits
using JLD2
using OptimizationNLopt
using FiniteDifferences
using LineSearches
using OptimizationBBO
using Optimization
using OptimizationOptimJL
using Distributions
using ComponentArrays
using LinearAlgebra
using Random
using SciMLBase
using OrdinaryDiffEq
using ForwardDiff
import LikelihoodProfiler
import Optimisers
using Statistics

# Consolidated Laplace tests, part 1 of 4 (estimation_laplace2_tests.jl to
# estimation_laplace4_tests.jl; split for CI shard balance, the parts run in different shards).
# Standard structures
# reuse the shared fixtures (fit/model built once); bespoke @Models are kept only
# where a test specifically exercises that structure or an error path.

# Fresh Laplace EBE cache scaffold (shared by the FD-gradient and Hutchinson tests).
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

# Shared Laplace objective-gradient-vs-finite-differences check (generic in the
# model, so it runs against shared archetype DataModels).
function _laplace_grad_matches_fd(dm; rtol, atol)
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = build_ll_cache(dm)
    θ0 = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed)
    ebe_cache = _make_laplace_ebe_cache(eltype(θ0), length(batch_infos))
    inner = NoLimits.LaplaceInnerOptions(
        OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking()),
        (maxiters = 50,), Optimization.AutoForwardDiff(), 1.0e-6
    )
    hessian = NoLimits.LaplaceHessianOptions(1.0e-6, 6, 10.0, false, 0.0, true, false, 0)
    cache_opts = NoLimits.LaplaceCacheOptions(0.0)
    multistart = NoLimits.LaplaceMultistartOptions(0, 0, 1.0e-6, 5, :lhs)
    obj_of = θ_vec -> begin
        θ = ComponentArray(θ_vec, getaxes(θ0))
        o, _, _ = NoLimits._laplace_objective_and_grad(
            dm, batch_infos, θ, const_cache, ll_cache, ebe_cache;
            inner = inner, hessian = hessian, cache_opts = cache_opts,
            multistart = multistart, rng = Random.default_rng()
        )
        o
    end
    grad_of = θ_vec -> begin
        θ = ComponentArray(θ_vec, getaxes(θ0))
        _, g, _ = NoLimits._laplace_objective_and_grad(
            dm, batch_infos, θ, const_cache, ll_cache, ebe_cache;
            inner = inner, hessian = hessian, cache_opts = cache_opts,
            multistart = multistart, rng = Random.default_rng()
        )
        collect(g)
    end
    fd = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), obj_of, collect(θ0))[1]
    return @test isapprox(grad_of(collect(θ0)), fd; rtol = rtol, atol = atol)
end

@testset "Laplace fit (non-ODE) returns EB modes" begin
    res = fx_laplace()
    @test res.result.eb_modes !== nothing
    @test length(res.result.eb_modes) == length(get_batches(fx_re_dm()))

    # #645: the objective at fixed θ, also via fit_model with every fixed effect constant
    m = NoLimits.Laplace(; optim_kwargs = (maxiters = 3,))
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test evaluate_objective(fx_re_dm(), m; theta = θ̂, serialization = _SER) ≈
        NoLimits.get_objective(res) rtol = 1.0e-8
    r0 = fit_model(
        fx_re_dm(), m; constants = (; a = θ̂.a, σ = θ̂.σ, ω = θ̂.ω), serialization = _SER
    )
    @test NoLimits.get_objective(r0) ≈ NoLimits.get_objective(res) rtol = 1.0e-8
    @test ismissing(NoLimits.get_converged(r0)) && NoLimits.get_iterations(r0) == 0
    @test collect(NoLimits.get_params(r0; scale = :untransformed)) == collect(θ̂)
    @test r0.result.eb_modes ≈ res.result.eb_modes rtol = 1.0e-6
    @test isfinite(NoLimits.get_loglikelihood(r0))
    # a NamedTuple theta keeps the declared values of the fixed effects it omits
    @test evaluate_objective(fx_re_dm(), m; theta = (; a = 0.5), serialization = _SER) ≈
        evaluate_objective(
        fx_re_dm(), m; theta = (; a = 0.5, σ = 0.3, ω = 0.4), serialization = _SER
    )
    @test_throws "not `constants`" evaluate_objective(
        fx_re_dm(), m; theta = θ̂, constants = (; a = 0.1)
    )
    @test_throws "Unknown parameter(s) b in theta." evaluate_objective(fx_re_dm(), m; theta = (; b = 1.0))
    @test_throws "missing fixed effect(s) σ, ω" evaluate_objective(fx_re_dm(), m; theta = ComponentArray(a = 1.0))
end

# Issue #311: the post-hoc EBE gradient check must stay silent on a healthy fit.
@testset "Laplace EBE gradient diagnostic is quiet on a healthy fit" begin
    @test_logs min_level = Base.CoreLogging.Warn fit_model(
        fx_re_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 3,));
        serialization = _SER
    )
end

@testset "Laplace fit (ODE) runs" begin
    @test fx_ode_laplace().summary.converged isa Bool
end

@testset "Laplace fit non-normal Poisson outcome" begin
    res = fx_pois_laplace()
    @test res isa FitResult
    @test res.result.eb_modes !== nothing
    @test length(res.result.eb_modes) == length(get_batches(fx_pois_dm()))
end

@testset "Laplace objective gradient matches FD (scalar RE)" begin
    _laplace_grad_matches_fd(fx_re_dm(); rtol = 1.0e-3, atol = 1.0e-3)
end
@testset "Laplace objective gradient matches FD (multivariate + multiple groups)" begin
    _laplace_grad_matches_fd(fx_mvn_dm(); rtol = 2.0e-3, atol = 2.0e-3)
end
@testset "Laplace objective gradient matches FD (ODE)" begin
    _laplace_grad_matches_fd(fx_ode_dm(); rtol = 2.0e-3, atol = 2.0e-3)
end
@testset "Laplace objective gradient matches FD (multiple RE groups)" begin
    _laplace_grad_matches_fd(fx_mg_dm(); rtol = 2.0e-3, atol = 2.0e-3)
end

# The outer gradient the OPTIMIZER receives: on the transformed free-parameter scale, at the
# package defaults, for a given curvature. Distinct from `_laplace_grad_matches_fd` above in
# three ways that each hid a defect:
#   * transformed scale, so a `RealPSDMatrix` is covered (perturbing Ω[1,2] on the natural
#     scale breaks symmetry and the Cholesky fails, so the natural-scale check cannot);
#   * `method.hessian` verbatim, i.e. the default ADAPTIVE jitter rather than a fixed one;
#   * parameterised by curvature, so FOCEI/FOCE's Fisher information is checked too.
function _outer_grad_matches_fd_t(dm, method, hmode; rtol, h = 3.0e-4)
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    layout = NoLimits.free_parameter_layout(fe)
    inner = NoLimits._resolve_inner_options(method.inner, dm)
    ms = NoLimits._resolve_multistart_options(method.multistart, inner)
    _, binfos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = build_ll_cache(dm; force_saveat = true)
    kw = (;
        inner = inner, hessian = method.hessian, cache_opts = method.cache,
        multistart = ms, serialization = SciMLBase.EnsembleSerial(), hmode = hmode,
    )
    fresh() = NoLimits._init_laplace_eval_cache(length(binfos), Float64)
    θu_of = θt -> layout.inv_transform(
        NoLimits._merge_free_into_full(
            layout.θ_const_t_vec, layout.free_idx,
            ComponentArray(collect(θt), layout.axs), layout.axs_full
        )
    )
    obj = θt -> NoLimits._laplace_objective_only(
        dm, binfos, θu_of(θt), const_cache,
        llc, fresh(); rng = Random.Xoshiro(0), kw...
    )

    θt0 = collect(layout.θ0_free_t)
    θt_full = NoLimits._merge_free_into_full(
        layout.θ_const_t_vec, layout.free_idx,
        layout.θ0_free_t, layout.axs_full
    )
    _, g_u, _ = NoLimits._laplace_objective_and_grad(
        dm, binfos, θu_of(θt0), const_cache,
        llc, fresh(); rng = Random.Xoshiro(0), kw...
    )
    g_t = NoLimits.apply_inv_jacobian_T(layout.inv_transform, θt_full, g_u)
    g_free = similar(layout.θ0_free_t)
    for name in layout.free_names
        setproperty!(g_free, name, getproperty(g_t, name))
    end
    fd = map(eachindex(θt0)) do i
        θp = copy(θt0)
        θp[i] += h
        θm = copy(θt0)
        θm[i] -= h
        (obj(θp) - obj(θm)) / (2h)
    end
    @test all(isfinite, collect(g_free))
    return @test isapprox(collect(g_free), fd; rtol = rtol)
end

# ForwardDiff Jacobian of the analytic outer gradient (an outer Dual pass, so the Float64 mode
# b* needs its implicit derivative db*/dθ) vs central differences of the Float64 gradient. With
# h = 1e-4 and the inner mode solved to 1e-10 the FD error is ~1e-6 relative (observed).
struct _GradJacTag end
function _grad_jacobian_matches_fd(method, dm; rtol = 1.0e-4, kw...)
    θ0 = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed) .* 1.05
    ax, x0 = getaxes(θ0), collect(θ0)
    gf(x) = collect(NoLimits.objective_and_gradient(method, dm, ComponentArray(x, ax); kw...)[2])
    # one tag for every call, so the Dual path compiles once per DataModel
    cfg = ForwardDiff.JacobianConfig(gf, x0, ForwardDiff.Chunk(x0), ForwardDiff.Tag(_GradJacTag(), Float64))
    r = ForwardDiff.jacobian!(ForwardDiff.DiffResults.JacobianResult(x0), gf, x0, cfg, Val(false))
    J = ForwardDiff.DiffResults.jacobian(r)
    Jfd = reduce(
        hcat, map(eachindex(x0)) do j
            h = 1.0e-4 * max(1.0, abs(x0[j]))
            e = h .* (eachindex(x0) .== j)
            (gf(x0 .+ e) .- gf(x0 .- e)) ./ (2h)
        end
    )
    @test ForwardDiff.DiffResults.value(r) ≈ gf(x0) rtol = 1.0e-10
    @test J ≈ Jfd rtol = rtol
    return @test norm(J - J') <= 1.0e-10 * norm(J)
end

@testset "outer gradient matches FD at the defaults (nonlinear in η)" begin
    # Nonlinear in η, so the Fisher-information curvature genuinely differs from the exact
    # Hessian (~4-6% here). Every pre-existing gradient check uses a model LINEAR in η with a
    # Gaussian outcome, where the two coincide exactly and a surrogate curvature is right by
    # accident -- which is why FOCEI's db*/dθ term could use the wrong one unnoticed.
    df = DataFrame(
        ID = repeat(1:5, inner = 4), t = repeat(0.0:3.0, 5),
        y = [
            1.35, 1.1, 0.92, 0.81, 1.62, 1.28, 1.05, 0.9,
            1.18, 0.99, 0.85, 0.74, 1.9, 1.47, 1.19, 1.02,
            1.05, 0.88, 0.77, 0.68,
        ]
    )
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            b = RealNumber(0.25, scale = :log)
            σ = RealNumber(0.08, scale = :log)
            Ω = RealPSDMatrix([1.0 0.95; 0.95 1.0], scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(a + η[1]) * exp(-exp(b + η[2]) * t), σ)
        end
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    # a non-PD matrix constant names the parameter, not a raw PosDefException
    @test_throws "constants.Ω must be a symmetric positive definite matrix" fit_model(
        dm, NoLimits.Laplace(); constants = (Ω = [1.0 2.0; 2.0 1.0],)
    )
    _outer_grad_matches_fd_t(dm, NoLimits.Laplace(), NoLimits._ExactHess(); rtol = 2.0e-3)
    _outer_grad_matches_fd_t(
        dm, NoLimits.FOCEI(), NoLimits._FOCEIHess(true); rtol = 2.0e-3
    )
    _outer_grad_matches_fd_t(
        dm, NoLimits.FOCEI(interaction = false),
        NoLimits._FOCEIHess(false); rtol = 2.0e-3
    )
    # ForwardDiff through the analytic gradient (Float64(::Dual) in the one-pass kernel before)
    _grad_jacobian_matches_fd(NoLimits.Laplace(), dm)
    _grad_jacobian_matches_fd(NoLimits.FOCEI(), dm)
    _grad_jacobian_matches_fd(NoLimits.Laplace(), fx_ode_dm())
    # Under the outer pass the modes and the per-batch b-gradient cache stay Float64: an inner
    # optimizer without a gradient residual checks convergence through that cache, and a
    # rescue warm-starts the objective's solve from its stored modes (#538)
    _grad_jacobian_matches_fd(
        NoLimits.Laplace(inner_optimizer = NLopt.LN_NELDERMEAD(), inner_kwargs = (; reltol = 1.0e-12)),
        dm; rtol = 1.0e-3
    )
    _grad_jacobian_matches_fd(
        NoLimits.Laplace(), dm; rescue = NoLimits.EBERescueOptions(true, 4, 2, 1, 1.0e-6, :lhs)
    )
    # a Dual-typed cache (still built by `_compute_bstars` at a Dual θ) returns the Float64
    # gradient, also on a cache hit
    let θ = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed), b = [0.1, -0.2]
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        llc = NoLimits.build_likelihood_cache(dm; force_saveat = true)
        ref = ForwardDiff.gradient(NoLimits._LaplaceLogfBatch(dm, infos[1], θ, cc, llc), b)
        c = NoLimits._init_laplace_eval_cache(length(infos), ForwardDiff.Dual{Nothing, Float64, 1})
        for _ in 1:2   # the second call is a cache hit
            g, _ = NoLimits._laplace_gradb_cached!(c, 1, dm, infos[1], θ, cc, llc, b)
            @test g isa Vector{Float64}
            @test g ≈ ref rtol = 1.0e-12
        end
    end
end

@testset "Laplace batching with constant RE levels" begin
    dm = fx_mg_dm()
    @test length(get_batches(dm)) == 2
    @test all(length.(get_batches(dm)) .== 2)
    laplace_pairing, _, _ = NoLimits._build_re_batch_infos(
        dm, (; η_site = (; A = 0.2))
    )
    @test sort(length.(laplace_pairing.batches)) == [1, 1, 2]
    @test_throws ErrorException NoLimits._build_re_batch_infos(
        dm, (; η_site = (; Z = 1.0))
    )
end

@testset "Laplace batch info with multiple groups and multivariate REs" begin
    dm = fx_mvn_dm()
    pairing, batch_infos, const_cache = NoLimits._build_re_batch_infos(
        dm, NamedTuple()
    )
    @test length(pairing.batches) == 2
    @test all(info -> info.n_b == 6, batch_infos)
    info = batch_infos[1]
    cache = build_ll_cache(dm)
    θ = get_θ0_untransformed(fx_mvn_model().fixed.fixed)
    ll = 0.0
    for i in info.inds
        ll += NoLimits._loglikelihood_individual(
            dm, i, θ,
            NoLimits._build_eta_ind(dm, i, info, zeros(info.n_b), const_cache, θ), cache
        )
    end
    @test isfinite(ll)
end

@testset "Laplace builds local eta vectors for individuals spanning RE levels" begin
    dm = fx_mg_dm()
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    θ = get_θ0_untransformed(fx_mg_model().fixed.fixed)
    info = batch_infos[1]
    b = collect(range(0.1, 0.2; length = info.n_b))
    for i in info.inds
        η_i = NoLimits._build_eta_ind(dm, i, info, b, const_cache, θ)
        @test haskey(η_i, :η_id) && haskey(η_i, :η_site)
    end
end

@testset "Laplace uses level-specific constant covariates in RE priors" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            σ = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age]; constant_on = :SITE)
        end
        @randomEffects begin
            η_site = RandomEffect(Normal(x.Age, 1.0); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η_site, σ)
        end
    end
    df = DataFrame(
        ID = [1, 1, 2, 2], SITE = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0],
        Age = [10.0, 10.0, 20.0, 20.0], y = zeros(4)
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    pairing, batch_infos, _ = NoLimits._build_re_batch_infos(dm, NamedTuple())
    @test length(pairing.batches) == 2
    info = batch_infos[1]
    @test info.n_b == 1
    cache = build_ll_cache(dm)
    θ = get_θ0_untransformed(model.fixed.fixed)
    ll = 0.0
    for i in info.inds
        ll += NoLimits._loglikelihood_individual(
            dm, i, θ, ComponentArray((; η_site = 0.0)), cache
        )
    end
    dists_builder = create_random_effect_distribution(model.random.random)
    model_funs = get_model_funs(model)
    helpers = get_helper_funs(model)
    prior_sum = 0.0
    re_cache = dm.re_group_info.laplace_cache
    re_info = info.re_info[findfirst(==(:η_site), re_cache.re_names)]
    for li in eachindex(re_info.map.levels)
        dist = getproperty(
            dists_builder(
                θ, dm.individuals[re_info.reps[li]].const_cov, model_funs, helpers
            ),
            :η_site
        )
        prior_sum += logpdf(dist, 0.0)
    end
    const_cache = NoLimits._build_constants_cache(dm, NamedTuple())
    @test isapprox(
        NoLimits._laplace_logf_batch(dm, info, θ, zeros(info.n_b), const_cache, cache),
        ll + prior_sum; atol = 1.0e-8, rtol = 1.0e-8
    )
end

# Counts RE-distribution builder runs: `_re_tap` sits in one of two RE expressions.
const _RE_TAP = Ref(0)
_re_tap(x) = (_RE_TAP[] += 1; x)

# `r` sits on SITE: one site per individual here, shared sites in the #408 testset below.
const _RE_TAP_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        μ_m = RealNumber(0.2)
        μ_r = RealNumber(-0.1)
        ω_m = RealNumber(0.3; scale = :log)
        ω_r = RealNumber(0.4; scale = :log)
        σ = RealNumber(0.5; scale = :log)
    end
    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:Age]; constant_on = :ID)
        w = ConstantCovariateVector([:SiteCov]; constant_on = :SITE)
    end
    @randomEffects begin
        m = RandomEffect(Normal(Main._re_tap(μ_m + 0.01 * x.Age), ω_m); column = :ID)
        r = RandomEffect(Normal(μ_r + 0.5 * w.SiteCov, ω_r); column = :SITE)
    end
    @formulas begin
        y ~ Normal(a + m + r * t, σ)
    end
end

@testset "RE distribution builder runs once per individual, not once per RE (#401)" begin
    model = _RE_TAP_MODEL
    df = DataFrame(
        ID = repeat(1:3, inner = 2), SITE = repeat(1:3, inner = 2), SiteCov = zeros(6),
        t = repeat([0.0, 1.0], 3),
        Age = repeat([20.0, 40.0, 60.0], inner = 2), y = [1.0, 1.2, 0.8, 0.9, 1.4, 1.1]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    lc = build_ll_cache(dm)
    θ = get_θ0_untransformed(model.fixed.fixed)
    b = [0.1, -0.2]
    for (k, info) in enumerate(infos)
        age = dm.individuals[only(info.inds)].const_cov.x.Age
        _RE_TAP[] = 0
        lp = NoLimits._re_prior_logf_batch(dm, info, θ, b, cc, lc)
        @test _RE_TAP[] == 1
        @test lp ≈ logpdf(Normal(0.2 + 0.01 * age, 0.3), 0.1) + logpdf(Normal(-0.1, 0.4), -0.2)
        _RE_TAP[] = 0
        lf = NoLimits._laplace_logf_batch_impl(dm, info, θ, b, cc, lc)
        @test _RE_TAP[] == 1
        _RE_TAP[] = 0
        tctx = NoLimits.build_batch_theta_context(dm, info, θ, lc)
        @test _RE_TAP[] == 1
        @test NoLimits._laplace_logf_batch_impl(dm, info, θ, b, cc, lc; tctx = tctx) == lf
        @test isfinite(sum(ForwardDiff.gradient(z -> NoLimits._laplace_logf_batch_impl(dm, info, θ, z, cc, lc), b)))
    end
    _RE_TAP[] = 0
    complete_data_loglikelihood(dm, θ; eta = :mean)
    @test _RE_TAP[] == 3
end

@testset "Laplace with constants_re fixes all REs for one individual" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.4, scale = :log)
        end
        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η_id + η_site, σ)
        end
    end
    df = DataFrame(
        ID = [:id1, :id1, :id2, :id2], SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, 0.0, -0.1]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    constants_re = NamedTuple{(:η_id, :η_site)}(
        (
            NamedTuple{(:id1,)}((0.3,)), NamedTuple{(:A,)}((-0.2,)),
        )
    )
    pairing, batch_infos, _ = NoLimits._build_re_batch_infos(dm, constants_re)
    @test length(pairing.batches) == 2
    @test sort(length.(pairing.batches)) == [1, 1]
    @test sort([info.n_b for info in batch_infos]) == [0, 2]
    res = fit_model(
        dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)), constants_re = constants_re
    )
    @test res.summary.converged isa Bool
    re_dfs = get_laplace_random_effects(
        dm, res; constants_re = constants_re, flatten = true, include_constants = true
    )
    @test hasproperty(re_dfs, :η_id) && hasproperty(re_dfs, :η_site)
    @test length(re_dfs.η_id.ID) == 2 && length(re_dfs.η_site.SITE) == 2
end

# A mask of fixed levels that counts how often it is read.
struct _CountedMask <: AbstractVector{Bool}
    mask::BitVector
    reads::Base.RefValue{Int}
end
Base.size(m::_CountedMask) = size(m.mask)
Base.getindex(m::_CountedMask, id::Int) = (m.reads[] += 1; m.mask[id])

@testset "Laplace: a fixed level shared by batches is conditioned on" begin
    # Site A is fixed through constants_re and shared by 4 subjects with free subject REs,
    # so it sits in 4 batches; site B is free (one batch). The model is linear Gaussian, so
    # Laplace is exact: at the start the objective is the exact marginal −log p(y | θ, b_A).
    # The prior of the fixed level is not added (#480: it is unbounded as ω_s -> 0).
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.5, scale = :log)
            ω_id = RealNumber(0.7, scale = :log)
            ω_s = RealNumber(0.9, scale = :log)
        end
        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, ω_id); column = :ID)
            η_site = RandomEffect(Normal(0.0, ω_s); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η_id + η_site, σ)
        end
    end
    ids = repeat(1:6, inner = 3)
    df = DataFrame(
        ID = ids, SITE = [i <= 4 ? :A : :B for i in ids], t = repeat([0.0, 1.0, 2.0], 6),
        y = 0.3 .+ 0.4 .* (ids .<= 4) .+ 0.5 .* randn(Xoshiro(7), 18)
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    bA = 0.4
    cre = (; η_site = Dict(:A => bA))
    _, infos, cc = NoLimits.build_re_batch_infos(dm, cre)
    @test length(infos) == 5
    @test count(info -> any(<=(4), NoLimits.get_inds(info)), infos) == 4
    function exact_nll(θ)
        ll = 0.0
        for i in 1:4
            V = θ.σ^2 * I + θ.ω_id^2 * ones(3, 3)
            ll += logpdf(MvNormal(fill(θ.a + bA, 3), V), df.y[df.ID .== i])
        end
        J = ones(3, 3)
        V = θ.σ^2 * I(6) + θ.ω_id^2 * [J zeros(3, 3); zeros(3, 3) J] + θ.ω_s^2 * ones(6, 6)
        ll += logpdf(MvNormal(fill(θ.a, 6), Matrix(V)), df.y[df.ID .> 4])
        return -ll
    end
    frozen = (; optimizer = Optimisers.Adam(0.0), optim_kwargs = (; maxiters = 1))
    for m in (NoLimits.Laplace(; frozen...), NoLimits.FOCEI(; frozen...), NoLimits.GHQuadrature(; frozen...))
        r = fit_model(dm, m; constants_re = cre)
        @test get_objective(r) ≈ exact_nll(get_params(r; scale = :untransformed)) rtol = 1.0e-8
    end
    # the RE prior summed over batches (SAEM/MCEM Q2, dev API) has no fixed-level term
    θ = ComponentArray(a = 0.3, σ = 0.5, ω_id = 0.7, ω_s = 0.9)
    lp = sum(
        NoLimits.re_logprior(dm, info, θ, zeros(NoLimits.get_n_b(info)); const_cache = cc)
            for info in infos
    )
    @test lp ≈ 6 * logpdf(Normal(0.0, 0.7), 0.0) + logpdf(Normal(0.0, 0.9), 0.0) rtol = 1.0e-12
    # a batch of one individual reads the mask at its own levels only: site A here, no ID is fixed
    reads = Ref(0)
    counted = NoLimits.REConstantsCache(_CountedMask.(cc.is_const, Ref(reads)), cc.scalar_vals, cc.vector_vals, cc.owner)
    info = infos[findfirst(info -> NoLimits.get_inds(info) == [1], infos)]
    @test NoLimits._const_re_prior_logf(dm, info, θ, counted, NoLimits.build_ll_cache(dm)) == 0
    @test reads[] == 1
end

@testset "Laplace fit single-thread vs multithread (if available)" begin
    Threads.nthreads() < 2 && return
    dm = fx_re_dm()
    method = NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))
    rs = fit_model(dm, method; serialization = EnsembleSerial(), rng = MersenneTwister(123))
    rt = fit_model(
        dm, method; serialization = EnsembleThreads(), rng = MersenneTwister(123)
    )
    @test rs.summary.objective == rt.summary.objective
    @test collect(NoLimits.get_params(rs, scale = :untransformed)) ==
        collect(NoLimits.get_params(rt, scale = :untransformed))
end

# Known correlation between the levels: a linear normal model has a closed-form marginal.
@testset "re_correlation: closed form and refusals" begin
    df = fx_re_df()
    K0 = [0.6^abs(i - j) for i in 1:7, j in 1:7]
    levels = [3, 1, 7, 2, 5, 6, 4]          # own order, and level 7 has no data
    build(spec) = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t, re_correlation = spec)
    dm = build((; η = (levels, K0)))
    pos = indexin(df.ID, levels)
    function closed(x)
        e = df.y .- x[1]
        C = cholesky(Symmetric(x[3]^2 .* K0[pos, pos] + x[2]^2 * I))
        return (length(e) * log(2π) + logdet(C) + dot(e, C \ e)) / 2
    end
    θ = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed)
    for method in (NoLimits.Laplace(), NoLimits.FOCEI())
        v, g = NoLimits.objective_and_gradient(method, dm, θ)
        @test v ≈ -closed(collect(θ)) rtol = 1.0e-8
        @test collect(g) ≈ -ForwardDiff.gradient(closed, collect(θ)) rtol = 1.0e-6
    end
    @test_throws "does not support `re_correlation`" fit_model(dm, NoLimits.SAEM())
    @test_throws "does not support `re_correlation`" simulate_data(dm)
    @test_throws "not positive definite" build((; η = (levels, ones(7, 7))))
    @test_throws "occur in the data but not in" build((; η = (levels[2:end], K0[2:end, 2:end])))
end

# Given the classes a linear normal model is exact, so the marginal is a sum over them.
@testset "LatentClass: the sum over the classes" begin
    model = @Model begin
        @fixedEffects begin
            p = RealNumber(0.3; scale = :logit)
            d = RealNumber(1.5)
            σ = RealNumber(0.3; scale = :log)
            ω = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            cl = RandomEffect(LatentClass([1 - p, p]); column = :ID)
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal((cl < 1.5 ? 0.0 : d) + η, σ)
        end
    end
    df = fx_re_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed)
    exact(v; data = df) = sum(groupby(data, :ID)) do g
        n = nrow(g)
        V = Symmetric(v[3]^2 * I + fill(v[4]^2, n, n))
        log((1 - v[1]) * pdf(MvNormal(zeros(n), V), g.y) + v[1] * pdf(MvNormal(fill(v[2], n), V), g.y))
    end
    for method in (NoLimits.Laplace(), NoLimits.FOCEI())
        v, g = NoLimits.objective_and_gradient(method, dm, θ)
        @test v ≈ exact(collect(θ)) rtol = 1.0e-3
        @test collect(g) ≈ ForwardDiff.gradient(exact, collect(θ)) rtol = 1.0e-2
    end
    # One search for the mode starts in class 1 and stays there. Every component is searched, for the
    # modes that are returned and for the draws of the marginal log-likelihood. Class 2 is a little
    # more likely for the individuals with an even ID.
    df2 = transform(df, [:ID, :t, :y] => ByRow((i, t, y) -> iseven(i) ? 0.82 + 0.03 * t : y) => :y)
    dm2 = DataModel(model, df2; primary_id = :ID, time_col = :t)
    θ1, θ2 = copy(θ), copy(θ)
    θ1.p = θ2.p = 0.45
    θ2.σ = 0.01
    ys(i) = df2.y[df2.ID .== i]
    # highest joint density of a class, up to a constant
    top(θ, i, k) = log(k == 1 ? 1 - θ.p : θ.p) - (mean(ys(i)) - (k - 1) * θ.d)^2 / (2 * (θ.ω^2 + θ.σ^2 / 3))
    likely(θ) = [argmax([top(θ, i, k) for k in 1:2]) for i in 1:6]
    @test likely(θ1) == likely(θ2) == [1, 2, 1, 2, 1, 2]
    for t in (θ1, θ2)
        modes, infos = NoLimits._compute_bstars(dm2, t, NamedTuple(), build_ll_cache(dm2), NoLimits._default_ebe_options(), Random.Xoshiro(1))
        ids = [only(NoLimits.get_inds(info)) for info in infos]
        @test [b[1] for b in modes] ≈ likely(t)[ids] atol = 1.0e-6
        c = NoLimits._marginal_is(dm2, t; n = 1024)
        @test all(b -> length(b.parts) == 2, c.batches)
        S = Symmetric(t.σ^2 * I + fill(t.ω^2, 3, 3))
        ex = [log((1 - t.p) * pdf(MvNormal(zeros(3), S), ys(i)) + t.p * pdf(MvNormal(fill(t.d, 3), S), ys(i))) for i in ids]
        @test all(k -> abs(c.batches[k].val - ex[k]) < 5 * c.batches[k].se < 0.5, 1:6)
    end
    for method in (NoLimits.GHQuadrature(; level = 1, optim_kwargs = (; maxiters = 1)), NoLimits.Laplace(; optim_kwargs = (; maxiters = 1)))
        res = fit_model(dm2, method; theta_0_untransformed = θ1, serialization = _SER)
        @test round.(Int, get_random_effects(res).cl[!, end]) == likely(NoLimits.get_params(res; scale = :untransformed))
        # the mean of the class numbers is no class
        @test_throws "re_mode = :marginal" NoLimits.predict(res, df2)
        @test_throws "re_mode = :marginal" NoLimits.predict(res, transform(df2, :ID => ByRow(i -> i + 10) => :ID); re_mode = :ebe)
        @test maximum(abs, NoLimits.predict(res, df2; re_mode = :ebe).prediction .- df2.y) < 0.5
        @test all(isfinite, NoLimits.predict(res, df2; re_mode = :marginal).prediction)
    end
    @test_throws "eta = :ebe" NoLimits.complete_data_loglikelihood(dm2, θ; eta = :mean)
    @test_throws "Pooled needs one population value" fit_model(dm2, NoLimits.Pooled())
    @test_throws "unseen_re_mode = :montecarlo" fit_cv(cross_validate(dm2, 2; kind = :id), NoLimits.Laplace(; optim_kwargs = (; maxiters = 1)))
    cv = fit_cv(cross_validate(dm2, 2; kind = :id), NoLimits.Laplace(; optim_kwargs = (; maxiters = 1)); unseen_re_mode = :montecarlo)
    @test all(isfinite, get_obs_scores(cv).loglikelihood)

    # The class as an index: proposals of the samplers and quadrature nodes outside 1:K count as zero
    # likelihood instead of stopping with a BoundsError.
    model_i = @Model model begin
        @formulas begin
            y ~ Normal([0.0, d][round(Int, cl)] + η, σ)
        end
    end
    dm_i = DataModel(model_i, df2; primary_id = :ID, time_col = :t)
    _, infos_i, cc_i = NoLimits._build_re_batch_infos(dm_i, NamedTuple())
    cache_i = build_ll_cache(dm_i)
    S1 = Symmetric(θ1.σ^2 * I + fill(θ1.ω^2, 3, 3))
    y2 = ys(only(NoLimits.get_inds(infos_i[2])))
    w = [1 - θ1.p, θ1.p] .* [pdf(MvNormal(fill(m, 3), S1), y2) for m in (0.0, θ1.d)]
    for sampler in (SaemixMH(), AdaptiveNoLimitsMH())
        s, _, _ = NoLimits._mcem_sample_batch(
            dm_i, infos_i[2], θ1, cc_i, cache_i, sampler, (n_samples = 10_000,), Random.Xoshiro(1), [:cl, :η], true, nothing
        )
        @test all(in(1:2), round.(Int, s[1, :]))
        # only kernel 1 of SaemixMH moves both effects at once and changes the class
        sampler isa SaemixMH && @test mean(>(1.5), s[1, :]) ≈ w[2] / sum(w) atol = 0.05
    end
    lli(cl) = NoLimits._loglikelihood_individual(dm_i, 1, θ1, ComponentArray(; cl, η = 0.1), cache_i)
    @test lli(0.4) == lli(2.6) == -Inf
    @test isfinite(lli(2.4))
    # an index error with the class inside 1:K is an error of the model
    @test !NoLimits._class_outside(dm_i, 1, θ1, ComponentArray(; cl = 2.4, η = 0.1), cache_i)
    # the outer nodes of 12 points lie more than 5 standard deviations (half a class) from the class
    @test NoLimits.ghq_marginal(dm_i, θ1; level = 12) ≈ exact(collect(θ1); data = df2) rtol = 1.0e-4

    _, infos, _ = NoLimits._build_re_batch_infos(dm, NamedTuple())
    cache = build_ll_cache(dm)
    @test_logs (:warn, r"LatentClass") NoLimits._vem_warn_classes(dm, infos, θ, cache, "VEM")
    dm_n = fx_re_dm()
    _, infos_n, _ = NoLimits._build_re_batch_infos(dm_n, NamedTuple())
    θ_n = get_θ0_untransformed(NoLimits.get_model(dm_n).fixed.fixed)
    @test_logs NoLimits._vem_warn_classes(dm_n, infos_n, θ_n, build_ll_cache(dm_n), "VEM")
end

# #408: nested REs (ID + SITE) make each site a block-arrow batch; its structured path
# (per-individual sub-batches, Schur complement on the shared block) must reproduce the
# dense path.
@testset "block-arrow batches match the dense path (#408)" begin
    curvatures = (
        NoLimits.ExactHessianCurvature(), NoLimits.FisherInformationCurvature(true),
        NoLimits.FisherInformationCurvature(false),
    )
    cases = (
        (fx_mg_dm(), NamedTuple()),
        (fx_mvn_dm(), NamedTuple()),             # MvNormal REs, RE-only fixed effect μ
        (fx_mg_dm(), (; η_id = Dict(1 => 0.1))),  # fixed level: individual 1 has no own block
    )
    for (dm, cre) in cases
        _, infos, cc = NoLimits._build_re_batch_infos(dm, cre)
        θ = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed)
        cache = build_ll_cache(dm)
        n_struct = 0
        for (bi, info) in enumerate(infos)
            length(NoLimits.get_inds(info)) >= 2 || continue
            st = NoLimits._ba_structure(dm, info, cc)
            @test st !== nothing
            n_struct += 1
            b0 = collect(range(-0.2, 0.3; length = NoLimits.get_n_b(info)))
            ctxs = Any[nothing for _ in st.subs]
            @test NoLimits._ba_logf(st, dm, θ, b0, cc, cache, nothing, ctxs) ≈
                NoLimits._laplace_logf_batch(dm, info, θ, b0, cc, cache) rtol = 1.0e-12
            for curv in curvatures
                newton = NewtonInner(; curvature = curv, x_abstol = 1.0e-10)
                sol = NoLimits._ba_newton_solve(st, dm, θ, cc, cache, nothing, b0, newton)
                ref = NoLimits._newton_inner_solve(
                    dm, info, θ, cc, cache, NoLimits._init_laplace_ad_cache(length(infos)),
                    bi, b0, newton
                )
                @test sol.converged && ref.converged
                @test sol.u ≈ ref.u atol = 1.0e-8
                b = ref.u
                rs = NoLimits._ba_grad_batch(st, dm, θ, b, cc, cache, nothing, bi; hmode = curv)
                rd = NoLimits._laplace_grad_batch(dm, info, θ, b, cc, cache, nothing, bi; hmode = curv)
                @test rs.logf ≈ rd.logf rtol = 1.0e-12
                @test rs.logdet ≈ rd.logdet rtol = 1.0e-10
                @test collect(rs.grad) ≈ collect(rd.grad) rtol = 1.0e-9 atol = 1.0e-12
                ro = NoLimits._ba_objective_batch(st, dm, θ, b, cc, cache, nothing, curv)
                @test ro.logf ≈ rd.logf rtol = 1.0e-12
                @test ro.logdet ≈ rd.logdet rtol = 1.0e-10
            end
        end
        @test n_struct >= 1
    end

    # Schur-complement factor against the dense Cholesky of the assembled matrix
    dm = fx_mvn_dm()
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    st = NoLimits._ba_structure(dm, infos[1], cc)
    nb = NoLimits.get_n_b(infos[1])
    rng = MersenneTwister(1)
    Hs = map(st.maps) do m
        R = randn(rng, length(m), length(m))
        -(R * R' + I)
    end
    A = zeros(nb, nb)
    for (H, m) in zip(Hs, st.maps)
        A[m, m] .-= H
    end
    F = NoLimits._ba_factor(st, Hs)
    @test F.logdet ≈ logdet(A) rtol = 1.0e-12
    R = randn(rng, nb, 3)
    @test NoLimits._ba_solve(st, F, R) ≈ A \ R rtol = 1.0e-10
    @test NoLimits._ba_solve(st, F, R[:, 1]) ≈ A \ R[:, 1] rtol = 1.0e-10
    Ainv, Sinv = inv(A), inv(F.S)
    for k in eachindex(st.maps)
        @test NoLimits._ba_inverse_block(st, F, Sinv, k) ≈ Ainv[st.maps[k], st.maps[k]] rtol = 1.0e-10
    end
    @test NoLimits._ba_factor(st, [-H for H in Hs]) === nothing
    Hz = [zeros(length(m), length(m)) for m in st.maps]
    @test NoLimits._ba_factor(st, Hz) === nothing
    @test NoLimits._ba_factor_jittered(st, Hz) !== nothing

    # the parent's RE distributions are built once per θ and shared by the sub-batches:
    # n builder runs for an n-individual batch, not one more per sub-batch for the shared
    # level (2n - 1)
    df = DataFrame(
        ID = repeat(1:6, inner = 2), SITE = repeat(1:2, inner = 6),
        SiteCov = repeat([1.0, -2.0], inner = 6), t = repeat([0.0, 1.0], 6),
        Age = repeat(20.0:10.0:70.0, inner = 2),
        y = [1.0, 1.2, 0.8, 0.9, 1.4, 1.1, 0.7, 1.0, 1.3, 1.2, 0.9, 1.1]
    )
    dm = DataModel(_RE_TAP_MODEL, df; primary_id = :ID, time_col = :t)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    θ = get_θ0_untransformed(_RE_TAP_MODEL.fixed.fixed)
    cache = build_ll_cache(dm)
    # FOCEI's prior-Hessian attach and FOCE's prior mean read the same distributions
    @test length(infos) == 2
    for info in infos, curv in curvatures
        st = NoLimits._ba_structure(dm, info, cc)
        @test length(st.subs) == 3
        b = collect(range(-0.2, 0.3; length = NoLimits.get_n_b(info)))
        _RE_TAP[] = 0
        ctxs = NoLimits._ba_theta_ctxs(st, curv, dm, θ, cc, cache, nothing, b)
        @test _RE_TAP[] == 3
        for k in eachindex(st.subs)
            @test ctxs[k].dists == NoLimits.build_batch_theta_context(dm, st.subs[k], θ, cache).dists
        end
        _RE_TAP[] = 0
        lf = NoLimits._ba_logf(st, dm, θ, b, cc, cache, nothing, ctxs)
        @test _RE_TAP[] == 0
        @test lf == NoLimits._ba_logf(st, dm, θ, b, cc, cache, nothing, Any[nothing for _ in st.subs])
        _RE_TAP[] = 0
        ro = NoLimits._ba_objective_batch(st, dm, θ, b, cc, cache, nothing, curv)
        @test _RE_TAP[] == 3
        @test ro.logf == lf
        # an inner solve given the parent's context builds nothing
        pctx = NoLimits.build_batch_theta_context(dm, info, θ, cache)
        _RE_TAP[] = 0
        NoLimits._ba_theta_ctxs(st, curv, dm, θ, cc, cache, nothing, b; pctx = pctx)
        @test _RE_TAP[] == 0
        # gradient: n for the parent context, then per individual one run in the one-pass
        # Jacobian and one in the prior's θ pass. The FOCE curvature takes ∂ log f/∂θ of this
        # log-joint from a separate θ gradient (n more) but differentiates all of θ in the
        # one-pass Jacobian (its curvature depends on the prior mean, #423), so it has no
        # prior θ pass; its shared prior mean comes from the representative's run
        _RE_TAP[] = 0
        NoLimits._ba_grad_batch(st, dm, θ, b, cc, cache, nothing, 1; hmode = curv)
        @test _RE_TAP[] == 9
    end
    # FOCE reuses a shared level's dual prior mean across sub-batches, per (RE, level): one
    # cache over both sites, whose means differ through the SITE covariate, reproduces the
    # per-sub-batch rebuild bit for bit and saves the n - 1 rebuilds per site
    foce = NoLimits.FisherInformationCurvature(false)
    sm = NoLimits._SharedMeans()
    c0 = c1 = 0
    for info in infos
        st = NoLimits._ba_structure(dm, info, cc)
        b = collect(range(-0.2, 0.3; length = NoLimits.get_n_b(info)))
        for (k, sub) in enumerate(st.subs)
            bk = b[st.maps[k]]
            _RE_TAP[] = 0
            d0 = NoLimits._onepass_logdet_derivatives(foce, dm, sub, θ, bk, cc, cache, nothing)
            c0 += _RE_TAP[]
            _RE_TAP[] = 0
            d1 = NoLimits._onepass_logdet_derivatives(
                foce, dm, sub, θ, bk, cc, cache, nothing; shared_means = sm
            )
            c1 += _RE_TAP[]
            @test all(f -> isequal(getfield(d0, f), getfield(d1, f)), fieldnames(typeof(d0)))
        end
    end
    @test c0 - c1 == 4
    site_means = [ForwardDiff.value(v[2]) for (key, v) in sm.d if key[1] == 2]
    @test length(site_means) == 2 && site_means[1] != site_means[2]

    # objective and gradient through the drivers, structured vs forced dense
    function obj_grad(dm, hmode, dense)
        _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
        θ = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed) .* 1.1
        ebe = _make_laplace_ebe_cache(Float64, length(infos))
        dense && (ebe.structures = (infos, Union{Nothing, NoLimits._BAStructure}[nothing for _ in infos]))
        inner = NoLimits.LaplaceInnerOptions(
            NewtonInner(; curvature = hmode, x_abstol = 1.0e-10), NamedTuple(),
            Optimization.AutoForwardDiff(), 1.0e-8
        )
        kw = (;
            inner = inner,
            hessian = NoLimits.LaplaceHessianOptions(1.0e-6, 6, 10.0, true, 1.0e-6, true, false, 8),
            cache_opts = NoLimits.LaplaceCacheOptions(0.0),
            multistart = NoLimits.LaplaceMultistartOptions(0, 0, 1.0e-8, 1, :lhs),
            rng = MersenneTwister(1), serialization = EnsembleSerial(), hmode = hmode,
        )
        o, g, _ = NoLimits._laplace_objective_and_grad(dm, infos, θ, cc, build_ll_cache(dm), ebe; kw...)
        oo = NoLimits._laplace_objective_only(dm, infos, θ, cc, build_ll_cache(dm), ebe; kw...)
        return o, collect(g), oo
    end
    for dm in (fx_mg_dm(), fx_mvn_dm()), hmode in curvatures[1:2]
        os, gs, oos = obj_grad(dm, hmode, false)
        od, gd, ood = obj_grad(dm, hmode, true)
        @test os ≈ od rtol = 1.0e-10
        @test gs ≈ gd rtol = 1.0e-8 atol = 1.0e-10
        @test oos ≈ ood rtol = 1.0e-10
        @test oos ≈ os rtol = 1.0e-10
    end

    # #446: inner solves other than the line-search Newton run on the block-arrow objective,
    # gradient and Hessian: the dense solve's mode, bitwise equal with and without a pool
    dm = fx_mg_dm()
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    θ = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed)
    pool = [build_ll_cache(dm) for _ in 1:Threads.maxthreadid()]
    bt = LineSearches.BackTracking(maxstep = 1.0)
    optimizers = (
        OptimizationOptimJL.LBFGS(linesearch = bt), OptimizationOptimJL.Newton(),
        NewtonInner(; globalization = :trust_region, x_abstol = 1.0e-10),
        NewtonInner(; max_dim = 0),   # always the LBFGS fallback
    )
    for (bi, info) in enumerate(infos)
        st = NoLimits._ba_structure(dm, info, cc)
        st === nothing && continue
        b0 = collect(range(-0.2, 0.3; length = NoLimits.get_n_b(info)))
        for opt in optimizers
            solve_of(s, p) = NoLimits._laplace_solve_batch!(
                dm, info, θ, cc, pool[1], NoLimits._init_laplace_ad_cache(length(infos)), bi, b0;
                optimizer = opt, structure = s, pool = p
            )
            rd, rs, rp = solve_of(nothing, nothing), solve_of(st, nothing), solve_of(st, pool)
            @test rs.u ≈ rd.u atol = 1.0e-5
            @test rp.u == rs.u
        end
    end

    # #448: the AcceptedWarmStarts multistart solves block-arrow batches per individual too,
    # bitwise equal with and without batch_threading, and lands on the regular EBE mode
    inner = NoLimits._resolve_inner_options(NoLimits.Laplace().inner, dm)
    llc = build_ll_cache(dm)
    function aws_modes(bt)
        c = NoLimits._init_laplace_eval_cache(length(infos), Float64)
        c.batch_threading = bt
        for (bi, info) in enumerate(infos)
            c.bstar_cache.b_star[bi] = zeros(NoLimits.get_n_b(info))
        end
        NoLimits._laplace_accepted_multistart!(
            c, dm, infos, θ, cc, llc, inner, NoLimits.AcceptedWarmStarts(); from_default = true
        )
        @test c.structures !== nothing && any(!isnothing, c.structures[2])
        return deepcopy(c.bstar_cache.b_star)
    end
    m0 = aws_modes(false)
    @test aws_modes(true) == m0
    creg = NoLimits._init_laplace_eval_cache(length(infos), Float64)
    reg = NoLimits._laplace_get_bstar!(
        creg, dm, infos, θ, cc, llc; optimizer = inner.optimizer, adtype = inner.adtype
    )
    for bi in eachindex(infos)
        @test m0[bi] ≈ reg[bi] atol = 1.0e-6
    end

    # #450: LaplaceMultistartOptions screens its starts per individual on block-arrow batches,
    # bitwise equal with and without batch_threading; grad_tol = 0 makes the cold-start
    # multistart fire
    ms = NoLimits.LaplaceMultistartOptions(6, 2, 0.0, 1, :lhs)
    function ms_modes(bt)
        c = NoLimits._init_laplace_eval_cache(length(infos), Float64)
        c.batch_threading = bt
        b = deepcopy(
            NoLimits._laplace_get_bstar!(
                c, dm, infos, θ, cc, llc; optimizer = inner.optimizer, adtype = inner.adtype,
                multistart = ms, rng = MersenneTwister(3)
            )
        )
        @test c.structures !== nothing && any(!isnothing, c.structures[2])
        bi = findfirst(!isnothing, c.structures[2])
        c.bstar_cache.has_bstar[bi] = false
        stats = NoLimits._laplace_compute_bstar_batch!(
            c, bi, dm, infos[bi], θ, cc, llc; optimizer = inner.optimizer,
            adtype = inner.adtype, multistart = ms, rng = MersenneTwister(3)
        )
        @test stats !== nothing && stats.ran
        return b
    end
    ms0 = ms_modes(false)
    @test ms_modes(true) == ms0
    for bi in eachindex(infos)
        @test ms0[bi] ≈ reg[bi] atol = 1.0e-6
    end

    # Compact tags (_nl_tag, Val(false)) against ForwardDiff's default tags and finite
    # differences, at every nesting the Laplace/FOCEI paths use (#408)
    @testset "compact ForwardDiff tags in nested passes (#408)" begin
        # tag order by containment, not by creation count: a package image can cache counts
        # that put the inner tag first (Float16: a value type no other test creates)
        TO = ForwardDiff.Tag{NoLimits._TagOnePassX, Float16}
        TI = ForwardDiff.Tag{NoLimits._TagOnePassFb, ForwardDiff.Dual{TO, Float16, 2}}
        TF = ForwardDiff.Tag{:foreign_inner, ForwardDiff.Dual{TI, ForwardDiff.Dual{TO, Float16, 2}, 1}}
        ForwardDiff.tagcount(TF)
        ForwardDiff.tagcount(TI)
        @test ForwardDiff.tagcount(TI) < ForwardDiff.tagcount(TO)
        @test ForwardDiff.:≺(TO, TI) && !ForwardDiff.:≺(TI, TO)
        @test ForwardDiff.:≺(TI, TF) && !ForwardDiff.:≺(TF, TI) && ForwardDiff.:≺(TO, TF)
        xo = ForwardDiff.Dual{TO}(Float16(2), Float16(1), Float16(0))
        xi = ForwardDiff.Dual{TI}(xo, one(xo))
        @test xi * xo isa ForwardDiff.Dual{TI}
        @test ForwardDiff.partials(ForwardDiff.value(xi * xo), 1) == Float16(4)
        @test ForwardDiff.partials(xi * xo, 1) == xo
        exact, focei = NoLimits.ExactHessianCurvature(), NoLimits.FisherInformationCurvature(true)
        vech = NoLimits._vech
        fdm = FiniteDifferences.central_fdm(5, 1)
        for (dm, rt) in ((fx_mvn_dm(), 1.0e-10), (fx_ode_dm(), 1.0e-6))
            _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
            θ0 = get_θ0_untransformed(NoLimits.get_model(dm).fixed.fixed) .* 1.1
            ax = getaxes(θ0)
            x0 = collect(θ0)
            θc(x) = ComponentArray(x, ax)
            cache = build_ll_cache(dm)
            info = infos[1]
            b = collect(0.05 .* (1:NoLimits.get_n_b(info)) .- 0.1)
            lf(θv, bv) = NoLimits._laplace_logf_batch(dm, info, θv, bv, cc, cache)
            # one-pass kernel (OnePassX/Fb/P, PriorLogfB; Jx* for the ODE model)
            d = NoLimits._onepass_logdet_derivatives(exact, dm, info, θ0, b, cc, cache, nothing)
            @test d.Gθ ≈ ForwardDiff.jacobian(x -> ForwardDiff.gradient(bv -> lf(θc(x), bv), b), x0) rtol = rt
            @test d.Jθ ≈ ForwardDiff.jacobian(x -> vech(ForwardDiff.hessian(bv -> lf(θc(x), bv), b)), x0) rtol = rt
            @test d.Hex ≈ ForwardDiff.hessian(bv -> lf(θ0, bv), b) rtol = rt
            @test d.Jb ≈ ForwardDiff.jacobian(bb -> vech(ForwardDiff.hessian(bv -> lf(θ0, bv), bb)), b) rtol = rt
            @test d.grad_logf ≈ ForwardDiff.gradient(x -> lf(θc(x), b), x0) rtol = rt
            # DE models: the third derivatives contracted with W = A⁻¹ for any A = U'U
            if NoLimits.get_de(NoLimits.get_model(dm)) !== nothing
                A = [i == j ? 2.0 + i : 0.4 for i in eachindex(b), j in eachindex(b)]
                w = NoLimits._vech_weights!(zeros(size(d.Jθ, 1)), inv(A))
                U, sp = Matrix(cholesky(A).U), NoLimits._theta_split_obs_re(dm, θ0)
                t = NoLimits._onepass_trace_derivatives(dm, info, θ0, b, cc, cache, U, sp)
                @test vec(t.Jθ) ≈ d.Jθ' * w rtol = rt
                @test vec(t.Jb) ≈ d.Jb' * w rtol = rt
                @test t.Gθ ≈ d.Gθ rtol = rt
                @test t.Hex ≈ d.Hex rtol = rt
                @test t.grad_logf ≈ d.grad_logf rtol = rt
                J(args...) = NoLimits._onepass_J_x_inner(dm, info, θ0, b, cc, cache, sp[1], args...)
                # all rows, one solve per entry of the Hessian in b (for the exact Hessian)
                @test J(zeros(0, 0), Float64[]) ≈ J() rtol = rt
                # a solve that fails along one column (here by a NaN) takes the full array
                U[end, end] = NaN
                k = 1 + length(b)
                @test J(U, w) ≈ vcat(J()[1:k, :], w' * J()[(k + 1):end, :]) rtol = 1.0e-12
            end
            @test NoLimits._logftheta_gradient(NoLimits._LaplaceLogfTheta(dm, info, b, cc, cache), θ0) ≈
                ForwardDiff.gradient(θv -> lf(θv, b), θ0) rtol = 1.0e-12
            # inner b-Hessian (LogfB) under an outer θ gradient
            hb(x) = NoLimits._laplace_hessian_b(dm, info, θc(x), b, cc, cache, nothing, 1)
            href(x) = ForwardDiff.hessian(bv -> lf(θc(x), bv), b)
            @test ForwardDiff.jacobian(x -> vec(hb(x)), x0) ≈ ForwardDiff.jacobian(x -> vec(href(x)), x0) rtol = rt
            # FOCEI curvature (FOCEIPhiB, PriorLogfB) under an outer θ pass and in the one-pass kernel
            cf(x) = NoLimits.inner_curvature(focei, dm, info, θc(x), b, cc, cache, NoLimits.CurvatureWorkspace())
            Jcf = FiniteDifferences.jacobian(fdm, x -> vech(cf(x)), x0)[1]
            @test ForwardDiff.jacobian(x -> vech(cf(x)), x0) ≈ Jcf rtol = 1.0e-6
            df = NoLimits._onepass_logdet_derivatives(focei, dm, info, θ0, b, cc, cache, nothing)
            @test df.Jθ ≈ Jcf rtol = 1.0e-6
            @test df.Gθ ≈ d.Gθ rtol = rt
            @test df.grad_logf ≈ d.grad_logf rtol = rt
            NoLimits.get_de(NoLimits.get_model(dm)) === nothing || continue
            # θ Hessian over the b-Hessian: four dual levels, two of them compact
            @test ForwardDiff.hessian(x -> sum(abs2, hb(x)), x0) ≈
                ForwardDiff.hessian(x -> sum(abs2, href(x)), x0) rtol = 1.0e-10
            # block-arrow sub-batches (LogfB Hessian) against plain ForwardDiff
            st = NoLimits._ba_structure(dm, info, cc)
            _, gba, Hs = NoLimits._ba_grad_hess(st, exact, dm, θ0, b, cc, cache, nothing, Any[nothing for _ in st.subs])
            @test gba ≈ ForwardDiff.gradient(bv -> lf(θ0, bv), b) rtol = 1.0e-12
            for (k, sub) in enumerate(st.subs)
                @test Hs[k] ≈ ForwardDiff.hessian(bv -> NoLimits._laplace_logf_batch(dm, sub, θ0, bv, cc, cache), b[st.maps[k]]) rtol = 1.0e-12
            end
            # outer ForwardDiff over the marginal objective: the modes b* are re-solved in
            # Float64, so the derivative is the one at fixed b*
            for hmode in (exact, focei)
                inner = NoLimits.LaplaceInnerOptions(
                    NewtonInner(; curvature = hmode, x_abstol = 1.0e-10), NamedTuple(),
                    Optimization.AutoForwardDiff(), 1.0e-8
                )
                kw = (;
                    inner = inner,
                    hessian = NoLimits.LaplaceHessianOptions(1.0e-6, 6, 10.0, false, 0.0, true, false, 8),
                    cache_opts = NoLimits.LaplaceCacheOptions(0.0),
                    multistart = NoLimits.LaplaceMultistartOptions(0, 0, 1.0e-8, 1, :lhs),
                    rng = MersenneTwister(1), serialization = EnsembleSerial(), hmode = hmode,
                )
                ebe = _make_laplace_ebe_cache(Float64, length(infos))
                NoLimits._laplace_objective_only(dm, infos, θ0, cc, cache, ebe; kw...)
                bs = deepcopy(ebe.bstar_cache.b_star)
                curv(θv, i, bv) = hmode isa NoLimits.ExactHessianCurvature ?
                    ForwardDiff.hessian(bb -> NoLimits._laplace_logf_batch(dm, infos[i], θv, bb, cc, cache), bv) :
                    NoLimits.inner_curvature(hmode, dm, infos[i], θv, bv, cc, cache, NoLimits.CurvatureWorkspace())
                twin(x) = -sum(eachindex(infos)) do i
                    NoLimits._laplace_logf_batch(dm, infos[i], θc(x), bs[i], cc, cache) +
                        0.5 * length(bs[i]) * log(2π) - 0.5 * logdet(-curv(θc(x), i, bs[i]))
                end
                obj(x) = NoLimits._laplace_objective_only(
                    dm, infos, θc(x), cc, cache, _make_laplace_ebe_cache(Float64, length(infos)); kw...
                )
                @test ForwardDiff.gradient(obj, x0) ≈ FiniteDifferences.grad(fdm, twin, x0)[1] rtol = 1.0e-6
                @test ForwardDiff.hessian(obj, x0) ≈ FiniteDifferences.jacobian(fdm, x -> ForwardDiff.gradient(twin, x), x0)[1] rtol = 1.0e-6
            end
        end
    end
end

@testset "non-ForwardDiff-differentiable likelihood gives an ArgumentError (#465)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.0)
            σ = RealNumber(0.5, scale = :log)
            ω = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            # Float64(η) also fails in the first EB-mode solve, before the fit loop (#484)
            y ~ Normal(Float64(a + η), σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:4, inner = 3), t = Float64.(1:12),
        y = 1.5 .+ 0.5 .* randn(Xoshiro(141), 12)
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    for m in (
            NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)),
            NoLimits.FOCEI(; optim_kwargs = (maxiters = 2,)),
            NoLimits.GHQuadrature(; level = 3, optim_kwargs = (maxiters = 2,)),
            NoLimits.SAEM(; maxiters = 3),
            NoLimits.MCEM(; maxiters = 2),
        )
        err = try
            fit_model(dm, m)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("not ForwardDiff-differentiable", err.msg)
        # AutoFiniteDiff cannot help these estimators, so it is not advised (#484)
        @test occursin("cannot fit this model", err.msg)
        @test !occursin("Pass `adtype", err.msg)
    end
end

@testset "Laplace/FOCEI constructor keyword validation (F41)" begin
    for M in (NoLimits.Laplace, NoLimits.FOCEI)
        @test_throws ArgumentError M(; multistart_n = -5)
        @test_throws ArgumentError M(; multistart_k = -1)
        @test_throws ArgumentError M(; multistart_max_rounds = 0)
        @test_throws ArgumentError M(; inner_grad_tol = -1.0)
        @test M(; multistart_n = 0, multistart_k = 0) isa M
    end
    @test_throws ArgumentError NoLimits.Laplace(; nan_recovery = true)
    # #469: membership, k <= n and a finite multistart_grad_tol
    @test_throws ArgumentError NoLimits.Laplace(; nan_recovery = :foo)
    @test NoLimits.Laplace(; nan_recovery = "fd").nan_recovery === :fd
    for M in (NoLimits.Laplace, NoLimits.FOCEI)
        @test_throws ArgumentError M(; multistart_n = 10, multistart_k = 100)
        @test_throws ArgumentError M(; multistart_grad_tol = NaN)
        @test_throws ArgumentError M(; multistart_grad_tol = -1.0)
        @test M(; multistart_n = 0) isa M
        # only an explicit k must be <= n; the default 10 is capped by the inner multistart
        @test M(; multistart_n = 4) isa M
        @test M(; multistart_n = 4).multistart.k == 10
        # jitter keywords of any real type
        @test M(; jitter = 0).hessian.jitter === 0.0
        @test M(; jitter_growth = 2, jitter_scale = 1 // 1000).hessian.growth === 2.0
    end
    @test NoLimits.FOCE(; multistart_n = 4) isa NoLimits.FOCEI
    @test NoLimits.FOCE(; jitter = 0).hessian.jitter === 0.0
    @test_throws "FOCE: multistart_k" NoLimits.FOCE(; multistart_n = 4, multistart_k = 5)
    @test_throws ErrorException NoLimits.AcceptedWarmStarts(; multistart_every = 2.5)
    @test_throws ErrorException NoLimits.AcceptedWarmStarts(; multistart_every = true)
    @test NoLimits.AcceptedWarmStarts(; multistart_every = 2).multistart_every == 2
    @test_throws ErrorException NoLimits.FOCEI(; jitter = -1.0)
    @test_throws ErrorException NoLimits.FOCEI(; max_tries = 0)
    # integer jitter options next to the Float64 defaults
    for M in (NoLimits.Laplace, NoLimits.FOCEI)
        h = M(; jitter = 1, jitter_growth = 10).hessian
        @test h.jitter === 1.0
        @test h.growth === 10.0
        @test h.scale_factor === 1.0e-6
    end
end

@testset "Laplace: random effects of very different size in one batch" begin
    model = @Model begin
        @fixedEffects begin
            lV = RealNumber(log(2.0e4))
            lk = RealNumber(log(5.0e-3))
            ω = RealNumber(1.0; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            V = RandomEffect(LogNormal(lV, ω); column = :ID)
            k = RandomEffect(LogNormal(lk, ω); column = :ID)
            s = RandomEffect(Normal(0.0, 0.3); column = :SITE)
        end
        @formulas begin
            y ~ Normal(log(V) - k * t + s, σ)
        end
    end
    z = quantile.(Normal(), ((0:14) .+ 0.5) ./ 15)
    ts = [0.0, 50.0, 100.0, 200.0]
    df = DataFrame(ID = repeat(1:15; inner = 4), SITE = 1, t = repeat(ts, 15))
    df.y = [log(2.0e4) + z[i] - exp(log(5.0e-3) + z[mod(7 * (i - 1), 15) + 1]) * t for i in 1:15 for t in ts]
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    # V of order 1e4 and k of order 1e-3 in one batch; reference: the dense inner solve
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    # 41.472316 (44.752403 before): log-normal effects are expanded in log b; the exact value is 40.741891
    @test evaluate_objective(dm, NoLimits.Laplace(); theta = θ, serialization = _SER) ≈ 41.472316 rtol = 1.0e-6

    # LogNormal(m, s) is the same model as exp(Normal(m, s)), so the objectives agree
    twin = @Model begin
        @fixedEffects begin
            lV = RealNumber(log(2.0e4))
            lk = RealNumber(log(5.0e-3))
            ω = RealNumber(1.0; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            V = RandomEffect(Normal(lV, ω); column = :ID)
            k = RandomEffect(Normal(lk, ω); column = :ID)
            s = RandomEffect(Normal(0.0, 0.3); column = :SITE)
        end
        @formulas begin
            y ~ Normal(V - exp(k) * t + s, σ)
        end
    end
    dmt = DataModel(twin, df; primary_id = :ID, time_col = :t)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        o, ot = (evaluate_objective(d, m; theta = θ, serialization = _SER) for d in (dm, dmt))
        @test o ≈ ot rtol = 1.0e-8
    end
    # the warm starts draw log V and log k
    margs = map((dm, dmt)) do d
        info = only(NoLimits._build_re_chart_batch_infos(d, NamedTuple(); logs = true)[2])
        NoLimits._laplace_prior_marginals(d, info, θ, build_ll_cache(d), nothing)
    end
    @test margs[1] == margs[2]

    # Every public function that reads or solves modes gives the same numbers for both forms: the
    # modes of the first one are modes of log V and log k. Without noise σ would go to 0 in the fits.
    df.y .+= 0.3 .* randn(Xoshiro(5), nrow(df))
    df.SITE = repeat(1:3; inner = 20)
    dm, dmt = (DataModel(m, df; primary_id = :ID, time_col = :t) for m in (model, twin))
    logs(d, x) = d === dm ? log.(x) : x
    re(d, nt) = logs(d, Float64.(vcat(nt.V[!, end], nt.k[!, end])))
    wald(r, vcov) = diag(get_uq_vcov(compute_uq(r; method = :wald, vcov = vcov, rng = Xoshiro(2)); scale = :transformed))
    readers = (;
        get_random_effects = (d, r, m) -> re(d, get_random_effects(r)),
        reestimate_ebes = (d, r, m) -> re(d, get_random_effects(NoLimits.reestimate_ebes(r; rng = Xoshiro(3)))),
        sample_random_effects = (d, r, m) -> re(d, sample_random_effects(r; n_samples = 3, rng = Xoshiro(4))),
        compute_uq_hessian = (d, r, m) -> wald(r, :hessian),
        compute_uq_sandwich = (d, r, m) -> wald(r, :sandwich),
        compute_uq_profile = (d, r, m) -> (u = NoLimits.get_uq_intervals(compute_uq(r; method = :profile); scale = :transformed, as_component = false); [u.lower; u.upper]),
        compute_shrinkage = (d, r, m) -> [s.shrinkage for s in NoLimits.compute_shrinkage(r)],
        identifiability_report = (d, r, m) -> log(NoLimits.identifiability_report(r).condition_number),
        predict = (d, r, m) -> reduce(vcat, [NoLimits.predict(r, df; re_mode = k).prediction for k in (:ebe, :reestimate)]),
        get_residuals = (d, r, m) -> NoLimits.get_residuals(r; residuals = [:pearson]).res_pearson,
        get_loglikelihood = (d, r, m) -> NoLimits.get_loglikelihood(r),
        get_marginal_likelihood = (d, r, m) -> NoLimits.get_marginal_likelihood(r; level = 3),
        evaluate_objective = (d, r, m) -> evaluate_objective(d, m; theta = θ, constants_re = (; V = Dict(1 => d === dm ? 1.5e4 : log(1.5e4))), serialization = _SER),
        empirical_bayes = (d, r, m) -> reduce(vcat, [logs(d, b[1:10]) for b in NoLimits.empirical_bayes(d, θ)]),
        empirical_bayes_covariance = (d, r, m) -> reduce(vcat, vec.(NoLimits.empirical_bayes_covariance(d, θ, NoLimits.empirical_bayes(d, θ)))),
        laplace_marginal = (d, r, m) -> NoLimits.laplace_marginal(d, θ),
        laplace_marginal_gradient = (d, r, m) -> collect(NoLimits.laplace_marginal_gradient(d, θ; scale = :transformed)[2]),
    )
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        fits = map(d -> fit_model(d, m; serialization = _SER, rng = Xoshiro(1)), (dm, dmt))
        @testset "$(name)" for (name, f) in Base.pairs(readers)
            m isa NoLimits.FOCEI && name === :compute_uq_profile && continue   # not implemented
            a, b = f(dm, fits[1], m), f(dmt, fits[2], m)
            @test !isempty(a) && all(isfinite, a) && isapprox(a, b; rtol = 1.0e-3)
        end
    end
end

@testset "Laplace: block-arrow structure of a crossed design" begin
    # 24 rows in 4 schools x 6 neighbourhoods: every effect is shared, each row touches two of ten
    df = DataFrame(ROW = 1:24, ID = repeat(1:4, 6), SITE = repeat(1:6; inner = 4), t = 0.0, y = sin.(1.7 .* (1:24)))
    dm = DataModel(fx_mg_model(), df; primary_id = :ROW, time_col = :t)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    info = only(infos)
    st = NoLimits._ba_structure(dm, info, cc)
    @test st !== nothing
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    cache = build_ll_cache(dm)
    curv = NoLimits.ExactHessianCurvature()
    b = collect(range(-0.2, 0.3; length = NoLimits.get_n_b(info)))
    for s in (st, nothing)   # both effects have SD 1
        @test NoLimits._prior_precision(dm, info, θ, b, cc, cache, s) ≈ I(length(b))
    end
    if st !== nothing
        rs = NoLimits._ba_grad_batch(st, dm, θ, b, cc, cache, nothing, 1; hmode = curv)
        rd = NoLimits._laplace_grad_batch(dm, info, θ, b, cc, cache, nothing, 1; hmode = curv)
        @test rs.logf ≈ rd.logf rtol = 1.0e-12
        @test rs.logdet ≈ rd.logdet rtol = 1.0e-10
        @test collect(rs.grad) ≈ collect(rd.grad) rtol = 1.0e-9
    end
    same(c) = Float64[i == j for i in c, j in c]
    V = same(df.ID) + same(df.SITE) + θ.σ^2 * I       # linear Normal model: Laplace is exact
    @test evaluate_objective(dm, NoLimits.Laplace(); theta = θ, serialization = _SER) ≈ -logpdf(MvNormal(fill(θ.a, 24), Symmetric(V)), df.y) rtol = 1.0e-8
end
