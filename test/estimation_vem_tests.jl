using Test
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra
using Random
using OptimizationOptimJL
using Statistics
using ForwardDiff
import FiniteDifferences
using ComponentArrays
using JLD2
import Optimisers

# VEM (variational EM, Tarek & Afonso 2026). Linear-Gaussian anchor: the dense Gaussian
# family is exact, so VEM must reproduce the (exact) Laplace MLE up to the sample-average
# error; a bounded-support (LogNormal) RE exercises the transport-space family.
function _vem_lin_dm(rng; n = 60)
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            b = RealNumber(0.0)
            σ = RealNumber(0.5; scale = :log)
            Ω = RealPSDMatrix([0.3 0.0; 0.0 0.3]; scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal((a + η[1]) + (b + η[2]) * t, σ)
        end
    end
    L = cholesky([0.4 0.15; 0.15 0.25]).L
    rows = NamedTuple[]
    for i in 1:n
        η = L * randn(rng, 2)
        for t in 0.0:1.0:5.0
            push!(rows, (; ID = i, t, y = 2.0 + η[1] + (-0.5 + η[2]) * t + 0.3 * randn(rng)))
        end
    end
    return DataModel(model, DataFrame(rows); primary_id = :ID, time_col = :t)
end

# The BayesVEM problem of the first n persons at the declared values, without a fit
function _bv_problem_at(dm, family; n = length(NoLimits.get_individuals(dm)))
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θt = NoLimits.get_transform(fe)(NoLimits.get_θ0_untransformed(fe))
    z0, axs = Vector{Float64}(collect(θt)), getaxes(θt)
    itr = NoLimits.get_inverse_transform(fe)
    cre = NoLimits._normalize_constants_re(dm, NamedTuple())
    cc = NoLimits._build_constants_cache(dm, cre)
    _, infos, _ = NoLimits._build_re_batch_infos(dm, cre)
    lcs = [NoLimits.build_ll_cache(dm; serialization = NoLimits.EnsembleSerial(), force_saveat = true)]
    pb = NoLimits._bv_problem(
        dm, z -> itr(ComponentArray(z, axs)), (z, _) -> -sum(abs2, z) / 8, infos[1:n], cc, lcs, z0,
        NoLimits.get_names(fe), axs, family, NoLimits.Optimization.AutoForwardDiff()
    )
    return pb, z0
end

# Relative error of the BayesVEM gradient against central differences on three batches, for
# the point-mass nodes and for joint nodes, away from the reference point.
function _bv_gradient_error(dm, family)
    pb, z0 = _bv_problem_at(dm, family; n = 3)
    p = pb.p
    rng = Xoshiro(5)
    m, Ci = NoLimits._bv_batch_start(pb, z0, nothing)
    ref = NoLimits._bv_ref(pb, z0, Matrix(0.05I + LowerTriangular(0.01 .* randn(rng, p, p))), m, Ci)
    x = 0.1 .* randn(rng, last(pb.ranges[end]))
    G = similar(x)
    return maximum((NoLimits._bv_point_nodes(rng, p, pb.nb), NoLimits._bv_nodes(rng, p, pb.nb, 8))) do nd
        NoLimits._bv_fg!(G, x, pb, ref, nd, 1:3)
        fd = map(eachindex(x)) do i
            f(h) = NoLimits._bv_fg!(nothing, x .+ h .* (eachindex(x) .== i), pb, ref, nd, 1:3)
            (f(1.0e-5) - f(-1.0e-5)) / 2.0e-5
        end
        maximum(abs, G .- fd) / maximum(abs, fd)
    end
end

@testset "VEM: dense family reproduces the exact MLE (linear Gaussian)" begin
    dm = _vem_lin_dm(Xoshiro(11))
    rl = fit_model(dm, NoLimits.Laplace())
    rv = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(3))
    θl = get_params(rl; scale = :untransformed)
    θv = get_params(rv; scale = :untransformed)
    @test isapprox(θv.a, θl.a; atol = 0.02)
    @test isapprox(θv.b, θl.b; atol = 0.02)
    @test isapprox(θv.σ, θl.σ; rtol = 0.02)
    @test isapprox(θv.Ω, θl.Ω; atol = 0.03)
    # IS objective close to the exact marginal likelihood
    @test abs(get_objective(rv) - get_objective(rl)) < 1.0
    @test get_converged(rv)
    @test isempty(get_notes(rv).not_converged)
    @test get_result(rv).notes.elbo isa Real
    @test get_result(rv).notes.elbo <= -get_objective(rv) + 1.0e-6   # lower bound (#664)
    # notes.elbo is the joint fit's ELBO, also after an accepted refinement (#430); with a
    # refinement the joint stage stops on a gain below 1e-3, so it ends near the full joint fit
    @test get_result(rv).notes.elbo ≈
        get_result(fit_model(dm, NoLimits.VEM(; refine = false); rng = Xoshiro(3))).notes.elbo atol = 1.0e-2
    # default fit pinned (joint LBFGS, refinement with the Newton finish)
    @test collect(get_params(rv; scale = :transformed)) ≈ [
        1.9644160037839495, -0.5044155745441045, -1.3508847730251867,
        -0.4893692963941299, 0.2553785623357366, -0.811031668764076,
    ] rtol = 1.0e-6
    @test get_iterations(rv) == 20
    # random effects for prediction
    p = NoLimits.predict(rv, get_df(dm); re_mode = :ebe)
    @test all(isfinite, p.prediction)

    # #408: the precompile workload runs without error and its outer-solve types match the
    # fit sites under default settings, so drift in defaults cannot silently void it.
    @test NoLimits._precompile_workload(; strict = true) === nothing
    # A package image can cache the counter of the scale-step tag, which can put it after a tag nested
    # in it: ordered by type instead.
    T1 = NoLimits.ForwardDiff.Tag{NoLimits._SAEMScaleTag, Float16}
    T2 = NoLimits.ForwardDiff.Tag{typeof(sin), NoLimits.ForwardDiff.Dual{T1, Float16, 1}}
    @test NoLimits.ForwardDiff.tagcount(T2) < NoLimits.ForwardDiff.tagcount(T1)
    @test NoLimits.ForwardDiff.:≺(T1, T2) && !NoLimits.ForwardDiff.:≺(T2, T1)
    @test isempty(NoLimits._warned_numeric_re_group_cols)   # the image must not hold back this note
    function pc_sol_types(m; hess_prototype = NoLimits._hess_prototype(m.optimizer), kw = m.optim_kwargs)
        optf = NoLimits._pc_erased_optf(m.adtype; hess_prototype)
        z0 = [1.0, -1.0]
        probs = (
            NoLimits.OptimizationProblem(optf, z0),
            NoLimits.OptimizationProblem(optf, z0; lb = [-2.0, -2.0], ub = [2.0, 2.0]),
        )
        return Set(typeof(NoLimits.Optimization.solve(pr, m.optimizer; kw...)) for pr in probs)
    end
    # FOCEI with one multistart start: the outer-solve fields keep their default types
    fo = NoLimits.FOCEI(; multistart_n = 1, multistart_k = 1)
    @test typeof.((fo.optimizer, fo.optim_kwargs, fo.adtype)) ==
        typeof.((NoLimits.FOCEI().optimizer, NoLimits.FOCEI().optim_kwargs, NoLimits.FOCEI().adtype))
    rf = fit_model(dm, fo)
    for (r, m) in ((rl, NoLimits.Laplace()), (rf, NoLimits.FOCEI()))
        # the two phases of the default pass a callback, which is part of the solution type
        kw = merge(m.optim_kwargs, (; callback = NoLimits._NewtonEndSwitch(-Inf)))
        @test typeof(get_result(r).solution) in pc_sol_types(m; kw)
    end
    # VEM passes a 0×0 Hessian prototype, which is part of the solution type
    mv = NoLimits.VEM()
    @test size(get_result(rv).solution.cache.f.hess_prototype) == (0, 0)
    # the joint solve carries the gain-stop callback (a refinement follows)
    kwv = merge(mv.optim_kwargs, (; callback = NoLimits._VEMGainStop(Returns(false))))
    @test get_result(rv).notes.joint_gain_stop
    @test typeof(get_result(rv).solution) in
        pc_sol_types(mv; hess_prototype = NoLimits._hess_prototype(mv.optimizer), kw = kwv)
    @test !(typeof(get_result(rv).solution) in pc_sol_types(mv; hess_prototype = nothing, kw = kwv))
    @test NoLimits._hess_prototype(OptimizationOptimJL.Newton()) === nothing
    # SAEM/MCEM M-step: same erased OptimizationFunction, and the default optimizer takes
    # the preconditioned branch of `_saem_mstep_optimizer`.
    curv = NoLimits._SAEMMStepCurvature(
        [:a, :b], [2.0 0.0; 0.0 2.0], 1, Vector{Float64}[], Vector{Float64}[]; guard = true
    )
    for M in (NoLimits.SAEM, NoLimits.MCEM)
        m = M()
        hp = NoLimits._hess_prototype(m.optimizer)
        @test typeof(NoLimits._saem_mstep_optf((z, p) -> 0.0, m.adtype, 2; hess_prototype = hp)) ==
            typeof(NoLimits._pc_erased_optf(m.adtype; hess_prototype = hp))
        @test typeof(NoLimits._saem_mstep_optimizer(m.optimizer, curv, [1.0, 1.0])) !=
            typeof(m.optimizer)
    end
    # gradient noise over a very short step stays out of the carried curvature
    for (z, noise) in (([1.0, 1.0], 0.0), ([0.2, -0.5], 0.0), ([0.2, -0.5 + 1.0e-9], 1.0e-6))
        push!(curv.zs, z)
        push!(curv.gs, [4.0 1.0; 1.0 3.0] * z .+ noise)
    end
    @test opnorm(NoLimits._saem_mstep_curv_update!(curv, [1.0, 1.0]).B) < 10
    # so do rejected trial points, and an approximation that lost positive definiteness is dropped
    dual(v, g...) = ForwardDiff.Dual{:mstep}(v, g...)
    NoLimits._saem_mstep_curv_reset!(curv, [:a, :b])
    for (x, obj) in ((0.0, dual(2.0, -1.0, -1.0)), (1.0, dual(1.0e70, 1.0e71, 1.0e71)), (0.1, dual(1.9, -0.6, -0.7)))
        NoLimits._saem_mstep_record!(curv, [dual(x, 1.0, 0.0), dual(x, 0.0, 1.0)], obj)
    end
    @test curv.zs == [[0.0, 0.0], [0.1, 0.1]]
    curv.B = [1.0 2.0; 2.0 1.0]
    @test isempty(NoLimits._saem_mstep_curv_update!(curv, [1.0, 1.0]).B)
    # and one so large that the optimizer could not move, also without the guard
    lock = NoLimits._SAEMMStepCurvature([:a, :b], [1.0e80 0.0; 0.0 1.0e80], 1, [[0.0, 0.0], [1.0e-70, 0.0]], [[5.0, 1.0], [5.0, 1.0]])
    NoLimits._saem_mstep_curv_update!(lock, [1.0, 1.0])
    @test isempty(lock.B) && lock.n_updates == 0
    # steps of normal size without a usable pair keep it
    kept = NoLimits._SAEMMStepCurvature([:a, :b], [2.0 0.0; 0.0 2.0], 1, [[0.0, 0.0], [0.1, 0.0]], [[5.0, 1.0], [5.0, 1.0]])
    @test NoLimits._saem_mstep_curv_update!(kept, [1.0, 1.0]).B == [2.0 0.0; 0.0 2.0]
    # above 12 coordinates the gradients are recorded for the optimizer, and carried from M-step 2 on
    A, c13, m13 = Diagonal(1.0:13.0) + fill(0.5, 13, 13), NoLimits._SAEMMStepCurvature(; from = 2, guard = true), NoLimits.SAEM()
    updates = map(1:3) do _
        NoLimits._saem_mstep_curv_reset!(c13, [:a])
        optf = NoLimits._saem_mstep_optf((z, p) -> z' * A * z / 2, m13.adtype, 13; curv = c13)
        prob = NoLimits.Optimization.OptimizationProblem(optf, ones(13))
        NoLimits.Optimization.solve(prob, m13.optimizer; iterations = 4)
        @test length(c13.zs) > 1 && all(((z, g),) -> g ≈ A * z, zip(c13.zs, c13.gs))
        n13 = length(c13.zs)
        optf.fg(zeros(13), fill(10.0, 13), prob.p)     # a rejected trial point
        optf.grad(zeros(13), fill(10.0, 13), prob.p)
        @test length(c13.zs) == n13
        NoLimits._saem_mstep_curv_update!(c13, ones(13)).n_updates
    end
    @test 0 < updates[1] == updates[2] < updates[3]
    # `refinements` switches both parts off
    on, off = NoLimits._em_mstep_curvature(NoLimits.SAEM().saem.refinements), NoLimits._em_mstep_curvature(Symbol[])
    @test (on.from, on.guard, off.from, off.guard) == (20, true, 1, false)
end

@testset "VEM, SAEM and MCEM with precision = Float32 (#412)" begin
    # RealPSDMatrix block and an MvNormal RE: the likelihood runs in Float32 on the twin, the
    # RE distribution, RE state and linear algebra in Float64
    dm = _vem_lin_dm(Xoshiro(11))
    θ = get_params(dm; scale = :untransformed)
    η = ComponentArray(η = [0.1, -0.2])
    dm32 = NoLimits._float32_data_model(dm)
    ctw = NoLimits.build_ll_cache(dm; _twin = dm32)
    ll64 = NoLimits._loglikelihood_individual(dm, 1, θ, η, NoLimits.build_ll_cache(dm))
    lltw = NoLimits._loglikelihood_individual(dm, 1, θ, η, ctw)
    @test lltw isa Float64
    @test lltw ≈ ll64 rtol = 1.0e-5
    @test lltw != ll64
    # the Float64 literals of the RE distribution (`MvNormal([0.0, 0.0], Ω)`) are allowed
    @test NoLimits._check_float32_likelihood(dm, dm32) === nothing
    # SAEM's objective is a stochastic estimate (it differs by more than 10 between seeds), so
    # only its estimates are compared
    for (m, tol, otol) in ((NoLimits.VEM(), 1.0e-3, 1.0e-3), (NoLimits.SAEM(), 0.02, Inf), (NoLimits.MCEM(; maxiters = 10), 0.02, 1.0e-4))
        r64 = fit_model(dm, m; rng = Xoshiro(3))
        r32 = fit_model(dm, m; rng = Xoshiro(3), precision = Float32)
        p64 = get_params(r64; scale = :untransformed)
        p32 = get_params(r32; scale = :untransformed)
        @test eltype(p32) === Float64
        @test isapprox(collect(p32), collect(p64); atol = tol)
        @test isapprox(get_objective(r32), get_objective(r64); rtol = otol)
        @test get_converged(r32) == get_converged(r64)
        # same draws, so any difference comes from the Float32 likelihood
        @test collect(p32) != collect(p64)
    end
end

@testset "VEM: options and validation" begin
    @test_throws ErrorException NoLimits.VEM(; family = :full)
    @test_throws ErrorException NoLimits.VEM(; n_samples = 0)
    @test_throws ErrorException NoLimits.VEM(; init = :zero)
    dm = _vem_lin_dm(Xoshiro(12))
    rd = fit_model(dm, NoLimits.VEM(; family = :diagonal, n_samples = 8, n_is = 0); rng = Xoshiro(1))
    @test isfinite(get_objective(rd))
    @test get_result(rd).notes.objective_kind === :neg_elbo
    rp = fit_model(dm, NoLimits.VEM(; init = :prior, n_samples = 8); rng = Xoshiro(1))
    @test isfinite(get_objective(rp))
    # n_samples <= n_b (dense, flows) or 1 (diagonal) draws leave the sample-average ELBO
    # without a maximum and are rejected before the optimization (#533); n_b = 2 here
    @test_throws "a dense or flow family needs n_samples > n_b (here ≥ 3)" fit_model(
        dm, NoLimits.VEM(; expectation = :mc, n_samples = 2); rng = Xoshiro(1)
    )
    @test_throws "a diagonal family needs n_samples ≥ 2" fit_model(
        dm, NoLimits.VEM(; family = :diagonal, expectation = :mc, n_samples = 1); rng = Xoshiro(1)
    )
    @test NoLimits._vem_check_n_samples(NoLimits.VEM(; expectation = :mc, n_samples = 3), [2, 2]) === nothing
    @test NoLimits._vem_check_n_samples(NoLimits.VEM(; family = :diagonal, expectation = :mc, n_samples = 2), [2]) === nothing
    @test NoLimits._vem_check_n_samples(NoLimits.VEM(; n_samples = 1), [2, 3]) === nothing   # quadrature
    @test_throws ArgumentError NoLimits._vem_check_n_samples(NoLimits.VEM(; n_samples = 4), [4])   # :auto -> MC for n_b > 3
    # explicit quadrature beyond 3 REs would need signed (Smolyak) weights: rejected (#664)
    @test_throws "expectation = :quadrature is not valid for a batch with 4 random effects" NoLimits._vem_check_n_samples(NoLimits.VEM(; expectation = :quadrature), [2, 4])
    @test NoLimits._vem_check_n_samples(NoLimits.VEM(; expectation = :quadrature), [1, 3]) === nothing
    # #664: the ELBO rule of 1-3 random effects has positive weights (over the signed weights
    # of a Smolyak rule the ELBO had no upper bound), and an ELBO above the marginal
    # likelihood or a non-finite one is not accepted
    for n in 1:3
        w = NoLimits._vem_draws(n, NoLimits.VEM(), Xoshiro(1), zeros(NoLimits._vem_nkappa(n, :dense)), :dense).w
        @test all(>(0), w) && sum(w) ≈ 1
    end
    @test NoLimits._vem_elbo_plausible(10407.0, 10407.56)
    @test !NoLimits._vem_elbo_plausible(-6.946e164, 10407.56)
    @test !NoLimits._vem_elbo_plausible(NaN, nothing)
    # a partial start with constants names the missing parameter, not a FieldError (#465)
    err = try
        fit_model(
            dm, NoLimits.VEM(); constants = (σ = 0.3,),
            theta_0_untransformed = ComponentArray(a = 0.7, b = 0.1)
        )
    catch e
        e
    end
    @test occursin("theta_0_untransformed is missing parameter", err.msg)
    # no dense n×n Hessian buffer for L-BFGS: memory grows linearly in N (4x N -> 4x bytes;
    # the dense buffer made this ratio about 5.2)
    m1 = NoLimits.VEM(; family = :diagonal, init = :prior, n_is = 0, refine = false, optim_kwargs = (; maxiters = 1))
    d1, d4 = _vem_lin_dm(Xoshiro(1); n = 1000), _vem_lin_dm(Xoshiro(1); n = 4000)
    fit_model(d1, m1; rng = Xoshiro(1))
    a1 = @allocated fit_model(d1, m1; rng = Xoshiro(1))
    a4 = @allocated fit_model(d4, m1; rng = Xoshiro(1))
    @test a4 / a1 < 4.5
end

@testset "VEM: Optimization.jl optimizer, optim_kwargs and bounds" begin
    dm = _vem_lin_dm(Xoshiro(11))
    θd = collect(get_params(fit_model(dm, NoLimits.VEM(; refine = false, n_is = 0); rng = Xoshiro(3)); scale = :transformed))
    rb = fit_model(
        dm, NoLimits.VEM(; optimizer = OptimizationOptimJL.BFGS(), refine = false, n_is = 0);
        rng = Xoshiro(3)
    )
    @test get_method(rb).optimizer isa OptimizationOptimJL.BFGS
    @test collect(get_params(rb; scale = :transformed)) ≈ θd atol = 1.0e-3
    # optimizers that require a Hessian get finite differences of the analytic gradient (the
    # AD default pushed nested duals into Float64 buffers and failed as "not differentiable")
    ds = _vem_lin_dm(Xoshiro(11); n = 12)
    for refine in (false, :auto)
        r_ref = fit_model(ds, NoLimits.VEM(; optimizer = OptimizationOptimJL.BFGS(), refine, n_is = 0); rng = Xoshiro(3))
        r_nt = fit_model(ds, NoLimits.VEM(; optimizer = OptimizationOptimJL.NewtonTrustRegion(), refine, n_is = 0); rng = Xoshiro(3))
        @test collect(get_params(r_nt; scale = :transformed)) ≈ collect(get_params(r_ref; scale = :transformed)) atol = 1.0e-3
    end
    # optim_kwargs replace the defaults and reach both stages
    rm = fit_model(dm, NoLimits.VEM(; optim_kwargs = (; maxiters = 3)); rng = Xoshiro(3))
    @test get_iterations(rm) <= 3
    @test get_result(rm).notes.refine_iterations <= 3
    @test !get_converged(rm)
    @test !isempty(get_notes(rm).not_converged)   # the reason is stored with the fit (#646)
    # transformed-scale upper bound on `a` (MLE ≈ 1.96) is active at the fit
    lo, hi = default_bounds_from_start(dm; margin = 5.0)
    hi.a = 1.5
    rub = fit_model(dm, NoLimits.VEM(; lb = lo, ub = hi, n_is = 0); rng = Xoshiro(3))
    @test get_params(rub; scale = :transformed).a <= 1.5 + 1.0e-8
    @test get_params(rub; scale = :transformed).a > 1.4
    # all randomness (MC draws, IS draws) comes from the fit `rng`
    mc = NoLimits.VEM(; expectation = :mc, n_samples = 8, refine = false, n_is = 50)
    r1 = fit_model(dm, mc; rng = Xoshiro(7))
    r2 = fit_model(dm, mc; rng = Xoshiro(7))
    r3 = fit_model(dm, mc; rng = Xoshiro(8))
    @test collect(get_params(r1; scale = :transformed)) == collect(get_params(r2; scale = :transformed))
    @test get_objective(r1) === get_objective(r2)
    @test collect(get_params(r3; scale = :transformed)) != collect(get_params(r1; scale = :transformed))
    # at most 3 random effects per batch: the defaults use quadrature nodes and no draws, so
    # the estimates and the objective are the same for every seed (#644)
    q1 = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(7))
    q2 = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(8))
    @test collect(get_params(q1; scale = :transformed)) == collect(get_params(q2; scale = :transformed))
    @test get_objective(q1) === get_objective(q2)
end

@testset "VEM: planar-flow variational family" begin
    @test_throws ErrorException PlanarFlowFamily(0)
    @test_throws ErrorException PlanarFlowFamily(2; base = :full)
    @test NoLimits.VEM(; family = PlanarFlowFamily(2)).flow == 2
    # fixed quadrature nodes leave the flow ELBO unbounded (#533)
    @test_throws "Use expectation = :auto or :mc" NoLimits.VEM(; family = PlanarFlowFamily(2), expectation = :quadrature)
    @test_throws ArgumentError NoLimits.VEM(; family = PlanarFlowFamily(1; base = :diagonal), expectation = :quadrature)
    @test NoLimits.VEM(; family = PlanarFlowFamily(2), expectation = :mc).expectation === :mc
    @test_throws ArgumentError NoLimits._vem_check_n_samples(NoLimits.VEM(; family = PlanarFlowFamily(1; base = :diagonal), n_samples = 2), [2])
    @test NoLimits.VEM(; family = PlanarFlowFamily(2)).optim_kwargs.reltol == 1.0e-12
    @test NoLimits.VEM().optim_kwargs.reltol == 1.0e-8
    @test NoLimits.VEM().refine_tol == 5.0e-4
    @test_throws ErrorException NoLimits.VEM(; refine_tol = -1.0)
    # identity at the init (û = 0) and exact log-Jacobian of the layer stack
    n, K = 3, 2
    rng = Xoshiro(4)
    θ = zeros(K * (2n + 1))
    for l in 1:K
        w = 0.1 .* randn(rng, n)
        o = (l - 1) * (2n + 1)
        θ[(o + 1):(o + n)] .= w .* (log(ℯ - 1) / sum(abs2, w))
        θ[(o + n + 1):(o + 2n)] .= w
    end
    ξ = randn(rng, n)
    z, ld = NoLimits._vem_flow(θ, 0, ξ, n, K)
    @test z ≈ ξ atol = 1.0e-12
    @test abs(ld) < 1.0e-12
    θr = randn(Xoshiro(5), K * (2n + 1))
    _, ldr = NoLimits._vem_flow(θr, 0, ξ, n, K)
    J = ForwardDiff.jacobian(x -> NoLimits._vem_flow(θr, 0, x, n, K)[1], ξ)
    @test ldr ≈ logabsdet(J)[1] rtol = 1.0e-10
    # #565: a layer through a draw with a large |w| and a small step: the log-determinant
    # there is capped at log(1 + 10), so the sample-average ELBO stays bounded
    d = normalize(randn(rng, n))
    for W in (1.0e2, 1.0e8)
        θc = vcat(0.01 .* d, W .* d, -W * dot(d, ξ))
        zc, ldc = NoLimits._vem_flow(θc, 0, ξ, n, 1)
        @test ldc <= log(11.0) + 1.0e-12
        @test maximum(abs, zc .- ξ) <= 0.011
    end
    # Gaussian posterior: the flow family contains the exact q, so the fit matches Laplace
    dm = _vem_lin_dm(Xoshiro(11))
    rl = fit_model(dm, NoLimits.Laplace())
    fam = NoLimits.VEM(; family = PlanarFlowFamily(1))
    rf = fit_model(dm, fam; rng = Xoshiro(3))
    θl = get_params(rl; scale = :untransformed)
    θf = get_params(rf; scale = :untransformed)
    @test isapprox(θf.a, θl.a; atol = 0.03)
    @test isapprox(θf.b, θl.b; atol = 0.03)
    @test isapprox(θf.σ, θl.σ; rtol = 0.03)
    @test isapprox(θf.Ω, θl.Ω; atol = 0.04)
    @test abs(get_objective(rf) - get_objective(rl)) < 1.0
    @test all(q -> all(isfinite, q.mean) && all(isfinite, q.scale), get_notes(rf).variational_params)
    rf2 = fit_model(dm, fam; rng = Xoshiro(3))
    @test collect(get_params(rf2; scale = :transformed)) == collect(get_params(rf; scale = :transformed))
end

@testset "VEM: MiniBatch (stochastic VEM)" begin
    import Optimisers
    dm = _vem_lin_dm(Xoshiro(11))
    K = length(NoLimits.get_individuals(dm))
    base = NoLimits.VEM(; refine = false, n_is = 0)
    r0 = fit_model(dm, base; rng = Xoshiro(3))
    # every batch selected + the same LBFGS reproduces the unwrapped fit
    rf = @test_logs (:warn, r"stochastic") fit_model(
        dm, NoLimits.MiniBatch(base; schedule = K, optimizer = base.optimizer); rng = Xoshiro(3)
    )
    @test collect(get_params(rf; scale = :transformed)) ≈
        collect(get_params(r0; scale = :transformed)) rtol = 1.0e-8
    @test get_objective(rf) ≈ get_objective(r0) rtol = 1.0e-10
    # the optimizer sees (K/|B|) Σ_B (-ELBO_i): two halves average to the full objective
    obj(sched) = get_result(
        fit_model(
            dm,
            NoLimits.MiniBatch(
                base; schedule = sched, optimizer = Optimisers.Adam(0.0),
                optim_kwargs = (; maxiters = 1)
            );
            rng = Xoshiro(3)
        )
    ).solution.objective
    half = K ÷ 2
    @test (obj((n, it, r) -> 1:half) + obj((n, it, r) -> (half + 1):n)) / 2 ≈ obj(:all) rtol = 1.0e-10
    # default Adam(0.01), 1000 iterations on minibatches of 10 lands near the full fit
    # (measured: a 1.953 vs 1.964, b -0.498 vs -0.504, σ 0.264 vs 0.259)
    mb = NoLimits.MiniBatch(NoLimits.VEM(; n_is = 0); schedule = 10)
    ra = fit_model(dm, mb; rng = Xoshiro(5))
    θa, θ0 = get_params(ra; scale = :untransformed), get_params(r0; scale = :untransformed)
    @test isapprox(θa.a, θ0.a; atol = 0.05)
    @test isapprox(θa.b, θ0.b; atol = 0.03)
    @test isapprox(θa.σ, θ0.σ; rtol = 0.05)
    @test get_result(ra).notes.refine_iterations == 0
    @test collect(get_params(fit_model(dm, mb; rng = Xoshiro(5)); scale = :transformed)) ==
        collect(get_params(ra; scale = :transformed))
end

# Holds θ (and q) at the start: Adam with learning rate 0 for one iteration (both stages).
_vem_frozen(; kw...) = NoLimits.VEM(;
    optimizer = Optimisers.Adam(0.0), optim_kwargs = (; maxiters = 1), kw...
)

@testset "VEM: penalty and extra_objective" begin
    dm = _vem_lin_dm(Xoshiro(11))
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θ0 = NoLimits.get_θ0_untransformed(fe)
    pen = (; σ = 2.0)
    extra = θ -> (θ.a - 1.0)^2 + sum(abs2, θ.Ω)
    term(θ) = 2.0 * θ.σ^2 + extra(θ)

    # objective = unpenalized objective + penalty + extra_objective at the same θ; the
    # notes keep the plain ELBO
    r0 = fit_model(dm, _vem_frozen(); rng = Xoshiro(3))
    rp = fit_model(dm, _vem_frozen(); penalty = pen, extra_objective = extra, rng = Xoshiro(3))
    θh = get_params(r0; scale = :untransformed)
    @test collect(θh) ≈ collect(θ0) rtol = 1.0e-12
    @test collect(get_params(rp; scale = :untransformed)) == collect(θh)
    @test get_objective(rp) ≈ get_objective(r0) + term(θh) rtol = 1.0e-12
    @test get_result(rp).notes.elbo ≈ get_result(r0).notes.elbo rtol = 1.0e-12
    @test get_result(rp).solution.objective ≈ get_result(r0).solution.objective + term(θh) rtol = 1.0e-12
    rn = fit_model(dm, _vem_frozen(; n_is = 0); penalty = pen, extra_objective = extra, rng = Xoshiro(3))
    @test get_objective(rn) ≈ -get_result(rn).notes.elbo + term(θh) rtol = 1.0e-12

    # gradient: one plain gradient step (MiniBatch keeps the fixed-effect scaling at 1), so
    # θ1 = θ0 - η ∇f and the difference of the penalized and plain steps is η ∇term;
    # the term is not scaled by K/|B| when only half of the batches are used
    K = length(NoLimits.get_individuals(dm))
    η = 1.0e-2
    tr, itr = NoLimits.get_transform(fe), NoLimits.get_inverse_transform(fe)
    θt0 = tr(θ0)
    tt(v) = term(itr(ComponentArray(v, getaxes(θt0))))
    gref = ForwardDiff.gradient(tt, collect(θt0))
    h = 1.0e-6
    gfd = map(eachindex(θt0)) do i
        e = zeros(length(θt0))
        e[i] = h
        (tt(collect(θt0) .+ e) - tt(collect(θt0) .- e)) / (2h)
    end
    @test gref ≈ gfd rtol = 1.0e-6
    for sched in (K, K ÷ 2)
        mb = NoLimits.MiniBatch(
            NoLimits.VEM(; refine = false, n_is = 0); schedule = sched,
            optimizer = Optimisers.Descent(η), optim_kwargs = (; maxiters = 1)
        )
        s0 = fit_model(dm, mb; rng = Xoshiro(3))
        sp = fit_model(dm, mb; penalty = pen, extra_objective = extra, rng = Xoshiro(3))
        Δ = (collect(get_params(s0; scale = :transformed)) .- collect(get_params(sp; scale = :transformed))) ./ η
        @test Δ ≈ gref rtol = 1.0e-7
        mb0 = NoLimits.MiniBatch(
            NoLimits.VEM(; refine = false, n_is = 0); schedule = sched,
            optimizer = Optimisers.Adam(0.0), optim_kwargs = (; maxiters = 1)
        )
        o0 = get_result(fit_model(dm, mb0; rng = Xoshiro(3))).solution.objective
        op = get_result(
            fit_model(dm, mb0; penalty = pen, extra_objective = extra, rng = Xoshiro(3))
        ).solution.objective
        @test op ≈ o0 + term(θh) rtol = 1.0e-12
    end

    # a penalty moves the estimates as for Laplace (exact for this linear Gaussian model)
    pa = (; a = 50.0)
    eb = θ -> 30.0 * (θ.b + 1.0)^2
    rv0 = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(3))
    rv = fit_model(dm, NoLimits.VEM(); penalty = pa, extra_objective = eb, rng = Xoshiro(3))
    rl = fit_model(dm, NoLimits.Laplace(); penalty = pa, extra_objective = eb)
    θv0, θv, θl = (get_params(r; scale = :untransformed) for r in (rv0, rv, rl))
    @test get_converged(rv)
    @test θv.a < θv0.a - 0.5
    @test θv.b < θv0.b - 0.05
    @test isapprox(θv.a, θl.a; atol = 0.02)
    @test isapprox(θv.b, θl.b; atol = 0.02)
    @test isapprox(θv.σ, θl.σ; rtol = 0.02)
    @test isapprox(θv.Ω, θl.Ω; atol = 0.03)
    @test abs(get_objective(rv) - get_objective(rl)) < 1.0
    # Wald UQ includes the terms (as for Laplace)
    iv = get_uq_intervals(compute_uq(rv; method = :wald))
    @test iv.lower.a < θv.a < iv.upper.a
end

@testset "VEM: DataModel weights" begin
    dm = _vem_lin_dm(Xoshiro(11))
    model = NoLimits.get_model(dm)
    df = get_df(dm)
    mk(d; kw...) = DataModel(model, d; primary_id = :ID, time_col = :t, kw...)
    j = 7
    df1 = copy(df)
    df1.w = ones(nrow(df1))
    df1.w2 = [id == j ? 2.0 : 1.0 for id in df1.ID]
    dup = df[df.ID .== j, :]
    dup.ID .= 1000
    dm1, dmw, dmd = mk(df1; weights = :w), mk(df1; weights = :w2), mk(vcat(df, dup))

    # unit weights reproduce the unweighted fit exactly
    r0 = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(3))
    r1 = fit_model(dm1, NoLimits.VEM(); rng = Xoshiro(3))
    @test collect(get_params(r1; scale = :transformed)) == collect(get_params(r0; scale = :transformed))
    @test get_objective(r1) == get_objective(r0)
    @test get_result(r1).notes.elbo == get_result(r0).notes.elbo

    # weight 2 equals a duplicated individual: ELBO and objective at the start, one gradient
    # step, and the fit
    fw = fit_model(dmw, _vem_frozen(); rng = Xoshiro(3))
    fd = fit_model(dmd, _vem_frozen(); rng = Xoshiro(3))
    @test get_result(fw).notes.elbo ≈ get_result(fd).notes.elbo rtol = 1.0e-10
    @test get_objective(fw) ≈ get_objective(fd) rtol = 1.0e-10
    f0 = fit_model(dm, _vem_frozen(); rng = Xoshiro(3))
    @test !isapprox(get_objective(fw), get_objective(f0); rtol = 1.0e-3)
    step(d, K) = fit_model(
        d,
        NoLimits.MiniBatch(
            NoLimits.VEM(; refine = false, n_is = 0); schedule = K,
            optimizer = Optimisers.Descent(1.0e-2), optim_kwargs = (; maxiters = 1)
        );
        rng = Xoshiro(3)
    )
    @test collect(get_params(step(dmw, 60); scale = :transformed)) ≈
        collect(get_params(step(dmd, 61); scale = :transformed)) rtol = 1.0e-10
    rw = fit_model(dmw, NoLimits.VEM(); rng = Xoshiro(3))
    rd = fit_model(dmd, NoLimits.VEM(); rng = Xoshiro(3))
    @test get_converged(rw) && get_converged(rd)
    @test collect(get_params(rw; scale = :untransformed)) ≈
        collect(get_params(rd; scale = :untransformed)) atol = 2.0e-3
    @test get_objective(rw) ≈ get_objective(rd) atol = 1.0e-3
    # a tiny common weight shrinks the objective below the optimizer tolerances (#554)
    df1.ws = fill(1.0e-12, nrow(df1))
    dms = mk(df1; weights = :ws)
    for m in (NoLimits.VEM(), NoLimits.VEM(; refine = false))
        @test get_converged(fit_model(dms, m; rng = Xoshiro(3))) === false
    end

    # MiniBatch: weighted batch terms scale by K/|B| like unweighted ones
    obj(sched) = get_result(
        fit_model(
            dmw,
            NoLimits.MiniBatch(
                NoLimits.VEM(; refine = false, n_is = 0); schedule = sched,
                optimizer = Optimisers.Adam(0.0), optim_kwargs = (; maxiters = 1)
            );
            rng = Xoshiro(3)
        )
    ).solution.objective
    @test (obj((n, it, r) -> 1:30) + obj((n, it, r) -> 31:n)) / 2 ≈ obj(:all) rtol = 1.0e-10

    # levels fixed by constants_re enter as for Laplace: a batch without free levels
    # contributes log p(y_b | b_fixed, θ) (at the start: a = b = 0, η = 0; #480)
    cre = (; η = Dict(1 => [0.0, 0.0]))
    rc = fit_model(dm, _vem_frozen(); constants_re = cre, rng = Xoshiro(3))
    rr = fit_model(mk(df[df.ID .!= 1, :]), _vem_frozen(); rng = Xoshiro(3))
    θc = get_params(rc; scale = :untransformed)
    ll1 = sum(logpdf.(Normal(0.0, θc.σ), df.y[df.ID .== 1]))
    @test get_objective(rc) ≈ get_objective(rr) - ll1 rtol = 1.0e-10
    @test get_result(rc).notes.elbo ≈ get_result(rr).notes.elbo + ll1 rtol = 1.0e-10
    # at the start q is the exact posterior of this linear Gaussian model, so the reported
    # objective is the exact marginal likelihood, as Laplace's; also with a fixed level in
    # a batch with free levels (the fixed site level is conditioned on)
    lfrozen = NoLimits.Laplace(; optimizer = Optimisers.Adam(0.0), optim_kwargs = (; maxiters = 1))
    @test get_objective(rc) ≈ get_objective(fit_model(dm, lfrozen; constants_re = cre)) rtol = 1.0e-6
    for c in (NamedTuple(), (; η_site = Dict(:A => 0.3)))
        ov = get_objective(fit_model(fx_mg_dm(), _vem_frozen(); constants_re = c, rng = Xoshiro(3)))
        ol = get_objective(fit_model(fx_mg_dm(), lfrozen; constants_re = c))
        @test ov ≈ ol rtol = 1.0e-6
    end
    rcf = fit_model(dm, NoLimits.VEM(); constants_re = cre, rng = Xoshiro(3))
    rcl = fit_model(dm, NoLimits.Laplace(); constants_re = cre)
    @test collect(get_params(rcf; scale = :untransformed)) ≈
        collect(get_params(rcl; scale = :untransformed)) atol = 0.03
end

@testset "VEM: a fixed level shared by batches is conditioned on" begin
    # site A fixed through constants_re, shared by 4 subjects with free subject REs (4
    # batches); site B free. At the start q is the exact posterior of this linear Gaussian
    # model, so the objective is the exact −log p(y | θ, b_A); the fixed level's prior
    # density is not part of it (#480).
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
    cre = (; η_site = Dict(:A => 0.4))
    J = ones(3, 3)
    VB = 0.25 * I(6) + 0.49 * [J zeros(3, 3); zeros(3, 3) J] + 0.81 * ones(6, 6)
    nll = -(
        sum(logpdf(MvNormal(fill(0.7, 3), 0.25 * I + 0.49 * J), df.y[df.ID .== i]) for i in 1:4) +
            logpdf(MvNormal(fill(0.3, 6), Matrix(VB)), df.y[df.ID .> 4])
    )
    r = fit_model(dm, _vem_frozen(); constants_re = cre, rng = Xoshiro(3))
    @test collect(get_params(r; scale = :untransformed)) ≈ [0.3, 0.5, 0.7, 0.9]
    @test get_objective(r) ≈ nll rtol = 1.0e-6
end

@testset "VEM: model bounds, ignore_model_bounds, optimizers without bounds support" begin
    dm = _vem_lin_dm(Xoshiro(11))
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0; upper = 1.5)
            b = RealNumber(0.0)
            σ = RealNumber(0.5; scale = :log)
            Ω = RealPSDMatrix([0.3 0.0; 0.0 0.3]; scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal((a + η[1]) + (b + η[2]) * t, σ)
        end
    end
    dmb = DataModel(model, get_df(dm); primary_id = :ID, time_col = :t)
    # the declared bound binds in the joint fit and in the refinement (MLE a ≈ 1.96)
    # (refinement without bounds would move a back above 1.5)
    rb = fit_model(dmb, NoLimits.VEM(); rng = Xoshiro(3))
    @test 1.4 < get_params(rb; scale = :untransformed).a <= 1.5 + 1.0e-8
    ri = fit_model(dmb, NoLimits.VEM(; ignore_model_bounds = true); rng = Xoshiro(3))
    @test get_params(ri; scale = :untransformed).a > 1.8
    # the variational parameters are unbounded: optimizers that need a finite box are rejected
    @test_throws "needs finite bounds" fit_model(
        dmb, NoLimits.VEM(; optimizer = OptimizationOptimJL.ParticleSwarm())
    )
end

@testset "VEM: get_variational_distributions maps q to individuals" begin
    dm0 = _vem_lin_dm(Xoshiro(11))
    df = copy(get_df(dm0))
    # a distinctive individual: its q mean of η[1] is far above the others
    df.y[df.ID .== 17] .+= 5.0
    dm = DataModel(NoLimits.get_model(dm0), df; primary_id = :ID, time_col = :t)
    rv = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(3))
    notes = get_notes(rv)
    _, infos, _ = NoLimits.build_re_batch_infos(dm, NamedTuple())
    # the batch order differs from the individual order here
    batch_first = [first(NoLimits.get_batch_individuals(infos[bi])) for bi in notes.variational_batches]
    @test batch_first != 1:60
    @test argmax([q.mean[1] for q in notes.variational_params]) != 17

    vd = get_variational_distributions(rv)
    @test vd.ID == unique(df.ID)
    @test names(vd) == ["ID", "batch", "mean", "scale", "space", "coordinates"]
    @test argmax([m[1] for m in vd.mean]) == 17
    for i in 1:60
        k = vd.batch[i]
        @test batch_first[k] == i
        @test vd.mean[i] == notes.variational_params[k].mean
        @test vd.scale[i] == notes.variational_params[k].scale
        @test vd.space[i] === :natural
        @test vd.coordinates[i] == [(re = :η, level = i, component = 1), (re = :η, level = i, component = 2)]
    end
    @test istril(vd.scale[17])
    @test get_variational_distributions(dm, rv) == vd

    # shared levels: individuals of one site share one joint q over all its levels
    r = fit_model(fx_mg_dm(), NoLimits.VEM(; n_is = 50, optim_kwargs = (; maxiters = 5)); rng = Xoshiro(1))
    v = get_variational_distributions(r)
    @test v.batch[1] == v.batch[2] != v.batch[3] == v.batch[4]
    @test v.mean[1] == v.mean[2]
    for i in 1:4
        @test length(v.coordinates[i]) == length(v.mean[i]) == 3
        @test (re = :η_id, level = v.ID[i], component = 1) in v.coordinates[i]
    end
    @test (re = :η_site, level = :A, component = 1) in v.coordinates[1]
    @test (re = :η_site, level = :B, component = 1) in v.coordinates[3]

    # levels fixed by constants_re: no q for that individual
    rc = fit_model(
        dm0, NoLimits.VEM(; n_is = 0, optim_kwargs = (; maxiters = 5));
        constants_re = (; η = Dict(1 => [0.0, 0.0])), rng = Xoshiro(3)
    )
    vc = get_variational_distributions(rc)
    @test vc.batch[1] == 0 && isempty(vc.mean[1]) && vc.space[1] === :none
    @test all(>(0), vc.batch[2:end])
    @test_throws "requires a VEM fit" get_variational_distributions(fit_model(dm0, NoLimits.Laplace()))
end

@testset "VEM: LogNormal random effect (transport-space family)" begin
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(1.0; scale = :log)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(LogNormal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(10 * exp(-k * η * t), σ)
        end
    end
    rng = Xoshiro(5)
    rows = NamedTuple[]
    for i in 1:40
        η = exp(0.4 * randn(rng))
        for t in (0.25, 0.5, 1.0, 2.0)
            push!(rows, (; ID = i, t, y = 10 * exp(-0.7 * η * t) + 0.2 * randn(rng)))
        end
    end
    dm = DataModel(model, DataFrame(rows); primary_id = :ID, time_col = :t)
    rl = fit_model(dm, NoLimits.Laplace())
    rv = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(2))
    θl = get_params(rl; scale = :untransformed)
    θv = get_params(rv; scale = :untransformed)
    @test isapprox(θv.k, θl.k; rtol = 0.05)
    @test isapprox(θv.ω, θl.ω; rtol = 0.15)
    @test isapprox(θv.σ, θl.σ; rtol = 0.05)
    # planar layers start with |w| = 1: randn / √n gave small |w| for one RE and stopped
    # this flow fit at objective 82.2 against 64.03 for the dense family (#430)
    rd = fit_model(dm, NoLimits.VEM(; refine = false); rng = Xoshiro(2))
    # #565: the flow ELBO over fixed draws has no maximum; this unrefined fit ends at the cap
    rf = @test_logs (:warn, r"PlanarFlowFamily fit stopped at the iteration cap") match_mode = :any fit_model(
        dm, NoLimits.VEM(; family = PlanarFlowFamily(2), refine = false); rng = Xoshiro(3)
    )
    @test !get_converged(rf)
    @test abs(get_objective(rf) - get_objective(rd)) < 0.2
end

@testset "VEM: Beta random effect does not collapse to a point mass (#371)" begin
    # From this start the FD curvature of log α1 is not positive; with the unit fallback
    # scale L-BFGS drove α1 to 2.7e8 (Beta mass at 1, objective 263.8 vs 156.2).
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            c = RealNumber(1.0)
            σ = RealNumber(0.5; scale = :log)
            ω = RealNumber(0.3; scale = :log)
            α1 = RealNumber(2.0; scale = :log)
            α2 = RealNumber(3.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η_ln = RandomEffect(LogNormal(0.0, ω); column = :ID)
            η_b = RandomEffect(Beta(α1, α2); column = :ID)
        end
        @formulas begin
            y ~ Normal(a * η_ln + c * η_b * t, σ)
        end
    end
    rng = Xoshiro(1)
    rows = NamedTuple[]
    for id in 1:30
        ηl = exp(0.5 * randn(rng))
        ηb = rand(rng, Beta(4.0, 2.0))
        for t in 0.0:1.0:5.0
            push!(rows, (; ID = id, t, y = 1.5 * ηl + 2.0 * ηb * t + 0.3 * randn(rng)))
        end
    end
    dm = DataModel(model, DataFrame(rows); primary_id = :ID, time_col = :t)
    θ0 = deepcopy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model)))
    θ0 .= [1.0, 0.3, 0.3, 0.3, 2.0, 5.0]
    res = fit_model(dm, NoLimits.VEM(); theta_0_untransformed = θ0, rng = Xoshiro(1))
    θ = get_params(res; scale = :untransformed)
    @test θ.α1 < 50 && θ.α2 < 50
    @test get_objective(res) < 160
    @test isapprox(θ.c, 2.0; rtol = 0.1)
    # BayesVEM on the standardized scale of the transport (#734)
    @test _bv_gradient_error(dm, :diagonal) < 1.0e-6

    # the BHHH fallback weights batch scores like the objective: weight 2 equals a
    # duplicated individual, weight 0 a removed one
    df = DataFrame(rows)
    df.w = [id == 3 ? 2.0 : id == 5 ? 0.0 : 1.0 for id in df.ID]
    dup = df[df.ID .== 3, :]
    dup.ID .= 1000
    dfd = vcat(df[df.ID .!= 5, :], dup)
    dmw = DataModel(model, df; primary_id = :ID, time_col = :t, weights = :w)
    dmd = DataModel(model, dfd; primary_id = :ID, time_col = :t)
    rw = fit_model(dmw, NoLimits.VEM(); theta_0_untransformed = θ0, rng = Xoshiro(1))
    rd = fit_model(dmd, NoLimits.VEM(); theta_0_untransformed = θ0, rng = Xoshiro(1))
    # (the preconditioners agree to 1e-15, but w * g and g + g differ in the last bit and the
    # ill-conditioned joint stage amplifies that, so only the refined optimum is compared;
    # α1 and α2 are weakly determined)
    @test collect(get_params(rw; scale = :untransformed)) ≈
        collect(get_params(rd; scale = :untransformed)) rtol = 1.0e-2
    @test get_objective(rw) ≈ get_objective(rd) atol = 1.0e-3
end

@testset "VEM: refinement leaves an RE sd that collapsed in the joint fit (#638)" begin
    model = @Model begin
        @fixedEffects begin
            tasym = RealNumber(log(200.0))
            txmid = RealNumber(-4.0)
            tscal = RealNumber(log(3.7))
            omega_asym = RealNumber(0.2; scale = :log)
            omega_xmid = RealNumber(1.0; scale = :log)
            omega_scal = RealNumber(0.3; scale = :log)
            sigma = RealNumber(1.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            eta_asym = RandomEffect(Normal(tasym, omega_asym); column = :ID)
            eta_xmid = RandomEffect(Normal(txmid, omega_xmid); column = :ID)
            eta_scal = RandomEffect(Normal(tscal, omega_scal); column = :ID)
        end
        @formulas begin
            asym = exp(eta_asym)
            xmid = eta_xmid
            scal = exp(eta_scal)
            f = asym / (1 + exp((xmid - t) / scal))
            DV ~ Normal(f, sigma)
        end
    end
    fit_sim = (seed, method = NoLimits.VEM()) -> begin
        rng = Xoshiro(seed)
        df = DataFrame(ID = String[], t = Float64[], DV = Float64[])
        for i in 1:12
            asym, xmid, scal = exp(5.637 + 0.0484 * randn(rng)), -1.357 + 0.05 * randn(rng), exp(2.404 + 0.2515 * randn(rng))
            for t in (-1.0, -0.7479, -0.463, -0.1643, -0.0027, 0.2466, 0.5562, 0.7781, 0.9945)
                push!(df, (string(i), t, round(asym / (1 + exp((xmid - t) / scal)) + 0.666 * randn(rng); digits = 1)))
            end
        end
        fit_model(DataModel(model, df; primary_id = :ID, time_col = :t), method; rng = Xoshiro(1))
    end
    r = fit_sim(8)
    θ = NoLimits.get_params(r; scale = :untransformed)
    # the joint fit ends at omega_scal ≈ 0.005 and the first refinement stays there (objective
    # 174.95); the restart with that sd back at its start reaches 163.05
    @test get_objective(r) < 164.0
    @test θ.omega_scal > 0.1
    # omega_asym ≈ 3e-5 is a collapsed sd at the optimum: the descent check must not read the
    # rule's rounding range below it as a decrease
    @test θ.omega_asym < 1.0e-3
    @test get_converged(r)
    # other data: the restart goes back to the collapsed omega_scal and is abandoned at the
    # first iterate below 10% of the start (run to the end it has 28 more iterations). The
    # iterates come from a callback in optim_kwargs, which still runs.
    sds = Float64[]
    cb = (st, l) -> (length(st.u) == 7 && push!(sds, exp(st.u[6])); false)
    r1 = fit_sim(1, NoLimits.VEM(; optim_kwargs = merge(NoLimits.VEM().optim_kwargs, (; callback = cb))))
    @test NoLimits.get_params(r1; scale = :untransformed).omega_scal < 0.03
    @test get_objective(r1) ≈ 181.4521 atol = 1.0e-3
    i0 = findlast(≈(0.3), sds)
    @test i0 !== nothing
    @test count(<(0.03), sds[i0:end]) == 1
    @test sds[end] < 0.03
end

@testset "VEM: Normal RE sd from a tiny start does not collapse (#430)" begin
    # the gradient in log ω vanishes near 0: the joint fit from ω = 1e-3 stops at ω = 5e-5
    # (objective 70.27 vs the MLE 58.43); the refinement probes larger ω and restarts there
    rng = Xoshiro(1)
    ids = repeat(1:12, inner = 5)
    e = 0.8 .* randn(rng, 12)
    noise = 0.5 .* randn(rng, 60)
    θ0 = deepcopy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(fx_re_model())))
    θ0.a, θ0.σ, θ0.ω = 1.0, 0.6, 1.0e-3
    dm = DataModel(fx_re_model(), DataFrame(ID = ids, t = repeat(collect(1.0:5.0), 12), y = 2.0 .+ e[ids] .+ noise); primary_id = :ID, time_col = :t)
    rl = fit_model(dm, NoLimits.Laplace(); theta_0_untransformed = θ0)
    rv = fit_model(dm, NoLimits.VEM(; ignore_model_bounds = true); theta_0_untransformed = θ0, rng = Xoshiro(1))
    @test get_objective(rv) ≈ get_objective(rl) atol = 1.0e-6
    @test get_params(rv; scale = :untransformed).ω ≈ get_params(rl; scale = :untransformed).ω rtol = 1.0e-4
    # without refinement: a warning
    @test_logs (:warn, r"scale ω") match_mode = :any fit_model(
        dm, NoLimits.VEM(; ignore_model_bounds = true, refine = false); theta_0_untransformed = θ0, rng = Xoshiro(1)
    )
    # a joint fit that collapses ω to ~4e-9: the first 10x probes gain only O(ω²), so the
    # probe walks on while the objective does not rise (it stopped there: objective 14.9 high)
    rng = Xoshiro(1)
    ids2, ys2 = Int[], Float64[]
    for i in 1:24
        e2 = 0.7 * randn(rng)
        for _ in 1:(2 + i % 4)
            push!(ids2, i)
            push!(ys2, 1.5 + e2 + 0.5 * randn(rng))
        end
    end
    dm2 = DataModel(fx_re_model(), DataFrame(ID = ids2, t = collect(1.0:length(ids2)), y = ys2); primary_id = :ID, time_col = :t)
    θ2 = deepcopy(θ0)
    θ2.a, θ2.σ, θ2.ω = 1.0, 0.6, 0.8
    r_ref = fit_model(dm2, NoLimits.VEM(; ignore_model_bounds = true); theta_0_untransformed = θ2, rng = Xoshiro(3))
    θ2.ω = 1.0e-4
    r_small = fit_model(dm2, NoLimits.VEM(; ignore_model_bounds = true); theta_0_untransformed = θ2, rng = Xoshiro(3))
    @test get_objective(r_small) ≈ get_objective(r_ref) atol = 1.0e-6
    # also when ω stays at its tiny start (far below σ) instead of shrinking from it
    θ0.ω = 1.0e-5
    @test_logs (:warn, r"scale ω") match_mode = :any fit_model(
        dm, NoLimits.VEM(; ignore_model_bounds = true, refine = false); theta_0_untransformed = θ0, rng = Xoshiro(1)
    )
    # no RE in the data: Laplace and VEM end near ω = 0, without a warning or a probe restart
    dz = DataModel(fx_re_model(), DataFrame(ID = ids, t = repeat(collect(1.0:5.0), 12), y = 2.0 .+ noise); primary_id = :ID, time_col = :t)
    θ0.ω = 0.3
    @test get_params(fit_model(dz, NoLimits.Laplace(); theta_0_untransformed = θ0); scale = :untransformed).ω < 1.0e-3
    @test_logs min_level = Base.CoreLogging.Warn fit_model(
        dz, NoLimits.VEM(; ignore_model_bounds = true, refine = false); theta_0_untransformed = θ0, rng = Xoshiro(1)
    )
    rz = fit_model(dz, NoLimits.VEM(; ignore_model_bounds = true); theta_0_untransformed = θ0, rng = Xoshiro(1))
    @test get_params(rz; scale = :untransformed).ω < 1.0e-3
end

@testset "VEM: objective after refinement is the marginal likelihood at the estimate (#371)" begin
    # The VEM stage is stopped early, so the refinement moves θ away from the fitted q. With
    # nodes frozen at q the reported objective was off by 0.22 (1 RE) and 1.5 (3 REs).
    m1 = @Model begin
        @fixedEffects begin
            b0 = RealNumber(0.0)
            b1 = RealNumber(0.0)
            ω = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Bernoulli(1 / (1 + exp(-(b0 + η + b1 * t))))
        end
    end
    m3 = @Model begin
        @fixedEffects begin
            b0 = RealNumber(0.0)
            b1 = RealNumber(0.0)
            b2 = RealNumber(0.0)
            Ω = RealPSDMatrix(Matrix(0.2I, 3, 3); scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(3), Ω); column = :ID)
        end
        @formulas begin
            y ~ Bernoulli(1 / (1 + exp(-((b0 + η[1]) + (b1 + η[2]) * t + (b2 + η[3]) * x))))
        end
    end
    rng = Xoshiro(100)
    rows = NamedTuple[]
    for i in 1:100
        η = 2.0 * randn(rng)
        for t in 0.0:1.0:5.0
            push!(rows, (; ID = i, t, y = rand(rng) < 1 / (1 + exp(-(-1 + η + 0.3 * t))) ? 1 : 0))
        end
    end
    dm1 = DataModel(m1, DataFrame(rows); primary_id = :ID, time_col = :t)
    S = Diagonal([2.1, 1.4, 1.7])
    L = cholesky(Symmetric(S * [1.0 -0.3 0.4; -0.3 1.0 0.2; 0.4 0.2 1.0] * S)).L
    rng = Xoshiro(60)
    rows = NamedTuple[]
    for i in 1:60
        η = L * randn(rng, 3)
        x0 = rand(rng, 0:1)
        for (j, t) in enumerate(range(0, 1; length = 6))
            x = Float64(isodd(j + x0))
            lp = (-0.5 + η[1]) + (1 + η[2]) * t + (0.8 + η[3]) * x
            push!(rows, (; ID = i, t, x, y = rand(rng) < 1 / (1 + exp(-lp)) ? 1 : 0))
        end
    end
    dm3 = DataModel(m3, DataFrame(rows); primary_id = :ID, time_col = :t)
    for (dm, level, tol) in ((dm1, 30, 0.02), (dm3, 11, 0.1))
        res = fit_model(dm, NoLimits.VEM(; optim_kwargs = (; maxiters = 3)); rng = Xoshiro(1))
        @test get_result(res).notes.refine_iterations > 0
        @test isapprox(get_objective(res), -get_loglikelihood_quadrature(dm, res; level); atol = tol)
        rc = get_notes(res).rule_check
        @test abs(rc.loglikelihood_finer - rc.loglikelihood) <= (dm === dm1 ? 0.01 : 0.5)
    end

    # #565: a half-line random effect (η = exp(z)) has an exponential tail in z; 21 nodes
    # were 0.10 nats off the closed form, so the nodes are doubled until the rule agrees.
    mex = @Model begin
        @fixedEffects begin
            λ = RealNumber(1.0; scale = :log)
            σ = RealNumber(1.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Exponential(λ); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    rng = MersenneTwister(99)
    ηe = rand(rng, Exponential(0.5), 30)
    Ye = [ηe[i] + 0.4 * randn(rng) for j in 1:2, i in 1:30]
    dfe = DataFrame(ID = repeat(1:30, inner = 2), t = repeat([0.0, 1.0], 30), y = vec(Ye))
    dme = DataModel(mex, dfe; primary_id = :ID, time_col = :t)
    # y_i1, y_i2 | η ~ Normal(η, σ), η ~ Exponential(λ): closed-form marginal
    function ll_ex(λ, σ)
        s = 0.0
        for i in 1:30
            yi = Ye[:, i]
            ȳ = mean(yi); v = σ^2 / 2
            s += -log(2π * σ^2) - sum(abs2, yi .- ȳ) / (2σ^2) + log(2π * v) / 2 - log(λ) - ȳ / λ +
                v / (2λ^2) + logcdf(Normal(), (ȳ - v / λ) / sqrt(v))
        end
        return s
    end
    for meth in (NoLimits.VEM(), NoLimits.VEM(; refine = false))
        res = fit_model(dme, meth; rng = MersenneTwister(1))
        θ = get_params(res; scale = :untransformed)
        @test abs(get_objective(res) + ll_ex(θ.λ, θ.σ)) < 0.02
        @test get_notes(res).rule_check.nodes[1] > 21
        meth.refine === :off && @test !get_notes(res).refine_stalled
    end

    @testset "saturated success probability scores like Float64 under ForwardDiff (#593)" begin
        # Far GHQ nodes at ω = 30 give p == 1.0 with a non-zero partial, which Bernoulli
        # rejected for a Dual: the differentiated objective was 2.75 nats below the reported one.
        df = DataFrame(ID = repeat(1:8, inner = 3), t = repeat(0.0:2.0, 8), y = 1)
        dm = DataModel(m1, df; primary_id = :ID, time_col = :t)
        th = ComponentArray(b0 = 3.0, b1 = 0.2, ω = 30.0)
        f(x) = NoLimits.ghq_marginal(dm, ComponentArray(x, getaxes(th)); level = 7)
        x = collect(th)
        dr = ForwardDiff.DiffResults.GradientResult(x)
        ForwardDiff.gradient!(dr, f, x)
        @test ForwardDiff.DiffResults.value(dr) ≈ f(x) atol = 1.0e-6
        g_fd = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), f, x)[1]
        @test isapprox(ForwardDiff.DiffResults.gradient(dr), g_fd; rtol = 1.0e-5)
    end

    # #643: the Newton finish starts from a step of at most 30 and leaves after 12 step sizes
    # when the objective does not follow its gradient (here the gradient has the wrong sign,
    # as noise of an ODE solution can give along a Newton step; the clipped curvature gives
    # |Δ|∞ = 1e8); a smooth ill-conditioned problem still converges
    nf, far = Ref(0), Ref(0.0)
    fq = x -> (nf[] += 1; far[] = max(far[], maximum(abs, x .- 1)); (x[1]^2 + 1.0e6 * x[2]^2) / 2)
    lo, hi = fill(-Inf, 2), fill(Inf, 2)
    x = [1.0, 1.0]
    fx, ok, _, stalled = NoLimits._vem_newton_finish!(fq, (G, z) -> (G .= .-[z[1], 1.0e6 * z[2]]), x, lo, hi, 50, 1.0e-5, 1.0e-8)
    # a failed line search is reported as stalled, the post-fit probes decide (#638)
    @test stalled
    @test !ok && nf[] == 13 && far[] <= 30.001 && x == [1.0, 1.0] && fx == fq(x)
    @test !NoLimits._vem_newton_finish!(fq, (G, z) -> (G .= .-[z[1], 1.0e6 * z[2]]), x, lo, hi, 0, 1.0e-5, 1.0e-8)[4]
    fx, ok, _, stalled = NoLimits._vem_newton_finish!(fq, (G, z) -> (G .= [z[1], 1.0e6 * z[2]]), x, lo, hi, 50, 1.0e-5, 1.0e-8)
    @test !stalled
    @test ok && fx < 1.0e-8 && maximum(abs, x) < 1.0e-4
    # #734: with the curvature of a cheaper gradient the optimum is still that of f
    ng = Ref(0)
    fc = z -> (z[1] - 1)^2 + (z[1] - 1)^4 / 4 + 2 * (z[2] + 0.5)^2
    gc! = (G, z) -> (ng[] += 1; G .= [2 * (z[1] - 1) + (z[1] - 1)^3, 4 * (z[2] + 0.5)])
    x = [-1.0, 1.0]
    fx, ok, _, _ = NoLimits._vem_newton_finish!(
        fc, gc!, x, lo, hi, 50, 1.0e-6, 1.0e-12;
        curv! = (G, z) -> (G .= 1.1 .* [2.0 * (z[1] - 1.02), 4.0 * (z[2] + 0.48)])
    )
    @test ok
    @test x ≈ [1.0, -0.5] atol = 1.0e-5
    @test ng[] <= 8   # 15 without `curv!`
end

@testset "VEM: threaded fit equals serial bitwise" begin
    dm = _vem_lin_dm(Xoshiro(11))
    for m in (NoLimits.VEM(), NoLimits.VEM(; expectation = :mc, n_samples = 8, n_is = 50, optim_kwargs = (; maxiters = 10)))
        rt = fit_model(dm, m; rng = Xoshiro(3))
        rs = fit_model(dm, m; rng = Xoshiro(3), serialization = NoLimits.EnsembleSerial())
        @test collect(get_params(rt; scale = :transformed)) == collect(get_params(rs; scale = :transformed))
        @test get_objective(rt) === get_objective(rs)
        @test get_result(rt).notes.elbo === get_result(rs).notes.elbo
        @test get_result(rt).eb_modes == get_result(rs).eb_modes
    end
    # two fixed constants_re levels: per-level gradients of the fixed priors (#430; only
    # exercised with more than one thread)
    m = NoLimits.VEM(; refine = false, optim_kwargs = (; maxiters = 20))
    cre = (; η = Dict(1 => [0.0, 0.0], 2 => [0.2, -0.1]))
    rt = fit_model(dm, m; constants_re = cre, rng = Xoshiro(3))
    rs = fit_model(dm, m; constants_re = cre, rng = Xoshiro(3), serialization = NoLimits.EnsembleSerial())
    @test collect(get_params(rt; scale = :transformed)) == collect(get_params(rs; scale = :transformed))
    @test get_objective(rt) === get_objective(rs)
end

@testset "VEM: Wald UQ, conditional draws from q, CV with constants_re" begin
    dm = _vem_lin_dm(Xoshiro(11))
    rv = fit_model(dm, NoLimits.VEM(); rng = Xoshiro(3))
    # the refinement used 3² nodes, which are exact for a linear Gaussian model (#734)
    rc = get_notes(rv).rule_check
    @test rc.nodes == (5, 3, 3) && rc.finer_nodes == (21, 9, 7)
    @test rc.loglikelihood ≈ rc.loglikelihood_finer atol = 1.0e-6
    @test uq_family(get_method(rv)) === :wald_re
    uq = compute_uq(rv; method = :wald)
    iv = get_uq_intervals(uq)
    θv = get_params(rv; scale = :untransformed)
    @test iv.lower.a < θv.a < iv.upper.a
    @test 0 < iv.upper.a - iv.lower.a < 1

    # draws come from the fitted variational q (b = mean + scale ξ), not a Laplace Gaussian
    bstars, bis, θu, cc, llc, _ = NoLimits._resolve_bstars_for_re(dm, rv, NamedTuple())
    draws = NoLimits._sample_conditional_bstars(dm, bis, bstars, θu, cc, llc, rv, 4000, Xoshiro(1))
    q = get_result(rv).notes.variational_params[1]
    B = reduce(hcat, [d[1] for d in draws])
    @test vec(mean(B; dims = 2)) ≈ q.mean atol = 0.01
    @test cov(B; dims = 2) ≈ q.scale * q.scale' rtol = 0.1
    sre = sample_random_effects(rv; n_samples = 3, rng = Xoshiro(1))
    @test nrow(sre.η) == 3 * 60

    # q belongs to the data of the fit, which a copy also holds
    df = NoLimits.get_df(dm)
    dm_of(d) = DataModel(NoLimits.get_model(dm), d; primary_id = :ID, time_col = :t)
    @test isequal(sample_random_effects(dm_of(copy(df)), rv; n_samples = 3, rng = Xoshiro(1)).η, sre.η)
    # for other outcomes the draws follow the exact posterior of these
    df2 = copy(df)
    df2.y = reverse(df.y)
    dm2 = dm_of(df2)
    X = [ones(6) 0.0:5.0]
    P = X' * X / θv.σ^2 + inv(θv.Ω)
    for s in (
            sample_random_effects(dm2, rv; n_samples = 400, rng = Xoshiro(1)).η,
            sample_random_effects(NoLimits.reestimate_ebes(dm2, rv); n_samples = 400, rng = Xoshiro(1)).η,
        )
        z = map(1:60) do i
            m = P \ (X' * (df2.y[df2.ID .== i] .- X * [θv.a, θv.b]) / θv.σ^2)
            k = s.ID .== i
            maximum(abs, ([mean(s.η_1[k]), mean(s.η_2[k])] .- m) ./ sqrt.(diag(inv(P))))
        end
        @test maximum(z) < 0.3     # Monte Carlo SD 0.05
    end
    @test_throws "fitted to other data" get_variational_distributions(dm2, rv)
    # nor does q hold for other constants
    s0 = sample_random_effects(rv; constants_re = (; η = Dict(1 => [0.0, 0.0])), n_samples = 2).η
    @test all(iszero, s0.η_1[s0.ID .== 1]) && !any(iszero, s0.η_1[s0.ID .!= 1])

    cv = cross_validate(dm, 2; kind = :observation, rng = Xoshiro(4))
    cres = fit_cv(
        cv, NoLimits.VEM(; n_is = 0, refine = false, optim_kwargs = (; maxiters = 20));
        constants_re = (; η = Dict(1 => [0.0, 0.0])), seen_re_mode = :conditional,
        n_mc_samples = 10, store_results = true, rng = Xoshiro(4)
    )
    @test isfinite(cres.mean_test_loglikelihood)
    for fr in cres.fold_results
        @test haskey(NoLimits.get_fit_kwargs(fr.fit_result).constants_re, :η)
    end
end

@testset "VEM: model errors propagate, discrete random effects are rejected" begin
    model = @Model begin
        @helpers begin
            vem_guard(x) = x > 1.5 ? error("vem_guard: user error") : x
        end
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5; scale = :log)
            ω = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(vem_guard(a) + η, σ)
        end
    end
    df = DataFrame(ID = repeat(1:8, inner = 3), t = repeat(0.0:2.0, 8), y = 3.0 .+ 0.1 .* randn(Xoshiro(1), 24))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    # used to be scored -Inf, so the fit silently stalled at a = 1.5
    @test_throws "vem_guard: user error" fit_model(dm, NoLimits.VEM(; n_is = 0); rng = Xoshiro(1))

    dmodel = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Poisson(2.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    ddm = DataModel(dmodel, df; primary_id = :ID, time_col = :t)
    @test_throws "VEM does not support discrete" fit_model(ddm, NoLimits.VEM())
end

# Smoke coverage on shared fixtures (few iterations; not accuracy checks).
@testset "VEM: ODE, Poisson outcome, two RE groupings, Multistart" begin
    m = NoLimits.VEM(; n_is = 50, optim_kwargs = (; maxiters = 5))
    for dm in (fx_ode_dm(), fx_pois_dm(), fx_mg_dm())
        r = fit_model(dm, m; rng = Xoshiro(1))
        @test isfinite(get_objective(r))
        @test all(isfinite, collect(get_params(r; scale = :untransformed)))
        @test length(get_result(r).eb_modes) == length(get_result(r).notes.variational_params)
    end
    ms = NoLimits.Multistart(; dists = (; a = Normal(0.2, 0.3)), n_draws_requested = 3, n_draws_used = 2)
    rm = fit_model(ms, fx_pois_dm(), m; rng = Xoshiro(2))
    @test rm isa NoLimits.MultistartFitResult
    @test length(NoLimits.get_multistart_results(rm)) == 2
    @test isfinite(get_objective(rm))
    # VEM runs are ranked by the marginal log-likelihood, BayesVEM runs by their bound
    mb(m) = NoLimits.MiniBatch(m; schedule = 1, optimizer = Optimisers.Adam(0.01))
    by_laplace = NoLimits._multistart_rank_by_laplace
    @test by_laplace(m) && by_laplace(mb(m))
    @test !by_laplace(NoLimits.BayesVEM()) && !by_laplace(mb(NoLimits.BayesVEM()))

    # a likelihood that is never finite returns the start with a warning (no box: Fminbox
    # rejects a non-finite start itself)
    df_bad = copy(fx_re_df())
    df_bad.y[1] = 1.0e200
    dm_bad = DataModel(fx_re_model(), df_bad; primary_id = :ID, time_col = :t)
    @test_logs (:warn, r"VEM: the objective never became finite") match_mode = :any fit_model(
        dm_bad, NoLimits.VEM(; n_is = 0, ignore_model_bounds = true, optim_kwargs = (; maxiters = 5));
        rng = Xoshiro(1)
    )
end

_vem_lp_bytes(d, v) = (NoLimits._logpdf_ad(d, v); @allocated NoLimits._logpdf_ad(d, v))

# Julia 1.12.7's `LowerTriangular \ x` branches on `istriu`, which made Enzyme drop the
# off-diagonal gradient at an exactly diagonal covariance (#371). `_logpdf_ad` must keep
# Distributions' value (bit for bit in two dimensions).
@testset "VEM: AD-safe MvNormal log-density" begin
    x = [0.3, -0.2]
    for Σ in ([0.3 0.0; 0.0 0.3], [0.4 0.15; 0.15 0.25])
        d = MvNormal([0.1, -0.1], Σ)
        @test NoLimits._logpdf_ad(d, x) === logpdf(d, x)
        @test NoLimits._fast_logpdf(d, x) === logpdf(d, x)
        Ω(t) = (L = [exp(t[1]) 0.0; t[2] exp(t[3])]; L * L')
        t0 = [log(sqrt(Σ[1, 1])), 0.0, log(sqrt(Σ[2, 2]))]
        g = ForwardDiff.gradient(t -> NoLimits._logpdf_ad(MvNormal(zeros(2), Ω(t)), x), t0)
        @test g ≈ ForwardDiff.gradient(t -> logpdf(MvNormal(zeros(2), Ω(t)), x), t0) rtol = 1.0e-14
        @test g[2] != 0
    end
    # scalar forward substitution up to 4 dimensions, the vector solve above (#515), a loop for Duals
    rng = Xoshiro(515)
    for n in 1:5
        A = randn(rng, n, n)
        d = MvNormal(randn(rng, n), Symmetric(A * A' + 0.5I))
        x = randn(rng, n)
        @test NoLimits._logpdf_ad(d, x) ≈ logpdf(d, x) rtol = 1.0e-14
        @test ForwardDiff.gradient(z -> NoLimits._logpdf_ad(d, z), x) ≈
            ForwardDiff.gradient(z -> logpdf(d, z), x) rtol = 1.0e-12
        n <= 4 && @test _vem_lp_bytes(d, view(x, 1:n)) == 0
        for u in (:U, :L)       # Dual covariance, both storage orders of the factor
            dt(t) = MvNormal(d.μ, Distributions.PDMats.PDMat(cholesky(Symmetric(A * A' + (0.5 + t) * I, u))))
            @test ForwardDiff.derivative(t -> NoLimits._logpdf_ad(dt(t), x), 0.0) ≈
                ForwardDiff.derivative(t -> logpdf(dt(t), x), 0.0) rtol = 1.0e-12
        end
    end
    @test NoLimits._logpdf_ad(Normal(0.0, 2.0), 0.5) === logpdf(Normal(0.0, 2.0), 0.5)
    @test_throws DimensionMismatch NoLimits._logpdf_ad(MvNormal(zeros(2), [1.0 0.0; 0.0 1.0]), [1.0])
    # the batch ELBO and the refinement integrand infer concretely, also under ForwardDiff
    # (the RE measure type is not inferred; a function barrier keeps the node loop typed)
    dm = _vem_lin_dm(Xoshiro(12); n = 4)
    cre = NoLimits._normalize_constants_re(dm, NamedTuple())
    cc = NoLimits._build_constants_cache(dm, cre)
    _, infos, _ = NoLimits._build_re_batch_infos(dm, cre)
    lc = NoLimits.build_ll_cache(dm; serialization = NoLimits.EnsembleSerial(), force_saveat = true)
    θu = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    θd = ComponentArray(ForwardDiff.Dual{Nothing, Float64, 2}.(collect(θu)), getaxes(θu))
    κ0 = NoLimits._vem_init_batch(θu, 2, :dense, dm, infos[1], cc, lc)
    for method in (NoLimits.VEM(), NoLimits.VEM(; expectation = :mc, n_samples = 8))
        dr = NoLimits._vem_draws(2, method, Xoshiro(1), κ0, :dense)
        for θx in (θu, θd)
            @test isfinite(@inferred NoLimits._vem_batch_elbo(θx, zeros(5), dr, :dense, dm, infos[1], cc, lc))
        end
    end
    x, lw = NoLimits._vem_refine_nodes(2, 0, 5.0, Xoshiro(1))
    @test isfinite(@inferred NoLimits._vem_refine_batch_ll(θu, κ0[1:2], Matrix(1.0I, 2, 2), x, lw, dm, infos[1], cc, lc))
    # loop form of the Gaussian log-joint and of the draws = the transport round trip (#643)
    base = NoLimits.build_re_measure_from_batch(infos[1], θu, cc, dm, lc)
    @test base.L isa LowerTriangular
    θre = NoLimits._symmetrize_psd_params(θu, NoLimits.get_fixed(NoLimits.get_model(dm)))
    lj(v) = NoLimits._vem_logjoint(v, base, dm, infos[1], θre, cc, lc)
    ref(v) = NoLimits._transport_logintegrand(base.L \ (v .- base.μ), base, dm, infos[1], θre, cc, lc) -
        sum(z -> log(abs(z)), diag(base.L))
    v = [0.3, -0.2]
    @test lj(v) ≈ ref(v) rtol = 1.0e-12
    @test ForwardDiff.gradient(lj, v) ≈ ForwardDiff.gradient(ref, v) rtol = 1.0e-10
    @test NoLimits._vem_loops(dm)
    for fam in (:dense, :diagonal), L in ([1.0 0.0; 0.5 2.0], [1.0 0.0; 0.0 2.0])
        @test NoLimits._vem_draw_loop([1.0, 2.0], L, [0.3, -0.4], fam) ≈
            NoLimits._vem_draw([1.0, 2.0], L, [0.3, -0.4], fam)
    end
end

# Counts RE-distribution builder runs: `_vem_tap` sits in one of two RE expressions.
const _VEM_TAP = Ref(0)
_vem_tap(x) = (_VEM_TAP[] += 1; x)
function _vem_tap_setup()
    model = @Model begin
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
        end
        @randomEffects begin
            m = RandomEffect(Normal(Main._vem_tap(μ_m), ω_m); column = :ID)
            r = RandomEffect(Normal(μ_r, ω_r); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + m * exp(-exp(r) * t), σ)
        end
    end
    df = DataFrame(ID = repeat(1:3, inner = 3), t = repeat([0.5, 1.0, 2.0], 3), y = randn(Xoshiro(1), 9))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cre = NoLimits._normalize_constants_re(dm, NamedTuple())
    cc = NoLimits._build_constants_cache(dm, cre)
    _, infos, _ = NoLimits._build_re_batch_infos(dm, cre)
    lc = NoLimits.build_ll_cache(dm; serialization = NoLimits.EnsembleSerial(), force_saveat = true)
    θu = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    return dm, infos, cc, lc, θu
end

@testset "VEM: reverse-path ELBO builds RE distributions once per evaluation (#400)" begin
    dm, infos, cc, lc, θu = _vem_tap_setup()
    for info in infos
        κ = NoLimits._vem_init_batch(θu, 2, :dense, dm, info, cc, lc)
        for m in (
                NoLimits.VEM(; n_is = 0, expectation = :mc, n_samples = 4),
                NoLimits.VEM(; n_is = 0, expectation = :mc, n_samples = 16),
                NoLimits.VEM(; n_is = 0, expectation = :quadrature),
            )
            dr = NoLimits._vem_draws(2, m, Xoshiro(3), κ, :dense)
            _VEM_TAP[] = 0
            @test isfinite(NoLimits._vem_batch_elbo_rev(θu, κ, dr, :dense, dm, info, cc, lc))
            @test _VEM_TAP[] == 1
        end
    end
end

@testset "BayesVEM: gradient, nodes and triangular roots (#734)" begin
    dm = _vem_lin_dm(Xoshiro(11); n = 4)
    @test _bv_gradient_error(dm, :dense) < 1.0e-6
    @test _bv_gradient_error(dm, :diagonal) < 1.0e-6
    for n in 1:7
        X, w = NoLimits._bv_rule(Xoshiro(1), n)
        @test sum(w) ≈ 1 && norm(X * w) < 1.0e-12 && X * Diagonal(w) * X' ≈ I
        n <= 5 && @test [sum(w .* X[i, :] .^ 2 .* X[j, :] .^ 2) for i in 1:n, j in 1:n] ≈ ones(n, n) + 2I
    end
    nd = NoLimits._bv_nodes(Xoshiro(1), 4, [2, 3], 32)
    for ξ in nd.ξ
        E = vcat(nd.ε, ξ)
        @test norm(sum(E; dims = 2)) < 1.0e-12 && E * E' ./ 32 ≈ I
    end
    # persons share a prior by their covariates: with a change point c above some x, their means agree only near z0
    kink = @Model begin
        @fixedEffects begin
            b = RealNumber(0.5; prior = Normal())
            c = RealNumber(4.0; prior = Normal(4.0, 2.0))
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(b * max(0.0, x - c), 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, 0.5)
        end
    end
    dfk = DataFrame(ID = 1:5, t = 0.0, x = [1.0, 1.0, 2.0, 3.0, 6.0], y = 0.1)
    pb, _ = _bv_problem_at(DataModel(kink, dfk; primary_id = :ID, time_col = :t), :diagonal)
    xs = [dfk.x[only(NoLimits.get_inds(info))] for info in pb.infos]
    @test length(pb.reps) == 4 && xs[pb.reps[pb.cls]] == xs
    for z in ([0.5, 4.0], [0.8, 0.5]), (k, x) in enumerate(xs)
        @test NoLimits._bv_prior(pb, pb.reps[pb.cls[k]], z, pb.caches[1], false).μ ≈ [z[1] * max(0.0, x - z[2])]
    end
    @test _bv_problem_at(dm, :diagonal)[1].reps == [1]       # one prior for all without covariates
    A = randn(Xoshiro(2), 6, 6)
    H = A * A' + I
    E = eigen(Symmetric(H))
    for L in (NoLimits._bv_inv_root(H), NoLimits._bv_lower_root(E.vectors, E.values))
        @test istril(L) && all(>(0), diag(L)) && L * L' * H ≈ I
    end
end

# BayesVEM (#734): on a random-intercept model with ω, σ held the family contains the exact
# posterior, so the bound is log p(y) and q(a), q(b) have the exact means and variances.
@testset "BayesVEM: oracle, validation, UQ, save/load, MiniBatch (#734)" begin
    dm = fx_re_prior_dm()   # a ~ Normal(0, 1), y ~ Normal(a + η, σ), η ~ Normal(0, ω)
    ω, σ, τ = 0.5, 0.3, 1.0
    cst = (; ω = ω, σ = σ)
    df = get_df(dm)
    ids = sort(unique(df.ID))
    N, n, nobs = length(ids), count(==(ids[1]), df.ID), nrow(df)
    ybar = [mean(df.y[df.ID .== i]) for i in ids]
    v = ω^2 + σ^2 / n
    mean_exact = sum(ybar) / v / (N / v + 1 / τ^2)
    var_exact = 1 / (N / v + 1 / τ^2)
    Σ = τ^2 .+ ω^2 .* (df.ID .== permutedims(df.ID)) .+ σ^2 .* I(nobs)
    lpy = logpdf(MvNormal(zeros(nobs), Symmetric(Matrix(Σ))), df.y)
    # exact posterior of x = (a, b_1, ..., b_N): precision Λ, mean mpost
    X = hcat(ones(nobs), Float64.(df.ID .== permutedims(ids)))
    Λ = Diagonal(vcat(1 / τ^2, fill(1 / ω^2, N))) + X' * X ./ σ^2
    mpost = Λ \ (X' * df.y ./ σ^2)
    sdpost = sqrt.(diag(inv(Λ)))
    fits = Dict{Any, Any}()
    for tf in (:diagonal, :dense), S in (30, 60)
        r = fit_model(dm, NoLimits.BayesVEM(; theta_family = tf, n_theta_draws = S); constants = cst, rng = Xoshiro(3))
        fits[(tf, S)] = r
        q = get_notes(r).theta_q
        sa2 = (q.scale * q.scale')[1, 1]
        @test get_method(r) isa NoLimits.BayesVEM
        @test get_converged(r)
        @test q.family === tf && q.n_theta_draws == S
        @test get_params(r; scale = :untransformed).a ≈ mean_exact rtol = 1.0e-6
        @test sa2 ≈ var_exact rtol = 1.0e-6
        @test get_notes(r).elbo ≈ lpy rtol = 1.0e-8
        @test get_objective(r) == -get_notes(r).elbo
        vd = get_variational_distributions(r)
        @test [only(x) for x in vd.mean] ≈ mpost[2:end] rtol = 1.0e-6
        @test [only(x) for x in vd.scale] ≈ sdpost[2:end] rtol = 1.0e-6
    end
    # a and log ω free (p = 2): the Jacobian of the log scale enters the bound. log p(y) by
    # quadrature over u = log ω (a integrated in closed form); dropping the Jacobian would
    # move the bound by -E_q[u] ≈ 0.9 above log p(y).
    lpy_ω(w) = logpdf(MvNormal(zeros(nobs), Symmetric(Matrix(τ^2 .+ w^2 .* (df.ID .== permutedims(df.ID)) .+ σ^2 .* I(nobs)))), df.y)
    lv = [lpy_ω(exp(u)) + logpdf(Normal(0.0, 0.5), u) for u in -8:1.0e-3:4]
    lpy2 = maximum(lv) + log(sum(exp.(lv .- maximum(lv))) * 1.0e-3)
    for tf in (:diagonal, :dense)
        rp = fit_model(dm, NoLimits.BayesVEM(; theta_family = tf, n_theta_draws = 512); constants = (; σ = σ), rng = Xoshiro(3))
        q2 = get_notes(rp).theta_q
        @test get_converged(rp)
        @test q2.mean[2] < -0.5
        @test 0 < lpy2 - get_notes(rp).elbo < 0.2
        @test (tf === :dense) == !iszero(q2.scale[2, 1])
        uq2 = compute_uq(rp; n_draws = 500, rng = Xoshiro(2))
        @test all(>(0), get_uq_estimates(uq2; as_component = false))
        @test summarize(rp, uq2) isa NoLimits.UQResultSummary
    end
    r = fits[(:diagonal, 30)]
    # all free, default draws: threaded = serial; bounds that do not hold the estimate change
    # nothing, a bound that does fixes the mean; every random effect held
    ra = fit_model(dm, NoLimits.BayesVEM(); rng = Xoshiro(3))
    @test get_converged(ra) && get_notes(ra).theta_q.n_theta_draws == 64
    rs = fit_model(dm, NoLimits.BayesVEM(); rng = Xoshiro(3), serialization = NoLimits.EnsembleSerial())
    rb = fit_model(dm, NoLimits.BayesVEM(; lb = (; a = -5.0)); rng = Xoshiro(3))
    for r2 in (rs, rb)
        @test collect(get_params(r2; scale = :transformed)) == collect(get_params(ra; scale = :transformed))
        @test get_objective(r2) === get_objective(ra)
    end
    rb = fit_model(dm, NoLimits.BayesVEM(; lb = (; a = 0.5)); rng = Xoshiro(3))
    @test get_converged(rb) && get_params(rb; scale = :untransformed).a ≈ 0.5
    rc = fit_model(dm, NoLimits.BayesVEM(); constants_re = (; η = Dict(i => 0.1 for i in ids)), rng = Xoshiro(3))
    @test get_converged(rc) && isempty(get_notes(rc).variational_params)

    # q(θ) draws, chain UQ, summaries; no likelihood
    d = sample_posterior(r; n_draws = 4000, rng = Xoshiro(1), return_names = true)
    @test d.names == ["a"]
    @test mean(d.draws) ≈ mean_exact atol = 5 * sqrt(var_exact / 4000)
    @test var(d.draws) ≈ var_exact rtol = 0.1
    @test uq_family(get_method(r)) === :chain
    uq = compute_uq(r; n_draws = 2000, rng = Xoshiro(2))
    @test get_uq_backend(uq) === :chain
    @test only(get_uq_estimates(uq; as_component = false)) ≈ mean_exact atol = 5 * sqrt(var_exact / 2000)
    @test summarize(r).inference === :bayesian
    @test summarize(r, uq) isa NoLimits.UQResultSummary
    @test_throws r"not defined for BayesVEM fits" get_loglikelihood(r)
    @test !isempty(get_random_effects(r))

    # q(b) of a Gaussian batch stored on the standardized scale, as in a model that also has
    # non-Gaussian random effects, gives the same draws
    qz = [(mean = q.mean ./ ω, scale = q.scale ./ ω, space = :standardized) for q in get_notes(r).variational_params]
    rz = NoLimits.build_fit_result(
        dm, get_method(r), get_params(r; scale = :untransformed); kind = :frequentist_re,
        objective = get_objective(r), eb_modes = get_result(r).eb_modes,
        notes = merge(get_notes(r), (; variational_params = qz))
    )
    b_draws(x) = sample_random_effects(x; n_samples = 3, rng = Xoshiro(1)).η.η_1
    @test b_draws(rz) ≈ b_draws(r)

    # save/load keeps q(θ), q(b) and chain UQ
    path = joinpath(mktempdir(), "bayesvem.jld2")
    save_fit(path, r)
    r2 = load_fit(path; dm = dm)
    @test collect(get_params(r2; scale = :transformed)) == collect(get_params(r; scale = :transformed))
    @test get_notes(r2).theta_q.scale == get_notes(r).theta_q.scale
    @test get_variational_distributions(r2) == get_variational_distributions(r)
    @test uq_family(get_method(r2)) === :chain
    @test get_uq_estimates(compute_uq(r2; n_draws = 2000, rng = Xoshiro(2))) == get_uq_estimates(uq)

    # importance weights against the exact posterior (a alone, and with the held log ω as lpy2)
    imp(x; seed = 1, n = 4000, kw...) = compute_uq(x; method = :importance, n_draws = n, rng = Xoshiro(seed), kw...)
    ui = imp(r)
    di = get_uq_diagnostics(ui)
    ai = get_uq_draws(ui)
    @test get_uq_backend(ui) === :importance
    @test di.accepted && di.khat < 0.7 && di.rounds in 1:3
    @test first(di.random_effect_draws) >= 4
    @test only(get_uq_estimates(ui; as_component = false)) ≈ mean_exact atol = 4 * sqrt(var_exact / di.ess)
    @test var(ai) ≈ var_exact rtol = 4 * sqrt(2 / di.ess)
    @test di.log_evidence ≈ lpy atol = 4 * di.log_evidence_se + 1.0e-3
    rω = fit_model(dm, NoLimits.BayesVEM(); constants = (; σ = σ), rng = Xoshiro(3))
    dω = get_uq_diagnostics(imp(rω))
    @test dω.accepted
    @test dω.log_evidence ≈ lpy2 atol = 4 * dω.log_evidence_se + 1.0e-3
    @test summarize(r, ui) isa NoLimits.UQResultSummary
    @test summarize(r, ui).inference === :bayesian
    # same seed, same draws: serial, threaded and after save/load
    for x in (imp(r; serialization = NoLimits.EnsembleSerial()), imp(r; serialization = NoLimits.EnsembleThreads()), imp(r2))
        @test get_uq_draws(x) == ai
        @test get_uq_diagnostics(x).log_evidence == di.log_evidence
    end
    # the evidence is not below the bound: non-Gaussian random effect, every effect held
    for x in (fit_model(fx_npf_dm(), NoLimits.BayesVEM(); rng = Xoshiro(3)), rc)
        dx = get_uq_diagnostics(imp(x))
        @test get_notes(x).elbo <= dx.log_evidence + 4 * dx.log_evidence_se
    end
    # too few draws to judge the weights
    ux = @test_logs (:warn, r"not reliable.*MCMC.*mcmc_refit") match_mode = :any imp(r; n = 20)
    @test !get_uq_diagnostics(ux).accepted
    @test_throws r"needs a BayesVEM fit" imp(fx_laplace())
    dfw = copy(df)
    dfw.w = [i == ids[1] ? 2.0 : 1.0 for i in dfw.ID]
    dmw = DataModel(fx_re_prior_model(), dfw; primary_id = :ID, time_col = :t, weights = :w)
    rw = fit_model(dmw, NoLimits.BayesVEM(); constants = cst, rng = Xoshiro(3))
    @test_throws ArgumentError imp(rw)

    # validation
    @test_throws r"n_theta_draws must be at least" fit_model(dm, NoLimits.BayesVEM(; theta_family = :dense, n_theta_draws = 2); constants = (; σ = σ), rng = Xoshiro(3))
    @test_throws r"requires priors on all free fixed effects" fit_model(fx_re_dm(), NoLimits.BayesVEM())
    @test_throws r"penalty" fit_model(dm, NoLimits.BayesVEM(); constants = cst, penalty = (; a = 1.0))
    @test_throws r"extra_objective" fit_model(dm, NoLimits.BayesVEM(); constants = cst, extra_objective = θ -> 0.0)
    @test_throws ArgumentError NoLimits.BayesVEM(; refine = true)
    @test_throws ArgumentError NoLimits.BayesVEM(; family = PlanarFlowFamily(1))
    @test_throws r"n_theta_draws" NoLimits.BayesVEM(; n_theta_draws = 1)

    # an Optimisers.jl rule takes new draws in every step (the default for many coordinates)
    rf = fit_model(dm, NoLimits.BayesVEM(; n_theta_draws = 512); constants = (; σ = σ), rng = Xoshiro(3))
    rd = fit_model(
        dm, NoLimits.BayesVEM(; optimizer = NoLimits._BVDecay(Optimisers.Adam(0.1), 500), optim_kwargs = (; maxiters = 500));
        constants = (; σ = σ), rng = Xoshiro(3)
    )
    qf, qd = get_notes(rf).theta_q, get_notes(rd).theta_q
    @test get_converged(rd) && get_notes(rd).iterations_joint == 500 && qd.n_theta_draws == 512
    @test maximum(abs.(qd.mean .- qf.mean) ./ sqrt.(diag(qf.scale * qf.scale'))) < 0.05
    @test qd.scale ≈ qf.scale rtol = 0.05
    @test get_notes(rd).elbo ≈ get_notes(rf).elbo atol = 0.05

    # a callback that returns true ends the fit, not only the current round
    calls = Ref(0)
    rs = fit_model(
        dm, NoLimits.BayesVEM(; optim_kwargs = (; maxiters = 100, callback = (_, _) -> (calls[] += 1) >= 3));
        constants = cst, rng = Xoshiro(3)
    )
    @test !get_converged(rs) && calls[] <= 5

    # MiniBatch: the schedule and optimizer reach the joint stage
    mb = NoLimits.MiniBatch(NoLimits.BayesVEM(); schedule = 3, optimizer = Optimisers.Adam(0.01), optim_kwargs = (; maxiters = 5))
    rmb = fit_model(dm, mb; constants = cst, rng = Xoshiro(3))
    @test get_method(rmb) isa NoLimits.BayesVEM
    @test isfinite(get_objective(rmb))
end

# More than _BV_DENSE_MAX = 50 free coordinates (exact curvature in the first round of the start and
# then rarely) and fewer individuals than coordinates, also from a start hundreds of posterior sds
# away (scale = 30). q is still the exact posterior of a linear Gaussian model.
@testset "BayesVEM: many fixed effects (#734)" begin
    model = @Model begin
        @fixedEffects begin
            β = RealVector(zeros(52); prior = MvNormal(zeros(52), Matrix(900.0I, 52, 52)))
        end
        @covariates begin
            t = Covariate()
            x = CovariateVector([Symbol(:x, j) for j in 1:52])
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(sum(β .* x) + η, 0.5)
        end
    end
    rng = Xoshiro(4)
    ids = repeat(1:40, inner = 4)
    X = randn(rng, 160, 52)
    df = DataFrame(X, [Symbol(:x, j) for j in 1:52])
    df.ID = ids
    df.t = repeat(0.0:3.0, 40)
    V = Matrix(0.25I, 160, 160) .+ 0.25 .* (ids .== ids')
    S = inv(X' * (V \ X) + I / 900)
    for (scale, maxit) in ((1.0, 50), (30.0, 1000))
        df.y = X * (scale .* randn(rng, 52)) .+ 0.5 .* randn(rng, 40)[ids] .+ 0.5 .* randn(rng, 160)
        r = fit_model(DataModel(model, df; primary_id = :ID, time_col = :t), NoLimits.BayesVEM(); rng = Xoshiro(1))
        q = get_notes(r).theta_q
        @test get_converged(r) && q.family === :dense && get_notes(r).iterations_start < maxit
        @test q.mean ≈ S * (X' * (V \ df.y)) rtol = 1.0e-3
        @test q.scale * q.scale' ≈ S rtol = 1.0e-3
        @test get_notes(r).elbo ≈ logpdf(MvNormal(zeros(160), Symmetric(V + 900 * X * X')), df.y) atol = 1.0e-3
    end
end

# q(z) is Gaussian. Next to the edge of a prior it shrinks until its draws miss the edge, in all parameters.
@testset "BayesVEM warns near the edge of a prior" begin
    fe = @fixedEffects begin
        a = RealNumber(0.5, prior = Exponential(1.0))
        u = RealNumber(0.5, lower = 0.0, upper = 1.0)          # gets the prior Uniform(0, 1)
        ω = RealNumber(0.5, scale = :log, prior = Uniform(0.1, 3.0))
        v = RealVector([0.5, 0.5], prior = [Normal(), truncated(Normal(), 0.0, Inf)])
        σ = RealNumber(0.5, scale = :log, prior = LogNormal())
        p = RealNumber(0.5, scale = :logit, prior = Beta(2.0, 2.0))
        w = RealVector([0.5, 0.5], prior = product_distribution(Exponential(1.0), Normal()))
        m = RealVector([0.5, 0.5], prior = MvLogNormal([0.0, 0.0], [1.0 0.0; 0.0 1.0]))
        Ω = RealDiagonalMatrix([0.5, 0.5], prior = [Uniform(0.0, 1.0), LogNormal()])
        Ψ = RealPSDMatrix([0.5 0.0; 0.0 0.5], prior = InverseWishart(4.0, [1.0 0.0; 0.0 1.0]))
        q = ProbabilityVector([0.5, 0.5], prior = [Uniform(0.0, 0.8), Uniform(0.0, 1.0)])
    end
    θt = NoLimits.get_θ0_transformed(fe)
    θu_of(z) = NoLimits.get_inverse_transform(fe)(ComponentArray(z, getaxes(θt)))
    near(sd) = NoLimits._bv_at_support_edge(fe, NoLimits.get_names(fe), θu_of, collect(θt), Diagonal(fill(sd, length(θt))))
    @test near(0.5) == [:a, :u, :ω, :v_2, :w_1, :m_1, :m_2, :Ω_1, :q_1]
    @test near(0.2) == [:a, :u, :v_2, :w_1, :m_1, :m_2, :Ω_1]
    @test isempty(near(0.1))

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0, prior = Normal(0.0, 2.0))
            b = RealNumber(0.5, prior = Exponential(1.0))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + b * t, 0.6)
        end
    end
    df = DataFrame(ID = repeat(1:12; inner = 3), t = repeat(0.0:2.0, 12))
    e = repeat(0.5 .* randn(Xoshiro(3), 12); inner = 3) .+ 0.6 .* randn(Xoshiro(4), 36)
    V = Symmetric(0.36I + 0.25 .* (df.ID .== df.ID'))
    fit(b) = (df.y = 1.0 .+ b .* df.t .+ e; fit_model(DataModel(model, df; primary_id = :ID, time_col = :t), NoLimits.BayesVEM(); rng = Xoshiro(1)))
    logs, _ = Test.collect_test_logs(() -> fit(2.0))
    @test !any(l -> occursin("prior of", string(l.message)), logs)
    r = @test_logs (:warn, r"prior of b ends less than") match_mode = :any fit(0.2)
    # the importance weights that the warning names give the exact posterior of b
    g = 0.0:0.002:1.5
    lp = [logpdf(MvNormal(x .* df.t, Symmetric(V .+ 4.0)), df.y) - x for x in g]
    w = exp.(lp .- maximum(lp)) ./ sum(exp.(lp .- maximum(lp)))
    m = sum(w .* g)
    s = sqrt(sum(w .* (g .- m) .^ 2))
    b = get_uq_draws(compute_uq(r; method = :importance, n_draws = 4000, rng = Xoshiro(1)))[:, 2]
    @test abs(mean(b) - m) < 0.1 * s
    @test std(b) ≈ s rtol = 0.1
end

# An individual whose random effects are all held is part of the θ-only density, which several
# threads evaluate. An infusion changes the likelihood cache during a solve (nonlinear right-hand
# side: no closed form), so every thread needs its own cache.
@testset "BayesVEM: held individuals with an infusion, threaded = serial (#734)" begin
    model = @Model begin
        @fixedEffects begin
            lk = RealNumber(-1.0; prior = Normal(-1.0, 1.0))
            σ = RealNumber(0.2; scale = :log, prior = LogNormal(log(0.2), 1.0))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(lk, 0.3); column = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ -exp(η) * x1 * x1 / (1 + x1)
        end
        @initialDE begin
            x1 = 0.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:8; inner = 4), t = repeat([0.0, 1.0, 2.0, 4.0], 8),
        EVID = repeat([1, 0, 0, 0], 8), AMT = repeat([10.0, 0.0, 0.0, 0.0], 8),
        RATE = repeat([5.0, 0.0, 0.0, 0.0], 8), CMT = 1,
        y = repeat([missing, 4.1, 6.7, 3.4], 8) .+ 0.2 .* randn(Xoshiro(1), 32)
    )
    dm = DataModel(
        model, df; primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    r1, r2 = map((NoLimits.EnsembleSerial(), NoLimits.EnsembleThreads())) do ser
        fit_model(
            dm, NoLimits.BayesVEM(); constants_re = (; η = Dict(i => -1.0 for i in 1:6)),
            rng = Xoshiro(3), serialization = ser
        )
    end
    @test get_converged(r1) && get_objective(r1) === get_objective(r2)
    @test get_notes(r1).theta_q.mean == get_notes(r2).theta_q.mean
    # the threads of the importance weights take different draws of θ, so they evaluate the same
    # individual at the same time: no two slots of the likelihood cache may share buffers
    u1, u2 = map((NoLimits.EnsembleSerial(), NoLimits.EnsembleThreads())) do ser
        compute_uq(r1; method = :importance, n_draws = 400, rng = Xoshiro(5), serialization = ser)
    end
    @test get_uq_draws(u1) == get_uq_draws(u2)
    @test get_uq_diagnostics(u1).log_evidence === get_uq_diagnostics(u2).log_evidence
end

# Opt-in like enzyme_compat_proxy_tests.jl: Enzyme is not a test dependency. One outer
# testset, last in the file: a failure is reported without skipping other testsets.
if get(ENV, "NOLIMITS_TEST_ENZYME", "false") == "true" && VERSION >= v"1.12.5" &&
        Base.find_package("Enzyme") !== nothing
    using Enzyme
    using Lux
    @testset "VEM: Enzyme reverse mode (opt-in)" begin
        ad = NoLimits.Optimization.AutoEnzyme(;
            mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
            function_annotation = Enzyme.Duplicated
        )
        @testset "batch ELBO gradient at the exact start (zero Ω off-diagonal)" begin
            # #371: on Julia 1.12.7 the Ω₂₁ entry came back 0 (ForwardDiff: -1.39)
            DI = NoLimits.Optimization.OptimizationBase.DifferentiationInterface
            dm = _vem_lin_dm(Xoshiro(11))
            fe = NoLimits.get_fixed(NoLimits.get_model(dm))
            θ0t = NoLimits.get_transform(fe)(NoLimits.get_θ0_untransformed(fe))
            axs = NoLimits.ComponentArrays.getaxes(θ0t)
            x0 = Vector{Float64}(NoLimits.ComponentArrays.getdata(θ0t))
            @test x0[5] == 0.0
            itr = NoLimits.get_inverse_transform(fe)
            # the fit's type-stable assembly (a ComponentArray over a view slowed Enzyme down)
            θu_of(x) = itr(NoLimits._merge_free_into_full(x0, collect(eachindex(x0)), x, axs))
            cre = NoLimits._normalize_constants_re(dm, NamedTuple())
            cc = NoLimits._build_constants_cache(dm, cre)
            _, infos, _ = NoLimits._build_re_batch_infos(dm, cre)
            lc = NoLimits.build_ll_cache(dm; serialization = NoLimits.EnsembleSerial(), force_saveat = true)
            p = length(x0)
            z0 = vcat(x0, zeros(NoLimits._vem_nkappa(2, :dense)))
            method = NoLimits.VEM(; n_is = 0)
            for info in infos[1:10]
                κi = NoLimits._vem_init_batch(θu_of(x0), 2, :dense, dm, info, cc, lc)
                dr = NoLimits._vem_draws(2, method, Xoshiro(3), κi, :dense)
                f = z -> NoLimits._vem_batch_elbo_rev(
                    θu_of(view(z, 1:p)), view(z, (p + 1):length(z)), dr, :dense, dm, info, cc, lc
                )
                gf = ForwardDiff.gradient(f, z0)
                ge = DI.gradient(f, ad, z0)
                @test gf[5] != 0
                @test isapprox(ge, gf; rtol = 1.0e-10, atol = 1.0e-10)
            end
        end
        @testset "fit matches ForwardDiff" begin
            dm = _vem_lin_dm(Xoshiro(11))
            rf = fit_model(dm, NoLimits.VEM(; n_is = 0); rng = Xoshiro(3))
            re = fit_model(dm, NoLimits.VEM(; n_is = 0, adtype = ad); rng = Xoshiro(3))
            @test get_method(re).adtype === ad
            @test collect(get_params(re; scale = :transformed)) ≈
                collect(get_params(rf; scale = :transformed)) rtol = 1.0e-6
            @test get_iterations(re) == get_iterations(rf)
            # per-batch reverse passes are threaded and reduced in batch order
            rs = fit_model(
                dm, NoLimits.VEM(; n_is = 0, adtype = ad); rng = Xoshiro(3),
                serialization = NoLimits.EnsembleSerial()
            )
            @test collect(get_params(rs; scale = :transformed)) ==
                collect(get_params(re; scale = :transformed))
            @test get_objective(rs) == get_objective(re)
            # MiniBatch: the minibatch enters the reverse pass as constant contexts
            import Optimisers
            mbv(adt) = NoLimits.MiniBatch(
                NoLimits.VEM(; n_is = 0, refine = false, adtype = adt); schedule = 10,
                optimizer = Optimisers.Adam(0.05), optim_kwargs = (; maxiters = 20)
            )
            rmf = fit_model(dm, mbv(NoLimits.Optimization.AutoForwardDiff()); rng = Xoshiro(3))
            rme = fit_model(dm, mbv(ad); rng = Xoshiro(3))
            @test collect(get_params(rme; scale = :transformed)) ≈
                collect(get_params(rmf; scale = :transformed)) rtol = 1.0e-6
        end
        @testset "BayesVEM fit matches ForwardDiff (#734)" begin
            dm = fx_re_prior_dm()
            cst = (; ω = 0.5, σ = 0.3)
            rf = fit_model(dm, NoLimits.BayesVEM(); constants = cst, rng = Xoshiro(3))
            re = fit_model(dm, NoLimits.BayesVEM(; adtype = ad); constants = cst, rng = Xoshiro(3))
            @test collect(get_params(re; scale = :transformed)) ≈
                collect(get_params(rf; scale = :transformed)) rtol = 1.0e-6
            @test get_notes(re).theta_q.scale ≈ get_notes(rf).theta_q.scale rtol = 1.0e-6
        end
        @testset "theta context inside the reverse pass (#400)" begin
            DI = NoLimits.Optimization.OptimizationBase.DifferentiationInterface
            dm, infos, cc, lc, θu = _vem_tap_setup()
            fe = NoLimits.get_fixed(NoLimits.get_model(dm))
            θ0t = NoLimits.get_transform(fe)(θu)
            axs = NoLimits.ComponentArrays.getaxes(θ0t)
            x0 = Vector{Float64}(NoLimits.ComponentArrays.getdata(θ0t))
            itr = NoLimits.get_inverse_transform(fe)
            θu_of(x) = itr(NoLimits._merge_free_into_full(x0, collect(eachindex(x0)), x, axs))
            p = length(x0)
            for info in infos
                κ = NoLimits._vem_init_batch(θu, 2, :dense, dm, info, cc, lc)
                dr = NoLimits._vem_draws(2, NoLimits.VEM(; n_is = 0, expectation = :quadrature), Xoshiro(3), κ, :dense)
                f = z -> NoLimits._vem_batch_elbo_rev(
                    θu_of(view(z, 1:p)), view(z, (p + 1):length(z)), dr, :dense, dm, info, cc, lc
                )
                z0 = vcat(x0, κ)
                @test isapprox(DI.gradient(f, ad, z0), ForwardDiff.gradient(f, z0); rtol = 1.0e-10, atol = 1.0e-10)
            end
        end
        @testset "planar-flow family" begin
            dm = _vem_lin_dm(Xoshiro(11))
            fam = PlanarFlowFamily(1)
            rf = fit_model(dm, NoLimits.VEM(; family = fam, n_is = 0); rng = Xoshiro(3))
            re = fit_model(dm, NoLimits.VEM(; family = fam, n_is = 0, adtype = ad); rng = Xoshiro(3))
            @test collect(get_params(re; scale = :transformed)) ≈
                collect(get_params(rf; scale = :transformed)) rtol = 1.0e-4
        end
        @testset "constants_re: fixed level checked once" begin
            # a batch with free and fixed levels (site A fixed): the reverse-path ELBO
            # leaves the fixed level's support check to the θ-only terms, as the ForwardDiff path does
            for c in (NamedTuple(), (; η_site = Dict(:A => 0.3)))
                ef, ee = (
                    get_result(
                            fit_model(fx_mg_dm(), _vem_frozen(; adtype = a); constants_re = c, rng = Xoshiro(3))
                        ).notes.elbo for a in (NoLimits.Optimization.AutoForwardDiff(), ad)
                )
                @test ee ≈ ef rtol = 1.0e-10
                rf = fit_model(fx_mg_dm(), NoLimits.VEM(; n_is = 0); constants_re = c, rng = Xoshiro(3))
                re = fit_model(fx_mg_dm(), NoLimits.VEM(; n_is = 0, adtype = ad); constants_re = c, rng = Xoshiro(3))
                @test collect(get_params(re; scale = :transformed)) ≈
                    collect(get_params(rf; scale = :transformed)) rtol = 1.0e-6
            end
        end
        @testset "image decoder with element-wise missing pixels (#719)" begin
            dec = Lux.Chain(Lux.Dense(3 => 6, tanh), Lux.Dense(6 => 16))
            model = @Model begin
                @fixedEffects begin
                    σ = RealNumber(0.5; scale = :log)
                    Ω = RealDiagonalMatrix([1.0, 1.0])
                    ζ = NNParameters(dec; function_name = :D, calculate_se = false, seed = 1)
                end
                @covariates begin
                    t = Covariate()
                end
                @randomEffects begin
                    z = RandomEffect(MvNormal(zeros(2), LinearAlgebra.Diagonal(Ω)); column = :ID)
                end
                @formulas begin
                    img ~ MvNormal(D(vcat(z, t), ζ), σ^2 * I)
                end
            end
            rng = Xoshiro(719)
            df = DataFrame(ID = repeat(1:4, inner = 3), t = repeat(1.0:3, 4))
            df.img = [Union{Missing, Float64}[(sin.(range(0, 3; length = 16)) .+ 0.2 .* randn(rng, 16))...] for _ in 1:12]
            for r in (1, 5, 9)
                df.img[r][[2, 7, 11]] .= missing
            end
            dm = DataModel(model, df; primary_id = :ID, time_col = :t)
            vem(a) = NoLimits.VEM(; n_is = 0, adtype = a, optim_kwargs = (; maxiters = 5))
            rf = fit_model(dm, vem(NoLimits.Optimization.AutoForwardDiff()); rng = Xoshiro(3))
            re = fit_model(dm, vem(ad); rng = Xoshiro(3))
            @test collect(get_params(re; scale = :transformed)) ≈
                collect(get_params(rf; scale = :transformed)) rtol = 1.0e-6
        end
    end
end

@testset "VEM: no refinement at the kink of a Laplace random effect" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            b = RealNumber(1.0)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            s = RandomEffect(Distributions.Laplace(b, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + s * t, σ)
        end
    end
    n, rng = 15, Xoshiro(101)
    df = DataFrame(ID = repeat(1:n; inner = 4), t = repeat([0.5, 1.0, 1.5, 2.0], n))
    df.y = 0.5 .+ repeat(rand(rng, Distributions.Laplace(1.0, 0.4), n); inner = 4) .* df.t .+ randn(rng, 4n)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"has a kink") match_mode = :any fit_model(dm, NoLimits.VEM(); rng = Xoshiro(1), serialization = _SER)
    θ = get_params(res; scale = :untransformed)
    # reference: trapezoidal rule with a node at the kink
    h = 0.005
    nll = -sum(groupby(df, :ID)) do g
        log(h * sum(pdf(Distributions.Laplace(θ.b, θ.ω), s) * prod(pdf.(Normal.(θ.a .+ s .* g.t, θ.σ), g.y)) for s in θ.b .+ (-1500:1500) .* h))
    end
    @test get_objective(res) ≈ nll atol = 0.05      # the refinement ended at ω = 0.0008, 87 below it
    @test θ.ω ≈ 0.4978 rtol = 0.05                  # maximum of the closed-form likelihood
end

@testset "VEM: a failed check of the quadrature rule is not a converged fit" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], [4.0 0.0; 0.0 4.0]); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + sin(3 * η[1]) * exp(η[2]) + t * η[1], σ)      # far from normal in η
        end
    end
    rng = Xoshiro(2)
    η = 2 .* randn(rng, 16, 2)
    df = DataFrame(ID = repeat(1:16; inner = 3), t = repeat(0.0:2.0, 16))
    df.y = [0.5 + sin(3 * η[i, 1]) * exp(η[i, 2]) + t * η[i, 1] for (i, t) in zip(df.ID, df.t)] .+ 0.3 .* randn(rng, 48)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"rule is not accurate") match_mode = :any fit_model(
        dm, NoLimits.VEM(); constants = (; σ = 0.3), rng = Xoshiro(1), serialization = _SER
    )
    rc = NoLimits.get_notes(res).rule_check
    @test abs(rc.loglikelihood_finer - rc.loglikelihood) > 0.5
    @test !NoLimits.get_converged(res)
    @test NoLimits.get_notes(res).not_converged == ["the quadrature rule is not accurate at the estimate"]
end
