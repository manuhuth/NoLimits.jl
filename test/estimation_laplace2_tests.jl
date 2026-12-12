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
@testset "Laplace serial == threaded with dynamic covariates (#115)" begin
    # Dynamic-covariate interpolants and a DE signal read per-individual state that the
    # threaded path must not share across tasks.
    if Threads.nthreads() < 2
        @info "skipped: needs Threads.nthreads() > 1"
        @test true
        return
    end
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            α = RealNumber(0.2)
            ω = RealNumber(0.4; scale = :log)
            σ = RealNumber(0.3; scale = :log)
            σ2 = RealNumber(0.1; scale = :log)
        end
        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = LinearInterpolation)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @DifferentialEquation begin
            s(t) = x1 / (1 + x1)
            D(x1) ~ -k * x1 + α * w(t)
        end
        @initialDE begin
            x1 = exp(η)
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
            y2 ~ Normal(s(t), σ2)
        end
    end
    rng = MersenneTwister(4)
    rows = NamedTuple[]
    for i in 1:8
        η = 0.3 * randn(rng)
        for tt in 0.0:0.5:2.0
            x = exp(η - 0.4 * tt)
            obs = tt > 0.0
            push!(
                rows,
                (;
                    ID = "id_$i", t = tt, w = 0.5 + rand(rng),
                    y = obs ? x + 0.2 * randn(rng) : missing,
                    y2 = obs ? x / (1 + x) + 0.05 * randn(rng) : missing,
                )
            )
        end
    end
    dm = DataModel(model, DataFrame(rows); primary_id = :ID, time_col = :t)
    method = NoLimits.Laplace(; optim_kwargs = (maxiters = 3,))
    obj(ser) = NoLimits.get_objective(
        fit_model(dm, method; serialization = ser, rng = MersenneTwister(99))
    )
    o_serial = obj(EnsembleSerial())
    @test isapprox(obj(EnsembleThreads()), o_serial; rtol = 1.0e-10)
end

@testset "Laplace fit with BlackBoxOptim requires bounds" begin
    # Bespoke: needs free params with no finite bounds so BBO errors without lb/ub.
    bbo_model = @Model begin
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
    dm = DataModel(
        bbo_model,
        DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, 0.0, -0.1]);
        primary_id = :ID, time_col = :t
    )
    @test_throws ErrorException fit_model(
        dm,
        NoLimits.Laplace(;
            optimizer = OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(), optim_kwargs = (maxiters = 2,)
        )
    )
    lb, ub = default_bounds_from_start(dm; margin = 1.0)
    res = fit_model(
        dm,
        NoLimits.Laplace(;
            optimizer = OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited(), optim_kwargs = (maxiters = 2,), lb = lb, ub = ub
        )
    )
    @test res.summary.converged isa Bool
end

@testset "Laplace multistart options" begin
    lap = NoLimits.Laplace()
    @test lap.multistart.n == 50 && lap.multistart.k == 10 &&
        lap.multistart.sampling == :lhs
    @test fit_model(
        fx_re_dm(),
        NoLimits.Laplace(;
            optim_kwargs = (maxiters = 2,),
            multistart_n = 2, multistart_k = 2, multistart_grad_tol = 0.0
        ),
        rng = MersenneTwister(1)
    ) isa FitResult

    # multistart_progress (#443): bar output only, results bit-identical
    @test !NoLimits.LaplaceMultistartOptions(2, 2, 0.0, 1, :lhs).progress
    dm = fx_re_dm()
    kw = (; optim_kwargs = (maxiters = 2,), multistart_n = 2, multistart_k = 2, multistart_grad_tol = 0.0)
    capture(f) = mktemp() do path, io
        r = redirect_stderr(f, io)
        flush(io)
        return r, read(path, String)
    end
    for M in (NoLimits.Laplace, NoLimits.FOCEI), ser in (EnsembleSerial(), EnsembleThreads())
        off = fit_model(dm, M(; kw...); rng = MersenneTwister(1), serialization = ser)
        on, txt = capture(
            () -> fit_model(
                dm, M(; kw..., multistart_progress = true); rng = MersenneTwister(1), serialization = ser
            )
        )
        @test NoLimits.get_objective(on) == NoLimits.get_objective(off)
        @test NoLimits.get_params(on; scale = :transformed) == NoLimits.get_params(off; scale = :transformed)
        @test occursin("EBE multistart", txt) && occursin("batches multistarted", txt)
    end
    # bar only where a multistart ran: none with default settings or multistart_n = 0
    _, txt = capture(() -> fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,), multistart_progress = true)))
    @test !occursin("EBE multistart", txt)
    r0, txt = capture(() -> fit_model(dm, NoLimits.Laplace(; kw..., multistart_n = 0, multistart_progress = true)))
    @test r0 isa FitResult && !occursin("EBE multistart", txt)
    ws = NoLimits.AcceptedWarmStarts(; initial_multistart = true, n_draw = 4, n_local = 1)
    _, txt = capture(
        () -> fit_model(dm, NoLimits.Laplace(; kw..., multistart_progress = true, warm_starts = ws))
    )
    @test occursin("accepted iterate", txt)
end

const _LAPLACE_OUTCOME_MODEL = @Model begin
    @fixedEffects begin
        b0 = RealNumber(1.0)
        sh = RealNumber(0.5, scale = :log)
        ω = RealNumber(0.7, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, ω); column = :ID)
    end
    @formulas begin
        y ~ Distributions.Laplace(b0 + η - 0.2 * t, sh)
    end
end

@testset "Distributions.Laplace outcome: warning and Fisher-scaled quadrature (#468)" begin
    rng = Xoshiro(468)
    n_id, n_obs = 8, 5
    ids = repeat(1:n_id, inner = n_obs)
    ts = repeat(0.0:(n_obs - 1), n_id)
    η = 0.7 .* randn(rng, n_id)
    y = [rand(rng, Distributions.Laplace(1.0 + η[i] - 0.2 * t, 0.5)) for (i, t) in zip(ids, ts)]
    dm = DataModel(
        _LAPLACE_OUTCOME_MODEL, DataFrame(ID = ids, t = ts, y = y);
        primary_id = :ID, time_col = :t
    )
    # #628: Laplace takes the Fisher-information curvature for this outcome, so the warning of
    # #468 (exact Hessian, "can grow without bound") no longer applies to it
    logs, _ = Test.collect_test_logs(min_level = Base.CoreLogging.Warn) do
        fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 1,)))
    end
    @test !any(l -> occursin("Distributions.Laplace", string(l.message)), logs)
    # value and gradient are those of FOCEI, in the fit objective and in the primitives
    θ0 = NoLimits.get_params(dm; scale = :untransformed)
    vF, gF = NoLimits.objective_and_gradient(NoLimits.FOCEI(), dm, θ0)
    vL, gL = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ0)
    vG, gG = NoLimits.laplace_marginal_gradient(dm, θ0)
    @test vL ≈ vF rtol = 1.0e-10
    @test vG ≈ vF rtol = 1.0e-10
    @test NoLimits.laplace_marginal(dm, θ0) ≈ vF rtol = 1.0e-10
    @test collect(gL) ≈ collect(gF) rtol = 1.0e-8
    @test collect(gG) ≈ collect(gF) rtol = 1.0e-8
    bs, infos, cc, _, _ = NoLimits._empirical_bayes_batches(dm, θ0)
    rb = [NoLimits.laplace_marginal_gradient(dm, θ0, infos[i], bs[i]; const_cache = cc) for i in eachindex(infos)]
    @test sum(first, rb) ≈ vF rtol = 1.0e-8
    @test collect(sum(last, rb)) ≈ collect(gF) rtol = 1.0e-6
    # the log-determinant gradient without the trace form, on the same curvature
    _, gT = NoLimits.objective_and_gradient(NoLimits.Laplace(; use_trace_logdet_grad = false), dm, θ0)
    @test collect(gT) ≈ collect(gF) rtol = 1.0e-8
    # the exact Hessian is kept next to an outcome family without closed-form Fisher information
    @test NoLimits._nonsmooth_class([Normal(), Distributions.Laplace()]) == 1
    @test NoLimits._nonsmooth_class([Weibull(), Distributions.Laplace()]) == 2
    @test NoLimits._nonsmooth_class([Normal(), Weibull()]) == 0
    frozen = (; optimizer = Optimisers.Adam(0.0), optim_kwargs = (; maxiters = 1))
    res = fit_model(dm, NoLimits.FOCEI(; frozen...))
    θ = NoLimits.get_params(res; scale = :untransformed)
    grid = range(-8.0, 8.0; length = 40_001)
    brute = sum(1:n_id) do i
        sel = ids .== i
        lv = [
            sum(logpdf.(Distributions.Laplace.(θ.b0 .+ x .- 0.2 .* ts[sel], θ.sh), y[sel])) +
                logpdf(Normal(0.0, θ.ω), x) for x in grid
        ]
        m = maximum(lv)
        m + log(sum(exp.(lv .- m)) * step(grid))
    end
    @test get_marginal_likelihood(res; level = 9) ≈ brute atol = 0.5
end

# A prediction that is nonlinear in η, and a second outcome whose family has no closed-form
# Fisher information.
const _LAPLACE_OUTCOME_MODEL4 = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        s = RealNumber(0.3, scale = :log)
        ω = RealNumber(0.4, scale = :log)
        k = RealNumber(2.0, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, ω); column = :ID)
    end
    @formulas begin
        y ~ Distributions.Laplace(a * exp(η) * t, s)
        z ~ Weibull(k, a * exp(η))
    end
end

@testset "Laplace curvature at a kink of a Distributions.Laplace outcome (#628)" begin
    rng = Xoshiro(628)
    df = DataFrame(ID = String[], t = Float64[], y = Float64[], z = Union{Missing, Float64}[])
    for i in 1:8
        e = 0.4 * randn(rng)
        for t in (1.0, 2.0, 3.0)
            push!(df, ("i$i", t, exp(e) * t + rand(rng, Distributions.Laplace(0.0, 0.3)), missing))
        end
    end
    dm = DataModel(_LAPLACE_OUTCOME_MODEL4, df; primary_id = :ID, time_col = :t)
    θ = ComponentArray(a = 1.0, s = 0.3, ω = 0.4, k = 2.0)
    obj(m, x) = NoLimits.objective_and_gradient(m, dm, ComponentArray(x, getaxes(θ)))[1]
    x0 = collect(θ)
    # every mode is on a kink. The exact Hessian there is one-sided, on the side that the sign
    # of a residual of about 1e-15 picks: the value moved by up to 0.75 between these points
    v = [obj(NoLimits.Laplace(), x0 .+ [i * 1.0e-6, 0.0, 0.0, 0.0]) for i in 0:20]
    @test maximum(abs, diff(v)) < 1.0e-4
    # the two inner solves end within about 1e-9 of the same kink
    @test v[1] ≈ obj(NoLimits.FOCEI(), x0) rtol = 1.0e-8
    # wide fixed step, as in the edge-and-kink testset (#597): the inner solve leaves noise of
    # about 1e-8 in the value
    fdm = central_fdm(5, 1; adapt = 0, factor = 1.0e8, max_range = 1.0e-3)
    _, g = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ)
    @test collect(g)[1:3] ≈ FiniteDifferences.grad(fdm, x -> obj(NoLimits.Laplace(), x), x0)[1][1:3] rtol = 1.0e-4
    # z observed: no Fisher information for the batch, so the exact Hessian stays, with a warning
    dfz = copy(df)
    dfz.z = [rand(rng, Weibull(2.0, 1.0)) for _ in 1:nrow(df)]
    dmz = DataModel(_LAPLACE_OUTCOME_MODEL4, dfz; primary_id = :ID, time_col = :t)
    bs, infos, cc, _, cache = NoLimits._empirical_bayes_batches(dmz, θ)
    llc = cache isa AbstractVector ? cache[1] : cache
    exact = NoLimits._ExactHess()
    @test all(i -> NoLimits._batch_hmode(exact, dmz, infos[i], θ, bs[i], cc, llc) === exact, eachindex(infos))
    @test_logs (:warn, r"no closed-form Fisher information") NoLimits._warn_nonsmooth_fallback(
        dmz, infos, θ, cc, llc, "Laplace"
    )
    bs, infos, cc, _, cache = NoLimits._empirical_bayes_batches(dm, θ)
    llc = cache isa AbstractVector ? cache[1] : cache
    @test all(i -> NoLimits._batch_hmode(exact, dm, infos[i], θ, bs[i], cc, llc) === NoLimits._FOCEIHess(true), eachindex(infos))
    @test_logs NoLimits._warn_nonsmooth_fallback(dm, infos, θ, cc, llc, "Laplace")

    # #665: GHQuadrature scales the rule of such a batch by the same curvature. With the exact
    # Hessian the value moved by up to 0.70 between these points
    gq(x) = NoLimits.ghq_marginal(dm, ComponentArray(x, getaxes(θ)); level = 3)
    v = [gq(x0 .+ [i * 1.0e-6, 0.0, 0.0, 0.0]) for i in 0:20]
    @test maximum(abs, diff(v)) < 1.0e-4
    vq, gQ = NoLimits.objective_and_gradient(NoLimits.GHQuadrature(level = 3), dm, θ)
    @test vq ≈ v[1] rtol = 1.0e-10
    # the gradient is that of the value: the modes carry the partials of a mode held on its
    # kinks, and the scale is the Fisher curvature at the dual θ
    gA = ForwardDiff.gradient(gq, x0)
    @test collect(gQ) ≈ gA rtol = 1.0e-8
    for h in (1.0e-4, 1.0e-5, 1.0e-6)
        gF = [(gq(x0 .+ h .* (1:4 .== j)) - gq(x0 .- h .* (1:4 .== j))) / 2h for j in 1:3]
        @test gA[1:3] ≈ gF rtol = 1.0e-4
    end
    # second derivatives (the Wald Hessian of a GHQuadrature fit differentiates through the rule)
    gg(x) = ForwardDiff.gradient(gq, x)[1:3]
    HF = hcat([(gg(x0 .+ 1.0e-4 .* (1:4 .== j)) .- gg(x0 .- 1.0e-4 .* (1:4 .== j))) ./ 2.0e-4 for j in 1:3]...)
    @test ForwardDiff.hessian(gq, x0)[1:3, 1:3] ≈ HF rtol = 1.0e-4
    # no warning for these batches; the mixed batch keeps the exact Hessian, with the warning
    @test_logs NoLimits._ghq_warn_nonsmooth(dm, infos, θ, cc, llc)
    bz, infz, ccz, _, cache = NoLimits._empirical_bayes_batches(dmz, θ)
    lz = cache isa AbstractVector ? cache[1] : cache
    @test_logs (:warn, r"GHQuadrature: .* no closed-form Fisher information") NoLimits._ghq_warn_nonsmooth(
        dmz, infz, θ, ccz, lz
    )
    # level 1 is the Laplace approximation, value and gradient, in both kinds of batch (the
    # same modes on both sides: the side of the exact Hessian at a kink is set by rounding)
    for (d, b, inf, c, l) in ((dm, bs, infos, cc, llc), (dmz, bz, infz, ccz, lz))
        q1(x) = sum(i -> NoLimits._ghq_batch_ll(d, inf[i], ComponentArray(x, getaxes(θ)), c, l, 1, b[i]), eachindex(inf))
        rb = [NoLimits.laplace_marginal_gradient(d, θ, inf[i], b[i]; const_cache = c) for i in eachindex(inf)]
        @test q1(x0) ≈ sum(first, rb) rtol = 1.0e-10
        @test ForwardDiff.gradient(q1, x0) ≈ collect(sum(last, rb)) rtol = 1.0e-6
    end

    # #670: both estimates are where the mode of one individual moves onto or off a zero
    # residual, so the gradient of the objective jumps there in `a` (not in `s` and `ω`). Wald
    # names it with either Hessian backend; their standard errors of `a` differ by a factor of 8
    for (m, hbs) in ((NoLimits.Laplace(), (:auto,)), (NoLimits.GHQuadrature(level = 3), (:forwarddiff, :fd_gradient)))
        res = fit_model(dm, m; constants = (; k = 2.0))
        for hb in hbs
            uq = @test_logs (:warn, r"gradient of the objective jumps at the estimate in parameter\(s\) a,") match_mode = :any NoLimits.compute_uq(
                res; hessian_backend = hb
            )
            @test NoLimits.get_uq_diagnostics(uq).at_kink == [:a]
        end
    end
end

# Two random effects: the mode of an individual lies on one or two kinks.
const _LAPLACE_OUTCOME_MODEL2 = @Model begin
    @fixedEffects begin
        a = RealNumber(2.0)
        β = RealNumber(-0.3)
        s = RealNumber(0.4, scale = :log)
        ω1 = RealNumber(0.8, scale = :log)
        ω2 = RealNumber(0.3, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η1 = RandomEffect(Normal(0.0, ω1); column = :ID)
        η2 = RandomEffect(Normal(0.0, ω2); column = :ID)
    end
    @formulas begin
        y ~ Distributions.Laplace(a + η1 + (β + η2) * t, s)
    end
end

# Nested random effects (site, individual): a site batch is block-arrow structured.
const _LAPLACE_OUTCOME_MODEL3 = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        β = RealNumber(-0.2)
        s = RealNumber(0.4, scale = :log)
        ωs = RealNumber(0.5, scale = :log)
        ωi = RealNumber(0.6, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        ηs = RandomEffect(Normal(0.0, ωs); column = :SITE)
        ηi = RandomEffect(Normal(0.0, ωi); column = :ID)
    end
    @formulas begin
        y ~ Distributions.Laplace(a + ηs + ηi + β * t, s)
    end
end

@testset "Outer gradient with EB modes at a kink of a Laplace outcome (#510)" begin
    fdm = central_fdm(5, 1; max_range = 1.0e-4)
    # scalar random effect: every mode at a kink is fully pinned
    rng = Xoshiro(468)
    n_id, n_obs = 8, 5
    ids = repeat(1:n_id, inner = n_obs)
    ts = repeat(0.0:(n_obs - 1), n_id)
    η = 0.7 .* randn(rng, n_id)
    y = [rand(rng, Distributions.Laplace(1.0 + η[i] - 0.2 * t, 0.5)) for (i, t) in zip(ids, ts)]
    dm = DataModel(
        _LAPLACE_OUTCOME_MODEL, DataFrame(ID = ids, t = ts, y = y);
        primary_id = :ID, time_col = :t
    )
    θ = NoLimits.get_params(dm; scale = :untransformed)
    for m in (NoLimits.FOCEI(), NoLimits.FOCE(), NoLimits.Laplace())
        _, g = NoLimits.objective_and_gradient(m, dm, θ)
        obj(x) = NoLimits.objective_and_gradient(m, dm, ComponentArray(x, getaxes(θ)))[1]
        @test collect(g) ≈ FiniteDifferences.grad(fdm, obj, collect(θ))[1] rtol = 1.0e-7
    end
    # post-fit EBE check: a mode at a kink is judged on its active set, where the gradient
    # of log f is not zero
    inner = NoLimits._resolve_inner_options(NoLimits.FOCEI().inner, dm)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; force_saveat = true)
    ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
    NoLimits._laplace_get_bstar!(
        ebe, dm, infos, θ, cc, llc; optimizer = inner.optimizer, optim_kwargs = inner.kwargs,
        adtype = inner.adtype, grad_tol = inner.grad_tol, serialization = NoLimits.EnsembleSerial()
    )
    bs = ebe.bstar_cache.b_star
    @test count(i -> NoLimits._kink_active_set(dm, infos[i], θ, bs[i], cc, llc)[2] !== nothing, eachindex(infos)) >= 4
    @test maximum(NoLimits._ebe_grad_norms(ebe, dm, infos, θ, cc, llc)) < 1.0e-6
    @test_logs NoLimits._warn_ebe_grad_tol(ebe, dm, infos, θ, cc, llc, inner.grad_tol)
    # the mode of individual 1 moved onto the kink of another of its observations
    sel = findall(==(1), ids)
    r = y[sel] .- (θ.b0 .- 0.2 .* ts[sel])
    bs[1] = [r[argmax(abs.(r .- bs[1][1]))]]
    @test NoLimits._ebe_grad_norms(ebe, dm, infos, θ, cc, llc)[1] > 1
    @test_logs (:warn, r"EBE gradient tolerance") NoLimits._warn_ebe_grad_tol(
        ebe, dm, infos, θ, cc, llc, inner.grad_tol
    )

    # two random effects: active sets of size 1 (a free direction remains) and 2
    rng = Xoshiro(510)
    n_id, n_obs = 8, 6
    ids = repeat(1:n_id, inner = n_obs)
    ts = repeat([0.0, 0.5, 1.0, 1.5, 2.5, 4.0], n_id)
    e1 = 0.8 .* randn(rng, n_id)
    e2 = 0.3 .* randn(rng, n_id)
    y = [rand(rng, Distributions.Laplace(2.0 + e1[i] + (-0.3 + e2[i]) * t, 0.4)) for (i, t) in zip(ids, ts)]
    dm = DataModel(
        _LAPLACE_OUTCOME_MODEL2, DataFrame(ID = ids, t = ts, y = y);
        primary_id = :ID, time_col = :t
    )
    θ = NoLimits.get_params(dm; scale = :untransformed)
    method = NoLimits.FOCEI()
    inner = NoLimits._resolve_inner_options(method.inner, dm)
    ms = NoLimits._resolve_multistart_options(method.multistart, inner)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; force_saveat = true)
    nb = length(infos)
    mkcache() = NoLimits._LaplaceCache(
        nothing,
        NoLimits._LaplaceBStarCache([Float64[] for _ in 1:nb], falses(nb)),
        NoLimits._LaplaceGradCache(
            [Float64[] for _ in 1:nb], fill(NaN, nb), [Float64[] for _ in 1:nb], falses(nb)
        ),
        NoLimits._init_laplace_ad_cache(nb),
        NoLimits._init_laplace_hess_cache(Float64, nb)
    )
    og(x) = NoLimits._laplace_objective_and_grad(
        dm, infos, ComponentArray(x, getaxes(θ)), cc, llc, mkcache();
        inner = inner, hessian = method.hessian, cache_opts = method.cache, multistart = ms,
        rng = Xoshiro(0), serialization = NoLimits.EnsembleSerial(),
        hmode = NoLimits._FOCEIHess(true)
    )
    x0 = collect(θ)
    _, g, bstars = og(x0)
    sizes = map(eachindex(infos)) do i
        ks = NoLimits._kink_active_set(dm, infos[i], θ, bstars[i], cc, llc)[2]
        ks === nothing ? 0 : length(ks.sel)
    end
    @test 1 in sizes && 2 in sizes
    @test collect(g) ≈ FiniteDifferences.grad(fdm, x -> og(x)[1], x0)[1] rtol = 1.0e-7
    # Dual θ: the mode carries the active-set partials
    gu(x) = collect(og(x)[2])
    @test ForwardDiff.jacobian(gu, x0) ≈ FiniteDifferences.jacobian(fdm, gu, x0)[1] rtol = 1.0e-6

    # a batch without a nonsmooth outcome is not inspected again
    dmn = fx_re_dm()
    _, infos_n, cc_n = NoLimits._build_re_batch_infos(dmn, NamedTuple())
    @test NoLimits._kink_active_set(
        dmn, infos_n[1], NoLimits.get_params(dmn; scale = :untransformed),
        zeros(NoLimits.get_n_b(infos_n[1])), cc_n, NoLimits.build_ll_cache(dmn; force_saveat = true)
    ) == (Int8(0), nothing)

    # structured (block-arrow) batches with active kinks: the per-individual path gives the
    # gradient of the dense one
    rng = Xoshiro(511)
    nsite, nper, nobs = 2, 4, 4
    ids = repeat(1:(nsite * nper), inner = nobs)
    sites = (ids .- 1) .÷ nper .+ 1
    ts = repeat(collect(0.0:(nobs - 1)), nsite * nper)
    es, ei = 0.5 .* randn(rng, nsite), 0.6 .* randn(rng, nsite * nper)
    y = [rand(rng, Distributions.Laplace(1.0 + es[sites[r]] + ei[ids[r]] - 0.2 * ts[r], 0.4)) for r in eachindex(ids)]
    dm = DataModel(
        _LAPLACE_OUTCOME_MODEL3, DataFrame(ID = ids, SITE = sites, t = ts, y = y);
        primary_id = :ID, time_col = :t
    )
    θ = NoLimits.get_params(dm; scale = :untransformed)
    inner = NoLimits._resolve_inner_options(NoLimits.FOCEI().inner, dm)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; force_saveat = true)
    ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
    bs = NoLimits._laplace_get_bstar!(
        ebe, dm, infos, θ, cc, llc; optimizer = inner.optimizer, optim_kwargs = inner.kwargs,
        adtype = inner.adtype, grad_tol = inner.grad_tol, serialization = NoLimits.EnsembleSerial()
    )
    for bi in eachindex(infos), hm in (NoLimits._FOCEIHess(true), NoLimits._ExactHess())
        st = NoLimits._ba_structure(dm, infos[bi], cc)
        ks = NoLimits._kink_active_set(dm, infos[bi], θ, bs[bi], cc, llc)[2]
        @test st !== nothing && ks !== nothing
        rs = NoLimits._ba_grad_batch(st, dm, θ, bs[bi], cc, llc, nothing, bi; hmode = hm, kink = ks)
        rd = NoLimits._laplace_grad_batch(dm, infos[bi], θ, bs[bi], cc, llc, nothing, bi; hmode = hm)
        @test rs.logf ≈ rd.logf rtol = 1.0e-12
        @test collect(rs.grad) ≈ collect(rd.grad) rtol = 1.0e-8
    end
end

const _LAPLACE_OUTCOME_EDGE_MODEL = @Model begin
    @fixedEffects begin
        μ = RealNumber(0.8)
        ω = RealNumber(0.6, scale = :log)
        bL = RealNumber(0.25, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(truncated(Normal(0.0, ω), 0.0, Inf); column = :ID)
    end
    @formulas begin
        y ~ Distributions.Laplace(μ + η, bL)
    end
end

# Modes of the fit's inner solve with the edge handling on: arguments of `_ebe_grad_norms`.
function _edge_ebe_state(dm, θ)
    inner = NoLimits._resolve_inner_options(NoLimits.Laplace().inner, dm)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; force_saveat = true)
    ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
    NoLimits._laplace_get_bstar!(
        ebe, dm, infos, θ, cc, llc; optimizer = inner.optimizer, optim_kwargs = inner.kwargs,
        adtype = inner.adtype, grad_tol = inner.grad_tol,
        serialization = NoLimits.EnsembleSerial(), edge = true
    )
    return (ebe, dm, infos, θ, cc, llc), inner.grad_tol
end

@testset "Outer gradient at kink modes near a support edge (#597)" begin
    # every mode on a kink, within 1.5 SD of the edge of its truncated prior
    rng = Xoshiro(515)
    df = DataFrame(ID = String[], t = Float64[], y = Float64[])
    for i in 1:8
        e = 0.3 + 0.6 * rand(rng)
        for j in 1:4
            push!(df, ("p$i", Float64(j), 0.8 + e + rand(rng, Distributions.Laplace(0.0, 0.25))))
        end
    end
    dm = DataModel(_LAPLACE_OUTCOME_EDGE_MODEL, df; primary_id = :ID, time_col = :t)
    θ = ComponentArray(μ = 0.8, ω = 0.6, bL = 0.25)
    x0 = collect(θ)
    fdm = central_fdm(5, 1; max_range = 1.0e-4)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        _, g = NoLimits.objective_and_gradient(m, dm, θ)
        obj(x) = NoLimits.objective_and_gradient(m, dm, ComponentArray(x, getaxes(θ)))[1]
        @test collect(g) ≈ FiniteDifferences.grad(fdm, obj, x0)[1] rtol = 1.0e-6
    end
    # Dual θ: the mode carries the active-set partials
    gu(x) = collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, ComponentArray(x, getaxes(θ)))[2])
    @test ForwardDiff.jacobian(gu, x0) ≈ FiniteDifferences.jacobian(fdm, gu, x0)[1] rtol = 1.0e-5
    # method-developer API, batch form
    _, g1 = NoLimits.laplace_marginal_gradient(dm, θ)
    lm(x) = NoLimits.laplace_marginal(dm, ComponentArray(x, getaxes(θ)))
    @test collect(g1) ≈ FiniteDifferences.grad(fdm, lm, x0)[1] rtol = 1.0e-6
    # GHQuadrature scales such a batch in the reference space by the exact Hessian (#665)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    @test_logs (:warn, r"bounded-support random effect") NoLimits._ghq_warn_nonsmooth(
        dm, infos, θ, cc, NoLimits.build_ll_cache(dm; force_saveat = true)
    )
    # post-fit EBE check: a bounded random effect does not switch off the kink check (#510)
    st, tol = _edge_ebe_state(dm, θ)
    bs = st[1].bstar_cache.b_star
    @test st[1].edge
    @test maximum(NoLimits._ebe_grad_norms(st...)) < 1.0e-6
    @test_logs NoLimits._warn_ebe_grad_tol(st..., tol)
    # a mode on another kink, away from the edge: the warning does not name the edge
    r = df.y[df.ID .== "p1"] .- θ.μ
    bs[1] = [maximum(r)]
    @test NoLimits._ebe_grad_norms(st...)[1] > 1
    @test_logs (:warn, r"treat the marginal-likelihood approximation with care\.$") NoLimits._warn_ebe_grad_tol(st..., tol)
    # a mode left at the edge where the slope points inward: the warning names the edge
    bs[1] = [NoLimits._edge_inside(0.0, -1)]
    @test NoLimits._ebe_grad_norms(st...)[1] > 1
    @test_logs (:warn, r"Random effect\(s\) η have bounded support") NoLimits._warn_ebe_grad_tol(st..., tol)
end

# A bounded intercept and a free slope: a mode can be held on the edge and on a kink at once.
const _LAPLACE_OUTCOME_EDGE_MODEL2 = @Model begin
    @fixedEffects begin
        μ = RealNumber(0.8)
        ω = RealNumber(0.6, scale = :log)
        τ = RealNumber(0.5, scale = :log)
        bL = RealNumber(0.25, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(truncated(Normal(0.0, ω), 0.0, Inf); column = :ID)
        κ = RandomEffect(Normal(0.0, τ); column = :ID)
    end
    @formulas begin
        y ~ Distributions.Laplace(μ + η + κ * t, bL)
    end
end

@testset "Outer gradient with an active edge and a kink in one batch (#597)" begin
    # subjects 1-4 lie below μ: η is held on its edge while κ sits on a kink
    rng = Xoshiro(597)
    df = DataFrame(ID = String[], t = Float64[], y = Float64[])
    for i in 1:8
        e = i <= 4 ? -0.6 : 0.3 + 0.5 * rand(rng)
        k = 0.3 * randn(rng)
        for tj in (0.0, 0.5, 1.0, 1.5)
            push!(df, ("p$i", tj, 0.8 + e + k * tj + rand(rng, Distributions.Laplace(0.0, 0.1))))
        end
    end
    dm = DataModel(_LAPLACE_OUTCOME_EDGE_MODEL2, df; primary_id = :ID, time_col = :t)
    θ = ComponentArray(μ = 0.8, ω = 0.6, τ = 0.5, bL = 0.25)
    x0 = collect(θ)
    bstars, infos, cc, _, cache = NoLimits._empirical_bayes_batches(dm, θ)
    llc = cache isa AbstractVector ? cache[1] : cache
    both = count(eachindex(infos)) do i
        co = NoLimits._edge_coords(dm, infos[i], θ, bstars[i], llc)
        co !== nothing && any(co[3]) &&
            NoLimits._kink_active_set(dm, infos[i], θ, bstars[i], cc, llc)[2] !== nothing
    end
    @test both >= 2
    # the inner solve ends within about 1e-9 of a kink, which leaves noise of about 1e-8 in
    # the value: a fixed wide step keeps it out of the differences
    fdm = central_fdm(5, 1; adapt = 0, factor = 1.0e8, max_range = 1.0e-3)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        _, g = NoLimits.objective_and_gradient(m, dm, θ)
        obj(x) = NoLimits.objective_and_gradient(m, dm, ComponentArray(x, getaxes(θ)))[1]
        @test collect(g) ≈ FiniteDifferences.grad(fdm, obj, x0)[1] rtol = 1.0e-4
    end
    gu(x) = collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, ComponentArray(x, getaxes(θ)))[2])
    @test ForwardDiff.jacobian(gu, x0) ≈ FiniteDifferences.jacobian(fdm, gu, x0)[1] rtol = 1.0e-4
    # post-fit EBE check on the held edges and the active kinks together (#510)
    st, tol = _edge_ebe_state(dm, θ)
    bs = st[1].bstar_cache.b_star
    @test maximum(NoLimits._ebe_grad_norms(st...)) < 1.0e-5
    k = findfirst(eachindex(infos)) do i
        co = NoLimits._edge_coords(dm, infos[i], θ, bs[i], llc)
        any(co[3]) && NoLimits._edge_kink_set(dm, infos[i], θ, bs[i], cc, llc, i, nothing, co) !== nothing
    end
    @test k !== nothing
    # κ moved onto the kink of another observation, η still held on the edge
    κs = [(y - θ.μ) / t for (y, t) in zip(df.y[df.ID .== "p$k"], df.t[df.ID .== "p$k"]) if t > 0]
    bs[k] = [bs[k][1], κs[argmax(abs.(κs .- bs[k][2]))]]
    @test NoLimits._ebe_grad_norms(st...)[k] > 1.0e-2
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
        # second-order optimizer: the Hessian is supplied (FD of the exact gradient), so
        # NoAD works and the optimum matches the LBFGS one
        ref, fn = map((ctor(), ctor(optimizer = OptimizationOptimJL.Newton(), adtype = SciMLBase.NoAD(), ignore_model_bounds = true))) do m
            fit_model(fx_re_dm(), m; serialization = SciMLBase.EnsembleSerial())
        end
        @test NoLimits.get_params(fn; scale = :transformed) ≈
            NoLimits.get_params(ref; scale = :transformed) rtol = 1.0e-6
    end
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
