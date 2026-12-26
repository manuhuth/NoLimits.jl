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

@testset "Second search after a mode that is improbable under the prior" begin
    # exp(η) * (2 - exp(η)) = y has two solutions. The prior mean -0.1 is closer to the upper
    # one but lies on the slope towards the lower one, where the first search ends. `z` only
    # gives a fit something to estimate.
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(-0.1)
            ω = RealNumber(0.2, scale = :log)
            σ = RealNumber(0.05, scale = :log)
            b = RealNumber(0.0)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η) * (2 - exp(η)), σ)
            z ~ Normal(b, 1.0)
        end
    end
    ys, z = (0.58, 0.4), [0.3, 0.9, 1.1, 1.7]
    dm = DataModel(
        model, DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = repeat(collect(ys); inner = 2), z = z);
        primary_id = :ID, time_col = :t
    )
    # reference on a grid: the highest mode, and the integral at b = mean(z)
    logf(η, y) = 2 * logpdf(Normal(exp(η) * (2 - exp(η)), 0.05), y) + logpdf(Normal(-0.1, 0.2), η)
    grid = -3:1.0e-4:3
    best = [grid[argmax(logf.(grid, y))] for y in ys]
    nll = -sum(y -> log(sum(η -> exp(logf(η, y)), grid) * step(grid)), ys) - sum(logpdf.(Normal(1.0, 1.0), z))
    θ = (; μ = -0.1, ω = 0.2, σ = 0.05)
    modes(r) = sort(only.(NoLimits.get_eb_modes(NoLimits.get_result(r))))   # in the order of the batches
    for M in (NoLimits.Laplace, NoLimits.FOCEI)
        at(; kw...) = fit_model(dm, M(; kw...); constants = (; θ..., b = 1.0))   # no optimizer
        @test all(<(-0.9), modes(at(; multistart_n = 0, multistart_k = 0)))
        r = at()
        @test modes(r) ≈ best atol = 1.0e-3
        @test NoLimits.get_objective(r) ≈ nll atol = 0.05
        @test NoLimits.evaluate_objective(dm, M(); theta = (; θ..., b = 1.0)) ≈ nll atol = 0.05
        @test NoLimits.get_marginal_likelihood(r) ≈ -nll atol = 0.05
        # a fit tracks the lower solutions, finds the modes at the end and goes on from there
        r = fit_model(dm, M(); constants = θ)
        @test NoLimits.get_converged(r)
        @test modes(r) ≈ best atol = 1.0e-3
        @test NoLimits.get_objective(r) ≈ nll atol = 0.05
    end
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

@testset "draws of the random effects next to a Distributions.Laplace outcome" begin
    # the Hessian at the mode lacks the outcome, so draws with it would have the SD of the prior
    rng = Xoshiro(4)
    df = DataFrame(ID = repeat(["a", "b"]; inner = 20), t = repeat(0.0:19.0, 2))
    df.y = [1.0 + (id == "a" ? 0.8 : -0.5) - 0.2 * t + rand(rng, Distributions.Laplace(0.0, 0.5)) for (id, t) in zip(df.ID, df.t)]
    dm = DataModel(_LAPLACE_OUTCOME_MODEL, df; primary_id = :ID, time_col = :t)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        res = fit_model(dm, m; constants = (; b0 = 1.0, sh = 0.5, ω = 0.7))
        s = sample_random_effects(res; n_samples = 2000, rng = Xoshiro(5)).η
        for id in ("a", "b")
            r = df.y[df.ID .== id] .- 1.0 .+ 0.2 .* (0.0:19.0)
            x = -3.0:0.001:3.0
            l = [logpdf(Normal(0.0, 0.7), e) + sum(v -> logpdf(Distributions.Laplace(e, 0.5), v), r) for e in x]
            p = exp.(l .- maximum(l)) ./ sum(exp, l .- maximum(l))
            exact = sqrt(sum(p .* x .^ 2) - sum(p .* x)^2)
            v = s[s.ID .== id, end]
            sd = sqrt(sum(abs2, v .- sum(v) / length(v)) / length(v))
            @test sd ≈ inv(sqrt(20 / 0.5^2 + 1 / 0.7^2)) rtol = 0.1
            @test 0.6 < sd / exact < 1.6
        end
    end
end

# DE models take tr(A⁻¹ ∂H) from one pass per column of A⁻¹ = VV' (`_onepass_dir_kernel`): the
# same gradient as differentiating the log-determinant directly.
@testset "Laplace gradient of a DE model with two random effects per batch" begin
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            v = RealNumber(1.2; scale = :log)
            ω = RealVector([0.3, 0.4]; scale = [:log, :log])
            σ = RealNumber(0.2; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Diagonal(ω .^ 2)); column = :ID)
        end
        @DifferentialEquation begin
            D(x) ~ -k * exp(η[1]) * x
        end
        @initialDE begin
            x = 2.0 / (v * exp(η[2]))
        end
        @formulas begin
            y ~ Normal(x(t), σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:2; inner = 4), t = repeat([0.0, 1.0, 2.0, 4.0], 2),
        y = [1.9, 1.1, 0.5, 0.2, 1.3, 1.0, 0.8, 0.4]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_params(dm; scale = :untransformed)
    f, g = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ)
    fT, gT = NoLimits.objective_and_gradient(NoLimits.Laplace(; use_trace_logdet_grad = false), dm, θ)
    @test f ≈ fT rtol = 1.0e-12
    @test collect(g) ≈ collect(gT) rtol = 1.0e-8

    # the exact Hessian needs all of ∂H, not its trace alone (#737)
    rng = Xoshiro(1)
    df = DataFrame(ID = repeat(1:20; inner = 5), t = repeat([0.0, 0.5, 1.0, 2.0, 4.0], 20))
    e = 0.3 .* randn(rng, 2, 20)
    df.y = [2 / (1.2 * exp(e[2, i])) * exp(-0.5 * exp(e[1, i]) * t) + 0.1 * randn(rng) for (i, t) in zip(df.ID, df.t)]
    res = fit_model(DataModel(model, df; primary_id = :ID, time_col = :t), NoLimits.Laplace())
    uq, uq_fd = map((:auto, :fd_gradient)) do hessian_backend
        compute_uq(res; method = :wald, hessian_backend, n_draws = 10, rng = Xoshiro(1))
    end
    @test get_uq_diagnostics(uq).hessian_backend == :ad_gradient
    @test get_uq_vcov(uq; scale = :transformed) ≈ get_uq_vcov(uq_fd; scale = :transformed) rtol = 1.0e-3

    # the same through the ODE solver
    m_num = set_solver_config(model; closed_form = :off, kwargs = (; abstol = 1.0e-12, reltol = 1.0e-12))
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    res_num = NoLimits.build_fit_result(
        DataModel(m_num, df; primary_id = :ID, time_col = :t), NoLimits.Laplace(), θ̂; objective = 1.0
    )
    V(r; kw...) = get_uq_vcov(compute_uq(r; method = :wald, n_draws = 2, rng = Xoshiro(1), kw...); scale = :transformed)
    for kw in ((;), (; vcov = :sandwich), (; penalty = (; k = 30.0)), (; constants = (; σ = θ̂.σ)))
        @test V(res_num; kw...) ≈ V(res; kw...) rtol = 1.0e-5
        @test V(res_num; kw...) ≈ V(res_num; kw..., hessian_backend = :fd_gradient) rtol = 1.0e-3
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
    # so it is for the density inside another distribution, which has no such information
    L = Distributions.Laplace()
    for d in (
            censored(L; lower = 0.0), truncated(L; lower = 0.0), MixtureModel([Normal(), L], [0.5, 0.5]),
            product_distribution([L, L]),
        )
        @test NoLimits._nonsmooth_class([Normal(), d]) == 2
    end
    @test NoLimits._nonsmooth_class([truncated(Normal(); lower = 0.0), censored(Normal(); lower = 0.0)]) == 0
    model_c = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            s = RealNumber(0.5, scale = :log)
            ω = RealNumber(0.7, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ censored(Distributions.Laplace(a + η - 0.2 * t, s); lower = 0.0)
        end
    end
    dm_c = DataModel(model_c, DataFrame(ID = ids, t = ts, y = max.(y, 0.0)); primary_id = :ID, time_col = :t)
    for m in (NoLimits.Laplace(; optim_kwargs = (; maxiters = 1)), NoLimits.GHQuadrature(; level = 3, optim_kwargs = (; maxiters = 1)))
        @test_logs (:warn, r"no closed-form Fisher information.*Use SAEM or MCEM") match_mode = :any fit_model(dm_c, m)
    end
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
    # a scale that is invalid at the start does not throw: the fit moves the start later
    @test_logs NoLimits._ghq_warn_nonsmooth(dm, infos, ComponentArray(θ; ω = -0.4), cc, llc)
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

@testset "EBE gradient check of block-arrow batches is scaled by the curvature" begin
    dm = fx_mg_dm()
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; force_saveat = true)
    θ = copy(NoLimits.get_params(dm; scale = :untransformed))
    θ.σ = 1.0e-3       # precise outcomes: a rounding step in b changes the gradient by far more
    tol = 1.0e-8
    for m in (NoLimits.FOCEI(), NoLimits.Laplace())
        inner = NoLimits._resolve_inner_options(m.inner, dm)
        ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
        bs = NoLimits._laplace_get_bstar!(
            ebe, dm, infos, θ, cc, llc; optimizer = inner.optimizer, optim_kwargs = inner.kwargs,
            adtype = inner.adtype, grad_tol = inner.grad_tol, serialization = NoLimits.EnsembleSerial()
        )
        @test all(bi -> NoLimits._ba_get(ebe, bi, infos[bi]) !== nothing, eachindex(infos))
        hmode = m isa NoLimits.FOCEI ? NoLimits._FOCEIHess(true) : NoLimits._ExactHess()
        norms(tol) = NoLimits._ebe_grad_norms(ebe, dm, infos, θ, cc, llc; hmode, tol)
        check() = NoLimits._warn_ebe_grad_tol(ebe, dm, infos, θ, cc, llc, tol; hmode)
        shift(δ) = foreach(i -> bs[i] = bs[i] .+ δ, eachindex(bs))
        shift(5.0e-11)
        @test maximum(norms(Inf)) > 100 * tol > maximum(norms(100 * tol))
        @test_logs check()
        shift(1.0e-5)      # a wrong mode still counts
        @test_logs (:warn, r"EBE gradient tolerance") check()
    end
end

# The generic chart density of a Normal random effect doubled the time to compile nested derivatives.
@testset "the log chart compiles for log-normal random effects only" begin
    fx_laplace()
    m = which(NoLimits._logpdf_alr, Tuple{Any, Any})
    @test !any(mi -> Base.unwrap_unionall(mi.specTypes).parameters[2] <: Normal, Base.specializations(m))
    @test NoLimits._logpdf_log(LogNormal(0.2, 0.5), [0.3]) ≈ logpdf(Normal(0.2, 0.5), 0.3)
    @test_throws ArgumentError NoLimits._logpdf_log(Normal(), [0.3])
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
