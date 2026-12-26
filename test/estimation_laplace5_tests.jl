using Test
using DataFrames
using NoLimits
using FiniteDifferences
using ForwardDiff
using Distributions
using ComponentArrays
using LinearAlgebra
using Random
using SciMLBase

@testset "singular curvature of additive edge random effects (#598, #618)" begin
    # log f depends on η1 + η2 only and the Exponential log densities are linear: -H is
    # exactly singular, and the value was -Inf. Reference: the density of η1 + η2 is
    # (exp(-x/s1) - exp(-x/s2)) / (s1 - s2)
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.7)
            s1 = RealNumber(0.5, scale = :log)
            s2 = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.35, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η1 = RandomEffect(Exponential(s1); column = :ID)
            η2 = RandomEffect(Exponential(s2); column = :ID)
        end
        @formulas begin
            y ~ Normal(μ + η1 + η2, σ)
        end
    end
    rng = Xoshiro(4242)
    df = DataFrame(ID = String[], t = Float64[], y = Float64[])
    seff = (0.2, 0.2, 0.6, 0.6, 0.6, 0.0, 0.0, 0.0)
    for i in 1:8, j in 1:2
        push!(df, ("i$i", Float64(j), 0.7 + seff[i] + 0.3 * rand(rng) + 0.35 * randn(rng)))
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ(σ) = ComponentArray(μ = 0.7, s1 = 0.5, s2 = 0.3, σ = σ)
    function exact((μ, s1, s2, σ))
        half(y, s) = (m = sum(y) / 2 - μ - σ^2 / 2s; -m / s - σ^2 / 4s^2 + logcdf(Normal(), m * sqrt(2) / σ))
        return sum(groupby(df, :ID)) do g
            z = g.y
            # exp(-x/s) times the likelihood is a Gaussian in x with the shifted mean m
            lk = -log(2π * σ^2) - sum(abs2, z .- sum(z) / 2) / 2σ^2 + log(π * σ^2) / 2
            lk - log(s1 - s2) + log(exp(half(z, s1)) - exp(half(z, s2)))
        end
    end
    for σ in (0.31, 0.34, 0.35, 0.38), m in (NoLimits.Laplace(), NoLimits.FOCEI()),
            ser in (SciMLBase.EnsembleSerial(), SciMLBase.EnsembleThreads())
        v, g = NoLimits.objective_and_gradient(m, dm, θ(σ); serialization = ser)
        @test v ≈ exact(θ(σ)) atol = 1.0e-6
        @test collect(g) ≈ FiniteDifferences.grad(central_fdm(5, 1), exact, collect(θ(σ)))[1] rtol = 1.0e-5
    end
end

@testset "importance draws of a simplex effect next to a log-normal one" begin
    model = @Model begin
        @fixedEffects begin
            m = RealNumber(0.3)
            s = RealNumber(0.6; scale = :log)
            la = RealNumber(0.2)
            sa = RealNumber(0.4; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            p = RandomEffect(MvLogitNormal([m], Diagonal([s^2])); column = :ID)
            a = RandomEffect(LogNormal(la, sa); column = :ID)
        end
        @formulas begin
            y ~ Normal(a * p[1] + 0.3 * t * p[2], σ)
        end
    end
    df = DataFrame(ID = [1, 1, 1], t = [0.0, 1.0, 2.0], y = [0.7, 0.5, 0.9])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_params(dm; scale = :untransformed)
    s = only(NoLimits.sample_random_effect_draws(dm, θ; method = :importance, n_samples = 20_000, rng = Xoshiro(1)))
    @test sum(s.draws[1:2, :]; dims = 1) ≈ ones(1, 20_000)
    # reference: draws from the random-effect distribution
    rng = Xoshiro(2)
    lik = map(1:200_000) do _
        z, a = 0.3 + 0.6 * randn(rng), exp(0.2 + 0.4 * randn(rng))
        p = 1 / (1 + exp(-z))
        prod(pdf.(Normal.(a * p .+ 0.3 .* df.t .* (1 - p), 0.3), df.y))
    end
    @test sum(exp, s.log_weights) / 20_000 ≈ sum(lik) / 200_000 rtol = 0.03
end

# Issue #509: a simplex RE (`MvLogitNormal`, `Dirichlet`) on d + 1 components is integrated
# in its d additive-log-ratio coordinates. Reference: a Laplace approximation written out in
# the 1-D logit chart (d = 1), prior density including the change of variables.
@testset "Laplace/FOCEI integrate simplex random effects in the ALR chart (#509)" begin
    logistic(z) = 1 / (1 + exp(-z))
    mu(p, t) = 2.0 * p * exp(-0.3 * t) + (1 - p) * 0.5 * t
    rng = Xoshiro(314)
    tt = [0.5, 1.0, 2.0, 4.0]
    ids = String[]; ts = Float64[]; ys = Float64[]
    for i in 1:6
        p = logistic(0.4 + 0.8 * randn(rng))
        for t in tt
            push!(ids, "i$i"); push!(ts, t); push!(ys, mu(p, t) + 0.1 * randn(rng))
        end
    end
    df = DataFrame(ID = ids, t = ts, y = ys)
    groups = [(df.t[df.ID .== id], df.y[df.ID .== id]) for id in unique(df.ID)]
    loglik(p, t, y, σ) = sum(logpdf(Normal(mu(p, t[q]), σ), y[q]) for q in eachindex(t))
    d1(g, z) = ForwardDiff.derivative(g, z)
    d2(g, z) = ForwardDiff.derivative(x -> ForwardDiff.derivative(g, x), z)
    function chart_laplace(g)
        z = 0.0
        for _ in 1:100
            abs(d1(g, z)) < 1.0e-11 && break
            z -= d1(g, z) / d2(g, z)
        end
        return g(z) + 0.5 * log(2π) - 0.5 * log(-d2(g, z))
    end

    model_ln = @Model begin
        @fixedEffects begin
            m = RealNumber(0.3)
            s = RealNumber(0.7; scale = :log)
            σ = RealNumber(0.1; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvLogitNormal([m], Diagonal([s^2])); column = :ID)
        end
        @formulas begin
            y ~ Normal(2.0 * η[1] * exp(-0.3 * t) + η[2] * 0.5 * t, σ)
        end
    end
    model_dir = @Model begin
        @fixedEffects begin
            a1 = RealNumber(3.0; scale = :log)
            a2 = RealNumber(2.0; scale = :log)
            σ = RealNumber(0.1; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Dirichlet([a1, a2]); column = :ID)
        end
        @formulas begin
            y ~ Normal(2.0 * η[1] * exp(-0.3 * t) + η[2] * 0.5 * t, σ)
        end
    end
    prior_ln(θ, z) = logpdf(Normal(θ.m, θ.s), z)
    prior_dir(θ, z) = (p = logistic(z); logpdf(Beta(θ.a1, θ.a2), p) + log(p * (1 - p)))
    reference(prior, θ) = sum(
        chart_laplace(z -> prior(θ, z) + loglik(logistic(z), t, y, θ.σ)) for (t, y) in groups
    )

    dm_ln = DataModel(model_ln, df; primary_id = :ID, time_col = :t)
    mc_integrator = NoLimits.MCIntegrator(; n_samples = 4000, n_warmup = 1000)
    for (dm, prior) in ((dm_ln, prior_ln), (DataModel(model_dir, df; primary_id = :ID, time_col = :t), prior_dir))
        θ = NoLimits.get_params(dm; scale = :untransformed)
        ref = reference(prior, θ)
        @test laplace_marginal(dm, θ) ≈ ref atol = 1.0e-6
        ctx = build_fit_context(dm)
        @test laplace_marginal(ctx, θ) ≈ ref atol = 1.0e-6
        @test NoLimits.objective_and_gradient(NoLimits.Laplace(), ctx, θ)[1] ≈ ref atol = 1.0e-6
        eb = empirical_bayes(dm, θ)
        @test all(b -> length(b) == 2 && all(>(0), b) && abs(sum(b) - 1) < 1.0e-12, eb)
        # Dev API: value, gradient, Hessian and covariance of a batch refer to the chart.
        Σ = empirical_bayes_covariance(dm, θ, eb)
        _, infos, cc = build_re_batch_infos(dm, NamedTuple())
        for bi in eachindex(infos)
            (t, y) = groups[only(get_batch_individuals(infos[bi]))]
            g = z -> prior(θ, z) + loglik(logistic(z), t, y, θ.σ)
            z = log(eb[bi][1] / eb[bi][2])
            H = complete_data_loglikelihood_hessian(dm, infos[bi], θ, eb[bi]; const_cache = cc)
            @test size(H) == (1, 1) && size(Σ[bi]) == (1, 1)
            @test H[1, 1] ≈ d2(g, z) rtol = 1.0e-8
            @test Σ[bi] ≈ inv(-H) rtol = 1.0e-8
            @test tr(Σ[bi] * H) ≈ -1 rtol = 1.0e-8
            x = [0.3, 0.7]
            zx = log(x[1] / x[2])
            @test complete_data_loglikelihood(dm, infos[bi], θ, x; const_cache = cc) ≈ g(zx) rtol = 1.0e-10
            @test complete_data_loglikelihood(dm, infos[bi], θ, x; const_cache = cc) ≈
                conditional_loglikelihood(dm, infos[bi], θ, x; const_cache = cc) +
                re_logprior(dm, infos[bi], θ, x; const_cache = cc) rtol = 1.0e-10
            gr = complete_data_loglikelihood_gradient(dm, infos[bi], θ, x; const_cache = cc)
            @test length(gr) == 1
            @test gr[1] ≈ FiniteDifferences.central_fdm(5, 1)(g, zx) rtol = 1.0e-7
            @test abs(only(complete_data_loglikelihood_gradient(dm, infos[bi], θ, eb[bi]; const_cache = cc))) < 1.0e-6
        end
        # A batch vector off the simplex is rejected by every chart-routed primitive.
        for x in ([0.36, 0.84], [-0.1, 1.1])
            for f in (
                    complete_data_loglikelihood, re_logprior, complete_data_loglikelihood_gradient,
                    complete_data_loglikelihood_hessian,
                )
                @test_throws ArgumentError f(dm, infos[1], θ, x; const_cache = cc)
            end
            for f in (
                    laplace_marginal, laplace_marginal_gradient, empirical_bayes_covariance,
                    sample_random_effect_draws,
                )
                @test_throws ArgumentError f(dm, θ, infos[1], x; const_cache = cc)
            end
        end
        @test_throws r"laplace_marginal: .* random effect η is not on the simplex" laplace_marginal(
            dm, θ, infos[1], [0.36, 0.84]; const_cache = cc
        )
        # GHQuadrature does not support Dirichlet: every entry point names it.
        if prior === prior_dir
            msg = r"does not support discrete or unsupported multivariate"
            @test_throws msg ghq_marginal(dm, θ)
            @test_throws msg ghq_marginal(dm, θ, infos[1]; const_cache = cc)
            @test_throws msg ghq_marginal(ctx, θ)
            @test_throws msg NoLimits.objective_and_gradient(NoLimits.GHQuadrature(), dm, θ)
            rd = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (; maxiters = 2)); serialization = SciMLBase.EnsembleSerial())
            @test_throws msg NoLimits.get_marginal_likelihood(rd; level = 3)
            # MCIntegrator() samples in the chart: a Gaussian on all entries never meets the simplex
            θd = NoLimits.get_params(rd; scale = :untransformed)
            exact_dir = sum(
                log(0.01 * sum(z -> exp(prior(θd, z) + loglik(logistic(z), t, y, θd.σ)), -15:0.01:15)) for (t, y) in groups
            )
            @test NoLimits.get_marginal_likelihood(rd; mc_integrator) ≈ exact_dir atol = 0.1
            # levels fixed through `constants_re` are not integrated
            pinned = (; η = NamedTuple(Symbol(id) => [0.4, 0.6] for id in unique(df.ID)))
            @test isfinite(ghq_marginal(dm, θ; constants_re = pinned))
        end
        for method in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.FOCEI(; interaction = false))
            obj(x) = NoLimits.objective_and_gradient(method, dm, ComponentArray(x, getaxes(θ)))[1]
            v, g = NoLimits.objective_and_gradient(method, dm, θ)
            method isa NoLimits.Laplace && @test v ≈ ref atol = 1.0e-6
            fd = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), obj, collect(θ))[1]
            @test isapprox(collect(g), fd; rtol = 1.0e-4)
        end
    end

    res = fit_model(dm_ln, NoLimits.Laplace(); serialization = SciMLBase.EnsembleSerial())
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test -NoLimits.get_objective(res) ≈ reference(prior_ln, θ̂) atol = 1.0e-5
    @test all(b -> length(b) == 2 && abs(sum(b) - 1) < 1.0e-12, res.result.eb_modes)
    re = get_random_effects(res)
    @test nrow(re.η) == 6
    # `MvLogitNormal` has no `mean`: the population value is the quadrature mean of
    # `predict(re_mode = :population)`, on the simplex, not zeros (#592).
    pop = NoLimits._foce_re_mean(MvLogitNormal([θ̂.m], Diagonal([θ̂.s^2])))
    pop_ref = sum(w * logistic(θ̂.m + θ̂.s * x) * pdf(Normal(), x) for (x, w) in zip(-12:0.001:12, Iterators.repeated(0.001)))
    @test pop ≈ [pop_ref, 1 - pop_ref] rtol = 1.0e-8
    @test NoLimits._default_random_effects_from_dm(dm_ln, NamedTuple(), θ̂)[1].η == pop
    dm_ln2 = DataModel(model_ln, df; primary_id = :ID, time_col = :t)
    r2 = NoLimits.reestimate_ebes(dm_ln2, res; individuals = ["i3"])
    rows = [collect(r[2:end]) for r in eachrow(get_random_effects(dm_ln2, r2).η) if string(r[1]) != "i3"]
    @test length(rows) == 5 && all(r -> r ≈ pop, rows)
    cdll_ln(x) = NoLimits.complete_data_loglikelihood(dm_ln, ComponentArray(x, getaxes(θ̂)); eta = :mean)
    x̂ = collect(θ̂)
    @test isfinite(cdll_ln(x̂))
    @test ForwardDiff.gradient(cdll_ln, x̂) ≈ FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), cdll_ln, x̂)[1] rtol = 1.0e-6
    # fit_cv and Pooled use the same value, not zeros (#603).
    newdf = DataFrames.transform(df, :ID => ByRow(id -> "new_" * id) => :ID)
    folds = cross_validate(dm_ln, 3; kind = :id, rng = Xoshiro(1))
    cv = fit_cv(
        folds, NoLimits.Laplace(); constants = (m = θ̂.m, s = θ̂.s),
        serialization = SciMLBase.EnsembleSerial()
    )
    pred = NoLimits.predict(res, newdf; re_mode = :population)
    for r in eachrow(get_obs_scores(cv))
        ref_t = first(pred.prediction[newdf.t .== r.time])
        @test r.predicted_mean ≈ ref_t rtol = 1.0e-12
    end
    @test NoLimits._cv_population_eta(dm_ln, θ̂, [:η], NamedTuple())[1].η == pop
    strategies = NoLimits._pooled_plugin_strategies(dm_ln, θ̂)
    @test strategies == (:mean,)
    @test NoLimits._compute_pooled_etas(dm_ln, θ̂, strategies)[1].η == pop
    function pooled_ll(x)
        θx = ComponentArray(x, getaxes(θ̂))
        return NoLimits.loglikelihood(dm_ln, θx, NoLimits._compute_pooled_etas(dm_ln, θx, strategies))
    end
    g_pool = ForwardDiff.gradient(pooled_ll, x̂)
    @test g_pool ≈ FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), pooled_ll, x̂)[1] rtol = 1.0e-6
    @test all(!iszero, g_pool)  # m and s enter only through the plug-in
    res_pool = fit_model(dm_ln, NoLimits.Pooled(); serialization = SciMLBase.EnsembleSerial())
    @test NoLimits.get_notes(res_pool).plugin.η == :mean
    η_pool = res_pool.result.eta_vec[1].η
    @test sum(η_pool) ≈ 1 && all(>(0), η_pool)
    # least squares for the shared plug-in p: y = 0.5t + p (2exp(-0.3t) - 0.5t)
    xls = 2 .* exp.(-0.3 .* df.t) .- 0.5 .* df.t
    @test η_pool[1] ≈ sum(xls .* (df.y .- 0.5 .* df.t)) / sum(abs2, xls) rtol = 1.0e-4
    # Two Gaussian coordinates, wide dense covariance: tensor rule against a fine Riemann sum.
    μ2, Σ2 = [0.3, -0.2], [4.0 1.2; 1.2 2.25]
    L2 = cholesky(Σ2).L
    grid = -9:0.01:9
    ref2 = zeros(3)
    for z1 in grid, z2 in grid
        u = μ2 .+ L2 * [z1, z2]
        ref2 .+= (pdf(Normal(), z1) * pdf(Normal(), z2) * 1.0e-4) .* (exp.([u; 0.0]) ./ sum(exp.([u; 0.0])))
    end
    @test NoLimits._foce_re_mean(MvLogitNormal(μ2, Σ2)) ≈ ref2 rtol = 1.0e-6

    # GHQuadrature and the batch dev API use the same chart: level 1 is the chart Laplace
    # value, a fine rule the exact marginal (1-D grid), and the fit stores modes on the simplex.
    θ = NoLimits.get_params(dm_ln; scale = :untransformed)
    gs = [z -> prior_ln(θ, z) + loglik(logistic(z), t, y, θ.σ) for (t, y) in groups]
    h = 2.0e-3
    exact(θx) = sum(
        log(h * sum(z -> exp(prior_ln(θx, z) + loglik(logistic(z), t, y, θx.σ)), -15:h:15)) for (t, y) in groups
    )
    @test ghq_marginal(dm_ln, θ; level = 1) ≈ reference(prior_ln, θ) atol = 1.0e-6
    @test ghq_marginal(dm_ln, θ; level = 15) ≈ exact(θ) atol = 1.0e-5
    # the population, batch and context forms use the same (chart) layout
    ctx_ln = build_fit_context(dm_ln)
    for level in (3, :auto)
        @test ghq_marginal(ctx_ln, θ; level) == ghq_marginal(dm_ln, θ; level)
        @test ghq_marginal(ctx_ln, θ; level) ≈ sum(
            ghq_marginal(ctx_ln, bi, θ; level) for bi in eachindex(get_batch_infos(ctx_ln))
        ) rtol = 1.0e-12
    end
    @test NoLimits.objective_and_gradient(NoLimits.GHQuadrature(; level = 3), ctx_ln, θ)[1] ≈
        ghq_marginal(dm_ln, θ; level = 3) rtol = 1.0e-12
    res_g = @test_logs min_level = Base.CoreLogging.Warn fit_model(
        dm_ln, NoLimits.GHQuadrature(; level = 15); serialization = SciMLBase.EnsembleSerial()
    )
    θg = NoLimits.get_params(res_g; scale = :untransformed)
    @test -NoLimits.get_objective(res_g) ≈ exact(θg) atol = 1.0e-3
    @test NoLimits.get_loglikelihood(res_g) ≈ -NoLimits.get_objective(res_g) atol = 1.0e-8
    @test all(b -> length(b) == 2 && abs(sum(b) - 1) < 1.0e-12, res_g.result.eb_modes)
    @test all(isapprox.(res_g.result.eb_modes, empirical_bayes(dm_ln, θg); atol = 1.0e-6))
    # get_marginal_likelihood integrates in the chart, with the level search of a scalar batch
    for level in (3, 9)
        @test NoLimits.get_marginal_likelihood(res; level) ≈ ghq_marginal(dm_ln, θ̂; level) atol = 1.0e-8
    end
    ml = @test_logs (:info, r"level = 11 \(levels 5 and 11 agree") NoLimits.get_marginal_likelihood(res)
    @test ml ≈ exact(θ̂) atol = 1.0e-3
    @test isfinite(
        NoLimits.get_marginal_likelihood(res; mc_integrator = NoLimits.MCIntegrator(; mode = :prior, n_samples = 50))
    )
    @test NoLimits.get_marginal_likelihood(res; mc_integrator) ≈ exact(θ̂) atol = 0.1
    NoLimits._WARNED_MC_WEIGHTS[] = false
    @test_logs (:warn, r"effective sample size 0.0 of 100") (@test NoLimits._log_mean_weight(fill(-Inf, 100), "") == -Inf)

    _, infos, cc = build_re_batch_infos(dm_ln, NamedTuple())
    b1 = empirical_bayes(dm_ln, θ)[1]
    z1 = log(b1[1] / b1[2])
    g1 = gs[only(get_batch_individuals(infos[1]))]
    s = sample_random_effect_draws(dm_ln, θ, infos[1], b1; n_samples = 50, const_cache = cc, rng = Xoshiro(1))
    D = get_draws(s)
    @test size(D) == (2, 50) && all(>(0), D) && maximum(abs, sum(D; dims = 1) .- 1) < 1.0e-12
    zr = log.(D[1, :] ./ D[2, :])
    @test get_log_weights(s) ≈ g1.(zr) .- logpdf.(Normal(z1, sqrt(-1 / d2(g1, z1))), zr) atol = 1.0e-6
    @test get_ess(s) > 25
end
