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

# #525: near the support edge of a bounded random effect the Laplace term integrates the
# Gaussian expansion over the support side of the edge only. The integrand of this model is
# Gaussian on η >= 0, so the one-sided value is the exact marginal, per individual
# (Gaussian integral over R) * Φ(z_i) with z_i the standardized distance of the
# unconstrained mode from the edge (z_i <= 0: the EB mode is on the edge).
@testset "one-sided Laplace at support-edge modes (#525)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            λ = RealNumber(0.6; scale = :log)
            σ = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Exponential(λ); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    rng = MersenneTwister(5150)
    N, nt = 15, 3
    ids = repeat(["k$i" for i in 1:N], inner = nt)
    y = repeat(0.6 .* randexp(rng, N), inner = nt) .+ 0.5 .+ 0.4 .* randn(rng, N * nt)
    df = DataFrame(ID = ids, t = repeat(collect(1.0:nt), N), y = y)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ys = [y[ids .== id] for id in unique(ids)]
    # (exact log marginal, number of edge modes)
    function reference(a, λ, σ)
        ex, ne = 0.0, 0
        for yi in ys
            n = length(yi)
            r = yi .- a
            P = n / σ^2
            z = (sum(r) / σ^2 - 1 / λ) / sqrt(P)
            ex += -n / 2 * log(2π * σ^2) - sum(abs2, r) / (2σ^2) - log(λ) + log(2π / P) / 2 +
                z^2 / 2 + logcdf(Normal(), z)
            ne += z <= 0
        end
        return ex, ne
    end
    θ0 = NoLimits.get_params(dm; scale = :untransformed)
    for method in (NoLimits.Laplace(), NoLimits.FOCEI()), λ in (0.6, 0.01)
        θ = ComponentArray([θ0.a, λ, θ0.σ], getaxes(θ0))
        v, g = NoLimits.objective_and_gradient(method, dm, θ)
        ex, ne = reference(θ.a, θ.λ, θ.σ)
        # λ = 0.6: edge and interior modes; λ = 0.01: every mode on the edge
        @test λ == 0.01 ? ne == N : 0 < ne < N
        @test isapprox(v, ex; atol = 1.0e-6)
        gfd = map(1:3) do i
            h = 1.0e-6
            tp = collect(θ)
            tm = collect(θ)
            tp[i] += h
            tm[i] -= h
            (reference(tp...)[1] - reference(tm...)[1]) / (2h)
        end
        @test isapprox(collect(g), gfd; rtol = 1.0e-5, atol = 1.0e-5)
    end
    # outer ForwardDiff over the gradient: the modes are held on the edge under Dual θ too
    x0 = [θ0.a, 0.6, θ0.σ]
    Had = NoLimits.ForwardDiff.jacobian(x0) do x
        collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, ComponentArray(x, getaxes(θ0)))[2])
    end
    @test isapprox(Had, NoLimits.ForwardDiff.hessian(x -> reference(x...)[1], x0); rtol = 1.0e-6)
    # The batch and FitContext covers apply the one-sided term at modes given on the edge up
    # to rounding, as `empirical_bayes` returns them (#589)
    ex0, ne0 = reference(θ0.a, θ0.λ, θ0.σ)
    ctx = build_fit_context(dm)
    modes = empirical_bayes(dm, θ0)
    on_edge = [b[1] == NoLimits._edge_inside(0.0, -1) for b in modes]
    @test count(on_edge) == ne0
    @test empirical_bayes(ctx, θ0) ≈ modes
    @test [b[1] == NoLimits._edge_inside(0.0, -1) for b in empirical_bayes(ctx, θ0)] == on_edge
    @test laplace_marginal(ctx, θ0) ≈ laplace_marginal(dm, θ0) rtol = 1.0e-12
    @test laplace_marginal(ctx, θ0) ≈ ex0 atol = 1.0e-6
    infos, cc = get_batch_infos(ctx), ctx.const_cache
    @test (@inferred laplace_marginal(dm, θ0, infos[1], modes[1]; const_cache = cc)) isa Float64   # #591
    @test (@inferred Nothing empirical_bayes_covariance(dm, θ0, infos[1], modes[1]; const_cache = cc)) isa Matrix{Float64}
    for e in (nextfloat(0.0), 0.0, 1.0e-17, -1.0e-17)
        bs = [on_edge[i] ? [e] : modes[i] for i in eachindex(modes)]
        @test sum(laplace_marginal(ctx, i, θ0, bs[i]) for i in eachindex(bs)) ≈ ex0 atol = 1.0e-6
        for f in (
                i -> laplace_marginal_gradient(dm, θ0, infos[i], bs[i]; const_cache = cc),
                i -> NoLimits.objective_and_gradient(NoLimits.FOCEI(), dm, θ0, infos[i], bs[i]; const_cache = cc),
            )
            vg = map(f, eachindex(bs))
            @test sum(first, vg) ≈ ex0 atol = 1.0e-6
            @test sum(collect ∘ last, vg) ≈ ForwardDiff.gradient(x -> reference(x...)[1], collect(θ0)) rtol = 1.0e-5
        end
        i = findfirst(on_edge)
        @test only(empirical_bayes_covariance(dm, θ0, infos[i], bs[i]; const_cache = cc)) ≈ θ0.σ^2 / nt rtol = 1.0e-5
    end
    for f in (laplace_marginal, laplace_marginal_gradient, empirical_bayes_covariance)
        @test_throws r"random effect η is outside the support" f(dm, θ0, infos[1], [-1.0e-6]; const_cache = cc)
    end
    # the interior formula sent λ to 0 with an unbounded objective
    res = @test_logs (:info, r"support edge of the random effect\(s\) η") match_mode = :any fit_model(
        dm, NoLimits.Laplace(); serialization = SciMLBase.EnsembleSerial()
    )
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test 0.05 < θ̂.λ < 1.5
    @test NoLimits.get_converged(res)
    @test isapprox(-NoLimits.get_objective(res), reference(θ̂.a, θ̂.λ, θ̂.σ)[1]; atol = 1.0e-5)
    # no local improvement of the exact log marginal around the estimate
    for i in 1:3, s in (-1.0e-3, 1.0e-3)
        θs = collect(θ̂)
        θs[i] += s
        @test reference(θs...)[1] <= reference(θ̂.a, θ̂.λ, θ̂.σ)[1] + 1.0e-6
    end

    # Shape 1: the density is finite at 0, but the partials of (k - 1) log(x) divide by powers
    # of the held value, which was nextfloat(0.0) (#601). All derivatives that the outer
    # gradient and Hessian use are finite there.
    x1 = NoLimits._edge_inside(0.0, -1)
    @test NoLimits._edge_inside(0.0, 1) == -x1
    dn(f, n) = n == 0 ? f : dn(x -> ForwardDiff.derivative(f, x), n - 1)
    for d in (
                b -> Gamma(1.0, b), b -> Erlang(1, b), b -> Weibull(1.0, b), b -> Beta(1.0, b),
                b -> b * Gamma(1.0, 2.0), b -> b * Chisq(2.0), b -> b * Chi(1.0),
            ), n in 0:4
        @test isfinite(dn(x -> logpdf(d(1.7), x), n)(x1))
        @test isfinite(ForwardDiff.derivative(b -> dn(x -> logpdf(d(b), x), n)(x1), 1.7))
    end
    # Gamma(1, λ) and Weibull(1, λ) are Exponential(λ)
    model_gamma = @Model model begin
        @randomEffects begin
            η = RandomEffect(Gamma(1.0, λ); column = :ID)
        end
    end
    model_weibull = @Model model begin
        @randomEffects begin
            η = RandomEffect(Weibull(1.0, λ); column = :ID)
        end
    end
    for m1 in (model_gamma, model_weibull)
        dm1 = DataModel(m1, df; primary_id = :ID, time_col = :t)
        for method in (NoLimits.Laplace(), NoLimits.FOCEI()), λ in (0.6, 0.01)
            v, g = NoLimits.objective_and_gradient(method, dm1, ComponentArray([θ0.a, λ, θ0.σ], getaxes(θ0)))
            @test isapprox(v, reference(θ0.a, λ, θ0.σ)[1]; atol = 1.0e-6)
            @test collect(g) ≈ ForwardDiff.gradient(x -> reference(x...)[1], [θ0.a, λ, θ0.σ]) rtol = 1.0e-5
        end
        H1 = ForwardDiff.jacobian(x0) do x
            collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm1, ComponentArray(x, getaxes(θ0)))[2])
        end
        @test H1 ≈ Had rtol = 1.0e-6
        res1 = fit_model(dm1, NoLimits.Laplace(); serialization = SciMLBase.EnsembleSerial())
        @test NoLimits.get_converged(res1)
        @test NoLimits.get_objective(res1) ≈ NoLimits.get_objective(res) rtol = 1.0e-8
        @test collect(NoLimits.get_params(res1; scale = :untransformed)) ≈ collect(θ̂) rtol = 1.0e-4
    end
    # Beta(1, 5λ) with a + η is Beta(5λ, 1) with a + 1 - η, whose edge modes lie at 1
    model_beta = @Model model begin
        @randomEffects begin
            η = RandomEffect(Beta(1.0, 5 * λ); column = :ID)
        end
    end
    model_mirror = @Model model begin
        @randomEffects begin
            η = RandomEffect(Beta(5 * λ, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + 1 - η, σ)
        end
    end
    dm_b, dm_m = (DataModel(m, df; primary_id = :ID, time_col = :t) for m in (model_beta, model_mirror))
    @test any(b -> b[1] == x1, empirical_bayes(dm_b, θ0))
    for method in (NoLimits.Laplace(), NoLimits.FOCEI())
        v, g = NoLimits.objective_and_gradient(method, dm_b, θ0)
        vm, gm = NoLimits.objective_and_gradient(method, dm_m, θ0)
        @test v ≈ vm rtol = 1.0e-9
        @test collect(g) ≈ collect(gm) rtol = 1.0e-6
        obj_b(x) = NoLimits.objective_and_gradient(method, dm_b, ComponentArray(x, getaxes(θ0)))[1]
        @test collect(g) ≈ FiniteDifferences.grad(central_fdm(5, 1), obj_b, collect(θ0))[1] rtol = 1.0e-5
    end

    # an estimated shape (#609): the density of η stays exact, so the value of this model is the
    # exact marginal for every shape, below, at and above 1
    model_k = @Model model begin
        @fixedEffects begin
            k = RealNumber(1.5; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Gamma(k, λ); column = :ID)
        end
    end
    dm_k = DataModel(model_k, df; primary_id = :ID, time_col = :t)
    # trapezoidal rule in log(x)
    function exact_k(D, a, λ, σ, k)
        ts = range(log(λ) - 45 / min(k, 1), log(λ) + 5; length = 4001)
        return sum(ys) do yi
            v = [logpdf(D(k, λ), exp(t)) + t + sum(x -> logpdf(Normal(a + exp(t), σ), x), yi) for t in ts]
            m = maximum(v)
            m + log(sum(x -> exp(x - m), v) * step(ts))
        end
    end
    θk(a, λ, σ, k) = (x = NoLimits.get_params(dm_k; scale = :untransformed); x.a = a; x.λ = λ; x.σ = σ; x.k = k; x)
    exact_k(D, θ::ComponentArray) = exact_k(D, θ.a, θ.λ, θ.σ, θ.k)
    for k in (0.4, 1.0, 1.01, 3.0), method in (NoLimits.Laplace(), NoLimits.FOCEI())
        θ = θk(0.5, 0.6, 0.4, k)
        v, g = NoLimits.objective_and_gradient(method, dm_k, θ)
        @test v ≈ exact_k(Gamma, θ) atol = 1.0e-7
        ref = FiniteDifferences.grad(central_fdm(5, 1), x -> exact_k(Gamma, ComponentArray(x, getaxes(θ))), collect(θ))[1]
        @test collect(g) ≈ ref rtol = 1.0e-6
    end
    θk1 = θk(0.5, 0.6, 0.4, 1.0)
    Hk = ForwardDiff.jacobian(collect(θk1)) do x
        collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_k, ComponentArray(x, getaxes(θk1)))[2])
    end
    gk(x) = collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_k, ComponentArray(x, getaxes(θk1)))[2])
    @test Hk ≈ FiniteDifferences.jacobian(central_fdm(5, 1), gk, collect(θk1))[1] rtol = 1.0e-5
    # fits started below, at and above shape 1 reach one optimum, without a warning
    objs = map((0.5, 1.0, 3.0)) do k
        res_k = @test_logs min_level = Base.CoreLogging.Warn fit_model(
            dm_k, NoLimits.Laplace(); theta_0_untransformed = θk(0.5, 0.6, 0.4, k),
            serialization = SciMLBase.EnsembleSerial()
        )
        θh = NoLimits.get_params(res_k; scale = :untransformed)
        @test NoLimits.get_converged(res_k)
        @test -NoLimits.get_objective(res_k) ≈ exact_k(Gamma, θh) atol = 1.0e-6
        NoLimits.get_objective(res_k)
    end
    @test maximum(objs) - minimum(objs) < 1.0e-5

    # Weibull: a collapsing scale gives the model without the random effect, not a gain per level
    model_wk = @Model model_k begin
        @randomEffects begin
            η = RandomEffect(Weibull(k, λ); column = :ID)
        end
    end
    dm_wk = DataModel(model_wk, df; primary_id = :ID, time_col = :t)
    for k in (0.6, 2.0)
        v = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_wk, θk(1.0, 1.0e-9, 0.6, k))[1]
        @test v ≈ sum(logpdf.(Normal(1.0, 0.6), y)) atol = 1.0e-6
    end
    @test all(isfinite, NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_wk, θk(1.0, 1.0e-6, 0.6, 216.0))[2])

    # a data term of negative curvature that the tail of the density cannot bear: finite, smooth
    model_nc = @Model model_wk begin
        @formulas begin
            y ~ Normal(a * exp(-η * t), σ)
        end
    end
    tn, yn = [0.5, 1.0, 2.0, 4.0], [0.754, 0.676, 0.305, 0.266]
    dm_nc = DataModel(model_nc, DataFrame(ID = 1, t = tn, y = yn); primary_id = :ID, time_col = :t)
    θn = θk(1.0, 2.27, 0.15, 10.9)
    og_n(x) = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_nc, ComponentArray(x, getaxes(θn)))
    v_n, g_n = og_n(collect(θn))
    xn = range(1.0e-3, 4.0; length = 4001)
    ex_n = log(step(xn) * sum(x -> pdf(Weibull(θn.k, θn.λ), x) * prod(pdf.(Normal.(exp.(-x .* tn), θn.σ), yn)), xn))
    @test v_n ≈ ex_n atol = 0.05
    @test collect(g_n) ≈ FiniteDifferences.grad(central_fdm(5, 1), x -> og_n(x)[1], collect(θn))[1] rtol = 1.0e-6

    # two solutions: the one beyond the 0.95 quantile of the prior carries the integral
    model_2 = @Model model_wk begin
        @formulas begin
            y ~ Normal(a * (η - 2)^2, σ)
        end
    end
    dm_2 = DataModel(model_2, DataFrame(ID = 1, t = 1.0, y = 9.01); primary_id = :ID, time_col = :t)
    x2 = range(1.0e-3, 9.0; length = 9001)
    ex_2 = log(step(x2) * sum(x -> pdf(Weibull(1.9, 1.01), x) * pdf(Normal((x - 2)^2, 0.5), 9.01), x2))
    @test NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_2, θk(1.0, 1.01, 0.5, 1.9))[1] ≈ ex_2 atol = 0.05

    # a rule reused from an iterate of a very different scale: the derivatives were NaN
    pc = NoLimits._power_coord(Weibull(0.3, 1.2))
    rule, mom = NoLimits._power_integrate(pc, 39.0, 0.04, 8.8e4, nothing)
    stale = NoLimits._PowerRule(rule.ts, rule.ws, rule.M + 450, rule.n0)
    rule2, mom2 = NoLimits._power_integrate(pc, 39.0, 0.04, 8.8e4, stale)
    @test rule.n0 > 0 && mom2 ≈ mom
    @test NoLimits._power_moments_jac(pc, 39.0, 0.04, 8.8e4, rule2) ≈ NoLimits._power_moments_jac(pc, 39.0, 0.04, 8.8e4, rule)

    # a truncation whose lower bound is the support edge, where Distributions' normalizer has NaN partials
    model_tr = @Model model_k begin
        @randomEffects begin
            η = RandomEffect(truncated(Weibull(k, λ), 0.0, 2.0); column = :ID)
        end
    end
    dm_tr = DataModel(model_tr, df; primary_id = :ID, time_col = :t)
    θt = θk(0.5, 0.6, 0.4, 0.8)
    og_t(x) = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_tr, ComponentArray(x, getaxes(θt)))
    v_t, g_t = og_t(collect(θt))
    ts = range(-45.0, log(2.0); length = 20_001)
    ex_t = sum(ys) do yi
        v = [logpdf(Weibull(θt.k, θt.λ), exp(t)) + t + sum(x -> logpdf(Normal(θt.a + exp(t), θt.σ), x), yi) for t in ts]
        m = maximum(v)
        m + log((sum(x -> exp(x - m), v) - exp(v[end] - m) / 2) * step(ts)) - logcdf(Weibull(θt.k, θt.λ), 2.0)
    end
    @test v_t ≈ ex_t atol = 1.0e-4
    @test collect(g_t) ≈ FiniteDifferences.grad(central_fdm(5, 1), x -> og_t(x)[1], collect(θt))[1] rtol = 1.0e-6

    # several effects per batch: a Normal site effect u couples three Gamma effects
    model_site = @Model model_k begin
        @randomEffects begin
            η = RandomEffect(Gamma(k, λ); column = :ID)
            u = RandomEffect(Normal(0.0, 0.5); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η + u, σ)
        end
    end
    df_s = DataFrames.transform(df, :ID => (x -> repeat(["s$i" for i in 1:(N ÷ 3)], inner = 3nt)) => :SITE)
    dm_s = DataModel(model_site, df_s; primary_id = :ID, time_col = :t)
    θs = θk(0.5, 0.6, 0.4, 0.8)
    us = range(-4.0, 4.0; length = 81)
    ex_s = sum(1:(N ÷ 3)) do s
        v = map(us) do u
            logpdf(Normal(0.0, 0.5), u) + sum((3s - 2):(3s)) do i
                ts = range(-60.0, 5.0; length = 1301)
                w = [logpdf(Gamma(θs.k, θs.λ), exp(t)) + t + sum(x -> logpdf(Normal(θs.a + u + exp(t), θs.σ), x), ys[i]) for t in ts]
                m = maximum(w)
                m + log(sum(x -> exp(x - m), w) * step(ts))
            end
        end
        m = maximum(v)
        m + log(sum(x -> exp(x - m), v) * step(us))
    end
    og_s(x) = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_s, ComponentArray(x, getaxes(θs)))
    v_s, g_s = og_s(collect(θs))
    @test v_s ≈ ex_s atol = 0.1
    @test collect(g_s) ≈ FiniteDifferences.grad(central_fdm(5, 1), x -> og_s(x)[1], collect(θs))[1] rtol = 1.0e-5

    # the error estimate of the standard formula, used where the density is not kept exact
    # (an outcome or another random effect with a kink), against quadrature
    _, infos_k, cc_k = NoLimits.build_re_batch_infos(dm_k, NamedTuple())
    θe = θk(0.5, 0.6, 0.4, 1.01)
    d = Gamma(θe.k, θe.λ)
    errs = map(infos_k, empirical_bayes(dm_k, θe)) do info, b
        yi = df.y[df.ID .== NoLimits._individual_id(dm_k, only(NoLimits.get_inds(info)))]
        V = only(empirical_bayes_covariance(dm_k, θe, info, b; const_cache = cc_k))
        h = 8.0^θe.k / 200_000   # midpoint rule in u = x^k, which removes the factor x^(k - 1)
        ex = log(
            h * sum(1:200_000) do i
                x = ((i - 0.5) * h)^(1 / θe.k)
                pdf(d, x) * x^(1 - θe.k) / θe.k * prod(pdf.(Normal(θe.a + x, θe.σ), yi))
            end
        )
        err = logpdf(d, b[1]) + sum(logpdf.(Normal(θe.a + b[1], θe.σ), yi)) + log(2π * V) / 2 - ex
        @test NoLimits._edge_exponent(d, 0.0, -1, b[1]) ≈ θe.k - 1 atol = 1.0e-3
        @test NoLimits._edge_power_error(θe.k - 1, b[1]^2 / V) ≈ err atol = 0.02
        err
    end
    @test maximum(errs) > 0.1 && minimum(errs) < -0.5
    # upper edge, shifted and scaled densities; LogNormal is no power at 0
    @test NoLimits._edge_exponent(Beta(3.0, 1.1), 1.0, 1, 1.0e-9) ≈ 0.1 atol = 1.0e-3
    @test NoLimits._edge_exponent(5 + 2 * Weibull(0.9, 0.5), 5.0, -1, 0.01) ≈ -0.1 atol = 1.0e-3
    @test isnan(NoLimits._edge_exponent(LogNormal(0.0, 1.0), 0.0, -1, 0.3))

    # an upper edge that depends on θ: Uniform(-w, w). ForwardDiff orders Duals by value, then
    # partials, so a mode exactly on +w left the support under Dual θ (Laplace -Inf, FOCEI
    # without the slope term). The integrand is Gaussian on [-w, w], so the one-sided value
    # is the exact marginal up to the far edge's factor.
    model_w = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            w = RealNumber(0.8; scale = :log)
            σ = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Uniform(-w, w); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    rng_w = Xoshiro(77)
    y_w = [0.5 + e + 0.4 * randn(rng_w) for e in repeat(1.3 .* randn(rng_w, N), inner = nt)]
    dm_w = DataModel(model_w, DataFrame(ID = ids, t = df.t, y = y_w); primary_id = :ID, time_col = :t)
    ys_w = [y_w[ids .== id] for id in unique(ids)]
    # log(Φ(u) - Φ(l)) in the tails
    lΦw(l, u) = l > 0 ? lΦw(-u, -l) :
        logcdf(Normal(), u) + log1p(-exp(logcdf(Normal(), l) - logcdf(Normal(), u)))
    exact_w(a, w, σ) = sum(ys_w) do yi
        n = length(yi)
        r = yi .- a
        rb = sum(r) / n
        s = σ / sqrt(n)
        -n / 2 * log(2π * σ^2) - sum(abs2, r .- rb) / (2σ^2) - log(2w) + log(2π * s^2) / 2 +
            lΦw((-w - rb) / s, (w - rb) / s)
    end
    θ_w = NoLimits.get_params(dm_w; scale = :untransformed)
    x_w = collect(θ_w)
    @test count(yi -> sum(yi .- θ_w.a) / nt > θ_w.w, ys_w) >= 2   # modes on the upper edge
    # batch form with the modes exactly on ±w (#589)
    ctx_w = build_fit_context(dm_w)
    @test laplace_marginal(ctx_w, θ_w) ≈ exact_w(x_w...) atol = 1.0e-6
    bs_w = [abs(b[1]) == prevfloat(θ_w.w) ? [sign(b[1]) * θ_w.w] : b for b in empirical_bayes(ctx_w, θ_w)]
    @test any(b -> b[1] == θ_w.w, bs_w) && any(b -> b[1] == -θ_w.w, bs_w)
    @test sum(laplace_marginal(ctx_w, i, θ_w, bs_w[i]) for i in eachindex(bs_w)) ≈ exact_w(x_w...) atol = 1.0e-6
    for method in (NoLimits.Laplace(), NoLimits.FOCEI())
        og_w(x) = NoLimits.objective_and_gradient(method, dm_w, ComponentArray(x, getaxes(θ_w)))
        v, g = og_w(x_w)
        @test isapprox(v, exact_w(x_w...); atol = 1.0e-6)
        @test collect(g) ≈ ForwardDiff.gradient(x -> exact_w(x...), x_w) rtol = 1.0e-6
        @test ForwardDiff.jacobian(x -> collect(og_w(x)[2]), x_w) ≈
            ForwardDiff.hessian(x -> exact_w(x...), x_w) rtol = 1.0e-6
    end
end

@testset "edge term: interval probability and two correlated bounded coordinates (#596)" begin
    # the one-dimensional interval term and the two-coordinate box integral
    @test NoLimits._edge_logint(-0.4, 0.9, 0.0) ≈ log(cdf(Normal(), 0.9) - cdf(Normal(), -0.4)) rtol = 1.0e-14
    @test NoLimits._edge_logint(-1.0e-12, Inf, -30.0) ≈ 450 + logcdf(Normal(), -30 + 1.0e-12) rtol = 1.0e-13
    @test NoLimits._edge_logint(-Inf, 0.0, 30.0) ≈ 450 + logcdf(Normal(), -30.0) rtol = 1.0e-13
    @test NoLimits._edge_logint(-0.2, 1.3, -2.0) ≈ 2 + logdiffcdf(Normal(), 3.3, 1.8) rtol = 1.0e-13
    # second derivative at a large tilt: the variance β⁻² - 6β⁻⁴ + 50β⁻⁶ - … of the truncated normal
    @test ForwardDiff.derivative(
        b -> ForwardDiff.derivative(v -> NoLimits._edge_logint(0.0, Inf, v), b), -1000.0
    ) ≈ 1.0e-6 - 6.0e-12 + 5.0e-17 rtol = 1.0e-11
    @test NoLimits._edge_logrect(0.0, Inf, -3.0, -0.7, 1.3, 0.0, 0.0) ≈
        NoLimits._edge_logint(0.0, Inf, -3.0) + NoLimits._edge_logint(-0.7, 1.3, 0.0) rtol = 1.0e-12
    # a box away from 0 with a steep tilt: the far piece of a kink of a Laplace random effect
    for β in (-20.0, -400.0)
        @test NoLimits._edge_logrect(3.0, Inf, β, -0.7, 1.3, 0.0, 0.0) ≈
            NoLimits._edge_logint(3.0, Inf, β) + NoLimits._edge_logint(-0.7, 1.3, 0.0) rtol = 1.0e-12
        @test NoLimits._edge_logrect(-Inf, -3.0, -β, 0.0, Inf, -2.0, 0.6) ≈
            NoLimits._edge_logrect(3.0, Inf, β, 0.0, Inf, -2.0, -0.6) rtol = 1.0e-12
    end
    # ψ with two contributing coordinates (one active), a third far from its edge; and with
    # all three contributing, the sum of the one-dimensional terms
    P = [2.0 0.9 0.3; 0.9 1.5 -0.4; 0.3 -0.4 1.2]
    coords = ([1, 2, 2, 3], [-1, -1, 1, -1], [true, false, false, false])
    nb = 3
    x0 = vcat([-1.2, 0.0, 0.0], NoLimits._vech(-P), [nextfloat(0.0), 0.4, 6.0], [0.0, -0.3, 1.2, -50.0])
    ψ = x -> NoLimits._edge_psi(x, nb, coords)
    Hψ = ForwardDiff.hessian(ψ, x0)
    @test all(isfinite, Hψ)
    @test Hψ ≈ Hψ' atol = 1.0e-10
    gψ = FiniteDifferences.grad(central_fdm(5, 1), ψ, x0)[1]
    @test ForwardDiff.gradient(ψ, x0) ≈ gψ rtol = 1.0e-7 atol = 1.0e-8
    b3 = [nextfloat(0.0), 0.4, 0.5]
    e3 = [0.0, -0.3, 1.2, 0.0]
    σ = sqrt.(diag(inv(P)))
    t3 = NoLimits._edge_logint(0.0, Inf, -1.2 * σ[1]) + NoLimits._edge_logint(-0.7 / σ[2], 0.8 / σ[2], 0.0) +
        NoLimits._edge_logint(-0.5 / σ[3], Inf, 0.0)
    @test NoLimits._edge_corr_chol([-1.2, 0.0, 0.0], cholesky(P), b3, e3, coords, Float64) ≈ t3 rtol = 1.0e-12

    # y linear in (η1, η2), η1 two-sided, η2 one-sided: the posterior of each ID is a
    # Gaussian truncated to the box. IDs 1-3: η2 far from its edge, η1 two-sided (#596 item
    # 1); IDs 4-6: both coordinates near or on an edge and correlated (item 2).
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.2)
            ω = RealNumber(0.5; scale = :log)
            s2 = RealNumber(1.0; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @randomEffects begin
            η1 = RandomEffect(truncated(Normal(0.0, ω), -0.6, 0.6); column = :ID)
            η2 = RandomEffect(Exponential(s2); column = :ID)
        end
        @formulas begin
            y ~ Normal(μ + η1 + η2 * x, σ)
        end
    end
    rng = Xoshiro(596)
    df = DataFrame(ID = String[], t = Float64[], x = Float64[], y = Float64[])
    for (i, (o1, e2)) in enumerate(((-0.9, 3.0), (0.0, 3.0), (0.8, 3.0), (0.7, -0.2), (-0.3, 0.05), (-0.75, 0.3))),
            x in 1.0:4.0
        push!(df, ("k$i", x, x, 0.2 + o1 + e2 * x + 0.3 * randn(rng)))
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    groups = [(df.y[df.ID .== id], df.x[df.ID .== id]) for id in unique(df.ID)]
    # exact log marginal: η1 in closed form, η2 by Simpson's rule on [0, 6]
    function reference(μ, ω, s2, σ)
        lZ = logdiffcdf(Normal(), 0.6 / ω, -0.6 / ω)
        tot = zero(μ)
        for (y, x) in groups
            n = length(y)
            r = y .- μ
            A = n / σ^2 + 1 / ω^2
            lf = η2 -> begin
                rr = r .- η2 .* x
                m = sum(rr) / σ^2 / A
                -n / 2 * log(2π * σ^2) - sum(abs2, rr) / (2σ^2) - log(ω) - log(2π) / 2 - lZ - log(s2) -
                    η2 / s2 + log(2π / A) / 2 + A * m^2 / 2 +
                    logdiffcdf(Normal(), sqrt(A) * (0.6 - m), sqrt(A) * (-0.6 - m))
            end
            N = 6000
            h = 6.0 / N
            lv = [lf(k * h) for k in 0:N]
            mx = maximum(lv)
            w = [k == 0 || k == N ? 1.0 : (isodd(k) ? 4.0 : 2.0) for k in 0:N]
            tot += mx + log(h / 3 * sum(w .* exp.(lv .- mx)))
        end
        return tot
    end
    for θv in ((0.2, 0.5, 1.0, 0.3), (0.0, 0.9, 0.5, 0.4), (0.3, 0.3, 2.0, 0.25))
        θ = ComponentArray(μ = θv[1], ω = θv[2], s2 = θv[3], σ = θv[4])
        gref = FiniteDifferences.grad(central_fdm(5, 1), x -> reference(x...), collect(θ))[1]
        for method in (NoLimits.Laplace(), NoLimits.FOCEI())
            v, g = NoLimits.objective_and_gradient(method, dm, θ)
            @test isapprox(v, reference(θv...); atol = 1.0e-7)
            @test isapprox(collect(g), gref; rtol = 1.0e-5, atol = 1.0e-6)
        end
    end
    # outer ForwardDiff over the analytic gradient (nested Duals through the box integral)
    θ0 = ComponentArray(μ = 0.2, ω = 0.5, s2 = 1.0, σ = 0.3)
    gfun = x -> collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, ComponentArray(x, getaxes(θ0)))[2])
    Had = ForwardDiff.jacobian(gfun, collect(θ0))
    Hfd = FiniteDifferences.jacobian(central_fdm(5, 1), gfun, collect(θ0))[1]
    @test isapprox(Had, Hfd; rtol = 1.0e-5, atol = 1.0e-5)
end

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
