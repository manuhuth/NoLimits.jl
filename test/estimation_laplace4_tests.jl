using Test
using DataFrames
using NoLimits
using FiniteDifferences
using ForwardDiff
using Distributions
using ComponentArrays
using Random
using SciMLBase

@testset "Laplace/FOCEI with an estimated shape near a support edge (#609)" begin
    # an estimated shape (#609): the density of η stays exact, so the value of this model is the
    # exact marginal for every shape, below, at and above 1
    model_k = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            λ = RealNumber(0.6; scale = :log)
            σ = RealNumber(0.4; scale = :log)
            k = RealNumber(1.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Gamma(k, λ); column = :ID)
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
    ys = [y[ids .== id] for id in unique(ids)]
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
end
