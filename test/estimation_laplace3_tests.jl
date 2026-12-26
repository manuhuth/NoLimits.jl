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
    # the same data in large units: every slope is below the gradient tolerance
    dmU = DataModel(model, DataFrame(ID = ids, t = df.t, y = 1.0e9 .* y); primary_id = :ID, time_col = :t)
    for method in (NoLimits.Laplace(), NoLimits.FOCEI()), λ in (0.6, 0.01), (U, dmu) in ((1.0, dm), (1.0e9, dmU))
        θ = ComponentArray([θ0.a, λ, θ0.σ], getaxes(θ0))
        v, g = NoLimits.objective_and_gradient(method, dmu, U .* θ)
        v, g = v + N * nt * log(U), U .* g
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

@testset "edge terms on a wide scale" begin
    # an interval that is short next to the tilt: ∫_0^h φ(t) exp(βt) dt with βh = -2 and h → 0
    ex = log((1 - exp(-2)) / 2.0e9) - log(2π) / 2
    @test NoLimits._edge_logint(0.0, 1.0e-9, -2.0e9) ≈ ex rtol = 1.0e-12
    @test NoLimits._edge_logint(-1.0e-9, 0.0, 2.0e9) ≈ ex rtol = 1.0e-12
    # the density of a truncated Exponential or Laplace effect of a person without data on it
    @test NoLimits._nest_mass((0.0, 1.5, 0.0, 0.0, 0.0), -1 / 0.6, 0.0) ≈ log(0.6 * (1 - exp(-2.5))) rtol = 1.0e-12
    # an effect in large units next to one on its edge: its gradient is small far from the mode
    θ = [1.0e10]
    f(b) = -((b[1] / θ[1] - 0.3)^2 + (b[1] / θ[1] + b[2])^2) / 2 - b[2]
    r = NoLimits._edge_pin(f, [0.0, 0.0], nothing, [-Inf, 0.0], [Inf, Inf], 1.0e-6)
    @test r.b ≈ [0.15 * θ[1], 0.0] rtol = 1.0e-6
    # the rank of -H does not depend on the units
    @test NoLimits._edge_full_rank([-1.0e-18 0.0; 0.0 -50.0])
    @test !NoLimits._edge_full_rank([-1.0e-18 -1.0e-9; -1.0e-9 -1.0])
end

@testset "two bounded effects in units that differ by orders of magnitude" begin
    model = @Model begin
        @fixedEffects begin
            V = RealNumber(20.0; scale = :log)
            F = RealNumber(0.9)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            dose = Covariate()
            oral = Covariate()
        end
        @randomEffects begin
            v = RandomEffect(truncated(Normal(V, 0.4 * V), 0.0, Inf); column = :ID)
            f = RandomEffect(truncated(Normal(F, 0.3), 0.0, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(dose / v * (1 - oral + oral * f) * exp(-0.3 * t), σ)
        end
    end
    rng = Xoshiro(1)
    df = DataFrame(ID = String[], t = Float64[], dose = Float64[], oral = Float64[], y = Float64[])
    for i in 1:8
        v, f = max(4.0, 20 + 8 * randn(rng)), clamp(0.9 + 0.3 * randn(rng), 0.1, 1.0)
        for t in (0.5, 2.0, 6.0), oral in (0.0, 1.0)
            c = 100 / v * (1 - oral + oral * f) * exp(-0.3 * (t + 0.1 * oral))
            push!(df, ("p$i", t + 0.1 * oral, 100.0, oral, c + 0.3 * randn(rng)))
        end
    end
    function in_units(d, U)
        d = copy(d)
        d.dose .*= U
        return DataModel(model, d; primary_id = :ID, time_col = :t)
    end
    θ_in(U) = ComponentArray(V = 20.0 * U, F = 0.9, σ = 0.3)
    # log f of one ID up to a constant, on a grid over the box
    logf(d, v, f) = -(sum(abs2, d.y .- 100 ./ v .* (1 .- d.oral .+ d.oral .* f) .* exp.(-0.3 .* d.t)) / 0.09 + ((v - 20) / 8)^2 + ((f - 0.9) / 0.3)^2) / 2
    _, infos, _ = NoLimits._build_re_batch_infos(in_units(df, 1.0), NamedTuple())
    groups = groupby(df, :ID)[[only(NoLimits.get_inds(info)) for info in infos]]
    best = [maximum(logf(d, v, f) for v in 3.0:0.05:60.0, f in 0.0:0.02:1.0) for d in groups]
    ref = Dict()
    for U in (1.0, 1.0e-9, 1.0e3, 1.0e6, 1.0e9)
        dm = in_units(df, U)
        b = NoLimits.empirical_bayes(dm, θ_in(U))
        @test 0 < count(x -> x[2] > 1 - 1.0e-9, b) < 8
        @test all(logf(d, x[1] / U, x[2]) >= m - 1.0e-4 for (d, x, m) in zip(groups, b, best))
        for method in (NoLimits.Laplace(), NoLimits.FOCEI())
            v, g = NoLimits.objective_and_gradient(method, dm, θ_in(U))
            v0, g0 = get!(ref, nameof(typeof(method)), (v, collect(g)))
            @test v ≈ v0 atol = 1.0e-5
            @test collect(g) .* [U, 1, 1] ≈ g0 rtol = 1.0e-4
        end
    end
    # a person whose data are far more precise than the population: curvature is indefinite on the way to the mode
    d = DataFrame(ID = "p1", t = 0.0:3.0, dose = 100.0, oral = [1.0, 1.0, 0.0, 1.0], y = [111.1, 82.29, 68.56, 45.24])
    for method in (NoLimits.Laplace(), NoLimits.FOCEI())   # reference: integral on a grid
        @test NoLimits.objective_and_gradient(method, in_units(d, 1.0), θ_in(1.0))[1] ≈ -14.12915 atol = 1.0e-3
    end
    # only oral doses determine f / v alone: a long ridge that leaves the box at f = 1. Reference: the
    # expansion at the mode integrated over the box on a grid
    for (y, value) in (([118.6, 87.96, 65.17, 48.35], -10.55766), ([22.36, 16.8, 11.7, 9.0], -8.34674)), U in (1.0, 1.0e-9)
        oral = DataFrame(ID = "p1", t = 0.0:3.0, dose = 100.0, oral = 1.0, y = y)
        @test NoLimits.objective_and_gradient(NoLimits.Laplace(), in_units(oral, U), θ_in(U))[1] ≈ value atol = 1.0e-4
    end
    # the Fisher curvature of a trust-region search stays the curvature of the log-determinant
    dm = in_units(df[df.oral .== 0, :], 1.0e3)
    trust = NewtonInner(; curvature = FisherInformationCurvature(true), globalization = :trust_region)
    v0, g0 = NoLimits.objective_and_gradient(NoLimits.FOCEI(), dm, θ_in(1.0e3))
    v, g = NoLimits.objective_and_gradient(NoLimits.FOCEI(; inner_optimizer = trust), dm, θ_in(1.0e3))
    @test v ≈ v0 atol = 1.0e-4
    @test collect(g) ≈ collect(g0) rtol = 1.0e-3
    # the quantile search of a mixture with a weight of about 0 can fail
    mix = MixtureModel([Normal(0.0, 1.0), Normal(3.0, 1.0)], [1.0, 1.0e-17])
    dists = [[(; v = mix)], [(; f = Normal(0.0, 2.0))]]
    spread = NoLimits._laplace_prior_spread(dm, infos[1], θ_in(1.0e3), NoLimits.build_ll_cache(dm), (; θ_re = θ_in(1.0e3), dists))
    @test spread ≈ 2 * quantile(Normal(), 0.84)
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
