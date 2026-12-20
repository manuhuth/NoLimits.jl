using Test
using NoLimits
using OptimizationNLopt
using LikelihoodProfiler
using LinearAlgebra
using Distributions
using DataFrames
using ComponentArrays
using OptimizationOptimJL
using OptimizationBBO
using NoLimits.LineSearches
using FiniteDifferences
using ForwardDiff
using Random
using SciMLBase
import Optimisers
import Turing

# Laplace individual effects nested in sites with a Normal (x.s = 0) or Laplace (x.s = 1)
# effect; x.s = 2: mixtures with a Laplace component.
const _GHQ_LAPL_SITE_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.3, scale = :log)
        b = RealNumber(0.1, scale = :log)
        o = RealNumber(0.5, scale = :log)
    end
    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:s]; constant_on = [:SITE, :ID])
    end
    @randomEffects begin
        u = RandomEffect(ifelse(x.s == 1.0, Distributions.Laplace(0.0, o), Normal(0.0, o)); column = :SITE)
        η = RandomEffect(
            ifelse(
                x.s > 1.5, MixtureModel([Distributions.Laplace(0.0, b), Normal(0.0, 1.0)], [0.7, 0.3]),
                Distributions.Laplace(0.0, b)
            ); column = :ID
        )
    end
    @formulas begin
        y ~ Normal(a + u + η, σ)
    end
end

# Exact log marginal of one subject of `_GHQ_LAPL_MODEL`: the Normal likelihood is
# exp(lk) N(m; η, v), so the integral over each half-line of the Laplace prior is closed form.
function _ghq_gauss_stats(y, a, σ)
    n = length(y)
    m = sum(y) / n - a
    v = σ^2 / n
    lk = -n * log(2π * σ^2) / 2 - sum(x -> (x - a - m)^2, y) / (2σ^2) + log(2π * v) / 2
    return lk, m, v
end
function _ghq_lapl_exact(y::AbstractVector, a, σ, b)
    lk, m, v = _ghq_gauss_stats(y, a, σ)
    up = -m / b + v / (2b^2) + logcdf(Normal(), (m - v / b) / sqrt(v))
    dn = m / b + v / (2b^2) + logcdf(Normal(), -(m + v / b) / sqrt(v))
    mx = max(up, dn)
    return lk - log(2b) + mx + log(exp(up - mx) + exp(dn - mx))
end
_ghq_lapl_exact(dm, θ) = sum(g -> _ghq_lapl_exact(g.y, θ.a, θ.σ, θ.b), groupby(NoLimits.get_df(dm), :ID))
# the same for the mixture 0.7 Laplace(0, b) + 0.3 Normal(0, 1)
function _ghq_lmix_exact(y::AbstractVector, a, σ, b)
    lk, m, v = _ghq_gauss_stats(y, a, σ)
    l1 = log(0.7) + _ghq_lapl_exact(y, a, σ, b)
    l2 = log(0.3) + lk + logpdf(Normal(0.0, sqrt(1 + v)), m)
    return max(l1, l2) + log1p(exp(-abs(l1 - l2)))
end
_ghq_lmix_exact(dm, θ) = sum(g -> _ghq_lmix_exact(g.y, θ.a, θ.σ, θ.b), groupby(NoLimits.get_df(dm), :ID))

_simpson(f, lo, hi, n) =
    (hi - lo) / (3n) * sum(i -> (i in (0, n) ? 1 : isodd(i) ? 4 : 2) * f(lo + i * (hi - lo) / n), 0:n)
_simpson_split(f, lo, μ, hi, n) = _simpson(f, lo, μ, n) + _simpson(f, μ, hi, n)

_ghq_site_dm(ys, s) = DataModel(
    _GHQ_LAPL_SITE_MODEL,
    reduce(vcat, [DataFrame(SITE = "A", ID = "i$i", t = 1.0:length(y), y = y, s = s) for (i, y) in enumerate(ys)]);
    primary_id = :ID, time_col = :t
)
# Exact log marginal of one site: closed form in each η, Simpson's rule in u.
function _ghq_site_exact(ys, s, (a, σ, b, o))
    d = s == 1.0 ? Distributions.Laplace(0.0, o) : Normal(0.0, o)
    li = s > 1.5 ? _ghq_lmix_exact : _ghq_lapl_exact
    lf(u) = logpdf(d, u) + sum(y -> li(y, a + u, σ, b), ys)
    c = ForwardDiff.value(maximum(lf, -2.0:0.05:2.0))
    return c + log(_simpson_split(u -> exp(lf(u) - c), -4.0, 0.0, 4.0, 2000))
end

@testset "GHQuadrature with many Laplace random effects in a batch (#595)" begin
    # mass and quantile map of exp(-τ²/2 + β τ) with slope βu above and βl below 0
    for (βu, βl) in ((-1.0, 2.0), (-30.0, 25.0), (3.0, 40.0), (-50.0, -8.0))
        f(τ) = exp((τ > 0 ? βu : βl) * τ - τ^2 / 2 - NoLimits._kink_logmass(βu, βl)) / sqrt(2π)
        lo, hi = min(βl, 0.0) - 10, max(βu, 0.0) + 10
        I0 = _simpson_split(f, lo, 0.0, hi, 20000)
        for z in (-4.0, -0.5, 0.0, 1.5)
            τ, lq = NoLimits._kink_map(βu, βl, z)
            @test lq ≈ log(f(τ) / I0) atol = 1.0e-6
            below = τ <= 0 ? _simpson(f, lo, τ, 20000) : _simpson_split(f, lo, 0.0, τ, 20000)
            @test below / I0 ≈ cdf(Normal(), z) rtol = 1.0e-5
        end
    end
    arrow = [i == j || i == 1 || j == 1 ? -1.0 : 0.0 for i in 1:9, j in 1:9]
    @test NoLimits._kink_separator(arrow, collect(1:9)) == [1]
    @test isempty(NoLimits._kink_separator(arrow, collect(2:9)))
    @test length(NoLimits._kink_separator(-ones(9, 9), collect(1:9))) == 8

    rng = Random.Xoshiro(3)
    ys = [1.2 + 0.3 * randn(rng) .+ 0.3 .* randn(rng, 3) for _ in 1:8]
    fdm = central_fdm(5, 1; max_range = 1.0e-3)
    # the unsplit rule was off by more than 1; with a Laplace site effect -H is singular
    for s in (0.0, 1.0), b in (0.002, 0.05, 0.3), n in (3, 8)
        dm = _ghq_site_dm(ys[1:n], s)
        θ = ComponentArray(a = 1.0, σ = 0.3, b = b, o = 0.5)
        ex(v) = _ghq_site_exact(ys[1:n], s, v)
        @test (@test_logs min_level = Base.CoreLogging.Warn ghq_marginal(dm, θ; level = 3)) ≈ ex(collect(θ)) atol = 1.0e-6
        (b == 0.05 && n == 8) || continue
        gh = NoLimits.GHQuadrature(level = 3)
        v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(gh, dm, θ)
        obj(x) = NoLimits.objective_and_gradient(gh, dm, ComponentArray(x, getaxes(θ)))[1]
        @test collect(g) ≈ FiniteDifferences.grad(fdm, obj, collect(θ))[1] rtol = 1.0e-5
        @test collect(g) ≈ ForwardDiff.gradient(ex, collect(θ)) rtol = 1.0e-5
    end
end

@testset "Laplace with nested Laplace random effects (#618)" begin
    # log p(y, b) is concave: the mode is the point where the slope of the likelihood in η_i is
    # within ±1/b for η_i = 0 and sign(η_i)/b otherwise, and the slope in u is 0
    ys = [[2.1, 2.2, 2.2], [1.1, 1.1, 1.5], [1.6, 1.0, 0.9], [0.6, 0.9, 0.7], [0.4, 0.8, 0.4], [1.1, 1.4, 0.7]]
    θ = ComponentArray(a = 1.0, σ = 0.3, b = 0.05, o = 0.5)
    dm = _ghq_site_dm(ys, 0.0)
    e = [empirical_bayes(dm, θ, i) for i in eachindex(ys)]
    sl = [sum(y .- θ.a .- r.u .- r.η) / θ.σ^2 for (y, r) in zip(ys, e)]
    @test count(r -> r.η == 0, e) == 5   # individual 1 was held at 0, too (slope 34 > 1/b)
    @test all(r.η == 0 ? abs(x) <= 1 / θ.b : isapprox(x, sign(r.η) / θ.b; atol = 1.0e-6) for (x, r) in zip(sl, e))
    @test sum(sl) ≈ e[1].u / θ.o^2 atol = 1.0e-6
    # the check of stored modes rejects a kink coordinate whose slope does not hold it
    @test NoLimits._edge_projected_norm([12.0, 0.0], ([1, 2], [0, 0], [true, true])) == 12.0
    # warm starts next to the mode, all individuals at their kinks: the last Newton steps change
    # f by less than its rounding error, and the solve was given up at its start
    setup(d) = (NoLimits.build_re_batch_infos(d, NamedTuple())[2][1], NoLimits.build_re_batch_infos(d, NamedTuple())[3], NoLimits.build_likelihood_cache(d))
    info, cc, c = setup(dm)
    f = NoLimits._LaplaceLogfBatch(dm, info, θ, cc, c)
    bm = empirical_bayes(dm, θ)[1]
    ks = ([NaN; fill(nextfloat(0.0), 6)], [0.0; fill(2 / θ.b, 6)])
    held = findall(x -> abs(x) < 1.0e-6, bm)
    for k in 1:40
        b = copy(bm)
        b[1] += 10.0^(-6 - k / 13)
        b[held] .= 0.0
        r = NoLimits._edge_pin(f, b, nothing, fill(-Inf, 7), fill(Inf, 7), 1.0e-8; kinks = ks)
        @test r !== nothing && abs(NoLimits._logfb_gradient(f, r.b)[1]) < 1.0e-7
    end

    # exact for any number of individuals, also with a Laplace site effect (s = 1), where -H is
    # singular (the value was -Inf), and with a mixture per individual (s = 2, #607)
    for (s, n) in ((0.0, 1), (0.0, 2), (0.0, 6), (1.0, 2), (1.0, 6), (2.0, 6))
        d = _ghq_site_dm(ys[1:n], s)
        exs(v) = _ghq_site_exact(ys[1:n], s, v)
        gx = ForwardDiff.gradient(exs, collect(θ))
        @test (@test_logs min_level = Base.CoreLogging.Warn laplace_marginal(d, θ)) ≈ exs(collect(θ)) atol = 1.0e-6
        for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 1), NoLimits.GHQuadrature(level = 3))
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(m, d, θ)
            @test v ≈ exs(collect(θ)) atol = 1.0e-6
            @test collect(g) ≈ gx rtol = 1.0e-6
        end
    end
    # equal scales on both levels: the mode is not unique, the curvature of the free coordinates
    # is singular, and the Dual pass of GHQuadrature must not move along the flat direction
    dt = _ghq_site_dm([[-0.1, 0.1, 0.0], [2.2, 1.9, 2.1], [1.3, 1.1, 1.2]], 1.0)
    θt = ComponentArray(a = 1.0, σ = 0.3, b = 0.3, o = 0.3)
    info, cc, c = setup(dt)
    z = empirical_bayes(dt, θt)[1]
    b = [0.05; z[1] .+ z[2:4] .- 0.05]   # a mode with all coordinates off their kinks
    co = NoLimits._edge_coords(dt, info, θt, b, c)
    Hb = NoLimits._logfb_hessian(NoLimits._LaplaceLogfBatch(dt, info, θt, cc, c), b)
    Hb -= 1.0e-15 * maximum(abs, Hb) * I   # rounding that lets the Cholesky factorization succeed
    ev(t) = NoLimits._edge_values(dt, info, t, c, co)
    function moved(t)
        x = NoLimits._ghq_kink_center(NoLimits._LaplaceLogfBatch(dt, info, t, cc, c), b, Hb, co, ev(θt), ev(t))[1]
        @test maximum(abs, ForwardDiff.value.(x) - b) < 1.0e-7
        return sum(x)
    end
    cfg = ForwardDiff.GradientConfig(moved, θt, ForwardDiff.Chunk(θt), NoLimits._nl_tag(NoLimits._TagLogfTheta(), θt))
    @test maximum(abs, ForwardDiff.gradient(moved, θt, cfg, Val(false))) < 10   # 5e13 along the flat direction
    ex(n) = v -> _ghq_site_exact(ys[1:n], 0.0, v)
    # the curvature check of the Louis SEs (#584) uses the Laplace value only where it is accurate
    function curvature(n)
        fe = NoLimits.get_fixed(_GHQ_LAPL_SITE_MODEL)
        θt = NoLimits.get_transform(fe)(θ)
        A = Matrix(100.0I, 4, 4)
        note = NoLimits._louis_note(
            A, A, collect(propertynames(θt)), 500, :ok;
            A_segments = cat((A .* (1 + 0.42 * (-1)^j) for j in 1:10)...; dims = 3)
        )
        θmap = NoLimits._LouisThetaMap(getaxes(θt), θt, getaxes(θt), collect(propertynames(θt)), NoLimits.get_inverse_transform(fe))
        return NoLimits._louis_curvature(
            note, _ghq_site_dm(ys[1:n], 0.0), θmap, collect(θt); constants_re = NamedTuple(), penalty = NamedTuple(),
            extra_objective = nothing, ode_args = (), ode_kwargs = NamedTuple(), serialization = NoLimits.EnsembleSerial()
        ).curvature
    end
    xt = [θ.a; log.(collect(θ)[2:4])]
    for n in (2, 6)
        fn(x) = -ex(n)([x[1]; exp.(x[2:4])])
        @test curvature(n).q ≈ [(fn(xt + d) - 2 * fn(xt) + fn(xt - d)) / 0.01 for d in eachcol(Matrix(0.01I, 4, 4))] rtol = 1.0e-2
    end
end
