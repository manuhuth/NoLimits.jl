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

# Non-Gaussian RE families (transport-map coverage); one model per family,
# shared by the fit / get_random_effects / validation testsets.
const _GHQ_LOGN_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.5)
        σ = RealNumber(0.5, scale = :log)
        ω = RealNumber(0.6, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(LogNormal(0.0, ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(a * η, σ)
    end
end

const _GHQ_BETA_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(0.4)
        b = RealNumber(2.5)
        σ = RealNumber(0.3, scale = :log)
        α = RealNumber(2.0, scale = :log)
        β = RealNumber(5.0, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Beta(α, β); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + b * η, σ)
    end
end

const _GHQ_GAMMA_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(2.0)
        σ = RealNumber(0.4, scale = :log)
        α = RealNumber(2.0, scale = :log)
        θ = RealNumber(0.5, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Gamma(α, θ); column = :ID)
    end
    @formulas begin
        y ~ Normal(a * η, σ)
    end
end

const _GHQ_EXP_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.5)
        σ = RealNumber(0.4, scale = :log)
        θ = RealNumber(0.5, scale = :log)   # scale = 1/rate
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Exponential(θ); column = :ID)
    end
    @formulas begin
        y ~ Normal(a * η, σ)
    end
end

const _GHQ_WEIB_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.3, scale = :log)
        α = RealNumber(2.0, scale = :log)
        θ = RealNumber(1.5, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Weibull(α, θ); column = :ID)
    end
    @formulas begin
        y ~ Normal(a * η, σ)
    end
end

const _GHQ_TDIST_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.3, scale = :log)
        ν = RealNumber(5.0, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(TDist(ν); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end

# ============================================================
# STEP 1: nodes.jl — GH rule + Smolyak construction + cache
# ============================================================

# Second half of the GHQ tests (split from estimation_ghquadrature_tests.jl for
# CI shard balance; the halves run in different lanes and are self-contained —
# the shared model consts and grid helpers above are duplicated on purpose).
# ℝ-supported generic fallback (identity transport) — hits the generic branch.
const _GHQ_LAPL_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.2, scale = :log)
        b = RealNumber(0.5, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Distributions.Laplace(0.0, b); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end

# The same model with a constructor name that does not show the distribution: x.c = 0 Normal,
# 1 Laplace, 2 truncated Laplace, 3 mixture with a Laplace component. The location x.m * a and
# the truncation points x.lo * a, x.hi * a move with a.
const _GHQ_LAPL_IFELSE_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.2, scale = :log)
        b = RealNumber(0.5, scale = :log)
    end
    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:c, :m, :lo, :hi]; constant_on = :ID)
    end
    @randomEffects begin
        η = RandomEffect(
            ifelse(
                x.c > 2.5, MixtureModel([Distributions.Laplace(x.m * a, b), Normal(0.0, 1.0)], [0.7, 0.3]),
                ifelse(
                    x.c > 1.5, truncated(Distributions.Laplace(x.m * a, b), x.lo * a, x.hi * a),
                    ifelse(x.c > 0.5, Distributions.Laplace(x.m * a, b), Normal(0.0, b))
                )
            ); column = :ID
        )
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end
_ghq_ifelse_dm(df, c; m = 0.0, lo = -0.5, hi = 2.0) = DataModel(
    _GHQ_LAPL_IFELSE_MODEL, insertcols(df, :c => c, :m => m, :lo => lo, :hi => hi);
    primary_id = :ID, time_col = :t
)

# Two random effects: a truncated Laplace slope with a truncated Laplace (x.c = 0) or a
# LogNormal (x.c = 1) intercept.
const _GHQ_LAPL2_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.5, scale = :log)
        b = RealNumber(0.1, scale = :log)
    end
    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:c]; constant_on = :ID)
    end
    @randomEffects begin
        η = RandomEffect(
            ifelse(x.c < -0.5, Distributions.Laplace(0.0, b), truncated(Distributions.Laplace(0.0, b), -0.4, 0.9));
            column = :ID
        )
        κ = RandomEffect(
            ifelse(
                x.c > 0.5, LogNormal(0.0, 0.3),
                ifelse(x.c < -0.5, Gamma(1, 3b), truncated(Distributions.Laplace(0.0, b), -1.0, 2.0))
            );
            column = :ID
        )
    end
    @formulas begin
        y ~ Normal(a + κ + η * t, σ)
    end
end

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

# (0,∞)-supported generic fallback (exp transport) — hits the generic branch.
const _GHQ_INVG_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.5)
        σ = RealNumber(0.3, scale = :log)
        α = RealNumber(3.0, scale = :log)
        β = RealNumber(2.0, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(InverseGamma(α, β); column = :ID)
    end
    @formulas begin
        y ~ Normal(a * η, σ)
    end
end

# Assertion sets shared by several families.
function _ghq_family_fit_checks(res, dm)
    @test NoLimits.get_converged(res) isa Bool
    p = NoLimits.get_params(res; scale = :untransformed)
    return @test NoLimits.get_objective(res) < 1.0e6
end

function _ghq_family_re_checks(re, n_id)
    @test re isa NamedTuple && haskey(re, :η)
    return @test nrow(re.η) == n_id
end

# One entry per family. `fit`/`re` share the data-gen shell (per-id η via
# `eta`, iid N(0,1) noise mixed in by `y`); `nothing` skips that part.
const _GHQ_RE_FAMILY_CASES = [
    # LogNormal(0, ω): η = exp(ω z), z ~ N(0,1). The exp transport is nonlinear
    # (CompositeRE segment_fn), NOT the linear GaussianRE path; logcorrection = 0
    # only because the push-forward is exactly LogNormal (needs has_npf=true).
    (
        label = "LogNormal", model = _GHQ_LOGN_MODEL,
        fit = (
            seed = 42, n_id = 12, n_obs = 5,
            eta = (rng, n) -> exp.(0.5 .* randn(rng, n)),
            y = (η, ε) -> 2.0 .* η .+ 0.3 .* ε,
            check = (res, dm) -> begin
                _ghq_family_fit_checks(res, dm)
                p = NoLimits.get_params(res; scale = :untransformed)
                @test abs(p.a - 2.0) < 1.5  # a_true ballpark
            end
        ),
        re = (
            seed = 7, n_id = 8, n_obs = 4,
            eta = (rng, n) -> exp.(0.4 .* randn(rng, n)),
            y = (η, ε) -> 1.5 .* η .+ 0.2 .* ε,
            check = (re, n_id) -> begin
                @test re isa NamedTuple
                @test haskey(re, :η)
                @test nrow(re.η) == n_id
            end
        ),
        valid_y = [1.0, 1.1],
    ),
    # Beta(α, β): logistic transport of N(0,1).
    (
        label = "Beta", model = _GHQ_BETA_MODEL,
        fit = (
            seed = 99, n_id = 14, n_obs = 4,
            eta = (rng, n) -> rand(rng, Beta(2.0, 5.0), n),
            y = (η, ε) -> 0.5 .+ 2.0 .* η .+ 0.2 .* ε,
            check = _ghq_family_fit_checks,
        ),
        re = (
            seed = 55, n_id = 8, n_obs = 5,
            eta = (rng, n) -> rand(rng, Beta(2.0, 4.0), n),
            y = (η, ε) -> 1.0 .+ 2.0 .* η .+ 0.15 .* ε,
            check = (re, n_id) -> begin
                @test re isa NamedTuple
                @test haskey(re, :η)
                @test nrow(re.η) == n_id
                # EB modes in (0, 1); column :η_1 (flatten of 1-elem output)
                @test all(0.0 .< re.η.η_1 .< 1.0)
            end
        ),
        valid_y = [0.5, 0.6],
    ),
    (
        label = "Gamma", model = _GHQ_GAMMA_MODEL,
        fit = (
            seed = 301, n_id = 14, n_obs = 4,
            eta = (rng, n) -> rand(rng, Gamma(3.0, 0.5), n),
            y = (η, ε) -> 2.0 .* η .+ 0.3 .* ε,
            check = _ghq_family_fit_checks,
        ),
        re = (
            seed = 302, n_id = 8, n_obs = 4,
            eta = (rng, n) -> rand(rng, Gamma(2.0, 1.0), n),
            y = (η, ε) -> 1.5 .* η .+ 0.2 .* ε,
            check = _ghq_family_re_checks,
        ),
        valid_y = [1.0, 1.5],
    ),
    (
        label = "Exponential", model = _GHQ_EXP_MODEL,
        fit = (
            seed = 401, n_id = 12, n_obs = 4,
            eta = (rng, n) -> rand(rng, Exponential(1 / 2.0), n),
            y = (η, ε) -> 1.5 .* η .+ 0.3 .* ε,
            check = (res, dm) -> begin
                @test NoLimits.get_converged(res) isa Bool
                p = NoLimits.get_params(res; scale = :untransformed)
            end
        ),
        re = (
            seed = 402, n_id = 8, n_obs = 4,
            eta = (rng, n) -> rand(rng, Exponential(0.5), n),
            y = (η, ε) -> 2.0 .* η .+ 0.2 .* ε,
            check = nothing,
        ),
        valid_y = nothing,
    ),
    (
        label = "Weibull", model = _GHQ_WEIB_MODEL,
        fit = (
            seed = 501, n_id = 14, n_obs = 4,
            eta = (rng, n) -> rand(rng, Weibull(2.0, 1.5), n),
            y = (η, ε) -> 1.0 .* η .+ 0.3 .* ε,
            check = _ghq_family_fit_checks,
        ),
        re = (
            seed = 502, n_id = 8, n_obs = 4,
            eta = (rng, n) -> rand(rng, Weibull(2.0, 1.0), n),
            y = (η, ε) -> η .+ 0.2 .* ε,
            check = nothing,
        ),
        valid_y = nothing,
    ),
    # TDist(ν): heavy-tailed, ℝ-supported — identity transport.
    (
        label = "TDist", model = _GHQ_TDIST_MODEL,
        fit = (
            seed = 601, n_id = 14, n_obs = 4,
            eta = (rng, n) -> rand(rng, TDist(5.0), n),
            y = (η, ε) -> 1.0 .+ η .+ 0.3 .* ε,
            check = _ghq_family_fit_checks,
        ),
        re = (
            seed = 602, n_id = 8, n_obs = 5,
            eta = (rng, n) -> rand(rng, TDist(4.0), n),
            y = (η, ε) -> 0.5 .+ η .+ 0.2 .* ε,
            check = _ghq_family_re_checks,
        ),
        valid_y = nothing,
    ),
    (
        label = "Laplace", model = _GHQ_LAPL_MODEL,
        fit = (
            seed = 701, n_id = 12, n_obs = 4,
            eta = (rng, n) -> rand(rng, Distributions.Laplace(0.0, 0.5), n),
            y = (η, ε) -> 1.0 .+ η .+ 0.2 .* ε,
            check = (res, dm) -> begin
                @test NoLimits.get_converged(res) isa Bool
            end
        ),
        re = nothing,
        valid_y = nothing,
    ),
    # InverseGamma: fit + EB extraction smoke test (no assertions originally).
    (
        label = "InverseGamma", model = _GHQ_INVG_MODEL,
        fit = (
            seed = 702, n_id = 12, n_obs = 4,
            eta = (rng, n) -> rand(rng, InverseGamma(3.0, 2.0), n),
            y = (η, ε) -> 1.5 .* η .+ 0.3 .* ε,
            check = (res, dm) -> NoLimits.get_random_effects(dm, res),
        ),
        re = nothing,
        valid_y = nothing,
    ),
]

# Data-gen shell shared by the fit and EB runs of every family.
function _ghq_family_dm(model, spec)
    rng = MersenneTwister(spec.seed)
    ids = repeat(1:(spec.n_id), inner = spec.n_obs)
    η_i = spec.eta(rng, spec.n_id)
    yobs = spec.y(η_i[ids], randn(rng, spec.n_id * spec.n_obs))
    tobs = repeat(1:(spec.n_obs), spec.n_id) .* 1.0
    df = DataFrame(ID = ids, t = tobs, y = yobs)
    return DataModel(model, df; primary_id = :ID, time_col = :t)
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

@testset "Gamma site effect next to several levels of a mixture (#607)" begin
    # no split rule exists for this batch: the value is approximate and a warning says so
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            u = RandomEffect(Gamma(1.2, 0.5); column = :SITE)
            η = RandomEffect(MixtureModel([Distributions.Laplace(0.0, 0.3), Normal(0.0, 1.0)], [0.7, 0.3]); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + u + η, σ)
        end
    end
    ys = ([2.0, 2.1, 1.9], [1.5, 1.6, 1.2], [2.5, 2.2, 2.6])
    df = reduce(vcat, [DataFrame(SITE = "A", ID = "i$i", t = 1.0:3.0, y = y) for (i, y) in enumerate(ys)])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_params(dm; scale = :untransformed)
    v = @test_logs (:warn, r"the quadrature rule is not split there") match_mode = :any ghq_marginal(dm, θ; level = 5)
    @test isfinite(v)
    # Laplace expands at the mode with Normal densities in place of the mixtures, near u = 0
    @test_logs (:warn, r"behaves like a power") match_mode = :any fit_model(dm, NoLimits.Laplace(); constants = (; σ = 0.3))
end

@testset "kinks of truncated and mixture random effects (#607)" begin
    L = Distributions.Laplace(0.2, 0.3)
    mix = MixtureModel([L, Normal(0.0, 1.0), Distributions.Laplace(1.0, 0.5)], [0.5, 0.2, 0.3])
    nested = MixtureModel([truncated(L, -1.0, 2.0), L], [0.4, 0.6])
    # locations and slope drops against one-sided differences of the log density
    for (d, locs) in (
            (L, [0.2]), (truncated(L, -1.0, 2.0), [0.2]), (truncated(L; upper = 1.0), [0.2]), (mix, [0.2, 1.0]),
            (truncated(mix, -1.0, 0.5), [0.2]), (nested, [0.2]), (-2.0 * truncated(L, -1.0, 2.0) + 0.5, [0.1]),
            (truncated(L, 0.2, 2.0), Float64[]), (truncated(L, 0.5, 2.0), Float64[]), (Normal(), Float64[]),
        )
        ks = NoLimits._re_kinks(d)
        @test Float64[k[1] for k in ks] ≈ locs
        for (μ, drop) in ks
            h = 1.0e-5
            @test (2 * logpdf(d, μ) - logpdf(d, μ - h) - logpdf(d, μ + h)) / h ≈ drop rtol = 1.0e-4
        end
    end
    @test length(NoLimits._kink_marginals(product_distribution([L, L]))) == 2
    # Φc(z) - ∫_z^∞ φ(t) exp(-δ(t - z)) dt by the midpoint rule
    for (z, δ) in ((0.0, 1.0), (1.0, 3.0), (2.5, 0.5))
        ts = (z + 0.0005):0.001:(z + 12)
        @test NoLimits._re_kink_excess(z, δ) ≈
            0.001 * sum(t -> pdf(Normal(), t) * (1 - exp(-δ * (t - z))), ts) rtol = 1.0e-5
    end

    # the components add up to the density, also after truncation and affine maps, with
    # truncated components (#629) and with a component outside the bounds
    tmix = MixtureModel(
        [truncated(Distributions.Laplace(0.0, 1.0), -1.0, 1.0), Normal(0.0, 1.0), truncated(L; lower = 0.15)], [0.5, 0.2, 0.3]
    )
    for d in (
            mix, nested, truncated(mix, -0.8, 1.5), truncated(mix; lower = 3.0), -1.5 * mix + 0.2,
            -1.5 * truncated(mix, -0.8, 1.5) + 0.2, truncated(-1.5 * mix + 0.2, -0.5, 1.0),
            truncated(tmix, -0.5, 2.0), truncated(tmix; upper = 0.6), -1.5 * truncated(tmix, -0.5, 2.0) + 0.2,
            truncated(MixtureModel([truncated(tmix, -0.9, 1.8), Normal()], [0.5, 0.5]), -0.8, 1.5),
            truncated(MixtureModel([truncated(L, 1.0, 2.0), mix], [0.5, 0.5]), -1.0, 0.5),
        )
        @test NoLimits._kink_composite(d)
        ps = NoLimits._kink_parts(d)
        @test sum(p -> exp(p[1]), ps) ≈ 1
        for x in filter(x -> insupport(d, x), [-1.9, -0.7, 0.05, 0.4, 0.9, 3.2])
            @test log(sum(p -> exp(p[1]) * pdf(p[2], x), ps)) ≈ logpdf(d, x) rtol = 1.0e-10
        end
    end
    @test !any(NoLimits._kink_composite, (L, truncated(L, -1.0, 2.0), MixtureModel([Normal()], [1.0]), Normal()))
    @test NoLimits._kink_composite(MixtureModel([Normal(), Normal(1.0)]))
    @test NoLimits._nest_mix_possible(MixtureModel([Normal(), Normal(1.0)]))
    @test !NoLimits._nest_mix_possible(MixtureModel([Cauchy(), Cauchy(1.0)]))
    # exact and expected curvature of a component: a term far above the other one is bounded
    bounded(v) = NoLimits._kink_bounded((v = v, g = [5.0]), grad -> (v = 1.0, g = grad ? [2.0] : nothing))
    @test bounded(1.2) == (v = 1.2, g = [5.0])
    @test bounded(9.0).v ≈ 1.5 && bounded(-9.0).v == -9.0 && bounded(Inf) == (v = 1.5, g = [2.0])
    for v in (1.3, 1.6, 0.6)
        @test (bounded(v + 1.0e-6).v - bounded(v - 1.0e-6).v) / 2.0e-6 ≈ (bounded(v).g[1] - 2) / 3 rtol = 1.0e-6
    end
    # the weights are the masses of the components between the bounds, by the midpoint rule
    # over the components (#629)
    m = [w * sum(x -> pdf(c, x), -0.4995:0.001:2.0) for (w, c) in zip(probs(tmix), components(tmix))]
    @test [exp(p[1]) for p in NoLimits._kink_parts(truncated(tmix, -0.5, 2.0))] ≈ m ./ sum(m) rtol = 1.0e-5

    # A mixture with a Laplace component is integrated by component, which is exact for the
    # Gaussian likelihood.
    spec = only(c.fit for c in _GHQ_RE_FAMILY_CASES if c.label == "Laplace")
    dm3 = _ghq_ifelse_dm(NoLimits.get_df(_ghq_family_dm(_GHQ_LAPL_MODEL, spec)), 3.0)
    fdm = central_fdm(5, 1; max_range = 1.0e-3)
    for b in (1.0e-4, 0.05, 0.8)
        θ = ComponentArray(a = 1.0, σ = 0.2, b = b)
        ex(v) = _ghq_lmix_exact(dm3, ComponentArray(v, getaxes(θ)))
        gx = ForwardDiff.gradient(ex, collect(θ))
        @test (@test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dm3, θ)) ≈ ex(collect(θ)) rtol = 1.0e-8
        @test (@test_logs min_level = Base.CoreLogging.Warn ghq_marginal(dm3, θ)) ≈ ex(collect(θ)) rtol = 1.0e-8
        @test collect(laplace_marginal_gradient(dm3, θ)[2]) ≈ gx rtol = 1.0e-6
        for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 1), NoLimits.GHQuadrature(level = 3))
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(m, dm3, θ)
            @test v ≈ ex(collect(θ)) rtol = 1.0e-8
            @test collect(g) ≈ gx rtol = 1.0e-6
            b == 0.05 || continue
            obj(x) = NoLimits.objective_and_gradient(m, dm3, ComponentArray(x, getaxes(θ)))[1]
            @test collect(g) ≈ FiniteDifferences.grad(fdm, obj, collect(θ))[1] rtol = 1.0e-5
        end
    end
    θs = ComponentArray(a = 1.0, σ = 0.2, b = 0.05)
    gu(v) = collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm3, ComponentArray(v, getaxes(θs)))[2])
    @test ForwardDiff.jacobian(gu, collect(θs)) ≈
        ForwardDiff.hessian(v -> _ghq_lmix_exact(dm3, ComponentArray(v, getaxes(θs))), collect(θs)) rtol = 1.0e-5
    unsplit = r"lie at or near the location of a `Distributions.Laplace` random-effect distribution"
    for m in (NoLimits.Laplace(), NoLimits.GHQuadrature(level = 3))
        logs, res = Test.collect_test_logs(() -> fit_model(dm3, m; theta_0_untransformed = θs, constants = (; b = 0.05)))
        @test !any(l -> occursin(unsplit, string(l.message)), logs)
        @test NoLimits.get_converged(res) === true
        θ̂ = NoLimits.get_params(res; scale = :untransformed)
        @test NoLimits.get_objective(res) ≈ -_ghq_lmix_exact(dm3, θ̂) rtol = 1.0e-7
        @test all(abs.(ForwardDiff.gradient(v -> _ghq_lmix_exact(dm3, ComponentArray(a = v[1], σ = v[2], b = 0.05)), [θ̂.a, θ̂.σ])) .< 1.0e-3)
        @test get_marginal_likelihood(res; level = 3) ≈ -NoLimits.get_objective(res) rtol = 1.0e-7
    end

    # several levels of the mixture in one batch
    dms = _ghq_site_dm([[1.02, 0.9, 1.1], [0.95, 1.05, 1.0]], 2.0)
    θ2 = ComponentArray(a = 1.0, σ = 0.2, b = 0.05, o = 0.1)
    ex2(v) = _ghq_site_exact([[1.02, 0.9, 1.1], [0.95, 1.05, 1.0]], 2.0, v)
    H = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(NoLimits.Laplace(), dms, θ2; hessian = true)
    @test H[3] ≈ ForwardDiff.hessian(ex2, collect(θ2)) rtol = 1.0e-4
    for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 1))
        logs, res = Test.collect_test_logs(() -> fit_model(dms, m; theta_0_untransformed = θ2, constants = (; σ = 0.2, b = 0.05, o = 0.1)))
        @test !any(l -> l.level >= Base.CoreLogging.Warn, logs)
        @test NoLimits.get_converged(res) === true
        θ̂ = NoLimits.get_params(res; scale = :untransformed)
        @test NoLimits.get_objective(res) ≈ -ex2(collect(θ̂)) atol = 1.0e-6
        @test abs(ForwardDiff.derivative(a -> ex2([a, 0.2, 0.05, 0.1]), θ̂.a)) < 1.0e-3
    end
    # levels fixed by `constants_re` next to eight free ones (256 combinations of components)
    y9 = [1.0 .+ 0.1 * i .+ [0.02, -0.1, 0.1] for i in -4:4]
    fixed = (; η = (; i1 = 0.1))
    function ex9(a, σ, b, o)
        li(u) = sum(x -> logpdf(Normal(a + u + 0.1, σ), x), y9[1]) + sum(y -> _ghq_lmix_exact(y, a + u, σ, b), y9[2:end])
        c = maximum(u -> li(u) + logpdf(Normal(0.0, o), u), -2.0:0.05:2.0)
        return c + log(_simpson(u -> exp(li(u) + logpdf(Normal(0.0, o), u) - c), -4.0, 4.0, 4000))
    end
    dm9 = _ghq_site_dm(y9, 2.0)
    θ9 = ComponentArray(a = 1.0, σ = 0.2, b = 0.05, o = 0.5)
    @test (@test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dm9, θ9; constants_re = fixed)) ≈ ex9(θ9...) atol = 1.0e-6
    @test (@test_logs min_level = Base.CoreLogging.Warn ghq_marginal(dm9, θ9; level = 2, constants_re = fixed)) ≈ ex9(θ9...) atol = 1.0e-6
    # modes at the kinks of the mixtures, whose log density is convex next to them: they meet the
    # EBE tolerance and do not count as split modes, since only the rest is expanded
    θf = ComponentArray(a = 0.9, σ = 0.3, b = 0.2, o = 0.5)
    logs, res = Test.collect_test_logs(() -> fit_model(dm9, NoLimits.Laplace(); theta_0_untransformed = θf, constants = (; σ = 0.3, b = 0.2, o = 0.5)))
    @test !any(l -> l.level >= Base.CoreLogging.Warn, logs)
    @test NoLimits.get_converged(res) === true
    # a kink far from every mode, or of a negligible slope drop, is not reported
    for θ in (ComponentArray(a = 5.0, σ = 0.2, b = 0.5, o = 0.01), ComponentArray(a = 1.0, σ = 0.2, b = 500.0, o = 0.5))
        @test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dms, θ)
        @test_logs min_level = Base.CoreLogging.Warn ghq_marginal(dms, θ; level = 2)
    end
end

@testset "mixtures of normal random effects are integrated by component" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            m = RealNumber(0.6)
            s = RealNumber(0.25; scale = :log)
            o = RealNumber(0.3; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([Normal(-0.8, s), Normal(m, 0.5)], [0.4, 0.6]); column = :ID)
            γ = RandomEffect(Normal(0.0, o); column = :SITE)
        end
        @formulas begin
            y ~ Normal(η + γ, 0.4)
        end
    end
    id, y = repeat(1:4; inner = 2), [-0.9, -0.4, 0.8, 1.1, 0.1, -0.2, 0.3, 0.9]
    # linear in the random effects: sum over all combinations of the components of a site
    function exact(v, site, batch = site)
        m, s, o = v
        return sum(unique(batch)) do u
            r = findall(==(u), batch)
            ids = unique(id[r])
            l = map(vec(collect(Iterators.product(fill(1:2, length(ids))...)))) do c
                k = [c[findfirst(==(id[i]), ids)] for i in r]
                S = [o^2 * (site[i] == site[j]) + (i == j) * 0.16 + (id[i] == id[j]) * (k[p] == 1 ? s : oftype(s, 0.5))^2 for (p, i) in enumerate(r), j in r]
                sum(j -> log((0.4, 0.6)[j]), c) + logpdf(MvNormal([j == 1 ? oftype(m, -0.8) : m for j in k], Symmetric(S)), y[r])
            end
            maximum(l) + log(sum(exp, l .- maximum(l)))
        end
    end
    θ = ComponentArray(m = 0.6, s = 0.25, o = 0.3)
    for site in (id, [1, 1, 1, 1, 2, 2, 2, 2])   # one and two persons per site
        dm = DataModel(model, DataFrame(ID = id, SITE = site, t = repeat(1.0:2.0, 4), y = y); primary_id = :ID, time_col = :t)
        gx = ForwardDiff.gradient(v -> exact(v, site), collect(θ))
        for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 3))
            v, g = NoLimits.objective_and_gradient(m, dm, θ)
            @test v ≈ exact(collect(θ), site) rtol = 1.0e-8
            @test collect(g) ≈ gx rtol = 1.0e-6
        end
    end
    # crossed with the sites: two and three shared effects
    for site in ([1, 2, 1, 2, 1, 2, 1, 2], [1, 2, 2, 3, 3, 1, 1, 2])
        dm = DataModel(model, DataFrame(ID = id, SITE = site, t = repeat(1.0:2.0, 4), y = y); primary_id = :ID, time_col = :t)
        gx = ForwardDiff.gradient(v -> exact(v, site, ones(8)), collect(θ))
        for m in (NoLimits.Laplace(), NoLimits.FOCEI())
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(m, dm, θ)
            @test v ≈ exact(collect(θ), site, ones(8)) rtol = 1.0e-8
            @test collect(g) ≈ gx rtol = 1.0e-6
        end
    end

    # Data between two narrow components: the shared effects have distant modes, one per component.
    # One, two and three shared effects.
    narrow = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            m = RealNumber(1.0)
            s = RealNumber(0.1; scale = :log)
            o = RealNumber(1.0; scale = :log)
            σ = RealNumber(0.1; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([Normal(-1.0, s), Normal(m, s)], [0.5, 0.5]); column = :ID)
            γ = RandomEffect(Normal(0.0, o); column = :SITE)
        end
        @formulas begin
            y ~ Normal(η + γ, σ)
        end
    end
    θn = ComponentArray(m = 1.0, s = 0.1, o = 1.0, σ = 0.1)
    for (idn, siten, yn) in (([1, 2], [1, 1], [0.1, 0.15]), ([1, 1, 2, 2], [1, 2, 1, 2], [0.1, 0.0, 0.15, 0.05]), (repeat(1:2; inner = 3), repeat(1:3, 2), [0.1, 0.0, 0.2, 0.15, 0.05, 0.1]))
        function exn(v)
            m, s, o, σ = v
            S = [o^2 * (siten[i] == siten[j]) + s^2 * (idn[i] == idn[j]) + σ^2 * (i == j) for i in eachindex(yn), j in eachindex(yn)]
            l = [logpdf(MvNormal([k[i] == 1 ? oftype(m, -1.0) : m for i in idn], Symmetric(S)), yn) - 2 * log(2) for k in Iterators.product(1:2, 1:2)]
            return maximum(l) + log(sum(exp, l .- maximum(l)))
        end
        length(yn) == 2 && @test exn(collect(θn)) ≈ -1.453 atol = 1.0e-3
        dm = DataModel(narrow, DataFrame(ID = idn, SITE = siten, t = 1.0:length(yn), y = yn); primary_id = :ID, time_col = :t)
        for m in (NoLimits.Laplace(), NoLimits.FOCEI())
            v, g = NoLimits.objective_and_gradient(m, dm, θn)
            @test v ≈ exn(collect(θn)) rtol = 1.0e-8
            @test collect(g) ≈ ForwardDiff.gradient(exn, collect(θn)) rtol = 1.0e-6
        end
    end
    # An outcome without an expected curvature: one quadratic for all components, because the exact curvature at a
    # component that the data contradict gives values that are far too high.
    heavy = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            m = RealNumber(1.0)
            o = RealNumber(0.5; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([Normal(-1.0, 0.3), Normal(m, 0.3)], [0.5, 0.5]); column = :ID)
            γ = RandomEffect(Normal(0.0, o); column = :SITE)
        end
        @formulas begin
            y ~ LocationScale(η + γ, 0.3, TDist(3.0))
        end
    end
    dt(e, y) = logpdf(LocationScale(e, 0.3, TDist(3.0)), y)
    zt = -7.0:0.1:7.0
    for yt in ([1.0, 1.1, -1.0, -0.9, 1.2, 0.8], [1.5, 1.6, -0.5, -0.4, 1.3, 1.4])
        pt(k, g) = sum(0.05 * pdf(Normal(), u) * exp(dt(c + 0.3u + g, yt[2k - 1]) + dt(c + 0.3u + g, yt[2k])) for u in zt, c in (-1.0, 1.0))
        dm = DataModel(heavy, DataFrame(ID = repeat(1:3; inner = 2), SITE = 1, t = 1.0:6.0, y = yt); primary_id = :ID, time_col = :t)
        v = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, ComponentArray(m = 1.0, o = 0.5))[1]
        @test v ≈ log(sum(0.1 * pdf(Normal(), g) * prod(k -> pt(k, 0.5g), 1:3) for g in zt)) atol = 0.3
    end
    # Log-normal components have no such quadratic: the value depends on the expansion point, and a warning says so.
    heavy_positive = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            m = RealNumber(1.4)
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([LogNormal(0.0, 0.2), LogNormal(m, 0.2)], [0.5, 0.5]); column = :ID)
            γ = RandomEffect(Normal(0.0, 0.5); column = :SITE)
        end
        @formulas begin
            y ~ LocationScale(η + γ, 0.3, TDist(3.0))
        end
    end
    dm = DataModel(
        heavy_positive, DataFrame(ID = repeat(1:3; inner = 2), SITE = 1, t = 1.0:6.0, y = [2.3, 1.9, 2.2, 1.8, 3.2, 2.6]); primary_id = :ID, time_col = :t
    )
    depends = r"depends on the point at which the components are expanded"
    @test_logs (:warn, depends) match_mode = :any NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, ComponentArray(m = 1.4))
    # the integral over the shared effects: the sum over all combinations against the lattice and, with one
    # mode, against the Laplace approximation of many persons
    rngq = Xoshiro(3)
    for (n, sep) in ((1, 0.5), (1, 30.0), (2, 0.5), (2, 5.0))
        quads = [(collect(1:n), [(A = randn(rngq, n, n); (randn(rngq), sep .* randn(rngq, n), A * A' + 0.1 * I)) for _ in 1:3]) for _ in 1:4]
        pts, lv = NoLimits._mix_lattice(quads, n)
        l = [first(NoLimits._mix_phi(quads, x)) for x in pts]
        @test maximum(l) + log(sum(exp, l .- maximum(l))) + lv ≈ NoLimits._mix_combinations(quads, quads, n) rtol = 1.0e-10
    end
    # negative curvature is cut off, with the derivative of the cut matrix
    Ms(t) = [1.0 + t 0.5; 0.5 -0.3 + t^2]
    @test NoLimits._mix_psd([2.0 0.5; 0.5 1.0]) == [2.0 0.5; 0.5 1.0]
    @test eigvals(Symmetric(NoLimits._mix_psd(Ms(0.2)))) ≈ [0.0, eigmax(Ms(0.2))] atol = 1.0e-12
    @test ForwardDiff.derivative(t -> NoLimits._mix_psd(Ms(t)), 0.2) ≈
        (NoLimits._mix_psd(Ms(0.2 + 1.0e-6)) - NoLimits._mix_psd(Ms(0.2 - 1.0e-6))) / 2.0e-6 rtol = 1.0e-6

    # log-normal components take the same way in log b, gamma components have none
    positive = @Model begin
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:gam]; constant_on = [:SITE, :ID])
        end
        @fixedEffects begin
            m = RealNumber(1.4)
            q = RealNumber(0.4)
            o = RealNumber(0.3; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(
                ifelse(
                    x.gam > 0.5, MixtureModel([Gamma(9.0, 0.1), Gamma(40.0, 0.1)], [1 - q, q]),
                    MixtureModel([LogNormal(0.0, 0.2), LogNormal(m, 0.2)], [1 - q, q])
                ); column = :ID
            )
            γ = RandomEffect(Normal(0.0, o); column = :SITE)
        end
        @formulas begin
            y ~ Normal(η + γ, 0.5)
        end
    end
    yp = [0.9, 1.4, 4.3, 3.9, 2.2, 2.0, 1.2, 0.8]
    pos(gam) = DataModel(
        positive, DataFrame(ID = id, SITE = [1, 1, 1, 1, 2, 2, 2, 2], t = repeat(1.0:2.0, 4), y = yp, gam = gam); primary_id = :ID, time_col = :t
    )
    θp = ComponentArray(m = 1.4, q = 0.4, o = 0.3)
    xs = -8.0:0.02:8.0
    lik(u, ys) = sum(w * 0.02 * sum(pdf(Normal(), z) * prod(v -> pdf(Normal(exp(c + 0.2z) + u, 0.5), v), ys) for z in xs) for (w, c) in ((0.6, 0.0), (0.4, 1.4)))
    ex = sum(log(0.02 * sum(pdf(Normal(), z) * lik(0.3z, yp[r]) * lik(0.3z, yp[r .+ 2]) for z in xs)) for r in (1:2, 5:6))
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(m, pos(0.0), θp)
        @test v ≈ ex atol = 0.1
        obj(x) = NoLimits.objective_and_gradient(m, pos(0.0), ComponentArray(x, getaxes(θp)))[1]
        @test collect(g) ≈ FiniteDifferences.grad(central_fdm(5, 1; max_range = 1.0e-3), obj, collect(θp))[1] rtol = 1.0e-5
    end
    unsplit = r"components cannot be integrated separately"
    for (gam, m) in ((1.0, NoLimits.Laplace()), (0.0, NoLimits.GHQuadrature(level = 2)))
        @test_logs (:warn, unsplit) match_mode = :any NoLimits.objective_and_gradient(m, pos(gam), θp)
        logs, res = Test.collect_test_logs(() -> fit_model(pos(gam), m; constants = (; m = 1.4, q = 0.4)))
        @test any(l -> occursin(unsplit, string(l.message)), logs)
        @test NoLimits.get_converged(res) === false
    end

    # Data that contradict a component: with the exact curvature it has no integral (two persons at
    # a site), and a weight of 0 adds nothing to the value, but its derivative counts.
    steep = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            q = RealNumber(0.1)
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([Normal(0.0, 0.1), Normal(0.0, 3.0)], [1 - q, q]); column = :ID)
            γ = RandomEffect(Normal(0.0, 0.3); column = :SITE)
        end
        @formulas begin
            y ~ Normal(exp(η + γ), 3.0)
        end
    end
    z = -12.0:0.005:12.0
    person(q, y, g) = 0.005 * sum(((1 - q) * pdf(Normal(0, 0.1), x) + q * pdf(Normal(0, 3), x)) * pdf(Normal(exp(x + g), 3), y) for x in z)
    log_lik(q, ys) = log(0.05 * sum(pdf(Normal(0, 0.3), g) * prod(y -> person(q, y, g), ys) for g in -1.8:0.05:1.8))
    for site in ([1, 1], [1, 2])
        dm = DataModel(steep, DataFrame(ID = 1:2, SITE = site, t = 0.0, y = [4.0, 4.2]); primary_id = :ID, time_col = :t)
        ex(q) = site[1] == site[2] ? log_lik(q, [4.0, 4.2]) : log_lik(q, [4.0]) + log_lik(q, [4.2])
        for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 5))
            f(q) = NoLimits.objective_and_gradient(m, dm, ComponentArray(q = q))
            @test f(0.1)[1] ≈ ex(0.1) atol = 0.3
            v, g = f(0.0)
            @test v ≈ ex(0.0) atol = 0.05
            @test g.q ≈ (f(1.0e-6)[1] - v) / 1.0e-6 rtol = 1.0e-3
        end
    end
end

@testset "a mixture with a Laplace component next to a Normal random effect (#607)" begin
    # two coordinates in the batch, a Gaussian likelihood: each component is integrated exactly
    θ = ComponentArray(a = 1.0, σ = 0.3, b = 0.05, o = 0.5)
    for y in ([1.1, 0.8, 1.2], [2.1, 2.2, 2.2])   # η at its kink; η away from it
        dm = _ghq_site_dm([y], 2.0)
        ex(v) = _ghq_site_exact([y], 2.0, v)
        gx = ForwardDiff.gradient(ex, collect(θ))
        @test (@test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dm, θ)) ≈ ex(collect(θ)) atol = 1.0e-6
        for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 3))
            v, g = NoLimits.objective_and_gradient(m, dm, θ)
            @test v ≈ ex(collect(θ)) atol = 1.0e-6
            @test collect(g) ≈ gx rtol = 1.0e-6
        end
    end
end

@testset "the integral is split at the kink of a truncated Laplace random effect (#607)" begin
    # nodes of the two-sided truncated normal: ∫_lo^w q = Φ(z) ∫_lo^hi q, w inside, finite partials
    for (β, lo, hi) in ((0.0, -1.0, 2.0), (-30.0, 0.0, 1.5), (40.0, -3.0, 0.1), (2.0, 1.0, 1.0 + 1.0e-9)), z in (-9.0, -1.0, 0.0, 2.5, 9.0)
        w, lq = NoLimits._tn_map(β, lo, hi, z)
        @test lo <= w <= hi
        lZ = NoLimits._edge_logint(lo, hi, β)
        @test lq ≈ β * w - w^2 / 2 - log(2π) / 2 - lZ rtol = 1.0e-10 atol = 1.0e-10
        hi - lo > 0.1 && abs(z) < 5 &&
            @test NoLimits._edge_logint(lo, w, β) - lZ ≈ logcdf(Normal(), z) rtol = 1.0e-9 atol = 1.0e-11
        fz(v) = collect(NoLimits._tn_map(v[1], v[2], v[3], z))
        J = ForwardDiff.jacobian(fz, [β, lo, hi])
        @test all(isfinite, J)
        hi - lo > 0.1 && abs(z) < 5 &&
            @test J ≈ FiniteDifferences.jacobian(central_fdm(5, 1; max_range = 1.0e-3), fz, [β, lo, hi])[1] rtol = 1.0e-6
    end
    spec = only(c.fit for c in _GHQ_RE_FAMILY_CASES if c.label == "Laplace")
    base = NoLimits.get_df(_ghq_family_dm(_GHQ_LAPL_MODEL, spec))
    function exact(v, m0, lo0, hi0)
        a, σ, b = v
        m, lo, hi = m0 * a, lo0 * a, hi0 * a
        d = truncated(Distributions.Laplace(m, b), lo, hi)
        return sum(groupby(base, :ID)) do g
            f(η) = exp(sum(y -> logpdf(Normal(a + η, σ), y), g.y) - abs(η - m) / b)
            log(_simpson_split(f, lo, m, hi, 4000)) - log(2b) - log(cdf(d.untruncated, hi) - cdf(d.untruncated, lo))
        end
    end
    methods = (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 1), NoLimits.GHQuadrature(level = 4))
    θ = ComponentArray(a = 1.0, σ = 0.2, b = 0.05)
    fdm = central_fdm(5, 1; max_range = 1.0e-3)
    states = Set{Int}()
    # kink inside, next to either truncation point (also one at 0, where the piece between
    # them has length 0 after rounding), and modes on the truncation points
    for (m, lo, hi) in (
            (0.0, -0.5, 2.0), (0.02, 0.02 - 1.0e-7, 0.6), (0.02, -0.2, 0.02 + 1.0e-12), (0.0, -0.05, 0.04),
            (1.0e-30, 0.0, 2.0),
        )
        dm = _ghq_ifelse_dm(base, 2.0; m, lo, hi)
        ex(v) = exact(v, m, lo, hi)
        gx = FiniteDifferences.grad(fdm, ex, collect(θ))[1]
        for me in methods
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(me, dm, θ)
            @test v ≈ ex(θ) rtol = 1.0e-7
            @test collect(g) ≈ gx rtol = 1.0e-6
        end
        _, infos, _ = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm)
        for (info, b) in zip(infos, empirical_bayes(dm, θ))
            _, sg, act = NoLimits._edge_coords(dm, info, θ, b, cache)
            union!(states, sg[act])
        end
    end
    @test states == Set((-1, 0, 1))
    # truncation points on the kink up to rounding: no kink inside, the mode held on the edge
    μ = 0.1
    for (lo, hi) in ((μ, 2.0), (prevfloat(μ), 2.0), (-0.5, μ), (-0.5, nextfloat(μ)), (-0.5, nextfloat(μ, 2)))
        d = truncated(Distributions.Laplace(μ, 0.05), lo, hi)
        @test NoLimits._split_kink(d) === nothing && isempty(NoLimits._re_kinks(d))
        @test NoLimits._edge_held(d, lo, -1) > lo && NoLimits._edge_held(d, hi, 1) < hi
        dm = _ghq_ifelse_dm(base, 2.0; m = μ, lo, hi)
        for me in methods[1:2]
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(me, dm, θ)
            @test v ≈ exact(θ, μ, lo, hi) rtol = 1.0e-7
            # the exact marginal has the same limit with the truncation point on the kink
            lo1, hi1 = lo > 0 ? μ : lo, hi < 1 ? μ : hi
            @test collect(g) ≈ FiniteDifferences.grad(fdm, w -> exact(w, μ, lo1, hi1), collect(θ))[1] rtol = 1.0e-6
        end
    end
    # fits with held modes: a note, no warning, and the maximum of the exact marginal
    dm = _ghq_ifelse_dm(base, 2.0)
    for me in (NoLimits.Laplace(), NoLimits.GHQuadrature(level = 3))
        logs, res = Test.collect_test_logs(() -> fit_model(dm, me; theta_0_untransformed = θ, constants = (; b = 0.05)))
        @test any(l -> l.level == Base.CoreLogging.Info && occursin("lie at the location", string(l.message)), logs)
        # no warning about the kink or about a power at the truncation points (#609)
        @test !any(l -> l.level == Base.CoreLogging.Warn && occursin(r"kink|exponent near 0", string(l.message)), logs)
        @test NoLimits.get_converged(res) === true
        θ̂ = NoLimits.get_params(res; scale = :untransformed)
        @test NoLimits.get_objective(res) ≈ -exact(θ̂, 0.0, -0.5, 2.0) rtol = 1.0e-7
        @test all(abs.(FiniteDifferences.grad(fdm, v -> exact([v; 0.05], 0.0, -0.5, 2.0), [θ̂.a, θ̂.σ])[1]) .< 1.0e-3)
        @test get_marginal_likelihood(res; level = 3) ≈ -NoLimits.get_objective(res) rtol = 1.0e-7
    end
end

@testset "truncated Laplace random effects next to a second one (#607)" begin
    dm2(y, c) = DataModel(
        _GHQ_LAPL2_MODEL, DataFrame(ID = "s1", t = [1.0, 2.0, 3.0], y = y, c = c); primary_id = :ID, time_col = :t
    )
    θ = ComponentArray(a = 1.0, σ = 0.5, b = 0.1)
    fdm = central_fdm(3, 1; max_range = 1.0e-3)
    # η on a truncation point with κ held at its kink; before the kink-aware constrained solve
    # the mode was not found
    for (y, e) in (([-0.2, -0.4, -0.9], -0.4), ([3.0, 3.5, 4.0], 0.9))
        dm = dm2(y, 0.0)
        function exact2((a, σ, b))
            L = Distributions.Laplace(0.0, b)
            f(η, κ) = exp(
                sum(i -> logpdf(Normal(a + κ + η * i, σ), y[i]), 1:3) - logpdf(Normal(0.0, 0.5), 0.0) * 3 - (abs(η) + abs(κ)) / b + 10
            )
            I = _simpson_split(κ -> _simpson_split(η -> f(η, κ), -0.4, 0.0, 0.9, 160), -1.0, 0.0, 2.0, 240)
            return log(I) - 10 + 3 * logpdf(Normal(0.0, 0.5), 0.0) - 2 * log(2b) -
                log(cdf(L, 0.9) - cdf(L, -0.4)) - log(cdf(L, 2.0) - cdf(L, -1.0))
        end
        bη, bκ = only(empirical_bayes(dm, θ))
        @test bη ≈ e && abs(bκ) < 1.0e-12
        gx = FiniteDifferences.grad(fdm, exact2, collect(θ))[1]
        for me in (NoLimits.Laplace(), NoLimits.FOCEI())
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(me, dm, θ)
            @test v ≈ exact2(θ) rtol = 1.0e-5
            @test collect(g) ≈ gx rtol = 1.0e-4
        end
        @test all(l -> isapprox(ghq_marginal(dm, θ; level = l), exact2(θ); rtol = 1.0e-5), (1, 3))
    end
    # a Laplace next to a Gamma(1, θ) on its edge; the slope below the kink is 0, so the
    # constrained solve steps exactly onto the location
    let y = [0.6, 0.7, 0.5], dm = dm2([0.6, 0.7, 0.5], -1.0)
        function exactg((a, σ, b))
            f(η, κ) = exp(sum(i -> -(y[i] - a - κ - η * i)^2 / (2σ^2), 1:3) - abs(η) / b - κ / 3b)
            I = _simpson(κ -> _simpson_split(η -> f(η, κ), -1.2, 0.0, 1.2, 240), 0.0, 2.5, 240)
            return log(I) - 3 * log(σ) - 1.5 * log(2π) - log(2b) - log(3b)
        end
        gx = FiniteDifferences.grad(fdm, exactg, collect(θ))[1]
        for me in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 1), NoLimits.GHQuadrature(level = 3))
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(me, dm, θ)
            @test v ≈ exactg(θ) rtol = 1.0e-5
            @test collect(g) ≈ gx rtol = 1.0e-4
        end
    end
    # a LogNormal random effect in the batch: the rule is split in its transport space
    let y = [1.9, 2.1, 2.0], dm = dm2([1.9, 2.1, 2.0], 1.0), gh = NoLimits.GHQuadrature(level = 9)
        function exactl((a, σ, b))
            f(η, z) = exp(sum(i -> -(y[i] - a - exp(z) - η * i)^2 / (2σ^2), 1:3) - abs(η) / b - z^2 / 0.18)
            I = _simpson(z -> _simpson_split(η -> f(η, z), -0.4, 0.0, 0.9, 400), -1.8, 1.8, 240)
            L = Distributions.Laplace(0.0, b)
            return log(I) - 3 * log(σ) - 2 * log(2π) - log(2b) - log(0.3) - log(cdf(L, 0.9) - cdf(L, -0.4))
        end
        @test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dm, θ)
        for b in (0.01, 0.1)
            θb = ComponentArray(a = 1.0, σ = 0.5, b = b)
            v, g = @test_logs min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(gh, dm, θb)
            @test v ≈ exactl(θb) atol = 1.0e-3
            @test collect(g) ≈ FiniteDifferences.grad(fdm, exactl, collect(θb))[1] rtol = 5.0e-3
            obj(x) = NoLimits.objective_and_gradient(gh, dm, ComponentArray(x, getaxes(θb)))[1]
            @test collect(g) ≈ FiniteDifferences.grad(central_fdm(5, 1; max_range = 1.0e-3), obj, collect(θb))[1] rtol = 1.0e-5
        end
        res = @test_logs min_level = Base.CoreLogging.Error fit_model(dm, gh; constants = (; σ = 0.5, b = 0.1))
        @test isfinite(NoLimits.get_objective(res))
    end
end

# The search for the centre of a batch stops at the error of the ODE solves, but the gradient
# assumes a stationary centre. The solution x = 1 / ((1 + η) exp(a t) - η) gives exact values.
@testset "bounded random effect with an ODE model" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.4)
            σ = RealNumber(0.1, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Beta(2.0, 3.0); column = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ -a * x1 * (1 + η * x1)
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    y = [0.72, 0.5, 0.35, 0.81, 0.62, 0.41]
    dm = DataModel(model, DataFrame(ID = repeat(1:2; inner = 3), t = repeat([0.5, 1.0, 2.0], 2), y = y); primary_id = :ID, time_col = :t)
    x(a, η, t) = 1 / ((1 + η) * exp(a * t) - η)
    lik(p, i, η) = pdf(Beta(2.0, 3.0), η) *
        prod(k -> pdf(Normal(x(p[1], η, dm.df.t[k]), p[2]), y[k]), (3i - 2):(3i))
    exact(p) = sum(i -> log(_simpson(η -> lik(p, i, η), 0.0, 1.0, 2000)), 1:2)
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    v, g = NoLimits.objective_and_gradient(NoLimits.GHQuadrature(level = 15), dm, θ)
    @test v ≈ exact(collect(θ)) rtol = 1.0e-6
    @test collect(g) ≈ ForwardDiff.gradient(exact, collect(θ)) rtol = 1.0e-5
end
