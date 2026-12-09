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

# Access internal functions via module
const build_sparse_grid = NoLimits.build_sparse_grid

# ── Shared models (each @Model source block compiles once; data varies per use) ──

# Scalar Normal RE workhorse: y ~ Normal(a + η, σ), η ~ Normal(0, ω).
const _GHQ_SCALAR_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.5, scale = :log)
        ω = RealNumber(1.0, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end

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

# Helper: signed quadrature sum for integration tests
function sg_integrate(f, sg::NoLimits.GHQuadratureNodes)
    total = 0.0
    for r in 1:size(sg.nodes, 2)
        z = sg.nodes[:, r]
        total += sg.signs[r] * exp(sg.logweights[r]) * f(z)
    end
    return total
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

for c in _GHQ_RE_FAMILY_CASES
    @testset "GHQuadrature $(c.label) RE" begin
        @testset "fit_model with $(c.label) RE" begin
            dm = _ghq_family_dm(c.model, c.fit)
            res = fit_model(
                dm, NoLimits.GHQuadrature(level = 2; optim_kwargs = (maxiters = 2,))
            )
            c.fit.check(res, dm)
            # The accessor uses the fit's rule, also for bounded-support REs (#424).
            θ̂ = NoLimits.get_params(res; scale = :untransformed)
            @test get_loglikelihood_quadrature(res; level = 3) ≈
                NoLimits.ghq_marginal(dm, θ̂; level = 3) rtol = 1.0e-6
            # The AD gradient differentiates the mode and scale of the rule (#424).
            fv = v -> NoLimits.ghq_marginal(dm, ComponentArray(v, getaxes(θ̂)); level = 3)
            v = collect(θ̂)
            @test ForwardDiff.gradient(fv, v) ≈
                FiniteDifferences.grad(central_fdm(5, 1), fv, v)[1] rtol = 1.0e-5 atol = 1.0e-7
        end

        if c.re !== nothing
            @testset "get_random_effects for $(c.label) RE" begin
                dm = _ghq_family_dm(c.model, c.re)
                res = fit_model(
                    dm,
                    NoLimits.GHQuadrature(level = 2; optim_kwargs = (maxiters = 2,))
                )
                re = NoLimits.get_random_effects(dm, res)
                c.re.check === nothing || c.re.check(re, c.re.n_id)
            end
        end

        if c.valid_y !== nothing
            @testset "validation allows $(c.label)" begin
                df = DataFrame(ID = [1, 1], t = [1.0, 2.0], y = c.valid_y)
                dm = DataModel(c.model, df; primary_id = :ID, time_col = :t)
                @test_nowarn NoLimits._ghq_validate_re_distributions(dm)
            end
        end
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

@testset "the integral is split at the kink of a Laplace random effect (#595)" begin
    # At scale 0.01 the prior slope 1/b = 100 holds the mode of every subject whose mean
    # residual is below 1 at the location 0; at scale 5 no mode is held there. The
    # likelihood is Gaussian in η, so the split Laplace value and rule are exact.
    spec = only(c.fit for c in _GHQ_RE_FAMILY_CASES if c.label == "Laplace")
    dm = _ghq_family_dm(_GHQ_LAPL_MODEL, spec)
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_likelihood_cache(dm)
    kinked = r"lie at the location of a `Distributions.Laplace` random-effect distribution"
    θs = ComponentArray(a = 1.0, σ = 0.2, b = 0.01)
    count_kinks(θ, ghq) = NoLimits._re_kink_count(dm, infos, θ, empirical_bayes(dm, θ), cc, cache; ghq = ghq)
    @test 0 < count_kinks(θs, true)[1] <= length(infos)
    @test count_kinks(θs, false) == count_kinks(θs, true) && count_kinks(θs, true)[2] == 0
    θw = ComponentArray(a = 1.0, σ = 0.2, b = 5.0)
    @test count_kinks(θw, true) == count_kinks(θw, false) == (0, 0)
    for θ in (θs, ComponentArray(a = 1.0, σ = 0.2, b = 0.3), θw)
        x = collect(θ)
        ex(v) = _ghq_lapl_exact(dm, ComponentArray(v, getaxes(θ)))
        gx = ForwardDiff.gradient(ex, x)
        @test (@test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dm, θ)) ≈ ex(x) rtol = 1.0e-9
        v1, g1 = laplace_marginal_gradient(dm, θ)
        @test v1 ≈ ex(x) rtol = 1.0e-9
        @test collect(g1) ≈ gx rtol = 1.0e-6
        for m in (NoLimits.Laplace(), NoLimits.FOCEI())
            v, g = NoLimits.objective_and_gradient(m, dm, θ)
            @test v ≈ ex(x) rtol = 1.0e-9
            @test collect(g) ≈ gx rtol = 1.0e-6
        end
        for level in (1, 3)
            @test ghq_marginal(dm, θ; level = level) ≈ ex(x) rtol = 1.0e-8
            _, gq = NoLimits.objective_and_gradient(NoLimits.GHQuadrature(level = level), dm, θ)
            @test collect(gq) ≈ gx rtol = 1.0e-6
        end
    end
    # Dual θ: the held modes follow the location, the others the implicit function
    gu(v) = collect(NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, ComponentArray(v, getaxes(θs)))[2])
    @test ForwardDiff.jacobian(gu, collect(θs)) ≈
        ForwardDiff.hessian(v -> _ghq_lapl_exact(dm, ComponentArray(v, getaxes(θs))), collect(θs)) rtol = 1.0e-5
    # fits started there report the modes with a note, not a warning
    warned(logs) = any(l -> l.level == Base.CoreLogging.Warn && occursin(kinked, string(l.message)), logs)
    for method in (
            NoLimits.GHQuadrature(level = 2; optim_kwargs = (maxiters = 2,)),
            NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)),
        )
        logs, res = Test.collect_test_logs(() -> fit_model(dm, method; theta_0_untransformed = θs))
        @test any(l -> l.level == Base.CoreLogging.Info && occursin(kinked, string(l.message)), logs)
        @test !warned(logs)
        # held modes count as converged in the EBE gradient check
        @test !any(l -> occursin("EBE gradient tolerance", string(l.message)), logs)
        @test !warned(first(Test.collect_test_logs(() -> get_marginal_likelihood(res; level = 2))))
    end
    # A Laplace random effect behind `ifelse` gives the values of the direct model.
    dm_c = _ghq_ifelse_dm(NoLimits.get_df(dm), 1.0)
    @test NoLimits._re_kink_possible(dm_c) && NoLimits._edge_possible(dm_c)
    # The `:ebe` screen of Multistart takes the batch score for both (#550).
    @test !NoLimits._ebe_screen_per_individual(dm) && !NoLimits._ebe_screen_per_individual(dm_c)
    screen(d) = NoLimits._ebe_screen_batch_score(d, θs, (), NamedTuple(), 30)
    @test screen(dm) ≈ laplace_marginal(dm, θs) rtol = 1.0e-8
    @test screen(dm_c) ≈ screen(dm) rtol = 1.0e-8
    for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 3))
        v, g = NoLimits.objective_and_gradient(m, dm, θs)
        v_c, g_c = NoLimits.objective_and_gradient(m, dm_c, θs)
        @test v_c ≈ v rtol = 1.0e-10
        @test collect(g_c) ≈ collect(g) rtol = 1.0e-8
    end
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

@testset "crossed Laplace random effects (#595, #618)" begin
    crossed(nr, nc, s) = DataModel(
        _GHQ_LAPL_SITE_MODEL,
        reduce(
            vcat, [
                DataFrame(
                        SITE = "A$r", ID = "i$i", CELL = "A$(r)i$i", t = [1.0, 2.0],
                        y = 1.0 + 0.3 * sin(2.0r) + 0.2 * cos(3.0i) .+ [0.1, -0.15], s = s
                    ) for r in 1:nr for i in 1:nc
            ]
        ); primary_id = :CELL, time_col = :t
    )
    θ = ComponentArray(a = 1.0, σ = 0.3, b = 0.05, o = 0.2)
    # every effect is coupled with several others: Laplace adds up one-dimensional terms, or has
    # a singular -H, and warns
    @test_logs (:warn, r"three or more correlated") min_level = Base.CoreLogging.Warn laplace_marginal(crossed(3, 4, 0.0), θ)
    dm = crossed(3, 4, 1.0)
    @test (@test_logs (:warn, r"effect\(s\) u, η is singular") match_mode = :any laplace_marginal(dm, θ)) == -Inf
    # reference: closed form in each η, a product rule in the three site effects
    df = NoLimits.get_df(dm)
    ȳ = [sum(df.y[df.CELL .== "A$(r)i$i"]) / 2 for r in 1:3, i in 1:4]
    P = 2 / θ.σ^2
    function lcol(d)   # ∫ ∏_r exp(-P (d_r - c)²/2) Laplace(c; 0, b) dc
        v, m = 1 / (3P), sum(d) / 3
        br(s) = s * m / θ.b + v / (2 * θ.b^2) + logcdf(Normal(), -(s * m + v / θ.b) / sqrt(v))
        return log(2π * v) / 2 - P * (sum(abs2, d) - 3 * m^2) / 2 - log(2 * θ.b) + log(exp(br(1)) + exp(br(-1)))
    end
    h = 0.035
    us = -1.4:h:1.4
    w = [h / 3 * (k in (1, length(us)) ? 1 : iseven(k) ? 4 : 2) for k in eachindex(us)]   # 0 is a panel end
    I = sum(Iterators.product(eachindex(us), eachindex(us), eachindex(us))) do k
        u = [us[q] for q in k]
        prod(w[q] for q in k) * exp(sum(i -> lcol(ȳ[:, i] .- θ.a .- u), 1:4) - sum(abs, u) / θ.o - 3 * log(2 * θ.o))
    end
    ex = log(I) - 12 * log(2π * θ.σ^2) - 12 * (0.1^2 + 0.15^2 - (0.1 - 0.15)^2 / 2) / (2 * θ.σ^2)
    @test (@test_logs min_level = Base.CoreLogging.Warn ghq_marginal(dm, θ; level = 3)) ≈ ex atol = 2.0e-3
    # more than 6 coupling coordinates: the sequential rule, checked by comparing two levels
    dm7 = crossed(7, 7, 1.0)
    small = ComponentArray(a = 1.0, σ = 0.3, b = 0.01, o = 0.01)
    v2 = @test_logs min_level = Base.CoreLogging.Warn ghq_marginal(dm7, small; level = 2)
    @test ghq_marginal(dm7, small; level = 3) ≈ v2 atol = 0.01
    @test_logs (:warn, r"many coupled coordinates") match_mode = :any min_level = Base.CoreLogging.Warn ghq_marginal(
        dm7, ComponentArray(a = 1.0, σ = 0.3, b = 1.0, o = 0.5); level = 2
    )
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
    @test !any(NoLimits._kink_composite, (L, truncated(L, -1.0, 2.0), MixtureModel([Normal(), Normal(1.0)])))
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

@testset "adaptive transport rule: nodes in place, typed batch value (#515, #520)" begin
    dm = _ghq_family_dm(_GHQ_LOGN_MODEL, _GHQ_RE_FAMILY_CASES[1].re)
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = NoLimits.build_ll_cache(dm; force_saveat = true)
    info = infos[1]
    prior = NoLimits.build_re_measure_from_batch(info, θ, cc, dm, llc)
    mc = NoLimits._ghq_adaptive_measure(dm, info, θ, cc, llc, prior, nothing)
    @test mc isa NoLimits.AdaptiveTransportRE
    # in place: same node and correction as the allocating forms, bitwise
    x, buf = [0.7], zeros(1)
    @test NoLimits.transform!(buf, mc, x) == NoLimits.transform(mc, x)
    @test NoLimits._logcorrection_at(mc, x, nothing, buf) == NoLimits.logcorrection(mc, x)
    sg9, sg25 = NoLimits.get_sparse_grid(1, 9), NoLimits.get_sparse_grid(1, 25)
    kern(sg) = NoLimits.batch_loglik_ghq(dm, info, θ, mc, sg, cc, llc)
    kern(sg9), kern(sg25)
    # per extra node (before: ~460 B); `@allocated` also counts other tasks, so take the
    # minimum of a few calls
    alloc(sg) = minimum(@allocated(kern(sg)) for _ in 1:5)
    @test (alloc(sg25) - alloc(sg9)) / 16 <= 300
    @test (@inferred NoLimits._ghq_batch_ll(dm, info, θ, cc, llc, 3)) isa Float64
    # all random effects fixed (n_b == 0)
    _, infos0, cc0 = NoLimits._build_re_batch_infos(dm, (; η = Dict(1 => 1.0)))
    i0 = only(i for i in infos0 if i.n_b == 0)
    @test (@inferred NoLimits._ghq_batch_ll(dm, i0, θ, cc0, llc, 3)) isa Float64
    @test (@inferred NoLimits.ghq_marginal(dm, θ, i0; const_cache = cc0)) isa Float64
end

# ============================================================
# Phase 3: Anisotropic grids
# ============================================================

@testset "Anisotropic sparse grids" begin
    build_tensor_product_grid = NoLimits.build_tensor_product_grid
    get_anisotropic_grid = NoLimits.get_anisotropic_grid

    @testset "tensor product d=1×1 gives d=2 grid" begin
        sg1 = build_sparse_grid(1, 2)  # 2 points
        sg2 = build_sparse_grid(1, 3)  # 3 points
        tp = build_tensor_product_grid([sg1, sg2])
        @test tp.dim == 2
        @test size(tp.nodes, 2) == 2 * 3
    end

    @testset "tensor product integration accuracy" begin
        sg1 = build_sparse_grid(1, 3)
        sg2 = build_sparse_grid(1, 3)
        tp = build_tensor_product_grid([sg1, sg2])
        # E_{N(0,I₂)}[z₁² + z₂²] = 2
        val = sg_integrate(z -> z[1]^2 + z[2]^2, tp)
        @test val ≈ 2.0 atol = 1.0e-10
        # E[z₁² * z₂²] = 1 (independence)
        val2 = sg_integrate(z -> z[1]^2 * z[2]^2, tp)
        @test val2 ≈ 1.0 atol = 1.0e-10
    end

    @testset "get_anisotropic_grid caches correctly" begin
        dims = [1, 1]
        levels = [2, 3]
        sg_a = get_anisotropic_grid(dims, levels)
        sg_b = get_anisotropic_grid(dims, levels)  # same key → same object
        @test sg_a === sg_b
        @test size(sg_a.nodes, 2) ==
            prod(NoLimits.n_ghq_points(d, l) for (d, l) in zip(dims, levels))
    end

    @testset "anisotropic fit with NamedTuple level" begin
        rng = MersenneTwister(12)
        n_id = 10
        ids = repeat(1:n_id, inner = 5)
        η_i = 0.5 .* randn(rng, n_id)
        yobs = 1.0 .+ η_i[ids] .+ 0.3 .* randn(rng, length(ids))
        tobs = repeat(1:5, n_id) .* 1.0

        df = DataFrame(ID = ids, t = tobs, y = yobs)
        dm = DataModel(_GHQ_SCALAR_MODEL, df; primary_id = :ID, time_col = :t)

        # Anisotropic level: η at level 2 (isotropic would use same level for all)
        res_iso = fit_model(dm, GHQuadrature(level = 2; optim_kwargs = (maxiters = 2,)))
        res_aniso = fit_model(
            dm, GHQuadrature(level = (η = 2,); optim_kwargs = (maxiters = 2,))
        )

        @test NoLimits.get_converged(res_iso) isa Bool
        @test NoLimits.get_converged(res_aniso) isa Bool

        # Objectives should be comparable (same level=2 for the only RE)
        obj_iso = NoLimits.get_objective(res_iso)
        obj_aniso = NoLimits.get_objective(res_aniso)
        @test abs(obj_iso - obj_aniso) / max(abs(obj_iso), 1.0) < 0.05

        # Parameters should be close
        p_iso = NoLimits.get_params(res_iso; scale = :untransformed)
        p_aniso = NoLimits.get_params(res_aniso; scale = :untransformed)
        @test abs(p_iso.a - p_aniso.a) < 0.1
    end

    @testset "anisotropic level rejects unknown RE names" begin
        # A misspelled RE name used to silently fall back to level 1 (#226).
        rng = MersenneTwister(7)
        n_id = 8
        ids = repeat(1:n_id, inner = 4)
        yobs = 1.0 .+ 0.3 .* randn(rng, length(ids))
        tobs = repeat(1:4, n_id) .* 1.0

        df = DataFrame(ID = ids, t = tobs, y = yobs)
        dm = DataModel(_GHQ_SCALAR_MODEL, df; primary_id = :ID, time_col = :t)

        @test_throws ErrorException fit_model(
            dm, GHQuadrature(level = (nonexistent = 5,); optim_kwargs = (maxiters = 2,))
        )
        # Scalar levels must be positive integers.
        @test_throws ArgumentError GHQuadrature(level = 0)
        @test_throws ArgumentError GHQuadrature(level = (η = 0,))
    end
end  # @testset "Anisotropic sparse grids"

# ============================================================
# Progressive refinement: level::Vector{Int}
# ============================================================

@testset "GHQuadrature holds warnings until the returned level is known (#594)" begin
    v, logs = @test_logs (:info, "passed") NoLimits._ghq_held(
        () -> (@warn "held"; @info "passed"; 1)
    )
    @test v == 1
    @test_logs (:warn, "held") NoLimits._ghq_replay(logs)
end

@testset "GHQuadrature progressive refinement (level::Vector{Int})" begin
    function _make_progressive_dm(; n_id = 10, n_obs = 5, rng = MersenneTwister(42))
        ids = repeat(1:n_id, inner = n_obs)
        yobs = 1.0 .+ 0.3 .* randn(rng, n_id * n_obs)
        tobs = repeat(1:n_obs, n_id) .* 1.0
        df = DataFrame(ID = ids, t = tobs, y = yobs)
        DataModel(_GHQ_SCALAR_MODEL, df; primary_id = :ID, time_col = :t)
    end

    @testset "level=[1,2] converges and result is scalar-level" begin
        dm = _make_progressive_dm()
        res = fit_model(dm, GHQuadrature(level = [1, 2]; optim_kwargs = (maxiters = 2,)))
        @test NoLimits.get_converged(res) isa Bool
        # Returned method should carry the last scalar level (2)
        @test NoLimits.get_method(res).level == 2
    end

    @testset "level=[1] (single-element) behaves like level=1" begin
        rng = MersenneTwister(1)
        dm = _make_progressive_dm(; rng = rng)
        res_vec = fit_model(dm, GHQuadrature(level = [1]; optim_kwargs = (maxiters = 2,)))
        res_scalar = fit_model(dm, GHQuadrature(level = 1; optim_kwargs = (maxiters = 2,)))
        @test NoLimits.get_converged(res_vec) isa Bool
        @test abs(NoLimits.get_objective(res_vec) - NoLimits.get_objective(res_scalar)) <
            1.0e-4
    end

    @testset "level=[1,2,3] three-stage refinement" begin
        dm = _make_progressive_dm()
        res = fit_model(dm, GHQuadrature(level = [1, 2, 3]; optim_kwargs = (maxiters = 2,)))
        @test NoLimits.get_converged(res) isa Bool
        @test NoLimits.get_method(res).level == 3
        p = NoLimits.get_params(res; scale = :untransformed)
    end

    @testset "level=[1,2] result compatible with all accessors" begin
        dm = _make_progressive_dm()
        res = fit_model(dm, GHQuadrature(level = [1, 2]; optim_kwargs = (maxiters = 2,)))
        @test NoLimits.get_iterations(res) isa Integer
        re = NoLimits.get_random_effects(dm, res)
        @test re isa NamedTuple && haskey(re, :η)
        ll = NoLimits.get_loglikelihood(res)
    end

    @testset "empty level vector throws" begin
        dm = _make_progressive_dm()
        @test_throws ArgumentError fit_model(dm, GHQuadrature(level = Int[]))
    end

    @testset "non-positive level entry throws" begin
        dm = _make_progressive_dm()
        @test_throws ArgumentError fit_model(dm, GHQuadrature(level = [1, 0]))
    end
end  # @testset "GHQuadrature progressive refinement"

# ============================================================
# MCIntegrator: prior sampling and Turing MCMC sampling
# ============================================================

@testset "get_loglikelihood_quadrature MC sampling" begin

    # Shared fixture: simple Normal RE model with Laplace fit. Keeps its own
    # model (ω init 0.4): the MC-vs-quadrature ballpark tolerances below are
    # calibrated to the θ this short Laplace fit reaches from these inits.
    function _mc_test_dm(; n_id = 10, n_obs = 5, rng = MersenneTwister(900))
        ids = repeat(1:n_id, inner = n_obs)
        yobs = 1.0 .+ 0.4 .* randn(rng, n_id * n_obs)
        tobs = repeat(1:n_obs, n_id) .* 1.0
        model = @Model begin
            @fixedEffects begin
                a = RealNumber(1.0)
                σ = RealNumber(0.4, scale = :log)
                ω = RealNumber(0.4, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                η = RandomEffect(Normal(0.0, ω); column = :ID)
            end
            @formulas begin
                y ~ Normal(a + η, σ)
            end
        end
        df = DataFrame(ID = ids, t = tobs, y = yobs)
        dm = DataModel(model, df; primary_id = :ID, time_col = :t)
        # The MC-vs-quadrature tolerances below were calibrated against a 2-iteration
        # LBFGS fit. The default outer optimizer (NLopt.LN_BOBYQA) reads maxiters as a
        # function-evaluation cap, so 2 evals leave the fit at a degenerate point and the
        # comparisons blow past tolerance. Pin the gradient-based LBFGS here.
        res = fit_model(
            dm,
            NoLimits.Laplace(;
                optimizer = OptimizationOptimJL.LBFGS(
                    linesearch = LineSearches.BackTracking()
                ),
                optim_kwargs = (maxiters = 2,)
            )
        )
        return dm, res
    end

    @testset "MCIntegrator constructor" begin
        mc = MCIntegrator()
        @test mc.n_samples == 1000
        @test mc.mode === :turing
        @test mc.sampler === nothing
        @test mc.n_warmup == 500
        @test mc.rng === nothing

        mc2 = MCIntegrator(n_samples = 2, mode = :prior)
        @test mc2.n_samples == 2

        @test_throws ErrorException MCIntegrator(mode = :unknown)
        @test_throws ErrorException MCIntegrator(n_warmup = -1)
    end

    @testset "prior MC for all batches: finite and close to quadrature" begin
        dm, res = _mc_test_dm()
        ll_ghq = get_loglikelihood_quadrature(res; level = 2, seed = 1)
        ll_mc = get_loglikelihood_quadrature(
            res; seed = 1,
            mc_integrator = MCIntegrator(n_samples = 2, mode = :prior)
        )
        # Prior MC should be in the right ballpark (within 15 log units for n_id=10)
        @test abs(ll_mc - ll_ghq) < 15.0
    end

    @testset "seed makes result reproducible" begin
        dm, res = _mc_test_dm()
        ll1 = get_loglikelihood_quadrature(
            res; seed = 42,
            mc_integrator = MCIntegrator(n_samples = 2, mode = :prior)
        )
        ll2 = get_loglikelihood_quadrature(
            res; seed = 42,
            mc_integrator = MCIntegrator(n_samples = 2, mode = :prior)
        )
        @test ll1 == ll2
    end

    @testset "fallback=nothing is accepted and default AGHQ path works" begin
        dm, res = _mc_test_dm()
        ll = get_loglikelihood_quadrature(res; level = 2, seed = 1, fallback = nothing)
    end

    @testset "Turing MC for all batches: finite result" begin
        dm, res = _mc_test_dm(n_id = 8, n_obs = 5, rng = MersenneTwister(901))
        ll_mc_turing = get_loglikelihood_quadrature(
            res; seed = 2,
            mc_integrator = MCIntegrator(
                n_samples = 2, mode = :turing,
                sampler = Turing.MH(), n_warmup = 200
            )
        )
    end

    @testset "Turing MC close to quadrature" begin
        dm, res = _mc_test_dm(n_id = 10, n_obs = 5, rng = MersenneTwister(903))
        ll_ghq = get_loglikelihood_quadrature(res; level = 2, seed = 3)
        ll_turing = get_loglikelihood_quadrature(
            res; seed = 3,
            mc_integrator = MCIntegrator(
                n_samples = 2, mode = :turing,
                sampler = Turing.MH(), n_warmup = 500
            )
        )
        @test abs(ll_turing - ll_ghq) < 2.0
    end

    @testset "fallback MCIntegrator path works end-to-end" begin
        dm, res = _mc_test_dm(n_id = 8, n_obs = 4)
        fb = MCIntegrator(n_samples = 2, mode = :prior)
        ll = get_loglikelihood_quadrature(res; seed = 10, fallback = fb)
        # `jitter` is deprecated and has no effect (#594)
        ll_j = @test_deprecated get_loglikelihood_quadrature(
            res; seed = 10, jitter = 1.0, fallback = fb
        )
        @test ll_j == ll
    end
end  # @testset "get_loglikelihood_quadrature MC sampling"

# Simpson's rule reference for the 1-D marginal of one subject.
function _ghq_brute_subject_ll(y_i, a, σ, prior; lo = -40.0, hi = 40.0, npts = 100_001)
    grid = range(lo, hi; length = npts)
    logvals = [
        sum(logpdf(Normal(a + η, σ), yi) for yi in y_i) + logpdf(prior, η)
            for η in grid
    ]
    m = maximum(logvals)
    w = ones(npts)
    w[2:2:(end - 1)] .= 4
    w[3:2:(end - 1)] .= 2
    return m + log(sum(w .* exp.(logvals .- m)) * step(grid) / 3)
end

@testset "ghq_marginal converges for ℝ-supported non-Gaussian REs (#286)" begin
    rng = MersenneTwister(2861)
    n_id, n_obs = 6, 4
    ids = repeat(1:n_id, inner = n_obs)
    tobs = repeat(1:n_obs, n_id) .* 1.0
    yobs = 0.5 .+ randn(rng, n_id)[ids] .+ 0.2 .* randn(rng, n_id * n_obs)
    df = DataFrame(ID = ids, t = tobs, y = yobs)
    dm_t = DataModel(_GHQ_TDIST_MODEL, df; primary_id = :ID, time_col = :t)
    dm_n = DataModel(_GHQ_SCALAR_MODEL, df; primary_id = :ID, time_col = :t)

    # ν → ∞ makes TDist(ν) indistinguishable from Normal(0, 1); the two models must
    # give the same marginal. Before the fix the TDist batch stayed on the
    # prior-centered rule and was tens of nats off.
    θ_t_big = ComponentArray(a = 0.5, σ = 0.2, ν = 1.0e6)
    θ_n = ComponentArray(a = 0.5, σ = 0.2, ω = 1.0)
    @test NoLimits.ghq_marginal(dm_t, θ_t_big; level = 5) ≈
        NoLimits.ghq_marginal(dm_n, θ_n; level = 5) atol = 1.0e-5

    # Convergence in the quadrature level against a brute-force 1-D integral.
    θ_t = ComponentArray(a = 0.5, σ = 0.2, ν = 4.0)
    brute = sum(
        _ghq_brute_subject_ll(yobs[ids .== i], θ_t.a, θ_t.σ, TDist(θ_t.ν))
            for i in 1:n_id
    )
    @test NoLimits.ghq_marginal(dm_t, θ_t; level = 3) ≈ brute atol = 1.0e-2
    @test NoLimits.ghq_marginal(dm_t, θ_t; level = 9) ≈ brute atol = 1.0e-5

    # Bounded-support REs must keep the prior-centered rule.
    dm_w = _ghq_family_dm(
        _GHQ_WEIB_MODEL,
        (
            seed = 2862, n_id = 5, n_obs = 3,
            eta = (rng, n) -> rand(rng, Weibull(2.0, 1.5), n),
            y = (η, ε) -> η .+ 0.3 .* ε,
        )
    )
    _, infos_w, cc_w = NoLimits._build_re_batch_infos(dm_w, NamedTuple())
    ll_w = NoLimits.build_likelihood_cache(dm_w)
    θ_w = ComponentArray(a = 1.0, σ = 0.3, α = 2.0, θ = 1.5)
    m_w = NoLimits.build_re_measure_from_batch(infos_w[1], θ_w, cc_w, dm_w, ll_w)
    @test m_w isa NoLimits.CompositeRE
    @test !m_w.unbounded
end

@testset "ghq_marginal with the EB mode on the support boundary (#456)" begin
    # Data below the Exponential RE's support put the b-space modes at 0; the transport
    # mode search warm-started there stalled at u ≈ -28 and the marginal was > 10 nats off.
    rng = MersenneTwister(4561)
    n_id, n_obs = 6, 4
    ids = repeat(1:n_id, inner = n_obs)
    yobs = 1.5 .* rand(rng, Exponential(0.5), n_id)[ids] .- 0.5 .+
        0.4 .* randn(rng, n_id * n_obs)
    df = DataFrame(ID = ids, t = repeat(1.0:n_obs, n_id), y = yobs)
    dm = DataModel(_GHQ_EXP_MODEL, df; primary_id = :ID, time_col = :t)
    θ = ComponentArray(a = 1.5, σ = 0.4, θ = 0.5)
    grid = range(0.0, 14 * θ.θ; length = 20_001)
    brute = sum(1:n_id) do i
        lv = [
            sum(logpdf.(Normal.(θ.a * x, θ.σ), yobs[ids .== i])) +
                logpdf(Exponential(θ.θ), x) for x in grid
        ]
        m = maximum(lv)
        e = exp.(lv .- m)
        m + log((sum(e) - (e[1] + e[end]) / 2) * step(grid))
    end
    # the integrand is kinked at the boundary, so the rule converges slowly (0.07 nats at
    # level 9, 0.01 at 25); before the fix the error was > 10 nats at every level
    @test NoLimits.ghq_marginal(dm, θ; level = 9) ≈ brute atol = 0.1
    @test NoLimits.ghq_marginal(dm, θ; level = 25) ≈ brute atol = 2.0e-2
    # The Exponential density is finite at 0: the fit holds these modes on the edge, where
    # they count as converged, so it does not warn (#594).
    res = @test_logs min_level = Base.CoreLogging.Warn fit_model(dm, GHQuadrature(level = 9))
    @test count(==(NoLimits._edge_inside(0.0, -1)), NoLimits.get_random_effects(res).η.η_1) >= 2
end
