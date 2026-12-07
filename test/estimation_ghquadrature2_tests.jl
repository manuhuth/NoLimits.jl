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

# Exact log marginal of `_GHQ_LAPL_MODEL`: the Normal likelihood is Gaussian in η, so the
# integral over each half-line of the Laplace prior is closed form.
function _ghq_lapl_exact(dm, θ)
    df = NoLimits.get_df(dm)
    a, σ, b = θ.a, θ.σ, θ.b
    total = zero(a + σ + b)
    for g in groupby(df, :ID)
        r = g.y .- a
        n = length(r)
        m = sum(r) / n
        v = σ^2 / n
        lk = -n * log(2π * σ^2) / 2 - (sum(abs2, r) - n * m^2) / (2σ^2) + log(2π * v) / 2
        up = -m / b + v / (2b^2) + logcdf(Normal(), (m - v / b) / sqrt(v))
        dn = m / b + v / (2b^2) + logcdf(Normal(), -(m + v / b) / sqrt(v))
        mx = max(up, dn)
        total += lk - log(2b) + mx + log(exp(up - mx) + exp(dn - mx))
    end
    return total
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

    spec = only(c.fit for c in _GHQ_RE_FAMILY_CASES if c.label == "Laplace")
    base = NoLimits.get_df(_ghq_family_dm(_GHQ_LAPL_MODEL, spec))
    θs = ComponentArray(a = 1.0, σ = 0.2, b = 0.05)
    unsplit = r"lie at or near the location of a `Distributions.Laplace` random-effect distribution"
    methods = (
        NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)), NoLimits.FOCEI(; optim_kwargs = (maxiters = 2,)),
        NoLimits.GHQuadrature(level = 3; optim_kwargs = (maxiters = 2,)),
    )
    dm3 = _ghq_ifelse_dm(base, 3.0)
    # one warning per call, also with the finite-difference Hessian
    @test_logs (:warn, unsplit) min_level = Base.CoreLogging.Warn laplace_marginal(dm3, θs)
    @test_logs (:warn, unsplit) min_level = Base.CoreLogging.Warn laplace_marginal_gradient(dm3, θs)
    @test_logs (:warn, unsplit) min_level = Base.CoreLogging.Warn ghq_marginal(dm3, θs)
    @test_logs (:warn, unsplit) min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(
        NoLimits.Laplace(), dm3, θs; hessian = true
    )
    for m in methods
        @test_logs (:warn, unsplit) min_level = Base.CoreLogging.Warn NoLimits.objective_and_gradient(m, dm3, θs)
        logs, res = Test.collect_test_logs(() -> fit_model(dm3, m; theta_0_untransformed = θs))
        @test count(l -> occursin(unsplit, string(l.message)), logs) == 1
        # held modes count as converged in the EBE gradient check
        @test !any(l -> occursin("EBE gradient tolerance", string(l.message)), logs)
        @test NoLimits.get_converged(res) === false
    end
    # a kink far from every mode, or of a negligible slope drop, is not reported
    for θ in (ComponentArray(a = 5.0, σ = 0.2, b = 0.5), ComponentArray(a = 1.0, σ = 0.2, b = 500.0))
        @test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dm3, θ)
        @test_logs min_level = Base.CoreLogging.Warn ghq_marginal(dm3, θ)
    end
end

_simpson(f, lo, hi, n) =
    (hi - lo) / (3n) * sum(i -> (i in (0, n) ? 1 : isodd(i) ? 4 : 2) * f(lo + i * (hi - lo) / n), 0:n)
_simpson_split(f, lo, μ, hi, n) = _simpson(f, lo, μ, n) + _simpson(f, μ, hi, n)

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
        # two kinks in one batch: the rule is not exact but converges
        err(l) = abs(ghq_marginal(dm, θ; level = l) - exact2(θ))
        @test err(15) < 0.02 && err(15) < err(3)
    end
    # a Laplace next to a Gamma(1, θ) on its edge; the slope below the kink is 0, so the
    # constrained solve steps exactly onto the location
    let y = [0.6, 0.7, 0.5], dm = dm2([0.6, 0.7, 0.5], -1.0)
        function exactg((a, σ, b))
            f(η, κ) = exp(sum(i -> -(y[i] - a - κ - η * i)^2 / (2σ^2), 1:3) - abs(η) / b - κ / 3b)
            I = _simpson(κ -> _simpson_split(η -> f(η, κ), -2.0, 0.0, 2.0, 800), 0.0, 4.0, 800)
            return log(I) - 3 * log(σ) - 1.5 * log(2π) - log(2b) - log(3b)
        end
        gx = FiniteDifferences.grad(fdm, exactg, collect(θ))[1]
        for me in (NoLimits.Laplace(), NoLimits.FOCEI())
            v, g = NoLimits.objective_and_gradient(me, dm, θ)
            @test v ≈ exactg(θ) rtol = 1.0e-5
            @test collect(g) ≈ gx rtol = 1.0e-4
        end
    end
    # a LogNormal random effect in the batch: Laplace splits, the transport rule does not
    dm = dm2([1.9, 2.1, 2.0], 1.0)
    @test_logs min_level = Base.CoreLogging.Warn laplace_marginal(dm, θ)
    @test_logs (:warn, r"quadrature rule is not split") min_level = Base.CoreLogging.Warn ghq_marginal(dm, θ)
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

# The adaptive-quadrature measure must whiten the integrand: with -H = L*L', the scaling
# matrix S has to satisfy S*S' = (-H)^{-1}, equivalently S'(-H)S = I. `inv(L)` is also
# lower triangular and has the same determinant, so getting this wrong left the Laplace
# term (level 1, single node at z=0) exact while every multi-node rule integrated a
# sheared integrand -- AGHQ then failed to converge in the quadrature level.
@testset "AGHQ measure whitens the integrand (S'(-H)S = I)" begin
    model = @Model begin
        @fixedEffects begin
            tcl = RealNumber(log(0.05))
            tv = RealNumber(log(1.0))
            Ω = RealPSDMatrix([0.2 0.05; 0.05 0.15], scale = :cholesky)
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

    rng = Xoshiro(4)
    df = DataFrame(
        ID = repeat(1:10; inner = 4), t = repeat([0.5, 1.0, 2.0, 4.0], 10),
        y = 0.05 .* exp.(0.3 .* randn(rng, 40))
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    θ_re = NoLimits.symmetrize_psd_parameters(θ, NoLimits.get_fixed(NoLimits.get_model(dm)))

    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
    bstars = NoLimits.empirical_bayes(dm, θ; rng = Xoshiro(2))

    for bi in 1:3
        rm = NoLimits.build_centered_re_measure(
            bstars[bi], infos[bi], bi, θ_re, cc, dm, cache
        )
        @test rm !== nothing
        H = NoLimits._laplace_hessian_b(
            dm, infos[bi], θ_re,
            Vector{Float64}(bstars[bi]), cc, cache, nothing, bi
        )
        A = rm.S' * (-H) * rm.S
        @test isapprox(A, I(size(A, 1)); rtol = 1.0e-6, atol = 1.0e-6)
        # the determinant was already right with the wrong factor, so assert the shape
        @test isapprox(rm.S * rm.S', inv(-H); rtol = 1.0e-6, atol = 1.0e-8)
    end
end

# Issue #98: the quadrature was centered on the RE prior, whose scale is far wider
# than the batch posterior. The signed Smolyak weights then drift away from the
# integral as the level rises and regularly flip the batch marginal negative,
# which the caller turns into -Inf (objective Inf, singular Wald Hessian, no
# recovery). The rule is now centered on the EB mode.
@testset "GHQuadrature is adaptive (issue #98)" begin
    ri_model = @Model begin
        @fixedEffects begin
            a = RealNumber(2.0)
            b = RealNumber(-0.5)
            σ = RealNumber(0.3, scale = :log)
            Ω = RealPSDMatrix([0.4 0.15; 0.15 0.25], scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @formulas begin
            mu = (a + η[1]) + (b + η[2]) * t
            y ~ Normal(mu, σ)
        end
    end

    ts = collect(range(0.0, 2.0; length = 8))
    function _ri_df(nid)
        rng = Xoshiro(1)
        Ω = [0.4 0.15; 0.15 0.25]
        ID = String[]
        T = Float64[]
        Y = Float64[]
        for i in 1:nid
            e = rand(rng, MvNormal(zeros(2), Ω))
            for tt in ts
                push!(ID, "s$i")
                push!(T, tt)
                push!(Y, (2.0 + e[1]) + (-0.5 + e[2]) * tt + 0.3 * randn(rng))
            end
        end
        return DataFrame(ID = ID, t = T, y = Y)
    end

    @testset "batch marginal matches the exact linear-Gaussian value" begin
        dm = DataModel(ri_model, _ri_df(6); primary_id = :ID, time_col = :t)
        fe = NoLimits.get_fixed(NoLimits.get_model(dm))
        θ = NoLimits.get_θ0_untransformed(fe)
        θ_re = NoLimits._symmetrize_psd_params(θ, fe)
        _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_ll_cache(dm; force_saveat = true)
        cache = cache isa AbstractVector ? cache[1] : cache

        # y_i ~ N(a .+ b .* t, σ²I + Z Ω Z') for this model, so the marginal is exact.
        Z = hcat(ones(length(ts)), ts)
        V = Symmetric(
            0.3^2 * Matrix(I, length(ts), length(ts)) +
                Z * [0.4 0.15; 0.15 0.25] * Z'
        )
        rows = NoLimits.get_row_groups(dm).obs_rows
        for bi in 1:3
            inds = NoLimits.get_inds(infos[bi])
            @test length(inds) == 1
            y = NoLimits.get_df(dm).y[rows[only(inds)]]
            exact = logpdf(MvNormal(2.0 .- 0.5 .* ts, V), Vector{Float64}(y))
            for level in (3, 5)
                bll = NoLimits._ghq_batch_ll(dm, infos[bi], θ_re, cc, cache, level)
                @test isfinite(bll)
                @test isapprox(bll, exact; rtol = 1.0e-5)
            end
        end
        # The prior-centered level-2 sum of batch 1 is negative: `fallback = false` (used by
        # the post-fit rule check, #424) reports it instead of using the level-1 rule.
        m1 = NoLimits.build_re_measure_from_batch(infos[1], θ_re, cc, dm, cache)
        sg2 = NoLimits.get_sparse_grid(2, 2)
        @test NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, m1, sg2, cc, cache; fallback = false) == -Inf
        @test NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, m1, sg2, cc, cache) ≈
            NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, m1, NoLimits.get_sparse_grid(2, 1), cc, cache)
        # the mode-centered rule of an MvNormal random effect does not allocate per node: only
        # the per-node result vector may grow (#515; before: 168 B per node)
        mc = NoLimits._ghq_adaptive_measure(dm, infos[1], θ_re, cc, cache, m1, nothing)
        @test mc isa NoLimits.CenteredREMeasure
        sl, sh = NoLimits.get_sparse_grid(2, 3), NoLimits.get_sparse_grid(2, 5)
        kern(sg) = NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, mc, sg, cc, cache)
        kern(sl), kern(sh)
        dn = size(sh.nodes, 2) - size(sl.nodes, 2)
        @test @allocated(kern(sh)) - @allocated(kern(sl)) <= 16 * dn
    end

    @testset "fit recovers what Laplace recovers, with a finite objective" begin
        dm = DataModel(ri_model, _ri_df(30); primary_id = :ID, time_col = :t)
        θ0 = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(ri_model))
        θ0 = ComponentArray(copy(θ0), getaxes(θ0))
        θ0.a = 1.0
        θ0.b = 0.0
        θ0.σ = 1.0
        θ0.Ω = [1.0 0.0; 0.0 1.0]
        kw = (; theta_0_untransformed = θ0, serialization = NoLimits.EnsembleSerial())
        res_l = fit_model(dm, NoLimits.Laplace(); kw...)
        res_g = fit_model(dm, NoLimits.GHQuadrature(level = 5); kw...)

        @test isfinite(get_objective(res_g))
        # qualified: MCMCChains also exports get_params, ambiguous when batched
        p_l = NoLimits.get_params(res_l; scale = :untransformed)
        p_g = NoLimits.get_params(res_g; scale = :untransformed)
        # This model is linear-Gaussian, so Laplace is exact and adaptive
        # quadrature must reproduce it at any level.
        @test isapprox(p_g.σ, p_l.σ; rtol = 0.02)
        @test isapprox(p_g.Ω, p_l.Ω; rtol = 0.15)
        @test isapprox(get_objective(res_g), get_objective(res_l); rtol = 1.0e-4)
    end
end

# Eight random effects per individual: the level-2 Smolyak rule puts weight -7 on the
# mode. On a linear-Gaussian model the whitened integrand is constant, so adaptive GHQ
# must still return the exact marginal at every level.
@testset "AGHQ is exact for a linear-Gaussian model with 8 random effects" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(8), Diagonal(fill(0.25, 8))); column = :ID)
        end
        @formulas begin
            mu = a + η[1] + η[2] * t + η[3] * t^2 + η[4] * t^3 + η[5] * t^4 +
                η[6] * t^5 + η[7] * t^6 + η[8] * t^7
            y ~ Normal(mu, σ)
        end
    end
    ts = collect(range(-1.0, 1.0; length = 12))
    rng = Xoshiro(3)
    df = DataFrame(ID = fill("s1", 12), t = ts, y = 1.0 .+ 0.6 .* randn(rng, 12))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θ = NoLimits._symmetrize_psd_params(NoLimits.get_θ0_untransformed(fe), fe)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_ll_cache(dm; force_saveat = true)
    cache = cache isa AbstractVector ? cache[1] : cache
    Z = hcat([ts .^ k for k in 0:7]...)
    exact = logpdf(MvNormal(ones(12), Symmetric(0.3^2 * I + 0.25 * Z * Z')), df.y)
    for level in 1:3
        @test isapprox(
            NoLimits._ghq_batch_ll(dm, infos[1], θ, cc, cache, level), exact; atol = 1.0e-8
        )
    end
    # Post-fit rule check (#424): an exact rule agrees with the finer one, no warning.
    rc = @test_logs min_level = Base.CoreLogging.Warn NoLimits._ghq_rule_check(
        dm, infos, θ, cc, cache, 1, Any[nothing]
    )
    @test rc.rule_check.finer_level == 3
    @test rc.rule_check.loglikelihood ≈ exact atol = 1.0e-8
    @test rc.rule_check.loglikelihood_finer ≈ exact atol = 1.0e-8
    @test isempty(rc.rule_check.fallback_batches)
    # The level-5 rule for 8 REs exceeds the node limit: the skipped check is reported (#594).
    @test NoLimits._batch_grid_bound(dm, infos[1], 5) > NoLimits._GHQ_AUTO_MAX_NODES
    rc3 = @test_logs (:warn, r"rule check was skipped") NoLimits._ghq_rule_check(
        dm, infos, θ, cc, cache, 3, Any[nothing]
    )
    @test isnan(rc3.rule_check.loglikelihood_finer)
end

# Issue #151: on ill-conditioned batches the adaptive rule was rejected by the
# *Laplace* admissibility test (λmin > 1e-8·λmax), which sent those batches back to
# the prior-centered rule of #98; its signed sum turns negative, the batch marginal
# becomes -Inf and the whole objective +Inf. That cliff amplified the 1e-16
# reduction-order noise of a threaded/permuted run into an O(1) objective gap.
@testset "GHQuadrature is order-invariant on ill-conditioned data (issue #151)" begin
    ill_model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.0)
            σ = RealNumber(0.5, scale = :log)
            Ω = RealPSDMatrix([0.3 0.0; 0.0 0.3], scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @formulas begin
            mu = (a + η[1]) + (b + η[2]) * t
            y ~ Normal(mu, σ)
        end
    end

    # Mimics stress model M18: times over 1e-3..5e3, |y| over ~4 orders, 1-obs ids
    # alongside one heavily observed id, Ω eigenvalues 0.25 vs 1e-6.
    Ω_true = [0.25 2.0e-4; 2.0e-4 1.0e-6]
    function _ill_df()
        rng = Xoshiro(151)
        L = cholesky(Symmetric(Ω_true)).L
        rows = NamedTuple[]
        function add!(id, n)
            η = L * randn(rng, 2)
            for _ in 1:n
                t = 10.0^(rand(rng) * (log10(5000.0) + 3.0) - 3.0)
                μ = (5.0 + η[1]) + (-0.002 + η[2]) * t
                push!(rows, (; ID = id, t = t, y = μ + 0.3 * randn(rng)))
            end
        end
        add!("id_01", 40)
        for i in 2:9
            add!("id_" * lpad(string(i), 2, '0'), 1)
        end
        for i in 10:24
            add!("id_" * lpad(string(i), 2, '0'), 8)
        end
        df = DataFrame(rows)
        return df[randperm(Xoshiro(3), nrow(df)), :]
    end

    df = _ill_df()
    method = NoLimits.GHQuadrature(level = 3)

    @testset "ill-conditioned but definite -H keeps the adaptive rule" begin
        # One observation at a large time: -H = inv(Ω) + (1/σ²)[1 t; t t²] is positive
        # definite but has condition number ≫ 1e8, which the Laplace test rejects.
        df1 = DataFrame(ID = ["a"], t = [5000.0], y = [-5.0])
        dm1 = DataModel(ill_model, df1; primary_id = :ID, time_col = :t)
        θ0 = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm1)))
        θ = ComponentArray(copy(θ0), getaxes(θ0))
        θ.σ = 0.3
        θ.Ω = [4.0 0.0; 0.0 4.0]
        θ_re = NoLimits.symmetrize_psd_parameters(
            θ, NoLimits.get_fixed(NoLimits.get_model(dm1))
        )
        _, infos, cc = NoLimits.build_re_batch_infos(dm1, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm1; force_saveat = true)
        bstars = NoLimits.empirical_bayes(dm1, θ; rng = Xoshiro(2))
        H = NoLimits._laplace_hessian_b(
            dm1, infos[1], θ_re,
            Vector{Float64}(bstars[1]), cc, cache, nothing, 1
        )
        # Admissible since #157 too: it factorizes without jitter. The old relative test
        # (λmin > 1e-8·λmax) rejected it, which is what forced the fallback below.
        @test NoLimits.negH_definite_without_jitter(H)
        rm = NoLimits.build_centered_re_measure(
            bstars[1], infos[1], 1, θ_re, cc, dm1, cache
        )
        @test rm !== nothing
        @test isapprox(rm.S' * (-H) * rm.S, I(2); rtol = 1.0e-6, atol = 1.0e-6)
        @test isfinite(NoLimits._ghq_batch_ll(dm1, infos[1], θ_re, cc, cache, 3, bstars[1]))
    end

    @testset "serial == threaded" begin
        if Threads.nthreads() < 2
            @info "skipped: needs Threads.nthreads() > 1"
            @test true
            return
        end
        dm_s = DataModel(
            ill_model, df; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleSerial()
        )
        dm_t = DataModel(
            ill_model, df; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleThreads()
        )
        o_s = get_objective(
            fit_model(
                dm_s, method; serialization = NoLimits.EnsembleSerial()
            )
        )
        o_t = get_objective(
            fit_model(
                dm_t, method; serialization = NoLimits.EnsembleThreads()
            )
        )
        @test isfinite(o_s)
        @test isapprox(o_s, o_t; rtol = 1.0e-6)
    end

    @testset "permuting and relabelling individuals" begin
        dm = DataModel(
            ill_model, df; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleSerial()
        )
        ids = unique(df.ID)
        perm = randperm(Xoshiro(7), length(ids))
        relabel = Dict(
            ids[i] => "z" * lpad(string(perm[i]), 3, '0')
                for i in eachindex(ids)
        )
        df2 = copy(df)
        df2.ID = [relabel[i] for i in df.ID]
        df2 = df2[sortperm(df2.ID), :]
        dm2 = DataModel(
            ill_model, df2; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleSerial()
        )
        kw = (; serialization = NoLimits.EnsembleSerial())
        res_a = fit_model(dm, method; kw...)
        res_b = fit_model(dm2, method; kw...)
        oa = get_objective(res_a)
        ob = get_objective(res_b)
        @test isfinite(oa)
        @test abs(oa - ob) <= 1.0e-8 * max(abs(oa), 1.0)
        # qualified: MCMCChains also exports get_params, ambiguous when batched
        pa = NoLimits.get_params(res_a; scale = :untransformed)
        pb = NoLimits.get_params(res_b; scale = :untransformed)
        @test maximum(abs.(collect(pa) .- collect(pb))) <= 1.0e-6
    end
end

# #176: adaptive centering is skipped when a crossed batch is not purely Gaussian, and the
# prior-centered Smolyak rule's signed weights used to turn the batch marginal negative at
# level >= 2 - reported as an Inf objective for the whole fit.
@testset "mixed Gaussian/non-Gaussian crossed batch stays finite" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            ω_id = RealNumber(0.5, scale = :log)
            α = RealNumber(2.0, scale = :log)
            β = RealNumber(2.0, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, ω_id); column = :ID)
            η_site = RandomEffect(Beta(α, β); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η_id + (η_site - 0.5), σ)
        end
    end
    rng = Xoshiro(42)
    df = DataFrame(
        ID = repeat(1:6, inner = 2), SITE = repeat(1:6, inner = 2),
        t = repeat([0.0, 1.0], 6), y = rand(rng, 12) .+ 0.5
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm, GHQuadrature(level = 3, optim_kwargs = (maxiters = 5,));
        rng = Xoshiro(42)
    )
    @test isfinite(get_objective(res))
    rc = get_notes(res).rule_check
    @test rc.level == 3 && rc.finer_level == 5
    @test isfinite(rc.loglikelihood) && isfinite(rc.loglikelihood_finer)
    @test rc.fallback_batches == Int[]
    # 2-D non-Gaussian batch, unconverged rule: AD still matches FD of the objective (#424).
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    fv = v -> NoLimits.ghq_marginal(dm, ComponentArray(v, getaxes(θ̂)); level = 3)
    v = collect(θ̂)
    @test ForwardDiff.gradient(fv, v) ≈
        FiniteDifferences.grad(central_fdm(5, 1), fv, v)[1] rtol = 1.0e-5 atol = 1.0e-7
end

@testset "Transports for one-sided shifted supports (#249 NL-05)" begin
    # Pareto has support (θ, ∞) with θ ≠ 0, and GEV with ξ < 0 has support (-∞, μ - σ/ξ).
    # Both used to pass prevalidation and then fail with "unsupported support".
    m_par = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Pareto(3.0, 3.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    m_gev = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(GeneralizedExtremeValue(0.0, 1.0, -0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    rng = Xoshiro(4)
    for (m, ηs) in (
            (m_par, rand(rng, Pareto(3.0, 3.0), 6)),
            (m_gev, rand(rng, GeneralizedExtremeValue(0.0, 1.0, -0.5), 6)),
        )
        df = DataFrame(
            ID = repeat(1:6, inner = 3), t = repeat(0.0:2.0, 6),
            y = 0.5 .+ repeat(ηs, inner = 3) .+ 0.3 .* randn(rng, 18)
        )
        dm = DataModel(m, df; primary_id = :ID, time_col = :t)
        res = fit_model(dm, NoLimits.GHQuadrature(; level = 1, optim_kwargs = (maxiters = 2,)))
        @test isfinite(NoLimits.get_objective(res))
        @test NoLimits.get_objective(res) < 1.0e6
    end
end

# ============================================================
# Issue #286: ℝ-supported non-Gaussian REs must get the adaptive (mode-centered)
# rule; on the prior-centered rule the estimate drifts *away* with the level.
# ============================================================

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

const _GHQ_GAMMA_DECAY_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(2.0, scale = :log)
        b = RealNumber(1.0, scale = :log)
        σ = RealNumber(0.3, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Gamma(a, b); column = :ID)
    end
    @formulas begin
        y ~ Normal(η * exp(-0.3 * t), σ)
    end
end

@testset "GHQuadrature leaves the start: EB warm starts only from accepted iterates (#456)" begin
    # Warm starts from a far rejected trial made every backtracked trial near the start
    # fail Armijo; the fit returned the start values with retcode Failure.
    n = 20
    df0 = DataFrame(ID = repeat(1:n, inner = 4), t = repeat([0.0, 1, 2, 4], n), y = 0.0)
    dm0 = DataModel(_GHQ_GAMMA_DECAY_MODEL, df0; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm0; rng = MersenneTwister(5))
    dm = DataModel(_GHQ_GAMMA_DECAY_MODEL, sim; primary_id = :ID, time_col = :t)
    θ0 = ComponentArray(a = 2.0, b = 1.0, σ = 0.3)
    r = fit_model(
        dm, GHQuadrature(optim_kwargs = (; maxiters = 60)); theta_0_untransformed = θ0
    )
    p = NoLimits.get_params(r; scale = :untransformed)
    @test maximum(abs, collect(p) .- collect(θ0)) > 1.0e-3
    @test NoLimits.get_converged(r)
end

@testset "GHQuadrature edge modes of a bounded RE warn once, without self-advice (#594)" begin
    # Gamma(0.5, b) prior and three subjects with negative data: EB modes on η = 0.
    n = 12
    rng = Xoshiro(2)
    df = DataFrame(ID = repeat(1:n, inner = 4), t = repeat([0.0, 1, 2, 4], n), y = 0.0)
    for i in 1:n
        q = i <= 3 ? 0.0 : rand(rng, Gamma(0.5, 1.0))
        for k in 1:4
            r = 4(i - 1) + k
            df.y[r] = (i <= 3 ? -0.5 : q * exp(-0.3 * df.t[r])) + 0.3 * randn(rng)
        end
    end
    dm = DataModel(_GHQ_GAMMA_DECAY_MODEL, df; primary_id = :ID, time_col = :t)
    # `:auto` refits at several levels; only the returned level reports.
    res = @test_logs (:warn, r"only the returned empirical Bayes estimates are affected") min_level = Base.CoreLogging.Warn fit_model(
        dm, GHQuadrature(); constants = (; a = 0.5)
    )
    @test NoLimits.get_method(res).level > 5
end

# ── Mini-batching over RE batches (#281) ─────────────────────────────────────

struct _GHQMBRec
    nb::Vector{Int}
    it::Vector{Int}
    rngs::Vector{Any}
end
function (r::_GHQMBRec)(nbatches::Int, iter::Int, rng)
    push!(r.nb, nbatches)
    push!(r.it, iter)
    push!(r.rngs, rng)
    return [1, 2]
end

@testset "GHQuadrature mini-batching (#281)" begin
    dm = fx_re_dm()
    ser = SciMLBase.EnsembleSerial()
    lvl = 2

    # `:all` reproduces the pre-#281 default path exactly.
    r_def = fit_model(
        dm, NoLimits.GHQuadrature(level = lvl, optim_kwargs = (; maxiters = 5));
        serialization = ser
    )
    r_all = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl, optim_kwargs = (; maxiters = 5));
            schedule = :all
        );
        serialization = ser
    )
    @test NoLimits.get_objective(r_def) == NoLimits.get_objective(r_all)
    @test NoLimits.get_params(r_def; scale = :transformed) ==
        NoLimits.get_params(r_all; scale = :transformed)
    # every batch selected + the same LBFGS reproduces the unwrapped fit
    r_full = @test_logs (:warn, r"stochastic") match_mode = :any fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl, optim_kwargs = (; maxiters = 5));
            schedule = 6, optimizer = NoLimits.GHQuadrature().optimizer
        );
        serialization = ser
    )
    @test NoLimits.get_objective(r_full) ≈ NoLimits.get_objective(r_def) rtol = 1.0e-8
    @test NoLimits.get_params(r_full; scale = :transformed) ≈
        NoLimits.get_params(r_def; scale = :transformed) rtol = 1.0e-6

    # One schedule call per optimizer iteration, always with the fit rng.
    rec = _GHQMBRec(Int[], Int[], Any[])
    rng = MersenneTwister(1)
    res_rec = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl); schedule = rec, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 4)
        );
        rng = rng, serialization = ser
    )
    @test rec.it == collect(1:4)
    @test all(==(6), rec.nb)
    @test all(x -> x === rng, rec.rngs)
    @test isfinite(NoLimits.get_objective(res_rec))

    # Integer schedule: runs, finite objective, reproducible for a fixed rng.
    mk() = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        rng = MersenneTwister(7), serialization = ser
    )
    res_a = mk()
    @test isfinite(NoLimits.get_objective(res_a))
    @test NoLimits.get_params(res_a; scale = :transformed) ==
        NoLimits.get_params(mk(); scale = :transformed)

    # The reported objective is the FULL-data one at the fitted parameters, with the
    # penalty added exactly once (unscaled).
    pen = (; a = 100.0)
    res_pen = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        penalty = pen, rng = MersenneTwister(5), serialization = ser
    )
    θhat = NoLimits.get_params(res_pen; scale = :untransformed)
    res_full = fit_model(
        dm,
        NoLimits.GHQuadrature(
            level = lvl, optimizer = Optimisers.Adam(0.0),
            optim_kwargs = (; maxiters = 1)
        );
        penalty = pen, theta_0_untransformed = θhat, serialization = ser
    )
    @test isapprox(
        NoLimits.get_objective(res_pen), NoLimits.get_objective(res_full); rtol = 1.0e-8
    )
end
