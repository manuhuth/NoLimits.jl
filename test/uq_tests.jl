using Test
using NoLimits
using OptimizationNLopt
using LikelihoodProfiler
using DataFrames
using Distributions
using ComponentArrays
using Random
using LinearAlgebra
using ForwardDiff
using OptimizationOptimJL
using NoLimits.LineSearches
import Turing   # MCMC/VI need the Turing extension loaded (#36)

# Profile intervals must be real numbers that bracket the estimate on both scales.
function _assert_profile_interval(uq)
    for scale in (:natural, :transformed)
        est = get_uq_estimates(uq; scale = scale, as_component = false)
        ints = get_uq_intervals(uq; scale = scale, as_component = false)
        @test ints !== nothing
        @test all(isfinite, ints.lower)
        @test all(isfinite, ints.upper)
        @test all(ints.lower .< est .< ints.upper)
    end
    return @test all(get_uq_diagnostics(uq).endpoint_found)
end

# ── Shared models (UQ assertions need specific calculate_se flag patterns, so
# these stay local rather than using the fx_ fixtures; each distinct flag
# pattern is compiled once and shared across the testsets that use it.) ──────

# No-RE, mixed se flags, no priors (Wald MLE).
const _UQ_NORE_MODEL = @Model begin
    @covariates begin
        t = Covariate()
    end
    @fixedEffects begin
        a = RealNumber(0.2, calculate_se = true)
        b = RealNumber(0.1, calculate_se = false)
        σ = RealNumber(0.3, scale = :log, calculate_se = true)
    end
    @formulas begin
        y ~ Normal(a + b * t, σ)
    end
end

# Same shape with priors (MAP / MCMC / VI / mcmc_refit).
const _UQ_NORE_P_MODEL = @Model begin
    @covariates begin
        t = Covariate()
    end
    @fixedEffects begin
        a = RealNumber(0.2, prior = Normal(0.0, 1.0), calculate_se = true)
        b = RealNumber(0.1, prior = Normal(0.0, 1.0), calculate_se = false)
        σ = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 0.5), calculate_se = true)
    end
    @formulas begin
        y ~ Normal(a + b * t, σ)
    end
end
const _UQ_NORE_P_DM = DataModel(
    _UQ_NORE_P_MODEL,
    DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.2, 0.3, 0.1, 0.2]
    );
    primary_id = :ID, time_col = :t
)

# Scalar RE with se on (a, ω) but not σ (Wald / sandwich / MCEM testsets).
const _UQ_RE_MODEL = @Model begin
    @covariates begin
        t = Covariate()
    end
    @fixedEffects begin
        a = RealNumber(0.2, calculate_se = true)
        ω = RealNumber(0.6, scale = :log, calculate_se = true)
        σ = RealNumber(0.3, scale = :log, calculate_se = false)
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end
const _UQ_RE_DM = DataModel(
    _UQ_RE_MODEL,
    DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.2, 0.25, 0.1, 0.15, 0.3, 0.35]
    );
    primary_id = :ID, time_col = :t
)
# One Laplace fit shared by the Wald and sandwich testsets.
const _UQ_RE_RES_LAP = fit_model(_UQ_RE_DM, NoLimits.Laplace())

# Wald covariance from the exact negative log-likelihood `nll(x, y)` of one subject.
function _uq_exact_vcov(nll, ys, x, vcov)
    Hi = inv(ForwardDiff.hessian(q -> sum(nll(q, y) for y in ys), x))
    vcov === :hessian && return Hi
    G = reduce(hcat, (ForwardDiff.gradient(q -> nll(q, y), x) for y in ys))
    return Hi * G * G' * Hi
end
# `_UQ_RE_RES_LAP` in (a, log ω) with σ at its estimate; Laplace is exact for this model.
function _uq_re_exact_vcov(vcov)
    θ = get_params(_UQ_RE_RES_LAP; scale = :untransformed)
    nll(q, y) = -logpdf(MvNormal(fill(q[1], 2), Symmetric(θ.σ^2 * I(2) + exp(2 * q[2]) * ones(2, 2))), y)
    return _uq_exact_vcov(nll, ([0.2, 0.25], [0.1, 0.15], [0.3, 0.35]), [θ.a, log(θ.ω)], vcov)
end

# Single-se no-RE model (profile MLE + mcmc_refit error path).
const _UQ_SE1_MODEL = @Model begin
    @covariates begin
        t = Covariate()
    end
    @fixedEffects begin
        a = RealNumber(0.2, calculate_se = true)
        σ = RealNumber(0.3, scale = :log, calculate_se = false)
    end
    @formulas begin
        y ~ Normal(a, σ)
    end
end

@testset "UQ Wald for MLE" begin
    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.2, 0.3, 0.1, 0.2, 0.25, 0.35]
    )
    dm = DataModel(_UQ_NORE_MODEL, df; primary_id = :ID, time_col = :t)
    # After two iterations the Hessian is indefinite: no finite standard errors (#602).
    res2 = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    uq2 = @test_logs (:warn, r"not positive definite") match_mode = :any compute_uq(res2; method = :wald, n_draws = 30)
    @test all(isnan, get_uq_vcov(uq2))
    res = fit_model(dm, NoLimits.MLE())

    uq = compute_uq(res; method = :wald, n_draws = 30, rng = Random.Xoshiro(1))
    @test isempty(get_uq_diagnostics(uq).indefinite_parameters)
    @test get_uq_backend(uq) == :wald
    @test get_uq_source_method(uq) == :mle
    names = get_uq_parameter_names(uq)
    @test names == [:a, :σ]
    est = get_uq_estimates(uq)
    @test est isa ComponentArray
    ints = get_uq_intervals(uq)
    @test ints !== nothing
    @test hasproperty(ints, :lower)
    @test size(get_uq_vcov(uq)) == (2, 2)
    @test size(get_uq_draws(uq)) == (30, 2)
    Vt = get_uq_vcov(uq; scale = :transformed)
    λmin = minimum(eigvals(Symmetric(0.5 .* (Vt .+ Vt'))))
    @test λmin >= -1.0e-10
    d = get_uq_diagnostics(uq)
    @test haskey(d, :vcov_projected)
    @test haskey(d, :vcov_min_eig_raw)
    @test haskey(d, :vcov_min_eig_used)
    @test haskey(d, :vcov_n_eigs_clipped)
    @test haskey(d, :hessian_reduced)
    @test haskey(d, :inactive_fixed_effects_held_constant)
    @test d.hessian_reduced
    @test d.inactive_fixed_effects_held_constant
    @test d.vcov_min_eig_used >= -1.0e-10

    # #306 finding 6: intervals and monotone natural SEs are closed form, not draw quantiles.
    est_t = get_uq_estimates(uq; scale = :transformed, as_component = false)
    ints_t = get_uq_intervals(uq; scale = :transformed, as_component = false)
    se_t = sqrt.(diag(get_uq_vcov(uq; scale = :transformed)))
    z = quantile(Normal(), 0.975)
    @test ints_t.lower ≈ est_t .- z .* se_t atol = 1.0e-12
    @test ints_t.upper ≈ est_t .+ z .* se_t atol = 1.0e-12
    ints_n = get_uq_intervals(uq; scale = :natural, as_component = false)
    # σ is the :log coordinate (index 2), a is :identity (index 1).
    @test ints_n.lower[2] == exp(ints_t.lower[2])
    @test ints_n.upper[2] == exp(ints_t.upper[2])
    @test ints_n.lower[1] == ints_t.lower[1]
    se_n = sqrt.(diag(get_uq_vcov(uq; scale = :natural)))
    @test se_n[1] ≈ se_t[1] rtol = 1.0e-12
    @test se_n[2] ≈ sqrt(expm1(se_t[2]^2) * exp(2 * est_t[2] + se_t[2]^2)) rtol = 1.0e-12

    uq_const = compute_uq(
        res; method = :wald, constants = (a = 0.2,), n_draws = 30, rng = Random.Xoshiro(2)
    )
    @test get_uq_parameter_names(uq_const) == [:σ]

    # Symbol-valued options and accessor scales also accept strings (#255).
    uq_str = compute_uq(
        res; method = "wald", interval = "wald", vcov = "hessian",
        hessian_backend = "auto", n_draws = 30, rng = Random.Xoshiro(1)
    )
    @test get_uq_backend(uq_str) == get_uq_backend(uq)
    @test get_uq_estimates(uq_str; scale = "natural") == get_uq_estimates(uq; scale = :natural)
    @test get_uq_parameter_names(uq_str; scale = "transformed") ==
        get_uq_parameter_names(uq; scale = :transformed)
    @test get_uq_vcov(uq_str; scale = "transformed") == get_uq_vcov(uq; scale = :transformed)
    @test get_uq_draws(uq_str; scale = "natural") == get_uq_draws(uq; scale = :natural)
    @test get_uq_intervals(uq_str; scale = "natural").lower ==
        get_uq_intervals(uq; scale = :natural).lower
    @test_throws ErrorException compute_uq(res; method = "wlad", n_draws = 5)
    @test_throws ArgumentError get_uq_estimates(uq; scale = "nautral")
    # :auto is :forwarddiff for MLE
    uq_ad = compute_uq(res; method = :wald, hessian_backend = :forwarddiff, n_draws = 30, rng = Random.Xoshiro(1))
    @test get_uq_vcov(uq_ad) == get_uq_vcov(uq)
    # the exact Laplace/FOCEI Hessian
    @test_throws ArgumentError compute_uq(res; method = :wald, hessian_backend = :ad_gradient)
end

@testset "UQ Wald for MAP" begin
    res = fit_model(_UQ_NORE_P_DM, NoLimits.MAP(; optim_kwargs = (maxiters = 2,)))

    uq = compute_uq(res; method = :wald, n_draws = 30, rng = Random.Xoshiro(3))
    @test get_uq_backend(uq) == :wald
    @test get_uq_source_method(uq) == :map
    @test get_uq_parameter_names(uq) == [:a, :σ]
    @test size(get_uq_vcov(uq)) == (2, 2)
    uq_ad = compute_uq(res; method = :wald, hessian_backend = :forwarddiff, n_draws = 30, rng = Random.Xoshiro(3))
    @test get_uq_vcov(uq_ad) == get_uq_vcov(uq)
end

# The log-likelihood of a Laplace outcome is piecewise linear in its location, so its Hessian holds nothing about
# (a, c). The information of the model is X'X / b² for them and one per observation for log b.
@testset "Wald UQ with a Distributions.Laplace outcome" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.5, prior = Normal(0.0, 1.0))
            c = RealNumber(-0.2, prior = Normal(0.0, 1.0))
            b = RealNumber(0.4, scale = :log, prior = LogNormal(0.0, 1.0))
        end
        @formulas begin
            y ~ Distributions.Laplace(a + c * t, b)
            z ~ Normal(a, 0.5)
        end
    end
    rng = Random.Xoshiro(3)
    df = DataFrame(ID = repeat(1:12; inner = 4), t = repeat(0.0:3.0, 12), w = repeat(1.0:3.0; inner = 16))
    df.y = Vector{Union{Missing, Float64}}(1.0 .- 0.3 .* df.t .+ rand(rng, Distributions.Laplace(0.0, 0.4), 48))
    df.z = 1.0 .+ 0.5 .* randn(rng, 48)
    df.y[[3, 17]] .= missing
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    rows(i) = findall(==(i), df.ID)
    x(j) = [1.0, df.t[j]]
    function info(θ, js)     # information in (a, c, log b)
        on = filter(j -> !ismissing(df.y[j]), js)
        return cat(sum(x(j) * x(j)' for j in on) ./ θ.b^2 + [length(js) / 0.25 0.0; 0.0 0.0], length(on); dims = (1, 2))
    end
    function score(θ, j)     # gradient of the negative log-likelihood of row j
        g = [(θ.a - df.z[j]) / 0.25, 0.0, 0.0]
        ismissing(df.y[j]) && return g
        r = df.y[j] - (θ.a + θ.c * df.t[j])     # the fit passes through some rows: at r = 0 AD takes the slope 1 for abs
        return g .+ [-copysign(1.0, r) / θ.b .* x(j); 1 - abs(r) / θ.b]
    end
    vcov_t(res; kw...) = get_uq_vcov(compute_uq(res; n_draws = 30, kw...); scale = :transformed)
    # the priors have curvature 1 in a, c and log b
    for (method, prior) in ((NoLimits.MLE(), 0.0), (NoLimits.MAP(), 1.0))
        res = fit_model(dm, method)
        @test vcov_t(res) ≈ inv(info(get_params(res; scale = :untransformed), 1:48) + prior * I) rtol = 1.0e-6
    end
    # robust covariances use the same Hessian, and warn that it assumes Laplace distributed errors
    res = fit_model(dm, NoLimits.MLE())
    θ = get_params(res; scale = :untransformed)
    G = reduce(hcat, [sum(score(θ, j) for j in rows(i)) for i in 1:12])
    Hi = inv(info(θ, 1:48))
    Vs = @test_logs (:warn, r"errors are Laplace distributed") match_mode = :any vcov_t(res; vcov = :sandwich)
    @test Vs ≈ Hi * G * G' * Hi rtol = 1.0e-6
    @test vcov_t(res; vcov = :cr2) ≈ first(NoLimits._wald_leverage_sandwich(G, [info(θ, rows(i)) for i in 1:12], :cr2)) rtol = 1.0e-6
    # weights of the individuals
    resw = fit_model(DataModel(model, df; primary_id = :ID, time_col = :t, weights = :w), NoLimits.MLE())
    θ = get_params(resw; scale = :untransformed)
    w(i) = df.w[first(rows(i))]
    Gw = reduce(hcat, [w(i) .* sum(score(θ, j) for j in rows(i)) for i in 1:12])
    Hw = inv(sum(w(i) .* info(θ, rows(i)) for i in 1:12))
    @test vcov_t(resw) ≈ Hw * Gw * Gw' * Hw rtol = 1.0e-6
    # the same outcomes as one vector, whose first component is missing in two rows
    model_v = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.5)
            c = RealNumber(-0.2)
            b = RealNumber(0.4, scale = :log)
        end
        @formulas begin
            u ~ product_distribution([Distributions.Laplace(a + c * t, b), Normal(a, 0.5)])
        end
    end
    df.u = [Union{Missing, Float64}[y, z] for (y, z) in zip(df.y, df.z)]
    resv = fit_model(DataModel(model_v, df; primary_id = :ID, time_col = :t), NoLimits.MLE())
    @test vcov_t(resv) ≈ inv(info(get_params(resv; scale = :untransformed), 1:48)) rtol = 1.0e-6
    # inside a truncated distribution it keeps its own Hessian, here that of an Exponential
    model_t = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            b = RealNumber(0.4, scale = :log)
        end
        @formulas begin
            s ~ truncated(Distributions.Laplace(0.0, b), 0.0, Inf)
        end
    end
    df.s = rand(rng, Exponential(0.5), 48)
    rest = fit_model(DataModel(model_t, df; primary_id = :ID, time_col = :t), NoLimits.MLE())
    @test vcov_t(rest) ≈ [1 / 48;;] rtol = 1.0e-4
end

@testset "UQ chain for MCMC" begin
    res = fit_model(
        _UQ_NORE_P_DM,
        NoLimits.MCMC(; turing_kwargs = (n_samples = 18, n_adapt = 2, progress = false))
    )

    uq = compute_uq(res; method = :chain, mcmc_draws = 15, rng = Random.Xoshiro(4))
    @test get_uq_backend(uq) == :chain
    @test get_uq_source_method(uq) == :mcmc
    @test get_uq_parameter_names(uq) == [:a, :σ]
    @test size(get_uq_draws(uq)) == (15, 2)
    d = get_uq_diagnostics(uq)
    @test d.requested_draws == 15
    @test d.used_draws == 15
    @test d.available_draws >= d.used_draws

    # #306 finding 3: the transformed scale must be the forward transform of the chain,
    # not a copy of the natural-scale numbers.
    est_n = get_uq_estimates(uq; scale = :natural, as_component = false)
    est_t = get_uq_estimates(uq; scale = :transformed, as_component = false)
    draws_n = get_uq_draws(uq; scale = :natural)
    draws_t = get_uq_draws(uq; scale = :transformed)
    @test draws_t[:, 2] ≈ log.(draws_n[:, 2])
    @test draws_t != draws_n
    @test est_t[2] ≈ mean(log.(draws_n[:, 2]))
    @test est_t[1] == est_n[1]
    ints_t = get_uq_intervals(uq; scale = :transformed, as_component = false)
    ints_n = get_uq_intervals(uq; scale = :natural, as_component = false)
    # Interpolated draw quantiles are only approximately equivariant, so compare loosely.
    @test ints_t.lower[2] ≈ log(ints_n.lower[2]) rtol = 0.05
    @test ints_t.upper[2] < ints_n.upper[2]
end

@testset "UQ chain for VI" begin
    res = fit_model(
        _UQ_NORE_P_DM, NoLimits.VI(; turing_kwargs = (max_iter = 15, progress = false));
        rng = Random.Xoshiro(401)
    )

    uq = compute_uq(res; method = :chain, mcmc_draws = 35, rng = Random.Xoshiro(402))
    @test get_uq_backend(uq) == :chain
    @test get_uq_source_method(uq) == :vi
    @test get_uq_parameter_names(uq) == [:a, :σ]
    @test size(get_uq_draws(uq)) == (35, 2)
    d = get_uq_diagnostics(uq)
    @test d.requested_draws == 35
    @test d.used_draws == 35
    @test d.source == :vi_posterior

    uq_auto = compute_uq(res; method = :auto, n_draws = 22, rng = Random.Xoshiro(403))
    @test get_uq_backend(uq_auto) == :chain
    @test size(get_uq_draws(uq_auto)) == (22, 2)

    uq_const = compute_uq(
        res; method = :chain, constants = (a = 0.2,),
        mcmc_draws = 20, rng = Random.Xoshiro(404)
    )
    @test get_uq_parameter_names(uq_const) == [:σ]
    @test size(get_uq_draws(uq_const)) == (20, 1)
end

@testset "UQ errors when no active calculate_se parameters" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2, calculate_se = false)
            σ = RealNumber(0.3, scale = :log, calculate_se = false)
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [0.2, 0.3]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))

    @test_throws ErrorException compute_uq(res; method = :wald, n_draws = 50)
end

@testset "UQ Wald for Laplace" begin
    res = _UQ_RE_RES_LAP

    uq = compute_uq(res; method = :wald, n_draws = 30, rng = Random.Xoshiro(5))
    @test get_uq_backend(uq) == :wald
    @test get_uq_source_method(uq) == :laplace
    @test get_uq_parameter_names(uq) == [:a, :ω]
    @test size(get_uq_vcov(uq)) == (2, 2)
    # exact Hessian by default (#737), finite differences on request
    @test get_uq_vcov(uq; scale = :transformed) ≈ _uq_re_exact_vcov(:hessian) rtol = 1.0e-8
    uq_fd = compute_uq(res; method = :wald, hessian_backend = :fd_gradient, n_draws = 30)
    @test_logs (:warn, r"were not used: the Hessian is exact") match_mode = :any compute_uq(
        res; method = :wald, fd_abs_step = 1.0e-3, n_draws = 30
    )
    @test get_uq_diagnostics(uq_fd).hessian_backend == :fd_gradient
    @test get_uq_vcov(uq_fd; scale = :transformed) ≈ _uq_re_exact_vcov(:hessian) rtol = 1.0e-3
    @test size(get_uq_draws(uq)) == (30, 2)
    d = get_uq_diagnostics(uq)
    @test d.hessian_backend == :ad_gradient
    @test haskey(d, :hessian_reduced)
    @test haskey(d, :inactive_fixed_effects_held_constant)
    @test d.hessian_reduced
    @test d.inactive_fixed_effects_held_constant
    # AD of the Laplace objective holds the modes fixed: rejected at the entry point
    @test_throws ArgumentError compute_uq(res; method = :wald, hessian_backend = :forwarddiff)
end

function _uq_psd_re_model(scale::Symbol)
    if scale === :lie
        return @Model begin
            @covariates begin
                t = Covariate()
            end
            @fixedEffects begin
                a = RealNumber(0.2, calculate_se = false)
                σ = RealNumber(0.5, scale = :log, calculate_se = false)
                Ω = RealLiePSDMatrix(Matrix{Float64}(I, 2, 2); calculate_se = true)
            end
            @randomEffects begin
                η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
            end
            @formulas begin
                y ~ Normal(a + η[1] + η[2] * t, σ)
            end
        end
    end
    return @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2, calculate_se = false)
            σ = RealNumber(0.5, scale = :log, calculate_se = false)
            Ω = RealPSDMatrix(Matrix(I, 2, 2), scale = scale, calculate_se = true)
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η[1] + η[2] * t, σ)
        end
    end
end

# 12 subjects x 3 observations, random intercept AND random slope: with only `η[1]` in the
# formula the second random effect never reached the likelihood, so two of the three Ω
# coordinates were structurally unidentified and their Wald variance was ~1e12 - draws then
# overflowed on the natural scale and `get_uq_vcov` was a coin flip on where the optimizer
# landed (#159). Both effects must enter the observation for the covariance to be estimable.
function _uq_psd_re_df()
    ids = [Symbol("S", i) for i in 1:12]
    y = [
        0.1, 0.21, 0.32, 0.02, -0.08, -0.15, 0.15, 0.19, 0.27, -0.05, 0.04, 0.11,
        0.22, 0.3, 0.41, -0.12, -0.06, 0.01, 0.08, 0.17, 0.25, 0.31, 0.36, 0.44,
        -0.02, 0.06, 0.14, 0.18, 0.24, 0.29, 0.05, 0.12, 0.2, -0.09, -0.01, 0.07,
    ]
    return DataFrame(ID = repeat(ids; inner = 3), t = repeat([0.0, 1.0, 2.0], 12), y = y)
end

@testset "UQ Wald for Laplace with PSD fixed covariance (cholesky/expm/lie)" begin
    # n_coords is the transformed free-coordinate count: n(n+1)/2 = 3 for a 2x2 in
    # every PSD scale (:cholesky stores the lower triangle, :expm the upper, :lie [λ; α]).
    for (scale, n_coords, seed) in ((:cholesky, 3, 31), (:expm, 3, 32), (:lie, 3, 33))
        model = _uq_psd_re_model(scale)
        dm = DataModel(model, _uq_psd_re_df(); primary_id = :ID, time_col = :t)
        # The Wald Hessian is only finite at a properly converged estimate - at a degenerate
        # point it is NaN and `compute_uq` says so rather than returning NaN silently. The step
        # cap is what keeps the fit out of that region.
        res = fit_model(
            dm,
            NoLimits.Laplace(;
                optimizer = OptimizationOptimJL.LBFGS(
                    linesearch = LineSearches.BackTracking(maxstep = 1.0)
                )
            )
        )

        uq = compute_uq(
            res; method = :wald, pseudo_inverse = true,
            n_draws = 40, rng = Random.Xoshiro(seed)
        )
        @test get_uq_backend(uq) == :wald
        @test get_uq_source_method(uq) == :laplace
        names = get_uq_parameter_names(uq)
        @test length(names) == n_coords
        @test all(s -> startswith(String(s), "Ω_"), names)
        V = get_uq_vcov(uq)
        @test size(V) == (n_coords, n_coords)
        @test all(isfinite, V)
        @test isapprox(V, V'; rtol = 1.0e-10, atol = 1.0e-10)
        @test size(get_uq_draws(uq)) == (40, n_coords)

        # At t = 0 the data say nothing about η[2]: Ω_2_1 and Ω_2_2 are named and do not disturb
        # Ω_1_1, whose standard error has a closed form at fixed a and σ.
        df0 = _uq_psd_re_df()
        df0.t .= 0.0
        a, σ, ω = 0.13, 0.07, 0.134
        # on the natural scale at the maximum v = S / 12 of the variance v of a person's mean
        let v = mean(abs2, vec(mean(reshape(df0.y, 3, 12); dims = 1)) .- a), ω2 = v - σ^2 / 3
            θ̂ = ComponentArray(a = a, σ = σ, Ω = [ω2 0.3 * sqrt(ω2); 0.3 * sqrt(ω2) 0.1])
            r = NoLimits.build_fit_result(
                DataModel(model, df0; primary_id = :ID, time_col = :t), NoLimits.Laplace(), θ̂; objective = 1.0
            )
            u = @test_logs (:warn, r"do not determine the covariance entries Ω") match_mode = :any compute_uq(
                r; method = :wald, pseudo_inverse = true, n_draws = 10
            )
            Vn = get_uq_vcov(u)
            @test sqrt(Vn[1, 1]) ≈ v / sqrt(6) rtol = 1.0e-3
            @test all(isnan, diag(Vn)[2:3])
            @test length(get_uq_diagnostics(u).undetermined_covariance) == 2
        end
        scale === :cholesky || continue
        # A direction without curvature that is too small for the limit of 10 (Ω_2_2 has the standard error
        # 6.6), but not for a standard error without it (2.0)
        x = [0.0, 1.0, log(0.01)]
        nat(x) = [exp(2 * x[1]), exp(x[1]) * x[2], x[2]^2 + exp(2 * x[3])]
        H = Matrix(Diagonal([1.0e-12, 1.0, 1.0e-9]))
        nm = [:Ω_1_1, :Ω_2_1, :Ω_2_2]
        function kept_cov(H, G)
            Vn = Matrix(1.0I, 3, 3)
            det = NoLimits._wald_determined_vcov(H, G, [true, false, true])
            ints = NoLimits.UQIntervals(0.95, zeros(3), ones(3))
            out = @test_logs (:warn,) NoLimits._wald_undetermined_cov!(
                Vn, ints, NoLimits.get_fixed(model), [:Ω], [1, 2, 3], nm, x, nat(x), (inv(H),), det, nat
            )
            return out, Vn[3, 3]
        end
        for G in (nothing, [0.0 0.0; 1.0 -1.0; 0.0 0.0])
            out, v3 = kept_cov(H, G)
            @test out == nm && isnan(v3)
            H[3, 3] = 1.0      # determined
            out, v3 = kept_cov(H, G)
            @test out == nm[1:2]
            @test v3 ≈ (G === nothing ? 4 : 8) rtol = 1.0e-6
            H[3, 3] = 1.0e-9
        end
        θ0 = ComponentArray(a = a, σ = σ, Ω = [ω 0.0; 0.3 0.1] * [ω 0.3; 0.0 0.1])
        res0 = NoLimits.build_fit_result(
            DataModel(model, df0; primary_id = :ID, time_col = :t), NoLimits.Laplace(), θ0; objective = 1.0
        )
        @test_throws r"Ω_2_(1, Ω_2_2|2, Ω_2_1) are only weakly" compute_uq(res0; method = :wald)
        se = sqrt.(diag(get_uq_vcov(compute_uq(res0; method = :wald, pseudo_inverse = true, n_draws = 10); scale = :transformed)))
        S = sum(abs2, vec(mean(reshape(df0.y, 3, 12); dims = 1)) .- a)
        v = ω^2 + σ^2 / 3
        @test se[1] ≈ inv(sqrt((S / v^3 - 6 / v^2) * 4ω^4 + (6 / v - S / 2v^2) * 4ω^2)) rtol = 1.0e-6
        @test all(>(1.0e5), se[2:3])
    end
end

@testset "Wald natural-scale draw filter rejects unsquarable rows" begin
    # Row observed in the #159 reproduction: every entry is finite, so the old `isfinite`
    # filter kept it, and 4.19e159 squared is Inf - which made get_uq_vcov() all-Inf.
    row = [5.152933056233719e158, 1.4685718986792252e159, 4.185389947927327e159]
    @test all(isfinite, row)
    @test !NoLimits._wald_usable_draw_row(row, 40)
    @test NoLimits._wald_usable_draw_row([0.0134, -4.48e-7, 1.49e-11], 40)
    @test !NoLimits._wald_usable_draw_row([Inf, 0.0, 0.0], 40)
    @test !NoLimits._wald_usable_draw_row([NaN, 0.0, 0.0], 40)
end

@testset "Wald and profile reuse the fit's extra_objective (#331)" begin
    # Normal location model with a known-variance quadratic extra term centred at the
    # sample mean: the estimate is unchanged, so the covariance isolates the term. The
    # objective Hessian is n/σ̂² + k, and Wald must invert exactly that.
    ys = [0.2, 0.3, 0.1, 0.2, 0.25, 0.35]
    df = DataFrame(ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], y = ys)
    dm = DataModel(_UQ_SE1_MODEL, df; primary_id = :ID, time_col = :t)
    c = sum(ys) / length(ys)
    k = 7.0
    res = fit_model(dm, NoLimits.MLE(); extra_objective = θ -> 0.5 * k * (θ.a - c)^2)
    θ̂ = get_params(res; scale = :untransformed)
    @test isapprox(θ̂.a, c; atol = 1.0e-5)

    uq = compute_uq(res; method = :wald, n_draws = 20, rng = Random.Xoshiro(3))
    expected = 1.0 / (length(ys) / θ̂.σ^2 + k)
    @test isapprox(get_uq_vcov(uq; scale = :transformed)[1, 1], expected; rtol = 1.0e-4)

    # the sandwich has the term in the Hessian but not in the scores
    @test_logs (:warn, r"counts the fit's .extra_objective. as a penalty") match_mode = :any compute_uq(
        res; vcov = :sandwich, n_draws = 20
    )

    # Without the term the same fit gives the plain 1/(n/σ̂²).
    res0 = fit_model(dm, NoLimits.MLE())
    uq0 = compute_uq(res0; method = :wald, n_draws = 20, rng = Random.Xoshiro(3))
    θ̂0 = get_params(res0; scale = :untransformed)
    @test isapprox(
        get_uq_vcov(uq0; scale = :transformed)[1, 1],
        θ̂0.σ^2 / length(ys); rtol = 1.0e-4
    )

    # The profile objective must be the fit's objective too, so it is still stationary
    # at the estimate (a plain -loglik profile would not be).
    uqp = compute_uq(res; method = :profile)
    @test get_uq_diagnostics(uqp).loss_at_estimate <= get_uq_diagnostics(uqp).loss_critical
end

@testset "Profile UQ scans the fit's bounds, not the declared ones (#340)" begin
    df = DataFrame(ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], y = [0.2, 0.3, 0.1, 0.2, 0.25, 0.35])
    dm = DataModel(_UQ_SE1_MODEL, df; primary_id = :ID, time_col = :t)
    # `a` is declared unbounded; the fit restricts it to a box narrower than its
    # likelihood interval, so the profile must run out of domain instead of scanning past
    # the estimator's own bounds.
    res_box = fit_model(dm, NoLimits.MLE(; lb = [0.2, -Inf], ub = [0.3, Inf]))
    uq_box = compute_uq(res_box; method = :profile)
    ib = get_uq_intervals(uq_box; scale = :transformed, as_component = false)
    # The left branch runs into the box, so its bound is the endpoint (#461).
    @test ib.lower[1] == 0.2
    @test get_uq_diagnostics(uq_box).left_status == [:AtBound]
    @test ib.upper[1] <= 0.3

    # An estimate on its bound: Wald flags it, the profile's lower endpoint is the bound.
    res_on = fit_model(dm, NoLimits.MLE(; lb = [0.25, -Inf], ub = [Inf, Inf]))
    uq_on = @test_logs (:warn, r"sit on a bound") match_mode = :any compute_uq(
        res_on; method = :wald, n_draws = 20
    )
    @test get_uq_diagnostics(uq_on).at_bound == [:a]
    @test isempty(get_uq_diagnostics(compute_uq(res_box; method = :wald, n_draws = 20)).at_bound)
    up_on = compute_uq(res_on; method = :profile)
    ion = get_uq_intervals(up_on; scale = :transformed, as_component = false)
    @test get_uq_diagnostics(up_on).left_status == [:AtBound]
    @test ion.lower[1] == 0.25
    @test get_uq_diagnostics(up_on).right_status == [:Identifiable]

    # A partial NamedTuple bound is resolved as the fit resolved it (it raised a FieldError),
    # and a vector bound is ordered over the fit's free parameters, also when compute_uq
    # fixes some of them.
    res_nt = fit_model(dm, NoLimits.MLE(; lb = (; a = 0.25)))
    @test get_uq_diagnostics(compute_uq(res_nt; method = :wald, n_draws = 20)).at_bound == [:a]
    up_nt = compute_uq(res_nt; method = :profile)
    @test get_uq_intervals(up_nt; scale = :transformed, as_component = false).lower[1] == 0.25
    σ_on = NoLimits.get_params(res_on; scale = :untransformed).σ
    uq_c = compute_uq(res_on; method = :wald, n_draws = 20, constants = (; σ = σ_on))
    @test get_uq_diagnostics(uq_c).at_bound == [:a]

    # The fit stores the box it searched; a result without it (an older saved fit) is
    # resolved from the method, and a vector bound that matches no layout of the fit is an
    # error instead of a silent fallback to the declared bounds (#507).
    @test NoLimits.get_fit_kwargs(res_on).fit_bounds.lb.a == 0.25
    @test NoLimits.get_fit_kwargs(res_on).fit_bounds.ub.a == Inf
    kw_old = Base.structdiff(NoLimits.get_fit_kwargs(res_on), NamedTuple{(:fit_bounds,)})
    old_fit(m) = NoLimits.FitResult(
        m, NoLimits.get_result(res_on), NoLimits.get_summary(res_on),
        NoLimits.get_diagnostics(res_on), dm, NoLimits.get_fit_args(res_on), kw_old
    )
    res_old = old_fit(NoLimits.get_method(res_on))
    @test get_uq_diagnostics(compute_uq(res_old; method = :wald, n_draws = 20)).at_bound == [:a]
    @test_throws ArgumentError compute_uq(
        old_fit(NoLimits.MLE(; lb = [0.25, -Inf, 0.0])); method = :wald, n_draws = 20
    )

    # Control: the same model fitted without the box does find both endpoints, and they
    # lie outside it — which is exactly what the bounded profile must not report.
    res_free = fit_model(dm, NoLimits.MLE())
    uq_free = compute_uq(res_free; method = :profile)
    ifree = get_uq_intervals(uq_free; scale = :transformed, as_component = false)
    @test all(get_uq_diagnostics(uq_free).endpoint_found)
    @test ifree.lower[1] < 0.2 || ifree.upper[1] > 0.3
end

@testset "Wald n_draws=1 keeps the exact scalar variance (#338)" begin
    df = DataFrame(ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], y = [0.2, 0.3, 0.1, 0.2, 0.25, 0.35])
    dm = DataModel(_UQ_SE1_MODEL, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())
    uq = compute_uq(res; method = :wald, n_draws = 1, rng = Random.Xoshiro(4))
    # `a` is an :identity coordinate, so the natural variance is the transformed one; a
    # single draw used to report it as exactly zero.
    @test get_uq_vcov(uq; scale = :natural)[1, 1] ≈ get_uq_vcov(uq; scale = :transformed)[1, 1]
    @test get_uq_vcov(uq; scale = :natural)[1, 1] > 0

    # Covariances between :identity/:log coordinates are closed-form too, so they neither
    # vanish for one draw nor collapse to correlation ±1 for two.
    res3 = fit_model(fx_nore_dm(), NoLimits.MLE())
    for (nd, seed) in ((1, 1), (2, 1), (2, 2))
        u3 = compute_uq(res3; method = :wald, n_draws = nd, rng = Random.Xoshiro(seed))
        Vt = get_uq_vcov(u3; scale = :transformed)
        μ = get_uq_estimates(u3; scale = :transformed, as_component = false)
        Vn = get_uq_vcov(u3; scale = :natural)
        Eσ = exp(μ[3] + Vt[3, 3] / 2)   # coordinates (a, b, log σ)
        @test Vn[1, 2] ≈ Vt[1, 2] rtol = 1.0e-10
        @test Vn[1, 3] ≈ Vt[1, 3] * Eσ rtol = 1.0e-10
        @test Vn[2, 3] ≈ Vt[2, 3] * Eσ rtol = 1.0e-10
        @test Vn[3, 3] ≈ expm1(Vt[3, 3]) * Eσ^2 rtol = 1.0e-10
        @test Vn ≈ Vn'
    end
end

@testset "_profile_scan_bounds: interior estimates near a bound survive (#341)" begin
    # A strictly interior estimate closer to the bound than the default epsilon used to
    # throw, and the throw sat outside the per-coordinate handler.
    lo, hi = NoLimits._profile_scan_bounds(1.0e-10, 0.0, 1.0, 3.0)
    @test lo < 1.0e-10 < hi
    lo2, hi2 = NoLimits._profile_scan_bounds(0.5, 0.0, 1.0, 3.0)
    @test 0.0 < lo2 < 0.5 < hi2 < 1.0
    # An estimate on its bound gets an empty branch on that side (#461).
    lo3, hi3 = NoLimits._profile_scan_bounds(0.0, 0.0, 1.0, 3.0)
    @test lo3 == 0.0 && 0.0 < hi3 <= 1.0
    @test_throws ErrorException NoLimits._profile_scan_bounds(0.0, 0.0, 0.0, 3.0)
end

@testset "UQ profile for MLE" begin
    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.2, 0.25, 0.1, 0.15, 0.3, 0.35]
    )
    dm = DataModel(_UQ_SE1_MODEL, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))

    uq = compute_uq(
        res;
        method = :profile,
        profile_method = :LIN_EXTRAPOL,
        profile_scan_width = 1.0,
        profile_max_iter = 80,
        rng = Random.Xoshiro(9)
    )
    @test get_uq_backend(uq) == :profile
    @test get_uq_source_method(uq) == :mle
    @test get_uq_parameter_names(uq) == [:a]
    # A dead profiler backend returns NaN bounds and still passes `ints !== nothing`,
    # which is how the LikelihoodProfiler 0.x -> 1.x API break went unnoticed (#139).
    _assert_profile_interval(uq)
    d = get_uq_diagnostics(uq)
    @test haskey(d, :profile_method)
    @test d.profile_method == :LIN_EXTRAPOL
    @test all(isnothing, d.errors)
    @test all(==(:Identifiable), d.left_status)
    @test all(==(:Identifiable), d.right_status)

    # The 0.x-only CICO tolerances are ignored, and say so instead of pretending to act.
    @test_logs (:warn, r"profile_scan_tol") NoLimits._warn_removed_profile_kw(
        :profile_scan_tol, 1.0e-2
    )
    @test_logs (:warn, r"profile_loss_tol") NoLimits._warn_removed_profile_kw(
        :profile_loss_tol, 1.0e-2
    )
    @test_logs NoLimits._warn_removed_profile_kw(:profile_scan_tol, nothing)

    # Small-magnitude data: the profile works in standard-error units and matches the
    # closed-form half-width σ̂ sqrt(χ²/n) (σ is held at its estimate) (#462).
    ys = 1.0e-4 .* df.y
    dms = DataModel(_UQ_SE1_MODEL, DataFrame(ID = df.ID, t = df.t, y = ys); primary_id = :ID, time_col = :t)
    res_s = fit_model(dms, NoLimits.MLE())
    θs = get_params(res_s; scale = :untransformed)
    half = θs.σ * sqrt(quantile(Chisq(1), 0.95) / length(ys))
    ips = get_uq_intervals(compute_uq(res_s; method = :profile); scale = :transformed, as_component = false)
    @test isapprox(ips.lower[1], θs.a - half; atol = 1.0e-2 * half)
    @test isapprox(ips.upper[1], θs.a + half; atol = 1.0e-2 * half)

    # A scan cut by its window keeps :NonIdentifiable and says so (#462).
    uq_w = @test_logs (:warn, r"scan window") match_mode = :any compute_uq(
        res_s; method = :profile, profile_scan_width = 1.0e-3 * half
    )
    @test get_uq_diagnostics(uq_w).left_status == [:NonIdentifiable]
    @test get_uq_diagnostics(uq_w).right_status == [:NonIdentifiable]

    # Linear regression references: the profile of the intercept `a` with `b` (clipped to
    # its box) and σ profiled out rises by n/2 log(RSS(a)/RSS(â)).
    q2 = quantile(Chisq(1), 0.95) / 2
    function bisect(f, lo, hi)
        flo = f(lo)
        for _ in 1:200
            m = (lo + hi) / 2
            (f(m) > 0) == (flo > 0) ? (lo = m) : (hi = m)
        end
        return (lo + hi) / 2
    end
    function exact_a_ci(t, y, blo, bhi, ah, span)
        bstar(a) = clamp(sum(t .* (y .- a)) / sum(t .^ 2), blo, bhi)
        rss(a) = sum((y .- a .- bstar(a) .* t) .^ 2)
        lr(a) = length(y) / 2 * log(rss(a) / rss(ah))
        return (bisect(a -> lr(a) - q2, ah - span, ah), bisect(a -> lr(a) - q2, ah, ah + span))
    end

    # An uncentred covariate makes `a` and `b` almost collinear: the profile interval of
    # `a` is ~700 conditional standard errors wide, and the default window must reach it.
    n5 = 30
    df5 = DataFrame(ID = 1:n5, t = collect(range(1000.0, 1005.0; length = n5)))
    df5.y = 3.0 .+ 0.2 .* df5.t .+ 0.8 .* randn(Random.Xoshiro(11), n5)
    res5 = fit_model(DataModel(fx_nore_model(), df5; primary_id = :ID, time_col = :t), NoLimits.MLE())
    ah5 = (hcat(ones(n5), df5.t) \ df5.y)[1]
    lo5, hi5 = exact_a_ci(df5.t, df5.y, -Inf, Inf, ah5, 5000.0)
    i5 = get_uq_intervals(compute_uq(res5; method = :profile); as_component = false)
    hw5 = (hi5 - lo5) / 2
    @test abs(i5.lower[1] - lo5) < 0.01 * hw5
    @test abs(i5.upper[1] - hi5) < 0.01 * hw5

    # `b` pinned to a fit-time bound it leaves along one branch of the profile of `a`: the
    # endpoint must follow the re-optimized `b`, for the default and the fixed-step profiler.
    n10 = 40
    df10 = DataFrame(ID = 1:n10, t = collect(range(0.5, 4.0; length = n10)))
    df10.y = 1.0 .+ 2.0 .* df10.t .+ 0.5 .* randn(Random.Xoshiro(4), n10)
    dm10 = DataModel(fx_nore_model(), df10; primary_id = :ID, time_col = :t)
    bols = (hcat(ones(n10), df10.t) \ df10.y)[2]
    for (blo, bhi) in ((bols + 0.3, Inf), (-Inf, bols - 0.3))
        res10 = fit_model(dm10, NoLimits.MLE(; lb = (; a = -Inf, b = blo, σ = -Inf), ub = (; a = Inf, b = bhi, σ = Inf)))
        ah10 = sum(df10.y .- clamp(bols, blo, bhi) .* df10.t) / n10
        lo10, hi10 = exact_a_ci(df10.t, df10.y, blo, bhi, ah10, 10.0)
        hw10 = (hi10 - lo10) / 2
        for pm in (:LIN_EXTRAPOL, :FIXED_STEP)
            i10 = get_uq_intervals(compute_uq(res10; method = :profile, profile_method = pm); as_component = false)
            @test abs(i10.lower[1] - lo10) < 0.01 * hw10
            @test abs(i10.upper[1] - hi10) < 0.01 * hw10
        end
    end

    # ProbabilityVector: the natural-scale interval of each cell probability, including the
    # derived last one, is its binomial profile interval (not the stick endpoints pushed
    # through the inverse transform with the other sticks at the estimate).
    model_pv = @Model begin
        @fixedEffects begin
            p = ProbabilityVector([0.25, 0.25, 0.25, 0.25])
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Categorical(p)
        end
    end
    counts = [20, 40, 25, 15]
    npv = sum(counts)
    ys = vcat([fill(j, counts[j]) for j in 1:4]...)
    dm_pv = DataModel(model_pv, DataFrame(ID = 1:npv, t = zeros(npv), y = ys); primary_id = :ID, time_col = :t)
    uq_pv = compute_uq(fit_model(dm_pv, NoLimits.MLE()); method = :profile, profile_ftol_abs = 1.0e-10)
    names_pv = get_uq_parameter_names(uq_pv; scale = :natural)
    @test names_pv == [:p_1, :p_2, :p_3, :p_4]
    ipv = get_uq_intervals(uq_pv; scale = :natural, as_component = false)
    for j in 1:4
        k, ph = counts[j], counts[j] / npv
        lr(p) = k * log(ph / p) + (npv - k) * log((1 - ph) / (1 - p))
        lo, hi = bisect(p -> lr(p) - q2, 1.0e-12, ph), bisect(p -> lr(p) - q2, ph, 1 - 1.0e-12)
        @test abs(ipv.lower[j] - lo) < 0.01 * (hi - lo) / 2
        @test abs(ipv.upper[j] - hi) < 0.01 * (hi - lo) / 2
    end
end

@testset "Natural-scale UQ of structured RealLiePSDMatrix slots (#572)" begin
    # blocks = [1, 2, 2]: slot 1 is Ω[1, 1], slots 2-4 are the two eigenvalues and the
    # rotation of block 2. Every slot is exp(2x) (eigenvalue) or the identity (rotation) of its
    # own transformed coordinate, not recomputed from the matrix.
    model = @Model begin
        @fixedEffects begin
            Ω = RealLiePSDMatrix([0.5 0.0 0.0; 0.0 1.0 0.2; 0.0 0.2 0.6]; blocks = [1, 2, 2], calculate_se = true)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @formulas begin
            y ~ Normal(0.0, sqrt(Ω[1, 1] * z + Ω[2, 2] + 2 * Ω[2, 3] * t + Ω[3, 3] * t^2))
        end
    end
    fe = NoLimits.get_fixed(model)
    spec = NoLimits._spec_map(fe)[:Ω]
    @test NoLimits._natural_kinds_for_free(fe, [:Ω]) == [:lie_eigen, :lie_eigen, :lie_eigen, :identity]
    # Also outside the chart of the block eigendecomposition (eigenvalue coordinates
    # descending, rotation beyond the cut at π/4), where `eigen` would reorder or wrap.
    for x in ([-1.0, -0.2, 0.8, -0.9], [-1.0, 0.8, -0.2, -0.9], [-1.0, -0.2, 0.8, 1.7], [-1.0, 0.0, 0.0, π / 4 + 1.0e-6])
        θu = ComponentArray(Ω = NoLimits._liepsd_inverse_layout(x, spec.lie))
        nat = NoLimits._natural_coords_from_free(fe, θu, x, [:Ω])
        @test nat ≈ [exp.(2 .* x[1:3]); x[4]] rtol = 1.0e-14
    end
    # At the canonical chart the matrix-based slots agree (the estimate is reported there).
    xc = NoLimits._liepsd_forward_layout([0.5 0.0 0.0; 0.0 1.0 0.2; 0.0 0.2 0.6], spec.lie)
    @test NoLimits._natural_coords_from_free(fe, ComponentArray(Ω = NoLimits._liepsd_inverse_layout(xc, spec.lie)), xc, [:Ω]) ≈
        NoLimits._coords_for_param(NoLimits._liepsd_inverse_layout(xc, spec.lie), spec; natural = true) rtol = 1.0e-10

    function fit_lie(n, ω11, seed; ω22 = 1.5, ω23 = -0.4, ω33 = 0.9)
        tv = [(0.0, 0.5, 1.0, 2.0)[mod1(i, 4)] for i in 1:n]
        zv = [Float64(isodd(cld(i, 4))) for i in 1:n]
        yv = sqrt.(ω11 .* zv .+ ω22 .+ 2 .* ω23 .* tv .+ ω33 .* tv .^ 2) .* randn(Random.Xoshiro(seed), n)
        dm = DataModel(model, DataFrame(ID = 1:n, t = tv, z = zv, y = yv); primary_id = :ID, time_col = :t)
        return fit_model(dm, NoLimits.MLE())
    end

    # Wald: closed forms for every slot (interval exp(2(est ± z se)) or est ± z se, lognormal
    # or transformed variance), for every seed.
    zq = quantile(Normal(), 0.975)
    function check_wald(res, seed)
        uw = compute_uq(res; method = :wald, rng = Random.Xoshiro(seed))
        est = get_uq_estimates(uw; scale = :transformed, as_component = false)
        V = get_uq_vcov(uw; scale = :transformed)
        Vn = get_uq_vcov(uw; scale = :natural)
        iw = get_uq_intervals(uw; scale = :natural, as_component = false)
        for k in 1:4
            v = V[k, k]
            f = k <= 3 ? (x -> exp(2x)) : identity
            @test iw.lower[k] ≈ f(est[k] - zq * sqrt(v)) rtol = 1.0e-10
            @test iw.upper[k] ≈ f(est[k] + zq * sqrt(v)) rtol = 1.0e-10
            @test Vn[k, k] ≈ (k <= 3 ? expm1(4v) * exp(4 * est[k] + 4v) : v) rtol = 1.0e-10
        end
        # off-diagonal closed forms, rate 2: lognormal pairs and Stein with the rotation slot
        for i in 1:3, j in (i + 1):4
            c = j <= 3 ?
                exp(2 * est[i] + 2 * est[j] + 2 * (V[i, i] + V[j, j])) * expm1(4 * V[i, j]) :
                2 * V[i, 4] * exp(2 * est[i] + 2 * V[i, i])
            @test Vn[i, j] ≈ c rtol = 1.0e-8 atol = 1.0e-12
        end
        @test Vn ≈ Vn' rtol = 1.0e-12
        return uw
    end
    res_w = fit_lie(800, 2.0, 9)
    for seed in (1, 2)
        check_wald(res_w, seed)
    end
    # Equal variances and positive covariance put the rotation on the cut of the
    # eigendecomposition; its natural interval is still the transformed one.
    uw_cut = check_wald(fit_lie(2500, 2.0, 5; ω22 = 1.2, ω23 = 0.5, ω33 = 1.2), 1)
    icut = get_uq_intervals(uw_cut; scale = :natural, as_component = false)
    @test icut.lower[4] < icut.upper[4]

    # Profile with a weak Ω[1, 1] (true value 0.05), whose profile is open towards zero:
    # each natural endpoint is the image of the transformed one, also when the other side
    # of the slot is open.
    up = compute_uq(fit_lie(300, 0.05, 4); method = :profile, profile_ftol_abs = 1.0e-10)
    it = get_uq_intervals(up; scale = :transformed, as_component = false)
    ip = get_uq_intervals(up; scale = :natural, as_component = false)
    @test isnan(it.lower[1]) && isfinite(it.upper[1])
    @test all(isfinite, it.lower[2:4]) && all(isfinite, it.upper[2:4])
    for k in 1:4, (bt, bn) in ((it.lower, ip.lower), (it.upper, ip.upper))
        if isfinite(bt[k])
            @test bn[k] ≈ (k <= 3 ? exp(2 * bt[k]) : bt[k]) rtol = 1.0e-12
        else
            @test isnan(bn[k])
        end
    end
end

@testset "UQ profile for Laplace" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2, calculate_se = true)
            ω = RealNumber(0.6, scale = :log, calculate_se = false)
            σ = RealNumber(0.3, scale = :log, calculate_se = false)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.2, 0.25, 0.1, 0.15, 0.3, 0.35]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))

    uq = compute_uq(
        res;
        method = :profile,
        profile_method = :LIN_EXTRAPOL,
        profile_scan_width = 0.8,
        profile_max_iter = 80,
        rng = Random.Xoshiro(10)
    )
    @test get_uq_backend(uq) == :profile
    @test get_uq_source_method(uq) == :laplace
    @test get_uq_parameter_names(uq) == [:a]
    _assert_profile_interval(uq)
end

@testset "UQ mcmc_refit for MLE" begin
    res = fit_model(_UQ_NORE_P_DM, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))

    uq = compute_uq(
        res;
        method = :mcmc_refit,
        mcmc_turing_kwargs = (n_samples = 12, n_adapt = 2, progress = false),
        mcmc_draws = 9,
        rng = Random.Xoshiro(11)
    )
    @test get_uq_backend(uq) == :mcmc_refit
    @test get_uq_source_method(uq) == :mle
    @test get_uq_parameter_names(uq) == [:a, :σ]
    @test size(get_uq_draws(uq)) == (9, 2)
    d = get_uq_diagnostics(uq)
    @test d.requested_draws == 9
    @test d.used_draws == 9
    @test d.available_draws >= d.used_draws
    @test haskey(d, :sampled_fixed_names)
    @test :b ∉ d.sampled_fixed_names
end

@testset "UQ mcmc_refit keeps the fit's penalty (#486)" begin
    res = fit_model(_UQ_NORE_P_DM, NoLimits.MLE(); penalty = (a = 1.0e4,))
    kw = (
        method = :mcmc_refit, mcmc_draws = 30, rng = Random.Xoshiro(11),
        mcmc_turing_kwargs = (n_samples = 40, n_adapt = 10, progress = false),
    )
    d_pen = get_uq_draws(compute_uq(res; kw...))[:, 1]
    d_free = get_uq_draws(compute_uq(res; kw..., penalty = NamedTuple()))[:, 1]
    @test maximum(abs, d_pen) < 0.05
    @test maximum(abs, d_free) > 0.1
end

@testset "UQ mcmc_refit errors without priors on sampled fixed effects" begin
    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [0.2, 0.3]
    )
    dm = DataModel(_UQ_SE1_MODEL, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test_throws ErrorException compute_uq(
        res;
        method = :mcmc_refit,
        mcmc_turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false)
    )
end

@testset "UQ Wald sandwich for MLE" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2, calculate_se = true)
            σ = RealNumber(0.3, scale = :log, calculate_se = true)
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3, 4, 4],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.2, 0.25, 0.1, 0.15, 0.3, 0.35, 0.18, 0.22]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())

    uq = compute_uq(
        res; method = :wald, vcov = :sandwich, n_draws = 30, rng = Random.Xoshiro(12)
    )
    @test get_uq_backend(uq) == :wald
    @test get_uq_source_method(uq) == :mle
    @test size(get_uq_vcov(uq)) == (2, 2)
    @test get_uq_vcov(uq; scale = :transformed) ≈ _uq_exact_vcov(
        (q, y) -> -sum(logpdf.(Normal(q[1], exp(q[2])), y)), [df.y[df.ID .== i] for i in 1:4],
        collect(get_params(res; scale = :transformed)), :sandwich
    ) rtol = 1.0e-9   # scores by AD, not finite differences
    d = get_uq_diagnostics(uq)
    @test d.vcov == :sandwich
    let x = collect(get_params(res; scale = :transformed)), ys = [df.y[df.ID .== i] for i in 1:4]
        nll(q, y) = -sum(logpdf.(Normal(q[1], exp(q[2])), y))
        G = reduce(hcat, (ForwardDiff.gradient(q -> nll(q, y), x) for y in ys))
        H = [ForwardDiff.hessian(q -> nll(q, y), x) for y in ys]
        @test get_uq_vcov(compute_uq(res; vcov = :cr2, n_draws = 30); scale = :transformed) ≈
            NoLimits._wald_leverage_sandwich(G, H, :cr2)[1] rtol = 1.0e-9
    end
    # weight 0 removes an individual, also when its squared score overflows
    dfw = vcat(df, DataFrame(ID = 5, t = [0.0, 1.0], y = 1.0e150))
    dfw.w = [id == 5 ? 0.0 : 1.0 for id in dfw.ID]
    resw = fit_model(DataModel(model, dfw; primary_id = :ID, time_col = :t, weights = :w), NoLimits.MLE())
    @test get_uq_vcov(compute_uq(resw; method = :wald, n_draws = 30); scale = :transformed) ≈
        get_uq_vcov(uq; scale = :transformed) rtol = 1.0e-6
end

@testset "UQ Wald sandwich for Laplace" begin
    uq = compute_uq(
        _UQ_RE_RES_LAP;
        method = :wald, vcov = :sandwich, n_draws = 30, rng = Random.Xoshiro(13)
    )
    @test get_uq_backend(uq) == :wald
    @test get_uq_source_method(uq) == :laplace
    @test size(get_uq_vcov(uq)) == (2, 2)
    @test get_uq_vcov(uq; scale = :transformed) ≈ _uq_re_exact_vcov(:sandwich) rtol = 1.0e-8
    d = get_uq_diagnostics(uq)
    @test d.vcov == :sandwich
    @test d.hessian_backend == :ad_gradient
end

# #743: with known variance 1, the scores X_b'z with z = ±1 have variance H_b = X_b'X_b. The mean over
# all sign vectors is the exact expectation, and CR2 must return the true variance.
@testset "Leverage-corrected sandwich: exact expectation" begin
    rng = Random.Xoshiro(3)
    X = [randn(rng, 3, 2) for _ in 1:4]
    H = [x'x for x in X]
    A = sum(H)
    E = Dict(k => zeros(2, 2) for k in (:sandwich, :cr2, :cr3))
    c = [1.0e6, 1.0e-3]   # units of the parameters
    for z in Iterators.product(ntuple(_ -> (-1.0, 1.0), 12)...)
        s = reduce(hcat, [X[b]' * collect(z[(3b - 2):(3b)]) for b in 1:4])
        G = s - reduce(hcat, [H[b] * (A \ vec(sum(s; dims = 2))) for b in 1:4])
        E[:sandwich] .+= inv(A) * G * G' * inv(A) ./ 2^12
        for k in (:cr2, :cr3)
            E[k] .+= NoLimits._wald_leverage_sandwich(G, H, k)[1] ./ 2^12
        end
        z[1] > 0 && all(==(1.0), z[4:end]) || continue
        Gc, Hc = G ./ c, [h ./ (c .* c') for h in H]
        @test NoLimits._wald_leverage_sandwich(Gc, Hc, :cr2)[1] ≈ (c .* c') .* NoLimits._wald_leverage_sandwich(G, H, :cr2)[1]
    end
    @test E[:cr2] ≈ inv(A) rtol = 1.0e-10
    ratio(V) = round.(diag(V) ./ diag(inv(A)); digits = 3)
    @test ratio(E[:sandwich]) == [0.696, 0.662]
    @test ratio(E[:cr3]) == [1.098, 1.176]
    # a batch that alone identifies a parameter stays finite
    V, d = NoLimits._wald_leverage_sandwich([1.0 0.5; 0.0 0.3], [[2.0 0.0; 0.0 1.0], [0.0 0.0; 0.0 1.0]], :cr3)
    @test all(isfinite, V) && d == (; df = 1, max_leverage = 1.0)
end

@testset "vcov = :cr2 and :cr3" begin
    ys = ([0.2, 0.25], [0.1, 0.15], [0.3, 0.35])
    θ = get_params(_UQ_RE_RES_LAP; scale = :untransformed)
    x = [θ.a, log(θ.ω)]
    nll(q, y) = -logpdf(MvNormal(fill(q[1], 2), Symmetric(θ.σ^2 * I(2) + exp(2 * q[2]) * ones(2, 2))), y)
    G = reduce(hcat, (ForwardDiff.gradient(q -> nll(q, y), x) for y in ys))
    H = [ForwardDiff.hessian(q -> nll(q, y), x) for y in ys]
    res_ghq = NoLimits.build_fit_result(
        _UQ_RE_DM, NoLimits.GHQuadrature(), θ; kind = :ghquadrature, objective = NoLimits.get_objective(_UQ_RE_RES_LAP)
    )
    for v in (:cr2, :cr3), (r, rtol) in ((_UQ_RE_RES_LAP, 1.0e-8), (res_ghq, 1.0e-4))
        uq = compute_uq(r; method = :wald, vcov = v, n_draws = 30, rng = Random.Xoshiro(13))
        V = get_uq_vcov(uq; scale = :transformed)
        @test V ≈ NoLimits._wald_leverage_sandwich(G, H, v)[1] rtol = rtol
        d = get_uq_diagnostics(uq)
        @test d.vcov == v && d.df == 2
        ci = get_uq_intervals(uq; scale = :transformed)
        @test ci.upper .- ci.lower ≈ 2 * quantile(TDist(2), 0.975) .* sqrt.(diag(V)) rtol = 1.0e-8
        cin = get_uq_intervals(uq; scale = :natural)
        @test cin.lower ≈ [ci.lower[1], exp(ci.lower[2])]
    end
    # blocks without a closed form: quantiles of t draws, a covariance from Gaussian ones
    draws = randn(Random.Xoshiro(1), 20_000, 1)
    t = NoLimits._wald_t_draws(Random.Xoshiro(2), [0.0], draws, 4, copy)
    @test quantile(vec(t), 0.975) ≈ quantile(TDist(4), 0.975) rtol = 0.05
    # not derived: penalties, weights, priors, EM fits
    @test_throws ArgumentError compute_uq(_UQ_RE_RES_LAP; vcov = :cr2, penalty = (; a = 1.0))
    dfw = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [0.2, 0.3, 0.1, 0.2], w = [1.0, 1.0, 2.0, 2.0])
    resw = NoLimits.build_fit_result(
        DataModel(_UQ_RE_MODEL, dfw; primary_id = :ID, time_col = :t, weights = :w), NoLimits.Laplace(), θ;
        kind = :frequentist_re, objective = 0.0
    )
    @test_throws ArgumentError compute_uq(resw; vcov = :cr3)
    res_saem = NoLimits.build_fit_result(_UQ_RE_DM, NoLimits.SAEM(), θ; kind = :saem, objective = 0.0)
    @test_throws ArgumentError compute_uq(res_saem; vcov = :cr2)
    @test_throws r"at least two" NoLimits._wald_check_cr(:cr2, 1, nothing)
    @test_throws r"positive definite" NoLimits._wald_check_cr(:cr2, 5, (; min_eig_rel = -0.1))
    # more parameters than batches: usable one by one, unless the scores vanish
    md(B; kw...) = NoLimits._wald_meat_diag(B, Matrix(1.0I, 3, 3), 2; kw...)
    @test_logs (:warn, r"single parameters only") md(diagm([1.0, 1.0, 0.0]); leverage = true)
    @test_logs (:warn, r"degenerate") md(zeros(3, 3); leverage = true)
end

@testset "no exact Hessian: finite differences with the reason" begin
    A = [2.0 0.5; 0.5 1.0]
    hess(f) = NoLimits._hessian_from_objective(
        x -> x' * A * x / 2, [0.3, -0.2]; backend = :ad_gradient, fd_abs_step = 1.0e-4,
        fd_rel_step = 1.0e-3, fd_max_tries = 8, grad = x -> A * x, hess = f
    )
    @test hess(_ -> (A, "")) == (A, :ad_gradient)
    H, backend = @test_logs (:info, r"finite differences") hess(_ -> (nothing, "why"))
    @test H ≈ A && backend == :fd_gradient
end

@testset "UQ Wald for MCEM via Laplace approximation" begin
    res = fit_model(
        _UQ_RE_DM,
        NoLimits.MCEM(;
            maxiters = 2,
            sample_schedule = 2,
            turing_kwargs = (n_adapt = 2, progress = false),
            optim_kwargs = (maxiters = 2,)
        )
    )

    # the default uses the fit's Louis information (#441); re_approx selects the marginal
    @test get_uq_diagnostics(compute_uq(res; method = :wald, n_draws = 40)).approximation_method == :louis
    uq = compute_uq(res; method = :wald, re_approx = :focei, n_draws = 40, rng = Random.Xoshiro(21))
    @test get_uq_backend(uq) == :wald
    @test get_uq_source_method(uq) == :mcem
    @test get_uq_parameter_names(uq) == [:a, :ω]
    @test size(get_uq_vcov(uq)) == (2, 2)
    d = get_uq_diagnostics(uq)
    @test d.approximation_method == :focei
    @test_throws ErrorException compute_uq(res; method = :wald, re_approx = :invalid)
    @test_throws ArgumentError compute_uq(res; method = :wald, hessian_backend = :forwarddiff)
    for kw in ((; re_approx = :laplace), (; re_approx_method = NoLimits.Laplace()))
        @test get_uq_diagnostics(compute_uq(res; method = :wald, n_draws = 40, kw...)).approximation_method == :laplace
    end
    @test get_uq_diagnostics(compute_uq(res; method = :wald, n_draws = 40, re_approx_method = NoLimits.FOCEI())).approximation_method == :focei

    # FOCEI Wald Hessian vs second differences of the FOCEI marginal objective at the MCEM
    # estimate (modes re-solved per evaluation; h = 1e-3 as in the db*/dθ testset below)
    H_uq = inv(get_uq_vcov(uq; scale = :transformed))
    m = NoLimits.FOCEI()
    fe = NoLimits.get_fixed(get_model(_UQ_RE_DM))
    itr = NoLimits.get_inverse_transform(fe)
    θt = NoLimits.get_transform(fe)(NoLimits.get_params(res; scale = :untransformed))
    io = NoLimits._resolve_inner_options(m.inner, _UQ_RE_DM)
    _, bi, cc = NoLimits._build_re_batch_infos(_UQ_RE_DM, NamedTuple())
    llc = NoLimits.build_ll_cache(_UQ_RE_DM; force_saveat = true)
    obj(x) = NoLimits._laplace_objective_only(
        _UQ_RE_DM, bi, itr(ComponentArray(x, getaxes(θt))), cc, llc,
        NoLimits._init_laplace_eval_cache(length(bi), Float64);
        inner = io, hessian = m.hessian, cache_opts = NoLimits.LaplaceCacheOptions(0.0),
        multistart = NoLimits._resolve_multistart_options(m.multistart, io),
        rng = Xoshiro(0), serialization = NoLimits.EnsembleSerial(), hmode = NoLimits._FOCEIHess(true)
    )
    act = [findfirst(==(s), collect(propertynames(θt))) for s in (:a, :ω)]
    h, x0, n = 1.0e-3, collect(θt), length(θt)
    H_ref = [
        begin
                e_i = h * (1:n .== i); e_j = h * (1:n .== j)
                (obj(x0 + e_i + e_j) - obj(x0 + e_i - e_j) - obj(x0 - e_i + e_j) + obj(x0 - e_i - e_j)) / (4h^2)
            end for i in act, j in act
    ]
    @test H_uq ≈ H_ref rtol = 2.0e-4

    # Laplace curvature check of the Louis SEs (#584) on the coordinates with SEs (σ has none):
    # an information 1.6 times too large gives q = 1 / 1.6 in every direction
    A = Matrix(1.0I, n, n)
    A[act, act] .= 1.6 .* H_ref
    segs = cat((A .* (1 + 0.42 * (-1)^j) for j in 1:10)...; dims = 3)   # relative error 7 %
    lmap = NoLimits._LouisThetaMap(getaxes(θt), θt, getaxes(θt), collect(propertynames(θt)), itr)
    lou = NoLimits._louis_curvature(
        NoLimits._louis_note(A, A, collect(propertynames(θt)), 500, :ok; A_segments = segs), _UQ_RE_DM, lmap, Float64.(x0);
        constants_re = NamedTuple(), penalty = NamedTuple(), extra_objective = nothing,
        ode_args = (), ode_kwargs = NamedTuple(), serialization = NoLimits.EnsembleSerial()
    )
    @test lou.curvature.k == 1:2 && size(lou.curvature.D) == (2, 2)
    @test lou.curvature.q ≈ fill(1 / 1.6, 2) rtol = 0.02
    # ODE models: solver tolerances of at most 1e-8, other models keep their options
    @test NoLimits._louis_ode_kwargs(fx_ode_dm(), (; reltol = 1.0e-10)) == (; reltol = 1.0e-10, abstol = 1.0e-8)
    @test NoLimits._louis_ode_kwargs(_UQ_RE_DM, NamedTuple()) == NamedTuple()
end

@testset "Louis information for SAEM/MCEM (#441)" begin
    # y ~ Normal(a + η, σ), η ~ Normal(0, ω): the marginal is MvNormal(a, σ²I + ω²J), so the
    # exact observed information is the ForwardDiff Hessian of that closed form.
    model = fx_re_model()
    ser = NoLimits.EnsembleSerial()
    rng = Random.Xoshiro(11)
    n, m = 30, 3
    ids = repeat(1:n, inner = m)
    ηt = 0.8 .* randn(rng, n)
    df = DataFrame(ID = ids, t = repeat(0.0:(m - 1), n), y = [1.0 + ηt[i] + 0.5 * randn(rng) for i in ids])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    fe = NoLimits.get_fixed(model)
    Tf, Ti = NoLimits.get_transform(fe), NoLimits.get_inverse_transform(fe)
    θ = ComponentArray(a = 0.9, σ = 0.6, ω = 0.7)
    θt = Tf(θ)
    ys = [df.y[df.ID .== i] for i in 1:n]
    function negll(x)
        θu = Ti(ComponentArray(x, getaxes(θt)))
        Σ = Symmetric(θu.σ^2 * I(m) + θu.ω^2 * ones(m, m))
        return -sum(logpdf(MvNormal(fill(θu.a, m), Σ), y) for y in ys)
    end

    # Fixed θ, exact iid posterior draws (4000 per subject). The model is additive (y = a + η),
    # so a is differentiated in the shifted latent φ = η + a, which removes most MC error.
    @test NoLimits._louis_shift_pairs(dm, [:a, :σ, :ω]) == [(fe = :a, re = :η, k = 0, mode = :add)]
    _, bis, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    lmap = NoLimits._LouisThetaMap(getaxes(θt), θt, getaxes(θt), [:a, :σ, :ω], Ti)
    v = 1 / (m / θ.σ^2 + 1 / θ.ω^2)
    draws = [
        let y = ys[only(NoLimits.get_batch_individuals(b))]
                v * sum(y .- θ.a) / θ.σ^2 .+ sqrt(v) .* randn(rng, 1, 4000)
        end for b in bis
    ]
    x = collect(θt)
    st = NoLimits._louis_init(dm, bis, lmap, cc, x; ode_args = (), ode_kwargs = NamedTuple(), serialization = ser)
    NoLimits._louis_average!(st, dm, bis, x, bi -> eachcol(draws[bi]), _ -> nothing, ser)
    A, _ = NoLimits._louis_matrices(st.S, st.Δw, st.Δu, dm, bis)
    H = ForwardDiff.hessian(negll, x)
    @test maximum(abs.(A .- H) ./ sqrt.(diag(H) * diag(H)')) < 0.02
    # likelihood_weights (#627): the E-step draws are the same, and A is minus the Jacobian of
    # the closed-form weighted score Σ_i (v_i E[∂log p(y_i | η_i)] + E[∂log p(η_i)]) with
    # η_i ~ N(m_i, v) a posteriori. a stays in the shifted latent, with the prior of level i
    # weighted by v_i in its row. B is the sum of the outer products of the individual scores.
    vw = [isodd(i) ? 3.0 : 0.5 for i in 1:n]
    dfw = copy(df)
    dfw.v = vw[ids]
    dmw = DataModel(model, dfw; primary_id = :ID, time_col = :t, likelihood_weights = :v)
    # scores of the individuals in (a, log σ, log ω)
    function wscores(z)
        θu = Ti(ComponentArray(z, getaxes(θt)))
        pv = 1 / (m / θu.σ^2 + 1 / θu.ω^2)
        return map(1:n) do i
            mi = pv * sum(ys[i] .- θu.a) / θu.σ^2
            r = ys[i] .- θu.a .- mi
            [vw[i] * sum(r) / θu.σ^2, vw[i] * (-m + (sum(abs2, r) + m * pv) / θu.σ^2), -1 + (mi^2 + pv) / θu.ω^2]
        end
    end
    Aw_exact = -ForwardDiff.jacobian(z -> sum(wscores(z)), x)
    _, bisw, ccw = NoLimits.build_re_batch_infos(dmw, NamedTuple())
    draws_of = Dict(only(NoLimits.get_batch_individuals(b)) => draws[bi] for (bi, b) in enumerate(bis))
    drw(bi) = eachcol(draws_of[only(NoLimits.get_batch_individuals(bisw[bi]))])
    @test NoLimits._louis_shift_pairs(dmw, [:a, :σ, :ω]) == [(fe = :a, re = :η, k = 0, mode = :add)]
    stw = NoLimits._louis_init(dmw, bisw, lmap, ccw, x; ode_args = (), ode_kwargs = NamedTuple(), serialization = ser)
    NoLimits._louis_average!(stw, dmw, bisw, x, drw, _ -> nothing, ser)
    Aw, Bw = NoLimits._louis_matrices(stw.S, stw.Δw, stw.Δu, dmw, bisw)
    @test maximum(abs.(Aw .- Aw_exact) ./ sqrt.(diag(Aw_exact) * diag(Aw_exact)')) < 0.03
    @test Aw_exact[1, 1] ≈ sum(vw) / (θ.σ^2 / m + θ.ω^2)
    @test abs(Aw[1, 1] - H[1, 1]) > 0.5 * H[1, 1]    # not the unweighted information
    Bw_exact = sum(s * s' for s in wscores(x))
    @test maximum(abs.(Bw .- Bw_exact) ./ sqrt.(diag(Bw_exact) * diag(Bw_exact)')) < 0.03
    # a in other units (A -> D A D): the condition test does not depend on units (#584)
    D = Diagonal([1.0e7, 1.0, 1.0])
    st_u = merge(st, (; S = D * st.S * D, Δw = D * st.Δw, Δu = D * st.Δu))
    lou_u = NoLimits._louis_finish(st_u, dm, bis, [:a, :σ, :ω])
    @test lou_u.status == :ok
    @test lou_u.A ≈ D * A * D

    # Monte Carlo error of the SEs by batch means (#584): the segments leave A unchanged, and
    # the predicted sd of the SEs matches their spread over independent sets of draws.
    st10 = NoLimits._louis_init(dm, bis, lmap, cc, x; ode_args = (), ode_kwargs = NamedTuple(), serialization = ser, segments = 10)
    NoLimits._louis_average!(st10, dm, bis, x, bi -> eachcol(draws[bi]), _ -> nothing, ser)
    @test st10.S == st.S && st10.Δw == st.Δw
    @test size(st10.Aseg) == (3, 3, 10)
    rng_mc = Random.Xoshiro(5)
    se_rep, mc_rep = Vector{Float64}[], Vector{Float64}[]
    for _ in 1:40
        dr = [
            let y = ys[only(NoLimits.get_batch_individuals(b))]
                    v * sum(y .- θ.a) / θ.σ^2 .+ sqrt(v) .* randn(rng_mc, 1, 200)
            end for b in bis
        ]
        st10.n[] = 0   # overwrite instead of averaging
        NoLimits._louis_average!(st10, dm, bis, x, bi -> eachcol(dr[bi]), _ -> nothing, ser)
        lou10 = NoLimits._louis_finish(st10, dm, bis, [:a, :σ, :ω])
        push!(se_rep, sqrt.(diag(inv(lou10.A))))
        push!(mc_rep, lou10.se_mc)
        @test lou10.se_mc_rel ≈ lou10.se_mc ./ se_rep[end]
    end
    ratio = vec(std(reduce(hcat, se_rep); dims = 2)) ./ sqrt.(vec(mean(reduce(hcat, mc_rep) .^ 2; dims = 2)))
    @test all(0.6 .< ratio .< 1.6)

    # Fits with default settings: Louis SEs vs exact-marginal Wald SEs at the same estimate.
    se_exact(r) = sqrt.(diag(inv(ForwardDiff.hessian(negll, collect(Tf(get_params(r; scale = :untransformed)))))))
    se(u) = sqrt.(diag(get_uq_vcov(u; scale = :transformed)))
    fit(meth; rng = Random.Xoshiro(2), serialization = ser, kw...) = fit_model(dm, meth; rng = rng, serialization = serialization, kw...)
    for (on, off, deferred) in (
            (NoLimits.SAEM(; progress = false, louis = :posterior), NoLimits.SAEM(; progress = false, louis = false), NoLimits.SAEM(; progress = false)),
            (NoLimits.MCEM(; progress = false, louis = :posterior), NoLimits.MCEM(; progress = false, louis = false), NoLimits.MCEM(; progress = false)),
        )
        rng1, rng0, rngd = Random.Xoshiro(2), Random.Xoshiro(2), Random.Xoshiro(2)
        r1, r0 = fit(on; rng = rng1), fit(off; rng = rng0)
        # Louis consumes no RNG of the fit
        @test get_params(r1; scale = :untransformed) == get_params(r0; scale = :untransformed)
        @test NoLimits.get_eb_modes(NoLimits.get_result(r1)) == NoLimits.get_eb_modes(NoLimits.get_result(r0))
        @test rng1 == rng0
        u1 = compute_uq(r1; serialization = ser)
        # louis = :deferred (the default, #642), fitted with threads: compute_uq gives the
        # information and the Wald result of :posterior bitwise, and caches it
        @test (deferred isa NoLimits.SAEM ? deferred.saem : deferred).louis === :deferred
        r_d = fit(deferred; rng = rngd, serialization = NoLimits.EnsembleThreads())
        @test rngd == rng1
        @test get_params(r_d; scale = :untransformed) == get_params(r1; scale = :untransformed)
        @test NoLimits.get_notes(r_d).louis.status === :deferred
        u_d = compute_uq(r_d; serialization = ser)
        @test get_uq_vcov(u_d) == get_uq_vcov(u1)
        @test get_uq_draws(u_d) == get_uq_draws(u1)
        note_d = NoLimits.get_notes(r_d).louis_deferred.note
        @test isequal(note_d, NoLimits.get_notes(r1).louis)
        compute_uq(r_d; serialization = ser)
        @test NoLimits.get_notes(r_d).louis_deferred.note === note_d
        if on isa NoLimits.SAEM
            # converged is decided as with louis = false
            @test NoLimits.get_converged(r_d) == NoLimits.get_converged(r0)
            @test isequal(NoLimits.get_notes(r_d).score_check, NoLimits.get_notes(r0).score_check)
            # store_data_model = false: the fitted data via compute_uq(res; dm), other data fall back
            r_nd = fit(deferred; store_data_model = false)
            @test get_uq_vcov(compute_uq(r_nd; dm = dm, serialization = ser)) == get_uq_vcov(u1)
            dm2 = DataModel(model, transform(df, :y => (y -> y .+ 0.1) => :y); primary_id = :ID, time_col = :t)
            r_nd2 = fit(deferred; store_data_model = false)
            u_nd2 = @test_logs (:warn, r"differs from it; Wald UQ uses the FOCEI/Laplace marginal Hessian") match_mode = :any compute_uq(r_nd2; dm = dm2, serialization = ser)
            @test get_uq_diagnostics(u_nd2).approximation_method == :focei
            # a user sampler is used for the deferred draws as for :posterior
            kw = (; progress = false, sampler = NoLimits.AdaptiveNoLimitsMH(), mcmc_steps = 5, louis_draws = 50)
            r_s1, r_s2 = fit(NoLimits.SAEM(; kw..., louis = :posterior)), fit(NoLimits.SAEM(; kw...))
            compute_uq(r_s2; serialization = ser)
            @test isequal(NoLimits.get_notes(r_s2).louis_deferred.note, NoLimits.get_notes(r_s1).louis)
        end
        @test get_uq_diagnostics(u1).approximation_method == :louis
        lou1 = NoLimits.get_notes(r1).louis
        @test size(lou1.A_segments) == (3, 3, 10)
        @test all(isfinite, lou1.se_mc) && all(0 .< lou1.se_mc_rel .< 0.1)
        @test get_uq_diagnostics(u1).louis_se_mc_rel ≈ lou1.se_mc_rel
        @test all(isapprox.(se(u1), se_exact(r1); rtol = 0.2))
        us = compute_uq(r1; vcov = :sandwich, serialization = ser)
        @test get_uq_diagnostics(us).approximation_method == :louis
        @test all(isfinite, get_uq_vcov(us))
        @test get_uq_diagnostics(compute_uq(r0; serialization = ser)).approximation_method == :focei
    end

    # Penalty: the marginal information alone is indefinite at this estimate; the tests apply
    # to it plus the penalty Hessian, the matrix compute_uq inverts (#584).
    λ = 100.0
    r_pen = fit(NoLimits.MCEM(; progress = false, louis = :posterior); penalty = (; a = λ))
    x_pen = collect(Tf(get_params(r_pen; scale = :untransformed)))
    @test !isposdef(Symmetric(ForwardDiff.hessian(negll, x_pen)))
    u_pen = compute_uq(r_pen; serialization = ser)
    @test get_uq_diagnostics(u_pen).approximation_method == :louis
    H_pen = ForwardDiff.hessian(x -> negll(x) + λ * x[1]^2, x_pen)
    @test all(isapprox.(se(u_pen), sqrt.(diag(inv(H_pen))); rtol = 0.2))
    # A alone is indefinite: no error at fit time, compute_uq reports it for A + penalty Hessian
    @test NoLimits.get_notes(r_pen).louis.se_mc_rel === nothing
    @test all(isfinite, get_uq_diagnostics(u_pen).louis_se_mc_rel)
    # compute_uq tests the matrix again: without the penalty it is indefinite here
    u_nopen = @test_logs (:warn, r"Louis information unavailable") match_mode = :any compute_uq(r_pen; penalty = NamedTuple(), serialization = ser)
    @test get_uq_diagnostics(u_nopen).approximation_method == :focei
    # that marginal Hessian is indefinite as well: NaN, not a small standard error (#602)
    @test !isempty(get_uq_diagnostics(u_nopen).indefinite_parameters)
    @test isnan.(se(u_nopen)) == in.([:a, :σ, :ω], Ref(get_uq_diagnostics(u_nopen).indefinite_parameters))
    # a positive definite Louis matrix with a large Monte Carlo error at a point where the
    # marginal Hessian is indefinite (r_pen without its penalty): compute_uq keeps the Louis
    # information and warns instead of falling back (#584)
    A_fake = ForwardDiff.hessian(negll, x)
    segs = cat((A_fake .* (1 + 0.9 * (-1)^j) for j in 1:10)...; dims = 3)
    rp = NoLimits.get_result(r_pen)
    with_louis(lou) = NoLimits.FitResult(
        NoLimits.get_method(r_pen),
        NoLimits.MCEMResult(rp.solution, rp.objective, rp.iterations, rp.raw, merge(NoLimits.get_notes(r_pen), (; louis = lou)), rp.eb_modes),
        NoLimits.get_summary(r_pen), NoLimits.get_diagnostics(r_pen), NoLimits.get_data_model(r_pen),
        NoLimits.get_fit_args(r_pen), NoLimits.get_fit_kwargs(r_pen)
    )
    r_fake = with_louis(merge(NoLimits.get_notes(r_pen).louis, (; A = A_fake, A_segments = segs)))
    u_fake = @test_logs (:warn, r"marginal Hessian is not positive definite at the estimate, so Wald UQ keeps the Louis information") match_mode = :any compute_uq(r_fake; penalty = NamedTuple(), serialization = ser)
    @test get_uq_diagnostics(u_fake).approximation_method == :louis
    @test maximum(get_uq_diagnostics(u_fake).louis_se_mc_rel) > NoLimits._LOUIS_MC_RTOL
    @test se(u_fake) ≈ sqrt.(diag(inv(A_fake)))
    us_fake = compute_uq(r_fake; vcov = :sandwich, penalty = NamedTuple(), serialization = ser)
    @test get_uq_diagnostics(us_fake).approximation_method == :louis
    @test isempty(get_uq_diagnostics(us_fake).indefinite_parameters) && all(isfinite, se(us_fake))

    # SEs 21 % too small with an estimated error of 7 %: the Laplace curvature computed in the
    # fit rejects them; correct SEs with the same error estimate are kept (#584)
    P_pen = Diagonal([2λ, 0.0, 0.0])
    lou_pen = NoLimits.get_notes(r_pen).louis
    lmap_pen = NoLimits._LouisThetaMap(getaxes(θt), Tf(get_params(r_pen; scale = :untransformed)), getaxes(θt), [:a, :σ, :ω], Ti)
    for (f, meth) in ((1.6, :focei), (1.0, :louis))
        lou_c = NoLimits._louis_curvature(
            NoLimits._louis_note(
                f .* H_pen .- P_pen, lou_pen.B, lou_pen.coords, 500, :ok;
                A_segments = cat((f * (1 + 0.42 * (-1)^j) .* H_pen .- P_pen for j in 1:10)...; dims = 3)
            ), dm, lmap_pen, x_pen;
            constants_re = NamedTuple(), penalty = (; a = λ), extra_objective = nothing,
            ode_args = (), ode_kwargs = NamedTuple(), serialization = ser
        )
        @test lou_c.curvature.k == 1:3
        @test lou_c.curvature.q ≈ fill(1 / f, 3) rtol = 0.02
        r_c = with_louis(lou_c)
        u_c = if meth === :focei
            @test_logs (:warn, r"differ from the curvature of the Laplace marginal likelihood by more than 15 %.*uses the FOCEI/Laplace marginal Hessian instead") match_mode = :any compute_uq(r_c; serialization = ser)
        else
            compute_uq(r_c; serialization = ser)
        end
        @test get_uq_diagnostics(u_c).approximation_method == meth
        @test se(u_c) ≈ sqrt.(diag(inv(H_pen))) rtol = 1.0e-3
        meth === :focei || continue
        # not applied to another matrix than the checked one, nor to fits saved without it
        @test get_uq_diagnostics(compute_uq(r_c; penalty = (; a = 2λ), serialization = ser)).approximation_method == :louis
        r_old = with_louis(Base.structdiff(lou_c, (; curvature = nothing)))
        @test get_uq_diagnostics(compute_uq(r_old; serialization = ser)).approximation_method == :louis
    end

    # An estimate with ω far below its optimum (#602): the fit stored no Louis information and
    # the marginal Hessian is indefinite. ω and the correlated σ get NaN, a stays finite, for
    # both covariances, and every call warns.
    θ0 = ComponentArray(a = sum(df.y) / (n * m), σ = 0.5, ω = 0.1)
    @test eigmin(Symmetric(ForwardDiff.hessian(negll, collect(Tf(θ0))))) < -1
    r0 = NoLimits.FitResult(
        NoLimits.get_method(r_pen),
        NoLimits.MCEMResult(rp.solution, rp.objective, rp.iterations, rp.raw, merge(NoLimits.get_notes(r_pen), (; louis = NoLimits._louis_note(:indefinite))), rp.eb_modes),
        NoLimits.FitSummary(rp.objective, true, NoLimits.FitParameters(Tf(θ0), θ0), nothing),
        NoLimits.get_diagnostics(r_pen), NoLimits.get_data_model(r_pen),
        NoLimits.get_fit_args(r_pen), NoLimits.get_fit_kwargs(r_pen)
    )
    io = IOBuffer()
    us = Base.CoreLogging.with_logger(Base.CoreLogging.SimpleLogger(io)) do
        [compute_uq(r0; vcov = v, penalty = NamedTuple(), serialization = ser) for v in (:hessian, :hessian, :hessian, :hessian, :sandwich)]
    end
    @test count("no Wald standard error exists for σ, ω", String(take!(io))) == 5
    for u in us
        @test get_uq_diagnostics(u).indefinite_parameters == [:σ, :ω]
        for scale in (:natural, :transformed)
            iv = get_uq_intervals(u; scale = scale, as_component = false)
            @test isnan.(diag(get_uq_vcov(u; scale = scale))) == isnan.(iv.lower) == isnan.(iv.upper) == [false, true, true]
            @test vec(all(isnan, get_uq_draws(u; scale = scale); dims = 1)) == [false, true, true]
        end
        s = NoLimits.summarize(r0, u)
        @test any(contains("No Wald standard error for σ, ω"), s.notes)
        @test occursin("NaN", sprint(show, MIME("text/plain"), s))
    end
    @test se(us[1])[1] ≈ sqrt((θ0.σ^2 / m + θ0.ω^2) / n) rtol = 1.0e-4
    # The bound test uses the standard error of ω before it becomes NaN: the same point in other
    # units, 1e-9 below the bound log(ω) = 0 of the fit's box.
    θ10 = ComponentArray(a = 10 * θ0.a, σ = 10 * θ0.σ, ω = exp(-1.0e-9))
    kw_b = merge(NoLimits.get_fit_kwargs(r0), (; fit_bounds = (; lb = Tf(θ10) .- 1, ub = ComponentArray(a = Inf, σ = Inf, ω = 0.0))))
    r_b = NoLimits.FitResult(
        NoLimits.get_method(r0), NoLimits.get_result(r0),
        NoLimits.FitSummary(rp.objective, true, NoLimits.FitParameters(Tf(θ10), θ10), nothing),
        NoLimits.get_diagnostics(r0), DataModel(model, transform(df, :y => (y -> 10 .* y) => :y); primary_id = :ID, time_col = :t),
        NoLimits.get_fit_args(r0), kw_b
    )
    d_b = get_uq_diagnostics(compute_uq(r_b; penalty = NamedTuple(), serialization = ser))
    @test d_b.indefinite_parameters == [:σ, :ω]
    @test d_b.at_bound == [:ω]

    # louis = :online: a fit that never reaches the decreasing-step
    # phase stores no information, and compute_uq falls back with a warning.
    r_loop = fit(NoLimits.SAEM(; progress = false, louis = :online))
    r_short = fit(
        NoLimits.SAEM(; progress = false, louis = :online, maxiters = 5);
        theta_0_untransformed = get_params(r_loop; scale = :untransformed)
    )
    @test NoLimits.get_notes(r_short).louis.status == :too_few_iterations
    u_short = @test_logs (:warn, r"Louis information unavailable") match_mode = :any compute_uq(r_short; serialization = ser)
    @test get_uq_diagnostics(u_short).approximation_method == :focei
    @test se(u_short) ≈ se_exact(r_short) rtol = 1.0e-3
    @test NoLimits.get_notes(r_loop).louis.n >= NoLimits._LOUIS_MIN_ITERS
    @test NoLimits.get_notes(r_loop).louis.se_mc_rel === nothing   # :online is not segmented
    @test all(isapprox.(se(compute_uq(r_loop; serialization = ser)), se_exact(r_loop); rtol = 0.25))
    # weakly identified ω (2 observations per subject, small ω) and few draws: compute_uq
    # falls back to the marginal Hessian, with a warning naming the Monte Carlo error
    rng_w = Random.Xoshiro(11)
    ηw = 0.2 .* randn(rng_w, n)
    dfw = DataFrame(ID = repeat(1:n, inner = 2), t = repeat(0.0:1.0, n), y = [1.0 + ηw[i] + 0.5 * randn(rng_w) for i in repeat(1:n, inner = 2)])
    dm_w = DataModel(model, dfw; primary_id = :ID, time_col = :t)
    r_few = fit_model(dm_w, NoLimits.MCEM(; progress = false, louis = :posterior, louis_draws = 50); rng = Random.Xoshiro(2), serialization = ser)
    @test maximum(NoLimits.get_notes(r_few).louis.se_mc_rel) > NoLimits._LOUIS_MC_RTOL
    u_few = @test_logs (:warn, r"relative Monte Carlo error above 10 %.*uses the FOCEI/Laplace marginal Hessian instead") match_mode = :any compute_uq(r_few; serialization = ser)
    @test get_uq_diagnostics(u_few).approximation_method == :focei
    # no free parameter in the RE distribution (ω fixed): the RE part of the kernel is empty
    r_fixω = fit_model(
        dm, NoLimits.MCEM(; progress = false, louis = :posterior); constants = (; ω = 0.7),
        rng = Random.Xoshiro(2), serialization = ser
    )
    @test NoLimits.get_notes(r_fixω).louis.status == :ok
    @test get_uq_diagnostics(compute_uq(r_fixω; serialization = ser)).approximation_method == :louis
    @test_throws ArgumentError NoLimits.SAEM(; louis = true)
    # integer tolerances are accepted ("set both to 0 to disable early stopping")
    @test NoLimits.SAEM(; rtol_theta = 0, atol_theta = 0, rtol_Q = 0, atol_Q = 0).saem.rtol_theta === 0.0
    @test NoLimits.MCEM(; rtol_theta = 0, atol_theta = 0, rtol_Q = 0, atol_Q = 0).em.rtol_theta === 0.0
    @test_throws ArgumentError NoLimits.MCEM(; louis = :exact)
    @test_throws ArgumentError NoLimits.SAEM(; louis_draws = 0)
end

# ── :logit scale UQ helpers ──────────────────────────────────────────────────

@testset "_flat_transform_kinds_for_free — :logit uniform" begin
    fe = @fixedEffects begin
        p = RealNumber(0.3; scale = :logit, calculate_se = true)
    end
    kinds = NoLimits._flat_transform_kinds_for_free(fe, [:p])
    @test kinds == [:logit]
end

@testset "_flat_transform_kinds_for_free — :logit vector" begin
    fe = @fixedEffects begin
        v = RealVector(
            [0.2, 0.5, 0.8]; scale = [:logit, :logit, :logit], calculate_se = true
        )
    end
    kinds = NoLimits._flat_transform_kinds_for_free(fe, [:v])
    @test kinds == [:logit, :logit, :logit]
end

@testset "_flat_transform_kinds_for_free — :elementwise mixed" begin
    fe = @fixedEffects begin
        v = RealVector(
            [0.4, 2.0, -1.0]; scale = [:logit, :log, :identity], calculate_se = true
        )
    end
    kinds = NoLimits._flat_transform_kinds_for_free(fe, [:v])
    @test kinds == [:logit, :log, :identity]
end

@testset "_flat_transform_kinds_for_free — mixed params" begin
    fe = @fixedEffects begin
        p = RealNumber(0.3; scale = :logit, calculate_se = true)
        σ = RealNumber(1.0; scale = :log, calculate_se = true)
        a = RealNumber(0.5; scale = :identity, calculate_se = true)
    end
    kinds = NoLimits._flat_transform_kinds_for_free(fe, [:p, :σ, :a])
    @test kinds == [:logit, :log, :identity]
end

@testset "_flat_transform_kinds_for_free — :elementwise two params" begin
    fe = @fixedEffects begin
        v = RealVector(
            [0.3, 2.0, -1.0]; scale = [:logit, :log, :identity], calculate_se = true
        )
        σ = RealNumber(0.5; scale = :log, calculate_se = true)
    end
    kinds = NoLimits._flat_transform_kinds_for_free(fe, [:v, :σ])
    @test kinds == [:logit, :log, :identity, :log]
end

@testset "_wald_closed_form_kind — :logit on natural scale" begin
    # coord_transforms[j] == :logit → :logitnormal
    coord_transforms = [:logit]
    vcov_t = ones(1, 1)
    kind = NoLimits._wald_closed_form_kind(:wald, :natural, 1, vcov_t, coord_transforms)
    @test kind == :logitnormal
end

@testset "_wald_closed_form_kind — :log on natural scale" begin
    coord_transforms = [:log]
    vcov_t = ones(1, 1)
    kind = NoLimits._wald_closed_form_kind(:wald, :natural, 1, vcov_t, coord_transforms)
    @test kind == :lognormal
    @test NoLimits._wald_closed_form_kind(:wald, :natural, 1, vcov_t, [:lie_eigen]) == :lie_lognormal
    μ, v = 0.3, 0.04
    x, y = NoLimits._wald_density_xy(:lie_lognormal, μ, v)
    @test y ≈ pdf.(LogNormal(2μ, 2sqrt(v)), x) rtol = 1.0e-12
    @test isapprox(sum((y[2:end] .+ y[1:(end - 1)]) ./ 2 .* diff(x)), 1.0; atol = 0.01)
end

@testset "_wald_closed_form_kind — :identity on natural scale" begin
    coord_transforms = [:identity]
    vcov_t = ones(1, 1)
    kind = NoLimits._wald_closed_form_kind(:wald, :natural, 1, vcov_t, coord_transforms)
    @test kind == :normal
end

@testset "_wald_closed_form_kind — any on transformed scale" begin
    # On transformed scale, always :normal regardless of coord transform kind
    coord_transforms = [:logit]
    vcov_t = ones(1, 1)
    kind = NoLimits._wald_closed_form_kind(:wald, :transformed, 1, vcov_t, coord_transforms)
    @test kind == :normal
end

@testset "_wald_closed_form_kind — :cholesky on natural scale → :none" begin
    coord_transforms = [:cholesky]
    vcov_t = ones(1, 1)
    kind = NoLimits._wald_closed_form_kind(:wald, :natural, 1, vcov_t, coord_transforms)
    @test kind == :none
end

@testset "_wald_closed_form_kind — not wald backend → :none" begin
    coord_transforms = [:logit]
    vcov_t = ones(1, 1)
    kind = NoLimits._wald_closed_form_kind(:chain, :natural, 1, vcov_t, coord_transforms)
    @test kind == :none
end

# Note: _wald_density_xy takes v = variance (not sigma). σ = sqrt(v) inside.

@testset "_wald_density_xy — :logitnormal basic properties" begin
    # μ=0 (logit(0.5)=0), v=1.0 → σ=1: LogitNormal(0, 1)
    # Density should be on (0,1), symmetric around 0.5
    μ = 0.0
    v = 1.0  # variance → σ = 1.0
    result = NoLimits._wald_density_xy(:logitnormal, μ, v)
    @test result !== nothing
    x, y = result
    @test length(x) == length(y)
    # All x in (0, 1)
    @test all(0.0 .< x .< 1.0)
    # All density values non-negative
    @test all(y .>= 0.0)
    # Density integrates close to 1 (trapezoid rule check)
    area = sum((x[2:end] .- x[1:(end - 1)]) .* (y[2:end] .+ y[1:(end - 1)]) ./ 2)
    @test isapprox(area, 1.0; atol = 0.01)
end

@testset "_wald_density_xy — :logitnormal matches Distributions.LogitNormal" begin
    μ = 1.0
    σ = 0.5
    v = σ^2  # variance → pass v to _wald_density_xy
    result = NoLimits._wald_density_xy(:logitnormal, μ, v)
    @test result !== nothing
    x, y = result
    dist = LogitNormal(μ, σ)  # σ = sqrt(v)
    # Check density at a few interior points
    for (xi, yi) in zip(x[50:10:(end - 50)], y[50:10:(end - 50)])
        @test isapprox(yi, pdf(dist, xi); rtol = 1.0e-8)
    end
end

@testset "_wald_density_xy — :logitnormal zero variance returns nothing" begin
    result = NoLimits._wald_density_xy(:logitnormal, 0.0, 0.0)
    @test result === nothing
end

@testset "_wald_density_xy — :lognormal still works (regression)" begin
    result = NoLimits._wald_density_xy(:lognormal, 0.0, 1.0)  # v=1.0 → σ=1.0
    @test result !== nothing
    x, y = result
    @test all(x .> 0.0)
    @test all(y .>= 0.0)
end

@testset "_wald_density_xy — :normal still works (regression)" begin
    result = NoLimits._wald_density_xy(:normal, 0.0, 1.0)  # v=1.0 → σ=1.0
    @test result !== nothing
    x, y = result
    @test all(isfinite.(x))
    @test all(y .>= 0.0)
end

# #173: pinv's default rank tolerance mapped a near-zero singular value to 0, so a weakly
# identified direction was reported as near-zero variance - falsely precise. It must be large.
@testset "Wald bread keeps weakly identified directions large" begin
    H = [1.0 1.0; 1.0 1.0 + 1.0e-10]
    B = NoLimits._wald_pinv(H, [:a, :b])
    @test diag(B)[2] > 1.0e8
    @test isapprox(B, inv(H); rtol = 1.0e-3)

    # #306 finding 1: an EXACTLY zero singular value is the limit of the near-zero case,
    # not a perfectly determined direction - it must not come back with zero variance.
    B0 = @test_logs match_mode = :any (:warn, r"weakly identified") NoLimits._wald_pinv(
        diagm([10.0, 0.0, 5.0]), [:a, :b, :c]
    )
    @test diag(B0)[2] > 1.0e8
    @test isapprox(diag(B0)[1], 0.1)

    # #306 finding 2: the default (`inv`) branch must refuse a machine-singular Hessian
    # instead of returning a roundoff-signed covariance.
    @test_throws ErrorException NoLimits._wald_bread(
        [1.0 1.0; 1.0 1.0 + 1.0e-12], false, [:a, :b]
    )
    @test NoLimits._wald_bread(H, false, [:a, :b]) isa Matrix{Float64}

    # #306 finding 5: a zero Hessian is no information, not infinite precision.
    @test_throws ErrorException NoLimits._wald_bread(zeros(2, 2), true, [:a, :b])
    @test_throws ErrorException NoLimits._wald_bread(zeros(2, 2), false, [:a, :b])

    # #306 finding 2: a clipped eigenvalue of the matrix's own scale is not a rounding
    # repair, and the warning must say so instead of "shrunk toward zero".
    @test_logs (:warn, r"far beyond roundoff") NoLimits._project_psd_covariance(
        [-1.0 0.0; 0.0 1.0]
    )

    # ... on every call, not only the first three (#602)
    io = IOBuffer()
    Base.CoreLogging.with_logger(Base.CoreLogging.SimpleLogger(io)) do
        foreach(_ -> NoLimits._project_psd_covariance([-1.0 0.0; 0.0 1.0]), 1:5)
    end
    @test count("far beyond roundoff", String(take!(io))) == 5

    # The alternative the warning names must exist for the fit at hand: profile UQ is
    # restricted to MLE/MAP/Laplace/GHQuadrature, so an MCEM or SAEM fit is sent to
    # :mcmc_refit only.
    @test NoLimits._wald_fallback_methods(:laplace) == "method = :profile / :mcmc_refit"
    @test NoLimits._wald_fallback_methods(:ghquadrature) == "method = :profile / :mcmc_refit"
    @test NoLimits._wald_fallback_methods(:mcem) == "method = :mcmc_refit"
    @test NoLimits._wald_fallback_methods(:saem) == "method = :mcmc_refit"
    @test NoLimits._wald_fallback_methods(:focei) == "method = :mcmc_refit"
    # A weighted fit is never sent to :profile (#437).
    @test startswith(NoLimits._wald_fallback_methods(:laplace, true), "method = :mcmc_refit (batch")
    @test_logs (:warn, r"Prefer method = :mcmc_refit for those parameters\.") NoLimits._project_psd_covariance(
        [-1.0 0.0; 0.0 1.0]; fallbacks = NoLimits._wald_fallback_methods(:mcem)
    )
    @test_logs (:warn, r"Prefer method = :profile / :mcmc_refit") NoLimits._project_psd_covariance(
        [-1.0 0.0; 0.0 1.0]; fallbacks = NoLimits._wald_fallback_methods(:laplace)
    )
    Vp, dp = @test_logs (:warn, r"shrunk toward zero") NoLimits._project_psd_covariance(
        [1.0 0.0; 0.0 -1.0e-20]
    )
    @test dp.vcov_n_eigs_clipped == 1
    @test dp.vcov_min_eig_rel > -1.0e-8
    @test isapprox(Vp, [1.0 0.0; 0.0 0.0]; atol = 1.0e-18)

    # #608: none of this depends on the units of the parameters
    R = [1.0 0.6 -0.4; 0.6 1.0 0.3; -0.4 0.3 1.0]
    u, w = [1.0, 2.0, -1.0], [0.3, 1.0, 1.0]
    R2 = u * u' + w * w' - 1.0e-12 * I     # one eigenvalue of -1e-12
    for s in (ones(3), [1.0e8, 1.0, 1.0e-2], [1.0e-9, 1.0e9, 1.0])
        V = R .* (s .* s')
        Vs, ds = @test_logs NoLimits._project_psd_covariance(V)
        @test Vs == V && !ds.vcov_projected
        @test ds.vcov_min_eig_raw ≈ eigmin(Symmetric(R))
        D = NoLimits._sample_gaussian_draws(Xoshiro(1), zeros(3), V, 20000) ./ s'
        @test D' * D ./ 20000 ≈ R rtol = 0.05
        Vs, ds = @test_logs (:warn, r"shrunk toward zero") NoLimits._project_psd_covariance(R2 .* (s .* s'))
        @test ds.vcov_n_eigs_clipped == 1
        @test Vs ./ (s .* s') ≈ R2 rtol = 1.0e-11
        H = R .* (s .* s')
        @test_logs NoLimits._wald_meat_diag(H, H, 40)
        # the meat of the third coordinate is 2e-11 of its curvature
        c = [1.0, 1.0, sqrt(2.0e-11)]
        mc = @test_logs (:warn, r"degenerate") NoLimits._wald_meat_diag(H .* (c .* c'), H, 40)
        @test mc.meat_rank == 2
    end

    # #306 finding 7: a collapsed sandwich meat must say so and be visible in the diags.
    md = @test_logs (:warn, r"degenerate") NoLimits._wald_meat_diag(
        zeros(3, 3), Matrix(1.0I, 3, 3), 1
    )
    @test md.n_cluster == 1
    @test md.meat_rank == 0
    @test md.meat_degenerate
end

# #602: standard errors at a Hessian that is not positive definite.
@testset "Wald bread at an indefinite Hessian" begin
    names = [:a, :b, :c]
    none = falses(3)
    split(H, unit_free = none; pinv = false) = NoLimits._wald_bread_split(H, pinv, names, unit_free)
    # positive definite: the plain inverse, bit for bit
    Hp = [4.0 1.0 0.2; 1.0 3.0 0.1; 0.2 0.1 2.0]
    b, neg = split(Hp)
    @test neg === nothing && b == NoLimits._wald_bread(Hp, false, names)
    @test isempty(NoLimits._wald_affected(b, neg))

    # c has negative curvature; a and b load on that direction at rounding level only
    H = [4.0 1.0 1.0e-13; 1.0 3.0 -1.0e-13; 1.0e-13 -1.0e-13 -0.07]
    B = [3.0 0.5 0.1; 0.5 2.0 0.1; 0.1 0.1 1.0]
    for pinv in (false, true)
        b, neg = split(H; pinv = pinv)
        @test NoLimits._wald_affected(b, neg) == NoLimits._wald_affected(b, neg, B) == [3]
        @test b[1:2, 1:2] ≈ inv(H[1:2, 1:2])
    end
    # a strongly coupled parameter has no standard error either, in any units
    Hc = [4.0 0.0 1.0; 0.0 3.0 1.0e-6; 1.0 1.0e-6 -0.5]
    bc, negc = split(Hc)
    @test NoLimits._wald_affected(bc, negc) == NoLimits._wald_affected(bc, negc, B) == [1, 3]
    for s in ([1.0e6, 1.0, 1.0e-5], [1.0e-4, 1.0e5, 1.0])
        bs, negs = split(Hc .* (s .* s'))
        @test NoLimits._wald_affected(bs, negs) == NoLimits._wald_affected(bs, negs, B .* (s .* s')) == [1, 3]
        @test bs .* (s .* s') ≈ bc
    end
    # both loadings are large but the direction (1, 1) dominates the variances
    b2, neg2 = NoLimits._wald_bread_split([-1.0 -1.0 - 1.0e-4; -1.0 - 1.0e-4 -1.0], false, [:a, :b], falses(2))
    @test NoLimits._wald_affected(b2, neg2) == [1, 2]

    # Noise at a flat direction keeps a finite, large standard error: a collinear pair, and a
    # log-scale coordinate (RE sd near zero) with a curvature of -1e-9.
    Hn = [1.0 1.0 0.0; 1.0 1.0 - 1.0e-8 0.0; 0.0 0.0 2.0]
    bn, negn = @test_logs (:warn, r"weakly identified") split(Hn)
    @test negn === nothing
    @test all(diag(bn)[1:2] .> 1.0e7) && bn[3, 3] ≈ 0.5
    bl, negl = @test_logs (:warn, r"weakly identified") split([4.0 1.0 0.0; 1.0 3.0 0.0; 0.0 0.0 -1.0e-9], [false, false, true])
    @test negl === nothing
    # A direction without any curvature: an error, but not next to a saddle. The scores vanish
    # along it as well, and the sandwich keeps its large variance.
    Hs = [1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 2.0]
    @test_throws r"Parameter\(s\) [ab] are only weakly identified" split(Hs)
    @test_logs (:warn, r"weakly identified") split([1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 -2.0])
    bs, _ = @test_logs (:warn,) match_mode = :any split(Hs; pinv = true)
    Vs = NoLimits._wald_sandwich(bs, [1.0 0.0; 1.0 0.0; 0.0 sqrt(2.0)], Hs, none)
    @test all(diag(Vs)[1:2] .> 1.0e7) && Vs[3, 3] ≈ 0.5
    @test NoLimits._wald_sandwich(inv(Hp), cholesky(B).L, Hp, none) ≈ inv(Hp) * B * inv(Hp)
    # Where a little curvature is left, rounding errors of the scores must not grow into variances.
    v = normalize([0.0, 0.3, 0.7])
    for seed in 1:20
        G = (I - v * v') * randn(Xoshiro(seed), 3, 25)
        H = G * G' + 1.0e-9 * v * v'
        br, _ = Test.collect_test_logs(() -> split((H + H') / 2; pinv = true))[2]
        @test NoLimits._wald_sandwich(br, G, H, none) ≈ pinv(G * G'; rtol = 1.0e-8) rtol = 1.0e-3
    end
    # nor is a log-scale coordinate whose curvature is rounding noise determined by its scores
    for h in (1.0e-14, -1.0e-14)
        Hr, uf = [4.0 1.0 0.0; 1.0 3.0 0.0; 0.0 0.0 h], [false, false, true]
        br, _ = Test.collect_test_logs(() -> split(Hr, uf; pinv = true))[2]
        @test NoLimits._wald_sandwich(br, zeros(3, 3), Hr, uf)[3, 3] > 1.0e7
    end
    @test bl[3, 3] ≈ 1.0e9 && bl[1:2, 1:2] ≈ inv([4.0 1.0; 1.0 3.0])
end

@testset "Wald result with undefined coordinates of structured blocks" begin
    fe = @fixedEffects begin
        a = RealNumber(0.2; calculate_se = true)
        p = RealNumber(0.4; scale = :logit, calculate_se = true)
        Ω = RealPSDMatrix([1.0 0.0; 0.0 0.5]; scale = :cholesky, calculate_se = true)
        q = ProbabilityVector([0.3, 0.4, 0.3]; calculate_se = true)
    end
    free = NoLimits.get_names(fe)
    nm = NoLimits._flat_names_for_free(fe, free)
    @test nm == [:a, :p, :Ω_1_1, :Ω_2_1, :Ω_2_2, :q_1, :q_2]
    @test NoLimits._wald_unit_free(fe, free) == [false, true, true, false, true, true, true]
    θu = NoLimits.get_θ0_untransformed(fe)
    θt = NoLimits.get_transform(fe)(θu)
    itr = NoLimits.get_inverse_transform(fe)
    # the variance of the undefined coordinates is huge: their draws must not enter
    cov(affected) = Diagonal([j in affected ? 1.0e8 : 0.01 for j in 1:7])
    finalize(affected; n_draws = 2000) = NoLimits._finalize_wald_uqresult(
        fe, θt, θu, free, collect(1:7), nm, NoLimits._natural_kinds_for_free(fe, free),
        x -> itr(ComponentArray(collect(x), getaxes(θt))), Matrix(cov(affected)), :forwarddiff, :hessian,
        false, n_draws, 0.95, Xoshiro(1), :mle, NamedTuple(); method = NoLimits.MLE(),
        affected = affected, neg = (; min_eig_rel = -0.5)
    )
    ref = finalize(Int[])
    @test isempty(get_uq_diagnostics(ref).indefinite_parameters)
    # transformed coordinate => natural coordinates that depend on it
    for (aff, nat) in (
                [1] => [:a], [2] => [:p], [3] => [:Ω_1_1, :Ω_2_1], [4] => [:Ω_2_1, :Ω_2_2],
                [5] => [:Ω_2_2], [6] => [:q_1, :q_2, :q_3], [7] => [:q_2, :q_3],
                collect(1:7) => [nm; :q_3],
            ), n_draws in (1, 2000)
        n_draws == 1 && length(aff) == 1 && continue
        u = @test_logs (:warn, r"no Wald standard error exists") match_mode = :any finalize(aff; n_draws = n_draws)
        for (scale, bad) in (:transformed => nm[aff], :natural => nat)
            mask = in.(get_uq_parameter_names(u; scale = scale), Ref(bad))
            V = get_uq_vcov(u; scale = scale)
            iv = get_uq_intervals(u; scale = scale, as_component = false)
            D = get_uq_draws(u; scale = scale)
            @test isnan.(V) == (mask .| mask')
            @test isnan.(iv.lower) == isnan.(iv.upper) == mask
            @test isnan.(D) == repeat(mask', size(D, 1))
            # the other coordinates are those of the full result (natural scale: sampled)
            v, v_ref = diag(V)[.!mask], diag(get_uq_vcov(ref; scale = scale))[.!mask]
            n_draws == 2000 && @test all(isapprox.(v, v_ref; rtol = scale == :natural ? 0.2 : 1.0e-10))
            s = NoLimits.summarize(u; scale = scale)
            @test any(contains("No Wald standard error"), s.notes)
            @test occursin("NaN", sprint(show, MIME("text/plain"), s))
        end
        @test all(isfinite, get_uq_estimates(u; as_component = false))
    end
    # `a` at a limit of its scale is held, as after an SAEM or MCEM fit: q_3 is still 1 - q_1 - q_2
    act = collect(2:7)
    u = NoLimits._finalize_wald_uqresult(
        fe, θt, θu, free, act, nm[act], NoLimits._natural_kinds_for_free(fe, free)[act],
        x -> itr(ComponentArray([θt.a; x], getaxes(θt))), Matrix(0.01I, 6, 6), :forwarddiff, :hessian,
        false, 100, 0.95, Xoshiro(1), :saem, NamedTuple(); method = NoLimits.SAEM()
    )
    @test get_uq_parameter_names(u; scale = :natural) == [nm[act]; :q_3]
    @test last(get_uq_estimates(u; as_component = false)) ≈ 0.3
    D = get_uq_draws(u; scale = :natural)
    @test D[:, 7] ≈ 1 .- D[:, 5] .- D[:, 6]
end

# Issue #250 finding 7: non-finite Wald moments must not reach range/quantile/Makie.
@testset "_wald_density_xy rejects non-finite mean/variance" begin
    @test NoLimits._wald_density_xy(:normal, NaN, 1.0) === nothing
    @test NoLimits._wald_density_xy(:normal, 0.0, Inf) === nothing
    @test NoLimits._wald_density_xy(:lognormal, Inf, 1.0) === nothing
    @test NoLimits._wald_density_xy(:logitnormal, 0.0, NaN) === nothing
end

@testset "Wald Hessian of Laplace/FOCEI includes the implicit db*/dθ term" begin
    # The Laplace objective re-solves the modes b* in Float64, so AD through it at fixed b*
    # is not its gradient. The Wald Hessian must match a finite-difference Hessian of the
    # objective itself. Nonlinear in η with few observations per subject, so the log-det
    # term depends on b* noticeably.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            k = RealNumber(0.8; scale = :log)
            ω = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.2; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η) * exp(-k * t) + exp(2η) * t, σ)
        end
    end
    rng = Xoshiro(7)
    df = DataFrame(ID = repeat(string.(1:25), inner = 3), t = repeat([0.3, 1.0, 2.0], 25))
    ηs = 0.5 .+ 0.5 .* randn(rng, 25)
    df.y = [exp(ηs[parse(Int, id)]) * exp(-0.8 * t) + exp(2ηs[parse(Int, id)]) * t + 0.2 * randn(rng) for (id, t) in zip(df.ID, df.t)]
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    for (m, hmode) in (
            (NoLimits.Laplace(inner_grad_tol = 1.0e-10), NoLimits._ExactHess()),
            (NoLimits.FOCEI(inner_grad_tol = 1.0e-10), NoLimits._FOCEIHess(true)),
        )
        res = fit_model(dm, m; rng = Xoshiro(1))
        H_uq = inv(get_uq_vcov(compute_uq(res; method = :wald, rng = Xoshiro(2)); scale = :transformed))
        fe = NoLimits.get_fixed(get_model(dm))
        itr = NoLimits.get_inverse_transform(fe)
        θt = NoLimits.get_transform(fe)(NoLimits.get_params(res; scale = :untransformed))
        io = NoLimits._resolve_inner_options(m.inner, dm)
        _, bi, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
        llc = NoLimits.build_ll_cache(dm; force_saveat = true)
        obj(x) = NoLimits._laplace_objective_only(
            dm, bi, itr(ComponentArray(x, getaxes(θt))), cc, llc, NoLimits._init_laplace_eval_cache(length(bi), Float64);
            inner = io, hessian = m.hessian, cache_opts = NoLimits.LaplaceCacheOptions(0.0),
            multistart = NoLimits._resolve_multistart_options(m.multistart, io),
            rng = Xoshiro(0), serialization = NoLimits.EnsembleSerial(), hmode = hmode
        )
        # `obj` re-solves b* only to the inner tolerance (a first-order error here), which the
        # second difference divides by 4h²: at h = 1e-4 the reference moved by up to 2.1e-3
        # across inner multistart seeds (#371), at h = 1e-3 by at most 2.2e-5.
        h = 1.0e-3
        x0 = collect(θt)
        n = length(x0)
        H_ref = [
            begin
                    e_i = h * (1:n .== i); e_j = h * (1:n .== j)
                    (obj(x0 + e_i + e_j) - obj(x0 + e_i - e_j) - obj(x0 - e_i + e_j) + obj(x0 - e_i - e_j)) / (4h^2)
                end for i in 1:n, j in 1:n
        ]
        @test H_uq ≈ H_ref rtol = 2.0e-4
    end
end

# ── Logit(a, b) scale ────────────────────────────────────────────────────────

@testset "Logit(a, b) UQ helpers and Wald density" begin
    fe = @fixedEffects begin
        p = RealNumber(2.0; scale = Logit(0, 5), calculate_se = true)
        v = RealVector([0.3, 1.0]; scale = [:logit, Logit(0, 5)], calculate_se = true)
    end
    kinds = NoLimits._flat_transform_kinds_for_free(fe, [:p, :v])
    @test kinds == [Logit(0, 5), :logit, Logit(0, 5)]
    @test NoLimits._is_monotone_scalar_kind(Logit(0, 5))
    @test NoLimits._wald_closed_form_kind(:wald, :natural, 1, ones(1, 1), [Logit(0, 5)]) == Logit(0, 5)

    μ, σ = 0.4, 0.7
    x, y = NoLimits._wald_density_xy(Logit(0, 5), μ, σ^2)
    @test all(0.0 .< x .< 5.0)
    @test all(y .>= 0.0)
    area = sum((x[2:end] .- x[1:(end - 1)]) .* (y[2:end] .+ y[1:(end - 1)]) ./ 2)
    @test isapprox(area, 1.0; atol = 0.01)
    @test y[150] ≈ pdf(LogitNormal(μ, σ), x[150] / 5) / 5 rtol = 1.0e-10
    @test NoLimits._wald_density_xy(Logit(0, 5), 0.0, 0.0) === nothing
end

@testset "Logit(a, b) scale: MLE fit and Wald UQ on fx_nore_df" begin
    m_logit = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            b = RealNumber(0.1)
            σ = RealNumber(0.3, scale = :logit)
        end
        @formulas begin
            y ~ Normal(a + b * t, σ)
        end
    end
    m_logit01 = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            b = RealNumber(0.1)
            σ = RealNumber(0.3, scale = Logit(0, 1))
        end
        @formulas begin
            y ~ Normal(a + b * t, σ)
        end
    end
    m_logit05 = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            b = RealNumber(0.1)
            σ = RealNumber(0.3, scale = Logit(0, 5))
        end
        @formulas begin
            y ~ Normal(a + b * t, σ)
        end
    end
    fit(m) = fit_model(DataModel(m, fx_nore_df(); primary_id = :ID, time_col = :t), NoLimits.MLE())
    r1 = fit(m_logit)
    r2 = fit(m_logit01)
    r5 = fit(m_logit05)
    # the true σ̂ (≈ 0.06) lies well inside (0, 1)
    @test 0.0 < NoLimits.get_params(r1; scale = :untransformed).σ < 1.0
    @test NoLimits.get_params(r1; scale = :untransformed) == NoLimits.get_params(r2; scale = :untransformed)
    @test get_objective(r1) == get_objective(r2)
    @test NoLimits.get_params(r5; scale = :untransformed).σ ≈ NoLimits.get_params(r1; scale = :untransformed).σ rtol = 1.0e-4

    uq = compute_uq(r5; method = :wald, n_draws = 20, rng = Random.Xoshiro(3))
    j = findfirst(==(:σ), get_uq_parameter_names(uq))
    est_t = get_uq_estimates(uq; scale = :transformed, as_component = false)
    se_t = sqrt.(diag(get_uq_vcov(uq; scale = :transformed)))
    z = quantile(Normal(), 0.975)
    ints_n = get_uq_intervals(uq; scale = :natural, as_component = false)
    sig(x) = 1 / (1 + exp(-x))
    @test ints_n.lower[j] ≈ 5 * sig(est_t[j] - z * se_t[j]) rtol = 1.0e-10
    @test ints_n.upper[j] ≈ 5 * sig(est_t[j] + z * se_t[j]) rtol = 1.0e-10
    @test get_uq_estimates(uq; scale = :natural, as_component = false)[j] ≈ 5 * sig(est_t[j]) rtol = 1.0e-10
end
