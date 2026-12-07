using Test
using NoLimits
using OptimizationNLopt
using LikelihoodProfiler
using DataFrames
using Distributions
using Lux
using LinearAlgebra
using Random
import JLD2
import Turing   # MCMC/VI need the Turing extension loaded (#36)

_uq_edge_mvprior(n::Int) = MvNormal(zeros(n), Matrix{Float64}(I, n, n))

function _uq_edge_fixed_blocks_model(; priors::Bool)
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 4))
    if priors
        ζ0 = NNParameters(chain; function_name = :NN1, calculate_se = false)
        Γ0 = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
        sp0 = SplineParameters(
            knots; function_name = :SP1, degree = 2, calculate_se = false
        )
        return @Model begin
            @fixedEffects begin
                β = RealVector([0.1, 0.2], prior = _uq_edge_mvprior(2), calculate_se = true)
                a = RealNumber(0.05, prior = Normal(0.0, 1.0), calculate_se = true)
                σ = RealNumber(
                    0.3, scale = :log, prior = LogNormal(0.0, 0.5), calculate_se = true
                )
                ζ = NNParameters(
                    chain; function_name = :NN1, calculate_se = false,
                    prior = _uq_edge_mvprior(length(ζ0.value))
                )
                Γ = SoftTreeParameters(
                    2, 2; function_name = :ST1, calculate_se = false,
                    prior = _uq_edge_mvprior(length(Γ0.value))
                )
                sp = SplineParameters(
                    knots; function_name = :SP1, degree = 2, calculate_se = false,
                    prior = _uq_edge_mvprior(length(sp0.value))
                )
            end
            @covariates begin
                t = Covariate()
                z = Covariate()
                x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
            end
            @formulas begin
                μ = a + β[1] * t + β[2] * z + NN1([x.Age, x.BMI], ζ)[1] +
                    ST1([x.Age, x.BMI], Γ)[1] + SP1(x.Age / 100, sp)
                y ~ Normal(μ, σ)
            end
        end
    end
    return @Model begin
        @fixedEffects begin
            β = RealVector([0.1, 0.2], calculate_se = true)
            a = RealNumber(0.05, calculate_se = true)
            σ = RealNumber(0.3, scale = :log, calculate_se = true)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false
            )
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
        end
        @formulas begin
            μ = a + β[1] * t + β[2] * z + NN1([x.Age, x.BMI], ζ)[1] +
                ST1([x.Age, x.BMI], Γ)[1] + SP1(x.Age / 100, sp)
            y ~ Normal(μ, σ)
        end
    end
end

function _uq_edge_re_blocks_flow_model()
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 4))
    return @Model begin
        @fixedEffects begin
            β = RealVector([0.1, 0.2], calculate_se = true)
            a = RealNumber(0.05, calculate_se = true)
            σ = RealNumber(0.3, scale = :log, calculate_se = true)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false
            )
            ψ = NPFParameter(1, 2, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
        end
        @randomEffects begin
            η_mv = RandomEffect(MvNormal(zeros(2), LinearAlgebra.I); column = :ID)
            η_flow = RandomEffect(NormalizingPlanarFlow(ψ); column = :SITE)
        end
        @formulas begin
            μ = a + β[1] * t + β[2] * z + η_mv[1] + 0.2 * η_mv[2] + η_flow[1] +
                NN1([x.Age, x.BMI], ζ)[1] + ST1([x.Age, x.BMI], Γ)[1] + SP1(x.Age / 100, sp)
            y ~ Normal(μ, σ)
        end
    end
end

function _uq_edge_re_flow_map_model()
    ψ0 = NPFParameter(1, 2, seed = 1, calculate_se = false)
    return @Model begin
        @fixedEffects begin
            β = RealVector([0.1, 0.2], prior = _uq_edge_mvprior(2), calculate_se = true)
            a = RealNumber(0.05, prior = Normal(0.0, 1.0), calculate_se = true)
            σ = RealNumber(
                0.3, scale = :log, prior = LogNormal(0.0, 0.5), calculate_se = true
            )
            ψ = NPFParameter(
                1, 2, seed = 1, calculate_se = false,
                prior = _uq_edge_mvprior(length(ψ0.value))
            )
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @randomEffects begin
            η_mv = RandomEffect(MvNormal(zeros(2), LinearAlgebra.I); column = :ID)
            η_flow = RandomEffect(NormalizingPlanarFlow(ψ); column = :SITE)
        end
        @formulas begin
            μ = a + η_mv[1] + 0.2 * η_mv[2] + η_flow[1]
            y ~ Normal(μ, σ)
        end
    end
end

# ── module-level fixtures (built once, reused across testsets) ─────────────
const _UQE_FIXED_DF = DataFrame(
    ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], z = [
        0.2, 0.1, 0.15, 0.2, 0.05, 0.1,
    ],
    Age = [30.0, 30.0, 35.0, 35.0, 32.0, 32.0], BMI = [20.0, 20.0, 22.0, 22.0, 21.0, 21.0],
    y = [1.0, 1.1, 0.9, 1.0, 1.05, 1.08]
)

const _UQE_RE_DF = DataFrame(
    ID = [1, 1, 2, 2, 3, 3], SITE = [:A, :A, :B, :B, :A, :A], t = [
        0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
    ],
    z = [0.2, 0.1, 0.15, 0.2, 0.05, 0.1], Age = [30.0, 30.0, 35.0, 35.0, 32.0, 32.0],
    BMI = [20.0, 20.0, 22.0, 22.0, 21.0, 21.0], y = [1.0, 1.1, 0.9, 1.0, 1.05, 1.08]
)

# Shared DataModels — each expensive model built ONCE
const _UQE_FIXED_DM_P = DataModel(
    _uq_edge_fixed_blocks_model(priors = true),
    _UQE_FIXED_DF; primary_id = :ID, time_col = :t
)
const _UQE_RE_BLOCKS_DM = DataModel(
    _uq_edge_re_blocks_flow_model(), _UQE_RE_DF; primary_id = :ID, time_col = :t
)
const _UQE_RE_FLOW_MAP_DM = DataModel(
    _uq_edge_re_flow_map_model(), _UQE_RE_DF; primary_id = :ID, time_col = :t
)

# Pre-compute θ0 and constants (fast once dm exists)
const _UQE_FIXED_θ0 = get_θ0_untransformed(_UQE_FIXED_DM_P.model.fixed.fixed)
const _UQE_FIXED_CONSTANTS = (
    ζ = _UQE_FIXED_θ0.ζ, Γ = _UQE_FIXED_θ0.Γ, sp = _UQE_FIXED_θ0.sp,
)
const _UQE_BLOCKS_θ0 = get_θ0_untransformed(_UQE_RE_BLOCKS_DM.model.fixed.fixed)
const _UQE_BLOCKS_CONSTANTS = (
    ζ = _UQE_BLOCKS_θ0.ζ, Γ = _UQE_BLOCKS_θ0.Γ,
    sp = _UQE_BLOCKS_θ0.sp, ψ = _UQE_BLOCKS_θ0.ψ,
)
const _UQE_FLOW_MAP_θ0 = get_θ0_untransformed(_UQE_RE_FLOW_MAP_DM.model.fixed.fixed)
const _UQE_FLOW_MAP_CONSTANTS = (ψ = _UQE_FLOW_MAP_θ0.ψ,)

# ══════════════════════════════════════════════════════════════════════════════

@testset "UQ edge: scale-invariant Wald inversion, FD step and profile width (F10, F11)" begin
    # A roundoff-negative null eigenvalue must give a large positive variance (pinv via eigen).
    Q = [1.0 1.0; 1.0 -1.0] ./ sqrt(2.0)
    H = Q * Diagonal([2.0, -1.0e-17]) * Q'
    H = 0.5 .* (H .+ H')
    B = @test_logs match_mode = :any (:warn, r"weakly identified") NoLimits._wald_pinv(H, [:a, :b])
    @test all(diag(B) .> 1.0e8)
    @test minimum(eigvals(Symmetric(B))) > 0

    # A pure unit spread is inverted, not rejected as singular.
    d = [1.0e7, 1.0e-1]
    Hd = (d .* d') .* [1.0 0.5; 0.5 1.0]
    @test isapprox(NoLimits._wald_bread(Hd, false, [:a, :b]), inv(Hd); rtol = 1.0e-8)

    # The FD step shrinks to the coordinate's curvature scale: f = c s^2 (exp(x/s) - x/s).
    s, c = 1.0e-5, 1.0e12
    gfun = x -> [s * c * (exp(x[1] / s) - 1)]
    Hfd = NoLimits._hessian_fd_from_grad(gfun, [0.0]; abs_step = 1.0e-4, rel_step = 1.0e-3, max_tries = 8)
    @test isapprox(Hfd[1, 1], c; rtol = 1.0e-4)

    # The FD gradient step shrinks to the curvature scale too (#461).
    fg = x -> (x[1] / 1.0e-6)^2 + sin(x[1] / 1.0e-6)
    gex = 2 * 1.0e-4 / 1.0e-12 + cos(100.0) / 1.0e-6
    @test isapprox(NoLimits._gradient_fd_from_obj(fg, [1.0e-4])[1], gex; rtol = 1.0e-5)

    # Profile coordinate scale (conditional SE; default width is ten of them, F11).
    fq = x -> 100.0 + 0.5 * ((x[1] - 962.0) / 28.0)^2
    @test isapprox(NoLimits._profile_coord_scale(fq, [962.0], 1, 100.0), 28.0; rtol = 1.0e-6)
    @test NoLimits._profile_coord_scale(x -> 0.0, [1.0], 1, 0.0) === nothing
    # A small-magnitude, steep coordinate: the probe shrinks to its scale (#462).
    se = 3.5e-6
    fs = x -> 0.5 * expm1((x[1] - 1.9e-4) / se)^2
    @test isapprox(NoLimits._profile_coord_scale(fs, [1.9e-4], 1, 0.0), se; rtol = 1.0e-2)

    # A log-scale coordinate with transformed SE above 10 is at its support boundary:
    # natural moments become NaN instead of a draw covariance (#461).
    Vn = [1.0 0.1; 0.1 1.0e292]
    out = @test_logs (:warn, r"boundary of their support") NoLimits._wald_support_boundary!(
        Vn, [0.2, 2.7e4], [:identity, :log], [:β, :ω]
    )
    @test out == [:ω]
    @test isnan(Vn[2, 2]) && isnan(Vn[1, 2])
    @test Vn[1, 1] == 1.0
    @test isempty(NoLimits._wald_support_boundary!(ones(1, 1), [20.0], [:identity], [:a]))
end

@testset "UQ edge: MLE/MAP/profile/mcmc_refit with vector FE + NN/SoftTree/Spline" begin
    res_mle = fit_model(_UQE_FIXED_DM_P, NoLimits.MLE(); constants = _UQE_FIXED_CONSTANTS)
    uq_mle = compute_uq(res_mle; method = :wald, n_draws = 8, rng = Random.Xoshiro(201))
    @test get_uq_source_method(uq_mle) == :mle
    @test get_uq_parameter_names(uq_mle) == [:β_1, :β_2, :a, :σ]
    V_mle = get_uq_vcov(uq_mle; scale = :transformed)
    # linear regression with an offset: σ² inv(X'X), and 1 / (2n) for log σ
    X = [_UQE_FIXED_DF.t _UQE_FIXED_DF.z ones(6)]
    σ2 = get_params(res_mle; scale = :untransformed).σ^2
    @test V_mle ≈ cat(σ2 * inv(X'X), 1 / 12; dims = (1, 2)) rtol = 1.0e-3

    # t in other units, so that β_1 and its standard error are 1e8 times as large (#608)
    s = 1.0e8
    df_s = copy(_UQE_FIXED_DF)
    df_s.t ./= s
    dm_s = DataModel(NoLimits.get_model(_UQE_FIXED_DM_P), df_s; primary_id = :ID, time_col = :t)
    θs = copy(get_params(res_mle; scale = :untransformed))
    θs.β[1] *= s
    res_s = fit_model(dm_s, NoLimits.MLE(); constants = _UQE_FIXED_CONSTANTS, theta_0_untransformed = θs)
    V_s = get_uq_vcov(compute_uq(res_s; method = :wald, n_draws = 8); scale = :transformed)
    D = [s, 1.0, 1.0, 1.0]
    @test V_s ./ (D .* D') ≈ V_mle rtol = 1.0e-4

    # Unknown option symbols error; options the resolved backend ignores warn (#486).
    @test_throws ErrorException compute_uq(res_mle; method = :profile, vcov = :foo)
    @test_throws ErrorException compute_uq(res_mle; re_approx = :foo)
    @test_throws ErrorException compute_uq(res_mle; method = :profile, hessian_backend = :foo)
    uq_profile = @test_logs (:warn, r"vcov = :hessian is ignored") match_mode = :any compute_uq(
        res_mle;
        method = :profile,
        vcov = :hessian,
        profile_method = :LIN_EXTRAPOL,
        profile_scan_width = 0.8,
        profile_max_iter = 200,
        rng = Random.Xoshiro(202)
    )
    @test get_uq_source_method(uq_profile) == :mle
    @test get_uq_parameter_names(uq_profile) == [:β_1, :β_2, :a, :σ]
    # A backend that cannot run at all records an error per coordinate and NaN bounds (#139).
    @test all(isnothing, get_uq_diagnostics(uq_profile).errors)

    uq_refit = compute_uq(
        res_mle;
        method = :mcmc_refit,
        mcmc_turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false),
        mcmc_draws = 5,
        rng = Random.Xoshiro(203)
    )
    @test get_uq_backend(uq_refit) == :mcmc_refit
    @test get_uq_parameter_names(uq_refit) == [:β_1, :β_2, :a, :σ]

    # A fit without a stored DataModel takes one through `dm` (#473).
    res_nd = fit_model(
        _UQE_FIXED_DM_P, NoLimits.MLE();
        constants = _UQE_FIXED_CONSTANTS, store_data_model = false
    )
    @test NoLimits.get_data_model(res_nd) === nothing
    uq_nd = compute_uq(res_nd; dm = _UQE_FIXED_DM_P, n_draws = 8, rng = Random.Xoshiro(201))
    @test get_uq_vcov(uq_nd; scale = :transformed) ≈ V_mle

    # A loaded MLE fit keeps its MLE objective in identifiability_report (#491).
    path = tempname() * ".jld2"
    save_fit(path, res_mle)
    rep_loaded = identifiability_report(load_fit(path; dm = _UQE_FIXED_DM_P))
    rm(path)
    @test rep_loaded.method == :mle
    @test rep_loaded.hessian ≈ identifiability_report(res_mle).hessian

    res_map = fit_model(
        _UQE_FIXED_DM_P, NoLimits.MAP(; optim_kwargs = (maxiters = 2,));
        constants = _UQE_FIXED_CONSTANTS
    )
    uq_map = compute_uq(res_map; method = :wald, n_draws = 8, rng = Random.Xoshiro(204))
    @test get_uq_source_method(uq_map) == :map
    @test get_uq_parameter_names(uq_map) == [:β_1, :β_2, :a, :σ]
end

@testset "UQ edge: MCMC chain with multivariate + planar-flow REs and vector FE" begin
    res = fit_model(
        _UQE_RE_FLOW_MAP_DM,
        NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
        constants = _UQE_FLOW_MAP_CONSTANTS
    )
    uq = compute_uq(res; method = :chain, mcmc_draws = 5, rng = Random.Xoshiro(205))
    @test get_uq_source_method(uq) == :mcmc
    @test get_uq_parameter_names(uq) == [:β_1, :β_2, :a, :σ]
end

# Also the start of the short MCEM/SAEM fits below, whose Wald Hessian is then positive definite.
const _UQE_BLOCKS_RES_LAP = fit_model(
    _UQE_RE_BLOCKS_DM, NoLimits.Laplace(; multistart_n = 1, multistart_k = 1);
    constants = _UQE_BLOCKS_CONSTANTS
)
const _UQE_BLOCKS_START = get_params(_UQE_BLOCKS_RES_LAP; scale = :untransformed)

@testset "UQ edge: Laplace with multivariate + planar-flow REs, vector FE, NN/SoftTree/Spline" begin
    # Single-start EBE solve: assertions here are structural; the multistart>1
    # path is covered by "Laplace multistart options" in estimation_laplace_tests.jl.
    uq_laplace = compute_uq(
        _UQE_BLOCKS_RES_LAP;
        method = :wald,
        pseudo_inverse = true,
        n_draws = 8,
        fd_abs_step = 1.0e-4, fd_rel_step = 1.0e-4, fd_max_tries = 50,
        rng = Random.Xoshiro(206)
    )
    @test get_uq_source_method(uq_laplace) == :laplace
    @test get_uq_parameter_names(uq_laplace) == [:β_1, :β_2, :a, :σ]
    @test all(isfinite, get_uq_vcov(uq_laplace))
end

@testset "UQ edge: MCEM/SAEM with multivariate + planar-flow REs, vector FE, NN/SoftTree/Spline" begin
    res_mcem = fit_model(
        _UQE_RE_BLOCKS_DM,
        NoLimits.MCEM(;
            maxiters = 2,
            sample_schedule = 100,
            turing_kwargs = (n_adapt = 20, progress = false),
            optim_kwargs = (maxiters = 2,)
        );
        constants = _UQE_BLOCKS_CONSTANTS, theta_0_untransformed = _UQE_BLOCKS_START,
        rng = Random.Xoshiro(1)
    )
    uq_mcem = compute_uq(
        res_mcem;
        method = :wald, re_approx = :laplace, pseudo_inverse = true,
        n_draws = 8, rng = Random.Xoshiro(210)
    )
    @test get_uq_source_method(uq_mcem) == :mcem
    @test get_uq_parameter_names(uq_mcem) == [:β_1, :β_2, :a, :σ]
    @test get_uq_diagnostics(uq_mcem).approximation_method == :laplace
    @test all(isfinite, get_uq_vcov(uq_mcem))

    res_saem = fit_model(
        _UQE_RE_BLOCKS_DM,
        NoLimits.SAEM(;
            maxiters = 2,
            mcmc_steps = 1,
            turing_kwargs = (n_adapt = 2, progress = false),
            optim_kwargs = (maxiters = 2,)
        );
        constants = _UQE_BLOCKS_CONSTANTS, theta_0_untransformed = _UQE_BLOCKS_START,
        rng = Random.Xoshiro(1)
    )
    uq_saem = compute_uq(
        res_saem;
        method = :wald, re_approx = :laplace, pseudo_inverse = true,
        n_draws = 8, rng = Random.Xoshiro(211)
    )
    @test get_uq_source_method(uq_saem) == :saem
    @test get_uq_parameter_names(uq_saem) == [:β_1, :β_2, :a, :σ]
    @test get_uq_diagnostics(uq_saem).approximation_method == :laplace
    @test all(isfinite, get_uq_vcov(uq_saem))
end
