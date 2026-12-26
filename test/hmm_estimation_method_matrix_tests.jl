using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using Random
using MCMCChains

function _re_hmm_scalar_discrete_dm()
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p1_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
            p2_r = RealNumber(0.1, prior = Normal(0.0, 1.0))
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            p1 = 0.8 / (1 + exp(-clamp(p1_r + η, -2.0, 2.0))) + 0.1
            p2 = 0.8 / (1 + exp(-clamp(p2_r, -2.0, 2.0))) + 0.1
            P = [
                0.85 0.15;
                0.25 0.75
            ]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4])
            )
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0, 1, 1, 0]
    )

    return DataModel(model, df; primary_id = :ID, time_col = :t)
end

function _re_hmm_mv_continuous_dm()
    model = @Model begin
        @fixedEffects begin
            λ12_r = RealNumber(0.0, prior = Normal(0.0, 0.5))
            λ21_r = RealNumber(-0.1, prior = Normal(0.0, 0.5))
            p11_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
            p12_r = RealNumber(0.2, prior = Normal(0.0, 1.0))
            p21_r = RealNumber(-0.2, prior = Normal(0.0, 1.0))
            p22_r = RealNumber(0.3, prior = Normal(0.0, 1.0))
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            λ12 = exp(clamp(λ12_r, -1.0, 1.0))
            λ21 = exp(clamp(λ21_r, -1.0, 1.0))
            p11 = 0.8 / (1 + exp(-clamp(p11_r + η, -2.0, 2.0))) + 0.1
            p12 = 0.8 / (1 + exp(-clamp(p12_r, -2.0, 2.0))) + 0.1
            p21 = 0.8 / (1 + exp(-clamp(p21_r, -2.0, 2.0))) + 0.1
            p22 = 0.8 / (1 + exp(-clamp(p22_r, -2.0, 2.0))) + 0.1
            Q = [
                -λ12 λ12;
                λ21 -λ21
            ]
            e1 = (Bernoulli(p11), Bernoulli(p12))
            e2 = (Bernoulli(p21), Bernoulli(p22))
            y ~ MVContinuousTimeDiscreteStatesHMM(Q, (e1, e2), Categorical([0.6, 0.4]), dt)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        dt = fill(1.0, 4),
        y = Any[[0, 1], [1, 1], [1, 0], [0, 0]]
    )

    return DataModel(model, df; primary_id = :ID, time_col = :t)
end

function _assert_hmm_method_smoke(dm, method_name::Symbol, method)
    res = fit_model(dm, method; rng = Random.Xoshiro(123), store_data_model = false)
    @test res isa FitResult
    if method_name === :MCMC
        @test NoLimits.get_chain(res) isa Chains
    else
    end
    return res
end

const _HMM_RE_SMOKE_METHODS = Dict(
    # One representative per solver family: VI and MCEM are each tested
    # thoroughly in their own dedicated files.
    :Laplace => () -> NoLimits.Laplace(;
        optim_kwargs = (maxiters = 2,), inner_kwargs = (maxiters = 2,),
        multistart_n = 2, multistart_k = 2
    ),
    :MCMC => () -> NoLimits.MCMC(;
        sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
    ),
    :SAEM => () -> NoLimits.SAEM(;
        louis_draws = 50,
        sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        mcmc_steps = 1, q_store_max = 2, maxiters = 2,
        progress = false, builtin_stats = :auto
    ),
    :HMMEM => () -> NoLimits.HMMEM(;
        saem = NoLimits.SAEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            mcmc_steps = 1, q_store_max = 2, maxiters = 2, progress = false
        ),
        mcem = NoLimits.MCEM(; maxiters = 2, progress = false)
    )
)

# Reduced 4×3 matrix → 5 cells. Per-HMM-type inference (forward filtering,
# Q-matrix propagation, MLE/MAP/MCMC/VI fits) is covered by hmm_discrete_time /
# hmm_continuous / hmm_mv_* tests; SAEM×HMM suffstats are covered by the
# _SAEM_HMM2/_SAEM_LTS testsets in estimation_saem_tests.jl; MCMC×RE×HMM by
# estimation_mcmc_re_tests.jl. The surviving cells exercise the two boundary
# combinations those files do not: scalar-discrete across all three solver
# families, and vector observations (mv-continuous) through the Laplace
# inner-opt and SAEM generic-suffstats paths.
const _HMM_RE_SMOKE_CELLS = [
    ("scalar discrete", _re_hmm_scalar_discrete_dm, (:Laplace, :MCMC, :SAEM, :HMMEM)),
    ("mv continuous", _re_hmm_mv_continuous_dm, (:Laplace, :SAEM, :HMMEM)),
]

for (model_name, dm_builder, methods) in _HMM_RE_SMOKE_CELLS
    @testset "HMM RE smoke: $(model_name)" begin
        dm = dm_builder()
        for method_name in methods
            @testset "$(method_name)" begin
                _assert_hmm_method_smoke(
                    dm, method_name, _HMM_RE_SMOKE_METHODS[method_name]()
                )
            end
        end
    end
end

@testset "HMMEM: SAEM phase, then MCEM from its estimate" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            P = DiscreteTransitionMatrix([0.9 0.1; 0.2 0.8])
            μ = RealVector([0.0, 2.0])
            σ = RealNumber(0.5, scale = :log)
            ω = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ DiscreteTimeDiscreteStatesHMM(collect(P), (Normal(μ[1] + η, σ), Normal(μ[2] + η, σ)), Categorical([0.5, 0.5]))
        end
    end
    df = DataFrame(ID = repeat(1:12, inner = 15), t = repeat(Float64.(1:15), 12), y = zeros(180))
    dm0 = DataModel(model, df; primary_id = :ID, time_col = :t)
    dm = DataModel(model, simulate_data(dm0; rng = Random.Xoshiro(1)); primary_id = :ID, time_col = :t)
    saem = NoLimits.SAEM(; maxiters = 60, progress = false)
    res_s = fit_model(dm, saem; rng = Random.Xoshiro(2))
    res = fit_model(dm, NoLimits.HMMEM(; saem = saem, mcem = NoLimits.MCEM(; maxiters = 30, progress = false)); rng = Random.Xoshiro(2))
    @test res isa FitResult
    @test_throws r"HMMEM supports only SAEM and MCEM; the prior-aware SAEMMAP" NoLimits.HMMEM(; saem = NoLimits.SAEMMAP())
    θ = NoLimits.get_params(res; scale = :untransformed)
    @test all(isfinite, θ)
    # same SAEM phase (same rng), so the MCEM phase must not lose marginal likelihood
    # beyond Monte Carlo noise
    @test NoLimits.get_loglikelihood_quadrature(res) >= NoLimits.get_loglikelihood_quadrature(res_s) - 1.0
    # constants hold in both phases
    res_c = fit_model(dm, NoLimits.HMMEM(; saem = NoLimits.SAEM(; maxiters = 10, progress = false), mcem = NoLimits.MCEM(; maxiters = 3, progress = false)); constants = (; σ = 0.5), rng = Random.Xoshiro(3))
    @test NoLimits.get_params(res_c; scale = :untransformed).σ == 0.5
    # the same as a chain of the two methods
    res_t = fit_model(dm, (NoLimits.SAEM(; maxiters = 10, progress = false), NoLimits.MCEM(; maxiters = 3, progress = false)); constants = (; σ = 0.5), rng = Random.Xoshiro(3))
    @test NoLimits.get_params(res_t; scale = :untransformed) == NoLimits.get_params(res_c; scale = :untransformed)

    plain = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.0)
            ω = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, 1.0)
        end
    end
    dmp = DataModel(plain, DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, -0.3, 0.0]); primary_id = :ID, time_col = :t)
    @test_throws ErrorException fit_model(dmp, NoLimits.HMMEM())
end
