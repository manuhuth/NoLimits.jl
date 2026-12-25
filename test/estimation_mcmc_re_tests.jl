using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using MCMCChains
using LinearAlgebra
using Random
using Lux
using SciMLBase
using ComponentArrays
using ForwardDiff

# One scalar-RE prior-bearing model shared by the option/sampler testsets below
# (they assert smoke properties of fit options, not model structure). The
# multivariate and planar-flow testsets use the shared fx_mvnp_*/fx_npf_*
# fixtures from fixtures.jl.
const _MRE_MODEL = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        a = RealNumber(0.2, prior = Normal(0.0, 1.0))
        σ = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
    end

    @randomEffects begin
        η = RandomEffect(Normal(0.0, 1.0); column = :ID)
    end

    @formulas begin
        y ~ Normal(a + η, σ)
    end
end

const _MRE_DM2 = DataModel(
    _MRE_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    );
    primary_id = :ID, time_col = :t
)

const _MRE_DM3 = DataModel(
    _MRE_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B, :C, :C],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.0]
    );
    primary_id = :ID, time_col = :t
)

const _MRE_DM4 = DataModel(
    _MRE_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B, :C, :C, :D, :D],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.0, -0.05, 0.1]
    );
    primary_id = :ID, time_col = :t
)

@testset "MCMC RE multivariate (NUTS)" begin
    res = fx_mvnp_mcmc()
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE multiple groups (NUTS)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.4, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @formulas begin
            y ~ Normal(a + η_id + η_site, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3, 4, 4],
        SITE = [:A, :A, :A, :A, :B, :B, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.0, -0.05, 0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE constants_re (NUTS)" begin
    res = fit_model(
        _MRE_DM3,
        NoLimits.MCMC(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        );
        constants_re = (; η = (; A = 0.0))
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
    # posterior-mean random effects; no likelihood accessor for a posterior (#473)
    re = NoLimits.get_random_effects(res)
    @test nrow(re.η) == 3
    @test all(isfinite, re.η[!, end])
    @test_throws r"sampling-based fits" NoLimits.get_loglikelihood(res)
    # All fixed effects constant plus a pinned level: Float64 and Dual η entries mix.
    res2 = fit_model(
        _MRE_DM3,
        NoLimits.MCMC(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        );
        constants = (a = 0.2, σ = 0.5), constants_re = (; η = (; A = 0.0))
    )
    @test all(isfinite, NoLimits.get_random_effects(res2).η[!, end])
    # #480: a pinned level is conditioned on, so the Turing model adds no prior density for
    # it, only the support check (as `_const_re_prior_logf` does for the other estimators)
    m = NoLimits.get_model(_MRE_DM3)
    _TuringExt = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    θ = get_θ0_untransformed(NoLimits.get_fixed(m))
    info = (; η = (vals = Any[2.0], reps = [1]))
    lp = _TuringExt._mcmc_const_re_prior(
        _MRE_DM3, θ, info, NoLimits.get_model_funs(m), NoLimits.get_helper_funs(m)
    )
    @test lp == 0.0
end

# MCMC fits carry no EB modes: fit_cv scores test rows at the RE prior mean (pinned
# constants_re levels at their value) instead of failing on an empty η.
@testset "MCMC RE fit_cv scores at the prior mean" begin
    m = NoLimits.MCMC(;
        sampler = NUTS(5, 0.3),
        turing_kwargs = (n_samples = 5, n_adapt = 2, progress = false)
    )
    for kind in (:id, :observation)
        cv = cross_validate(_MRE_DM4, 2; kind = kind, rng = Random.Xoshiro(1))
        res = fit_cv(cv, m; store_results = true, constants_re = (; η = (; A = 0.3)))
        os = get_obs_scores(res)
        @test nrow(os) == 8
        for r in eachrow(os)
            θ = NoLimits.get_params(res.fold_results[r.fold].fit_result; scale = :untransformed)
            μ = θ.a + (r.individual == :A ? 0.3 : 0.0)
            @test r.loglikelihood ≈ logpdf(Normal(μ, θ.σ), r.obs) atol = 1.0e-8
        end
    end
end

@testset "MCMC RE-only sampling with fixed constants" begin
    res = fit_model(
        _MRE_DM2,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        );
        constants = (a = 0.2, σ = 0.5)
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC constants_re validates scalar shape early" begin
    dm = _MRE_DM2
    err = try
        fit_model(
            dm,
            NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
            constants_re = (; η = (; A = [0.0]))
        )
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("scalar number", sprint(showerror, err))
end

@testset "MCMC constants_re validates multivariate length early" begin
    dm = fx_mvnp_dm()
    err = try
        fit_model(
            dm,
            NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
            constants_re = (; η = (; A = [0.0]))
        )
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("must have length 2", sprint(showerror, err))
end

@testset "MCMC constants_re accepts valid multivariate constants" begin
    res = fit_model(
        fx_mvnp_dm(),
        NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
        constants_re = (; η = (; A = [0.0, 0.0]))
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE MH sampler" begin
    res = fit_model(
        _MRE_DM2,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE non-normal distribution (Laplace)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @randomEffects begin
            η = RandomEffect(Distributions.Laplace(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE NormalizingPlanarFlow" begin
    res_nuts = fx_npf_mcmc()
    res_mh = fit_model(
        fx_npf_dm(),
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res_nuts isa FitResult
    @test NoLimits.get_chain(res_nuts) isa MCMCChains.Chains
    @test res_mh isa FitResult
    @test NoLimits.get_chain(res_mh) isa MCMCChains.Chains
    # A 1-d flow is sampled as a vector, so the chain names it `η_flow_vals[i][1]`.
    @test all(isfinite, NoLimits.get_random_effects(res_nuts).η_flow[!, end])
    @test NoLimits.build_plot_cache(res_nuts) isa NoLimits.PlotCache
end

@testset "MCMC RE with NN/SoftTree/Spline" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 4))
    ps, _ = Lux.setup(Random.default_rng(), chain)
    st0 = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
    sp0 = SplineParameters(knots; function_name = :SP1, degree = 2, calculate_se = false)

    model = @Model begin
        @helpers begin
            softplus(u) = log1p(exp(u))
        end

        @fixedEffects begin
            a = RealNumber(0.2, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.4, scale = :log, prior = LogNormal(0.0, 0.5))
            ζ = NNParameters(
                chain; function_name = :NN1, calculate_se = false,
                prior = filldist(Normal(0.0, 1.0), Lux.parameterlength(ps))
            )
            Γ = SoftTreeParameters(
                2, 2; function_name = :ST1, calculate_se = false,
                prior = filldist(Normal(0.0, 1.0), length(st0.value))
            )
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false,
                prior = filldist(Normal(0.0, 1.0), length(sp0.value))
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
            z = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            μ = softplus(
                exp(a) + NN1([x.Age, x.BMI], ζ)[1] +
                    ST1([x.Age, x.BMI], Γ)[1] + SP1(x.BMI / 50, sp) + z + η
            )
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        Age = [30.0, 30.0, 35.0, 35.0],
        BMI = [22.0, 22.0, 25.0, 25.0],
        z = [0.1, 0.2, 0.15, 0.3],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.05, 1.02, 1.08]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains

    # more derivatives per individual than fit into one ForwardDiff pass
    ext = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    θ0, cache = NoLimits.get_θ0_untransformed(model.fixed.fixed), build_ll_cache(dm)
    p = length(θ0)
    at(x) = (ComponentArray(x[1:p], getaxes(θ0)), [ComponentArray(η = v) for v in x[(p + 1):end]])
    lik = ext._MCMCLikelihood(cache, collect(1:p))
    x = vcat(collect(θ0), 0.1, -0.2)
    @test p > 16
    @test ForwardDiff.gradient(x -> ext._mcmc_loglikelihood(lik, dm, at(x)..., EnsembleSerial()), x) ≈
        ForwardDiff.gradient(x -> NoLimits.loglikelihood(dm, at(x)...; cache), x) rtol = 1.0e-10
end

@testset "MCMC RE with ODE model" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1, prior = Normal(0.0, 1.0))
            k = RealNumber(0.2, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @initialDE begin
            x1 = exp(a + η)
        end

        @DifferentialEquation begin
            D(x1) ~ -exp(k) * x1
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 0.8, 1.05, 0.85]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE with threaded likelihood" begin
    res = fit_model(
        _MRE_DM4,
        NoLimits.MCMC(;
            sampler = NUTS(5, 0.3),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        );
        serialization = EnsembleThreads()
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE with HMM" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p1_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
            p2_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            p1 = 0.8 / (1 + exp(-(p1_r + η))) + 0.1
            p2 = 0.8 / (1 + exp(-p2_r)) + 0.1
            P = [
                0.9 0.1;
                0.2 0.8
            ]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4])
            )
        end
    end

    df = DataFrame(
        ID = [:A, :A, :A, :B, :B, :B],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        y = [0, 1, 1, 1, 0, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE with continuous-time HMM" begin
    model = @Model begin
        @fixedEffects begin
            λ12_r = RealNumber(0.1, scale = :log, prior = LogNormal(0.01, 0.03))
            λ21_r = RealNumber(0.1, scale = :log, prior = LogNormal(0.01, 0.03))
            p1_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
            p2_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            p1 = 0.8 / (1 + exp(-(p1_r + η))) + 0.1
            p2 = 0.8 / (1 + exp(-p2_r)) + 0.1
            Q = [
                -λ12 λ12;
                λ21 -λ21
            ]
            y ~ ContinuousTimeDiscreteStatesHMM(
                Q,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4]),
                dt
            )
        end
    end

    df = DataFrame(
        ID = [:A, :A, :A, :B, :B, :B],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        dt = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        y = [0, 1, 1, 1, 0, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC RE non-HMM Bernoulli outcome" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1, prior = Normal(0.0, 1.0))
            b = RealNumber(0.2, prior = Normal(0.0, 1.0))
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 0.8); column = :ID)
        end

        @formulas begin
            p = logistic(a + b * z + η)
            y ~ Bernoulli(p)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        z = [0.0, 0.4, -0.2, 0.1, 0.3, 0.8],
        y = [0, 1, 0, 0, 1, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

# Turing sibling of the frequentist RE-prior guard (#96): a proposal whose RE distribution
# constructor throws must be rejected, not kill the sampler (#108).
@testset "MCMC RE prior that throws is rejected" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(1.0, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @randomEffects begin
            # sqrt(a) throws as soon as the sampler proposes a negative `a`
            η = RandomEffect(Normal(0.0, sqrt(a)); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    dm = DataModel(
        model,
        DataFrame(
            ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0],
            y = [0.1, 0.2, 0.0, -0.1]
        );
        primary_id = :ID, time_col = :t
    )

    m = NoLimits.get_model(dm)
    _TuringExt = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    builder = NoLimits.create_random_effect_distribution(NoLimits.get_random(m))
    θ = get_θ0_untransformed(NoLimits.get_fixed(m))
    cc = NoLimits.get_const_cov(NoLimits.get_individuals(dm)[1])
    mf = NoLimits.get_model_funs(m)
    hp = NoLimits.get_helper_funs(m)
    @test builder !== nothing
    @test _TuringExt._mcmc_re_dist(builder, θ, cc, mf, hp, :η) isa Normal
    θ_bad = deepcopy(θ)
    θ_bad.a = -1.0
    @test _TuringExt._mcmc_re_dist(builder, θ_bad, cc, mf, hp, :η) === nothing

    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 20, n_adapt = 5, progress = false)
        );
        rng = MersenneTwister(1), theta_0_untransformed = θ
    )
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains

    # #154: same contract for a matrix-variate FIXED-effect prior — a proposal at the
    # PD boundary must score -Inf instead of throwing a factorization error.
    W = Wishart(4.0, [0.25 0.0; 0.0 0.25])
    pw = NoLimits._turing_prior(W, :Ω)
    @test logpdf(pw, [0.3 0.0; 0.0 0.3]) ≈ logpdf(W, [0.3 0.0; 0.0 0.3])
    @test logpdf(pw, [1.0 2.0; 2.0 1.0]) == -Inf
end

@testset "MCMC gradient from per-individual gradients" begin
    dm = fx_re_prior_dm()
    ext = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    θ0 = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    n, p = length(NoLimits.get_individuals(dm)), length(θ0)
    cache = build_ll_cache(dm)
    split(x) = (ComponentArray(x[1:p], getaxes(θ0)), [ComponentArray(η = x[p + i]) for i in 1:n])
    lik = ext._MCMCLikelihood(cache, collect(1:p))
    f(x) = ext._mcmc_loglikelihood(lik, dm, split(x)..., _SER)
    x = vcat(collect(θ0), 0.1 .* (1:n))
    for x in (x, x .+ 0.05)       # several passes over one point, then a new point
        g = ForwardDiff.gradient(f, x, ForwardDiff.GradientConfig(f, x, ForwardDiff.Chunk{4}()))
        @test g ≈ ForwardDiff.gradient(x -> NoLimits.loglikelihood(dm, split(x)...; cache), x) rtol = 1.0e-10
        @test f(x) ≈ NoLimits.loglikelihood(dm, split(x)...; cache)
    end
    # with every fixed effect constant only the random effects carry dual numbers
    res = fit_model(
        dm, MCMC(; turing_kwargs = (n_samples = 5, n_adapt = 5, progress = false));
        constants = (; a = 0.2, σ = 0.3, ω = 0.4), rng = Xoshiro(1)
    )
    @test all(isfinite, Array(NoLimits.get_chain(res)))
    # Turing leaves the samples of a vector effect in a `Vector{Vector}` then
    d = ForwardDiff.Dual(1.0, 1.0)
    @test ext._mcmc_eltype(Vector[[d], [d]]) === ext._mcmc_eltype([[d]]) === typeof(d)

    # a covariance matrix in the outcome, whose symmetric entries carry their own partials, and a
    # constant `b`, which is not differentiated
    model = @Model begin
        @fixedEffects begin
            b = RealNumber(0.3)
            Σ = RealPSDMatrix([0.5 0.1; 0.1 0.4]; prior = InverseWishart(5.0, [1.0 0.0; 0.0 1.0]))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            y ~ MvNormal([b + η, b - η], Σ)
        end
    end
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [[0.5, 0.1], [0.7, -0.2], [0.1, 0.4], [0.0, 0.6]])
    dmΣ = DataModel(model, df; primary_id = :ID, time_col = :t)
    fe = dmΣ.model.fixed.fixed
    θΣ, cacheΣ = NoLimits.get_θ0_untransformed(fe), build_ll_cache(dmΣ)
    likΣ = ext._MCMCLikelihood(cacheΣ, NoLimits._flat_positions(θΣ, [:Σ]))
    at(x) = (
        NoLimits._symmetrize_psd_params(ComponentArray([0.3; x[1:4]], getaxes(θΣ)), fe),
        [ComponentArray(η = x[5]), ComponentArray(η = x[6])],
    )
    x = [0.5, 0.1, 0.1, 0.4, 0.2, -0.1]
    @test ForwardDiff.gradient(x -> ext._mcmc_loglikelihood(likΣ, dmΣ, at(x)..., _SER), x) ≈
        ForwardDiff.gradient(x -> NoLimits.loglikelihood(dmΣ, at(x)...; cache = cacheΣ), x) rtol = 1.0e-10
    @test length(likΣ.gθ) == 4 && !iszero(likΣ.gθ)

    # a start value for the matrix, and all of its entries in the posterior draws of `plot_vpc`
    res = fit_model(
        dmΣ, MCMC(; sampler = NUTS(0.75), turing_kwargs = (n_samples = 3, n_adapt = 2, progress = false));
        theta_0_untransformed = θΣ, constants = (; b = 0.3), rng = Xoshiro(1)
    )
    @test all(isfinite, Array(NoLimits.get_chain(res)))
    bv = fit_model(dmΣ, NoLimits.BayesVEM(); constants = (; b = 0.3), rng = Xoshiro(1))
    θs = NoLimits._posterior_theta_draws(bv, dmΣ, 3, Xoshiro(1))
    d = NoLimits.sample_posterior(bv; n_draws = 3, rng = Xoshiro(1), return_names = true)
    @test [θ.Σ[1, 1] for θ in θs] ≈ d.draws[:, findfirst(==("Σ[1,1]"), string.(d.names))]
    @test all(θ -> θ.b == 0.3 && θ.Σ[1, 2] == θ.Σ[2, 1], θs)
end

# Turing's model of a fit, without sampling
struct _ModelOnly <: Turing.Inference.AbstractSampler end
Turing.sample(::AbstractRNG, model::Turing.DynamicPPL.Model, ::_ModelOnly, ::Integer; kw...) = throw(model)
function _turing_model(dm; kw...)
    return try
        fit_model(dm, MCMC(; sampler = _ModelOnly()); kw...)
    catch err
        err isa Turing.DynamicPPL.Model ? err : rethrow()
    end
end

# The hand-written gradient of `sampler = :bayesvem` against central differences. A wrong one would only cost speed.
function _check_fit_gradient(dm; kw...)
    ext = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    P = ext._MCMCDensity(_turing_model(dm; kw...))
    fit = fit_model(dm, NoLimits.BayesVEM(); rng = Xoshiro(1), kw...)
    (f,), M, _ = ext._fit_densities(dm, fit, P.thetaf.priors, P.re_meta, P.lay, 1)
    for s in 1:3
        y = ext._fit_map(M, 0.5 .* randn(Xoshiro(s), length(M.w)))
        v, g = f(y)
        @test isfinite(v)
        h = 1.0e-5
        fd = map(eachindex(y)) do i
            e = h .* (eachindex(y) .== i)
            (f(y .+ e)[1] - f(y .- e)[1]) / 2h
        end
        @test g ≈ fd rtol = 1.0e-6
    end
    return f
end

@testset "Gradient of the whole MCMC density against ForwardDiff" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2; prior = Normal(0.0, 1.0))
            c = RealNumber(0.4; prior = Normal(0.0, 1.0))
            ω = RealNumber(0.5; scale = :log, prior = LogNormal(0.0, 0.5))
            τ = RealNumber(0.3; scale = :log, prior = LogNormal(0.0, 0.5))
            Ω = RealPSDMatrix([0.5 0.1; 0.1 0.4]; prior = InverseWishart(5.0, [1.0 0.0; 0.0 1.0]))
            σ = RealNumber(0.3; scale = :log, prior = LogNormal(0.0, 0.5))
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:w]; constant_on = :ID)
            v = ConstantCovariate(; constant_on = :SITE)
        end
        @randomEffects begin
            η = RandomEffect(Normal(a + c * x.w, ω); column = :ID)
            ρ = RandomEffect(Normal(0.0, τ); column = :SITE)
            κ = RandomEffect(truncated(Normal(c * v, τ), 0.0, Inf); column = :SITE)
            ζ = RandomEffect(MvNormal([a, 0.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(κ * η + ρ + ζ[1] + ζ[2] * t, σ)
        end
    end
    df = DataFrame(ID = repeat(1:4; inner = 3), SITE = repeat([:A, :B]; inner = 6), t = repeat(0.0:2.0, 4))
    df.w, df.v, df.y = 0.5 .* df.ID, ifelse.(df.SITE .== :A, -0.3, 0.6), sin.(1:12)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    fixed = (; constants = (; σ = 0.4), constants_re = (; κ = (; A = 1.1)))
    turing = _turing_model(dm; fixed..., extra_objective = θ -> θ.a^2 * θ.ω)
    DP, ext = Turing.DynamicPPL, Base.get_extension(NoLimits, :NoLimitsTuringExt)
    density = DP.LogDensityFunction(turing, DP.getlogjoint_internal, DP.LinkAll())
    f(x) = DP.LogDensityProblems.logdensity(density, x)
    P = ext._MCMCDensity(turing)
    # one mean and SD for all levels only where no covariate is in the distribution
    @test P.shared == [re in (:ρ, :ζ) for re in keys(P.re_meta)]
    for s in 1:3
        x = 0.5 .* randn(Xoshiro(s), P.D)
        lp, g = ext.__mcmc_density_gradient(P, x)
        @test lp ≈ f(x) rtol = 1.0e-12
        @test g ≈ ForwardDiff.gradient(f, x) rtol = 1.0e-10
    end
    # a non-Gaussian effect: the density of `:bayesvem` differentiates the likelihood in the standardized effects
    @test _check_fit_gradient(dm; fixed...).outcome === nothing
end

@testset "sampler = :bayesvem" begin
    Random.seed!(1)
    Ω = [0.3 0.1; 0.1 0.2]
    b = rand(MvNormal([1.0, -0.5], Ω), 10)
    df = DataFrame(ID = repeat(1:10; inner = 5), t = repeat(0.0:4.0, 10))
    df.y = [exp(b[1, i] + b[2, i] * t) for (i, t) in zip(df.ID, df.t)] .+ 0.2 .* randn(50)
    model = @Model begin
        @fixedEffects begin
            μ = RealVector([1.0, -0.5]; prior = MvNormal(zeros(2), 2.0 * I(2)))
            Ω = RealPSDMatrix([0.3 0.0; 0.0 0.3]; prior = InverseWishart(5.0, [1.0 0.0; 0.0 1.0]))
            σ = RealNumber(0.3; scale = :log, prior = LogNormal(-1.0, 0.5))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(μ, Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η[1] + η[2] * t), σ)
        end
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    fit(method; kw...) = fit_model(dm, method; rng = Xoshiro(1), kw...)
    res = fit(MCMC(; sampler = :bayesvem))
    chain = NoLimits.get_chain(res)
    @test size(chain, 1) == 1000 && size(chain, 3) == 4
    @test get_converged(res) === true
    @test NoLimits.get_diagnostics(res).convergence.rhat < 1.05
    @test get_notes(res).time_fit > 0
    @test _check_fit_gradient(dm).outcome !== nothing

    # same columns, log density and posterior as Turing's sampler
    turing = fit(MCMC(; sampler = NUTS(0.75), turing_kwargs = (n_samples = 1000, n_adapt = 500, n_chains = 2, progress = false)))
    ref = NoLimits.get_chain(turing)
    @test names(chain, :parameters) == names(ref, :parameters)
    draw(c, s) = (c[s, Symbol(n), 1] for n in ("μ[1]", "μ[2]", "Ω[1, 1]", "Ω[2, 1]", "Ω[2, 2]", "σ"))
    θ0 = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    for c in (chain, ref), s in (1, 500)
        m1, m2, v1, cv, v2, σ = draw(c, s)
        θ = ComponentArray([m1, m2, v1, cv, cv, v2, σ], getaxes(θ0))
        η = NamedTuple(Symbol(i) => [c[s, Symbol("η_vals[$i][$k]"), 1] for k in 1:2] for i in 1:10)
        lp = complete_data_loglikelihood(dm, θ; eta = (; η)) + logpdf(MvNormal(zeros(2), 2.0 * I(2)), θ.μ) +
            logpdf(InverseWishart(5.0, [1.0 0.0; 0.0 1.0]), Matrix(θ.Ω)) + logpdf(LogNormal(-1.0, 0.5), σ)
        @test c[s, :logjoint, 1] ≈ lp rtol = 1.0e-8
    end
    for n in names(ref, :parameters)
        x, y = vec(chain[n]), vec(ref[n])
        @test abs(mean(x) - mean(y)) < 0.25 * std(y)
        @test 0.75 < std(x) / std(y) < 1.33
    end

    # the default: one chain of Turing's sampler, with a report
    short(; sampler = nothing, kw...) = MCMC(; sampler, turing_kwargs = (; n_samples = 20, n_adapt = 9, kw...))
    one = @test_logs (:warn, r"not reliable") match_mode = :any fit(short())
    @test NoLimits.get_sampler(one) isa NUTS && !haskey(get_notes(one), :time_fit)
    @test size(NoLimits.get_chain(one), 1) == 20 && size(NoLimits.get_chain(one), 3) == 1
    @test get_converged(one) === false && NoLimits.get_diagnostics(one).convergence.ess < 400
    # the halves of a chain that drifts disagree
    ext = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    noise = randn(Xoshiro(1), 1000)
    report(x) = ext._mcmc_convergence(dm, MCMCChains.Chains(reshape(x, :, 1, 1), [:σ]), 0)
    @test report(noise).converged && !report(noise .+ (1:1000) ./ 200).converged
    # a parameter that never moved is not converged; the zero of a block matrix is no such parameter
    two(n, x) = ext._mcmc_convergence(dm, MCMCChains.Chains(reshape([noise; fill(x, 1000)], :, 2, 1), n), 0)
    @test (@test_logs (:warn, r"σ never moved") match_mode = :any two([Symbol("μ[1]"), :σ], 0.3)).converged === false
    @test two([Symbol("Ω[1, 1]"), Symbol("Ω[2, 1]")], 0.0).converged

    # what this sampler cannot do is refused
    @test_throws r"discard_adapt" fit(short(; sampler = :bayesvem, discard_adapt = true))
    @test_throws r"extra_objective" fit(short(; sampler = :bayesvem); extra_objective = θ -> 0.0)
    @test_throws r"with random effects" fit_model(fx_nore_prior_dm(), short(; sampler = :bayesvem))
    @test_throws r"sampler must be" MCMC(; sampler = :nuts)
    @test MCMC(; sampler = "bayesvem").sampler === :bayesvem
    tasks(; kw...) = ext._fit_n_tasks((; kw...), EnsembleThreads(), 4)
    @test tasks(; parallel = MCMCSerial()) == 1
    @test tasks() == tasks(; parallel = MCMCThreads()) == min(4, Threads.nthreads())
    # the refit of another fit follows the same rule
    lap = fit_model(dm, NoLimits.Laplace())
    uq(; kw...) = compute_uq(lap; method = :mcmc_refit, mcmc_turing_kwargs = (; n_samples = 20, n_adapt = 9), mcmc_draws = 10, kw...)
    @test NoLimits.get_uq_diagnostics(uq()).refit_sampler === nothing
    @test size(NoLimits.get_uq_draws(uq(; mcmc_sampler = :bayesvem)), 1) == 10

    # a prior that the log scale would cut off
    spec(k) = NoLimits.TransformSpec(:a, k, (1, 1), nothing)
    @test ext._beyond_scale(spec(:log), Normal(), 1.0) && ext._beyond_scale(spec(:logit), LogNormal(), 0.5)
    @test !ext._beyond_scale(spec(:log), LogNormal(), 1.0) && !ext._beyond_scale(spec(:identity), Normal(), 1.0)
end
