using Test
using NoLimits
using ComponentArrays
using DataFrames
using Distributions
using LinearAlgebra
using Turing
using MCMCChains
using Lux
using OptimizationNLopt: NLopt
using Random
using SciMLBase

struct _BarePrior <: ContinuousMultivariateDistribution end
Base.length(::_BarePrior) = 2
Distributions._logpdf(::_BarePrior, x::AbstractVector{<:Real}) = all(>(0), x) ? -sum(x) : -Inf

@testset "MCMC sampler-dependent defaults" begin
    # Sampling internals live in NoLimitsTuringExt now (#36).
    _TuringExt = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    nuts_defaults = _TuringExt._mcmc_sampler_defaults(NUTS())
    @test nuts_defaults.n_samples == 1000
    @test nuts_defaults.n_adapt == 500

    mh_defaults = _TuringExt._mcmc_sampler_defaults(MH())
    @test mh_defaults.n_samples == 2500
    @test mh_defaults.n_adapt == 0

    hmc_defaults = _TuringExt._mcmc_sampler_defaults(HMC(0.01, 5))
    @test hmc_defaults.n_samples == 1500
    @test hmc_defaults.n_adapt == 0                     # static HMC does not adapt (#468)
    @test !_TuringExt._mcmc_is_adaptive(HMC(0.01, 5))

    # A non-adaptive sampler must not carry a phantom warmup count: the stored number is
    # what later gets trimmed off the returned chain (#335).
    @test _TuringExt._mcmc_sampler_defaults(PG(5)).n_adapt == 0

    # MCMC(adtype) reaches the sampler, or conflicts loudly with the sampler's own (F34).
    rs = _TuringExt._mcmc_resolve_sampler
    fd = Turing.ADTypes.AutoFiniteDiff()
    @test rs(nothing, fd).adtype == fd
    @test rs(nothing, nothing) isa NUTS
    @test_throws ArgumentError rs(NUTS(0.8), fd)
    @test rs(NUTS(0.8), Turing.AutoForwardDiff()) isa NUTS
    @test (@test_logs (:warn, r"not used") rs(MH(), fd)) isa MH
    @test _TuringExt._mcmc_is_adaptive(NUTS())
    @test !_TuringExt._mcmc_is_adaptive(MH())

    # Near-miss turing_kwargs keys warn instead of being swallowed by Turing (#495).
    @test_logs (:warn, r"did you mean n_samples") NoLimits.MCMC(
        turing_kwargs = (n_sample = 10, n_adapt = 5)
    )
    @test_logs NoLimits.MCMC(turing_kwargs = (n_samples = 10, nadapts = 5, thinning = 1))
end

@testset "MCMC warmup diagnostics describe rows in the chain (#335)" begin
    # Turing discards its adaptation iterations before returning, so the stored `n_adapt`
    # must be the retained warmup (zero), not the requested count — that count used to be
    # subtracted again from real posterior draws.
    dm = fx_nore_prior_dm()
    for n_adapt in (0, 3)
        res = fit_model(
            dm,
            NoLimits.MCMC(;
                turing_kwargs = (n_samples = 10, n_adapt = n_adapt, progress = false)
            );
            rng = MersenneTwister(4)
        )
        conv = NoLimits.get_diagnostics(res).convergence
        @test size(NoLimits.get_chain(res), 1) == 10
        @test conv.n_adapt == 0
        @test conv.n_adapt_requested == n_adapt
    end

    # Kept adaptation iterations are counted in chain rows: after `thinning`, below
    # `discard_initial`, and for HMCDA, which adapts with its own count (#559).
    _TuringExt = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    w = _TuringExt._mcmc_warmup_rows
    @test w(NUTS(0.7), (thinning = 5, discard_adapt = false), 150, 120) == (requested = 150, rows = 30)
    @test w(NUTS(0.7), (thinning = 5, discard_initial = 50), 150, 120).rows == 20
    @test w(NUTS(0.7), (thinning = 5,), 150, 120).rows == 0
    @test w(NUTS(0.7), (discard_initial = -1, discard_adapt = false), 50, 100).rows == 50
    @test w(NUTS(0, 0.65), (discard_adapt = false,), 500, 100).rows == 0
    @test w(NUTS(0.7), (discard_adapt = false, initial_state = 1), 50, 100).rows == 0
    @test w(HMCDA(0.65, 0.3), (discard_adapt = false,), 0, 300) == (requested = 150, rows = 150)
    @test w(HMCDA(100, 0.65, 0.3), (nadapts = 40, discard_adapt = false, thinning = 3), 0, 300).rows == 14
    @test w(MH(), (discard_adapt = false,), 50, 100) == (requested = 0, rows = 0)
    @test w(HMC(0.01, 5), (discard_adapt = false,), 50, 100).rows == 0

    for (sampler, tk, rows) in (
            (NUTS(0.75), (n_samples = 30, n_adapt = 40, thinning = 4, discard_adapt = false), 10),
            (NUTS(0.75), (n_samples = 30, n_adapt = 40, thinning = 4, discard_initial = 20), 5),
            (HMCDA(20, 0.65, 0.3), (n_samples = 30, discard_adapt = false), 20),
        )
        res = fit_model(
            dm, NoLimits.MCMC(; sampler, turing_kwargs = merge(tk, (progress = false,)));
            rng = MersenneTwister(4)
        )
        ch = NoLimits.get_chain(res)
        n = NoLimits.get_diagnostics(res).convergence.n_adapt
        @test n == rows
        # the last row drawn with a step size still being adapted
        ss = vec(Array(ch[:step_size]))
        @test n <= findlast(x -> !isequal(x, ss[end]), ss) <= n + 1
        a = vec(Array(ch[:a]))
        @test NoLimits.get_params(res; scale = :untransformed).a ≈ mean(a[(n + 1):end])
    end
    # n_adapt does not reach HMCDA, so setting it warns (#559).
    @test_logs (:warn, r"no effect on HMCDA") match_mode = :any fit_model(
        dm, NoLimits.MCMC(;
            sampler = HMCDA(20, 0.65, 0.3), turing_kwargs = (n_samples = 30, n_adapt = 5, progress = false)
        );
        rng = MersenneTwister(4)
    )
end

@testset "MCMC basic (no RE)" begin
    dm = fx_nore_prior_dm()
    meth = NoLimits.MCMC(;
        sampler = NUTS(5, 0.3),
        turing_kwargs = (n_samples = 2, n_adapt = 1, progress = true)
    )
    res = fit_model(dm, meth)

    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
    @test NoLimits.get_observed(res).y == fx_nore_df().y
end

@testset "predict(:population) integrates the posterior for MCMC fits (#339)" begin
    # The plug-in path evaluated one parameter vector and ignored the posterior entirely,
    # so `marginal_draws` and `rng` had no effect on the result.
    dm = fx_nore_prior_dm()
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 200, n_adapt = 0, progress = false, verbose = false)
        );
        rng = MersenneTwister(9)
    )
    df = fx_nore_df()
    kw = (; re_mode = :population)
    p_a = NoLimits.predict(res, df; kw..., marginal_draws = 8, rng = MersenneTwister(1))
    p_b = NoLimits.predict(res, df; kw..., marginal_draws = 8, rng = MersenneTwister(1))
    p_c = NoLimits.predict(res, df; kw..., marginal_draws = 150, rng = MersenneTwister(1))
    @test p_a.prediction == p_b.prediction        # same rng, same draws
    @test p_a.prediction != p_c.prediction        # the draws actually enter the answer
    @test isequal(collect(p_a.y), df.y)            # observed values ride along (#383)
    # This model's conditional mean is linear in the parameters, so integrating the
    # posterior and plugging in its mean agree up to Monte Carlo error.
    θ = NoLimits.get_params(res; scale = :untransformed)
    @test isapprox(p_c.prediction, θ.a .+ θ.b .* df.t; rtol = 0.2, atol = 0.05)
end

@testset "MCMC serial vs threaded is reproducible (MH)" begin
    Threads.nthreads() < 2 && return

    dm = fx_nore_prior_dm()
    method = NoLimits.MCMC(;
        sampler = MH(),
        turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false, verbose = false)
    )
    res_serial = fit_model(
        dm, method; serialization = SciMLBase.EnsembleSerial(), rng = MersenneTwister(123)
    )
    res_threads = fit_model(
        dm, method; serialization = SciMLBase.EnsembleThreads(), rng = MersenneTwister(123)
    )
    @test Array(NoLimits.get_chain(res_serial)) == Array(NoLimits.get_chain(res_threads))
end

@testset "MCMC requires priors" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.5, scale = :log)
        end

        @formulas begin
            y ~ Normal(exp(a), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [1.0, 1.05, 0.98]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test_throws ErrorException fit_model(dm, NoLimits.MCMC())
end

#TODO think about we actually wanna reject it or allow for the same naming. estimation kwargs and args should be the same anyway.
@testset "MCMC supports random effects (basic)" begin
    res = fx_mcmc_re()
    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC supports constants for fixed effects" begin
    res = fit_model(
        fx_nore_prior_dm(),
        NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
        constants = (a = 0.2,)
    )

    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains

    # Two constants leave a one-variable chain, whose `Array` is a vector (F03).
    res1 = fit_model(
        fx_nore_prior_dm(),
        NoLimits.MCMC(; sampler = MH(), turing_kwargs = (n_samples = 20, progress = false));
        constants = (a = 0.2, b = 0.1), rng = MersenneTwister(2)
    )
    @test size(NoLimits._chain_array3(NoLimits.get_chain(res1))) == (20, 1, 1)
    uq1 = compute_uq(res1; method = :chain, mcmc_draws = 10, rng = MersenneTwister(3))
    @test get_uq_parameter_names(uq1) == [:σ]
    @test NoLimits.summarize(res1) isa NoLimits.FitResultSummary
    # Constants are never sampled; the plot cache takes them from the fit.
    @test NoLimits.build_plot_cache(res1).params.a == 0.2
end

@testset "MCMC chain keys follow the flat-name order of PSD blocks (F03)" begin
    fe = @fixedEffects begin
        Ω = RealPSDMatrix([1.0 0.3 0.2; 0.3 2.0 0.1; 0.2 0.1 3.0]; scale = :cholesky)
    end
    @test NoLimits._chain_keys_for_free(fe, [:Ω]) ==
        ["Ω[1,1]", "Ω[2,1]", "Ω[3,1]", "Ω[2,2]", "Ω[3,2]", "Ω[3,3]"]
    @test NoLimits._flat_names_for_free(fe, [:Ω]) ==
        [:Ω_1_1, :Ω_2_1, :Ω_3_1, :Ω_2_2, :Ω_3_2, :Ω_3_3]
    # `:expm` and unstructured Lie coordinates run over the upper triangle.
    upper = ["Ω[1,1]", "Ω[1,2]", "Ω[2,2]", "Ω[1,3]", "Ω[2,3]", "Ω[3,3]"]
    S = [1.0 0.3 0.2; 0.3 2.0 0.1; 0.2 0.1 3.0]
    fe_e = @fixedEffects begin
        Ω = RealPSDMatrix(S; scale = :expm)
    end
    @test NoLimits._chain_keys_for_free(fe_e, [:Ω]) == upper
    @test NoLimits._flat_names_for_free(fe_e, [:Ω]) ==
        [:Ω_1_1, :Ω_1_2, :Ω_2_2, :Ω_1_3, :Ω_2_3, :Ω_3_3]
    fe_l = @fixedEffects begin
        Ω = RealLiePSDMatrix(S)
    end
    @test NoLimits._chain_keys_for_free(fe_l, [:Ω]) == upper
    spec = NoLimits._spec_map(fe_l)[:Ω]
    @test NoLimits._coords_for_param(S, spec; natural = true) ==
        [S[1, 1], S[1, 2], S[2, 2], S[1, 3], S[2, 3], S[3, 3]]
    # Unstructured Lie blocks keep the dense matrix prior.
    fe_p = @fixedEffects begin
        Ω = RealLiePSDMatrix(S; prior = InverseWishart(5.0, S))
    end
    @test NoLimits._turing_priors(fe_p, [:Ω]).Ω isa NoLimits._SafeMatrixPrior
end

@testset "MCMC and VI sample structured RealLiePSDMatrix blocks on their free coordinates (#532)" begin
    B0 = [1.0 0.3; 0.3 2.0]
    model = @Model begin
        @fixedEffects begin
            β = RealNumber(0.0; prior = Normal(0.0, 3.0))
            ΩA = RealLiePSDMatrix(
                [1.5 0.0 0.0; 0.0 1.0 0.4; 0.0 0.4 0.8]; blocks = [1, 2, 2], calculate_se = true,
                prior = InverseWishart(7.0, 4.0 .* [1.5 0.0 0.0; 0.0 1.0 0.4; 0.0 0.4 0.8])
            )
            ΩB = RealLiePSDMatrix(
                [1.0 0.3; 0.3 2.0]; fix_eigenvalues = [1], calculate_se = true,
                prior = InverseWishart(5.0, 2.0 .* [1.0 0.3; 0.3 2.0])
            )
            ΩC = RealLiePSDMatrix([1.0 0.2; 0.2 1.0]; prior = InverseWishart(5.0, 2.0 .* [1.0 0.2; 0.2 1.0]))
            σ = RealNumber(0.5; scale = :log, prior = LogNormal(log(0.5), 0.3))
        end
        @covariates begin
            x = Covariate()
        end
        @formulas begin
            y ~ Normal(β + 0.1 * ΩA[2, 2] * x + 0.1 * ΩB[1, 1] + 0.01 * ΩC[1, 2], σ)
        end
    end
    rng = Xoshiro(55)
    df = DataFrame(ID = repeat(1:5, inner = 4), x = repeat(collect(0.0:3.0), 5))
    df.y = 0.3 .+ 0.1 .* df.x .+ 0.5 .* randn(rng, nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :x)
    λfix = minimum(eigvals(Symmetric(B0)))
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    pr = NoLimits._turing_priors(fe, [:ΩA, :ΩB, :ΩC])
    @test pr.ΩA isa NoLimits._StructuredLiePrior
    @test pr.ΩB isa NoLimits._StructuredLiePrior
    @test pr.ΩC isa NoLimits._SafeMatrixPrior

    # Structured draws: cross-block entries exactly 0, pinned eigenvalue exact; ΩC is dense.
    function structured(θs)
        return all(θ -> θ.ΩA[1, 2] == 0 && θ.ΩA[1, 3] == 0, θs) &&
            all(θ -> minimum(abs.(eigvals(Symmetric(Matrix(θ.ΩB))) .- λfix)) < 1.0e-10, θs) &&
            any(θ -> abs(θ.ΩC[1, 2] - 0.2) > 1.0e-6, θs)
    end

    res = fit_model(
        dm, NoLimits.MCMC(; sampler = MH(), turing_kwargs = (n_samples = 300, progress = false));
        rng = Xoshiro(8)
    )
    cols = string.(names(NoLimits.get_chain(res), :parameters))
    @test all(k -> k in cols, ["ΩA[1]", "ΩA[2]", "ΩA[3]", "ΩA[4]", "ΩB[1]", "ΩB[2]", "ΩC[1, 2]"])
    @test !("ΩA[1, 2]" in cols) && !("ΩB[1, 1]" in cols)
    θs, _, _ = NoLimits._posterior_drawn_params(res, dm, NamedTuple(), NamedTuple(), 100, Xoshiro(1))
    @test structured(θs)
    θm = NoLimits.get_params(res; scale = :untransformed)
    @test θm.ΩA[1, 2] == 0 && θm.ΩA[1, 3] == 0
    # The rotation coordinates stay within one period (π) around the start, and
    # get_params is the mean of the matrices Σ(z_i), mapped into S for ΩB (#561).
    ch = NoLimits.get_chain(res)
    w0 = NoLimits._mcmc_warmup(res)
    zcol(c) = vec(Array(ch[Symbol(c)]))[(w0 + 1):end]
    for c in ("ΩA[4]", "ΩB[2]")
        @test maximum(zcol(c)) - minimum(zcol(c)) < π
    end
    layA = NoLimits._spec_map(fe)[:ΩA].lie
    zA = hcat((zcol("ΩA[$k]") for k in 1:4)...)
    ΣA = sum(NoLimits._liepsd_inverse_layout(zA[i, :], layA) for i in axes(zA, 1)) ./ size(zA, 1)
    @test Matrix(θm.ΩA) ≈ ΣA rtol = 1.0e-12
    @test minimum(abs.(eigvals(Symmetric(Matrix(θm.ΩB))) .- λfix)) < 1.0e-10

    # Chain UQ reports the natural coordinates: eigenvalues exp(2z) for eigenvalue slots.
    uq = compute_uq(res; method = :chain)
    zA1 = vec(Array(NoLimits.get_chain(res)[Symbol("ΩA[1]")]))
    draws = NoLimits.get_uq_draws(uq; scale = :natural)
    pnames = NoLimits.get_uq_parameter_names(uq; scale = :natural)
    j = findfirst(==(:ΩA_1), pnames)
    @test j !== nothing
    @test all(v -> any(z -> exp(2 * z) == v, zA1), draws[:, j])
    @test NoLimits.summarize(res, uq) isa NoLimits.UQResultSummary

    # NUTS differentiates through the restricted prior; mcmc_refit and VI share the model.
    resN = fit_model(
        dm, NoLimits.MCMC(; sampler = NUTS(30, 0.7), turing_kwargs = (n_samples = 30, progress = false));
        rng = Xoshiro(9)
    )
    @test structured(NoLimits._posterior_drawn_params(resN, dm, NamedTuple(), NamedTuple(), 30, Xoshiro(1))[1])
    rN = vec(Array(NoLimits.get_chain(resN)[Symbol("ΩA[4]")]))
    @test maximum(rN) - minimum(rN) < π
    uqR = compute_uq(
        fit_model(dm, NoLimits.MAP()); method = :mcmc_refit, mcmc_sampler = MH(),
        mcmc_turing_kwargs = (n_samples = 100, progress = false), rng = Xoshiro(3)
    )
    @test all(isfinite, NoLimits.get_uq_estimates(uqR; as_component = false))
    resV = fit_model(dm, NoLimits.VI(; turing_kwargs = (max_iter = 50, progress = false)); rng = Xoshiro(10))
    @test structured(NoLimits._posterior_drawn_params(resV, dm, NamedTuple(), NamedTuple(), 50, Xoshiro(1))[1])
end

@testset "MCMC keeps a 3x3 structured Lie rotation in its domain; VI rejects it (#561)" begin
    S0 = [1.0 0.3 0.1; 0.3 1.5 0.2; 0.1 0.2 2.0]
    model = @Model begin
        @fixedEffects begin
            Ω = RealLiePSDMatrix(
                [1.0 0.3 0.1; 0.3 1.5 0.2; 0.1 0.2 2.0]; fix_eigenvalues = [1],
                prior = InverseWishart(8.0, 6.0 .* [1.0 0.3 0.1; 0.3 1.5 0.2; 0.1 0.2 2.0])
            )
            σ = RealNumber(0.5; scale = :log, prior = LogNormal(log(0.5), 0.3))
        end
        @covariates begin
            x = Covariate()
        end
        @formulas begin
            y ~ Normal(0.1 * Ω[2, 2] * x, σ)
        end
    end
    df = DataFrame(ID = repeat(1:4, inner = 3), x = repeat([0.0, 1.0, 2.0], 4))
    df.y = 0.15 .* df.x .+ 0.5 .* randn(Xoshiro(21), nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :x)
    lay = NoLimits._spec_map(NoLimits.get_fixed(model))[:Ω].lie
    @test NoLimits._liepsd_rotation_block_sizes(lay) == [0, 0, 3, 3, 3]
    for sampler in (MH(), NUTS(20, 0.7))
        res = fit_model(
            dm, NoLimits.MCMC(; sampler = sampler, turing_kwargs = (n_samples = 60, progress = false));
            rng = Xoshiro(4)
        )
        ch = NoLimits.get_chain(res)
        Z = hcat((vec(Array(ch[Symbol("Ω[$k]")])) for k in 1:5)...)
        @test all(i -> NoLimits._liepsd_in_domain(Z[i, :], lay), axes(Z, 1))
        θ = NoLimits.get_params(res; scale = :untransformed)
        @test minimum(abs.(eigvals(Symmetric(Matrix(θ.Ω))) .- minimum(eigvals(Symmetric(S0))))) < 1.0e-10
    end
    err = try
        fit_model(dm, NoLimits.VI(; turing_kwargs = (max_iter = 5, progress = false)))
        nothing
    catch e
        e
    end
    @test err isa ErrorException && occursin("3 or more dimensions", sprint(showerror, err))
end

@testset "MCMC/VI warn when the prior ignores declared bounds (F34)" begin
    fe = @fixedEffects begin
        β = RealVector([0.5, 0.5], lower = [0.0, 0.0], prior = MvNormal(zeros(2), I))
        s = RealNumber(0.3, lower = 0.01, prior = Normal(0.5, 1.0))
    end
    @test_logs (:warn, r"bounds of β") (:warn, r"bounds of s") NoLimits._warn_if_scaled_params(fe)
    fe_ok = @fixedEffects begin
        u = RealNumber(0.3, lower = 0.0, upper = 1.0)
        v = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 1.0))
        w = RealNumber(0.3, prior = Normal(0.0, 1.0))
    end
    @test_logs NoLimits._warn_if_scaled_params(fe_ok)
    # Joint priors inside the bounds do not warn: products (p1 gets one of Uniform(0, 1)) and MvLogNormal.
    fe_joint = @fixedEffects begin
        p1 = RealVector([0.5, 0.5], lower = [0.0, 0.0], upper = [1.0, 1.0])
        p2 = RealVector(
            [0.5, 1.0], lower = [0.0, 0.0], upper = [Inf, 2.0],
            prior = product_distribution([LogNormal(0.0, 1.0), Uniform(0.0, 2.0)])
        )
        p3 = RealVector([0.5, 0.5], lower = [0.0, 0.0], upper = [1.0, 1.0], prior = product_distribution(Uniform(0.0, 1.0), Beta(2.0, 2.0)))
        p4 = RealVector([0.5, 1.0], scale = :log, prior = MvLogNormal([0.0, 0.0], [1.0 0.0; 0.0 1.0]))
        p5 = RealVector([0.5, 0.5], lower = [0.0, 0.0], prior = product_distribution([Uniform(-1.0, 1.0), Uniform(0.0, 1.0)]))
        p6 = RealVector([0.5, 0.5], lower = [0.0, 0.0], prior = MvTDist(4.0, [0.0, 0.0], [1.0 0.0; 0.0 1.0]))
    end
    @test_logs (:warn, r"bounds of p5") (:warn, r"bounds of p6") NoLimits._warn_if_scaled_params(fe_joint)
    fe_lie = @fixedEffects begin
        Ω1 = RealLiePSDMatrix(0.2 * [1.0 0.0; 0.0 1.0]; eigenvalue_upper = 0.3, prior = InverseWishart(5.0, [1.0 0.0; 0.0 1.0]))
        Ω2 = RealLiePSDMatrix(0.2 * [1.0 0.0; 0.0 1.0]; blocks = [1, 2], eigenvalue_lower = [0.0, 0.1], prior = InverseWishart(5.0, [1.0 0.0; 0.0 1.0]))
        Ω3 = RealLiePSDMatrix(0.2 * [1.0 0.0; 0.0 1.0]; prior = InverseWishart(5.0, [1.0 0.0; 0.0 1.0]))
        Ω4 = RealLiePSDMatrix(0.2 * [1.0 0.0; 0.0 1.0]; eigenvalue_upper = 0.3)
    end
    @test_logs (:warn, r"eigenvalue_upper of Ω1") (:warn, r"eigenvalue_upper of Ω2") NoLimits._warn_if_scaled_params(fe_lie)

    # mcmc_refit warns about the source fit's lb/ub, not about the declared bounds (#562).
    wb = NoLimits._warn_mcmc_refit_fit_bounds
    fb = (lb, ub) -> NoLimits._fit_bounds_by_name(fe_ok, [:u, :v, :w], lb, ub, true, false)
    lo_t, hi_t = NoLimits.get_bounds_transformed(fe_ok)
    @test_logs wb(fe_ok, fb(collect(lo_t), collect(hi_t)), [:u, :v, :w])
    @test_logs (:warn, r"bounds of w used by the source fit") wb(
        fe_ok, fb(collect(lo_t), [1.0, Inf, 0.5]), [:u, :v, :w]
    )
    @test_logs (:warn, r"bounds of v used by the source fit") wb(
        fe_ok, fb([0.0, log(0.2), -Inf], collect(hi_t)), [:u, :v, :w]
    )
    @test_logs wb(fe_ok, fb([0.0, -Inf, -Inf], collect(hi_t)), [:u, :v, :w])
    @test_logs wb(fe_ok, fb(collect(lo_t), [1.0, Inf, 0.5]), [:u, :v])
    @test_logs wb(fe_ok, nothing, [:u, :v, :w])

    # End to end: an MLE with ub on b, refit with MH (#562).
    dm = fx_nore_prior_dm()
    @test_logs (:warn, r"bounds of b used by the source fit") match_mode = :any compute_uq(
        fit_model(dm, NoLimits.MLE(; ub = (b = 0.5,))); method = :mcmc_refit, mcmc_sampler = MH(),
        mcmc_turing_kwargs = (n_samples = 100, progress = false), rng = Xoshiro(3)
    )
end

@testset "MCMC fixed-effects-only rejects all constants" begin
    err = try
        fit_model(
            fx_nore_prior_dm(),
            NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
            constants = (a = 0.2, b = 0.1, σ = 0.5)
        )
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("at least one sampled parameter", sprint(showerror, err))

    # Same when constants_re pins every random-effect level (#480).
    err_re = try
        fit_model(
            fx_re_prior_dm(),
            NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
            constants = (a = 0.5, σ = 0.3, ω = 0.5),
            constants_re = (η = Dict(i => 0.1 for i in 1:6),)
        )
        nothing
    catch e
        e
    end
    @test err_re isa ErrorException
    @test occursin("at least one sampled parameter", sprint(showerror, err_re))
end

@testset "MCMC rejects inputs Turing would fail on cryptically (#495)" begin
    dm = fx_nore_prior_dm()
    # A single NUTS draw without adaptation trips Turing's post-sample hook.
    @test_throws ArgumentError fit_model(
        dm, NoLimits.MCMC(; sampler = NUTS(5, 0.3), turing_kwargs = (n_samples = 1, n_adapt = 0))
    )
end

@testset "MCMC and VI check fit_model keywords; mcmc_refit names a bad source estimate (#563, #562)" begin
    dm = fx_nore_prior_dm()
    mh = NoLimits.MCMC(; sampler = MH(), turing_kwargs = (n_samples = 5, progress = false))
    vi = NoLimits.VI(; turing_kwargs = (max_iter = 5, progress = false))
    @test_throws r"unsupported keyword .n_samples. for MCMC.*turing_kwargs" fit_model(
        dm, mh; n_samples = 5
    )
    @test_throws r"unsupported keyword .theta0_untransformed. for MCMC" fit_model(
        dm, mh; theta0_untransformed = NoLimits.get_params(dm; scale = :untransformed)
    )
    @test_throws r"unsupported keyword .max_iter. for VI.*turing_kwargs" fit_model(
        dm, vi; max_iter = 5
    )
    @test_throws r"MCMC does not support .constants_re." fit_model(
        dm, mh; constants_re = (η = Dict(1 => 0.0),)
    )
    @test_throws r"VI does not support .constants_re." fit_model(
        dm, vi; constants_re = (η = Dict(1 => 0.0),)
    )
    # empty constants_re stays accepted (mcmc_refit always passes it)
    @test fit_model(dm, vi; constants_re = NamedTuple()) isa NoLimits.FitResult

    # The refit start is the source estimate: an estimate outside (or on the edge of) the
    # prior support is reported as such, not as a keyword the caller never passed.
    th = NoLimits.get_params(dm; scale = :untransformed)
    for σ in (-1.0, 0.0)
        th.σ = σ
        err = try
            NoLimits._check_mcmc_refit_start(dm, th, [:a, :b, :σ])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("source fit", msg) && occursin("σ = $(σ)", msg)
        @test occursin("mcmc_fit_kwargs", msg)
    end
    th.σ = 0.3
    @test NoLimits._check_mcmc_refit_start(dm, th, [:a, :b, :σ]) === nothing
end

@testset "MCMC accepts fixed effects named like the Turing model arguments (#467)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            dm = RealNumber(0.2, prior = Normal(0.0, 1.0))
            priors = RealNumber(0.0, prior = Uniform(-1.0, 1.0))
            cache = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 0.5))
            re_meta = RealNumber(0.4, scale = :log, prior = LogNormal(0.0, 0.5))
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, re_meta); column = :ID)
        end
        @formulas begin
            y ~ Normal(dm + priors + η, cache)
        end
    end
    d = DataModel(model, fx_re_df(); primary_id = :ID, time_col = :t)
    res = fit_model(
        d, NoLimits.MCMC(; sampler = MH(), turing_kwargs = (n_samples = 10, progress = false));
        rng = MersenneTwister(1)
    )
    @test size(NoLimits.get_chain(res), 1) == 10

    # A start outside the prior support cannot be linked by Bijectors (#495).
    th = NoLimits.get_params(d; scale = :untransformed)
    th.priors = 5.0
    err = try
        fit_model(
            d, NoLimits.MCMC(; sampler = MH(), turing_kwargs = (n_samples = 10, progress = false));
            theta_0_untransformed = th
        )
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("theta_0_untransformed.priors", sprint(showerror, err))

    # On a closed edge the linked value is infinite: an ArgumentError for samplers in the
    # unconstrained space, while MH runs (#605).
    run1(sampler, θ) = fit_model(
        d, NoLimits.MCMC(; sampler = sampler, turing_kwargs = (n_samples = 5, n_adapt = 5, progress = false));
        theta_0_untransformed = θ, rng = MersenneTwister(1)
    )
    for (v, bound) in ((1.0, "upper bound 1.0"), (-1.0, "lower bound -1.0"))
        th.priors = v
        for sampler in (NUTS(0.75), HMC(0.01, 2))
            @test_throws Regex("theta_0_untransformed.priors = $(v) lies on the $(bound) of the support of its prior Uniform") run1(sampler, th)
        end
        @test run1(MH(), th) isa NoLimits.FitResult
    end
    th.priors = prevfloat(1.0, 2)  # prevfloat(1.0) rounds to the bound on [-1, 1]
    @test run1(HMC(0.01, 2), th) isa NoLimits.FitResult

    # An estimate that ended on the bound (BOBYQA reaches it exactly), passed on as the start.
    up = DataModel(model, DataFrames.transform(fx_re_df(), :y => ByRow(y -> y + 10.0) => :y); primary_id = :ID, time_col = :t)
    mode = fit_model(up, NoLimits.PooledMap(; optimizer = NLopt.LN_BOBYQA(), precondition = false); constants = (dm = 0.2, re_meta = 0.4), serialization = SciMLBase.EnsembleSerial())
    th_hat = NoLimits.get_params(mode; scale = :untransformed)
    @test th_hat.priors ≈ 1.0 atol = eps()
    @test_throws r"theta_0_untransformed.priors = \S+ lies (on|within rounding of) the upper bound 1.0" run1(NUTS(0.75), th_hat)

    # Per parameter in Gibbs, per element for vector priors.
    ext = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    # a prior without `insupport`: its density decides
    for spl in (MH(), NUTS(0.75))
        @test ext._mcmc_start(ComponentArray(; v = [0.5, 0.2]), (; v = _BarePrior()), spl) isa Turing.DynamicPPL.InitFromParams
        @test_throws r"outside the support" ext._mcmc_start(ComponentArray(; v = [-0.5, 0.2]), (; v = _BarePrior()), spl)
    end
    gibbs = Turing.Gibbs(:a => HMC(0.01, 2), :v => MH())
    U = Uniform(0.0, 1.0)
    @test_throws r"a = 1.0 lies on the upper bound" ext._mcmc_check_start_edge(:a, 1.0, U, gibbs)
    @test ext._mcmc_check_start_edge(:v, 1.0, U, gibbs) === nothing
    pv = product_distribution([U, U])
    @test_throws r"v\[2\] = 1.0 lies on a bound" ext._mcmc_check_start_edge(:v, [0.5, 1.0], pv, HMC(0.01, 2))
    @test ext._mcmc_check_start_edge(:v, [0.5, 0.9], pv, HMC(0.01, 2)) === nothing
end

@testset "MCMC runs several chains via turing_kwargs.n_chains (#495)" begin
    res = fit_model(
        fx_nore_prior_dm(),
        NoLimits.MCMC(;
            sampler = MH(), turing_kwargs = (n_samples = 10, n_chains = 2, progress = false)
        );
        rng = MersenneTwister(1)
    )
    @test size(NoLimits.get_chain(res), 3) == 2
    @test all(isfinite, NoLimits.get_params(res; scale = :untransformed))
    uq = compute_uq(res; method = :chain, mcmc_draws = 10, rng = MersenneTwister(2))
    @test get_uq_parameter_names(uq) == [:a, :b, :σ]
    @test_throws ErrorException NoLimits.MCMC(turing_kwargs = (n_chains = 0,))

    # Warm-up rows are dropped from every chain, and columns are looked up by name.
    dm = fx_nore_prior_dm()
    vals = 0.01 .* randn(MersenneTwister(3), 8, 3, 2) .+ reshape([0.2, 0.1, 0.3], 1, 3, 1)
    vals[1:3, :, 1] .= 10.0
    vals[1:3, :, 2] .= 20.0
    ref = vec(mean(vals[4:end, :, :]; dims = (1, 3)))
    nms = [:a, :b, :σ]
    lp = fill(-1.0, 8, 1, 2)
    chains = (
        MCMCChains.Chains(vals, nms),                       # no :internals section
        MCMCChains.Chains(cat(lp, vals; dims = 2), vcat(:lp, nms), Dict(:internals => [:lp])),
        MCMCChains.Chains(vals[:, [3, 1, 2], :], nms[[3, 1, 2]], Dict(:parameters => nms)),
    )
    for ch in chains
        r = NoLimits.build_fit_result(dm, NoLimits.MCMC(), ch; sampler = MH(), n_samples = 8, n_adapt = 3)
        @test collect(NoLimits.get_params(r; scale = :untransformed)) ≈ ref
        @test size(NoLimits._chain_array3(ch)) == (8, 3, 2)
        u = compute_uq(r; method = :chain)
        @test get_uq_diagnostics(u).n_samples == 10
        @test get_uq_diagnostics(u).n_chains == 2
        @test get_uq_estimates(u; scale = :natural, as_component = false) ≈ ref
        @test NoLimits.summarize(r, u) isa NoLimits.UQResultSummary
        # linear mean, so integrating all ten post-warm-up draws gives the mean exactly
        p = NoLimits.predict(r, fx_nore_df(); re_mode = :population, marginal_draws = 50)
        @test p.prediction ≈ ref[1] .+ ref[2] .* fx_nore_df().t
    end
    @test isnan(NoLimits.get_objective(NoLimits.build_fit_result(dm, NoLimits.MCMC(), chains[1]; sampler = MH(), n_samples = 8)))
end

@testset "MCMC rejects penalty terms" begin
    @test_throws ErrorException fit_model(
        fx_nore_prior_dm(), NoLimits.MCMC(); penalty = (a = 1.0,)
    )
end

@testset "MCMC fixed vector parameters" begin
    model = @Model begin
        @fixedEffects begin
            β = RealVector([0.2, -0.1], prior = MvNormal(zeros(2), [2.0 0.0; 0.0 1.0]))
            σ = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @formulas begin
            μ = exp(β[1] * z + β[2] * z^2)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        z = [0.1, 0.2, 0.15, 0.3],
        y = [1.0, 1.05, 1.02, 1.08]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm, NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false))
    )

    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "MCMC with NN/SoftTree/Spline (fixed blocks)" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 4))
    ps, st = Lux.setup(Random.default_rng(), chain)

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
            Γ = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = :ID)
            z = Covariate()
        end

        @formulas begin
            μ = softplus(
                exp(a) + NN1([x.Age, x.BMI], ζ)[1] +
                    ST1([x.Age, x.BMI], Γ)[1] + SP1(x.BMI / 50, sp) + z
            )
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 40.0, 40.0],
        BMI = [20.0, 20.0, 22.0, 22.0],
        z = [0.2, 0.1, 0.15, 0.05],
        y = [1.0, 1.05, 1.1, 1.08]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    res = fit_model(
        dm, NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
        constants = (Γ = θ0.Γ, sp = θ0.sp)
    )

    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains

    res_mle = fit_model(
        dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,));
        constants = (Γ = θ0.Γ, sp = θ0.sp)
    )
    @test res_mle isa FitResult

    res_map = fit_model(
        dm, NoLimits.MAP(; optim_kwargs = (maxiters = 2,));
        constants = (Γ = θ0.Γ, sp = θ0.sp)
    )
    @test res_map isa FitResult
end

@testset "MCMC/VI accept Vector{Distribution} priors on flat blocks" begin
    # A per-element prior vector is valid on NN/SoftTree/NPF blocks but is not a
    # distribution Turing's `~` accepts; it must be turned into a product distribution.
    st = SoftTreeParameters(1, 2; function_name = :ST1)
    st_prior = fill(Normal(0.0, 1.0), length(st.value))

    model = @Model begin
        @fixedEffects begin
            Γ = SoftTreeParameters(
                1, 2; function_name = :ST1, calculate_se = false, prior = st_prior
            )
            σ = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
        end

        @covariates begin
            t = Covariate()
        end

        @formulas begin
            y ~ Normal(ST1([t], Γ)[1], σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.3, 0.05, 0.35]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res = fit_model(
        dm,
        NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false))
    )
    @test NoLimits.get_chain(res) isa MCMCChains.Chains

    res_vi = fit_model(dm, NoLimits.VI(; turing_kwargs = (max_iter = 2,)))
    @test NoLimits.get_variational_posterior(res_vi) !== nothing
end

@testset "MCMC and VI keep simplex and diagonal parameters on their set" begin
    model = @Model begin
        @fixedEffects begin
            f = ProbabilityVector([0.6, 0.4]; prior = [Beta(2.0, 2.0), Beta(2.0, 2.0)])
            Ω = RealDiagonalMatrix([0.5, 0.3]; prior = Wishart(5.0, [0.2 0.0; 0.0 0.2]))
            P = DiscreteTransitionMatrix(
                [0.8 0.2; 0.3 0.7]; prior = MatrixNormal([0.7 0.3; 0.3 0.7], [0.2 0.0; 0.0 0.2], [0.2 0.0; 0.0 0.2])
            )
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(P[1, 1] + 10.0 * (f[1] * exp(-0.2 * t) + f[2] * exp(-1.5 * t)), 0.7)
            z ~ Normal(0.0, sqrt(Ω[1] + Ω[2] * (t - 2.0)^2))
        end
    end
    rng = Xoshiro(11)
    df = DataFrame(ID = repeat(1:6; inner = 3), t = repeat([2.0, 4.0, 6.0], 6))
    μ(x, t) = 0.8 + 10.0 * (x * exp(-0.2 * t) + (1 - x) * exp(-1.5 * t))
    df.y = μ.(0.3, df.t) .+ 0.7 .* randn(rng, 18)
    df.z = sqrt.(0.5 .+ 0.2 .* (df.t .- 2.0) .^ 2) .* randn(rng, 18)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    # Exact posterior on grids: the Beta priors on the simplex, and the Wishart prior on diagonal matrices,
    # which is a product of Gamma(2, 0.4) up to a constant. f[2] is known through the constraint only.
    moments(lp, xs) = (w = exp.(lp .- maximum(lp)); m = sum(w .* xs) / sum(w); (m, sqrt(sum(w .* (xs .- m) .^ 2) / sum(w))))
    g = 0.001:0.001:0.999
    lf = [sum(logpdf.(Normal.(μ.(x, df.t), 0.7), df.y)) + 2 * logpdf(Beta(2.0, 2.0), x) for x in g]
    h = range(log(0.005), log(8.0); length = 150)
    lΩ = [
        sum(logpdf.(Normal.(0.0, sqrt.(exp(u) .+ exp(v) .* (df.t .- 2.0) .^ 2)), df.z)) +
            logpdf(Gamma(2.0, 0.4), exp(u)) + logpdf(Gamma(2.0, 0.4), exp(v)) + u + v for u in h, v in h
    ]
    exact = [moments(lf, g), moments(lf, 1 .- g), moments(lΩ, exp.(h)), moments(lΩ, exp.(h)')]

    held = (; P = [0.8 0.2; 0.3 0.7])
    kw = (; turing_kwargs = (; n_samples = 1500, n_adapt = 500, progress = false))
    ch = NoLimits.get_chain(fit_model(dm, NoLimits.MCMC(; kw...); constants = held, rng = Xoshiro(1)))
    mcmc = reduce(hcat, [vec(Array(ch[Symbol(n)])) for n in ("f[1]", "f[2]", "Ω[1]", "Ω[2]")])
    res_vi = fit_model(dm, NoLimits.VI(); constants = held, rng = Xoshiro(1))
    vi = NoLimits.sample_posterior(res_vi; n_draws = 2000, rng = Xoshiro(2), return_names = true)
    @test string.(vi.names) == ["f[1]", "f[2]", "Ω[1]", "Ω[2]"]
    for (draws, tol) in ((mcmc, 0.25), (vi.draws, 0.4))
        @test draws[:, 1] .+ draws[:, 2] ≈ ones(size(draws, 1))
        for (x, (m, s)) in zip(eachcol(draws), exact)
            @test abs(mean(x) - m) < tol * s
            @test abs(std(x) / s - 1) < tol
        end
    end
    @test sum(NoLimits.get_params(res_vi; scale = :untransformed).f) ≈ 1

    # a start without prior density, also inside the simplex
    @test NoLimits._mcmc_prior_correction(NoLimits._turing_priors(NoLimits.get_fixed(model), [:f]).f, [1.0, 0.0]) == -Inf
    # the entries of a transition matrix would be free
    for method in (NoLimits.MCMC(; kw...), NoLimits.VI())
        @test_throws r"prior of P are not transition matrices" fit_model(dm, method)
    end
    fe = @fixedEffects begin
        P = DiscreteTransitionMatrix([0.8 0.2; 0.3 0.7]; prior = product_distribution([Dirichlet([2.0, 1.0]), Dirichlet([1.0, 3.0])]))  # columns sum to 1
        Q = ContinuousTransitionMatrix([-1.0 1.0; 0.8 -0.8]; prior = MatrixNormal([-1.0 1.0; 1.0 -1.0], [0.2 0.0; 0.0 0.2], [0.2 0.0; 0.0 0.2]))
    end
    for n in (:P, :Q)
        @test_throws ArgumentError NoLimits._check_transition_matrix_priors(fe, [n], "MCMC")
    end
end

@testset "MCMC ODE with NN/SoftTree/Spline (fixed blocks)" begin
    chain = Chain(Dense(1, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 4))
    ps, st = Lux.setup(Random.default_rng(), chain)

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.3, scale = :log, prior = LogNormal(0.0, 0.5))
            ζ = NNParameters(
                chain; function_name = :NN1, calculate_se = false,
                prior = filldist(Normal(0.0, 1.0), Lux.parameterlength(ps))
            )
            Γ = SoftTreeParameters(1, 2; function_name = :ST1, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age]; constant_on = :ID)
            z = Covariate()
        end

        @preDifferentialEquation begin
            pre = NN1([x.Age], ζ)[1] + ST1([x.Age], Γ)[1] + SP1(x.Age / 100, sp) + exp(a)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1 + pre
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t) + z, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        z = [0.1, 0.15, 0.05, 0.1],
        y = [1.0, 1.05, 1.1, 1.08]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    res = fit_model(
        dm, NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
        constants = (ζ = θ0.ζ, Γ = θ0.Γ, sp = θ0.sp)
    )

    @test res isa FitResult
    @test NoLimits.get_chain(res) isa MCMCChains.Chains

    res_mle = fit_model(
        dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,));
        constants = (ζ = θ0.ζ, Γ = θ0.Γ, sp = θ0.sp)
    )
    @test res_mle isa FitResult

    res_map = fit_model(
        dm, NoLimits.MAP(; optim_kwargs = (maxiters = 2,));
        constants = (ζ = θ0.ζ, Γ = θ0.Γ, sp = θ0.sp)
    )
    @test res_map isa FitResult
end

@testset "MCMC fixed-only non-normal Poisson outcome" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.0, prior = Normal(0.0, 1.0))
            b = RealNumber(0.2, prior = Normal(0.0, 1.0))
        end

        @formulas begin
            λ = exp(a + b * z)
            y ~ Poisson(λ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        z = [0.0, 0.2, 0.5, 0.7, 1.0, 1.2],
        y = [1, 1, 2, 2, 2, 3]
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
    @test NoLimits.get_observed(res).y == df.y
end

@testset "MCMC params keep the full fixed-effect layout (#99)" begin
    model = @Model begin
        @fixedEffects begin
            β = RealVector([0.5, 0.2]; prior = MvNormal(zeros(2), LinearAlgebra.I(2)))
            Ω = RealPSDMatrix(
                [1.0 0.0; 0.0 1.0]; calculate_se = true,
                prior = InverseWishart(4.0, Matrix(1.0 * LinearAlgebra.I, 2, 2))
            )
            σ = RealNumber(0.5; scale = :log, prior = LogNormal(0.0, 0.5))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @formulas begin
            mu = β[1] + η[1] + (β[2] + η[2]) * t
            y ~ Normal(mu, σ)
        end
    end

    df = DataFrame(
        ID = repeat(1:4, inner = 3), t = repeat([0.0, 1.0, 2.0], 4),
        y = [1.0, 1.4, 2.1, 0.8, 1.5, 2.4, 1.2, 1.7, 2.0, 0.9, 1.3, 1.9]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    logger = Test.TestLogger()
    res = Base.CoreLogging.with_logger(logger) do
        fit_model(
            dm,
            NoLimits.MCMC(;
                sampler = MH(),
                turing_kwargs = (n_samples = 30, n_adapt = 5, progress = false)
            )
        )
    end
    @test !any(r -> occursin("missing fixed effect", r.message), logger.logs)

    θ = NoLimits.get_params(res; scale = :untransformed)
    res_l = fit_model(dm, NoLimits.Laplace())
    @test ComponentArrays.labels(θ) ==
        ComponentArrays.labels(NoLimits.get_params(res_l; scale = :untransformed))
    @test all(isfinite, θ)
    @test isfinite(NoLimits.get_objective(res))

    # Same chain-key layout feeds chain UQ (#100): 2 β + 3 Ω cholesky coords + σ.
    uq = compute_uq(res; method = :chain, mcmc_draws = 10, rng = Random.Xoshiro(99))
    @test length(get_uq_parameter_names(uq)) == 6
end
