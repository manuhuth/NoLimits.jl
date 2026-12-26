using Test
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra
using OptimizationNLopt: OptimizationNLopt
using Random
using Statistics

# Testsets shared with MLE (ODE, bounds, constants, free-fixed-effect, vector
# parameters, +Inf objective) live in estimation_mle_tests.jl as MLE/MAP loops.

@testset "MAP non-ODE" begin
    @test fx_map() isa FitResult         # shared no-RE MAP fit
end

@testset "MAP precision = Float32 (#412)" begin
    dm = fx_nore_prior_dm()
    r64 = fit_model(dm, NoLimits.MAP())
    r32 = fit_model(dm, NoLimits.MAP(); precision = Float32)
    @test NoLimits.get_converged(r32) === true
    @test haskey(NoLimits.get_notes(r32), :float64_polish)
    @test eltype(NoLimits.get_raw(r32).minimizer) === Float32   # ForwardDiff: Float32 iterate
    @test isapprox(
        collect(NoLimits.get_params(r32; scale = :untransformed)),
        collect(NoLimits.get_params(r64; scale = :untransformed)); atol = 1.0e-4
    )
    @test isapprox(NoLimits.get_objective(r32), NoLimits.get_objective(r64); rtol = 1.0e-5)
    r32n = fit_model(dm, NoLimits.MAP(); precision = Float32, float32_polish = false)
    @test isapprox(NoLimits.get_objective(r32n), NoLimits.get_objective(r64); rtol = 1.0e-5)
    # with the Float32 iterate priors are rebuilt in Float32, so the log-prior is a Float32 sum
    fe32 = NoLimits.get_fixed(NoLimits.get_model(NoLimits._float32_data_model(dm)))
    @test NoLimits.logprior(fe32, NoLimits.get_θ0_untransformed(fe32)) isa Float32
    @test NoLimits._float32_prior(fill(Normal(0.0, 1.0), 2)) == fill(Normal(0.0f0, 1.0f0), 2)
    @test NoLimits._float32_prior(MvNormal(zeros(2), 2.0 * I)) isa MvNormal{Float32}
    @test NoLimits._float32_prior(NoLimits.Flat()) === NoLimits.Flat()
end

@testset "MAP requires priors" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3)
        end

        @formulas begin
            y ~ Normal(exp(a), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.05]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test_throws ErrorException fit_model(dm, NoLimits.MAP())

    # A prior only on a `constants=` parameter is an additive offset, so MAP would
    # silently degenerate to MLE (#166).
    model_c = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2; prior = Normal(0.0, 1.0))
            b = RealNumber(0.2)
        end

        @formulas begin
            y ~ Normal(a + b, 0.3)
        end
    end
    dm_c = DataModel(model_c, df; primary_id = :ID, time_col = :t)
    @test_throws ErrorException fit_model(dm_c, NoLimits.MAP(); constants = (a = 0.3,))
    @test fit_model(dm_c, NoLimits.MAP()) isa FitResult
    # the literal 0.3 would promote a Float32 likelihood (#412)
    @test_throws r"Float32 literal" fit_model(dm_c, NoLimits.MAP(); precision = Float32)

    # Priors implied only by finite bounds: MAP runs, with a warning (#468).
    fe_b = @fixedEffects begin
        a = RealNumber(0.5; lower = 0.0, upper = 5.0)
        σ = RealNumber(0.3, scale = :log)
    end
    @test NoLimits._map_only_bound_priors(fe_b, NamedTuple())
    fe_p = @fixedEffects begin
        a = RealNumber(0.5; lower = 0.0, upper = 5.0, prior = Normal(0.0, 1.0))
    end
    @test !NoLimits._map_only_bound_priors(fe_p, NamedTuple())
    @test !NoLimits._map_only_bound_priors(fe_b, (a = 1.0,))
end

@testset "MAP with a matrix-variate prior on RealDiagonalMatrix" begin
    # The diagonal is stored as a vector; Wishart's logpdf needs the n x n form (#168).
    model = @Model begin
        @fixedEffects begin
            Σ = RealDiagonalMatrix(
                [1.0, 1.0];
                prior = Wishart(4.0, Matrix{Float64}(I, 2, 2))
            )
            a = RealNumber(1.0; prior = Normal(0.0, 1.0))
        end

        @covariates begin
            t = Covariate()
        end

        @formulas begin
            y ~ Normal(a, 0.5)
        end
    end

    df = DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [1.0, 1.05])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MAP(; optim_kwargs = (; maxiters = 5)))
    @test isfinite(NoLimits.get_objective(res))
    # RealDiagonalMatrix is on the Float32 block list (#412); the literal 0.5 in @formulas is not
    @test eltype(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(NoLimits._float32_data_model(dm))))) === Float32
    @test_throws r"Float32 literal" fit_model(dm, NoLimits.MAP(; optim_kwargs = (; maxiters = 5)); precision = Float32)
end

@testset "MAP non-normal Bernoulli outcome" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1, prior = Normal(0.0, 1.0))
            b = RealNumber(0.2, prior = Normal(0.0, 1.0))
        end

        @formulas begin
            p = logistic(a + b * z)
            y ~ Bernoulli(p)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        z = [0.1, 0.2, -0.1, 0.0, 0.3, 0.4],
        y = [0, 1, 0, 0, 1, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MAP())

    @test res isa FitResult
    θu = NoLimits.get_params(res; scale = :untransformed)
end

# ── Mini-batching over individuals (#281) ────────────────────────────────────
# Constructor/API coverage for MAP lives in the shared loop in estimation_mle_tests.jl.
using ComponentArrays
import Optimisers
using Random: MersenneTwister

struct _MAPFixedSched
    sel::Vector{Int}
end
(s::_MAPFixedSched)(nbatches::Int, iter::Int, rng) = s.sel

@testset "MAP mini-batching (#281)" begin
    NL = NoLimits
    dm = fx_nore_prior_dm()
    fe = NL.get_fixed(NL.get_model(dm))
    n_ind = length(NL.get_individuals(dm))
    _ser = NoLimits.EnsembleSerial()

    @testset ":all is unchanged" begin
        r1 = fit_model(dm, NL.MAP(; optim_kwargs = (maxiters = 3,)); serialization = _ser)
        r2 = fit_model(
            dm, NL.MiniBatch(NL.MAP(; optim_kwargs = (maxiters = 3,)); schedule = :all);
            serialization = _ser
        )
        @test get_objective(r1) == get_objective(r2)
        @test NL.get_params(r1; scale = :transformed) ==
            NL.get_params(r2; scale = :transformed)
    end

    # The prior and the penalty are global terms: neither is scaled by the minibatch
    # factor, and the reported objective is the full-data one.
    @testset "final objective keeps prior and penalty unscaled" begin
        penalty = (; a = 100.0)
        res = fit_model(
            dm,
            NL.MiniBatch(
                NL.MAP(); schedule = _MAPFixedSched([1, 3]),
                optimizer = Optimisers.Adam(0.05), optim_kwargs = (maxiters = 5,)
            );
            penalty = penalty, serialization = _ser, rng = MersenneTwister(2)
        )
        θ̂ = NL.get_params(res; scale = :untransformed)
        expected = -NL.loglikelihood(dm, θ̂, ComponentArray(); serialization = _ser) +
            NL._penalty_value(θ̂, penalty) - NL.logprior(fe, θ̂)
        @test get_objective(res) ≈ expected
    end

    # Same check on the optimizer's own objective: prior and penalty enter once, unscaled.
    @testset "optimizer objective keeps global terms unscaled" begin
        penalty = (; a = 100.0)
        res0 = fit_model(
            dm,
            NL.MiniBatch(
                NL.MAP(); schedule = _MAPFixedSched([1, 3]),
                optimizer = Optimisers.Adam(0.0), optim_kwargs = (maxiters = 1,)
            );
            penalty = penalty, serialization = _ser, rng = MersenneTwister(2)
        )
        θ00 = NL.get_θ0_untransformed(dm)
        expected_sub = (n_ind / 2) * (
            -NL._loglikelihood_indices(
                dm, θ00, ComponentArray(), [1, 3]; serialization = _ser
            )
        ) + NL._penalty_value(θ00, penalty) - NL.logprior(fe, θ00)
        @test NL.get_result(res0).solution.objective ≈ expected_sub rtol = 1.0e-12
    end

    @testset "reproducible given the same rng" begin
        mk() = fit_model(
            dm,
            NL.MiniBatch(
                NL.MAP(); schedule = 2, optimizer = Optimisers.Adam(0.05),
                optim_kwargs = (maxiters = 3,)
            );
            serialization = _ser, rng = MersenneTwister(7)
        )
        @test NL.get_params(mk(); scale = :transformed) ==
            NL.get_params(mk(); scale = :transformed)
    end
end

# #525: the support of a prior is part of the optimizer box, so a posterior mode on its
# edge is found without declared bounds (the unconstrained search stopped short of it).
@testset "MAP finds a mode on the edge of the prior support (#525)" begin
    model = @Model begin
        @fixedEffects begin
            m = RealNumber(0.5; prior = Uniform(0.0, 2.0))
            σ = RealNumber(1.0; scale = :log, prior = Uniform(0.1, 3.0))
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(m, σ)
        end
    end
    rng = MersenneTwister(4242)
    df = DataFrame(ID = repeat(1:6, inner = 3), t = repeat([0.0, 1.0, 2.0], 6))
    df.y = 3.0 .+ 0.8 .* randn(rng, nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    σ_ref = sqrt(sum(abs2, df.y .- 2.0) / nrow(df))
    for method in (NoLimits.MAP(), NoLimits.MAP(; precondition = false))
        res = fit_model(dm, method; serialization = NoLimits.EnsembleSerial())
        θ = NoLimits.get_params(res; scale = :untransformed)
        @test isapprox(θ.m, 2.0; atol = 1.0e-6)
        @test isapprox(θ.σ, σ_ref; rtol = 1.0e-5)
        @test NoLimits.get_converged(res)
    end
    fe = NoLimits.get_fixed(model)
    lo, hi = NoLimits._prior_support_bounds_t(fe, [:m, :σ])
    @test lo ≈ [0.0, log(0.1)] && hi ≈ [2.0, log(3.0)]

    # exp(log(3.0)) > 3.0, but σ = 3 is in the support: as a constant, as the start and as the
    # mode of an optimizer that evaluates its bounds
    res = fit_model(dm, NoLimits.MAP(); constants = (; σ = 3.0))
    @test NoLimits.get_params(res; scale = :untransformed).m ≈ 2.0 atol = 1.0e-6
    df8 = copy(df)
    df8.y = 3.0 .+ 8.0 .* randn(rng, nrow(df))
    dm8 = DataModel(model, df8; primary_id = :ID, time_col = :t)
    ref = -sum(logpdf.(Normal(clamp(mean(df8.y), 0.0, 2.0), 3.0), df8.y)) + log(2.0) + log(2.9)
    for (method, σ0) in ((NoLimits.MAP(), 3.0), (NoLimits.MAP(; optimizer = OptimizationNLopt.NLopt.LN_BOBYQA()), 1.0))
        res = fit_model(dm8, method; theta_0_untransformed = (; m = 0.5, σ = σ0))
        @test NoLimits.get_objective(res) ≈ ref rtol = 1.0e-5
    end
    @test_throws r"MAP: Newton" fit_model(
        dm, NoLimits.MAP(; optimizer = NoLimits.OptimizationOptimJL.Newton())
    )
    # #564: lb/ub outside the prior support is an empty box.
    @test_throws r"MAP: the bounds \[3\.0, 4\.0\].*`m`.*support \[0\.0, 2\.0\]" fit_model(
        dm, NoLimits.MAP(; lb = (; m = 3.0), ub = (; m = 4.0))
    )

    # #564: under ignore_model_bounds the prior support stays the box, also where it
    # equals or lies outside the declared bounds.
    model_b = @Model begin
        @fixedEffects begin
            m = RealNumber(0.5; lower = 0.0, upper = 2.0, prior = Uniform(0.0, 2.0))
            σ = RealNumber(1.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(m, σ)
        end
    end
    dm_b = DataModel(model_b, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm_b, NoLimits.MAP(; ignore_model_bounds = true); serialization = NoLimits.EnsembleSerial())
    θ = NoLimits.get_params(res; scale = :untransformed)
    @test isapprox(θ.m, 2.0; atol = 1.0e-6)
    @test isapprox(θ.σ, σ_ref; rtol = 1.0e-5)
    @test NoLimits.get_converged(res)
    fe_s = @fixedEffects begin
        a = RealNumber(1.0; lower = 0.5, upper = 2.0)
        b = RealNumber(1.0; lower = 0.5, upper = 2.0, prior = Uniform(0.1, 2.5))
        c = RealNumber(1.0; scale = :log, upper = 2.0, prior = Uniform(0.5, 2.0))
    end
    lo, hi = NoLimits._prior_support_bounds_t(fe_s, [:a, :b, :c])
    @test lo == [-Inf, -Inf, log(0.5)] && hi == [Inf, Inf, Inf]
    lo, hi = NoLimits._prior_support_bounds_t(fe_s, [:a, :b, :c]; ignore_model_bounds = true)
    @test lo ≈ [0.5, 0.1, log(0.5)] && hi ≈ [2.0, 2.5, log(2.0)]

    # The unbounded-density warning checks the box edges, including prior-support edges.
    fe_w = @fixedEffects begin
        p = RealNumber(0.5; prior = Beta(0.5, 0.5))
        q = RealNumber(0.5; lower = 0.2, upper = 0.8, prior = Beta(0.5, 0.5))
    end
    @test_logs (:warn, r"Parameter p: .*lower bound 0\.0") (:warn, r"Parameter p: .*upper bound 1\.0") NoLimits._warn_unbounded_prior_at_bounds(fe_w)
    @test_logs (:warn, r"Parameter p") (:warn, r"Parameter p") (:warn, r"Parameter q") (:warn, r"Parameter q") NoLimits._warn_unbounded_prior_at_bounds(fe_w; ignore_model_bounds = true)
    # Under ignore_model_bounds the implied Uniform(lower, upper) prior keeps the box, so the
    # Newton advice does not point to ignore_model_bounds.
    @test_throws r"MAP: Newton.*stays a bound under ignore_model_bounds" fit_model(
        dm_b, NoLimits.MAP(; optimizer = NoLimits.OptimizationOptimJL.Newton())
    )

    # #564: the univariate element priors of a RealVector bound each coordinate.
    model_v = @Model begin
        @fixedEffects begin
            a = RealVector([0.5, 0.5]; prior = [Uniform(0.0, 1.0), Uniform(-10.0, 10.0)])
            σ = RealNumber(1.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a[1] + a[2] * t, σ)
        end
    end
    dfv = DataFrame(ID = repeat(1:6, inner = 4), t = repeat([0.0, 1.0, 2.0, 3.0], 6))
    dfv.y = 1.3 .+ 0.4 .* dfv.t .+ 0.3 .* randn(MersenneTwister(4), nrow(dfv))
    dm_v = DataModel(model_v, dfv; primary_id = :ID, time_col = :t)
    a2 = sum(dfv.t .* (dfv.y .- 1.0)) / sum(abs2, dfv.t)   # a[1] on the edge 1
    σv = sqrt(sum(abs2, dfv.y .- 1.0 .- a2 .* dfv.t) / nrow(dfv))
    res = fit_model(dm_v, NoLimits.MAP(); serialization = NoLimits.EnsembleSerial())
    θ = NoLimits.get_params(res; scale = :untransformed)
    @test isapprox(θ.a, [1.0, a2]; atol = 1.0e-5)
    @test isapprox(θ.σ, σv; rtol = 1.0e-5)
    @test NoLimits.get_converged(res)
    @test_throws r"MAP: the bounds \[2\.0, 3\.0\].*support \[0\.0, 1\.0\]" fit_model(
        dm_v, NoLimits.MAP(; lb = (; a = [2.0, -5.0]), ub = (; a = [3.0, 5.0]))
    )
    fe_v = @fixedEffects begin
        b = RealVector([0.5, 0.5]; scale = [:identity, :log], prior = product_distribution([truncated(Normal(0.5, 2.0), 0.0, 1.0), Uniform(0.5, 2.0)]))
        c = RealVector([0.5, 0.0]; lower = [0.0, -Inf], upper = [1.0, Inf])
        d = RealVector([0.5, 0.5]; prior = MvNormal(zeros(2), I))
    end
    lo, hi = NoLimits._prior_support_bounds_t(fe_v, [:b, :c, :d])
    @test all(lo .≈ [0.0, log(0.5), -Inf, -Inf, -Inf, -Inf]) && all(hi .≈ [1.0, log(2.0), Inf, Inf, Inf, Inf])
    # declared bounds with the implied product prior (Uniform, Flat) under the flag
    lo, hi = NoLimits._prior_support_bounds_t(fe_v, [:b, :c, :d]; ignore_model_bounds = true)
    @test all(lo .≈ [0.0, log(0.5), 0.0, -Inf, -Inf, -Inf]) && all(hi .≈ [1.0, log(2.0), 1.0, Inf, Inf, Inf])
    θt = NoLimits.get_θ0_transformed(fe_v)
    θt.b .= [1.0, log(0.5)]
    @test NoLimits._prior_edge_estimates(fe_v, [:b, :c, :d], θt, θt) ==
        [(Symbol("b[1]"), "upper", 1.0), (Symbol("b[2]"), "lower", 0.5)]
end

@testset "EM-MAP: prior term at a bound, scale step inside the prior support" begin
    fe = @fixedEffects begin
        a = RealNumber(0.0, prior = Normal(0.0, 1.0))
        σ = RealNumber(1.0, scale = :log, lower = 1.0e-3, upper = 10.0)
    end
    θ = NoLimits.get_θ0_untransformed(fe)
    θ.σ = nextfloat(10.0)        # its upper bound after the log/exp round trip
    @test NoLimits._em_map_term("SAEMMAP", fe, NamedTuple())(θ) ≈ -logpdf(Normal(), 0.0)
    notes = NoLimits._em_map_notes(NoLimits.SAEMMAP(), fe, θ, NamedTuple())
    @test notes.log_prior ≈ logpdf(Normal(), 0.0) - log(10.0 - 1.0e-3)

    # the scale step keeps ω inside the support of its prior
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0, prior = Normal(0.0, 10.0))
            ω = RealNumber(0.45, scale = :log, prior = Uniform(0.0, 0.5))
            σ = RealNumber(0.5, scale = :log)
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
    z = quantile.(Normal(), ((1:20) .- 0.5) ./ 20)
    df = DataFrame(ID = repeat(1:20; inner = 4), t = repeat(1.0:4.0, 20))
    df.y = 1.0 .+ z[df.ID] .+ 0.5 .* repeat([1.0, -1.0], 40)
    res = fit_model(DataModel(model, df; primary_id = :ID, time_col = :t), NoLimits.SAEMMAP(; progress = false); rng = Xoshiro(1))
    @test NoLimits.get_params(res; scale = :untransformed).ω <= 0.5
    @test isfinite(NoLimits.get_notes(res).log_prior)
end
