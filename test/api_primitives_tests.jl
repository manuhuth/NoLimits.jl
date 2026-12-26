using Test
using NoLimits
using JLD2
using DataFrames
using Distributions
using ComponentArrays
using ForwardDiff
using FiniteDifferences
using LinearAlgebra
using Random
using Turing
using Optimization
using OptimizationOptimJL

# Method-developer API primitives (src/estimation/dev_api.jl) plus the Phase 0/1
# public renames. Reuses the shared fixtures; asserts each public primitive equals
# the internal it wraps (bit-identical where a pure cover) and the density identities.

# Extension-seam demo: a one-method custom curvature (diagonal of the exact Hessian).
struct APITestDiagCurvature <: NoLimits.AbstractCurvature end
function NoLimits.inner_curvature(
        ::APITestDiagCurvature, dm, batch, θ, b, cc, cache, ws;
        ctx = "", tctx = nothing
    )
    H = NoLimits.inner_curvature(
        NoLimits.ExactHessianCurvature(), dm, batch, θ, b, cc,
        cache, ws; ctx = ctx, tctx = tctx
    )
    return Matrix(Diagonal(diag(H)))
end

# Protocol demo (plan Skeleton B): a new fixed-effects method defined only by delegating
# to `fit_fixed_effects` with a ridge `objective_term`.
struct RidgeMLE{O, K, A, L, U} <: NoLimits.FittingMethod
    λ::Float64
    optimizer::O
    optim_kwargs::K
    adtype::A
    lb::L
    ub::U
    ignore_model_bounds::Bool
end
function RidgeMLE(;
        λ = 1.0, optimizer = OptimizationOptimJL.LBFGS(), optim_kwargs = (;),
        adtype = Optimization.AutoForwardDiff(), lb = nothing, ub = nothing,
        ignore_model_bounds = false
    )
    return RidgeMLE(λ, optimizer, optim_kwargs, adtype, lb, ub, ignore_model_bounds)
end
function NoLimits.fit_method(
        dm, m::RidgeMLE, args...; constants = NamedTuple(),
        penalty = NamedTuple(), extra_objective = nothing, ode_args = (),
        ode_kwargs = NamedTuple(), serialization = NoLimits.EnsembleSerial(),
        rng = Random.default_rng(), theta_0_untransformed = nothing,
        store_data_model = true
    )
    ridge = θu -> m.λ * sum(abs2, θu)
    return NoLimits.fit_fixed_effects(
        dm, m;
        objective_term = NoLimits._combine_add_terms(ridge, extra_objective),
        constants = constants, penalty = penalty, ode_args = ode_args,
        ode_kwargs = ode_kwargs, serialization = serialization,
        theta_0_untransformed = theta_0_untransformed, store_data_model = store_data_model,
        fit_args = args
    )
end

# Protocol demo (plan Skeleton A): a new marginal-RE method = a custom curvature plugged
# into `fit_laplace_family`. Reuses the diagonal curvature above; the result is a
# `FrequentistREResult`, so it is first-class across get_random_effects / get_loglikelihood.
struct APITestDiagonalLaplace <: NoLimits.FittingMethod
    base::NoLimits.Laplace
end
APITestDiagonalLaplace(; kwargs...) = APITestDiagonalLaplace(NoLimits.Laplace(; kwargs...))
function NoLimits.fit_method(
        dm, m::APITestDiagonalLaplace, args...; constants = NamedTuple(),
        constants_re = NamedTuple(), penalty = NamedTuple(), extra_objective = nothing,
        ode_args = (), ode_kwargs = NamedTuple(), serialization = NoLimits.EnsembleThreads(),
        rng = Random.default_rng(), theta_0_untransformed = nothing, store_data_model = true
    )
    fit_kwargs = (;
        constants, constants_re, penalty, ode_args, ode_kwargs, serialization,
        rng, theta_0_untransformed, store_data_model,
    )
    return NoLimits.fit_laplace_family(
        dm, m.base, APITestDiagCurvature(), args, fit_kwargs,
        _ -> nothing; nan_recovery = m.base.nan_recovery, allow_bbo = true,
        constants = constants, constants_re = constants_re, penalty = penalty,
        ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization,
        rng = rng, theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model, extra_objective = extra_objective
    )
end

# Protocol demo (Skeleton C): a bespoke iterative estimator that keeps its OWN method type,
# packages the result with `build_fit_result`, and opts into Wald UQ via `uq_family`.
struct APITestClosedFormEM <: NoLimits.FittingMethod
    n_iter::Int
end
APITestClosedFormEM(; n_iter = 5) = APITestClosedFormEM(n_iter)
NoLimits.uq_family(::APITestClosedFormEM) = :wald_re
function NoLimits.fit_method(
        dm, m::APITestClosedFormEM, args...;
        constants_re = NamedTuple(), store_data_model = true,
        theta_0_untransformed = nothing, kwargs...
    )
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    inv_transform = NoLimits.get_inverse_transform(fe)
    # honour Multistart / pooled_init starts (the theta_0_untransformed contract)
    θ = theta_0_untransformed === nothing ? NoLimits.get_θ0_untransformed(fe) :
        copy(theta_0_untransformed)
    θt0 = NoLimits.get_transform(fe)(θ)
    _, batches, cc = NoLimits.build_re_batch_infos(dm, constants_re)
    cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
    obj = 0.0
    for _ in 1:(m.n_iter)
        modes = NoLimits.empirical_bayes(dm, θ)
        covs = NoLimits.empirical_bayes_covariance(dm, θ, modes)
        function negQ(θt_vec, _)
            θn = NoLimits.symmetrize_psd_parameters(
                dm,
                inv_transform(ComponentArray(θt_vec, getaxes(θt0)))
            )
            acc = zero(eltype(θt_vec))
            for bi in eachindex(batches)
                mb, Σ = modes[bi], covs[bi]
                Σ === nothing && continue
                jl = NoLimits.complete_data_loglikelihood(
                    dm, batches[bi], θn, mb;
                    const_cache = cc, cache = cache
                )
                H = NoLimits.complete_data_loglikelihood_hessian(
                    dm, batches[bi], θn, mb;
                    const_cache = cc, cache = cache
                )
                acc += jl + 0.5 * tr(Σ * H)
            end
            return -acc
        end
        prob = OptimizationProblem(
            OptimizationFunction(negQ, Optimization.AutoForwardDiff()),
            collect(NoLimits.get_transform(fe)(θ))
        )
        sol = Optimization.solve(prob, OptimizationOptimJL.LBFGS(); maxiters = 30)
        θ = inv_transform(ComponentArray(sol.u, getaxes(θt0)))
        obj = -negQ(collect(NoLimits.get_transform(fe)(θ)), nothing)
    end
    return build_fit_result(
        dm, m, θ; kind = :frequentist_re, objective = obj,
        iterations = m.n_iter,
        eb_modes = NoLimits.empirical_bayes(dm, θ; constants_re = constants_re),
        store_data_model = store_data_model, fit_args = args
    )
end

# Protocol demo (Skeleton D): a custom Bayesian estimator that keeps its own method type and
# packages a posterior chain via the chain method of build_fit_result.
struct APITestBayes <: NoLimits.FittingMethod end

# Rebuild `df` with its individuals reordered by `perm` AND relabelled to strings, so a
# quantity that keys off row position instead of identity cannot come out unchanged.
function permute_relabel_ids(df::DataFrame, perm::Vector{Int}; prefix::String = "P")
    ids = unique(df.ID)
    subs = [
        let sub = df[df.ID .== ids[p], :]
                sub.ID = fill("$(prefix)$(j)", nrow(sub))
                sub
        end
            for (j, p) in enumerate(perm)
    ]
    return reduce(vcat, subs)
end

@testset "dev-API primitives" begin
    @testset "public names alias the internals (===)" begin
        @test NoLimits.symmetrize_psd_parameters === NoLimits._symmetrize_psd_params
        @test NoLimits.apply_constants! === NoLimits._apply_constants!
        @test NoLimits.penalty_value === NoLimits._penalty_value
        @test NoLimits.free_parameter_indices === NoLimits._free_idx
        @test NoLimits.merge_free_parameters === NoLimits._merge_free_into_full
        @test NoLimits.resolve_optimizer_bounds === NoLimits._resolve_optim_bounds
        @test NoLimits.build_re_batch_infos === NoLimits._build_re_batch_infos
        @test NoLimits.random_effect_value === NoLimits._re_value_from_b
        @test NoLimits.build_eta_individual === NoLimits._build_eta_ind
        @test NoLimits.eta_from_modes === NoLimits._eta_from_eb
        @test NoLimits.build_likelihood_cache === NoLimits.build_ll_cache
        @test NoLimits.build_batch_theta_context === NoLimits._build_theta_ctx
        @test NoLimits.LikelihoodCache === NoLimits._LLCache
        @test NoLimits.RELevelInfo === NoLimits._REInfo
        @test NoLimits.BatchThetaContext === NoLimits._LaplaceThetaCtx
    end

    @testset "batching currency + density kernels (scalar RE)" begin
        dm = fx_re_dm()
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
        @test !isempty(infos)
        batch = infos[1]
        @test NoLimits.get_batch_re_dim(batch) >= 1
        @test length(NoLimits.get_batch_individuals(batch)) >= 1
        li = NoLimits.get_batch_re_info(batch)[1]
        @test length(NoLimits.get_re_levels(li)) == length(NoLimits.get_re_ranges(li))

        b = fill(0.3, NoLimits.get_batch_re_dim(batch))
        # batch joint is a pure cover of _laplace_logf_batch -> bit-identical
        @test NoLimits.complete_data_loglikelihood(
            dm, batch, θ, b; const_cache = cc, cache = cache
        ) ===
            NoLimits._laplace_logf_batch(dm, batch, θ, b, cc, cache)
        # joint == conditional + re_logprior
        j = NoLimits.complete_data_loglikelihood(
            dm, batch, θ, b; const_cache = cc, cache = cache
        )
        cll = NoLimits.conditional_loglikelihood(
            dm, batch, θ, b; const_cache = cc, cache = cache
        )
        rlp = NoLimits.re_logprior(dm, batch, θ, b; const_cache = cc, cache = cache)
        @test j ≈ cll + rlp atol = 1.0e-10
        # ∇_b: ForwardDiff cover vs finite differences
        g = NoLimits.complete_data_loglikelihood_gradient(
            dm, batch, θ, b; const_cache = cc, cache = cache
        )
        gfd = FiniteDifferences.grad(
            central_fdm(5, 1),
            bb -> NoLimits.complete_data_loglikelihood(
                dm, batch, θ, bb; const_cache = cc, cache = cache
            ),
            b
        )[1]
        @test g ≈ gfd atol = 1.0e-6
        # the per-batch covers and population marginals infer a concrete return type
        @test (@inferred NoLimits.complete_data_loglikelihood_gradient(dm, batch, θ, b; const_cache = cc, cache = cache)) == g
        @test (@inferred NoLimits.ghq_marginal(dm, θ, batch; level = 2, const_cache = cc, cache = cache)) isa Float64
        @test (@inferred NoLimits.laplace_marginal_gradient(dm, θ, batch, b; const_cache = cc, cache = cache))[1] isa Float64
        @test (@inferred NoLimits._ghq_batch_ll(dm, batch, θ, cc, cache, 2)) isa Float64
        @test (@inferred NoLimits.ghq_marginal(dm, θ; level = 2)) isa Float64
        @test (@inferred NoLimits.laplace_marginal(dm, θ)) isa Float64
        @test (@inferred NoLimits.laplace_marginal(dm, θ, batch, b; const_cache = cc, cache = cache)) isa Float64
        @test (@inferred Nothing NoLimits.empirical_bayes_covariance(dm, θ, batch, b; const_cache = cc, cache = cache)) isa Matrix{Float64}
        @test (@inferred NoLimits.empirical_bayes(dm, θ)) isa Vector{Vector{Float64}}
        ctx = build_fit_context(dm)
        @test (@inferred empirical_bayes(ctx, θ)) isa Vector{Vector{Float64}}
        @test (@inferred laplace_marginal(ctx, θ)) === NoLimits.laplace_marginal(dm, θ)
        @test (@inferred ghq_marginal(ctx, θ; level = 2)) === NoLimits.ghq_marginal(dm, θ; level = 2)
        # the gradient's axes depend on `free_names`, so only the value and the data are concrete
        dr = NoLimits.sample_random_effect_draws(dm, θ; n_samples = 5, rng = Random.MersenneTwister(4))
        q_data(args...; kw...) = (r = NoLimits.mcem_q_objective_and_gradient(dm, θ, args...; kw...); (r[1], getfield(r[2], :data)))
        for part in (:q1, :q2), scale in (:transformed, :untransformed), d in (dr, convert(Vector{NoLimits.RandomEffectPosteriorSample}, dr))
            @test (@inferred q_data(d; part, scale)) isa Tuple{Float64, Vector{Float64}}
            @test (@inferred q_data(d, 1; part, scale, free_names = [:ω])) isa Tuple{Float64, Vector{Float64}}
        end
        @test isempty((@inferred q_data(dr; free_names = Symbol[]))[2])
        # ∇²_b: pure cover -> bit-identical, symmetric
        H = NoLimits.complete_data_loglikelihood_hessian(
            dm, batch, θ, b; const_cache = cc, cache = cache
        )
        @test H == NoLimits._laplace_hessian_b(dm, batch, θ, b, cc, cache, nothing, 1)
        @test H ≈ transpose(H)
        # population conditional is loglikelihood
        η_vec = NoLimits.eta_from_modes(
            dm, infos, [zeros(NoLimits.get_batch_re_dim(bi)) for bi in infos], cc, θ
        )
        @test NoLimits.conditional_loglikelihood(dm, θ, η_vec) ===
            NoLimits.loglikelihood(dm, θ, η_vec)
    end

    @testset "crossed design (ID x SITE) exercises n_b > 1" begin
        dm = fx_mg_dm()
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
        batch = argmax(NoLimits.get_batch_re_dim, infos)
        @test NoLimits.get_batch_re_dim(batch) >= 2
        b = fill(0.2, NoLimits.get_batch_re_dim(batch))
        j = NoLimits.complete_data_loglikelihood(
            dm, batch, θ, b; const_cache = cc, cache = cache
        )
        cll = NoLimits.conditional_loglikelihood(
            dm, batch, θ, b; const_cache = cc, cache = cache
        )
        rlp = NoLimits.re_logprior(dm, batch, θ, b; const_cache = cc, cache = cache)
        @test j ≈ cll + rlp atol = 1.0e-10
        g = NoLimits.complete_data_loglikelihood_gradient(
            dm, batch, θ, b; const_cache = cc, cache = cache
        )
        gfd = FiniteDifferences.grad(
            central_fdm(5, 1),
            bb -> NoLimits.complete_data_loglikelihood(
                dm, batch, θ, bb; const_cache = cc, cache = cache
            ),
            b
        )[1]
        @test g ≈ gfd atol = 1.0e-6
        # a level pinned by constants_re is conditioned on: Σ re_logprior over the batches
        # is the density of the 5 free levels (4 IDs, site B) only (#480)
        _, infos_c, cc_c = NoLimits.build_re_batch_infos(dm, (; η_site = Dict(:A => 0.3)))
        rlp_c = sum(
            NoLimits.re_logprior(
                    dm, bi, θ, fill(0.2, NoLimits.get_batch_re_dim(bi));
                    const_cache = cc_c, cache = cache
                ) for bi in infos_c
        )
        @test rlp_c ≈ 5 * logpdf(Normal(0.0, 1.0), 0.2) atol = 1.0e-12

        # argument checks of the public covers (#533): a wrong-length b was truncated or
        # raised a raw BoundsError, other invalid arguments raw internal errors
        n_b = NoLimits.get_batch_re_dim(batch)
        kw = (; const_cache = cc, cache = cache)
        for bad in ([b; 9.0], b[1:(end - 1)])
            msg = "the random-effect vector has length $(length(bad)); the batch has get_batch_re_dim(batch) = $(n_b)"
            for f in (
                    NoLimits.complete_data_loglikelihood, NoLimits.conditional_loglikelihood,
                    NoLimits.re_logprior, NoLimits.complete_data_loglikelihood_gradient,
                    NoLimits.complete_data_loglikelihood_hessian,
                )
                @test_throws msg f(dm, batch, θ, bad; kw...)
            end
            @test_throws DimensionMismatch NoLimits.laplace_marginal(dm, θ, batch, bad; kw...)
            @test_throws DimensionMismatch NoLimits.laplace_marginal_gradient(dm, θ, batch, bad; kw...)
            @test_throws DimensionMismatch NoLimits.empirical_bayes_covariance(dm, θ, batch, bad; kw...)
            @test_throws DimensionMismatch NoLimits.sample_random_effect_draws(
                dm, θ, batch, bad; const_cache = cc, n_samples = 4, rng = Xoshiro(1)
            )
        end
        @test_throws "n_samples must be ≥ 1" NoLimits.sample_random_effect_draws(
            dm, θ, batch, b; const_cache = cc, n_samples = 0
        )
        n_ind = length(NoLimits.get_individuals(dm))
        η1 = (; η_id = 0.0, η_site = 0.0)
        for f in (NoLimits.conditional_loglikelihood, NoLimits.re_logprior, NoLimits.complete_data_loglikelihood)
            @test_throws "individual index $(n_ind + 1) is out of range 1:$(n_ind)" f(dm, n_ind + 1, θ, η1)
            @test_throws ArgumentError f(dm, 0, θ, η1)
        end
        @test_throws ArgumentError NoLimits.obs_distributions(dm, n_ind + 1, θ, η1)
        @test_throws ArgumentError NoLimits.solve_individual(dm, 0, θ, η1)
        @test_throws "batch index 0 is out of range" NoLimits.complete_data_loglikelihood(
            build_fit_context(dm), 0, θ, b
        )
        @test_throws "gradient scale must be" NoLimits.laplace_marginal_gradient(dm, θ; scale = "natural")
        # #590: draws laid out without the pin were read row by row against the pinned layout
        cre_s = (; η_site = Dict(:A => 0.3))
        dr = NoLimits.sample_random_effect_draws(dm, θ; n_samples = 4, rng = Xoshiro(1))
        @test_throws DimensionMismatch NoLimits.mcem_q_objective_and_gradient(dm, θ, dr; part = :q1, constants_re = cre_s)
        @test_throws DimensionMismatch NoLimits.saem_sufficient_statistics(dm, θ, dr; constants_re = cre_s)
        # #590: Dict keywords are accepted where the siblings accept them.
        cre_d = Dict(:η_site => Dict(:A => 0.3))
        @test NoLimits.empirical_bayes(dm, θ; constants_re = cre_d, ode_kwargs = Dict()) ==
            NoLimits.empirical_bayes(dm, θ; constants_re = cre_s)
        @test length(NoLimits.sample_random_effect_draws(dm, θ; n_samples = 4, constants_re = cre_d, rng = Xoshiro(1))) ==
            length(NoLimits.sample_random_effect_draws(dm, θ; n_samples = 4, constants_re = cre_s, rng = Xoshiro(1)))
        @test_throws DimensionMismatch NoLimits.mcem_q_objective_and_gradient(dm, θ, dr[1:(end - 1)]; part = :q1)
        @test_throws ArgumentError NoLimits.mcem_q_objective_and_gradient(dm, θ, dr, length(infos) + 1; part = :q1)
        @test_throws ArgumentError NoLimits.mcem_q_objective_and_gradient(dm, θ, dr; part = :q1, scale = :foo)
        @test_throws ArgumentError NoLimits.saem_sufficient_statistics(dm, θ, dr, 0)
        @test_throws r"supports only SAEM; the prior-aware SAEMMAP" NoLimits.saem_sufficient_statistics(dm, θ, dr; method = NoLimits.SAEMMAP())
        @test_throws DimensionMismatch NoLimits.empirical_bayes_covariance(dm, θ, fill(b, length(infos) + 1))
        @test NoLimits.laplace_marginal_gradient(dm, θ, batch, b; scale = "transformed", kw...)[2] ==
            NoLimits.laplace_marginal_gradient(dm, θ, batch, b; scale = :transformed, kw...)[2]
        for lev in (2.0, :fixed, 0, [3, 5], NamedTuple())
            @test_throws "`level` must be a positive integer" NoLimits.ghq_marginal(dm, θ; level = lev)
        end
        @test isfinite(NoLimits.ghq_marginal(dm, θ; level = :auto))
        @test_throws ArgumentError NoLimits.ghq_marginal(dm, θ, batch; level = 2.0, const_cache = cc)
        fe = NoLimits.get_fixed(NoLimits.get_model(dm))
        @test_throws "Unknown constant parameter bogus" NoLimits.free_parameter_layout(fe; constants = (; bogus = 1.0))
        lay = NoLimits.free_parameter_layout(fe)
        n_free = length(NoLimits.get_θ0_untransformed(fe))
        @test_throws "got $(n_free + 1) values for $(n_free) free parameter coordinates" NoLimits.resolve_fitted_parameters(
            lay, zeros(n_free + 1)
        )
        @test_throws DimensionMismatch NoLimits.resolve_fitted_parameters(lay, zeros(n_free - 1))
    end

    @testset "solve_individual + obs_distributions (ODE) reproduce the likelihood" begin
        dm = fx_ode_dm()
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
        η = ComponentArray(η = 0.1)
        sol = NoLimits.solve_individual(dm, 1, θ, η)
        @test sol !== nothing
        od = NoLimits.obs_distributions(dm, 1, θ, η)
        yv = NoLimits.get_obs(NoLimits.get_series(NoLimits.get_individuals(dm)[1])).y
        manual = sum(logpdf(od[i].y, yv[i]) for i in eachindex(od) if yv[i] !== missing)
        @test NoLimits.conditional_loglikelihood(dm, 1, θ, η) ≈ manual atol = 1.0e-9
    end

    @testset "hmm_filter_step! passes non-HMM through" begin
        d = Normal(0.0, 1.0)
        pr = Dict{Symbol, Any}()
        @test NoLimits.hmm_filter_step!(pr, :y, d, 0.5) === d
        @test isempty(pr)
    end

    @testset "empirical Bayes / posterior moments / Laplace marginal" begin
        dm = fx_re_dm()
        res = fx_laplace()
        θhat = NoLimits.get_params(res; scale = :untransformed)
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)

        @test NoLimits.EBEOptions() isa NoLimits.EBEOptions
        bstars = NoLimits.empirical_bayes(
            dm, θhat; serialization = NoLimits.EnsembleSerial()
        )
        @test length(bstars) == length(infos)
        # EB modes maximize the joint: ∇_b ≈ 0
        maxg = maximum(eachindex(infos)) do bi
            g = NoLimits.complete_data_loglikelihood_gradient(
                dm, infos[bi], θhat, bstars[bi]; const_cache = cc, cache = cache
            )
            isempty(g) ? 0.0 : maximum(abs, g)
        end
        @test maxg < 1.0e-6

        # empirical_bayes_covariance: Σ = (−H)⁻¹
        Σ1 = NoLimits.empirical_bayes_covariance(
            dm, θhat, infos[1], bstars[1]; const_cache = cc, cache = cache
        )
        H1 = NoLimits.complete_data_loglikelihood_hessian(
            dm, infos[1], θhat, bstars[1]; const_cache = cc, cache = cache
        )
        @test Σ1 ≈ transpose(Σ1)
        @test -H1 * Σ1 ≈ Matrix(I, size(Σ1)...) atol = 1.0e-6

        # laplace_marginal batch equals its assembly; pop reproduces −objective
        lm1 = NoLimits.laplace_marginal(
            dm, θhat, infos[1], bstars[1]; const_cache = cc, cache = cache
        )
        logf1 = NoLimits._laplace_logf_batch(dm, infos[1], θhat, bstars[1], cc, cache)
        ldn, _, _ = NoLimits._laplace_logdet_negH(
            dm, infos[1], θhat, bstars[1], cc, cache, nothing, 1
        )
        @test lm1 ==
            logf1 + (NoLimits.get_batch_re_dim(infos[1]) / 2) * log(2 * pi) - ldn / 2
        lmpop = NoLimits.laplace_marginal(
            dm, θhat; serialization = NoLimits.EnsembleSerial()
        )
        @test lmpop ≈ -NoLimits.get_objective(res) atol = 1.0e-3

        @test NoLimits.empirical_bayes(
            dm, θhat, 1; serialization = NoLimits.EnsembleSerial()
        ) isa ComponentArray
    end

    @testset "laplace_marginal_gradient" begin
        dm = fx_re_dm()
        ser = NoLimits.EnsembleSerial()
        fe = NoLimits.get_fixed(NoLimits.get_model(dm))
        ft = NoLimits.get_transform(fe)
        it = NoLimits.get_inverse_transform(fe)
        θ0 = NoLimits.get_θ0_untransformed(fe)
        lm(θ) = NoLimits.laplace_marginal(dm, θ; serialization = ser)
        lmg(θ; kw...) = NoLimits.laplace_marginal_gradient(dm, θ; serialization = ser, kw...)

        for s in (1.0, 0.75, 1.4)
            θ = ComponentArray(collect(θ0) .* s, getaxes(θ0))
            v, g = lmg(θ)
            @test v ≈ lm(θ) rtol = 1.0e-12
            # gradient entries correspond to θ's names/axes
            @test g isa ComponentArray
            @test getaxes(g) == getaxes(θ)
            @test propertynames(g) == propertynames(θ)

            # (1) natural-scale gradient vs central FD of laplace_marginal
            θt = ft(θ)
            _, gt = lmg(θ; scale = :transformed)
            @test getaxes(gt) == getaxes(θt)
            for k in propertynames(θ)
                h = 1.0e-5 * max(1.0, abs(getproperty(θ, k)))
                θp = copy(θ)
                θm = copy(θ)
                setproperty!(θp, k, getproperty(θ, k) + h)
                setproperty!(θm, k, getproperty(θ, k) - h)
                @test getproperty(g, k) ≈ (lm(θp) - lm(θm)) / (2h) rtol = 1.0e-5

                # transformed-scale gradient vs central FD in transformed coordinates
                ht = 1.0e-5 * max(1.0, abs(getproperty(θt, k)))
                θtp = copy(θt)
                θtm = copy(θt)
                setproperty!(θtp, k, getproperty(θt, k) + ht)
                setproperty!(θtm, k, getproperty(θt, k) - ht)
                @test getproperty(gt, k) ≈ (lm(it(θtp)) - lm(it(θtm))) / (2ht) rtol = 1.0e-5
            end

            # batch form: per-batch (value, gradient) pairs sum to the population pair
            bstars = NoLimits.empirical_bayes(dm, θ; serialization = ser)
            _, infos_g, cc_g = NoLimits.build_re_batch_infos(dm, NamedTuple())
            cache_g = NoLimits.build_likelihood_cache(dm; force_saveat = true)
            vs = 0.0
            gs = zero(g)
            for bi in eachindex(infos_g)
                vb, gb = NoLimits.laplace_marginal_gradient(
                    dm, θ, infos_g[bi], bstars[bi]; const_cache = cc_g, cache = cache_g
                )
                vs += vb
                gs .+= gb
            end
            @test vs ≈ v rtol = 1.0e-12
            @test gs ≈ g rtol = 1.0e-12
        end

        # ForwardDiff over the batch form at the supplied modes: their implicit derivative
        # db*/dθ makes the summed Jacobian that of the population gradient (FD, modes re-solved)
        let θ = θ0, ax = getaxes(θ0), x0 = collect(θ0)
            bstars = NoLimits.empirical_bayes(dm, θ; serialization = ser)
            _, infos_g, cc_g = NoLimits.build_re_batch_infos(dm, NamedTuple())
            cache_g = NoLimits.build_likelihood_cache(dm; force_saveat = true)
            gsum(x) = sum(
                collect(
                        NoLimits.laplace_marginal_gradient(
                            dm, ComponentArray(x, ax), infos_g[bi], bstars[bi];
                            const_cache = cc_g, cache = cache_g
                        )[2]
                    ) for bi in eachindex(infos_g)
            )
            J = ForwardDiff.jacobian(gsum, x0)
            Jfd = FiniteDifferences.jacobian(
                central_fdm(5, 1), x -> collect(lmg(ComponentArray(x, ax))[2]), x0
            )[1]
            @test J ≈ Jfd rtol = 1.0e-5
            @test norm(J - J') <= 1.0e-10 * norm(J)
        end

        # (2) additivity over disjoint-subject data models (the federation property)
        df = fx_re_df()
        model = fx_re_model()
        dm_a = DataModel(model, df[df.ID .<= 3, :]; primary_id = :ID, time_col = :t)
        dm_b = DataModel(model, df[df.ID .> 3, :]; primary_id = :ID, time_col = :t)
        va, ga = NoLimits.laplace_marginal_gradient(dm_a, θ0; serialization = ser)
        vb, gb = NoLimits.laplace_marginal_gradient(dm_b, θ0; serialization = ser)
        vp, gp = lmg(θ0)
        @test va + vb ≈ vp rtol = 1.0e-10
        @test ga .+ gb ≈ gp rtol = 1.0e-10

        # (3) at a converged Laplace optimum the gradient of the marginal vanishes
        res_c = fit_model(dm, NoLimits.Laplace(); serialization = ser)
        θc = NoLimits.get_params(res_c; scale = :untransformed)
        _, gc = lmg(θc; scale = :transformed)
        @test maximum(abs, gc) < 1.0e-4

        @test_throws ArgumentError lmg(θ0; scale = :nonsense)
    end

    # Issue #271: the method-dispatched joint value+gradient protocol. Each dispatch must
    # reproduce its own fit's gradient (near-zero at that fit's optimum) and its own scalar
    # cover's value.
    @testset "objective_and_gradient" begin
        og = NoLimits.objective_and_gradient
        ser = NoLimits.EnsembleSerial()
        dm = fx_re_dm()
        fe = NoLimits.get_fixed(NoLimits.get_model(dm))
        ft = NoLimits.get_transform(fe)
        it = NoLimits.get_inverse_transform(fe)
        θ0 = NoLimits.get_θ0_untransformed(fe)

        # Central FD of a scalar θ-function, per named component, on the given scale.
        function fd_check(f, θ, g; rtol = 1.0e-5)
            for k in propertynames(θ)
                h = 1.0e-5 * max(1.0, abs(getproperty(θ, k)))
                θp = copy(θ)
                θm = copy(θ)
                setproperty!(θp, k, getproperty(θ, k) + h)
                setproperty!(θm, k, getproperty(θ, k) - h)
                @test getproperty(g, k) ≈ (f(θp) - f(θm)) / (2h) rtol = rtol
            end
        end

        # EBEOptions equal to a method's inner mode solve (its multistart defaults match).
        ebe_of(m) = NoLimits.EBEOptions(;
            optimizer = m.inner.optimizer, optim_kwargs = m.inner.kwargs,
            adtype = m.inner.adtype,
            grad_tol = NoLimits._resolve_inner_options(m.inner, dm).grad_tol
        )

        @testset "Laplace / FOCEI forward to the analytic kernel" begin
            for m in (NoLimits.Laplace(), NoLimits.FOCEI())
                cur = m isa NoLimits.FOCEI ?
                    NoLimits.FisherInformationCurvature(m.interaction) :
                    NoLimits.ExactHessianCurvature()
                lm(θx) = NoLimits.laplace_marginal(
                    dm, θx; curvature = cur, serialization = ser, ebe_options = ebe_of(m)
                )
                for s in (1.0, 0.85)
                    θ = ComponentArray(collect(θ0) .* s, getaxes(θ0))
                    v, g = og(m, dm, θ; serialization = ser)
                    vk, gk = NoLimits.laplace_marginal_gradient(
                        dm, θ; curvature = cur, serialization = ser, ebe_options = ebe_of(m)
                    )
                    @test v == vk                       # thin cover over the #270 kernel
                    @test collect(g) == collect(gk)
                    @test v ≈ lm(θ) rtol = 1.0e-12      # value == the scalar cover
                    @test getaxes(g) == getaxes(θ)
                    fd_check(lm, θ, g)

                    θt = ft(θ)
                    _, gt = og(m, dm, θ; serialization = ser, scale = :transformed)
                    @test getaxes(gt) == getaxes(θt)
                    fd_check(θtx -> lm(it(θtx)), θt, gt)
                end
            end

            θ = θ0
            m = NoLimits.Laplace()
            v, g = og(m, dm, θ; serialization = ser)

            # batch pairs sum to the population pair (the federation property)
            bstars = NoLimits.empirical_bayes(dm, θ; serialization = ser, ebe_options = ebe_of(m))
            _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
            cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
            vs = 0.0
            gs = zero(g)
            for bi in eachindex(infos)
                vb, gb = og(
                    m, dm, θ, infos[bi], bstars[bi]; const_cache = cc, cache = cache
                )
                vs += vb
                gs .+= gb
            end
            @test vs ≈ v rtol = 1.0e-12
            @test gs ≈ g rtol = 1.0e-12

            # Hessian: FD over the analytic gradient. Symmetric by construction, and it must
            # agree with a higher-order independent FD rule to ~4 digits (the documented
            # tolerance for the FD-based Laplace/FOCEI Hessian).
            v3, g3, H = og(m, dm, θ; serialization = ser, hessian = true)
            @test v3 == v
            @test H ≈ H'
            grad_of_x = function (xv)
                _, gx = og(
                    m, dm, ComponentArray(xv, getaxes(θ)); serialization = ser
                )
                return collect(gx)
            end
            H_ref = FiniteDifferences.jacobian(
                FiniteDifferences.central_fdm(5, 1), grad_of_x, collect(θ)
            )[1]
            @test H ≈ (H_ref .+ H_ref') ./ 2 rtol = 1.0e-4

            # transformed-scale Hessian is the FD of the transformed-scale gradient
            _, _, Ht = og(
                m, dm, θ; serialization = ser, scale = :transformed, hessian = true
            )
            @test Ht ≈ Ht'
            @test size(Ht) == (length(θ), length(θ))

            # penalty is opt-in, and its analytic gradient matches the quadratic form
            vpen, gpen = og(
                m, dm, θ; serialization = ser, include_penalty = true,
                penalty = (; a = 10.0)
            )
            @test vpen ≈ v - 10.0 * θ.a^2 rtol = 1.0e-10
            @test gpen.a ≈ g.a - 20.0 * θ.a rtol = 1.0e-10
            @test gpen.σ == g.σ

            # gradient vanishes at the method's own optimum
            for mm in (NoLimits.Laplace(), NoLimits.FOCEI())
                res = fit_model(dm, mm; serialization = ser)
                _, gc = og(
                    mm, dm, NoLimits.get_params(res; scale = :untransformed);
                    serialization = ser, scale = :transformed
                )
                @test maximum(abs, gc) < 1.0e-4
            end
        end

        # The dev pair is the fit's own objective/gradient at a fixed θ: the method's inner
        # mode solve (not the EBEOptions() default) and the block-arrow path of a crossed
        # ID + SITE batch, which must agree with the dense path.
        @testset "Laplace / FOCEI equal the fit path" begin
            for dmx in (fx_mg_dm(), fx_ode_dm()), m in (NoLimits.Laplace(), NoLimits.FOCEI())
                θb = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dmx)))
                θ = ComponentArray(collect(θb) .* 0.9, getaxes(θb))
                _, infos, cc = NoLimits.build_re_batch_infos(dmx, NamedTuple())
                ll = NoLimits.build_likelihood_cache(dmx; force_saveat = true)
                hm = m isa NoLimits.FOCEI ?
                    NoLimits.FisherInformationCurvature(m.interaction) :
                    NoLimits.ExactHessianCurvature()
                function fit_path(dense)
                    ebe = NoLimits._init_laplace_eval_cache(length(infos), Float64)
                    dense && (
                        ebe.structures = (
                            infos, Union{Nothing, NoLimits._BAStructure}[nothing for _ in infos],
                        )
                    )
                    o, gr, _ = NoLimits._laplace_objective_and_grad(
                        dmx, infos, θ, cc, ll, ebe; inner = m.inner, hessian = m.hessian,
                        cache_opts = m.cache, multistart = m.multistart,
                        rng = Random.Xoshiro(1), serialization = ser, hmode = hm
                    )
                    return -o, -collect(gr)
                end
                v, g = og(m, dmx, θ; serialization = ser)
                vf, gf = fit_path(false)
                @test v ≈ vf rtol = 1.0e-10
                @test collect(g) ≈ gf rtol = 1.0e-8
                vd, gd = fit_path(true)
                @test v ≈ vd rtol = 1.0e-6
                @test collect(g) ≈ gd rtol = 1.0e-6
                vc, gc = og(m, build_fit_context(dmx), θ)
                @test vc ≈ vf rtol = 1.0e-10
                @test collect(gc) ≈ gf rtol = 1.0e-8
            end
            dmg = fx_mg_dm()
            _, infos_g, cc_g = NoLimits.build_re_batch_infos(dmg, NamedTuple())
            @test NoLimits._ba_structure(dmg, infos_g[1], cc_g) !== nothing
        end

        @testset "GHQuadrature differentiates the fit's adaptive centers" begin
            m = NoLimits.GHQuadrature(; level = 3)
            gm(θx) = NoLimits.ghq_marginal(dm, θx; level = 3)
            for s in (1.0, 0.85)
                θ = ComponentArray(collect(θ0) .* s, getaxes(θ0))
                v, g = og(m, dm, θ)
                @test v ≈ gm(θ) rtol = 1.0e-12
                @test getaxes(g) == getaxes(θ)
                # FD of `ghq_marginal` pins the convention: the adaptive centers and scale
                # move with θ, so the FD of the scalar cover and the AD gradient agree.
                fd_check(gm, θ, g)
                _, gt = og(m, dm, θ; scale = :transformed)
                fd_check(θtx -> gm(it(θtx)), ft(θ), gt)
            end

            # per-batch pairs sum to the population pair
            _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
            cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
            v, g = og(m, dm, θ0)
            vs = 0.0
            gs = zero(g)
            for bi in eachindex(infos)
                vb, gb = og(m, dm, θ0, infos[bi]; const_cache = cc, cache = cache)
                vs += vb
                gs .+= gb
            end
            @test vs ≈ v rtol = 1.0e-8
            @test gs ≈ g rtol = 1.0e-6

            # second-order ForwardDiff sweep
            v3, g3, H = og(m, dm, θ0; hessian = true)
            @test v3 ≈ v rtol = 1.0e-12
            @test H ≈ H'
            @test H ≈ ForwardDiff.hessian(
                xv -> NoLimits.ghq_marginal(
                    dm, ComponentArray(xv, getaxes(θ0)); level = 3
                ), collect(θ0)
            ) rtol = 1.0e-8

            res = fit_model(dm, m; serialization = ser)
            _, gc = og(
                m, dm, NoLimits.get_params(res; scale = :untransformed);
                scale = :transformed
            )
            @test maximum(abs, gc) < 1.0e-3
        end

        @testset "Pooled differentiates through η(θ)" begin
            m = NoLimits.Pooled()
            pv(θx) = og(m, dm, θx; serialization = ser)[1]
            for s in (1.0, 0.85)
                θ = ComponentArray(collect(θ0) .* s, getaxes(θ0))
                v, g = og(m, dm, θ; serialization = ser)
                @test isfinite(v)
                fd_check(pv, θ, g)
            end
            v3, g3, H = og(m, dm, θ0; serialization = ser, hessian = true)
            @test H ≈ H'

            # value bookkeeping: the pooled fit minimizes `-value`
            res = fit_model(dm, NoLimits.Pooled(); serialization = ser)
            θ̂ = NoLimits.get_params(res; scale = :untransformed)
            strat = NoLimits.get_result(res).strategies
            vo, go = og(
                m, dm, θ̂; serialization = ser, strategies = strat, scale = :transformed
            )
            @test vo ≈ -NoLimits.get_objective(res) rtol = 1.0e-8
            @test maximum(abs, go) < 1.0e-4
        end

        @testset "MLE / MAP sweep the (prior-augmented) log-likelihood" begin
            dmn = fx_nore_dm()
            fen = NoLimits.get_fixed(NoLimits.get_model(dmn))
            θn = NoLimits.get_θ0_untransformed(fen)
            ll(θx) = NoLimits.loglikelihood(
                dmn, θx, ComponentArray(); serialization = ser
            )
            v, g = og(NoLimits.MLE(), dmn, θn; serialization = ser)
            @test v ≈ ll(θn) rtol = 1.0e-12
            fd_check(ll, θn, g)
            v3, g3, H = og(NoLimits.MLE(), dmn, θn; serialization = ser, hessian = true)
            @test H ≈ H'
            @test H ≈ ForwardDiff.hessian(
                xv -> ll(ComponentArray(xv, getaxes(θn))), collect(θn)
            ) rtol = 1.0e-8

            # penalty is opt-in and enters the log-objective negatively
            vp, gp = og(
                NoLimits.MLE(), dmn, θn; serialization = ser,
                include_penalty = true, penalty = (; a = 10.0)
            )
            @test vp ≈ v - 10.0 * θn.a^2 rtol = 1.0e-10
            @test gp.a ≈ g.a - 20.0 * θn.a rtol = 1.0e-8

            # per-individual contributions sum to the population pair
            vs = 0.0
            gs = zero(g)
            for i in 1:length(NoLimits.get_individuals(dmn))
                vi, gi = og(NoLimits.MLE(), dmn, θn, i)
                vs += vi
                gs .+= gi
            end
            @test vs ≈ v rtol = 1.0e-10
            @test gs ≈ g rtol = 1.0e-8

            # Without random effects the marginal primitives integrate nothing: they return
            # the log-likelihood and its gradient, not 0.0 and a zero gradient.
            ctxn = build_fit_context(dmn)
            @test NoLimits.laplace_marginal(dmn, θn) ≈ v rtol = 1.0e-12
            @test NoLimits.ghq_marginal(dmn, θn) ≈ v rtol = 1.0e-12
            @test NoLimits.laplace_marginal(ctxn, θn) ≈ v rtol = 1.0e-12
            @test NoLimits.ghq_marginal(ctxn, θn) ≈ v rtol = 1.0e-12
            for (vm, gm) in (
                    NoLimits.laplace_marginal_gradient(dmn, θn),
                    NoLimits.laplace_marginal_gradient(ctxn, θn),
                    og(NoLimits.Laplace(), dmn, θn), og(NoLimits.FOCEI(), dmn, θn),
                    og(NoLimits.GHQuadrature(), dmn, θn),
                    og(NoLimits.Laplace(), ctxn, θn), og(NoLimits.GHQuadrature(), ctxn, θn),
                )
                @test vm ≈ v rtol = 1.0e-12
                @test collect(gm) ≈ collect(g) rtol = 1.0e-8
            end

            res_m = fit_model(dmn, NoLimits.MLE(); serialization = ser)
            _, gc = og(
                NoLimits.MLE(), dmn, NoLimits.get_params(res_m; scale = :untransformed);
                serialization = ser, scale = :transformed
            )
            @test maximum(abs, gc) < 1.0e-4

            # MAP: the log-priors are part of the objective, not a penalty
            dmp = fx_nore_prior_dm()
            fep = NoLimits.get_fixed(NoLimits.get_model(dmp))
            θp = NoLimits.get_θ0_untransformed(fep)
            map_obj(θx) = NoLimits.loglikelihood(
                dmp, θx, ComponentArray(); serialization = ser
            ) + NoLimits.logprior(fep, θx)
            vm, gm = og(NoLimits.MAP(), dmp, θp; serialization = ser)
            @test vm ≈ map_obj(θp) rtol = 1.0e-12
            fd_check(map_obj, θp, gm)
            res_map = fit_model(dmp, NoLimits.MAP(); serialization = ser)
            _, gmc = og(
                NoLimits.MAP(), dmp, NoLimits.get_params(res_map; scale = :untransformed);
                serialization = ser, scale = :transformed
            )
            @test maximum(abs, gmc) < 1.0e-4

            # #716: MLE/MAP differentiate with the method's `adtype` (finite differences here)
            for (mm, d, θx) in ((NoLimits.MLE, dmn, θn), (NoLimits.MAP, dmp, θp))
                vd, gd = og(mm(), d, θx; serialization = ser)
                vf, gf = og(mm(; adtype = Optimization.AutoFiniteDiff()), d, θx; serialization = ser)
                @test vf == vd
                @test getaxes(gf) == getaxes(gd)
                @test collect(gf) ≈ collect(gd) rtol = 1.0e-5
                @test collect(gf) != collect(gd)
            end
        end

        # sampling-based methods have no deterministic θ-objective, and the scale is checked
        @test_throws ErrorException og(NoLimits.SAEM(; louis_draws = 50), dm, θ0)
        @test_throws ArgumentError og(NoLimits.Laplace(), dm, θ0; scale = :nonsense)
        @test_throws ArgumentError og(NoLimits.GHQuadrature(), dm, θ0; scale = :nonsense)

        # MLE/MAP carry `fit_model`'s no-random-effects precondition, with its message
        for m in (NoLimits.MLE(), NoLimits.MAP())
            err = try
                og(m, dm, θ0; serialization = ser)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin("without random effects", err.msg)
        end
        @test_throws ErrorException og(NoLimits.MLE(), dm, θ0, 1)

        # Issue #256: `scale` also accepts strings, and an invalid one is a domain error
        vs, gs2 = og(NoLimits.Laplace(), dm, θ0; serialization = ser, scale = "transformed")
        vr, gr = og(NoLimits.Laplace(), dm, θ0; serialization = ser, scale = :transformed)
        @test vs == vr
        @test collect(gs2) == collect(gr)
        @test og(NoLimits.GHQuadrature(), dm, θ0; scale = "untransformed")[1] ==
            og(NoLimits.GHQuadrature(), dm, θ0; scale = :untransformed)[1]
        @test_throws ArgumentError og(NoLimits.Laplace(), dm, θ0; scale = "nonsense")
    end

    # Issue #116: per-individual quantities must key off identity, not row position, so
    # permuting/relabelling individuals may only change the order of the outer sum.
    @testset "per-individual terms are position-independent" begin
        # An individual with several levels of one RE: one prior term per own level.
        dmv = fx_varyre_dm()
        θv = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dmv)))
        _, infos_v, cc_v = NoLimits.build_re_batch_infos(dmv, NamedTuple())
        @test length(infos_v) == 1
        bv = [0.1, 0.4, 0.3]
        for i in 1:2
            ηi = NoLimits.build_eta_individual(dmv, i, infos_v[1], bv, cc_v, θv)
            lv = collect(ηi.η_year)
            @test length(lv) == 2
            @test NoLimits.re_logprior(dmv, i, θv, ηi) ≈ sum(logpdf.(Normal(0.0, 1.0), lv)) rtol = 1.0e-12
            @test NoLimits.complete_data_loglikelihood(dmv, i, θv, ηi) ≈
                NoLimits.conditional_loglikelihood(dmv, i, θv, ηi) + NoLimits.re_logprior(dmv, i, θv, ηi) rtol = 1.0e-12
        end
        # #582: several levels per individual go through a per-individual template, so η
        # has a concrete type, also for Dual b.
        ηf = @inferred NoLimits.build_eta_individual(dmv, 1, infos_v[1], bv, cc_v, θv)
        ηd = @inferred NoLimits.build_eta_individual(dmv, 1, infos_v[1], ForwardDiff.Dual.(bv, 1.0), cc_v, θv)
        @test ForwardDiff.value.(collect(ηd)) == collect(ηf)
        # Mixed level counts (individual 1 has two sites, individual 2 one), with and
        # without a constant level.
        dfm = DataFrame(ID = [1, 1, 2, 2], SITE = [:A, :B, :A, :A], t = [0.0, 1.0, 0.0, 1.0], y = [1.0, 1.1, 0.9, 1.0])
        dmm = DataModel(fx_mg_model(), dfm; primary_id = :ID, time_col = :t)
        θm = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(fx_mg_model()))
        for (cre, site1) in ((NamedTuple(), [3.0, 4.0]), ((; η_site = (; B = 0.5)), [3.0, 0.5]))
            _, infos_m, cc_m = NoLimits.build_re_batch_infos(dmm, cre)
            bm = collect(1.0:infos_m[1].n_b)
            η1 = NoLimits.build_eta_individual(dmm, 1, infos_m[1], bm, cc_m, θm)
            η2 = NoLimits.build_eta_individual(dmm, 2, infos_m[1], bm, cc_m, θm)
            @test η1.η_id == 1.0 && collect(η1.η_site) == site1
            @test η2.η_id == 2.0 && η2.η_site == 3.0
        end
        # A vector effect per site: the row layout is the data model's row template, so the
        # row-wise likelihood is dispatched statically, also for Dual b.
        dmw = DataModel(fx_mvn_model(), dfm; primary_id = :ID, time_col = :t)
        θw = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(fx_mvn_model()))
        _, infos_w, cc_w = NoLimits.build_re_batch_infos(dmw, NamedTuple())
        bw = collect(0.1:0.1:(0.1 * infos_w[1].n_b))
        cache_w = NoLimits.build_ll_cache(dmw)
        ll1(b) = NoLimits._loglikelihood_individual(
            dmw, 1, θw, NoLimits.build_eta_individual(dmw, 1, infos_w[1], b, cc_w, θw), cache_w
        )
        ref(b) = sum(logpdf(Normal(θw.a + b[1] + b[k], θw.σ), y) for (k, y) in ((6, 1.0), (8, 1.1)))
        @test ll1(bw) ≈ ref(bw) rtol = 1.0e-12
        @test ForwardDiff.gradient(ll1, bw) ≈ ForwardDiff.gradient(ref, bw) rtol = 1.0e-12
        ηw = NoLimits.build_eta_individual(dmw, 1, infos_w[1], bw, cc_w, θw)
        @test NoLimits._row_re_static_layout(dmw, 1, ηw, cache_w, 2) === cache_w.row_re[1]
        df = fx_re_df()
        perm = [4, 1, 6, 2, 5, 3]
        dfp = permute_relabel_ids(df, perm)
        model = fx_re_model()
        dm = DataModel(model, df; primary_id = :ID, time_col = :t)
        dmp = DataModel(model, dfp; primary_id = :ID, time_col = :t)
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model))
        ctx = NoLimits.build_fit_context(dm)
        ctxp = NoLimits.build_fit_context(dmp)
        infos = NoLimits.get_batch_infos(ctx)
        infosp = NoLimits.get_batch_infos(ctxp)
        bs = NoLimits.empirical_bayes(ctx, θ)
        bsp = NoLimits.empirical_bayes(ctxp, θ)
        @test length(infosp) == length(infos)
        # batch order need not follow individual order: match batches through the
        # individual each one holds, mapped back through the permutation.
        batch_of = Dict(first(NoLimits.get_inds(infos[i])) => i for i in eachindex(infos))
        lm(d, c, info, b) = NoLimits.laplace_marginal(
            d, θ, info, b; const_cache = c.const_cache, cache = c.cache
        )
        gm(d, c, info) = NoLimits.ghq_marginal(
            d, θ, info; level = 2, const_cache = c.const_cache, cache = c.cache
        )
        for j in eachindex(infosp)
            i = batch_of[perm[first(NoLimits.get_inds(infosp[j]))]]
            @test bsp[j] == bs[i]
            @test lm(dmp, ctxp, infosp[j], bsp[j]) === lm(dm, ctx, infos[i], bs[i])
            # Issue #151 at the primitive level: the adaptive quadrature rule must be
            # placed from the batch's own data, not from where the batch happens to sit.
            @test gm(dmp, ctxp, infosp[j]) === gm(dm, ctx, infos[i])
        end

        # The other half of the oracle: only the ORDER of the outer sum may change,
        # so the population objective at a fixed θ is invariant up to reassociation.
        ser = NoLimits.EnsembleSerial()
        @test NoLimits.laplace_marginal(
            dmp, θ;
            serialization = ser
        ) ≈
            NoLimits.laplace_marginal(dm, θ; serialization = ser) rtol = 1.0e-12
        @test NoLimits.ghq_marginal(
            dmp, θ; level = 2
        ) ≈
            NoLimits.ghq_marginal(dm, θ; level = 2) rtol = 1.0e-12
    end

    @testset "quadrature marginal / Fisher info / posterior sampling" begin
        dm = fx_re_dm()
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)

        # ghq_marginal batch is a bit-identical cover of _ghq_batch_ll with the inner solver
        # of GHQuadrature() (#529); pop is finite
        @test NoLimits.ghq_marginal(
            dm, θ, infos[1]; level = 5, const_cache = cc, cache = cache
        ) ===
            NoLimits._ghq_batch_ll(
            dm, infos[1], θ, cc, cache, 5;
            inner = NoLimits._ghq_inner_kwargs(NoLimits.GHQuadrature(), dm)
        )
        @test isfinite(NoLimits.ghq_marginal(dm, θ; level = 5))

        # Dict spellings of the NamedTuple-shaped options (#257). An integer group
        # level has no symbol spelling, so the inner dict must survive as a dict.
        _, i_d, _ = NoLimits.build_re_batch_infos(dm, Dict("η" => Dict(1 => 0.0)))
        _, i_nt, _ = NoLimits.build_re_batch_infos(dm, (; η = Dict(1 => 0.0)))
        @test NoLimits.get_batch_re_dim.(i_d) == NoLimits.get_batch_re_dim.(i_nt)
        @test NoLimits.ghq_marginal(
            dm, θ; level = Dict("η" => 2), ode_kwargs = Dict("reltol" => 1.0e-6)
        ) === NoLimits.ghq_marginal(dm, θ; level = (; η = 2), ode_kwargs = (; reltol = 1.0e-6))
        fe_d = NoLimits.get_fixed(NoLimits.get_model(dm))
        l_d = NoLimits.free_parameter_layout(fe_d; constants = Dict("σ" => 0.5))
        l_nt = NoLimits.free_parameter_layout(fe_d; constants = (; σ = 0.5))
        @test l_d.free_names == l_nt.free_names
        @test l_d.θ_const_t == l_nt.θ_const_t
        @test l_d.free_idx == l_nt.free_idx

        # expected_information registry aliases
        d = Normal(1.0, 0.5)
        @test NoLimits.has_expected_information(d)
        @test NoLimits.expected_information(d) == NoLimits._focei_expected_information(d)
        @test NoLimits.outcome_parameters(d) == NoLimits._focei_params(d)
        @test NoLimits.dispersion_indices(d) == NoLimits._focei_dispersion_indices(d)

        # GHQ node grid + accessors
        g = NoLimits.build_sparse_grid(2, 3)
        @test g isa NoLimits.GHQuadratureNodes
        @test size(NoLimits.get_nodes(g), 1) == NoLimits.get_dimension(g) == 2
        @test length(NoLimits.get_logweights(g)) == length(NoLimits.get_signs(g)) ==
            size(NoLimits.get_nodes(g), 2)
        @test NoLimits.get_level(g) == 3

        # sample_random_effect_draws: Laplace-Gaussian IS (exact for the linear-Gaussian model)
        res = fx_laplace()
        θhat = NoLimits.get_params(res; scale = :untransformed)
        bstars = NoLimits.empirical_bayes(
            dm, θhat; serialization = NoLimits.EnsembleSerial()
        )
        s = NoLimits.sample_random_effect_draws(
            dm, θhat, infos[1], bstars[1]; n_samples = 400,
            const_cache = cc, cache = cache, rng = MersenneTwister(1)
        )
        @test s isa NoLimits.RandomEffectPosteriorSample
        D = NoLimits.get_draws(s)
        lw = NoLimits.get_log_weights(s)
        @test size(D) == (NoLimits.get_batch_re_dim(infos[1]), 400)
        w = exp.(lw .- maximum(lw))
        w ./= sum(w)
        @test D * w ≈ bstars[1] atol = 0.15
        @test NoLimits.get_ess(s) > 100

        # sample_random_effect_draws :mcmc wraps Turing directly
        smc = NoLimits.sample_random_effect_draws(
            dm, θhat, infos[1], Float64[]; method = :mcmc,
            sampler = MH(), n_samples = 40, n_adapt = 10, const_cache = cc, cache = cache,
            rng = MersenneTwister(2)
        )
        @test smc isa NoLimits.RandomEffectPosteriorSample
        @test size(NoLimits.get_draws(smc), 1) == NoLimits.get_batch_re_dim(infos[1])
        @test NoLimits.get_log_weights(smc) === nothing
        # the start of the chain, a draw from the prior, is not among the draws
        firsts = map(1:200) do k
            only(
                NoLimits.get_draws(
                    NoLimits.sample_random_effect_draws(
                        dm, θhat, infos[1], Float64[]; method = :mcmc, sampler = MH(), n_samples = 1,
                        const_cache = cc, cache = cache, rng = MersenneTwister(k)
                    )
                )
            )
        end
        @test std(firsts) ≈ 1 / sqrt(1 / θhat.ω^2 + 3 / θhat.σ^2) rtol = 0.25
        @test_throws ErrorException NoLimits.sample_random_effect_draws(
            dm, θhat, infos[1], Float64[]; method = :mcmc, const_cache = cc, cache = cache
        )
    end

    @testset "curvature seam" begin
        dm = fx_re_dm()
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
        b = fill(0.3, NoLimits.get_batch_re_dim(infos[1]))

        @test NoLimits._HessMode === NoLimits.AbstractCurvature
        @test NoLimits._ExactHess === NoLimits.ExactHessianCurvature
        @test NoLimits._FOCEIHess === NoLimits.FisherInformationCurvature

        # exact curvature via the seam is bit-identical to the internal Hessian
        @test NoLimits.complete_data_loglikelihood_hessian(
            dm, infos[1], θ, b; const_cache = cc,
            cache = cache, curvature = NoLimits.ExactHessianCurvature()
        ) ==
            NoLimits._laplace_hessian_b(dm, infos[1], θ, b, cc, cache, nothing, 1)

        # FOCEI curvature routes through the seam; −H is PD by construction
        Hfoc = NoLimits.complete_data_loglikelihood_hessian(
            dm, infos[1], θ, b; const_cache = cc,
            cache = cache, curvature = NoLimits.FisherInformationCurvature(true)
        )
        @test Hfoc == NoLimits.inner_curvature(
            NoLimits.FisherInformationCurvature(true),
            dm, infos[1], θ, b, cc, cache, NoLimits.CurvatureWorkspace()
        )
        @test isposdef(-Hfoc)

        # curvature kwarg threads through empirical_bayes_covariance / laplace_marginal
        Σf = NoLimits.empirical_bayes_covariance(
            dm, θ, infos[1], b; const_cache = cc,
            cache = cache, curvature = NoLimits.FisherInformationCurvature(true)
        )
        @test Σf ≈ transpose(Σf)
        @test isfinite(
            NoLimits.laplace_marginal(
                dm, θ, infos[1], b; const_cache = cc,
                cache = cache, curvature = NoLimits.FisherInformationCurvature(false)
            )
        )

        # extension seam: a custom curvature plugs in via one `inner_curvature` method
        dmx = fx_mg_dm()
        θx = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dmx)))
        _, infosx, ccx = NoLimits.build_re_batch_infos(dmx, NamedTuple())
        cachex = NoLimits.build_likelihood_cache(dmx; force_saveat = true)
        bxb = argmax(NoLimits.get_batch_re_dim, infosx)
        bx = fill(0.1, NoLimits.get_batch_re_dim(bxb))
        Hfull = NoLimits.complete_data_loglikelihood_hessian(
            dmx, bxb, θx, bx; const_cache = ccx, cache = cachex
        )
        Hdiag = NoLimits.complete_data_loglikelihood_hessian(
            dmx, bxb, θx, bx; const_cache = ccx,
            cache = cachex, curvature = APITestDiagCurvature()
        )
        @test size(Hfull, 1) >= 2
        @test Hdiag == Matrix(Diagonal(diag(Hfull)))
    end

    @testset "fixed-effects method protocol (RidgeMLE skeleton)" begin
        @test NoLimits.fit_method === NoLimits._fit_model
        dm = fx_nore_dm()
        res = fit_model(dm, RidgeMLE(λ = 3.0); serialization = NoLimits.EnsembleSerial())
        @test NoLimits.get_converged(res) isa Bool
        @test NoLimits.get_params(res; scale = :untransformed) isa ComponentArray
        @test isfinite(NoLimits.get_objective(res))
        @test NoLimits.get_diagnostics(res) !== nothing

        # documented minimal call: keyword defaults, fit_kwargs recorded for UQ, and
        # extra_objective added to the objective (F25, F40)
        r0 = NoLimits.fit_fixed_effects(
            dm, RidgeMLE(λ = 0.0); constants = (; σ = 0.3), penalty = (; a = 3.0)
        )
        kw = NoLimits.get_fit_kwargs(r0)
        @test kw.constants == (; σ = 0.3)
        @test kw.penalty == (; a = 3.0)
        r1 = NoLimits.fit_fixed_effects(
            dm, RidgeMLE(λ = 0.0); constants = (; σ = 0.3), penalty = (; a = 3.0),
            extra_objective = θ -> 10 * (θ.a - 1)^2
        )
        @test NoLimits.get_params(r1; scale = :untransformed).a >
            NoLimits.get_params(r0; scale = :untransformed).a + 0.1
    end

    @testset "marginal-RE method protocol (DiagonalLaplace skeleton)" begin
        dm = fx_re_dm()
        res = fit_model(
            dm, APITestDiagonalLaplace(; optim_kwargs = (maxiters = 3,));
            serialization = NoLimits.EnsembleSerial()
        )
        # documented minimal call: every fit keyword has a default (F40)
        rmin = NoLimits.fit_laplace_family(
            dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 3,)),
            APITestDiagCurvature(), (), NamedTuple(), _ -> nothing;
            serialization = NoLimits.EnsembleSerial()
        )
        @test isfinite(NoLimits.get_objective(rmin))
        # a custom curvature method produces a FrequentistREResult -> first-class accessors
        @test NoLimits.get_result(res) isa NoLimits.FrequentistREResult
        @test NoLimits.get_random_effects(dm, res) isa NamedTuple
        @test isfinite(NoLimits.get_loglikelihood(dm, res))
        @test NoLimits.get_params(res; scale = :untransformed) isa ComponentArray
    end

    @testset "logabsdetjac (change of variables)" begin
        m = @Model begin
            @fixedEffects begin
                a = RealNumber(1.5, scale = :log)
                p = RealNumber(0.3, scale = :logit, lower = 0.0, upper = 1.0)
                c = RealNumber(0.7)
            end
            @covariates begin
                t = Covariate()
            end
            @formulas begin
                y ~ Normal(c, a)
            end
        end
        fe = NoLimits.get_fixed(m)
        it = NoLimits.get_inverse_transform(fe)
        θt = NoLimits.get_transform(fe)(NoLimits.get_θ0_untransformed(fe))
        # log -> log(a); logit(0,1) -> log(σ(1-σ)); identity -> 0
        @test logabsdetjac(it, θt) ≈ log(1.5) + log(0.3 * 0.7) atol = 1.0e-8
        g = ForwardDiff.gradient(
            z -> logabsdetjac(it, ComponentArray(z, getaxes(θt))), collect(θt)
        )
        @test all(isfinite, g)
        # structured scales (cholesky/expm/stickbreak/stickbreakrows/lograterows/lie)
        # are covered in test/logabsdetjac_tests.jl
    end

    @testset "custom estimator: build_fit_result + uq_family" begin
        # built-in uq_family defaults are preserved
        @test NoLimits.uq_family(NoLimits.MLE()) == :wald_no_re
        @test NoLimits.uq_family(NoLimits.Laplace()) == :wald_re
        @test NoLimits.uq_family(NoLimits.MCMC()) == :chain
        # a custom method with no declared family has no built-in Wald UQ
        @test NoLimits.uq_family(RidgeMLE()) == :none
        @test NoLimits.uq_family(APITestClosedFormEM()) == :wald_re

        dm = fx_re_dm()
        # from the maximum likelihood estimate, a fixed point of the EM: Wald needs an optimum
        res_lap = fit_model(dm, NoLimits.Laplace(); serialization = NoLimits.EnsembleSerial())
        res = fit_model(
            dm, APITestClosedFormEM(; n_iter = 5);
            theta_0_untransformed = NoLimits.get_params(res_lap; scale = :untransformed),
            serialization = NoLimits.EnsembleSerial()
        )
        # first-class result that keeps its own method type
        @test res isa NoLimits.FitResult
        @test NoLimits.get_method(res) isa APITestClosedFormEM
        @test NoLimits.get_result(res) isa NoLimits.FrequentistREResult      # kind = :frequentist_re
        @test NoLimits.get_params(res; scale = :untransformed) isa ComponentArray
        @test NoLimits.get_params(res; scale = :transformed) isa ComponentArray
        @test NoLimits.get_random_effects(dm, res) isa NamedTuple
        @test isfinite(NoLimits.get_loglikelihood(dm, res))
        @test NoLimits.build_plot_cache(res) !== nothing
        # UQ works through the trait, without masquerading as a built-in method
        uq = compute_uq(res; method = :wald, pseudo_inverse = true)
        @test uq isa NoLimits.UQResult
        # FOCEI (the default approximation) and Laplace are both exact for this linear model
        @test NoLimits.get_uq_vcov(uq; scale = :transformed) ≈
            NoLimits.get_uq_vcov(compute_uq(res_lap); scale = :transformed) rtol = 1.0e-2

        # a custom method without uq_family raises an informative error (not a wrong answer)
        res_ridge = fit_model(
            fx_nore_dm(), RidgeMLE(; λ = 1.0);
            serialization = NoLimits.EnsembleSerial()
        )
        @test_throws ErrorException compute_uq(res_ridge; method = :wald)
    end

    @testset "custom estimator: multistart/pooled_init/save + kind validation" begin
        dm = fx_re_dm()
        fe = NoLimits.get_fixed(NoLimits.get_model(dm))
        θ0 = NoLimits.get_θ0_untransformed(fe)

        # theta_0_untransformed is honoured: different starts -> different 1-step fits
        θa = copy(θ0)
        θa.a = θ0.a + 0.5
        r1 = fit_model(
            dm, APITestClosedFormEM(; n_iter = 1);
            theta_0_untransformed = θ0, serialization = NoLimits.EnsembleSerial()
        )
        r2 = fit_model(
            dm, APITestClosedFormEM(; n_iter = 1);
            theta_0_untransformed = θa, serialization = NoLimits.EnsembleSerial()
        )
        @test !(
            NoLimits.get_params(r1; scale = :untransformed) ≈
                NoLimits.get_params(r2; scale = :untransformed)
        )

        # Multistart delivers its starts through the same kwarg
        ms = NoLimits.Multistart(
            dists = (; a = Normal(0.0, 1.0)),
            n_draws_requested = 2, n_draws_used = 2, rng = Random.Xoshiro(3)
        )
        res_ms = fit_model(
            ms, dm, APITestClosedFormEM(; n_iter = 1);
            serialization = NoLimits.EnsembleSerial()
        )
        objs = NoLimits.get_objective.(NoLimits.get_multistart_results(res_ms))
        @test length(objs) == 2 && length(unique(objs)) == 2

        # pooled_init warm start reaches the custom method
        res_pi = fit_model(
            dm, APITestClosedFormEM(; n_iter = 1); pooled_init = true,
            serialization = NoLimits.EnsembleSerial()
        )
        @test isfinite(NoLimits.get_objective(res_pi))

        # fit_options_pooled_init takes a dict, nested option groups included (#257).
        res_pi_d = fit_model(
            dm, APITestClosedFormEM(; n_iter = 1); pooled_init = true,
            fit_options_pooled_init = Dict("constants" => Dict("σ" => 0.3)),
            serialization = NoLimits.EnsembleSerial()
        )
        res_pi_nt = fit_model(
            dm, APITestClosedFormEM(; n_iter = 1); pooled_init = true,
            fit_options_pooled_init = (; constants = (; σ = 0.3)),
            serialization = NoLimits.EnsembleSerial()
        )
        @test NoLimits.get_objective(res_pi_d) == NoLimits.get_objective(res_pi_nt)

        # save/load roundtrip (generic _strip_fitting_method covers custom methods)
        path = tempname() * ".jld2"
        NoLimits.save_fit(path, r1)
        r1b = NoLimits.load_fit(path; dm = dm)
        @test NoLimits.get_objective(r1b) ≈ NoLimits.get_objective(r1)
        @test NoLimits.get_params(r1b; scale = :untransformed) ≈
            NoLimits.get_params(r1; scale = :untransformed)

        # kind validation errors at build time, not deep in an accessor
        @test_throws ErrorException build_fit_result(
            dm, APITestClosedFormEM(), θ0;
            kind = :laplace, objective = 0.0
        )
        @test_throws ErrorException build_fit_result(
            dm, APITestClosedFormEM(), θ0;
            kind = :frequentist, objective = 0.0, eb_modes = [zeros(1)]
        )
    end

    @testset "FitContext convenience tier" begin
        dm = fx_re_dm()
        ctx = build_fit_context(dm)
        θ = initial_parameters(ctx)
        _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
        b = zeros(NoLimits.get_batch_re_dim(infos[1]))

        # context calls are bit-identical to the explicit cache-threaded calls
        @test complete_data_loglikelihood(ctx, 1, θ, b) ===
            complete_data_loglikelihood(
            dm, infos[1], θ, b; const_cache = cc, cache = cache
        )
        @test conditional_loglikelihood(ctx, 1, θ, b) ===
            conditional_loglikelihood(
            dm, infos[1], θ, b; const_cache = cc, cache = cache
        )
        @test re_logprior(ctx, 1, θ, b) ===
            re_logprior(dm, infos[1], θ, b; const_cache = cc, cache = cache)
        @test complete_data_loglikelihood_hessian(ctx, 1, θ, b) ==
            complete_data_loglikelihood_hessian(
            dm, infos[1], θ, b; const_cache = cc, cache = cache
        )

        # population forms reuse the ctx caches and align with the batch structure
        modes = empirical_bayes(ctx, θ; rng = Random.MersenneTwister(3))
        covs = empirical_bayes_covariance(ctx, θ, modes)
        @test length(modes) == length(covs) == length(get_batch_infos(ctx))
        @test covs[1] isa Matrix
        # the ctx batch-index form matches the explicit call
        @test empirical_bayes_covariance(ctx, 1, θ, modes[1]) ==
            empirical_bayes_covariance(
            dm, θ, infos[1], modes[1]; const_cache = cc, cache = cache
        )
        @test isfinite(laplace_marginal(ctx, θ))
        @test isfinite(ghq_marginal(ctx, θ))
        s = sample_random_effect_draws(
            ctx, θ; n_samples = 30,
            rng = Random.MersenneTwister(1)
        )
        @test length(s) == length(get_batch_infos(ctx))
        @test size(NoLimits.get_draws(s[1]), 2) == 30

        # optimize_parameters: natural-scale objective, transformed-scale solve
        modes = NoLimits.empirical_bayes(ctx, θ; rng = Random.MersenneTwister(2))
        θ̂, sol = optimize_parameters(
            ctx; θ_start = θ,
            optim_kwargs = (; iterations = 30)
        ) do θn
            -sum(
                complete_data_loglikelihood(ctx, bi, θn, modes[bi])
                    for bi in eachindex(get_batch_infos(ctx))
            )
        end
        @test θ̂ isa ComponentArray && isfinite(sol.objective)
        @test θ̂.σ > 0 && θ̂.ω > 0        # log-scale bounds respected via the transform

        # ctx build_fit_result fills eb_modes automatically for RE kinds
        res = build_fit_result(
            ctx, APITestClosedFormEM(), θ̂; kind = :frequentist_re,
            objective = sol.objective
        )
        @test NoLimits.get_eb_modes(NoLimits.get_result(res)) !== nothing
        @test NoLimits.get_random_effects(dm, res) isa NamedTuple
        # #311: a caller who never inspects the retcode does not get a silent `true`
        @test NoLimits.get_converged(res) === missing
        res_conv = build_fit_result(
            ctx, APITestClosedFormEM(), θ̂; kind = :frequentist_re,
            objective = sol.objective, eb_modes = nothing,
            converged = NoLimits.SciMLBase.successful_retcode(sol)
        )
        @test NoLimits.get_converged(res_conv) isa Bool

        # #590: a level pinned in the context leaves an n_b = 0 batch with a 0×0 covariance,
        # and build_fit_result keeps the pin for the post-fit accessors
        ctxp = build_fit_context(dm; constants_re = (; η = Dict(1 => 0.25)))
        mp = empirical_bayes(ctxp, θ̂)
        covp = empirical_bayes_covariance(ctxp, θ̂, mp)
        k0 = findfirst(isempty, mp)
        @test k0 !== nothing && covp[k0] == zeros(0, 0)
        @test isfinite(
            sum(
                complete_data_loglikelihood(ctxp, bi, θ̂, mp[bi]) +
                    0.5 * tr(covp[bi] * complete_data_loglikelihood_hessian(ctxp, bi, θ̂, mp[bi]))
                    for bi in eachindex(mp)
            )
        )
        resp = build_fit_result(ctxp, APITestClosedFormEM(), θ̂; kind = :frequentist_re, objective = sol.objective)
        rep = NoLimits.get_random_effects(dm, resp).η
        @test rep[rep.ID .== 1, end][1] == 0.25
        @test NoLimits.get_loglikelihood(resp) ≈
            sum(conditional_loglikelihood(ctxp, bi, θ̂, mp[bi]) for bi in eachindex(mp)) rtol = 1.0e-8
    end

    # Issue #273: the gradient-bearing primitives get FitContext forms that reuse the
    # context's caches. Same results as the `dm` forms, no per-call rebuild.
    @testset "FitContext gradient forms" begin
        og = NoLimits.objective_and_gradient
        ser = NoLimits.EnsembleSerial()
        dm = fx_re_dm()
        ctx = build_fit_context(dm)
        θ0 = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))

        for s in (1.0, 0.85, 1.2), sc in (:untransformed, :transformed)
            θ = ComponentArray(collect(θ0) .* s, getaxes(θ0))
            v, g = NoLimits.laplace_marginal_gradient(ctx, θ; scale = sc)
            vd, gd = NoLimits.laplace_marginal_gradient(
                dm, θ; scale = sc, serialization = ser
            )
            @test v ≈ vd rtol = 1.0e-12
            @test g ≈ gd rtol = 1.0e-12
            @test getaxes(g) == getaxes(gd)

            for m in (NoLimits.Laplace(), NoLimits.FOCEI())
                vc, gc = og(m, ctx, θ; scale = sc)
                vm, gm = og(m, dm, θ; scale = sc, serialization = ser)
                @test vc ≈ vm rtol = 1.0e-12
                @test gc ≈ gm rtol = 1.0e-12
            end

            ghq = NoLimits.GHQuadrature(; level = 2)
            vc, gc = og(ghq, ctx, θ; scale = sc)
            vm, gm = og(ghq, dm, θ; scale = sc)
            @test vc == vm
            @test gc == gm

            pl = NoLimits.Pooled()
            vc, gc = og(pl, ctx, θ; scale = sc, rng = Random.MersenneTwister(7))
            vm, gm = og(pl, dm, θ; scale = sc, rng = Random.MersenneTwister(7))
            @test vc ≈ vm rtol = 1.0e-12
            @test gc ≈ gm rtol = 1.0e-12
        end

        # hessian = true is offered by every ctx form that offers it on `dm`
        θ = ComponentArray(collect(θ0), getaxes(θ0))
        vc, gc, Hc = og(NoLimits.Laplace(), ctx, θ; hessian = true)
        vm, gm, Hm = og(NoLimits.Laplace(), dm, θ; hessian = true, serialization = ser)
        @test vc ≈ vm rtol = 1.0e-12
        @test gc ≈ gm rtol = 1.0e-12
        @test Hc ≈ Hm rtol = 1.0e-10
        ghq = NoLimits.GHQuadrature(; level = 2)
        @test og(ghq, ctx, θ; hessian = true)[3] == og(ghq, dm, θ; hessian = true)[3]

        # scalar-cover symmetry: batch-index laplace_marginal == the explicit call
        modes = NoLimits.empirical_bayes(ctx, θ)
        _, infos_c, cc_c = NoLimits.build_re_batch_infos(dm, NamedTuple())
        cache_c = NoLimits.build_likelihood_cache(dm; force_saveat = true)
        @test NoLimits.laplace_marginal(ctx, 1, θ, modes[1]) ===
            NoLimits.laplace_marginal(
            dm, θ, infos_c[1], modes[1]; const_cache = cc_c, cache = cache_c
        )

        # MLE / MAP (no random effects) reuse the likelihood cache
        for (dmn, m) in (
                (fx_nore_dm(), NoLimits.MLE()), (fx_nore_prior_dm(), NoLimits.MAP()),
            )
            cn = build_fit_context(dmn)
            θn = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dmn)))
            for sc in (:untransformed, :transformed)
                vc, gc = og(m, cn, θn; scale = sc)
                vm, gm = og(m, dmn, θn; scale = sc)
                @test vc == vm
                @test gc == gm
            end
            if m isa NoLimits.MLE
                @test og(m, cn, θn, 1) == og(m, dmn, θn, 1)
            end
        end

        # 20 sequential evaluations through one ctx == 20 dm-form calls (speedup is
        # informational: the ctx form skips the per-call cache/batch-info rebuild)
        og(NoLimits.Laplace(), ctx, θ)                       # warm up
        og(NoLimits.Laplace(), dm, θ; serialization = ser)
        vs_ctx = [og(NoLimits.Laplace(), ctx, θ) for _ in 1:20]
        vs_dm = [og(NoLimits.Laplace(), dm, θ; serialization = ser) for _ in 1:20]
        @test all(
            vs_ctx[i][1] ≈ vs_dm[i][1] && vs_ctx[i][2] ≈ vs_dm[i][2] for i in 1:20
        )
        @test all(vs_ctx[i] == vs_ctx[1] for i in 1:20)      # reuse is stateless in θ

        # Informational only (min of two rounds each): on these 2-subject fixtures the
        # avoided rebuild is noise, so expect ~1x here - the gain scales with the data set
        # (~1.75x on a 50-subject ODE model).
        dmo = fx_ode_dm()
        ctxo = build_fit_context(dmo)
        θo = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dmo)))
        f_ctx() = og(NoLimits.Laplace(), ctxo, θo)
        f_dm() = og(NoLimits.Laplace(), dmo, θo; serialization = ser)
        f_ctx()
        f_dm()
        t_ctx = minimum(@elapsed([f_ctx() for _ in 1:20]) for _ in 1:2)
        t_dm = minimum(@elapsed([f_dm() for _ in 1:20]) for _ in 1:2)
        @info "FitContext objective_and_gradient, 20 calls (ODE fixture)" t_ctx t_dm speedup = t_dm / t_ctx

        # kwargs the context already fixed must error, not silently diverge
        @test_throws ErrorException NoLimits.laplace_marginal_gradient(
            ctx, θ; constants_re = (; η = (; var"1" = 0.0))
        )
        @test_throws ErrorException og(NoLimits.Laplace(), ctx, θ; ode_kwargs = (; abstol = 1.0e-8))
        @test_throws ErrorException og(ghq, ctx, θ; constants_re = NamedTuple())
        @test_throws ErrorException og(NoLimits.Pooled(), ctx, θ; ode_args = ())
        @test_throws ErrorException og(NoLimits.MLE(), build_fit_context(fx_nore_dm()), θ0; cache = nothing)
    end

    @testset "custom Bayesian estimator: build_fit_result(chain)" begin
        base = fx_mcmc()                       # built-in MCMC fit; reuse its chain + dm
        dm = NoLimits.get_data_model(base)
        chain = NoLimits.get_chain(base)

        res = build_fit_result(
            dm, APITestBayes(), chain;
            sampler = NoLimits.get_sampler(base), n_samples = NoLimits.get_n_samples(base)
        )

        # first-class Bayesian result that keeps its own method type
        @test res isa NoLimits.FitResult
        @test NoLimits.get_method(res) isa APITestBayes
        @test NoLimits.get_result(res) isa NoLimits.MCMCResult
        @test NoLimits.get_chain(res) === chain
        @test NoLimits.get_observed(res) !== nothing
        # summarize reports Bayesian inference (routed on the result, not the method type)
        @test NoLimits.summarize(res).inference == :bayesian
        # chain UQ works without the method being a built-in MCMC/VI
        @test compute_uq(res; method = :chain) isa NoLimits.UQResult
    end
end

# The Laplace/AGHQ marginal is only defined at a genuine interior mode. If a curvature
# direction is uninformative, the `-½logdet(-H)` term is set by the jitter (~1/jitter) and
# inflates the marginal without bound -- it can then exceed the exact ceiling
# -n/2·log(2πσ²) that the true marginal must respect. The verdict is the un-jittered
# Cholesky itself, so a log-det that measures data is kept whatever its conditioning.
@testset "negH_definite_without_jitter guards the Laplace marginal" begin
    ok = NoLimits.negH_definite_without_jitter

    # -H = I is comfortably definite; H is the raw Hessian, so pass -I.
    @test ok(-Matrix(1.0I, 3, 3))
    # Zero-dimensional batch: nothing to check.
    @test ok(zeros(0, 0))

    # A direction with no curvature at all: only the jitter would make the Cholesky
    # succeed, so the log-det would measure the regularisation.
    @test !ok(-Matrix(Diagonal([1.0, 1.0, 0.0])))
    # Issue #157: ill-conditioned but definite must PASS. A 1-obs individual at t = 4e3
    # has -H = xxᵀ/σ² + Ω⁻¹ with condition number ~t²; the old relative test
    # (λmin > 1e-8·λmax) called that degenerate, and the resulting -Inf cliff stalled the
    # outer optimizer ~1800 nats short of the optimum.
    for lam in (1.0e-14, 1.0e-10, 1.0e-4)
        @test ok(-Matrix(Diagonal([1.0, 1.0, lam])))
    end

    # Indefinite (b* is a saddle, not a maximum) and non-finite entries are rejected.
    @test !ok(-Matrix(Diagonal([1.0, -2.0])))
    @test !ok(-Matrix(Diagonal([1.0, NaN])))

    # Duals are judged on their primal values, so the objective and its gradient agree
    # about which points are admissible.
    @test !ok(ForwardDiff.Dual.(-Matrix(Diagonal([1.0, 1.0, 0.0])), 1.0))
    @test ok(ForwardDiff.Dual.(-Matrix(1.0I, 3, 3), 1.0))

    # The jittered Cholesky *succeeds* on the singular case -- which is exactly why the
    # determinant alone cannot be trusted and this predicate is needed. A healthy -H is
    # untouched and still gives the exact log-det.
    Hbad = -Matrix(Diagonal([1.0, 1.0, 0.0]))
    cbad, _ = NoLimits._laplace_cholesky_negH(Hbad; jitter = 1.0e-6)
    @test cbad !== nothing && cbad.info == 0
    @test !ok(Hbad)
    cok, _ = NoLimits._laplace_cholesky_negH(-Matrix(Diagonal([2.0, 3.0])); jitter = 1.0e-6)
    @test 2 * sum(log, diag(cok.U)) ≈ log(6.0) rtol = 1.0e-6

    # A positive-definite -H must be factorised untouched, whatever the jitter settings. The
    # default `adaptive_jitter` is proportional to mean|diag(-H)|, so on a wide spectrum it
    # inflated the log-det of a perfectly healthy Hessian (0.51 nats here). That biased the
    # marginal AND broke the analytic outer gradient, which treats the jitter as constant --
    # invisible to the derivative-free default optimizer, fatal to a gradient-based one.
    Hwide = -Matrix(Diagonal([1.0e6, 1.0e6, 1.0]))
    for kw in (
            (; adaptive = true, scale_factor = 1.0e-6),
            (; adaptive = false, scale_factor = 0.0),
        )
        cw, jitw = NoLimits._laplace_cholesky_negH(Hwide; jitter = 1.0e-6, kw...)
        @test cw.info == 0
        @test iszero(jitw)
        @test 2 * sum(log, diag(cw.U)) ≈ logdet(-Hwide) rtol = 1.0e-12
    end

    # Unit-invariance: the verdict follows definiteness, not scale. The un-jittered
    # Cholesky gives this for free; both absolute floors previously tried did not.
    Hfine = -Matrix(Diagonal([1.0, 1.0, 1.0e-4]))    # informative
    Hdeg = -Matrix(Diagonal([1.0, 1.0, 0.0]))      # no curvature -> degenerate
    for s in (1.0e-6, 1.0, 1.0e3, 1.0e6)
        @test ok(s .* Hfine)
        @test !ok(s .* Hdeg)
    end
    # Scaling a well-conditioned -H up must not make it inadmissible: that over-rejection
    # is what stalled the pheno fit at its starting values.
    @test ok(1.0e6 .* -Matrix(1.0I, 3, 3))
end

@testset "batch weights: marginal objectives, fits, UQ, CV" begin
    ser = NoLimits.EnsembleSerial()
    og = NoLimits.objective_and_gradient
    model = fx_re_model()
    df = copy(fx_re_df())
    df.w1 = ones(nrow(df))
    df.w = [id == 1 ? 2.0 : 1.0 for id in df.ID]
    # Weight 2 on individual 1 must equal adding an exact copy of it.
    dup = df[df.ID .== 1, :]
    dup.ID .= maximum(df.ID) + 1
    mk(d; kw...) = DataModel(model, d; primary_id = :ID, time_col = :t, kw...)
    dm0, dm1, dmw, dmd = mk(df), mk(df; weights = :w1), mk(df; weights = "w"), mk(vcat(df, dup))
    @test NoLimits.get_weights(dm0) === nothing
    @test NoLimits.get_weights(dmw) == [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model))

    for (m, mfit) in (
            (NoLimits.Laplace(), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))),
            (NoLimits.FOCEI(), NoLimits.FOCEI(; optim_kwargs = (maxiters = 2,))),
            (NoLimits.GHQuadrature(level = 2), NoLimits.GHQuadrature(level = 2; optim_kwargs = (maxiters = 2,))),
        )
        v0, g0 = og(m, dm0, θ)
        v1, g1 = og(m, dm1, θ)
        @test v1 == v0
        @test collect(g1) == collect(g0)
        vw, gw = og(m, dmw, θ)
        vd, gd = og(m, dmd, θ)
        @test vw ≈ vd rtol = 1.0e-10
        @test collect(gw) ≈ collect(gd) rtol = 1.0e-8

        fit(d) = fit_model(d, mfit; serialization = ser, rng = Random.Xoshiro(1))
        r0, r1, rw, rd = fit(dm0), fit(dm1), fit(dmw), fit(dmd)
        @test NoLimits.get_objective(r1) == NoLimits.get_objective(r0)
        @test NoLimits.get_objective(rw) ≈ NoLimits.get_objective(rd) rtol = 1.0e-8
        @test collect(NoLimits.get_params(rw; scale = :transformed)) ≈
            collect(NoLimits.get_params(rd; scale = :transformed)) rtol = 1.0e-6
        @test NoLimits.get_loglikelihood(rw) ≈ NoLimits.get_loglikelihood(rd) rtol = 1.0e-6
        # Inverse-Hessian UQ is rejected for a weighted fit before any Hessian (#437).
        @test_throws r"likelihood_weights" compute_uq(rw; method = :wald, vcov = :hessian)
    end

    # Per-batch GHQ pairs are unweighted; Σ w_b · pair is the weighted population pair.
    ghq2 = NoLimits.GHQuadrature(level = 2)
    _, infos_w, cc_w = NoLimits.build_re_batch_infos(dmw, NamedTuple())
    vpop, gpop = og(ghq2, dmw, θ)
    vsum, gsum = 0.0, zeros(length(gpop))
    for info in infos_w
        vb, gb = og(ghq2, dmw, θ, info; const_cache = cc_w)
        wb = NoLimits.get_weights(dmw)[first(NoLimits.get_batch_individuals(info))]
        vsum += wb * vb
        gsum .+= wb .* collect(gb)
    end
    @test vsum ≈ vpop rtol = 1.0e-10
    @test gsum ≈ collect(gpop) rtol = 1.0e-8

    # Weight 0 is removal, also for an individual whose log-likelihood is -Inf (#425).
    bad = df[df.ID .== 1, :]
    bad.ID .= maximum(df.ID) + 1
    bad.y .= 1.0e200
    dfz = vcat(df, bad)
    dfz.wz = [id == maximum(dfz.ID) ? 0.0 : 1.0 for id in dfz.ID]
    dmz = mk(dfz; weights = :wz)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(level = 2))
        vz, gz = og(m, dmz, θ)
        v0, g0 = og(m, dm0, θ)
        @test vz ≈ v0 rtol = 1.0e-10
        @test collect(gz) ≈ collect(g0) rtol = 1.0e-8
    end
    @test NoLimits.laplace_marginal(dmz, θ) ≈ NoLimits.laplace_marginal(dm0, θ) rtol = 1.0e-10
    @test NoLimits.ghq_marginal(dmz, θ; level = 2) ≈ NoLimits.ghq_marginal(dm0, θ; level = 2) rtol = 1.0e-10
    η0 = NoLimits._build_mean_eta(dmz, θ)
    @test NoLimits.loglikelihood(dmz, θ, η0) ≈ NoLimits.loglikelihood(dm0, θ, η0[1:(end - 1)]) rtol = 1.0e-12
    lap2 = NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))
    @test NoLimits.get_objective(fit_model(dmz, lap2; serialization = ser)) ≈
        NoLimits.get_objective(fit_model(dm0, lap2; serialization = ser)) rtol = 1.0e-8
    @test complete_data_loglikelihood(dmz, θ; eta = :mean) ≈
        complete_data_loglikelihood(dm0, θ; eta = :mean) rtol = 1.0e-12

    # complete_data_loglikelihood and the :ebe Multistart screen score are weighted (#425).
    for eta in (:mean, :ebe)
        @test complete_data_loglikelihood(dmw, θ; eta = eta) ≈
            complete_data_loglikelihood(dmd, θ; eta = eta) rtol = 1.0e-8
        @test sum(complete_data_loglikelihood_per_individual(dmw, θ; eta = eta).complete_data_loglikelihood) ≈
            complete_data_loglikelihood(dmw, θ; eta = eta) rtol = 1.0e-12
    end
    ebe_score(d) = NoLimits._build_ebe_eta(
        d, θ, NoLimits.build_ll_cache(d; serialization = ser, force_saveat = true)
    )[2]
    @test ebe_score(dmw) ≈ ebe_score(dmd) rtol = 1.0e-8
    @test ebe_score(dmz) ≈ ebe_score(dm0) rtol = 1.0e-12

    # No random effects: MLE objective/gradient.
    mn = fx_nore_model()
    dfn = copy(fx_nore_df())
    dfn.w = [id == 1 ? 2.0 : 1.0 for id in dfn.ID]
    dupn = dfn[dfn.ID .== 1, :]
    dupn.ID .= maximum(dfn.ID) + 1
    dmn_w = DataModel(mn, dfn; primary_id = :ID, time_col = :t, weights = :w)
    dmn_d = DataModel(mn, vcat(dfn, dupn); primary_id = :ID, time_col = :t)
    θn = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(mn))
    vw, gw = og(NoLimits.MLE(), dmn_w, θn)
    vd, gd = og(NoLimits.MLE(), dmn_d, θn)
    @test vw ≈ vd rtol = 1.0e-12
    @test collect(gw) ≈ collect(gd) rtol = 1.0e-10
    # Per-individual MLE pairs are unweighted; Σ w_i · pair is the population pair.
    wn = NoLimits.get_weights(dmn_w)
    pairs_n = [og(NoLimits.MLE(), dmn_w, θn, i) for i in eachindex(wn)]
    @test sum(wn[i] * pairs_n[i][1] for i in eachindex(wn)) ≈ vw rtol = 1.0e-12
    @test sum(wn[i] .* collect(pairs_n[i][2]) for i in eachindex(wn)) ≈ collect(gw) rtol = 1.0e-10

    # Wald: a weighted DataModel defaults to the sandwich. A constant weight c scales H by c
    # and the meat by c^2, so the sandwich equals the unweighted one.
    dfn.w2 = fill(2.0, nrow(dfn))
    dmn_2 = DataModel(mn, dfn; primary_id = :ID, time_col = :t, weights = :w2)
    rn0 = fit_model(fx_nore_dm(), NoLimits.MLE(); serialization = ser)
    rn2 = fit_model(dmn_2, NoLimits.MLE(); serialization = ser)
    @test NoLimits.get_objective(rn2) ≈ 2 * NoLimits.get_objective(rn0) rtol = 1.0e-8
    uq0 = compute_uq(rn0; method = :wald, rng = Random.Xoshiro(1))
    @test NoLimits.get_uq_diagnostics(uq0).vcov == :hessian
    uq2 = compute_uq(rn2; method = :wald, rng = Random.Xoshiro(1))
    @test NoLimits.get_uq_diagnostics(uq2).vcov == :sandwich
    uq0s = compute_uq(rn0; method = :wald, vcov = :sandwich, rng = Random.Xoshiro(1))
    @test NoLimits.get_uq_vcov(uq2; scale = :transformed) ≈
        NoLimits.get_uq_vcov(uq0s; scale = :transformed) rtol = 1.0e-3
    # A small one does not turn a parameter into a boundary estimate, though H⁻¹ grows by 1/c.
    dfn.w2 = fill(1.0e-5, nrow(dfn))
    rn5 = fit_model(DataModel(mn, dfn; primary_id = :ID, time_col = :t, weights = :w2), NoLimits.MLE(); serialization = ser)
    uq5 = compute_uq(rn5; method = :wald, rng = Random.Xoshiro(1))
    @test isempty(NoLimits.get_uq_diagnostics(uq5).at_support_boundary)
    @test NoLimits.get_uq_vcov(uq5) ≈ NoLimits.get_uq_vcov(uq0s) rtol = 1.0e-2
    # :hessian and :profile (also via :auto + interval = :profile) are rejected with weights.
    @test_throws ArgumentError compute_uq(rn2; method = :wald, vcov = :hessian)
    @test_throws r"vcov = :hessian.*likelihood_weights" compute_uq(rn2; method = :wald, vcov = :hessian)
    @test_throws r"method = :profile.*likelihood_weights" compute_uq(rn2; method = :profile)
    @test_throws r"method = :profile.*likelihood_weights" compute_uq(rn2; interval = :profile)
    @test NoLimits.get_uq_diagnostics(compute_uq(rn2; vcov = :sandwich, rng = Random.Xoshiro(1))).vcov == :sandwich
    @test NoLimits.get_uq_diagnostics(compute_uq(rn0; vcov = :hessian, rng = Random.Xoshiro(1))).vcov == :hessian

    # CV: held-out scores are weighted by default; `weighted = false` turns that off.
    dfn.wr = [0.5 + 0.25 * id for id in dfn.ID]
    dmn_r = DataModel(mn, dfn; primary_id = :ID, time_col = :t, weights = :wr)
    cv = cross_validate(dmn_r, 2; rng = Random.MersenneTwister(3))
    cw = fit_cv(cv, NoLimits.MLE(); rng = Random.MersenneTwister(1))
    cu = fit_cv(cv, NoLimits.MLE(); rng = Random.MersenneTwister(1), weighted = false)
    sw = get_obs_scores(cw)
    @test "weight" in names(sw)
    @test !("weight" in names(get_obs_scores(cu)))
    @test sw.weight == [0.5 + 0.25 * id for id in sw.individual]
    @test sw.loglikelihood == get_obs_scores(cu).loglikelihood
    @test get_mean_obs_loglikelihood(cw) ≈ sum(sw.weight .* sw.loglikelihood) / sum(sw.weight)
    for fr in get_fold_results(cw)
        s = sw[sw.fold .== fr.fold, :]
        @test fr.test_loglikelihood ≈ sum(s.weight .* s.loglikelihood)
    end
end

@testset "likelihood_weights: power conditional likelihood inside the integral (#434)" begin
    ser = NoLimits.EnsembleSerial()
    og = NoLimits.objective_and_gradient
    # Subjects nested in experiments; ID differs from both grouping columns, so a copy of an
    # individual under a new ID shares all of its random-effect levels.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            ω_e = RealNumber(0.5, scale = :log)
            ω_s = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η_e = RandomEffect(Normal(0.0, ω_e); column = :EXP)
            η_s = RandomEffect(Normal(0.0, ω_s); column = :SUBJ)
        end
        @formulas begin
            y ~ Normal(a + η_e + η_s + 0.2 * t, σ)
        end
    end
    ids = repeat(1:4, inner = 3)
    df = DataFrame(
        ID = ids, EXP = [i <= 2 ? "A" : "B" for i in ids], SUBJ = ["s$(i)" for i in ids],
        t = repeat([0.0, 1.0, 2.0], 4),
        y = [1.1, 1.4, 1.5, 0.7, 0.8, 1.2, 1.9, 2.0, 2.4, 1.6, 1.7, 2.3]
    )
    df.v1 = ones(nrow(df))
    df.v = [i == 1 ? 2.0 : 1.0 for i in ids]
    df.vz = [i == 2 ? 0.0 : 1.0 for i in ids]
    df.vr = [0.5, 0.5, 0.5, 3.0, 3.0, 3.0, 1.5, 1.5, 1.5, 0.25, 0.25, 0.25]
    df.ve = [i <= 2 ? 2.0 : 0.5 for i in ids]   # one weight per experiment
    dup = df[df.ID .== 1, :]
    dup.ID .= 5
    mk(d; kw...) = DataModel(model, d; primary_id = :ID, time_col = :t, kw...)
    dm0, dm1 = mk(df), mk(df; likelihood_weights = :v1)
    dmv, dmz, dmr = mk(df; likelihood_weights = "v"), mk(df; likelihood_weights = :vz), mk(df; likelihood_weights = :vr)
    dme = mk(df; likelihood_weights = :ve)
    # the duplicated and the reduced data carry unit weights (equal to unweighted, checked
    # bitwise below), so every oracle compiles only for the weighted DataModel type
    dmd, dmdel = mk(vcat(df, dup); likelihood_weights = :v1), mk(df[df.ID .!= 2, :]; likelihood_weights = :v1)
    @test NoLimits.get_likelihood_weights(dm0) === nothing
    @test NoLimits.get_likelihood_weights(dmr) == [0.5, 3.0, 1.5, 0.25]
    @test NoLimits.get_weights(dmr) === nothing
    # above 1 they are no common factor of the marginal likelihood
    @test NoLimits._marginal_weight(dmr) ≈ (0.5 + 1 + 1 + 0.25) / 4
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model))
    # The modes of η_s are found also when the spread of η_e is almost 0 (block-arrow and dense batch).
    θs = copy(θ)
    θs.ω_e = 1.0e-10
    for (dm, d) in ((dm0, df), (dmd, vcat(df, dup)))
        r = d.y .- θ.a .- 0.2 .* d.t
        exact = [
            sum(r[d.SUBJ .== s]) / θ.σ^2 / (count(==(s), d.SUBJ) / θ.σ^2 + 1 / θ.ω_s^2) for s in unique(d.SUBJ)
        ]
        bs = reduce(vcat, NoLimits.empirical_bayes(dm, θs; serialization = ser))
        @test sort(filter(x -> abs(x) > 1.0e-6, bs)) ≈ sort(exact) rtol = 1.0e-6
    end
    # experiment A of dmv takes the block-arrow path, its duplicate copy the dense one
    _, bisv, ccv = NoLimits.build_re_batch_infos(dmv, NamedTuple())
    _, bisd, ccd = NoLimits.build_re_batch_infos(dmd, NamedTuple())
    batch_of(bis, i) = findfirst(b -> i in NoLimits.get_batch_individuals(b), bis)
    @test NoLimits._ba_structure(dmv, bisv[batch_of(bisv, 1)], ccv) !== nothing
    @test NoLimits._ba_structure(dmd, bisd[batch_of(bisd, 1)], ccd) === nothing

    # FOCEI/FOCE with an exact-Newton inner solve: the default Gauss-Newton stops at a
    # tolerance that leaves ~1e-7 between the weighted and the duplicated mode.
    exact_inner = NoLimits.NewtonInner(curvature = NoLimits.ExactHessianCurvature(), x_abstol = 1.0e-14)
    # v ≡ 1 is bitwise unweighted (Laplace: wrapper multiplier, FOCEI: per-observation
    # scaling); v_i = 2 equals a duplicate for all marginal methods (FOCE: block-arrow
    # gradient); v_i = 0 equals deletion (Laplace, FOCEI).
    lap, focei = NoLimits.Laplace(), NoLimits.FOCEI(; inner_optimizer = exact_inner)
    foce = NoLimits.FOCEI(; interaction = false, inner_optimizer = exact_inner)
    for m in (lap, focei)
        v0, g0 = og(m, dm0, θ)
        v1, g1 = og(m, dm1, θ)
        @test v1 == v0
        @test collect(g1) == collect(g0)
        vz, gz = og(m, dmz, θ)
        vdl, gdl = og(m, dmdel, θ)
        @test vz ≈ vdl rtol = 1.0e-10
        @test collect(gz) ≈ collect(gdl) rtol = 1.0e-8
    end
    for m in (lap, focei, foce, NoLimits.GHQuadrature(level = 2))
        vw, gw = og(m, dmv, θ)
        vd, gd = og(m, dmd, θ)
        @test vw ≈ vd rtol = 1.0e-10
        @test collect(gw) ≈ collect(gd) rtol = 1.0e-8
    end

    # SAEM/MCEM: the E-step ignores the weights, the M-step applies them.
    mc = NoLimits.MCEM(; maxiters = 2, progress = false)
    draws0, _ = NoLimits.mcem_e_step(dm0, θ, mc, nothing; rng = Random.Xoshiro(1))
    drawsr, _ = NoLimits.mcem_e_step(dmr, θ, mc, nothing; rng = Random.Xoshiro(1))
    @test_throws r"supports only MCEM; the prior-aware MCEMMAP" NoLimits.mcem_e_step(dm0, θ, NoLimits.MCEMMAP(; progress = false), nothing)
    @test all(NoLimits.get_draws(a) == NoLimits.get_draws(b) for (a, b) in zip(draws0, drawsr))
    q(d; kw...) = NoLimits.mcem_q_objective_and_gradient(d, θ, draws0; serialization = ser, kw...)
    @test q(dm1)[1] == q(dm0)[1]
    @test collect(q(dm1)[2]) == collect(q(dm0)[2])
    @test q(dmv)[1] ≈ q(dmd)[1] rtol = 1.0e-12
    @test collect(q(dmv)[2]) ≈ collect(q(dmd)[2]) rtol = 1.0e-10
    @test !(q(dmr)[1] ≈ q(dm0)[1])
    # v = 0 equals deletion at fixed draws: drop s2's coordinate from experiment A's draws;
    # the values differ by s2's prior term only, which does not depend on a and σ.
    _, bis0, _ = NoLimits.build_re_batch_infos(dm0, NamedTuple())
    rc = NoLimits.get_laplace_cache(NoLimits.get_re_group_info(dm0))
    ri = findfirst(==(:η_s), NoLimits.get_re_names(rc))
    ia = batch_of(bis0, 1)
    rinfo = NoLimits.get_re_info(bis0[ia])[ri]
    lid = only(NoLimits.get_ind_level_ids(rc)[2][ri])
    s2 = NoLimits.get_ranges(rinfo)[NoLimits.get_level_to_index(NoLimits.get_re_map(rinfo))[lid]]
    keep = setdiff(1:NoLimits.get_n_b(bis0[ia]), s2)
    _, bisdel, _ = NoLimits.build_re_batch_infos(dmdel, NamedTuple())
    draws_del = [
        1 in NoLimits.get_batch_individuals(b) ?
            NoLimits.RandomEffectPosteriorSample(NoLimits.get_draws(draws0[ia])[keep, :], nothing, nothing, :mcmc) :
            draws0[3 - ia] for b in bisdel
    ]
    gz = q(dmz; free_names = [:a, :σ])[2]
    gdel = NoLimits.mcem_q_objective_and_gradient(dmdel, θ, draws_del; serialization = ser, free_names = [:a, :σ])[2]
    @test collect(gz) ≈ collect(gdel) rtol = 1.0e-10
    # MCEM importance sampling: draws and IS weights ignore the likelihood weights.
    mis = NoLimits.MCEM(; e_step = NoLimits.MCEM_IS(; n_samples = 20), maxiters = 2, progress = false)
    is0, _ = NoLimits.mcem_e_step(dm0, θ, mis, nothing; rng = Random.Xoshiro(3))
    isr, _ = NoLimits.mcem_e_step(dmr, θ, mis, nothing; rng = Random.Xoshiro(3))
    @test all(NoLimits.get_draws(a) == NoLimits.get_draws(b) for (a, b) in zip(is0, isr))
    @test all(NoLimits.get_log_weights(a) == NoLimits.get_log_weights(b) for (a, b) in zip(is0, isr))
    @testset "centering primitives equal the fits' centering step" begin
        # η_e has levels with different weights in dmr, so `a` is paired with η_s there
        @test NoLimits.em_centering_pairs(dm0) == [(fe = :a, re = :η_e, k = 0, mode = :add)]
        pr = NoLimits.em_centering_pairs(dmr; method = NoLimits.MCEM())
        @test pr == NoLimits.em_centering_pairs(dmr) == [(fe = :a, re = :η_s, k = 0, mode = :add)]
        @test isempty(NoLimits.em_centering_pairs(dmr; constants = (; a = 1.0)))
        _, str = NoLimits.mcem_e_step(dmr, θ, mc, nothing; rng = Random.Xoshiro(1))
        dr, st = deepcopy(NoLimits.mcem_e_step(dmr, θ, mc, str; rng = Random.Xoshiro(4)))
        θ1 = ComponentArray(merge(NamedTuple(θ), (; ω_s = 0.45)))   # the post-M-step θ
        sums = NoLimits.em_centering_sums(dmr, θ1, dr, pr)
        # sites: one DataModel per experiment, and the per-batch form
        _, bisr, _ = NoLimits.build_re_batch_infos(dmr, NamedTuple())
        site(e) = NoLimits.em_centering_sums(mk(df[df.EXP .== e, :]; likelihood_weights = :vr), θ1, [dr[batch_of(bisr, e == "A" ? 1 : 3)]], pr)
        for s in (site("A"), site("B")), (a, b) in ((s.η_s.N, sums.η_s.N), (s.η_s.D, sums.η_s.D))
            @test !(a ≈ b)
        end
        @test site("A").η_s.N .+ site("B").η_s.N ≈ sums.η_s.N rtol = 1.0e-10
        @test site("A").η_s.D .+ site("B").η_s.D ≈ sums.η_s.D rtol = 1.0e-10
        @test sum(NoLimits.em_centering_sums(dmr, θ1, dr, pr, i).η_s.N for i in eachindex(dr)) ≈ sums.η_s.N rtol = 1.0e-10
        @test_throws ArgumentError NoLimits.em_centering_sums(dmr, θ1, dr, pr, 0)
        # MCEM: `_mcem_center!` on copies of the same E-step state
        smp, lp = deepcopy(st.samples_by_batch), deepcopy(st.last_params)
        θm = NoLimits._mcem_center!(pr, θ1, dmr, st.batch_infos, smp, nothing, st.proposal_blocks, lp, st.const_cache, st.cache1, st.re_names)
        step = NoLimits.em_centering_step(pr, θ1, sums)
        @test step.shifts.a != 0
        @test step.θ.a ≈ θm.a rtol = 1.0e-10
        @test step.θ.ω_s == θm.ω_s
        NoLimits.em_center!(dr, st, pr, step.shifts)
        bv(x) = x isa NoLimits._AdaptiveMHState ? x.b_current : x isa NoLimits._SaemixMHState ? x.b :
            x isa NamedTuple ? collect(Float64, values(x)) : x
        for bi in eachindex(dr)
            @test NoLimits.get_draws(dr[bi]) ≈ smp[bi] rtol = 1.0e-10   # shifted once
            @test st.samples_by_batch[bi] ≈ smp[bi] rtol = 1.0e-10
            @test bv(st.last_params[bi]) ≈ bv(lp[bi]) rtol = 1.0e-10
        end
        # γ = 1 reaches the optimum along the ridge: the recomputed shift vanishes
        @test abs(NoLimits.em_centering_step(pr, step.θ, NoLimits.em_centering_sums(dmr, step.θ, dr, pr)).shifts.a) < 1.0e-10
        # importance sampling: weighted draws and the proposal means
        p0 = NoLimits.em_centering_pairs(dm0)
        _, ist = NoLimits.mcem_e_step(dm0, θ, mis, nothing; rng = Random.Xoshiro(3))
        idr, ist = deepcopy(NoLimits.mcem_e_step(dm0, θ, mis, ist; rng = Random.Xoshiro(5)))
        smp, lp, blk = deepcopy(ist.samples_by_batch), deepcopy(ist.last_params), deepcopy(ist.proposal_blocks)
        blk0 = deepcopy(blk)
        wts = [exp.(NoLimits.get_log_weights(d)) for d in idr]
        θm = NoLimits._mcem_center!(p0, θ1, dm0, ist.batch_infos, smp, wts, blk, lp, ist.const_cache, ist.cache1, ist.re_names)
        step = NoLimits.em_centering_step(p0, θ1, NoLimits.em_centering_sums(dm0, θ1, idr, p0))
        @test step.shifts.a != 0
        @test step.θ.a ≈ θm.a rtol = 1.0e-10
        NoLimits.em_center!(idr, ist, p0, step.shifts)
        for bi in eachindex(idr)
            @test ist.samples_by_batch[bi] ≈ smp[bi] rtol = 1.0e-10
            @test all(b1.μ_run ≈ b2.μ_run for (b1, b2) in zip(ist.proposal_blocks[bi], blk[bi]))
            @test !all(b1.μ_run ≈ b0.μ_run for (b1, b0) in zip(ist.proposal_blocks[bi], blk0[bi]))
            @test bv(ist.last_params[bi]) ≈ bv(lp[bi]) rtol = 1.0e-10
        end
        # SAEM: `_saem_center!` with the draws as chains, SA step γ, and a log-normal (:lnmul)
        # pair that also moves the smoothed closed-form statistics
        _, sst = NoLimits.mcem_e_step(dmr, θ, mc, nothing; rng = Random.Xoshiro(1))
        sdr, sst = deepcopy(NoLimits.mcem_e_step(dmr, θ, mc, sst; rng = Random.Xoshiro(4)))
        S = size(NoLimits.get_draws(sdr[1]), 2)
        stats0 = NoLimits.saem_closed_form_mstep(dmr, NoLimits.saem_sufficient_statistics(dmr, θ, sdr), nothing, θ, 1.0).new_smoothed_state
        for ps in (pr, [(fe = :a, re = :η_s, k = 0, mode = :lnmul)])
            d2 = deepcopy(sdr)
            chains = [[collect(c) for c in eachcol(NoLimits.get_draws(d))] for d in d2]
            θs, ss = NoLimits._saem_center!(
                ps, θ1, dmr, sst.batch_infos, [c[1] for c in chains], chains, [fill(nothing, S) for _ in chains],
                (; snaps = Any[]), sst.const_cache, sst.cache1, sst.re_names, S, 0.7, stats0
            )
            stp = NoLimits.em_centering_step(ps, θ1, NoLimits.em_centering_sums(dmr, θ1, d2, ps); γ = 0.7, smoothed_state = stats0)
            @test stp.shifts.a != 0
            @test stp.θ.a ≈ θs.a rtol = 1.0e-10
            @test stp.smoothed_state.re.η_s.mean ≈ ss.re.η_s.mean rtol = 1.0e-10
            @test stp.smoothed_state.re.η_s.second ≈ ss.re.η_s.second rtol = 1.0e-10
            @test (stp.smoothed_state.re.η_s.mean == stats0.re.η_s.mean) == (ps === pr)
            NoLimits.em_center!(d2, deepcopy(sst), ps, stp.shifts)
            @test all(reduce(hcat, chains[bi]) ≈ NoLimits.get_draws(d2[bi]) for bi in eachindex(d2))
        end
    end
    # closed form: σ² = Σ v_i SS_i / Σ v_i n_i, ω from the RE statistics without v
    sv, sd = NoLimits.saem_sufficient_statistics(dmv, θ, draws0), NoLimits.saem_sufficient_statistics(dmd, θ, draws0)
    @test sv.outcome.y.s1 ≈ sd.outcome.y.s1 rtol = 1.0e-12
    @test sv.outcome.y.n ≈ sd.outcome.y.n
    sr, s0 = NoLimits.saem_sufficient_statistics(dmr, θ, draws0), NoLimits.saem_sufficient_statistics(dm0, θ, draws0)
    @test sr.re.η_s.second ≈ s0.re.η_s.second rtol = 1.0e-12
    @test sr.outcome.y.n / s0.outcome.y.n ≈ sum([0.5, 3.0, 1.5, 0.25]) / 4
    upd, _ = NoLimits.saem_closed_form_mstep(dmr, sr, nothing, θ, 1.0)
    θcf = ComponentArray(merge(NamedTuple(θ), (; σ = upd.σ)))
    gσ(d) = NoLimits.mcem_q_objective_and_gradient(
        d, θcf, draws0; free_names = [:σ], scale = :untransformed, serialization = ser
    )[2][:σ]
    @test abs(gσ(dmr)) < 1.0e-6
    @test abs(gσ(dm0)) > 1.0e-3
    llc0 = NoLimits.build_ll_cache(dm0; serialization = ser, force_saveat = true)
    saem = NoLimits.SAEM(; louis_draws = 50, maxiters = 3, q_store_max = 2)
    fit_s(d) = fit_model(d, saem; serialization = ser, rng = Random.Xoshiro(2), store_eb_modes = false)
    @test collect(NoLimits.get_params(fit_s(dm1); scale = :transformed)) ==
        collect(NoLimits.get_params(fit_s(dm0); scale = :transformed))
    for mfit in (saem, NoLimits.MCEM(; maxiters = 2, progress = false))
        fit(d; kw...) = fit_model(d, mfit; serialization = ser, rng = Random.Xoshiro(2), store_eb_modes = false, kw...)
        # the reported EBEs are the modes of the unweighted conditional posterior at θ̂
        rw = fit(dmr; store_eb_modes = true)
        θw = NoLimits.get_params(rw; scale = :untransformed)
        modes(d) = first(NoLimits._compute_bstars(d, θw, NamedTuple(), llc0, NoLimits._default_ebe_options(), Random.Xoshiro(1)))
        stored = NoLimits.get_eb_modes(NoLimits.get_result(rw))
        @test all(isapprox.(stored, modes(dm0); rtol = 1.0e-5, atol = 1.0e-7))
        @test !all(isapprox.(stored, modes(dmr); rtol = 1.0e-5, atol = 1.0e-7))
    end
    # Centering under likelihood_weights (#626). With (ω_e, ω_s, σ) fixed, the weighted score
    # Σ_i v_i E[∂ℓ_i/∂a] is linear in a (Gaussian conditioning per experiment); SAEM and MCEM
    # with their default centering reach its root.
    function wscore_a(a)
        s = 0.0
        for e in unique(df.EXP)
            rows = findall(==(e), df.EXP)
            Z = hcat(ones(length(rows)), [df.SUBJ[r] == sj ? 1.0 : 0.0 for r in rows, sj in unique(df.SUBJ[rows])])
            G = Diagonal([θ.ω_e^2, θ.ω_s^2, θ.ω_s^2])
            res = df.y[rows] .- a .- 0.2 .* df.t[rows]
            s += sum(df.vr[rows] .* (res .- Z * (G * Z' * ((Z * G * Z' + θ.σ^2 * I) \ res)))) / θ.σ^2
        end
        return s
    end
    a_w = -wscore_a(0.0) / (wscore_a(1.0) - wscore_a(0.0))
    # Mean over 20 seeds: one fit has a Monte Carlo sd of 0.03 (SAEM) and 0.02 (MCEM with
    # 400 draws per E-step; 0.1 with the default 25).
    for (M, kw) in ((NoLimits.SAEM, (;)), (NoLimits.MCEM, (; sample_schedule = 400)))
        @testset "centering with likelihood_weights: $(nameof(M))" begin
            a_fit = map(1:20) do seed
                rc_ = fit_model(
                    dmr, M(; progress = false, louis = false, kw...); serialization = ser, rng = Random.Xoshiro(seed),
                    store_eb_modes = false, constants = (; ω_e = θ.ω_e, ω_s = θ.ω_s, σ = θ.σ)
                )
                NoLimits.get_params(rc_; scale = :untransformed).a
            end
            @test sum(a_fit) / 20 ≈ a_w atol = 0.03
        end
    end
    # Louis information (#441) at fixed θ and fixed draws vs per-draw ForwardDiff oracles:
    # A = Σ_b (-E[∇²ℓ_w] - Cov(∇ℓ_w, ∇ℓ_u)), B = Σ_b E[∇ℓ_w]E[∇ℓ_w]ᵀ.
    # the draws of the dm0 batch that holds the first individual of batch bi
    dr0(bis, bi) = NoLimits.get_draws(draws0[batch_of(bis0, first(NoLimits.get_batch_individuals(bis[bi])))])
    function louis_AB(d; segments = 0)
        fe = NoLimits.get_fixed(model)
        θt = NoLimits.get_transform(fe)(θ)
        _, bis, cc = NoLimits.build_re_batch_infos(d, NamedTuple())
        lmap = NoLimits._LouisThetaMap(getaxes(θt), θt, getaxes(θt), collect(propertynames(θt)), NoLimits.get_inverse_transform(fe))
        x = collect(θt)
        st = NoLimits._louis_init(d, bis, lmap, cc, x; ode_args = (), ode_kwargs = NamedTuple(), serialization = ser, segments = segments)
        NoLimits._louis_average!(st, d, bis, x, bi -> eachcol(dr0(bis, bi)), _ -> nothing, ser)
        return (NoLimits._louis_matrices(st.S, st.Δw, st.Δu, d, bis)..., st.Aseg)
    end
    # The pair (a, η) is differentiated in the latent φ = η + a (Jacobian 1). The row of a is
    # written out: φ removes a from the observation term, and the weighted score in a is the
    # derivative of the paired RE's prior Σ_k v_k log N(φ_k - a; 0, ω) with level weights v_k (#627).
    # Weights that differ on the level (#661): v_k is their mean c (equal numbers of observations),
    # and the row of a also takes Σ_i (v_i - c) ∂ℓ_i/∂a at fixed η, here from the complete-data
    # log-likelihoods (a is not in the prior).
    function louis_oracle(d, re, ω)
        fe = NoLimits.get_fixed(model)
        θt = NoLimits.get_transform(fe)(θ)
        θu(x) = NoLimits.get_inverse_transform(fe)(ComponentArray(x, getaxes(θt)))
        _, bis, cc = NoLimits.build_re_batch_infos(d, NamedTuple())
        ds, x, p = NoLimits._sampling_dm(d), collect(θt), length(θt)
        vi = something(NoLimits.get_likelihood_weights(d), ones(4))
        e1 = [i == 1 for i in 1:p]
        re_names = NoLimits.get_re_names(NoLimits.get_random(model))
        A, B = zeros(p, p), zeros(p, p)
        for (bi, info) in enumerate(bis)
            inds = NoLimits.get_batch_individuals(info)
            ix = NoLimits._cs_batch_indices(info, re_names, re, 0)
            # η_e: one level per batch; η_s: one level per individual
            mixed = re === :η_e && !allequal(vi[inds])
            lv = re === :η_e ? [mixed ? sum(vi[inds]) / length(inds) : vi[first(inds)]] : vi[inds]
            sh = [(ix, :a, false)]
            shift(θn, fe, mul) = mul ? log(getproperty(θn, fe)) : getproperty(θn, fe)
            function eta(φ, θn)
                v = eltype(θn).(φ)
                for (ix, fe, mul) in sh
                    v[ix] .-= shift(θn, fe, mul)
                end
                return v
            end
            D = dr0(bis, bi)
            Φ = copy(D)
            for (ix, fe, mul) in sh
                Φ[ix, :] .+= shift(θ, fe, mul)
            end
            lw(φ) = x -> complete_data_loglikelihood(d, info, θu(x), eta(φ, θu(x)); const_cache = cc)
            lu(φ) = x -> complete_data_loglikelihood(ds, info, θu(x), eta(φ, θu(x)); const_cache = cc)
            pv(φ) = x -> sum(lv[k] * logpdf(Normal(0.0, getproperty(θu(x), ω)), φ[ix[k]] - θu(x).a) for k in eachindex(ix))
            rem_a(φ) = function (x)
                θn = θu(x)
                η = eta(φ, θn)
                return ForwardDiff.derivative(0.0) do t
                    θp = ComponentArray(collect(θn) .+ t .* e1, getaxes(θn))
                    complete_data_loglikelihood(d, info, θp, η; const_cache = cc) -
                        lv[1] * complete_data_loglikelihood(ds, info, θp, η; const_cache = cc)
                end
            end
            # a is the first coordinate
            sw(φ) = x -> vcat(
                ForwardDiff.gradient(pv(φ), x)[1] + (mixed ? rem_a(φ)(x) : 0.0), ForwardDiff.gradient(lw(φ), x)[2:end]
            )
            gw = [sw(Φ[:, s])(x) for s in axes(Φ, 2)]
            gu = [ForwardDiff.gradient(lu(Φ[:, s]), x) for s in axes(Φ, 2)]
            Hw = [ForwardDiff.jacobian(sw(Φ[:, s]), x) for s in axes(Φ, 2)]
            Δw, Δu = sum(gw) / length(gw), sum(gu) / length(gu)
            cov_wu = sum(gw[s] * gu[s]' for s in eachindex(gw)) / length(gw) - Δw * Δu'
            A .+= -sum(Hw) / length(Hw) .- cov_wu
            B .+= Δw * Δw'
        end
        return A, B
    end
    # a is paired with η_e; with weights that differ within an experiment with η_s, whose
    # levels (one individual each) carry one weight
    shifted_re(d) = only(NoLimits._louis_shift_pairs(d, [:a, :ω_e, :ω_s, :σ])).re
    @test NoLimits._cs_mixed_weight_res(dmr) == [:η_e]
    @test isempty(NoLimits._cs_mixed_weight_res(dme)) && isempty(NoLimits._cs_mixed_weight_res(dm0))
    # #661: subject s1 under two IDs with different weights, so the weights differ on a level of
    # both random effects. Louis shifts a on η_e, with a constant c per level (the mean weight)
    # and the observation scores under the remainders v_i - c; SAEM and MCEM do not center a.
    dfm = vcat(df, dup)
    dfm.vr[dfm.ID .== 5] .= 2.0
    dmm = mk(dfm; likelihood_weights = :vr)
    @test NoLimits._cs_mixed_weight_res(dmm) == [:η_e, :η_s]
    @test isempty(NoLimits._saem_detect_centering_pairs(dmm, [:a]; skip_res = [:η_e, :η_s]))
    for (d, re, ω) in ((dm0, :η_e, :ω_e), (dme, :η_e, :ω_e), (dmr, :η_s, :ω_s), (dmm, :η_e, :ω_e))
        @test shifted_re(d) == re
        (A, B), (A0, B0) = louis_AB(d), louis_oracle(d, re, ω)
        @test A ≈ A0 rtol = 1.0e-10
        @test B ≈ B0 rtol = 1.0e-10
    end
    @test !(louis_AB(dmr)[1] ≈ louis_AB(dmr)[1]')   # the weighted A is not symmetric
    @test louis_AB(dm1)[1] ≈ louis_AB(dm0)[1] rtol = 1.0e-14   # v ≡ 1: plain Louis
    # a single Monte Carlo error segment (#584) reproduces A, weighted or not
    for d in (dm0, dmr)
        A1, _, Aseg1 = louis_AB(d; segments = 1)
        @test Aseg1[:, :, 1] ≈ A1 rtol = 1.0e-12
    end
    # Post-fit draws of a Laplace fit come from the unweighted conditional posterior at θ̂.
    # (a weighted fit stores the modes of its weighted integrand; its draws equal those of an
    # unweighted fit at the same θ, whose stored modes are the unweighted ones)
    eb(d) = NoLimits.empirical_bayes(NoLimits.build_fit_context(d), θ)
    fr(d) = NoLimits.build_fit_result(
        d, NoLimits.Laplace(), θ; kind = :frequentist_re, objective = 0.0, eb_modes = eb(d),
        fit_kwargs = (; rng = Random.Xoshiro(9))
    )
    sw_ = sample_random_effects(dmr, fr(dmr); n_samples = 4, rng = Random.Xoshiro(7))
    s0_ = sample_random_effects(dm0, fr(dm0); n_samples = 4, rng = Random.Xoshiro(7))
    for re in (:η_e, :η_s)
        @test getproperty(sw_, re)[!, end] ≈ getproperty(s0_, re)[!, end] rtol = 1.0e-6
    end
    # Stored modes are reused only for the fit's own DataModel; dm0 recomputes them (F30).
    @test sample_random_effects(dm0, fr(dmr); n_samples = 4, rng = Random.Xoshiro(7)).η_s[!, end] ≈ s0_.η_s[!, end] rtol = 1.0e-6
    @test_throws ArgumentError fit_model(dmr, NoLimits.SAEM(; louis_draws = 50, suffstats = (args...) -> nothing))
    @test_throws ArgumentError fit_model(dmr, NoLimits.MCMC(; sampler = MH()))

    # No random effects: MLE, Wald sandwich by default, CV totals weighted by v.
    mn = fx_nore_model()
    dfn = copy(fx_nore_df())
    dfn.v1 = ones(nrow(dfn))
    dfn.v = [id == 1 ? 2.0 : 1.0 for id in dfn.ID]
    dupn = dfn[dfn.ID .== 1, :]
    dupn.ID .= maximum(dfn.ID) + 1
    mkn(d; kw...) = DataModel(mn, d; primary_id = :ID, time_col = :t, kw...)
    θn = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(mn))
    vw, gw = og(NoLimits.MLE(), mkn(dfn; likelihood_weights = :v), θn)
    vd, gd = og(NoLimits.MLE(), mkn(vcat(dfn, dupn)), θn)
    @test vw ≈ vd rtol = 1.0e-12
    @test collect(gw) ≈ collect(gd) rtol = 1.0e-10
    rn = fit_model(mkn(dfn; likelihood_weights = :v), NoLimits.MLE(); serialization = ser)
    @test NoLimits.get_uq_diagnostics(compute_uq(rn; method = :wald, rng = Random.Xoshiro(1))).vcov == :sandwich
    @test_throws r"vcov = :hessian.*batch `weights` only" compute_uq(rn; method = :wald, vcov = :hessian)
    @test_throws r"method = :profile.*likelihood_weights" compute_uq(rn; method = :profile)
    cv = cross_validate(mkn(dfn; likelihood_weights = :v), 2; rng = Random.MersenneTwister(3))
    sw = get_obs_scores(fit_cv(cv, NoLimits.MLE(); rng = Random.MersenneTwister(1)))
    @test sw.weight == [id == 1 ? 2.0 : 1.0 for id in sw.individual]
end

@testset "empirical Bayes modes in large units" begin
    # unit of the outcome and of the random effect; with 1e11 the gradient is below 1e-8 at 0 already
    for U in (1.0e6, 1.0e11)
        df = copy(fx_re_df())
        df.y .*= U
        dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
        θ = copy(NoLimits.get_θ0_untransformed(dm.model.fixed.fixed))
        θ.a, θ.σ, θ.ω = 0.0, 0.1U, 0.5U
        bs = NoLimits.empirical_bayes(dm, θ; ebe_options = NoLimits.EBEOptions(), serialization = _SER)
        exact = [sum(g.y) / θ.σ^2 / (nrow(g) / θ.σ^2 + 1 / θ.ω^2) for g in groupby(df, :ID)]
        @test sort([only(b) for b in bs]) ≈ sort(exact) rtol = 1.0e-6     # `bs` is in batch order
    end
end

@testset "objective_and_gradient of a model built in the same call" begin
    # the helper is newer than the calling function; fit_model accepts such a model
    function build_and_evaluate()
        model = Core.eval(
            @__MODULE__, :(
                @Model begin
                    @helpers begin
                        sq(x) = x^2
                    end
                    @fixedEffects begin
                        a = RealNumber(0.5)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @formulas begin
                        y ~ Normal(sq(a), 1.0)
                    end
                end
            )
        )
        dm = DataModel(model, DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [0.1, 0.9]); primary_id = :ID, time_col = :t)
        return objective_and_gradient(NoLimits.MLE(), dm, ComponentArray(a = 0.5))
    end
    v, g = build_and_evaluate()
    @test v ≈ sum(logpdf.(Normal(0.25, 1.0), [0.1, 0.9]))
    @test g.a ≈ sum([0.1, 0.9] .- 0.25)
end
