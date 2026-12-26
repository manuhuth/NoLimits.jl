using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using Lux
using ForwardDiff
import FiniteDifferences
using SciMLBase
using Roots
import Bijectors
using DataInterpolations
using LinearAlgebra
using Random

import NoLimits: loglikelihood

@testset "loglikelihood ODE" begin
    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.4)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @preDifferentialEquation begin
            pre = sat(a + η)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1^2 + pre
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(log1p(x1(t)^2), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.1]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η_list = [ComponentArray((η = 0.2,))]

    ll1 = loglikelihood(dm, θ, η_list)
    ll2 = loglikelihood(dm, θ, η_list)
    @test ll1 == ll2

    # A single cache keeps its own solver settings under EnsembleThreads.
    crude = (; abstol = 1.0e-1, reltol = 1.0e-1)
    c = build_ll_cache(dm; ode_kwargs = crude)
    ll_c = loglikelihood(dm, θ, η_list; cache = c, serialization = EnsembleSerial())
    @test ll_c != ll1
    @test ll_c == loglikelihood(dm, θ, η_list; ode_kwargs = crude)
    @test loglikelihood(dm, θ, η_list; cache = c, serialization = EnsembleThreads()) == ll_c
end

@testset "loglikelihood threading (non-ODE)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(exp(a + η), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    η_list = [ComponentArray((η = 0.1,)), ComponentArray((η = -0.1,))]

    ll_serial = loglikelihood(dm, θ, η_list)
    ll_thread = loglikelihood(dm, θ, η_list; serialization = EnsembleThreads())
    ll_thread_cached = loglikelihood(
        dm, θ, η_list; serialization = EnsembleThreads(),
        cache = build_ll_cache(dm; nthreads = Threads.maxthreadid())
    )
    # Regression (single-thread MCMC crash): EnsembleThreads must also accept a
    # SCALAR `_LLCache`, not only a Vector of per-thread caches. `build_ll_cache`
    # with the serial default returns one `_LLCache`; passing it with
    # EnsembleThreads previously threw `MethodError: length(::_LLCache)`. That
    # branch is only reached when `maxthreadid() == 1` (e.g. a single-thread MCMC
    # fit), so the suite (run multi-threaded) never exercised it. This assertion
    # is thread-count-independent.
    scalar_cache = build_ll_cache(dm)
    @test scalar_cache isa NoLimits._LLCache
    ll_thread_scalar = loglikelihood(
        dm, θ, η_list;
        serialization = EnsembleThreads(), cache = scalar_cache
    )
    @test ll_serial == ll_thread
    @test ll_serial == ll_thread_cached
    @test ll_serial == ll_thread_scalar
end

const _XSTACK_CALLS = Ref(0)
@testset "row-batched network calls in @formulas (#406)" begin
    chain = Chain(Dense(3 => 4, tanh), WrappedFunction(x -> (_XSTACK_CALLS[] += 1; x)), Dense(4 => 2))
    # subtracts the batch mean: not sample-wise, so it must stay per row
    mixchain = Chain(Dense(3 => 2), WrappedFunction(x -> x .- sum(x; dims = 2) ./ size(x, 2)))
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5; scale = :log)
            ω = RealNumber(0.3; scale = :log)
            ζ = NNParameters(chain; function_name = :NNR, calculate_se = false)
            κ = NNParameters(mixchain; function_name = :NNM, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
            w = Covariate()
            c = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            # a network head on a constant covariate: one stacked call for all levels
            η = RandomEffect(Normal(0.1 * NNR(c, ζ)[1], ω); column = :ID)
        end
        @formulas begin
            h = z .* w
            μ = NNR(h, ζ)[1] + NNM(z, κ)[2] + 0.3 * NNR(c, ζ)[2] + η
            q = w > 0 ? NNR(z, ζ)[2] : 0.0
            y ~ Normal(μ + q, σ)
            y2 ~ Normal(NNR(z .+ η, ζ)[1], σ)
        end
    end
    rng = Random.Xoshiro(3)
    df = DataFrame(ID = [1, 1, 1, 1, 2, 2, 2, 3], t = [0.0, 1, 2, 3, 0, 1, 2, 0])
    df.z = [randn(rng, 3) for _ in 1:8]
    df.w = randn(rng, 8)
    df.y = Union{Missing, Float64}[randn(rng, 8)...]
    df.y[2] = missing
    df.y2 = randn(rng, 8)
    df.c = [[0.1, -0.2, 0.3] .* id for id in df.ID]
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    rb = model.formulas.rowbatch
    θ = get_θ0_untransformed(model.fixed.fixed)
    # the RE-free per-row calls NNR(h, ζ) and NNM(z, κ); the conditional and η-dependent ones stay
    @test length(rb.static(θ, NamedTuple(), get_model_funs(model), get_helper_funs(model))) == 2
    c_on = build_ll_cache(dm)
    NoLimits._ROWBATCH[] = false
    c_off = build_ll_cache(dm)
    NoLimits._ROWBATCH[] = true
    @test c_on.rowbatch_ok == [true true false; false false false]
    @test !any(c_off.rowbatch_ok)

    ηs = [ComponentArray((η = v,)) for v in (0.2, -0.1, 0.4)]
    ll(c) = θv -> sum(NoLimits._loglikelihood_individual(dm, i, θv, ηs[i], c) for i in 1:3)
    @test isapprox(ll(c_on)(θ), ll(c_off)(θ); rtol = 1.0e-12)
    @test isapprox(ForwardDiff.gradient(ll(c_on), θ), ForwardDiff.gradient(ll(c_off), θ); rtol = 1.0e-10)
    llη(c) = v -> NoLimits._loglikelihood_individual(dm, 1, θ, ComponentArray((η = v[1],)), c)
    @test isapprox(ForwardDiff.gradient(llη(c_on), [0.2]), ForwardDiff.gradient(llη(c_off), [0.2]); rtol = 1.0e-12)
    # Float64 weights with dual random effects: the batched results are not promoted
    vrows = c_on.vary_cache[1]
    vals = NoLimits._rowbatch_values(rb, θ, NamedTuple(), c_on, vrows, 1)
    @test eltype(first(vals.__nl_rb_1)) == Float64 && length(vals.__nl_rb_1) == 4
    # threaded and serial evaluation agree bitwise
    @test loglikelihood(dm, θ, ηs; serialization = EnsembleSerial()) ==
        loglikelihood(dm, θ, ηs; serialization = EnsembleThreads(), cache = build_ll_cache(dm; nthreads = Threads.maxthreadid()))
    # NNR(c, ζ) is row-invariant: evaluated once per θ and individual (`prede.__refree`)
    @test rb.refree !== nothing
    # a Laplace fit (values reused across the inner solves at one θ) is unchanged
    function fit(on)
        NoLimits._ROWBATCH[] = on
        r = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 3,)))
        NoLimits._ROWBATCH[] = true
        return r
    end
    r_on, r_off = fit(true), fit(false)
    @test isapprox(get_objective(r_on), get_objective(r_off); rtol = 1.0e-9)
    @test isapprox(collect(get_params(r_on; scale = :transformed)), collect(get_params(r_off; scale = :transformed)); rtol = 1.0e-7)

    # Across individuals: one stacked call per (site, f, w) group for all individuals,
    # including the one-row individual 3 (the mean-subtracting NNM stays per individual).
    @test c_on.xstack_ok == (rows = [true, false], static = [true], re = [true])
    @test c_off.xstack_ok == (rows = [false, false], static = [false], re = [false])
    tab = NoLimits._refree_table(dm, θ, 1:3, c_on)
    flat(rows) = reduce(vcat, reduce(vcat, collect(values(rows))))
    for i in 1:3
        a, b = NoLimits._refree_values(rb, dm, i, θ, c_on), tab.rf[i]
        @test typeof(a) == typeof(b)
        @test isapprox(flat(a.rows), flat(b.rows); rtol = 1.0e-12)
        @test isapprox(a.static.__nl_rs_1, b.static.__nl_rs_1; rtol = 1.0e-12)
    end
    # the @randomEffects head is read from the table
    bld = create_random_effect_distribution(model.random.random)
    mf, hf = get_model_funs(model), get_helper_funs(model)
    cc2 = NoLimits.get_const_cov(get_individuals(dm)[2])
    @test isapprox(mean(bld(θ, cc2, NoLimits._tab_mf(mf, tab, 2), hf).η), mean(bld(θ, cc2, mf, hf).η); rtol = 1.0e-12)
    # mini-batching: only the individuals of the active batches
    @test NoLimits._refree_table(dm, θ, [1, 3], c_on).pos == [1, 0, 2]
    # the Float32 twin (#412) never reads the @formulas values: only the @randomEffects head is stacked
    tab32 = NoLimits._refree_table(dm, θ, 1:3, build_ll_cache(dm; _twin = NoLimits._float32_data_model(dm)))
    @test all(r -> r.rows === nothing && r.static === nothing, tab32.rf) && tab32.re !== nothing
    # stacked and per-individual values give the same fits for every estimator
    for m in (
            NoLimits.FOCEI(; optim_kwargs = (maxiters = 2,)),
            NoLimits.GHQuadrature(; optim_kwargs = (maxiters = 2,)),
            NoLimits.SAEM(; maxiters = 4), NoLimits.MCEM(; maxiters = 2),
            NoLimits.VEM(; optim_kwargs = (maxiters = 2,)),
        )
        NoLimits._ROWBATCH[] = true
        _XSTACK_CALLS[] = 0
        a = fit_model(dm, m; rng = Random.Xoshiro(1))
        n_on = _XSTACK_CALLS[]
        NoLimits._ROWBATCH[] = false
        _XSTACK_CALLS[] = 0
        b = fit_model(dm, m; rng = Random.Xoshiro(1))
        NoLimits._ROWBATCH[] = true
        @test n_on < _XSTACK_CALLS[]
        @test isapprox(collect(get_params(a; scale = :transformed)), collect(get_params(b; scale = :transformed)); rtol = 1.0e-6)
    end
end

@testset "network calls stacked across individuals (#406)" begin
    chain = Chain(Dense(2 => 3, tanh), WrappedFunction(x -> (_XSTACK_CALLS[] += 1; x)), Dense(3 => 1))
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5; scale = :log)
            ζ = NNParameters(chain; function_name = :NNC, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @formulas begin
            y ~ Normal(NNC([z, t], ζ)[1], σ)
        end
    end
    rng = Random.Xoshiro(5)
    # one row per individual (as one image per individual) next to several rows
    df = DataFrame(ID = [1, 2, 3, 4, 4, 4], t = [0.0, 0, 0, 0, 1, 2], z = randn(rng, 6), y = randn(rng, 6))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    cache = build_ll_cache(dm)
    ll(t) = NoLimits.loglikelihood(dm, t, ComponentArray(); cache = cache, serialization = EnsembleSerial())
    _XSTACK_CALLS[] = 0
    v = ll(θ)
    @test _XSTACK_CALLS[] == 1
    _XSTACK_CALLS[] = 0
    g = ForwardDiff.gradient(ll, θ)
    @test _XSTACK_CALLS[] == cld(length(θ), ForwardDiff.pickchunksize(length(θ)))
    NoLimits._ROWBATCH[] = false
    c0 = build_ll_cache(dm)
    _XSTACK_CALLS[] = 0
    v0 = NoLimits.loglikelihood(dm, θ, ComponentArray(); cache = c0, serialization = EnsembleSerial())
    @test _XSTACK_CALLS[] == 6
    g0 = ForwardDiff.gradient(t -> NoLimits.loglikelihood(dm, t, ComponentArray(); cache = c0, serialization = EnsembleSerial()), θ)
    NoLimits._ROWBATCH[] = true
    @test isapprox(v, v0; rtol = 1.0e-12)
    @test isapprox(g, g0; rtol = 1.0e-10)
    r = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 3,)))
    NoLimits._ROWBATCH[] = false
    r0 = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 3,)))
    NoLimits._ROWBATCH[] = true
    @test isapprox(get_objective(r), get_objective(r0); rtol = 1.0e-10)
end

@testset "chain-rule split of the Laplace and FOCEI gradients (#406)" begin
    # 122 weights, 10 table values per individual: above `_XSPLIT_RATIO`
    chain = Chain(Dense(2 => 24, tanh), WrappedFunction(x -> (_XSTACK_CALLS[] += 1; x)), Dense(24 => 2))
    head = Chain(Dense(1 => 3, tanh), Dense(3 => 1))
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.4; scale = :log)
            ω = RealNumber(0.5; scale = :log)
            a = RealNumber(0.2)
            ζ = NNParameters(chain; function_name = :NNC, calculate_se = false)
            κ = NNParameters(head; function_name = :NNH, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
            c = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            # a network outside the table sites: its weights stay in the batch passes
            η = RandomEffect(Normal(tanh(NNH([c], κ)[1]), ω); column = :ID)
        end
        @formulas begin
            # the table values enter nonlinearly, and through θ (`a`) in a site input
            u = NNC([z, a * t], ζ)
            μ = exp(0.3 * u[1]) * exp(η) + u[2]^2 + NNC([c, 1.0], ζ)[1]
            y ~ Normal(μ, σ)
        end
    end
    rng = Random.Xoshiro(3)
    n = 6
    df = DataFrame(
        ID = repeat(1:n, inner = 4), t = repeat(0.0:3.0, n), z = randn(rng, 4n),
        c = repeat(randn(rng, n), inner = 4), y = randn(rng, 4n) .+ 1
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    @test model.formulas.rowbatch.wcover == [:ζ]
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = build_ll_cache(dm)
    nb = length(batch_infos)
    @test length(NoLimits._xsplit_table(dm, batch_infos, θ, const_cache, ll_cache)[2].w) == length(θ.ζ)
    mkcache() = NoLimits._LaplaceCache(
        nothing,
        NoLimits._LaplaceBStarCache([Float64[] for _ in 1:nb], falses(nb)),
        NoLimits._LaplaceGradCache([Float64[] for _ in 1:nb], fill(NaN, nb), [Float64[] for _ in 1:nb], falses(nb)),
        NoLimits._init_laplace_ad_cache(nb), NoLimits._init_laplace_hess_cache(Float64, nb)
    )
    for (method, hmode) in (
            (NoLimits.Laplace(), NoLimits.ExactHessianCurvature()),
            (NoLimits.FOCEI(), NoLimits.FisherInformationCurvature(true)),
        )
        inner = NoLimits._resolve_inner_options(method.inner, dm)
        ms = NoLimits._resolve_multistart_options(method.multistart, inner)
        og(ser) = NoLimits._laplace_objective_and_grad(
            dm, batch_infos, θ, const_cache, ll_cache, mkcache();
            inner = inner, hessian = method.hessian, cache_opts = method.cache, multistart = ms,
            rng = Random.Xoshiro(0), serialization = ser, hmode = hmode
        )
        og(EnsembleSerial())   # fills the per-cache memos (outcome families)
        _XSTACK_CALLS[] = 0
        o1, g1, bstars = og(EnsembleSerial())
        n1 = _XSTACK_CALLS[]
        _, g2, _ = og(EnsembleThreads())
        NoLimits._XSPLIT[] = false
        _XSTACK_CALLS[] = 0
        o0, g0, _ = og(EnsembleSerial())
        n0 = _XSTACK_CALLS[]
        NoLimits._XSPLIT[] = true
        @test o1 == o0
        @test isapprox(collect(g1), collect(g0); rtol = 1.0e-10)
        @test isapprox(collect(g2), collect(g1); rtol = 1.0e-13)
        @test n1 < n0
        # the batch pass takes the split: weight columns zero, their part in the sink
        xtab, xsplit = NoLimits._xsplit_table(dm, batch_infos, θ, const_cache, ll_cache)
        c = mkcache()
        NoLimits._ba_structures!(c, dm, batch_infos, const_cache)
        NoLimits._kink_memo!(c, batch_infos)
        res = NoLimits._laplace_grad_term(
            dm, batch_infos[1], θ, bstars[1], const_cache, ll_cache, c, 1, nothing;
            hessian = method.hessian, rng = Random.Xoshiro(0), hmode = hmode, use_cache = false,
            xtab = xtab, xsplit = xsplit
        )
        @test !isempty(xsplit.sink[1])
        @test all(iszero, collect(res.grad)[xsplit.w])
        # per-batch scores (Wald sandwich, identifiability): each batch adds its own VJP part
        sb() = [
            collect(
                    NoLimits._laplace_objective_and_grad(
                        dm, batch_infos[bi:bi], θ, const_cache, ll_cache, mkcache();
                        inner = inner, hessian = method.hessian, cache_opts = method.cache, multistart = ms,
                        rng = Random.Xoshiro(0), serialization = EnsembleSerial(), hmode = hmode
                    )[2]
                ) for bi in 1:nb
        ]
        gs = sb()
        NoLimits._XSPLIT[] = false
        gs0 = sb()
        NoLimits._XSPLIT[] = true
        # per-batch modes are solved afresh: about 4e-10 apart, with or without the split
        @test isapprox(sum(gs), collect(g1); rtol = 1.0e-8)
        @test all(k -> isapprox(gs[k], gs0[k]; rtol = 1.0e-12), 1:nb)
    end
end

# ── Invariance oracles ───────────────────────────────────────────────────────
#
# Properties that hold whatever the fit's quality is, so the fixtures stay tiny
# and the tolerance sits on the INVARIANCE rather than on the estimate. These are
# the cheap CI stand-ins for oracles that until now only the external stress run
# (533 cells, hours on a cluster) checked. GHQuadrature's serial-vs-threaded guard
# (#151) follows below; its permutation guard lives in estimation_ghquadrature3_tests.jl.

const _INV_SER = NoLimits.EnsembleSerial()

@testset "objective is invariant to EnsembleSerial vs EnsembleThreads" begin
    # Issue #151: GHQuadrature accumulated batch marginals in completion order under
    # EnsembleThreads, so its objective moved with the thread schedule (relative gaps
    # up to 0.74). Nothing in the suite asserted this for any estimator.
    if Threads.nthreads() < 2
        @info "SKIPPED serial-vs-threaded invariance: needs Threads.nthreads() > 1, " *
            "got $(Threads.nthreads()). Run julia with `-t auto` to exercise it."
        @test true
    else
        # Serial arm = the shared fixture fit, so the method must mirror fixtures.jl.
        cases = (
            (
                "MLE", fx_mle(), fx_nore_dm(),
                NoLimits.MLE(; optim_kwargs = (maxiters = 3,)),
            ),
            (
                "MAP", fx_map(), fx_nore_prior_dm(),
                NoLimits.MAP(; optim_kwargs = (maxiters = 3,)),
            ),
            (
                "Laplace", fx_laplace(), fx_re_dm(),
                NoLimits.Laplace(; optim_kwargs = (maxiters = 3,)),
            ),
            (
                "FOCEI", fx_focei(), fx_re_dm(),
                NoLimits.FOCEI(;
                    multistart_n = 1, multistart_k = 1,
                    optim_kwargs = (maxiters = 3,)
                ),
            ),
            (
                "Pooled", fx_pooled(), fx_re_dm(),
                NoLimits.Pooled(; optim_kwargs = (maxiters = 3,)),
            ),
        )
        # rtol: MLE/MAP/FOCEI/Pooled came out bit-identical over repeats, but the
        # threaded Laplace intermittently drifts (worst observed 9e-10 relative) --
        # the thread schedule perturbs the EB modes and the outer optimizer walks a
        # marginally different path from there. #151-class breakage is O(0.1).
        for (name, res_serial, dm, method) in cases
            @testset "$name" begin
                res_threaded = fit_model(dm, method; serialization = EnsembleThreads())
                @test isapprox(
                    get_objective(res_serial), get_objective(res_threaded);
                    rtol = 1.0e-6
                )
            end
        end

        # Greedy work-pulling assigns individuals to cache slots nondeterministically;
        # per-individual results reduced in index order must stay bit-identical.
        @testset "threaded loglikelihood is bit-identical to serial" begin
            dm_ll = fx_re_dm()
            θ_ll = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm_ll)))
            η_ll = [ComponentArray(η = 0.05 * i) for i in eachindex(get_individuals(dm_ll))]
            ll_of(ser) = x -> NoLimits.loglikelihood(
                dm_ll, ComponentArray(x, getaxes(θ_ll)), η_ll; serialization = ser
            )
            x_ll = collect(θ_ll)
            v_ser = ll_of(_INV_SER)(x_ll)
            g_ser = ForwardDiff.gradient(ll_of(_INV_SER), x_ll)
            for _ in 1:5
                @test ll_of(EnsembleThreads())(x_ll) === v_ser
                @test ForwardDiff.gradient(ll_of(EnsembleThreads()), x_ll) == g_ser
            end
        end

        # #408: `batch_threading` only changes which task fills the per-individual slots of
        # a block-arrow batch (ID + SITE fixture); the slots are reduced in index order.
        @testset "batch_threading is bit-identical" begin
            dm_n = fx_mg_dm()
            _, infos_n, cc_n = NoLimits._build_re_batch_infos(dm_n, NamedTuple())
            θ_n = get_θ0_untransformed(NoLimits.get_model(dm_n).fixed.fixed)
            pool = [build_ll_cache(dm_n) for _ in 1:Threads.maxthreadid()]
            for (bi, info) in enumerate(infos_n)
                st = NoLimits._ba_structure(dm_n, info, cc_n)
                b = collect(range(-0.2, 0.3; length = NoLimits.get_n_b(info)))
                for curv in (NoLimits.ExactHessianCurvature(), NoLimits.FisherInformationCurvature(true))
                    newton = NewtonInner(; curvature = curv, x_abstol = 1.0e-10)
                    s0 = NoLimits._ba_newton_solve(st, dm_n, θ_n, cc_n, pool[1], nothing, b, newton)
                    r0 = NoLimits._ba_grad_batch(st, dm_n, θ_n, s0.u, cc_n, pool[1], nothing, bi; hmode = curv)
                    for _ in 1:3
                        s1 = NoLimits._ba_newton_solve(st, dm_n, θ_n, cc_n, pool[1], pool, b, newton)
                        r1 = NoLimits._ba_grad_batch(st, dm_n, θ_n, s1.u, cc_n, pool[1], pool, bi; hmode = curv)
                        @test s1.u == s0.u
                        @test r1.logf === r0.logf && r1.logdet === r0.logdet
                        @test collect(r1.grad) == collect(r0.grad)
                    end
                end
            end
            # #446: an Optim inner optimizer also solves on the block-arrow structure
            lbfgs = NoLimits.OptimizationOptimJL.LBFGS(
                linesearch = NoLimits.LineSearches.BackTracking(maxstep = 1.0)
            )
            for M in (NoLimits.Laplace, NoLimits.FOCEI), kw in ((;), (; inner_optimizer = lbfgs))
                fit_of(bt) = fit_model(
                    dm_n, M(; optim_kwargs = (maxiters = 3,), batch_threading = bt, kw...);
                    serialization = EnsembleThreads(), rng = MersenneTwister(1)
                )
                r0 = fit_of(false)
                for _ in 1:3
                    r1 = fit_of(true)
                    @test get_objective(r1) === get_objective(r0)
                    @test collect(NoLimits.get_params(r1; scale = :untransformed)) ==
                        collect(NoLimits.get_params(r0; scale = :untransformed))
                end
            end
        end

        # #194/#326: the drift only ever showed up on nonlinear-in-eta models, and only
        # in a few percent of fits, so a single comparison can pass through a live race.
        # Repeat a seeded threaded fit against the serial reference.
        @testset "repeated threaded Laplace on a nonlinear-in-eta model" begin
            dm_nl = fx_pois_dm()
            method_nl = NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))
            o_serial = get_objective(fx_pois_laplace())
            for _ in 1:5
                o_threaded = get_objective(
                    fit_model(dm_nl, method_nl; serialization = EnsembleThreads())
                )
                @test isapprox(o_serial, o_threaded; rtol = 1.0e-8)
            end
        end
    end
end

# GHQ serial-vs-threaded invariance oracle (the #151 guard). It lives HERE, not
# in estimation_ghquadrature_tests.jl: this file is the one CI's 4-thread oracle
# job runs, so the threaded branch genuinely executes; the full GHQ file runs only
# in a single-threaded shard, where EnsembleThreads degenerates to serial.
# Asserted tightly on purpose (#151 was 0.62-0.74 relative): the quadrature is
# deterministic, so the two paths may differ only by reduction-order noise.
@testset "GHQuadrature serial == threaded (#151 oracle)" begin
    if Threads.nthreads() < 2
        @info "skipped: needs Threads.nthreads() > 1"
        @test true
    else
        dm = fx_re_dm()
        function ghq_fit(ser)
            fit_model(
                dm,
                NoLimits.GHQuadrature(level = 3; optim_kwargs = (maxiters = 2,));
                serialization = ser, rng = Random.Xoshiro(1)
            )
        end
        rs = ghq_fit(NoLimits.EnsembleSerial())
        rt = ghq_fit(NoLimits.EnsembleThreads())
        @test isapprox(
            NoLimits.get_objective(rs), NoLimits.get_objective(rt);
            rtol = 1.0e-8, atol = 1.0e-10
        )
        @test isapprox(
            collect(NoLimits.get_params(rs; scale = :transformed)),
            collect(NoLimits.get_params(rt; scale = :transformed));
            rtol = 1.0e-8, atol = 1.0e-10
        )
    end
end

@testset "marginal-likelihood accessor agrees with the fit objective" begin
    # Issue #98: the GHQ fit integrated against the mode-centred measure while the
    # accessor still used the prior-centred one, whose signed Smolyak sum drifts with
    # the level and can turn negative. Pinning the two together catches that directly.
    res_g = fx_ghq()                       # GHQuadrature(level = 2), no penalty
    ml2 = get_marginal_likelihood(res_g; level = 2, serialization = _INV_SER)
    @test isapprox(ml2, -get_objective(res_g); rtol = 1.0e-10)
    # AGHQ is exact for this linear-Gaussian fixture at any level; the prior-centred
    # rule of #98 drifted away as the level rose.
    @test isapprox(
        get_marginal_likelihood(res_g; level = 3, serialization = _INV_SER),
        ml2; rtol = 1.0e-8
    )
    # Default level :auto starts at the fit's level and refines until two levels agree (#456);
    # scalar batches compare L with 2L + 1 (#533).
    ml_auto = @test_logs (:info, r"level = 5 \(levels 2 and 5 agree") match_mode = :any get_marginal_likelihood(
        res_g; serialization = _INV_SER
    )
    @test isapprox(ml_auto, ml2; rtol = 1.0e-8)
    @test_throws ArgumentError get_marginal_likelihood(res_g; level = :bogus)
    # Poisson: not exact at any level, so the scalar rule is actually exercised; the value
    # agrees with a fine explicit rule.
    res_p = fx_pois_laplace()
    ml_p = @test_logs (:info, r"agree within") match_mode = :any get_marginal_likelihood(
        res_p; serialization = _INV_SER
    )
    @test isapprox(ml_p, get_marginal_likelihood(res_p; level = 201, serialization = _INV_SER); atol = 1.0e-2)
    # The refinement stops at `max_level` with a warning (#533); here at the start level 3.
    ml_cap = @test_logs (:warn, r"reached max_level = 3") match_mode = :any get_marginal_likelihood(
        res_p; max_level = 3, serialization = _INV_SER
    )
    @test isapprox(ml_cap, get_marginal_likelihood(res_p; level = 3, serialization = _INV_SER); rtol = 1.0e-12)
    @test_throws ArgumentError get_marginal_likelihood(res_p; max_level = 0)
    # The stopping test (#533, #595): multi-dimensional batches compare levels of the same
    # parity and stop once that change is at most 0.01 and smaller than the previous one.
    @test !NoLimits._quadrature_auto_done(false, 0.0109, 0.209, 1.0e-2)  # above tol
    @test !NoLimits._quadrature_auto_done(false, 0.0076, NaN, 1.0e-2)    # first change
    @test !NoLimits._quadrature_auto_done(false, 0.008, 0.005, 1.0e-2)   # changes grow
    @test NoLimits._quadrature_auto_done(false, 0.008, 0.02, 1.0e-2)
    @test NoLimits._quadrature_auto_done(false, 0.0, NaN, 1.0e-2)
    @test NoLimits._quadrature_auto_done(true, 5.0e-3, NaN, 1.0e-2)
    @test !NoLimits._quadrature_auto_done(true, 2.0e-2, 1.0, 1.0e-2)
    # changes below 1e-9 relative are rounding and count as 0
    @test NoLimits._quadrature_auto_step(-100.0, -100.0 + 1.0e-12) == 0.0
    @test NoLimits._quadrature_auto_step(-100.0, -100.1) ≈ 0.1
    # The search on level errors measured in #595 (reference value -50): intercept + slope
    # REs (odd/even pattern, stopped at level 5 with error 0.015 before) now stops at 9;
    # the nested batch at the node budget (level 6) and the plateau of two bounded REs warn.
    search(err, budget, start; max_level = 15) = NoLimits._quadrature_auto_search(
        l -> -50.0 + err[l], l -> l <= budget, start, max_level, false, 1.0e-2
    )
    e304 = Dict(3 => -0.137, 4 => -0.0054, 5 => -0.0154, 6 => -0.0013, 7 => -0.0007, 8 => -0.0004, 9 => -0.0003)
    v = @test_logs (:info, r"level = 9 \(levels 7 and 9 agree within 0.01, closer than levels 5 and 7") search(e304, 9, 3)
    @test v == -50.0 + e304[9]
    e31 = Dict(3 => -0.346, 4 => 0.0503, 5 => -0.0432, 6 => -0.0329)
    v = @test_logs (:warn, r"budget of 10 000 nodes per batch at level 6.*between levels 5 and 6, is 0.0103 nats") search(e31, 6, 3)
    @test v == -50.0 + e31[6]
    # levels 7 and 9 are within 0.01, but the even levels have errors of the opposite sign:
    # stopping at 9 would leave an error of 0.025
    e2012 = Dict(
        3 => -0.5559, 4 => 0.2699, 5 => -0.1459, 6 => 0.0207, 7 => 0.0195, 8 => -0.0325, 9 => 0.0251,
        10 => -0.0156, 11 => 0.0066, 12 => -0.0011, 13 => -0.0019, 14 => 0.0028, 15 => -0.0026
    )
    v = @test_logs (:info, r"level = 13 \(levels 11 and 13 agree.*so do levels 12 and 13") search(e2012, 15, 3)
    @test v == -50.0 + e2012[13]
    @test_logs (:warn, r"max_level = 9 .*between levels 8 and 9, is 0.0576 nats") search(e2012, 15, 3; max_level = 9)
    # scalar: for a pair cut short by `max_level` (7 and 8), levels 3 and 8 must agree as well
    es = Dict(3 => -0.2, 7 => -0.0186, 8 => -0.0143)
    @test_logs (:warn, r"max_level = 8 .*between levels 3 and 8, is 0.186 nats") NoLimits._quadrature_auto_search(
        l -> -50.0 + es[l], l -> true, 3, 8, true, 1.0e-2
    )
    eB = Dict(5 => -0.531, 6 => -0.263, 7 => -0.173, 8 => -0.166, 9 => -0.0837, 10 => -0.0867)
    @test_logs (:warn, r"budget of 10 000 nodes per batch at level 10") search(eB, 10, 5)
    # a single L to L + 1 step at rounding level stops (the budget allows no L + 2)
    @test_logs (:info, r"level = 4 \(levels 3 and 4 agree") search(Dict(3 => 0.0, 4 => 1.0e-12), 4, 3)
    # max_level = L + 1 gives a mixed-parity pair, which stops only at rounding level
    @test_logs (:warn, r"reached max_level = 4") search(Dict(3 => 0.0, 4 => 1.0e-3), 15, 3; max_level = 4)
    # nested linear-Gaussian batches: AGHQ is exact, so levels L and L + 2 agree to rounding
    logs, _ = Test.collect_test_logs(() -> get_marginal_likelihood(fx_mg_laplace(); serialization = _INV_SER))
    lv = parse.(Int, match(r"levels (\d+) and (\d+) agree", only(string(l.message) for l in logs if occursin("agree", string(l.message)))).captures)
    @test lv[2] == lv[1] + 2

    # Laplace: the accessor re-solves the EB modes instead of reusing the fit's, and
    # -½logdet(-H(b*)) is not stationary in b*, so the gap tracks the mode tolerance
    # (measured 1.9e-10 relative at -O0). A #98-shaped measure mismatch is O(1).
    res_l = fx_laplace()
    θ_l = NoLimits.get_params(res_l; scale = :untransformed)
    @test isapprox(
        NoLimits.laplace_marginal(fx_re_dm(), θ_l; serialization = _INV_SER),
        -get_objective(res_l); rtol = 1.0e-6
    )

    # RE levels pinned via `constants_re` are conditioned on (#480): with every level
    # pinned nothing is left to integrate, so the accessor equals the conditional
    # likelihood, i.e. the complete-data joint without the RE prior density.
    res_c = fx_constre_laplace()      # symbol IDs, so RE levels can be pinned
    dm_c = fx_constre_dm()
    θ_c = NoLimits.get_params(res_c; scale = :untransformed)
    re_tab = get_random_effects(dm_c, res_c).η
    cre = (;
        η = NamedTuple(
            Symbol(id) => v
                for (id, v) in zip(re_tab[!, :ID], re_tab[!, :η_1])
        ),
    )
    joint = sum(
        complete_data_loglikelihood(dm_c, i, θ_c, (; η = re_tab[i, :η_1])) -
            logpdf(Normal(0.0, 0.5), re_tab[i, :η_1])
            for i in 1:length(get_individuals(dm_c))
    )
    @test isapprox(
        get_marginal_likelihood(dm_c, res_c; constants_re = cre, serialization = _INV_SER),
        joint; rtol = 1.0e-8
    )

    # `serialization` was accepted but ignored. Batches now run threaded with one MC
    # stream per batch, so serial and threaded must agree (only exercised under -t > 1).
    for kw in (
            (; level = 2),
            (; mc_integrator = NoLimits.MCIntegrator(; mode = :prior, n_samples = 200)),
        )
        ser = get_marginal_likelihood(res_l; seed = 7, serialization = _INV_SER, kw...)
        thr = get_marginal_likelihood(
            res_l; seed = 7, serialization = NoLimits.EnsembleThreads(), kw...
        )
        @test isfinite(ser)
        @test isapprox(ser, thr; rtol = 1.0e-10)
    end
end

@testset "boundary validation (#240 Group 2)" begin
    # ── Normalizing planar flow constructor and scalar density pair (#235.12-15) ──
    @test_throws ArgumentError NormalizingPlanarFlow(0, 2)
    @test_throws ArgumentError NormalizingPlanarFlow(2, -1)
    @test_throws ArgumentError NormalizingPlanarFlow(
        2, 2; base_dist = MvNormal(zeros(3), I)
    )
    flow = NormalizingPlanarFlow(1, 2)
    @test pdf(flow, 0.3) ≈ exp(logpdf(flow, 0.3))
    @test_throws ErrorException NPFParameter(2, 2; base_dist = MvNormal(zeros(3), I))

    # ── Shared GHQ (dimension, level) validation (#235.17-18, 23-24) ─────────────
    for f in (
            NoLimits.build_sparse_grid, NoLimits.get_sparse_grid,
            NoLimits.n_ghq_points, NoLimits.ghq_points_bound,
        )
        @test_throws ArgumentError f(0, 2)
        @test_throws ArgumentError f(2, 0)
        @test_throws ArgumentError f(-1, -1)
    end
    @test_throws ArgumentError NoLimits.get_anisotropic_grid(Int[], Int[])
    @test_throws ArgumentError NoLimits.get_anisotropic_grid([1, 2], [1])

    # Any `Integer` level normalizes to `Int`, so it keeps the isotropic path (#235.21-22).
    @test_throws ArgumentError GHQuadrature(level = 0)
    @test_throws ArgumentError GHQuadrature(level = 2.5)
    @test_throws ArgumentError GHQuadrature(level = Int[])
    @test_throws ArgumentError GHQuadrature(level = (; η = 0))
    @test GHQuadrature(level = Int8(3)).level === 3
    @test GHQuadrature(level = UInt(3)).level === 3
    @test GHQuadrature(level = Int8[2, 3]).level == Int[2, 3]
    @test NoLimits.n_ghq_points(Int8(2), UInt(3)) == NoLimits.n_ghq_points(2, 3)
    @test NoLimits.get_sparse_grid(Int8(2), UInt(3)).nodes ==
        NoLimits.get_sparse_grid(2, 3).nodes

    # ── Plot grid sizing (#235.19-20) ───────────────────────────────────────────
    @test_throws ErrorException NoLimits.calculate_plot_size(0, 2)
    @test_throws ErrorException NoLimits.calculate_plot_size(-3, 2)
    @test NoLimits.calculate_plot_size(4, 2) isa Tuple{Int, Int}

    # ── MCMC result boundary (#235.25-26) ───────────────────────────────────────
    chain = NoLimits.MCMCChains.Chains(randn(4, 1, 1), [:a])
    dm_re = fx_re_dm()
    @test_throws ArgumentError NoLimits.build_fit_result(
        dm_re, MLE(), chain; sampler = nothing, n_samples = 0
    )
    @test_throws ArgumentError NoLimits.build_fit_result(
        dm_re, MLE(), chain; sampler = nothing, n_samples = 10, n_adapt = -1
    )
    @test_throws ArgumentError NoLimits.build_fit_result(
        dm_re, MLE(), chain; sampler = nothing, n_samples = 10, n_adapt = 4
    )

    # ── Non-finite values behind a broad eltype, and EVID (#235.29-30) ──────────
    _df(y) = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = y)
    @test_throws ErrorException DataModel(
        fx_re_model(), _df(Any[0.1, NaN, 0.2, 0.3]); primary_id = :ID, time_col = :t
    )
    @test_throws ErrorException DataModel(
        fx_re_model(), _df(Any[0.1, Inf, 0.2, 0.3]); primary_id = :ID, time_col = :t
    )
    @test DataModel(
        fx_re_model(), _df(Any[0.1, 0.2, 0.3, 0.4]); primary_id = :ID, time_col = :t
    ) isa DataModel

    ev_df(evid) = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, 0.3, 0.4],
        EVID = evid, AMT = zeros(4), RATE = zeros(4), CMT = ones(Int, 4)
    )
    ev_dm(evid) = DataModel(
        fx_re_model(), ev_df(evid); primary_id = :ID, time_col = :t, evid_col = :EVID
    )
    @test ev_dm([0, 4, 0, 0]) isa DataModel     # nonzero event codes stay legal
    @test_throws ErrorException ev_dm([0.0, NaN, 0.0, 0.0])
    @test_throws ErrorException ev_dm([0.0, Inf, 0.0, 0.0])
    @test_throws ErrorException ev_dm(["a", "b", "a", "a"])

    # ── Event-only individuals no longer index an empty observation set (#237.29) ─
    df_ev = copy(fx_re_df())
    n = nrow(df_ev)
    df_ev.EVID = [id == 6 ? 1 : 0 for id in df_ev.ID]
    df_ev.AMT = zeros(n)
    df_ev.RATE = zeros(n)
    df_ev.CMT = ones(Int, n)
    dm_ev = DataModel(
        fx_re_model(), df_ev; primary_id = :ID, time_col = :t, evid_col = :EVID
    )
    @test isempty(NoLimits.get_obs_rows(NoLimits.get_row_groups(dm_ev))[6])
    @test NoLimits._individual_id(dm_ev, 6) == 6
    η_ev = get_random_effects(dm_ev, fx_laplace(), :η)
    @test length(η_ev) == length(get_individuals(dm_ev))
    @test all(isfinite, η_ev)

    # ── GHQ log-likelihood honours `serialization` (#237.30) ────────────────────
    # `serialization` is load-bearing at that call site: it decides whether the cache is
    # a single object or one per chunk, and the branch must reduce either to the same
    # number. Before the fix the keyword was dropped and the cache was always serial.
    @test NoLimits.build_ll_cache(
        dm_re; serialization = NoLimits.EnsembleThreads(), nthreads = 3,
        force_saveat = true
    ) isa AbstractVector
    res_g2 = fx_ghq()
    ll_ser = get_loglikelihood(dm_re, res_g2; serialization = NoLimits.EnsembleSerial())
    ll_thr = get_loglikelihood(dm_re, res_g2; serialization = NoLimits.EnsembleThreads())
    @test isfinite(ll_ser)
    @test ll_thr ≈ ll_ser
end

@testset "image outcomes: element-wise missing and array cells (#719)" begin
    NL = NoLimits
    dec = Chain(Dense(3 => 6, tanh), Dense(6 => 16))
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5; scale = :log)
            Ω = RealDiagonalMatrix([1.0, 1.0])
            ζ = NNParameters(dec; function_name = :D, calculate_se = false, seed = 1)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            z = RandomEffect(MvNormal(zeros(2), LinearAlgebra.Diagonal(Ω)); column = :ID)
        end
        @formulas begin
            img ~ MvNormal(D(vcat(z, t), ζ), σ^2 * I)
        end
    end
    rng = Random.Xoshiro(719)
    ns, nper = 6, 3
    pattern = sin.(range(0, 3; length = 16))
    df = DataFrame(ID = repeat(1:ns, inner = nper), t = repeat(1.0:nper, ns))
    df.img = [pattern .* (1 + 0.3 * randn(rng)) .+ 0.2 .* randn(rng, 16) for _ in 1:nrow(df)]
    hide = [2, 7, 11]                                   # 3 of 16 elements in rows 1, 5, 9, 14
    dfm = copy(df)
    dfm.img = [Union{Missing, Float64}[v...] for v in df.img]
    for r in (1, 5, 9, 14)
        dfm.img[r][hide] .= missing
    end
    dfm.img[16] = fill(missing, 16)                       # a fully missing cell stays skipped
    dfm.img = Vector{Union{Missing, Vector{Union{Missing, Float64}}}}(dfm.img)
    dfm.img[12] = missing                                 # and so does a scalar `missing`
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    dmm = DataModel(model, dfm; primary_id = :ID, time_col = :t)
    # fully observed data are not converted; the masked column holds one concrete cell type
    @test NL._masked_obs_cols(df, [:img]) == ()
    @test get_obs(get_series(get_individuals(dm)[1])).img isa Vector{Vector{Float64}}
    cells = get_obs(get_series(get_individuals(dmm)[1])).img
    @test cells[1] isa NL._MaskedCell
    @test all(i -> typeof(get_obs(get_series(get_individuals(dmm)[i])).img) == typeof(cells), 1:ns)
    @test isequal(collect(cells[1]), dfm.img[1])

    θ = get_θ0_untransformed(model.fixed.fixed)
    ηs = [ComponentArray((z = 0.3 .* randn(rng, 2),)) for _ in 1:ns]
    # masked log-likelihood = hand sum of the observed elements' Normal log-densities
    hand = 0.0
    for i in 1:ns
        ds = NL.obs_distributions(dm, i, θ, ηs[i])
        for (k, r) in enumerate(((i - 1) * nper + 1):(i * nper))
            d = ds[k].img
            μ, s = mean(d), sqrt(d.Σ.value)
            for e in 1:16
                ismissing(dfm.img[r]) || ismissing(dfm.img[r][e]) || (hand += logpdf(Normal(μ[e], s), dfm.img[r][e]))
            end
        end
    end
    llm = loglikelihood(dmm, θ, ηs)
    @test llm ≈ hand rtol = 1.0e-12
    @test loglikelihood(dm, θ, ηs) > llm || loglikelihood(dm, θ, ηs) < llm   # differs from full data
    # ForwardDiff gradient through the masked cells, against finite differences
    f(x) = loglikelihood(dmm, ComponentArray(x, getaxes(θ)), ηs)
    g = ForwardDiff.gradient(f, collect(θ))
    gfd = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), f, collect(θ))[1]
    @test g ≈ gfd rtol = 1.0e-6
    # threaded and serial evaluation agree bitwise
    @test loglikelihood(dmm, θ, ηs; serialization = EnsembleSerial()) ==
        loglikelihood(dmm, θ, ηs; serialization = EnsembleThreads(), cache = build_ll_cache(dmm; nthreads = Threads.maxthreadid()))

    # a 4x4 matrix cell equals the flattened vector, observed or masked
    df4 = copy(df)
    df4.img = [reshape(v, 4, 4) for v in df.img]
    dfm4 = copy(dfm)
    dfm4.img = [ismissing(v) ? missing : reshape(v, 4, 4) for v in dfm.img]
    @test loglikelihood(DataModel(model, df4; primary_id = :ID, time_col = :t), θ, ηs) == loglikelihood(dm, θ, ηs)
    dmm4 = DataModel(model, dfm4; primary_id = :ID, time_col = :t)
    @test loglikelihood(dmm4, θ, ηs) == llm

    # products of univariate outcomes and the dense-covariance refusal, element by element
    y = Union{Missing, Float64}[1.0, missing, 0.0, 1.0]
    p = [0.2, 0.5, 0.7, 0.9]
    cell = NL._MaskedCell(y)
    bern(q) = NL._masked_logpdf(product_distribution(Bernoulli.(q)), cell, :y, 1)
    @test NL._masked_logpdf(product_distribution(Normal(), Bernoulli(0.3), Normal(), Bernoulli(0.6)), cell, :y, 1) ≈
        logpdf(Normal(), 1.0) + logpdf(Normal(), 0.0) + log(0.6)
    @test bern(p) ≈ log(0.2) + log(0.3) + log(0.9)
    @test ForwardDiff.gradient(bern, p) ≈ [1 / 0.2, 0.0, -1 / 0.3, 1 / 0.9]
    @test NL._masked_logpdf(product_distribution(Normal.(zeros(2, 2), 1.0)), NL._MaskedCell(reshape(y, 2, 2)), :y, 1) ≈
        sum(logpdf.(Normal(), [1.0, 0.0, 1.0]))
    dense = MvNormal(zeros(4), [2.0 0.5 0 0; 0.5 2.0 0 0; 0 0 1 0; 0 0 0 1])
    @test_throws "dense-covariance Gaussian" NL._masked_logpdf(dense, cell, :y, 1)
    @test isfinite(NL._masked_logpdf(dense, NL._MaskedCell(Union{Missing, Float64}[1.0, 0, 0, 1]), :y, 1))

    # SAEM: σ of `MvNormal(μ, σ^2 * I)` is a closed-form target, and the update maximises the
    # weighted Gaussian log-likelihood over the observed elements (Lean:
    # SaemVectorScale.wmse_maximises): σ² = Σᵢ wᵢ Σ_{k observed} rᵢₖ² / Σᵢ wᵢ |Oᵢ|.
    @test NL._saem_autodetect_gaussian_re(dmm, NL.get_names(model.fixed.fixed)).resid_var_param == :σ
    for ex in (:σ, :(σ^2 * I), :(I * σ^2), :(abs2(σ) * I), :(σ^2 * LinearAlgebra.I))
        @test NL._saem_iso_sd_symbol(ex) === :σ
    end
    @test NL._saem_iso_sd_symbol(:(σ^3 * I)) === nothing
    @test NL._saem_iso_sd_symbol(:(σ * I)) === nothing
    @test NL._saem_check_outcome_targets(dmm, :σ) == (:σ, Symbol[])
    cfg = NL._saem_resolve_closed_form_config(dmm, NL.SAEM().saem)
    @test cfg.resid_var_param == :σ
    @test !(:σ in NL._saem_numeric_mstep_names(cfg.re_cov_params, cfg.re_mean_params, cfg.resid_var_param, cfg.hmm_emission_params, false, NL.get_names(model.fixed.fixed)))
    w = [0.5, 2.0, 1.0]
    rows = [(cells[1], 1), (cells[2], 2), (get_obs(get_series(get_individuals(dmm)[2])).img[2], 3)]
    dists = [MvNormal(randn(rng, 16), 0.7^2 * I) for _ in 1:3]
    st = nothing
    for ((c, j), d) in zip(rows, dists)
        s = NL._saem_push_mvnormal_stat(nothing, d, c, Float64)
        s = (family = s.family, s1 = w[j] * s.s1, s2 = w[j] * s.s2, ss = w[j] * s.ss, n = w[j] * s.n)
        st = st === nothing ? s : NL._saem_merge_outcome_stats(st, s)
    end
    upd = Pair{Symbol, Any}[]
    NL._saem_outcome_update_from_stat!(upd, θ, :σ, st, :img)
    s2_hat = only(upd).second^2
    Lw(v) = sum(w[j] * sum(logpdf(Normal(mean(d)[k], sqrt(v)), c[k]) for k in c.idx) for ((c, j), d) in zip(rows, dists))
    @test st.n ≈ 0.5 * 13 + 2.0 * 16 + 1.0 * 13
    @test FiniteDifferences.central_fdm(5, 1)(Lw, s2_hat) ≈ 0 atol = 1.0e-8
    @test Lw(s2_hat) > max(Lw(0.99 * s2_hat), Lw(1.01 * s2_hat))

    # Laplace, SAEM and VEM fit the masked model
    for M in (
            NL.Laplace(; optim_kwargs = (; maxiters = 3)),
            NL.SAEM(; maxiters = 8, progress = false),
            NL.VEM(; optim_kwargs = (; maxiters = 3)),
        )
        r = fit_model(dmm, M; rng = Random.Xoshiro(1))
        @test isfinite(get_objective(r))
        @test isfinite(get_loglikelihood(r))
    end
    # residuals: masked elements have missing raw residuals, logscore over the observed ones
    r = fit_model(dmm, NL.Laplace(; optim_kwargs = (; maxiters = 2)))
    res = get_residuals(r; residuals = [:raw, :logscore])
    @test all(ismissing, res.res_raw[1][hide]) && !any(ismissing, res.res_raw[1][setdiff(1:16, hide)])
    @test all(isfinite, skipmissing(res.logscore))
    r4 = get_residuals(fit_model(dmm4, NL.Laplace(; optim_kwargs = (; maxiters = 2))); residuals = [:raw, :logscore])
    @test length(r4.res_raw[1]) == 16 && all(ismissing, r4.res_raw[1][hide])
    @test all(isfinite, skipmissing(r4.logscore))
    # simulation keeps masked elements missing and the cell shape
    sim = simulate_data(dmm4; rng = Random.Xoshiro(2))
    @test size(sim.img[1]) == (4, 4) && isequal(ismissing.(sim.img[1]), ismissing.(dfm4.img[1]))

    # precision = Float32 (#412) with CategoricalLogits on Lux logits and vector cells, also
    # with missing elements: the likelihood evaluates in Float32
    m32 = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3; scale = :log)
            ζ = NNParameters(Chain(Dense(1 => 3, tanh), Dense(3 => 3)); function_name = :L3, calculate_se = false, seed = 1)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ CategoricalLogits(L3([t], ζ))
            v ~ MvNormal([a, a * t, 1.0f0], σ^2 * I)
        end
    end
    d32 = DataFrame(ID = repeat(1:5, inner = 2), t = repeat([0.0, 1.0], 5), y = [1 + k % 3 for k in 1:10])
    d32.v = [[0.4 + 0.1 * k, 0.5, 1.1] for k in 1:10]
    d32m = copy(d32)
    d32m.v = [Union{Missing, Float64}[0.4 + 0.1 * k, isodd(k) ? missing : 0.5, 1.1] for k in 1:10]
    for d in (d32, d32m)
        dm = DataModel(m32, d; primary_id = :ID, time_col = :t)
        dm32 = NL._float32_data_model(dm)
        θ = NL.get_params(dm; scale = :untransformed)
        ll32 = NL.loglikelihood(dm32, ComponentArray(Float32.(collect(θ)), getaxes(θ)), ComponentArray(); serialization = NL.EnsembleSerial())
        @test ll32 isa Float32
        @test ll32 ≈ NL.loglikelihood(dm, θ, ComponentArray(); serialization = NL.EnsembleSerial()) rtol = 1.0e-5
    end
    r32 = fit_model(DataModel(m32, d32m; primary_id = :ID, time_col = :t), NL.MLE(; optim_kwargs = (; maxiters = 20)); precision = Float32)
    @test eltype(NL.get_raw(r32).minimizer) === Float32 && isfinite(NL.get_objective(r32))   # ForwardDiff: Float32 iterate
end

@testset "an interrupt stops a threaded loop" begin
    n = Threads.Atomic{Int}(0)
    t = @async NoLimits._greedy_foreach((k, c) -> (Threads.atomic_add!(n, 1); sleep(0.01)), 2000, 2)
    timedwait(() -> n[] > 0, 60.0)
    schedule(t, InterruptException(); error = true)      # what Ctrl-C does to the waiting caller
    @test_throws TaskFailedException wait(t)
    k = n[]
    sleep(0.3)
    @test 0 < k && n[] <= k + 2
end

@testset "a chain of methods equals the fits by hand" begin
    dm = fx_re_dm()
    saem = NoLimits.SAEM(; louis_draws = 50, maxiters = 2, q_store_max = 2, progress = false)
    laplace = NoLimits.Laplace(; optim_kwargs = (; maxiters = 3))
    natural(r) = collect(NoLimits.get_params(r; scale = :untransformed))
    rng = Random.Xoshiro(1)
    r1 = fit_model(dm, saem; rng, theta_0_untransformed = (; a = 0.3))
    r2 = fit_model(dm, laplace; rng, theta_0_untransformed = NoLimits.get_params(r1; scale = :untransformed))
    for methods in ((saem, laplace), [saem, laplace])
        rng_c = Random.Xoshiro(1)
        res = fit_model(dm, methods; rng = rng_c, theta_0_untransformed = (; a = 0.3))
        @test rng_c == rng
        @test natural(res) == natural(r2)
        @test NoLimits.get_objective(res) == NoLimits.get_objective(r2)
        @test NoLimits.get_method(res) isa NoLimits.Laplace
        stages = NoLimits.get_notes(res).method_chain.stages
        @test [s.method for s in stages] == [:SAEM, :Laplace]
        @test collect(stages[1].params) == natural(r1)
        @test stages[1].objective == NoLimits.get_objective(r1)
    end
    one = fit_model(dm, (laplace,))
    @test natural(one) == natural(fit_model(dm, laplace))
    @test !haskey(NoLimits.get_notes(one), :method_chain)
    # errors come before the first stage runs
    @test_throws r"non-empty tuple or vector" fit_model(dm, ())
    @test_throws r"around the whole chain" fit_model(dm, (saem, NoLimits.Multistart()))
    @test_throws r"MLE" fit_model(dm, (saem, NoLimits.MLE()))
    @test_throws r"takes one method" NoLimits.fit_method(dm, (saem, laplace))
    @test_throws r"takes one method" NoLimits.fit_fixed_effects(dm, (saem, laplace))
    @test_throws r"takes one method" NoLimits.fit_laplace_family(dm, (saem, laplace))
    @test_throws r"takes one method" NoLimits.objective_and_gradient((saem, laplace), dm, NoLimits.get_params(r1; scale = :untransformed))
    @test_throws r"takes one method" NoLimits.uq_family((saem, laplace))
    @test_throws r"MiniBatch takes one method" NoLimits.MiniBatch((saem, laplace))
    @test_throws r"^ArgumentError: SAEM: lb/ub name" fit_model(dm, (laplace, NoLimits.SAEM(; lb = (; zz = 1.0))))
    # the bounds are checked for the parameters that the method optimizes: `Pooled` freezes ω
    upside_down(n) = (; lb = NamedTuple{(n,)}((2.0,)), ub = NamedTuple{(n,)}((1.0,)))
    for M in (NoLimits.Pooled, NoLimits.SAEM, NoLimits.MCEM)
        @test_throws r"exceeds its upper bound" NoLimits._check_stages(dm, (laplace, M(; upside_down(:a)...)), (), NamedTuple())
        @test_throws r"IPNewton requires finite" NoLimits._check_stages(dm, (laplace, M(; optimizer = NoLimits.OptimizationOptimJL.IPNewton())), (), NamedTuple())
        @test NoLimits._check_stages(dm, (laplace, M(; upside_down(:ω)...)), (), NamedTuple()) === nothing
    end
    # a stage cannot start from a standard deviation of 0
    zero_sd = NoLimits.build_fit_result(dm, laplace, NoLimits.ComponentArray(a = 0.3, σ = 0.2, ω = 0.0); objective = 0.0)
    start = @test_logs (:warn, r"ω is at the edge") NoLimits._stage_start(dm, zero_sd, laplace, NamedTuple())
    @test collect(start) == [0.3, 0.2, 0.4]
    # nor from a value that a prior of the next method excludes (the density of 1e200 underflows to 0)
    dm_p = fx_nore_prior_dm()
    excluded = NoLimits.build_fit_result(dm_p, NoLimits.MLE(), NoLimits.ComponentArray(a = 1.0e200, b = 0.3, σ = 0.5); objective = 0.0)
    start = @test_logs (:warn, r"a is at the edge .* or outside its prior") NoLimits._stage_start(dm_p, excluded, NoLimits.MAP(), NamedTuple())
    @test collect(start) == [0.2, 0.3, 0.5]
    @test NoLimits._stage_start(dm_p, excluded, NoLimits.MLE(), NamedTuple()).a == 1.0e200
    # methods without the parentheses of a tuple
    @test_throws r"passed as a tuple" fit_model(dm, saem, laplace)
    # a stage that fails while it runs keeps the finished fits
    err = NoLimits.MethodChainError(2, :Laplace, FitResult[r1], ErrorException("boom"))
    @test occursin(r"stage 2 \(Laplace\).*boom.*theta_0_untransformed = \(a = "s, sprint(showerror, err))
end
