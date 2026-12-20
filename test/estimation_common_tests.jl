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

@testset "loglikelihood non-ODE" begin
    model = @Model begin
        @helpers begin
            softplus(u) = log1p(exp(u))
        end

        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age]; constant_on = :ID)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            μ = softplus(a + x.Age + η)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    η_list = [ComponentArray(η = 0.1), ComponentArray(η = -0.1)]

    ll1 = loglikelihood(dm, θ, η_list)
    ll2 = loglikelihood(dm, θ, η_list)
    @test ll1 == ll2
end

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
    @test length(NoLimits._xsplit_w(dm, θ)) == length(θ.ζ)
    _, batch_infos, const_cache = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ll_cache = build_ll_cache(dm)
    nb = length(batch_infos)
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
        w = NoLimits._xsplit_w(dm, θ)
        xsplit = (; w = w, sink = [Float64[] for _ in 1:nb])
        c = mkcache()
        NoLimits._ba_structures!(c, dm, batch_infos, const_cache)
        NoLimits._kink_memo!(c, batch_infos)
        res = NoLimits._laplace_grad_term(
            dm, batch_infos[1], θ, bstars[1], const_cache, ll_cache, c, 1, nothing;
            hessian = method.hessian, rng = Random.Xoshiro(0), hmode = hmode, use_cache = false,
            xtab = NoLimits._batches_refree_table(dm, batch_infos, θ, ll_cache), xsplit = xsplit
        )
        @test !isempty(xsplit.sink[1])
        @test all(iszero, collect(res.grad)[w])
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

@testset "loglikelihood complex (NN/SoftTree/MvNormal/NPF)" begin
    chain = Chain(Dense(3, 4, tanh), Dense(4, 2))

    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            σ = RealNumber(0.4)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(3, 2; function_name = :ST1, calculate_se = false)
            ψ = NPFParameter(1, 3, seed = 1, calculate_se = false)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI, :CRP]; constant_on = [:ID, :SITE])
        end

        @randomEffects begin
            η_mv = RandomEffect(MvNormal(zeros(2), LinearAlgebra.I); column = :ID)
            η_flow = RandomEffect(NormalizingPlanarFlow(ψ); column = :SITE)
            η_nn = RandomEffect(
                LogNormal(NN1([x.Age, x.BMI, x.CRP], ζ)[1], 0.2); column = :ID
            )
            η_st = RandomEffect(
                Gumbel(ST1([x.Age, x.BMI, x.CRP], Γ)[1], 0.3); column = :SITE
            )
        end

        @formulas begin
            μ = sat(η_mv[1] + η_mv[2]^2 + η_flow[1] + η_nn + η_st)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        BMI = [20.0, 20.0, 22.0, 22.0],
        CRP = [1.0, 1.0, 0.9, 0.9],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    η_list = [
        ComponentArray((η_mv = zeros(2), η_flow = 0.1, η_nn = 0.2, η_st = 0.3)),
        ComponentArray((η_mv = zeros(2), η_flow = 0.1, η_nn = 0.2, η_st = 0.3)),
    ]

    ll = loglikelihood(dm, θ, η_list)
end

@testset "loglikelihood complex ODE (NN/SoftTree/Spline, multi-RE)" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 6))

    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            a = RealNumber(0.15)
            σ = RealNumber(0.35)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = [:ID, :SITE])
            w = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @preDifferentialEquation begin
            pre = sat(NN1([x.Age, x.BMI], ζ)[1] + ST1([x.Age, x.BMI], Γ)[1]) +
                SP1(x.Age / 100, sp) + η_id
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1^2 + pre + w(t) + η_site
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(log1p(x1(t)^2), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        SITE = [:A, :A, :A, :B, :B, :B],
        t = [0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
        Age = [30.0, 30.0, 30.0, 35.0, 35.0, 35.0],
        BMI = [20.0, 20.0, 20.0, 22.0, 22.0, 22.0],
        w = [0.2, 0.35, 0.5, 0.1, 0.25, 0.4],
        y = [1.0, 1.05, 1.1, 0.9, 0.95, 1.0]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η_list = [
        ComponentArray((η_id = 0.1, η_site = -0.1)),
        ComponentArray((η_id = -0.1, η_site = 0.2)),
    ]

    ll = loglikelihood(dm, θ, η_list)
end

# Shared softplus scalar-RE model for the two ForwardDiff testsets below.
softplus_fd_dm = let
    model = @Model begin
        @helpers begin
            softplus(u) = log1p(exp(u))
        end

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
            y ~ Normal(softplus(a + η), σ)
        end
    end
    df = DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [1.0, 1.1])
    DataModel(model, df; primary_id = :ID, time_col = :t)
end

@testset "loglikelihood ForwardDiff (fixed effects)" begin
    dm = softplus_fd_dm
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η_list = [ComponentArray((η = 0.1,))]

    g = ForwardDiff.gradient(x -> loglikelihood(dm, x, η_list), θ)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "loglikelihood ForwardDiff (random effects)" begin
    dm = softplus_fd_dm
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η0 = ComponentArray((η = 0.1,))

    g = ForwardDiff.gradient(η -> loglikelihood(dm, θ, [η]), η0)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "loglikelihood ODE ForwardDiff (fixed effects)" begin
    dm = fx_ode_dm()   # two individuals, so η_list has two entries
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η_list = [ComponentArray((η = 0.1,)), ComponentArray((η = -0.1,))]

    g = ForwardDiff.gradient(x -> loglikelihood(dm, x, η_list), θ)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "loglikelihood ODE ForwardDiff (random effects)" begin
    dm = fx_ode_dm()
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η0 = ComponentArray((η = 0.1,))

    g = ForwardDiff.gradient(η -> loglikelihood(dm, θ, [η, η]), η0)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "ODE dual compression with no active input on a level (#408)" begin
    Tg = typeof(ForwardDiff.Tag(sin, Float64))
    D1(v, ps...) = ForwardDiff.Dual{Tg}(v, ps...)
    # `==` on duals compares values only.
    flat(x::Real) = [x]
    flat(x::ForwardDiff.Dual) = vcat(flat(ForwardDiff.value(x)), map(flat, collect(ForwardDiff.partials(x)))...)
    z2 = D1(0.0, 0.0, 0.0)
    # Flat: all outer partials zero (a gradient chunk no input depends on).
    # Nested, outer empty: inner level active on some inputs only.
    # Nested, inner empty: outer active, no inner partials (a Hessian chunk).
    cases = (
        ([D1(1.0, 0.0, 0.0, 0.0)], [D1(2.0, 0.0, 0.0, 0.0), D1(3.0, 0.0, 0.0, 0.0)], (Val(1),)),
        (
            [D1(D1(1.0, 1.0, 0.0), z2, z2)],
            [D1(D1(2.0, 0.0, 0.0), z2, z2), D1(D1(3.0, 0.0, 2.0), z2, z2)],
            (Val(1),),
        ),
        (
            [D1(D1(1.0, 0.0, 0.0), D1(0.5, 0.0, 0.0), z2)],
            [D1(D1(2.0, 0.0, 0.0), z2, z2), D1(D1(3.0, 0.0, 0.0), z2, z2)],
            (Val(1), Val(1)),
        ),
    )
    for (u0, p, ms_expected) in cases
        @test length(NoLimits._dual_levels(vcat(u0, p))) == (eltype(u0) <: ForwardDiff.Dual{Tg, <:ForwardDiff.Dual} ? 2 : 1)
        cmp = NoLimits._ode_dual_compress(u0, p)
        @test cmp !== nothing
        xs, nu, lv, ms = cmp
        @test nu == length(u0)
        @test ms === ms_expected
        Ps = map(l -> l[2], lv)
        for j in eachindex(xs)
            xc = NoLimits._dual_seed(xs[j], lv, ms, j)
            @test ForwardDiff.npartials(xc) >= 1
            y = NoLimits._dual_expand(Ps, xc)
            @test y isa eltype(xs)
            @test flat(y) == flat(xs[j])
        end
        # The type-erased wrapper still reads states back as the original dual type.
        xc_all = [NoLimits._dual_seed(xs[j], lv, ms, j) for j in eachindex(xs)]
        w = NoLimits._DualExpandSol{eltype(xs)}((t; idxs) -> xc_all[idxs], Ps)
        @test NoLimits._de_state_at(w, 1, 0.0) isa eltype(xs)
        ys = NoLimits._de_state_at(w, 1:length(xs), 0.0)
        @test ys isa Vector{eltype(xs)}
        @test map(flat, ys) == map(flat, xs)
    end
end

@testset "loglikelihood skips missing scalar observables (non-ODE regression)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.2)
            b = RealNumber(-0.3)
            σy = RealNumber(0.5)
            σz = RealNumber(0.7)
        end

        @covariates begin
            t = Covariate()
        end

        @formulas begin
            μ = a + b * t
            y ~ Normal(μ, σy)
            z ~ Normal(μ + 1.0, σz)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = Union{Missing, Float64}[1.1, missing, missing],
        z = Union{Missing, Float64}[2.2, 2.0, missing]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    ll = loglikelihood(dm, θ, ComponentArray())

    μ1 = 1.2
    μ2 = 0.9
    ll_expected = logpdf(Normal(μ1, 0.5), 1.1) +
        logpdf(Normal(μ1 + 1.0, 0.7), 2.2) +
        logpdf(Normal(μ2 + 1.0, 0.7), 2.0)
    @test ll ≈ ll_expected atol = 1.0e-12
end

@testset "loglikelihood skips missing scalar observables (ODE regression)" begin
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.0)
            σy = RealNumber(0.2)
            σz = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
        end

        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σy)
            z ~ Normal(2.0 * x1(t), σz)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = Union{Missing, Float64}[1.1, missing, 0.95, missing],
        z = Union{Missing, Float64}[2.05, 1.9, missing, missing]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    ll = loglikelihood(dm, θ, ComponentArray())

    ll_expected = logpdf(Normal(1.0, 0.2), 1.1) +
        logpdf(Normal(2.0, 0.3), 2.05) +
        logpdf(Normal(2.0, 0.3), 1.9) +
        logpdf(Normal(1.0, 0.2), 0.95)
    @test ll ≈ ll_expected atol = 1.0e-12
end

@testset "loglikelihood non-ODE uses row-specific random effects for varying groups" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            σ = RealNumber(0.2)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @formulas begin
            y ~ Normal(a + η_year, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2],
        YEAR = [:A, :B, :B, :A, :C],
        t = [0.0, 1.0, 2.0, 0.0, 1.0],
        y = [0.05, 0.55, 0.35, -0.15, 0.2]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    η_list = [
        ComponentArray((; η_year = [0.1, 0.4])),
        ComponentArray((; η_year = [0.1, 0.3])),
    ]

    ll = loglikelihood(dm, θ, η_list)
    ll_expected = logpdf(Normal(0.1, 0.2), 0.05) +
        logpdf(Normal(0.4, 0.2), 0.55) +
        logpdf(Normal(0.4, 0.2), 0.35) +
        logpdf(Normal(0.1, 0.2), -0.15) +
        logpdf(Normal(0.3, 0.2), 0.2)

    @test NoLimits._needs_rowwise_random_effects(dm, 1; obs_only = true)
    @test NoLimits._needs_rowwise_random_effects(dm, 2; obs_only = true)
    @test ll ≈ ll_expected atol = 1.0e-12

    # The per-row η layout is cached per individual and keyed on the layout of η (#529)
    cache = NoLimits.build_ll_cache(dm)
    ll1 = NoLimits._loglikelihood_individual(dm, 1, θ, η_list[1], cache)
    @test ll1 ≈ ll_expected - logpdf(Normal(0.1, 0.2), -0.15) - logpdf(Normal(0.3, 0.2), 0.2) atol = 1.0e-12
    @test cache.row_re[1] !== nothing
    η_other = ComponentArray((; ζ = 5.0, η_year = [0.1, 0.4]))
    @test NoLimits._loglikelihood_individual(dm, 1, θ, η_other, cache) ≈ ll1 atol = 1.0e-12
    @test NoLimits._loglikelihood_individual(dm, 1, θ, η_list[1], cache) ≈ ll1 atol = 1.0e-12
    @test (@allocated NoLimits._loglikelihood_individual(dm, 1, θ, η_list[1], cache)) <= 3 * 256
    # The usual row layout is known statically; the rowwise check allocates nothing
    # (#529, #582)
    @test NoLimits._row_re_static_layout(dm, 1, η_list[1], cache, 3) === cache.row_re[1]
    needs_rowwise(d, i) = NoLimits._needs_rowwise_random_effects(d, i; obs_only = true)
    needs_rowwise(dm, 1)
    @test (@allocated needs_rowwise(dm, 1)) == 0
    @test @inferred(needs_rowwise(dm, 2))

    # SAEM closed-form residual statistics on the same per-row η (#529)
    st, ok = NoLimits._saem_collect_outcome_stats_individual(
        dm, 1, θ, η_list[1], NoLimits.build_ll_cache(dm), (; y = :σ), Random.Xoshiro(1)
    )
    @test ok
    @test st.y.n == 3
    @test st.y.ss ≈ (0.05 - θ.a - 0.1)^2 + (0.55 - θ.a - 0.4)^2 + (0.35 - θ.a - 0.4)^2 atol = 1.0e-14
end

# A numeric error raised by the model itself (here `log` of a negative argument) must
# degrade to a -Inf likelihood, not kill the fit: the SAEM/MCEM E-step has no handler of
# its own, so an out-of-domain random-effect draw used to abort the whole run.
@testset "numeric error in the model degrades to -Inf" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(log(a + η), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.15, 0.25]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))

    ok = NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray(η = 0.0))
    @test isfinite(ok)
    # a + η = 1 - 2 < 0 -> log throws inside the formula
    bad = NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray(η = -2.0))
    @test bad == -Inf

    # The exception's own message must survive into the warning (#313); the type name
    # alone plus generic log/sqrt advice hid what the model actually complained about.
    NoLimits._WARNED_NUMERIC_ERROR[] = false
    @test_logs (:warn, r"DomainError with -1\.0.*log was called with a negative real argument") match_mode = :any begin
        NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray(η = -2.0))
    end
end

# The sibling of the above for the RE prior: `_loglikelihood_individual`'s guard does not cover
# it, so before this guard an invertible-flow prior failing on a bad proposal killed the whole
# fit (a normalizing-flow SAEM fit died outright) instead of scoring the point -Inf.
@testset "numeric error in the RE prior degrades to -Inf" begin
    # `Roots.ConvergenceFailed` is what an invertible-flow prior raises when its bracketing
    # root-find gives up, and it is not a subtype of any other whitelisted error.
    @test NoLimits._is_numeric_error(Roots.ConvergenceFailed("failed"))
    @test NoLimits._is_numeric_error(DomainError(-1.0, "x"))
    # Only ArgumentErrors whose message signals a numeric failure count; a plain one is
    # a programming error and must escape (#326).
    @test !NoLimits._is_numeric_error(ArgumentError("x"))
    @test NoLimits._is_numeric_error(
        ArgumentError("Normal: the condition σ > 0 is not satisfied.")
    )
    @test NoLimits._is_numeric_error(ArgumentError("matrix contains Infs or NaNs"))
    # Roots' bracketing methods (A42 since Bijectors 0.16.2, ITP before it) reject a
    # non-bracketing interval with a plain ArgumentError. `Bijectors.find_alpha` hits this
    # when a degenerate flow parameter (a planar layer with w = 0) makes wᵗy non-finite:
    # the same event as the ConvergenceFailed above, and it killed a 0.2.9 flow SAEM fit.
    @test NoLimits._is_numeric_error(
        ArgumentError(
            "The interval [a,b] is not a bracketing interval.\n" *
                "You need f(a) and f(b) to have different signs (f(a) * f(b) < 0)."
        )
    )
    # The real thing, not just the message: a NaN argument must be classified, not rethrown.
    @test NoLimits._is_numeric_error(
        try
            Bijectors.find_alpha(NaN, -0.76, 1.47)
        catch err
            err
        end
    )
    # A bare "Inf"/"NaN" substring must not re-open the hole.
    @test !NoLimits._is_numeric_error(ArgumentError("Information missing"))
    @test !NoLimits._is_numeric_error(ArgumentError("Infinite loop guard"))
    @test !NoLimits._is_numeric_error(MethodError(sqrt, (nothing,)))

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            # `sqrt(a)` throws once the optimizer pushes `a` negative, inside the RE prior
            η = RandomEffect(Normal(0.0, sqrt(a)); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.15, 0.25]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
    batch = infos[1]
    b = fill(0.0, NoLimits.get_batch_re_dim(batch))

    @test isfinite(NoLimits.re_logprior(dm, batch, θ, b; const_cache = cc, cache = cache))

    θ_bad = deepcopy(θ)
    θ_bad.a = -1.0                      # sqrt(-1) throws inside the RE distribution
    @test NoLimits.re_logprior(dm, batch, θ_bad, b; const_cache = cc, cache = cache) == -Inf

    # #326: a helper bug raising ArgumentError used to be swallowed as -Inf.
    model_bug = @Model begin
        @helpers begin
            bad(u) = throw(ArgumentError("bug sentinel"))
        end
        @fixedEffects begin
            a = RealNumber(1.0)
            s = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(bad(a), s)
        end
    end
    dm_bug = DataModel(
        model_bug, fx_nore_df(); primary_id = :ID, time_col = :t
    )
    θ_bug = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm_bug)))
    err = try
        NoLimits.loglikelihood(
            dm_bug, θ_bug, [ComponentArray()]; serialization = NoLimits.EnsembleSerial()
        )
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("bug sentinel", err.msg)
end

# ── Invariance oracles ───────────────────────────────────────────────────────
#
# Properties that hold whatever the fit's quality is, so the fixtures stay tiny
# and the tolerance sits on the INVARIANCE rather than on the estimate. These are
# the cheap CI stand-ins for oracles that until now only the external stress run
# (533 cells, hours on a cluster) checked. GHQuadrature's own serial-vs-threaded
# and permutation guards live in estimation_ghquadrature_tests.jl (#151).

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

@testset "objectives are finite at the fitted estimate" begin
    # 32 GHQuadrature cells of the external stress run reported `Inf` objectives while
    # CI stayed green, because nothing here asserted finiteness on a good fixture.
    for (name, res) in (
            ("MLE", fx_mle()), ("MAP", fx_map()), ("VI", fx_vi()),
            ("Pooled", fx_pooled()), ("Laplace", fx_laplace()), ("FOCEI", fx_focei()),
            ("GHQuadrature", fx_ghq()), ("SAEM", fx_saem()), ("MCEM", fx_mcem()),
        )
        @testset "$name" begin
            @test isfinite(get_objective(res))
        end
    end
    for (name, res) in (
            ("Laplace", fx_laplace()), ("FOCEI", fx_focei()),
            ("GHQuadrature", fx_ghq()), ("SAEM", fx_saem()), ("MCEM", fx_mcem()),
        )
        @testset "$name likelihoods" begin
            @test isfinite(get_loglikelihood(res))
            @test isfinite(
                get_marginal_likelihood(
                    res; level = 2, serialization = _INV_SER
                )
            )
        end
    end
end

@testset "censored outcome distributions" begin
    # Issue #197: any third-party `Distribution` with a `logpdf` works as an outcome
    # without integration code -- `Distributions.censored` stands in here for
    # CensoredDistributions.jl, which exercises the same generic dispatch.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.6; scale = :log)
            ω = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            μ = a + η + 0.1 * t
            y ~ censored(Normal(μ, σ); upper = 2.0)
        end
    end
    df = DataFrame(
        ID = repeat(1:6, inner = 3), t = repeat([0.0, 1.0, 2.0], 6),
        y = [
            1.0, 1.4, 2.0, 0.7, 1.2, 1.9, 1.3, 2.0, 2.0, 0.9, 1.1, 1.6,
            1.5, 1.8, 2.0, 0.6, 1.0, 1.7,
        ]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    for (name, method) in (
            ("Laplace", NoLimits.Laplace(; optim_kwargs = (maxiters = 3,))),
            (
                "GHQuadrature",
                NoLimits.GHQuadrature(;
                    level = 2,
                    optim_kwargs = (maxiters = 3,)
                ),
            ),
            ("Pooled", NoLimits.Pooled(; optim_kwargs = (maxiters = 3,))),
        )
        @testset "$name" begin
            @test isfinite(get_objective(fit_model(dm, method)))
        end
    end

    # FOCEI dispatches on a fixed family whitelist for its Fisher-information
    # surrogate, so it rejects censored outcomes by design rather than silently.
    @test_throws ErrorException fit_model(dm, NoLimits.FOCEI())

    # Truncation at ±Inf or at a support edge: Distributions' normalizer has NaN Dual
    # partials in the scale, which left the scale of a truncated outcome at its start value.
    for (mk, mref, x) in (
            (s -> truncated(Normal(1.0, s), -Inf, 2.0), s -> truncated(Normal(1.0, s); upper = 2.0), 0.5),
            (s -> truncated(Normal(1.0, s), 0.0, Inf), s -> truncated(Normal(1.0, s); lower = 0.0), 0.5),
            (s -> truncated(LogNormal(0.0, s), 0.0, 5.0), s -> truncated(LogNormal(0.0, s); upper = 5.0), 1.2),
            (s -> truncated(Exponential(s), 0.0, 5.0), s -> truncated(Exponential(s); upper = 5.0), 1.2),
        )
        f = s -> NoLimits._accum_obs_cols(zero(s), (; y = mk(s)), (; y = [x]), 1)
        fref = s -> logpdf(mref(s), x)
        @test f(0.8) ≈ fref(0.8)
        @test ForwardDiff.derivative(f, 0.8) ≈ ForwardDiff.derivative(fref, 0.8)
    end
end

# Invalid iteration/chain/sample counts used to construct fine and fail deep inside the
# fit (BoundsError, 0/0, or a silently substituted default) — reject them up front (#226).
@testset "estimator options reject non-positive counts" begin
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, maxiters = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, n_chains = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, kappa = 0.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, consecutive_params = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, t0 = -1)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, mcmc_steps = 0)
    @test_throws ErrorException NoLimits.MCEM(; maxiters = 0)
    @test_throws ErrorException NoLimits.MCEM(; consecutive_params = 0)
    @test_throws ErrorException NoLimits.MCEM(; sample_schedule = 0)
    @test_throws ErrorException NoLimits.MCEM(; sample_schedule = Int[])
    @test_throws ErrorException NoLimits.MCEM(; sample_schedule = [10, 0])
    @test_throws ErrorException NoLimits.EBEOptions(; multistart_n = 0)
    @test_throws ErrorException NoLimits.EBEOptions(; multistart_n = 5, multistart_k = 6)
    @test_throws ErrorException NoLimits.EBEOptions(; max_rounds = 0)
    @test_throws ArgumentError NoLimits.GHQuadrature(; level = 0)
    @test_throws ArgumentError NoLimits.GHQuadrature(; level = (η = 0,))
    # Valid settings still construct.
    @test NoLimits.SAEM(; louis_draws = 50, maxiters = 3) isa NoLimits.SAEM
    @test NoLimits.MCEM(; sample_schedule = [5, 7]) isa NoLimits.MCEM
end

# Misspelled symbols used to silently select a different algorithm, and out-of-domain
# schedule/annealing values silently changed the estimator (#229).
@testset "estimator options reject invalid schedule settings" begin
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_schedule = :bad)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_phase2_kappa = NaN)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_phase2_kappa = 1.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_schedule = :exponetial)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_alpha = 2.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_iters = -5)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, small_n_chain_target = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, anneal_min_sd = 0.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, var_lb_value = 0.0)
    @test_throws ErrorException NoLimits.MCMC(; turing_kwargs = (n_adapt = -1,))
    @test_throws ErrorException NoLimits.MCMC(; turing_kwargs = (n_samples = 0,))
    @test_throws ErrorException NoLimits.Laplace(; theta_tol = -1.0)
    # Deprecated keywords (#588) stay accepted; defaults do not warn.
    @test_deprecated NoLimits.Laplace(; theta_tol = 0.01)
    @test_deprecated NoLimits.FOCEI(; theta_tol = 0.01)
    @test_deprecated NoLimits.Laplace(; use_hutchinson = true)
    @test_deprecated NoLimits.Laplace(; hutchinson_n = 4)
    @test_logs NoLimits.Laplace(; theta_tol = 0.0, use_hutchinson = false, hutchinson_n = 8)
    # sa_anneal_alpha = 0 stays valid: it is the documented way to disable annealing.
    @test NoLimits.SAEM(; louis_draws = 50, sa_anneal_alpha = 0.0) isa NoLimits.SAEM

    # A custom γ schedule is checked where it is used, not just at construction.
    bad = NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom, sa_schedule_fn = (i, o) -> 2.0).saem
    @test_throws ErrorException NoLimits._saem_gamma_schedule(1, bad)
    good = NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom, sa_schedule_fn = (i, o) -> 0.25).saem
    @test NoLimits._saem_gamma_schedule(1, good) == 0.25
end

# Symbol-valued options also accept strings, so the Python/R bindings need no
# per-function conversion (#255). Invalid strings must fail exactly like invalid symbols.
@testset "symbol options accept strings (#255)" begin
    @test NoLimits._as_symbol("abc") === :abc
    @test NoLimits._as_symbol(:abc) === :abc
    @test NoLimits._as_symbol(nothing) === nothing

    s_str = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = "two_phase", sa_anneal_schedule = "linear",
        builtin_stats = "auto", resid_var_param = "σ",
        ebe_multistart_sampling = "random", ebe_rescue_multistart_sampling = "random"
    ).saem
    s_sym = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = :two_phase, sa_anneal_schedule = :linear,
        builtin_stats = :auto, resid_var_param = :σ,
        ebe_multistart_sampling = :random, ebe_rescue_multistart_sampling = :random
    ).saem
    @test s_str.sa_schedule === s_sym.sa_schedule
    @test s_str.sa_anneal_schedule === s_sym.sa_anneal_schedule
    @test s_str.builtin_stats === s_sym.builtin_stats
    @test s_str.resid_var_param === s_sym.resid_var_param
    @test s_str.ebe_multistart_sampling === s_sym.ebe_multistart_sampling
    @test s_str.ebe_rescue.sampling === s_sym.ebe_rescue.sampling
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_schedule = "bad")
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_schedule = "exponetial")

    l_str = NoLimits.Laplace(; multistart_sampling = "random", nan_recovery = "fd")
    l_sym = NoLimits.Laplace(; multistart_sampling = :random, nan_recovery = :fd)
    @test l_str.multistart.sampling === l_sym.multistart.sampling
    @test l_str.nan_recovery === l_sym.nan_recovery

    for (T, kw) in (
            (NoLimits.FOCEI, :multistart_sampling), (NoLimits.GHQuadrature, :multistart_sampling),
        )
        @test getfield(T(; kw => "random").multistart, :sampling) ===
            getfield(T(; kw => :random).multistart, :sampling)
    end

    m_str = NoLimits.MCEM(; ebe_multistart_sampling = "random")
    m_sym = NoLimits.MCEM(; ebe_multistart_sampling = :random)
    @test m_str.ebe.sampling === m_sym.ebe.sampling
    @test NoLimits.MiniBatch(m_str; schedule = "all").schedule === :all
    @test NoLimits.MCEM_IS(; proposal = "prior").proposal ===
        NoLimits.MCEM_IS(; proposal = :prior).proposal

    @test NoLimits.EBEOptions(; sampling = "random").sampling ===
        NoLimits.EBEOptions(; sampling = :random).sampling
    @test NoLimits.MCIntegrator(; mode = "prior").mode ===
        NoLimits.MCIntegrator(; mode = :prior).mode
    @test_throws ErrorException NoLimits.MCIntegrator(; mode = "turnig")

    ms_str = NoLimits.Multistart(; sampling = "lhs", screening = "ebe")
    ms_sym = NoLimits.Multistart(; sampling = :lhs, screening = :ebe)
    @test (ms_str.sampling, ms_str.screening) === (ms_sym.sampling, ms_sym.screening)
    for T in (NoLimits.Pooled, NoLimits.PooledMap)
        @test T(; refreeze_check = "refit").refreeze_check ===
            T(; refreeze_check = :refit).refreeze_check
        @test_throws ErrorException T(; refreeze_check = "warm")
    end

    dm = fx_nore_dm()
    @test NoLimits.get_params(dm; scale = "untransformed") ==
        NoLimits.get_params(dm; scale = :untransformed)
    @test_throws ErrorException NoLimits.get_params(dm; scale = "untransfomed")
    res = fx_mle()
    @test NoLimits.get_params(res; scale = "transformed") ==
        NoLimits.get_params(res; scale = :transformed)
    @test_throws ErrorException NoLimits.get_params(res; scale = "transfomed")

    m_str2 = set_solver_config(fx_nore_model(); saveat_mode = "auto", closed_form = "off")
    m_sym2 = set_solver_config(fx_nore_model(); saveat_mode = :auto, closed_form = :off)
    @test get_solver_config(m_str2).saveat_mode === get_solver_config(m_sym2).saveat_mode
    @test get_solver_config(m_str2).closed_form === get_solver_config(m_sym2).closed_form
end

# NamedTuple-shaped options also accept AbstractDicts, so a Python dict (which arrives
# as a PyDict) needs no wrapper-side conversion (#257). A dict argument must produce the
# same result as the NamedTuple spelling, and the same error when it is invalid.
@testset "NamedTuple options accept dicts (#257)" begin
    nt = NoLimits._as_namedtuple(Dict("a" => Dict(:b => 1), :c => 2.0))
    @test nt.a == (; b = 1)          # nested dicts convert too
    @test nt.c === 2.0
    # A PyDict is `AbstractDict{Any, Any}`; its values must arrive converted.
    @test NoLimits._as_namedtuple(Dict{Any, Any}("show_trace" => true)) == (; show_trace = true)
    @test NoLimits._as_namedtuple(Dict()) == NamedTuple()
    @test NoLimits._as_namedtuple(nothing) === nothing
    @test NoLimits._as_namedtuple((; x = 1)) == (; x = 1)
    # Non-symbol keys have no NamedTuple spelling: `constants_re` group levels are
    # matched by value, so an integer-keyed dict must survive unchanged.
    d_int = Dict(1 => 0.0)
    @test NoLimits._as_namedtuple(d_int) === d_int

    for T in (NoLimits.MLE, NoLimits.MAP, NoLimits.Pooled, NoLimits.PooledMap)
        @test T(; optim_kwargs = Dict("maxiters" => 4)).optim_kwargs ==
            T(; optim_kwargs = (; maxiters = 4)).optim_kwargs
    end
    for T in (NoLimits.Laplace, NoLimits.FOCEI, NoLimits.GHQuadrature)
        m_d = T(; optim_kwargs = Dict("maxiters" => 4), inner_kwargs = Dict(:abstol => 1.0e-4))
        m_nt = T(; optim_kwargs = (; maxiters = 4), inner_kwargs = (; abstol = 1.0e-4))
        @test m_d.optim_kwargs == m_nt.optim_kwargs
        @test m_d.inner.kwargs == m_nt.inner.kwargs
    end
    @test NoLimits.GHQuadrature(; level = Dict("η" => 5)).level ==
        NoLimits.GHQuadrature(; level = (; η = 5)).level
    @test_throws ArgumentError NoLimits.GHQuadrature(; level = Dict("η" => 0))

    s_d = NoLimits.SAEM(;
        louis_draws = 50,
        optim_kwargs = Dict("iterations" => 4), turing_kwargs = Dict("n_samples" => 2),
        ebe_optim_kwargs = Dict("maxiters" => 2), re_cov_params = Dict("η" => "ω"),
        sa_anneal_targets = Dict("ω" => 0.5)
    ).saem
    s_nt = NoLimits.SAEM(;
        louis_draws = 50,
        optim_kwargs = (; iterations = 4), turing_kwargs = (; n_samples = 2),
        ebe_optim_kwargs = (; maxiters = 2), re_cov_params = (; η = :ω),
        sa_anneal_targets = (; ω = 0.5)
    ).saem
    @test s_d.turing_kwargs == s_nt.turing_kwargs
    @test s_d.ebe_optim_kwargs == s_nt.ebe_optim_kwargs
    @test s_d.re_cov_params == s_nt.re_cov_params   # values name a parameter: :ω, not "ω"
    @test s_d.sa_anneal_targets == s_nt.sa_anneal_targets
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, turing_kwargs = Dict("n_samples" => 0))

    m_d = NoLimits.MCEM(;
        optim_kwargs = Dict("iterations" => 4), turing_kwargs = Dict("n_samples" => 2),
        ebe_optim_kwargs = Dict("maxiters" => 2)
    )
    m_nt = NoLimits.MCEM(;
        optim_kwargs = (; iterations = 4), turing_kwargs = (; n_samples = 2),
        ebe_optim_kwargs = (; maxiters = 2)
    )
    @test m_d.optim_kwargs == m_nt.optim_kwargs
    @test m_d.e_step.turing_kwargs == m_nt.e_step.turing_kwargs
    @test m_d.ebe.optim_kwargs == m_nt.ebe.optim_kwargs
    # Any other optim_kwargs value is rejected by every constructor (#533).
    for T in (
            NoLimits.MLE, NoLimits.MAP, NoLimits.Pooled, NoLimits.PooledMap, NoLimits.Laplace,
            NoLimits.FOCEI, NoLimits.GHQuadrature, NoLimits.MCEM, NoLimits.VEM,
        )
        @test_throws "$(nameof(T)): optim_kwargs must be a NamedTuple" T(; optim_kwargs = 5)
    end
    @test_throws "SAEM: optim_kwargs must be a NamedTuple" NoLimits.SAEM(; louis_draws = 50, optim_kwargs = [1])
    @test_throws "MiniBatch: optim_kwargs must be a NamedTuple" NoLimits.MiniBatch(NoLimits.MLE(); schedule = 2, optim_kwargs = 5)
    @test NoLimits.MCMC(; turing_kwargs = Dict("n_samples" => 2)).turing_kwargs ==
        NoLimits.MCMC(; turing_kwargs = (; n_samples = 2)).turing_kwargs
    @test_throws ErrorException NoLimits.MCMC(; turing_kwargs = Dict("n_samples" => 0))
    @test NoLimits.VI(; turing_kwargs = Dict("n_samples" => 2)).turing_kwargs ==
        NoLimits.VI(; turing_kwargs = (; n_samples = 2)).turing_kwargs
    @test NoLimits.Multistart(; dists = Dict("a" => Normal(0.0, 1.0))).dists ==
        NoLimits.Multistart(; dists = (; a = Normal(0.0, 1.0))).dists

    cfg_d = get_solver_config(set_solver_config(fx_nore_model(); kwargs = Dict("abstol" => 1.0e-8)))
    cfg_nt = get_solver_config(set_solver_config(fx_nore_model(); kwargs = (; abstol = 1.0e-8)))
    @test cfg_d.kwargs == cfg_nt.kwargs

    # ── fit_model options and its post-fit accessors ──
    dm = fx_nore_dm()
    mle = NoLimits.MLE(; optim_kwargs = (maxiters = 3,))
    fit_d = fit_model(
        dm, mle; constants = Dict("σ" => 0.5), penalty = Dict("a" => 10.0),
        theta_0_untransformed = Dict("a" => 0.25), ode_kwargs = Dict{Any, Any}(),
        serialization = _SER
    )
    fit_nt = fit_model(
        dm, mle; constants = (; σ = 0.5), penalty = (; a = 10.0),
        theta_0_untransformed = (; a = 0.25), serialization = _SER
    )
    @test NoLimits.get_params(fit_d; scale = :untransformed) ==
        NoLimits.get_params(fit_nt; scale = :untransformed)
    @test get_objective(fit_d) == get_objective(fit_nt)
    err(f) = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end
    e_d = err(() -> fit_model(dm, mle; constants = Dict("nope" => 1.0), serialization = _SER))
    e_nt = err(() -> fit_model(dm, mle; constants = (; nope = 1.0), serialization = _SER))
    @test !isempty(e_nt)
    @test e_d == e_nt
    @test_throws ErrorException fit_model(dm, mle; constants = [1.0], serialization = _SER)

    # Nested dict, and an integer group level that must not be turned into a symbol.
    res = fx_laplace()
    re_d = NoLimits.get_random_effects(res; constants_re = Dict("η" => Dict(1 => 0.0)))
    re_nt = NoLimits.get_random_effects(res; constants_re = (; η = Dict(1 => 0.0)))
    @test isequal(re_d.η, re_nt.η)
    @test NoLimits.get_loglikelihood(res; ode_kwargs = Dict("reltol" => 1.0e-6)) ==
        NoLimits.get_loglikelihood(res; ode_kwargs = (; reltol = 1.0e-6))
    e_lvl_d = err(() -> NoLimits.get_random_effects(res; constants_re = Dict("η" => Dict(99 => 0.0))))
    e_lvl_nt = err(() -> NoLimits.get_random_effects(res; constants_re = (; η = Dict(99 => 0.0))))
    @test !isempty(e_lvl_nt)
    @test e_lvl_d == e_lvl_nt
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

@testset "Poisson fast path at the λ=0 boundary (#249)" begin
    # 0 * log(0) used to be NaN, which the accumulator turned into -Inf for a case
    # Distributions scores at 0.0.
    @test NoLimits._fast_logpdf(Poisson(0.0), 0.0) == logpdf(Poisson(0.0), 0)
    @test NoLimits._fast_logpdf(Poisson(0.0), 0.0) == 0.0
    @test NoLimits._fast_logpdf(Poisson(0.0), 1.0) == -Inf
    for λ in (0.0, 1.0e-12, 0.5, 3.0), y in (0.0, 1.0, 4.0)
        @test NoLimits._fast_logpdf(Poisson(λ), y) ≈ logpdf(Poisson(λ), Int(y)) atol = 1.0e-10
    end
    # d/dλ logpdf(Poisson(λ), 0) = -1 at λ = 0; the NaN branch poisoned the Dual.
    g = ForwardDiff.derivative(λ -> NoLimits._fast_logpdf(Poisson(λ), 0.0), 0.0)
    @test g == -1.0
    @test ForwardDiff.derivative(λ -> NoLimits._fast_logpdf(Poisson(λ), 2.0), 1.5) ≈ 2 / 1.5 - 1
end

@testset "Saturated Dual probabilities score like Float64 (#593)" begin
    # logistic(40) == 1.0 in Float64 but carries a partial; d/dx log logistic(x) = logistic(-x).
    sat(x) = 1 / (1 + exp(-x))
    score(d, y) = NoLimits._accum_obs_val(0.0, y, d, :y, 1)
    ε = sat(-40.0)
    cases = (
        (Bernoulli, x -> (sat(x),), 1, ε),
        (Binomial, x -> (3, sat(x)), 3, 3ε),
        (Binomial, x -> (3, 1 - sat(x)), 0, 3ε),
        (NegativeBinomial, x -> (2.0, sat(x)), 0, 2ε),
        (Categorical, x -> ([sat(x), 1 - sat(x)],), 1, ε),
        (Geometric, x -> (sat(x),), 2, nothing),
    )
    for (D, args, y, dexp) in cases
        @test Distributions.params(NoLimits._outcome_dist(D, args(40.0)...)) == Distributions.params(D(args(40.0)...))
        v64 = score(NoLimits._outcome_dist(D, args(40.0)...), y)
        vd = score(NoLimits._outcome_dist(D, args(ForwardDiff.Dual(40.0, 1.0))...), y)
        @test ForwardDiff.value(vd) == v64
        if dexp !== nothing
            @test ForwardDiff.derivative(x -> score(NoLimits._outcome_dist(D, args(x)...), y), 40.0) ≈ dexp rtol = 1.0e-8
        end
    end
    # A primal value outside the support is still rejected, as for Float64.
    @test_throws DomainError NoLimits._outcome_dist(Geometric, 1 - sat(ForwardDiff.Dual(40.0, 1.0)))
    @test_throws DomainError Geometric(1 - sat(40.0))

    # Sites that call `logpdf` directly: FOCE and HMM emissions.
    T = ForwardDiff.Dual{Nothing, Float64, 1}
    binD(x) = NoLimits._outcome_dist(Binomial, 3, sat(x))
    @test NoLimits._foce_sum_logpdf([binD(40.0)], [3], nothing, Float64) ≈ 0.0 atol = 1.0e-12
    @test ForwardDiff.derivative(x -> NoLimits._foce_sum_logpdf([binD(x)], [3], nothing, typeof(x)), 40.0) ≈ 3ε rtol = 1.0e-8
    # The saturated transition entry 1 - sat(x) is 0.0 with a negative partial.
    hmm(x) = DiscreteTimeDiscreteStatesHMM(
        [sat(x) 1 - sat(x); 0.5 0.5], (binD(x), Binomial(3, 0.5)), Categorical([0.5, 0.5])
    )
    @test ForwardDiff.value(logpdf(hmm(ForwardDiff.Dual(40.0, 1.0)), 3)) ≈ logpdf(hmm(40.0), 3) rtol = 1.0e-12
    @test isfinite(ForwardDiff.derivative(x -> logpdf(hmm(x), 3), 40.0))
    mvhmm(x) = MVDiscreteTimeDiscreteStatesHMM(
        [sat(x) 1 - sat(x); 0.5 0.5], ((binD(x), Normal()), (Binomial(3, 0.5), Normal())),
        Categorical([0.5, 0.5])
    )
    @test ForwardDiff.value(logpdf(mvhmm(ForwardDiff.Dual(40.0, 1.0)), [3, 0.0])) ≈ logpdf(mvhmm(40.0), [3, 0.0]) rtol = 1.0e-12
    @test_throws DomainError NoLimits._hmm_check_transition_matrix([T(1.0) T(-1.0e-9); T(0.5) T(0.5)])

    # Constructors the @formulas rewrite routes: qualified, broadcast, map; keywords stay.
    rw(ex) = NoLimits._formulas_rewrite_calls(ex, Set{Symbol}(), Set{Symbol}())
    @test rw(:(Bernoulli(p))) == :(_outcome_dist(Bernoulli, p))
    @test rw(:(Distributions.Bernoulli(p))) == :(_outcome_dist(Distributions.Bernoulli, p))
    @test rw(:(Bernoulli.(p))) == :(_outcome_dist.(Bernoulli, p))
    @test rw(:(map(Binomial, n, p))) == :(map(_OutcomeCtor{Binomial}(), n, p))
    @test rw(:(Bernoulli(p; check_args = false))) == :(Bernoulli(p; check_args = false))
    # @helpers bodies get the same routing.
    h = @helpers begin
        mk(p) = Bernoulli(p)
        mkv(p) = Bernoulli.(p)
        mkm(p) = map(Binomial, [3], p)
    end
    @test ForwardDiff.derivative(x -> logpdf(h.mk(sat(x)), 1), 40.0) ≈ ε rtol = 1.0e-8
    @test ForwardDiff.derivative(x -> logpdf(only(h.mkv([sat(x)])), 1), 40.0) ≈ ε rtol = 1.0e-8
    @test only(h.mkm([sat(ForwardDiff.Dual(40.0, 1.0))])) isa Binomial
end

@testset "Dual outcome containers score like Float64 (#604)" begin
    sat(x) = 1 / (1 + exp(-x))
    od = NoLimits._outcome_dist
    score(d, y) = NoLimits._accum_obs_val(0.0, y, d, :y, 1)
    bin(p) = od(Binomial, 3, p)
    ber(p) = od(Bernoulli, p)
    mix(c, w) = od(MixtureModel, c, w)
    prod2(x) = product_distribution([bin(sat(x)), bin(sat(x - 1) / 2)])
    mix2(x) = mix([bin(sat(x)), bin(sat(x) / 2)], [0.7, 0.3])
    # every case has a component probability or weight that rounds to 0 or 1 at x = 40
    cases = (
        (prod2, [3, 1]),
        (x -> product_distribution([bin(sat(x)), Poisson(1 + sat(x - 1))]), [3, 1]), # abstract component type
        (x -> product_distribution(bin(sat(x)), Normal(x / 10, 1.0)), [3, 1.5]), # tuple of components
        (mix2, 3),
        (x -> mix([ber(1 - sat(x)), ber(sat(x) / 2)], [0.7, 0.3]), 1), # component at -Inf
        (x -> mix([od(Geometric, sat(x)), od(Geometric, sat(x) / 2)], [0.7, 0.3]), 2),
        (x -> mix([Binomial(3, 0.8), Binomial(3, 0.3)], [sat(x), 1 - sat(x)]), 2), # weight at 0
        (x -> product_distribution([mix2(x), mix2(x - 1)]), [3, 2]),
        (x -> mix([prod2(x), product_distribution([bin(0.5), bin(sat(x))])], [0.4, 0.6]), [3, 2]), # second product at -Inf
        (x -> censored(bin(sat(x)); lower = 1), 3),
        (x -> censored(mix2(x); lower = 1), 3),
        (x -> 1 + bin(sat(x)), 4),
        # inert truncation bounds have NaN partials in Distributions
        (x -> mix([truncated(Normal(x / 10, x / 40), 0.0, Inf), Normal(x / 10, 1.0)], [0.7, 0.3]), 1.5),
        (x -> truncated(mix([Normal(x / 10, 1.0), Normal(1.0, 2.0)], [sat(x), 1 - sat(x)]), 0.0, 9.0), 1.5),
    )
    fdm = FiniteDifferences.central_fdm(5, 1)
    # log ∫ p(y | x) N(x; β, ω²) dx on a wide grid, whose far nodes saturate at both ends
    z = range(-10.0, 10.0; length = 41)
    function marginal(mk, y, v)
        ls = map(zk -> (l = NoLimits._accum_obs_val(zero(eltype(v)), y, mk(v[1] + v[2] * zk), :y, 1); exp(l - zk^2 / 2)), z)
        return log(sum(ls))
    end
    for (mk, y) in cases
        d = mk(40.0)
        @test NoLimits._fast_logpdf(d, y) === nothing # Float64 stays with `logpdf`
        @test NoLimits._outcome_logpdf(d, y) === logpdf(d, y)
        for f in (score, NoLimits._outcome_logpdf)
            v = f(mk(ForwardDiff.Dual(40.0, 1.0)), y)
            @test ForwardDiff.value(v) ≈ logpdf(d, y) atol = 1.0e-12
            @test ForwardDiff.partials(v, 1) ≈ fdm(x -> f(mk(x), y), 40.0) atol = 1.0e-8
            @test isfinite(ForwardDiff.derivative(x -> ForwardDiff.derivative(u -> f(mk(u), y), x), 40.0))
        end
    end
    for (mk, y) in cases[1:12]
        v0 = [2.0, 6.0]
        f = v -> marginal(mk, y, v)
        r = ForwardDiff.gradient!(ForwardDiff.DiffResults.GradientResult(v0), f, v0)
        @test ForwardDiff.DiffResults.value(r) ≈ f(v0) rtol = 1.0e-12
        @test ForwardDiff.DiffResults.gradient(r) ≈ FiniteDifferences.grad(fdm, f, v0)[1] rtol = 1.0e-7
    end
    # a weight of exactly 0 keeps its derivative p₂(y) / p₁(y) - 1
    fw(w) = score(mix([Binomial(3, 0.8), Binomial(3, 0.3)], [1 - w, w]), 1)
    @test ForwardDiff.derivative(fw, 0.0) ≈ pdf(Binomial(3, 0.3), 1) / pdf(Binomial(3, 0.8), 1) - 1
    # impossible under every component, wrong length, partly observed: as for Float64
    xd = ForwardDiff.Dual(40.0, 1.0)
    @test score(mix([bin(sat(xd)), bin(sat(xd))], [0.4, 0.6]), 1) == -Inf
    @test_throws DimensionMismatch score(prod2(xd), [3])
    @test_throws "partially observed" score(prod2(xd), [3, missing])
    @test_throws DomainError mix([Normal(), Normal()], [sat(xd), 0.5])
    # multivariate HMM emission
    hmm(x) = MVDiscreteTimeDiscreteStatesHMM(
        [0.6 0.4; 0.5 0.5], (prod2(x), product_distribution([Binomial(3, 0.5), Binomial(3, 0.5)])), Categorical([0.5, 0.5])
    )
    @test ForwardDiff.value(logpdf(hmm(xd), [3, 1])) ≈ logpdf(hmm(40.0), [3, 1]) rtol = 1.0e-12
    @test NoLimits._formulas_rewrite_calls(:(MixtureModel(c, w)), Set{Symbol}(), Set{Symbol}()) ==
        :(_outcome_dist(MixtureModel, c, w))
end

@testset "CategoricalLogits and CategoricalLogitsSequence (#717)" begin
    sm(z) = exp.(z .- maximum(z)) ./ sum(exp.(z .- maximum(z)))
    z = [0.3, -1.2, 2.0, 0.0, 700.0 - 699.5]
    d, c = CategoricalLogits(z), Categorical(sm(z))
    for k in 0:6
        @test logpdf(d, k) ≈ logpdf(c, k) atol = 1.0e-12
        @test logpdf(d, Float64(k)) ≈ logpdf(c, k) atol = 1.0e-12
        @test cdf(d, k) ≈ cdf(c, k) atol = 1.0e-12
    end
    @test [quantile(d, q) for q in (0.05, 0.3, 0.7, 0.99)] == [quantile(c, q) for q in (0.05, 0.3, 0.7, 0.99)]
    # shared logits normalise once in a product
    @test logpdf(product_distribution(fill(d, 3)), [1, 3, 3]) ≈ logpdf(product_distribution(fill(c, 3)), [1, 3, 3]) atol = 1.0e-12
    @test logpdf(d, 2.5) == -Inf
    @test logpdf(CategoricalLogits([1000.0, 0.0]), 2) ≈ -1000.0 # stable at large logits
    @test mode(d) == mode(c) && mean(d) ≈ mean(c) && var(d) ≈ var(c)
    @test ncategories(d) == 5 && support(d) == 1:5 && probs(d) ≈ probs(c)
    r1, r2 = MersenneTwister(3), MersenneTwister(3)
    @test [rand(r1, d) for _ in 1:200] == [rand(r2, c) for _ in 1:200]
    draws = rand(MersenneTwister(5), d, 20_000)
    @test [count(==(k), draws) / 20_000 for k in 1:5] ≈ probs(c) atol = 0.015
    @test (@inferred logpdf(d, 3)) isa Float64
    @test (@inferred logpdf(CategoricalLogits(Float32.(z)), 3)) isa Float32
    @test logpdf(CategoricalLogits(Float32.(z)), 9) === -Inf32
    g = ForwardDiff.gradient(v -> logpdf(CategoricalLogits(v), 3), z)
    @test g ≈ (1:5 .== 3) .- sm(z) atol = 1.0e-12
    @test ForwardDiff.hessian(v -> logpdf(CategoricalLogits(v), 3), z) ≈
        ForwardDiff.hessian(v -> log(sm(v)[3]), z) atol = 1.0e-10

    Z = [z reverse(z) 0.1 .* z]
    s = CategoricalLogitsSequence(Z)
    pd = product_distribution([Categorical(sm(col)) for col in eachcol(Z)])
    @test length(s) == 3 && ncategories(s) == 5
    for ids in ([1, 5, 3], [2.0, 2.0, 4.0])
        @test logpdf(s, ids) ≈ logpdf(pd, ids) atol = 1.0e-12
    end
    @test logpdf(s, [1, 6, 3]) == -Inf
    @test_throws DimensionMismatch logpdf(s, [1, 2])
    @test (@inferred logpdf(CategoricalLogitsSequence(Float32.(Z)), [1, 2, 3])) isa Float32
    @test mean(s) ≈ mean(pd) && var(s) ≈ var(pd) && mode(s) == [mode(Categorical(sm(col))) for col in eachcol(Z)]
    @test rand(MersenneTwister(4), s) isa Vector{Int}
    @test rand(MersenneTwister(4), s) == [rand(MersenneTwister(4), pd)...]
    gs = ForwardDiff.gradient(v -> logpdf(CategoricalLogitsSequence(reshape(v, 5, 3)), [1, 5, 3]), vec(Z))
    @test gs ≈ ForwardDiff.gradient(v -> logpdf(product_distribution([Categorical(sm(col)) for col in eachcol(reshape(v, 5, 3))]), [1, 5, 3]), vec(Z)) atol = 1.0e-12
    @test NoLimits._dist_marginals(s)[2] isa CategoricalLogits

    # Same Laplace fit as the softmax `Categorical` formulation; post-fit tools work for both forms.
    df0 = DataFrame(ID = repeat(1:12, inner = 4), t = repeat(1.0:4.0, 12))
    df0.y = ones(Int, nrow(df0))
    df0.s = [[1, 1] for _ in 1:nrow(df0)]
    m_logits = @Model begin
        @fixedEffects begin
            a = RealVector([0.2, -0.1])
            ω = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ CategoricalLogits([a[1] + η, a[2] * t, 0.0])
            s ~ CategoricalLogitsSequence(hcat([a[1] + η, a[2] * t, 0.0], [a[2], 0.0, η]))
        end
    end
    m_cat = @Model begin
        @fixedEffects begin
            a = RealVector([0.2, -0.1])
            ω = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Categorical(exp.([a[1] + η, a[2] * t, 0.0]) ./ sum(exp.([a[1] + η, a[2] * t, 0.0])))
            s ~ product_distribution([Categorical(exp.([a[1] + η, a[2] * t, 0.0]) ./ sum(exp.([a[1] + η, a[2] * t, 0.0]))), Categorical(exp.([a[2], 0.0, η]) ./ sum(exp.([a[2], 0.0, η])))])
        end
    end
    sim = simulate_data(
        DataModel(m_logits, df0; primary_id = :ID, time_col = :t);
        rng = MersenneTwister(1), theta_untransformed = ComponentArray(a = [1.0, -0.5], ω = 1.2)
    )
    @test all(in(1:3), sim.y)
    @test all(v -> length(v) == 2 && all(in(1:3), v), sim.s)
    dm_l = DataModel(m_logits, sim; primary_id = :ID, time_col = :t)
    dm_c = DataModel(m_cat, sim; primary_id = :ID, time_col = :t)
    θ0 = NoLimits.get_params(dm_l; scale = :untransformed)
    o_l = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_l, θ0)
    o_c = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_c, θ0)
    @test o_l[1] ≈ o_c[1] rtol = 1.0e-10
    @test collect(o_l[2]) ≈ collect(o_c[2]) rtol = 1.0e-8
    r_l = fit_model(dm_l, NoLimits.Laplace())
    r_c = fit_model(dm_c, NoLimits.Laplace())
    @test NoLimits.get_objective(r_l) ≈ NoLimits.get_objective(r_c) rtol = 1.0e-6
    @test collect(NoLimits.get_params(r_l; scale = :untransformed)) ≈
        collect(NoLimits.get_params(r_c; scale = :untransformed)) rtol = 1.0e-3
    # each call re-solves the EB modes to the inner tolerance, so the values agree to about 1e-10
    @test NoLimits.get_loglikelihood(r_l) ≈ NoLimits.get_loglikelihood(dm_c, r_l) rtol = 1.0e-8
    kw = (; residuals = [:pit, :raw, :pearson, :logscore], randomize_discrete = false)
    rd_l = get_residuals(r_l; kw...)
    rd_c = get_residuals(r_l; dm = dm_c, kw...)
    @test all(!ismissing, rd_l.res_raw) && all(!ismissing, rd_l.logscore)
    for col in (:pit, :res_raw, :res_pearson, :logscore)
        # each call re-solves the empirical Bayes modes to the inner tolerance
        @test all(isapprox.(rd_l[!, col], rd_c[!, col]; atol = 1.0e-7))
    end
    @test_throws "does not support outcome distribution" fit_model(dm_l, NoLimits.FOCEI())

    # Padded token sequences (#719): only the observed positions are scored.
    sim_m = copy(sim)
    sim_m.s = [Union{Missing, Int}[k % 3 == 1 ? missing : v[1], k % 3 == 2 ? missing : v[2]] for (k, v) in enumerate(sim.s)]
    dm_m = DataModel(m_logits, sim_m; primary_id = :ID, time_col = :t)
    ηs = [ComponentArray(η = 0.1 * k - 0.6) for k in 1:12]
    lsm(z) = z .- log(sum(exp.(z)))
    function hand(a)
        return sum(eachrow(sim_m)) do r
            η = ηs[r.ID].η
            c1, c2 = [a[1] + η, a[2] * r.t, 0.0], [a[2], 0.0, η]
            l = lsm(c1)[r.y]
            for (j, c) in enumerate((c1, c2))
                ismissing(r.s[j]) || (l += lsm(c)[r.s[j]])
            end
            l
        end
    end
    llm(a) = NoLimits.loglikelihood(dm_m, ComponentArray(vcat(a, θ0.ω), getaxes(θ0)), ηs; serialization = NoLimits.EnsembleSerial())
    @test llm(collect(θ0.a)) ≈ hand(θ0.a) rtol = 1.0e-12
    @test ForwardDiff.gradient(llm, collect(θ0.a)) ≈ ForwardDiff.gradient(hand, collect(θ0.a)) rtol = 1.0e-10
    @test NoLimits.loglikelihood(DataModel(m_cat, sim_m; primary_id = :ID, time_col = :t), θ0, ηs) ≈ llm(collect(θ0.a)) rtol = 1.0e-12
    @test nrow(simulate_data(dm_m; rng = MersenneTwister(2))) == nrow(sim_m)
    rd_m = get_residuals(r_l; dm = dm_m, kw...)
    @test count(!ismissing, rd_m.logscore) > 0
    @test_throws "does not support outcome distribution" fit_model(dm_m, NoLimits.FOCEI())
    # shared logits through the product branch
    pz, cell = product_distribution(fill(CategoricalLogits(z), 3)), NoLimits._MaskedCell(Union{Missing, Int}[2, missing, 4])
    @test NoLimits._masked_logpdf(pz, cell, :s, 1) ≈ lsm(z)[2] + lsm(z)[4] rtol = 1.0e-12
    @test ForwardDiff.gradient(v -> NoLimits._masked_logpdf(product_distribution(fill(CategoricalLogits(v), 3)), cell, :s, 1), z) ≈
        ForwardDiff.gradient(v -> lsm(v)[2] + lsm(v)[4], z) rtol = 1.0e-10
end

# A dispatch-visible ensemble type: `_ensemble_nthreads` is the one place the
# `serialization` object is dispatched on, so a spy can record that the exact object
# passed by the caller reached the cache builder (#244).
struct _SpyEnsemble <: SciMLBase.EnsembleAlgorithm end
const _SPY_CALLS = Ref(0)
NoLimits._ensemble_nthreads(::_SpyEnsemble) = (_SPY_CALLS[] += 1; Threads.maxthreadid())

@testset "GHQ get_loglikelihood dispatches the supplied ensemble (#244)" begin
    dm = fx_re_dm()
    res = fx_ghq()
    _SPY_CALLS[] = 0
    ll_spy = get_loglikelihood(dm, res; serialization = _SpyEnsemble())
    @test _SPY_CALLS[] == 1
    @test isfinite(ll_spy)
    @test ll_spy ≈ get_loglikelihood(dm, res; serialization = _INV_SER)
end

@testset "get_loglikelihood_quadrature accepts any Integer level (#243)" begin
    dm = fx_re_dm()
    res = fx_ghq()
    ll = get_loglikelihood_quadrature(dm, res; level = 2, serialization = _INV_SER)
    @test get_loglikelihood_quadrature(
        dm, res; level = Int8(2), serialization = _INV_SER
    ) == ll
    @test get_loglikelihood_quadrature(
        dm, res; level = UInt(2), serialization = _INV_SER
    ) == ll
    @test_throws ArgumentError get_loglikelihood_quadrature(
        dm, res; level = 0, serialization = _INV_SER
    )
end

# Shared mini-batch infrastructure behind SAEM/MCEM and the MLE/MAP outer loop (#281).
import Optimisers
import OptimizationOptimJL
using Random: MersenneTwister

mutable struct _MBRecorder
    nb::Vector{Int}
    it::Vector{Int}
    rngs::Vector{Any}
end
_MBRecorder() = _MBRecorder(Int[], Int[], Any[])
function (r::_MBRecorder)(nbatches::Int, iter::Int, rng)
    push!(r.nb, nbatches)
    push!(r.it, iter)
    push!(r.rngs, rng)
    return [1, 2]
end

# No installed optimizer opts out of callbacks, so declare one here.
struct _MBNoCallbackOpt <: NoLimits.SciMLBase.AbstractOptimizationAlgorithm end
NoLimits.SciMLBase.allowscallback(::_MBNoCallbackOpt) = false

struct _MBCustomMethod <: NoLimits.FittingMethod end

@testset "mini-batch schedule helpers (#281)" begin
    NL = NoLimits
    rng = MersenneTwister(42)

    @testset "_schedule_batches!" begin
        buf = Int[]
        @test NL._schedule_batches!(buf, :all, 5, 1, rng) == 1:5
        sel = NL._schedule_batches!(Int[], 3, 5, 1, rng)
        @test length(sel) == 3
        @test allunique(sel)
        @test all(i -> 1 <= i <= 5, sel)
        @test length(NL._schedule_batches!(Int[], 9, 5, 1, rng)) == 5
        @test_throws ErrorException NL._schedule_batches!(Int[], 0, 5, 1, rng)
        @test_throws ErrorException NL._schedule_batches!(Int[], -2, 5, 1, rng)
        @test NL._schedule_batches!(Int[], (n, it, r) -> [2, 4], 5, 1, rng) == [2, 4]
        @test NL._schedule_batches!(Int[], _MBRecorder(), 5, 1, rng) == [1, 2]
        @test_throws ErrorException NL._schedule_batches!(Int[], "x", 5, 1, rng)
        @test_throws ErrorException NL._schedule_batches!(Int[], 1.5, 5, 1, rng)
        # a Bool mask or Float indices are rejected, not read as batch 1 (#469)
        @test_throws ArgumentError NL._schedule_batches!(Int[], (n, it, r) -> trues(n), 5, 1, rng)
        @test_throws ArgumentError NL._schedule_batches!(Int[], (n, it, r) -> [1.0, 2.0], 5, 1, rng)
    end

    @testset "_check_update_schedule" begin
        @test NL._check_update_schedule(:all, "X") === :all
        @test NL._check_update_schedule(3, "X") == 3
        f = (n, it, r) -> [1]
        @test NL._check_update_schedule(f, "X") === f
        r = _MBRecorder()
        @test NL._check_update_schedule(r, "X") === r
        @test_throws ErrorException NL._check_update_schedule(0, "X")
        @test_throws ErrorException NL._check_update_schedule(-1, "X")
        @test_throws ErrorException NL._check_update_schedule("x", "X")
        @test_throws ErrorException NL._check_update_schedule(1.5, "X")
    end

    @testset "_minibatch_state lifecycle" begin
        @test NL._minibatch_state(:all, 5, MersenneTwister(1)) === nothing

        st = NL._minibatch_state(2, 5, MersenneTwister(1))
        @test NL._minibatch_current!(nothing) === nothing
        NL._minibatch_current!(st)
        sel1 = copy(st.selected)
        @test length(sel1) == 2
        @test issorted(sel1)
        @test NL._minibatch_scale(st) == 5 / 2
        @test NL._minibatch_scale(nothing) == 1.0
        NL._minibatch_current!(st)
        @test st.selected == sel1              # same iteration keeps the selection
        @test st.iter == 1
        NL._minibatch_advance!(st)
        NL._minibatch_current!(st)
        @test st.iter == 2
        @test length(st.selected) == 2

        # A schedule callable sees the fit rng and one iteration index per advance.
        rec = _MBRecorder()
        rng_fit = MersenneTwister(3)
        st2 = NL._minibatch_state(rec, 4, rng_fit)
        for _ in 1:3
            NL._minibatch_current!(st2)
            NL._minibatch_advance!(st2)
        end
        @test rec.it == [1, 2, 3]
        @test all(==(4), rec.nb)
        @test all(r -> r === rng_fit, rec.rngs)

        # A callable may return any iterable of Int, including an immutable range (#323).
        st_rng = NL._minibatch_state((n, it, r) -> 1:2, 3, MersenneTwister(1))
        NL._minibatch_current!(st_rng)
        @test st_rng.selected == [1, 2]

        st3 = NL._minibatch_state((n, it, r) -> Int[], 4, MersenneTwister(1))
        @test_throws ErrorException NL._minibatch_current!(st3)
        st4 = NL._minibatch_state((n, it, r) -> [7], 4, MersenneTwister(1))
        @test_throws ErrorException NL._minibatch_current!(st4)
    end

    @testset "MiniBatch optimizer resolution" begin
        @test NL._resolve_outer_optimizer(nothing) isa OptimizationOptimJL.LBFGS
        opt(o; s = 3, m = NL.MLE()) = first(NL._minibatch_optimizer(m, s, o, nothing))
        @test opt(nothing; s = :all) isa OptimizationOptimJL.LBFGS
        default_adam = opt(nothing)
        @test default_adam isa Optimisers.Adam
        # Adam(1e-3) did not converge in the default iteration budget (#323).
        @test default_adam.eta == 0.01
        @test_logs (:warn, r"stochastic") opt(OptimizationOptimJL.LBFGS())
        adam = Optimisers.Adam(0.1)
        @test (@test_logs opt(adam)) === adam
        lb = OptimizationOptimJL.LBFGS()
        @test (@test_logs opt(lb; s = :all)) === lb
        chain = Optimisers.OptimiserChain(Optimisers.ClipGrad(1.0), Optimisers.Adam(0.1))
        @test chain isa Optimisers.AbstractRule
        @test (@test_logs opt(chain)) === chain

        # Optimizers that reject callbacks cannot carry the schedule.
        @test_throws ErrorException opt(_MBNoCallbackOpt())
        @test opt(_MBNoCallbackOpt(); s = :all) isa _MBNoCallbackOpt
    end

    @testset "_update_schedule accessor" begin
        @test NL._update_schedule(NL.MLE()) === :all
        @test NL._update_schedule(NL._minibatch_method(NL.MiniBatch(NL.MLE(); schedule = 3))) == 3
        # Custom dev-API methods have no such field and fall back to :all.
        @test NL._update_schedule(_MBCustomMethod()) === :all
        @test_throws ErrorException NL.MiniBatch(_MBCustomMethod(); schedule = 2)
    end

    @testset "_minibatch_solve_kwargs" begin
        st = NL._minibatch_state(2, 5, MersenneTwister(1))
        @test NL._minibatch_solve_kwargs((; maxiters = 2), Optimisers.Adam(), nothing, Returns(nothing)) ==
            (; maxiters = 2)

        kw = NL._minibatch_solve_kwargs((;), Optimisers.Adam(), st, Returns(nothing))
        @test kw.maxiters == 1000
        @test kw.save_best == false
        @test haskey(kw, :callback)
        @test NL._minibatch_solve_kwargs((; maxiters = 7), Optimisers.Adam(), st, Returns(nothing)).maxiters == 7

        kw_lb = NL._minibatch_solve_kwargs((;), OptimizationOptimJL.LBFGS(), st, Returns(nothing))
        @test keys(kw_lb) == (:callback,)

        # A user callback is chained, and repeated iteration numbers advance once.
        seen = Int[]
        invalidated = Ref(0)
        st2 = NL._minibatch_state(2, 5, MersenneTwister(1))
        cb = NL._minibatch_solve_kwargs(
            (; callback = (state, args...) -> (push!(seen, state.iter); false)),
            Optimisers.Adam(), st2, () -> (invalidated[] += 1)
        ).callback
        @test cb((; iter = 1)) == false
        @test cb((; iter = 1)) == false
        @test seen == [1, 1]
        @test st2.iter == 2
        @test invalidated[] == 1
        @test cb((; iter = 2)) == false
        @test st2.iter == 3
        @test invalidated[] == 2

        # Solvers that never set `iter` leave it at 0; the schedule must still advance.
        st3 = NL._minibatch_state(2, 5, MersenneTwister(1))
        cb0 = NL._minibatch_solve_kwargs(
            (;), Optimisers.Adam(), st3, Returns(nothing)
        ).callback
        for _ in 1:3
            @test cb0((; iter = 0)) == false
        end
        @test st3.iter == 4
    end
end

@testset "post-fit convergence checks" begin
    NL = NoLimits
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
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
    n, m = 10, 4
    rng = MersenneTwister(3)
    df = DataFrame(ID = repeat(1:n, inner = m), t = repeat(1.0:m, n))
    eta = 0.7 * randn(rng, n)
    df.y = 1.5 .+ eta[df.ID] .+ 0.4 * randn(rng, n * m)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    lbfgs = OptimizationOptimJL.LBFGS()

    # Descent probe on a constructed objective: a location far from the start is found,
    # a true minimum, a NaN gradient and a gradient pointing out of an active bound are not.
    f(z) = (z[1] - 1.0e6)^2 * 1.0e-12 + z[2]^2
    g(z) = [2.0e-12 * (z[1] - 1.0e6), 2 * z[2]]
    @test NL._postfit_descent_problem(f, g, [0.2, 0.0], nothing, nothing) isa String
    @test NL._postfit_descent_problem(f, g, [1.0e6, 0.0], nothing, nothing) === nothing
    @test occursin("NaN", NL._postfit_descent_problem(f, z -> [NaN, 0.0], [0.2, 0.0], nothing, nothing))
    @test NL._postfit_descent_problem(f, g, [0.2, 0.0], [0.2, -1.0], [2.0e6, 1.0]) isa String
    @test NL._postfit_descent_problem(f, g, [0.2, 0.0], [0.2, -1.0], [0.2, 1.0]) === nothing
    # Tolerances follow a small common weight scale (#459).
    fs(z) = 1.0e-9 * (z[1] - 1.0)^2
    gs(z) = [2.0e-9 * (z[1] - 1.0)]
    @test NL._postfit_descent_problem(fs, gs, [0.0], nothing, nothing) === nothing
    @test NL._postfit_descent_problem(fs, gs, [0.0], nothing, nothing; scale = 1.0e-9) isa String
    dfw = copy(df)
    dfw.w = fill(1.0e-9, nrow(dfw))
    dmw = DataModel(model, dfw; primary_id = :ID, time_col = :t, weights = :w)
    @test NL._weight_scale(dmw) ≈ 1.0e-9
    @test NL._weight_scale(dm) == 1.0
    @test_logs (:warn, r"weights are below 1e-6") NL._warn_small_weights(dmw)
    # likelihood_weights scale the objective as well (#554)
    dfl = copy(df)
    dfl.lw = fill(1.0e-12, nrow(dfl))
    dml = DataModel(model, dfl; primary_id = :ID, time_col = :t, likelihood_weights = :lw)
    @test NL._weight_scale(dml) ≈ 1.0e-12
    @test_logs (:warn, r"weights are below 1e-6") NL._warn_small_weights(dml)
    res_lw = fit_model(dml, NL.Laplace())
    @test NL.get_converged(res_lw) === false
    # the reason is stored with the fit (#646)
    @test !isempty(NL.get_notes(res_lw).not_converged)
    res_ok = fit_model(dm, NL.Laplace())
    @test isempty(NL.get_notes(res_ok).not_converged) == NL.get_converged(res_ok)

    # Zero iterations (e.g. a NaN gradient at the start) is not convergence for a
    # gradient-based optimizer; derivative-free optimizers and unconverged fits are untouched.
    @test (@test_logs (:warn, r"zero iterations") NL._postfit_converged(true, "Laplace", dm, lbfgs; niter = 0)) === false
    @test NL._postfit_converged(true, "Laplace", dm, OptimizationOptimJL.NelderMead(); niter = 0) === true
    # Under a box NelderMead runs inside Fminbox and can stop early: probe it (#492).
    @test (@test_logs (:warn, r"still decreases") NL._postfit_converged(true, "MLE", dm, OptimizationOptimJL.NelderMead(); f = f, g = g, z = [0.2, 0.0], lb = [-1.0e7, -1.0], ub = [1.0e7, 1.0])) === false
    @test NL._postfit_converged(true, "MLE", dm, OptimizationOptimJL.NelderMead(); f = f, g = g, z = [0.2, 0.0]) === true
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 0) === false
    @test NL._postfit_converged(missing, "Laplace", dm, lbfgs; niter = 0) === missing
    # A start that already is the optimum takes zero iterations and is converged.
    @test NL._postfit_converged(true, "MLE", dm, lbfgs; niter = 0, f = f, g = g, z = [1.0e6, 0.0]) === true
    @test (@test_logs (:warn, r"zero iterations") NL._postfit_converged(true, "MLE", dm, lbfgs; niter = 0, f = f, g = z -> [NaN, 0.0], z = [1.0e6, 0.0])) === false
    @test (@test_logs (:warn, r"zero iterations") NL._postfit_converged(true, "MLE", dm, lbfgs; niter = 0, f = f, g = g, z = [1.0e6, 1.0])) === false
    # A failed line search (#646) is decided by the probes: converged at a minimum, not where
    # the objective still decreases or the gradient is NaN. Other failed retcodes stand.
    @test NL._ls_stalled((; original = (; stopped_by = (; ls_failed = true))))
    @test !NL._ls_stalled((; original = (; stopped_by = (; ls_failed = false, iterations = true))))
    @test !NL._ls_stalled((; u = [0.0]))
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [1.0e6, 0.0], stalled = true) === true
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [0.2, 0.0], stalled = true) === false
    why = String[]
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [0.2, 0.0], stalled = true, reasons = why) === false
    @test only(why) isa String
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = z -> [NaN, 0.0], z = [1.0e6, 0.0], stalled = true) === false
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [1.0e6, 0.0]) === false
    @test NL._postfit_converged(false, "Laplace", dm, OptimizationOptimJL.NelderMead(); niter = 5, f = f, g = g, z = [1.0e6, 0.0], stalled = true) === false
    # held log records reach the current logger only on release
    @test_logs (:warn, "held") begin
        held = NL._HeldLogs()
        NL.Logging.with_logger(() -> @warn("held"), held)
        @test length(held.records) == 1
        NL._release_logs(held)
    end
    # Narrow valley: no coordinate step decreases the objective, the gradient direction does.
    fv(z) = 1.0e6 * (z[1] - z[2])^2 - 0.01 * (z[1] + z[2])
    gv(z) = [2.0e6 * (z[1] - z[2]) - 0.01, -2.0e6 * (z[1] - z[2]) - 0.01]
    @test NL._postfit_descent_problem(fv, gv, [0.0, 0.0], nothing, nothing) === nothing
    @test NL._postfit_descent_problem(fv, gv, [0.0, 0.0], nothing, nothing; along_gradient = true) isa String
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = fv, g = gv, z = [0.0, 0.0], stalled = true) === false

    # An RE scale started near 0 stays there (pooled stationary point).
    r_ok = fit_model(dm, NL.Laplace(); theta_0_untransformed = ComponentArray(a = 0.2, σ = 0.3, ω = 0.1))
    @test NL.get_converged(r_ok)
    r_stuck = @test_logs (:warn, r"random-effect scale ω") match_mode = :any fit_model(
        dm, NL.Laplace(); theta_0_untransformed = ComponentArray(a = 0.2, σ = 0.3, ω = 1.0e-6)
    )
    @test NL.get_converged(r_stuck) === false
    # A scale that moved, or a large structural parameter, is not flagged.
    @test isempty(
        NL._postfit_param_problems(
            dm, ComponentArray(a = 0.2, σ = log(1000.0), ω = log(0.3)),
            ComponentArray(a = 0.2, σ = log(1000.0), ω = log(0.35))
        )
    )
    # A restart at the estimate moves nothing; a large residual SD does not flag ω.
    θ_opt = ComponentArray(a = 0.2, σ = log(1.0e4), ω = log(0.3))
    @test isempty(NL._postfit_param_problems(dm, θ_opt, θ_opt))
    @test !isempty(
        NL._postfit_param_problems(
            dm, ComponentArray(a = 0.2, σ = 0.0, ω = log(1.0e-6)),
            ComponentArray(a = 1.5, σ = log(1.0e4), ω = log(1.0e-6))
        )
    )

    # Data far from the start scale: the fit stopped on a flat ridge (F08).
    df_big = copy(df)
    df_big.y .*= 1.0e6
    dm_big = DataModel(model, df_big; primary_id = :ID, time_col = :t)
    r_big = @test_logs (:warn, r"still decreases") match_mode = :any fit_model(dm_big, NL.Laplace())
    @test NL.get_converged(r_big) === false

    # A Float32 start is promoted, so the bounded (Fminbox) path does not mix eltypes.
    θ32 = ComponentArray(a = 0.5f0, σ = 0.3f0, ω = 0.4f0)
    @test eltype(NL._coerce_theta_0(dm, θ32)) === Float64
    r32 = fit_model(dm, NL.Laplace(; lb = ComponentArray(a = -5.0, σ = -7.0, ω = -7.0), optim_kwargs = (; maxiters = 5)); theta_0_untransformed = θ32)
    @test eltype(NL.get_params(r32; scale = :untransformed)) === Float64

    # Discrete random effects are rejected before fitting by every non-MCMC method.
    pois_model = @Model begin
        @fixedEffects begin
            λ = RealNumber(2.0, scale = :log)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Poisson(λ); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    dm_pois = DataModel(pois_model, df; primary_id = :ID, time_col = :t)
    for M in (NL.Laplace(), NL.FOCEI(), NL.SAEM())
        @test_throws "does not support discrete random-effect" fit_model(dm_pois, M)
    end
    # the RE type symbol of a `RandomEffect(CategoricalLogits(...))` is in the rejected list (#717)
    @test all(in(NL._DISCRETE_RE_TYPES), NL._dist_type_symbol.([:(CategoricalLogits(z)), :(NoLimits.CategoricalLogitsSequence(Z))]))

    # Unsupported fit_model keywords are named up front, not a raw MethodError (#465).
    @test_throws r"unsupported keyword .optim_kwargs. for Laplace.*constructor" fit_model(
        dm, NL.Laplace(); optim_kwargs = (; maxiters = 5)
    )
    @test_throws r"unsupported keyword .bogus. for GHQuadrature" fit_model(
        dm, NL.GHQuadrature(level = 2); bogus = 1
    )
    # Multistart checks before any start runs
    @test_throws r"unsupported keyword .bogus. for Laplace" fit_model(
        NL.Multistart(n_draws_requested = 2, n_draws_used = 2), dm, NL.Laplace(); bogus = 1
    )
    @test_throws r"unsupported keyword .constant. for MLE" fit_model(
        dm, NL.MLE(); constant = (a = 1.0,)
    )
    @test_throws r"MLE does not support .constants_re." fit_model(
        dm, NL.MLE(); constants_re = (η = Dict(1 => 0.5),)
    )
    # Unsupported ensembles are rejected instead of running serially (#497).
    @test_throws r"EnsembleSplitThreads.*not supported" fit_model(
        dm, NL.Laplace(); serialization = SciMLBase.EnsembleSplitThreads()
    )
    @test_throws r"fold_serialization" NL.fit_cv(
        NL.cross_validate(dm, 2), NL.Laplace();
        fold_serialization = SciMLBase.EnsembleSplitThreads()
    )
end

@testset "NaN outer gradient from a truncated RE is not reported as converged" begin
    rng = MersenneTwister(27)
    N, nobs = 25, 5
    ids = repeat(1:N, inner = nobs)
    fr = rand(rng, Gamma(4.0, 0.25), N)
    df = DataFrame(
        ID = ids, t = repeat(collect(1.0:nobs), N),
        y = [rand(rng, Poisson(1.5 * fr[ids[i]])) for i in eachindex(ids)]
    )
    model = @Model begin
        @fixedEffects begin
            mu = RealNumber(1.0; scale = :log)
            κ = RealNumber(4.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            z = RandomEffect(truncated(Normal(1.0, 1 / sqrt(κ)), 0.0, Inf); column = :ID)
        end
        @formulas begin
            y ~ Poisson(mu * z)
        end
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    # Distributions' normalizer of the Inf-truncation has NaN Dual partials; _logpdf_ad
    # uses the finite bound only, so the GHQ gradient is finite and matches differences.
    θ0 = NoLimits.get_params(dm; scale = :untransformed)
    gq(x) = NoLimits.ghq_marginal(dm, ComponentArray(x, getaxes(θ0)); level = 3)
    g = ForwardDiff.gradient(gq, collect(θ0))
    h = 1.0e-6
    gfd = [(gq(collect(θ0) .+ h .* (1:2 .== k)) - gq(collect(θ0) .- h .* (1:2 .== k))) / (2h) for k in 1:2]
    @test all(isfinite, g)
    @test g ≈ gfd rtol = 1.0e-5
    r = fit_model(dm, NoLimits.GHQuadrature(level = 3))
    @test NoLimits.get_iterations(r) > 0
    @test NoLimits.get_params(r; scale = :untransformed).κ != 4.0
    # A failed fit that never left its start is not returned silently.
    opt = NoLimits.GHQuadrature().optimizer
    @test (@test_logs (:warn, r"zero iterations") NoLimits._postfit_converged(false, "GHQuadrature", dm, opt; niter = 0, g = z -> [NaN], z = [0.0])) === false
    @test (@test_logs (:warn, r"zero iterations") match_mode = :any NoLimits._postfit_converged(true, "Laplace", dm, opt; niter = 0, g = z -> [NaN], z = [0.0])) === false
    # the non-finite-fit warning names bounded-support random effects (#478)
    θu = NoLimits.get_params(r; scale = :untransformed)
    @test NoLimits._bounded_support_res(dm, θu) == [:z]
    @test (@test_logs (:warn, r"Random effect\(s\) z have bounded support") NoLimits._warn_nonfinite_fit(dm, θu, "Laplace")) === nothing
end

@testset "NaN outer gradient at a finite objective: nan_recovery (#639)" begin
    # For a < 1 the last term is 0 with a NaN derivative (sqrt at a zero with zero partials),
    # as 0 * Inf in a higher-order derivative gives in real models.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            ω = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η + 1.0e-300 * sqrt(max(a - 1.0, 0.0)), σ)
        end
    end
    rng = MersenneTwister(5)
    n = 12
    df = DataFrame(ID = repeat(1:n, inner = 4), t = repeat(1.0:4.0, n))
    df.y = 2.0 .+ 0.4 .* randn(rng, n)[df.ID] .+ 0.3 .* randn(rng, nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = NoLimits.get_params(dm; scale = :untransformed)
    @test any(isnan, NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ0)[2])
    r = fit_model(dm, NoLimits.Laplace(; nan_recovery = :fd))
    @test NoLimits.get_iterations(r) > 0
    @test NoLimits.get_converged(r)
    @test NoLimits.get_params(r; scale = :untransformed).a ≈ 2.0 atol = 0.4
    # :backtrack (the default) reports a zero gradient there: the fit ends at its start
    @test NoLimits.Laplace().nan_recovery === :backtrack
    r_bt = @test_logs (:warn, r"zero iterations") match_mode = :any fit_model(dm, NoLimits.Laplace())
    @test NoLimits.get_converged(r_bt) === false
    @test NoLimits.get_params(r_bt; scale = :untransformed).a == 0.5
end

@testset "state^parameter at a zero state: finite Laplace gradient (#639)" begin
    @test NoLimits._prob_ctor_rewrite(:(x^g), identity) == :(_pow(x, g))
    @test NoLimits._prob_ctor_rewrite(:(x^2), identity) == :(x^2)
    # Nested Duals, base zero in every entry: 0 * Inf in ForwardDiff's rule for two Duals.
    d(v, p) = ForwardDiff.Dual{:a}(ForwardDiff.Dual{:b}(v, p), ForwardDiff.Dual{:b}(0.0, 0.0))
    ent(z::Real) = [z]
    ent(z::ForwardDiff.Dual) = vcat(ent(ForwardDiff.value(z)), (ent(p) for p in ForwardDiff.partials(z))...)
    x, y = d(0.0, 0.0), d(1.5, 1.0)
    @test all(iszero, ent(NoLimits._pow(x, y))) && NoLimits._pow(x, y) isa typeof(x^y)
    @test ent(NoLimits._pow(d(1.3, 1.0), y)) == ent(d(1.3, 1.0)^y)
    @test NoLimits._pow(2.0, 3) == 8.0
    # C(0) = 0 does not depend on the parameters; the exponent exp(0.5) is below 3.
    model = @Model begin
        @fixedEffects begin
            tk = RealNumber(-1.0)
            tg = RealNumber(0.5)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.2; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @preDifferentialEquation begin
            k = exp(tk + η)
            g = exp(tg)
        end
        @DifferentialEquation begin
            D(C) ~ k - k * C
        end
        @initialDE begin
            C = 0.0
        end
        @formulas begin
            y ~ Normal(C(t)^g, σ)
        end
    end
    rng = MersenneTwister(3)
    n, ts = 8, [0.0, 0.5, 1.0, 2.0, 4.0]
    df = DataFrame(ID = repeat(1:n, inner = length(ts)), t = repeat(ts, n))
    k = exp.(-1.0 .+ 0.3 .* randn(rng, n))
    df.y = (1 .- exp.(-k[df.ID] .* df.t)) .^ exp(0.5) .+ 0.1 .* randn(rng, nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_params(dm; scale = :untransformed)
    og(θ) = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ; rng = MersenneTwister(1))
    g = og(θ)[2]
    @test all(isfinite, g)
    fd = map(eachindex(θ)) do i
        θp, θm = copy(θ), copy(θ)
        θp[i] += 1.0e-5
        θm[i] -= 1.0e-5
        (og(θp)[1] - og(θm)[1]) / 2.0e-5
    end
    @test collect(g) ≈ fd rtol = 1.0e-5
end

# NewtonInner stops on x_abstol with gradients near 1e-7; that must not warn (#471).
@testset "EBE gradient warning threshold" begin
    @test !NoLimits._ebe_grad_exceeds([2.6e-7, 0.0], 1.0e-8)
    @test NoLimits._ebe_grad_exceeds([0.0, 1.0e-5], 1.0e-8)
    # gradients are judged in posterior standard deviations where the precision exceeds 1 (#682)
    H = [-1.0e17 0.0; 0.0 -0.25]
    @test !NoLimits._ebe_grad_exceeds(abs.(NoLimits._ebe_grad_scaled([10.0, 0.0], H)), 1.0e-8)
    @test NoLimits._ebe_grad_exceeds(abs.(NoLimits._ebe_grad_scaled([0.0, 1.0e-5], H)), 1.0e-8)
    @test NoLimits._ebe_grad_scaled([10.0, 0.0], nothing) == [10.0, 0.0]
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
