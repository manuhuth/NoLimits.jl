using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using FiniteDifferences
using ForwardDiff
using Optimization
using OptimizationOptimJL
using Random
using SciMLBase

# Two inner modes: y ~ N(η², 0.1) with y = 4 gives η ≈ ±2. With η ~ N(μ, 1) and μ > 0 the
# positive mode is the better one; μ < 0 makes the negative mode the better one.
function _aws_dm(df = DataFrame(ID = [1, 2], t = [0.0, 0.0], y = [4.0, 4.0]))
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(η^2, 0.1)
        end
    end
    return DataModel(model, df; primary_id = :ID, time_col = :t)
end

function _aws_setup(dm, warm::Bool)
    method = NoLimits.Laplace(; multistart_n = 0, multistart_k = 0)
    inner = NoLimits._resolve_inner_options(method.inner, dm)
    ms = NoLimits._resolve_multistart_options(method.multistart, inner)
    _, binfos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    llc = build_ll_cache(dm; force_saveat = true)
    cache = NoLimits._init_laplace_eval_cache(length(binfos), Float64)
    warm && (cache.warm = [Float64[] for _ in binfos])
    kw = (;
        inner = inner, hessian = method.hessian, cache_opts = method.cache, multistart = ms,
        rng = Random.Xoshiro(1), serialization = SciMLBase.EnsembleSerial(),
    )
    obj(μ) = NoLimits._laplace_objective_only(
        dm, binfos, ComponentArray(μ = μ), cc, llc, cache; kw...
    )
    return (; obj, cache, binfos, cc, llc, inner)
end

@testset "AcceptedWarmStarts" begin
    dm = _aws_dm()

    @testset "defaults unchanged" begin
        @test NoLimits.Laplace().warm_starts === nothing
        @test NoLimits.FOCEI().warm_starts === nothing
        @test NoLimits._init_laplace_eval_cache(2, Float64).warm === nothing
        @test_throws ErrorException NoLimits.MiniBatch(
            NoLimits.Laplace(; warm_starts = AcceptedWarmStarts()); schedule = 2
        )
        @test_throws ErrorException AcceptedWarmStarts(; multistart_every = 0)
        @test !NoLimits._supports_refresh(OptimizationOptimJL.LBFGS())
        # callback protocol after a multistart that changed the modes
        st = (; iter = 2, u = [0.0])
        cb(action, user = nothing) = NoLimits._AcceptedWarmCallback((_, _) -> action, user)
        @test cb(:refresh)(st, 0.0) === :refresh
        @test cb(:refresh, (s, f) -> true)(st, 0.0) === true        # the user's halt wins
        @test cb(false)(st, 0.0) === false
        c = cb(true)                                                # halt, solve again from u
        @test c(st, 0.0) === true && c.restart == st.u
        c = cb(true, (s, f) -> true)                                # the user's halt: no restart
        @test c(st, 0.0) === true && c.restart === nothing
        # limits of the next solve after 3 iterations and 1.5 s
        ck(kw) = NoLimits._chain_kwargs(kw, (:maxiters, :iterations), 3, 1.5)
        @test ck((; maxiters = 10, maxtime = 2.0, reltol = 1.0e-3)) ==
            (; maxiters = 7, maxtime = 0.5, reltol = 1.0e-3)
        @test ck((; iterations = 3, maxiters = nothing)) == (; iterations = 1, maxiters = nothing)
    end

    @testset "value at θ does not depend on earlier trial points" begin
        # warm starts committed once at θ0 = 0.5 (positive mode); the trial point θ_far = -3
        # pulls the modes to the negative branch.
        s1 = _aws_setup(dm, true)
        s1.obj(0.5)
        NoLimits._commit_warm!(s1.cache)
        s1.obj(-3.0)
        v_hist = s1.obj(0.4)
        s2 = _aws_setup(dm, true)
        s2.obj(0.5)
        NoLimits._commit_warm!(s2.cache)
        v_direct = s2.obj(0.4)
        @test v_hist == v_direct
        @test all(b -> b[1] > 0, s1.cache.bstar_cache.b_star)
        # default rule: warm start from the last evaluated θ, so the history matters here
        d1 = _aws_setup(dm, false)
        d1.obj(0.5)
        d1.obj(-3.0)
        d2 = _aws_setup(dm, false)
        d2.obj(0.5)
        @test d1.obj(0.4) != d2.obj(0.4)
    end

    @testset "multistart finds the better mode" begin
        s = _aws_setup(dm, true)
        s.obj(-3.0)               # modes on the negative branch
        NoLimits._commit_warm!(s.cache)
        s.obj(0.5)                # warm-started: stays on the negative (worse) branch
        @test all(b -> b[1] < 0, s.cache.bstar_cache.b_star)
        v_before = s.obj(0.5)
        ws = AcceptedWarmStarts(; multistart_every = 1)
        changed = NoLimits._laplace_accepted_multistart!(
            s.cache, dm, s.binfos, ComponentArray(μ = 0.5), s.cc, s.llc, s.inner, ws
        )
        @test changed
        @test all(b -> b[1] > 0, s.cache.bstar_cache.b_star)
        NoLimits._commit_warm!(s.cache)
        s.cache.θ_cache = nothing
        @test s.obj(0.5) < v_before
        # nothing to improve: no change
        @test !NoLimits._laplace_accepted_multistart!(
            s.cache, dm, s.binfos, ComponentArray(μ = 0.5), s.cc, s.llc, s.inner, ws
        )
        # a gain of 1e-7 from re-solving the same mode is no change (#426, #731); d_min = 0
        # starts next to the mode
        logf1() = NoLimits._laplace_logf_batch(
            dm, s.binfos[1], ComponentArray(μ = 0.5), s.cache.bstar_cache.b_star[1], s.cc, s.llc
        )
        f_mode = logf1()
        foreach(b -> (b .+= 1.1e-5), s.cache.bstar_cache.b_star)
        @test 5.0e-8 < f_mode - logf1() < 2.0e-7
        @test !NoLimits._laplace_accepted_multistart!(
            s.cache, dm, s.binfos, ComponentArray(μ = 0.5), s.cc, s.llc, s.inner,
            AcceptedWarmStarts(; multistart_every = 1, d_min = 0.0)
        )
        # a batch at the limit of raises keeps its mode (#731)
        foreach(b -> (b .= -2.0), s.cache.bstar_cache.b_star)
        @test NoLimits._laplace_accepted_multistart!(
            s.cache, dm, s.binfos, ComponentArray(μ = 0.5), s.cc, s.llc, s.inner, ws;
            raises = [NoLimits._MAX_MODE_RAISES, NoLimits._MAX_MODE_RAISES - 1]
        )
        @test s.cache.bstar_cache.b_star[1] == [-2.0] && s.cache.bstar_cache.b_star[2][1] > 0
        # a stored mode with log f = -Inf is still replaced
        foreach(b -> fill!(b, 1.0e200), s.cache.bstar_cache.b_star)
        @test NoLimits._laplace_accepted_multistart!(
            s.cache, dm, s.binfos, ComponentArray(μ = 0.5), s.cc, s.llc, s.inner, ws
        )
        @test all(b -> abs(abs(b[1]) - 2) < 0.1, s.cache.bstar_cache.b_star)
    end

    @testset "legacy options: initial multistart, no refresh, per-individual seed" begin
        ws = AcceptedWarmStarts()
        @test !ws.initial_multistart && ws.refresh
        # streams keyed by seed and ID label, not by data position (#532)
        s = _aws_setup(dm, true)
        ws7 = AcceptedWarmStarts(; seed = 7)
        labels = Dict(v => k for (k, v) in dm.id_index)
        for info in s.binfos
            h = NoLimits._fnv1a(UInt64(7), NoLimits._id_label_hash(labels[only(info.inds)]))
            @test rand(NoLimits._aws_rng(ws7, dm, info)) == rand(Random.Xoshiro(h))
        end
        # initial multistart: with μ = 0 the default start η = 0 is a stationary point of
        # the log-joint, the inner solve stays there; the multistart finds a mode at |η| ≈ 2.
        # d_min = 1: with the default 2 prior sd a batch keeps a draw only if one of its 25
        # draws lies beyond |η| = 2, which depends on the stream (#532).
        s0 = _aws_setup(dm, true)
        s0.obj(0.0)
        @test all(b -> abs(b[1]) < 1.0e-6, s0.cache.bstar_cache.b_star)
        wsi = AcceptedWarmStarts(; initial_multistart = true, d_min = 1.0)
        @test NoLimits._laplace_accepted_multistart!(
            s0.cache, dm, s0.binfos, ComponentArray(μ = 0.0), s0.cc, s0.llc, s0.inner, wsi;
            from_default = true
        )
        @test all(b -> abs(abs(b[1]) - 2) < 0.1, s0.cache.bstar_cache.b_star)
        # a fit from μ = 0 leaves the saddle η = 0 with or without the initial multistart:
        # the cold inner solve multistarts at a stationary point with indefinite -H (F07)
        for ims in (false, true)
            logs, _ = Test.collect_test_logs() do
                fit_model(
                    dm, NoLimits.Laplace(;
                        warm_starts = AcceptedWarmStarts(; initial_multistart = ims, refresh = false),
                        optim_kwargs = (; maxiters = 2)
                    );
                    theta_0_untransformed = ComponentArray(μ = 0.0),
                    serialization = SciMLBase.EnsembleSerial()
                )
            end
            @test !any(l -> occursin("never became finite", string(l.message)), logs)
        end
    end

    @testset "fit with AcceptedWarmStarts" begin
        calls = Ref(0)
        user_cb = (state, f) -> (calls[] += 1; false)
        for M in (NoLimits.Laplace, NoLimits.FOCEI)
            calls[] = 0
            res = fit_model(
                dm, M(;
                    warm_starts = AcceptedWarmStarts(; multistart_every = 2),
                    optim_kwargs = (; maxiters = 20, callback = user_cb)
                );
                serialization = SciMLBase.EnsembleSerial()
            )
            @test isfinite(NoLimits.get_objective(res))
            @test calls[] > 0                       # the user's callback still runs
        end
        # the post-fit EBE solve is cold: committed warm starts are dropped first (F43)
        logs, _ = Test.collect_test_logs() do
            fit_model(
                dm, NoLimits.Laplace(;
                    warm_starts = AcceptedWarmStarts(; multistart_every = 1, initial_multistart = true),
                    optim_kwargs = (; maxiters = 20)
                );
                serialization = SciMLBase.EnsembleSerial()
            )
        end
        @test !any(l -> occursin("EBE gradient tolerance", string(l.message)), logs)
        # #674: the default fit keeps the accepted modes for the post-fit check; the reported
        # objective is the cold objective at the estimate where the two agree
        res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (; maxiters = 20)); serialization = SciMLBase.EnsembleSerial())
        θ̂ = NoLimits.get_params(res; scale = :untransformed)
        ev = fit_model(dm, NoLimits.Laplace(); constants = NamedTuple(θ̂), serialization = SciMLBase.EnsembleSerial())
        @test NoLimits.get_objective(res) ≈ NoLimits.get_objective(ev) rtol = 1.0e-8
    end

    @testset "replacement that raises the objective (#731)" begin
        # Individual 1 (x = 0) has a mode at every integer k, with log f = -(k - μ)²/2 and a
        # Laplace term that grows by 1.5 per step; individual 2 has its mode at y = m. With the
        # first at k the optimum is μ = (k + m)/2, where an integer closer to μ has the higher
        # log f and the larger objective.
        model_s = @Model begin
            @fixedEffects begin
                μ = RealNumber(0.1)
            end
            @covariates begin
                t = Covariate()
                x = Covariate()
            end
            @randomEffects begin
                η = RandomEffect(Normal(μ, 1.0); column = :ID)
            end
            @formulas begin
                y ~ Normal(x * η + (1 - x) * sin(π * η) * exp(1.5 * η), 0.1)
            end
        end
        function fit(M, m; ws = (;), halt = _ -> false, kw = (;), optim_kwargs...)
            dm_s = DataModel(
                model_s, DataFrame(ID = [1, 2], t = zeros(2), x = [0.0, 1.0], y = [0.0, m]);
                primary_id = :ID, time_col = :t
            )
            iters = Int[]
            method = M(;
                warm_starts = AcceptedWarmStarts(; multistart_every = 1, d_min = 0.5, ws...),
                optim_kwargs = (;
                    maxiters = 100, optim_kwargs...,
                    callback = (s, f) -> (push!(iters, s.iter); halt(iters)),
                ), kw...
            )
            res = fit_model(dm_s, method; serialization = SciMLBase.EnsembleSerial())
            return (;
                res, iters, μ = NoLimits.get_params(res; scale = :untransformed).μ,
                converged = NoLimits.get_converged(res), n = NoLimits.get_iterations(res),
                restarts = count(iszero, diff(iters)), why = NoLimits.get_notes(res).not_converged,
            )
        end
        L = NoLimits.Laplace
        for M in (L, NoLimits.FOCEI)
            r = fit(M, 1.4)     # k = 0 -> 1; the line search failed there, at μ = 1.1
            @test r.converged && r.restarts == 1
            @test r.μ ≈ 1.2 atol = 0.01
            @test isempty(r.why)
            # one iteration count over both solves; Optim.jl also calls at the start point
            @test r.iters == sort(r.iters) && r.n == r.iters[end] - 1
        end
        r = fit(L, 1.4)
        i = findfirst(iszero, diff(r.iters))      # callbacks before the restart
        # maxiters holds for the whole chain, also where the raise is at the last iteration
        for n in (i - 1, i)
            rn = fit(L, 1.4; maxiters = n)
            @test rn.n == n && rn.restarts == n - i + 1
            @test rn.why == ["optimizer return code MaxIters"]
        end
        # the user's halt at the iterate of the raise ends the fit
        rh = fit(L, 1.4; halt = it -> length(it) == i)
        @test length(rh.iters) == i && rh.restarts == 0 && !rh.converged
        # bounds: Fminbox, whose callback objective includes the barrier
        rb = fit(L, 1.4; kw = (; lb = ComponentArray(μ = -5.0), ub = ComponentArray(μ = 5.0)))
        @test rb.converged && rb.restarts == 1
        @test rb.μ ≈ 1.2 atol = 0.01
        # refresh = false: the stale values stay
        rs = fit(L, 1.4; ws = (; refresh = false))
        @test !rs.converged && rs.restarts == 0
        @test rs.μ ≈ 1.1 atol = 0.01
        # two raises, k = 0 -> 1 -> 2
        r2 = fit(L, 2.6)
        @test r2.converged && r2.restarts == 2
        @test r2.μ ≈ 2.3 atol = 0.01
        # after two raises the batch keeps k = 2, although 3 is closer to μ = 3.3
        rc = fit(L, 4.6)
        @test rc.restarts == NoLimits._MAX_MODE_RAISES
        @test rc.μ ≈ 3.3 atol = 0.01
    end

    @testset "inner solve escapes a stationary saddle at the prior mean (F07)" begin
        # μ = 0: log f is even in η, so the default start η = 0 is stationary with indefinite -H
        θ = ComponentArray(μ = 0.0)
        @test all(b -> abs(abs(b[1]) - 2) < 0.1, NoLimits.empirical_bayes(dm, θ))
        vL, _ = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ)
        vF, _ = NoLimits.objective_and_gradient(NoLimits.FOCEI(), dm, θ)
        @test isfinite(vL) && isfinite(vF)
        @test vF ≈ vL rtol = 0.05

        # nested REs (block-arrow batches, three subjects per site): the same check on the
        # structured Hessian. At the saddle Laplace gave -Inf and FOCEI a value ~10 too low.
        model_n = @Model begin
            @fixedEffects begin
                μ = RealNumber(0.0)
                c = RealNumber(1.5; scale = :log)
                ωs = RealNumber(0.4; scale = :log)
                σ = RealNumber(0.3; scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                η = RandomEffect(Normal(μ, 1.0); column = :ID)
                ηs = RandomEffect(Normal(0.0, ωs); column = :SITE)
            end
            @formulas begin
                y ~ Normal(ηs + c * η^2, σ)
            end
        end
        df_n = DataFrame(
            ID = repeat(1:6, inner = 2), SITE = repeat(["A", "B"], inner = 6),
            t = repeat([0.0, 1.0], 6),
            y = [2.3, 2.0, 1.8, 2.2, 2.6, 2.4, 1.5, 1.9, 2.1, 2.5, 2.0, 1.7]
        )
        dm_n = DataModel(model_n, df_n; primary_id = :ID, time_col = :t)
        θn = ComponentArray(μ = 0.0, c = 1.5, ωs = 0.4, σ = 0.3)
        vLn, _ = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_n, θn)
        vFn, _ = NoLimits.objective_and_gradient(NoLimits.FOCEI(), dm_n, θn)
        @test isfinite(vLn) && isfinite(vFn)
        @test vLn ≈ -19.10298 rtol = 1.0e-4    # best mode by an independent multistart Newton
        @test vFn ≈ vLn rtol = 0.01

        @testset "multistart_progress counts individuals (#587)" begin
            # Site A: one individual with its mode at 0 (no multistart), RE dimension 2;
            # site B: three saddle individuals, dimension 4.
            # The bar starts at the work done before B: 1 of 4 individuals, not 2 of 6 coordinates.
            df_p = DataFrame(
                ID = repeat(1:4, inner = 2), SITE = repeat(["A", "B", "B", "B"], inner = 2),
                t = repeat([0.0, 1.0], 4), y = [-1.0, -1.2, 2.3, 2.0, 1.8, 2.2, 2.6, 2.4]
            )
            dm_p = DataModel(model_n, df_p; primary_id = :ID, time_col = :t)
            txt = mktemp() do path, io
                redirect_stderr(io) do
                    NoLimits.objective_and_gradient(
                        NoLimits.Laplace(; multistart_progress = true), dm_p, θn;
                        serialization = SciMLBase.EnsembleSerial()
                    )
                end
                flush(io)
                read(path, String)
            end
            pct = [parse(Int, m.captures[1]) for m in eachmatch(r"EBE multistart\s+(\d+)%", txt)]
            @test !isempty(pct) && first(pct) == 25 && last(pct) == 100
        end

        @testset "warm-started inner solve leaves a saddle (#586)" begin
            # At c = 0.005 η = 0 is the mode of every individual, at θn a saddle that stays
            # stationary. One cache, θa then θn, as in consecutive fit evaluations; structured
            # (block-arrow) and dense batches, with and without AcceptedWarmStarts. The
            # warm-started value was -Inf.
            θa = ComponentArray(μ = 0.0, c = 0.005, ωs = 0.4, σ = 0.3)
            _, binfos, cc = NoLimits._build_re_batch_infos(dm_n, NamedTuple())
            llc = build_ll_cache(dm_n; force_saveat = true)
            M = NoLimits.Laplace()
            inner = NoLimits._resolve_inner_options(M.inner, dm_n)
            kw = (;
                inner = inner, hessian = M.hessian, cache_opts = M.cache,
                multistart = NoLimits._resolve_multistart_options(M.multistart, inner),
                rng = Random.Xoshiro(1), serialization = SciMLBase.EnsembleSerial(),
            )
            for structured in (true, false), aws in (false, true)
                cache = NoLimits._init_laplace_eval_cache(length(binfos), Float64)
                aws && (cache.warm = [Float64[] for _ in binfos])
                obj(θ) = structured ?
                    NoLimits._laplace_objective_only(dm_n, binfos, θ, cc, llc, cache; kw...) :
                    NoLimits._laplace_objective_only_impl(dm_n, binfos, θ, cc, llc, cache; kw...)
                obj(θa)
                @test all(b -> all(iszero, b[1:3]), cache.bstar_cache.b_star)
                aws && NoLimits._commit_warm!(cache)
                @test -obj(θn) ≈ vLn rtol = 1.0e-8
            end

            # Where -H is not definite both paths take the same bounded step, so they end in
            # the same mode (the growing shift of the structured path ended in worse ones).
            newton = NewtonInner(; curvature = NoLimits.ExactHessianCurvature(), x_abstol = 1.0e-10)
            rng = Random.Xoshiro(1)
            ad = NoLimits._init_laplace_ad_cache(length(binfos))
            for (bi, info) in enumerate(binfos)
                st = NoLimits._ba_structure(dm_n, info, cc)
                @test all(1:200) do _
                    b0 = 0.1 .* randn(rng, NoLimits.get_n_b(info))
                    s = NoLimits._ba_newton_solve(st, dm_n, θn, cc, llc, nothing, b0, newton)
                    d = NoLimits._newton_inner_solve(dm_n, info, θn, cc, llc, ad, bi, b0, newton)
                    isapprox(s.u, d.u; atol = 1.0e-6)
                end
            end
            # With more than `max_dim` effects in the batch the step is the diagonal shift, which
            # needs no eigenvalues of the whole batch.
            st = NoLimits._ba_structure(dm_n, binfos[1], cc)
            b0 = fill(0.05, NoLimits.get_n_b(binfos[1]))
            ctxs = NoLimits._ba_theta_ctxs(st, newton.curvature, dm_n, θn, cc, llc, nothing, b0)
            _, g, Hs = NoLimits._ba_grad_hess(st, newton.curvature, dm_n, θn, b0, cc, llc, nothing, ctxs)
            @test NoLimits._ba_factor(st, Hs) === nothing
            Δ = NoLimits._ba_solve(st, NoLimits._ba_factor_jittered(st, Hs), g)
            unit(x) = x ./ maximum(abs, x)
            step(max_dim) = NoLimits._ba_newton_solve(
                st, dm_n, θn, cc, llc, nothing, b0, NewtonInner(; max_dim, maxiters = 1)
            ).u .- b0
            @test unit(step(length(b0) - 1)) ≈ unit(Δ)
            @test !isapprox(unit(step(length(b0))), unit(Δ); rtol = 1.0e-3)

            # FOCEI: its curvature is positive definite at the saddle. With the site effects
            # held at 0, η = 0 stays exactly stationary, the warm solve returns at its start
            # and gets the exact-Hessian check; it gave a finite wrong value. Laplace alike.
            cre = (; ηs = (; A = 0.0, B = 0.0))
            _, binfos_c, cc_c = NoLimits._build_re_batch_infos(dm_n, cre)
            for (Mc, hmode) in (
                    (NoLimits.Laplace(), NoLimits._ExactHess()),
                    (NoLimits.FOCEI(), NoLimits._FOCEIHess(true)),
                )
                inner_m = NoLimits._resolve_inner_options(Mc.inner, dm_n)
                kw_m = (;
                    inner = inner_m, hessian = Mc.hessian, cache_opts = Mc.cache, hmode = hmode,
                    multistart = NoLimits._resolve_multistart_options(Mc.multistart, inner_m),
                    rng = Random.Xoshiro(1), serialization = SciMLBase.EnsembleSerial(),
                )
                new_cache() = NoLimits._init_laplace_eval_cache(length(binfos_c), Float64)
                obj_c(θ, cache) = NoLimits._laplace_objective_only(
                    dm_n, binfos_c, θ, cc_c, llc, cache; kw_m...
                )
                cold = obj_c(θn, new_cache())
                cache = new_cache()
                obj_c(θa, cache)
                @test all(b -> all(iszero, b), cache.bstar_cache.b_star)
                @test isfinite(cold)
                @test obj_c(θn, cache) ≈ cold rtol = 1.0e-8
                @test !all(b -> all(iszero, b), cache.bstar_cache.b_star)
            end

            # safety net after the final cold re-solve
            @test !NoLimits._warn_warm_cold_gap(10.0, 10.0 + 1.0e-6, dm_n, "FOCEI")
            @test !NoLimits._warn_warm_cold_gap(NaN, 10.0, dm_n, "FOCEI")
            @test (@test_logs (:warn, r"modes the optimizer tracked") NoLimits._warn_warm_cold_gap(14.0, 10.0, dm_n, "FOCEI"))
            # restart rule (#640): only where the fresh modes give the lower objective
            @test NoLimits._stale_modes(14.0, 10.0, dm_n)
            @test !NoLimits._stale_modes(10.0, 14.0, dm_n)
            @test !NoLimits._stale_modes(10.0 + 1.0e-6, 10.0, dm_n)
            @test !NoLimits._stale_modes(NaN, 10.0, dm_n)
            # Restart rounds with stubs: solve k ends at the cold objective objs[k].
            function rounds(objs, stale, usable = _ -> true, tie...)
                calls = Symbol[]
                r = NoLimits._stale_mode_rounds(
                    (sol, niter) -> (; sol, niter, final_obj = objs[sol]),
                    r -> (push!(calls, :restart); (r.sol + 1, r.niter + 10)),
                    r -> stale[r.sol],
                    (r, niter) -> (push!(calls, :restore); merge(r, (; niter))),
                    1, 10, usable, tie...
                )
                return r.sol, r.niter, calls
            end
            @test rounds([5.0], [false]) == (1, 10, Symbol[])
            @test rounds([5.0, 4.0, 3.0], [true, true, false]) == (3, 30, [:restart, :restart])
            # a restart that does not end lower: the round it began from, with its iterations
            @test rounds([5.0, 4.0, 4.0], [true, true, true]) == (2, 30, [:restart, :restart, :restore])
            # one that ends at the same objective and only then is converged
            @test rounds([5.0, 5.0], [true, false], _ -> true, (new, r) -> new.sol == 2) == (2, 20, [:restart])
            @test rounds([5.0, 4.0, 3.0, 2.0, 1.0], fill(true, 5)) == (4, 40, fill(:restart, 3))
            # #646: a tracked mode with the higher log f replaces the cold one as the start
            bs = [[0.4], [0.1], [0.3], Float64[]]
            trk = [[-1.2], [0.2], nothing, Float64[]]
            lfs(bi, b) = bi == 1 ? (b[1] < 0 ? -1.0 : -6.9) : -abs(b[1])
            @test NoLimits._keep_better_modes!(bs, trk, lfs, lc -> 1.0e-3)
            @test bs == [[-1.2], [0.1], [0.3], Float64[]]
            @test !NoLimits._keep_better_modes!(bs, trk, lfs, lc -> 1.0e-3)
            # objective not finite with the cold modes: every tracked one with a finite log f
            bs = [[0.4], [0.1], [0.3], Float64[]]
            @test NoLimits._keep_better_modes!(bs, trk, (bi, b) -> b[1] > 0.3 ? -Inf : lfs(bi, b), Returns(-Inf))
            @test bs == [[-1.2], [0.2], [0.3], Float64[]]
            # Laplace (#639): a lower restart with a mode that splits is dropped as well
            @test rounds([5.0, 4.0, 3.0], [true, true, false], r -> r.sol != 3) ==
                (2, 30, [:restart, :restart, :restore])

            # singular-surface check: at c = σ²/(2 Σ y) individual 3 (Σ y = 5) has -H = 0
            # at η = 0, where its mode splits; at c = 0.005 every -H is positive. Dense batches
            # (site effects held) and block-arrow batches (site A holds individuals 1-3).
            for (bis, ccs, who) in ((binfos_c, cc_c, r"\(ID: 3\)"), (binfos, cc, r"\(ID: 1, 2, 3\)")),
                    (c, singular) in ((0.005, false), (0.3^2 / (2 * 5.0), true))
                θs = ComponentArray(μ = 0.0, c = c, ωs = 0.4, σ = 0.3)
                cache = NoLimits._init_laplace_eval_cache(length(bis), Float64)
                NoLimits._laplace_objective_only(dm_n, bis, θs, ccs, llc, cache; kw...)
                @test any(bi -> NoLimits._ba_get(cache, bi, bis[bi]) !== nothing, eachindex(bis)) ==
                    (bis === binfos)
                foreach(b -> fill!(b, 0.0), cache.bstar_cache.b_star)
                chk() = NoLimits._warn_singular_modes(cache, dm_n, bis, θs, ccs, llc, "Laplace")
                if singular
                    @test (@test_logs (:warn, who) chk())
                else
                    @test !(@test_logs chk())
                end
                # nearly flat (0.1 of the prior precision left): a message, but no error of the fit
                bis === binfos_c && singular || continue
                θs.c *= 0.9
                fill!(cache.hess_cache.last_valid, false)
                flat() = NoLimits._warn_singular_modes(cache, dm_n, bis, θs, ccs, llc, "Laplace"; flat = true)
                @test !(@test_logs (:warn, r"\(ID: 5, 3\) is nearly flat.*GHQuadrature") flat())
                @test !(@test_logs chk())
            end
            # GHQuadrature spreads its nodes by that curvature. μ = 0 is stationary by symmetry,
            # and the fit stopped there with `converged = true`.
            for (μ, c, singular) in ((1.0, 0.005, false), (0.0, (1 - 5.0e-5) * 0.3^2 / (2 * 5.0), true))
                θs = ComponentArray(μ = μ, c = c, ωs = 0.4, σ = 0.3)
                fit() = fit_model(
                    dm_n, NoLimits.GHQuadrature(level = 3); constants = (; c, ωs = 0.4, σ = 0.3),
                    constants_re = cre, theta_0_untransformed = θs
                )
                r = singular ? (@test_logs (:warn, r"\(ID: 3\).*no `level` is accurate") match_mode = :any fit()) : fit()
                @test NoLimits.get_converged(r) == !singular
                θ1 = 2 .* θs
                @test (NoLimits._ghq_next_start(r, θ1) === θ1) == singular
            end
        end

        @testset "FOCEI gradient at a saddle of log f (#632)" begin
            # Site A with individual 1 at η = 0 (stationary by symmetry, a saddle) and the
            # others at a mode. The exact Hessian is indefinite there and differs from the
            # Fisher information on the other coordinates. Reference: finite differences
            # along the stationary branch, which Newton root-finding follows.
            _, binfos, cc = NoLimits._build_re_batch_infos(dm_n, NamedTuple())
            llc = build_ll_cache(dm_n; force_saveat = true)
            info = binfos[1]
            curv = NoLimits.FisherInformationCurvature(true)
            logf(θ, b) = NoLimits._laplace_logf_batch(dm_n, info, θ, b, cc, llc)
            function branch(θ, b)
                for _ in 1:50
                    Δ = ForwardDiff.hessian(x -> logf(θ, x), b) \ ForwardDiff.gradient(x -> logf(θ, x), b)
                    b = b .- Δ
                    maximum(abs, Δ) < 1.0e-13 && break
                end
                return b
            end
            bs = branch(θn, [0.0, 1.1, -1.1, 0.2])
            @test abs(bs[1]) < 1.0e-12 && all(>(0.5), abs.(bs[2:3]))
            @test !NoLimits.negH_definite_without_jitter(ForwardDiff.hessian(x -> logf(θn, x), bs))
            dense(θ, b) = NoLimits._laplace_grad_batch(dm_n, info, θ, b, cc, llc, nothing, 1; hmode = curv)
            on_branch(x) = (θ = ComponentArray(x, getaxes(θn)); dense(θ, branch(θ, bs)))
            val(x) = (r = on_branch(x); r.logf - 0.5 * r.logdet)
            g_fd = FiniteDifferences.grad(central_fdm(5, 1), val, collect(θn))[1]
            @test collect(dense(θn, bs).grad) ≈ g_fd rtol = 1.0e-6
            st = NoLimits._ba_structure(dm_n, info, cc)
            g_ba = NoLimits._ba_grad_batch(st, dm_n, θn, bs, cc, llc, nothing, 1; hmode = curv).grad
            @test collect(g_ba) ≈ g_fd rtol = 1.0e-6
            # ForwardDiff over the gradient: the saddle gets its db*/dθ partials
            J = ForwardDiff.jacobian(x -> collect(dense(ComponentArray(x, getaxes(θn)), bs).grad), collect(θn))
            J_fd = FiniteDifferences.jacobian(central_fdm(5, 1), x -> collect(on_branch(x).grad), collect(θn))[1]
            @test J ≈ J_fd rtol = 1.0e-5
            # singular or non-finite exact Hessian: no factorization (previous fallback)
            @test NoLimits._laplace_saddle_lu([1.0 0.0; 0.0 -2.0]) !== nothing
            @test NoLimits._laplace_saddle_lu([1.0 0.0; 0.0 0.0]) === nothing
            @test NoLimits._laplace_saddle_lu([1.0 NaN; NaN -2.0]) === nothing
        end
    end

    @testset "EB multistart streams keyed by ID label (#532)" begin
        # stable label hash: FNV-1a (64 bit) of the label's string form
        @test NoLimits._id_label_hash("") == 0xcbf29ce484222325
        @test NoLimits._id_label_hash("a") == 0xaf63dc4c8601ec8c
        @test NoLimits._id_label_hash("foobar") == 0x85944171f73967e8
        @test NoLimits._id_label_hash(:foobar) == NoLimits._id_label_hash("foobar")
        # other string types (CSV reads IDs as InlineStrings) hash as their text
        @test NoLimits._id_label_hash(SubString("xfoobar", 2)) == NoLimits._id_label_hash("foobar")
        dm_sub = _aws_dm(DataFrame(ID = SubString.(["ab", "cd"], 1, 1), t = zeros(2), y = fill(4.0, 2)))
        @test sort(getfield(dm_sub, :payload).id_hashes) == sort(NoLimits._id_label_hash.(["a", "c"]))
        # μ = 0: the multistart picks +2 or -2 by its draws. Renaming "i" to "a" (and reversing
        # the rows) moves every other individual in the sorted ID order; their modes stay.
        labs = ["b", "c", "d", "e", "f", "g", "h", "i"]
        dm1 = _aws_dm(DataFrame(ID = labs, t = zeros(8), y = fill(4.0, 8)))
        dm2 = _aws_dm(
            DataFrame(ID = reverse(vcat(labs[1:7], ["a"])), t = zeros(8), y = fill(4.0, 8))
        )
        θ = ComponentArray(μ = 0.0)
        function modes(d)
            bst = NoLimits.empirical_bayes(d, θ; serialization = SciMLBase.EnsembleSerial())
            _, infos, _ = NoLimits._build_re_batch_infos(d, NamedTuple())
            lab = Dict(v => k for (k, v) in d.id_index)
            return Dict(lab[only(infos[b].inds)] => bst[b] for b in eachindex(infos))
        end
        m1, m2 = modes(dm1), modes(dm2)
        @test all(l -> abs(abs(m1[l][1]) - 2) < 0.1, labs)
        @test all(l -> m1[l] == m2[l], labs[1:7])
    end
end
