using Test
using NoLimits
using MCMCChains
using DataFrames
using Distributions
using ForwardDiff
using ComponentArrays
using Turing
using LinearAlgebra
using Random


@testset "HMM DataModel + loglikelihood" begin
    model = @Model begin
        @fixedEffects begin
            λ12_r = RealNumber(0.1, scale = :log)
            λ21_r = RealNumber(0.1, scale = :log)
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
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
        ID = [1, 1, 1, 2, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        dt = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        y = [0, 1, 1, 1, 0, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())
end

@testset "HMM loglikelihood uses recursive filtering" begin
    Q = [
        -1.2 1.2 0.0;
        0.0 -1.0 1.0;
        0.0 0.0 0.0
    ]
    emissions = (
        Categorical([1.0, 0.0, 0.0]),
        Categorical([0.0, 1.0, 0.0]),
        Categorical([0.0, 0.0, 1.0]),
    )
    init = Categorical([1.0, 0.0, 0.0])

    model = @Model begin
        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            y ~ ContinuousTimeDiscreteStatesHMM(
                [
                    -1.2 1.2 0.0;
                    0.0 -1.0 1.0;
                    0.0 0.0 0.0
                ],
                (
                    Categorical([1.0, 0.0, 0.0]),
                    Categorical([0.0, 1.0, 0.0]),
                    Categorical([0.0, 0.0, 1.0]),
                ),
                Categorical([1.0, 0.0, 0.0]),
                dt
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        dt = [1.0, 1.0, 1.0],
        y = [2, 2, 3]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    dist = ContinuousTimeDiscreteStatesHMM(Q, emissions, init, 1.0)

    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())
    expected = _recursive_hmm_loglikelihood(fill(dist, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)

    # The filter returns a number, never `nothing`: with `Union{Nothing, Float64}` Enzyme's reverse
    # mode gave a gradient of 0, and its own tests are opt-in.
    ind, cache, η = only(NoLimits.get_individuals(dm)), NoLimits.build_ll_cache(dm), ComponentArray()
    cc, obs = NoLimits.get_const_cov(ind), NoLimits.get_obs(NoLimits.get_series(ind))
    ctx = (;
        fixed_effects = θ, random_effects = η, prede = NoLimits.calculate_prede(model, θ, η, cc),
        helpers = cache.helpers, model_funs = cache.model_funs,
    )
    args = (model.formulas.obs, ctx, NamedTuple(), cc, obs, only(cache.vary_cache), 1, Float64)
    @test only(Base.return_types(NoLimits._ll_rows_hmm_adjoint, Base.typesof(args...))) === Float64
end

@testset "HMM missing observations still propagate hidden state in loglikelihood" begin
    Q = [
        -1.2 1.2 0.0;
        0.0 -1.0 1.0;
        0.0 0.0 0.0
    ]
    emissions = (
        Categorical([1.0, 0.0, 0.0]),
        Categorical([0.0, 1.0, 0.0]),
        Categorical([0.0, 0.0, 1.0]),
    )
    init = Categorical([1.0, 0.0, 0.0])

    model = @Model begin
        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            y ~ ContinuousTimeDiscreteStatesHMM(
                [
                    -1.2 1.2 0.0;
                    0.0 -1.0 1.0;
                    0.0 0.0 0.0
                ],
                (
                    Categorical([1.0, 0.0, 0.0]),
                    Categorical([0.0, 1.0, 0.0]),
                    Categorical([0.0, 0.0, 1.0]),
                ),
                Categorical([1.0, 0.0, 0.0]),
                dt
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        dt = [1.0, 1.0, 1.0],
        y = Union{Missing, Int}[2, missing, 3]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    dist = ContinuousTimeDiscreteStatesHMM(Q, emissions, init, 1.0)

    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())
    expected = _recursive_hmm_loglikelihood(fill(dist, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "HMM ForwardDiff" begin
    model = @Model begin
        @fixedEffects begin
            λ12_r = RealNumber(0.1, scale = :log)
            λ21_r = RealNumber(0.1, scale = :log)
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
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
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        dt = [1.0, 1.0, 1.0],
        y = [0, 1, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    g = ForwardDiff.gradient(x -> NoLimits.loglikelihood(dm, x, ComponentArray()), θ0)

    @test length(g) == length(θ0)
end

@testset "CT HMM equilibrium shortcut under nested ForwardDiff and integer Δt" begin
    # max exit rate × Δt = 300 > _CT_HMM_EQUIL_THRESHOLD on a cyclic Q, so the spectral-gap
    # shortcut is taken. A Hessian reaches it with Dual{Dual} entries (as the random-effect
    # Hessian in GHQuadrature / Laplace / get_marginal_likelihood does); stripping only one
    # Dual layer used to hand `eigvals` a Dual matrix (MethodError: eigvals!).
    f(x) = begin
        λ = exp(x[1]); μ = exp(x[2])
        Q = [-λ λ; μ -μ]
        logpdf(
            ContinuousTimeDiscreteStatesHMM(
                Q, (Bernoulli(0.2), Bernoulli(0.7)), Categorical([0.6, 0.4]), 1.0
            ), 1
        )
    end
    # at equilibrium the state law is the stationary π = (μ, λ) / (λ + μ)
    fstat(x) = (λ = exp(x[1]); μ = exp(x[2]); log((0.2μ + 0.7λ) / (λ + μ)))
    x0 = [log(300.0), log(250.0)]
    @test f(x0) ≈ fstat(x0)
    @test ForwardDiff.gradient(f, x0) ≈ ForwardDiff.gradient(fstat, x0)
    H = ForwardDiff.hessian(f, x0)
    @test all(isfinite, H)
    @test H ≈ ForwardDiff.hessian(fstat, x0)

    # an integer Δt must not hit a missing `_ct_hmm_primal` method
    Q = [-300.0 300.0; 250.0 -250.0]
    hmm_int = ContinuousTimeDiscreteStatesHMM(
        Q, (Bernoulli(0.2), Bernoulli(0.7)), Categorical([0.6, 0.4]), 1
    )
    hmm_flt = ContinuousTimeDiscreteStatesHMM(
        Q, (Bernoulli(0.2), Bernoulli(0.7)), Categorical([0.6, 0.4]), 1.0
    )
    @test logpdf(hmm_int, 1) == logpdf(hmm_flt, 1)
end

@testset "CT propagation keeps small state probabilities positive and accurate (#556)" begin
    # State 4 has no inflow and exit rate 12.6: p[4] = p0[4] exp(Q[4, 4] Δt) = 1.06e-20.
    # The truncated Taylor series of `expv` returned -3.6e-22 (DomainError in logpdf, -Inf
    # likelihood, `rand` rejected the vector).
    Q = [
        -0.820023676843623 0.4167478437067184 0.4000194899724264 0.0 0.0032563431644782393;
        0.13498861056317057 -0.8728629192215027 0.7378743086583321 0.0 0.0;
        0.0013897394042963007 0.3881447986138089 -0.39074507332670194 0.0 0.0012105353085966988;
        4.421037846026732 3.7751382659908646 2.0231540653232094 -12.576007734916738 2.356677557575931;
        0.6608510566399842 0.0022498029954610517 0.0 0.0 -0.6631008596354453
    ]
    p0 = [0.07084673999980863, 0.32877717493876435, 0.06965579534173767, 0.2628447528079964, 0.26787553691169286]
    Δt = 3.551098806954299
    pref = exp(transpose(Q) .* Δt) * p0
    pref[4] = p0[4] * exp(Q[4, 4] * Δt)
    em = ntuple(k -> Poisson(1.5 * k), 5)
    mvem = ntuple(k -> (Normal(Float64(k), 1.0), Normal(-Float64(k), 2.0)), 5)
    for mode in (:auto, :expv)
        p = NoLimits._ct_hmm_probabilities_hidden_states(Q, p0, Δt; mode = mode)
        @test all(>(0), p)
        @test maximum(abs.(p ./ pref .- 1)) < 1.0e-12
        @test logpdf(ContinuousTimeDiscreteStatesHMM(Q, em, Categorical(p0), Δt; propagation_mode = mode), 2) ≈
            log(sum(pref .* pdf.(em, 2))) rtol = 1.0e-12
        @test logpdf(MVContinuousTimeDiscreteStatesHMM(Q, mvem, Categorical(p0), Δt; propagation_mode = mode), [0.3, 0.1]) ≈
            log(sum(pref[k] * pdf(mvem[k][1], 0.3) * pdf(mvem[k][2], 0.1) for k in 1:5)) rtol = 1.0e-12
        osm = ContinuousTimeObservedStatesMarkovModel(Q, Categorical(p0), Δt; propagation_mode = mode)
        @test logpdf(osm, 4) ≈ log(p0[4]) + Q[4, 4] * Δt rtol = 1.0e-12
        @test rand(Random.MersenneTwister(1), osm) in 1:5
        # log p[4] = log p0[4] + Q[4, 4] Δt exp(x[1] + x[2])
        lp4(x) = logpdf(
            ContinuousTimeObservedStatesMarkovModel(Q .* exp(x[1]), Categorical(p0), Δt * exp(x[2]); propagation_mode = mode), 4
        )
        c = Q[4, 4] * Δt
        @test ForwardDiff.gradient(lp4, [0.0, 0.0]) ≈ [c, c] rtol = 1.0e-11
        @test ForwardDiff.hessian(lp4, [0.0, 0.0]) ≈ [c c; c c] rtol = 1.0e-11

        # Chain 1 -> 2 -> 3 -> 4 -> 5 from state 1: p[5] ∝ Δt⁴ for short gaps, far below the
        # absolute accuracy of the matrix exponential (-Inf at Δt = 1e-6 before).
        # References: 320-bit Taylor series with scaling and squaring.
        Qc = [-1.0 1 0 0 0; 0 -2.0 2 0 0; 0 0 -3.0 3 0; 0 0 0 -4.0 4; 1.0e-3 0 0 0 -1.0e-3]
        lp5(d) = logpdf(
            ContinuousTimeObservedStatesMarkovModel(Qc, Categorical([1.0, 0, 0, 0, 0]), d; propagation_mode = mode), 5
        )
        for (d, ref) in ((1.0e-4, -36.84156150623873), (1.0e-6, -55.26204423205693), (1.0e-9, -82.89306334978585))
            @test lp5(d) ≈ ref rtol = 1.0e-13
            @test ForwardDiff.derivative(x -> lp5(d * exp(x)), 0.0) ≈ 4 atol = 20 * d
        end
    end
    # Δt = 0 and a generator without transitions keep p0, with the derivative Qᵀ p0
    prop(Qx, d) = NoLimits._ct_hmm_probabilities_hidden_states(Qx, p0, d; mode = :expv)
    @test prop(Q, 0.0) == p0
    @test ForwardDiff.derivative(d -> prop(Q, d), 0.0) ≈ transpose(Q) * p0
    @test prop(0 .* Q, 2.0) ≈ p0 rtol = 1.0e-14
    @test ForwardDiff.derivative(s -> prop(s .* Q, 2.0), 0.0) ≈ 2 .* transpose(Q) * p0
end

@testset "CT HMM propagation stays bounded-time at extreme rates (#371)" begin
    # A fast 1<->2 exchange and a slow return from state 3: the spectral gap is ~ε, so the
    # stationary shortcut does not apply and `expv` would need ~K·Δt/10 Taylor substeps.
    Qf(K, ε) = [-K K 0.0; K -(K + ε) ε; ε 0.0 -ε]
    p0 = [0.2, 0.3, 0.5]
    emis = (Normal(0.0, 1.0), Normal(1.0, 1.0), Normal(3.0, 1.0))
    hmm(Q; Δt = 1.5) = ContinuousTimeDiscreteStatesHMM(Q, emis, Categorical(p0), Δt)
    # Reference: exp(QᵀΔt) p0 for the same Float64 Q in 256-bit arithmetic, scaled to norm
    # 2^-12 first so that the Padé truncation error is negligible.
    function pref(Q; Δt = 1.5)
        A = setprecision(BigFloat, 256) do
            big.(Matrix(transpose(Q))) .* big(Δt)
        end
        return setprecision(BigFloat, 256) do
            k = max(0, ceil(Int, log2(opnorm(Float64.(A), 1)))) + 12
            E = NoLimits._matexp_pade(A ./ big(2)^k)
            for _ in 1:k
                E = E * E
            end
            Float64.(E * big.(p0))
        end
    end
    # forward error allowed by the conditioning: eps × ‖QΔt‖₁ (measured: <= 0.13 of it)
    tol(Q; Δt = 1.5) = max(eps() * opnorm(Q .* Δt, 1), 1.0e-14)

    # normal rates: max exit rate × Δt <= 200 uses uniformization
    for (K, Δt) in ((2.0, 1.5), (60.0, 3.0))
        Q = Qf(K, 0.3)
        @test maximum(abs.(probabilities_hidden_states(hmm(Q; Δt)) .- pref(Q; Δt))) <= tol(Q; Δt)
    end

    # extreme rates: fast, a probability vector, and equal to the dense exponential
    probabilities_hidden_states(hmm(Qf(1.0e3, 1.0e-3)))        # compile
    for K in (1.0e3, 1.0e6, 1.0e10, 1.0e14)
        Q = Qf(K, 1.0e-3)
        t = @elapsed p = probabilities_hidden_states(hmm(Q))
        @test t < 1.0
        @test all(>=(0), p) && sum(p) ≈ 1
        @test maximum(abs.(p .- pref(Q))) <= tol(Q)
        lp_ref = log(sum(pref(Q) .* pdf.(collect(emis), 0.7)))
        @test abs(logpdf(hmm(Q), 0.7) - lp_ref) <= 10 * tol(Q)
    end

    # absorbing state (non-ergodic, no stationary shortcut) at extreme rates
    Qa = [-2.0e9 1.0e9 1.0e9; 5.0e8 -5.0e8 0.0; 0.0 0.0 0.0]
    @test maximum(abs.(probabilities_hidden_states(hmm(Qa)) .- pref(Qa))) <= tol(Qa)
    hmm_expv = ContinuousTimeDiscreteStatesHMM(
        Qa, emis, Categorical(p0), 1.5; propagation_mode = :expv
    )
    @test maximum(abs.(probabilities_hidden_states(hmm_expv) .- pref(Qa))) <= tol(Qa)

    # The stationary shortcut needs an irreducible Q and a gap measured relative to Q:
    # two absorbing states reached from a cyclic part (absorption probabilities 0.16, 0.84),
    # an ergodic Q with a slow mode of 1.5e-9, and a Q whose modes are all slow.
    Q2a = [-0.35 0.3 0.05 0.0; 0.2 -0.35 0.0 0.15; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]
    emis4 = ntuple(k -> Normal(Float64(k), 1.0), 4)
    Qs = [-(50 + 1.0e-9) 50 1.0e-9; 50 -50 0.0; 1.0e-9 0.0 -1.0e-9]
    Qslow = [-3.0e-9 3.0e-9; 1.0e-9 -1.0e-9]
    for mode in (:auto, :expv)
        p2a = probabilities_hidden_states(
            ContinuousTimeDiscreteStatesHMM(
                Q2a, emis4, Categorical([0.0, 1.0, 0.0, 0.0]), 2000.0; propagation_mode = mode
            )
        )
        @test maximum(abs.(p2a .- [0.0, 0.0, 0.16, 0.84])) < 1.0e-12
        ps = probabilities_hidden_states(
            ContinuousTimeDiscreteStatesHMM(
                Qs, emis, Categorical([0.0, 0.0, 1.0]), 5.0; propagation_mode = mode
            )
        )
        @test maximum(abs.(ps .- exp(transpose(Qs) * 5.0) * [0.0, 0.0, 1.0])) < 1.0e-12
        pslow = probabilities_hidden_states(
            ContinuousTimeDiscreteStatesHMM(
                Qslow, emis[1:2], Categorical([1.0, 0.0]), 5.0e11; propagation_mode = mode
            )
        )
        @test pslow ≈ [0.25, 0.75] atol = 1.0e-12
    end

    # ForwardDiff through the scaling-and-squaring path matches ForwardDiff through
    # uniformization (max exit rate × Δt = 450 > 200, cheap enough for the series as reference)
    f(x) = logpdf(hmm(Qf(exp(x[1]), exp(x[2]))), 0.7)
    f_unif(x) = log(
        sum(NoLimits._ct_hmm_uniformization(Qf(exp(x[1]), exp(x[2])), p0, 1.5) .* pdf.(collect(emis), 0.7))
    )
    x0 = [log(300.0), log(0.2)]
    @test f(x0) ≈ f_unif(x0) rtol = 1.0e-12
    @test ForwardDiff.gradient(f, x0) ≈ ForwardDiff.gradient(f_unif, x0) rtol = 1.0e-8 atol = 1.0e-12
    @test ForwardDiff.hessian(f, x0) ≈ ForwardDiff.hessian(f_unif, x0) rtol = 1.0e-6 atol = 1.0e-10
    x1 = [log(1.0e6), log(1.0e-3)]
    @test all(isfinite, ForwardDiff.gradient(f, x1))
    @test all(isfinite, ForwardDiff.hessian(f, x1))

    # non-finite rates are a numeric error (the estimators score the point as -Inf)
    err = try
        probabilities_hidden_states(hmm(Qf(Inf, 1.0)))
        nothing
    catch e
        e
    end
    @test err isa DomainError
    @test NoLimits._is_numeric_error(err)
    @test_throws DomainError probabilities_hidden_states(hmm([-1.0 NaN 1.0; 1.0 -1.0 0.0; 0.0 1.0 -1.0]))
    # finite max exit rate × Δt but ‖QᵀΔt‖₁ = Inf
    r = 1.0e300
    Qo = [-2r r r; 0.0 0.0 0.0; 0.0 0.0 0.0]
    @test logpdf(
        ContinuousTimeDiscreteStatesHMM(Qo, emis, Categorical(p0), 6.0e7; propagation_mode = :expv), 0.5
    ) ≈ log(0.4 * pdf(emis[2], 0.5) + 0.6 * pdf(emis[3], 0.5))
    # a stationary probability of 3.1e-17, where a linear solve returned -2.3e-18
    πs = NoLimits._ct_hmm_stationary([-0.8008 0.0008 0.8; 5.0e-9 -8.000000005 8.0; 0.0 4.0e-8 -4.0e-8])
    @test πs[1:2] ./ πs[3] ≈ [5.0e-9 * (4.0e-8 / (8.0 + 5.0e-9 * 0.8 / 0.8008)) / 0.8008, 4.0e-8 / (8.0 + 5.0e-9 * 0.8 / 0.8008)] rtol = 1.0e-12

    # the plain-loop solve used by the Padé step and the stationary shortcut
    A = [4.0 1.0 -2.0; 0.5 -3.0 1.0; 2.0 1.0 0.1]
    B = [1.0 2.0; -1.0 0.5; 0.3 3.0]
    @test NoLimits._gepp_solve(A, B) ≈ A \ B rtol = 1.0e-13
    @test NoLimits._gepp_solve(A, B[:, 1]) ≈ A \ B[:, 1] rtol = 1.0e-13
    @test NoLimits._gepp_solve_or_nothing([1.0 2.0; 2.0 4.0], [1.0, 1.0]) === nothing
    @test_throws LinearAlgebra.SingularException NoLimits._gepp_solve([1.0 2.0; 2.0 4.0], [1.0, 1.0])

    # a DataModel likelihood at extreme rates evaluates quickly and stays finite
    model = @Model begin
        @fixedEffects begin
            logK = RealNumber(0.0)
            logε = RealNumber(-3.0)
        end
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @formulas begin
            K = exp(logK)
            ε = exp(logε)
            Q = [-K K 0.0; K -(K + ε) ε; ε 0.0 -ε]
            y ~ ContinuousTimeDiscreteStatesHMM(
                Q, (Normal(0.0, 1.0), Normal(1.0, 1.0), Normal(3.0, 1.0)),
                Categorical([0.2, 0.3, 0.5]), dt
            )
        end
    end
    df = DataFrame(
        ID = repeat([1, 2], inner = 4), t = repeat([0.0, 1.0, 2.0, 4.0], 2),
        dt = repeat([1.0, 1.0, 1.0, 2.0], 2), y = [0.1, 0.4, 2.9, 3.2, 1.1, 0.8, 0.2, 2.5]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    NoLimits.loglikelihood(dm, θ, ComponentArray())
    θx = copy(θ)
    θx.logK = log(1.0e12)
    NoLimits.loglikelihood(dm, θx, ComponentArray())
    t = @elapsed ll = NoLimits.loglikelihood(dm, θx, ComponentArray())
    @test isfinite(ll)
    @test t < 5.0
end

@testset "HMM ForwardDiff remains finite for tiny hidden-state masses" begin
    emissions = (
        Categorical([0.99999998, 1.0e-8, 1.0e-8]),
        Categorical([1.0e-8, 0.99999998, 1.0e-8]),
        Categorical([1.0e-8, 1.0e-8, 0.99999998]),
    )
    ys = vcat(fill(2, 5), fill(3, 80))
    dts = vcat([0.0], fill(0.12, length(ys) - 1))

    function seq_ll(x)
        q12 = exp(-1.4 + x)
        q13 = exp(-2.0 + x)
        q23 = exp(-0.5 + x)
        Q = [
            -(q12 + q13) q12 q13;
            0.0 -q23 q23;
            0.0 0.0 0.0
        ]

        prior = nothing
        ll = zero(x)
        for i in eachindex(ys)
            dist = ContinuousTimeDiscreteStatesHMM(
                Q, emissions, Categorical([0.6, 0.3, 0.1]), dts[i]
            )
            dist_use = prior === nothing ? dist :
                NoLimits._hmm_with_initial_probs(dist, prior)
            ll += logpdf(dist_use, ys[i])
            prior = posterior_hidden_states(dist_use, ys[i])
        end
        return ll
    end

    ll0 = seq_ll(0.0)
    g = ForwardDiff.derivative(seq_ll, 0.0)
end

@testset "HMM MLE/MAP/MCMC/VI optimization" begin
    model = @Model begin
        @fixedEffects begin
            λ12_r = RealNumber(0.1, scale = :log, prior = LogNormal(0.01, 1.0))
            λ21_r = RealNumber(0.1, scale = :log, prior = LogNormal(0.01, 1.0))
            p1_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
            p2_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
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
        ID = [1, 1, 1, 2, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        dt = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        y = [0, 1, 1, 1, 0, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res_mle = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    res_map = fit_model(dm, NoLimits.MAP(; optim_kwargs = (maxiters = 2,)))
    res_mcmc = fit_model(
        dm, NoLimits.MCMC(sampler = MH(), turing_kwargs = (; n_samples = 2, n_adapt = 1))
    )

    @test res_mle isa FitResult
    @test res_map isa FitResult
    @test res_mcmc isa FitResult
    @test NoLimits.get_chain(res_mcmc) isa MCMCChains.Chains

    res_vi = fit_model(dm, NoLimits.VI(; turing_kwargs = (max_iter = 10, progress = false)))
    @test res_vi isa FitResult
end

@testset "CT HMM adjoint filter: shared and per-row emissions, cache on/off" begin
    m_shared = @Model begin
        @fixedEffects begin
            Q = ContinuousTransitionMatrix([-0.5 0.3 0.2; 0.2 -0.4 0.2; 0.1 0.3 -0.4])
            μ = RealVector([-1.0, 0.5, 2.5])
            σ = RealNumber(0.6, scale = :log)
        end
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @formulas begin
            Qm = collect(Q)
            em = [Normal(μ[1], σ), Normal(μ[2], σ), Normal(μ[3], σ)]
            y ~ ContinuousTimeDiscreteStatesHMM(Qm, em, Categorical([0.5, 0.3, 0.2]), dt)
        end
    end
    m_row = @Model begin
        @fixedEffects begin
            Q = ContinuousTransitionMatrix([-0.5 0.3 0.2; 0.2 -0.4 0.2; 0.1 0.3 -0.4])
            μ = RealVector([-1.0, 0.5, 2.5])
            σ = RealNumber(0.6, scale = :log)
            ω = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            Qm = collect(Q)
            # dt-dependent scale: emissions differ per row (no shared-emission shortcut)
            em = [Normal(μ[1] + η, σ * dt), Normal(μ[2] + η, σ * dt), Normal(μ[3] + η, σ * dt)]
            y ~ ContinuousTimeDiscreteStatesHMM(Qm, em, Categorical([0.5, 0.3, 0.2]), dt)
        end
    end
    rng = MersenneTwister(3)
    n = 12
    df = DataFrame(
        ID = repeat(1:3, inner = n),
        t = repeat(cumsum(fill(0.7, n)), 3),
        dt = repeat([0.5, 0.5, 1.0, 1.0, 2.0, 0.5, 0.5, 1.0, 1.0, 2.0, 0.5, 0.5], 3),
        y = Union{Missing, Float64}[randn(rng) * 1.5 for _ in 1:(3n)],
    )
    df.y[5] = missing
    for (m, η) in ((m_shared, ComponentArray()), (m_row, [ComponentArray(η = e) for e in (0.2, -0.1, 0.3)]))
        dm = DataModel(m, df; primary_id = :ID, time_col = :t)
        θ = get_θ0_untransformed(dm.model.fixed.fixed)
        f = x -> NoLimits.loglikelihood(dm, x, η)
        res = try
            map(((true, true), (true, false), (false, false))) do (adj, cache)
                NoLimits._HMM_DT_ADJOINT[] = adj
                NoLimits._HMM_ADJ_CACHE_ON[] = cache
                (f(θ), ForwardDiff.gradient(f, θ), ForwardDiff.gradient(f, θ))
            end
        finally
            NoLimits._HMM_DT_ADJOINT[] = true
            NoLimits._HMM_ADJ_CACHE_ON[] = true
        end
        @test all(isfinite, res[3][2])
        for r in res[1:2]
            @test r[1] ≈ res[3][1] rtol = 1.0e-12
            @test r[2] ≈ res[3][2] rtol = 1.0e-10
            @test r[3] == r[2]
        end
    end
end

@testset "CT-HMM filter: mode and uniformization start decided once per generator" begin
    chain = [-1.0 1.0 0.0 0.0; 0.0 -1.0 1.0 0.0; 0.0 0.0 -1.0 1.0; 0.0 0.0 0.0 0.0]
    @test NoLimits._ct_hmm_resolve_mode(chain, :auto) == (:auto, 3)
    dense = [-1.0 0.4 0.6; 0.2 -0.5 0.3; 0.7 0.1 -0.8]
    @test NoLimits._ct_hmm_resolve_mode(dense, :auto) == (:expv, 1)
    @test NoLimits._ct_hmm_resolve_mode(dense, :pathsum) == (:pathsum, 1)
    # starting the stopping rule at the reach depth keeps tiny entries accurate (#556)
    p0 = [1.0, 0.0, 0.0]
    for Δt in (1.0e-6, 0.3, 4.0)
        a = NoLimits._ct_hmm_uniformization(dense, p0, Δt)
        b = NoLimits._ct_hmm_uniformization(dense, p0, Δt; kmin = 1)
        @test all(>(0), b)
        @test b ≈ a rtol = 1.0e-12
    end
    # sparse cycle (bidirectional ring, reach depth 4): tiny entries and derivatives
    ring(r) = (
        Q = zeros(eltype(r), 8, 8); for i in 1:8
            Q[i, mod1(i + 1, 8)] = r[1]; Q[i, mod1(i - 1, 8)] = r[2]; Q[i, i] = -(r[1] + r[2])
        end; Q
    )
    r0 = [0.7, 0.3]
    md, kd = NoLimits._ct_hmm_resolve_mode(ring(r0), :auto)
    @test (md, kd) == (:expv, 4)
    e1 = [1.0; zeros(7)]
    for Δt in (1.0e-3, 1.0)
        a = NoLimits._ct_hmm_uniformization(ring(r0), e1, Δt)
        b = NoLimits._ct_hmm_uniformization(ring(r0), e1, Δt; kmin = kd)
        @test all(>(0), b)
        @test b ≈ a rtol = 1.0e-12
        w = collect(1.0:8.0)
        fa(r) = log(sum(NoLimits._ct_hmm_uniformization(ring(r), e1, Δt) .* w))
        fb(r) = log(sum(NoLimits._ct_hmm_uniformization(ring(r), e1, Δt; kmin = kd) .* w))
        @test ForwardDiff.gradient(fb, r0) ≈ ForwardDiff.gradient(fa, r0) rtol = 1.0e-10
        @test ForwardDiff.hessian(fb, r0) ≈ ForwardDiff.hessian(fa, r0) rtol = 1.0e-8
    end
    # propagator for repeated Δt: rows of exp(QΔt) equal the vector uniformization entrywise
    for Δt in (1.0e-3, 1.0)
        E = NoLimits._ct_hmm_exp(ring(r0) .* Δt, kd)
        for i in 1:8
            ei = zeros(8)
            ei[i] = 1.0
            @test E[i, :] ≈ NoLimits._ct_hmm_uniformization(ring(r0), ei, Δt) rtol = 1.0e-12
        end
    end
    Ev = [sin(k + t) for k in 1:8, t in 1:40]
    obs = trues(40)
    obs[7] = false
    v0 = fill(1 / 8, 8)
    ll_cached = NoLimits._hmm_ct_forward_ll(v0, ring(r0), fill(0.5, 40), :auto, Ev, obs)
    ll_steps = NoLimits._hmm_ct_forward_ll(v0, ring(r0), [0.5 + 1.0e-14 * t for t in 1:40], :auto, Ev, obs)
    @test !isempty(NoLimits._ct_hmm_step_propagators(ring(r0), fill(0.5, 40), :expv, kd))
    @test ll_cached ≈ ll_steps rtol = 1.0e-11
end

@testset "Continuous-time HMM: rate gradient when a row contradicts an absorbing state" begin
    # row 4 looks like the absorbing state 2, the later rows like state 1: the adjoint of the
    # impossible step 2 → 1 is about 1e30 and must not disturb the other entries
    ys = [0.0, 0.0, 0.0, 12.0, 0.0, 0.0]
    n, Δ = length(ys), fill(1.0, length(ys))
    Ev = [logpdf(Normal(m, 1.0), y) for m in (0.0, 12.0), y in ys]
    Q(a) = [-a a; zero(a) zero(a)]
    E(a) = [exp(-a) -expm1(-a); zero(a) one(a)]
    ref(a) = log(sum(foldl((w, t) -> (E(a)' * w) .* exp.(big.(Ev[:, t])), 1:n; init = big.([1.0, 0.0]))))
    # with the absorbing state last and first: no state may leave it through rounding errors
    for a in (0.1, 0.5), o in ([1, 2], [2, 1])
        ll, _, G, _ = NoLimits._hmm_ct_filter_values([[1.0, 0.0][o]; vec(Q(a)[o, o]); Δ; vec(Ev[o, :])], n, 2, :auto, trues(n), Float64)
        @test ll ≈ Float64(ref(big(a))) rtol = 1.0e-12
        @test G[o, o][1, 2] - G[o, o][1, 1] ≈ Float64(ForwardDiff.derivative(ref, big(a))) rtol = 1.0e-10
    end
end
