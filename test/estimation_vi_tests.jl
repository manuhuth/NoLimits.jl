using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using Random

@testset "VI basic (no RE)" begin
    res = fx_vi()                         # shared no-RE VI fit

    @test res isa FitResult
    @test res.result isa NoLimits.VIResult
    @test NoLimits.get_converged(res) isa Bool
    @test length(NoLimits.get_vi_trace(res)) > 0
    @test NoLimits.get_vi_state(res) isa NamedTuple
    @test rand(Random.Xoshiro(2), NoLimits.get_variational_posterior(res)) isa
        AbstractVector

    draws = NoLimits.sample_posterior(res; n_draws = 7, rng = Random.Xoshiro(3))
    @test size(draws, 1) == 7
    @test size(draws, 2) >= 2

    draws_named = NoLimits.sample_posterior(
        res; n_draws = 3, rng = Random.Xoshiro(4), return_names = true
    )
    @test haskey(draws_named, :draws)
    @test haskey(draws_named, :names)
    @test size(draws_named.draws, 1) == 3
    @test length(draws_named.names) == size(draws_named.draws, 2)

    @test_throws ErrorException NoLimits.get_chain(res)

    # theta_0_untransformed centres the variational start, so Multistart starts differ (F01).
    dm = fx_nore_prior_dm()
    th = NoLimits.get_params(dm; scale = :untransformed)
    th.a = 50.0
    meth = NoLimits.VI(; turing_kwargs = (max_iter = 5, progress = false))
    r50 = fit_model(dm, meth; theta_0_untransformed = th, rng = Random.Xoshiro(1))
    r0 = fit_model(dm, meth; rng = Random.Xoshiro(1))
    a50 = NoLimits.get_params(r50; scale = :untransformed).a
    a0 = NoLimits.get_params(r0; scale = :untransformed).a
    @test a50 > a0 + 10
end

@testset "VI names array blocks of internal length 1 with an index (#560)" begin
    model = @Model begin
        @fixedEffects begin
            w = RealVector([0.0]; prior = [Normal(0.0, 2.0)])
            Ω = RealLiePSDMatrix(
                [1.0 0.0; 0.0 2.0]; blocks = [1, 2], fix_eigenvalues = [1], calculate_se = true,
                prior = InverseWishart(5.0, 2.0 .* [1.0 0.0; 0.0 2.0])
            )
            V = RealPSDMatrix(reshape([0.3], 1, 1); prior = InverseWishart(4.0, reshape([0.5], 1, 1)))
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(w[1] * t + 0.01 * Ω[2, 2], sqrt(V[1, 1]))
        end
    end
    df = DataFrame(ID = repeat(1:6, inner = 4), t = repeat(collect(1.0:4.0), 6))
    df.y = 0.7 .* df.t .+ 0.4 .* randn(Random.Xoshiro(17), nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.VI(; turing_kwargs = (max_iter = 200, progress = false)); rng = Random.Xoshiro(1))
    @test string.(NoLimits.get_result(res).coord_names) == ["w[1]", "Ω[1]", "V[1,1]"]
    θ = NoLimits.get_params(res; scale = :untransformed)
    @test θ.w isa AbstractVector && length(θ.w) == 1
    @test θ.Ω isa AbstractMatrix && size(θ.Ω) == (2, 2) && θ.Ω[1, 2] == 0
    @test θ.V isa AbstractMatrix && size(θ.V) == (1, 1)
    uq = compute_uq(res; method = :chain, mcmc_draws = 50, rng = Random.Xoshiro(2))
    @test all(isfinite, NoLimits.get_uq_estimates(uq; as_component = false))
end

@testset "VI convergence flag and turing_kwargs typos (#495)" begin
    _TuringExt = Base.get_extension(NoLimits, :NoLimitsTuringExt)
    rng = Random.Xoshiro(1)
    # A noisy but stationary ELBO trace that runs to max_iter counts as converged.
    flat = [(elbo = -30.0 + 0.5 * randn(rng),) for _ in 1:200]
    @test _TuringExt._vi_converged(flat, 200)
    rising = [(elbo = -30.0 + 0.1 * i,) for i in 1:200]
    @test !_TuringExt._vi_converged(rising, 200)
    @test _TuringExt._vi_converged(rising[1:50], 200)   # stopped early
    # A run of fewer than 10 windows is still transient, however flat its end looks.
    @test !_TuringExt._vi_converged(flat[1:20], 20)
    @test !_TuringExt._vi_converged(flat[1:150], 150)
    # convergence_rtol defaults to 0: a shift of 0.5 nats at |ELBO| = 1e4 is not stationary (#563).
    shifted = [(elbo = -1.0e4 + (i > 190 ? 0.5 : 0.0) + 0.01 * randn(rng),) for i in 1:200]
    @test !_TuringExt._vi_converged(shifted, 200)
    @test _TuringExt._vi_converged(shifted, 200; rtol = 1.0e-3)

    # The location and scale of q get the half-window test in units of the q sds (#563).
    @test !_TuringExt._vi_converged(flat, 200; q_pass = false)
    @test _TuringExt._vi_converged(rising[1:50], 200; q_pass = false)   # stopped early
    snap = _TuringExt._vi_q_snapshot(Base.pairs((q = MvNormal([1.0, 2.0], [4.0 0.0; 0.0 9.0]),)))
    @test snap == [1.0, 2.0, 2.0, 3.0]
    @test _TuringExt._vi_q_snapshot(Base.pairs((q = :no_mean_or_var,))) === nothing
    still = [[1.0 + 0.01 * randn(rng), 2.0, 0.5 + 0.001 * randn(rng), 1.0] for _ in 1:20]
    pass, drift = _TuringExt._vi_q_stationary(still, 0.05)
    @test pass && drift < 0.05
    shrinking = [[1.0, 2.0, 2.0 - 0.02 * i, 1.0] for i in 1:20]   # sd still shrinking
    pass, drift = _TuringExt._vi_q_stationary(shrinking, 0.05)
    @test !pass && drift > 0.05
    @test first(_TuringExt._vi_q_stationary(shrinking, Inf))
    @test first(_TuringExt._vi_q_stationary(Vector{Float64}[], 0.05))   # family without mean/var

    # A user callback still runs; the fit records the q drift.
    calls = Ref(0)
    cb = (; kw...) -> (calls[] += 1; (seen = true,))
    r = fit_model(
        fx_nore_prior_dm(),
        NoLimits.VI(; turing_kwargs = (max_iter = 40, progress = false, callback = cb));
        rng = Random.Xoshiro(3)
    )
    @test calls[] == 40
    @test all(e -> e.seen, NoLimits.get_vi_trace(NoLimits.get_result(r)))
    notes = NoLimits.get_diagnostics(r).notes
    @test notes.convergence_qtol == 0.05 && isfinite(notes.q_drift)
    @test_throws ErrorException fit_model(
        fx_nore_prior_dm(), NoLimits.VI(; turing_kwargs = (max_iter = 5, convergence_qtol = 0.0))
    )

    @test_logs (:warn, r"did you mean max_iter") NoLimits.VI(turing_kwargs = (max_iters = 50,))
    @test_logs NoLimits.VI(turing_kwargs = (max_iter = 50, convergence_rtol = 1.0e-3, convergence_qtol = 0.1))

    # q_init is a family function; a distribution is named as the cause, not ForwardDiff.
    q0 = NoLimits.get_variational_posterior(fx_vi())
    err = try
        fit_model(fx_nore_prior_dm(), NoLimits.VI(; turing_kwargs = (max_iter = 5, q_init = q0)))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("q_init", err.msg)
    @test !occursin("ForwardDiff", err.msg)
end

@testset "VI requires priors" begin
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
    @test_throws ErrorException fit_model(dm, NoLimits.VI())
end

@testset "VI fixed-effects-only rejects all constants" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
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
    err = try
        fit_model(
            dm, NoLimits.VI(; turing_kwargs = (max_iter = 5, progress = false));
            constants = (a = 0.2, σ = 0.5)
        )
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("at least one sampled parameter", sprint(showerror, err))
end

@testset "VI rejects penalty terms" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2, prior = Normal(0.0, 1.0))
            σ = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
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
    @test_throws ErrorException fit_model(dm, NoLimits.VI(); penalty = (a = 1.0,))
end

@testset "VI rejects models with random effects" begin
    model = @Model begin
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

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    err = try
        fit_model(
            dm, NoLimits.VI(; turing_kwargs = (max_iter = 5, progress = false));
            rng = Random.Xoshiro(10)
        )
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("not supported for models with random effects", sprint(showerror, err))
end
