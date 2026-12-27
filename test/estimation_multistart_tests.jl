using Test
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra
using ComponentArrays
using ForwardDiff
using Random
using Turing
using MCMCChains
using SciMLBase
import Optimisers

const LD = NoLimits

@testset "Multistart basic (MLE)" begin
    ms = NoLimits.Multistart(
        dists = (; a = Normal(1.0, 0.2)), n_draws_requested = 4, n_draws_used = 3
    )
    res = fit_model(ms, fx_nore_dm(), NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult
    @test length(NoLimits.get_multistart_results(res)) == 3
    @test NoLimits.get_multistart_best_index(res) in 1:3
    @test NoLimits.get_params(res; scale = :untransformed) isa ComponentArray
end

# An explicit start used to be dropped with a warning, so a deterministic candidate
# could not be compared against the sampled ones (#226).
@testset "Multistart keeps an explicit start as candidate 1" begin
    dm = fx_nore_dm()
    θ0 = copy(get_θ0_untransformed(dm.model.fixed.fixed))
    θ0.a = 0.4321
    ms = NoLimits.Multistart(
        dists = (; a = Normal(1.0, 0.2)), n_draws_requested = 3, n_draws_used = 2
    )
    res = fit_model(
        ms, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,));
        theta_0_untransformed = θ0
    )
    starts = NoLimits.get_multistart_starts(res)
    @test length(starts) == 3
    @test starts[1].a == 0.4321

    # NamedTuple starts, partial and full, are merged onto the model defaults (#399).
    for nt in ((; a = 0.4321), (; a = 0.4321, b = 0.1, σ = 0.3))
        res_nt = fit_model(
            ms, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,));
            theta_0_untransformed = nt
        )
        @test res_nt isa NoLimits.MultistartFitResult
        s1 = NoLimits.get_multistart_starts(res_nt)[1]
        @test s1 isa ComponentArray
        @test s1 == θ0
    end
end

@testset "Multistart LHS + fixed params" begin
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4,
        n_draws_used = 3, sampling = :lhs
    )
    res = fit_model(ms, fx_nore_dm(), NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    starts = NoLimits.get_multistart_starts(res)
    @test length(starts) == 3
    @test all(s -> s.σ == starts[1].σ, starts) # σ not sampled, stays fixed

    # constants are applied before screening and are not sampled (#426)
    ms_c = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0), b = Normal(0.0, 1.0)), n_draws_requested = 6,
        n_draws_used = 2, progress = false
    )
    res_c = @test_logs (:info, "Multistart") match_mode = :any fit_model(
        ms_c, fx_nore_dm(), NoLimits.MLE(; optim_kwargs = (maxiters = 2,));
        constants = (; a = 0.7)
    )
    @test all(s -> s.a == 0.7, NoLimits.get_multistart_starts(res_c))
    @test collect(keys(NoLimits._collect_param_dists(fx_nore_dm(), ms_c; constants = (; a = 0.7)))) == [:b]
    # a dists key that names no fixed effect is an error (#426)
    @test_throws r"not a fixed-effect name" fit_model(
        NoLimits.Multistart(dists = (; aa = Normal()), n_draws_requested = 2, n_draws_used = 2),
        fx_nore_dm(), NoLimits.MLE(; optim_kwargs = (maxiters = 2,))
    )
end

@testset "Multistart supplied dists are truncated to bounds" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2; lower = -1.0, upper = 1.0, scale = :identity)
        end

        @formulas begin
            y ~ Normal(a, 1.0)
        end
    end
    df = DataFrame(ID = [:A, :A], t = [0.0, 1.0], y = [0.1, 0.2])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.8, 1.0)), n_draws_requested = 6, n_draws_used = 6
    )
    starts = @test_logs (:warn, r"supplied sampling distribution for a") match_mode = :any NoLimits._multistart_initials(
        dm, ms
    )
    @test all(s -> -1.0 <= s.a <= 1.0, starts)
end

# NaN compares false against both bounds, so a NaN draw used to pass the bounds gate,
# and a mis-sized distribution array failed deep inside sampling (#229).
@testset "Multistart start validation catches NaN and shape errors" begin
    @test_throws ErrorException NoLimits._check_bounds(:b, [1.0, NaN], [-Inf, -Inf], [Inf, Inf])
    @test_throws ErrorException NoLimits._check_bounds(:a, Inf, -Inf, Inf)
    @test NoLimits._check_bounds(:b, [1.0, 2.0], [-Inf, -Inf], [Inf, Inf]) == true
    @test_throws ErrorException NoLimits._sample_param(
        :b, [1.0, 2.0], [Normal(), Normal(), Normal()], 2, :lhs, MersenneTwister(1)
    )

    p = ProbabilityVector([0.5, 0.5])
    @test_throws r"ProbabilityVector for parameter p must sum to 1" NoLimits._multistart_sample_value(
        :p, [0.6, 0.6], p.value, p, zeros(2), ones(2)
    )
    @test_throws r"open simplex" NoLimits._multistart_sample_value(
        :p, [0.0, 1.0], p.value, p, zeros(2), ones(2)
    )
    P = DiscreteTransitionMatrix([0.8 0.2; 0.4 0.6])
    for sampling in (:random, :lhs)
        draws = NoLimits._sample_param(
            :P, P.value, Dirac.(P.value), 2, sampling, MersenneTwister(1)
        )
        @test all(==(P.value), draws)
        @test NoLimits._multistart_sample_value(:P, first(draws), P.value, P, zeros(2, 2), ones(2, 2)) == P.value
    end
    @test_throws r"Each row of DiscreteTransitionMatrix for parameter P must sum to 1" NoLimits._multistart_sample_value(
        :P, fill(0.6, 2, 2), P.value, P, zeros(2, 2), ones(2, 2)
    )
    Q = ContinuousTransitionMatrix([-0.8 0.8; 0.4 -0.4])
    @test_throws r"Q must have transition rates that sum to zero in row 1" NoLimits._multistart_sample_value(
        :Q, [-0.5 0.8; 0.4 -0.4], Q.value, Q, [-Inf 0.0; 0.0 -Inf], fill(Inf, 2, 2)
    )
    D = RealDiagonalMatrix([1.0, 2.0])
    @test_throws r"Multistart start for D has size" NoLimits._multistart_sample_value(
        :D, [1.0 0.1; 0.1 2.0], D.value, D, fill(-Inf, 2), fill(Inf, 2)
    )
    @test_throws r"Invalid diagonal values for parameter D" NoLimits._multistart_sample_value(
        :D, [1.0, -2.0], D.value, D, fill(-Inf, 2), fill(Inf, 2)
    )
end

@testset "Multistart bounds violation" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2; lower = -1.0, upper = 1.0, scale = :identity)
            σ = RealNumber(1.0, scale = :log)
        end

        @formulas begin
            y ~ Normal(a, σ)
        end
    end
    df = DataFrame(
        ID = [:A, :A],
        t = [0.0, 1.0],
        y = [0.1, 0.2]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ms = NoLimits.Multistart(
        dists = (; a = Normal(10.0, 0.1)), n_draws_requested = 2, n_draws_used = 2
    )
    @test_throws ErrorException fit_model(
        ms, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,))
    )

    # an explicit start is checked as in a single fit: not with `ignore_model_bounds`, not
    # where a constant replaces it, and up to the rounding of an estimate at a bound
    ms1 = NoLimits.Multistart(n_draws_used = 1, progress = false)
    first_start(a; ignore = false, kwargs...) = first(
        NoLimits.get_multistart_starts(
            fit_model(
                ms1, dm, NoLimits.MLE(; ignore_model_bounds = ignore, optim_kwargs = (maxiters = 2,));
                theta_0_untransformed = (; a = a), kwargs...
            )
        )
    ).a
    @test first_start(1.5; ignore = true) == 1.5
    @test first_start(2.0; constants = (; a = 2.0)) == 2.0
    @test first_start(1.0 + 1.0e-9) == 1.0 + 1.0e-9
    @test_throws r"Value a in theta_0_untransformed is 1.1, outside" first_start(1.1)
    @test_throws r"Value a in theta_0_untransformed is NaN" first_start(NaN; ignore = true)
end

@testset "Multistart default sampling respects bounds" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            β = RealVector(
                [0.5, 0.5]; scale = [:identity, :log],
                lower = [-Inf, 1.0e-12], prior = MvNormal(zeros(2), I)
            )
            σ = RealNumber(0.5; scale = :log, prior = Normal(0.0, 1.0))
        end

        @formulas begin
            y ~ Normal(β[1] + β[2] * t, σ)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ms = NoLimits.Multistart(n_draws_requested = 8, n_draws_used = 8, progress = false)
    starts = @test_logs (:warn, r"prior-derived sampling distribution for β") match_mode = :any NoLimits._multistart_initials(
        dm, ms
    )
    @test length(starts) == 8
    @test all(s -> s.β[2] > 0 && s.σ > 0, starts)
    res = fit_model(ms, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test length(NoLimits.get_multistart_results(res)) +
        length(NoLimits.get_multistart_failed_results(res)) == 8
end

@testset "Multistart MAP" begin
    ms = NoLimits.Multistart(n_draws_requested = 4, n_draws_used = 3)
    res = fit_model(ms, fx_nore_prior_dm(), NoLimits.MAP(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult
end

@testset "Multistart Laplace" begin
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 3
    )
    res = fit_model(ms, fx_re_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test !isempty(NoLimits.get_random_effects(res))
end

@testset "Multistart MCMC" begin
    ms = NoLimits.Multistart(n_draws_requested = 3, n_draws_used = 2)
    res = fit_model(
        ms,
        fx_nore_prior_dm(),
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test NoLimits.get_chain(res) isa MCMCChains.Chains
end

@testset "Multistart MCEM / SAEM" begin
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 3, n_draws_used = 2
    )
    res_mcem = fit_model(
        ms,
        fx_re_dm(),
        NoLimits.MCEM(;
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2
        )
    )
    @test !isempty(NoLimits.get_random_effects(res_mcem))
    saem_m = NoLimits.SAEM(;
        louis_draws = 50,
        sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
        q_store_max = 2,
        maxiters = 2
    )
    res_saem = fit_model(ms, fx_re_dm(), saem_m)
    @test !isempty(NoLimits.get_random_effects(res_saem))
    res_vem = fit_model(ms, fx_re_dm(), NoLimits.VEM(; n_is = 0, optim_kwargs = (; maxiters = 2)))
    # SAEM/MCEM runs are ranked by the marginal log-likelihood at the estimate, not by Q (#531), and
    # VEM runs not by the ELBO
    for r in (res_mcem, res_saem, res_vem)
        runs = NoLimits.get_multistart_results(r)
        lls = [first(NoLimits._multistart_laplace_ll(fx_re_dm(), run)) for run in runs]
        @test all(isfinite, lls)
        @test maximum(abs, r.scores_ok .+ lls) < 1      # sampled; the Laplace value is exact here
        r === res_vem || @test r.scores_ok != -lls      # both VEM runs end at the same estimate: nothing is sampled
        @test r.scores_ok != -NoLimits.get_objective.(runs)
        @test NoLimits.get_multistart_best_index(r) == argmin(r.scores_ok)
        # exact for this linear Gaussian model: the Laplace marginal at the run's estimate
        θ̂ = NoLimits.get_params(runs[1]; scale = :untransformed)
        @test lls[1] ≈ NoLimits.laplace_marginal(fx_re_dm(), θ̂) rtol = 1.0e-5
    end
    # A run whose Laplace evaluation fails reports NaN and the error (ranked last).
    p0 = ComponentArray(a = 1.0)
    fake = NoLimits.FitResult(
        NoLimits.SAEM(), NoLimits.FrequentistResult(NamedTuple(), 0.0, 0, NamedTuple(), NamedTuple()),
        NoLimits.FitSummary(0.0, true, NoLimits.FitParameters(p0, p0), NamedTuple()),
        NoLimits.FitDiagnostics((;), (;), (;), (;)), nothing, (), NamedTuple()
    )
    ll_f, err_f = NoLimits._multistart_laplace_ll(fx_re_dm(), fake)
    @test isnan(ll_f) && err_f isa Exception

    # Default rng: fixed seed, so reusing `ms` reproduces the fit bitwise; another
    # Multistart rng changes the starts.
    θ(r) = collect(NoLimits.get_params(r; scale = :untransformed))
    mle = NoLimits.MLE(; optim_kwargs = (maxiters = 2,))
    Random.seed!(987)
    r1 = fit_model(ms, fx_nore_dm(), mle)
    r2 = fit_model(ms, fx_nore_dm(), mle)
    @test θ(r1) == θ(r2)
    @test NoLimits.get_multistart_starts(r1) == NoLimits.get_multistart_starts(r2)
    ms7 = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 3, n_draws_used = 2,
        rng = Xoshiro(7)
    )
    @test NoLimits.get_multistart_starts(fit_model(ms7, fx_nore_dm(), mle)) !=
        NoLimits.get_multistart_starts(r1)
    saem_d = NoLimits.SAEM(; louis_draws = 50, maxiters = 2, q_store_max = 2, sa_burnin_iters = 0, progress = false)
    rd = fit_model(ms, fx_re_dm(), saem_d)
    @test θ(fit_model(ms, fx_re_dm(), saem_d)) == θ(rd)
    @test θ(fit_model(ms, fx_re_dm(), saem_d; rng = Xoshiro(7))) != θ(rd)
end

@testset "Multistart score sign per method" begin
    p = ComponentArray(a = 1.0)
    mk(m, obj) = NoLimits.FitResult(
        m, NoLimits.FrequentistResult(NamedTuple(), 0.0, 0, NamedTuple(), NamedTuple()),
        NoLimits.FitSummary(obj, true, NoLimits.FitParameters(p, p), NamedTuple()),
        NoLimits.FitDiagnostics((;), (;), (;), (;)), nothing, (), NamedTuple()
    )
    # SAEM/MCEM report Q and VI the ELBO, all maximized
    for m in (NoLimits.SAEM(), NoLimits.MCEM(), NoLimits.VI())
        @test NoLimits._multistart_score(mk(m, -3.0)) == 3.0
    end
    @test NoLimits._multistart_score(mk(NoLimits.MLE(), 3.0)) == 3.0
    @test NoLimits._multistart_score(mk(NoLimits.VI(), NaN)) == Inf
end

@testset "Multistart serialization is checked like fit_model (#531)" begin
    for ens in (SciMLBase.EnsembleDistributed(), SciMLBase.EnsembleSplitThreads())
        @test_throws ArgumentError NoLimits.Multistart(; serialization = ens)
    end
    @test NoLimits.Multistart(; serialization = EnsembleSerial()).serialization isa EnsembleSerial
    # The fit keyword is checked before screening, with the fit_model message.
    ms_s = NoLimits.Multistart(;
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 2, progress = false
    )
    @test_throws ArgumentError fit_model(
        ms_s, fx_nore_dm(), NoLimits.MLE(); serialization = SciMLBase.EnsembleDistributed()
    )
end

@testset "Multistart failed and non-finite runs" begin
    dm = fx_nore_dm()
    mle = NoLimits.MLE(; optim_kwargs = (maxiters = 2,))
    ms = NoLimits.Multistart(
        dists = (; a = Normal(10.0, 0.01)), n_draws_requested = 2, n_draws_used = 2,
        progress = false
    )
    boom(θ) = θ.a > 8 ? error("boom ms") : 0.0
    res = @test_logs (:warn, r"1 of 2 starts threw") match_mode = :any fit_model(
        ms, dm, mle; extra_objective = boom
    )
    @test length(NoLimits.get_multistart_errors(res)) == 1
    @test_throws r"All 2 multistart runs failed. Distinct errors:\n.*boom all" fit_model(
        ms, dm, mle; extra_objective = θ -> error("boom all")
    )
    # An interrupt leaves fit_model instead of being recorded as one failed start.
    for ser in (EnsembleSerial(), EnsembleThreads())
        calls = Threads.Atomic{Int}(0)
        intr(θ) = Threads.atomic_add!(calls, 1) == 0 ? throw(InterruptException()) : zero(θ.a)
        ms_i = NoLimits.Multistart(
            dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 4,
            progress = false, serialization = ser
        )
        @test_throws InterruptException fit_model(ms_i, dm, mle; extra_objective = intr)
        ser isa EnsembleSerial && @test calls[] == 1
    end
    # observations that overflow the residual: every start has objective Inf
    df_inf = copy(fx_nore_df())
    df_inf.y .= 1.0e200
    dm_inf = DataModel(fx_nore_model(), df_inf; primary_id = :ID, time_col = :t)
    res_inf = @test_logs (:warn, r"no start reached a finite objective") match_mode = :any fit_model(
        ms, dm_inf, mle
    )
    @test all(isinf, res_inf.scores_ok)
    @test startswith(sprint(show, res), "MultistartFitResult(method=MLE, runs_ok=1, runs_failed=1")
end

@testset "Multistart dists validation" begin
    @test_throws r"dists entry a must be a Distribution" NoLimits.Multistart(dists = (; a = Normal))
    @test_throws r"dists entry a must be a Distribution" NoLimits.Multistart(dists = (; a = 1.0))
    @test_throws r"must be a NamedTuple" NoLimits.Multistart(dists = [1, 2])
    ms = NoLimits.Multistart(
        dists = (; a = MvNormal([0.0], [1.0;;])), n_draws_requested = 3, n_draws_used = 2
    )
    @test_throws r"scalar parameter and must be a univariate" NoLimits._multistart_initials(fx_nore_dm(), ms)
    # no distribution at all: every candidate is the initial value
    ms0 = NoLimits.Multistart(n_draws_requested = 3, n_draws_used = 2, progress = false)
    dm = fx_nore_dm()
    starts = NoLimits._multistart_initials(dm, ms0)
    @test length(starts) == 3
    @test first(starts) == get_θ0_untransformed(dm.model.fixed.fixed)
    @test_logs (:warn, r"no parameter has a sampling distribution") match_mode = :any fit_model(
        ms0, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,))
    )
end

@testset "Multistart SAEM suffstats" begin
    # fx_re_model's η ~ Normal(0, ω) with ω a fixed effect matches the
    # closed-form suffstats mapping re_cov_params = (; η = :ω).
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 3, n_draws_used = 2
    )
    res = fit_model(
        ms,
        fx_re_dm(),
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            q_store_max = 2,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η = :ω),
            maxiters = 2
        )
    )
    @test !isempty(NoLimits.get_random_effects(res))
end

@testset "Multistart store_data_model false" begin
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 2, n_draws_used = 2
    )
    res = fit_model(
        ms, fx_nore_dm(), NoLimits.MLE(; optim_kwargs = (maxiters = 2,));
        store_data_model = false
    )
    @test_throws ErrorException NoLimits.get_loglikelihood(res)
end

@testset "Multistart threading" begin
    Threads.nthreads() > 1 || return
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4,
        n_draws_used = 3, serialization = EnsembleThreads()
    )
    res = fit_model(ms, fx_nore_dm(), NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult

    # A user-supplied rng must not be shared across threaded starts: mini-batch draws
    # mutate it, which made the fit non-reproducible (#323).
    mb = NoLimits.MiniBatch(
        NoLimits.MLE(); schedule = 2, optimizer = Optimisers.Adam(0.05),
        optim_kwargs = (; maxiters = 10)
    )
    # A fresh Multistart per run: its rng is consumed when the starts are sampled.
    ms_mb() = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 3, n_draws_used = 3,
        serialization = EnsembleThreads(), progress = false, rng = MersenneTwister(101)
    )
    objs = [
        NoLimits.get_objective(fit_model(ms_mb(), fx_nore_dm(), mb; rng = MersenneTwister(5)))
            for _ in 1:2
    ]
    @test objs[1] == objs[2]
end

@testset "Multistart LHS extensive (univariate + priors override)" begin
    ms = NoLimits.Multistart(
        dists = (; a = Normal(5.0, 0.1)), n_draws_requested = 6,
        n_draws_used = 4, sampling = :lhs
    )
    res = fit_model(ms, fx_nore_prior_dm(), NoLimits.MAP(; optim_kwargs = (maxiters = 2,)))
    starts = NoLimits.get_multistart_starts(res)
    @test length(starts) == 4
    @test any(s -> abs(s.a - 5.0) < 1.0, starts)
end

@testset "Multistart LHS vector parameter" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            v = RealVector([0.1, -0.2, 0.3])
            σ = RealNumber(0.5, scale = :log)
        end

        @formulas begin
            y ~ Normal(v[1], σ)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    dists = (;
        v = fill(Normal(0.0, 1.0), 3),
    )
    ms = NoLimits.Multistart(
        dists = dists, n_draws_requested = 6, n_draws_used = 4, sampling = :lhs
    )
    res = fit_model(ms, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    starts = NoLimits.get_multistart_starts(res)
    @test length(starts) == 4
    @test any(s -> s.v != starts[1].v, starts[2:end])
    # LHS keeps the correlation of a multivariate normal, and of the logs of a log-normal
    using LinearAlgebra, Statistics
    d = MvNormal(zeros(3), [1.0 0.95 0.0; 0.95 1.0 0.0; 0.0 0.0 1.0])
    for (dist, f) in ((d, identity), (MvLogNormal(d), log))
        ms_c = NoLimits.Multistart(
            dists = (; v = dist), n_draws_requested = 401, n_draws_used = 10, sampling = :lhs
        )
        st = NoLimits._multistart_initials(dm, ms_c)
        @test cor([f(s.v[1]) for s in st[2:end]], [f(s.v[2]) for s in st[2:end]]) > 0.9
    end
end

@testset "Multistart Wishart VCV (LHS fallback)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
            Ω = RealPSDMatrix(Matrix(I, 2, 2), scale = :cholesky)
        end

        @randomEffects begin
            η = RandomEffect(MvNormal([0.0, 0.0], Ω); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η[1], σ)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    dists = (;
        Ω = Wishart(3, Matrix(I, 2, 2)),
    )
    ms = Multistart(dists = dists, n_draws_requested = 6, n_draws_used = 4, sampling = :lhs)
    res = fit_model(ms, dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    starts = NoLimits.get_multistart_starts(res)
    @test length(starts) == 4
    @test any(s -> s.Ω != starts[1].Ω, starts[2:end])
    @test !isempty(NoLimits.get_random_effects(res))
    # element-wise distributions for a matrix parameter keep the matrix shape
    ms_el = Multistart(
        dists = (; Ω = fill(Normal(1.0, 0.1), 2, 2)), n_draws_requested = 4, n_draws_used = 4
    )
    st_el = NoLimits._multistart_initials(dm, ms_el)
    @test length(st_el) == 4
    @test all(s -> size(s.Ω) == (2, 2) && s.Ω ≈ s.Ω', st_el)
end

# ── Tests specifically for _build_mean_eta (replaces _build_zero_eta) ──────────

@testset "Multistart mean eta: non-zero constant RE mean" begin
    # RE distribution has mean 2.0 — old zero-init would diverge from the mean.
    # Screening must still rank candidates and run without error.
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(2.0, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [2.1, 2.2, 1.9, 2.0]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    # n_draws_requested > n_draws_used → screening branch exercises _build_mean_eta
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 2
    )
    res = fit_model(ms, dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult
    @test length(NoLimits.get_multistart_results(res)) == 2
end

@testset "Multistart mean eta: covariate-dependent RE distribution" begin
    # RE mean depends on a constant covariate (fx_recov: η ~ Normal(b * Age, 0.5))
    # — means differ per individual. Verifies per-individual eta vector is built.
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 2
    )
    res = fit_model(ms, fx_recov_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult
    re = NoLimits.get_random_effects(res)
    @test haskey(re, :η)
end

@testset "Multistart mean eta: MvNormal RE with non-zero mean" begin
    # MvNormal RE with explicit non-zero mean vector.
    using LinearAlgebra
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
            Ω = RealPSDMatrix(Matrix(I, 2, 2), scale = :cholesky)
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([1.0, -1.0], Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η[1], σ)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.2, 1.3, 1.0, 0.9]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 2
    )
    res = fit_model(ms, dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult

    # LogitNormal, MvLogitNormal and a one-dimensional MvNormal were screened at 0, so a
    # parameter of their distribution did not enter the score.
    Σ2 = [0.5 0.1; 0.1 0.4]
    model_p = @Model model begin
        @randomEffects begin
            p = RandomEffect(LogitNormal(a, 0.8); column = :ID)
            q = RandomEffect(MvLogitNormal([a, 0.2], [0.5 0.1; 0.1 0.4]); column = :ID)
            r = RandomEffect(MvNormal([a], [0.3;;]); column = :ID)
        end
        @formulas begin
            y ~ Normal(p + q[1] + r[1], σ)
        end
    end
    dm_p = DataModel(model_p, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model_p))
    cands = map((-2.0, 0.2, 2.0)) do a
        θa = copy(θ)
        θa.a = a
        θa
    end
    popmean(d) = NoLimits._re_population_mean(:x, d, length(d))
    for θa in cands, η in NoLimits._build_mean_eta(dm_p, θa)
        @test η.p == popmean(LogitNormal(θa.a, 0.8))
        @test collect(η.q) == popmean(MvLogitNormal([θa.a, 0.2], Σ2))
        @test only(η.r) == θa.a
    end
    _, sc = NoLimits._multistart_screen(
        dm_p, ComponentArray[cands...], 3, (), NamedTuple(), EnsembleSerial(), :prior_mean, 3; progress = false
    )
    @test allunique(sc)

    # q lives on a simplex, where one entry cannot move alone: it stays out of the SaemixMH
    # block that η, p and r of an individual form (#637).
    _, bis, cc = NoLimits.build_re_batch_infos(dm_p, NamedTuple())
    rn = NoLimits.get_re_names(NoLimits.get_laplace_cache(NoLimits.get_re_group_info(dm_p)))
    st = NoLimits._mcem_sample_batch(
        dm_p, bis[1], θ, cc, NoLimits.build_ll_cache(dm_p), SaemixMH(), (n_samples = 1,),
        Xoshiro(1), rn, true, nothing
    )[2]
    @test [rn[st.levels[k].ri] for k in only(st.blocks).levels] == [:η, :p, :r]
    @test st.in_block == (rn .!= :q)
end

@testset "Multistart mean eta: NPF RE (Monte Carlo mean)" begin
    # NormalizingPlanarFlow has no analytic mean: the value of predict(re_mode = :population)
    dm = fx_npf_dm()
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    η_pop = NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θ)
    @test map(only ∘ collect, NoLimits._build_mean_eta(dm, θ)) == map(only ∘ collect, η_pop)
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 2
    )
    res = fit_model(ms, fx_npf_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult
end

@testset "Multistart mean eta: no screening (n_draws_used == n_draws_requested)" begin
    # When all candidates are used, _build_mean_eta is never called — sanity check.
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 2, n_draws_used = 2
    )
    res = fit_model(ms, fx_re_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult
    @test length(NoLimits.get_multistart_results(res)) == 2
end

@testset "Multistart mean eta: multiple RE groups with non-zero means" begin
    # Two RE groups, each with non-zero mean — tests that all RE names are handled.
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η_id = RandomEffect(Normal(1.0, 0.5); column = :ID)
            η_site = RandomEffect(Normal(-0.5, 0.5); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η_id + η_site, σ)
        end
    end
    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3, 4, 4],
        SITE = [:A, :A, :A, :A, :B, :B, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0, 1.2, 1.1, 1.0, 0.95]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 2
    )
    res = fit_model(ms, dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test res isa NoLimits.MultistartFitResult
    re = NoLimits.get_random_effects(res)
    @test haskey(re, :η_id)
    @test haskey(re, :η_site)
end

const _MS_INTR_ON = Ref(false)
const _MS_INTR_CALLS = Ref(0)
_ms_intr_hook(x) = _MS_INTR_ON[] && (_MS_INTR_CALLS[] += 1) == 1 ? throw(InterruptException()) : x

@testset "Multistart EBE screening (random effects)" begin
    # Moved from coverage_gap_tests.jl (path coverage for screening = :ebe).
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.0, 1.0)),
        n_draws_requested = 4,
        n_draws_used = 2,
        screening = :ebe,
        ebe_maxiters = 3,
        progress = false,
        rng = Random.Xoshiro(1)
    )
    res = fit_model(ms, fx_fixre_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))
    @test length(NoLimits.get_multistart_results(res)) >= 1
    @test NoLimits.get_multistart_best(res) !== nothing
    # without random effects :ebe scores the observation log-likelihood like :prior_mean
    dm = fx_nore_dm()
    cands = NoLimits._multistart_initials(
        dm, NoLimits.Multistart(dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 6, n_draws_used = 2)
    )
    scr(s) = NoLimits._multistart_screen(dm, cands, 2, (), NamedTuple(), EnsembleSerial(), s, 3; progress = false)[2]
    @test scr(:ebe) == scr(:prior_mean)
    @test all(!iszero, scr(:ebe))

    # The :ebe score is the Laplace marginal at the modes (#531), exact for this linear
    # Gaussian model. The joint density alone grew without bound as ω → 0.
    dm_re = fx_re_dm()
    cache_re = NoLimits.build_ll_cache(dm_re; serialization = EnsembleSerial(), force_saveat = true)
    θ_re = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm_re))))
    for ω in (0.3, 1.0e-4)
        θ_re.ω = ω
        score = NoLimits._build_ebe_eta(dm_re, θ_re, cache_re)[2]
        @test score ≈ NoLimits.laplace_marginal(dm_re, θ_re) rtol = 1.0e-6
    end

    # A one-dimensional MvNormal RE gives the values of the scalar Normal RE. Its scalar
    # prior-mean value had no logpdf method, so :ebe scored every candidate -Inf and
    # complete_data_loglikelihood(eta = :mean) and re_logprior failed.
    model_n = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1], σ)
        end
    end
    model_m = @Model model_n begin
        @randomEffects begin
            η = RandomEffect(MvNormal([a], Diagonal([ω^2])); column = :ID)
        end
    end
    dm_n, dm_m = (DataModel(m, fx_re_df(); primary_id = :ID, time_col = :t) for m in (model_n, model_m))
    cands_n = NoLimits._multistart_initials(
        dm_n, NoLimits.Multistart(dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 5, n_draws_used = 5)
    )
    for s in (:ebe, :prior_mean)
        sc_n, sc_m = map((dm_n, dm_m)) do d
            NoLimits._multistart_screen(d, cands_n, 5, (), NamedTuple(), EnsembleSerial(), s, 30; progress = false)[2]
        end
        @test all(isfinite, sc_m)
        @test sc_m ≈ sc_n rtol = 1.0e-10
    end
    θ_n = cands_n[2]
    cdll(d, θ) = NoLimits.complete_data_loglikelihood(d, θ; eta = :mean)
    @test cdll(dm_m, θ_n) ≈ cdll(dm_n, θ_n) rtol = 1.0e-12
    ad_grad(d) = ForwardDiff.gradient(x -> cdll(d, ComponentArray(x, getaxes(θ_n))), collect(θ_n))
    @test ad_grad(dm_m) ≈ ad_grad(dm_n) rtol = 1.0e-10
    @test NoLimits.re_logprior(dm_m, 1, θ_n, (; η = 0.4)) ≈ NoLimits.re_logprior(dm_n, 1, θ_n, (; η = 0.4)) rtol = 1.0e-12

    # An interrupt in an EBE solve leaves the screen instead of scoring the candidate -Inf.
    model_i = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(_ms_intr_hook(a) + η, σ)
        end
    end
    dm_i = DataModel(model_i, fx_re_df(); primary_id = :ID, time_col = :t)
    cands_i = NoLimits._multistart_initials(
        dm_i, NoLimits.Multistart(dists = (; a = Normal(0.0, 1.0)), n_draws_requested = 4, n_draws_used = 2)
    )
    _MS_INTR_CALLS[] = 0
    _MS_INTR_ON[] = true
    @test_throws InterruptException NoLimits._multistart_screen(
        dm_i, cands_i, 2, (), NamedTuple(), EnsembleSerial(), :ebe, 3; progress = false
    )
    _MS_INTR_ON[] = false
    @test _MS_INTR_CALLS[] == 1
end

# Ranking and :ebe screening use the value of the Laplace objective (#550).
@testset "Multistart Laplace values: nested, edge, simplex, penalty, weights (#550)" begin
    nat(r) = NoLimits.get_params(r; scale = :untransformed)
    function ebe_scores(dm, dists, n; maxiters = 30)
        cands = NoLimits._multistart_initials(
            dm, NoLimits.Multistart(; dists, n_draws_requested = n, n_draws_used = n)
        )
        sel, sc = NoLimits._multistart_screen(
            dm, cands, n, (), NamedTuple(), EnsembleSerial(), :ebe, maxiters; progress = false
        )
        return sel, sc
    end
    mcem = NoLimits.MCEM(; maxiters = 2, progress = false, louis = false)
    saem = NoLimits.SAEM(; maxiters = 3, sa_burnin_iters = 0, q_store_max = 2, progress = false, louis = false)
    ms(dists) = NoLimits.Multistart(; dists, n_draws_requested = 2, n_draws_used = 2, progress = false)

    # nested design: exact marginal of the linear Gaussian model, one block per site
    @test NoLimits._ebe_screen_per_individual(fx_re_dm())
    @test !NoLimits._ebe_screen_per_individual(fx_mg_dm())
    df = fx_mg_df()
    function exact_mg(θ)
        return sum(("A", "B")) do s
            d = df[string.(df.SITE) .== s, :]
            V = [1.0 + (i == j) + (k == l) * θ.σ^2 for (k, i) in enumerate(d.ID), (l, j) in enumerate(d.ID)]
            logpdf(MvNormal(fill(θ.a, nrow(d)), V), d.y)
        end
    end
    sel, sc = ebe_scores(fx_mg_dm(), (; a = Normal(1.0, 1.0), σ = LogNormal(-1.0, 1.0)), 5)
    @test sc ≈ exact_mg.(sel) rtol = 1.0e-8
    @test issorted(sc; rev = true)

    # Modes on the edge of an Exponential RE, and a simplex-valued RE
    model_b = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.5)
            s = RealNumber(0.5, scale = :log)
            m = RealNumber(0.0)
            σ = RealNumber(0.3, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Exponential(s); column = :ID)
            p = RandomEffect(MvLogitNormal([m], fill(0.25, 1, 1)); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
            z ~ Normal(p[1], σ)
        end
    end
    df_b = DataFrame(
        ID = repeat(1:6, inner = 3), t = repeat(0.0:2.0, 6),
        y = repeat([0.1, 0.3, 0.6, 1.0, 1.4, 2.0], inner = 3) .+ repeat([-0.2, 0.0, 0.2], 6),
        z = repeat([0.3, 0.7, 0.5, 0.4, 0.8, 0.6], inner = 3) .+ repeat([0.2, -0.2, 0.0], 6)
    )
    dm_b = DataModel(model_b, df_b; primary_id = :ID, time_col = :t)
    # The two outcomes are independent: exponentially modified Gaussian times the Laplace
    # value of the logit-scale model y = logistic(u), u ~ Normal(m, 0.5), by hand.
    function ref_b(θ)
        total = 0.0
        for id in 1:6
            y = df_b.y[df_b.ID .== id]
            z = df_b.z[df_b.ID .== id]
            x = sum(y) / 3 - θ.a
            v = θ.σ^2 / 3
            total += -log(2π * θ.σ^2) - log(3) / 2 - sum(abs2, y .- sum(y) / 3) / (2 * θ.σ^2) -
                log(θ.s) + v / (2 * θ.s^2) - x / θ.s + logcdf(Normal(), (x - v / θ.s) / sqrt(v))
            f(u) = logpdf(Normal(θ.m, 0.5), u) + sum(logpdf(Normal(1 / (1 + exp(-u)), θ.σ), zi) for zi in z)
            d1(u) = ForwardDiff.derivative(f, u)
            d2(u) = ForwardDiff.derivative(d1, u)
            u = θ.m
            for _ in 1:50
                u -= d1(u) / d2(u)
            end
            total += f(u) + log(2π) / 2 - log(-d2(u)) / 2
        end
        return total
    end
    sel_b, sc_b = ebe_scores(dm_b, (; a = Normal(0.5, 0.2), m = Normal(0.0, 0.5)), 4)
    @test sc_b ≈ ref_b.(sel_b) rtol = 1.0e-6
    for method in (saem, mcem)
        r = fit_model(ms((; a = Normal(0.5, 0.2))), dm_b, method)
        runs = NoLimits.get_multistart_results(r)
        @test any(x -> minimum(NoLimits.get_random_effects(dm_b, x).η[:, 2]) < 1.0e-6, runs)
        # the Laplace value, not a sampled one: the draws of a simplex-valued effect can miss the posterior
        @test -r.scores_ok ≈ ref_b.(nat.(runs)) rtol = 1.0e-6
    end

    # A Laplace RE has no support edge but a kink at its location, so it takes the batch
    # score too, also when a helper function returns it. For a Normal outcome the split
    # integral is the exact marginal (#595).
    model_l = @Model begin
        @helpers begin
            lap(m, s) = Distributions.Laplace(m, s)
        end
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.7)
            s = RealNumber(0.4, scale = :log)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(lap(a, s); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df_l = DataFrame(
        ID = repeat(1:6, inner = 3), t = repeat(0.0:2.0, 6),
        y = repeat([0.0, 0.6, 0.7, 0.75, 1.1, 2.2], inner = 3) .+ repeat([-0.6, 0.0, 0.6], 6)
    )
    dm_l = DataModel(model_l, df_l; primary_id = :ID, time_col = :t)
    function exact_l(θ)
        return sum(1:6) do id
            y = df_l.y[df_l.ID .== id]
            x = sum(y) / 3 - θ.a
            v = θ.σ^2 / 3
            lo, hi = minmax((logcdf(Normal(), (c * x - v / θ.s) / sqrt(v)) - c * x / θ.s for c in (-1, 1))...)
            -log(2π * θ.σ^2) - log(3) / 2 - sum(abs2, y .- sum(y) / 3) / (2 * θ.σ^2) -
                log(2 * θ.s) + v / (2 * θ.s^2) + hi + log1p(exp(lo - hi))
        end
    end
    @test !NoLimits._ebe_screen_per_individual(dm_l)
    sel_l, sc_l = ebe_scores(dm_l, (; a = Normal(0.7, 0.3), s = LogNormal(-1.0, 0.5)), 6)
    @test sc_l ≈ exact_l.(sel_l) rtol = 1.0e-6
    for method in (saem, mcem)
        r = fit_model(ms((; a = Normal(0.7, 0.3))), dm_l, method)
        runs = NoLimits.get_multistart_results(r)
        at_kink = [abs.(NoLimits.get_random_effects(dm_l, x).η[:, 2] .- nat(x).a) .< 1.0e-6 for x in runs]
        @test any(any, at_kink) && !any(all, at_kink)
        @test [first(NoLimits._multistart_laplace_ll(dm_l, x)) for x in runs] ≈ exact_l.(nat.(runs)) rtol = 1.0e-6
        @test maximum(abs, r.scores_ok .+ exact_l.(nat.(runs))) < 1
    end

    # penalty, extra_objective and likelihood_weights: exact marginal of fx_re_model
    function exact_re(θ, v)
        return sum(1:6) do id
            y = fx_re_df().y[fx_re_df().ID .== id]
            τ = θ.σ^2 / (3 * v[id])
            v[id] * (-1.5 * log(2π * θ.σ^2) - sum(abs2, y .- sum(y) / 3) / (2 * θ.σ^2)) +
                log(2π * τ) / 2 + logpdf(Normal(θ.a, sqrt(θ.ω^2 + τ)), sum(y) / 3)
        end
    end
    extra(θ) = 7 * (θ.a - 1)^2
    dfv = copy(fx_re_df())
    v = [0.1, 1.0, 3.0, 0.1, 1.0, 3.0]
    dfv.v = v[dfv.ID]
    dmv = DataModel(fx_re_model(), dfv; primary_id = :ID, time_col = :t, likelihood_weights = :v)
    for method in (saem, mcem)
        r = fit_model(
            ms((; a = Normal(0.0, 1.0))), fx_re_dm(), method;
            penalty = (; a = 5.0), extra_objective = extra
        )
        runs = NoLimits.get_multistart_results(r)
        exact = [-exact_re(θ, ones(6)) + 5 * θ.a^2 + extra(θ) for θ in nat.(runs)]
        @test [-first(NoLimits._multistart_laplace_ll(fx_re_dm(), x)) for x in runs] ≈ exact rtol = 1.0e-6
        @test maximum(abs, r.scores_ok .- exact) < 1
        r = fit_model(ms((; a = Normal(0.0, 1.0))), dmv, method)
        runs = NoLimits.get_multistart_results(r)
        exact = [exact_re(θ, v) for θ in nat.(runs)]
        @test [first(NoLimits._multistart_laplace_ll(dmv, x)) for x in runs] ≈ exact rtol = 1.0e-6
        @test maximum(abs, r.scores_ok .+ exact) < 1
        # the stored modes stay those of the unweighted posterior (#434)
        θ1 = nat(runs[1])
        ȳ = [sum(dfv.y[dfv.ID .== id]) / 3 for id in 1:6]
        @test NoLimits.get_random_effects(dmv, runs[1]).η[:, 2] ≈
            (ȳ .- θ1.a) .* θ1.ω^2 ./ (θ1.ω^2 + θ1.σ^2 / 3) atol = 1.0e-4
    end
end

# Post-processing used to throw a raw MethodError on a MultistartFitResult because only a
# hand-maintained subset of accessors forwarded to the best run (#295).
@testset "Multistart post-processing forwards to the best run" begin
    ms = NoLimits.Multistart(
        dists = (; a = Normal(0.2, 0.2)), n_draws_requested = 3, n_draws_used = 2,
        progress = false, rng = Random.Xoshiro(3)
    )
    dm = fx_nore_dm()
    res = NoLimits.fit_model(ms, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 20,)))
    best = NoLimits.get_multistart_best(res)

    @test NoLimits.summarize(res).parameter_rows == NoLimits.summarize(best).parameter_rows
    @test NoLimits.get_uq_estimates(NoLimits.compute_uq(res; method = :wald)) ==
        NoLimits.get_uq_estimates(NoLimits.compute_uq(best; method = :wald))
    @test NoLimits.complete_data_loglikelihood(res) == NoLimits.complete_data_loglikelihood(best)
    @test NoLimits.complete_data_loglikelihood(dm, res) == NoLimits.complete_data_loglikelihood(dm, best)
    @test isequal(NoLimits.get_residuals(res), NoLimits.get_residuals(best))
    @test isequal(
        NoLimits.predict(res, dm; re_mode = :population),
        NoLimits.predict(best, dm; re_mode = :population)
    )
    @test NoLimits.get_fit_args(res) == NoLimits.get_fit_args(best)
    @test NoLimits.get_fit_kwargs(res) == NoLimits.get_fit_kwargs(best)
    @test NoLimits.get_closed_form_mstep_used(res) == NoLimits.get_closed_form_mstep_used(best)

    ms_re = NoLimits.Multistart(
        dists = (; a = Normal(0.2, 0.2)), n_draws_requested = 3, n_draws_used = 2,
        progress = false, rng = Random.Xoshiro(3)
    )
    res_re = NoLimits.fit_model(
        ms_re, fx_fixre_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 3,))
    )
    best_re = NoLimits.get_multistart_best(res_re)
    @test NoLimits.compute_shrinkage(res_re) == NoLimits.compute_shrinkage(best_re)
    @test NoLimits.get_marginal_likelihood(res_re) == NoLimits.get_marginal_likelihood(best_re)
    dm_re = fx_fixre_dm()
    @test isequal(NoLimits.get_random_effects(dm_re, res_re), NoLimits.get_random_effects(dm_re, best_re))
    @test NoLimits.get_loglikelihood(dm_re, res_re) == NoLimits.get_loglikelihood(dm_re, best_re)
    @test isequal(
        NoLimits.complete_data_loglikelihood_per_individual(dm_re, res_re),
        NoLimits.complete_data_loglikelihood_per_individual(best_re)
    )
    @test isequal(
        NoLimits.complete_data_loglikelihood_per_individual(res_re),
        NoLimits.complete_data_loglikelihood_per_individual(best_re)
    )
    @test NoLimits.get_random_effect_distribution(res_re, :η) ==
        NoLimits.get_random_effect_distribution(best_re, :η)
    @test NoLimits.get_re_covariate_usage(res_re) == NoLimits.get_re_covariate_usage(best_re)
    @test NoLimits.compare_parameters(res_re, best_re).estimates[:, 1] ==
        NoLimits.compare_parameters(best_re).estimates[:, 1]
    @test NoLimits.compare_parameters(:ms => res_re, :single => best_re).estimates ==
        NoLimits.compare_parameters(best_re, best_re).estimates
    @test hasmethod(
        NoLimits.get_variational_distributions, Tuple{NoLimits.DataModel, NoLimits.MultistartFitResult}
    )
end

@testset "Marginal log-likelihood by importance sampling" begin
    dm = fx_re_dm()
    θ = copy(NoLimits.get_params(dm; scale = :untransformed))
    θ2 = copy(θ)
    θ2.ω = 0.5
    exact(θ) = NoLimits.laplace_marginal(dm, θ)      # exact for a linear Gaussian model
    c, c2 = NoLimits._marginal_is(dm, θ), NoLimits._marginal_is(dm, θ2)
    se = NoLimits._marginal_se(c)
    @test abs(NoLimits._marginal_value(c) - exact(θ)) < 4 * se
    @test NoLimits._marginal_value(c) == NoLimits._marginal_value(NoLimits._marginal_is(dm, θ))
    # the same random numbers: the difference is known better than each value
    d, sd = NoLimits._marginal_difference(c2, c)
    @test abs(d - (exact(θ2) - exact(θ))) < 4 * sd
    @test sd < se / 2
    # also with more draws
    NoLimits._mis_more!([(x, k, 512) for x in (c, c2) for k in eachindex(c.batches)], length(c.caches))
    d4, sd4 = NoLimits._marginal_difference(c2, c)
    @test sd4 < 0.8 * sd
    @test abs(d4 - (exact(θ2) - exact(θ))) < 4 * sd4
    kept = c.batches[1].logw[1:8]
    NoLimits._marginal_refine!(c, 0.02)
    @test c.batches[1].logw[1:8] != kept      # drawn anew
    @test NoLimits._marginal_se(c) < 0.03
    @test abs(NoLimits._marginal_value(c) - exact(θ)) < 0.08
    # a limit on the draws, whatever the tolerance
    NoLimits._marginal_refine!(c2, 1.0e-4; max_mean = 500)
    @test sum(s -> length(s.logw), c2.batches) <= 502 * length(c2.batches)
    # The refined value has no bias. The draws that fix the number of draws would give one if they were kept.
    dfl = DataFrame(ID = repeat(1:100, inner = 2), t = repeat([0.0, 1.0], 100), y = repeat([1.0, 1.4, 0.6, 1.1], 50))
    dml = DataModel(fx_re_model(), dfl; primary_id = :ID, time_col = :t)
    θl = NoLimits.get_params(dml; scale = :untransformed)
    refined(seed) = NoLimits._marginal_value(NoLimits._marginal_refine!(NoLimits._marginal_is(dml, θl; seed), 0.2))
    @test abs(mean(refined, 1:40) - NoLimits.laplace_marginal(dml, θl)) < 0.1
    # a quadrature that does not settle is replaced by a clearly higher sampled value
    kw = (; constants_re = NamedTuple(), ode_args = (), ode_kwargs = NamedTuple(), serialization = EnsembleSerial())
    rd = NoLimits.build_fit_result(dm, NoLimits.Laplace(), θ; kind = :frequentist_re, objective = -exact(θ))
    checked(off, settled) = NoLimits._quadrature_checked(dm, rd, exact(θ) + off, NoLimits._marginal_batches(c), kw; settled)
    @test checked(-5, true) == exact(θ) - 5
    @test checked(5, false) == exact(θ) + 5
    ll = @test_logs (:warn, r"does not settle") match_mode = :any checked(-5, false)
    @test abs(ll - exact(θ)) < 0.4       # 4 standard errors
    # a quadrature that lacks part of the mass of its batches is replaced too
    ll = @test_logs (:warn, r"misses part of the integral") match_mode = :any NoLimits._quadrature_checked(
        dm, rd, exact(θ) - 1, NoLimits._marginal_batches(c) .- 1, kw
    )
    @test abs(ll - exact(θ)) < 0.2       # 4 standard errors
    # a check that fails does not stop the function
    bad = merge(kw, (; constants_re = (; none = (; a = 1.0))))
    ll = @test_logs (:warn, r"could not be checked") match_mode = :any NoLimits._quadrature_checked(dm, rd, -5.0, NoLimits._marginal_batches(c), bad)
    @test ll == -5

    # Two modes per individual: the marginal is a sum of two normal densities.
    model = @Model begin
        @helpers begin
            lookup(x) = abs(x) < 30 ? x : [x][2]      # stops with a BoundsError at a far draw
        end
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            m = RealNumber(2.0)
            ω = RealNumber(0.4, scale = :log)
            σ = RealNumber(2.0, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(MixtureModel([Normal(-m, ω), Normal(m, ω)], [0.5, 0.5]); column = :ID)
        end
        @formulas begin
            y ~ Normal(lookup(η), σ)
        end
    end
    df = DataFrame(ID = repeat(1:4, inner = 2), t = repeat(0.0:1.0, 4), y = [0.5, -0.4, 1.0, 0.2, -0.3, 0.1, 2.0, 1.5])
    dmm = DataModel(model, df; primary_id = :ID, time_col = :t)
    function exact_mix(θ, df = df)
        S = θ.σ^2 * [1.0 0.0; 0.0 1.0] .+ θ.ω^2
        return sum(1:4) do id
            y = df.y[df.ID .== id]
            a, b = logpdf(MvNormal(fill(-θ.m, 2), S), y), logpdf(MvNormal(fill(θ.m, 2), S), y)
            max(a, b) + log1p(exp(-abs(a - b))) - log(2)
        end
    end
    θm = NoLimits.get_params(dmm; scale = :untransformed)
    fake(θ, obj) = NoLimits.build_fit_result(dmm, NoLimits.Laplace(), θ; kind = :frequentist_re, objective = obj)
    r1 = fake(θm, -exact_mix(θm))
    # the components of a mixture are integrated one by one, so nothing is missed
    ll = @test_logs min_level = Base.CoreLogging.Warn NoLimits.get_marginal_likelihood(dmm, r1)
    @test ll ≈ exact_mix(θm) atol = 0.05
    # draws at which the model code stops with an error get weight 0
    θf = copy(θm)
    θf.ω = 15.0
    cf = NoLimits._marginal_is(dmm, θf; bstars = fill([0.5], 4), n = 1024)
    @test any(s -> -Inf in s.logw, cf.batches)
    @test abs(NoLimits._marginal_value(cf) - exact_mix(θf)) < 4 * NoLimits._marginal_se(cf)
    @test_throws InterruptException NoLimits._mis_try(() -> throw(InterruptException()))

    # The estimate with the better approximate value is the worse one.
    θw = copy(θm)
    θw.m = 6.0
    scores, best, v, _ = NoLimits._multistart_marginal_scores(
        dmm, [fake(θw, -100.0), r1, r1], [-100.0, 10.0, 10.0], EnsembleSerial()
    )
    @test best == 2
    @test scores[2] == scores[3] == -v
    @test scores[1] - scores[2] ≈ exact_mix(θm) - exact_mix(θw) atol = 0.5
    # estimates that the draws cannot tell apart are named
    race(gap, max_mean) = NoLimits._marginal_race!([NoLimits._marginal_is(dmm, θ) for θ in (θm, θw)], [0.0, 0.0]; gap, max_mean)
    @test race(0.5, 1000)[[1, 3]] == (1, [])
    @test race(-1000.0, 1)[3] == [2]
    # a run whose own objective cannot be computed does not win, even at the best estimate
    θv = copy(θm)
    θv.m = 4.0
    scores, best, _, _ = NoLimits._multistart_marginal_scores(
        dmm, [r1, fake(θw, 10.0), fake(θv, 12.0)], [1.0e6 + 200, 10.0, 12.0], EnsembleSerial()
    )
    @test best == 3
    @test scores[1] == Inf
    # one estimate only: nothing is evaluated
    @test NoLimits._multistart_marginal_scores(dmm, [r1, r1], [10.0, 10.0], EnsembleSerial()) === nothing
    # fit_model ranks its runs by these values. m and -m fit equally well, so the two runs end at different estimates.
    dfs = DataFrame(ID = df.ID, t = df.t, y = [3.5, 2.6, -3.1, -2.4, 2.8, 3.3, -2.7, -3.6])
    res = fit_model(
        NoLimits.Multistart(; dists = (; m = Uniform(-3, -1)), n_draws_requested = 2, n_draws_used = 2),
        DataModel(model, dfs; primary_id = :ID, time_col = :t),
        NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)); theta_0_untransformed = (; m = 2.0)
    )
    runs = NoLimits.get_multistart_results(res)
    @test res.scores_ok != NoLimits.get_objective.(runs)
    lls = [exact_mix(NoLimits.get_params(r; scale = :untransformed), dfs) for r in runs]
    @test maximum(abs, res.scores_ok .+ lls) < 0.6
    @test NoLimits.get_multistart_best_index(res) == argmin(res.scores_ok)
end

@testset "Multistart runs a chain of methods per start" begin
    dm = fx_re_dm()
    chain = (NoLimits.Pooled(; optim_kwargs = (; maxiters = 2)), NoLimits.Laplace(; optim_kwargs = (; maxiters = 2)))
    fit(ser) = fit_model(
        NoLimits.Multistart(; dists = (; a = Normal(0.3, 0.3)), n_draws_requested = 2, n_draws_used = 2, serialization = ser, progress = false),
        dm, chain
    )
    res, res_s = fit(NoLimits.EnsembleThreads()), fit(NoLimits.EnsembleSerial())
    @test res.scores_ok == res_s.scores_ok
    @test NoLimits.get_method(res) isa NoLimits.Laplace
    @test all(r -> length(NoLimits.get_notes(r).method_chain.stages) == 2, NoLimits.get_multistart_results(res))
end
