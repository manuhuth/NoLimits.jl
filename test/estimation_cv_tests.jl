using Test
using ComponentArrays
using DataFrames
using NoLimits
using Distributions
using Random
using LinearAlgebra: I, Symmetric
using SciMLBase: EnsembleThreads

# ── Shared fixtures ────────────────────────────────────────────────────────────

function _make_mle_model()
    return @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end
end

function _make_re_model()
    return @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
end

# 6 individuals, 3 obs each — enough for 3-fold CV
function _make_df()
    ids = repeat(1:6, inner = 3)
    ts = repeat([0.0, 1.0, 2.0], 6)
    ys = 1.0 .+ 0.1 .* randn(MersenneTwister(42), 18)
    return DataFrame(ID = ids, t = ts, y = ys)
end

# ── Tests ──────────────────────────────────────────────────────────────────────

@testset "cross_validate id-wise: structure checks" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 3; kind = :id, rng = MersenneTwister(1))

    @test cv isa CVSpec
    @test cv.n_folds == 3
    @test cv.kind == :id
    @test length(cv.train_rows) == 3
    @test length(cv.test_rows) == 3

    n_rows = nrow(df)
    for f in 1:3
        # train + test covers all rows
        combined = sort(union(cv.train_rows[f], cv.test_rows[f]))
        @test combined == sort(unique(vcat(cv.train_rows[f], cv.test_rows[f])))
        # train and test are disjoint
        @test isempty(intersect(cv.train_rows[f], cv.test_rows[f]))
        # test rows are a subset of all rows
        @test all(r -> 1 <= r <= n_rows, cv.test_rows[f])
        @test all(r -> 1 <= r <= n_rows, cv.train_rows[f])
    end
    # Every individual appears in test exactly once across folds
    all_test = vcat(cv.test_rows...)
    @test length(all_test) == n_rows
    @test sort(all_test) == 1:n_rows

    # kind also accepts the string spelling (#255).
    cv_str = cross_validate(dm, 3; kind = "id", rng = MersenneTwister(1))
    @test cv_str.kind === cv.kind
    @test cv_str.test_rows == cv.test_rows
    @test_throws ErrorException cross_validate(dm, 3; kind = "identifier")

    # The default rng has a fixed seed: fold assignment is reproducible.
    @test cross_validate(dm, 3).test_rows == cross_validate(dm, 3).test_rows
end

@testset "cross_validate observation-wise: structure checks" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 3; kind = :observation, rng = MersenneTwister(2))

    @test cv.kind == :observation
    for f in 1:3
        @test !isempty(cv.train_rows[f])
        @test !isempty(cv.test_rows[f])
        # Rows are sorted
        @test cv.train_rows[f] == sort(cv.train_rows[f])
        @test cv.test_rows[f] == sort(cv.test_rows[f])
    end
    # Every observation row appears in at least one test fold
    all_test_obs = sort(unique(vcat(cv.test_rows...)))
    @test all_test_obs == 1:nrow(df)
end

@testset "fit_cv id-wise + MLE: basic shape and finite LL" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 3; kind = :id, rng = MersenneTwister(10))
    res = fit_cv(cv, NoLimits.MLE(); rng = MersenneTwister(10))

    @test res isa CVResult
    @test isfinite(res.mean_test_loglikelihood)
    @test length(res.fold_results) == 3
    @test all(fr -> isfinite(fr.test_loglikelihood), res.fold_results)

    os = res.obs_scores
    @test os isa DataFrame
    expected_cols = [
        :fold, :individual, :time, :outcome, :obs, :loglikelihood, :predicted_mean,
    ]
    @test all(c -> c ∈ names(os), string.(expected_cols))
    @test nrow(os) == nrow(df)   # one row per observation
    @test all(isfinite, skipmissing(os[!, :loglikelihood]))
    @test all(isfinite, skipmissing(os[!, :predicted_mean]))

    # seen_re_mode / unseen_re_mode also accept strings (#255).
    res_str = fit_cv(
        cv, NoLimits.MLE(); seen_re_mode = "ebe", unseen_re_mode = "mean",
        rng = MersenneTwister(10)
    )
    @test res_str.mean_test_loglikelihood == res.mean_test_loglikelihood
    @test_throws ErrorException fit_cv(cv, NoLimits.MLE(); seen_re_mode = "ebes")
    @test_throws ErrorException fit_cv(cv, NoLimits.MLE(); unseen_re_mode = "means")
end

@testset "fit_cv id-wise + Laplace seen_re_mode=:ebe: runs without error" begin
    model = _make_re_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 3; kind = :id, rng = MersenneTwister(20))
    res = fit_cv(
        cv, NoLimits.Laplace(); seen_re_mode = :ebe, unseen_re_mode = :mean,
        rng = MersenneTwister(20)
    )

    @test res isa CVResult
    @test isfinite(res.mean_test_loglikelihood)
    os = res.obs_scores
    @test nrow(os) == nrow(df)
    @test all(f -> f ∈ 1:3, os[!, :fold])
end

# Observation folds split each individual's observations, so the individual count is not
# the binding constraint — only observations per individual are (#229).
@testset "cross_validate observation folds are limited by observations, not individuals" begin
    model = _make_mle_model()
    df = DataFrame(ID = repeat(1:2; inner = 5), t = repeat(1.0:5.0, 2), y = randn(MersenneTwister(3), 10))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 4; kind = :observation, rng = MersenneTwister(4))
    @test length(cv.test_rows) == 4
    @test all(!isempty, cv.test_rows)
    # More folds than any individual has observations would leave folds empty.
    @test_throws ErrorException cross_validate(dm, 6; kind = :observation)
    # id folds keep the individual-count requirement.
    @test_throws ErrorException cross_validate(dm, 3; kind = :id)
end

@testset "fit_cv observation-wise + MLE: all individuals in both train and test" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 3; kind = :observation, rng = MersenneTwister(30))
    res = fit_cv(cv, NoLimits.MLE(); rng = MersenneTwister(30))

    @test res isa CVResult
    @test isfinite(res.mean_test_loglikelihood)

    # Every individual should appear in obs_scores (each has 3 obs, so each
    # contributes to at least one test fold)
    os = res.obs_scores
    ids_in_scores = unique(os[!, :individual])
    @test length(ids_in_scores) == 6
end

@testset "fit_cv store_results=true: fold result holds FitResult" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 2; kind = :id, rng = MersenneTwister(40))
    res = fit_cv(cv, NoLimits.MLE(); store_results = true, rng = MersenneTwister(40))

    @test res isa CVResult
    for fr in res.fold_results
        @test fr.fit_result isa FitResult
    end
end

@testset "fit_cv store_results=false: fold result has nothing" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 2; kind = :id, rng = MersenneTwister(50))
    res = fit_cv(cv, NoLimits.MLE(); store_results = false, rng = MersenneTwister(50))

    for fr in res.fold_results
        @test fr.fit_result === nothing
    end
end

@testset "fit_cv user-supplied loss: :loss column appears in obs_scores" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    my_loss(dist, y) = (y - mean(dist))^2   # squared error

    cv = cross_validate(dm, 2; kind = :id, rng = MersenneTwister(60))
    res = fit_cv(cv, NoLimits.MLE(); loss = my_loss, rng = MersenneTwister(60))

    os = res.obs_scores
    @test "loss" ∈ names(os)
    @test eltype(os[!, :loss]) <: Real
    @test all(l -> !isnan(l), os[!, :loss])
end

@testset "fit_cv Laplace seen_re_mode=:conditional: finite LL, per-obs sums match total" begin
    model = _make_re_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 2; kind = :id, rng = MersenneTwister(70))
    res = fit_cv(
        cv, NoLimits.Laplace();
        seen_re_mode = :conditional, n_mc_samples = 20,
        rng = MersenneTwister(70)
    )

    @test res isa CVResult
    @test isfinite(res.mean_test_loglikelihood)

    os = res.obs_scores
    @test all(isfinite, os[!, :loglikelihood])

    # Per-fold: sum of per-obs log-likelihoods should match stored test_loglikelihood
    for fr in res.fold_results
        fold_os = fr.obs_scores
        @test isapprox(sum(fold_os[!, :loglikelihood]), fr.test_loglikelihood; atol = 1.0e-8)
    end
end

# The Monte-Carlo modes must score the per-subject JOINT marginal, not the sum of
# per-observation predictive densities (#290). Normal-Normal random intercept has a
# closed-form joint: MvNormal(a, ρ² 11ᵀ + σ² I) with ρ = 1 fixed by the RE prior.
@testset "fit_cv unseen_re_mode=:montecarlo scores the joint marginal (#290)" begin
    model = _make_re_model()
    k = 6
    tvals = collect(0.0:(k - 1))
    rng = MersenneTwister(290)
    ntrain = 12
    us = randn(rng, ntrain)
    df_train = DataFrame(
        ID = repeat(2:(ntrain + 1), inner = k),
        t = repeat(tvals, ntrain),
        y = [1.0 + us[(i - 1) ÷ k + 1] + 0.3 * randn(rng) for i in 1:(ntrain * k)]
    )
    ytest = [0.6, 0.75, 0.6, 0.7, 0.65, 0.8]
    df = vcat(DataFrame(ID = fill(1, k), t = tvals, y = ytest), df_train)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = NoLimits.CVSpec(
        dm, [findall(!=(1), df.ID)], [findall(==(1), df.ID)], :id, 1
    )
    res = fit_cv(
        cv, NoLimits.Laplace();
        unseen_re_mode = :montecarlo, n_mc_samples = 20_000,
        rng = MersenneTwister(291), store_results = true
    )

    θ = NoLimits.get_params(res.fold_results[1].fit_result; scale = :untransformed)
    Σ = ones(k, k) .+ θ.σ^2 .* I(k)
    joint = logpdf(MvNormal(fill(θ.a, k), Symmetric(Σ)), ytest)
    per_obs = sum(logpdf(Normal(θ.a, sqrt(1.0 + θ.σ^2)), ytest[i]) for i in 1:k)

    @test abs(joint - per_obs) > 5.0                       # the two really differ here
    @test isapprox(res.mean_test_loglikelihood, joint; atol = 0.5)
    # Row column keeps the joint on the first row, zeros elsewhere, so sums still work.
    @test isapprox(sum(res.obs_scores[!, :loglikelihood]), joint; atol = 0.5)
    @test count(!=(0.0), res.obs_scores[!, :loglikelihood]) == 1
    # The score of a new individual does not rest on the draws from the prior.
    few = fit_cv(cv, NoLimits.Laplace(); unseen_re_mode = :montecarlo, n_mc_samples = 2, rng = MersenneTwister(291))
    @test few.mean_test_loglikelihood == res.mean_test_loglikelihood
    @test isapprox(few.mean_test_loglikelihood, joint; atol = 0.2)

    # #333: the reported Monte Carlo loss is the AVERAGE over draws. `_spawn_child_rngs`
    # takes the first seed from the same position regardless of how many are requested,
    # so draw 1 is shared between the two runs below; the loss column used to copy draw 1
    # and was therefore identical.
    sq_loss(d, y) = (y - mean(d))^2
    kw = (; unseen_re_mode = :montecarlo, loss = sq_loss)
    r1 = fit_cv(cv, NoLimits.Laplace(); kw..., n_mc_samples = 1, rng = MersenneTwister(291))
    r8 = fit_cv(cv, NoLimits.Laplace(); kw..., n_mc_samples = 8, rng = MersenneTwister(291))
    @test "loss" ∈ names(r8.obs_scores)
    @test all(isfinite, r8.obs_scores[!, :loss])
    @test r1.obs_scores[1, :loss] != r8.obs_scores[1, :loss]
end

@testset "fit_cv accessors" begin
    model = _make_mle_model()
    df = _make_df()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 2; kind = :id, rng = MersenneTwister(80))
    res = fit_cv(cv, NoLimits.MLE(); rng = MersenneTwister(80))

    @test get_spec(res) === res.spec
    @test get_fold_results(res) === res.fold_results
    @test get_obs_scores(res) === res.obs_scores
    # Per-observation summary is the aggregate over scored rows, not a mean of fold
    # totals (which weights a small fold like a large one, #226).
    @test get_n_scored_obs(res) == nrow(res.obs_scores)
    @test isapprox(
        get_mean_obs_loglikelihood(res),
        sum(res.obs_scores[!, :loglikelihood]) / nrow(res.obs_scores); atol = 1.0e-10
    )
end

# The observation-fold test scores must carry the HMM filter through the training
# observations that precede them; scoring them as sequence starts is wrong (#226).
@testset "fit_cv observation-wise + HMM: held-out rows keep their filter history" begin
    model = @Model begin
        @fixedEffects begin
            dummy = RealNumber(0.0)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ DiscreteTimeDiscreteStatesHMM(
                [0.9 0.1; 0.1 0.9],
                (Categorical([1.0, 0.0]), Categorical([0.0, 1.0])),
                Categorical([0.5, 0.5])
            )
        end
    end
    # Observations reveal the hidden state exactly, so the predictive density of each
    # row given its history is known in closed form: 0.5, then 0.9 (stay), then 0.1 (move).
    df = DataFrame(
        ID = repeat(1:3, inner = 3),
        t = repeat([0.0, 1.0, 2.0], 3),
        y = repeat([1, 1, 2], 3)
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 3; kind = :observation, rng = MersenneTwister(90))
    res = fit_cv(cv, NoLimits.MLE(; optim_kwargs = (; iterations = 1)))

    # Each row is held out exactly once, and the likelihood does not depend on `dummy`,
    # so the scores must add up to the full-data loglikelihood.
    expected = 3 * (log(0.5) + log(0.9) + log(0.1))
    @test nrow(res.obs_scores) == nrow(df)
    @test isapprox(sum(res.obs_scores[!, :loglikelihood]), expected; atol = 1.0e-8)
    # Predictive means given the same history: 1.5 at the start, then 1.1 after y = 1.
    @test res.obs_scores[!, :predicted_mean] ≈ [t == 0.0 ? 1.5 : 1.1 for t in res.obs_scores[!, :time]]

    # Training keeps the held-out rows with their outcome missing, so the filter steps
    # through them instead of joining the remaining rows.
    rows = sort(unique(vcat(cv.train_rows[1], cv.test_rows[1])))
    dm_train = NoLimits._cv_train_dm(cv, 1, rows)
    y_train = NoLimits.get_df(dm_train)[!, :y]
    @test length(y_train) == nrow(df)
    @test count(ismissing, y_train) == length(setdiff(cv.test_rows[1], cv.train_rows[1]))
end

@testset "fit_cv observation-wise: rows that cannot be deleted from the training data" begin
    # An observed-state chain built in a helper: the gaps must stay gaps, also where the formulas
    # reject the declared start value and the type of the outcome is unknown.
    chain_model(p0) = @Model begin
        @helpers begin
            chain(P) = DiscreteTimeObservedStatesMarkovModel(P, Categorical([0.6, 0.4]))
        end
        @fixedEffects begin
            p = RealNumber(p0)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ chain([p 1 - p; 0.2 0.8])
        end
    end
    y = [1, 1, 2, 2, 1, 2]
    df = DataFrame(ID = fill(1, 6), t = 0.0:5.0, y = y)
    P = [0.7 0.3; 0.2 0.8]
    expected = log(([0.6, 0.4]' * P)[y[1]]) + log((P^2)[y[1], y[3]]) + log((P^3)[y[3], y[6]])
    for (p0, markov) in ((0.7, true), (2.0, missing))
        dm = DataModel(chain_model(p0), df; primary_id = :ID, time_col = :t)
        @test NoLimits._cv_has_markov_outcome(dm) === markov
        cv = CVSpec(dm, [[1, 3, 6]], [[2, 4, 5]], :observation, 1)
        dm_train = NoLimits._cv_train_dm(cv, 1, collect(1:6))
        @test NoLimits.loglikelihood(dm_train, ComponentArray(p = 0.7), ComponentArray()) ≈ expected
    end

    # Such a chain whose outcome is also read as a covariate: its rows can neither be masked nor deleted.
    model = @Model begin
        @helpers begin
            chain(P) = DiscreteTimeObservedStatesMarkovModel(P, Categorical([0.6, 0.4]))
        end
        @fixedEffects begin
            p = RealNumber(2.0)
        end
        @covariates begin
            t = Covariate()
            v = CovariateVector([:y])
        end
        @formulas begin
            y ~ chain([p 1 - p; 0.2 0.8])
            z ~ Normal(v.y, 1.0)
        end
    end
    dm = DataModel(model, DataFrames.transform(df, :y => ByRow(float) => :z); primary_id = :ID, time_col = :t)
    @test_throws "a copy of the column" NoLimits._cv_train_dm(CVSpec(dm, [[1, 3, 6]], [[2, 4, 5]], :observation, 1), 1, collect(1:6))

    # A differential equation starts at the first row before t0, so that row stays; an
    # individual without a training row stays out.
    df_ode = DataFrame(ID = [1, 1, 1, 2], t = [-1.0, 0.0, 1.0, 0.0], y = [0.9, 0.8, 0.7, 1.0])
    dm = DataModel(fx_ode_model(), df_ode; primary_id = :ID, time_col = :t, t0 = 0.0)
    cv = CVSpec(dm, [[2, 3]], [[1, 4]], :observation, 1)
    d = NoLimits.get_df(NoLimits._cv_train_dm(cv, 1, collect(1:4)))
    @test d.t == [-1.0, 0.0, 1.0]
    @test ismissing.(d.y) == [true, false, false]

    # An outcome that is also read as a covariate cannot be masked: its rows are deleted, but not
    # one at which the integration starts.
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.3)
        end
        @covariates begin
            t = Covariate()
            m = CovariateVector([:marker])
        end
        @DifferentialEquation begin
            D(x) ~ -k * x
        end
        @initialDE begin
            x = 1.0
        end
        @formulas begin
            marker ~ Normal(x(t), 0.2)
            effect ~ Normal(m.marker, 0.3)
        end
    end
    function markers_in_training(t)
        df = DataFrame(ID = 1, t = t, marker = [1.0, 0.7, 0.5], effect = [0.9, 0.8, 0.4])
        dm = DataModel(model, df; primary_id = :ID, time_col = :t)
        cv = CVSpec(dm, [[2, 3]], [[1]], :observation, 1)
        return NoLimits.get_df(NoLimits._cv_train_dm(cv, 1, [1, 2, 3])).marker
    end
    @test markers_in_training([0.0, 1.0, 2.0]) == [0.7, 0.5]
    @test_throws "a copy of the column" markers_in_training([-1.0, 1.0, 2.0])

    # A constant covariate recorded on one row only.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            w = ConstantCovariate()
        end
        @formulas begin
            y ~ Normal(a + w, 1.0)
        end
    end
    df = DataFrame(ID = [1, 1, 1], t = 0.0:2.0, w = [2.0, missing, missing], y = [3.0, 3.1, 2.9])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cv = CVSpec(dm, [[2, 3]], [[1]], :observation, 1)
    res = fit_cv(cv, NoLimits.MLE(; optim_kwargs = (; iterations = 5)))
    @test res.obs_scores.loglikelihood ≈ [logpdf(Normal(3.0, 1.0), 3.0)] atol = 1.0e-6
end

@testset "fit_cv constants_re: every method uses it or stops with an error" begin
    dm = DataModel(_make_re_model(), _make_df(); primary_id = :ID, time_col = :t)
    kw = (; constants_re = (; η = Dict(1 => 0.5)))
    check(m) = NoLimits._check_fit_kwargs(dm, m, (), kw)
    for m in (
            NoLimits.Laplace(), NoLimits.FOCEI(), NoLimits.GHQuadrature(), NoLimits.SAEM(), NoLimits.SAEMMAP(), NoLimits.MCEM(),
            NoLimits.MCEMMAP(), NoLimits.VEM(), NoLimits.BayesVEM(), NoLimits.MCMC(), NoLimits.HMMEM(), NoLimits.MiniBatch(NoLimits.SAEM(); schedule = 2),
        )
        @test check(m) === nothing
    end
    cv = cross_validate(dm, 2; rng = MersenneTwister(3))
    for m in (NoLimits.Pooled(), NoLimits.PooledMap(), NoLimits.MLE(), NoLimits.MAP(), NoLimits.VI(), (NoLimits.Pooled(), NoLimits.Laplace()))
        @test_throws r"does not support `constants_re`" fit_cv(cv, m; kw...)
    end

    hmm = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.0)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ DiscreteTimeDiscreteStatesHMM([0.9 0.1; 0.1 0.9], (Normal(μ + η, σ), Normal(3.0 + η, σ)), Categorical([0.5, 0.5]))
        end
    end
    dmh = DataModel(hmm, _make_df(); primary_id = :ID, time_col = :t)
    m = NoLimits.HMMEM(; saem = NoLimits.SAEM(; maxiters = 3, progress = false), mcem = NoLimits.MCEM(; maxiters = 2, progress = false))
    res = fit_cv(cross_validate(dmh, 2; rng = MersenneTwister(3)), m; store_results = true, kw...)
    trained = [fr.fit_result for fr in res.fold_results if haskey(NoLimits.get_fit_kwargs(fr.fit_result).constants_re.η, 1)]
    @test length(trained) == 1 && only(trained) |> NoLimits.get_fit_kwargs |> k -> k.constants_re.η[1] == 0.5
end

@testset "fit_cv with Multistart: each fold scores the best start of its training data" begin
    dm = DataModel(_make_re_model(), _make_df(); primary_id = :ID, time_col = :t)
    cv = cross_validate(dm, 2; rng = MersenneTwister(3))
    ms = NoLimits.Multistart(;
        dists = (; a = Normal(1.0, 2.0)), n_draws_used = 3, rng = MersenneTwister(5), progress = false
    )
    m = NoLimits.Laplace()
    kw = (; constants_re = (; η = Dict(1 => 0.5)))
    res = fit_cv(ms, cv, m; store_results = true, kw...)
    fr = res.fold_results[1]
    @test fr.fit_result isa NoLimits.MultistartFitResult

    train = DataModel(_make_re_model(), _make_df()[cv.train_rows[1], :]; primary_id = :ID, time_col = :t)
    fold_kw = 1 in _make_df().ID[cv.train_rows[1]] ? kw : (;)
    starts = NoLimits.get_multistart_starts(fr.fit_result)
    @test length(starts) == 3
    objs = [NoLimits.get_objective(fit_model(train, m; theta_0_untransformed = s, fold_kw...)) for s in starts]
    @test NoLimits.get_objective(fr.fit_result) ≈ minimum(objs) rtol = 1.0e-6
    pins = [NoLimits.get_fit_kwargs(r.fit_result).constants_re.η for r in res.fold_results]
    @test count(p -> get(p, 1, nothing) == 0.5, pins) == 1   # level 1 trains in one of the two folds

    # the user's rng object is not advanced, threaded folds give the same scores
    again = fit_cv(ms, cv, m; fold_serialization = EnsembleThreads(), kw...)
    @test get_obs_scores(again).loglikelihood ≈ get_obs_scores(res).loglikelihood

    @test_throws ArgumentError fit_cv(ms, cv, NoLimits.MCMC())
    @test_throws ArgumentError fit_cv(ms, cv, m; penalty = (; a = :cv))
end

@testset "constants_re validation: unknown RE names and non-finite values" begin
    dm = DataModel(_make_re_model(), _make_df(); primary_id = :ID, time_col = :t)
    @test_throws ErrorException NoLimits._normalize_constants_re(dm, (; zz = Dict(1 => 0.0)))
    @test_throws ErrorException NoLimits._normalize_constants_re(dm, (; η = Dict(1 => NaN)))
    @test_throws ErrorException NoLimits._normalize_constants_re(dm, (; η = Dict(1 => Inf)))
    @test NoLimits._normalize_constants_re(dm, (; η = Dict(1 => 0.5))).η[1] == 0.5
end

# Pinned levels a fold's training rows lack are dropped for that fold, not an error.
@testset "fit_cv constants_re with levels absent from a training fold" begin
    dm = DataModel(_make_re_model(), _make_df(); primary_id = :ID, time_col = :t)
    cv = cross_validate(dm, 3; rng = MersenneTwister(3))
    res = fit_cv(
        cv, NoLimits.Laplace(; optim_kwargs = (; maxiters = 10));
        constants_re = (; η = Dict(1 => 0.5))
    )
    @test nrow(res.obs_scores) == 18
    @test all(isfinite, res.obs_scores[!, :loglikelihood])
    # The held-out pinned individual is scored at its pinned value, not the prior mean.
    for kw in ((;), (; unseen_re_mode = :montecarlo, n_mc_samples = 3))
        r = fit_cv(
            cv, NoLimits.Laplace(; optim_kwargs = (; maxiters = 10));
            constants_re = (; η = Dict(1 => 0.5)), store_results = true, kw...
        )
        os = r.obs_scores[r.obs_scores.individual .== 1, :]
        θ = NoLimits.get_params(r.fold_results[only(unique(os.fold))].fit_result; scale = :untransformed)
        @test nrow(os) == 3
        @test all(≈(θ.a + 0.5; atol = 1.0e-10), os.predicted_mean)
    end
    @test_throws ErrorException fit_cv(
        cv, NoLimits.Laplace(); constants_re = (; η = Dict(99 => 0.5))
    )
end

# Unseen occasion-level REs need one prior value (or draw) per level of the test
# individual, not the level count of the first training individual.
@testset "fit_cv unseen individuals with several occasion levels" begin
    rows = NamedTuple[]
    for i in 1:8
        for o in 1:(i <= 6 ? 2 : 3), k in 1:2
            push!(rows, (ID = i, SITE = "o$(i)_$(o)", t = Float64(2(o - 1) + k), y = 1.0 + 0.3 * randn(MersenneTwister(10i + o + k))))
        end
    end
    df = DataFrame(rows)
    dm = DataModel(fx_mg_model(), df; primary_id = :ID, time_col = :t)
    cv = cross_validate(dm, 4; rng = MersenneTwister(11))
    m = NoLimits.Laplace(; optim_kwargs = (; maxiters = 15))
    for kw in ((;), (; unseen_re_mode = :montecarlo, n_mc_samples = 5))
        res = fit_cv(cv, m; kw...)
        @test nrow(res.obs_scores) == nrow(df)
        @test all(isfinite, [fr.test_loglikelihood for fr in res.fold_results])
    end

    # Shared SITE labels: a held-out individual visiting a subset or a permutation of the
    # trained sites keeps each site's training EBE, level by level.
    rows = NamedTuple[]
    for i in 1:8
        sites = i == 4 ? ["B", "C"] : i == 7 ? ["C", "A", "B"] : ["A", "B", "C"]
        for (o, s) in enumerate(sites), k in 1:2
            push!(rows, (ID = i, SITE = s, t = Float64(2(o - 1) + k), y = 1.0 + (s == "A" ? 0.6 : s == "B" ? -0.5 : 0.2) + 0.2 * randn(MersenneTwister(10i + o + k))))
        end
    end
    df = DataFrame(rows)
    dm = DataModel(fx_mg_model(), df; primary_id = :ID, time_col = :t)
    test_rows = findall(in((4, 7)), df.ID)
    train_rows = setdiff(1:nrow(df), test_rows)
    res = fit_cv(CVSpec(dm, [train_rows], [test_rows], :id, 1), NoLimits.Laplace(); store_results = true)
    fit_f = res.fold_results[1].fit_result
    θ = NoLimits.get_params(fit_f; scale = :untransformed)
    dm_train = DataModel(fx_mg_model(), df[train_rows, :]; primary_id = :ID, time_col = :t)
    re_site = get_random_effects(dm_train, fit_f)[:η_site]
    ebe = Dict(string(re_site[r, 1]) => re_site[r, end] for r in 1:nrow(re_site))
    os = res.obs_scores
    expected = [θ.a + ebe[only(df.SITE[(df.ID .== os.individual[r]) .& (df.t .== os.time[r])])] for r in 1:nrow(os)]
    @test nrow(os) == length(test_rows)
    @test os.predicted_mean ≈ expected atol = 1.0e-6

    # With :montecarlo a new person at trained sites is scored by the integral over the person effect alone,
    # not by the mean over the draws.
    mc = fit_cv(
        CVSpec(dm, [train_rows], [test_rows], :id, 1), NoLimits.Laplace(); unseen_re_mode = :montecarlo, n_mc_samples = 2
    )
    exact = sum((4, 7)) do i
        r = findall(==(i), df.ID)
        logpdf(MvNormal([θ.a + ebe[s] for s in df.SITE[r]], θ.σ^2 * I(length(r)) + ones(length(r), length(r))), df.y[r])
    end
    @test sum(mc.obs_scores.loglikelihood) ≈ exact atol = 0.3      # 4 standard errors
    # A new site that both persons share is integrated with the draws, and a warning says so.
    df.SITE[(df.SITE .== "C") .& in((4, 7)).(df.ID)] .= "D"
    dm_d = DataModel(fx_mg_model(), df; primary_id = :ID, time_col = :t)
    @test_logs (:warn, r"2 of 2 test individuals are integrated with the 2 draws only") match_mode = :any fit_cv(
        CVSpec(dm_d, [train_rows], [test_rows], :id, 1), NoLimits.Laplace(); unseen_re_mode = :montecarlo, n_mc_samples = 2
    )
end

# An individual whose ODE solve fails scores -Inf instead of leaving the fold.
@testset "fit_cv failed solves score -Inf" begin
    dm = fx_ode_dm()
    out = NoLimits._cv_failed_obs(dm, 1, (d, y) -> 0.0, nothing)
    @test nrow(out) == length(NoLimits.get_obs_rows(NoLimits.get_row_groups(dm))[1])
    @test all(==(-Inf), out[!, :loglikelihood])
    @test all(isnan, out[!, :loss])

    # A numeric error of the formulas (here Normal with σ < 0) is scored like a failed
    # solve: -Inf rows on the plug-in path, an empty frame (zero-probability draw) on the
    # Monte Carlo path.
    dm_re = DataModel(_make_re_model(), _make_df(); primary_id = :ID, time_col = :t)
    cache = NoLimits.build_ll_cache(dm_re)
    θbad = ComponentArray(a = 1.0, σ = -1.0)
    η = ComponentArray(η = 0.0)
    out = NoLimits._eval_individual_obs(dm_re, 1, θbad, η, cache, nothing; score_failed = true)
    @test nrow(out) == 3
    @test all(==(-Inf), out[!, :loglikelihood])
    @test isempty(NoLimits._eval_individual_obs(dm_re, 1, θbad, η, cache, nothing))
end

# Zero-weight individuals are out of the objective and must not enter the EBE SD.
@testset "compute_shrinkage skips zero-weight levels" begin
    df = DataFrame(
        ID = repeat(1:12, inner = 3), t = repeat([0.0, 1.0, 2.0], 12),
        y = 1.0 .+ repeat(randn(MersenneTwister(5), 12), inner = 3) .+ 0.3 .* randn(MersenneTwister(6), 36)
    )
    df.w = [i <= 6 ? 0.0 : 1.0 for i in df.ID]
    dm = DataModel(_make_re_model(), df; primary_id = :ID, time_col = :t, weights = :w)
    r = fit_model(dm, NoLimits.Laplace())
    _, lv, vals = NoLimits._re_level_values(dm, r, :η)
    sh = NoLimits.compute_shrinkage(r).η
    @test sh.eta_std ≈ std(vals[lv .> 6])
    @test sh.shrinkage ≈ 1 - std(vals[lv .> 6])
end

# A test fold of zero-weight individuals is skipped; a training fold without positive
# weight raises an error that names the fold.
@testset "fit_cv folds without positive weight" begin
    df = _make_df()
    df.w = [i <= 2 ? 0.0 : 1.0 for i in df.ID]
    dm = DataModel(_make_re_model(), df; primary_id = :ID, time_col = :t, weights = :w)
    zero_rows = findall(<=(2), df.ID)
    rest = setdiff(1:nrow(df), zero_rows)
    res = fit_cv(CVSpec(dm, [rest], [zero_rows], :id, 1), NoLimits.Laplace())
    @test isnan(res.fold_results[1].test_loglikelihood)
    @test nrow(res.obs_scores) == 0
    # the score of a new individual does not depend on its weight, also when that is 0
    mixed = findall(in((2, 3)), df.ID)
    spec = CVSpec(dm, [setdiff(1:nrow(df), mixed)], [mixed], :id, 1)
    scores = fit_cv(spec, NoLimits.Laplace(); unseen_re_mode = :montecarlo, n_mc_samples = 2).obs_scores
    @test all(isfinite, scores.loglikelihood)
    @test_throws ArgumentError fit_cv(CVSpec(dm, [zero_rows], [rest], :id, 1), NoLimits.Laplace())
end

# A fold without any observed outcome keeps a NaN total; the others still aggregate.
@testset "fit_cv fold with nothing to score" begin
    df = DataFrame(
        ID = repeat(1:4, inner = 3), t = repeat([0.0, 1.0, 2.0], 4),
        y = Union{Missing, Float64}[1.0, 1.1, 0.9, 1.2, 0.8, 1.0, missing, missing, missing, 0.9, 1.3, 1.0]
    )
    dm = DataModel(_make_mle_model(), df; primary_id = :ID, time_col = :t)
    res = fit_cv(cross_validate(dm, 4; rng = MersenneTwister(1)), NoLimits.MLE())
    @test nrow(res.obs_scores) == 9
    @test eltype(res.obs_scores[!, :loglikelihood]) == Float64
    @test count(fr -> isnan(fr.test_loglikelihood), res.fold_results) == 1
    @test isfinite(res.mean_test_loglikelihood)
end

@testset "fit_cv scores impossible held-out observations as -Inf (#249)" begin
    # A model that rules an observation out must lose, not win: the non-HMM scorer used
    # to map -Inf to NaN, which aggregation dropped, making the fit look perfect.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            p = 0.0 * a
            y ~ Bernoulli(p)
        end
    end
    df = DataFrame(
        ID = repeat(1:4, inner = 2), t = repeat([0.0, 1.0], 4),
        y = [0, 0, 0, 0, 0, 1, 0, 0]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cv = cross_validate(dm, 2; kind = :id, rng = MersenneTwister(1))
    res = fit_cv(cv, NoLimits.MLE(; optim_kwargs = (; maxiters = 1)); rng = MersenneTwister(2))

    lls = res.obs_scores[!, :loglikelihood]
    @test !any(isnan, lls)
    @test count(==(-Inf), lls) == 1
    @test length(lls) == 8
    @test res.n_scored_obs == 8
    @test res.mean_obs_loglikelihood == -Inf
    @test any(==(-Inf), [fr.test_loglikelihood for fr in res.fold_results])

    # Losses specific to the model's outcome family pass the up-front loss check.
    @test NoLimits._validate_cv_loss(cv, (d, y) -> (y - d.p)^2) === nothing
    @test NoLimits._validate_cv_loss(cv, (d::Bernoulli, y) -> (y - mean(d))^2) === nothing
    @test_throws ErrorException NoLimits._validate_cv_loss(cv, d -> 0.0)

    # ODE models are probed with their own first outcome distribution and observation
    # (x1(0) = 1, σ = 0.4 at the initial values), not with Normal(0, 1).
    dm_ode = fx_ode_dm()
    d, y = NoLimits._cv_loss_probe(dm_ode)
    @test y == 0.9
    @test mean(d) ≈ 1.0
    @test std(d) ≈ 0.4
    cv_ode = cross_validate(dm_ode, 2; kind = :id, rng = MersenneTwister(1))
    @test NoLimits._validate_cv_loss(cv_ode, (d, y) -> (y - d.μ)^2 / d.σ) === nothing
    @test_throws ErrorException NoLimits._validate_cv_loss(cv_ode, d -> 0.0)
    @test_throws ErrorException NoLimits._validate_cv_loss(cv_ode, (d::Poisson, y) -> 0.0)
end

# Observation folds hide a held-out outcome but keep its row as a knot of the dynamic
# covariate the scoring model interpolates.
@testset "fit_cv observation-wise + dynamic covariate: training keeps held-out covariate rows" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            σ = RealNumber(0.5, scale = :log)
            ω = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            u = DynamicCovariate()
        end
        @randomEffects begin
            κ = RandomEffect(Normal(0.0, ω); column = :OCC)
        end
        @formulas begin
            y ~ Normal(a + u(t) + κ, σ)
        end
    end
    κ_true = [0.6, -0.9, 0.3, 1.0, -0.5, 0.8]
    u = repeat([0.0, 2.0, -1.0], 6)
    df = DataFrame(
        ID = repeat(1:3, inner = 6), OCC = ["s$(i)_$(o)" for i in 1:3 for o in 1:2 for _ in 1:3],
        t = repeat(0.0:5.0, 3), u = u,
        y = 0.5 .+ u .+ repeat(κ_true, inner = 3) .+ 0.2 .* randn(MersenneTwister(4), 18)
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t, t0 = 0.0)
    method = NoLimits.Laplace(; optim_kwargs = (; maxiters = 30))
    cv = cross_validate(dm, 3; kind = :observation, rng = MersenneTwister(5))
    rows = sort(unique(vcat(cv.train_rows[1], cv.test_rows[1])))
    df_train = NoLimits.get_df(NoLimits._cv_train_dm(cv, 1, rows))
    @test nrow(df_train) == length(rows)
    @test df_train.u == df.u[rows]
    @test count(ismissing, df_train.y) == length(setdiff(cv.test_rows[1], cv.train_rows[1]))
    res = fit_cv(cv, method)
    @test nrow(res.obs_scores) == nrow(df)
    @test all(isfinite, res.obs_scores[!, :loglikelihood])

    # A level whose rows are all held out has no training data and stays unseen, as it
    # would had its rows been dropped: :montecarlo integrates it over the prior.
    test_rows = findall(==("s1_2"), df.OCC)
    train_rows = setdiff(1:nrow(df), test_rows)
    cv1 = CVSpec(dm, [train_rows], [test_rows], :observation, 1)
    all_rows = collect(1:nrow(df))
    held = NoLimits._cv_masked_rows(cv1, 1, all_rows)
    lv = NoLimits._cv_trained_levels(NoLimits._cv_train_dm(cv1, 1, all_rows), (:κ,), held)
    lv_rows = NoLimits._cv_trained_levels(NoLimits._rebuild_dm(dm, train_rows), (:κ,))
    @test !haskey(lv, (:κ, "s1_2"))
    @test Set(keys(lv)) == Set(keys(lv_rows))
    r = fit_cv(cv1, method; unseen_re_mode = :montecarlo, n_mc_samples = 4000, store_results = true)
    θ = NoLimits.get_params(r.fold_results[1].fit_result; scale = :untransformed)
    os = r.obs_scores
    @test sort(os.time) == df.t[test_rows]
    exact = logpdf(
        MvNormal(θ.a .+ u[test_rows], θ.σ^2 * I(3) + θ.ω^2 * ones(3, 3)),
        df.y[test_rows]
    )
    # Plugging in the prior mode instead would give about -45 here.
    @test sum(os.loglikelihood) ≈ exact atol = 0.5
end

# t0 = nothing lets every fold re-derive the integration start from its own rows, so an
# observation split would fit and score with different initial-condition times (#304).
@testset "cross_validate observation-wise: ODE with t0 = nothing is refused" begin
    dm = DataModel(
        fx_ode_model(), fx_ode_df(); primary_id = :ID, time_col = :t, t0 = nothing
    )
    @test_throws ErrorException cross_validate(dm, 2; kind = :observation)
    @test cross_validate(dm, 2; kind = :id) isa CVSpec
end

@testset "Laplace conditional draws stay in the support of bounded REs (#574)" begin
    m = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.0)
            ω = RealNumber(0.8, scale = :log)
            σ = RealNumber(1.0, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            κ = RandomEffect(LogNormal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(log(κ) + 0.2 * t, σ)
        end
    end
    df = DataFrame(ID = repeat(1:10, inner = 3), t = repeat([0.0, 1.0, 2.0], 10), y = zeros(30))
    df = select(simulate_data(DataModel(m, df; primary_id = :ID, time_col = :t); rng = Xoshiro(2)), :ID, :t, :y)
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace())
    # Unrestricted, about 2 % of these draws were <= 0.
    s = sample_random_effects(dm, res; n_samples = 500, rng = Xoshiro(1))
    @test all(>(0), s.κ[!, end])
    # Log-normal effects are drawn around their mode too. The model is Gaussian in log(κ).
    c = NoLimits._marginal_is(dm, res)
    @test all(b -> length(b.parts) == 1, c.batches)
    θ = NoLimits.get_params(res; scale = :untransformed)
    exact = sum(1:10) do i
        logpdf(MvNormal(θ.μ .+ 0.2 .* (0:2), θ.σ^2 * I(3) + θ.ω^2 * ones(3, 3)), df.y[df.ID .== i])
    end
    @test abs(NoLimits._marginal_value(c) - exact) < 4 * NoLimits._marginal_se(c)
    spec = cross_validate(dm, 3; kind = :observation, rng = Xoshiro(1))
    cv = fit_cv(spec, NoLimits.Laplace(); seen_re_mode = :conditional, n_mc_samples = 300, rng = Xoshiro(5))
    @test isfinite(sum(get_obs_scores(cv)[!, :loglikelihood]))
end

@testset "fit_cv reports training fits that did not converge" begin
    folds = cross_validate(fx_nore_dm(), 2; kind = :id, rng = Xoshiro(1))
    quick = NoLimits.MLE(; optim_kwargs = (; maxiters = 1))
    res = @test_logs (:warn, r"did not converge in 2 of 2 folds") match_mode = :any fit_cv(folds, quick)
    @test all(fr -> fr.converged === false, NoLimits.get_fold_results(res))
end

@testset "fit_cv with a chain of methods" begin
    folds = cross_validate(fx_re_dm(), 2; kind = :id, rng = Xoshiro(1))
    pooled, laplace = NoLimits.Pooled(; optim_kwargs = (; maxiters = 2)), NoLimits.Laplace(; optim_kwargs = (; maxiters = 2))
    res = fit_cv(folds, (pooled, laplace); store_results = true)
    @test all(fr -> length(NoLimits.get_notes(fr.fit_result).method_chain.stages) == 2, NoLimits.get_fold_results(res))
    @test get_obs_scores(fit_cv(folds, (laplace,))) == get_obs_scores(fit_cv(folds, laplace))
end
