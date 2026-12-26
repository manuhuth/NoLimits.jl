using Test
using NoLimits
using CairoMakie
import AlgebraOfGraphics  # the plotting extension needs Makie AND AlgebraOfGraphics
using DataFrames
using Distributions
using LinearAlgebra
using Random
import Turing   # MCMC/VI need the Turing extension loaded (#36)

# Note: "residual plots basic API (FitResult + DataModel + cache)"
# has been moved to integration_plotting.jl (shared fixtures).

@testset "residual plots support multiple observables" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.3)
            c = RealNumber(-0.2)
            σ = RealNumber(0.2, scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @formulas begin
            y_cont ~ Normal(a + b * z, σ)
            p = logistic(c + z)
            y_bin ~ Bernoulli(p)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], z = [0.2, -0.1, 0.3, 0.0],
        y_cont = [0.1, 0.0, 0.2, 0.1], y_bin = [1, 0, 1, 0]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))

    rdf = get_residuals(res; residuals = [:pit, :raw], randomize_discrete = false)
    @test nrow(rdf) == 2 * nrow(df)
    @test Set(rdf.observable) == Set([:y_cont, :y_bin])
    @test plot_residual_distribution(res; residual = :pit) !== nothing
    @test plot_residual_pit(res; show_hist = false, show_kde = true, show_qq = false) !==
        nothing

    # VPC with two observables: one axis each, one shared legend
    vpc_axes(fig) = [a for a in fig.content if a isa CairoMakie.Axis]
    fig_vpc = plot_vpc(res; n_simulations = 2, n_bins = 2)
    @test length(vpc_axes(fig_vpc)) == 2
    @test count(c -> c isa CairoMakie.Legend, fig_vpc.content) == 1
    @test_throws r"return_panel requires a single observable" plot_vpc(
        res; n_simulations = 2, n_bins = 2, return_panel = true
    )
    ext = Base.get_extension(NoLimits, :NoLimitsMakieExt)
    @test plot_vpc(res; n_simulations = 2, n_bins = 2, observables = :y_cont, return_panel = true) isa
        ext.AoGPanel
    # plot_data selects the outcome (#429)
    scatter_y(fig) = [
        p[2] for a in fig.content if a isa CairoMakie.Axis
            for pl in a.scene.plots if pl isa CairoMakie.Scatter for p in CairoMakie.Makie.to_value(pl[1])
    ]
    @test sort(unique(scatter_y(plot_data(res; observable = :y_bin)))) == [0.0, 1.0]
    @test sort(scatter_y(plot_data(dm; observable = :y_cont))) ≈ sort(Float32.(df.y_cont))
    @test_throws r"Observable zz not found" plot_data(dm; observable = :zz)
end

@testset "residuals with constants_re inherited from fit result" begin
    res = fx_constre_laplace()

    @test nrow(get_residuals(res)) == nrow(fx_constre_df())
    @test plot_residuals(res) !== nothing
end

# Regression for #106: string-valued RE levels (Symbol keys in constants_re) broke
# every downstream consumer of a constants_re fit; new data lacking the level must
# ignore that constant rather than error.
@testset "constants_re with string levels: residuals and predict" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η + 0.2 * t, σ)
        end
    end
    df = DataFrame(
        ID = repeat(["id_001", "id_002", "id_003"], inner = 2),
        t = repeat([0.0, 1.0], outer = 3),
        y = [0.1, 0.3, 0.0, 0.25, 0.15, 0.35]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,));
        constants_re = (; η = (; id_001 = 0.6)),
        serialization = NoLimits.EnsembleSerial()
    )

    η_df = get_random_effects(res).η
    @test η_df[η_df.ID .== "id_001", :η_1][1] == 0.6
    @test nrow(get_residuals(res)) == nrow(df)

    df_wo = df[df.ID .!= "id_001", :]
    for mode in (:population, :ebe, :reestimate, :marginal)
        @test nrow(NoLimits.predict(res, df; re_mode = mode)) == nrow(df)
        # The pinned level is absent here — it must be ignored, not fatal.
        @test nrow(NoLimits.predict(res, df_wo; re_mode = mode)) == nrow(df_wo)
    end

    # Regression for #147: :population must apply the fit's own constants_re, not just
    # :ebe. Before the fix it fell back to the RE's prior mean (0.0) for id_001 instead
    # of the pinned 0.6, diverging from :ebe by exactly that offset.
    pop_df = NoLimits.predict(res, df; re_mode = :population)
    ebe_df = NoLimits.predict(res, df; re_mode = :ebe)
    # newdata also accepts any Tables.jl table (#259).
    @test NoLimits.predict(
        res, DataFrames.Tables.columntable(df); re_mode = :ebe
    ) == ebe_df
    @test isapprox(
        pop_df.prediction[pop_df.id .== "id_001"],
        ebe_df.prediction[ebe_df.id .== "id_001"]; atol = 1.0e-8
    )

    # Regression for #251: an explicit constants_re must beat the stored EBE in :ebe,
    # matching :population on the pinned level and leaving free levels on their EBE.
    ov = (; η = (; id_002 = 1.5))
    ebe_ov = NoLimits.predict(res, df; re_mode = :ebe, constants_re = ov)
    pop_ov = NoLimits.predict(res, df; re_mode = :population, constants_re = ov)
    # constants_re also accepts the dict spelling, nested levels included (#257).
    ebe_ov_d = NoLimits.predict(
        res, df; re_mode = :ebe, constants_re = Dict("η" => Dict("id_002" => 1.5))
    )
    @test collect(ebe_ov_d.prediction) == collect(ebe_ov.prediction)
    @test nrow(get_residuals(res; constants_re = Dict("η" => Dict("id_001" => 0.6)))) ==
        nrow(df)
    @test isapprox(
        ebe_ov.prediction[ebe_ov.id .== "id_002"],
        pop_ov.prediction[pop_ov.id .== "id_002"]; atol = 1.0e-8
    )
    @test isapprox(
        ebe_ov.prediction[ebe_ov.id .== "id_003"],
        ebe_df.prediction[ebe_df.id .== "id_003"]; atol = 1.0e-8
    )
end

@testset "residuals MCMC summary and draw-level outputs" begin
    res = fx_mcmc()                       # shared no-RE MCMC fit
    df = fx_nore_df()

    rdf = get_residuals(res; mcmc_draws = 5, mcmc_quantiles = [10, 90])
    @test nrow(rdf) == nrow(df)
    @test all(rdf.n_draws .== 5)
    @test all(ismissing.(rdf.draw))
    @test all(.!ismissing.(rdf.pit_qlo))
    @test all(.!ismissing.(rdf.pit_qhi))

    rdf_draw = get_residuals(
        res; mcmc_draws = 3, return_draw_level = true, residuals = [:pit]
    )
    @test nrow(rdf_draw) == 3 * nrow(df)
    @test all(rdf_draw.n_draws .== 3)
    @test all(.!ismissing.(rdf_draw.draw))
    @test plot_residual_qq(res; mcmc_draws = 3) !== nothing
end

# (DV, IPRED/PRED) scatter points of a GOF figure, ordered by DV.
function _gof_points(fig)
    pts = [
        (Float64(p[2]), Float64(p[1])) for ax in fig.content if ax isa CairoMakie.Makie.Axis
            for pl in ax.scene.plots if pl isa CairoMakie.Makie.Scatter for p in pl[1][]
    ]
    return sort(pts)
end

@testset "plot_dv_ipred on MCMC fits uses posterior-mean random effects" begin
    # IPRED was evaluated at one random posterior draw of the random effects
    res = fx_mcmc_re()
    rdf = get_residuals(res; residuals = [:raw])
    ref = sort(collect(zip(Float64.(rdf.y), Float64.(rdf.fitted))))
    p1 = _gof_points(plot_dv_ipred(res; rng = Xoshiro(11)))
    p2 = _gof_points(plot_dv_ipred(res; rng = Xoshiro(12)))
    @test length(p1) == length(ref)
    @test maximum(abs(a[2] - b[2]) for (a, b) in zip(p1, ref)) < 1.0e-4
    @test maximum(abs(a[2] - b[2]) for (a, b) in zip(p1, p2)) < 1.0e-4
    @test_throws ErrorException plot_dv_ipred(res; mcmc_draws = 0)
end

@testset "residuals VI summary and draw-level outputs" begin
    res = fx_vi()                         # shared no-RE VI fit
    df = fx_nore_df()

    rdf = get_residuals(res; mcmc_draws = 5, mcmc_quantiles = [10, 90])
    @test nrow(rdf) == nrow(df)
    @test all(rdf.n_draws .== 5)
    @test all(ismissing.(rdf.draw))
    @test all(.!ismissing.(rdf.pit_qlo))
    @test all(.!ismissing.(rdf.pit_qhi))

    rdf_draw = get_residuals(
        res; mcmc_draws = 5, return_draw_level = true, residuals = [:pit]
    )
    @test nrow(rdf_draw) == 5 * nrow(df)
    @test all(rdf_draw.n_draws .== 5)
    @test all(.!ismissing.(rdf_draw.draw))
    @test plot_residual_qq(res; mcmc_draws = 5) !== nothing
end

@testset "residual API validation errors" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.2, scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @formulas begin
            y ~ Normal(a + z, σ)
        end
    end
    df = DataFrame(ID = [1, 1], t = [0.0, 1.0], z = [0.1, 0.2], y = [0.1, 0.2])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test_throws ErrorException get_residuals(res; residuals = [:not_a_metric])
    @test_throws ErrorException plot_residuals(res; residual = :not_a_metric)
    @test_throws ErrorException get_residuals(res; x_axis_feature = :missing_feature)
    @test_throws ErrorException plot_residual_acf(res; max_lag = 0)
    @test_throws ErrorException get_residuals(res; mcmc_quantiles = [-5, 95])
end

@testset "fitted is missing when the outcome has no mean (F23)" begin
    # Distributions implements no mean for a censored LogNormal.
    r = NoLimits._compute_residual_metrics(
        censored(LogNormal(1.0, 0.8), 0.5, 5.0), 1.2, [:raw, :pearson], mean, false, 0,
        Xoshiro(1)
    )
    @test ismissing(r.fitted)
    @test ismissing(r.res_raw)
end

@testset "residual plots Poisson outcome" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            b = RealNumber(0.3)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @formulas begin
            λ = exp(a + b * z)
            y ~ Poisson(λ)
        end
    end
    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        z = [0.0, 0.4, 0.2, 0.6, 0.8, 1.0], y = [1, 2, 1, 2, 3, 4]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))

    rdf = get_residuals(res; residuals = [:pit, :raw, :pearson], randomize_discrete = true)
    @test nrow(rdf) == nrow(df)
    # randomized PIT draws come from `rng` (default fixed seed), not the global RNG (#371)
    Random.seed!(1)
    pit1 = get_residuals(res; residuals = [:pit]).pit
    Random.seed!(2)
    @test isequal(get_residuals(res; residuals = [:pit]).pit, pit1)
    pit_r = get_residuals(res; residuals = [:pit], rng = Xoshiro(9)).pit
    @test isequal(get_residuals(res; residuals = [:pit], rng = Xoshiro(9)).pit, pit_r)
    @test !isequal(pit_r, pit1)
    @test all(.!ismissing.(rdf.res_raw))
    @test all(.!ismissing.(rdf.res_pearson))
    @test plot_residual_distribution(res; residual = :pit) !== nothing
    @test plot_residuals(res; residual = :pearson) !== nothing
    @test plot_residual_pit(res; show_hist = true, show_kde = false, show_qq = true) !==
        nothing

    # censored outcomes at a bound are randomized like discrete ones (#429)
    dc = censored(Normal(0.0, 1.0); lower = -0.5, upper = 1.0)
    FL, FU = cdf(Normal(), -0.5), cdf(Normal(), 1.0)
    rng = Xoshiro(3)
    lo = [NoLimits._pit_from_dist(dc, -0.5; rng) for _ in 1:200]
    hi = [NoLimits._pit_from_dist(dc, 1.0; rng) for _ in 1:200]
    @test all(0 .<= lo .<= FL) && length(unique(lo)) == 200
    @test all(FU .<= hi .<= 1) && length(unique(hi)) == 200
    @test NoLimits._pit_from_dist(dc, -0.5; randomize_discrete = false) ≈ FL
    @test NoLimits._pit_from_dist(dc, 0.2; rng) ≈ cdf(Normal(), 0.2)
end

@testset "residuals use row-specific random effects for varying non-ODE groups" begin
    dm = fx_varyre_dm()
    cache = build_plot_cache(
        dm; constants_re = fx_varyre_constants_re(), cache_obs_dists = true
    )
    rdf = get_residuals(dm; cache = cache, cache_obs_dists = true, residuals = [:raw])
    sort!(rdf, :row)
    @test Float64.(rdf.fitted) ≈ [0.1, 0.4, 0.4, 0.1, 0.3]
    @test maximum(abs.(Float64.(rdf.res_raw))) < 1.0e-6
end

@testset "MCMC residuals apply HMM forward filtering" begin
    hmm_model = @Model begin
        @fixedEffects begin
            μ2 = RealNumber(3.0, prior = Normal(3.0, 0.5))
            σh = RealNumber(0.5, scale = :log, prior = LogNormal(-0.7, 0.3))
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ DiscreteTimeDiscreteStatesHMM(
                [0.8 0.2; 0.3 0.7],
                (Normal(0.0, σh), Normal(μ2, σh)), Categorical([0.6, 0.4])
            )
        end
    end
    df = DataFrame(ID = [1, 1, 1], t = [0.0, 1.0, 2.0], y = [3.1, 0.05, 2.9])
    dm = DataModel(hmm_model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.MCMC(;
            turing_kwargs = (n_samples = 30, n_adapt = 15, progress = false)
        )
    )

    dfres = get_residuals(
        res; residuals = [:logscore], mcmc_draws = 1,
        rng = Xoshiro(11), return_draw_level = true
    )

    # Replicate the single posterior draw the residual path selects with the
    # same rng, then forward-filter by hand.
    res_use = NoLimits._with_posterior_warmup(res, nothing)
    θd, ηd, _ = NoLimits._posterior_drawn_params(
        res_use, dm, NamedTuple(), NamedTuple(), 1, Xoshiro(11)
    )
    θ = θd[1]
    η_i = ηd[1][1]
    ind = get_individuals(dm)[1]
    rows = NoLimits.get_row_groups(dm).obs_rows[1]
    dists = [
        calculate_formulas_obs(
                hmm_model, θ, η_i, ind.const_cov,
                NoLimits._varying_at(dm, ind, j, rows[j])
            ).y for j in 1:3
    ]
    y = df.y
    post1 = posterior_hidden_states(dists[1], y[1])
    d2f = NoLimits._hmm_with_prior(dists[2], post1)
    post2 = posterior_hidden_states(d2f, y[2])
    d3f = NoLimits._hmm_with_prior(dists[3], post2)

    ls = sort(dfres, :obs_index).logscore
    @test ls[1] ≈ -logpdf(dists[1], y[1])
    @test ls[2] ≈ -logpdf(d2f, y[2])
    @test ls[3] ≈ -logpdf(d3f, y[3])
    # Guard that filtering actually matters for this data (keeps the test sharp).
    @test !(ls[2] ≈ -logpdf(dists[2], y[2]))
end

@testset "HMM logscore sum matches the conditional loglik (missing rows)" begin
    model = @Model begin
        @fixedEffects begin
            P = DiscreteTransitionMatrix([0.8 0.2; 0.3 0.7])
            π0 = ProbabilityVector([0.5, 0.5])
            μ = RealVector([-0.5, 1.5])
            σk = RealVector([0.7, 0.7]; scale = [:log, :log])
            ω = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (Normal(μ[1] + η, σk[1]), Normal(μ[2] + η, σk[2])),
                Categorical(π0)
            )
        end
    end

    rng = Xoshiro(20260812)
    P_true = [0.9 0.1; 0.2 0.8]
    rows = NamedTuple[]
    for id in 1:4
        η = 0.3 * randn(rng)
        miss = shuffle(rng, collect(2:8))[1:2]     # missing mid-sequence, never first
        s = rand(rng, Distributions.Categorical([0.7, 0.3]))
        for k in 1:8
            s = rand(rng, Distributions.Categorical(P_true[s, :]))
            y = k in miss ? missing : [-1.0, 2.0][s] + η + [0.5, 0.6][s] * randn(rng)
            push!(rows, (; ID = "id_$id", t = Float64(k), y = y))
        end
    end
    df = DataFrame(rows)
    @test count(ismissing, df.y) == 8

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 3,)))

    rdf = get_residuals(res; residuals = [:logscore])
    ls = sum(skipmissing(rdf.logscore))
    # logscore is the NEGATIVE filtered log predictive density, so its sum is the
    # conditional loglik at the EB modes with the sign flipped.
    @test isapprox(-ls, get_loglikelihood(res); atol = 1.0e-6)
    # Sharpness: unfiltered scoring would be a different number entirely.
    cache = build_plot_cache(res)
    θ = cache.params
    η_ind = cache.random_effects[1]
    ind = get_individuals(dm)[1]
    obs_rows = NoLimits.get_row_groups(dm).obs_rows[1]
    y1 = get_obs(get_series(ind)).y
    unfiltered = sum(
        logpdf(
                calculate_formulas_obs(
                    model, θ, η_ind, ind.const_cov,
                    NoLimits._varying_at(dm, ind, j, obs_rows[j])
                ).y, y1[j]
            )
            for j in eachindex(obs_rows) if y1[j] !== missing
    )
    ls1 = sum(skipmissing(rdf[rdf.individual_idx .== 1, :logscore]))
    @test !isapprox(-ls1, unfiltered; atol = 1.0e-3)
end

@testset "GOF and diagnostic plots (Laplace RE fit)" begin
    # Moved from coverage_gap_tests.jl (path coverage for GOF/diagnostic plots).
    dm = fx_fixre_dm()
    res = fx_fixre_laplace()

    @test plot_dv_pred(res) !== nothing
    @test plot_dv_ipred(res) !== nothing
    @test plot_wres_pred(res) !== nothing
    @test plot_shrinkage(res) !== nothing

    # PRED with a random effect that has several levels per individual (BoundsError
    # before) and a level fixed through the fit's constants_re (ignored before)
    res_v = fit_model(
        fx_varyre_dm(), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,));
        constants_re = (; η_year = (; B = 0.4))
    )
    # y = 0.1, 0.4, 0.4, 0.1, 0.3 at levels A, B, B, A, C; free levels have mean 0
    pts = _gof_points(plot_dv_pred(res_v))
    @test [p[1] for p in pts] ≈ [0.1, 0.1, 0.3, 0.4, 0.4] atol = 1.0e-6
    @test [p[2] for p in pts] ≈ [0.0, 0.0, 0.0, 0.4, 0.4] atol = 1.0e-6
    @test plot_wres_pred(res_v) !== nothing
    # predict(:ebe) per level (#577): subject 1 at its trained level A and a new level D,
    # subject 2 at level B only (trained on subject 1, pinned by the fit).
    e = Dict(zip(NoLimits.get_random_effects(res_v).η_year.YEAR, NoLimits.get_random_effects(res_v).η_year.η_year_1))
    nd = DataFrame(ID = [1, 1, 2], YEAR = [:A, :D, :B], t = [0.0, 1.0, 0.0])
    @test NoLimits.predict(res_v, nd; re_mode = :ebe).prediction ≈ [e[:A], 0.0, 0.4] atol = 1.0e-6
    @test plot_observed_profiles(res) !== nothing
    @test plot_observed_profiles(dm) !== nothing

    # compute_shrinkage is the data path behind plot_shrinkage
    shrink = NoLimits.compute_shrinkage(res)
    @test haskey(shrink, :η)
    @test isfinite(shrink.η.shrinkage)

    # Negative shrinkage (SD(EBE) > ω̂) must still draw a bar left of 0.
    _ext = Base.get_extension(NoLimits, :NoLimitsMakieExt)
    fig = _ext._shrinkage_figure(
        (; η = (; shrinkage = -0.05), κ = (; shrinkage = 0.4));
        threshold = 0.3, bar_color = nothing, style = PlotStyle(), kwargs_subplot = NamedTuple()
    )
    ax = only(filter(c -> c isa CairoMakie.Makie.Axis, fig.content))
    bp = only(filter(p -> p isa CairoMakie.Makie.BarPlot, ax.scene.plots))
    @test [pt[2] for pt in bp[1][]] ≈ [-5.0, 40.0]
    @test ax.limits[][1][1] < -5.0
end

@testset "compute_shrinkage skips planar-flow REs instead of crashing (#109)" begin
    shrink = @test_logs (:warn, r"no analytic mean") NoLimits.compute_shrinkage(fx_npf_laplace())
    @test isempty(shrink)
    @test_throws ErrorException plot_shrinkage(fx_npf_laplace())
    @test_throws r"analytic mean and standard deviation" plot_shrinkage(fx_npf_laplace())
end

@testset "compute_shrinkage takes LogitNormal REs on the logit scale" begin
    model = @Model begin
        @fixedEffects begin
            b0 = RealNumber(0.0)
            mq = RealNumber(0.0)
            ω = RealNumber(0.5, scale = :log)
            τ = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(b0, ω); column = :ID)
            q = RandomEffect(LogitNormal(mq, τ); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + 3 * q * t, σ)
        end
    end
    rng = Random.Xoshiro(3)
    df = DataFrame(ID = repeat(1:8, inner = 4), t = repeat([0.0, 0.5, 1.0, 1.5], 8))
    df.y = 0.5 .* randn(rng, 8)[df.ID] .+ 1.5 .* df.t .+ 0.2 .* randn(rng, nrow(df))
    res = fit_model(
        DataModel(model, df; primary_id = :ID, time_col = :t),
        NoLimits.Laplace(; optim_kwargs = (maxiters = 3,))
    )
    θ = NoLimits.get_params(res; scale = :untransformed)
    sh = NoLimits.compute_shrinkage(res)
    zsd(z) = sqrt(sum(abs2, z .- sum(z) / length(z)) / (length(z) - 1))
    @test sh.η.eta_std ≈ zsd(NoLimits.get_random_effects(res, :η))
    qv = NoLimits.get_random_effects(res, :q)
    @test sh.q.sigma ≈ θ.τ
    @test sh.q.eta_std ≈ zsd(log.(qv ./ (1 .- qv)))
    @test plot_shrinkage(res) !== nothing
end

@testset "PRED/IPRED of an outcome without a mean are reported as such (#472)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            ycau ~ Cauchy(a, 1.0)
            yt ~ a + TDist(2.0)
        end
    end
    df = DataFrame(ID = repeat(1:3, inner = 2), t = repeat([0.0, 1.0], 3), ycau = [0.1, -0.4, 1.2, 0.3, -2.0, 0.5], yt = [0.1, -0.4, 1.2, 0.3, -2.0, 0.5])
    res = fit_model(DataModel(model, df; primary_id = :ID, time_col = :t), NoLimits.MLE(; optim_kwargs = (maxiters = 1,)))
    @test_throws r"no finite mean" plot_dv_pred(res)
    @test_throws r"no finite mean" plot_dv_ipred(res)
    @test_throws r"no finite mean" plot_wres_pred(res)
    # a t outcome with 2 degrees of freedom has a mean but no finite standard deviation
    @test length(_gof_points(plot_dv_pred(res; observable = :yt))) == 6
    @test_throws r"no finite standard deviation" plot_wres_pred(res; observable = :yt)
    car = CAR1(0.0, 0.5, 1.0, 0.0; noise = 0.3)
    @test std(car) == sqrt(var(car))
end

@testset "predict re_mode (population/ebe/reestimate/marginal)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.4, scale = :log)
            ω = RealNumber(0.7, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    # Three subjects with clearly separated levels so the EBEs are non-zero.
    df = DataFrame(
        ID = repeat([1, 2, 3]; inner = 3),
        t = repeat([0.0, 1.0, 2.0]; outer = 3),
        y = [2.9, 3.1, 3.0, 0.9, 1.1, 1.0, -1.1, -0.9, -1.0]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace())

    # :population — random effect at the prior mean → one prediction level for all rows.
    pop = NoLimits.predict(res, df)
    @test nrow(pop) == nrow(df)
    @test length(unique(round.(pop.prediction; digits = 6))) == 1

    # :ebe — reuse the training EBE → IPRED tracks each subject's level.
    ebe = NoLimits.predict(res, df; re_mode = :ebe)
    @test nrow(ebe) == nrow(df)
    ebe_by_id = combine(groupby(ebe, :id), :prediction => mean => :m)
    @test ebe_by_id.m[1] > ebe_by_id.m[2] > ebe_by_id.m[3]
    @test !isapprox(ebe.prediction[1], pop.prediction[1]; atol = 1.0e-2)

    # re_mode also accepts the string spelling (#255).
    @test collect(NoLimits.predict(res, df; re_mode = "ebe").prediction) ==
        collect(ebe.prediction)

    # :reestimate on the training data reproduces the stored EBEs.
    reest = NoLimits.predict(res, df; re_mode = :reestimate)
    @test isapprox(collect(reest.prediction), collect(ebe.prediction); atol = 5.0e-2)

    # :marginal integrates the RE prior, so on a linear mean-zero-RE model it matches
    # :population up to Monte-Carlo error that shrinks with marginal_draws (issue #103).
    marg = NoLimits.predict(
        res, df; re_mode = :marginal, marginal_draws = 800,
        rng = MersenneTwister(1)
    )
    marg_few = NoLimits.predict(
        res, df; re_mode = :marginal, marginal_draws = 25,
        rng = MersenneTwister(1)
    )
    dev = maximum(abs.(collect(marg.prediction) .- collect(pop.prediction)))
    dev_few = maximum(abs.(collect(marg_few.prediction) .- collect(pop.prediction)))
    @test nrow(marg) == nrow(df)
    @test dev < 0.3
    @test dev < dev_few
    @test !isapprox(collect(marg.prediction), collect(ebe.prediction); atol = 0.5)

    # #383: every re_mode returns the observed value next to the prediction.
    for pr in (pop, ebe, reest, marg)
        @test names(pr) == ["id", "time", "observable", "y", "prediction"]
        @test isequal(collect(pr.y), df.y)
    end

    # Unseen subject with only missing outcomes: rows are kept, and :ebe/:marginal
    # fall back to the population value (prior mean / prior draws).
    df_new = DataFrame(ID = [99, 99], t = [0.0, 1.0], y = [missing, missing])
    pop_new = NoLimits.predict(res, df_new)
    ebe_new = NoLimits.predict(res, df_new; re_mode = :ebe)
    marg_new = NoLimits.predict(
        res, df_new; re_mode = :marginal, marginal_draws = 100,
        rng = MersenneTwister(2)
    )
    @test nrow(ebe_new) == 2
    # No observation in the new data: `y` is missing on every path (#383).
    @test all(pr -> all(ismissing, pr.y), (pop_new, ebe_new, marg_new))
    @test isapprox(collect(ebe_new.prediction), collect(pop_new.prediction); atol = 1.0e-8)
    @test isapprox(collect(marg_new.prediction), collect(pop_new.prediction); atol = 0.3)

    # No outcome column at all: predict adds it as missing and does not warn (F13).
    pop_noy = @test_logs min_level = Base.CoreLogging.Warn NoLimits.predict(
        res, DataFrame(ID = [99, 99], t = [0.0, 1.0])
    )
    @test isequal(pop_noy, pop_new)

    # RE distributions without an analytic mean used to fall back to a hard zero (#175).
    @test NoLimits._mc_mean(Normal(3.0, 1.0), 1) ≈ 3.0 atol = 0.1
    @test NoLimits._mc_mean(MvNormal([2.0, -1.0], [1.0 0.0; 0.0 1.0]), 2) ≈ [2.0, -1.0] atol = 0.1

    # Unsupported combinations error clearly.
    model_fo = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end
    dm_fo = DataModel(
        model_fo, DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [1.0, 1.1]);
        primary_id = :ID, time_col = :t
    )
    res_fo = fit_model(dm_fo, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test_throws ErrorException NoLimits.predict(res_fo, get_df(dm_fo); re_mode = :ebe)
    @test_throws ErrorException NoLimits.predict(res, df; re_mode = :nonsense)
    @test_throws ErrorException NoLimits.predict(res, df; re_mode = "nonsense")
end

@testset "predict on new data inherits the DataModel t0" begin
    model = @Model begin
        @fixedEffects begin
            A = RealNumber(2.0)
            k = RealNumber(0.2, scale = :log)
            σ = RealNumber(0.1, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end
        @initialDE begin
            x1 = A
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    # First observation well after 0 so t0 shifts the integration start.
    df = DataFrame(
        ID = repeat([1, 2]; inner = 3),
        t = repeat([5.0, 6.0, 7.0]; outer = 2),
        y = [0.75, 0.62, 0.5, 0.7, 0.58, 0.47]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t, t0 = nothing)
    @test get_t0(dm) === nothing
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 5,)))

    in_sample = NoLimits.predict(res, dm)
    on_newdata = NoLimits.predict(res, df)
    @test isapprox(
        collect(on_newdata.prediction), collect(in_sample.prediction);
        atol = 1.0e-8
    )

    # #148: a manually built DataModel must carry the fit's t0 — the silent default
    # t0 = 0.0 would integrate from the wrong start.
    dm5 = DataModel(model, df; primary_id = :ID, time_col = :t, t0 = 5.0)
    res5 = fit_model(dm5, NoLimits.MLE(; optim_kwargs = (maxiters = 5,)))
    dm_wrong = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test_throws "t0 = 5.0" NoLimits.predict(res5, dm_wrong)
    dm_match = DataModel(model, df; primary_id = :ID, time_col = :t, t0 = 5.0)
    pred_dm = NoLimits.predict(res5, dm_match)
    pred_df = NoLimits.predict(res5, df)
    @test isapprox(collect(pred_dm.prediction), collect(pred_df.prediction); atol = 1.0e-8)
end

@testset "reestimate on a new DataModel never leaks training EBEs (#146)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.4, scale = :log)
            ω = RealNumber(0.7, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df = DataFrame(
        ID = repeat([1, 2, 3]; inner = 3),
        t = repeat([0.0, 1.0, 2.0]; outer = 3),
        y = [2.9, 3.1, 3.0, 0.9, 1.1, 1.0, -1.1, -0.9, -1.0]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace())

    # New individuals, same count as training, so the old positional merge would
    # have copied training EBEs into IDs 12/13 by batch slot.
    df_new = DataFrame(
        ID = repeat([11, 12, 13]; inner = 3),
        t = repeat([0.0, 1.0, 2.0]; outer = 3),
        y = [2.0, 2.2, 2.1, missing, missing, missing, missing, missing, missing]
    )
    dm_new = DataModel(model, df_new; primary_id = :ID, time_col = :t)
    reest = NoLimits.predict(
        res, dm_new; re_mode = :reestimate,
        reestimate_kwargs = (individuals = [11],)
    )
    pop = NoLimits.predict(res, dm_new)
    for id in (12, 13)
        @test isapprox(
            collect(reest[reest.id .== id, :prediction]),
            collect(pop[pop.id .== id, :prediction]); atol = 1.0e-8
        )
    end
    @test !isapprox(
        collect(reest[reest.id .== 11, :prediction]),
        collect(pop[pop.id .== 11, :prediction]); atol = 1.0e-3
    )

    # An unrequested id with observations also keeps the population value (F30).
    df_obs = copy(df_new)
    df_obs.y = coalesce.(df_obs.y, 5.0)
    dm_obs = DataModel(model, df_obs; primary_id = :ID, time_col = :t)
    reest_obs = NoLimits.predict(
        res, dm_obs; re_mode = :reestimate, reestimate_kwargs = (individuals = [11],)
    )
    pop_obs = NoLimits.predict(res, dm_obs)
    @test isapprox(
        collect(reest_obs[reest_obs.id .== 12, :prediction]),
        collect(pop_obs[pop_obs.id .== 12, :prediction]); atol = 1.0e-8
    )

    # A mistyped id is an error, not a silent no-op (F27).
    @test_throws r"Unknown individual id" NoLimits.reestimate_ebes(res; individuals = [99])

    # Same-dm partial reestimate still keeps the stored modes for unrequested batches.
    res2 = NoLimits.reestimate_ebes(res; individuals = [1])
    ebe_before = NoLimits.get_random_effects(res)
    ebe_after = NoLimits.get_random_effects(res2)
    @test isapprox(
        Matrix(ebe_before.η[2:3, 2:end]), Matrix(ebe_after.η[2:3, 2:end]);
        atol = 1.0e-12
    )
end

@testset "predict marginal on crossed RE groups (#152)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.5)
            ω_id = RealNumber(0.5, scale = :log)
            ω_r = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, ω_id); column = :ID)
            η_rater = RandomEffect(Normal(0.0, ω_r); column = :RATER)
        end
        @formulas begin
            y ~ Normal(a + b * t + η_id + η_rater, σ)
        end
    end
    # The rater rotates within each subject, so RATER varies within ID and each
    # subject's η_rater needs one entry per level it sees.
    raters = [:R1, :R2, :R3]
    mkdf(ids) = DataFrame(
        ID = repeat(ids, inner = 3),
        RATER = [raters[mod(i + j, 3) + 1] for i in eachindex(ids) for j in 1:3],
        t = repeat([0.0, 1.0, 2.0], length(ids)),
        y = [1.0 + 0.5 * j + 0.1 * i for i in eachindex(ids) for j in 1:3]
    )
    df = mkdf(["id_$k" for k in 1:6])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace(optim_kwargs = (maxiters = 10,)))

    holdout = mkdf(["new_$k" for k in 1:3])
    holdout.y = fill(missing, nrow(holdout))
    pred = NoLimits.predict(
        res, holdout; re_mode = :marginal, marginal_draws = 10,
        rng = MersenneTwister(3)
    )
    @test nrow(pred) == nrow(holdout)
    @test !any(ismissing, pred.prediction)
    @test all(isfinite, collect(pred.prediction))
    # Mean-zero REs enter the mean linearly, so marginal ≈ population up to MC error.
    pop = NoLimits.predict(res, holdout)
    @test isapprox(collect(pred.prediction), collect(pop.prediction); atol = 1.0)
end

@testset "residual expansion rejects mismatched component counts (#250.5)" begin
    _ext = Base.get_extension(NoLimits, :NoLimitsMakieExt)
    ok = DataFrame(
        observable = [:y], individual_idx = [1], x = [0.0],
        y = [[1.0, 2.0, 3.0]], fitted = [[1.0, 2.0, 3.0]], raw = [[0.0, 0.0, 0.0]]
    )
    @test nrow(_ext._expand_residual_components(ok, :raw)) == 3
    bad = copy(ok)
    bad.fitted = [[1.0, 2.0]]
    err = try
        _ext._expand_residual_components(bad, :raw)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("fitted", err.msg) && occursin("must agree in length", err.msg)
end

# Issue #250 finding 1: a zero-probability observation is real information.
@testset "logscore keeps impossible observations as Inf" begin
    rng = Random.default_rng()
    uni = NoLimits._compute_residual_metrics(
        Uniform(0.0, 1.0), 5.0, [:logscore], mean, true, 0, rng
    )
    @test uni.logscore == Inf
    mv = NoLimits._compute_residual_metrics(
        product_distribution([Uniform(0.0, 1.0), Uniform(0.0, 1.0)]),
        [5.0, 0.5], [:logscore], mean, true, 0, rng
    )
    @test mv.logscore == Inf
end

@testset "vector outcome marginals avoid dense covariances (#711)" begin
    rng = Random.default_rng()
    rl = [:quantile, :pit, :raw, :pearson, :logscore]
    k = 4
    μ = [0.1, -0.2, 0.3, 0.0]
    y = [0.5, -1.0, 0.2, 1.5]
    A = [1.0 0.2 0.0 0.0; 0.2 2.0 0.1 0.0; 0.0 0.1 0.5 0.0; 0.0 0.0 0.0 1.5]
    for d in (
            MvNormal(μ, 0.3 * I), MvNormal(μ, Diagonal([0.2, 1.0, 3.0, 0.5])),
            MvNormal(μ, A),
        )
        Σ = Matrix(cov(d))
        dense = [Normal(μ[i], sqrt(Σ[i, i])) for i in 1:k]
        r = NoLimits._compute_residual_metrics(d, y, rl, mean, false, 0, rng)
        @test r.pit == [cdf(dense[i], y[i]) for i in 1:k]
        @test r.res_pearson == (y .- μ) ./ sqrt.(diag(Σ))
        @test r.res_raw == y .- μ
    end

    # O(d) per observation: far below one dense k x k matrix (k^2 * 8 bytes).
    kb = 200
    d = MvNormal(zeros(kb), 0.3 * I)
    yb = randn(rng, kb)
    f() = NoLimits._compute_residual_metrics(d, yb, rl, mean, true, 0, rng)
    f()
    @test (@allocated f()) < kb^2 * 8 ÷ 2

    # product_distribution outcomes expose their components as marginals.
    pd = product_distribution([Gamma(2.0, 1.0), Beta(2.0, 3.0)])
    r = NoLimits._compute_residual_metrics(pd, [1.5, 0.4], rl, mean, false, 0, rng)
    @test r.pit ≈ [cdf(Gamma(2.0, 1.0), 1.5), cdf(Beta(2.0, 3.0), 0.4)]
    @test r.res_quantile ≈ quantile.(Normal(), r.pit)
    @test NoLimits._dist_marginals(product_distribution(Gamma(2.0, 1.0), Normal())) ==
        [Gamma(2.0, 1.0), Normal()]
end

# AlgebraOfGraphics port (#383): residual figures are facet grids with the shared layout
# policy, `kwargs_subplot` reaches every panel axis, and facets keep data order.
@testset "residual plots on AlgebraOfGraphics (#383)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.3)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + b * t, σ)
        end
    end
    ids = [10, 2, 1]   # string facet labels "1", "10", "2" would sort differently
    df = DataFrame(
        ID = repeat(ids; inner = 4), t = repeat([0.0, 1.0, 2.0, 3.0]; outer = 3),
        y = [0.1, 0.5, 0.6, 1.1, 0.0, 0.3, 0.8, 0.9, 0.2, 0.4, 0.7, 1.2]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 5,)))

    axes_of(fig) = [c for c in fig.content if c isa CairoMakie.Axis]
    labels_of(fig) = [c.text[] for c in fig.content if c isa CairoMakie.Label]
    nlegends(fig) = count(c -> c isa CairoMakie.Legend, fig.content)
    kw = (; xlabel = "X custom", xgridvisible = true, title = "T")

    # Old bug: any kwargs_subplot was splatted positionally into create_styled_plot.
    for f in (
            () -> plot_residuals(res; kwargs_subplot = kw),
            () -> plot_residual_distribution(res; kwargs_subplot = kw),
            () -> plot_residual_qq(res; kwargs_subplot = kw),
            () -> plot_residual_pit(res; kwargs_subplot = kw),
            () -> plot_residual_acf(res; kwargs_subplot = kw),
            () -> plot_residuals(dm; kwargs_subplot = kw),
        )
        fig = f()
        @test fig isa CairoMakie.Figure
        @test all(ax -> ax.xgridvisible[], axes_of(fig))
        @test any(ax -> ax.xlabel[] == "X custom", axes_of(fig)) ||
            "X custom" in labels_of(fig)
    end

    fig = plot_residuals(res; residual = :raw, kwargs_layout = (; size = (700, 500)))
    @test length(axes_of(fig)) == 3
    titles = filter(l -> occursin("| id=", l), labels_of(fig))
    # facets follow the data (first appearance), not DataModel's or AoG's sorting
    @test titles == ["y | id=10", "y | id=2", "y | id=1"]
    # an explicit individuals_idx keeps the caller's order
    sel = [2, 1]
    fig_sel = plot_residuals(res; residual = :raw, individuals_idx = sel)
    @test filter(l -> occursin("| id=", l), labels_of(fig_sel)) ==
        ["y | id=$(i)" for i in unique(get_residuals(res; residuals = [:raw], individuals_idx = sel).id)]
    @test nlegends(fig) == 0
    @test Tuple(fig.scene.viewport[].widths) == (700, 500)
    # shared axes get the padded common range
    lims = [ax.limits[] for ax in axes_of(fig)]
    @test all(l -> l == lims[1], lims)
    @test lims[1][1] isa Tuple && lims[1][2] isa Tuple
    fig_free = plot_residuals(res; residual = :raw, shared_y_axis = false, shared_x_axis = false)
    @test length(axes_of(fig_free)) == 3

    # quantile histograms carry the N(0,1) overlay and ONE figure legend
    fig_d = plot_residual_distribution(res; residual = :quantile, bins = 4)
    @test nlegends(fig_d) == 1
    bars = [p for ax in axes_of(fig_d) for p in ax.scene.plots if p isa CairoMakie.BarPlot]
    @test length(bars) == 1
    @test length(bars[1][1][]) == 4
    # with the N(0,1) density on the same axis the histogram is a density (area 1)
    @test sum(pt[2] for pt in bars[1][1][]) * bars[1].width[] ≈ 1.0
    @test only(axes_of(fig_d)).ylabel[] == "Density"
    # without an overlaid density it stays a probability histogram (heights sum to 1)
    fig_r = plot_residual_distribution(res; residual = :raw, bins = 4)
    bars_r = [p for ax in axes_of(fig_r) for p in ax.scene.plots if p isa CairoMakie.BarPlot]
    @test sum(pt[2] for pt in only(bars_r)[1][]) ≈ 1.0
    @test only(axes_of(fig_r)).ylabel[] == "Probability"
    @test nlegends(plot_residual_distribution(res; residual = :raw)) == 0
    @test_throws ErrorException plot_residual_distribution(res; bins = 0)

    # PIT figures fix x to [0, 1]
    for kwm in ((;), (; show_hist = false, show_kde = true), (; show_hist = false, show_qq = true))
        figp = plot_residual_pit(res; kwm...)
        ax = only(axes_of(figp))
        @test ax.limits[][1] == (0.0, 1.0)
    end
    # PIT histogram bins: 20 uniform bins on [0, 1], not on the data range
    bars_p = [p for ax in axes_of(plot_residual_pit(res)) for p in ax.scene.plots if p isa CairoMakie.BarPlot]
    @test only(bars_p).width[] ≈ 0.05
    @test [pt[1] for pt in only(bars_p)[1][]] ≈ collect(0.025:0.05:0.975)
    # same in plot_residual_distribution(...; residual = :pit), whose 1 / bins reference
    # line assumes bins on [0, 1]
    fig_pd = plot_residual_distribution(res; residual = :pit, bins = 10)
    bars_pd = [p for ax in axes_of(fig_pd) for p in ax.scene.plots if p isa CairoMakie.BarPlot]
    @test [pt[1] for pt in only(bars_pd)[1][]] ≈ collect(0.05:0.1:0.95)
    @test only(axes_of(fig_pd)).limits[][1] == (0.0, 1.0)

    # plot_observation_distributions defaults to the first individual in data order (id
    # 10), not the first of DataModel's sorted ids
    fig_od = plot_observation_distributions(res)
    @test all(ax -> startswith(string(ax.title[]), "ID: 10"), axes_of(fig_od))
    @test_throws ErrorException plot_residual_pit(res; show_kde = true, show_hist = false, kde_bandwidth = -1.0)

    # validation
    @test_throws ErrorException plot_residuals(res; ncols = 0)
    @test_throws ErrorException plot_residual_qq(res; ncols = 0)
    @test_throws ErrorException plot_residual_acf(res; max_lag = 0)

    # QQ: one scatter of all n residuals plus a two-point reference line
    plots_of(fig, T) = [p for ax in axes_of(fig) for p in ax.scene.plots if p isa T]
    fig_qq = plot_residual_qq(res; residual = :raw)
    @test length(only(plots_of(fig_qq, CairoMakie.Scatter))[1][]) == nrow(df)
    @test length(only(plots_of(fig_qq, CairoMakie.Lines))[1][]) == 2
    # ACF: the mean autocorrelation at lags 1:max_lag plus a zero line
    fig_acf = plot_residual_acf(res; residual = :raw, max_lag = 3)
    @test [pt[1] for pt in only(plots_of(fig_acf, CairoMakie.ScatterLines))[1][]] == [1.0, 2.0, 3.0]
    @test length(plots_of(fig_acf, CairoMakie.Makie.HLines)) == 1

    # Non-finite residuals (an impossible observation has logscore Inf) are dropped
    # with a warning instead of producing infinite axis limits.
    _ext = Base.get_extension(NoLimits, :NoLimitsMakieExt)
    rdf = get_residuals(res; residuals = [:logscore])
    rdf.logscore = Vector{Union{Missing, Float64}}(rdf.logscore)
    rdf.logscore[1] = Inf
    fig_inf = @test_logs (:warn, r"non-finite") match_mode = :any _ext._plot_residuals_df(
        rdf; metric = :logscore
    )
    @test all(ax -> all(isfinite, ax.limits[][2]), axes_of(fig_inf))

    # A table without drawable residuals gives a placeholder message (no axis).
    rdf_empty = copy(rdf)
    rdf_empty.logscore .= missing
    fig_empty = _ext._plot_residuals_df(rdf_empty; metric = :logscore)
    @test isempty(axes_of(fig_empty))
    @test labels_of(fig_empty) == ["No residual data to plot."]
end

@testset "MCMC random effects are matched by level, not by position" begin
    res = fx_mcmc_re()
    model = fx_re_prior_model()
    mk(d) = DataModel(model, d; primary_id = :ID, time_col = :t)
    df = fx_re_df()
    own = get_random_effects(res).η
    sub = get_random_effects(mk(df[df.ID .>= 3, :]), res).η
    @test sub.η_1 ≈ own.η_1[3:6]
    pinned = get_random_effects(res; constants_re = (; η = Dict(1 => -4.0))).η
    @test pinned.η_1 ≈ [-4.0; own.η_1[2:6]]
    @test_throws r"not a level of the fit" get_random_effects(mk(DataFrames.transform(df, :ID => ByRow(i -> i + 100) => :ID)), res)

    fit_pin = fit_model(
        fx_re_prior_dm(), NoLimits.MCMC(; turing_kwargs = (n_samples = 20, n_adapt = 10, progress = false));
        constants_re = (; η = Dict(3 => 0.7)), rng = Xoshiro(2)
    )
    @test get_random_effects(fit_pin; include_constants = false).η.ID == [1, 2, 4, 5, 6]
    @test get_random_effects(fit_pin).η.η_1[3] == 0.7
    # a level pinned by the fit keeps its value when the call pins another one
    g = get_random_effects(fit_pin; constants_re = (; η = Dict(1 => -4.0))).η.η_1
    @test g[[1, 3]] == [-4.0, 0.7]

    # the population distribution needs no level of the fit
    curves(fig) = [
        pl[1][] for ax in fig.content if ax isa CairoMakie.Makie.Axis
            for pl in ax.scene.plots if pl isa CairoMakie.Makie.Lines
    ]
    dm_new = mk(DataFrames.transform(df, :ID => ByRow(i -> i + 100) => :ID))
    own_pdf = curves(plot_random_effects_pdf(res))
    @test !isempty(own_pdf) && curves(plot_random_effects_pdf(res; dm = dm_new)) == own_pdf
    no3 = mk(df[df.ID .!= 3, :])
    @test plot_random_effects_pdf(fit_pin; dm = no3) !== nothing
    @test plot_random_effect_pit(fit_pin; dm = no3) !== nothing
end

@testset "diagnostics use the solver options of the fit" begin
    # a numerical solve: the closed form of the fixture does not depend on tolerances
    model = set_solver_config(fx_ode_model(); saveat_mode = :saveat, closed_form = :off)
    df = DataFrames.transform(fx_ode_df(), :t => (t -> 8 .* t) => :t)
    res = fit_model(
        DataModel(model, df; primary_id = :ID, time_col = :t), NoLimits.Laplace(; optim_kwargs = (maxiters = 2,));
        ode_kwargs = (; adaptive = false, dt = 8.0)
    )
    rdf = get_residuals(res; residuals = [:raw])
    default = get_residuals(res; residuals = [:raw], ode_kwargs = NamedTuple())
    @test maximum(abs.(rdf.fitted .- default.fitted)) > 1.0e-3
    ipred = _gof_points(plot_dv_ipred(res))
    ref = sort(collect(zip(Float64.(rdf.y), Float64.(rdf.fitted))))
    @test maximum(abs(a[2] - b[2]) for (a, b) in zip(ipred, ref)) < 1.0e-5
    pts = [
        Float64(p[2]) for ax in plot_residuals(res; residual = :raw).content if ax isa CairoMakie.Makie.Axis
            for pl in ax.scene.plots if pl isa CairoMakie.Makie.Scatter for p in pl[1][]
    ]
    @test sort(pts) ≈ sort(Float64.(rdf.res_raw)) atol = 1.0e-5

    # a cache keeps the solutions it was built with
    fitted(x; kwargs...) = get_residuals(x; residuals = [:raw], kwargs...).fitted
    @test fitted(get_data_model(res); cache = build_plot_cache(res)) ≈ rdf.fitted
    other = build_plot_cache(res; ode_kwargs = NamedTuple())
    @test fitted(res; cache = other) ≈ default.fitted
    @test_throws r"ode_kwargs cannot be combined with cache" fitted(res; cache = other, ode_kwargs = (; dt = 1.0))
end

@testset "plot cache keeps its parameters and its data" begin
    res = fx_laplace()
    p = get_params(res; scale = :untransformed)
    a = p.a + 3
    df = fx_re_df()
    # closed form posterior mode of η at the overridden a
    η = [p.ω^2 * sum(g.y .- a) / (3 * p.ω^2 + p.σ^2) for g in groupby(df, :ID)]
    ref = a .+ repeat(η, inner = 3)
    @test get_residuals(res; params = (a = a,), residuals = [:raw]).fitted ≈ ref atol = 1.0e-5
    cache = build_plot_cache(res; params = (a = a,))
    @test get_residuals(res; cache = cache, residuals = [:raw]).fitted ≈ ref atol = 1.0e-5
    @test get_residuals(fx_re_dm(); cache = cache, residuals = [:raw]).fitted ≈ ref atol = 1.0e-5

    other = DataFrames.transform(df, :ID => ByRow(i -> i + 10) => :ID, :y => ByRow(y -> y + 10) => :y)
    dm_other = DataModel(fx_re_model(), other; primary_id = :ID, time_col = :t)
    out = get_residuals(res; cache = build_plot_cache(res; dm = dm_other), residuals = [:raw])
    @test out.id == other.ID
    @test out.y == other.y
    @test_throws r"dm cannot be combined with cache" get_residuals(dm_other; cache = cache)
    @test_throws r"dm cannot be combined with cache" plot_residuals(dm_other; cache = cache)
end

@testset "posterior-draw fits: cache and predict keywords are not silently ignored" begin
    res = fx_mcmc()
    cache = build_plot_cache(res; params = (a = 21.0,), mcmc_draws = 3)
    @test_logs (:warn, r"does not use") match_mode = :any get_residuals(res; cache = cache, mcmc_draws = 3)
    w = size(NoLimits.get_chain(res), 1) - 1
    df = fx_nore_df()
    last_draw = get_residuals(res; mcmc_warmup = w, residuals = [:raw])
    @test NoLimits.predict(res, df; mcmc_warmup = w).prediction ≈ last_draw.fitted
    @test_throws ArgumentError NoLimits.predict(res, df; mcmc_draws = 1)
end

@testset "data without the level pinned by the fit, and persons without observations" begin
    res = fx_constre_laplace()
    df = fx_constre_df()
    dm = DataModel(fx_constre_model(), df[df.ID .!= :B, :]; primary_id = :ID, time_col = :t)
    @test nrow(get_random_effects(dm, res).η) == 2
    @test plot_fits(res; dm = dm) !== nothing
    @test plot_vpc(res; dm = dm, n_simulations = 3) !== nothing
    @test get_laplace_random_effects(dm, res).η.ID == [:A, :C]
    @test nrow(sample_random_effects(dm, res; n_samples = 2, rng = Xoshiro(1)).η) == 4
    p = get_params(res; scale = :untransformed)
    ll_B = sum(logpdf.(Normal(p.a, p.σ), df.y[df.ID .== :B]))   # its random effect is fixed at 0
    @test get_loglikelihood(dm, res) ≈ get_loglikelihood(res) - ll_B
    @test get_marginal_likelihood(dm, res) ≈ get_marginal_likelihood(res) - ll_B
    per = complete_data_loglikelihood_per_individual(res; individuals = [:A, :C])
    @test complete_data_loglikelihood_per_individual(dm, res).complete_data_loglikelihood ≈ per.complete_data_loglikelihood
    @test complete_data_loglikelihood(dm, res) ≈ sum(per.complete_data_loglikelihood)

    # three persons: the one without observations has a facet column of its own
    ev = DataFrames.transform(filter(:ID => <=(3), fx_re_df()), :ID => ByRow(i -> i == 1 ? 1 : 0) => :EVID)
    ev.y = [i == 1 ? missing : y for (i, y) in zip(ev.ID, ev.y)]
    ev.AMT .= 0.0
    ev.RATE .= 0.0
    ev.CMT .= 1
    dm_ev = DataModel(fx_re_model(), ev; primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT)
    @test plot_fits(fx_laplace(); dm = dm_ev) !== nothing
    @test plot_fits_comparison([fx_laplace(), fx_laplace()]; dm = dm_ev) !== nothing
    @test plot_vpc(fx_laplace(); dm = dm_ev, n_simulations = 3) !== nothing
end

@testset "PIT is randomized at the bound of a mixture of censored distributions" begin
    parts = [Normal(0.0, 1.0), Normal(1.0, 1.0)]
    d = MixtureModel([censored(c; lower = 0.0) for c in parts], [0.5, 0.5])
    mass = sum(cdf.(parts, 0.0)) / 2
    rng = Xoshiro(1)
    pit = [NoLimits._pit_from_dist(d, 0.0; rng = rng) for _ in 1:4000]
    @test all(0 .<= pit .<= mass)
    @test sum(pit) / length(pit) ≈ mass / 2 atol = 0.01
    # the end of the support that is not a censoring bound has no mass
    d0 = MixtureModel([censored(Normal(-1.0, 1.0); upper = 0.0), censored(Exponential(1.0); upper = 5.0)], [0.5, 0.5])
    @test NoLimits._pit_mass(d0, 0.0) ≈ cdf(Normal(), -1.0) / 2
    @test NoLimits._pit_from_dist(censored(Uniform(0.0, 1.0); lower = 0.3), 1.0; rng = rng) == 1.0
end

@testset "random-effect panels name the grouping column of the effect" begin
    fig = plot_random_effect_distributions(fx_mg_laplace(); re_names = :η_site)
    titles = [string(l.text[]) for l in fig.content if l isa CairoMakie.Makie.Label]
    @test any(contains("SITE="), titles) && !any(contains("ID="), titles)
end
