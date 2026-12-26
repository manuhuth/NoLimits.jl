using Test
using NoLimits
using CairoMakie
import AlgebraOfGraphics  # the plotting extension needs Makie AND AlgebraOfGraphics
using DataFrames
using Distributions
using Random
using Turing

# ── Shared fixtures: build each unique model type once so testsets share JIT compilation ──

# Group 1: Normal RE + Age constant covariate, 6 individuals
# Used by: "plot_random_effects Laplace" and "plot_random_effects MCMC"
const _PRE_NORM_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(0.1, prior = Uniform(0.0, 0.9))
        σ = RealNumber(0.3, scale = :log, prior = Uniform(0.01, 1.0))
    end
    @covariates begin
        t = Covariate()
        Age = ConstantCovariate()
        Site = ConstantCovariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, 0.5); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end
const _PRE_NORM_DF = DataFrame(
    ID = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    Age = [30.0, 30.0, 40.0, 40.0, 35.0, 35.0, 45.0, 45.0, 28.0, 28.0, 55.0, 55.0],
    Site = repeat(["a", "b", "a", "b", "a", "b"], inner = 2),
    y = [0.1, 0.2, 0.0, 0.1, 0.15, 0.25, -0.05, 0.05, 0.2, 0.3, -0.1, 0.0]
)
const _PRE_NORM_DM = DataModel(
    _PRE_NORM_MODEL, _PRE_NORM_DF; primary_id = :ID, time_col = :t
)
const _PRE_NORM_RES_LAP = fit_model(
    _PRE_NORM_DM, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,))
)

# Group 2: Simple Normal RE, no extra covariates
# Used by: "single-level RE", "constants_re Laplace", "constants_re MCMC"
const _PRE_SIMPLE_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(0.1, prior = Uniform(0.0, 0.9))
        σ = RealNumber(0.3, scale = :log, prior = Uniform(0.01, 1.0))
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, 0.5); column = :ID)
    end
    @formulas begin
        y ~ Normal(a + η, σ)
    end
end
const _PRE_CONST_RE_DF = DataFrame(
    ID = [:A, :A, :B, :B, :C, :C, :D, :D],
    t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    y = [0.1, 0.2, 0.0, 0.1, 0.15, 0.25, -0.05, 0.05]
)
const _PRE_CONST_RE_DM = DataModel(
    _PRE_SIMPLE_MODEL, _PRE_CONST_RE_DF; primary_id = :ID, time_col = :t
)

# NPF (1D and 2D) models and fits come from the shared fixtures
# (fx_npf_*/fx_npf2_* in fixtures.jl), shared with the estimation tests.

# One MCMC fit of _PRE_NORM_DM with enough samples for the draws/warmup kwargs,
# shared by both MCMC testsets below.
const _PRE_NORM_RES_MCMC = fit_model(
    _PRE_NORM_DM,
    NoLimits.MCMC(; turing_kwargs = (n_samples = 10, n_adapt = 5, progress = false))
)

@testset "plot_random_effects Laplace" begin
    dm = _PRE_NORM_DM
    res = _PRE_NORM_RES_LAP

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    # option validation
    @test_throws r"x_quantile must be in" plot_random_effects_pdf(res; x_quantile = 1.5)
    @test_throws r"x_quantile must be in" plot_random_effects_pdf(res; x_quantile = 0.0)
    @test_throws r"xlims must be finite and increasing" plot_random_effects_pdf(res; xlims = (NaN, 1.0))
    @test_throws r"xlims must be finite and increasing" plot_random_effects_pdf(res; xlims = (0.0, 0.0))
    @test_throws r"flow_samples must be an integer >= 2" plot_random_effect_standardized(res; flow_samples = 1)
    @test_throws r"flow_samples must be an integer >= 2" plot_random_effect_standardized_scatter(res; flow_samples = -3)
    @test_throws r"flow_samples must be an integer >= 2" plot_random_effect_pit(res; flow_samples = 0)

    p_std = plot_random_effect_standardized(res, show_hist = true)
    @test p_std !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res)
    @test p_std_sc !== nothing

    # non-numeric constant covariate on the x axis
    @test_throws ArgumentError plot_random_effects_scatter(res; x_covariate = :Site)
    @test_throws ArgumentError plot_random_effect_standardized_scatter(res; x_covariate = :Site)

    p_pit_hist = plot_random_effect_pit(
        res; show_hist = true, show_kde = false, show_qq = false
    )
    @test p_pit_hist !== nothing

    p_pit_kde = plot_random_effect_pit(
        res; show_hist = false, show_kde = true, show_qq = false
    )
    @test p_pit_kde !== nothing

    p_pit_qq = plot_random_effect_pit(
        res; show_hist = false, show_kde = false, show_qq = true
    )
    @test p_pit_qq !== nothing

    @test_throws ArgumentError plot_random_effect_pit(res; x_covariate = :Age)
    @test_logs min_level = Base.CoreLogging.Warn plot_random_effect_pit(res)

    p_pdf = plot_random_effects_pdf(res)
    @test p_pdf !== nothing

    p_scatter = plot_random_effects_scatter(res)
    @test p_scatter !== nothing

    p_pari = plot_random_effect_pairplot(res)
    @test p_pari !== nothing

    mktempdir() do tmp
        p_dist_path = joinpath(tmp, "plot_random_effect_distributions.png")
        p_pit_path = joinpath(tmp, "plot_random_effect_pit.png")
        p_std_path = joinpath(tmp, "plot_random_effect_standardized.png")
        p_std_sc_path = joinpath(tmp, "plot_random_effect_standardized_scatter.png")
        p_pdf_path = joinpath(tmp, "plot_random_effects_pdf.png")
        p_scatter_path = joinpath(tmp, "plot_random_effects_scatter.png")
        p_pair_path = joinpath(tmp, "plot_random_effect_pairplot.png")
        plot_random_effect_distributions(res; save_path = p_dist_path)
        plot_random_effect_pit(
            res; show_hist = true, show_kde = false,
            show_qq = false, save_path = p_pit_path
        )
        plot_random_effect_standardized(res; show_hist = true, save_path = p_std_path)
        plot_random_effect_standardized_scatter(res; save_path = p_std_sc_path)
        plot_random_effects_pdf(res; save_path = p_pdf_path)
        plot_random_effects_scatter(res; save_path = p_scatter_path)
        plot_random_effect_pairplot(res; save_path = p_pair_path)
        @test isfile(p_dist_path)
        @test isfile(p_pit_path)
        @test isfile(p_std_path)
        @test isfile(p_std_sc_path)
        @test isfile(p_pdf_path)
        @test isfile(p_scatter_path)
        @test isfile(p_pair_path)
    end
end

@testset "plot_random_effects Laplace multiple RE groups" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1, prior = Uniform(0.0, 0.9))
            σ = RealNumber(0.3, scale = :log, prior = Uniform(0.01, 1.0))
        end

        @covariates begin
            t = Covariate()
            Age = ConstantCovariate(constant_on = :ID)
            Center = ConstantCovariate(constant_on = :Center)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 0.5); column = :ID)
            ζ = RandomEffect(Normal(0.0, 0.2); column = :Center)
        end

        @formulas begin
            y ~ Normal(a + η + ζ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3, 4, 4],
        Center = [1, 1, 1, 1, 2, 2, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 40.0, 40.0, 35.0, 35.0, 45.0, 45.0],
        y = [0.1, 0.2, 0.0, 0.1, 0.15, 0.25, -0.05, 0.05]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_std = plot_random_effect_standardized(res)
    @test p_std !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res; x_covariate = :Age)
    @test p_std_sc !== nothing

    p_pit_hist = plot_random_effect_pit(
        res; show_hist = true, show_kde = false, show_qq = false
    )
    @test p_pit_hist !== nothing
end

@testset "plot_random_effects Laplace non-normal RE" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1, prior = Uniform(0.0, 0.9))
            σ = RealNumber(0.3, scale = :log, prior = Uniform(0.01, 1.0))
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(LogNormal(0.0, 0.4); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.2, 0.3, 0.1, 0.2, 0.25, 0.35]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_pit_hist = plot_random_effect_pit(
        res; show_hist = true, show_kde = false, show_qq = false
    )
    @test p_pit_hist !== nothing
end

@testset "plot_random_effects Laplace single-level RE" begin
    dm = DataModel(
        _PRE_SIMPLE_MODEL,
        DataFrame(ID = [1, 1, 1, 1], t = [0.0, 1.0, 2.0, 3.0], y = [0.1, 0.2, 0.15, 0.25]);
        primary_id = :ID, time_col = :t
    )
    res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_std = plot_random_effect_standardized(res)
    @test p_std !== nothing
end

@testset "plot_random_effects Laplace constants_re" begin
    # fx_constre_laplace pins η(B) via constants_re = (; η = (; B = 0.0)).
    res = fx_constre_laplace()

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_std = plot_random_effect_standardized(res)
    @test p_std !== nothing

    # Selecting only the fixed level gives a placeholder, not the other levels' EBEs.
    for (f, msg) in (
            (plot_random_effects_scatter, r"No random-effect scatters"),
            (plot_random_effect_distributions, r"No random-effect distributions"),
            (plot_random_effect_standardized_scatter, r"No standardized random effects"),
        )
        @test_logs (:warn, r"none of the selected levels has an EBE") (:warn, msg) match_mode = :any f(
            res; levels = [:B]
        )
        @test_logs (:warn, r"none of the selected levels has an EBE") (:warn, msg) match_mode = :any f(
            res; individuals_idx = 2
        )
    end
end

@testset "plot_random_effects Laplace multivariate Normal RE" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1, prior = Uniform(0.0, 0.9))
            σ = RealNumber(0.3, scale = :log, prior = Uniform(0.01, 1.0))
            μ = RealVector([0.0, 0.0], prior = filldist(Uniform(-1.0, 1.0), 2))
            Ω = RealPSDMatrix(
                Matrix(I, 2, 2), scale = :cholesky,
                prior = InverseWishart(3, Matrix(I, 2, 2))
            )
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η_mv = RandomEffect(MvNormal(μ, Ω); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η_mv[1] + η_mv[2], σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, 0.1, 0.15, 0.25, -0.05, 0.05, 0.2, 0.3, -0.1, 0.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 2,)))

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_std = plot_random_effect_standardized(res)
    @test p_std !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res)
    @test p_std_sc !== nothing
    # one panel per RE component, one z-score per individual
    sc_axes = [a for a in p_std_sc.content if a isa CairoMakie.Axis]
    @test length(sc_axes) == 2
    @test [sum(length(pl[1][]) for pl in ax.scene.plots if pl isa CairoMakie.Scatter) for ax in sc_axes] == [6, 6]

    p_pit_hist = plot_random_effect_pit(
        res; show_hist = true, show_kde = false, show_qq = false
    )
    @test p_pit_hist !== nothing
end

@testset "plot_random_effects MCMC" begin
    res = _PRE_NORM_RES_MCMC

    p_pit_hist = plot_random_effect_pit(
        res; mcmc_draws = 5, show_hist = true, show_kde = false, show_qq = false
    )
    @test p_pit_hist !== nothing

    p_pit_kde = plot_random_effect_pit(
        res; mcmc_draws = 5, show_hist = false, show_kde = true, show_qq = false
    )
    @test p_pit_kde !== nothing

    p_pit_qq = plot_random_effect_pit(
        res; mcmc_draws = 5, show_hist = false, show_kde = false, show_qq = true
    )
    @test p_pit_qq !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res)
    @test p_std_sc !== nothing

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_pdf = plot_random_effects_pdf(res; mcmc_draws = 5)
    @test p_pdf !== nothing
    # each draw's density is evaluated on the common grid; interpolating the draw's own
    # quantile grid held its boundary density constant in the tails
    p_wide = plot_random_effects_pdf(res; mcmc_draws = 5, xlims = (-50.0, 50.0))
    pdf_lines = [
        [Float64(pt[2]) for pt in pl[1][]] for ax in p_wide.content if ax isa Axis
            for pl in ax.scene.plots if pl isa Lines
    ]
    @test !isempty(pdf_lines)
    @test all(y -> abs(first(y)) < 1.0e-6 && abs(last(y)) < 1.0e-6, pdf_lines)

    p_scatter = plot_random_effects_scatter(res; mcmc_draws = 5)
    @test p_scatter !== nothing

    p_pari = plot_random_effect_pairplot(res; mcmc_draws = 5)
    @test p_pari !== nothing

    # when every RE is skipped, plot_shrinkage names the RE and the reason (#473)
    msg = try
        plot_shrinkage(res)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test msg === nothing || occursin("random effect", msg) && !occursin("check that the model", msg)
end

@testset "plot_random_effects MCMC draws and warmup kwargs" begin
    res = _PRE_NORM_RES_MCMC

    p_pit_hist = plot_random_effect_pit(
        res; mcmc_draws = 6, mcmc_warmup = 3,
        show_hist = true, show_kde = false, show_qq = false
    )
    @test p_pit_hist !== nothing

    p_dist = plot_random_effect_distributions(res; mcmc_draws = 6, mcmc_warmup = 3)
    @test p_dist !== nothing

    p_pdf = plot_random_effects_pdf(res; mcmc_draws = 6, mcmc_warmup = 3)
    @test p_pdf !== nothing

    p_scatter = plot_random_effects_scatter(res; mcmc_draws = 6)
    @test p_scatter !== nothing
end

@testset "plot_random_effects MCMC constants_re" begin
    dm = _PRE_CONST_RE_DM
    constants_re = (; η = (; B = 0.0))
    res = fit_model(
        dm, NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
        constants_re = constants_re
    )

    p_dist = plot_random_effect_distributions(
        res; flow_plot = :kde, flow_samples = 200, mcmc_draws = 5
    )
    @test p_dist !== nothing

    p_dist_hist = plot_random_effect_distributions(
        res; flow_plot = :hist, flow_samples = 200, flow_bins = 10, mcmc_draws = 5
    )
    @test p_dist_hist !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res)
    @test p_std_sc !== nothing

    p_pit_hist = plot_random_effect_pit(
        res; mcmc_draws = 5, show_hist = true, show_kde = false, show_qq = false
    )
    @test p_pit_hist !== nothing
end

@testset "plot_random_effects Laplace NormalizingPlanarFlow RE" begin
    res = fx_npf_laplace()

    p_dist = plot_random_effect_distributions(res; flow_plot = :kde, flow_samples = 50)
    @test p_dist !== nothing

    p_dist_hist = plot_random_effect_distributions(
        res; flow_plot = :hist, flow_samples = 50, flow_bins = 10
    )
    @test p_dist_hist !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res, flow_samples = 50)
    @test p_std_sc !== nothing

    p_pit_hist = plot_random_effect_pit(
        res; show_hist = true, show_kde = false, show_qq = false, flow_samples = 50
    )
    @test p_pit_hist !== nothing
end

@testset "plot_random_effects MCMC multivariate NormalizingPlanarFlow RE" begin
    res = fx_npf2_mcmc()

    p_dist = plot_random_effect_distributions(
        res; flow_plot = :kde, flow_samples = 50, mcmc_draws = 5
    )
    @test p_dist !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res; flow_samples = 50)
    @test p_std_sc !== nothing
end

@testset "plot_random_effects Laplace RE with constant covariates" begin
    res = fx_recov_laplace()

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res; x_covariate = :Age)
    @test p_std_sc !== nothing
end

@testset "plot_random_effects MCMC RE with constant covariates" begin
    res = fx_recov_mcmc()

    p_dist = plot_random_effect_distributions(res)
    @test p_dist !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res; x_covariate = :Age)
    @test p_std_sc !== nothing
end

@testset "plot_random_effects MCMC NormalizingPlanarFlow RE" begin
    res = fx_npf_mcmc()

    p_dist = plot_random_effect_distributions(
        res; flow_plot = :kde, flow_samples = 50, mcmc_draws = 5
    )
    @test p_dist !== nothing

    p_dist_hist = plot_random_effect_distributions(
        res; flow_plot = :hist, flow_samples = 50, flow_bins = 10, mcmc_draws = 5
    )
    @test p_dist_hist !== nothing

    p_std = plot_random_effect_standardized(res; flow_samples = 50)
    @test p_std !== nothing

    p_std_sc = plot_random_effect_standardized_scatter(res; flow_samples = 50)
    @test p_std_sc !== nothing

    p_pit_hist = plot_random_effect_pit(
        res; mcmc_draws = 5, show_hist = true,
        show_kde = false, show_qq = false, flow_samples = 50
    )
    @test p_pit_hist !== nothing

    p_pit_kde = plot_random_effect_pit(
        res; mcmc_draws = 5, show_hist = false,
        show_kde = true, show_qq = false, flow_samples = 50
    )
    @test p_pit_kde !== nothing

    p_pit_qq = plot_random_effect_pit(
        res; mcmc_draws = 5, show_hist = false,
        show_kde = false, show_qq = true, flow_samples = 50
    )
    @test p_pit_qq !== nothing

    # data without the level that the fit pins
    fit_pin = fit_model(
        fx_npf_dm(), NoLimits.MCMC(; sampler = NUTS(5, 0.3), turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false));
        constants_re = (; η_flow = (; B = [0.0])), rng = Xoshiro(21)
    )
    no_B = DataModel(fx_npf_model(), filter(:ID => !=(:B), fx_npf_df()); primary_id = :ID, time_col = :t)
    @test plot_random_effect_distributions(fit_pin; dm = no_B, flow_samples = 50, mcmc_draws = 2) !== nothing
end

@testset "plot_random_effects MLE error" begin
    @test_throws ErrorException plot_random_effect_distributions(fx_mle())
end
