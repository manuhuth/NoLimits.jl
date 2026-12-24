using Test
using NoLimits
using CairoMakie
using ComponentArrays
import AlgebraOfGraphics  # the plotting extension needs Makie AND AlgebraOfGraphics
using DataFrames
using Distributions
using Random
using Turing

# Note: "plot_vpc basic" and "plot_vpc validation errors"
# have been moved to integration_plotting.jl (shared fixtures).

@testset "plot_vpc ode" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0, lower = 0.001, upper = 1.1)
            σ = RealNumber(0.01, scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t) + 0.001 * z, σ)
        end
    end

    df = DataFrame(ID = [1, 1, 1], t = [0.0, 0.5, 1.0], z = [40.0, 10.0, 70.0], y = [1.0, 0.95, 0.9])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test plot_vpc(res; n_simulations = 5, n_bins = 3) !== nothing

    # x_axis_feature applies to ODE models on the observation rows (#532)
    @test NoLimits.get_residuals(res; x_axis_feature = :z).x == df.z
    θ = NoLimits.get_params(res; scale = :untransformed)
    η_vec = NoLimits._default_random_effects_from_dm(dm, NamedTuple(), θ)
    # the concretely typed vector of a model without random effects is accepted directly
    sim_x, _ = NoLimits._simulate_obs(dm, θ, η_vec, :y, Random.Xoshiro(1), :z)
    @test only(sim_x) == df.z
    scatter_x(fig) = sort(
        [
            Float64(p[1]) for ax in fig.content if ax isa CairoMakie.Axis
                for pl in ax.scene.plots if pl isa CairoMakie.Scatter
                for p in CairoMakie.Makie.to_value(pl[1])
        ]
    )
    vpc_z = plot_vpc(res; x_axis_feature = :z, n_simulations = 5, n_bins = 2)
    @test scatter_x(vpc_z) == sort(df.z)
    @test scatter_x(plot_fits(res; x_axis_feature = :z)) == sort(df.z)
    # unknown names are rejected as for models without differential equations
    @test_throws "must be a varying covariate" NoLimits.get_residuals(res; x_axis_feature = :no_such_col)
    @test_throws "must be a varying covariate" plot_vpc(res; x_axis_feature = :no_such_col, n_simulations = 2)
    @test_throws "must be a varying covariate" plot_fits(res; x_axis_feature = :no_such_col)
end

@testset "plot_vpc skips missing observed outcomes (regression)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(-0.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @formulas begin
            y ~ Normal(a + b * z, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], z = [0.1, 0.2, 0.1, 0.2],
        y = Union{Missing, Float64}[0.15, missing, 0.14, missing]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    @test plot_vpc(res; n_simulations = 5, n_bins = 2) !== nothing
    @test plot_vpc(res; x_axis_feature = :z, n_simulations = 5, n_bins = 2) !== nothing

    # draws at rows whose outcome is missing do not enter the simulated bands
    θ = NoLimits.get_params(res; scale = :untransformed)
    η_vec = NoLimits._eta_vec_from_levels(dm, Dict{Symbol, Dict{Any, Any}}())
    sim_x, sim_vals = NoLimits._simulate_obs(dm, θ, η_vec, :y, MersenneTwister(1), nothing)
    @test sim_x == [[0.0], [0.0]]
    @test length.(sim_vals) == [1, 1]
end

@testset "plot_vpc discrete mcmc random effects" begin
    model_bern = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3, prior = Normal(1.0, 10.0))
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 2.0); column = :ID)
        end
        @formulas begin
            p = logistic(a * t + z + η)
            y ~ Bernoulli(p)
        end
    end
    df_bern = DataFrame(
        ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        z = [0.1, 0.2, 0.1, 0.2, 0.1, 0.2], y = [0, 1, 0, 1, 0, 1]
    )
    dm_bern = DataModel(model_bern, df_bern; primary_id = :ID, time_col = :t)
    res_bern = fit_model(
        dm_bern,
        MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test plot_vpc(res_bern; n_simulations = 5, n_bins = 3, mcmc_draws = 5) !== nothing

    # Randomized PIT of a discrete outcome on posterior draws: one uniform per observation
    # shared by all draws; independent per-draw uniforms average to the interval midpoint.
    rd = get_residuals(res_bern; residuals = [:pit], return_draw_level = true, mcmc_warmup = 0)
    u_of(y, p, pit) = y == 0 ? pit / (1 - p) : (pit - (1 - p)) / p
    for r in unique(rd.row)
        sub = rd[rd.row .== r, :]
        u = [u_of(sub.y[k], sub.fitted[k], sub.pit[k]) for k in 1:nrow(sub)]
        @test nrow(sub) >= 2
        @test maximum(u) - minimum(u) < 1.0e-8
    end

    model_pois = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1, prior = Normal(1.0, 10.0))
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 0.3); column = :ID)
        end
        @formulas begin
            λ = exp(a * z + η)
            y ~ Poisson(λ)
        end
    end
    df_pois = DataFrame(
        ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        z = [0.1, 0.2, 0.1, 0.2, 0.1, 0.2], y = [1, 2, 1, 2, 1, 3]
    )
    dm_pois = DataModel(model_pois, df_pois; primary_id = :ID, time_col = :t)
    res_pois = fit_model(
        dm_pois,
        MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test plot_vpc(res_pois; n_simulations = 5, n_bins = 3, mcmc_draws = 5) !== nothing
end

# y values of all lines of a VPC
_vpc_line_y(fig) = [
    Float64(p[2]) for ax in fig.content if ax isa CairoMakie.Axis
        for pl in ax.scene.plots if pl isa CairoMakie.Lines
        for p in CairoMakie.Makie.to_value(pl[1])
]

@testset "plot_vpc MCMC random effects" begin
    # fx_mcmc_re is a scalar-RE MCMC fit (priors, 20 samples): exercises the
    # MCMC-RE VPC branch incl. mcmc_draws/mcmc_warmup.
    res = fx_mcmc_re()
    @test plot_vpc(res; n_simulations = 5, n_bins = 3, mcmc_draws = 5, mcmc_warmup = 3) !==
        nothing
    # Each dataset has new random effects, so the bands follow ω and not the fitted individuals.
    wide = fit_model(
        fx_re_prior_dm(), NoLimits.MCMC(; turing_kwargs = (n_samples = 20, n_adapt = 10, progress = false));
        constants = (; ω = 20.0), rng = Random.Xoshiro(2)
    )
    @test any(y -> abs(y) > 10, _vpc_line_y(plot_vpc(wide; n_bins = 3)))
    # BayesVEM: one dataset per draw of the posterior, not all at its mean
    bv = fit_model(fx_re_prior_dm(), NoLimits.BayesVEM(); rng = Random.Xoshiro(1))
    @test_logs (:info, r"posterior draws") match_mode = :any plot_vpc(bv; mcmc_draws = 5, n_bins = 3)
    θs = NoLimits._posterior_theta_draws(bv, fx_re_prior_dm(), 5, Random.Xoshiro(1))
    d = NoLimits.sample_posterior(bv; n_draws = 5, rng = Random.Xoshiro(1), return_names = true)
    @test [θ.ω for θ in θs] ≈ d.draws[:, findfirst(==("ω"), string.(d.names))]
    @test allunique(θ.ω for θ in θs)
    # a fit without its data
    bv = fit_model(fx_re_prior_dm(), NoLimits.BayesVEM(); rng = Random.Xoshiro(1), store_data_model = false)
    @test plot_vpc(bv; dm = fx_re_prior_dm(), mcmc_draws = 5, n_bins = 3) !== nothing
end

@testset "plot_vpc constants_re and unsupported serialization" begin
    res = fx_constre_laplace()
    @test plot_vpc(res; n_simulations = 5, n_bins = 2) !== nothing
    @test_throws ArgumentError plot_vpc(res; serialization = :unsupported)
end

@testset "plot_vpc on a Laplace RE fit" begin
    # Moved from coverage_gap_tests.jl (path coverage for the RE-fit VPC branch).
    @test plot_vpc(fx_fixre_laplace(); n_simulations = 20, seed = 7) !== nothing
end

@testset "plot_vpc internals use row-specific random effects for varying non-ODE groups" begin
    dm = fx_varyre_dm()
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    level_vals = Dict{Symbol, Dict{Any, Any}}(
        :η_year => Dict{Any, Any}(
            :A => 0.1, :B => 0.4, :C => 0.3
        )
    )
    η_vec = NoLimits._eta_vec_from_levels(dm, level_vals)
    sim_x, sim_vals = NoLimits._simulate_obs(dm, θ, η_vec, :y, MersenneTwister(1), nothing)
    @test sim_x[1] == [0.0, 1.0, 2.0]
    @test sim_x[2] == [0.0, 1.0]
    @test sim_vals[1] ≈ [0.1, 0.4, 0.4] atol = 1.0e-3
    @test sim_vals[2] ≈ [0.1, 0.3] atol = 1.0e-3
end

@testset "plot_vpc classifies the outcome at the first observed row" begin
    # the type check evaluated the outcome at t = 0, which a model may not define
    df = DataFrame(ID = [1, 1, 2, 2], t = [2.0, 3.0, 2.0, 3.0], y = [0.4, 0.5, 0.4, 0.5])
    dm = DataModel(fx_nore_model(), df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    d = NoLimits._representative_dist(dm, :y, :t; θ = θ)
    @test mean(d) ≈ θ.a + θ.b * 2.0
    @test mean(NoLimits._representative_dist(dm, :y, :t; θ = θ .+ 1.0)) ≈
        (θ.a + 1.0) + (θ.b + 1.0) * 2.0
end

@testset "VPC bins are drawn at the mean x of their data" begin
    # quantile edges of tied sampling times fall between the times
    x = repeat([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0], 10)
    edges = NoLimits._bin_edges_quantile(x, 8)
    @test NoLimits._bin_centers(x, edges) ≈ [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
    # an empty bin falls back to the edge midpoint
    @test NoLimits._bin_centers([0.0, 0.1, 3.0], [0.0, 1.0, 2.0, 3.0]) ≈ [0.05, 1.5, 3.0]
    # tied times with unequal counts (dropout): one bin per time, none empty
    times = [0.0, 0.5, 1.0, 3.0, 6.0, 12.0]
    for counts in ([20, 20, 20, 20, 6, 3], fill(20, 6))
        xt = reduce(vcat, [fill(t, c) for (t, c) in zip(times, counts)])
        nb = NoLimits._resolve_n_bins(xt, nothing)
        et = NoLimits._bin_edges_quantile(xt, nb)
        bt = NoLimits._assign_bins(xt, et)
        @test length(et) - 1 == nb == 6
        @test [count(==(b), bt) for b in 1:nb] == counts
        @test NoLimits._bin_centers(xt, et) ≈ times
    end
    # fewer bins than times: empty bins are dropped, the others keep their data
    xt = reduce(vcat, [fill(t, c) for (t, c) in zip(1.0:12.0, [50; fill(2, 11)])])
    et = NoLimits._bin_edges_quantile(xt, 10)
    @test all(b -> any(==(b), NoLimits._assign_bins(xt, et)), 1:(length(et) - 1))
    @test length(et) - 1 < 10
    xt = [fill(10.0, 30); 11.0; fill(12.0, 60)]
    bt = NoLimits._assign_bins(xt, NoLimits._bin_edges_quantile(xt, 2))
    @test bt == [fill(1, 31); fill(2, 60)]
end

@testset "kernel VPC quantiles survive a degenerate bandwidth (#250.2)" begin
    # Constant x makes the default bandwidth zero; pooling must replace the 0/0 weights.
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    for bw in (0.0, -1.0, NaN)
        sm = NoLimits._kernel_quantiles(fill(2.0, 5), y, [2.0], bw, [10.0, 50.0, 90.0])
        @test all(v -> all(isfinite, v), values(sm))
        @test sm[50.0][1] ≈ 3.0
    end
    @test NoLimits._kernel_quantiles(
        [0.0, 1.0], y[1:2], [0.0, 1.0], 0.5, [50.0]
    )[50.0] == [1.0, 2.0]
end

# AlgebraOfGraphics layout (#383): one panel per observable, one figure-level legend,
# composable panels with return_panel.
_vpc_axes(fig) = [a for a in fig.content if a isa CairoMakie.Axis]
_vpc_legends(fig) = [l for l in fig.content if l isa CairoMakie.Legend]
_vpc_legend_labels(leg) = [
    string(CairoMakie.Makie.to_value(e.label)) for g in leg.entrygroups[] for e in last(g)
]
# line style of the first line element of each legend entry (`nothing` for markers only)
function _vpc_legend_linestyles(leg)
    out = Any[]
    for g in leg.entrygroups[], e in last(g)
        ls = [el for el in e.elements if el isa CairoMakie.LineElement]
        push!(out, isempty(ls) ? nothing : CairoMakie.Makie.to_value(first(ls).attributes[:linestyle]))
    end
    return filter(!isnothing, out)
end

@testset "plot_vpc AoG layout and legend" begin
    res = fx_laplace()
    fig = plot_vpc(res; n_simulations = 5, n_bins = 3, obs_percentiles_method = :quantile)
    @test fig isa CairoMakie.Figure
    @test length(_vpc_axes(fig)) == 1
    legs = _vpc_legends(fig)
    @test length(legs) == 1
    labs = _vpc_legend_labels(only(legs))
    # one colour per source; median solid, outer percentiles merged into one dashed entry
    @test labs == ["obs", "obs median", "obs 5–95%", "sim median", "sim 5–95%"]
    @test _vpc_legend_linestyles(only(legs)) == [:solid, :dash, :solid, :dash]
    ax = only(_vpc_axes(fig))
    @test CairoMakie.Makie.to_value(ax.xlabel) == "Time"
    lines = [pl for pl in ax.scene.plots if pl isa CairoMakie.Lines]
    # three bins of the sampling times 0, 1, 2: vertices at the times, not edge midpoints
    line_x = [Float64(pt[1]) for pl in lines for pt in CairoMakie.Makie.to_value(pl[1])]
    @test sort(unique(round.(line_x; digits = 5))) == [0.0, 1.0, 2.0]
    # Makie stores the converted line style (`nothing`/a pattern vector, or from Makie
    # 0.24.16 a `Linestyle` wrapper that defines `==` but not `hash`), so compare with `==`
    # against Makie's own conversion of :solid / :dash instead of hashing (`unique`).
    to_ls(ls) = CairoMakie.Makie.convert_attribute(ls, CairoMakie.Makie.key"linestyle"())
    solid, dash = to_ls(:solid), to_ls(:dash)
    @test solid != dash
    styles = [CairoMakie.Makie.to_value(pl.linestyle) for pl in lines]
    colors = [CairoMakie.Makie.to_value(pl.color) for pl in lines]
    # median solid and outer pair dashed, for each of the two sources
    @test length(lines) == 4
    @test count(==(solid), styles) == 2
    @test count(==(dash), styles) == 2
    # one colour per source: each colour carries one solid and one dashed line
    @test length(unique(colors)) == 2
    @test all(unique(colors)) do c
        sort([styles[i] == dash for i in eachindex(lines) if colors[i] == c]) == [false, true]
    end

    # the kernel method labels the observed percentiles in the same way
    kern = plot_vpc(res; n_simulations = 5, n_bins = 3, obs_percentiles_method = :kernel)
    @test _vpc_legend_labels(only(_vpc_legends(kern))) ==
        ["obs", "obs median", "obs 5–95%", "sim median", "sim 5–95%"]
    # without a bandwidth the default bins the observed percentiles like the simulated
    # ones (#532); the kernel lines differ
    line_pts(f) = [
        Float64.(collect(pt)) for pl in only(_vpc_axes(f)).scene.plots if pl isa CairoMakie.Lines
            for pt in CairoMakie.Makie.to_value(pl[1])
    ]
    dflt = plot_vpc(res; n_simulations = 5, n_bins = 3)
    @test isequal(line_pts(dflt), line_pts(fig))
    @test !isequal(line_pts(dflt), line_pts(kern))
    # smoothed simulated percentiles (bandwidth) as well
    smooth = plot_vpc(res; n_simulations = 5, n_bins = 3, bandwidth = 0.5)
    @test _vpc_legend_labels(only(_vpc_legends(smooth))) ==
        ["obs", "obs median", "obs 5–95%", "sim median", "sim 5–95%"]
    # the entries name the requested outer percentiles; no median entry without 50
    p1090 = plot_vpc(
        res; n_simulations = 5, n_bins = 3, percentiles = [10, 90],
        obs_percentiles_method = :quantile
    )
    @test _vpc_legend_labels(only(_vpc_legends(p1090))) == ["obs", "obs 10–90%", "sim 10–90%"]
    # more than three percentiles: inner pairs get the next line style
    p5 = plot_vpc(
        res; n_simulations = 5, n_bins = 3, percentiles = [5, 25, 50, 75, 95],
        show_obs_points = false
    )
    leg5 = only(_vpc_legends(p5))
    @test _vpc_legend_labels(leg5) == [
        "obs median", "obs 5–95%", "obs 25–75%", "sim median", "sim 5–95%", "sim 25–75%",
    ]
    @test _vpc_legend_linestyles(leg5) == [:solid, :dash, :dashdot, :solid, :dash, :dashdot]

    panel = plot_vpc(res; n_simulations = 5, n_bins = 3, return_panel = true)
    ext = Base.get_extension(NoLimits, :NoLimitsMakieExt)
    @test panel isa ext.AoGPanel
    combined = combine_plots([panel, panel]; ncols = 2)
    @test length(_vpc_axes(combined)) == 2
    @test length(_vpc_legends(combined)) == 1

    # user kwargs win
    custom = plot_vpc(
        res; n_simulations = 5, n_bins = 3,
        kwargs_subplot = (; ylabel = "custom"), kwargs_layout = (; size = (700, 500))
    )
    @test CairoMakie.Makie.to_value(only(_vpc_axes(custom)).ylabel) == "custom"
    @test Tuple(custom.scene.viewport[].widths) == (700, 500)
    @test_throws ErrorException plot_vpc(res; n_simulations = 5, ncols = 0)
    # `kwargs_plot` was renamed to `kwargs_layout` (as in every other plot function)
    @test_throws MethodError plot_vpc(res; n_simulations = 5, kwargs_plot = (; size = (700, 500)))
end

@testset "plot_vpc count outcome keeps the per-point PMF colours and a legend entry" begin
    res = fx_pois_laplace()
    fig = plot_vpc(res; n_simulations = 5, n_bins = 3)
    ax = only(_vpc_axes(fig))
    pmf = [
        pl for pl in ax.scene.plots if pl isa CairoMakie.Scatter &&
            CairoMakie.Makie.to_value(pl.color) isa AbstractVector{<:Real}
    ]
    @test length(pmf) == 1
    probs = CairoMakie.Makie.to_value(only(pmf).color)
    @test all(p -> 0 <= p <= 1, probs)
    labs = _vpc_legend_labels(only(_vpc_legends(fig)))
    @test "sim PMF" in labs
    # discrete outcomes draw no percentile lines, so no median / interval entries
    @test !any(l -> occursin("median", l) || occursin("–", l), labs)
end

# A Pooled fit holds ω at its start value, which must not enter the bands.
@testset "plot_vpc of a Pooled fit does not depend on the start of ω" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            ω = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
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
    df = DataFrame(ID = repeat(1:6, inner = 3), t = repeat([0.0, 1.0, 2.0], 6))
    df.y = 1.0 .+ 0.8 .* randn(Random.Xoshiro(1), 18)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    bands = map((0.5, 5.0)) do ω
        res = fit_model(dm, NoLimits.Pooled(); theta_0_untransformed = (; ω))
        @test NoLimits.get_params(res; scale = :untransformed).ω ≈ ω
        lines(; kw...) = _vpc_line_y(plot_vpc(res; n_simulations = 20, n_bins = 2, kw...))
        # individuals that the fit has not seen
        dm_new = DataModel(model, transform(df, :ID => ByRow(i -> i + 10) => :ID); primary_id = :ID, time_col = :t)
        @test isequal(lines(; dm = dm_new), lines())
        lines()
    end
    @test !isempty(bands[1])
    @test isequal(round.(bands[1]; digits = 5), round.(bands[2]; digits = 5))
end
