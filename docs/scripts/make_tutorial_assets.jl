# Generates static figures (PNG) and captured text outputs for the documentation
# tutorials. Each tutorial function mirrors the corresponding markdown EXACTLY so
# that the embedded assets match the code a reader would run.
#
# Usage from the repository root, in the docs environment:
#   julia --project=docs docs/scripts/make_tutorial_assets.jl            # all
#   julia --project=docs docs/scripts/make_tutorial_assets.jl t1 t2 t8   # selected
#
# Assets are written to docs/src/tutorials/figures/<slug>/.
#
# `ttext` and `timage` need Enzyme, which is not in docs/Project.toml and not in the default
# run: use a copy of the docs environment with Enzyme added, and start Julia with 4 threads.

using NoLimits
using CSV
using CensoredDistributions
using Copulas
using DataFrames
using Distributions
using Downloads
using Random
using LinearAlgebra
using OrdinaryDiffEq
using SciMLBase
using SimpleChains
using Turing
using CairoMakie
using AlgebraOfGraphics
using Optimization
using OptimizationOptimJL
using LineSearches
using Lux
using ComponentArrays
using Statistics
# Enzyme from another environment on the load path may not load with the docs Manifest.
try
    @eval using Enzyme
catch err
    @info "Enzyme not loaded; the tutorials ttext and timage are unavailable." err
end

const DOCS_ROOT = normpath(joinpath(@__DIR__, ".."))
const TUT_DIR = joinpath(DOCS_ROOT, "src", "tutorials")
const FIG_ROOT = joinpath(TUT_DIR, "figures")

include(joinpath(TUT_DIR, "_data_loaders.jl"))

slug_dir(slug) = (d = joinpath(FIG_ROOT, slug); mkpath(d); d)
fig(slug, name) = joinpath(slug_dir(slug), string(name, ".png"))

function txt(slug, name, obj)
    path = joinpath(slug_dir(slug), string(name, ".txt"))
    open(path, "w") do io
        print(io, rstrip(repr(MIME("text/plain"), obj)))
    end
    @info "  text  -> $(relpath(path, DOCS_ROOT))"
    return obj
end

function note_png(slug, name)
    p = fig(slug, name)
    @info "  fig   -> $(relpath(p, DOCS_ROOT))" exists = isfile(p)
    return p
end

# ----------------------------------------------------------------------------- #
# Tutorial 1: Nonlinear random-effects model across multiple methods (Orange)
# ----------------------------------------------------------------------------- #
function tutorial1()
    slug = "t1"
    Random.seed!(42)

    df = load_orange()
    txt(slug, "df_head", first(df, 8))

    model = @Model begin
        @helpers begin
            softplus(u) = u > 20 ? u : log1p(exp(u))
        end

        @covariates begin
            age = Covariate()
        end

        @fixedEffects begin
            phi1 = RealNumber(30.0, prior = LogNormal(log(30.0), 0.3), calculate_se = true)
            log_vmax = RealNumber(5.0, prior = Normal(5.0, 0.35), calculate_se = true)
            phi3 = RealNumber(
                700.0, prior = LogNormal(log(700.0), 0.3), calculate_se = true
            )
            omega = RealNumber(
                0.3, scale = :log, prior = LogNormal(log(0.155), 0.35), calculate_se = true
            )
            sigma = RealNumber(
                0.3, scale = :log, prior = LogNormal(log(0.113), 0.3), calculate_se = true
            )
        end

        @randomEffects begin
            vmax_i = RandomEffect(LogNormal(log_vmax, omega); column = :Tree)
        end

        @formulas begin
            mu_raw = phi1 + (vmax_i - phi1) / (1 + exp(-(age - phi3) / 100))
            mu = softplus(mu_raw) + 1.0e-6
            circumference ~ LogNormal(log(mu), sigma)
        end
    end
    txt(slug, "model_summary", NoLimits.summarize(model))

    dm = DataModel(model, df; primary_id = :Tree, time_col = :age)

    laplace_method = NoLimits.Laplace(;
        multistart_n = 0, multistart_k = 0, optim_kwargs = (maxiters = 120,)
    )

    mcem_method = NoLimits.MCEM(;
        maxiters = 20,
        sample_schedule = i -> min(60 + 20 * (i - 1), 220),
        optim_kwargs = (maxiters = 200,),
        progress = false
    )

    saem_method = NoLimits.SAEM()

    mcmc_method = NoLimits.MCMC(;
        sampler = NUTS(0.75),
        progress = false,
        turing_kwargs = (n_samples = 1000, n_adapt = 500, progress = false)
    )

    serialization = SciMLBase.EnsembleThreads()
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    res_laplace = fit_model(
        dm, laplace_method; serialization = serialization, rng = Random.Xoshiro(11)
    )
    res_mcem = fit_model(
        dm, mcem_method; serialization = serialization, rng = Random.Xoshiro(12)
    )
    res_saem = fit_model(
        dm, saem_method; serialization = serialization, rng = Random.Xoshiro(13)
    )
    res_mcmc = fit_model(
        dm, mcmc_method; serialization = serialization, rng = Random.Xoshiro(14)
    )

    txt(slug, "fit_summary_laplace", NoLimits.summarize(res_laplace))
    txt(slug, "fit_summary_mcem", NoLimits.summarize(res_mcem))
    txt(slug, "fit_summary_saem", NoLimits.summarize(res_saem))
    txt(slug, "fit_summary_mcmc", NoLimits.summarize(res_mcmc))

    objectives = (
        laplace = NoLimits.get_objective(res_laplace),
        mcem = NoLimits.get_objective(res_mcem),
        saem = NoLimits.get_objective(res_saem),
    )
    txt(slug, "objectives", objectives)

    param_comparison = compare_parameters(
        res_laplace, res_mcem, res_saem, res_mcmc;
        labels = ["Laplace", "MCEM", "SAEM", "MCMC"]
    )
    txt(slug, "param_comparison", param_comparison)

    inds = collect(1:min(2, length(dm.individuals)))

    plot_fits(
        res_laplace; observable = :circumference, individuals_idx = inds, ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_laplace")
    )
    plot_fits(
        res_mcem; observable = :circumference, individuals_idx = inds, ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_mcem")
    )
    plot_fits(
        res_saem; observable = :circumference, individuals_idx = inds, ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_saem")
    )
    plot_fits(
        res_mcmc; observable = :circumference, individuals_idx = inds, ncols = 2,
        shared_x_axis = true, shared_y_axis = true, plot_mcmc_quantiles = true,
        mcmc_quantiles = [5, 95], mcmc_warmup = 500, mcmc_draws = 300,
        rng = Random.Xoshiro(201), save_path = fig(slug, "p_fit_mcmc")
    )

    plot_observation_distributions(
        res_laplace; observables = :circumference, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_laplace")
    )
    plot_observation_distributions(
        res_mcem; observables = :circumference, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_mcem")
    )
    plot_observation_distributions(
        res_saem; observables = :circumference, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_saem")
    )
    plot_observation_distributions(
        res_mcmc; observables = :circumference, individuals_idx = 1,
        obs_rows = 1, mcmc_warmup = 500, mcmc_draws = 300,
        rng = Random.Xoshiro(202), save_path = fig(slug, "p_obs_mcmc")
    )

    uq_laplace = compute_uq(
        res_laplace; method = :wald, vcov = :hessian, pseudo_inverse = true,
        serialization = serialization, n_draws = 400, rng = Random.Xoshiro(101)
    )
    uq_mcem = compute_uq(
        res_mcem; method = :wald, vcov = :hessian, re_approx = :laplace,
        pseudo_inverse = true, serialization = serialization, n_draws = 400, rng = Random.Xoshiro(102)
    )
    uq_saem = compute_uq(
        res_saem; method = :wald, vcov = :hessian, re_approx = :laplace,
        pseudo_inverse = true, serialization = serialization, n_draws = 400, rng = Random.Xoshiro(103)
    )
    uq_mcmc = compute_uq(
        res_mcmc; method = :chain, serialization = serialization,
        mcmc_warmup = 500, mcmc_draws = 300, rng = Random.Xoshiro(104)
    )

    plot_uq_distributions(
        uq_laplace; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq_laplace")
    )
    plot_uq_distributions(
        uq_mcem; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq_mcem")
    )
    plot_uq_distributions(
        uq_saem; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq_saem")
    )
    plot_uq_distributions(
        uq_mcmc; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq_mcmc")
    )

    txt(slug, "fit_uq_summary_laplace", NoLimits.summarize(res_laplace, uq_laplace))
    txt(slug, "fit_uq_summary_mcem", NoLimits.summarize(res_mcem, uq_mcem))
    txt(slug, "fit_uq_summary_saem", NoLimits.summarize(res_saem, uq_saem))
    txt(slug, "fit_uq_summary_mcmc", NoLimits.summarize(res_mcmc, uq_mcmc))
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial 2: ODE model with input events (MCEM) -- Theophylline
# ----------------------------------------------------------------------------- #
function tutorial2()
    slug = "t2"
    Random.seed!(123)

    theoph_df = load_theoph()

    function build_theoph_event_df(tbl::DataFrame)
        df = DataFrame(
            id = Int[], t = Float64[], AMT = Float64[], EVID = Int[],
            CMT = Union{String, Missing}[], RATE = Float64[],
            y1 = Union{Float64, Missing}[], _event_order = Int[]
        )
        for g in groupby(tbl, :Subject)
            id = Int(first(g.Subject))
            amt = Float64(first(g.Wt)) * Float64(first(g.Dose))
            push!(df, (id, 0.0, amt, 1, "depot", 0.0, missing, 0))
            g_sorted = sort(DataFrame(g), :Time)
            for row in eachrow(g_sorted)
                push!(
                    df, (id, Float64(row.Time), 0.0, 0, missing, 0.0, Float64(row.conc), 1)
                )
            end
        end
        sort!(df, [:id, :t, :_event_order])
        select!(df, Not(:_event_order))
        return df
    end

    df = build_theoph_event_df(theoph_df)
    txt(slug, "df_head", first(df, 12))

    model_raw = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            tka = RealNumber(0.45, prior = Uniform(0.1, 5.0), calculate_se = true)
            tcl = RealNumber(1.0, prior = Uniform(0.1, 5.0), calculate_se = true)
            tv = RealNumber(3.45, prior = Uniform(0.1, 5.0), calculate_se = true)
            omega1 = RealNumber(
                1.0, scale = :log, prior = Uniform(0.0, 2.0), calculate_se = true
            )
            omega2 = RealNumber(
                1.0, scale = :log, prior = Uniform(0.0, 2.0), calculate_se = true
            )
            omega3 = RealNumber(
                1.0, scale = :log, prior = Uniform(0.0, 2.0), calculate_se = true
            )
            sigma_eps = RealNumber(
                1.0, scale = :log, prior = Uniform(0.0, 2.0), calculate_se = true
            )
        end
        @randomEffects begin
            eta = RandomEffect(
                MvNormal([0.0, 0.0, 0.0], Diagonal([omega1, omega2, omega3]));
                column = :id
            )
        end
        @preDifferentialEquation begin
            ka = exp(tka + eta[1])
            cl = exp(tcl + eta[2])
            v = exp(tv + eta[3])
        end
        @DifferentialEquation begin
            D(depot) ~ -ka * depot
            D(center) ~ ka * depot - cl / v * center
        end
        @initialDE begin
            depot = 0.0
            center = 0.0
        end
        @formulas begin
            y1 ~ Normal(center(t) / v, sigma_eps)
        end
    end

    model = set_solver_config(
        model_raw; saveat_mode = :saveat, alg = Tsit5(),
        kwargs = (abstol = 1.0e-6, reltol = 1.0e-6)
    )
    txt(slug, "model_summary", NoLimits.summarize(model))

    dm = DataModel(
        model, df; primary_id = :id, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    mcem_method = NoLimits.MCEM(;
        maxiters = 12,
        sample_schedule = i -> min(60 + 20 * (i - 1), 260),
        optim_kwargs = (maxiters = 220,),
        progress = false
    )
    serialization = SciMLBase.EnsembleThreads()

    res_mcem = fit_model(
        dm, mcem_method; serialization = serialization, rng = Random.Xoshiro(33)
    )
    txt(slug, "fit_objective", (objective = NoLimits.get_objective(res_mcem),))
    txt(slug, "fit_result_summary", NoLimits.summarize(res_mcem))

    params = NoLimits.get_params(res_mcem; scale = :untransformed)
    txt(
        slug, "params",
        (tka = params.tka, tcl = params.tcl, tv = params.tv, sigma_eps = params.sigma_eps)
    )

    plot_fits(
        res_mcem; observable = :y1, individuals_idx = [1, 2], ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_mcem")
    )
    plot_observation_distributions(
        res_mcem; observables = :y1, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_mcem")
    )

    uq_mcem = compute_uq(
        res_mcem; method = :wald, vcov = :hessian, re_approx = :laplace,
        pseudo_inverse = true, serialization = serialization, n_draws = 400, rng = Random.Xoshiro(44)
    )
    plot_uq_distributions(
        uq_mcem; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq_mcem")
    )
    txt(slug, "fit_uq_summary_mcem", NoLimits.summarize(res_mcem, uq_mcem))
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial 3: Neural differential-equation components (SAEM) -- Theophylline
# ----------------------------------------------------------------------------- #
function tutorial3()
    slug = "t3"
    Random.seed!(321)

    theoph_df = load_theoph()
    function build_theoph_non_event_df(tbl::DataFrame)
        df = DataFrame(
            ID = Int.(tbl.Subject), t = Float64.(tbl.Time),
            y = Float64.(tbl.conc), d = Float64.(tbl.Wt .* tbl.Dose)
        )
        sort!(df, [:ID, :t])
        return df
    end
    df = build_theoph_non_event_df(theoph_df)
    txt(slug, "df_head", first(df, 10))

    width_nn = 2
    chain_A1 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))
    chain_A2 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))
    chain_C1 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))
    chain_C2 = SimpleChain(static(1), TurboDense(tanh, width_nn), TurboDense(identity, 1))

    model_raw = @Model begin
        @helpers begin
            softplus(u) = u > 20 ? u : log1p(exp(u))
        end
        @covariates begin
            t = Covariate()
            d = ConstantCovariate(constant_on = :ID)
        end
        @fixedEffects begin
            sigma = RealNumber(
                1.0, scale = :log, prior = LogNormal(log(1.0), 0.5), calculate_se = true
            )
            zA1 = NNParameters(chain_A1; function_name = :NNA1, calculate_se = false)
            zA2 = NNParameters(chain_A2; function_name = :NNA2, calculate_se = false)
            zC1 = NNParameters(chain_C1; function_name = :NNC1, calculate_se = false)
            zC2 = NNParameters(chain_C2; function_name = :NNC2, calculate_se = false)
        end
        @randomEffects begin
            etaA1 = RandomEffect(MvNormal(zA1, Diagonal(ones(length(zA1)))); column = :ID)
            etaA2 = RandomEffect(MvNormal(zA2, Diagonal(ones(length(zA2)))); column = :ID)
            etaC1 = RandomEffect(MvNormal(zC1, Diagonal(ones(length(zC1)))); column = :ID)
            etaC2 = RandomEffect(MvNormal(zC2, Diagonal(ones(length(zC2)))); column = :ID)
        end
        @DifferentialEquation begin
            a_A(t) = softplus(depot)
            x_C(t) = softplus(center)
            fA1(t) = softplus(NNA1([t / 24], etaA1)[1])
            fA2(t) = softplus(NNA2([a_A(t)], etaA2)[1])
            fC1(t) = -softplus(NNC1([x_C(t)], etaC1)[1])
            fC2(t) = softplus(NNC2([t / 24], etaC2)[1])
            D(depot) ~ -d * fA1(t) - fA2(t)
            D(center) ~ d * fA1(t) + fA2(t) + fC1(t) + d * fC2(t)
        end
        @initialDE begin
            depot = d
            center = 0.0
        end
        @formulas begin
            y ~ Normal(center(t), sigma)
        end
    end

    model = set_solver_config(
        model_raw; saveat_mode = :saveat,
        alg = AutoTsit5(Rosenbrock23()), kwargs = (abstol = 1.0e-2, reltol = 1.0e-2)
    )
    txt(slug, "model_summary", NoLimits.summarize(model))

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    saem_method = NoLimits.SAEM()
    serialization = SciMLBase.EnsembleThreads()

    res_saem = fit_model(
        dm, saem_method; serialization = serialization, rng = Random.Xoshiro(21)
    )
    txt(
        slug,
        "fit_objective",
        (
            objective = NoLimits.get_objective(res_saem),
            n_params = length(NoLimits.get_params(res_saem; scale = :untransformed)),
        )
    )
    txt(slug, "fit_summary_saem", NoLimits.summarize(res_saem))

    plot_fits(
        res_saem; observable = :y, individuals_idx = [1, 2], ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_saem")
    )
    plot_observation_distributions(
        res_saem; observables = :y, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_saem")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial 4: SoftTree differential-equation components (SAEM) -- Theophylline
# ----------------------------------------------------------------------------- #
function tutorial4()
    slug = "t4"
    Random.seed!(654)

    theoph_df = load_theoph()
    function build_theoph_non_event_df(tbl::DataFrame)
        df = DataFrame(
            ID = Int.(tbl.Subject), t = Float64.(tbl.Time),
            y = Float64.(tbl.conc), d = Float64.(tbl.Wt .* tbl.Dose)
        )
        sort!(df, [:ID, :t])
        return df
    end
    df = build_theoph_non_event_df(theoph_df)
    txt(slug, "df_head", first(df, 10))

    depth_st = 2
    model_raw = @Model begin
        @helpers begin
            softplus(u) = u > 20 ? u : log1p(exp(u))
        end
        @covariates begin
            t = Covariate()
            d = ConstantCovariate(constant_on = :ID)
        end
        @fixedEffects begin
            sigma = RealNumber(
                1.0, scale = :log, prior = LogNormal(log(1.0), 0.5), calculate_se = true
            )
            gA1 = SoftTreeParameters(
                1, depth_st; function_name = :STA1, calculate_se = false
            )
            gA2 = SoftTreeParameters(
                1, depth_st; function_name = :STA2, calculate_se = false
            )
            gC1 = SoftTreeParameters(
                1, depth_st; function_name = :STC1, calculate_se = false
            )
            gC2 = SoftTreeParameters(
                1, depth_st; function_name = :STC2, calculate_se = false
            )
        end
        @randomEffects begin
            etaA1 = RandomEffect(MvNormal(gA1, Diagonal(ones(length(gA1)))); column = :ID)
            etaA2 = RandomEffect(MvNormal(gA2, Diagonal(ones(length(gA2)))); column = :ID)
            etaC1 = RandomEffect(MvNormal(gC1, Diagonal(ones(length(gC1)))); column = :ID)
            etaC2 = RandomEffect(MvNormal(gC2, Diagonal(ones(length(gC2)))); column = :ID)
        end
        @DifferentialEquation begin
            a_A(t) = softplus(depot)
            x_C(t) = softplus(center)
            fA1(t) = softplus(STA1([t / 24], etaA1)[1])
            fA2(t) = softplus(STA2([a_A(t)], etaA2)[1])
            fC1(t) = -softplus(STC1([x_C(t)], etaC1)[1])
            fC2(t) = softplus(STC2([t / 24], etaC2)[1])
            D(depot) ~ -d * fA1(t) - fA2(t)
            D(center) ~ d * fA1(t) + fA2(t) + fC1(t) + d * fC2(t)
        end
        @initialDE begin
            depot = d
            center = 0.0
        end
        @formulas begin
            y ~ Normal(center(t), sigma)
        end
    end

    model = set_solver_config(
        model_raw; saveat_mode = :saveat,
        alg = AutoTsit5(Rosenbrock23()), kwargs = (abstol = 1.0e-2, reltol = 1.0e-2)
    )
    txt(slug, "model_summary", NoLimits.summarize(model))

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    saem_method = NoLimits.SAEM()
    serialization = SciMLBase.EnsembleThreads()

    res_saem = fit_model(
        dm, saem_method; serialization = serialization, rng = Random.Xoshiro(31)
    )
    txt(
        slug,
        "fit_objective",
        (
            objective = NoLimits.get_objective(res_saem),
            n_params = length(NoLimits.get_params(res_saem; scale = :untransformed)),
        )
    )
    txt(slug, "fit_summary_saem", NoLimits.summarize(res_saem))

    plot_fits(
        res_saem; observable = :y, individuals_idx = [1, 2], ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_saem")
    )
    plot_observation_distributions(
        res_saem; observables = :y, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_saem")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial 5: Seizure counts with Poisson and NegativeBinomial (MCEM) -- epil
# ----------------------------------------------------------------------------- #
function tutorial5()
    slug = "t5"
    Random.seed!(2026)

    function build_epilepsy_long_df(tbl::DataFrame)
        df = DataFrame(
            Subject = Int.(tbl.subject), Period = Int.(tbl.period), Trt = string.(tbl.trt),
            Base = Int.(tbl.base), Age = Int.(tbl.age), seizures = Int.(tbl.y)
        )
        sort!(df, [:Subject, :Period])
        df.trt_active = ifelse.(df.Trt .== "progabide", 1.0, 0.0)
        df.base_log = log1p.(float.(df.Base))
        df.base_log .-= mean(df.base_log)
        df.age_log = log1p.(float.(df.Age))
        df.age_log .-= mean(df.age_log)
        df.period_f = float.(df.Period)
        df.period_centered = df.period_f .- 1.0
        df.trt_period_centered = df.trt_active .* df.period_centered
        return df
    end

    epil_df = load_epil()
    df = build_epilepsy_long_df(epil_df)
    txt(slug, "df_head", first(df, 10))

    model_poisson = @Model begin
        @helpers begin
            safe_exp(x) = exp(clamp(x, -20.0, 20.0))
            linpred(x, β) = dot(
                [
                    x.base_log, x.age_log, x.trt_active,
                    x.period_centered, x.trt_period_centered,
                ], β
            )
        end
        @covariates begin
            period_f = Covariate()
            x = CovariateVector(
                [
                    :base_log, :age_log, :trt_active, :period_centered, :trt_period_centered,
                ]
            )
        end
        @fixedEffects begin
            beta0 = RealNumber(0.1, calculate_se = true)
            beta = RealVector([0.5, -0.1, -0.2, -0.05, -0.04], calculate_se = true)
            omega = RealNumber(0.5, scale = :log, calculate_se = true)
        end
        @randomEffects begin
            eta = RandomEffect(Normal(0.0, omega); column = :Subject)
        end
        @formulas begin
            log_rate = beta0 + linpred(x, beta) + eta
            lambda = safe_exp(log_rate)
            seizures ~ Poisson(lambda)
        end
    end
    txt(slug, "model_poisson_summary", NoLimits.summarize(model_poisson))

    dm_poisson = DataModel(model_poisson, df; primary_id = :Subject, time_col = :period_f)

    mcem_method = NoLimits.MCEM(;
        maxiters = 200,
        sample_schedule = i -> min(20 + 10 * (i - 1), 200),
        optim_kwargs = (maxiters = 80,),
        louis_draws = 5000,
        progress = false
    )
    serialization = SciMLBase.EnsembleThreads()
    txt(slug, "dm_poisson_summary", NoLimits.summarize(dm_poisson))

    res_poisson = fit_model(
        dm_poisson, mcem_method; serialization = serialization, rng = Random.Xoshiro(21)
    )
    txt(slug, "res_poisson_summary", NoLimits.summarize(res_poisson))

    plot_fits(
        res_poisson; observable = :seizures, individuals_idx = [1, 2], ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_poisson")
    )
    plot_observation_distributions(
        res_poisson; observables = :seizures, individuals_idx = 1,
        obs_rows = [1, 2], save_path = fig(slug, "p_obs_poisson")
    )

    uq_poisson = compute_uq(
        res_poisson; method = :wald, n_draws = 100, level = 0.95, rng = Random.Xoshiro(151)
    )
    txt(slug, "uq_poisson_summary", NoLimits.summarize(uq_poisson))
    txt(slug, "res_uq_poisson_summary", NoLimits.summarize(res_poisson, uq_poisson))
    plot_uq_distributions(uq_poisson; save_path = fig(slug, "p_uq_poisson"))

    model_nb = @Model begin
        @helpers begin
            safe_exp(x) = exp(clamp(x, -20.0, 20.0))
            linpred(x, β) = dot(
                [
                    x.base_log, x.age_log, x.trt_active,
                    x.period_centered, x.trt_period_centered,
                ], β
            )
        end
        @covariates begin
            period_f = Covariate()
            x = CovariateVector(
                [
                    :base_log, :age_log, :trt_active, :period_centered, :trt_period_centered,
                ]
            )
        end
        @fixedEffects begin
            beta0 = RealNumber(0.1, calculate_se = true)
            beta = RealVector([0.5, -0.1, -0.2, -0.05, -0.04], calculate_se = true)
            omega = RealNumber(0.5, scale = :log, calculate_se = true)
            log_r = RealNumber(log(5.0), calculate_se = true)
        end
        @randomEffects begin
            eta = RandomEffect(Normal(0.0, omega); column = :Subject)
        end
        @formulas begin
            log_rate = beta0 + linpred(x, beta) + eta
            lambda = safe_exp(log_rate)
            r = exp(log_r) + 1.0e-6
            p = clamp(r / (r + lambda), 1.0e-8, 1.0 - 1.0e-8)
            seizures ~ NegativeBinomial(r, p)
        end
    end
    txt(slug, "model_nb_summary", NoLimits.summarize(model_nb))

    dm_nb = DataModel(model_nb, df; primary_id = :Subject, time_col = :period_f)
    res_nb = fit_model(
        dm_nb, mcem_method; serialization = serialization, rng = Random.Xoshiro(22)
    )
    txt(slug, "dm_nb_summary", NoLimits.summarize(dm_nb))
    txt(slug, "res_nb_summary", NoLimits.summarize(res_nb))

    plot_fits(
        res_nb; observable = :seizures, individuals_idx = [1, 2], ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_nb")
    )
    plot_observation_distributions(
        res_nb; observables = :seizures, individuals_idx = 1,
        obs_rows = [1, 2], save_path = fig(slug, "p_obs_nb")
    )

    uq_nb = compute_uq(
        res_nb; method = :wald, n_draws = 100, level = 0.95, rng = Random.Xoshiro(152)
    )
    txt(slug, "uq_nb_summary", NoLimits.summarize(uq_nb))
    txt(slug, "res_uq_nb_summary", NoLimits.summarize(res_nb, uq_nb))
    plot_uq_distributions(uq_nb; save_path = fig(slug, "p_uq_nb"))

    ll_poisson = get_marginal_likelihood(res_poisson)
    ll_nb = get_marginal_likelihood(res_nb)
    txt(
        slug,
        "objectives",
        (
            poisson_loglik = ll_poisson,
            nb_loglik = ll_nb,
            difference = ll_nb - ll_poisson,
        )
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial 6: Left-censored nonlinear model (Laplace) -- virload50
# ----------------------------------------------------------------------------- #
function tutorial6()
    slug = "t6"
    Random.seed!(2026)

    df = load_virload50()
    select!(df, [:ID, :Time, :Log_VL, :cens])
    df.ID = string.(df.ID)
    df.Time = Float64.(df.Time)
    df.Log_VL = Float64.(df.Log_VL)
    df.cens = Int.(df.cens)
    sort!(df, [:ID, :Time])
    txt(
        slug,
        "data_overview",
        (
            n_rows = nrow(df), n_subjects = length(unique(df.ID)), n_censored = count(
                ==(1), df.cens
            ),
        )
    )

    model = @Model begin
        @covariates begin
            Time = Covariate()
        end
        @fixedEffects begin
            beta_A = RealNumber(9.9, calculate_se = true)
            beta_B = RealNumber(5.0, calculate_se = true)
            beta_k1 = RealNumber(-1.9, calculate_se = true)
            beta_k2 = RealNumber(-5.3, calculate_se = true)
            omega_A = RealNumber(0.4, scale = :log, calculate_se = true)
            sigma = RealNumber(0.25, scale = :log, calculate_se = true)
        end
        @randomEffects begin
            logA_i = RandomEffect(Normal(beta_A, omega_A); column = :ID)
        end
        @formulas begin
            V_i = exp(logA_i) * exp(-exp(beta_k1) * Time) + exp(beta_B) * exp(-exp(beta_k2) * Time)
            mu = log10(V_i)
            Log_VL ~ censored(Normal(mu, sigma), lower = 1.7, upper = Inf)
        end
    end
    txt(slug, "model_summary", NoLimits.summarize(model))

    dm = DataModel(model, df; primary_id = :ID, time_col = :Time)
    laplace_method = NoLimits.Laplace(;
        optim_kwargs = (maxiters = 400,),
        multistart_n = 0, multistart_k = 0
    )
    serialization = SciMLBase.EnsembleThreads()
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    res = fit_model(
        dm, laplace_method; serialization = serialization, rng = Random.Xoshiro(7003)
    )
    txt(slug, "res_summary", NoLimits.summarize(res))

    plot_fits(
        res; observable = :Log_VL, individuals_idx = [1, 2], ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit")
    )
    plot_observation_distributions(
        res; observables = :Log_VL, individuals_idx = 1,
        obs_rows = [1, 2], save_path = fig(slug, "p_obs")
    )

    uq = compute_uq(
        res; method = :wald, n_draws = 800, level = 0.95, rng = Random.Xoshiro(153)
    )
    txt(slug, "uq_summary", NoLimits.summarize(uq))
    txt(slug, "res_uq_summary", NoLimits.summarize(res, uq))
    plot_uq_distributions(
        uq; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial 7: Copula random effects, simulate and recover (Laplace)
# ----------------------------------------------------------------------------- #
function tutorial7()
    slug = "t7"
    Random.seed!(2026)

    truth_model = @Model begin
        @fixedEffects begin
            mu1 = RealNumber(0.8, calculate_se = true)
            mu2 = RealNumber(-0.5, calculate_se = true)
            s = RealNumber(0.4, scale = :log, calculate_se = true)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            D = RandomEffect(
                Copulas.SklarDist(
                    Copulas.ClaytonCopula(2, 3.0),
                    (Normal(mu1, 0.9), Normal(mu2, 0.6))
                );
                column = :ID
            )
        end
        @formulas begin
            y ~ Normal(D[1] + D[2] * t, s)
        end
    end
    txt(slug, "model_summary", NoLimits.summarize(truth_model))

    n_id, n_t = 120, 6
    template = DataFrame(
        ID = repeat(1:n_id, inner = n_t),
        t = repeat(collect(0.0:(n_t - 1)), n_id), y = zeros(n_id * n_t)
    )
    dm_truth = DataModel(truth_model, template; primary_id = :ID, time_col = :t)
    dm = simulate_data_model(dm_truth; rng = Random.Xoshiro(20))
    txt(slug, "df_head", first(get_df(dm), 8))
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    serialization = SciMLBase.EnsembleThreads()
    res = fit_model(
        dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 300,));
        serialization = serialization, rng = Random.Xoshiro(11)
    )
    txt(slug, "res_summary", NoLimits.summarize(res))

    plot_random_effect_pairplot(res; save_path = fig(slug, "p_pair"))
    plot_fits(
        res; observable = :y, individuals_idx = [1, 2], ncols = 2,
        save_path = fig(slug, "p_fit")
    )

    uq = compute_uq(
        res; method = :wald, n_draws = 800, level = 0.95, rng = Random.Xoshiro(153)
    )
    txt(slug, "res_uq_summary", NoLimits.summarize(res, uq))
    plot_uq_distributions(
        uq; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial 8: Interval-censored (binned) outcomes (Laplace)
# ----------------------------------------------------------------------------- #
function tutorial_intcens()
    slug = "t8"
    Random.seed!(2026)

    model = @Model begin
        @fixedEffects begin
            beta0 = RealNumber(12.0, calculate_se = true)
            beta1 = RealNumber(0.35, scale = :log, calculate_se = true)
            omega = RealNumber(0.8, scale = :log, calculate_se = true)
            sigma = RealNumber(0.4, scale = :log, calculate_se = true)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            eta = RandomEffect(Normal(0.0, omega); column = :ID)
        end
        @formulas begin
            mu = (beta0 + eta) * exp(-beta1 * t)
            y ~ interval_censored(Normal(mu, sigma), 1.0)
        end
    end
    txt(slug, "model_summary", NoLimits.summarize(model))

    n_id, n_t = 60, 6
    template = DataFrame(
        ID = repeat(1:n_id, inner = n_t),
        t = repeat(collect(0.0:(n_t - 1)), n_id), y = zeros(n_id * n_t)
    )
    dm_truth = DataModel(model, template; primary_id = :ID, time_col = :t)
    dm = simulate_data_model(dm_truth; rng = Random.Xoshiro(20))
    txt(slug, "df_head", first(get_df(dm), 8))
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    serialization = SciMLBase.EnsembleThreads()
    res = fit_model(
        dm, NoLimits.Laplace(; optim_kwargs = (maxiters = 300,));
        serialization = serialization, rng = Random.Xoshiro(11)
    )
    txt(slug, "res_summary", NoLimits.summarize(res))

    naive_model = @Model begin
        @fixedEffects begin
            beta0 = RealNumber(12.0)
            beta1 = RealNumber(0.35, scale = :log)
            omega = RealNumber(0.8, scale = :log)
            sigma = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            eta = RandomEffect(Normal(0.0, omega); column = :ID)
        end
        @formulas begin
            mu = (beta0 + eta) * exp(-beta1 * t)
            y ~ Normal(mu, sigma)
        end
    end
    dm_naive = DataModel(naive_model, get_df(dm); primary_id = :ID, time_col = :t)
    res_naive = fit_model(
        dm_naive, NoLimits.Laplace(; optim_kwargs = (maxiters = 300,));
        serialization = serialization, rng = Random.Xoshiro(11)
    )

    p_cens = NoLimits.get_params(res; scale = :untransformed)
    p_naive = NoLimits.get_params(res_naive; scale = :untransformed)
    txt(
        slug, "comparison",
        DataFrame(
            parameter = ["beta0", "beta1", "omega", "sigma"],
            truth = [12.0, 0.35, 0.8, 0.4],
            interval_censored = round.(
                [p_cens.beta0, p_cens.beta1, p_cens.omega, p_cens.sigma]; digits = 4
            ),
            naive_normal = round.(
                [p_naive.beta0, p_naive.beta1, p_naive.omega, p_naive.sigma]; digits = 4
            )
        )
    )

    plot_fits(
        res; observable = :y, plot_func = median, individuals_idx = [1, 2],
        ncols = 2, save_path = fig(slug, "p_fit")
    )
    plot_observation_distributions(
        res; observables = :y, individuals_idx = 1,
        obs_rows = [1, 2], save_path = fig(slug, "p_obs")
    )

    uq = compute_uq(
        res; method = :wald, n_draws = 800, level = 0.95, rng = Random.Xoshiro(153)
    )
    txt(slug, "res_uq_summary", NoLimits.summarize(res, uq))
    plot_uq_distributions(
        uq; scale = :natural, plot_type = :density, show_legend = false,
        save_path = fig(slug, "p_uq")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Fixed-Effects Tutorial 1: Nonlinear longitudinal model (MLE + MAP) -- Orange
# ----------------------------------------------------------------------------- #
function tutorial8()
    slug = "fe1"
    Random.seed!(202)

    df = load_orange()
    txt(slug, "df_head", first(df, 8))

    model = @Model begin
        @covariates begin
            age = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(200.0, prior = Normal(200.0, 50.0), calculate_se = true)
            k = RealNumber(0.005, prior = Normal(0.005, 0.005), calculate_se = true)
            t0 = RealNumber(700.0, prior = Normal(700.0, 200.0), calculate_se = true)
            σ = RealNumber(
                25.0, scale = :log, prior = LogNormal(log(25.0), 0.5), calculate_se = true
            )
        end
        @formulas begin
            μ = a / (1 + exp(-k * (age - t0)))
            circumference ~ Normal(μ, σ)
        end
    end
    txt(slug, "model_summary", NoLimits.summarize(model))

    dm = DataModel(model, df; primary_id = :Tree, time_col = :age)
    mle_method = NoLimits.MLE(; optim_kwargs = (maxiters = 500,))
    map_method = NoLimits.MAP(; optim_kwargs = (maxiters = 500,))
    serialization = SciMLBase.EnsembleThreads()
    txt(slug, "dm_summary", NoLimits.summarize(dm))

    res_mle = fit_model(
        dm, mle_method; serialization = serialization, rng = Random.Xoshiro(41)
    )
    res_map = fit_model(
        dm, map_method; serialization = serialization, rng = Random.Xoshiro(42)
    )
    txt(
        slug,
        "objectives",
        (
            objective_mle = NoLimits.get_objective(res_mle),
            objective_map = NoLimits.get_objective(res_map),
        )
    )
    txt(slug, "fit_summary_mle", NoLimits.summarize(res_mle))
    txt(slug, "fit_summary_map", NoLimits.summarize(res_map))

    θ_mle = NoLimits.get_params(res_mle; scale = :untransformed)
    θ_map = NoLimits.get_params(res_map; scale = :untransformed)
    txt(slug, "params", (mle = θ_mle, map = θ_map))

    inds = [1, 2]
    plot_fits(
        res_mle; observable = :circumference, individuals_idx = inds, ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_mle")
    )
    plot_fits(
        res_map; observable = :circumference, individuals_idx = inds, ncols = 2,
        shared_x_axis = true, shared_y_axis = true, save_path = fig(slug, "p_fit_map")
    )
    plot_observation_distributions(
        res_mle; observables = :circumference, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_mle")
    )
    plot_observation_distributions(
        res_map; observables = :circumference, individuals_idx = 1,
        obs_rows = 1, save_path = fig(slug, "p_obs_map")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Fixed-Effects Tutorial 2: Variational inference (VI) -- synthetic
# ----------------------------------------------------------------------------- #
function tutorial9()
    slug = "fe2"
    Random.seed!(123)

    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C, :D, :D],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.45, -0.05, 0.2, 0.0, 0.33, -0.08, 0.26]
    )

    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.0, prior = Normal(0.0, 1.0))
            b = RealNumber(0.3, prior = Normal(0.0, 1.0))
            sigma = RealNumber(0.2, scale = :log, prior = LogNormal(-1.5, 0.3))
        end
        @formulas begin
            y ~ Normal(a + b * t, sigma)
        end
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res_vi = fit_model(
        dm, VI(; turing_kwargs = (max_iter = 350, family = :meanfield, progress = false)),
        rng = Random.Xoshiro(10)
    )

    txt(slug, "fit_summary", NoLimits.summarize(res_vi))

    draws_named = sample_posterior(
        res_vi; n_draws = 200, rng = Random.Xoshiro(11), return_names = true
    )
    txt(slug, "draws", (size(draws_named.draws), first(draws_named.names, 3)))

    uq_vi = compute_uq(
        res_vi; method = :chain, level = 0.95, mcmc_draws = 150, rng = Random.Xoshiro(12)
    )
    txt(slug, "uq_summary", NoLimits.summarize(res_vi, uq_vi))

    plot_fits(
        res_vi; observable = :y, individuals_idx = [1, 2], ncols = 2,
        plot_mcmc_quantiles = true, mcmc_draws = 120, rng = Random.Xoshiro(13),
        save_path = fig(slug, "p_fit_vi")
    )
    plot_observation_distributions(
        res_vi; observables = :y, individuals_idx = 1,
        obs_rows = 1, mcmc_draws = 120, rng = Random.Xoshiro(14),
        save_path = fig(slug, "p_obs_vi")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# Tutorial md1: Building custom estimators on the method-developer API
# ----------------------------------------------------------------------------- #

# Top-level so they mirror the markdown a reader copies (Part 2 + Part 3).
function closed_form_em(
        dm; θ_start = get_θ0_untransformed(get_fixed(get_model(dm))),
        n_iter = 30
    )
    fe = get_fixed(get_model(dm))
    inv_transform = get_inverse_transform(fe)
    θ = copy(θ_start)
    θt0 = get_transform(fe)(θ)

    _, batches, cc = build_re_batch_infos(dm, NamedTuple())
    cache = build_likelihood_cache(dm; force_saveat = true)
    history = [(σ = NamedTuple(θ).σ, ω = NamedTuple(θ).ω)]

    for _ in 1:n_iter
        # E-step: exact Gaussian posterior per batch - modes b* (= mean here), then Σ = (−H)⁻¹.
        modes = empirical_bayes(dm, θ)
        covs = [
            empirical_bayes_covariance(
                    dm, θ, batches[bi], modes[bi];
                    const_cache = cc, cache = cache
                ) for bi in eachindex(batches)
        ]

        # M-step: exact expected complete-data log-likelihood for a quadratic joint,
        # Q(θ) = Σ_batch [ joint(θ, m) + ½·tr(Σ · ∇²_b joint(θ, m)) ].
        function negQ(θt_vec, _)
            θn = symmetrize_psd_parameters(
                dm,
                inv_transform(ComponentArray(θt_vec, getaxes(θt0)))
            )
            acc = zero(eltype(θt_vec))
            for bi in eachindex(batches)
                m, Σ = modes[bi], covs[bi]
                Σ === nothing && continue
                jl = complete_data_loglikelihood(
                    dm, batches[bi], θn, m;
                    const_cache = cc, cache = cache
                )
                H = complete_data_loglikelihood_hessian(
                    dm, batches[bi], θn, m;
                    const_cache = cc, cache = cache
                )
                acc += jl + 0.5 * tr(Σ * H)
            end
            return -acc
        end

        prob = OptimizationProblem(
            OptimizationFunction(negQ, AutoForwardDiff()),
            collect(get_transform(fe)(θ))
        )
        sol = solve(prob, LBFGS(linesearch = BackTracking()); iterations = 50)
        θ = inv_transform(ComponentArray(sol.u, getaxes(θt0)))
        push!(history, (σ = NamedTuple(θ).σ, ω = NamedTuple(θ).ω))
    end
    return θ, history
end

# Part 1 quick path: a complete estimator on the FitContext convenience layer.
struct MyEM <: FittingMethod
    n_iter::Int
end
MyEM(; n_iter = 25) = MyEM(n_iter)
NoLimits.uq_family(::MyEM) = :wald_re      # inherit random-effect Wald intervals

function NoLimits.fit_method(
        dm, m::MyEM, args...; theta_0_untransformed = nothing,
        kwargs...
    )
    ctx = build_fit_context(dm)
    θ = something(theta_0_untransformed, initial_parameters(ctx))
    sol = nothing
    for _ in 1:(m.n_iter)
        modes = empirical_bayes(ctx, θ)                    # E-step: posterior modes b* ...
        covs = empirical_bayes_covariance(ctx, θ, modes)   # ... and covariance Σ = (−H)⁻¹
        θ, sol = optimize_parameters(ctx; θ_start = θ) do θn  # M-step, natural scale
            -sum(
                complete_data_loglikelihood(ctx, bi, θn, modes[bi]) +
                    0.5 * tr(
                        covs[bi] *
                        complete_data_loglikelihood_hessian(ctx, bi, θn, modes[bi])
                    )
                    for bi in eachindex(get_batch_infos(ctx))
            )
        end
    end
    return build_fit_result(
        ctx, m, θ; kind = :frequentist_re,
        objective = -laplace_marginal(ctx, θ), iterations = m.n_iter,
        converged = SciMLBase.successful_retcode(sol)
    )
end

# A bespoke estimator embedded in fit_model: keeps its own type, packages the result
# with build_fit_result, and opts into Wald UQ via the uq_family trait.
struct ClosedFormEM <: FittingMethod
    n_iter::Int
end
ClosedFormEM(; n_iter = 30) = ClosedFormEM(n_iter)
NoLimits.uq_family(::ClosedFormEM) = :wald_re
function NoLimits.fit_method(
        dm, m::ClosedFormEM, args...;
        constants_re = NamedTuple(), store_data_model = true,
        theta_0_untransformed = nothing, kwargs...
    )
    θ0 = theta_0_untransformed === nothing ?
        get_θ0_untransformed(get_fixed(get_model(dm))) : theta_0_untransformed
    θ, _ = closed_form_em(dm; θ_start = θ0, n_iter = m.n_iter)
    return build_fit_result(
        dm, m, θ; kind = :frequentist_re,
        objective = -laplace_marginal(dm, θ), iterations = m.n_iter,
        eb_modes = empirical_bayes(dm, θ; constants_re = constants_re),
        store_data_model = store_data_model, fit_args = args
    )
end

function tutorial_md1()
    slug = "md1"
    Random.seed!(1)

    # ── Part 1: Monte-Carlo EM with a Metropolis-Hastings E-step ──────────────
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
            ω = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            b = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + b, σ)
        end
    end

    n_id, n_obs = 30, 6
    df = DataFrame(
        ID = repeat(1:n_id; inner = n_obs),
        t = repeat(collect(range(0.0, 1.0; length = n_obs)), n_id),
        y = zeros(n_id * n_obs)
    )
    dm = simulate_data_model(
        DataModel(model, df; primary_id = :ID, time_col = :t);
        rng = MersenneTwister(42)
    )

    # ── Part 1: quick path (FitContext) ───────────────────────────────────────
    res_quick = fit_model(dm, MyEM())
    txt(slug, "quick_summary", NoLimits.summarize(res_quick))

    # Start the optimiser away from the data-generating values (a = 1, σ = ω = 0.5)
    # so the EM path has somewhere to travel and convergence is visible.
    θ0 = get_θ0_untransformed(get_fixed(get_model(dm)))
    θ_start = copy(θ0)
    θ_start.a = 0.0
    θ_start.σ = 1.0
    θ_start.ω = 1.0

    function mcem_from_scratch(
            dm; θ_start, n_iter = 20, n_samples = 100,
            rng = MersenneTwister(0)
        )
        fe = get_fixed(get_model(dm))
        inv_transform = get_inverse_transform(fe)
        θ = copy(θ_start)
        θt0 = get_transform(fe)(θ)

        _, batches, cc = build_re_batch_infos(dm, NamedTuple())
        cache = build_likelihood_cache(dm; force_saveat = true)
        history = [NamedTuple(θ)]

        for _ in 1:n_iter
            # E-step: Metropolis-Hastings draws from the exact conditional posterior
            # p(b | y, θ). MH returns unweighted draws, so the Q-function is a plain
            # average over them (no importance weights).
            samples = sample_random_effect_draws(
                dm, θ; method = :mcmc,
                sampler = MH(), n_samples = n_samples, rng = rng
            )
            draws = [get_draws(s) for s in samples]

            # Q(θ) = Σ_batch mean_draw complete_data_loglikelihood. The joint carries the RE
            # prior, so a, σ and ω are all updated in this one M-step.
            function negQ(θt_vec, _)
                θn = symmetrize_psd_parameters(
                    dm,
                    inv_transform(ComponentArray(θt_vec, getaxes(θt0)))
                )
                acc = zero(eltype(θt_vec))
                for bi in eachindex(batches)
                    D = draws[bi]
                    n_draw = size(D, 2)
                    for m in axes(D, 2)
                        acc += complete_data_loglikelihood(
                            dm, batches[bi], θn, view(D, :, m);
                            const_cache = cc, cache = cache
                        ) / n_draw
                    end
                end
                return -acc
            end

            prob = OptimizationProblem(
                OptimizationFunction(negQ, AutoForwardDiff()),
                collect(get_transform(fe)(θ))
            )
            sol = solve(prob, LBFGS(linesearch = BackTracking()); iterations = 50)
            θ = inv_transform(ComponentArray(sol.u, getaxes(θt0)))
            push!(history, NamedTuple(θ))
        end
        return θ, history
    end

    θ_mcem, hist_mcem = mcem_from_scratch(dm; θ_start = θ_start)
    txt(slug, "mcem_params", NamedTuple(θ_mcem))

    res_mcem = fit_model(
        dm, MCEM(; maxiters = 25);
        serialization = EnsembleSerial(), rng = MersenneTwister(1)
    )
    txt(slug, "mcem_builtin", get_params(res_mcem; scale = :untransformed))

    ref = get_params(res_mcem; scale = :untransformed)
    fig1 = Figure(size = (620, 380))
    ax = CairoMakie.Axis(fig1[1, 1]; xlabel = "EM iteration", ylabel = "estimate")
    its = 0:(length(hist_mcem) - 1)
    lines!(ax, its, [h.σ for h in hist_mcem]; label = "σ")
    lines!(ax, its, [h.ω for h in hist_mcem]; label = "ω")
    hlines!(ax, [ref.σ, ref.ω]; color = :gray, linestyle = :dash)
    axislegend(ax)
    save(fig(slug, "p_mcem"), fig1)

    # ── Part 2: Closed-form-posterior EM (linear-Gaussian NN model) ────────────
    chain = Chain(Dense(1, 6, tanh), Dense(6, 1))
    nn_model = @Model begin
        @fixedEffects begin
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            σ = RealNumber(0.4, scale = :log)
            ω = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @randomEffects begin
            b = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(b + NN1([x], ζ)[1], σ)
        end
    end

    rng = MersenneTwister(1)
    m_id, m_obs = 25, 8
    df_nn = DataFrame(
        ID = repeat(1:m_id; inner = m_obs),
        t = repeat(collect(range(0.0, 1.0; length = m_obs)), m_id),
        x = randn(rng, m_id * m_obs), y = zeros(m_id * m_obs)
    )
    dm_nn = simulate_data_model(
        DataModel(nn_model, df_nn; primary_id = :ID, time_col = :t);
        rng = MersenneTwister(7)
    )

    # DGP parameters (θ0_nn.ζ draws the true effect curve); start the fit off them.
    θ0_nn = get_θ0_untransformed(get_fixed(get_model(dm_nn)))
    θ_start_nn = copy(θ0_nn)
    θ_start_nn.σ = 1.0
    θ_start_nn.ω = 1.0

    θ_cf, hist_cf = closed_form_em(dm_nn; θ_start = θ_start_nn)
    txt(slug, "cfem_params", (σ = NamedTuple(θ_cf).σ, ω = NamedTuple(θ_cf).ω))

    res_lap = fit_model(dm_nn, NoLimits.Laplace(); serialization = EnsembleSerial())
    p = get_params(res_lap; scale = :untransformed)
    txt(slug, "cfem_laplace", (σ = p.σ, ω = p.ω))

    # Recovered effect function against the covariate x: fitted NN1(x; ζ̂) vs the
    # data-generating NN1(x; ζ_true), over the observed data.
    funs = get_model_funs(nn_model)
    sim_nn = get_df(dm_nn)
    xs = collect(range(minimum(sim_nn.x), maximum(sim_nn.x); length = 200))
    fitted = [funs.NN1([xi], θ_cf.ζ)[1] for xi in xs]
    truef = [funs.NN1([xi], θ0_nn.ζ)[1] for xi in xs]

    fig2 = Figure(size = (620, 380))
    ax2 = CairoMakie.Axis(fig2[1, 1]; xlabel = "x", ylabel = "y")
    scatter!(ax2, sim_nn.x, sim_nn.y; color = (:gray, 0.5), markersize = 6, label = "data")
    lines!(ax2, xs, truef; color = :black, linestyle = :dash, label = "true f(x)")
    lines!(ax2, xs, fitted; color = :dodgerblue, linewidth = 2, label = "fitted f(x)")
    axislegend(ax2; position = :rb)
    save(fig(slug, "p_fit_x"), fig2)

    # ── Part 3: Closed-form EM vs Monte-Carlo EM on the same model ─────────────
    # The Part-1 linear model is also linear-Gaussian, so closed_form_em applies to
    # `dm` directly. Both target the same Q-function: MH-MCEM approximates it by
    # sampling (a noisy path), the closed-form EM evaluates it exactly (a smooth one).
    θ_cf_lin, hist_cf_lin = closed_form_em(dm; θ_start = θ_start, n_iter = 25)
    txt(
        slug, "compare",
        (
            mh_mcem = NamedTuple(θ_mcem),
            closed_form = NamedTuple(θ_cf_lin),
            builtin_mcem = get_params(res_mcem; scale = :untransformed),
        )
    )

    fig3 = Figure(size = (620, 380))
    ax3 = CairoMakie.Axis(fig3[1, 1]; xlabel = "EM iteration", ylabel = "σ estimate")
    lines!(
        ax3, 0:(length(hist_cf_lin) - 1), [h.σ for h in hist_cf_lin];
        color = :seagreen, linewidth = 2, label = "closed-form EM"
    )
    lines!(
        ax3, 0:(length(hist_mcem) - 1), [h.σ for h in hist_mcem];
        color = :dodgerblue, label = "MH Monte-Carlo EM"
    )
    hlines!(ax3, [ref.σ]; color = :gray, linestyle = :dash, label = "built-in MCEM")
    axislegend(ax3)
    save(fig(slug, "p_compare"), fig3)

    # ── Part 4: embedding the estimator in fit_model ──────────────────────────
    res_embed = fit_model(dm, ClosedFormEM(; n_iter = 30); serialization = EnsembleSerial())
    txt(slug, "embed_summary", NoLimits.summarize(res_embed))
    uq_embed = compute_uq(res_embed; method = :wald, pseudo_inverse = true)
    txt(slug, "embed_uq", NoLimits.summarize(res_embed, uq_embed))
    plot_fits(
        res_embed; observable = :y, individuals_idx = [1, 2], ncols = 2,
        save_path = fig(slug, "p_embed")
    )
    return nothing
end

# ----------------------------------------------------------------------------- #
# ----------------------------------------------------------------------------- #
# Quickstart page (assets live in docs/src/figures/qs, beside the quickstart page)
# ----------------------------------------------------------------------------- #
function quickstart()
    dir = mkpath(joinpath(DOCS_ROOT, "src", "figures", "qs"))
    Random.seed!(42)

    model = @Model begin
        @fixedEffects begin
            A0 = RealNumber(10.0, scale = :log)
            k = RealNumber(0.5, scale = :log)
            omega = RealNumber(0.3, scale = :log)
            sigma = RealNumber(0.5, scale = :log)
        end

        @covariates begin
            time = Covariate()
        end

        @randomEffects begin
            eta = RandomEffect(Normal(0.0, omega); column = :ID)
        end

        @formulas begin
            pred = A0 * exp(eta) * exp(-k * time)
            y ~ Normal(pred, sigma)
        end
    end

    df = DataFrame(
        ID = repeat([:s1, :s2, :s3, :s4], inner = 4),
        time = repeat([0.0, 1.0, 2.0, 4.0], outer = 4),
        y = [
            10.2, 6.1, 3.6, 1.4,
            12.5, 7.8, 4.9, 1.9,
            8.1, 4.9, 3.0, 1.1,
            11.0, 6.5, 4.1, 1.6,
        ]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :time)
    res = fit_model(dm, NoLimits.Laplace(); rng = Random.Xoshiro(1))

    for (name, obj) in (
            "fit_summary" => NoLimits.summarize(res),
            "params" => get_params(res; scale = :untransformed),
            "random_effects" => get_random_effects(res),
        )
        path = joinpath(dir, string(name, ".txt"))
        open(path, "w") do io
            print(io, rstrip(repr(MIME("text/plain"), obj)))
        end
        @info "  text  -> $(relpath(path, DOCS_ROOT))"
    end

    plot_fits(res; ncols = 2, save_path = joinpath(dir, "p_fit.png"))
    @info "  fig   -> $(relpath(joinpath(dir, "p_fit.png"), DOCS_ROOT))"
    return res
end

# ----------------------------------------------------------------------------- #
# Tutorial: vector-valued ODE states -- transit chain (Laplace) and latent NN-ODE
# ----------------------------------------------------------------------------- #
# The transit model block, exactly as on the tutorial page. It is evaluated in a fresh
# module per chain length, which is what re-running the page with another value of
# `const NTR` does.
const VS_TRANSIT_MODEL = quote
    @Model begin
        @fixedEffects begin
            ktr = RealNumber(1.5, scale = :log)
            ke = RealNumber(0.2, scale = :log)
            V = RealNumber(10.0, scale = :log)
            ω = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @preDifferentialEquation begin
            ktr_i = ktr * exp(η)
        end
        @DifferentialEquation begin
            D(depot) ~ -ktr_i * depot
            D(transit[1]) ~ ktr_i * (depot - transit[1])
            D(transit[2:end]) ~ ktr_i .* (transit[1:(end - 1)] .- transit[2:end])
            D(central) ~ ktr_i * transit[end] - ke * central
        end
        @initialDE begin
            depot = 0.0
            transit = zeros(NTR)
            central = 0.0
        end
        @formulas begin
            y ~ Normal(central(t) / V, σ)
        end
    end
end

function vs_transit_model(n::Int)
    mod = Core.eval(Main, Expr(:module, true, gensym(:VSTransitSession), Expr(:block)))  # a fresh session
    Core.eval(mod, :(using NoLimits, Distributions))
    Core.eval(mod, :(const NTR = $n))
    return Core.eval(mod, VS_TRANSIT_MODEL)
end

function vs_dosing_df(n_id::Int, obs_t)
    rows = DataFrame(
        ID = Int[], t = Float64[], EVID = Int[], AMT = Float64[], RATE = Float64[],
        CMT = String[], y = Union{Missing, Float64}[]
    )
    for id in 1:n_id
        push!(rows, (id, 0.0, 1, 100.0, 0.0, "depot", missing))
        for tt in obs_t
            push!(rows, (id, tt, 0, 0.0, 0.0, "depot", 0.0))
        end
    end
    return rows
end

function tutorial_vs()
    slug = "vs1"
    Random.seed!(376)

    # (a) transit chain
    obs_t = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0]
    df = vs_dosing_df(8, obs_t)
    dm_kw = (
        primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT,
        rate_col = :RATE, cmt_col = :CMT,
    )
    model4 = vs_transit_model(4)
    sim = Base.invokelatest(simulate_data, DataModel(model4, df; dm_kw...); rng = Random.Xoshiro(1))
    df.y = sim.y
    txt(slug, "transit_df_head", first(df, 6))

    dm4 = Base.invokelatest(DataModel, model4, df; dm_kw...)
    dm_text = sprint(show, MIME"text/plain"(), NoLimits.summarize(dm4))
    open(joinpath(slug_dir(slug), "transit_dm_states.txt"), "w") do io
        print(io, join(filter(l -> occursin(r"ODE states|states  |flat elements", l), split(dm_text, '\n')), '\n'))
    end
    laplace = NoLimits.Laplace(; optim_kwargs = (maxiters = 50,))
    res4 = Base.invokelatest(fit_model, dm4, laplace; rng = Random.Xoshiro(2))
    txt(slug, "transit_params", NoLimits.get_params(res4; scale = :untransformed))
    Base.invokelatest(
        plot_fits, res4; ncols = 4, shared_x_axis = true, shared_y_axis = true,
        save_path = fig(slug, "p_fit_transit")
    )

    objs = Pair{Int, Float64}[]
    for n in (2, 4, 8)
        m = vs_transit_model(n)
        dm = Base.invokelatest(DataModel, m, df; dm_kw...)
        r = Base.invokelatest(fit_model, dm, laplace; rng = Random.Xoshiro(2))
        push!(objs, n => NoLimits.get_objective(r))
    end
    txt(slug, "transit_objectives", DataFrame(NTR = first.(objs), objective = last.(objs)))

    # (b) latent neural ODE
    dose, ka, ke, V = 100.0, 1.0, 0.2, 10.0
    t_obs = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0]
    rng = Random.Xoshiro(3)
    df_nn = DataFrame(ID = Int[], t = Float64[], y = Float64[])
    for id in 1:8
        Vi = V * exp(0.2 * randn(rng))
        for tt in t_obs
            c = dose * ka / (Vi * (ka - ke)) * (exp(-ke * tt) - exp(-ka * tt))
            push!(df_nn, (id, tt, c * exp(0.1 * randn(rng))))
        end
    end
    txt(slug, "nn_df_head", first(df_nn, 6))

    model_nn = Base.invokelatest(vs_nn_model)
    dm_nn = Base.invokelatest(DataModel, model_nn, df_nn; primary_id = :ID, time_col = :t)
    res_nn = Base.invokelatest(
        fit_model, dm_nn, NoLimits.Laplace(; optim_kwargs = (maxiters = 300,));
        rng = Random.Xoshiro(4)
    )
    txt(slug, "nn_objective", (objective = NoLimits.get_objective(res_nn),))
    Base.invokelatest(
        plot_fits, res_nn; ncols = 4, shared_x_axis = true, shared_y_axis = true,
        save_path = fig(slug, "p_fit_nn")
    )
    return nothing
end

# The latent-ODE model block, exactly as on the tutorial page (`const NSTATE = 2`).
const VS_NN_MODEL = quote
    @Model begin
        @fixedEffects begin
            tvv = RealNumber(10.0, scale = :log)
            omega_v = RealNumber(0.2, scale = :log)
            omega_s = RealNumber(0.2, scale = :log)
            sigma = RealNumber(0.1, scale = :log)
            z_nn = FFNNParameters(
                (NSTATE, 8, NSTATE); activation = :tanh,
                output_activation = :identity, function_name = :NN, calculate_se = false
            )
            kel = RealNumber(0.1, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            eta_v = RandomEffect(Normal(0.0, omega_v); column = :ID)
            eta_s = RandomEffect(Normal(0.0, omega_s); column = :ID)
        end
        @preDifferentialEquation begin
            vc = tvv * exp(eta_v)
            s = exp(eta_s)
        end
        @DifferentialEquation begin
            D(x) ~ s .* NN(x, z_nn) .- kel .* x
        end
        @initialDE begin
            x = vcat(1.0, zeros(NSTATE - 1))
        end
        @formulas begin
            cp = 100.0 * x(t)[NSTATE] / vc
            y ~ Normal(cp, abs(cp) * sigma + 0.05)
        end
    end
end

function vs_nn_model(nstate::Int = 2)
    mod = Core.eval(Main, Expr(:module, true, gensym(:VSLatentSession), Expr(:block)))  # a fresh session
    Core.eval(mod, :(using NoLimits, Distributions))
    Core.eval(mod, :(const NSTATE = $nstate))
    return Core.eval(mod, VS_NN_MODEL)
end

# ----------------------------------------------------------------------------- #
# Text as network input (VEM + Enzyme)
# ----------------------------------------------------------------------------- #
_require_enzyme() = isdefined(@__MODULE__, :Enzyme) ||
    error("This tutorial needs Enzyme on the load path (it is not in docs/Project.toml).")

function tutorial_text()
    _require_enzyme()
    slug = "ttext"

    rng = Xoshiro(2026)
    V, D, N = 50, 32, 200
    times = [0.25, 0.5, 1.0, 2.0, 4.0]
    E = randn(rng, D, V) ./ sqrt(D)
    β = randn(rng, D)
    w = E' * β
    ω_true, k_true, σ_true = 0.1, 0.4, 0.05

    texts = [rand(rng, 1:V, rand(rng, 4:12)) for _ in 1:N]
    μ_true = [mean(w[s]) for s in texts]
    η_true = μ_true .+ ω_true .* randn(rng, N)

    ids = string.("s", lpad.(1:N, 3, "0"))
    df = DataFrame(ID = repeat(ids, inner = length(times)), t = repeat(times, N))
    df.tok = repeat(texts, inner = length(times))
    df.y = [exp(η_true[i] - k_true * t) + σ_true * randn(rng) for (i, t) in zip(repeat(1:N, inner = length(times)), df.t)]
    txt(slug, "df_head", first(df, 6))

    d = 4
    chain_tok = Chain(Embedding(V => d), WrappedFunction(x -> mean(x; dims = 2)), Dense(d => 1))

    model_tok = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.2; scale = :log)
            ζ = NNParameters(chain_tok; function_name = :NN, seed = 1)
        end
        @covariates begin
            t = Covariate()
            tok = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(NN(tok, ζ)[1], ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η - k * t), σ)
        end
    end

    dm_tok = DataModel(model_tok, df; primary_id = :ID, time_col = :t)
    θ0 = get_params(dm_tok; scale = :untransformed)
    txt(slug, "start", (length(θ0.ζ), complete_data_loglikelihood(dm_tok, θ0; eta = :mean)))

    ad = NoLimits.Optimization.AutoEnzyme(;
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
        function_annotation = Enzyme.Duplicated,
    )
    vem = NoLimits.VEM(; adtype = ad)

    t_first = @elapsed res_tok = fit_model(dm_tok, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
    t_second = @elapsed fit_model(dm_tok, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
    txt(
        slug, "fit_tok",
        (
            first_fit_s = round(t_first; digits = 1), second_fit_s = round(t_second; digits = 1),
            iterations = get_iterations(res_tok),
        )
    )

    θ_tok = get_params(res_tok; scale = :untransformed)
    txt(
        slug, "params_tok",
        DataFrame(
            parameter = ["k", "ω", "σ"], truth = [k_true, ω_true, σ_true],
            estimate = round.([θ_tok.k, θ_tok.ω, θ_tok.σ]; digits = 4)
        )
    )

    NN_tok = get_model_funs(model_tok).NN
    μ_tok = [NN_tok(s, θ_tok.ζ)[1] for s in texts]

    rng_new = Xoshiro(7)
    texts_new = [rand(rng_new, 1:V, rand(rng_new, 4:12)) for _ in 1:500]
    μ_new = [mean(w[s]) for s in texts_new]
    μ_tok_new = [NN_tok(s, θ_tok.ζ)[1] for s in texts_new]
    txt(
        slug, "cor_tok",
        (
            cor_fitted_subjects = round(cor(μ_tok, μ_true); digits = 3),
            cor_new_texts = round(cor(μ_tok_new, μ_new); digits = 3),
        )
    )

    emb = [vec(mean(E[:, s]; dims = 2)) .+ 0.01 .* randn(rng, D) for s in texts]
    df.emb = repeat(emb, inner = length(times))

    model_emb = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.2; scale = :log)
            ζ = FFNNParameters((D, 1); function_name = :NN, seed = 1)
        end
        @covariates begin
            t = Covariate()
            emb = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(NN(emb, ζ)[1], ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η - k * t), σ)
        end
    end

    dm_emb = DataModel(model_emb, df; primary_id = :ID, time_col = :t)
    txt(slug, "n_emb", length(get_params(dm_emb; scale = :untransformed).ζ))

    t_first_emb = @elapsed res_emb = fit_model(dm_emb, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
    t_second_emb = @elapsed fit_model(dm_emb, vem; rng = Xoshiro(1), serialization = NoLimits.EnsembleSerial())
    θ_emb = get_params(res_emb; scale = :untransformed)
    NN_emb = get_model_funs(model_emb).NN
    μ_emb = [NN_emb(e, θ_emb.ζ)[1] for e in emb]
    emb_new = [vec(mean(E[:, s]; dims = 2)) .+ 0.01 .* randn(rng_new, D) for s in texts_new]
    μ_emb_new = [NN_emb(e, θ_emb.ζ)[1] for e in emb_new]
    txt(
        slug, "fit_emb",
        (
            first_fit_s = round(t_first_emb; digits = 1), second_fit_s = round(t_second_emb; digits = 1),
            k = round(θ_emb.k; digits = 4), ω = round(θ_emb.ω; digits = 4), σ = round(θ_emb.σ; digits = 4),
            cor_fitted_subjects = round(cor(μ_emb, μ_true); digits = 3),
            cor_new_texts = round(cor(μ_emb_new, μ_new); digits = 3),
        )
    )

    # `fig` is shadowed below, so figure paths are built with `slug_dir`.
    fig = Figure(size = (800, 450))
    for (j, (μ̂, title)) in enumerate(((μ_tok, "Token ids, Embedding"), (μ_emb, "Sentence embeddings, linear head")))
        ax = CairoMakie.Axis(fig[1, j]; title, xlabel = "true μᵢ", ylabel = j == 1 ? "network output NN(textᵢ)" : "")
        lines!(ax, collect(extrema(μ_true)), collect(extrema(μ_true)); color = :grey60)
        scatter!(ax, μ_true, μ̂; markersize = 6, color = (:steelblue, 0.7))
    end
    save(joinpath(slug_dir(slug), "p_recovery.png"), fig; px_per_unit = 1)

    fig_fits = plot_fits(res_tok; individuals_idx = 1:4, ncols = 4)
    resize!(fig_fits, 800, 300)
    save(joinpath(slug_dir(slug), "p_fits.png"), fig_fits; px_per_unit = 1)
    return nothing
end

# ----------------------------------------------------------------------------- #
# Images as network input (VEM + Enzyme)
# ----------------------------------------------------------------------------- #
function tutorial_image()
    _require_enzyme()
    slug = "timage"

    rng = Xoshiro(2026)
    N, W = 150, 16
    times = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

    function blob_image(rng, r)
        cx, cy = 8.5 + randn(rng), 8.5 + randn(rng)
        img = [exp(-((i - cx)^2 + (j - cy)^2) / (2r^2)) for i in 1:W, j in 1:W]
        return reshape(img .+ 0.05 .* randn(rng, W, W), W, W, 1)
    end

    radius = rand(rng, Uniform(1.0, 3.0), N)
    images = [blob_image(rng, r) for r in radius]
    mu_true = -2.6 .+ 0.5 .* radius
    eta_true = mu_true .+ 0.1 .* randn(rng, N)
    A_true, ω_true, σ_true = 10.0, 0.1, 0.3

    idx = repeat(1:N, inner = length(times))
    df = DataFrame(
        ID = string.("S", lpad.(idx, 3, "0")),
        t = repeat(times, N),
        img = images[idx],
    )
    df.y = A_true .* (1 .- exp.(-exp.(eta_true[idx]) .* df.t)) .+ σ_true .* randn(rng, nrow(df))
    txt(slug, "df_head", first(df[:, [:ID, :t, :y]], 6))

    # `fig` is shadowed below, so figure paths are built with `slug_dir`.
    fig = Figure(size = (800, 260))
    for (k, i) in enumerate(sortperm(radius)[round.(Int, range(1, N; length = 5))])
        ax = CairoMakie.Axis(fig[1, k]; aspect = DataAspect(), title = "r = $(round(radius[i]; digits = 2))")
        hidedecorations!(ax)
        heatmap!(ax, images[i][:, :, 1]; colormap = :grays)
    end
    save(joinpath(slug_dir(slug), "p_images.png"), fig; px_per_unit = 1)

    chain = Chain(
        Lux.Conv((3, 3), 1 => 4, tanh),
        MeanPool((7, 7)),
        FlattenLayer(),
        Dense(2 * 2 * 4 => 1),
    )

    model = @Model begin
        @fixedEffects begin
            A = RealNumber(8.0; scale = :log)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(1.0; scale = :log)
            ζ = NNParameters(chain; function_name = :NN, seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
            img = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(NN(img, ζ)[1], ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(A * (1 - exp(-exp(η) * t)), σ)
        end
    end

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_params(dm; scale = :untransformed)
    txt(slug, "start", (n_params = length(θ0), loglik_start = complete_data_loglikelihood(dm, θ0; eta = :mean)))

    adtype = AutoEnzyme(;
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
        function_annotation = Enzyme.Duplicated,
    )
    t_fit = @elapsed res = fit_model(dm, NoLimits.VEM(; adtype = adtype); rng = Xoshiro(1))
    txt(slug, "fit", (seconds = round(t_fit; digits = 1), iterations = get_iterations(res), converged = get_converged(res)))

    θ̂ = get_params(res; scale = :untransformed)
    txt(
        slug, "params",
        DataFrame(
            parameter = ["A", "ω", "σ"],
            truth = [A_true, ω_true, σ_true],
            estimate = round.([θ̂.A, θ̂.ω, θ̂.σ]; digits = 3),
        )
    )

    NNfit = get_model_funs(model).NN
    mu_hat = [NNfit(x, θ̂.ζ)[1] for x in images]

    rng_new = Xoshiro(7)
    r_new = rand(rng_new, Uniform(1.0, 3.0), 50)
    img_new = [blob_image(rng_new, r) for r in r_new]
    mu_new_true = -2.6 .+ 0.5 .* r_new
    mu_new = [NNfit(x, θ̂.ζ)[1] for x in img_new]

    rmse(a, b) = sqrt(sum(abs2, a .- b) / length(a))
    txt(
        slug, "network",
        (
            rmse_fitted = round(rmse(mu_hat, mu_true); digits = 3),
            rmse_new = round(rmse(mu_new, mu_new_true); digits = 3),
            cor_new = round(cor(mu_new, mu_new_true); digits = 3),
        )
    )

    fig = Figure(size = (800, 500))
    ax = CairoMakie.Axis(fig[1, 1]; xlabel = "true image-dependent mean of η", ylabel = "network output NN(img, ζ̂)")
    scatter!(ax, mu_true, mu_hat; label = "fitted subjects", color = (:steelblue, 0.7))
    scatter!(ax, mu_new_true, mu_new; label = "new images", color = (:darkorange, 0.8), marker = :utriangle)
    ablines!(ax, 0, 1; color = :grey40, linestyle = :dash)
    axislegend(ax; position = :lt)
    save(joinpath(slug_dir(slug), "p_network.png"), fig; px_per_unit = 1)

    p = plot_fits(res; observable = :y, individuals_idx = [1, 2, 3, 4], ncols = 4)
    resize!(p, 800, 300)
    save(joinpath(slug_dir(slug), "p_fits.png"), p; px_per_unit = 1)

    # Practical notes: the same fit again (compiled), then a longer fit.
    t_refit = @elapsed fit_model(dm, NoLimits.VEM(; adtype = adtype); rng = Xoshiro(1))
    txt(slug, "timing", (first_fit = round(t_fit; digits = 1), second_fit = round(t_refit; digits = 1)))

    res_long = fit_model(
        dm, NoLimits.VEM(;
            adtype = adtype,
            optim_kwargs = (; maxiters = 3000, g_abstol = 1.0e-5, reltol = 1.0e-8, allow_f_increases = false)
        );
        rng = Xoshiro(1)
    )
    θl = get_params(res_long; scale = :untransformed)
    mu_new_long = [NNfit(x, θl.ζ)[1] for x in img_new]
    txt(
        slug, "long",
        (
            iterations = get_iterations(res_long), converged = get_converged(res_long),
            A = round(θl.A; digits = 3), ω = round(θl.ω; digits = 3), σ = round(θl.σ; digits = 3),
            rmse_new = round(rmse(mu_new_long, mu_new_true); digits = 3),
        )
    )
    return nothing
end

const TUTORIALS = Dict(
    "t1" => tutorial1, "t2" => tutorial2, "t3" => tutorial3, "t4" => tutorial4,
    "t5" => tutorial5, "t6" => tutorial6, "t7" => tutorial7,
    "t8" => tutorial_intcens, "fe1" => tutorial8, "fe2" => tutorial9,
    "md1" => tutorial_md1, "qs" => quickstart, "vs1" => tutorial_vs,
    "ttext" => tutorial_text, "timage" => tutorial_image
)

function main()
    mkpath(FIG_ROOT)
    requested = isempty(ARGS) ?
        ["t1", "t2", "t5", "t6", "t7", "t8", "fe1", "fe2", "t3", "t4", "md1", "qs", "vs1"] :
        ARGS
    for key in requested
        haskey(TUTORIALS, key) || (@warn "Unknown tutorial key: $key"; continue)
        @info "==== Generating assets for $key ===="
        t0 = time()
        try
            TUTORIALS[key]()
            @info "==== DONE $key in $(round(time() - t0; digits = 1))s ===="
        catch err
            @error "==== FAILED $key after $(round(time() - t0; digits = 1))s ====" exception = (
                err, catch_backtrace(),
            )
        end
        flush(stdout)
        flush(stderr)
    end
    return @info "All requested tutorials processed." fig_root = FIG_ROOT
end

main()
