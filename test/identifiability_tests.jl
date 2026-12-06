using Test
using NoLimits
using DataFrames
using Distributions
using LinearAlgebra

@testset "identifiability_report works for fixed-effects models" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a * t, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.05, 0.15]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    rep = identifiability_report(dm; method = :mle, at = :start)
    @test rep isa IdentifiabilityReport
    @test rep.method == :mle
    @test rep.objective == :likelihood
    @test rep.at == :start
    @test length(rep.free_parameters) == 2
    @test size(rep.hessian) == (2, 2)
    @test rep.rank <= length(rep.free_parameters)
    @test isempty(rep.random_effect_information)

    # method / at / hessian_backend also accept strings (#255).
    rep_str = identifiability_report(
        dm; method = "mle", at = "start", hessian_backend = "auto"
    )
    @test rep_str.method === rep.method
    @test rep_str.at === rep.at
    @test rep_str.hessian == rep.hessian
    @test_throws ErrorException identifiability_report(dm; method = "mlee")

    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))
    rep_fit = identifiability_report(res)
    @test rep_fit.method == :mle
    @test rep_fit.at == :fit
    @test identifiability_report(res; method = "mle").method === :mle

    # F25: the fit's extra_objective enters the Hessian; Dict keywords are accepted.
    res_x = fit_model(
        dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,));
        extra_objective = θ -> 10 * (θ.a - 1.5)^2
    )
    rep_x = identifiability_report(res_x)
    rep_0 = identifiability_report(
        dm; method = :mle, at = NoLimits.get_params(res_x; scale = :untransformed)
    )
    @test isapprox(rep_x.hessian[1, 1], rep_0.hessian[1, 1] + 20; rtol = 1.0e-8)
    @test identifiability_report(res; constants = Dict(:σ => 0.3)).free_parameters == [:a]
    uq_d = compute_uq(res; constants = Dict(:σ => 0.3), penalty = Dict{Symbol, Float64}(), n_draws = 5)
    @test NoLimits.get_uq_parameter_names(uq_d) == [:a]

    # F10: rank is tested on the correlation-scaled Hessian, so a covariate in large units
    # does not make a well-identified model look rank deficient.
    df_s = DataFrame(ID = df.ID, t = 1.0e6 .* df.t, y = df.y)
    dm_s = DataModel(model, df_s; primary_id = :ID, time_col = :t)
    θ_s = copy(NoLimits.get_params(res; scale = :untransformed))
    θ_s.a = 0.25 / 3 / 1.0e6
    θ_s.σ = 0.10342
    rep_s = identifiability_report(dm_s; method = :mle, at = θ_s)
    @test rep_s.settings.raw_condition_number > 1.0e10
    @test rep_s.locally_identifiable
    @test rep_s.rank == 2
    @test rep_s.settings.stationary && rep_s.settings.information === :hessian
    @test rep_s.positive_definite

    # Away from a stationary point the verdict uses the score outer product, with a
    # warning (#516).
    rep_w = @test_logs (:warn, r"not a stationary point.*outer product") identifiability_report(
        dm; method = :mle, at = :start
    )
    @test rep_w.settings.information === :score_outer_product
    @test !rep_w.settings.stationary
    @test rep_w.locally_identifiable
    # `positive_definite` is the definiteness of the Hessian, not forced off away from a
    # stationary point.
    @test rep_w.positive_definite == isposdef(Symmetric(rep_w.hessian))
    @test rep_w.positive_definite

    # Units with zero or negligible weight add no rank to the score outer product and do
    # not count towards the free coordinates: same verdict as without them (#571).
    rep_1 = @test_logs match_mode = :any (:warn, r"1 informative") identifiability_report(
        DataModel(model, df[df.ID .== 1, :]; primary_id = :ID, time_col = :t); method = :mle, at = :start
    )
    @test rep_1.settings.information === :hessian
    @test rep_1.locally_identifiable
    for w0 in (0.0, 1.0e-8)
        dfw = copy(df)
        dfw.w = ifelse.(dfw.ID .== 1, 1.0, w0)
        dm_w = DataModel(model, dfw; primary_id = :ID, time_col = :t, weights = :w)
        rep_z = @test_logs match_mode = :any (:warn, r"1 informative") identifiability_report(dm_w; method = :mle, at = :start)
        @test rep_z.settings.information === :hessian
        @test rep_z.locally_identifiable == rep_1.locally_identifiable
        @test rep_z.nullity == rep_1.nullity
        @test rep_z.hessian ≈ rep_1.hessian rtol = 1.0e-6
    end

    # Invalid options raise an ArgumentError naming the option (#507).
    argmsg(f) =
    try
        f()
        ""
    catch err
        err isa ArgumentError ? err.msg : "not an ArgumentError: $(typeof(err))"
    end
    θ_bad = copy(NoLimits.get_params(res; scale = :untransformed))
    θ_bad.σ = -0.3
    @test occursin("σ", argmsg(() -> identifiability_report(dm; at = θ_bad)))
    @test occursin("qq", argmsg(() -> identifiability_report(dm; penalty = (; qq = 1.0))))
    @test occursin("σ", argmsg(() -> identifiability_report(dm; constants = (; σ = -1.0))))
    @test occursin("qq", argmsg(() -> identifiability_report(res; constants = (; qq = 1.0))))
    @test occursin(
        "fd_abs_step",
        argmsg(() -> identifiability_report(res; hessian_backend = :fd_gradient, fd_abs_step = 0.0, fd_rel_step = 0.0))
    )
    @test occursin("σ", argmsg(() -> compute_uq(res; constants = (; σ = -2.0), n_draws = 5)))
    @test occursin("qq", argmsg(() -> compute_uq(res; penalty = (; qq = 1.0), n_draws = 5)))
    @test occursin("qq", argmsg(() -> compute_uq(res; constants = (; qq = 1.0), n_draws = 5)))

    # A one-element vector takes array constants in compute_uq as in fit_model (#573).
    model_v = @Model begin
        @fixedEffects begin
            a = RealVector([0.2])
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a[1] * t, σ)
        end
    end
    res_v = fit_model(
        DataModel(model_v, df; primary_id = :ID, time_col = :t),
        NoLimits.MLE(; optim_kwargs = (maxiters = 2,))
    )
    uq_v = compute_uq(res_v; constants = (; a = [0.3]), n_draws = 5)
    @test NoLimits.get_uq_parameter_names(uq_v) == [:σ]
    @test occursin("constants.a", argmsg(() -> compute_uq(res_v; constants = (; a = 0.3), n_draws = 5)))
    @test occursin("constants.a", argmsg(() -> compute_uq(res_v; constants = (; a = [0.3, 0.4]), n_draws = 5)))
    @test occursin("constants.σ", argmsg(() -> compute_uq(res_v; constants = (; σ = [0.3]), n_draws = 5)))
end

@testset "identifiability_report for Laplace includes RE information" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            ω = RealNumber(0.4, scale = :log)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :OBS)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = collect(1:10),
        OBS = collect(1:10),
        t = zeros(10),
        y = [-0.2, -0.1, 0.0, 0.1, 0.2, -0.3, 0.3, -0.15, 0.12, -0.05]
    )
    dm = nothing
    @test_logs match_mode = :any (:warn, r"weakly identified") begin
        dm = DataModel(model, df; primary_id = :OBS, time_col = :t)
    end

    lap = NoLimits.Laplace(;
        inner_kwargs = (maxiters = 2,), multistart_n = 2, multistart_k = 2
    )
    rep = identifiability_report(
        dm;
        method = lap,
        at = :start,
        hessian_backend = :fd_gradient,
        atol = 1.0e-8,
        rtol = 1.0e-4,
        fd_abs_step = 1.0e-4,
        fd_rel_step = 1.0e-3
    )
    @test rep.method == :laplace
    @test rep.objective == :laplace_likelihood
    @test rep.at == :start
    @test !isempty(rep.random_effect_information)
    @test length(rep.random_effect_information) == length(get_batches(dm))
    @test any(info -> info.n_latent > 0, rep.random_effect_information)
    @test rep.rank <= length(rep.free_parameters)
    @test all(info -> info.rank <= info.n_latent, rep.random_effect_information)
    # One observation per batch: only ω^2 + σ^2 is identified. At the start the Hessian has
    # full rank; the per-batch score outer product does not (#516).
    @test rep.settings.information === :score_outer_product
    @test !rep.locally_identifiable
    @test rep.nullity == 1
    @test only(rep.null_directions).loadings.a < 1.0e-6

    # Zero-weight batches do not count towards the free coordinates (#571).
    df.w = [1.0, 1.0, zeros(8)...]
    dm_w = DataModel(model, df; primary_id = :OBS, time_col = :t, weights = :w)
    rep_w = @test_logs match_mode = :any (:warn, r"2 informative") identifiability_report(
        dm_w; method = lap, at = :start, hessian_backend = :fd_gradient, rtol = 1.0e-4,
        fd_abs_step = 1.0e-4, fd_rel_step = 1.0e-3
    )
    @test rep_w.settings.information === :hessian
end

@testset "identifiability_report for FOCEI uses the FOCEI objective" begin
    # Mean nonlinear in η, so the FOCEI curvature differs from the exact Hessian.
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
            y ~ Normal(exp(a + η), σ)
        end
    end
    dm = DataModel(model, fx_re_df(); primary_id = :ID, time_col = :t)
    fe = NoLimits.get_fixed(model)
    θ = NoLimits.get_θ0_untransformed(fe)
    prep = NoLimits._prepare_ident_point(fe, θ, NamedTuple())
    x0 = Float64.(collect(prep.θ_free_t))
    ser = NoLimits.EnsembleSerial()

    objs = map((NoLimits.FOCEI(), NoLimits.Laplace())) do m
        obj, grad, _, _ = NoLimits._build_laplace_objective(dm, m, prep, fe; serialization = ser)
        v, g = objective_and_gradient(m, dm, θ; scale = :transformed, serialization = ser)
        @test obj(x0) ≈ -v rtol = 1.0e-8
        @test grad(x0) ≈ -collect(g) rtol = 1.0e-6
        obj(x0)
    end
    @test abs(objs[1] - objs[2]) > 1.0e-6

    res = fit_model(dm, NoLimits.FOCEI(; optim_kwargs = (maxiters = 2,)); serialization = ser)
    # the 2-iteration fit is not a stationary point (#516)
    rep = @test_logs (:warn, r"not a stationary point") min_level = Base.CoreLogging.Warn identifiability_report(
        res; hessian_backend = :fd_gradient
    )
    @test rep.method === :focei
    @test !isempty(rep.random_effect_information)
    # the report works on a copy of the fit's generator: repeatable, stored state unchanged
    rng0 = copy(NoLimits.get_fit_kwargs(res).rng)
    rep2 = identifiability_report(res; hessian_backend = :fd_gradient)
    @test NoLimits.get_fit_kwargs(res).rng == rng0
    @test rep2.hessian == rep.hessian
    @test identifiability_report(dm; method = :focei, hessian_backend = :fd_gradient).method === :focei
    @test identifiability_report(dm).method === :focei     # :auto for random effects
    # ForwardDiff of the Laplace/FOCEI objective holds the modes fixed: an error, no fallback
    @test_throws ArgumentError identifiability_report(dm; method = :laplace, hessian_backend = :forwarddiff)
    @test_throws ArgumentError identifiability_report(res; hessian_backend = :forwarddiff)
end
