using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using ForwardDiff
using FiniteDifferences
using LinearAlgebra
using Random
using OrdinaryDiffEq
using JLD2
using SpecialFunctions: trigamma

const NL = NoLimits

# Counts model evaluations by number type (Float64 pass vs. dual Jacobian pass).
const _FOCEI_N_F64 = Ref(0)
const _FOCEI_N_DUAL = Ref(0)
_focei_count_eval(x::Float64) = (_FOCEI_N_F64[] += 1; x)
_focei_count_eval(x) = (_FOCEI_N_DUAL[] += 1; x)

@testset "FOCEI Fisher-information registry" begin
    # Closed-form values (Distributions.jl native parameterization).
    @test NL._focei_expected_information(Normal(0.3, 2.0)) ≈ [0.25 0.0; 0.0 0.5]
    @test NL._focei_expected_information(LogNormal(0.1, 2.0)) ≈ [0.25 0.0; 0.0 0.5]
    @test NL._focei_expected_information(Poisson(3.0)) ≈ fill(1 / 3, 1, 1)
    @test NL._focei_expected_information(Bernoulli(0.3)) ≈ fill(1 / (0.3 * 0.7), 1, 1)
    @test NL._focei_expected_information(Exponential(1.4)) ≈ fill(1 / 1.4^2, 1, 1)
    @test NL._focei_expected_information(Binomial(10, 0.4)) ≈ fill(10 / (0.4 * 0.6), 1, 1)
    @test NL._focei_expected_information(Geometric(0.3)) ≈ fill(1 / (0.3^2 * 0.7), 1, 1)
    @test NL._focei_expected_information(Distributions.Laplace(0.0, 0.7)) ≈
        [1 / 0.49 0.0; 0.0 1 / 0.49]
    @test NL._focei_expected_information(Cauchy(0.0, 0.5)) ≈ [2.0 0.0; 0.0 2.0]

    tab = trigamma(5.0)
    @test NL._focei_expected_information(Gamma(2.0, 1.5)) ≈
        [trigamma(2.0) 1 / 1.5; 1 / 1.5 2.0 / 1.5^2]
    @test NL._focei_expected_information(Beta(2.0, 3.0)) ≈
        [trigamma(2.0) - tab -tab; -tab trigamma(3.0) - tab]

    # Symmetry + positive-definiteness.
    for d in (
            Normal(1.0, 0.5), Gamma(2.0, 1.5), Beta(2.0, 3.0),
            Distributions.Laplace(0.0, 0.7), Cauchy(0.0, 0.5),
        )
        Im = NL._focei_expected_information(d)
        @test Im ≈ transpose(Im)
        @test isposdef(Symmetric(Im))
    end

    # Dispersion indices: only location-scale residual-error families freeze a parameter.
    @test NL._focei_dispersion_indices(Normal(0.0, 1.0)) == [2]
    @test NL._focei_dispersion_indices(LogNormal(0.0, 1.0)) == [2]
    @test NL._focei_dispersion_indices(Poisson(1.0)) == Int[]
    @test NL._focei_dispersion_indices(Gamma(2.0, 1.0)) == Int[]
    # MvNormal: the vech(Σ) coordinates, after the k mean entries (#284).
    @test NL._focei_dispersion_indices(MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])) == [3, 4, 5]

    # Support flags.
    @test NL._focei_is_supported(Normal(0.0, 1.0))
    @test NL._focei_is_supported(Gamma(2.0, 1.0))
    @test NL._focei_is_supported(MvNormal([0.0, 0.0], [1.0 0.0; 0.0 1.0]))
    @test !NL._focei_is_supported("not a distribution")

    # Float32 cleanliness of the kernel.
    I32 = NL._focei_expected_information(Normal(0.3f0, 0.5f0))
    @test eltype(I32) == Float32
    @test I32 ≈ Float32[1 / 0.25 0.0; 0.0 2 / 0.25]
end

@testset "FOCEI negH equals exact Laplace Hessian (linear-Gaussian)" begin
    dm = fx_re_dm()                       # shared scalar-RE linear-Gaussian model
    _, batch_infos, const_cache = NL._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NL.build_ll_cache(dm; force_saveat = true)
    θu = NL.get_θ0_untransformed(fx_re_model().fixed.fixed)

    for info in batch_infos
        info.n_b == 0 && continue
        b = fill(0.15, info.n_b)
        Hf = NL._focei_negH_batch(
            dm, info, θu, b, const_cache, ll_cache; interaction = true
        )
        He = -ForwardDiff.hessian(
            bb -> NL._laplace_logf_batch(dm, info, θu, bb, const_cache, ll_cache), b
        )
        # FOCEI is exact for a linear-Gaussian model.
        @test Hf ≈ He atol = 1.0e-8
        @test Hf ≈ transpose(Hf)
        @test isposdef(Symmetric(Hf))
    end
end

@testset "FOCEI fit matches Laplace (linear-Gaussian)" begin
    # FOCEI ≡ Laplace is an exact identity for linear-Gaussian models, so the
    # shared fx_focei()/fx_laplace() fits (same fx_re_dm) must agree.
    rf = fx_focei()
    rl = fx_laplace()
    @test NL.get_objective(rf) ≈ NL.get_objective(rl) atol = 1.0e-3
    @test collect(
        NL.get_params(
            rf; scale = :untransformed
        )
    ) ≈ collect(NL.get_params(rl; scale = :untransformed)) atol = 1.0e-2
    @test rf.result.eb_modes !== nothing
    re = NL.get_random_effects(rf)
    @test re isa NamedTuple && re.η isa DataFrame
    @test NL.get_converged(rf) isa Bool

    # #645: the FOCEI objective at fixed θ equals the fit's objective at its estimate
    mf = NL.FOCEI(; multistart_n = 1, multistart_k = 1, optim_kwargs = (maxiters = 3,))
    θ̂ = NL.get_params(rf; scale = :untransformed)
    @test evaluate_objective(fx_re_dm(), mf; theta = θ̂, serialization = NL.EnsembleSerial()) ≈
        NL.get_objective(rf) rtol = 1.0e-8
    r0 = fit_model(
        fx_re_dm(), mf; constants = (; a = θ̂.a, σ = θ̂.σ, ω = θ̂.ω),
        serialization = NL.EnsembleSerial()
    )
    @test NL.get_objective(r0) ≈ NL.get_objective(rf) rtol = 1.0e-8
    @test ismissing(NL.get_converged(r0))
    @test NL.get_random_effects(r0).η isa DataFrame
    @test isfinite(evaluate_objective(fx_re_dm(), NL.FOCE(); theta = θ̂, serialization = NL.EnsembleSerial()))
end

@testset "FOCEI Wald UQ matches Laplace (linear-Gaussian)" begin
    rf = fx_focei()
    rl = fx_laplace()
    uq_f = compute_uq(rf; n_draws = 30, serialization = NL.EnsembleSerial())
    uq_l = compute_uq(rl; n_draws = 30, serialization = NL.EnsembleSerial())

    @test NL.get_uq_backend(uq_f) == :wald
    @test NL.get_uq_source_method(uq_f) == :focei
    @test NL.get_uq_diagnostics(uq_f).approximation_method == :focei

    # Gaussian outcome: the FOCEI Fisher-information Hessian equals the exact inner
    # Hessian, so Wald SEs must match the Laplace ones.
    se_f = sqrt.(diag(NL.get_uq_vcov(uq_f; scale = :transformed)))
    se_l = sqrt.(diag(NL.get_uq_vcov(uq_l; scale = :transformed)))
    @test se_f ≈ se_l rtol = 5.0e-2
    @test_throws ArgumentError compute_uq(rf; hessian_backend = :forwarddiff)

    # intervals on natural scale exist for all three parameters
    @test NL.get_uq_intervals(uq_f; scale = :natural) !== nothing
    @test length(NL.get_uq_parameter_names(uq_f; scale = :transformed)) == 3
end

@testset "FOCE freezes dispersion at the random-effects prior mean" begin
    a0, c0, γ0, μη0, ω0, b1 = 1.0, -0.3, 0.8, 0.3, 0.6, 1.0
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            c = RealNumber(-0.3)
            γ = RealNumber(0.8)
            μη = RealNumber(0.3)
            ω = RealNumber(0.6, scale = :log, lower = 1.0e-8, upper = Inf)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μη, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, exp(c + γ * η))
        end
    end

    df = DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [1.3, 1.1])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, batch_infos, const_cache = NL._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NL.build_ll_cache(dm; force_saveat = true)
    θu = NL.get_θ0_untransformed(dm.model.fixed.fixed)
    info = batch_infos[1]
    b = [b1]

    Hfoce = NL._focei_negH_batch(
        dm, info, θu, b, const_cache, ll_cache; interaction = false
    )
    Hfoci = NL._focei_negH_batch(dm, info, θu, b, const_cache, ll_cache; interaction = true)

    Λ = 1 / ω0^2
    # 2 observations, ∂μ/∂η = 1, ∂σ/∂η = γσ.
    foce_data = 2 * exp(-2 * (c0 + γ0 * μη0))          # σ frozen at η = mean = μη
    foci_data = 2 * (exp(-2 * (c0 + γ0 * b1)) + 2 * γ0^2)
    @test Hfoce[1, 1] ≈ foce_data + Λ atol = 1.0e-6
    @test Hfoci[1, 1] ≈ foci_data + Λ atol = 1.0e-6
    @test !isapprox(Hfoce[1, 1], Hfoci[1, 1]; atol = 1.0e-3)
    # Crucially, FOCE froze the dispersion at η = μη, NOT at η = 0.
    @test !isapprox(Hfoce[1, 1], 2 * exp(-2 * c0) + Λ; atol = 1.0e-3)

    # #457: the FOCE log-joint takes σ at the prior mean too, so its closed-form gradient and
    # (μ linear in η) its exact Hessian are the ones the FOCE curvature uses.
    foce_cache = NL._with_foce(ll_cache, true)
    lf(bv) = NL._laplace_logf_batch(dm, info, θu, bv, const_cache, foce_cache)
    σm = exp(c0 + γ0 * μη0)
    @test lf(b) ≈ logpdf(Normal(μη0, ω0), b1) + sum(logpdf.(Normal(a0 + b1, σm), df.y))
    gH = NL._focei_grad_negH_batch(
        dm, info, θu, b, const_cache, foce_cache; interaction = false
    )
    @test gH[1] ≈ ForwardDiff.gradient(lf, b) rtol = 1.0e-12
    @test gH[2] ≈ Hfoce rtol = 1.0e-12
    @test -ForwardDiff.hessian(lf, b) ≈ Hfoce rtol = 1.0e-10
    # the log-joint infers its eltype on both branches (an `Any` sum broke Enzyme, #527)
    for c in (ll_cache, foce_cache)
        @test (@inferred NL._laplace_logf_batch_impl(dm, info, θu, b, const_cache, c)) isa Float64
    end

    # MvNormal outcome: `interaction=false` must freeze the covariance block too, so
    # the two Hessians differ (they were byte-identical before #284).
    model_mv = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            c = RealNumber(-0.3)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.3, 0.6); column = :ID)
        end
        @formulas begin
            y ~ MvNormal([a + η, a - η], exp(c + 0.8 * η) * LinearAlgebra.I(2))
        end
    end
    df_mv = DataFrame(
        ID = [1, 1], t = [0.0, 1.0], y = [[1.3, 0.9], [1.1, 1.0]]
    )
    dm_mv = DataModel(model_mv, df_mv; primary_id = :ID, time_col = :t)
    _, infos_mv, cc_mv = NL._build_re_batch_infos(dm_mv, NamedTuple())
    cache_mv = NL.build_ll_cache(dm_mv; force_saveat = true)
    θu_mv = NL.get_θ0_untransformed(dm_mv.model.fixed.fixed)
    Hmv_foce = NL._focei_negH_batch(
        dm_mv, infos_mv[1], θu_mv, b, cc_mv, cache_mv; interaction = false
    )
    Hmv_foci = NL._focei_negH_batch(
        dm_mv, infos_mv[1], θu_mv, b, cc_mv, cache_mv; interaction = true
    )
    @test all(isfinite, Hmv_foce) && all(isfinite, Hmv_foci)
    @test !isapprox(Hmv_foce[1, 1], Hmv_foci[1, 1]; rtol = 1.0e-6)

    # FOCE gradient includes ∂H/∂m · ∂m/∂μη through the frozen dispersion (#423).
    θd = NL.get_params(dm; scale = :untransformed)
    ebe = NL.EBEOptions(grad_tol = 1.0e-10, multistart_n = 1, multistart_k = 1)
    foce = NL.FisherInformationCurvature(false)
    _, gfoce = NL.laplace_marginal_gradient(dm, θd; curvature = foce, ebe_options = ebe)
    margfoce(x) = NL.laplace_marginal(dm, ComponentArray(x, getaxes(θd)); curvature = foce, ebe_options = ebe)
    @test collect(gfoce) ≈ FiniteDifferences.grad(central_fdm(5, 1), margfoce, collect(θd))[1] rtol = 1.0e-5
    # the fit's objective and analytic outer gradient (FOCE()) agree as well (#457)
    vf, gf = NL.objective_and_gradient(NL.FOCE(), dm, θd)
    objf(x) = NL.objective_and_gradient(NL.FOCE(), dm, ComponentArray(x, getaxes(θd)))[1]
    @test collect(gf) ≈ FiniteDifferences.grad(central_fdm(5, 1), objf, collect(θd))[1] rtol = 1.0e-5
    # the non-trace log-determinant gradient differentiates the method's own curvature
    for M in (NL.FOCE, NL.FOCEI)
        _, gn = NL.objective_and_gradient(M(), dm, θd; use_trace_logdet_grad = false)
        objm(x) = NL.objective_and_gradient(M(), dm, ComponentArray(x, getaxes(θd)))[1]
        @test collect(gn) ≈ FiniteDifferences.grad(central_fdm(5, 1), objm, collect(θd))[1] rtol = 1.0e-5
    end
    # the FOCE curvature as the inner Newton step of FOCEI/Laplace changes the step, not the mode
    inner_foce = NL.NewtonInner(curvature = foce, x_abstol = 1.0e-12)
    for M in (NL.FOCEI, NL.Laplace)
        v_def = NL.objective_and_gradient(M(), dm, θd)[1]
        @test NL.objective_and_gradient(M(; inner_optimizer = inner_foce), dm, θd)[1] ≈ v_def atol = 1.0e-8
    end

    # FOCE() is FOCEI(interaction = false) (#435): same objective and gradient, here and on
    # the shared fixture; interaction=true differs since σ depends on η.
    og = NL.objective_and_gradient
    for (d, θx) in ((dm, θd), (fx_re_dm(), NL.get_params(fx_re_dm(); scale = :untransformed)))
        v1, g1 = og(NL.FOCE(), d, θx)
        v2, g2 = og(NL.FOCEI(interaction = false), d, θx)
        @test v1 == v2
        @test collect(g1) == collect(g2)
    end
    @test og(NL.FOCE(), dm, θd)[1] != og(NL.FOCEI(), dm, θd)[1]
    @test NL.FOCE(; jitter = 1.0e-5).hessian.jitter == 1.0e-5
    @test_throws ArgumentError NL.FOCE(interaction = true)
    # A parameter FOCE's objective ignores (exact zero gradient at start and estimate) warns.
    θf = ComponentArray(a = 0.0, ωs = 0.0)
    @test_logs (:warn, r"does not depend on ωs") NL._warn_foce_flat(z -> [1.0, 0.0], [0.0, 0.0], [1.0, 1.0], θf)
    @test_logs NL._warn_foce_flat(z -> [1.0, 1.0e-12], [0.0, 0.0], [1.0, 1.0], θf)

    # FOCE end-to-end fit runs.
    rf = fit_model(
        dm,
        NL.FOCEI(
            interaction = false, multistart_n = 1,
            multistart_k = 1, optim_kwargs = (maxiters = 3,)
        );
        serialization = NL.EnsembleSerial()
    )
    @test isfinite(NL.get_objective(rf))
    # Recomputed EB modes are the FOCE log-joint modes the fit stores (several subjects,
    # so the modes differ from μη).
    df3 = DataFrame(
        ID = repeat(1:3, inner = 2), t = repeat([0.0, 1.0], 3),
        y = [1.3, 1.1, 2.4, 2.9, 0.2, 0.5]
    )
    rf3 = fit_model(
        DataModel(model, df3; primary_id = :ID, time_col = :t),
        NL.FOCEI(
            interaction = false, multistart_n = 1,
            multistart_k = 1, optim_kwargs = (maxiters = 3,)
        );
        serialization = NL.EnsembleSerial()
    )
    η_fit = NL.get_random_effects(rf3).η[!, :η_1]
    dm3_copy = DataModel(model, copy(df3); primary_id = :ID, time_col = :t)
    @test NL.get_random_effects(NL.reestimate_ebes(rf3)).η[!, :η_1] ≈ η_fit atol = 1.0e-6
    @test NL.get_random_effects(dm3_copy, rf3).η[!, :η_1] ≈ η_fit atol = 1.0e-6
    # load_fit keeps the FOCE flag: on other data the loaded fit recomputes the same modes.
    df3b = copy(df3)
    df3b.y = df3b.y .+ [0.5, 0.4, -0.3, -0.2, 0.6, 0.1]
    dm3b = DataModel(model, df3b; primary_id = :ID, time_col = :t)
    path = joinpath(mktempdir(), "foce.jld2")
    save_fit(path, rf3)
    @test NL.get_random_effects(dm3b, load_fit(path)).η[!, :η_1] ≈
        NL.get_random_effects(dm3b, rf3).η[!, :η_1] atol = 1.0e-6
end

@testset "FOCEI outer gradient matches finite differences" begin
    dm = fx_re_dm()                       # shared scalar-RE model
    fe = fx_re_model().fixed.fixed
    method = NL.FOCEI(multistart_n = 1, multistart_k = 1)
    inner_opts = NL._resolve_inner_options(method.inner, dm)
    ms_opts = NL._resolve_multistart_options(method.multistart, inner_opts)
    _, batch_infos, const_cache = NL._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NL.build_ll_cache(dm; force_saveat = true)
    nb_ = length(batch_infos)
    mkcache() = NL._LaplaceCache(
        nothing,
        NL._LaplaceBStarCache([Float64[] for _ in 1:nb_], falses(nb_)),
        NL._LaplaceGradCache(
            [Float64[] for _ in 1:nb_], fill(NaN, nb_),
            [Float64[] for _ in 1:nb_], falses(nb_)
        ),
        NL._init_laplace_ad_cache(nb_),
        NL._init_laplace_hess_cache(Float64, nb_)
    )
    hmode = NL._FOCEIHess(true)
    θu = NL.get_θ0_untransformed(fe)

    # Analytic FOCEI gradient (trace estimator, with the implicit db*/dθ term) vs finite
    # differences of the marginal objective — both w.r.t. the untransformed parameters.
    _, g, _ = NL._laplace_objective_and_grad(
        dm, batch_infos, θu, const_cache, ll_cache, mkcache();
        inner = inner_opts, hessian = method.hessian, cache_opts = method.cache, multistart = ms_opts,
        rng = Xoshiro(0), serialization = NL.EnsembleSerial(), hmode = hmode
    )
    obju(x) = NL._laplace_objective_only(
        dm, batch_infos, ComponentArray(x, getaxes(θu)),
        const_cache, ll_cache, mkcache();
        inner = inner_opts, hessian = method.hessian, cache_opts = method.cache, multistart = ms_opts,
        rng = Xoshiro(0), serialization = NL.EnsembleSerial(), hmode = hmode
    )
    g_fd = FiniteDifferences.grad(central_fdm(5, 1), obju, collect(θu))[1]
    @test collect(g) ≈ g_fd rtol = 1.0e-4
    @test all(isfinite, collect(g))

    # ForwardDiff Jacobian of that gradient (serial path; the mode gets its db*/dθ partials)
    # vs finite differences of it: exact up to FD error, and symmetric.
    gu(x) = collect(
        NL._laplace_objective_and_grad(
            dm, batch_infos, ComponentArray(x, getaxes(θu)), const_cache, ll_cache, mkcache();
            inner = inner_opts, hessian = method.hessian, cache_opts = method.cache,
            multistart = ms_opts, rng = Xoshiro(0), serialization = NL.EnsembleSerial(),
            hmode = hmode
        )[2]
    )
    J = ForwardDiff.jacobian(gu, collect(θu))
    @test J ≈ FiniteDifferences.jacobian(central_fdm(5, 1), gu, collect(θu))[1] rtol = 1.0e-5
    @test norm(J - J') <= 1.0e-10 * norm(J)
end

@testset "FOCEI and Laplace gradients with a crossing level and an RE-only parameter" begin
    # One-pass FOCEI and Laplace gradients (θ split into outcome-side and RE-only entries) vs finite
    # differences of the marginal with the modes re-solved. The crossing level `lev` is a
    # fixed effect named only as a quoted symbol; ω enters only the RE distribution.
    cm = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5; scale = :log)
            lev = RealNumber(0.6)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.05; scale = :log)
            σt = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @preDifferentialEquation begin
            r = k * exp(η)
        end
        @DifferentialEquation begin
            D(x) ~ r * (1 - x)
        end
        @initialDE begin
            x = 0.0
        end
        @formulas begin
            tc = crossing_time(:x, :lev)
            y ~ Normal(x(t), σ)
            z ~ Normal(tc, σt)
        end
    end
    cm = set_solver_config(cm; alg = Tsit5(), saveat_mode = :saveat, kwargs = (; abstol = 1.0e-12, reltol = 1.0e-12))
    rng = Xoshiro(4)
    rows = NamedTuple[]
    for i in 1:6
        ri = 0.5 * exp(0.3 * randn(rng))
        for tt in (0.5, 1.0, 2.0, 4.0)
            push!(rows, (ID = "s$i", t = tt, y = 1 - exp(-ri * tt) + 0.05 * randn(rng), z = missing))
        end
        push!(rows, (ID = "s$i", t = 6.0, y = missing, z = -log(0.4) / ri + 0.3 * randn(rng)))
    end
    df = DataFrame(rows)
    dm = DataModel(cm, df; primary_id = :ID, time_col = :t)
    @test :lev in NL._compute_obs_fe_syms(cm)
    θ = NL.get_params(dm; scale = :untransformed)
    o, p = NL._theta_split_obs_re(dm, θ)
    @test !isempty(p)
    ebe = NL.EBEOptions(grad_tol = 1.0e-10, multistart_n = 1, multistart_k = 1)
    for curv in (NL.FisherInformationCurvature(true), NL.ExactHessianCurvature())
        _, g = NL.laplace_marginal_gradient(dm, θ; curvature = curv, ebe_options = ebe)
        marg(x) = NL.laplace_marginal(dm, ComponentArray(x, getaxes(θ)); curvature = curv, ebe_options = ebe)
        g_fd = FiniteDifferences.grad(central_fdm(5, 1), marg, collect(θ))[1]
        @test collect(g) ≈ g_fd rtol = 1.0e-5
    end
    # The GHQuadrature Wald Hessian differentiates the crossing time to fourth order (#634),
    # here in k and lev against finite differences of the gradient.
    x0 = collect(θ)
    ghq(x) = NL.ghq_marginal(dm, ComponentArray(vcat(x, x0[3:end]), getaxes(θ)); level = 3)
    H = ForwardDiff.hessian(ghq, x0[1:2])
    H_fd = FiniteDifferences.jacobian(central_fdm(5, 1), x -> ForwardDiff.gradient(ghq, x), x0[1:2])[1]
    @test H ≈ H_fd rtol = 1.0e-7
end

@testset "FOCEI rejects unsupported (HMM) outcome distributions" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.1)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            p1 = 0.8 / (1 + exp(-clamp(p1_r + η, -2.0, 2.0))) + 0.1
            p2 = 0.8 / (1 + exp(-clamp(p2_r, -2.0, 2.0))) + 0.1
            P = [0.85 0.15; 0.25 0.75]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P, (Bernoulli(p1), Bernoulli(p2)), Categorical([0.6, 0.4])
            )
        end
    end
    df = DataFrame(ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0, 1, 1, 0])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test_throws ErrorException fit_model(dm, NL.FOCEI())
    # default RE approximation (Wald for MCEM/SAEM, identifiability): Laplace here
    @test NL._default_re_approx(dm) isa NL.Laplace
    @test NL._default_re_approx(fx_re_dm()) isa NL.FOCEI
end

@testset "FOCEI fits an ODE model" begin
    # Smoke test: exercise the ODE FOCEI path + accessors on the shared ODE archetype.
    res = fit_model(
        fx_ode_dm(),
        NL.FOCEI(multistart_n = 1, multistart_k = 1, optim_kwargs = (maxiters = 3,));
        serialization = NL.EnsembleSerial()
    )
    @test isfinite(NL.get_objective(res))
    @test res.result.eb_modes !== nothing
    @test NL.get_random_effects(res) isa NamedTuple
end

@testset "FOCEI Hessian catches numeric failures (backtracks, no crash)" begin
    # σ = sqrt(c + η) throws a DomainError when η < -c; the FOCEI Hessian builder must
    # convert that to a NaN Hessian (→ -Inf marginal → optimizer backtracks), mirroring
    # the robustness of _laplace_logf_batch, rather than crashing the fit.
    model = @Model begin
        @helpers begin
            # below 0 only the evaluation with derivatives in θ fails, as an ODE solve can
            guard(a) = a isa Float64 || a > 0 ? a : throw(DomainError(a))
        end
        @fixedEffects begin
            a = RealNumber(0.5)
            c = RealNumber(0.4)
            ω = RealNumber(0.5, scale = :log, lower = 1.0e-8, upper = Inf)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(guard(a) + η, sqrt(c + η))
        end
    end
    Random.seed!(11)
    df = DataFrame(
        ID = repeat(1:6, inner = 3), t = repeat(0:2, 6), y = randn(18) .* 0.3 .+ 0.5
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, batch_infos, const_cache = NL._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NL.build_ll_cache(dm; force_saveat = true)
    θu = NL.get_θ0_untransformed(dm.model.fixed.fixed)
    info = batch_infos[1]
    @test all(
        isfinite,
        NL._focei_negH_batch(
            dm, info, θu, [0.0], const_cache, ll_cache; interaction = true
        )
    )
    # Must NOT throw at the invalid point — returns NaN so the caller backtracks.
    @test all(
        isnan,
        NL._focei_negH_batch(
            dm, info, θu, [-1.0], const_cache, ll_cache; interaction = true
        )
    )
    # the gradient is unknown where only the pass with derivatives fails, not 0
    θf = copy(θu)
    θf.a = -0.1
    v, g = NL.objective_and_gradient(NL.FOCEI(), dm, θf)
    @test isfinite(v) && any(isnan, g)
    # A full fit must complete (the optimizer may probe the invalid region).
    res = fit_model(
        dm, NL.FOCEI(multistart_n = 1, multistart_k = 1, optim_kwargs = (maxiters = 4,));
        serialization = NL.EnsembleSerial()
    )
    @test isfinite(NL.get_objective(res))
end

@testset "MvNormal expected information: closed form ≡ vech-basis reference" begin
    # `_focei_expected_information(::MvNormal)` computes the covariance block in
    # closed form; `vech_basis` below is the reference definition of the vech
    # convention. Pin their equivalence (and the zero cross blocks).
    # Symmetric single-entry basis matrices in vech (upper-tri, column-major) order.
    vech_basis = function (k)
        bases = Matrix{Float64}[]
        for j in 1:k, i in 1:j
            E = zeros(Float64, k, k)
            E[i, j] += 1.0
            E[j, i] += 1.0
            i == j && (E[i, j] = 1.0)  # diagonal entry appears once
            push!(bases, E)
        end
        return bases
    end
    for k in (1, 2, 3, 4), seed in 1:2
        A = randn(Xoshiro(10k + seed), k, k)
        d = MvNormal(randn(Xoshiro(seed), k), Symmetric(A * A' + k * I))
        F = NL._focei_expected_information(d)
        Σ = Matrix(cov(d))
        P = inv(Σ)
        nv = k * (k + 1) ÷ 2
        bases = vech_basis(k)
        Fcov_ref = [0.5 * tr(P * bases[a] * P * bases[b]) for a in 1:nv, b in 1:nv]
        @test size(F) == (k + nv, k + nv)
        @test isapprox(F[1:k, 1:k], P; rtol = 1.0e-12)
        @test isapprox(F[(k + 1):end, (k + 1):end], Fcov_ref; rtol = 1.0e-12, atol = 1.0e-12)
        @test all(iszero, F[1:k, (k + 1):end])
        @test all(iszero, F[(k + 1):end, 1:k])
    end
end

@testset "_focei_obs_dists_batch returns a concretely-typed vector" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            # `0 * t` keeps the call per row (row-invariant calls are hoisted)
            y ~ Normal(_focei_count_eval(a + η + 0 * t), σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:4, inner = 3), t = repeat(0:2, 4),
        y = randn(Xoshiro(3), 12) .* 0.3 .+ 0.2
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, batch_infos, const_cache = NL._build_re_batch_infos(dm, NamedTuple())
    ll_cache = NL.build_ll_cache(dm)
    θu = NL.get_θ0_untransformed(dm.model.fixed.fixed)
    info = batch_infos[1]
    dists = NL._focei_obs_dists_batch(dm, info, θu, zeros(info.n_b), const_cache, ll_cache)
    @test isconcretetype(eltype(dists))
    @test eltype(dists) <: Normal

    # #529: a Gauss-Newton step evaluates the model once (the dual Jacobian pass) and takes
    # the outcome distributions at b from its primal, equal to the Float64 pass.
    llc = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    b = [0.3]
    gn_step() = NL._focei_grad_negH_batch(dm, info, θu, b, const_cache, llc; interaction = true)
    ref = gn_step()
    _FOCEI_N_F64[] = 0
    _FOCEI_N_DUAL[] = 0
    @test gn_step() == ref
    @test _FOCEI_N_F64[] == 0 && _FOCEI_N_DUAL[] == 3
    parts = NL._focei_dists_jacobian(dm, info, θu, b, const_cache, llc, true)
    @test parts[1] == NL._focei_obs_dists_batch(dm, info, θu, b, const_cache, llc)
    # θ-dual outer pass: the primal keeps the θ partials
    g = ForwardDiff.gradient(
        v -> sum(NL._focei_negH_batch(dm, info, ComponentArray(v, getaxes(θu)), b, const_cache, llc; interaction = true)),
        collect(θu)
    )
    @test all(isfinite, g)
    # observed values and the step's ForwardDiff configs are built once per cache slot
    ys = NL._focei_obs_values_batch(dm, info, llc)
    @test NL._focei_obs_values_batch(dm, info, llc) === ys
    @test ys == NL._focei_obs_values_batch(dm, info)
    @test any(k -> k isa Tuple && first(k) === :phi_jac, keys(llc.focei_memo))

    # #641: FOCE evaluates the model at the prior mean once per θ-context, same values
    llf = NL._with_foce(llc, true)
    tctx = NL._build_theta_ctx(dm, info, θu, llf)
    lf(bb, tc) = NL._laplace_logf_batch(dm, info, θu, bb, const_cache, llf; tctx = tc)
    lf_ref = [lf([0.3], nothing), lf([-0.2], nothing)]
    _FOCEI_N_F64[] = 0
    @test [lf([0.3], tctx), lf([-0.2], tctx)] == lf_ref
    @test _FOCEI_N_F64[] == 9   # 3 rows at each b and, once, at the prior mean
    foce_step(tc) = NL._focei_grad_negH_batch(dm, info, θu, [-0.2], const_cache, llf; interaction = false, tctx = tc)
    @test foce_step(tctx) == foce_step(nothing)
    # #641: the FOCE distributions (location at b, dispersion at the prior mean) are mixed by
    # a typed map; same values and type as the boxed path
    dists_m = [Normal(d.μ, 2 * d.σ) for d in dists]
    mixed = NL._foce_mix_all(dists, dists_m)
    @test mixed isa Vector{Normal{Float64}}
    @test mixed == NL._focei_narrow(Any[NL._foce_mix(d, m) for (d, m) in zip(dists, dists_m)])
    @test NL._foce_mix_all(Any[dists...], Any[dists_m...]) == mixed
    @test NL._focei_narrow(Any[dists...]) isa Vector{Normal{Float64}}
    @test NL._focei_narrow(Any[Normal(0.0, 1.0), Poisson(2.0)]) isa Vector{Union{Normal{Float64}, Poisson{Float64}}}
end

@testset "FOCEI closed-form scores match AD of logpdf" begin
    # φ -> logpdf of the family rebuilt from its `_focei_params`
    function ad_score(d, y)
        φ = NoLimits._focei_params(d)
        rebuild = d isa Binomial ? (v -> Binomial(d.n, v[1])) :
            d isa MvNormal ? (
                v -> begin
                    k = length(d)
                    Σ = zeros(eltype(v), k, k)
                    a = k
                    for j in 1:k, i in 1:j
                        a += 1
                        Σ[i, j] = v[a]
                        Σ[j, i] = v[a]
                end
                    MvNormal(v[1:k], Σ)
                end
            ) : (v -> typeof(d).name.wrapper(v...))
        return ForwardDiff.gradient(v -> logpdf(rebuild(v), y), φ)
    end
    cases = [
        (Normal(0.3, 1.7), 1.1), (LogNormal(0.2, 0.6), 1.9),
        (Distributions.Laplace(0.4, 1.3), -0.8), (Cauchy(0.1, 0.7), 1.4),
        (Exponential(2.5), 1.2), (Poisson(3.2), 5), (Bernoulli(0.3), 1), (Bernoulli(0.3), 0),
        (Binomial(7, 0.4), 2), (Geometric(0.35), 3), (Gamma(2.3, 1.4), 2.7), (Beta(1.8, 3.1), 0.27),
        (MvNormal([0.2, -0.4, 1.0], [2.0 0.3 0.1; 0.3 1.5 -0.2; 0.1 -0.2 0.8]), [0.9, -1.1, 0.4]),
    ]
    for (d, y) in cases
        s = NoLimits._focei_score(d, y)
        @test s !== nothing
        @test collect(s) ≈ ad_score(d, y) rtol = 1.0e-10
    end
    @test NoLimits._focei_score(NegativeBinomial(3, 0.4), 2) === nothing
    # isotropic (μ, v) and diagonal (μ, s) MvNormal coordinates (#718)
    y3 = [0.9, -1.1, 0.4]
    for (d, rebuild) in (
            (MvNormal([0.2, -0.4, 1.0], 1.3), v -> MvNormal(v[1:3], v[4] * I)),
            (MvNormal([0.2, -0.4, 1.0], Diagonal([2.0, 1.5, 0.8])), v -> MvNormal(v[1:3], Diagonal(v[4:6]))),
        )
        @test NoLimits._focei_score(d, y3) ≈
            ForwardDiff.gradient(v -> logpdf(rebuild(v), y3), NoLimits._focei_params(d)) rtol = 1.0e-10
    end
end

@testset "FOCEI isotropic and diagonal MvNormal equal the dense path (#718)" begin
    # Pullback of the dense information and score through Σ = v·I and Σ = diag(s) (Lean:
    # FoceiMvnormal.focei_iso_eq, focei_diag_eq): Eᵀ ℐ_dense E = ℐ_red, Eᵀ s_dense = s_red.
    k = 3
    μ = [0.2, -0.4, 1.0]
    y = [0.9, -1.1, 0.4]
    vech_diag = [j * (j + 1) ÷ 2 for j in 1:k]   # position of (j, j) in vech
    nd = k + k * (k + 1) ÷ 2
    for (d, ncov) in ((MvNormal(μ, 1.3), 1), (MvNormal(μ, Diagonal([2.0, 1.5, 0.8])), k))
        E = zeros(nd, k + ncov)
        for i in 1:k
            E[i, i] = 1
            E[k + vech_diag[i], k + (ncov == 1 ? 1 : i)] = 1
        end
        dd = MvNormal(μ, Matrix(cov(d)))
        Ired = NL._focei_expected_information(d)
        @test Ired isa Diagonal
        @test E' * NL._focei_expected_information(dd) * E ≈ Ired rtol = 1.0e-12
        @test E' * NL._focei_score(dd, y) ≈ NL._focei_score(d, y) rtol = 1.0e-12
        @test NL._focei_paramcount(d) == length(NL._focei_params(d)) == k + ncov
        @test NL._focei_dispersion_indices(d) == collect((k + 1):(k + ncov))
        @test NL._focei_stack_params([d], Float64) == NL._focei_params(d)
    end
    # a dense covariance above the dimension limit is refused with a message naming Laplace
    big = MvNormal(zeros(33), Matrix(1.0I, 33, 33))
    @test !NL._focei_is_supported(big)
    @test_throws r"Use Laplace" NL._focei_push_params!(Float64[], big)
    @test NL._focei_is_supported(MvNormal(zeros(784), 0.5))
    @test length(NL._focei_diag_information(MvNormal(zeros(784), 0.5))) == 785
    # a product of Normals is a diagonal MvNormal and takes the same path
    @test product_distribution(Normal.(μ, [1.2, 0.7, 0.9])) isa NL._DiagMvNormal

    # Objective and gradient: isotropic + diagonal outcomes against the same model with
    # dense covariances, k = 3, both variances depending on η.
    model_s = @Model begin
        @fixedEffects begin
            a = RealNumber(0.4)
            c = RealNumber(-0.3)
            ω = RealNumber(0.6; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y1 ~ MvNormal([a + η, a - η, 2a + 0.5η], exp(c + 0.8η))
            y2 ~ MvNormal([a * t + η, a, -η], LinearAlgebra.Diagonal([exp(2c + η), exp(2c), 1.5]))
        end
    end
    model_d = @Model begin
        @fixedEffects begin
            a = RealNumber(0.4)
            c = RealNumber(-0.3)
            ω = RealNumber(0.6; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y1 ~ MvNormal([a + η, a - η, 2a + 0.5η], Matrix(exp(c + 0.8η)^2 * LinearAlgebra.I(3)))
            y2 ~ MvNormal([a * t + η, a, -η], Matrix(LinearAlgebra.Diagonal([exp(2c + η), exp(2c), 1.5])))
        end
    end
    rng = Xoshiro(718)
    df = DataFrame(
        ID = repeat(1:4, inner = 2), t = repeat([0.0, 1.0], 4),
        y1 = [randn(rng, 3) for _ in 1:8], y2 = [randn(rng, 3) for _ in 1:8],
        v = repeat([1.0, 0.5, 2.0, 1.5], inner = 2)
    )
    og = NL.objective_and_gradient
    for lw in (nothing, :v)
        kw = lw === nothing ? (;) : (; likelihood_weights = lw)
        dm_s = DataModel(model_s, df; primary_id = :ID, time_col = :t, kw...)
        dm_d = DataModel(model_d, df; primary_id = :ID, time_col = :t, kw...)
        θ = NL.get_params(dm_s; scale = :untransformed)
        θu = NL.get_θ0_untransformed(dm_s.model.fixed.fixed)
        # the FOCEI kernel [score; curvature] at a fixed b and its θ- and b-Jacobians (dual
        # paths through the variance information) agree to rounding
        ker = map((dm_s, dm_d)) do dm
            _, infos, cc = NL._build_re_batch_infos(dm, NamedTuple())
            cache = NL.build_ll_cache(dm; force_saveat = true)
            function F(x, b)
                g, H = NL._focei_grad_negH_batch(
                    dm, infos[2], ComponentArray(x, getaxes(θu)), b, cc, cache; interaction = true
                )
                return vcat(g, vec(H))
            end
            x0 = collect(θu)
            (F(x0, [0.3]), ForwardDiff.jacobian(x -> F(x, [0.3]), x0), ForwardDiff.jacobian(b -> F(x0, b), [0.3]))
        end
        for i in 1:3
            @test ker[1][i] ≈ ker[2][i] rtol = 1.0e-12
        end
        # the inner mode to 1e-12, so the outer gradients compare at 1e-8
        tight = NL.NewtonInner(curvature = NL.FisherInformationCurvature(true), x_abstol = 1.0e-12, g_abstol = 1.0e-12)
        for M in (NL.FOCEI(inner_optimizer = tight), NL.FOCE())
            vs, gs = og(M, dm_s, θ)
            vd, gd = og(M, dm_d, θ)
            @test vs ≈ vd rtol = 1.0e-8
            @test collect(gs) ≈ collect(gd) rtol = 1.0e-8
        end
    end

    # Element-wise `missing` (#719): the masked isotropic/diagonal cells equal the dense
    # model of the observed sub-vectors (y1 without element 2, y2 without element 1).
    model_sub = @Model begin
        @fixedEffects begin
            a = RealNumber(0.4)
            c = RealNumber(-0.3)
            ω = RealNumber(0.6; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y1 ~ MvNormal([a + η, 2a + 0.5η], Matrix(exp(c + 0.8η)^2 * LinearAlgebra.I(2)))
            y2 ~ MvNormal([a, -η], Matrix(LinearAlgebra.Diagonal([exp(2c), 1.5])))
        end
    end
    dfm = copy(df)
    dfm.y1 = [Union{Missing, Float64}[v[1], missing, v[3]] for v in df.y1]
    dfm.y2 = [Union{Missing, Float64}[missing, v[2], v[3]] for v in df.y2]
    dfs = copy(df)
    dfs.y1 = [v[[1, 3]] for v in df.y1]
    dfs.y2 = [v[[2, 3]] for v in df.y2]
    dm_m = DataModel(model_s, dfm; primary_id = :ID, time_col = :t)
    dm_sub = DataModel(model_sub, dfs; primary_id = :ID, time_col = :t)
    θ = NL.get_params(dm_m; scale = :untransformed)
    tight = NL.NewtonInner(curvature = NL.FisherInformationCurvature(true), x_abstol = 1.0e-12, g_abstol = 1.0e-12)
    for M in (NL.FOCEI(inner_optimizer = tight), NL.Laplace())
        vm, gm = og(M, dm_m, θ)
        vsub, gsub = og(M, dm_sub, θ)
        @test vm ≈ vsub rtol = 1.0e-8
        @test collect(gm) ≈ collect(gsub) rtol = 1.0e-8
    end
end

@testset "FOCEI data term skips infinite information on b-independent rows (F06)" begin
    # Poisson rate 0 / Bernoulli p = 0 rows that do not depend on b: weight Inf, score NaN
    J = [1.0 0.5; 0.0 0.0]
    dists = [Poisson(2.0), Poisson(0.0)]
    @test NL._focei_data_term(J, dists, Float64) ≈ [0.5 0.25; 0.25 0.125]
    g = zeros(2)
    @test NL._focei_add_scores!(g, dists, [3.0, 0.0], J)
    @test g ≈ [0.5, 0.25]
    # non-diagonal fallback (mixed families)
    J2 = [1.0 0.0; 0.0 1.0; 0.0 0.0]
    H2 = NL._focei_data_term(J2, Any[Gamma(2.0, 1.0), Bernoulli(0.0)], Float64)
    @test H2 ≈ NL._focei_expected_information(Gamma(2.0, 1.0))
end

@testset "FOCE rejects random effects without a finite prior mean (F06)" begin
    model = @Model begin
        @fixedEffects begin
            b0 = RealNumber(0.3)
            ω = RealNumber(0.5; scale = :log)
            a = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Cauchy(b0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(exp(η), a * exp(η))
        end
    end
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [1.2, 1.4, 0.8, 0.9])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test_throws ArgumentError fit_model(dm, NL.FOCE())
    @test NL._focei_validate_distributions(dm; ode_args = (), ode_kwargs = NamedTuple()) === nothing

    # A LogitNormal random effect: b = 0 is outside its support (Exponential(0) throws in the
    # up-front outcome check) and Distributions has no `mean` for it (FOCE's prior mean).
    model_ln = @Model begin
        @fixedEffects begin
            mp = RealNumber(-0.5)
            ω = RealNumber(0.7; scale = :log)
            σ = RealNumber(0.2; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            p = RandomEffect(LogitNormal(mp, ω); column = :ID)
        end
        @formulas begin
            y ~ Exponential(p)
            z ~ Normal(p, σ * (1 + p))
        end
    end
    df_ln = DataFrame(
        ID = repeat(1:4, inner = 2), t = repeat([0.0, 1.0], 4),
        y = [0.3, 0.5, 0.2, 0.6, 0.4, 0.1, 0.7, 0.3],
        z = [0.35, 0.42, 0.28, 0.33, 0.51, 0.47, 0.3, 0.38]
    )
    dm_ln = DataModel(model_ln, df_ln; primary_id = :ID, time_col = :t)
    @test NL._default_re_approx(dm_ln) isa NL.FOCEI
    m_ref = sum(w * (1 / (1 + exp(0.5 - 0.7 * x))) * pdf(Normal(), x) for (x, w) in zip(-12:0.001:12, Iterators.repeated(0.001)))
    @test NL._foce_re_mean(LogitNormal(-0.5, 0.7)) ≈ m_ref rtol = 1.0e-8
    θln = NL.get_params(dm_ln; scale = :untransformed)
    # No analytic `mean`: the `eta = :mean` plug-in is the quadrature mean of
    # `predict(re_mode = :population)`, not 0, and differentiable in θ (#592).
    cdll_ln(x) = NL.complete_data_loglikelihood(dm_ln, ComponentArray(x, getaxes(θln)); eta = :mean)
    x_ln = collect(θln)
    @test isfinite(cdll_ln(x_ln))
    @test NL._default_random_effects_from_dm(dm_ln, NamedTuple(), θln)[1].p == NL._foce_re_mean(LogitNormal(-0.5, 0.7))
    # fit_cv uses that mean too; Pooled keeps its documented median (#603).
    @test NL._cv_population_eta(dm_ln, θln, [:p], NamedTuple())[1].p == NL._foce_re_mean(LogitNormal(-0.5, 0.7))
    @test NL._pooled_plugin_strategies(dm_ln, θln) == (:median,)
    @test NL._compute_pooled_etas(dm_ln, θln, (:median,))[1].p ≈ 1 / (1 + exp(0.5))
    eta_ref = (; p = NamedTuple{(Symbol.(1:4)...,)}(ntuple(_ -> m_ref, 4)))
    @test cdll_ln(x_ln) ≈ NL.complete_data_loglikelihood(dm_ln, θln; eta = eta_ref) rtol = 1.0e-10
    gr_ln = ForwardDiff.DiffResults.GradientResult(x_ln)
    ForwardDiff.gradient!(gr_ln, cdll_ln, x_ln)
    @test ForwardDiff.DiffResults.value(gr_ln) ≈ cdll_ln(x_ln) rtol = 1.0e-12
    @test ForwardDiff.DiffResults.gradient(gr_ln) ≈ FiniteDifferences.grad(central_fdm(5, 1), cdll_ln, x_ln)[1] rtol = 1.0e-6
    vln, gln = NL.objective_and_gradient(NL.FOCE(), dm_ln, θln)
    objln(x) = NL.objective_and_gradient(NL.FOCE(), dm_ln, ComponentArray(x, getaxes(θln)))[1]
    @test isfinite(vln)
    @test collect(gln) ≈ FiniteDifferences.grad(central_fdm(5, 1), objln, collect(θln))[1] rtol = 1.0e-5
    for M in (NL.FOCEI, NL.FOCE)
        r = fit_model(dm_ln, M(; optim_kwargs = (; maxiters = 3)); serialization = NL.EnsembleSerial())
        @test isfinite(NL.get_objective(r))
    end
end

@testset "FOCE objective is bounded when the frozen dispersion depends on θ (#457)" begin
    rng = MersenneTwister(21)
    N, nobs = 24, 3
    ids = repeat(1:N, inner = nobs)
    t = repeat(collect(1.0:nobs), N)
    ηi = 0.5 * randn(rng, N)
    mu = exp.(0.5 .+ ηi[ids] .- 0.1 .* t)
    y = mu .+ sqrt.(0.1^2 .+ (0.2 .* mu) .^ 2) .* randn(rng, length(mu))
    model = @Model begin
        @fixedEffects begin
            b0 = RealNumber(0.3)
            ωi = RealNumber(0.3; scale = :log)
            a = RealNumber(0.2; scale = :log)
            b = RealNumber(0.1; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            ηi = RandomEffect(Normal(b0, ωi); column = :ID)
        end
        @formulas begin
            mu = exp(ηi - 0.1 * t)
            y ~ Normal(mu, sqrt(a^2 + (b * mu)^2))
        end
    end
    dm = DataModel(model, DataFrame(ID = ids, t = t, y = y); primary_id = :ID, time_col = :t)
    # before #457: b0 = 108.9, ωi = 2.1e29 (objective unbounded below); Laplace: 0.58, 0.57
    p = NL.get_params(fit_model(dm, NL.FOCE()); scale = :untransformed)
    @test abs(p.b0 - 0.58) < 0.1
    @test abs(p.ωi - 0.57) < 0.1
end

@testset "FOCEI sums row by row (row_compress.jl) against the default path" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.4, scale = :log)
            ω = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            u = ConstantCovariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
            ζ = RandomEffect(Normal(0.0, 0.3); column = :ID)
            κ = RandomEffect(Normal(0.0, 0.4); column = :ID)
        end
        @formulas begin
            r = exp(a + η + ζ - u)
            k = exp(κ)
            n ~ Poisson(r * (k + t))
            y ~ Normal(r + k * t, σ * k)
        end
    end
    # person 3: the rate is 0 for all effects, so the score and information of its counts are not finite
    df = DataFrame(
        ID = repeat(1:3, inner = 4), t = repeat(0.0:3.0, 3), u = repeat([0.0, 0.2, 1000.0], inner = 4), w = 1.0,
        n = Union{Missing, Int}[1, 3, 4, 5, 2, 1, 4, 3, 0, 0, 0, 0], y = [1.2, 2.1, 3.9, 4.4, 1.0, 2.5, 3.1, 4.0, 0.1, 0.9, 2.2, 2.8]
    )
    nocount = copy(df)
    nocount.n[9:12] .= missing
    mk(d; kw...) = DataModel(model, d; primary_id = :ID, time_col = :t, kw...)
    dm = mk(df)
    θ = NL.get_params(dm; scale = :untransformed)
    _, infos, cc = NL._build_re_batch_infos(dm, NamedTuple())
    llc = NL.build_ll_cache(dm)
    # the batches are not in the order of the persons
    stream(i) = NL._focei_stream(dm, only(filter(b -> i in NL.get_inds(b), infos)), θ, [0.1, -0.2, 0.3], cc, llc, Float64)
    @test stream(1) !== nothing && stream(2) !== nothing && stream(3) === nothing
    _, (v, g), (v0, g0) = map((df[1:8, :], df, nocount)) do d
        v, g = NL.objective_and_gradient(NL.FOCEI(), mk(d), θ)
        vw, gw = NL.objective_and_gradient(NL.FOCEI(), mk(d; likelihood_weights = :w), θ)     # weights of 1: the default path
        @test isfinite(v)
        @test v ≈ vw rtol = 1.0e-9
        @test collect(g) ≈ collect(gw) rtol = 1.0e-6
        v, collect(g)
    end
    # a count of 0 at rate 0 is certain: it changes nothing
    @test v ≈ v0 rtol = 1.0e-10
    @test g ≈ g0 rtol = 1.0e-6

    # a row that reads a parameter with an index is not covered
    indexed = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η[1] * t, σ)
        end
    end
    @test model.formulas.row_inputs !== nothing && indexed.formulas.row_inputs === nothing
end
