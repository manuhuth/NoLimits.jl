using Test
using NoLimits
using JLD2
using DataFrames
using Distributions
using ComponentArrays
using SciMLBase
using Random
import Turing   # MCMC/VI need the Turing extension loaded (#36)

# ── Shared fixtures ───────────────────────────────────────────────────────────

function _simple_model_no_re()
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

function _simple_model_with_re()
    return @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
end

function _simple_model_with_priors()
    return @Model begin
        @fixedEffects begin
            a = RealNumber(0.5; prior = Normal(0.0, 1.0))
            σ = RealNumber(0.5; prior = LogNormal(0.0, 0.5))
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end
end

function _df_no_re()
    return DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [1.0, 1.1, 0.9, 1.0])
end
function _df_with_re()
    return DataFrame(
        ID = [1, 1, 2, 2, 3, 3], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0, 1.2, 1.1]
    )
end

# ── MLE ───────────────────────────────────────────────────────────────────────

@testset "Serialization MLE" begin
    model = _simple_model_no_re()
    df = _df_no_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())

    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = dm)

    @test get_objective(res) ≈ get_objective(res2)
    @test NoLimits.get_params(res).untransformed ≈ NoLimits.get_params(res2).untransformed
    @test get_iterations(res) == get_iterations(res2)
    @test get_converged(res) == get_converged(res2)
    @test get_raw(res2) === nothing
    @test get_data_model(res2) === dm
    # method is replaced by a lightweight stub on save/load
    @test get_method(res2) isa NoLimits._SavedFittingMethod
    @test get_method(res2).kind == :mle

    # Wald UQ and the summary work on the loaded fit as on the live one (F30).
    u1 = compute_uq(res; n_draws = 20, rng = Xoshiro(1))
    u2 = compute_uq(res2; n_draws = 20, rng = Xoshiro(1))
    @test get_uq_estimates(u2) ≈ get_uq_estimates(u1)
    @test NoLimits.get_uq_vcov(u2) ≈ NoLimits.get_uq_vcov(u1)
    @test NoLimits.summarize(res2).method == :mle
    # undefined standard errors (NaN, #602) survive a JLD2 round trip
    Vn = [NaN NaN; NaN 1.0]
    un = UQResult(
        :wald, :mle, [:a, :b], nothing, [0.0, 0.0], [0.0, 0.0], nothing, nothing, Vn, Vn,
        nothing, nothing, (; indefinite_parameters = [:a])
    )
    path_uq = tempname() * ".jld2"
    jldsave(path_uq; uq = un)
    ul = load(path_uq, "uq")
    @test isequal(NoLimits.get_uq_vcov(ul), Vn)
    @test get_uq_diagnostics(ul).indefinite_parameters == [:a]
    # Profile UQ refuses a restored fit and says why, instead of claiming MLE is unsupported.
    @test_throws r"ArgumentError: .*restored with load_fit" compute_uq(res2; method = :profile)

    res_extra = fit_model(dm, NoLimits.MLE(); extra_objective = θ -> 10 * θ.a^2)
    mktempdir() do dir
        path_extra = joinpath(dir, "extra.jld2")
        @test_logs (:warn, r"extra_objective is omitted") save_fit(path_extra, res_extra)
        loaded = load_fit(path_extra; dm = dm)
        @test get_objective(loaded) == get_objective(res_extra)
        @test_throws r"ArgumentError: .*extra_objective.*omitted" compute_uq(
            loaded; n_draws = 20, hessian_backend = :forwarddiff
        )
        save_fit(path_extra, loaded)
        @test_throws r"ArgumentError: .*extra_objective.*omitted" compute_uq(
            load_fit(path_extra; dm = dm); n_draws = 20
        )
    end
end

# ── MLE include_data ──────────────────────────────────────────────────────────

@testset "Serialization MLE include_data" begin
    model = _simple_model_no_re()
    df = _df_no_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())

    path = tempname() * ".jld2"
    save_fit(path, res; include_data = true)
    res2 = load_fit(path; model = model)   # no dm — reconstructed from saved df

    @test get_objective(res) ≈ get_objective(res2)
    @test NoLimits.get_params(res).untransformed ≈ NoLimits.get_params(res2).untransformed
    @test get_data_model(res2) !== nothing
    dm_other_model = DataModel(fx_nore_model(), df; primary_id = :ID, time_col = :t)
    @test_throws r"ArgumentError: .*fixed-effect names" load_fit(path; dm = dm_other_model)
    dm_other_id = DataModel(model, rename(df, :ID => :PID); primary_id = :PID, time_col = :t)
    @test_throws r"ArgumentError: .*primary_id" load_fit(path; dm = dm_other_id)
end

# ── MLE no dm ─────────────────────────────────────────────────────────────────

@testset "Serialization MLE no dm" begin
    model = _simple_model_no_re()
    df = _df_no_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())

    path = tempname() * ".jld2"
    save_fit(path, res)               # include_data=false
    res2 = load_fit(path)             # no model, no dm

    @test get_objective(res) ≈ get_objective(res2)
    @test NoLimits.get_params(res).untransformed ≈ NoLimits.get_params(res2).untransformed
    @test get_data_model(res2) === nothing
end

# ── MAP ───────────────────────────────────────────────────────────────────────

@testset "Serialization MAP" begin
    model = _simple_model_with_priors()
    df = _df_no_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MAP())

    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = dm)

    @test get_objective(res) ≈ get_objective(res2)
    @test NoLimits.get_params(res).untransformed ≈ NoLimits.get_params(res2).untransformed
    @test get_method(res2) isa NoLimits._SavedFittingMethod
    @test get_method(res2).kind == :map
end

# ── Laplace ───────────────────────────────────────────────────────────────────

@testset "Serialization Laplace" begin
    model = _simple_model_with_re()
    df = _df_with_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace())

    path = tempname() * ".jld2"
    save_fit(path, res; include_data = true)
    res2 = load_fit(path; model = model)

    @test get_objective(res) ≈ get_objective(res2)
    @test NoLimits.get_params(res).untransformed ≈ NoLimits.get_params(res2).untransformed
    @test get_iterations(res) == get_iterations(res2)

    re1 = get_random_effects(dm, res)
    re2 = get_random_effects(res2)
    @test re1.η == re2.η

    ll1 = get_loglikelihood(dm, res)
    ll2 = get_loglikelihood(res2)
    @test ll1 ≈ ll2

    # The Laplace Hessian needs the original options, which are not saved (F30).
    err = try
        compute_uq(res2; n_draws = 20)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("load_fit", sprint(showerror, err))

    df_shifted = transform(df, :ID => (ids -> ids .+ 10) => :ID)
    dm_shifted = DataModel(model, df_shifted; primary_id = :ID, time_col = :t)
    @test_throws r"ArgumentError: .*individual IDs" load_fit(path; dm = dm_shifted)

    mktempdir() do dir
        path_no_data = joinpath(dir, "fit.jld2")
        save_fit(path_no_data, res)
        df_more = vcat(df, DataFrame(ID = [4], t = [0.0], y = [1.0]))
        dm_more = DataModel(model, df_more; primary_id = :ID, time_col = :t)
        @test_throws r"ArgumentError: .*random-effect batches" load_fit(path_no_data; dm = dm_more)
        # Same IDs and times, other outcomes: the stored EB modes are not reused (#553).
        dm_other = DataModel(model, transform(df, :y => (y -> y .+ 0.3) => :y); primary_id = :ID, time_col = :t)
        res_o = @test_logs (:warn, r"fingerprint mismatch") load_fit(path_no_data; dm = dm_other)
        @test get_loglikelihood(res_o) ≈ get_loglikelihood(dm_other, res)
        @test !(get_loglikelihood(res_o) ≈ ll1)
        res_same = @test_logs min_level = Base.CoreLogging.Warn load_fit(path_no_data; dm = dm)
        @test get_loglikelihood(res_same) ≈ ll1
        @test_throws r"ArgumentError: .*parent directory does not exist" save_fit(
            joinpath(dir, "missing", "fit.jld2"), res
        )
    end
end

@testset "save_fit drops closures it cannot load back (F30)" begin
    @test !NoLimits._has_closure(sin)
    @test !NoLimits._has_closure((; abstol = 1.0e-8, saveat = [0.0, 1.0]))
    @test NoLimits._has_closure(x -> x)
    @test NoLimits._has_closure((; cb = (1, x -> 2x)))
    kw = @test_logs (:warn, r"closures") NoLimits._strip_fit_kwargs(
        (; ode_kwargs = (; callback = (x -> x,), abstol = 1.0e-8), ode_args = ())
    )
    @test kw.ode_kwargs == (; abstol = 1.0e-8)
    @test kw.ode_args == ()
    @test (@test_logs (:warn, r"could not be read") NoLimits._reconstruct_fit_kwargs(1)) ==
        (; serialization = EnsembleSerial())
end

# ── Pooled ────────────────────────────────────────────────────────────────────

@testset "Serialization SAEM keeps the Louis information (#441)" begin
    # louis = :deferred (the default, #642): the state is not saved, the note says :deferred
    res_d = fit_model(
        fx_re_dm(), NoLimits.SAEM(; louis_draws = 50, maxiters = 40, progress = false);
        serialization = _SER, rng = Random.Xoshiro(0)
    )
    @test NoLimits.get_notes(res_d).louis_deferred !== nothing
    path_d = tempname() * ".jld2"
    save_fit(path_d, res_d)
    res_d2 = load_fit(path_d; dm = fx_re_dm())
    @test NoLimits.get_notes(res_d2).louis.status === :deferred
    @test NoLimits.get_notes(res_d2).louis_deferred === nothing
    @test NoLimits.get_summary(res_d2).notes.louis_deferred === nothing
    # a restored SAEM fit keeps the notes, but Wald UQ needs the original method (refit)
    @test_throws ArgumentError compute_uq(res_d2; method = :wald)
    # a converged fit: at fx_saem's 2-iteration θ the Louis information is indefinite (#485)
    res = fit_model(
        fx_re_dm(), NoLimits.SAEM(; louis = :posterior, louis_draws = 50, maxiters = 40, progress = false);
        serialization = _SER, rng = Random.Xoshiro(0)
    )
    # this fit needs no curvature check (#584): store one
    r = NoLimits.get_result(res)
    notes = merge(NoLimits.get_notes(res), (; louis = merge(NoLimits.get_notes(res).louis, (; curvature = (; k = [1], D = [1.0; 0.0; 0.0;;], q = [0.9])))))
    res = NoLimits.FitResult(
        NoLimits.get_method(res), NoLimits.SAEMResult(r.solution, r.objective, r.iterations, r.raw, notes, r.eb_modes),
        NoLimits.get_summary(res), NoLimits.get_diagnostics(res), NoLimits.get_data_model(res),
        NoLimits.get_fit_args(res), NoLimits.get_fit_kwargs(res)
    )
    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = fx_re_dm())
    l1, l2 = NoLimits.get_notes(res).louis, NoLimits.get_notes(res2).louis
    @test l1.status == :ok
    @test l2.A == l1.A
    @test l2.B == l1.B
    @test l2.coords == l1.coords
    @test l2.A_segments == l1.A_segments && l2.se_mc_rel == l1.se_mc_rel
    @test l2.curvature == l1.curvature
end

@testset "Serialization Pooled" begin
    model = _simple_model_with_re()
    df = _df_with_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled())

    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = dm)

    @test get_objective(res) ≈ get_objective(res2)
    @test NoLimits.get_params(res).untransformed ≈ NoLimits.get_params(res2).untransformed
    @test get_random_effects(dm, res).η == get_random_effects(res2).η
    @test get_loglikelihood(dm, res) ≈ get_loglikelihood(res2)
end

# ── MCMC ──────────────────────────────────────────────────────────────────────

@testset "Serialization MCMC" begin
    model = _simple_model_with_priors()
    df = _df_no_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm, NoLimits.MCMC(;
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )

    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = dm)

    @test get_chain(res).value == get_chain(res2).value
    @test get_n_samples(res) == get_n_samples(res2)
    @test get_sampler(res2) isa NoLimits._SavedSamplerStub
    @test get_sampler(res2).kind == :nuts
end

# ── VI ────────────────────────────────────────────────────────────────────────

@testset "Serialization VI" begin
    model = _simple_model_with_priors()
    df = _df_no_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.VI(;
            turing_kwargs = (max_iter = 100, family = :meanfield, progress = false)
        )
    )

    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = dm)

    @test get_objective(res) ≈ get_objective(res2)
    @test get_vi_state(res2) === nothing
    s1 = sample_posterior(res; n_draws = 20)
    s2 = sample_posterior(res2; n_draws = 20)
    @test size(s1) == size(s2)
    @test get_vi_trace(res2) isa AbstractVector

    # Regression: the reloaded fit used to return its draws on the linked scale (log σ),
    # so σ came out negative. The model is rebuilt on load and draws are natural again.
    @test NoLimits.get_result(res2).model !== nothing
    d1 = sample_posterior(res; n_draws = 200, rng = Random.Xoshiro(3), return_names = true)
    d2 = sample_posterior(res2; n_draws = 200, rng = Random.Xoshiro(3), return_names = true)
    @test d1.names == d2.names
    @test d2.draws ≈ d1.draws
    iσ = findfirst(==(:σ), d2.names)
    @test all(>(0), d2.draws[:, iσ])
    u1 = compute_uq(res; n_draws = 20, rng = Xoshiro(1))
    u2 = compute_uq(res2; n_draws = 20, rng = Xoshiro(1))
    @test get_uq_estimates(u2) ≈ get_uq_estimates(u1)

    # Without a DataModel the model cannot be rebuilt: warn, draws stay linked.
    res3 = @test_logs (:warn, r"linked") match_mode = :any load_fit(path)
    @test NoLimits.get_result(res3).model === nothing

    # The rebuilt model keeps constants out of the linked space.
    resc = fit_model(
        dm, NoLimits.VI(; turing_kwargs = (max_iter = 30, family = :meanfield, progress = false));
        constants = (; a = 0.5)
    )
    pathc = tempname() * ".jld2"
    save_fit(pathc, resc)
    resc2 = load_fit(pathc; dm = dm)
    @test NoLimits.get_result(resc2).model !== nothing
    c1 = sample_posterior(resc; n_draws = 100, rng = Random.Xoshiro(4), return_names = true)
    c2 = sample_posterior(resc2; n_draws = 100, rng = Random.Xoshiro(4), return_names = true)
    @test c1.names == c2.names
    @test !(:a in c2.names)
    @test c2.draws ≈ c1.draws
    @test all(>(0), c2.draws[:, findfirst(==(:σ), c2.names)])
end

# ── Multistart ────────────────────────────────────────────────────────────────

@testset "Serialization Multistart" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2; prior = Normal(0.0, 2.0))
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end
    df = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [1.0, 1.1, 0.9, 1.0]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ms = NoLimits.Multistart(
        dists = (; a = Normal(1.0, 0.2)),
        n_draws_requested = 4, n_draws_used = 3
    )
    res = fit_model(ms, dm, NoLimits.MLE(; optim_kwargs = (maxiters = 2,)))

    path = tempname() * ".jld2"
    save_fit(path, res)
    res2 = load_fit(path; dm = dm)

    @test length(get_multistart_results(res)) == length(get_multistart_results(res2))
    @test get_multistart_best_index(res) == get_multistart_best_index(res2)
    @test get_objective(res) ≈ get_objective(res2)
    @test NoLimits.get_params(res).untransformed ≈ NoLimits.get_params(res2).untransformed
    @test eltype(get_multistart_errors(res2)) == String
end

# ── Format version check ──────────────────────────────────────────────────────

@testset "Serialization format version check" begin
    import JLD2
    path = tempname() * ".jld2"
    # Write a fake saved object with wrong version
    JLD2.jldsave(path; saved = (; format_version = 999))
    @test_throws ErrorException load_fit(path)

    JLD2.jldsave(path; other = 1)
    @test_throws r"ArgumentError: .*not a NoLimits fit file" load_fit(path)
end

# ── Cross-session load (fresh Julia subprocess) ───────────────────────────────
# These tests spawn a completely fresh Julia process to prove that:
#   1. load_fit does not error in a new session
#   2. get_loglikelihood / get_residuals / get_random_effects all work on the
#      reconstructed DataModel (require include_data=true + model kwarg)

@testset "Cross-session MLE: params + LL + residuals" begin
    model = _simple_model_no_re()
    df = _df_no_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.MLE())

    path = tempname() * ".jld2"
    save_fit(path, res; include_data = true)

    expected_obj = get_objective(res)
    expected_ll = get_loglikelihood(dm, res)
    expected_nres = nrow(get_residuals(res))

    script = """
    using NoLimits, Distributions, DataFrames, CairoMakie, AlgebraOfGraphics, JLD2
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale=:log)
        end
        @covariates begin t = Covariate() end
        @formulas begin y ~ Normal(a, σ) end
    end
    res = load_fit($(repr(path)); model=model)
    println(get_objective(res))
    println(get_method(res).kind)
    println(get_loglikelihood(res))
    println(nrow(get_residuals(res)))
    p = plot_fits(res)
    println(typeof(p))
    """

    script_path = tempname() * ".jl"
    write(script_path, script)

    # The test environment, not the package's own: JLD2 (load_fit) and CairoMakie
    # (plot_fits, with AlgebraOfGraphics) are optional deps of NoLimits and live only here.
    out = readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) $(script_path)`)
    lines = split(strip(out), '\n'; keepempty = false)

    @test length(lines) >= 5
    @test parse(Float64, strip(lines[end - 4])) ≈ expected_obj atol = 1.0e-10
    @test strip(lines[end - 3]) == "mle"
    @test parse(Float64, strip(lines[end - 2])) ≈ expected_ll atol = 1.0e-8
    @test parse(Int, strip(lines[end - 1])) == expected_nres
    @test occursin("Figure", strip(lines[end]))  # plot_fits returns a Makie.Figure
end

@testset "Cross-session Laplace: params + RE + LL" begin
    model = _simple_model_with_re()
    df = _df_with_re()
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Laplace())

    path = tempname() * ".jld2"
    save_fit(path, res; include_data = true)

    expected_obj = get_objective(res)
    expected_ll = get_loglikelihood(dm, res)
    expected_re = get_random_effects(dm, res)
    expected_n_ids = nrow(expected_re.η)

    script = """
    using NoLimits, Distributions, DataFrames, CairoMakie, AlgebraOfGraphics, JLD2
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale=:log)
        end
        @covariates begin t = Covariate() end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column=:ID)
        end
        @formulas begin y ~ Normal(a + η, σ) end
    end
    res = load_fit($(repr(path)); model=model)
    println(get_objective(res))
    println(get_method(res).kind)
    println(get_loglikelihood(res))
    re = get_random_effects(res)
    println(nrow(re.η))
    p = plot_fits(res)
    println(typeof(p))
    """

    script_path = tempname() * ".jl"
    write(script_path, script)

    # The test environment, not the package's own: JLD2 (load_fit) and CairoMakie
    # (plot_fits, with AlgebraOfGraphics) are optional deps of NoLimits and live only here.
    out = readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) $(script_path)`)
    lines = split(strip(out), '\n'; keepempty = false)

    @test length(lines) >= 5
    @test parse(Float64, strip(lines[end - 4])) ≈ expected_obj atol = 1.0e-10
    @test strip(lines[end - 3]) == "laplace"
    @test parse(Float64, strip(lines[end - 2])) ≈ expected_ll atol = 1.0e-8
    @test parse(Int, strip(lines[end - 1])) == expected_n_ids
    @test occursin("Figure", strip(lines[end]))  # plot_fits returns a Makie.Figure
end

# A VI model that cannot be rebuilt on load must not make load_fit fail: warn and keep
# the reloaded result (draws stay on the linked scale, as without the Turing extension).
@testset "load_fit: failed VI model rebuild only warns" begin
    @test Base.get_extension(NoLimits, :NoLimitsTuringExt) !== nothing
    r = NoLimits.VIResult(
        nothing, nothing, nothing, 0, 0, 0.0, false, nothing, nothing, nothing, nothing
    )
    # not a DataModel: `_vi_rebuild_model` throws
    out = @test_logs (:warn, r"rebuilding the VI model failed") NoLimits._restore_vi_model(
        r, "not a DataModel", (;)
    )
    @test out === r
end

@testset "a whole number as t0 keeps the fingerprint of the data" begin
    model = _simple_model_with_re()
    dm = DataModel(model, _df_with_re(); primary_id = :ID, time_col = :t, t0 = 0)
    loaded = NoLimits._reconstruct_data_model(NoLimits.get_df(dm), NoLimits._build_saved_config(dm), model)
    @test NoLimits._data_fingerprint(loaded) == NoLimits._data_fingerprint(dm)
end

# Julia 1.10 finds the code that a newer Julia stored in the same depot, but cannot renew it.
VERSION < v"1.11" && @testset "stored code is ignored before Julia 1.11" begin
    depot = mktempdir()
    dir = joinpath(depot, "nolimits_code", NoLimits._stored_prefix((:(1 + 1),)) * "0")
    mkpath(dir; mode = 0o700)
    chmod(dirname(dir), 0o700)
    write(joinpath(dir, "Project.toml"), "[deps]\n")
    pushfirst!(DEPOT_PATH, depot)
    @test_logs NoLimits._use_stored_code((:(1 + 1),))
    popfirst!(DEPOT_PATH)
end

VERSION >= v"1.11" && @testset "store_compiled: the next session loads the code" begin
    depot = mktempdir()
    script = tempname() * ".jl"
    write(
        script, """
        using NoLimits, DataFrames, Distributions
        model = @Model begin
            @fixedEffects begin
                a = RealNumber(1.0)
                ζ = FFNNParameters((1, 1, 1); function_name = :NN1, seed = 1)
                σ = RealNumber(0.5, scale=:log)
            end
            @covariates begin t = Covariate() end
            @randomEffects begin
                η = RandomEffect(Normal(a, 1.0); column=:ID)
            end
            @formulas begin y ~ Normal((t > 1 ? η : η + 0.1) + NN1([t], ζ)[1], σ) end
        end
        df = DataFrame(ID = repeat(["kolibri1", "kolibri2", "kolibri3"]; inner = 3), t = repeat(0.0:2.0, 3), y = [1.0, 1.2, 0.9, 2.0, 1.7, 2.1, 0.3, 0.6, 0.2])
        dm = scale_inputs(DataModel(model, df; primary_id = :ID, time_col = :t))
        if ARGS[1] == "store"
            store_compiled(dm, NoLimits.Laplace())
            files = [joinpath(r, f) for (r, _, fs) in walkdir(joinpath(first(DEPOT_PATH), "nolimits_code")) for f in fs]
            println(length(files), " ", any(f -> occursin("kolibri", String(read(f))), files))
        else
            t = @timed fit_model(dm, NoLimits.Laplace())
            println(count(k -> startswith(k.name, "NLC_"), collect(keys(Base.loaded_modules))), " ", t.compile_time < 3, " ", get_objective(t.value))
        end
        """
    )
    # the last line of the output of a new session with its own first depot
    session(mode) = split(
        last(
            split(
                readchomp(
                    addenv(
                        `$(Base.julia_cmd()) --project=$(Base.active_project()) $script $mode`,
                        "JULIA_DEPOT_PATH" => join([depot; DEPOT_PATH], Sys.iswindows() ? ';' : ':')
                    )
                ), '\n'
            )
        )
    )
    n, data_left = session("store")
    @test parse(Int, n) >= 3        # project, source and compiled code
    @test data_left == "false"
    loaded, fast, objective = session("fit")
    @test loaded == "1"
    @test fast == "true"
    root = joinpath(depot, "nolimits_code")
    @test NoLimits._is_private(root)
    Sys.iswindows() || chmod(root, 0o755)   # open to others: not read
    loaded, _, objective2 = session("fit")
    @test loaded == (Sys.iswindows() ? "1" : "0")
    @test objective == objective2
    if Sys.islinux()   # the folder of another user, which cannot be listed, does not stop `@Model`
        rm(root; recursive = true)
        symlink("/root", root)
        pushfirst!(DEPOT_PATH, depot)
        @test (@test_logs (:warn, r"belongs to another user") match_mode = :any NoLimits._use_stored_code((nothing,))) === nothing
        popfirst!(DEPOT_PATH)
    end
    # another type at every `@Model`: refused before the fit runs
    helped = @Model begin
        @helpers begin
            half(u) = u / 2
        end
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(half(a), σ)
        end
    end
    @test_throws "@helpers" store_compiled(DataModel(helped, _df_no_re(); primary_id = :ID, time_col = :t), NoLimits.MLE())
    # an editor package that no environment holds is not a dependency of the stored code
    @eval Main module NLEditorTool end
    id = Base.PkgId(Base.UUID("6c1a6ff2-1111-4c4c-9a9a-0123456789ab"), "NLEditorTool")
    Base.loaded_modules[id] = Main.NLEditorTool
    used = NoLimits._script_packages()
    delete!(Base.loaded_modules, id)
    @test !(id in used) && any(u -> u.name == "DataFrames", used)
end
