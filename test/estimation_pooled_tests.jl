using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using Random
using ForwardDiff
using Statistics
using LinearAlgebra
using OptimizationOptimisers

# ─── helpers ──────────────────────────────────────────────────────────────────────

function _pooled_df(;
        n_ids = 12, n_obs = 6, rng = MersenneTwister(11),
        gen = (id, t, rng) -> 1.0 + 0.5 * t + 0.3 * randn(rng)
    )
    rows = NamedTuple[]
    for id in 1:n_ids
        for j in 1:n_obs
            t = (j - 1) / max(1, n_obs - 1)
            push!(rows, (ID = id, t = t, Age = 20.0 + 2.0 * id, y = gen(id, t, rng)))
        end
    end
    return DataFrame(rows)
end

# shared fixtures — reused across testsets to cut @Model codegen
_pooled_mean_model = @Model begin
    @fixedEffects begin
        μ = RealNumber(0.5)
        ω = RealNumber(0.5, scale = :log)
        σ = RealNumber(0.4, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(μ, ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(η, σ)
    end
end

_pooled_agecov_model = @Model begin
    @fixedEffects begin
        γ = RealNumber(0.01)
        ω = RealNumber(0.5, scale = :log)
        σ = RealNumber(0.4, scale = :log)
    end
    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:Age])
    end
    @randomEffects begin
        η = RandomEffect(Normal(γ * x.Age, ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(η, σ)
    end
end

function _pooled_init_model()
    return @Model begin
        @fixedEffects begin
            μ = RealNumber(0.0)
            ω = RealNumber(0.5, scale = :log)
            b = RealNumber(0.0)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + b * t, σ)
        end
    end
end

# ─── 1. shared parameter (RE dist + formulas) must be estimated ───────────────────

@testset "pooled shared mean parameter is estimated" begin
    model = @Model begin
        @fixedEffects begin
            μ_pop = RealNumber(0.1)
            ω = RealNumber(0.8, scale = :log)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ_pop, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(μ_pop + η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 1.6 + 0.2 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    # μ_pop is structural (appears in @formulas) — never frozen
    @test :μ_pop in notes.structural_in_re
    @test !(:μ_pop in notes.frozen_dispersion)
    @test !(:μ_pop in notes.frozen_collinear)
    # ω is dispersion-only — frozen and spread-confirmed
    @test :ω in notes.frozen_dispersion
    @test !(:ω in notes.frozen_inert)
    @test !(:ω in notes.frozen_unverified)

    # plug-in η = μ_pop ⇒ y-mean = 2 μ_pop ⇒ μ̂_pop ≈ ȳ/2
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.μ_pop ≈ mean(df.y) / 2 atol = 1.0e-3
    @test θ̂.ω ≈ 0.8 rtol = 1.0e-12  # frozen at initial value (log-scale round trip)
end

# ─── 2. RE-dist-only mean parameter must be estimated, ω frozen ───────────────────

@testset "pooled RE-only mean parameter is estimated" begin
    model = _pooled_init_model()
    df = _pooled_df(; gen = (id, t, rng) -> 1.2 + 0.5 * t + 0.2 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    @test !(:μ in notes.frozen_dispersion)
    @test !(:μ in notes.frozen_collinear)
    @test :ω in notes.frozen_dispersion
    @test notes.plugin.η == :mean

    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.μ ≈ 1.2 atol = 0.1
    # atol covers the different seeded-RNG stream on Julia 1.10 (b̂ ≈ 0.635 there)
    @test θ̂.b ≈ 0.5 atol = 0.2
    @test θ̂.ω ≈ 0.5 rtol = 1.0e-12

    # 11. eta_vec stored at θ̂, not θ₀: plug-in η must equal μ̂
    re = NoLimits.get_random_effects(res)
    @test all(re.η.η_1 .≈ θ̂.μ)

    # get_loglikelihood is consistent with the reported objective
    @test NoLimits.get_loglikelihood(
        res; serialization = NoLimits.EnsembleSerial()
    ) ≈
        -NoLimits.get_objective(res) atol = 1.0e-8
end

# ─── 3. covariate-parameterized RE mean ───────────────────────────────────────────

@testset "pooled covariate-dependent RE mean" begin
    model = _pooled_agecov_model
    df = _pooled_df(; gen = (id, t, rng) -> 0.05 * (20.0 + 2.0 * id) + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    @test !(:γ in notes.frozen_dispersion)
    @test !(:γ in notes.frozen_collinear)
    @test :ω in notes.frozen_dispersion

    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.γ ≈ 0.05 atol = 5.0e-3

    # per-individual plug-ins differ with Age and sit at γ̂ * Age
    re = NoLimits.get_random_effects(res)
    ages = [20.0 + 2.0 * id for id in re.η.ID]
    @test all(isapprox.(re.η.η_1, θ̂.γ .* ages; atol = 1.0e-8))

    # Another DataModel gets the stored plug-ins of its own individuals, by ID (#553).
    df_sub = df[df.ID .>= 7, :][end:-1:1, :]
    dm_sub = DataModel(model, df_sub; primary_id = :ID, time_col = :t)
    re_sub = NoLimits.get_random_effects(dm_sub, res)
    @test sort(re_sub.η.ID) == 7:12
    @test all(isapprox.(re_sub.η.η_1, θ̂.γ .* [20.0 + 2.0 * id for id in re_sub.η.ID]; atol = 1.0e-8))
    η_sub = [
        ComponentArray(η = θ̂.γ * (20.0 + 2.0 * NoLimits._individual_id(dm_sub, i)))
            for i in eachindex(NoLimits.get_individuals(dm_sub))
    ]
    @test NoLimits.get_loglikelihood(dm_sub, res; serialization = NoLimits.EnsembleSerial()) ≈
        NoLimits.loglikelihood(dm_sub, θ̂, η_sub) atol = 1.0e-8
    df_new = df[df.ID .== 1, :]
    df_new.ID .= 99
    dm_new = DataModel(model, df_new; primary_id = :ID, time_col = :t)
    @test_throws ArgumentError NoLimits.get_random_effects(dm_new, res)
    @test_throws ArgumentError NoLimits.get_loglikelihood(dm_new, res)

    df_flat = copy(fx_recov_df())
    df_flat.Age .= 30.0
    dm_flat = DataModel(fx_recov_model(), df_flat; primary_id = :ID, time_col = :t)
    for b0 in (0.02, 0.03)
        res_flat = fit_model(
            dm_flat, NoLimits.Pooled();
            theta_0_untransformed = ComponentArray(a = 0.1, b = b0, σ = 0.3),
            serialization = NoLimits.EnsembleSerial()
        )
        notes_flat = NoLimits.get_notes(res_flat)
        θ_flat = NoLimits.get_params(res_flat; scale = :untransformed)
        @test notes_flat.frozen_collinear == (:b,)
        @test isempty(notes_flat.postfit_violations)
        @test θ_flat.b == b0
        @test θ_flat.a + 30.0 * θ_flat.b ≈ mean(df_flat.y) atol = 1.0e-5
    end

    res_varying = fit_model(fx_recov_dm(), NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    @test isempty(NoLimits.get_notes(res_varying).frozen_collinear)
end

# ─── 4. Beta RE: only the mean ratio is identified → collinear freeze ─────────────

@testset "pooled Beta RE collinearity freeze" begin
    model = @Model begin
        @fixedEffects begin
            α = RealNumber(2.0, scale = :log)
            β = RealNumber(3.0, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Beta(α, β); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 0.7 + 0.05 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    # both move the mean — neither is dispersion-frozen; later-declared β is
    # collinear-frozen, α stays free and tunes the mean ratio
    @test isempty(notes.frozen_dispersion)
    @test notes.frozen_collinear == (:β,)
    @test !(:α in notes.frozen_collinear)

    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.β ≈ 3.0 rtol = 1.0e-12
    @test θ̂.α / (θ̂.α + θ̂.β) ≈ mean(df.y) atol = 5.0e-3

    # identifiable_only=false keeps both free
    res2 = fit_model(
        dm, NoLimits.Pooled(identifiable_only = false);
        serialization = NoLimits.EnsembleSerial()
    )
    notes2 = NoLimits.get_notes(res2)
    @test isempty(notes2.frozen_collinear)

    # α ends on its bound and cannot compensate β = 3: a warning, or a refit with β free
    ub = (; α = log(3.0))
    r = @test_logs (:warn, r"frozen parameter\(s\) β matter") match_mode = :any fit_model(
        dm, NoLimits.Pooled(; ub); serialization = _SER
    )
    @test NoLimits.get_notes(r).postfit_violations == (:β,)
    r = fit_model(dm, NoLimits.Pooled(; ub, refreeze_check = :refit); serialization = _SER)
    @test NoLimits.get_notes(r).unfrozen_postfit == (:β,)
    @test NoLimits.get_objective(r) ≈ NoLimits.get_objective(res) rtol = 1.0e-6
    # of α > β the code holds α, which β on its bound cannot compensate
    θ0 = ComponentArray(α = 5.0, β = 1.0, σ = 0.3)
    r = fit_model(dm, NoLimits.Pooled(; ub = (; β = log(1.5)), refreeze_check = :refit); theta_0_untransformed = θ0, serialization = _SER)
    @test NoLimits.get_notes(r).unfrozen_postfit == (:α,)
    @test NoLimits.get_objective(r) ≈ NoLimits.get_objective(res) rtol = 1.0e-6
end

# ─── 5. LogNormal RE: ω moves the mean but is collinear with μ ────────────────────

@testset "pooled LogNormal RE rank freeze" begin
    model = @Model begin
        @fixedEffects begin
            μl = RealNumber(0.0)
            ωl = RealNumber(0.4, scale = :log)
            F = RealNumber(1.0, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(LogNormal(μl, ωl); column = :ID)
        end
        @formulas begin
            y ~ Normal(F * η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 1.5 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); constants = (; F = 1.0), serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    # mean = exp(μl + ωl²/2): ωl is NOT a zero column (it shifts the mean) but is
    # collinear with μl — frozen by rank, not by the dispersion test
    @test isempty(notes.frozen_dispersion)
    @test notes.frozen_collinear == (:ωl,)

    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test exp(θ̂.μl + θ̂.ωl^2 / 2) ≈ mean(df.y) atol = 5.0e-3

    # F * LogNormal(0, ωl) is LogNormal(log(F), ωl): a penalty on F must not free ωl there either
    function fit(d = dm; kw...)
        r = fit_model(d, NoLimits.Pooled(); serialization = _SER, kw...)
        return NoLimits.get_notes(r).frozen_collinear, NoLimits.get_params(r; scale = :untransformed), NoLimits.get_objective(r)
    end
    held_F, θ_F, obj_F = fit(; constants = (; μl = 0.0), penalty = (; F = 5.0))
    held_μ, θ_μ, obj_μ = fit(; constants = (; F = 1.0), extra_objective = θ -> 5 * exp(2 * θ.μl))
    @test held_F == held_μ == (:ωl,)
    @test obj_F ≈ obj_μ rtol = 1.0e-6
    @test θ_F.F ≈ exp(θ_μ.μl) rtol = 1.0e-4
    # nor when all levels of η belong to one individual
    df.ALL .= 1
    held, _, obj = fit(DataModel(model, df; primary_id = :ALL, time_col = :t); constants = (; μl = 0.0), penalty = (; F = 5.0))
    @test held == (:ωl,)
    @test obj ≈ obj_F rtol = 1.0e-6
    # a typical value stays free next to such an F, also where it changes the sd more than the mean
    held, θ̂, _ = fit(; constants = (; ωl = 1.0), extra_objective = θ -> 10 * (θ.F - 2)^2)
    @test isempty(held)
    @test θ̂.F ≈ 2.0 rtol = 1.0e-4
    @test 2 * exp(θ̂.μl + 0.5) ≈ mean(df.y) rtol = 1.0e-4

    # Next to a partner that extra_objective ties, only a parameter that shifts or scales an effect is
    # free: V of p[1] and the location μ of a mixture. ω stays held at both signs and both start values,
    # ωq although it changes the mean more than the spread, and θ whatever unit the effect e1 has.
    model = @Model begin
        @fixedEffects begin
            A = RealNumber(1.0, scale = :log)
            ω = RealNumber(1.0, scale = :log)
            F = RealNumber(1.0, scale = :log)
            V = RealNumber(1.0, scale = :log)
            ωq = RealNumber(1.2, scale = :log)
            a = RealNumber(0.0)
            θ = RealNumber(0.5, scale = :log)
            μ = RealNumber(0.1)
            Q = RealNumber(1.0, scale = :log)
            ωr = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            r = RandomEffect(LogNormal(log(Q) - ωr^2, ωr); column = :ID)
            p = RandomEffect(product_distribution([LogNormal(log(V), 0.5), Normal(-ω^2 / 2, ω)]); column = :ID)
            q = RandomEffect(LogNormal(-ωq^2, ωq); column = :ID)
            e1 = RandomEffect(Normal(1.0e7 * θ, 1.0); column = :ID)
            e2 = RandomEffect(Normal(0.0, θ); column = :ID)
            m = RandomEffect(MixtureModel([Normal(μ, 1.0), Normal(μ + 2, 1.0), Normal(μ - 1, 1.0)], [0.6, 0.3, 0.1]); column = :ID)
        end
        @formulas begin
            y ~ Normal(A * exp(p[2]), σ)
            z ~ Normal(F * p[1] * q, σ)
            w ~ Normal(a + 1.0e-7 * e1 + e2 + m, σ)
            u ~ Normal(r, σ)
        end
    end
    df.z = 2 .* df.y
    df.w = 3 .* df.y
    df.u = copy(df.y)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    for ω in (1.0, 2.0)
        θ0 = ComponentArray(; A = 1.0, ω, F = 1.0, V = 1.0, ωq = 1.2, a = 0.0, θ = 0.5, μ = 0.1, Q = 1.0, ωr = 0.3, σ = 0.3)
        extra_objective = θ -> 1.0e-3 * log(θ.A)^2 + log(θ.F)^2 + (θ.a - 1)^2
        held, θ̂, _ = fit(dm; extra_objective, theta_0_untransformed = θ0)
        @test Set(held) == Set((:ω, :ωq, :θ, :ωr))
        @test [θ̂.ω, θ̂.ωq, θ̂.θ, θ̂.ωr] ≈ [ω, 1.2, 0.5, 0.3] rtol = 1.0e-12
        @test [θ̂.F, θ̂.a] ≈ [1.0, 1.0] rtol = 1.0e-3
        @test [θ̂.V * exp(0.125 - 1.2^2 / 2), 1.5 + θ̂.μ + 0.5] ≈ [mean(df.z), mean(df.w)] rtol = 1.0e-3
    end
    # ωr is not fitted to the mean either when Q ends on a bound
    res = fit_model(dm, NoLimits.Pooled(; ub = (; Q = log(1.2)), refreeze_check = :refit); serialization = _SER)
    notes = NoLimits.get_notes(res)
    @test :ωr in notes.frozen_collinear && isempty(notes.unfrozen_postfit) && isempty(notes.postfit_violations)
    # from ωr = 0.84 on it is Q that is held: a warning, and Q is free with ωr as a constant
    constants = (; ωr = 1.2)
    θ0 = ComponentArray(; A = 1.0, ω = 1.0, F = 1.0, V = 1.0, ωq = 1.2, a = 0.0, θ = 0.5, μ = 0.1, Q = 1.0, constants..., σ = 0.3)
    held, _, _ = @test_logs (:warn, r"Q is held at its start value and ωr is fitted") match_mode = :any fit(dm; theta_0_untransformed = θ0)
    @test :Q in held && !(:ωr in held)
    logs, _ = Test.collect_test_logs() do
        NoLimits._pooled_init_theta(dm, NoLimits.Laplace(), true, NamedTuple(), (; theta_0_untransformed = θ0, serialization = _SER))
    end
    @test !any(l -> occursin("is fitted to the mean", string(l.message)), logs)
    held, θ̂, _ = fit(dm; theta_0_untransformed = θ0, constants)
    @test !(:Q in held) && isapprox(θ̂.Q * exp(-1.2^2 / 2), mean(df.y); rtol = 1.0e-3)
end

# ─── 6. Cauchy RE: median plug-in, IQR spread verification ────────────────────────

@testset "pooled Cauchy RE median plug-in" begin
    model = @Model begin
        @fixedEffects begin
            m = RealNumber(0.0)
            s = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Cauchy(m, s); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 0.8 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    @test notes.plugin.η == :median
    @test !(:m in notes.frozen_dispersion)
    # median(Cauchy(m, s)) = m: s is dispersion-frozen, confirmed via IQR = 2s
    @test :s in notes.frozen_dispersion
    @test !(:s in notes.frozen_inert)
    @test !(:s in notes.frozen_unverified)

    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.m ≈ 0.8 atol = 0.05
end

# ─── 7. truncated RE (finite bounds): dual-safe closed-form mean through Φ ────────

@testset "pooled truncated Normal RE" begin
    model = @Model begin
        @fixedEffects begin
            μt = RealNumber(0.5)
            ωt = RealNumber(0.4, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(truncated(Normal(μt, ωt), 0.0, 50.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 0.9 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    @test notes.plugin.η == :mean
    # both μt and ωt move the truncated mean → neither dispersion-frozen;
    # with identical individuals the map is rank-1 → ωt collinear-frozen
    @test isempty(notes.frozen_dispersion)
    @test notes.frozen_collinear == (:ωt,)

    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    fitted = mean(truncated(Normal(θ̂.μt, θ̂.ωt), 0.0, 50.0))
    @test fitted ≈ mean(df.y) atol = 5.0e-3
end

# ─── 7b. half-line truncation: Dual-safe mean; a Dual-unsafe plug-in demotes to :zero ───

@testset "pooled dual-unsafe plug-in demotion" begin
    # Distributions' mean of a Normal truncated at Inf (or with an absent bound) has NaN
    # ForwardDiff partials; the closed form keeps the :mean plug-in (#566).
    for (f, ref) in (
            (μ -> NoLimits._re_mean(truncated(Normal(μ, 1.0), 0.0, Inf)), 0.6296862),
            (μ -> NoLimits._re_mean(truncated(Normal(μ, 1.0); lower = 0.0)), 0.6296862),
            (μ -> NoLimits._re_mean(truncated(Normal(μ, 0.8), -Inf, 3.0)), nothing),
            (μ -> NoLimits._re_median(truncated(Normal(μ, 0.8), -Inf, 3.0)), nothing),
        )
        d = ForwardDiff.derivative(f, 1.0)
        @test isfinite(d)
        @test d ≈ (ref === nothing ? (f(1.0 + 1.0e-6) - f(1.0 - 1.0e-6)) / 2.0e-6 : ref) rtol = 1.0e-5
    end
    @test NoLimits._re_mean(truncated(Normal(1.0, 0.8), 0.0, Inf)) ≈ mean(truncated(Normal(1.0, 0.8), 0.0, Inf)) rtol = 1.0e-12
    @test NoLimits._re_mean(truncated(Normal(1.0, 0.8), -Inf, 3.0)) ≈ mean(truncated(Normal(1.0, 0.8), -Inf, 3.0)) rtol = 1.0e-12

    model = @Model begin
        @fixedEffects begin
            μt = RealNumber(0.5)
            ωt = RealNumber(0.4, scale = :log)
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(truncated(Normal(μt, ωt), 0.0, Inf); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 0.9 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    @test NoLimits.get_notes(res).plugin.η == :mean
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.a + mean(truncated(Normal(θ̂.μt, θ̂.ωt), 0.0, Inf)) ≈ mean(df.y) atol = 5.0e-3
    # ωt mainly changes the spread, so a penalty on a does not free it (the variance is Dual-unsafe too)
    r_a = fit_model(dm, NoLimits.Pooled(); constants = (; μt = 1.0), penalty = (; a = 1.0), serialization = _SER)
    @test NoLimits.get_notes(r_a).frozen_collinear == (:ωt,)

    # The median of a truncated Gamma has no ForwardDiff derivative (its quantile does not
    # accept Duals): the plug-in demotes to :zero and the RE parameters freeze.
    model_g = @Model begin
        @fixedEffects begin
            kt = RealNumber(2.0, scale = :log)
            θt = RealNumber(0.5, scale = :log)
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(truncated(Gamma(kt, θt), 0.1, Inf); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    dm_g = DataModel(model_g, df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"demoted") match_mode = :any begin
        fit_model(dm_g, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    end
    notes = NoLimits.get_notes(res)
    @test notes.plugin.η == :zero
    @test :kt in notes.frozen_dispersion
    @test :θt in notes.frozen_dispersion
    # the structural intercept absorbs the data mean with η ≡ 0
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.a ≈ mean(df.y) atol = 5.0e-3
end

# ─── 8. normalizing flow RE: MC plug-in, weakly identified ψ ──────────────────────

@testset "pooled flow RE MC plug-in" begin
    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            ψ = NPFParameter(1, 2; seed = 1, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(NormalizingPlanarFlow(ψ); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + sat(η), σ)
        end
    end
    df = _pooled_df(; n_ids = 8, n_obs = 4, gen = (id, t, rng) -> 0.6 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm, NoLimits.Pooled(mc_draws = 64);
        serialization = NoLimits.EnsembleSerial()
    )
    notes = NoLimits.get_notes(res)

    @test notes.plugin.η == :mc_mean
    # ψ shifts the plug-in mean only as the intercept a does, so it is frozen (#498)
    @test !(:ψ in notes.frozen_dispersion)
    @test :ψ in notes.frozen_collinear
    @test NoLimits.get_converged(res) isa Bool

    # plug-in is the fixed-draw MC mean, not zero
    re = NoLimits.get_random_effects(res)
    @test all(isfinite, re.η.η_1)

    # heterogeneous shapes: one concretely typed fill, the covariate-free plug-in reused (#527)
    lay = NoLimits._pooled_eta_layout(dm)
    @test lay isa NoLimits._PooledEtaLayout
    @test lay.reuse == [true]
    θ0 = NoLimits.get_θ0_untransformed(model.fixed.fixed)
    strategies = NoLimits._pooled_plugin_strategies(dm, θ0; mc_draws = 16)
    ηs = @inferred NoLimits._compute_pooled_etas(dm, θ0, strategies, lay)
    @test isconcretetype(typeof(ηs))
    @test all(η -> η.η == ηs[1].η, ηs)
end

# ─── 9. inert parameter: moves neither plug-in nor spread → loud warning ──────────

@testset "pooled inert RE parameter warning" begin
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.5)
            ω = RealNumber(0.4, scale = :log)
            d = RealNumber(0.3)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω + 0.0 * d); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 0.7 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"no detectable influence") match_mode = :any begin
        fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    end
    notes = NoLimits.get_notes(res)
    @test :d in notes.frozen_inert
    @test :ω in notes.frozen_dispersion
    @test !(:ω in notes.frozen_inert)
end

# ─── 10. AD gradient through the η(θ) path matches finite differences ─────────────

@testset "pooled AD gradient includes plug-in path" begin
    model = _pooled_mean_model
    df = _pooled_df(; n_ids = 6, n_obs = 4, gen = (id, t, rng) -> 0.9 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    θ0 = NoLimits.get_θ0_untransformed(model.fixed.fixed)
    strategies = NoLimits._pooled_plugin_strategies(dm, θ0)
    axs = getaxes(θ0)
    f = function (x::AbstractVector)
        θ = ComponentArray(x, axs)
        ηv = NoLimits._compute_pooled_etas(dm, θ, strategies)
        return NoLimits.loglikelihood(dm, θ, ηv; serialization = NoLimits.EnsembleSerial())
    end
    x0 = collect(Float64, θ0)
    g_ad = ForwardDiff.gradient(f, x0)
    h = 1.0e-6
    g_fd = map(1:length(x0)) do j
        e = zeros(length(x0))
        e[j] = 1.0
        (f(x0 .+ h .* e) - f(x0 .- h .* e)) / (2h)
    end
    @test g_ad ≈ g_fd atol = 1.0e-4
    # gradient w.r.t. μ flows ONLY through the plug-in η — must be nonzero
    @test abs(g_ad[1]) > 1.0e-3
end

# ─── 11. user constants override and interact correctly ───────────────────────────

@testset "pooled user constants interplay" begin
    model = _pooled_mean_model
    df = _pooled_df(; gen = (id, t, rng) -> 1.0 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    # fixing μ via user constants: plug-in η must respect the constant, σ adapts
    res = fit_model(
        dm, NoLimits.Pooled(); constants = (μ = 0.7,),
        serialization = NoLimits.EnsembleSerial()
    )
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.μ == 0.7
    re = NoLimits.get_random_effects(res)
    @test all(re.η.η_1 .== 0.7)
end

# ─── 12. force_free keeps a dispersion parameter free ─────────────────────────────

@testset "pooled force_free" begin
    model = _pooled_mean_model
    df = _pooled_df(; gen = (id, t, rng) -> 0.8 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm, NoLimits.Pooled(force_free = [:ω]);
        serialization = NoLimits.EnsembleSerial()
    )
    notes = NoLimits.get_notes(res)
    @test !(:ω in notes.frozen_dispersion)
    # flat direction: ω stays at its start value but is formally free
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.ω ≈ 0.5 atol = 1.0e-6

    # extra_objective and penalty terms on ω keep it free, so they are minimised
    ser = (; serialization = NoLimits.EnsembleSerial())
    r_eo = fit_model(dm, NoLimits.Pooled(); extra_objective = θ -> 20 * (θ.ω - 0.9)^2, ser...)
    @test !(:ω in NoLimits.get_notes(r_eo).frozen_dispersion)
    @test NoLimits.get_params(r_eo; scale = :untransformed).ω ≈ 0.9 atol = 1.0e-3
    r_pen = fit_model(dm, NoLimits.Pooled(); penalty = (; ω = 2.0), ser...)
    @test !(:ω in NoLimits.get_notes(r_pen).frozen_dispersion)
    @test NoLimits.get_params(r_pen; scale = :untransformed).ω < 0.4

    # a plain-vector box has one entry per free fixed effect, frozen ω included
    r_nt = fit_model(dm, NoLimits.Pooled(; lb = (; μ = -8.0, σ = -8.0), ub = (; μ = 8.0, σ = 8.0)); ser...)
    r_v = fit_model(dm, NoLimits.Pooled(; lb = fill(-8.0, 3), ub = fill(8.0, 3)); ser...)
    @test NoLimits.get_params(r_v; scale = :untransformed).μ ≈
        NoLimits.get_params(r_nt; scale = :untransformed).μ atol = 1.0e-6
    @test fit_model(dm, NoLimits.Pooled(; lb = fill(-8.0, 2), ub = fill(8.0, 2)); ser...) isa FitResult

    # The fit stores the box it searched, so Wald UQ sees a binding pre-freeze vector bound
    # also with user constants (it fell back to the declared bounds, at_bound = []) (#507).
    r_vb = fit_model(dm, NoLimits.Pooled(; ub = [0.5, 8.0]); constants = (; σ = 0.1), ser...)
    @test NoLimits.get_params(r_vb; scale = :untransformed).μ ≈ 0.5 atol = 1.0e-6
    @test :ω in NoLimits.get_notes(r_vb).frozen_dispersion
    @test NoLimits.get_fit_kwargs(r_vb).fit_bounds.ub.μ ≈ 0.5
    uq_vb = compute_uq(r_vb; n_draws = 20, ser...)
    @test NoLimits.get_uq_diagnostics(uq_vb).at_bound == [:μ]

    # a likelihood that is never finite returns the start with a warning
    df_bad = copy(df)
    df_bad.y[1] = 1.0e200
    dm_bad = DataModel(model, df_bad; primary_id = :ID, time_col = :t)
    @test_logs (:warn, r"Pooled: the objective never became finite") match_mode = :any fit_model(
        dm_bad, NoLimits.Pooled(); ser...
    )
end

# ─── 12b. a collinear parameter is held only while a structural one compensates it ─

@testset "pooled collinear parameter with a penalty, extra_objective or bound" begin
    # one observation per individual at t = 1: the data only give μ + b
    df = _pooled_df(; n_ids = 40, n_obs = 1, gen = (id, t, rng) -> 3.0 + 0.5 * randn(rng))
    df.t .= 1.0
    dm = DataModel(_pooled_init_model(), df; primary_id = :ID, time_col = :t)
    ȳ = mean(df.y)
    best = -sum(logpdf.(Normal(ȳ, std(df.y; corrected = false)), df.y))
    function fit(method = NoLimits.Pooled(); kw...)
        r = fit_model(dm, method; serialization = _SER, kw...)
        return NoLimits.get_notes(r), NoLimits.get_params(r; scale = :untransformed), NoLimits.get_objective(r)
    end
    # b compensates the held μ, also next to a penalty on another parameter
    for kw in ((;), (; penalty = (; σ = 0.1)))
        notes, θ, _ = fit(; kw...)
        @test notes.frozen_collinear == (:μ,) && isempty(notes.postfit_violations)
        @test θ.μ == 0.0 && isapprox(θ.b, ȳ; rtol = 1.0e-4)
    end
    # a term on b or on μ decides between them and costs nothing at the optimum
    for (kw, μ) in (((; penalty = (; b = 50.0)), ȳ), ((; extra_objective = θ -> 10 * (θ.μ - 1)^2), 1.0))
        notes, θ, obj = fit(; kw...)
        @test isempty(notes.frozen_collinear)
        @test θ.μ ≈ μ rtol = 1.0e-4
        @test obj ≈ best rtol = 1.0e-6
    end
    # b ends on its bound and cannot compensate μ = 0: a warning, or a refit with μ free
    ub = (; b = 1.0)
    notes, _, obj = @test_logs (:warn, r"frozen parameter\(s\) μ matter") match_mode = :any fit(NoLimits.Pooled(; ub))
    @test notes.postfit_violations == (:μ,) && obj > best + 10
    notes, θ, obj = fit(NoLimits.Pooled(; ub, refreeze_check = :refit))
    @test notes.unfrozen_postfit == (:μ,) && isempty(notes.postfit_violations)
    @test obj ≈ best rtol = 1.0e-6
    @test θ.b <= 1.0
    # the refit does not get stuck on the bound (without a new start value some of these fits do)
    θ0 = ComponentArray(μ = 0.0, ω = 0.5, b = 0.0, σ = 1.0)
    y = copy(df.y)
    for f in 0.1:0.1:1.0
        df.y .= ȳ .+ f .* (y .- ȳ)
        dm = DataModel(_pooled_init_model(), df; primary_id = :ID, time_col = :t)
        _, _, obj = fit(NoLimits.Pooled(; ub, refreeze_check = :refit); theta_0_untransformed = θ0)
        @test obj ≈ best + length(y) * log(f) rtol = 1.0e-6
    end
    # as a pre-fit there is nothing to warn about: μ is only a start value
    @test_logs min_level = Base.CoreLogging.Warn NoLimits._pooled_init_theta(
        dm, NoLimits.Laplace(), NoLimits.Pooled(; ub), NamedTuple(), (; serialization = _SER)
    )
    # the pooled_init pre-fit freezes on the data only
    kw = (; penalty = (; b = 50.0), serialization = _SER)
    @test NoLimits._pooled_init_theta(dm, NoLimits.Laplace(), true, NamedTuple(), kw).μ == 0.0
end

# ─── 13. MvNormal RE: vector mean free, covariance frozen ─────────────────────────

@testset "pooled MvNormal RE" begin
    model = @Model begin
        @fixedEffects begin
            μv = RealVector([0.2, 0.3])
            Ω = RealPSDMatrix([1.0 0.0; 0.0 1.0], scale = :cholesky)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(μv, Ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η[1] + η[2] * t, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 0.5 + 0.4 * t + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)

    @test !(:μv in notes.frozen_dispersion)
    @test :Ω in notes.frozen_dispersion
    @test !(:Ω in notes.frozen_inert)

    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test θ̂.μv[1] ≈ 0.5 atol = 0.1
    @test θ̂.μv[2] ≈ 0.4 atol = 0.15

    # the same data as one individual with a vector η per level
    df.ALL .= 1
    r = fit_model(DataModel(model, df; primary_id = :ALL, time_col = :t), NoLimits.Pooled(); serialization = _SER)
    @test !NoLimits.get_notes(r).probe_failed
    @test NoLimits.get_notes(r).frozen_dispersion == (:Ω,)
    @test NoLimits.get_objective(r) ≈ NoLimits.get_objective(res) rtol = 1.0e-6
end

# ─── 14. PooledMap: priors active on free params, frozen priors constant ──────────

# True when the PooledMap fit reports that every prior-bearing parameter was frozen.
function _pooledmap_warned(dm)
    logger = Test.TestLogger()
    Base.CoreLogging.with_logger(logger) do
        fit_model(dm, NoLimits.PooledMap(); serialization = NoLimits.EnsembleSerial())
    end
    return any(r -> occursin("every prior-bearing", string(r.message)), logger.logs)
end

@testset "PooledMap with RE-only mean" begin
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.0, prior = Normal(0.0, 1.0))
            ω = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
            σ = RealNumber(0.4, scale = :log, prior = LogNormal(0.0, 0.5))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 1.0 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.PooledMap(); serialization = NoLimits.EnsembleSerial())
    notes = NoLimits.get_notes(res)
    @test !(:μ in notes.frozen_dispersion)
    @test :ω in notes.frozen_dispersion
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    # prior Normal(0,1) shrinks μ̂ slightly below the data mean
    @test 0.5 < θ̂.μ < mean(df.y)

    # A live prior survives the auto-freeze here, so no degeneracy warning.
    @test !_pooledmap_warned(dm)

    # Same model with the only prior on the auto-frozen ω: the MAP term degenerates
    # into a constant offset, which must be reported (#284).
    model_deg = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.0)
            ω = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 0.5))
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    dm_deg = DataModel(model_deg, df; primary_id = :ID, time_col = :t)
    @test _pooledmap_warned(dm_deg)
end

# #525: the prior support bounds the search, and an estimate on its edge is named.
@testset "PooledMap finds a mode on the edge of the prior support (#525)" begin
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.5; prior = Uniform(0.0, 2.0))
            ω = RealNumber(0.4; scale = :log)
            σ = RealNumber(1.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 3.0 + 0.8 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"upper edge \(2\.0\) of the support of its prior") match_mode = :any fit_model(
        dm, NoLimits.PooledMap(); serialization = NoLimits.EnsembleSerial()
    )
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    @test isapprox(θ̂.μ, 2.0; atol = 1.0e-6)
    @test isapprox(θ̂.σ, sqrt(sum(abs2, df.y .- 2.0) / nrow(df)); rtol = 1.0e-5)
    @test NoLimits.get_converged(res)
    # #564: lb/ub outside the prior support is an empty box.
    @test_throws r"PooledMap: the bounds .*`μ`.*support \[0\.0, 2\.0\]" fit_model(
        dm, NoLimits.PooledMap(; lb = (; μ = 3.0), ub = (; μ = 4.0)); serialization = NoLimits.EnsembleSerial()
    )
end

@testset "pooled warns when the zero plug-in is chosen at the start (#603)" begin
    # MvTDist with one degree of freedom has no finite mean and no median.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            m = RealNumber(0.5)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvTDist(1.0, [m, 0.0], [1.0 0.0; 0.0 1.0]); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η[1] + η[2], σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 0.9 + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"random effect η has neither a finite mean nor a finite median") match_mode = :any fit_model(
        dm, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial()
    )
    @test NoLimits.get_notes(res).plugin.η == :zero
    @test NoLimits.get_params(res; scale = :untransformed).a ≈ mean(df.y) atol = 1.0e-4
end

# ─── 15. method option validation ─────────────────────────────────────────────────

@testset "pooled option validation" begin
    @test_throws ErrorException NoLimits.Pooled(refreeze_check = :bogus)
    @test_throws ErrorException NoLimits.Pooled(n_probes = 0)
    @test_throws ErrorException NoLimits.Pooled(mc_draws = 0)
end

# ─── 16. pooled_init warm start for fit_model ─────────────────────────────────────

@testset "pooled_init warm start" begin
    model = _pooled_init_model()
    df = _pooled_df(; gen = (id, t, rng) -> 1.2 + 0.5 * t + 0.2 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    # default pre-fit method caps iterations at 50
    @test NoLimits._default_pooled_init_method().optim_kwargs.maxiters == 50

    # helper returns the pooled estimate as the new starting point
    θi = NoLimits._pooled_init_theta(
        dm, NoLimits.Laplace(), true, NamedTuple(),
        (; serialization = NoLimits.EnsembleSerial())
    )
    @test θi.μ ≈ 1.2 atol = 0.1          # pooled-estimated RE mean
    @test θi.b ≈ 0.5 atol = 0.2          # pooled-estimated slope (0.2: Julia 1.10 RNG stream)
    @test θi.ω ≈ 0.5 rtol = 1.0e-12        # dispersion frozen at its initial value

    # main-call constants are inherited by the pre-fit …
    θi2 = NoLimits._pooled_init_theta(
        dm, NoLimits.Laplace(), true, NamedTuple(),
        (;
            constants = (b = 0.25,),
            serialization = NoLimits.EnsembleSerial(),
        )
    )
    @test θi2.b == 0.25
    # … and fit_options_pooled_init overrides them
    θi3 = NoLimits._pooled_init_theta(
        dm, NoLimits.Laplace(), true,
        (; constants = (b = 0.1,)),
        (;
            constants = (b = 0.25,),
            serialization = NoLimits.EnsembleSerial(),
        )
    )
    @test θi3.b == 0.1

    # an SAEM pre-fit is accepted and estimates ω itself (not frozen)
    θs = NoLimits._pooled_init_theta(
        dm, NoLimits.Laplace(), NoLimits.SAEM(; maxiters = 30, progress = false), NamedTuple(),
        (; serialization = NoLimits.EnsembleSerial(), rng = Xoshiro(1))
    )
    @test θs.μ ≈ 1.2 atol = 0.2
    @test θs.ω != 0.5

    # ω held at its true value: see the note on the assertion below.
    _POOLED_WARM_CST = (; ω = 0.5)

    # full warm-started fit reaches the same optimum as a cold fit
    res_cold = fit_model(
        dm, NoLimits.Laplace(); constants = _POOLED_WARM_CST,
        serialization = NoLimits.EnsembleSerial()
    )
    res_warm = fit_model(
        dm, NoLimits.Laplace(); pooled_init = true, constants = _POOLED_WARM_CST,
        serialization = NoLimits.EnsembleSerial()
    )
    # ω is unidentifiable on this 12-individual fixture and collapses toward 0, leaving
    # the likelihood flat along that direction. Comparing two optimizer paths with ω free
    # compares where each happened to stop on a flat ridge, so it flaked on FP noise
    # alone; the old `!get_converged` escape hatch hid that (and get_converged is not a
    # quality signal). Holding ω at its true value removes the degeneracy and makes
    # "reaches the same optimum" well-posed on every Julia version.
    @test isapprox(
        NoLimits.get_objective(res_warm), NoLimits.get_objective(res_cold); atol = 1.0e-2
    )

    # custom Pooled instance is honored
    res_custom = fit_model(
        dm, NoLimits.Laplace();
        pooled_init = NoLimits.Pooled(optim_kwargs = (; maxiters = 5)),
        constants = _POOLED_WARM_CST, serialization = NoLimits.EnsembleSerial()
    )
    @test isapprox(
        NoLimits.get_objective(res_custom), NoLimits.get_objective(res_cold); atol = 1.0e-2
    )

    # validation
    @test_throws ErrorException fit_model(dm, NoLimits.Pooled(); pooled_init = true)
    @test_throws ErrorException fit_model(dm, NoLimits.Laplace(); pooled_init = :yes)
end

# ─── 16b. pooled_init inherits extra_objective, bounds and weights ────────────────

@testset "pooled_init inherits extra_objective, bounds and weights" begin
    model = _pooled_init_model()
    df = _pooled_df(; gen = (id, t, rng) -> 1.2 + 0.5 * t + 0.2 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ser = (; serialization = NoLimits.EnsembleSerial())
    pre(method, kw; fo = NamedTuple(), pi = true) =
        NoLimits._pooled_init_theta(dm, method, pi, fo, merge(ser, kw))

    # extra_objective pulls b to 2 (the data alone give b ≈ 0.5)
    pull = θu -> 1.0e4 * (θu.b - 2.0)^2
    @test pre(NoLimits.Laplace(), (; extra_objective = pull)).b ≈ 2.0 atol = 1.0e-2
    @test pre(NoLimits.Laplace(), (; extra_objective = pull); fo = (; extra_objective = nothing)).b ≈
        0.5 atol = 0.2
    # an interrupt is not a failed pre-fit to fall back from
    @test_throws InterruptException pre(
        NoLimits.Laplace(), (; extra_objective = θu -> throw(InterruptException()))
    )

    # bounds of the main method: a plain vector over (μ, ω, b, σ), while the pre-fit
    # frees only (μ, b, σ) and must re-key it by name
    lap_b = NoLimits.Laplace(; lb = fill(-Inf, 4), ub = [Inf, Inf, 0.2, Inf])
    @test pre(lap_b, NamedTuple()).b <= 0.2
    # a boxed pre-fit runs in Fminbox: 5 barrier rounds of 10 LBFGS iterations
    @test NoLimits._default_pooled_init_method(dm, lap_b, NamedTuple()).optim_kwargs ==
        (; maxiters = 5, local_maxiters = 10)
    @test NoLimits._default_pooled_init_method(dm, NoLimits.Laplace(), NamedTuple()).optim_kwargs ==
        (; maxiters = 50)
    lap_nt = NoLimits.Laplace(;
        lb = (; μ = -Inf, ω = -Inf, b = -Inf, σ = -Inf), ub = (; μ = Inf, ω = Inf, b = 0.2, σ = Inf)
    )
    @test pre(lap_nt, NamedTuple()).b <= 0.2
    # main-call constants shorten the vector consistently
    lap_c = NoLimits.Laplace(; lb = fill(-Inf, 3), ub = [Inf, 0.2, Inf])
    θc = pre(lap_c, (; constants = (; ω = 0.5)))
    @test θc.b <= 0.2 && θc.ω == 0.5
    # a user Pooled instance keeps its own (absent) bounds …
    @test pre(lap_b, NamedTuple(); pi = NoLimits.Pooled(optim_kwargs = (; maxiters = 50))).b ≈
        0.5 atol = 0.2
    # … and the main fit clamps that start strictly into its box
    @test_logs (:warn, r"clamped into the box") match_mode = :any fit_model(
        dm, NoLimits.Laplace(; optim_kwargs = (; maxiters = 2), lb = fill(-Inf, 4), ub = [Inf, Inf, 0.2, Inf]);
        pooled_init = NoLimits.Pooled(optim_kwargs = (; maxiters = 50)), ser...
    )

    # per-individual weights act in the pre-fit: individuals 7-12 have slope -0.5
    dfw = _pooled_df(; gen = (id, t, rng) -> 1.2 + (id <= 6 ? 0.5 : -0.5) * t + 0.1 * randn(rng))
    dfw.w = [id <= 6 ? 1.0 : 0.0 for id in dfw.ID]
    dmw = DataModel(model, dfw; primary_id = :ID, time_col = :t, weights = :w)
    dmu = DataModel(model, dfw; primary_id = :ID, time_col = :t)
    θw = NoLimits._pooled_init_theta(dmw, NoLimits.Laplace(), true, NamedTuple(), ser)
    θu = NoLimits._pooled_init_theta(dmu, NoLimits.Laplace(), true, NamedTuple(), ser)
    @test θw.b ≈ 0.5 atol = 0.1
    @test θu.b ≈ 0.0 atol = 0.1
    # a tiny common weight shrinks the objective below the optimizer tolerances (#554)
    dfs = copy(dfw)
    dfs.w .= 1.0e-12
    dms = DataModel(model, dfs; primary_id = :ID, time_col = :t, weights = :w)
    @test NoLimits.get_converged(fit_model(dms, NoLimits.Pooled(); ser...)) === false

    # a penalty on ω keeps it frozen in the pre-fit: the pooled data term carries no
    # information on ω and would drive it towards 0, a stationary point of the main fit
    @test pre(NoLimits.Laplace(), (; penalty = (; ω = 0.05))).ω ≈ 0.5 rtol = 1.0e-12
end

@testset "start clamped strictly inside the bounds" begin
    @test -1.0 < NoLimits._clamp_inside(-5.0, -1.0, 1.0) < -0.99
    @test 0.99 < NoLimits._clamp_inside(5.0, -1.0, 1.0) < 1.0
    @test NoLimits._clamp_inside(0.3, -1.0, 1.0) == 0.3
    @test 1.0e3 < NoLimits._clamp_inside(-Inf, 1.0e3, Inf) < 1.0e3 + 1.0e-4
    @test NoLimits._clamp_inside(2.0, 1.0, 1.0) == 1.0          # degenerate box

    fe = NoLimits.get_fixed(_pooled_init_model())
    θ0 = ComponentArray(μ = 1.0, ω = 0.0, b = 0.2, σ = 0.0)   # transformed scale, b on its bound
    lb, ub = fill(-10.0, 4), [10.0, 10.0, 0.2, 10.0]   # IPNewton needs a finite box
    res(opt) = NoLimits.resolve_optimizer_bounds(
        fe, [:μ, :ω, :b, :σ], θ0, opt, lb, ub, NamedTuple()
    )[4]
    # an on-bound start is moved inside for every optimizer (Fminbox sent it to ±Inf)
    @test collect(res(NoLimits.OptimizationOptimJL.LBFGS()))[3] < 0.2
    @test collect(res(NoLimits.OptimizationOptimJL.IPNewton()))[3] < 0.2

    # Optimisers.jl rules get the bounds as a projection, as in MLE (F31)
    dm = DataModel(_pooled_init_model(), _pooled_df(); primary_id = :ID, time_col = :t)
    r = fit_model(
        dm, NoLimits.Pooled(
            optimizer = OptimizationOptimisers.Adam(0.05), lb = (; b = -0.3), ub = (; b = 0.3),
            optim_kwargs = (; maxiters = 30)
        )
    )
    @test -0.3 <= NoLimits.get_params(r; scale = :untransformed).b <= 0.3
end

# ─── 17. Wald UQ on a Pooled fit ──────────────────────────────────────────────────
#
# The pooled plug-in likelihood of (μ RE-only mean, b, σ) is IDENTICAL to the plain
# fixed-effects likelihood of y ~ Normal(μd + b t, σ): Wald SEs must match an MLE fit
# of the equivalent model. Frozen ω must be excluded from the UQ parameter set.

@testset "pooled Wald UQ" begin
    model_pooled = _pooled_init_model()
    model_mle = @Model begin
        @fixedEffects begin
            μd = RealNumber(0.0)
            b = RealNumber(0.0)
            σ = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(μd + b * t, σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 1.2 + 0.5 * t + 0.2 * randn(rng))
    dm_pooled = DataModel(model_pooled, df; primary_id = :ID, time_col = :t)
    dm_mle = DataModel(model_mle, df; primary_id = :ID, time_col = :t)

    res_pooled = fit_model(
        dm_pooled, NoLimits.Pooled(); serialization = NoLimits.EnsembleSerial()
    )
    res_mle = fit_model(dm_mle, NoLimits.MLE(); serialization = NoLimits.EnsembleSerial())

    uq_pooled = compute_uq(
        res_pooled; n_draws = 30, serialization = NoLimits.EnsembleSerial()
    )
    uq_mle = compute_uq(res_mle; n_draws = 30, serialization = NoLimits.EnsembleSerial())

    @test NoLimits.get_uq_backend(uq_pooled) == :wald
    @test NoLimits.get_uq_source_method(uq_pooled) == :pooled

    # frozen ω is a stored constant → excluded from the UQ parameter set
    names = NoLimits.get_uq_parameter_names(uq_pooled; scale = :transformed)
    @test length(names) == 3
    @test !any(n -> occursin("ω", String(n)), names)

    # identical plug-in likelihood ⇒ identical Wald SEs (transformed scale)
    se_pooled = sqrt.(diag(NoLimits.get_uq_vcov(uq_pooled; scale = :transformed)))
    se_mle = sqrt.(diag(NoLimits.get_uq_vcov(uq_mle; scale = :transformed)))
    @test se_pooled ≈ se_mle rtol = 1.0e-3

    # sandwich variant also runs
    uq_sand = compute_uq(
        res_pooled; vcov = :sandwich, n_draws = 30,
        serialization = NoLimits.EnsembleSerial()
    )
    @test all(isfinite, diag(NoLimits.get_uq_vcov(uq_sand; scale = :transformed)))

    # individuals with one, two or three levels of the random effect
    df_c = transform(df, :ID => ByRow(i -> 3 * ((i - 1) ÷ 6) + (1, 2, 2, 3, 3, 3)[mod1(i, 6)]) => :SUBJ)
    v_pooled, v_mle = map(((model_pooled, NoLimits.Pooled()), (model_mle, NoLimits.MLE()))) do (m, method)
        dm = DataModel(m, sort(df_c, [:SUBJ, :t]); primary_id = :SUBJ, time_col = :t)
        res = fit_model(dm, method; serialization = NoLimits.EnsembleSerial())
        uq = compute_uq(res; vcov = :sandwich, n_draws = 30, serialization = NoLimits.EnsembleSerial())
        NoLimits.get_uq_vcov(uq; scale = :transformed)
    end
    @test v_pooled ≈ v_mle rtol = 1.0e-3
end

# ─── 18. cross-validation with Pooled ─────────────────────────────────────────────

@testset "pooled cross-validation" begin
    # covariate-dependent RE mean: held-out individuals must get THEIR OWN
    # covariate-driven plug-in, not zero and not a training individual's value
    model = _pooled_agecov_model
    df = _pooled_df(; gen = (id, t, rng) -> 0.05 * (20.0 + 2.0 * id) + 0.1 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    cv = cross_validate(dm, 3; kind = :id, rng = MersenneTwister(7))
    res_cv = fit_cv(
        cv, NoLimits.Pooled();
        store_results = true,
        serialization = NoLimits.EnsembleSerial(),
        rng = MersenneTwister(7)
    )

    scores = NoLimits.get_obs_scores(res_cv)
    @test nrow(scores) == nrow(df)              # every observation scored exactly once
    @test all(isfinite, scores.loglikelihood)
    @test isfinite(res_cv.mean_test_loglikelihood)

    # manual replay of fold 1: held-out ll must use η_j = γ̂_f * Age_j (test covariate)
    folds = NoLimits.get_fold_results(res_cv)
    f1 = folds[1]
    θ̂f = NoLimits.get_params(f1.fit_result; scale = :untransformed)
    for row in eachrow(f1.obs_scores[1:min(5, nrow(f1.obs_scores)), :])
        age = 20.0 + 2.0 * row.individual
        ll_expected = logpdf(Normal(θ̂f.γ * age, θ̂f.σ), row.obs)
        @test row.loglikelihood ≈ ll_expected atol = 1.0e-8
    end

    # mode options do not apply to Pooled
    @test_throws ErrorException fit_cv(cv, NoLimits.Pooled(); seen_re_mode = :conditional)
    @test_throws ErrorException fit_cv(cv, NoLimits.Pooled(); unseen_re_mode = :montecarlo)
end

# ─── 19. pooled_init runs per start inside Multistart ─────────────────────────────

@testset "pooled_init with Multistart" begin
    model = _pooled_init_model()
    df = _pooled_df(; gen = (id, t, rng) -> 1.2 + 0.5 * t + 0.2 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    ms = NoLimits.Multistart(
        dists = (; b = Normal(0.0, 0.5)),
        n_draws_requested = 2, n_draws_used = 2,
        progress = false, serialization = NoLimits.EnsembleSerial()
    )
    res = fit_model(
        ms, dm, NoLimits.Laplace(); pooled_init = true,
        serialization = NoLimits.EnsembleSerial()
    )
    @test length(NoLimits.get_multistart_results(res)) == 2
    @test isempty(NoLimits.get_multistart_errors(res))
    best = NoLimits.get_multistart_best(res)
    θ̂ = NoLimits.get_params(best; scale = :untransformed)
    @test θ̂.b ≈ 0.5 atol = 0.15
end

# Records the type of a value inside the likelihood (#412).
const _NL412P_SEEN = DataType[]
const _NL412P_LOCK = ReentrantLock()
_nl412p_probe(x) = (lock(() -> push!(_NL412P_SEEN, typeof(x)), _NL412P_LOCK); x)

@testset "Pooled and PooledMap with precision = Float32 (#412)" begin
    FD = NoLimits.ForwardDiff
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(0.5, prior = Normal(0.0, 2.0))
            ω = RealNumber(0.5, scale = :log, prior = LogNormal(0.0, 1.0))
            b = RealNumber(0.1, prior = Normal(0.0, 0.2))
            σ = RealNumber(0.4, scale = :log, prior = LogNormal(0.0, 1.0))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(_nl412p_probe(η + b * t), σ)
        end
    end
    df = _pooled_df(; gen = (id, t, rng) -> 1.2 + 0.5 * t + 0.2 * randn(rng))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    seen = _NL412P_SEEN
    float32_seen() = any(T -> (T <: FD.Dual ? FD.valtype(T) : T) === Float32, seen)

    # the likelihood of the optimization runs in Float32, θ and η staying Float64
    θ = NoLimits.get_params(dm; scale = :untransformed)
    η = [ComponentArray(η = 0.1 * i) for i in 1:12]
    ctw = NoLimits.build_ll_cache(dm; _twin = NoLimits._float32_data_model(dm))
    obj64(θ) = -NoLimits.loglikelihood(dm, θ, η; serialization = NoLimits.EnsembleSerial())
    obj32(θ) = -NoLimits.loglikelihood(
        dm, θ, η; cache = ctw, serialization = NoLimits.EnsembleSerial()
    )
    empty!(seen)
    g32 = FD.gradient(obj32, θ)
    @test !isempty(seen) && all(T -> T <: FD.Dual && FD.valtype(T) === Float32, seen)
    @test all(isfinite, g32)
    @test collect(g32) ≈ collect(FD.gradient(obj64, θ)) rtol = 1.0e-4

    for method in (NoLimits.Pooled(), NoLimits.PooledMap())
        empty!(seen)
        r64 = fit_model(dm, method)
        @test !float32_seen()
        empty!(seen)
        r32 = fit_model(dm, method; precision = Float32)
        @test float32_seen()
        p64 = NoLimits.get_params(r64; scale = :untransformed)
        p32 = NoLimits.get_params(r32; scale = :untransformed)
        @test eltype(p32) === Float64
        @test NoLimits.get_result(r32) isa NoLimits.PooledResult
        @test NoLimits.get_method(r32) === method
        @test NoLimits.get_converged(r32)
        @test collect(p32) ≈ collect(p64) rtol = 1.0e-5
        # whether the Float64 polish runs depends on the platform; without it this is Float32
        @test NoLimits.get_objective(r32) ≈ NoLimits.get_objective(r64) rtol = 1.0e-4
        notes = NoLimits.get_notes(r32)
        @test notes.frozen_dispersion == NoLimits.get_notes(r64).frozen_dispersion == (:ω,)
        # the Float32 phase alone agrees to Float32 resolution
        r32n = fit_model(dm, method; precision = Float32, float32_polish = false)
        @test collect(NoLimits.get_params(r32n; scale = :untransformed)) ≈ collect(p64) rtol = 1.0e-3
        @test NoLimits.get_objective(r32n) ≈ NoLimits.get_objective(r64) rtol = 1.0e-5
    end
    # numeric IDs that would be equal in Float32 stay apart
    dfb = copy(df)
    dfb.ID = 2.01904e8 .+ df.ID
    @test length(unique(Float32.(dfb.ID))) < 12
    twb = NoLimits._float32_data_model(DataModel(model, dfb; primary_id = :ID, time_col = :t))
    @test length(NoLimits.get_individuals(twb)) == 12
    @test eltype(NoLimits.get_df(twb).y) === Float32
    # At t = 1 the data only give μ + b, but the priors tell them apart: their mode has
    # μ / 2² = b / 0.2² = n (ȳ - μ - b) / σ², and holding μ is wrong.
    df1 = _pooled_df(; n_ids = 40, n_obs = 1, gen = (id, t, rng) -> 1.7 + 0.2 * randn(rng))
    df1.t .= 1.0
    r1 = fit_model(DataModel(model, df1; primary_id = :ID, time_col = :t), NoLimits.PooledMap())
    @test NoLimits.get_notes(r1).frozen_dispersion == (:ω,) && isempty(NoLimits.get_notes(r1).frozen_collinear)
    p1 = NoLimits.get_params(r1; scale = :untransformed)
    @test p1.b / 0.2^2 ≈ p1.μ / 2^2 rtol = 1.0e-3
    @test p1.μ / 2^2 ≈ 40 * (mean(df1.y) - p1.μ - p1.b) / p1.σ^2 rtol = 1.0e-3

    # the prior acts in the Float32 fit
    b32(m) = NoLimits.get_params(fit_model(dm, m; precision = Float32); scale = :untransformed).b
    @test b32(NoLimits.PooledMap()) < b32(NoLimits.Pooled())

    ms = NoLimits.Multistart(
        dists = (; b = Normal(0.0, 0.5)), n_draws_requested = 2, n_draws_used = 2,
        progress = false
    )
    rms = fit_model(ms, dm, NoLimits.Pooled(); precision = Float32)
    @test isempty(NoLimits.get_multistart_errors(rms))
    @test NoLimits.get_notes(NoLimits.get_multistart_best(rms)).float32_phase.iterations > 0

    @test_throws r"does not support adtype = AutoFiniteDiff" fit_model(
        dm, NoLimits.Pooled(; adtype = NoLimits.Optimization.AutoFiniteDiff());
        precision = Float32
    )
    @test_throws r"does not support pooled_init" fit_model(
        dm, NoLimits.Pooled(); precision = Float32, pooled_init = true
    )
    @test_throws r"MiniBatch supports|got the method MiniBatch" fit_model(
        dm, NoLimits.MiniBatch(NoLimits.Pooled(); schedule = 4); precision = Float32
    )
end

@testset "Pooled redundancy test does not depend on units or order" begin
    # orthogonal columns stay independent when the outcome is in small units
    a, b = [1.0; 0.0;;], [0.0; 1.0;;]
    @test !NoLimits._pooled_block_redundant(a, b)
    @test !NoLimits._pooled_block_redundant(1.0e-9 .* a, 1.0e-9 .* b)
    # Columns b, s and q of an outcome s * b in units U and one with a covariate X, b + q * X or
    # s * z + q * X: s cannot compensate b, because the second outcome gives b or s
    slots = [fill((:fl, 1), 6); fill((:od, 1), 6)]
    function redundant(U, X, b, s)
        J = [fill(U, 6, 2) zeros(6); b s X * (1:6)]
        return NoLimits._pooled_redundant([(; J, NoLimits._pooled_unit_free(J, [fill(U, 6); b .+ s], slots)...)], 1:1, 2:3)
    end
    for U in (1.0e-7, 1.0, 1.0e7), X in (1.0, 1.0e7)
        @test !redundant(U, X, ones(6), zeros(6))
        @test !redundant(U, X, zeros(6), [2, 1, 3, 1, 2, 1])
    end
    @test redundant(1.0, 1.0, zeros(6), 1:6) && redundant(1.0e7, 1.0, zeros(6), 1:6)
    # Parameters 2 and 3 compensate the first in the data, unless a prior, penalty or bound ties
    # both or the first, or extra_objective tells them apart. The fourth has nothing to do with it.
    J = [1.0 1.0 1.0 0.0; 0.0 0.0 0.0 1.0]
    red(tied = zeros(Bool, 4); g = zeros(4), is_spread = false) =
        NoLimits._pooled_structurally_redundant([(; J, K = J, c = ones(4), g)], 1:1, 2:4, tied, is_spread)
    @test red() && red([false, true, false, true]) && red(; g = [1.0, 1.0, 1.0, 1.0e9])
    @test !red([false, true, true, false]) && !red([true, false, false, false]) && !red(; g = [1.0, 0.0, 0.0, 1.0e9])
    @test red([true, true, true, false]; g = [1.0, 0.0, 0.0, 0.0], is_spread = true)
    both_signs(d) = NoLimits._pooled_both_signs(d, vcat(mean(d)))
    N = MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])
    @test all(both_signs(Normal())) && all(both_signs(N))
    @test !any(both_signs(Exponential())) && !any(both_signs(MvLogNormal(N))) && !any(both_signs(Dirichlet(ones(3))))
    @test both_signs(product_distribution([LogNormal(), Normal(), Uniform(-0.1, 1.0)])) == [false, true, true]
    @test isempty(NoLimits._pooled_both_signs(Normal(), Float64[]))   # an effect of unknown spread has no entries
    fe = @fixedEffects begin
        a = RealNumber(0.5, prior = Normal())
        b = RealNumber(0.5, lower = 0.0, upper = 1.0)
        v = RealVector([0.5, 0.5], prior = product_distribution([Uniform(0.0, 1.0), Beta(2.0, 2.0)]))
        p = ProbabilityVector([0.2, 0.3, 0.5], prior = Dirichlet(ones(3)))
    end
    pulled(penalty, with_prior) = NoLimits._pooled_pulled(
        fe, NoLimits._pooled_param_ranges(get_θ0_transformed(fe), NoLimits.get_names(fe)), penalty, with_prior
    )
    @test pulled((;), true) == [true, false, false, true, true, true]
    @test pulled((; b = 1.0, v = [1.0, 0.0]), false) == [false, true, true, false, false, false]
    # ω is held, not the typical value, whatever their order and scales; with V held at 50 the
    # plug-in could not go below 50. `z` with its own factor `sc` does not tell V, but `y` does,
    # although it is 1e7 times smaller and X is 1e6 times larger. The mean of k is 0 but for rounding.
    model = @Model begin
        @fixedEffects begin
            ω = RealNumber(0.3, scale = :log)
            V = RealNumber(50.0)
            q = RealNumber(0.0)
            ωk = RealNumber(0.5, scale = :log)
            σ = RealNumber(5.0, scale = :log)
            sc = RealNumber(1.0e7, scale = :log)
            σz = RealNumber(1.0e8, scale = :log)
        end
        @covariates begin
            t = Covariate()
            X = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(LogNormal(log(V), ω); column = :ID)
            k = RandomEffect(Gumbel(-0.5772156649 * ωk, ωk); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + k + q * X, σ)
            z ~ Normal(sc * η, σz)
        end
    end
    df = DataFrame(ID = repeat(1:12; inner = 4), t = repeat(1.0:4.0, 12), X = 1.0e6 .* (0.5 .+ rand(Xoshiro(3), 48)))
    df.y = 45.0 .+ 3.0e-6 .* df.X .+ 2.0 .* randn(Xoshiro(1), 48)
    df.z = 1.35e9 .+ 1.0e8 .* randn(Xoshiro(2), 48)
    res = fit_model(DataModel(model, df; primary_id = :ID, time_col = :t), NoLimits.Pooled(); serialization = _SER)
    θ = NoLimits.get_params(res; scale = :untransformed)
    ȳ = first([ones(48) df.X] \ df.y)
    @test NoLimits.get_notes(res).frozen_collinear == (:ω,) && NoLimits.get_notes(res).frozen_dispersion == (:ωk,)
    @test θ.V * exp(θ.ω^2 / 2) ≈ ȳ rtol = 1.0e-3
    @test θ.sc ≈ mean(df.z) / ȳ rtol = 1.0e-3
end

@testset "Pooled hidden Markov outcome with missing rows" begin
    # the transitions of missing rows (z = -1) tell m from s
    model = @Model begin
        @helpers begin
            switch(x) = [1 - 1 / (1 + exp(-x)) 1 / (1 + exp(-x)); 1 / (1 + exp(-x)) 1 - 1 / (1 + exp(-x))]
        end
        @fixedEffects begin
            s = RealNumber(-1.0)
            m = RealNumber(-0.1)
            ω = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(m, ω); column = :ID)
        end
        @formulas begin
            P = switch(s + z * η)
            y ~ DiscreteTimeDiscreteStatesHMM(P, (Categorical([0.95, 0.05]), Categorical([0.05, 0.95])), Categorical([0.5, 0.5]))
        end
    end
    rng = Xoshiro(1)
    df = DataFrame(ID = repeat(1:60; inner = 7), t = repeat(1.0:7.0, 60), z = repeat([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], 60))
    state = 1
    df.y = map(df.z) do z
        rand(rng) < 1 / (1 + exp(2 * z)) && (state = 3 - state)
        z < 0 ? missing : rand(rng) < 0.95 ? state : 3 - state
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NoLimits.Pooled(); serialization = _SER)
    @test isempty(NoLimits.get_notes(res).frozen_collinear)
    free = fit_model(dm, NoLimits.Pooled(; force_free = [:m]); serialization = _SER)
    @test NoLimits.get_objective(res) ≈ NoLimits.get_objective(free) rtol = 1.0e-6
end
