using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using ComponentArrays
using LinearAlgebra
using Random

# ── unit tests ────────────────────────────────────────────────────────────────

@testset "_em_var_lb: the default floor follows small start values" begin
    θ0 = ComponentArray(σ = 1.0e-6, ω = [0.5, 0.0], a = 1.0e-9)
    @test NoLimits._em_var_lb(θ0, (:σ, :ω)) ≈ 1.0e-8
    @test NoLimits._em_var_lb(θ0, (:ω,)) == 1.0e-5
    @test NoLimits._em_var_lb(θ0, ()) == 1.0e-5
end

@testset "_saem_build_var_lb_target_set: Normal RE auto-detect" begin
    re_cov_params = (; η = :σ_η)
    re_family_map = (; η = :normal)
    resid_var_param = :σ
    θ0_u = ComponentArray(σ_η = 1.0, σ = 0.5, a = 0.0)

    targets = NoLimits._saem_build_var_lb_target_set(
        re_cov_params, re_family_map, resid_var_param, θ0_u
    )
    @test :σ_η in targets
    @test :σ in targets
    @test :a ∉ targets
end

@testset "_saem_build_var_lb_target_set: LogNormal RE auto-detect" begin
    re_cov_params = (; η = :ω)
    re_family_map = (; η = :lognormal)
    resid_var_param = nothing
    θ0_u = ComponentArray(ω = 0.3, a = 1.0)

    targets = NoLimits._saem_build_var_lb_target_set(
        re_cov_params, re_family_map, resid_var_param, θ0_u
    )
    @test :ω in targets
    @test :a ∉ targets
end

@testset "_saem_build_var_lb_target_set: MvNormal RE auto-detect" begin
    # MvNormal cov param is a matrix — should be skipped
    re_cov_params = (; η = :Ω)
    re_family_map = (; η = :mvnormal)
    resid_var_param = nothing
    θ0_u = ComponentArray(Ω = [1.0 0.0; 0.0 1.0])

    targets = NoLimits._saem_build_var_lb_target_set(
        re_cov_params, re_family_map, resid_var_param, θ0_u
    )
    @test isempty(targets)  # matrix params skipped
end

@testset "_saem_build_var_lb_target_set: MvNormal with scalar SD" begin
    # When the MvNormal cov param is a scalar (diagonal case), it should be included
    re_cov_params = (; η = :σ_η)
    re_family_map = (; η = :mvnormal)
    resid_var_param = nothing
    θ0_u = ComponentArray(σ_η = 1.0)

    targets = NoLimits._saem_build_var_lb_target_set(
        re_cov_params, re_family_map, resid_var_param, θ0_u
    )
    @test :σ_η in targets
end

@testset "_saem_build_var_lb_target_set: unsupported family excluded" begin
    re_cov_params = (; η = :α)
    re_family_map = (; η = :beta)
    resid_var_param = nothing
    θ0_u = ComponentArray(α = 2.0)

    targets = NoLimits._saem_build_var_lb_target_set(
        re_cov_params, re_family_map, resid_var_param, θ0_u
    )
    @test isempty(targets)
end

@testset "_saem_build_var_lb_target_set: NamedTuple resid_var_param" begin
    re_cov_params = NamedTuple()
    re_family_map = NamedTuple()
    resid_var_param = (; obs1 = :σ1, obs2 = :σ2)
    θ0_u = ComponentArray(σ1 = 0.5, σ2 = 0.3)

    targets = NoLimits._saem_build_var_lb_target_set(
        re_cov_params, re_family_map, resid_var_param, θ0_u
    )
    @test :σ1 in targets
    @test :σ2 in targets
end

@testset "_saem_apply_var_lb: scalar clamping" begin
    θu = ComponentArray(σ = 1.0e-8, a = 0.5)
    θu_lb = NoLimits._saem_apply_var_lb(θu, (:σ,), 1.0e-5)
    @test θu_lb.σ ≈ 1.0e-5
    @test θu_lb.a ≈ 0.5  # untouched
    @test θu_lb !== θu   # new object returned

    # No clamping needed
    θu2 = ComponentArray(σ = 0.5)
    θu2_lb = NoLimits._saem_apply_var_lb(θu2, (:σ,), 1.0e-5)
    @test θu2_lb === θu2  # same object — no copy
end

@testset "_saem_apply_var_lb: vector clamping" begin
    θu = ComponentArray(ω = [1.0e-9, 0.3, 1.0e-10])
    θu_lb = NoLimits._saem_apply_var_lb(θu, (:ω,), 1.0e-5)
    @test θu_lb.ω[1] ≈ 1.0e-5
    @test θu_lb.ω[2] ≈ 0.3
    @test θu_lb.ω[3] ≈ 1.0e-5
end

@testset "_saem_apply_var_lb: empty targets no-op" begin
    θu = ComponentArray(σ = 1.0e-9)
    θu_lb = NoLimits._saem_apply_var_lb(θu, (), 1.0e-5)
    @test θu_lb === θu
end

@testset "SAEMOptions: auto_var_lb defaults" begin
    opts = NoLimits.SAEM(; louis_draws = 50)
    @test opts.saem.auto_var_lb == true
    @test opts.saem.var_lb_value == 1.0e-5
end

@testset "SAEMOptions: auto_var_lb explicit override" begin
    opts = NoLimits.SAEM(louis_draws = 50, auto_var_lb = false, var_lb_value = 1.0e-6)
    @test opts.saem.auto_var_lb == false
    @test opts.saem.var_lb_value == 1.0e-6
end

# ── integration tests ─────────────────────────────────────────────────────────

# Helper: minimal Normal-RE DataModel on the shared fx_re_model (RE sd is ω)
function _make_normal_re_dm()
    df = DataFrame(
        ID = repeat(1:5, inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 5),
        y = 0.5 .+ 0.1 .* randn(20)
    )
    return DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
end

@testset "var lb integration: Normal RE — lb prevents collapse" begin
    dm = _make_normal_re_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            auto_var_lb = true,
            var_lb_value = 1.0e-5
        )
    )
    θ = NoLimits.get_params(res; scale = :untransformed)
    # ω and σ must stay ≥ 1e-5 after clamping
    @test Float64(θ.ω) >= 1.0e-5
    @test Float64(θ.σ) >= 1.0e-5
end

@testset "var lb integration: auto_var_lb=false — no floor enforced" begin
    # Just checks the run completes without error; no assertion on parameter magnitude
    dm = _make_normal_re_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            auto_var_lb = false
        )
    )
    @test NoLimits.get_objective(res) !== nothing
end

@testset "var lb integration: LogNormal RE — lb active on ω" begin
    m = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            ω = RealNumber(0.4; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(LogNormal(0.0, ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:4, inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 4),
        y = 0.8 .+ 0.1 .* randn(16)
    )
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            auto_var_lb = true,
            var_lb_value = 1.0e-5
        )
    )
    θ = NoLimits.get_params(res; scale = :untransformed)
    @test Float64(θ.ω) >= 1.0e-5
    @test Float64(θ.σ) >= 1.0e-5
end

@testset "var lb integration: min rule — anneal_min_sd < var_lb_value" begin
    # When anneal_min_sd < var_lb_value, effective_var_lb = anneal_min_sd.
    # anneal_to_fixed requires a literal SD in the RE distribution → fx_tiny_re_model.
    dm = fx_tiny_re_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            anneal_to_fixed = (:η,),
            anneal_min_sd = 1.0e-6,
            auto_var_lb = true,
            var_lb_value = 1.0e-5
        )
    )
    @test NoLimits.get_objective(res) !== nothing
end

@testset "var lb prevents collapse without explicit lower= bound (regression)" begin
    # Identical observations → true inter-individual RE variance ≈ 0. Without the fix,
    # the closed-form M-step writes σ = 0 into iter_constants → log(0) = -Inf in
    # θ_const_t → Q = Inf and the algorithm is stuck. With the fix, auto_var_lb clamps
    # iter_constants before θ_const_t is built, so σ stays ≥ var_lb_value.
    m = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            ω = RealNumber(0.4; scale = :log)    # deliberately NO lower= bound
            σ = RealNumber(0.3; scale = :log)    # deliberately NO lower= bound
        end
        @randomEffects begin
            η = RandomEffect(LogNormal(a, ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:8, inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 8),
        y = fill(0.5, 32)   # identical observations → RE variance collapses to 0 immediately
    )
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)
    # the fit also reports that the data do not support η
    res = @test_logs (:warn, r"do not support the random effect η") match_mode = :any fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 3, n_adapt = 2, progress = false),
            maxiters = 20,
            t0 = 5,
            auto_var_lb = true,
            var_lb_value = 1.0e-5
        ); rng = Random.Xoshiro(0)
    )
    θ = NoLimits.get_params(res; scale = :untransformed)
    # exp(log(1e-5)) < 1e-5 by 2 ulps: allow the log-scale transform round-trip.
    @test Float64(θ.ω) >= 1.0e-5 * (1 - 1.0e-12)
    @test Float64(θ.σ) >= 1.0e-5 * (1 - 1.0e-12)
    @test isfinite(NoLimits.get_objective(res))

    # One individual per iteration: the check uses all of them, not those of the last iteration.
    saem = NoLimits.SAEM(; maxiters = 60, t0 = 40, progress = false, louis = false)
    @test_logs (:warn, r"do not support the random effect η") match_mode = :any fit_model(
        dm, MiniBatch(saem; schedule = 1, em_variant = :scaled); rng = Random.Xoshiro(0)
    )
    # With a held at 1.0 every mode is far from the population mean: a large shrinkage, no warning.
    far = fit_model(dm, saem; constants = (; a = 1.0), rng = Random.Xoshiro(0))
    @test NoLimits.compute_shrinkage(far).η.shrinkage > 0.9
    @test_logs NoLimits._saem_warn_unsupported_re(far, dm, ())
end

# MvNormal-diagonal RE model shared by the two anneal_to_fixed testsets below.
const _VARLB_MVDIAG_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(0.2)
        σ = RealNumber(0.3; scale = :log)
        omega = RealDiagonalMatrix([0.5, 0.5]; scale = :log)
    end
    @randomEffects begin
        η = RandomEffect(MvNormal([0.0, 0.0], Diagonal(omega)); column = :ID)
    end
    @covariates begin
        t = Covariate()
    end
    @formulas begin
        y ~ Normal(a + η[1] + η[2], σ)
    end
end

@testset "anneal_to_fixed: MvNormal RE — sd0 from initial distribution" begin
    df = DataFrame(
        ID = repeat(1:5, inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 5),
        y = 0.5 .+ 0.1 .* randn(20)
    )
    dm = DataModel(_VARLB_MVDIAG_MODEL, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            anneal_to_fixed = (:η,),
            anneal_min_sd = 1.0e-5
        )
    )
end

@testset "anneal_to_fixed: MvNormal RE — all schedules accepted" begin
    df = DataFrame(
        ID = repeat(1:4, inner = 3),
        t = repeat([0.0, 1.0, 2.0], 4),
        y = 0.5 .+ 0.1 .* randn(12)
    )
    dm = DataModel(_VARLB_MVDIAG_MODEL, df; primary_id = :ID, time_col = :t)
    for sched in (:exponential, :linear, :gamma)
        res = fit_model(
            dm,
            NoLimits.SAEM(;
                louis_draws = 50,
                sampler = MH(),
                turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
                maxiters = 2,
                anneal_to_fixed = (:η,),
                anneal_schedule = sched,
                anneal_min_sd = 1.0e-5
            )
        )
    end
end

# ── anneal_to_fixed EBE tests (merged from saem_anneal_ebe_tests.jl) ──────────
# anneal_to_fixed REs must be pinned to their distribution mean in the final EBE
# step, rather than being freely estimated per individual.

# One two-RE model shared by all three EBE testsets; the partial/one-RE cases
# simply leave b un-annealed.
const _VARLB_EBE_MODEL = @Model begin
    @fixedEffects begin
        mu_a = RealNumber(1.0)
        mu_b = RealNumber(0.5)
        sigma = RealNumber(0.3; scale = :log)
    end
    @randomEffects begin
        a = RandomEffect(Normal(mu_a, 1.0); column = :ID)
        b = RandomEffect(Normal(mu_b, 1.0); column = :ID)
    end
    @covariates begin
        t = Covariate()
    end
    @formulas begin
        y ~ Normal(a + b * t, sigma)
    end
end

@testset "anneal_to_fixed EBE: scalar Normal — values equal distribution mean" begin
    df = DataFrame(
        ID = repeat(1:8, inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 8),
        y = 1.0 .+ 0.5 .* repeat([0.0, 1.0, 2.0, 3.0], 8) .+
            0.1 .* randn(MersenneTwister(1), 32)
    )
    dm = DataModel(_VARLB_EBE_MODEL, df; primary_id = :ID, time_col = :t)

    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 3, n_adapt = 2, progress = false),
            maxiters = 10,
            anneal_to_fixed = (:a, :b)
        )
    )

    re = NoLimits.get_random_effects(res)
    θu = NoLimits.get_params(res; scale = :untransformed)

    # All individuals should have the same value for annealed REs
    @test length(unique(re.a.a_1)) == 1
    @test length(unique(re.b.b_1)) == 1
    # by design, so no warning that the data do not support them
    @test_logs NoLimits._saem_warn_unsupported_re(res, dm, (:a, :b))

    # That value should equal the distribution mean = mu_a / mu_b at estimated θu
    @test re.a.a_1[1] ≈ θu.mu_a atol = 1.0e-8
    @test re.b.b_1[1] ≈ θu.mu_b atol = 1.0e-8
end

@testset "anneal_to_fixed EBE: non-annealed RE still varies freely" begin
    df = DataFrame(
        ID = repeat(1:6, inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 6),
        y = 1.0 .+ 0.3 .* repeat([0.0, 1.0, 2.0, 3.0], 6) .+
            0.1 .* randn(MersenneTwister(42), 24)
    )
    dm = DataModel(_VARLB_EBE_MODEL, df; primary_id = :ID, time_col = :t)

    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 3, n_adapt = 2, progress = false),
            maxiters = 10,
            anneal_to_fixed = (:a,)
        )
    )

    re = NoLimits.get_random_effects(res)
    θu = NoLimits.get_params(res; scale = :untransformed)

    # Annealed RE: all identical and equal to distribution mean
    @test length(unique(re.a.a_1)) == 1
    @test re.a.a_1[1] ≈ θu.mu_a atol = 1.0e-8

    # Non-annealed RE: column present for all individuals
    @test :b_1 in propertynames(re.b)
    @test nrow(re.b) == 6
end

@testset "anneal_to_fixed EBE: MvNormal RE — value equals distribution mean" begin
    m = @Model begin
        @fixedEffects begin
            mu = RealNumber(0.5)
            sigma = RealNumber(0.3; scale = :log)
            omega = RealDiagonalMatrix([0.5, 0.5]; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(MvNormal([mu, mu], Diagonal(omega)); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(η[1] + η[2] * t, sigma)
        end
    end

    df = DataFrame(
        ID = repeat(1:5, inner = 4),
        t = repeat([0.0, 1.0, 2.0, 3.0], 5),
        y = 0.5 .+ 0.5 .* repeat([0.0, 1.0, 2.0, 3.0], 5) .+
            0.1 .* randn(MersenneTwister(7), 20)
    )
    dm = DataModel(m, df; primary_id = :ID, time_col = :t)

    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 3, n_adapt = 2, progress = false),
            maxiters = 10,
            anneal_to_fixed = (:η,)
        )
    )

    re = NoLimits.get_random_effects(res)
    θu = NoLimits.get_params(res; scale = :untransformed)

    # All individuals should have the same η values
    @test length(unique(re.η.η_1)) == 1
    @test length(unique(re.η.η_2)) == 1

    # Values equal the MvNormal mean [mu, mu]
    @test re.η.η_1[1] ≈ θu.mu atol = 1.0e-8
    @test re.η.η_2[1] ≈ θu.mu atol = 1.0e-8
end

@testset "anneal_to_fixed EBE: notes stores anneal_to_fixed for serialization" begin
    df = DataFrame(
        ID = repeat(1:4, inner = 3),
        t = repeat([0.0, 1.0, 2.0], 4),
        y = 0.3 .+ 0.1 .* randn(MersenneTwister(5), 12)
    )
    dm = DataModel(_VARLB_EBE_MODEL, df; primary_id = :ID, time_col = :t)

    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 5,
            anneal_to_fixed = (:a,)
        )
    )

    notes = NoLimits.get_notes(res)
    @test hasproperty(notes, :anneal_to_fixed)
    @test :a in notes.anneal_to_fixed
end

# ══ SAEM multi-chain tests (merged from saem_multichain_tests.jl) ═════════════
# ── multi-chain unit tests ──────────────────────────────────────────────────

@testset "Multi-chain: _saem_effective_chains" begin
    # n_chains with no auto
    @test NoLimits._saem_effective_chains(1, false, 50, 10) == 1
    @test NoLimits._saem_effective_chains(3, false, 50, 10) == 3
    @test NoLimits._saem_effective_chains(1, false, 50, 100) == 1

    # auto mode: n_batches < target → ceil(target/n_batches)
    @test NoLimits._saem_effective_chains(1, true, 50, 5) == 10  # ceil(50/5)
    @test NoLimits._saem_effective_chains(1, true, 50, 10) == 5   # ceil(50/10)
    @test NoLimits._saem_effective_chains(1, true, 50, 25) == 2   # ceil(50/25)
    @test NoLimits._saem_effective_chains(1, true, 50, 50) == 1   # n_batches == target → no auto
    @test NoLimits._saem_effective_chains(1, true, 50, 60) == 1   # n_batches > target → no auto

    # auto always takes max with n_chains
    @test NoLimits._saem_effective_chains(8, true, 50, 10) == 8   # max(8, ceil(50/10)=5) = 8
    @test NoLimits._saem_effective_chains(2, true, 50, 10) == 5   # max(2, 5) = 5

    # edge: n_batches = 0 → no crash
    @test NoLimits._saem_effective_chains(1, true, 50, 0) == 50   # ceil(50/1)
end

@testset "Multi-chain: _saem_update_b_current! aliases chain 1" begin
    b_chains = [[Float64[1.0, 2.0]], [Float64[3.0, 4.0]]]
    b_current = [zeros(2), zeros(2)]

    NoLimits._saem_update_b_current!(b_current, b_chains, [1, 2])

    @test b_current[1] === b_chains[1][1]
    @test b_current[2] === b_chains[2][1]
end

@testset "Multi-chain: _saem_update_b_current! never averages chains" begin
    # Averaging the chains' η deflates second moments and collapses RE variances
    # geometrically to zero; b_current must be an actual draw (chain 1), regardless
    # of the chain count.
    b_chains = [
        [Float64[1.0], Float64[3.0], Float64[5.0]],   # batch 1: chains 1,2,3
        [Float64[2.0], Float64[4.0], Float64[6.0]],   # batch 2: chains 1,2,3
    ]
    b_current = [zeros(1), zeros(1)]

    NoLimits._saem_update_b_current!(b_current, b_chains, [1, 2])

    @test b_current[1] === b_chains[1][1]
    @test b_current[2] === b_chains[2][1]
end

@testset "Multi-chain: _saem_update_b_current! only updates listed batches" begin
    b_chains = [[Float64[10.0]], [Float64[20.0]]]
    b_current = [Float64[99.0], Float64[99.0]]

    # Only update batch 1
    NoLimits._saem_update_b_current!(b_current, b_chains, [1])

    @test b_current[1] === b_chains[1][1]
    @test b_current[2][1] == 99.0   # unchanged
end

@testset "Multi-chain: _saem_store_push! stores each chain as its own entry" begin
    capacity = 4
    n_batches = 1
    store = NoLimits._SAEMSampleStore(
        zeros(Float64, capacity),
        [[zeros(Float64, 1) for _ in 1:n_batches] for _ in 1:capacity],
        1, 1, 0, capacity, 1.0e-10, 0
    )
    b_chains = [[Float64[1.0], Float64[5.0]]]   # batch 1: chains 1,2

    NoLimits._saem_store_push!(store, b_chains, 0.5, 2)

    @test store.len == 2
    @test store.weights[1] ≈ 0.25   # γ / n_chains
    @test store.weights[2] ≈ 0.25
    @test store.snaps[1][1] == [1.0]
    @test store.snaps[2][1] == [5.0]

    # Second push: old entries scale by (1 - γ), new pair gets γ/2 each
    b_chains2 = [[Float64[2.0], Float64[6.0]]]
    NoLimits._saem_store_push!(store, b_chains2, 0.5, 2)
    @test store.len == 4
    @test store.weights[1] ≈ 0.125
    @test store.weights[2] ≈ 0.125
    @test store.weights[3] ≈ 0.25
    @test store.weights[4] ≈ 0.25
end

@testset "Multi-chain: SAEMOptions n_chains defaults" begin
    opts = NoLimits.SAEM(; louis_draws = 50).saem
    @test opts.n_chains == 1
    @test opts.auto_small_n_chains === nothing
    @test opts.small_n_chain_target == 50
end

@testset "Multi-chain: SAEMOptions explicit values" begin
    opts = NoLimits.SAEM(;
        louis_draws = 50,
        n_chains = 4, auto_small_n_chains = true, small_n_chain_target = 20
    ).saem
    @test opts.n_chains == 4
    @test opts.auto_small_n_chains == true
    @test opts.small_n_chain_target == 20
end

# ── multi-chain integration tests ───────────────────────────────────────────

# 3-id df on the shared literal-SD fixture model.
function _mc_dm()
    df = DataFrame(
        ID = [:A, :A, :B, :B, :C, :C], t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1, 0.15, 0.05]
    )
    return DataModel(fx_tiny_re_model(), df; primary_id = :ID, time_col = :t)
end

@testset "Multi-chain: n_chains=1 regression (matches single-chain behavior)" begin
    dm = _mc_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            n_chains = 1, auto_small_n_chains = false
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence

    @test all(n == 1 for n in conv.n_chains_used)
end

@testset "Multi-chain: n_chains=2 runs and diagnostics reflect chain count" begin
    dm = _mc_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 2, progress = false, q_store_max = 2, builtin_stats = :none,
            n_chains = 2, auto_small_n_chains = false
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence

    @test all(n == 2 for n in conv.n_chains_used)
end

@testset "Multi-chain: auto_small_n_chains inflates chain count" begin
    # 3 individuals → 3 batches < target=50 → effective_n_chains = ceil(50/3) = 17
    dm = _mc_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 1, progress = false, q_store_max = 2, builtin_stats = :none,
            auto_small_n_chains = true, small_n_chain_target = 50
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    # 3 batches, target=50 → ceil(50/3) = 17
    @test all(n == 17 for n in conv.n_chains_used)
    # Default `nothing`: on, except for a numerically integrated ODE (#684).
    @test NoLimits._saem_resolve_auto_chains(nothing, dm)
    @test NoLimits._saem_resolve_auto_chains(nothing, fx_ode_dm())
    dm_num = DataModel(set_solver_config(fx_ode_model(); closed_form = :off), fx_ode_df(); primary_id = :ID, time_col = :t)
    @test !NoLimits._saem_resolve_auto_chains(nothing, dm_num)
    @test NoLimits._saem_resolve_auto_chains(true, dm_num)
end

@testset "Multi-chain: auto_small_n_chains no inflation when n_batches >= target" begin
    # Large dataset where batches ≥ small_n_chain_target:
    # 60 individuals → 60 batches ≥ target=50 → no inflation
    n = 60
    df = DataFrame(
        ID = repeat(1:n, inner = 2),
        t = repeat([0.0, 1.0], n),
        y = randn(2n)
    )
    dm = DataModel(fx_tiny_re_model(), df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2, t0 = 1, progress = false, q_store_max = 2, builtin_stats = :none,
            n_chains = 1, auto_small_n_chains = true, small_n_chain_target = 50
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    @test all(n == 1 for n in conv.n_chains_used)
end

# Deterministic random-intercept dataset with real between-subject spread.
# 12 subjects → 12 batches < target=50 → auto chains = ceil(50/12) = 5.
function _mc_variance_dm()
    n_id = 12
    etas = [(-1.1, 1.1)[mod1(i, 2)] * (0.4 + 0.6 * i / n_id) for i in 1:n_id]
    eps = (-0.3, 0.0, 0.3)
    df = DataFrame(
        ID = repeat(1:n_id, inner = 3),
        t = repeat([0.0, 1.0, 2.0], n_id),
        y = [etas[i] + eps[j] for i in 1:n_id for j in 1:3]
    )
    return DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
end

@testset "Multi-chain: RE variance does not collapse with auto-inflated chains" begin
    # Regression: the chains' η used to be AVERAGED into b_current before the
    # variance sufficient statistics were formed. That deflates the second moment
    # by the within-posterior variance each iteration, so ω decayed geometrically
    # to the 1e-5 floor whenever effective_n_chains > 1 — independent of the data.
    dm = _mc_variance_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            maxiters = 40, t0 = 20, progress = false,
            auto_small_n_chains = true, small_n_chain_target = 50
        )
    )
    conv = NoLimits.get_diagnostics(res).convergence
    @test all(n == 5 for n in conv.n_chains_used)   # ceil(50/12)

    ω̂ = get_params(res; scale = :untransformed).ω
    # Between-subject sd of the data is ≈ 0.85; a collapse would give ω̂ ≈ 1e-5.
    @test ω̂ > 0.3
end

@testset "Multi-chain: closed-form M-step respects user constants" begin
    # Regression: builtin closed-form updates were merged over the user-supplied
    # `constants`, silently overwriting them.
    dm = _mc_variance_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(; louis_draws = 50, maxiters = 10, t0 = 5, progress = false);
        constants = (; ω = 0.55)
    )
    @test get_params(res; scale = :untransformed).ω ≈ 0.55
end

@testset "var lb integration: numeric M-step — clamp survives to the result" begin
    # Regression for #283: the post-M-step var-lb clamp used to be dropped because
    # θt_free / θ_prev_new were never resynced from the clamped θu_new.
    # builtin_stats = :none forces the numeric M-step, sa_anneal_alpha = 0 keeps the
    # (already correct) anneal clamp from masking it, and the effective floor is
    # min(anneal_min_sd, var_lb_value), so both are raised above the fixture's
    # σ = 0.3. Without the resync σ comes back at its unclamped 0.3.
    Random.seed!(1234)
    dm = _make_normal_re_dm()
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            maxiters = 2,
            sa_burnin_iters = 0,  # burn-in iterations (γ = 0) skip the M-step and its clamp
            builtin_stats = :none,
            sa_anneal_alpha = 0.0,
            auto_var_lb = true,
            anneal_min_sd = 0.5,
            var_lb_value = 0.5
        )
    )
    θ = NoLimits.get_params(res; scale = :untransformed)
    @test Float64(θ.σ) >= 0.5
    @test Float64(θ.ω) >= 0.5
end
