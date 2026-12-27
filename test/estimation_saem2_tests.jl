using Test
using NoLimits
using DataFrames
using Distributions
using Turing
using Random
using SciMLBase
using Optimization
using OptimizationOptimisers
using OptimizationBBO
using LinearAlgebra
using ComponentArrays

const SAEM_FAST = (maxiters = 2, t0 = 1, kappa = 0.6, mcmc_steps = 1, q_store_max = 2)

# ── shared DataModels (built once, reused across most testsets) ───────────────
# Small: 2 individuals — used by most basic SAEM testsets
const _SAEM_DF_S = DataFrame(
    ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0], y = [0.1, 0.2, 0.0, -0.1]
)
const _SAEM_DM_S = DataModel(
    @Model(
        begin
            @covariates begin
                t = Covariate()
            end
            @fixedEffects begin
                a = RealNumber(0.2)
                σ = RealNumber(0.5, scale = :log)
            end
            @randomEffects begin
                η = RandomEffect(Normal(0.0, 1.0); column = :ID)
            end
            @formulas begin
                y ~ Normal(a + η, σ)
            end
        end
    ),
    _SAEM_DF_S; primary_id = :ID, time_col = :t
)

# Second half of the SAEM tests (split from estimation_saem_tests.jl for CI
# shard balance; the halves run in different shards and are self-contained).
# The small shared DataModels above and the HMM/LTS fixtures below are the ones
# this half's testsets use.
# Two Normal outcomes with separate residual σs — shared by the separate-σ
# builtin_stats testsets (plain, missing-data regression, glm+builtin_stats).
const _SAEM_SEP_MODEL = @Model begin
    @covariates begin
        t = Covariate()
    end
    @fixedEffects begin
        a = RealNumber(0.1)
        b = RealNumber(0.2)
        σ1 = RealNumber(0.4, scale = :log)
        σ2 = RealNumber(0.3, scale = :log)
        τ = RealNumber(0.3, scale = :log)
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, τ); column = :ID)
    end
    @formulas begin
        y1 ~ Normal(a + η, σ1)
        y2 ~ Normal(b + η, σ2)
    end
end
const _SAEM_SEP_DM = DataModel(
    _SAEM_SEP_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = [0.1, 0.2, 0.0, -0.1],
        y2 = [0.2, 0.25, 0.05, -0.05]
    );
    primary_id = :ID, time_col = :t
)
const _SAEM_SEP_DM_MISSING = DataModel(
    _SAEM_SEP_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = Union{Missing, Float64}[0.1, missing, 0.0, -0.1],
        y2 = Union{Missing, Float64}[missing, 0.25, 0.05, missing]
    );
    primary_id = :ID, time_col = :t
)

# Warm allocation count of one individual's log-likelihood.
function _saem2_ll_alloc(dm, i, θ, η, cache)
    NoLimits._loglikelihood_individual(dm, i, θ, η, cache)
    return @allocated NoLimits._loglikelihood_individual(dm, i, θ, η, cache)
end

# Inferred return type of the hoisted row loop `_ll_rows_obs` for individual `i`.
function _saem2_rows_obs_rt(dm, i, θ, η)
    model = NoLimits.get_model(dm)
    cache = NoLimits.build_likelihood_cache(dm)
    ind = NoLimits.get_individuals(dm)[i]
    cc = NoLimits.get_const_cov(ind)
    ctx = (;
        fixed_effects = θ, random_effects = η,
        prede = NoLimits.calculate_prede(model, θ, η, cc),
        helpers = cache.helpers, model_funs = cache.model_funs,
    )
    args = (
        dm, i, θ, η, cache, nothing, model.formulas.obs, ctx, NamedTuple(), cc,
        NoLimits.get_obs(NoLimits.get_series(ind)), cache.vary_cache[i],
        NoLimits.get_obs_cols(dm), Float64,
    )
    return only(Base.return_types(NoLimits._ll_rows_obs, Base.typesof(args...)))
end

function _saem_test_create_trans_pi0(eta_hmm, eta_initial)
    n_states = length(eta_initial) + 1
    @assert length(eta_hmm) == n_states * (n_states - 1)

    T = promote_type(eltype(eta_hmm), eltype(eta_initial))
    A = Matrix{T}(undef, n_states, n_states)
    pi0 = Vector{T}(undef, n_states)

    m0 = zero(T)
    @inbounds for j in 1:(n_states - 1)
        eta = eta_initial[j]
        m0 = ifelse(eta > m0, eta, m0)
    end

    denom0 = exp(-m0)
    @inbounds for s in 2:n_states
        val = exp(eta_initial[s - 1] - m0)
        pi0[s] = val
        denom0 += val
    end
    invden0 = inv(denom0)
    pi0[1] = exp(-m0) * invden0
    @inbounds for s in 2:n_states
        pi0[s] *= invden0
    end

    row_logits = Vector{T}(undef, n_states - 1)
    idx = 1
    @inbounds for i in 1:n_states
        m = zero(T)
        for k in 1:(n_states - 1)
            eta = eta_hmm[idx]
            row_logits[k] = eta
            m = ifelse(eta > m, eta, m)
            idx += 1
        end

        denom = exp(-m)
        k = 1
        for s in 1:n_states
            if s == i
                continue
            end
            val = exp(row_logits[k] - m)
            A[i, s] = val
            denom += val
            k += 1
        end

        invden = inv(denom)
        A[i, i] = exp(-m) * invden
        for s in 1:n_states
            if s == i
                continue
            end
            A[i, s] *= invden
        end
    end

    return A, pi0
end

# ── Shared HMM/LTS fixtures (built once so both testsets share the same Julia type) ──

const _SAEM_HMM2_MODEL = @Model begin
    @helpers begin
        create_trans_pi0(eta_hmm, eta_initial) = _saem_test_create_trans_pi0(
            eta_hmm, eta_initial
        )
    end
    @covariates begin
        t = Covariate()
    end
    @fixedEffects begin
        mean_transitions = RealVector([0.0, 0.0])
        mean_initial = RealNumber(0.0)
        omega_hmm = RealVector([0.3, 0.3], scale = fill(:log, 2))
        omega_initial = RealNumber(0.3, scale = :log)
        eta_theta = RealVector(fill(0.6, 4), scale = fill(:logit, 4))
    end
    @randomEffects begin
        eta_hmm = RandomEffect(
            MvNormal(mean_transitions, Diagonal(omega_hmm)); column = :ID
        )
        eta_initial = RandomEffect(Normal(mean_initial, omega_initial); column = :ID)
    end
    @formulas begin
        trans_pi0 = create_trans_pi0(eta_hmm, [eta_initial])
        theta_mat = reshape(eta_theta, 2, 2)
        emissions = ntuple(s -> ntuple(j -> Bernoulli(theta_mat[s, j]), 2), 2)
        y ~ MVDiscreteTimeDiscreteStatesHMM(
            trans_pi0[1], emissions, Categorical(trans_pi0[2])
        )
    end
end
const _SAEM_HMM2_DM = DataModel(
    _SAEM_HMM2_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0],
        y = [[1, 0], [0, 1], [1, 1], [0, 0]]
    );
    primary_id = :ID, time_col = :t
)
const _SAEM_HMM2_DM_MISSING = DataModel(
    _SAEM_HMM2_MODEL,
    DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0],
        y = Any[[1, 0], missing, [1, 1], [0, 0]]
    );
    primary_id = :ID, time_col = :t
)

let _n_s = 7, _n_o = 9, _n_tr = 42  # 7 states × 6 transitions each
    const global _SAEM_LTS_MODEL = @Model begin
        @helpers begin
            create_trans_pi0(eta_hmm, eta_initial) = _saem_test_create_trans_pi0(
                eta_hmm, eta_initial
            )
        end
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            mean_initial = RealVector(fill(0.0, _n_s - 1))
            mean_transitions = RealVector(fill(0.0, _n_tr))
            omega_hmm = RealVector(fill(0.3, _n_tr), scale = fill(:log, _n_tr))
            omega_initial = RealVector(fill(0.3, _n_s - 1), scale = fill(:log, _n_s - 1))
            eta_theta = RealVector(
                fill(0.5, _n_s * _n_o), scale = fill(:logit, _n_s * _n_o)
            )
        end
        @randomEffects begin
            eta_hmm = RandomEffect(
                MvNormal(mean_transitions, Diagonal(omega_hmm)); column = :ID
            )
            eta_initial = RandomEffect(
                MvNormal(mean_initial, Diagonal(omega_initial)); column = :ID
            )
        end
        @formulas begin
            trans_pi0 = create_trans_pi0(eta_hmm, eta_initial)
            theta_mat = reshape(eta_theta, 7, 9)
            emissions = ntuple(s -> ntuple(j -> Bernoulli(theta_mat[s, j]), 9), 7)
            y ~ MVDiscreteTimeDiscreteStatesHMM(
                trans_pi0[1], emissions, Categorical(trans_pi0[2])
            )
        end
    end
    const global _SAEM_LTS_DF = DataFrame(
        ID = [:A, :A, :B, :B], t = [0.0, 1.0, 0.0, 1.0],
        y = [
            [1, 0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1, 0, 1, 0],
            [1, 1, 0, 0, 1, 1, 0, 0, 1], [0, 0, 1, 1, 0, 0, 1, 1, 0],
        ]
    )
    const global _SAEM_LTS_DM = DataModel(
        _SAEM_LTS_MODEL, _SAEM_LTS_DF; primary_id = :ID, time_col = :t
    )
end

@testset "SAEM builtin_stats auto detects LogNormal/Exponential RE + outcomes" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            μη = RealNumber(0.1)
            ση = RealNumber(0.5, scale = :log)
            θη = RealNumber(1.2, scale = :log, lower = 0.01)
            μy = RealNumber(0.0)
            σy = RealNumber(0.4, scale = :log)
            θy = RealNumber(1.1, scale = :log)
        end

        @randomEffects begin
            η_ln = RandomEffect(LogNormal(μη, ση); column = :ID)
            η_exp = RandomEffect(Exponential(θη); column = :SITE)
        end

        @formulas begin
            y_ln ~ LogNormal(μy, σy)
            y_exp ~ Exponential(θy)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        SITE = [:S1, :S1, :S2, :S2],
        t = [0.0, 1.0, 0.0, 1.0],
        y_ln = [1.2, 1.1, 0.9, 1.0],
        y_exp = [0.8, 1.0, 0.7, 1.3]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    auto_cfg = NoLimits._saem_autodetect_gaussian_re(
        dm, NoLimits.get_names(model.fixed.fixed)
    )
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; η_ln = :ση, η_exp = :θη)
    @test auto_cfg.re_mean_params == (; η_ln = :μη)
    @test auto_cfg.resid_var_param == (; y_ln = (; μ = :μy, σ = :σy), y_exp = :θy)
    @test fx_weighted_stats_agree(dm; re = (:η_ln, :η_exp), outcome = (:y_ln, :y_exp))   # importance-weighted draws (#591)
    # The bound of θη needs no numeric update: the mean is the only parameter of an Exponential.
    opts = NoLimits._mcem_saem_opts(NoLimits.MCEM(; re_mean_params = (; η_exp = :θη)))
    @test NoLimits._saem_resolve_closed_form_config(dm, opts; label = "MCEM").re_mean_params == (; η_ln = :μη, η_exp = :θη)

    # Location step: only μη qualifies (θη is no location). Moving it with the draws keeps the
    # random-effects density, up to the log Jacobian of the log-normal family.
    fe = NoLimits.get_fixed(model)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    ls = NoLimits._saem_location_init(
        dm, infos, NoLimits._saem_re_family_map(dm), NoLimits.get_names(fe), nothing, nothing, ()
    )
    @test ls.names == [:μη] && ls.res == [:η_ln]
    @test NoLimits._saem_location_init(
        dm, infos, NoLimits._saem_re_family_map(dm), NoLimits.get_names(fe), (; μη = 0.0), nothing, ()
    ) === nothing   # a bounded mean
    llc = NoLimits.build_ll_cache(dm)
    θa = NoLimits.get_θ0_untransformed(fe)
    θb = copy(θa)
    θb.μη += 0.7
    foreach((w, l) -> copyto!(w.loc0, l), ls.work, NoLimits._saem_locations(ls, dm, θa, llc))
    draws = [[exp.(0.1 .* (1:NoLimits.get_n_b(info)))] for info in infos]
    loc = NoLimits._saem_locations(ls, dm, θb, llc)
    moved, jac = NoLimits._saem_moved_draws(ls, loc, draws), NoLimits._saem_move_logjac(ls, loc, dm, infos)
    Q2(θ, b) = NoLimits._saem_Q2_current(dm, infos, θ, cc, llc, b, 1)
    @test Q2(θb, moved) + jac ≈ Q2(θa, draws) rtol = 1.0e-12
    @test !isapprox(Q2(θb, draws), Q2(θa, draws); rtol = 1.0e-3)

    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            q_store_max = 2,
            maxiters = 2,
            builtin_stats = :auto
        )
    )
    @test res isa FitResult
end

@testset "SAEM location step is off when a derivative in a random effect is not finite" begin
    # At t = 0 the derivative in h is 0 * -Inf. In the numeric M-step it would keep E0 at its start, or
    # stop the fit with an error because E0 has a bound.
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            E0 = RealNumber(5.0, lower = 0.0)
            μ = RealNumber(1.0)
            ω = RealNumber(0.3, scale = :log)
            σ = RealNumber(0.5, scale = :log)
        end
        @randomEffects begin
            h = RandomEffect(Normal(μ, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(E0 * exp(-exp(h * log(t))), σ)
        end
    end
    df = DataFrame(ID = repeat(1:6, inner = 4), t = repeat([0.0, 0.5, 1.0, 2.0], 6))
    df.y = 10 .* exp.(-df.t .^ (1.0 .+ 0.1 .* df.ID)) .+ 0.1 .* cos.(1:24)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = @test_logs (:warn, r"random effects is not finite; the location step") match_mode = :any fit_model(
        dm, NoLimits.SAEM(; maxiters = 30, t0 = 20, progress = false, louis = false); rng = Random.Xoshiro(1)
    )
    @test NoLimits.get_params(res; scale = :untransformed).E0 ≈ 10 rtol = 0.03
end

@testset "SAEM builtin_stats auto detects Bernoulli/Poisson outcome params when direct symbols" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p = RealNumber(0.6)
            λ = RealNumber(1.5)
            τ = RealNumber(0.4, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            yb ~ Bernoulli(p)
            yp ~ Poisson(λ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        yb = [0, 1, 1, 0],
        yp = [1, 2, 0, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    auto_cfg = NoLimits._saem_autodetect_gaussian_re(
        dm, NoLimits.get_names(model.fixed.fixed)
    )
    @test auto_cfg !== nothing
    @test auto_cfg.resid_var_param == (; yb = :p, yp = :λ)
    @test fx_weighted_stats_agree(dm; re = (:η,), outcome = (:yb, :yp))   # importance-weighted draws (#591)

    # outcomes of different distribution types: the per-row column loop must stay
    # statically dispatched (runtime column Symbols boxed every row)
    θ = NoLimits.get_θ0_untransformed(model.fixed.fixed)
    η = ComponentArray(η = 0.1)
    cache = NoLimits.build_likelihood_cache(dm)
    @test NoLimits._loglikelihood_individual(dm, 1, θ, η, cache) ≈
        logpdf(Bernoulli(0.6), 0) + logpdf(Bernoulli(0.6), 1) +
        logpdf(Poisson(1.5), 1) + logpdf(Poisson(1.5), 2)
    @test _saem2_ll_alloc(dm, 1, θ, η, cache) == 0
end

@testset "SAEM Baum–Welch closed form: transitions and Normal emissions" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            P = DiscreteTransitionMatrix([0.8 0.2; 0.3 0.7])
            μ = RealVector([0.0, 2.0])
            σ = RealNumber(0.5; scale = :log)
            ω = RealNumber(0.3; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ DiscreteTimeDiscreteStatesHMM(P, (Normal(μ[1] + η, σ), Normal(μ[2] + η, σ)), Categorical([0.5, 0.5]))
        end
    end
    df = DataFrame(ID = repeat(1:3, inner = 4), t = repeat(0.0:3.0, 3), y = [0.1, 2.1, 1.9, 0.2, -0.1, 0.0, 2.2, 2.0, 1.8, 0.3, 0.1, 2.4])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cfg = NoLimits._saem_autodetect_gaussian_re(dm, NoLimits.get_names(model.fixed.fixed))
    @test cfg.hmm_emission_params.y.family == :normal
    @test cfg.hmm_emission_params.y.target == (:μ, :σ)
    @test cfg.hmm_emission_params.y__transition.target == :P

    # A state never visited keeps its emission: it was set to mean 0 and sd 1.5e-8.
    stat = (family = :normal, target = (:m, :s), sum_w = [4.0, 0.0], sum_wy = [8.0, 0.0], sum_wyy = [17.0, 0.0])
    θ_cur = ComponentArray(m = [1.0, 90.0], s = [1.0, 3.0], λ = [1.0, 7.0])
    new = Dict(NoLimits._saem_hmm_bw_updates!(Pair{Symbol, Any}[], θ_cur, stat, :y))
    @test new[:m] == [2.0, 90.0] && new[:s] == [0.5, 3.0]
    new = Dict(NoLimits._saem_hmm_bw_updates!(Pair{Symbol, Any}[], θ_cur, (; stat..., family = :poisson, target = :λ), :y))
    @test new[:λ] == [2.0, 7.0]
    # the same for a probability, and for a shared sd when no row of the outcome is observed
    θ_cur = ComponentArray(m = [1.0, 90.0], s = 3.0, p = [0.6, 0.3])
    none = (; stat..., sum_w = [0.0, 0.0], sum_wy = [0.0, 0.0], sum_wyy = [0.0, 0.0])
    new = Dict(NoLimits._saem_hmm_bw_updates!(Pair{Symbol, Any}[], θ_cur, none, :y))
    @test new[:m] == [1.0, 90.0] && new[:s] == 3.0
    bern = (; y = (family = :hmm_bernoulli, target = :p, sum_w = [0.0; 40.0;;], sum_wy = [0.0; 8.0;;]))
    new = NoLimits._saem_builtin_updates_from_smoothed_stats(
        dm, θ_cur, (re = (;), outcome = (;), hmm = bern), :none, (; y = (family = :bernoulli, target = :p)), (;), (;)
    )
    @test new.p ≈ [0.6, 0.2]

    # Forward–backward marginals against brute-force enumeration of the state paths.
    Pm = [0.8 0.2; 0.3 0.7]
    π0 = [0.6, 0.4]
    em = (Normal(0.0, 0.5), Normal(2.0, 0.5))
    ys = Any[0.1, missing, 1.9]
    d = DiscreteTimeDiscreteStatesHMM(Pm, em, Categorical(π0))
    γ, ξ, ok = NoLimits._saem_hmm_forward_backward(Any[d, d, d], ys, Float64)
    @test ok
    γb = zeros(2, 3)
    ξb = zeros(2, 2)
    Z = 0.0
    for s0 in 1:2, s1 in 1:2, s2 in 1:2, s3 in 1:2
        s = (s1, s2, s3)
        w = π0[s0] * Pm[s0, s1] * Pm[s1, s2] * Pm[s2, s3] * pdf(em[s1], 0.1) * pdf(em[s3], 1.9)
        Z += w
        for t in 1:3
            γb[s[t], t] += w
        end
        ξb[s0, s1] += w
        ξb[s1, s2] += w
        ξb[s2, s3] += w
    end
    @test isapprox(γ, γb ./ Z; atol = 1.0e-12)
    @test isapprox(ξ, ξb ./ Z; atol = 1.0e-12)

    res = fit_model(
        dm,
        NoLimits.SAEM(; maxiters = 8, sa_burnin_iters = 2, progress = false, builtin_stats = :auto);
        rng = Random.Xoshiro(1), store_eb_modes = false
    )
    @test NoLimits.get_notes(res).closed_form_mstep_mode == :closed_form_only
    P_hat = NoLimits.get_params(res; scale = :untransformed).P
    @test all(isapprox.(sum(P_hat; dims = 2), 1.0; atol = 1.0e-10))
end

@testset "SAEM Baum–Welch closed form: emissions that the update does not fit" begin
    # One mean for both states, sds that grow with the means, an sd in a third entry of the means, a
    # mean used under a second name, a mean in the differential equation, items listed state by state,
    # joint and mixture emissions, an sd that differs between rows once `β` is not 0. Only y7 has a closed form.
    model = @Model begin
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @fixedEffects begin
            m1 = RealNumber(0.5)
            s1 = RealVector([2.0, 0.6]; scale = [:log, :log])
            m2 = RealVector([1.0, 3.0]; scale = [:log, :log])
            m3 = RealVector([0.0, 2.0, 0.1])
            m4 = RealVector([0.0, 2.0])
            s4 = RealNumber(1.0; scale = :log)
            m5 = RealVector([0.0, 2.0])
            s5 = RealNumber(1.0; scale = :log)
            q = RealVector([0.2, 0.3, 0.7, 0.6]; scale = fill(:logit, 4))
            m7 = RealVector([0.0, 2.0])
            s7 = RealNumber(1.0; scale = :log)
            m8 = RealVector([0.0, 1.0, 2.0, 3.0])
            m9 = RealVector([0.0, 1.0, 4.0])
            m10 = RealVector([0.0, 2.0])
            β = RealNumber(0.0)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @preDifferentialEquation begin
            b = m5[1] + η
        end
        @DifferentialEquation begin
            D(u) ~ -0.3 * u + 0.1 * b
        end
        @initialDE begin
            u = 1.0
        end
        @formulas begin
            mu = m4
            y1 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (Normal(m1, s1[1]), Normal(m1, s1[2])), Categorical([0.5, 0.5]))
            y2 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (Normal(m2[1], 0.6 * m2[1]), Normal(m2[2], 0.6 * m2[2])), Categorical([0.5, 0.5]))
            y3 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], ntuple(k -> Normal(m3[k], exp(m3[3])), 2), Categorical([0.5, 0.5]))
            y4 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (Normal(m4[1], s4), Normal(m4[2], s4)), Categorical([0.5, 0.5]))
            y5 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (Normal(m5[1], s5), Normal(m5[2], s5)), Categorical([0.5, 0.5]))
            y6 ~ MVDiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], ((Bernoulli(q[1]), Bernoulli(q[2])), (Bernoulli(q[3]), Bernoulli(q[4]))), Categorical([0.5, 0.5]))
            y7 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (Normal(m7[1] + η, s7), Normal(m7[2] + η, s7)), Categorical([0.5, 0.5]))
            y8 ~ MVDiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (product_distribution([Normal(m8[1], 1.0), Normal(m8[2], 1.0)]), product_distribution([Normal(m8[3], 1.0), Normal(m8[4], 1.0)])), Categorical([0.5, 0.5]))
            y9 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (MixtureModel([Normal(m9[1], 1.0), Normal(m9[2], 1.0)], [0.5, 0.5]), Normal(m9[3], 1.0)), Categorical([0.5, 0.5]))
            y10 ~ DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (Normal(m10[1], exp(β * x)), Normal(m10[2], exp(β * x))), Categorical([0.5, 0.5]))
            z ~ Normal(mu[1] + u(t) + η, 0.3)
        end
    end
    y, yy = [0.1, 2.1, 1.9, 0.2], [[0.1, 1.1], [2.0, 3.1], [0.0, 0.9], [1.9, 2.8]]
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], x = [0.0, 1.0, 1.0, 0.0], z = y, y1 = y, y2 = y, y3 = y, y4 = y, y5 = y, y6 = [[0, 1], [1, 1], [0, 0], [1, 0]], y7 = y, y8 = yy, y9 = y, y10 = y)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    detected = NoLimits._saem_autodetect_hmm_emission_params(dm, Set(NoLimits.get_names(model.fixed.fixed)))
    @test keys(detected) == (:y7,)
end

@testset "SAEM closed form: continuous-time generator" begin
    # Smoothed state probabilities, expected jump counts (off-diagonal) and dwell times
    # (diagonal) against state enumeration and the block-exponential integrals.
    Q = [-0.9 0.5 0.4; 0.2 -0.5 0.3; 0.6 0.1 -0.7]
    π0 = [0.5, 0.3, 0.2]
    em = (Normal(0.0, 0.7), Normal(1.5, 0.7), Normal(3.0, 0.7))
    Δ = [0.4, 1.3, 0.4, 2.0]
    ys = Any[0.2, missing, 2.9, 1.4]
    K, n = 3, 4
    ds = Any[ContinuousTimeDiscreteStatesHMM(Q, em, Categorical(π0), d) for d in Δ]
    γ, S, ok = NoLimits._saem_hmm_forward_backward(ds, ys, Float64)
    @test ok
    P = [exp(Q * d) for d in Δ]
    b(t, k) = ismissing(ys[t]) ? 1.0 : pdf(em[k], ys[t])
    γb = zeros(K, n)
    ξb = [zeros(K, K) for _ in 1:n]
    Z = 0.0
    for s in Iterators.product(ntuple(_ -> 1:K, n + 1)...)
        w = π0[s[1]] * prod(P[t][s[t], s[t + 1]] * b(t, s[t + 1]) for t in 1:n)
        Z += w
        for t in 1:n
            γb[s[t + 1], t] += w
            ξb[t][s[t], s[t + 1]] += w
        end
    end
    Sb = zeros(K, K)
    for i in 1:K, j in 1:K, t in 1:n
        E = zeros(K, K)
        E[i, j] = 1
        I = exp([Q E; zeros(K, K) Q] * Δ[t])[1:K, (K + 1):(2K)]    # ∫ P(s)[·, i] P(Δ - s)[j, ·] ds
        Sb[i, j] += (i == j ? 1.0 : Q[i, j]) * sum(ξb[t] ./ Z ./ P[t] .* I)
    end
    obs = .!ismissing.(ys)
    @test isapprox(γ[:, obs], γb[:, obs] ./ Z; atol = 1.0e-12)
    @test isapprox(S, Sb; atol = 1.0e-12)
    @test tr(S) ≈ sum(Δ)
    # rows with different generators have no common statistic
    ds2 = Any[ds[1], ContinuousTimeDiscreteStatesHMM(2 .* Q, em, Categorical(π0), 1.0)]
    γ2, S2, ok2 = NoLimits._saem_hmm_forward_backward(ds2, Any[0.2, 0.1], Float64)
    @test ok2 && S2 === nothing
    Pa, Pb = exp(Q * Δ[1]), exp(2 .* Q)
    w2 = [π0[a] * Pa[a, i] * pdf(em[i], 0.2) * Pb[i, j] * pdf(em[j], 0.1) for a in 1:K, i in 1:K, j in 1:K]
    @test isapprox(γ2, [vec(sum(w2; dims = (1, 3))) vec(sum(w2; dims = (1, 2)))] ./ sum(w2); atol = 1.0e-12)

    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @fixedEffects begin
            Q = ContinuousTransitionMatrix([-0.2 0.2; 0.2 -0.2])
            μ = RealVector([0.5, 2.5])
            σ = RealNumber(0.8; scale = :log)
            ω = RealNumber(0.5; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ ContinuousTimeDiscreteStatesHMM(Q, (Normal(μ[1] + η, σ), Normal(μ[2] + η, σ)), Categorical([0.5, 0.5]), dt)
        end
    end
    rng = Random.Xoshiro(3)
    Qt = [-0.5 0.5; 0.3 -0.3]
    Pt = exp(Qt * 1.0)
    N, T = 40, 30
    y = Float64[]
    for _ in 1:N
        η = 0.3 * randn(rng)
        s = rand(rng, 1:2)
        for _ in 1:T
            s = rand(rng) < Pt[s, 1] ? 1 : 2
            push!(y, (s == 1 ? 0.0 : 3.0) + η + 0.5 * randn(rng))
        end
    end
    df = DataFrame(ID = repeat(1:N, inner = T), t = repeat(1.0:T, N), dt = 1.0, y = y)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    cfg = NoLimits._saem_autodetect_gaussian_re(dm, NoLimits.get_names(model.fixed.fixed))
    @test cfg.hmm_emission_params.y__transition == (family = :generator, target = :Q, hmm_type = :continuous_time, obs = :y)
    @test cfg.hmm_emission_closed_form == :eligible
    @test fx_weighted_stats_agree(dm; re = (:η,), hmm = (:y, :y__transition))
    res = fit_model(
        dm, NoLimits.SAEM(; maxiters = 150, progress = false, builtin_stats = :auto);
        rng = Random.Xoshiro(1), store_eb_modes = false
    )
    @test NoLimits.get_notes(res).closed_form_mstep_mode == :closed_form_only
    Q_hat = NoLimits.get_params(res; scale = :untransformed).Q
    @test all(abs.(sum(Q_hat; dims = 2)) .< 1.0e-10)
    @test isapprox(Q_hat, Qt; atol = 0.15)
end

@testset "SAEM closed form: log-linear generator rates" begin
    # Newton M-step: one coordinate per rate gives rate = Σ N / Σ exposure; a shared slope
    # gives the Poisson-regression score equations.
    θ = ComponentArray(a = 0.3, b = -0.2, r = 0.7)
    coords = [(:a, 1, false), (:b, 1, false), (:r, 1, true)]
    upd(Z, num, den) = NamedTuple(
        NoLimits._saem_hmm_lograte_updates!(
            Pair{Symbol, Any}[], θ, (family = :lograte, target = (:a, :b, :r), num = num, den = den),
            (coords = coords, Z = Z, target = (:a, :b, :r))
        )
    )
    u1 = upd([1.0 0 0; 0 1 0; 0 0 1], [3.0, 5.0, 2.0], [4.0, 2.0, 8.0])
    @test u1.a ≈ log(3 / 4) && u1.b ≈ log(5 / 2) && u1.r ≈ 2 / 8
    Z = [1.0 0.5 0; 1 -1 0; 1 2 0; 0 0 1]
    num, den = [3.0, 5.0, 2.0, 4.0], [4.0, 2.0, 8.0, 1.0]
    u2 = upd(Z, num, den)
    @test maximum(abs, Z' * (num .- den .* exp.(Z * [u2.a, u2.b, log(u2.r)]))) < 1.0e-8
    u3 = upd(Z, num, [4.0, 2.0, 8.0, 0.0])      # a row never visited keeps its coordinate
    @test u3.r == 0.7

    mk(slope) = @eval @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
            x = ConstantCovariate(constant_on = :ID)
        end
        @fixedEffects begin
            a12 = RealNumber(-1.0)
            b12 = RealNumber(0.1)
            r21 = RealNumber(0.2; scale = :log)
            μ = RealVector([0.5, 2.5])
            σ = RealNumber(0.8; scale = :log)
            ω = RealNumber(0.5; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            q12 = exp($slope)
            Q = [-q12 q12; r21 -r21]
            y ~ ContinuousTimeDiscreteStatesHMM(Q, (Normal(μ[1], σ), Normal(μ[2], σ)), Categorical([0.5, 0.5]), dt)
        end
    end
    rng = Random.Xoshiro(3)
    N, T = 80, 30
    y, xs = Float64[], Float64[]
    for _ in 1:N
        x, η = randn(rng), 0.4 * randn(rng)
        q12 = exp(-0.7 + 0.5 * x + η)
        Pt = exp([-q12 q12; 0.3 -0.3])
        s = rand(rng, 1:2)
        for _ in 1:T
            s = rand(rng) < Pt[s, 1] ? 1 : 2
            push!(y, (s == 1 ? 0.0 : 3.0) + 0.5 * randn(rng))
            push!(xs, x)
        end
    end
    df = DataFrame(ID = repeat(1:N, inner = T), t = repeat(1.0:T, N), dt = 1.0, x = xs, y = y)
    cfg_of(m) = NoLimits._saem_autodetect_gaussian_re(DataModel(m, df; primary_id = :ID, time_col = :t), NoLimits.get_names(m.fixed.fixed))
    # a slope that depends on the random effect is not log-linear in the fixed effects
    @test !haskey(cfg_of(mk(:(a12 * (1 + η) + b12 * x))).hmm_emission_params, :y__transition)
    model = mk(:(a12 + b12 * x + η))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    info = cfg_of(model).hmm_emission_params.y__transition
    @test info.family == :lograte && info.target == (:a12, :b12, :r21)
    @test size(info.Z) == (N + 1, 3)      # one slope row per individual, one for r21
    @test fx_weighted_stats_agree(dm; re = (:η,), hmm = (:y, :y__transition))
    res = fit_model(
        dm, NoLimits.SAEM(; maxiters = 200, progress = false, builtin_stats = :auto);
        rng = Random.Xoshiro(1), store_eb_modes = false
    )
    @test NoLimits.get_notes(res).closed_form_mstep_mode == :closed_form_only
    p = NoLimits.get_params(res; scale = :untransformed)
    @test isapprox(p.a12, -0.7; atol = 0.25) && isapprox(p.b12, 0.5; atol = 0.2) && isapprox(p.r21, 0.3; atol = 0.1)
    # a constant among the coordinates leaves the generator to the numeric M-step
    res_c = fit_model(
        dm, NoLimits.SAEM(; maxiters = 8, sa_burnin_iters = 2, progress = false, builtin_stats = :auto);
        rng = Random.Xoshiro(1), store_eb_modes = false, constants = (; b12 = 0.5)
    )
    @test NoLimits.get_params(res_c; scale = :untransformed).b12 == 0.5
    @test NoLimits.get_notes(res_c).closed_form_mstep_mode != :closed_form_only
end

@testset "SAEM builtin_stats classifies HMM closed-form eligibility" begin
    dm_partial = _SAEM_HMM2_DM
    @test fx_weighted_stats_agree(dm_partial; re = (:eta_hmm, :eta_initial), hmm = (:y,))   # importance-weighted draws (#591)
    auto_cfg = NoLimits._saem_autodetect_gaussian_re(
        dm_partial, NoLimits.get_names(_SAEM_HMM2_MODEL.fixed.fixed)
    )
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; eta_hmm = :omega_hmm, eta_initial = :omega_initial)
    @test auto_cfg.re_mean_params ==
        (; eta_hmm = :mean_transitions, eta_initial = :mean_initial)
    @test auto_cfg.resid_var_param == NamedTuple()
    @test auto_cfg.hmm_emission_params.y.target == :eta_theta
    @test auto_cfg.hmm_outcomes == (:y,)
    @test auto_cfg.hmm_transition_closed_form == :covered_by_re_or_external
    @test auto_cfg.hmm_emission_closed_form == :eligible

    # HMM rows of a random-effects model run behind a function barrier: the row loop
    # infers concretely
    θ_hmm = NoLimits.get_θ0_untransformed(_SAEM_HMM2_MODEL.fixed.fixed)
    η_hmm = ComponentArray(eta_hmm = [0.1, -0.2], eta_initial = 0.3)
    @test _saem2_rows_obs_rt(dm_partial, 1, θ_hmm, η_hmm) === Float64
    # a trial value at which the model stops with any error counts as failing, it does not stop the fit
    cache_hmm = NoLimits.build_likelihood_cache(dm_partial)
    @test !isempty(NoLimits._saem_trial_rows(dm_partial, 1, θ_hmm, η_hmm, cache_hmm))
    @test isempty(NoLimits._saem_trial_rows(dm_partial, 1, θ_hmm, ComponentArray(other = 0.0), cache_hmm))

    elig_partial = NoLimits._saem_builtin_closed_form_eligibility(
        dm_partial,
        auto_cfg.re_cov_params,
        auto_cfg.re_mean_params,
        auto_cfg.resid_var_param,
        auto_cfg.hmm_emission_params
    )
    @test elig_partial.re_block_eligible
    @test !elig_partial.outcome_block_eligible
    @test elig_partial.hmm_emission_block_eligible
    @test elig_partial.has_any_closed_form_block
    @test elig_partial.hmm_outcomes == (:y,)
    @test elig_partial.hmm_transition_closed_form == :covered_by_re_or_external
    @test elig_partial.hmm_emission_closed_form == :eligible
    @test !(:hmm_latent_state_suffstats_not_available_builtin in elig_partial.reasons)

    res_partial = fit_model(
        dm_partial,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            mcmc_steps = 1,
            q_store_max = 2,
            maxiters = 2,
            sa_burnin_iters = 0,  # burn-in iterations (γ = 0) skip the M-step
            progress = false,
            builtin_stats = :auto
        );
        store_eb_modes = false
    )
    notes_partial = NoLimits.get_notes(res_partial)
    @test notes_partial.builtin_stats_mode_effective == :closed_form
    @test notes_partial.builtin_stats_closed_form_eligibility.re_block_eligible
    @test !notes_partial.builtin_stats_closed_form_eligibility.outcome_block_eligible
    @test notes_partial.builtin_stats_closed_form_eligibility.hmm_emission_block_eligible
    @test notes_partial.builtin_stats_closed_form_eligibility.hmm_outcomes == (:y,)
    @test NoLimits.get_closed_form_mstep_used(res_partial)
    @test notes_partial.closed_form_mstep_mode == :closed_form_only
    @test :builtin_stats in notes_partial.closed_form_mstep_sources

    model_ineligible = @Model begin
        @helpers begin
            create_trans_pi0(eta_hmm, eta_initial) = _saem_test_create_trans_pi0(
                eta_hmm, eta_initial
            )
        end

        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            eta_theta = RealVector(fill(0.6, 4), scale = fill(:logit, 4))
        end

        @randomEffects begin
            eta_hmm = RandomEffect(MvNormal([0.0, 0.0], Diagonal([1.0, 1.0])); column = :ID)
            eta_initial = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            trans_pi0 = create_trans_pi0(eta_hmm, [eta_initial])
            theta_mat = reshape(eta_theta, 2, 2)
            emissions = ntuple(
                s -> ntuple(j -> Bernoulli(clamp(0.8 * theta_mat[s, j] + 0.1, 0.0, 1.0)), 2),
                2
            )
            y ~ MVDiscreteTimeDiscreteStatesHMM(
                trans_pi0[1], emissions, Categorical(trans_pi0[2])
            )
        end
    end

    dm_ineligible = DataModel(
        model_ineligible, get_df(_SAEM_HMM2_DM); primary_id = :ID, time_col = :t
    )
    auto_cfg_none = NoLimits._saem_autodetect_gaussian_re(
        dm_ineligible, NoLimits.get_names(model_ineligible.fixed.fixed)
    )
    @test auto_cfg_none === nothing

    res_ineligible = fit_model(
        dm_ineligible,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            mcmc_steps = 1,
            q_store_max = 2,
            maxiters = 2,
            progress = false,
            builtin_stats = :auto
        );
        store_eb_modes = false
    )
    notes_ineligible = NoLimits.get_notes(res_ineligible)
    @test notes_ineligible.builtin_stats_mode_effective == :none
    @test !notes_ineligible.builtin_stats_closed_form_eligibility.has_any_closed_form_block
    @test notes_ineligible.builtin_stats_closed_form_eligibility.hmm_outcomes == (:y,)
    @test !NoLimits.get_closed_form_mstep_used(res_ineligible)
    @test notes_ineligible.closed_form_mstep_mode == :numeric_only
end

function _saem_exact_discrete_hmm_gamma(dists, ys)
    K = dists[1].n_states
    n_time = length(dists)
    gamma = zeros(Float64, K, n_time)
    total = 0.0
    first_probs = probabilities_hidden_states(dists[1])
    ranges = ntuple(_ -> 1:K, n_time)

    for path in Iterators.product(ranges...)
        w = first_probs[path[1]]
        for t in 1:n_time
            y = ys[t]
            if !ismissing(y)
                w *= pdf(dists[t].emission_dists[path[t]], y)
            end
            if t < n_time
                w *= dists[t + 1].transition_matrix[path[t], path[t + 1]]
            end
        end
        total += w
        for t in 1:n_time
            gamma[path[t], t] += w
        end
    end

    gamma ./= total
    return gamma
end

@testset "SAEM discrete HMM emission stats use recursive sequence posteriors" begin
    P = [0.85 0.15; 0.25 0.75]
    init = Categorical([0.6, 0.4])
    dists = [
        DiscreteTimeDiscreteStatesHMM(P, (Bernoulli(0.9), Bernoulli(0.2)), init),
        DiscreteTimeDiscreteStatesHMM(P, (Bernoulli(0.9), Bernoulli(0.2)), init),
        DiscreteTimeDiscreteStatesHMM(P, (Bernoulli(0.9), Bernoulli(0.2)), init),
    ]
    ys = Union{Missing, Int}[1, missing, 0]

    gamma, ok = NoLimits._saem_hmm_smoothed_gamma(dists, ys, Float64)
    expected = _saem_exact_discrete_hmm_gamma(dists, ys)

    @test ok
    @test isapprox(gamma, expected; atol = 1.0e-12)
    @test !isapprox(gamma[:, 1], posterior_hidden_states(dists[1], 1); atol = 1.0e-6)
end

@testset "SAEM closed form: only HMM parameters with statistics are announced" begin
    # The transition matrix of a multivariate HMM and emissions without a Baum–Welch update were
    # announced too, and one of them switched off the updates of all HMM outcomes.
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            P = DiscreteTransitionMatrix([0.8 0.2; 0.3 0.7])
            q = RealVector([0.2, 0.7, 0.3, 0.6]; scale = fill(:logit, 4))
            m = RealVector([0.0, 2.0, 1.0, 3.0])
            r = RealVector([0.2, 0.7, 0.3, 0.6]; scale = fill(:logit, 4))
            Q = ContinuousTransitionMatrix([-0.2 0.2; 0.3 -0.3])
            v = RealVector([0.2, 0.7]; scale = fill(:logit, 2))
            ω = RealNumber(0.5; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            qm = reshape(q, 2, 2)
            mm = reshape(m, 2, 2)
            rr = reshape(r, 2, 2)
            y1 ~ MVDiscreteTimeDiscreteStatesHMM(P, ntuple(k -> ntuple(j -> Bernoulli(qm[k, j]), 2), 2), Categorical([0.5, 0.5]))
            y2 ~ MVDiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], ntuple(k -> ntuple(j -> Normal(mm[k, j], 1.0), 2), 2), Categorical([0.5, 0.5]))
            y3 ~ MVContinuousTimeDiscreteStatesHMM([-0.2 0.2; 0.3 -0.3], ntuple(k -> ntuple(j -> Bernoulli(rr[k, j]), 2), 2), Categorical([0.5, 0.5]), 1.0)
            y4 ~ ContinuousTimeDiscreteStatesHMM(Q, (Bernoulli(v[1]), Bernoulli(v[2])), Categorical([0.5, 0.5]), 1.0)
            z ~ Normal(η, 1.0)
        end
    end
    bits = [[0, 1], [1, 1], [0, 0], [1, 0], [1, 1], [0, 1]]
    df = DataFrame(ID = repeat(1:2; inner = 3), t = repeat(0.0:2.0, 2), y1 = bits, y2 = [float(b) for b in bits], y3 = bits, y4 = first.(bits), z = [0.1, 0.4, -0.2, 0.3, 0.0, 0.6])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    el = NoLimits.saem_closed_form_eligibility(dm)
    @test issetequal(el.closed_form, [:q, :Q, :ω]) && issetequal(el.numerical, [:P, :m, :r, :v])
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model))
    draws = [NoLimits.RandomEffectPosteriorSample([0.3 -0.2], nothing, nothing, :mcmc) for _ in 1:2]
    upd, _ = NoLimits.saem_closed_form_mstep(dm, NoLimits.saem_sufficient_statistics(dm, θ, draws), nothing, θ, 1.0)
    @test issetequal(keys(upd), el.closed_form)
    # q against the enumeration of the state paths, with both items as one outcome of four values
    q = reshape(collect(θ.q), 2, 2)
    joint(k) = DiscreteNonParametric(0:3, vec([1 - q[k, 1], q[k, 1]] * [1 - q[k, 2] q[k, 2]]))
    d = DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.3 0.7], (joint(1), joint(2)), Categorical([0.5, 0.5]))
    γ = reduce(hcat, [_saem_exact_discrete_hmm_gamma([d, d, d], [b[1] + 2b[2] for b in bits[rows]]) for rows in (1:3, 4:6)])
    @test reshape(collect(upd.q), 2, 2) ≈ γ * reduce(vcat, transpose.(bits)) ./ sum(γ; dims = 2)
end

@testset "SAEM builtin_stats HMM emission handles fully missing rows (regression)" begin
    res = fit_model(
        _SAEM_HMM2_DM_MISSING,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            mcmc_steps = 1,
            q_store_max = 2,
            maxiters = 2,
            sa_burnin_iters = 0,  # burn-in iterations (γ = 0) skip the M-step
            progress = false,
            builtin_stats = :auto
        );
        store_eb_modes = false
    )
    @test res isa FitResult
    notes = NoLimits.get_notes(res)
    @test notes.builtin_stats_mode_effective == :closed_form
    @test :builtin_stats in notes.closed_form_mstep_sources
end

@testset "SAEM builtin_stats auto detects lts_random_no_cv full closed-form coverage" begin
    dm = _SAEM_LTS_DM
    fixed_names = NoLimits.get_names(_SAEM_LTS_MODEL.fixed.fixed)
    auto_cfg = NoLimits._saem_autodetect_gaussian_re(dm, fixed_names)
    @test auto_cfg !== nothing
    @test auto_cfg.re_cov_params == (; eta_hmm = :omega_hmm, eta_initial = :omega_initial)
    @test auto_cfg.re_mean_params ==
        (; eta_hmm = :mean_transitions, eta_initial = :mean_initial)
    @test auto_cfg.resid_var_param == NamedTuple()
    @test auto_cfg.hmm_emission_params.y.target == :eta_theta
    @test auto_cfg.hmm_outcomes == (:y,)
    @test auto_cfg.hmm_transition_closed_form == :covered_by_re_or_external
    @test auto_cfg.hmm_emission_closed_form == :eligible

    elig = NoLimits._saem_builtin_closed_form_eligibility(
        dm,
        auto_cfg.re_cov_params,
        auto_cfg.re_mean_params,
        auto_cfg.resid_var_param,
        auto_cfg.hmm_emission_params
    )
    @test elig.re_block_eligible
    @test !elig.outcome_block_eligible
    @test elig.hmm_emission_block_eligible
    @test elig.has_any_closed_form_block
    @test elig.hmm_outcomes == (:y,)
    @test elig.hmm_transition_closed_form == :covered_by_re_or_external
    @test elig.hmm_emission_closed_form == :eligible

    closed_form_targets = Symbol[]
    for v in values(auto_cfg.re_cov_params)
        NoLimits._saem_collect_target_symbols!(closed_form_targets, v)
    end
    for v in values(auto_cfg.re_mean_params)
        NoLimits._saem_collect_target_symbols!(closed_form_targets, v)
    end
    for col in keys(auto_cfg.hmm_emission_params)
        info = getfield(auto_cfg.hmm_emission_params, col)
        if hasproperty(info, :target) && info.target isa Symbol
            push!(closed_form_targets, info.target)
        end
    end
    @test Set(closed_form_targets) == Set(fixed_names)
end

@testset "SAEM builtin_stats runs lts_random_no_cv style model in closed-form-only mode" begin
    res = fit_model(
        _SAEM_LTS_DM,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            mcmc_steps = 1,
            q_store_max = 2,
            maxiters = 2,
            sa_burnin_iters = 0,  # burn-in iterations (γ = 0) skip the M-step
            progress = false,
            builtin_stats = :auto
        );
        store_eb_modes = false
    )

    notes = NoLimits.get_notes(res)
    @test notes.builtin_stats_mode_effective == :closed_form
    @test NoLimits.get_closed_form_mstep_used(res)
    @test notes.closed_form_mstep_mode == :closed_form_only
    @test :builtin_stats in notes.closed_form_mstep_sources
end

# #311: the `builtin_mean = :glm` M-step hardcoded ForwardDiff and built its problem with
# no box, so it ignored both `adtype` and every bound. `sa_burnin_iters = 0` is what makes
# the path reachable in a 2-iteration fit.
@testset "SAEM builtin_mean glm honours adtype and bounds" begin
    res = fit_model(
        fx_tiny_re_dm(),
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_mean = :glm,
            sa_burnin_iters = 0,
            adtype = Optimization.AutoFiniteDiff(),
            lb = (; a = 0.7, σ = -10.0),
            ub = (; a = 0.9, σ = 10.0)
        )
    )
    @test 0.7 - 1.0e-6 <= NoLimits.get_params(res; scale = :untransformed).a <= 0.9 + 1.0e-6
    # the fit stores its box: lb/ub for the numeric step, the declared bounds for the
    # closed-form σ update, which ignores lb/ub (#507)
    fb = NoLimits.get_fit_kwargs(res).fit_bounds
    _, ub_decl = NoLimits.get_bounds_transformed(NoLimits.get_fixed(NoLimits.get_model(fx_tiny_re_dm())))
    @test (fb.lb.a, fb.ub.a) == (0.7, 0.9)
    @test fb.ub.σ == ub_decl.σ
end

@testset "SAEM builtin_mean glm (Bernoulli + Poisson)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.2)
            τ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            p = 1 / (1 + exp(-(a + η)))
            y1 ~ Bernoulli(p)
            λ = exp(b + η)
            y2 ~ Poisson(λ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = [0, 1, 1, 0],
        y2 = [1, 2, 0, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_mean = :glm
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_mean glm (Normal + Exponential)" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.2)
            σ = RealNumber(0.4, scale = :log)
            τ = RealNumber(0.3, scale = :log)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, τ); column = :ID)
        end

        @formulas begin
            y1 ~ Normal(a + η, σ)
            y2 ~ Exponential(exp(b + η))
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y1 = [0.1, 0.2, 0.0, -0.1],
        y2 = [0.8, 1.2, 0.5, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_mean = :glm
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_mean glm (ODE Normal)" begin
    res = fit_model(
        fx_ode_dm(),
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            q_store_max = 2,
            maxiters = 2,
            builtin_mean = :glm
        )
    )
    @test res isa FitResult
end

@testset "SAEM builtin_mean glm + builtin_stats (Normal)" begin
    res = fit_model(
        fx_re_dm(),
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_mean = :glm,
            builtin_stats = :closed_form,
            resid_var_param = :σ,
            re_cov_params = (; η = :ω)
        )
    )
    @test res isa FitResult

    # With frozen draws (the centering moves them alike in both fits) the GLM sub-step solves the
    # same problem as the numeric M-step, so it must also take the SA step γ·(θ̂ - θ)
    # (γ < 1 from the first iteration at t0 = 0).
    re0 = (η = DataFrame(ID = 1:6, η = [0.3, -0.2, 0.1, 0.4, -0.5, 0.0]),)
    a_hist(; kw...) = [
        h.a for h in NoLimits.get_notes(
                fit_model(
                    fx_re_dm(), NoLimits.SAEM(;
                        louis_draws = 50, maxiters = 4, t0 = 0, sa_burnin_iters = 0,
                        sampler = SaemixMH(n_kern1 = 0, n_kern2 = 0, n_kern3 = 0),
                        mcmc_steps = 1, progress = false, sa_anneal_alpha = 0.0,
                        store_diagnostics = true, diagnostics_every = 1, kw...
                    ); re_0 = re0, store_eb_modes = false, penalty = (; a = 0.0)
                )
            ).diagnostics.θ_hist
    ]
    @test a_hist(builtin_mean = :glm) ≈ a_hist() rtol = 1.0e-5
end

@testset "SAEM builtin_mean glm + builtin_stats (Normal outcomes, separate σ)" begin
    res = fit_model(
        _SAEM_SEP_DM,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(), turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            SAEM_FAST...,
            builtin_mean = :glm,
            builtin_stats = :closed_form,
            resid_var_param = (; y1 = :σ1, y2 = :σ2),
            re_cov_params = (; η = :τ)
        )
    )
    @test res isa FitResult
end

@testset "SAEM/MCEM threaded helper cache preserves ODE options" begin
    # fx_ode_model already has saveat_mode = :saveat in its solver config.
    dm = fx_ode_dm()
    ll_cache = build_ll_cache(dm; ode_kwargs = (abstol = 1.0e-8, reltol = 1.0e-7))
    for (label, thread_caches) in (
            ("SAEM", NoLimits._saem_thread_caches),
            ("MCEM", NoLimits._mcem_thread_caches),
        )
        @testset "$label" begin
            threaded = thread_caches(dm, ll_cache, 2)
            @test length(threaded) == 2
            @test all(c -> c.ode_args == ll_cache.ode_args, threaded)
            @test all(c -> c.ode_kwargs == ll_cache.ode_kwargs, threaded)
        end
    end
end

@testset "SAEM/MCEM thread RNGs are reproducible from passed rng" begin
    for (label, thread_rngs) in (
            ("SAEM", NoLimits._saem_thread_rngs),
            ("MCEM", NoLimits._mcem_thread_rngs),
        )
        @testset "$label" begin
            r1 = thread_rngs(MersenneTwister(42), 3)
            r2 = thread_rngs(MersenneTwister(42), 3)
            r3 = thread_rngs(MersenneTwister(99), 3)
            s1 = [rand(r, Float64) for r in r1]
            s2 = [rand(r, Float64) for r in r2]
            s3 = [rand(r, Float64) for r in r3]
            @test s1 == s2
            @test s1 != s3
        end
    end
end

@testset "SAEM/MCEM final EBE rescue options are configurable" begin
    rescue_kwargs = (;
        ebe_rescue_on_high_grad = false, ebe_rescue_multistart_n = 2,
        ebe_rescue_multistart_k = 2, ebe_rescue_max_rounds = 7,
        ebe_rescue_grad_tol = 1.0e-5,
    )
    saem = NoLimits.SAEM(; louis_draws = 50, rescue_kwargs...)
    mcem = NoLimits.MCEM(; rescue_kwargs...)
    for (label, rescue) in (("SAEM", saem.saem.ebe_rescue), ("MCEM", mcem.ebe_rescue))
        @testset "$label" begin
            @test rescue.enabled == false
            @test rescue.multistart_n == 2
            @test rescue.multistart_k == 2
            @test rescue.max_rounds == 7
            @test rescue.grad_tol == 1.0e-5
        end
    end
end

@testset "SAEM/MCEM get_random_effects recomputes EB modes with rescue options" begin
    tk = (n_samples = 2, n_adapt = 2, progress = false)
    rescue_kwargs = (;
        ebe_rescue_on_high_grad = true, ebe_rescue_multistart_n = 2,
        ebe_rescue_multistart_k = 2, ebe_rescue_max_rounds = 2,
        ebe_rescue_grad_tol = 1.0e-7,
    )
    for (label, method) in (
            (
                "SAEM",
                NoLimits.SAEM(;
                    louis_draws = 50,
                    sampler = MH(), turing_kwargs = tk, q_store_max = 2,
                    maxiters = 2, mcmc_steps = 1, t0 = 1, rescue_kwargs...
                ),
            ),
            (
                "MCEM",
                NoLimits.MCEM(;
                    sampler = MH(), turing_kwargs = tk, maxiters = 2,
                    rescue_kwargs...
                ),
            ),
        )
        @testset "$label" begin
            res = fit_model(_SAEM_DM_S, method; store_eb_modes = false)
            re = NoLimits.get_random_effects(_SAEM_DM_S, res)
            @test haskey(re, :η)
            @test nrow(re.η) == 2  # 2 unique IDs in _SAEM_DM_S
        end
    end
end

@testset "SAEM/MCEM constants_re: fixed-RE individuals contribute observations to Q" begin
    # When constants_re pins one individual's RE, the other individual's observations must
    # still influence the M-step objective: the fit completes with a finite objective and
    # logf for the constant-RE batch (empty b) stays finite.
    tk = (n_samples = 3, n_adapt = 2, progress = false)
    for (label, method, rng) in (
            (
                "SAEM",
                NoLimits.SAEM(;
                    louis_draws = 50,
                    sampler = MH(), turing_kwargs = tk, maxiters = 3,
                    t0 = 1, kappa = 0.6, mcmc_steps = 1, q_store_max = 2
                ),
                Xoshiro(42),
            ),
            (
                "MCEM",
                NoLimits.MCEM(; sampler = MH(), turing_kwargs = tk, maxiters = 3),
                Xoshiro(7),
            ),
        )
        @testset "$label" begin
            # Fit with RE for :A pinned to 0.0 — :B should still contribute its observations.
            res = fit_model(
                _SAEM_DM_S, method; constants_re = (; η = (; A = 0.0)), rng = rng
            )
            @test res isa NoLimits.FitResult
            @test isfinite(NoLimits.get_objective(res))

            # Manually evaluate logf for the constant-RE batch with an empty b — must be finite.
            θu = NoLimits.get_params(res; scale = :untransformed)
            _, batch_infos, const_cache = NoLimits._build_re_batch_infos(
                _SAEM_DM_S, (; η = (; A = 0.0))
            )
            ll_cache = NoLimits.build_ll_cache(_SAEM_DM_S)
            for (bi, info) in enumerate(batch_infos)
                if info.n_b == 0
                    logf = NoLimits._laplace_logf_batch(
                        _SAEM_DM_S, info, θu, Float64[], const_cache, ll_cache
                    )
                    @test isfinite(logf)
                end
            end
        end
    end
end

@testset "SAEM/MCEM constants_re: all RE constant — fit runs and objective is finite" begin
    # When all RE levels are constant the entire model reduces to a fixed-effects evaluation
    # on the M-step.  The fit should complete without error and yield a finite objective.
    tk = (n_samples = 3, n_adapt = 2, progress = false)
    for (label, method, rng) in (
            (
                "SAEM",
                NoLimits.SAEM(;
                    louis_draws = 50,
                    sampler = MH(), turing_kwargs = tk, maxiters = 3,
                    t0 = 1, kappa = 0.6, mcmc_steps = 1, q_store_max = 2
                ),
                Xoshiro(1),
            ),
            (
                "MCEM",
                NoLimits.MCEM(; sampler = MH(), turing_kwargs = tk, maxiters = 3),
                Xoshiro(8),
            ),
        )
        @testset "$label" begin
            res = fit_model(
                _SAEM_DM_S, method; constants_re = (; η = (; A = 0.0, B = 0.0)), rng = rng
            )
            @test res isa NoLimits.FitResult
            @test isfinite(NoLimits.get_objective(res))
        end
    end
end

# Issue #105: get_loglikelihood errored on SAEM/MCEM results although documented
# as supported.
@testset "SAEM/MCEM get_loglikelihood" begin
    tk = (n_samples = 2, n_adapt = 2, progress = false)
    for (label, method) in (
            ("SAEM", NoLimits.SAEM(; louis_draws = 50, sampler = MH(), turing_kwargs = tk, SAEM_FAST...)),
            ("MCEM", NoLimits.MCEM(; sampler = MH(), turing_kwargs = tk, maxiters = 2)),
        )
        @testset "$label" begin
            res = fit_model(_SAEM_DM_S, method)
            θ = NoLimits.get_params(res; scale = :untransformed)
            re = NoLimits.get_random_effects(_SAEM_DM_S, res).η
            ηs = Dict(re.ID .=> re.η_1)
            manual = sum(
                logpdf(Normal(θ.a + ηs[id], θ.σ), y)
                    for (id, y) in zip(_SAEM_DF_S.ID, _SAEM_DF_S.y)
            )
            @test NoLimits.get_loglikelihood(res) ≈ manual rtol = 1.0e-8

            # EB modes not stored: must recompute rather than throw
            res2 = fit_model(_SAEM_DM_S, method; store_eb_modes = false)
            @test isfinite(NoLimits.get_loglikelihood(res2))
        end
    end
end
