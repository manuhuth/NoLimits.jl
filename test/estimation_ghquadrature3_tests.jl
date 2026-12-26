using Test
using NoLimits
using LinearAlgebra
using Distributions
using DataFrames
using ComponentArrays
using OptimizationOptimJL
using FiniteDifferences
using ForwardDiff
using Random
using SciMLBase
import Optimisers
import Turing

# The adaptive-quadrature measure must whiten the integrand: with -H = L*L', the scaling
# matrix S has to satisfy S*S' = (-H)^{-1}, equivalently S'(-H)S = I. `inv(L)` is also
# lower triangular and has the same determinant, so getting this wrong left the Laplace
# term (level 1, single node at z=0) exact while every multi-node rule integrated a
# sheared integrand -- AGHQ then failed to converge in the quadrature level.
@testset "AGHQ measure whitens the integrand (S'(-H)S = I)" begin
    model = @Model begin
        @fixedEffects begin
            tcl = RealNumber(log(0.05))
            tv = RealNumber(log(1.0))
            Ω = RealPSDMatrix([0.2 0.05; 0.05 0.15], scale = :cholesky)
            σ = RealNumber(0.2, scale = :log)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end

        @formulas begin
            cp = exp(tcl + η[1]) / exp(tv + η[2])
            y ~ Normal(cp, σ)
        end
    end

    rng = Xoshiro(4)
    df = DataFrame(
        ID = repeat(1:10; inner = 4), t = repeat([0.5, 1.0, 2.0, 4.0], 10),
        y = 0.05 .* exp.(0.3 .* randn(rng, 40))
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    θ_re = NoLimits.symmetrize_psd_parameters(θ, NoLimits.get_fixed(NoLimits.get_model(dm)))

    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
    bstars = NoLimits.empirical_bayes(dm, θ; rng = Xoshiro(2))

    for bi in 1:3
        rm = NoLimits.build_centered_re_measure(
            bstars[bi], infos[bi], bi, θ_re, cc, dm, cache
        )
        @test rm !== nothing
        H = NoLimits._laplace_hessian_b(
            dm, infos[bi], θ_re,
            Vector{Float64}(bstars[bi]), cc, cache, nothing, bi
        )
        A = rm.S' * (-H) * rm.S
        @test isapprox(A, I(size(A, 1)); rtol = 1.0e-6, atol = 1.0e-6)
        # the determinant was already right with the wrong factor, so assert the shape
        @test isapprox(rm.S * rm.S', inv(-H); rtol = 1.0e-6, atol = 1.0e-8)
    end
end

# Issue #98: the quadrature was centered on the RE prior, whose scale is far wider
# than the batch posterior. The signed Smolyak weights then drift away from the
# integral as the level rises and regularly flip the batch marginal negative,
# which the caller turns into -Inf (objective Inf, singular Wald Hessian, no
# recovery). The rule is now centered on the EB mode.
@testset "GHQuadrature is adaptive (issue #98)" begin
    ri_model = @Model begin
        @fixedEffects begin
            a = RealNumber(2.0)
            b = RealNumber(-0.5)
            σ = RealNumber(0.3, scale = :log)
            Ω = RealPSDMatrix([0.4 0.15; 0.15 0.25], scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @formulas begin
            mu = (a + η[1]) + (b + η[2]) * t
            y ~ Normal(mu, σ)
        end
    end

    ts = collect(range(0.0, 2.0; length = 8))
    function _ri_df(nid)
        rng = Xoshiro(1)
        Ω = [0.4 0.15; 0.15 0.25]
        ID = String[]
        T = Float64[]
        Y = Float64[]
        for i in 1:nid
            e = rand(rng, MvNormal(zeros(2), Ω))
            for tt in ts
                push!(ID, "s$i")
                push!(T, tt)
                push!(Y, (2.0 + e[1]) + (-0.5 + e[2]) * tt + 0.3 * randn(rng))
            end
        end
        return DataFrame(ID = ID, t = T, y = Y)
    end

    @testset "batch marginal matches the exact linear-Gaussian value" begin
        dm = DataModel(ri_model, _ri_df(6); primary_id = :ID, time_col = :t)
        fe = NoLimits.get_fixed(NoLimits.get_model(dm))
        θ = NoLimits.get_θ0_untransformed(fe)
        θ_re = NoLimits._symmetrize_psd_params(θ, fe)
        _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
        cache = NoLimits.build_ll_cache(dm; force_saveat = true)
        cache = cache isa AbstractVector ? cache[1] : cache

        # y_i ~ N(a .+ b .* t, σ²I + Z Ω Z') for this model, so the marginal is exact.
        Z = hcat(ones(length(ts)), ts)
        V = Symmetric(
            0.3^2 * Matrix(I, length(ts), length(ts)) +
                Z * [0.4 0.15; 0.15 0.25] * Z'
        )
        rows = NoLimits.get_row_groups(dm).obs_rows
        for bi in 1:3
            inds = NoLimits.get_inds(infos[bi])
            @test length(inds) == 1
            y = NoLimits.get_df(dm).y[rows[only(inds)]]
            exact = logpdf(MvNormal(2.0 .- 0.5 .* ts, V), Vector{Float64}(y))
            for level in (3, 5)
                bll = NoLimits._ghq_batch_ll(dm, infos[bi], θ_re, cc, cache, level)
                @test isfinite(bll)
                @test isapprox(bll, exact; rtol = 1.0e-5)
            end
        end
        # The prior-centered level-2 sum of batch 1 is negative: `fallback = false` (used by
        # the post-fit rule check, #424) reports it instead of using the level-1 rule.
        m1 = NoLimits.build_re_measure_from_batch(infos[1], θ_re, cc, dm, cache)
        sg2 = NoLimits.get_sparse_grid(2, 2)
        @test NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, m1, sg2, cc, cache; fallback = false) == -Inf
        @test NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, m1, sg2, cc, cache) ≈
            NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, m1, NoLimits.get_sparse_grid(2, 1), cc, cache)
        # the mode-centered rule of an MvNormal random effect does not allocate per node: only
        # the per-node result vector may grow (#515; before: 168 B per node)
        mc = NoLimits._ghq_adaptive_measure(dm, infos[1], θ_re, cc, cache, m1, nothing)
        @test mc isa NoLimits.CenteredREMeasure
        sl, sh = NoLimits.get_sparse_grid(2, 3), NoLimits.get_sparse_grid(2, 5)
        kern(sg) = NoLimits.batch_loglik_ghq(dm, infos[1], θ_re, mc, sg, cc, cache)
        kern(sl), kern(sh)
        dn = size(sh.nodes, 2) - size(sl.nodes, 2)
        @test @allocated(kern(sh)) - @allocated(kern(sl)) <= 16 * dn
    end

    # dev-API centering primitives with a vector random effect (both components paired,
    # correlated Ω: matrix D and a coupled solve), reusing this model
    @testset "EM centering primitives: vector random effect" begin
        df = _ri_df(6)
        dm = DataModel(ri_model, df; primary_id = :ID, time_col = :t)
        θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(ri_model))
        pr = NoLimits.em_centering_pairs(dm)
        @test pr == [(fe = :a, re = :η, k = 1, mode = :add), (fe = :b, re = :η, k = 2, mode = :add)]
        mc = NoLimits.MCEM(; maxiters = 2, progress = false)
        dr, st = deepcopy(NoLimits.mcem_e_step(dm, θ, mc, nothing; rng = Xoshiro(2)))
        sums = NoLimits.em_centering_sums(dm, θ, dr, pr)
        @test size(sums.η.D) == (2, 2) && sums.η.D[1, 2] != 0
        # two sites (s1-s3, s4-s6) add up to the pooled sums
        _, bis, _ = NoLimits.build_re_batch_infos(dm, NamedTuple())
        site(ids) = NoLimits.em_centering_sums(
            DataModel(ri_model, df[in(["s$i" for i in ids]).(df.ID), :]; primary_id = :ID, time_col = :t), θ,
            [dr[findfirst(b -> NoLimits.get_batch_individuals(b) == [i], bis)] for i in ids], pr
        )
        sa, sb = site(1:3), site(4:6)
        @test sa.η.N .+ sb.η.N ≈ sums.η.N rtol = 1.0e-10
        @test sa.η.D .+ sb.η.D ≈ sums.η.D rtol = 1.0e-10
        # one step equals `_mcem_center!` on copies of the same state
        smp, lp = deepcopy(st.samples_by_batch), deepcopy(st.last_params)
        θm = NoLimits._mcem_center!(pr, θ, dm, st.batch_infos, smp, nothing, st.proposal_blocks, lp, st.const_cache, st.cache1, st.re_names)
        step = NoLimits.em_centering_step(pr, θ, sums)
        @test step.shifts.a != 0 && step.shifts.b != 0
        @test [step.shifts.a, step.shifts.b] ≈ sums.η.D \ sums.η.N rtol = 1.0e-12
        @test [step.θ.a, step.θ.b] ≈ [θm.a, θm.b] rtol = 1.0e-10
        NoLimits.em_center!(dr, st, pr, step.shifts)
        for bi in eachindex(dr)
            @test NoLimits.get_draws(dr[bi]) ≈ smp[bi] rtol = 1.0e-10
        end
        # γ = 1 reaches the optimum along the ridge
        δ0 = NoLimits.em_centering_step(pr, step.θ, NoLimits.em_centering_sums(dm, step.θ, dr, pr)).shifts
        @test abs(δ0.a) < 1.0e-10 && abs(δ0.b) < 1.0e-10
    end

    @testset "fit recovers what Laplace recovers, with a finite objective" begin
        dm = DataModel(ri_model, _ri_df(30); primary_id = :ID, time_col = :t)
        θ0 = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(ri_model))
        θ0 = ComponentArray(copy(θ0), getaxes(θ0))
        θ0.a = 1.0
        θ0.b = 0.0
        θ0.σ = 1.0
        θ0.Ω = [1.0 0.0; 0.0 1.0]
        kw = (; theta_0_untransformed = θ0, serialization = NoLimits.EnsembleSerial())
        res_l = fit_model(dm, NoLimits.Laplace(); kw...)
        res_g = fit_model(dm, NoLimits.GHQuadrature(level = 5); kw...)

        @test isfinite(get_objective(res_g))
        # qualified: MCMCChains also exports get_params, ambiguous when batched
        p_l = NoLimits.get_params(res_l; scale = :untransformed)
        p_g = NoLimits.get_params(res_g; scale = :untransformed)
        # This model is linear-Gaussian, so Laplace is exact and adaptive
        # quadrature must reproduce it at any level.
        @test isapprox(p_g.σ, p_l.σ; rtol = 0.02)
        @test isapprox(p_g.Ω, p_l.Ω; rtol = 0.15)
        @test isapprox(get_objective(res_g), get_objective(res_l); rtol = 1.0e-4)
    end
end

# b = μ + ω z is rounded to μ for ω = 1e-17, so its prior has to come from the exact node. Before, each
# individual added 0.8 (level 3) or 1.1 (level 5) to the log-likelihood.
@testset "sd of a random effect below the rounding of its mean" begin
    model = @Model begin
        @fixedEffects begin
            μ = RealNumber(2.0)
            ω = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            b = RandomEffect(Normal(μ, ω); column = :ID)
            u = RandomEffect(TDist(4.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(b * t + u, 0.5)
        end
    end
    ts = [0.5, 1.0, 2.0]
    y = [1.2, 1.7, 4.3]
    df = DataFrame(ID = fill("s1", 3), t = ts, y = y)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_ll_cache(dm; force_saveat = true)
    cache = cache isa AbstractVector ? cache[1] : cache
    ax = getaxes(ComponentArray(μ = 2.0, ω = 0.3))
    us = -60:0.01:60
    exact(μ) = log(sum(pdf(TDist(4.0), u) * prod(pdf.(Normal.(μ .* ts .+ u, 0.5), y)) for u in us) * step(us))
    for ω in (1.0e-6, 1.0e-12, 1.0e-15, 1.0e-17), level in (3, 5)
        ll(μ) = NoLimits._ghq_batch_ll(dm, infos[1], ComponentArray([μ, ω], ax), cc, cache, level)
        @test ll(2.0) ≈ exact(2.0) atol = 1.0e-4
        @test ForwardDiff.derivative(ll, 2.0) ≈ ForwardDiff.derivative(exact, 2.0) atol = 1.0e-4
    end

    # A slope in small units with a diagonal covariance, beside an effect with a bounded support:
    # 1e-12 was added to its variance.
    mv = @Model model begin
        @randomEffects begin
            b = RandomEffect(MvNormal([μ], Diagonal([ω^2])); column = :ID)
            u = RandomEffect(Gamma(2.0, 0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(b[1] * t + u, 0.5)
        end
    end
    dmv = DataModel(mv, DataFrame(ID = df.ID, t = 1.0e6 .* ts, y = y .+ 0.8); primary_id = :ID, time_col = :t)
    lv(ω) = NoLimits.ghq_marginal(dmv, ComponentArray([2.0e-6, ω], ax); level = 7)
    exv(ω) = log(0.01 * sum(pdf(Gamma(2.0, 0.5), u) * pdf(MvNormal(2.0 .* ts .+ u, 0.25I + (1.0e6 * ω)^2 .* ts .* ts'), y .+ 0.8) for u in 0.005:0.01:20))
    @test lv(3.0e-7) ≈ exv(3.0e-7) atol = 1.0e-3
    @test 1.0e-6 * ForwardDiff.derivative(lv, 3.0e-7) ≈ 1.0e-6 * ForwardDiff.derivative(exv, 3.0e-7) atol = 1.0e-3
    @test NoLimits._lower_chol_from_cov(MvNormal(Diagonal([1.0e-14, 4.0])).Σ) ≈ Diagonal([1.0e-7, 2.0]) rtol = 1.0e-12
    @test isfinite(ForwardDiff.derivative(s -> NoLimits._lower_chol_from_cov(Diagonal([s^2, 1.0]))[1, 1], 0.0))
end

# Eight random effects per individual: the level-2 Smolyak rule puts weight -7 on the
# mode. On a linear-Gaussian model the whitened integrand is constant, so adaptive GHQ
# must still return the exact marginal at every level.
@testset "AGHQ is exact for a linear-Gaussian model with 8 random effects" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(8), Diagonal(fill(0.25, 8))); column = :ID)
        end
        @formulas begin
            mu = a + η[1] + η[2] * t + η[3] * t^2 + η[4] * t^3 + η[5] * t^4 +
                η[6] * t^5 + η[7] * t^6 + η[8] * t^7
            y ~ Normal(mu, σ)
        end
    end
    ts = collect(range(-1.0, 1.0; length = 12))
    rng = Xoshiro(3)
    df = DataFrame(ID = fill("s1", 12), t = ts, y = 1.0 .+ 0.6 .* randn(rng, 12))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    θ = NoLimits._symmetrize_psd_params(NoLimits.get_θ0_untransformed(fe), fe)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_ll_cache(dm; force_saveat = true)
    cache = cache isa AbstractVector ? cache[1] : cache
    Z = hcat([ts .^ k for k in 0:7]...)
    exact = logpdf(MvNormal(ones(12), Symmetric(0.3^2 * I + 0.25 * Z * Z')), df.y)
    for level in 1:3
        @test isapprox(
            NoLimits._ghq_batch_ll(dm, infos[1], θ, cc, cache, level), exact; atol = 1.0e-8
        )
    end
    # Post-fit rule check (#424): an exact rule agrees with the finer one, no warning.
    rc = @test_logs min_level = Base.CoreLogging.Warn NoLimits._ghq_rule_check(
        dm, infos, θ, cc, cache, 1, Any[nothing]
    )
    @test rc.rule_check.finer_level == 3
    @test rc.rule_check.loglikelihood ≈ exact atol = 1.0e-8
    @test rc.rule_check.loglikelihood_finer ≈ exact atol = 1.0e-8
    @test isempty(rc.rule_check.fallback_batches)
    # The full grid is used up to 2000 nodes in a fit and up to 10 000 in `get_marginal_likelihood`.
    @test NoLimits._batch_grid_bound(dm, infos[1], NoLimits._GHQTensorLevel(3)) < 2000
    @test NoLimits._batch_grid_bound(dm, infos[1], NoLimits._QuadTensorLevel(3)) == 3^8
    @test fieldnames(NoLimits._GHQTensorLevel) == (:level,)     # as in the fits saved by v0.4.0
    # The level-5 rule for 8 REs exceeds the node limit: the skipped check is reported (#594).
    @test NoLimits._batch_grid_bound(dm, infos[1], 5) > NoLimits._GHQ_AUTO_MAX_NODES
    rc3 = @test_logs (:warn, r"rule check was skipped") NoLimits._ghq_rule_check(
        dm, infos, θ, cc, cache, 3, Any[nothing]
    )
    @test isnan(rc3.rule_check.loglikelihood_finer)
    # Monte Carlo: the default chain covers the posterior, a chain that does not is reported.
    mc(θ; kw...) = NoLimits.get_marginal_likelihood(
        dm, NoLimits.build_fit_result(dm, GHQuadrature(), θ; kind = :ghquadrature, objective = 0.0);
        mc_integrator = NoLimits.MCIntegrator(; kw...)
    )
    @test mc(θ) ≈ exact atol = 0.5
    θ_narrow = ComponentArray(a = 1.0, σ = 0.03)
    @test_logs (:warn, r"effective sample size") match_mode = :any mc(θ_narrow; n_warmup = 50)
    @test_logs (:warn, r"effective sample size") match_mode = :any mc(θ_narrow; mode = :prior)
end

# Issue #151: on ill-conditioned batches the adaptive rule was rejected by the
# *Laplace* admissibility test (λmin > 1e-8·λmax), which sent those batches back to
# the prior-centered rule of #98; its signed sum turns negative, the batch marginal
# becomes -Inf and the whole objective +Inf. That cliff amplified the 1e-16
# reduction-order noise of a threaded/permuted run into an O(1) objective gap.
@testset "GHQuadrature is order-invariant on ill-conditioned data (issue #151)" begin
    ill_model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.0)
            σ = RealNumber(0.5, scale = :log)
            Ω = RealPSDMatrix([0.3 0.0; 0.0 0.3], scale = :cholesky)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @formulas begin
            mu = (a + η[1]) + (b + η[2]) * t
            y ~ Normal(mu, σ)
        end
    end

    # Mimics stress model M18: times over 1e-3..5e3, |y| over ~4 orders, 1-obs ids
    # alongside one heavily observed id, Ω eigenvalues 0.25 vs 1e-6.
    Ω_true = [0.25 2.0e-4; 2.0e-4 1.0e-6]
    function _ill_df()
        rng = Xoshiro(151)
        L = cholesky(Symmetric(Ω_true)).L
        rows = NamedTuple[]
        function add!(id, n)
            η = L * randn(rng, 2)
            for _ in 1:n
                t = 10.0^(rand(rng) * (log10(5000.0) + 3.0) - 3.0)
                μ = (5.0 + η[1]) + (-0.002 + η[2]) * t
                push!(rows, (; ID = id, t = t, y = μ + 0.3 * randn(rng)))
            end
        end
        add!("id_01", 40)
        for i in 2:9
            add!("id_" * lpad(string(i), 2, '0'), 1)
        end
        for i in 10:24
            add!("id_" * lpad(string(i), 2, '0'), 8)
        end
        df = DataFrame(rows)
        return df[randperm(Xoshiro(3), nrow(df)), :]
    end

    df = _ill_df()
    method = NoLimits.GHQuadrature(level = 3)

    @testset "ill-conditioned but definite -H keeps the adaptive rule" begin
        # One observation at a large time: -H = inv(Ω) + (1/σ²)[1 t; t t²] is positive
        # definite but has condition number ≫ 1e8, which the Laplace test rejects.
        df1 = DataFrame(ID = ["a"], t = [5000.0], y = [-5.0])
        dm1 = DataModel(ill_model, df1; primary_id = :ID, time_col = :t)
        θ0 = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm1)))
        θ = ComponentArray(copy(θ0), getaxes(θ0))
        θ.σ = 0.3
        θ.Ω = [4.0 0.0; 0.0 4.0]
        θ_re = NoLimits.symmetrize_psd_parameters(
            θ, NoLimits.get_fixed(NoLimits.get_model(dm1))
        )
        _, infos, cc = NoLimits.build_re_batch_infos(dm1, NamedTuple())
        cache = NoLimits.build_likelihood_cache(dm1; force_saveat = true)
        bstars = NoLimits.empirical_bayes(dm1, θ; rng = Xoshiro(2))
        H = NoLimits._laplace_hessian_b(
            dm1, infos[1], θ_re,
            Vector{Float64}(bstars[1]), cc, cache, nothing, 1
        )
        # Admissible since #157 too: it factorizes without jitter. The old relative test
        # (λmin > 1e-8·λmax) rejected it, which is what forced the fallback below.
        @test NoLimits.negH_definite_without_jitter(H)
        rm = NoLimits.build_centered_re_measure(
            bstars[1], infos[1], 1, θ_re, cc, dm1, cache
        )
        @test rm !== nothing
        @test isapprox(rm.S' * (-H) * rm.S, I(2); rtol = 1.0e-6, atol = 1.0e-6)
        @test isfinite(NoLimits._ghq_batch_ll(dm1, infos[1], θ_re, cc, cache, 3, bstars[1]))
    end

    @testset "serial == threaded" begin
        if Threads.nthreads() < 2
            @info "skipped: needs Threads.nthreads() > 1"
            @test true
            return
        end
        dm_s = DataModel(
            ill_model, df; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleSerial()
        )
        dm_t = DataModel(
            ill_model, df; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleThreads()
        )
        o_s = get_objective(
            fit_model(
                dm_s, method; serialization = NoLimits.EnsembleSerial()
            )
        )
        o_t = get_objective(
            fit_model(
                dm_t, method; serialization = NoLimits.EnsembleThreads()
            )
        )
        @test isfinite(o_s)
        @test isapprox(o_s, o_t; rtol = 1.0e-6)
    end

    @testset "permuting and relabelling individuals" begin
        dm = DataModel(
            ill_model, df; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleSerial()
        )
        ids = unique(df.ID)
        perm = randperm(Xoshiro(7), length(ids))
        relabel = Dict(
            ids[i] => "z" * lpad(string(perm[i]), 3, '0')
                for i in eachindex(ids)
        )
        df2 = copy(df)
        df2.ID = [relabel[i] for i in df.ID]
        df2 = df2[sortperm(df2.ID), :]
        dm2 = DataModel(
            ill_model, df2; primary_id = :ID, time_col = :t,
            serialization = NoLimits.EnsembleSerial()
        )
        kw = (; serialization = NoLimits.EnsembleSerial())
        res_a = fit_model(dm, method; kw...)
        res_b = fit_model(dm2, method; kw...)
        oa = get_objective(res_a)
        ob = get_objective(res_b)
        @test isfinite(oa)
        @test abs(oa - ob) <= 1.0e-8 * max(abs(oa), 1.0)
        # qualified: MCMCChains also exports get_params, ambiguous when batched
        pa = NoLimits.get_params(res_a; scale = :untransformed)
        pb = NoLimits.get_params(res_b; scale = :untransformed)
        @test maximum(abs.(collect(pa) .- collect(pb))) <= 1.0e-6
    end
end

# `scale_fallback`: with y ≫ a, log f of y ~ Normal(a exp(η), σ) is convex in η near 0, so -H
# there is not definite. The fallback scales must be differentiated as built.
const _GHQ_EXP_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.1, scale = :log)
        ω = RealNumber(1.0, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Normal(0.0, ω); column = :ID)
    end
    @formulas begin
        y ~ Normal(a * exp(η), σ)
    end
end

@testset "GHQuadrature scale_fallback when -H is not definite" begin
    dm = DataModel(
        _GHQ_EXP_MODEL, DataFrame(ID = [1, 1], t = [1.0, 2.0], y = [10.0, 9.0]);
        primary_id = :ID, time_col = :t
    )
    fe = NoLimits.get_fixed(NoLimits.get_model(dm))
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    info = infos[1]
    cache = NoLimits.build_ll_cache(dm; force_saveat = true)
    θ0 = NoLimits.get_θ0_untransformed(fe)
    θt0 = NoLimits.get_transform(fe)(θ0)
    itr = NoLimits.get_inverse_transform(fe)
    θu_of(x) = NoLimits._symmetrize_psd_params(itr(ComponentArray(x, getaxes(θt0))), fe)
    x0 = collect(θt0)
    b = [0.5]
    F = NoLimits._LaplaceLogfBatch(dm, info, θ0, cc, cache)
    @test only(ForwardDiff.hessian(F, b)) > 0
    sc(; kw...) = NoLimits._ghq_scale_kwargs(GHQuadrature(; kw...))
    @test sc() == NamedTuple()
    @test_throws ArgumentError GHQuadrature(scale_fallback = :bogus)
    val(x, s) = NoLimits._ghq_batch_ll(dm, info, θu_of(x), cc, cache, 3, b; scale = s)
    # `:prior` is the prior-centered rule; `:jitter` with the default ladder reaches no definite
    # matrix and scales by the prior covariance at b instead, which is a different rule.
    @test val(x0, sc(scale_fallback = :prior)) == val(x0, NamedTuple())
    @test isfinite(val(x0, sc(scale_fallback = :jitter)))
    @test val(x0, sc(scale_fallback = :jitter)) != val(x0, NamedTuple())
    cases = (
        sc(scale_fallback = :jitter),                       # prior covariance
        sc(scale_fallback = :jitter, jitter = 1.0),         # fixed jitter
        sc(scale_fallback = :jitter, jitter_scale = 2.0),   # adaptive jitter, depends on θ
        sc(scale_fallback = :gauss_newton),
    )
    for s in cases
        g = ForwardDiff.gradient(x -> val(x, s), x0)
        gfd = FiniteDifferences.grad(central_fdm(5, 1), x -> val(x, s), x0)[1]
        @test isapprox(g, gfd; rtol = 1.0e-6)
    end
    Hs = ForwardDiff.hessian(x -> val(x, cases[4]), x0)
    @test isapprox(Hs, Hs'; rtol = 1.0e-6, atol = 1.0e-8)

    # At the mode -H is definite, so the fallback construction gives the default rule, and
    # its lift of the mode (dx/dθ = (-H)⁻¹ ∂θ∇F) the default gradient.
    function at_mode(x, kind)
        θu = θu_of(x)
        bs = NoLimits._ghq_bstar_batch(dm, info, NoLimits._laplace_floatize(θu), cc, cache)
        prior = NoLimits.build_re_measure_from_batch(info, θu, cc, dm, cache)
        m = NoLimits._ghq_fallback_measure(dm, info, θu, cc, cache, prior, bs, sc(scale_fallback = kind))
        return NoLimits._ghq_measure_ll(dm, info, θu, m, NoLimits._ghq_grid(m, dm, info, 3), cc, cache, true)
    end
    vdef(x) = NoLimits._ghq_batch_ll(dm, info, θu_of(x), cc, cache, 3)
    @test at_mode(x0, :jitter) ≈ vdef(x0) rtol = 1.0e-10
    @test isapprox(
        ForwardDiff.gradient(x -> at_mode(x, :jitter), x0), ForwardDiff.gradient(vdef, x0);
        rtol = 1.0e-6
    )
    g = ForwardDiff.gradient(x -> at_mode(x, :gauss_newton), x0)
    @test isapprox(g, FiniteDifferences.grad(central_fdm(5, 1), x -> at_mode(x, :gauss_newton), x0)[1]; rtol = 1.0e-6)
end

# With y = 4 exp(1.5), σ = √2 exp(1.5) and a = ω = 1 the first three derivatives of the log
# density vanish at η = 1.5; with a slightly larger σ, (-H)^(-1/2) at the mode is about 50 prior SDs.
@testset "get_marginal_likelihood at a mode without curvature" begin
    y = 4 * exp(1.5)
    dm = DataModel(_GHQ_EXP_MODEL, DataFrame(ID = [1], t = [1.0], y = [y]); primary_id = :ID, time_col = :t)
    θ = ComponentArray(a = 1.0, σ = sqrt(2) * exp(1.5) * (1 + 1.0e-6), ω = 1.0)
    res = NoLimits.build_fit_result(dm, GHQuadrature(), θ; kind = :ghquadrature, objective = 0.0)
    h = 1.0e-3
    exact = log(h * sum(η -> pdf(Normal(exp(η), θ.σ), y) * pdf(Normal(0.0, θ.ω), η), -10.0:h:10.0))
    @test NoLimits.get_marginal_likelihood(dm, res) ≈ exact atol = 1.0e-2
    # A NaN curvature gives no rule; `get_marginal_likelihood` halved the NaN scale for ever.
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    @test NoLimits.build_centered_re_measure(
        [1.5], infos[1], 1, θ, cc, dm, build_ll_cache(dm); H_star = fill(NaN, 1, 1)
    ) === nothing
end

# #176: adaptive centering is skipped when a crossed batch is not purely Gaussian, and the
# prior-centered Smolyak rule's signed weights used to turn the batch marginal negative at
# level >= 2 - reported as an Inf objective for the whole fit.
@testset "mixed Gaussian/non-Gaussian crossed batch stays finite" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            ω_id = RealNumber(0.5, scale = :log)
            α = RealNumber(2.0, scale = :log)
            β = RealNumber(2.0, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, ω_id); column = :ID)
            η_site = RandomEffect(Beta(α, β); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η_id + (η_site - 0.5), σ)
        end
    end
    rng = Xoshiro(42)
    df = DataFrame(
        ID = repeat(1:6, inner = 2), SITE = repeat(1:6, inner = 2),
        t = repeat([0.0, 1.0], 6), y = rand(rng, 12) .+ 0.5
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(
        dm, GHQuadrature(level = 3, optim_kwargs = (maxiters = 5,));
        rng = Xoshiro(42)
    )
    @test isfinite(get_objective(res))
    rc = get_notes(res).rule_check
    @test rc.level == 3 && rc.finer_level == 5
    @test isfinite(rc.loglikelihood) && isfinite(rc.loglikelihood_finer)
    @test rc.fallback_batches == Int[]
    # 2-D non-Gaussian batch, unconverged rule: AD still matches FD of the objective (#424).
    θ̂ = NoLimits.get_params(res; scale = :untransformed)
    fv = v -> NoLimits.ghq_marginal(dm, ComponentArray(v, getaxes(θ̂)); level = 3)
    v = collect(θ̂)
    @test ForwardDiff.gradient(fv, v) ≈
        FiniteDifferences.grad(central_fdm(5, 1), fv, v)[1] rtol = 1.0e-5 atol = 1.0e-7
end

@testset "Transports for one-sided shifted supports (#249 NL-05)" begin
    # Pareto has support (θ, ∞) with θ ≠ 0, and GEV with ξ < 0 has support (-∞, μ - σ/ξ).
    # Both used to pass prevalidation and then fail with "unsupported support".
    m_par = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Pareto(3.0, 3.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    m_gev = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(GeneralizedExtremeValue(0.0, 1.0, -0.5); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    rng = Xoshiro(4)
    for (m, ηs) in (
            (m_par, rand(rng, Pareto(3.0, 3.0), 6)),
            (m_gev, rand(rng, GeneralizedExtremeValue(0.0, 1.0, -0.5), 6)),
        )
        df = DataFrame(
            ID = repeat(1:6, inner = 3), t = repeat(0.0:2.0, 6),
            y = 0.5 .+ repeat(ηs, inner = 3) .+ 0.3 .* randn(rng, 18)
        )
        dm = DataModel(m, df; primary_id = :ID, time_col = :t)
        res = fit_model(dm, NoLimits.GHQuadrature(; level = 1, optim_kwargs = (maxiters = 2,)))
        @test isfinite(NoLimits.get_objective(res))
        @test NoLimits.get_objective(res) < 1.0e6
    end
end

# ============================================================
# Issue #286: ℝ-supported non-Gaussian REs must get the adaptive (mode-centered)
# rule; on the prior-centered rule the estimate drifts *away* with the level.
# ============================================================

const _GHQ_GAMMA_DECAY_MODEL = @Model begin
    @fixedEffects begin
        a = RealNumber(2.0, scale = :log)
        b = RealNumber(1.0, scale = :log)
        σ = RealNumber(0.3, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        η = RandomEffect(Gamma(a, b); column = :ID)
    end
    @formulas begin
        y ~ Normal(η * exp(-0.3 * t), σ)
    end
end

@testset "gradient with an estimated scale of a shifted random effect (#620)" begin
    ts, y = [0.5, 1.0, 2.0], [1.9, 1.4, 1.1]
    df = DataFrame(ID = "s1", t = ts, y = y)
    θ0 = ComponentArray(a = 2.5, b = 0.6, σ = 0.3)
    marginal(m) = (
        dm = DataModel(m, df; primary_id = :ID, time_col = :t);
        x -> NoLimits.ghq_marginal(dm, ComponentArray(x, getaxes(θ0)); level = 31)
    )
    # log ∫ p(x) p(y | η = c + b x) dx, trapezoidal rule in log(x) or asinh(x)
    function exact(θ, d, c; n = 4000)
        a, b, σ = θ
        D = d(a)
        line = D isa TDist
        lo, hi = line ? (-9.0, 9.0) : (-16.0, 5.0)
        v = map(range(lo, hi; length = n + 1)) do r
            x = line ? sinh(r) : exp(r)
            logpdf(D, x) + (line ? log(cosh(r)) : r) +
                sum(logpdf.(Normal.((c + b * x) .* exp.(-0.3 .* ts), σ), y))
        end
        return maximum(v) + log(sum(exp.(v .- maximum(v))) * (hi - lo) / n)
    end
    shifted = @Model _GHQ_GAMMA_DECAY_MODEL begin
        @randomEffects begin
            η = RandomEffect(0.2 + b * Gamma(a, 1.0); column = :ID)
        end
    end
    line = @Model _GHQ_GAMMA_DECAY_MODEL begin
        @randomEffects begin
            η = RandomEffect(1.5 + b * TDist(2 * a); column = :ID)
        end
    end
    x0 = collect(θ0)
    for (m, d, c) in ((shifted, a -> Gamma(a, 1.0), 0.2), (line, a -> TDist(2 * a), 1.5))
        f = marginal(m)
        g = ForwardDiff.gradient(f, x0)
        @test f(x0) ≈ exact(x0, d, c) atol = 1.0e-5
        @test g ≈ ForwardDiff.gradient(x -> exact(x, d, c), x0) rtol = 1.0e-4
        @test g ≈ FiniteDifferences.grad(central_fdm(5, 1), f, x0)[1] rtol = 1.0e-6
    end
    @test NoLimits._re_unbounded(1.5 + ForwardDiff.Dual(0.6, 1.0) * TDist(5.0), nothing)
end

@testset "a random effect with an upper support edge equals its mirrored model (#619, #620)" begin
    df = DataFrame(ID = repeat(1:8, inner = 4), t = repeat([0.5, 1.0, 1.5, 2.0], 8), y = 0.0)
    q = 0.2 .+ 0.5 .* [0.4, 1.1, 1.9, 2.4, 2.8, 3.7, 5.2, 12.0]
    df.y = q[df.ID] .* exp.(-0.3 .* df.t) .+ 0.2 .* sin.(7.0 .* eachindex(df.t))
    θ0 = ComponentArray(a = 2.0, b = 0.6, σ = 0.15)
    x0 = collect(θ0)
    lower = @Model _GHQ_GAMMA_DECAY_MODEL begin
        @randomEffects begin
            η = RandomEffect(-0.1 + b * Gamma(a, 1.0); column = :ID)
        end
    end
    upper = @Model _GHQ_GAMMA_DECAY_MODEL begin
        @randomEffects begin
            η = RandomEffect(-b * Gamma(a, 1.0) + 0.1; column = :ID)
        end
        @formulas begin
            y ~ Normal(-η * exp(-0.3 * t), σ)
        end
    end
    dms = map(m -> DataModel(m, df; primary_id = :ID, time_col = :t), (lower, upper))
    for level in (5, 15)
        fl, fu = map(dm -> (x -> NoLimits.ghq_marginal(dm, ComponentArray(x, getaxes(θ0)); level = level)), dms)
        @test fu(x0) ≈ fl(x0) rtol = 1.0e-8
        g = ForwardDiff.gradient(fu, x0)
        @test g ≈ ForwardDiff.gradient(fl, x0) rtol = 1.0e-6
        level == 5 && @test g ≈ FiniteDifferences.grad(central_fdm(5, 1), fu, x0)[1] rtol = 1.0e-6
    end
    rl, ru = map(dm -> fit_model(dm, GHQuadrature(level = 5)), dms)
    @test NoLimits.get_objective(ru) ≈ NoLimits.get_objective(rl) atol = 1.0e-4
    @test NoLimits.get_converged(ru) == NoLimits.get_converged(rl)

    # the warning for a rule that is not centered at the mode
    @test_logs (:warn, r"ghq_marginal: the quadrature rule of 2 batch") NoLimits._ghq_warn_prior_rule("ghq_marginal", 2)
    @test_logs NoLimits._ghq_warn_prior_rule("ghq_marginal", 0)
    # individual 8 is far in the tail of this prior, individual 2 (near 1) is not
    _, infos, cc = NoLimits._build_re_chart_batch_infos(dms[2], NamedTuple())
    llc = NoLimits.build_ll_cache(dms[2]; force_saveat = true)
    function misses(id)
        info = only(filter(x -> NoLimits.get_inds(x) == [id], infos))
        return NoLimits._ghq_misses_mode(dms[2], info, θ0, cc, llc, nothing, NamedTuple())
    end
    @test misses(8)
    @test !misses(2)
end

@testset "node map for Gamma, Weibull and Beta random effects (#617)" begin
    # The map is a change of variables for any center and scale: the prior integrates to 1.
    function total(d, û, A, T; level = 25)
        e = NoLimits._power_edge(d)
        base = NoLimits.CompositeRE{Float64}(
            (z -> [T(z[1])], z -> [0.3 + 0.5 * z[1]]), (NoLimits._EdgeCorrection(e), nothing),
            (1:1, 2:2), 2, true, false, (e, nothing)
        )
        C = cholesky(Symmetric(inv(A)))
        m = NoLimits.AdaptiveTransportRE(base, û, C.L, logdet(C.L), 2)
        # an integrand that levels off above its mode in the first coordinate
        F = u -> -(A[1, 1] * min(u[1] - û[1], 0.5)^2 + A[2, 2] * (u[2] - û[2])^2) / 2
        pm = NoLimits._power_edge_measure(m, F)
        @test pm isa NoLimits.PowerEdgeRE
        z = [0.8, -1.1]
        h = 1.0e-5
        U(z) = NoLimits._power_edge_point!(zeros(5), pm, z)[1:2]
        J = hcat([(U(z .+ h .* v) .- U(z .- h .* v)) ./ 2h for v in ([1.0, 0.0], [0.0, 1.0])]...)
        @test NoLimits.transform(pm, z) ≈ [T(U(z)[1]), 0.3 + 0.5 * U(z)[2]]
        @test NoLimits._power_edge_point!(zeros(5), pm, z)[3] ≈ log(abs(det(J))) atol = 1.0e-6
        g = NoLimits.get_sparse_grid(2, level, [1])
        @test NoLimits._power_edge_checked(pm, g) === pm    # one minimum at every node (#631)
        return sum(g.signs .* exp.(g.logweights .+ [NoLimits.logcorrection(pm, c) for c in eachcol(g.nodes)]))
    end
    for (d, T, û1) in (
            (Gamma(0.5, 0.8), exp, log(0.4)), (Gamma(3.0, 0.8), exp, log(2.4)), (Exponential(0.7), exp, log(0.7)),
            (Weibull(0.6, 0.8), exp, log(0.8)), (Weibull(2.0, 0.8), exp, log(0.8)),
            (Beta(0.5, 2.0), s -> 1 / (1 + exp(-s)), log(0.25)),
            (-0.6 * Gamma(1.3, 1.0) + 0.4, s -> 0.4 - exp(s), log(0.78)),
            (-2.0 * Beta(0.5, 2.0) + 1.0, s -> -1.0 + 2 / (1 + exp(-s)), log(4.0)),
        )
        e = NoLimits._power_edge(d)
        @test NoLimits._power_logpdf(e, 0.2) ≈ logpdf(d, T(0.2)) + log(abs(ForwardDiff.derivative(T, 0.2)))
        κ = -ForwardDiff.derivative(s -> ForwardDiff.derivative(r -> NoLimits._power_logpdf(e, r), s), û1)
        @test total(d, [û1, 0.0], [κ 0.1; 0.1 1.2], T) ≈ 1 atol = 1.0e-3
    end

    # Two Weibull random effects at small shapes (#631): D of the second coordinate has two
    # minima for the shift λ at a node of the grid, so the batch takes the affine map. The
    # coupling a12 is chosen so that λ lies between the two values ψ takes at its extrema.
    e1, e2 = NoLimits._power_edge(Weibull(0.66, 0.34)), NoLimits._power_edge(Weibull(0.39, 0.67))
    û, P1, a2 = [-1.0, -0.57], 0.3, 0.1
    d1, d2 = NoLimits._EdgeDeviance{Float64}(e1, û[1], P1), NoLimits._EdgeDeviance{Float64}(e2, û[2], a2)
    ψ = NoLimits._deviance_turns(d2)
    @test length(ψ) == 2
    # the closed form against the extrema of ψ = D'/y' at λ = 0 on a dense grid
    ψs = [NoLimits._deviance(d2, 0.0, δ)[2] / NoLimits._edge_shift(d2, δ)[2] for δ in -20.0:1.0e-4:20.0]
    @test [ψs[i] for i in 2:(length(ψs) - 1) if (ψs[i] - ψs[i - 1]) * (ψs[i + 1] - ψs[i]) < 0] ≈ ψ rtol = 1.0e-6
    λ = -sum(ψ) / 2
    # brute force: D' changes sign three times
    dD = [NoLimits._deviance(d2, λ, δ)[2] for δ in -60.0:0.01:60.0]
    @test count(i -> (dD[i] > 0) != (dD[i + 1] > 0), 1:(length(dD) - 1)) == 3
    @test !NoLimits._single_minimum(ψ, λ) && NoLimits._single_minimum(ψ, 0.0)
    g = NoLimits.get_sparse_grid(2, 7, [1, 2])
    a12 = λ / NoLimits._edge_node(d1, 0.0, minimum(g.nodes[1, :]))[3]
    A = [P1 + a12^2 / a2 a12; a12 a2]
    base = NoLimits.CompositeRE{Float64}(
        (z -> [exp(z[1])], z -> [exp(z[1])]), (NoLimits._EdgeCorrection(e1), NoLimits._EdgeCorrection(e2)),
        (1:1, 2:2), 2, true, false, (e1, e2)
    )
    C = cholesky(Symmetric(inv(A)))
    m = NoLimits.AdaptiveTransportRE(base, û, C.L, logdet(C.L), 2)
    pm = NoLimits._power_edge_measure(m, u -> -1.0e6 * sum(abs2, u .- û))   # ν = 0
    @test pm.P ≈ [P1, a2] && pm.C[2, 1] ≈ a12 && all(d -> iszero(d.ν), pm.dev)
    @test NoLimits._power_edge_checked(pm, g) === m
    @test NoLimits._power_edge_checked(pm, NoLimits.get_sparse_grid(2, 1, [1, 2])) === pm   # node 0 only

    # two random effects per individual at the default level against the exact value
    two = @Model _GHQ_GAMMA_DECAY_MODEL begin
        @randomEffects begin
            η = RandomEffect(Gamma(a, b); column = :ID)
            u = RandomEffect(Normal(0.0, 0.4); column = :ID)
        end
        @formulas begin
            y ~ Normal(η * t + u, σ)
        end
    end
    ts = [0.5, 1.0, 1.5]
    function exact(x, y; n = 8000)      # u in closed form, trapezoidal rule in log(η)
        a, b, σ = x
        S = σ^2 * Matrix(I, 3, 3) .+ 0.4^2
        lo, hi = log(b) - 42 / a, log(b) + log(80.0)
        v = map(range(lo, hi; length = n + 1)) do s
            r = y .- exp(s) .* ts
            a * (s - log(b)) - exp(s) / b - NoLimits.loggamma(a) - dot(r, S \ r) / 2 - logdet(S) / 2 - 1.5 * log(2π)
        end
        return maximum(v) + log(sum(exp.(v .- maximum(v))) * (hi - lo) / n)
    end
    for y in ([-0.2, 0.1, -0.5], [0.9, 1.3, 1.1]), a in (0.3, 1.0)
        dm = DataModel(two, DataFrame(ID = "s1", t = ts, y = y); primary_id = :ID, time_col = :t)
        @test [NoLimits._ghq_auto_level(dm, d) for d in 1:5] == [5, 7, 5, 4, 3]
        # :auto: the tensor grid of the 7-point rule, the 25-point rule on the Gamma coordinate
        @test NoLimits._ghq_auto_batch_level(dm, only(NoLimits._build_re_batch_infos(dm, NamedTuple())[2])) ==
            NoLimits._GHQTensorLevel(7)
        x0 = [a, 0.5, 0.5]
        f = x -> NoLimits.ghq_marginal(dm, ComponentArray(a = x[1], b = x[2], σ = x[3]); level = :auto)
        @test f(x0) ≈ exact(x0, y) atol = 0.01      # error before: 0.07 to 0.45
        @test ForwardDiff.gradient(f, x0) ≈ FiniteDifferences.grad(central_fdm(5, 1; max_range = 1.0e-3), f, x0)[1] rtol = 1.0e-5
    end

    # an integer level uses the Smolyak grid, which can be less accurate than Laplace here: one warning per fit
    dm = DataModel(two, DataFrame(ID = "s1", t = ts, y = [0.9, 1.3, 1.1]); primary_id = :ID, time_col = :t)
    for (level, n) in ((3, 1), ([1, 3], 1), (:auto, 0))
        logs, _ = Test.collect_test_logs() do
            fit_model(dm, GHQuadrature(; level, optim_kwargs = (; maxiters = 2)); constants = (; b = 0.5, σ = 0.5))
        end
        @test count(l -> occursin("Use level = :auto", string(l.message)), logs) == n
    end
    edge = NoLimits._has_support_edge
    @test all(edge, (Exponential(), Uniform(), truncated(Normal(); lower = 0.0), MixtureModel([Normal(), Gamma()]), -2.0 * Beta(2.0, 2.0) + 1.0))
    @test !any(edge, (Normal(), TDist(3.0), LogNormal(), MvNormal([1.0 0.0; 0.0 1.0]), MixtureModel([LogNormal(), LogNormal(1.0)])))
    # one random effect per batch: accurate at every level with this node map
    one = DataModel(_GHQ_GAMMA_DECAY_MODEL, DataFrame(ID = "s1", t = ts, y = [0.9, 1.3, 1.1]); primary_id = :ID, time_col = :t)
    @test_logs min_level = Base.CoreLogging.Warn NoLimits._ghq_warn_edge_level(one, NoLimits._build_re_batch_infos(one, NamedTuple())[2], 3)
end

@testset "GHQuadrature leaves the start: EB warm starts only from accepted iterates (#456)" begin
    # Warm starts from a far rejected trial made every backtracked trial near the start
    # fail Armijo; the fit returned the start values with retcode Failure.
    n = 20
    df0 = DataFrame(ID = repeat(1:n, inner = 4), t = repeat([0.0, 1, 2, 4], n), y = 0.0)
    dm0 = DataModel(_GHQ_GAMMA_DECAY_MODEL, df0; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm0; rng = MersenneTwister(5))
    dm = DataModel(_GHQ_GAMMA_DECAY_MODEL, sim; primary_id = :ID, time_col = :t)
    θ0 = ComponentArray(a = 2.0, b = 1.0, σ = 0.3)
    r = fit_model(
        dm, GHQuadrature(optim_kwargs = (; maxiters = 60)); theta_0_untransformed = θ0
    )
    p = NoLimits.get_params(r; scale = :untransformed)
    @test maximum(abs, collect(p) .- collect(θ0)) > 1.0e-3
    @test NoLimits.get_converged(r)
end

@testset "GHQuadrature edge modes of a bounded RE do not warn (#594)" begin
    # Gamma(0.5, b) prior and three subjects with negative data: EB modes on η = 0, where the
    # density is infinite. They are held there and count as converged.
    n = 12
    rng = Xoshiro(2)
    df = DataFrame(ID = repeat(1:n, inner = 4), t = repeat([0.0, 1, 2, 4], n), y = 0.0)
    for i in 1:n
        q = i <= 3 ? 0.0 : rand(rng, Gamma(0.5, 1.0))
        for k in 1:4
            r = 4(i - 1) + k
            df.y[r] = (i <= 3 ? -0.5 : q * exp(-0.3 * df.t[r])) + 0.3 * randn(rng)
        end
    end
    dm = DataModel(_GHQ_GAMMA_DECAY_MODEL, df; primary_id = :ID, time_col = :t)
    res = @test_logs min_level = Base.CoreLogging.Warn fit_model(
        dm, GHQuadrature(level = [3, 5]); constants = (; a = 0.5)
    )
    @test NoLimits.get_random_effects(res).η.η_1[1:3] == fill(NoLimits._edge_inside(0.0, -1), 3)
end

# ── Mini-batching over RE batches (#281) ─────────────────────────────────────

struct _GHQMBRec
    nb::Vector{Int}
    it::Vector{Int}
    rngs::Vector{Any}
end
function (r::_GHQMBRec)(nbatches::Int, iter::Int, rng)
    push!(r.nb, nbatches)
    push!(r.it, iter)
    push!(r.rngs, rng)
    return [1, 2]
end

@testset "GHQuadrature mini-batching (#281)" begin
    dm = fx_re_dm()
    ser = SciMLBase.EnsembleSerial()
    lvl = 2

    # `:all` reproduces the pre-#281 default path exactly.
    r_def = fit_model(
        dm, NoLimits.GHQuadrature(level = lvl, optim_kwargs = (; maxiters = 5));
        serialization = ser
    )
    r_all = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl, optim_kwargs = (; maxiters = 5));
            schedule = :all
        );
        serialization = ser
    )
    @test NoLimits.get_objective(r_def) == NoLimits.get_objective(r_all)
    @test NoLimits.get_params(r_def; scale = :transformed) ==
        NoLimits.get_params(r_all; scale = :transformed)
    # every batch selected + the same LBFGS reproduces the unwrapped fit
    r_full = @test_logs (:warn, r"stochastic") match_mode = :any fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl, optim_kwargs = (; maxiters = 5));
            schedule = 6, optimizer = NoLimits.GHQuadrature().optimizer
        );
        serialization = ser
    )
    @test NoLimits.get_objective(r_full) ≈ NoLimits.get_objective(r_def) rtol = 1.0e-8
    @test NoLimits.get_params(r_full; scale = :transformed) ≈
        NoLimits.get_params(r_def; scale = :transformed) rtol = 1.0e-6

    # One schedule call per optimizer iteration, always with the fit rng.
    rec = _GHQMBRec(Int[], Int[], Any[])
    rng = MersenneTwister(1)
    res_rec = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl); schedule = rec, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 4)
        );
        rng = rng, serialization = ser
    )
    @test rec.it == collect(1:4)
    @test all(==(6), rec.nb)
    @test all(x -> x === rng, rec.rngs)
    @test isfinite(NoLimits.get_objective(res_rec))

    # Integer schedule: runs, finite objective, reproducible for a fixed rng.
    mk() = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        rng = MersenneTwister(7), serialization = ser
    )
    res_a = mk()
    @test isfinite(NoLimits.get_objective(res_a))
    @test NoLimits.get_params(res_a; scale = :transformed) ==
        NoLimits.get_params(mk(); scale = :transformed)

    # The reported objective is the FULL-data one at the fitted parameters, with the
    # penalty added exactly once (unscaled).
    pen = (; a = 100.0)
    res_pen = fit_model(
        dm,
        NoLimits.MiniBatch(
            NoLimits.GHQuadrature(level = lvl); schedule = 2, optimizer = Optimisers.Adam(0.05),
            optim_kwargs = (; maxiters = 3)
        );
        penalty = pen, rng = MersenneTwister(5), serialization = ser
    )
    θhat = NoLimits.get_params(res_pen; scale = :untransformed)
    res_full = fit_model(
        dm,
        NoLimits.GHQuadrature(
            level = lvl, optimizer = Optimisers.Adam(0.0),
            optim_kwargs = (; maxiters = 1)
        );
        penalty = pen, theta_0_untransformed = θhat, serialization = ser
    )
    @test isapprox(
        NoLimits.get_objective(res_pen), NoLimits.get_objective(res_full); rtol = 1.0e-8
    )
end
