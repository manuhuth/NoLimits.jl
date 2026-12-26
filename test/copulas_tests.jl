# Copulas.jl interop (issue #177): SklarDist as random-effect distribution across
# estimators, and as outcome distribution with vector-valued observation cells.
using Test
using NoLimits
using DataFrames
using Distributions
using Copulas
using Random
using Statistics
using ForwardDiff
using FiniteDifferences
using ComponentArrays: ComponentArray, getaxes
import Turing   # MCMC/VI need the Turing extension loaded (#36)

@testset "Copulas.jl interop" begin
    rng = Xoshiro(11)
    n, m = 4, 5
    df_re = DataFrame(
        ID = repeat(1:n, inner = m), t = repeat(0.0:(m - 1), n),
        y = randn(rng, n * m) .+ 1.0
    )

    fx_cop = @Model begin
        @fixedEffects begin
            mu1 = RealNumber(0.2, prior = Normal(0.0, 2.0))
            mu2 = RealNumber(-0.3, prior = Normal(0.0, 2.0))
            s = RealNumber(0.7, scale = :log, prior = LogNormal(0.0, 1.0))
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            D = RandomEffect(
                Copulas.SklarDist(
                    Copulas.ClaytonCopula(2, 3.0),
                    (Normal(mu1, 0.9), Normal(mu2, 0.6))
                ); column = :ID
            )
        end
        @formulas begin
            y ~ Normal(D[1] + 0.5 * D[2], s)
        end
    end
    dm_cop = DataModel(fx_cop, df_re; primary_id = :ID, time_col = :t)

    @testset "extension hooks" begin
        d = Copulas.SklarDist(
            Copulas.ClaytonCopula(2, 3.0),
            (Normal(0.2, 0.9), Normal(-0.3, 0.6))
        )
        @test NoLimits._re_marginals(d) === d.m
        @test NoLimits._re_mean(d) ≈ [0.2, -0.3]
        # LHS starts of a Multistart keep the dependence (Kendall's tau is 0.6)
        x = NoLimits._sample_param(:v, [0.0, 0.0], d, 400, :lhs, Xoshiro(1))
        @test cor(first.(x), last.(x)) > 0.6
    end

    @testset "GHQ marginal loglik matches MC integration" begin
        θ0 = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm_cop)))
        ll7 = NoLimits.ghq_marginal(dm_cop, θ0; level = 7)
        ll9 = NoLimits.ghq_marginal(dm_cop, θ0; level = 9)
        @test isfinite(ll9)
        @test isapprox(ll7, ll9; atol = 0.01)   # quadrature-level stability

        dist_D = Copulas.SklarDist(
            Copulas.ClaytonCopula(2, 3.0),
            (Normal(0.2, 0.9), Normal(-0.3, 0.6))
        )
        mcrng = Xoshiro(99)
        draws = [rand(mcrng, dist_D) for _ in 1:100_000]
        ll_mc = 0.0
        for i in 1:n
            yi = df_re.y[df_re.ID .== i]
            logws = map(draws) do dd
                μ = dd[1] + 0.5 * dd[2]
                sum(logpdf.(Normal(μ, 0.7), yi))
            end
            M = maximum(logws)
            ll_mc += M + log(mean(exp.(logws .- M)))
        end
        @test isapprox(ll9, ll_mc; atol = 0.05)
    end

    @testset "Laplace regression + accessors" begin
        res = fit_model(
            dm_cop, NoLimits.Laplace(optim_kwargs = (; maxiters = 15));
            rng = Xoshiro(3)
        )
        @test isfinite(NoLimits.get_objective(res))
        re = NoLimits.get_random_effects(dm_cop, res).D
        @test nrow(re) == n
        @test all(isfinite, Matrix(re[:, [:D_1, :D_2]]))
        @test isfinite(NoLimits.get_loglikelihood(dm_cop, res))
    end

    # `SaemixMH` took its first step sizes from `cov`, which a copula does not have, and from the
    # `var` of the margins, which `LogitNormal` does not have.
    @testset "SaemixMH: posterior of one person, SAEM fit" begin
        fx_logit = @Model fx_cop begin
            @randomEffects begin
                D = RandomEffect(
                    Copulas.SklarDist(
                        Copulas.ClaytonCopula(2, 3.0),
                        (Normal(mu1, 0.9), LogitNormal(mu2, 0.6))
                    ); column = :ID
                )
            end
        end
        dm_logit = DataModel(fx_logit, df_re; primary_id = :ID, time_col = :t)
        for (dm, margin) in ((dm_cop, Normal(-0.3, 0.6)), (dm_logit, LogitNormal(-0.3, 0.6)))
            θ0 = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
            _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
            s, _, _ = NoLimits._mcem_sample_batch(
                dm, infos[1], θ0, cc, NoLimits.build_ll_cache(dm), NoLimits.SaemixMH(),
                (n_samples = 10_000,), Xoshiro(1), [:D], true, nothing
            )
            # prior draws, weighted with the likelihood of this person
            X = rand(Xoshiro(2), Copulas.SklarDist(Copulas.ClaytonCopula(2, 3.0), (Normal(0.2, 0.9), margin)), 100_000)
            y = df_re.y[df_re.ID .== only(NoLimits.get_inds(infos[1]))]
            w = [exp(sum(logpdf.(Normal(x[1] + 0.5 * x[2], 0.7), y))) for x in eachcol(X)]
            @test vec(mean(s; dims = 2)) ≈ X * w ./ sum(w) atol = 0.05
        end
        res = fit_model(dm_cop, NoLimits.SAEM(; maxiters = 3, progress = false, louis = false); rng = Xoshiro(3))
        @test isfinite(NoLimits.get_loglikelihood(dm_cop, res))
    end

    @testset "Pooled uses marginal-mean plug-in" begin
        res = fit_model(
            dm_cop, NoLimits.Pooled(optim_kwargs = (; maxiters = 2));
            rng = Xoshiro(3)
        )
        @test NoLimits.get_notes(res).plugin.D === :mean
    end

    @testset "MCMC NUTS via product-marginals base" begin
        res = fit_model(
            dm_cop,
            NoLimits.MCMC(; turing_kwargs = (n_samples = 5, n_adapt = 4, progress = false));
            rng = Xoshiro(3)
        )
        chain = NoLimits.get_chain(res)
        @test size(chain, 1) == 5
    end

    @testset "SklarDist outcome with vector-valued cells" begin
        orng = Xoshiro(7)
        truth = Copulas.SklarDist(
            Copulas.ClaytonCopula(2, 2.0),
            (Normal(0.3, 0.8), Normal(1.2, 0.5))
        )
        rows = [(ID = i, t = Float64(j), y = rand(orng, truth)) for i in 1:6, j in 1:4]
        df_out = DataFrame(vec(rows))

        fx_out = @Model begin
            @fixedEffects begin
                nu1 = RealNumber(0.0)
                nu2 = RealNumber(1.0)
                w1 = RealNumber(1.0, scale = :log)
                w2 = RealNumber(1.0, scale = :log)
                thc = RealNumber(1.5, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                eta = RandomEffect(Normal(0.0, 0.3); column = :ID)
            end
            @formulas begin
                y ~ Copulas.SklarDist(
                    Copulas.ClaytonCopula(2, thc),
                    (Normal(nu1 + eta, w1), Normal(nu2, w2))
                )
            end
        end
        dm_out = DataModel(fx_out, df_out; primary_id = :ID, time_col = :t)

        res = fit_model(
            dm_out, NoLimits.Laplace(optim_kwargs = (; maxiters = 8));
            rng = Xoshiro(1)
        )
        @test isfinite(NoLimits.get_objective(res))
        @test isfinite(NoLimits.get_loglikelihood(dm_out, res))

        sim = simulate_data(dm_out; rng = Xoshiro(2))
        @test sim[1, :y] isa AbstractVector
        @test length(sim[1, :y]) == 2

        # A partially observed cell keeps its missing component (#575).
        df_p = copy(df_out)
        df_p.y = Any[c for c in df_out.y]
        df_p.y[1] = [df_out.y[1][1], missing]
        sim_p = simulate_data(DataModel(fx_out, df_p; primary_id = :ID, time_col = :t); rng = Xoshiro(2))
        @test ismissing(sim_p.y[1][2]) && !ismissing(sim_p.y[1][1])
        @test sim_p.y[1][1] == sim.y[1][1]
        @test all(c -> !any(ismissing, c), sim_p.y[2:end])

        # Multivariate residual schema (#240 group 3): vector cells per component,
        # scalar joint logscore, and prediction modes that keep the components.
        resid = NoLimits.get_residuals(res)
        @test nrow(resid) == nrow(df_out)
        @test all(v -> v isa Vector{Float64} && length(v) == 2, resid.y)
        @test all(v -> v isa Vector{Float64} && length(v) == 2, resid.fitted)
        @test all(v -> v isa Vector{Float64} && length(v) == 2, resid.res_raw)
        @test all(v -> v isa Vector{Float64} && length(v) == 2, resid.res_pearson)
        @test all(v -> all(0 .<= v .<= 1), resid.pit)
        @test all(isfinite, resid.logscore)
        @test isapprox(
            -sum(resid.logscore), NoLimits.get_loglikelihood(res); rtol = 1.0e-6
        )
        mvn = MvNormal([0.0, 1.0], [1.0 0.2; 0.2 2.0])
        @test length(NoLimits._mv_marginals(mvn)) == 2
        @test_throws ErrorException NoLimits._mv_fitted(mvn, cov)
        # No known marginals => component PIT is refused rather than fabricated.
        @test_throws ErrorException NoLimits._compute_mv_residual_metrics(
            Dirichlet([1.0, 1.0]), [0.5, 0.5], [:pit], mean, true, 0, Xoshiro(8)
        )
        # Partially observed vectors keep their observed components (#240 group 4).
        @test NoLimits._obs_value([1.0, 2.0]) isa Vector{Float64}
        @test NoLimits._obs_value([1.0, missing]) isa Vector{Union{Missing, Float64}}
        @test ismissing(NoLimits._obs_value([missing, missing]))
        part = NoLimits._compute_mv_residual_metrics(
            mvn, Union{Missing, Float64}[0.5, missing],
            [:raw, :pearson, :pit, :logscore], mean, true, 0, Xoshiro(9)
        )
        @test !ismissing(part.res_raw[1]) && ismissing(part.res_raw[2])
        @test !ismissing(part.res_pearson[1]) && ismissing(part.res_pearson[2])
        @test !ismissing(part.pit[1]) && ismissing(part.pit[2])
        # The joint score needs every component.
        @test ismissing(part.logscore)

        for mode in (:population, :ebe, :reestimate, :marginal)
            pdf_out = NoLimits.predict(
                res, df_out; re_mode = mode, marginal_draws = 2, rng = Xoshiro(6)
            )
            @test all(v -> v isa Vector{Float64} && length(v) == 2, pdf_out.prediction)
        end

        cv_spec = NoLimits.cross_validate(dm_out, 2; rng = Xoshiro(4))
        cvres = NoLimits.fit_cv(
            cv_spec, NoLimits.Laplace(optim_kwargs = (; maxiters = 2));
            rng = Xoshiro(5)
        )
        @test cvres !== nothing
    end
    @testset "Gamma, Beta, t and truncated marginals have derivatives" begin
        # The copula needs the marginal cdf, which Distributions has only for plain numbers in these families.
        frank(u, v) = log(-3 * expm1(-3) * exp(-3 * (u + v)) / (expm1(-3) + expm1(-3 * u) * expm1(-3 * v))^2)
        joint(ms, x) = sum(logpdf.(ms, x)) + frank(cdf.(ms, x)...)
        fdm = FiniteDifferences.central_fdm(5, 1)
        for (mk, v) in (
                (p -> (Gamma(p[1], p[2]), Normal(0.2, 0.8)), [2.5, 0.4, 0.9, 0.5]),
                (p -> (Beta(p[1], 3.0), TDist(p[2])), [2.0, 4.0, 0.3, -0.7]),
                (p -> (1.0 + p[2] * Gamma(p[1], 0.4), -0.5 * Beta(2.0, p[1])), [2.5, 1.5, 2.4, -0.2]),
                # a bound at Inf made the partials NaN
                (p -> (truncated(Normal(p[1], p[2]), 0.0, Inf), Normal(0.2, 0.8)), [0.9, 0.6, 0.7, 0.1]),
            )
            f = w -> NoLimits._logpdf_ad(Copulas.SklarDist(Copulas.FrankCopula(2, 3.0), mk(w)), w[3:4])
            g = w -> joint(mk(w), w[3:4])
            @test f(v) ≈ g(v) rtol = 1.0e-10
            @test ForwardDiff.gradient(f, v) ≈ FiniteDifferences.grad(fdm, g, v)[1] rtol = 1.0e-7
            @test ForwardDiff.hessian(f, v) ≈ FiniteDifferences.jacobian(fdm, w -> ForwardDiff.gradient(f, w), v)[1] rtol = 1.0e-7
        end
        # The transport Q(Φ(z)) of the quadrature: dQ/dz = φ(z) / f(Q), the shape by differences.
        for (mk, a) in ((a -> Gamma(a, 0.4), 2.5), (a -> Beta(a, 3.0), 2.0), (TDist, 4.0), (a -> 1.0 + (-0.5) * Gamma(a, 0.4), 2.5)), z in (-1.3, 0.7)
            q = v -> NoLimits._marginal_transport(mk(v[1]), v[2])
            x = quantile(mk(a), cdf(Normal(), z))
            @test q([a, z]) ≈ x rtol = 1.0e-12
            dq = ForwardDiff.gradient(q, [a, z])
            @test dq[2] ≈ pdf(Normal(), z) / pdf(mk(a), x) rtol = 1.0e-10
            @test dq[1] ≈ fdm(b -> quantile(mk(b), cdf(Normal(), z)), a) rtol = 1.0e-7
            @test ForwardDiff.hessian(q, [a, z]) ≈ FiniteDifferences.jacobian(fdm, w -> ForwardDiff.gradient(q, w), [a, z])[1] rtol = 1.0e-7
        end

        fx_gam = @Model begin
            @fixedEffects begin
                a = RealNumber(3.0, scale = :log, prior = LogNormal(1.0, 0.5))
                s = RealNumber(0.4, scale = :log, prior = LogNormal(-1.0, 0.5))
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                D = RandomEffect(
                    Copulas.SklarDist(Copulas.FrankCopula(2, 3.0), (Normal(0.0, 0.8), Gamma(a, 0.3))); column = :ID
                )
            end
            @formulas begin
                y ~ Normal(D[1] + D[2] * t, s)
            end
        end
        dm_gam = DataModel(fx_gam, df_re; primary_id = :ID, time_col = :t)
        θg = NoLimits.get_params(dm_gam; scale = :untransformed)
        ms = (Normal(0.0, 0.8), Gamma(θg.a, 0.3))
        x1, x2 = -4:0.04:4, 0.01:0.02:6
        prior = [exp(joint(ms, (u, v))) for u in x1, v in x2]
        exact = sum(1:n) do i
            di = df_re[df_re.ID .== i, :]
            log(0.04 * 0.02 * sum(prior[j, k] * exp(sum(logpdf.(Normal.(x1[j] .+ x2[k] .* di.t, θg.s), di.y))) for j in eachindex(x1), k in eachindex(x2)))
        end
        @test NoLimits.ghq_marginal(dm_gam, θg; level = 15) ≈ exact atol = 1.0e-3
        # Both marginals on the whole line, one with an estimated location and scale.
        fx_t = @Model fx_gam begin
            @fixedEffects begin
                a = nothing
                m = RealNumber(0.3)
                b = RealNumber(0.5, scale = :log)
            end
            @randomEffects begin
                D = RandomEffect(
                    Copulas.SklarDist(Copulas.FrankCopula(2, 3.0), (Normal(0.0, 0.8), m + b * TDist(4.0))); column = :ID
                )
            end
        end
        dm_t = DataModel(fx_t, df_re; primary_id = :ID, time_col = :t)
        for (dm, method, marginal) in (
                (dm_gam, NoLimits.GHQuadrature(; level = 5), (dm, θ) -> NoLimits.ghq_marginal(dm, θ; level = 5)),
                (dm_gam, NoLimits.Laplace(), NoLimits.laplace_marginal),
                (dm_t, NoLimits.GHQuadrature(; level = 3), (dm, θ) -> NoLimits.ghq_marginal(dm, θ; level = 3)),
            )
            θ = NoLimits.get_params(dm; scale = :untransformed)
            v, gr = NoLimits.objective_and_gradient(method, dm, θ)
            @test v ≈ marginal(dm, θ) rtol = 1.0e-8
            @test collect(gr) ≈ FiniteDifferences.grad(fdm, x -> marginal(dm, ComponentArray(x, getaxes(θ))), collect(θ))[1] rtol = 1.0e-4
        end
        res_g = fit_model(
            dm_gam, NoLimits.MCMC(; turing_kwargs = (n_samples = 5, n_adapt = 4, progress = false)); rng = Xoshiro(3)
        )
        @test size(NoLimits.get_chain(res_g), 1) == 5
    end
    @testset "SklarDist outcome with discrete marginals (#484)" begin
        lp = NoLimits._fast_logpdf
        d = Copulas.SklarDist(Copulas.ClaytonCopula(2, 2.0), (Poisson(2.0), Poisson(3.0)))
        @test sum(exp(lp(d, [a, b])) for a in 0:40, b in 0:40) ≈ 1 atol = 1.0e-10
        @test lp(d, [2.5, 1.0]) == -Inf
        ind = Copulas.SklarDist(Copulas.IndependentCopula(2), (Poisson(2.0), Poisson(3.0)))
        @test lp(ind, [1, 2]) ≈ logpdf(Poisson(2.0), 1) + logpdf(Poisson(3.0), 2)
        # Upper-tail cells: the cdf differences of the four-term formula round to 0.
        ind3 = Copulas.SklarDist(Copulas.IndependentCopula(3), (Binomial(8, 0.25), Poisson(30.0), Poisson(1.5)))
        @test lp(ind3, [8, 80, 9]) ≈ logpdf(Binomial(8, 0.25), 8) + logpdf(Poisson(30.0), 80) + logpdf(Poisson(1.5), 9) rtol = 1.0e-14
        g = ForwardDiff.gradient(
            p -> lp(Copulas.SklarDist(Copulas.ClaytonCopula(2, p[1]), (Poisson(p[2]), NegativeBinomial(3.0, p[3]))), [1, 2]),
            [2.0, 2.0, 0.4]
        )
        @test all(isfinite, g)
        @test lp(Copulas.SklarDist(Copulas.ClaytonCopula(2, 2.0), (Normal(), Normal())), [0.1, 0.2]) === nothing
        @test_throws ArgumentError lp(
            Copulas.SklarDist(Copulas.ClaytonCopula(2, 2.0), (Normal(), Poisson(2.0))), [0.1, 2]
        )
        # A Dual Binomial margin whose probability rounds to 1 (#604).
        sat(x) = 1 / (1 + exp(-x))
        mix3(x) = NoLimits._outcome_dist(MixtureModel, [NoLimits._outcome_dist(Binomial, 3, sat(x)), Binomial(3, 0.4)], [0.7, 0.3])
        for C in (
                    Copulas.IndependentCopula(2), Copulas.ClaytonCopula(2, 2.0), Copulas.FrankCopula(2, 3.0),
                    Copulas.FGMCopula(2, 0.5), Copulas.GaussianCopula([1.0 0.4; 0.4 1.0]),
                ), m1 in (x -> NoLimits._outcome_dist(Binomial, 3, sat(x)), mix3)
            fs = x -> lp(Copulas.SklarDist(C, (m1(x), Poisson(x / 20))), [3, 1])
            vd = fs(ForwardDiff.Dual(40.0, 1.0))
            @test ForwardDiff.value(vd) ≈ fs(40.0) rtol = 1.0e-10
            @test ForwardDiff.partials(vd, 1) ≈ FiniteDifferences.central_fdm(5, 1)(fs, 40.0) rtol = 1.0e-6
        end
        gsk(ρ, l1 = 2.0, l2 = 3.0) = Copulas.SklarDist(Copulas.GaussianCopula([1 ρ; ρ 1]), (Poisson(l1), Poisson(l2)))
        for ρ in (0.3, 0.9)
            @test sum(exp(lp(gsk(ρ), [a, b])) for a in 0:60, b in 0:60) ≈ 1 atol = 1.0e-8
            @test lp(gsk(ρ), [2, 3]) === lp(gsk(ρ), [2, 3])
            fρ = r -> lp(gsk(r), [1, 4])
            @test ForwardDiff.derivative(fρ, ρ) ≈ FiniteDifferences.central_fdm(5, 1)(fρ, ρ) rtol = 1.0e-6
        end
        @test_throws ArgumentError lp(
            Copulas.SklarDist(
                Copulas.GaussianCopula([1.0 0.3 0.2; 0.3 1.0 0.1; 0.2 0.1 1.0]), (Poisson(2.0), Poisson(2.0), Poisson(2.0))
            ), [1, 1, 1]
        )
        @test_throws ArgumentError lp(
            Copulas.SklarDist(Copulas.TCopula(4, [1.0 0.3; 0.3 1.0]), (Poisson(2.0), Poisson(3.0))), [1, 2]
        )
        # Cells with tiny mass: the four-term formula cancels to <= 0; references from
        # quadrature (Gaussian) and high-precision inclusion-exclusion (Archimedean).
        bp(C) = Copulas.SklarDist(C, (Binomial(8, 0.25), Poisson(4.0)))
        for (C, y, ref) in (
                (Copulas.GaussianCopula([1.0 0.93; 0.93 1.0]), [6, 0], -87.60659296164492),
                (Copulas.GaussianCopula([1.0 0.97; 0.97 1.0]), [0, 11], -145.59764440770022),
                (Copulas.GaussianCopula([1.0 -0.95; -0.95 1.0]), [7, 12], -219.1364590193765),
                (Copulas.ClaytonCopula(2, 8.0), [6, 0], -41.54010947838685),
                (Copulas.ClaytonCopula(2, 20.0), [0, 11], -54.54412196955022),
                (Copulas.GumbelCopula(2, 10.0), [1, 10], -51.40286521107501),
                (Copulas.GumbelCopula(2, 5.0), [1, 11], -31.946677409304655),
                # Joe near u = 1 (generator derivative overflows there) and Frank at strong
                # dependence: cancellation-free -ϕ' (#508); AMH through the generic one.
                (Copulas.JoeCopula(2, 6.0), [5, 12], -16.438936862549614),
                (Copulas.JoeCopula(2, 6.0), [6, 8], -15.372248735651876),
                (Copulas.JoeCopula(2, 6.0), [0, 12], -44.00030196721309),
                (Copulas.JoeCopula(2, 15.0), [0, 10], -73.6400717860853),
                (Copulas.FrankCopula(2, 40.0), [4, 4], -14.015122476561116),
                (Copulas.FrankCopula(2, 40.0), [0, 10], -41.03404689742684),
                (Copulas.AMHCopula(2, 0.95), [8, 21], -30.690490298381242),
                (Copulas.AMHCopula(2, -0.9), [8, 21], -33.660759988953615),
                # BB3/BB6/BB7: log-space cdf and cell integrand (#508 follow-up), references from the
                # closed-form copula cdf in high precision (formerly -Inf or inaccurate).
                (Copulas.BB3Copula(2, 3.0, 2.0), [8, 14], -12.93241840586151),
                (Copulas.BB3Copula(2, 6.0, 0.3), [0, 0], -4.0),
                (Copulas.BB3Copula(2, 6.0, 0.3), [6, 9], -10.561839705994501),
                (Copulas.BB6Copula(2, 3.0, 2.0), [0, 16], -76.51818859372895),
                (Copulas.BB6Copula(2, 3.0, 2.0), [3, 18], -82.18820438582944),
                (Copulas.BB6Copula(2, 3.0, 2.0), [8, 16], -12.491885224502195),
                (Copulas.BB6Copula(2, 6.0, 1.5), [0, 22], -198.33886244079883),
                (Copulas.BB7Copula(2, 4.0, 3.0), [7, 13], -8.654070287099362),
                (Copulas.BB7Copula(2, 4.0, 3.0), [8, 3], -44.608842915278046),
                (Copulas.BB7Copula(2, 4.0, 3.0), [1, 15], -44.02001964277619),
                (Copulas.BB7Copula(2, 6.0, 0.2), [1, 21], -120.07865175309817),
            )
            @test lp(bp(C), y) ≈ ref rtol = 1.0e-6
        end
        # Gradients against high-precision central differences of the closed-form cell mass.
        for (mk, θδ, y, gref) in (
                (Copulas.BB6Copula, [3.0, 2.0], [8, 16], [0.0019163895003947195, 0.002874584250592144]),
                (Copulas.BB7Copula, [4.0, 3.0], [7, 13], [0.07310452635062512, 2.5544152286897607e-15]),
            )
            @test ForwardDiff.gradient(p -> lp(bp(mk(2, p[1], p[2])), y), θδ) ≈ gref rtol = 1.0e-8 atol = 1.0e-12
        end
        # Upper-tail counts whose cell bounds F(y - 1), F(y) round to 1 (formerly -Inf or off):
        # survival-scale bounds; both margins in the upper tail; Frank with θ << 0. References
        # from 2048-bit inclusion-exclusion at exact margins (Gaussian: quadrature).
        ut(C, m1 = Poisson(3.0), m2 = Binomial(30, 0.2)) = Copulas.SklarDist(C, (m1, m2))
        b15 = Binomial(15, 0.3)
        for (d, y, ref) in (
                (ut(Copulas.FrankCopula(2, 3.0)), [2, 24], -29.065096402357295),
                (ut(Copulas.FrankCopula(2, 3.0)), [2, 28], -41.82918355445955),
                (ut(Copulas.ClaytonCopula(2, 1.5)), [2, 30], -50.597747204061754),
                (ut(Copulas.ClaytonCopula(2, 2.0)), [12, 27], -44.52065831738294),
                (ut(Copulas.GumbelCopula(2, 2.0)), [2, 28], -80.52712118867696),
                (ut(Copulas.GumbelCopula(2, 1.05)), [2, 30], -52.20729522418586),
                (ut(Copulas.JoeCopula(2, 2.0)), [9, 28], -73.06153296393305),
                (ut(Copulas.AMHCopula(2, 0.5)), [2, 28], -41.14040386621147),
                (ut(Copulas.BB7Copula(2, 1.8, 1.5)), [2, 28], -72.42737427711124),
                (ut(Copulas.GaussianCopula([1.0 0.5; 0.5 1.0])), [2, 28], -55.57211268687802),
                (ut(Copulas.GaussianCopula([1.0 0.9; 0.9 1.0])), [12, 29], -88.37550032310905),
                (ut(Copulas.FrankCopula(2, -25.0), b15, b15), [12, 12], -40.573416495277094),
                (ut(Copulas.FrankCopula(2, -40.0), b15, b15), [9, 9], -44.45266463768854),
                (ut(Copulas.FrankCopula(2, -40.0), b15, b15), [12, 12], -55.10190663646234),
                (ut(Copulas.FrankCopula(2, -200.0), b15, b15), [5, 6], -52.720817252789615),
            )
            @test lp(d, y) ≈ ref rtol = 1.0e-9
        end
        # A gap in the support stops the upper pmf sum early; such cells keep the cdf bounds.
        mgap = DiscreteNonParametric([0, 1, 2, 4], [0.6, 0.39, 1.0e-8, 0.01 - 1.0e-8])
        @test lp(ut(Copulas.ClaytonCopula(2, 2.0), mgap, mgap), [2, 2]) ≈ -35.78196030235238 rtol = 1.0e-9
        for (mk, θ, y) in (
                (p -> Copulas.GumbelCopula(2, p), 2.0, [2, 28]),
                (p -> Copulas.GaussianCopula([1.0 p; p 1.0]), 0.5, [25, 27]),
            )
            fu = v -> lp(ut(mk(v[1]), Poisson(v[2]), Binomial(30, v[3])), y)
            @test ForwardDiff.gradient(fu, [θ, 3.0, 0.2]) ≈ FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), fu, [θ, 3.0, 0.2])[1] rtol = 1.0e-7
        end
        # Binomial probability as a Dual at the top of its support (cell bound F(8) = 1).
        @test ForwardDiff.derivative(q -> lp(Copulas.SklarDist(Copulas.BB7Copula(2, 4.0, 3.0), (Binomial(8, q), Poisson(4.0))), [8, 16]), 0.25) ≈
            1.0281203803074663 rtol = 1.0e-8
        @test sum(exp(lp(bp(Copulas.BB7Copula(2, 4.0, 3.0)), [a, b])) for a in 0:8, b in 0:40) ≈ 1 atol = 1.0e-8
        # A node where the generator derivative is not finite and positive counts as empty.
        cext = Base.get_extension(NoLimits, :NoLimitsCopulasExt)
        Gj = Copulas.JoeCopula(2, 6.0).G
        @test cext._Arch2CellLogIntegrand(Gj, Copulas.ϕ⁻¹(Gj, 0.9), nothing, false)(1.0) == -Inf
        fj = θ -> lp(bp(Copulas.JoeCopula(2, θ)), [5, 12])
        @test ForwardDiff.derivative(fj, 6.0) ≈ FiniteDifferences.central_fdm(5, 1)(fj, 6.0) rtol = 1.0e-6
        @test sum(exp(lp(bp(Copulas.GumbelCopula(2, 10.0)), [a, b])) for a in 0:8, b in 0:40) ≈ 1 atol = 1.0e-8
        # Derivatives of Gaussian cells (#558). A tiny cell is integrated along the first
        # margin, whose parameter enters through the ends: the upper end lost its derivative.
        N01 = Normal()
        for h in (-3.0, -0.4, 1.3)
            @test ForwardDiff.derivative(x -> cext._log_integral(z -> logpdf(N01, z), -40.0, x), h) ≈
                pdf(N01, h) / cdf(N01, h) rtol = 1.0e-8
        end
        fdm7 = FiniteDifferences.central_fdm(7, 1; max_range = 0.005)
        for (ρ, y) in ((-0.9, [0, 0]), (0.8, [0, 9]))
            f1 = l -> lp(gsk(ρ, l, 3.0), y)
            @test exp(f1(2.0)) < 1.0e-6
            @test ForwardDiff.derivative(f1, 2.0) ≈ fdm7(f1, 2.0) rtol = 1.0e-6
            # the same cell with the margins swapped: the parameter enters through the integrand
            @test ForwardDiff.derivative(f1, 2.0) ≈ ForwardDiff.derivative(l -> lp(gsk(ρ, 3.0, l), reverse(y)), 2.0) rtol = 1.0e-8
        end
        # The bivariate normal cdf at ties of its arguments, |r| >= 0.925: closed-form partials.
        dbvn(h, k, r) = pdf(N01, h) * cdf(N01, (k - r * h) / sqrt(1 - r^2))
        for (h, k, r) in ((0.7, 0.7, 0.95), (0.0, 0.0, 0.99), (0.7, -0.7, -0.95), (0.7, 0.3, 0.95))
            @test ForwardDiff.gradient(v -> cext._bvncdf(v[1], v[2], r), [h, k]) ≈ [dbvn(h, k, r), dbvn(k, h, r)] atol = 1.0e-10
        end
        # Clayton in three or more dimensions (gamma frailty integral) and FGM (closed form)
        # on tiny cells, formerly off or -Inf (#557). References: 2048-bit inclusion-exclusion
        # of the closed-form cdfs at exact margins.
        P2, B12 = Poisson(2.0), Binomial(12, 0.3)
        for (C, ms, y, ref) in (
                (Copulas.ClaytonCopula(3, 2.0), (P2, P2, P2), [12, 12, 12], -38.30030421747387),
                (Copulas.ClaytonCopula(3, 2.0), (P2, P2, P2), [0, 6, 12], -26.960300205794564),
                (Copulas.ClaytonCopula(3, 2.0), (P2, P2, P2), [14, 0, 0], -24.51308136135436),
                (Copulas.ClaytonCopula(3, 1.0), (B12, B12, B12), [12, 0, 12], -41.0424970642421),
                (Copulas.ClaytonCopula(4, 1.0), (B12, B12, B12, B12), [0, 4, 9, 10], -30.874054256041724),
                (Copulas.ClaytonCopula(3, 10.0), (P2, P2, P2), [0, 8, 12], -60.323625439084694),
                (Copulas.ClaytonCopula(3, 30.0), (P2, P2, P2), [0, 0, 10], -72.88834328448802),
                (Copulas.FGMCopula(2, 0.8), (P2, P2), [15, 15], -38.41634068984904),
                (Copulas.FGMCopula(2, -0.6), (B12, B12), [12, 12], -29.811636441375313),
                (Copulas.FGMCopula(3, [0.3, -0.2, 0.1, 0.2]), (P2, P2, B12), [15, 15, 12], -53.45180084379749),
            )
            @test lp(Copulas.SklarDist(C, ms), y) ≈ ref rtol = 1.0e-12
        end
        c3 = Copulas.SklarDist(Copulas.ClaytonCopula(3, 2.0), (P2, P2, Poisson(1.0)))
        @test sum(exp(lp(c3, [a, b, c])) for a in 0:25, b in 0:25, c in 0:20) ≈ 1 atol = 1.0e-12
        @test sum(exp(lp(Copulas.SklarDist(Copulas.FGMCopula(2, 0.8), (P2, Poisson(3.0))), [a, b])) for a in 0:40, b in 0:40) ≈ 1 atol = 1.0e-12
        for y in ([0, 8, 12], [2, 1, 3])
            fc = v -> lp(Copulas.SklarDist(Copulas.ClaytonCopula(3, v[1]), (Poisson(v[2]), P2, P2)), y)
            @test ForwardDiff.gradient(fc, [2.0, 2.0]) ≈ FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), fc, [2.0, 2.0])[1] rtol = 1.0e-8
            Hc = ForwardDiff.hessian(fc, [2.0, 2.0])
            @test all(isfinite, Hc) && Hc ≈ Hc'
        end
        ff = v -> lp(Copulas.SklarDist(Copulas.FGMCopula(2, v[1]), (Poisson(v[2]), P2)), [12, 12])
        @test ForwardDiff.gradient(ff, [0.5, 2.0]) ≈ FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), ff, [0.5, 2.0])[1] rtol = 1.0e-8
        # Margins off the whole numbers: a cell starts just below y, not at y - 1.
        half = collect(0:0.5:3)
        hm = (DiscreteNonParametric(half, [0.1, 0.2, 0.15, 0.25, 0.1, 0.15, 0.05]), DiscreteNonParametric(half, [0.3, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1]))
        cum(m, k) = sum(pdf.(m, half[1:k]); init = 0.0)
        frank_cdf(u, v, θ) = -log1p(expm1(-θ * u) * expm1(-θ * v) / expm1(-θ)) / θ
        frank_cell(i, j, θ) = sum((-1)^(a + b) * frank_cdf(cum(hm[1], i - a), cum(hm[2], j - b), θ) for a in 0:1, b in 0:1)
        fh = θ -> Copulas.SklarDist(Copulas.FrankCopula(2, θ), hm)
        @test all(isapprox(exp(lp(fh(5.0), [half[i], half[j]])), frank_cell(i, j, 5.0); rtol = 1.0e-10) for i in 1:7, j in 1:7)
        @test ForwardDiff.derivative(θ -> lp(fh(θ), [0.5, 2.0]), 5.0) ≈
            FiniteDifferences.central_fdm(5, 1)(θ -> log(frank_cell(2, 5, θ)), 5.0) rtol = 1.0e-8
        @test lp(fh(5.0), [0.25, 1.0]) == -Inf
        @test_throws r"whole numbers" lp(Copulas.SklarDist(Copulas.FrankCopula(2, 5.0), (0.5 * Poisson(2.0), Poisson(3.0))), [1.0, 2.0])
        # a truncation bound between two counts
        tr(lo, hi) = Copulas.SklarDist(Copulas.FrankCopula(2, 5.0), (truncated(Poisson(3.0), lo, hi), Poisson(2.0)))
        @test all(isapprox(lp(tr(0.5, 6.5), y), lp(tr(1, 6), y); rtol = 1.0e-12) for y in ([1, 0], [3, 2], [6, 12]))
        # Classes without an accurate small-cell evaluator are rejected.
        for C in (Copulas.GumbelCopula(3, 2.0), Copulas.FrankCopula(3, 5.0), Copulas.PlackettCopula(5.0), Copulas.ClaytonCopula(3, -0.2))
            @test_throws ArgumentError lp(Copulas.SklarDist(C, ntuple(_ -> P2, length(C))), fill(1, length(C)))
        end
        # Two margins with separate parameters at equal values tie the cell bounds.
        ft = l -> lp(gsk(0.95, l[1], l[2]), [2, 3])
        @test ForwardDiff.gradient(ft, [2.0, 2.0]) ≈ FiniteDifferences.grad(fdm7, ft, [2.0, 2.0])[1] rtol = 1.0e-5

        drng = Xoshiro(3)
        df_d = DataFrame(vec([(ID = i, t = Float64(j), y = rand(drng, d)) for i in 1:6, j in 1:4]))
        fx_d = @Model begin
            @fixedEffects begin
                l1 = RealNumber(1.5, scale = :log)
                l2 = RealNumber(2.5, scale = :log)
                thc = RealNumber(1.5, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @formulas begin
                y ~ SklarDist(ClaytonCopula(2, thc), (Poisson(l1), Poisson(l2)))
            end
        end
        dm_d = DataModel(fx_d, df_d; primary_id = :ID, time_col = :t)
        res_d = fit_model(dm_d, NoLimits.MLE(optim_kwargs = (; maxiters = 30)))
        θd = NoLimits.get_params(res_d; scale = :untransformed)
        dd = Copulas.SklarDist(Copulas.ClaytonCopula(2, θd.thc), (Poisson(θd.l1), Poisson(θd.l2)))
        @test NoLimits.get_loglikelihood(res_d) ≈ sum(lp(dd, y) for y in df_d.y) rtol = 1.0e-8
        @test -sum(NoLimits.get_residuals(res_d).logscore) ≈ NoLimits.get_loglikelihood(res_d)
    end
end
