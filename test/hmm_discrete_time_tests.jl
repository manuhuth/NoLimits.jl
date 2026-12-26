using Test
using NoLimits
using MCMCChains
using DataFrames
using Distributions
using ForwardDiff
using ComponentArrays
using LinearAlgebra
using Turing


@testset "Discrete-time HMM transition matrix is used" begin
    emissions = (Bernoulli(0.95), Bernoulli(0.05))
    init = Categorical([1.0, 0.0])

    hmm_stay = DiscreteTimeDiscreteStatesHMM([1.0 0.0; 0.0 1.0], emissions, init)
    hmm_flip = DiscreteTimeDiscreteStatesHMM([0.0 1.0; 1.0 0.0], emissions, init)

    p_stay = probabilities_hidden_states(hmm_stay)
    p_flip = probabilities_hidden_states(hmm_flip)

    @test isapprox(p_stay, [1.0, 0.0]; rtol = 0.0, atol = 1.0e-12)
    @test isapprox(p_flip, [0.0, 1.0]; rtol = 0.0, atol = 1.0e-12)
    @test pdf(hmm_stay, 1) > pdf(hmm_flip, 1)

    post_flip = posterior_hidden_states(hmm_flip, 1)
    @test post_flip[2] > post_flip[1]
end

@testset "Discrete-time HMM loglikelihood uses recursive filtering" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            P = [
                0.6 0.4 0.0;
                0.0 0.7 0.3;
                0.0 0.0 1.0
            ]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (
                    Categorical([1.0, 0.0, 0.0]),
                    Categorical([0.0, 1.0, 0.0]),
                    Categorical([0.0, 0.0, 1.0]),
                ),
                Categorical([1.0, 0.0, 0.0])
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [2, 2, 3]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())
    dist = DiscreteTimeDiscreteStatesHMM(
        [0.6 0.4 0.0; 0.0 0.7 0.3; 0.0 0.0 1.0],
        (
            Categorical([1.0, 0.0, 0.0]),
            Categorical([0.0, 1.0, 0.0]),
            Categorical([0.0, 0.0, 1.0]),
        ),
        Categorical([1.0, 0.0, 0.0])
    )
    expected = _recursive_hmm_loglikelihood(fill(dist, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "Discrete-time HMM missing observations still propagate hidden state" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            P = [
                0.6 0.4 0.0;
                0.0 0.7 0.3;
                0.0 0.0 1.0
            ]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (
                    Categorical([1.0, 0.0, 0.0]),
                    Categorical([0.0, 1.0, 0.0]),
                    Categorical([0.0, 0.0, 1.0]),
                ),
                Categorical([1.0, 0.0, 0.0])
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = Union{Missing, Int}[2, missing, 3]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())
    dist = DiscreteTimeDiscreteStatesHMM(
        [0.6 0.4 0.0; 0.0 0.7 0.3; 0.0 0.0 1.0],
        (
            Categorical([1.0, 0.0, 0.0]),
            Categorical([0.0, 1.0, 0.0]),
            Categorical([0.0, 0.0, 1.0]),
        ),
        Categorical([1.0, 0.0, 0.0])
    )
    expected = _recursive_hmm_loglikelihood(fill(dist, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "Discrete-time HMM ForwardDiff" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @formulas begin
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
            P = [
                0.9 0.1;
                0.2 0.8
            ]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4])
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [0, 1, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    g = ForwardDiff.gradient(x -> NoLimits.loglikelihood(dm, x, ComponentArray()), θ0)

    @test length(g) == length(θ0)
end

@testset "Discrete-time HMM adjoint filter, vector emissions" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            P = DiscreteTransitionMatrix([0.8 0.1 0.1; 0.2 0.7 0.1; 0.1 0.2 0.7])
            μ = RealVector([0.0, 1.5, 3.0])
            σ = RealNumber(0.6; scale = :log)
            ω = RealNumber(0.4; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ DiscreteTimeDiscreteStatesHMM(P, [Normal(μ[k] + η, σ) for k in 1:3], Categorical([0.5, 0.3, 0.2]))
        end
    end
    df = DataFrame(
        ID = repeat(1:2, inner = 6), t = repeat(0.0:5.0, 2),
        y = Union{Missing, Float64}[0.1, 1.4, missing, 3.2, 2.9, 0.2, 1.6, missing, 1.2, 3.1, 0.3, 0.0]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    η = [ComponentArray(η = 0.2), ComponentArray(η = -0.3)]
    f = x -> NoLimits.loglikelihood(dm, x, η)
    fη = e -> NoLimits.loglikelihood(dm, θ0, [ComponentArray(η = e[1]), η[2]])
    # θ carries the outer Dual level only, η both
    mixed = θ -> ForwardDiff.derivative(0.0) do h
        ForwardDiff.derivative(t -> NoLimits.loglikelihood(dm, θ .* (1 + t), [ηi .+ h .+ t for ηi in η]), 0.0)
    end
    vals = map((false, true)) do flag
        NoLimits._HMM_DT_ADJOINT[] = flag
        (f(θ0), ForwardDiff.gradient(f, θ0), ForwardDiff.hessian(fη, [0.2]), mixed(θ0))
    end
    NoLimits._HMM_DT_ADJOINT[] = true
    @test vals[1][1] == vals[2][1]
    @test isapprox(vals[1][2], vals[2][2]; rtol = 1.0e-12)
    @test isapprox(vals[1][3], vals[2][3]; rtol = 1.0e-10)
    @test isapprox(vals[1][4], vals[2][4]; rtol = 1.0e-10)

    # Vector emissions beyond the tuple size where inference gives up.
    K = 40
    hmm = DiscreteTimeDiscreteStatesHMM(
        Matrix{Float64}(I, K, K), [Normal(k, 1.0) for k in 1:K], Categorical(fill(1 / K, K))
    )
    @test logpdf(hmm, 3.0) ≈ log(mean(pdf(Normal(k, 1.0), 3.0) for k in 1:K))
end

@testset "Discrete-time HMM MLE/MAP/MCMC/VI" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p1_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
            p2_r = RealNumber(0.0, prior = Normal(0.0, 1.0))
        end

        @formulas begin
            p1 = 0.8 / (1 + exp(-p1_r)) + 0.1
            p2 = 0.8 / (1 + exp(-p2_r)) + 0.1
            P = [
                0.9 0.1;
                0.2 0.8
            ]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4])
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        y = [0, 1, 1, 1, 0, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    # both states start at p = 0.5: a fit cannot separate them
    res_mle = @test_logs (:warn, r"same emission distribution") match_mode = :any fit_model(
        dm, NoLimits.MLE(optim_kwargs = (; iterations = 5))
    )
    @test res_mle isa FitResult
    @test_logs NoLimits._warn_equal_hidden_states(dm, ComponentArray(p1_r = 0.0, p2_r = 1.0), (;))
    @test_logs NoLimits._warn_equal_hidden_states(dm, nothing, (; p2_r = 1.0))

    res_map = fit_model(dm, NoLimits.MAP(optim_kwargs = (; iterations = 5)))
    @test res_map isa FitResult

    res_mcmc = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    res_mcmc = fit_model(
        dm, NoLimits.MCMC(; turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false))
    )
    @test res_mcmc isa FitResult
    @test NoLimits.get_chain(res_mcmc) isa MCMCChains.Chains

    res_vi = fit_model(dm, NoLimits.VI(; turing_kwargs = (max_iter = 10, progress = false)))
    @test res_vi isa FitResult
end

@testset "HMM constructor and quantile validation" begin
    E = (Normal(0.0, 1.0), Normal(3.0, 1.0))
    C = Categorical([0.5, 0.5])
    # DomainError: an infeasible trial point in a fit scores -Inf instead of aborting.
    @test_throws DomainError DiscreteTimeDiscreteStatesHMM([1.2 -0.2; 0.5 0.5], E, C)
    @test_throws DomainError DiscreteTimeDiscreteStatesHMM([1.0 1.0; 1.0 1.0], E, C)
    @test_throws DomainError DiscreteTimeDiscreteStatesHMM([NaN 0.0; 0.0 1.0], E, C)
    @test_throws DomainError DiscreteTimeDiscreteStatesHMM([0.0 0.0; 0.0 0.0], E, C)
    @test_throws DomainError ContinuousTimeDiscreteStatesHMM(
        [-1.0 -1.0; 2.0 -2.0], E, C, 1.0
    )
    @test_throws DomainError ContinuousTimeDiscreteStatesHMM(
        [-1.0 2.0; 2.0 -2.0], E, C, 1.0
    )
    # Generator row sums are checked relative to the row's rates, in any time unit (#533).
    Qsmall = [-1.0e-8 2.0e-8; 1.0e-8 -1.0e-8]
    @test_throws DomainError ContinuousTimeDiscreteStatesHMM(Qsmall, E, C, 5.0e7)
    @test_throws DomainError MVContinuousTimeDiscreteStatesHMM(Qsmall, ((Normal(), Normal()), (Normal(), Normal())), C, 5.0e7)
    @test_throws DomainError ContinuousTimeObservedStatesMarkovModel(Qsmall, C, 5.0e7)
    @test_throws DomainError ContinuousTimeDiscreteStatesHMM([-1.0 (1.0 + 1.0e-7); 2.0 -2.0], E, C, 1.0)
    p_small = probabilities_hidden_states(
        ContinuousTimeDiscreteStatesHMM([-2.0e-8 2.0e-8; 1.0e-8 -1.0e-8], E, C, 5.0e7; propagation_mode = :expv)
    )
    @test sum(p_small) ≈ 1 atol = 1.0e-12
    @test_throws "must be finite" ContinuousTimeDiscreteStatesHMM([-1.0 1.0; 2.0 -2.0], E, C, NaN)
    @test_throws "must be finite" ContinuousTimeDiscreteStatesHMM([-1.0 1.0; 2.0 -2.0], E, C, Inf)
    @test_throws "unique" DiscreteTimeObservedStatesMarkovModel([0.8 0.2; 0.3 0.7], C, [1, 1])

    # :auto path sum with nearly equal exit rates matches :expv (relative gate).
    E3 = (Normal(0, 1), Normal(1, 1), Normal(2, 1))
    function chain_lp(x; mode = :auto)
        Q = [-x[1] x[1] 0.0; 0.0 -x[2] x[2]; 0.0 0.0 0.0]
        return logpdf(ContinuousTimeDiscreteStatesHMM(Q, E3, Categorical([1.0, 0, 0]), 2.0; propagation_mode = mode), 1.5)
    end
    x3 = [1.0, 1.0 + 1.0e-9]
    @test isapprox(ForwardDiff.gradient(chain_lp, x3), ForwardDiff.gradient(z -> chain_lp(z; mode = :expv), x3); rtol = 1.0e-8)

    # Equilibrium shortcut is gated on the decay rate -Re(λ), not |λ| (cyclic ring).
    nr = 60
    Qr = zeros(nr, nr)
    for i in 1:nr
        Qr[i, mod1(i + 1, nr)] = 1.0
        Qr[i, i] = -1.0
    end
    λr = eigvals(Qr)
    dtr = 205.0 / minimum(abs.(λr[abs.(λr) .> 1.0e-8]))
    p0 = zeros(nr)
    p0[1] = 1.0
    pr = probabilities_hidden_states(ContinuousTimeDiscreteStatesHMM(Qr, ntuple(_ -> Normal(0, 1), nr), Categorical(p0), dtr))
    @test maximum(abs.(pr .- transpose(exp(Qr * dtr)) * p0)) < 1.0e-9
    @test_throws ErrorException ContinuousTimeDiscreteStatesHMM(
        [-1.0 1.0; 2.0 -2.0], E, C, -1.0
    )

    # An observation impossible under every state must not poison the filter with NaNs.
    far = DiscreteTimeDiscreteStatesHMM(
        [1.0 0.0; 0.0 1.0], (Normal(0.0, 0.1), Normal(10.0, 0.1)), C
    )
    @test all(isfinite, posterior_hidden_states(far, 1000.0))

    # Posterior normalized in log space: all emission pdfs underflow at y = 60.
    sep = DiscreteTimeDiscreteStatesHMM([0.95 0.05; 0.05 0.95], E, C)
    @test posterior_hidden_states(sep, 60.0)[2] ≈ 1.0
    @test NoLimits._hmm_logpdf_and_posterior(sep, 60.0)[2] == posterior_hidden_states(sep, 60.0)
    sep_ct = ContinuousTimeDiscreteStatesHMM([-0.1 0.1; 0.1 -0.1], E, C, 1.0)
    @test posterior_hidden_states(sep_ct, 60.0)[2] ≈ 1.0

    # Second derivative of the chained filter stays finite with tiny state probabilities.
    em3 = (Normal(0.0, 1.0), Normal(2.0, 1.0), Normal(4.0, 1.0))
    function chain3(e)
        r = 0.5 * exp(e)
        init = [0.5, 0.3, 0.2]
        tot = zero(e)
        for k in 1:4
            h = ContinuousTimeDiscreteStatesHMM(
                [-r r 0.0; r -2r r; 0.0 0.0 0.0], em3, Categorical(init; check_args = false), 500.0
            )
            lp, init = NoLimits._hmm_logpdf_and_posterior(h, 2.0 + 0.3k)
            tot += lp
        end
        return tot
    end
    d2 = ForwardDiff.derivative(x -> ForwardDiff.derivative(chain3, x), 0.0)
    fd2 = (ForwardDiff.derivative(chain3, 1.0e-4) - ForwardDiff.derivative(chain3, -1.0e-4)) / 2.0e-4
    @test isfinite(d2)
    @test isapprox(d2, fd2; rtol = 1.0e-3, atol = 1.0e-6)

    # Quantiles of a discrete mixture must land on the support, not between its atoms.
    disc = DiscreteTimeDiscreteStatesHMM(
        [1.0 0.0; 0.0 1.0], (Categorical([1.0, 0.0]), Categorical([0.0, 1.0])), C
    )
    @test quantile(disc, 0.5) in (1, 2)
    @test_throws DomainError quantile(disc, -0.1)
    @test_throws DomainError quantile(disc, 1.1)

    # Continuous emissions still invert the mixture CDF.
    cont = DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.1 0.9], E, C)
    @test cdf(cont, quantile(cont, 0.5)) ≈ 0.5 atol = 1.0e-6

    # Far tails are not cut off at a fixed bracket (DT and CT, continuous and discrete).
    ct = ContinuousTimeDiscreteStatesHMM(
        [-0.4 0.4; 0.3 -0.3], (Normal(1.0, 0.5), LogNormal(1.0, 0.3)), C, 2.0
    )
    for h in (cont, ct), p in (1.0e-11, 1.0e-14)
        @test cdf(h, quantile(h, p)) ≈ p rtol = 1.0e-4
    end
    @test 1 - cdf(ct, quantile(ct, 1 - 1.0e-11)) ≈ 1.0e-11 rtol = 1.0e-2
    pois = DiscreteTimeDiscreteStatesHMM([0.8 0.2; 0.1 0.9], (Poisson(1.0), Poisson(12.0)), C)
    pt = 1 - 1.0e-13
    qt = quantile(pois, pt)
    @test cdf(pois, qt) >= pt && cdf(pois, qt - 1) < pt

    mv = MVDiscreteTimeDiscreteStatesHMM(
        [0.8 0.2; 0.1 0.9],
        ((Normal(0.0, 1.0), Normal(0.0, 1.0)), (Normal(3.0, 1.0), Normal(3.0, 1.0))), C
    )
    @test_throws ErrorException logpdf(mv, [1.0])
end

@testset "HMM value support, state dims, and missing observations" begin
    C = Categorical([0.5, 0.5])
    P = [0.8 0.2; 0.1 0.9]
    Q = [-1.0 1.0; 2.0 -2.0]
    Econt = (Normal(0.0, 1.0), Normal(3.0, 1.0))
    Edisc = (Poisson(1.0), Poisson(5.0))
    Emix = (Poisson(1.0), Normal(3.0, 1.0))

    # Value support follows the emissions: all-discrete is Discrete, mixed is Continuous.
    @test DiscreteTimeDiscreteStatesHMM(P, Edisc, C) isa DiscreteUnivariateDistribution
    @test DiscreteTimeDiscreteStatesHMM(P, Econt, C) isa ContinuousUnivariateDistribution
    @test DiscreteTimeDiscreteStatesHMM(P, Emix, C) isa ContinuousUnivariateDistribution
    @test ContinuousTimeDiscreteStatesHMM(Q, Edisc, C, 1.0) isa
        DiscreteUnivariateDistribution
    @test ContinuousTimeDiscreteStatesHMM(Q, Econt, C, 1.0) isa
        ContinuousUnivariateDistribution
    mv_disc = MVDiscreteTimeDiscreteStatesHMM(
        P, ((Poisson(1.0), Poisson(2.0)), (Poisson(3.0), Poisson(4.0))), C
    )
    mv_cont = MVContinuousTimeDiscreteStatesHMM(
        Q, ((Normal(), Normal()), (Normal(), Normal())), C, 1.0
    )
    @test mv_disc isa DiscreteMultivariateDistribution
    @test mv_cont isa ContinuousMultivariateDistribution

    # Likelihood values are untouched by the support parameterization.
    @test logpdf(DiscreteTimeDiscreteStatesHMM(P, Econt, C), 0.4) ≈
        log(0.45 * pdf(Normal(0.0, 1.0), 0.4) + 0.55 * pdf(Normal(3.0, 1.0), 0.4))

    # State counts are validated at construction, on both DT and CT.
    @test_throws ArgumentError DiscreteTimeDiscreteStatesHMM(P, (Normal(),), C)
    @test_throws ArgumentError ContinuousTimeDiscreteStatesHMM(
        Q, (Normal(), Normal(), Normal()), C, 1.0
    )
    @test_throws ArgumentError ContinuousTimeDiscreteStatesHMM(
        Q, Econt, Categorical([0.3, 0.3, 0.4]), 1.0
    )
    @test_throws ArgumentError ContinuousTimeDiscreteStatesHMM(
        [-1.0 1.0 0.0; 2.0 -2.0 0.0], Econt, C, 1.0
    )

    # A missing observation contributes nothing and leaves the propagated prior intact.
    omm = DiscreteTimeObservedStatesMarkovModel(P, C)
    ct_omm = ContinuousTimeObservedStatesMarkovModel(Q, C, 1.0)
    for d in (
            DiscreteTimeDiscreteStatesHMM(P, Econt, C),
            ContinuousTimeDiscreteStatesHMM(Q, Edisc, C, 1.0),
            mv_disc, mv_cont, omm, ct_omm, coarsed(omm), coarsed(ct_omm),
        )
        @test logpdf(d, missing) == 0.0
        @test pdf(d, missing) == 1.0
        @test posterior_hidden_states(d, missing) ≈ probabilities_hidden_states(d)
    end
    @test posterior_hidden_states(coarsed(omm), missing) ≈
        posterior_hidden_states(omm, missing)

    # coarsed delegates scalar summaries instead of iterating the wrapper.
    @test quantile(coarsed(omm), 0.5) == quantile(omm, 0.5)
    @test median(coarsed(omm)) == median(omm)
end

@testset "HMM adjoint rule: nested duals, zero weights, degenerate outcomes" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(-1.5)
            ω = RealNumber(0.8; scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            p = 1 / (1 + exp(-a))
            q = 1 / (1 + exp(-η))
            P = [1 - q q; 0.3 0.7]
            y ~ DiscreteTimeDiscreteStatesHMM(P, (Bernoulli(p), Bernoulli(1.0)), Categorical([0.6, 0.4]))
        end
    end
    dm = DataModel(model, DataFrame(ID = fill(1, 6), t = 0.0:5.0, y = [1, 1, 0, 1, 0, 1]); primary_id = :ID, time_col = :t)
    θ0 = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    f(θ, b) = NoLimits.loglikelihood(dm, θ, [ComponentArray(η = b)])
    # the inner derivative sees a transition matrix without the outer dual level, and Dual(1.0, 1.0) <= 1 is false
    on, off = map((true, false)) do flag
        NoLimits._HMM_DT_ADJOINT[] = flag
        try
            ForwardDiff.derivative(b -> f(θ0, b), 0.2), ForwardDiff.gradient(θ -> ForwardDiff.derivative(b -> f(θ, b), 0.2), θ0)
        finally
            NoLimits._HMM_DT_ADJOINT[] = true
        end
    end
    @test on[1] ≈ (f(θ0, 0.2 + 1.0e-6) - f(θ0, 0.2 - 1.0e-6)) / 2.0e-6 rtol = 1.0e-6
    @test on[1] ≈ off[1] rtol = 1.0e-10
    @test on[2] ≈ off[2] rtol = 1.0e-10
    @test abs(on[2].a) > 1.0e-3
    # a structural zero: weight 0 times the NaN partial of log(0)
    T = ForwardDiff.Dual{:x, Float64, 1}
    acc = ForwardDiff.Partials((0.5,))
    @test NoLimits._adj_acc(acc, 0.0, log(T(0.0, ForwardDiff.Partials((0.0,)))), T) == acc
end

@testset "HMM filters keep a state far behind that later rows need" begin
    # state 1 cannot be entered again; one outlying count puts it more than 900 log units behind,
    # and the later rows prefer it by more than that
    v0 = [1.0, 0.0]
    P = [0.98 0.02; 0.0 1.0]
    ys = [3, 250, 2, missing, 1, 2, 3, 2, 1]
    ds = (Poisson(2.0), Poisson(200.0))
    obs = .!ismissing.(ys)
    Ev = [y === missing ? 0.0 : logpdf(d, y) for d in ds, y in ys]
    n = length(ys)
    # reference: plain forward recursion, exact because BigFloat exponents do not underflow
    ref(v, Pt, E) = log(sum(foldl((w, t) -> (Pt(t)' * w) .* exp.(E[:, t]), 1:n; init = v)))
    ll = Float64(ref(big.(v0), t -> big.(P), big.(Ev)))
    @test NoLimits._hmm_dt_forward_ll(v0, fill(P, n), Ev, obs) ≈ ll rtol = 1.0e-12

    # adjoints of v0, P and the emissions; P[2, 1] = 0 blocks a path e^900 times better (derivative capped)
    x = [v0; vec(P); vec(Ev[:, obs])]
    full(E) = [obs[t] ? E[k, sum(obs[1:t])] : zero(eltype(E)) for k in 1:2, t in 1:n]
    f(z) = ref(z[1:2], t -> reshape(z[3:6], 2, 2), full(reshape(z[7:end], 2, :)))
    g = ForwardDiff.gradient(f, big.(x))
    l, vb, Pb, Eb = NoLimits._hmm_dt_filter_values(x, ones(Int, n), [1], obs, 2, Float64)
    keep = setdiff(eachindex(x), 4)
    @test l ≈ ll rtol = 1.0e-12
    @test [vb; vec(Pb[1]); vec(Eb[:, obs])][keep] ≈ Float64.(g[keep]) rtol = 1.0e-10
    @test all(isfinite, Pb[1])
    # nested derivatives: forward mode through the filter agrees with its own adjoint
    val(z) = NoLimits._hmm_dt_filter_values(z, ones(Int, n), [1], obs, 2, eltype(z))[1]
    @test ForwardDiff.gradient(val, x)[7:end] ≈ vec(Eb[:, obs]) rtol = 1.0e-10
    # later rows that prefer the lost state by c log units: 500 needs no log space, 600 takes it, from 950 on the state matters
    later = findall(obs)[3:end]
    shifted(c) = (Es = copy(Ev); Es[2, later] .= Ev[1, later] .- c / length(later); Es)
    for c in (300, 500, 600, 950, 1200)
        xc = [v0; vec(P); vec(shifted(c)[:, obs])]
        gc = ForwardDiff.gradient(f, big.(xc))
        lc, _, Pc, Ec = NoLimits._hmm_dt_filter_values(xc, ones(Int, n), [1], obs, 2, Float64)
        @test lc ≈ Float64(f(big.(xc))) rtol = 1.0e-12
        @test NoLimits._hmm_dt_forward_ll(v0, fill(P, n), shifted(c), obs) ≈ lc rtol = 1.0e-12
        @test Pc[1][1, 2] - Pc[1][1, 1] ≈ Float64(gc[5] - gc[3]) rtol = 1.0e-10
        @test vec(Ec[:, obs]) ≈ Float64.(gc[7:end]) rtol = 1.0e-10
        @test NoLimits._hmm_dt_filter_values(Float32.(xc), ones(Int, n), [1], obs, 2, Float32)[1] ≈ lc rtol = 1.0e-5
    end
    # no log space for a state that is reached again, or that the data do not ask for
    @test NoLimits._hmm_lost(-700.0, [0.5, 0.5], [0.0, -900.0], log(0.5)) == -700
    @test NoLimits._hmm_lost(-700.0, [0.0, 1.0], [-900.0, 0.0], 0.0) == -700
    @test NoLimits._hmm_lost(-700.0, [0.0, 1.0], [0.0, -600.0], -600.0) > NoLimits._hmm_lost_max(Float64)

    # an observation that is impossible under the leading state only
    @test NoLimits._hmm_dt_forward_ll(v0, fill(P, n), [Ev[1:1, :]; [Ev[2, 1:(n - 1)]; -Inf]'], obs) ≈
        Float64(ref(big.(v0), t -> big.(P), big.([Ev[1:1, :]; [Ev[2, 1:(n - 1)]; -Inf]']))) rtol = 1.0e-12

    # SAEM's smoothing step: state and transition probabilities against the enumerated paths
    dists = [DiscreteTimeDiscreteStatesHMM(P, ds, Categorical(v0)) for _ in 1:n]
    γ, ξ, ok = NoLimits._saem_hmm_forward_backward(dists, ys, Float64)
    γref, ξref = zeros(BigFloat, 2, n), zeros(BigFloat, 2, 2)
    for path in Iterators.product(ntuple(_ -> 1:2, n)...)
        s = (1, path...)
        w = prod(big(P[s[t], s[t + 1]]) * exp(big(Ev[s[t + 1], t])) for t in 1:n)
        for t in 1:n
            γref[s[t + 1], t] += w
            ξref[s[t], s[t + 1]] += w
        end
    end
    z = sum(γref[:, 1])
    @test ok
    @test γ ≈ Float64.(γref ./ z) atol = 1.0e-12
    @test ξ ≈ Float64.(ξref ./ z) atol = 1.0e-12

    # densities relative to a state that cannot be reached: the weights of the others underflow
    γ, _, ok = NoLimits._saem_hmm_forward_backward(
        [DiscreteTimeDiscreteStatesHMM([0.5 0.5 0.0; 0.0 0.5 0.5; 0.0 0.0 1.0], Normal.((0.0, -0.026, 38.56), 1.0), Categorical([1.0, 0.0, 0.0]))],
        [38.56], Float64
    )
    @test ok
    @test γ[1] / γ[2] ≈ exp(0.026 * 38.56 + 0.026^2 / 2) rtol = 1.0e-10
    ds = fill(DiscreteTimeDiscreteStatesHMM([1.0 0.0; 0.0 1.0], Normal.((0.0, 28.3), 1.0), Categorical([1.0, 0.0])), 2)
    γ, ξ, ok = NoLimits._saem_hmm_forward_backward(ds, [28.3, 28.3], Float64)
    @test ok && γ ≈ [1.0 1.0; 0.0 0.0] && ξ ≈ [2.0 0.0; 0.0 0.0]

    # continuous time: generator with an absorbing state, exp(QΔ) in closed form. The absorbing
    # state is the last or the first one, and at a = 150 a step has more than 200 expected jumps.
    a, Δ = 0.05, [1.0, 0.5, 1.0, 2.0, 1.0, 1.0, 0.5, 1.0, 2.0]
    Q(a) = [-a a; zero(a) zero(a)]
    E(a, d) = [exp(-a * d) -expm1(-a * d); zero(a) one(a)]
    for r in (a, 150.0), o in ([1, 2], [2, 1]), Ex in (Ev, shifted(500), shifted(600), shifted(1200))
        lla(a) = ref(big.(v0), t -> E(a, big(Δ[t])), big.(Ex))
        lr, Qo, Evo = Float64(lla(big(r))), Q(r)[o, o], Ex[o, :]
        @test NoLimits._hmm_ct_forward_ll(v0[o], Qo, Δ, :auto, Evo, obs) ≈ lr rtol = 1.0e-12
        lc, _, G, Ec = NoLimits._hmm_ct_filter_values([v0[o]; vec(Qo); Δ; vec(Evo[:, obs])], n, 2, :auto, obs, Float64)
        @test lc ≈ lr rtol = 1.0e-12
        @test G[o, o][1, 2] - G[o, o][1, 1] ≈ Float64(ForwardDiff.derivative(lla, big(r))) rtol = 1.0e-10
        @test sum(Ec[:, 2]) ≈ 1
    end

    # derivatives of the adjoints (Laplace's Hessian and its gradient) where state 1 falls c log units behind
    # and the last row brings it back: the quotients of the reverse pass must not overflow
    d1(g, x) = ForwardDiff.derivative(g, x)
    d2(g, x) = d1(z -> d1(g, z), x)
    dir = sin.(1:(2 * count(obs)))
    for c in (200, 370, 500, 650)
        Ec = copy(Ev)
        Ec[1, 2:n] .= Ev[2, 2:n]
        Ec[1, 2] -= c
        Ec[1, n] += c
        em(ε) = vec(Ec[:, obs]) .+ ε .* dir
        dt(ε) = NoLimits._hmm_dt_filter_values([v0; vec(P); em(ε)], ones(Int, n), [1], obs, 2, typeof(ε))[4]
        ct(ε) = NoLimits._hmm_ct_filter_values([v0; vec(Q(a)); Δ; em(ε)], n, 2, :auto, obs, typeof(ε))[4]
        for (h, Pt) in ((dt, t -> big.(P)), (ct, t -> E(big(a), big(Δ[t]))))
            href(ε) = ForwardDiff.gradient(z -> ref(big.(v0), Pt, full(reshape(z, 2, :))), em(ε))
            @test vec(d1(h, 0.0)[:, obs]) ≈ Float64.(d1(href, big(0.0))) rtol = 1.0e-10
            @test vec(d2(h, 0.0)[:, obs]) ≈ Float64.(d2(href, big(0.0))) rtol = 1.0e-10
        end
    end

    # Laplace's derivatives in η, which does not enter Q, belong to the same paths as the value
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.05, scale = :log)
        end
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @formulas begin
            Q = [-a a; zero(a) zero(a)]
            y ~ ContinuousTimeDiscreteStatesHMM(Q, (Poisson(2 * exp(η)), Poisson(200 * exp(η))), Categorical([1.0, 0.0]), dt)
        end
    end
    # beside an outcome that depends on the rows before
    car1 = @Model model begin
        @formulas begin
            w ~ CAR1(η, 0.5, 2.0, t)
        end
    end
    ws, V = sin.(1:n), [0.25 * exp(-abs(p - q) / 2) for p in cumsum(Δ), q in cumsum(Δ)]
    lw(η) = -((ws .- η)' * inv(V) * (ws .- η) + logdet(2π * V)) / 2
    lp(m, y, η) = ismissing(y) ? zero(η) : y * (log(m) + η) - m * exp(η) - log(factorial(big(y)))
    # state 1 is needed again, or not
    for (md, other) in ((model, zero), (car1, lw)), ys in (ys, [3, 2, 250, missing, 210, 190, 205, 200, 180])
        dm = DataModel(md, DataFrame(ID = 1, t = cumsum(Δ), dt = Δ, y = ys, w = ws); primary_id = :ID, time_col = :t)
        θ, cache = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed), build_ll_cache(dm)
        fη(η) = NoLimits._loglikelihood_individual(dm, 1, θ, ComponentArray(η = η), cache)
        fref(η) = ref(big.(v0), t -> E(big(a), big(Δ[t])), [lp(m, y, η) for m in (big(2), big(200)), y in ys]) + other(η)
        for η in (0.0, 0.1)
            @test fη(η) ≈ Float64(fref(big(η))) rtol = 1.0e-10
            @test ForwardDiff.derivative(fη, η) ≈ Float64(ForwardDiff.derivative(fref, big(η))) rtol = 1.0e-10
            @test d2(fη, η) ≈ Float64(d2(fref, big(η))) rtol = 1.0e-10
        end
    end
end
