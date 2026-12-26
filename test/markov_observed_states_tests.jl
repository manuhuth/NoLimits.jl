using Test
using NoLimits
using DataFrames
using Distributions
using ForwardDiff
using ComponentArrays
using Turing
using Random
using MCMCChains
using LinearAlgebra

# ── Manual forward-filter reference ────────────────────────────────────────────
# Mirrors the estimation path: propagate initial_dist one step, apply one-hot
# posterior after observing a state, predicted distribution for missing.
function _recursive_markov_loglikelihood(dists, ys)
    prior = nothing
    ll = 0.0
    for (dist, y) in zip(dists, ys)
        dist_use = prior === nothing ? dist : NoLimits._hmm_with_initial_probs(dist, prior)
        if ismissing(y)
            prior = probabilities_hidden_states(dist_use)
        else
            ll += logpdf(dist_use, y)
            prior = posterior_hidden_states(dist_use, y)
        end
    end
    return ll
end

# ── CT-only: hidden-state propagation vs matrix exponential ───────────────────
@testset "CT observed MC: acyclic Q pathsum matches matrix exponential" begin
    λ12, λ13, λ23 = 0.4, 0.2, 0.7
    Q = [
        -(λ12 + λ13) λ12 λ13
        0.0 -λ23 λ23
        0.0 0.0 0.0
    ]
    init = Categorical([1.0, 0.0, 0.0])
    dt = 1.7

    dist = ContinuousTimeObservedStatesMarkovModel(Q, init, dt)

    p_pathsum = probabilities_hidden_states(dist)
    p_expm = exp(transpose(Q) * dt) * init.p

    @test isapprox(p_pathsum, p_expm; rtol = 1.0e-9, atol = 1.0e-10)
    @test isapprox(sum(p_pathsum), 1.0; atol = 1.0e-12)

    # Progressive chains against the closed form in 256-bit arithmetic: short gaps and close
    # rates make the Float64 path sum cancel, and tiny rates must not be dropped.
    function chain_ref(rates, dt)
        return setprecision(BigFloat, 256) do
            λb = [big.(rates); big(0.0)]
            Float64.(
                [
                    prod(λb[1:(j - 1)]; init = big(1.0)) * sum(
                            exp(-λb[k] * big(dt)) /
                            prod((λb[l] - λb[k] for l in 1:j if l != k); init = big(1.0))
                            for k in 1:j
                        ) for j in eachindex(λb)
                ]
            )
        end
    end
    function chain_p(rates, dt)
        m = length(rates) + 1
        Qc = zeros(m, m)
        for k in eachindex(rates)
            Qc[k, k] = -rates[k]
            Qc[k, k + 1] = rates[k]
        end
        return probabilities_hidden_states(
            ContinuousTimeObservedStatesMarkovModel(Qc, Categorical([1.0; zeros(m - 1)]), dt)
        )
    end
    for (rates, dt) in (
            ([1.0, 2.0, 3.0, 4.0, 5.0], 1.0e-3),
            ([2.0 + 1.0e-3 * (k - 1) for k in 1:6], 0.5),
            ([3.0e-11, 8.0e-11], 2.0e10),
            ([3.0e-11, 8.0e-11] .* 3600, 2.0e10 / 3600),
        )
        p = chain_p(rates, dt)
        pr = chain_ref(rates, dt)
        @test all(>=(0), p)
        @test maximum(abs.(p .- pr) ./ pr) < 1.0e-6
    end

    # An explicit :pathsum throws on an ill-conditioned alternating sum instead of returning
    # wrong probabilities, and names the alternatives (#508).
    for (rates, dt) in (([1.0, 2.0, 3.0, 4.0, 5.0], 1.0e-3), ([2.0 + 1.0e-3 * (k - 1) for k in 1:6], 0.5))
        m = length(rates) + 1
        Qc = zeros(m, m)
        for k in eachindex(rates)
            Qc[k, k] = -rates[k]
            Qc[k, k + 1] = rates[k]
        end
        dc = ContinuousTimeObservedStatesMarkovModel(Qc, Categorical([1.0; zeros(m - 1)]), dt; propagation_mode = :pathsum)
        @test_throws ErrorException probabilities_hidden_states(dc)
        @test_throws r"propagation_mode = :auto" probabilities_hidden_states(dc)
    end
    @test probabilities_hidden_states(ContinuousTimeObservedStatesMarkovModel(Q, init, dt; propagation_mode = :pathsum)) ≈ p_expm rtol = 1.0e-9

    # Explicit :pathsum drops a negligible resonance term (equal exit rates, ancestor mass
    # 1e-12) in any time unit.
    Qe = [-1.0 1.0 0.0; 0.0 -1.0 1.0; 0.0 0.0 0.0]
    pe0 = [1.0e-12, 1 - 1.0e-12, 0.0]
    for s in (1.0, 1.0e-6, 1.0e6)
        pe = NoLimits._ct_hmm_probabilities_hidden_states(Qe .* s, pe0, 0.7 / s; mode = :pathsum)
        @test pe ≈ exp(transpose(Qe) * 0.7) * pe0 atol = 1.0e-10
        dlog3(mode) = ForwardDiff.derivative(s) do k
            log(NoLimits._ct_hmm_probabilities_hidden_states(Qe .* k, pe0, 0.7 / s; mode)[3])
        end
        @test dlog3(:pathsum) ≈ dlog3(:expv) rtol = 1.0e-9
    end

    # Derivatives up to the fourth, as in the exact Laplace Hessian, at close exit rates: they
    # lose their digits in the path sum long before the probabilities do.
    nest(f, x, n) = n == 0 ? f(x) : ForwardDiff.derivative(y -> nest(f, y, n - 1), x)
    d(mode, gap, n; kw...) = nest(0.0, n) do u
        k1, k2, o = exp(u), exp(gap + u / 3), zero(u)
        p = NoLimits._ct_hmm_probabilities_hidden_states([-k1 k1 o; o -k2 k2; o o o], [1.0, 0.0, 0.0], 0.5; mode, kw...)
        log(p[2])
    end
    for gap in (2.0e-4, 1.0e-3, 1.0e-2, 0.1), n in 1:4
        @test d(:auto, gap, n) ≈ d(:expv, gap, n) rtol = 1.0e-4
        # explicit :pathsum gives up only for a Hessian, and only where it would be wrong
        gap >= 1.0e-2 && @test d(:pathsum, gap, n) ≈ d(:expv, gap, n) rtol = 1.0e-3
    end
    @test isfinite(d(:pathsum, 2.0e-4, 3))
    @test_throws ErrorException d(:pathsum, 2.0e-4, 4)
    @test_throws ErrorException d(:pathsum, 2.0e-4, 3; adjoint = true)
    # A coefficient that is zero only in value, 0.5 - 0.5k1 / (k2 - k1) at (1, 2), has derivatives.
    z(mode, k3, n) = nest(0.0, n) do u
        k1, k2, o = exp(u), 2 * one(u), zero(u)
        Qz = [-k1 k1 o o; o -k2 k2 o; o o -k3 k3; o o o o]
        log(NoLimits._ct_hmm_probabilities_hidden_states(Qz, [0.5, 0.5, 0.0, 0.0], 0.7; mode)[3])
    end
    for k3 in (2.0, 2.1), n in 1:4
        @test z(:auto, k3, n) ≈ z(:expv, k3, n) rtol = 1.0e-6
    end
    @test_throws ErrorException z(:pathsum, 2.01, 4)
end

@testset "CT observed MC: cyclic Q auto mode is consistent with matrix exponential" begin
    λ12, λ23, λ31 = 0.4, 0.6, 0.5
    Q = [
        -λ12 λ12 0.0
        0.0 -λ23 λ23
        λ31 0.0 -λ31
    ]
    init = Categorical([0.7, 0.2, 0.1])
    dt = 0.9

    dist = ContinuousTimeObservedStatesMarkovModel(Q, init, dt)
    p = probabilities_hidden_states(dist)
    p_expm = exp(transpose(Q) * dt) * init.p

    @test isapprox(p, p_expm; rtol = 1.0e-10, atol = 1.0e-12)
end

# ── Shared standalone tests ────────────────────────────────────────────────────
# Each variant: (testset label, constructor closure taking init [+ labels]).
markov_variants = (
    (
        "DT observed MC",
        (init, lbls...) -> DiscreteTimeObservedStatesMarkovModel(
            [0.8 0.2; 0.3 0.7], init, lbls...
        ),
    ),
    (
        "CT observed MC",
        (init, lbls...) -> ContinuousTimeObservedStatesMarkovModel(
            [-1.0 1.0; 0.5 -0.5], init, 0.5, lbls...
        ),
    ),
)

for (label, mk) in markov_variants
    @testset "$label: symbol labels" begin
        labels = [:healthy, :sick]
        dist = mk(Categorical([1.0, 0.0]), labels)

        p = probabilities_hidden_states(dist)
        @test isapprox(logpdf(dist, :healthy), log(p[1]); atol = 1.0e-12)
        @test isapprox(logpdf(dist, :sick), log(p[2]); atol = 1.0e-12)
        @test logpdf(dist, :unknown) == -Inf

        @test posterior_hidden_states(dist, :healthy) ≈ [1.0, 0.0]
        @test posterior_hidden_states(dist, :sick) ≈ [0.0, 1.0]

        y = rand(Random.Xoshiro(1), dist)
        @test y ∈ labels

        @test_throws ArgumentError mean(dist)
        @test_throws ArgumentError var(dist)
        # cdf is only defined for Real-valued y; calling with Symbol gives MethodError
        @test_throws MethodError cdf(dist, :healthy)
    end

    @testset "$label: set-valued observations" begin
        dist = coarsed(mk(Categorical([1.0, 0.0])))
        p = probabilities_hidden_states(dist)

        @test isapprox(logpdf(dist, [1, 2]), log(1.0); atol = 1.0e-12)
        @test isapprox(logpdf(dist, [2, 99]), log(p[2]); atol = 1.0e-12)
        @test logpdf(dist, [99, 100]) == -Inf

        @test isapprox(posterior_hidden_states(dist, [1, 2]), p; atol = 1.0e-12)
        @test isapprox(posterior_hidden_states(dist, [2, 99]), [0.0, 1.0]; atol = 1.0e-12)
        @test isapprox(posterior_hidden_states(dist, [99, 100]), [0.0, 0.0]; atol = 1.0e-12)
    end

    @testset "$label: set-valued observations require coarsed wrapper" begin
        dist = mk(Categorical([1.0, 0.0]))

        err = try
            logpdf(dist, [1, 2])
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("coarsed", sprint(showerror, err))
        @test_throws ErrorException posterior_hidden_states(dist, [1, 2])
    end
end

# ── Variant-specific standalone tests ──────────────────────────────────────────
@testset "DT observed MC: probabilities_hidden_states and posterior_hidden_states" begin
    T = [0.8 0.2; 0.3 0.7]
    init = Categorical([1.0, 0.0])  # certainty in state 1
    dist = DiscreteTimeObservedStatesMarkovModel(T, init)

    # After one step from state 1: [0.8, 0.2]
    p = probabilities_hidden_states(dist)
    @test isapprox(p, [0.8, 0.2]; atol = 1.0e-12)

    # After one step from state 2: [0.3, 0.7]
    dist2 = DiscreteTimeObservedStatesMarkovModel(T, Categorical([0.0, 1.0]))
    p2 = probabilities_hidden_states(dist2)
    @test isapprox(p2, [0.3, 0.7]; atol = 1.0e-12)
    π = [0.6, 0.4]
    @test probabilities_hidden_states(DiscreteTimeObservedStatesMarkovModel(T, Categorical(π))) ≈ transpose(T) * π

    # posterior_hidden_states is one-hot
    post1 = posterior_hidden_states(dist, 1)
    @test isapprox(post1, [1.0, 0.0]; atol = 1.0e-12)
    post2 = posterior_hidden_states(dist, 2)
    @test isapprox(post2, [0.0, 1.0]; atol = 1.0e-12)

    # logpdf is log of predicted probability for the observed state
    @test isapprox(logpdf(dist, 1), log(0.8); atol = 1.0e-12)
    @test isapprox(logpdf(dist, 2), log(0.2); atol = 1.0e-12)

    # State not in labels → -Inf
    @test logpdf(dist, 99) == -Inf
end

@testset "DT observed MC: mean/var/cdf for integer labels" begin
    T = [0.8 0.2; 0.3 0.7]
    dist = DiscreteTimeObservedStatesMarkovModel(T, Categorical([1.0, 0.0]))
    p = probabilities_hidden_states(dist)  # [0.8, 0.2]

    @test isapprox(mean(dist), 0.8 * 1 + 0.2 * 2; atol = 1.0e-12)
    @test isapprox(
        var(dist), 0.8 * (1 - mean(dist))^2 + 0.2 * (2 - mean(dist))^2; atol = 1.0e-12
    )
    @test isapprox(cdf(dist, 1), 0.8; atol = 1.0e-12)
    @test isapprox(cdf(dist, 2), 1.0; atol = 1.0e-12)
    @test isapprox(cdf(dist, 0), 0.0; atol = 1.0e-12)
end

@testset "CT observed MC: probabilities_hidden_states and posterior_hidden_states" begin
    Q = [-1.0 1.0; 0.5 -0.5]
    init = Categorical([1.0, 0.0])
    dt = 0.5
    dist = ContinuousTimeObservedStatesMarkovModel(Q, init, dt)

    p = probabilities_hidden_states(dist)
    @test isapprox(sum(p), 1.0; atol = 1.0e-12)
    @test all(>=(0), p)
    @test p ≈ transpose(exp(Q * dt)) * init.p

    # posterior is one-hot
    @test isapprox(posterior_hidden_states(dist, 1), [1.0, 0.0]; atol = 1.0e-12)
    @test isapprox(posterior_hidden_states(dist, 2), [0.0, 1.0]; atol = 1.0e-12)

    # logpdf matches log(p[idx])
    @test isapprox(logpdf(dist, 1), log(p[1]); atol = 1.0e-12)
    @test isapprox(logpdf(dist, 2), log(p[2]); atol = 1.0e-12)
    @test logpdf(dist, 99) == -Inf
end

@testset "CT observed MC: mean/var/cdf for integer labels" begin
    Q = [-1.0 1.0; 0.5 -0.5]
    dist = ContinuousTimeObservedStatesMarkovModel(Q, Categorical([1.0, 0.0]), 0.5)
    p = probabilities_hidden_states(dist)

    @test isapprox(mean(dist), p[1] * 1 + p[2] * 2; atol = 1.0e-12)
    μ = mean(dist)
    @test isapprox(var(dist), p[1] * (1 - μ)^2 + p[2] * (2 - μ)^2; atol = 1.0e-12)
    @test isapprox(cdf(dist, 1), p[1]; atol = 1.0e-12)
    @test isapprox(cdf(dist, 2), 1.0; atol = 1.0e-12)
    @test isapprox(cdf(dist, 0), 0.0; atol = 1.0e-12)
end

# ── DT integration tests (DataModel plumbing, no dt covariate) ─────────────────
@testset "DT observed MC: forward-filter loglikelihood correctness" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            T_mat = [0.7 0.3; 0.2 0.8]
            y ~ DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.6, 0.4]))
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = [1, 2, 1, 2]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())

    dist_ref = DiscreteTimeObservedStatesMarkovModel(
        [0.7 0.3; 0.2 0.8],
        Categorical([0.6, 0.4])
    )
    expected = _recursive_markov_loglikelihood(fill(dist_ref, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "DT observed MC: missing observations propagate state" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            T_mat = [0.7 0.3; 0.2 0.8]
            y ~ DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.6, 0.4]))
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = Union{Missing, Int}[1, missing, missing, 2]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())

    dist_ref = DiscreteTimeObservedStatesMarkovModel(
        [0.7 0.3; 0.2 0.8],
        Categorical([0.6, 0.4])
    )
    expected = _recursive_markov_loglikelihood(fill(dist_ref, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "DT observed MC: transition probabilities that read a differential equation" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            k = RealNumber(0.5)
        end
        @DifferentialEquation begin
            D(c) ~ -k * c
        end
        @initialDE begin
            c = 1.0
        end
        @formulas begin
            p = 0.5 * c(t)
            y ~ DiscreteTimeObservedStatesMarkovModel([1 - p p; p 1 - p], Categorical([0.6, 0.4]))
        end
    end
    df = DataFrame(ID = fill(1, 4), t = 0.0:3.0, y = [1, 2, 2, 1])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    dists = map(df.t) do t
        p = 0.5 * exp(-0.5t)
        DiscreteTimeObservedStatesMarkovModel([1 - p p; p 1 - p], Categorical([0.6, 0.4]))
    end
    @test NoLimits.loglikelihood(dm, θ, ComponentArray()) ≈
        _recursive_markov_loglikelihood(dists, df.y) atol = 1.0e-4
end

@testset "DT observed MC: set-valued labels through DataModel" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            T_mat = [0.7 0.3; 0.2 0.8]
            y ~ coarsed(
                DiscreteTimeObservedStatesMarkovModel(
                    T_mat, Categorical([0.6, 0.4])
                )
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = Any[[1], [1, 2], missing, [2]]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())

    dist_ref = coarsed(
        DiscreteTimeObservedStatesMarkovModel(
            [0.7 0.3; 0.2 0.8],
            Categorical([0.6, 0.4])
        )
    )
    expected = _recursive_markov_loglikelihood(fill(dist_ref, nrow(df)), df.y)

    @test isfinite(ll)
    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "DT observed MC: DataModel set-valued labels require coarsed wrapper" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            T_mat = [0.7 0.3; 0.2 0.8]
            y ~ DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.6, 0.4]))
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = Any[[1], [1, 2], missing, [2]]
    )

    err = try
        DataModel(model, df; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("non-coarsed", sprint(showerror, err))
end

@testset "DT observed MC: DataModel coarsed model requires AbstractVector observations" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            T_mat = [0.7 0.3; 0.2 0.8]
            y ~ coarsed(
                DiscreteTimeObservedStatesMarkovModel(
                    T_mat, Categorical([0.6, 0.4])
                )
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = Union{Missing, Int}[1, 2, missing, 2]
    )

    err = try
        DataModel(model, df; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin(
        "all non-missing observations must be AbstractVectors", sprint(showerror, err)
    )
end

@testset "DT observed MC: symbol labels through DataModel" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            T_mat = [0.7 0.3; 0.2 0.8]
            y ~ DiscreteTimeObservedStatesMarkovModel(
                T_mat,
                Categorical([0.6, 0.4]),
                [:healthy, :sick]
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = [:healthy, :sick, :healthy]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())

    dist_ref = DiscreteTimeObservedStatesMarkovModel(
        [0.7 0.3; 0.2 0.8],
        Categorical([0.6, 0.4]),
        [:healthy, :sick]
    )
    expected = _recursive_markov_loglikelihood(fill(dist_ref, 3), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)

    # a label that is not a number has a score, but no residual
    r = get_residuals(dm)
    @test -sum(r.logscore) ≈ expected atol = 1.0e-12
    @test all(ismissing, [r.y; r.fitted; r.pit; r.res_quantile; r.res_raw; r.res_pearson])

    sets = @Model model begin
        @formulas begin
            y ~ coarsed(DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.6, 0.4]), [:healthy, :sick]))
        end
    end
    ys = [[:healthy], [:healthy, :sick], [:sick]]
    r = get_residuals(DataModel(sets, DataFrame(ID = 1, t = df.t, y = ys); primary_id = :ID, time_col = :t))
    # forward probabilities of the states, restricted to the set of each row
    p = foldl((p, set) -> ([0.7 0.2; 0.3 0.8] * p) .* in.([:healthy, :sick], Ref(set)), ys; init = [0.6, 0.4])
    @test -sum(r.logscore) ≈ log(sum(p)) atol = 1.0e-12
    @test all(ismissing, r.y)
end

@testset "DT observed MC: ForwardDiff gradient through transition parameters" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p12_r = RealNumber(0.0)
            p21_r = RealNumber(0.0)
        end

        @formulas begin
            p12 = 1 / (1 + exp(-p12_r))
            p21 = 1 / (1 + exp(-p21_r))
            T_mat = [
                1 - p12 p12;
                p21 1 - p21
            ]
            y ~ DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.5, 0.5]))
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = [1, 2, 1, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    g = ForwardDiff.gradient(x -> NoLimits.loglikelihood(dm, x, ComponentArray()), θ0)

    @test length(g) == length(θ0)
    @test all(isfinite, g)
end

@testset "DT observed MC: MLE/MAP/MCMC" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p12_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
            p21_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
        end

        @formulas begin
            p12 = 0.8 / (1 + exp(-p12_r)) + 0.1
            p21 = 0.8 / (1 + exp(-p21_r)) + 0.1
            T_mat = [
                1 - p12 p12;
                p21 1 - p21
            ]
            y ~ DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.5, 0.5]))
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        y = [1, 2, 1, 2, 2, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res_mle = fit_model(dm, NoLimits.MLE(optim_kwargs = (; iterations = 5)))
    @test res_mle isa FitResult

    res_map = fit_model(dm, NoLimits.MAP(optim_kwargs = (; iterations = 5)))
    @test res_map isa FitResult

    res_mcmc = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res_mcmc isa FitResult
    @test NoLimits.get_chain(res_mcmc) isa MCMCChains.Chains
end

@testset "DT observed MC: random effects — Laplace and SAEM smoke test" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p12_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
            p21_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            p12 = 0.8 / (1 + exp(-clamp(p12_r + η, -2.0, 2.0))) + 0.1
            p21 = 0.8 / (1 + exp(-clamp(p21_r, -2.0, 2.0))) + 0.1
            T_mat = [
                1 - p12 p12;
                p21 1 - p21
            ]
            y ~ DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.5, 0.5]))
        end
    end

    df = DataFrame(
        ID = [:A, :A, :A, :B, :B, :B],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        y = [1, 2, 1, 2, 2, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res_lap = fit_model(
        dm,
        NoLimits.Laplace(;
            optim_kwargs = (maxiters = 2,),
            inner_kwargs = (maxiters = 2,),
            multistart_n = 2, multistart_k = 2
        )
    )
    @test res_lap isa FitResult
    re = NoLimits.get_random_effects(dm, res_lap)
    @test re isa NamedTuple

    res_saem = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            mcmc_steps = 1, q_store_max = 2, maxiters = 2, progress = false, builtin_stats = :auto
        );
        rng = Random.Xoshiro(42)
    )
    @test res_saem isa FitResult
end

@testset "DT observed MC: simulate_data round-trip" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
        end

        @fixedEffects begin
            p12_r = RealNumber(0.0)
            p21_r = RealNumber(0.0)
        end

        @formulas begin
            p12 = 0.8 / (1 + exp(-p12_r)) + 0.1
            p21 = 0.8 / (1 + exp(-p21_r)) + 0.1
            T_mat = [
                1 - p12 p12;
                p21 1 - p21
            ]
            y ~ DiscreteTimeObservedStatesMarkovModel(T_mat, Categorical([0.5, 0.5]))
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        y = Union{Missing, Int}[missing, missing, missing, missing, missing, missing]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = Random.Xoshiro(7), replace_missings = true)

    @test sim isa DataFrame
    @test !any(ismissing, sim.y)
    @test all(v -> v ∈ [1, 2], sim.y)

    # Can refit simulated data
    dm_sim = DataModel(model, sim; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm_sim.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm_sim, θ0, ComponentArray())
end

# ── CT integration tests (DataModel plumbing with dt covariate) ────────────────
@testset "CT observed MC: forward-filter loglikelihood correctness" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            Q = [-1.0 1.0; 0.5 -0.5]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q, Categorical([0.6, 0.4]), dt)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        dt = fill(1.0, 4),
        y = [1, 2, 1, 2]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())

    dist_ref = ContinuousTimeObservedStatesMarkovModel(
        [-1.0 1.0; 0.5 -0.5],
        Categorical([0.6, 0.4]),
        1.0
    )
    expected = _recursive_markov_loglikelihood(fill(dist_ref, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "CT observed MC: missing observations propagate state" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            Q = [-1.0 1.0; 0.5 -0.5]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q, Categorical([0.6, 0.4]), dt)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        dt = fill(1.0, 4),
        y = Union{Missing, Int}[1, missing, missing, 2]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())

    dist_ref = ContinuousTimeObservedStatesMarkovModel(
        [-1.0 1.0; 0.5 -0.5],
        Categorical([0.6, 0.4]),
        1.0
    )
    expected = _recursive_markov_loglikelihood(fill(dist_ref, nrow(df)), df.y)

    @test isapprox(ll, expected; atol = 1.0e-12)
end

@testset "CT observed MC: set-valued labels through DataModel" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            Q = [-1.0 1.0; 0.5 -0.5]
            y ~ coarsed(
                ContinuousTimeObservedStatesMarkovModel(
                    Q, Categorical([0.6, 0.4]), dt
                )
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        dt = fill(1.0, 4),
        y = Any[[1], [1, 2], missing, [2]]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(dm.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())

    dist_ref = coarsed(
        ContinuousTimeObservedStatesMarkovModel(
            [-1.0 1.0; 0.5 -0.5],
            Categorical([0.6, 0.4]),
            1.0
        )
    )
    expected = _recursive_markov_loglikelihood(fill(dist_ref, nrow(df)), df.y)

    @test isfinite(ll)
    @test isapprox(ll, expected; atol = 1.0e-12)

    # set-valued cells: only the logscore is defined, other residuals are missing (#483)
    res = fit_model(dm, NoLimits.MLE(; optim_kwargs = (; maxiters = 2)))
    r = get_residuals(res)
    obs = .!ismissing.(r.y)
    @test count(obs) == 3
    @test all(isfinite, r.logscore[obs])
    @test all(ismissing, r.fitted) && all(ismissing, r.pit) && all(ismissing, r.res_quantile)
    # the observation-distribution plot draws the base pmf over the states
    @test NoLimits._marginal_obs_dist(dist_ref, :y, nothing, 1) === dist_ref.base_dist
end

@testset "CT observed MC: DataModel set-valued labels require coarsed wrapper" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            Q = [-1.0 1.0; 0.5 -0.5]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q, Categorical([0.6, 0.4]), dt)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        dt = fill(1.0, 4),
        y = Any[[1], [1, 2], missing, [2]]
    )

    err = try
        DataModel(model, df; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("non-coarsed", sprint(showerror, err))
end

@testset "CT observed MC: DataModel coarsed model requires AbstractVector observations" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @formulas begin
            Q = [-1.0 1.0; 0.5 -0.5]
            y ~ coarsed(
                ContinuousTimeObservedStatesMarkovModel(
                    Q, Categorical([0.6, 0.4]), dt
                )
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        dt = fill(1.0, 4),
        y = Union{Missing, Int}[1, 2, missing, 2]
    )

    err = try
        DataModel(model, df; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin(
        "all non-missing observations must be AbstractVectors", sprint(showerror, err)
    )
end

@testset "CT observed MC: ForwardDiff gradient through rate parameters" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            λ12_r = RealNumber(0.0)
            λ21_r = RealNumber(0.0)
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            Q = [-λ12 λ12; λ21 -λ21]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q, Categorical([0.5, 0.5]), dt)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        dt = fill(1.0, 4),
        y = [1, 2, 1, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    g = ForwardDiff.gradient(x -> NoLimits.loglikelihood(dm, x, ComponentArray()), θ0)

    @test length(g) == length(θ0)
    @test all(isfinite, g)
end

@testset "CT observed MC: numerical stability — long sequence, small dt" begin
    Q = [-2.0 2.0; 1.0 -1.0]
    init = Categorical([1.0 - 1.0e-8, 1.0e-8])
    dt = 0.12

    dist = ContinuousTimeObservedStatesMarkovModel(Q, init, dt)
    ys = repeat([1, 2], 25)  # 50 observations

    ll = _recursive_markov_loglikelihood(fill(dist, length(ys)), ys)

    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            λ12_r = RealNumber(0.0)
            λ21_r = RealNumber(0.0)
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            Q_m = [-λ12 λ12; λ21 -λ21]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q_m, Categorical([0.5, 0.5]), dt)
        end
    end

    n = 50
    df = DataFrame(
        ID = ones(Int, n),
        t = Float64.(0:(n - 1)) .* dt,
        dt = fill(dt, n),
        y = repeat([1, 2], n ÷ 2)
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm.model.fixed.fixed)
    g = ForwardDiff.gradient(x -> NoLimits.loglikelihood(dm, x, ComponentArray()), θ0)

    @test all(isfinite, g)
end

@testset "CT observed MC: MLE/MAP/MCMC" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            λ12_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
            λ21_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
        end

        @formulas begin
            λ12 = exp(clamp(λ12_r, -2.0, 2.0))
            λ21 = exp(clamp(λ21_r, -2.0, 2.0))
            Q = [-λ12 λ12; λ21 -λ21]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q, Categorical([0.5, 0.5]), dt)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        dt = fill(1.0, 6),
        y = [1, 2, 1, 2, 2, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res_mle = fit_model(dm, NoLimits.MLE(optim_kwargs = (; iterations = 5)))
    @test res_mle isa FitResult

    res_map = fit_model(dm, NoLimits.MAP(optim_kwargs = (; iterations = 5)))
    @test res_map isa FitResult

    res_mcmc = fit_model(
        dm,
        NoLimits.MCMC(;
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 1, progress = false)
        )
    )
    @test res_mcmc isa FitResult
    @test NoLimits.get_chain(res_mcmc) isa MCMCChains.Chains
end

@testset "CT observed MC: random effects — Laplace and SAEM smoke test" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            λ12_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
            λ21_r = RealNumber(0.0, prior = Normal(0.0, 2.0))
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            λ12 = exp(clamp(λ12_r + η, -2.0, 2.0))
            λ21 = exp(clamp(λ21_r, -2.0, 2.0))
            Q = [-λ12 λ12; λ21 -λ21]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q, Categorical([0.5, 0.5]), dt)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :A, :B, :B, :B],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        dt = fill(1.0, 6),
        y = [1, 2, 1, 2, 2, 1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res_lap = fit_model(
        dm,
        NoLimits.Laplace(;
            optim_kwargs = (maxiters = 2,),
            inner_kwargs = (maxiters = 2,),
            multistart_n = 2, multistart_k = 2
        )
    )
    @test res_lap isa FitResult
    re = NoLimits.get_random_effects(dm, res_lap)
    @test re isa NamedTuple

    res_saem = fit_model(
        dm,
        NoLimits.SAEM(;
            louis_draws = 50,
            sampler = MH(),
            turing_kwargs = (n_samples = 2, n_adapt = 2, progress = false),
            mcmc_steps = 1, q_store_max = 2, maxiters = 2, progress = false, builtin_stats = :auto
        );
        rng = Random.Xoshiro(42)
    )
    @test res_saem isa FitResult
end

@testset "CT observed MC: simulate_data round-trip" begin
    model = @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @fixedEffects begin
            λ12_r = RealNumber(0.0)
            λ21_r = RealNumber(0.0)
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            Q = [-λ12 λ12; λ21 -λ21]
            y ~ ContinuousTimeObservedStatesMarkovModel(Q, Categorical([0.5, 0.5]), dt)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        dt = fill(1.0, 6),
        y = Union{Missing, Int}[missing, missing, missing, missing, missing, missing]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = Random.Xoshiro(9), replace_missings = true)

    @test sim isa DataFrame
    @test !any(ismissing, sim.y)
    @test all(v -> v ∈ [1, 2], sim.y)

    dm_sim = DataModel(model, sim; primary_id = :ID, time_col = :t)
    θ0 = get_θ0_untransformed(dm_sim.model.fixed.fixed)
    ll = NoLimits.loglikelihood(dm_sim, θ0, ComponentArray())
end
