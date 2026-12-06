using Test
using NoLimits
using Distributions
using Random
using Lux
using LinearAlgebra
using ForwardDiff
using Optimisers
using FunctionChains
using Bijectors
using Turing
using Turing: Flat

@testset "Parameter blocks" begin
    # Validate defaults, bounds, and scale handling for scalar/vector/matrix parameters.
    p = RealNumber(1; name = :p, scale = :log)
    @test p.value == 1.0
    @test p.lower == EPSILON
    @test_throws ErrorException RealNumber(1; name = :bad, scale = :log, lower = -1.0)
    @test_throws ErrorException RealNumber(1; name = :bad_bounds, lower = 2.0, upper = 1.0)
    @test_throws ErrorException RealNumber(1; name = :bad_scale, scale = :foo)
    @test_throws ErrorException RealNumber(5; name = :bad_init, lower = 0.0, upper = 1.0)

    v = RealVector([1, 2]; name = :v, scale = [:identity, :log])
    @test v.value == [1.0, 2.0]
    @test v.lower == [-Inf, EPSILON]
    err = @test_throws ErrorException RealVector(
        [1, 2]; name = :badv, scale = [:log, :log], lower = [-1.0, 0.1]
    )
    @test_throws ErrorException RealVector(
        [1, 2]; name = :bad_scale_vec, scale = [:identity]
    )
    @test_throws ErrorException RealVector([1, 2]; name = :bad_lower_len, lower = [-Inf])
    @test_throws ErrorException RealVector([1, 2]; name = :bad_upper_len, upper = [Inf])
    @test_throws ErrorException RealVector(
        [1, 2]; name = :bad_bounds_vec, lower = [0.0, 2.0], upper = [1.0, 1.0]
    )
    @test_throws ErrorException RealVector(
        [1, 2]; name = :bad_scale_sym, scale = [:identity, :foo]
    )
    @test_throws ErrorException RealVector(
        [1, 2]; name = :bad_init_vec, lower = [0.0, 0.0], upper = [0.5, 1.5]
    )

    v2 = RealVector([1, 2]; name = :v2, scale = [:log, :identity], lower = [-Inf, -1.0])
    @test v2.lower == [EPSILON, -1.0]

    psd = RealPSDMatrix([1.0 0.0; 0.0 1.0]; name = :Ω)
    @test psd.value == [1.0 0.0; 0.0 1.0]
    @test_throws ErrorException RealPSDMatrix(
        [1.0 2.0; 2.0 1.0]; name = :bad_psd, scale = :log
    )
    @test_throws ErrorException RealPSDMatrix([1.0 2.0; 3.0 4.0]; name = :bad_psd2)
    # The rejection message must not recompute `eigen` on input `eigen` throws on (#313).
    @test_throws r"parameter Om.*non-square 2x3" RealPSDMatrix(
        [1.0 2.0 3.0; 4.0 5.0 6.0]; name = :Om
    )
    @test_throws r"parameter Om.*non-finite entries" RealPSDMatrix(
        [1.0 NaN; NaN 1.0]; name = :Om
    )
    @test_throws r"parameter Om.*non-finite entries" RealLiePSDMatrix(
        [1.0 NaN; NaN 1.0]; name = :Om
    )
    @test_throws ErrorException RealPSDMatrix(
        [1.0 0.0; 0.0 1.0]; name = :bad_psd_scale, scale = :foo
    )

    lie = RealLiePSDMatrix(
        [2.0 0.5; 0.5 1.0]; name = :Ωlie, eigenvalue_lower = 1.0e-3,
        eigenvalue_upper = 1.0e3
    )
    @test lie.value == [2.0 0.5; 0.5 1.0]
    @test lie.scale == :lie
    @test lie.eigenvalue_lower == [1.0e-3, 1.0e-3]
    @test_throws ErrorException RealLiePSDMatrix([1.0 2.0; 3.0 4.0]; name = :bad_lie)
    @test_throws ErrorException RealLiePSDMatrix(
        [1.0 0.0; 0.0 1.0]; name = :bad_lie_scale, scale = :cholesky
    )

    d = RealDiagonalMatrix([1, 2, 3]; name = :d)
    @test d.value == [1.0, 2.0, 3.0]
    @test_throws ErrorException RealDiagonalMatrix([1.0, -2.0]; name = :badd)
    @test_logs (:warn,) RealDiagonalMatrix([1.0 0.1; 0.0 2.0]; name = :dmat)
    @test_throws ErrorException RealDiagonalMatrix(
        [1.0, 2.0]; name = :bad_diag_scale, scale = :identity
    )

    @test_throws ArgumentError RealNumber(1.0; name = :bad_prior, prior = :not_a_prior)
    @test RealNumber(1.0; name = :ok_prior, prior = Normal()).prior isa Distribution

    @test_throws "parameter a" RealNumber(1.0; name = :a, prior = MvNormal(zeros(2), I))
    @test_throws ArgumentError RealVector([1.0, 2.0]; prior = MvNormal(zeros(3), I))
    @test_throws ArgumentError RealVector([1.0]; prior = [MvNormal(zeros(1), I)])
    @test_throws ArgumentError RealDiagonalMatrix([1.0, 2.0]; prior = Normal())
    @test_throws ArgumentError ProbabilityVector([0.5, 0.5]; prior = Dirichlet(ones(3)))
    @test_throws ArgumentError RealPSDMatrix(psd.value; prior = Normal())
    @test_throws ArgumentError RealPSDMatrix(psd.value; prior = Wishart(4, Matrix(I, 3, 3)))
    @test_throws ArgumentError RealLiePSDMatrix(psd.value; prior = Normal())
    @test_throws ArgumentError DiscreteTransitionMatrix(fill(0.5, 2, 2); prior = Normal())
    @test_throws ArgumentError ContinuousTransitionMatrix(
        [-1.0 1.0; 1.0 -1.0]; prior = Wishart(4, Matrix(I, 3, 3))
    )

    priors = [Normal(), LogNormal()]
    knots = vcat(zeros(3), [0.5], ones(3))
    fe = @fixedEffects begin
        v = RealVector(value = [1.0, 1.0], scale = [:identity, :log], prior = priors)
        sp = SplineParameters(
            knots = knots, function_name = :S, degree = 2,
            prior = fill(Normal(), 4)
        )
    end
    θ = NoLimits.get_θ0_untransformed(fe)
    lp(t) = NoLimits.logprior(fe, t)
    @test lp(θ) ≈ sum(logpdf.(priors, θ.v)) + sum(logpdf.(Normal(), θ.sp))
    @test all(isfinite, ForwardDiff.gradient(lp, θ))
    @test RealDiagonalMatrix([1.0, 2.0]; prior = priors).prior === priors
    @test RealDiagonalMatrix([1.0, 2.0]; prior = Wishart(4.0, Matrix(1.0I, 2, 2))).prior isa Wishart
    @test_throws ArgumentError RealDiagonalMatrix([1.0, 2.0]; prior = Wishart(4.0, Matrix(1.0I, 3, 3)))
    @test RealVector([1.0, 2.0]; prior = Distribution[Normal(), Normal()]).prior isa Vector{Distribution}
    @test ProbabilityVector([0.5, 0.5]; prior = priors).prior === priors
    @test_throws ArgumentError SplineParameters(
        knots; function_name = :S, degree = 2, prior = fill(Normal(), 3)
    )

    @test_throws ErrorException RealNumber(value = 1.0, lower = 2.0, upper = 3.0)
    @test_throws ErrorException RealNumber(value = 5.0, scale = :bogus)
    @test_throws ErrorException RealNumber(value = NaN)
    @test_throws ErrorException RealPSDMatrix(value = [1.0 2.0; 2.0 1.0])
    @test_throws ErrorException RealDiagonalMatrix(value = [-1.0])
    @test RealDiagonalMatrix(value = [1.0]).scale == :log
    @test_throws "parameter a" (
        @fixedEffects begin
            a = RealNumber(value = -1.0, scale = :log)
        end
    )

    near_symmetric = [2.0 0.5; nextfloat(0.5, 2) 2.0]
    @test !issymmetric(near_symmetric)
    @test RealPSDMatrix(near_symmetric).value == (near_symmetric + near_symmetric') / 2
    @test_throws "maximum asymmetry" RealPSDMatrix([2.0 0.5; 0.6 2.0])
end

@testset "NNParameters" begin
    # Ensure NN parameter flattening, bounds, and prior validation work as expected.
    chain = Chain(Dense(2, 4, relu), Dense(4, 1))
    nn0 = NNParameters(chain; name = :nn0, function_name = :NN0, seed = 0)
    n = length(nn0.value)
    prior_vec = fill(Normal(), n)
    nn = NNParameters(chain; name = :nn, function_name = :NN1, seed = 0, prior = prior_vec)
    @test nn.name == :nn
    @test nn.function_name == :NN1
    @test nn.prior isa AbstractVector{<:Distribution}
    @test all(isinf, nn.lower)
    @test all(isinf, nn.upper)
    @test length(nn.value) > 0
    # #405: Float64 weights by default (Lux initialises Float32)
    @test eltype(nn.value) == Float64
    @test eltype(nn.reconstructor(nn.value).layer_1.weight) == Float64
    @test_throws ArgumentError NNParameters(
        chain; name = :bad_nn, function_name = :NN2, prior = :not_a_prior
    )
    @test_throws ArgumentError NNParameters(
        chain; name = :bad_nn_len, function_name = :NN3, prior = fill(Normal(), n - 1)
    )
    mvn = MvNormal(zeros(n), I)
    nn_mvn = NNParameters(chain; name = :nn_mvn, function_name = :NN4, prior = mvn)
    @test nn_mvn.prior isa Distribution
    bad_mvn = MvNormal(zeros(n - 1), I)
    @test_throws ArgumentError NNParameters(
        chain; name = :bad_nn_mvn, function_name = :NN5, prior = bad_mvn
    )
end

@testset "NormalizingPlanarFlow" begin
    # Smoke tests for flow construction, logpdf consistency, and sampling shape.
    n = 2
    flow = NormalizingPlanarFlow(n, 2)
    @test length(flow) == n
    @test logpdf(flow, zeros(n)) == logpdf(flow.base, zeros(n))
    r = rand(flow)
    @test length(r) == n
    rs = rand(flow, 5)
    @test size(rs, 1) == n

    q0 = MvNormal(zeros(n), I)
    Ls = [PlanarLayer(n, x -> x) for _ in 1:2]
    ts = fchain(Ls)
    θ, rebuild = Optimisers.destructure(ts)
    flow2 = NormalizingPlanarFlow(θ, rebuild, q0)
    @test length(flow2) == n
    @test logpdf(flow2, zeros(n)) == logpdf(flow2.base, zeros(n))
end

@testset "NPFParameter" begin
    # Validate NPF parameter construction, bounds, and prior length checks.
    npf = NPFParameter(2, 3; name = :ψ, seed = 123)
    @test npf.n_input == 2
    @test npf.n_layers == 3
    @test all(isinf, npf.lower)
    @test all(isinf, npf.upper)
    @test length(npf.value) > 0
    @test_throws ArgumentError NPFParameter(2, 3; name = :bad_npf, prior = :not_a_prior)
    @test_throws ErrorException NPFParameter(0, 3; name = :bad_npf_dim)
    @test_throws ErrorException NPFParameter(2, 0; name = :bad_npf_layers)
    npf0 = NPFParameter(2, 2; name = :npf0)
    n = length(npf0.value)
    @test_throws ArgumentError NPFParameter(
        2, 2; name = :bad_npf_prior_len, prior = fill(Normal(), n - 1)
    )
    @test_throws ErrorException NPFParameter(2, 2; name = :bad_npf_w, weights = fill(NaN, n))
    @test_throws ErrorException NPFParameter(2, 2; name = :bad_npf_w, weights = [Inf; zeros(n - 1)])

    q0 = MvNormal(zeros(npf.n_input), I)
    flow = NormalizingPlanarFlow(npf.value, npf.reconstructor, q0)
    @test length(flow) == npf.n_input
    @test logpdf(flow, zeros(npf.n_input)) == logpdf(flow.base, zeros(npf.n_input))
    r = rand(flow)
    @test length(r) == npf.n_input

    # Custom base distribution: default is MvNormal
    npf_default = NPFParameter(2, 2; name = :npf_default)
    @test npf_default.base_dist isa MvNormal
    @test length(npf_default.base_dist) == 2

    # Custom base distribution: MvNormal with non-zero mean and non-identity covariance
    q0_custom = MvNormal([0.5, -0.5], [2.0 0.3; 0.3 1.5])
    npf_custom = NPFParameter(2, 2; name = :npf_custom, base_dist = q0_custom)
    @test npf_custom.base_dist isa MvNormal
    @test mean(npf_custom.base_dist) == [0.5, -0.5]
    flow_custom = NormalizingPlanarFlow(
        npf_custom.value, npf_custom.reconstructor, npf_custom.base_dist
    )
    @test length(flow_custom) == 2
    @test length(rand(flow_custom)) == 2

    # NormalizingPlanarFlow constructor also accepts base_dist keyword
    flow_kw = NormalizingPlanarFlow(2, 2; base_dist = q0_custom)
    @test length(flow_kw) == 2

    # Custom base distribution: MvTDist (uses passthrough _adapt_base_dist)
    q0_t = MvTDist(3, zeros(2), Matrix(I, 2, 2))
    npf_tdist = NPFParameter(2, 2; name = :npf_tdist, base_dist = q0_t)
    @test npf_tdist.base_dist isa Distributions.AbstractMvTDist
    flow_tdist = NormalizingPlanarFlow(
        npf_tdist.value, npf_tdist.reconstructor, npf_tdist.base_dist
    )
    @test length(flow_tdist) == 2
    @test length(rand(flow_tdist)) == 2
end

@testset "SoftTreeParameters" begin
    # Validate SoftTree parameter construction, bounds, and prior length checks.
    st = SoftTreeParameters(2, 3; name = :Γ, function_name = :ST, seed = 0)
    @test st.input_dim == 2
    @test st.depth == 3
    @test st.n_output == 1
    @test all(isinf, st.lower)
    @test all(isinf, st.upper)
    @test length(st.value) > 0
    @test_throws ErrorException SoftTreeParameters(
        0, 3; name = :bad_st, function_name = :ST
    )
    @test_throws ErrorException SoftTreeParameters(
        2, 0; name = :bad_st2, function_name = :ST
    )
    # depth 40 exhausted memory; 2^depth overflows Int from 63
    for d in (21, 40, 64)
        @test_throws ArgumentError SoftTreeParameters(2, d; name = :bad_st3, function_name = :ST)
    end
    st0 = SoftTreeParameters(2, 2; name = :st0, function_name = :ST)
    n = length(st0.value)
    @test_throws ArgumentError SoftTreeParameters(
        2, 2; name = :bad_st_prior, function_name = :ST, prior = fill(Normal(), n - 1)
    )
end

@testset "Auto Uniform prior from bounds" begin
    # RealNumber: explicit finite lower AND upper, no prior -> Uniform(lower, upper) natural.
    a = RealNumber(0.5; name = :a, lower = 0.0, upper = 1.0)
    @test a.prior isa Uniform
    @test (a.prior.a, a.prior.b) == (0.0, 1.0)

    # Only one bound, or no bounds -> stays Priorless.
    @test RealNumber(0.5; name = :a_lo, lower = 0.0).prior isa NoLimits.Priorless
    @test RealNumber(0.5; name = :a_hi, upper = 1.0).prior isa NoLimits.Priorless
    @test RealNumber(0.5; name = :a_none).prior isa NoLimits.Priorless

    # User-supplied prior is never overwritten.
    @test RealNumber(
        0.5; name = :a_p, lower = 0.0, upper = 1.0,
        prior = Normal(0, 1)
    ).prior isa Normal

    # :log EPSILON lower auto-default must NOT count as explicit; explicit log bounds do.
    @test RealNumber(0.5; name = :a_log_hi, scale = :log, upper = 2.0).prior isa
        NoLimits.Priorless
    e = RealNumber(0.5; name = :a_log, scale = :log, lower = 1.0e-3, upper = 2.0)
    @test e.prior isa Uniform
    @test (e.prior.a, e.prior.b) == (1.0e-3, 2.0)

    # RealVector all bounded -> product of Uniforms; logpdf finite.
    v1 = RealVector([0.5, 0.5]; name = :v1, lower = [0.0, -1.0], upper = [1.0, 1.0])
    @test v1.prior isa Distribution
    @test length(v1.prior) == 2
    @test isfinite(logpdf(v1.prior, [0.5, 0.0]))

    # RealVector mixed: bounded element -> Uniform; unbounded -> improper Flat (logpdf 0).
    v2 = RealVector([0.5, 0.5]; name = :v2, lower = [0.0, -Inf], upper = [1.0, Inf])
    @test length(v2.prior) == 2
    # NoLimits.Flat, not Turing.Flat: this file loads Turing, which shadows the bare name.
    @test v2.prior.v[2] isa NoLimits.Flat
    @test isfinite(logpdf(v2.prior, [0.5, 12345.0]))
    @test logpdf(v2.prior, [0.5, 12345.0]) == logpdf(v2.prior, [0.5, -9.9e6])
    # The Uniform(0,1) on element 1 contributes 0 and Flat contributes 0 -> total 0.
    @test logpdf(v2.prior, [0.5, 12345.0]) == 0.0

    # No bounds anywhere -> Priorless; user prior preserved.
    @test RealVector([0.5, 0.5]; name = :v3).prior isa NoLimits.Priorless
    @test RealVector(
        [0.5, 0.5]; name = :v4, lower = [0.0, 0.0], upper = [1.0, 1.0],
        prior = MvNormal(zeros(2), I)
    ).prior isa MvNormal
end

# `NoLimits.Flat` replaced `Turing.Flat` so the model-definition path does not need Turing
# (#36). DynamicPPL picks bijectors from minimum/maximum and does not special-case its own
# Flat, so the two must be interchangeable under NUTS down to the last bit.
@testset "NoLimits.Flat samples identically to Turing.Flat" begin
    Turing.@model function _flat_demo(flat, y)
        θ ~ product_distribution([Uniform(0.0, 1.0), flat])
        y ~ Normal(θ[1] + θ[2], 0.5)
    end
    draws(flat) = Array(
        Turing.sample(
            MersenneTwister(11), _flat_demo(flat, 1.3),
            NUTS(20, 0.65), 60; progress = false
        )
    )
    @test draws(NoLimits.Flat()) == draws(Flat())
end

@testset "RealNumber :logit — construction" begin
    # Valid values
    p = RealNumber(0.5; scale = :logit)
    @test p.value ≈ 0.5
    @test p.scale === :logit

    p2 = RealNumber(0.01; scale = :logit)
    @test p2.value ≈ 0.01

    p3 = RealNumber(0.99; scale = :logit)
    @test p3.value ≈ 0.99
end

@testset "RealNumber :logit — constructor errors" begin
    # Boundary values: 0 and 1 are invalid (open interval)
    @test_throws ErrorException RealNumber(0.0; scale = :logit)
    @test_throws ErrorException RealNumber(1.0; scale = :logit)
    # Out-of-range values
    @test_throws ErrorException RealNumber(-0.1; scale = :logit)
    @test_throws ErrorException RealNumber(1.1; scale = :logit)
    @test_throws ErrorException RealNumber(2.0; scale = :logit)
end

@testset "RealVector :logit — uniform scale" begin
    v = RealVector([0.2, 0.5, 0.8]; scale = [:logit, :logit, :logit])
    @test v.scale == [:logit, :logit, :logit]
    @test all(v.value .≈ [0.2, 0.5, 0.8])
end

@testset "RealVector :logit — constructor errors" begin
    # Invalid value for a logit-scaled element
    @test_throws ErrorException RealVector([0.0, 0.5]; scale = [:logit, :logit])
    @test_throws ErrorException RealVector([0.5, 1.0]; scale = [:logit, :logit])
    @test_throws ErrorException RealVector([1.5, 0.5]; scale = [:logit, :logit])
end

@testset "RealVector :logit — mixed scales (elementwise)" begin
    # Mixed [:logit, :log, :identity] — logit element must be in (0,1),
    # log element must be positive
    v = RealVector([0.3, 2.0, -1.0]; scale = [:logit, :log, :identity])
    @test v.scale == [:logit, :log, :identity]
    @test v.value ≈ [0.3, 2.0, -1.0]

    # Invalid logit element in mixed vector
    @test_throws ErrorException RealVector(
        [0.0, 2.0, -1.0]; scale = [:logit, :log, :identity]
    )
    @test_throws ErrorException RealVector(
        [1.0, 2.0, -1.0]; scale = [:logit, :log, :identity]
    )
end

@testset "Logit(a, b) scale — construction and validation" begin
    @test Logit() === Logit(0.0, 1.0)
    @test RealNumber(0.3; scale = Logit(0, 1)).scale === :logit
    @test RealNumber(2.0; scale = Logit(0, 5)).scale === Logit(0.0, 5.0)
    # the domain is the default box; explicit tighter bounds win (#422)
    p = RealNumber(2.0; scale = Logit(0, 5))
    @test (p.lower, p.upper) == (0.0, 5.0)
    @test (RealNumber(2.0; scale = Logit(0, 5), upper = 4.0).upper) == 4.0
    @test (RealNumber(0.3; scale = :logit).lower, RealNumber(0.3; scale = :logit).upper) == (0.0, 1.0)
    @test RealNumber(2.0; scale = Logit(0, 5)).prior isa NoLimits.Priorless
    vb = RealVector([0.3, 2.0, 1.0, -1.0]; scale = [:logit, Logit(0, 5), :log, :identity])
    @test vb.lower == [0.0, 0.0, NoLimits.EPSILON, -Inf]
    @test vb.upper == [1.0, 5.0, Inf, Inf]
    v = RealVector([0.3, 2.0, 1.0]; scale = [:logit, Logit(0, 5), :log])
    @test v.scale == [:logit, Logit(0.0, 5.0), :log]
    @test RealVector([0.3, 0.4]; scale = Logit(0, 1)).scale == [:logit, :logit]

    @test_throws ArgumentError Logit(1, 0)
    @test_throws ArgumentError Logit(0, Inf)
    @test_throws ArgumentError Logit(0, 0)

    # value must lie in the open domain
    @test_throws ErrorException RealNumber(5.0; scale = Logit(0, 5))
    @test_throws ErrorException RealNumber(-1.0; scale = Logit(0, 5))
    @test_throws ErrorException RealVector([0.3, 6.0]; scale = [:logit, Logit(0, 5)])
    err = try
        RealNumber(1.5; scale = :logit)
    catch e
        e
    end
    @test occursin("(0, 1) for scale :logit", err.msg)

    # finite bounds outside the domain error with name, value, domain and scale
    err = try
        RealNumber(2.0; name = :k, scale = Logit(0, 5), lower = -1.0)
    catch e
        e
    end
    @test err isa ErrorException
    @test all(s -> occursin(s, err.msg), ("k", "lower=-1.0", "[0.0, 5.0]", "Logit(0.0, 5.0)"))
    @test_throws ErrorException RealNumber(2.0; scale = Logit(0, 5), upper = 6.0)
    @test_throws ErrorException RealVector([2.0]; scale = [Logit(0, 5)], upper = [6.0])
    @test_throws ErrorException RealNumber(0.3; scale = :logit, lower = -0.5)
    @test_throws ErrorException RealNumber(0.3; scale = :logit, upper = 1.5)

    # default prior: Uniform only for explicit finite bounds
    @test RealNumber(2.0; scale = Logit(0, 5), lower = 0.0, upper = 5.0).prior == Uniform(0.0, 5.0)
    @test RealNumber(2.0; scale = Logit(0, 5)).prior isa Priorless

    @test_logs (:warn, r"Logit\(0\.0, 5\.0\)") RealNumber(5.0e-10; name = :q, scale = Logit(0, 5))
    @test_logs RealNumber(2.0; scale = Logit(0, 5), lower = 0.0, upper = 5.0)
end

@testset "NPFParameter seeded initialization is reproducible" begin
    p1 = NPFParameter(2, 3; name = :ψ, seed = 7)
    p2 = NPFParameter(2, 3; name = :ψ, seed = 7)
    p3 = NPFParameter(2, 3; name = :ψ, seed = 8)
    @test p1.value == p2.value
    @test p1.value != p3.value
    # The global RNG state must not leak into construction.
    Random.seed!(1234)
    p4 = NPFParameter(2, 3; name = :ψ, seed = 7)
    @test p4.value == p1.value
end
