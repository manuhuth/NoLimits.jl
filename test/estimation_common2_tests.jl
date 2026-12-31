using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using Lux
using ForwardDiff
import FiniteDifferences
using SciMLBase
using Roots
import Bijectors
using DataInterpolations
using LinearAlgebra
using Random

import NoLimits: loglikelihood

@testset "loglikelihood non-ODE" begin
    model = @Model begin
        @helpers begin
            softplus(u) = log1p(exp(u))
        end

        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age]; constant_on = :ID)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            μ = softplus(a + x.Age + η)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    η_list = [ComponentArray(η = 0.1), ComponentArray(η = -0.1)]

    ll1 = loglikelihood(dm, θ, η_list)
    ll2 = loglikelihood(dm, θ, η_list)
    @test ll1 == ll2
end

@testset "loglikelihood complex (NN/SoftTree/MvNormal/NPF)" begin
    chain = Chain(Dense(3, 4, tanh), Dense(4, 2))

    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            σ = RealNumber(0.4)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(3, 2; function_name = :ST1, calculate_se = false)
            ψ = NPFParameter(1, 3, seed = 1, calculate_se = false)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI, :CRP]; constant_on = [:ID, :SITE])
        end

        @randomEffects begin
            η_mv = RandomEffect(MvNormal(zeros(2), LinearAlgebra.I); column = :ID)
            η_flow = RandomEffect(NormalizingPlanarFlow(ψ); column = :SITE)
            η_nn = RandomEffect(
                LogNormal(NN1([x.Age, x.BMI, x.CRP], ζ)[1], 0.2); column = :ID
            )
            η_st = RandomEffect(
                Gumbel(ST1([x.Age, x.BMI, x.CRP], Γ)[1], 0.3); column = :SITE
            )
        end

        @formulas begin
            μ = sat(η_mv[1] + η_mv[2]^2 + η_flow[1] + η_nn + η_st)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        BMI = [20.0, 20.0, 22.0, 22.0],
        CRP = [1.0, 1.0, 0.9, 0.9],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    η_list = [
        ComponentArray((η_mv = zeros(2), η_flow = 0.1, η_nn = 0.2, η_st = 0.3)),
        ComponentArray((η_mv = zeros(2), η_flow = 0.1, η_nn = 0.2, η_st = 0.3)),
    ]

    ll = loglikelihood(dm, θ, η_list)
end

@testset "loglikelihood complex ODE (NN/SoftTree/Spline, multi-RE)" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))
    knots = collect(range(0.0, 1.0; length = 6))

    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            a = RealNumber(0.15)
            σ = RealNumber(0.35)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
            sp = SplineParameters(
                knots; function_name = :SP1, degree = 2, calculate_se = false
            )
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = [:ID, :SITE])
            w = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @preDifferentialEquation begin
            pre = sat(NN1([x.Age, x.BMI], ζ)[1] + ST1([x.Age, x.BMI], Γ)[1]) +
                SP1(x.Age / 100, sp) + η_id
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1^2 + pre + w(t) + η_site
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(log1p(x1(t)^2), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2],
        SITE = [:A, :A, :A, :B, :B, :B],
        t = [0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
        Age = [30.0, 30.0, 30.0, 35.0, 35.0, 35.0],
        BMI = [20.0, 20.0, 20.0, 22.0, 22.0, 22.0],
        w = [0.2, 0.35, 0.5, 0.1, 0.25, 0.4],
        y = [1.0, 1.05, 1.1, 0.9, 0.95, 1.0]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    η_list = [
        ComponentArray((η_id = 0.1, η_site = -0.1)),
        ComponentArray((η_id = -0.1, η_site = 0.2)),
    ]

    ll = loglikelihood(dm, θ, η_list)
end

# Shared softplus scalar-RE model for the two ForwardDiff testsets below.
softplus_fd_dm = let
    model = @Model begin
        @helpers begin
            softplus(u) = log1p(exp(u))
        end

        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(softplus(a + η), σ)
        end
    end
    df = DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [1.0, 1.1])
    DataModel(model, df; primary_id = :ID, time_col = :t)
end

@testset "loglikelihood ForwardDiff (fixed effects)" begin
    dm = softplus_fd_dm
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η_list = [ComponentArray((η = 0.1,))]

    g = ForwardDiff.gradient(x -> loglikelihood(dm, x, η_list), θ)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "loglikelihood ForwardDiff (random effects)" begin
    dm = softplus_fd_dm
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η0 = ComponentArray((η = 0.1,))

    g = ForwardDiff.gradient(η -> loglikelihood(dm, θ, [η]), η0)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "loglikelihood ODE ForwardDiff (fixed effects)" begin
    dm = fx_ode_dm()   # two individuals, so η_list has two entries
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η_list = [ComponentArray((η = 0.1,)), ComponentArray((η = -0.1,))]

    g = ForwardDiff.gradient(x -> loglikelihood(dm, x, η_list), θ)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "loglikelihood ODE ForwardDiff (random effects)" begin
    dm = fx_ode_dm()
    θ = get_θ0_untransformed(get_model(dm).fixed.fixed)
    η0 = ComponentArray((η = 0.1,))

    g = ForwardDiff.gradient(η -> loglikelihood(dm, θ, [η, η]), η0)
    @test g isa ComponentArray
    @test all(isfinite, collect(g))
end

@testset "ODE dual compression with no active input on a level (#408)" begin
    Tg = typeof(ForwardDiff.Tag(sin, Float64))
    D1(v, ps...) = ForwardDiff.Dual{Tg}(v, ps...)
    # `==` on duals compares values only.
    flat(x::Real) = [x]
    flat(x::ForwardDiff.Dual) = vcat(flat(ForwardDiff.value(x)), map(flat, collect(ForwardDiff.partials(x)))...)
    z2 = D1(0.0, 0.0, 0.0)
    # Flat: all outer partials zero (a gradient chunk no input depends on).
    # Nested, outer empty: inner level active on some inputs only.
    # Nested, inner empty: outer active, no inner partials (a Hessian chunk).
    cases = (
        ([D1(1.0, 0.0, 0.0, 0.0)], [D1(2.0, 0.0, 0.0, 0.0), D1(3.0, 0.0, 0.0, 0.0)], (Val(1),)),
        (
            [D1(D1(1.0, 1.0, 0.0), z2, z2)],
            [D1(D1(2.0, 0.0, 0.0), z2, z2), D1(D1(3.0, 0.0, 2.0), z2, z2)],
            (Val(1),),
        ),
        (
            [D1(D1(1.0, 0.0, 0.0), D1(0.5, 0.0, 0.0), z2)],
            [D1(D1(2.0, 0.0, 0.0), z2, z2), D1(D1(3.0, 0.0, 0.0), z2, z2)],
            (Val(1), Val(1)),
        ),
    )
    for (u0, p, ms_expected) in cases
        @test length(NoLimits._dual_levels(vcat(u0, p))) == (eltype(u0) <: ForwardDiff.Dual{Tg, <:ForwardDiff.Dual} ? 2 : 1)
        cmp = NoLimits._ode_dual_compress(u0, p)
        @test cmp !== nothing
        xs, nu, lv, ms = cmp
        @test nu == length(u0)
        @test ms === ms_expected
        Ps = map(l -> l[2], lv)
        for j in eachindex(xs)
            xc = NoLimits._dual_seed(xs[j], lv, ms, j)
            @test ForwardDiff.npartials(xc) >= 1
            y = NoLimits._dual_expand(eltype(xs), Ps, xc)
            @test y isa eltype(xs)
            @test flat(y) == flat(xs[j])
        end
        # The type-erased wrapper still reads states back as the original dual type.
        xc_all = [NoLimits._dual_seed(xs[j], lv, ms, j) for j in eachindex(xs)]
        w = NoLimits._DualExpandSol{eltype(xs)}((t; idxs) -> xc_all[idxs], Ps)
        @test NoLimits._de_state_at(w, 1, 0.0) isa eltype(xs)
        ys = NoLimits._de_state_at(w, 1:length(xs), 0.0)
        @test ys isa Vector{eltype(xs)}
        @test map(flat, ys) == map(flat, xs)
    end
end

@testset "the maps of the optimizer are not interpreted" begin
    # A function that a method marked with `@once` creates would be interpreted in every evaluation.
    maps = NoLimits._precondition_maps(nothing, (), [1.0], getaxes(ComponentArray(a = 1.0)), false)
    @test all(f -> parentmodule(typeof(f)) === NoLimits, maps[3:4])
end

@testset "loglikelihood skips missing scalar observables (non-ODE regression)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.2)
            b = RealNumber(-0.3)
            σy = RealNumber(0.5)
            σz = RealNumber(0.7)
        end

        @covariates begin
            t = Covariate()
        end

        @formulas begin
            μ = a + b * t
            y ~ Normal(μ, σy)
            z ~ Normal(μ + 1.0, σz)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = Union{Missing, Float64}[1.1, missing, missing],
        z = Union{Missing, Float64}[2.2, 2.0, missing]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    ll = loglikelihood(dm, θ, ComponentArray())

    μ1 = 1.2
    μ2 = 0.9
    ll_expected = logpdf(Normal(μ1, 0.5), 1.1) +
        logpdf(Normal(μ1 + 1.0, 0.7), 2.2) +
        logpdf(Normal(μ2 + 1.0, 0.7), 2.0)
    @test ll ≈ ll_expected atol = 1.0e-12
end

@testset "loglikelihood skips missing scalar observables (ODE regression)" begin
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.0)
            σy = RealNumber(0.2)
            σz = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
        end

        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σy)
            z ~ Normal(2.0 * x1(t), σz)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 1],
        t = [0.0, 1.0, 2.0, 3.0],
        y = Union{Missing, Float64}[1.1, missing, 0.95, missing],
        z = Union{Missing, Float64}[2.05, 1.9, missing, missing]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model_saveat.fixed.fixed)
    ll = loglikelihood(dm, θ, ComponentArray())

    ll_expected = logpdf(Normal(1.0, 0.2), 1.1) +
        logpdf(Normal(2.0, 0.3), 2.05) +
        logpdf(Normal(2.0, 0.3), 1.9) +
        logpdf(Normal(1.0, 0.2), 0.95)
    @test ll ≈ ll_expected atol = 1.0e-12
end

@testset "loglikelihood non-ODE uses row-specific random effects for varying groups" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            σ = RealNumber(0.2)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @formulas begin
            y ~ Normal(a + η_year, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2],
        YEAR = [:A, :B, :B, :A, :C],
        t = [0.0, 1.0, 2.0, 0.0, 1.0],
        y = [0.05, 0.55, 0.35, -0.15, 0.2]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(model.fixed.fixed)
    η_list = [
        ComponentArray((; η_year = [0.1, 0.4])),
        ComponentArray((; η_year = [0.1, 0.3])),
    ]

    ll = loglikelihood(dm, θ, η_list)
    ll_expected = logpdf(Normal(0.1, 0.2), 0.05) +
        logpdf(Normal(0.4, 0.2), 0.55) +
        logpdf(Normal(0.4, 0.2), 0.35) +
        logpdf(Normal(0.1, 0.2), -0.15) +
        logpdf(Normal(0.3, 0.2), 0.2)

    @test NoLimits._needs_rowwise_random_effects(dm, 1; obs_only = true)
    @test NoLimits._needs_rowwise_random_effects(dm, 2; obs_only = true)
    @test ll ≈ ll_expected atol = 1.0e-12

    # The per-row η layout is cached per individual and keyed on the layout of η (#529)
    cache = NoLimits.build_ll_cache(dm)
    ll1 = NoLimits._loglikelihood_individual(dm, 1, θ, η_list[1], cache)
    @test ll1 ≈ ll_expected - logpdf(Normal(0.1, 0.2), -0.15) - logpdf(Normal(0.3, 0.2), 0.2) atol = 1.0e-12
    @test cache.row_re[1] !== nothing
    η_other = ComponentArray((; ζ = 5.0, η_year = [0.1, 0.4]))
    @test NoLimits._loglikelihood_individual(dm, 1, θ, η_other, cache) ≈ ll1 atol = 1.0e-12
    @test NoLimits._loglikelihood_individual(dm, 1, θ, η_list[1], cache) ≈ ll1 atol = 1.0e-12
    @test (@allocated NoLimits._loglikelihood_individual(dm, 1, θ, η_list[1], cache)) <= 3 * 256
    # The usual row layout is known statically; the rowwise check allocates nothing
    # (#529, #582)
    @test NoLimits._row_re_static_layout(dm, 1, η_list[1], cache, 3) === cache.row_re[1]
    needs_rowwise(d, i) = NoLimits._needs_rowwise_random_effects(d, i; obs_only = true)
    needs_rowwise(dm, 1)
    @test (@allocated needs_rowwise(dm, 1)) == 0
    @test @inferred(needs_rowwise(dm, 2))

    # SAEM closed-form residual statistics on the same per-row η (#529)
    st, ok = NoLimits._saem_collect_outcome_stats_individual(
        dm, 1, θ, η_list[1], NoLimits.build_ll_cache(dm), (; y = :σ), Random.Xoshiro(1)
    )
    @test ok
    @test st.y.n == 3
    @test st.y.ss ≈ (0.05 - θ.a - 0.1)^2 + (0.55 - θ.a - 0.4)^2 + (0.35 - θ.a - 0.4)^2 atol = 1.0e-14
end

# A numeric error raised by the model itself (here `log` of a negative argument) must
# degrade to a -Inf likelihood, not kill the fit: the SAEM/MCEM E-step has no handler of
# its own, so an out-of-domain random-effect draw used to abort the whole run.
@testset "numeric error in the model degrades to -Inf" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(log(a + η), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.15, 0.25]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))

    ok = NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray(η = 0.0))
    @test isfinite(ok)
    # a + η = 1 - 2 < 0 -> log throws inside the formula
    bad = NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray(η = -2.0))
    @test bad == -Inf

    # The exception's own message must survive into the warning (#313); the type name
    # alone plus generic log/sqrt advice hid what the model actually complained about.
    NoLimits._WARNED_NUMERIC_ERROR[] = false
    @test_logs (:warn, r"DomainError with -1\.0.*log was called with a negative real argument") match_mode = :any begin
        NoLimits.conditional_loglikelihood(dm, 1, θ, ComponentArray(η = -2.0))
    end
end

# The sibling of the above for the RE prior: `_loglikelihood_individual`'s guard does not cover
# it, so before this guard an invertible-flow prior failing on a bad proposal killed the whole
# fit (a normalizing-flow SAEM fit died outright) instead of scoring the point -Inf.
@testset "numeric error in the RE prior degrades to -Inf" begin
    # `Roots.ConvergenceFailed` is what an invertible-flow prior raises when its bracketing
    # root-find gives up, and it is not a subtype of any other whitelisted error.
    @test NoLimits._is_numeric_error(Roots.ConvergenceFailed("failed"))
    @test NoLimits._is_numeric_error(DomainError(-1.0, "x"))
    # Only ArgumentErrors whose message signals a numeric failure count; a plain one is
    # a programming error and must escape (#326).
    @test !NoLimits._is_numeric_error(ArgumentError("x"))
    @test NoLimits._is_numeric_error(
        ArgumentError("Normal: the condition σ > 0 is not satisfied.")
    )
    @test NoLimits._is_numeric_error(ArgumentError("matrix contains Infs or NaNs"))
    # Roots' bracketing methods (A42 since Bijectors 0.16.2, ITP before it) reject a
    # non-bracketing interval with a plain ArgumentError. `Bijectors.find_alpha` hits this
    # when a degenerate flow parameter (a planar layer with w = 0) makes wᵗy non-finite:
    # the same event as the ConvergenceFailed above, and it killed a 0.2.9 flow SAEM fit.
    @test NoLimits._is_numeric_error(
        ArgumentError(
            "The interval [a,b] is not a bracketing interval.\n" *
                "You need f(a) and f(b) to have different signs (f(a) * f(b) < 0)."
        )
    )
    # The real thing, not just the message: a NaN argument must be classified, not rethrown.
    @test NoLimits._is_numeric_error(
        try
            Bijectors.find_alpha(NaN, -0.76, 1.47)
        catch err
            err
        end
    )
    # A bare "Inf"/"NaN" substring must not re-open the hole.
    @test !NoLimits._is_numeric_error(ArgumentError("Information missing"))
    @test !NoLimits._is_numeric_error(ArgumentError("Infinite loop guard"))
    @test !NoLimits._is_numeric_error(MethodError(sqrt, (nothing,)))
    # a stepwise covariate looked up at a NaN solver time
    @test NoLimits._is_numeric_error(InexactError(:Int64, Int64, NaN))
    @test !NoLimits._is_numeric_error(InexactError(:Int64, Int64, 1.5))

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            # `sqrt(a)` throws once the optimizer pushes `a` negative, inside the RE prior
            η = RandomEffect(Normal(0.0, sqrt(a)); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    df = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.15, 0.25]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))
    _, infos, cc = NoLimits.build_re_batch_infos(dm, NamedTuple())
    cache = NoLimits.build_likelihood_cache(dm; force_saveat = true)
    batch = infos[1]
    b = fill(0.0, NoLimits.get_batch_re_dim(batch))

    @test isfinite(NoLimits.re_logprior(dm, batch, θ, b; const_cache = cc, cache = cache))

    θ_bad = deepcopy(θ)
    θ_bad.a = -1.0                      # sqrt(-1) throws inside the RE distribution
    @test NoLimits.re_logprior(dm, batch, θ_bad, b; const_cache = cc, cache = cache) == -Inf

    # #326: a helper bug raising ArgumentError used to be swallowed as -Inf.
    model_bug = @Model begin
        @helpers begin
            bad(u) = throw(ArgumentError("bug sentinel"))
        end
        @fixedEffects begin
            a = RealNumber(1.0)
            s = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(bad(a), s)
        end
    end
    dm_bug = DataModel(
        model_bug, fx_nore_df(); primary_id = :ID, time_col = :t
    )
    θ_bug = get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm_bug)))
    err = try
        NoLimits.loglikelihood(
            dm_bug, θ_bug, [ComponentArray()]; serialization = NoLimits.EnsembleSerial()
        )
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("bug sentinel", err.msg)
end

# Serial ensemble for the reference arm of the objective comparisons below.
const _INV_SER = NoLimits.EnsembleSerial()

@testset "objectives are finite at the fitted estimate" begin
    # 32 GHQuadrature cells of the external stress run reported `Inf` objectives while
    # CI stayed green, because nothing here asserted finiteness on a good fixture.
    for (name, res) in (
            ("MLE", fx_mle()), ("MAP", fx_map()), ("VI", fx_vi()),
            ("Pooled", fx_pooled()), ("Laplace", fx_laplace()), ("FOCEI", fx_focei()),
            ("GHQuadrature", fx_ghq()), ("SAEM", fx_saem()), ("MCEM", fx_mcem()),
        )
        @testset "$name" begin
            @test isfinite(get_objective(res))
        end
    end
    for (name, res) in (
            ("Laplace", fx_laplace()), ("FOCEI", fx_focei()),
            ("GHQuadrature", fx_ghq()), ("SAEM", fx_saem()), ("MCEM", fx_mcem()),
        )
        @testset "$name likelihoods" begin
            @test isfinite(get_loglikelihood(res))
            @test isfinite(
                get_marginal_likelihood(
                    res; level = 2, serialization = _INV_SER
                )
            )
        end
    end
end

@testset "censored outcome distributions" begin
    # Issue #197: any third-party `Distribution` with a `logpdf` works as an outcome
    # without integration code -- `Distributions.censored` stands in here for
    # CensoredDistributions.jl, which exercises the same generic dispatch.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.6; scale = :log)
            ω = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            μ = a + η + 0.1 * t
            y ~ censored(Normal(μ, σ); upper = 2.0)
        end
    end
    df = DataFrame(
        ID = repeat(1:6, inner = 3), t = repeat([0.0, 1.0, 2.0], 6),
        y = [
            1.0, 1.4, 2.0, 0.7, 1.2, 1.9, 1.3, 2.0, 2.0, 0.9, 1.1, 1.6,
            1.5, 1.8, 2.0, 0.6, 1.0, 1.7,
        ]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    for (name, method) in (
            ("Laplace", NoLimits.Laplace(; optim_kwargs = (maxiters = 3,))),
            (
                "GHQuadrature",
                NoLimits.GHQuadrature(;
                    level = 2,
                    optim_kwargs = (maxiters = 3,)
                ),
            ),
            ("Pooled", NoLimits.Pooled(; optim_kwargs = (maxiters = 3,))),
        )
        @testset "$name" begin
            @test isfinite(get_objective(fit_model(dm, method)))
        end
    end

    # FOCEI dispatches on a fixed family whitelist for its Fisher-information
    # surrogate, so it rejects censored outcomes by design rather than silently.
    @test_throws ErrorException fit_model(dm, NoLimits.FOCEI())

    # Truncation at ±Inf or at a support edge: Distributions' normalizer has NaN Dual
    # partials in the scale, which left the scale of a truncated outcome at its start value.
    for (mk, mref, x) in (
            (s -> truncated(Normal(1.0, s), -Inf, 2.0), s -> truncated(Normal(1.0, s); upper = 2.0), 0.5),
            (s -> truncated(Normal(1.0, s), 0.0, Inf), s -> truncated(Normal(1.0, s); lower = 0.0), 0.5),
            (s -> truncated(LogNormal(0.0, s), 0.0, 5.0), s -> truncated(LogNormal(0.0, s); upper = 5.0), 1.2),
            (s -> truncated(Exponential(s), 0.0, 5.0), s -> truncated(Exponential(s); upper = 5.0), 1.2),
        )
        f = s -> NoLimits._accum_obs_cols(zero(s), (; y = mk(s)), (; y = [x]), 1)
        fref = s -> logpdf(mref(s), x)
        @test f(0.8) ≈ fref(0.8)
        @test ForwardDiff.derivative(f, 0.8) ≈ ForwardDiff.derivative(fref, 0.8)
    end
end

# Invalid iteration/chain/sample counts used to construct fine and fail deep inside the
# fit (BoundsError, 0/0, or a silently substituted default) — reject them up front (#226).
# An autocorrelated residual and a recursion over the rows, linear in the random effect: Laplace and
# FOCEI equal the normal density of all rows of a person.
@testset "distribution functions of censored and truncated outcomes have derivatives" begin
    fdm = FiniteDifferences.central_fdm(5, 1)
    cases = (
        (θ -> Gamma(θ[1], θ[2]), [2.3, 1.4], 1.7), (θ -> Beta(θ[1], θ[2]), [2.3, 1.4], 0.3),
        (θ -> θ[1] + θ[2] * TDist(θ[3]), [0.4, 1.3, 4.2], 1.1), (θ -> Poisson(θ[1]), [3.1], 2),
        (θ -> Binomial(9, θ[1]), [0.3], 2), (θ -> NegativeBinomial(θ[1], θ[2]), [2.3, 0.4], 2),
    )
    for (d, θ, x) in cases, (w, F) in ((Val(1), logcdf), (Val(2), logccdf))
        f(θ) = NoLimits._cdf_log(d(θ), x, w)
        g(θ) = ForwardDiff.gradient(f, θ)
        @test f(θ) ≈ F(d(θ), x)
        @test g(θ) ≈ FiniteDifferences.grad(fdm, θ -> F(d(θ), x), θ)[1] rtol = 1.0e-6
        @test ForwardDiff.jacobian(g, θ) ≈ FiniteDifferences.jacobian(fdm, g, θ)[1] rtol = 1.0e-6
    end
    # Counts that stay possible at a rate of 0 or a probability of 0 or 1 have derivatives there.
    F(d, x, w = Val(1)) = NoLimits._cdf_log(d, x, w)
    D(f, x) = ForwardDiff.derivative(f, x)
    @test D(λ -> F(Poisson(λ), 0), 0.0) == -1
    @test D(l -> D(λ -> F(Poisson(λ), 1), l), 0.0) == -1
    @test D(p -> F(Binomial(5, p), 0), 0.0) == -5
    @test D(q -> F(Binomial(5, 1 - q), 4, Val(2)), 0.0) == -5
    @test D(q -> F(NegativeBinomial(3.0, 1 - q), 0), 0.0) == -3
    # No NaN where exp of the argument overflows and at an infinite bound.
    @test NoLimits._gamma_log(2.0, 710.0, Val(1)) == 0
    f(λ, u) = logpdf(NoLimits._outcome_truncated(Poisson(λ), 1, u), 2)
    @test D(λ -> f(λ, Inf), 1.5) ≈ D(λ -> f(λ, nothing), 1.5)
    # Plain numbers and Duals score a row alike, also where the functions of Distributions stop with
    # an error (counts and shapes above 50), underflow or lose all digits of 1 - F.
    row(z, d, y) = NoLimits._accum_obs_cols(z, (; y = d), (; y = [y]), 1)
    trunc(d; kw...) = NoLimits._outcome_truncated(d; kw...)
    lcount(k, λ) = Float64(log(sum(exp(-big(λ)) * big(λ)^j / factorial(big(j)) for j in k)))
    for (d, θ, y, v) in (
            (λ -> censored(Poisson(λ); lower = 60), 1500.0, 60, lcount(0:60, 1500.0)),
            (λ -> censored(Poisson(λ); upper = 400), 5.0, 400, lcount(400:500, 5.0)),
            (λ -> MixtureModel([censored(Poisson(λ); lower = 60), Poisson(λ)], [0.25, 0.75]), 1500.0, 60, nothing),
            (λ -> trunc(Poisson(λ); upper = 60), 1500.0, 60, lcount(60:60, 1500.0) - lcount(0:60, 1500.0)),
            (θ -> censored(Gamma(80.0, θ); upper = 9.0), 0.005, 9.0, nothing),
            (θ -> trunc(Gamma(1.0, θ); lower = 1.0, upper = 8.0), 0.01, 1.2, log(100) - 20),
            (θ -> trunc(Gamma(1.0, θ); lower = 1.0), 0.01, 1.2, log(100) - 20),
            (a -> censored(Beta(a, 900.0); upper = 0.9), 200.0, 0.9, nothing),
            (r -> censored(NegativeBinomial(r, 0.97); lower = 31), 1.0e5, 31, nothing),
        )
        x = row(0.0, d(θ), y)
        @test -Inf < x < 100
        @test x ≈ ForwardDiff.value(row(ForwardDiff.Dual(0.0, 0.0), d(ForwardDiff.Dual(θ, 1.0)), y)) rtol = 1.0e-10
        v === nothing || @test x ≈ v rtol = 1.0e-10
    end
    # a censored outcome that is truncated as well
    pc(λ) = sum(pdf(Poisson(λ), k) for k in 4:40) / (1 - exp(-λ))
    for (d, θ, y, v) in (
            (θ -> censored(trunc(Gamma(1.0, θ); lower = 0.1); lower = 0.5), 0.7, 0.5, θ -> log(1 - exp(-0.4 / θ))),
            (θ -> censored(trunc(Gamma(1.0, θ); lower = 0.1, upper = 3.0); upper = 2.0), 0.7, 2.0, θ -> log((exp(-2 / θ) - exp(-3 / θ)) / (exp(-0.1 / θ) - exp(-3 / θ)))),
            (θ -> censored(trunc(Gamma(1.0, θ); lower = 0.1); lower = 0.5), 0.7, 0.9, θ -> -log(θ) - 0.8 / θ),
            (λ -> censored(trunc(Poisson(λ); lower = 1); upper = 4), 2.5, 4, λ -> log(pc(λ))),
            (λ -> censored(trunc(Poisson(λ); lower = 1); lower = 1), 2.5, 1, λ -> log(λ / expm1(λ))),
        )
        s = θ -> row(zero(θ), d(θ), y)
        @test s(θ) ≈ v(θ) rtol = 1.0e-10
        @test D(s, θ) ≈ D(v, θ) rtol = 1.0e-9
        @test D(z -> D(s, z), θ) ≈ D(z -> D(v, z), θ) rtol = 1.0e-8
    end
    @test row(0.0, censored(trunc(Gamma(1.0, 0.7); lower = 0.1); lower = 0.05), 0.05) == -Inf
    # an ordinary bound keeps the value of Distributions
    for d in (censored(Gamma(2.3, 1.4); lower = 0.9), censored(Poisson(3.1); lower = 1), trunc(Beta(2.3, 1.4); lower = 0.2, upper = 0.9))
        @test row(0.0, d, d.lower) ≈ logpdf(d, d.lower) rtol = 1.0e-14
    end
    @test trunc(Poisson(3.0f0); upper = 5).logtp isa Float32
    @test trunc(Poisson(1.5f3); upper = 5).logtp isa Float32
end

@testset "a recursion whose state goes into a network" begin
    model = @Model begin
        @helpers begin
            recursion_start(pre, cc) = (tol = 0.0,)
            recursion_update(s, pre, cc, row_prev, y_prev, row) = (tol = 0.5 * s.tol + 0.1 * (y_prev.y - pre.base),)
        end
        @fixedEffects begin
            a = RealNumber(3.0)
            b = RealNumber(0.2)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.4; scale = :log)
            ζ = FFNNParameters((2, 1, 1); function_name = :NN1, seed = 1)
        end
        @covariates begin
            t = Covariate()
            tol = Covariate()   # replaced by the state of the recursion
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @preDifferentialEquation begin
            base = a
        end
        @formulas begin
            y ~ Normal(base + η - b * tol + NN1([tol, t / 10], ζ)[1], σ)
        end
    end
    t = [0.5, 2.0, 7.0, 16.0]
    ys = [[4.1, 3.2, 4.4, 2.9], [2.7, 3.9, 3.1, 3.6], [3.3, 3.0, 4.8, 4.0]]
    dm = DataModel(model, DataFrame(ID = repeat(1:3; inner = 4), t = repeat(t, 3), tol = 1.0, y = reduce(vcat, ys)); primary_id = :ID, time_col = :t)
    # SAEM and MCEM center neither `a`, which the recursion reads as well, nor `b`: the column of `tol` is not used
    pairs = NoLimits._saem_detect_centering_pairs(dm, [:a, :b])
    @test isempty(pairs) && isempty(NoLimits._saem_slope_terms(dm, [:a, :b], pairs))
    θ = get_params(dm; scale = :untransformed)
    θ.ζ = [2.0, -1.0, -0.5, 2.0, 0.3]
    function exact(θ)
        z = θ.ζ
        return sum(ys) do y
            s = accumulate((s, v) -> 0.5 * s + 0.1 * v, [zero(θ.a); y[1:3] .- θ.a])
            μ = θ.a .- θ.b .* s .+ z[4] .* tanh.(z[1] .* s .+ z[2] .* t ./ 10 .+ z[3]) .+ z[5]
            logpdf(MvNormal(μ, Symmetric(θ.σ^2 * I + fill(θ.ω^2, 4, 4))), y)
        end
    end
    g = ForwardDiff.gradient(exact, θ)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        v, gm = NoLimits.objective_and_gradient(m, dm, θ)
        @test v ≈ exact(θ) rtol = 1.0e-10
        @test gm ≈ g rtol = 1.0e-7
    end
end

@testset "a recursion whose state is the time of a state read" begin
    model = @Model begin
        @helpers begin
            recursion_start(pre, cc) = (tq = 1.0, nodes = [1.0, 1.0])
            recursion_update(s, pre, cc, row_prev, y_prev, row) = (tq = row_prev.t + pre.d, nodes = [row_prev.t, row_prev.t + pre.d / 2])
        end
        @fixedEffects begin
            k = RealNumber(0.4)
            lag = RealNumber(0.5)
            σ = RealNumber(0.3)
        end
        @covariates begin
            t = Covariate()
            tq = Covariate()      # replaced by the state of the recursion
            nodes = Covariate()
        end
        @preDifferentialEquation begin
            d = lag
        end
        @DifferentialEquation begin
            D(x) ~ -k * x
        end
        @initialDE begin
            x = 5.0
        end
        @formulas begin
            y ~ Normal(x(tq) + sum(x(nodes)), σ)
        end
    end
    t = [1.0, 2.0, 4.0, 7.0]
    df = DataFrame(; ID = 1, t, tq = 0.0, nodes = [[0.0, 0.0] for _ in t], y = [14.0, 13.5, 9.0, 4.0])
    # the placeholder times 0.0 before the start at 1.0 do not count
    dm = DataModel(
        set_solver_config(model; closed_form = :off, kwargs = (; abstol = 1.0e-11, reltol = 1.0e-11)), df;
        primary_id = :ID, time_col = :t, t0 = nothing
    )
    θ = get_params(dm; scale = :untransformed)
    x(k, s) = 5 * exp(-k * (s - 1))
    mean_y((k, lag)) = [3 * x(k, 1.0); [x(k, p + lag) + x(k, p) + x(k, p + lag / 2) for p in t[1:3]]]
    exact(v) = sum(logpdf.(Normal.(mean_y(v), v[3]), df.y))
    # the caches of loglikelihood (dense solve) and of the fits
    for force_saveat in (false, true)
        cache = NoLimits.build_ll_cache(dm; force_saveat)
        f(v) = loglikelihood(dm, ComponentArray(v, getaxes(θ)), ComponentArray(); cache)
        v = collect(θ)
        @test f(v) ≈ exact(v) rtol = 1.0e-7
        @test ForwardDiff.gradient(f, v) ≈ ForwardDiff.gradient(exact, v) rtol = 1.0e-6
        @test f([0.4, 3.5, 0.3]) == -Inf      # 4.0 + 3.5 is after the end
        @test f([0.4, -0.5, 0.3]) == -Inf     # 1.0 - 0.5 is before the start
    end
    @test simulate_data(dm; noise = false).y ≈ mean_y(θ) rtol = 1.0e-6

    # a state under another name would leave the placeholder in the formulas
    start = @Model model begin
        @helpers begin
            recursion_start(pre, cc) = (tz = 1.0, nodes = [1.0, 1.0])
        end
    end
    @test_throws "state(s) tz" DataModel(start, df; primary_id = :ID, time_col = :t, t0 = nothing)
    update = @Model model begin
        @helpers begin
            recursion_update(s, pre, cc, row_prev, y_prev, row) = (tq = row_prev.t,)
        end
    end
    @test_throws "Both must return the same names" loglikelihood(
        DataModel(update, df; primary_id = :ID, time_col = :t, t0 = nothing), θ, ComponentArray()
    )
end

@testset "outcomes that depend on the rows before (CAR1, recursion)" begin
    model = @Model begin
        @helpers begin
            recursion_start(pre, cc) = (last = 0.0,)
            recursion_update(s, pre, cc, row_prev, y_prev, row) = (last = ismissing(y_prev.y) ? s.last : y_prev.y,)
        end
        @fixedEffects begin
            a = RealNumber(5.0)
            ω = RealNumber(1.0, scale = :log)
            σ = RealNumber(0.8, scale = :log)
            τ = RealNumber(2.0, scale = :log)
            s = RealNumber(0.5, scale = :log)
            φ = RealNumber(0.4)
        end
        @covariates begin
            t = Covariate()
            last = Covariate()   # replaced by the state of the recursion
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
        end
        @formulas begin
            y ~ CAR1(η + φ * last, σ, τ, t; noise = s)
        end
    end
    t = [0.0, 1.0, 1.0, 2.5, 6.0]
    ID = repeat(["a", "b", "c", "d"]; inner = 5)
    df = DataFrame(
        ID = ID, occ = ID, t = repeat(t, 4), last = 0.0,
        y = [6.1, 7.0, 7.4, missing, 8.0, 4.2, 6.6, 5.9, 7.3, 6.8, 5.5, 7.9, 8.4, 9.1, missing, 3.9, 5.0, 5.6, 6.3, 7.7]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = get_params(dm; scale = :untransformed)
    function exact(θ, d = df)
        return sum(groupby(d, :ID)) do g
            ys = collect(skipmissing(g.y))
            r = ys .- θ.φ .* [0.0; ys[1:(end - 1)]]
            u, o = g.t[.!ismissing.(g.y)], g.occ[.!ismissing.(g.y)]
            V = θ.ω^2 .* (o .== permutedims(o)) + [θ.σ^2 * exp(-abs(p - q) / θ.τ) for p in u, q in u] + θ.s^2 * I
            logpdf(MvNormal(fill(θ.a, length(u)), V), r)
        end
    end
    g = ForwardDiff.gradient(exact, θ)
    for m in (NoLimits.Laplace(), NoLimits.FOCEI())
        v, gm = NoLimits.objective_and_gradient(m, dm, θ)
        @test v ≈ exact(θ) rtol = 1.0e-10
        @test gm ≈ g rtol = 1.0e-7
    end
    # Beside a hidden Markov outcome that reads the recursion, against all paths of its states. The effect is by
    # occasion ("c" and "d" have two), and the last rows of "b" need a state that is 1000 log units behind.
    markov = @Model model begin
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :occ)
        end
        @formulas begin
            h ~ DiscreteTimeDiscreteStatesHMM([0.9 0.1; 0.0 1.0], (Normal(φ * last, σ), Normal(a + 35, 1.0)), Categorical([1.0, 0.0]))
        end
    end
    dfm = copy(df)
    dfm.occ[[14, 15, 18, 19, 20]] .= ["c2", "c2", "d2", "d2", "d2"]
    dfm.h = [0.3, 2.5, 2.9, 3.0, 3.4, 0.2, 40.2, 2.4, 2.9, 3.1, -0.4, 2.0, 3.3, 3.0, 41.0, 0.1, 1.4, missing, 40.5, 39.5]
    dmm = DataModel(markov, dfm; primary_id = :ID, time_col = :t)
    P = [0.9 0.1; 0.0 1.0]
    paths = vec(collect(Iterators.product(ntuple(_ -> 1:2, 5)...)))
    function emission(θ, g, s, j)
        k = findlast(!ismissing, g.y[1:(j - 1)])
        return s == 1 ? Normal(θ.φ * (k === nothing ? 0.0 : g.y[k]), θ.σ) : Normal(θ.a + 35, 1.0)
    end
    logps(θ, g) = [
        sum(log(P[(1, p...)[j], p[j]]) + (ismissing(g.h[j]) ? 0.0 : logpdf(emission(θ, g, p[j], j), g.h[j])) for j in 1:5)
            for p in paths
    ]
    logsum(x) = maximum(x) + log(sum(exp.(x .- maximum(x))))
    exact_markov(θ) = exact(θ, dfm) + sum(g -> logsum(logps(θ, g)), groupby(dfm, :ID))
    v, gm = NoLimits.objective_and_gradient(NoLimits.Laplace(), dmm, θ)
    @test v ≈ exact_markov(θ) rtol = 1.0e-10
    @test gm ≈ ForwardDiff.gradient(exact_markov, θ) rtol = 1.0e-7
    # the statistics of SAEM's closed-form updates, for the persons with one and with two occasions
    for (i, η) in ((1, 5.0), (4, [5.0, 5.0]))
        st, ok = NoLimits._saem_collect_hmm_stats_individual(
            dmm, i, θ, ComponentArray(η = η), build_ll_cache(dmm), (; h = (family = :normal, target = :a, hmm_type = :discrete_time))
        )
        gi = groupby(dfm, :ID)[i]
        w = exp.(logps(θ, gi) .- logsum(logps(θ, gi)))
        rows(p, s) = [j for j in 1:5 if p[j] == s && !ismissing(gi.h[j])]
        @test ok
        @test vec(st.h.sum_w) ≈ [sum(w .* length.(rows.(paths, s))) for s in 1:2]
        @test vec(st.h.sum_wy) ≈ [sum(w[k] * sum(j -> gi.h[j] - mean(emission(θ, gi, s, j)) + θ.a, rows(p, s); init = 0.0) for (k, p) in enumerate(paths)) for s in 1:2]
    end
    # Simulated rows follow the simulated, not the observed rows before them.
    y = [collect(simulate_data(dm; rng = MersenneTwister(k), replace_missings = true).y)[1:5] for k in 1:4000]
    A = Matrix(1.0I, 5, 5)
    foreach(k -> A[k + 1, k] = -θ.φ, 1:4)
    V = A \ ([θ.ω^2 + θ.σ^2 * exp(-abs(p - q) / θ.τ) for p in t, q in t] + θ.s^2 * I) / A'
    @test cov(reduce(hcat, y); dims = 2) ≈ V rtol = 0.1
    # Loops that see one row alone, and rows that no density exists for, stop with a message.
    θη = (θ, ComponentArray(η = 5.0), NamedTuple(), (t = 0.0, last = 0.0))
    @test_throws "recursion over the rows" NoLimits.calculate_formulas_obs(model, θη...)
    @test_throws "depends on the rows before" logpdf(CAR1(0.0, 1.0, 1.0, 0.0), 0.0)
    @test_throws "cannot be censored" censored(CAR1(0.0, 1.0, 1.0, 0.0), 0.0, 1.0)
    @test_throws "FOCE does not support CAR1" fit_model(dm, NoLimits.FOCE())
    @test_throws "FOCE does not support CAR1" evaluate_objective(dm, NoLimits.FOCE(); theta = θ)
    row = (e = [0.0], P = [1.0], t = [1.0], τ = [1.0])
    @test_throws "same time" NoLimits._car1_predict(CAR1(0.0, 1.0, 1.0, 1.0), row, 1)
    @test_throws "same in all rows" NoLimits._car1_predict(CAR1(0.0, 1.0, 2.0, 2.0), row, 1)
    # a fit with precision = Float32 needs a likelihood in Float32
    given(T) = (d = CAR1(T(0.3), T(1), T(1), 2.5); NoLimits._car1_given(d, NoLimits._car1_predict(d, (e = T[0.4], P = T[0.2], t = [1.0], τ = [1.0]), 1)))
    @test given(Float32) isa Normal{Float32}
    @test std(given(Float32)) ≈ std(given(Float64)) && mean(given(Float32)) ≈ mean(given(Float64))
end

@testset "estimator options reject non-positive counts" begin
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, maxiters = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, n_chains = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, kappa = 0.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, consecutive_params = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, t0 = -1)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, mcmc_steps = 0)
    @test_throws ErrorException NoLimits.MCEM(; maxiters = 0)
    @test_throws ErrorException NoLimits.MCEM(; consecutive_params = 0)
    @test_throws ErrorException NoLimits.MCEM(; sample_schedule = 0)
    @test_throws ErrorException NoLimits.MCEM(; sample_schedule = Int[])
    @test_throws ErrorException NoLimits.MCEM(; sample_schedule = [10, 0])
    @test_throws ErrorException NoLimits.EBEOptions(; multistart_n = 0)
    @test_throws ErrorException NoLimits.EBEOptions(; multistart_n = 5, multistart_k = 6)
    @test_throws ErrorException NoLimits.EBEOptions(; max_rounds = 0)
    @test_throws ArgumentError NoLimits.GHQuadrature(; level = 0)
    @test_throws ArgumentError NoLimits.GHQuadrature(; level = (η = 0,))
    # Valid settings still construct.
    @test NoLimits.SAEM(; louis_draws = 50, maxiters = 3) isa NoLimits.SAEM
    @test NoLimits.MCEM(; sample_schedule = [5, 7]) isa NoLimits.MCEM
end

# Misspelled symbols used to silently select a different algorithm, and out-of-domain
# schedule/annealing values silently changed the estimator (#229).
@testset "estimator options reject invalid schedule settings" begin
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_schedule = :bad)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_phase2_kappa = NaN)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_phase2_kappa = 1.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_schedule = :exponetial)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_alpha = 2.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_iters = -5)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, small_n_chain_target = 0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, anneal_min_sd = 0.0)
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, var_lb_value = 0.0)
    @test_throws ErrorException NoLimits.MCMC(; turing_kwargs = (n_adapt = -1,))
    @test_throws ErrorException NoLimits.MCMC(; turing_kwargs = (n_samples = 0,))
    @test_throws ErrorException NoLimits.Laplace(; theta_tol = -1.0)
    # Deprecated keywords (#588) stay accepted; defaults do not warn.
    @test_deprecated NoLimits.Laplace(; theta_tol = 0.01)
    @test_deprecated NoLimits.FOCEI(; theta_tol = 0.01)
    @test_deprecated NoLimits.Laplace(; use_hutchinson = true)
    @test_deprecated NoLimits.Laplace(; hutchinson_n = 4)
    @test_logs NoLimits.Laplace(; theta_tol = 0.0, use_hutchinson = false, hutchinson_n = 8)
    # sa_anneal_alpha = 0 stays valid: it is the documented way to disable annealing.
    @test NoLimits.SAEM(; louis_draws = 50, sa_anneal_alpha = 0.0) isa NoLimits.SAEM

    # A custom γ schedule is checked where it is used, not just at construction.
    bad = NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom, sa_schedule_fn = (i, o) -> 2.0).saem
    @test_throws ErrorException NoLimits._saem_gamma_schedule(1, bad)
    good = NoLimits.SAEM(; louis_draws = 50, sa_schedule = :custom, sa_schedule_fn = (i, o) -> 0.25).saem
    @test NoLimits._saem_gamma_schedule(1, good) == 0.25
end

# Symbol-valued options also accept strings, so the Python/R bindings need no
# per-function conversion (#255). Invalid strings must fail exactly like invalid symbols.
@testset "symbol options accept strings (#255)" begin
    @test NoLimits._as_symbol("abc") === :abc
    @test NoLimits._as_symbol(:abc) === :abc
    @test NoLimits._as_symbol(nothing) === nothing

    s_str = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = "two_phase", sa_anneal_schedule = "linear",
        builtin_stats = "auto", resid_var_param = "σ",
        ebe_multistart_sampling = "random", ebe_rescue_multistart_sampling = "random"
    ).saem
    s_sym = NoLimits.SAEM(;
        louis_draws = 50,
        sa_schedule = :two_phase, sa_anneal_schedule = :linear,
        builtin_stats = :auto, resid_var_param = :σ,
        ebe_multistart_sampling = :random, ebe_rescue_multistart_sampling = :random
    ).saem
    @test s_str.sa_schedule === s_sym.sa_schedule
    @test s_str.sa_anneal_schedule === s_sym.sa_anneal_schedule
    @test s_str.builtin_stats === s_sym.builtin_stats
    @test s_str.resid_var_param === s_sym.resid_var_param
    @test s_str.ebe_multistart_sampling === s_sym.ebe_multistart_sampling
    @test s_str.ebe_rescue.sampling === s_sym.ebe_rescue.sampling
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_schedule = "bad")
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, sa_anneal_schedule = "exponetial")

    l_str = NoLimits.Laplace(; multistart_sampling = "random", nan_recovery = "fd")
    l_sym = NoLimits.Laplace(; multistart_sampling = :random, nan_recovery = :fd)
    @test l_str.multistart.sampling === l_sym.multistart.sampling
    @test l_str.nan_recovery === l_sym.nan_recovery

    for (T, kw) in (
            (NoLimits.FOCEI, :multistart_sampling), (NoLimits.GHQuadrature, :multistart_sampling),
        )
        @test getfield(T(; kw => "random").multistart, :sampling) ===
            getfield(T(; kw => :random).multistart, :sampling)
    end

    m_str = NoLimits.MCEM(; ebe_multistart_sampling = "random")
    m_sym = NoLimits.MCEM(; ebe_multistart_sampling = :random)
    @test m_str.ebe.sampling === m_sym.ebe.sampling
    @test NoLimits.MiniBatch(m_str; schedule = "all").schedule === :all
    @test NoLimits.MCEM_IS(; proposal = "prior").proposal ===
        NoLimits.MCEM_IS(; proposal = :prior).proposal

    @test NoLimits.EBEOptions(; sampling = "random").sampling ===
        NoLimits.EBEOptions(; sampling = :random).sampling
    @test NoLimits.MCIntegrator(; mode = "prior").mode ===
        NoLimits.MCIntegrator(; mode = :prior).mode
    @test_throws ErrorException NoLimits.MCIntegrator(; mode = "turnig")

    ms_str = NoLimits.Multistart(; sampling = "lhs", screening = "ebe")
    ms_sym = NoLimits.Multistart(; sampling = :lhs, screening = :ebe)
    @test (ms_str.sampling, ms_str.screening) === (ms_sym.sampling, ms_sym.screening)
    @test ms_sym.n_draws_requested == ms_sym.n_draws_used == 10
    for T in (NoLimits.Pooled, NoLimits.PooledMap)
        @test T(; refreeze_check = "refit").refreeze_check ===
            T(; refreeze_check = :refit).refreeze_check
        @test_throws ErrorException T(; refreeze_check = "warm")
    end

    dm = fx_nore_dm()
    @test NoLimits.get_params(dm; scale = "untransformed") ==
        NoLimits.get_params(dm; scale = :untransformed)
    @test_throws ErrorException NoLimits.get_params(dm; scale = "untransfomed")
    res = fx_mle()
    @test NoLimits.get_params(res; scale = "transformed") ==
        NoLimits.get_params(res; scale = :transformed)
    @test_throws ErrorException NoLimits.get_params(res; scale = "transfomed")
    # the result belongs to the caller: changing it changes neither the model nor the fit
    for x in (dm, res), scale in (:transformed, :untransformed)
        before = copy(NoLimits.get_params(x; scale))
        NoLimits.get_params(x; scale) .= 7.0
        getproperty(NoLimits.get_params(x), scale) .= 7.0
        @test NoLimits.get_params(x; scale) == before
    end
    for f in (NoLimits.get_bounds_transformed, NoLimits.get_bounds_untransformed)
        before = deepcopy(f(dm.model.fixed.fixed))
        foreach(b -> b .= 7.0, f(dm.model.fixed.fixed))
        @test f(dm.model.fixed.fixed) == before
    end

    m_str2 = set_solver_config(fx_nore_model(); saveat_mode = "auto", closed_form = "off")
    m_sym2 = set_solver_config(fx_nore_model(); saveat_mode = :auto, closed_form = :off)
    @test get_solver_config(m_str2).saveat_mode === get_solver_config(m_sym2).saveat_mode
    @test get_solver_config(m_str2).closed_form === get_solver_config(m_sym2).closed_form
end

# NamedTuple-shaped options also accept AbstractDicts, so a Python dict (which arrives
# as a PyDict) needs no wrapper-side conversion (#257). A dict argument must produce the
# same result as the NamedTuple spelling, and the same error when it is invalid.
@testset "NamedTuple options accept dicts (#257)" begin
    nt = NoLimits._as_namedtuple(Dict("a" => Dict(:b => 1), :c => 2.0))
    @test nt.a == (; b = 1)          # nested dicts convert too
    @test nt.c === 2.0
    # A PyDict is `AbstractDict{Any, Any}`; its values must arrive converted.
    @test NoLimits._as_namedtuple(Dict{Any, Any}("show_trace" => true)) == (; show_trace = true)
    @test NoLimits._as_namedtuple(Dict()) == NamedTuple()
    @test NoLimits._as_namedtuple(nothing) === nothing
    @test NoLimits._as_namedtuple((; x = 1)) == (; x = 1)
    # Non-symbol keys have no NamedTuple spelling: `constants_re` group levels are
    # matched by value, so an integer-keyed dict must survive unchanged.
    d_int = Dict(1 => 0.0)
    @test NoLimits._as_namedtuple(d_int) === d_int

    for T in (NoLimits.MLE, NoLimits.MAP, NoLimits.Pooled, NoLimits.PooledMap)
        @test T(; optim_kwargs = Dict("maxiters" => 4)).optim_kwargs ==
            T(; optim_kwargs = (; maxiters = 4)).optim_kwargs
    end
    for T in (NoLimits.Laplace, NoLimits.FOCEI, NoLimits.GHQuadrature)
        m_d = T(; optim_kwargs = Dict("maxiters" => 4), inner_kwargs = Dict(:abstol => 1.0e-4))
        m_nt = T(; optim_kwargs = (; maxiters = 4), inner_kwargs = (; abstol = 1.0e-4))
        @test m_d.optim_kwargs == m_nt.optim_kwargs
        @test m_d.inner.kwargs == m_nt.inner.kwargs
    end
    @test NoLimits.GHQuadrature(; level = Dict("η" => 5)).level ==
        NoLimits.GHQuadrature(; level = (; η = 5)).level
    @test_throws ArgumentError NoLimits.GHQuadrature(; level = Dict("η" => 0))

    s_d = NoLimits.SAEM(;
        louis_draws = 50,
        optim_kwargs = Dict("iterations" => 4), turing_kwargs = Dict("n_samples" => 2),
        ebe_optim_kwargs = Dict("maxiters" => 2), re_cov_params = Dict("η" => "ω"),
        sa_anneal_targets = Dict("ω" => 0.5)
    ).saem
    s_nt = NoLimits.SAEM(;
        louis_draws = 50,
        optim_kwargs = (; iterations = 4), turing_kwargs = (; n_samples = 2),
        ebe_optim_kwargs = (; maxiters = 2), re_cov_params = (; η = :ω),
        sa_anneal_targets = (; ω = 0.5)
    ).saem
    @test s_d.turing_kwargs == s_nt.turing_kwargs
    @test s_d.ebe_optim_kwargs == s_nt.ebe_optim_kwargs
    @test s_d.re_cov_params == s_nt.re_cov_params   # values name a parameter: :ω, not "ω"
    @test s_d.sa_anneal_targets == s_nt.sa_anneal_targets
    @test_throws ErrorException NoLimits.SAEM(; louis_draws = 50, turing_kwargs = Dict("n_samples" => 0))

    m_d = NoLimits.MCEM(;
        optim_kwargs = Dict("iterations" => 4), turing_kwargs = Dict("n_samples" => 2),
        ebe_optim_kwargs = Dict("maxiters" => 2)
    )
    m_nt = NoLimits.MCEM(;
        optim_kwargs = (; iterations = 4), turing_kwargs = (; n_samples = 2),
        ebe_optim_kwargs = (; maxiters = 2)
    )
    @test m_d.optim_kwargs == m_nt.optim_kwargs
    @test m_d.e_step.turing_kwargs == m_nt.e_step.turing_kwargs
    @test m_d.ebe.optim_kwargs == m_nt.ebe.optim_kwargs
    # Any other optim_kwargs value is rejected by every constructor (#533).
    for T in (
            NoLimits.MLE, NoLimits.MAP, NoLimits.Pooled, NoLimits.PooledMap, NoLimits.Laplace,
            NoLimits.FOCEI, NoLimits.GHQuadrature, NoLimits.MCEM, NoLimits.VEM,
        )
        @test_throws "$(nameof(T)): optim_kwargs must be a NamedTuple" T(; optim_kwargs = 5)
    end
    @test_throws "SAEM: optim_kwargs must be a NamedTuple" NoLimits.SAEM(; louis_draws = 50, optim_kwargs = [1])
    @test_throws "MiniBatch: optim_kwargs must be a NamedTuple" NoLimits.MiniBatch(NoLimits.MLE(); schedule = 2, optim_kwargs = 5)
    @test NoLimits.MCMC(; turing_kwargs = Dict("n_samples" => 2)).turing_kwargs ==
        NoLimits.MCMC(; turing_kwargs = (; n_samples = 2)).turing_kwargs
    @test_throws ErrorException NoLimits.MCMC(; turing_kwargs = Dict("n_samples" => 0))
    @test NoLimits.VI(; turing_kwargs = Dict("n_samples" => 2)).turing_kwargs ==
        NoLimits.VI(; turing_kwargs = (; n_samples = 2)).turing_kwargs
    @test NoLimits.Multistart(; dists = Dict("a" => Normal(0.0, 1.0))).dists ==
        NoLimits.Multistart(; dists = (; a = Normal(0.0, 1.0))).dists

    cfg_d = get_solver_config(set_solver_config(fx_nore_model(); kwargs = Dict("abstol" => 1.0e-8)))
    cfg_nt = get_solver_config(set_solver_config(fx_nore_model(); kwargs = (; abstol = 1.0e-8)))
    @test cfg_d.kwargs == cfg_nt.kwargs

    # ── fit_model options and its post-fit accessors ──
    dm = fx_nore_dm()
    mle = NoLimits.MLE(; optim_kwargs = (maxiters = 3,))
    fit_d = fit_model(
        dm, mle; constants = Dict("σ" => 0.5), penalty = Dict("a" => 10.0),
        theta_0_untransformed = Dict("a" => 0.25), ode_kwargs = Dict{Any, Any}(),
        serialization = _SER
    )
    fit_nt = fit_model(
        dm, mle; constants = (; σ = 0.5), penalty = (; a = 10.0),
        theta_0_untransformed = (; a = 0.25), serialization = _SER
    )
    @test NoLimits.get_params(fit_d; scale = :untransformed) ==
        NoLimits.get_params(fit_nt; scale = :untransformed)
    @test get_objective(fit_d) == get_objective(fit_nt)
    err(f) = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end
    e_d = err(() -> fit_model(dm, mle; constants = Dict("nope" => 1.0), serialization = _SER))
    e_nt = err(() -> fit_model(dm, mle; constants = (; nope = 1.0), serialization = _SER))
    @test !isempty(e_nt)
    @test e_d == e_nt
    @test_throws ErrorException fit_model(dm, mle; constants = [1.0], serialization = _SER)

    # Nested dict, and an integer group level that must not be turned into a symbol.
    res = fx_laplace()
    re_d = NoLimits.get_random_effects(res; constants_re = Dict("η" => Dict(1 => 0.0)))
    re_nt = NoLimits.get_random_effects(res; constants_re = (; η = Dict(1 => 0.0)))
    @test isequal(re_d.η, re_nt.η)
    @test NoLimits.get_loglikelihood(res; ode_kwargs = Dict("reltol" => 1.0e-6)) ==
        NoLimits.get_loglikelihood(res; ode_kwargs = (; reltol = 1.0e-6))
    e_lvl_d = err(() -> NoLimits.get_random_effects(res; constants_re = Dict("η" => Dict(99 => 0.0))))
    e_lvl_nt = err(() -> NoLimits.get_random_effects(res; constants_re = (; η = Dict(99 => 0.0))))
    @test !isempty(e_lvl_nt)
    @test e_lvl_d == e_lvl_nt
end

@testset "Poisson fast path at the λ=0 boundary (#249)" begin
    # 0 * log(0) used to be NaN, which the accumulator turned into -Inf for a case
    # Distributions scores at 0.0.
    @test NoLimits._fast_logpdf(Poisson(0.0), 0.0) == logpdf(Poisson(0.0), 0)
    @test NoLimits._fast_logpdf(Poisson(0.0), 0.0) == 0.0
    @test NoLimits._fast_logpdf(Poisson(0.0), 1.0) == -Inf
    for λ in (0.0, 1.0e-12, 0.5, 3.0), y in (0.0, 1.0, 4.0)
        @test NoLimits._fast_logpdf(Poisson(λ), y) ≈ logpdf(Poisson(λ), Int(y)) atol = 1.0e-10
    end
    # d/dλ logpdf(Poisson(λ), 0) = -1 at λ = 0; the NaN branch poisoned the Dual.
    g = ForwardDiff.derivative(λ -> NoLimits._fast_logpdf(Poisson(λ), 0.0), 0.0)
    @test g == -1.0
    # the same in FOCE(I), HMM emissions and copula margins
    d0(f) = ForwardDiff.derivative(f, 0.0)
    @test d0(λ -> NoLimits._outcome_logpdf(Poisson(λ), 0)) == -1.0
    @test d0(x -> d0(λ -> NoLimits._outcome_logpdf(Poisson(λ + x), 0))) == 0.0
    hmm(λ) = DiscreteTimeDiscreteStatesHMM([0.9 0.1; 0.2 0.8], (Poisson(λ), Poisson(2.0)), Categorical([0.5, 0.5]))
    @test d0(λ -> logpdf(hmm(λ), 0)) ≈ -0.55 / (0.55 + 0.45 * exp(-2.0)) rtol = 1.0e-12
    @test ForwardDiff.derivative(λ -> NoLimits._fast_logpdf(Poisson(λ), 2.0), 1.5) ≈ 2 / 1.5 - 1
end

@testset "Saturated Dual probabilities score like Float64 (#593)" begin
    # logistic(40) == 1.0 in Float64 but carries a partial; d/dx log logistic(x) = logistic(-x).
    sat(x) = 1 / (1 + exp(-x))
    score(d, y) = NoLimits._accum_obs_val(0.0, y, d, :y, 1)
    ε = sat(-40.0)
    cases = (
        (Bernoulli, x -> (sat(x),), 1, ε),
        (Binomial, x -> (3, sat(x)), 3, 3ε),
        (Binomial, x -> (3, 1 - sat(x)), 0, 3ε),
        (NegativeBinomial, x -> (2.0, sat(x)), 0, 2ε),
        (Categorical, x -> ([sat(x), 1 - sat(x)],), 1, ε),
        (Poisson, x -> (1 - sat(x),), 0, ε),   # rate 0 with a negative partial
        (Poisson, x -> (1 - sat(x),), 1, nothing),
        (Geometric, x -> (sat(x),), 2, nothing),
        (Geometric, x -> (sat(x),), 0, ε),
    )
    @test score(Geometric(1.0), 0) == NoLimits._outcome_logpdf(Geometric(1.0), 0) == 0.0   # not log(0) * 0
    for (D, args, y, dexp) in cases
        @test Distributions.params(NoLimits._outcome_dist(D, args(40.0)...)) == Distributions.params(D(args(40.0)...))
        v64 = score(NoLimits._outcome_dist(D, args(40.0)...), y)
        vd = score(NoLimits._outcome_dist(D, args(ForwardDiff.Dual(40.0, 1.0))...), y)
        @test ForwardDiff.value(vd) == v64
        if dexp !== nothing
            @test ForwardDiff.derivative(x -> score(NoLimits._outcome_dist(D, args(x)...), y), 40.0) ≈ dexp rtol = 1.0e-8
        end
    end
    # Geometric at a truncation bound that truncates nothing (0) and at one that does.
    for b in ((0, nothing), (0, 9), (nothing, 9), (1, nothing), (1, 9)), y in (1, 4)
        tg(p) = truncated(Geometric(p), b...)
        d1 = ForwardDiff.derivative(p -> score(tg(p), y), 0.3)
        @test ForwardDiff.value(score(tg(ForwardDiff.Dual(0.3, 1.0)), y)) ≈ logpdf(tg(0.3), y) rtol = 1.0e-12
        @test d1 ≈ (logpdf(tg(0.3 + 1.0e-6), y) - logpdf(tg(0.3 - 1.0e-6), y)) / 2.0e-6 rtol = 1.0e-6
    end
    # A primal value outside the support is still rejected, as for Float64.
    @test_throws DomainError NoLimits._outcome_dist(Geometric, 1 - sat(ForwardDiff.Dual(40.0, 1.0)))
    @test_throws DomainError Geometric(1 - sat(40.0))

    # Sites that call `logpdf` directly: FOCE and HMM emissions.
    T = ForwardDiff.Dual{Nothing, Float64, 1}
    binD(x) = NoLimits._outcome_dist(Binomial, 3, sat(x))
    @test NoLimits._foce_sum_logpdf([binD(40.0)], [3], nothing, Float64) ≈ 0.0 atol = 1.0e-12
    @test ForwardDiff.derivative(x -> NoLimits._foce_sum_logpdf([binD(x)], [3], nothing, typeof(x)), 40.0) ≈ 3ε rtol = 1.0e-8
    # The saturated transition entry 1 - sat(x) is 0.0 with a negative partial.
    hmm(x) = DiscreteTimeDiscreteStatesHMM(
        [sat(x) 1 - sat(x); 0.5 0.5], (binD(x), Binomial(3, 0.5)), Categorical([0.5, 0.5])
    )
    @test ForwardDiff.value(logpdf(hmm(ForwardDiff.Dual(40.0, 1.0)), 3)) ≈ logpdf(hmm(40.0), 3) rtol = 1.0e-12
    @test isfinite(ForwardDiff.derivative(x -> logpdf(hmm(x), 3), 40.0))
    mvhmm(x) = MVDiscreteTimeDiscreteStatesHMM(
        [sat(x) 1 - sat(x); 0.5 0.5], ((binD(x), Normal()), (Binomial(3, 0.5), Normal())),
        Categorical([0.5, 0.5])
    )
    @test ForwardDiff.value(logpdf(mvhmm(ForwardDiff.Dual(40.0, 1.0)), [3, 0.0])) ≈ logpdf(mvhmm(40.0), [3, 0.0]) rtol = 1.0e-12
    @test_throws DomainError NoLimits._hmm_check_transition_matrix([T(1.0) T(-1.0e-9); T(0.5) T(0.5)])

    # Constructors the @formulas rewrite routes: qualified, broadcast, map; keywords stay.
    rw(ex) = NoLimits._formulas_rewrite_calls(ex, Set{Symbol}(), Set{Symbol}())
    @test rw(:(Bernoulli(p))) == :(_outcome_dist(Bernoulli, p))
    @test rw(:(Distributions.Bernoulli(p))) == :(_outcome_dist(Distributions.Bernoulli, p))
    @test rw(:(Bernoulli.(p))) == :(_outcome_dist.(Bernoulli, p))
    @test rw(:(map(Binomial, n, p))) == :(map(_OutcomeCtor{Binomial}(), n, p))
    @test rw(:(Bernoulli(p; check_args = false))) == :(Bernoulli(p; check_args = false))
    # @helpers bodies get the same routing.
    h = @helpers begin
        mk(p) = Bernoulli(p)
        mkv(p) = Bernoulli.(p)
        mkm(p) = map(Binomial, [3], p)
    end
    @test ForwardDiff.derivative(x -> logpdf(h.mk(sat(x)), 1), 40.0) ≈ ε rtol = 1.0e-8
    @test ForwardDiff.derivative(x -> logpdf(only(h.mkv([sat(x)])), 1), 40.0) ≈ ε rtol = 1.0e-8
    @test only(h.mkm([sat(ForwardDiff.Dual(40.0, 1.0))])) isa Binomial
end

@testset "Dual outcome containers score like Float64 (#604)" begin
    sat(x) = 1 / (1 + exp(-x))
    od = NoLimits._outcome_dist
    score(d, y) = NoLimits._accum_obs_val(0.0, y, d, :y, 1)
    bin(p) = od(Binomial, 3, p)
    ber(p) = od(Bernoulli, p)
    mix(c, w) = od(MixtureModel, c, w)
    prod2(x) = product_distribution([bin(sat(x)), bin(sat(x - 1) / 2)])
    mix2(x) = mix([bin(sat(x)), bin(sat(x) / 2)], [0.7, 0.3])
    # every case has a component probability or weight that rounds to 0 or 1 at x = 40
    cases = (
        (prod2, [3, 1]),
        (x -> product_distribution([bin(sat(x)), Poisson(1 + sat(x - 1))]), [3, 1]), # abstract component type
        (x -> product_distribution(bin(sat(x)), Normal(x / 10, 1.0)), [3, 1.5]), # tuple of components
        (mix2, 3),
        (x -> mix([ber(1 - sat(x)), ber(sat(x) / 2)], [0.7, 0.3]), 1), # component at -Inf
        (x -> mix([od(Geometric, sat(x)), od(Geometric, sat(x) / 2)], [0.7, 0.3]), 2),
        (x -> mix([Binomial(3, 0.8), Binomial(3, 0.3)], [sat(x), 1 - sat(x)]), 2), # weight at 0
        (x -> product_distribution([mix2(x), mix2(x - 1)]), [3, 2]),
        (x -> mix([prod2(x), product_distribution([bin(0.5), bin(sat(x))])], [0.4, 0.6]), [3, 2]), # second product at -Inf
        (x -> censored(bin(sat(x)); lower = 1), 3),
        (x -> censored(mix2(x); lower = 1), 3),
        (x -> 1 + bin(sat(x)), 4),
        # inert truncation bounds have NaN partials in Distributions
        (x -> mix([truncated(Normal(x / 10, x / 40), 0.0, Inf), Normal(x / 10, 1.0)], [0.7, 0.3]), 1.5),
        (x -> truncated(mix([Normal(x / 10, 1.0), Normal(1.0, 2.0)], [sat(x), 1 - sat(x)]), 0.0, 9.0), 1.5),
    )
    fdm = FiniteDifferences.central_fdm(5, 1)
    # log ∫ p(y | x) N(x; β, ω²) dx on a wide grid, whose far nodes saturate at both ends
    z = range(-10.0, 10.0; length = 41)
    function marginal(mk, y, v)
        ls = map(zk -> (l = NoLimits._accum_obs_val(zero(eltype(v)), y, mk(v[1] + v[2] * zk), :y, 1); exp(l - zk^2 / 2)), z)
        return log(sum(ls))
    end
    for (mk, y) in cases
        d = mk(40.0)
        @test NoLimits._fast_logpdf(d, y) === nothing # Float64 stays with `logpdf`
        @test NoLimits._outcome_logpdf(d, y) === logpdf(d, y)
        for f in (score, NoLimits._outcome_logpdf)
            v = f(mk(ForwardDiff.Dual(40.0, 1.0)), y)
            @test ForwardDiff.value(v) ≈ logpdf(d, y) atol = 1.0e-12
            @test ForwardDiff.partials(v, 1) ≈ fdm(x -> f(mk(x), y), 40.0) atol = 1.0e-8
            @test isfinite(ForwardDiff.derivative(x -> ForwardDiff.derivative(u -> f(mk(u), y), x), 40.0))
        end
    end
    for (mk, y) in cases[1:12]
        v0 = [2.0, 6.0]
        f = v -> marginal(mk, y, v)
        r = ForwardDiff.gradient!(ForwardDiff.DiffResults.GradientResult(v0), f, v0)
        @test ForwardDiff.DiffResults.value(r) ≈ f(v0) rtol = 1.0e-12
        @test ForwardDiff.DiffResults.gradient(r) ≈ FiniteDifferences.grad(fdm, f, v0)[1] rtol = 1.0e-7
    end
    # a weight of exactly 0 keeps its derivative p₂(y) / p₁(y) - 1
    fw(w) = score(mix([Binomial(3, 0.8), Binomial(3, 0.3)], [1 - w, w]), 1)
    @test ForwardDiff.derivative(fw, 0.0) ≈ pdf(Binomial(3, 0.3), 1) / pdf(Binomial(3, 0.8), 1) - 1
    # impossible under every component, wrong length, partly observed: as for Float64
    xd = ForwardDiff.Dual(40.0, 1.0)
    @test score(mix([bin(sat(xd)), bin(sat(xd))], [0.4, 0.6]), 1) == -Inf
    @test_throws DimensionMismatch score(prod2(xd), [3])
    @test_throws "partially observed" score(prod2(xd), [3, missing])
    @test_throws DomainError mix([Normal(), Normal()], [sat(xd), 0.5])
    # multivariate HMM emission
    hmm(x) = MVDiscreteTimeDiscreteStatesHMM(
        [0.6 0.4; 0.5 0.5], (prod2(x), product_distribution([Binomial(3, 0.5), Binomial(3, 0.5)])), Categorical([0.5, 0.5])
    )
    @test ForwardDiff.value(logpdf(hmm(xd), [3, 1])) ≈ logpdf(hmm(40.0), [3, 1]) rtol = 1.0e-12
    @test NoLimits._formulas_rewrite_calls(:(MixtureModel(c, w)), Set{Symbol}(), Set{Symbol}()) ==
        :(_outcome_dist(MixtureModel, c, w))
end

@testset "CategoricalLogits and CategoricalLogitsSequence (#717)" begin
    sm(z) = exp.(z .- maximum(z)) ./ sum(exp.(z .- maximum(z)))
    z = [0.3, -1.2, 2.0, 0.0, 700.0 - 699.5]
    d, c = CategoricalLogits(z), Categorical(sm(z))
    for k in 0:6
        @test logpdf(d, k) ≈ logpdf(c, k) atol = 1.0e-12
        @test logpdf(d, Float64(k)) ≈ logpdf(c, k) atol = 1.0e-12
        @test cdf(d, k) ≈ cdf(c, k) atol = 1.0e-12
    end
    @test [quantile(d, q) for q in (0.05, 0.3, 0.7, 0.99)] == [quantile(c, q) for q in (0.05, 0.3, 0.7, 0.99)]
    # shared logits normalise once in a product
    @test logpdf(product_distribution(fill(d, 3)), [1, 3, 3]) ≈ logpdf(product_distribution(fill(c, 3)), [1, 3, 3]) atol = 1.0e-12
    @test logpdf(d, 2.5) == -Inf
    @test logpdf(CategoricalLogits([1000.0, 0.0]), 2) ≈ -1000.0 # stable at large logits
    @test mode(d) == mode(c) && mean(d) ≈ mean(c) && var(d) ≈ var(c)
    @test ncategories(d) == 5 && support(d) == 1:5 && probs(d) ≈ probs(c)
    r1, r2 = MersenneTwister(3), MersenneTwister(3)
    @test [rand(r1, d) for _ in 1:200] == [rand(r2, c) for _ in 1:200]
    draws = rand(MersenneTwister(5), d, 20_000)
    @test [count(==(k), draws) / 20_000 for k in 1:5] ≈ probs(c) atol = 0.015
    @test (@inferred logpdf(d, 3)) isa Float64
    @test (@inferred logpdf(CategoricalLogits(Float32.(z)), 3)) isa Float32
    @test logpdf(CategoricalLogits(Float32.(z)), 9) === -Inf32
    g = ForwardDiff.gradient(v -> logpdf(CategoricalLogits(v), 3), z)
    @test g ≈ (1:5 .== 3) .- sm(z) atol = 1.0e-12
    @test ForwardDiff.hessian(v -> logpdf(CategoricalLogits(v), 3), z) ≈
        ForwardDiff.hessian(v -> log(sm(v)[3]), z) atol = 1.0e-10

    Z = [z reverse(z) 0.1 .* z]
    s = CategoricalLogitsSequence(Z)
    pd = product_distribution([Categorical(sm(col)) for col in eachcol(Z)])
    @test length(s) == 3 && ncategories(s) == 5
    for ids in ([1, 5, 3], [2.0, 2.0, 4.0])
        @test logpdf(s, ids) ≈ logpdf(pd, ids) atol = 1.0e-12
    end
    @test logpdf(s, [1, 6, 3]) == -Inf
    @test_throws DimensionMismatch logpdf(s, [1, 2])
    @test (@inferred logpdf(CategoricalLogitsSequence(Float32.(Z)), [1, 2, 3])) isa Float32
    @test mean(s) ≈ mean(pd) && var(s) ≈ var(pd) && mode(s) == [mode(Categorical(sm(col))) for col in eachcol(Z)]
    @test rand(MersenneTwister(4), s) isa Vector{Int}
    @test rand(MersenneTwister(4), s) == [rand(MersenneTwister(4), pd)...]
    gs = ForwardDiff.gradient(v -> logpdf(CategoricalLogitsSequence(reshape(v, 5, 3)), [1, 5, 3]), vec(Z))
    @test gs ≈ ForwardDiff.gradient(v -> logpdf(product_distribution([Categorical(sm(col)) for col in eachcol(reshape(v, 5, 3))]), [1, 5, 3]), vec(Z)) atol = 1.0e-12
    @test NoLimits._dist_marginals(s)[2] isa CategoricalLogits

    # Same Laplace fit as the softmax `Categorical` formulation; post-fit tools work for both forms.
    df0 = DataFrame(ID = repeat(1:12, inner = 4), t = repeat(1.0:4.0, 12))
    df0.y = ones(Int, nrow(df0))
    df0.s = [[1, 1] for _ in 1:nrow(df0)]
    m_logits = @Model begin
        @fixedEffects begin
            a = RealVector([0.2, -0.1])
            ω = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ CategoricalLogits([a[1] + η, a[2] * t, 0.0])
            s ~ CategoricalLogitsSequence(hcat([a[1] + η, a[2] * t, 0.0], [a[2], 0.0, η]))
        end
    end
    m_cat = @Model begin
        @fixedEffects begin
            a = RealVector([0.2, -0.1])
            ω = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Categorical(exp.([a[1] + η, a[2] * t, 0.0]) ./ sum(exp.([a[1] + η, a[2] * t, 0.0])))
            s ~ product_distribution([Categorical(exp.([a[1] + η, a[2] * t, 0.0]) ./ sum(exp.([a[1] + η, a[2] * t, 0.0]))), Categorical(exp.([a[2], 0.0, η]) ./ sum(exp.([a[2], 0.0, η])))])
        end
    end
    sim = simulate_data(
        DataModel(m_logits, df0; primary_id = :ID, time_col = :t);
        rng = MersenneTwister(1), theta_untransformed = ComponentArray(a = [1.0, -0.5], ω = 1.2)
    )
    @test all(in(1:3), sim.y)
    @test all(v -> length(v) == 2 && all(in(1:3), v), sim.s)
    dm_l = DataModel(m_logits, sim; primary_id = :ID, time_col = :t)
    dm_c = DataModel(m_cat, sim; primary_id = :ID, time_col = :t)
    θ0 = NoLimits.get_params(dm_l; scale = :untransformed)
    o_l = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_l, θ0)
    o_c = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm_c, θ0)
    @test o_l[1] ≈ o_c[1] rtol = 1.0e-10
    @test collect(o_l[2]) ≈ collect(o_c[2]) rtol = 1.0e-8
    r_l = fit_model(dm_l, NoLimits.Laplace())
    r_c = fit_model(dm_c, NoLimits.Laplace())
    @test NoLimits.get_objective(r_l) ≈ NoLimits.get_objective(r_c) rtol = 1.0e-6
    @test collect(NoLimits.get_params(r_l; scale = :untransformed)) ≈
        collect(NoLimits.get_params(r_c; scale = :untransformed)) rtol = 1.0e-3
    # each call re-solves the EB modes to the inner tolerance, so the values agree to about 1e-10
    @test NoLimits.get_loglikelihood(r_l) ≈ NoLimits.get_loglikelihood(dm_c, r_l) rtol = 1.0e-8
    kw = (; residuals = [:pit, :raw, :pearson, :logscore], randomize_discrete = false)
    rd_l = get_residuals(r_l; kw...)
    rd_c = get_residuals(r_l; dm = dm_c, kw...)
    @test all(!ismissing, rd_l.res_raw) && all(!ismissing, rd_l.logscore)
    for col in (:pit, :res_raw, :res_pearson, :logscore)
        # each call re-solves the empirical Bayes modes to the inner tolerance
        @test all(isapprox.(rd_l[!, col], rd_c[!, col]; atol = 1.0e-7))
    end
    @test_throws "does not support outcome distribution" fit_model(dm_l, NoLimits.FOCEI())

    # Padded token sequences (#719): only the observed positions are scored.
    sim_m = copy(sim)
    sim_m.s = [Union{Missing, Int}[k % 3 == 1 ? missing : v[1], k % 3 == 2 ? missing : v[2]] for (k, v) in enumerate(sim.s)]
    dm_m = DataModel(m_logits, sim_m; primary_id = :ID, time_col = :t)
    ηs = [ComponentArray(η = 0.1 * k - 0.6) for k in 1:12]
    lsm(z) = z .- log(sum(exp.(z)))
    function hand(a)
        return sum(eachrow(sim_m)) do r
            η = ηs[r.ID].η
            c1, c2 = [a[1] + η, a[2] * r.t, 0.0], [a[2], 0.0, η]
            l = lsm(c1)[r.y]
            for (j, c) in enumerate((c1, c2))
                ismissing(r.s[j]) || (l += lsm(c)[r.s[j]])
            end
            l
        end
    end
    llm(a) = NoLimits.loglikelihood(dm_m, ComponentArray(vcat(a, θ0.ω), getaxes(θ0)), ηs; serialization = NoLimits.EnsembleSerial())
    @test llm(collect(θ0.a)) ≈ hand(θ0.a) rtol = 1.0e-12
    @test ForwardDiff.gradient(llm, collect(θ0.a)) ≈ ForwardDiff.gradient(hand, collect(θ0.a)) rtol = 1.0e-10
    @test NoLimits.loglikelihood(DataModel(m_cat, sim_m; primary_id = :ID, time_col = :t), θ0, ηs) ≈ llm(collect(θ0.a)) rtol = 1.0e-12
    @test nrow(simulate_data(dm_m; rng = MersenneTwister(2))) == nrow(sim_m)
    rd_m = get_residuals(r_l; dm = dm_m, kw...)
    @test count(!ismissing, rd_m.logscore) > 0
    @test_throws "does not support outcome distribution" fit_model(dm_m, NoLimits.FOCEI())
    # shared logits through the product branch
    pz, cell = product_distribution(fill(CategoricalLogits(z), 3)), NoLimits._MaskedCell(Union{Missing, Int}[2, missing, 4])
    @test NoLimits._masked_logpdf(pz, cell, :s, 1) ≈ lsm(z)[2] + lsm(z)[4] rtol = 1.0e-12
    @test ForwardDiff.gradient(v -> NoLimits._masked_logpdf(product_distribution(fill(CategoricalLogits(v), 3)), cell, :s, 1), z) ≈
        ForwardDiff.gradient(v -> lsm(v)[2] + lsm(v)[4], z) rtol = 1.0e-10
end

# A dispatch-visible ensemble type: `_ensemble_nthreads` is the one place the
# `serialization` object is dispatched on, so a spy can record that the exact object
# passed by the caller reached the cache builder (#244).
struct _SpyEnsemble <: SciMLBase.EnsembleAlgorithm end
const _SPY_CALLS = Ref(0)
NoLimits._ensemble_nthreads(::_SpyEnsemble) = (_SPY_CALLS[] += 1; Threads.maxthreadid())

@testset "GHQ get_loglikelihood dispatches the supplied ensemble (#244)" begin
    dm = fx_re_dm()
    res = fx_ghq()
    _SPY_CALLS[] = 0
    ll_spy = get_loglikelihood(dm, res; serialization = _SpyEnsemble())
    @test _SPY_CALLS[] == 1
    @test isfinite(ll_spy)
    @test ll_spy ≈ get_loglikelihood(dm, res; serialization = _INV_SER)
end

@testset "get_loglikelihood_quadrature accepts any Integer level (#243)" begin
    dm = fx_re_dm()
    res = fx_ghq()
    ll = get_loglikelihood_quadrature(dm, res; level = 2, serialization = _INV_SER)
    @test get_loglikelihood_quadrature(
        dm, res; level = Int8(2), serialization = _INV_SER
    ) == ll
    @test get_loglikelihood_quadrature(
        dm, res; level = UInt(2), serialization = _INV_SER
    ) == ll
    @test_throws ArgumentError get_loglikelihood_quadrature(
        dm, res; level = 0, serialization = _INV_SER
    )
end

# Shared mini-batch infrastructure behind SAEM/MCEM and the MLE/MAP outer loop (#281).
import Optimisers
import OptimizationOptimJL
using Random: MersenneTwister

mutable struct _MBRecorder
    nb::Vector{Int}
    it::Vector{Int}
    rngs::Vector{Any}
end
_MBRecorder() = _MBRecorder(Int[], Int[], Any[])
function (r::_MBRecorder)(nbatches::Int, iter::Int, rng)
    push!(r.nb, nbatches)
    push!(r.it, iter)
    push!(r.rngs, rng)
    return [1, 2]
end

# No installed optimizer opts out of callbacks, so declare one here.
struct _MBNoCallbackOpt <: NoLimits.SciMLBase.AbstractOptimizationAlgorithm end
NoLimits.SciMLBase.allowscallback(::_MBNoCallbackOpt) = false

struct _MBCustomMethod <: NoLimits.FittingMethod end

@testset "mini-batch schedule helpers (#281)" begin
    NL = NoLimits
    rng = MersenneTwister(42)

    @testset "_schedule_batches!" begin
        buf = Int[]
        @test NL._schedule_batches!(buf, :all, 5, 1, rng) == 1:5
        sel = NL._schedule_batches!(Int[], 3, 5, 1, rng)
        @test length(sel) == 3
        @test allunique(sel)
        @test all(i -> 1 <= i <= 5, sel)
        @test length(NL._schedule_batches!(Int[], 9, 5, 1, rng)) == 5
        @test_throws ErrorException NL._schedule_batches!(Int[], 0, 5, 1, rng)
        @test_throws ErrorException NL._schedule_batches!(Int[], -2, 5, 1, rng)
        @test NL._schedule_batches!(Int[], (n, it, r) -> [2, 4], 5, 1, rng) == [2, 4]
        @test NL._schedule_batches!(Int[], _MBRecorder(), 5, 1, rng) == [1, 2]
        @test_throws ErrorException NL._schedule_batches!(Int[], "x", 5, 1, rng)
        @test_throws ErrorException NL._schedule_batches!(Int[], 1.5, 5, 1, rng)
        # a Bool mask or Float indices are rejected, not read as batch 1 (#469)
        @test_throws ArgumentError NL._schedule_batches!(Int[], (n, it, r) -> trues(n), 5, 1, rng)
        @test_throws ArgumentError NL._schedule_batches!(Int[], (n, it, r) -> [1.0, 2.0], 5, 1, rng)
    end

    @testset "_check_update_schedule" begin
        @test NL._check_update_schedule(:all, "X") === :all
        @test NL._check_update_schedule(3, "X") == 3
        f = (n, it, r) -> [1]
        @test NL._check_update_schedule(f, "X") === f
        r = _MBRecorder()
        @test NL._check_update_schedule(r, "X") === r
        @test_throws ErrorException NL._check_update_schedule(0, "X")
        @test_throws ErrorException NL._check_update_schedule(-1, "X")
        @test_throws ErrorException NL._check_update_schedule("x", "X")
        @test_throws ErrorException NL._check_update_schedule(1.5, "X")
    end

    @testset "_minibatch_state lifecycle" begin
        @test NL._minibatch_state(:all, 5, MersenneTwister(1)) === nothing

        st = NL._minibatch_state(2, 5, MersenneTwister(1))
        @test NL._minibatch_current!(nothing) === nothing
        NL._minibatch_current!(st)
        sel1 = copy(st.selected)
        @test length(sel1) == 2
        @test issorted(sel1)
        @test NL._minibatch_scale(st) == 5 / 2
        @test NL._minibatch_scale(nothing) == 1.0
        NL._minibatch_current!(st)
        @test st.selected == sel1              # same iteration keeps the selection
        @test st.iter == 1
        NL._minibatch_advance!(st)
        NL._minibatch_current!(st)
        @test st.iter == 2
        @test length(st.selected) == 2

        # A schedule callable sees the fit rng and one iteration index per advance.
        rec = _MBRecorder()
        rng_fit = MersenneTwister(3)
        st2 = NL._minibatch_state(rec, 4, rng_fit)
        for _ in 1:3
            NL._minibatch_current!(st2)
            NL._minibatch_advance!(st2)
        end
        @test rec.it == [1, 2, 3]
        @test all(==(4), rec.nb)
        @test all(r -> r === rng_fit, rec.rngs)

        # A callable may return any iterable of Int, including an immutable range (#323).
        st_rng = NL._minibatch_state((n, it, r) -> 1:2, 3, MersenneTwister(1))
        NL._minibatch_current!(st_rng)
        @test st_rng.selected == [1, 2]

        st3 = NL._minibatch_state((n, it, r) -> Int[], 4, MersenneTwister(1))
        @test_throws ErrorException NL._minibatch_current!(st3)
        st4 = NL._minibatch_state((n, it, r) -> [7], 4, MersenneTwister(1))
        @test_throws ErrorException NL._minibatch_current!(st4)
    end

    @testset "MiniBatch optimizer resolution" begin
        @test NL._resolve_outer_optimizer(nothing) isa OptimizationOptimJL.LBFGS
        opt(o; s = 3, m = NL.MLE()) = first(NL._minibatch_optimizer(m, s, o, nothing))
        @test opt(nothing; s = :all) isa OptimizationOptimJL.LBFGS
        default_adam = opt(nothing)
        @test default_adam isa Optimisers.Adam
        # Adam(1e-3) did not converge in the default iteration budget (#323).
        @test default_adam.eta == 0.01
        @test_logs (:warn, r"stochastic") opt(OptimizationOptimJL.LBFGS())
        adam = Optimisers.Adam(0.1)
        @test (@test_logs opt(adam)) === adam
        lb = OptimizationOptimJL.LBFGS()
        @test (@test_logs opt(lb; s = :all)) === lb
        chain = Optimisers.OptimiserChain(Optimisers.ClipGrad(1.0), Optimisers.Adam(0.1))
        @test chain isa Optimisers.AbstractRule
        @test (@test_logs opt(chain)) === chain

        # Optimizers that reject callbacks cannot carry the schedule.
        @test_throws ErrorException opt(_MBNoCallbackOpt())
        @test opt(_MBNoCallbackOpt(); s = :all) isa _MBNoCallbackOpt
    end

    @testset "_update_schedule accessor" begin
        @test NL._update_schedule(NL.MLE()) === :all
        @test NL._update_schedule(NL._minibatch_method(NL.MiniBatch(NL.MLE(); schedule = 3))) == 3
        # Custom dev-API methods have no such field and fall back to :all.
        @test NL._update_schedule(_MBCustomMethod()) === :all
        @test_throws ErrorException NL.MiniBatch(_MBCustomMethod(); schedule = 2)
    end

    @testset "_minibatch_solve_kwargs" begin
        st = NL._minibatch_state(2, 5, MersenneTwister(1))
        @test NL._minibatch_solve_kwargs((; maxiters = 2), Optimisers.Adam(), nothing, Returns(nothing)) ==
            (; maxiters = 2)

        kw = NL._minibatch_solve_kwargs((;), Optimisers.Adam(), st, Returns(nothing))
        @test kw.maxiters == 1000
        @test kw.save_best == false
        @test haskey(kw, :callback)
        @test NL._minibatch_solve_kwargs((; maxiters = 7), Optimisers.Adam(), st, Returns(nothing)).maxiters == 7

        kw_lb = NL._minibatch_solve_kwargs((;), OptimizationOptimJL.LBFGS(), st, Returns(nothing))
        @test keys(kw_lb) == (:callback,)

        # A user callback is chained, and repeated iteration numbers advance once.
        seen = Int[]
        invalidated = Ref(0)
        st2 = NL._minibatch_state(2, 5, MersenneTwister(1))
        cb = NL._minibatch_solve_kwargs(
            (; callback = (state, args...) -> (push!(seen, state.iter); false)),
            Optimisers.Adam(), st2, () -> (invalidated[] += 1)
        ).callback
        @test cb((; iter = 1)) == false
        @test cb((; iter = 1)) == false
        @test seen == [1, 1]
        @test st2.iter == 2
        @test invalidated[] == 1
        @test cb((; iter = 2)) == false
        @test st2.iter == 3
        @test invalidated[] == 2

        # Solvers that never set `iter` leave it at 0; the schedule must still advance.
        st3 = NL._minibatch_state(2, 5, MersenneTwister(1))
        cb0 = NL._minibatch_solve_kwargs(
            (;), Optimisers.Adam(), st3, Returns(nothing)
        ).callback
        for _ in 1:3
            @test cb0((; iter = 0)) == false
        end
        @test st3.iter == 4
    end
end

@testset "post-fit convergence checks" begin
    NL = NoLimits
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
            ω = RealNumber(0.4, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end
    n, m = 10, 4
    rng = MersenneTwister(3)
    df = DataFrame(ID = repeat(1:n, inner = m), t = repeat(1.0:m, n))
    eta = 0.7 * randn(rng, n)
    df.y = 1.5 .+ eta[df.ID] .+ 0.4 * randn(rng, n * m)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    lbfgs = OptimizationOptimJL.LBFGS()

    # Descent probe on a constructed objective: a location far from the start is found,
    # a true minimum, a NaN gradient and a gradient pointing out of an active bound are not.
    f(z) = (z[1] - 1.0e6)^2 * 1.0e-12 + z[2]^2
    g(z) = [2.0e-12 * (z[1] - 1.0e6), 2 * z[2]]
    @test NL._postfit_descent_problem(f, g, [0.2, 0.0], nothing, nothing) isa String
    @test NL._postfit_descent_problem(f, g, [1.0e6, 0.0], nothing, nothing) === nothing
    @test occursin("NaN", NL._postfit_descent_problem(f, z -> [NaN, 0.0], [0.2, 0.0], nothing, nothing))
    @test NL._postfit_descent_problem(f, g, [0.2, 0.0], [0.2, -1.0], [2.0e6, 1.0]) isa String
    @test NL._postfit_descent_problem(f, g, [0.2, 0.0], [0.2, -1.0], [0.2, 1.0]) === nothing
    # Tolerances follow a small common weight scale (#459).
    fs(z) = 1.0e-9 * (z[1] - 1.0)^2
    gs(z) = [2.0e-9 * (z[1] - 1.0)]
    @test NL._postfit_descent_problem(fs, gs, [0.0], nothing, nothing) === nothing
    @test NL._postfit_descent_problem(fs, gs, [0.0], nothing, nothing; scale = 1.0e-9) isa String
    dfw = copy(df)
    dfw.w = fill(1.0e-9, nrow(dfw))
    dmw = DataModel(model, dfw; primary_id = :ID, time_col = :t, weights = :w)
    @test NL._weight_scale(dmw) ≈ 1.0e-9
    @test NL._weight_scale(dm) == 1.0
    @test_logs (:warn, r"weights are below 1e-6") NL._warn_small_weights(dmw)
    # likelihood_weights scale the objective as well (#554)
    dfl = copy(df)
    dfl.lw = fill(1.0e-12, nrow(dfl))
    dml = DataModel(model, dfl; primary_id = :ID, time_col = :t, likelihood_weights = :lw)
    @test NL._weight_scale(dml) ≈ 1.0e-12
    @test_logs (:warn, r"weights are below 1e-6") NL._warn_small_weights(dml)
    res_lw = fit_model(dml, NL.Laplace())
    @test NL.get_converged(res_lw) === false
    # the reason is stored with the fit (#646)
    @test !isempty(NL.get_notes(res_lw).not_converged)
    res_ok = fit_model(dm, NL.Laplace())
    @test isempty(NL.get_notes(res_ok).not_converged) == NL.get_converged(res_ok)

    # Zero iterations (e.g. a NaN gradient at the start) is not convergence for a
    # gradient-based optimizer; derivative-free optimizers and unconverged fits are untouched.
    @test (@test_logs (:warn, r"zero iterations") NL._postfit_converged(true, "Laplace", dm, lbfgs; niter = 0)) === false
    @test NL._postfit_converged(true, "Laplace", dm, OptimizationOptimJL.NelderMead(); niter = 0) === true
    # Under a box NelderMead runs inside Fminbox and can stop early: probe it (#492).
    @test (@test_logs (:warn, r"still decreases") NL._postfit_converged(true, "MLE", dm, OptimizationOptimJL.NelderMead(); f = f, g = g, z = [0.2, 0.0], lb = [-1.0e7, -1.0], ub = [1.0e7, 1.0])) === false
    @test NL._postfit_converged(true, "MLE", dm, OptimizationOptimJL.NelderMead(); f = f, g = g, z = [0.2, 0.0]) === true
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 0) === false
    @test NL._postfit_converged(missing, "Laplace", dm, lbfgs; niter = 0) === missing
    # A start that already is the optimum takes zero iterations and is converged.
    @test NL._postfit_converged(true, "MLE", dm, lbfgs; niter = 0, f = f, g = g, z = [1.0e6, 0.0]) === true
    @test (@test_logs (:warn, r"zero iterations") NL._postfit_converged(true, "MLE", dm, lbfgs; niter = 0, f = f, g = z -> [NaN, 0.0], z = [1.0e6, 0.0])) === false
    @test (@test_logs (:warn, r"zero iterations") NL._postfit_converged(true, "MLE", dm, lbfgs; niter = 0, f = f, g = g, z = [1.0e6, 1.0])) === false
    # A failed line search (#646) is decided by the probes: converged at a minimum, not where
    # the objective still decreases or the gradient is NaN. Other failed retcodes stand.
    @test NL._ls_stalled((; original = (; stopped_by = (; ls_failed = true))))
    @test !NL._ls_stalled((; original = (; stopped_by = (; ls_failed = false, iterations = true))))
    @test !NL._ls_stalled((; u = [0.0]))
    # the second phase went on after the failed line search and reached its limit
    @test !NL._ls_stalled((; retcode = SciMLBase.ReturnCode.MaxIters, original = (; stopped_by = (; ls_failed = true))))
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [1.0e6, 0.0], stalled = true) === true
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [0.2, 0.0], stalled = true) === false
    why = String[]
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [0.2, 0.0], stalled = true, reasons = why) === false
    @test only(why) isa String
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = z -> [NaN, 0.0], z = [1.0e6, 0.0], stalled = true) === false
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = f, g = g, z = [1.0e6, 0.0]) === false
    @test NL._postfit_converged(false, "Laplace", dm, OptimizationOptimJL.NelderMead(); niter = 5, f = f, g = g, z = [1.0e6, 0.0], stalled = true) === false
    # held log records reach the current logger only on release
    @test_logs (:warn, "held") begin
        held = NL._HeldLogs()
        NL.Logging.with_logger(() -> @warn("held"), held)
        @test length(held.records) == 1
        NL._release_logs(held)
    end
    # Narrow valley: no coordinate step decreases the objective, the gradient direction does.
    fv(z) = 1.0e6 * (z[1] - z[2])^2 - 0.01 * (z[1] + z[2])
    gv(z) = [2.0e6 * (z[1] - z[2]) - 0.01, -2.0e6 * (z[1] - z[2]) - 0.01]
    @test NL._postfit_descent_problem(fv, gv, [0.0, 0.0], nothing, nothing) === nothing
    @test NL._postfit_descent_problem(fv, gv, [0.0, 0.0], nothing, nothing; along_gradient = true) isa String
    @test NL._postfit_converged(false, "Laplace", dm, lbfgs; niter = 5, f = fv, g = gv, z = [0.0, 0.0], stalled = true) === false

    # An RE scale started near 0, a pooled stationary point, leaves it through the restart check.
    r_ok = fit_model(dm, NL.Laplace(); theta_0_untransformed = ComponentArray(a = 0.2, σ = 0.3, ω = 0.1))
    @test NL.get_converged(r_ok)
    r_small = fit_model(dm, NL.Laplace(); theta_0_untransformed = ComponentArray(a = 0.2, σ = 0.3, ω = 1.0e-6))
    @test NL.get_converged(r_small)
    @test NL.get_objective(r_small) ≈ NL.get_objective(r_ok) atol = 1.0e-3
    # A scale that moved, or a large structural parameter, is not flagged.
    @test isempty(
        NL._postfit_param_problems(
            dm, ComponentArray(a = 0.2, σ = log(1000.0), ω = log(0.3)),
            ComponentArray(a = 0.2, σ = log(1000.0), ω = log(0.35))
        )
    )
    # A restart at the estimate moves nothing; a large residual SD does not flag ω.
    θ_opt = ComponentArray(a = 0.2, σ = log(1.0e4), ω = log(0.3))
    @test isempty(NL._postfit_param_problems(dm, θ_opt, θ_opt))
    @test !isempty(
        NL._postfit_param_problems(
            dm, ComponentArray(a = 0.2, σ = 0.0, ω = log(1.0e-6)),
            ComponentArray(a = 1.5, σ = log(1.0e4), ω = log(1.0e-6))
        )
    )

    # Data far from the start scale: the fit once stopped on a flat ridge (F08). It has to reach the
    # exact maximum, or say that it did not.
    df_big = copy(df)
    df_big.y .*= 1.0e6
    dm_big = DataModel(model, df_big; primary_id = :ID, time_col = :t)
    r_big = fit_model(dm_big, NL.Laplace())
    Y = reshape(df_big.y, m, n)
    μ, ȳ = mean(Y), vec(mean(Y; dims = 1))
    s2 = sum(abs2, Y .- ȳ') / (n * (m - 1))
    V = Symmetric(s2 * I(m) + fill(mean(abs2, ȳ .- μ) - s2 / m, m, m))
    exact = -sum(logpdf(MvNormal(fill(μ, m), V), y) for y in eachcol(Y))
    @test NL.get_converged(r_big) == isapprox(NL.get_objective(r_big), exact; atol = 1.0e-3)
    @test NL.get_objective(r_big) ≈ exact atol = 1.0e-3

    # A Float32 start is promoted, so the bounded (Fminbox) path does not mix eltypes.
    θ32 = ComponentArray(a = 0.5f0, σ = 0.3f0, ω = 0.4f0)
    @test eltype(NL._coerce_theta_0(dm, θ32)) === Float64
    r32 = fit_model(dm, NL.Laplace(; lb = ComponentArray(a = -5.0, σ = -7.0, ω = -7.0), optim_kwargs = (; maxiters = 5)); theta_0_untransformed = θ32)
    @test eltype(NL.get_params(r32; scale = :untransformed)) === Float64

    # Discrete random effects are rejected before fitting by every non-MCMC method.
    pois_model = @Model begin
        @fixedEffects begin
            λ = RealNumber(2.0, scale = :log)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Poisson(λ); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    dm_pois = DataModel(pois_model, df; primary_id = :ID, time_col = :t)
    for M in (NL.Laplace(), NL.FOCEI(), NL.SAEM())
        @test_throws "does not support discrete random-effect" fit_model(dm_pois, M)
    end
    # the RE type symbol of a `RandomEffect(CategoricalLogits(...))` is in the rejected list (#717)
    @test all(in(NL._DISCRETE_RE_TYPES), NL._dist_type_symbol.([:(CategoricalLogits(z)), :(NoLimits.CategoricalLogitsSequence(Z))]))

    # Unsupported fit_model keywords are named up front, not a raw MethodError (#465).
    @test_throws r"unsupported keyword .optim_kwargs. for Laplace.*constructor" fit_model(
        dm, NL.Laplace(); optim_kwargs = (; maxiters = 5)
    )
    @test_throws r"unsupported keyword .bogus. for GHQuadrature" fit_model(
        dm, NL.GHQuadrature(level = 2); bogus = 1
    )
    # Multistart checks before any start runs
    @test_throws r"unsupported keyword .bogus. for Laplace" fit_model(
        NL.Multistart(n_draws_requested = 2, n_draws_used = 2), dm, NL.Laplace(); bogus = 1
    )
    @test_throws r"unsupported keyword .constant. for MLE" fit_model(
        dm, NL.MLE(); constant = (a = 1.0,)
    )
    @test_throws r"MLE does not support .constants_re." fit_model(
        dm, NL.MLE(); constants_re = (η = Dict(1 => 0.5),)
    )
    # Unsupported ensembles are rejected instead of running serially (#497).
    @test_throws r"EnsembleSplitThreads.*not supported" fit_model(
        dm, NL.Laplace(); serialization = SciMLBase.EnsembleSplitThreads()
    )
    @test_throws r"fold_serialization" NL.fit_cv(
        NL.cross_validate(dm, 2), NL.Laplace();
        fold_serialization = SciMLBase.EnsembleSplitThreads()
    )
end

# Likelihood weights of 1 that count how often the mean weight reads them.
struct _CountedWeights <: AbstractVector{Float64}
    n::Int
    reads::Threads.Atomic{Int}
end
Base.size(w::_CountedWeights) = (w.n,)
Base.getindex(w::_CountedWeights, ::Int) = (Threads.atomic_add!(w.reads, 1); 1.0)
struct _CountedLikWeights
    v::_CountedWeights
end
NoLimits._lik_weight(::_CountedLikWeights, ::Integer, ll) = ll
NoLimits._lik_values(w::_CountedLikWeights) = w.v
NoLimits._lik_col(::_CountedLikWeights) = nothing

@testset "a fit reads the weights of all individuals a few times, not once per individual" begin
    n = 100
    df = DataFrame(ID = repeat(1:n, inner = 2), t = repeat(1.0:2.0, n), y = sin.(1:(2n)))
    dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
    # without weights no vector over the individuals is built
    bytes(d) = @allocated NoLimits._mean_weight(d)
    bytes(dm)
    @test bytes(dm) < 8n
    w = _CountedWeights(n, Threads.Atomic{Int}(0))
    dmw = DataModel(
        getfield(dm, :payload), dm.df, dm.individuals, dm.id_index, dm.weights, _CountedLikWeights(w),
        dm.closed_form_plan, dm.state_layout, dm.ode_stiff
    )
    fit_model(dmw, NoLimits.Laplace(; optim_kwargs = (; maxiters = 2)))
    @test n <= w.reads[] < 20n
end

@testset "NaN outer gradient from a truncated RE is not reported as converged" begin
    rng = MersenneTwister(27)
    N, nobs = 25, 5
    ids = repeat(1:N, inner = nobs)
    fr = rand(rng, Gamma(4.0, 0.25), N)
    df = DataFrame(
        ID = ids, t = repeat(collect(1.0:nobs), N),
        y = [rand(rng, Poisson(1.5 * fr[ids[i]])) for i in eachindex(ids)]
    )
    model = @Model begin
        @fixedEffects begin
            mu = RealNumber(1.0; scale = :log)
            κ = RealNumber(4.0; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            z = RandomEffect(truncated(Normal(1.0, 1 / sqrt(κ)), 0.0, Inf); column = :ID)
        end
        @formulas begin
            y ~ Poisson(mu * z)
        end
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    # Distributions' normalizer of the Inf-truncation has NaN Dual partials; _logpdf_ad
    # uses the finite bound only, so the GHQ gradient is finite and matches differences.
    θ0 = NoLimits.get_params(dm; scale = :untransformed)
    gq(x) = NoLimits.ghq_marginal(dm, ComponentArray(x, getaxes(θ0)); level = 3)
    g = ForwardDiff.gradient(gq, collect(θ0))
    h = 1.0e-6
    gfd = [(gq(collect(θ0) .+ h .* (1:2 .== k)) - gq(collect(θ0) .- h .* (1:2 .== k))) / (2h) for k in 1:2]
    @test all(isfinite, g)
    @test g ≈ gfd rtol = 1.0e-5
    r = fit_model(dm, NoLimits.GHQuadrature(level = 3))
    @test NoLimits.get_iterations(r) > 0
    @test NoLimits.get_params(r; scale = :untransformed).κ != 4.0
    # A failed fit that never left its start is not returned silently.
    opt = NoLimits.GHQuadrature().optimizer
    @test (@test_logs (:warn, r"zero iterations") NoLimits._postfit_converged(false, "GHQuadrature", dm, opt; niter = 0, g = z -> [NaN], z = [0.0])) === false
    @test (@test_logs (:warn, r"zero iterations") match_mode = :any NoLimits._postfit_converged(true, "Laplace", dm, opt; niter = 0, g = z -> [NaN], z = [0.0])) === false
    # the non-finite-fit warning names bounded-support random effects (#478)
    θu = NoLimits.get_params(r; scale = :untransformed)
    @test NoLimits._bounded_support_res(dm, θu) == [:z]
    @test (@test_logs (:warn, r"Random effect\(s\) z have bounded support") NoLimits._warn_nonfinite_fit(dm, θu, "Laplace")) === nothing
end

@testset "NaN outer gradient at a finite objective: nan_recovery (#639)" begin
    # For a < 1 the last term is 0 with a NaN derivative (sqrt at a zero with zero partials),
    # as 0 * Inf in a higher-order derivative gives in real models.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            ω = RealNumber(0.5; scale = :log)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + η + 1.0e-300 * sqrt(max(a - 1.0, 0.0)), σ)
        end
    end
    rng = MersenneTwister(5)
    n = 12
    df = DataFrame(ID = repeat(1:n, inner = 4), t = repeat(1.0:4.0, n))
    df.y = 2.0 .+ 0.4 .* randn(rng, n)[df.ID] .+ 0.3 .* randn(rng, nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ0 = NoLimits.get_params(dm; scale = :untransformed)
    @test any(isnan, NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ0)[2])
    r = fit_model(dm, NoLimits.Laplace(; nan_recovery = :fd))
    @test NoLimits.get_iterations(r) > 0
    @test NoLimits.get_converged(r)
    @test NoLimits.get_params(r; scale = :untransformed).a ≈ 2.0 atol = 0.4
    # :backtrack (the default) reports a zero gradient there: the fit ends at its start
    @test NoLimits.Laplace().nan_recovery === :backtrack
    r_bt = @test_logs (:warn, r"zero iterations") match_mode = :any fit_model(dm, NoLimits.Laplace())
    @test NoLimits.get_converged(r_bt) === false
    @test NoLimits.get_params(r_bt; scale = :untransformed).a == 0.5
end

@testset "state^parameter at a zero state: finite Laplace gradient (#639)" begin
    @test NoLimits._prob_ctor_rewrite(:(x^g), identity) == :(_pow(x, g))
    @test NoLimits._prob_ctor_rewrite(:(x^2), identity) == :(x^2)
    # Nested Duals, base zero in every entry: 0 * Inf in ForwardDiff's rule for two Duals.
    d(v, p) = ForwardDiff.Dual{:a}(ForwardDiff.Dual{:b}(v, p), ForwardDiff.Dual{:b}(0.0, 0.0))
    ent(z::Real) = [z]
    ent(z::ForwardDiff.Dual) = vcat(ent(ForwardDiff.value(z)), (ent(p) for p in ForwardDiff.partials(z))...)
    x, y = d(0.0, 0.0), d(1.5, 1.0)
    @test all(iszero, ent(NoLimits._pow(x, y))) && NoLimits._pow(x, y) isa typeof(x^y)
    @test ent(NoLimits._pow(d(1.3, 1.0), y)) == ent(d(1.3, 1.0)^y)
    @test NoLimits._pow(2.0, 3) == 8.0
    # C(0) = 0 does not depend on the parameters; the exponent exp(0.5) is below 3.
    model = @Model begin
        @fixedEffects begin
            tk = RealNumber(-1.0)
            tg = RealNumber(0.5)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.2; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, ω); column = :ID)
        end
        @preDifferentialEquation begin
            k = exp(tk + η)
            g = exp(tg)
        end
        @DifferentialEquation begin
            D(C) ~ k - k * C
        end
        @initialDE begin
            C = 0.0
        end
        @formulas begin
            y ~ Normal(C(t)^g, σ)
        end
    end
    rng = MersenneTwister(3)
    n, ts = 8, [0.0, 0.5, 1.0, 2.0, 4.0]
    df = DataFrame(ID = repeat(1:n, inner = length(ts)), t = repeat(ts, n))
    k = exp.(-1.0 .+ 0.3 .* randn(rng, n))
    df.y = (1 .- exp.(-k[df.ID] .* df.t)) .^ exp(0.5) .+ 0.1 .* randn(rng, nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_params(dm; scale = :untransformed)
    og(θ) = NoLimits.objective_and_gradient(NoLimits.Laplace(), dm, θ; rng = MersenneTwister(1))
    g = og(θ)[2]
    @test all(isfinite, g)
    fd = map(eachindex(θ)) do i
        θp, θm = copy(θ), copy(θ)
        θp[i] += 1.0e-5
        θm[i] -= 1.0e-5
        (og(θp)[1] - og(θm)[1]) / 2.0e-5
    end
    @test collect(g) ≈ fd rtol = 1.0e-5
end

# NewtonInner stops on x_abstol with gradients near 1e-7; that must not warn (#471).
@testset "EBE gradient warning threshold" begin
    @test !NoLimits._ebe_grad_exceeds([2.6e-7, 0.0], 1.0e-8)
    @test NoLimits._ebe_grad_exceeds([0.0, 1.0e-5], 1.0e-8)
    # gradients are judged in posterior standard deviations where the precision exceeds 1 (#682)
    H = [-1.0e17 0.0; 0.0 -0.25]
    @test !NoLimits._ebe_grad_exceeds(abs.(NoLimits._ebe_grad_scaled([10.0, 0.0], H)), 1.0e-8)
    @test NoLimits._ebe_grad_exceeds(abs.(NoLimits._ebe_grad_scaled([0.0, 1.0e-5], H)), 1.0e-8)
    @test NoLimits._ebe_grad_scaled([10.0, 0.0], nothing) == [10.0, 0.0]
end
