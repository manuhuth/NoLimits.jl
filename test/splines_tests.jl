using Test
using NoLimits
using DataFrames
using Distributions
using DataInterpolations
using DifferentiationInterface
using ForwardDiff

@testset "Splines" begin
    knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
    degree = 2
    coeffs = [1.0, 2.0, 3.0, 4.0]

    b = bspline_basis(0.25, knots, degree)
    @test length(b) == length(coeffs)
    @test isapprox(sum(b), 1.0; rtol = 1.0e-8, atol = 1.0e-10)

    y = bspline_eval(0.25, coeffs, knots, degree)
    @test y isa Number

    y_vec = bspline_eval([0.25], coeffs, knots, degree)
    @test y_vec == y

    # DomainError: an out-of-range trial point is infeasible, not a fit abort.
    @test_throws DomainError bspline_eval(-0.1, coeffs, knots, degree)
    @test_throws DomainError bspline_eval(1.1, coeffs, knots, degree)
    # The range check compares the primal, so a Dual at a boundary knot is valid.
    # End slopes of the clamped spline: degree * Δcoeff / Δknot = 4 at both ends.
    @test ForwardDiff.derivative(z -> bspline_eval(z, coeffs, knots, degree), knots[end]) ≈ 4.0
    @test ForwardDiff.derivative(z -> bspline_eval(-z, coeffs, knots, degree), knots[1]) ≈ -4.0

    # Right boundary knot: the basis used to collapse to all-zero there (#304).
    @test isapprox(sum(bspline_basis(knots[end], knots, degree)), 1.0; atol = 1.0e-10)
    @test isapprox(bspline_eval(knots[end], coeffs, knots, degree), coeffs[end]; atol = 1.0e-10)

    function cox_de_boor(x, knots, i, degree)
        local left, right, a, b, t1, t2   # do not share names with the enclosing testset
        left, right = knots[i], knots[i + degree + 1]
        if degree == 0
            return left <= x < right || (left < x == right == knots[end]) ? one(x) : zero(x)
        end
        a = knots[i + degree] - left
        b = right - knots[i + 1]
        t1 = iszero(a) ? zero(x) : (x - left) / a * cox_de_boor(x, knots, i, degree - 1)
        t2 = iszero(b) ? zero(x) : (right - x) / b * cox_de_boor(x, knots, i + 1, degree - 1)
        return t1 + t2
    end

    for tail in ([1.2], [1.2, 1.2]), d in 1:3
        k = vcat([-0.3, -0.15, -0.08, -0.03, 1.05, 1.06, 1.15], tail)
        c = [(-1.0)^i * i for i in 1:(length(k) - d - 1)]
        for x in vcat(k, range(first(k), last(k); length = 61))
            ref = [cox_de_boor(x, k, i, d) for i in eachindex(c)]
            @test bspline_basis(x, k, d) ≈ ref
            @test bspline_eval(x, c, k, d) ≈ sum(ref .* c)
        end
        x = (1.15 + last(k)) / 2
        expected = ForwardDiff.derivative(z -> sum(c[i] * cox_de_boor(z, k, i, d) for i in eachindex(c)), x)
        @test ForwardDiff.derivative(z -> bspline_eval(z, c, k, d), x) ≈ expected
    end

    knots_bad = [0.0, 0.5, 0.4, 1.0]
    @test_throws ErrorException bspline_basis(0.5, knots_bad, 1)
end

@testset "DynamicCovariate interpolation validation" begin
    @test_throws ErrorException DynamicCovariate(:w; interpolation = BSplineInterpolation)
    @test_throws ErrorException DynamicCovariate(:w; interpolation = BSplineApprox)
    @test_throws ErrorException DynamicCovariate(:w; interpolation = CubicHermiteSpline)
    @test_throws ErrorException DynamicCovariate(:w; interpolation = QuinticHermiteSpline)
end

@testset "DynamicCovariate interpolation min obs" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df1 = DataFrame(ID = [1], t = [0.0], w = [1.0], y = [1.0])
    @test_throws ErrorException DataModel(model, df1; primary_id = :ID, time_col = :t)

    model2 = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = QuadraticSpline)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df2 = DataFrame(ID = [1, 1], t = [0.0, 1.0], w = [1.0, 1.2], y = [1.0, 1.1])
    @test_throws ErrorException DataModel(model2, df2; primary_id = :ID, time_col = :t)
end

@testset "DynamicCovariate interpolation min obs (per type)" begin
    function _model_with_interp(itp)
        return @Model begin
            @fixedEffects begin
                a = RealNumber(0.2)
                σ = RealNumber(0.3)
            end

            @covariates begin
                t = Covariate()
                w = DynamicCovariate(; interpolation = itp)
            end

            @randomEffects begin
                η = RandomEffect(Normal(0.0, 1.0); column = :ID)
            end

            @formulas begin
                y ~ Normal(a + η, σ)
            end
        end
    end

    df_one = DataFrame(ID = [1], t = [0.0], w = [1.0], y = [1.0])
    df_two = DataFrame(ID = [1, 1], t = [0.0, 1.0], w = [1.0, 1.2], y = [1.0, 1.1])

    for itp in (
            SmoothedConstantInterpolation, LinearInterpolation,
            LagrangeInterpolation, AkimaInterpolation,
        )
        model_itp = _model_with_interp(itp)
        @test_throws ErrorException DataModel(
            model_itp, df_one; primary_id = :ID, time_col = :t
        )
    end

    for itp in (QuadraticInterpolation, QuadraticSpline, CubicSpline)
        model_itp = _model_with_interp(itp)
        @test_throws ErrorException DataModel(
            model_itp, df_two; primary_id = :ID, time_col = :t
        )
    end
end

@testset "DynamicCovariate interpolation requires sorted time" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df_bad = DataFrame(ID = [1, 1], t = [1.0, 0.0], w = [1.0, 1.2], y = [1.0, 1.1])
    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)
end

@testset "DynamicCovariate LagrangeInterpolation DataModel" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = LagrangeInterpolation)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df_ok = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        w = [1.0, 1.2],
        y = [1.0, 1.1]
    )

    dm = DataModel(model, df_ok; primary_id = :ID, time_col = :t)
    @test length(get_individuals(dm)) == 1
end

@testset "DynamicCovariate LagrangeInterpolation DataModel (insufficient obs)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3)
        end

        @covariates begin
            t = Covariate()
            w = DynamicCovariate(; interpolation = LagrangeInterpolation)
        end

        @formulas begin
            y ~ Normal(a, σ)
        end
    end

    df_bad = DataFrame(
        ID = [1],
        t = [0.0],
        w = [1.0],
        y = [1.0]
    )

    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)
end

@testset "Spline AD" begin
    # AD through spline coefficients (params).
    knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
    coeffs = [0.1, 0.2, 0.3, 0.4]
    x = 0.25

    f(v) = bspline_eval(x, v, knots, 2)

    val_fwd, grad_fwd = value_and_gradient(f, AutoForwardDiff(), coeffs)
    @test length(grad_fwd) == length(coeffs)
end
