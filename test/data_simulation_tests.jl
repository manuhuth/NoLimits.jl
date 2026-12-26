using Test
using NoLimits
using DataFrames
using DataInterpolations
using Distributions
using ComponentArrays
using Random
using Lux
using SciMLBase
using OrdinaryDiffEq

struct NoRandDist <: ContinuousUnivariateDistribution end

@testset "simulate_data basic" begin
    @test_throws "NoRandDist cannot be simulated" NoLimits._rand_outcome(MersenneTwister(1), NoRandDist())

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
            η = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @formulas begin
            μ = softplus(a + x.Age + η)
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 40.0, 40.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(1))

    @test nrow(sim) == nrow(df)
    @test :η in propertynames(sim)
    @test length(unique(sim.η[sim.SITE .== :A])) == 1
    @test length(unique(sim.η[sim.SITE .== :B])) == 1
    @test any(sim.y .!= df.y)
    # `rng` must be an AbstractRNG; a seed is refused at the keyword.
    @test_throws TypeError simulate_data(dm; rng = 1)
    @test_throws TypeError simulate_data(dm; rng = nothing)
end

# Shared scalar-RE model for the events/simulate_data_model/threading testsets.
sim_exp_re_model = @Model begin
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
        y ~ Normal(exp(a + η), σ)
    end
end

@testset "simulate_data widens integer and all-missing outcome columns" begin
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [1, 2, missing, 3])
    dm = DataModel(sim_exp_re_model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(1), replace_missings = true)
    @test eltype(sim.y) == Union{Missing, Float64}
    @test all(isfinite, sim.y)
    # integer-valued draws (counts, categories) keep an integer column
    cnt = DataFrame(n = [1, missing], m = Vector{Missing}(missing, 2))
    types = NoLimits._widen_sim_cols!(cnt, [:n, :m])
    copyto!(cnt.n, [3.0, 4.0])
    copyto!(cnt.m, [0.5, 1.5])
    NoLimits._narrow_sim_cols!(cnt, types)
    @test eltype(cnt.n) == Union{Missing, Int}
    @test eltype(cnt.m) == Union{Missing, Float64}
    df.y = Vector{Missing}(missing, 4)
    dm = DataModel(sim_exp_re_model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(1), replace_missings = true)
    @test all(isfinite, sim.y)
end

@testset "simulate_data does not simulate events" begin
    model = sim_exp_re_model

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 0.5, 1.0],
        EVID = [1, 0, 0],
        AMT = [100.0, 0.0, 0.0],
        RATE = [0.0, 0.0, 0.0],
        CMT = [1, 1, 1],
        y = [0.2, 1.1, 1.2]
    )

    dm = DataModel(
        model, df;
        primary_id = :ID,
        time_col = :t,
        evid_col = :EVID,
        amt_col = :AMT,
        rate_col = :RATE,
        cmt_col = :CMT
    )
    sim = simulate_data(dm; rng = MersenneTwister(3))

    @test nrow(sim) == nrow(df)
    @test :η in propertynames(sim)
    @test length(unique(sim.η[sim.ID .== 1])) == 1
    @test any(sim.y .!= df.y)
    @test all(sim.EVID .== df.EVID)
    @test all(sim.AMT .== df.AMT)
    @test all(sim.RATE .== df.RATE)
    @test all(sim.CMT .== df.CMT)
end

@testset "simulate_data_model builds DataModel" begin
    model = sim_exp_re_model

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    dm_sim = simulate_data_model(dm; rng = MersenneTwister(4))

    @test dm_sim isa DataModel
    @test length(get_individuals(dm_sim)) == length(get_individuals(dm))
    @test_throws TypeError simulate_data_model(dm; rng = 1)
end

@testset "simulate_data random_effects and noise keywords" begin
    df = DataFrame(ID = repeat(1:3; inner = 2), t = repeat([0.0, 1.0], 3), y = zeros(6))
    dm = DataModel(sim_exp_re_model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(5))

    # Supplied RE keep the rng stream: same seed reproduces the observations.
    @test isequal(simulate_data(dm; rng = MersenneTwister(5), random_effects = sim), sim)
    η_lv = Dict(id => sim.η[findfirst(==(id), sim.ID)] for id in 1:3)
    @test isequal(simulate_data(dm; rng = MersenneTwister(5), random_effects = (; η = η_lv)), sim)

    # Noise-free: mean of Normal(exp(a + η), σ) at the supplied η.
    sim_mean = simulate_data(dm; random_effects = sim, noise = false)
    @test sim_mean.η == sim.η
    @test sim_mean.y == exp.(0.3 .+ sim.η)
    @test get_df(simulate_data_model(dm; random_effects = sim, noise = false)).y == sim_mean.y

    @test_throws ErrorException simulate_data(dm; random_effects = select(sim, Not(:η)))
    @test_throws ErrorException simulate_data(dm; random_effects = sim[sim.ID .!= 2, :])
    @test_throws ErrorException simulate_data(dm; random_effects = (; η = Dict(1 => [0.1, 0.2], 2 => 0.0, 3 => 0.0)))
    @test_throws ErrorException simulate_data(dm; random_effects = (; η = Dict(1 => 0.1, 2 => 0.0)))
    @test_throws "Unknown random effect ζ in random_effects" simulate_data(dm; random_effects = (; ζ = Dict(1 => 0.1)))
    @test_throws "random_effects for η includes level 4" simulate_data(dm; random_effects = (; η = Dict(1 => 0.1, 2 => 0.0, 3 => 0.0, 4 => 0.0)))
    @test_throws "random_effects for η level 1 must be finite" simulate_data(dm; random_effects = (; η = Dict(1 => Inf, 2 => 0.0, 3 => 0.0)))
    # A DataFrame per random effect, as returned by get_random_effects (#576).
    sim_lv = simulate_data(dm; random_effects = (; η = η_lv), noise = false)
    @test simulate_data(dm; random_effects = (; η = DataFrame(ID = 1:3, η_1 = [η_lv[i] for i in 1:3])), noise = false).y == sim_lv.y
    @test simulate_data(dm; random_effects = (; η = DataFrame(ID = 1:3, value = [η_lv[i] for i in 1:3])), noise = false).y == sim_lv.y
    @test_throws "more than one row per level" simulate_data(dm; random_effects = (; η = DataFrame(ID = [1, 1, 2, 3], η_1 = zeros(4))))
    @test_throws "without the column(s) η_1" simulate_data(dm; random_effects = (; η = DataFrame(ID = 1:3, x = zeros(3))))
    @test eltype(sim.η) == Float64
    @test eltype(simulate_data(dm; random_effects = (; η = η_lv)).η) == Float64
    # Censored means only where Distributions.jl has a method; no quadrature.
    @test NoLimits._sim_mean(censored(Normal(0.3, 0.8), -0.2, 1.5), :y) ≈ 0.406091 atol = 1.0e-6
    @test_throws "for which no `mean` method is available" NoLimits._sim_mean(censored(LogNormal(0.3, 0.5), 0.5, 3.0), :y)
    bad = copy(sim)
    bad.η[1] = 9.0
    @test_throws ErrorException simulate_data(dm; random_effects = bad)
end

@testset "simulate_data complex model (NN/SoftTree/NPF, multi-RE, helpers)" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))

    model = @Model begin
        @helpers begin
            softplus(u) = log1p(exp(u))
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.4)
            ζ = NNParameters(chain; function_name = :NN1, calculate_se = false)
            Γ = SoftTreeParameters(2, 2; function_name = :ST1, calculate_se = false)
            ψ = NPFParameter(1, 3, seed = 1, calculate_se = false)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = [:SITE, :ID])
            z = Covariate()
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
            η_flow = RandomEffect(NormalizingPlanarFlow(ψ); column = :SITE)
            η_nn = RandomEffect(LogNormal(NN1([x.Age, x.BMI], ζ)[1], 0.2); column = :ID)
            η_st = RandomEffect(Gumbel(ST1([x.Age, x.BMI], Γ)[1], 0.3); column = :SITE)
        end

        @formulas begin
            μ = η_flow[1] + η_st + +sat(η_nn) + η_flow[1] + η_st +
                softplus(a + z + η_id + η_site) + x.Age
            y ~ Normal(μ, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3],
        SITE = [:A, :A, :A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 30.0, 30.0, 35.0, 35.0],
        BMI = [20.0, 20.0, 20.0, 20.0, 22.0, 22.0],
        z = [1.0, 1.2, 0.9, 1.0, 1.1, 1.0],
        y = [1.0, 1.1, 0.9, 1.0, 1.2, 1.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(10))

    @test :η_id in propertynames(sim)
    @test :η_site in propertynames(sim)
    @test :η_flow_1 in propertynames(sim)
    @test :η_nn in propertynames(sim)
    @test :η_st in propertynames(sim)

    @test length(unique(sim.η_id[sim.ID .== 1])) == 1
    @test length(unique(sim.η_site[sim.SITE .== :A])) == 1
    @test any(sim.y .!= df.y)

    # Supplied values are checked against the support of their distribution (#576);
    # the flow RE has no `insupport` method and is not checked.
    @test isequal(simulate_data(dm; rng = MersenneTwister(10), random_effects = sim), sim)
    bad = copy(sim)
    bad.η_nn[bad.ID .== 2] .= -0.5
    @test_throws ArgumentError simulate_data(dm; random_effects = bad)
    @test_throws "η_nn at level 2 is -0.5, outside the support" simulate_data(dm; random_effects = bad)
end

@testset "simulate_data ODE (small, multi-RE)" begin
    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.4)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age]; constant_on = [:ID, :SITE])
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @preDifferentialEquation begin
            pre = sat(a + x.Age + η_id)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1^2 + pre + η_site
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(log1p(x1(t)^2), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(11))

    @test :η_id in propertynames(sim)
    @test :η_site in propertynames(sim)
    @test length(unique(sim.η_id[sim.ID .== 1])) == 1
    @test length(unique(sim.η_site[sim.SITE .== :A])) == 1
    @test any(sim.y .!= df.y)

    @test isequal(simulate_data(dm; rng = MersenneTwister(11), random_effects = sim), sim)
    sim_mean = simulate_data(dm; random_effects = sim, noise = false)
    re = (;
        η_id = Dict(1 => sim.η_id[1], 2 => sim.η_id[3]),
        η_site = Dict(:A => sim.η_site[1], :B => sim.η_site[3]),
    )
    fitted = get_residuals(dm; constants_re = re, residuals = [:raw]).fitted
    @test sim_mean.y ≈ fitted rtol = 1.0e-6
end

@testset "simulate_data ODE (NN/SoftTree/Spline, multi-RE)" begin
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
    sim = simulate_data(dm; rng = MersenneTwister(12))

    @test :η_id in propertynames(sim)
    @test :η_site in propertynames(sim)
    @test length(unique(sim.η_id[sim.ID .== 1])) == 1
    @test length(unique(sim.η_site[sim.SITE .== :A])) == 1
    @test any(sim.y .!= df.y)
end

@testset "simulate_data non-ODE with multiple observables" begin
    chain = Chain(Dense(2, 3, tanh), Dense(3, 1))

    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            σ1 = RealNumber(0.3)
            σ2 = RealNumber(0.4)
            ζ = NNParameters(chain; function_name = :NN2, calculate_se = false)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :BMI]; constant_on = [:ID, :SITE])
            z = Covariate()
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @formulas begin
            μ = sat(NN2([x.Age, x.BMI], ζ)[1] + z + η_id + η_site)
            y1 ~ Normal(μ, σ1)
            y2 ~ Normal(log1p(μ^2), σ2)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        BMI = [20.0, 20.0, 22.0, 22.0],
        z = [1.0, 1.2, 0.9, 1.0],
        y1 = [1.0, 1.1, 0.9, 1.0],
        y2 = [0.5, 0.6, 0.4, 0.55]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(13))

    @test :η_id in propertynames(sim)
    @test :η_site in propertynames(sim)
    @test any(sim.y1 .!= df.y1)
    @test any(sim.y2 .!= df.y2)
end

@testset "simulate_data ODE with multiple observables" begin
    model = @Model begin
        @helpers begin
            sat(u) = u / (1 + abs(u))
        end

        @fixedEffects begin
            a = RealNumber(0.2)
            σ1 = RealNumber(0.3)
            σ2 = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age]; constant_on = [:ID, :SITE])
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @preDifferentialEquation begin
            pre = sat(a + x.Age + η_id)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1^2 + pre + η_site
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y1 ~ Normal(log1p(x1(t)^2), σ1)
            y2 ~ Normal(exp(-x1(t)) + 0.5, σ2)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 30.0, 35.0, 35.0],
        y1 = [1.0, 1.1, 0.9, 1.0],
        y2 = [0.6, 0.7, 0.5, 0.65]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(14))

    @test :η_id in propertynames(sim)
    @test :η_site in propertynames(sim)
    @test any(sim.y1 .!= df.y1)
    @test any(sim.y2 .!= df.y2)
end

@testset "simulate_data threading" begin
    # Only checks that threaded simulation runs; RE grouping column is not asserted.
    model = sim_exp_re_model

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(20), serialization = EnsembleThreads())

    @test :η in propertynames(sim)
    @test any(sim.y .!= df.y)
    # seeded output does not depend on the serialization (#497)
    sim_s = simulate_data(dm; rng = MersenneTwister(20), serialization = EnsembleSerial())
    @test sim_s.y == sim.y
    # errors in the threaded loop surface unwrapped, as in the serial path (#497)
    bad = (a = 0.3, σ = -1.0)
    @test_throws DomainError simulate_data(dm; theta_untransformed = bad, serialization = EnsembleThreads())
    @test_throws DomainError simulate_data(dm; theta_untransformed = bad)
    # DataModel validates its serialization like every other entry point (#497)
    @test_throws ArgumentError DataModel(
        model, df; primary_id = :ID, time_col = :t, serialization = SciMLBase.EnsembleDistributed()
    )
end

@testset "simulate_data dense solve inside an infusion window (#479)" begin
    # dense output (saveat_mode = :dense) with lazy Vern9 matches Tsit5 inside the infusion
    df = DataFrame(
        ID = 1, t = [0.0, 0.5, 0.7, 1.0, 1.3, 2.0], EVID = [0, 1, 0, 0, 0, 0],
        AMT = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0], RATE = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        CMT = 1, y = [1.0, missing, 1.0, 1.0, 1.0, 1.0]
    )
    ys = map((Tsit5(), Vern9())) do alg
        m = set_solver_config(
            fx_ode_model(); alg = alg, saveat_mode = :dense, closed_form = :off,
            kwargs = (; reltol = 1.0e-12, abstol = 1.0e-12)
        )
        dm = DataModel(
            m, df; primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT,
            rate_col = :RATE, cmt_col = :CMT
        )
        collect(skipmissing(simulate_data(dm; rng = MersenneTwister(5)).y))
    end
    @test isapprox(ys[1], ys[2]; atol = 1.0e-6)
end

@testset "simulate_data uses row-specific random effects for varying non-ODE groups" begin
    # simulate_data overwrites y, so the fixture df's y values are irrelevant.
    dm = fx_varyre_dm()
    sim = simulate_data(dm; rng = MersenneTwister(21))

    @test sim.η_year[1] == sim.η_year[4]
    @test sim.η_year[2] == sim.η_year[3]
    @test isapprox(sim.y[1], sim.η_year[1]; atol = 1.0e-3)
    @test isapprox(sim.y[2], sim.η_year[2]; atol = 1.0e-3)
    @test isapprox(sim.y[3], sim.η_year[3]; atol = 1.0e-3)
    @test isapprox(sim.y[4], sim.η_year[4]; atol = 1.0e-3)
    @test isapprox(sim.y[5], sim.η_year[5]; atol = 1.0e-3)
end

@testset "simulate_data propagates discrete HMM hidden states forward" begin
    model = @Model begin
        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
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

    n_id = 200
    n_t = 6
    df = DataFrame(
        ID = repeat(1:n_id; inner = n_t),
        t = repeat(collect(0.0:(n_t - 1)); outer = n_id),
        y = ones(Int, n_id * n_t)
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(123))
    paths = [Vector{Int}(sim.y[sim.ID .== id]) for id in 1:n_id]

    @test all(path -> all(diff(path) .>= 0), paths)
    @test any(path -> any(==(3), path), paths)

    # noise = false is E[y] over the hidden-state path; compare with the path average.
    sim_mean = simulate_data(dm; noise = false)
    ey = sim_mean.y[sim_mean.ID .== 1]
    @test all(id -> sim_mean.y[sim_mean.ID .== id] == ey, 2:n_id)
    @test ey ≈ [mean(path[k] for path in paths) for k in 1:n_t] atol = 0.25
end

@testset "simulate_data propagates continuous-time HMM hidden states forward" begin
    model = @Model begin
        @fixedEffects begin
            dummy = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            Q = [
                -1.2 1.2 0.0;
                0.0 -1.0 1.0;
                0.0 0.0 0.0
            ]
            y ~ ContinuousTimeDiscreteStatesHMM(
                Q,
                (
                    Categorical([1.0, 0.0, 0.0]),
                    Categorical([0.0, 1.0, 0.0]),
                    Categorical([0.0, 0.0, 1.0]),
                ),
                Categorical([1.0, 0.0, 0.0]),
                dt
            )
        end
    end

    n_id = 200
    n_t = 6
    df = DataFrame(
        ID = repeat(1:n_id; inner = n_t),
        t = repeat(collect(0.0:(n_t - 1)); outer = n_id),
        dt = ones(n_id * n_t),
        y = ones(Int, n_id * n_t)
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    sim = simulate_data(dm; rng = MersenneTwister(123))
    paths = [Vector{Int}(sim.y[sim.ID .== id]) for id in 1:n_id]

    @test all(path -> all(diff(path) .>= 0), paths)
    @test any(path -> any(==(3), path), paths)

    # rows after the first are drawn with the declared propagation mode
    Qd = [-1.2 1.2 0.0; 0.0 -1.0 1.0; 0.0 0.0 0.0]
    init = Categorical([1.0, 0.0, 0.0])
    d_ct = ContinuousTimeDiscreteStatesHMM(
        Qd, (Normal(0.0, 1.0), Normal(1.0, 1.0), Normal(2.0, 1.0)), init, 0.5;
        propagation_mode = :expv
    )
    em_mv = ntuple(k -> (Normal(Float64(k), 1.0), Normal(-Float64(k), 1.0)), 3)
    d_mv = MVContinuousTimeDiscreteStatesHMM(Qd, em_mv, init, 0.5; propagation_mode = :expv)
    @test NoLimits._hmm_with_initial_state(d_ct, 2).propagation_mode === :expv
    @test NoLimits._hmm_with_initial_state(d_mv, 2).propagation_mode === :expv
end

@testset "simulate_data uses theta_untransformed for random effect distributions" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.0)
            σ_y = RealNumber(0.01)
            σ_η = RealNumber(1.0, scale = :log)   # θ0: σ_η = 1
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, σ_η); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ_y)
        end
    end

    n_ind = 100
    df = DataFrame(
        ID = repeat(1:n_ind, inner = 2),
        t = repeat([0.0, 1.0], n_ind),
        y = zeros(2 * n_ind)
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    fitted_theta = (a = 0.0, σ_y = 0.01, σ_η = 20.0)

    sim_θ0 = simulate_data(dm; rng = MersenneTwister(42))
    sim_fitted = simulate_data(
        dm; rng = MersenneTwister(42), theta_untransformed = fitted_theta
    )

    # One η per individual (constant within ID)
    η_θ0 = [sim_θ0.η[findfirst(==(id), sim_θ0.ID)] for id in 1:n_ind]
    η_fitted = [sim_fitted.η[findfirst(==(id), sim_fitted.ID)] for id in 1:n_ind]

    # σ_η = 1 (θ0) → std ≈ 1; σ_η = 20 (fitted) → std ≈ 20
    @test std(η_θ0) < 5.0
    @test std(η_fitted) > 5.0
end

@testset "simulate_data does not replace a column while tasks write to it" begin
    # replacing a column inside the threaded loop loses the draws of the other tasks
    df = DataFrame(n = [1, 2], m = [1, missing])
    types = NoLimits._widen_sim_cols!(df, [:n, :m])
    cols = (df.n, df.m)
    NoLimits._set_sim_cell!(df, 1, :n, 7)
    NoLimits._set_sim_cell!(df, 2, :m, 8)
    @test df.n === cols[1] && df.m === cols[2]
    NoLimits._narrow_sim_cols!(df, types)
    @test df.n == [7, 2] && eltype(df.n) == Int
    # an all-missing column takes array draws without being replaced
    df = DataFrame(z = Vector{Missing}(missing, 2))
    types = NoLimits._widen_sim_cols!(df, [:z])
    col = df.z
    foreach(i -> NoLimits._set_sim_cell!(df, i, :z, [1.0, i]), 1:2)
    @test df.z === col
    NoLimits._narrow_sim_cols!(df, types)
    @test eltype(df.z) == Vector{Float64}
    # vector and label draws over number placeholders, float and integer
    df = DataFrame(v = [0.0, 0.0], k = [0, 0])
    types = NoLimits._widen_sim_cols!(df, [:v, :k])
    cols = (df.v, df.k)
    foreach(i -> NoLimits._set_sim_cell!(df, i, :v, [1.0, i]), 1:2)
    foreach(i -> NoLimits._set_sim_cell!(df, i, :k, :a), 1:2)
    @test df.v === cols[1] && df.k === cols[2]
    NoLimits._narrow_sim_cols!(df, types)
    @test eltype(df.v) == Vector{Float64} && df.k == [:a, :a]
end

@testset "simulate_data keeps a data column that has the name of a random effect" begin
    df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], η = ones(4), y = zeros(4))
    dm = DataModel(sim_exp_re_model, df; primary_id = :ID, time_col = :t, weights = :η)
    sim = @test_logs (:warn, r"does not attach") simulate_data(dm; rng = MersenneTwister(1))
    @test sim.η == df.η
    @test all(!=(0.0), sim.y)
    # so this table cannot supply the random effect, but that of get_random_effects can
    @test_throws "already use the column(s) η" simulate_data(dm; random_effects = sim)
    @test_throws "already use the column(s) η" simulate_data(dm; random_effects = (; η = sim[[1, 3], :]))
    table = DataFrame(ID = [1, 2], η_1 = [0.1, 0.2])
    @test simulate_data(dm; random_effects = (; η = table), noise = false).y ≈ exp.(0.3 .+ [0.1, 0.1, 0.2, 0.2])
    # the labels of a random effect named like its grouping column are not its values
    labels = DataFrame(ID = [1, 2], ID_1 = [0.1, 0.2])
    @test NoLimits._re_level_map(dm, :ID, labels, :ID, 0.0) == Dict(1 => 0.1, 2 => 0.2)
end

@testset "simulate_data returns NaN where the ODE solve fails" begin
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.1, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @DifferentialEquation begin
            D(x1) ~ k * exp(η) * x1^2
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), 0.1 * x1(t))
        end
    end
    df = DataFrame(ID = repeat(1:3; inner = 3), t = repeat([0.0, 2.0, 4.0], 3), y = 1.0)
    dm = DataModel(set_solver_config(model; alg = Tsit5()), df; primary_id = :ID, time_col = :t)
    # x = 1 / (1 - k exp(η) t) blows up before t = 4 for the second individual only
    _, sim = Test.collect_test_logs(
        () -> simulate_data(dm; random_effects = (; η = Dict(1 => 0.0, 2 => 2.0, 3 => 0.0)), rng = Xoshiro(1))
    )
    @test all(isnan, sim.y[4:6])
    @test all(isfinite, sim.y[[1:3; 7:9]])
    # also in the draws of a VPC, and `solve_individual` has no accessors to return
    θ, ηs = NoLimits.get_θ0_untransformed(model.fixed.fixed), [ComponentArray(η = v) for v in (0.0, 2.0, 0.0)]
    _, vals = NoLimits._simulate_obs(dm, θ, ηs, :y, Xoshiro(1), nothing)
    @test all(isnan, vals[2]) && all(isfinite, [vals[1]; vals[3]])
    @test NoLimits.solve_individual(dm, 2, θ, ηs[2]; dense = true) === nothing
    @test NoLimits.solve_individual(dm, 1, θ, ηs[1]; dense = true).x1(2.0) ≈ 1.25 rtol = 1.0e-3
end
