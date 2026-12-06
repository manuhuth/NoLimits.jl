using Test
using NoLimits
using ComponentArrays
using SciMLStructures

struct DEContext
    fixed_effects::Any
    random_effects::Any
    constant_covariates::Any
    varying_covariates::Any
    helpers::Any
    model_funs::Any
    preDE::Any
end

struct FakeSol end
@inline (s::FakeSol)(t; idxs) = t + idxs

@testset "DifferentialEquation macro" begin
    # Basic state ordering and f!/f behavior.
    de = @DifferentialEquation begin
        D(x1) ~ a * x1
        D(x2) ~ -b * x2 + c
    end
    compile = get_de_compiler(de)
    f! = get_de_f!(de)
    f = get_de_f(de)
    p = DEContext(
        ComponentArray(a = 2.0, b = 3.0, c = 1.0),
        ComponentArray(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple()
    )
    pc = compile(p)
    u = [1.0, 2.0]
    du = similar(u)
    f!(du, u, pc, 0.0)
    @test du == [2.0, -5.0]
    @test f(u, pc, 0.0) == [2.0, -5.0]
end

@testset "DifferentialEquation literal RHS" begin
    de = @DifferentialEquation begin
        D(x1) ~ a
    end
    compile = get_de_compiler(de)
    f! = get_de_f!(de)
    p = DEContext(
        ComponentArray(a = 2.5),
        ComponentArray(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple()
    )
    pc = compile(p)
    u = [0.0]
    du = similar(u)
    f!(du, u, pc, 0.0)
    @test du == [2.5]

    de2 = @DifferentialEquation begin
        D(x1) ~ 0.0
    end
    compile2 = get_de_compiler(de2)
    f2 = get_de_f!(de2)
    pc2 = compile2(p)
    f2(du, u, pc2, 0.0)
    @test du == [0.0]
end

@testset "DifferentialEquation signals and covariates" begin
    # Derived signals and varying covariates via w(t).
    de = @DifferentialEquation begin
        s(t) = sin(t)
        D(x1) ~ s(t) + w1(t) + pre
    end
    compile = get_de_compiler(de)
    f! = get_de_f!(de)
    p = DEContext(
        ComponentArray(),
        ComponentArray(),
        NamedTuple(),
        (w1 = t -> 2t,),
        NamedTuple(),
        NamedTuple(),
        (pre = 1.0,)
    )
    pc = compile(p)
    u = [0.0]
    du = similar(u)
    f!(du, u, pc, 0.5)
    @test isapprox(du[1], sin(0.5) + 2 * 0.5 + 1.0; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "DifferentialEquation accessors" begin
    de = @DifferentialEquation begin
        s(t) = a + x1
        doubled(t) = 2 * s(t)
        D(x1) ~ a * x1
        D(y1) ~ s(t) + 1
    end
    p = DEContext(
        ComponentArray(a = 2.0),
        ComponentArray(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple()
    )
    pc = get_de_compiler(de)(p)
    accessors = get_de_accessors_builder(de)(FakeSol(), pc)
    @test haskey(accessors, :x1)
    @test haskey(accessors, :s)
    @test accessors.x1(0.5) == 1.5
    @test accessors.y1(0.5) == 2.5
    @test accessors.s(0.5) == 3.5
    @test accessors.doubled(0.5) == 7.0
end

@testset "DifferentialEquation derived signal validation" begin
    # Derived signals must be called with (t).
    @test_throws LoadError @eval @DifferentialEquation begin
        s(t) = t
        D(x1) ~ s + 1
    end
    # `=` instead of `~` and the reserved argument names u/du (F39).
    @test_throws "Write differential equations with `~`" @eval @DifferentialEquation begin
        D(x1) = -a * x1
    end
    for rhs in (:(-u * x1), :(-du * x1), :(-ξ * x1), :(-u.cc * x1))
        @test_throws "the names u, du and ξ are reserved" @eval @DifferentialEquation begin
            D(x1) ~ $rhs
        end
    end
    @test_throws "derived signal s2 references s1, which is defined later" @eval @DifferentialEquation begin
        D(x1) ~ -a * x1
        s2(t) = 2 * s1(t)
        s1(t) = a * x1
    end
    @test_throws "derived signal s1 references itself" @eval @DifferentialEquation begin
        D(x1) ~ -a * x1
        s1(t) = s1(t) + 1
    end
    # Block-local statements in a right-hand side get a clear error (#549).
    @test_throws "Local assignments, loops and function definitions are not supported" @eval @DifferentialEquation begin
        D(x1) ~ begin
            w = a + 0.2
            -w * x1
        end
    end
    @test_throws "Local assignments, loops and function definitions are not supported" @eval @DifferentialEquation begin
        D(x1) ~ -a * x1
        s1(t) = (
            acc = 0.0; for k in 1:2
                acc += k
            end; acc
        )
    end
    # Generator specs are not local statements.
    @test @eval(
        @DifferentialEquation begin
            D(x1) ~ -sum(v for v in (a, 1.0)) * x1
        end
    ) isa DifferentialEquation
end

@testset "DifferentialEquation edge cases" begin
    # Unknown symbols should error at compile time.
    de = @DifferentialEquation begin
        D(x1) ~ a + w1
    end
    compile = get_de_compiler(de)
    p = DEContext(
        ComponentArray(a = 1.0),
        ComponentArray(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple()
    )
    @test_throws ErrorException compile(p)

    # A state named `u` (or `du`) declared first does not shadow the solver arguments.
    de_u = @DifferentialEquation begin
        D(u) ~ -ka * u
        D(du) ~ ka * u - ke * du
        D(w) ~ u * du
    end
    p_u = DEContext(
        ComponentArray(ka = 1.0, ke = 0.3),
        ComponentArray(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple()
    )
    pc_u = get_de_compiler(de_u)(p_u)
    out_u = zeros(3)
    get_de_f!(de_u)(out_u, [10.0, 2.0, 0.5], pc_u, 0.0)
    @test out_u ≈ [-10.0, 9.4, 20.0]
    @test get_de_f(de_u)([10.0, 2.0, 0.5], pc_u, 0.0) ≈ [-10.0, 9.4, 20.0]

    # Filtered generators in a right-hand side.
    de_filt = @DifferentialEquation begin
        D(x1) ~ -sum(v for v in (ka, -1.0, ke) if v > 0) * x1
    end
    pc_filt = get_de_compiler(de_filt)(p_u)
    @test get_de_f(de_filt)([2.0], pc_filt, 0.0) ≈ [-2.6]
end

@testset "DifferentialEquation tunable random effects" begin
    de = @DifferentialEquation begin
        D(x1) ~ a + η1
    end
    fe = @fixedEffects begin
        a = RealNumber(1.0)
    end
    θ = get_θ0_transformed(fe)
    η = ComponentArray(η1 = 0.5)
    p = build_de_params(de, θ; random_effects = η, tunable = :both)
    vals, _, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), p)
    @test length(vals) == length(θ) + length(η)
    pθ = build_de_params(de, θ; random_effects = η, tunable = :θ)
    valsθ, _, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), pθ)
    @test length(valsθ) == length(θ)
    pη = build_de_params(de, θ; random_effects = η, tunable = :η)
    valsη, _, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), pη)
    @test length(valsη) == length(η)
end
