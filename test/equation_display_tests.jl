using Test
using NoLimits
using Latexify
using Distributions
using LinearAlgebra

@testset "Equation display ordering and rendering" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            sigma = RealNumber(0.3, scale = :log)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            eta = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @preDifferentialEquation begin
            k = exp(a + eta^2)
        end

        @DifferentialEquation begin
            s(t) = k * t
            D(x1) ~ -k * x1 + s(t)
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            mu = x1(t) + k
            y ~ Normal(mu, sigma)
        end
    end

    eqs = NoLimits.get_equation_lines(model)
    @test length(eqs) == 5

    @test eqs[1].head == :(=)
    @test eqs[1].args[1] == :k

    @test eqs[2].head == :(=)
    @test eqs[2].args[1] isa Expr
    @test eqs[2].args[1].head == :call
    @test eqs[2].args[1].args[1] == :s

    @test eqs[3].head == :call
    @test eqs[3].args[1] == :~
    @test eqs[3].args[2] isa Expr
    @test eqs[3].args[2].head == :call
    @test eqs[3].args[2].args[1] == :D

    @test eqs[4].head == :(=)
    @test eqs[4].args[1] == :mu

    @test eqs[5].head == :call
    @test eqs[5].args[1] == :~
    @test eqs[5].args[2] == :y

    txt_plain = sprint(io -> NoLimits.show_equations(io, model; latex = false))
    @test occursin("k", txt_plain)
    @test occursin("x1̇(t) =", txt_plain)
    @test occursin("y ~ Normal", txt_plain)

    txt_num = sprint(
        io -> NoLimits.show_equations(
            io, model; latex = false, numbered = true
        )
    )
    @test startswith(txt_num, "1.")
    @test occursin("\n2.", txt_num)

    txt_latex = sprint(io -> NoLimits.show_equations(io, model; latex = true))
    @test !isempty(strip(txt_latex))
    # Default `latex = nothing` resolves to LaTeX because Latexify is loaded here.
    @test NoLimits._resolve_latex(nothing) === true
    @test NoLimits._resolve_latex(false) === false
    @test sprint(io -> NoLimits.show_equations(io, model)) == txt_latex
    @test !occursin("~\\left", txt_latex)
    @test occursin("\\dot{", txt_latex)
    @test occursin("&=", txt_latex)
    @test occursin(raw"y &\sim", txt_latex)
    @test occursin(raw"\begin{aligned}", txt_latex)
    @test txt_latex == string(NoLimits.show_equations(model; latex = true))

    model_vec = @Model begin
        @fixedEffects begin
            omega1 = RealNumber(1.0, scale = :log)
            omega2 = RealNumber(1.0, scale = :log)
            sigma = RealNumber(0.3, scale = :log)
            g = RealVector([0.5, 1.0])
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            eta = RandomEffect(
                MvNormal([0.0, 0.0], Diagonal([omega1, omega2]));
                column = :ID
            )
        end

        @formulas begin
            mu = eta[1] + 2 * eta[2] + t + log(2) * g[1] + g[2]
            y ~ Normal(mu, sigma)
        end
    end

    txt_vec_latex = sprint(io -> NoLimits.show_equations(io, model_vec; latex = true))
    @test occursin(raw"\eta^{\left(1\right)}", txt_vec_latex)
    @test occursin(raw"\eta^{\left(2\right)}", txt_vec_latex)
    @test !occursin(raw"\eta\left( 1 \right)", txt_vec_latex)
    # a call whose name ends in an indexed vector's name is not a component
    @test occursin(raw"\log\left( 2 \right)", txt_vec_latex)
    @test !occursin(raw"\log^{", txt_vec_latex)

    # signal definitions print without begin/end; x(t)[k] avoids \mathrm
    model_sig = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5, scale = :log)
            sigma = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x[1]) ~ -k * x[1]
            D(x[2]) ~ k * x[1]
            tot(t) = x[1] + 2 * x[2]
        end
        @initialDE begin
            x = [1.0, 0.0]
        end
        @formulas begin
            y ~ Normal(x(t)[2] + tot(t), sigma)
        end
    end
    txt_sig = NoLimits.show_equations(model_sig; latex = false)
    @test !occursin("begin", txt_sig)
    @test occursin("tot(t) = x[1] + 2 * x[2]", txt_sig)
    tex_sig = string(NoLimits.show_equations(model_sig; latex = true))
    @test !occursin(raw"\mathrm{x", tex_sig)
    @test occursin(raw"x_{2}\left( t \right)", tex_sig)
end

@testset "Equation display rendering paths" begin
    # Moved from coverage_gap_tests.jl.
    # Model with prede + DE + formulas exercises the full latex block builder.
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @preDifferentialEquation begin
            r = k + 1.0
        end
        @DifferentialEquation begin
            D(x1) ~ -r * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            mu = x1(t)
            y ~ Normal(mu, σ)
        end
    end

    # latex=true (no io) returns a rendered block object via _eq_latex_block
    block = NoLimits.show_equations(model; latex = true)
    @test block !== nothing

    block_num = NoLimits.show_equations(model; latex = true, numbered = true)
    @test block_num !== nothing
    @test sprint(io -> NoLimits.show_equations(io, model; latex = true, numbered = true)) ==
        string(block_num)

    # latex=false (no io) returns a String via the plain renderer
    plain = NoLimits.show_equations(model; latex = false)
    @test plain isa AbstractString
    @test occursin("x1", plain)

    # Formulas-only model exercises get_equation_lines without prede/DE
    model2 = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, σ)
        end
    end
    lines2 = NoLimits.get_equation_lines(model2)
    @test !isempty(lines2)
end
