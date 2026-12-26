using Test
using NoLimits
using ComponentArrays
using Distributions
using DataFrames

const _NL404_FEATS = [0.1, 0.2]
const _NL467_LOCAL_CALL = identity
const _NL467_INITIAL_VALUE = 2.0
const A533 = 50.0   # shares a state name in "Model macro validation"

@testset "Model macro wiring (no DE)" begin
    model = @Model begin
        @helpers begin
            add1(x) = add(x, 1.0)
            add(x, y) = x + y
        end

        @fixedEffects begin
            a = RealNumber(1.0, prior = Normal(0.0, 10.0))
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :id)
        end

        @formulas begin
            from_block = begin
                local_value = a + 1
                local_value * 2
            end
            from_parens = (local_value = a + 1; local_value * 2)
            from_branch = if a > 0
                branch_value = a + 1
                branch_value + 1
            else
                0.0
            end
            from_lambda = ((_NL467_LOCAL_CALL, arg) = (x -> x + 1, a + 1); _NL467_LOCAL_CALL(arg))
            from_plain_lambda = (local_fun = x -> x + 1; local_fun(a))
            lin = add1(a) + x.Age + η
            obs ~ Normal(lin, σ)
        end
    end

    θ = get_θ0_untransformed(model.fixed.fixed)
    η = ComponentArray((η = 0.1,))
    const_covariates_i = (x = (Age = 2.0,),)
    varying_covariates = (t = 0.0,)

    obs = calculate_formulas_obs(model, θ, η, const_covariates_i, varying_covariates)
    all = calculate_formulas_all(model, θ, η, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 4.1; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.lin, 4.1; rtol = 1.0e-6, atol = 1.0e-8)
    @test (all.from_block, all.from_parens, all.from_branch, all.from_lambda, all.from_plain_lambda) == (4.0, 4.0, 3.0, 3.0, 2.0)

    local_helpers = @Model model begin
        @helpers begin
            function add_local(x)
                local y
                y = x
                inc(z) = z + 1.0
                r = try
                    inc(y)
                catch err
                    rethrow(err)
                end
                return r
            end
        end
    end
    @test NoLimits.get_helper_funs(local_helpers).add_local(1.0) == 2.0

    # Long-form helper override; a replaced node depending on a new node; filtered
    # generators in a helper and in @formulas.
    ext = @Model model begin
        @helpers begin
            function add(x, y)
                return x + y + 1.0
            end
            npos(v) = length(Float64[w for w in v if w > 0.5])
        end
        @formulas begin
            s = 3a
            lin = s + add1(0.0) + η
            filt = sum(u * v for u in (1.0, 2.0), v in (a, 3.0) if u < 2.0) + npos([0.2, 0.7, 0.9])
        end
    end
    all_ext = calculate_formulas_all(ext, θ, η, const_covariates_i, varying_covariates)
    @test [all_ext.s, all_ext.lin, all_ext.filt] ≈ [3.0, 5.1, 6.0]

    @test_throws "Pass model values as arguments" @Model model begin
        @helpers begin
            add1(x) = x + a
        end
    end
end

@testset "Model macro wiring (with DE + initialDE)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            b = RealNumber(0.1)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end

        @preDifferentialEquation begin
            pre = a + b + x.Age
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1 + pre
        end

        @initialDE begin
            x1 = pre + _NL467_INITIAL_VALUE
        end

        @formulas begin
            y = x1(t)
            obs ~ Normal(y, 1.0)
        end
    end

    θ = get_θ0_untransformed(model.fixed.fixed)
    η = ComponentArray()
    const_covariates_i = (x = (Age = 2.0,),)

    u0 = calculate_initial_state(model, θ, η, const_covariates_i)
    @test u0 == [θ.a + θ.b + 2.0 + _NL467_INITIAL_VALUE]
    @test (@inferred NoLimits.calculate_prede(model, θ, η, const_covariates_i)).pre == θ.a + θ.b + 2.0

    # A helper named like a NoLimits-visible function (`logistic`) is the one called in
    # @randomEffects, @preDifferentialEquation, @DifferentialEquation and @initialDE.
    m_h = @Model model begin
        @helpers begin
            logistic(v) = v + 1.0
        end
        @randomEffects begin
            η = RandomEffect(Normal(logistic(a), 1.0); column = :ID)
        end
        @preDifferentialEquation begin
            pre = logistic(a) + b + x.Age
        end
        @DifferentialEquation begin
            D(x1) ~ -logistic(a) * x1 + pre
        end
        @initialDE begin
            x1 = logistic(pre)
        end
        @formulas begin
            y = x1(t) + η
        end
    end
    m_h = set_solver_config(m_h; kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10))
    pre_h = NoLimits.calculate_prede(m_h, θ, ComponentArray(η = 0.3), const_covariates_i).pre
    @test pre_h ≈ 3.3
    @test calculate_initial_state(m_h, θ, ComponentArray(η = 0.3), const_covariates_i) ≈ [4.3]
    dists_h = create_random_effect_distribution(m_h.random.random)(
        θ, const_covariates_i, get_model_funs(m_h), get_helper_funs(m_h)
    )
    @test dists_h.η == Normal(1.2, 1.0)
    df_h = DataFrame(ID = [1, 1], t = [0.0, 1.0], Age = [2.0, 2.0], obs = [4.0, 3.0])
    dm_h = DataModel(m_h, df_h; primary_id = :ID, time_col = :t)
    x1_h(tt) = pre_h / 1.2 + (4.3 - pre_h / 1.2) * exp(-1.2 * tt)
    ll_ref = sum(logpdf(Normal(x1_h(tt) + 0.3, 1.0), yv) for (tt, yv) in zip(df_h.t, df_h.obs)) +
        logpdf(Normal(1.2, 1.0), 0.3)
    @test isapprox(
        complete_data_loglikelihood(dm_h, 1, θ, ComponentArray(η = 0.3)), ll_ref; atol = 1.0e-6
    )
    @test_throws "Unknown symbol missing_initial_value in initialDE." @Model model begin
        @initialDE begin
            x1 = missing_initial_value
        end
    end
    @test_throws "Unknown function missing_initial_function in initialDE." @Model model begin
        @initialDE begin
            x1 = missing_initial_function(pre)
        end
    end
end

@testset "Model macro validation" begin
    @test_throws ErrorException @eval @Model begin
        @formulas begin
            obs ~ Normal(0.0, 1.0)
        end
    end

    # Unknown DE symbols used to surface only on the first ODE solve (#314).
    @test_throws ErrorException @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -aa * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            obs ~ Normal(x1(t), 1.0)
        end
    end

    @test_throws ErrorException @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -sqr(a) * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            obs ~ Normal(x1(t), 1.0)
        end
    end

    @test_throws LoadError @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @formulas begin
            y = a + x.Age
            obs ~ Normal(y, 1.0)
        end
        @initialDE begin
            x1 = 1.0
        end
    end

    @test_throws LoadError @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @formulas begin
            y = a + x.Age
            obs ~ Normal(y, 1.0)
        end
        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end
    end

    @test_throws LoadError @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @formulas begin
            y = a + x.Age
            obs ~ Normal(y, 1.0)
        end
        @helpers begin
            h(u) = u
        end
        @helpers begin
            h2(u) = u
        end
    end

    @test_throws LoadError @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @fixedEffects begin
            b = RealNumber(2.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @formulas begin
            y = a + x.Age
            obs ~ Normal(y, 1.0)
        end
    end

    @test_throws LoadError @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @formulas begin
            y = a + x.Age
            obs ~ Normal(y, 1.0)
        end
        @formulas begin
            y2 = a
            obs2 ~ Normal(y2, 1.0)
        end
    end

    @test_throws LoadError @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @formulas begin
            y = a + x.Age
            obs ~ Normal(y, 1.0)
        end
        @unknownBlock begin
            z = 1.0
        end
    end

    @test_throws LoadError @eval @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @formulas begin
            y = a + x.Age
            obs ~ Normal(y, 1.0)
        end
        foo = 1 + 2
    end

    # `eta`/`beta`/`gamma`/`zeta`/`digamma` are SpecialFunctions re-exports and used to
    # pass the undefined-symbol check (#312).
    @test_throws "undefined symbol(s) eta" @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
        end
        @formulas begin
            y ~ Normal(a + eta, 1.0)
        end
    end

    # Another random effect or a pre-DE variable in a distribution is rejected, also when the
    # calling module has a global of that name, which was used without a message.
    mod_g = Core.eval(Main, :(module $(gensym(:NLHiddenNames)) end))
    Core.eval(mod_g, :(using NoLimits, Distributions; site_g = 3.0; cl_g = 3.0))
    for loc in (:site_g, :cl_g)
        @test_throws "RandomEffect `η` references $(loc)" Core.eval(
            mod_g, quote
                @Model begin
                    @fixedEffects begin
                        a = RealNumber(0.5)
                        σ = RealNumber(0.5)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @randomEffects begin
                        η = RandomEffect(Normal($loc, 1.0); column = :ID)
                        site_g = RandomEffect(Normal(0.0, 1.0); column = :SITE)
                    end
                    @preDifferentialEquation begin
                        cl_g = a
                    end
                    @formulas begin
                        y ~ Normal(site_g + η * cl_g, σ)
                    end
                end
            end
        )
    end
    # The same for a signal, a node and an outcome.
    Core.eval(mod_g, :(sig_g = 3.0; node_g = 3.0; out_g = 3.0))
    for loc in (:sig_g, :node_g, :out_g)
        @test_throws "RandomEffect `η` references $(loc)" Core.eval(
            mod_g, quote
                @Model begin
                    @covariates begin
                        t = Covariate()
                    end
                    @randomEffects begin
                        η = RandomEffect(Normal($loc, 1.0); column = :ID)
                    end
                    @DifferentialEquation begin
                        sig_g(t) = 2 * x1
                        D(x1) ~ -exp(η) * x1
                    end
                    @initialDE begin
                        x1 = 1.0
                    end
                    @formulas begin
                        node_g = sig_g(t)
                        out_g ~ Normal(node_g, 1.0)
                    end
                end
            end
        )
    end
    # A state `I` leaves `I` the identity matrix, unless the calling module has its own `I`.
    sir = quote
        @Model begin
            @fixedEffects begin
                ω = RealNumber(0.5, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                η = RandomEffect(MvNormal(zeros(2), ω^2 * I); column = :ID)
            end
            @DifferentialEquation begin
                D(I) ~ -exp(η[1]) * I
            end
            @initialDE begin
                I = 1.0
            end
            @formulas begin
                y ~ Normal(I(t) + η[2], 1.0)
            end
        end
    end
    m = Core.eval(mod_g, sir)
    dists = create_random_effect_distribution(m.random.random)
    θ = get_θ0_untransformed(m.fixed.fixed)
    @test var(dists(θ, (;), get_model_funs(m), get_helper_funs(m)).η) ≈ [0.25, 0.25]
    Core.eval(mod_g, :(I = 0.01))
    @test_throws "RandomEffect `η` references I" Core.eval(mod_g, sir)

    # A misspelled random-effect distribution used to fail only at fit time (#312).
    @test_throws "calls undefined function(s) Normall" @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            om = RealNumber(0.3, scale = :log)
        end
        @randomEffects begin
            b = RandomEffect(Normall(0.0, om); column = :ID)
        end
        @formulas begin
            y ~ Normal(a + b, 1.0)
        end
    end

    # Keyword names in an RE distribution are not undefined symbols (#407), and a constant
    # covariate used as an index is bound at evaluation time (#404).
    m407 = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            om = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
            k = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            b = RandomEffect(truncated(Normal(a + _NL404_FEATS[k], om); upper = 2.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(b, 1.0)
        end
    end
    df407 = DataFrame(ID = ["A", "A", "B", "B"], t = [0.0, 1.0, 0.0, 1.0], k = [1, 1, 2, 2], y = [0.1, 0.3, 0.4, 0.2])
    dm407 = DataModel(m407, df407; primary_id = :ID, time_col = :t)
    θ407 = NoLimits.get_params(dm407; scale = :untransformed)
    η407 = (; b = (; A = 0.5, B = 0.5))
    ll407 = NoLimits.complete_data_loglikelihood(dm407, θ407; eta = η407)
    ref407 = sum(logpdf.(Normal(0.5, 1.0), df407.y)) +
        logpdf(truncated(Normal(0.2 + 0.1, 0.3); upper = 2.0), 0.5) +
        logpdf(truncated(Normal(0.2 + 0.2, 0.3); upper = 2.0), 0.5)
    @test ll407 ≈ ref407

    # An outcome name colliding with a fixed effect used to resolve to the fixed effect (#312).
    @test_throws "ambiguous in @formulas" @Model begin
        @fixedEffects begin
            y = RealNumber(0.7)
        end
        @formulas begin
            y ~ Normal(y, 1.0)
        end
    end

    # A pre-DE output used to silently shadow a same-named fixed effect (#312).
    @test_throws "collide with the fixed effect" @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            sig = RealNumber(0.4, scale = :log)
        end
        @preDifferentialEquation begin
            a = 99.0
        end
        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t), sig)
        end
    end

    # A length-1 network called with a bare scalar used to escape the checker (#316).
    @test_throws "got the scalar `t`" @Model begin
        @fixedEffects begin
            sig = RealNumber(0.4, scale = :log)
            zeta = FFNNParameters((1, 4, 1); function_name = :NN1)
        end
        @formulas begin
            lin = NN1(t, zeta)[1]
            obs ~ Normal(lin, sig)
        end
    end

    # Output-index bounds were only checked for soft trees (#316).
    @test_throws "index [2] is out of range" @Model begin
        @fixedEffects begin
            sig = RealNumber(0.4, scale = :log)
            zeta = FFNNParameters((1, 4, 1); function_name = :NN1)
        end
        @formulas begin
            lin = NN1([t], zeta)[2]
            obs ~ Normal(lin, sig)
        end
    end

    # Bare vector symbols and splats are not known to be scalar or of fixed length (F26).
    @test @Model(
        begin
            @fixedEffects begin
                sig = RealNumber(0.4, scale = :log)
                zeta = FFNNParameters((2, 4, 1); function_name = :NN1)
                xi = FFNNParameters((3, 4, 1); function_name = :NN2)
            end
            @covariates begin
                t = Covariate()
                x = ConstantCovariateVector([:a, :b])
            end
            @formulas begin
                inp = [t, x.a]
                lin = NN1(x, zeta)[1] + NN1(inp, zeta)[1] + NN2([t, x...], xi)[1] +
                    NN2(vcat(t, collect(x)), xi)[1]
                obs ~ Normal(lin, sig)
            end
        end
    ) isa NoLimits.Model

    # The same checks cover @DifferentialEquation, @preDifferentialEquation and
    # @randomEffects (F26).
    @test_throws "index [2] is out of range" @Model begin
        @fixedEffects begin
            sig = RealNumber(0.4, scale = :log)
            zeta = FFNNParameters((1, 4, 1); function_name = :NN1)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ NN1([x1], zeta)[2]
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            obs ~ Normal(x1(t), sig)
        end
    end
    @test_throws "got the scalar" @Model begin
        @fixedEffects begin
            sig = RealNumber(0.4, scale = :log)
            zeta = FFNNParameters((1, 4, 1); function_name = :NN1)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ NN1(x1, zeta)[1]
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            obs ~ Normal(x1(t), sig)
        end
    end
    @test_throws "expects a length-2 input vector; got length 1" @Model begin
        @fixedEffects begin
            sig = RealNumber(0.4, scale = :log)
            zeta = FFNNParameters((2, 4, 1); function_name = :NN1)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:a, :b])
        end
        @randomEffects begin
            eta = RandomEffect(Normal(NN1([x.a], zeta)[1], 1.0); column = :ID)
        end
        @formulas begin
            obs ~ Normal(eta, sig)
        end
    end

    # A state name on these right-hand sides bound to the same-named caller global `A533` (#533).
    @test_throws "@initialDE: the right-hand side of `B533` references the DE state A533" @Model begin
        @fixedEffects begin
            k = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(A533) ~ -k * A533
            D(B533) ~ -k * B533
        end
        @initialDE begin
            A533 = 2.0
            B533 = A533 + 1.0
        end
        @formulas begin
            obs ~ Normal(B533(t), 1.0)
        end
    end
    @test_throws "@preDifferentialEquation: the right-hand side of `kk` references the DE state A533" @Model begin
        @fixedEffects begin
            k = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @preDifferentialEquation begin
            kk = k * A533 / 50
        end
        @DifferentialEquation begin
            D(A533) ~ -kk * A533
        end
        @initialDE begin
            A533 = 2.0
        end
        @formulas begin
            obs ~ Normal(A533(t), 1.0)
        end
    end
    # `where` signatures and keyword lambdas bind their arguments (#549).
    free549(ex) = NoLimits._nl_collect_free_syms!(Set{Symbol}(), ex)
    short549 = quote
        f(A533::T) where {T} = A533 * k
        f(1.0)
    end
    long549 = quote
        function f(A533::T) where {T <: Real}
            return zero(T) + A533
        end
        f(1.0)
    end
    leak549 = quote
        f(z::T) where {T} = z * A533
        f(1.0)
    end
    @test free549(short549) == Set([:*, :k])
    @test free549(long549) == Set([:+, :zero])
    @test free549(leak549) == Set([:*, :A533])
    @test free549(:((y; c = 2.0) -> y * c)) == Set([:*])
    @test free549(:((y; c) -> y * c * q)) == Set([:*, :q])
    @test free549(:((y; c = q) -> y * c)) == Set([:*, :q])
    kwwhere549 = quote
        f(z::T; c = q) where {T} = z * c
        f(1.0)
    end
    @test free549(kwwhere549) == Set([:*, :q])
    @test free549(:((y, c = q) -> y * c)) == Set([:*])   # positional defaults are not scanned
    m549 = @Model begin
        @fixedEffects begin
            k = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @preDifferentialEquation begin
            kk = begin
                f(A533::T) where {T} = A533 * k
                f(0.02)
            end
        end
        @DifferentialEquation begin
            D(A533) ~ -kk * A533
        end
        @initialDE begin
            A533 = 2.0
        end
        @formulas begin
            mu = begin
                h(z::T) where {T} = z * k
                g = (y; c = 2.0) -> y * c
                g(h(A533(t)))
            end
            obs ~ Normal(mu, 1.0)
        end
    end
    @test m549 isa NoLimits.Model
    @test_throws "@preDifferentialEquation: the right-hand side of `kk` references the DE state A533" @Model begin
        @fixedEffects begin
            k = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @preDifferentialEquation begin
            kk = begin
                f(z::T) where {T} = z * A533
                f(k)
            end
        end
        @DifferentialEquation begin
            D(A533) ~ -kk * A533
        end
        @initialDE begin
            A533 = 2.0
        end
        @formulas begin
            obs ~ Normal(A533(t), 1.0)
        end
    end
    @test_throws "@formulas references undefined symbol(s) q549" @Model begin
        @fixedEffects begin
            k = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            mu = begin
                g = (y; c = 2.0) -> y * c * q549
                g(k)
            end
            obs ~ Normal(mu, 1.0)
        end
    end
    @test_throws "@formulas references undefined symbol(s) q549" @Model begin
        @fixedEffects begin
            k = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            mu = begin
                g = (y; c = q549) -> y * c
                g(k)
            end
            obs ~ Normal(mu, 1.0)
        end
    end
end

@testset "Model macro rejects names and calls that fail at evaluation (F39)" begin
    @test_throws "shadow a function of the same name" @Model begin
        @fixedEffects begin
            exp = RealNumber(1.0)
            a = RealNumber(1.0)
        end
        @formulas begin
            y ~ Normal(exp(a), 1.0)
        end
    end
    @test_throws "reserved for internal use" @Model begin
        @fixedEffects begin
            helpers = RealNumber(1.0)
        end
        @formulas begin
            y ~ Normal(helpers, 1.0)
        end
    end
    @test_throws "used without (t) in @formulas" @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
            w = DynamicCovariate()
        end
        @formulas begin
            y ~ Normal(a + w, 1.0)
        end
    end
    @test_throws "must be called with the time variable" @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(1.0), 1.0)
        end
    end
end

@testset "Model macro Laplace means Distributions.Laplace (F39)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.5)
            b = RealNumber(1.0, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            eta = RandomEffect(Laplace(0.0, b); column = :ID)
        end
        @formulas begin
            y ~ Laplace(a + eta, b)
        end
    end
    θ = get_θ0_untransformed(model.fixed.fixed)
    obs = calculate_formulas_obs(model, θ, ComponentArray(eta = 0.2), NamedTuple(), (t = 0.0,))
    @test obs.y == Distributions.Laplace(0.7, 1.0)
    dists = create_random_effect_distribution(model.random.random)(
        θ, NamedTuple(), get_model_funs(model), get_helper_funs(model)
    )
    @test dists.eta == Distributions.Laplace(0.0, 1.0)
end

@testset "Model macro constant_on defaults" begin
    model_single = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            c = ConstantCovariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(c, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end

    @test model_single.covariates.covariates.params.c.constant_on == [:ID]
end

@testset "Model macro constant_on requires explicit when multiple groups" begin
    @test_throws ErrorException @eval @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            c = ConstantCovariate()
        end

        @randomEffects begin
            η1 = RandomEffect(Normal(c, 1.0); column = :ID)
            η2 = RandomEffect(Normal(c, 1.0); column = :YEAR)
        end

        @formulas begin
            y ~ Normal(η1 + η2, σ)
        end
    end
end

@testset "Model macro constant_on must include RE group" begin
    @test_throws ErrorException @eval @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            c = ConstantCovariate(; constant_on = :ID)
        end

        @randomEffects begin
            η = RandomEffect(Normal(c, 1.0); column = :YEAR)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end
end

@testset "Model macro warns about parameters that move a switch" begin
    # not t3, k (also the loop variable for T6), the data column TI and the scale λ, whose guards
    # switch at T1 and 0
    @test_logs (:warn, r"uses T1, T6, t2, t4, t5 in comparisons") @Model begin
        @helpers begin
            step(t, a) = pos(t - a)
            pos(x) = x > 0 ? 1.0 : 0.0
            gate(t, d) = t < d ? 1 / d : 0.0
            weib(z, k) = z > 0 ? k * z^(k - 1) : 0.0
        end
        @fixedEffects begin
            lt1 = RealNumber(0.3)
            t2 = RealNumber(3.0)
            t3 = RealNumber(4.0)
            t4 = RealNumber(6.0)
            t5 = RealNumber(8.0)
            T6 = RealVector([9.0, 10.0])
            k = RealNumber(0.2)
            λ = RealNumber(2.0)
        end
        @covariates begin
            t = Covariate()
            c = ConstantCovariateVector([:TI])
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @preDifferentialEquation begin
            T1 = exp(lt1 + η)
            TI = c.TI
        end
        @DifferentialEquation begin
            on(t) = ifelse((t - T1) / λ > 0, 1.0, 0.0) * step(t, t2) + (0 < t / t5 < 1 ? k : 0.0)
            D(x) ~ on(t) + max(t - t3, 0.0) - gate(t, t4) * x + weib(k * t / λ, k) / λ + (t < TI ? k : 0.0) + sum((t > k) * 1.0 for k in T6)
        end
        @initialDE begin
            x = 0.0
        end
        @formulas begin
            y ~ Normal(x(t), 1.0)
        end
    end
end

@testset "Model runtime checks" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y = x1(t)
            obs ~ Normal(y, 1.0)
        end
    end

    θ = get_θ0_untransformed(model.fixed.fixed)
    η = ComponentArray()
    const_covariates_i = (x = (Age = 2.0,),)
    varying_covariates = (t = 0.0,)

    @test_throws ErrorException calculate_formulas_obs(
        model, θ, η, const_covariates_i, varying_covariates
    )
end

@testset "Model blocks mean what the same Julia code means" begin
    model = @Model begin
        @fixedEffects begin
            b = RealNumber(0.5)
            k0 = RealNumber(0.3)
            a0 = RealNumber(0.2)
            _v = RealNumber(0.4)
            σ = RealNumber(1.0)
        end
        @covariates begin
            t = Covariate()
            x = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(3), [b^abs(i - j) for i in 1:3, j in 1:3]); column = :ID)
        end
        @preDifferentialEquation begin
            pd = sum(u * v for u in 1:2, v in 1:3) * b
            pl = let b = b * 2
                b + 1
            end
        end
        @DifferentialEquation begin
            D(x1) ~ -0.01 * sum([i, j][n] for i in 1:2, j in 1:2, n in 1:2) * sum(b for b in [b, b]) * sum(sum(abs.([i, -i])) for i in 1:2) / 6 * x1
            D(x2) ~ -x2
        end
        @initialDE begin
            x1 = sum(i * j for i in 1:2, j in 1:2)
            x2 = 1.0
        end
        @formulas begin
            m = [b, 2b, 3b]
            blk = begin
                k0 = k0 * t
                exp(k0)
            end
            acc = begin
                a0 += t
                a0
            end * exp(a0)
            dbl = sum(i * j * t for i in 1:2, j in 1:3)
            nest = sum(i * j for i in 1:2 for j in i:2) * t
            brd = sum(exp.(m) .* t)
            idx = m[end - 1] * t + sum(m[1:(end - 1)] .* t)
            dob = sum(m) do q
                q * t
            end
            tr = try
                log(m[1] - 1.0)
            catch
                0.0
            end + t
            named = begin   # its own name is allowed
                named = _v * t
                named + x
            end
            y ~ Normal(x1(t) + pd + pl + blk + acc + dbl + nest + brd + idx + dob + tr + named, σ)
        end
    end

    ts, xs, ys, η = [0.5, 1.0], [2.0, 3.0], [30.0, 60.0], [0.1, -0.2, 0.3]
    dm = DataModel(model, DataFrame(ID = [1, 1], t = ts, x = xs, y = ys); primary_id = :ID, time_col = :t)
    function reference(b)
        m = [b, 2b, 3b]
        mu(t, x) = 9 * exp(-0.24 * b * t) + 18b + (2b + 1) + exp(0.3 * t) + (0.2 + t) * exp(0.2 + t) + 18t + 7t +
            sum(exp.(m)) * t + (m[2] + m[1] + m[2]) * t + sum(m) * t + t + 0.4 * t + x
        Σ = [b^abs(i - j) for i in 1:3, j in 1:3]
        return logpdf(MvNormal(zeros(3), Σ), η) + sum(logpdf.(Normal.(mu.(ts, xs), 1.0), ys))
    end
    θ = get_θ0_untransformed(model.fixed.fixed)
    ηc = ComponentArray(η = η)
    @test NoLimits.complete_data_loglikelihood(dm, 1, θ, ηc) ≈ reference(0.5) rtol = 1.0e-5

    # the lines of a block share their variables: no line may assign a name of another one
    for line in (:(cl = (k = 2k; k)), :(cl = foreach(i -> (k += i), 1:2)), :(cl = (mu = 2; mu)), :(cl = (y = 2; y)))
        @test_throws "assigns the local name(s)" @eval @formulas begin
            mu = exp(-k) * t
            $line
            y ~ Normal(mu, k)
        end
    end
    @test_throws "assigns the local name(s) c" @eval @randomEffects begin
        η1 = RandomEffect(Normal((c = c / 70; c), 1.0); column = :ID)
        η2 = RandomEffect(Normal(c, 1.0); column = :ID)
    end
    # loop variables, arguments, `let` and named tuples have their own names
    f = @formulas begin
        n1 = (w = 2k; w * t)
        n2 = (w = 3k; w * t) + sum(k * t for k in 1:3) + sum(k -> k, 1:3) + (k = 1, s = 2).s
        n3 = let k = 2k
            k * t
        end
        y ~ Normal(n1 + n2 + n3 + k, s)
    end
    @test f isa NoLimits.Formulas
    # a network call that reads an assigned name is not taken out of its line
    f = @formulas begin
        y ~ Normal((c = c / 70; c), NN([c], z)[1])
    end
    @test get_formulas_builders(f; fixed_names = [:z], const_cov_names = [:c], model_fun_names = [:NN])[7] === nothing
    sites(ex) = (out = Expr[]; NoLimits._re_rowbatch_sites!(ex, (:NN,), out); length(out))
    @test sites(:(Normal((c = c / 70; NN([c], z)[1]), NN([c], z)[2]))) == 0
    @test sites(:(Normal((d = 2; d), NN([c], z)[2]))) == 1

    # a loop variable hides the parameter of the same name in `t > b` too
    de = @DifferentialEquation begin
        D(x1) ~ sum((t > b) * 1.0 for b in T) + sum(b -> (t > b) * 1.0, T) - b * x1
    end
    pc = get_de_compiler(de)(
        (;
            fixed_effects = ComponentArray(b = 0.5, T = [0.4, 0.8]), random_effects = ComponentArray(), constant_covariates = (;),
            varying_covariates = (;), helpers = (;), model_funs = (;), preDE = (;),
        )
    )
    @test get_de_f(de)([1.0], pc, 0.6) == [1.5]
    # and one named `t` is not the time
    de_t = @DifferentialEquation begin
        D(x1) ~ sum((t > b) * 1.0 for t in T) + sum(t -> (t > b) * 1.0, T) - b * x1
    end
    pc_t = get_de_compiler(de_t)(
        (;
            fixed_effects = ComponentArray(b = 0.5, T = [0.4, 0.8]), random_effects = ComponentArray(), constant_covariates = (;),
            varying_covariates = (;), helpers = (;), model_funs = (;), preDE = (;),
        )
    )
    @test [get_de_f(de_t)([1.0], pc_t, t) for t in (0.3, 0.9)] == [[1.5], [1.5]]

    base = set_solver_config(model; kwargs = (; abstol = 1.0e-10), closed_form = :off)
    ext = @Model base begin
        @DifferentialEquation begin
            D(x2) ~ nothing
        end
        @initialDE begin
            x2 = nothing
        end
    end
    @test get_de_states(ext.de.de) == [:x1]
    @test get_solver_config(ext) == get_solver_config(base)
    @test_throws "removes nothing" @Model base begin
        @fixedEffects begin
            nope = nothing
        end
    end
    @test_throws "reserved" get_formulas_builders(
        @formulas(
            begin
                y ~ Normal(prede, 1.0)
            end
        ); fixed_names = [:prede]
    )
end

@testset "Model macro hygiene" begin
    fixed = :outer_fixed
    random = :outer_random
    covariates = :outer_covariates
    helpers = :outer_helpers
    de = :outer_de
    initial = :outer_initial
    formulas = :outer_formulas

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @formulas begin
            y ~ Normal(a, σ)
        end
    end

    @test model isa Model

    # A caller function named like one NoLimits sees (`norm`, `gamma`) is the caller's.
    mod_f = Core.eval(
        Main, :(
            module $(gensym(:NLCallerFuns))
            using NoLimits, Distributions
            end
        )
    )
    Core.eval(mod_f, :(norm(w) = w / 70))
    Core.eval(mod_f, :(gamma(x) = 2x))
    m_f = Core.eval(
        mod_f, quote
            @Model begin
                @fixedEffects begin
                    a = RealNumber(1.5)
                    σ = RealNumber(0.5)
                end
                @covariates begin
                    t = Covariate()
                end
                @randomEffects begin
                    η = RandomEffect(Normal(gamma(a), 1.0); column = :ID)
                end
                @formulas begin
                    y ~ Normal(a * norm(140.0) + η, σ)
                end
            end
        end
    )
    θ_f = get_θ0_untransformed(m_f.fixed.fixed)
    obs_f = calculate_formulas_obs(m_f, θ_f, ComponentArray(η = 0.4), NamedTuple(), (t = 0.0,))
    @test mean(obs_f.y) ≈ 3.4
    dists_f = create_random_effect_distribution(m_f.random.random)(
        θ_f, NamedTuple(), get_model_funs(m_f), get_helper_funs(m_f)
    )
    @test mean(dists_f.η) ≈ 3.0
    init_f = Core.eval(
        mod_f, :(
            @initialDE begin
                x1 = a * norm(140.0)
            end
        )
    )
    NoLimits._validate_initialde_symbols(
        init_f; fixed_names = [:a], re_names = Symbol[], prede_names = Symbol[],
        const_cov_names = Symbol[], helper_names = Symbol[], model_fun_names = Symbol[]
    )
    u0_f = get_initialde_builder(init_f, [:x1])(
        ComponentArray(a = 1.5), ComponentArray(NamedTuple()), NamedTuple(), NamedTuple(),
        NamedTuple(), NamedTuple()
    )
    @test u0_f == [3.0]
    @test fixed === :outer_fixed
    @test random === :outer_random
    @test covariates === :outer_covariates
    @test helpers === :outer_helpers
    @test de === :outer_de
    @test initial === :outer_initial
    @test formulas === :outer_formulas
end

@testset "Model macro auto-initializes RuntimeGeneratedFunctions in caller module" begin
    mod_name = gensym(:LDRGFInit)
    mod = Core.eval(Main, :(module $mod_name end))
    Core.eval(mod, :(using NoLimits))
    Core.eval(mod, :(using Distributions))
    ok = Core.eval(
        mod, quote
            model = @Model begin
                @fixedEffects begin
                    a = RealNumber(0.1)
                    σ = RealNumber(0.2, scale = :log)
                end

                @covariates begin
                    t = Covariate()
                end

                @formulas begin
                    y ~ Normal(a, σ)
                end
            end

            model isa NoLimits.Model
        end
    )

    @test ok === true
    # No variable of the macros is left as a global that a model built in another task shares.
    @test !any(n -> endswith(string(n), r"#(meta|builders|a)"), names(mod; all = true))
end

@testset "Component macros auto-initialize RuntimeGeneratedFunctions in caller module" begin
    mod_name = gensym(:LDRGFInitParts)
    mod = Core.eval(Main, :(module $mod_name end))
    Core.eval(mod, :(using NoLimits))
    Core.eval(mod, :(using Distributions))
    ok = Core.eval(
        mod,
        quote
            re = @randomEffects begin
                η = RandomEffect(Normal(0.0, 1.0); column = :ID)
            end
            pre = @preDifferentialEquation begin
                x = 1.0
            end
            de = @DifferentialEquation begin
                D(u) ~ -u
            end

            re isa NoLimits.RandomEffects &&
                pre isa NoLimits.PreDifferentialEquation &&
                de isa NoLimits.DifferentialEquation
        end
    )

    @test ok === true
end

@testset "Model type is identical across expansion modules" begin
    # `a`, `k` and `σ` are also globals of the calling module, `eps` and `abs2` are Base functions.
    body = quote
        @Model begin
            @fixedEffects begin
                a = RealNumber(0.3)
                eps = RealNumber(0.2)
                σ = RealNumber(0.4, scale = :log)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                η = RandomEffect(Normal(sum(abs2, [a]), eps); column = :ID)
            end
            @preDifferentialEquation begin
                k = a * exp(η) + eps
            end
            @DifferentialEquation begin
                D(x1) ~ -k * x1 * a * eps
                sig(t) = 2.0 * x1
            end
            @initialDE begin
                x1 = a + k + eps
            end
            @formulas begin
                y ~ Normal(x1(t) + 0.0 * sig(t) + sum([sum([i * j * a for i in 1:2]) for j in 1:2]), σ)
            end
        end
    end
    types = map(1:2) do i
        mod = Core.eval(Main, :(module $(gensym(:LDTypeStable)) end))
        Core.eval(mod, :(using NoLimits))
        Core.eval(mod, :(using Distributions))
        Core.eval(mod, :((a, k, σ) = ($i, $i, $i)))
        typeof(Core.eval(mod, body))
    end
    @test types[1] === types[2]
end
