using Test
using NoLimits
using ComponentArrays
using Distributions
import DataFrames
using ForwardDiff

struct FakeSol end

@inline (s::FakeSol)(t; idxs) = t + idxs

const _NL_FORMULAS_REF = 70.0

@testset "Formulas basic" begin
    formulas = @formulas begin
        lin = a + b + x.Age
        obs ~ Normal(lin, σ)
    end
    ir = get_formulas_ir(formulas)
    @test ir.det_names == [:lin]
    @test ir.obs_names == [:obs]

    (form_all, form_obs, req_states, req_signals) = get_formulas_builders(
        formulas;
        fixed_names = [:a, :b, :σ],
        const_cov_names = [:x]
    )
    @test req_states == Symbol[]
    @test req_signals == Symbol[]

    ctx = (;
        fixed_effects = (a = 1.0, b = 2.0, σ = 0.5),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = NamedTuple(),
        model_funs = NamedTuple(),
    )
    const_covariates_i = (x = (Age = 3.0,),)
    varying_covariates = (t = 0.0,)
    sol_accessors = NamedTuple()

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 6.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.lin, 6.0; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Formulas helpers and model_funs" begin
    formulas = @formulas begin
        y = helper(x.Age) + NN1([x.Age], ζ)[1]
        obs ~ Normal(y, σ)
    end
    ir = get_formulas_ir(formulas)
    @test ir.det_names == [:y]
    @test ir.obs_names == [:obs]

    (form_all, form_obs, _, _) = get_formulas_builders(
        formulas;
        fixed_names = [:σ, :ζ],
        const_cov_names = [:x],
        helper_names = [:helper],
        model_fun_names = [:NN1]
    )

    NN1(x, ζ) = [x[1] + ζ]
    helpers = @helpers begin
        helper(x) = x + 1.0
    end

    ctx = (;
        fixed_effects = (σ = 0.2, ζ = 1.0),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = helpers,
        model_funs = (NN1 = NN1,),
    )
    const_covariates_i = (x = (Age = 2.0,),)
    varying_covariates = (t = 0.0,)
    sol_accessors = NamedTuple()

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 6.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.y, 6.0; rtol = 1.0e-6, atol = 1.0e-8)

    # Helpers outside call heads, plain caller constants and filtered generators.
    formulas_ext = @formulas begin
        bc = sum(helper.([x.Age, 1.0])) + sum(map(helper, [x.Age]))
        ref = _NL_FORMULAS_REF / 35
        filt = sum(v^2 for v in (x.Age, -1.0, 3.0) if v > 0) + sum([2v for v in (x.Age, -1.0) if v > 0])
        two = sum(u * v for u in (1.0, 2.0), v in (x.Age, 3.0) if u < 2.0)
        obs ~ Normal(bc, σ)
    end
    form_all_ext, _, _, _ = get_formulas_builders(
        formulas_ext;
        fixed_names = [:σ, :ζ],
        const_cov_names = [:x],
        helper_names = [:helper],
        model_fun_names = [:NN1],
        context_module = @__MODULE__
    )
    all_ext = form_all_ext(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test (all_ext.bc, all_ext.ref, all_ext.filt, all_ext.two) == (8.0, 2.0, 17.0, 5.0)
    @test isempty(
        intersect(
            NoLimits._nl_collect_free_syms!(Set{Symbol}(), :(sum(u * v for u in a, v in b if u < v))),
            (:u, :v)
        )
    )
end

@testset "Formulas varying covariates" begin
    formulas = @formulas begin
        z = w1 + w2(t) + x.Age
        obs ~ Normal(z, 1.0)
    end
    ir = get_formulas_ir(formulas)
    @test ir.det_names == [:z]
    @test ir.obs_names == [:obs]

    (form_all, form_obs, _, _) = get_formulas_builders(
        formulas;
        const_cov_names = [:x],
        varying_cov_names = [:w1, :w2]
    )

    ctx = (;
        fixed_effects = NamedTuple(),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = NamedTuple(),
        model_funs = NamedTuple(),
    )
    const_covariates_i = (x = (Age = 2.0,),)
    varying_covariates = (t = 3.0, w1 = 1.0, w2 = (t -> 2.0 * t))
    sol_accessors = NamedTuple()

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 9.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.z, 9.0; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Formulas with DE accessors" begin
    formulas = @formulas begin
        y = x1(t) + s(t)
        obs ~ Normal(y, 1.0)
    end
    ir = get_formulas_ir(formulas)
    @test ir.det_names == [:y]
    @test ir.obs_names == [:obs]

    (form_all, form_obs, req_states, req_signals) = get_formulas_builders(
        formulas;
        state_names = [:x1],
        signal_names = [:s]
    )
    @test req_states == [:x1]
    @test req_signals == [:s]

    sol_accessors = (x1 = (t -> t + 1.0), s = (t -> 2.0 * t))
    ctx = (;
        fixed_effects = NamedTuple(),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = NamedTuple(),
        model_funs = NamedTuple(),
    )
    const_covariates_i = NamedTuple()
    varying_covariates = (t = 1.0,)

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 4.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.y, 4.0; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Formulas multiple deterministics and observations" begin
    formulas = @formulas begin
        d1 = a + x.Age
        d2 = d1 + b + w1
        y ~ Normal(d2, σ)
        y2 ~ Normal(d1, 1.0)
    end

    (form_all, form_obs, _, _) = get_formulas_builders(
        formulas;
        fixed_names = [:a, :b, :σ],
        const_cov_names = [:x],
        varying_cov_names = [:w1]
    )

    ctx = (;
        fixed_effects = (a = 1.0, b = 2.0, σ = 0.5),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = NamedTuple(),
        model_funs = NamedTuple(),
    )
    const_covariates_i = (x = (Age = 3.0,),)
    varying_covariates = (t = 0.0, w1 = 4.0)
    sol_accessors = NamedTuple()

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.y isa Normal
    @test obs.y2 isa Normal
    @test isapprox(mean(obs.y), 10.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(mean(obs.y2), 4.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.d1, 4.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.d2, 10.0; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Formulas mixed constant and varying covariates" begin
    formulas = @formulas begin
        u = x.Age + w1 + w2(t) + w3(t)
        obs ~ Normal(u, 1.0)
    end

    (form_all, form_obs, _, _) = get_formulas_builders(
        formulas;
        const_cov_names = [:x],
        varying_cov_names = [:w1, :w2, :w3]
    )

    ctx = (;
        fixed_effects = NamedTuple(),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = NamedTuple(),
        model_funs = NamedTuple(),
    )
    const_covariates_i = (x = (Age = 2.0,),)
    varying_covariates = (t = 2.0, w1 = 1.0, w2 = (t -> 2.0 * t), w3 = (t -> t + 1.0))
    sol_accessors = NamedTuple()

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 10.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.u, 10.0; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Formulas helpers, model_funs, and random effects" begin
    formulas = @formulas begin
        y = helper(a) + NN1([x.Age], ζ)[1] + η
        obs ~ Normal(y, σ)
    end

    (form_all, form_obs, _, _) = get_formulas_builders(
        formulas;
        fixed_names = [:a, :σ, :ζ],
        random_names = [:η],
        const_cov_names = [:x],
        helper_names = [:helper],
        model_fun_names = [:NN1]
    )

    NN1(x, ζ) = [x[1] + ζ]
    helpers = @helpers begin
        helper(x) = x + 1.0
    end

    ctx = (;
        fixed_effects = (a = 1.0, σ = 0.5, ζ = 2.0),
        random_effects = (η = 0.25,),
        prede = NamedTuple(),
        helpers = helpers,
        model_funs = (NN1 = NN1,),
    )
    const_covariates_i = (x = (Age = 3.0,),)
    varying_covariates = (t = 0.0,)
    sol_accessors = NamedTuple()

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 7.25; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.y, 7.25; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Formulas with DE accessors and covariates" begin
    formulas = @formulas begin
        y = x1(t) + s(t) + x.Age + w1
        obs ~ Normal(y, σ)
    end

    (form_all, form_obs, req_states, req_signals) = get_formulas_builders(
        formulas;
        fixed_names = [:σ],
        const_cov_names = [:x],
        varying_cov_names = [:w1],
        state_names = [:x1],
        signal_names = [:s]
    )
    @test req_states == [:x1]
    @test req_signals == [:s]

    sol_accessors = (x1 = (t -> t + 1.0), s = (t -> 2.0 * t))
    ctx = (;
        fixed_effects = (σ = 0.5,),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = NamedTuple(),
        model_funs = NamedTuple(),
    )
    const_covariates_i = (x = (Age = 2.0,),)
    varying_covariates = (t = 1.0, w1 = 3.0)

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.obs isa Normal
    @test isapprox(mean(obs.obs), 9.0; rtol = 1.0e-6, atol = 1.0e-8)
    @test isapprox(all.y, 9.0; rtol = 1.0e-6, atol = 1.0e-8)
end

@testset "Formulas with HMM outcome" begin
    formulas = @formulas begin
        outcome_1_current ~ ContinuousTimeDiscreteStatesHMM(
            [
                -λ12 λ12;
                λ21 -λ21
            ],
            (Bernoulli(p1), Bernoulli(p2)),
            Categorical([0.6, 0.4]),
            delta_t
        )
    end

    (form_all, form_obs, _, _) = get_formulas_builders(
        formulas;
        fixed_names = [:λ12, :λ21, :p1, :p2],
        varying_cov_names = [:delta_t]
    )

    ctx = (;
        fixed_effects = (λ12 = 0.2, λ21 = 0.3, p1 = 0.25, p2 = 0.75),
        random_effects = NamedTuple(),
        prede = NamedTuple(),
        helpers = NamedTuple(),
        model_funs = NamedTuple(),
    )
    const_covariates_i = NamedTuple()
    varying_covariates = (t = 0.0, delta_t = 1.0)
    sol_accessors = NamedTuple()

    obs = form_obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
    all = form_all(ctx, sol_accessors, const_covariates_i, varying_covariates)
    @test obs.outcome_1_current isa ContinuousTimeDiscreteStatesHMM
    @test all.outcome_1_current isa ContinuousTimeDiscreteStatesHMM
end

@testset "Model-build symbol validation" begin
    mk(body) = Core.eval(
        @__MODULE__, Expr(
            :macrocall, Symbol("@Model"), LineNumberNode(0),
            body
        )
    )
    # A fixed effect named ξ is bound in @formulas (#467).
    m_xi = mk(
        quote
            @fixedEffects begin
                ξ = RealNumber(0.5)
            end
            @covariates begin
                t = Covariate()
            end
            @formulas begin
                y ~ Normal(ξ, 1.0)
            end
        end
    )
    dm_xi = DataModel(m_xi, DataFrames.DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [0.5, 0.5]); primary_id = :ID, time_col = :t)
    @test NoLimits.loglikelihood(dm_xi, get_θ0_untransformed(m_xi.fixed.fixed), ComponentArray()) ≈
        2 * logpdf(Normal(0.5, 1.0), 0.5)
    # ξ is not a time symbol in a state call; without a declared ξ it is rejected at build.
    @test_throws "declares no name ξ" mk(
        quote
            @fixedEffects begin
                a = RealNumber(0.1)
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
                y ~ Normal(x1(ξ), 1.0)
            end
        end
    )
    # Undefined symbol in @formulas / @randomEffects.
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                alpha = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
            end
            @formulas begin
                y ~ Normal(alpah, 1.0)
            end
        end
    )
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                eta = RandomEffect(Normal(a, xi); column = :ID)
            end
            @formulas begin
                y ~ Normal(a + eta, 1.0)
            end
        end
    )
    # A deterministic node referencing a name defined later in the block (#314).
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
                b = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
            end
            @formulas begin
                mu = base + b
                base = a
                y ~ Normal(mu, 1.0)
            end
        end
    )
    # `=` instead of `~` leaves the model without any observation.
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
            end
            @formulas begin
                y = Normal(a, 1.0)
            end
        end
    )
    # `t` is reserved for the time variable.
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                t = RealNumber(1.0)
            end
            @covariates begin
                tt = Covariate()
            end
            @formulas begin
                y ~ Normal(t, 1.0)
            end
        end
    )
    # Constant covariates may not be called like functions.
    @test_throws ErrorException mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
                x = ConstantCovariateVector([:Age]; constant_on = :ID)
            end
            @formulas begin
                y ~ Normal(x(t), 1.0)
            end
        end
    )
    # Duplicate random-effect names.
    @test_throws LoadError mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
            end
            @covariates begin
                t = Covariate()
            end
            @randomEffects begin
                eta = RandomEffect(Normal(0.0, 1.0); column = :ID)
                eta = RandomEffect(Normal(0.0, 1.0); column = :ID)
            end
            @formulas begin
                y ~ Normal(a + eta, 1.0)
            end
        end
    )
end

@testset "Model-build declaration validation" begin
    mk(body) = Core.eval(
        @__MODULE__, Expr(
            :macrocall, Symbol("@Model"), LineNumberNode(0),
            body
        )
    )
    # An observation must be a distribution, not a bare symbol/literal/nothing.
    for rhs in (:a, 1.0, :nothing)
        @test_throws LoadError mk(
            quote
                @fixedEffects begin
                    a = RealNumber(1.0)
                end
                @formulas begin
                    y ~ $rhs
                end
            end
        )
    end
    # A deterministic node may legitimately be a literal.
    @test mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
            end
            @formulas begin
                mu = 1.0
                y ~ Normal(mu, 1.0)
            end
        end
    ) isa Model
    # RandomEffect needs a distribution too.
    @test_throws LoadError mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
            end
            @randomEffects begin
                eta = RandomEffect(a; column = :ID)
            end
            @formulas begin
                y ~ Normal(a + eta, 1.0)
            end
        end
    )
    # Duplicate declarations are named.
    @test_throws LoadError mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
                a = RealNumber(2.0)
            end
            @formulas begin
                y ~ Normal(a, 1.0)
            end
        end
    )
    @test_throws LoadError mk(
        quote
            @fixedEffects begin
                a = RealNumber(1.0)
            end
            @covariates begin
                x = Covariate()
                x = ConstantCovariate()
            end
            @formulas begin
                y ~ Normal(a + x, 1.0)
            end
        end
    )
end

@testset "Parameter-block and covariate option validation" begin
    @test_throws ErrorException RealNumber(Inf)
    @test_throws ErrorException RealVector([Inf, 1.0])
    @test_throws ErrorException RealDiagonalMatrix([Inf, 1.0])
    @test_throws ErrorException ContinuousTransitionMatrix([0.0 Inf; 0.0 0.0])
    # A scalar `scale` is broadcast, as the docstring promises.
    @test RealVector([1.0, 2.0]; scale = :log).scale == [:log, :log]
    @test_throws ErrorException ConstantCovariate(:x; constant_on = 1)
    @test_throws ErrorException ConstantCovariate(:x; constant_on = "ID")
    @test_throws ErrorException CovariateVector(Symbol[])
    @test_throws ErrorException ConstantCovariateVector(Symbol[])
end

@testset "Formulas NormalizingPlanarFlow outcome" begin
    # `NormalizingPlanarFlow(ψ)` must be rewritten to the generated `NPF_ψ(ψ)` model
    # function in @formulas too, not only in @randomEffects (#288).
    model = @Model begin
        @fixedEffects begin
            phi = NPFParameter(2, 3; seed = 7, calculate_se = false)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            z ~ NormalizingPlanarFlow(phi)
        end
    end
    ir = get_formulas_ir(get_formulas(model))
    @test ir.obs_exprs[1] == :(NPF_phi(phi))

    df = DataFrames.DataFrame(
        ID = [1, 1], t = [0.0, 1.0], z = [[0.1, -0.2], [0.3, 0.05]]
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_params(dm; scale = :untransformed)
    ll = complete_data_loglikelihood(dm, θ; eta = :mean)

    flow = get_model_funs(model).NPF_phi(θ.phi)
    @test isapprox(ll, sum(logpdf(flow, y) for y in df.z))

    # A flow call on a non-NPF fixed effect fails at model build with a clear message.
    @test_throws ErrorException Core.eval(
        @__MODULE__, Expr(
            :macrocall, Symbol("@Model"), LineNumberNode(0),
            quote
                @fixedEffects begin
                    mu = RealNumber(1.0)
                end
                @covariates begin
                    t = Covariate()
                end
                @formulas begin
                    z ~ NormalizingPlanarFlow(mu)
                end
            end
        )
    )
end

@testset "Formulas hoist row-invariant nodes" begin
    # `+ 0.0 * z` makes the reference nodes row-dependent without changing their values
    model = @Model begin
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @fixedEffects begin
            pa = RealNumber(0.3)
            pb = RealNumber(-0.2)
        end
        @formulas begin
            p1 = 1 / (1 + exp(-pa))
            p2 = 1 / (1 + exp(-pb))
            P = [1 - p1 p1; p2 1 - p2]
            q = p1 + z
            y ~ DiscreteTimeDiscreteStatesHMM(
                P, (Categorical([0.9, 0.1]), Categorical([0.2, 0.8])), Categorical([0.5, 0.5])
            )
            w ~ Normal(q, 1.0)
        end
    end
    model_ref = @Model begin
        @covariates begin
            t = Covariate()
            z = Covariate()
        end
        @fixedEffects begin
            pa = RealNumber(0.3)
            pb = RealNumber(-0.2)
        end
        @formulas begin
            p1 = 1 / (1 + exp(-pa)) + 0.0 * z
            p2 = 1 / (1 + exp(-pb)) + 0.0 * z
            P = [1 - p1 p1; p2 1 - p2]
            q = p1 + z
            y ~ DiscreteTimeDiscreteStatesHMM(
                P, (Categorical([0.9, 0.1]), Categorical([0.2, 0.8])), Categorical([0.5, 0.5])
            )
            w ~ Normal(q, 1.0)
        end
    end
    @test model.formulas.hoisted_names == [:p1, :p2, :P, :y]
    @test isempty(model_ref.formulas.hoisted_names)

    θ = get_θ0_untransformed(model.fixed.fixed)
    pre = NoLimits.calculate_prede(model, θ, ComponentArray(), NamedTuple())
    @test keys(pre.__hoisted) == (:p1, :p2, :P, :y)
    # the hoisted outcome distribution is one shared object (identity) on every row
    o1 = model.formulas.obs(
        (; fixed_effects = θ, random_effects = ComponentArray(), prede = pre, helpers = NamedTuple(), model_funs = NamedTuple()),
        NamedTuple(), NamedTuple(), (t = 0.0, z = 0.1)
    )
    o2 = model.formulas.obs(
        (; fixed_effects = θ, random_effects = ComponentArray(), prede = pre, helpers = NamedTuple(), model_funs = NamedTuple()),
        NamedTuple(), NamedTuple(), (t = 1.0, z = 0.7)
    )
    @test o1.y === o2.y === pre.__hoisted.y
    @test keys(o1) == (:y, :w)
    @test o1.w !== o2.w
    @test !(:P in keys(NoLimits.calculate_prede(model_ref, θ, ComponentArray(), NamedTuple()).__hoisted))

    # hoisted values equal the per-row evaluation (also with a context without hoisted values)
    ctx = (;
        fixed_effects = θ, random_effects = ComponentArray(), prede = pre,
        helpers = NamedTuple(), model_funs = NamedTuple(),
    )
    ctx0 = merge(ctx, (; prede = NamedTuple()))
    vary = (t = 1.0, z = 0.5)
    a_h = model.formulas.all(ctx, NamedTuple(), NamedTuple(), vary)
    a_0 = model.formulas.all(ctx0, NamedTuple(), NamedTuple(), vary)
    a_r = model_ref.formulas.all(ctx0, NamedTuple(), NamedTuple(), vary)
    @test a_h.P == a_0.P == a_r.P
    @test a_h.q == a_0.q == a_r.q
    @test keys(a_h) == keys(a_0) == keys(a_r) == (:p1, :p2, :P, :q, :y, :w)
    @test a_h.y.transition_matrix == a_r.y.transition_matrix
    @test a_h.w == a_r.w

    df = DataFrames.DataFrame(
        ID = [1, 1, 1, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0],
        z = [0.1, 0.4, -0.3, 0.2, 0.9],
        y = Union{Missing, Int}[2, missing, 1, 1, 2],
        w = [0.3, 0.1, 0.5, -0.2, 1.0],
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    dm_ref = DataModel(model_ref, df; primary_id = :ID, time_col = :t)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())
    @test isfinite(ll)
    @test ll == NoLimits.loglikelihood(dm_ref, θ, ComponentArray())

    θ0 = collect(θ)
    f(m) = x -> NoLimits.loglikelihood(m, ComponentArray(x, getaxes(θ)), ComponentArray())
    g = ForwardDiff.gradient(f(dm), θ0)
    @test all(isfinite, g)
    @test isapprox(g, ForwardDiff.gradient(f(dm_ref), θ0); rtol = 1.0e-12)
end

@testset "Formulas hoist row-invariant subexpressions" begin
    # `+ 0.0 * dt` makes the rates row-dependent, so nothing is lifted in the reference
    mk(extra) = @eval @Model begin
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @fixedEffects begin
            ra = RealNumber(0.3)
            rb = RealNumber(0.5)
        end
        @formulas begin
            l1 = exp(ra) + $extra
            l2 = exp(rb)
            Q = [-l1 l1; l2 -l2]
            y ~ ContinuousTimeDiscreteStatesHMM(
                collect(Q),
                ntuple(k -> Bernoulli(0.2 + 0.5 * (k - 1) * l2 / (1 + l2)), Val(2)),
                Categorical([0.6, 0.4]),
                dt
            )
        end
    end
    model = mk(0.0)
    model_ref = mk(:(0.0 * dt))
    @test model.formulas.hoisted_names == [:l1, :l2, :Q]
    @test model_ref.formulas.hoisted_names == [:l2]

    θ = get_θ0_untransformed(model.fixed.fixed)
    pre = NoLimits.calculate_prede(model, θ, ComponentArray(), NamedTuple())
    @test length(keys(pre.__hoisted)) > 3   # lifted subexpressions ride along
    ctx = (;
        fixed_effects = θ, random_effects = ComponentArray(), prede = pre,
        helpers = NamedTuple(), model_funs = NamedTuple(),
    )
    o1 = model.formulas.obs(ctx, NamedTuple(), NamedTuple(), (t = 0.0, dt = 0.5))
    o2 = model.formulas.obs(ctx, NamedTuple(), NamedTuple(), (t = 1.0, dt = 1.5))
    @test keys(o1) == (:y,)
    @test keys(model.formulas.all(ctx, NamedTuple(), NamedTuple(), (t = 0.0, dt = 0.5))) == (:l1, :l2, :Q, :y)
    @test o1.y.transition_matrix === o2.y.transition_matrix
    @test o1.y.emission_dists === o2.y.emission_dists
    @test o1.y.initial_dist === o2.y.initial_dist
    @test o1.y.Δt == 0.5 && o2.y.Δt == 1.5

    df = DataFrames.DataFrame(
        ID = [1, 1, 1, 2, 2],
        t = [0.0, 1.0, 2.0, 0.0, 1.0],
        dt = [1.0, 0.5, 1.5, 1.0, 2.0],
        y = [0, 1, 1, 0, 1],
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    dm_ref = DataModel(model_ref, df; primary_id = :ID, time_col = :t)
    ll = NoLimits.loglikelihood(dm, θ, ComponentArray())
    @test isfinite(ll)
    # different filter paths (shared vs per-row generator): equal up to rounding
    @test ll ≈ NoLimits.loglikelihood(dm_ref, θ, ComponentArray()) rtol = 1.0e-12
end

@testset "range comprehensions are lowered to typed loops" begin
    low(ex) = Core.eval(@__MODULE__, NoLimits._lower_range_comprehensions(ex))
    v = low(:([2.0k for k in 1:3]))
    @test v == [2.0, 4.0, 6.0] && v isa Vector{Float64}
    w = low(:([k == 2 ? 1.5 : k for k in 1:3]))
    @test w == [1, 1.5, 3] && eltype(w) == eltype([k == 2 ? 1.5 : k for k in 1:3])
    @test low(:([[i + j for j in 1:2] for i in 0:2:2])) == [[1, 2], [3, 4]]
    @test low(:([k for k in 1:0])) == Any[]
    @test low(:([k for k in [5, 6]])) == [5, 6]   # not a literal range: left as written
end

@testset "guarded branches are not lifted out of their guard" begin
    model = @Model begin
        @fixedEffects begin
            b = RealNumber(0.5)
            c = RealNumber(0.1)
        end
        @covariates begin
            t = Covariate()
            WT = ConstantCovariate(; constant_on = :ID)
        end
        @formulas begin
            y ~ Normal((WT > 0 ? b * log(WT / 70) : 0.0) + (b > 1 && sqrt(b - 1) > 0 ? 1.0 : 0.0) + c * t, 0.3)
        end
    end
    df = DataFrames.DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], WT = [80.0, 80.0, -99.0, -99.0], y = [0.1, 0.2, 0.0, 0.1])
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    θ = NoLimits.get_θ0_untransformed(dm.model.fixed.fixed)
    # the untaken branches throw a DomainError when they are lifted out of the guard
    mean_y = [0.5 * log(80 / 70), 0.5 * log(80 / 70) + 0.1, 0.0, 0.1]
    @test NoLimits.loglikelihood(dm, θ, ComponentArray()) ≈ sum(logpdf.(Normal.(mean_y, 0.3), df.y))
end
