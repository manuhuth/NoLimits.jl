using Test
using NoLimits
using Distributions
using MCMCChains
using DataFrames
using ComponentArrays
using Turing
using LinearAlgebra: I
using Random
using Statistics

const NL = NoLimits

# Accessors are exercised against the shared fixture fits (built once in
# fixtures.jl) instead of re-fitting each method here.

@testset "Accessors: fixed-effects methods (MLE / MAP)" begin
    res_mle = fx_mle()
    @test NL.get_params(res_mle; scale = :untransformed) isa ComponentArray
    @test NL.get_converged(res_mle) isa Bool
    @test_throws ErrorException NL.get_chain(res_mle)

    # Without a stored DataModel, get_loglikelihood must error.
    res_nostore = fit_model(
        fx_nore_dm(), NL.MLE(; optim_kwargs = (maxiters = 2,)); store_data_model = false
    )
    @test_throws ErrorException NL.get_loglikelihood(res_nostore)

    @test_throws ErrorException NL.get_chain(fx_map())
end

@testset "Accessors: MCMC" begin
    res = fx_mcmc()
    @test NL.get_chain(res) isa MCMCChains.Chains
    @test NL.get_observed(res).y == fx_nore_df().y
    @test NL.get_sampler(res) isa Any
    @test NL.get_n_samples(res) == 20
    @test_throws ErrorException NL.get_loglikelihood(res)
end

@testset "Accessors: random-effects methods" begin
    # get_random_effects works for every RE estimator (all share FrequentistREResult-style EB modes).
    for res in (fx_laplace(), fx_focei(), fx_ghq(), fx_mcem(), fx_saem())
        @test !isempty(NL.get_random_effects(res))
    end
    @test fx_mcem().result.eb_modes !== nothing
    @test fx_saem().result.eb_modes !== nothing

    # sample_random_effects returns n_samples × per-level rows, tagged by :sample.
    for (res, n, kw) in (
            (fx_laplace(), 5, ()),
            (fx_mcem(), 4, (; n_adapt = 2)),
            (fx_saem(), 3, (; n_adapt = 2)),
        )
        base = nrow(NL.get_random_effects(res).η)
        s = NL.sample_random_effects(res; n_samples = n, kw...)
        @test !isempty(s)
        @test :sample in propertynames(s.η)
        @test nrow(s.η) == n * base
    end
    @test sort(unique(NL.sample_random_effects(fx_laplace(); n_samples = 5).η.sample)) ==
        collect(1:5)

    # SAEM/SaemixMH: the chain starts at the EB mode, so draw 1 is a posterior draw and
    # not one sweep away from a prior draw; `warm_start = false` starts from the prior.
    let res = fx_saem(), θ = NL.get_params(res; scale = :untransformed)
        eb = NL.get_random_effects(res).η
        mode = Dict(zip(eb.ID, eb.η_1))
        psd = 1 / sqrt(1 / θ.ω^2 + 3 / θ.σ^2)   # exact posterior sd, 3 obs per ID
        draw1(seed; kw...) = NL.sample_random_effects(
            res; n_samples = 1, rng = Random.Xoshiro(seed), kw...
        ).η
        z2 = [((r.η_1 - mode[r.ID]) / psd)^2 for seed in 1:20 for r in eachrow(draw1(seed))]
        @test mean(z2) < 2
        @test draw1(1).η_1 != draw1(1; warm_start = false).η_1
    end

    # One chain per batch after its burn-in gives the exact normal posterior, also with the
    # Turing sampler of the fit, whose first state is its start, and from a prior draw.
    for (res, kw) in (
            (fx_mcem(), (;)), (fx_saem(), (; warm_start = false)),
            (fx_saem(), (; warm_start = false, sampler = AdaptiveNoLimitsMH())),
        )
        df, θ = fx_re_df(), NL.get_params(res; scale = :untransformed)
        psd = 1 / sqrt(1 / θ.ω^2 + 3 / θ.σ^2)
        s = NL.sample_random_effects(res; n_samples = 3000, rng = Random.Xoshiro(2), kw...).η
        for id in unique(df.ID)
            x = s.η_1[s.ID .== id]
            @test mean(x) ≈ psd^2 * sum(df.y[df.ID .== id] .- θ.a) / θ.σ^2 atol = 0.3 * psd
            @test std(x) ≈ psd rtol = 0.2
        end
    end
    @test nrow(NL.sample_random_effects(fx_saem(); sampler = NUTS(0.65), n_samples = 2, n_adapt = 10).η) == 12

    # get_random_effect_distribution rebuilds the fitted population distribution p(b | θ̂).
    d_re = NL.get_random_effect_distribution(fx_laplace(), :η)
    @test d_re isa Normal
    @test_throws ErrorException NL.get_random_effect_distribution(fx_laplace(), :nope)
    @test_throws ErrorException NL.get_random_effect_distribution(
        fx_laplace(), :η;
        individual = 0
    )
end

@testset "Accessors: random-effects covariate usage" begin
    # Bespoke multi-RE model: usage must separate covariate-free and per-covariate REs.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            b = RealNumber(0.2)
            σ = RealNumber(0.3, scale = :log)
        end

        @covariates begin
            t = Covariate()
            age = ConstantCovariate()
            age2 = ConstantCovariate()
        end

        @randomEffects begin
            η0 = RandomEffect(Normal(0.0, 0.5); column = :ID)
            ηA = RandomEffect(Normal(b * age, 0.5); column = :ID)
            ηt = RandomEffect(Normal(age2, 0.5); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η0 + ηA + ηt, σ)
        end
    end

    df = DataFrame(
        ID = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        age = [30.0, 30.0, 40.0, 40.0],
        age2 = [30.0, 30.0, 40.0, 40.0],
        y = [0.1, 0.2, 0.0, 0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    usage_dm = get_re_covariate_usage(dm)
    @test usage_dm.η0 == Symbol[]
    @test usage_dm.ηA == [:age]
    @test usage_dm.ηt == [:age2]

    # FitResult accessor agrees with the DataModel one (shared covariate-RE fixture).
    usage_fx = get_re_covariate_usage(fx_recov_dm())
    @test usage_fx.η == [:Age]
    @test get_re_covariate_usage(fx_recov_laplace()) == usage_fx

    # The three random effects of an individual form one block of SaemixMH (#637). Kernel 3
    # alone, with blocks of three and of two entries, samples the exact Gaussian posterior.
    θ = copy(NL.get_θ0_untransformed(NL.get_fixed(model)))
    θ.a, θ.b = -30.0, 0.0
    _, bis, cc = NL.build_re_batch_infos(dm, NamedTuple())
    rn = NL.get_re_names(NL.get_laplace_cache(NL.get_re_group_info(dm)))
    ra = df[df.ID .== unique(df.ID)[only(NL.get_batch_individuals(bis[1]))], :]
    P = [4.0 * (i == j) + nrow(ra) / θ.σ^2 for i in 1:3, j in 1:3]
    μ = P \ (4.0 .* (rn .== :ηt) .* ra.age2[1] .+ sum(ra.y .- θ.a) / θ.σ^2)
    for it in 1:2
        s, st, _ = NL._mcem_sample_batch(
            dm, bis[1], θ, cc, NL.build_ll_cache(dm), SaemixMH(n_kern1 = 0, n_kern2 = 0),
            (n_samples = 100_000,), Xoshiro(it), rn, true, nothing; outer_iter = it
        )
        @test [blk.levels for blk in st.blocks] == [[1, 2, 3]]
        @test vec(mean(s; dims = 2)) ≈ μ atol = 0.04   # Monte Carlo SD about 0.01
        @test cov(s') ≈ inv(P) rtol = 0.08
    end
end

@testset "Shrinkage covers non-primary RE levels (#291)" begin
    res = fx_mg_laplace()
    dm = fx_mg_dm()

    # η_site is grouped at :SITE, not the primary id; the single-RE accessor must
    # return one value per SITE level instead of erroring.
    site_ebes = NL.get_random_effects(dm, res, :η_site)
    @test length(site_ebes) == 2
    @test site_ebes == NL.get_random_effects(res).η_site[!, :η_site_1]

    sh = NL.compute_shrinkage(res)
    @test haskey(sh, :η_id)
    @test haskey(sh, :η_site)

    # ω = 1 for both REs in fx_mg_model, so shrinkage = 1 - sd(EBEs).
    z = Float64.(site_ebes)
    m = sum(z) / length(z)
    sd = sqrt(sum(abs2, z .- m) / (length(z) - 1))
    @test sh.η_site.sigma ≈ 1.0
    @test sh.η_site.eta_std ≈ sd
    @test sh.η_site.shrinkage ≈ 1.0 - sd

    # A level fixed through constants_re is not an EBE: the vector accessor drops it with
    # include_constants = false, and compute_shrinkage leaves it out.
    res_c = fit_model(
        dm, NL.Laplace(; optim_kwargs = (maxiters = 3,)); constants_re = (; η_id = Dict(2 => 2.5))
    )
    @test NL.get_random_effects(dm, res_c, :η_id)[2] == 2.5
    free_ebes = NL.get_random_effects(dm, res_c, :η_id; include_constants = false)
    @test length(free_ebes) == 3
    @test free_ebes == NL.get_random_effects(res_c; include_constants = false).η_id[!, :η_id_1]
    z = Float64.(free_ebes)
    m = sum(z) / length(z)
    sd = sqrt(sum(abs2, z .- m) / (length(z) - 1))
    @test NL.compute_shrinkage(res_c).η_id.eta_std ≈ sd
end

@testset "Shrinkage standardises per level for a level-dependent RE SD (#528)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            ω = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.3; scale = :log)
        end
        @covariates begin
            t = Covariate()
            w = ConstantCovariate(; constant_on = :ID)
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω * w); column = :ID)
        end
        @formulas begin
            y ~ Normal(η, σ)
        end
    end
    rng = Xoshiro(2024)
    ws = [0.5, 0.5, 2.0, 2.0, 0.5, 2.0, 0.5, 2.0]
    df = DataFrame(ID = repeat(1:8, inner = 3), t = repeat([1.0, 2.0, 3.0], 8), w = repeat(ws, inner = 3))
    ηs = 1.0 .+ 0.3 .* ws .* randn(rng, 8)
    df.y = ηs[df.ID] .+ 0.3 .* randn(rng, nrow(df))
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    res = fit_model(dm, NL.Laplace(; optim_kwargs = (maxiters = 30,)))

    # Same rows, subjects with w = 0.5 last: the value must not depend on the order.
    dfB = df[vcat(findall(==(2.0), df.w), findall(==(0.5), df.w)), :]
    dmB = DataModel(model, dfB; primary_id = :ID, time_col = :t)
    sh = NL.compute_shrinkage(res).η
    shB = NL.compute_shrinkage(res; dm = dmB).η
    @test sh.shrinkage ≈ shB.shrinkage
    @test isnan(sh.sigma) && isnan(shB.sigma)

    θ = NL.get_params(res; scale = :untransformed)
    re = NL.get_random_effects(res).η
    wmap = Dict(r.ID => r.w for r in eachrow(unique(df[:, [:ID, :w]])))
    z = (Float64.(re[!, 2]) .- θ.a) ./ [θ.ω * wmap[id] for id in re[!, 1]]
    m = sum(z) / length(z)
    sd = sqrt(sum(abs2, z .- m) / (length(z) - 1))
    @test sh.eta_std ≈ sd
    @test sh.shrinkage ≈ 1.0 - sd
end

@testset "predict uses each new subject's covariate-dependent RE prior (F13)" begin
    # η ~ Normal(b * Age, 0.5): the population value of a new subject is a + b * Age.
    res = fx_recov_laplace()
    θ = NL.get_params(res; scale = :untransformed)
    # No outcome column: predict adds it as missing without the cannot-be-fitted warning.
    nd = DataFrame(ID = [:N1, :N1, :N2, :N2], t = [0.0, 1.0, 0.0, 1.0], Age = [0.0, 0.0, 50.0, 50.0])
    pop = @test_logs min_level = Base.CoreLogging.Warn NL.predict(res, nd)
    @test pop.prediction ≈ θ.a .+ θ.b .* nd.Age
    @test all(ismissing, pop.y)
    @test NL.predict(res, nd; re_mode = :ebe).prediction ≈ pop.prediction
    marg = NL.predict(res, nd; re_mode = :marginal, marginal_draws = 400)
    @test isapprox(marg.prediction, pop.prediction; atol = 0.15)
    @test_throws "got a Pooled fit" NL.predict(fx_pooled(), fx_re_df(); re_mode = :marginal)
end

@testset "EBEs of a crossed design: level-wise predict and simulate_data input (#576, #577)" begin
    res = fx_mg_laplace()
    θ = NL.get_params(res; scale = :untransformed)
    re = NL.get_random_effects(res)
    eid = Dict(zip(re.η_id.ID, re.η_id.η_id_1))
    esite = Dict(zip(re.η_site.SITE, re.η_site.η_site_1))
    # get_random_effects output is accepted as random_effects as it is.
    sim = simulate_data(fx_mg_dm(); theta_untransformed = θ, random_effects = re, noise = false)
    @test sim.y ≈ NL.get_residuals(res; residuals = [:raw]).fitted
    # :ebe resolves each level separately: a seen ID at the other seen SITE keeps both
    # EBEs, a new ID at a seen SITE gets the prior mean for ID only.
    nd = DataFrame(ID = [1, 99], SITE = [:B, :A], t = [0.0, 0.0])
    p = NL.predict(res, nd; re_mode = :ebe).prediction
    @test p ≈ [θ.a + eid[1] + esite[:B], θ.a + esite[:A]]
    @test NL.predict(res, fx_mg_df(); re_mode = :ebe).prediction ≈ sim.y
end

@testset "Post-fit accessors default to the fit's ODE settings (F18)" begin
    crude = (abstol = 0.1, reltol = 0.1)
    # closed_form = :off: the linear fixture ODE would otherwise skip the solver.
    m = set_solver_config(fx_ode_model(); saveat_mode = :saveat, closed_form = :off)
    dm = DataModel(m, fx_ode_df(); primary_id = :ID, time_col = :t)
    res = fit_model(dm, NL.Laplace(; optim_kwargs = (maxiters = 1,)); ode_kwargs = crude)
    df = fx_ode_df()
    p_fit = NL.predict(res, df).prediction
    @test p_fit == NL.predict(res, df; ode_kwargs = crude).prediction
    @test p_fit != NL.predict(res, df; ode_kwargs = NamedTuple()).prediction
    @test NL.get_residuals(res; residuals = [:raw]).fitted ==
        NL.get_residuals(res; residuals = [:raw], ode_kwargs = crude).fitted
    ll = NL.get_loglikelihood(res)
    @test ll == NL.get_loglikelihood(res; ode_kwargs = crude)
    @test ll != NL.get_loglikelihood(res; ode_kwargs = NamedTuple())
    ml = NL.get_marginal_likelihood(res; level = 1)
    @test ml == NL.get_marginal_likelihood(res; level = 1, ode_kwargs = crude)
    @test ml != NL.get_marginal_likelihood(res; level = 1, ode_kwargs = NamedTuple())
    @test NL.complete_data_loglikelihood(res) ==
        NL.complete_data_loglikelihood(res; ode_kwargs = crude)
    @test NL.complete_data_loglikelihood_per_individual(res) ==
        NL.complete_data_loglikelihood_per_individual(res; ode_kwargs = crude)
    @test NL.get_random_effects(NL.reestimate_ebes(res)).η ==
        NL.get_random_effects(NL.reestimate_ebes(res; ode_kwargs = crude)).η
end

@testset "EB-mode accessors after load_fit and on another DataModel (F30)" begin
    # load_fit restores a stub method that keeps only the method kind.
    stub(res, kind) = NL.FitResult(
        NL._SavedFittingMethod(kind), NL.get_result(res), NL.get_summary(res),
        NL.get_diagnostics(res), NL.get_data_model(res), NL.get_fit_args(res),
        NL.get_fit_kwargs(res)
    )
    ll = @test_logs (:warn, r"does not store its level") match_mode = :any NL.get_loglikelihood(
        stub(fx_ghq(), :ghquadrature)
    )
    @test isfinite(ll)

    # Same layout, different data: the stored EB modes must not be reused; the stub
    # MCEM fit recomputes them with the default EBE options.
    df2 = copy(fx_re_df())
    df2.y = df2.y .+ repeat([1.0, -1.0, 2.0, 0.0, -2.0, 1.0]; inner = 3)
    dm2 = DataModel(fx_re_model(), df2; primary_id = :ID, time_col = :t)
    for res in (fx_laplace(), fx_mcem(), stub(fx_mcem(), :mcem))
        η_fit = NL.get_random_effects(res).η[!, :η_1]
        η_new = NL.get_random_effects(dm2, res).η[!, :η_1]
        @test η_new[3] > η_new[1] > η_new[4] > η_new[2] > η_new[5]
        @test !isapprox(η_new, η_fit; atol = 0.1)
    end
    @test NL.get_loglikelihood(dm2, fx_laplace()) != NL.get_loglikelihood(fx_laplace())
    # The quadrature accessor recomputes them as well.
    @test isapprox(
        NL.get_marginal_likelihood(dm2, fx_laplace(); level = 3),
        NL.get_marginal_likelihood(NL.reestimate_ebes(dm2, fx_laplace()); level = 3);
        atol = 1.0e-6
    )

    # Without a stored DataModel the fitted data are recognised by content.
    nostore = fit_model(
        fx_re_dm(), NL.Laplace(; optim_kwargs = (maxiters = 3,));
        serialization = NL.EnsembleSerial(), store_data_model = false
    )
    dm1 = DataModel(fx_re_model(), copy(fx_re_df()); primary_id = :ID, time_col = :t)
    @test isapprox(
        NL.get_random_effects(dm1, nostore).η[!, :η_1],
        NL.get_random_effects(fx_laplace()).η[!, :η_1]; atol = 1.0e-10
    )
    _, bi1, _ = NL.build_re_batch_infos(dm1, NamedTuple())
    @test NL._stored_eb_modes(dm1, nostore, bi1, NamedTuple()) !== nothing
    # The fingerprint covers the DataModel options and the model, not only the table (#553).
    df_w = copy(fx_re_df())
    df_w.v = repeat([0.2, 0.4, 0.6, 0.8, 1.0, 0.3]; inner = 3)
    fp(mod; kw...) = NL._data_fingerprint(DataModel(mod, df_w; primary_id = :ID, time_col = :t, kw...))
    @test fp(fx_re_model()) == fp(fx_re_model())
    @test fp(fx_re_model(); likelihood_weights = :v) == fp(fx_re_model(); likelihood_weights = :v)
    @test fp(fx_re_model(); likelihood_weights = :v) != fp(fx_re_model())
    @test fp(fx_re_model(); weights = :v) != fp(fx_re_model())
    @test fp(fx_re_prior_model()) != fp(fx_re_model())
    mc(l) = Expr(:block, LineNumberNode(l, :f), Expr(:macrocall, Symbol("@m"), LineNumberNode(l + 1, :f), :x))
    @test NL._strip_linenums(mc(1)) == NL._strip_linenums(mc(7))
    re_ns = NL.reestimate_ebes(dm2, nostore)
    # The re-estimated modes for dm2 are the ones the accessors reuse (#553).
    _, bi2, _ = NL.build_re_batch_infos(dm2, NamedTuple())
    @test NL._stored_eb_modes(dm2, re_ns, bi2, NamedTuple()) === NL.get_eb_modes(NL.get_result(re_ns))
    η_ref = NL.get_random_effects(re_ns).η[!, :η_1]
    @test isapprox(NL.get_random_effects(dm2, nostore).η[!, :η_1], η_ref; atol = 1.0e-6)
    @test NL.get_loglikelihood(dm2, nostore) ≈ NL.get_loglikelihood(NL.reestimate_ebes(dm2, nostore)) atol = 1.0e-6

    # A constants_re that changes a batch's free coordinates (same batch count) recomputes.
    mg = fx_mg_laplace()
    cre = (; η_id = Dict(1 => 0.5))
    @test isapprox(
        NL.get_random_effects(mg; constants_re = cre).η_site[!, :η_site_1],
        NL.get_random_effects(NL.reestimate_ebes(mg; constants_re = cre); constants_re = cre).η_site[!, :η_site_1];
        atol = 1.0e-6
    )

    # Recomputing does not use or advance the fit's rng.
    lap = fx_laplace()
    rng0 = copy(NL.get_fit_kwargs(lap).rng)
    @test NL.get_random_effects(dm2, lap) == NL.get_random_effects(dm2, lap)
    @test NL.get_fit_kwargs(lap).rng == rng0
    # An rng without `copy` is used as is.
    lap_rd = fit_model(
        fx_re_dm(), NL.Laplace(; optim_kwargs = (maxiters = 3,));
        rng = RandomDevice(), serialization = NL.EnsembleSerial()
    )
    @test isfinite(NL.get_loglikelihood(dm2, lap_rd))

    # A constants_re that keeps the fit's layout but fixes other values recomputes.
    mgc = fit_model(
        fx_mg_dm(), NL.Laplace(; optim_kwargs = (maxiters = 3,));
        constants_re = (; η_id = Dict(1 => 0.5)), serialization = NL.EnsembleSerial()
    )
    cre2 = (; η_id = Dict(1 => 2.0))
    rr = NL.reestimate_ebes(mgc; constants_re = cre2)
    @test isapprox(
        NL.get_random_effects(mgc; constants_re = cre2).η_site[!, :η_site_1],
        NL.get_random_effects(rr; constants_re = cre2).η_site[!, :η_site_1];
        atol = 1.0e-6
    )
    @test NL.get_loglikelihood(mgc; constants_re = cre2) ≈
        NL.get_loglikelihood(rr; constants_re = cre2) atol = 1.0e-6

    # Reference: modes from the normal equations (η_id of person 1 held at `c`), log-density of
    # the data and joint one at these modes.
    function mg_exact(df, θ, c)
        ids, sites = unique(df.ID), unique(df.SITE)
        Z = Float64.(hcat((df.ID .== i for i in ids)..., (df.SITE .== s for s in sites)...))
        free = [ids .!= 1; trues(length(sites))]
        b = c .* .!free
        b[free] = (Z[:, free]' * Z[:, free] / θ.σ^2 + I) \ (Z[:, free]' * (df.y .- θ.a .- Z * b) / θ.σ^2)
        ll = sum(logpdf.(Normal.(θ.a .+ Z * b, θ.σ), df.y))
        marginal = logpdf(MvNormal(fill(θ.a, nrow(df)), θ.σ^2 * I + Z * Z'), df.y)
        return (; id = b[eachindex(ids)], site = b[(end - length(sites) + 1):end], ll, joint = ll + sum(logpdf.(Normal(), b)), marginal)
    end
    θc = NL.get_params(mgc; scale = :untransformed)
    ec = mg_exact(fx_mg_df(), θc, 2.0)
    # the joint density takes the modes given the constants, not those of the fit
    @test NL.complete_data_loglikelihood(mgc; constants_re = cre2) ≈ ec.joint atol = 1.0e-6
    per = NL.complete_data_loglikelihood_per_individual(mgc; constants_re = cre2)
    @test sum(per.complete_data_loglikelihood) ≈ ec.joint atol = 1.0e-6
    # the result of reestimate_ebes keeps its constants; stored modes of the other batches,
    # which belong to the constants of the fit, are not mixed in
    for r in (rr, NL.reestimate_ebes(mgc; constants_re = cre2, individuals = [3]))
        @test NL.get_random_effects(r).η_id[!, :η_id_1] ≈ ec.id atol = 1.0e-5
        @test NL.get_random_effects(r).η_site[!, :η_site_1] ≈ ec.site atol = 1.0e-5
        @test NL.get_loglikelihood(r) ≈ ec.ll atol = 1.0e-5
    end

    # Data without the level that the fit holds fixed: the constant is left out.
    dfn = fx_mg_df()[fx_mg_df().ID .!= 1, :]
    dn = DataModel(fx_mg_model(), dfn; primary_id = :ID, time_col = :t)
    en = mg_exact(dfn, θc, 0.0)
    for r in (mgc, NL.reestimate_ebes(dn, mgc))
        @test NL.get_random_effects(dn, r).η_site[!, :η_site_1] ≈ en.site atol = 1.0e-5
    end
    @test NL.get_loglikelihood(dn, mgc) ≈ en.ll atol = 1.0e-5
    @test NL.complete_data_loglikelihood(dn, mgc) ≈ en.joint atol = 1.0e-6
    @test NL.get_marginal_likelihood(dn, mgc) ≈ en.marginal atol = 1.0e-6
    @test nrow(NL.sample_random_effects(dn, mgc; n_samples = 2).η_id) == 6
    @test haskey(NL.compute_shrinkage(mgc; dm = dn), :η_id)
end
