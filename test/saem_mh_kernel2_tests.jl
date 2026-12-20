# SAEM MH-kernel samplers: AdaptiveNoLimitsMH and SaemixMH.
# (Merged from saem_adaptive_mh_tests.jl + saem_saemixmh_tests.jl — both built the
# same scalar-RE model repeatedly; it is now the shared fixture fx_re_model.)
using Test
using NoLimits
using CairoMakie
import AlgebraOfGraphics  # the plotting extension needs Makie AND AlgebraOfGraphics
using DataFrames
using Distributions
using ComponentArrays
using LinearAlgebra
using Random
using SciMLBase
using Statistics
using Turing

@testset "SAEM reaches the maximum outside the closed-form M-step (#613)" begin
    # Balanced data with ML estimates a = 1, ω̂ = 0.3, σ̂ = 0.6 without a penalty
    n, ω̂, σ̂ = 100, 0.3, 0.6
    z = quantile.(Normal(), ((1:n) .- 0.5) ./ n)
    z ./= std(z; corrected = false)
    y = vec([1 + sqrt(ω̂^2 + σ̂^2 / 2) * zi + s * σ̂ / sqrt(2) for s in (1, -1), zi in z])
    df = DataFrame(ID = repeat(1:n, inner = 2), t = repeat([0.0, 1.0], n), y = y)
    dm = DataModel(fx_re_model(), df; primary_id = :ID, time_col = :t)
    FD = NoLimits.ForwardDiff
    function ml(pen)
        f(x) = (s2 = exp(2x[2]); v = exp(2x[1]) + s2 / 2; 0.5 * n * (log(s2) + σ̂^2 / s2 + log(v) + (ω̂^2 + σ̂^2 / 2) / v) + pen(exp(x[1])))
        x = log.([ω̂, σ̂])
        for _ in 1:50
            x -= FD.hessian(f, x) \ FD.gradient(f, x)
        end
        return x[1], sqrt(inv(FD.hessian(f, x))[1, 1])
    end
    start(dm; kw...) = (θ = copy(NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dm)))); foreach(k -> setproperty!(θ, k, kw[k]), keys(kw)); θ)
    θ0 = start(dm; a = 0.8, ω = 0.05, σ = 0.4)
    function ss(dm, infos, b, θ, c)
        η = zeros(n)
        for (info, v) in zip(infos, b)
            η[only(info.inds)] = v[1]
        end
        e = df.y .- repeat(η, inner = 2)
        return (; s2 = mean(abs2, η), a = mean(e), r = mean(abs2, e))
    end
    ms(s, dm) = (θ = copy(θ0); θ.a = s.a; θ.ω = sqrt(s.s2); θ.σ = sqrt(s.r - s.a^2); θ)
    extra(θ) = 5 * abs2(log(θ.ω) - log(0.4))
    for (pen, opts, kw) in (
            (ω -> 0.0, (; builtin_stats = :none), (;)),
            (ω -> 0.0, (; builtin_stats = :none, suffstats = ss, mstep_closed_form = ms), (;)),
            (ω -> 10ω^2, (;), (; penalty = (; ω = 10.0))),
            (ω -> 5 * abs2(log(ω) - log(0.4)), (;), (; extra_objective = extra)),
            (ω -> 0.0, :minibatch, (;)),
            # from this start value the draws carry no information on ω
            (ω -> 0.0, (;), (; theta_0_untransformed = start(dm; a = 0.8, ω = 0.002, σ = 0.4))),
        )
        x, se = ml(pen)
        M = opts === :minibatch ? NoLimits.MiniBatch(SAEM(; progress = false); schedule = 50) : SAEM(; progress = false, louis = :posterior, opts...)
        err = map(1:4) do s
            res = fit_model(dm, M; rng = Xoshiro(s), store_eb_modes = false, merge((; theta_0_untransformed = θ0), kw)...)
            # the check at the estimate also covers a penalty and an extra objective
            opts === :minibatch || NoLimits.get_notes(res).louis.status !== :ok || @test NoLimits.get_notes(res).score_check !== nothing
            (log(NoLimits.get_params(res; scale = :untransformed).ω) - x) / se
        end
        @test sqrt(mean(abs2, err)) < 1
    end

    # Custom statistics with an extra objective set ω alone: no scale step, also while γ = 1
    fixω(s, dm) = (θ = ms(s, dm); θ.ω = 0.2; θ)
    M = SAEM(; progress = false, maxiters = 10, t0 = 10, louis = false, builtin_stats = :none, suffstats = ss, mstep_closed_form = fixω)
    res = fit_model(dm, M; rng = Xoshiro(1), theta_0_untransformed = θ0, extra_objective = extra, store_eb_modes = false)
    @test NoLimits.get_params(res; scale = :untransformed).ω ≈ 0.2

    # 50 levels added with η pinned at 0 and y = 1 ± σ̂ keep a = 1 and σ̂² = 0.36, ω̂ = 0.3
    dfp = vcat(df, DataFrame(ID = repeat(101:150, inner = 2), t = repeat([0.0, 1.0], 50), y = repeat(1 .+ [1, -1] .* σ̂, 50)))
    dmp = DataModel(fx_re_model(), dfp; primary_id = :ID, time_col = :t)
    err = map(1:4) do s
        res = fit_model(dmp, SAEM(; progress = false); rng = Xoshiro(s), theta_0_untransformed = θ0, store_eb_modes = false, constants_re = (; η = Dict(i => 0.0 for i in 101:150)))
        log(NoLimits.get_params(res; scale = :untransformed).ω / ω̂)
    end
    @test sqrt(mean(abs2, err)) < 0.25

    # A * η with a log-normal η: the shift acts on log A and log η. ȳ_i = exp(ω z_i) with small σ.
    ml_dm = DataModel(
        @Model(
            begin
                @covariates begin
                    t = Covariate()
                end
                @fixedEffects begin
                    A = RealNumber(1.0, scale = :log)
                    ω = RealNumber(0.5, scale = :log)
                    σ = RealNumber(0.3, scale = :log)
                end
                @randomEffects begin
                    η = RandomEffect(LogNormal(0.0, ω); column = :ID)
                end
                @formulas begin
                    y ~ Normal(A * η, σ)
                end
            end
        ), DataFrame(ID = repeat(1:40, inner = 4), t = repeat(0.0:3.0, 40), y = vec([3 * exp(0.4 * v) + e for e in (0.02, -0.02, 0.01, -0.01), v in z[2:2:80] .- mean(z[2:2:80])])); primary_id = :ID, time_col = :t
    )
    err = map(1:4) do s
        res = fit_model(ml_dm, SAEM(; progress = false); rng = Xoshiro(s), store_eb_modes = false)
        log(NoLimits.get_params(res; scale = :untransformed).A / 3)
    end
    @test maximum(abs, err) < 0.01     # SE 0.06
    pairs_ln = NoLimits._saem_detect_centering_pairs(ml_dm, [:A, :ω, :σ]; lognormal = true)
    _, bis, cc = NoLimits.build_re_batch_infos(ml_dm, NamedTuple())
    llc = NoLimits.build_ll_cache(ml_dm)
    ch = [[[exp(0.1i)]] for i in eachindex(bis)]
    mom(ch) = (l = [log(c[1][1]) for c in ch]; (; mean = [mean(l)], second = fill(mean(abs2, l), 1, 1)))
    θA = start(ml_dm)
    θn, st = NoLimits._saem_center!(
        pairs_ln, θA, ml_dm, bis, [copy(c[1]) for c in ch], ch, [Any[nothing] for _ in bis],
        NoLimits._init_saem_sample_store(1, 0.0, 1, bis), cc, llc, [:η], 1, 0.5, (; re = (; η = mom(ch)))
    )
    @test θn.A * ch[3][1][1] ≈ θA.A * exp(0.3) && θn.A > θA.A
    @test st.re.η.mean ≈ mom(ch).mean && st.re.η.second ≈ mom(ch).second
    # b_current aliases chain 1 after sampling: every chain moves once
    bc = [[1.0], [1.0]]
    NoLimits._saem_map_b!((x, _) -> x - 1, [1], 1, bis[1], [bc[1]], [bc], [Any[nothing, nothing]], (; snaps = ()), [:η])
    @test bc[1] == bc[2] == [0.0]

    # No parameter scales this SD, so ω can stay at a low start value; such a fit must not count as converged
    nostep = @Model fx_re_model() begin
        @randomEffects begin
            η = RandomEffect(Normal(0.0, sqrt(ω^2 + 1.0e-4)); column = :ID)
        end
    end
    dmn = DataModel(nostep, df; primary_id = :ID, time_col = :t)
    @test !any(1:8) do s
        res = fit_model(dmn, SAEM(; progress = false); rng = Xoshiro(s), theta_0_untransformed = start(dmn; a = 0.8, ω = 0.03, σ = 0.4), store_eb_modes = false)
        NoLimits.get_converged(res) && NoLimits.get_params(res; scale = :untransformed).ω < 0.15
    end

    # κ is annealed to the fixed slope b = 0.5; its mean moves with its draws
    an = @Model begin
        @covariates begin
            t = Covariate()
        end
        @fixedEffects begin
            a = RealNumber(0.8)
            b = RealNumber(0.1)
            ω = RealNumber(0.1, scale = :log)
            σ = RealNumber(0.4, scale = :log)
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
            κ = RandomEffect(Normal(b, 0.3); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + κ * t, σ)
        end
    end
    dfa = copy(df)
    # two orders of the residuals, so that they do not carry a slope
    dfa.y = [0.5 * r.t + (isodd(r.ID) ? r.y : df.y[r.t == 0 ? i + 1 : i - 1]) for (i, r) in enumerate(eachrow(df))]
    dma = DataModel(an, dfa; primary_id = :ID, time_col = :t)
    err = map(1:4) do s
        res = fit_model(dma, SAEM(; progress = false, anneal_to_fixed = (:κ,)); rng = Xoshiro(s), store_eb_modes = false)
        NoLimits.get_params(res; scale = :untransformed).b - 0.5
    end
    @test sqrt(mean(abs2, err)) < 0.06     # SE 0.085

    # Score of the joint step (scale of η, shift of b with κ) against finite differences
    θa = start(dma)
    terms = NoLimits._saem_scale_terms(dma, θa, NoLimits._saem_re_family_map(dma), [:a, :b, :ω, :σ]; anneal_sds = (; κ = 0.3))
    @test sort([(t.re, t.target, t.shift) for t in terms]) == [(:η, :ω, 0.0), (:κ, :b, 0.3)]
    _, bis, cc = NoLimits.build_re_batch_infos(dma, NamedTuple())
    llc = NoLimits.build_ll_cache(dma)
    sc = NoLimits._saem_scale_init(dma, terms, bis, [:η, :κ])
    w, b = sc.work[1], [1.1, 0.2]
    NoLimits._saem_scale_score!(w, sc, dma, dma, bis[1], θa, NoLimits._saem_scale_ctx(sc, dma, θa, llc)..., [b], cc, llc)
    function lik(u)
        x = [θa.a + exp(u[findfirst(t -> t.re === :η, terms)]) * (b[1] - θa.a), b[2] + 0.3 * u[findfirst(t -> t.re === :κ, terms)]]
        r = dfa[dfa.ID .== only(NoLimits.get_batch_individuals(bis[1])), :]
        return sum(logpdf.(Normal.(x[1] .+ x[2] .* r.t, θa.σ), r.y))
    end
    h = 1.0e-5
    @test w.g ≈ [(lik([h, 0]) - lik([-h, 0])) / 2h, (lik([0, h]) - lik([0, -h])) / 2h] rtol = 1.0e-6

    # η and κ of an individual form one block of SaemixMH (#637). Kernel 1 and kernel 3 alone
    # each sample the exact Gaussian posterior, correlation -0.57 included.
    θb = start(dma; ω = 0.5, σ = 0.2)
    ra = dfa[dfa.ID .== only(NoLimits.get_batch_individuals(bis[1])), :]
    X = [ones(nrow(ra)) ra.t]
    P = Diagonal([1 / θb.ω^2, 1 / 0.3^2]) + X' * X / θb.σ^2
    for sampler in (SaemixMH(n_kern2 = 0, n_kern3 = 0), SaemixMH(n_kern1 = 0, n_kern2 = 0))
        s, st, _ = NoLimits._mcem_sample_batch(dma, bis[1], θb, cc, llc, sampler, (n_samples = 100_000,), Xoshiro(1), [:η, :κ], true, nothing)
        @test [blk.levels for blk in st.blocks] == [[1, 2]] && all(st.in_block)
        @test vec(mean(s; dims = 2)) ≈ P \ ([θb.a / θb.ω^2, θb.b / 0.3^2] + X' * ra.y / θb.σ^2) atol = 0.01
        @test cov(s') ≈ inv(P) rtol = 0.08
    end
end
