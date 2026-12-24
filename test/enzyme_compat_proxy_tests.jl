using Test
using NoLimits
using DataFrames
using Distributions
using ComponentArrays
using ForwardDiff
using Random
using LinearAlgebra
using Lux
using OrdinaryDiffEq
import Optimisers

# ─────────────────────────────────────────────────────────────────────────────
# Enzyme-compatibility PROXY tests (no Enzyme dependency, fast).
#
# Enzyme.jl support rests on structural invariants of the code (established
# 2026-06-06/07): concrete containers, Restructure-free positional parameter
# rebuilds, axes-equipped transforms, flat-vector ODE solve parameters with
# options baked into the problem, and index-based solution access. Breaking any
# of these would NOT fail the numerical test suite but would silently re-break
# Enzyme. These tests pin the invariants and the numerical equivalence of each
# Enzyme-motivated rewrite, so regressions are flagged without paying for
# Enzyme compiles. Real Enzyme gradients: opt-in smoke gate at the end of this file.
# ─────────────────────────────────────────────────────────────────────────────

const _NL432_MU = 0.0
_nl432_shift(x) = x

# GlobalRefs stored in a model hold a `Core.Binding`, which Enzyme's `make_zero` cannot copy.
_nl432_has_globalref(x::GlobalRef, seen) = true
function _nl432_has_globalref(x, seen)
    (x isa Union{Module, DataType, Symbol, String} || isbits(x)) && return false
    ismutable(x) && (x in seen ? (return false) : push!(seen, x))
    x isa Expr && return any(a -> _nl432_has_globalref(a, seen), x.args)
    x isa AbstractArray && !isbitstype(eltype(x)) &&
        return any(i -> isassigned(x, i) && _nl432_has_globalref(x[i], seen), eachindex(x))
    return any(f -> isdefined(x, f) && _nl432_has_globalref(getfield(x, f), seen), fieldnames(typeof(x)))
end

@testset "individuals container is concrete (reverse-mode getfield)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.3)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end
        @randomEffects begin
            η = RandomEffect(Normal(_NL432_MU, 1.0); column = :ID)
        end
        @formulas begin
            y ~ Normal(_nl432_shift(a) + x.Age + η, σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:3, inner = 2), t = repeat([0.0, 1.0], outer = 3),
        Age = repeat([0.3, -0.2, 0.1], inner = 2), y = randn(Xoshiro(1), 6)
    )
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test isconcretetype(eltype(dm.individuals))
    # #432: references, so indexing never copies a mixed pointer/bits struct to the stack
    @test ismutabletype(eltype(dm.individuals))
    # #432: caller-module globals are emitted as `getglobal` calls, not GlobalRefs
    @test !_nl432_has_globalref(dm, Base.IdSet{Any}())
    @test NoLimits.loglikelihood(dm, get_θ0_untransformed(model.fixed.fixed), [ComponentArray(η = 0.1) for _ in 1:3]) isa Float64
end

@testset "reverse-mode adtype evaluates the no-RE objective serially (#432)" begin
    ser, thr = NoLimits.EnsembleSerial(), NoLimits.EnsembleThreads()
    @test NoLimits._ad_serialization(NoLimits.Optimization.AutoEnzyme(), thr) === ser
    @test NoLimits._ad_serialization(NoLimits.Optimization.AutoForwardDiff(), thr) === thr
    @test NoLimits._ad_serialization(NoLimits.Optimization.AutoFiniteDiff(), thr) === thr
end

@testset "transforms carry output axes; stable path ≡ legacy path" begin
    fe = @fixedEffects begin
        a = RealNumber(0.5)
        b = RealNumber(0.2, scale = :log, lower = 1.0e-12, upper = Inf)
        c = RealNumber(0.3, scale = :logit, lower = 0.0, upper = 1.0)
        v = RealVector(
            [0.4, 2.0], scale = [:identity, :log],
            lower = [-Inf, 1.0e-12], upper = [Inf, Inf]
        )
        Ω = RealPSDMatrix([1.0 0.2; 0.2 1.0], scale = :cholesky)
        E = RealPSDMatrix([1.5 0.1; 0.1 0.8], scale = :expm)
        G = RealLiePSDMatrix([1.5 0.1; 0.1 0.8])
        p = ProbabilityVector([0.2, 0.3, 0.5])
        P = DiscreteTransitionMatrix([0.9 0.1; 0.2 0.8])
    end
    tf = get_transform(fe)
    itf = get_inverse_transform(fe)
    # axes-equipped (type-stable assembly path — required for Enzyme)
    @test tf.out_axes isa Tuple
    @test itf.out_axes isa Tuple
    # exact equivalence with the legacy dynamic path
    tf0 = ForwardTransform(tf.names, tf.specs)
    itf0 = InverseTransform(itf.names, itf.specs)
    θu = get_θ0_untransformed(fe)
    θt = tf(θu)
    @test collect(θt) == collect(tf0(θu))
    @test getaxes(θt) == getaxes(tf0(θu))
    @test collect(itf(θt)) == collect(itf0(θt))
    g_new = ForwardDiff.gradient(
        v -> sum(abs2, collect(itf(ComponentArray(v, getaxes(θt))))), collect(θt)
    )
    g_old = ForwardDiff.gradient(
        v -> sum(abs2, collect(itf0(ComponentArray(v, getaxes(θt))))), collect(θt)
    )
    @test isapprox(g_new, g_old; rtol = 1.0e-12)
end

@testset "SoftTree: positional flat rebuild ≡ Restructure; BLAS-free eval ≡ reference" begin
    tree = SoftTree(2, 2, 1)
    p0 = init_params(tree, Xoshiro(0))
    flat, recon = destructure_params(p0)
    p_pos = NoLimits.softtree_params_from_flat(flat, tree)
    p_ref = recon(flat)
    @test p_pos.node_weights == p_ref.node_weights
    @test p_pos.node_biases == p_ref.node_biases
    @test p_pos.leaf_values == p_ref.leaf_values
    # round-trip pins the flat layout
    @test destructure_params(p_pos)[1] == flat
    # BLAS-free eval matches the dot/matvec reference
    x = [0.3, -0.2]
    y_ref = let params = p0
        probs = [1.0]
        for level in 0:1
            idx = (2^level):(2^(level + 1) - 1)
            pv = [
                1 / (
                        1 +
                        exp(-(dot(view(params.node_weights, i, :), x) + params.node_biases[i]))
                    )
                    for i in idx
            ]
            probs = vcat(probs .* pv, probs .* (1 .- pv))
        end
        params.leaf_values * probs
    end
    @test isapprox(tree(x, p0), y_ref; rtol = 1.0e-14)
end

@testset "NN model_fun: CA-axes rebuild ≡ Restructure path" begin
    chain = Chain(Dense(2, 4, tanh), Dense(4, 1))
    fe = @fixedEffects begin
        σ = RealNumber(0.4)
        ζ = NNParameters(chain; function_name = :NN1, seed = 1)
    end
    mf = get_model_funs(fe)
    θ0 = get_θ0_untransformed(fe)
    ζp = NoLimits.get_params(fe).ζ
    xin = [0.3, -0.2]
    st0 = Lux.initialstates(Xoshiro(0), chain)
    nn_direct = first(Lux.apply(chain, xin, ζp.reconstructor(collect(θ0.ζ)), st0))
    @test isapprox(mf.NN1(xin, collect(θ0.ζ)), nn_direct; rtol = 1.0e-6)
    g = ForwardDiff.gradient(v -> mf.NN1(xin, v)[1], collect(θ0.ζ))
    @test all(isfinite, g)

    # #402: the forward pass infers a concrete type (an `Any` output breaks Enzyme reverse),
    # also for nested containers such as a BranchLayer with attention pooling.
    attn(t) = dropdims(sum(t[1] .* Lux.softmax(t[2]; dims = (1, 2)); dims = (1, 2)); dims = (1, 2))
    conv = Chain(Conv((1, 1), 3 => 4, tanh), WrappedFunction(x -> dropdims(sum(x; dims = (1, 2)); dims = (1, 2))), Dense(4 => 2))
    branch = Chain(
        BranchLayer(Conv((1, 1), 3 => 4, tanh), Chain(Conv((1, 1), 3 => 4, tanh), Conv((1, 1), 4 => 1))),
        WrappedFunction(attn), Dense(4 => 2; use_bias = false)
    )
    F = randn(Xoshiro(1), 4, 4, 3, 2)
    for (c, x) in ((chain, xin), (conv, F), (branch, F))
        nl = NNParameters(c; function_name = :H, seed = 1)
        h = NoLimits._nn_model_fun(c, nl, Float64)
        y = @inferred h(x, nl.value)
        yref = first(Lux.apply(c, x isa AbstractVector ? reshape(x, :, 1) : x, nl.reconstructor(nl.value), Lux.initialstates(Xoshiro(0), c)))
        @test vec(y) ≈ vec(yref)
        θd = ForwardDiff.Dual{Nothing}.(nl.value, 1.0)
        @test (@inferred h(x, θd)) isa AbstractArray{<:ForwardDiff.Dual}
        @test (@inferred h(ForwardDiff.Dual{Nothing}.(x, 1.0), nl.value)) isa AbstractArray{<:ForwardDiff.Dual}
    end

    # #403: stateful layers are frozen in test mode, with one warning at construction.
    xs = [0.1, 0.2, 0.3]
    plain = Chain(Dense(3 => 8, tanh), Dense(8 => 1))
    drop = Chain(Dense(3 => 8, tanh), Dropout(0.5), Dense(8 => 1))
    nlp = NNParameters(plain; function_name = :H, seed = 1)
    nld = @test_logs (:warn, r"Dropout") NNParameters(drop; function_name = :H, seed = 1)
    hd = @test_logs NoLimits._nn_model_fun(drop, nld, Float64)
    @test hd(xs, nld.value) == hd(xs, nld.value)
    fed = @test_logs (:warn, r"ζd.*Dropout") @fixedEffects begin
        ζd = NNParameters(drop; function_name = :ND, seed = 1)
    end
    @test_logs get_model_funs(fed)
    @test hd(xs, nld.value) ≈ NoLimits._nn_model_fun(plain, nlp, Float64)(xs, nlp.value)
    bn = Chain(Dense(3 => 8, tanh), BatchNorm(8), Dense(8 => 1))
    nlb = @test_logs (:warn, r"BatchNorm") NNParameters(bn; function_name = :H, seed = 1)
    hb = NoLimits._nn_model_fun(bn, nlb, Float64)
    @test all(isfinite, @inferred hb(xs, nlb.value))
    @test all(isfinite, ForwardDiff.gradient(v -> sum(hb(xs, v)), nlb.value))
end

@testset "NPF: positional planar rebuild round-trips; base dist structure preserved" begin
    p = NPFParameter(1, 2; seed = 1)
    chain = NoLimits._planar_chain_from_flat(p.value, p.n_input)
    @test Optimisers.destructure(chain)[1] == p.value
    q0 = MvNormal(zeros(1), I)
    d = NormalizingPlanarFlow(p.value, p.reconstructor, q0)
    @test isfinite(logpdf(d, [0.3]))
    # densifying ScalMat → PDMat would route MvNormal logpdf through LAPACK trtrs,
    # which Enzyme forward cannot handle under runtime activity
    q64 = NoLimits._adapt_base_dist(MvNormal(zeros(2), I), Float64)
    @test q64.Σ isa Distributions.PDMats.ScalMat
end

@testset "ODE solve params: flat Vector via DERHSFlat; options baked into prob.kwargs" begin
    model = @Model begin
        @fixedEffects begin
            k = RealNumber(0.8, scale = :log)
            a = RealNumber(1.2)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -k * x1
        end
        @initialDE begin
            x1 = a
        end
        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end
    df = DataFrame(
        ID = repeat(1:2, inner = 3), t = repeat([0.0, 0.5, 1.0], outer = 2),
        y = abs.(randn(Xoshiro(1), 6)) .+ 0.5
    )
    # This test inspects the numerical DERHSFlat solve template; the model is linear
    # so force the numerical path (closed_form defaults to :auto and would bypass it).
    model = set_solver_config(model; closed_form = :off)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    # #432: the @initialDE builder used to store a GlobalRef
    @test !_nl432_has_globalref(dm, Base.IdSet{Any}())
    θu = get_θ0_untransformed(dm.model.fixed.fixed)
    # fitting-path cache (force_saveat=true, as in _fit_no_re/laplace): saveat baked
    cache = NoLimits.build_ll_cache(dm; force_saveat = true)
    ll = NoLimits.loglikelihood(
        dm, θu, ComponentArray(); cache = cache,
        serialization = NoLimits.EnsembleSerial()
    )
    @test isfinite(ll)
    prob = cache.prob_templates[1]
    @test prob.f.f isa NoLimits.DERHSFlat
    @test prob.p isa Vector{Float64}
    kw = keys(prob.kwargs)
    @test :saveat in kw
    @test :save_everystep in kw
    @test :dense in kw
    # dense fallback branch: plain cache for this model has no saveat → dense=true baked
    cache_d = NoLimits.build_ll_cache(dm)
    NoLimits.loglikelihood(
        dm, θu, ComponentArray(); cache = cache_d,
        serialization = NoLimits.EnsembleSerial()
    )
    prob_d = cache_d.prob_templates[1]
    @test keys(prob_d.kwargs) == (:dense, :tstops, :maxiters)
    # dense solves also step onto the observation times (states read at saved points)
    @test prob_d.kwargs[:tstops] == [0.5, 1.0]
    @test prob_d.kwargs[:dense] === true
    # FD gradient through the flat-p path stays finite and matches finite reality
    axs = getaxes(θu)
    g = ForwardDiff.gradient(
        v -> NoLimits.loglikelihood(
            dm, ComponentArray(v, axs), ComponentArray();
            cache = cache, serialization = NoLimits.EnsembleSerial()
        ),
        collect(θu)
    )
    @test all(isfinite, g)
end

@testset "_de_state_at: exact-time index access (no interpolation at saved points)" begin
    decay!(du, u, p, t) = (du[1] = -p[1] * u[1]; nothing)
    ts = [0.0, 0.5, 1.0]
    sol = solve(
        ODEProblem(decay!, [1.0], (0.0, 1.0), [0.8]), Tsit5();
        saveat = ts, abstol = 1.0e-10, reltol = 1.0e-10
    )
    @test NoLimits._de_state_at(sol, 1, 0.5) == sol.u[2][1]
    @test NoLimits._de_state_at(sol, 1, 0.0) == sol.u[1][1]
    # off-grid falls back to interpolation
    @test isapprox(NoLimits._de_state_at(sol, 1, 0.25), sol(0.25; idxs = 1); rtol = 1.0e-12)
    # A dual time at the start with a negative partial (`x(t - τ)` at t - τ = t0) is valid.
    yd = NoLimits._de_state_at(sol, 1, ForwardDiff.Dual(0.0, -1.0))
    @test ForwardDiff.value(yd) ≈ sol.u[1][1] rtol = 1.0e-12
    @test ForwardDiff.partials(yd)[1] ≈ -sol(0.0, Val{1}; idxs = 1) rtol = 1.0e-8
    @test_throws DomainError NoLimits._de_state_at(sol, 1, ForwardDiff.Dual(-1.0e-3, -1.0))
    # Past the end the interpolant would extrapolate (#533). Formula times known at
    # DataModel construction are clamped into the span instead (#512).
    @test_throws DomainError NoLimits._de_state_at(sol, 1, 1.0 + 1.0e-3)
    acc = NoLimits.DEStateAccessor(sol, 1)
    @test NoLimits._de_query_clamped(acc, -0.5) == sol.u[1][1]
    @test NoLimits._de_query_clamped(acc, 2.0) == sol.u[3][1]
    @test NoLimits._de_query_clamped(acc, 0.5) == sol.u[2][1]
    # A dual time on an event time (saved before and after the jump) reads the pre-event
    # state like a Float64 time, whatever the sign of its partials (#568).
    jump = DiscreteCallback((u, t, integ) -> t == 0.5, integ -> (integ.u[1] += 2.0))
    solj = solve(
        ODEProblem(decay!, [1.0], (0.0, 1.0), [0.8]), Tsit5();
        callback = jump, tstops = [0.5], abstol = 1.0e-10, reltol = 1.0e-10
    )
    pre = NoLimits._de_state_at(solj, 1, 0.5)
    @test pre ≈ exp(-0.4) rtol = 1.0e-8
    for s in (1.0, -1.0)
        yj = NoLimits._de_state_at(solj, 1, ForwardDiff.Dual(0.5, s))
        @test ForwardDiff.value(yj) ≈ pre rtol = 1.0e-12
        @test ForwardDiff.partials(yj)[1] ≈ -0.8 * pre * s rtol = 1.0e-7
        @test NoLimits._de_state_at(solj, 1:1, ForwardDiff.Dual(0.5, s)) == [yj]
    end
    # nested duals (second derivatives) stay on the pre-event interval too
    y2 = NoLimits._de_state_at(solj, 1, ForwardDiff.Dual(ForwardDiff.Dual(0.5, 1.0), 1.0))
    @test ForwardDiff.partials(ForwardDiff.partials(y2)[1])[1] ≈ 0.64 * pre rtol = 1.0e-5

    # A parameter time `x1(t - τ)` before the start (#567): DomainError where an outcome
    # that uses it (here `z`, through `lagged`) is scored, the clamp where none is. Rows
    # without the DataModel's scored flags (dense grids) count as scored.
    fl = @formulas begin
        lagged = x1(t - τ)
        y ~ Normal(x1(t), σ)
        z ~ Normal(lagged, σ)
    end
    (_, f_obs, _, _) = get_formulas_builders(fl; fixed_names = [:τ, :σ], state_names = [:x1])
    ctx = (;
        fixed_effects = (τ = 0.5, σ = 0.1), random_effects = NamedTuple(), prede = NamedTuple(),
        helpers = NamedTuple(), model_funs = NamedTuple(),
    )
    row(y, z) = NamedTuple{(:t, NoLimits._SCORED_KEY)}((0.25, (y = y, z = z)))
    accs = (x1 = acc,)
    @test mean(f_obs(ctx, accs, NamedTuple(), row(true, false)).z) == sol.u[1][1]
    @test_throws DomainError f_obs(ctx, accs, NamedTuple(), row(false, true))
    @test_throws DomainError f_obs(ctx, accs, NamedTuple(), (t = 0.25,))
    @test mean(f_obs(ctx, accs, NamedTuple(), merge(row(false, true), (t = 0.75,))).z) ≈
        sol(0.25; idxs = 1) rtol = 1.0e-12
end

@testset "reverse-mode Laplace scalar: one pass per random effect (#709, #737)" begin
    dm = fx_mvn_dm()
    θ = NoLimits.get_params(dm; scale = :untransformed)
    _, infos, cc = NoLimits._build_re_batch_infos(dm, NamedTuple())
    info = infos[argmax([NoLimits.get_n_b(i) for i in infos])]
    nb = NoLimits.get_n_b(info)
    @test nb >= 3
    llc = NoLimits.build_ll_cache(dm)
    b = collect(range(-0.3, 0.4; length = nb))
    C = [sin(i + 2j) for i in 1:nb, j in 1:nb]
    u = collect(range(-0.2, 0.3; length = nb))
    lf = NoLimits._laplace_logf_batch(dm, info, θ, b, cc, llc)
    for lp in (NoLimits._re_prior_logf_batch, NoLimits._laplace_logf_batch)
        calls = Ref(0)
        counted(args...) = (calls[] += eltype(args[4]) <: ForwardDiff.Dual; lp(args...))
        H = ForwardDiff.hessian(bb -> lp(dm, info, θ, bb, cc, llc), b)
        gb = ForwardDiff.gradient(bb -> lp(dm, info, θ, bb, cc, llc), b)
        for f in (lp, counted)
            v = NoLimits._laplace_rev_scalar(collect(θ), θ, collect(eachindex(θ)), dm, info, b, cc, llc, C, u, f)
            @test v ≈ lf + tr(C' * H * C) / 2 - dot(u, gb) / 2 rtol = 1.0e-10
        end
        @test calls[] == nb
    end
end

@testset "_logpdf_re_static ≡ dynamic logpdf dispatch" begin
    dists = (b = Normal(0.0, 0.7), m = MvNormal(zeros(2), I))
    @test NoLimits._logpdf_re_static(dists, :b, 0.3, Float64) == logpdf(dists.b, 0.3)
    @test NoLimits._logpdf_re_static(dists, :m, [0.1, -0.2], Float64) ==
        logpdf(dists.m, [0.1, -0.2])
    @test_throws ArgumentError NoLimits._logpdf_re_static(dists, :nope, 0.0, Float64)
end

@testset "outcomes of different types: static column loop (no per-row allocation)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            b = RealNumber(0.3)
            c = RealNumber(0.1)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + b * t, σ)
            z ~ Poisson(exp(c + b * t))
        end
    end
    function mixed_dm(m)
        rng = Xoshiro(3)
        n = 3 * m
        DataModel(
            model,
            DataFrame(
                ID = repeat(1:3, inner = m), t = repeat(range(0.0, 1.0; length = m), 3),
                y = randn(rng, n), z = rand(rng, 0:4, n)
            );
            primary_id = :ID, time_col = :t
        )
    end
    θ = get_θ0_untransformed(model.fixed.fixed)
    dm_s, dm_l = mixed_dm(6), mixed_dm(24)
    c_s, c_l = NoLimits.build_ll_cache(dm_s), NoLimits.build_ll_cache(dm_l)
    ser = NoLimits.EnsembleSerial()
    ll(dm, c) = NoLimits.loglikelihood(dm, θ, ComponentArray(); cache = c, serialization = ser)
    ll(dm_s, c_s), ll(dm_l, c_l)
    a_s, a_l = (@allocated ll(dm_s, c_s)), (@allocated ll(dm_l, c_l))
    # 54 more rows; a runtime column Symbol boxed every Normal/Poisson logpdf (~224 B per row)
    @test a_l - a_s < 1000
    @test isfinite(ll(dm_l, c_l))
end


# ─────────────────────────────────────────────────────────────────────────────
# Opt-in Enzyme smoke tests: REAL Enzyme gradients on the cheapest validated
# configuration (non-ODE joint logf w.r.t. the RE vector, forward + reverse),
# checked against ForwardDiff (which is finite-difference-certified for these
# objectives). Costs a few minutes of Enzyme JIT, so they only run when all of:
#
#   * ENV["NOLIMITS_TEST_ENZYME"] == "true"   (explicit opt-in)
#   * VERSION >= v"1.12.5"                    (earlier 1.12.x has a compiler bug
#                                              that breaks Enzyme reverse mode)
#   * Enzyme is available in the active environment (it is NOT a NoLimits dep)
#
# Otherwise this file records a single passing skip marker. Note: the smoke run
# sets the PROCESS-GLOBAL `Enzyme.API.strictAliasing!(false)` (required for
# NoLimits paths), so keep it last in a shard or run it standalone:
#   NOLIMITS_TEST_ENZYME=true julia +1.12.6 --project=<env-with-enzyme> test/enzyme_compat_proxy_tests.jl
# ─────────────────────────────────────────────────────────────────────────────

const _ENZ_REQUESTED = get(ENV, "NOLIMITS_TEST_ENZYME", "false") == "true"
const _ENZ_JULIA_OK = VERSION >= v"1.12.5"
const _ENZ_AVAILABLE = Base.find_package("Enzyme") !== nothing

if _ENZ_REQUESTED && _ENZ_JULIA_OK && _ENZ_AVAILABLE
    include("enzyme_smoke_impl.jl")
else
    @info "Skipping Enzyme smoke tests (set NOLIMITS_TEST_ENZYME=true on Julia ≥ 1.12.5 with Enzyme installed to enable)" _ENZ_REQUESTED _ENZ_JULIA_OK _ENZ_AVAILABLE
    @testset "Enzyme smoke tests (skipped)" begin
        @test true
    end
end
