# `MCMC(; sampler = :bayesvem)` for models with random effects: NUTS that starts from a BayesVEM fit and moves in its coordinates.
#
# z: free fixed effects on the transformed scale; b_k: random effects of batch k (standardized for
# non-Gaussian distributions). NUTS moves u = (u_0, u_1, ..., u_K):
#     z = w_0 + C_0 u_0,   x_k = w_k + C_k u_k + B_k u_0   (`_FitMap`, fixed while draws are kept),
#     b_k = m_k(z) + K_k(z)⁻ᵀ x_k,
# with mean m_k(z) and precision K_k K_k' of q(b_k | z) of the fit (`_bv_cond`): the random-effect
# distribution at z times a Gaussian factor for the data. The density of u is the joint posterior
# times the Jacobian of this map, so the draws follow the exact posterior whatever the fit; a poor
# fit only costs time. A gradient costs O(number of individuals).
const AHMC = Turing.Inference.AHMC
const MCMCDiagnosticTools = MCMCChains.MCMCDiagnosticTools

struct _FitMap
    ranges::Vector{UnitRange{Int}}    # of z, x_1, ..., x_K
    w::Vector{Float64}
    C::Vector{Matrix{Float64}}        # lower triangular
    B::Matrix{Float64}                # B_1, ..., B_K below each other
end

# Log density of y = (z, x_1, ..., x_K) and its gradient; one per chain, lc is its likelihood cache.
struct _FitDensity{PB, Q, LC, O, L}
    pb::PB
    q::Q
    lc::LC
    ranges::Vector{UnitRange{Int}}    # x_k in y
    groups::Vector{Any}               # (Val(n), batches with n random effects)
    outcome::O                        # nothing for non-Gaussian random effects
    lay::L
    at::Vector{Vector{Int}}           # b_k in the vector of all levels (`lay`)
    configs::Dict{Int, Any}
end

# Batches with up to 8 random effects are computed on the stack; Val(0) stands for all others.
_fit_array(::Val{0}, a::AbstractVector) = a
_fit_array(::Val{0}, A::AbstractMatrix) = A
_fit_array(::Val{n}, a::AbstractVector) where {n} = SVector{n, Float64}(a)
_fit_array(::Val{n}, A::AbstractMatrix) where {n} = SMatrix{n, n, Float64}(A)
_fit_eye(::Val{0}, n) = Matrix(1.0I, n, n)
_fit_eye(::Val{n}, _) where {n} = SMatrix{n, n, Float64}(I)
_fit_mul(::Val{0}, G, δ) = G * δ
_fit_mul(::Val{n}, G, δ) where {n} = SVector{n, Float64}(ntuple(i -> dot(view(G, i, :), δ), Val(n)))
# W + W' for W = lower triangle of x e' with half its diagonal
_fit_sweep(x, e) = [x[max(i, l)] * e[min(i, l)] for i in eachindex(x), l in eachindex(x)]
_fit_sweep(x::SVector{n}, e) where {n} =
    SMatrix{n, n, Float64}(ntuple(j -> (l = (j - 1) ÷ n + 1; i = j - n * (l - 1); x[max(i, l)] * e[min(i, l)]), Val(n * n)))

# log p(y_k, b | z) + log|∂b/∂x| of batch k. The gradient in x goes to S.g, those in z, in the natural
# fixed effects and in the prior of its class (as rows of `pr.J`) are added to S.gz, S.gθ and S.gp:
# reverse sweep of b = Q⁻¹ν + K⁻ᵀx, Q = P + aΛ = K K', ν = P (μ - m) + a (h + G δ), as in `_bv_batch`.
function _fit_batch!(S, f::_FitDensity, k::Int, y, N::Val)
    pb, q, s, pr, a = f.pb, f.q, f.q.sites[k], S.priors[f.pb.cls[k]], S.a
    n = length(s.m)
    x, P, Λ, μ = _fit_array(N, view(y, f.ranges[k])), _fit_array(N, pr.P), _fit_array(N, s.Λ), _fit_array(N, pr.μ) - _fit_array(N, s.m)
    F = cholesky(Symmetric(P + a * Λ); check = false)
    issuccess(F) || return -Inf
    Ki, ld = F.L \ _fit_eye(N, n), logdet(F) / 2
    C = Ki' * Ki
    kv = _fit_array(N, s.h) + _fit_mul(N, s.G, S.δ)
    m = C * (P * μ + a * kv)                # m and b relative to s.m
    b = m + Ki' * x
    ℓ = _fit_likelihood!(S, f, k, _fit_array(N, s.m) + b)
    isfinite(ℓ) || return -Inf
    r = b - μ
    Pr = P * r
    e = Ki * (_fit_array(N, S.gb) - Pr)
    S.g[f.ranges[k]] .= e
    νb = Ki' * e
    Qb = -(C + Ki' * _fit_sweep(x, e) * Ki + νb * m' + m * νb') / 2
    ab = dot(νb, kv) + dot(Qb, Λ)
    for (j, i) in enumerate(q.o)
        S.gz[i] += a * (ab * q.c[j] + dot(view(s.G, :, j), νb)) / q.so[j]
    end
    gp = S.gp[pb.cls[k]]
    @views gp[1:n] .+= P * νb + Pr
    @views gp[(n + 1):(n + n^2)] .+= vec(Qb + νb * μ' - r * r' / 2)
    gp[end] += 1
    return ℓ + pr.hld - dot(r, Pr) / 2 - ld
end

# Log-likelihood of batch k at b; its gradient in b goes to S.gb
function _fit_likelihood!(S, f::_FitDensity, k::Int, b)
    pb, at = f.pb, f.at[k]
    inds = get_inds(pb.infos[k])
    resize!(S.gb, length(b))
    if f.outcome === nothing
        v = vcat(view(S.z, pb.o), b)
        cfg = get!(f.configs, length(v)) do
            ForwardDiff.GradientConfig(nothing, v, NoLimits._hess_chunk(length(v), 16), NoLimits._nl_tag(NoLimits._TagLogfB(), v))
        end
        ℓ, g = _fit_gradient(NoLimits._BVLik(pb, pb.infos[k], pb.o, S.z, f.lc), v, cfg)
        S.gz[pb.o] .+= view(g, eachindex(pb.o))
        S.gb .= view(g, (length(pb.o) + 1):length(g))
        return all(isfinite, g) ? ℓ : -Inf
    end
    S.b[at] .= b
    S.gl[at] .= 0
    ℓ, no = 0.0, length(S.θo)
    for i in inds
        ℓi, g = _mcmc_outcome!(f.outcome, f.configs, S.θo, S.b, f.lay.pos[i], i)
        (isfinite(ℓi) && all(isfinite, g)) || return -Inf
        ℓ += ℓi
        S.gθ .+= view(g, 1:no)
        for (j, l) in enumerate(f.lay.pos[i])
            S.gl[l] += g[no + j]
        end
    end
    S.gb .= view(S.gl, at)
    return ℓ
end
function _fit_gradient(h, v, cfg)
    res = ForwardDiff.DiffResults.GradientResult(v)
    ForwardDiff.gradient!(res, h, v, cfg, Val(false))
    return ForwardDiff.DiffResults.value(res)::Float64, ForwardDiff.DiffResults.gradient(res)::Vector{Float64}
end

function _fit_group!(S, f::_FitDensity, ks, y, N::Val)
    v = 0.0
    for k in ks
        v += _fit_batch!(S, f, k, y, N)
        isfinite(v) || return -Inf
    end
    return v
end

function (f::_FitDensity)(y::Vector{Float64})
    pb, q, z = f.pb, f.q, y[1:f.pb.p]
    reject = (-Inf, zeros(length(y)))
    all(isfinite, y) || return reject
    v, gz = _fit_gradient(z -> pb.glob(z, f.lc), z, ForwardDiff.GradientConfig(nothing, z))
    isfinite(v) || return reject
    priors = [NoLimits._bv_prior(pb, k, z, f.lc, true) for k in pb.reps]
    all(pr -> isfinite(pr.hld), priors) || return reject
    δ = (z[q.o] .- q.z0) ./ q.so
    o = f.outcome === nothing ? Int[] : f.outcome.o
    θo = Float64[]
    if f.outcome !== nothing
        copyto!(f.outcome.θ, pb.θu_of(z))
        append!(θo, view(f.outcome.θ, o))
    end
    S = (;
        z, δ, a = exp(dot(q.c, δ)), priors, θo, b = vcat(zeros(f.lay.n - length(f.lay.fixed)), f.lay.fixed),
        g = zeros(length(y)), gz, gθ = zeros(length(o)), gp = [zeros(size(pr.J, 1)) for pr in priors], gl = zeros(f.lay.n), gb = Float64[],
    )
    for (N, ks) in f.groups
        v += _fit_group!(S, f, ks, y, N)::Float64
        isfinite(v) || return reject
    end
    for (pr, gp) in zip(priors, S.gp)
        isempty(pb.e) || (gz[pb.e] .+= pr.J' * gp)
    end
    isempty(o) || (gz .+= ForwardDiff.gradient(z -> dot(S.gθ, view(pb.θu_of(z), o)), z))
    S.g[1:pb.p] .= gz
    return all(isfinite, S.g) ? (v, S.g) : reject
end

function _fit_map(M::_FitMap, u)
    y, p = copy(M.w), size(M.B, 2)
    for (r, C) in zip(M.ranges, M.C)
        mul!(view(y, r), C, view(u, r), 1, 1)
    end
    mul!(view(y, (p + 1):length(y)), M.B, view(u, 1:p), 1, 1)
    return y
end
function _fit_pullback(M::_FitMap, g)
    out, p = reduce(vcat, [C' * view(g, r) for (r, C) in zip(M.ranges, M.C)]), size(M.B, 2)
    mul!(view(out, 1:p), M.B', view(g, (p + 1):length(g)), 1, 1)
    return out
end
function _fit_inverse(M::_FitMap, y)
    d, p = y .- M.w, size(M.B, 2)
    d[(p + 1):end] .-= M.B * (LowerTriangular(M.C[1]) \ d[1:p])
    return reduce(vcat, [LowerTriangular(C) \ d[r] for (r, C) in zip(M.ranges, M.C)])
end

# The map from the means and covariances of the draws u of the first map M (columns of U; there C_k = I and
# B_k = 0). The covariances are shrunk to those of M, weight 5 + p draws. The slopes B_k are shrunk to 0 with
# weight 5 + number of all coordinates: the noise of one slope per random effect adds up over the individuals.
function _fit_map_update(M::_FitMap, U)
    (D, S), p = size(U), size(M.B, 2)
    s = S / (S + 5 + p)
    root(X) = cholesky(Symmetric(s .* (X * X') ./ S .+ (1 - s) .* Matrix(1.0I, size(X, 1), size(X, 1)))).L
    m = vec(mean(U; dims = 2))
    R = U .- m
    E = root(R[1:p, :]) \ R[1:p, :]
    B = (R[(p + 1):D, :] * E') / cholesky(Symmetric(E * E' + (5 + D) * I))
    R[(p + 1):D, :] .-= B * E
    return _FitMap(M.ranges, _fit_map(M, m), [C * root(R[r, :]) for (r, C) in zip(M.ranges, M.C)], B)
end

# NUTS with unit metric in the coordinates u: n_keep draws after n_adapt iterations that adapt the step. The strict rule
# also looks for U-turns between the halves of a trajectory: without it trajectories on a nearly normal target are too long.
function _fit_nuts(rng, f::_FitDensity, M::_FitMap, u0, n_adapt::Int, n_keep::Int; progress = false)
    function lpg(u)
        v, g = f(_fit_map(M, u))
        return v, _fit_pullback(M, g)
    end
    h = AHMC.Hamiltonian(AHMC.UnitEuclideanMetric(length(u0)), u -> lpg(u)[1], lpg)
    lf = AHMC.Leapfrog(AHMC.find_good_stepsize(rng, h, u0))
    U, stats = AHMC.sample(
        rng, h, AHMC.HMCKernel(AHMC.Trajectory{AHMC.MultinomialTS}(lf, AHMC.StrictGeneralisedNoUTurn())), u0, n_adapt + n_keep,
        AHMC.StepSizeAdaptor(0.9, lf), n_adapt; drop_warmup = true, progress, verbose = false
    )
    return reduce(hcat, U), stats
end

# One draw y as Turing stores it: free fixed effects on the scale of their priors, random effects by
# level, and the log joint density on that scale. fixed: batches without free levels.
function _fit_draw!(row, f::_FitDensity, y, priors, fixed)
    pb = f.pb
    z = y[1:pb.p]
    θu = pb.θu_of(z)
    lp, j = 0.0, 0
    for (n, pr) in Base.pairs(priors)
        v = NoLimits._mcmc_sampling_value(pr, getproperty(θu, n))
        v = v isa Number ? v : collect(v)
        lp += logpdf(NoLimits._mcmc_sampling_dist(pr), v) + NoLimits._mcmc_prior_correction(pr, v)
        for x in v
            row[j += 1] = x
        end
    end
    prs = [NoLimits._bv_prior(pb, k, z, f.lc, false) for k in pb.reps]
    for (k, r) in enumerate(f.ranges)
        c = NoLimits._bv_cond(f.q, k, prs[pb.cls[k]], z)
        b = c.m .+ c.Ki' * y[r]
        pb.gauss || (b = NoLimits.transform(NoLimits.build_re_measure_from_batch(pb.infos[k], θu, pb.const_cache, pb.dm, f.lc), b))
        row[j .+ f.at[k]] .= b
        lp += NoLimits._laplace_logf_batch(pb.dm, pb.infos[k], θu, b, pb.const_cache, f.lc)
    end
    for info in fixed
        lp += NoLimits._laplace_logf_batch(pb.dm, info, θu, Float64[], pb.const_cache, f.lc)
    end
    return lp
end

# Chain columns as Turing names them, and the positions of every batch's random effects among those of all levels
function _fit_columns(dm, pb, priors, re_meta)
    θ0, names = get_θ0_untransformed(get_fixed(get_model(dm))), String[]
    for (n, pr) in Base.pairs(priors)
        v = NoLimits._mcmc_sampling_value(pr, getproperty(θ0, n))
        v isa Number ? push!(names, string(n)) :
            append!(names, ["$n[$(join(Tuple(i), ", "))]" for i in vec(CartesianIndices(v))])
    end
    index = NoLimits.get_re_index(NoLimits.get_laplace_cache(get_re_group_info(dm)))
    at, off = [zeros(Int, get_n_b(info)) for info in pb.infos], 0
    for (r, (re, m)) in enumerate(Base.pairs(re_meta))
        d, pos = m.is_scalar ? 1 : m.dim, Dict{Any, Int}(l => i for (i, l) in enumerate(m.levels))
        append!(names, m.is_scalar ? ["$(re)_vals[$i]" for i in eachindex(m.levels)] : ["$(re)_vals[$i][$e]" for i in eachindex(m.levels) for e in 1:d])
        for (a, info) in zip(at, pb.infos)
            ri = get_re_info(info)[r]
            for id in get_levels(get_re_map(ri)), (e, j) in enumerate(NoLimits._re_value_from_b(ri, id, eachindex(a)))
                a[j] = off + (pos[index[r].levels[id]] - 1) * d + e
            end
        end
        off += d * length(m.levels)
    end
    return names, at
end

# Does the prior have mass outside the domain of the parameter's scale (#422)? The transformed scale would cut it off.
function _beyond_scale(spec, pr, v)
    v isa Union{Real, AbstractVector{<:Real}} || return false
    kinds = spec.mask === nothing ? fill(spec.kind, length(v)) : spec.mask
    return any(enumerate(kinds)) do (i, k)
        a, b = k === :log ? (0.0, Inf) : NoLimits._is_logit_scale(k) ? NoLimits._logit_domain(k) : (-Inf, Inf)
        any((a - 1.0e-8, b + 1.0e-8)) do x
            isfinite(x) && _mcmc_insupport(NoLimits._mcmc_sampling_dist(pr), v isa Real ? x : [j == i ? x : float(v[j]) for j in eachindex(v)])
        end
    end
end

# Why this sampler cannot run the model or an option; `nothing` if it can.
function _mcmc_from_fit_obstacle(dm::DataModel, method::MCMC, fit_kwargs::NamedTuple, priors, re_meta, infos)
    kw = method.turing_kwargs
    w = NoLimits.get_weights(dm)
    fe = get_fixed(get_model(dm))
    θ, specs = get_θ0_untransformed(fe), Dict(spec.name => spec for spec in NoLimits.get_transforms(fe).forward.specs)
    method.adtype === nothing || return "it does not take an adtype"
    isempty(priors) && return "all fixed effects are constants"
    all(m -> isempty(m.levels), values(re_meta)) && return "constants_re fixes all random effects"
    fit_kwargs.extra_objective === nothing || return "it does not support an extra_objective (or, in mcmc_refit, a penalty)"
    w === nothing || all(isone, w) || return "it does not support weights"
    known = (:n_samples, :n_adapt, :n_chains, :nchains, :parallel, :progress, :verbose)
    other = setdiff(keys(kw), known)
    isempty(other) || return "it does not know the turing_kwargs $(join(other, ", "))"
    get(kw, :parallel, MCMCSerial()) isa Union{MCMCSerial, MCMCThreads} || return "parallel must be MCMCSerial() or MCMCThreads()"
    for (n, pr) in Base.pairs(priors)
        # The eigenvalues read off a draw have no fixed order, and the rotations have no bounded domain here.
        pr isa NoLimits._StructuredLiePrior && return "$(n) is a covariance matrix with blocks or fixed eigenvalues"
        _beyond_scale(specs[n], pr, getproperty(θ, n)) && return "the prior of $(n) has mass outside the domain of its scale"
    end
    # shortcut: dense map per batch, cubic in its random effects; use the blocks of independent levels to go beyond
    maximum(get_n_b, infos) > 50 && return "more than 50 random effects belong to one group of linked individuals"
    return nothing
end

# The density for every chain, the first map and the chain columns from a BayesVEM fit
function _fit_densities(dm::DataModel, fit, priors, re_meta, lay, n_chains::Int; ode_args = (), ode_kwargs = NamedTuple())
    fe = get_fixed(get_model(dm))
    θ = get_θ0_untransformed(fe)
    pb = NoLimits._is_problem(fit)
    (; re_q, theta_q) = NoLimits.get_notes(fit)
    p, nb = pb.p, pb.nb
    ranges = [(o + 1):(o + n) for (o, n) in zip(p .+ cumsum(nb) .- nb, nb)]
    names, at = _fit_columns(dm, pb, priors, re_meta)
    groups = Any[(Val(n <= 8 ? n : 0), findall(==(n), nb)) for n in unique(nb)]
    outcome_side = intersect(NoLimits._flat_positions(θ, keys(priors)), NoLimits._theta_split_obs_re(dm, θ)[1])
    fs = map(1:n_chains) do _
        # shortcut: threads run the chains, not the individuals; thread _fit_likelihood! for large data on many cores
        lc = build_ll_cache(dm; ode_args, ode_kwargs, serialization = EnsembleSerial(), force_saveat = true)
        outcome = pb.gauss ? _MCMCOutcome(dm, lc, copy(θ), outcome_side, fe, lay.axes, 1) : nothing
        _FitDensity(pb, re_q, lc, ranges, groups, outcome, lay, at, Dict{Int, Any}())
    end
    M = _FitMap([1:p, ranges...], vcat(theta_q.mean, zeros(sum(nb))), [Matrix(theta_q.scale), (Matrix(1.0I, n, n) for n in nb)...], zeros(sum(nb), p))
    return fs, M, names
end

# Number of chains at a time
_fit_n_tasks(kw, serialization, n_chains) =
    serialization isa EnsembleThreads && !(get(kw, :parallel, nothing) isa MCMCSerial) ? min(n_chains, Threads.nthreads()) : 1

function _mcmc_from_fit(dm::DataModel, method::MCMC, args, fit_kwargs::NamedTuple, priors, re_meta, lay)
    kw = method.turing_kwargs
    infos = NoLimits._build_re_batch_infos(dm, fit_kwargs.constants_re)[2]
    stop(why) = throw(ArgumentError("MCMC: sampler = :bayesvem cannot be used: $(why). Use the default sampler, MCMC()."))
    why = _mcmc_from_fit_obstacle(dm, method, fit_kwargs, priors, re_meta, infos)
    why === nothing || stop(why)
    rng, θ0 = fit_kwargs.rng, fit_kwargs.theta_0_untransformed
    shared = Base.structdiff(fit_kwargs, (penalty = 0, extra_objective = 0, store_data_model = 0, theta_0_untransformed = 0))
    t0 = time()
    fit = try
        NoLimits.fit_model(dm, NoLimits.BayesVEM(); shared..., (θ0 === nothing ? (;) : (; theta_0_untransformed = θ0))...)
    catch err
        err isa InterruptException && rethrow()
        stop("the BayesVEM fit to start from failed ($(NoLimits._brief_error_message(err)))")
    end
    t_fit = time() - t0
    fs, M, names = _fit_densities(dm, fit, priors, re_meta, lay, _mcmc_n_chains(method); fit_kwargs.ode_args, fit_kwargs.ode_kwargs)
    n_samples, n_adapt, n_chains = Int(get(kw, :n_samples, 1000)), Int(get(kw, :n_adapt, 300)), length(fs)
    rngs = [Random.Xoshiro(s) for s in rand(rng, UInt64, n_chains)]
    nt = _fit_n_tasks(kw, fit_kwargs.serialization, n_chains)
    U = map(1:n_chains) do c        # draws of the fit
        for _ in 1:100
            u = randn(rngs[c], length(M.w))
            isfinite(fs[c](_fit_map(M, u))[1]) && return reshape(u, :, 1)
        end
        return nothing
    end
    any(isnothing, U) && stop("the posterior density is not finite at any draw of the BayesVEM fit")
    n1 = n_adapt ÷ 3        # warm-up, draws for the map, warm-up in the new map
    if n1 > 0
        NoLimits._greedy_foreach(n_chains, nt) do c, _
            U[c] = _fit_nuts(rngs[c], fs[c], M, U[c][:, end], n1, n1)[1]
        end
        M1, M = M, _fit_map_update(M, reduce(hcat, U))
        U = [reshape(_fit_inverse(M, _fit_map(M1, u[:, end])), :, 1) for u in U]
    end
    fixed = filter(info -> get_n_b(info) == 0, infos)
    internals = [:logjoint, :acceptance_rate, :n_steps, :tree_depth, :numerical_error, :step_size]
    progress = get(kw, :progress, method.progress)
    vals = zeros(n_samples, length(names) + length(internals), n_chains)
    M2, starts = M, U       # not reassigned: the tasks below read them
    NoLimits._greedy_foreach(n_chains, nt) do c, _
        D, stats = _fit_nuts(rngs[c], fs[c], M2, starts[c][:, end], n_adapt - 2n1, n_samples; progress = progress && c == 1)
        for (s, st) in enumerate(stats)
            lp = _fit_draw!(view(vals, s, 1:length(names), c), fs[c], _fit_map(M2, D[:, s]), priors, fixed)
            vals[s, (length(names) + 1):end, c] .= (lp, st.acceptance_rate, st.n_steps, st.tree_depth, st.numerical_error, st.step_size)
        end
    end
    chain = MCMCChains.Chains(vals, vcat(Symbol.(names), internals), (; internals))
    return _mcmc_result(dm, method, args, fit_kwargs, chain, Turing.NUTS(0.9), n_samples, 0, n_adapt, (; time_fit = t_fit))
end
