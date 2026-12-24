# Importance weights for a BayesVEM fit, `compute_uq(res; method = :importance)` (#734).
#
# A draw z of a density g gets the weight
#     w(z) = p(z) ∏_k p̂_k(z) / g(z),   p̂_k(z) = mean_j p(y_k, b_kj | z) / g_k(b_kj | z),
# with draws b_kj of the random effects of batch k around q(b_k | z). p̂_k(z) is unbiased for
# p(y_k | z) and, given z, independent over the batches. So the weighted draws follow the exact
# posterior of z and the mean weight estimates p(y): importance sampling squared (Tran, Scharth,
# Pitt & Kohn 2013, arXiv:1309.3339). The b_kj of a batch form a Latin hypercube; unbiasedness
# only needs density g_k for each of them.

# Marginals of the draws in whitened coordinates: the logistic distribution closest to N(0, 1). Its
# heavier tails keep the weights bounded where the posterior has Gaussian tails.
const _IS_DIST = Distributions.Logistic(0.0, 0.5875)
# The weights are accepted with k-hat below _IS_KHAT and an effective number of draws of at least
# _IS_ESS of all. k-hat alone does not see a part of the posterior that no draw reached. Chosen on
# the benchmark of #734 against MCMC.
const _IS_KHAT = 0.7
const _IS_ESS = 0.3
# Rounds of a quarter of the draws, each with a proposal adapted to the one before. Once a round is
# accepted (or the last), the same proposal gives the rest of the draws.
const _IS_ROUNDS = 3
# Random-effect draws per batch: _IS_INNER, and more where the noise of p̂_k needs it for a variance
# of the log weight near _IS_NOISE, measured on _IS_PILOT draws of z.
const _IS_INNER = 4
const _IS_INNER_MAX = 200
const _IS_NOISE = 0.25
const _IS_PILOT = 100

# log p̂_k(z) of every batch with K[k] draws; -Inf where a density is not finite
function _is_batches(pb::_BVProblem, q, z::Vector{Float64}, K::Vector{Int}, rng, lc)
    out = fill(-Inf, length(pb.infos))
    try
        θu = pb.θu_of(z)
        θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(pb.dm)))
        priors = [_bv_prior(pb, k, z, lc, false) for k in pb.reps]
        for k in eachindex(out)
            out[k] = _is_batch(pb, q, k, priors[pb.cls[k]], z, θu, θ_re, K[k], rng, lc)
            isfinite(out[k]) || break
        end
    catch err
        _is_numeric_error(err) || rethrow()
    end
    return out
end
function _is_batch(pb::_BVProblem, q, k::Int, pr::_BVPrior, z, θu, θ_re, K::Int, rng, lc)
    dm, info, n = pb.dm, pb.infos[k], pb.nb[k]
    c = _bv_cond(q, k, pr, z)
    isfinite(c.ld) || return -Inf
    X = _bv_hypercube(rng, _IS_DIST, n, K)
    B = c.m .+ c.Ki' * X
    base = pb.gauss ? nothing : build_re_measure_from_batch(info, θu, pb.const_cache, dm, lc)
    rf = pb.gauss ? _batch_refree(dm, info, θ_re, lc) : nothing
    # log p(y_k, b | z) - log g_k(b | z), up to constants added at the end
    l = map(1:K) do j
        b = B[:, j]
        v = -sum(x -> logpdf(_IS_DIST, x), view(X, :, j))
        if pb.gauss
            v += pr.hld - dot(b .- pr.μ, pr.P, b .- pr.μ) / 2
            for (s, i) in enumerate(get_inds(info))
                v += _loglikelihood_individual(dm, i, θ_re, _build_eta_ind(dm, i, info, b, pb.const_cache, θ_re), lc, _refree_at(rf, s, i))
            end
        else
            v += _transport_logintegrand(b, base, dm, info, θ_re, pb.const_cache, lc)
        end
        return isfinite(v) ? Float64(v) : -Inf
    end
    return _is_logmean(l) - c.ld - n / 2 * log(2π)
end
_is_logmean(l) = (m = maximum(l); isfinite(m) ? m + log(mean(x -> exp(x - m), l)) : -Inf)

# Random-effect draws per batch. v[k]: variance of log p̂_k with one draw, from two estimates at each
# draw of z. With a variance of v[k] / K[k], K_k ∝ √v_k reaches a total noise with the fewest draws.
function _is_inner_draws(pb::_BVProblem, q, g, seeds; noise = _IS_NOISE)
    nk = length(pb.infos)
    K = fill(_IS_INNER, nk)
    D = zeros(nk, length(seeds))
    _vem_foreach(length(seeds), pb.caches) do s, lc
        rng = Random.Xoshiro(seeds[s])
        z = g.m .+ g.L * rand(rng, _IS_DIST, pb.p)
        D[:, s] .= _is_batches(pb, q, z, K, rng, lc) .- _is_batches(pb, q, z, K, rng, lc)
    end
    sv = [sqrt(_IS_INNER * mean(x -> isfinite(x) ? x^2 : 0.0, d) / 2) for d in eachrow(D)]
    return clamp.(ceil.(Int, sv .* (sum(sv) / noise)), _IS_INNER, _IS_INNER_MAX)
end

# draws z = m + L x of the proposal g = (; m, L), one per seed, and their log weights
function _is_round(pb::_BVProblem, q, g, K::Vector{Int}, seeds)
    Z, lw = zeros(pb.p, length(seeds)), fill(-Inf, length(seeds))
    ld = sum(log, diag(g.L))
    _vem_foreach(length(seeds), pb.caches) do s, lc
        rng = Random.Xoshiro(seeds[s])
        x = rand(rng, _IS_DIST, pb.p)
        z = g.m .+ g.L * x
        Z[:, s] .= z
        lp = pb.glob(z, lc)
        isfinite(lp) || return nothing
        lw[s] = lp + sum(_is_batches(pb, q, z, K, rng, lc); init = 0.0) + ld - sum(v -> logpdf(_IS_DIST, v), x)
        return nothing
    end
    return Z, lw
end

# Pareto smoothed log weights and k-hat (Vehtari, Simpson, Gelman, Yao & Gabry 2024, with the fit
# of Zhang & Stephens 2009 and the weak prior on k, as in the R package loo)
function _is_smooth(lw0::Vector{Float64})
    S = length(lw0)
    lw = lw0 .- maximum(lw0)
    M = min(S ÷ 5, ceil(Int, 3 * sqrt(S)))
    M >= 5 || return lw, Inf
    ix = sortperm(lw)
    tail, cut = ix[(S - M + 1):S], exp(lw[ix[S - M]])
    x = exp.(lw[tail]) .- cut
    xq = x[floor(Int, M / 4 + 0.5)]
    xq > 0 || return lw, Inf
    m = 30 + floor(Int, sqrt(M))
    θ = [1 / x[M] + (1 - sqrt(m / (j - 0.5))) / (3 * xq) for j in 1:m]
    l = [(k = mean(log1p.(-t .* x)); M * (log(-t / k) - k - 1)) for t in θ]
    w = exp.(l .- maximum(l))
    t = dot(w, θ) / sum(w)
    k = mean(log1p.(-t .* x))
    σ = -k / t
    k = (k * M + 5) / (M + 10)
    (isfinite(k) && σ > 0) || return lw, Inf
    lw[tail] .= [min(log(cut + quantile(Distributions.GeneralizedPareto(0.0, σ, k), (i - 0.5) / M)), 0.0) for i in 1:M]
    return lw, k
end

# normalized smoothed weights, k-hat, effective number of draws and whether the rule accepts them
function _is_check(lw::Vector{Float64})
    isfinite(maximum(lw)) || error("method = :importance: the posterior density is not finite at any draw around the fit.")
    ls, khat = _is_smooth(lw)
    W = exp.(ls) ./ sum(exp, ls)
    ess = 1 / sum(abs2, W)
    return (; W, khat, ess, accepted = khat < _IS_KHAT && ess >= _IS_ESS * length(lw))
end

# Next proposal: weighted mean and covariance of the draws, with the weights tempered until enough
# draws count and the covariance shrunk to the last one
function _is_adapt(Z::Matrix{Float64}, lw::Vector{Float64}, g)
    p, S = size(Z)
    tempered(β) = normalize!(exp.(β .* (lw .- maximum(lw))), 1)
    enough(v) = 1 / sum(abs2, v) >= min(10p, S / 4)
    lo, hi = 0.0, 1.0
    enough(tempered(hi)) || for _ in 1:20
        β = (lo + hi) / 2
        enough(tempered(β)) ? (lo = β) : (hi = β)
    end
    w = tempered(hi)
    m = Z * w
    R = (Z .- m) .* sqrt.(w)'
    a = 1 / (1 + p * sum(abs2, w))
    return (; m, L = cholesky(Symmetric(a .* (R * R') .+ (1 - a) .* (g.L * g.L'))).L)
end

# The fit's problem, rebuilt from the result
function _is_problem(res::FitResult; ode_args = nothing, ode_kwargs = nothing, serialization = nothing)
    _is_bayesvem_fit(res) || error("method = :importance needs a BayesVEM fit.")
    dm = get_data_model(res)
    dm === nothing && error("This fit result does not store a DataModel; pass store_data_model=true when fitting, or pass the DataModel to compute_uq via its `dm` keyword.")
    constants_re = _normalize_constants_re(dm, _fit_kw(res, :constants_re, NamedTuple()))
    const_cache = _build_constants_cache(dm, constants_re)
    _, batch_infos, _ = _build_re_batch_infos(dm, constants_re)
    all(info -> _batch_weight(dm, get_inds(info)) in (0, 1), batch_infos) ||
        throw(ArgumentError("method = :importance supports only the DataModel weights 0 and 1."))
    caches = build_ll_cache(
        dm; ode_args = _resolve_fit_kw(res, ode_args, :ode_args, ()),
        ode_kwargs = _resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple()),
        serialization = _resolve_fit_kw(res, serialization, :serialization, EnsembleThreads()), force_saveat = true
    )
    q = get_notes(res).theta_q
    θt = get_params(res; scale = :transformed)
    θt_free = ComponentArray(NamedTuple{Tuple(q.free_names)}(Tuple(getproperty(θt, n) for n in q.free_names)))
    d = _bv_density(dm, θt, q.free_names, batch_infos, const_cache)
    return _bv_problem(
        dm, d.θu_of, d.glob, batch_infos[d.keep], const_cache, caches isa Vector ? caches : [caches],
        q.mean, q.free_names, getaxes(θt_free), :diagonal, VEM().adtype
    )
end

# Equally weighted draws of the free fixed effects from the weighted ones (systematic resampling), as
# sample_posterior returns them, with the diagnostics of the weights in `info`
function _bv_importance_sample(res::FitResult; n_draws::Int, rng::AbstractRNG, kwargs...)
    pb = _is_problem(res; kwargs...)
    (; re_q, theta_q) = get_notes(res)
    g = (m = theta_q.mean, L = theta_q.scale)
    K = _is_inner_draws(pb, re_q, g, rand(rng, UInt64, _IS_PILOT))
    S = cld(n_draws, 4)
    for r in 1:_IS_ROUNDS
        Z, lw = _is_round(pb, re_q, g, K, rand(rng, UInt64, S))
        s = _is_check(lw)
        if s.accepted || r == _IS_ROUNDS
            Z2, lw2 = _is_round(pb, re_q, g, K, rand(rng, UInt64, n_draws - S))
            Z, lw = hcat(Z, Z2), vcat(lw, lw2)
            s = _is_check(lw)
        end
        if !s.accepted && r < _IS_ROUNDS
            g = _is_adapt(Z, lw, g)
            continue
        end
        s.accepted || @warn "BayesVEM importance weights are not reliable for this model: k-hat = $(round(s.khat; digits = 2)) (needs < $(_IS_KHAT)), effective draws = $(floor(Int, s.ess)) of $(n_draws) (needs at least $(ceil(Int, _IS_ESS * n_draws))). The intervals and the log evidence can be wrong; use MCMC started at this fit: `compute_uq(res; method = :mcmc_refit, mcmc_turing_kwargs = (; n_chains = 4))`."
        w = exp.(lw .- maximum(lw))
        cw, u = cumsum(s.W), rand(rng)
        ix = [min(searchsortedfirst(cw, (i - u) / n_draws), n_draws) for i in 1:n_draws]
        info = (;
            s.accepted, s.khat, s.ess, log_evidence = maximum(lw) + log(mean(w)),
            log_evidence_se = std(w) / mean(w) / sqrt(n_draws), rounds = r,
            random_effect_draws = isempty(K) ? (0, 0) : extrema(K),
        )
        return merge(_bv_natural_draws(res, Z[:, ix]), (; info))
    end
    return
end
