# Marginal log-likelihood by importance sampling, batch by batch. It compares estimates whatever method found them: the
# ranking of Multistart runs, the accepted finish of SAEM and MCEM, the check of the quadrature, the score of new persons.
# Half of the draws of a batch come from a t distribution (4 degrees of freedom) at its mode, or from a mixture of them with one
# at the mode of each component of a random-effect mixture (`_mis_parts`), half from the random-effect distribution itself, so that a mode far from the stored one counts as well. A weight is at most twice the conditional
# likelihood of its draw. With a number of draws fixed before drawing, the estimate of the likelihood of a batch is
# unbiased, so a value far too high is rare. This does not hold when batches get more draws because of their first ones:
# `_marginal_refine!` therefore draws anew, `_marginal_race!` does not. A value is far too low when all draws miss the mass
# of a batch, and its standard error does not show that.

# One t distribution of the proposal: log weight, mode and factor of the covariance there (log-normal effects: of log b).
struct _MISPart
    lw::Float64
    u::Vector{Float64}
    S::LowerTriangular{Float64, Matrix{Float64}}
end

mutable struct _MarginalBatch{I}
    const info::I
    const b::Vector{Float64}
    const parts::Vector{_MISPart}      # empty: draws from the random-effect distribution only
    seed::UInt
    const logw::Vector{Float64}
    val::Float64
    se::Float64
end

struct _MarginalIS{D, T, C, L, B}
    dm::D
    θ::T
    const_cache::C
    caches::L
    batches::B
    w::Vector{Float64}      # likelihood weights of the batches
    offset::Float64         # what the objective of the fit adds to the log-likelihood
end

# Whether some random effect takes values on a simplex. Not `_has_chart`, which is about the coordinates of Laplace.
_has_simplex_re(dm::DataModel) = any(in(_SIMPLEX_RE_TYPES), values(get_re_types(get_random(get_model(dm)))))

# Sampler with n draws (an even number) per batch at θ. The streams of random numbers depend on seed and batch only, so the
# draws of two estimates move together (less for effects drawn by rejection, as gamma effects). weighted = false: every batch counts once, whatever the weights of the DataModel.
function _marginal_is(
        dm::DataModel, θ::ComponentArray; constants_re::NamedTuple = NamedTuple(), ll_cache = nothing,
        bstars = nothing, offset = 0.0, n::Int = 128, seed::Int = 0, weighted::Bool = true
    )
    θu = _symmetrize_psd_params(eltype(θ) === Float64 ? θ : ComponentArray(Float64.(θ), getaxes(θ)), get_fixed(get_model(dm)))
    caches = ll_cache === nothing ? build_ll_cache(dm; force_saveat = true) : ll_cache
    bstars === nothing &&
        ((bstars, _) = _compute_bstars(dm, θu, constants_re, caches, _default_ebe_options(), Random.Xoshiro(seed)))
    caches isa AbstractVector || (caches = [caches])
    _, infos, cc = _build_re_batch_infos(dm, constants_re)
    batches = Vector{_MarginalBatch{eltype(infos)}}(undef, length(infos))
    simplex = _has_simplex_re(dm)
    _greedy_foreach(length(infos), length(caches)) do k, slot
        b = Vector{Float64}(bstars[k])
        # shortcut: simplex-valued random effects get draws from their distribution only, which can miss the posterior without
        # a sign, so the ranking of Multistart and the score of fit_cv do not use them; upgrade: propose in their chart
        parts = isempty(b) || simplex ? _MISPart[] : _mis_parts(dm, θu, infos[k], b, cc, caches[slot])
        batches[k] = _MarginalBatch{eltype(infos)}(infos[k], b, parts, hash((seed, k)), Float64[], NaN, NaN)
    end
    w = Float64[weighted ? _batch_weight(dm, get_inds(i)) : 1.0 for i in infos]
    c = _MarginalIS(dm, θu, cc, caches, batches, w, Float64(offset))
    _mis_more!([(c, k, n) for k in eachindex(batches) if !iszero(c.w[k])], length(caches))
    return c
end

# The same from a fit: its estimate, constants and stored modes, and what its objective adds to the likelihood.
# volume: the term that makes fits with different `penalty = :auto` comparable, for the ranking only.
function _marginal_is(dm::DataModel, res::FitResult; constants_re::NamedTuple = NamedTuple(), ll_cache = nothing, volume = 0.0, kw...)
    bstars, _, θu, _, cache, constants_re = _resolve_bstars_for_re(dm, res, constants_re)
    extra = _fit_kw(res, :extra_objective, nothing)
    notes = get_notes(res)
    offset = -volume - _penalty_value(θu, _fit_kw(res, :penalty, NamedTuple())) - (extra === nothing ? 0.0 : extra(θu)) +
        (notes isa NamedTuple && hasproperty(notes, :log_prior) ? notes.log_prior : 0.0)
    return _marginal_is(dm, θu; constants_re, ll_cache = ll_cache === nothing ? cache : ll_cache, bstars, offset, kw...)
end

# A mixture gets one t distribution per component, at the mode and with the curvature of that component alone (one in all if
# several levels of the mixture share the batch, or with too many combinations: unbiased, but noisier). The weights are
# half the Laplace approximations of the shares of the components, half equal, so that no component is missed where these are wrong.
function _mis_parts(dm::DataModel, θ, info, b, const_cache, cache)
    cinfo = _chart_batch_info(dm, info; logs = true)
    u0 = _chart_from_natural(cinfo, b)
    mix = _kink_mixture(dm, info, θ, const_cache, cache; check = false)
    if mix === nothing || _kink_leaves(mix)
        S = _mis_factor(empirical_bayes_covariance(dm, θ, info, b; const_cache, cache))
        return S === nothing ? _MISPart[] : [_MISPart(0.0, u0, S)]
    end
    return Base.invokelatest(_mis_mixture_parts, dm, θ, info, cinfo, u0, const_cache, cache, mix)::Vector{_MISPart}
end
function _mis_mixture_parts(dm, θ, info, cinfo, u0, const_cache, cache, mix)
    parts = _kink_foreach_part(dm, cinfo, θ, const_cache, cache, u0, mix) do dmc, ebe, cc
        u = Vector{Float64}(ebe.bstar_cache.b_star[1])
        f = _laplace_logf_batch(dmc, cinfo, θ, u, cc, cache)
        isfinite(f) || return nothing
        S = _mis_factor(empirical_bayes_covariance(dmc, θ, info, _natural_from_chart(cinfo, u); const_cache = cc, cache))
        return S === nothing ? nothing : _MISPart(f + logabsdet(S)[1], u, S)
    end
    lw = _kink_logweights(dm, info, θ, cache, mix)
    ks = [k for k in eachindex(parts) if parts[k] !== nothing && isfinite(lw[k])]
    isempty(ks) && return _MISPart[]
    l = [lw[k] + parts[k].lw for k in ks]
    share = exp.(l .- maximum(l))
    share ./= sum(share)
    return [_MISPart(log((share[i] + 1 / length(ks)) / 2), parts[k].u, parts[k].S) for (i, k) in enumerate(ks)]
end

_mis_factor(::Nothing) = nothing
function _mis_factor(Σ::AbstractMatrix)
    C = cholesky(Symmetric(Σ); check = false)
    issuccess(C) || return nothing
    L = LowerTriangular(Matrix(C.L))      # not C.factors: its other triangle is not initialized
    return all(isfinite, L) ? L : nothing
end

# The code of a model can stop with any error at a far draw, for example in a table lookup. Such a draw gets weight 0.
function _mis_try(f)
    return try
        f()
    catch err
        err isa InterruptException && rethrow()
        -Inf
    end
end

# n more draws of batch k. Each half has its own random numbers, which start anew with every call: a sampler with rejection
# (gamma, beta) uses a different number of them at another estimate, and one estimate can lack the t distributions.
function _mis_draw!(c::_MarginalIS, k::Int, n::Int, cache)
    s = c.batches[k]
    q = length(s.b)
    if q == 0
        s.val, s.se = _laplace_logf_batch(c.dm, s.info, c.θ, Float64[], c.const_cache, cache), 0.0
        return nothing
    end
    m = isempty(s.parts) ? 0 : n ÷ 2
    rngs = [Random.Xoshiro(hash((s.seed, length(s.logw), half))) for half in 1:2]
    B, logp = _is_prior_sample_batch(
        c.dm, s.info, c.θ, c.const_cache, cache, rngs[1], n - m, get_re_names(get_random(get_model(c.dm)))
    )
    t = Distributions.MvTDist(4.0, zeros(q), Distributions.PDMats.PDMat(Matrix(1.0I, q, q)))
    if m > 0
        # log-normal effects are proposed in u = log b, whose density is that of b times b
        cinfo = _chart_batch_info(c.dm, s.info; logs = true)
        inlog = [j for ri in cinfo.re_info if ri.chart === :log for r in ri.ranges for j in r]
        X = rand(rngs[2], t, m)
        if length(s.parts) == 1
            X = s.parts[1].u .+ s.parts[1].S * X
        else
            cum = cumsum([exp(p.lw) for p in s.parts])
            for r in 1:m
                p = s.parts[min(searchsortedfirst(cum, rand(rngs[2])), length(cum))]
                X[:, r] = p.u .+ p.S * X[:, r]
            end
        end
        X[inlog, :] .= exp.(X[inlog, :])
        append!(logp, [_mis_try(() -> re_logprior(c.dm, s.info, c.θ, X[:, r]; const_cache = c.const_cache, cache = cache)) for r in 1:m])
        B = hcat(B, X)
    end
    for r in axes(B, 2)
        b = B[:, r]
        logf = _mis_try(() -> _laplace_logf_batch(c.dm, s.info, c.θ, b, c.const_cache, cache))
        logq = logp[r]
        if m > 0
            b[inlog] .= log.(b[inlog])
            lt = reduce(logaddexp, [p.lw + logpdf(t, p.S \ (b - p.u)) - logabsdet(p.S)[1] for p in s.parts])
            logq = logaddexp(logq, lt - sum(b[inlog])) - log(2)
        end
        push!(s.logw, isfinite(logf) ? logf - logq : -Inf)
    end
    s.val, s.se = _mis_estimate(s.logw)
    return nothing
end

# todo: tuples of sampler, batch and number of draws to reach
function _mis_more!(todo, ntasks)
    _greedy_foreach(length(todo), ntasks) do i, slot
        c, k, n = todo[i]
        _mis_draw!(c, k, n - length(c.batches[k].logw), c.caches[slot])
    end
    return nothing
end

# Log of the mean weight and its standard error (delta method). The error is on the safe side: it ignores that the
# number of draws from each of the two distributions is fixed.
function _mis_estimate(logw)
    m = maximum(logw)
    isfinite(m) || return (-Inf, Inf)
    u = exp.(logw .- m)
    μ = sum(u) / length(u)
    return (m + log(μ), _mis_se(u ./ μ .- 1))
end
_mis_se(d) = sqrt(sum(abs2, d) / (length(d) - 1) / length(d))

# Log-likelihood of each batch with its weight, their sum with what the objective adds, and the standard error of the sum.
_marginal_batches(c::_MarginalIS) = Float64[iszero(w) ? 0.0 : w * s.val for (w, s) in zip(c.w, c.batches)]
_marginal_value(c::_MarginalIS) = c.offset + sum(_marginal_batches(c); init = 0.0)
_marginal_se(c::_MarginalIS) = sqrt(sum(abs2(w * s.se) for (w, s) in zip(c.w, c.batches) if !iszero(w); init = 0.0))

# Batch by batch: weighted log-likelihood in a minus b and its variance, from the draws that both have. With the same
# random numbers this difference is known much better than each value.
function _mis_differences(a::_MarginalIS, b::_MarginalIS)
    P = [iszero(w) ? (0.0, 0.0) : _mis_difference(s, r) for (w, s, r) in zip(a.w, a.batches, b.batches)]
    return a.w .* first.(P), abs2.(a.w) .* last.(P)
end
function _mis_difference(a::_MarginalBatch, b::_MarginalBatch)
    m = min(length(a.logw), length(b.logw))
    m == 0 && return (a.val - b.val, 0.0)
    ma, mb = maximum(view(a.logw, 1:m)), maximum(view(b.logw, 1:m))
    isfinite(ma) || return (isfinite(mb) ? -Inf : 0.0, 0.0)
    isfinite(mb) || return (Inf, 0.0)
    u, v = exp.(view(a.logw, 1:m) .- ma), exp.(view(b.logw, 1:m) .- mb)
    μu, μv = sum(u) / m, sum(v) / m
    return (ma + log(μu) - mb - log(μv), abs2(_mis_se(u ./ μu .- v ./ μv)))
end
function _marginal_difference(a::_MarginalIS, b::_MarginalIS)
    d, V = _mis_differences(a, b)
    return (a.offset - b.offset + sum(d; init = 0.0), sqrt(sum(V; init = 0.0)))
end

# Draws anew, so many that the standard error of the sum is about tol, or that of every batch in batches. The draws up to
# here only fix these numbers and are dropped. Kept, they would make the sum too high, because a batch with a high value
# seems to need fewer draws (2 standard errors in a simulation of 100 batches, a tenth of one in a test with 100 persons).
# A batch gets at most max_draws, all of them max_mean on average, so that a value does not take much longer than a fit;
# the standard error is larger then.
function _marginal_refine!(c::_MarginalIS, tol; max_draws::Int = 32_000, max_mean::Int = 4000, batches = nothing)
    ks = [k for k in (batches === nothing ? eachindex(c.batches) : batches) if !isempty(c.batches[k].logw)]
    limit = batches === nothing ? tol / sqrt(length(c.batches)) : tol
    len(k) = length(c.batches[k].logw)
    need(k) = clamp(len(k) * abs2(c.w[k] * c.batches[k].se / limit), 128, max_draws)
    while true
        todo = [(c, k, 2 * len(k)) for k in ks if need(k) > 16 * len(k) && 8 * len(k) < max_mean]
        isempty(todo) && break
        _mis_more!(todo, length(c.caches))
    end
    part = min(1.0, max_mean * length(ks) / sum(need, ks; init = 0.0))
    todo = [(c, k, 2 * ceil(Int, max(part * need(k), 128) / 2)) for k in ks]
    for k in ks
        s = c.batches[k]
        empty!(s.logw)
        s.seed = hash(s.seed)
    end
    _mis_more!(todo, length(c.caches))
    return c
end

# Index of the best estimate of cs, the log-likelihoods for the ranking (value of the best one plus the paired
# differences) and the estimates that can still be better, because the limits on the draws were reached. More draws until no other estimate can be better than the best by more than gap (difference plus 3 standard
# errors). own: approximate log-likelihoods. An estimate that is not far behind by them also gets draws until every batch
# has about 10 effective ones, because draws that all miss the mass of a batch give a value far too low.
# shortcut: at most max_draws draws per batch, max_mean on average; upgrade when large data sets need closer comparisons
function _marginal_race!(cs::AbstractVector, own; gap = 0.5, max_draws::Int = 4096, max_mean::Int = 1000)
    len(i, k) = length(cs[i].batches[k].logw)
    nbatches = length(cs[1].batches)
    best = argmax(map(_marginal_value, cs))
    tried = Set(best)
    while true
        D = [_mis_differences(c, cs[best]) for c in cs]
        d = [c.offset - cs[best].offset + sum(x[1]; init = 0.0) for (c, x) in zip(cs, D)]
        i = argmax(d)
        if d[i] > 0 && !(i in tried)
            push!(tried, i)
            best = i
            continue
        end
        want = Dict{Tuple{Int, Int}, Int}()
        for (i, c) in enumerate(cs)
            missing_mass = own[i] > _marginal_value(cs[best]) - 5
            V = D[i][2]
            limit = i == best || d[i] + 3 * sqrt(sum(V; init = 0.0)) <= gap ? Inf : abs2((gap - min(d[i], 0.0)) / 3) / nbatches
            for k in 1:nbatches
                m = min(len(i, k), len(best, k))
                0 < m < max_draws && (V[k] > limit || missing_mass && !iszero(c.w[k]) && c.batches[k].se > 0.3) || continue
                for j in (i, best)
                    len(j, k) < 2m && (want[(j, k)] = max(get(want, (j, k), 0), 2m))
                end
            end
        end
        drawn = sum(len(i, k) for i in eachindex(cs), k in 1:nbatches)
        if isempty(want) || drawn >= max_mean * length(cs) * nbatches
            v = _marginal_value(cs[best])
            open = [i for i in eachindex(cs) if i != best && d[i] + 3 * sqrt(sum(D[i][2]; init = 0.0)) > gap]
            return best, [i == best ? v : v + min(d[i], -1.0e-9) for i in eachindex(cs)], open
        end
        _mis_more!([(cs[j], k, n) for ((j, k), n) in sort!(collect(want); by = first)], length(cs[1].caches))
        tried = Set(best)
    end
    return
end
