using Distributions
import ForwardDiff

# Accepts tuples as well as vectors: the per-row HMM logpdf paths fuse their
# per-state terms into tuples (no intermediate vectors); index-order max scan
# and exp-sum are identical for both, so values are bit-identical.
@inline function _hmm_logsumexp(xs::Union{AbstractVector, Tuple})
    isempty(xs) && return -Inf
    m = xs[1]
    @inbounds for i in 2:length(xs)
        m = max(m, xs[i])
    end
    isfinite(m) || return m
    s = zero(m)
    # Ignore terms that are far below the max in value space. For Dual numbers,
    # these underflow-scale terms can carry non-finite sensitivities (e.g. -Inf)
    # that are numerically irrelevant to the value but can poison gradients.
    cutoff = -700.0
    @inbounds for x in xs
        δ = x - m
        δ > cutoff || continue
        s += exp(δ)
    end
    return m + log(s)
end

# One discrete-time step Mᵀp as a plain loop. Enzyme forward mode with runtime activity
# returned wrong derivatives through the BLAS product `transpose(M) * p` (#539).
function _hmm_propagate_dt(M::AbstractMatrix, p::AbstractVector)
    T = promote_type(eltype(M), eltype(p))
    out = Vector{T}(undef, size(M, 2))
    @inbounds for j in axes(M, 2)
        acc = zero(T)
        for i in axes(M, 1)
            acc += M[i, j] * p[i]
        end
        out[j] = acc
    end
    return out
end

# Static-length view of a state-probability vector, sized by the (type-level)
# number of emission distributions: lets logpdf/posterior fuse their per-state
# work into tuple operations without allocating intermediate vectors.
@inline _hmm_probs_tuple(p::AbstractVector, ::NTuple{N, Any}) where {N} = ntuple(
    i -> @inbounds(p[i]), Val(N)
)
@inline _hmm_probs_tuple(p::AbstractVector, ::AbstractVector) = p

# Combined per-row HMM accessor: returns (logpdf(d, y), posterior_hidden_states(d, y)).
# The forward-filter loop in `_loglikelihood_individual` (and cv) needs BOTH every
# observed row. The continuous-time families recompute the state-probability
# propagation `exp(QΔt)` (the dominant per-row cost) once in `logpdf` and again in
# `posterior_hidden_states`; they specialise this accessor to propagate ONCE and
# reuse it for both, using the EXACT per-state ops of the two methods (bit-identical
# values). The generic fallback below just calls both — correct for every family;
# the discrete-time families inline `_hmm_propagate_dt` and so share nothing, gaining
# nothing from a specialisation but losing nothing from the fallback. Specialisations
# live in the CT family files (ContinuousTimeHMM / MVContinuousTimeHMM /
# ContinuousTimeObservedStatesMarkovModel / CoarsedObservedStatesMarkoModel).
@inline _hmm_logpdf_and_posterior(d, y) = (logpdf(d, y), posterior_hidden_states(d, y))

# ValueSupport of an HMM mixture, resolved from the emission types alone: `Discrete`
# only when every emission is discrete, `Continuous` for any continuous or mixed case
# (a mixed mixture has no counting-measure density, so the density convention wins).
# Dispatch-only, so the outer constructors stay type-stable.
@inline _hmm_support(::Distribution{<:Any, S}) where {S} = S
@inline _hmm_support(dists::Tuple) = _hmm_merge_support(map(_hmm_support, dists)...)
# Emission containers: a tuple (small K, fully unrolled) or a vector (any K; tuples
# beyond ~32 elements defeat inference and compile for minutes).
const _HMMEmissions = Union{Tuple, AbstractVector{<:Distribution}}
@inline _hmm_support(::AbstractVector{<:Distribution{<:Any, S}}) where {S} = S
@inline _hmm_support(dists::AbstractVector) = _hmm_merge_support(map(_hmm_support, dists)...)
@inline _hmm_merge_support(S::Type{<:ValueSupport}) = S
@inline _hmm_merge_support(::Type{Discrete}, ::Type{Discrete}) = Discrete
@inline _hmm_merge_support(::Type{<:ValueSupport}, ::Type{<:ValueSupport}) = Continuous
@inline function _hmm_merge_support(S1, S2, rest...)
    return _hmm_merge_support(_hmm_merge_support(S1, S2), rest...)
end

# Shared state-count validation for the DT/CT HMM constructors: a malformed emission
# tuple or initial distribution used to surface only later, during filtering (#235).
function _hmm_check_state_dims(M::AbstractMatrix, n_emissions::Int, n_initial::Int)
    n = size(M, 1)
    size(M, 2) == n ||
        throw(ArgumentError("transition_matrix must be square, got $(size(M))."))
    n_emissions == n ||
        throw(
        ArgumentError(
            "length(emission_dists) must equal n_states ($n), got $(n_emissions)."
        )
    )
    n_initial == n ||
        throw(
        ArgumentError(
            "length(initial_dist.p) must equal n_states ($n), got $(n_initial)."
        )
    )
    return n
end

# Constructor-time validation of HMM transition/generator matrices. A malformed matrix
# used to be accepted and then produce silent NaNs inside `probabilities_hidden_states`
# (#207). The tolerance is loose enough for stick-breaking round-off during fitting.
const _HMM_ROW_ATOL = 1.0e-6
# Generator rows: |row sum| <= 1e-8 · max_j |Q[i, j]|.
const _HMM_GENERATOR_ROW_RTOL = 1.0e-8

function _hmm_check_transition_matrix(M::AbstractMatrix, label = "transition_matrix")
    n = size(M, 1)
    # checks run on primal values: Dual partials would multiply their cost
    @inbounds for i in 1:n
        s = zero(_primal(zero(eltype(M))))
        for j in 1:n
            m = _primal(M[i, j])
            # DomainError: an infeasible trial point scores -Inf instead of aborting a fit
            isfinite(m) ||
                throw(DomainError(m, "$(label)[$(i), $(j)] is $(m); transition probabilities must be finite."))
            m >= 0 ||
                throw(DomainError(m, "$(label)[$(i), $(j)] is $(m); transition probabilities must be nonnegative."))
            s += m
        end
        isapprox(s, one(s); atol = _HMM_ROW_ATOL) ||
            throw(DomainError(s, "$(label) row $(i) sums to $(s); each row must sum to 1."))
    end
    return nothing
end

# Formulas rebuild an HMM on every row around the same (hoisted) matrix object, so the
# last validated object is remembered and not checked again.
# ponytail: one-entry identity memo per check; per-task memos if threads keep evicting.
const _HMM_LAST_TRANSITION = Ref{Any}(nothing)
const _HMM_LAST_GENERATOR = Ref{Any}(nothing)
@inline function _hmm_check_once(check::F, last::Base.RefValue{Any}, M) where {F}
    last[] === M && return nothing
    check(M)
    last[] = M
    return nothing
end

function _hmm_check_generator_matrix(Q::AbstractMatrix, label = "transition_matrix")
    n = size(Q, 1)
    @inbounds for i in 1:n
        s = zero(_primal(zero(eltype(Q))))
        scale = s
        for j in 1:n
            q = _primal(Q[i, j])
            # non-finite rates come from overflowing parameters: a numeric (infeasible) point
            isfinite(q) || throw(
                DomainError(q, "$(label)[$(i), $(j)] is $(q); generator entries must be finite.")
            )
            i == j || q >= 0 ||
                throw(DomainError(q, "$(label)[$(i), $(j)] is $(q); off-diagonal generator rates must be nonnegative."))
            s += q
            scale = max(scale, abs(q))
        end
        # Rates carry the time unit, so the tolerance is relative to the row's largest entry
        # (#533); an absolute one accepted non-generators with small rates.
        abs(s) <= _HMM_GENERATOR_ROW_RTOL * scale ||
            throw(DomainError(s, "$(label) row $(i) sums to $(s); each row of a continuous-time generator must sum to 0."))
    end
    return nothing
end

# log(p) for a state probability. Below 1e-150 the argument is first rescaled by an
# exact power of two: nested-Dual second-order partials of log carry 1/p², which
# underflows to -Inf there although the value is finite. Float exponents: Enzyme's type
# analysis rejects the integer bit arithmetic of `exp2(::Int)`.
@inline function _hmm_log(p)
    v = _primal(p)
    (v > 0 && v < 1.0e-150) || return log(p)
    e = exponent(v)
    h = -e ÷ 2
    return log((p * exp2(Float64(h))) * exp2(Float64(-e - h))) + e * log(2.0)
end

# a / q for a state probability q, rescaled in the same way: the partials of a quotient carry 1/q², in
# Duals nested twice 1/q⁴ and three times 1/q⁸, which overflow for a tiny q.
@inline function _hmm_div(a, q)
    v = _primal(q)
    (v > 0 && v < 1.0e-30) || return a / q
    e = exponent(v)
    h = -e ÷ 2
    s, r = exp2(Float64(h)), exp2(Float64(-e - h))
    return ((a * s) * r) / ((q * s) * r)
end

# Posterior from per-state log weights lw (log prior + log emission) with
# lse = _hmm_logsumexp(lw), normalized in log space so it survives emission
# densities that all underflow. States beyond the logsumexp cutoff get exactly 0.
# An observation impossible under every state keeps the prior (#207).
@inline function _hmm_posterior_from_logs(lw, lse, prior)
    T = typeof(lse)
    isfinite(lse) || return [convert(T, p) for p in prior]
    return [l - lse > -700.0 ? convert(T, exp(l - lse)) : zero(T) for l in lw]
end

# Quantile of the state-mixture: inf{y : cdf(y) >= p}. Averaging the per-state component
# quantiles (the old discrete-time implementation) is not the quantile of a mixture and
# could return values outside the support (#213).
function _hmm_mixture_quantile(hmm, p::Real)
    (p isa Real && 0 <= p <= 1) ||
        throw(DomainError(p, "quantile probability must be in [0, 1]."))
    dists = hmm.emission_dists
    p == 0 && return minimum(map(d -> quantile(d, 0.0), dists))
    p == 1 && return maximum(map(d -> quantile(d, 1.0), dists))
    # The mixture quantile lies between the smallest and the largest component quantile.
    lb = minimum(map(d -> quantile(d, p), dists))
    ub = maximum(map(d -> quantile(d, p), dists))
    if all(d -> d isa Distributions.DiscreteUnivariateDistribution, dists)
        lo, hi = floor(Int, lb), ceil(Int, ub)
        while lo < hi
            mid = fld(lo + hi, 2)
            cdf(hmm, mid) >= p ? (hi = mid) : (lo = mid + 1)
        end
        return lo
    end
    for _ in 1:200
        mid = (lb + ub) / 2
        cdf(hmm, mid) < p ? (lb = mid) : (ub = mid)
        abs(ub - lb) < 1.0e-10 && break
    end
    return (lb + ub) / 2
end


# ---------------------------------------------------------------------------------------
# Discrete-time forward filter with a hand-written reverse pass for ForwardDiff.
#
# Pushing Duals with N partials through the filter costs O(T·K²·N) per individual. The
# filter below runs on the primal values (which may themselves be inner Duals, so nested
# AD still works), then propagates adjoints backwards through exactly the same ops and
# contracts them with the input partials once: O(T·K² + T·K·N + n_P·K²·N), where n_P is
# the number of distinct transition-matrix objects (1 when the matrix is hoisted out of
# the row loop). Same primal ops as `_hmm_row_eval`, so values are bit-identical unless the
# filter goes to log space (`_hmm_lost`).
#
# Inputs: v0 initial probabilities; Ps[t] transition matrix of row t; Es[t] per-state
# emission logpdfs of row t (ignored when !observed[t]). Recursion per row:
#   u = Pᵀv, s = Σu, q = u/s; observed: lw = log q + e, L = lse(lw), v' = exp(lw - L), ll += L
#   missing: v' = q.
@inline _adj_val(x::ForwardDiff.Dual{Tg}, ::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N} =
    ForwardDiff.value(x)
@inline _adj_val(x, ::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N} = convert(V, x)

@inline function _adj_acc(acc, w, x::ForwardDiff.Dual{Tg}, ::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N}
    # a term of weight 0 can have NaN partials (log of a structural zero)
    return iszero(w) ? acc : acc + w * ForwardDiff.partials(x)
end
@inline _adj_acc(acc, w, x, ::Type) = acc

# Exact-match cache of the value-level filter results across ForwardDiff chunk passes:
# every chunk re-runs the likelihood with identical values (only the seeded partials
# differ), so the K²-per-row forward/backward work is done once and later chunks only
# contract. Keys compare values bit-for-bit, recursively through nested Duals.
# ponytail: one global table under a lock, emptied when full; per-thread tables if the lock shows up in profiles.
const _HMM_ADJ_CACHE = Dict{UInt, Any}()
const _HMM_ADJ_LOCK = ReentrantLock()
# Bound on the total bytes of the cached entries; the table is emptied when it would be exceeded.
const _HMM_ADJ_CACHE_MAXBYTES = 256 * 2^20
const _HMM_ADJ_CACHE_BYTES = Ref(0)
const _HMM_ADJ_CACHE_ON = Ref(true)

@inline _vhash(x::ForwardDiff.Dual, h::UInt) = foldl((hh, p) -> _vhash(p, hh), ForwardDiff.partials(x).values; init = _vhash(ForwardDiff.value(x), h))
@inline _vhash(x::Real, h::UInt) = hash(x, h)
@inline _vsame(a::ForwardDiff.Dual, b::ForwardDiff.Dual) = _vsame(ForwardDiff.value(a), ForwardDiff.value(b)) &&
    all(map(_vsame, ForwardDiff.partials(a).values, ForwardDiff.partials(b).values))
@inline _vsame(a::Real, b::Real) = isequal(a, b)
@inline _vsame(a, b) = false

function _hmm_adj_hash(key::Vector, shape::Vector{Int})
    h = hash(shape)
    for x in key
        h = _vhash(x, h)
    end
    return h
end

function _hmm_adj_lookup(key::Vector, shape::Vector{Int})
    h = _hmm_adj_hash(key, shape)
    hit = lock(_HMM_ADJ_LOCK) do
        get(_HMM_ADJ_CACHE, h, nothing)
    end
    hit !== nothing && hit[1] == shape && length(hit[2]) == length(key) &&
        all(i -> _vsame(hit[2][i], key[i]), eachindex(key)) && return (h, hit[3])
    return (h, nothing)
end

_adj_bytes(x) = sizeof(x)
_adj_bytes(x::Union{Tuple, AbstractVector{<:AbstractArray}}) = sum(_adj_bytes, x; init = 0)

function _hmm_adj_store!(h::UInt, key, shape, res)
    nb = sizeof(key) + sizeof(shape) + _adj_bytes(res)
    nb > _HMM_ADJ_CACHE_MAXBYTES ÷ 8 && return res
    lock(_HMM_ADJ_LOCK) do
        if _HMM_ADJ_CACHE_BYTES[] + nb > _HMM_ADJ_CACHE_MAXBYTES
            empty!(_HMM_ADJ_CACHE)
            _HMM_ADJ_CACHE_BYTES[] = 0
        end
        _HMM_ADJ_CACHE[h] = (shape, key, res)
        _HMM_ADJ_CACHE_BYTES[] += nb
    end
    return res
end

# Distinct transition-matrix objects over consecutive rows: group[t] indexes `reps`.
function _hmm_adj_groups(Ps::AbstractVector)
    group = Vector{Int}(undef, length(Ps))
    reps = Int[]
    for t in eachindex(Ps)
        if t == 1 || Ps[t] !== Ps[t - 1]
            push!(reps, t)
        end
        group[t] = length(reps)
    end
    return group, reps
end

# Forward filter only (Float64 log-likelihood), on collected rows: Ps[t] propagates into
# row t, Ev[:, t] are the emission log-densities of the observed rows.
function _hmm_dt_forward_ll(v0::AbstractVector, Ps::AbstractVector, Ev::AbstractMatrix, observed::AbstractVector{Bool})
    K = length(v0)
    v = Vector{Float64}(v0)
    u = similar(v)
    lw = similar(v)
    ll, lost = 0.0, _hmm_floor(Float64)
    inlog() = _hmm_log_filter(v0, (t, i, j) -> Ps[t][i, j], (k, t) -> Ev[k, t], observed, Float64)[1]
    @inbounds for t in eachindex(Ps)
        P = Ps[t]
        for j in 1:K
            a = 0.0
            for i in 1:K
                a += P[i, j] * v[i]
            end
            u[j] = a
        end
        _hmm_forward_step!(v, u, lw, Ev, t, observed[t]) || return inlog()
        observed[t] || continue
        lost = _hmm_lost(lost, u, view(Ev, :, t), lw[1])
        ll += lw[1]
    end
    return lost > _hmm_lost_max(Float64) ? inlog() : ll
end

# The filters lose weights below e^-700 (Float32: e^-87) of the row's likelihood. A later row needs a lost
# state only if the states ahead (almost) never return to it and the data prefer it by about as much;
# the individual is then filtered in log space. `lost` is the log of a bound on what all lost paths
# contribute relative to the computed likelihood. A row (propagated weights `u`, emission log densities
# `e`, log-likelihood `L`) passes it on, at the odds of the emission, only to states that get less than
# e^140 (e^17) times as much from the filter: in the others it can no longer matter.
_hmm_floor(::Type{T}) where {T} = max(-700.0, log(floatmin(_base_float(T))))
_hmm_lost_max(::Type{T}) where {T} = _hmm_floor(T) / 5
@inline function _hmm_lost(lost, u, e, L::T, cut = _hmm_floor(T)) where {T}
    gain, reached = -Inf, exp(lost - _hmm_lost_max(T))
    for k in eachindex(e)
        _primal(u[k]) > reached || (gain = max(gain, _primal(e[k]) - _primal(L)))
    end
    return max(lost + gain, cut)
end

# Forward and backward pass in log space with step matrices P(t, i, j) and log emissions e(k, t):
# (ll, v̄0, ē), the adjoints of the log-likelihood as in the filters. `add!(t, i, j, w)` receives
# those of P(t, i, j): forward weight of state i before row t times backward weight of entering j.
function _hmm_log_filter(v0, P, e, observed, ::Type{V}, add! = nothing) where {V}
    K, n = length(v0), length(observed)
    lg(x) = _primal(x) > 0 ? convert(V, _hmm_log(x)) : convert(V, -Inf)
    em(k, t) = observed[t] ? convert(V, e(k, t)) : zero(V)
    ex(x) = exp(_primal(x) > 600 ? convert(V, 600) : x)   # finite where a zero entry blocks a far better path
    # log P(t, ⋅, ⋅), recomputed only where an entry changes: most rows share one matrix
    Pt, lP = fill(convert(V, NaN), K, K), Matrix{V}(undef, K, K)
    step!(t) = for j in 1:K, i in 1:K
        p = convert(V, P(t, i, j))
        p === Pt[i, j] || (Pt[i, j] = p; lP[i, j] = lg(p))
    end
    a = Matrix{V}(undef, K, n + 1)
    a[:, 1] .= lg.(v0)
    w, z = zeros(V, K), zeros(V, K)
    for t in 1:n
        step!(t)
        for j in 1:K
            z .= view(a, :, t) .+ view(lP, :, j)
            a[j, t + 1] = _hmm_logsumexp(z) + em(j, t)
        end
    end
    ll = _hmm_logsumexp(a[:, n + 1])
    vbar, Ebar = zeros(V, K), zeros(V, K, n)
    (add! === nothing || !isfinite(ll)) && return (ll, vbar, Ebar)
    b = zeros(V, K)
    for t in n:-1:1
        step!(t)
        for j in 1:K
            w[j] = b[j] + em(j, t)
            Ebar[j, t] = exp(a[j, t + 1] + b[j] - ll)   # P(state j in row t | data)
            for i in 1:K
                add!(t, i, j, ex(a[i, t] + w[j] - ll))
            end
        end
        for i in 1:K
            z .= view(lP, i, :) .+ w
            b[i] = _hmm_logsumexp(z)
        end
    end
    vbar .= ex.(b .- ll)
    return (ll, vbar, Ebar)
end

# Shared update of the filtered state from the propagated (unnormalized) u. For an
# observed row the row's log-likelihood is left in lw[1]. Returns false on a
# non-finite likelihood.
@inline function _hmm_forward_step!(v, u, lw, Ev, t, obs::Bool)
    K = length(v)
    s = sum(u)
    if obs
        @inbounds for k in 1:K
            lw[k] = _hmm_log(u[k] / s) + Ev[k, t]
        end
        L = _hmm_logsumexp(lw)
        isfinite(L) || return false
        @inbounds for k in 1:K
            v[k] = lw[k] - L > -700.0 ? exp(lw[k] - L) : 0.0
        end
        lw[1] = L
    else
        @inbounds for k in 1:K
            v[k] = u[k] / s
        end
    end
    return true
end

# Cached value-level results for one individual: (ll, v̄0, P̄ per group, ē as K × n).
# Ev holds the emission logpdf values (columns of unobserved rows are ignored).
function _hmm_dt_adjoint_values(
        v0::AbstractVector, Ps::AbstractVector, Ev::AbstractMatrix, observed::AbstractVector{Bool},
        group, reps, ::Type{T}
    ) where {Tg, V, N, T <: ForwardDiff.Dual{Tg, V, N}}
    n = length(Ps)
    K = length(v0)
    key = V[]
    sizehint!(key, K + K * K * length(reps) + K * count(observed))
    for i in 1:K
        push!(key, _adj_val(v0[i], T))
    end
    for r in reps, j in 1:K, i in 1:K
        push!(key, _adj_val(Ps[r][i, j], T))
    end
    for t in 1:n
        observed[t] || continue
        for k in 1:K
            push!(key, Ev[k, t])
        end
    end
    # Nested Duals (Laplace Hessians) never repeat across chunks: no caching there.
    (_HMM_ADJ_CACHE_ON[] && V <: AbstractFloat) || return _hmm_dt_filter_values(key, group, reps, observed, K, V)
    shape = vcat(K, n, group, Int.(observed))
    h, res = _hmm_adj_lookup(key, shape)
    res === nothing || return res
    return _hmm_adj_store!(h, key, shape, _hmm_dt_filter_values(key, group, reps, observed, K, V))
end

# Partials of v0 and of the transition matrices, contracted with their adjoints.
function _hmm_dt_contract_vP(
        acc, vbar0, Pbars, v0, Ps, reps, ::Type{T}
    ) where {Tg, V, N, T <: ForwardDiff.Dual{Tg, V, N}}
    K = length(v0)
    # match the tag, not T: these inputs may lack inner Dual levels that T has
    if eltype(v0) <: ForwardDiff.Dual{Tg}
        @inbounds for i in 1:K
            acc = _adj_acc(acc, vbar0[i], v0[i], T)
        end
    end
    if eltype(eltype(Ps)) <: ForwardDiff.Dual{Tg}
        @inbounds for (g, r) in enumerate(reps), j in 1:K, i in 1:K
            acc = _adj_acc(acc, Pbars[g][i, j], Ps[r][i, j], T)
        end
    end
    return acc
end

# Emission rebuilt on the value level, for families whose constructor takes exactly
# `params(d)` (wrappers such as truncated or censored ones do not); else nothing.
const _HMMStripFamilies = Union{
    Normal, LogNormal, Poisson, Bernoulli, Exponential, Gamma, Beta, NegativeBinomial, Weibull,
}
function _hmm_em_strip(d::_HMMStripFamilies, ::Type{T}) where {T}
    ps = Distributions.params(d)
    all(p -> p isa Union{AbstractFloat, ForwardDiff.Dual}, ps) || return nothing
    return Base.typename(typeof(d)).wrapper(map(p -> _adj_val(p, T), ps)...; check_args = false)
end
_hmm_em_strip(::Any, ::Type) = nothing

struct _HMMEmTag end

# Σ_t ē[k, t] ∂logpdf(d_k, y_t)/∂θ for an emission shared by all rows: differentiate with
# respect to its m distribution parameters (m-partial Duals) and chain to θ once.
function _hmm_em_contract(acc, d, ys, rows, ebar_k, ::Type{T}) where {Tg, V, N, T <: ForwardDiff.Dual{Tg, V, N}}
    ps = Distributions.params(d)
    m = length(ps)
    TE = typeof(ForwardDiff.Tag(_HMMEmTag(), V))
    dd = Base.typename(typeof(d)).wrapper(
        ntuple(i -> ForwardDiff.Dual{TE}(_adj_val(ps[i], T), ntuple(j -> V(i == j), m)), m)...;
        check_args = false   # Dual(1.0, 1.0) <= 1 is false
    )
    G = ntuple(_ -> zero(V), m)
    for (t, i) in enumerate(rows)
        w = ebar_k[t]
        iszero(w) && continue
        lp = _outcome_logpdf(dd, ys[i])
        G = G .+ w .* ForwardDiff.partials(lp).values
    end
    for i in 1:m
        acc = _adj_acc(acc, G[i], ps[i], T)
    end
    return acc
end

# Value-level filter and reverse pass on the flattened inputs `x` = [v0; P per group; e of
# the observed rows]. Returns (ll, v̄0, P̄ per group, ē as K × n).
function _hmm_dt_filter_values(x::Vector{V}, group, reps, observed, K::Int, ::Type{V}) where {V}
    n = length(group)
    Pv(g, i, j) = x[K + (g - 1) * K * K + (j - 1) * K + i]
    eoff = Vector{Int}(undef, n)
    o = K + K * K * length(reps)
    for t in 1:n
        eoff[t] = o
        observed[t] && (o += K)
    end
    vs = Matrix{V}(undef, K, n + 1)
    qs = Matrix{V}(undef, K, n)
    ss = Vector{V}(undef, n)
    vs[:, 1] .= view(x, 1:K)
    ll, lost = zero(V), _hmm_floor(V)
    u = Vector{V}(undef, K)
    lw = Vector{V}(undef, K)
    Ebar = zeros(V, K, n)
    Pbars = [zeros(V, K, K) for _ in reps]
    inlog() = begin
        l, v̄, ē = _hmm_log_filter(
            view(x, 1:K), (t, i, j) -> Pv(group[t], i, j), (k, t) -> x[eoff[t] + k], observed, V,
            (t, i, j, w) -> (Pbars[group[t]][i, j] += w)
        )
        (l, v̄, Pbars, ē)
    end
    @inbounds for t in 1:n
        g = group[t]
        for j in 1:K
            acc = zero(V)
            for i in 1:K
                acc += Pv(g, i, j) * vs[i, t]
            end
            u[j] = acc
        end
        s = sum(u)
        ss[t] = s
        for j in 1:K
            qs[j, t] = u[j] / s
        end
        if observed[t]
            for k in 1:K
                lw[k] = _hmm_log(qs[k, t]) + x[eoff[t] + k]
            end
            L = _hmm_logsumexp(lw)
            isfinite(L) || return inlog()
            lost = _hmm_lost(lost, u, view(x, eoff[t] .+ (1:K)), L)
            ll += L
            for k in 1:K
                vs[k, t + 1] = lw[k] - L > -700.0 ? exp(lw[k] - L) : zero(V)
            end
        else
            for k in 1:K
                vs[k, t + 1] = qs[k, t]
            end
        end
    end
    lost > _hmm_lost_max(V) && return inlog()
    vbar = zeros(V, K)
    qbar = Vector{V}(undef, K)
    ubar = Vector{V}(undef, K)
    @inbounds for t in n:-1:1
        if observed[t]
            c = zero(V)
            for m in 1:K
                c += vbar[m] * vs[m, t + 1]
            end
            for k in 1:K
                lwbar = vs[k, t + 1] * (one(V) + vbar[k] - c)
                Ebar[k, t] = lwbar
                qbar[k] = iszero(_primal(qs[k, t])) ? zero(V) : _hmm_div(lwbar, qs[k, t])
            end
        else
            for k in 1:K
                qbar[k] = vbar[k]
            end
        end
        d = zero(V)
        for m in 1:K
            d += qbar[m] * qs[m, t]
        end
        for j in 1:K
            ubar[j] = (qbar[j] - d) / ss[t]
        end
        g = group[t]
        Pb = Pbars[g]
        for j in 1:K, i in 1:K
            Pb[i, j] += vs[i, t] * ubar[j]
        end
        for i in 1:K
            a = zero(V)
            for j in 1:K
                a += Pv(g, i, j) * ubar[j]
            end
            vbar[i] = a
        end
    end
    return (ll, vbar, Pbars, Ebar)
end
