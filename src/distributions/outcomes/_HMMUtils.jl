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
    @inbounds for i in 1:n
        s = zero(eltype(M))
        for j in 1:n
            m = M[i, j]
            # DomainError: an infeasible trial point scores -Inf instead of aborting a fit
            isfinite(m) ||
                throw(DomainError(m, "$(label)[$(i), $(j)] is $(m); transition probabilities must be finite."))
            _primal(m) >= 0 ||
                throw(DomainError(m, "$(label)[$(i), $(j)] is $(m); transition probabilities must be nonnegative."))
            s += m
        end
        isapprox(s, one(s); atol = _HMM_ROW_ATOL) ||
            throw(DomainError(s, "$(label) row $(i) sums to $(s); each row must sum to 1."))
    end
    return nothing
end

function _hmm_check_generator_matrix(Q::AbstractMatrix, label = "transition_matrix")
    n = size(Q, 1)
    @inbounds for i in 1:n
        s = zero(eltype(Q))
        scale = zero(eltype(Q))
        for j in 1:n
            q = Q[i, j]
            # non-finite rates come from overflowing parameters: a numeric (infeasible) point
            isfinite(q) || throw(
                DomainError(q, "$(label)[$(i), $(j)] is $(q); generator entries must be finite.")
            )
            i == j || _primal(q) >= 0 ||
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
# the row loop). Same primal ops as `_hmm_row_eval`, so values are bit-identical.
#
# Inputs: v0 initial probabilities; Ps[t] transition matrix of row t; Es[t] per-state
# emission logpdfs of row t (ignored when !observed[t]). Recursion per row:
#   u = Pᵀv, s = Σu, q = u/s; observed: lw = log q + e, L = lse(lw), v' = exp(lw - L), ll += L
#   missing: v' = q.
@inline _adj_val(x::ForwardDiff.Dual{Tg}, ::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N} =
    ForwardDiff.value(x)
@inline _adj_val(x, ::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N} = convert(V, x)

@inline function _adj_acc(acc, w, x::ForwardDiff.Dual{Tg}, ::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N}
    return acc + w * ForwardDiff.partials(x)
end
@inline _adj_acc(acc, w, x, ::Type) = acc

function _hmm_dt_filter_adjoint(
        v0::AbstractVector, Ps::AbstractVector, Es::AbstractVector,
        observed::AbstractVector{Bool}, ::Type{T}
    ) where {Tg, V, N, T <: ForwardDiff.Dual{Tg, V, N}}
    n = length(Ps)
    K = length(v0)
    vs = Matrix{V}(undef, K, n + 1)     # filtered probabilities, column t+1 after row t
    qs = Matrix{V}(undef, K, n)
    ss = Vector{V}(undef, n)
    @inbounds for i in 1:K
        vs[i, 1] = _adj_val(v0[i], T)
    end
    ll = zero(V)
    u = Vector{V}(undef, K)
    lw = Vector{V}(undef, K)
    @inbounds for t in 1:n
        P = Ps[t]
        for j in 1:K
            acc = zero(V)
            for i in 1:K
                acc += _adj_val(P[i, j], T) * vs[i, t]
            end
            u[j] = acc
        end
        s = sum(u)
        ss[t] = s
        for j in 1:K
            qs[j, t] = u[j] / s
        end
        if observed[t]
            e = Es[t]
            for k in 1:K
                lw[k] = _hmm_log(qs[k, t]) + _adj_val(e[k], T)
            end
            L = _hmm_logsumexp(lw)
            isfinite(L) || return T(-Inf)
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
    # Reverse pass. Pbar accumulates over consecutive rows sharing one matrix object and
    # is contracted with that matrix's partials when the object changes.
    acc = zero(ForwardDiff.Partials{N, V})
    vbar = zeros(V, K)
    qbar = Vector{V}(undef, K)
    ubar = Vector{V}(undef, K)
    Pbar = zeros(V, K, K)
    @inbounds for t in n:-1:1
        if observed[t]
            c = zero(V)
            for m in 1:K
                c += vbar[m] * vs[m, t + 1]
            end
            e = Es[t]
            for k in 1:K
                w = vs[k, t + 1]
                lwbar = w * (one(V) + vbar[k] - c)
                acc = _adj_acc(acc, lwbar, e[k], T)
                qbar[k] = iszero(qs[k, t]) ? zero(V) : lwbar / qs[k, t]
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
        P = Ps[t]
        for j in 1:K, i in 1:K
            Pbar[i, j] += vs[i, t] * ubar[j]
        end
        for i in 1:K
            a = zero(V)
            for j in 1:K
                a += _adj_val(P[i, j], T) * ubar[j]
            end
            vbar[i] = a
        end
        if t == 1 || Ps[t - 1] !== P
            if eltype(P) <: T
                for j in 1:K, i in 1:K
                    acc = _adj_acc(acc, Pbar[i, j], P[i, j], T)
                end
            end
            fill!(Pbar, zero(V))
        end
    end
    if eltype(v0) <: T
        @inbounds for i in 1:K
            acc = _adj_acc(acc, vbar[i], v0[i], T)
        end
    end
    return T(ll, acc)
end
