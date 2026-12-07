using Distributions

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
