# Internal helpers shared by MVDiscreteTimeHMM and MVContinuousTimeHMM.
# Not exported.

using Distributions, LinearAlgebra

# ---------------------------------------------------------------------------
# Number of outcomes
# ---------------------------------------------------------------------------

_mv_n_outcomes(dists::Tuple) = length(dists)
_mv_n_outcomes(dist::Distribution{Multivariate}) = length(dist)

# ---------------------------------------------------------------------------
# Emission logpdf
# ---------------------------------------------------------------------------

# A row is prepared once, before the per-state emission terms: `(vals, mask)` with
# concrete values (a missing entry becomes zero) and an observed mask, or `(y, nothing)`
# when the element type has no `Missing`. Copies of a `Union{Missing}` vector inside the
# differentiated region aborted Enzyme reverse mode (#527).
@inline _mv_prepare_row(y::AbstractVector) = Missing <: eltype(y) ? _mv_mask_row(y) : (y, nothing)

function _mv_mask_row(y::AbstractVector)
    S = nonmissingtype(eltype(y))
    V = S === Union{} ? Float64 : S
    filler = isconcretetype(V) ? zero(V) : false   # never read
    n = length(y)
    vals = Vector{V}(undef, n)
    mask = Vector{Bool}(undef, n)
    @inbounds for m in 1:n
        ym = y[m]
        mask[m] = !ismissing(ym)
        vals[m] = ismissing(ym) ? filler : ym
    end
    return (vals, mask)
end

# Element type of the emission log-densities, for the zero of a missing component.
@inline _mv_term_type(dists::Tuple) = float(promote_type(map(Distributions.partype, dists)...))

# Conditionally independent emissions: inner element is a Tuple of M scalar
# distributions. A missing component contributes `zero(T)`.
#
# The sum is unrolled at compile time into a straight-line left fold,
#     acc = reduce_first(add_sum, term(dists[1], ...))
#     acc = add_sum(acc, term(dists[m], ...))      for m = 2, ..., M
# with a literal index m, so the element type of `dists[m]` and of its logpdf
# is static at every step. (The former `sum(ntuple(m -> ... dists[m] ..., Val(M)))`
# compiled the closure for a runtime `m`; on a heterogeneous tuple such as
# 9 Bernoulli + 2 Normal that is not inferable, so every element and every
# ForwardDiff.Dual result was boxed.) Adding `zero(T)` leaves every value unchanged.
# A recursive fold is deliberately avoided: its accumulator is a small Union
# (missing vs. observed), which gets union-split at every recursive call and makes
# the inlined code grow exponentially in M.
@inline _mv_emission_term(d, vals, ::Nothing, m, ::Type{T}) where {T} = _outcome_logpdf(d, vals[m])
@inline _mv_emission_term(d, vals, mask, m, ::Type{T}) where {T} =
    mask[m] ? _outcome_logpdf(d, vals[m]) : zero(T)

@generated function _mv_emission_logpdf(dists::Tuple, row::Tuple)
    M = fieldcount(dists)
    M == 0 && return :(throw(ArgumentError("empty tuple of emission distributions")))
    body = Any[
        :((vals, mask) = row),
        :(T = _mv_term_type(dists)),
        :(acc = Base.reduce_first(Base.add_sum, _mv_emission_term(dists[1], vals, mask, 1, T))),
    ]
    for m in 2:M
        push!(body, :(acc = Base.add_sum(acc, _mv_emission_term(dists[$m], vals, mask, $m, T))))
    end
    push!(body, :(return acc))
    return Expr(:block, body...)
end

# Joint MvNormal emission: handles missings via analytic marginalization. `_logpdf_ad`
# keeps the off-diagonal covariance gradient under Enzyme reverse (#371).
function _mv_emission_logpdf(dist::MvNormal, row::Tuple)
    vals, mask = row
    mask === nothing && return _logpdf_ad(dist, vals)
    obs_idx = findall(mask)
    isempty(obs_idx) && return zero(float(Distributions.partype(dist)))
    y_obs = vals[obs_idx]
    length(obs_idx) == length(vals) && return _logpdf_ad(dist, y_obs)
    μ_obs = dist.μ[obs_idx]
    Σ_obs = Matrix(dist.Σ)[obs_idx, obs_idx]
    return _logpdf_ad(MvNormal(μ_obs, Σ_obs), y_obs)
end

# Other multivariate distributions: missings not supported.
function _mv_emission_logpdf(dist::Distribution{Multivariate}, row::Tuple)
    vals, mask = row
    mask === nothing || all(mask) || error(
        "Missing observations in multivariate HMM are only supported for " *
            "MvNormal emission distributions. Got $(typeof(dist))."
    )
    return _outcome_logpdf(dist, vals)
end

# Unprepared row (SAEM's emission probabilities).
_mv_emission_logpdf(d, y::AbstractVector) = _mv_emission_logpdf(d, _mv_prepare_row(y))

# ---------------------------------------------------------------------------
# Emission mean
# ---------------------------------------------------------------------------

_mv_emission_mean(dists::Tuple) = [mean(dists[m]) for m in eachindex(dists)]
_mv_emission_mean(dist::Distribution{Multivariate}) = mean(dist)

# ---------------------------------------------------------------------------
# Emission covariance
# ---------------------------------------------------------------------------

# Independent case: diagonal matrix of per-outcome variances.
_mv_emission_cov(dists::Tuple) = Diagonal([var(dists[m]) for m in eachindex(dists)])
_mv_emission_cov(dist::Distribution{Multivariate}) = cov(dist)

# ---------------------------------------------------------------------------
# Emission rand
# ---------------------------------------------------------------------------

_mv_emission_rand(rng, dists::Tuple) = [rand(rng, dists[m]) for m in eachindex(dists)]
_mv_emission_rand(rng, dist::Distribution{Multivariate}) = rand(rng, dist)

# A wrong-length observation used to surface as a BoundsError from inside an emission
# distribution (#207).
@inline function _mv_check_obs_length(hmm, y::AbstractVector)
    length(y) == hmm.n_outcomes ||
        error("Multivariate HMM expects an observation vector of length $(hmm.n_outcomes); got length $(length(y)).")
    return nothing
end
