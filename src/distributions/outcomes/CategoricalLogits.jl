export CategoricalLogits, CategoricalLogitsSequence

using Distributions, Random
using StatsFuns: logsumexp, softmax

"""
    CategoricalLogits(logits::AbstractVector{<:Real}) <: DiscreteUnivariateDistribution

Categorical distribution on `1:length(logits)` with probabilities `softmax(logits)`,
parametrised by unnormalised log-probabilities (for example the output of a network without
a final softmax layer). It equals `Categorical(softmax(logits))`, but it computes one
`logsumexp` at construction and no probability vector, which is cheaper under ForwardDiff.
For a vector cell of tokens that share one set of logits,
`product_distribution(fill(CategoricalLogits(logits), L))` normalises once.

Implements `logpdf`, `pdf`, `cdf`, `quantile`, `rand`, `mode`, `mean`, `var`, `minimum`,
`maximum`, `ncategories` and `probs`. The logits are not validated or copied.

```julia
@formulas begin
    token ~ CategoricalLogits(DEC(vcat(η, t), ζ))
end
```

See also [`CategoricalLogitsSequence`](@ref) for a vector cell of tokens.
"""
struct CategoricalLogits{V <: AbstractVector{<:Real}, T <: Real} <: DiscreteUnivariateDistribution
    logits::V
    lse::T # computed once, so `product_distribution(fill(d, L))` normalises once
    function CategoricalLogits(logits::AbstractVector{<:Real})
        lse = logsumexp(logits)
        return new{typeof(logits), typeof(lse)}(logits, lse)
    end
end

Distributions.ncategories(d::CategoricalLogits) = length(d.logits)
Distributions.minimum(::CategoricalLogits) = 1
Distributions.maximum(d::CategoricalLogits) = length(d.logits)
Distributions.probs(d::CategoricalLogits) = softmax(d.logits)

# log softmax(z)_k = z_k - log Σ_j exp(z_j), the standard log-softmax identity
# (Goodfellow, Bengio and Courville 2016, Deep Learning, Sec. 6.2.2.3).
# Concrete number types, not `Real`: `Real` would be ambiguous with Symbolics' methods for `Num`.
const _CLNumber = Union{Integer, AbstractFloat}

Distributions.logpdf(d::CategoricalLogits, k::_CLNumber) =
    insupport(d, k) ? d.logits[Int(k)] - d.lse : oftype(d.lse, -Inf)

function Distributions.cdf(d::CategoricalLogits, x::_CLNumber)
    p = probs(d)
    return sum(view(p, 1:clamp(floor(Int, x), 0, length(p))); init = zero(eltype(p)))
end

Distributions.quantile(d::CategoricalLogits, q::_CLNumber) =
    something(findfirst(>=(q), cumsum(probs(d))), length(d.logits))

Distributions.mode(d::CategoricalLogits) = argmax(d.logits)
Distributions.mean(d::CategoricalLogits) = sum(k * p for (k, p) in enumerate(probs(d)))
function Distributions.var(d::CategoricalLogits)
    p = probs(d)
    m = sum(k * pk for (k, pk) in enumerate(p))
    return sum((k - m)^2 * pk for (k, pk) in enumerate(p))
end

Base.rand(rng::AbstractRNG, d::CategoricalLogits) =
    rand(rng, Categorical(probs(d); check_args = false))

"""
    CategoricalLogitsSequence(logits::AbstractMatrix{<:Real}) <: DiscreteMultivariateDistribution

Joint distribution of a vector of `size(logits, 2)` independent categorical tokens, where
position `j` has probabilities `softmax(logits[:, j])` on `1:size(logits, 1)`. Use it for a
vector cell holding the token ids of one text. It equals
`product_distribution([Categorical(softmax(c)) for c in eachcol(logits)])` with one
`logsumexp` per position.

`logpdf(d, ids)` sums the per-position log-probabilities; `rand` returns a vector of ids;
`mean`, `var` and `mode` are per position.
In a fit, a cell with `missing` entries (padding) is scored on its observed positions.

```julia
@formulas begin
    tokens ~ CategoricalLogitsSequence(reshape(DEC(η, ζ), V, L))
end
```

See also [`CategoricalLogits`](@ref).
"""
struct CategoricalLogitsSequence{M <: AbstractMatrix{<:Real}} <: DiscreteMultivariateDistribution
    logits::M
end

Base.length(d::CategoricalLogitsSequence) = size(d.logits, 2)
Distributions.ncategories(d::CategoricalLogitsSequence) = size(d.logits, 1)

# Per-position `CategoricalLogits`, for marginal-based post-fit tools.
_positions(d::CategoricalLogitsSequence) = [CategoricalLogits(c) for c in eachcol(d.logits)]

function Distributions._logpdf(d::CategoricalLogitsSequence, x::AbstractVector{<:Real})
    Z = d.logits
    s = zero(float(eltype(Z)))
    for j in eachindex(x)
        k = x[j]
        (isinteger(k) && 1 <= k <= size(Z, 1)) || return oftype(s, -Inf)
        s += Z[Int(k), j] - logsumexp(view(Z, :, j))
    end
    return s
end

function Distributions._rand!(rng::AbstractRNG, d::CategoricalLogitsSequence, x::AbstractVector{<:Real})
    for (j, c) in enumerate(eachcol(d.logits))
        x[j] = rand(rng, CategoricalLogits(c))
    end
    return x
end

Distributions.mean(d::CategoricalLogitsSequence) = map(mean, _positions(d))
Distributions.var(d::CategoricalLogitsSequence) = map(var, _positions(d))
Distributions.mode(d::CategoricalLogitsSequence) = map(mode, _positions(d))
