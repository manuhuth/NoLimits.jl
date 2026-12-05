export ContinuousTimeObservedStatesMarkovModel

using Distributions, Random

"""
    ContinuousTimeObservedStatesMarkovModel(transition_matrix, initial_dist, Δt)
    ContinuousTimeObservedStatesMarkovModel(transition_matrix, initial_dist, Δt, state_labels)
    <: Distribution{Univariate, Discrete}

A continuous-time Markov model with observed states. State propagation is performed
via the matrix exponential `exp(Q · Δt)` where `Q` is the rate matrix (generator). Unlike the
CT-HMM variants, the latent state is directly observable when a single state label is provided.

Implements the `Distributions.jl` interface (`logpdf`, `pdf`, `rand`, `mean`, `var`, `cdf`).
Used as an observation distribution in `@formulas` blocks.

# Arguments
- `transition_matrix::AbstractMatrix{<:Real}`: rate matrix (generator) of shape
  `(n_states, n_states)`. Off-diagonal entries must be non-negative; each row must sum to zero
  within `1e-8` times its largest absolute entry.
- `initial_dist::Distributions.Categorical`: prior over states at the **previous** observation
  time. (Same convention as CT-HMM variants.)
- `Δt::Real`: time elapsed since the previous observation.
- `state_labels::Vector{T}`: maps state index → label. Defaults to `[1, 2, ..., n_states]`.
- `propagation_mode::Symbol`: `:auto` (default), `:expv`, or `:pathsum`. Controls how
  `exp(Q · Δt)` is computed. See `ContinuousTimeDiscreteStatesHMM` for details.

# Missing data
When the observation is `missing`, the predicted state distribution (via `exp(Q·Δt)`) is
propagated forward without a likelihood contribution.
"""
struct ContinuousTimeObservedStatesMarkovModel{
        M <: AbstractMatrix{<:Real},
        D <: Distributions.Categorical,
        T,
        Δ <: Real,
    } <: Distribution{Univariate, Discrete}
    n_states::Int
    transition_matrix::M
    initial_dist::D
    Δt::Δ
    state_labels::Vector{T}
    propagation_mode::Symbol
end

# --- Constructors ---

function ContinuousTimeObservedStatesMarkovModel(
        transition_matrix::AbstractMatrix{<:Real},
        initial_dist::Distributions.Categorical,
        Δt::Real,
        state_labels::Vector{T};
        propagation_mode::Symbol = :auto
    ) where {T}
    _ct_hmm_validate_mode(propagation_mode)
    n_states = size(transition_matrix, 1)
    size(transition_matrix, 2) == n_states ||
        error("transition_matrix must be square, got $(size(transition_matrix)).")
    length(initial_dist.p) == n_states ||
        error(
        "length(initial_dist.p) must equal n_states ($n_states), " *
            "got $(length(initial_dist.p))."
    )
    length(state_labels) == n_states ||
        error(
        "length(state_labels) must equal n_states ($n_states), " *
            "got $(length(state_labels))."
    )
    allunique(state_labels) ||
        error("state_labels must be unique, got $(state_labels).")
    isfinite(Δt) ||
        error("Δt must be finite for a continuous-time Markov model; got $(Δt). Check the time column for NaN or Inf values.")
    Δt >= 0 ||
        error("Δt must be nonnegative for a continuous-time Markov model; got $(Δt). Check that observation times are sorted within each individual.")
    _hmm_check_generator_matrix(transition_matrix)
    return ContinuousTimeObservedStatesMarkovModel(
        n_states, transition_matrix, initial_dist, Δt, state_labels, propagation_mode
    )
end

# Default constructor: integer labels 1..n_states
function ContinuousTimeObservedStatesMarkovModel(
        transition_matrix::AbstractMatrix{<:Real},
        initial_dist::Distributions.Categorical,
        Δt::Real;
        propagation_mode::Symbol = :auto
    )
    n_states = size(transition_matrix, 1)
    return ContinuousTimeObservedStatesMarkovModel(
        transition_matrix, initial_dist, Δt, collect(1:n_states);
        propagation_mode = propagation_mode
    )
end

@inline _omm_is_observed_markov_dist(::ContinuousTimeObservedStatesMarkovModel) = true

# --- Hidden state probabilities (shared interface with HMM variants) ---

"""
    probabilities_hidden_states(dist::ContinuousTimeObservedStatesMarkovModel) -> Vector

Marginal prior probabilities of the state at the current observation time, propagated from
`dist.initial_dist` via `exp(Q · Δt)`. Reuses the CT-HMM propagation kernel.
"""
function probabilities_hidden_states(dist::ContinuousTimeObservedStatesMarkovModel)
    return _ct_hmm_probabilities_hidden_states(
        dist.transition_matrix, dist.initial_dist.p, dist.Δt;
        mode = dist.propagation_mode
    )
end

# ─── Shared observed-states interface (DT + CT) ──────────────────────────────
# Everything below the propagation kernel is identical for the discrete- and
# continuous-time observed-states models: the state IS the observation, so
# posterior/logpdf/moments only touch `state_labels`, `n_states`, and
# `probabilities_hidden_states(dist)` (the per-type propagation). Defined once
# against the Union — this file is included after both types exist.
const _ObservedStatesMarkovModel = Union{
    DiscreteTimeObservedStatesMarkovModel, ContinuousTimeObservedStatesMarkovModel,
}

"""
    posterior_hidden_states(dist, y)

For a scalar observed state `y`, returns the one-hot posterior after observing that state.

A label that is not in `state_labels` is treated as an impossible observation: `logpdf`
returns `-Inf` and the posterior is the all-zero vector. This is deliberate, so a single
unrecognised row does not abort a fit; check `get_residuals`/the objective for `-Inf` if
you suspect a data-entry mistake.
"""
function posterior_hidden_states(dist::_ObservedStatesMarkovModel, y)
    idx = _omm_scalar_observation_index(dist.state_labels, y)
    p = probabilities_hidden_states(dist)
    T = eltype(p)
    post = zeros(T, dist.n_states)
    idx === nothing && return post
    post[idx] = one(T)
    return post
end

function posterior_hidden_states(
        dist::_ObservedStatesMarkovModel, y::AbstractVector
    )
    _omm_scalar_observation_index(dist.state_labels, y)
    return zeros(eltype(probabilities_hidden_states(dist)), dist.n_states)
end

# Combined accessor sharing the single propagation (`exp(QΔt)` for CT, one
# transition step for DT) between logpdf and posterior; reuses the EXACT ops of
# the methods above (bit-identical — the one-hot posterior does not depend on p
# beyond its eltype).
function _hmm_logpdf_and_posterior(dist::_ObservedStatesMarkovModel, y)
    idx = _omm_scalar_observation_index(dist.state_labels, y)
    p = probabilities_hidden_states(dist)
    T = eltype(p)
    post = zeros(T, dist.n_states)
    idx === nothing && return (-Inf, post)
    post[idx] = one(T)
    return (log(p[idx]), post)
end

function _hmm_logpdf_and_posterior(
        dist::_ObservedStatesMarkovModel, y::AbstractVector
    )
    _omm_scalar_observation_index(dist.state_labels, y)
    return (-Inf, zeros(eltype(probabilities_hidden_states(dist)), dist.n_states))
end

# --- Distributions.jl interface ---

function Distributions.logpdf(dist::_ObservedStatesMarkovModel, y)
    idx = _omm_scalar_observation_index(dist.state_labels, y)
    idx === nothing && return -Inf
    p = probabilities_hidden_states(dist)
    return log(p[idx])
end

function Distributions.logpdf(
        dist::_ObservedStatesMarkovModel, y::AbstractVector
    )
    _omm_scalar_observation_index(dist.state_labels, y)
    return -Inf
end

Distributions.pdf(dist::_ObservedStatesMarkovModel, y) = exp(logpdf(dist, y))

# --- Aqua ambiguity disambiguation -------------------------------------------
# These types are `Distribution{Univariate,Discrete}`, and their scalar-label
# `logpdf`/`pdf` take an untyped `y` (labels may be non-`Real`). That is
# ambiguous with Distributions' generic array overloads (0-dim, n-dim, nested)
# and `pdf(::UnivariateDistribution, ::Real)`. Real scalars and 1-d vectors
# already dispatch to the methods above; these forward the remaining array
# shapes to the untyped handler (via `invoke`, to avoid self-recursion) so
# behavior is identical — the observation pipeline never constructs them.
# (The Union stays STRICTLY more specific than the foreign methods' abstract
# first argument, so no crossed-specificity ambiguities arise.)
function Distributions.logpdf(
        dist::_ObservedStatesMarkovModel,
        y::AbstractArray{<:Real, 0}
    )
    return invoke(
        Distributions.logpdf, Tuple{_ObservedStatesMarkovModel, Any}, dist, y
    )
end
function Distributions.logpdf(
        dist::_ObservedStatesMarkovModel,
        y::AbstractArray{<:Real}
    )
    return invoke(
        Distributions.logpdf, Tuple{_ObservedStatesMarkovModel, Any}, dist, y
    )
end
function Distributions.logpdf(
        dist::_ObservedStatesMarkovModel,
        y::AbstractArray{<:AbstractArray{<:Real, 0}}
    )
    return invoke(
        Distributions.logpdf, Tuple{_ObservedStatesMarkovModel, Any}, dist, y
    )
end
function Distributions.pdf(dist::_ObservedStatesMarkovModel, y::Real)
    return exp(logpdf(dist, y))
end
function Distributions.pdf(
        dist::_ObservedStatesMarkovModel,
        y::AbstractArray{<:Real, 0}
    )
    return exp(logpdf(dist, y))
end
function Distributions.pdf(
        dist::_ObservedStatesMarkovModel,
        y::AbstractArray{<:Real}
    )
    return exp(logpdf(dist, y))
end
function Distributions.pdf(
        dist::_ObservedStatesMarkovModel,
        y::AbstractArray{<:AbstractArray{<:Real, 0}}
    )
    return exp(logpdf(dist, y))
end

function Distributions.rand(rng::AbstractRNG, dist::_ObservedStatesMarkovModel)
    p = probabilities_hidden_states(dist)
    idx = rand(rng, Categorical(p))
    return dist.state_labels[idx]
end

# mean/var/cdf only defined for numeric (Real) label types
function Distributions.mean(dist::_ObservedStatesMarkovModel)
    T = eltype(dist.state_labels)
    T <: Real || throw(
        ArgumentError(
            "mean is not defined for $(nameof(typeof(dist))) with label type $T. " *
                "Only Real-valued labels are supported."
        )
    )
    p = probabilities_hidden_states(dist)
    return sum(p[k] * dist.state_labels[k] for k in 1:(dist.n_states))
end

function Distributions.var(dist::_ObservedStatesMarkovModel)
    T = eltype(dist.state_labels)
    T <: Real || throw(
        ArgumentError(
            "var is not defined for $(nameof(typeof(dist))) with label type $T. " *
                "Only Real-valued labels are supported."
        )
    )
    p = probabilities_hidden_states(dist)
    μ = sum(p[k] * dist.state_labels[k] for k in 1:(dist.n_states))
    return sum(p[k] * (dist.state_labels[k] - μ)^2 for k in 1:(dist.n_states))
end

function Distributions.cdf(dist::_ObservedStatesMarkovModel, y::Real)
    T = eltype(dist.state_labels)
    T <: Real || throw(
        ArgumentError(
            "cdf is not defined for $(nameof(typeof(dist))) with label type $T. " *
                "Only Real-valued labels are supported."
        )
    )
    p = probabilities_hidden_states(dist)
    return sum(
        (p[k] for k in 1:(dist.n_states) if dist.state_labels[k] <= y);
        init = zero(eltype(p))
    )
end

# Without this the generic Distributions fallback tries to iterate the model and reports
# an unrelated MethodError (#213). Only ordered numeric labels have a quantile.
function Distributions.quantile(dist::_ObservedStatesMarkovModel, p::Real)
    T = eltype(dist.state_labels)
    T <: Real || throw(
        ArgumentError(
            "quantile is not defined for $(nameof(typeof(dist))) with label type $T. " *
                "Only Real-valued labels are supported."
        )
    )
    0 <= p <= 1 || throw(DomainError(p, "quantile probability must be in [0, 1]."))
    order = sortperm(dist.state_labels)
    probs = probabilities_hidden_states(dist)
    acc = zero(eltype(probs))
    for k in order
        acc += probs[k]
        acc >= p && return dist.state_labels[k]
    end
    return dist.state_labels[last(order)]
end

function Distributions.params(dist::ContinuousTimeObservedStatesMarkovModel)
    return (dist.transition_matrix, dist.initial_dist, dist.Δt, dist.state_labels)
end

Base.length(dist::_ObservedStatesMarkovModel) = 1
