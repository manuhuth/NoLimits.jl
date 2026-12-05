# Internal helpers shared by HMM estimation and simulation paths.
# Not exported.

using Distributions

@inline _is_hmm_dist(::Any) = false
@inline _is_hmm_dist(::DiscreteTimeDiscreteStatesHMM) = true
@inline _is_hmm_dist(::ContinuousTimeDiscreteStatesHMM) = true
@inline _is_hmm_dist(::MVDiscreteTimeDiscreteStatesHMM) = true
@inline _is_hmm_dist(::MVContinuousTimeDiscreteStatesHMM) = true
@inline _is_hmm_dist(::DiscreteTimeObservedStatesMarkovModel) = true
@inline _is_hmm_dist(::ContinuousTimeObservedStatesMarkovModel) = true
@inline _is_hmm_dist(::CoarsedObservedStatesMarkovModel) = true

function _hmm_onehot_prior(n_states::Int, state::Int)
    probs = zeros(Float64, n_states)
    probs[state] = 1.0
    return Categorical(probs)
end

@inline _hmm_probs_to_categorical(probs) = Categorical(probs)

function _sanitize_hmm_probs(probs_in)
    probs = Float64.(probs_in)
    @inbounds for i in eachindex(probs)
        probs[i] = max(probs[i], 0.0)
    end
    s = sum(probs)
    (isfinite(s) && s > 0.0) || error("Invalid HMM state probabilities for simulation.")
    probs ./= s
    return probs
end

@inline function _hmm_with_initial_state(dist::DiscreteTimeDiscreteStatesHMM, state::Int)
    return DiscreteTimeDiscreteStatesHMM(
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_onehot_prior(dist.n_states, state)
    )
end

@inline function _hmm_with_initial_state(dist::ContinuousTimeDiscreteStatesHMM, state::Int)
    return ContinuousTimeDiscreteStatesHMM(
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_onehot_prior(dist.n_states, state),
        dist.Δt;
        propagation_mode = dist.propagation_mode
    )
end

@inline function _hmm_with_initial_state(dist::MVDiscreteTimeDiscreteStatesHMM, state::Int)
    return MVDiscreteTimeDiscreteStatesHMM(
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_onehot_prior(dist.n_states, state)
    )
end

@inline function _hmm_with_initial_state(
        dist::MVContinuousTimeDiscreteStatesHMM, state::Int
    )
    return MVContinuousTimeDiscreteStatesHMM(
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_onehot_prior(dist.n_states, state),
        dist.Δt;
        propagation_mode = dist.propagation_mode
    )
end

# The `_hmm_with_initial_probs` rebuilds run once per row inside the forward
# filter. They use the positional inner constructors (field types preserved):
# the outer validating constructors re-checked already-consistent sizes on
# every row and, with abstractly-typed signatures, returned abstractly-typed
# distributions — a runtime dispatch per row. Positional field-for-field
# rebuilds are also the Enzyme-friendly construction pattern.
@inline function _hmm_with_initial_probs(dist::DiscreteTimeDiscreteStatesHMM, probs)
    return DiscreteTimeDiscreteStatesHMM(
        dist.n_states,
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_probs_to_categorical(probs)
    )
end

@inline function _hmm_with_initial_probs(dist::ContinuousTimeDiscreteStatesHMM, probs)
    return ContinuousTimeDiscreteStatesHMM(
        dist.n_states,
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_probs_to_categorical(probs),
        dist.Δt,
        dist.propagation_mode
    )
end

@inline function _hmm_with_initial_probs(dist::MVDiscreteTimeDiscreteStatesHMM, probs)
    return MVDiscreteTimeDiscreteStatesHMM(
        dist.n_states,
        dist.n_outcomes,
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_probs_to_categorical(probs)
    )
end

@inline function _hmm_with_initial_probs(dist::MVContinuousTimeDiscreteStatesHMM, probs)
    return MVContinuousTimeDiscreteStatesHMM(
        dist.n_states,
        dist.n_outcomes,
        dist.transition_matrix,
        dist.emission_dists,
        _hmm_probs_to_categorical(probs),
        dist.Δt,
        dist.propagation_mode
    )
end

@inline function _hmm_with_initial_state(
        dist::DiscreteTimeObservedStatesMarkovModel, state::Int
    )
    return DiscreteTimeObservedStatesMarkovModel(
        dist.transition_matrix,
        _hmm_onehot_prior(dist.n_states, state),
        dist.state_labels
    )
end

@inline function _hmm_with_initial_probs(dist::DiscreteTimeObservedStatesMarkovModel, probs)
    return DiscreteTimeObservedStatesMarkovModel(
        dist.n_states,
        dist.transition_matrix,
        _hmm_probs_to_categorical(probs),
        dist.state_labels
    )
end

@inline function _hmm_with_initial_state(
        dist::ContinuousTimeObservedStatesMarkovModel, state::Int
    )
    return ContinuousTimeObservedStatesMarkovModel(
        dist.transition_matrix,
        _hmm_onehot_prior(dist.n_states, state),
        dist.Δt,
        dist.state_labels;
        propagation_mode = dist.propagation_mode
    )
end

@inline function _hmm_with_initial_probs(
        dist::ContinuousTimeObservedStatesMarkovModel, probs
    )
    return ContinuousTimeObservedStatesMarkovModel(
        dist.n_states,
        dist.transition_matrix,
        _hmm_probs_to_categorical(probs),
        dist.Δt,
        dist.state_labels,
        dist.propagation_mode
    )
end

@inline function _hmm_with_initial_state(dist::CoarsedObservedStatesMarkovModel, state::Int)
    return coarsed(_hmm_with_initial_state(dist.base_dist, state))
end

@inline function _hmm_with_initial_probs(dist::CoarsedObservedStatesMarkovModel, probs)
    return coarsed(_hmm_with_initial_probs(dist.base_dist, probs))
end

@inline _hmm_with_prior(dist, prior_probs) = prior_probs === nothing ? dist :
    _hmm_with_initial_probs(dist, prior_probs)

# Rebuild an HMM/Markov outcome distribution with `init_p` as its initial
# hidden-state probabilities, WITHOUT validating them (`check_args=false`): the
# likelihood/CV filters pass posteriors that can degenerate to NaN/Inf at extreme
# parameter values during optimizer exploration, and callers guard the resulting
# logpdf with isfinite instead. Distinct from `_hmm_with_initial_probs`, which
# validates. Shared by `_loglikelihood_rows_hmm` (common.jl) and the CV row filter
# (cv.jl); the branch order mirrors the historical inline chains.
function _hmm_pin_initial_probs(dist, init_p)
    return if dist isa ContinuousTimeDiscreteStatesHMM
        ContinuousTimeDiscreteStatesHMM(
            dist.transition_matrix, dist.emission_dists,
            Distributions.Categorical(init_p; check_args = false), dist.Δt;
            propagation_mode = dist.propagation_mode
        )
    elseif dist isa MVContinuousTimeDiscreteStatesHMM
        MVContinuousTimeDiscreteStatesHMM(
            dist.transition_matrix, dist.emission_dists,
            Distributions.Categorical(init_p; check_args = false), dist.Δt;
            propagation_mode = dist.propagation_mode
        )
    elseif dist isa MVDiscreteTimeDiscreteStatesHMM
        MVDiscreteTimeDiscreteStatesHMM(
            dist.transition_matrix, dist.emission_dists,
            Distributions.Categorical(init_p; check_args = false)
        )
    elseif dist isa DiscreteTimeObservedStatesMarkovModel
        DiscreteTimeObservedStatesMarkovModel(
            dist.transition_matrix,
            Distributions.Categorical(init_p; check_args = false),
            dist.state_labels
        )
    elseif dist isa ContinuousTimeObservedStatesMarkovModel
        ContinuousTimeObservedStatesMarkovModel(
            dist.transition_matrix,
            Distributions.Categorical(init_p; check_args = false),
            dist.Δt, dist.state_labels;
            propagation_mode = dist.propagation_mode
        )
    elseif dist isa CoarsedObservedStatesMarkovModel &&
            dist.base_dist isa DiscreteTimeObservedStatesMarkovModel
        base_dist = dist.base_dist
        coarsed(
            DiscreteTimeObservedStatesMarkovModel(
                base_dist.transition_matrix,
                Distributions.Categorical(init_p; check_args = false),
                base_dist.state_labels
            )
        )
    elseif dist isa CoarsedObservedStatesMarkovModel &&
            dist.base_dist isa ContinuousTimeObservedStatesMarkovModel
        base_dist = dist.base_dist
        coarsed(
            ContinuousTimeObservedStatesMarkovModel(
                base_dist.transition_matrix,
                Distributions.Categorical(init_p; check_args = false),
                base_dist.Δt,
                base_dist.state_labels;
                propagation_mode = base_dist.propagation_mode
            )
        )
    else
        DiscreteTimeDiscreteStatesHMM(
            dist.transition_matrix, dist.emission_dists,
            Distributions.Categorical(init_p; check_args = false)
        )
    end
end

@inline function _sample_hmm_hidden_state(rng::AbstractRNG, dist)
    probs = _sanitize_hmm_probs(probabilities_hidden_states(dist))
    return rand(rng, Categorical(probs))
end

@inline function _sample_hmm_hidden_state(rng::AbstractRNG, dist, prev_state::Int)
    next_dist = _hmm_with_initial_state(dist, prev_state)
    return _sample_hmm_hidden_state(rng, next_dist)
end

@inline _hmm_emission_rand(rng::AbstractRNG, dist::DiscreteTimeDiscreteStatesHMM, state::Int) = rand(
    rng, dist.emission_dists[state]
)

@inline _hmm_emission_rand(rng::AbstractRNG, dist::ContinuousTimeDiscreteStatesHMM, state::Int) = rand(
    rng, dist.emission_dists[state]
)

@inline _hmm_emission_rand(rng::AbstractRNG, dist::MVDiscreteTimeDiscreteStatesHMM, state::Int) = _mv_emission_rand(
    rng, dist.emission_dists[state]
)

@inline _hmm_emission_rand(rng::AbstractRNG, dist::MVContinuousTimeDiscreteStatesHMM, state::Int) = _mv_emission_rand(
    rng, dist.emission_dists[state]
)

# For observed-state Markov models the "emission" is the state label itself.
@inline _hmm_emission_rand(rng::AbstractRNG, dist::DiscreteTimeObservedStatesMarkovModel, state::Int) = dist.state_labels[state]

@inline _hmm_emission_rand(rng::AbstractRNG, dist::ContinuousTimeObservedStatesMarkovModel, state::Int) = dist.state_labels[state]

@inline _hmm_emission_rand(rng::AbstractRNG, dist::CoarsedObservedStatesMarkovModel, state::Int) = [
    _hmm_emission_rand(
        rng, dist.base_dist, state
    ),
]

# --- Missing-observation (skip) contract ------------------------------------
# A skipped row contributes zero log-likelihood and leaves the propagated state prior
# unchanged. The filters in common.jl/cv.jl/plotting.jl special-cased `missing` before
# these methods existed; callers may now simply evaluate the distribution (#235).
# Split into three groups rather than one Union: the observed-states and coarsed models
# already have untyped-`y` methods, which a single all-family Union would tie with.
const _HMMFamily = Union{
    DiscreteTimeDiscreteStatesHMM,
    ContinuousTimeDiscreteStatesHMM,
    MVDiscreteTimeDiscreteStatesHMM,
    MVContinuousTimeDiscreteStatesHMM,
}

Distributions.logpdf(::_HMMFamily, ::Missing) = 0.0
Distributions.pdf(::_HMMFamily, ::Missing) = 1.0
Distributions.logpdf(::_ObservedStatesMarkovModel, ::Missing) = 0.0
Distributions.pdf(::_ObservedStatesMarkovModel, ::Missing) = 1.0
Distributions.logpdf(::CoarsedObservedStatesMarkovModel, ::Missing) = 0.0
Distributions.pdf(::CoarsedObservedStatesMarkovModel, ::Missing) = 1.0

"""
    posterior_hidden_states(dist, ::Missing)

A missing observation carries no information: the posterior equals the propagated state
prior, [`probabilities_hidden_states`](@ref).
"""
posterior_hidden_states(dist::_HMMFamily, ::Missing) = probabilities_hidden_states(dist)
function posterior_hidden_states(dist::_ObservedStatesMarkovModel, ::Missing)
    return probabilities_hidden_states(dist)
end
function posterior_hidden_states(dist::CoarsedObservedStatesMarkovModel, ::Missing)
    return probabilities_hidden_states(dist)
end
