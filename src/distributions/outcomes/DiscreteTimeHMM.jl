export DiscreteTimeDiscreteStatesHMM
export probabilities_hidden_states
export posterior_hidden_states

using Distributions

"""
    DiscreteTimeDiscreteStatesHMM(transition_matrix, emission_dists, initial_dist)
    <: Distribution{Univariate, S}

A discrete-time Hidden Markov Model (HMM) with a finite number of hidden states and
continuous or discrete emission distributions.

The value support `S` is inferred from the emissions: `Discrete` when every emission is
discrete, `Continuous` otherwise (including mixed emissions).

Implements the `Distributions.jl` interface (`pdf`, `logpdf`, `rand`, `mean`, `var`).
Used as an observation distribution in `@formulas` blocks to model outcomes with latent
state dynamics.

# Arguments
- `transition_matrix::AbstractMatrix{<:Real}`: row-stochastic transition matrix of shape
  `(n_states, n_states)`. Entry `[i, j]` is `P(State_t = j | State_{t-1} = i)`.
- `emission_dists`: tuple or vector of `n_states` emission distributions, one per state.
  Prefer a vector for many states: long tuples slow down compilation.
- `initial_dist::Distributions.Categorical`: distribution of the hidden state at the
  previous time step. It is propagated one step via `transition_matrix` to give the state
  distribution at the current step before the emission likelihood is computed.
"""
struct DiscreteTimeDiscreteStatesHMM{
        M <: AbstractMatrix{<:Real}, E <: _HMMEmissions, D <: Distributions.Categorical,
        S <: ValueSupport,
    } <:
    Distribution{Univariate, S}
    n_states::Int
    transition_matrix::M
    emission_dists::E
    initial_dist::D
end

# Field-for-field rebuild used by the per-row filter helpers; `S` is not inferable from
# the fields, so it is resolved here from the emission types.
function DiscreteTimeDiscreteStatesHMM(
        n_states::Int,
        transition_matrix::AbstractMatrix{<:Real},
        emission_dists::_HMMEmissions,
        initial_dist::Distributions.Categorical
    )
    return DiscreteTimeDiscreteStatesHMM{
        typeof(transition_matrix), typeof(emission_dists), typeof(initial_dist),
        _hmm_support(emission_dists),
    }(n_states, transition_matrix, emission_dists, initial_dist)
end

function DiscreteTimeDiscreteStatesHMM(
        transition_matrix::AbstractMatrix{<:Real},
        emission_dists::_HMMEmissions,
        initial_dist::Distributions.Categorical
    )
    n_states = _hmm_check_state_dims(
        transition_matrix, length(emission_dists), length(initial_dist.p)
    )
    _hmm_check_once(_hmm_check_transition_matrix, _HMM_LAST_TRANSITION, transition_matrix)
    return DiscreteTimeDiscreteStatesHMM(
        n_states, transition_matrix, emission_dists, initial_dist
    )
end

"""
    probabilities_hidden_states(hmm::DiscreteTimeDiscreteStatesHMM) -> Vector{Float64}
    probabilities_hidden_states(hmm::ContinuousTimeDiscreteStatesHMM) -> Vector{Float64}

Compute the marginal prior probabilities of the hidden states at the current observation
time, propagated from `hmm.initial_dist` through the transition dynamics.

Returns a normalized probability vector of length `n_states`.
"""
function probabilities_hidden_states(hmm::DiscreteTimeDiscreteStatesHMM)
    # Propagate one discrete step from the provided prior state probabilities.
    p = _hmm_propagate_dt(hmm.transition_matrix, hmm.initial_dist.p)
    return p ./ sum(p)
end

"""
    posterior_hidden_states(hmm::DiscreteTimeDiscreteStatesHMM, y::Real)

Compute posterior probabilities of hidden states given observation `y`.
"""
function posterior_hidden_states(hmm::DiscreteTimeDiscreteStatesHMM, y::Real)
    # Per-state steps fused into tuples; normalized in log space (runs once per
    # row in the HMM forward filter).
    p = _hmm_propagate_dt(hmm.transition_matrix, hmm.initial_dist.p)
    s = sum(p)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p, dists)
    lw = map((pi, d) -> _hmm_log(pi / s) + _outcome_logpdf(d, y), pt, dists)
    return _hmm_posterior_from_logs(lw, _hmm_logsumexp(lw), map(pi -> pi / s, pt))
end

function Distributions.pdf(hmm::DiscreteTimeDiscreteStatesHMM, y::Real)
    p_hidden = probabilities_hidden_states(hmm)
    p_obs = pdf.(hmm.emission_dists, Ref(y))
    return sum(p_hidden .* p_obs)
end

function Distributions.logpdf(hmm::DiscreteTimeDiscreteStatesHMM, y::Real)
    # Tuple-fused twin of the former vector pipeline (see posterior_hidden_states):
    # the propagation matvec is the only remaining allocation per call.
    p = _hmm_propagate_dt(hmm.transition_matrix, hmm.initial_dist.p)
    s = sum(p)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p, dists)
    xs = map((pi, d) -> _hmm_log(pi / s) + _outcome_logpdf(d, y), pt, dists)
    return _hmm_logsumexp(xs)
end

# Combined accessor sharing the one-step propagation (p, s, pt) between the
# likelihood and the posterior, and the per-state log weights between both; values
# equal calling `logpdf`/`posterior_hidden_states` above.
function _hmm_logpdf_and_posterior(hmm::DiscreteTimeDiscreteStatesHMM, y::Real)
    p = _hmm_propagate_dt(hmm.transition_matrix, hmm.initial_dist.p)
    return _hmm_dt_logpdf_and_posterior(p, sum(p), hmm.emission_dists, y)
end

function _hmm_dt_logpdf_and_posterior(p, s, dists, y)
    pt = _hmm_probs_tuple(p, dists)
    lw = map((pi, d) -> _hmm_log(pi / s) + _outcome_logpdf(d, y), pt, dists)
    lp = _hmm_logsumexp(lw)
    return lp, _hmm_posterior_from_logs(lw, lp, map(pi -> pi / s, pt))
end

function Distributions.rand(rng::AbstractRNG, hmm::DiscreteTimeDiscreteStatesHMM)
    state = rand(rng, Categorical(probabilities_hidden_states(hmm)))
    return rand(rng, hmm.emission_dists[state])
end

function Distributions.mean(hmm::DiscreteTimeDiscreteStatesHMM)
    p_hidden = probabilities_hidden_states(hmm)
    μ = mean.(hmm.emission_dists)
    return sum(p_hidden .* μ)
end

function Distributions.var(hmm::DiscreteTimeDiscreteStatesHMM)
    p_hidden = probabilities_hidden_states(hmm)
    μ = mean.(hmm.emission_dists)
    v = var.(hmm.emission_dists)
    μ_mix = sum(p_hidden .* μ)
    return sum(p_hidden .* (v .+ (μ .- μ_mix) .^ 2))
end

function Distributions.cdf(hmm::DiscreteTimeDiscreteStatesHMM, y::Real)
    p_hidden = probabilities_hidden_states(hmm)
    c = cdf.(hmm.emission_dists, Ref(y))
    return sum(p_hidden .* c)
end

function Distributions.quantile(hmm::DiscreteTimeDiscreteStatesHMM, p::Real)
    return _hmm_mixture_quantile(hmm, p)
end

Distributions.median(hmm::DiscreteTimeDiscreteStatesHMM) = quantile(hmm, 0.5)
function Distributions.params(hmm::DiscreteTimeDiscreteStatesHMM)
    return (hmm.transition_matrix, hmm.emission_dists, hmm.initial_dist)
end
Base.length(hmm::DiscreteTimeDiscreteStatesHMM) = 1
