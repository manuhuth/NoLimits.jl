export MVContinuousTimeDiscreteStatesHMM

using Distributions, LinearAlgebra, Random

"""
    MVContinuousTimeDiscreteStatesHMM(transition_matrix, emission_dists, initial_dist, Δt)
    <: Distribution{Multivariate, S}

A continuous-time Hidden Markov Model with shared latent states across M outcome
variables. State propagation uses the matrix exponential `exp(Q · Δt)` where
`Q` is the rate matrix (generator).

The value support `S` is inferred from the emissions: `Discrete` when every emission is
discrete, `Continuous` otherwise (including mixed emissions).

Two emission modes are supported:

- **Conditionally independent**: `emission_dists` is a `Tuple` of `n_states`
  inner `Tuple`s, where `emission_dists[k]` is a `Tuple` of M scalar
  distributions (one per outcome) for state `k`. Given the hidden state, all
  outcomes are treated as independent.

- **Joint**: `emission_dists` is a `Tuple` of `n_states` multivariate
  distributions (e.g. `MvNormal`), where `emission_dists[k]` is the joint
  emission distribution for state `k`.

Missing values in the observation vector are handled as follows:
- Independent mode: missing outcomes are skipped (contribute zero to the
  log-likelihood).
- Joint MvNormal mode: the marginal distribution over observed indices is
  computed analytically.
- Other joint distributions: an error is raised if any observation is missing.

# Arguments
- `transition_matrix`: rate matrix (generator) of shape `(n_states, n_states)`.
  Off-diagonal entries must be non-negative; each row must sum to zero within `1e-8`
  times its largest absolute entry.
- `emission_dists`: `Tuple` of `n_states` emission elements (see above).
- `initial_dist`: `Distributions.Categorical` prior over hidden states at the
  previous observation time.
- `Δt`: time elapsed since the previous observation.
"""
struct MVContinuousTimeDiscreteStatesHMM{
        M <: AbstractMatrix{<:Real},
        E <: Tuple,
        D <: Distributions.Categorical,
        T <: Real,
        S <: ValueSupport,
    } <: Distribution{Multivariate, S}
    n_states::Int
    n_outcomes::Int
    transition_matrix::M
    emission_dists::E
    initial_dist::D
    Δt::T
    propagation_mode::Symbol
end

# Field-for-field rebuild used by the per-row filter helpers; `S` is not inferable from
# the fields, so it is resolved here from the emission types.
function MVContinuousTimeDiscreteStatesHMM(
        n_states::Int,
        n_outcomes::Int,
        transition_matrix::AbstractMatrix{<:Real},
        emission_dists::Tuple,
        initial_dist::Distributions.Categorical,
        Δt::Real,
        propagation_mode::Symbol
    )
    return MVContinuousTimeDiscreteStatesHMM{
        typeof(transition_matrix), typeof(emission_dists), typeof(initial_dist),
        typeof(Δt), _hmm_support(emission_dists),
    }(
        n_states, n_outcomes, transition_matrix, emission_dists, initial_dist, Δt,
        propagation_mode
    )
end

function MVContinuousTimeDiscreteStatesHMM(
        transition_matrix::AbstractMatrix{<:Real},
        emission_dists::Tuple,
        initial_dist::Distributions.Categorical,
        Δt::Real,
        ;
        propagation_mode::Symbol = :auto
    )
    _ct_hmm_validate_mode(propagation_mode)
    n_states = _hmm_check_state_dims(
        transition_matrix, length(emission_dists), length(initial_dist.p)
    )
    n_outcomes = _mv_n_outcomes(emission_dists[1])
    for k in 2:n_states
        _mv_n_outcomes(emission_dists[k]) == n_outcomes ||
            error(
            "All emission elements must have the same number of outcomes. " *
                "Element 1 has $n_outcomes but element $k has " *
                "$(_mv_n_outcomes(emission_dists[k]))."
        )
    end
    isfinite(Δt) ||
        error("Δt must be finite for a continuous-time Markov model; got $(Δt). Check the time column for NaN or Inf values.")
    Δt >= 0 ||
        error("Δt must be nonnegative for a continuous-time Markov model; got $(Δt). Check that observation times are sorted within each individual.")
    _hmm_check_generator_matrix(transition_matrix)
    return MVContinuousTimeDiscreteStatesHMM(
        n_states, n_outcomes, transition_matrix, emission_dists, initial_dist, Δt, propagation_mode
    )
end

# ---------------------------------------------------------------------------
# Hidden-state probabilities
# ---------------------------------------------------------------------------

"""
    probabilities_hidden_states(hmm::MVContinuousTimeDiscreteStatesHMM) -> Vector

Marginal prior probabilities of the hidden states at the current observation
time, propagated from `hmm.initial_dist` via `exp(Q · Δt)`.
"""
function probabilities_hidden_states(hmm::MVContinuousTimeDiscreteStatesHMM)
    return _ct_hmm_probabilities_hidden_states(
        hmm.transition_matrix, hmm.initial_dist.p, hmm.Δt; mode = hmm.propagation_mode
    )
end

"""
    posterior_hidden_states(hmm::MVContinuousTimeDiscreteStatesHMM, y::AbstractVector)

Posterior probabilities of hidden states given the length-M observation vector
`y` (which may contain `missing` entries). Uses all non-missing outcomes jointly.
"""
function posterior_hidden_states(hmm::MVContinuousTimeDiscreteStatesHMM, y::AbstractVector)
    _mv_check_obs_length(hmm, y)
    # Tuple-fused per-state weighting/normalization (bit-identical op order);
    # the matrix-exponential propagation remains the dominant cost.
    p_hidden = probabilities_hidden_states(hmm)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p_hidden, dists)
    obs_idx = findall(!ismissing, y)
    y_obs = [y[m] for m in obs_idx]
    lw = map((pi, d) -> _hmm_log(pi) + _mv_emission_logpdf(d, y, obs_idx, y_obs), pt, dists)
    return _hmm_posterior_from_logs(lw, _hmm_logsumexp(lw), pt)
end

# Combined accessor sharing the single matrix-exponential propagation AND the
# per-state emission log-densities between the likelihood and posterior; reuses
# the EXACT per-state ops above (bit-identical).
function _hmm_logpdf_and_posterior(
        hmm::MVContinuousTimeDiscreteStatesHMM,
        y::AbstractVector
    )
    _mv_check_obs_length(hmm, y)
    p_hidden = probabilities_hidden_states(hmm)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p_hidden, dists)
    obs_idx = findall(!ismissing, y)
    y_obs = [y[m] for m in obs_idx]
    ls = map(d -> _mv_emission_logpdf(d, y, obs_idx, y_obs), dists)
    lw = map((pi, l) -> _hmm_log(pi) + l, pt, ls)
    lp = _hmm_logsumexp(lw)
    return lp, _hmm_posterior_from_logs(lw, lp, pt)
end

# ---------------------------------------------------------------------------
# Distributions.jl interface
# ---------------------------------------------------------------------------

function Distributions.logpdf(hmm::MVContinuousTimeDiscreteStatesHMM, y::AbstractVector)
    _mv_check_obs_length(hmm, y)
    # Tuple-fused per-state terms (see posterior_hidden_states) — bit-identical.
    p_hidden = probabilities_hidden_states(hmm)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p_hidden, dists)
    obs_idx = findall(!ismissing, y)
    y_obs = [y[m] for m in obs_idx]
    xs = map((pi, d) -> _hmm_log(pi) + _mv_emission_logpdf(d, y, obs_idx, y_obs), pt, dists)
    return _hmm_logsumexp(xs)
end

function Distributions.pdf(hmm::MVContinuousTimeDiscreteStatesHMM, y::AbstractVector)
    return exp(logpdf(hmm, y))
end

function Distributions.rand(rng::AbstractRNG, hmm::MVContinuousTimeDiscreteStatesHMM)
    state = rand(rng, Categorical(probabilities_hidden_states(hmm)))
    return _mv_emission_rand(rng, hmm.emission_dists[state])
end

# Without it the generic multivariate rand(rng, hmm, n) recurses forever.
function Distributions._rand!(rng::AbstractRNG, hmm::MVContinuousTimeDiscreteStatesHMM, x::AbstractVector{<:Real})
    return copyto!(x, rand(rng, hmm))
end

function Distributions.mean(hmm::MVContinuousTimeDiscreteStatesHMM)
    p = probabilities_hidden_states(hmm)
    return sum(p[k] * _mv_emission_mean(hmm.emission_dists[k]) for k in 1:(hmm.n_states))
end

"""
    cov(hmm::MVContinuousTimeDiscreteStatesHMM) -> Matrix

Full variance-covariance matrix of the mixture, computed via the law of total
covariance:

    Cov[Y] = E[Cov[Y|S]] + Cov[E[Y|S]]
"""
function Distributions.cov(hmm::MVContinuousTimeDiscreteStatesHMM)
    p = probabilities_hidden_states(hmm)
    μ_k = [_mv_emission_mean(hmm.emission_dists[k]) for k in 1:(hmm.n_states)]
    μ = sum(p[k] * μ_k[k] for k in 1:(hmm.n_states))
    within = sum(
        p[k] * Matrix(_mv_emission_cov(hmm.emission_dists[k]))
            for k in 1:(hmm.n_states)
    )
    between = sum(p[k] * (μ_k[k] - μ) * (μ_k[k] - μ)' for k in 1:(hmm.n_states))
    return within + between
end

Distributions.var(hmm::MVContinuousTimeDiscreteStatesHMM) = diag(cov(hmm))

Base.length(hmm::MVContinuousTimeDiscreteStatesHMM) = hmm.n_outcomes

function Distributions.params(hmm::MVContinuousTimeDiscreteStatesHMM)
    return (hmm.transition_matrix, hmm.emission_dists, hmm.initial_dist, hmm.Δt)
end
