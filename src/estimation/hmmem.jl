export HMMEM

"""
    HMMEM(; saem = SAEM(), mcem = MCEM()) <: FittingMethod

Two-phase EM for models with a hidden Markov model outcome and random effects.

1. `saem` runs from the starting values. Its E-step samples the random effects by MCMC
   with the hidden states summed out by the forward filter, and its M-step uses the
   closed-form Baum–Welch updates where the model allows them.
2. `mcem` restarts from the SAEM estimate. Its plain Monte Carlo E-step (no step-size
   decay) refines the estimate that SAEM's stochastic approximation has frozen.

The result is the `MCEM` fit, so every accessor, `compute_uq` and `Multistart` work on it.
All `fit_model` keywords go to both phases; `theta_0_untransformed` and `pooled_init`
only set the start of the SAEM phase.

Both phases use their own defaults; pass configured instances to change them, e.g.
`HMMEM(; saem = SAEM(; maxiters = 1000), mcem = MCEM(; maxiters = 200))`.

HMM likelihoods are often multimodal (relabelled or merged states). Wrap the method in
[`Multistart`](@ref) to compare several starts.
"""
struct HMMEM{S <: SAEM, M <: MCEM} <: FittingMethod
    saem::S
    mcem::M
end

function HMMEM(; saem::_SAEMLike = SAEM(), mcem::_MCEMLike = MCEM())
    _em_no_map(saem, "HMMEM", "SAEM and MCEM")
    _em_no_map(mcem, "HMMEM", "SAEM and MCEM")
    return HMMEM(saem, mcem)
end

_base_method(m::HMMEM) = m.mcem

function _fit_model(dm::DataModel, m::HMMEM, args...; kwargs...)
    isempty(_saem_hmm_outcome_names(dm)) &&
        error("HMMEM needs an outcome with an HMM distribution; use SAEM or MCEM for other models.")
    res1 = _fit_model(dm, m.saem, args...; kwargs...)
    θ1 = get_params(res1; scale = :untransformed)
    kw = merge(NamedTuple(kwargs), (theta_0_untransformed = θ1,))
    return _fit_model(dm, m.mcem, args...; kw...)
end
