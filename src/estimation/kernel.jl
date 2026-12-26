# kernel.jl
# Batch-level log-likelihood computation via Smolyak sparse-grid quadrature.
# Implements signed logsumexp and the subject/batch integration kernel.

# ---------------------------------------------------------------------------
# Signed LogSumExp
# ---------------------------------------------------------------------------

"""
    signed_logsumexp(logvals, signs) -> (log_abs_result, result_sign::Int8)

Numerically stable computation of log|Σ_r s_r exp(a_r)| where s_r ∈ {+1, -1}.

Returns `(log|result|, sign(result))` as `(Float64, Int8)`.

The sum is split into positive and negative contributions, each stabilized by
the maximum over all `logvals`:

    pos = Σ_{s_r=+1} exp(a_r - amax)
    neg = Σ_{s_r=-1} exp(a_r - amax)
    result = exp(amax) * (pos - neg)

If |result| ≈ 0 (catastrophic cancellation), returns `(-Inf, +1)`.

This situation can occur at high Smolyak levels where the inclusion-exclusion
coefficients are large in magnitude and nearly cancel. Levels 1–3 are
numerically stable for typical NLME models.
"""
function signed_logsumexp(
        logvals::AbstractVector{T}, signs::AbstractVector{Int8}
    ) where {T <: Number}
    isempty(logvals) && return (T(-Inf), Int8(1))

    amax = maximum(logvals)
    (isinf(amax) && amax < 0) && return (T(-Inf), Int8(1))

    pos = zero(T)
    neg = zero(T)
    @inbounds for i in eachindex(logvals, signs)
        shifted = exp(logvals[i] - amax)
        if signs[i] > 0
            pos += shifted
        else
            neg += shifted
        end
    end

    diff = pos - neg
    if diff > zero(T)
        return (amax + log(diff), Int8(1))
    elseif diff < zero(T)
        return (amax + log(-diff), Int8(-1))
    else
        return (T(-Inf), Int8(1))
    end
end

# ---------------------------------------------------------------------------
# Batch log-likelihood via sparse-grid quadrature
# ---------------------------------------------------------------------------

"""
    batch_loglik_ghq(dm, batch_info, θ, re_measure, sgrid, const_cache, ll_cache)
    -> Float64 (or Dual)

Estimate the batch marginal log-likelihood

    log ∫ p(y_batch | b, θ) p(b | θ) db

using the Smolyak sparse-grid quadrature rule `sgrid` and the RE measure
`re_measure`.

The integral is computed as:

    log L_batch ≈ signed_logsumexp_r [ log|W_r| + Σᵢ ℓᵢ(T(z_r), θ) + log c(z_r) ]

where `T(z_r) = transform(re_measure, z_r)` and `log c(z_r) = logcorrection(re_measure, z_r)`.

**For `GaussianRE`**: `logcorrection = 0`, and the Gauss-Hermite weights already
encode the N(z; 0, I) measure that integrates against the prior exactly via the
change of variables b = μ + Lz. The prior logpdf term is NOT added separately.

**ForwardDiff compatibility**: When `θ` carries Dual tags, the gradient flows
through `μ(θ)` and `L(θ)` in `re_measure`, and through `_loglikelihood_individual`.
The nodes `z_r` are precomputed Float64 constants.

A node whose individual likelihood is not finite is dropped. If the signed sum is not
positive and finite, the batch falls back to the single-node level-1 rule (with a
warning); `-Inf` (in the accumulator type) is returned only if that is not finite either.
"""
function batch_loglik_ghq(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        re_measure::AbstractREMeasure,
        sgrid::GHQuadratureNodes{Float64},
        const_cache::REConstantsCache,
        ll_cache::_LLCache;
        fallback::Bool = true,   # false: return -Inf instead of the level-1 fallback
        tab = nothing   # `_refree_table` at θ (#406)
    )
    R = size(sgrid.nodes, 2)
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))

    # Accumulator element type. The RE measure alone is not enough: a random effect declared
    # with fixed hyperparameters (e.g. `Normal(0.0, 1.0)`) carries no θ, so its measure stays
    # Float64 while the conditional log-likelihoods below are Dual under AD. Promote against θ.
    T = promote_type(eltype(re_measure), eltype(θ_re))

    a_vals = Vector{T}(undef, R)

    # Per-node η construction reuses one buffer when the fast-path template
    # exists (one RE level per group per individual) — the wrapped η is
    # consumed inside the node iteration before the buffer is overwritten.
    re_cache = get_laplace_cache(get_re_group_info(dm))
    template = re_cache === nothing ? nothing : get_eta_template(re_cache)
    η_buf = template === nothing ? nothing : Vector{T}(undef, length(template))
    # Same lifetime contract for the transformed node: `b_r` is consumed (copied
    # into η) inside the iteration, so `transform!` reuses one buffer instead of
    # allocating a fresh T-vector per node (bit-identical — see remeasure.jl).
    b_buf = Vector{T}(undef, _transform_buffer_len(re_measure))

    @inbounds for r in 1:R
        z_r = view(sgrid.nodes, :, r)                 # Float64 column view, no alloc
        b_r = transform!(b_buf, re_measure, z_r)      # T-valued: μ + L * z_r

        # Sum conditional log-likelihoods over all individuals in batch
        cond = zero(T)
        valid = true
        for i in get_inds(batch_info)
            η_i = η_buf === nothing ?
                _build_eta_ind(dm, i, batch_info, b_r, const_cache, θ_re) :
                _build_eta_ind_fast!(
                    η_buf, template, i, batch_info, b_r, const_cache, re_cache
                )
            lli = _loglikelihood_individual(dm, i, θ_re, η_i, ll_cache, _tab_rf(tab, i))
            if !isfinite(lli)
                valid = false
                break
            end
            cond += convert(T, lli)
        end

        a_vals[r] = if valid
            T(sgrid.logweights[r]) + cond + _logcorrection_at(re_measure, z_r, b_r, b_buf)
        else
            T(-Inf)
        end
    end

    log_val, result_sign = signed_logsumexp(a_vals, sgrid.signs)
    result_sign > 0 && isfinite(log_val) && return log_val

    # The signed Smolyak sum is a valid rule but not a positive one: the weight at the
    # center is -(d-1) at level 2 (-7 for d = 8), so a batch whose integrand drops by more
    # than that margin one standard deviation away from the center sums to a negative
    # "likelihood". Returning -Inf there made the whole marginal -Inf. The level-1 rule
    # (one node at z = 0, weight 1; the Laplace value under the adaptive measure) cannot
    # be negative, so use it for this batch.
    (R == 1 || !fallback) && return T(-Inf)
    @warn "GHQuadrature: the signed sparse-grid sum of a $(sgrid.dim)-dimensional batch is " *
        "not positive (the rule is not accurate for this non-Gaussian integrand); using " *
        "the level-1 rule for this batch. A higher `level` or SAEM/MCEM gives a more " *
        "accurate marginal." maxlog = 1
    return batch_loglik_ghq(
        dm, batch_info, θ, re_measure, get_sparse_grid(sgrid.dim, 1), const_cache, ll_cache; tab = tab
    )
end

# A rule split at the kinks of Laplace random effects (#595): the sum of its pieces. A
# negative signed sum on any piece falls back to the level-1 rule on every piece.
function batch_loglik_ghq(
        dm::DataModel, batch_info::REBatchInfo, θ::ComponentArray, re_measure::_KinkSplitREs,
        sgrid::GHQuadratureNodes{Float64}, const_cache::REConstantsCache, ll_cache::_LLCache;
        fallback::Bool = true, tab = nothing
    )
    ll(g) = [
        batch_loglik_ghq(dm, batch_info, θ, p, g, const_cache, ll_cache; fallback = false, tab = tab)
            for p in re_measure.pieces
    ]
    vals = ll(sgrid)
    if any(==(-Inf), vals) && size(sgrid.nodes, 2) > 1
        fallback || return convert(eltype(vals), -Inf)
        @warn "GHQuadrature: the signed sparse-grid sum of a $(sgrid.dim)-dimensional batch is " *
            "not positive (the rule is not accurate for this non-Gaussian integrand); using " *
            "the level-1 rule for this batch. A higher `level` or SAEM/MCEM gives a more " *
            "accurate marginal." maxlog = 1
        vals = ll(get_sparse_grid(sgrid.dim, 1))
    end
    return _edge_lse(vals)
end

# ---------------------------------------------------------------------------
# Batch log-likelihood via Monte Carlo integration
# ---------------------------------------------------------------------------

# Warned once per `get_loglikelihood_quadrature` call.
const _WARNED_MC_WEIGHTS = Threads.Atomic{Bool}(false)

# Log of the mean importance weight. If the weights are worth fewer than 10 equal ones, the
# draws miss most of the integral and the estimate can be far too low, down to -Inf.
function _log_mean_weight(log_ws, remedy)
    amax = maximum(lw for lw in log_ws if isfinite(lw); init = -Inf)
    w = [exp(lw - amax) for lw in log_ws if isfinite(lw)]
    n, ess = length(log_ws), isempty(w) ? 0.0 : sum(w)^2 / sum(abs2, w)
    ess < 10 && n >= 100 && !Threads.atomic_xchg!(_WARNED_MC_WEIGHTS, true) &&
        @warn "MCIntegrator: the whole weight of a batch rests on a few draws or on none " *
        "(effective sample size $(round(ess; digits = 1)) of $(n)), so the log-likelihood is " *
        "unreliable and can be far too low. $(remedy)"
    return isempty(w) ? -Inf : amax + log(sum(w)) - log(n)
end

"""
    batch_loglik_mc_prior(dm, batch_info, θ, const_cache, ll_cache, n_samples, rng)

Estimate the batch marginal log-likelihood

    log ∫ p(y_batch | b, θ) p(b | θ) db

via prior importance sampling: draws `b_r ~ p(b | θ)` and returns

    logsumexp_r [ log p(y_batch | b_r, θ) ] - log(n_samples)

This is the standard Monte Carlo estimator with the prior as proposal. It is exact
in expectation but can have high variance when the posterior is narrow relative to
the prior. Returns `-Inf` if all samples have non-finite likelihoods.

Internally reuses `_is_prior_sample_batch` (from mcem.jl) for prior sampling.
"""
function batch_loglik_mc_prior(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache::_LLCache,
        n_samples::Int,
        rng::AbstractRNG
    )
    get_n_b(batch_info) == 0 &&
        error("batch_loglik_mc_prior: called with n_b == 0; no RE to integrate.")
    re_names = get_re_names(get_random(get_model(dm)))

    # Draw b_r ~ p(b|θ) and get log_qs[r] = log p(b_r|θ)
    samples, log_qs = _is_prior_sample_batch(
        dm, batch_info, θ, const_cache, ll_cache, rng, n_samples, re_names
    )

    # log p(y|b_r,θ) = _laplace_logf_batch(b_r) - log_qs[r]
    # since _laplace_logf_batch = log p(y|b,θ) + log p(b|θ)
    log_cond = Vector{Float64}(undef, n_samples)
    for r in 1:n_samples
        b_r = view(samples, :, r)
        logf = _laplace_logf_batch(dm, batch_info, θ, b_r, const_cache, ll_cache)
        log_cond[r] = isfinite(logf) ? Float64(logf) - log_qs[r] : -Inf
    end

    return _log_mean_weight(log_cond, "Increase `n_samples` or use `mode = :turing`.")
end

"""
    batch_loglik_mc_turing(dm, batch_info, θ, const_cache, ll_cache, n_samples, sampler, n_warmup, rng)

Estimate the batch marginal log-likelihood via MCMC-guided Gaussian importance sampling.

**Algorithm:**
1. Run the MCMC sampler for `max(n_warmup, 50)` kept steps to draw approximate posterior
   samples `b_r ~ p(b | y, θ)`. `n_warmup` additional adaptation steps (discarded) are run
   only by adaptive Hamiltonian Turing samplers such as `NUTS`; `AdaptiveNoLimitsMH` and
   `MH()` keep every step.
2. Fit a Gaussian proposal `q = N(μ, Σ)` to those posterior samples (mean + regularized
   covariance). This captures the location and scale of the posterior without assuming
   anything about its shape at the mode. `Dirichlet` and `MvLogitNormal` effects enter in
   additive log-ratio coordinates: a Gaussian on all their entries never meets the simplex.
3. Draw `n_samples` **fresh** IID samples from `q`. These are the IS points.
4. Compute importance weights and return

       logsumexp_r [ log p(y_batch, b_r | θ) - log q(b_r) ] - log(n_samples)

Using fresh samples from `q` (step 3) rather than the MCMC samples themselves makes the
IS estimator unbiased: samples and proposal match by construction. The MCMC chain is only
used to fit the proposal shape.

Returns `-Inf` if all IS weights are non-finite.

The default sampler (when `sampler === nothing`) is the native `AdaptiveNoLimitsMH()`, which
needs no Turing.
"""
function batch_loglik_mc_turing(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache::_LLCache,
        n_samples::Int,
        sampler,
        n_warmup::Int,
        rng::AbstractRNG
    )
    get_n_b(batch_info) == 0 &&
        error("batch_loglik_mc_turing: called with n_b == 0; no RE to integrate.")
    cinfo = _chart_batch_info(dm, batch_info)
    n_b = get_n_b(cinfo)
    re_names = get_re_names(get_random(get_model(dm)))

    # Step 1: Run MCMC to collect posterior samples for fitting the proposal.
    # n_warmup steps are used for adaptation; then max(n_warmup, 50) are kept for proposal fitting.
    effective_sampler = sampler === nothing ? AdaptiveNoLimitsMH() : sampler
    n_mcmc = max(n_warmup, 50)
    tkwargs = (n_samples = n_mcmc, n_adapt = n_warmup, progress = false, verbose = false)
    nat_samples, _, _ = _mcem_sample_batch(
        dm, batch_info, θ, const_cache, ll_cache,
        effective_sampler, tkwargs, rng, re_names,
        false, NamedTuple()
    )
    mcmc_samples = _chart_candidates(cinfo, nat_samples)
    n_mcmc_valid = size(mcmc_samples, 2)
    n_mcmc_valid == 0 && return -Inf

    # Step 2: Fit Gaussian proposal q to the posterior samples.
    # B has shape (n_b, n_mcmc_valid); transpose so rows = observations for cov.
    BT = mcmc_samples'  # (n_mcmc_valid, n_b)
    μ_q = vec(Statistics.mean(BT; dims = 1))

    # Detect chain non-mixing: if variance is near-zero the chain is stuck.
    # Fall back to prior IS, which is always valid.
    max_var = n_b == 1 ? Statistics.var(view(mcmc_samples, 1, :)) :
        maximum(Statistics.var(view(mcmc_samples, d, :)) for d in 1:n_b)
    if max_var < 1.0e-10
        @warn "batch_loglik_mc_turing: MCMC chain did not mix (max marginal variance ≈ 0). " *
            "Falling back to prior IS for this batch. Consider a better sampler or more warmup steps."
        return batch_loglik_mc_prior(
            dm, batch_info, θ, const_cache, ll_cache, n_samples, rng
        )
    end

    # Step 3: Draw FRESH IID samples from q for IS (samples and proposal now match).
    if n_b == 1
        σ_q = sqrt(Statistics.var(view(mcmc_samples, 1, :)) + 1.0e-8)
        q1d = Distributions.Normal(μ_q[1], σ_q)
        B_is = reshape(rand(rng, q1d, n_samples), 1, n_samples)
        q_logpdf = b -> Distributions.logpdf(q1d, Float64(b[1]))
    else
        Σ_raw = Statistics.cov(BT) + 1.0e-8 * LinearAlgebra.I(n_b)
        q_mv = Distributions.MvNormal(μ_q, Symmetric(Σ_raw))
        B_is = rand(rng, q_mv, n_samples)   # (n_b, n_samples)
        q_logpdf = b -> Distributions.logpdf(q_mv, Vector{Float64}(b))
    end

    # Step 4: Compute IS weights log w_r = log p(y,b_r|θ) - log q(b_r).
    log_ws = Vector{Float64}(undef, n_samples)
    for r in 1:n_samples
        b_r = view(B_is, :, r)
        logf = _laplace_logf_batch(dm, cinfo, θ, b_r, const_cache, ll_cache)
        logq = q_logpdf(b_r)
        log_ws[r] = isfinite(logf) ? Float64(logf) - logq : -Inf
    end

    return _log_mean_weight(log_ws, "Increase `n_warmup`, the length of the chain behind the proposal.")
end

"""
    _batch_loglik_from_mc(dm, batch_info, θ, const_cache, ll_cache, mc, fallback_rng)

Dispatch to the appropriate MC batch log-likelihood estimator based on `mc.mode`.
`fallback_rng` is used when `mc.rng === nothing` (the default, meaning "inherit from caller").
"""
function _batch_loglik_from_mc(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache::_LLCache,
        mc::MCIntegrator,
        fallback_rng::AbstractRNG
    )
    rng = mc.rng === nothing ? fallback_rng : mc.rng
    if mc.mode === :prior
        return batch_loglik_mc_prior(
            dm, batch_info, θ, const_cache, ll_cache, mc.n_samples, rng
        )
    elseif mc.mode === :turing
        return batch_loglik_mc_turing(
            dm, batch_info, θ, const_cache, ll_cache,
            mc.n_samples, mc.sampler, mc.n_warmup, rng
        )
    else
        error("_batch_loglik_from_mc: unknown MCIntegrator mode :$(mc.mode). Use :prior or :turing.")
    end
end
