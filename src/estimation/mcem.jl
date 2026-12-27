export MCEM
export MCEMMAP
export MCEM_MCMC
export MCEM_IS
export MCEMResult

using Optimization
using OptimizationOptimJL
using SciMLBase
using ComponentArrays
using Random
using LineSearches
using Distributions
using LinearAlgebra
using ProgressMeter
using Statistics
import ForwardDiff

struct _MCEMQCache{T}
    partial_obj::Vector{T}
end

function _init_mcem_q_cache(::Type{T}, serialization) where {T}
    return _MCEMQCache{T}(Vector{T}())
end

@inline function _mcem_thread_caches(dm::DataModel, ll_cache, nthreads::Int)
    if ll_cache isa Vector
        return ll_cache
    elseif ll_cache isa _LLCache
        caches = build_ll_cache(
            dm;
            ode_args = ll_cache.ode_args,
            ode_kwargs = ll_cache.ode_kwargs,
            force_saveat = ll_cache.saveat_cache !== nothing,
            nthreads = nthreads, _twin = _twin_dm(ll_cache)
        )
        return caches isa Vector ? caches : [caches]
    else
        caches = build_ll_cache(dm; nthreads = nthreads)
        return caches isa Vector ? caches : [caches]
    end
end

@inline function _mcem_thread_rngs(rng::AbstractRNG, nthreads::Int)
    return _spawn_child_rngs(rng, nthreads)
end

# ---------------------------------------------------------------------------
# E-step strategy types
# ---------------------------------------------------------------------------

"""
    AbstractMCEMEStep

Abstract supertype for MCEM E-step strategies. Concrete subtypes:
- [`MCEM_MCMC`](@ref) — MCMC sampler (default; `SaemixMH`, needs no Turing)
- [`MCEM_IS`](@ref)   — Importance Sampling with an adaptive proposal
"""
abstract type AbstractMCEMEStep end

"""
    MCEM_MCMC(; sampler, turing_kwargs, sample_schedule, warm_start)

MCMC-based E-step for [`MCEM`](@ref). Accepts the native samplers
([`SaemixMH`](@ref), [`AdaptiveNoLimitsMH`](@ref)) or any Turing.jl-compatible sampler.

# Keyword Arguments
- `sampler`: Defaults to `SaemixMH()`, which needs no Turing. Turing samplers
  (`NUTS`, `MH`) require `import Turing`. Prefer `import` over `using Turing`: the latter
  brings Turing's `Laplace`, `MAP`, `MLE`, `loglikelihood`, `logprior` and `predict` into
  scope alongside the NoLimits exports of the same names, and every unqualified use then
  fails with an ambiguity error. To restore the pre-0.2.3 default, pass
  `MCEM_MCMC(sampler = Turing.NUTS(0.75), sample_schedule = 250)`.
- `turing_kwargs::NamedTuple`: forwarded to `Turing.sample`. The native samplers `SaemixMH`
  and `AdaptiveNoLimitsMH` read only its `n_samples`, the number of sweeps or steps per
  E-step. Its `n_samples` is overridden by `sample_schedule` and is read only when
  `sample_schedule = nothing`.
- `sample_schedule`: samples per E-step — `Int`, `Vector{Int}`, `Function(iter)->Int`, or
  `nothing` (use `turing_kwargs.n_samples`, default 100). Defaults to `100`.
- `warm_start::Bool = true`: initialize sampler from previous iteration's modes. With `false` every
  E-step after the first starts a new chain from a prior draw; with `SaemixMH` that chain
  first runs `cold_start_sweeps` (default 50) burn-in sweeps that are discarded, so each
  E-step costs that many sweeps more.
- `thin::Int = 4`: keep every `thin`-th draw of the chain for the M-step (and the
  closed-form statistics), but never fewer than 25 draws: the effective interval is
  `max(1, min(thin, S ÷ 25))` for `S` draws per E-step, so small schedules are not thinned.
  Each kept draw costs one log-likelihood evaluation per M-step objective evaluation
  (typically dozens, with dual numbers), while a further MCMC sweep costs only a few, so
  using autocorrelated neighbours buys little Monte Carlo precision at a high price;
  subsampling the chain is then the efficient choice (Geyer 1992, Stat. Sci. 7:473;
  MacEachern & Berliner 1994, Am. Stat. 48:188). `thin = 1` keeps every draw.
"""
struct MCEM_MCMC{S, K, SS} <: AbstractMCEMEStep
    sampler::S
    turing_kwargs::K
    sample_schedule::SS
    warm_start::Bool
    thin::Int

    function MCEM_MCMC(
            sampler::S, turing_kwargs::K, sample_schedule::SS, warm_start, thin::Integer = 4
        ) where {S, K, SS}
        _check_sample_schedule(sample_schedule)
        _check_turing_kwargs("MCEM", turing_kwargs)
        _em_check_sampler("MCEM", sampler)
        thin >= 1 || error("MCEM: thin must be ≥ 1. Got: $thin")
        return new{S, K, SS}(sampler, turing_kwargs, sample_schedule, warm_start, Int(thin))
    end
end

# Draws kept for the M-step from `S` E-step draws under `MCEM_MCMC(thin = t)`: every
# `max(1, min(t, S ÷ 25))`-th, ending at the last draw (never fewer than 25 kept).
@inline _mcem_thin_step(thin::Int, S::Int) = max(1, min(thin, S ÷ 25))

function _mcem_thin(samples::AbstractMatrix, thin::Int)
    S = size(samples, 2)
    k = _mcem_thin_step(thin, S)
    k == 1 && return samples
    return samples[:, (S - k * (S ÷ k - 1)):k:S]
end

# `sample_schedule` may be an Int, a vector of per-iteration counts, a function of the
# iteration, or `nothing` (fall back to `turing_kwargs[:n_samples]`). Only the first two
# can be checked up front; a callable is checked per iteration in `_mcem_schedule`.
function _check_sample_schedule(s)
    s === nothing && return nothing
    if s isa Integer
        s >= 1 || error("MCEM: sample_schedule must be ≥ 1. Got: $s")
    elseif s isa AbstractVector
        isempty(s) && error("MCEM: sample_schedule vector must not be empty.")
        all(x -> x isa Integer, s) ||
            error("MCEM: every sample_schedule entry must be an integer. Got: $s")
        all(>=(1), s) ||
            error("MCEM: every sample_schedule entry must be ≥ 1. Got: $s")
    elseif !applicable(s, 1)
        error("MCEM: sample_schedule must be an integer, a vector of integers, a function of the iteration or `nothing`. Got: $(repr(s))")
    end
    return nothing
end

function MCEM_MCMC(;
        sampler = SaemixMH(),
        turing_kwargs = NamedTuple(),
        sample_schedule = 100,
        warm_start::Bool = true,
        thin::Integer = 4
    )
    return MCEM_MCMC(sampler, turing_kwargs, sample_schedule, warm_start, thin)
end

"""
    MCEM_IS(; n_samples, proposal, adapt, warm_start_mcmc_iters, mcmc_warmup)

Importance Sampling E-step for [`MCEM`](@ref).

Draws `n_samples` random-effect vectors from a proposal distribution `q(b)` and
reweights them by `log p(y, b | θ_k) - log q(b)` to form a self-normalized
Monte Carlo approximation of the Q-function.

# Keyword Arguments
- `n_samples::Int = 500`: number of IS draws per E-step.
- `proposal`: proposal mode, one of:
  - `:laplace` (default) — per batch, a multivariate t (ν = 4) centered at the
    posterior mode of the random effects with scale from the Laplace curvature there
    (Booth & Hobert 1999). Used when every RE of the batch is `Normal`/`MvNormal`;
    other batches (and failed mode searches) use `:gaussian`.
  - `:prior` — draw each RE level from its current prior `p(b | θ_k)`.
  - `:gaussian` — block-diagonal Gaussian in bijected space, adapted
    from previous iteration's samples via Haario-Welford statistics.
  - `Function` — user-supplied function with signature
    `(θ, batch_info, re_dists, rng, n_samples) -> (samples::Matrix, log_qs::Vector)`.
- `adapt::Bool = true`: update Gaussian proposal blocks after each IS iteration.
- `ramp::Bool = true`: grow the number of draws linearly from `min(n_samples, max(20, n_samples ÷ 10))` at
  the first iteration to `n_samples` at half of `maxiters` (full size afterwards), as in
  MCEM practice (Wei & Tanner 1990; Booth & Hobert 1999): early iterations far from the
  optimum need no precise E-step. The convergence test only stops at the full size.
- `warm_start_mcmc_iters::Int = 0`: run this many MCMC iterations before switching
  to IS. If > 0, `mcmc_warmup` must be provided (or defaults are used).
- `mcmc_warmup`: an [`MCEM_MCMC`](@ref) for the warm-up phase, or `nothing` to use
  default MCMC options.
"""
struct MCEM_IS{PR, WM} <: AbstractMCEMEStep
    n_samples::Int
    proposal::PR
    adapt::Bool
    warm_start_mcmc_iters::Int
    mcmc_warmup::WM   # MCEM_MCMC or nothing
    ramp::Bool
end

function MCEM_IS(;
        n_samples::Int = 500,
        proposal = :laplace,
        adapt::Bool = true,
        warm_start_mcmc_iters::Int = 0,
        mcmc_warmup = nothing,
        ramp::Bool = true
    )
    n_samples > 0 || throw(ArgumentError("n_samples must be > 0"))
    warm_start_mcmc_iters >= 0 || throw(ArgumentError("warm_start_mcmc_iters must be ≥ 0"))
    mcmc_warmup === nothing || mcmc_warmup isa MCEM_MCMC ||
        throw(ArgumentError("MCEM_IS: mcmc_warmup must be an MCEM_MCMC or nothing; got $(typeof(mcmc_warmup)). Pass a sampler as MCEM_MCMC(sampler = ...)."))
    if warm_start_mcmc_iters > 0 && mcmc_warmup === nothing
        mcmc_warmup = MCEM_MCMC()
    end
    return MCEM_IS(n_samples, _as_symbol(proposal), adapt, warm_start_mcmc_iters, mcmc_warmup, ramp)
end

struct EMOptions{T}
    maxiters::Int
    rtol_theta::T
    atol_theta::T
    rtol_Q::T
    atol_Q::T
    consecutive_params::Int
    convergence_window::Int
end

"""
    MCEM(; optimizer, optim_kwargs, adtype, e_step,
           sampler, turing_kwargs, sample_schedule, warm_start,
           verbose, progress, maxiters, rtol_theta, atol_theta, rtol_Q,
           atol_Q, consecutive_params, ebe_optimizer, ebe_optim_kwargs, ebe_adtype,
           ebe_grad_tol, ebe_multistart_n, ebe_multistart_k, ebe_multistart_max_rounds,
           ebe_multistart_sampling, ebe_rescue_on_high_grad, ebe_rescue_multistart_n,
           ebe_rescue_multistart_k, ebe_rescue_max_rounds, ebe_rescue_grad_tol,
           ebe_rescue_multistart_sampling, lb, ub,
           precondition, builtin_stats, resid_var_param, re_cov_params,
           re_mean_params) <: FittingMethod

Monte Carlo Expectation-Maximization for random-effects models. At each EM iteration the
E-step draws random effects; the M-step maximizes the Monte Carlo Q-function over the
fixed effects. With `DataModel(...; likelihood_weights)` the E-step draws (and importance
weights) stay unweighted and each individual's conditional log-likelihood in the Q-function
is multiplied by its weight: a weighted complete-data EM, which differs from the weighted
marginal likelihood that `Laplace`/`FOCEI`/`GHQuadrature` maximize.

# Keyword Arguments
- `optimizer`: M-step Optimization.jl optimizer. Defaults to `LBFGS` with backtracking.
- `optim_kwargs::NamedTuple = (; iterations=10, g_abstol=1e-4, f_reltol=1e-6)`: keyword arguments
  for the M-step `solve`. The M-step is warm-started at the current iterate and only has to
  increase the Monte Carlo Q-function (generalized EM, Dempster, Laird & Rubin 1977), whose
  maximizer is itself only known up to Monte Carlo error, so a few quasi-Newton iterations
  per EM iteration suffice; the EM fixed point is unchanged.
- `adtype`: AD backend for the M-step. Defaults to `AutoForwardDiff()`, whose gradient
  cost grows with the number of numerically optimized parameters (e.g. network weights).
  `AutoEnzyme()` (reverse mode, after `using Enzyme`) is supported for networks other
  than SimpleChains. Any `adtype` other than ForwardDiff or FiniteDiff evaluates the
  numeric M-step objective serially, whatever `serialization` is.
- `e_step`: E-step strategy. Either [`MCEM_MCMC`](@ref) or [`MCEM_IS`](@ref). When
  omitted, defaults to `MCEM_MCMC` constructed from the legacy keyword arguments below.
- `sampler`: (legacy) E-step sampler; used when `e_step` is not provided. Defaults to `SaemixMH()`.
- `turing_kwargs::NamedTuple`: (legacy) forwarded to `Turing.sample`. Its `n_samples` is
  overridden by `sample_schedule` unless `sample_schedule = nothing`.
- `sample_schedule::Int = 25`: (legacy) MCMC samples per E-step iteration. Each kept draw
  is evaluated in every M-step objective evaluation, which dominates the cost of an iteration;
  25 warm-started SaemixMH sweeps (6 MH kernel steps each) per iteration were as accurate
  as 100 at a third to half of the cost per iteration in benchmark fits (an explicit
  `MCEM_MCMC()` keeps its own default of 100 sweeps, thinned to 25 draws). The draws are
  thinned as in [`MCEM_MCMC`](@ref) with `thin = 4`: from 50 draws on, every
  `min(4, S ÷ 25)`-th of the `S` draws is kept.
- `warm_start::Bool = true`: (legacy) initialize sampler from previous iteration's modes. With `false` every
  E-step after the first starts a new chain from a prior draw; with `SaemixMH` that chain
  first runs `cold_start_sweeps` (default 50) burn-in sweeps that are discarded, so each
  E-step costs that many sweeps more.
- `verbose::Bool = false`: print per-iteration diagnostics.
- `progress::Bool = true`: show a progress bar.
- `store_diagnostics::Bool = false`: store per-iteration parameter trajectories
  (`θ_hist`) in the result diagnostics. Disabled by default to save memory.
- `diagnostics_every::Int = 1`: when `store_diagnostics=true`, store only every n-th
  iteration. E.g. `diagnostics_every=10` keeps one snapshot per 10 iterations.
- `maxiters::Int = 100`: maximum number of EM iterations.
- `rtol_theta = 1e-3`, `atol_theta = 1e-4`: convergence tolerances on fixed effects
  (transformed scale). Each coordinate's drift between the two half-window means of the
  last `convergence_window` iterates must satisfy
  `drift ≤ max(atol, rtol * scale, 2 * mc_se)`, where `scale` is the max-abs older-half
  mean (floored at 1) and `mc_se` is the Monte-Carlo standard error of the half-mean
  difference estimated from the window itself. Set both to `0` to disable early stopping.
- `rtol_Q = 1e-3`, `atol_Q = 1e-4`: same windowed drift test applied to the Q-function
  history; any non-finite Q in the window fails the check.
- `consecutive_params::Int = 3`: consecutive iterations on which both the θ and the Q
  drift tests must pass before the fit stops early.
- `convergence_window::Int = 20`: window length (≥ 4; compared halves have length
  `convergence_window ÷ 2`) for the drift tests, so the earliest possible stop is
  iteration `convergence_window + consecutive_params - 1`.
  A fit whose drift tests pass is converged only if the score check of [`SAEM`](@ref) puts the
  estimate close to the maximum of the likelihood (`get_notes(res).score_check`, `score_checks`,
  `not_converged`). The check does not change the estimate.
  With more than 30 free coordinates the drift tests decide alone.
- `ebe_optimizer`, `ebe_optim_kwargs`, `ebe_adtype`, `ebe_grad_tol`: EBE inner optimizer.
- `ebe_multistart_n`, `ebe_multistart_k` (default 1), `ebe_multistart_max_rounds`,
  `ebe_multistart_sampling`: multistart settings for EBE mode computation.
- `ebe_rescue_on_high_grad` (default `false`), `ebe_rescue_multistart_n`,
  `ebe_rescue_multistart_k`, `ebe_rescue_max_rounds`, `ebe_rescue_grad_tol`,
  `ebe_rescue_multistart_sampling`: rescue multistart settings when an EBE mode has a
  high gradient norm. Disabled by default.
- `builtin_stats = :auto`: closed-form M-step for the parameters whose Monte Carlo
  Q-maximizer is available in closed form from sufficient statistics (Gaussian/log-normal
  random-effect means and covariances, the residual scale, supported HMM emissions), with
  the same routing rules as [`SAEM`](@ref).
  - `:auto` — detect the eligible blocks from the model (default).
  - `:closed_form` (alias `:gaussian_re`) — use the maps given below, no detection.
  - `:none` — optimize every free parameter numerically (the pre-0.2.10 M-step).

  Routing is hybrid: eligible parameters are updated in closed form and frozen for the
  iteration, everything else is optimized numerically as before, and the numeric problem is
  skipped entirely when nothing is left. The path is disabled automatically for an
  [`MCEM_IS`](@ref) E-step (its draws are weighted, the statistics are not) and when
  `extra_objective` is passed (the M-step is then not separable). The statistics are a plain
  Monte Carlo average over the current E-step draws — MCEM carries no
  stochastic-approximation state.
- `resid_var_param::Symbol = :σ`: fixed-effect name for the residual standard deviation,
  or a NamedTuple of outcome column to parameter name. Autodetected under `:auto`.
- `re_cov_params::NamedTuple = NamedTuple()`: mapping of RE name to covariance parameter.
  Autodetected under `:auto`.
- `re_mean_params::NamedTuple = NamedTuple()`: mapping of RE name to mean parameter.
  Autodetected under `:auto`.
- `lb`, `ub`: bounds on the transformed fixed-effect scale, or `nothing`. They apply to the
  numeric M-step only, not to closed-form updates (use `builtin_stats = :none` for those).
- Mini-batching (E-step on a subset of batches per iteration): wrap the method in
  [`MiniBatch`](@ref).
- `precondition::Bool = true`: optimize the scaled offset `z` with
  `θ_transformed = θ0 + s .* z`, so every fit starts at `z = 0` and no coordinate can be
  frozen by an unlucky starting value. `s` is 1 for any coordinate already in log/logit
  space and `max(abs(θ0), 1)` for a genuinely natural-scale `:identity` coordinate. Set
  `false` to optimize the transformed vector directly. Note that with preconditioning on, the
  optimizer object behind [`get_raw`](@ref) works in `z`; [`get_params`](@ref) always returns
  the usual scales.
- `louis = :deferred`: observed Fisher information for Wald UQ, estimated with Louis' identity
  (Louis 1982) from posterior draws of the random effects.
  `compute_uq(res; method = :wald)` uses it in place of the FOCEI/Laplace marginal
  Hessian (diagnostic `approximation_method = :louis`); an explicit `re_approx`,
  `re_approx_method`, `constants` or `constants_re` in `compute_uq` selects the marginal
  Hessian again. Values:
  - `:deferred` (default): the draws of `:posterior` are taken at the first such
    `compute_uq` call instead of in the fit, from copies of the fit's final chains (or
    proposals) and random-number streams, so the information is bitwise that of
    `:posterior`; the result is cached in the fit. Until then `get_notes(res).louis.status`
    is `:deferred`. A fit with `store_data_model = false` needs `compute_uq(res; dm)` with
    the fitted data (other data: marginal Hessian, with a warning). `save_fit` does not keep
    the deferred state.
  - `:online`: the draws of the final E-step. They target the posterior at the
    previous iterate, and self-normalized importance weights move them to the estimate
    (`MCEM_IS` draws keep their importance weights in both the mean and the covariance).
    With the default 25 draws per batch the information is noisy when the random effects
    are strongly shrunk.
  - `:posterior`: `louis_draws` fresh draws per batch at the estimate, continuing copies of
    the final chains in one call of the E-step sampler per batch, with forked per-batch
    random-number generators.
  - `false`: no Louis information; Wald UQ uses the marginal Hessian.
  Louis draws no random numbers from the fit's streams, so the estimates are bitwise
  identical for every value. No information is stored under `MiniBatch`. A fit restored with
  `load_fit` keeps `get_notes(res).louis`, but Wald UQ of a restored MCEM fit needs a refit
  (`load_fit` does not keep the method options).
  `get_notes(res).louis` also stores a batch-means estimate of the Monte Carlo error of
  the Louis standard errors (`se_mc`, `se_mc_rel`); when a relative error exceeds 10 %,
  `compute_uq` warns and falls back to the marginal Hessian. Standard errors with an
  estimated error of 5 to 10 % are compared with the curvature of the Laplace marginal
  likelihood (`curvature`); a difference above 15 % has the same effect. The error is large
  for the SD of a random effect with few levels.
- `louis_draws::Int = 500`: draws per batch for `louis = :posterior` and `:deferred`.
- `laplace_finish::Bool = false`: `true` ends with a [`Laplace`](@ref) fit from the MCEM estimate and keeps its
  estimate if the likelihood sampled at both is not lower; see [`SAEM`](@ref).
- `refinements`: symbols of the parts `:nested_sums` and `:mixtures` (without effect unless `:mixture_start` is set), on by
  default, and `:mixture_start` (start values from a [`Laplace`](@ref) fit), `:small_units` (lower bound of the SDs only),
  `:curvature_guard`, `:curvature` and `:step_limit`, off by default; see [`SAEM`](@ref).
"""
struct MCEM{O, K, A, ES, EO, EB, ER, L, U, US, RV, RC, RM} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    e_step::ES           # AbstractMCEMEStep (MCEM_MCMC or MCEM_IS)
    em::EO
    ebe::EB
    ebe_rescue::ER
    lb::L
    ub::U
    update_schedule::US
    verbose::Bool
    progress::Bool
    store_diagnostics::Bool
    diagnostics_every::Int
    precondition::Bool
    builtin_stats::Symbol
    resid_var_param::RV
    re_cov_params::RC
    re_mean_params::RM
    louis::Symbol
    louis_draws::Int
    laplace_finish::Bool
    refinements::Vector{Symbol}
end

function MCEM(;
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        optim_kwargs = (; iterations = 10, g_abstol = 1.0e-4, f_reltol = 1.0e-6),
        adtype = Optimization.AutoForwardDiff(),
        e_step = nothing,
        sampler = SaemixMH(),
        turing_kwargs = NamedTuple(),
        sample_schedule = 25,
        warm_start = true,
        verbose = false,
        progress = true,
        maxiters = 100,
        rtol_theta = 1.0e-3,
        atol_theta = 1.0e-4,
        rtol_Q = 1.0e-3,
        atol_Q = 1.0e-4,
        consecutive_params = 3,
        convergence_window::Int = 20,
        ebe_optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        ebe_optim_kwargs = NamedTuple(),
        ebe_adtype = Optimization.AutoForwardDiff(),
        ebe_grad_tol = :auto,
        ebe_multistart_n = 50,
        ebe_multistart_k = 1,
        ebe_multistart_max_rounds = 5,
        ebe_multistart_sampling = :lhs,
        ebe_rescue_on_high_grad = false,
        ebe_rescue_multistart_n = 128,
        ebe_rescue_multistart_k = 32,
        ebe_rescue_max_rounds = 8,
        ebe_rescue_grad_tol = ebe_grad_tol,
        ebe_rescue_multistart_sampling = ebe_multistart_sampling,
        lb = nothing,
        ub = nothing,
        store_diagnostics::Bool = false,
        diagnostics_every::Int = 1,
        precondition::Bool = true,
        builtin_stats = :auto,
        resid_var_param = :σ,
        re_cov_params = NamedTuple(),
        re_mean_params = NamedTuple(),
        louis::Union{Bool, Symbol} = :deferred,
        louis_draws::Int = _LOUIS_DRAWS,
        laplace_finish::Bool = false,
        refinements = _MCEM_REFINEMENTS_ON
    )
    refinements = _em_refinements("MCEM", refinements)
    louis = _louis_mode("MCEM", louis, louis_draws)
    diagnostics_every >= 1 ||
        error("MCEM: diagnostics_every must be ≥ 1. Got: $diagnostics_every")
    convergence_window >= 4 ||
        error("MCEM: convergence_window must be ≥ 4. Got: $convergence_window")
    maxiters >= 1 ||
        error("MCEM: maxiters must be ≥ 1. Got: $maxiters")
    consecutive_params >= 1 ||
        error("MCEM: consecutive_params must be ≥ 1. Got: $consecutive_params")
    builtin_stats = _as_symbol(builtin_stats)
    _em_check_options(
        "MCEM", builtin_stats, maxiters, convergence_window, 20;
        rtol_theta, atol_theta, rtol_Q, atol_Q
    )
    e_step === nothing || e_step isa AbstractMCEMEStep ||
        throw(ArgumentError("MCEM: e_step must be an MCEM_MCMC, an MCEM_IS or nothing; got $(typeof(e_step)). Pass a sampler as `sampler = ...` or MCEM_MCMC(sampler = ...)."))
    # When e_step is not provided, build MCEM_MCMC from legacy kwargs (backward compat)
    e_step_actual = if e_step === nothing
        MCEM_MCMC(sampler, _as_namedtuple(turing_kwargs), sample_schedule, warm_start)
    else
        e_step
    end
    em = EMOptions(
        maxiters, Float64(rtol_theta), Float64(atol_theta), Float64(rtol_Q), Float64(atol_Q),
        consecutive_params, convergence_window
    )
    ebe = EBEOptions(
        ebe_optimizer, _as_namedtuple(ebe_optim_kwargs), ebe_adtype, ebe_grad_tol,
        ebe_multistart_n, ebe_multistart_k, ebe_multistart_max_rounds,
        ebe_multistart_sampling
    )
    ebe_rescue = EBERescueOptions(
        ebe_rescue_on_high_grad, ebe_rescue_multistart_n,
        ebe_rescue_multistart_k, ebe_rescue_max_rounds,
        ebe_rescue_grad_tol, ebe_rescue_multistart_sampling
    )
    return MCEM(
        optimizer, _optim_kwargs_nt("MCEM", optim_kwargs), _normalize_adtype(adtype), e_step_actual, em, ebe, ebe_rescue,
        lb, ub, :all, verbose, progress, store_diagnostics,
        diagnostics_every, precondition, _as_symbol(builtin_stats), resid_var_param,
        re_cov_params, re_mean_params, louis, louis_draws, laplace_finish, refinements
    )
end

"""
    MCEMMAP(; kwargs...) <: FittingMethod

Prior-aware [`MCEM`](@ref): estimates the mode of the marginal posterior of the fixed
effects, `argmax_θ log p(y | θ) + log p(θ)`, with the fixed-effect priors declared in
`@fixedEffects`. Takes the same keyword arguments as [`MCEM`](@ref) and requires priors on
at least one free fixed effect, like [`MAP`](@ref).

The E-step is unchanged; the log-prior is added once to the M-step objective, on the natural
(untransformed) scale with no Jacobian, as in [`MAP`](@ref). Closed-form M-step updates
ignore the prior, so parameters with a prior are updated numerically; the others keep them. The reported objective,
`get_loglikelihood` and information criteria exclude the prior; `get_notes(res).log_prior`
holds the log-prior at the estimate. Wald UQ adds the curvature of the log-prior to the
information (posterior-mode standard errors). Under [`MiniBatch`](@ref) the log-prior is not
scaled.
"""
struct MCEMMAP{O, K, A, ES, EO, EB, ER, L, U, US, RV, RC, RM} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    e_step::ES
    em::EO
    ebe::EB
    ebe_rescue::ER
    lb::L
    ub::U
    update_schedule::US
    verbose::Bool
    progress::Bool
    store_diagnostics::Bool
    diagnostics_every::Int
    precondition::Bool
    builtin_stats::Symbol
    resid_var_param::RV
    re_cov_params::RC
    re_mean_params::RM
    louis::Symbol
    louis_draws::Int
    laplace_finish::Bool
    refinements::Vector{Symbol}
end

MCEMMAP(; kwargs...) = _as_map_method(MCEMMAP, MCEM(; kwargs...))

const _MCEMLike = Union{MCEM, MCEMMAP}
_is_em_map(::MCEMMAP) = true
_mcem_sampler(e_step) = (es = _mcmc_e_step(e_step); es === nothing ? nothing : es.sampler)
_em_nested_sums(m::_MCEMLike) = :nested_sums in m.refinements

# MCEMResult is a StandardOptimizationResult{:mcem} alias (see common.jl).

function get_closed_form_mstep_used(res::MCEMResult)
    notes = res.notes
    if notes isa NamedTuple && hasproperty(notes, :closed_form_mstep_used)
        return Bool(getproperty(notes, :closed_form_mstep_used))
    end
    return false
end

# MCEM's closed-form M-step reuses SAEM's resolver verbatim, so the eligibility rules,
# autodetection and shared-target exclusions are identical for both estimators.
function _mcem_saem_opts(method::_MCEMLike)
    return SAEM(;
        builtin_stats = method.builtin_stats,
        resid_var_param = method.resid_var_param,
        re_cov_params = method.re_cov_params,
        re_mean_params = method.re_mean_params
    ).saem
end

mutable struct _MCEMDiagnostics{T}
    θ_hist::Vector{AbstractVector{T}}
    Q_hist::Vector{T}
    dθ_abs::Vector{T}
    dθ_rel::Vector{T}
    dQ_abs::Vector{T}
    dQ_rel::Vector{T}
    drift_θ::Vector{T}
    drift_Q::Vector{T}
    samples::Vector{Int}
    ess_hist::Vector{Float64}   # mean ESS across batches; NaN for MCMC iterations
end

function _mcem_schedule(samplespec, iter::Int)
    samplespec === nothing && return 0
    samplespec isa Integer && return samplespec
    samplespec isa AbstractVector && return samplespec[min(iter, length(samplespec))]
    S = samplespec(iter)
    S isa Integer ||
        error("MCEM: sample_schedule returned $(repr(S)) at iteration $iter; it must return an integer.")
    return S
end

function _extract_b_samples(chain, info::REBatchInfo, re_names::Vector{Symbol})
    nb = get_n_b(info)
    nb == 0 && return (zeros(Float64, 0, 0), Float64[], Float64[])
    names = MCMCChains.names(chain, :parameters)
    name_to_idx = Dict{String, Int}()
    for (i, n) in enumerate(names)
        name_to_idx[String(n)] = i
    end
    arr = _chain_array3(chain)
    iters, _, nchains = size(arr)
    ns = iters * nchains
    T = eltype(arr)
    samples = Matrix{T}(undef, nb, ns)

    col = 1
    for c in 1:nchains
        for t in 1:iters
            b = view(samples, :, col)
            for (ri, re) in enumerate(re_names)
                meta = get_re_info(info)[ri]
                levels = get_levels(get_re_map(meta))
                ranges = get_ranges(meta)
                for li in eachindex(levels)
                    r = ranges[li]
                    if get_is_scalar(meta)
                        key = string(re, "_vals[", li, "]")
                        idx = get(name_to_idx, key, 0)
                        if idx == 0 && li == 1
                            key = string(re, "_v1")
                            idx = get(name_to_idx, key, 0)
                        end
                        idx == 0 && error("Missing MCMC parameter $(key).")
                        b[first(r)] = arr[t, idx, c]
                    else
                        for k in 1:length(r)
                            key = string(re, "_vals[", li, "][", k, "]")
                            idx = get(name_to_idx, key, 0)
                            if idx == 0 && li == 1
                                key = string(re, "_v1[", k, "]")
                                idx = get(name_to_idx, key, 0)
                            end
                            idx == 0 && error("Missing MCMC parameter $(key).")
                            b[r[k]] = arr[t, idx, c]
                        end
                    end
                end
            end
            col += 1
        end
    end
    sym_names = Symbol.(String.(names))
    vals = Tuple(arr[end, i, end] for i in 1:length(sym_names))
    last_params = NamedTuple{Tuple(sym_names)}(vals)
    last_b = samples[:, end]
    return (samples, last_params, last_b)
end

function _re_dists_for_info(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        cache::_LLCache
    )
    model_funs = cache.model_funs
    helpers = cache.helpers
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    cache_re = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(cache_re)
    pairs = Vector{Pair{Symbol, Vector{Distributions.Distribution}}}(
        undef, length(re_names)
    )
    for (ri, re) in enumerate(re_names)
        info_re = get_re_info(info)[ri]
        levels = get_levels(get_re_map(info_re))
        dists = Vector{Distributions.Distribution}(undef, length(levels))
        for (li, level) in enumerate(levels)
            rep_idx = get_reps(info_re)[li]
            const_cov = get_const_cov(get_individuals(dm)[rep_idx])
            d = dists_builder(θ_re, const_cov, model_funs, helpers)
            dists[li] = getproperty(d, re)
        end
        pairs[ri] = re => dists
    end
    return NamedTuple(pairs)
end

# The distributions of `re` at the levels of a batch, as a function of the batch. Built once if they
# use fixed effects only, since all levels then have the same.
function _re_dists_by_batch(dm::DataModel, θ::ComponentArray, cache::_LLCache, re::Symbol)
    model = get_model(dm)
    all(in(get_names(get_fixed(model))), getfield(get_re_syms(get_random(model)), re)) ||
        return info -> getproperty(_re_dists_for_info(dm, info, θ, cache), re)
    ri = findfirst(==(re), get_re_names(get_laplace_cache(get_re_group_info(dm))))
    dists = create_random_effect_distribution(get_random(model))(
        _symmetrize_psd_params(θ, get_fixed(model)), get_const_cov(first(get_individuals(dm))),
        cache.model_funs, cache.helpers
    )
    return info -> fill(getproperty(dists, re), length(get_levels(get_re_map(get_re_info(info)[ri]))))
end

function _filter_b_samples_by_prior(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        samples::AbstractMatrix
    )
    size(samples, 2) == 0 && return samples
    dists_by_re = _re_dists_for_info(dm, info, θ, cache)
    keep = trues(size(samples, 2))
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    for s in 1:size(samples, 2)
        b = view(samples, :, s)
        ok = true
        for (ri, re) in enumerate(re_names)
            info_re = get_re_info(info)[ri]
            isempty(get_levels(get_re_map(info_re))) && continue
            dists = getproperty(dists_by_re, re)
            for (li, level_id) in enumerate(get_levels(get_re_map(info_re)))
                v = _re_value_from_b(info_re, level_id, b)
                v === nothing && continue
                lp = _amh_logpdf(dists[li], v)
                if !isfinite(lp)
                    ok = false
                    break
                end
            end
            ok || break
        end
        keep[s] = ok
    end
    all(keep) && return samples
    idx = findall(keep)
    return samples[:, idx]
end

function _mcem_sample_batch(
        dm, info, θ, const_cache, cache, sampler, turing_kwargs, rng,
        re_names, warm_start, last_params;
        anneal_sds::NamedTuple = NamedTuple(),
        outer_iter::Int = 1,
        xtab = nothing
    )
    if sampler isa SaemixMH
        error("SAEM internal error: SaemixMH dispatched to generic _mcem_sample_batch with cache type $(typeof(cache)). This usually means a threaded SAEM path passed a cache vector instead of a per-thread cache.")
    end
    _require_ext(
        :NoLimitsTuringExt, :Turing,
        "Running the E-step with a Turing sampler ($(nameof(typeof(sampler))))"
    )
    return _mcem_sample_batch_turing(
        dm, info, θ, const_cache, cache, sampler,
        turing_kwargs, rng, re_names, warm_start, last_params;
        anneal_sds = anneal_sds, outer_iter = outer_iter
    )
end

# Turing-backed E-step; filled in by NoLimitsTuringExt.
function _mcem_sample_batch_turing end

# ---------------------------------------------------------------------------
# Importance Sampling E-step infrastructure
# ---------------------------------------------------------------------------

# Initialize one _REAdaptBlock per RE group for a given batch.
# Reuses _amh_init_cov (adaptive_mh.jl) for prior-based initial covariance.
# lp_offset and level_inds are set to dummy values — they are only used by
# _amh_step_block! (MH path), not by _amh_haario_update! (reused here).
function _is_init_proposal_blocks(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        cache::_LLCache,
        re_names::Vector{Symbol},
        re_types::NamedTuple;
        init_scale::Float64 = 1.0,
        eps_reg::Float64 = 1.0e-6
    )
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    blocks = Vector{_REAdaptBlock}(undef, length(re_names))
    for (ri, re) in enumerate(re_names)
        re_info = get_re_info(info)[ri]
        dim = get_dim(re_info)
        n_levels = length(get_levels(get_re_map(re_info)))
        re_type = getproperty(re_types, re)
        # Get representative distribution from first active level
        dist = if n_levels > 0
            rep_idx = get_reps(re_info)[1]
            const_cov = get_const_cov(get_individuals(dm)[rep_idx])
            dists = dists_builder(θ, const_cov, model_funs, helpers)
            getproperty(dists, re)
        else
            nothing
        end
        C = dist !== nothing ? _amh_init_cov(dist, dim, init_scale, eps_reg) :
            (init_scale + eps_reg) .* Matrix{Float64}(I(max(dim, 1)))
        pdim = size(C, 1)  # proposal dimension (d for an MvLogitNormal on the (d+1)-simplex)
        blocks[ri] = _REAdaptBlock(
            re, re_type, dim, n_levels, ri,
            0,           # lp_offset — unused for IS
            Vector{Int}[],  # level_inds — unused for IS
            C,
            _amh_chol_L(C, pdim),
            zeros(Float64, pdim),
            zeros(Float64, pdim, pdim),
            0
        )
    end
    return blocks
end

# `re_0` of `fit_model` (SAEM/MCEM) as one flat natural-scale b per batch. `re_0` is a
# `FitResult` (its EBEs) or a NamedTuple of DataFrames shaped like `get_random_effects`
# output: per random effect, the grouping column plus the value column(s).
function _em_re_0_bstars(dm::DataModel, batch_infos, re_0)
    re_0 isa FitResult && (re_0 = get_random_effects(dm, re_0))
    re_0 = _as_namedtuple(re_0)
    re_0 isa NamedTuple ||
        throw(ArgumentError("re_0 must be a FitResult or a NamedTuple of DataFrames shaped like get_random_effects output; got $(typeof(re_0))."))
    cache = get_laplace_cache(get_re_group_info(dm))
    re_groups = get_re_groups(get_random(get_model(dm)))
    re_names = get_re_names(cache)
    lookups = map(re_names) do re
        haskey(re_0, re) || error("re_0 has no table for random effect $(re).")
        df = getfield(re_0, re)
        col = getfield(re_groups, re)
        vcols = [c for c in propertynames(df) if c != col]
        # several value columns are matched by their component index, not their order (#421)
        if length(vcols) > 1
            idx = map(vcols) do c
                m = match(Regex("^" * string(re) * "_(\\d+)\$"), string(c))
                m === nothing ? nothing : parse(Int, m[1])
            end
            any(isnothing, idx) &&
                error("re_0.$(re): value columns $(vcols) must be named $(re)_1, $(re)_2, ... as in get_random_effects output.")
            vcols = vcols[sortperm(idx)]
        end
        Dict(
            string(df[k, col]) => reduce(vcat, (df[k, c] for c in vcols); init = Float64[])
                for k in 1:nrow(df)
        )
    end
    return map(batch_infos) do info
        b = zeros(Float64, get_n_b(info))
        for (ri, re) in enumerate(re_names)
            rei = get_re_info(info)[ri]
            for (li, id) in enumerate(get_levels(get_re_map(rei)))
                lvl = get_re_index(cache)[ri].levels[id]
                v = get(lookups[ri], string(lvl), nothing)
                v === nothing &&
                    error("re_0.$(re) has no row for level $(lvl) of column $(getfield(re_groups, re)).")
                r = get_ranges(rei)[li]
                length(v) == length(r) ||
                    error("re_0.$(re) level $(lvl) has $(length(v)) values; expected $(length(r)).")
                b[r] .= v
            end
        end
        b
    end
end

# Prior-mean initial RE vector for one batch, retrying with up to 10 prior draws
# when the prior mean has a non-finite log-joint. Shared MCEM/SAEM pre-loop seed;
# `method_label` only flavors the error message.
@once function _em_seed_batch_b(
        dm::DataModel, info::REBatchInfo, θ0_u,
        const_cache::REConstantsCache, cache_init, rng::AbstractRNG,
        re_names, bi, method_label::String
    )
    b_init = _re_prior_mean_b(dm, info, θ0_u, const_cache, cache_init, re_names)
    logf = _laplace_logf_batch(dm, info, θ0_u, b_init, const_cache, cache_init)
    # Weight 0 is removal: its log-joint does not enter the objective.
    (isfinite(logf) || iszero(_batch_weight(dm, get_inds(info)))) && return b_init
    for _ in 1:10
        samp, _ = _is_prior_sample_batch(
            dm, info, θ0_u, const_cache, cache_init, rng, 1, re_names
        )
        b_cand = samp[:, 1]
        if isfinite(
                _laplace_logf_batch(
                    dm, info, θ0_u, b_cand, const_cache, cache_init
                )
            )
            return b_cand
        end
    end
    error(
        "$(method_label): Cannot find valid initial random effects for batch $bi after 10 tries. " *
            "Initial fixed-effect parameters likely produce -Inf log-likelihood. " *
            "Try different starting values. Individuals with likelihood weight 0 still enter " *
            "the E-step, which samples the unweighted posterior, so their observations need a " *
            "finite likelihood; drop such individuals from the data instead."
    )
end

# Would `_em_seed_batch_b` succeed for every batch at θ_u? Probed on a COPY of `rng`, so
# a feasible start leaves the caller's RNG stream (and hence the fit) unchanged.
@once function _em_start_seedable(
        dm::DataModel, batch_infos, θ_u, const_cache::REConstantsCache, cache_init,
        rng::AbstractRNG, re_names
    )
    probe = copy(rng)
    for info in batch_infos
        (get_n_b(info) == 0 || iszero(_batch_weight(dm, get_inds(info)))) && continue
        ok = try
            b = _re_prior_mean_b(dm, info, θ_u, const_cache, cache_init, re_names)
            isfinite(_laplace_logf_batch(dm, info, θ_u, b, const_cache, cache_init)) ||
                any(1:10) do _
                samp, _ = _is_prior_sample_batch(
                    dm, info, θ_u, const_cache, cache_init, probe, 1, re_names
                )
                isfinite(_laplace_logf_batch(dm, info, θ_u, samp[:, 1], const_cache, cache_init))
            end
        catch
            false
        end
        ok || return false
    end
    return true
end

# Start repair for the EM methods. A start at which some batch has no finite log-joint for
# any RE draw (e.g. an RE scale that is invalid at θ0, or an observation mean outside the
# outcome's support) makes the pre-loop seed fail. Instead of erroring, move the start
# along the transformed-scale segment toward the model's declared initial values,
# θ(λ) = λ θ0 + (1 - λ) θ_decl for λ = 1/2, 1/4, ..., 2^-8, 0, and use the first θ(λ)
# at which every batch can be seeded. Returns θ0_u unchanged when it is already feasible
# or when no point on the segment is (the seed then raises its usual error).
@once function _em_repair_start(
        dm::DataModel, batch_infos, θ0_u, const_cache::REConstantsCache, cache_init,
        rng::AbstractRNG, re_names, method_label::String
    )
    _em_start_seedable(dm, batch_infos, θ0_u, const_cache, cache_init, rng, re_names) &&
        return θ0_u
    fe = get_fixed(get_model(dm))
    transform, inv_transform = get_transform(fe), get_inverse_transform(fe)
    θ0_t, θd_t = transform(θ0_u), transform(get_θ0_untransformed(fe))
    for λ in (0.5 .^ (1:8)..., 0.0)
        θλ_u = inv_transform(λ .* θ0_t .+ (1 - λ) .* θd_t)
        if _em_start_seedable(dm, batch_infos, θλ_u, const_cache, cache_init, rng, re_names)
            @warn "$(method_label): no finite log-likelihood for any initial random effect at the given start; moved the start toward the model's declared initial values (λ = $(λ))."
            return θλ_u
        end
    end
    return θ0_u
end

# MCEM counterpart of `_saem_center!` (see the centering section in saem.jl): after the
# M-step shift a += δ and every stored sample / proposal mean / warm start of the paired RE
# term by -δ, δ = (IS-)weighted, precision-weighted mean over samples and levels of
# (η - prior mean), see `_cs_shift`. The likelihood is unchanged; the RE prior term improves. The IS proposal is N(μ_run, C) per
# level in the bijected space, which is the identity for the Normal/MvNormal REs paired here.
function _mcem_center!(
        pairs, θu, dm::DataModel, batch_infos, samples_by_batch, weights_by_batch,
        proposal_blocks, last_params, const_cache, cache, re_names; kw...
    )
    θn = copy(θu)
    # (IS-)weights of the draws; the RE prior term of each batch carries its batch weight
    function ws(bi)
        isassigned(samples_by_batch, bi) || return nothing
        wb, nS = _batch_weight(dm, get_inds(batch_infos[bi])), size(samples_by_batch[bi], 2)
        return weights_by_batch === nothing || !isassigned(weights_by_batch, bi) ?
            fill(wb / nS, nS) : wb .* weights_by_batch[bi] ./ sum(weights_by_batch[bi])
    end
    draws(bi) = eachcol(samples_by_batch[bi])
    for ps in _cs_groups(pairs), (p, δ) in zip(ps, _cs_shift(ps, dm, batch_infos, θu, cache, re_names, 1, draws, ws; kw...))
        ri = findfirst(==(p.re), re_names)
        lnm = p.mode === :lnmul
        idx = [_cs_batch_indices(info, re_names, p.re, p.k) for info in batch_infos]
        (isfinite(δ) && δ != 0) || continue
        setproperty!(
            θn, p.fe, (p.mode === :mul || lnm) ? getproperty(θn, p.fe) * exp(δ) :
                getproperty(θn, p.fe) + δ
        )
        # the RE moves the opposite way: η - δ, or η e^{-δ} for a log-normal RE
        fac = exp(-δ)
        kk = p.k == 0 ? 1 : p.k
        for bi in eachindex(batch_infos)
            isempty(idx[bi]) && continue
            if isassigned(samples_by_batch, bi)
                for i in idx[bi]
                    if lnm
                        samples_by_batch[bi][i, :] .*= fac
                    else
                        samples_by_batch[bi][i, :] .-= δ
                    end
                end
            end
            if proposal_blocks !== nothing && ri !== nothing
                # proposal blocks live in the bijected space (log η for log-normal REs)
                blk = proposal_blocks[bi][ri]
                length(blk.μ_run) >= kk && (blk.μ_run[kk] -= δ)
            end
            st = last_params[bi]
            if st isa _AdaptiveMHState
                for i in idx[bi]
                    st.b_current[i] = lnm ? st.b_current[i] * fac : st.b_current[i] - δ
                end
            elseif st isa _SaemixMHState
                for i in idx[bi]
                    st.b[i] = lnm ? st.b[i] * fac : st.b[i] - δ
                end
            elseif st isa AbstractVector
                v = copy(st)
                for i in idx[bi]
                    v[i] = lnm ? v[i] * fac : v[i] - δ
                end
                last_params[bi] = v
            elseif st isa NamedTuple && isassigned(samples_by_batch, bi)
                last_params[bi] = _b_to_last_params(
                    samples_by_batch[bi][:, end], batch_infos[bi], re_names
                )
            end
        end
    end
    return θn
end

# Guard for the native samplers' own initial draw. An unchecked prior draw with a
# non-finite log-joint deadlocks the chain: the acceptance ratio becomes NaN, so no
# proposal is ever accepted and the M-step is skipped every iteration. Returns `b`
# unchanged (no extra RNG draws) whenever it is already finite.
@once function _em_vet_init_b(
        dm::DataModel, info::REBatchInfo, θ_re,
        b::Vector{Float64}, const_cache::REConstantsCache, cache,
        rng::AbstractRNG, re_names, method_label::String
    )
    isempty(b) && return b
    isfinite(_laplace_logf_batch(dm, info, θ_re, b, const_cache, cache)) && return b
    return Vector{Float64}(
        _em_seed_batch_b(
            dm, info, θ_re, const_cache, cache, rng, re_names,
            "(sampler init)", method_label
        )
    )
end

# Draw n_samples from the prior proposal for a single batch.
# Returns (samples::Matrix{Float64}(n_b, n_samples), log_qs::Vector{Float64}).
function _is_prior_sample_batch(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        n_samples::Int,
        re_names::Vector{Symbol}
    )
    nb = get_n_b(info)
    if nb == 0
        return (zeros(Float64, 0, n_samples), zeros(Float64, n_samples))
    end
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    # Hoist the per-level prior distributions out of the sample loop: they depend
    # only on (θ, const_cov of the level representative), both invariant across the
    # n_samples draws. Rebuilding the full RE NamedTuple plus the runtime-Symbol
    # `getproperty` per draw measured 2.2× slower at the 500-sample default.
    dist_table = [
        begin
                re_info = get_re_info(info)[ri]
                # `map(identity, ...)` narrows the Any-inferred comprehension to a
                # concrete eltype for single-family REs → typed rand/logpdf below.
                map(
                    identity,
                    [
                        getproperty(
                            dists_builder(
                                θ,
                                get_const_cov(get_individuals(dm)[get_reps(re_info)[li]]),
                                model_funs, helpers
                            ),
                            re
                        )
                        for li in eachindex(get_levels(get_re_map(re_info)))
                    ]
                )
            end
            for (ri, re) in enumerate(re_names)
    ]
    samples = Matrix{Float64}(undef, nb, n_samples)
    log_qs = zeros(Float64, n_samples)
    for m in 1:n_samples
        b = view(samples, :, m)
        lq = 0.0
        for (ri, re) in enumerate(re_names)
            re_info = get_re_info(info)[ri]
            levels = get_levels(get_re_map(re_info))
            isempty(levels) && continue
            dists_ri = dist_table[ri]
            for (li, _) in enumerate(levels)
                r = get_ranges(re_info)[li]
                dist = dists_ri[li]
                draw = rand(rng, dist)
                if get_is_scalar(re_info)
                    b[first(r)] = draw isa AbstractVector ? draw[1] : Float64(draw)
                    lq += logpdf(dist, b[first(r)])
                else
                    b[r] .= draw
                    lq += logpdf(dist, Vector{Float64}(view(b, r)))
                end
            end
        end
        log_qs[m] = lq
    end
    return (samples, log_qs)
end

# Build a b vector at the prior mean (or median fallback) for each RE level in a batch.
# Used to initialize b_current and Turing's starting state before the main SAEM/MCEM loop.
function _re_prior_mean_b(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        re_names::Vector{Symbol}
    )
    nb = get_n_b(info)
    b = zeros(Float64, nb)
    nb == 0 && return b
    dists_by_re = _re_dists_for_info(dm, info, θ, cache)
    for (ri, re) in enumerate(re_names)
        meta = get_re_info(info)[ri]
        levels = get_levels(get_re_map(meta))
        isempty(levels) && continue
        dists = getproperty(dists_by_re, re)
        for (li, _) in enumerate(levels)
            r = get_ranges(meta)[li]
            dist = dists[li]
            # Try mean, then median — both are generic Distributions.jl API
            val = try
                m = _re_mean(dist)
                all(isfinite, m isa Number ? (m,) : m) ? m : nothing
            catch
                nothing
            end
            if val === nothing
                val = try
                    m = Distributions.median(dist)
                    all(isfinite, m isa Number ? (m,) : m) ? m : nothing
                catch
                    nothing
                end
            end
            val === nothing && continue   # leave b at 0 for this level
            if get_is_scalar(meta)
                b[first(r)] = val isa Number ? Float64(val) : Float64(val[1])
            else
                v = val isa AbstractVector ? val : [val]
                for k in eachindex(r)
                    k > length(v) && break
                    b[r[k]] = Float64(v[k])
                end
            end
        end
    end
    return b
end

# Convert a flat b vector to the NamedTuple format expected by Turing as `initial_params`.
# Key names match those produced by `_extract_b_samples`: level 1 → `η_v1` (or `η_v1[k]`
# for vectors), level li>1 → `η_vals[li]` (or `η_vals[li][k]` for vectors).
function _b_to_last_params(
        b::AbstractVector,
        info::REBatchInfo,
        re_names::Vector{Symbol}
    )
    pairs = Pair{Symbol, Float64}[]
    for (ri, re) in enumerate(re_names)
        meta = get_re_info(info)[ri]
        levels = get_levels(get_re_map(meta))
        for (li, _) in enumerate(levels)
            r = get_ranges(meta)[li]
            if get_is_scalar(meta)
                key = li == 1 ? Symbol(re, :_v1) : Symbol(string(re, "_vals[", li, "]"))
                push!(pairs, key => Float64(b[first(r)]))
            else
                for k in eachindex(r)
                    key = li == 1 ?
                        Symbol(string(re, "_v1[", k, "]")) :
                        Symbol(string(re, "_vals[", li, "][", k, "]"))
                    push!(pairs, key => Float64(b[r[k]]))
                end
            end
        end
    end
    isempty(pairs) && return NamedTuple()
    ks = Tuple(first.(pairs))
    vs = Tuple(last.(pairs))
    return NamedTuple{ks}(vs)
end

# Draw n_samples from the adaptive Gaussian proposal in bijected z-space.
# If blocks have not yet accumulated enough samples, falls back to prior-like
# sampling from the initial covariance (blocks.μ_run starts at zero = prior mean
# in z-space for symmetric distributions like Normal).
function _is_gaussian_sample_batch(
        dm::DataModel,
        info::REBatchInfo,
        rng::AbstractRNG,
        n_samples::Int,
        re_names::Vector{Symbol},
        re_types::NamedTuple,
        blocks::Vector{_REAdaptBlock}
    )
    nb = get_n_b(info)
    if nb == 0
        return (zeros(Float64, 0, n_samples), zeros(Float64, n_samples))
    end
    # Memoize the per-block proposal densities across the sample loop — μ/C are
    # invariant over the n_samples draws, but the scalar Normal (with its sqrt)
    # and the MvNormal (dense covariance copy + Cholesky inside the constructor)
    # were rebuilt once per draw per level. Built lazily on first use so the
    # construction conditions (and any covariance-degeneracy behavior) match the
    # historical per-draw code exactly.
    q_scalar = Vector{Union{Nothing, Normal{Float64}}}(nothing, length(blocks))
    q_mv = Vector{Union{Nothing, MvNormal}}(nothing, length(blocks))
    samples = Matrix{Float64}(undef, nb, n_samples)
    log_qs = zeros(Float64, n_samples)
    for m in 1:n_samples
        b = view(samples, :, m)
        lq = 0.0
        for (ri, re) in enumerate(re_names)
            re_info = get_re_info(info)[ri]
            levels = get_levels(get_re_map(re_info))
            isempty(levels) && continue
            block = blocks[ri]
            re_type = getproperty(re_types, re)
            L = block.C_chol_L
            μ = block.μ_run
            pdim = size(block.C, 1)
            for li in eachindex(levels)
                r = get_ranges(re_info)[li]
                # Draw z ~ N(μ, C) in bijected space
                z = _amh_propose(rng, μ, L)
                # Back-transform to natural space
                η = _amh_bij_inverse(re_type, get_is_scalar(re_info) ? z[1] : z)
                if get_is_scalar(re_info)
                    η_val = η isa AbstractVector ? η[1] : Float64(η)
                    b[first(r)] = η_val
                    z_val = z[1]
                    qs = q_scalar[ri]
                    if qs === nothing
                        qs = Normal(μ[1], sqrt(max(block.C[1, 1], 1.0e-14)))
                        q_scalar[ri] = qs
                    end
                    lq += logpdf(qs, z_val) +
                        _bij_log_jac_forward(re_type, z_val)
                else
                    b[r] .= η
                    # Multivariate Gaussian log-density: -0.5*(z-μ)'C⁻¹(z-μ) - 0.5*logdet(2πC)
                    zv = Vector{Float64}(z)
                    qm = q_mv[ri]
                    if qm === nothing
                        Cfull = Matrix(block.C)
                        for d in 1:pdim
                            Cfull[d, d] += 1.0e-14
                        end
                        qm = MvNormal(μ, Symmetric(Cfull))
                        q_mv[ri] = qm
                    end
                    lq += logpdf(qm, zv) +
                        _bij_log_jac_forward(re_type, zv)
                end
            end
        end
        log_qs[m] = lq
    end
    return (samples, log_qs)
end

# Compute log-normalized IS weights for a batch.
# log_ws[m] = log p(y, b_m | θ_k) - log_qs[m], then log-normalized (logsumexp = 0).
# Returns (log_ws::Vector{Float64}, ess::Float64).
function _is_compute_log_weights(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        samples::AbstractMatrix,
        log_qs::AbstractVector{Float64}
    )
    n = size(samples, 2)
    if n == 0
        return (Float64[], NaN)
    end
    log_ws_unnorm = Vector{Float64}(undef, n)
    tctx = _safe_theta_ctx(dm, info, θ, cache)
    for m in 1:n
        b = view(samples, :, m)
        log_f = _laplace_logf_batch(dm, info, θ, b, const_cache, cache; tctx = tctx)
        log_ws_unnorm[m] = isfinite(log_f) ? log_f - log_qs[m] : -Inf
    end
    # logsumexp normalization
    lmax = maximum(log_ws_unnorm)
    if !isfinite(lmax)
        # Uniform weights keep the shapes valid, but every sample has zero density, so
        # the Q step below rejects this batch. Report it as a failed E-step (ESS 0)
        # rather than as a usable fallback (#226).
        @warn "MCEM IS: all samples have -Inf log-weight in a batch — the E-step failed for this batch and its Q contribution is rejected"
        fill!(log_ws_unnorm, -log(Float64(n)))
        return (log_ws_unnorm, 0.0)
    end
    log_sum = lmax + log(sum(exp(lw - lmax) for lw in log_ws_unnorm))
    log_ws = log_ws_unnorm .- log_sum
    # ESS = 1 / sum(w_m^2)  in log domain: -logsumexp(2 .* log_ws)
    lmax2 = 2.0 * maximum(log_ws)
    ess = exp(-(lmax2 + log(sum(exp(2.0 * lw - lmax2) for lw in log_ws))))
    return (log_ws, ess)
end

# Update Gaussian proposal blocks from IS or MCMC samples.
# When log_ws is provided (IS case) the weighted posterior mean and covariance are
# estimated directly; otherwise uniform weights (MCMC posterior samples) are assumed.
# Pooling across all levels within the batch is intentional — they share the proposal.
function _is_update_blocks!(
        blocks::Vector{_REAdaptBlock},
        samples::AbstractMatrix,
        info::REBatchInfo,
        re_names::Vector{Symbol},
        re_types::NamedTuple,
        adapt_start::Int,
        eps_reg::Float64;
        log_ws::Union{Nothing, AbstractVector{Float64}} = nothing
    )
    n_samp = size(samples, 2)
    n_samp == 0 && return
    # Build sample weights (normalized, sum to 1 per batch)
    ws = if log_ws === nothing
        fill(1.0 / Float64(n_samp), n_samp)   # uniform for MCMC samples
    else
        exp.(log_ws)                            # already log-normalized → sum ≈ 1
    end
    for (ri, re) in enumerate(re_names)
        re_info = get_re_info(info)[ri]
        levels = get_levels(get_re_map(re_info))
        isempty(levels) && continue
        block = blocks[ri]
        re_type = getproperty(re_types, re)
        pdim = size(block.C, 1)
        n_lev = length(levels)
        n_pts = n_lev * n_samp
        # Collect z-vectors (in bijected space) and pooled weights
        zs = Matrix{Float64}(undef, pdim, n_pts)
        ws_pooled = Vector{Float64}(undef, n_pts)
        k = 0
        for m in 1:n_samp
            b = view(samples, :, m)
            for li in eachindex(levels)
                k += 1
                r = get_ranges(re_info)[li]
                η = get_is_scalar(re_info) ? b[first(r)] : Vector{Float64}(view(b, r))
                z = _amh_bij_forward(re_type, η)
                z_v = pdim == 1 ? Float64(z isa AbstractVector ? z[1] : z) : nothing
                if pdim == 1
                    zs[1, k] = z_v
                else
                    zs[:, k] .= Vector{Float64}(z)
                end
                ws_pooled[k] = ws[m]
            end
        end
        # Normalize pooled weights (levels share weight proportionally within sample)
        w_sum = sum(ws_pooled)
        w_sum < 1.0e-300 && continue
        ws_pooled ./= w_sum
        # Weighted mean in z-space
        μ = vec(zs * ws_pooled)
        # Weighted covariance
        dz = zs .- μ                         # dim × n_pts deviations
        C = Symmetric((dz .* ws_pooled') * dz')  # dim × dim
        # Regularize and re-Cholesky
        C_reg = Symmetric(Matrix(C) + eps_reg * I(pdim))
        try
            L = cholesky(C_reg).L
            block.μ_run .= μ
            block.C .= Matrix(C_reg)
            block.C_chol_L .= Matrix(L)
            block.n_samples += n_pts
        catch
            # Cholesky failed (degenerate weights) — keep current block
        end
    end
    return
end

# Every proposal — user-supplied or built in — must produce an `n_b × n_samples` real,
# finite sample matrix and `n_samples` finite log densities. Non-finite samples reach the
# likelihood AND the Haario adaptation, where they turn the proposal covariance into NaN
# for every later iteration, so they are rejected here rather than downstream (#226, #229).
# Returns the pair with `log_qs` narrowed to `Vector{Float64}`, which is what
# `_is_compute_log_weights` dispatches on.
function _is_check_proposal_output(out, n_b::Int, n_samples::Int, what::AbstractString)
    (out isa Tuple && length(out) == 2) ||
        error("MCEM_IS: $what must return a (samples, log_qs) tuple. Got: $(typeof(out))")
    samples, log_qs = out
    (samples isa AbstractMatrix && size(samples) == (n_b, n_samples)) ||
        error("MCEM_IS: $what must return an $(n_b)×$(n_samples) sample matrix. Got: $(summary(samples))")
    eltype(samples) <: Real ||
        error("MCEM_IS: $what returned a sample matrix of $(eltype(samples)); real numbers are required.")
    all(isfinite, samples) ||
        error("MCEM_IS: $what returned non-finite random-effect samples.")
    (log_qs isa AbstractVector{<:Real} && length(log_qs) == n_samples) ||
        error("MCEM_IS: $what must return $(n_samples) real log proposal densities. Got: $(summary(log_qs))")
    all(isfinite, log_qs) ||
        error("MCEM_IS: $what returned non-finite log proposal densities.")
    return (samples, convert(Vector{Float64}, log_qs))
end

# Laplace importance-sampling proposal for one batch (Booth & Hobert 1999, JRSS-B):
# multivariate t (ν = 4) centered at the batch's posterior mode b* with scale (-H)^{-1},
# H the Hessian of log p(y, b | θ) at b*. Subject-specific, so the effective sample size
# does not collapse when each posterior is much narrower than the RE population (the pooled
# adaptive Gaussian proposal's failure mode). Only for batches whose REs all have support ℝ
# (Normal/MvNormal); returns `nothing` otherwise or when the mode/curvature is unavailable,
# and the caller falls back to the adaptive Gaussian proposal.
function _is_laplace_sample_batch(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache, cache::_LLCache,
        rng::AbstractRNG, n_samples::Int, re_names, re_types::NamedTuple; ν::Float64 = 4.0
    )
    for (ri, re) in enumerate(re_names)
        isempty(get_levels(get_re_map(get_re_info(info)[ri]))) && continue
        getproperty(re_types, re) in (:Normal, :MvNormal) || return nothing
    end
    b_star = try
        _ghq_bstar_batch(dm, info, θ, const_cache, cache)
    catch
        nothing
    end
    (b_star === nothing || length(b_star) != get_n_b(info) || !all(isfinite, b_star)) &&
        return nothing
    H = try
        _laplace_hessian_b(dm, info, θ, b_star, const_cache, cache, nothing, 1)
    catch
        return nothing
    end
    all(isfinite, H) || return nothing
    C = cholesky(Symmetric(-Matrix{Float64}(H)); check = false)
    issuccess(C) || return nothing
    Σ = Symmetric(inv(C))
    q = try
        Distributions.MvTDist(ν, Vector{Float64}(b_star), Distributions.PDMats.PDMat(Matrix(Σ)))
    catch
        return nothing
    end
    samples = rand(rng, q, n_samples)
    log_qs = [Distributions.logpdf(q, view(samples, :, m)) for m in 1:n_samples]
    return (samples, log_qs)
end

# MC sample size of IS iteration `iter` under `MCEM_IS(ramp = true)`.
function _mcem_is_ramp(iter::Int, n_full::Int, maxiters::Int)
    n_min = min(n_full, max(20, n_full ÷ 10))
    k_full = max(1, maxiters ÷ 2)
    (iter >= k_full || k_full == 1) && return n_full
    return n_min + round(Int, (n_full - n_min) * (iter - 1) / (k_full - 1))
end

# Unified IS E-step dispatcher for a single batch.
# Returns (samples, log_ws, ess) — log_ws are log-normalized weights.
function _is_sample_batch(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        re_names::Vector{Symbol},
        re_types::NamedTuple,
        e_step::MCEM_IS,
        blocks::Vector{_REAdaptBlock};
        n_samples::Int = e_step.n_samples
    )
    proposal = e_step.proposal
    # Choose sampling strategy
    lap = proposal === :laplace ?
        _is_laplace_sample_batch(
            dm, info, θ, const_cache, cache, rng, n_samples, re_names, re_types
        ) : nothing
    out, what = if lap !== nothing
        (lap, "the Laplace-t proposal")
    elseif proposal === :prior
        (
            _is_prior_sample_batch(
                dm, info, θ, const_cache, cache, rng, n_samples, re_names
            ), "the prior proposal",
        )
    elseif proposal === :gaussian || proposal === :laplace   # :laplace fallback
        # Fall back to prior-based initial covariance until the blocks that actually
        # carry levels have adapted — gating on blocks[1] alone keeps every effect on
        # prior sampling whenever the first declared effect has no active level (#229).
        adapting = [b for b in blocks if b.n_levels > 0 && b.dim > 0]
        if isempty(adapting) || any(b -> b.n_samples < 2, adapting)
            (
                _is_prior_sample_batch(
                    dm, info, θ, const_cache, cache, rng, n_samples, re_names
                ), "the prior proposal",
            )
        else
            (
                _is_gaussian_sample_batch(
                    dm, info, rng, n_samples, re_names, re_types, blocks
                ), "the Gaussian proposal",
            )
        end
    elseif proposal isa Function
        re_dists = _re_dists_for_info(dm, info, θ, cache)
        (proposal(θ, info, re_dists, rng, n_samples), "the proposal")
    else
        error("MCEM_IS: unknown proposal type $(repr(proposal)). Use :laplace, :gaussian, :prior, or a Function.")
    end
    samples, log_qs = _is_check_proposal_output(out, get_n_b(info), n_samples, what)
    log_ws, ess = _is_compute_log_weights(dm, info, θ, const_cache, cache, samples, log_qs)
    return (samples, log_ws, ess)
end

# Helper: is the current iteration still in the MCMC warm-up phase?
_use_mcmc_this_iter(::Int, ::MCEM_MCMC) = true
_use_mcmc_this_iter(iter::Int, es::MCEM_IS) = iter <= es.warm_start_mcmc_iters

_mcem_thin_of(es::MCEM_MCMC) = es.thin
_mcem_thin_of(es) = 1

# Helper: get the MCMC e_step options for warm-up (or the method itself for MCEM_MCMC)
_mcmc_e_step(es::MCEM_MCMC) = es
_mcmc_e_step(es::MCEM_IS) = es.mcmc_warmup

# Sample loop of one batch. A function barrier: `batch_infos` has an abstract element
# type, so only here is `info` concrete and the per-sample calls static (#529). Returns
# the sample average (or the IS-weighted sum) and `false` at the first non-finite value.
function _mcem_Q_batch_acc(
        logf_fn::F, dm::DataModel, info::I, θ::ComponentArray,
        const_cache::REConstantsCache, cache::C, samples::AbstractMatrix, ws, ::Type{T}, tab = nothing
    ) where {F, I, C, T}
    acc = zero(T)
    # θ is fixed for this whole Q evaluation — hoist the θ-only work
    # (symmetrize + RE-distribution table) out of the sample loop.
    tctx = _safe_theta_ctx(dm, info, θ, cache; tab)
    for s in 1:size(samples, 2)
        # zero IS weight (e.g. a draw outside the RE support) drops out of Q
        ws !== nothing && iszero(ws[s]) && continue
        b = view(samples, :, s)
        logf = logf_fn(dm, info, θ, b, const_cache, cache; tctx = tctx)
        isfinite(logf) || return (acc, false)
        w = ws === nothing ? one(T) : T(ws[s])
        acc += w * logf
    end
    # For MCMC (uniform weights) divide by count; for IS weights already sum to 1
    ws === nothing && (acc /= size(samples, 2))
    return (acc, true)
end

# Sample-averaged per-batch log-density. `logf_fn` selects the density:
# `_laplace_logf_batch` (full log-joint) for the Q step, `_re_logpdf_batch`
# (RE prior only, no ODE work) for the Q2 step. Julia specializes on the
# function argument, so both wrappers compile to the historical bodies.
function _mcem_Q_core(
        logf_fn::F, dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        samples_by_batch::AbstractVector{<:AbstractMatrix},
        weights_by_batch::Union{Nothing, AbstractVector{<:AbstractVector}} = nothing;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        q_cache::Union{Nothing, _MCEMQCache} = nothing, stab = nothing
    ) where {F}
    Tθ = eltype(θ)
    total = zero(Tθ)
    # Constant-RE batches (n_b == 0): logf is independent of samples — evaluate once.
    ll_cache_c = ll_cache isa Vector ? ll_cache[1] : ll_cache
    for (bi, info) in enumerate(batch_infos)
        (get_n_b(info) > 0 || iszero(_batch_weight(dm, get_inds(info)))) && continue
        logf = logf_fn(dm, info, θ, Tθ[], const_cache, ll_cache_c)
        !isfinite(logf) && return Tθ(Inf)
        total += _batch_weight(dm, get_inds(info)) * logf
    end
    # An E-step that retained no draws for a batch would divide 0 by 0 below; treat it
    # as an invalid Q instead (#226).
    for (bi, info) in enumerate(batch_infos)
        get_n_b(info) > 0 && size(samples_by_batch[bi], 2) == 0 && return Tθ(Inf)
    end
    # RE-free model-function values of all sampled batches, stacked (#406; `stab`: of a split pass)
    tab = stab !== nothing ? stab : _batches_refree_table(
            dm, batch_infos, θ, ll_cache_c, findall(info -> get_n_b(info) > 0, batch_infos)
        )
    if serialization isa SciMLBase.EnsembleThreads
        nthreads = Threads.maxthreadid()
        caches = _mcem_thread_caches(dm, ll_cache, nthreads)
        use_cache = q_cache !== nothing && eltype(q_cache.partial_obj) === Tθ
        partial_obj = use_cache ? q_cache.partial_obj : Vector{Tθ}()
        if length(partial_obj) != length(batch_infos)
            resize!(partial_obj, length(batch_infos))
        end
        fill!(partial_obj, zero(Tθ))
        bad = Threads.Atomic{Bool}(false)
        # Each task owns cache slot `c`: `caches[Threads.threadid()]` is unsafe under
        # task migration (two tasks may share a slot and race on its buffers).
        _greedy_foreach(length(batch_infos), length(caches)) do bi, c
            bad[] && return
            get_n_b(batch_infos[bi]) == 0 && return
            # zero weight (e.g. outside a scaled MiniBatch subset): skip its stale draws
            iszero(_batch_weight(dm, get_inds(batch_infos[bi]))) && return
            info = batch_infos[bi]
            ws = weights_by_batch === nothing ? nothing : weights_by_batch[bi]
            acc::Tθ, ok::Bool = _mcem_Q_batch_acc(
                logf_fn, dm, info, θ, const_cache, caches[c], samples_by_batch[bi], ws, Tθ, tab
            )
            ok || (bad[] = true; return)
            partial_obj[bi] = _batch_weight(dm, get_inds(info)) * acc
        end
        bad[] && return Tθ(Inf)
        @inbounds for bi in eachindex(batch_infos)
            total += partial_obj[bi]
        end
    else
        ll_cache_local = ll_cache isa Vector ? ll_cache[1] : ll_cache
        for (bi, info) in enumerate(batch_infos)
            (get_n_b(info) == 0 || iszero(_batch_weight(dm, get_inds(info)))) && continue
            ws = weights_by_batch === nothing ? nothing : weights_by_batch[bi]
            acc::Tθ, ok::Bool = _mcem_Q_batch_acc(
                logf_fn, dm, info, θ, const_cache, ll_cache_local, samples_by_batch[bi], ws, Tθ, tab
            )
            ok || return Tθ(Inf)
            total += _batch_weight(dm, get_inds(info)) * acc
        end
    end
    return total
end

# Observation-only log-density of one batch: `_laplace_logf_batch` without the RE-prior
# terms. When no parameter of the numeric Q1 M-step enters an RE distribution (the RE-prior
# parameters are frozen for the iteration by the closed-form or Q2 sub-step), those terms are
# constant in the optimized parameters, so the maximizer is unchanged while each objective
# evaluation skips one RE logpdf per draw and level (an MvNormal solve per draw).
function _mcem_obs_logf_batch(
        dm::DataModel, batch_info::REBatchInfo, θ::ComponentArray,
        b, const_cache::REConstantsCache, cache::_LLCache; tctx = nothing
    )
    T = promote_type(eltype(θ), eltype(b))
    try
        θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) :
            tctx.θ_re
        ll = zero(T)
        for (k, i) in enumerate(get_inds(batch_info))
            η_ind = _build_eta_ind(dm, i, batch_info, b, const_cache, θ_re)
            lli = _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tctx_refree(tctx, k, i))
            isfinite(lli) || return convert(T, -Inf)::T
            ll += lli
        end
        return convert(T, ll)::T
    catch err
        _is_numeric_error(err) && return convert(T, -Inf)::T
        rethrow(err)
    end
end

function _mcem_Q_array(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        samples_by_batch::AbstractVector{<:AbstractMatrix},
        weights_by_batch::Union{Nothing, AbstractVector{<:AbstractVector}} = nothing;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        q_cache::Union{Nothing, _MCEMQCache} = nothing, stab = nothing
    )
    return _mcem_Q_core(
        _laplace_logf_batch, dm, batch_infos, θ, const_cache,
        ll_cache, samples_by_batch, weights_by_batch;
        serialization = serialization, q_cache = q_cache, stab = stab
    )
end

function _mcem_Q(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        samples_by_batch::AbstractVector{<:AbstractMatrix},
        weights_by_batch::Union{Nothing, AbstractVector{<:AbstractVector}} = nothing;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        q_cache::Union{Nothing, _MCEMQCache} = nothing, stab = nothing
    )
    return _mcem_Q_array(
        dm, batch_infos, θ, const_cache, ll_cache, samples_by_batch,
        weights_by_batch; serialization = serialization, q_cache = q_cache, stab = stab
    )
end

# Q2 counterpart to _mcem_Q: evaluates only log p(η|θ_re) — no ODE calls.
# Used for the Q2 M-step (parameters that appear only in RE distribution expressions).
function _mcem_Q2(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        samples_by_batch::AbstractVector{<:AbstractMatrix},
        weights_by_batch::Union{Nothing, AbstractVector{<:AbstractVector}} = nothing;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(), stab = nothing
    )
    return _mcem_Q_core(
        _re_logpdf_batch, dm, batch_infos, θ, const_cache,
        ll_cache, samples_by_batch, weights_by_batch;
        serialization = serialization, stab = stab
    )
end

function _fit_model(
        dm::DataModel, method::_MCEMLike, args...;
        constants::NamedTuple = NamedTuple(),
        constants_re::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        re_0 = nothing,
        store_eb_modes::Bool = true,
        store_data_model::Bool = true,
        _float32_twin = nothing
    )
    fit_kwargs = (
        constants = constants,
        constants_re = constants_re,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_eb_modes = store_eb_modes,
        store_data_model = store_data_model,
        extra_objective = extra_objective,
    )
    # the E-step draws (and IS weights) target the unweighted conditional posterior;
    # likelihood weights act on the M-step and the centering shift
    dm_s = _sampling_dm(dm)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) &&
        error("MCEM requires random effects. Use MLE/MAP for fixed-effects models.")
    fe = get_fixed(get_model(dm))
    priors = get_priors(fe)
    if method isa MCEM && any(!(getfield(priors, k) isa Priorless) for k in keys(priors))
        @info "MCEM ignores fixed-effect priors. Use MAP/MCMC for prior-aware inference."
    end
    # MCEMMAP: the log-prior joins every M-step objective value (`fit_extra`); structural choices
    # (closed-form routing, Q2 split, centering) keep following the user's `extra_objective`
    prior_term = method isa MCEMMAP ? _em_map_term("MCEMMAP", fe, constants) : nothing
    fit_extra = prior_term === nothing ? extra_objective : _combine_add_terms(prior_term, extra_objective)
    prior_names = prior_term === nothing ? Symbol[] : _em_prior_names(fe, constants)

    fixed_names = get_names(fe)
    isempty(fixed_names) && error("MCEM requires at least one fixed effect.")
    fixed_set = Set(fixed_names)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name).")
    end
    all(name in keys(constants) for name in fixed_names) &&
        error("MCEM requires at least one free fixed effect. Remove constants or specify a fixed effect or random effect.")

    free_names = [n for n in fixed_names if !(n in keys(constants))]
    θ0_u = get_θ0_untransformed(fe)
    if theta_0_untransformed !== nothing
        for n in fixed_names
            hasproperty(theta_0_untransformed, n) ||
                error("theta_0_untransformed is missing parameter $(n).")
        end
        # a covariance computed as D * R * D can differ from its transpose in the last digit
        θ0_u = _symmetrize_psd_params(theta_0_untransformed, fe)
    end
    refinements = method.refinements
    mix = _saem_mixture_init(
        dm, θ0_u, _saem_mixture_names(dm, free_names, prior_names, penalty, extra_objective, method, refinements)
    )
    :mixture_start in refinements && (
        θ0_u = _saem_mixture_start(
            dm, θ0_u, mix, re_0, constants_re, rng;
            constants, penalty, ode_args, ode_kwargs, serialization, schedule = method.update_schedule
        )
    )
    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ0_t = transform(θ0_u)
    θ_const_u = deepcopy(θ0_u)
    _apply_constants!(θ_const_u, constants)
    θ_const_t = transform(θ_const_u)

    constants_re = _normalize_constants_re(dm, constants_re)
    const_cache = _build_constants_cache(dm, constants_re)
    pairing, batch_infos, _ = _build_re_batch_infos(dm, constants_re)
    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true, _twin = _float32_twin
    )
    # Start repair (shared with SAEM): no finite log-joint for any initial RE draw at θ0.
    if re_0 === nothing
        θ0_r = _em_repair_start(
            dm_s, batch_infos, θ0_u, const_cache,
            ll_cache isa Vector ? ll_cache[1] : ll_cache, rng, re_names, "MCEM"
        )
        if θ0_r !== θ0_u
            θ0_u = θ0_r
            θ0_t = transform(θ0_u)
            θ_const_u = deepcopy(θ0_u)
            _apply_constants!(θ_const_u, constants)
            θ_const_t = transform(θ_const_u)
        end
    end

    θt_free = ComponentArray(
        NamedTuple{Tuple(free_names)}(
            Tuple(
                getproperty(θ0_t, n)
                    for n in free_names
            )
        )
    )
    axs_free = getaxes(θt_free)
    axs_full = getaxes(θ_const_t)
    T0 = eltype(θt_free)

    # Detect Q2-only free parameters (appear only in RE distributions, never in obs-side blocks).
    # With extra_objective the objective is non-separable in (β,σ) vs D, so route the whole Q2
    # set into the joint Q1 M-step (exact joint maximizer of Q + extra).
    q2_base_free_names = if extra_objective === nothing
        let p = _partition_q1_q2_names(get_model(dm), free_names)
            p.q2
        end
    else
        Symbol[]
    end

    _cf_cfg = _saem_resolve_closed_form_config(
        dm, _mcem_saem_opts(method), extra_objective; label = method isa MCEMMAP ? "MCEMMAP" : "MCEM", penalty = penalty,
        prior_names = prior_names,
        constants = constants
    )
    cf_mode = _cf_cfg.builtin_stats_mode
    if cf_mode == :closed_form && method.e_step isa MCEM_IS
        @info "MCEM: importance-sampling E-step — disabling the closed-form M-step. Its sufficient statistics weight every draw equally, so all free parameters are optimized numerically."
        cf_mode = :none
    end
    if !(cf_mode in (:closed_form, :none))
        @info "MCEM: unknown builtin_stats option; using the numeric M-step." option = method.builtin_stats allowed = (
            :auto, :closed_form, :gaussian_re, :none,
        )
        cf_mode = :none
    end
    cf_on = cf_mode == :closed_form
    cf_cov = cf_on ? _cf_cfg.re_cov_params : NamedTuple()
    cf_mean = cf_on ? _cf_cfg.re_mean_params : NamedTuple()
    cf_resid = cf_on ? _cf_cfg.resid_var_param : NamedTuple()
    cf_hmm = cf_on ? _cf_cfg.hmm_emission_params : NamedTuple()
    _saem_log_closed_form_plan(
        method.builtin_stats, cf_mode, _cf_cfg.builtin_cf_elig,
        cf_cov, cf_mean, cf_resid, cf_hmm, false, free_names,
        q2_base_free_names, _cf_cfg.shared_excluded; label = "MCEM"
    )
    cf_target_syms = Symbol[]
    for v in values(cf_cov)
        _saem_collect_target_symbols!(cf_target_syms, v)
    end
    for v in values(cf_mean)
        _saem_collect_target_symbols!(cf_target_syms, v)
    end
    _saem_collect_target_symbols!(cf_target_syms, cf_resid)
    for col in keys(cf_hmm)
        info_hmm = getfield(cf_hmm, col)
        hasproperty(info_hmm, :target) &&
            _saem_collect_target_symbols!(cf_target_syms, getproperty(info_hmm, :target))
    end
    cf_target_set = Set(cf_target_syms)
    closed_form_targets = Tuple(n for n in free_names if n in cf_target_set)
    numeric_targets = Tuple(n for n in free_names if !(n in cf_target_set))
    var_lb_targets = cf_on ?
        _saem_build_var_lb_target_set(cf_cov, _cf_cfg.re_family_map, cf_resid, θ0_u) : ()
    # Mirrors SAEM's `auto_var_lb`: a Monte Carlo variance can come out at zero with few subjects or
    # few draws, and the `:log` transform would then produce `log(0) = -Inf`.
    var_lb = :small_units in refinements ? _em_var_lb(θ0_u, var_lb_targets) : _EM_VAR_LB
    closed_form_used = false
    numeric_mstep_used = false

    diag = _MCEMDiagnostics{T0}(
        Vector{AbstractVector{T0}}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Int[],
        Float64[]
    )

    q_cache = _init_mcem_q_cache(T0, serialization)
    # the differentiated M-step objectives run serially for non-ForwardDiff backends (#583)
    mstep_serialization = _ad_serialization(method.adtype, serialization)

    last_params = Vector{
        Union{
            Nothing, NamedTuple, AbstractVector, _AdaptiveMHState, _SaemixMHState,
        },
    }(
        undef, length(batch_infos)
    )
    fill!(last_params, nothing)
    batch_rngs = _mcem_thread_rngs(rng, length(batch_infos))

    # Pre-loop initialization: seed last_params from the prior mean, a valid, finite-likelihood
    # point (analogous to saemix's initialization filter, but checking the full joint density
    # via _laplace_logf_batch). Turing samplers start their first chain there; the native
    # samplers take only a flat start and draw it from the prior instead (#580).
    # A user `re_0` is stored as the flat b itself: every MCMC sampler starts its chain there.
    b0s = re_0 === nothing ? nothing : _em_re_0_bstars(dm, batch_infos, re_0)
    let cache_init = ll_cache isa Vector ? ll_cache[1] : ll_cache
        for bi in 1:length(batch_infos)
            info = batch_infos[bi]
            get_n_b(info) == 0 && continue
            if b0s !== nothing
                last_params[bi] = b0s[bi]
                continue
            end
            b_init = _em_seed_batch_b(
                dm_s, info, θ0_u, const_cache, cache_init, rng, re_names, bi, "MCEM"
            )
            last_params[bi] = _b_to_last_params(b_init, info, re_names)
        end
    end

    # IS proposal blocks — one Vector{_REAdaptBlock} per batch (only for MCEM_IS)
    re_types = get_re_types(get_random(get_model(dm)))
    ll_cache_single = ll_cache isa Vector ? ll_cache[1] : ll_cache
    # automatic centering of additive fixed effects (shared detector, see saem.jl)
    user_lb = _em_named_bounds(method.lb, θ0_t, free_names, "MCEM")
    user_ub = _em_named_bounds(method.ub, θ0_t, free_names, "MCEM")
    center_pairs = _saem_detect_centering_pairs(
        dm, free_names; lognormal = true, penalty = penalty,
        extra_objective = extra_objective, lb = user_lb, ub = user_ub,
        constants_re = constants_re, skip_res = _cs_mixed_weight_res(dm),
        sums = _em_nested_sums(method), limited = true
    )
    level_pairs = _saem_level_pairs(
        dm, free_names, center_pairs; penalty = penalty, extra_objective = extra_objective,
        lb = user_lb, ub = user_ub, constants_re = constants_re, skip_res = _cs_mixed_weight_res(dm),
        map_fit = _is_em_map(method), on = _level_shift(_mcem_sampler(method.e_step))
    )
    slope_terms = _saem_slope_terms(
        dm, free_names, center_pairs; extra_objective = extra_objective,
        constants_re = constants_re, skip_res = _cs_mixed_weight_res(dm), label = "MCEM"
    )
    # the IS E-step disables the closed form (cf_on = false): no parameter ignores lb/ub then
    cf_targets = cf_on ? _em_closed_form_targets(_cf_cfg) : Symbol[]
    _em_warn_closed_form_bounds(cf_targets, user_lb, user_ub, "MCEM")
    fit_bounds = _em_fit_bounds(fe, free_names, cf_targets, user_lb, user_ub, "MCEM")
    if !isempty(center_pairs)
        @info "MCEM: centering fixed effects on their additive random effects: " *
            join(["$(p.mode === :mul ? "log " : "")$(p.fe) ↔ $(p.mode === :lnmul ? "log " : "")$(p.k == 0 ? p.re : "$(p.re)[$(p.k)]")" for p in center_pairs], ", ")
    end
    proposal_blocks = if method.e_step isa MCEM_IS
        [
            _is_init_proposal_blocks(
                    dm_s, batch_infos[bi], θ0_u, ll_cache_single, re_names,
                    re_types
                ) for bi in eachindex(batch_infos)
        ]
    else
        nothing
    end

    # fixed effects entering any RE distribution (see `q1_obs_only` in the M-step)
    re_dist_syms = Set{Symbol}()
    for (_, syms) in Base.pairs(get_re_syms(get_random(get_model(dm))))
        union!(re_dist_syms, syms)
    end
    θ_prev = copy(θt_free)
    Q_prev = T0(Inf)
    θu_last = θ0_u   # tracks the full untransformed params at the end of each iteration
    param_streak = 0
    q_streak = 0
    converged = false
    # Trajectory windows for the half-mean drift stopping test (see SAEM docs).
    conv_window = method.em.convergence_window
    θ_window = Vector{T0}[]
    Q_window = T0[]
    progress_bar = ProgressMeter.Progress(
        method.em.maxiters; desc = "MCEM",
        enabled = method.progress
    )

    # Persistent across iterations so a `MiniBatch` schedule can refresh a subset of batches
    # while the Q-function still sees every batch (skipped ones keep their last draws).
    batches_buf = Int[]
    prev_use_mcmc = nothing
    samples_by_batch = Vector{Matrix{T0}}(undef, length(batch_infos))
    weights_store = Vector{Vector{Float64}}(undef, length(batch_infos))
    ess_by_batch = fill(NaN, length(batch_infos))

    mstep_curv = _em_mstep_curvature(refinements)   # carried M-step curvature (see the Q1 M-step)
    θu_draws = nothing   # θ the final E-step draws target (Louis)
    louis_samples = samples_by_batch     # with louis = :online the draws before the centering steps, which match θu_draws
    for iter in 1:(method.em.maxiters)
        mstep_skipped = false
        θt_curr = θ_prev isa ComponentArray ? θ_prev : ComponentArray(θ_prev, axs_free)
        θt_full_curr = ComponentArray(T0.(θ_const_t), axs_full)

        for name in free_names
            setproperty!(θt_full_curr, name, getproperty(θt_curr, name))
        end
        θu_curr = inv_transform(θt_full_curr)
        θu_draws = θu_curr

        use_mcmc = _use_mcmc_this_iter(iter, method.e_step)
        ramp_full = true          # set by the IS branch when the sample size is ramped
        weights_by_batch = use_mcmc ? nothing : weights_store
        # Stale draws are only reusable once every batch has some and they came from the
        # same E-step mode, so force a full refresh on iteration 1 and on the one
        # MCEM_IS warm-up -> IS switch.
        sched = (prev_use_mcmc === use_mcmc) ? method.update_schedule :
            _full_schedule(method.update_schedule)
        prev_use_mcmc = use_mcmc
        updated = _schedule_batches!(
            batches_buf, sched, length(batch_infos), iter, rng
        )

        if use_mcmc
            # --- MCMC E-step (MCEM_MCMC or warm-up phase of MCEM_IS) ---
            mcmc_es = _mcmc_e_step(method.e_step)
            S = _mcem_schedule(mcmc_es.sample_schedule, iter)
            if mcmc_es.sample_schedule === nothing
                S = get(mcmc_es.turing_kwargs, :n_samples, 100)
            end
            # A schedule that asks for no draws is a misspecification, not a request to
            # silently fall back to the default count (#226).
            S >= 1 ||
                error("MCEM: sample_schedule returned $S at iteration $iter; it must be ≥ 1.")
            tkwargs = merge(mcmc_es.turing_kwargs, (n_samples = S,))

            if serialization isa SciMLBase.EnsembleThreads
                nthreads = Threads.maxthreadid()
                caches = _mcem_thread_caches(dm, ll_cache, nthreads)
                # Each task owns cache slot `c`: `caches[Threads.threadid()]` is unsafe
                # under task migration (two tasks may share a slot and race on its buffers).
                _greedy_foreach(length(updated), length(caches)) do k, c
                    bi = updated[k]
                    info = batch_infos[bi]
                    samples, lastp, _ = _mcem_sample_batch(
                        dm_s, info, θu_curr, const_cache, caches[c],
                        mcmc_es.sampler, tkwargs, batch_rngs[bi],
                        re_names, mcmc_es.warm_start, last_params[bi];
                        outer_iter = iter
                    )
                    samples_by_batch[bi] = _mcem_thin(samples, _mcem_thin_of(mcmc_es))
                    last_params[bi] = lastp
                end
            else
                for bi in updated
                    info = batch_infos[bi]
                    samples, lastp, _ = _mcem_sample_batch(
                        dm_s, info, θu_curr, const_cache, ll_cache,
                        mcmc_es.sampler, tkwargs, batch_rngs[bi],
                        re_names, mcmc_es.warm_start, last_params[bi];
                        outer_iter = iter
                    )
                    samples_by_batch[bi] = _mcem_thin(samples, _mcem_thin_of(mcmc_es))
                    last_params[bi] = lastp
                end
            end

            # If this is the last MCMC warm-up iteration, seed IS proposal blocks
            if method.e_step isa MCEM_IS &&
                    iter == method.e_step.warm_start_mcmc_iters &&
                    method.e_step.adapt
                for bi in eachindex(batch_infos)
                    _is_update_blocks!(
                        proposal_blocks[bi], samples_by_batch[bi],
                        batch_infos[bi], re_names, re_types, 2, 1.0e-6
                    )
                end
            end
            push!(diag.ess_hist, NaN)
            S_diag = S
        else
            # --- IS E-step ---
            is_es = method.e_step
            n_iter = is_es.ramp ? _mcem_is_ramp(iter, is_es.n_samples, method.em.maxiters) :
                is_es.n_samples
            ramp_full = n_iter == is_es.n_samples
            if serialization isa SciMLBase.EnsembleThreads
                nthreads = Threads.maxthreadid()
                caches = _mcem_thread_caches(dm, ll_cache, nthreads)
                # Each task owns cache slot `c`: `caches[Threads.threadid()]` is unsafe
                # under task migration (two tasks may share a slot and race on its buffers).
                _greedy_foreach(length(updated), length(caches)) do k, c
                    bi = updated[k]
                    info = batch_infos[bi]
                    samps, log_ws, ess = _is_sample_batch(
                        dm_s, info, θu_curr, const_cache, caches[c],
                        batch_rngs[bi], re_names, re_types, is_es, proposal_blocks[bi];
                        n_samples = n_iter
                    )
                    samples_by_batch[bi] = samps
                    weights_by_batch[bi] = exp.(log_ws)
                    ess_by_batch[bi] = ess
                    if is_es.adapt
                        _is_update_blocks!(
                            proposal_blocks[bi], samps, info,
                            re_names, re_types, 2, 1.0e-6; log_ws = log_ws
                        )
                    end
                end
            else
                for bi in updated
                    info = batch_infos[bi]
                    samps, log_ws, ess = _is_sample_batch(
                        dm_s, info, θu_curr, const_cache, ll_cache_single,
                        batch_rngs[bi], re_names, re_types, is_es, proposal_blocks[bi];
                        n_samples = n_iter
                    )
                    samples_by_batch[bi] = samps
                    weights_by_batch[bi] = exp.(log_ws)
                    ess_by_batch[bi] = ess
                    if is_es.adapt
                        _is_update_blocks!(
                            proposal_blocks[bi], samps, info,
                            re_names, re_types, 2, 1.0e-6; log_ws = log_ws
                        )
                    end
                end
            end
            mean_ess = mean(filter(isfinite, ess_by_batch))
            if mean_ess < 0.1 * n_iter
                @warn "MCEM IS: low effective sample size" iter = iter ess = mean_ess n_samples = n_iter
            end
            push!(diag.ess_hist, mean_ess)
            S_diag = n_iter
        end

        # ── M-step ───────────────────────────────────────────────────────────
        θu_new = nothing
        Q_new = T0(Inf)

        # Q2 sub-step: optimize parameters that appear only in RE distribution
        # expressions (no ODE needed).  Results are folded into mstep_constants so the
        # Q1 optimizer below sees them as fixed.
        mstep_constants = constants
        if cf_on
            cache_cf = ll_cache isa Vector ? ll_cache[1] : ll_cache
            # Plain Monte Carlo average over THIS iteration's draws. MCEM keeps no
            # stochastic-approximation state, and routing through `_saem_blend` with
            # γ = 1 would not be bitwise the draws' own mean.
            # A batch with every RE level pinned has no draws but still contributes its
            # outcome statistics, once per draw like the free batches.
            n_free_draws = max(maximum(size(s, 2) for s in samples_by_batch; init = 0), 1)
            b_chains = map(samples_by_batch) do s
                s0 = size(s, 1) == 0 ? zeros(eltype(s), 0, n_free_draws) : s
                [view(s0, :, c) for c in axes(s0, 2)]
            end
            n_draws = [length(ch) for ch in b_chains]
            # A partial E-step can leave different draw counts; Q averages within each batch.
            n_max = maximum(n_draws)
            draw_weights = all(==(n_max), n_draws) ? nothing : [fill(n_max / n, n) for n in n_draws]
            θ_cf = ComponentArray(θu_curr, getaxes(θu_curr))
            stats_cf = _saem_builtin_collect_current_stats(
                dm, batch_infos, b_chains, n_draws, θ_cf, const_cache,
                cf_resid, cf_hmm, cf_cov, cf_mean, _cf_cfg.re_family_map,
                cache_cf, rng; re_mean_offsets = _cf_cfg.re_mean_offsets, draw_weights = draw_weights,
                threads = (ll_cache, serialization)
            )
            updates = _saem_builtin_updates_from_smoothed_stats(
                dm, θ_cf, stats_cf, cf_resid, cf_hmm, cf_cov, cf_mean; constants = constants
            )
            # User-supplied constants always win over the closed-form updates.
            for k in keys(constants)
                haskey(updates, k) &&
                    (updates = Base.structdiff(updates, NamedTuple{(k,)}((nothing,))))
            end
            if !isempty(updates)
                closed_form_used = true
                updates = _saem_clamp_constants_to_bounds(updates, fe)
                if !isempty(var_lb_targets)
                    updates = _saem_apply_var_lb_to_constants(
                        updates, var_lb_targets, var_lb
                    )
                end
                mstep_constants = merge(mstep_constants, updates)
            end
        end
        let q2_free_now = [n for n in q2_base_free_names if n ∉ keys(mstep_constants)]
            if !isempty(q2_free_now)
                numeric_mstep_used = true
                θt_q2 = ComponentArray(
                    NamedTuple{Tuple(q2_free_now)}(
                        Tuple(getproperty(θt_full_curr, n) for n in q2_free_now)
                    )
                )
                axs_q2 = getaxes(θt_q2)
                # Anchored at the CURRENT iterate, not the initial theta: the anchor's job is to
                # put the start at z = 0, and the free set is not invariant across EM iterations.
                _, _, _q2_from_z, _z_from_q2 = _precondition_maps(
                    get_model(dm), q2_free_now, θt_q2, axs_q2, _precondition_on(method)
                )
                # Single-assignment alias: `θt_full_curr` is reassigned per iteration, so
                # capturing it directly boxes it (untyped for Enzyme).
                θt_full_q2_base = θt_full_curr
                function θu_q2_of(z)
                    ψt_ca = _q2_from_z(z)
                    θt_full_q2 = ComponentArray(eltype(ψt_ca).(collect(θt_full_q2_base)), axs_full)
                    for name in q2_free_now
                        setproperty!(θt_full_q2, name, getproperty(ψt_ca, name))
                    end
                    return inv_transform(θt_full_q2)
                end
                function obj_q2(z, p)
                    any(isnan, z) && return eltype(z)(Inf)
                    θu_q2 = θu_q2_of(z)
                    T = eltype(θu_q2)
                    tab = _split_tab(p)
                    Q2val = _mcem_Q2(
                        dm, batch_infos, _xreduce(θu_q2, tab), const_cache, ll_cache,
                        samples_by_batch, weights_by_batch;
                        serialization = mstep_serialization, stab = tab
                    )
                    isfinite(Q2val) || return T(Inf)
                    obj_q2v = -Q2val + _penalty_value(θu_q2, penalty)
                    return prior_term === nothing ? obj_q2v : obj_q2v + prior_term(θu_q2)
                end
                lb_q2, ub_q2, use_bounds_q2, θ0_q2 = _resolve_optim_bounds(
                    fe, q2_free_now, collect(θt_q2), method.optimizer, user_lb,
                    user_ub, NamedTuple(); allow_bbo = false, method_label = "MCEM",
                    prior_support = prior_term !== nothing
                )
                optf_q2 = _mstep_plain_optf(
                    obj_q2, method.adtype; hess_prototype = _hess_prototype(method.optimizer),
                    split = _mstep_split(
                        θu_q2_of, dm, batch_infos, const_cache, ll_cache, method.adtype, length(θt_q2)
                    )
                )
                z0_q2 = _z_from_q2(θ0_q2)
                prob_q2 = use_bounds_q2 ?
                    OptimizationProblem(
                        optf_q2, z0_q2;
                        lb = _z_from_q2(lb_q2), ub = _z_from_q2(ub_q2)
                    ) :
                    OptimizationProblem(optf_q2, z0_q2)
                sol_q2 = Optimization.solve(
                    prob_q2, method.optimizer; method.optim_kwargs...
                )
                if all(isfinite, sol_q2.u)
                    # Mapped back before it is frozen into `mstep_constants` as a natural-scale
                    # value; a missed back-map here yields plausible wrong numbers, not an error.
                    θt_q2_opt = _q2_from_z(sol_q2.u)
                    θt_full_q2_opt = ComponentArray(collect(θt_full_curr), axs_full)
                    for name in q2_free_now
                        setproperty!(θt_full_q2_opt, name, getproperty(θt_q2_opt, name))
                    end
                    θu_q2_opt = inv_transform(θt_full_q2_opt)
                    q2_updates = NamedTuple{Tuple(q2_free_now)}(
                        Tuple(getproperty(θu_q2_opt, n) for n in q2_free_now)
                    )
                    mstep_constants = merge(mstep_constants, q2_updates)
                end
            end
        end

        # Determine Q1 free names and per-iteration full-θ state
        # (Q2-optimal params are now baked into mstep_constants).
        free_names_q1 = [n for n in free_names if n ∉ keys(mstep_constants)]
        q1_obs_only = !any(in(re_dist_syms), free_names_q1)
        θ_const_u_q1 = copy(θ_const_u)
        _apply_constants!(θ_const_u_q1, mstep_constants)
        θ_const_t_q1 = transform(θ_const_u_q1)
        axs_full_q1 = getaxes(θ_const_t_q1)

        if isempty(free_names_q1)
            # Every free parameter was fixed by the closed-form M-step, so there is no
            # numeric problem left: evaluate Q at the closed-form iterate directly.
            θt_full_new = ComponentArray(T0.(θ_const_t_q1), axs_full_q1)
            θu_new = inv_transform(θt_full_new)
            Q_new = _mcem_Q(
                dm, batch_infos, θu_new, const_cache, ll_cache, samples_by_batch,
                weights_by_batch; serialization = serialization, q_cache = q_cache
            )
            Q_new = Q_new == Inf ? T0(Inf) : Q_new
        else
            numeric_mstep_used = true
            θt_free_iter = ComponentArray(
                NamedTuple{Tuple(free_names_q1)}(
                    Tuple(getproperty(θt_full_curr, n) for n in free_names_q1)
                )
            )
            axs_free_iter = getaxes(θt_free_iter)

            # Anchored at the current iterate, as for Q2 above.
            _, s_pc_q1, _θt_from_z, _z_from_θt = _precondition_maps(
                get_model(dm), free_names_q1, θt_free_iter, axs_free_iter,
                _precondition_on(method)
            )
            # Keyed on θt, not z, and the cache must stay INSIDE this loop: with a per-iteration
            # anchor, z = 0 means a different θt each iteration, so a hoisted cache would return
            # iteration 1's objective forever and report instant convergence with no error.
            obj_cache = (θ = Ref{Union{Nothing, Vector{Float64}}}(nothing), obj = Ref(NaN))
            cache_on = _mstep_value_cache_on(method.adtype)
            function θu_q1_of(θt_free_loc)
                θt_full_loc = ComponentArray(eltype(θt_free_loc).(θ_const_t_q1), axs_full_q1)
                for name in free_names_q1
                    setproperty!(θt_full_loc, name, getproperty(θt_free_loc, name))
                end
                return inv_transform(θt_full_loc)
            end
            function obj_only(z, p)
                any(isnan, z) && return eltype(z)(Inf)
                θt_free_loc = _θt_from_z(z)
                θt_vec = θt_free_loc
                use_cache = cache_on && eltype(θt_free_loc) === Float64
                cached_θ = obj_cache.θ[]
                if use_cache && cached_θ !== nothing && length(cached_θ) == length(θt_vec)
                    _maxabsdiff(θt_vec, cached_θ) == 0.0 && return obj_cache.obj[]
                end
                T = eltype(θt_free_loc)
                θu = θu_q1_of(θt_free_loc)
                tab = _split_tab(p)
                θq = _xreduce(θu, tab)
                Q = q1_obs_only ?
                    _mcem_Q_core(
                        _mcem_obs_logf_batch, dm, batch_infos, θq, const_cache, ll_cache,
                        samples_by_batch, weights_by_batch;
                        serialization = mstep_serialization, q_cache = q_cache, stab = tab
                    ) :
                    _mcem_Q(
                        dm, batch_infos, θq, const_cache, ll_cache, samples_by_batch,
                        weights_by_batch; serialization = mstep_serialization, q_cache = q_cache,
                        stab = tab
                    )
                !isfinite(Q) && return T(Inf)
                obj = -Q + _penalty_value(θu, penalty)
                fit_extra === nothing || (obj += fit_extra(θu))
                !isfinite(obj) && return T(Inf)
                _saem_mstep_record!(mstep_curv, z, obj)   # gradients for the carried curvature
                if use_cache
                    obj_cache.θ[] = copyto!(Vector{Float64}(undef, length(θt_vec)), θt_vec)
                    obj_cache.obj[] = obj
                end
                return obj
            end

            # Value-and-gradient objective and carried BFGS preconditioner, shared with SAEM
            # (see `_SAEMMStepCurvature` / `_saem_mstep_optf` in saem.jl): one dual pass per
            # trial point, and each M-step's LBFGS starts from the curvature of the last ones.
            optf = _saem_mstep_optf(
                obj_only, method.adtype, length(θt_free_iter);   # coordinates, not names
                hess_prototype = _hess_prototype(method.optimizer), curv = :curvature in refinements ? mstep_curv : nothing,
                split = _mstep_split(
                    z -> θu_q1_of(_θt_from_z(z)), dm, batch_infos, const_cache, ll_cache,
                    method.adtype, length(θt_free_iter)
                )
            )
            lb, ub, use_bounds, θ0_init = _resolve_optim_bounds(
                fe, free_names_q1, collect(θt_free_iter), method.optimizer, user_lb,
                user_ub, constants; method_label = "MCEM", prior_support = prior_term !== nothing
            )
            z0 = _z_from_θt(θ0_init)
            prob = use_bounds ?
                OptimizationProblem(optf, z0; lb = _z_from_θt(lb), ub = _z_from_θt(ub)) :
                OptimizationProblem(optf, z0)

            _saem_mstep_curv_reset!(mstep_curv, free_names_q1)
            mstep_opt = use_bounds ? method.optimizer :
                _saem_mstep_optimizer(method.optimizer, mstep_curv, s_pc_q1)
            sol = Optimization.solve(prob, mstep_opt; method.optim_kwargs...)
            use_bounds || _saem_mstep_curv_update!(mstep_curv, s_pc_q1)
            :step_limit in refinements && (
                sol = _em_hold_undetermined(z -> obj_only(z, SciMLBase.NullParameters()), z0, sol)
            )

            if any(!isfinite, sol.u)
                @warn "MCEM M-step iter $iter: optimizer returned non-finite parameters; skipping update."
                mstep_skipped = true
                θu_new = θu_curr
                Q_new = Q_prev
            else
                θ_hat_t_free = _θt_from_z(sol.u)

                θt_full_new = ComponentArray(promote_type(eltype(θ_hat_t_free), Float64).(θ_const_t_q1), axs_full_q1)
                for name in free_names_q1
                    setproperty!(θt_full_new, name, getproperty(θ_hat_t_free, name))
                end
                θu_new = inv_transform(θt_full_new)
                Q_new = _mcem_Q(
                    dm, batch_infos, θu_new, const_cache, ll_cache, samples_by_batch,
                    weights_by_batch; serialization = serialization, q_cache = q_cache
                )
                Q_new = Q_new == Inf ? T0(Inf) : Q_new
            end
        end

        # Centering step (post M-step): jump to the best point of the a + η ridge.
        louis_samples = samples_by_batch
        if !(isempty(center_pairs) && isempty(level_pairs) && isempty(slope_terms)) && !mstep_skipped
            method.louis === :online && method.update_schedule === :all && (louis_samples = copy.(samples_by_batch))
            θu_new = _mcem_center!(
                center_pairs, θu_new, dm, batch_infos, samples_by_batch,
                use_mcmc ? nothing : weights_by_batch, proposal_blocks, last_params,
                const_cache, ll_cache_single, re_names; prior = prior_term, penalty, bounds = fit_bounds
            )
            θu_new = _mcem_center_levels!(
                level_pairs, θu_new, dm, batch_infos, samples_by_batch,
                use_mcmc ? nothing : weights_by_batch, proposal_blocks, last_params, ll_cache_single, re_names
            )
            θu_new = _mcem_center_slopes!(
                slope_terms, θu_new, dm, batch_infos, samples_by_batch,
                use_mcmc ? nothing : weights_by_batch, proposal_blocks, last_params, ll_cache_single, re_names;
                prior = prior_term, penalty, bounds = fit_bounds, ctx = (; const_cache, ll_cache, serialization)
            )
        end

        # Update θt_free to reflect full current state (use full axes for tracking)
        θt_full_new_full = transform(θu_new)
        θt_free = ComponentArray(
            NamedTuple{Tuple(free_names)}(
                Tuple(getproperty(θt_full_new_full, n) for n in free_names)
            )
        )
        θ_prev_new = copy(θt_free)

        dθ_abs = _maxabsdiff(θ_prev_new, θ_prev)
        dθ_rel = dθ_abs / max(T0(1.0), _maxabs(θ_prev))
        dQ_abs = abs(Q_new - Q_prev)
        dQ_rel = dQ_abs / max(T0(1.0), abs(Q_prev))

        # Stopping test: drift between half-window means of the trajectory
        # (MC-noise robust, unlike successive differences). See the SAEM docs.
        push!(θ_window, collect(θ_prev_new))
        push!(Q_window, Q_new)
        if length(θ_window) > conv_window
            popfirst!(θ_window)
            popfirst!(Q_window)
        end
        window_full = length(θ_window) == conv_window
        passθ, driftθ, _ = window_full ?
            _half_window_test(
                θ_window, method.em.atol_theta,
                method.em.rtol_theta
            ) : (false, T0(NaN), one(T0))
        passQ, driftQ, _ = window_full ?
            _half_window_test(
                Q_window, method.em.atol_Q,
                method.em.rtol_Q
            ) : (false, T0(NaN), one(T0))
        pass_θ = passθ && !mstep_skipped && ramp_full
        pass_Q = passQ && !mstep_skipped && ramp_full

        if method.store_diagnostics && iter % method.diagnostics_every == 0
            push!(diag.θ_hist, θ_prev_new)
        end
        push!(diag.Q_hist, Q_new)
        push!(diag.dθ_abs, dθ_abs)
        push!(diag.dθ_rel, dθ_rel)
        push!(diag.dQ_abs, dQ_abs)
        push!(diag.dQ_rel, dQ_rel)
        push!(diag.drift_θ, driftθ)
        push!(diag.drift_Q, driftQ)
        push!(diag.samples, S_diag)

        if method.verbose
            @info "MCEM iteration" iter = iter samples = S_diag Q = Q_new dθ_abs = dθ_abs dθ_rel = dθ_rel dQ_abs = dQ_abs dQ_rel = dQ_rel drift_θ = driftθ drift_Q = driftQ
        end
        ProgressMeter.next!(
            progress_bar;
            showvalues = [(:iter, iter), (:samples, S_diag), (:Q, Q_new)]
        )

        θ_prev = θ_prev_new
        Q_prev = Q_new
        θu_last = θu_new

        param_streak = pass_θ ? param_streak + 1 : 0
        q_streak = pass_Q ? q_streak + 1 : 0
        if param_streak >= method.em.consecutive_params &&
                q_streak >= method.em.consecutive_params
            converged = true
            break
        end
    end
    ProgressMeter.finish!(progress_bar)

    # Reconstruct final parameter estimates from the last full θu
    θ_hat_u = θu_last
    θ_hat_t = transform(θ_hat_u)
    louis_map = _LouisThetaMap(axs_free, θ_const_t, axs_full, free_names, inv_transform)
    # Slow EM steps pass the drift tests far from the maximum, so the score at the estimate decides.
    window_converged, score_check = converged, nothing
    score_checks = @NamedTuple{iter::Int, outcome::Symbol, draws::Int}[]
    chk = converged ? _mcem_score_check(
            dm, dm_s, batch_infos, θ_hat_t, louis_map, const_cache, fit_bounds,
            _MCEMDraws(method.e_step, prev_use_mcmc === true, re_types, proposal_blocks), batch_rngs, re_names,
            last_params, length(diag.Q_hist), penalty, fit_extra; ode_args, ode_kwargs, serialization
        ) : nothing
    if chk !== nothing
        score_check = chk.sc
        converged = _saem_score_passed(score_check)
        push!(score_checks, _saem_score_record(length(diag.Q_hist), chk, converged))
    end
    # the spreads that the closed form would update, whether or not this fit uses it
    spreads = filter(
        !in(keys(constants)), collect(
            Symbol, _saem_build_var_lb_target_set(_cf_cfg.re_cov_params, _cf_cfg.re_family_map, _cf_cfg.resid_var_param, θ0_u)
        )
    )
    finish = method.laplace_finish && _em_finish_applies(dm, method.update_schedule, length(θ_hat_t[free_names]), θ_hat_u) ?
        _em_laplace_finish(
            dm, θ_hat_u, ll_cache, "MCEM"; lb = method.lb, ub = method.ub, constants, constants_re, penalty,
            extra_objective = fit_extra, ode_args, ode_kwargs, serialization, seed = rand(rng, 1:typemax(Int)),
            floor = θ -> _saem_apply_var_lb(θ, spreads, var_lb)
        ) : nothing
    if finish !== nothing
        # Laplace also stops where the spread of a random effect is stuck near zero.
        converged |= finish.converged && !_em_at_floor(finish.θ, spreads, var_lb)
        if finish.accepted
            θ_hat_u, θ_hat_t = finish.θ, transform(finish.θ)
            Q_prev = _mcem_Q(
                dm, batch_infos, θ_hat_u, const_cache, ll_cache, samples_by_batch,
                prev_use_mcmc === true ? nothing : weights_store; serialization = serialization, q_cache = q_cache
            )
        end
    end

    # `ess_hist` is a mean, which hides a single batch; the limit is that of `_log_mean_weight`
    low = finish !== nothing && finish.accepted ? Int[] :
        findall(bi -> ess_by_batch[bi] < 10 && size(samples_by_batch[bi], 2) >= 100, eachindex(ess_by_batch))
    if !isempty(low)
        ids = [_individual_id(dm, i) for bi in low for i in get_inds(batch_infos[bi])]
        @warn "MCEM: in the last E-step a few importance draws carry the whole weight of $(length(low)) batch(es) " *
            "(smallest effective sample size $(round(minimum(ess_by_batch[low]); digits = 1)); $(get_primary_id(dm)): " *
            "$(join(first(ids, 10), ", "))$(length(ids) > 10 ? ", ..." : "")), so the estimates can be off. Use the " *
            "default proposal of `MCEM_IS`, more draws, or `MCEM_MCMC`."
    end

    limit_fails = _em_limit_fails("MCEM", fe, θ_hat_t, θ_hat_u, free_names) do θ
        _mcem_Q(
            dm, batch_infos, θ, const_cache, ll_cache, samples_by_batch,
            prev_use_mcmc === true ? nothing : weights_store; serialization, q_cache
        ) - _em_offset(penalty, fit_extra)(θ)
    end
    converged &= isempty(limit_fails)
    not_converged = String[]   # why `converged` is false
    if !converged
        finish === nothing || push!(
            not_converged, finish.converged ? "the final Laplace fit does not count: a standard deviation is at its lower limit" : finish.why
        )
        isempty(limit_fails) || push!(not_converged, "$(join(limit_fails, ", ")) stands at a limit of its scale, but the likelihood rises away from it")
        window_converged || push!(not_converged, "the stopping test did not pass within maxiters")
        if !isempty(score_checks)
            d, k = score_check === nothing ? (NaN, 1) : findmax(score_check.distance)
            why = score_check === nothing ? "gives no usable result, as when EM is very slow" :
                "puts $(_flat_names_for_free(fe, free_names)[k]) about $(round(d; sigdigits = 2)) standard errors from the maximum of the likelihood (Monte Carlo sd up to $(round(maximum(score_check.mc_sd); sigdigits = 2)))"
            push!(not_converged, "the score check at iteration $(score_checks[end].iter) $why")
            isempty(limit_fails) &&
                @warn "MCEM: the iterates passed the stopping test at iteration $(score_checks[end].iter), but the score check $why. The fit is marked as not converged; compare with `laplace_finish = true` or another estimator. `rtol_theta = 0` and `atol_theta = 0` run all `maxiters` iterations."
        end
    end

    # See the SAEM driver: a non-finite Q is reported as-is so the objective always
    # belongs to the returned parameters; the count records how often it happened.
    n_nonfinite_Q = count(!isfinite, diag.Q_hist)
    summary = FitSummary(
        Q_prev, converged,
        FitParameters(θ_hat_t, θ_hat_u),
        NamedTuple()
    )
    diagnostics = FitDiagnostics(
        (;), (optimizer = method.optimizer,),
        (
            em_iters = length(diag.Q_hist),
            n_nonfinite_Q = n_nonfinite_Q,
            dθ_abs = isempty(diag.dθ_abs) ? T0(NaN) : diag.dθ_abs[end],
            dQ_abs = isempty(diag.dQ_abs) ? T0(NaN) : diag.dQ_abs[end],
            drift_θ = isempty(diag.drift_θ) ? T0(NaN) : diag.drift_θ[end],
            drift_Q = isempty(diag.drift_Q) ? T0(NaN) : diag.drift_Q[end],
        ),
        NamedTuple()
    )
    last_b_candidates = samples_by_batch
    eb_modes = store_eb_modes ?
        _compute_bstars(
            dm_s, θ_hat_u, constants_re, ll_cache, method.ebe, rng;
            rescue = method.ebe_rescue,
            progress = method.progress,
            progress_desc = "MCEM Final EBE",
            mcmc_candidates_by_batch = last_b_candidates
        )[1] : nothing

    louis_status = method.louis === :off ? :off :
        method.update_schedule !== :all ? :minibatch :
        θu_draws === nothing ? :too_few_iterations : :ok
    louis_deferred = nothing
    # after an accepted finish the last draws belong to another estimate
    finish_moved = finish !== nothing && finish.accepted
    louis_burn = finish_moved ? _LOUIS_BURN : 0
    louis_note = if louis_status !== :ok
        _louis_note(louis_status)
    elseif method.louis === :deferred || (finish_moved && method.louis === :online)
        louis_deferred = _LouisDeferred(
            (;
                map = louis_map,
                names = copy(free_names), batch_rngs = deepcopy(batch_rngs), chains = deepcopy(last_params),
                proposal_blocks = deepcopy(proposal_blocks), use_mcmc = prev_use_mcmc === true,
                re_types = re_types, iter = length(diag.Q_hist) + 1, constants_re = constants_re,
                penalty = penalty, extra_objective = fit_extra, ode_args = ode_args,
                ode_kwargs = ode_kwargs, serialization = serialization,
                check = isempty(keys(penalty)) && fit_extra === nothing, burn = louis_burn,
            )
        )
        _louis_note(:deferred)
    else
        louis_st = _louis_init(
            dm, batch_infos, louis_map, const_cache, Vector{Float64}(collect(θ_hat_t[free_names]));
            ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization,
            segments = _LOUIS_MC_SEGMENTS
        )
        smp_l, ws_l = if method.louis === :posterior
            _mcem_louis_draws(
                dm_s, batch_infos, θ_hat_u, const_cache, louis_st.cache, serialization,
                method.e_step, prev_use_mcmc === true, batch_rngs, re_names, re_types,
                last_params, proposal_blocks, method.louis_draws, length(diag.Q_hist) + 1; burn = louis_burn
            )
        else
            louis_samples, _louis_reweight(
                    dm_s, batch_infos, θu_draws, θ_hat_u, louis_samples,
                    prev_use_mcmc === true ? nothing : weights_store,
                    const_cache, louis_st.cache, serialization
                )
        end
        _louis_average!(
            louis_st, dm, batch_infos, Vector{Float64}(collect(θ_hat_t[free_names])),
            bi -> eachcol(smp_l[bi]), bi -> ws_l === nothing ? nothing : ws_l[bi],
            serialization
        )
        louis_fin = _louis_finish(
            louis_st, dm, batch_infos, _flat_names_for_free(fe, free_names);
            check = isempty(keys(penalty)) && fit_extra === nothing
        )
        _louis_curvature(
            louis_fin, dm, louis_st.map, Vector{Float64}(collect(θ_hat_t[free_names]));
            constants_re = constants_re, penalty = penalty, extra_objective = fit_extra,
            ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization
        )
    end

    mstep_mode = closed_form_used ? (numeric_mstep_used ? :hybrid : :closed_form_only) :
        :numeric_only
    notes = _em_map_notes(
        method, fe, θ_hat_u, (
            diagnostics = diag,
            closed_form_mstep_used = closed_form_used,
            closed_form_mstep_mode = mstep_mode,
            builtin_stats_mode_requested = method.builtin_stats,
            builtin_stats_mode_effective = cf_mode,
            builtin_stats_closed_form_eligibility = _cf_cfg.builtin_cf_elig,
            closed_form_targets = closed_form_targets,
            numeric_targets = numeric_targets,
            # stride of `diagnostics.θ_hist` (kept so reloaded fits can plot EM trajectories)
            diagnostics_every = method.diagnostics_every,
            louis = louis_note,
            louis_deferred = louis_deferred,
            score_check = score_check === nothing ? nothing :
                (; coords = _flat_names_for_free(fe, free_names), score_check.distance, score_check.mc_sd),
            score_checks = score_checks,
            laplace_finish = _em_finish_note(finish),
            not_converged = not_converged,
            at_limit = _em_at_limit("MCEM", fe, θ_hat_t, free_names),
        )
    )

    result = MCEMResult(nothing, Q_prev, length(diag.Q_hist), nothing, notes, eb_modes)
    return FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, args,
        _with_data_fingerprint(merge(fit_kwargs, (; fit_bounds = fit_bounds)), dm, store_data_model)
    )
end

function _with_eb_modes(result::MCEMResult, eb_modes)
    return MCEMResult(
        result.solution, result.objective, result.iterations,
        result.raw, result.notes, eb_modes
    )
end
