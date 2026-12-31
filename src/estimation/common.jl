export FittingMethod
export MethodResult
export FitResult
export FitSummary
export FitDiagnostics
export FitParameters
export fit_model
export get_summary
export get_params
export get_random_effects
export get_random_effect_distribution
export sample_random_effects
export reestimate_ebes
export get_diagnostics
export get_result
export get_method
export get_objective
export get_converged
export get_data_model
export get_chain
export get_iterations
export get_raw
export get_notes
export get_closed_form_mstep_used
export get_observed
export get_sampler
export get_n_samples
export get_variational_posterior
export get_vi_trace
export get_vi_state
export sample_posterior
export get_loglikelihood
export get_loglikelihood_quadrature
export get_marginal_likelihood
export get_laplace_random_effects
export get_re_covariate_usage
export compute_shrinkage
export loglikelihood
export complete_data_loglikelihood
export complete_data_loglikelihood_per_individual
export build_ll_cache
export MCIntegrator

using SpecialFunctions
using DataFrames
using Random
using SciMLBase
using Logging: Logging

"""
    FittingMethod

Abstract base type for all estimation methods. Concrete subtypes include
[`MLE`](@ref), [`MAP`](@ref), [`MCMC`](@ref), [`Laplace`](@ref),
[`SAEM`](@ref), [`MCEM`](@ref), and [`Multistart`](@ref).
"""
abstract type FittingMethod end

"""
    _SavedFittingMethod <: FittingMethod

Lightweight stub that records which fitting method was used when a [`FitResult`](@ref)
is loaded from disk via [`load_fit`](@ref). Replaces the full method struct (which
contains optimizer closures that cannot be serialized) on save.

`get_method(res).kind` returns a Symbol such as `:mle`, `:map`, `:laplace`, etc.
"""
struct _SavedFittingMethod <: FittingMethod
    kind::Symbol   # :mle :map :laplace
    # :mcem :saem :mcmc :vi :ghquadrature
end

function Base.show(io::IO, m::_SavedFittingMethod)
    return print(
        io,
        "_SavedFittingMethod(:$(m.kind)) [loaded from disk; original optimizer not stored]"
    )
end

"""
    MethodResult

Abstract base type for the method-specific result structs stored inside
[`FitResult`](@ref). Each [`FittingMethod`](@ref) subtype has a corresponding
`MethodResult` subtype.
"""
abstract type MethodResult end

"""
    StandardOptimizationResult{Kind, ...} <: MethodResult

Unified result type for the optimization-based estimators. `Kind` is a `Symbol` type parameter
identifying the result category (`:frequentist`, `:map`, `:frequentist_re`, `:ghquadrature`, `:saem`,
`:mcem`, `:pooled`); the historical per-method names (`FrequentistResult`, `FrequentistREResult`, ...) are type aliases
of it, so `res isa FrequentistREResult` and dispatch on `::FrequentistREResult` behave exactly as before.
Fields: `solution`, `objective`, `iterations`, `raw`, `notes`, plus the optional `eb_modes`
(random-effect modes), `eta_vec`, and `strategies` (`nothing` when a method does not use them).

`solution` is the optimizer's own object (in the runs of a [`Multistart`](@ref) only its
minimizer), kept for provenance: it holds only the free
parameters in optimizer coordinates, which for Laplace/FOCEI with `precondition = true` is
the preconditioned offset `z` rather than the transformed θ. Use
[`get_params`](@ref) for parameters.
"""
struct StandardOptimizationResult{Kind, S, O, I, R, N, B, E, St} <: MethodResult
    solution::S
    objective::O
    iterations::I
    raw::R
    notes::N
    eb_modes::B
    eta_vec::E
    strategies::St
end

const FrequentistResult{S, O, I, R, N} = StandardOptimizationResult{
    :frequentist, S, O, I, R, N, Nothing, Nothing, Nothing,
}
const MAPResult{S, O, I, R, N} = StandardOptimizationResult{
    :map, S, O, I, R, N, Nothing, Nothing, Nothing,
}
const FrequentistREResult{S, O, I, R, N, B} = StandardOptimizationResult{
    :frequentist_re, S, O, I, R, N, B, Nothing, Nothing,
}
const GHQuadratureResult{S, O, I, R, N, B} = StandardOptimizationResult{
    :ghquadrature, S, O, I, R, N, B, Nothing, Nothing,
}
const SAEMResult{S, O, I, R, N, B} = StandardOptimizationResult{
    :saem, S, O, I, R, N, B, Nothing, Nothing,
}
const MCEMResult{S, O, I, R, N, B} = StandardOptimizationResult{
    :mcem, S, O, I, R, N, B, Nothing, Nothing,
}
const PooledResult{S, O, I, R, N, E, St} = StandardOptimizationResult{
    :pooled, S, O, I, R, N, Nothing, E, St,
}

# Constructors preserving each method's historical positional signature.
function FrequentistResult(
        solution::S, objective::O, iterations::I, raw::R, notes::N
    ) where {S, O, I, R, N}
    return StandardOptimizationResult{:frequentist, S, O, I, R, N, Nothing, Nothing, Nothing}(
        solution, objective, iterations, raw, notes, nothing, nothing, nothing
    )
end
function MAPResult(
        solution::S, objective::O, iterations::I, raw::R, notes::N
    ) where {S, O, I, R, N}
    return StandardOptimizationResult{:map, S, O, I, R, N, Nothing, Nothing, Nothing}(
        solution, objective, iterations, raw, notes, nothing, nothing, nothing
    )
end
function FrequentistREResult(
        solution::S, objective::O, iterations::I, raw::R, notes::N,
        eb_modes::B
    ) where {S, O, I, R, N, B}
    return StandardOptimizationResult{:frequentist_re, S, O, I, R, N, B, Nothing, Nothing}(
        solution, objective, iterations, raw, notes, eb_modes, nothing, nothing
    )
end
function GHQuadratureResult(
        solution::S, objective::O, iterations::I, raw::R, notes::N,
        eb_modes::B
    ) where {S, O, I, R, N, B}
    return StandardOptimizationResult{:ghquadrature, S, O, I, R, N, B, Nothing, Nothing}(
        solution, objective, iterations, raw, notes, eb_modes, nothing, nothing
    )
end
function SAEMResult(
        solution::S, objective::O, iterations::I, raw::R, notes::N,
        eb_modes::B
    ) where {S, O, I, R, N, B}
    return StandardOptimizationResult{:saem, S, O, I, R, N, B, Nothing, Nothing}(
        solution, objective, iterations, raw, notes, eb_modes, nothing, nothing
    )
end
function MCEMResult(
        solution::S, objective::O, iterations::I, raw::R, notes::N,
        eb_modes::B
    ) where {S, O, I, R, N, B}
    return StandardOptimizationResult{:mcem, S, O, I, R, N, B, Nothing, Nothing}(
        solution, objective, iterations, raw, notes, eb_modes, nothing, nothing
    )
end
function PooledResult(
        solution::S, objective::O, iterations::I, raw::R, notes::N,
        eta_vec::E, strategies::St
    ) where {S, O, I, R, N, E, St}
    return StandardOptimizationResult{:pooled, S, O, I, R, N, Nothing, E, St}(
        solution, objective, iterations, raw, notes, nothing, eta_vec, strategies
    )
end

# Outer constructor parametrised only on `Kind` (a Symbol), inferring the field types.
# Lets a custom estimator build a result of any kind without spelling out all type params.
function StandardOptimizationResult{Kind}(
        solution::S, objective::O, iterations::I, raw::R,
        notes::N, eb_modes::B, eta_vec::E,
        strategies::St
    ) where {Kind, S, O, I, R, N, B, E, St}
    return StandardOptimizationResult{Kind, S, O, I, R, N, B, E, St}(
        solution, objective, iterations, raw, notes, eb_modes, eta_vec, strategies
    )
end

export StandardOptimizationResult

# OptimizationOptimJL allocates two dense n×n Hessians for unbounded Optim solves unless the
# OptimizationFunction has a prototype (#714). Optimizers that need no Hessian never touch it.
_hess_prototype(opt) = SciMLBase.requireshessian(opt) ? nothing : Matrix{Float64}(undef, 0, 0)

# Multistart counts are validated in the inner constructors so every construction path
# (public kwargs, SAEM, MCEM, ...) is covered rather than only the documented one.
function _check_ebe_multistart(what::String, n, k, max_rounds)
    n >= 1 || error("$what: multistart_n must be ≥ 1. Got: $n")
    1 <= k <= n ||
        error("$what: multistart_k must satisfy 1 ≤ multistart_k ≤ multistart_n. Got: multistart_k=$k, multistart_n=$n")
    max_rounds >= 1 || error("$what: max_rounds must be ≥ 1. Got: $max_rounds")
    return nothing
end

struct EBEOptions{O, K, A, T}
    optimizer::O
    optim_kwargs::K
    adtype::A
    grad_tol::T
    multistart_n::Int
    multistart_k::Int
    max_rounds::Int
    sampling::Symbol

    function EBEOptions(
            optimizer::O, optim_kwargs::K, adtype::A, grad_tol::T,
            multistart_n, multistart_k, max_rounds, sampling
        ) where {O, K, A, T}
        _check_ebe_multistart("EBEOptions", multistart_n, multistart_k, max_rounds)
        return new{O, K, A, T}(
            optimizer, optim_kwargs, adtype, grad_tol,
            multistart_n, multistart_k, max_rounds, _as_symbol(sampling)
        )
    end
end

struct EBERescueOptions{T}
    enabled::Bool
    multistart_n::Int
    multistart_k::Int
    max_rounds::Int
    grad_tol::T
    sampling::Symbol

    function EBERescueOptions(
            enabled, multistart_n, multistart_k, max_rounds, grad_tol::T, sampling
        ) where {T}
        _check_ebe_multistart(
            "EBERescueOptions", multistart_n, multistart_k, max_rounds
        )
        return new{T}(
            enabled, multistart_n, multistart_k, max_rounds, grad_tol, _as_symbol(sampling)
        )
    end
end

"""
    MCIntegrator(; n_samples, mode, sampler, n_warmup, rng)

Configuration for Monte Carlo marginal log-likelihood integration used by
[`get_loglikelihood_quadrature`](@ref) as a primary integrator or fallback.

# Keyword Arguments
- `n_samples::Int = 1000`: number of Monte Carlo samples.
- `mode::Symbol = :turing`: integration mode.
  - `:turing` — uses MCMC (by default the native `AdaptiveNoLimitsMH()`, or a Turing
    sampler) to fit a Gaussian proposal `q` to the posterior `p(b|y,θ)` (in additive log-ratio
    coordinates for `Dirichlet` and `MvLogitNormal` effects), then draws fresh
    IID samples from `q` and applies an IS correction. More accurate than `:prior` at the
    same sample count; default.
  - `:prior` — draws `b_r ~ p(b | θ)` from the prior and estimates
    `log p(y|θ) ≈ logsumexp(log p(y|b_r,θ)) - log(n_samples)`.
    Simple fallback; higher variance when the posterior is narrow relative to the prior.
- `sampler`: MCMC sampler used when `mode = :turing`; `nothing` (default) uses
  `AdaptiveNoLimitsMH()`. Turing samplers (e.g. `MH()`, `NUTS(0.65)`) need `import Turing`.
  Ignored for `:prior`.
- `n_warmup::Int = 5000`: the chain runs `max(n_warmup, 50)` kept steps; adaptive
  Hamiltonian Turing samplers (e.g. `NUTS`) run `n_warmup` additional, discarded
  adaptation steps first. A chain too short to cover the posterior gives a value far too
  low, mostly with a warning about the effective sample size. Ignored for `:prior`.
- `rng::Union{Nothing, AbstractRNG} = nothing`: random number generator.
  `nothing` (default) means the RNG is inherited from `get_loglikelihood_quadrature`'s
  `seed` argument, ensuring reproducibility without setting it explicitly here.
  Pass an explicit RNG to pin reproducibility independently of the caller.
"""
struct MCIntegrator{S, R}
    n_samples::Int
    mode::Symbol
    sampler::S
    n_warmup::Int
    rng::R   # Union{Nothing, AbstractRNG}
end

function MCIntegrator(;
        n_samples::Int = 1000,
        mode::Union{Symbol, AbstractString} = :turing,
        sampler = nothing,
        n_warmup::Int = 5000,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    mode = _as_symbol(mode)
    mode in (:prior, :turing) ||
        error("MCIntegrator mode must be :prior or :turing, got :$(mode).")
    n_samples > 0 || error("MCIntegrator n_samples must be > 0.")
    n_warmup >= 0 || error("MCIntegrator n_warmup must be ≥ 0.")
    return MCIntegrator(n_samples, mode, sampler, n_warmup, rng)
end

@inline _default_ebe_grad_tol(dm::DataModel) = get_de(get_model(dm)) === nothing ? 1.0e-4 :
    1.0e-2

@inline function _resolve_multistart_sampling(sampling, what::AbstractString)
    (sampling === :lhs || sampling === :random) || error("$(what) must be :lhs or :random.")
    return sampling
end

@inline function _resolve_ebe_grad_tol(grad_tol, dm::DataModel)
    if grad_tol isa Symbol
        grad_tol === :auto || error("EBE grad_tol must be numeric or :auto.")
        return _default_ebe_grad_tol(dm)
    end
    return grad_tol
end

@inline function _resolve_ebe_options(ebe::EBEOptions, dm::DataModel)
    _check_enzyme_reverse_param_times(dm, ebe.adtype)
    grad_tol = _resolve_ebe_grad_tol(ebe.grad_tol, dm)
    sampling = _resolve_multistart_sampling(ebe.sampling, "EBE multistart sampling")
    return EBEOptions(
        ebe.optimizer, ebe.optim_kwargs, ebe.adtype, grad_tol,
        ebe.multistart_n, ebe.multistart_k, ebe.max_rounds, sampling
    )
end

@inline function _resolve_ebe_rescue_options(
        rescue::Union{Nothing, EBERescueOptions}, ebe_grad_tol, dm::DataModel
    )
    rescue === nothing && return nothing
    grad_tol = rescue.grad_tol
    if grad_tol isa Symbol
        grad_tol === :auto || error("EBE rescue grad_tol must be numeric or :auto.")
        grad_tol = ebe_grad_tol
    end
    sampling = _resolve_multistart_sampling(
        rescue.sampling, "EBE rescue multistart sampling"
    )
    return EBERescueOptions(
        rescue.enabled, rescue.multistart_n, rescue.multistart_k,
        rescue.max_rounds, grad_tol, sampling
    )
end

"""
    FitParameters{T, U}

Stores parameter estimates on both the transformed (optimization) and untransformed
(natural) scales as `ComponentArray`s.

# Fields
- `transformed::T`: parameter vector on the optimization scale.
- `untransformed::U`: parameter vector on the natural scale.
"""
struct FitParameters{T, U}
    transformed::T
    untransformed::U
end

"""
    FitSummary{O, C, P, N}

High-level summary of a fitting result.

# Fields
- `objective::O`: the final objective value (negative log-likelihood, negative log-posterior, etc.).
- `converged::C`: convergence flag (`true` / `false`, or `missing` if unknown).
- `params::P`: a [`FitParameters`](@ref) struct with parameter estimates.
- `notes::N`: method-specific string notes or `nothing`.
"""
struct FitSummary{O, C, P, N}
    objective::O
    converged::C
    params::P
    notes::N

    # A non-finite objective is never a converged fit, whatever the optimizer's return
    # code says: NaN/Inf inputs used to surface as `converged=true, objective=Inf`
    # (#208, #209, #214, #215).
    function FitSummary(objective::O, converged::C, params::P, notes::N) where {O, C, P, N}
        if converged === true && objective isa Real && !isfinite(objective)
            msg = "Objective is $(objective) at the reported estimate; the fit is not usable. Check for non-finite data, starting values, or an out-of-domain distribution argument."
            new_notes = notes === nothing ? msg : string(notes, " ", msg)
            return new{O, Bool, P, typeof(new_notes)}(objective, false, params, new_notes)
        end
        return new{O, C, P, N}(objective, converged, params, notes)
    end
end

"""
    FitDiagnostics{T, O, X, N}

Diagnostic information for a fitting run.

# Fields
- `timing::T`: elapsed time in seconds.
- `optimizer::O`: optimizer-specific diagnostic (e.g. Optim.jl result).
- `convergence::X`: convergence-related metadata.
- `notes::N`: additional string notes.
"""
struct FitDiagnostics{T, O, X, N}
    timing::T
    optimizer::O
    convergence::X
    notes::N
end

"""
    FitResult{M, R, S, D, DM, A, K}

Unified result wrapper returned by [`fit_model`](@ref). Contains the fitting method,
method-specific result, summary, diagnostics, and optionally the `DataModel`.

Use accessor functions rather than accessing fields directly:
[`get_summary`](@ref), [`get_diagnostics`](@ref), [`get_result`](@ref),
[`get_method`](@ref), [`get_objective`](@ref), [`get_converged`](@ref),
[`get_params`](@ref), [`get_data_model`](@ref).
"""
struct FitResult{M <: FittingMethod, R <: MethodResult, S, D, DM, A, K}
    method::M
    result::R
    summary::S
    diagnostics::D
    data_model::DM
    fit_args::A
    fit_kwargs::K
end

"""
    build_fit_result(dm, method, θ; kind=:frequentist, objective, converged=missing, iterations=missing,
                     eb_modes=nothing, eta_vec=nothing, strategies=nothing, solution=nothing,
                     raw=nothing, notes=NamedTuple(), optimizer=nothing,
                     convergence=NamedTuple(), timing=NamedTuple(),
                     store_data_model=true, fit_args=(), fit_kwargs=NamedTuple()) -> FitResult

Package a fitted estimate into the first-class [`FitResult`](@ref) that `fit_model` returns, so a
custom `fit_method` inherits every accessor, plot, transform, and (where applicable) uncertainty
backend without re-implementing the wrapping. This is the one-call finalizer for method
developers.

`θ` is the natural-scale fixed-effect `ComponentArray`; both parameter scales are filled in from
the model's transform and PSD blocks are symmetrised, so `get_params(res; scale=…)` works on
either scale. `kind` selects the result routing:

  - `:frequentist` / `:map` - fixed-effects methods (no random effects).
  - `:frequentist_re` / `:mcem` / `:saem` / `:ghquadrature` - random-effect methods; pass `eb_modes`
    as the per-batch modes (e.g. from [`empirical_bayes`](@ref), aligned to `build_re_batch_infos`
    order) so `get_random_effects`, `get_loglikelihood`, and plotting resolve the random effects.
  - `:pooled` - plugged-in random effects supplied through `eta_vec`.

`converged` defaults to `missing` rather than `true`: an estimator that never inspects its
optimizer's return code must not claim convergence. Pass
`converged = SciMLBase.successful_retcode(sol)` with the `sol` that
[`optimize_parameters`](@ref) (or `Optimization.solve`) returned.

Reusing `:frequentist_re` gives the widest random-effect accessor coverage. Note that `compute_uq`
routes on the `method` *type*; to inherit Wald/profile intervals either pass a built-in `method`
instance (e.g. `Laplace()`) or define the `uq_family` trait for your method type.

For a Bayesian estimator that produces a posterior chain rather than a point estimate, use the
`build_fit_result(dm, method, chain::MCMCChains.Chains; …)` method instead.
"""
function build_fit_result(
        dm::DataModel, method::FittingMethod, θ::ComponentArray;
        kind::Symbol = :frequentist,
        objective::Real,
        converged::Union{Bool, Nothing, Missing} = missing,
        iterations = missing,
        eb_modes = nothing,
        eta_vec = nothing,
        strategies = nothing,
        solution = nothing,
        raw = nothing,
        notes = NamedTuple(),
        optimizer = nothing,
        convergence = NamedTuple(),
        timing = NamedTuple(),
        store_data_model::Bool = true,
        fit_args::Tuple = (),
        fit_kwargs = NamedTuple()
    )
    re_kinds = (:frequentist_re, :ghquadrature, :saem, :mcem)
    kind in (:frequentist, :map, :pooled) || kind in re_kinds ||
        error(
        "build_fit_result: unknown kind :$kind. Valid kinds: :frequentist, :map, " *
            ":frequentist_re, :ghquadrature, :saem, :mcem, :pooled."
    )
    eb_modes === nothing || kind in re_kinds ||
        error("build_fit_result: eb_modes requires a random-effect kind $(re_kinds).")
    eta_vec === nothing || kind === :pooled ||
        error("build_fit_result: eta_vec requires kind = :pooled.")
    fe = get_fixed(get_model(dm))
    θ_sym = symmetrize_psd_parameters(dm, θ)
    θt = get_transform(fe)(θ_sym)
    params = FitParameters(θt, θ_sym)
    result = StandardOptimizationResult{kind}(
        solution, objective, iterations, raw, notes, eb_modes, eta_vec, strategies
    )
    summary = FitSummary(objective, converged, params, notes)
    diagnostics = FitDiagnostics(timing, (; optimizer = optimizer), convergence, notes)
    if kind in re_kinds && fit_kwargs isa NamedTuple
        fit_kwargs = _with_data_fingerprint(fit_kwargs, dm, store_data_model)
    end
    return FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, fit_args, fit_kwargs
    )
end

"""
    get_summary(res::FitResult) -> FitSummary

Return the [`FitSummary`](@ref) containing objective, convergence flag, and parameters.
"""
get_summary(res::FitResult) = res.summary

"""
    get_diagnostics(res::FitResult) -> FitDiagnostics

Return the [`FitDiagnostics`](@ref) with timing, optimizer, and convergence details.
"""
get_diagnostics(res::FitResult) = res.diagnostics

"""
    get_result(res::FitResult) -> MethodResult

Return the method-specific [`MethodResult`](@ref) subtype (e.g. `FrequentistResult`, `MCMCResult`).
"""
get_result(res::FitResult) = res.result

"""
    get_method(res::FitResult) -> FittingMethod

Return the [`FittingMethod`](@ref) used to produce this result.
"""
get_method(res::FitResult) = res.method

"""
    get_objective(res::FitResult) -> Real

Return the final objective value. For most methods it is minimized, e.g. the negative
log-likelihood for MLE. `SAEM` and `MCEM` report the final Monte Carlo estimate of the
Q-function and `VI` the final ELBO; these are maximized and are not the marginal
log-likelihood.
"""
get_objective(res::FitResult) = res.summary.objective

"""
    get_converged(res::FitResult) -> Bool or Missing

Return the convergence flag. `true` indicates successful convergence, `false` indicates
failure (the criterion of `Laplace` and `FOCEI` is stated in the [`Laplace`](@ref)
docstring), and `missing` is returned for methods that do not track convergence, for `MCMC` with
one chain, and for a custom estimator that did not report one to [`build_fit_result`](@ref).
"""
get_converged(res::FitResult) = res.summary.converged

"""
    get_data_model(res::FitResult) -> DataModel or Nothing

Return the [`DataModel`](@ref) stored in the fit result, or `nothing` if the result
was created with `store_data_model=false`.
"""
get_data_model(res::FitResult) = res.data_model
get_fit_args(res::FitResult) = res.fit_args
get_fit_kwargs(res::FitResult) = res.fit_kwargs

# Stored fit keyword with a default — shared by the RE/loglikelihood accessors,
# plotting, and the UQ entry points.
@inline function _fit_kw(res::FitResult, key::Symbol, default)
    return haskey(get_fit_kwargs(res), key) ? getfield(get_fit_kwargs(res), key) : default
end

function _nl_fmt_compact_value(x)
    x === nothing && return "-"
    x isa Missing && return "-"
    if x isa Real
        xv = Float64(x)
        isfinite(xv) || return "-"
        ax = abs(xv)
        if ax >= 1.0e4 || (ax > 0 && ax < 1.0e-3)
            return string(round(xv; sigdigits = 4))
        end
        return string(round(xv; digits = 4))
    end
    return string(x)
end

_nl_method_name(m) = nameof(typeof(m))
_nl_method_name(m::_SavedFittingMethod) = Symbol(uppercase(string(m.kind)) * "_loaded")

function _nl_fitresult_show_line(res::FitResult)
    method_name = _nl_method_name(get_method(res))
    objective_str = _nl_fmt_compact_value(get_objective(res))
    converged = get_converged(res)
    n_free_params = try
        θt = get_params(res; scale = :transformed)
        consts = keys(_fit_kw(res, :constants, NamedTuple()))
        length(θt) - sum((length(getproperty(θt, n)) for n in consts if hasproperty(θt, n)); init = 0)
    catch
        "?"
    end
    dm_state = get_data_model(res) === nothing ? "not_stored" : "stored"
    return "FitResult(method=$(method_name), objective=$(objective_str), converged=$(converged), n_free_params=$(n_free_params), data_model=$(dm_state))"
end

Base.show(io::IO, res::FitResult) = print(io, _nl_fitresult_show_line(res))
function Base.show(io::IO, ::MIME"text/plain", res::FitResult)
    return print(io, _nl_fitresult_show_line(res))
end

# Constants inherited from the fit. Pass `dm` when it may differ from the fitted data
# (accessors, predict, plots on new data): levels that data lacks are dropped instead of throwing.
function _res_constants_re(
        res::FitResult, constants_re::NamedTuple,
        dm::Union{Nothing, DataModel} = nothing
    )
    isempty(constants_re) || return constants_re
    haskey(get_fit_kwargs(res), :constants_re) || return constants_re
    inherited = getfield(get_fit_kwargs(res), :constants_re)
    dm === nothing && return inherited
    return _normalize_constants_re(dm, inherited; strict = false)
end

# Chain-based fits (MCMC/VI) run no optimizer, so their point-estimate slot starts empty.
# Fill it with the posterior mean of the fixed effects — the point estimate every
# downstream consumer of `get_params` needs. Constants come from the fit's own kwargs;
# they are pinned, not sampled, so they are never looked up in the chain.
function _with_posterior_params(res::FitResult, dm::DataModel; rng::AbstractRNG)
    θ_u, _ = _posterior_fixed_means(
        res, dm; rng = rng, overrides = _fit_kw(res, :constants, NamedTuple())
    )
    fe = get_fixed(get_model(dm))
    θ_t = try
        get_transform(fe)(θ_u)
    catch err
        err isa DomainError || rethrow()
        # natural-scale sampling: the posterior mean can leave a scale's domain (#422)
        @warn "The posterior mean lies outside the domain of a parameter scale; the transformed point estimate is NaN. Use priors restricted to each scale's domain."
        θ0_t = get_θ0_transformed(fe)
        ComponentArray(fill(NaN, length(θ0_t)), getaxes(θ0_t))
    end
    params = FitParameters(θ_t, θ_u)
    s = get_summary(res)
    summary = FitSummary(s.objective, s.converged, params, s.notes)
    return FitResult(
        get_method(res), get_result(res), summary, get_diagnostics(res),
        get_data_model(res), get_fit_args(res), get_fit_kwargs(res)
    )
end

"""
    get_params(res::FitResult; scale=:both) -> FitParameters or ComponentArray

Return the estimated parameter vector. For chain-based fits (`MCMC`/`VI`) this is the
posterior mean of the fixed effects.

# Keyword Arguments
- `scale::Symbol = :both`: which scale to return.
  - `:both` — a [`FitParameters`](@ref) struct with both scales.
  - `:transformed` — the optimization-scale `ComponentArray`.
  - `:untransformed` — the natural-scale `ComponentArray`.
"""
function get_params(res::FitResult; scale::Union{Symbol, AbstractString} = :both)
    scale = _as_symbol(scale)
    params = get_summary(res).params
    # copies: the summary keeps the estimate when the caller changes the result
    scale === :both && return FitParameters(copy(params.transformed), copy(params.untransformed))
    scale === :transformed && return copy(params.transformed)
    scale === :untransformed && return copy(params.untransformed)
    error("scale must be :both, :transformed, or :untransformed.")
end

"""
    get_θ0_untransformed(dm::DataModel) -> ComponentArray
    get_θ0_transformed(dm::DataModel) -> ComponentArray

The model's initial fixed-effect values on the natural / optimization scale.
Convenience for `get_θ0_*(get_model(dm).fixed.fixed)`.
"""
get_θ0_untransformed(dm::DataModel) = get_θ0_untransformed(get_fixed(get_model(dm)))
get_θ0_transformed(dm::DataModel) = get_θ0_transformed(get_fixed(get_model(dm)))

"""
    get_params(dm::DataModel; scale=:both)

The model's initial fixed-effect values, mirroring `get_params(res; scale)`: `:both`
returns a [`FitParameters`](@ref), `:transformed`/`:untransformed` a `ComponentArray`.
"""
function get_params(dm::DataModel; scale::Union{Symbol, AbstractString} = :both)
    scale = _as_symbol(scale)
    fe = get_fixed(get_model(dm))
    scale === :both &&
        return FitParameters(get_θ0_transformed(fe), get_θ0_untransformed(fe))
    scale === :transformed && return get_θ0_transformed(fe)
    scale === :untransformed && return get_θ0_untransformed(fe)
    error("scale must be :both, :transformed, or :untransformed.")
end

"""
    get_chain(res::FitResult) -> MCMCChains.Chains

Return the MCMC chain. Only valid for results produced by [`MCMC`](@ref).
"""
function get_chain(res::FitResult)
    return get_chain(get_result(res))
end

get_chain(::MethodResult) = error("Chain access not supported for this method.")

"""
    get_iterations(res::FitResult) -> Int

Return the number of optimizer iterations. Valid for optimization-based methods
(MLE, MAP, Laplace, MCEM, SAEM).
"""
get_iterations(res::FitResult) = get_iterations(get_result(res))

"""
    get_raw(res::FitResult)

Return the raw method-specific result object (e.g. the Optim.jl result for MLE/MAP). For a `Laplace` or
`FOCEI` fit with the default optimizer it describes the first phase (LBFGS), not the second-order steps
after it; read the estimate with [`get_params`](@ref).
"""
get_raw(res::FitResult) = get_raw(get_result(res))

"""
    get_notes(res::FitResult)

Return the method-specific notes attached to the result. Depending on the method this is
`nothing`, a `String`, or a `NamedTuple` (for example `GHQuadrature` stores its
`rule_check`, `Laplace`, `FOCEI`, `VEM` and `SAEM` store the reasons for `converged = false` in
`not_converged`, and `VEM`, `SAEM`, `MCEM` and `Pooled` store diagnostics there).
Errors for methods that keep no notes.
"""
get_notes(res::FitResult) = get_notes(get_result(res))

"""
    get_closed_form_mstep_used(res::FitResult) -> Bool

Return `true` when the fitting run used any closed-form M-step updates.

Currently this is method-specific metadata populated by methods that support
closed-form M-step paths (e.g. SAEM). Methods without this concept return
`false`.
"""
get_closed_form_mstep_used(res::FitResult) = get_closed_form_mstep_used(get_result(res))

"""
    get_observed(res::FitResult)

Return the observed data used during MCMC sampling. Only valid for MCMC results.
"""
get_observed(res::FitResult) = get_observed(get_result(res))

"""
    get_sampler(res::FitResult)

Return the sampler object (e.g. `NUTS`) used for MCMC. Only valid for MCMC results.
"""
get_sampler(res::FitResult) = get_sampler(get_result(res))

"""
    get_n_samples(res::FitResult) -> Int

Return the number of MCMC samples drawn. Only valid for MCMC results.
"""
get_n_samples(res::FitResult) = get_n_samples(get_result(res))

"""
    get_variational_posterior(res::FitResult)

Return the variational posterior object for VI fits.
"""
get_variational_posterior(res::FitResult) = get_variational_posterior(get_result(res))

"""
    get_vi_trace(res::FitResult)

Return per-iteration VI trace information.
"""
get_vi_trace(res::FitResult) = get_vi_trace(get_result(res))

"""
    get_vi_state(res::FitResult)

Return the final VI optimizer state.
"""
get_vi_state(res::FitResult) = get_vi_state(get_result(res))

"""
    sample_posterior(res::FitResult; n_draws, rng)

Draw posterior samples from methods that expose a posterior sampler (VI, and BayesVEM, whose
draws of the free fixed effects come from its variational distribution).
"""
sample_posterior(res::FitResult; kwargs...) = _is_bayesvem_fit(res) ?
    _bayesvem_sample_posterior(res; kwargs...) : sample_posterior(get_result(res); kwargs...)

@inline function _maxabs(v::AbstractVector)
    m = zero(eltype(v))
    @inbounds for i in eachindex(v)
        ai = abs(v[i])
        if ai > m
            m = ai
        end
    end
    return m
end

@inline function _maxabsdiff(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || throw(DimensionMismatch("vectors must have equal length"))
    m = zero(promote_type(eltype(a), eltype(b)))
    @inbounds for i in eachindex(a, b)
        d = abs(a[i] - b[i])
        if d > m
            m = d
        end
    end
    return m
end

# Windowed half-mean drift stopping test (SAEM auto-stop). Splits the window into an
# older and a newer half; passes when every coordinate's half-mean drift is within
# max(atol, rtol * scale, 2 * mc_se). mc_se is the Monte-Carlo standard error of the
# half-mean difference (from the within-half variance): pure sampling noise passes,
# a genuine trend does not. atol == rtol == 0 disables the test entirely.
# Returns (pass, drift, scale) with drift = ‖m₂ − m₁‖∞ and scale = max(1, ‖m₁‖∞).
# A coordinate that is infinite in the whole window (a mean clamped to 0 on the log scale) sits at its limit and is left out.
function _half_window_test(win::Vector{<:AbstractVector}, atol::Real, rtol::Real)
    keep = findall(j -> isfinite(win[1][j]) || !all(v -> v[j] == win[1][j], win), eachindex(win[1]))
    length(keep) < length(win[1]) && return _half_window_test([v[keep] for v in win], atol, rtol)
    half = length(win) ÷ 2
    m1 = sum(@view win[1:half]) / half
    m2 = sum(@view win[(end - half + 1):end]) / half
    T = eltype(m1)
    drift = _maxabsdiff(m2, m1)
    scale = max(one(T), _maxabs(m1))
    (atol > 0 || rtol > 0) || return false, drift, scale
    pass = true
    for j in eachindex(m1)
        v = zero(T)
        for k in 1:half
            v += (win[k][j] - m1[j])^2 + (win[end - half + k][j] - m2[j])^2
        end
        se = sqrt(2 * v / (2 * half - 2) / half)
        pass &= abs(m2[j] - m1[j]) <= max(T(atol), T(rtol) * scale, 2 * se)
    end
    return pass, drift, scale
end

# Scalar-trajectory variant (Q history); any non-finite value fails with a NaN drift.
function _half_window_test(win::Vector{<:Real}, atol::Real, rtol::Real)
    T = eltype(win)
    all(isfinite, win) || return false, T(NaN), one(T)
    half = length(win) ÷ 2
    h1 = @view win[1:half]
    h2 = @view win[(end - half + 1):end]
    m1 = sum(h1) / half
    m2 = sum(h2) / half
    drift = abs(m2 - m1)
    scale = max(one(T), abs(m1))
    (atol > 0 || rtol > 0) || return false, drift, scale
    v = (sum(abs2, h1 .- m1) + sum(abs2, h2 .- m2)) / (2 * half - 2)
    se = sqrt(2 * v / half)
    return drift <= max(T(atol), T(rtol) * scale, 2 * se), drift, scale
end

# Default `rng` of every estimator, CV and UQ entry point. A fresh instance per call keeps
# results independent of call order and of the global RNG (docs state `Xoshiro(42)`).
const _DEFAULT_RNG_SEED = 42
_default_rng() = Random.Xoshiro(_DEFAULT_RNG_SEED)

@inline function _spawn_child_rngs(rng::AbstractRNG, n::Int)
    n <= 0 && return Random.Xoshiro[]
    seeds = rand(rng, UInt64, n)
    return [Random.Xoshiro(seeds[i]) for i in 1:n]
end

# Seed of a batch's random stream: the stable hashes of its individuals' ID labels (sorted,
# so independent of their order) combined with `master`. A batch keeps its stream when
# individuals are reordered, renamed or added elsewhere in the data (#532).
function _batch_stream_seed(dm::DataModel, info, master::UInt64)
    hashes = getfield(dm, :payload).id_hashes
    inds = get_inds(info)
    h = master
    if length(inds) == 1
        h = _fnv1a(h, hashes[only(inds)])
    else
        for x in sort!([hashes[i] for i in inds])
            h = _fnv1a(h, x)
        end
    end
    return h
end

# One label-keyed RNG per batch, from one master seed drawn from `rng`.
function _batch_label_rngs(rng::AbstractRNG, dm::DataModel, batch_infos::AbstractVector)
    master = rand(rng, UInt64)
    return [Random.Xoshiro(_batch_stream_seed(dm, info, master)) for info in batch_infos]
end

# Greedy work-pulling over items 1:n (`@threads :greedy` needs Julia 1.11). Calls
# `f(k, c)` where `c` is the task's own cache/scratch slot. Which slot handles which item
# is nondeterministic, so `f` must write results by `k` and callers reduce afterwards.
function _greedy_foreach(f, n::Int, ntasks::Int)
    next = Threads.Atomic{Int}(0)
    try
        @sync for c in 1:min(ntasks, n)
            Threads.@spawn while true
                k = Threads.atomic_add!(next, 1) + 1
                k > n && break
                f(k, c)
            end
        end
    catch
        next[] = n   # Ctrl-C reaches only the waiting caller: the tasks must not take new items
        rethrow()
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Positional free/constants merge (shared by the optimization drivers): the flat
# positions of the free parameters inside the full transformed vector are
# precomputed once, so the per-evaluation merge is plain positional indexing.
# The old per-name `setproperty!` loop dispatches on runtime Symbols, which
# Enzyme's runtime rules reject and which costs a fresh ComponentArray + dynamic
# writes per call.
# ---------------------------------------------------------------------------
function free_parameter_indices(θ_const_t::ComponentArray, θ0_free_t::ComponentArray)
    lab_full = ComponentArrays.labels(θ_const_t)
    lab_free = ComponentArrays.labels(θ0_free_t)
    pos_full = Dict{String, Int}(lab_full[i] => i for i in eachindex(lab_full))
    return Int[pos_full[l] for l in lab_free]
end
const _free_idx = free_parameter_indices

function merge_free_parameters(
        θ_const_t_vec::Vector, free_idx::Vector{Int}, v_free, axs_full
    )
    T = eltype(v_free)
    full = Vector{T}(undef, length(θ_const_t_vec))
    @inbounds for i in eachindex(full)
        full[i] = θ_const_t_vec[i]
    end
    @inbounds for k in eachindex(free_idx)
        full[free_idx[k]] = v_free[k]
    end
    return ComponentArray(full, axs_full)
end
const _merge_free_into_full = merge_free_parameters

# `merge_free_parameters` of `θ0_pc .+ s_pc .* z` (`_precondition_maps`) without the separate
# copy of the free vector: one fewer dual copy of θ per ForwardDiff chunk pass (#716).
function _merge_free_into_full(
        θ_const_t_vec::Vector, free_idx::Vector{Int}, θ0_pc, s_pc, z, axs_full
    )
    T = promote_type(eltype(θ0_pc), eltype(s_pc), eltype(z))
    full = Vector{T}(undef, length(θ_const_t_vec))
    @inbounds for i in eachindex(full)
        full[i] = θ_const_t_vec[i]
    end
    @inbounds for k in eachindex(free_idx)
        full[free_idx[k]] = θ0_pc[k] + s_pc[k] * z[k]
    end
    return ComponentArray(full, axs_full)
end

# Every key in `constants` must name a declared fixed effect.
function _validate_constant_names(fixed_set, constants::NamedTuple)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name).")
    end
    return nothing
end

# Public entry: validate constant keys against a model's declared fixed effects.
function validate_constant_names(fe::FixedEffects, constants::NamedTuple)
    return _validate_constant_names(Set(get_names(fe)), constants)
end

# Natural-scale domain of a scalar scale kind, or `nothing` when the kind has no
# simple element-wise domain (matrix/simplex parameterizations).
function _scale_domain(kind::Symbol)
    return kind === :log ? ("positive values", >(0.0)) :
        kind === :logit ? ("values in (0, 1)", x -> 0.0 < x < 1.0) :
        nothing
end
_scale_domain(s::Logit) = ("values in ($(s.lower), $(s.upper))", x -> s.lower < x < s.upper)

# Stick-breaking rescales each simplex to sum to 1, so an off-simplex constant, start or
# simulation value would change without a message (#533). Same tolerance as the
# ProbabilityVector and DiscreteTransitionMatrix constructors.
function _check_simplex_value(spec::TransformSpec, val, label::AbstractString)
    spec.kind in (:stickbreak, :stickbreakrows) || return nothing
    M = reshape(collect(val), spec.size)
    rows = spec.kind === :stickbreak ? (vec(M),) : eachrow(M)
    for (i, r) in enumerate(rows)
        what = spec.kind === :stickbreak ? label : "$(label) row $(i)"
        all(x -> 0 <= x <= 1, r) ||
            throw(ArgumentError("$(what) must have entries in [0, 1]; got $(collect(r))."))
        s = sum(r)
        abs(s - 1) <= 1.0e-6 || throw(
            ArgumentError(
                "$(what) must sum to 1 (within 1e-6); got sum = $(s) for $(collect(r)). " *
                    "The stick-breaking transform would rescale the entries to sum to 1."
            )
        )
    end
    return nothing
end

# The transform maps a covariance to one with the declared blocks and pinned eigenvalues, so
# another constant would change without a message. Accepted are changes of up to 0.5 % of
# √(M[i, i] M[j, j]), as rounding to three digits gives: relative to the largest entry, a small
# variance next to a large one could be wrong by any factor. The term 1e-11 covers the rounding
# of the transform, which is relative to the largest entry.
function _check_covariance_structure(name::Symbol, spec::TransformSpec, M::Matrix{Float64})
    layout = spec.lie
    if spec.kind === :lie
        _validate_block_diagonal(M, layout.blocks, "constants.$(name)")
        P = _liepsd_inverse_layout(_liepsd_forward_layout(M, layout), layout)
    else
        P = _vech_kind_inverse(spec, _vech_kind_forward(spec, M))
    end
    s = sqrt.(diag(M))
    change, k = findmax(abs.(P .- M) ./ (s .* s' .+ 1.0e-11 * maximum(abs2, s)))
    change <= 5.0e-3 && return nothing
    spec.kind === :cholesky_sinh && throw(
        ArgumentError("constants.$(name) has a Cholesky factor with a diagonal entry below the smallest one that sinh_width = $(spec.width) can hold, $(_SINH_FLOOR * spec.width). Use a smaller sinh_width.")
    )
    spec.kind === :partial_correlation && throw(
        ArgumentError("constants.$(name) must have the SDs that `fix_sds` holds at the declared start; with them its entry $(Tuple(k)) would be $(P[k]) instead of $(M[k]).")
    )
    pinned = [_lie_eig_inverse(v) for (i, v) in zip(layout.fixed_idx, layout.fixed_val) if i <= layout.n]
    throw(
        ArgumentError(
            "constants.$(name) must have the declared blocks and the eigenvalues that `fix_eigenvalues` pins at the " *
                "declared start ($(isempty(pinned) ? "none" : join(pinned, ", "))); with them its entry $(Tuple(k)) would be $(P[k]) instead of $(M[k])."
        )
    )
end

function _validate_constant_domain(name::Symbol, spec::TransformSpec, val)
    spec.kind in (:stickbreak, :stickbreakrows) &&
        return _check_simplex_value(spec, val, "constants.$(name)")
    if spec.kind in (:cholesky, :expm, :lie) || spec.kind in _VECH_KINDS
        M = reshape(float.(collect(val)), spec.size)
        (isapprox(M, M'; rtol = 1.0e-8) && isposdef(Symmetric(M))) || throw(
            ArgumentError("constants.$(name) must be a symmetric positive definite matrix; got $(val).")
        )
        spec.lie === nothing && spec.kind !== :cholesky_sinh ||
            _check_covariance_structure(name, spec, Matrix{Float64}(M))
        return nothing
    end
    if spec.kind === :elementwise && spec.mask !== nothing
        v = collect(val)
        for j in eachindex(spec.mask)
            _validate_constant_domain(
                name, TransformSpec(name, spec.mask[j], (1, 1), nothing),
                v[j]
            )
        end
        return nothing
    end
    dom = _scale_domain(spec.kind)
    dom === nothing && return nothing
    desc, ok = dom
    all(ok, val) ||
        error(
        "Invalid constant $(name)=$(val): scale $(repr(spec.kind)) requires $(desc) on the " *
            "natural (untransformed) scale."
    )
    return nothing
end

# Accept a dict spelling of the NamedTuple-shaped `fit_model` options (#257). All of
# them are matched by name downstream, so the arbitrary field order a dict yields does
# not matter.
function _normalize_fit_options(kwargs::NamedTuple)
    for k in (:constants, :constants_re, :penalty, :ode_kwargs, :theta_0_untransformed)
        haskey(kwargs, k) && (
            kwargs = merge(
                kwargs, NamedTuple{(k,)}((_as_namedtuple(getfield(kwargs, k)),))
            )
        )
    end
    return kwargs
end

# Validate the per-parameter `constants=` / `penalty=` overrides passed to `fit_model`
# before any transform or objective math runs, so a bad name or an out-of-domain value
# reports itself here instead of as a raw `DomainError`/`FieldError` from deep inside
# the optimizer (issue #169).
function _validate_fit_overrides(dm::DataModel, kwargs::NamedTuple)
    constants = get(kwargs, :constants, NamedTuple())
    penalty = get(kwargs, :penalty, NamedTuple())
    # A non-NamedTuple used to reach `_validate_constant_names` as an internal
    # MethodError, and a non-numeric weight surfaced as `*(::String, ::Dual{...})` (#218).
    constants isa NamedTuple ||
        error("constants must be a NamedTuple or Dict such as (a = 1.0,); got $(typeof(constants)).")
    penalty isa NamedTuple ||
        error("penalty must be a NamedTuple or Dict such as (a = 100.0,); got $(typeof(penalty)).")
    extra = get(kwargs, :extra_objective, nothing)
    extra === nothing || _validate_extra_objective(dm, extra)
    # A solver in ode_args reached solve(prob, alg, ode_args...) as a bad positional (#468).
    ode_args = get(kwargs, :ode_args, ())
    ode_args isa Tuple && any(a -> a isa SciMLBase.AbstractDEAlgorithm, ode_args) && throw(
        ArgumentError(
            "ode_args contains an ODE algorithm. ode_args are extra positional arguments passed after the algorithm, as in solve(prob, alg, ode_args...). Choose the solver with set_solver_config(model; alg = ...) instead."
        )
    )
    (isempty(keys(constants)) && isempty(keys(penalty))) && return nothing
    fe = get_fixed(get_model(dm))
    _validate_constants_penalty(fe, constants, penalty)
    isempty(keys(constants)) || _warn_constants_outside_bounds(fe, constants)
    return nothing
end

# Names, shapes and natural-scale domains of `constants`, names and weights of `penalty`.
# Shared by fit_model, compute_uq and identifiability_report (#507).
function _validate_constants_penalty(fe::FixedEffects, constants::NamedTuple, penalty::NamedTuple)
    fixed_set = Set(get_names(fe))
    _validate_constant_names(fixed_set, constants)
    for name in keys(penalty)
        name in fixed_set || error("Unknown penalty parameter $(name).")
        w = getfield(penalty, name)
        (w isa Union{Real, AbstractVector{<:Real}} && all(x -> isfinite(x) && x >= 0, w)) ||
            error("penalty.$(name) must be a finite, non-negative number, or a vector of them with one for each element (the penalty is quadratic regularization); got $(repr(w)).")
        w isa Real || size(w) == size(getproperty(get_θ0_untransformed(fe), name)) ||
            error("penalty.$(name) has $(length(w)) weights, which is not the size of $(name).")
    end
    if !isempty(keys(constants))
        _validate_constant_shapes(fe, constants)
        ft = get_transform(fe)
        for (i, name) in enumerate(ft.names)
            haskey(constants, name) &&
                _validate_constant_domain(name, ft.specs[i], getfield(constants, name))
        end
    end
    return nothing
end

# compute_uq and identifiability_report reuse the fit-time validators, which throw
# ErrorException; they report invalid options as an ArgumentError (#507).
function _rethrow_as_argerror(f, ctx::AbstractString)
    try
        return f()
    catch err
        err isa ErrorException && throw(ArgumentError("$(ctx): $(err.msg)"))
        rethrow()
    end
end

# A constant of the wrong size or with NaN otherwise fails as an unnamed DimensionMismatch
# deep in the objective, or fits to an Inf objective (#465).
function _validate_constant_shapes(fe::FixedEffects, constants::NamedTuple)
    θ0 = get_θ0_untransformed(fe)
    for name in keys(constants)
        v = getfield(constants, name)
        ref = getproperty(θ0, name)
        ok = ref isa AbstractArray ? (v isa AbstractArray && length(v) == length(ref)) :
            v isa Number
        ok || error(
            "constants.$(name) must match the declared parameter: expected " *
                (ref isa AbstractArray ? "$(length(ref)) values (size $(size(ref)))" : "a scalar") *
                ", got " * (v isa AbstractArray ? "$(length(v)) values (size $(size(v)))" : repr(v)) * "."
        )
        (v isa Number || eltype(v) <: Number) && !all(isfinite, v) &&
            error("constants.$(name) contains a non-finite value ($(repr(v))). All constants must be finite.")
    end
    return nothing
end

# Fixing a parameter outside its search box can be intentional, but is often a typo (#465).
function _warn_constants_outside_bounds(fe::FixedEffects, constants::NamedTuple)
    lo_all, hi_all = get_bounds_untransformed(fe)
    for name in keys(constants)
        hasproperty(lo_all, name) || continue
        v, lo, hi = getfield(constants, name), getproperty(lo_all, name), getproperty(hi_all, name)
        (lo isa Union{Real, AbstractArray{<:Real}} && length(lo) == length(v)) || continue
        all(vec(collect(lo)) .<= vec(collect(v)) .<= vec(collect(hi))) ||
            @warn "constants.$(name) = $(v) lies outside its declared bounds [$(lo), $(hi)]; it is used as given."
    end
    return nothing
end

# A penalty on a parameter fixed by constants only shifts the objective; drop it (#465).
function _drop_constant_penalties(kwargs::NamedTuple)
    pen = get(kwargs, :penalty, NamedTuple())
    con = get(kwargs, :constants, NamedTuple())
    (pen isa NamedTuple && con isa NamedTuple) || return kwargs
    both = Tuple(k for k in keys(pen) if haskey(con, k))
    isempty(both) && return kwargs
    @warn "Penalties on parameters fixed through constants are ignored." parameters = collect(both)
    return merge(kwargs, (penalty = Base.structdiff(pen, NamedTuple{both}),))
end

# `extra_objective` is called as `f(θu)`; a non-callable or wrong-arity value used to
# surface as a bare MethodError from inside the objective, with no mention of the option
# it came from (#218).
function _validate_extra_objective(dm::DataModel, f)
    applicable(f, get_θ0_untransformed(get_fixed(get_model(dm)))) ||
        error("extra_objective must be a one-argument function of the natural-scale parameters, e.g. `θu -> 0.5 * θu.a^2`; got $(repr(f)).")
    return nothing
end

# Exceptions raised inside a threaded objective come back wrapped in
# CompositeException/TaskFailedException, which prints the whole Dual-typed closure
# signature before the one line that explains the problem (#206). Rethrow the innermost.
function _nl_unwrap_exception(e)
    for _ in 1:32
        if e isa CompositeException && !isempty(e.exceptions)
            e = first(e.exceptions)
        elseif e isa TaskFailedException
            e = e.task.exception
        else
            return e
        end
    end
    return e
end

# `constants`/`penalty` take plain NamedTuples, so users reasonably expect the same of
# `theta_0_untransformed`; merge one onto the model's declared starting values (#206).
function _coerce_theta_0(dm::DataModel, θ0)
    # A narrower eltype clashes with the bounds and optimizer state, which are Float64 unless
    # the model was converted for `precision = Float32` (#412).
    fe = get_fixed(get_model(dm))
    T = _acc_real(eltype(get_θ0_untransformed(fe)))
    θ0 isa ComponentArray && eltype(θ0) <: Real && promote_type(eltype(θ0), T) !== eltype(θ0) &&
        return ComponentArray(T.(ComponentArrays.getdata(θ0)), getaxes(θ0))
    θ0 isa NamedTuple || return θ0
    known = Set(get_names(fe))
    base = copy(get_θ0_untransformed(fe))
    for (k, v) in Base.pairs(θ0)
        k in known ||
            error("Unknown parameter $(k) in theta_0_untransformed. Declared fixed effects: $(join(string.(get_names(fe)), ", ")).")
        cur = getproperty(base, k)
        fits = cur isa Number ? v isa Real :
            v isa Union{AbstractArray, Tuple} && all(x -> x isa Real, v) && length(v) == length(cur)
        fits || error(
            "theta_0_untransformed.$(k) must be " *
                (cur isa Number ? "a real number" : "$(length(cur)) real value(s)") *
                " like its declared value; got $(repr(v))."
        )
        setproperty!(base, k, v isa Tuple ? collect(v) : v)
    end
    return base
end

# Shared validation for a user-supplied parameter vector (`theta_0_untransformed` on
# `fit_model`, `theta_untransformed` on `simulate_data`). A non-finite entry makes the
# objective return Inf with zero-valued Dual partials, which the optimizer reports as an
# immediate converged optimum (#208, #209, #214, #215); an unknown name is a typo or a
# stale parameter and was silently discarded (#218, #221).
#
# Values are matched to the declared bounds by name: a ComponentArray in another order is a
# valid start. `check_bounds = false` (methods with `ignore_model_bounds = true`) skips only
# the declared-bound check, `constant` names parameters without it: their start is not used.
function _validate_theta_override(
        dm::DataModel, θ, option::AbstractString; check_bounds::Bool = true, constant = ()
    )
    θ === nothing && return nothing
    fe = get_fixed(get_model(dm))
    known = Set(get_names(fe))
    extra = [k for k in keys(θ) if !(k in known)]
    isempty(extra) ||
        error("Unknown parameter(s) $(join(string.(extra), ", ")) in $(option). Declared fixed effects: $(join(string.(get_names(fe)), ", ")).")
    names = get_flat_names(fe)
    present = [n for n in get_names(fe) if hasproperty(θ, n)]
    _vals(x) = x isa Number ? (x,) : vec(collect(x))
    _label(n, i, k) = k == 1 ? string(n) : "$(n)[$(i)]"
    for n in present
        xs = _vals(getproperty(θ, n))
        for (i, x) in enumerate(xs)
            isfinite(x) ||
                error("Value $(_label(n, i, length(xs))) in $(option) is $(x). All values must be finite.")
        end
    end
    # Out-of-domain values (a negative :log scale, say) otherwise surface as a raw
    # DomainError from a distribution constructor with no mention of the parameter (#221).
    lo_all, hi_all = get_bounds_untransformed(fe)
    if check_bounds && length(present) == length(known)
        for n in present
            n in constant && continue
            xs = _vals(getproperty(θ, n))
            lo = _vals(getproperty(lo_all, n))
            hi = _vals(getproperty(hi_all, n))
            (length(lo) == length(xs) && length(hi) == length(xs)) || continue
            for i in eachindex(xs)
                _in_bounds(xs[i], lo[i], hi[i]) ||
                    error("Value $(_label(n, i, length(xs))) in $(option) is $(xs[i]), outside its declared bounds [$(lo[i]), $(hi[i])].")
            end
        end
    end
    # A logit domain is open, but its default bounds are the closed edges; logit_forward
    # clamps the edge to a finite value, so the check below would not catch it (#422).
    for spec in get_transform(fe).specs
        hasproperty(θ, spec.name) || continue
        v = getproperty(θ, spec.name)
        ks = spec.kind === :elementwise ? spec.mask : Iterators.repeated(spec.kind)
        for (x, k) in zip(v isa Number ? (v,) : v, ks)
            # Reached with `check_bounds = false`; the transform's DomainError names no parameter.
            k === :log && x < 0 &&
                error("Value of $(spec.name) in $(option) is $(x); scale :log needs a positive value.")
            _is_logit_scale(k) || continue
            a, b = _logit_domain(k)
            a < x < b ||
                error("Value of $(spec.name) in $(option) is $(x); scale $(repr(k)) needs a value strictly between $(a) and $(b).")
        end
    end
    for spec in get_transform(fe).specs
        hasproperty(θ, spec.name) &&
            _check_simplex_value(spec, getproperty(θ, spec.name), "$(option).$(spec.name)")
    end
    # Those bounds are inclusive, but the transform's domain is open: a value sitting
    # exactly on the boundary still transforms to -Inf/NaN (#249).
    θ isa ComponentArray && _check_transformed_finite(
        _forward_or_argerror(get_transform(fe), θ), names, "Value in $(option)"
    )
    return nothing
end

# Up to rounding: an estimate at a bound can lie beyond it, as in exp(log(0.1)) > 0.1, or after a Float32 phase.
_in_bounds(x, lo, hi; atol = 0) = lo <= x <= hi || any(b -> isapprox(x, b; atol, rtol = 1.0e-6), (lo, hi))

function _validate_theta_0(dm::DataModel, θ0; check_bounds::Bool = true, constant = ())
    # Every estimator needs a complete start, including parameters fixed by constants (#465).
    if θ0 !== nothing
        for n in get_names(get_fixed(get_model(dm)))
            hasproperty(θ0, n) || error("theta_0_untransformed is missing parameter $(n).")
        end
    end
    return _validate_theta_override(
        dm, θ0, "theta_0_untransformed"; check_bounds, constant
    )
end

# The objective's `isinf(add) && return Inf` short-circuit returns a `Dual` whose partials
# are all zero, so an infeasible STARTING point looks to the optimizer like a zero-gradient
# optimum and gets reported as converged. Reject it here instead (issue #165).
function _check_add_term_at_start(add_term, θ_start_u)
    add0 = add_term(θ_start_u)
    isfinite(add0) && return nothing
    reason = _nonfinite_add_term_reason(add_term, θ_start_u, add0)
    error(
        "Objective is not finite at the starting parameter values: $(reason). " *
            "Move the initial values to a point where this term is finite " *
            "(or pass theta_0_untransformed=...)."
    )
end

# A prior with unbounded density at a declared bound (e.g. Beta(0.5, 0.5) on [0, 1]) has no
# interior posterior mode: the optimizer walks to the bound, the objective keeps improving,
# and it reports Success at a degenerate point. Say so upfront - it cannot be fixed by
# clamping, only by a different prior or bound (issue #165).
# The edges checked are those of the optimizer box: declared bounds (or the scale domain under
# `ignore_model_bounds`) intersected with the prior support.
function _warn_unbounded_prior_at_bounds(fe; ignore_model_bounds::Bool = false)
    for name in keys(get_priors(fe))
        pc = _prior_coords(fe, name; ignore_model_bounds)
        pc === nothing && continue
        ps, ls, us, scalar = pc
        for j in eachindex(ps)
            prior = ps[j]
            pl, pu = try
                (minimum(prior), maximum(prior))
            catch
                (-Inf, Inf)
            end
            for (what, b) in (("lower", max(ls[j], pl)), ("upper", min(us[j], pu)))
                isfinite(b) || continue
                lp = try
                    logpdf(prior, b)
                catch
                    continue
                end
                lab = scalar ? name : "$(name)[$(j)]"
                lp == Inf &&
                    @warn "Parameter $(lab): the prior density is unbounded at the $(what) " *
                    "bound $(b), so the posterior has no interior mode there. MAP will " *
                    "drive $(lab) to the bound and report convergence at a degenerate " *
                    "point. Use a prior that is bounded on the closure of the domain, or " *
                    "tighten the bound."
            end
        end
    end
    return nothing
end

# Every free fixed effect declares a non-`Priorless` prior (MCMC, VI, BayesVEM).
function _require_all_priors(priors, free_names, label::AbstractString)
    for name in free_names
        haskey(priors, name) ||
            error("$(label) requires priors on all free fixed effects. Missing prior for $(name).")
        getfield(priors, name) isa Priorless &&
            error("$(label) requires priors on all free fixed effects. Priorless for $(name).")
    end
    return nothing
end

# True when at least one *free* fixed effect declares a non-`Priorless` prior (the
# priors-present check MAP/PooledMap require). A prior on a `constants=` parameter is
# only an additive offset, so it must not satisfy the gate.
function _has_fixed_priors(fe, constants::NamedTuple = NamedTuple())
    priors = get_priors(fe)
    return any(
        k -> !(k in keys(constants)) && !(getfield(priors, k) isa Priorless),
        keys(priors)
    )
end

# Resolve the transformed free-parameter optimizer bounds shared by the fixed-effect
# fit drivers (MLE/MAP/Pooled/GHQuadrature/Laplace/FOCEI and the SAEM/MCEM M-step).
# Coerces user lb/ub (scalar / NamedTuple / ComponentArray / vector) onto the
# free-name subset, falls back to the model hard bounds, applies the finite-bounds +
# model-intersection rules of the optimizers that need a box, and clamps the start into it.
# `ignore_model_bounds`/`allow_bbo`/`emit_info` are args (not read off the method)
# because SAEM/MCEM have no `ignore_model_bounds` field, FOCEI has no BBO support,
# and Pooled suppresses the warning after refit round 1. Returns
# (lb, ub, use_bounds, θ0_init).
# A short/empty `lb`/`ub` used to leave parameters silently unbounded or leak a
# DimensionMismatch, and NaN or reversed bounds reached the optimizer as a confusing
# message in transformed coordinates (#218).
function _validate_user_bounds(
        fe, free_names, lb, ub, n_free, user_lb, user_ub,
        method_label::AbstractString
    )
    coord_names = try
        _flat_names_for_free(fe, collect(free_names))
    catch
        Symbol[]
    end
    label(i) = length(coord_names) == n_free ? "`$(coord_names[i])`" : "coordinate $(i)"
    for (opt, v, given) in (("lb", lb, user_lb), ("ub", ub, user_ub))
        given === nothing && continue
        length(v) == n_free ||
            error("$(method_label): $(opt) has $(length(v)) entries but the model has $(n_free) free parameter coordinate(s) ($(join(string.(coord_names), ", "))). Pass one bound per free coordinate, or `nothing` to use the declared bounds.")
        bad = findfirst(isnan, v)
        bad === nothing ||
            error("$(method_label): $(opt) for $(label(bad)) is NaN. Bounds must be numbers (±Inf is allowed).")
    end
    for i in 1:n_free
        lb[i] <= ub[i] ||
            error("$(method_label): the lower bound for $(label(i)) ($(lb[i])) exceeds its upper bound ($(ub[i])). Bounds are given on the TRANSFORMED parameter scale.")
    end
    return nothing
end

# A NamedTuple/ComponentArray `lb`/`ub` (transformed scale) merged onto `fallback_ca`, a
# ComponentArray over `free_names`: named free parameters take the user value, the others
# keep the fallback. Shared by the fit and the UQ bound resolution.
function _merge_named_bound(fe, bound, fallback_ca, free_names, opt::AbstractString, method_label::AbstractString)
    names = collect(propertynames(bound))
    unknown = setdiff(names, get_names(fe))
    isempty(unknown) || throw(
        ArgumentError(
            "$(method_label): lb/ub name(s) $(join(string.(unknown), ", ")) are not fixed effects of the model. Known fixed effects: $(join(string.(get_names(fe)), ", "))."
        )
    )
    out = ComponentArray(float.(collect(fallback_ca)), getaxes(fallback_ca))
    for n in names
        n in free_names || continue
        v = getproperty(bound, n)
        dest = getproperty(out, n)
        k = dest isa Number ? 1 : length(dest)
        fits = dest isa Number ? v isa Real :
            v isa Union{AbstractArray, Tuple} && all(x -> x isa Real, v) && length(v) == k
        fits || throw(
            ArgumentError(
                "$(method_label): the $(opt) entry for `$(n)` has $(v isa Union{AbstractArray, Tuple} ? length(v) : 1) value(s), but `$(n)` has $(k) transformed coordinate(s). Pass $(k == 1 ? "a real number" : "a vector of $(k) real values")."
            )
        )
        setproperty!(out, n, v isa Tuple ? collect(v) : v)
    end
    return out
end

# Derivative-free Optim optimizers that Optimization.jl wraps in Fminbox under a box
# (ParticleSwarm takes the box natively) (#492).
_is_fminbox_dfo(opt) = opt isa OptimizationOptimJL.Optim.ZerothOrderOptimizer &&
    !(opt isa OptimizationOptimJL.Optim.ParticleSwarm)

# Natural-scale domain of the scale of a parameter (element `j` of a RealVector).
function _scale_domain(fe, name, j::Int = 1)
    tf = get_transform(fe)
    spec = tf.specs[findfirst(==(name), tf.names)]
    sk = spec.kind === :elementwise ? spec.mask[j] : spec.kind
    sk === :log && return (EPSILON, Inf)
    _is_logit_scale(sk) && return _logit_domain(sk)
    return (-Inf, Inf)
end

# Univariate priors of the coordinates of a parameter: the prior of a scalar, or the elements
# of a vector of univariates or of a product distribution; `nothing` otherwise.
_element_priors(p::Distributions.UnivariateDistribution) = [p]
_element_priors(p::AbstractVector{<:Distributions.UnivariateDistribution}) = p
function _element_priors(p::Distributions.MultivariateDistribution)
    ds = hasfield(typeof(p), :v) ? p.v : hasfield(typeof(p), :dists) ? p.dists : nothing
    return ds isa AbstractVector{<:Distributions.UnivariateDistribution} ? ds : nothing
end
_element_priors(p) = nothing

# Coordinates of a RealNumber or RealVector with univariate (element) priors (#525, #564):
# (priors, lower, upper, scalar) with the declared natural-scale bounds, or the domain of
# each coordinate's scale under `ignore_model_bounds`; `nothing` for other parameters.
function _prior_coords(fe, name; ignore_model_bounds::Bool = false)
    ps = _element_priors(getfield(get_priors(fe), name))
    ps === nothing && return nothing
    blk = getfield(get_params(fe), name)
    (blk isa RealNumber || blk isa RealVector) || return nothing
    lo_u, hi_u = get_bounds_untransformed(fe)
    ls = Float64.(vcat(getproperty(lo_u, name)))
    us = Float64.(vcat(getproperty(hi_u, name)))
    length(ps) == length(ls) || return nothing
    if ignore_model_bounds
        for j in eachindex(ls)
            ls[j], us[j] = _scale_domain(fe, name, j)
        end
    end
    return ps, ls, us, blk isa RealNumber
end

# Support edges of the priors on the transformed scale, per free coordinate (±Inf where a
# prior adds nothing to the declared bounds, or to the scale domain under
# `ignore_model_bounds`). Univariate priors on scalars and the univariate element priors of
# a RealVector; an edge outside the domain of the coordinate's scale is skipped (#525, #564).
@once function _prior_support_bounds_t(fe, free_names; ignore_model_bounds::Bool = false)
    lo_u, hi_u = get_bounds_untransformed(fe)
    tf = get_transform(fe)
    lo_t, hi_t = get_bounds_transformed(fe)
    plo = _ca_subset(lo_t, free_names)
    phi = _ca_subset(hi_t, free_names)
    plo .= -Inf
    phi .= Inf
    for name in free_names
        pc = _prior_coords(fe, name; ignore_model_bounds)
        pc === nothing && continue
        ps, ls, us, scalar = pc
        lo_n, hi_n = copy(ls), copy(us)
        on_lo, on_hi = falses(length(ps)), falses(length(ps))
        for j in eachindex(ps)
            pl, pu = try
                (Float64(minimum(ps[j])), Float64(maximum(ps[j])))
            catch
                continue
            end
            pl > ls[j] && (lo_n[j] = pl; on_lo[j] = true)
            pu < us[j] && (hi_n[j] = pu; on_hi[j] = true)
        end
        (any(on_lo) || any(on_hi)) || continue
        i = findfirst(==(name), tf.names)
        lo_new = ComponentArray(float.(collect(lo_u)), getaxes(lo_u))
        hi_new = ComponentArray(float.(collect(hi_u)), getaxes(hi_u))
        setproperty!(lo_new, name, scalar ? lo_n[1] : lo_n)
        setproperty!(hi_new, name, scalar ? hi_n[1] : hi_n)
        tl, tu = try
            _transform_bounds((lo_new, hi_new), [name], [tf.specs[i]]; params = get_params(fe))
        catch
            continue
        end
        tlv, tuv = vcat(tl[name]), vcat(tu[name])
        plv, phv = vcat(getproperty(plo, name)), vcat(getproperty(phi, name))
        for j in eachindex(ps)
            on_lo[j] && isfinite(tlv[j]) && (plv[j] = tlv[j])
            on_hi[j] && isfinite(tuv[j]) && (phv[j] = tuv[j])
        end
        setproperty!(plo, name, scalar ? plv[1] : plv)
        setproperty!(phi, name, scalar ? phv[1] : phv)
    end
    return collect(plo), collect(phi)
end

# Free parameters whose estimate sits on a support edge of their prior that the declared
# bounds do not already impose: (name, "lower"/"upper", edge on the natural scale).
@once function _prior_edge_estimates(fe, free_names, θ_hat_t, θ_hat_u; ignore_model_bounds::Bool = false)
    plo, phi = _prior_support_bounds_t(fe, free_names; ignore_model_bounds)
    out = Tuple{Symbol, String, Float64}[]
    (any(isfinite, plo) || any(isfinite, phi)) || return out
    v = collect(_ca_subset(θ_hat_t, free_names))
    ax = getaxes(_ca_subset(θ_hat_t, free_names))
    at = ComponentArray(
        [
            isfinite(plo[i]) && abs(v[i] - plo[i]) <= 1.0e-6 * max(1, abs(plo[i])) ? -1.0 :
                isfinite(phi[i]) && abs(v[i] - phi[i]) <= 1.0e-6 * max(1, abs(phi[i])) ? 1.0 : 0.0
                for i in eachindex(v)
        ], ax
    )
    for name in free_names
        pc = _prior_coords(fe, name; ignore_model_bounds)
        pc === nothing && continue
        ps, _, _, scalar = pc
        sv = vcat(getproperty(at, name))
        for j in eachindex(sv)
            sv[j] == 0 && continue
            lab = scalar ? name : Symbol("$(name)[$(j)]")
            push!(out, (lab, sv[j] < 0 ? "lower" : "upper", Float64(sv[j] < 0 ? minimum(ps[j]) : maximum(ps[j]))))
        end
    end
    return out
end

@once function resolve_optimizer_bounds(
        fe, free_names, θ0_free_t, optimizer, user_lb, user_ub,
        effective_constants::NamedTuple; ignore_model_bounds::Bool = false,
        allow_bbo::Bool = true, emit_info::Bool = true,
        method_label::AbstractString = "this method", prior_support::Bool = false
    )
    lower_t, upper_t = get_bounds_transformed(fe)
    lower_ca = _ca_subset(lower_t, free_names)
    upper_ca = _ca_subset(upper_t, free_names)
    lower_vec = collect(lower_ca)
    upper_vec = collect(upper_ca)
    use_bounds = !ignore_model_bounds &&
        !(all(isinf, lower_vec) && all(isinf, upper_vec))
    # Under ignore_model_bounds, coordinates the user does not bound stay unbounded
    # instead of falling back to the declared bounds.
    fb_lo_ca = ignore_model_bounds ? ComponentArray(fill(-Inf, length(lower_vec)), getaxes(lower_ca)) : lower_ca
    fb_hi_ca = ignore_model_bounds ? ComponentArray(fill(Inf, length(upper_vec)), getaxes(upper_ca)) : upper_ca
    normalize_bound = function (bound, fallback_ca, opt)
        fallback = collect(fallback_ca)
        bound === nothing && return fallback
        if bound isa Number
            length(fallback) == 1 ||
                error("Scalar bounds are only valid when there is one free parameter.")
            return [bound]
        end
        if bound isa ComponentArray || bound isa NamedTuple
            return collect(_merge_named_bound(fe, bound, fallback_ca, free_names, opt, method_label))
        end
        return collect(bound)
    end
    user_bounds = user_lb !== nothing || user_ub !== nothing
    if user_bounds && !isempty(keys(effective_constants)) && emit_info
        @info "Bounds for constant parameters are ignored." constants = collect(keys(effective_constants))
    end
    lb = user_bounds ? normalize_bound(user_lb, fb_lo_ca, "lb") : lower_vec
    ub = user_bounds ? normalize_bound(user_ub, fb_hi_ca, "ub") : upper_vec
    user_bounds && _validate_user_bounds(
        fe, free_names, lb, ub,
        length(lower_vec), user_lb, user_ub, method_label
    )
    use_bounds = use_bounds || user_bounds
    # MAP/PooledMap: the prior support is a constraint of the posterior, so it joins the
    # box; a mode on the support edge is otherwise never reached (#525).
    prior_bounds = false
    if prior_support
        plo, phi = _prior_support_bounds_t(fe, free_names; ignore_model_bounds)
        if any(isfinite, plo) || any(isfinite, phi)
            use_bounds || (lb = fill(-Inf, length(plo)); ub = fill(Inf, length(phi)))
            lb_user, ub_user = lb, ub
            lb = max.(lb, plo)
            ub = min.(ub, phi)
            empty = findfirst(i -> lb[i] > ub[i], eachindex(lb))
            if empty !== nothing
                label = _flat_names_for_free(fe, collect(free_names))[empty]
                # parameter and element of the flat coordinate
                k, name = empty, first(free_names)
                for n in free_names
                    name = n
                    m = length(getproperty(lower_ca, n))
                    k <= m && break
                    k -= m
                end
                prior = _element_priors(getfield(get_priors(fe), name))[k]
                throw(
                    ArgumentError(
                        "$(method_label): the bounds [$(lb_user[empty]), $(ub_user[empty])] (transformed scale) of `$(label)` do not overlap the support [$(minimum(prior)), $(maximum(prior))] of its prior, so the posterior density is zero on the whole box. Widen lb/ub or change the prior."
                    )
                )
            end
            prior_bounds = !use_bounds
            use_bounds = true
        end
    end
    # Match by module name so OptimizationBBO stays out of this package's dependencies;
    # only a user who actually passes a BBO optimizer needs it installed.
    is_bbo = allow_bbo && nameof(parentmodule(typeof(optimizer))) === :OptimizationBBO
    # IPNewton is barrier-only and throws inside Optim's private types without a box;
    # ParticleSwarm (like BBO) samples particles uniformly inside the box, so an infinite
    # edge yields all-NaN estimates with a finite objective and no warning (#311).
    opt_label = is_bbo ? "BlackBoxOptim methods require" : "$(nameof(typeof(optimizer))) requires"
    # NLopt global algorithms (GN_*, GD_*, G_MLSL*) fail with INVALID_ARGS without a finite box.
    is_nlopt_global = nameof(parentmodule(typeof(optimizer))) === :NLopt &&
        startswith(string(optimizer), "G")
    is_nlopt_global && (opt_label = "NLopt global algorithm $(optimizer) requires")
    requires_bounds = is_bbo || is_nlopt_global || optimizer isa OptimizationOptimJL.IPNewton
    requires_finite = requires_bounds || optimizer isa OptimizationOptimJL.ParticleSwarm
    if requires_bounds && !use_bounds
        error(
            "$(opt_label) finite bounds. Add lower/upper bounds in " *
                "@fixedEffects (on transformed scale) or pass them via " *
                "$(method_label)(lb=..., ub=...). A quick helper is " *
                "default_bounds_from_start(dm; margin=...)."
        )
    end
    if requires_finite && use_bounds && !(all(isfinite, lb) && all(isfinite, ub))
        error("$(opt_label) finite lower and upper bounds for all free parameters.")
    end
    # With a box Optimization.jl wraps Optim optimizers in Fminbox, which rejects Newton-type ones.
    if use_bounds && optimizer isa Union{OptimizationOptimJL.Newton, OptimizationOptimJL.NewtonTrustRegion}
        # MAP/PooledMap keep the prior-support box under ignore_model_bounds (#564)
        keeps_box = prior_support &&
            any(isfinite, Iterators.flatten(_prior_support_bounds_t(fe, free_names; ignore_model_bounds = true)))
        throw(
            ArgumentError(
                "$(method_label): $(nameof(typeof(optimizer))) cannot be used with bounds: Optimization.jl then wraps the optimizer in Optim.Fminbox, which supports only first-order optimizers. The bounds come from $(prior_bounds ? "the finite support of a prior, which MAP and PooledMap use as a bound" : user_bounds ? "lb/ub" : "the bounds declared in @fixedEffects"). $(prior_bounds || keeps_box || method_label in ("SAEM", "MCEM") ? "Use" : "Pass ignore_model_bounds = true (and no lb/ub), or use") a first-order optimizer such as LBFGS().$(keeps_box && !prior_bounds ? " The finite support of a prior (also the Uniform(lower, upper) prior implied by declared bounds) stays a bound under ignore_model_bounds = true." : "")"
            )
        )
    end
    use_bounds && emit_info && _is_fminbox_dfo(optimizer) &&
        @warn "$(method_label): with bounds, Optimization.jl wraps $(nameof(typeof(optimizer))) in Optim.Fminbox, whose barrier loop can stop a derivative-free optimizer early. Prefer an optimizer with native bounds, e.g. NLopt.LN_BOBYQA() or NLopt.LN_NELDERMEAD() via OptimizationNLopt."
    if use_bounds
        fixed = findfirst(i -> isfinite(lb[i]) && lb[i] == ub[i], eachindex(lb))
        if fixed !== nothing
            coord_names = try
                _flat_names_for_free(fe, collect(free_names))
            catch
                Symbol[]
            end
            label = length(coord_names) == length(lb) ? "`$(coord_names[fixed])`" :
                "coordinate $(fixed)"
            throw(
                ArgumentError(
                    "$(method_label): the lower and upper bound of $(label) are equal ($(lb[fixed]), transformed scale), which leaves the optimizer no room. Fix the parameter with `constants` in fit_model instead."
                )
            )
        end
    end
    if requires_finite && use_bounds && !ignore_model_bounds
        lb = map((u, m) -> isfinite(m) ? max(u, m) : u, collect(lb), lower_vec)
        ub = map((u, m) -> isfinite(m) ? min(u, m) : u, collect(ub), upper_vec)
    end
    θ0_init = θ0_free_t
    # Without this the optimizer reports the violation in preconditioned z-coordinates
    # (`Initial x[(1,)]=0.0 is outside of [-1.2, -0.8]`), naming no number the user typed;
    # the EM M-steps anchor z at the current iterate and hit the same message (#311).
    # The start is moved strictly inside, also when it already sits on a bound (without a
    # warning): interior-point optimizers reject it, and Fminbox moves it to the box midpoint,
    # which is ±Inf for a half-infinite box.
    if use_bounds
        v = collect(θ0_init)
        outside = findall(i -> !_in_bounds(v[i], lb[i], ub[i]; atol = 1.0e-6), eachindex(v))
        on_bound = findall(i -> v[i] <= lb[i] || v[i] >= ub[i], eachindex(v))
        isempty(on_bound) || (θ0_init = _clamp_inside.(v, lb, ub))
        if !isempty(outside)
            coord_names = try
                _flat_names_for_free(fe, collect(free_names))
            catch
                Symbol[]
            end
            labels = length(coord_names) == length(v) ?
                string.(coord_names[outside]) : string.("coordinate ", outside)
            @warn "$(method_label): the start value of $(join(labels, ", ")) lies outside the bounds and was clamped into the box. Values are on the TRANSFORMED parameter scale." start = v[outside] lower = lb[outside] upper = ub[outside]
            θ0_init = _clamp_inside.(v, lb, ub)
        end
    end
    return lb, ub, use_bounds, θ0_init
end

# ponytail: fixed margin of 1e-8 relative to the bound (absolute below 1); make it a
# keyword if an optimizer needs more room. A box narrower than the margins gives its midpoint.
function _clamp_inside(v, l, u)
    lo = isfinite(l) ? l + 1.0e-8 * max(1, abs(l)) : l
    hi = isfinite(u) ? u - 1.0e-8 * max(1, abs(u)) : u
    return lo <= hi ? clamp(v, lo, hi) : (l + u) / 2
end

const _resolve_optim_bounds = resolve_optimizer_bounds

# The box the optimizer searched, by name on the transformed scale, stored on the fit as
# `fit_bounds` so that compute_uq uses the fit's own domain (#507). The fit's free set can
# differ from the one UQ rebuilds (Pooled auto-freeze). Parameters outside `free_names` keep
# the declared bounds (none under `ignore_model_bounds`).
@once function _fit_bounds_by_name(fe, free_names, lb, ub, use_bounds::Bool, ignore_model_bounds::Bool)
    lower_t, upper_t = get_bounds_transformed(fe)
    side = function (decl, v, inf)
        out = ComponentArray(
            ignore_model_bounds ? fill(inf, length(decl)) : Float64.(collect(decl)), getaxes(decl)
        )
        free = ComponentArray(
            use_bounds ? Float64.(collect(v)) : fill(inf, length(v)),
            getaxes(_ca_subset(decl, free_names))
        )
        for n in free_names
            setproperty!(out, n, getproperty(free, n))
        end
        return out
    end
    return (; lb = side(lower_t, lb, -Inf), ub = side(upper_t, ub, Inf))
end

# Per-coordinate first-step size for the outer optimizer, chosen from how the coordinate
# is *parameterized* rather than from its magnitude — nlmixr2's `scaleC` idea ("keep the
# derivatives similar on a log scale to have similar gradient sizes"), read off the
# `TransformSpec` we already carry.
#
# NLopt (and Optim's NelderMead) size each coordinate's first step by that coordinate's own
# value, which fails at both ends: a coordinate starting near zero is frozen (pheno's
# log-Cholesky `log L22` starts at -5e-5 and must reach -2.03, i.e. 40,000 initial steps),
# while a log-scale coordinate at log(0.001) = -6.9 gets a first step of 6.9, a factor-1000
# probe. Optimizing `θt = θt0 + s .* z` from `z0 = 0` replaces both with a sane step:
#   * a coordinate that already lives in log/logit space (`:log`, `:logit`, the Cholesky /
#     expm / Lie matrix coordinates, the stick-breaking and log-rate ones) has natural
#     scale 1 — a unit step there is a factor-e move in the natural parameter;
#   * only `:identity` coordinates carry the parameter's own units, so they keep a
#     magnitude-proportional step, floored at 1 so a near-zero start cannot freeze.
# A too-large first step is recoverable (the optimizer shrinks it); a too-small one is not.
# Fixed effects the model itself exponentiates (`cl = exp(tcl + η)`, the standard PK
# idiom): log-scale by convention even though the declared block is `:identity`, so their
# natural step is 1 — this is nlmixr2 assigning `scaleC = 1` to "parameters in an
# exponential", read off our stored model source instead of their parsed model.
# With `re_means` (only GHQuadrature) also the mean of a random effect that is a term of the exponent
# (`cl = exp(η)`, `η ~ Normal(tcl + β * wt, ω)`), and the location of a log-normal one. Only terms of a sum
# are followed: `xmid` in `exp((xmid - t) / scal)` with `xmid = η` is not on the log scale.
# ponytail: `exp` only. nlmixr2 also special-cases powers, boxCox/yeoJohnson, factorials
# and natural-scale residual-error parameters; add those if a model turns out to need them.
function _exponentiated_symbols(ex, out::Set{Symbol} = Set{Symbol}(), defs = Dict{Symbol, Any}())
    ex isa Expr || return out
    if !isempty(ex.args) && ex.args[1] === :exp && (ex.head === :call || _macro_is_broadcast(ex))
        for a in (ex.head === :call ? ex.args[2:end] : ex.args[2].args)
            _macro_collect_var_symbols(a, out)
            union!(out, _sum_terms!(Set{Symbol}(), a, defs))
        end
    end
    for a in ex.args
        _exponentiated_symbols(a, out, defs)
    end
    return out
end

# The terms of the sum `ex`, followed through `defs` (assignments, means of random effects).
# shortcut: the elements of a vector parameter share one mark; mark them one by one when a
# vector mean mixes exponentiated and natural-scale elements.
function _sum_terms!(out::Set{Symbol}, ex, defs)
    if ex isa Symbol
        ex in out && return out
        push!(out, ex)
        haskey(defs, ex) && _sum_terms!(out, defs[ex], defs)
    elseif ex isa Expr && ex.head === :ref
        d, i = get(defs, ex.args[1], nothing), ex.args[end]
        literal = d isa Expr && d.head === :vect && length(ex.args) == 2 && i isa Int && i in eachindex(d.args)
        _sum_terms!(out, literal ? d.args[i] : ex.args[1], defs)
    elseif ex isa Expr && (ex.head === :vect || (ex.head === :call && ex.args[1] in (:+, :-, :.+, :.-)))
        foreach(a -> _sum_terms!(out, a, defs), ex.args[(ex.head === :vect ? 1 : 2):end])
    end
    return out
end

function _model_exponentiated_symbols(model, re_means = false)
    out = Set{Symbol}()
    src = get_source(model)
    src === nothing && return out
    defs = Dict{Symbol, Any}()     # stays empty without `re_means`: only what stands in the `exp` itself
    for k in (re_means ? (:prede, :formulas) : ())
        block = get(src, k, nothing)
        block isa Expr && block.head === :macrocall && (block = block.args[end])     # `@formulas begin ... end`
        for st in (block isa Expr ? block.args : ())
            st isa Expr && st.head === :(=) && st.args[1] isa Symbol && (defs[st.args[1]] = st.args[2])
        end
    end
    for (re, dist) in Base.pairs(get_re_dist_exprs(get_random(model)))
        re_means && length(dist.args) == 3 || continue     # location and spread
        f = _dist_type_symbol(dist)
        f in (:Normal, :MvNormal) && (defs[re] = dist.args[2])
        f in (:LogNormal, :MvLogNormal) && union!(out, _sum_terms!(Set{Symbol}(), dist.args[2], defs))
    end
    # `:fixed` is skipped on purpose: it holds the declarations, where an `exp` would be
    # part of an initial value rather than of the model.
    for k in (:prede, :de, :initial, :formulas, :random)
        hasproperty(src, k) && _exponentiated_symbols(getproperty(src, k), out, defs)
    end
    return out
end

@once function _precondition_scale(model, free_names, θ0_free_t, re_means = false)
    T = eltype(θ0_free_t)
    ft = get_transform(get_fixed(model))
    spec_of = Dict(ft.names[i] => ft.specs[i] for i in eachindex(ft.names))
    log_by_use = _model_exponentiated_symbols(model, re_means)
    s = T[]
    for n in free_names
        v = getproperty(θ0_free_t, n)
        vals = v isa Number ? T[v] : collect(vec(v))
        sp = get(spec_of, n, nothing)
        kinds = (sp !== nothing && sp.kind === :elementwise && sp.mask !== nothing) ?
            sp.mask : fill(sp === nothing ? :identity : sp.kind, length(vals))
        natural = !(n in log_by_use)
        for i in eachindex(vals)
            push!(
                s,
                (natural && kinds[i] === :identity) ? max(abs(vals[i]), one(T)) : one(T)
            )
        end
    end
    return s
end

# Type-erased callables for the outer `OptimizationFunction` (#408). The objective closures
# capture the DataModel; erasing their type keeps it out of the Optimization.jl/Optim types,
# so that glue is compiled once instead of once per model. One dynamic call per evaluation;
# the wrapped closures stay fully specialized. Only for sites whose `f` is not AD-differentiated
# on the default path (an analytic `grad`/`fg` is supplied).
struct _ErasedObjective
    f::Any
end
(o::_ErasedObjective)(x::AbstractVector{Float64}, p) = o.f(x, p)::Float64
(o::_ErasedObjective)(x, p) = o.f(x, p)

struct _ErasedGradient
    f::Any
end
(g::_ErasedGradient)(G, x, p) = (g.f(G, x, p); nothing)
(g::_ErasedGradient)(Hv, x, v, p) = (g.f(Hv, x, v, p); nothing)

struct _ErasedValueGradient
    f::Any
end
(g::_ErasedValueGradient)(G, x::AbstractVector{Float64}, p) = g.f(G, x, p)::Float64
(g::_ErasedValueGradient)(G, x, p) = g.f(G, x, p)

# Single definition of the optimizer reparameterization θt = θ0_pc + s_pc .* z, shared by every
# numerical driver. `on = false` makes both maps the identity, so a fit is bit-identical to one
# from before preconditioning existed. Note `z_from_θt` is also the bounds map: mapping `lb`/`ub`
# is the same affine operation, so no driver hand-writes the formula a second time.
# One return path on purpose — a two-branch return would make the closure types a Union at every
# call site and put a dynamic dispatch inside the objective.
function _precondition_maps(model, free_names, θ0_free_t, axs, on::Bool, re_means::Bool = false)
    T = eltype(θ0_free_t)
    θ0_pc = on ? collect(θ0_free_t) : zeros(T, length(θ0_free_t))
    s_pc = on ? _precondition_scale(model, free_names, θ0_free_t, re_means) :
        ones(T, length(θ0_free_t))
    θt_from_z = z -> ComponentArray(
        θ0_pc .+ s_pc .* (z isa ComponentArray ? ComponentArrays.getdata(z) : z), axs
    )
    z_from_θt = θt -> (collect(θt) .- θ0_pc) ./ s_pc
    return θ0_pc, s_pc, θt_from_z, z_from_θt
end

# `fit_fixed_effects` and `fit_laplace_family` are public and accept arbitrary user
# `FittingMethod`s, which need not carry the field.
@inline _precondition_on(method) = hasproperty(method, :precondition) && method.precondition

function get_iterations(res::MethodResult)
    return hasproperty(res, :iterations) ? res.iterations :
        error("iterations not available for this method.")
end
function get_raw(res::MethodResult)
    return hasproperty(res, :raw) ? res.raw :
        error("raw result not available for this method.")
end
function get_notes(res::MethodResult)
    return hasproperty(res, :notes) ? res.notes :
        error("notes not available for this method.")
end
get_closed_form_mstep_used(::MethodResult) = false

# EB modes and plug-in eta vectors stored on the method-specific results.
get_eb_modes(r::MethodResult) = r.eb_modes
get_eta_vec(r::MethodResult) = r.eta_vec
function get_observed(res::MethodResult)
    return hasproperty(res, :observed) ? res.observed :
        error("observed data not available for this method.")
end
function get_sampler(res::MethodResult)
    return hasproperty(res, :sampler) ? res.sampler :
        error("sampler not available for this method.")
end
function get_n_samples(res::MethodResult)
    return hasproperty(res, :n_samples) ? res.n_samples :
        error("n_samples not available for this method.")
end
function get_variational_posterior(::MethodResult)
    error("Variational posterior access not supported for this method.")
end
get_vi_trace(::MethodResult) = error("VI trace access not supported for this method.")
get_vi_state(::MethodResult) = error("VI state access not supported for this method.")
function sample_posterior(::MethodResult; kwargs...)
    error("Posterior sampling not supported for this method.")
end

@light function _re_dataframes_from_bstars(
        dm::DataModel,
        batch_infos::Vector,
        bstars::Vector;
        constants_re::NamedTuple = NamedTuple(),
        flatten::Bool = true,
        include_constants::Bool = true
    )
    cache = get_laplace_cache(get_re_group_info(dm))
    cache === nothing && return NamedTuple()
    re_names = get_re_names(cache)
    isempty(re_names) && return NamedTuple()
    length(bstars) == length(batch_infos) ||
        error("EB modes do not match number of batches.")
    re_groups = get_re_groups(get_random(get_model(dm)))
    fixed_maps = _normalize_constants_re(dm, constants_re)
    const_cache = _build_constants_cache(dm, fixed_maps)

    # collect free EB values by level
    re_level_vals = Dict{Symbol, Dict{Int, Any}}()
    for re in re_names
        re_level_vals[re] = Dict{Int, Any}()
    end
    for (bi, info) in enumerate(batch_infos)
        b = bstars[bi]
        for (ri, re) in enumerate(re_names)
            rei = get_re_info(info)[ri]
            for lvl_id in get_levels(get_re_map(rei))
                v = _re_value_from_b(rei, lvl_id, b)
                v === nothing && continue
                re_level_vals[re][lvl_id] = v
            end
        end
    end

    # build output DataFrames per RE
    out_pairs = Pair{Symbol, Any}[]
    for (ri, re) in enumerate(re_names)
        col = getfield(re_groups, re)
        levels_all = get_re_index(cache)[ri].levels
        level_ids = collect(1:length(levels_all))
        free_vals = re_level_vals[re]
        const_mask = const_cache.is_const[ri]
        const_scalars = const_cache.scalar_vals[ri]
        const_vectors = const_cache.vector_vals[ri]
        is_scalar = get_is_scalar(cache)[ri]

        # determine dimension
        dim = 1
        for info in batch_infos
            rei = get_re_info(info)[ri]
            if get_dim(rei) > 0
                dim = get_dim(rei)
                break
            end
        end
        dim == 0 && (dim = 1)

        rows = Any[]
        vals_flat = Vector{Vector{Any}}()
        for lvl_id in level_ids
            v = nothing
            if include_constants && const_mask[lvl_id]
                v = is_scalar ? const_scalars[lvl_id] : const_vectors[lvl_id]
            elseif haskey(free_vals, lvl_id)
                v = free_vals[lvl_id]
            end
            v === nothing && continue
            push!(rows, levels_all[lvl_id])
            if flatten
                if v isa Number
                    push!(vals_flat, [v])
                else
                    push!(vals_flat, collect(vec(v)))
                end
            else
                push!(vals_flat, [v])
            end
        end

        if flatten
            names = flatten_re_names(re, zeros(dim))
            df = DataFrame(col => rows)
            for j in 1:length(names)
                df[!, names[j]] = [vals_flat[i][j] for i in 1:length(vals_flat)]
            end
            push!(out_pairs, re => df)
        else
            push!(
                out_pairs,
                re => DataFrame(col => rows, :value => [v[1] for v in vals_flat])
            )
        end
    end
    return NamedTuple(out_pairs)
end

"""
    get_laplace_random_effects(dm::DataModel, res::FitResult; constants_re = NamedTuple(),
                               flatten = true, include_constants = true)
    get_laplace_random_effects(res::FitResult; kwargs...)

Empirical-Bayes (EB) random-effects estimates from a `Laplace`, `FOCEI`, `VEM` or
`GHQuadrature` fit, returned as a `NamedTuple` of `DataFrame`s (one per random effect).
EB modes not stored with the fit (`store_eb_modes = false`) are recomputed at the
estimate. The single-argument form uses the `DataModel` stored on `res`.

# Keyword Arguments
- `constants_re::NamedTuple = NamedTuple()`: random-effect levels held fixed during fitting.
- `flatten::Bool = true`: split vector-valued random effects into one column per component.
- `include_constants::Bool = true`: include levels fixed via `constants_re` in the output.
"""
function get_laplace_random_effects(
        dm::DataModel,
        res::FitResult;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        flatten::Bool = true,
        include_constants::Bool = true
    )
    constants_re = _as_namedtuple(constants_re)
    (get_result(res) isa FrequentistREResult || get_result(res) isa GHQuadratureResult) ||
        error("Laplace-style random-effects accessor requires a Laplace, FOCEI, VEM or GHQuadrature fit result.")
    constants_re = _res_constants_re(res, constants_re, dm)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return NamedTuple()
    _, batch_infos, _ = _build_re_batch_infos(dm, constants_re)
    bstars = _stored_eb_modes(dm, res, batch_infos, constants_re)
    if bstars === nothing
        # Only the recompute path needs the fit kwargs and a likelihood cache.
        ll_cache = build_ll_cache(
            dm; ode_args = _fit_kw(res, :ode_args, ()),
            ode_kwargs = _fit_kw(res, :ode_kwargs, NamedTuple()),
            serialization = _fit_kw(res, :serialization, EnsembleThreads()),
            force_saveat = true
        )
        bstars = _laplace_type_modes_fit(
            dm, res, get_params(res; scale = :untransformed), constants_re, ll_cache,
            _default_rng()
        )
    end
    return _re_dataframes_from_bstars(
        dm, batch_infos, bstars; constants_re = constants_re,
        flatten = flatten, include_constants = include_constants
    )
end

function get_laplace_random_effects(
        res::FitResult;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        flatten::Bool = true,
        include_constants::Bool = true
    )
    constants_re = _as_namedtuple(constants_re)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call get_laplace_random_effects(dm, res) instead.")
    return get_laplace_random_effects(
        dm, res; constants_re = constants_re, flatten = flatten,
        include_constants = include_constants
    )
end

"""
    eta_from_modes(dm, batch_infos, bstars, const_cache, θ) -> Vector{ComponentArray}

Map a vector of per-batch random-effect modes `bstars` (aligned with `batch_infos`, e.g. the
output of `empirical_bayes`) to one natural-scale `η` `ComponentArray` per individual.
"""
function eta_from_modes(
        dm::DataModel,
        batch_infos::Vector,
        bstars::Vector,
        const_cache,
        θ::ComponentArray
    )
    if const_cache isa NamedTuple
        const_cache = _build_constants_cache(dm, const_cache)
    end
    η_vec = Vector{ComponentArray}(undef, length(get_individuals(dm)))
    for (bi, info) in enumerate(batch_infos)
        b = bstars[bi]
        for i in get_inds(info)
            nt = _build_eta_ind(dm, i, info, b, const_cache, θ)
            η_vec[i] = ComponentArray(nt)
        end
    end
    return η_vec
end
const _eta_from_eb = eta_from_modes

function _compute_mcmc_candidates(
        dm::DataModel,
        batch_infos::Vector,
        const_cache,
        θu::ComponentArray,
        ll_cache,
        sampler,
        n_samples::Int,
        n_adapt::Int,
        rng::AbstractRNG,
        active_batch_indices = nothing
    )
    re_names = get_re_names(get_random(get_model(dm)))
    ll_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    turing_kwargs = (n_samples = n_samples, n_adapt = n_adapt, progress = false)
    active_set = active_batch_indices === nothing ? nothing : Set(active_batch_indices)
    return map(enumerate(batch_infos)) do (bi, info)
        if get_n_b(info) == 0 || (active_set !== nothing && !(bi ∈ active_set))
            return Matrix{Float64}(undef, 0, 0)
        end
        samples, _, _ = _mcem_sample_batch(
            dm, info, θu, const_cache, ll_local,
            sampler, turing_kwargs, rng,
            re_names, false, nothing
        )
        samples
    end
end

# Post-hoc EBE convergence diagnostic: max|∂ℓ/∂b| per batch at the stored modes. Shared by
# the final EBE passes (SAEM/MCEM/`reestimate_ebes`) and the Laplace-family/GHQ finishes.
# tol: norms up to it need no scaling by the curvature of a structured batch (`hmode`), which is not stored.
@once function _ebe_grad_norms(
        ebe_cache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, active_set = nothing; hmode = _ExactHess(), tol = Inf
    )
    ll_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    norms = Vector{Float64}(undef, length(batch_infos))
    for (bi, info) in enumerate(batch_infos)
        if get_n_b(info) == 0 || (active_set !== nothing && !(bi ∈ active_set))
            norms[bi] = 0.0
            continue
        end
        b = ebe_cache.bstar_cache.b_star[bi]
        if isempty(b)
            norms[bi] = Inf
            continue
        end
        g, _ = _laplace_gradb_cached!(
            ebe_cache, bi, dm, info, θu, const_cache, ll_local, b
        )
        # a coordinate held on a support edge by an outward slope (#525), or at a kink of the
        # random-effect density (#607), is at its mode
        coords = ebe_cache.edge ? Base.invokelatest(_edge_coords, dm, info, θu, b, ll_local) : nothing
        ebe_cache.edge && (g = Base.invokelatest(_re_kink_project, g, dm, info, θu, b, ll_local))
        ebe_cache.edge && (g = Base.invokelatest(_edge_hold_project, g, dm, info, θu, b, ll_local))
        H = _ebe_mode_hess(ebe_cache, bi, b)
        if H === nothing && maximum(abs, g) > tol && _ba_get(ebe_cache, bi, info) !== nothing
            H = _rare(_ebe_structured_hess)(ebe_cache, bi, dm, info, θu, b, const_cache, ll_local, hmode)
        end
        gn = _edge_projected_norm(_ebe_grad_scaled(g, H), coords)
        # a mode on a kink of a Laplace outcome is judged on its active set, with the held
        # edges as further constraints (#510)
        if gn > 0
            ks = coords === nothing ?
                _kink_detect!(ebe_cache, bi, dm, info, θu, b, const_cache, ll_local) :
                Base.invokelatest(_edge_kink_set, dm, info, θu, b, const_cache, ll_local, bi, ebe_cache, coords)
            kn = ks === nothing ? nothing :
                Base.invokelatest(_kink_stationarity_norm, dm, info, θu, b, const_cache, ll_local, ks)
            kn === nothing || (gn = kn)
        end
        norms[bi] = isfinite(gn) ? Float64(gn) : Inf
    end
    return norms
end

# ∂log f/∂b_j over max(1, sqrt(-H_jj)), H the Hessian of log f at the mode (#682): a collapsed
# random-effect scale has precision ~1e17, and its raw gradient is roundoff times that.
function _ebe_grad_scaled(g, H)
    (H isa AbstractMatrix{Float64} && size(H) == (length(g), length(g))) || return g
    return [g[j] / (isfinite(H[j, j]) && H[j, j] < -1 ? sqrt(-H[j, j]) : 1.0) for j in eachindex(g)]
end

# The Hessian the inner solve or the log-determinant cached at exactly b, else nothing.
function _ebe_mode_hess(ebe_cache, bi, b)
    hc = ebe_cache.hess_cache
    (hc === nothing || !hc.last_valid[bi]) && return nothing
    return hc.last_b[bi] == b ? hc.last_H[bi] : nothing
end

# The same for a structured batch (block_arrow.jl), whose inner solve stores no Hessian.
function _ebe_structured_hess(ebe_cache, bi, dm, info, θu, b, const_cache, ll_cache, hmode)
    return try
        -_mode_negH(ebe_cache, bi, dm, info, θu, b, const_cache, ll_cache, hmode, _safe_theta_ctx(dm, info, θu, ll_cache))
    catch err
        _is_numeric_error(err) || rethrow()
        nothing
    end
end

# Warn (never error) when the modes a fit returns miss the EBE gradient tolerance. Skipped
# for models without random effects and outside plain floating-point θ (never inside AD).
# NewtonInner also stops on a small step (x_abstol), which leaves gradients up to ~1e-7 on
# healthy fits; only a gradient two orders above the tolerance signals a bad mode (#471).
_ebe_grad_exceeds(norms, tol) = any(>(100 * tol), norms)

@once function _warn_ebe_grad_tol(
        ebe_cache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, grad_tol; label::AbstractString = "Fit", hmode = _ExactHess()
    )
    (eltype(θu) <: AbstractFloat && !isempty(batch_infos)) || return nothing
    tol = Float64(grad_tol)
    isfinite(tol) && tol > 0 || return nothing
    norms = _ebe_grad_norms(ebe_cache, dm, batch_infos, θu, const_cache, ll_cache; hmode = hmode, tol = 100 * tol)
    all(iszero, norms) && return nothing
    if _ebe_grad_exceeds(norms, tol)
        bounded = _bounded_support_res(dm, θu)
        # GHQuadrature centers batches with bounded REs in the transport reference space
        ghq = label == "GHQuadrature" && !isempty(bounded)
        bad = findall(>(100 * tol), norms)
        # laplace_power.jl does not expand at the mode
        llc = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
        power = label in ("Laplace", "FOCEI") && all(bad) do bi
            tctx = _safe_theta_ctx(dm, batch_infos[bi], θu, llc)
            _power_batch(dm, batch_infos[bi], θu, const_cache, llc, tctx) !== nothing
        end
        care = ghq ? "." : power ? "; the marginal likelihood of these batches does not depend on them." : "; treat the marginal-likelihood approximation with care."
        # the support edge is named only when a failing mode lies near it
        near = isempty(bounded) || power ? Symbol[] :
            _edge_near_res(ebe_cache, dm, batch_infos, θu, ll_cache, bad)
        hint = isempty(near) ? "" :
            " Random effect(s) $(join(near, ", ")) have bounded support: a mode on the support edge has a non-zero gradient there"
        if ghq
            isempty(hint) || (hint *= ".")
            hint *= " GHQuadrature places the nodes of batches with the bounded random effect(s) $(join(bounded, ", ")) in the transport reference space, where this mode is only a starting point, so for them only the returned empirical Bayes estimates are affected, not the marginal likelihood."
        elseif !isempty(hint)
            hint *= "; GHQuadrature or an unbounded reparameterisation (e.g. a Normal random effect on the log scale) avoids this."
        end
        @warn "$(label): the returned empirical Bayes estimates do not satisfy the EBE gradient tolerance for all batches$(care)$(hint)" max_grad = maximum(norms) grad_tol = tol
    end
    return nothing
end

@once function _compute_bstars(
        dm::DataModel,
        θu::ComponentArray,
        constants_re::NamedTuple,
        ll_cache,
        ebe::EBEOptions,
        rng::AbstractRNG;
        rescue::Union{Nothing, EBERescueOptions} = nothing,
        progress::Bool = false,
        progress_desc::AbstractString = "Final EBE",
        mcmc_candidates_by_batch::Union{Nothing, Vector} = nothing,
        active_batch_indices::Union{Nothing, AbstractVector{Int}} = nothing,
        ebe_cache = nothing, logs::Bool = false
    )
    ebe = _resolve_ebe_options(ebe, dm)
    rescue = _resolve_ebe_rescue_options(rescue, ebe.grad_tol, dm)
    # Simplex REs are solved in the ALR chart, with `logs` (Laplace and FOCEI) log-normal ones in
    # log b; modes are returned on the natural layout.
    _, nat_infos, const_cache = _build_re_batch_infos(dm, constants_re)
    batch_infos = _chart_batch_infos(dm, nat_infos; logs)
    charted = batch_infos !== nat_infos
    charted && mcmc_candidates_by_batch !== nothing && (
        mcmc_candidates_by_batch = [
            _chart_candidates(batch_infos[bi], mcmc_candidates_by_batch[bi])
                for bi in eachindex(batch_infos)
        ]
    )
    T = eltype(θu)
    n_batches = length(batch_infos)
    ebe_cache === nothing && (ebe_cache = _init_laplace_eval_cache(n_batches, T))
    ll_cache_local = ll_cache isa Vector ? ll_cache[1] : ll_cache
    ebe_serialization = ll_cache isa Vector ? SciMLBase.EnsembleThreads() :
        SciMLBase.EnsembleSerial()
    active_set = active_batch_indices === nothing ? nothing : Set(active_batch_indices)

    _batch_grad_norms() = _ebe_grad_norms(
        ebe_cache, dm, batch_infos, θu, const_cache, ll_cache_local, active_set
    )

    bstars = _laplace_get_bstar!(
        ebe_cache, dm, batch_infos, θu, const_cache, ll_cache;
        optimizer = ebe.optimizer,
        optim_kwargs = ebe.optim_kwargs,
        adtype = ebe.adtype,
        grad_tol = ebe.grad_tol,
        multistart = LaplaceMultistartOptions(
            ebe.multistart_n, ebe.multistart_k, ebe.grad_tol, ebe.max_rounds, ebe.sampling
        ),
        rng = rng,
        serialization = ebe_serialization,
        progress = progress,
        progress_desc = "$(progress_desc) (pass 1)",
        mcmc_candidates_by_batch = mcmc_candidates_by_batch,
        active_batches = active_set
    )

    if rescue !== nothing && rescue.enabled && n_batches > 0
        norms_before = _batch_grad_norms()
        rescue_tol = Float64(rescue.grad_tol)
        if any(>(rescue_tol), norms_before)
            bstars = _laplace_get_bstar!(
                ebe_cache, dm, batch_infos, θu, const_cache, ll_cache;
                optimizer = ebe.optimizer,
                optim_kwargs = ebe.optim_kwargs,
                adtype = ebe.adtype,
                grad_tol = ebe.grad_tol,
                theta_tol = -one(eltype(θu)),
                multistart = LaplaceMultistartOptions(
                    rescue.multistart_n, rescue.multistart_k,
                    rescue.grad_tol, rescue.max_rounds, rescue.sampling
                ),
                rng = rng,
                serialization = ebe_serialization,
                progress = progress,
                progress_desc = "$(progress_desc) (rescue)",
                active_batches = active_set
            )
            norms_after = _batch_grad_norms()
            if any(>(rescue_tol), norms_after)
                @warn "Final EBE rescue multistart did not satisfy the EBE gradient tolerance for all batches." max_grad_before = maximum(norms_before) max_grad_after = maximum(norms_after) grad_tol = rescue_tol multistart_n = rescue.multistart_n multistart_k = rescue.multistart_k max_rounds = rescue.max_rounds
            end
        end
    end

    _best_part_modes!(ebe_cache, dm, batch_infos, θu, const_cache, ll_cache, active_set)
    bstars = ebe_cache.bstar_cache.b_star
    charted && (
        bstars = [_natural_from_chart(batch_infos[bi], bstars[bi]) for bi in eachindex(batch_infos)]
    )
    return bstars, nat_infos
end

# Columns of a natural-layout candidate matrix on the chart layout `cinfo`.
function _chart_candidates(cinfo, M::AbstractMatrix)
    size(M, 2) == 0 && return M
    return reduce(hcat, [_chart_from_natural(cinfo, M[:, j]) for j in axes(M, 2)])
end

"""
    get_random_effects(dm::DataModel, res::FitResult; constants_re, flatten,
                       include_constants) -> NamedTuple
    get_random_effects(res::FitResult; constants_re, flatten, include_constants) -> NamedTuple

Return empirical Bayes (EB) random-effect estimates as a `NamedTuple` of `DataFrame`s,
one per random effect.

Supported methods: `Laplace`, `FOCEI`, `VEM`, `MCEM`, `SAEM`, `GHQuadrature`, and the
pooled methods (their plugged-in random effects). EB modes not stored with the fit
(`store_eb_modes = false`) are recomputed at the estimate.

# Keyword Arguments
- `constants_re::NamedTuple = NamedTuple()`: fix random effects at given values (natural scale).
- `flatten::Bool = true`: if `true`, expand vector random effects to individual columns.
- `include_constants::Bool = true`: if `true`, include constant random effects in the output.
"""
function get_random_effects(
        dm::DataModel,
        res::FitResult;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        flatten::Bool = true,
        include_constants::Bool = true
    )
    constants_re = _as_namedtuple(constants_re)
    constants_re = _res_constants_re(res, constants_re, dm)
    if get_result(res) isa FrequentistREResult || get_result(res) isa GHQuadratureResult
        return get_laplace_random_effects(
            dm, res; constants_re = constants_re, flatten = flatten,
            include_constants = include_constants
        )
    end
    if get_result(res) isa MCEMResult
        θu = get_params(res; scale = :untransformed)
        _, batch_infos, _ = _build_re_batch_infos(dm, constants_re)
        bstars = _stored_eb_modes(dm, res, batch_infos, constants_re)
        if bstars === nothing
            # Only the recompute path needs the fit kwargs and a likelihood cache
            # (an O(rows) build) — stored modes skip both.
            ode_args = _fit_kw(res, :ode_args, ())
            ode_kwargs = _fit_kw(res, :ode_kwargs, NamedTuple())
            serialization = _fit_kw(res, :serialization, EnsembleThreads())
            rng = _fit_rng_copy(res, _default_rng())
            ll_cache = build_ll_cache(
                dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
                serialization = serialization, force_saveat = true
            )
            ebe, rescue = _mcem_ebe_options(res)
            bstars, batch_infos = _compute_bstars(
                _sampling_dm(dm), θu, constants_re, ll_cache, ebe, rng; rescue = rescue
            )
        end
        return _re_dataframes_from_bstars(
            dm, batch_infos, bstars; constants_re = constants_re,
            flatten = flatten, include_constants = include_constants
        )
    end
    if get_result(res) isa SAEMResult
        θu = get_params(res; scale = :untransformed)
        constants_re_in = constants_re
        constants_re = _saem_anneal_constants_re(
            dm, θu, _saem_anneal_names(res), constants_re
        )
        _, batch_infos, _ = _build_re_batch_infos(dm, constants_re)
        bstars = _stored_eb_modes(dm, res, batch_infos, constants_re_in)
        if bstars === nothing
            # Only the recompute path needs the fit kwargs and a likelihood cache
            # (an O(rows) build) — stored modes skip both.
            ode_args = _fit_kw(res, :ode_args, ())
            ode_kwargs = _fit_kw(res, :ode_kwargs, NamedTuple())
            serialization = _fit_kw(res, :serialization, EnsembleThreads())
            rng = _fit_rng_copy(res, _default_rng())
            ll_cache = build_ll_cache(
                dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
                serialization = serialization, force_saveat = true
            )
            # When the result was loaded from disk, fall back to defaults from a vanilla SAEM().
            _saem_opts = get_method(res) isa _SavedFittingMethod ? SAEM().saem :
                get_method(res).saem
            ebe = EBEOptions(
                _saem_opts.ebe_optimizer,
                _saem_opts.ebe_optim_kwargs, _saem_opts.ebe_adtype,
                _saem_opts.ebe_grad_tol, _saem_opts.ebe_multistart_n, _saem_opts.ebe_multistart_k,
                _saem_opts.ebe_multistart_max_rounds, _saem_opts.ebe_multistart_sampling
            )
            bstars, batch_infos = _compute_bstars(
                _sampling_dm(dm), θu, constants_re, ll_cache, ebe, rng;
                rescue = _saem_opts.ebe_rescue
            )
        end
        return _re_dataframes_from_bstars(
            dm, batch_infos, bstars; constants_re = constants_re,
            flatten = flatten, include_constants = include_constants
        )
    end
    if get_result(res) isa PooledResult
        return _pooled_re_dataframes(dm, _pooled_eta_vec(dm, res); flatten = flatten)
    end
    if get_result(res) isa MCMCResult
        # posterior means over all post-warmup draws (#473)
        θu = get_params(res; scale = :untransformed)
        η_vec = _mcmc_random_effects_means(res, dm, constants_re, θu)
        out = _pooled_re_dataframes(dm, η_vec; flatten = flatten)
        include_constants && return out
        fixed = _chain_fixed_re(res, dm, constants_re)
        cols = get_re_groups(get_random(get_model(dm)))
        return NamedTuple{keys(out)}(
            map(keys(out)) do re
                df = out[re]
                haskey(fixed, re) ? df[[!haskey(fixed[re], l) for l in df[!, getfield(cols, re)]], :] : df
            end
        )
    end
    error("Random-effects access not supported for this method.")
end

function get_random_effects(
        res::FitResult;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        flatten::Bool = true,
        include_constants::Bool = true
    )
    constants_re = _as_namedtuple(constants_re)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call get_random_effects(dm, res) instead.")
    return get_random_effects(
        dm, res; constants_re = constants_re, flatten = flatten,
        include_constants = include_constants
    )
end

"""
    get_random_effects(res::FitResult, re::Symbol; kwargs...) -> Vector

    get_random_effects(dm::DataModel, res::FitResult, re::Symbol; kwargs...) -> Vector

Return the empirical Bayes estimates for a single random effect `re` as a plain vector.
For an effect grouped at the primary id the vector is ordered by individual index in
`dm`; for an effect grouped at any other level (e.g. `:SITE`) it holds one value per
level of that grouping column, in level order. With `include_constants = false`, levels
fixed through `constants_re` are left out.
"""
function get_random_effects(
        dm::DataModel, res::FitResult, re::Symbol;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        include_constants::Bool = true
    )
    group_col, levels, vals = _re_level_values(
        dm, res, re; constants_re = _as_namedtuple(constants_re),
        include_constants = include_constants
    )
    group_col == get_primary_id(dm) || return vals
    id_order = [_individual_id(dm, i) for i in 1:length(get_individuals(dm))]
    id_to_val = Dict(levels[i] => vals[i] for i in eachindex(levels))
    # Levels fixed through constants_re are absent with include_constants = false.
    return [id_to_val[id] for id in id_order if haskey(id_to_val, id)]
end

# Per-level EBEs of a scalar random effect at its OWN grouping level.
# Returns (grouping column, level values, EBE values).
function _re_level_values(
        dm::DataModel, res::FitResult, re::Symbol;
        constants_re::NamedTuple = NamedTuple(),
        include_constants::Bool = true
    )
    nt = get_random_effects(
        dm, res; constants_re = constants_re, flatten = true,
        include_constants = include_constants
    )
    haskey(nt, re) || error("Random effect :$(re) not found. Available: $(keys(nt)).")
    df = getfield(nt, re)
    group_col = getfield(get_re_groups(get_random(get_model(dm))), re)
    val_cols = [c for c in propertynames(df) if c != group_col]
    length(val_cols) == 1 ||
        error("Random effect :$(re) is multivariate ($(length(val_cols)) components); use get_random_effects(res) to access the full DataFrame.")
    return group_col, df[!, group_col], df[!, val_cols[1]]
end

# First individual carrying each level of random effect `re` (fallback: individual 1).
# Used to instantiate covariate-dependent RE distributions at non-primary levels.
function _re_level_representatives(dm::DataModel, re::Symbol, levels)
    inds = get_individuals(dm)
    pos = Dict{Any, Int}()
    for i in eachindex(inds)
        g = getfield(get_re_groups(inds[i]), re)
        for lvl in (g isa AbstractVector ? g : (g,))
            get!(pos, lvl, i)
        end
    end
    return [get(pos, lvl, 1) for lvl in levels]
end

function get_random_effects(
        res::FitResult, re::Symbol;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        include_constants::Bool = true
    )
    constants_re = _as_namedtuple(constants_re)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call get_random_effects(dm, res, re) instead.")
    return get_random_effects(
        dm, res, re; constants_re = constants_re, include_constants = include_constants
    )
end

"""
    get_random_effect_distribution(res::FitResult, re::Symbol; individual = 1) -> Distribution

Return the fitted population distribution of random effect `re` at the estimated
parameters, ``p(b \\mid \\hat\\theta)``: the distribution toward which the empirical
Bayes estimates from [`get_random_effects`](@ref) are shrunk.

When `re`'s distribution depends on constant covariates (e.g. an allometric mean),
`individual` (a 1-based index into the individuals of `dm`, matching the ordering of
`get_random_effects`) selects whose covariates instantiate it. The choice is
irrelevant for covariate-free effects.
"""
function get_random_effect_distribution(res::FitResult, re::Symbol; individual::Integer = 1)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; refit with include_data so the distribution can be rebuilt.")
    n = length(get_individuals(dm))
    1 <= individual <= n ||
        error("individual = $(individual) is out of range 1:$(n).")
    θ = get_params(res; scale = :untransformed)
    dists = build_re_dists(
        get_model(dm), θ, get_const_cov(get_individuals(dm)[individual])
    )
    haskey(dists, re) ||
        error("Random effect :$(re) not found. Available: $(keys(dists)).")
    return getproperty(dists, re)
end

# Stored EB modes, or `nothing` when the fit stores none or they do not belong to `dm`
# and `constants_re` (before SAEM annealing): a DataModel other than the fitted one (by
# content when the fit stores no DataModel), a `constants_re` other than the fit's, or
# another batch layout.
function _stored_eb_modes(
        dm::DataModel, res::FitResult, batch_infos, constants_re::NamedTuple, θ = nothing
    )
    bstars = get_eb_modes(get_result(res))
    bstars === nothing && return nothing
    # overridden parameters have other modes
    θ === nothing || θ == get_params(res; scale = :untransformed) || return nothing
    dm_fit = get_data_model(res)
    fp = _fit_kw(res, :data_fingerprint, nothing)
    if dm_fit === nothing
        (fp !== nothing && fp == _data_fingerprint(dm)) || return nothing
    else
        dm === dm_fit || return nothing
        # A DataModel attached by load_fit/compute_uq may hold other data (#553).
        (fp === nothing || fp == _data_fingerprint(dm)) || return nothing
    end
    _same_constants_re(dm, constants_re, _fit_kw(res, :constants_re, NamedTuple())) ||
        return nothing
    length(bstars) == length(batch_infos) || return nothing
    all(bi -> length(bstars[bi]) == get_n_b(batch_infos[bi]), eachindex(batch_infos)) ||
        return nothing
    return bstars
end

_same_constants_re(dm::DataModel, a, b) = a === b ||
    _normalize_constants_re(dm, _as_namedtuple(a); strict = false) ==
    _normalize_constants_re(dm, _as_namedtuple(b); strict = false)

# Content hash of the data, the DataModel options and the model of a fit, kept in the fit
# keywords when the fit does not store its DataModel, so the stored EB modes are reused only
# for the same likelihood. Options and model enter as strings, so the hash is session-stable.
function _data_fingerprint(dm::DataModel)
    df = get_df(dm)
    cfg = dm.config
    opts = (
        cfg.primary_id, cfg.time_col, cfg.evid_col, cfg.amt_col, cfg.rate_col, cfg.cmt_col,
        cfg.obs_cols, cfg.saveat_mode, cfg.t0 === nothing ? nothing : float(cfg.t0), cfg.weights_col, _lik_weights_col(dm),
    )
    # appended only when set, so that fingerprints of saved fits stay the same
    all(isnothing, (cfg.ss_col, cfg.ii_col, cfg.addl_col)) ||
        (opts = (opts..., cfg.ss_col, cfg.ii_col, cfg.addl_col))
    h = hash(string(opts), hash(_model_signature(get_model(dm))))
    corr = _re_corr(dm)
    corr === nothing || for re in sort!(collect(keys(corr)))
        h = _hash_elements(corr[re].K, _hash_elements(corr[re].levels, hash(re, h)))
    end
    h = hash(propertynames(df), h)
    for c in eachcol(df)
        h = _hash_elements(c, h)
    end
    for f in values(get_model_funs(get_model(dm)))     # the source does not show `scale_inputs`
        f isa _ScaledInputs && (h = hash(round.([f.center; f.scale]; sigdigits = 8), h))
    end
    return h
end

# ponytail: models that differ only in objects named in their source (a chain, a helper's
# captured value) share a signature.
function _model_signature(m::Model)
    src = get_source(m)
    src === nothing && return _nl_model_show_line(m)
    return string(map(_strip_linenums, src))
end

# Source without line numbers (also those of macro calls): a model defined elsewhere matches.
_strip_linenums(x) = x
_strip_linenums(::LineNumberNode) = nothing
_strip_linenums(ex::Expr) = Expr(ex.head, map(_strip_linenums, ex.args)...)

# Element-wise: `hash(::AbstractArray)` samples long arrays.
function _hash_elements(c, h::UInt)
    for x in c
        h = hash(x, h)
    end
    return h
end

@once _with_data_fingerprint(fit_kwargs::NamedTuple, dm::DataModel, store_data_model::Bool) =
    store_data_model ? fit_kwargs : merge(fit_kwargs, (; data_fingerprint = _data_fingerprint(dm)))

# EBE options of an MCEM fit; a fit loaded from disk keeps none, so use the defaults.
function _mcem_ebe_options(res::FitResult)
    m = get_method(res) isa _SavedFittingMethod ? MCEM() : get_method(res)
    return m.ebe, m.ebe_rescue
end

# EB modes of a FrequentistREResult / GHQuadratureResult: the stored ones (see
# `_stored_eb_modes`), else (a VEM fit with `store_eb_modes = false`, `build_fit_result`
# without `eb_modes`, or another `dm`) recomputed at θu with the EBE options of the
# method when it has them and the defaults otherwise (e.g. a fit loaded from disk), as
# MCEM/SAEM do for unstored modes.
function _laplace_type_bstars(
        dm::DataModel, res::FitResult, θu, constants_re::NamedTuple, ll_cache,
        rng::AbstractRNG, batch_infos
    )
    bstars = _stored_eb_modes(dm, res, batch_infos, constants_re, θu)
    bstars === nothing || return bstars
    return _laplace_type_modes_fit(dm, res, θu, constants_re, ll_cache, rng)
end

# FOCE (`FOCEI(interaction = false)`) defines its EB modes on the FOCE log-joint;
# `save_fit` keeps the flag as the fit keyword `foce`.
function _fit_is_foce(res::FitResult)
    m = get_method(res)
    m isa FOCEI && return !m.interaction
    return m isa _SavedFittingMethod && _fit_kw(res, :foce, false) === true
end

# A fit of the Laplace family (Laplace, FOCEI, a custom curvature), also after `load_fit`: its
# modes of log-normal random effects are those in log b.
_is_laplace_fit(res::FitResult) =
    get_result(res) isa FrequentistREResult && !_is_vem_fit(res) && !_is_bayesvem_fit(res)

# The fit's rng, copied so that recomputing neither depends on nor advances it. An rng
# without `copy` (e.g. `RandomDevice`) has no state to protect and is used as is.
function _fit_rng_copy(res::FitResult, rng)
    r = _fit_kw(res, :rng, rng)
    return applicable(copy, r) ? copy(r) : r
end

# Post-fit ODE settings: the caller's, else the fit's (#479).
_fit_ode_settings(res::FitResult, ode_args, ode_kwargs) = (
    _resolve_fit_kw(res, ode_args, :ode_args, ()),
    _as_namedtuple(_resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple())),
)

# The fitted method's EB modes: on the FOCE log-joint for a FOCE fit.
_laplace_type_modes_fit(dm::DataModel, res::FitResult, θu, constants_re::NamedTuple, ll_cache, rng::AbstractRNG) =
    _laplace_type_modes(dm, res, θu, constants_re, _with_foce(ll_cache, _fit_is_foce(res)), rng)

function _laplace_type_modes(dm::DataModel, res::FitResult, θu, constants_re::NamedTuple, ll_cache, rng::AbstractRNG)
    m = get_method(res)
    ebe = hasproperty(m, :ebe) && m.ebe isa EBEOptions ? m.ebe : _default_ebe_options()
    rescue = hasproperty(m, :ebe_rescue) && m.ebe_rescue isa EBERescueOptions ?
        m.ebe_rescue : nothing
    bstars, _ = _compute_bstars(
        dm, θu, constants_re, ll_cache, ebe, _fit_rng_copy(res, rng); rescue = rescue,
        logs = _is_laplace_fit(res)
    )
    return bstars
end

# Post-fit draws of the random effects ignore likelihood weights: for a weighted DataModel
# the Laplace-type modes are recomputed for the unweighted DataModel at θ̂ (VEM included,
# whose q was fitted to the weighted objective). The identity when unweighted.
_sampling_bstars(dm::DataModel{M, D, I, P, C, K, G, R, Nothing}, res, bstars, θu, constants_re, ll_cache, rng) where {M, D, I, P, C, K, G, R} = bstars
_sampling_bstars(dm::DataModel, res, bstars, θu, constants_re, ll_cache, rng) =
    _laplace_type_modes(_sampling_dm(dm), res, θu, constants_re, ll_cache, rng)

function _resolve_bstars_for_re(
        dm::DataModel, res::FitResult, constants_re::NamedTuple;
        θ = nothing, rng::AbstractRNG = _default_rng()
    )
    # The stored EB modes were computed with the fit's constants_re; the batch layout
    # must match them, so inherit it when the caller passed none.
    constants_re = _res_constants_re(res, constants_re, dm)
    if get_result(res) isa FrequentistREResult || get_result(res) isa GHQuadratureResult
        θu = θ === nothing ? get_params(res; scale = :untransformed) : θ
        ode_args = _fit_kw(res, :ode_args, ())
        ode_kwargs = _fit_kw(res, :ode_kwargs, NamedTuple())
        serialization = _fit_kw(res, :serialization, EnsembleThreads())
        ll_cache = build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true
        )
        _, batch_infos, const_cache = _build_re_batch_infos(dm, constants_re)
        bstars = _laplace_type_bstars(dm, res, θu, constants_re, ll_cache, rng, batch_infos)
        return bstars, batch_infos, θu, const_cache, ll_cache, constants_re
    end
    if get_result(res) isa MCEMResult
        θu = θ === nothing ? get_params(res; scale = :untransformed) : θ
        ode_args = _fit_kw(res, :ode_args, ())
        ode_kwargs = _fit_kw(res, :ode_kwargs, NamedTuple())
        serialization = _fit_kw(res, :serialization, EnsembleThreads())
        rng = _fit_rng_copy(res, rng)
        ll_cache = build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true
        )
        _, batch_infos, const_cache = _build_re_batch_infos(dm, constants_re)
        bstars = _stored_eb_modes(dm, res, batch_infos, constants_re, θu)
        if bstars === nothing
            ebe, rescue = _mcem_ebe_options(res)
            bstars, batch_infos = _compute_bstars(
                _sampling_dm(dm), θu, constants_re, ll_cache, ebe, rng; rescue = rescue
            )
        end
        return bstars, batch_infos, θu, const_cache, ll_cache, constants_re
    end
    if get_result(res) isa SAEMResult
        θu = θ === nothing ? get_params(res; scale = :untransformed) : θ
        constants_re_in = constants_re
        constants_re = _saem_anneal_constants_re(
            dm, θu, _saem_anneal_names(res), constants_re
        )
        ode_args = _fit_kw(res, :ode_args, ())
        ode_kwargs = _fit_kw(res, :ode_kwargs, NamedTuple())
        serialization = _fit_kw(res, :serialization, EnsembleThreads())
        rng = _fit_rng_copy(res, rng)
        ll_cache = build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true
        )
        _, batch_infos, const_cache = _build_re_batch_infos(dm, constants_re)
        bstars = _stored_eb_modes(dm, res, batch_infos, constants_re_in, θu)
        if bstars === nothing
            _saem_opts = get_method(res) isa _SavedFittingMethod ? SAEM().saem :
                get_method(res).saem
            ebe = EBEOptions(
                _saem_opts.ebe_optimizer,
                _saem_opts.ebe_optim_kwargs, _saem_opts.ebe_adtype,
                _saem_opts.ebe_grad_tol, _saem_opts.ebe_multistart_n, _saem_opts.ebe_multistart_k,
                _saem_opts.ebe_multistart_max_rounds, _saem_opts.ebe_multistart_sampling
            )
            bstars, batch_infos = _compute_bstars(
                _sampling_dm(dm), θu, constants_re, ll_cache, ebe, rng;
                rescue = _saem_opts.ebe_rescue
            )
        end
        return bstars, batch_infos, θu, const_cache, ll_cache, constants_re
    end
    error("Random-effects access not supported for this method.")
end

function _bstars_to_re_df(
        dm::DataModel, batch_infos, bstars_per_sample::Vector,
        constants_re::NamedTuple, flatten::Bool, include_constants::Bool
    )
    n_samples = length(bstars_per_sample)
    n_samples == 0 && return NamedTuple()
    sample_dfs = Vector{NamedTuple}(undef, n_samples)
    for s in 1:n_samples
        sample_dfs[s] = _re_dataframes_from_bstars(
            dm, batch_infos, bstars_per_sample[s];
            constants_re = constants_re,
            flatten = flatten,
            include_constants = include_constants
        )
    end
    isempty(sample_dfs[1]) && return NamedTuple()
    re_keys = keys(sample_dfs[1])
    out_pairs = Pair{Symbol, Any}[]
    for k in re_keys
        df_list = DataFrame[]
        for s in 1:n_samples
            df = copy(sample_dfs[s][k])
            insertcols!(df, 1, :sample => fill(s, nrow(df)))
            push!(df_list, df)
        end
        push!(out_pairs, k => vcat(df_list...))
    end
    return NamedTuple(out_pairs)
end

# Cholesky factor of the negative Hessian of the joint log-density of batch `bi` at its EB
# mode: the precision of the Laplace approximation of p(b | y, θu). As in the objective, the expected
# curvature for outcomes with a kink (Distributions.Laplace), whose Hessian lacks the data.
function _laplace_batch_chol(
        dm::DataModel, info, θu, bstar, const_cache, ll_cache_local, bi::Int, jitter::Real
    )
    hmode = _batch_hmode(ExactHessianCurvature(), dm, info, θu, bstar, const_cache, ll_cache_local)
    H = _build_hess_b(
        hmode, dm, info, θu, bstar, const_cache, ll_cache_local, nothing, bi; ctx = "sample_random_effects"
    )
    chol, _ = _laplace_cholesky_negH(
        H; jitter = jitter, max_tries = 8,
        growth = 10.0, adaptive = true,
        scale_factor = 1.0e-6
    )
    (chol === nothing || chol.info != 0) &&
        error(
        "Failed to compute conditional covariance for batch $bi: " *
            "negative Hessian is not positive definite even with jitter."
    )
    return chol
end

# Laplace-approximation path: bstars come from the EB modes, conditional
# covariance is (-H)^{-1}. Used for Laplace, GHQuadrature.
# Returns raw bstars_per_sample (Vector{Vector{Any}}) without the DataFrame conversion.
# Used directly by fit_cv for CV evaluation.
function _sample_laplace_bstars_raw(
        dm::DataModel, batch_infos, bstars, θu, const_cache,
        ll_cache_local;
        n_samples::Int, rng::AbstractRNG, jitter::Real = 1.0e-8, logs::Bool = false
    )
    n_batches = length(batch_infos)
    # Simplex REs: Gaussian approximation in the ALR chart, draws mapped back to the simplex;
    # with `logs` (Laplace and FOCEI) the same for log-normal REs in log b.
    cinfos = _chart_batch_infos(dm, batch_infos; logs)
    modes = [_chart_from_natural(cinfos[bi], bstars[bi]) for bi in 1:n_batches]
    chols = Vector{Any}(undef, n_batches)
    for (bi, info) in enumerate(cinfos)
        chols[bi] = get_n_b(info) == 0 ? nothing :
            _laplace_batch_chol(dm, info, θu, modes[bi], const_cache, ll_cache_local, bi, jitter)
    end
    θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
    segs = [
        get_n_b(cinfos[bi]) == 0 ? nothing :
            _bounded_re_segments(dm, batch_infos[bi], θ_re, ll_cache_local)
            for bi in 1:n_batches
    ]
    bstars_per_sample = Vector{Vector{Any}}(undef, n_samples)
    for s in 1:n_samples
        sampled = Vector{Any}(undef, n_batches)
        for bi in 1:n_batches
            info = cinfos[bi]
            b0 = modes[bi]
            if get_n_b(info) == 0
                sampled[bi] = bstars[bi]
                continue
            end
            sampled[bi] = _laplace_draw_in_support(rng, info, b0, chols[bi], segs[bi])
        end
        bstars_per_sample[s] = sampled
    end
    return bstars_per_sample
end

const _MAX_SUPPORT_REDRAWS = 100

# One draw of the Gaussian Laplace approximation, restricted to the support of bounded REs
# (#574): the whole batch vector is redrawn, so batches of unbounded REs keep their stream.
function _laplace_draw_in_support(rng::AbstractRNG, cinfo, b0, chol, segs)
    b = _natural_from_chart(cinfo, b0 .+ (chol.U \ randn(rng, eltype(b0), length(b0))))
    tries = 1
    while (bad = _re_support_violation(segs, b)) !== nothing
        if tries >= _MAX_SUPPORT_REDRAWS
            @warn "$(_MAX_SUPPORT_REDRAWS) Laplace draws in a row left the support of random effect $(bad); keeping the last draw." maxlog = 1
            break
        end
        b = _natural_from_chart(cinfo, b0 .+ (chol.U \ randn(rng, eltype(b0), length(b0))))
        tries += 1
    end
    return b
end

# (re, distribution, natural range) of the batch levels whose support is not all of ℝ^d.
# Simplex REs are skipped: the Laplace path draws them in their chart.
function _bounded_re_segments(dm::DataModel, info, θ_re, ll_cache)
    dists = _batch_re_dists(dm, info, θ_re, ll_cache)
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    out = Tuple{Symbol, Any, UnitRange{Int}}[]
    for (ri, re) in enumerate(re_names)
        rinfo = get_re_info(info)[ri]
        for li in eachindex(get_levels(get_re_map(rinfo)))
            d = getproperty(dists[ri][li], re)
            d isa Union{Normal, MvNormal, Dirichlet, MvLogitNormal} && continue
            push!(out, (re, d, get_ranges(rinfo)[li]))
        end
    end
    return isempty(out) ? nothing : out
end

_re_support_violation(::Nothing, b) = nothing
function _re_support_violation(segs, b)
    for (re, d, r) in segs
        v = d isa UnivariateDistribution ? b[first(r)] : b[r]
        ok = try
            insupport(d, v)
        catch err
            err isa MethodError ? true : rethrow()
        end
        ok || return re
    end
    return nothing
end

function _sample_re_laplace_path(
        dm::DataModel, res::FitResult, constants_re::NamedTuple,
        bstars, batch_infos, θu, const_cache, ll_cache;
        n_samples::Int, rng::AbstractRNG, flatten::Bool,
        include_constants::Bool, jitter::Real
    )
    ll_cache_local = ll_cache isa Vector ? ll_cache[1] : ll_cache
    bstars_per_sample = _sample_laplace_bstars_raw(
        dm, batch_infos, bstars, θu, const_cache,
        ll_cache_local;
        n_samples = n_samples, rng = rng, jitter = jitter, logs = _is_laplace_fit(res)
    )
    return _bstars_to_re_df(
        dm, batch_infos, bstars_per_sample,
        constants_re, flatten, include_constants
    )
end

# A VEM fit, also after `load_fit` (whose method is a `_SavedFittingMethod`): the fitted
# variational distributions live in the result notes.
function _is_vem_fit(res::FitResult)
    r = get_result(res)
    return r isa FrequentistREResult && r.notes isa NamedTuple &&
        haskey(r.notes, :variational_params)
end

# Whether `dm` holds the data of the fit: the same object or the same content.
function _is_fitted_data(dm::DataModel, res::FitResult)
    fp = _fit_kw(res, :data_fingerprint, nothing)
    fp === nothing || return fp == _data_fingerprint(dm)
    dm_fit = get_data_model(res)
    return dm === dm_fit || (dm_fit !== nothing && _data_fingerprint(dm) == _data_fingerprint(dm_fit))
end

# A VEM fit whose variational q belong to `dm` and `constants_re`: they hold for the data and
# constants of the fit only (`reestimate_ebes` with others takes them out of the notes).
_has_fitted_q(dm::DataModel, res::FitResult, constants_re::NamedTuple) =
    _is_vem_fit(res) && get_notes(res).variational_params !== nothing && _is_fitted_data(dm, res) &&
    _same_constants_re(dm, constants_re, _fit_kw(res, :constants_re, NamedTuple()))

# VEM path: draws from the fitted variational q of each batch, b = mean + scale ξ in the
# centered space of Gaussian REs and through the prior transport otherwise. Batches of
# weight zero do not enter the VEM objective, so their q is the unfitted start; they are
# drawn from the Laplace approximation at θ̂ instead (as for a Laplace fit).
function _sample_vem_bstars_raw(
        dm::DataModel, batch_infos, bstars, θu, const_cache, ll_cache_local,
        res::FitResult; n_samples::Int, rng::AbstractRNG, jitter::Real = 1.0e-8
    )
    notes = get_result(res).notes
    keep = notes.variational_batches
    keep == findall(info -> get_n_b(info) > 0, batch_infos) &&
        all(length(notes.variational_params[k].mean) == get_n_b(batch_infos[bi]) for (k, bi) in enumerate(keep)) ||
        error("The batch layout differs from the VEM fit; sample with the fit's constants_re.")
    qs = Vector{Any}(nothing, length(batch_infos))
    chols = Vector{Any}(nothing, length(batch_infos))
    segs = Vector{Any}(nothing, length(batch_infos))
    for (k, bi) in enumerate(keep)
        if iszero(_batch_weight(dm, get_inds(batch_infos[bi])))
            chols[bi] = _laplace_batch_chol(
                dm, batch_infos[bi], θu, bstars[bi], const_cache, ll_cache_local, bi, jitter
            )
            segs[bi] = _bounded_re_segments(
                dm, batch_infos[bi], _symmetrize_psd_params(θu, get_fixed(get_model(dm))), ll_cache_local
            )
            continue
        end
        base = build_re_measure_from_batch(batch_infos[bi], θu, const_cache, dm, ll_cache_local)
        qs[bi] = (notes.variational_params[k], base)
    end
    bstars_per_sample = Vector{Vector{Any}}(undef, n_samples)
    for s in 1:n_samples
        sampled = Vector{Any}(undef, length(batch_infos))
        for bi in eachindex(batch_infos)
            if chols[bi] !== nothing
                sampled[bi] = _laplace_draw_in_support(rng, batch_infos[bi], bstars[bi], chols[bi], segs[bi])
                continue
            elseif qs[bi] === nothing
                sampled[bi] = bstars[bi]
                continue
            end
            q, base = qs[bi]
            v = q.mean .+ q.scale * randn(rng, length(q.mean))
            sampled[bi] = q.space === :natural ? v : transform(base, v)
        end
        bstars_per_sample[s] = sampled
    end
    return bstars_per_sample
end

# MCMC path: draw n_samples from the exact conditional p(b | y, θ̂) using
# the same MCMC kernel that drives the E-step (Turing sampler for MCEM,
# SaemixMH or Turing for SAEM). One call of the sampler per batch runs the whole chain:
# a call without warm start begins at a prior draw, and the first state that a Turing
# sampler returns is its start, so in both cases n_adapt states are discarded.
# Returns raw bstars_per_sample (Vector{Vector{Any}}) without the DataFrame conversion.
# Used directly by fit_cv for CV evaluation.
function _sample_mcmc_bstars_raw(
        dm::DataModel, batch_infos, bstars, θu, const_cache,
        ll_cache_local, re_names, sampler, base_turing_kwargs;
        n_samples::Int, n_adapt::Int, rng::AbstractRNG,
        warm_start::Bool
    )
    n_batches = length(batch_infos)
    native = sampler isa Union{SaemixMH, AdaptiveNoLimitsMH}
    burn = !native ? max(n_adapt, 1) : warm_start ? 0 : n_adapt
    tkwargs = merge(
        (progress = false, verbose = false), base_turing_kwargs,
        (n_samples = burn + n_samples, n_adapt = n_adapt)
    )
    batch_rngs = _spawn_child_rngs(rng, n_batches)
    bstars_per_sample = [Vector{Any}(undef, n_batches) for _ in 1:n_samples]
    for (bi, info) in enumerate(batch_infos)
        if get_n_b(info) == 0
            foreach(sampled -> sampled[bi] = bstars[bi], bstars_per_sample)
            continue
        end
        # Every sampler takes a flat b as its start (the Turing ext converts it); a
        # NamedTuple start is ignored by the native samplers, which then draw from the prior.
        samples_mat, _, lastb = _mcem_sample_batch(
            _sampling_dm(dm), info, θu, const_cache, ll_cache_local, sampler, tkwargs,
            batch_rngs[bi], re_names, warm_start,
            warm_start ? Vector{Float64}(bstars[bi]) : nothing
        )
        m = size(samples_mat, 2)     # states of zero prior density are left out
        for s in 1:n_samples
            bstars_per_sample[s][bi] = m == 0 ? copy(lastb) : samples_mat[:, max(m - n_samples + s, 1)]
        end
    end
    return bstars_per_sample
end

# Draw n_samples from the conditional posterior of the random effects for every
# batch, dispatching on the fit type: Laplace/GHQuadrature use the Gaussian Laplace
# approximation, VEM its fitted variational q, MCEM/SAEM reuse the E-step MCMC kernel. Used by fit_cv's
# :conditional CV path.
function _sample_conditional_bstars(
        dm::DataModel, batch_infos, bstars, θu, const_cache,
        ll_cache, res::FitResult, n_samples::Int, rng::AbstractRNG;
        constants_re::NamedTuple = _res_constants_re(res, NamedTuple(), dm)
    )
    lcl = ll_cache isa Vector ? ll_cache[1] : ll_cache
    if get_likelihood_weights(dm) === nothing && _has_fitted_q(dm, res, constants_re)
        return _sample_vem_bstars_raw(
            dm, batch_infos, bstars, θu, const_cache, lcl, res;
            n_samples = n_samples, rng = rng
        )
    elseif get_result(res) isa FrequentistREResult || get_result(res) isa GHQuadratureResult
        return _sample_laplace_bstars_raw(
            _sampling_dm(dm), batch_infos,
            _sampling_bstars(dm, res, bstars, θu, constants_re, ll_cache, rng),
            θu, const_cache, lcl; n_samples = n_samples, rng = rng, logs = _is_laplace_fit(res)
        )
    elseif get_result(res) isa MCEMResult || get_result(res) isa SAEMResult
        method_sampler, method_tkwargs = if get_result(res) isa MCEMResult
            es = _mcmc_e_step(get_method(res).e_step)
            es === nothing ? (SaemixMH(), NamedTuple()) : (es.sampler, es.turing_kwargs)
        else
            (get_method(res).saem.sampler, get_method(res).saem.turing_kwargs)
        end
        return _sample_mcmc_bstars_raw(
            dm, batch_infos, bstars, θu, const_cache, lcl,
            get_re_names(get_random(get_model(dm))), method_sampler, method_tkwargs;
            n_samples = n_samples, n_adapt = 200, rng = rng, warm_start = true
        )
    end
    return error(
        "Conditional random-effect sampling requires Laplace, GHQuadrature, VEM, " *
            "MCEM, or SAEM; got $(typeof(get_result(res)))."
    )
end

function _sample_re_mcmc_path(
        dm::DataModel, res::FitResult, constants_re::NamedTuple,
        bstars, batch_infos, θu, const_cache, ll_cache,
        sampler, base_turing_kwargs;
        n_samples::Int, n_adapt::Int, rng::AbstractRNG,
        warm_start::Bool, flatten::Bool, include_constants::Bool
    )
    ll_cache_local = ll_cache isa Vector ? ll_cache[1] : ll_cache
    re_names = get_re_names(get_random(get_model(dm)))
    bstars_per_sample = _sample_mcmc_bstars_raw(
        dm, batch_infos, bstars, θu, const_cache,
        ll_cache_local, re_names, sampler,
        base_turing_kwargs;
        n_samples = n_samples, n_adapt = n_adapt,
        rng = rng, warm_start = warm_start
    )
    return _bstars_to_re_df(
        dm, batch_infos, bstars_per_sample,
        constants_re, flatten, include_constants
    )
end

"""
    sample_random_effects(dm::DataModel, res::FitResult; n_samples, rng,
                          constants_re, flatten, include_constants,
                          jitter, n_adapt, warm_start) -> NamedTuple
    sample_random_effects(res::FitResult; ...) -> NamedTuple

Draw samples from the conditional posterior of the random effects
``p(b_i \\mid y_i, \\hat{\\theta})`` for each individual.

The sampling mechanism matches the one the fitting method itself uses for the
conditional distribution, so the draws are consistent with the E-step:

- `Laplace`, `FOCEI`, `GHQuadrature`: Gaussian Laplace
  approximation centered at the EBE mode ``b^\\star`` with covariance
  ``(-H)^{-1}``, where ``H`` is the Hessian of the joint log-density at ``b^\\star``,
  restricted to the support of bounded random effects (e.g. `Gamma`, `Beta`): a batch
  draw outside it is redrawn, up to 100 times, after which the last draw is kept with a
  warning. Simplex random effects are drawn in their additive log-ratio chart. After
  `Laplace` and `FOCEI` fits `LogNormal` and `MvLogNormal` random effects are drawn on the
  log scale; after a `GHQuadrature` fit they count as bounded. With a `Distributions.Laplace`
  outcome the expected (Fisher) curvature takes the place of ``-H``.
- `VEM`: draws from the fitted variational distribution ``q_i`` of each batch
  (`get_result(res).notes.variational_params`), also for a fit loaded with
  [`load_fit`](@ref). For a [`PlanarFlowFamily`](@ref) only the moment-matched Gaussian
  of ``q_i`` is stored, and the draws come from it. Batches of weight zero (DataModel
  weights) do not enter the VEM objective; they are drawn from the Laplace approximation
  at ``\\hat{\\theta}``. So are all batches when `dm` holds other data than the fit or
  `constants_re` differs from the fit's, because ``q_i`` belongs to the fitted data.
- `MCEM`, `SAEM`: MCMC samples drawn from the exact conditional with the same
  sampler used in the E-step (Turing sampler for MCEM, `SaemixMH` or Turing
  sampler for SAEM), one chain per batch, seeded at the EBE mode. The draws are its successive
  states: one sweep for `SaemixMH`, a single Metropolis-within-Gibbs update for
  `AdaptiveNoLimitsMH`, one transition for a Turing sampler (so consecutive draws of
  `AdaptiveNoLimitsMH` and `Turing.MH` are strongly autocorrelated).

The draws ignore `likelihood_weights` (see [`get_likelihood_weights`](@ref)): with them,
`Laplace`/`GHQuadrature`/`VEM` fits draw from the Laplace approximation of the unweighted
conditional posterior at ``\\hat{\\theta}``, whose mode is recomputed.

For batched random effects (e.g. blockwise MCEM/SAEM), the batch is sampled
jointly and split per individual.

# Keyword Arguments
- `n_samples::Int = 100`: number of conditional posterior draws per individual.
- `rng::AbstractRNG = Random.default_rng()`: random source for the draws.
- `constants_re::NamedTuple = NamedTuple()`: fix random effects at given values.
- `flatten::Bool = true`: expand vector random effects to individual columns.
- `include_constants::Bool = true`: include constant random effects in the output.
- `jitter::Real = 1e-8`: initial Cholesky jitter (Laplace approximation only).
- `n_adapt::Int = 200`: burn-in steps discarded before the first draw, with a Turing sampler
  or with `warm_start = false`; for `NUTS` also the number of adaptation steps (MCMC path only).
- `warm_start::Bool = true`: seed the MCMC chain at the EB mode instead of a draw from the
  random-effect distribution (MCMC path only).
- `sampler = nothing`: override the MCMC sampler used for MCEM/SAEM. Defaults to
  the sampler stored on the fit method, or to `SaemixMH()` when the result was
  loaded from disk (where the original sampler is not serialized).
- `turing_kwargs::NamedTuple = NamedTuple()`: extra kwargs passed through to the
  MCMC sampler. Merged on top of the method's stored `turing_kwargs` when those
  are available.

The returned `NamedTuple` mirrors [`get_random_effects`](@ref), with one extra
leading `:sample` integer column (1..`n_samples`) so each individual appears
`n_samples` times per `DataFrame`.
"""
function sample_random_effects(
        dm::DataModel,
        res::FitResult;
        n_samples::Int = 100,
        rng::AbstractRNG = Random.default_rng(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        flatten::Bool = true,
        include_constants::Bool = true,
        jitter::Real = 1.0e-8,
        n_adapt::Int = 200,
        warm_start::Bool = true,
        sampler = nothing,
        turing_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    _check_re_correlation(dm, "sample_random_effects")
    constants_re = _as_namedtuple(constants_re)
    turing_kwargs = _as_namedtuple(turing_kwargs)
    n_samples >= 1 || error("n_samples must be >= 1.")
    constants_re = _res_constants_re(res, constants_re, dm)

    bstars, batch_infos, θu, const_cache, ll_cache, constants_re = _resolve_bstars_for_re(
        dm, res, constants_re
    )
    isempty(batch_infos) && return NamedTuple()

    if get_likelihood_weights(dm) === nothing && _has_fitted_q(dm, res, constants_re)
        raw = _sample_vem_bstars_raw(
            dm, batch_infos, bstars, θu, const_cache,
            ll_cache isa Vector ? ll_cache[1] : ll_cache, res;
            n_samples = n_samples, rng = rng, jitter = jitter
        )
        return _bstars_to_re_df(dm, batch_infos, raw, constants_re, flatten, include_constants)
    end
    if get_result(res) isa FrequentistREResult || get_result(res) isa GHQuadratureResult
        return _sample_re_laplace_path(
            _sampling_dm(dm), res, constants_re,
            _sampling_bstars(dm, res, bstars, θu, constants_re, ll_cache, rng),
            batch_infos, θu, const_cache, ll_cache;
            n_samples = n_samples, rng = rng,
            flatten = flatten,
            include_constants = include_constants,
            jitter = jitter
        )
    end

    # MCMC path for MCEM / SAEM. Prefer the sampler stored on the method;
    # fall back to SaemixMH() when the result was loaded from disk or the
    # method has no usable MCMC sampler (e.g. pure-IS MCEM).
    method_sampler, method_tkwargs = if get_method(res) isa _SavedFittingMethod
        (nothing, NamedTuple())
    elseif get_result(res) isa MCEMResult
        es = _mcmc_e_step(get_method(res).e_step)
        es === nothing ? (nothing, NamedTuple()) : (es.sampler, es.turing_kwargs)
    elseif get_result(res) isa SAEMResult
        (get_method(res).saem.sampler, get_method(res).saem.turing_kwargs)
    else
        error("Random-effects sampling not supported for this method.")
    end

    final_sampler = sampler !== nothing ? sampler :
        (method_sampler !== nothing ? method_sampler : SaemixMH())
    base_tkwargs = merge(method_tkwargs, turing_kwargs)

    return _sample_re_mcmc_path(
        dm, res, constants_re,
        bstars, batch_infos, θu, const_cache, ll_cache,
        final_sampler, base_tkwargs;
        n_samples = n_samples, n_adapt = n_adapt, rng = rng,
        warm_start = warm_start, flatten = flatten,
        include_constants = include_constants
    )
end

function sample_random_effects(
        res::FitResult;
        n_samples::Int = 100,
        rng::AbstractRNG = Random.default_rng(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        flatten::Bool = true,
        include_constants::Bool = true,
        jitter::Real = 1.0e-8,
        n_adapt::Int = 200,
        warm_start::Bool = true,
        sampler = nothing,
        turing_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    constants_re = _as_namedtuple(constants_re)
    turing_kwargs = _as_namedtuple(turing_kwargs)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call sample_random_effects(dm, res) instead.")
    return sample_random_effects(
        dm, res; n_samples = n_samples, rng = rng,
        constants_re = constants_re, flatten = flatten,
        include_constants = include_constants,
        jitter = jitter, n_adapt = n_adapt, warm_start = warm_start,
        sampler = sampler, turing_kwargs = turing_kwargs
    )
end

"""
    reestimate_ebes(dm::DataModel, res::FitResult; kwargs...) -> FitResult
    reestimate_ebes(res::FitResult; kwargs...) -> FitResult

Re-estimate empirical Bayes estimates (EBEs) from a fitted model, ignoring any EBEs
stored in the result. Returns a new `FitResult` with `eb_modes` replaced by the
freshly-optimized modes. Use `get_random_effects` on the returned result to obtain the
corresponding `NamedTuple` of `DataFrame`s.

Supported methods: `Laplace`, `FOCEI`, `VEM`, `MCEM`, `SAEM`.

# Keyword Arguments
- `ebe_optimizer`: inner optimizer for EBE mode-finding (default: `LBFGS` with backtracking).
- `ebe_optim_kwargs::NamedTuple`: extra kwargs forwarded to `Optimization.solve`.
- `ebe_adtype`: automatic differentiation type (default: `AutoForwardDiff()`).
- `ebe_grad_tol`: gradient convergence tolerance (default: `:auto`).
- `ebe_multistart_n::Int`: number of multistart candidates (default: `50`).
- `ebe_multistart_k::Int`: number of best-ranked candidate starts refined by a local solve
  (default: `1`).
- `ebe_multistart_max_rounds::Int`: maximum multistart refinement rounds (default: `5`).
- `ebe_multistart_sampling::Symbol`: candidate sampling strategy — `:lhs`, `:random`, or `:mcmc`
  (default: `:lhs`). With `:mcmc`, `ebe_multistart_n` conditional posterior samples are drawn
  via MCMC and used as starting points; `ebe_mcmc_sampler` and `ebe_mcmc_n_adapt` control
  the sampler and burn-in length.
- `ebe_mcmc_sampler`: MCMC sampler for conditional posterior sampling (default: `SaemixMH()`).
  Only used when `ebe_multistart_sampling=:mcmc`.
- `ebe_mcmc_n_adapt::Int`: number of MCMC burn-in steps before collecting candidates
  (default: `50`). Only used when `ebe_multistart_sampling=:mcmc`.
- `ebe_rescue_on_high_grad::Bool`: run a rescue pass (LHS) when any EBE mode has a high
  gradient norm (default: `false`).
- `ebe_rescue_multistart_n::Int`: multistart candidates for the rescue pass (default: `128`).
- `ebe_rescue_multistart_k::Int`: number of best-ranked candidate starts refined in the rescue
  pass (default: `32`).
- `ebe_rescue_max_rounds::Int`: refinement rounds for rescue (default: `8`).
- `ebe_rescue_grad_tol`: gradient tolerance for the rescue pass (default: matches `ebe_grad_tol`).
- `ebe_rescue_multistart_sampling::Symbol`: sampling for rescue (default: `:lhs`).
- `constants_re::NamedTuple`: fix specific RE levels at given values (natural scale). The
  returned result carries them in place of the fit's: accessors, `predict` and
  [`get_marginal_likelihood`](@ref) then use them at the unchanged parameter estimates.
  Take standard errors from the original fit.
- `individuals`: `nothing` (all) or a vector of primary IDs. When provided, only batches
  containing at least one listed individual are re-optimized; co-batch individuals are
  always re-optimized. The remaining batches retain the `eb_modes` already stored in
  `res` when `dm` is the fit's own stored DataModel, and fall back to the population
  value (RE prior mean) on any other `dm`, where the stored modes have no positional
  meaning. With `constants_re` other than the fit's, the stored modes hold for no batch of
  this DataModel, and all are re-optimized.
- `ode_args::Tuple`, `ode_kwargs::NamedTuple`: forwarded to the ODE solver (default: the
  fit's).
- `rng::AbstractRNG`: random number generator.
- `progress::Bool`: show progress bar (default: `false`).
"""
function reestimate_ebes(
        dm::DataModel,
        res::FitResult;
        ebe_optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        ebe_optim_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ebe_adtype = Optimization.AutoForwardDiff(),
        ebe_grad_tol = :auto,
        ebe_multistart_n::Int = 50,
        ebe_multistart_k::Int = 1,
        ebe_multistart_max_rounds::Int = 5,
        ebe_multistart_sampling::Union{Symbol, AbstractString} = :lhs,
        ebe_mcmc_sampler = SaemixMH(),
        ebe_mcmc_n_adapt::Int = 50,
        ebe_rescue_on_high_grad::Bool = false,
        ebe_rescue_multistart_n::Int = 128,
        ebe_rescue_multistart_k::Int = 32,
        ebe_rescue_max_rounds::Int = 8,
        ebe_rescue_grad_tol = ebe_grad_tol,
        ebe_rescue_multistart_sampling::Union{Symbol, AbstractString} = :lhs,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        individuals = nothing,
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        rng::AbstractRNG = _default_rng(),
        progress::Bool = false
    )
    ebe_optim_kwargs = _as_namedtuple(ebe_optim_kwargs)
    constants_re = _as_namedtuple(constants_re)
    ode_args, ode_kwargs = _fit_ode_settings(res, ode_args, ode_kwargs)
    supported = get_result(res) isa FrequentistREResult ||
        get_result(res) isa MCEMResult || get_result(res) isa SAEMResult
    supported || error("reestimate_ebes is not supported for this fitting method.")
    ebe_multistart_sampling = _as_symbol(ebe_multistart_sampling)
    ebe_multistart_sampling in (:lhs, :random, :mcmc) ||
        error("reestimate_ebes: ebe_multistart_sampling must be :lhs, :random or :mcmc, got :$(ebe_multistart_sampling).")
    sampling_sym = ebe_multistart_sampling == :mcmc ? :lhs : ebe_multistart_sampling
    ebe = EBEOptions(
        ebe_optimizer, ebe_optim_kwargs, ebe_adtype, ebe_grad_tol,
        ebe_multistart_n, ebe_multistart_k, ebe_multistart_max_rounds,
        sampling_sym
    )
    ebe_rescue = EBERescueOptions(
        ebe_rescue_on_high_grad, ebe_rescue_multistart_n,
        ebe_rescue_multistart_k, ebe_rescue_max_rounds,
        ebe_rescue_grad_tol, ebe_rescue_multistart_sampling
    )
    θu = get_params(res; scale = :untransformed)
    constants_re_in = _normalize_constants_re(dm, _res_constants_re(res, constants_re, dm))
    # the stored modes of the other batches hold for the constants of the fit
    same_constants = _same_constants_re(dm, constants_re_in, _fit_kw(res, :constants_re, NamedTuple()))
    !same_constants && dm === get_data_model(res) && (individuals = nothing)
    constants_re = get_result(res) isa SAEMResult ?
        _saem_anneal_constants_re(dm, θu, _saem_anneal_names(res), constants_re_in) : constants_re_in
    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs, force_saveat = true
    )
    # Compute batch structure once; derive active batch set if individuals are specified.
    _, batch_infos_pre, const_cache_pre = _build_re_batch_infos(dm, constants_re)
    active_batch_indices = if individuals !== nothing
        ind_indices = Set(_cdll_id_to_index(dm, id) for id in individuals)
        findall(
            bi -> any(i ∈ ind_indices for i in get_inds(batch_infos_pre[bi])),
            eachindex(batch_infos_pre)
        )
    else
        nothing
    end
    mcmc_candidates = nothing
    if ebe_multistart_sampling == :mcmc
        mcmc_candidates = _compute_mcmc_candidates(
            dm, batch_infos_pre, const_cache_pre, θu,
            ll_cache, ebe_mcmc_sampler,
            ebe_multistart_n, ebe_mcmc_n_adapt, rng,
            active_batch_indices
        )
    end
    # SAEM/MCEM report the modes of the unweighted conditional posterior
    bstars, batch_infos = _compute_bstars(
        get_result(res) isa Union{MCEMResult, SAEMResult} ? _sampling_dm(dm) : dm,
        θu, constants_re, _with_foce(ll_cache, _fit_is_foce(res)), ebe, rng;
        rescue = ebe_rescue, progress = progress,
        mcmc_candidates_by_batch = mcmc_candidates,
        active_batch_indices = active_batch_indices, logs = _is_laplace_fit(res)
    )
    new_eb_modes = if individuals !== nothing
        existing = get_eb_modes(get_result(res))
        active_set = Set(active_batch_indices)
        # The stored-mode merge is positional, so it is only valid on the very
        # DataModel the fit stored; on any other dm the training modes would leak
        # into whichever individuals happen to occupy the same batch slot (#146).
        if dm === get_data_model(res) && existing !== nothing &&
                length(existing) == length(bstars)
            merged = copy(existing)
            for bi in active_set
                merged[bi] = bstars[bi]
            end
            merged
        else
            # Unrequested batches were skipped by _compute_bstars (empty b);
            # give them the population default (RE prior mean) instead.
            ll_cache_local = ll_cache isa Vector ? ll_cache[1] : ll_cache
            for bi in eachindex(bstars)
                bi ∈ active_set && continue
                bstars[bi] = _re_b_in_support!(
                    _laplace_default_b0(
                        dm, batch_infos[bi], θu, const_cache_pre, ll_cache_local
                    ),
                    dm, batch_infos[bi], θu, ll_cache_local
                )
            end
            bstars
        end
    else
        bstars
    end
    result = _with_eb_modes(get_result(res), new_eb_modes)
    _is_vem_fit(res) && !_has_fitted_q(dm, res, constants_re_in) &&
        (result = _with_result(result; notes = merge(result.notes, (; variational_params = nothing))))
    # The new modes belong to `dm` and the constants; a stored fingerprint and the fit keyword
    # must describe them, or `_stored_eb_modes` drops the modes.
    fkw = get_fit_kwargs(res)
    fkw isa NamedTuple && haskey(fkw, :data_fingerprint) &&
        (fkw = merge(fkw, (; data_fingerprint = _data_fingerprint(dm))))
    same_constants || (fkw = merge(NamedTuple(fkw), (; constants_re = constants_re_in)))
    return FitResult(
        get_method(res), result, get_summary(res), get_diagnostics(res), dm,
        get_fit_args(res), fkw
    )
end

function reestimate_ebes(res::FitResult; kwargs...)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call reestimate_ebes(dm, res) instead.")
    return reestimate_ebes(dm, res; kwargs...)
end

"""
    get_loglikelihood(dm::DataModel, res::FitResult; constants_re, ode_args,
                      ode_kwargs, serialization) -> Real
    get_loglikelihood(res::FitResult; constants_re, ode_args, ode_kwargs,
                      serialization) -> Real

Compute the log-likelihood at the estimated parameter values. What it measures
depends on the method:

- MLE/MAP (no random effects): the log-likelihood `log p(y | θ̂)`.
- Laplace/FOCEI/VEM/SAEM/MCEM/Pooled: the *conditional* log-likelihood
  `log p(y | η̂, θ̂)` at the EB modes (or pooled random effects), without the
  random-effect prior term. The EB modes are recomputed when the fit was run with
  `store_eb_modes = false`.
- GHQuadrature: the sparse-grid marginal log-likelihood at `θ̂`.

With `weights` and `likelihood_weights` (see [`get_weights`](@ref),
[`get_likelihood_weights`](@ref)) the value is the weighted pseudo log-likelihood: for the
conditional methods `Σ_i w_i v_i log p(y_i | η̂_i, θ̂)`, where `η̂` are the modes of the
weighted integrand for Laplace/FOCEI/VEM and of the unweighted conditional posterior for
SAEM/MCEM.

For model comparison across random-effect methods use
[`get_marginal_likelihood`](@ref), which integrates the random effects out.

# Keyword Arguments
- `constants_re::NamedTuple = NamedTuple()`: random effects fixed at given values.
- `ode_args::Tuple`: additional positional arguments for the ODE solver (default: the fit's).
- `ode_kwargs::NamedTuple`: additional keyword arguments for the ODE solver (default: the fit's).
- `serialization = EnsembleThreads()`: parallelisation strategy.
"""
function get_loglikelihood(
        dm::DataModel,
        res::FitResult;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads()
    )
    constants_re = _as_namedtuple(constants_re)
    ode_args = _resolve_fit_kw(res, ode_args, :ode_args, ())
    ode_kwargs = _as_namedtuple(_resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple()))
    constants_re = _res_constants_re(res, constants_re, dm)
    θu = get_params(res; scale = :untransformed)
    _is_bayesvem_fit(res) &&
        error("get_loglikelihood is not defined for BayesVEM fits: they return a variational posterior and its lower bound (get_objective), not a maximized likelihood. Evaluate loglikelihood(dm, θ, η) at chosen parameter values instead.")
    if get_result(res) isa FrequentistResult || get_result(res) isa MAPResult
        return loglikelihood(
            dm, θu, ComponentArray(); ode_args = ode_args,
            ode_kwargs = ode_kwargs, serialization = serialization
        )
    elseif get_result(res) isa FrequentistREResult || get_result(res) isa SAEMResult ||
            get_result(res) isa MCEMResult
        # SAEM/MCEM store the same EB modes as Laplace/FOCEI; the shared resolver also
        # covers unstored modes and SAEM's annealed RE constants.
        bstars, batch_infos, θu, const_cache, _, _ = _resolve_bstars_for_re(
            dm, res, constants_re
        )
        η_vec = _eta_from_eb(dm, batch_infos, bstars, const_cache, θu)
        return loglikelihood(
            dm, θu, η_vec; ode_args = ode_args,
            ode_kwargs = ode_kwargs, serialization = serialization
        )
    elseif get_result(res) isa GHQuadratureResult
        # Re-evaluate the sparse-grid marginal log-likelihood at the estimated θ.
        level = _ghq_fit_level(res)
        ll_cache = build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true
        )
        _, batch_infos, const_cache = _build_re_chart_batch_infos(dm, constants_re)
        θu_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
        # `serialization` decides whether `build_ll_cache` returns one cache or one per
        # chunk; reduce in a fixed order so both give the same number.
        caches = ll_cache isa AbstractVector ? ll_cache : [ll_cache]
        parts = zeros(Float64, length(batch_infos))
        inner = _ghq_inner_kwargs(get_method(res), dm)
        _greedy_foreach(length(batch_infos), length(caches)) do bi, c
            w = _batch_weight(dm, get_inds(batch_infos[bi]))
            iszero(w) && return
            lvl = level === :auto ? _ghq_auto_batch_level(dm, batch_infos[bi]) : level
            parts[bi] = w * _ghq_batch_ll(
                dm, batch_infos[bi], θu_re, const_cache, caches[c], lvl; inner = inner,
                scale = _ghq_scale_kwargs(get_method(res))
            )
        end
        any(==(-Inf), parts) && return -Inf
        return sum(parts)
    elseif get_result(res) isa PooledResult
        return loglikelihood(
            dm, θu, _pooled_eta_vec(dm, res); ode_args = ode_args,
            ode_kwargs = ode_kwargs, serialization = serialization
        )
    elseif get_result(res) isa Union{MCMCResult, VIResult}
        error("get_loglikelihood is not defined for sampling-based fits (MCMC/VI): they return a posterior, not a point estimate with a maximized likelihood. Evaluate loglikelihood(dm, θ, η) at chosen parameter values instead.")
    else
        error("loglikelihood accessor not supported for this method.")
    end
end

function get_loglikelihood(
        res::FitResult;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads()
    )
    constants_re = _as_namedtuple(constants_re)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call get_loglikelihood(dm, res) instead.")
    return get_loglikelihood(
        dm, res; constants_re = constants_re, ode_args = ode_args,
        ode_kwargs = ode_kwargs, serialization = serialization
    )
end

# GHQ level of a fit. A fit loaded from disk keeps no method options: use the level of
# its rule check when stored, else the `:auto` rule.
function _ghq_fit_level(res::FitResult)
    m = get_method(res)
    m isa GHQuadrature && return m.level
    notes = get_notes(res)
    notes isa NamedTuple && haskey(notes, :rule_check) && return notes.rule_check.level
    @warn "This GHQuadrature fit was loaded from disk and does not store its level; " *
        "using the level = :auto base level." maxlog = 1
    return :auto
end

function _default_ebe_options()
    return EBEOptions(
        OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        NamedTuple(),
        Optimization.AutoForwardDiff(),
        :auto,
        50,
        10,
        1,
        :lhs
    )
end

"""
    EBEOptions(; optimizer, optim_kwargs, adtype, grad_tol=:auto, multistart_n=50,
              multistart_k=10, max_rounds=1, sampling=:lhs) -> EBEOptions

Empirical-Bayes mode-finder settings for `empirical_bayes`, `empirical_bayes_covariance`,
`laplace_marginal` and `laplace_marginal_gradient`. Defaults: `optimizer` is
`LBFGS(linesearch = BackTracking(maxstep = 1.0))` with `adtype = AutoForwardDiff()`;
`grad_tol = :auto` resolves to `1e-4`, or `1e-2` for models with a differential equation.

These are not the inner settings of `Laplace()` or `FOCEI()`, whose default inner optimizer
is `NewtonInner(x_abstol = 1e-8)` (FOCEI with Fisher-information curvature), which stops at
its own gradient tolerance `g_abstol = 1e-8`. Modes from `EBEOptions()` can therefore differ
slightly from the modes of a fit.
"""
function EBEOptions(;
        optimizer = OptimizationOptimJL.LBFGS(
            linesearch = LineSearches.BackTracking(maxstep = 1.0)
        ),
        optim_kwargs = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        grad_tol = :auto,
        multistart_n::Int = 50,
        multistart_k::Int = 10,
        max_rounds::Int = 1,
        sampling::Union{Symbol, AbstractString} = :lhs
    )
    return EBEOptions(
        optimizer, optim_kwargs, adtype, grad_tol,
        multistart_n, multistart_k, max_rounds, sampling
    )
end

"""
    get_loglikelihood_quadrature(dm, res; level=:auto, constants_re, ode_args, ode_kwargs,
                                  serialization, ebe_options, rng, jitter,
                                  mc_integrator, fallback) -> Float64

Compute the marginal log-likelihood using **Adaptive Gauss-Hermite Quadrature** (AGHQ),
with optional Monte Carlo sampling as the primary method or as a fallback.

Unlike `get_loglikelihood`, which plugs in the EBE point estimate for Laplace/SAEM/MCEM
methods, this function integrates over each batch's random effects.

The integration measure for AGHQ is

    b = b* + S * z,  z ~ N(0, I)

where **b*** is the empirical-Bayes mode and **S** is the lower Cholesky factor of
(-H)⁻¹ (S S' = (-H)⁻¹), with H the Hessian of log p(b | y, θ) at b*. Where S is more than
two prior SDs wide it is shortened, so that the nodes cover the integrand. The log-correction

    logcorrection(z) = log p(b* + Sz | θ) + log|det(S)| + ½‖z‖² + ½d·log(2π)

accounts for the prior, Jacobian, and Gaussian quadrature measure.

With `level = :auto` every batch is also evaluated with at least 128 importance-sampling draws, half of them from
the random-effect distribution. If the quadrature around the one mode misses part of the integral of a
batch, for example the second mode of a mixture random effect, the result is sampled instead, with a warning that gives
its standard error (0.05, or more for a data set that would need more than 4000 draws per batch). The same happens when
the levels do not settle within the budget of nodes and draws with a standard error of about 0.1 give a clearly higher
value. Another warning says when the objective of a Laplace or FOCEI fit is more than 1 away from the result.

# Supported methods
Laplace, FOCEI, VEM, SAEM, MCEM, GHQuadrature.

# Not supported
- **MCMC**: raises an error.
- **MLE/MAP**: raises an error directing the user to `get_loglikelihood`, which already
  returns the exact marginal log-likelihood for these methods (no random effects).

# Keyword Arguments
- `level`: Smolyak accuracy level. The default `:auto` starts at the level of a
  `GHQuadrature` fit (otherwise at the `GHQuadrature(level = :auto)` base level `L`: 3, or
  5, 7 or 4 for bounded random effects, see [`GHQuadrature`](@ref)) and refines it. A
  batch of several random effects uses the full tensor grid while it has at most 10 000
  nodes (2000 in a `GHQuadrature(level = :auto)` fit), else the Smolyak grid; after a
  `GHQuadrature` fit with an integer or `NamedTuple` level, Smolyak grids. With scalar random
  effects it compares level L with 2L + 1, as the `GHQuadrature(level = :auto)` fit does,
  and returns the finer value once the two agree within 0.01 nats. With
  multi-dimensional batches, whose quadrature error alternates between odd and even
  levels, it compares level L with L + 2 and stops once that change is at most 0.01 nats
  and smaller than the change from L - 2 to L, and levels L + 1 and L + 2 agree within
  0.01 nats as well. This is a test on changes between levels, not an error bound. A
  change below 1e-9 relative counts as 0 and stops either search, also on a single L to
  L + 1 step when L + 2 exceeds the node budget or `max_level`. The level used is reported
  with `@info`. The refinement stops at `max_level` or at 10 000 nodes per batch; when the
  test is not met by then, a warning with the last change between levels is issued and
  the last value is returned.
  An integer or a `NamedTuple` fixes the level as in `GHQuadrature`.
- `max_level::Union{Nothing, Integer} = nothing`: highest level `level = :auto` refines to.
  `nothing` means 255 with scalar random effects and 15 with multi-dimensional batches.
  If it cuts the scalar step from L to 2L + 1 short, the value at `max_level` must also
  agree with the one at level `(max_level - 1) ÷ 2`.
- `constants_re`: fixes specific RE levels on the natural scale.
- `ode_args`, `ode_kwargs`: forwarded to the ODE solver (default: the fit's).
- `serialization`: `EnsembleThreads()` (default) parallelizes over batches;
  `EnsembleSerial()` runs them serially. Both return the same value.
- `ebe_options::Union{Nothing, EBEOptions}`: EBE optimizer options used when stored
  modes are unavailable. `nothing` uses the same defaults as `Laplace()`.
- `rng`: random number generator for EBE multistart (if needed). Monte Carlo
  sampling (`mc_integrator`, `fallback`) uses one independent stream per batch, seeded
  from `rng`, so results do not depend on `serialization`.
- `jitter`: deprecated and has no effect; it will be removed in the next breaking release.
  Nodes are placed only where `-H` is positive definite without jitter; otherwise
  `fallback` applies.
- `mc_integrator::Union{Nothing, MCIntegrator}`: if not `nothing`, use Monte Carlo
  sampling for **all** batches instead of AGHQ. See [`MCIntegrator`](@ref).
- `fallback::Union{Nothing, MCIntegrator}`: what to do when the Cholesky of `-H` fails
  for a batch. `nothing` raises an error (old behavior). An `MCIntegrator` falls back to
  sampling for that batch and issues a warning. Default: `MCIntegrator()` (Turing-based sampling,
  1000 samples).
"""
function get_loglikelihood_quadrature(
        dm::DataModel,
        res::FitResult;
        level::Union{Integer, NamedTuple, AbstractDict, Symbol} = :auto,
        max_level::Union{Nothing, Integer} = nothing,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        ebe_options::Union{Nothing, EBEOptions} = nothing,
        seed::Int = 0,
        rng::AbstractRNG = Random.Xoshiro(seed),
        jitter::Union{Nothing, Real} = nothing,
        mc_integrator::Union{Nothing, MCIntegrator} = nothing,
        fallback::Union{Nothing, MCIntegrator} = MCIntegrator()
    )
    _check_re_correlation(dm, "get_marginal_likelihood (get_loglikelihood_quadrature)")
    constants_re = _as_namedtuple(constants_re)
    jitter === nothing || Base.depwarn(
        "`jitter` is deprecated, has no effect and will be removed in the next breaking release.",
        :get_loglikelihood_quadrature
    )
    jitter = 1.0e-6
    _WARNED_MC_WEIGHTS[] = false
    ode_args, ode_kwargs = _fit_ode_settings(res, ode_args, ode_kwargs)
    max_level === nothing || max_level >= 1 ||
        throw(ArgumentError("max_level must be a positive integer or nothing; got $(max_level)."))
    if level isa Symbol
        level === :auto || throw(ArgumentError("level must be :auto, an integer or a NamedTuple; got $(repr(level))."))
        kw = (;
            constants_re, ode_args, ode_kwargs, serialization, ebe_options,
            seed, rng, jitter, mc_integrator, fallback,
        )
        mc_integrator === nothing ||
            return _loglikelihood_quadrature_level(dm, res, 3; kw...)
        return _quadrature_auto_level(dm, res, kw; max_level)
    end
    return _loglikelihood_quadrature_level(
        dm, res, level; constants_re, ode_args, ode_kwargs, serialization, ebe_options,
        rng, jitter, mc_integrator, fallback
    )
end

_loglikelihood_quadrature_level(dm::DataModel, res::FitResult, level; kwargs...) =
    _sum_batch_lls(_quadrature_parts(dm, res, level; kwargs...))
_sum_batch_lls(parts) = any(==(-Inf), parts) ? -Inf : sum(parts)

# The fixed-level evaluation, one value per batch. `kink_check` warns for modes at the kink of a
# Laplace random effect; the `:auto` search checks only at its first level.
function _quadrature_parts(
        dm::DataModel, res::FitResult, level; constants_re, ode_args, ode_kwargs,
        serialization, ebe_options, rng, jitter, mc_integrator, fallback, seed = 0,
        kink_check::Bool = true
    )
    level = _as_namedtuple(level)
    # Same normalization as the estimator path, so `Int8(3)`/`UInt(3)`/`3` all agree.
    level = _check_ghq_level(level)
    if get_result(res) isa MCMCResult
        error("get_loglikelihood_quadrature: MCMC results are not supported.")
    end
    if get_result(res) isa FrequentistResult || get_result(res) isa MAPResult
        error(
            "get_loglikelihood_quadrature: MLE/MAP models have no random effects. " *
                "Use get_loglikelihood instead, which already returns the exact marginal log-likelihood."
        )
    end
    if get_result(res) isa PooledResult
        error(
            "get_loglikelihood_quadrature: Pooled/PooledMap results have fixed RE. " *
                "Use get_loglikelihood instead."
        )
    end

    constants_re = _res_constants_re(res, constants_re, dm)
    constants_re_in = constants_re
    θu = get_params(res; scale = :untransformed)
    # Upcast to Float64 if needed (SAEM stores Float32; Hessian computation requires Float64)
    θu = eltype(θu) === Float64 ? θu : ComponentArray(Float64.(θu), getaxes(θu))
    θu_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
    # For SAEM with anneal_to_fixed, rebuild the annealed constants_re from the final θ
    # so that _build_re_batch_infos sees the correct n_b (matching stored eb_modes).
    if get_result(res) isa SAEMResult &&
            hasproperty(res.result.notes, :anneal_to_fixed) &&
            !isempty(res.result.notes.anneal_to_fixed)
        constants_re = _saem_anneal_constants_re(
            dm, θu_re, res.result.notes.anneal_to_fixed,
            constants_re
        )
    end

    # The quadrature runs in the chart layout of simplex REs, as the GHQuadrature fit (#509);
    # stored modes and the Monte Carlo integrators use the natural one.
    _, nat_infos, const_cache = _build_re_batch_infos(dm, constants_re)
    batch_infos = mc_integrator === nothing ? _chart_batch_infos(dm, nat_infos) : nat_infos
    mc_integrator === nothing &&
        _ghq_validate_re_distributions(dm, "get_loglikelihood_quadrature", nat_infos)
    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true
    )

    # Resolve EBE modes: use stored ones if available and matching, else compute.
    # Not needed when mc_integrator is set (pure MC path skips EBE/Hessian entirely).
    bstars = if mc_integrator === nothing
        stored = hasproperty(get_result(res), :eb_modes) ?
            _stored_eb_modes(dm, res, nat_infos, constants_re_in) : nothing
        modes = if stored !== nothing
            stored
        else
            ebe = ebe_options === nothing ? _default_ebe_options() : ebe_options
            bstars_new, _ = _compute_bstars(dm, θu, constants_re, ll_cache, ebe, rng)
            bstars_new
        end
        batch_infos === nat_infos ? modes : map(_chart_from_natural, batch_infos, modes)
    else
        nothing
    end
    kink_check && bstars !== nothing && _warn_re_kink(
        "get_loglikelihood_quadrature",
        _re_kink_count(dm, batch_infos, θu, bstars, const_cache, ll_cache; ghq = true)[2]; ghq = true
    )

    if mc_integrator === nothing
        _check_batch_grid_sizes(
            dm, batch_infos, level, 10_000, "get_loglikelihood_quadrature"
        )
    end

    # One RNG stream per batch, drawn serially, so MC results do not depend on
    # `serialization` or thread scheduling.
    batch_rngs = _spawn_child_rngs(rng, length(batch_infos))
    parts = Vector{Float64}(undef, length(batch_infos))
    if ll_cache isa AbstractVector
        # Slot-indexed caches: `threadid()` indexing is unsafe under task migration.
        _greedy_foreach(length(batch_infos), length(ll_cache)) do bi, c
            parts[bi] = _quadrature_batch_ll(
                dm, bi, batch_infos[bi], nat_infos[bi], θu_re, const_cache, ll_cache[c], bstars,
                level, jitter, mc_integrator, fallback, batch_rngs[bi]
            )
        end
    else
        for bi in eachindex(batch_infos)
            parts[bi] = _quadrature_batch_ll(
                dm, bi, batch_infos[bi], nat_infos[bi], θu_re, const_cache, ll_cache, bstars,
                level, jitter, mc_integrator, fallback, batch_rngs[bi]
            )
        end
    end
    return parts
end

function _quadrature_batch_ll(
        dm, bi, info, nat_info, θu_re, const_cache, ll_cache, bstars,
        level, jitter, mc_integrator, fallback, rng
    )
    iszero(_batch_weight(dm, get_inds(info))) && return 0.0
    if mc_integrator === nothing && _kink_mixture(dm, info, θu_re, const_cache, ll_cache) !== nothing
        return _batch_weight(dm, get_inds(info)) *
            _ghq_batch_ll(dm, info, θu_re, const_cache, ll_cache, level, bstars[bi])
    end
    if get_n_b(info) == 0
        s = 0.0
        empty_b = Float64[]
        for i in get_inds(info)
            η_i = _build_eta_ind(dm, i, info, empty_b, const_cache, θu_re)
            lli = _loglikelihood_individual(dm, i, θu_re, η_i, ll_cache)
            !isfinite(lli) && return -Inf
            s += lli
        end
    else
        s = if mc_integrator !== nothing
            # MC for all batches: skip AGHQ entirely
            _batch_loglik_from_mc(
                dm, info, θu_re, const_cache, ll_cache, mc_integrator, rng
            )
        else
            b_star = bstars[bi]
            prior_m = build_re_measure_from_batch(info, θu_re, const_cache, dm, ll_cache)
            # Bounded-support REs: the transport-space adaptive rule of the fit (#424).
            re_measure = if prior_m isa CompositeRE && !prior_m.unbounded
                mc = _ghq_adaptive_measure(dm, info, θu_re, const_cache, ll_cache, prior_m, b_star)
                mc === nothing ? prior_m : mc
            else
                mk = _ghq_kink_measure(dm, info, θu_re, const_cache, ll_cache, b_star)
                mk !== nothing ? mk : build_centered_re_measure(
                        b_star, info, bi, θu_re, const_cache, dm, ll_cache; bounded = true
                    )
            end
            if re_measure !== nothing
                re_measure, sgrid = _ghq_checked_rule(re_measure, dm, info, level)
                batch_loglik_ghq(
                    dm, info, θu_re, re_measure, sgrid, const_cache, ll_cache
                )
            elseif fallback !== nothing
                @warn "get_loglikelihood_quadrature: Cholesky of -H failed for batch $bi " *
                    "(b* may not be a true mode or posterior is near-flat). " *
                    "Falling back to $(fallback.mode) MC sampling with $(fallback.n_samples) samples."
                _batch_loglik_from_mc(
                    dm, nat_info, θu_re, const_cache, ll_cache, fallback, rng
                )
            else
                error(
                    "get_loglikelihood_quadrature: Cholesky of -H failed for batch $bi. " *
                        "Pass fallback=MCIntegrator(...) to use sampling as fallback."
                )
            end
        end
        s == -Inf && return -Inf
    end
    # RE levels fixed via `constants_re` are conditioned on (#480): only their support is
    # checked (-Inf outside), as in `_ghq_batch_ll`.
    const_ll = _const_re_prior_logf(dm, info, θu_re, const_cache, ll_cache)
    !isfinite(const_ll) && return -Inf
    return _batch_weight(dm, get_inds(info)) * (s + const_ll)
end

function get_loglikelihood_quadrature(
        res::FitResult;
        level::Union{Integer, NamedTuple, AbstractDict, Symbol} = :auto,
        max_level::Union{Nothing, Integer} = nothing,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        ebe_options::Union{Nothing, EBEOptions} = nothing,
        seed::Int = 0,
        rng::AbstractRNG = Random.Xoshiro(seed),
        jitter::Union{Nothing, Real} = nothing,
        mc_integrator::Union{Nothing, MCIntegrator} = nothing,
        fallback::Union{Nothing, MCIntegrator} = MCIntegrator()
    )
    constants_re = _as_namedtuple(constants_re)
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call get_loglikelihood_quadrature(dm, res) instead.")
    return get_loglikelihood_quadrature(
        dm, res; level = level, max_level = max_level, constants_re = constants_re,
        ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, ebe_options = ebe_options,
        seed = seed, rng = rng, jitter = jitter,
        mc_integrator = mc_integrator, fallback = fallback
    )
end

# Default level (#456, #533, #595). Neighbouring levels of an algebraically converging rule can
# differ by less than `tol` while the value is far from converged, so:
# - scalar batches: compare level L with 2L + 1, as the `GHQuadrature(:auto)` fit does, and
#   return the finer value once the two agree within `tol` nats;
# - multi-dimensional batches: the Smolyak error alternates between odd and even levels, so
#   compare L with L + 2 and stop once that change is at most `tol` and smaller than the
#   previous one (L - 2 to L), and level L + 1 agrees with L + 2 within `tol` as well.
# A change below 1e-9 relative counts as 0 (rounding) and stops either search, also on a
# single L to L + 1 step when L + 2 exceeds the node budget or `max_level`. The refinement
# stops at `max_level` (default 255 scalar, 15 multi-dimensional) or at the node budget;
# then it warns with the last change and returns the last value. Each level reuses the
# stored EB modes; the rng is copied per level.
function _quadrature_auto_done(scalar::Bool, step, step_prev, tol)
    step == 0 && return true
    scalar && return step <= tol
    return step <= tol && step < step_prev
end

function _quadrature_auto_step(cur, prev)
    cur == prev && return 0.0
    d = abs(cur - prev)
    return d <= 1.0e-9 * max(1.0, abs(cur)) ? 0.0 : d
end

const _QUAD_AUTO_MAX_LEVEL_SCALAR = 255
const _QUAD_AUTO_MAX_LEVEL_MULTI = 15
const _QUAD_AUTO_MAX_NODES = 10_000

function _quadrature_auto_level(dm::DataModel, res::FitResult, kw; tol = 1.0e-2, max_level = nothing)
    cre = _res_constants_re(res, kw.constants_re, dm)
    # the same layout as the evaluation, with the annealed SAEM levels pinned (#578)
    if get_result(res) isa SAEMResult && hasproperty(res.result.notes, :anneal_to_fixed)
        θu = _symmetrize_psd_params(get_params(res; scale = :untransformed), get_fixed(get_model(dm)))
        cre = _saem_anneal_constants_re(dm, θu, res.result.notes.anneal_to_fixed, cre)
    end
    _, batch_infos, _ = _build_re_chart_batch_infos(dm, cre)
    infos = [info for info in batch_infos if get_n_b(info) > 0]
    fit_lvl = get_result(res) isa GHQuadratureResult ? _ghq_fit_level(res) : :auto
    # the grid choice of `GHQuadrature(level = :auto)` (#695), with tensor grids up to the node budget here
    tensor = fit_lvl isa _GHQTensorLevel ||
        (fit_lvl === :auto && any(info -> _ghq_auto_batch_level(dm, info) isa _GHQTensorLevel, infos))
    rule(l) = tensor ? _QuadTensorLevel(l) : l
    fit_lvl isa _GHQTensorLevel && (fit_lvl = fit_lvl.level)
    lvl = fit_lvl isa Integer ? Int(fit_lvl) :
        maximum((_ghq_auto_level(dm, info) for info in infos); init = 3)
    scalar = maximum(get_n_b, infos; init = 0) <= 1
    asked, settled = max_level !== nothing, Ref(true)
    asked || (max_level = scalar ? _QUAD_AUTO_MAX_LEVEL_SCALAR : _QUAD_AUTO_MAX_LEVEL_MULTI)
    parts = Dict{Int, Vector{Float64}}()
    function ll(l)
        parts[l] = _quadrature_parts(dm, res, rule(l); kw..., rng = copy(kw.rng), kink_check = l == lvl)
        return _sum_batch_lls(parts[l])
    end
    # same node budget at which _check_batch_grid_sizes starts warning
    fits(l) = all(info -> _batch_grid_bound(dm, info, rule(l)) <= _QUAD_AUTO_MAX_NODES, infos)
    v = _quadrature_auto_search(ll, fits, lvl, max_level, scalar, tol; rule, settled)
    used = first(p for p in values(parts) if _sum_batch_lls(p) === v)
    return _quadrature_checked(dm, res, v, used, kw; settled = settled[] || asked)
end

# A Gauss-Hermite rule sits at one mode per batch and misses the mass at another one (mixture random effects, models with
# two solutions per person) without any sign. Importance sampling with half of the draws from the random-effect
# distribution finds it: more draws (about max_mean per batch on average at most) until every batch is clearly higher
# than its quadrature value or not higher by tol. If one of them or the sum is higher, all are sampled, because the others
# then often miss a little. A quadrature that has not settled is compared with a more precise sampled value.
@once function _quadrature_checked(
        dm::DataModel, res::FitResult, v::Float64, parts, kw; settled = true, tol = 0.05, max_draws = 32_000, max_mean = 1000
    )
    isfinite(v) || return v
    caches = build_ll_cache(
        dm; ode_args = kw.ode_args, ode_kwargs = kw.ode_kwargs, serialization = kw.serialization, force_saveat = true
    )
    c = try
        _marginal_is(dm, res; constants_re = kw.constants_re, ll_cache = caches)
    catch err
        # a check must not stop the function, for example when a random-effect distribution of the user has no `rand`
        err isa InterruptException && rethrow()
        @warn "get_marginal_likelihood: the quadrature value could not be checked by importance sampling." exception = err
        return v
    end
    excess(k) = c.w[k] * c.batches[k].val - parts[k]
    clear(k) = excess(k) > max(tol, 4 * c.w[k] * c.batches[k].se)
    while sum(s -> length(s.logw), c.batches; init = 0) < max_mean * length(parts)
        ks = [k for k in eachindex(parts) if excess(k) > tol && !clear(k) && length(c.batches[k].logw) < max_draws]
        isempty(ks) && break
        _mis_more!([(c, k, 2 * length(c.batches[k].logw)) for k in ks], length(c.caches))
    end
    found = any(clear, eachindex(parts)) || sum(excess(k) for k in eachindex(parts) if !iszero(c.w[k]); init = 0.0) > 4 * _marginal_se(c)
    if found || !settled
        _marginal_refine!(c, found ? tol : 2tol; max_draws)
        ll, se = sum(_marginal_batches(c)), _marginal_se(c)
        # not when the sampled value is lower: the draws can have missed the mass
        if found || ll - v > 3 * se
            why = found ? "misses part of the integral, for example the second mode of a mixture random effect" : "does not settle"
            @warn "get_marginal_likelihood: the quadrature at one mode per batch $(why). The result is sampled instead (standard error $(round(se; sigdigits = 2))) and is $(round(ll - v; digits = 2)) higher."
            v = ll
        else
            @info "get_marginal_likelihood: importance sampling gives $(round(ll; digits = 2)) (standard error $(round(se; sigdigits = 2))). The quadrature value is returned."
        end
    end
    if _base_method(get_method(res)) isa Union{Laplace, FOCEI} &&
            _stored_eb_modes(dm, res, [s.info for s in c.batches], _res_constants_re(res, kw.constants_re, dm)) !== nothing
        bias = -get_objective(res) - c.offset - v
        abs(bias) > 1 && @warn "get_marginal_likelihood: the objective of this $(nameof(typeof(_base_method(get_method(res))))) fit is a log-likelihood $(round(abs(bias); digits = 1)) $(bias > 0 ? "above" : "below") the marginal log-likelihood; compare models with the marginal log-likelihood, not with the objective."
    end
    return v
end

# The level search of `_quadrature_auto_level` on a value function `ll(level)` and a budget
# test `fits(level)`.
function _quadrature_auto_search(ll, fits, lvl::Int, max_level::Int, scalar::Bool, tol; rule = identity, settled = Ref(true))
    prev = ll(lvl)
    step_prev = NaN
    seen = nothing
    capped = true
    while lvl < max_level
        nxt = min(scalar ? 2lvl + 1 : lvl + 2, max_level)
        if !fits(nxt)
            # one L + 1 step can still show agreement at rounding level
            (!scalar && nxt == lvl + 2 && fits(lvl + 1)) || (capped = false; break)
            nxt = lvl + 1
        end
        cur = ll(nxt)
        step = _quadrature_auto_step(cur, prev)
        same = scalar || nxt == lvl + 2
        seen = (lvl, nxt, step)
        if _quadrature_auto_done(scalar, step, same ? step_prev : NaN, tol)
            # Second pair: the errors of the two parities can have opposite signs, each changing
            # slowly; for scalar batches only when `max_level` cuts the step to 2L + 1 short.
            other = scalar ? max(1, (nxt - 1) ÷ 2) : nxt - 1
            checked = step != 0 && other != lvl
            gap = checked ? _quadrature_auto_step(cur, ll(other)) : 0.0
            if gap <= tol
                why = "levels $(lvl) and $(nxt) agree within $(tol)" *
                    (scalar || step == 0 ? "" : ", closer than levels $(lvl - 2) and $(lvl)") *
                    (checked ? ", and so do levels $(other) and $(nxt)" : "")
                @info "get_loglikelihood_quadrature: level = $(rule(nxt)) ($(why))."
                return cur
            end
            seen = (other, nxt, gap)
        end
        prev, lvl, step_prev = cur, nxt, step
    end
    settled[] = false
    est = seen === nothing ? "no refinement step was made" :
        "the last change, between levels $(seen[1]) and $(seen[2]), is $(round(seen[3]; sigdigits = 3)) nats"
    stop = capped ? "reached max_level = $(max_level)" : "reached the budget of 10 000 nodes per batch at level $(lvl)"
    @warn "get_loglikelihood_quadrature: level = :auto $(stop) without converging to within $(tol) nats; $(est). Pass a larger `max_level` or an explicit `level` to refine further."
    return prev
end

"""
    get_marginal_likelihood(dm, res; level = :auto, kwargs...) -> Float64
    get_marginal_likelihood(res; level = :auto, kwargs...) -> Float64

Marginal log-likelihood of a fitted random-effects model, obtained by integrating
the joint density over each individual's random-effect distribution with adaptive
Gauss-Hermite quadrature. This is the goodness-of-fit metric for models fit by
Laplace, MCEM, SAEM, or GHQuadrature. It is a convenience alias for
[`get_loglikelihood_quadrature`](@ref), which is retained for backward
compatibility; see there for the keyword arguments and supported methods.
"""
const get_marginal_likelihood = get_loglikelihood_quadrature

function get_re_covariate_usage(res::FitResult; dm::Union{Nothing, DataModel} = nothing)
    dm === nothing && (dm = get_data_model(res))
    dm === nothing &&
        error("This fit result does not store a DataModel; pass dm=... to get_re_covariate_usage.")
    return get_re_covariate_usage(dm)
end

# Map a user-supplied individual id (or a vector of them) to integer indices into
# `dm.individuals`. `nothing` selects every individual. Coercion falls back to a
# string-equality match so `:s1` / "s1" both resolve regardless of the id column type.
function _cdll_id_to_index(dm::DataModel, id)
    haskey(dm.id_index, id) && return dm.id_index[id]
    for (k, v) in dm.id_index
        string(k) == string(id) && return v
    end
    error("Unknown individual id $(repr(id)). Known ids: $(join(repr.(sort!(collect(keys(dm.id_index)); by = string)), ", ")).")
end

function _cdll_select(dm::DataModel, individuals)
    n = length(get_individuals(dm))
    individuals === nothing && return collect(1:n)
    ids = individuals isa AbstractVector ? individuals : [individuals]
    return [_cdll_id_to_index(dm, id) for id in ids]
end

# Shared core: returns (primary-id values, per-individual complete-data log-densities)
# for the selected individuals. Each grouping level's RE prior is attributed once, to the
# first selected individual in that level, so the per-individual values sum to the scalar
# complete_data_loglikelihood.
function _cdll_terms(
        dm::DataModel, θ::ComponentArray;
        eta = :mean,
        res::Union{Nothing, FitResult} = nothing,
        individuals = nothing,
        constants_re::NamedTuple = NamedTuple(),
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        ebe_options::Union{Nothing, EBEOptions} = nothing,
        rng::AbstractRNG = _default_rng()
    )
    _check_re_correlation(dm, "complete_data_loglikelihood")
    eta = _as_symbol(eta)   # every public complete_data_loglikelihood method lands here
    re = get_random(get_model(dm))
    re_names = get_re_names(re)
    θs = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    sel = _cdll_select(dm, individuals)
    id_of(i) = _individual_id(dm, i)

    cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = EnsembleSerial()
    )
    cache = cache isa Vector ? cache[1] : cache

    if isempty(re_names)
        T = eltype(θs)
        η_empty = ComponentArray()
        ids = [id_of(i) for i in sel]
        vals = T[_loglikelihood_individual(dm, i, θs, η_empty, cache) for i in sel]
        return ids, vals
    end

    if eta isa Symbol
        eta in (:mean, :ebe) ||
            error(
            "eta must be :mean, :ebe, or a NamedTuple keyed by a random-effect " *
                "name; got :$(eta)."
        )
    elseif eta isa NamedTuple
        for k in keys(eta)
            k in re_names ||
                error("eta key :$(k) is not a random effect. Random effects: $(re_names).")
        end
    else
        error("eta must be :mean, :ebe, or a NamedTuple; got $(typeof(eta)).")
    end

    re_cache = get_laplace_cache(get_re_group_info(dm))
    re_cache === nothing &&
        error("complete_data_loglikelihood requires random-effect grouping information.")
    dists_builder = create_random_effect_distribution(re)
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))
    level_values = get_re_group_info(dm).values
    n = length(get_individuals(dm))

    # Representative individual for each (re, level) — its const_cov builds the level's
    # RE distribution (RE-distribution covariates are constant within a level).
    rep_ind = [Dict{Int, Int}() for _ in re_names]
    for i in 1:n, ri in eachindex(re_names)
        for li in get_ind_level_ids(re_cache)[i][ri]
            haskey(rep_ind[ri], li) || (rep_ind[ri][li] = i)
        end
    end

    # Per-level RE distribution (built once; carries θ, so it is Dual under AD).
    # The builder returns all REs' distributions: one call per representative (#401).
    rep_dists = Dict{Int, Any}()
    level_dist = [Dict{Int, Any}() for _ in re_names]
    for ri in eachindex(re_names), (li, rep) in rep_ind[ri]
        dists = get!(rep_dists, rep) do
            dists_builder(θs, get_const_cov(get_individuals(dm)[rep]), model_funs, helpers)
        end
        level_dist[ri][li] = getproperty(dists, re_names[ri])
    end

    fixed_map = isempty(constants_re) ? nothing : _normalize_constants_re(dm, constants_re)
    ebe_map = if eta === :ebe
        # From a fit result if given; otherwise compute the EBEs at θ (same machinery
        # get_random_effects uses to recompute modes), optimizer via `ebe_options`.
        nt = if res !== nothing
            # the posterior means of an MCMC fit do not move with the constants
            cre = get_result(res) isa MCMCResult ? NamedTuple() : constants_re
            get_random_effects(dm, res; constants_re = cre, flatten = false)
        else
            opts = ebe_options === nothing ? _default_ebe_options() : ebe_options
            ll_cache = build_ll_cache(
                dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
                serialization = EnsembleSerial(), force_saveat = true
            )
            bstars, batch_infos = _compute_bstars(dm, θs, constants_re, ll_cache, opts, rng)
            _re_dataframes_from_bstars(
                dm, batch_infos, bstars;
                constants_re = constants_re, flatten = false, include_constants = true
            )
        end
        # Each RE frame is keyed by ITS OWN grouping column, not by `primary_id`.
        re_groups = get_re_groups(re)
        map(re_names) do rn
            df = getfield(nt, rn)
            idc = getfield(re_groups, rn)
            valc = first(c for c in propertynames(df) if c != idc)
            Dict(Symbol(string(row[idc])) => row[valc] for row in eachrow(df))
        end
    else
        nothing
    end

    # η value for (re index ri, level index li).
    getval = function (ri, li)
        rn = re_names[ri]
        levval = getproperty(level_values, rn)[li]
        if fixed_map !== nothing && haskey(fixed_map, rn) &&
                haskey(fixed_map[rn], levval)
            return fixed_map[rn][levval]
        elseif eta isa NamedTuple
            return getproperty(getproperty(eta, rn), Symbol(string(levval)))
        elseif eta === :mean
            # The value of `predict(re_mode = :population)`, Dual-typed under AD (#592).
            dim = get_dims(re_cache)[ri]
            _check_class_mean(rn, level_dist[ri][li], "complete_data_loglikelihood(eta = :mean)", "`eta = :ebe`")
            m = _re_population_mean(rn, level_dist[ri][li], dim)
            (get_is_scalar(re_cache)[ri] || dim == 1) || return collect(m)
            return m isa AbstractVector ? first(m) : m
        else # :ebe
            return ebe_map[ri][Symbol(string(levval))]
        end
    end

    # Per-individual η ComponentArray: one entry per grouping level the individual
    # belongs to (a crossed design gives several), in the per-individual level order
    # the row-wise η lookup indexes.
    function build_eta_i(i)
        pairs = Pair{Symbol, Any}[]
        for (ri, rn) in enumerate(re_names)
            lvl_vals = [getval(ri, li) for li in get_ind_level_ids(re_cache)[i][ri]]
            push!(pairs, rn => length(lvl_vals) == 1 ? lvl_vals[1] : lvl_vals)
        end
        return ComponentArray(NamedTuple(pairs))
    end

    Tη = eltype(build_eta_i(sel[1]))
    T = promote_type(eltype(θs), Tη)
    # Each individual: its data term + the prior of any level it is first to claim, so the
    # per-individual values sum to the total complete-data log-density.
    ids = [id_of(i) for i in sel]
    vals = Vector{T}(undef, length(sel))
    seen = Set{Tuple{Int, Int}}()
    for (k, i) in enumerate(sel)
        v = _loglikelihood_individual(dm, i, θs, build_eta_i(i), cache)
        for ri in eachindex(re_names), li in get_ind_level_ids(re_cache)[i][ri]
            (ri, li) in seen && continue
            push!(seen, (ri, li))
            v += _re_value_logpdf(level_dist[ri][li], getval(ri, li))
        end
        # Batch weights as in `loglikelihood` (weight 0 is removal).
        w = _ind_weight(dm, i)
        vals[k] = iszero(w) ? zero(T) : w * v
    end
    return ids, vals
end

"""
    complete_data_loglikelihood(dm, θ; eta, individuals, constants_re, res,
                                ode_args, ode_kwargs, serialization, ebe_options, rng) -> Real
    complete_data_loglikelihood(dm, res::FitResult; eta = :ebe, kwargs...) -> Real
    complete_data_loglikelihood(res::FitResult; eta = :ebe, kwargs...) -> Real

Joint (complete-data) log-density `ln p(y, η | θ)` for a random-effects model: the
per-individual observation log-likelihood plus the random-effect prior summed once per
grouping level. With no random effects it reduces to the population log-likelihood.
With batch weights (`DataModel(...; weights)`) each individual's term, including the
random-effect prior it carries, is multiplied by its weight, so an integer weight `k`
equals `k` copies of the individual. Likelihood weights `v_i`
(`DataModel(...; likelihood_weights)`) multiply only the individual's observation
log-likelihood, not the random-effect prior.

`eta` supplies the random-effect values to plug in:
- a `NamedTuple` keyed by random-effect name, then by grouping-level id, e.g.
  `(; η = (; s1 = 0.2, s2 = -0.1))`;
- `:mean` — the prior mean of each level's random-effect distribution, the value
  `predict(re_mode = :population)` uses. `LogitNormal` and `MvLogitNormal`, which have no
  analytic mean, use a fixed Gauss-Hermite quadrature; other distributions without a
  `mean` use a Monte Carlo estimate with a fixed seed;
- `:ebe` — empirical-Bayes estimates. Taken from `res` when a fit result is given
  (recomputed when `dm` or `constants_re` differ from the fit's),
  otherwise computed at `θ` by maximizing each level's posterior mode; the EBE optimizer
  is set by `ebe_options::EBEOptions` (defaults to the `Laplace()` EBE settings).

`constants_re` fixes random-effect levels at given values. Their prior density is part of the
value, while the objective of a fit leaves it out.

`individuals` restricts the sum to a subset (a single id or a vector); both the data and
the prior terms are then taken only over the selected individuals and their levels.
With a fit result, `ode_args` and `ode_kwargs` default to the fit's.
Differentiable in `θ` via ForwardDiff. See
[`complete_data_loglikelihood_per_individual`](@ref) for the per-subject breakdown.
"""
function complete_data_loglikelihood(dm::DataModel, θ::ComponentArray; kwargs...)
    _, vals = _cdll_terms(dm, θ; kwargs...)
    return isempty(vals) ? zero(eltype(θ)) : sum(vals)
end

"""
    complete_data_loglikelihood_per_individual(dm, θ; kwargs...) -> DataFrame
    complete_data_loglikelihood_per_individual(dm, res::FitResult; eta = :ebe, kwargs...)
    complete_data_loglikelihood_per_individual(res::FitResult; eta = :ebe, kwargs...)

Per-individual breakdown of [`complete_data_loglikelihood`](@ref) (same arguments): a
`DataFrame` with the `primary_id` column and a `:complete_data_loglikelihood` column
giving, for each selected individual, its observation log-likelihood plus the
random-effect prior of any grouping level it is the first to contribute, multiplied by
the individual's batch weight. The values sum
to `complete_data_loglikelihood` called with the same arguments. Useful for inspecting
per-subject fit before running an estimation.
"""
function complete_data_loglikelihood_per_individual(
        dm::DataModel, θ::ComponentArray;
        kwargs...
    )
    ids, vals = _cdll_terms(dm, θ; kwargs...)
    return DataFrame(get_primary_id(dm) => ids, :complete_data_loglikelihood => vals)
end

function complete_data_loglikelihood(
        dm::DataModel, res::FitResult;
        eta = :ebe, constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args = nothing, ode_kwargs = nothing, kwargs...
    )
    constants_re = _as_namedtuple(constants_re)
    constants_re = _res_constants_re(res, constants_re, dm)
    ode_args, ode_kwargs = _fit_ode_settings(res, ode_args, ode_kwargs)
    θu = get_params(res; scale = :untransformed)
    return complete_data_loglikelihood(
        dm, θu; eta = eta, res = res, constants_re = constants_re,
        ode_args = ode_args, ode_kwargs = ode_kwargs, kwargs...
    )
end

function complete_data_loglikelihood(res::FitResult; eta = :ebe, kwargs...)
    dm = get_data_model(res)
    dm === nothing &&
        error(
        "This fit result does not store a DataModel; call " *
            "complete_data_loglikelihood(dm, res) instead."
    )
    return complete_data_loglikelihood(dm, res; eta = eta, kwargs...)
end

function complete_data_loglikelihood_per_individual(
        dm::DataModel, res::FitResult;
        eta = :ebe, constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args = nothing, ode_kwargs = nothing, kwargs...
    )
    constants_re = _as_namedtuple(constants_re)
    constants_re = _res_constants_re(res, constants_re, dm)
    ode_args, ode_kwargs = _fit_ode_settings(res, ode_args, ode_kwargs)
    θu = get_params(res; scale = :untransformed)
    return complete_data_loglikelihood_per_individual(
        dm, θu; eta = eta, res = res, constants_re = constants_re,
        ode_args = ode_args, ode_kwargs = ode_kwargs, kwargs...
    )
end

function complete_data_loglikelihood_per_individual(res::FitResult; eta = :ebe, kwargs...)
    dm = get_data_model(res)
    dm === nothing &&
        error(
        "This fit result does not store a DataModel; call " *
            "complete_data_loglikelihood_per_individual(dm, res) instead."
    )
    return complete_data_loglikelihood_per_individual(dm, res; eta = eta, kwargs...)
end

"""
    fit_model(dm::DataModel, method::FittingMethod; constants, penalty,
              ode_args, ode_kwargs, serialization, rng,
              theta_0_untransformed, store_data_model, precision, float32_polish) -> FitResult

Fit a model to data using the specified estimation method.

# Arguments
- `dm::DataModel`: the data model.
- `method::FittingMethod`: estimation method (e.g. `MLE()`, `Laplace()`, `MCMC(...)`). A tuple or vector
  of methods, e.g. `(SAEM(), Laplace())`, is a chain: each method starts from the estimate of the one
  before, and the result is the fit of the last one. All keywords go to every method, except
  `theta_0_untransformed`, `pooled_init` and `re_0`, which go to the first only. All methods share one
  `rng`, and their settings are checked before the first one runs. `get_notes(res).method_chain` has the
  estimate, objective, convergence, iterations and time of each method; objectives of different methods
  are not comparable. If a later method fails, the error (`NoLimits.MethodChainError`) holds the finished
  fits in `results`.

# Keyword Arguments
- `constants::NamedTuple = NamedTuple()`: fix named parameters at given values on the
  natural scale. Fixed parameters are removed from the optimizer state.
- `penalty::NamedTuple = NamedTuple()`: add per-parameter quadratic penalties on the
  natural scale (not available for `MCMC` and `BayesVEM`), a number or a vector with one weight for each
  element. For the weights `ζ` of a network, soft tree or spline, `penalty = (; ζ = :auto)` estimates the
  strength from the data: fits at a fixed penalty `λ/2 Σ ζ²` alternate with `λ = (edf + 1) / (Σ ζ² + 1)`,
  where `edf` is the effective number of weights. Each layer of an `FFNNParameters` network, and the splits
  and the leaves of a soft tree, have their own `λ`. `get_notes(res).auto_penalty` holds `lambda`, `edf`,
  the number of fits and the term that turns the objective into the approximate evidence. `Laplace` and
  `FOCEI` return the best of these fits, which stop at `reltol = 1e-6` unless `optim_kwargs` sets another
  one (`1e-12`, the default of a single fit, counts as not set). `SAEM`, `MCEM`, `VEM` and `GHQuadrature` start from the best Laplace fit and use its penalty.
  `penalty = (; ζ = :cv)` multiplies this `λ` by 0.1, 10 or 100 if this predicts left-out individuals better
  by more than one standard error (5 folds). It takes about 25 fits, but holds where the random effects are
  too simple; `get_notes(res).cv_penalty` has the factor and the scores.
- `extra_objective = nothing`: optional user-supplied term `θu -> Real`, a function of
  the natural-scale parameters, expressing extra log-likelihood contributions as a
  *cost* — added to the negative log-likelihood (and, for gradient-based methods,
  differentiated via ForwardDiff). A no-op when `nothing` (default), so existing fits
  are unaffected. Honored by every estimator except `BayesVEM` and `MCMC(sampler = :bayesvem)`: the optimization methods (`MLE`, `MAP`,
  `Laplace`, `FOCEI`, `GHQuadrature`, `SAEM`, `MCEM`, `Pooled`, `PooledMap`) add it to
  the objective, and `MCMC`/`VI` add it to the Turing target via `@addlogprob!` as
  `-extra_objective` (i.e. a log-likelihood contribution on the natural scale). Under
  `SAEM`/`MCEM` the presence of `extra_objective` switches the RE-variance M-step from
  the closed-form/Q2 path to a single joint numeric M-step so the term also informs the
  RE covariance `D`. Intended for likelihood terms that depend only on the population
  parameters (β and the RE covariance D), e.g. population-average or
  single-cell-snapshot contributions.
- `ode_args::Tuple = ()`: extra positional arguments passed after the algorithm, as in
  `solve(prob, alg, ode_args...)`. The solver itself is chosen with
  `set_solver_config`, not here. A model solved fully in closed form ignores
  `ode_args` and `ode_kwargs`.
- `ode_kwargs::NamedTuple = NamedTuple()`: extra keyword arguments forwarded to the ODE solver.
- `serialization = EnsembleThreads()`: parallelisation strategy.
- `rng = Xoshiro(42)`: random number generator (used by MCMC, VI, SAEM, MCEM,
  mini-batch schedules and EBE multistarts). Each call creates a fresh generator with
  this fixed seed, so a fit is reproducible by default and independent of the global
  RNG. Pass your own `rng` for different draws.
- `theta_0_untransformed::Union{Nothing, ComponentArray} = nothing`: custom starting
  point on the natural scale; defaults to the model's declared initial values.
- `re_0 = nothing`: initial random effects for `SAEM` and `MCEM` only. Either a
  `FitResult` of a fit on the same `dm` (its EBEs, e.g. of a `Laplace`/`FOCEI` fit) or a
  `NamedTuple` of `DataFrame`s in the format of [`get_random_effects`](@ref) (per random
  effect, the grouping column and the value column(s), natural scale). Every free level
  needs a row. Every MCMC E-step chain (`SaemixMH`, `AdaptiveNoLimitsMH`, Turing
  samplers) starts at these values instead of a prior draw (native samplers) or the prior
  mean (Turing), also with `warm_start = false`. For the native samplers a start with a
  non-finite log-density falls back to the prior mean. The `MCEM_IS` importance-sampling
  E-step does not use it. `nothing` keeps the default behaviour.
- `store_data_model::Bool = true`: whether to store a reference to `dm` in the result.
- `precision = Float64`: floating-point type of the fit. With `Float32` the model functions
  (networks among them), observations and covariates are converted once, when the fit starts;
  `dm` itself is not changed. How far Float32 reaches depends on the method and its `adtype`:
  - `MLE` and `MAP` (models without random effects) under ForwardDiff, the default: the
    optimizer iterate, bounds, priors, constants, penalties and ForwardDiff duals are Float32
    too, which halves the memory of the gradient. Priors must convert to Float32 (univariate
    families, vectors or products of them, `MvNormal`). [`get_raw`](@ref) keeps the Float32
    optimizer state, or the Float64 state of the polish when it ran.
  - `MLE` and `MAP` under `AutoEnzyme()`, and `Pooled`, `PooledMap`, `VEM`, `SAEM`, `MCEM`,
    `SAEMMAP` and `MCEMMAP`: each likelihood evaluation runs in Float32 on a converted copy of the model and the data, while the
    optimizer iterate, the sum over individuals, priors, penalties, random-effect
    distributions and state, and all linear algebra stay Float64.
  In both cases the result reports parameters and objective in Float64 against `dm`, so
  summaries, UQ and plotting run in Float64. Not supported: `Laplace`, `FOCEI`,
  `GHQuadrature` (their mode solves and log-determinants need Float64), `MCMC` and other
  methods, `pooled_init`, `MiniBatch`, `adtype = AutoFiniteDiff()` outside `MLE`/`MAP`, a `@DifferentialEquation` block, `DataModel`
  weights, dynamic covariates, and parameter blocks other than `RealNumber`, `RealVector`,
  `RealPSDMatrix`, `RealDiagonalMatrix`, `NNParameters` (also `FFNNParameters`),
  `SoftTreeParameters` and `SplineParameters`; these raise an `ArgumentError`. A Float64
  constant in `@formulas` (e.g. `Normal(μ, 0.1)`) would promote the likelihood and is
  rejected when the fit starts; write it as `0.1f0`. For `MLE`/`MAP`/`Pooled`/`PooledMap` the default Optim.jl
  gradient tolerance of the Float32 phase becomes `sqrt(eps(Float32))` unless `optim_kwargs`
  sets `g_abstol`.
- `float32_polish = true`: `MLE`/`MAP`/`Pooled`/`PooledMap` with `precision = Float32` only. Below the Float32
  resolution of the objective the line search finds no decrease and L-BFGS stops on a zero
  step (no change in the parameters or the objective) with the gradient not converged. Only
  then, with `true`, the fit continues in Float64 from the Float32 estimate; a Float32 phase
  that converged or stopped on `maxiters` is returned as it is. [`get_notes`](@ref) reports
  the iterations, time, objective and `zero_step` flag of the `float32_phase`, and for the
  `float64_polish` whether it `ran`, the `reason` (`:zero_step`, `:no_zero_step`, or
  `:disabled` with `float32_polish = false`), its iterations and time;
  [`get_iterations`](@ref) is the sum of both phases. The polish uses the method's
  `optim_kwargs`, so `maxiters` applies to each phase. With `false` a zero-step stop is
  returned as it is, with a warning.
- `pooled_init = false`: warm-start the fit from a quick [`Pooled`](@ref) pre-fit.
  `true` runs `Pooled(optim_kwargs=(; maxiters=50))` with the `lb`, `ub` and
  `ignore_model_bounds` of `method` (when `method` has them), so the pre-fit searches
  the same box as the main fit. With a box, OptimizationOptimJL wraps the LBFGS of the
  pre-fit in Fminbox, and the budget of 50 LBFGS iterations is spent as
  `maxiters = 5` Fminbox rounds of `local_maxiters = 10`. Alternatively pass your own
  `Pooled`/`PooledMap` instance for full control (its own optimizer and bounds apply),
  e.g. `Pooled(optimizer = <interior-point optimizer>, lb = lb, ub = ub)` for an
  interior-point pre-fit. The pooled pre-fit starts from `theta_0_untransformed` (or
  the model's initial values) and its estimate becomes the starting point of the actual
  fit; a coordinate outside the main fit's bounds is clamped strictly inside them
  (relative margin 1e-8) with a warning. Inside [`Multistart`](@ref) the pre-fit runs
  once per start. Requires a model with random effects; not available when `method`
  itself is `Pooled`/`PooledMap`. An [`SAEM`](@ref) instance is accepted too: its fit,
  random effects included, becomes the starting point. For HMM outcomes with closed-form
  Baum–Welch updates this is fast and lets `Laplace` converge in far fewer iterations.
  The pre-fit is a local optimisation, and its result replaces the start without a
  comparison. In oral absorption models started from uninformative values (for example
  `ka = CL = V = 1`) it can end in the flip-flop mirror solution (absorption and
  elimination rate exchanged, volume rescaled), where the main fit can stay at a clearly
  worse marginal log-likelihood; compare with a fit without `pooled_init` for such models.
- `fit_options_pooled_init::NamedTuple = NamedTuple()`: extra keyword arguments for the
  pooled pre-fit (same keywords as `fit_model`, e.g. `constants`, `penalty`,
  `serialization`). By default the pre-fit inherits `constants`, `penalty`,
  `extra_objective`, `ode_args`, `ode_kwargs`, `serialization`, `rng` and
  `theta_0_untransformed` from the main call; entries here override. Per-individual
  weights of the `DataModel` act in the pre-fit as well.
"""
@once function fit_model(
        dm::DataModel, method::FittingMethod, args...;
        store_data_model::Bool = true,
        pooled_init = false,
        fit_options_pooled_init::Union{NamedTuple, AbstractDict} = NamedTuple(),
        _ad_hint::Bool = true,   # false for the per-start fits of `Multistart` and later penalty rounds: no hints, no second start
        precision::Type = Float64,
        float32_polish::Bool = true,
        kwargs...
    )
    for (how, f) in ((:cv, _fit_cv_penalty), (:auto, _fit_auto_penalty))
        isempty(_auto_penalty_names(get(kwargs, :penalty, nothing), how)) || return Base.invokelatest(
            f, dm, method, args...; store_data_model, pooled_init, fit_options_pooled_init,
            _ad_hint, precision, float32_polish, kwargs...
        )
    end
    if precision !== Float64
        (pooled_init === false && isempty(fit_options_pooled_init)) ||
            throw(ArgumentError("precision = Float32 does not support pooled_init."))
        _check_precision(dm, method, precision)
        return Base.invokelatest(_fit_model_float32, dm, method, args...; float32_polish, store_data_model, _ad_hint, kwargs...)
    end
    _reset_numeric_warnings!()
    # An all-missing outcome frame fits to objective 0.0 and reports success (#208, #212).
    _has_observations(dm) ||
        error("Cannot fit: every observation of $(join(string.(get_obs_cols(dm)), ", ")) is missing (or excluded by the EVID column). At least one observed value is required.")
    fit_options_pooled_init = _as_namedtuple(fit_options_pooled_init)
    kwargs = _check_fit(dm, method, args, NamedTuple(kwargs); ad_hint = _ad_hint)
    try
        kw = merge(kwargs, (; store_data_model))
        if pooled_init === false
            isempty(fit_options_pooled_init) ||
                @warn "fit_options_pooled_init is ignored because pooled_init is false."
        else
            θ_init = Base.invokelatest(
                _pooled_init_theta, dm, _base_method(method), pooled_init, fit_options_pooled_init, kwargs
            )
            kw = merge(kw, (theta_0_untransformed = θ_init,))
        end
        # `invokelatest`: a direct call compiles the driver a second time at the inexact type
        # of `kwargs`, and with it the Pooled driver of the branch above.
        res = Base.invokelatest(_fit_model, dm, method, args...; kw...)
        _ad_hint && method isa Laplace && method.second_start && !get_converged(res) || return res
        return _rare(_laplace_second_start)(dm, method, args, kw, res)::FitResult
    catch e
        unwrapped = _nl_unwrap_exception(e)
        _is_forwarddiff_dual_methoderror(unwrapped) &&
            throw(_not_forwarddiff_error(method, unwrapped))
        unwrapped === e ? rethrow() : throw(unwrapped)
    end
end

# What `fit_model` checks before a fit. Returns the normalized keywords.
@once function _check_fit(dm::DataModel, method, args, kwargs::NamedTuple; ad_hint::Bool = true)
    kwargs = _normalize_fit_options(kwargs)
    _validate_fit_overrides(dm, kwargs)
    if haskey(kwargs, :theta_0_untransformed)
        kwargs = merge(
            kwargs,
            (theta_0_untransformed = _coerce_theta_0(dm, kwargs.theta_0_untransformed),)
        )
        bm = _base_method(method)
        _validate_theta_0(
            dm, kwargs.theta_0_untransformed;
            check_bounds = !(hasproperty(bm, :ignore_model_bounds) && bm.ignore_model_bounds),
            constant = keys(get(kwargs, :constants, NamedTuple()))
        )
    end
    kwargs = _drop_constant_penalties(kwargs)
    _base_method(method) isa MCMC ||
        _validate_re_continuous(dm, string(nameof(typeof(_base_method(method)))))
    get(kwargs, :re_0, nothing) === nothing || _base_method(method) isa Union{SAEM, MCEM, SAEMMAP, MCEMMAP} ||
        error("re_0 is supported only by SAEM, MCEM, SAEMMAP and MCEMMAP; got $(nameof(typeof(method))).")
    _check_fit_kwargs(dm, method, args, kwargs)
    _check_enzyme_param_times(dm, _base_method(method))
    _check_enzyme_simplechains(dm, _base_method(method))
    ad_hint && _hint_reverse_mode(dm, method, get(kwargs, :constants, NamedTuple()))
    _check_serialization(get(kwargs, :serialization, EnsembleThreads()))
    _warn_small_weights(dm)
    _warn_degenerate_soft_trees(dm, get(kwargs, :theta_0_untransformed, nothing))
    ad_hint && !(_base_method(method) isa MCMC) &&
        _warn_equal_hidden_states(dm, get(kwargs, :theta_0_untransformed, nothing), get(kwargs, :constants, NamedTuple()))
    return kwargs
end

# SimpleChains' `@turbo` kernels are not Enzyme-differentiable (#710); fail here instead of
# with an Enzyme compiler error.
function _check_enzyme_simplechains(dm::DataModel, method)
    prop(x, n) = hasproperty(x, n) ? getproperty(x, n) : nothing
    adtypes = (
        prop(method, :adtype), prop(prop(method, :inner), :adtype), prop(prop(method, :ebe), :adtype),
        prop(prop(method, :saem), :ebe_adtype), prop(prop(method, :sampler), :adtype),
    )
    any(ad -> ad isa Optimization.AutoEnzyme, adtypes) || return nothing
    params = get_params(get_model(dm).fixed.fixed)
    names = [n for n in keys(params) if (p = getfield(params, n); p isa NNParameters && _is_simplechain(p.chain))]
    isempty(names) && return nothing
    throw(
        ArgumentError(
            "adtype = AutoEnzyme() cannot differentiate the SimpleChains network(s) " *
                "$(join(string.(names), ", ")). Build them with FFNNParameters or a Lux.Chain, " *
                "or use AutoForwardDiff() (the default)."
        )
    )
end

# Enzyme's reverse rule of the ODE solve drops the cotangent of the interpolation stages,
# so a state read at a parameter-dependent time (`x(t - τ)`) gets a biased gradient unless
# the solve stops there (#568). The plain numerical path and a whole closed form handle it
# (`_ll_ptime_prob`, `_de_param_read`); the crossing and partly closed-form solves do not.
#
# Optimization.jl differentiates in reverse for every `AutoEnzyme` mode, so its backends are
# checked whatever the mode (#606). DifferentiationInterface (VEM's objective, Turing) runs
# the mode it is given, and Laplace, FOCEI and SAEM never differentiate with `adtype`: there
# a forward mode passes.
function _check_enzyme_param_times(dm::DataModel, method)
    prop(x, n) = hasproperty(x, n) ? getproperty(x, n) : nothing
    _check_enzyme_reverse_param_times(
        dm, prop(method, :adtype); any_mode = !(method isa Union{VEM, MCMC, Laplace, FOCEI, SAEM, SAEMMAP})
    )
    for ad in (prop(prop(method, :inner), :adtype), prop(prop(method, :ebe), :adtype), prop(prop(method, :saem), :ebe_adtype))
        _check_enzyme_reverse_param_times(dm, ad)
    end
    for x in (method, prop(method, :saem), prop(method, :e_step), prop(prop(method, :e_step), :mcmc_warmup))
        _check_enzyme_reverse_param_times(dm, prop(prop(x, :sampler), :adtype); any_mode = false)
    end
    method isa VI && _check_enzyme_reverse_param_times(dm, get(method.turing_kwargs, :adtype, nothing); any_mode = false)
    return nothing
end

# Forward-mode gradient cost grows with the square of the free-parameter count. Above this
# count a fit with the default adtype names the reverse-mode option once (#716). A `Ref` so
# tests can lower it.
const _REVERSE_MODE_HINT_THRESHOLD = Ref(1000)

# "Default" means an `AutoForwardDiff()` adtype: the methods store only the value, so an
# explicitly passed `AutoForwardDiff()` cannot be told apart and also gets the message.
function _hint_reverse_mode(dm::DataModel, method, constants)
    m = _base_method(method)
    m isa Union{MLE, MAP, Pooled, PooledMap, VEM, MCEM, MCEMMAP, Laplace, FOCEI, SAEM, SAEMMAP, GHQuadrature} || return nothing
    m.adtype isa Optimization.AutoForwardDiff || return nothing
    θt = get_θ0_transformed(get_fixed(get_model(dm)))
    cn = keys(_as_namedtuple(constants))
    n = length(θt) - sum((length(getproperty(θt, k)) for k in cn if hasproperty(θt, k)); init = 0)
    n > _REVERSE_MODE_HINT_THRESHOLD[] || return nothing
    name = nameof(typeof(m))
    head = "$(name) fit with $(n) free parameters uses forward-mode AD (adtype = AutoForwardDiff(), the default), whose gradient cost grows with the square of the parameter count."
    if m isa Union{Laplace, FOCEI}
        @info head * " If most of them enter only random-effects distributions (for example network weights in a random-effect mean), reverse mode is much faster: load Enzyme (`using Enzyme`) and pass `adtype = Optimization.AutoEnzyme()` to $(name)."
    elseif m isa Union{MLE, MAP, Pooled, PooledMap, VEM, MCEM, MCEMMAP, SAEM, SAEMMAP}
        @info head * " Reverse mode is usually much faster here: load Enzyme (`using Enzyme`) and pass `adtype = Optimization.AutoEnzyme()` to $(name)."
    else
        @info head * " $(name) has no reverse-mode option; MLE, MAP, Pooled, PooledMap, VEM, SAEM, MCEM, Laplace and FOCEI accept `adtype = Optimization.AutoEnzyme()`."
    end
    return nothing
end

function _check_enzyme_reverse_param_times(dm::DataModel, adtype; any_mode::Bool = true)
    if adtype isa Optimization.OptimizationBase.DifferentiationInterface.SecondOrder
        _check_enzyme_reverse_param_times(dm, adtype.inner; any_mode)
        return _check_enzyme_reverse_param_times(dm, adtype.outer; any_mode)
    end
    adtype isa Optimization.AutoEnzyme || return nothing
    any_mode || nameof(typeof(adtype.mode)) !== :ForwardMode || return nothing
    model = get_model(dm)
    calls = _param_time_calls(model)
    isempty(calls) && return nothing
    plan = get_closed_form_plan(dm)
    isempty(get_formulas_crossings(get_formulas(model))) && (_cf_is_whole(plan) || !is_cf_eligible(plan)) &&
        return nothing
    throw(
        ArgumentError(
            "adtype = AutoEnzyme() gives biased gradients for formulas that read an ODE state at a " *
                "parameter-dependent time ($(join(string.(calls), ", "))) in models with crossing " *
                "nodes or an ODE system solved partly in closed form: the gradient is taken in " *
                "reverse mode, for optimizers also with `mode = Enzyme.Forward`. Use " *
                "AutoForwardDiff() (the default), or `closed_form = :off` in `set_solver_config` " *
                "for a model without crossing nodes."
        )
    )
end

# Only serial and threaded evaluation are implemented; others used to run serially
# without notice (#497).
function _check_serialization(s, option::AbstractString = "serialization")
    s isa Union{SciMLBase.EnsembleSerial, SciMLBase.EnsembleThreads} && return nothing
    throw(
        ArgumentError(
            "$(option) = $(nameof(typeof(s)))() is not supported; use EnsembleSerial() or EnsembleThreads()."
        )
    )
end

# A typo or a method option passed to `fit_model` otherwise fails as a multi-screen
# "unsupported keyword" MethodError from the estimator (#465). MCMC and VI slurp
# `kwargs...`, so their keywords are checked against the extension implementations.
@once function _check_fit_kwargs(dm::DataModel, method, args, kwargs::NamedTuple)
    any(a -> a isa FittingMethod, args) &&
        throw(ArgumentError("Several methods that run one after the other are passed as a tuple, e.g. fit_model(dm, (SAEM(), Laplace()))."))
    method isa Union{Laplace, FOCEI, Pooled, PooledMap} || _check_re_correlation(dm, nameof(typeof(method)))
    m = _base_method(method)
    f = m isa GHQuadrature ? _fit_model_scalar :
        m isa MCMC ? _mcmc_fit_impl : m isa VI ? _vi_fit_impl : _fit_model
    decl = try
        Base.kwarg_decl(which(f, Tuple{typeof(dm), typeof(m), map(typeof, args)...}))
    catch
        return nothing
    end
    any(k -> endswith(string(k), "..."), decl) && return nothing
    name = nameof(typeof(m))
    # VI ignores `constants_re`; MCMC has nothing to fix on a model without random effects.
    if (m isa VI || (m isa MCMC && isempty(get_re_names(get_random(get_model(dm)))))) &&
            !isempty(get(kwargs, :constants_re, NamedTuple()))
        throw(
            ArgumentError(
                "fit_model: $(name) does not support `constants_re` for this model" *
                    (m isa VI ? " (VI is fixed-effects only)." : " (it has no random effects).")
            )
        )
    end
    for k in keys(kwargs)
        k in decl && continue
        hint = if k in (:optim_kwargs, :optimizer, :adtype, :lb, :ub, :ignore_model_bounds)
            " `$(k)` is an option of the method: pass it to the constructor, e.g. `$(name)(; $(k) = ...)`."
        elseif k === :constants_re
            " $(name) does not support `constants_re`."
        elseif k in (:n_samples, :n_adapt, :max_iter) && (m isa MCMC || m isa VI)
            " `$(k)` is an option of the method: pass it in `turing_kwargs`, e.g. `$(name)(; turing_kwargs = ($(k) = ...,))`."
        else
            ""
        end
        throw(
            ArgumentError(
                "fit_model: unsupported keyword `$(k)` for $(name).$(hint) Supported keywords: $(join(sort(string.(decl)), ", "))."
            )
        )
    end
    return nothing
end

# Type-stable varying-covariate row construction. Building rows from
# `Pair{Symbol, Any}` vectors gives every row the abstract type `NamedTuple`, which
# forces dynamic dispatch at each `calculate_formulas_obs` call site (and breaks
# Enzyme reverse mode). Going through the NamedTuple structure keeps row types concrete.
@inline _vary_value_at(v::AbstractVector, idx::Int) = v[idx]
@inline _vary_value_at(v::NamedTuple, idx::Int) = _covariate_vector_at(v, idx)

@inline function _vary_row(vary::NamedTuple, dyn::NamedTuple, t_obs, idx::Int)
    t_val = hasproperty(vary, :t) ? vary.t[idx] : t_obs[idx]
    rest = Base.structdiff(vary, NamedTuple{(:t,)})
    vals = map(v -> _vary_value_at(v, idx), rest)
    # A time column declared as `t = DynamicCovariate()` must not replace the row time.
    return merge((t = t_val,), vals, Base.structdiff(dyn, NamedTuple{(:t,)}))
end

function _varying_at(dm::DataModel, ind::Individual, idx::Int, t_obs)
    return _vary_row(get_vary(get_series(ind)), get_dyn(get_series(ind)), t_obs, idx)
end

@inline function _needs_rowwise_random_effects(
        dm::DataModel, idx::Int; obs_only::Bool = true
    )
    get_de(get_model(dm)) !== nothing && return false
    # over the tuple of effects: a lookup by name is a run-time field access per likelihood call
    return any(values(get_re_group_info(dm).index_by_individual)) do re_info
        !allequal(obs_only ? re_info.unique_pos_obs[idx] : re_info.unique_pos_all[idx])
    end
end

@inline function _row_random_effects_at(
        dm::DataModel,
        idx::Int,
        row_idx::Int,
        η_ind::NamedTuple,
        rowwise_re::Bool;
        obs_only::Bool = true
    )
    return _row_random_effects_at(
        dm, idx, row_idx, ComponentArray(η_ind), rowwise_re; obs_only = obs_only
    )
end

function _row_random_effects_at(
        dm::DataModel,
        idx::Int,
        row_idx::Int,
        η_ind::ComponentArray,
        rowwise_re::Bool;
        obs_only::Bool = true
    )
    rowwise_re || return η_ind
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return η_ind
    ind = get_individuals(dm)[idx]
    info = get_re_group_info(dm).index_by_individual
    nt_pairs = Pair{Symbol, Any}[]
    for re in re_names
        η_re = getproperty(η_ind, re)
        nlevels = length(getfield(get_re_groups(ind), re))
        if nlevels <= 1
            push!(nt_pairs, re => η_re)
            continue
        end
        re_info = getfield(info, re)
        positions = obs_only ? re_info.unique_pos_obs[idx] : re_info.unique_pos_all[idx]
        push!(nt_pairs, re => η_re[positions[row_idx]])
    end
    return ComponentArray(NamedTuple(nt_pairs))
end

# ---------------------------------------------------------------------------------
# Per-individual rowwise-η template: the row-η ComponentArray has the SAME axes for
# every row of a given individual (only the selected values differ), so hot row
# loops derive the axes once — via the generic boxing path above on the first
# iterated row — and then fill a fresh flat vector per row. This replaces the
# per-row `Pair{Symbol,Any}[]` + `ComponentArray(NamedTuple)` construction
# (measured ~1.9 KB / 1.8 μs per row) with a single typed-vector fill.
# ---------------------------------------------------------------------------------
struct _RowREFill{A}
    axs::A
    len::Int
end

function _row_re_template(
        dm::DataModel, idx::Int, first_row::Int,
        η_ind::ComponentArray; obs_only::Bool = true
    )
    proto = _row_random_effects_at(dm, idx, first_row, η_ind, true; obs_only = obs_only)
    return _RowREFill(getaxes(proto), length(proto))
end

function _row_random_effects_fill(
        dm::DataModel, idx::Int, row_idx::Int,
        η_ind::ComponentArray, tmpl::_RowREFill; obs_only::Bool = true
    )
    re_names = get_re_names(get_random(get_model(dm)))
    ind = get_individuals(dm)[idx]
    info = get_re_group_info(dm).index_by_individual
    vals = Vector{eltype(η_ind)}(undef, tmpl.len)
    pos = 1
    for re in re_names
        η_re = getproperty(η_ind, re)
        nlevels = length(getfield(get_re_groups(ind), re))
        sel = if nlevels <= 1
            η_re
        else
            re_info = getfield(info, re)
            positions = obs_only ? re_info.unique_pos_obs[idx] :
                re_info.unique_pos_all[idx]
            η_re[positions[row_idx]]
        end
        if sel isa Number
            vals[pos] = sel
            pos += 1
        else
            for k in eachindex(sel)
                vals[pos] = sel[k]
                pos += 1
            end
        end
    end
    return ComponentArray(vals, tmpl.axs)
end

# Flat positions in `η_ind` of each row's η (column `r` for row `r`), in the layout of
# `_row_random_effects_fill`. Built once per call with one dynamic step per RE, so the
# row loops gather η by index instead of re-selecting it through `Symbol` lookups (#529).
function _row_re_index_map(
        dm::DataModel, idx::Int, η_ind::ComponentArray, tmpl::_RowREFill, n_rows::Int
    )
    re_names = get_re_names(get_random(get_model(dm)))
    ind = get_individuals(dm)[idx]
    info = get_re_group_info(dm).index_by_individual
    pos_ca = ComponentArray(collect(1:length(η_ind)), getaxes(η_ind))
    row_map = Matrix{Int}(undef, tmpl.len, n_rows)
    p = 1
    for re in re_names
        nlevels = length(getfield(get_re_groups(ind), re))
        positions = nlevels <= 1 ? nothing : getfield(info, re).unique_pos_obs[idx]
        p = _row_re_index_fill!(row_map, p, getproperty(pos_ca, re), positions)
    end
    return row_map
end

function _row_re_index_fill!(row_map::Matrix{Int}, p::Int, blk, positions)
    width = 0
    for r in axes(row_map, 2)
        sel = positions === nothing ? blk : blk[positions[r]]
        if sel isa Number
            row_map[p, r] = sel
            width = 1
        else
            for k in eachindex(sel)
                row_map[p + k - 1, r] = sel[k]
            end
            width = length(sel)
        end
    end
    return p + width
end

# Row-η axes and `row_map` of one individual for the layout `K` (axes type) of `η_ind`.
struct _RowRELayout{K, AX}
    axs::AX
    row_map::Matrix{Int}
end

# Layout of individual `idx`, built once per layout of `η_ind` and kept in `cache.row_re`:
# the template comes from the boxing path above (#529).
function _row_re_layout(dm::DataModel, idx::Int, η_ind::ComponentArray, cache, n_rows::Int)
    K = typeof(getaxes(η_ind))
    ent = cache.row_re[idx]
    ent isa _RowRELayout{K} && return ent
    tmpl = _row_re_template(dm, idx, 1, η_ind; obs_only = true)
    row_map = _row_re_index_map(dm, idx, η_ind, tmpl, n_rows)
    ent = _RowRELayout{K, typeof(tmpl.axs)}(tmpl.axs, row_map)
    cache.row_re[idx] = ent
    return ent
end

# The cached layout when its row axes are those of the data model's row template (one value
# per random effect), else `nothing`. The entry type is then known statically, so the lookup
# is a type-tag check instead of dynamic calls on the `Any` cache slot, and the row loop is
# dispatched statically (#529, #582).
@inline function _row_re_static_layout(dm::DataModel, idx::Int, η_ind::ComponentArray, cache, n_rows::Int)
    row_axs = getaxes(get_row_template(get_laplace_cache(get_re_group_info(dm))))
    L = _RowRELayout{typeof(getaxes(η_ind)), typeof(row_axs)}
    ent = cache.row_re[idx]
    ent isa L && return ent
    ent = _row_re_layout(dm, idx, η_ind, cache, n_rows)
    return ent isa L ? ent : nothing
end

@inline function _row_re_gather(
        η_ind::ComponentArray, axs, row_map::Matrix{Int}, r::Int,
        vals = Vector{eltype(η_ind)}(undef, size(row_map, 1))
    )
    @inbounds for k in axes(row_map, 1)
        vals[k] = η_ind[row_map[k, r]]
    end
    return ComponentArray(vals, axs)
end

mutable struct _LLCache{H, M, S, A, O, K, P, V, SA, DT, EC, CF, SL, XO, TW}
    helpers::H
    model_funs::M
    solver_cfg::S
    alg::A
    ode_args::O
    ode_kwargs::K
    prob_templates::P
    vary_cache::V
    saveat_cache::SA
    # per-individual tstops of a dense solve (`_ll_dense_tstops`), `nothing` without a DE or
    # with `saveat_cache`; built here, outside the differentiated solve
    dense_tstops::DT
    event_cbs::EC
    # per-individual `_RowRELayout` of the rowwise path (`_row_re_layout`), filled lazily
    # like `prob_templates`
    row_re::Vector{Any}
    # `nothing` when not eligible: a numerical solve then compiles without the closed-form code
    closed_form_plan::CF
    # state layout as a type (`Val(layout)`) for vector-valued states, `nothing` otherwise:
    # the RHS then indexes with compile-time constants (type-stable, Enzyme-friendly)
    state_layout::SL
    # `false` when formulas read states at parameter-dependent times (`x(t - τ)`): the
    # time partials refer to inputs that dual compression drops
    dual_compress::Bool
    # formulas read states at parameter-dependent times: Enzyme solves stop there (#568)
    ptime_stops::Bool
    # `_re_kink_possible(dm)`, read per batch: the RE types have no concrete type (#595)
    re_kink::Bool
    # likewise `_edge_possible(dm)`, and whether a mode can lie outside the support or on an
    # edge of it (`_dev_edge_mode`, #589)
    re_edge::Bool
    re_support::Bool
    # θ- and b-independent FOCEI data per cache slot: observed values per batch and the
    # ForwardDiff configs of its Gauss-Newton steps (`_focei_memo!`, focei.jl; #529)
    focei_memo::Dict{Any, Any}
    # per (row-batched call, individual): stacked evaluation verified (`_rowbatch_verify`, #406)
    rowbatch_ok::Matrix{Bool}
    # per site of each kind: stacked across individuals (`_xstack_verify`, #406), or nothing
    xstack_ok::XO
    # `precision = Float32` (#412): `(dm32, cache32)`, the Float32 twin the likelihood is
    # evaluated on (`_ll_twin`); `nothing` otherwise
    twin::TW
    # FOCE log-joint (#457): the Laplace-family log f takes each outcome's dispersion at the
    # random-effects prior mean (`_foce_data_logf`, focei.jl); set by `_with_foce`
    foce::Bool
end
const LikelihoodCache = _LLCache

@inline _is_foce(c::_LLCache) = c.foce
@inline _is_foce(c::AbstractVector) = !isempty(c) && _is_foce(first(c))
@inline _is_foce(::Any) = false
# Shallow copy with the FOCE flag set (buffers shared, as when passing `c` itself).
_with_foce(c::_LLCache, foce::Bool) = c.foce == foce ? c :
    _LLCache(ntuple(i -> getfield(c, i), fieldcount(typeof(c)) - 1)..., foce)
_with_foce(c::AbstractVector, foce::Bool) = [_with_foce(x, foce) for x in c]

@inline get_helpers(c::_LLCache) = c.helpers
@inline get_model_funs(c::_LLCache) = c.model_funs
@inline get_solver_cfg(c::_LLCache) = c.solver_cfg
@inline get_alg(c::_LLCache) = c.alg
@inline get_ode_args(c::_LLCache) = c.ode_args
@inline get_ode_kwargs(c::_LLCache) = c.ode_kwargs
@inline get_prob_templates(c::_LLCache) = c.prob_templates
@inline get_vary_cache(c::_LLCache) = c.vary_cache
@inline get_saveat_cache(c::_LLCache) = c.saveat_cache
@inline get_event_cbs(c::_LLCache) = c.event_cbs
@inline get_closed_form_plan(c::_LLCache) = something(c.closed_form_plan, _NO_CLOSED_FORM)

# `_is_hmm_dist` (the 7 HMM-family outcome types) is defined in
# distributions/outcomes/_HMMSimulationUtils.jl.
#
# The row loops below take the outcome columns from the keys `C` of `obs_series` (built from
# `get_obs_cols(dm)` in that order) and unroll over them. Looking fields up with a Symbol
# from the runtime `Vector{Symbol}` is dynamic and boxes as soon as two outcomes have
# different distribution types.
@generated function _row_has_hmm_dist(obs, ::NamedTuple{C}) where {C}
    ex = false
    for col in C
        ex = :($ex || _is_hmm_dist(getproperty(obs, $(QuoteNode(col)))))
    end
    return ex
end

@inline function _ll_saveat(cache::_LLCache, idx::Int, ind::Individual)
    cache.saveat_cache === nothing && return get_saveat(ind)
    return cache.saveat_cache[idx]
end

# Per-individual solver options (`saveat`/`save_everystep`/`dense` and `callback`)
# are baked into the cached problem TEMPLATE's kwargs instead of the solve call:
# a rooted object (saveat Vector, callback) inside the solve-kwargs NamedTuple trips
# Enzyme's reverse rule-argument classification, which either asserts
# (`roots_activep != activep`) or — in deeper call contexts — silently corrupts the
# adjoint gradient by ~1%. With the options on the problem, the per-call solve
# kwargs stay scalar-only and the rule classifies correctly. All of these options
# are evaluation-constant per individual, so template caching remains sound; call
# kwargs still take precedence over problem kwargs, so `ode_kwargs` overrides keep
# working (overriding `saveat` through `ode_kwargs` reintroduces the rooted-kwargs
# hazard for Enzyme reverse, but is unchanged for FD/forward use).
#
# These are function barriers for the same reason as before: `ind.saveat` /
# `ind.callbacks` come out of the abstractly-typed `Individual` storage, so the
# kwargs NamedTuples must be built behind a dispatch boundary to stay concrete
# (keeps the Bool method of `_ode_normalize_verbose` statically dead).
# `tstops` always merged (empty vector when the DE reads no dynamic covariate): a
# conditional merge would make the return a Union of two NamedTuple types, which is the
# shape the comment above says breaks Enzyme.
@inline function _ll_prob_kwargs(cb, saveat_use, tstops, maxiters)
    base = saveat_use === nothing ? (dense = true, tstops = tstops, maxiters = maxiters) :
        (saveat = saveat_use, save_everystep = false, dense = false, tstops = tstops, maxiters = maxiters)
    return cb === nothing ? base : merge(base, (callback = cb,))
end

# A dense solve also steps onto the observation times and the formula times known per row
# (constant offsets; `known`: covariate and constant-expression times), so states are read
# at saved points: Enzyme's reverse solve rule drops the cotangent of the interpolation
# stages, which biased the gradient.
function _ll_dense_tstops(dm::DataModel, idx::Int, ind::Individual, known)
    model = get_model(dm)
    de = get_de(model)
    offsets, _ = get_formulas_time_offsets(
        get_formulas(model), get_de_states(de), get_de_signals(de)
    )
    tvals = _get_col(get_df(dm), get_time_col(dm))[get_obs_rows(get_row_groups(dm))[idx]]
    t0, t1 = get_tspan(ind)
    ts = copy(get_tstops(ind))
    for t in tvals, off in (isempty(offsets) ? (0.0,) : offsets)
        τ = Float64(t + off)
        t0 < τ <= t1 && push!(ts, τ)
    end
    if !isempty(known)
        vary, dyn = get_vary(get_series(ind)), get_dyn(get_series(ind))
        for k in eachindex(tvals)
            vrow = _vary_row(vary, dyn, tvals, k)
            for a in known
                τ = _formula_time_value(a, vrow, get_const_cov(ind))
                τ isa Union{Real, AbstractVector{<:Real}} || continue
                for s in τ
                    t0 < s <= t1 && push!(ts, Float64(s))
                end
            end
        end
    end
    return sort!(unique!(ts))
end

# Enzyme reverse (#568): the problem with the parameter-dependent formula times of the
# current parameters added to its stops, so `_de_param_read` reads them at saved points.
# The times come from a primal solve, on which the formulas run with recording accessors.
# Enzyme-inactive (NoLimitsEnzymeCoreExt): the stops are constants of the solve.
function _ll_ptime_prob(dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache, @nospecialize(prob), u0, p, events, compiled, eager::Bool)
    reset = events === nothing ? nothing : _CrossingReset((), Base.RefValue{Bool}[], (), events)
    sol = _ll_ode_solve_baked(cache, remake(prob; u0 = u0, p = p), reset; eager = eager)
    reset === nothing || reset()
    SciMLBase.successful_retcode(sol) || return prob
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    ts = Float64[]
    is_acc(a) = a isa DEStateAccessor || a isa DESignalAccessor
    racc = map(a -> is_acc(a) ? _DETimeRecorder(a, ts) : a, get_de_accessors_builder(get_de(model))(sol, compiled))
    vary, dyn = get_vary(get_series(ind)), get_dyn(get_series(ind))
    for k in eachindex(vary.t)
        try
            calculate_formulas_obs(model, θ, η_ind, get_const_cov(ind), _vary_row(vary, dyn, vary.t, k), racc)
        catch err
            _is_numeric_error(err) || rethrow()
        end
    end
    return remake(prob; tstops = _ll_ptime_merge(prob.kwargs[:tstops], ts, get_tspan(ind)))
end

# `stops` plus the times in the span that are not within `_de_stop_tol` of another stop.
# ponytail: O(stops x times) scan, per individual
function _ll_ptime_merge(stops, times, (t0, t1))
    out = collect(Float64, stops)
    for τ in sort(times)
        (t0 < τ <= t1 && τ - t0 > _de_stop_tol(τ)) || continue
        any(s -> abs(s - τ) <= _de_stop_tol(τ), out) || push!(out, τ)
    end
    return sort!(out)
end

# Time arguments of state/signal calls that are known per row without being a constant
# offset of `t` (`x(t + dt)` with `dt` a covariate), see `_formula_time_queries`.
function _ll_known_time_args(dm::DataModel)
    model = get_model(dm)
    de = get_de(model)
    queries = _formula_time_queries(model, get_de_states(de), get_de_signals(de), get_covariates(model))
    return unique!(reduce(vcat, (q[3] for q in queries); init = Any[]))
end

function _ll_build_prob_template(f!_use, u0, tspan, p_flat, cb, saveat_use, tstops, maxiters)
    kw = _ll_prob_kwargs(cb, saveat_use, tstops, maxiters)
    return ODEProblem{true, SciMLBase.FullSpecialize}(f!_use, u0, tspan, p_flat; kw...)
end

# Right-hand side whose type depends on the number type `T` only, so that all models share the
# compiled solvers. Other argument types (the solver's own duals) take the dynamic call of `raw`.
struct _ErasedRHS{T}
    fw::DiffEqBase.FunctionWrapper{Nothing, Tuple{Vector{T}, Vector{T}, Vector{T}, Float64}}
    raw::Any
end
_ErasedRHS{T}(raw) where {T} = _ErasedRHS{T}(
    DiffEqBase.FunctionWrapper{Nothing, Tuple{Vector{T}, Vector{T}, Vector{T}, Float64}}(raw), raw
)
@inline (w::_ErasedRHS{T})(du::Vector{T}, u::Vector{T}, p::Vector{T}, t::Float64) where {T} = w.fw(du, u, p, t)
(w::_ErasedRHS)(du, u, p, t) = (w.raw(du, u, p, t); nothing)
_flat_rhs_layout(w::_ErasedRHS) = _flat_rhs_layout(w.raw)

struct _ErasedReset
    f::Any
end
(r::_ErasedReset)() = (r.f === nothing || r.f(); nothing)

# The template with new values and, for dual numbers, the erased right-hand side; as before within Enzyme.
# Plain numbers keep the inlined right-hand side: a wrapped call costs about 12 ns more, up to a third of a solve.
function _ll_solver_prob(@nospecialize(prob), u0::Vector{T}, p::Vector{T}) where {T}
    (T === Float64 || _nl_within_enzyme(nothing)) && return remake(prob; u0 = u0, p = p)
    return _ll_erased_prob(_ErasedRHS{T}(prob.f.f), u0, map(Float64, prob.tspan), p, prob.kwargs)
end
_ll_solver_prob(@nospecialize(prob), u0, p) = remake(prob; u0 = u0, p = p)
# Plain numbers with a rare solver (stiffness probe, stiff pair): stored code as well.
_ll_erase(prob) = prob
_ll_erase(prob::ODEProblem{Vector{Float64}, <:Any, true, Vector{Float64}}) =
    _ll_erased_prob(_ErasedRHS{Float64}(prob.f.f), prob.u0, map(Float64, prob.tspan), prob.p, prob.kwargs)

# Without events a callback that never fires, so that there is one problem type with and without doses.
_ll_erased_prob(f::_ErasedRHS, u0, tspan, p, kw) =
    ODEProblem{true, SciMLBase.FullSpecialize}(f, u0, tspan, p; merge((; callback = _NO_EVENTS_CB), NamedTuple(kw))...)

# `eager`: the solve has infusions, whose rates callbacks mutate, so lazy (Vern)
# interpolants would read the final rates (#479).
# `cache`: an `_LLCache`, or the solver settings alone (`_ss_solver`)
function _ll_ode_solve_baked(cache, prob, reset! = nothing; eager::Bool = false)
    solve_kwargs = _ode_solve_kwargs(
        cache.solver_cfg.kwargs, cache.ode_kwargs, NamedTuple()
    )
    sc = (
        stiffness_check = cache.solver_cfg.stiffness_check,
        fallback_kwargs = cache.solver_cfg.fallback_kwargs,
    )
    # separate calls keep each branch type-stable
    eager && return _solve_with_fallback(
        prob, _eager_interpolant(cache.alg), _eager_interpolant(cache.solver_cfg.fallback_alg),
        cache.ode_args, reset!; sc..., solve_kwargs...
    )
    return _solve_with_fallback(
        prob, cache.alg, cache.solver_cfg.fallback_alg, cache.ode_args, reset!;
        sc..., solve_kwargs...
    )
end

# Restores the crossing records and the infusion rates (both mutated by callbacks) of a
# failed first attempt or a stiffness probe before the next solve.
struct _CrossingReset{R, T, E}
    refs::R          # Ref{T} receiving the crossing time (or `nothing` for :rootval)
    fireds::Vector{Base.RefValue{Bool}}
    tinits::T
    events::E        # EventCallbacks or nothing
end
_CrossingReset(refs, fireds, tinits) = _CrossingReset(refs, fireds, tinits, nothing)
function (cr::_CrossingReset)()
    for k in eachindex(cr.fireds)
        cr.fireds[k][] = false
        cr.refs[k][] = cr.tinits[k]
    end
    cr.events === nothing ||
        _has_infusions(cr.events) && copyto!(get_infusion_rates(cr.events), get_init_infusion_rates(cr.events))
    return nothing
end

# One-shot warning flags, reset per `fit_model` call. Atomics rather than the logger's
# own `maxlog`: these sites fire from inside threaded regions, and `maxlog`
# bookkeeping mutates an unsynchronized Dict in the logger.
# ponytail: one warning per fit, not a rate. Per-fit counters if users need the rate.
# A ForwardDiff failure inside an Rmath-backed `logpdf` surfaces as an opaque
# `MethodError: Float64(::ForwardDiff.Dual)` from deep inside the optimizer (#326). One
# gradient at the start point turns that into an actionable message, and it builds the
# same specialization the optimizer needs anyway (`_objective_gradient`).
#
# Only a Dual argument counts as the cause: the same call with Float64 in place of each
# Dual must have a method. A wrong arity or a non-callable object whose type merely
# carries Dual parameters is a different user error.
@inline function _is_forwarddiff_dual_methoderror(err)
    err isa MethodError || return false
    any(_is_dual_arg, err.args) || return false
    return hasmethod(err.f, Tuple{map(_undual_argtype, err.args)...})
end

_is_dual_arg(a) = a isa ForwardDiff.Dual || a isa AbstractArray{<:ForwardDiff.Dual}
_undual_argtype(a) = a isa ForwardDiff.Dual ? Float64 :
    a isa AbstractArray{<:ForwardDiff.Dual} ? Array{Float64, ndims(a)} : Core.Typeof(a)

# Gradient of the objective `obj(z, p)` with the tag that the optimizer's own gradient has
# (`Tag(obj, eltype(z))`, DifferentiationInterface). With another tag Julia would compile the
# whole objective again for this call.
function _objective_gradient(obj, z)
    cfg = _fd(ForwardDiff.GradientConfig, nothing, z, ForwardDiff.Chunk(z), ForwardDiff.Tag(obj, eltype(z)))
    return _fd(ForwardDiff.gradient, z -> obj(z, SciMLBase.NullParameters()), z, cfg, Val(false))
end

function _probe_forwarddiff_objective(obj, adtype, z0, method)
    adtype isa Optimization.AutoForwardDiff || return nothing
    try
        _objective_gradient(obj, z0)
    catch err0
        # threaded likelihoods wrap the MethodError in TaskFailed/CompositeException (#484)
        err = _nl_unwrap_exception(err0)
        _is_forwarddiff_dual_methoderror(err) || rethrow(err0)
        throw(_not_forwarddiff_error(method, err))
    end
    return nothing
end

# Shared message for a Dual MethodError from the likelihood (#484). Only the methods
# without random effects can switch every derivative to `adtype`.
function _not_forwarddiff_error(method, err)
    m = _base_method(method)
    name = nameof(typeof(m))
    advice = m isa Union{MLE, MAP, Pooled, PooledMap} ?
        "Pass `adtype = Optimization.AutoFiniteDiff()` (or another non-ForwardDiff " *
        "backend) to $(name), or use a differentiable distribution." :
        "$(name) takes ForwardDiff derivatives of the likelihood in the random effects " *
        "or parameters whatever `adtype` is, so it cannot fit this model. Use a " *
        "differentiable outcome, or a model without random effects fitted by MLE/MAP " *
        "with AutoFiniteDiff."
    return ArgumentError(
        "$(name): the model's likelihood is not ForwardDiff-differentiable. Common " *
            "causes are an Rmath-backed distribution (NoncentralT, NoncentralF, " *
            "NoncentralChisq, NoncentralBeta, StudentizedRange) receiving an estimated " *
            "parameter, a copula with a marginal such as Chisq, InverseGamma or FDist, whose " *
            "cdf has no derivatives, or a `Float64(...)` conversion of an estimated parameter " *
            "in the model. $(advice) The original error was: $(_brief_error_message(err))"
    )
end

const _WARNED_SOLVE_DROP = Threads.Atomic{Bool}(false)
const _WARNED_NUMERIC_ERROR = Threads.Atomic{Bool}(false)

# A soft tree whose leaf values are all equal sits at a symmetry saddle: the output is
# `Σ P(leaf) * v`, so `∂output/∂split = v * ∂(Σ P)/∂split = 0` exactly, and a gradient-based
# optimizer can never move the splits — it reports success having trained a constant. The
# package's own init is random, so this state only arises from a hand-written start
# (`θ0.Γ .= 0` to warm-start at the identity correction).
function _warn_degenerate_soft_trees(dm::DataModel, θ_start)
    params = get_params(get_model(dm).fixed.fixed)
    bad = Tuple{Symbol, Int, Float64}[]
    for name in keys(params)
        p = getfield(params, name)
        p isa SoftTreeParameters || continue
        v = θ_start === nothing ? p.value : getproperty(θ_start, name)
        n_leaf = p.n_output * 2^p.depth
        # Leaves are stored as `vec(leaf_values)` with shape (n_output, 2^depth), and the
        # saddle is per output row: a row that is constant zeroes the split gradient even
        # when other rows hold a different constant (#304).
        leaves = reshape(
            @view(v[(length(v) - n_leaf + 1):end]), p.n_output, 2^p.depth
        )
        any(o -> all(isequal(leaves[o, 1]), @view(leaves[o, :])), 1:p.n_output) || continue
        push!(bad, (name, n_leaf, Float64(leaves[1, 1])))
    end
    isempty(bad) && return nothing
    # One warning per fit naming every tree; runs once per fit_model call, outside threads (#471).
    names = join(string.(first.(bad)), ", ")
    name, n_leaf, _ = first(bad)
    @warn "Soft tree(s) $(names) start with constant leaf values within an output row. The split parameters have exactly zero gradient there, so a gradient-based optimizer cannot train them and the tree stays a constant (absorbed into the surrounding model). Give the leaves a small zero-mean spread instead, e.g. `θ0.$(name)[(end - $(n_leaf) + 1):end] .= 0.05 .* [(-1.0)^i for i in 1:$(n_leaf)]`, which keeps the output unchanged while making the splits trainable."
    return nothing
end

# Hidden states that all start with the same emission distribution are a symmetry saddle as well: the
# likelihood does not depend on the transitions there and the gradient does not separate the states.
function _warn_equal_hidden_states(dm::DataModel, θ_start, constants)
    cols = _saem_hmm_outcome_names(dm)
    isempty(cols) && return nothing
    θ = copy(θ_start === nothing ? get_params(dm; scale = :untransformed) : θ_start)
    try
        _apply_constants!(θ, constants)
        η = _build_mean_eta(dm, θ)
        rows(i) = obs_distributions(dm, i, θ, isempty(η) ? η : η[i]; hmm_filter = false)
        filter!(c -> all(i -> all(r -> allequal(getproperty(r, c).emission_dists), rows(i)), eachindex(get_individuals(dm))), cols)
    catch
        return nothing      # the fit reports a start that cannot be evaluated
    end
    isempty(cols) && return nothing
    @warn "All hidden states of $(join(cols, ", ")) start with the same emission distribution. The gradient cannot separate equal states, so the fit can stay there and still report convergence. Give the states different start values (`theta_0_untransformed`), for example quantiles of the data."
    return nothing
end

# A fit whose objective never became finite (`Inf`, or the RE path's infeasibility wall)
# leaves the optimizer on a flat surface, so the returned "estimates" are the starting
# values. Name the individuals whose contribution is -Inf so the culprit is visible.
# `moved`: the objective was finite during the fit, only not at the estimate.
function _warn_nonfinite_fit(dm::DataModel, θu, label::AbstractString; moved::Bool = false)
    ids = try
        cache = build_ll_cache(dm; serialization = SciMLBase.EnsembleSerial())
        cache1 = cache isa Vector ? first(cache) : cache
        lp = get_laplace_cache(get_re_group_info(dm))
        template = lp === nothing ? nothing : get_eta_template(lp)
        η = template === nothing ? ComponentArray() : template
        [
            string(_individual_id(dm, i)) for i in eachindex(get_individuals(dm))
                if !isfinite(_loglikelihood_individual(dm, i, θu, η, cache1))
        ]
    catch
        String[]
    end
    culprit = isempty(ids) ? "" :
        " Individual(s) with a -Inf log-likelihood contribution at the returned parameters ($(get_primary_id(dm))): $(join(ids, ", "))."
    bounded = _bounded_support_res(dm, θu)
    isempty(bounded) || (
        culprit *= " Random effect(s) $(join(string.(bounded), ", ")) have bounded support, so Laplace/FOCEI modes can sit on the support boundary where the objective is infinite; use GHQuadrature or an unbounded reparameterisation."
    )
    moved && (@warn "$(label): the objective was finite during the fit, but is not at the estimate with the empirical Bayes modes solved afresh there, so it is reported as Inf and the fit is marked as not converged.$(culprit) Refit from other starting values."; return nothing)
    @warn "$(label): the objective never became finite, so the optimizer saw a constant value everywhere and stopped without moving. The returned parameters are the starting values, NOT estimates.$(culprit) Check for observations large enough to overflow the residual, observations outside the support of their outcome distribution, out-of-domain `log`/`sqrt`/`^` in @formulas or @DifferentialEquation, and a random-effect distribution whose mean is undefined at the start (FOCE). For Laplace/FOCEI, empirical Bayes modes on the support boundary of a bounded random-effect distribution, or an indefinite empirical Bayes Hessian, also make the objective infinite; GHQuadrature or an unbounded reparameterisation of the random effect avoids this."
    return nothing
end

# Random effects whose distribution at θu has a finite support edge (truncated, Uniform,
# Gamma, LogNormal, Beta); multivariate and flow REs define no minimum and are skipped (#478).
function _bounded_support_res(dm::DataModel, θu)
    isempty(get_re_names(get_random(get_model(dm)))) && return Symbol[]
    dists = try
        build_re_dists(get_model(dm), θu, get_const_cov(first(get_individuals(dm))))
    catch
        return Symbol[]
    end
    out = Symbol[]
    for re in keys(dists)
        d = getproperty(dists, re)
        b = try
            isfinite(minimum(d)) || isfinite(maximum(d))
        catch
            false
        end
        b && push!(out, re)
    end
    return out
end

# Post-fit checks that a Success retcode does not establish (bounded REs, data or weight
# scale far from the start, saturated transforms). Returns the corrected `converged`.
# `f`/`g` evaluate the objective and its gradient on the optimizer scale `z`.
@once function _postfit_converged(
        converged, label::AbstractString, dm::DataModel, optimizer;
        niter = missing, f = nothing, g = nothing, z = nothing, lb = nothing, ub = nothing,
        θt_start = nothing, θt_hat = nothing, stalled::Bool = false, reasons = nothing
    )
    # `reasons`: a vector that receives why the returned flag is false (#646)
    note(r) = reasons === nothing || push!(reasons, r)
    # Derivative-free and Optimisers.jl rules do not stop on a small gradient.
    gradient_based = SciMLBase.requiresgradient(optimizer) &&
        !(optimizer isa Optimisers.AbstractRule)
    zero_iter = gradient_based && niter isa Integer && niter == 0 &&
        !_postfit_stationary(g, z; scale = _weight_scale(dm))
    # A failed line search (`stalled`, #646) at a noise-limited objective is the usual stop at
    # an optimum: the probes below decide. Any other failed retcode stands.
    stalled = stalled && converged === false && gradient_based && f !== nothing && !zero_iter
    # A failed retcode can still return the start values silently (GHQuadrature, NaN gradient).
    if converged !== true && !stalled
        zero_iter && @warn "$(label): the optimizer made zero iterations and stopped without success, so the returned parameters are the start values (a NaN gradient at the start has this effect). Check the objective gradient at the start."
        zero_iter && note("the optimizer made zero iterations")
        return converged
    end
    # Fminbox stops a derivative-free optimizer after few barrier rounds (#492).
    fminbox_dfo = lb !== nothing && _is_fminbox_dfo(optimizer)
    ws = _weight_scale(dm)
    problems = String[]
    if zero_iter
        push!(problems, "the optimizer made zero iterations, so the returned parameters are the start values (a NaN gradient at the start, e.g. from a truncated random-effect distribution or an ODE solve that fails with its derivatives, has this effect; Laplace accepts `nan_recovery = :fd`)")
    elseif (gradient_based || fminbox_dfo) && f !== nothing
        msg = with_logger(NullLogger()) do
            _postfit_descent_problem(f, g, z, lb, ub; scale = ws, along_gradient = stalled)
        end
        msg === nothing || push!(problems, msg)
    end
    θt_hat === nothing || append!(problems, _postfit_param_problems(dm, θt_start, θt_hat))
    isempty(problems) && return true
    foreach(note, problems)
    stalled && return false   # no success was reported: nothing to correct
    @warn "$(label): the optimizer reported success, but $(join(problems, "; ")). The fit is marked as not converged."
    return false
end

# Optim.jl stopped because its line search found no acceptable step, also after the reset to
# the steepest-descent direction (not at an iteration, time or evaluation limit). A second phase
# (newton_end.jl) keeps the `original` of the first and has its own limit.
function _ls_stalled(sol)
    hasproperty(sol, :retcode) && sol.retcode == SciMLBase.ReturnCode.MaxIters && return false
    o = hasproperty(sol, :original) ? sol.original : nothing
    return hasproperty(o, :stopped_by) && get(o.stopped_by, :ls_failed, false) === true
end

# Holds the log records meant for `parent` until it is known whether the fit round that made
# them is kept.
struct _HeldLogs{L <: Logging.AbstractLogger} <: Logging.AbstractLogger
    parent::L
    records::Vector{Any}
end
_HeldLogs() = _HeldLogs(Logging.current_logger(), Any[])
Logging.min_enabled_level(h::_HeldLogs) = Logging.min_enabled_level(h.parent)
Logging.shouldlog(h::_HeldLogs, args...) = Logging.shouldlog(h.parent, args...)
Logging.catch_exceptions(h::_HeldLogs) = Logging.catch_exceptions(h.parent)
Logging.handle_message(h::_HeldLogs, args...; kwargs...) = (push!(h.records, (args, kwargs)); nothing)
_release_logs(h::_HeldLogs) = foreach(((a, kw),) -> Logging.handle_message(h.parent, a...; kw...), h.records)

# Zero iterations from a stationary start is a converged fit; without a gradient it is unknown.
function _postfit_stationary(g, z; scale = 1.0)
    (g === nothing || z === nothing) && return false
    gz = try
        with_logger(() -> g(z), NullLogger())
    catch
        return false
    end
    return all(isfinite, gz) && maximum(abs, gz; init = 0.0) <= 1.0e-3 * scale
end

# Per individual: batch weight times likelihood weight.
_ind_wvs(dm::DataModel) = [_ind_wv(dm, i) for i in eachindex(get_individuals(dm))]

# A common weight factor below 1 scales the objective down; the post-fit tolerances follow
# it (#459). Capped at 1 so large weights do not loosen the checks.
_weight_scale(dm::DataModel) = min(1.0, _mean_weight(dm))
function _mean_weight(dm::DataModel, ws = nothing)
    _no_weights(dm) && return 1.0
    pos = [x for x in (ws === nothing ? _ind_wvs(dm) : ws) if x > 0]
    return isempty(pos) ? 1.0 : sum(pos) / length(pos)
end
# Common weight factor of a marginal likelihood. `likelihood_weights` count up to 1 only: the
# random-effect density stays unweighted, so larger ones do not scale the whole objective.
_marginal_weight(dm::DataModel) = _mean_weight(
    dm, [_ind_weight(dm, i) * min(1.0, _ind_lik_weight(dm, i)) for i in eachindex(get_individuals(dm))]
)

@once function _warn_small_weights(dm::DataModel)
    _no_weights(dm) && return nothing
    wmax = maximum(_ind_wvs(dm); init = 0.0)
    0 < wmax < 1.0e-6 &&
        @warn "All DataModel weights are below 1e-6 (`weights` times `likelihood_weights` per individual, largest $(wmax)). The objective shrinks by the same factor, so optimizer tolerances can stop the fit near its start. Estimates do not depend on a common weight factor; rescale the weights, e.g. to mean 1."
    return nothing
end

@once function _postfit_descent_problem(f, g, z, lb, ub; scale = 1.0, along_gradient::Bool = false)
    # ponytail: >= 2 objective evaluations per coordinate; skipped for large models (NN,
    # soft-tree, spline) where that cost matters. A directional probe would scale better.
    length(z) > 50 && !along_gradient && return nothing
    f0 = f(z)
    isfinite(f0) || return along_gradient ? "the objective at the returned point is not finite" : nothing
    gz = try
        g(z)
    catch
        nothing
    end
    gz !== nothing && any(isnan, gz) &&
        return "the gradient at the returned point is NaN (Laplace accepts `nan_recovery = :fd`)"
    tol = 1.0e-3 * scale + 1.0e-8 * abs(f0)
    fsafe(x) = try
        f(x)
    catch
        Inf
    end
    # After a failed line search: the direction it tried last, the negative gradient, with
    # the largest coordinate moved by 1e-6 ... 1.
    if along_gradient
        (gz !== nothing && all(isfinite, gz)) ||
            return "the gradient at the returned point is not finite"
        gmax = maximum(abs, gz; init = 0.0)
        for step in (gmax > 0 ? 10.0 .^ (-6:0) : ())
            zt = z .- (step / gmax) .* gz
            lb === nothing || (zt = clamp.(zt, lb, ub))
            ft = fsafe(zt)
            ft < f0 - tol && return _postfit_descent_msg(f0 - ft)
        end
        length(z) > 50 && return nothing
    end
    # Coordinate-wise, without trusting the gradient: a location parameter left far from
    # the data scale has a tiny gradient but a large decrease up to steps of ~1e6.
    # A direction is followed while the objective does not rise, which includes a flat one
    # (a saturated transform); a better basin beyond a ridge is not searched.
    for i in eachindex(z), s in (-1.0, 1.0)
        fprev = f0
        for step in 10.0 .^ (-4:7)
            zt = copy(z)
            zt[i] += s * step
            lb === nothing || (zt[i] = clamp(zt[i], lb[i], ub[i]))
            ft = fsafe(zt)
            ft < f0 - tol && return _postfit_descent_msg(f0 - ft)
            isfinite(ft) || break
            ft > fprev && break
            fprev = ft
        end
    end
    return nothing
end

_postfit_descent_msg(gain) = "the objective still decreases by $(round(gain; sigdigits = 3)) away from the returned point, so it is not a local minimum (check the data scale against the start values, or the size of the likelihood weights)"

@once function _postfit_param_problems(dm::DataModel, θt_start, θt_hat)
    problems = String[]
    params = get_params(get_model(dm).fixed.fixed)
    free = θt_start === nothing ? keys(params) : Tuple(propertynames(θt_start))
    re_syms = _pooled_re_dist_syms(get_model(dm))
    log_scalars = [
        n for n in keys(params)
            if getfield(params, n) isa RealNumber && getfield(params, n).scale === :log
    ]
    for n in free
        p = getfield(params, n)
        if p isa Union{ProbabilityVector, DiscreteTransitionMatrix} &&
                p.scale in (:stickbreak, :stickbreakrows)
            zmax = maximum(abs, getproperty(θt_hat, n); init = 0.0)
            zmax > 30 &&
                push!(problems, "stick-break coordinate(s) of $(n) saturated (|z| = $(round(zmax; sigdigits = 3)) > 30), where the gradient vanishes numerically and a probability is pinned near 0 or 1")
        end
        # An RE scale started near 0 sits on the pooled stationary point (gradient ~ ω²).
        if θt_start !== nothing && n in re_syms && n in log_scalars
            t0 = getproperty(θt_start, n)
            t1 = getproperty(θt_hat, n)
            others = [getproperty(θt_hat, m) for m in log_scalars if m != n && !(m in re_syms)]
            isempty(others) && continue
            # A start at the optimum (a restart from the estimate) moves no parameter.
            moved = any(
                m -> m != n &&
                    maximum(abs, getproperty(θt_hat, m) .- getproperty(θt_start, m); init = 0.0) >= 1.0e-3,
                free
            )
            if moved && abs(t1 - t0) < 1.0e-3 && t1 < maximum(others) + log(1.0e-3)
                push!(problems, "the random-effect scale $(n) = $(round(exp(t1); sigdigits = 3)) stayed at its start value, far below the other scale parameters; a start near zero is a stationary point of the marginal likelihood, so restart with a larger $(n)")
            end
        end
    end
    return problems
end

@inline function _reset_numeric_warnings!()
    _WARNED_SOLVE_DROP[] = false
    _WARNED_NUMERIC_ERROR[] = false
    return nothing
end

# A dropped solve returns `nothing`, which the callers turn into a -Inf likelihood: the
# optimizer needs a value, not an exception. Warn once so the drop is not invisible — a
# fit can otherwise report `Inf` with no hint that most of its solves aborted.
function _ll_drop_solve(retcode)
    if !Threads.atomic_cas!(_WARNED_SOLVE_DROP, false, true)
        retcode === :no_steady_state && return @warn "No steady state for a person with SS = 1 " *
            "(repeated doses do not settle, or an amount never changes, such as free plus bound " *
            "receptor: write one of the states as the total minus the others); the log-likelihood " *
            "is -Inf at this parameter/random-effect value. Warned once per fit."
        @warn "ODE solve failed (retcode $(retcode)); the log-likelihood is -Inf at this " *
            "parameter/random-effect value. If the fit behaves badly, " * (
            retcode == SciMLBase.ReturnCode.Unstable ?
                "check that the right-hand side and its derivatives are finite, also at the first " *
                "time and for states of 0 (there `t^(k - 1)` with `k <= 1` and `x^h` with `h < 2` " *
                "are not). More steps or a stiff solver rarely help." :
                "raise the step budget or use a stiff solver, e.g. set_solver_config(model; " *
                "alg=AutoTsit5(Rodas5P(); dtfac = 1), kwargs=(; maxiters=10^5))."
        ) * " Warned once per fit."
    end
    return nothing
end

# Failed solve continued by `k` (see `_ll_solve_de`): `nothing` for the bare accessors,
# a -Inf of the likelihood's type for the row continuation, which keeps the likelihood
# a concrete value instead of a `Union{Nothing, T}`.
_ll_failed(k, retcode) = (_ll_drop_solve(retcode); _ll_failed_value(k))
_ll_failed_value(::Any) = nothing

# ── Hybrid closed-form / numerical solve (decoupled-subset mixing) ───────────
# When only a self-contained linear subset of states is closed-form eligible
# (`plan.cf_states ⊊ 1:n`), solve that subset analytically and integrate the rest
# numerically with a reduced RHS that reads the closed-form states at each `t`.

# Reduced out-of-place RHS over the numerical states `n_idx`, plus an appended
# clock state τ (`dτ/dt = 1`). Time enters only through τ (a state), so the reduced
# problem is autonomous — this avoids the stiff-solver time-gradient AD that would
# otherwise nest Dual numbers (the excluded closed-form states are read at τ, and
# the full RHS is evaluated at τ). The closed-form block values are recomputed at τ
# (not looked up on the grid) so their τ-derivative is exact for the solver Jacobian.
struct _CFReducedRHS{F, C, S}
    f::F
    compiled::C
    L_sol::S
    cf_states::Vector{Int}
    n_idx::Vector{Int}
    n::Int
    tend::Float64
end
function (r::_CFReducedRHS)(dw, w, p, t)
    nN = length(r.n_idx)
    # The integrated clock can round past the span end, where dynamic covariates
    # cannot be extrapolated.
    τ = min(w[nN + 1], r.tend)
    L = r.L_sol
    Lvals = _cf_state_vector(L.mode, L.seg_A, L.seg_t, L.seg_x0, L.seg_b, τ)
    u = similar(w, r.n)
    @inbounds for a in 1:nN
        u[r.n_idx[a]] = w[a]
    end
    @inbounds for a in eachindex(r.cf_states)
        u[r.cf_states[a]] = Lvals[a]
    end
    du = r.f(u, r.compiled, τ)
    @inbounds for a in 1:nN
        dw[a] = du[r.n_idx[a]]
    end
    @inbounds dw[nN + 1] = one(eltype(w))
    return nothing
end

# Solution-shaped combiner: closed-form subset + numerical remainder, indexed by
# global state number. Routes each state to its solver via a precomputed map.
struct _CFHybridSolution{L, N}
    L_sol::L
    N_sol::N
    is_L::Vector{Bool}
    local_idx::Vector{Int}
end
@inline function (s::_CFHybridSolution)(t; idxs::Integer)
    return s.is_L[idxs] ? s.L_sol(t; idxs = s.local_idx[idxs]) :
        _de_state_at(s.N_sol, s.local_idx[idxs], t)
end
SciMLBase.successful_retcode(s::_CFHybridSolution) = SciMLBase.successful_retcode(s.N_sol)
_de_start_time(s::_CFHybridSolution) = _de_start_time(s.N_sol)
_de_end_time(s::_CFHybridSolution) = _de_end_time(s.N_sol)

function _cf_hybrid_solve(
        model, compiled, u0, tspan, saveat, plan::ClosedFormPlan,
        alg, ode_args, solve_kwargs, solver_cfg; tstops = Float64[], knots = Float64[]
    )
    cf = get_cf_states(plan)
    n = get_cf_n(plan)
    n_idx = [i for i in 1:n if !(i in cf)]
    L_sol = _closed_form_solve_de(
        model, compiled, u0, tspan, saveat, float(tspan[1]), get_cf_mode(plan); idxs = cf, knots = knots
    )
    L_sol === nothing && return _ll_drop_solve(:closed_form_failed)
    # Append the clock state τ(0) = t0 (see `_CFReducedRHS`).
    u0N = vcat(collect(u0)[n_idx], float(tspan[1]))
    g! = _CFReducedRHS(get_de_f(get_de(model)), compiled, L_sol, cf, n_idx, n, float(tspan[2]))
    # Problem-level `tstops` (dynamic-covariate knots), so `ode_kwargs` can still override.
    prob = ODEProblem(g!, u0N, tspan, nothing; tstops = tstops, maxiters = _ode_maxiters(length(tstops)))
    kw = saveat === nothing ? merge(solve_kwargs, (; dense = true)) :
        merge(solve_kwargs, (; saveat = saveat, save_everystep = false, dense = false))
    N_sol = _solve_with_fallback(
        prob, alg, solver_cfg.fallback_alg, ode_args;
        stiffness_check = solver_cfg.stiffness_check,
        fallback_kwargs = solver_cfg.fallback_kwargs, kw...
    )
    SciMLBase.successful_retcode(N_sol) || return _ll_drop_solve(N_sol.retcode)
    is_L = fill(false, n)
    local_idx = zeros(Int, n)
    for (a, gi) in enumerate(cf)
        is_L[gi] = true
        local_idx[gi] = a
    end
    for (a, gi) in enumerate(n_idx)
        local_idx[gi] = a
    end
    return _CFHybridSolution(L_sol, N_sol, is_L, local_idx)
end

# Pick the closed-form path once the caller has verified the plan applies
# (`plan.eligible`, and either whole-system or event-free for the partial case).
function _cf_dispatch_solve(
        model, compiled, u0, tspan, saveat, plan::ClosedFormPlan,
        events, alg, ode_args, solve_kwargs, solver_cfg; tstops = Float64[], knots = Float64[]
    )
    _cf_is_whole(plan) && return _closed_form_solve_de(
        model, compiled, u0, tspan, saveat, float(tspan[1]),
        get_cf_mode(plan); events = events, knots = knots
    )
    return _cf_hybrid_solve(
        model, compiled, u0, tspan, saveat, plan, alg, ode_args, solve_kwargs, solver_cfg;
        tstops = tstops, knots = knots
    )
end

# Shared DE-solve scaffolding for the per-individual evaluators
# (`_loglikelihood_individual`, `_resid_stats_individual*`, the FOCEI obs
# collectors, and the CV row collector). `pre` is the precomputed preDE
# NamedTuple — row-constant, reused for the compile context and the initial
# state instead of being re-derived inside each call. Returns the sol_accessors
# NamedTuple, or `nothing` when the solve failed.
# Shared per-individual solve preamble for `_ll_solve_de` (estimation, flat-p tail) and
# `_solve_dense_individual` (plotting, dense tail): builds the compile context, compiles the
# DE, forms u0 from `pre`, and extracts the event callback + infusion rates. The divergent
# solve tails (flat-p templates + saveat + crossings vs dense) stay at each call site.
@inline function _solve_preamble(
        dm::DataModel, ind::Individual, θ, η_ind, pre, helpers, model_funs, events,
        layout_hint = nothing, dyn = get_dyn(get_series(ind))
    )
    model = get_model(dm)
    const_cov = get_const_cov(ind)
    pc = (;
        fixed_effects = θ,
        random_effects = η_ind,
        constant_covariates = const_cov,
        varying_covariates = merge(
            (t = get_vary(get_series(ind)).t[1],), dyn
        ),
        helpers = helpers,
        model_funs = model_funs,
        preDE = pre,
    )
    # vector-valued states: flat u0 plus the state layout, carried in `compiled`
    # (`layout_hint`: the cache's type-level layout, used instead of the runtime one)
    u0, states = _de_split_init(_initial_state_with_pre(model, θ, η_ind, const_cov, pre))
    compiled = _de_with_states(
        get_de_compiler(get_de(model))(pc), _de_pick_layout(layout_hint, states)
    )
    cb = nothing
    infusion_rates = nothing
    if events !== nothing
        _de_check_events_layout(u0, events)
        _apply_initial_events!(u0, events)
        cb = get_callback(events)
        # empty without infusions: reads at parameter times need to know (`_RKSol`)
        infusion_rates = _has_infusions(events) ? get_infusion_rates(events) : Float64[]
    end
    cb = _de_add_switches(cb, compiled.funs)
    return compiled, u0, cb, infusion_rates
end

# Dual compression of the ODE solve, per dual level. Under ForwardDiff the solve
# carries one dual level per nested AD pass (e.g. (θ_o, b) outermost and two b levels
# inside it in the one-pass kernel; two b levels in the inner Newton Hessian), each
# with one partial per differentiated input of that pass (N_l of them). The solution
# depends on those inputs only through the packed DE parameters and the initial state
# s_1..s_K. At level l, let the active scalars be the s_k whose level-l value
# value^(l-1)(s_k) has a nonzero partial (m_l of them). Write
#     s_k = value(s_k) + ε_1·P1_k,  value(s_k) = value²(s_k) + ε_2·P2_k,  ...
# (P_l,k: the level-l partials of value^(l-1)(s_k), in the original inner types). The
# ODE is solved on
#     s'_k = value^L(s_k) + η_1[k] + η_2[k] + ... + η_L[k]
# (η_l: m_l unit seeds on level l with the same tag, one per active scalar, zero for
# the inactive ones; levels deeper than L untouched), and every state read is mapped
# back by substituting η_l[k] = ε_l·P_l,k level by level, innermost first:
#     ∂x/∂ε_l,n = Σ_k (∂x/∂η_l,k) · P_l,k[n]      (products in the inner dual arithmetic).
# The substitution turns s' into s exactly (the decomposition above is exact and η_l
# carries the ε_l factor, so the η_l-products dropped by the compressed arithmetic
# vanish), and forward mode is a truncated Taylor composition, so for a fixed step
# sequence this equals the uncompressed propagation up to floating-point reassociation.
# Level l is re-seeded for every l <= L, where L is the deepest level with m_l < N_l:
# re-seeding with constant unit seeds moves all deeper-level content into the values,
# which the deeper levels then compress. The solver sees tags of its own at every level,
# `_dual_expand` restores the original ones, and the
# expansion multiplies only quantities of one level with each other (also for the
# same-tag levels of `ForwardDiff.hessian`). The adaptive error norm of DiffEqBase
# includes the dual partials, so the accepted steps can differ from the uncompressed
# solve at the solver-tolerance level; the result is the exact derivative of one
# adaptive solve (steps held fixed, as before), and value, gradient and Hessian rows of
# one evaluation still come from that single solve.
@inline _outer_partials_zero(x::ForwardDiff.Dual) = all(_all_zero, ForwardDiff.partials(x))
@inline _all_zero(x::Real) = iszero(x)
@inline _all_zero(x::ForwardDiff.Dual) =
    _all_zero(ForwardDiff.value(x)) && all(_all_zero, ForwardDiff.partials(x))

# Slots carried as layout constants must not hold duals (they would bypass compression).
@inline _layout_dual_free(layout::NamedTuple) = all(_slot_dual_free, values(layout))
@inline _slot_dual_free(::Union{DEVarSlot, DEVarNamed}) = true
@inline _slot_dual_free(::DEVarConst{<:Union{Bool, Integer, AbstractArray{Bool}, AbstractString, Symbol}}) = true
@inline _slot_dual_free(_) = false

# Per level, outermost first: (pos, P) with pos[j] = position of input j among the
# active inputs of that level (0 = inactive) and P the level partials of the active ones.
_dual_levels(xs) = ()
function _dual_levels(xs::Vector{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N}
    pos = zeros(Int, length(xs))
    P = ForwardDiff.Partials{N, V}[]
    @inbounds for j in eachindex(xs)
        _outer_partials_zero(xs[j]) && continue
        push!(P, ForwardDiff.partials(xs[j]))
        pos[j] = length(P)
    end
    return ((pos, P), _dual_levels(V[ForwardDiff.value(x) for x in xs])...)
end
_npartials(::Vector{ForwardDiff.Partials{N, V}}) where {N, V} = N

# The blocks of the exact Hessian (laplace_hess.jl) are small: compressing them would save little
# and compile a solver for every combination of active counts.
_hess_block(::Type) = false
_hess_block(::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N} = Tg <: ForwardDiff.Tag{_TagHessX} || _hess_block(V)

_ode_dual_compress(u0, p) = nothing
function _ode_dual_compress(u0::Vector{D}, p::Vector{D}) where {D <: ForwardDiff.Dual}
    _hess_block(D) && return nothing
    xs = vcat(u0, p)
    lv = _dual_levels(xs)
    L = 0
    for (l, (_, P)) in enumerate(lv)
        length(P) < _npartials(P) && (L = l)
    end
    lvL = lv[1:L]
    # A level with no active input keeps one all-zero seed: solvers reject Dual{T,V,0} (#408).
    return xs, length(u0), lvL, map(l -> Val(max(length(l[2]), 1)), lvL)
end

# Within the solve every level carries a tag that depends on the inner number type only, so the
# solver code depends on the numbers of partials and not on the function being differentiated.
@inline _solve_retag(x::Real) = x
@inline function _solve_retag(x::ForwardDiff.Dual)
    y = _solve_retag(ForwardDiff.value(x))
    return ForwardDiff.Dual{ForwardDiff.Tag{_TagSolve, typeof(y)}}(
        y, ForwardDiff.Partials(map(_solve_retag, ForwardDiff.partials(x).values))
    )
end
@inline _solve_untag(::Type, y::Real) = y
@inline _solve_untag(::Type{ForwardDiff.Dual{Tg, V, N}}, y::ForwardDiff.Dual) where {Tg, V, N} =
    ForwardDiff.Dual{Tg}(
    _solve_untag(V, ForwardDiff.value(y)),
    ForwardDiff.Partials(map(v -> _solve_untag(V, v), ForwardDiff.partials(y).values))
)
# Number type of the solve for the numbers of partials `ns`, outermost level first.
_solve_dual() = Float64
_solve_dual(n::Int, ns::Int...) = (V = _solve_dual(ns...); ForwardDiff.Dual{ForwardDiff.Tag{_TagSolve, V}, V, n})

# Compressed input j: unit seed (or zero) on each of the levels in `lv`, deeper levels kept.
@inline _dual_seed(x, ::Tuple{}, ::Tuple{}, j) = _solve_retag(x)
@inline function _dual_seed(
        x::ForwardDiff.Dual{Tg}, lv::Tuple, ms::Tuple{Val{m}, Vararg{Any}}, j
    ) where {Tg, m}
    inner = _dual_seed(ForwardDiff.value(x), Base.tail(lv), Base.tail(ms), j)
    Vc = typeof(inner)
    k = @inbounds first(lv)[1][j]
    seed = ForwardDiff.Partials{m, Vc}(ntuple(i -> i == k ? one(Vc) : zero(Vc), Val(m)))
    return ForwardDiff.Dual{ForwardDiff.Tag{_TagSolve, Vc}}(inner, seed)
end

# Function barrier: the counts m_l are runtime values, so the compressed types are
# known only here. Returns the type-erased solution (`nothing` on failure), so the
# caller's continuation does not cross this dynamic call.
function _ll_solve_compressed(
        cache::_LLCache, @nospecialize(prob), xs, nu, lv, ms, reset; eager::Bool = false
    )
    xc = [_dual_seed(xs[j], lv, ms, j) for j in eachindex(xs)]
    sol = _ll_ode_solve_baked(
        cache, _ll_solver_prob(prob, xc[1:nu], xc[(nu + 1):end]), reset; eager = eager
    )
    SciMLBase.successful_retcode(sol) || return _ll_drop_solve(sol.retcode)
    return _DualExpandSol{eltype(xs)}(sol, map(l -> l[2], lv))
end

# Solution wrapper read by the DE accessors: states come back with the original partials.
# Type-erased to the original dual type `Y`: the compressed types depend on the runtime
# counts m_l, which vary between individuals and chunks, and would otherwise give every
# caller (`_ll_rows_obs`, formulas) one heavy specialization per sparsity pattern.
struct _DualExpandSol{Y}
    sol::Any
    P::Any    # per compressed level: partials (∂s_k/∂ε_l) of its m_l active scalars
end

# Expand the levels of `Ps` (outermost first), innermost first.
@inline _dual_expand(::Type{Y}, ::Tuple{}, y) where {Y} = _solve_untag(Y, y)
@inline function _dual_expand(::Type{ForwardDiff.Dual{Tg, V, N}}, Ps::Tuple{Any, Vararg{Any}}, y::ForwardDiff.Dual) where {Tg, V, N}
    P = first(Ps)
    rest = Base.tail(Ps)
    g = ForwardDiff.partials(y)
    acc = zero(eltype(P))
    @inbounds for k in eachindex(P)
        acc = acc + P[k] * _dual_expand(V, rest, g[k])
    end
    return ForwardDiff.Dual{Tg}(_dual_expand(V, rest, ForwardDiff.value(y)), acc)
end

@inline _de_state_at(w::_DualExpandSol{Y}, idx, t) where {Y} =
    _dual_expand_at(Y, w.sol, w.P, idx, t)::Y
@inline _de_state_at(w::_DualExpandSol{Y}, idx::AbstractUnitRange, t) where {Y} =
    _dual_expand_at(Y, w.sol, w.P, idx, t)::Vector{Y}
_de_start_time(w::_DualExpandSol) = _de_start_time(w.sol)
_de_end_time(w::_DualExpandSol) = _de_end_time(w.sol)
_dual_expand_at(::Type{Y}, sol, P, idx, t) where {Y} = _dual_expand(Y, P, _de_state_at(sol, idx, t))
_dual_expand_at(::Type{Y}, sol, P, idx::AbstractUnitRange, t) where {Y} =
    map(y -> _dual_expand(Y, P, y), _de_state_at(sol, idx, t))

# Steady-state doses. The state x before the dose solves x = F(x),
# F = flow over one dosing interval after the dose: Newton in Float64 (repeated doses after a
# step into negative states), then one chord step x <- x + (I - F'(x*))^-1 (F(x) - x) per dual
# level, each adding one order of derivatives. A state that no equation reads and that only adds up
# (slope 1 on itself) has no steady state and keeps its initial value. With an amount that never
# changes (a total), I - F' is singular: no steady state is returned.
struct _SSTag end
_ss_depth(::Type) = 0
_ss_depth(::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N} = 1 + _ss_depth(V)

function _ss_segment(cache, f!, x::Vector{S}, p, len) where {S}
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(
        f!, x, (0.0, len), p; saveat = [len], save_everystep = false, dense = false, maxiters = 100_000
    )
    cmp = _ode_dual_compress(x, p)
    if cmp !== nothing
        xs, nu, lv, ms = cmp
        w = _ll_solve_compressed(cache, prob, xs, nu, lv, ms, nothing)
        w === nothing && return nothing
        return S[_de_state_at(w, i, len) for i in eachindex(x)]
    end
    sol = _ll_ode_solve_baked(cache, prob, nothing)
    SciMLBase.successful_retcode(sol) || return nothing
    return sol.u[end]
end

# One interval after the dose; rates is zero for a bolus.
function _ss_interval(cache, f!, x, p, ss, rates)
    if ss.rate == 0.0
        x = copy(x)
        x[ss.cmt] += ss.amt
        return _ss_segment(cache, f!, x, p, ss.ii)
    end
    dur = ss.amt / ss.rate
    y = _ss_segment(cache, _with_infusion(f!, rates), x, p, dur)
    (y === nothing || dur >= ss.ii) && return y
    return _ss_segment(cache, f!, y, p, ss.ii - dur)
end

# (x*, kept states, lu(I - F'(x*))), or nothing without a steady state.
function _ss_newton(cache, f!, x0::Vector{Float64}, p::Vector{Float64}, ss, rates; tol = 1.0e-8)
    n = length(x0)
    s0 = sum(abs, x0) + abs(ss.amt)
    x = x0
    k = 0
    for _ in 1:30
        for _ in 1:k
            x = _ss_interval(cache, f!, x, p, ss, rates)
            (x === nothing || !all(isfinite, x)) && return nothing
        end
        k = 0
        xd = [ForwardDiff.Dual{_SSTag}(x[i], ntuple(j -> Float64(i == j), n)) for i in 1:n]
        y = _ss_interval(cache, f!, xd, p, ss, rates)
        y === nothing && return nothing
        J = [ForwardDiff.partials(y[i], j) for i in 1:n, j in 1:n]
        yv = ForwardDiff.value.(y)
        keep = [j for j in 1:n if ss.read[j] || any(i -> abs(J[i, j] - (i == j)) > 1.0e-12, 1:n)]
        # a dosed state that only accumulates has no steady state
        (ss.cmt in keep && all(isfinite, J)) || return nothing
        F = lu(I - J[keep, keep]; check = false)
        issuccess(F) || return nothing
        d = F \ (yv[keep] .- x[keep])
        xn = copy(x)
        xn[keep] .+= d
        (all(isfinite, xn) && sum(abs, xn) < 1.0e6 * s0) || return nothing
        if any(<(-1.0e-3 * maximum(abs, x)), xn) && all(>=(0), x)
            x = copy(x)
            x[keep] .= yv[keep]
            k = 5
            continue
        end
        x = xn
        if maximum(abs, d) <= tol * max(maximum(abs, x), 1.0e-3 * s0)
            # repeated doses reach x only if the spectral radius is below 1
            maximum(abs, LinearAlgebra.eigvals(J[keep, keep])) < 1 - 1.0e-8 || return nothing
            return x, keep, F
        end
    end
    return nothing
end

# For a person with steady-state doses: the state at the integration start and the entries that
# `_ss_reset!` reads at the later doses (`_SSDoses`). A steady-state dose at the start gives the
# steady state before it plus the boluses at the start, which u0 already holds
# (_apply_initial_events!). nothing without a steady state. Every numerical solve goes through here.
function _ss_start(cache, model, compiled, u0, events)
    _nl_enzyme_reverse() &&
        error("Steady-state doses (SS = 1) are not supported with Enzyme. Use ForwardDiff.")
    T = eltype(u0)
    layout, plen = _flat_layout(compiled.vars)
    p = _flat_pack(compiled.vars, layout, plen, T)
    f! = DERHSFlat(get_de_f!(get_de(model)), layout, compiled.funs, _de_states(compiled))
    bolus = zeros(length(u0))
    if get_init_bolus(events) !== nothing
        for (i, v) in get_init_bolus(events)
            bolus[i] += v
        end
    end
    pre = u0 .- bolus
    tail = T[]
    for ss in events.ss.later
        res = _ss_state(cache, f!, pre, p, ss)
        res === nothing && return nothing
        x, keep = res
        append!(tail, x)
        append!(tail, [Float64(j in keep) for j in eachindex(x)])
    end
    events.ss.start === nothing && return u0, tail
    res = _ss_state(cache, f!, pre, p, events.ss.start)
    return res === nothing ? nothing : (first(res) .+ bolus, tail)
end

# (steady state before the dose `ss` with its derivatives, states that have one), or nothing.
function _ss_state(cache, f!, pre::Vector{T}, p::Vector{T}, ss) where {T}
    rates = zeros(length(pre))
    rates[ss.cmt] = ss.rate
    res = _ss_newton(cache, f!, Vector{Float64}(_primal.(pre)), Vector{Float64}(_primal.(p)), ss, rates)
    res === nothing && return nothing
    xs, keep, F = res
    x = copy(pre)
    x[keep] .= xs[keep]
    M = inv(F)
    for _ in 1:_ss_depth(T)
        y = _ss_interval(cache, f!, x, p, ss, rates)
        y === nothing && return nothing
        x[keep] = x[keep] .+ M * (y[keep] .- x[keep])
    end
    return x, keep
end

# For simulation and plots (Float64 solves, no cache), where a missing steady state is an error.
function _ss_start_output(dm::DataModel, idx, compiled, u0, events, ode_args = (), ode_kwargs = NamedTuple())
    model = get_model(dm)
    solver_cfg = get_solver_config(model)
    alg = _resolve_ode_alg(solver_cfg.alg, dm)
    res = _ss_start((; solver_cfg, alg, ode_args, ode_kwargs), model, compiled, u0, events)
    res === nothing &&
        error("No steady state for individual number $(idx) (SS = 1): repeated doses do not settle at these parameter values.")
    x, tail = res
    copyto!(events.ss.states, tail)
    return x
end

# Returns `k(accessors)`, or `_ll_failed_value(k)` when the solve failed (`nothing` for
# the default `k = identity`). `k` runs inside each solve branch, where the accessors are
# concretely typed; the accessors returned to the caller are not (their type differs per
# branch).
function _ll_solve_de(
        dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache, pre, k::K = identity
    ) where {K}
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    events = cache.event_cbs === nothing ? nothing : cache.event_cbs[idx]
    # the interpolants owned by this cache (`_build_vary_cache_individual`): evaluating one can
    # write to it, and concurrent fits share the DataModel's
    dyn, rows = get_dyn(get_series(ind)), cache.vary_cache[idx]
    isempty(dyn) || isempty(rows) || (dyn = NamedTuple{keys(dyn)}(rows[1]))
    compiled, u0, cb, infusion_rates = _solve_preamble(
        dm, ind, θ, η_ind, pre, cache.helpers, cache.model_funs, events,
        cache.state_layout, dyn
    )
    # T must cover the vars eltype too (η/θ can enter the RHS without entering
    # u0) — pack once with the promoted type, reuse for template and remake.
    T = promote_type(eltype(θ), eltype(η_ind), eltype(u0))
    u0_T = eltype(u0) === T ? u0 : T.(u0)
    crossings = get_formulas_crossings(get_formulas(model))
    # Closed-form fast path: diagonal-linear system with no mid-trajectory events
    # (t0 doses already folded into u0). Analytic states over the saveat grid.
    plan = cache.closed_form_plan
    if isempty(crossings) && plan !== nothing && _de_states(compiled) === nothing &&
            (_cf_is_whole(plan) || cb === nothing) && !_has_ss(events)
        saveat_use = _ll_saveat(cache, idx, ind)
        # Dense mode: an empty grid makes a whole closed form evaluate only the times
        # the formulas read, instead of materializing a plotting grid.
        if saveat_use === nothing && _cf_is_whole(plan)
            saveat_use = Float64[]
        end
        sol = _cf_dispatch_solve(
            model, compiled, u0_T, get_tspan(ind), saveat_use, plan,
            events, cache.alg, cache.ode_args,
            _ode_solve_kwargs(cache.solver_cfg.kwargs, cache.ode_kwargs, NamedTuple()),
            cache.solver_cfg; tstops = get_tstops(ind), knots = _get_knots(ind)
        )
        sol === nothing && return _ll_failed(k, :closed_form_failed)
        return _ll_accessors_then(k, get_de_accessors_builder(get_de(model)), sol, compiled)
    end
    # Solve parameters travel as a flat numeric Vector (DERHSFlat adapter):
    # plain-vector `prob.p` is the only carrier Enzyme's reverse adjoint route
    # handles correctly. Same generated RHS kernel — numerically equivalent
    # (ulp-level fp-contraction differences from the changed inlining context
    # can shift adaptive step sequences by ~1e-15; well inside solver tolerance).
    # `funs` (interpolants/model funs/helpers) are evaluation-constant per
    # individual, so caching the adapter inside the problem template is sound.
    # Built only here: the closed-form early-return above needs none of them.
    layout, plen = _flat_layout(compiled.vars)
    f!_use = _with_infusion(
        DERHSFlat(get_de_f!(get_de(model)), layout, compiled.funs, _de_states(compiled)),
        infusion_rates
    )
    p_flat = _flat_pack(compiled.vars, layout, plen, T)
    eager = infusion_rates !== nothing
    if _has_ss(events)
        ss = _ss_start(cache, model, compiled, u0_T, events)
        ss === nothing && return _ll_failed(k, :no_steady_state)
        u0_T = ss[1]
        append!(p_flat, ss[2])
    end
    if isempty(crossings)
        prob = cache.prob_templates === nothing ? nothing : cache.prob_templates[idx]
        # Bool, integer and tuple preDE values sit in the layout and can change with θ and η.
        if prob === nothing || _flat_rhs_layout(prob.f.f) !== layout
            saveat_use = _ll_saveat(cache, idx, ind)
            tstops = (saveat_use === nothing && cache.dense_tstops !== nothing) ?
                cache.dense_tstops[idx] : get_tstops(ind)
            prob = _ll_build_prob_template(
                f!_use, u0, get_tspan(ind), p_flat, cb, saveat_use, tstops, _ode_maxiters(ind)
            )
            if cache.prob_templates !== nothing
                cache.prob_templates[idx] = prob
            end
        end
        cache.ptime_stops && _nl_enzyme_reverse() &&
            (prob = _ll_ptime_prob(dm, idx, θ, η_ind, cache, prob, u0_T, p_flat, events, compiled, eager))
        # outer gradient of a model with networks in the right-hand side (laplace_netode.jl)
        ns = T <: ForwardDiff.Dual ? get(cache.focei_memo, :netsens_ctx, nothing) : nothing
        if ns !== nothing && (ns::_NSCtx).mode !== :off
            w = _ns_hook(ns::_NSCtx, cache, idx, prob, layout, u0_T, p_flat, events)
            return w === nothing ? _ll_failed_value(k) :
                _ll_accessors_then(k, get_de_accessors_builder(get_de(model)), w, compiled)
        end
        return _ll_solve_template(
            cache, prob, layout, u0_T, p_flat, events,
            get_de_accessors_builder(get_de(model)), compiled, k, eager
        )
    end
    # Crossing (time-to-event) models: solver-native event detection. The crossing
    # level depends on θ, so the event callback is rebuilt each solve (not baked into
    # the cached template); each crossing time is recorded during integration and
    # merged into the accessors. No dense solve — events fire during ordinary stepping.
    saveat_use = _ll_saveat(cache, idx, ind)
    state_names = get_de_states(get_de(model))
    n_cross = length(crossings)
    if n_cross == 1 && crossings[1].kind === :time
        # type-stable fast path (the common case, incl. a single apoptosis event):
        # no Vector{Any} / splat, concrete callback.
        spec = crossings[1]
        sidx = _de_flat_state_index(_de_states(compiled), state_names, spec.state)
        c = _crossing_threshold(spec.threshold, θ, pre)
        tinit = spec.tmax === nothing ? convert(T, get_tspan(ind)[2]) :
            convert(T, spec.tmax)
        r = Ref{T}(tinit)
        fired = Ref(false)
        cbk, cbj = _crossing_callbacks(sidx, c, r, fired)
        cbset = cb === nothing ? cbk : SciMLBase.CallbackSet(cbk, cb, cbj)
        prob = ODEProblem{true, SciMLBase.FullSpecialize}(
            f!_use, u0_T, get_tspan(ind), p_flat; _ll_prob_kwargs(cbset, saveat_use, get_tstops(ind), _ode_maxiters(ind))...
        )
        sol = _ll_ode_solve_baked(cache, prob, _CrossingReset((r,), [fired], (tinit,), events); eager = eager)
        SciMLBase.successful_retcode(sol) || return _ll_failed(k, sol.retcode)
        acc = get_de_accessors_builder(get_de(model))(sol, compiled)
        return k(merge(acc, NamedTuple{(spec.name,)}((_crossing_capped(r[], tinit),))))
    end
    return _ll_solve_de_crossings(
        cache, model, compiled, ind, θ, pre, crossings, f!_use, u0_T, p_flat, cb,
        saveat_use, events, eager, T, k
    )
end

# `sol` is a small union of closed-form solution types, or not inferred (template solve):
# `k` then runs on concrete accessors instead of on one boxed value.
@noinline _ll_accessors_then(k::K, builder, sol, compiled) where {K} = k(builder(sol, compiled))

# Template solve of `_ll_solve_de`. Templates are cached in a `Vector{Any}`, so `prob` is
# not inferred; `@nospecialize` keeps this call static. A dynamic call boxes its
# arguments, and `k` holds the DataModel by value (about 1 kB), so `k` crosses at most
# one dynamic call (`_ll_accessors_then`), and none on the compressed dual path.
function _ll_solve_template(
        cache::_LLCache, @nospecialize(prob), layout, u0_T, p_flat, events, builder,
        compiled, k::K, eager::Bool
    ) where {K}
    reset = _ErasedReset(
        events === nothing ? nothing : _CrossingReset((), Base.RefValue{Bool}[], (), events)
    )
    cmp = cache.dual_compress && _layout_dual_free(layout) ?
        _ode_dual_compress(u0_T, p_flat) : nothing
    if cmp !== nothing
        xs, nu, lv, ms = cmp
        w = _ll_solve_compressed(
            cache, prob, xs, nu, lv, ms, reset; eager = eager
        )::Union{Nothing, _DualExpandSol{eltype(p_flat)}}
        w === nothing && return _ll_failed_value(k)
        return k(builder(w, compiled))
    end
    sol = _ll_ode_solve_baked(cache, _ll_solver_prob(prob, u0_T, p_flat), reset; eager = eager)
    SciMLBase.successful_retcode(sol) || return _ll_failed(k, sol.retcode)
    return _ll_accessors_then(k, builder, sol, compiled)
end

# General path: every crossing gets an event callback; a :rootval is 0 when its
# callback fired by the horizon, else the shortfall read off the solution there.
# Kept out of `_ll_solve_de`: its generator would capture `sol` and box it there.
function _ll_solve_de_crossings(
        cache::_LLCache, model, compiled, ind, θ, pre, crossings, f!_use, u0_T, p_flat,
        cb, saveat_use, events, eager::Bool, ::Type{T}, cont::K
    ) where {T, K}
    state_names = get_de_states(get_de(model))
    n_cross = length(crossings)
    sidxs = Vector{Int}(undef, n_cross)
    thr = Vector{Any}(undef, n_cross)
    time_refs = Vector{Any}(undef, n_cross)
    tend = get_tspan(ind)[2]
    cross_cbs = Any[]
    jump_cbs = Any[]
    reset_refs = Any[]
    reset_fireds = Base.RefValue{Bool}[]
    reset_tinits = Any[]
    for k in 1:n_cross
        spec = crossings[k]
        sidx = _de_flat_state_index(_de_states(compiled), state_names, spec.state)
        c = _crossing_threshold(spec.threshold, θ, pre)
        sidxs[k] = sidx
        thr[k] = c
        tinit = spec.kind === :rootval ? convert(T, Inf) :
            spec.tmax === nothing ? convert(T, tend) : convert(T, spec.tmax)
        r = Ref{T}(tinit)
        time_refs[k] = r
        fired = Ref(false)
        push!(reset_refs, r)
        push!(reset_fireds, fired)
        push!(reset_tinits, tinit)
        cbk, cbj = _crossing_callbacks(sidx, c, r, fired)
        push!(cross_cbs, cbk)
        push!(jump_cbs, cbj)
        # a rootval horizon before t_end must be a saved point to read the state there
        h = _crossing_horizon(spec, tend)
        if spec.kind === :rootval && saveat_use !== nothing && h < tend && !(h in saveat_use)
            saveat_use = sort!(vcat(saveat_use, h))
        end
    end
    cbset = if isempty(cross_cbs)
        cb
    elseif cb === nothing
        SciMLBase.CallbackSet(cross_cbs...)
    else
        SciMLBase.CallbackSet(cross_cbs..., cb, jump_cbs...)
    end
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(
        f!_use, u0_T, get_tspan(ind), p_flat; _ll_prob_kwargs(cbset, saveat_use, get_tstops(ind), _ode_maxiters(ind))...
    )
    sol = _ll_ode_solve_baked(
        cache, prob, _CrossingReset(reset_refs, reset_fireds, reset_tinits, events);
        eager = eager
    )
    SciMLBase.successful_retcode(sol) || return _ll_failed(cont, sol.retcode)
    acc = get_de_accessors_builder(get_de(model))(sol, compiled)
    cross_nt = NamedTuple{Tuple(crossings[k].name for k in 1:n_cross)}(
        Tuple(
            crossings[k].kind === :time ? _crossing_capped(time_refs[k][], reset_tinits[k]) :
                _crossing_rootval(sol, sidxs[k], thr[k], _crossing_horizon(crossings[k], tend), time_refs[k][]) for k in 1:n_cross
        )
    )
    return cont(merge(acc, cross_nt))
end

# Every estimator's likelihood routes through here, so this is the one place that turns a
# numeric error raised by the model itself — `log`/`sqrt` of an out-of-domain value in
# @formulas or in the DE right-hand side — into the same -Inf a failed solve gives, rather
# than an exception that kills the fit (the SAEM/MCEM E-step has no handler of its own).
# The guard sits in this thin wrapper, not around the body, so the hot path is untouched.
function _loglikelihood_individual(dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache, rf = nothing)
    _twin_on(cache) && return _ll_twin(idx, θ, η_ind, cache)
    try
        return _lik_weight(dm.likelihood_weights, idx, __loglikelihood_individual(dm, idx, θ, η_ind, cache, rf))
    catch err
        if !_is_numeric_error(err)
            err isa Union{BoundsError, KeyError} && !_nl_within_enzyme(nothing) &&
                _rare(_class_outside)(dm, idx, θ, η_ind, cache)::Bool || rethrow(err)
            return _lik_weight(dm.likelihood_weights, idx, _neg_inf_of(eltype(θ)))
        end
        if !Threads.atomic_cas!(_WARNED_NUMERIC_ERROR, false, true)
            @warn "A numeric error ($(nameof(typeof(err)))) was raised while evaluating " *
                "the likelihood; treating this point as -Inf. The error was: " *
                "$(_brief_error_message(err)). If this is a `log`/`sqrt`/`^` domain issue, " *
                "check those domains in @formulas / @DifferentialEquation. " *
                "Warned once per fit."
        end
        return _lik_weight(dm.likelihood_weights, idx, _neg_inf_of(eltype(θ)))
    end
end
# True when a `LatentClass` of the individual lies outside its classes 1:K, or outside the one class whose
# component a quadrature integrates. Proposals and nodes can get there (prior mass below 1e-6), and a model
# that uses the class as an index then stops.
function _class_outside(dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache)
    dists = _own_re_dists(dm, idx, _symmetrize_psd_params(θ, get_fixed(get_model(dm))), cache)
    return any(Base.pairs(dists)) do (re, d)
        classes = _is_latent_class(d) ? (1:ncomponents(d)) : _is_class_code(d) ? (mean(d),) : nothing
        classes !== nothing && !all(z -> round(z) in classes, getproperty(η_ind, re))
    end
end
# -Inf as a `T` in Float32 fits, so return types stay concrete (#412); Float64 -Inf otherwise.
_neg_inf_of(::Type{T}) where {T} = _acc_real(T) === Float32 ? convert(T, -Inf) : -Inf
# Likelihood weights (`DataModel(...; likelihood_weights)`) are applied in the wrapper above,
# so every objective sees p(y_i | η, θ)^v_i; `_lik_weight` is the identity when unweighted.
# The comment sits here so the wrapper keeps its line numbers (they enter its compiled code).

# `rf`: the RE-free model-function values of this individual at θ (`_refree_values`,
# #406), precomputed once per θ by Laplace-type estimators; `nothing`: computed here.
function __loglikelihood_individual(dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache, rf = nothing)
    if η_ind isa NamedTuple
        η_ind = ComponentArray(η_ind)
    end
    model = get_model(dm)
    rf === nothing && (rf = _refree_values(model.formulas.rowbatch, dm, idx, θ, cache))
    get_de(model) === nothing &&
        return _ll_individual_rows(dm, idx, θ, η_ind, cache, nothing, nothing, rf)
    pre = calculate_prede(model, θ, η_ind, get_const_cov(get_individuals(dm)[idx]), _refree_static(rf))
    T_el = promote_type(eltype(θ), eltype(η_ind))
    # `pre` is not inferred for every preDE block: concrete behind this barrier.
    return convert(T_el, _ll_solve_rows(dm, idx, θ, η_ind, cache, pre, rf))::T_el
end

# The rows run as the solve's continuation, where the accessors are concrete.
_ll_solve_rows(dm, idx, θ, η_ind, cache, pre, rf = nothing) =
    _ll_solve_de(dm, idx, θ, η_ind, cache, pre, _LLRowsK(dm, idx, θ, η_ind, cache, pre, rf))

# Row part of the individual log-likelihood, given the DE accessors (`nothing` without a
# DE) and the preDE values (`nothing`: computed here when needed).
struct _LLRowsK{D, TH, E, C, P, R}
    dm::D
    idx::Int
    θ::TH
    η::E
    cache::C
    pre::P
    rf::R
end
_LLRowsK(dm, idx, θ, η, cache, pre) = _LLRowsK(dm, idx, θ, η, cache, pre, nothing)
(k::_LLRowsK)(sol_accessors) =
    _ll_individual_rows(k.dm, k.idx, k.θ, k.η, k.cache, k.pre, sol_accessors, k.rf)
_ll_failed_value(k::_LLRowsK) = convert(promote_type(eltype(k.θ), eltype(k.η)), -Inf)

function _ll_individual_rows(
        dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache, pre, sol_accessors, rf = nothing
    )
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    vary_cache = cache.vary_cache === nothing ? nothing : cache.vary_cache[idx]

    # Rowwise-varying random effects (multiple RE levels within one individual;
    # only possible for non-DE models) need a per-row η and keep the original
    # per-row path. The common case hoists all row-constant context (preDE,
    # formula ctx, vary rows) out of the loop and runs the rows behind a function
    # barrier, so every row evaluation is statically dispatched and
    # allocation-free instead of boxing through `Any`-inferred dynamic calls.
    if _needs_rowwise_random_effects(dm, idx; obs_only = true)
        return _loglikelihood_individual_rowwise(dm, idx, θ, η_ind, cache, sol_accessors)
    end
    rf === nothing && (rf = _refree_values(model.formulas.rowbatch, dm, idx, θ, cache))
    pre === nothing && (pre = calculate_prede(model, θ, η_ind, const_cov, _refree_static(rf)))
    ctx = (;
        fixed_effects = θ, random_effects = η_ind, prede = pre,
        helpers = cache.helpers, model_funs = cache.model_funs,
    )
    vrows = vary_cache !== nothing ? vary_cache :
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)),
            _get_col(get_df(dm), get_time_col(dm))[obs_rows],
            length(obs_rows)
        )
    rb = _refree_rows(rf)
    sol_acc = sol_accessors === nothing ? NamedTuple() : sol_accessors
    T_el = promote_type(eltype(θ), eltype(η_ind))
    # Where the per-row `obs` is not inferred (e.g. accessors of a crossing model),
    # `_ll_rows_obs` returns `Any`. The value is always a real scalar of type `T_el`;
    # `convert` pins the return so `_loglikelihood_individual` (and `_laplace_logf_batch`)
    # is concrete and callers stop boxing the likelihood. `convert` (not a `::T_el`
    # assert) is AD-safe: under ForwardDiff/Enzyme it is identity when the value is
    # already `T_el` (bit-identical) and a correct zero-partial lift otherwise.
    return convert(
        T_el,
        _ll_rows_obs(
            dm, idx, θ, η_ind, cache, sol_accessors,
            model.formulas.obs, ctx, sol_acc, const_cov, obs_series,
            vrows, get_obs_cols(dm), T_el, rb
        )
    )::T_el
end

# RE-free model-function values of individual `idx` at θ (`_FormulasRowBatch`, #406):
# `rows` (each row site for all rows at once, per-row results) and `static` (row-invariant
# calls), or `nothing` when the model has none.
_refree_values(::Nothing, dm, idx, θ, cache) = nothing
function _refree_values(rb::_FormulasRowBatch, dm::DataModel, idx::Int, θ, cache::_LLCache)
    ind = get_individuals(dm)[idx]
    cc = get_const_cov(ind)
    rows = if rb.rowx === nothing
        nothing
    else
        vrows = cache.vary_cache !== nothing ? cache.vary_cache[idx] :
            _build_vary_cache_individual(
                get_vary(get_series(ind)), get_dyn(get_series(ind)),
                _get_col(get_df(dm), get_time_col(dm))[get_obs_rows(get_row_groups(dm))[idx]],
                length(get_obs_rows(get_row_groups(dm))[idx])
            )
        _rowbatch_values(rb, θ, cc, cache, vrows, idx)
    end
    static = rb.refree === nothing ? nothing : rb.refree(θ, cc, cache.model_funs, cache.helpers)
    return (; rows, static)
end
_refree_rows(::Nothing) = nothing
_refree_rows(rf::NamedTuple) = rf.rows
_refree_static(::Nothing) = nothing
_refree_static(rf::NamedTuple) = rf.static

function _rowbatch_values(rb::_FormulasRowBatch, θ, const_cov, cache, vrows, idx)
    mf, h = cache.model_funs, cache.helpers
    xr = map(_RowBatchX(rb.rowx, θ, const_cov, mf, h), vrows)
    ok = cache.rowbatch_ok
    return _rowbatch_sites(rb.static(θ, const_cov, mf, h), xr, view(ok, :, idx))
end

struct _RowBatchX{F, TH, C, M, H}
    f::F
    θ::TH
    cc::C
    mf::M
    h::H
end
@inline (r::_RowBatchX)(vr) = r.f(r.θ, r.cc, vr, r.mf, r.h)

@inline _rowbatch_col(xr, ::Val{k}) where {k} = [getfield(r, k) for r in xr]

@generated function _rowbatch_sites(st::NamedTuple{K}, xr, ok) where {K}
    vals = [
        :(_model_fun_batch(getfield(st, $(QuoteNode(k)))[1], _rowbatch_col(xr, Val($(QuoteNode(k)))), getfield(st, $(QuoteNode(k)))[2], ok[$j]))
            for (j, k) in enumerate(K)
    ]
    return :(NamedTuple{$K}(($(vals...),)))
end

# Verdicts per (call site, individual) at the initial fixed effects, computed once per
# likelihood cache outside any AD pass, so serial and threaded runs batch the same calls.
# `_ROWBATCH[] = false` turns stacking off (the per-sample path, for tests).
const _ROWBATCH = Ref(true)
function _rowbatch_verify(dm::DataModel, vary_cache)
    model = get_model(dm)
    rb = model.formulas.rowbatch
    n = length(get_individuals(dm))
    (rb === nothing || rb.static === nothing) && return Matrix{Bool}(undef, 0, n)
    _ROWBATCH[] || return fill(false, length(rb.static(get_θ0_untransformed(get_fixed(model)), get_const_cov(get_individuals(dm)[1]), get_model_funs(model), get_helper_funs(model))), n)
    θ0 = get_θ0_untransformed(get_fixed(model))
    mf, h = get_model_funs(model), get_helper_funs(model)
    ok = fill(false, length(fieldnames(typeof(rb.static(θ0, get_const_cov(get_individuals(dm)[1]), mf, h)))), n)
    for i in 1:n
        vrows = vary_cache[i]
        length(vrows) < 2 && continue
        try
            cc = get_const_cov(get_individuals(dm)[i])
            st = rb.static(θ0, cc, mf, h)
            xr = map(_RowBatchX(rb.rowx, θ0, cc, mf, h), vrows)
            for (j, k) in enumerate(keys(st))
                ok[j, i] = _model_fun_stack_ok(st[k][1], [getfield(r, k) for r in xr], st[k][2])
            end
        catch
            # the per-row path reports the error, if it is not specific to stacking
            ok[:, i] .= false
        end
    end
    return ok
end

# ── Cross-individual stacking (#406) ────────────────────────────────────────────────────
# `_refree_table(dm, θ, inds, cache)` evaluates the RE-free model-function calls of the
# individuals `inds` at θ with one `_model_fun_batch` call per (site, f, w, input type and
# size) group over the samples of all of them: the row sites and row-invariant calls of
# `@formulas` (`_FormulasRowBatch`) and the two-argument calls in `@randomEffects`
# (`_REDistBuilder.sites`). It returns, per individual, the `_refree_values` layout (`rf`)
# and the `@randomEffects` values (`re`, read from `model_funs.__refree`), or `nothing` for a
# model without such calls. Built on the calling thread, read-only afterwards; a table is
# valid only for the θ it was built from (`T` is its element type).
const _XSTACK_BLOCK = 4096 # ponytail: fixed max samples per stacked call; an option if memory needs it

_re_builder_sites(b::_REDistBuilder) = b.sites === nothing ? nothing : b
_re_builder_sites(b) = nothing
_re_sites(m::Model) = _re_builder_sites(create_random_effect_distribution(get_random(m)))

_refree_table(dm::DataModel, θ, inds, cache::_LLCache) =
    _xtable(get_model(dm).formulas.rowbatch, _re_sites(get_model(dm)), dm, θ, inds, cache)
_xtable(::Nothing, ::Nothing, dm, θ, inds, cache) = nothing
function _xtable(rb, rs, dm, θ, inds, cache)
    # inside Enzyme the per-individual path: the stacked build defeats its type analysis
    (_ROWBATCH[] && !isempty(inds) && !_nl_within_enzyme(nothing)) || return nothing
    # the Float32 twin (#412) recomputes the @formulas values; only the @randomEffects ones are read
    rb !== nothing && _twin_on(cache) && return _xtable(nothing, rs, dm, θ, inds, cache)
    # at a numerically degenerate θ the per-individual path reports -Inf
    try
        return __refree_table(rb, rs, dm, θ, inds, cache)
    catch err
        _is_numeric_error(err) || rethrow(err)
        return nothing
    end
end
function __refree_table(rb, rs, dm::DataModel, θ, inds, cache::_LLCache, mf = cache.model_funs)
    # weight 0 is removal: such individuals are never evaluated
    inds = Int[i for i in inds if !iszero(_ind_weight(dm, i))]
    isempty(inds) && return nothing
    pos = zeros(Int, length(get_individuals(dm)))
    pos[inds] .= eachindex(inds)
    v = _xtab_sites(rb, rs, dm, θ, inds, mf, cache.helpers, cache.vary_cache, cache.rowbatch_ok, cache.xstack_ok)
    rf = [(; rows = _xslice(v.rows, k), static = _xslice(v.static, k)) for k in eachindex(inds)]
    re = v.re === nothing ? nothing : [_xslice(v.re, k) for k in eachindex(inds)]
    return (; T = eltype(θ), pos, rf, re)
end

_has_xsites(m::Model) = !(m.formulas.rowbatch === nothing && _re_sites(m) === nothing)

# The table over the individuals of the batches in `active` (`nothing`: all) at θ, as the
# batch contexts see it (PSD blocks symmetrized).
function _batches_refree_table(dm::DataModel, batch_infos, θ, cache, active = nothing)
    _has_xsites(get_model(dm)) || return nothing
    inds = Int[]
    act = active === nothing ? nothing : Set(active)
    for (bi, info) in enumerate(batch_infos)
        (act === nothing || bi in act) && append!(inds, get_inds(info))
    end
    c = cache isa AbstractVector ? first(cache) : cache
    return _refree_table(dm, _symmetrize_psd_params(θ, get_fixed(get_model(dm))), inds, c)
end

# Table entries for individual `i`: `nothing` without a table or when `i` is not in it.
@inline _tab_rf(::Nothing, i) = nothing
@inline _tab_rf(tab::NamedTuple, i) = (k = tab.pos[i]; k == 0 ? nothing : tab.rf[k])
# `model_funs` carrying the `@randomEffects` values of representative `rep` (`_tab_has_re` first)
@inline _tab_mf(mf, ::Nothing, rep) = mf
@inline _tab_mf(mf, tab::NamedTuple, rep) = (tab.re === nothing || tab.pos[rep] == 0) ? mf : merge(mf, (; __refree = tab.re[tab.pos[rep]]))
_tab_has_re(::Nothing, θ, reps) = false
_tab_has_re(tab::NamedTuple, θ, reps) = tab.re !== nothing && tab.T === eltype(θ) && all(r -> tab.pos[r] > 0, reps)
_tab_has_rf(::Nothing, θ, inds) = false
_tab_has_rf(tab::NamedTuple, θ, inds) = tab.T === eltype(θ) && all(i -> tab.pos[i] > 0, inds)

_xslice(::Nothing, k) = nothing
_xslice(v::NamedTuple{(:vals, :ranges)}, k) = map(x -> x[v.ranges[k]], v.vals)
_xslice(vals::NamedTuple, k) = map(x -> x[k], vals)

_xvrows(dm::DataModel, vc, i) = vc !== nothing ? vc[i] :
    _build_vary_cache_individual(
        get_vary(get_series(get_individuals(dm)[i])), get_dyn(get_series(get_individuals(dm)[i])),
        _get_col(get_df(dm), get_time_col(dm))[get_obs_rows(get_row_groups(dm))[i]],
        length(get_obs_rows(get_row_groups(dm))[i])
    )

# Flat per-site values over `inds`: row sites `(; vals, ranges)`, row-invariant and
# `@randomEffects` sites one value per individual. `xok`: cross-individual stacking allowed
# per site (`nothing`: nowhere, the per-individual path of `_refree_values`).
function _xtab_sites(rb, rs, dm::DataModel, θ, inds, mf, h, vc, rbok, xok)
    ccs = [get_const_cov(get_individuals(dm)[i]) for i in inds]
    rows = static = re = nothing
    if rb !== nothing && rb.rowx !== nothing
        sts = [rb.static(θ, cc, mf, h) for cc in ccs]
        xrs = [map(_RowBatchX(rb.rowx, θ, ccs[k], mf, h), _xvrows(dm, vc, inds[k])) for k in eachindex(inds)]
        lens = length.(xrs)
        ends = cumsum(lens)
        ranges = [(ends[k] - lens[k] + 1):ends[k] for k in eachindex(lens)]
        owner = reduce(vcat, [fill(k, lens[k]) for k in eachindex(lens)])
        rows = (; vals = _xtab_row_sites(sts, xrs, owner, inds, rbok, xok === nothing ? nothing : xok.rows), ranges)
    end
    if rb !== nothing && rb.refreex !== nothing
        static = _xtab_call_sites([rb.refreex(θ, cc, mf, h) for cc in ccs], xok === nothing ? nothing : xok.static)
    end
    if rs !== nothing
        re = _xtab_call_sites([rs.sites(θ, cc, mf, h, rs.lits) for cc in ccs], xok === nothing ? nothing : xok.re)
    end
    return (; rows, static, re)
end

@generated function _xtab_row_sites(sts::AbstractVector{<:NamedTuple{K}}, xrs, owner, inds, rbok, xok) where {K}
    vals = [
        :(_xtab_row_site(sts, xrs, owner, inds, Val($(QuoteNode(k))), rbok, $j, xok === nothing ? false : xok[$j]))
            for (j, k) in enumerate(K)
    ]
    return :(NamedTuple{$K}(($(vals...),)))
end

function _xtab_row_site(sts, xrs, owner, inds, ::Val{k}, rbok, j, ok::Bool) where {k}
    fs = [getfield(st, k)[1] for st in sts]
    ws = [getfield(st, k)[2] for st in sts]
    xs = [getfield(r, k) for xr in xrs for r in xr]
    isempty(xs) && return xs
    if ok
        groups = _xstack_groups(fs, ws, xs, owner)
        return _xstack_eval(fs, ws, xs, owner, groups, trues(length(groups)))
    end
    # per individual, stacked over its rows where `_rowbatch_verify` allows (`_refree_values`)
    groups = [findall(==(o), owner) for o in eachindex(sts)]
    keep = .!isempty.(groups)
    groups = groups[keep]
    flags = [isempty(rbok) ? false : rbok[j, inds[o]] for o in eachindex(sts)][keep]
    return _xstack_eval(fs, ws, xs, owner, groups, flags)
end

@generated function _xtab_call_sites(sxs::AbstractVector{<:NamedTuple{K}}, xok) where {K}
    vals = [:(_xtab_call_site(sxs, Val($(QuoteNode(k))), xok === nothing ? false : xok[$j])) for (j, k) in enumerate(K)]
    return :(NamedTuple{$K}(($(vals...),)))
end

# One value per individual of a call site `(f, args...)`: two-argument calls through
# `_xstack_eval`, others called directly.
function _xtab_call_site(sxs, ::Val{k}, ok::Bool) where {k}
    t1 = getfield(first(sxs), k)
    length(t1) == 3 || return [(t = getfield(s, k); t[1](Base.tail(t)...)) for s in sxs]
    fs = [getfield(s, k)[1] for s in sxs]
    xs = [getfield(s, k)[2] for s in sxs]
    ws = [getfield(s, k)[3] for s in sxs]
    owner = collect(eachindex(sxs))
    groups = ok ? _xstack_groups(fs, ws, xs, owner) : [[o] for o in owner]
    return _xstack_eval(fs, ws, xs, owner, groups, fill(ok, length(groups)))
end

# Samples grouped by identical (`===`) function and weights and equal input type and size;
# only `===` weights share a call, so no derivative is attributed to another weight array.
function _xstack_groups(fs, ws, xs, owner)
    keys = Tuple{Any, Any, Any, Any}[]
    groups = Vector{Int}[]
    g, last = 0, 0
    for s in eachindex(xs)
        o, x = owner[s], xs[s]
        # (f, w) is compared once per individual, the rows of one individual mostly share a group
        if o != last || !(keys[g][3] === typeof(x) && keys[g][4] == size(x))
            f, w = fs[o], ws[o]
            g = something(findfirst(k -> k[1] === f && k[2] === w && k[3] === typeof(x) && k[4] == size(x), keys), 0)
            if g == 0
                push!(keys, (f, w, typeof(x), size(x)))
                push!(groups, Int[])
                g = length(groups)
            end
            last = o
        end
        push!(groups[g], s)
    end
    return groups
end

function _xstack_eval(fs, ws, xs, owner, groups, flags)
    out = nothing
    for (g, fl) in zip(groups, flags), blk in Iterators.partition(g, _XSTACK_BLOCK)
        o = owner[first(blk)]
        y = _model_fun_batch(fs[o], xs[blk], ws[o], fl && length(blk) > 1)
        calls = get(task_local_storage(), :nl_xcalls, nothing)
        calls === nothing || push!(calls, (; f = fs[o], xs = xs[blk], w = ws[o], ys = y))
        out = _xstore!(out, blk, y, length(xs))
    end
    return out
end
_xstore!(::Nothing, blk, y, n) = _xstore!(similar(y, n), blk, y, n)
_xstore!(out::AbstractVector, blk, y, n) = (out[blk] = y; out)

# Cross-individual verdict per site at θ0 (one entry per site of each kind): the stacked
# table equals the per-sample one (`_model_fun_stack_ok` tolerance) for all individuals.
function _xstack_verify(dm::DataModel, vary_cache, rbok)
    model = get_model(dm)
    rb, rs = model.formulas.rowbatch, _re_sites(model)
    (rb === nothing && rs === nothing) && return nothing
    θ0 = get_θ0_untransformed(get_fixed(model))
    mf, h = get_model_funs(model), get_helper_funs(model)
    inds = collect(eachindex(get_individuals(dm)))
    isempty(inds) && return nothing
    ref = _xtab_sites(rb, rs, dm, θ0, inds, mf, h, vary_cache, rbok, nothing)
    nsite(v::NamedTuple{(:vals, :ranges)}) = length(v.vals)
    nsite(v) = v === nothing ? 0 : length(v)
    off = (; rows = fill(false, nsite(ref.rows)), static = fill(false, nsite(ref.static)), re = fill(false, nsite(ref.re)))
    _ROWBATCH[] || return off
    on = (; rows = fill(true, length(off.rows)), static = fill(true, length(off.static)), re = fill(true, length(off.re)))
    st = try
        _xtab_sites(rb, rs, dm, θ0, inds, mf, h, vary_cache, rbok, on)
    catch
        return off
    end
    vals(v::NamedTuple{(:vals, :ranges)}) = v.vals
    vals(v) = v
    cmp(a, b) = a === nothing ? Bool[] : Bool[_xstack_same(x, y) for (x, y) in zip(values(vals(a)), values(vals(b)))]
    return (; rows = cmp(st.rows, ref.rows), static = cmp(st.static, ref.static), re = cmp(st.re, ref.re))
end
function _xstack_same(a, b; rtol::Real = 1.0e-10)
    typeof(a) == typeof(b) && length(a) == length(b) || return false
    return all(eachindex(b)) do i
        x, y = a[i], b[i]
        # e.g. a distribution returned by a flow: not stacked
        x isa Union{Real, AbstractArray{<:Real}} || return false
        tol = eltype(y) === Float32 ? sqrt(eps(Float32)) : rtol
        size(x) == size(y) && LinearAlgebra.norm(x .- y) <= tol * max(LinearAlgebra.norm(y), 1)
    end
end

# Chain-rule split of the Laplace gradient (#406). With y_k the table values of batch k
# (`_xpack_batch`), L(θ) = Σ_k L_k(θ, y_k(θ)) gives
#   dL/dθ = Σ_k ∂L_k/∂θ|_y + Σ_k J_{y_k}(θ)ᵀ ∂L_k/∂y_k.
# The batch passes differentiate in y_k instead of the network weights (`_xsplit_table`), the
# second sum is one gradient of the stacked table (`_xsplit_vjp!`).
# Kill switch of the split, for tests comparing it against the unsplit gradient.
const _XSPLIT = Ref(true)
# split only for at least this many weights per table value of a batch. Dense networks
# (`_dense_layers`): at 4 FOCEI gradients are 1.2 to 1.4 times faster, less than the first fit
# loses by compiling the split
const _XSPLIT_RATIO = 10
# networks in `@randomEffects` take part from this many weights on (Laplace and FOCEI fits of
# 200 iterations: equal at 369, 1.7 times faster at 1,249)
const _XSPLIT_RE_MIN = 300
# reverse-mode split only for at least this many free parameters: measured with 10 and 100
# individuals, 4 parameters gave no reliable gain, from 18 on the gradient was as fast or up to
# 2.5 times faster
const _XSPLIT_MIN = 16
_xlen(::Real) = 1
_xlen(x::AbstractArray{<:Real}) = length(x)
_xlen(x::Union{Tuple, NamedTuple, AbstractArray}) = sum(_xlen, x; init = 0)
_xlen(::Nothing) = 0
_xpack!(out, i, x::Real) = (out[i + 1] = x; i + 1)
_xpack!(out, i, x::AbstractArray{<:Real}) = (copyto!(out, i + 1, x, firstindex(x), length(x)); i + length(x))
_xpack!(out, i, ::Nothing) = i
function _xpack!(out, i, x::Union{Tuple, NamedTuple, AbstractArray})
    for v in x
        i = _xpack!(out, i, v)
    end
    return i
end
# Type-stable (Enzyme differentiates it): containers are rebuilt with the types of their entries.
_xunpack(::Real, y, i::Int) = (y[i + 1], i + 1)
_xunpack(::Nothing, y, i::Int) = (nothing, i)
_xunpack(::Tuple{}, y, i::Int) = ((), i)
function _xunpack(x::Tuple, y, i::Int)
    a, i1 = _xunpack(first(x), y, i)
    r, i2 = _xunpack(Base.tail(x), y, i1)
    return (a, r...), i2
end
function _xunpack(x::NamedTuple{K}, y, i::Int) where {K}
    v, j = _xunpack(values(x), y, i)
    return NamedTuple{K}(v), j
end
function _xunpack(x::AbstractArray{<:Real}, y, i::Int)
    o = similar(x, eltype(y))
    for k in 1:length(x)
        o[k] = y[i + k]
    end
    return o, i + length(x)
end
function _xunpack(x::AbstractVector, y, i::Int)
    isempty(x) && return x, i
    v, j = _xunpack(x[1], y, i)
    o = Vector{typeof(v)}(undef, length(x))
    o[1] = v
    for k in 2:length(x)
        o[k], j = _xunpack(x[k], y, j)
    end
    return o, j
end

_xbatch_vals(tab, inds) = [(; rf = tab.rf[tab.pos[i]], re = tab.re === nothing ? nothing : tab.re[tab.pos[i]]) for i in inds]
function _xpack_batch(tab, inds)
    vals = _xbatch_vals(tab, inds)
    out = Vector{tab.T}(undef, _xlen(vals))
    _xpack!(out, 0, vals)
    return out
end
# The table of `inds` with values `y` (eltype of `y`); without `tab.re` the `@randomEffects`
# sites are recomputed.
function _xunpack_tab(tab, inds, y)
    vals, _ = _xunpack(_xbatch_vals(tab, inds), y, 0)
    pos = zeros(Int, length(tab.pos))
    pos[inds] .= eachindex(inds)
    return (;
        T = eltype(y), pos, rf = [v.rf for v in vals],
        re = tab.re === nothing ? nothing : [v.re for v in vals],
    )
end

# Every model function is a dense network with a pullback written by hand (`_dense_vjp`).
_dense_only(m::Model) = all(f -> _dense_layers(f) !== nothing, values(get_model_funs(m)))

# `f()` and the network calls `(; f, xs, w, ys)` of the table builds in it (`_xstack_eval`).
function _xrecord(f)
    calls = Any[]
    return task_local_storage(f, :nl_xcalls, calls), calls
end
# Recorded calls of a table build at θ with the positions `r` of their weights; `nothing` unless
# all are dense networks whose inputs do not depend on θ (`other`: the calls at `_xother(θ)`).
function _xcalls(calls, other, θ::ComponentArray)
    θv = ComponentArrays.getdata(θ)
    length(calls) == length(other) || return nothing
    out = Any[]
    for (c, o) in zip(calls, other)
        w = c.w isa ComponentArray ? ComponentArrays.getdata(c.w) : c.w
        r = w isa SubArray && length(parent(w)) == length(θv) ? only(parentindices(w)) : nothing
        r isa UnitRange{Int} && w == view(θv, r) && _dense_layers(c.f) !== nothing && isequal(c.xs, o.xs) || return nothing
        push!(out, (; c.f, c.xs, r, c.ys))
    end
    return out
end
_xother(θ) = θ .+ 1.0e-4 .* (1 .+ abs.(θ))

# The table of a Laplace gradient at θ and its split, `nothing` where it does not apply. `w`:
# positions in θ of the network weights read only through table sites, no DE blocks. `tab`: the
# table whose values the batch passes take as variables; its `@randomEffects` sites `rs` take
# part (else `nothing`, and weights used there stay in θ) if every model function is a dense
# network and these weights, at least `_XSPLIT_RE_MIN`, have no other use. `sink`: ∂L_k/∂y_k.
function _xsplit_table(dm::DataModel, batch_infos, θ::ComponentArray, const_cache, cache, active = nothing; split::Bool = true)
    model = get_model(dm)
    build() = _batches_refree_table(dm, batch_infos, θ, cache, active)
    dense = split && _dense_only(model)
    tab, calls = dense ? _xrecord(build) : (build(), nothing)
    de, rb, rs = model.de, model.formulas.rowbatch, _re_sites(model)
    (split && tab !== nothing && de.de === nothing && de.prede === nothing && de.initial === nothing) || return tab, nothing
    names = Symbol[]
    if dense && rs !== nothing
        names = _xcovered(dm, const_cache)
        sites = Expr[]
        for ex in values(get_re_dist_exprs(get_random(model)))
            _re_rowbatch_sites!(ex, keys(get_model_funs(model)), sites)
        end
        all(s -> s.args[3] in names, sites) &&
            length(_flat_positions(θ, unique(s.args[3] for s in sites))) >= _XSPLIT_RE_MIN || (rs = nothing)
    else
        rs = nothing
    end
    if rs === nothing
        re_syms = Set{Symbol}()
        for (_, s) in Base.pairs(get_re_syms(get_random(model)))
            union!(re_syms, s)
        end
        names = rb === nothing ? Symbol[] : filter(!in(re_syms), rb.wcover)
    end
    w = _flat_positions(θ, (n for n in names if hasproperty(θ, n)))
    isempty(w) && return tab, nothing
    sink = [Float64[] for _ in batch_infos]
    return tab, (; w, tab = rs === nothing ? (; tab..., re = nothing) : tab, rs, dense, sink, calls, active)
end
function _xsplit_pays(xs, inds)
    ny = _xlen(_xbatch_vals(xs.tab, inds))
    return ny > 0 && _XSPLIT_RATIO * ny < length(xs.w)
end

# Positions of the entries of the parameters `names` in the flat θ.
function _flat_positions(θ::ComponentArray, names)
    m = ComponentArray(zeros(length(θ)), getaxes(θ))
    for n in names
        v = getproperty(m, n)
        v isa AbstractArray ? (v .= 1) : setproperty!(m, n, 1.0)
    end
    return findall(!iszero, collect(m))
end

# grad += Σ_k w_k J_{y_k}(θ)ᵀ ȳ_k over the batches `bis` with a split `xs` (`sink[k]` nonempty):
# backpropagation for dense networks, else one ForwardDiff gradient of the stacked table.
function _xsplit_vjp!(grad, dm::DataModel, batch_infos, θ, cache, xs, bis)
    sink = xs.sink
    ks = [bi for bi in bis if !isempty(sink[bi])]
    isempty(ks) && return grad
    inds = reduce(vcat, [get_inds(batch_infos[bi]) for bi in ks])
    c = cache isa AbstractVector ? first(cache) : cache
    xs.dense && _xsplit_vjp_dense!(grad, dm, batch_infos, θ, c, xs, ks) && return grad
    fixed = get_fixed(get_model(dm))
    f = θv -> begin
        tab = __refree_table(get_model(dm).formulas.rowbatch, xs.rs, dm, _symmetrize_psd_params(θv, fixed), inds, c)
        s = zero(eltype(θv))
        for bi in ks
            ib = get_inds(batch_infos[bi])
            s += _batch_weight(dm, ib) * LinearAlgebra.dot(sink[bi], _xpack_batch(tab, ib))
        end
        s
    end
    grad .+= _fd(ForwardDiff.gradient, f, θ)
    return grad
end
# The same through the network calls recorded with the table; `false` (`grad` unchanged) if
# they do not give all of its values.
function _xsplit_vjp_dense!(grad, dm::DataModel, batch_infos, θ, c, xs, ks)
    _, other = _xrecord(() -> _batches_refree_table(dm, batch_infos, _xother(θ), c, xs.active))
    calls = _xcalls(xs.calls, other, θ)
    calls === nothing && return false
    at, ȳ = IdDict{Any, Int}(), Float64[]
    for bi in ks
        ib = get_inds(batch_infos[bi])
        _xpack!(at, length(ȳ), _xbatch_vals(xs.tab, ib))
        append!(ȳ, _batch_weight(dm, ib) .* xs.sink[bi])
    end
    xc = _XCall[]
    for c in calls
        k = findall(u -> haskey(at, u), c.ys)   # not in `at`: batches without the split
        isempty(k) || push!(xc, _XCall(c.f, stack(c.xs[k]), c.r, [at[u] for u in c.ys[k]], length(c.ys[first(k)])))
    end
    sum(c -> c.len * length(c.at), xc; init = 0) == length(ȳ) || return false
    _calls_vjp!(ComponentArrays.getdata(grad), (xc,), ComponentArrays.getdata(θ), ȳ)
    return true
end
# g += Σ_calls J(θ)ᵀ ȳ for calls of dense networks.
function _calls_vjp!(g, calls, θ, ȳ)
    for cs in calls, c in cs
        view(g, c.r) .+= _dense_vjp(c.f, c.X, θ[c.r], [ȳ[a + j] for j in 1:c.len, a in c.at])
    end
    return g
end
# Gradient in `w` of dot(Ȳ, f(X, w)) for a dense network (columns: samples), by backpropagation.
function _dense_vjp(f, X, w, Ȳ)
    ls = _dense_layers(f)
    as, ds = Matrix{Float64}[reshape(X, last(first(ls).dims), :)], Matrix{Float64}[]
    for l in ls
        z = reshape(view(w, l.W), l.dims) * last(as)
        l.b === nothing || (z .+= view(w, l.b))
        a, d = _act_dual(l.act, z)
        push!(as, a)
        push!(ds, d)
    end
    g, δ = zeros(length(w)), reshape(Ȳ, first(last(ls).dims), :)
    for (l, a, d) in Iterators.reverse(collect(zip(ls, as, ds)))
        δ = δ .* d
        g[l.W] .= vec(δ * a')
        l.b === nothing || (g[l.b] .= vec(sum(δ; dims = 2)))
        δ = reshape(view(w, l.W), l.dims)' * δ
    end
    return g
end
# Values and derivatives of the activation `f`, elementwise, by dual numbers as in the unsplit gradient.
function _act_dual(f::F, z) where {F}
    v = map(x -> f(ForwardDiff.Dual{Nothing}(x, 1.0)), z)
    return map(ForwardDiff.value, v), map(x -> ForwardDiff.partials(x, 1), v)
end

# Reverse-mode form of the split (#406), done outside Enzyme, which cannot type the table
# build. With the table values y as extra active inputs of `obj` (pass 1) and one reverse pass
# of the stacked calls alone (pass 2),
#   d obj/dz = ∂obj/∂z|_y + J_y(θ(z))ᵀ ∂obj/∂y.
# Only the calls read from the table move to pass 2; a call evaluated directly (random-effect
# dependent inputs, fixed levels) stays in pass 1, so both parts together are complete.

# Table of a split pass: `vals[pos[i]] = (; rf, re)`, always covering the individuals read, so
# that each read is type-stable. `keep`/`axs`: see `_xreduce`.
struct _XTab{V, A}
    pos::Vector{Int}
    vals::V
    keep::Vector{Int}
    axs::A
end
@inline _tab_rf(t::_XTab, i) = t.vals[t.pos[i]].rf
@inline _tab_mf(mf, t::_XTab, rep) = _tab_mf_re(mf, t.vals[t.pos[rep]].re)
@inline _tab_mf_re(mf, ::Nothing) = mf
@inline _tab_mf_re(mf, re) = merge(mf, (; __refree = re))
_tab_has_re(::_XTab, θ, reps) = true
_tab_has_rf(::_XTab, θ, inds) = true
_xtab_from(t::_XTab, y, i::Int) = _XTab(t.pos, first(_xunpack(t.vals, y, i)), t.keep, t.axs)

# A split pass hands its table to the objective in the parameter slot `p`.
@inline _split_tab(p) = nothing
@inline _split_tab(p::_XTab) = p

# θ without the blocks read only through the table: the per-batch code would copy them once
# per batch under Enzyme.
@inline _xreduce(θ, ::Nothing) = θ
@inline _xreduce(θ, t::_XTab) = ComponentArray(ComponentArrays.getdata(θ)[t.keep], t.axs)

# Fixed effects occurring only as the weight argument of table sites, in `@formulas` (`wcover`)
# and in `@randomEffects`. A batch with fixed levels or row-varying random effects evaluates
# calls directly: nothing is dropped there.
function _xcovered(dm::DataModel, const_cache)
    m = get_model(dm)
    (any(any, const_cache.is_const) || any(i -> _needs_rowwise_random_effects(dm, i), eachindex(get_individuals(dm)))) &&
        return Symbol[]
    ir = get_formulas_ir(m.formulas.formulas)
    fex = Any[ir.det_exprs..., ir.obs_exprs...]
    rex = Any[values(get_re_dist_exprs(get_random(m)))...]
    sites = Expr[]
    foreach(ex -> _re_rowbatch_sites!(ex, keys(get_model_funs(m)), sites), rex)
    rb = m.formulas.rowbatch
    return filter(get_names(get_fixed(m))) do n
        nf, nr = sum(ex -> _expr_count(ex, n), fex; init = 0), sum(ex -> _expr_count(ex, n), rex; init = 0)
        nf + nr > 0 && nr == count(s -> s.args[3] === n, sites) &&
            (nf == 0 || (rb !== nothing && n in rb.wcover))
    end
end
function _xreduction(θ::ComponentArray, covered)
    lab = ComponentArray(collect(1:length(θ)), getaxes(θ))
    red = ComponentArray(
        NamedTuple{propertynames(θ)}(Tuple(n in covered ? Int[] : getproperty(lab, n) for n in propertynames(θ)))
    )
    return Vector{Int}(ComponentArrays.getdata(red)), getaxes(red)
end

# One stacked call `f(X, θ[r])`; the output of sample k is at the table positions `at[k] .+ (1:len)`.
struct _XCall{F, A}
    f::F
    X::A
    r::UnitRange{Int}
    at::Vector{Int}
    len::Int
end

# Stand-in for a model function during the table build at dual θ: evaluates each stacked call
# at Float64 weights and records it. Dual inputs depend on θ, which pass 2 does not cover.
struct _XRecorder{F, D}
    f::F
    θd::D
    θv::Vector{Float64}
    calls::Vector{Any}
end
struct _XNoSplit <: Exception end
(::_XRecorder)(args...) = throw(_XNoSplit())
function _model_fun_batch(r::_XRecorder, xs, w, stacked::Bool)
    v = w isa ComponentArray ? ComponentArrays.getdata(w) : w
    x1 = first(xs)
    (
        v isa SubArray && parent(v) === r.θd && only(parentindices(v)) isa UnitRange{Int} &&
            x1 isa AbstractArray{<:Union{AbstractFloat, Integer}} && (stacked || length(xs) == 1)
    ) || throw(_XNoSplit())
    rg = only(parentindices(v))
    wv = view(r.θv, rg)
    ys = stacked ? _model_fun_stacked(r.f, xs, wv) : [r.f(x1, wv)]
    (ys !== nothing && first(ys) isa AbstractArray{<:Real}) || throw(_XNoSplit())
    push!(r.calls, (; r.f, X = stacked ? stack(xs) : x1, r = rg, ys))
    return ys
end

# With an IdDict: the position of each array instead of its values.
_xpack!(out::IdDict, i, x::AbstractArray{<:Real}) = (out[x] = i; i + length(x))

# What the split needs besides the objective: θ(z), the individuals `inds()` of the next
# evaluation and the droppable blocks. `nothing`: never applies to this fit.
struct _XSplit{TH, D, C, I, A}
    θu_of::TH
    dm::D
    cache::C
    inds::I
    covered::Vector{Symbol}
    ad::A
    on::Base.RefValue{Bool}   # off after a call that cannot be split
end

# Table, packed values and recorded calls at θ, or `nothing` where the split does not apply.
function _xsplit_plan(s::_XSplit, θ::ComponentArray, inds)
    s.on[] || return nothing
    dm, cache = s.dm, s.cache
    inds = Int[i for i in inds if !iszero(_ind_weight(dm, i))]
    isempty(inds) && return nothing
    m = get_model(dm)
    θv = Vector{Float64}(ComponentArrays.getdata(θ))
    θd = map(v -> ForwardDiff.Dual{Nothing}(v, 1.0), θv)
    calls = Any[]
    t = try
        if s.ad isa Optimization.AutoEnzyme
            __refree_table(
                m.formulas.rowbatch, _re_sites(m), dm, ComponentArray(θd, getaxes(θ)), inds, cache,
                map(f -> _XRecorder(f, θd, θv, calls), cache.model_funs)
            )
        else   # dense networks, no stacked form needed
            build(θ) = _xrecord(() -> __refree_table(m.formulas.rowbatch, _re_sites(m), dm, θ, inds, cache))
            tab, rec = build(θ)
            rec = _xcalls(rec, last(build(_xother(θ))), θ)
            rec === nothing && throw(_XNoSplit())
            append!(calls, [(; c.f, X = stack(c.xs), c.r, c.ys) for c in rec])
            tab
        end
    catch err
        err isa _XNoSplit ? (s.on[] = false) : (_is_numeric_error(err) || rethrow())
        return nothing
    end
    vals = [(; rf = t.rf[k], re = t.re === nothing ? nothing : t.re[k]) for k in eachindex(t.rf)]
    # a site that is not a recorded network call, e.g. a helper function of fixed effects
    s.on[] = sum(c -> sum(length, c.ys), calls; init = 0) == _xlen(vals)
    s.on[] || return nothing
    at = IdDict{Any, Int}()
    _xpack!(at, 0, vals)
    y = Vector{Float64}(undef, _xlen(vals))
    _xpack!(y, 0, vals)
    xc = [_XCall(c.f, c.X, c.r, [at[u] for u in c.ys], length(first(c.ys))) for c in calls]
    typed = Tuple(convert(Vector{T}, filter(c -> c isa T, xc)) for T in unique(map(typeof, xc)))
    return (; tab = _XTab(t.pos, vals, _xreduction(θ, s.covered)...), y, calls = typed)
end

# Pass 1, and pass 2: Σ_calls ȳ ⋅ f(X, θ[r]) + lin ⋅ θ[keep] (`lin`: a gradient already taken in θ).
_xsplit_pass1(x, obj::F, n::Int, tab::_XTab) where {F} = obj(x[1:n], _xtab_from(tab, x, n))::Float64
function _xsplit_pass2(z, θu_of::F, calls, ȳ, lin, keep) where {F}
    θ = ComponentArrays.getdata(θu_of(z))
    s = _xcalls_dot(calls, θ, ȳ)
    for j in eachindex(lin)
        s += lin[j] * θ[keep[j]]
    end
    return s
end
_xcalls_dot(::Tuple{}, θ, ȳ) = 0.0
function _xcalls_dot(calls::Tuple, θ, ȳ)
    s = _xcalls_dot(Base.tail(calls), θ, ȳ)
    for c in first(calls)
        s += _xcall_dot(c.f, c.X, θ[c.r], ȳ, c.at, c.len)
    end
    return s
end
function _xcall_dot(f::F, X, w, ȳ, at, len) where {F}
    Y = f(X, w)
    s = 0.0
    for k in eachindex(at), j in 1:len
        s += ȳ[at[k] + j] * Y[(k - 1) * len + j]
    end
    return s
end
function _xsplit_pullback(ad, z, θu_of, calls, ȳ, lin = Float64[], keep = Int[])
    if !(ad isa Optimization.AutoEnzyme)   # by hand, `_dense_only` models
        θ = ComponentArrays.getdata(θu_of(z))
        θ̄ = zeros(length(θ))
        _calls_vjp!(θ̄, calls, θ, ȳ)
        θ̄[keep] .+= lin
        # shortcut: one dual pass of the transform per 12 parameters, an elementwise map for the weights from about 5,000 on
        return _fd(ForwardDiff.gradient, x -> LinearAlgebra.dot(θ̄, ComponentArrays.getdata(θu_of(x))), z)
    end
    DI = Optimization.OptimizationBase.DifferentiationInterface
    return DI.gradient(_xsplit_pass2, ad, z, map(DI.Constant, (θu_of, calls, ȳ, lin, keep))...)
end

# `forward`: the caller also takes the split in forward mode, for `_dense_only` models.
function _xsplit_setup(θu_of, dm::DataModel, cache, inds, adtype, n::Int; const_cache = nothing, forward::Bool = false)
    rev = adtype isa Optimization.AutoEnzyme
    rev || (forward && _dense_only(get_model(dm))) || return nothing
    c = cache isa AbstractVector ? first(cache) : cache
    de, xok = get_model(dm).de, c.xstack_ok
    (
        _XSPLIT[] && _ROWBATCH[] && n >= _XSPLIT_MIN && xok !== nothing && !_twin_on(c) &&
            all(all, values(xok)) && de.de === nothing && de.prede === nothing && de.initial === nothing
    ) || return nothing
    # the function annotation belongs to the objective, which the passes take as a constant
    ad = rev ? Optimization.AutoEnzyme(; mode = adtype.mode) : adtype
    _rev_failed(dm, ad, :split) && return nothing
    return _XSplit(θu_of, dm, c, inds, const_cache === nothing ? Symbol[] : _xcovered(dm, const_cache), ad, Ref(true))
end

# `f()`, or `nothing` after an Enzyme error (remembered, see `_REV_FAILED`).
function _xsplit_try(f, s::_XSplit)
    _rev_failed(s.dm, s.ad, :split) && return nothing
    return try
        f()
    catch e
        _is_enzyme_error(e) || rethrow()
        _rev_failed!(s.dm, s.ad, :split)
        @warn "Enzyme could not differentiate the stacked network calls; they are evaluated per " *
            "individual for this model and backend in this Julia session." error = nameof(typeof(e))
        nothing
    end
end

# Fused value and gradient with the split, the plain reverse pass where it does not apply.
struct _XSplitFG{F, S, P}
    obj::F
    split::S
    plain::P
end
function (o::_XSplitFG)(G, z, p)
    v = _xsplit_try(() -> _xsplit_fg!(G, o.obj, o.split, z), o.split)
    return v === nothing ? o.plain(G, z) : v
end
function _xsplit_fg!(G, obj, s::_XSplit, z)
    pl = _xsplit_plan(s, s.θu_of(z), s.inds())
    pl === nothing && return nothing
    DI = Optimization.OptimizationBase.DifferentiationInterface
    n = length(z)
    v, g = DI.value_and_gradient(_xsplit_pass1, s.ad, vcat(z, pl.y), map(DI.Constant, (obj, n, pl.tab))...)
    # a rejected point: value and gradient as without the split
    isfinite(v) || return nothing
    G .= view(g, 1:n) .+ _xsplit_pullback(s.ad, z, s.θu_of, pl.calls, g[(n + 1):end])
    return v
end

_xsplit_optf(obj, adtype, ::Nothing; hess_prototype = nothing) =
    OptimizationFunction(obj, adtype; hess_prototype)
function _xsplit_optf(obj, adtype, s::_XSplit; hess_prototype = nothing)
    plain = Optimization.OptimizationBase.instantiate_function(
        OptimizationFunction(obj, adtype), Float64[], adtype, SciMLBase.NullParameters(); g = true, fg = true
    )
    fg = _XSplitFG(obj, s, plain.fg)
    return OptimizationFunction(obj, adtype; grad = _XSplitGrad(fg), fg, hess_prototype)
end
struct _XSplitGrad{O}
    fg::O
end
(o::_XSplitGrad)(G, z, p) = (o.fg(G, z, p); nothing)

@inline _row_ctx(ctx, ::Nothing, i) = ctx
@inline _row_ctx(ctx, rb::NamedTuple, i) = merge(ctx, (; __rowbatch = map(v -> @inbounds(v[i]), rb)))

# Per-column observation accumulation shared by the non-HMM row loops. Fetches y
# for `col`, skips missing (ll unchanged), evaluates the logpdf via the
# `_fast_logpdf`-then-`_logpdf_ad` fallback, and guards finiteness — returning the
# updated ll or `T(-Inf)` as a non-finite sentinel the caller propagates.
# @inline keeps static dispatch (no boxing) so callers match the hand-inlined path.
@inline function _accum_obs_val(ll::T, y, dist, col::Symbol, i) where {T}
    _obs_is_missing(y) && return ll
    yv = _obs_shape(dist, _narrow_if_observed(y))
    # Enzyme: a number, not `Union{Nothing, T}`, and no `try` (see `_row_obs`).
    v = _nl_within_enzyme(nothing) ? _component_logpdf(dist, yv) : _fast_logpdf(dist, yv)
    if v === nothing
        v = try
            _logpdf_ad(dist, yv)
        catch e
            # A partially observed vector reaching a distribution with no method for it
            # (e.g. `MvNormal`, unlike HMM emissions) throws here instead of silently
            # producing `Inf`/`NaN` (#249).
            if e isa MethodError && yv isa AbstractArray && Missing <: eltype(yv)
                error(
                    "Column $(col) row $(i) is a partially observed multivariate value " *
                        "$(yv) with no defined likelihood under $(nameof(typeof(dist))): " *
                        "component-wise marginalization is not supported for this outcome " *
                        "distribution. Supply every component or set the whole cell to `missing`."
                )
            end
            rethrow()
        end
    end
    isfinite(v) || return T(-Inf)
    return ll + v
end

# Partially observed cell (#719): the log-density of the observed elements.
@inline function _accum_obs_val(ll::T, y::_MaskedCell, dist, col::Symbol, i) where {T}
    _obs_is_missing(y) && return ll
    v = _masked_logpdf(dist, y, col, i)
    isfinite(v) || return T(-Inf)
    return ll + v
end

@inline function _masked_logpdf(dist, y::_MaskedCell, col, i)
    d = _observed_dist(dist, y, col, i)
    return d === nothing ? _component_logpdf(dist, _obs_shape(dist, y.vals)) : _component_logpdf(d, y.obsvals)
end

# An `MvNormal` outcome scores an array cell (e.g. an image) by its `vec` (#719).
@inline _obs_shape(dist, y) = y
@inline _obs_shape(::MvNormal, y::AbstractArray) = vec(y)

# All outcome columns of row `i`, unrolled (see `_row_has_hmm_dist`); stops at the first
# non-finite contribution.
@generated function _accum_obs_cols(ll::T, obs, obs_series::NamedTuple{C}, i) where {T, C}
    ex = Expr(:block)
    for col in C
        q = QuoteNode(col)
        push!(ex.args, :(ll = _accum_obs_val(ll, getfield(obs_series, $q)[i], getproperty(obs, $q), $q, i)))
        push!(ex.args, :(isfinite(ll) || return $T(-Inf)))
    end
    push!(ex.args, :(return ll))
    return ex
end

# What one individual carries from row to row: `rec`, the state of a recursion over the rows, and
# `ar`, the residuals of its `CAR1` outcomes. A recursion is a pair of helpers,
# `recursion_start(pre, cc)` and `recursion_update(state, pre, cc, row_prev, y_prev, row)`; the
# entries of its state (a NamedTuple) replace the covariates of the same names in `@formulas`.
@inline _has_recursion(h::NamedTuple{K}) where {K} = :recursion_update in K
@inline _rec_state(::Type{T}, s::NamedTuple) where {T} = map(x -> x isa Number ? convert(T, x) : map(T, x), s)
@inline _row_y(obs_series::NamedTuple, i) = map(v -> @inbounds(v[i]), obs_series)
@inline _rec_start(::Type{T}, ctx, const_cov) where {T} =
    _rec_state(T, ctx.helpers.recursion_start(ctx.prede, const_cov))
# The rule is inlined at the call: passing the state through a call costs more than the update.
@inline function _rec_update(::Type{T}, rec, ctx, const_cov, row_prev, y_prev, row) where {T}
    h = ctx.helpers.recursion_update
    new = @inline h.f(h.helpers, rec, ctx.prede, const_cov, row_prev, y_prev, row)
    keys(new) === keys(rec) || _rec_check_names(rec, new)
    return _rec_state(T, new)
end
@noinline _rec_check_names(rec, new) = issetequal(keys(rec), keys(new)) ||
    error("`recursion_update` returns the state(s) $(join(keys(new), ", ")), but `recursion_start` returns $(join(keys(rec), ", ")). Both must return the same names.")
# `__rec` marks a row that has its state (`_rec_check`).
@inline _rec_row(row, rec) = merge(row, rec, (; __rec = nothing))
_rec_check(h, row) = _has_recursion(h) && !haskey(row, :__rec) &&
    error("A model with a recursion over the rows (helper `recursion_update`) cannot be evaluated for one row alone. This function does not support it.")
# One row alone, for probes of outcome types and formula times: the recursion is at its start.
_rec_probe(m, θ, η, cc, row) = _has_recursion(get_helper_funs(m)) ?
    _rec_row(row, _rec_start(Float64, (; prede = calculate_prede(m, θ, η, cc), helpers = get_helper_funs(m)), cc)) : row

@inline function _rec_next(::Type{T}, rec, ctx, const_cov, obs_series, vrows, i) where {T}
    i == 1 && return _rec_start(T, ctx, const_cov)
    return _rec_update(T, rec, ctx, const_cov, vrows[i - 1], _row_y(obs_series, i - 1), vrows[i])
end

# Outcome distributions of row `i` given the rows before, and the state for the next row
# (`st = nothing` in the first row). Types decide both branches: a model without a state
# compiles to the plain `obs_f` call.
#
# For Enzyme the row is a call of its own, with a start state that has the type of the later ones
# (`_row_start`). Otherwise it gave wrong derivatives without an error: in reverse mode rows were
# lost for a parameter that is the same in all rows, and with `CAR1` or a recursion both modes
# were wrong under `strictAliasing!(false)`. Not a call with an ODE solution as its argument: that
# ended the process.
@inline _row_start(::Type{T}, ctx, const_cov, obs_series) where {T} = _nl_within_enzyme(nothing) ?
    (; rec = _has_recursion(ctx.helpers) ? _rec_start(T, ctx, const_cov) : nothing, ar = _car1_state(length(obs_series), T)) :
    nothing
@inline _row_obs(::Type{T}, st, obs_f::F, ctx, sol_acc, const_cov, obs_series, vrows, i) where {T, F} =
    _nl_within_enzyme(nothing) && isempty(sol_acc) ?
    (@noinline _row_obs_body(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i)) :
    (@inline _row_obs_body(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i))
@inline function _row_obs_body(::Type{T}, st, obs_f::F, ctx, sol_acc, const_cov, obs_series, vrows, i) where {T, F}
    if _has_recursion(ctx.helpers)
        rec = _rec_next(T, st === nothing ? nothing : st.rec, ctx, const_cov, obs_series, vrows, i)
        obs = @inline obs_f(ctx, sol_acc, const_cov, _rec_row(vrows[i], rec))
    else
        rec = nothing
        obs = obs_f(ctx, sol_acc, const_cov, vrows[i])
    end
    _row_has_car1(obs, obs_series) || return obs, (; rec, ar = st === nothing ? nothing : st.ar)
    ar = st === nothing || st.ar === nothing ? _car1_state(length(obs_series), T) : st.ar
    return _car1_row(obs, obs_series, i, ar), (; rec, ar)
end

# State after the rows before `i_start`. A `CAR1` takes its row into the state in place, so
# every pass over the rows starts from a new one. Not `nothing`, which would widen its type.
function _row_state(
        ::Type{T}, obs_f::F, ctx, sol_acc, const_cov, obs_series, vrows, i_start::Int
    ) where {T, F}
    st = something(_row_start(T, ctx, const_cov, obs_series), (; rec = nothing, ar = nothing))
    for i in 1:(i_start - 1)
        _, st = _row_obs(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i)
    end
    return st
end

# Row loop of `_loglikelihood_individual` behind a function barrier: every
# argument arrives concretely typed, so the formulas RGF call, the observation
# field accesses, and the logpdf evaluations all dispatch statically.
# HMM-free fast path. Filtering state created lazily inside this loop would be
# loop-carried (phi nodes reverse-mode Enzyme cannot invert), so rows are processed
# assuming no HMM outcome; the first row that produces one hands all remaining rows
# to `_ll_rows_hmm`, which allocates its state once up front. Non-HMM
# models never allocate any filtering state. `obs_cols` is unused: the columns come
# from `obs_series` as compile-time constants.
function _ll_rows_obs(
        dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache, sol_accessors,
        obs_f::F, ctx::C, sol_acc::SA, const_cov::CC, obs_series::OS,
        vrows::Vector{V}, obs_cols, ::Type{T}, rb = nothing
    ) where {F, C, SA, CC, OS, V, T}
    ll = zero(T)
    st = _row_start(T, ctx, const_cov, obs_series)
    for i in eachindex(vrows)
        obs, st = _row_obs(T, st, obs_f, _row_ctx(ctx, rb, i), sol_acc, const_cov, obs_series, vrows, i)
        if _row_has_hmm_dist(obs, obs_series)
            ll_hmm = _ll_rows_hmm(obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i, T)
            isfinite(ll_hmm) || return T(-Inf)
            return ll + ll_hmm
        end
        ll = @inline _accum_obs_cols(ll, obs, obs_series, i)
        isfinite(ll) || return T(-Inf)
    end
    return ll
end

# Original per-row path for individuals whose random effects vary across rows
# (multiple RE levels within one individual; non-DE models only). η must be
# re-selected per row, so the formula context cannot be hoisted.
function _loglikelihood_individual_rowwise(
        dm::DataModel, idx::Int, θ, η_ind,
        cache::_LLCache, sol_accessors
    )
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    T_el = promote_type(eltype(θ), eltype(η_ind))
    isempty(obs_rows) && return zero(T_el)
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    vary_cache = cache.vary_cache === nothing ? nothing : cache.vary_cache[idx]
    vrows = vary_cache !== nothing ? vary_cache :
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)),
            _get_col(get_df(dm), get_time_col(dm))[obs_rows], length(obs_rows)
        )
    # Behind the barrier below the row-η axes are concrete, and each row's η is gathered
    # by index from `row_map`. `convert` pins the result to `T_el` (AD-safe, identity when
    # already `T_el`), per branch so that it is static for the usual layout.
    lay = _row_re_static_layout(dm, idx, η_ind, cache, length(obs_rows))
    sol_acc = sol_accessors === nothing ? NamedTuple() : sol_accessors
    lay !== nothing && return convert(
        T_el,
        _ll_rows_obs_rowwise(
            dm, θ, η_ind, cache, model.formulas.obs,
            sol_acc, const_cov, obs_series, vrows, lay.axs, lay.row_map, T_el
        )
    )::T_el
    lay_any = _row_re_layout(dm, idx, η_ind, cache, length(obs_rows))
    return convert(
        T_el,
        _ll_rows_obs_rowwise(
            dm, θ, η_ind, cache, model.formulas.obs,
            sol_acc, const_cov, obs_series, vrows, lay_any.axs, lay_any.row_map, T_el
        )
    )::T_el
end

# Row loop of `_loglikelihood_individual_rowwise` behind a function barrier: every
# argument arrives concretely typed, so the per-row preDE, formulas and logpdf calls
# dispatch statically (as in `_ll_rows_obs`, with the per-row η). HMM-free fast path;
# the first HMM-producing row hands the remainder to `_ll_rows_hmm_rowwise`.
function _ll_rows_obs_rowwise(
        dm::DataModel, θ, η_ind, cache::_LLCache, obs_f::F,
        sol_acc::SA, const_cov::CC, obs_series::OS, vrows::Vector{V}, axs::AX,
        row_map::Matrix{Int}, ::Type{T}
    ) where {F, SA, CC, OS, V, AX, T}
    ll = zero(T)
    st = nothing
    # One buffer for all rows: a row's η is consumed before the next one is gathered.
    buf = Vector{eltype(η_ind)}(undef, size(row_map, 1))
    for i in eachindex(vrows)
        η_row = _row_re_gather(η_ind, axs, row_map, i, buf)
        pre = calculate_prede(get_model(dm), θ, η_row, const_cov)
        ctx = (;
            fixed_effects = θ, random_effects = η_row, prede = pre,
            helpers = cache.helpers, model_funs = cache.model_funs,
        )
        obs, st = _row_obs(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i)
        if _row_has_hmm_dist(obs, obs_series)
            ll_hmm = _ll_rows_hmm_rowwise(dm, θ, η_ind, cache, obs_f, sol_acc, const_cov, obs_series, vrows, axs, row_map, i, T)
            isfinite(ll_hmm) || return T(-Inf)
            return ll + ll_hmm
        end
        ll = @inline _accum_obs_cols(ll, obs, obs_series, i)
        isfinite(ll) || return T(-Inf)
    end
    return ll
end

# One HMM observation column of one row, specialized on the concrete `dist`/`y` types
# (a function barrier where they are not inferred). Returns `(v, status)`:
# `:ok` (add v), `:prior` (missing observation, prior updated), `:bad` (likelihood -Inf).
function _hmm_row_column(
        dist, y, j::Int, hmm_seen, hmm_init, hmm_has_prior, hmm_priors, hmm_lost, ::Type{T_hmm}
    ) where {T_hmm}
    if !hmm_seen[j]
        init_probs = dist isa CoarsedObservedStatesMarkovModel ?
            dist.base_dist.initial_dist.p : dist.initial_dist.p
        buf = Vector{T_hmm}(undef, length(init_probs))
        copyto!(buf, init_probs)
        hmm_init[j] = buf
        hmm_seen[j] = true
    end
    init_p = hmm_init[j]
    prior = hmm_has_prior[j] ? hmm_priors[j] : nothing
    # Only the call sits in the try, so no distribution struct is live across it: Enzyme
    # forward mode cannot type the struct copies a try region otherwise creates.
    res = try
        _hmm_row_eval(dist, init_p, prior, y)
    catch err
        (err isa DomainError || err isa ArgumentError) && return (T_hmm(-Inf), :bad)
        rethrow(err)
    end
    if y === missing
        hmm_priors[j] = res
        hmm_has_prior[j] = true
        return (zero(T_hmm), :prior)
    end
    v = res[1]
    if !isfinite(v)
        T_hmm <: ForwardDiff.Dual && (hmm_lost[j] = Inf)
        return (T_hmm(-Inf), :bad)
    end
    T_hmm <: ForwardDiff.Dual && length(res) > 2 && (hmm_lost[j] = _hmm_lost(hmm_lost[j], res[3], res[4], v))
    hmm_priors[j] = res[2]
    hmm_has_prior[j] = true
    return (convert(T_hmm, v), :ok)
end

# One filter step of `_hmm_row_column`, without exception handling (the caller catches
# numeric errors). check_args=false inside `_hmm_pin_initial_probs`: degenerate
# posteriors must not throw; the caller's isfinite guard catches a NaN logpdf. The
# continuous-time families propagate the hidden state once for both the likelihood and
# the posterior (bit-identical to separate calls).
@noinline function _hmm_row_eval(dist::DiscreteTimeDiscreteStatesHMM, init_p, prior, y)
    # Same ops as the generic method without rebuilding (and re-validating) the HMM.
    v = prior === nothing ? init_p : prior
    p = _hmm_propagate_dt(dist.transition_matrix, v)
    s = sum(p)
    y === missing && return p ./ s
    return _hmm_dt_logpdf_and_posterior(p, s, dist.emission_dists, y)
end

@noinline function _hmm_row_eval(dist, init_p, prior, y)
    dist_use = _hmm_with_prior(_hmm_pin_initial_probs(dist, init_p), prior)
    y === missing && return probabilities_hidden_states(dist_use)
    return _hmm_logpdf_and_posterior(dist_use, y)
end

# Forward-filtering state of one individual, one slot per outcome column, allocated once
# up front (assigned-once slots, no loop-carried phi nodes). The per-column prior store is
# positional instead of a `Dict{Symbol, Any}`: both keep the HMM row loops
# reverse-mode-AD-friendly and avoid hashing on the hot path.
function _hmm_filter_state(n_cols::Int, ::Type{T}) where {T}
    return (
        falses(n_cols), Vector{Vector{T}}(undef, n_cols),
        falses(n_cols), Vector{Vector{T}}(undef, n_cols),
        fill(T <: ForwardDiff.Dual ? _hmm_floor(T) : -Inf, n_cols),      # duals: what the filter lost (`_hmm_lost`)
    )
end

# All outcome columns of one HMM row, unrolled (see `_row_has_hmm_dist`); column `j` uses
# slot `j` of the filter state `fs`. Returns `(ll, ok)`, `ok == false` meaning the
# individual's likelihood is -Inf.
@generated function _hmm_accum_cols(ll::T, obs, obs_series::NamedTuple{C}, i, fs) where {T, C}
    ex = Expr(:block)
    for (j, col) in enumerate(C)
        q = QuoteNode(col)
        push!(
            ex.args, quote
                y = getfield(obs_series, $q)[i]
                dist = getproperty(obs, $q)
                if _is_hmm_dist(dist)
                    v, st = _hmm_row_column(dist, y, $j, fs..., $T)::Tuple{$T, Symbol}
                    st === :bad && return ($T(-Inf), false)
                    st === :ok && (ll += v)
                else
                    ll = _accum_obs_val(ll, y, dist, $q, i)
                    isfinite(ll) || return ($T(-Inf), false)
                end
            end
        )
    end
    push!(ex.args, :(return (ll, true)))
    return ex
end

# ForwardDiff path for an individual whose only HMM-family outcome is a univariate
# discrete- or continuous-time HMM: collect each row's transition matrix and emission
# logpdf values, run the filter and its hand-written reverse pass on the values
# (`_hmm_dt_adjoint_values` / `_hmm_ct_adjoint_values`, cached across chunks), then
# contract the adjoints with the input partials. Returns NaN when the rows do not fit that
# shape, and the caller falls back to the generic Dual filter. Not `nothing`: Enzyme's reverse
# mode stopped at a function that returns `Union{Nothing, T}`, or gave a gradient of 0.
# ponytail: one HMM column only; several HMM columns take the generic path.
const _HMM_DT_ADJOINT = Ref(true)

const _AdjDTHMM = Union{DiscreteTimeDiscreteStatesHMM, MVDiscreteTimeDiscreteStatesHMM}
const _AdjCTHMM = Union{ContinuousTimeDiscreteStatesHMM, MVContinuousTimeDiscreteStatesHMM}
const _MVHMM = Union{MVDiscreteTimeDiscreteStatesHMM, MVContinuousTimeDiscreteStatesHMM}

function _single_dt_hmm_col(obs, obs_series::NamedTuple{C}) where {C}
    found = nothing
    for col in C
        d = getproperty(obs, col)
        _is_hmm_dist(d) || continue
        (found === nothing && d isa Union{_AdjDTHMM, _AdjCTHMM}) || return nothing
        found = col
    end
    return found === nothing ? nothing : Val(found)
end

@generated function _accum_other_cols(ll::T, obs, obs_series::NamedTuple{C}, i, ::Val{skip}) where {T, C, skip}
    ex = Expr(:block)
    for col in C
        col === skip && continue
        q = QuoteNode(col)
        push!(
            ex.args, quote
                ll = _accum_obs_val(ll, getfield(obs_series, $q)[i], getproperty(obs, $q), $q, i)
                isfinite(ll) || return $T(-Inf)
            end
        )
    end
    push!(ex.args, :(return ll))
    return ex
end

function _ll_rows_hmm_adjoint(
        obs_f::F, ctx::C, sol_acc::SA, const_cov::CC, obs_series::OS,
        vrows::Vector{V}, i_start::Int, ::Type{T}, behind::Bool = false
    ) where {F, C, SA, CC, OS, V, T}
    st = _row_state(T, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start)
    obs1, _ = _row_obs(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start)
    col = _single_dt_hmm_col(obs1, obs_series)
    col === nothing && return T(NaN)
    return _ll_rows_hmm_adjoint_col(
        obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start, col,
        getproperty(obs1, typeof(col).parameters[1]), T, behind
    )
end

function _ll_rows_hmm_adjoint_col(
        obs_f::F, ctx::C, sol_acc::SA, const_cov::CC, obs_series::OS,
        vrows::Vector{V}, i_start::Int, ::Val{col}, d1::D, ::Type{T}, behind::Bool
    ) where {F, C, SA, CC, OS, V, col, D <: _AdjCTHMM, T}
    # Shared generator object and data-valued Δt (the hoisted case); otherwise generic.
    d1.Δt isa ForwardDiff.Dual && return T(NaN)
    Q = d1.transition_matrix
    # Without partials of this Dual level in Q (Laplace's η-Hessian) the generic Dual filter is
    # cheaper; it calls back with `behind` where it can differ from the Float64 filter.
    T <: ForwardDiff.Dual && !behind && !(eltype(Q) <: ForwardDiff.Dual{ForwardDiff.tagtype(T)}) && return T(NaN)
    K = d1.n_states
    n = length(vrows) - i_start + 1
    Δts = Vector{Float64}(undef, n)
    observed = Vector{Bool}(undef, n)
    ys = getfield(obs_series, col)
    rows = i_start:length(vrows)
    ems1 = d1.emission_dists
    Ems = Vector{typeof(ems1)}(undef, n)
    ll = zero(T)
    st = _row_state(T, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start)
    for (t, i) in enumerate(rows)
        obs, st = _row_obs(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i)
        ll = _accum_other_cols(ll, obs, obs_series, i, Val(col))
        isfinite(ll) || return T(-Inf)
        d = getproperty(obs, col)
        (
            d isa _AdjCTHMM && d.transition_matrix === Q &&
                d.Δt isa Real && !(d.Δt isa ForwardDiff.Dual) &&
                d.propagation_mode === d1.propagation_mode && d.emission_dists isa typeof(ems1)
        ) || return T(NaN)
        Δts[t] = Float64(d.Δt)
        (isfinite(Δts[t]) && Δts[t] >= 0) || return T(NaN)
        Ems[t] = d.emission_dists
        observed[t] = ys[i] !== missing
    end
    em = _hmm_collect_emissions(Ems, ems1, observed, ys, rows, K, T, d1)
    em === nothing && return T(-Inf)
    Ev, Ed, shared = em
    T <: ForwardDiff.Dual || return ll + _hmm_ct_forward_ll(d1.initial_dist.p, Q, Δts, d1.propagation_mode, Ev, observed)
    res = try
        _hmm_ct_adjoint_values(d1.initial_dist.p, Q, Δts, d1.propagation_mode, Ev, observed, T)
    catch err
        (err isa DomainError || err isa ArgumentError) && return T(-Inf)
        rethrow(err)
    end
    return ll + _hmm_ct_assemble(res, d1, Q, ems1, shared, Ed, ys, rows, observed, T)
end

function _hmm_ct_assemble(res, d1, Q, ems1, shared, Ed, ys, rows, observed, ::Type{T}) where {T}
    llv, vbar0, Qbar, Ebar = res
    isfinite(llv) || return T(-Inf)
    acc = zero(ForwardDiff.Partials{ForwardDiff.npartials(T), ForwardDiff.valtype(T)})
    acc = _hmm_dt_contract_vP(acc, vbar0, [Qbar], d1.initial_dist.p, [Q], 1:1, T)
    obs_idx = findall(observed)
    obs_rows = rows[obs_idx]
    for k in eachindex(ems1)
        if shared
            acc = _hmm_em_contract(acc, ems1[k], ys, obs_rows, view(Ebar, k, obs_idx), T)
        else
            for t in obs_idx
                acc = _adj_acc(acc, Ebar[k, t], Ed[k, t], T)
            end
        end
    end
    return T(llv, acc)
end

function _ll_rows_hmm_adjoint_col(
        obs_f::F, ctx::C, sol_acc::SA, const_cov::CC, obs_series::OS,
        vrows::Vector{V}, i_start::Int, ::Val{col}, d1::D, ::Type{T}, ::Bool
    ) where {F, C, SA, CC, OS, V, col, D, T}
    M = typeof(d1.transition_matrix)
    K = d1.n_states
    n = length(vrows) - i_start + 1
    Ps = Vector{M}(undef, n)
    observed = Vector{Bool}(undef, n)
    ys = getfield(obs_series, col)
    rows = i_start:length(vrows)
    ems1 = d1.emission_dists
    Ems = Vector{typeof(ems1)}(undef, n)
    ll = zero(T)
    st = _row_state(T, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start)
    for (t, i) in enumerate(rows)
        obs, st = _row_obs(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i)
        ll = _accum_other_cols(ll, obs, obs_series, i, Val(col))
        isfinite(ll) || return T(-Inf)
        d = getproperty(obs, col)
        (
            d isa _AdjDTHMM && d.transition_matrix isa M &&
                d.emission_dists isa typeof(ems1)
        ) || return T(NaN)
        Ps[t] = d.transition_matrix
        Ems[t] = d.emission_dists
        observed[t] = ys[i] !== missing
    end
    em = _hmm_collect_emissions(Ems, ems1, observed, ys, rows, K, T, d1)
    em === nothing && return T(-Inf)
    Ev, Ed, shared = em
    T <: ForwardDiff.Dual || return ll + _hmm_dt_forward_ll(d1.initial_dist.p, Ps, Ev, observed)
    group, reps = _hmm_adj_groups(Ps)
    res = _hmm_dt_adjoint_values(d1.initial_dist.p, Ps, Ev, observed, group, reps, T)
    return ll + _hmm_dt_assemble(res, d1, Ps, reps, ems1, shared, Ed, ys, rows, observed, T)
end

# Multivariate HMMs: per-state emission log-density over the components of a row.
_hmm_state_obs(::Any, y) = y
_hmm_state_obs(d1::_MVHMM, y) = (_mv_check_obs_length(d1, y); _mv_prepare_row(y))
_hmm_state_logpdf(::Any, d, y) = _outcome_logpdf(d, y)
_hmm_state_logpdf(::_MVHMM, d, row) = _mv_emission_logpdf(d, row)

# Emission logpdf values (K × n). When every row carries the same emission object
# (hoisted) the partials are later contracted in parameter space (shared = true);
# otherwise the Dual logpdfs are kept in Ed.
function _hmm_collect_emissions(Ems::Vector, ems1, observed, ys, rows, K::Int, ::Type{T}, d1) where {T}
    n = length(rows)
    stripped = T <: ForwardDiff.Dual ? map(d -> _hmm_em_strip(d, T), ems1) : nothing
    shared = stripped !== nothing && all(!isnothing, stripped) && all(e -> e === ems1, Ems)
    Vt = ForwardDiff.valtype(T)
    Ev = Matrix{Vt}(undef, K, n)
    Ed = (shared || !(T <: ForwardDiff.Dual)) ? Matrix{T}(undef, 0, 0) : Matrix{T}(undef, K, n)
    try
        for (t, i) in enumerate(rows)
            observed[t] || continue
            y = _hmm_state_obs(d1, ys[i])
            for k in 1:K
                if shared
                    Ev[k, t] = convert(Vt, _outcome_logpdf(stripped[k], y))
                else
                    e = convert(T, _hmm_state_logpdf(d1, Ems[t][k], y))
                    isempty(Ed) || (Ed[k, t] = e)
                    Ev[k, t] = ForwardDiff.value(e)
                end
            end
        end
    catch err
        (err isa DomainError || err isa ArgumentError) || rethrow(err)
        return nothing
    end
    return Ev, Ed, shared
end

# Function barrier (the cached result is untyped).
function _hmm_dt_assemble(res, d1, Ps, reps, ems1, shared, Ed, ys, rows, observed, ::Type{T}) where {T}
    llv, vbar0, Pbars, Ebar = res
    isfinite(llv) || return T(-Inf)
    acc = zero(ForwardDiff.Partials{ForwardDiff.npartials(T), ForwardDiff.valtype(T)})
    acc = _hmm_dt_contract_vP(acc, vbar0, Pbars, d1.initial_dist.p, Ps, reps, T)
    obs_idx = findall(observed)
    obs_rows = rows[obs_idx]
    for k in eachindex(ems1)
        if shared
            acc = _hmm_em_contract(acc, ems1[k], ys, obs_rows, view(Ebar, k, obs_idx), T)
        else
            for t in obs_idx
                acc = _adj_acc(acc, Ebar[k, t], Ed[k, t], T)
            end
        end
    end
    return T(llv, acc)
end

# HMM row loop from row `i_start` on, behind a function barrier with the hoisted row
# context of `_ll_rows_obs` (all arguments concrete).
function _ll_rows_hmm(
        obs_f::F, ctx::C, sol_acc::SA, const_cov::CC, obs_series::OS,
        vrows::Vector{V}, i_start::Int, ::Type{T}
    ) where {F, C, SA, CC, OS, V, T}
    # Float64 too: one forward loop over collected rows instead of per-row HMM objects. NaN means
    # that it does not apply: with `nothing`, Enzyme returned a gradient of zero.
    if (T <: ForwardDiff.Dual || T === Float64) && _HMM_DT_ADJOINT[]
        r = _ll_rows_hmm_adjoint(obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start, T)
        isnan(r) || return r
    end
    fs = _hmm_filter_state(length(obs_series), T)
    ll = zero(T)
    st = _row_state(T, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start)
    for i in i_start:length(vrows)
        obs, st = _row_obs(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i)
        ll, ok = _hmm_accum_cols(ll, obs, obs_series, i, fs)
        ok || break      # ll is -Inf
    end
    if T <: ForwardDiff.Dual && _HMM_DT_ADJOINT[] && any(>(_hmm_lost_max(T)), last(fs))
        r = _ll_rows_hmm_adjoint(obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i_start, T, true)
        isnan(r) || return r
    end
    return ll
end

# HMM row loop for rowwise random effects, with the arguments of `_ll_rows_obs_rowwise`. The rows
# before `i_start` only give the state.
function _ll_rows_hmm_rowwise(
        dm::DataModel, θ, η_ind, cache::_LLCache, obs_f::F, sol_acc::SA, const_cov::CC, obs_series::OS,
        vrows::Vector{V}, axs::AX, row_map::Matrix{Int}, i_start::Int, ::Type{T}
    ) where {F, SA, CC, OS, V, AX, T}
    fs = _hmm_filter_state(length(obs_series), T)
    ll = zero(T)
    st = nothing
    for i in eachindex(vrows)
        η_row = _row_re_gather(η_ind, axs, row_map, i)
        ctx = (;
            fixed_effects = θ, random_effects = η_row,
            prede = calculate_prede(get_model(dm), θ, η_row, const_cov),
            helpers = cache.helpers, model_funs = cache.model_funs,
        )
        obs, st = _row_obs(T, st, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, i)
        i < i_start && continue
        ll, ok = _hmm_accum_cols(ll, obs, obs_series, i, fs)
        ok || return T(-Inf)
    end
    return ll
end

function _resid_stats_individual(dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache)
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    vary_cache = cache.vary_cache === nothing ? nothing : cache.vary_cache[idx]
    if η_ind isa NamedTuple
        η_ind = ComponentArray(η_ind)
    end

    sol_accessors = nothing
    pre = nothing
    if get_de(model) !== nothing
        pre = calculate_prede(model, θ, η_ind, const_cov)
        sol_accessors = _ll_solve_de(dm, idx, θ, η_ind, cache, pre)
        sol_accessors === nothing &&
            return (zero(promote_type(eltype(θ), Float64)), 0, false)
    end

    resid_ss = zero(promote_type(eltype(θ), Float64))
    resid_n = 0
    obs_cols = get_obs_cols(dm)
    time_col = vary_cache === nothing ? _get_col(get_df(dm), get_time_col(dm))[obs_rows] :
        nothing
    rowwise_re = _needs_rowwise_random_effects(dm, idx; obs_only = true)
    # Row-constant formula context, hoisted as in `_loglikelihood_individual`;
    # the rowwise path keeps the per-row η selection.
    pre === nothing && !rowwise_re && (pre = calculate_prede(model, θ, η_ind, const_cov))
    ctx = rowwise_re ? nothing :
        (;
            fixed_effects = θ, random_effects = η_ind, prede = pre,
            helpers = cache.helpers, model_funs = cache.model_funs,
        )
    sol_acc = sol_accessors === nothing ? NamedTuple() : sol_accessors
    row_tmpl = if rowwise_re && !isempty(obs_rows)
        η_ind isa NamedTuple && (η_ind = ComponentArray(η_ind))
        _row_re_template(dm, idx, 1, η_ind; obs_only = true)
    else
        nothing
    end
    for i in eachindex(obs_rows)
        vary = vary_cache === nothing ? _varying_at(dm, ind, i, time_col) : vary_cache[i]
        obs = if rowwise_re
            η_row = _row_random_effects_fill(dm, idx, i, η_ind, row_tmpl; obs_only = true)
            sol_accessors === nothing ?
                calculate_formulas_obs(model, θ, η_row, const_cov, vary) :
                calculate_formulas_obs(model, θ, η_row, const_cov, vary, sol_accessors)
        else
            _has_recursion(ctx.helpers) && return (resid_ss, resid_n, false)
            model.formulas.obs(ctx, sol_acc, const_cov, vary)
        end
        for col in obs_cols
            dist = getproperty(obs, col)
            dist isa Normal || return (resid_ss, resid_n, false)
            y = getfield(obs_series, col)[i]
            y === missing && continue
            resid = y - dist.μ
            resid_ss += resid * resid
            resid_n += 1
        end
    end
    return (resid_ss, resid_n, true)
end

# Constants in the value type of `z`, so Float32 fits stay Float32 (#412); for Float64 they
# are the former literals.
@inline function _fast_logpdf(dist::Normal, y)
    σ = dist.σ
    σ > 0 || return _neg_inf_of(typeof(σ))
    z = (y - dist.μ) / σ
    R = _acc_real(typeof(z))
    return -log(σ) - R(0.5) * log(R(2π)) - R(0.5) * z * z
end

@inline function _fast_logpdf(dist::LogNormal, y)
    σ = dist.σ
    y > 0 || return _neg_inf_of(typeof(σ))
    σ > 0 || return _neg_inf_of(typeof(σ))
    ly = log(y)
    z = (ly - dist.μ) / σ
    R = _acc_real(typeof(z))
    return -ly - log(σ) - R(0.5) * log(R(2π)) - R(0.5) * z * z
end

# ForwardDiff orders Duals lexicographically, so p = Dual(1.0, +ε) fails `p <= 1` although
# p = 1.0 passes: range checks on a probability compare its primal value (#593).
@inline function _fast_logpdf(dist::Bernoulli, y)
    p = dist.p
    p0 = _primal(p)
    (p0 >= 0 && p0 <= 1) || return _neg_inf_of(typeof(p))
    return y == 1 ? log(p) : y == 0 ? log1p(-p) : _neg_inf_of(typeof(p))
end

# StatsFuns' `binomlogpdf` clamps p and tests `p > 1`, which drops a saturated Dual to -Inf
# (or its derivative to 0). Only p0 in {0, 1} is handled here; interior p keeps Distributions.
@inline function _fast_logpdf(dist::Binomial{<:ForwardDiff.Dual}, y)
    p = dist.p
    p0 = _primal(p)
    0 < p0 < 1 && return nothing
    (p0 == 0 || p0 == 1) || return -Inf
    n = dist.n
    (0 <= y <= n && isinteger(y)) || return -Inf
    return _xlogy(y, p) + _xlogy(n - y, 1 - p)
end

# Outcome distributions built from others. With Dual parameters the components are scored
# like scalar outcomes, recursively (#604); without Duals Distributions evaluates them.
const _UnivariateProduct = Union{Distributions.Product, Distributions.ProductDistribution{<:Any, 0}}
const _DiscreteAffine = Distributions.AffineDistribution{<:Any, Distributions.Discrete}
const _OutcomeContainer = Union{_UnivariateProduct, MixtureModel, Distributions.Censored, Truncated, _DiscreteAffine}

@inline _outcome_parts(d::Distributions.Product) = d.v
@inline _outcome_parts(d::Distributions.ProductDistribution) = d.dists
@inline _outcome_parts(d::MixtureModel) = components(d)
@inline _outcome_parts(d::Distributions.Censored) = (d.uncensored,)
@inline _outcome_parts(d::Truncated) = (d.untruncated,)
@inline _outcome_parts(d::_DiscreteAffine) = (d.ρ,)

const _ScalMvNormal = MvNormal{<:Real, <:Distributions.PDMats.ScalMat}
const _DiagMvNormal = MvNormal{<:Real, <:Distributions.PDMats.PDiagMat}

# The outcome distribution of the observed elements of a masked cell: independent
# components, so the marginal keeps the observed ones. `nothing` for a fully observed cell
# under any other distribution, which is then scored whole.
function _observed_dist(dist, y::_MaskedCell, col, i)
    length(y.idx) == length(y) && return nothing
    error(
        "Column $(col) row $(i) is a partially observed array. Element-wise `missing` is " *
            "supported for `product_distribution` of univariate components, `CategoricalLogitsSequence` and `MvNormal` " *
            "with isotropic or diagonal covariance, not for $(nameof(typeof(dist))). " *
            "Marginalising a dense-covariance Gaussian over the missing elements is not " *
            "implemented. Supply every element or set the whole cell to `missing`."
    )
end
@inline function _observed_dist(d::_ScalMvNormal, y::_MaskedCell, col, i)
    _check_cell_length(d, y, col, i)
    return MvNormal(d.μ[y.idx], Distributions.PDMats.ScalMat(length(y.idx), d.Σ.value))
end
@inline function _observed_dist(d::_DiagMvNormal, y::_MaskedCell, col, i)
    _check_cell_length(d, y, col, i)
    return MvNormal(d.μ[y.idx], Distributions.PDMats.PDiagMat(d.Σ.diag[y.idx]))
end
@inline function _observed_dist(d::_UnivariateProduct, y::_MaskedCell, col, i)
    _check_cell_length(d, y, col, i)
    return product_distribution(collect(_outcome_parts(d))[y.idx])
end
@inline function _observed_dist(d::CategoricalLogitsSequence, y::_MaskedCell, col, i)
    _check_cell_length(d, y, col, i)
    return CategoricalLogitsSequence(view(d.logits, :, y.idx))
end
@inline function _check_cell_length(d, y, col, i)
    length(d) == length(y) && return nothing
    throw(DimensionMismatch("Column $(col) row $(i): the cell has $(length(y)) elements, the outcome distribution $(length(d))."))
end

# Read off the type, except that a vector of different component types hides theirs.
_type_has_dual(T) = T isa DataType && (T <: ForwardDiff.Dual || any(_type_has_dual, T.parameters))
@generated _holds_dual(d) = _type_has_dual(d)
@inline _has_dual(d) = _holds_dual(d)
@inline _has_dual(d::_OutcomeContainer) = _holds_dual(d) || any(_has_dual, _outcome_parts(d))

# Enzyme takes the same way: it ended the process in `logpdf` of a mixture under `strictAliasing!(false)`.
@inline _fast_logpdf(d::_OutcomeContainer, y) = _has_dual(d) || _nl_within_enzyme(nothing) ? _container_logpdf(d, y) : nothing

@inline function _component_logpdf(d, y)
    v = _fast_logpdf(d, y)
    return v === nothing ? _logpdf_ad(d, y) : v
end

# `nothing` leaves the value to `logpdf`, e.g. for a DimensionMismatch or a missing component.
@inline _container_logpdf(d, y) = nothing
function _container_logpdf(d::_UnivariateProduct, y::AbstractArray{<:Real})
    size(d) == size(y) || return nothing
    return sum(Broadcast.instantiate(Broadcast.broadcasted(_component_logpdf, _outcome_parts(d), y)))
end

# log Σ w exp(l) with a running primal shift m. The weights stay outside the logs, so a
# weight of 0 keeps its derivative (second pass, after m is known). ponytail: a component
# with l = -Inf (partials NaN or Inf) adds no derivative; the exact one needs its density.
function _container_logpdf(d::MixtureModel, y)
    w, cs = probs(d), components(d)
    m = -Inf
    s = zero(eltype(w))
    for positive in (true, false), k in eachindex(w, cs)
        (_primal(w[k]) > 0) == positive || continue
        l = _component_logpdf(cs[k], y)
        l0 = _primal(l)
        l0 == -Inf && continue
        if positive
            l0 < Inf || return l
            l0 > m && (s *= exp(m - l0); m = l0)
        end
        # above m + 700 only at weight 0, where exp would overflow
        l0 < m + 700 && (s += w[k] * exp(l - m))
    end
    return m == -Inf ? m : m + log(s)
end

# At a censoring bound the mass is a cdf (`_censored_mass`).
function _container_logpdf(d::Distributions.Censored, y::Real)
    inside = (d.lower === nothing || y > d.lower) && (d.upper === nothing || y < d.upper)
    inside || return _censored_mass(d.uncensored, d.lower, d.upper, y)
    return _has_dual(d.uncensored) || _nl_within_enzyme(nothing) ? _component_logpdf(d.uncensored, y) : nothing
end
_container_logpdf(d::Truncated, y::Real) = _logpdf_ad(d, y)
_container_logpdf(d::_DiscreteAffine, y::Real) = _component_logpdf(d.ρ, (y - d.μ) / d.σ)

# `logpdf` at outcome sites outside `_accum_obs_val` (FOCE, HMM emissions, copula margins);
# a saturated Dual Binomial is scored as there (#593), also inside a container (#604), and so
# is `y = 0` of a `Geometric`. Every other distribution is plain `logpdf`.
@inline _outcome_logpdf(d, y) = logpdf(d, y)
@inline function _outcome_logpdf(d::Union{Binomial{<:ForwardDiff.Dual}, Geometric, _OutcomeContainer}, y)
    v = _fast_logpdf(d, y)
    return v === nothing ? logpdf(d, y) : v
end
# At rate 0 (no exposure) the derivative of `logpdf` is 0 / 0, that of `-λ` is right.
@inline _outcome_logpdf(d::Poisson{<:ForwardDiff.Dual}, y) =
    iszero(y) && iszero(_primal(d.λ)) ? -d.λ : logpdf(d, y)

# Formulas build Bernoulli, Binomial, Geometric, NegativeBinomial, Poisson, Categorical and
# MixtureModel (its weights, #604) through here (`_PROB_CHECKED_DISTS`). Float64 arguments
# take the plain constructor; with Duals the argument check runs on the primal values (same
# DomainError as Float64) and is skipped on the Duals, whose lexicographic order rejects a
# saturated p = Dual(1.0, +ε).
@inline _outcome_dist(D, args...) = D(args...)
@inline function _outcome_dist(
        D::Union{Type{Bernoulli}, Type{Binomial}, Type{Geometric}, Type{NegativeBinomial}, Type{Poisson}, Type{Categorical}},
        args...
    )
    _any_dual(args...) || return D(args...)
    D(map(_primal, args)...)
    return D(args...; check_args = false)
end
@inline _outcome_dist(D::Type{MixtureModel}, c::Vector{<:Distribution}, w::AbstractVector{<:ForwardDiff.Dual}) =
    D(c, _outcome_dist(Categorical, w))
# `a^b` with a non-literal exponent in @formulas and @helpers (#639). ForwardDiff's rule for
# two Duals has no zero-partials shortcut, so nested Duals give 0 * Inf = NaN for a base that
# is zero in every entry (a state at a zero initial value). Its `Dual^Real` rule treats such
# a base as a constant; so does this, and 0^y = 0 for y > 0.
@inline _pow(x, y) = x^y
@inline function _pow(x::ForwardDiff.Dual, y::ForwardDiff.Dual)
    r = x^y
    return _all_zero(x) && _primal(y) > 0 ? zero(r) : r
end
# The constructor as a function value, for `map(Bernoulli, p)` in @formulas and @helpers.
struct _OutcomeCtor{D} end
@inline (::_OutcomeCtor{D})(args...) where {D} = _outcome_dist(D, args...)
@inline _any_dual() = false
@inline _any_dual(a, rest...) = a isa ForwardDiff.Dual || a isa AbstractArray{<:ForwardDiff.Dual} || _any_dual(rest...)

# `0 * log(0) == NaN` would score the valid boundary case Poisson(0) at y=0 as
# impossible; xlogy fixes the limit and keeps a zero (Dual) derivative there (#249).
@inline _xlogy(y, x) = iszero(y) ? zero(x) : y * log(x)

@inline function _fast_logpdf(dist::Poisson, y)
    λ = dist.λ
    _primal(λ) >= 0 || return -Inf
    y < 0 && return -Inf
    y_int = floor(Int, y)
    y_int == y || return -Inf
    return _xlogy(y_int, λ) - λ - SpecialFunctions.logfactorial(y_int)
end

# `logpdf` adds `y * log(1 - p)`, which is NaN for `y = 0` at p = 1 (mean 0).
@inline _fast_logpdf(dist::Geometric, y) = iszero(y) ? log(dist.p) : nothing

@inline _fast_logpdf(dist::MvNormal{<:Real, <:Distributions.PDMats.PDMat}, y::AbstractVector{<:Real}) =
    _logpdf_ad(dist, y)

@inline _fast_logpdf(::Any, ::Any) = nothing

# `logpdf` with the same value up to rounding, but for a dense MvNormal the whitening solve
# reads the stored triangle (scalar substitution) or uses the 3-argument `ldiv!`. Julia 1.12.7's `LowerTriangular \ x` (BLAS eltypes) runs the 2-argument
# `ldiv!`, which picks the triangle by value (`istriu`): at an exactly diagonal Cholesky factor
# Enzyme reverse then drops the off-diagonal covariance gradient (#371).
@inline _logpdf_ad(dist, x) = logpdf(dist, x)
# Distributions' normalizer of a truncation at ±Inf has NaN partials for a Dual scale
# ((Inf - μ) / σ), and likewise at a support edge (log(0) at 0 for LogNormal); such a
# bound truncates nothing, so only the other bound enters the normalizer. A discrete
# distribution keeps `logtp` for its lower bound, which includes the mass at the bound.
function _logpdf_ad(d::Truncated, x::Real)
    lo_inf, hi_inf = _trunc_inert(d)
    d0 = d.untruncated
    insupport(d, x) || return logpdf(d, x)
    lo_inf && hi_inf && return _outcome_logpdf(d0, x)
    # plain numbers keep the cdf itself, which is finite below 1e-308 as well
    own = d0 isa _OwnCdf
    own && !(d.logtp isa AbstractFloat) && return _outcome_logpdf(d0, x) - d.logtp
    lo_inf && return _outcome_logpdf(d0, x) - (own ? _mass_log(d0, d.upper, Val(1)) : logcdf(d0, d.upper))
    hi_inf && d0 isa ContinuousUnivariateDistribution &&
        return _outcome_logpdf(d0, x) - (own ? _mass_log(d0, d.lower, Val(2)) : logccdf(d0, d.lower))
    return _outcome_logpdf(d0, x) - d.logtp
end

# Bounds of a truncation that truncate nothing (absent, ±Inf, or outside the support).
function _trunc_inert(d::Truncated)
    lo, hi, d0 = d.lower, d.upper, d.untruncated
    return lo === nothing || isinf(lo) || lo <= minimum(d0), hi === nothing || isinf(hi) || hi >= maximum(d0)
end

# `d` without its inert bounds: the moments of a Truncated with a Dual bound at ±Inf have
# NaN partials, which demoted the Pooled plug-in to zero (#566), as has the normalizer that
# `logpdf` reads in the samplers of the Turing extension.
_trunc_finite(d) = d
function _trunc_finite(d::Truncated)
    lo_inf, hi_inf = _trunc_inert(d)
    lo_inf && hi_inf && return d.untruncated
    lo_inf && return truncated(d.untruncated; upper = d.upper)
    hi_inf && return truncated(d.untruncated; lower = d.lower)
    return d
end
function _logpdf_ad(d::MvNormal{<:Real, <:Distributions.PDMats.PDMat}, x::AbstractVector{<:Real})
    n = length(d)
    length(x) == n ||
        throw(DimensionMismatch("MvNormal of length $(n) evaluated at a vector of length $(length(x))"))
    C = cholesky(d.Σ)
    # up to 4 dimensions the forward substitution runs in scalars on the stored factor: no
    # heap vectors and no boxed `chol_lower` (its type depends on `C.uplo`) per call, which a
    # GHQ rule pays once per node (#515)
    q = n == 1 ? _mvn_whitened_sq(C, x, d.μ, Val(1)) :
        n == 2 ? _mvn_whitened_sq(C, x, d.μ, Val(2)) :
        n == 3 ? _mvn_whitened_sq(C, x, d.μ, Val(3)) :
        n == 4 ? _mvn_whitened_sq(C, x, d.μ, Val(4)) : _mvn_whitened_sq(C, x, d.μ)
    return Distributions.mvnormal_c0(d) - q / 2
end
function _mvn_whitened_sq(C::Cholesky, x, μ)
    r = x .- μ
    T = promote_type(eltype(C.factors), eltype(r))
    z = similar(r, T)
    T <: LinearAlgebra.BlasFloat && return sum(abs2, ldiv!(z, Distributions.PDMats.chol_lower(C), r))
    # Duals: from 5 dimensions on the generic `ldiv!` took minutes to compile for nested Duals. The partial
    # sum stays in `z`: as a local variable it still took over a minute.
    F, up = C.factors, C.uplo === 'U'
    copyto!(z, r)
    @inbounds for i in eachindex(z)
        for j in 1:(i - 1)
            z[i] -= (up ? F[j, i] : F[i, j]) * z[j]
        end
        z[i] /= F[i, i]
    end
    return sum(abs2, z)
end
# ‖L \ (x - μ)‖² with L the lower Cholesky factor, unrolled in the order of the triangular
# solve; L[i, j] is read from the stored triangle
@generated function _mvn_whitened_sq(C::Cholesky, x, μ, ::Val{N}) where {N}
    zs = [Symbol(:z, i) for i in 1:N]
    ex = Expr(:block, :(F = C.factors), :(up = C.uplo === 'U'))
    for i in 1:N
        s = :(x[$i] - μ[$i])
        for j in 1:(i - 1)
            s = :($s - (up ? F[$j, $i] : F[$i, $j]) * $(zs[j]))
        end
        push!(ex.args, :($(zs[i]) = ($s) / F[$i, $i]))
    end
    push!(ex.args, N == 1 ? :(abs2($(zs[1]))) : :(+($((:(abs2($z)) for z in zs)...))))
    return ex
end

# Function barrier: `dm.individuals` has abstract eltype, so `vary`/`dyn` are only
# concretely typed once they cross this call. Inside, the comprehension infers a
# concrete row type, giving each individual a `Vector{<concrete NamedTuple>}`.
function _build_vary_cache_individual(
        vary::NamedTuple, dyn::NamedTuple, t_obs,
        n_rows::Int
    )
    # Each thread cache must own its dynamic-covariate interpolants. A DataInterpolations
    # interpolant mutates an internal search guesser (`idx_prev`) on every evaluation, so
    # sharing one interpolant across threads (they all reference the single DataModel's
    # `series.dyn`) is a data race that makes threaded results nondeterministic. deepcopy
    # gives this cache its own interpolants; skipped when there are no dynamic covariates
    # (the common case), so non-dynamic models pay nothing.
    dyn_local = isempty(dyn) ? dyn : map(deepcopy, dyn)
    return [_vary_row(vary, dyn_local, t_obs, j) for j in 1:n_rows]
end

# Each cache owns its event callbacks for the same reason it owns its interpolants:
# `infusion_rates` is mutated in place during integration (#308). `nothing` when no
# individual has events, so event-free models pay nothing.
function _build_event_cache(dm::DataModel)
    inds = get_individuals(dm)
    any(ind -> get_callbacks(ind) !== nothing, inds) || return nothing
    return [_private_event_callbacks(get_callbacks(ind)) for ind in inds]
end

function _build_vary_cache(dm::DataModel)
    return map(eachindex(get_individuals(dm))) do i
        ind = get_individuals(dm)[i]
        obs_rows = get_obs_rows(get_row_groups(dm))[i]
        t_obs = _get_col(get_df(dm), get_time_col(dm))[obs_rows]
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)), t_obs,
            length(obs_rows)
        )
    end
end

# Cache copies an ensemble algorithm needs. Dispatch rather than `isa` so a custom
# `SciMLBase.EnsembleAlgorithm` can opt into chunked caches (and observe the call).
_ensemble_nthreads(::SciMLBase.EnsembleAlgorithm) = 1
_ensemble_nthreads(::SciMLBase.EnsembleThreads) = Threads.maxthreadid()

"""
    build_likelihood_cache(dm; ode_args=(), ode_kwargs=NamedTuple(),
                           serialization=EnsembleSerial(), force_saveat=false, nthreads=1)

Build the reusable evaluation cache (solver config, templates, buffers) shared by the density
primitives. Pass it as the `cache` keyword to `solve_individual`, `conditional_loglikelihood`,
`complete_data_loglikelihood` and the other batch primitives to avoid rebuilding it on every call; use
`force_saveat=true` when fitting iteratively.
"""
function build_likelihood_cache(
        dm::DataModel;
        ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        force_saveat::Bool = false,
        nthreads::Int = 1,
        _twin = nothing
    )
    ode_kwargs = _as_namedtuple(ode_kwargs)
    if nthreads == 1
        nthreads = _ensemble_nthreads(serialization)
    end
    nthreads <= 1 && return _build_ll_cache_single(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs, force_saveat = force_saveat, twin = _twin
    )
    c1 = _build_ll_cache_single(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs, force_saveat = force_saveat, twin = _twin
    )
    # Covariate rows are read-only; only dynamic-covariate interpolants need a copy per thread (#712).
    no_dyn = all(ind -> isempty(get_dyn(get_series(ind))), get_individuals(dm))
    shared = no_dyn ? c1.vary_cache : nothing
    return [
        k == 1 ? c1 : _build_ll_cache_single(
                dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
                force_saveat = force_saveat, vary_cache = shared, rowbatch_ok = c1.rowbatch_ok,
                xstack_ok = c1.xstack_ok, twin = _twin
            ) for k in 1:nthreads
    ]
end
const build_ll_cache = build_likelihood_cache

function _build_ll_cache_single(
        dm::DataModel;
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        force_saveat::Bool = false,
        vary_cache = nothing,
        rowbatch_ok = nothing,
        xstack_ok = false,
        twin = nothing,
        alg = _resolve_ode_alg(get_solver_config(get_model(dm)).alg, dm)
    )
    solver_cfg = get_solver_config(get_model(dm))
    prob_templates = get_de(get_model(dm)) === nothing ? nothing :
        Vector{Any}(undef, length(get_individuals(dm)))
    if prob_templates !== nothing
        fill!(prob_templates, nothing)
    end
    vary_cache = vary_cache === nothing ? _build_vary_cache(dm) : vary_cache
    rowbatch_ok === nothing && (rowbatch_ok = _rowbatch_verify(dm, vary_cache))
    xstack_ok === false && (xstack_ok = _xstack_verify(dm, vary_cache, rowbatch_ok))
    saveat_cache = _build_fit_saveat_cache(dm, force_saveat)
    dense_tstops = nothing
    if prob_templates !== nothing && saveat_cache === nothing
        known = _ll_known_time_args(dm)
        dense_tstops = [_ll_dense_tstops(dm, i, ind, known) for (i, ind) in enumerate(get_individuals(dm))]
    end
    event_cbs = _build_event_cache(dm)
    return _LLCache(
        get_helper_funs(get_model(dm)),
        get_model_funs(get_model(dm)),
        solver_cfg,
        alg,
        ode_args,
        ode_kwargs,
        prob_templates,
        vary_cache,
        saveat_cache,
        dense_tstops,
        event_cbs,
        Any[nothing for _ in get_individuals(dm)],
        is_cf_eligible(get_closed_form_plan(dm)) ? get_closed_form_plan(dm) : nothing,
        _de_static_layout(_dm_state_layout_vec(dm)),
        !_dm_time_offsets_dynamic(dm),
        _has_param_time_queries(get_model(dm)),
        _re_kink_possible(dm),
        _edge_possible(dm),
        _edge_possible(dm) || :LogNormal in values(get_re_types(get_random(get_model(dm)))),
        Dict{Any, Any}(),
        rowbatch_ok,
        xstack_ok,
        twin === nothing ? nothing : (
                twin, _build_ll_cache_single(
                    twin; ode_args = ode_args, ode_kwargs = ode_kwargs, force_saveat = force_saveat
                ),
            ),
        false
    )
end

# Whether the solves at the start values and the prior means of the random effects are so stiff
# that the solver pair is faster than `Tsit5`: more than 70 % of all steps are limited by
# stability (break-even in the benchmarks: 60 to 80 %).
function _ode_stiff_at_start(dm::DataModel)
    known = dm.ode_stiff[]
    known === missing || return known::Bool
    de = get_de(get_model(dm))
    (de === nothing || _cf_is_whole(get_closed_form_plan(dm))) && return dm.ode_stiff[] = false
    # one probe at a time: it swaps global flags, and parallel starts can use the first result
    return lock(() -> _probe_ode_stiffness!(dm), _ODE_PROBE_LOCK)
end

const _ODE_PROBE_LOCK = ReentrantLock()

function _probe_ode_stiffness!(dm::DataModel)
    known = dm.ode_stiff[]
    known === missing || return known::Bool
    steps = [0, 0]
    # The probe may run out of steps; the real solves then use the stiff pair and must still warn.
    # No log output either, because a fit that starts meanwhile sets the flags back.
    warned = map(w -> Threads.atomic_xchg!(w, true), (_WARNED_SOLVE_DROP, _WARNED_NUMERIC_ERROR))
    try
        with_logger(NullLogger()) do
            cache = _build_ll_cache_single(dm; alg = _DefaultODEAlg(false, steps), force_saveat = true)
            θ = get_θ0_untransformed(get_fixed(get_model(dm)))
            η = _build_mean_eta(dm, θ)
            for i in eachindex(get_individuals(dm))
                _loglikelihood_individual(dm, i, θ, isempty(η) ? ComponentArray() : η[i], cache)
            end
        end
    catch err    # the fit itself reports a model that cannot be evaluated at the start values
        err isa InterruptException && rethrow()
    finally
        _WARNED_SOLVE_DROP[], _WARNED_NUMERIC_ERROR[] = warned
    end
    return dm.ode_stiff[] = steps[2] > 0.7 * steps[1]
end

function _dm_time_offsets_dynamic(dm::DataModel)
    de = get_de(get_model(dm))
    de === nothing && return false
    return get_formulas_time_offsets(
        get_formulas(get_model(dm)), get_de_states(de), get_de_signals(de)
    )[2]
end

function _build_fit_saveat_cache(dm::DataModel, force_saveat::Bool)
    (!force_saveat || get_de(get_model(dm)) === nothing) && return nothing
    state_names = get_de_states(get_de(get_model(dm)))
    signal_names = get_de_signals(get_de(get_model(dm)))
    time_offsets, requires_dense = get_formulas_time_offsets(
        get_formulas(get_model(dm)), state_names, signal_names
    )
    requires_dense && _has_param_time_queries(get_model(dm)) && return nothing
    known = requires_dense ? _ll_known_time_args(dm) : Any[]
    out = Vector{Any}(undef, length(get_individuals(dm)))
    for i in eachindex(get_individuals(dm))
        ind = get_individuals(dm)[i]
        if get_saveat(ind) === nothing
            rows = get_rows(get_row_groups(dm))[i]
            obs_rows = get_obs_rows(get_row_groups(dm))[i]
            tvals = _get_col(get_df(dm), get_time_col(dm))[obs_rows]
            if !isempty(time_offsets)
                expanded = Float64[]
                for t in tvals
                    for off in time_offsets
                        push!(expanded, t + off)
                    end
                end
                tvals = expanded
            end
            if !isempty(known)
                tobs = _get_col(get_df(dm), get_time_col(dm))[obs_rows]
                vary, dyn = get_vary(get_series(ind)), get_dyn(get_series(ind))
                for k in eachindex(tobs), a in known
                    τ = _formula_time_value(a, _vary_row(vary, dyn, tobs, k), get_const_cov(ind))
                    tvals = vcat(tvals, clamp.(Float64.(τ), get_tspan(ind)...))
                end
            end
            if get_evid_col(dm) !== nothing
                evid = _get_col(get_df(dm), get_evid_col(dm))[rows]
                evt_idx = findall(!=(0), evid)
                if !isempty(evt_idx)
                    tvals = vcat(
                        tvals, _get_col(get_df(dm), get_time_col(dm))[rows][evt_idx]
                    )
                end
            end
            out[i] = sort(unique(tvals))
        else
            out[i] = get_saveat(ind)
        end
    end
    # narrow to the common grid type so `_ll_saveat` infers concretely
    return map(identity, out)
end

"""
    loglikelihood(dm::DataModel, θ::ComponentArray, η; ode_args=(), ode_kwargs=NamedTuple(),
                  serialization=EnsembleThreads(), cache=nothing) -> Real

Conditional log-likelihood `Σ_i w_i v_i log p(y_i | θ, η_i)` of all individuals of `dm` at
natural-scale fixed effects `θ` and given random effects. No random-effect prior and no
integration over the random effects are included.

`η` holds natural-scale random-effect values keyed by random-effect name: either one
`ComponentArray` (or `NamedTuple`) per individual in a `Vector` ordered as the individuals
of `dm` (see [`eta_from_modes`](@ref)), or a single one used for every individual. `w_i` are
the batch weights of `dm` (1 without weights); individuals with weight 0 are skipped. `v_i`
are the likelihood weights (`DataModel(...; likelihood_weights)`, 1 without them).
Returns `-Inf` if any individual's log-likelihood is not finite.

# Keyword Arguments
- `ode_args::Tuple = ()`, `ode_kwargs = NamedTuple()`: forwarded to the ODE solver.
- `serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads()`: evaluate the individuals
  serially or threaded. The `serialization` stored in `dm` is not used.
- `cache = nothing`: a cache from [`build_likelihood_cache`](@ref) to reuse buffers across calls.

This function is distinct from `Distributions.loglikelihood`; qualify it as
`NoLimits.loglikelihood` when both packages are loaded.
"""
function loglikelihood(
        dm::DataModel, θ::ComponentArray, η;
        ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        cache = nothing
    )
    return _loglikelihood_indices(
        dm, θ, η, Base.OneTo(length(get_individuals(dm)));
        ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, cache = cache
    )
end

# `_ind_weight(dm, i) * lli` in the type of `lli`: unweighted it is `lli` itself (equal to
# `1.0 * lli`), so a Float32 likelihood is not promoted (#412).
@inline _ind_weighted(dm::DataModel, i::Integer, lli) =
    dm.weights === nothing ? lli : convert(typeof(lli), dm.weights[i] * lli)

# Sum of the individual log-likelihoods over the GLOBAL individual indices in `sel`
# (no scaling). `sel = 1:n` reproduces the full likelihood bit-for-bit.
function _loglikelihood_indices(
        dm::DataModel, θ::ComponentArray, η, sel::AbstractVector{<:Integer};
        ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        cache = nothing, xtab::Bool = true, stab = nothing
    )
    ode_kwargs = _as_namedtuple(ode_kwargs)
    # Fresh bindings throughout: `θ` and `η` are captured by the threaded closure
    # below, and reassigning a captured variable boxes it (`Core.Box`) — which made
    # every `η[i]` lookup and the whole serial loop dynamically typed (measured
    # ~1 KB/individual of boxing overhead on a 16 B/individual evaluation).
    # Float32 twin (#412): θ and η cast once here; the sum runs in the Float64 type.
    θs = _twin_cast(cache, _symmetrize_psd_params(θ, get_fixed(get_model(dm))))
    # A shared NamedTuple η would otherwise be converted to a ComponentArray inside
    # EVERY `_loglikelihood_individual` call (measured 15× on simple models) —
    # convert once up front. So are the elements of a Vector of NamedTuples: `eltype` below
    # needs their number type, which a NamedTuple with a vector entry does not give.
    ηs = _twin_cast(cache, η isa NamedTuple ? ComponentArray(η) : eltype(η) <: NamedTuple ? map(ComponentArray, η) : η)
    cache_use = cache === nothing ?
        build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization
        ) : cache
    # All entries: pinned levels (constants_re) can be Float64 next to Dual free levels.
    η_eltype = ηs isa Vector ? (isempty(ηs) ? Float64 : mapreduce(eltype, promote_type, ηs)) : eltype(ηs)
    T = _twin_widen(cache, promote_type(eltype(θs), η_eltype))
    # RE-free model-function values of all selected individuals, stacked (#406); the Float32
    # twin (#412) recomputes them itself, so no table there
    c1 = cache_use isa Vector ? cache_use[1] : cache_use
    # (`stab`: the table of a split pass)
    tab = stab !== nothing ? stab : (xtab && !_twin_on(c1)) ? _refree_table(dm, θs, sel, c1) : nothing
    if serialization isa SciMLBase.EnsembleThreads
        nthreads = Threads.maxthreadid()
        caches = if cache_use isa Vector
            length(cache_use) < nthreads &&
                throw(ArgumentError("Threaded loglikelihood requires at least $(nthreads) cache entries, got $(length(cache_use))."))
            cache_use
        elseif cache_use isa _LLCache
            # Replicate the given cache with its own solver settings, not the call's.
            if nthreads == 1
                [cache_use]
            else
                built = build_ll_cache(
                    dm; ode_args = get_ode_args(cache_use),
                    ode_kwargs = get_ode_kwargs(cache_use), nthreads = nthreads,
                    force_saveat = cache_use.saveat_cache !== nothing, _twin = _twin_dm(cache_use)
                )
                _with_foce(built, _is_foce(cache_use))
            end
        else
            built = build_ll_cache(
                dm; ode_args = ode_args, ode_kwargs = ode_kwargs, nthreads = nthreads
            )
            built isa Vector ? built : [built]
        end
        m = length(sel)
        by_individual = Vector{T}(undef, m)
        bad = Threads.Atomic{Bool}(false)
        # Each task owns cache slot `c` for its whole life; `Threads.threadid()` indexing
        # is unsafe under task migration (two tasks could share one slot).
        _greedy_foreach(m, length(caches)) do k, c
            bad[] && return
            i = sel[k]
            # Weight 0 is removal: never evaluated, so invalid data there cannot poison the sum.
            if iszero(_ind_weight(dm, i))
                by_individual[k] = zero(T)
                return
            end
            η_ind = ηs isa Vector ? ηs[i] : ηs
            lli = _loglikelihood_individual(dm, i, θs, η_ind, caches[c], _tab_rf(tab, i))
            if !isfinite(lli)
                bad[] = true
            else
                by_individual[k] = _ind_weighted(dm, i, lli)
            end
        end
        bad[] && return _neg_inf_of(T)
        ll = zero(T)
        @inbounds for k in 1:m
            ll += by_individual[k]
        end
        return ll
    else
        # zero(T), not zero(eltype(θs)): a Dual-η/Float64-θ evaluation would
        # otherwise carry a loop-wide Union accumulator (the threaded branch
        # promotes the same way).
        ll = zero(T)
        for i in sel
            iszero(_ind_weight(dm, i)) && continue
            η_ind = ηs isa Vector ? ηs[i] : ηs
            lli = _loglikelihood_individual(dm, i, θs, η_ind, cache_use, _tab_rf(tab, i))
            !isfinite(lli) && return _neg_inf_of(T)
            ll += _ind_weighted(dm, i, lli)
        end
        return ll
    end
end

# Compile-time check whether any fixed effect is a RealPSDMatrix: lets
# `symmetrize_psd_parameters` return immediately for the (common) no-PSD case
# instead of running a boxing `getfield(params, name)` loop on every call.
@generated function _has_psd_params(::NamedTuple{names, T}) where {names, T}
    return any(p -> p <: _PSDBlock, T.parameters) ?
        :(true) : :(false)
end

"""
    symmetrize_psd_parameters(θ, fe::FixedEffects) -> ComponentArray
    symmetrize_psd_parameters(dm::DataModel, θ) -> ComponentArray

Symmetrize each PSD-matrix fixed-effect block of natural-scale `θ` to `0.5(A + Aᵀ)`.
Idempotent, and a zero-alloc no-op when the model has no PSD parameters. Public
primitives apply it once at their outer boundary so the natural-scale-θ contract
holds; private per-batch/per-individual kernels assume a pre-symmetrized `θ_re`.
"""
function symmetrize_psd_parameters(θ::ComponentArray, fe::FixedEffects)
    params = get_params(fe)
    _has_psd_params(params) || return θ
    # Flat data copy + axes rewrap instead of deepcopy: `setproperty!` writes values, not
    # containers, so copying the underlying vector is sufficient (and much cheaper).
    θsym = ComponentArray(copy(ComponentArrays.getdata(θ)), getaxes(θ))
    return _symmetrize_psd_blocks!(θsym, θ, params)
end

# Unrolled over the PSD blocks with literal property names: type-stable (a runtime-Symbol
# loop with a conditionally rebound result made Enzyme reverse mode fail with an
# UndefRefError in VEM on an MvNormal-RE model).
@generated function _symmetrize_psd_blocks!(
        θsym, θ, ::NamedTuple{names, T}
    ) where {names, T}
    ex = Expr(:block)
    for (i, n) in enumerate(names)
        P = T.parameters[i]
        P <: _PSDBlock || continue
        push!(
            ex.args, quote
                A = getproperty(θ, $(QuoteNode(n)))
                if A isa AbstractMatrix
                    setproperty!(θsym, $(QuoteNode(n)), 0.5 .* (A .+ A'))
                end
            end
        )
    end
    push!(ex.args, :(return θsym))
    return ex
end
function symmetrize_psd_parameters(dm::DataModel, θ::ComponentArray)
    return symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
end
const _symmetrize_psd_params = symmetrize_psd_parameters

"""
    _re_marginals(dist) -> Union{Nothing, Tuple/Vector of univariate distributions}

Extension hook: the univariate marginals of a multivariate RE distribution, or
`nothing` when unknown. Package extensions (e.g. NoLimitsCopulasExt for
`Copulas.SklarDist`) add methods; enables generic marginal-quantile transports
(GHQuadrature), linked sampling (MCMC), and plug-in means without a hard dependency.
"""
_re_marginals(::Any) = nothing

"""
    _re_mean(dist)

`mean(dist)`, falling back to the vector of marginal means when `mean` is not
defined but `_re_marginals` knows the marginals (exact: a copula never shifts
its marginals).
"""
function _re_mean(dist)
    m = _re_marginals(dist)
    m === nothing && return mean(dist)
    return [mean(mi) for mi in m]
end

# One-sided truncated Normal: closed form μ ± σ φ(α) / Φ(∓α) in logs; Distributions' mean is
# NaN under ForwardDiff there, also for the keyword form (#566).
function _re_mean(d::Truncated{<:Normal})
    d1 = _trunc_finite(d)
    d1 isa Truncated || return mean(d1)
    lo, hi = d1.lower, d1.upper
    (lo === nothing || hi === nothing) || return mean(d1)
    μ, σ = params(d1.untruncated)
    α = ((lo === nothing ? hi : lo) - μ) / σ
    lo === nothing && return μ - σ * exp(logpdf(Normal(), α) - logcdf(Normal(), α))
    return μ + σ * exp(logpdf(Normal(), α) - logccdf(Normal(), α))
end
_re_mean(d::Truncated) = mean(_trunc_finite(d))

_re_median(d) = median(d)
_re_median(d::Truncated) = median(_trunc_finite(d))

# Plug-in `v` (prior mean, or the zero fallback when `mean` is undefined) replaced by the
# population mean of `predict(re_mode = :population)` where the prior has no density at
# `v` (LogitNormal, MvLogitNormal); other priors keep `v`.
function _re_value_in_support(re::Symbol, dist, v)
    lp = try
        logpdf(dist, v)
    catch
        return v
    end
    isfinite(_primal(lp)) && return v
    m = _re_population_mean(re, dist, length(v))
    return v isa AbstractVector ? collect(float.(m)) : float(first(m))
end

# `_re_value_in_support` applied to every level of the natural-layout batch modes `b`.
function _re_b_in_support!(b, dm::DataModel, info, θ::ComponentArray, cache)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    for (ri, re) in enumerate(get_re_names(get_laplace_cache(get_re_group_info(dm))))
        rinfo = get_re_info(info)[ri]
        for (li, _) in enumerate(get_levels(get_re_map(rinfo)))
            const_cov = get_const_cov(get_individuals(dm)[get_reps(rinfo)[li]])
            dist = getproperty(dists_builder(θ_re, const_cov, cache.model_funs, cache.helpers), re)
            r = get_ranges(rinfo)[li]
            b[r] .= _re_value_in_support(re, dist, length(r) == 1 ? b[first(r)] : b[r])
        end
    end
    return b
end

"""
    _compute_obs_fe_syms(model) -> Set{Symbol}

Return the set of fixed-effect names that appear in any observation-side block:
`@formulas`, `@preDifferentialEquation`, `@DifferentialEquation`, or `@initialDE`.

A fixed-effect name NOT in this set appears only in `@randomEffects` distribution
expressions and therefore belongs entirely to Q2 (the RE-distribution term of the
complete-data log-likelihood), enabling a cheaper M-step that skips ODE evaluation.
"""
function _compute_obs_fe_syms(model)
    fe_names = Set(get_names(get_fixed(model)))
    # @formulas — FormulasIR.var_syms contains all variable symbols
    return union!(_compute_de_fe_syms(model), filter(∈(fe_names), get_formulas(model).ir.var_syms))
end

# The part of `_compute_obs_fe_syms` outside `@formulas`.
function _compute_de_fe_syms(model)
    fe_names = Set(get_names(get_fixed(model)))
    syms = Set{Symbol}()
    # crossing levels are quoted symbols (`crossing_time(:x, :level)`), not variable references
    for c in get_formulas_crossings(get_formulas(model))
        c.threshold in fe_names && push!(syms, c.threshold)
    end
    de = model.de
    if de !== nothing
        # @preDifferentialEquation
        if de.prede !== nothing
            union!(syms, filter(∈(fe_names), de.prede.meta.syms))
        end
        # @DifferentialEquation — var_syms are non-state/signal variable references,
        # fun_syms are function-call heads (e.g. model functions used in RHS)
        if de.de !== nothing
            union!(syms, filter(∈(fe_names), de.de.meta.var_syms))
            union!(syms, filter(∈(fe_names), de.de.meta.fun_syms))
        end
        # @initialDE
        if de.initial !== nothing
            union!(syms, filter(∈(fe_names), de.initial.ir.var_syms))
            union!(syms, filter(∈(fe_names), de.initial.ir.prop_syms))
        end
    end
    return syms
end

"""
    _partition_q1_q2_names(model, free_names) -> (q1=Vector{Symbol}, q2=Vector{Symbol})

Partition `free_names` into Q1 parameters (appear in obs-side blocks, require ODE
evaluation) and Q2 parameters (appear only in `@randomEffects` distribution expressions,
no ODE required).

Returns a NamedTuple `(q1=..., q2=...)` preserving the original order of `free_names`.
"""
function _partition_q1_q2_names(model, free_names::Vector{Symbol})
    obs_fe = _compute_obs_fe_syms(model)
    re_syms_map = get_re_syms(get_random(model))
    re_fe_syms = Set{Symbol}()
    for (_, syms) in Base.pairs(re_syms_map)
        union!(re_fe_syms, syms)
    end
    # Q2 candidates: in RE distribution expressions but not in any obs-side block
    q2_candidates = setdiff(re_fe_syms, obs_fe)
    q2_free = [n for n in free_names if n ∈ q2_candidates]
    q1_free = [n for n in free_names if n ∉ q2_candidates]
    return (q1 = q1_free, q2 = q2_free)
end

# (mean, std) of a univariate RE distribution, or `nothing` when Distributions has no
# method for them (the generic `mean` fallback throws a MethodError).
function _shrinkage_moments(dist::UnivariateDistribution)
    return try
        (Float64(mean(dist)), Float64(std(dist)))
    catch e
        e isa MethodError || rethrow()
        nothing
    end
end

# Summed weight w·v of the individuals carrying each level of `re`.
function _re_level_weight_sums(dm::DataModel, re::Symbol)
    w = Dict{Any, Float64}()
    for (i, ind) in enumerate(get_individuals(dm)), lvl in getfield(get_re_groups(ind), re)
        w[lvl] = get(w, lvl, 0.0) + _ind_wv(dm, i)
    end
    return w
end

"""
    compute_shrinkage(res::FitResult; dm, constants_re) -> NamedTuple

Compute eta shrinkage for every scalar random effect in the fitted model.

Shrinkage is defined as `1 - SD(eta_i / omega_i)`, where `eta_i = f(EBE_i) - mu_i` is the
level-wise random-effect residual, `mu_i` is the covariate-adjusted population mean of
level `i`, and `omega_i` is the standard deviation of the RE distribution of that level.
When `omega_i = omega` is common to all levels this is the usual `1 - SD(eta) / omega`.
When the standard deviation differs between levels (a covariate in the scale, or a
covariate in the mean of a non location-scale family such as `Gamma`), the residuals are
standardised per level, so the value does not depend on the order of the individuals.
For `LogNormal` random effects the transformation is `f(x) = log(x)`; for `LogitNormal`
it is `f(x) = logit(x)` (with `mu_i` and `omega_i` the parameters of the underlying
normal); for `Normal` it is the identity; for all other univariate distributions the
linear deviation from the population mean is used. Random effects whose distribution has
no analytic mean/standard deviation (e.g. `NormalizingPlanarFlow`) are omitted from the
result with a warning.

Levels whose individuals all have weight `0` (batch or likelihood weights) are left out:
they do not enter the objective, so their EBEs carry no information. Levels fixed through
`constants_re` are left out as well: they are inputs, not EBEs.

A value near 0 indicates that EBEs carry individual information. Values above 0.3–0.4
signal that EBEs are pulled toward the population mean and should not be interpreted as
individual estimates.

# Keyword Arguments
- `dm::Union{Nothing, DataModel} = nothing`: data model (inferred from `res` by default).
- `constants_re::NamedTuple = NamedTuple()`: random effects fixed at given values.

# Returns
A `NamedTuple` mapping each RE name to a `NamedTuple` with fields `shrinkage`,
`eta_std`, and `sigma`. For a common standard deviation, `sigma = omega`,
`eta_std = SD(eta)` and `shrinkage = 1 - eta_std / sigma`. When the standard deviation
differs between levels there is no single `omega`: then `sigma = NaN`,
`eta_std = SD(eta_i / omega_i)` and `shrinkage = 1 - eta_std`, so the identity
`shrinkage = 1 - eta_std / sigma` does not hold in that case.
"""
@once function compute_shrinkage(
        res::FitResult;
        dm::Union{Nothing, DataModel} = nothing,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    pairs = map(_shrinkage_residuals(res, dm, constants_re)) do (re, (etas, sigmas))
        sigma1 = sigmas[1]
        if all(s -> isapprox(s, sigma1; rtol = 1.0e-10), sigmas)
            eta_s = std(etas)
            return re => (; shrinkage = 1.0 - eta_s / sigma1, eta_std = eta_s, sigma = sigma1)
        end
        # No single omega: standardise per level (#528).
        eta_s = std(etas ./ sigmas)
        return re => (; shrinkage = 1.0 - eta_s, eta_std = eta_s, sigma = NaN)
    end
    return NamedTuple(pairs)
end

# `re => (eta_i, omega_i)` of the levels of every random effect in `compute_shrinkage`.
@light function _shrinkage_residuals(res::FitResult, dm, constants_re)
    constants_re = _as_namedtuple(constants_re)
    dm_use = dm !== nothing ? dm : get_data_model(res)
    dm_use === nothing &&
        error("This fit result does not store a DataModel; pass dm=... explicitly.")
    _check_re_correlation(dm_use, "compute_shrinkage")

    θ = get_params(res; scale = :untransformed)
    constants_re = _res_constants_re(res, constants_re, dm_use)
    re_names = get_re_names(get_random(get_model(dm_use)))
    dists_builder = create_random_effect_distribution(get_random(get_model(dm_use)))
    model_funs = get_model_funs(get_model(dm_use))
    helpers = get_helper_funs(get_model(dm_use))
    weighted = get_weights(dm_use) !== nothing || get_likelihood_weights(dm_use) !== nothing

    out = Pair{Symbol, NTuple{2, Vector{Float64}}}[]
    for re in re_names
        # EBEs at the random effect's own grouping level (one value per level).
        levels, ebes = try
            _, lv, vals = _re_level_values(
                dm_use, res, re; constants_re = constants_re, include_constants = false
            )
            (lv, vals)
        catch e
            @warn "compute_shrinkage: skipping random effect $re; $(sprint(showerror, e))"
            continue
        end
        isempty(levels) && continue
        reps = _re_level_representatives(dm_use, re, levels)
        wsum = weighted ? _re_level_weight_sums(dm_use, re) : nothing

        etas = Float64[]
        sigmas = Float64[]
        valid = true

        for i in eachindex(levels)
            wsum === nothing || get(wsum, levels[i], 1.0) > 0 || continue
            ind = get_individuals(dm_use)[reps[i]]
            ebe = Float64(ebes[i])
            isfinite(ebe) || continue

            dists = dists_builder(θ, get_const_cov(ind), model_funs, helpers)
            hasfield(typeof(dists), re) || (valid = false; break)
            dist_i = getfield(dists, re)

            local eta_i::Float64
            local sigma_i::Float64
            if dist_i isa LogNormal
                eta_i = log(ebe) - dist_i.μ
                sigma_i = dist_i.σ
            elseif dist_i isa Normal
                eta_i = ebe - dist_i.μ
                sigma_i = dist_i.σ
            elseif dist_i isa LogitNormal
                eta_i = log(ebe / (1 - ebe)) - dist_i.μ
                sigma_i = dist_i.σ
            elseif dist_i isa UnivariateDistribution &&
                    (moments = _shrinkage_moments(dist_i)) !== nothing
                eta_i = ebe - moments[1]
                sigma_i = moments[2]
            else
                # No analytic mean/std (e.g. NormalizingPlanarFlow): shrinkage undefined.
                @warn "compute_shrinkage: skipping random effect $re; " *
                    "$(nameof(typeof(dist_i))) has no analytic mean/standard deviation."
                valid = false
                break
            end
            push!(etas, eta_i)
            push!(sigmas, sigma_i)
        end

        valid && !isempty(etas) && all(s -> isfinite(s) && s > 0, sigmas) || continue
        push!(out, re => (etas, sigmas))
    end
    return out
end
