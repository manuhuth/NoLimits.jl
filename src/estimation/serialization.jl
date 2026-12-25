export save_fit, load_fit

# The stripping/reconstruction machinery below is plain Julia; only the two file
# operations touch JLD2, and those live in NoLimitsJLD2Ext.
function _jld2_save end
function _jld2_load end
using Logging: ConsoleLogger, with_logger, NullLogger
using SciMLBase: EnsembleSerial, EnsembleThreads, EnsembleDistributed
using Random: default_rng

# ─── Format version ──────────────────────────────────────────────────────────

const _SERIALIZATION_FORMAT_VERSION = 1

# ─── Sampler stub ────────────────────────────────────────────────────────────

"""
Placeholder for an MCMC sampler in a loaded `FitResult`. Records the original
sampler kind (`:nuts`, `:hmc`, `:mh`, etc.) but cannot be used to run sampling.
"""
struct _SavedSamplerStub
    kind::Symbol
end
function Base.show(io::IO, s::_SavedSamplerStub)
    return print(io, "_SavedSamplerStub(:$(s.kind)) [not a live sampler; reconstructed from disk]")
end

# ─── Saved DataModel config ──────────────────────────────────────────────────

struct _SavedDataModelConfig
    primary_id::Symbol
    time_col::Symbol
    evid_col::Union{Nothing, Symbol}
    amt_col::Symbol
    rate_col::Symbol
    cmt_col::Symbol
    serialization_kind::Symbol   # :serial / :threads / :distributed
    t0::Union{Nothing, Float64}
    weights_col::Union{Nothing, Symbol}
    likelihood_weights_col::Union{Nothing, Symbol}
    ss_col::Union{Nothing, Symbol}
    ii_col::Union{Nothing, Symbol}
    addl_col::Union{Nothing, Symbol}
    re_correlation::Any          # the keyword of the DataModel, or nothing
end

# JLD2 reads every saved config through this (`JLD2.Upgrade` typemap in NoLimitsJLD2Ext), so
# files written before a field existed load with its default.
function Base.convert(::Type{_SavedDataModelConfig}, nt::NamedTuple)
    return _SavedDataModelConfig(
        nt.primary_id, nt.time_col, nt.evid_col, nt.amt_col, nt.rate_col, nt.cmt_col,
        nt.serialization_kind, nt.t0, get(nt, :weights_col, nothing),
        get(nt, :likelihood_weights_col, nothing), get(nt, :ss_col, nothing),
        get(nt, :ii_col, nothing), get(nt, :addl_col, nothing), get(nt, :re_correlation, nothing)
    )
end

# ─── Per-method saved result structs ─────────────────────────────────────────
# The `raw` field (SciMLBase.OptimizationSolution) is always dropped because its
# `cache` field contains closures.  After loading, `get_raw(res)` returns `nothing`.

struct SavedFrequentistResult{S, O, I, N}
    solution::S
    objective::O
    iterations::I
    notes::N
end

struct SavedMAPResult{S, O, I, N}
    solution::S
    objective::O
    iterations::I
    notes::N
end

struct SavedFrequentistREResult{S, O, I, N, B}
    solution::S
    objective::O
    iterations::I
    notes::N
    eb_modes::B
end

struct SavedMCEMResult{S, O, I, N, B}
    solution::S
    objective::O
    iterations::I
    notes::N
    eb_modes::B
end

struct SavedSAEMResult{S, O, I, N, B}
    solution::S
    objective::O
    iterations::I
    notes::N
    eb_modes::B
end

struct SavedGHQuadratureResult{S, O, I, N, B}
    solution::S
    objective::O
    iterations::I
    notes::N
    eb_modes::B
end

# Fallback for every other StandardOptimizationResult kind (:pooled and custom
# kinds registered through build_fit_result); keeps all three optional payloads.
struct SavedStandardResult{Kind, S, O, I, N, B, E, St}
    solution::S
    objective::O
    iterations::I
    notes::N
    eb_modes::B
    eta_vec::E
    strategies::St
end

function SavedStandardResult{Kind}(
        solution::S, objective::O, iterations::I, notes::N,
        eb_modes::B, eta_vec::E, strategies::St
    ) where {Kind, S, O, I, N, B, E, St}
    return SavedStandardResult{Kind, S, O, I, N, B, E, St}(
        solution, objective, iterations, notes, eb_modes, eta_vec, strategies
    )
end

# MCMCChains.Chains is plain array data and serializes directly with JLD2.
# The sampler is replaced with a _SavedSamplerStub.
struct SavedMCMCResult{C, N, O}
    chain::C
    sampler_kind::Symbol
    n_samples::Int
    notes::N
    observed::O
end

# The VI posterior (AdvancedVI distribution) is plain data and saved directly.
# `state` is dropped; `get_vi_state` returns `nothing` after loading.
struct SavedVIResult{Q, T, N, O, C}
    posterior::Q
    trace::T
    n_iter::Int
    max_iter::Int
    final_elbo::Float64
    converged::Bool
    notes::N
    observed::O
    coord_names::C
end

# ─── Envelope structs ────────────────────────────────────────────────────────

struct SavedFitResult{M, R, S, D, K, DF}
    format_version::Int
    method::M
    result::R
    summary::S
    diagnostics::D
    fit_kwargs_saved::K
    df::DF                           # DataFrame or nothing
    data_model_config::Union{Nothing, _SavedDataModelConfig}
end

struct SavedMultistartFitResult{M, R, RE, SK, EK, B, DF}
    format_version::Int
    method::M                        # inner FittingMethod (MLE, MAP, etc.)
    saved_results_ok::R
    saved_results_err::RE
    starts_ok::SK
    starts_err::EK
    errors_err_strings::Vector{String}
    best_idx::Int
    scores_ok::B
    df::DF
    data_model_config::Union{Nothing, _SavedDataModelConfig}
end

# ─── Method stripping ─────────────────────────────────────────────────────────
# FittingMethod structs contain optimizer/sampler objects with bare Function fields
# that JLD2 cannot serialize cleanly.  Replace them with a lightweight stub.

# Generic: the stub kind is the lowercased type name (:mle, :focei, :closedformem, ...),
# so every FittingMethod - built-in or custom - is saveable.
function _strip_fitting_method(m::FittingMethod)
    return _SavedFittingMethod(Symbol(lowercase(string(nameof(typeof(m))))))
end
_strip_fitting_method(m::_SavedFittingMethod) = m  # idempotent

_method_symbol(m::_SavedFittingMethod) = m.kind

# Only kinds whose Wald path reads no method options give the live fit's result after
# `load_fit`; the Laplace/FOCEI/GHQ Hessians, the MAP prior and SAEM/MCEM Louis
# information dispatch on the original method type.
function uq_family(m::_SavedFittingMethod)
    m.kind === :mle && return :wald_no_re
    m.kind === :vem && return :wald_re
    m.kind in (:mcmc, :vi, :bayesvem) && return :chain
    throw(
        ArgumentError(
            "Wald UQ is not available for a $(uppercase(string(m.kind))) fit restored with load_fit: " *
                "the original method options are not saved. Refit with the same method and call compute_uq on that fit."
        )
    )
end

function _fit_kw(res::FitResult{_SavedFittingMethod}, key::Symbol, default)
    if key === :extra_objective && get(get_fit_kwargs(res), :had_extra_objective, false)
        throw(
            ArgumentError(
                "The extra_objective used during fitting was omitted by save_fit. " *
                    "Refit with the original extra_objective to recompute uncertainty."
            )
        )
    end
    return invoke(_fit_kw, Tuple{FitResult, Symbol, Any}, res, key, default)
end

# ─── Strip helpers ────────────────────────────────────────────────────────────

# OptimizationSolution holds a `cache` field that contains the problem closure
# (which captures the DataModel / model functions).  Extract only the parameter
# vector `sol.u` so nothing session-specific leaks into the saved file.
_strip_solution(sol) = hasproperty(sol, :u) ? sol.u : sol

function _ensemble_to_symbol(s)
    s isa EnsembleSerial && return :serial
    s isa EnsembleThreads && return :threads
    s isa EnsembleDistributed && return :distributed
    return :serial
end

function _build_saved_config(dm::DataModel)
    cfg = dm.config
    return _SavedDataModelConfig(
        cfg.primary_id,
        cfg.time_col,
        cfg.evid_col,
        cfg.amt_col,
        cfg.rate_col,
        cfg.cmt_col,
        _ensemble_to_symbol(cfg.serialization),
        cfg.t0 === nothing ? nothing : float(cfg.t0),
        cfg.weights_col,
        _lik_weights_col(dm),
        cfg.ss_col,
        cfg.ii_col,
        cfg.addl_col,
        _re_corr(dm) === nothing ? nothing :
            NamedTuple(re => (c.levels, c.K) for (re, c) in _re_corr(dm))
    )
end

# JLD2 writes closures (e.g. a callback's condition) but cannot read them back.
function _has_closure(x, depth::Int = 0)
    depth > 8 && return false
    if x isa Function
        f = nameof(x)
        m = parentmodule(x)
        (isdefined(m, f) && getfield(m, f) === x) || return true
    end
    x isa AbstractArray{<:Number} && return false
    (x isa Union{Tuple, NamedTuple, AbstractArray}) &&
        return any(v -> _has_closure(v, depth + 1), x)
    isstructtype(typeof(x)) || return false
    return any(i -> isdefined(x, i) && _has_closure(getfield(x, i), depth + 1), 1:nfields(x))
end

const _SAVED_FIT_KW_KEYS = (
    :constants, :constants_re, :penalty, :ode_args, :ode_kwargs, :theta_0_untransformed,
    :had_extra_objective, :data_fingerprint, :foce, :fit_bounds,
)

function _strip_fit_kwargs(kw::NamedTuple)
    kept = NamedTuple(k => getfield(kw, k) for k in _SAVED_FIT_KW_KEYS if haskey(kw, k))
    if get(kw, :extra_objective, nothing) !== nothing
        @warn "save_fit: extra_objective is omitted. Refit with the original extra_objective to recompute uncertainty."
        kept = merge(kept, (; had_extra_objective = true))
    end
    if haskey(kept, :ode_kwargs)
        bad = [k for k in keys(kept.ode_kwargs) if _has_closure(getfield(kept.ode_kwargs, k))]
        isempty(bad) || @warn "save_fit: ode_kwargs $(join(bad, ", ")) contain closures, which cannot be loaded back; they are not saved."
        okw = kept.ode_kwargs
        kept = merge(kept, (; ode_kwargs = NamedTuple(k => getfield(okw, k) for k in keys(okw) if !(k in bad))))
    end
    if haskey(kept, :ode_args) && _has_closure(kept.ode_args)
        @warn "save_fit: ode_args contain closures, which cannot be loaded back; they are not saved."
        kept = merge(kept, (; ode_args = ()))
    end
    ser_kind = haskey(kw, :serialization) ? _ensemble_to_symbol(kw.serialization) : :serial
    return merge(kept, (; serialization_kind = ser_kind))
end

function _strip_method_result(r::FrequentistResult)
    return SavedFrequentistResult(_strip_solution(r.solution), r.objective, r.iterations, r.notes)
end

function _strip_method_result(r::MAPResult)
    return SavedMAPResult(_strip_solution(r.solution), r.objective, r.iterations, r.notes)
end

function _strip_method_result(r::FrequentistREResult)
    return SavedFrequentistREResult(
        _strip_solution(r.solution), r.objective, r.iterations, r.notes, get_eb_modes(r)
    )
end

# The louis = :deferred state (chains, samplers, closures) is not saved (#642).
_strip_louis_deferred(notes) = notes isa NamedTuple && haskey(notes, :louis_deferred) ?
    merge(notes, (; louis_deferred = nothing)) : notes

function _strip_method_result(r::MCEMResult)
    return SavedMCEMResult(
        _strip_solution(r.solution), r.objective, r.iterations, _strip_louis_deferred(r.notes), get_eb_modes(r)
    )
end

function _strip_method_result(r::SAEMResult)
    return SavedSAEMResult(
        _strip_solution(r.solution), r.objective, r.iterations, _strip_louis_deferred(r.notes), get_eb_modes(r)
    )
end

function _strip_method_result(r::GHQuadratureResult)
    return SavedGHQuadratureResult(
        _strip_solution(r.solution), r.objective, r.iterations, r.notes, get_eb_modes(r)
    )
end

function _strip_method_result(r::StandardOptimizationResult{Kind}) where {Kind}
    return SavedStandardResult{Kind}(
        _strip_solution(r.solution), r.objective, r.iterations,
        r.notes, r.eb_modes, r.eta_vec, r.strategies
    )
end

function _strip_method_result(r::MCMCResult)
    return SavedMCMCResult(
        r.chain, _mcmc_sampler_kind(r.sampler), r.n_samples, r.notes, r.observed
    )
end

function _strip_method_result(r::VIResult)
    return SavedVIResult(
        r.posterior, r.trace, r.n_iter, r.max_iter, r.final_elbo,
        r.converged, r.notes, r.observed, r.coord_names
    )
end

function _strip_fit_result(res::FitResult; include_data::Bool = false)
    # Strip optimizer from diagnostics (it may hold Optim.jl internal state)
    diag = FitDiagnostics(
        get_diagnostics(res).timing, nothing,
        get_diagnostics(res).convergence, _strip_louis_deferred(get_diagnostics(res).notes)
    )
    s = get_summary(res)
    summary = FitSummary(s.objective, s.converged, s.params, _strip_louis_deferred(s.notes))
    fkw = _strip_fit_kwargs(get_fit_kwargs(res))
    dm = get_data_model(res)
    # A file without the data still recognises the fitted data on load (stored EB modes).
    dm === nothing || (fkw = merge(fkw, (; data_fingerprint = _data_fingerprint(dm))))
    _fit_is_foce(res) && (fkw = merge(fkw, (; foce = true)))
    df = (include_data && dm !== nothing) ? get_df(dm) : nothing
    config = (include_data && dm !== nothing) ? _build_saved_config(dm) : nothing
    return SavedFitResult(
        _SERIALIZATION_FORMAT_VERSION,
        _strip_fitting_method(get_method(res)),
        _strip_method_result(get_result(res)),
        summary,
        diag,
        fkw,
        df,
        config
    )
end

_strip_partial_result(r::FitResult) = _strip_fit_result(r; include_data = false)
_strip_partial_result(r) = nothing  # Nothing or unknown type; drop silently

function _strip_fit_result(res::MultistartFitResult; include_data::Bool = false)
    saved_ok = SavedFitResult[
        _strip_fit_result(r; include_data = false)
            for r in res.results_ok
    ]
    saved_err = [_strip_partial_result(r) for r in res.results_err]
    err_strs = String[sprint(showerror, e) for e in res.errors_err]
    # Take df/config from the best result's data_model
    best_dm = isempty(res.results_ok) ? nothing :
        get_data_model(res.results_ok[res.best_idx])
    df = (include_data && best_dm !== nothing) ? get_df(best_dm) : nothing
    config = (include_data && best_dm !== nothing) ? _build_saved_config(best_dm) : nothing
    return SavedMultistartFitResult(
        _SERIALIZATION_FORMAT_VERSION,
        _strip_fitting_method(get_method(res)),   # store stub, not full method
        saved_ok,
        saved_err,
        res.starts_ok,
        res.starts_err,
        err_strs,
        res.best_idx,
        res.scores_ok,
        df,
        config
    )
end

# ─── Reconstruct helpers ──────────────────────────────────────────────────────

function _symbol_to_serialization(sym::Symbol)
    sym === :threads && return EnsembleThreads()
    sym === :distributed && return EnsembleDistributed()
    return EnsembleSerial()
end

function _reconstruct_method_result(s::SavedFrequentistResult)
    return FrequentistResult(s.solution, s.objective, s.iterations, nothing, s.notes)
end

function _reconstruct_method_result(s::SavedMAPResult)
    return MAPResult(s.solution, s.objective, s.iterations, nothing, s.notes)
end

function _reconstruct_method_result(s::SavedFrequentistREResult)
    return FrequentistREResult(s.solution, s.objective, s.iterations, nothing, s.notes, s.eb_modes)
end

function _reconstruct_method_result(s::SavedMCEMResult)
    return MCEMResult(s.solution, s.objective, s.iterations, nothing, s.notes, s.eb_modes)
end

function _reconstruct_method_result(s::SavedSAEMResult)
    return SAEMResult(s.solution, s.objective, s.iterations, nothing, s.notes, s.eb_modes)
end

function _reconstruct_method_result(s::SavedGHQuadratureResult)
    return GHQuadratureResult(s.solution, s.objective, s.iterations, nothing, s.notes, s.eb_modes)
end

function _reconstruct_method_result(s::SavedStandardResult{Kind}) where {Kind}
    return StandardOptimizationResult{Kind}(
        s.solution, s.objective, s.iterations, nothing,
        s.notes, s.eb_modes, s.eta_vec, s.strategies
    )
end

function _reconstruct_method_result(s::SavedMCMCResult)
    return MCMCResult(s.chain, _SavedSamplerStub(s.sampler_kind), s.n_samples, s.notes, s.observed)
end

# VIResult: state=nothing, model=nothing — not stored on disk. `_restore_vi_model`
# rebuilds the model once the DataModel is known (without it, `sample_posterior` cannot
# unlink draws and returns them on the linked scale).
function _reconstruct_method_result(s::SavedVIResult)
    return VIResult(
        s.posterior, s.trace, nothing, s.n_iter, s.max_iter,
        s.final_elbo, s.converged, s.notes, s.observed, s.coord_names, nothing
    )
end

# Filled in by NoLimitsTuringExt: rebuild the DynamicPPL model of a VI fit from its
# DataModel and saved fit keywords.
function _vi_rebuild_model end

_restore_vi_model(r, dm, fkw) = r
function _restore_vi_model(r::VIResult, dm, fkw::NamedTuple)
    r.model === nothing || return r
    if dm === nothing || Base.get_extension(@__MODULE__, :NoLimitsTuringExt) === nothing
        @warn "load_fit: the VI model cannot be rebuilt (it needs the DataModel and the " *
            "Turing extension), so `sample_posterior` returns the reloaded posterior draws " *
            "on the linked (unconstrained) scale. Pass `dm` and load Turing before `load_fit`."
        return r
    end
    model = try
        _vi_rebuild_model(dm, fkw)
    catch err
        @warn "load_fit: rebuilding the VI model failed, so `sample_posterior` returns the " *
            "reloaded posterior draws on the linked (unconstrained) scale." exception = err
        return r
    end
    return VIResult(
        r.posterior, r.trace, r.state, r.n_iter, r.max_iter, r.final_elbo, r.converged,
        r.notes, r.observed, r.coord_names, model
    )
end

function _reconstruct_fit_kwargs(kw::NamedTuple)
    kept = NamedTuple(k => getfield(kw, k) for k in _SAVED_FIT_KW_KEYS if haskey(kw, k))
    ser = _symbol_to_serialization(get(kw, :serialization_kind, :serial))
    return merge(kept, (; serialization = ser))
end

function _reconstruct_fit_kwargs(kw)
    @warn "load_fit: the saved fit keyword arguments could not be read (an older file with closures in ode_kwargs?); using defaults."
    return (; serialization = EnsembleSerial())
end

function _reconstruct_data_model(df, config::_SavedDataModelConfig, model)
    return DataModel(
        model, df;
        primary_id = config.primary_id,
        time_col = config.time_col,
        evid_col = config.evid_col,
        amt_col = config.amt_col,
        rate_col = config.rate_col,
        cmt_col = config.cmt_col,
        ss_col = config.ss_col,
        ii_col = config.ii_col,
        addl_col = config.addl_col,
        t0 = config.t0,
        serialization = _symbol_to_serialization(config.serialization_kind),
        weights = config.weights_col,
        likelihood_weights = config.likelihood_weights_col,
        re_correlation = config.re_correlation
    )
end

function _resolve_dm(saved_df, saved_config, model, dm)
    if dm !== nothing
        if saved_config !== nothing
            for field in (:primary_id, :time_col)
                expected = getfield(saved_config, field)
                actual = getfield(dm.config, field)
                actual == expected || throw(
                    ArgumentError("load_fit: provided DataModel has $(field)=:$(actual), expected :$(expected).")
                )
            end
        end
        if saved_df !== nothing && saved_config !== nothing
            saved_ids, _ = _group_indices(saved_df, saved_config.primary_id)
            dm_ids = [_individual_id(dm, i) for i in eachindex(get_individuals(dm))]
            isequal(dm_ids, saved_ids) ||
                throw(ArgumentError("load_fit: provided DataModel has different individual IDs from the saved data."))
        end
        saved_df !== nothing &&
            @warn "load_fit: both `dm` kwarg and a saved DataFrame are present; using provided `dm`."
        return dm
    end
    if model !== nothing && saved_df !== nothing && saved_config !== nothing
        return _reconstruct_data_model(saved_df, saved_config, model)
    end
    return nothing
end

function _validate_saved_result_dm(dm::DataModel, saved::SavedFitResult, fkw::NamedTuple; warn_fp::Bool = true)
    # Older chain fits may have no saved point estimates.
    chain_fit = saved.result isa Union{SavedMCMCResult, SavedVIResult}
    return _check_dm_matches_fit(
        dm, saved.summary.params.untransformed, saved.result, fkw, "load_fit", chain_fit;
        warn_fp = warn_fp
    )
end

# A DataModel passed for a fit must have the fit's fixed-effect names and RE batch count.
function _check_dm_matches_fit(dm::DataModel, res::FitResult, ctx::AbstractString)
    fkw = get_fit_kwargs(res)
    dm_fit = get_data_model(res)
    if dm_fit !== nothing && dm !== dm_fit && !(fkw isa NamedTuple && haskey(fkw, :data_fingerprint))
        fkw = merge(fkw isa NamedTuple ? fkw : NamedTuple(), (; data_fingerprint = _data_fingerprint(dm_fit)))
    end
    return _check_dm_matches_fit(
        dm, get_params(res; scale = :untransformed), get_result(res), fkw, ctx,
        get_result(res) isa Union{MCMCResult, VIResult}
    )
end

function _check_dm_matches_fit(
        dm::DataModel, θ, result, fkw, ctx::AbstractString, chain_fit::Bool; warn_fp::Bool = true
    )
    if θ isa ComponentArray && !(chain_fit && isempty(θ))
        actual = propertynames(get_θ0_untransformed(dm))
        expected = propertynames(θ)
        actual == expected || throw(
            ArgumentError("$(ctx): DataModel fixed-effect names $(actual) do not match the fit's names $(expected).")
        )
    end
    modes = hasproperty(result, :eb_modes) ? result.eb_modes : nothing
    if modes !== nothing
        cre = fkw isa NamedTuple ? get(fkw, :constants_re, NamedTuple()) : NamedTuple()
        # SAEM stores the modes with the annealed levels pinned (#540).
        notes = hasproperty(result, :notes) ? result.notes : nothing
        if θ isa ComponentArray && notes isa NamedTuple && haskey(notes, :anneal_to_fixed)
            cre = _saem_anneal_constants_re(dm, θ, notes.anneal_to_fixed, cre)
        end
        _, batches, _ = _build_re_batch_infos(dm, cre)
        length(batches) == length(modes) || throw(
            ArgumentError("$(ctx): DataModel has $(length(batches)) random-effect batches, but the fit stores $(length(modes)) EB modes.")
        )
    end
    fp = fkw isa NamedTuple ? get(fkw, :data_fingerprint, nothing) : nothing
    if warn_fp && fp !== nothing && fp != _data_fingerprint(dm)
        @warn "$(ctx): the DataModel differs from the data, DataModel options or model of the fit (data fingerprint mismatch). Stored empirical Bayes modes are not used; random effects are recomputed for this DataModel. A file saved by an earlier NoLimits version carries an older fingerprint and also gives this warning."
    end
    return nothing
end

function _reconstruct_fit_result(saved::SavedFitResult, model, dm; warn_fp::Bool = true)
    dm_r = _resolve_dm(saved.df, saved.data_model_config, model, dm)
    fkw = _reconstruct_fit_kwargs(saved.fit_kwargs_saved)
    dm_r === nothing || _validate_saved_result_dm(dm_r, saved, fkw; warn_fp = warn_fp)
    result = _restore_vi_model(_reconstruct_method_result(saved.result), dm_r, fkw)
    return FitResult(
        saved.method, result, saved.summary, saved.diagnostics,
        dm_r, (dm_r, saved.method), fkw
    )
end

function _reconstruct_partial_result(r::SavedFitResult, model, dm; warn_fp::Bool = true)
    return _reconstruct_fit_result(r, model, dm; warn_fp = warn_fp)
end
_reconstruct_partial_result(::Any, model, dm; warn_fp::Bool = true) = nothing  # Nothing or unknown type

function _reconstruct_multistart(saved::SavedMultistartFitResult, model, dm)
    dm_r = _resolve_dm(saved.df, saved.data_model_config, model, dm)
    # One fingerprint warning per file, not per start.
    results_ok = FitResult[
        _reconstruct_fit_result(r, model, dm_r; warn_fp = k == 1)
            for (k, r) in enumerate(saved.saved_results_ok)
    ]
    results_err = [
        _reconstruct_partial_result(r, model, dm_r; warn_fp = false)
            for r in saved.saved_results_err
    ]
    return MultistartFitResult(
        saved.method, results_ok, results_err,
        saved.starts_ok, saved.starts_err,
        saved.errors_err_strings,
        saved.best_idx, saved.scores_ok
    )
end

# ─── Public API ──────────────────────────────────────────────────────────────

"""
    save_fit(path, res; include_data=false)

Save a [`FitResult`](@ref) or [`MultistartFitResult`](@ref) to a JLD2 file at `path`.

Non-serializable fields are stripped automatically:
- Runtime-generated functions in `DataModel` (closures from the `@Model` macro)
- Optimization solver cache in `raw` (`get_raw` returns `nothing` after loading)
- MCMC `sampler` (replaced with a `_SavedSamplerStub` on load)
- VI `state` (`get_vi_state` returns `nothing` after loading)
- `rng` from `fit_kwargs` (consumers fall back to the fixed default `Xoshiro(42)` on load)
- `extra_objective` (warns on save and blocks computations that need the original term)
- the state of an SAEM/MCEM fit with `louis = :deferred` (its Louis information is not
  computed; Wald UQ of a restored SAEM/MCEM fit needs a refit anyway)
- Diagnostic `optimizer` field

# Keyword Arguments
- `include_data::Bool = false`: if `true`, also save the original `DataFrame` and
  `DataModelConfig`. When loading, only a `model` argument is then required (not `dm`).

# Returns
The path string.

# See also
[`load_fit`](@ref)
"""
function save_fit(
        path::AbstractString, res::Union{FitResult, MultistartFitResult};
        include_data::Bool = false
    )
    _require_ext(:NoLimitsJLD2Ext, :JLD2, "save_fit")
    dir = dirname(path)
    isempty(dir) || isdir(dir) ||
        throw(ArgumentError("save_fit: parent directory does not exist: $(repr(dir))."))
    stripped = _strip_fit_result(res; include_data = include_data)
    with_logger(NullLogger()) do
        _jld2_save(path, stripped)
    end
    return path
end

"""
    load_fit(path; model=nothing, dm=nothing)

Load a fit result saved with [`save_fit`](@ref) from a JLD2 file at `path`.

Returns a [`FitResult`](@ref) or [`MultistartFitResult`](@ref) depending on what was saved.

Provide `dm` to attach the fitted `DataModel`, or pass `model` to reconstruct it
from saved data. Accessors such as `get_random_effects` and `get_loglikelihood`
require a DataModel.

# Keyword Arguments
- `model`: the [`Model`](@ref) used during fitting. Pass it to reconstruct the
  DataModel from a file saved with `include_data=true` when `dm` is omitted.
- `dm`: the [`DataModel`](@ref) used during fitting. If provided, takes precedence
  over any saved `DataFrame`. A DataModel whose data, options or model differ from the
  fitted ones (data fingerprint) is accepted with a warning, and the stored empirical
  Bayes modes are then recomputed for it.

# Limitations after loading
| Accessor | After load |
|---|---|
| `get_params`, `get_objective`, `get_converged`, `get_iterations` | Full |
| `get_raw` | Returns `nothing` (solver cache not serializable) |
| `get_sampler` (MCMC) | Returns `_SavedSamplerStub` (not a live sampler) |
| `get_vi_state` (VI) | Returns `nothing` (state not serializable) |
| `sample_posterior` (VI) | Natural scale (model rebuilt from `dm`; needs Turing loaded) |
| `get_random_effects`, `get_loglikelihood`, plots that need data | Require `dm` or `model` with saved data |
| `compute_uq` (default method) | Requires a DataModel. Supports Wald UQ for MLE and VEM and posterior UQ for MCMC, VI and BayesVEM. Refit with the original method for other fits. If the fit used `extra_objective`, refit with the original term to recompute Wald UQ. |
| `get_multistart_errors` | Returns `Vector{String}` instead of `Vector{Exception}` |

# See also
[`save_fit`](@ref)
"""
function load_fit(path::AbstractString; model = nothing, dm = nothing)
    _require_ext(:NoLimitsJLD2Ext, :JLD2, "load_fit")
    saved = with_logger(NullLogger()) do
        _jld2_load(path)
    end
    saved.format_version == _SERIALIZATION_FORMAT_VERSION ||
        error(
        "Unsupported SavedFitResult format version $(saved.format_version). " *
            "Expected version $(_SERIALIZATION_FORMAT_VERSION). " *
            "This file may have been written by a different version of NoLimits.jl."
    )
    if saved isa SavedMultistartFitResult
        return _reconstruct_multistart(saved, model, dm)
    end
    return _reconstruct_fit_result(saved, model, dm)
end
