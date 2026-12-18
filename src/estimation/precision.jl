# Float32 fits (#412). `fit_model(dm, method; precision = Float32)` builds a Float32 twin of
# the model and the data and carries it in the likelihood cache (`_LLCache.twin`). The
# optimizer iterate, priors, penalties, random-effect state and all linear algebra stay
# Float64; each likelihood evaluation casts θ and η to Float32 (`_ll_twin`), evaluates on the
# twin, and returns the value in the Float64 type, so sums over individuals run in Float64.

const _Float32Blocks = Union{
    RealNumber, RealVector, RealPSDMatrix, RealDiagonalMatrix, NNParameters,
    SoftTreeParameters, SplineParameters,
}
const _FLOAT32_METHODS = "MLE and MAP (models without random effects), VEM, SAEM and MCEM"

_f32(x::AbstractFloat) = Float32(x)
_f32(x::AbstractArray{<:AbstractFloat}) = Float32.(x)
_f32(x::AbstractArray{<:AbstractArray}) = map(_f32, x)
_f32(x::NamedTuple) = map(_f32, x)
_f32(x) = x

# Float32-valued twin of a value: Float64 and ForwardDiff duals of Float64 (nested too) keep
# their partials, now in Float32.
_base_float(::Type{<:ForwardDiff.Dual{T, V}}) where {T, V} = _base_float(V)
_base_float(::Type{T}) where {T} = T
_to_f32(x::Float64) = Float32(x)
_to_f32(x::ForwardDiff.Dual{T}) where {T} =
    ForwardDiff.Dual{T}(_to_f32(ForwardDiff.value(x)), map(_to_f32, ForwardDiff.partials(x).values))
_to_f32(x::Real) = x
_to_f32(x::ComponentArray) =
    _base_float(eltype(x)) === Float64 ? ComponentArray(map(_to_f32, getdata(x)), getaxes(x)) : x
_to_f32(x::AbstractVector{<:ComponentArray}) = map(_to_f32, x)
_to_f32(x) = x
_widen32(::Type{Float32}) = Float64
_widen32(::Type{ForwardDiff.Dual{T, V, N}}) where {T, V, N} = ForwardDiff.Dual{T, _widen32(V), N}
_widen32(::Type{T}) where {T} = T

_twin_on(c::_LLCache) = !(c.twin isa Nothing)
_twin_on(c::AbstractVector) = !isempty(c) && _twin_on(first(c))
_twin_on(::Any) = false
_twin_dm(c::_LLCache) = _twin_on(c) ? c.twin[1] : nothing
_twin_cast(cache, x) = _twin_on(cache) ? _to_f32(x) : x
_twin_widen(cache, ::Type{T}) where {T} = _twin_on(cache) ? _widen32(T) : T

# One individual on the Float32 twin. The RE-free values `rf` of the caller are Float64, so
# they are recomputed on the twin. ponytail: θ is cast per call here (`_loglikelihood_indices`
# casts once per θ); a memo keyed on θ would save that for the RE estimators.
function _ll_twin(idx::Int, θ, η_ind, cache::_LLCache)
    dm32, c32 = cache.twin
    η = η_ind isa NamedTuple ? ComponentArray(η_ind) : η_ind
    ll = _loglikelihood_individual(dm32, idx, _to_f32(θ), _to_f32(η), c32)
    return convert(_widen32(promote_type(eltype(θ), eltype(η))), ll)
end

function _check_precision(dm::DataModel, method, precision)
    precision === Float32 ||
        throw(ArgumentError("precision must be Float64 (the default) or Float32; got $(repr(precision))."))
    supported = "precision = Float32 supports $(_FLOAT32_METHODS), for models without a @DifferentialEquation block"
    method isa Union{MLE, MAP, VEM, SAEM, MCEM} ||
        throw(ArgumentError("$(supported); got the method $(nameof(typeof(method))). Use the default precision = Float64."))
    model = get_model(dm)
    method isa Union{MLE, MAP} && !isempty(get_re_names(get_random(model))) &&
        throw(ArgumentError("$(supported); this model has random effects, so use VEM, SAEM or MCEM, or the default precision = Float64."))
    get_de(model) === nothing ||
        throw(ArgumentError("$(supported); this model has a @DifferentialEquation block. Use the default precision = Float64."))
    (dm.weights === nothing && dm.likelihood_weights === nothing) ||
        throw(ArgumentError("precision = Float32 does not support DataModel `weights` or `likelihood_weights`."))
    params = get_params(get_fixed(model))
    for n in keys(params)
        p = getfield(params, n)
        p isa _Float32Blocks || throw(
            ArgumentError("precision = Float32 does not support the $(nameof(typeof(p))) parameter $(n). Supported blocks: RealNumber, RealVector, RealPSDMatrix, RealDiagonalMatrix, NNParameters (also FFNNParameters), SoftTreeParameters, SplineParameters.")
        )
    end
    any(ind -> !isempty(get_dyn(get_series(ind))), get_individuals(dm)) &&
        throw(ArgumentError("precision = Float32 does not support DynamicCovariate covariates."))
    return nothing
end

# A copy of the block with every floating-point field in Float32. Priors are not used by the
# twin (they are evaluated in Float64 on the caller's model), so they are kept as they are.
function _float32_block(p::T) where {T <: _Float32Blocks}
    return Base.typename(T).wrapper(map(f -> _f32(getfield(p, f)), fieldnames(T))...)
end

# Each individual's log-likelihood is converted to the parameter eltype, so a Float64 term
# inside it (a Float64 literal in @formulas, say) would pass unseen. One individual's row sum
# is evaluated unconverted at the start values (random effects at their prior means) instead.
function _check_float32_likelihood(dm::DataModel, dm32::DataModel)
    obs_rows = get_obs_rows(get_row_groups(dm32))
    idx = findfirst(!isempty, obs_rows)
    idx === nothing && return nothing
    model = get_model(dm32)
    θ64 = get_θ0_untransformed(get_fixed(get_model(dm)))
    θ = _to_f32(θ64)
    η = _to_f32(_float32_check_eta(dm, idx, θ64))
    cache = build_ll_cache(dm32; serialization = EnsembleSerial())
    ind = get_individuals(dm32)[idx]
    rf = _refree_values(model.formulas.rowbatch, dm32, idx, θ, cache)
    pre = calculate_prede(model, θ, η, get_const_cov(ind), _refree_static(rf))
    ctx = (;
        fixed_effects = θ, random_effects = η, prede = pre,
        helpers = cache.helpers, model_funs = cache.model_funs,
    )
    vrows = cache.vary_cache !== nothing ? cache.vary_cache[idx] :
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)),
            _get_col(get_df(dm32), get_time_col(dm32))[obs_rows[idx]], length(obs_rows[idx])
        )
    ll = _ll_rows_obs(
        dm32, idx, θ, η, cache, nothing, model.formulas.obs, ctx, NamedTuple(),
        get_const_cov(ind), get_obs(get_series(ind)), vrows, get_obs_cols(dm32), Float32,
        _refree_rows(rf)
    )
    ll isa Float32 || throw(
        ArgumentError("precision = Float32: the log-likelihood evaluates in $(typeof(ll)) although parameters and data are Float32. A Float64 constant in @formulas or a helper (e.g. `Normal(μ, 0.1)`) promotes it; write it as a Float32 literal (`0.1f0`) or estimate it.")
    )
    return nothing
end

# Random effects of individual `idx` at their prior means under θ, or none without them.
function _float32_check_eta(dm::DataModel, idx::Int, θ)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return ComponentArray()
    constants_re = _normalize_constants_re(dm, NamedTuple())
    const_cache = _build_constants_cache(dm, constants_re)
    _, infos, _ = _build_re_batch_infos(dm, constants_re)
    info = infos[findfirst(i -> idx in get_inds(i), infos)]
    cache = build_ll_cache(dm; serialization = EnsembleSerial())
    b = _re_prior_mean_b(dm, info, θ, const_cache, cache, re_names)
    return _build_eta_ind(dm, idx, info, b, const_cache, θ)
end

# Optim.jl's gradient tolerance 1e-8 is about sqrt(eps(Float64)), far below Float32
# resolution; the same sqrt(eps) in Float32 applies unless the user set one.
function _float32_optim_kwargs(method)
    kw = method.optim_kwargs
    method.optimizer isa Union{OptimizationOptimJL.Optim.AbstractOptimizer, OptimizationOptimJL.Optim.Fminbox} || return kw
    return merge((; g_abstol = Float64(sqrt(eps(Float32)))), kw)
end

_float32_method(m::Union{MLE, MAP}) = _with_fields(m, (; optim_kwargs = _float32_optim_kwargs(m)))
_float32_method(m) = m

# Float32 twin of `dm`: fixed effects, data columns and the row time `t` in Float32. The
# constructor stores times in Float64 (event bookkeeping, unused without a DE), so the time
# column of the stored frame and the varying covariates (`t` among them) are converted after.
function _float32_data_model(dm::DataModel)
    model = get_model(dm)
    fe32 = build_fixed_effects(map(_float32_block, get_params(get_fixed(model))); scalar_type = Float32)
    model32 = Model(
        FixedBundle(fe32, get_transform(fe32), get_inverse_transform(fe32)),
        model.random, model.covariates, model.de, model.helpers, model.formulas, model.source
    )
    cfg = dm.config
    df = DataFrame(get_df(dm); copycols = false)
    for c in names(df)
        T = nonmissingtype(eltype(df[!, c]))
        T === Float64 && (df[!, c] = _f32_column(df[!, c]))
        T <: AbstractArray && (df[!, c] = map(_f32_cell, df[!, c]))
    end
    dm32 = DataModel(
        model32, df; primary_id = cfg.primary_id, time_col = cfg.time_col,
        evid_col = cfg.evid_col, amt_col = cfg.amt_col, rate_col = cfg.rate_col,
        cmt_col = cfg.cmt_col, t0 = cfg.t0, serialization = cfg.serialization
    )
    df32 = DataFrame(get_df(dm32); copycols = false)
    df32[!, cfg.time_col] = Float32.(df32[!, cfg.time_col])
    inds = map(dm32.individuals) do ind
        s = get_series(ind)
        Individual(
            IndividualSeries(s.obs, _f32(s.vary), s.dyn), ind.const_cov, ind.callbacks,
            ind.tspan, ind.re_groups, ind.saveat, ind.tstops
        )
    end
    return DataModel(
        model32, df32, inds, dm32.pairing, dm32.config, dm32.id_index,
        dm32.row_groups, dm32.re_group_info, dm32.weights, dm32.likelihood_weights,
        dm32.closed_form_plan, dm32.state_layout
    )
end
_f32_column(v::AbstractVector{Float64}) = Float32.(v)
_f32_column(v::AbstractVector) = Union{Missing, Float32}[ismissing(x) ? missing : Float32(x) for x in v]
# Array outcome cells (#719) keep their shape and `missing` elements.
_f32_cell(x) = x
_f32_cell(x::AbstractArray) = copyto!(similar(x, _f32_eltype(eltype(x))), x)
_f32_eltype(T) = T === Float64 ? Float32 : T === Union{Missing, Float64} ? Union{Missing, Float32} : T

# The Float32 phase, then (MLE/MAP, `float32_polish = true`) a Float64 fit from its estimate.
# EM-type fits get no polish: their Monte Carlo noise is far above Float32 resolution.
function _fit_model_float32(dm::DataModel, method, args...; float32_polish::Bool = true, kwargs...)
    dm32 = _float32_data_model(dm)
    _check_float32_likelihood(dm, dm32)
    t32 = @elapsed res32 = fit_model(dm, _float32_method(method), args...; _float32_twin = dm32, kwargs...)
    method isa Union{MLE, MAP} || return res32
    stall = _float32_zero_step(get_raw(res32))
    if !float32_polish
        res32 = _with_fields(res32, (; method = method))
        stall && @warn "precision = Float32: the optimizer stopped on a zero step with the gradient not converged; the objective cannot decrease further at Float32 resolution. Continue in Float64 from this estimate (`float32_polish = true`, the default, or `fit_model(dm, method; theta_0_untransformed = get_params(res; scale = :untransformed))`)."
        return res32
    end
    kw = merge(NamedTuple(kwargs), (; theta_0_untransformed = get_params(res32; scale = :untransformed)))
    tp = @elapsed res = fit_model(dm, method, args...; kw...)
    r, r32 = get_result(res), get_result(res32)
    n32, np = get_iterations(r32), get_iterations(r)
    notes = merge(
        r.notes, (;
            float32_phase = (; iterations = n32, time = t32, objective = get_objective(res32), zero_step = stall),
            float64_polish = (; iterations = np, time = tp),
        )
    )
    result = FrequentistResult(r.solution, r.objective, n32 + np, r.raw, notes)
    return FitResult(method, result, res.summary, res.diagnostics, res.data_model, res.fit_args, res32.fit_kwargs)
end

# L-BFGS stopped although the gradient test failed, with no change in x or f: the line search
# found no decrease the Float32 objective can resolve (#412).
function _float32_zero_step(raw)
    O = OptimizationOptimJL.Optim
    raw isa O.MultivariateOptimizationResults || return false
    return !O.g_converged(raw) && (O.x_abschange(raw) == 0 || O.f_abschange(raw) == 0)
end
