# Float32 fits (#412). Two paths, chosen by the method and its adtype:
# - MLE/MAP under ForwardDiff (and other non-Enzyme backends): the converted Float32 model and
#   data are fitted with a Float32 iterate (PR #727), so duals and network buffers are Float32;
#   the result is reported in Float64 against the caller's DataModel (`_float64_fit_result`).
# - MLE/MAP under AutoEnzyme, and Pooled/PooledMap/VEM/SAEM/MCEM: a Float32 twin of the model and the data rides
#   in the likelihood cache (`_LLCache.twin`). The iterate, priors, penalties, random-effect
#   state and linear algebra stay Float64; each likelihood evaluation casts θ and η to Float32
#   (`_ll_twin`) and returns its value in the Float64 type, so sums run in Float64.

const _Float32Blocks = Union{
    RealNumber, RealVector, RealPSDMatrix, RealDiagonalMatrix, NNParameters,
    SoftTreeParameters, SplineParameters,
}
const _FLOAT32_METHODS = "MLE and MAP (models without random effects), Pooled, PooledMap, VEM, SAEM, MCEM, SAEMMAP and MCEMMAP"
# Fits by one optimizer run: gradient tolerance and Float64 polish apply.
const _Float32Optimized = Union{MLE, MAP, Pooled, PooledMap}

_f32(x::AbstractFloat) = Float32(x)
_f32(x::AbstractArray{<:AbstractFloat}) = Float32.(x)
_f32(x::AbstractArray{<:AbstractArray}) = map(_f32, x)
_f32(x::NamedTuple) = map(_f32, x)
_f32(x) = x

_f64(x::Float32) = Float64(x)
_f64(x::AbstractArray{Float32}) = Float64.(x)
_f64(x::NamedTuple) = map(_f64, x)
_f64(x) = x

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
    method isa Union{_Float32Optimized, VEM, SAEM, MCEM, SAEMMAP, MCEMMAP} ||
        throw(ArgumentError("$(supported); got the method $(nameof(typeof(method))). The mode solves and log-determinants of the other methods (Laplace, FOCEI, GHQuadrature, ...) need Float64; use the default precision = Float64."))
    model = get_model(dm)
    # finite-difference steps of a Float64 iterate are below the Float32 resolution of the twin
    !(method isa Union{MLE, MAP}) && hasproperty(method, :adtype) &&
        method.adtype isa Optimization.AutoFiniteDiff &&
        throw(ArgumentError("precision = Float32 does not support adtype = AutoFiniteDiff() for $(nameof(typeof(method))); use ForwardDiff or Enzyme, or the default precision = Float64."))
    method isa Union{MLE, MAP} && !isempty(get_re_names(get_random(model))) &&
        throw(ArgumentError("$(supported); this model has random effects, so use Pooled, VEM, SAEM or MCEM, or the default precision = Float64."))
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

# A copy of the block with every floating-point field, and the prior, in Float32. The twin path
# evaluates priors on the caller's Float64 model and ignores these.
function _float32_block(p::T) where {T <: _Float32Blocks}
    vals = map(fieldnames(T)) do f
        v = getfield(p, f)
        f === :prior ? _float32_prior(v) : _f32(v)
    end
    return Base.typename(T).wrapper(vals...)
end

# Priors are rebuilt from their parameters where the family allows it; `_check_float32_priors`
# rejects any prior that still evaluates in another type (Float32 iterate only).
_float32_prior(d) = d
_float32_prior(d::AbstractVector{<:UnivariateDistribution}) = map(_float32_prior, d)
_float32_prior(d::Distributions.Product) = Distributions.Product(map(_float32_prior, d.v))
function _float32_prior(d::UnivariateDistribution)
    d isa Flat && return d
    return try
        Base.typename(typeof(d)).wrapper(map(_f32, Distributions.params(d))...)
    catch
        d
    end
end
function _float32_prior(d::MvNormal)
    Σ = d.Σ
    Σ32 = Σ isa Distributions.PDMats.ScalMat ? Distributions.PDMats.ScalMat(Σ.dim, Float32(Σ.value)) :
        Σ isa Distributions.PDMats.PDiagMat ? Distributions.PDMats.PDiagMat(Float32.(Σ.diag)) : Float32.(Matrix(Σ))
    return MvNormal(Float32.(d.μ), Σ32)
end

function _check_float32_priors(fe::FixedEffects)
    θ = get_θ0_untransformed(fe)
    priors = get_priors(fe)
    for n in keys(priors)
        p = getfield(priors, n)
        p isa Priorless && continue
        T = typeof(_logprior_eval(p, getproperty(θ, n)))
        T === Float32 || throw(
            ArgumentError("precision = Float32: the prior of $(n) evaluates its log-density in $(T). Use a prior whose parameters convert to Float32 (univariate families, vectors or products of them, MvNormal), or adtype = AutoEnzyme(), which evaluates priors in Float64.")
        )
    end
    return nothing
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

_float32_method(m::_Float32Optimized) = _with_fields(m, (; optim_kwargs = _float32_optim_kwargs(m)))
_float32_method(m) = m
# Float32 iterate: the bounds too.
_float32_iterate_method(m::Union{MLE, MAP}) = _with_fields(_float32_method(m), (; lb = _f32(m.lb), ub = _f32(m.ub)))
_float32_iterate(m) = m isa Union{MLE, MAP} && !(m.adtype isa Optimization.AutoEnzyme)

# Float32 twin of `dm`: fixed effects, data columns and the row time `t` in Float32. The
# constructor stores times in Float64 (event bookkeeping, unused without a DE), so the time
# column of the stored frame and the varying covariates (`t` among them) are converted after.
function _float32_data_model(dm::DataModel)
    model = get_model(dm)
    fe32 = build_fixed_effects(map(_float32_block, get_params(get_fixed(model))); scalar_type = Float32)
    # the functions were built anew from the blocks, which do not know about `scale_inputs`
    funs = map(get_model_funs(model), get_model_funs(fe32)) do f, f32
        f isa _ScaledInputs ? _ScaledInputs(f32, _f32(f.center), _f32(f.scale)) : f32
    end
    fe32 = _with_fields(fe32, (; extras = _with_fields(fe32.extras, (; model_funs = funs))))
    model32 = Model(
        FixedBundle(fe32, get_transform(fe32), get_inverse_transform(fe32)),
        model.random, model.covariates, model.de, model.helpers, model.formulas, model.source
    )
    cfg = dm.config
    df = DataFrame(get_df(dm); copycols = false)
    groups = string.((cfg.primary_id, values(get_re_groups(get_random(model)))...))
    for c in names(df)
        T = nonmissingtype(eltype(df[!, c]))
        T <: AbstractArray && (df[!, c] = map(_f32_cell, df[!, c]))
        T === Float64 || continue
        v = _f32_column(df[!, c])
        # Large numeric IDs and grouping levels that are equal in Float32 would merge
        c in groups && length(unique(v)) < length(unique(df[!, c])) && continue
        df[!, c] = v
    end
    dm32 = DataModel(
        model32, df; primary_id = cfg.primary_id, time_col = cfg.time_col,
        evid_col = cfg.evid_col, amt_col = cfg.amt_col, rate_col = cfg.rate_col,
        cmt_col = cfg.cmt_col, t0 = cfg.t0, serialization = cfg.serialization,
        ss_col = cfg.ss_col, ii_col = cfg.ii_col, addl_col = cfg.addl_col
    )
    df32 = DataFrame(get_df(dm32); copycols = false)
    df32[!, cfg.time_col] = Float32.(df32[!, cfg.time_col])
    inds = map(dm32.individuals) do ind
        s = get_series(ind)
        Individual(
            IndividualSeries(s.obs, _f32(s.vary), s.dyn), ind.const_cov, ind.callbacks,
            ind.tspan, ind.re_groups, ind.saveat, ind.tstops, ind.knots
        )
    end
    return DataModel(
        model32, df32, inds, dm32.pairing, dm32.config, dm32.id_index,
        dm32.row_groups, dm32.re_group_info, dm32.weights, dm32.likelihood_weights,
        dm32.closed_form_plan, dm32.state_layout, dm32.ode_stiff
    )
end
_f32_column(v::AbstractVector{Float64}) = Float32.(v)
_f32_column(v::AbstractVector) = Union{Missing, Float32}[ismissing(x) ? missing : Float32(x) for x in v]
# Array outcome cells (#719) keep their shape and `missing` elements.
_f32_cell(x) = x
_f32_cell(x::AbstractArray) = copyto!(similar(x, _f32_eltype(eltype(x))), x)
_f32_eltype(T) = T === Float64 ? Float32 : T === Union{Missing, Float64} ? Union{Missing, Float32} : T

# The Float32 phase, then (MLE/MAP/Pooled/PooledMap, `float32_polish = true`) a Float64 fit from its estimate,
# only when the Float32 phase stopped on a zero step. EM-type fits get no polish: their Monte
# Carlo noise is far above Float32 resolution.
function _fit_model_float32(dm::DataModel, method, args...; float32_polish::Bool = true, store_data_model::Bool = true, kwargs...)
    dm32 = _float32_data_model(dm)
    _check_float32_likelihood(dm, dm32)
    # a passed `rng` is copied so that the polish draws what the Float32 phase drew (flow plug-ins)
    kw32 = method isa Union{Pooled, PooledMap} && haskey(kwargs, :rng) ?
        merge(NamedTuple(kwargs), (; rng = copy(kwargs[:rng]))) : NamedTuple(kwargs)
    t32 = @elapsed res32 = _float32_iterate(method) ?
        _fit_float32_iterate(dm, dm32, method, args...; store_data_model, kw32...) :
        fit_model(dm, _float32_method(method), args...; _float32_twin = dm32, store_data_model, kw32...)
    method isa _Float32Optimized || return res32
    stall = _float32_zero_step(get_raw(res32))
    phase = (; iterations = get_iterations(get_result(res32)), time = t32, objective = get_objective(res32), zero_step = stall)
    if !(stall && float32_polish)
        stall && @warn "precision = Float32: the optimizer stopped on a zero step with the gradient not converged; the objective cannot decrease further at Float32 resolution. Continue in Float64 from this estimate (`float32_polish = true`, the default, or `fit_model(dm, method; theta_0_untransformed = get_params(res; scale = :untransformed))`)."
        reason = stall ? :disabled : :no_zero_step
        out = _with_float32_notes(res32, method, phase, (; ran = false, reason, iterations = 0, time = 0.0))
        stall || return out
        s = out.summary
        return _with_fields(out, (; summary = FitSummary(s.objective, false, s.params, s.notes)))
    end
    kw = merge(NamedTuple(kwargs), (; store_data_model, theta_0_untransformed = get_params(res32; scale = :untransformed)))
    tp = @elapsed res = fit_model(dm, method, args...; kw...)
    polish = (; ran = true, reason = :zero_step, iterations = get_iterations(get_result(res)), time = tp)
    out = _with_float32_notes(res, method, phase, polish)
    return _with_fields(out, (; fit_kwargs = res32.fit_kwargs))
end

function _with_float32_notes(res::FitResult, method, phase, polish)
    r = get_result(res)
    notes = merge(r.notes, (; float32_phase = phase, float64_polish = polish))
    result = _with_result(r; iterations = phase.iterations + polish.iterations, notes)
    return _with_fields(res, (; method, result))
end

# The Float32 iterate of PR #727: fits the converted model and data, reports in Float64.
function _fit_float32_iterate(dm::DataModel, dm32::DataModel, method, args...; store_data_model::Bool = true, kwargs...)
    method isa MAP && _check_float32_priors(get_fixed(get_model(dm32)))
    kw = NamedTuple(kwargs)
    for k in (:constants, :penalty)
        haskey(kw, k) && (kw = merge(kw, NamedTuple{(k,)}((_f32(_as_namedtuple(kw[k])),))))
    end
    if get(kw, :theta_0_untransformed, nothing) !== nothing
        θ0 = _coerce_theta_0(dm, kw.theta_0_untransformed)
        kw = merge(kw, (; theta_0_untransformed = ComponentArray(Float32.(getdata(θ0)), getaxes(θ0))))
    end
    res = fit_model(dm32, _float32_iterate_method(method), args...; store_data_model = false, kw...)
    return _float64_fit_result(res, dm, method, store_data_model)
end

# Keeps the result kind (`MAPResult`, `PooledResult`, ...), which `_with_fields` cannot rebuild.
function _with_result(
        r::StandardOptimizationResult{K}; solution = r.solution, objective = r.objective,
        iterations = r.iterations, notes = r.notes
    ) where {K}
    vals = (solution, objective, iterations, r.raw, notes, r.eb_modes, r.eta_vec, r.strategies)
    return StandardOptimizationResult{K, map(typeof, vals)...}(vals...)
end

# Estimates and objective in Float64, the caller's method and DataModel. The natural-scale
# values come from the Float64 inverse transform of the upcast transformed vector.
function _float64_fit_result(res::FitResult, dm::DataModel, method, store_data_model::Bool)
    fe = get_fixed(get_model(dm))
    s = res.summary
    θt = _f64(s.params.transformed)
    params = FitParameters(θt, get_inverse_transform(fe)(θt))
    summary = FitSummary(Float64(s.objective), s.converged, params, s.notes)
    r = res.result
    result = _with_result(r; objective = Float64(r.objective))
    return FitResult(
        method, result, summary, res.diagnostics, store_data_model ? dm : nothing,
        res.fit_args, merge(map(_f64, res.fit_kwargs), (; store_data_model))
    )
end

# L-BFGS stopped although the gradient test failed, with no change in x or f: the line search
# found no decrease the Float32 objective can resolve (#412).
function _float32_zero_step(raw)
    O = OptimizationOptimJL.Optim
    raw isa O.MultivariateOptimizationResults || return false
    return !O.g_converged(raw) && (O.x_abschange(raw) == 0 || O.f_abschange(raw) == 0)
end
