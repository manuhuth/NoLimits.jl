# Float32 fits (#412). `fit_model(dm, MLE(); precision = Float32)` converts the model's
# fixed effects and the data once, fits the converted copy with the usual MLE/MAP driver,
# and reports the estimates in Float64 against the caller's own `DataModel`.

const _Float32Blocks = Union{RealNumber, RealVector, NNParameters, SoftTreeParameters, SplineParameters}

_f32(x::AbstractFloat) = Float32(x)
_f32(x::AbstractArray{<:AbstractFloat}) = Float32.(x)
_f32(x::AbstractArray{<:AbstractArray}) = map(_f32, x)
_f32(x::NamedTuple) = map(_f32, x)
_f32(x) = x

_f64(x::Float32) = Float64(x)
_f64(x::AbstractArray{Float32}) = Float64.(x)
_f64(x::NamedTuple) = map(_f64, x)
_f64(x) = x

function _check_precision(dm::DataModel, method, precision)
    precision === Float32 ||
        throw(ArgumentError("precision must be Float64 (the default) or Float32; got $(repr(precision))."))
    supported = "precision = Float32 supports MLE and MAP fits of models without random effects and without a @DifferentialEquation block"
    method isa Union{MLE, MAP} ||
        throw(ArgumentError("$(supported); got the method $(nameof(typeof(method))). Use the default precision = Float64."))
    model = get_model(dm)
    isempty(get_re_names(get_random(model))) ||
        throw(ArgumentError("$(supported); this model has random effects. Use the default precision = Float64."))
    get_de(model) === nothing ||
        throw(ArgumentError("$(supported); this model has a @DifferentialEquation block. Use the default precision = Float64."))
    (dm.weights === nothing && dm.likelihood_weights === nothing) ||
        throw(ArgumentError("precision = Float32 does not support DataModel `weights` or `likelihood_weights`."))
    params = get_params(get_fixed(model))
    for n in keys(params)
        p = getfield(params, n)
        p isa _Float32Blocks || throw(
            ArgumentError("precision = Float32 does not support the $(nameof(typeof(p))) parameter $(n). Supported blocks: RealNumber, RealVector, NNParameters (also FFNNParameters), SoftTreeParameters, SplineParameters.")
        )
    end
    any(ind -> !isempty(get_dyn(get_series(ind))), get_individuals(dm)) &&
        throw(ArgumentError("precision = Float32 does not support DynamicCovariate covariates."))
    return nothing
end

# A copy of the block with every floating-point field, and the prior, in Float32.
function _float32_block(p::T) where {T <: _Float32Blocks}
    vals = map(fieldnames(T)) do f
        v = getfield(p, f)
        f === :prior ? _float32_prior(v) : _f32(v)
    end
    return Base.typename(T).wrapper(vals...)
end

# Priors are rebuilt from their parameters where the family allows it; `_check_float32_priors`
# rejects any prior that still evaluates in another type.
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
            ArgumentError("precision = Float32: the prior of $(n) evaluates its log-density in $(T). Use a prior whose parameters convert to Float32 (univariate families, vectors or products of them, MvNormal).")
        )
    end
    return nothing
end

# Each individual's log-likelihood is converted to the parameter eltype, so a Float64 term
# inside it (a Float64 literal in @formulas, say) would pass unseen. One individual's row sum
# is evaluated unconverted at the start values instead.
function _check_float32_likelihood(dm::DataModel)
    obs_rows = get_obs_rows(get_row_groups(dm))
    idx = findfirst(!isempty, obs_rows)
    idx === nothing && return nothing
    model = get_model(dm)
    θ = get_θ0_untransformed(get_fixed(model))
    η = ComponentArray()
    cache = build_ll_cache(dm; serialization = EnsembleSerial())
    ind = get_individuals(dm)[idx]
    rf = _refree_values(model.formulas.rowbatch, dm, idx, θ, cache)
    pre = calculate_prede(model, θ, η, get_const_cov(ind), _refree_static(rf))
    ctx = (;
        fixed_effects = θ, random_effects = η, prede = pre,
        helpers = cache.helpers, model_funs = cache.model_funs,
    )
    vrows = cache.vary_cache !== nothing ? cache.vary_cache[idx] :
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)),
            _get_col(get_df(dm), get_time_col(dm))[obs_rows[idx]], length(obs_rows[idx])
        )
    ll = _ll_rows_obs(
        dm, idx, θ, η, cache, nothing, model.formulas.obs, ctx, NamedTuple(),
        get_const_cov(ind), get_obs(get_series(ind)), vrows, get_obs_cols(dm), Float32,
        _refree_rows(rf)
    )
    ll isa Float32 || throw(
        ArgumentError("precision = Float32: the log-likelihood evaluates in $(typeof(ll)) although parameters and data are Float32. A Float64 constant in @formulas or a helper (e.g. `Normal(μ, 0.1)`) promotes it; write it as a Float32 literal (`0.1f0`) or estimate it.")
    )
    return nothing
end

# Optim.jl's gradient tolerance 1e-8 is about sqrt(eps(Float64)), far below Float32
# resolution; the same sqrt(eps) in Float32 applies unless the user set one.
function _float32_optim_kwargs(method)
    kw = method.optim_kwargs
    method.optimizer isa Union{OptimizationOptimJL.Optim.AbstractOptimizer, OptimizationOptimJL.Optim.Fminbox} || return kw
    return merge((; g_abstol = Float64(sqrt(eps(Float32)))), kw)
end

function _float32_method(m::T) where {T <: Union{MLE, MAP}}
    return Base.typename(T).wrapper(
        m.optimizer, _float32_optim_kwargs(m), m.adtype, _f32(m.lb), _f32(m.ub),
        m.ignore_model_bounds, m.precondition, m.update_schedule
    )
end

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

function _fit_model_float32(dm::DataModel, method, args...; store_data_model::Bool = true, kwargs...)
    dm32 = _float32_data_model(dm)
    method isa MAP && _check_float32_priors(get_fixed(get_model(dm32)))
    _check_float32_likelihood(dm32)
    kw = NamedTuple(kwargs)
    for k in (:constants, :penalty)
        haskey(kw, k) && (kw = merge(kw, NamedTuple{(k,)}((_f32(_as_namedtuple(kw[k])),))))
    end
    if get(kw, :theta_0_untransformed, nothing) !== nothing
        θ0 = _coerce_theta_0(dm, kw.theta_0_untransformed)
        kw = merge(kw, (; theta_0_untransformed = ComponentArray(Float32.(getdata(θ0)), getaxes(θ0))))
    end
    res = fit_model(dm32, _float32_method(method), args...; store_data_model = false, kw...)
    return _float64_fit_result(res, dm, method, store_data_model)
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
    result = FrequentistResult(r.solution, Float64(r.objective), r.iterations, r.raw, r.notes)
    return FitResult(
        method, result, summary, res.diagnostics, store_data_model ? dm : nothing,
        res.fit_args, merge(map(_f64, res.fit_kwargs), (; store_data_model))
    )
end
