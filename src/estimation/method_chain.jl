# A tuple or vector of methods, run one after the other. Stage k + 1 starts from the estimate of
# stage k, and the result is the `FitResult` of the last stage.

const _MethodChain = Union{Tuple, AbstractVector}

# A method, or the validated tuple of the methods of a chain. A chain of one is the plain method.
_method_or_chain(m::FittingMethod) = m
function _method_or_chain(methods::_MethodChain)
    if isempty(methods) || !all(m -> m isa FittingMethod, methods)
        got = isempty(methods) ? "nothing" : join((m isa FittingMethod ? _stage_name(m) : repr(m; context = :limit => true) for m in methods), ", ")
        hint = any(m -> m isa Multistart, methods) ?
            " Put `Multistart` around the whole chain: fit_model(Multistart(...), dm, (SAEM(), Laplace()))." : ""
        throw(ArgumentError("A chain of methods is a non-empty tuple or vector of fitting methods, e.g. (SAEM(), Laplace()); got $(got).$(hint)"))
    end
    return length(methods) == 1 ? only(methods) : Tuple(methods)
end
_stages(m::FittingMethod) = (m,)
_stages(methods::Tuple) = methods

_stage_name(m) = _nl_method_name(m)
_stage_name(m::MiniBatch) = Symbol("MiniBatch(", _stage_name(m.method), ")")

"""
    MethodChainError <: Exception

A stage of a chain of methods (see [`fit_model`](@ref)) failed after others had finished. `results`
holds the `FitResult`s of the finished stages, `stage` and `method` name the failed one, and
`cause` is its error.
"""
struct MethodChainError <: Exception
    stage::Int
    method::Symbol
    results::Vector{FitResult}
    cause::Any
end

function Base.showerror(io::IO, e::MethodChainError)
    print(io, "stage $(e.stage) ($(e.method)) of the chain of methods failed: ")
    showerror(io, e.cause)
    print(io, "\nThe fits of the stages before it are in the field `results` of this error.")
    θ = get_params(last(e.results); scale = :untransformed)
    length(θ) <= 200 && print(
        io, " To continue from the last one, pass\n  theta_0_untransformed = ",
        repr(NamedTuple(k => (v = getproperty(θ, k); v isa Number ? v : collect(v)) for k in keys(θ)))
    )
    return nothing
end

# The estimate of a stage as the start of `method`. `_validate_theta_0` would stop the chain at a value
# outside the declared bounds (`ignore_model_bounds`, a posterior mean), which moves to the bound, and
# at one without a finite transformed value (a standard deviation of 0), which starts afresh.
@once function _stage_start(dm::DataModel, res::FitResult, method, constants)
    θ = copy(get_params(res; scale = :untransformed))
    m, fe = _base_method(method), get_fixed(get_model(dm))
    clamped = !(hasproperty(m, :ignore_model_bounds) && m.ignore_model_bounds)
    declared, (lower, upper) = get_θ0_untransformed(fe), get_bounds_untransformed(fe)
    moved, reset = Symbol[], Symbol[]
    for n in get_names(fe)
        haskey(constants, n) && continue
        v, lo, hi = getproperty(θ, n), getproperty(lower, n), getproperty(upper, n)
        if clamped && length(lo) == length(v) && !all(_in_bounds.(v, lo, hi))
            v = clamp.(v, lo, hi)
            push!(moved, n)
        end
        try
            alone = copy(declared)
            setproperty!(alone, n, v)
            _validate_theta_0(dm, alone; check_bounds = false)
        catch err
            err isa InterruptException && rethrow()
            v = getproperty(declared, n)
            push!(reset, n)
        end
        n in moved || n in reset || continue
        setproperty!(θ, n, v)
    end
    setdiff!(moved, reset)
    isempty(moved) ||
        @warn "The estimate of $(join(moved, ", ")) lies outside the declared bounds; $(_stage_name(method)) starts at the bound."
    isempty(reset) ||
        @warn "The estimate of $(join(reset, ", ")) is at the edge of its range (e.g. a variance of 0), where $(_stage_name(method)) cannot start; it starts from the value in @fixedEffects."
    return θ
end

_chain_notes(res::FitResult) = (r = get_result(res); hasproperty(r, :notes) && r.notes isa NamedTuple ? r.notes : nothing)

# Runs the stages with `fit` (`fit_model`, or `_fit_model` for `HMMEM`). `start` holds the keywords
# that only the first stage gets.
@once function _run_stages(fit, dm::DataModel, stages, args, kwargs::NamedTuple, start::NamedTuple = NamedTuple())
    constants = _as_namedtuple(get(kwargs, :constants, NamedTuple()))
    results, records, t0 = FitResult[], NamedTuple[], time()
    for (k, method) in enumerate(stages)
        t = time()
        res = try
            kw = k == 1 ? merge(kwargs, start) :
                merge(kwargs, (; theta_0_untransformed = _stage_start(dm, last(results), method, constants)))
            fit(dm, method, args...; kw...)
        catch err
            (k == 1 || _nl_unwrap_exception(err) isa InterruptException) && rethrow()
            throw(MethodChainError(k, _stage_name(method), results, err))
        end
        push!(results, res)
        notes = _chain_notes(res)
        if notes !== nothing && haskey(notes, :method_chain)     # an `HMMEM` stage
            append!(records, notes.method_chain.stages)
        else
            push!(
                records, (;
                    method = _stage_name(method), params = get_params(res; scale = :untransformed),
                    objective = get_objective(res), converged = get_converged(res),
                    iterations = _fq_try_iterations(res), time = time() - t,
                )
            )
        end
    end
    res = last(results)
    old = _chain_notes(res)
    old === nothing && return res
    notes = merge(old, (; method_chain = (; stages = records, time = time() - t0)))
    r = get_result(res)
    return _with_fields(res, (; result = r isa StandardOptimizationResult ? _with_result(r; notes) : _with_fields(r, (; notes))))
end

# Keywords of `fit_model` itself, which the methods do not see, and those that only set the start.
const _FIT_MODEL_KWARGS = (:store_data_model, :pooled_init, :fit_options_pooled_init, :precision, :float32_polish, :_ad_hint)
const _START_KWARGS = (:theta_0_untransformed, :pooled_init, :fit_options_pooled_init, :re_0)

# Finds the errors of every stage before the first one runs. The warnings are left to the stages.
@once function _check_stages(dm::DataModel, stages, args, kwargs::NamedTuple)
    precision = get(kwargs, :precision, Float64)
    kwargs = Base.structdiff(_normalize_fit_options(kwargs), NamedTuple{_FIT_MODEL_KWARGS})
    pen = get(kwargs, :penalty, NamedTuple())
    auto = (_auto_penalty_names(pen)..., _auto_penalty_names(pen, :cv)...)
    isempty(auto) || (kwargs = merge(kwargs, (; penalty = Base.structdiff(pen, NamedTuple{auto}))))
    later = Base.structdiff(kwargs, NamedTuple{_START_KWARGS})
    Logging.with_logger(Logging.NullLogger()) do
        for (k, method) in enumerate(stages)
            precision === Float64 || _check_precision(dm, method, precision)
            _check_stage(dm, method, args, k == 1 ? kwargs : later)
        end
    end
    return nothing
end

# The checks of `fit_model`, and those that a method makes only when its turn comes.
@once function _check_stage(dm::DataModel, method, args, kwargs::NamedTuple)
    kwargs = _check_fit(dm, method, args, kwargs; ad_hint = false)
    applicable(_fit_model, dm, method, args...) || throw(
        ArgumentError(
            "$(_stage_name(method)) cannot be fitted" *
                (method isa _SavedFittingMethod ? ": a fit restored with load_fit does not store the options of its method." : ".")
        )
    )
    method isa HMMEM && _check_hmmem(dm)
    ms = method isa HMMEM ? (method.saem, method.mcem) : method isa MiniBatch ? (_minibatch_method(method),) : (method,)
    foreach(m -> _check_stage_model(dm, m, kwargs), ms)
    return nothing
end

@once function _check_stage_model(dm::DataModel, m, kwargs::NamedTuple)
    name, fe = string(_stage_name(m)), get_fixed(get_model(dm))
    fail(msg) = throw(ArgumentError("$(name) $(msg)"))
    constants = get(kwargs, :constants, NamedTuple())
    free = [n for n in get_names(fe) if !haskey(constants, n)]
    if isempty(get_re_names(get_random(get_model(dm))))
        m isa Union{Laplace, FOCEI, GHQuadrature, Pooled, PooledMap, VEM, BayesVEM, _SAEMLike, _MCEMLike} &&
            fail("needs a model with random effects.")
    else
        m isa Union{MLE, MAP, VI} && fail("needs a model without random effects.")
    end
    m isa Union{MAP, PooledMap, SAEMMAP, MCEMMAP} && !_has_fixed_priors(fe, constants) &&
        fail("needs a prior on a free fixed effect.")
    if m isa Union{MCMC, VI, BayesVEM}
        isempty(get(kwargs, :penalty, NamedTuple())) || fail("does not support penalty terms. Use priors instead.")
        _require_all_priors(get_priors(fe), free, name)
    end
    m isa BayesVEM && get(kwargs, :extra_objective, nothing) !== nothing && fail("does not support extra_objective.")
    if m isa Union{MCMC, VI}
        _require_ext(:NoLimitsTuringExt, :Turing, "Fitting with `$(name)`")
        m isa MCMC && get_likelihood_weights(dm) !== nothing && fail("does not support likelihood_weights.")
        m isa MCMC && m.sampler === :bayesvem || _check_transition_matrix_priors(fe, free, name)
        return nothing
    end
    m isa Union{GHQuadrature, VEM, BayesVEM} && _ghq_validate_re_distributions(dm, name)
    m isa FOCEI && _focei_validate_distributions(
        dm; ode_args = get(kwargs, :ode_args, ()), ode_kwargs = get(kwargs, :ode_kwargs, NamedTuple()), foce = !m.interaction
    )
    o = m isa BayesVEM ? m.vem : m
    o isa VEM && _vem_check_optimizer(o.optimizer)
    hasproperty(o, :adtype) && _require_enzyme_backend(o.adtype)
    o isa GHQuadrature && o.adtype isa Optimization.AutoEnzyme && fail("does not support adtype = AutoEnzyme().")
    # the EM methods and `Pooled` resolve `lb` and `ub` for a part of the free parameters
    o isa Union{MLE, MAP, Laplace, FOCEI, GHQuadrature, VEM} && !isempty(free) && resolve_optimizer_bounds(
        fe, free, _ca_subset(get_θ0_transformed(fe), free), o.optimizer, o.lb, o.ub, constants;
        ignore_model_bounds = o.ignore_model_bounds, method_label = name, prior_support = o isa MAP
    )
    if o isa Union{_SAEMLike, _MCEMLike}
        lb, ub = (_em_named_bounds(b, get_θ0_transformed(fe), free, name) for b in (o.lb, o.ub))
        _em_fit_bounds(fe, free, Symbol[], lb, ub, name)
    elseif o isa Union{Pooled, PooledMap}
        foreach(b -> _pooled_vector_bound(dm, b, constants), (o.lb, o.ub))
    end
    return nothing
end

@once function fit_model(dm::DataModel, methods::_MethodChain, args...; kwargs...)
    chain = _method_or_chain(methods)
    chain isa FittingMethod && return fit_model(dm, chain, args...; kwargs...)
    kw = merge((; rng = _default_rng()), NamedTuple(kwargs))      # one generator for all stages
    _check_stages(dm, chain, args, kw)
    for (how, f) in ((:cv, _fit_cv_penalty), (:auto, _fit_auto_penalty))
        isempty(_auto_penalty_names(get(kw, :penalty, nothing), how)) || return f(dm, chain, args...; kw...)
    end
    start = NamedTuple(k => v for (k, v) in Base.pairs(kw) if k in _START_KWARGS)
    return _run_stages(fit_model, dm, chain, args, Base.structdiff(kw, NamedTuple{_START_KWARGS}), start)
end

# Functions for one method.
for (f, name) in ((:_fit_model, "fit_method"), (:evaluate_objective, "evaluate_objective"))
    msg = "$(name) takes one method. A chain of methods is fitted with fit_model."
    @eval $f(::DataModel, ::_MethodChain, args...; kwargs...) = throw(ArgumentError($msg))
end
MiniBatch(::_MethodChain; kwargs...) = throw(
    ArgumentError("MiniBatch takes one method. Wrap the stages of a chain one by one, e.g. (MiniBatch(SAEM(); schedule = 8), Laplace()).")
)
