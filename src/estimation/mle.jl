export MLE
export FrequentistResult
export default_bounds_from_start

using Optimization
using OptimizationOptimJL
using SciMLBase
using ComponentArrays
using Random
using LineSearches

"""
    MLE(; optimizer, optim_kwargs, adtype, lb, ub, ignore_model_bounds,
    precondition) <: FittingMethod

Maximum Likelihood Estimation for models without random effects.

# Keyword Arguments
- `optimizer`: Optimization.jl-compatible optimizer. Defaults to `LBFGS` with backtracking
  line search. For mini-batching wrap the method in [`MiniBatch`](@ref).
- `optim_kwargs::NamedTuple = NamedTuple()`: keyword arguments forwarded to `Optimization.solve`
  (e.g. `maxiters`, `reltol`). With finite bounds (declared or `lb`/`ub`) Optimization.jl
  wraps an Optim.jl optimizer in `Optim.Fminbox`; `maxiters` then limits the outer barrier
  rounds, not the inner iterations, and `reltol` and `abstol` act on the inner run of each round.
- `adtype`: automatic-differentiation backend. Defaults to `AutoForwardDiff()`. With
  Enzyme loaded, `AutoEnzyme()` works (runtime activity is switched on for you), except
  for an estimated parameter of an Archimedean copula (for example `ClaytonCopula`,
  `FrankCopula`, `GumbelCopula` or `JoeCopula`): Enzyme cannot differentiate the Copulas.jl
  constructor, so such models need the default ForwardDiff backend. A hidden Markov outcome that
  starts in a later row stops with an Enzyme error, too, unless
  `Enzyme.API.strictAliasing!(false)` is set. Any
  `adtype` other than ForwardDiff or FiniteDiff evaluates the objective serially, whatever
  `serialization` is.
- `lb`: lower bounds on the transformed parameter scale, or `nothing` to use the
  model-declared bounds. A `NamedTuple` or `ComponentArray` may name a subset of the free
  parameters; the others keep their declared bounds (none under
  `ignore_model_bounds = true`). Equal lower and upper bounds are
  rejected; fix such a parameter with `constants`.
- `ub`: upper bounds on the transformed parameter scale, or `nothing`.
- `ignore_model_bounds::Bool = false`: if `true`, ignore the bounds declared in
  `@fixedEffects` (explicit `lb`/`ub` still apply).
- `precondition::Bool = true`: optimize the scaled offset `z` with
  `θ_transformed = θ0 + s .* z`, so every fit starts at `z = 0` and no coordinate can be
  frozen by an unlucky starting value. `s` is 1 for any coordinate already in log/logit
  space and `max(abs(θ0), 1)` for a genuinely natural-scale `:identity` coordinate. Set
  `false` to optimize the transformed vector directly. Note that with preconditioning on, the
  optimizer object behind [`get_raw`](@ref) works in `z`; [`get_params`](@ref) always returns
  the usual scales.
"""
struct MLE{O, K, A, L, U, US} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    lb::L
    ub::U
    ignore_model_bounds::Bool
    precondition::Bool
    update_schedule::US
end

_update_schedule(m::MLE) = m.update_schedule

function MLE(;
        optimizer = nothing,
        optim_kwargs = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        lb = nothing,
        ub = nothing,
        ignore_model_bounds = false,
        precondition = true
    )
    optimizer = _resolve_outer_optimizer(optimizer)
    return MLE(
        optimizer, _optim_kwargs_nt("MLE", optim_kwargs), _normalize_adtype(adtype), lb, ub,
        ignore_model_bounds, precondition, :all
    )
end

# FrequentistResult is a StandardOptimizationResult{:frequentist} alias + constructor (see common.jl).

struct _NoOpTerm end
@inline (_::_NoOpTerm)(θ) = zero(_acc_real(eltype(θ)))

# Combine a method's internal objective term (e.g. the MAP log-prior, or the
# MLE no-op) with an optional user-supplied `extra_objective(θu)` term. Both are
# functions of the natural-scale parameters θu and are summed into the objective.
# When no extra term is supplied the base term is returned unchanged, so the
# default path is a genuine no-op (identical results to before).
struct _SumTerms{A, B}
    a::A
    b::B
end
@inline (s::_SumTerms)(θ) = s.a(θ) + s.b(θ)
_combine_add_terms(base, ::Nothing) = base
_combine_add_terms(base, extra) = _SumTerms(base, extra)

# For `_check_add_term_at_start`: name the non-finite part, the user's `extra_objective`
# or the method's own term (the log-prior for MAP/PooledMap).
function _nonfinite_add_term_reason(t::_SumTerms, θ, add0)
    b0 = t.b(θ)
    isfinite(b0) || return "extra_objective returned $(b0) at the starting values"
    return _nonfinite_add_term_reason(t.a, θ, t.a(θ))
end
function _nonfinite_add_term_reason(t, θ, add0)
    isnan(add0) && return "the method's objective term (the prior, for MAP) is NaN at the starting values"
    return add0 == Inf ?
        "the starting values have zero prior density (outside the prior support)" :
        "the prior density is unbounded at the starting values (improper mode)"
end

# Precondition shared by every fixed-effects-only route (MLE/MAP fits and their primitives).
function _require_no_random_effects(dm::DataModel)
    isempty(get_re_names(get_random(get_model(dm)))) ||
        error("This method is only valid for models without random effects. Use Laplace, SAEM, or MCMC for random-effects models.")
    return nothing
end

# Enzyme cannot differentiate task creation (`_greedy_foreach`), so an `adtype` other than
# ForwardDiff or finite differences evaluates the objective serially (#432).
_ad_serialization(adtype, serialization) =
    nameof(typeof(adtype)) in (:AutoForwardDiff, :AutoFiniteDiff) ? serialization :
    EnsembleSerial()

# Bare `AutoEnzyme()` gets runtime activity (and `Duplicated` where the objective captures
# mutable caches); the conversion lives in NoLimitsEnzymeCoreExt (#432).
function _normalize_adtype(adtype; duplicated::Bool = false)
    adtype isa SciMLBase.AbstractADType || throw(
        ArgumentError(
            "adtype must be an ADTypes backend such as Optimization.AutoForwardDiff(); got $(repr(adtype))."
        )
    )
    return adtype
end
function _normalize_adtype(adtype::Optimization.AutoEnzyme; duplicated::Bool = false)
    _require_ext(:NoLimitsEnzymeCoreExt, :Enzyme, "`adtype = AutoEnzyme()`")
    return _normalize_enzyme_adtype(adtype, duplicated)
end
function _normalize_enzyme_adtype end

# EnzymeCore (the NoLimitsEnzymeCoreExt trigger) is loaded by other dependencies; the gradient
# needs DifferentiationInterface's Enzyme backend, which only Enzyme itself loads (#548).
# Checked where a fit first differentiates with `adtype`, so a method may be built before
# `using Enzyme`.
_require_enzyme_backend(adtype) = nothing
_require_enzyme_backend(::Optimization.AutoEnzyme) = _require_ext(
    :DifferentiationInterfaceEnzymeExt, :Enzyme, "`adtype = AutoEnzyme()`";
    mod = Optimization.OptimizationBase.DifferentiationInterface
)

function _fit_no_re(
        dm::DataModel, method;
        constants::NamedTuple,
        penalty::NamedTuple,
        ode_args::Tuple,
        ode_kwargs::NamedTuple,
        serialization::SciMLBase.EnsembleAlgorithm,
        add_term,
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true,
        fit_args::Tuple = (),
        fit_kwargs::NamedTuple = NamedTuple(),
        twin = nothing
    )
    _require_no_random_effects(dm)
    serialization = _ad_serialization(method.adtype, serialization)
    # the stacked table (#406) is type-unstable bookkeeping that Enzyme cannot analyse; it is
    # differentiated outside Enzyme (`_xsplit_fg!`)
    xtab = nameof(typeof(method.adtype)) in (:AutoForwardDiff, :AutoFiniteDiff)

    fe = get_fixed(get_model(dm))
    fixed_names = get_names(fe)
    isempty(fixed_names) && error("This method requires at least one fixed effect.")
    fixed_set = Set(fixed_names)
    _validate_constant_names(fixed_set, constants)
    all(name in keys(constants) for name in fixed_names) &&
        error("This method requires at least one free fixed effect. Remove constants or specify a fixed effect or random effect.")
    layout = free_parameter_layout(
        fe; constants = constants,
        theta0_untransformed = theta_0_untransformed
    )
    _check_add_term_at_start(add_term, layout.inv_transform(layout.θ_const_t))
    free_names = layout.free_names
    inv_transform = layout.inv_transform
    θ_const_t_vec = layout.θ_const_t_vec
    free_idx = layout.free_idx
    axs_full = layout.axs_full
    θ0_free_t = layout.θ0_free_t
    cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true, _twin = twin
    )
    # The optimizer works on the preconditioned offset z. No explicit gradient is supplied here,
    # so `adtype` differentiates through the affine map and applies the chain rule itself.
    θ0_pc, s_pc, _θt_from_z, _z_from_θt = _precondition_maps(
        get_model(dm), free_names, θ0_free_t, layout.axs, _precondition_on(method)
    )
    mb = _minibatch_state(_update_schedule(method), length(get_individuals(dm)), rng)
    # Cleared before the final full-data re-evaluation of the objective.
    mb_ref = Ref{Union{Nothing, typeof(mb)}}(mb)
    function obj(z, p)
        θt_full = _merge_free_into_full(θ_const_t_vec, free_idx, θ0_pc, s_pc, z, axs_full)
        T = eltype(θt_full)
        infT = convert(T, Inf)
        θu = inv_transform(θt_full)
        add = add_term(θu)
        isinf(add) && return infT
        st = _minibatch_current!(mb_ref[])
        ll = if st === nothing
            _loglikelihood_indices(
                dm, θu, ComponentArray(), Base.OneTo(length(get_individuals(dm)));
                cache = cache, serialization = serialization, xtab = xtab, stab = _split_tab(p)
            )
        else
            st.scale * _loglikelihood_indices(
                dm, θu, ComponentArray(), st.selected;
                cache = cache, serialization = serialization, xtab = xtab, stab = _split_tab(p)
            )
        end
        ll == -Inf && return infT
        return -ll + _penalty_value(θu, penalty) + add
    end

    _require_enzyme_backend(method.adtype)
    θu_of(z) = inv_transform(_merge_free_into_full(θ_const_t_vec, free_idx, θ0_pc, s_pc, z, axs_full))
    split_inds() = (st = _minibatch_current!(mb_ref[]); st === nothing ? eachindex(get_individuals(dm)) : st.selected)
    optf = _xsplit_optf(
        obj, method.adtype,
        _xsplit_setup(θu_of, dm, cache, split_inds, method.adtype, length(θ0_free_t));
        hess_prototype = _hess_prototype(method.optimizer)
    )
    lb, ub, use_bounds, θ0_init = _resolve_optim_bounds(
        fe, free_names, θ0_free_t, method.optimizer, method.lb, method.ub, constants;
        ignore_model_bounds = method.ignore_model_bounds, method_label = string(nameof(typeof(method))),
        prior_support = method isa MAP
    )
    fit_bounds = _fit_bounds_by_name(fe, free_names, lb, ub, use_bounds, method.ignore_model_bounds)
    z0 = _z_from_θt(θ0_init)
    lb_z = _z_from_θt(lb)
    ub_z = _z_from_θt(ub)
    # Optimisers.jl rules take no box, so bounds become a projection inside the rule.
    opt_use, use_bounds = _bounded_optimizer(method.optimizer, use_bounds, lb_z, ub_z)
    _probe_forwarddiff_objective(obj, method.adtype, z0, method)
    prob = use_bounds ? OptimizationProblem(optf, z0; lb = lb_z, ub = ub_z) :
        OptimizationProblem(optf, z0)
    kw = _minibatch_solve_kwargs(method.optim_kwargs, opt_use, mb, Returns(nothing))
    sol = Optimization.solve(prob, opt_use; kw...)

    fitted = resolve_fitted_parameters(layout, _θt_from_z(sol.u))
    # The optimizer's objective is a minibatch estimate; report the full-data value.
    final_obj = sol.objective
    if mb !== nothing
        mb_ref[] = nothing
        final_obj = obj(sol.u, nothing)
    end
    isfinite(final_obj) ||
        _warn_nonfinite_fit(dm, fitted.untransformed, string(nameof(typeof(method))))
    niter = hasproperty(sol, :stats) && hasproperty(sol.stats, :iterations) ?
        sol.stats.iterations : missing
    obj_z(z) = obj(z, nothing)
    converged = _postfit_converged(
        sol.retcode == SciMLBase.ReturnCode.Success, string(nameof(typeof(method))), dm,
        opt_use; niter = niter, f = mb === nothing ? obj_z : nothing,
        g = z -> _objective_gradient(obj, z), z = sol.u,
        lb = use_bounds ? lb_z : nothing, ub = use_bounds ? ub_z : nothing,
        θt_start = θ0_free_t, θt_hat = fitted.transformed
    )
    summary = FitSummary(final_obj, converged, fitted, NamedTuple())
    diagnostics = FitDiagnostics(
        (;), (optimizer = method.optimizer,), (retcode = sol.retcode,), NamedTuple()
    )
    raw = hasproperty(sol, :original) ? sol.original : sol
    result = FrequentistResult(sol, final_obj, niter, raw, NamedTuple())
    return FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, fit_args, merge(fit_kwargs, (; fit_bounds = fit_bounds))
    )
end

"""
    default_bounds_from_start(dm::DataModel; margin=1.0) -> (lower, upper)

Generate symmetric box bounds on the transformed parameter scale centered at the
initial parameter values, with half-width `margin`.

Useful for passing to `MLE(lb=lower, ub=upper)` when the model-declared bounds are
too wide or absent.

# Keyword Arguments
- `margin::Real = 1.0`: half-width of the symmetric box on the transformed scale.
"""
function default_bounds_from_start(dm::DataModel; margin::Real = 1.0)
    (isfinite(margin) && margin >= 0) ||
        error("default_bounds_from_start: margin must be finite and non-negative; got $(margin).")
    θ = get_θ0_transformed(get_fixed(get_model(dm)))
    lower = deepcopy(θ)
    upper = deepcopy(θ)
    lower .= θ .- margin
    upper .= θ .+ margin
    return (lower, upper)
end

function apply_constants!(θ, constants::NamedTuple)
    for name in keys(constants)
        val = getfield(constants, name)
        setproperty!(θ, name, val)
    end
    return θ
end
const _apply_constants! = apply_constants!

function penalty_value(θ, penalty::NamedTuple)
    acc = zero(_acc_real(eltype(θ)))
    isempty(keys(penalty)) && return acc
    for name in keys(penalty)
        w = getfield(penalty, name)
        v = getproperty(θ, name)
        if v isa Number
            acc += w * v * v
        else
            acc += sum(w .* (v .* v))
        end
    end
    return acc
end
const _penalty_value = penalty_value

function _fit_model(
        dm::DataModel, method::MLE, args...;
        constants::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true,
        _float32_twin = nothing
    )
    fit_kwargs = (
        constants = constants,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model,
        extra_objective = extra_objective,
    )
    return _fit_no_re(
        dm, method;
        constants = constants,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        add_term = _combine_add_terms(_NoOpTerm(), extra_objective),
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model,
        fit_args = args,
        fit_kwargs = fit_kwargs,
        twin = _float32_twin
    )
end
