export MAP
export MAPResult

using Optimization
using OptimizationOptimJL
using SciMLBase
using ComponentArrays
using Random
using LineSearches

"""
    MAP(; optimizer, optim_kwargs, adtype, lb, ub, ignore_model_bounds,
    precondition) <: FittingMethod

Maximum A Posteriori estimation for models without random effects.
Requires prior distributions on at least one free fixed effect.

# Keyword Arguments
- `optimizer`: Optimization.jl-compatible optimizer. Defaults to `LBFGS` with backtracking
  line search. For mini-batching wrap the method in [`MiniBatch`](@ref).
- `optim_kwargs::NamedTuple = NamedTuple()`: keyword arguments forwarded to `Optimization.solve`
  (e.g. `maxiters`, `reltol`). With finite bounds (declared or `lb`/`ub`) Optimization.jl
  wraps an Optim.jl optimizer in `Optim.Fminbox`; `maxiters` then limits the outer barrier
  rounds, not the inner iterations, and `reltol` and `abstol` act on the inner run of each round. The finite support of a
  univariate prior on a scalar parameter, and of each univariate element prior of a
  `RealVector` (a vector of univariate distributions or a product distribution), counts as
  such a bound, so a posterior mode on the edge of the prior support is found. This holds
  also with `ignore_model_bounds = true`, including the `Uniform(lower, upper)` prior implied
  by declared bounds, so `Newton`-type optimizers stay rejected for such parameters.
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
  model-declared bounds.
- `ub`: upper bounds on the transformed parameter scale, or `nothing`.
- `ignore_model_bounds::Bool = false`: when `true`, ignore bounds declared in
  `@fixedEffects` (explicit `lb`/`ub` still apply).
- `precondition::Bool = true`: optimize the scaled offset `z` with
  `θ_transformed = θ0 + s .* z`, so every fit starts at `z = 0` and no coordinate can be
  frozen by an unlucky starting value. `s` is 1 for any coordinate already in log/logit
  space and `max(abs(θ0), 1)` for a genuinely natural-scale `:identity` coordinate. Set
  `false` to optimize the transformed vector directly. Note that with preconditioning on, the
  optimizer object behind [`get_raw`](@ref) works in `z`; [`get_params`](@ref) always returns
  the usual scales.

Under [`MiniBatch`](@ref) the log-prior is a global term applied once per objective
evaluation and is never scaled.
"""
struct MAP{O, K, A, L, U, US} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    lb::L
    ub::U
    ignore_model_bounds::Bool
    precondition::Bool
    update_schedule::US
end

_update_schedule(m::MAP) = m.update_schedule

function MAP(;
        optimizer = nothing,
        optim_kwargs = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        lb = nothing,
        ub = nothing,
        ignore_model_bounds = false,
        precondition = true
    )
    optimizer = _resolve_outer_optimizer(optimizer)
    return MAP(
        optimizer, _optim_kwargs_nt("MAP", optim_kwargs), _normalize_adtype(adtype), lb, ub,
        ignore_model_bounds, precondition, :all
    )
end

# MAPResult is a StandardOptimizationResult{:map} alias + constructor (see common.jl).

struct _MAPTerm{F}
    fe::F
end

@inline function (m::_MAPTerm)(θu)
    lp = logprior(m.fe, θu)
    return -lp
end

function _fit_model(
        dm::DataModel, method::MAP, args...;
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
    fe = get_fixed(get_model(dm))
    has_prior = _has_fixed_priors(fe, constants)
    has_prior ||
        error("MAP requires priors on free fixed effects. Define priors in @fixedEffects (e.g., RealNumber(...; prior=Normal(...))), drop the prior-carrying parameters from `constants`, or use MLE instead.")

    _map_only_bound_priors(fe, constants) &&
        @warn "MAP: no free fixed effect has an explicit prior. The Uniform(lower, upper) priors implied by finite bounds only add a constant, so MAP returns the MLE estimates with the objective shifted by that constant. Declare priors with `prior = ...` or use MLE."
    _warn_unbounded_prior_at_bounds(fe; ignore_model_bounds = method.ignore_model_bounds)
    add_term = _combine_add_terms(_MAPTerm(fe), extra_objective)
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
        add_term = add_term,
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model,
        fit_args = args,
        fit_kwargs = fit_kwargs,
        twin = _float32_twin
    )
end

# SAEMMAP / MCEMMAP: validate the priors as MAP does; returns the MAP term (natural scale, no
# Jacobian) that the EM M-step objective adds once per evaluation.
function _em_map_term(label::String, fe, constants::NamedTuple)
    base = chop(label; tail = 3)
    _has_fixed_priors(fe, constants) ||
        error("$(label) requires priors on free fixed effects. Define priors in @fixedEffects (e.g., RealNumber(...; prior=Normal(...))), drop the prior-carrying parameters from `constants`, or use $(base) instead.")
    _map_only_bound_priors(fe, constants) &&
        @warn "$(label): no free fixed effect has an explicit prior. The Uniform(lower, upper) priors implied by finite bounds only add a constant, so $(label) returns the $(base) estimate. Declare priors with `prior = ...` or use $(base)."
    _warn_unbounded_prior_at_bounds(fe)
    return _MAPTerm(_em_priors(fe, constants))
end

# The priors of `_em_prior_names` only: the implied Uniform of a closed-form parameter that is
# clamped to its bound is -Inf after the log/exp round trip and would freeze the numeric M-step.
_em_priors(fe, constants) = NamedTuple{Tuple(_em_prior_names(fe, constants))}(get_priors(fe))

# Free fixed effects with a prior: they leave the closed-form M-step blocks (the prior term is
# separable, so the other parameters keep them, as for `penalty`).
# Uniform priors implied by the bounds only add a constant and leave them where they are.
function _em_prior_names(fe, constants::NamedTuple)
    priors = get_priors(fe)
    lo, hi = get_bounds_untransformed(fe)
    keep(k, p) = !(p isa Priorless) && !haskey(constants, k) &&
        !(hasproperty(lo, k) && _is_bound_uniform(p, getproperty(lo, k), getproperty(hi, k)))
    return Symbol[k for k in keys(priors) if keep(k, getfield(priors, k))]
end

# The MAP variant of an EM method with the same fields (SAEMMAP from SAEM, MCEMMAP from MCEM).
_as_map_method(::Type{M}, m) where {M} = M(map(f -> getfield(m, f), fieldnames(typeof(m)))...)

# Fit notes of a prior-aware EM fit record the log-prior at the estimate, inside its bounds (see
# `_em_priors`).
_em_map_notes(method, fe, θu, notes) = _is_em_map(method) ?
    merge(
        notes, (;
            fixed_effect_priors = true,
            log_prior = Float64(logprior(fe, clamp.(θu, get_bounds_untransformed(fe)...))),
        )
    ) : notes
_is_em_map(::Any) = false

# Entry check where only the plain EM types are supported.
_em_no_map(m, where::String, plain::String) = _is_em_map(m) &&
    throw(ArgumentError("$(where) supports only $(plain); the prior-aware $(nameof(typeof(m))) is not supported there."))

# Priors of the free fixed effects are all the Uniform(lower, upper) defaults that finite
# bounds imply (#468). ponytail: matched by value, so an explicit Uniform equal to the
# bounds also counts; a flag on the parameter would separate them.
function _map_only_bound_priors(fe, constants::NamedTuple)
    priors = get_priors(fe)
    lo_all, hi_all = get_bounds_untransformed(fe)
    any_prior = false
    for k in keys(priors)
        k in keys(constants) && continue
        p = getfield(priors, k)
        p isa Priorless && continue
        hasproperty(lo_all, k) || return false
        _is_bound_uniform(p, getproperty(lo_all, k), getproperty(hi_all, k)) || return false
        any_prior = true
    end
    return any_prior
end

_is_bound_uniform(p::Uniform, lo::Real, hi::Real) = p.a == lo && p.b == hi
function _is_bound_uniform(p::MultivariateDistribution, lo::AbstractVector, hi::AbstractVector)
    ds = hasfield(typeof(p), :v) ? p.v : hasfield(typeof(p), :dists) ? p.dists : nothing
    (ds === nothing || length(ds) != length(lo)) && return false
    return all(d isa Flat || _is_bound_uniform(d, l, h) for (d, l, h) in zip(ds, lo, hi))
end
_is_bound_uniform(p, lo, hi) = false
