using Random

function _mcmc_refit_method(
        method::Union{Nothing, MCMC},
        sampler,
        turing_kwargs::NamedTuple,
        adtype
    )
    method !== nothing && return method
    return MCMC(; sampler = sampler, turing_kwargs = turing_kwargs, adtype = adtype)
end

function _mcmc_refit_constants(
        fe::FixedEffects,
        θ_hat_u::ComponentArray,
        constants_user::NamedTuple,
        free_names::Vector{Symbol}
    )
    params = get_params(fe)
    pairs = Pair{Symbol, Any}[]
    for name in keys(constants_user)
        push!(pairs, name => getfield(constants_user, name))
    end
    user_set = Set(keys(constants_user))
    for name in free_names
        getfield(params, name).calculate_se && continue
        name in user_set && continue
        push!(pairs, name => getproperty(θ_hat_u, name))
    end
    return NamedTuple(pairs)
end

function _validate_mcmc_refit_priors(fe::FixedEffects, sampled_fixed_names::Vector{Symbol})
    isempty(sampled_fixed_names) && return
    priors = get_priors(fe)
    for name in sampled_fixed_names
        hasproperty(priors, name) ||
            error("mcmc_refit requires priors on sampled fixed effects. Missing prior for $(name).")
        getfield(priors, name) isa Priorless &&
            error("mcmc_refit requires priors on sampled fixed effects. Priorless for $(name). Add priors or set calculate_se=false/constant for this parameter.")
    end
    return
end

# The refit starts at the source estimate. Fail with a message about that estimate
# instead of the start checks of `fit_model` (which name a keyword the caller never passed).
function _check_mcmc_refit_start(
        dm::DataModel, θ_hat_u, sampled_fixed_names::Vector{Symbol}
    )
    hint = "Pass a valid start with `mcmc_fit_kwargs = (theta_0_untransformed = ...,)`."
    priors = get_priors(get_fixed(get_model(dm)))
    for n in sampled_fixed_names
        pr = getfield(priors, n)
        v = getproperty(θ_hat_u, n)
        d = _mcmc_sampling_dist(pr)
        sv = _mcmc_sampling_value(pr, v)
        # An estimate on the support edge links to an infinite value.
        on_edge = d isa ContinuousUnivariateDistribution && sv isa Real &&
            !(minimum(d) < sv < maximum(d))
        # Matrix-variate priors may lack an `insupport` method for the stored layout; skip them.
        ok = try
            insupport(d, sv)
        catch err
            err isa MethodError ? true : rethrow()
        end
        (ok && !on_edge) ||
            throw(
            ArgumentError(
                "mcmc_refit starts the chain at the estimate of the source fit, " *
                    "$(n) = $(v), which lies outside the support of its prior $(pr) " *
                    "(or on its edge). $(hint)"
            )
        )
    end
    try
        _validate_theta_0(dm, θ_hat_u; constant = setdiff(get_names(get_fixed(get_model(dm))), sampled_fixed_names))
    catch err
        err isa ErrorException || err isa ArgumentError || rethrow()
        throw(
            ArgumentError(
                "mcmc_refit starts the chain at the estimate of the source fit, " *
                    "which is not a valid start: $(err.msg) $(hint)"
            )
        )
    end
    return nothing
end

# The refit samples the prior and does not see the box the source fit searched
# (`fit_bounds`, #507). Warn, as for declared bounds (#495), on the sides that `lb`/`ub`
# or `ignore_model_bounds` changed and beyond which the prior has mass (#562).
function _warn_mcmc_refit_fit_bounds(fe::FixedEffects, fit_bounds, names)
    fit_bounds === nothing && return nothing
    lower_t, upper_t = get_bounds_transformed(fe)
    priors = get_priors(fe)
    for spec in get_transforms(fe).forward.specs
        n, k = spec.name, spec.kind
        n in names || continue
        (k === :identity || k === :log || k === :elementwise || _is_logit_scale(k)) || continue
        haskey(priors, n) || continue
        pr = getfield(priors, n)
        pr isa Priorless && continue
        lo_t, hi_t = getproperty(fit_bounds.lb, n), getproperty(fit_bounds.ub, n)
        kinds = k === :elementwise ? spec.mask : Ref(k)
        # Unchanged sides are the declared ones, which the refit already warns about;
        # an infinite side is no box (the scale domain has its own warning).
        lo = ifelse.((lo_t .== getproperty(lower_t, n)) .| isinf.(lo_t), -Inf, _scalar_inverse.(kinds, lo_t))
        hi = ifelse.((hi_t .== getproperty(upper_t, n)) .| isinf.(hi_t), Inf, _scalar_inverse.(kinds, hi_t))
        (any(isfinite, lo) || any(isfinite, hi)) || continue
        _prior_exceeds_bounds(pr, lo, hi) &&
            @warn "mcmc_refit ignores the bounds of $(n) used by the source fit (lower = $(lo), upper = $(hi)): sampling uses its prior, whose support extends beyond them, so the interval can leave the fitted domain. Use a prior restricted to the bounds, e.g. truncated(prior, lower, upper)."
    end
    return nothing
end

# The source fit's box by name on the transformed scale. Methods that do not store
# `fit_bounds` are resolved from their `lb`/`ub` as the profile does.
function _mcmc_refit_source_bounds(res::FitResult, fe::FixedEffects, free_names)
    fb = _fit_kw(res, :fit_bounds, nothing)
    fb === nothing || return fb
    lower_t, upper_t = get_bounds_transformed(fe)
    names = collect(free_names)
    lb, ub = _profile_effective_bounds(
        fe, get_method(res), names,
        _coords_on_transformed_layout(fe, lower_t, names; natural = false),
        _coords_on_transformed_layout(fe, upper_t, names; natural = false);
        fit_constants = _fit_kw(res, :constants, NamedTuple())
    )
    ax = getaxes(_ca_subset(lower_t, names))
    return (; lb = ComponentArray(lb, ax), ub = ComponentArray(ub, ax))
end

function _compute_uq_mcmc_refit(
        res::FitResult;
        level::Float64,
        constants::Union{Nothing, NamedTuple},
        constants_re::Union{Nothing, NamedTuple},
        penalty::Union{Nothing, NamedTuple},
        ode_args::Union{Nothing, Tuple},
        ode_kwargs::Union{Nothing, NamedTuple},
        serialization::Union{Nothing, SciMLBase.EnsembleAlgorithm},
        mcmc_warmup::Union{Nothing, Int},
        mcmc_draws::Union{Nothing, Int},
        mcmc_method::Union{Nothing, MCMC},
        mcmc_sampler,
        mcmc_turing_kwargs::NamedTuple,
        mcmc_adtype,
        mcmc_fit_kwargs::NamedTuple,
        rng::AbstractRNG
    )
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; pass store_data_model=true when fitting, or pass the DataModel to compute_uq via its `dm` keyword.")
    src_method = get_method(res)
    src_method isa MCMC &&
        error("mcmc_refit is intended for non-MCMC fits. Use method=:chain for MCMC results.")

    constants_user = _resolve_fit_kw(res, constants, :constants, NamedTuple())
    constants_re_use = _resolve_fit_kw(res, constants_re, :constants_re, NamedTuple())
    ode_args_use = _resolve_fit_kw(res, ode_args, :ode_args, ())
    ode_kwargs_use = _resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple())
    serialization_use = _resolve_fit_kw(
        res, serialization, :serialization, EnsembleSerial()
    )

    fe = get_fixed(get_model(dm))
    free_names = _free_fixed_names(fe, constants_user)
    θ_hat_u = get_params(res; scale = :untransformed)
    constants_all = _mcmc_refit_constants(fe, θ_hat_u, constants_user, free_names)
    sampled_fixed_names = [n for n in free_names if !(n in keys(constants_all))]
    _validate_mcmc_refit_priors(fe, sampled_fixed_names)
    haskey(mcmc_fit_kwargs, :theta_0_untransformed) ||
        _check_mcmc_refit_start(dm, θ_hat_u, sampled_fixed_names)
    _warn_mcmc_refit_fit_bounds(fe, _mcmc_refit_source_bounds(res, fe, free_names), sampled_fixed_names)

    if isempty(sampled_fixed_names) && isempty(get_re_names(get_random(get_model(dm))))
        error("mcmc_refit requires at least one sampled parameter. With current constants/calculate_se settings there are no sampled fixed or random effects.")
    end

    method_refit = _mcmc_refit_method(
        mcmc_method, mcmc_sampler, mcmc_turing_kwargs, mcmc_adtype
    )
    # Carry the fitted objective's `extra_objective` and penalty into the refit; without
    # them the posterior targets a different model than the point estimate did (#331,
    # #486). MCMC rejects `penalty`, so it enters as an extra objective term.
    penalty_use = _resolve_fit_kw(res, penalty, :penalty, NamedTuple())
    extra_use = _fit_kw(res, :extra_objective, nothing)
    isempty(keys(penalty_use)) ||
        (extra_use = _combine_add_terms(θu -> _penalty_value(θu, penalty_use), extra_use))
    base_fitkw = (
        constants = constants_all,
        constants_re = constants_re_use,
        ode_args = ode_args_use,
        ode_kwargs = ode_kwargs_use,
        serialization = serialization_use,
        rng = rng,
        theta_0_untransformed = θ_hat_u,
        store_data_model = true,
    )
    extra_use === nothing ||
        (base_fitkw = merge(base_fitkw, (extra_objective = extra_use,)))
    fitkw = merge(base_fitkw, mcmc_fit_kwargs)
    refit_res = fit_model(dm, method_refit; fitkw...)

    uq_chain = _compute_uq_chain(
        refit_res;
        level = level,
        constants = constants_all,
        mcmc_warmup = mcmc_warmup,
        mcmc_draws = mcmc_draws,
        default_draws = 2000,
        rng = rng
    )

    diag = merge(
        uq_chain.diagnostics,
        (;
            refit_source_method = _method_symbol(src_method),
            refit_sampler = method_refit.sampler,
            refit_turing_kwargs = method_refit.turing_kwargs,
            sampled_fixed_names = sampled_fixed_names,
            constants_used = collect(keys(constants_all)),
        )
    )

    return UQResult(
        :mcmc_refit,
        _method_symbol(src_method),
        uq_chain.parameter_names,
        uq_chain.parameter_names_natural,
        uq_chain.estimates_transformed,
        uq_chain.estimates_natural,
        uq_chain.intervals_transformed,
        uq_chain.intervals_natural,
        uq_chain.vcov_transformed,
        uq_chain.vcov_natural,
        uq_chain.draws_transformed,
        uq_chain.draws_natural,
        diag
    )
end
