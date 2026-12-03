using Distributions
using Random

# The profiler itself and one profile solve, implemented in NoLimitsLikelihoodProfilerExt.
# `_profile_run` returns `(; left, right, left_status, right_status, left_fevals,
# right_fevals, left_pars, right_pars)` so the surrounding bookkeeping stays free of LikelihoodProfiler types.
function _profile_profiler end
function _profile_run end

_warn_removed_profile_kw(::Symbol, ::Nothing) = nothing
function _warn_removed_profile_kw(name::Symbol, value)
    @warn "`$(name) = $(value)` is ignored and deprecated. It was a CICO scan tolerance of the LikelihoodProfiler 0.x backend and has no equivalent in the 1.x profiler; nothing is substituted for it. Drop the keyword; use `profile_scan_width`, `profile_max_iter` and `profile_ftol_abs` to control the profile search."
    return nothing
end

@inline function _profile_scan_bounds(x0::Float64, lb::Float64, ub::Float64, width::Float64)
    width > 0 || error("profile_scan_width must be positive.")
    left = isfinite(lb) ? lb : x0 - width
    right = isfinite(ub) ? ub : x0 + width
    left = max(left, x0 - width)
    right = min(right, x0 + width)

    # Keep bounds strictly enclosing x0 for LikelihoodProfiler checks. The inward push
    # never crosses x0 itself: an estimate closer to a bound than the default ϵ is still
    # strictly interior and remains profilable (#341).
    ϵ = max(1.0e-8, abs(x0) * 1.0e-8)
    isfinite(lb) && x0 > lb && (ϵ = min(ϵ, (x0 - lb) / 2))
    isfinite(ub) && x0 < ub && (ϵ = min(ϵ, (ub - x0) / 2))
    if !(left < x0)
        left = x0 - 10 * ϵ
    end
    if !(x0 < right)
        right = x0 + 10 * ϵ
    end

    if isfinite(lb)
        left = max(left, lb + ϵ)
    end
    if isfinite(ub)
        right = min(right, ub - ϵ)
    end
    # An estimate on its bound: that branch is empty and the bound is its endpoint (#461).
    isfinite(lb) && x0 <= lb && (left = x0)
    isfinite(ub) && x0 >= ub && (right = x0)
    left <= x0 <= right && left < right ||
        error("Unable to construct profile scan bounds around parameter estimate $(x0): its box [$(lb), $(ub)] leaves no room on either side. Relax the bounds or exclude this coordinate from profile UQ.")
    return (left, right)
end

# Conditional standard error 1/sqrt(∂²f/∂x_j²) of coordinate j. The probe step shrinks to
# that scale, so it stays local for parameters of any magnitude (#462). `nothing` for flat
# or noise-level curvature.
function _profile_coord_scale(obj, x0::Vector{Float64}, j::Int, f0::Float64)
    h = 1.0e-3 * max(abs(x0[j]), 1.0)
    s = nothing
    for _ in 1:10
        xp = copy(x0)
        xm = copy(x0)
        xp[j] += h
        xm[j] -= h
        d2 = obj(xp) - 2 * f0 + obj(xm)
        if !isfinite(d2)
            h /= 10
            continue
        end
        d2 > 1.0e-8 * max(abs(f0), 1.0) || return s
        s = h / sqrt(d2)
        h <= 0.2 * s && return s
        # damped: the first finite probe of a steep objective overstates the curvature
        h = max(0.1 * s, h / 100)
    end
    return s
end

# Fit-time `lb`/`ub` overrides and `ignore_model_bounds` are part of the estimator's
# contract, so the profile must scan the domain the estimate came from, not the declared
# model box (#340). Methods without those options keep the model bounds.
function _profile_effective_bounds(method, free_names, lb_full, ub_full)
    (hasproperty(method, :lb) && hasproperty(method, :ub)) || return (lb_full, ub_full)
    n = length(lb_full)
    ignore = hasproperty(method, :ignore_model_bounds) && method.ignore_model_bounds
    fb_lo = ignore ? fill(-Inf, n) : lb_full
    fb_hi = ignore ? fill(Inf, n) : ub_full
    resolve = function (bound, fallback)
        bound === nothing && return fallback
        bound isa Number && return fill(Float64(bound), n)
        b = bound isa NamedTuple ? ComponentArray(bound) : bound
        v = b isa ComponentArray ? collect(_ca_subset(b, free_names)) : collect(bound)
        return length(v) == n ? Float64.(v) : fallback
    end
    return (resolve(method.lb, fb_lo), resolve(method.ub, fb_hi))
end

function _build_uq_obj_no_re(
        res::FitResult,
        constants_use::NamedTuple,
        penalty_use::NamedTuple,
        ode_args_use::Tuple,
        ode_kwargs_use::NamedTuple,
        serialization_use::SciMLBase.EnsembleAlgorithm
    )
    dm = get_data_model(res)
    method = get_method(res)
    fe = get_fixed(get_model(dm))
    free_names = _free_fixed_names(fe, constants_use)
    θ_hat_u = get_params(res; scale = :untransformed)
    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ_hat_t = transform(θ_hat_u)

    θ_const_u = deepcopy(θ_hat_u)
    _apply_constants!(θ_const_u, constants_use)
    θ_const_t = transform(θ_const_u)
    θ_hat_free_t = θ_hat_t[free_names]
    axs_free = getaxes(θ_hat_free_t)
    axs_full = getaxes(θ_const_t)
    xhat_full = Float64.(collect(θ_hat_free_t))

    ll_cache = _build_ll_cache_uq(dm, ode_args_use, ode_kwargs_use, serialization_use)
    use_penalty = !isempty(keys(penalty_use))
    # The fit minimized loglik + prior + penalty + extra_objective; profiling anything
    # else profiles a different objective (#331).
    extra_use = _fit_kw(res, :extra_objective, nothing)
    use_prior = method isa MAP

    function obj_full(x::AbstractVector)
        θu = _theta_u_from_free_t(
            x, axs_free, θ_const_t, axs_full, free_names, inv_transform
        )
        ll = loglikelihood(
            dm, θu, ComponentArray(); cache = ll_cache, serialization = serialization_use
        )
        ll == -Inf && return Inf

        obj = -ll
        if use_prior
            lp = logprior(fe, θu)
            lp == -Inf && return Inf
            obj += -lp
        end
        use_penalty && (obj += _penalty_value(θu, penalty_use))
        extra_use === nothing || (obj += extra_use(θu))
        return Float64(obj)
    end

    return (;
        dm = dm,
        fe = fe,
        free_names = free_names,
        θ_hat_u = θ_hat_u,
        θ_hat_t = θ_hat_t,
        inv_transform = inv_transform,
        axs_free = axs_free,
        axs_full = axs_full,
        θ_const_t = θ_const_t,
        xhat_full = xhat_full,
        obj_full = obj_full,
    )
end

function _build_uq_obj_re(
        res::FitResult,
        constants_use::NamedTuple,
        constants_re_use::NamedTuple,
        penalty_use::NamedTuple,
        ode_args_use::Tuple,
        ode_kwargs_use::NamedTuple,
        serialization_use::SciMLBase.EnsembleAlgorithm,
        rng::AbstractRNG
    )
    dm = get_data_model(res)
    method = get_method(res)
    fe = get_fixed(get_model(dm))
    free_names = _free_fixed_names(fe, constants_use)
    θ_hat_u = get_params(res; scale = :untransformed)
    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ_hat_t = transform(θ_hat_u)

    θ_const_u = deepcopy(θ_hat_u)
    _apply_constants!(θ_const_u, constants_use)
    θ_const_t = transform(θ_const_u)
    θ_hat_free_t = θ_hat_t[free_names]
    axs_free = getaxes(θ_hat_free_t)
    axs_full = getaxes(θ_const_t)
    xhat_full = Float64.(collect(θ_hat_free_t))

    ll_cache = _build_ll_cache_uq(dm, ode_args_use, ode_kwargs_use, serialization_use)
    _, batch_infos, const_cache = _build_re_batch_infos(dm, constants_re_use)
    ebe_cache = _init_laplace_eval_cache(length(batch_infos), Float64)
    cache_opts = LaplaceCacheOptions(0.0)
    use_penalty = !isempty(keys(penalty_use))
    extra_use = _fit_kw(res, :extra_objective, nothing)   # see the no-RE builder (#331)
    seed = rand(rng, UInt64)

    function obj_full(x::AbstractVector)
        θu = _theta_u_from_free_t(
            x, axs_free, θ_const_t, axs_full, free_names, inv_transform
        )

        obj = if method isa GHQuadrature
            ll_cache_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
            total = 0.0
            for info in batch_infos
                iszero(_batch_weight(dm, get_inds(info))) && continue
                bll = _ghq_batch_ll(
                    dm, info,
                    _symmetrize_psd_params(θu, fe),
                    const_cache, ll_cache_local, method.level
                )
                bll == -Inf && return Inf
                total += _batch_weight(dm, get_inds(info)) * bll
            end
            -total
        else
            _laplace_objective_only(
                dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
                inner = method.inner,
                hessian = method.hessian,
                cache_opts = cache_opts,
                multistart = method.multistart,
                rng = Random.Xoshiro(seed),
                serialization = serialization_use
            )
        end
        obj == Inf && return Inf

        use_penalty && (obj += _penalty_value(θu, penalty_use))
        extra_use === nothing || (obj += extra_use(θu))
        return Float64(obj)
    end

    return (;
        dm = dm,
        fe = fe,
        free_names = free_names,
        θ_hat_u = θ_hat_u,
        θ_hat_t = θ_hat_t,
        inv_transform = inv_transform,
        axs_free = axs_free,
        axs_full = axs_full,
        θ_const_t = θ_const_t,
        xhat_full = xhat_full,
        obj_full = obj_full,
    )
end

function _compute_uq_profile(
        res::FitResult;
        level::Float64,
        constants::Union{Nothing, NamedTuple},
        constants_re::Union{Nothing, NamedTuple},
        penalty::Union{Nothing, NamedTuple},
        ode_args::Union{Nothing, Tuple},
        ode_kwargs::Union{Nothing, NamedTuple},
        serialization::Union{Nothing, SciMLBase.EnsembleAlgorithm},
        profile_method::Symbol,
        profile_scan_width::Union{Nothing, Real},
        profile_scan_tol::Union{Nothing, Real},
        profile_loss_tol::Union{Nothing, Real},
        profile_local_alg::Symbol,
        profile_max_iter::Int,
        profile_ftol_abs::Real,
        profile_kwargs::NamedTuple,
        rng::AbstractRNG
    )
    _require_ext(
        :NoLimitsLikelihoodProfilerExt, (:LikelihoodProfiler, :OptimizationNLopt),
        "uq(...; method = :profile)"
    )
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; pass store_data_model=true when fitting.")
    method = get_method(res)
    if !(
            method isa MLE || method isa MAP || method isa Laplace ||
                method isa GHQuadrature
        )
        error("Profile UQ is currently supported for MLE, MAP, Laplace, and GHQuadrature fit results.")
    end

    _warn_removed_profile_kw(:profile_scan_tol, profile_scan_tol)
    _warn_removed_profile_kw(:profile_loss_tol, profile_loss_tol)

    constants_use = _resolve_fit_kw(res, constants, :constants, NamedTuple())
    constants_re_use = _resolve_fit_kw(res, constants_re, :constants_re, NamedTuple())
    penalty_use = _resolve_fit_kw(res, penalty, :penalty, NamedTuple())
    ode_args_use = _resolve_fit_kw(res, ode_args, :ode_args, ())
    ode_kwargs_use = _resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple())
    serialization_use = _resolve_fit_kw(
        res, serialization, :serialization, EnsembleSerial()
    )

    ctx = if method isa MLE || method isa MAP
        _build_uq_obj_no_re(
            res, constants_use, penalty_use, ode_args_use,
            ode_kwargs_use, serialization_use
        )
    else  # Laplace, GHQuadrature
        _build_uq_obj_re(
            res, constants_use, constants_re_use, penalty_use,
            ode_args_use, ode_kwargs_use, serialization_use, rng
        )
    end

    fe = ctx.fe
    free_names = ctx.free_names
    θ_hat_u = ctx.θ_hat_u
    θ_hat_t = ctx.θ_hat_t
    inv_transform = ctx.inv_transform
    axs_free = ctx.axs_free
    axs_full = ctx.axs_full
    θ_const_t = ctx.θ_const_t
    xhat_full = ctx.xhat_full
    obj_full = ctx.obj_full

    active_mask = _active_mask_for_free(fe, free_names)
    active_idx = findall(identity, active_mask)
    isempty(active_idx) &&
        error("No UQ-eligible fixed-effect coordinates found. Mark parameters with calculate_se=true and ensure they are not fixed via constants.")
    free_flat_names = _flat_names_for_free(fe, free_names)
    active_names = free_flat_names[active_idx]

    xhat_active = xhat_full[active_idx]
    obj_active = function (x_active::Vector{Float64})
        x_full = copy(xhat_full)
        x_full[active_idx] .= x_active
        return obj_full(x_full)
    end

    obj0 = obj_active(xhat_active)
    isfinite(obj0) ||
        error("Objective at fitted parameters is not finite; profile UQ cannot proceed.")
    # The objective is -loglik, so the profile threshold is half the χ² quantile.
    threshold = 0.5 * quantile(Chisq(1), level)
    loss_crit = obj0 + threshold
    # Default scan width: at least 10 conditional standard errors, so a CI wider than the
    # fixed window is still reached (F11).
    coord_se = [_profile_coord_scale(obj_active, xhat_active, j, obj0) for j in eachindex(xhat_active)]
    w0 = profile_scan_width === nothing ? 3.0 : Float64(profile_scan_width)
    scan_widths = profile_scan_width === nothing ?
        [s === nothing ? w0 : max(w0, 10 * s) for s in coord_se] :
        fill(w0, length(xhat_active))
    # The profiler works on z = (x - xhat) / se: its step sizes and the optimizer's
    # simplex are absolute, so an unscaled small-magnitude coordinate was profiled with
    # steps of hundreds of standard errors (#462).
    zscale = [something(s, 1.0) for s in coord_se]
    obj_z = z -> obj_active(xhat_active .+ zscale .* z)

    lower_t, upper_t = get_bounds_transformed(fe)
    lb_full, ub_full = _profile_effective_bounds(
        get_method(res), free_names,
        _coords_on_transformed_layout(fe, lower_t, free_names; natural = false),
        _coords_on_transformed_layout(fe, upper_t, free_names; natural = false)
    )
    lb_coords = lb_full[active_idx]
    ub_coords = ub_full[active_idx]

    p = length(xhat_active)
    lower_prof_t = fill(NaN, p)
    upper_prof_t = fill(NaN, p)
    left_status = Vector{Symbol}(undef, p)
    right_status = Vector{Symbol}(undef, p)
    left_counter = fill(-1, p)
    right_counter = fill(-1, p)
    endpoint_found = falses(p)
    left_rise = fill(NaN, p)
    right_rise = fill(NaN, p)
    errors = Vector{Union{Nothing, String}}(undef, p)

    optprob = OptimizationProblem(
        OptimizationFunction((z, _p) -> obj_z(collect(z))), zeros(p);
        lb = (lb_coords .- xhat_active) ./ zscale, ub = (ub_coords .- xhat_active) ./ zscale
    )
    profiler = _profile_profiler(
        profile_method, profile_local_alg, profile_max_iter, Float64(profile_ftol_abs)
    )

    for j in 1:p
        errors[j] = nothing
        # Scan-bound construction is inside the per-coordinate handler: a bound-pinned
        # estimate is a normal outcome of a constrained fit and must not abort the
        # intervals of every other coordinate (#341).
        r = try
            scan_lo, scan_hi = _profile_scan_bounds(
                xhat_active[j], lb_coords[j], ub_coords[j], scan_widths[j]
            )
            _profile_run(
                profiler, optprob, zeros(p), j,
                (scan_lo - xhat_active[j]) / zscale[j], (scan_hi - xhat_active[j]) / zscale[j],
                threshold, profile_kwargs
            )
        catch err
            errors[j] = sprint(showerror, err)
            left_status[j] = :ERROR
            right_status[j] = :ERROR
            @warn "Profile UQ failed for $(active_names[j]); its interval is NaN." error = errors[j]
            continue
        end

        left_status[j] = r.left_status
        right_status[j] = r.right_status
        # A branch that ran into a finite bound inside the scan window ends at that bound:
        # the interval is cut by the domain (#461).
        x0j = xhat_active[j]
        if r.left === nothing && r.left_status === :NonIdentifiable &&
                lb_coords[j] >= x0j - scan_widths[j]
            lower_prof_t[j] = lb_coords[j]
            left_status[j] = :AtBound
        end
        if r.right === nothing && r.right_status === :NonIdentifiable &&
                ub_coords[j] <= x0j + scan_widths[j]
            upper_prof_t[j] = ub_coords[j]
            right_status[j] = :AtBound
        end
        left_counter[j] = r.left_fevals
        right_counter[j] = r.right_fevals

        r.left === nothing || (lower_prof_t[j] = xhat_active[j] + zscale[j] * Float64(r.left))
        r.right === nothing || (upper_prof_t[j] = xhat_active[j] + zscale[j] * Float64(r.right))
        # Endpoints are interpolated, not verified. The objective at an endpoint with the
        # nuisance values interpolated from its bracket should rise by the threshold.
        for (side, e, pars, rise) in (
                (:left, r.left, r.left_pars, left_rise), (:right, r.right, r.right_pars, right_rise),
            )
            (e === nothing || pars === nothing) && continue
            z = Float64.(collect(pars))
            z[j] = e
            rise[j] = obj_z(z) - obj0
            abs(rise[j] - threshold) <= 0.2 * threshold ||
                @warn "Profile UQ: the $(side) endpoint for $(active_names[j]) may be inaccurate; the objective rises by $(rise[j]) there instead of $(threshold). Try profile_method = :FIXED_STEP or a smaller profile_ftol_abs." maxlog = 10
        end
        endpoint_found[j] = isfinite(lower_prof_t[j]) && isfinite(upper_prof_t[j])
        if !endpoint_found[j]
            # :NonIdentifiable here means the scan reached its window, not a bound (#462).
            if :NonIdentifiable in (left_status[j], right_status[j])
                @warn "Profile UQ did not locate both endpoints for $(active_names[j]): the scan window (width $(scan_widths[j])) was reached before the objective crossed the threshold, so the parameter is non-identifiable or the window is too small. Try a larger profile_scan_width." left_status = left_status[j] right_status = right_status[j]
            else
                @warn "Profile UQ did not locate both endpoints for $(active_names[j]); try a larger profile_scan_width or profile_max_iter." left_status = left_status[j] right_status = right_status[j]
            end
        end
    end

    θ_coords_t = _coords_on_transformed_layout(fe, θ_hat_t, free_names; natural = false)
    θ_coords_u = _coords_on_transformed_layout(fe, θ_hat_u, free_names; natural = true)
    est_t = θ_coords_t[active_idx]
    est_n = θ_coords_u[active_idx]

    lower_prof_n = fill(NaN, p)
    upper_prof_n = fill(NaN, p)
    x_work = copy(xhat_full)
    for j in 1:p
        if isfinite(lower_prof_t[j])
            x_work[active_idx] .= xhat_active
            x_work[active_idx[j]] = lower_prof_t[j]
            θu_j = _theta_u_from_free_t(
                x_work, axs_free, θ_const_t, axs_full, free_names, inv_transform
            )
            coords_u_j = _coords_on_transformed_layout(fe, θu_j, free_names; natural = true)
            lower_prof_n[j] = coords_u_j[active_idx[j]]
        end
        if isfinite(upper_prof_t[j])
            x_work[active_idx] .= xhat_active
            x_work[active_idx[j]] = upper_prof_t[j]
            θu_j = _theta_u_from_free_t(
                x_work, axs_free, θ_const_t, axs_full, free_names, inv_transform
            )
            coords_u_j = _coords_on_transformed_layout(fe, θu_j, free_names; natural = true)
            upper_prof_n[j] = coords_u_j[active_idx[j]]
        end
    end

    intervals_t = UQIntervals(level, lower_prof_t, upper_prof_t)
    intervals_n = UQIntervals(level, lower_prof_n, upper_prof_n)
    diag = (;
        profile_method = profile_method,
        profile_scan_width = w0,
        profile_scan_widths = scan_widths,
        profile_local_alg = profile_local_alg,
        profile_max_iter = profile_max_iter,
        profile_ftol_abs = Float64(profile_ftol_abs),
        loss_at_estimate = obj0,
        loss_critical = loss_crit,
        left_status = left_status,
        right_status = right_status,
        left_counter = left_counter,
        right_counter = right_counter,
        endpoint_found = endpoint_found,
        left_objective_rise = left_rise,
        right_objective_rise = right_rise,
        errors = errors,
    )

    return UQResult(
        :profile,
        _method_symbol(method),
        active_names,
        nothing,
        est_t,
        est_n,
        intervals_t,
        intervals_n,
        nothing,
        nothing,
        nothing,
        nothing,
        diag
    )
end
