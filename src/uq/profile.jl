using Distributions
using Random

# The profiler itself and one profile solve, implemented in NoLimitsLikelihoodProfilerExt.
# `_profile_run` returns `(; left, right, left_status, right_status, left_fevals,
# right_fevals, left_pars, right_pars)` so the surrounding bookkeeping stays free of LikelihoodProfiler types.
function _profile_profiler end
function _profile_run end
function _profile_natural_extremum end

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

# Marginal over conditional standard error per coordinate, from a finite-difference
# Hessian of `obj_z` (coordinates already in conditional-SE units, so its diagonal is ≈ 1).
# Clamped to [1, 1e3]; all ones when the Hessian is not finite or not positive definite.
function _profile_marginal_ratio(obj_z, p::Int, f0::Float64; h::Float64 = 0.1)
    ones_p = ones(Float64, p)
    p >= 2 || return ones_p
    H = zeros(Float64, p, p)
    e(i) = (z = zeros(Float64, p); z[i] = h; z)
    for i in 1:p
        H[i, i] = (obj_z(e(i)) - 2 * f0 + obj_z(-e(i))) / h^2
        for j in 1:(i - 1)
            ei, ej = e(i), e(j)
            H[i, j] = H[j, i] =
                (obj_z(ei .+ ej) - obj_z(ei .- ej) - obj_z(ej .- ei) + obj_z(.-ei .- ej)) / (4 * h^2)
        end
    end
    all(isfinite, H) || return ones_p
    C = cholesky(Symmetric(H); check = false)
    issuccess(C) || return ones_p
    v = diag(inv(C))
    return [isfinite(x) && x > 0 ? clamp(sqrt(x * H[j, j]), 1.0, 1.0e3) : 1.0 for (j, x) in enumerate(v)]
end

# Objective decrease still available to the coordinates other than j at `z`, from a
# finite-difference gradient projected on the box (z is in conditional-SE units, so the
# curvature is ≈ 1 and the decrease ≈ |g|²/2).
function _profile_nuisance_slack(obj_z, z::Vector{Float64}, j::Int, zlb, zub; h::Float64 = 1.0e-4)
    f = obj_z(z)
    isfinite(f) || return 0.0
    s = 0.0
    for k in eachindex(z)
        k == j && continue
        up = z[k] + h <= zub[k]
        dn = z[k] - h >= zlb[k]
        zp = copy(z)
        zp[k] += h
        zm = copy(z)
        zm[k] -= h
        gp = up ? (obj_z(zp) - f) / h : NaN
        gm = dn ? (f - obj_z(zm)) / h : NaN
        g = up && dn ? (gp + gm) / 2 : up ? min(gp, 0.0) : dn ? max(gm, 0.0) : 0.0
        isfinite(g) && (s += g^2 / 2)
    end
    return s
end

# Fit-time `lb`/`ub` overrides and `ignore_model_bounds` are part of the estimator's
# contract, so the profile must scan the domain the estimate came from, not the declared
# model box (#340). Methods without those options keep the model bounds. The bound is
# resolved as the fit resolved it: a NamedTuple/ComponentArray names only some parameters,
# and a plain vector is ordered over the fit's free parameters (fit-time `constants`), which
# can differ from the UQ free set. Fits that store the box their optimizer searched
# (`fit_bounds`, by name on the transformed scale) are read from it instead (#507).
function _profile_effective_bounds(
        fe, method, free_names, lb_full, ub_full;
        fit_constants = NamedTuple(), fit_bounds = nothing
    )
    if fit_bounds !== nothing
        names = collect(free_names)
        return (
            _coords_on_transformed_layout(fe, fit_bounds.lb, names; natural = false),
            _coords_on_transformed_layout(fe, fit_bounds.ub, names; natural = false),
        )
    end
    (hasproperty(method, :lb) && hasproperty(method, :ub)) || return (lb_full, ub_full)
    n = length(lb_full)
    ignore = hasproperty(method, :ignore_model_bounds) && method.ignore_model_bounds
    lower_t, upper_t = get_bounds_transformed(fe)
    names_all = collect(get_names(fe))
    resolve = function (bound, decl_t, inf, fallback)
        bound === nothing && return ignore ? fill(inf, n) : fallback
        bound isa Number && return fill(Float64(bound), n)
        base = ComponentArray(
            ignore ? fill(inf, length(decl_t)) : float.(collect(decl_t)), getaxes(decl_t)
        )
        if bound isa NamedTuple || bound isa ComponentArray
            base = _merge_named_bound(fe, bound, base, names_all, "lb/ub", "compute_uq")
        else
            v = collect(bound)
            fit_free = [k for k in names_all if !(fit_constants isa NamedTuple && haskey(fit_constants, k))]
            layout = findfirst(ns -> length(_ca_subset(base, ns)) == length(v), (fit_free, names_all))
            layout === nothing && throw(
                ArgumentError(
                    "compute_uq: the fit's plain-vector lb/ub has $(length(v)) entries, which matches neither the fit's free parameter coordinates ($(length(_ca_subset(base, fit_free)))) nor all fixed-effect coordinates ($(length(base))), so its entries cannot be assigned to parameters. Refit with lb/ub given as a NamedTuple by parameter name."
                )
            )
            ns = (fit_free, names_all)[layout]
            sub = ComponentArray(Float64.(v), getaxes(_ca_subset(base, ns)))
            for k in ns
                setproperty!(base, k, getproperty(sub, k))
            end
        end
        return _coords_on_transformed_layout(fe, base, collect(free_names); natural = false)
    end
    return (resolve(method.lb, lower_t, -Inf, lb_full), resolve(method.ub, upper_t, Inf, ub_full))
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
    method isa GHQuadrature || (batch_infos = _chart_batch_infos(dm, batch_infos))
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
                    const_cache, ll_cache_local, method.level;
                    inner = _ghq_inner_kwargs(method, dm)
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
    # A restored fit lost its method options (fit-time bounds, priors, inner settings).
    get_method(res) isa _SavedFittingMethod && throw(
        ArgumentError(
            "Profile UQ is not available for a $(uppercase(string(get_method(res).kind))) fit restored with load_fit: " *
                "the original method options are not saved. Refit with the same method and call compute_uq on that fit."
        )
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
    _info_conditional_se(fe, free_names, "profile")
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
    coord_se = [_profile_coord_scale(obj_active, xhat_active, j, obj0) for j in eachindex(xhat_active)]
    # The profiler works on z = (x - xhat) / se: its step sizes and the optimizer's
    # simplex are absolute, so an unscaled small-magnitude coordinate was profiled with
    # steps of hundreds of standard errors (#462).
    zscale = [something(s, 1.0) for s in coord_se]
    obj_z = z -> obj_active(xhat_active .+ zscale .* z)
    # Default scan width: at least 10 marginal standard errors, so a CI wider than the
    # fixed window is still reached (F11). The profile CI scales with the marginal SE,
    # which exceeds the conditional one by 1/sqrt(1 - R²) for correlated coordinates.
    w0 = profile_scan_width === nothing ? 3.0 : Float64(profile_scan_width)
    scan_widths = if profile_scan_width === nothing
        ratio = _profile_marginal_ratio(obj_z, length(xhat_active), obj0)
        [
            coord_se[j] === nothing ? w0 : max(w0, 10 * coord_se[j] * ratio[j])
                for j in eachindex(coord_se)
        ]
    else
        fill(w0, length(xhat_active))
    end

    lower_t, upper_t = get_bounds_transformed(fe)
    lb_full, ub_full = _profile_effective_bounds(
        fe, get_method(res), free_names,
        _coords_on_transformed_layout(fe, lower_t, free_names; natural = false),
        _coords_on_transformed_layout(fe, upper_t, free_names; natural = false);
        fit_constants = _fit_kw(res, :constants, NamedTuple()),
        fit_bounds = _fit_kw(res, :fit_bounds, nothing)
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
    # endpoint points (z with the nuisance values), starts of the natural-scale search
    left_z = Vector{Union{Nothing, Vector{Float64}}}(nothing, p)
    right_z = Vector{Union{Nothing, Vector{Float64}}}(nothing, p)
    errors = Vector{Union{Nothing, String}}(undef, p)

    zlb = (lb_coords .- xhat_active) ./ zscale
    zub = (ub_coords .- xhat_active) ./ zscale
    optprob = OptimizationProblem(
        OptimizationFunction((z, _p) -> obj_z(collect(z))), zeros(p); lb = zlb, ub = zub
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
        for (side, e, pars, st, sense, bnd, rise, zend) in (
                (:left, r.left, r.left_pars, left_status, 1.0, lower_prof_t, left_rise, left_z),
                (:right, r.right, r.right_pars, right_status, -1.0, upper_prof_t, right_rise, right_z),
            )
            z = nothing
            if e !== nothing && pars !== nothing
                z = Float64.(collect(pars))
                z[j] = e
            end
            # Nuisance values the local optimizer left unconverged (typically pinned to a
            # bound they should leave) make the profile rise too fast, and the check above
            # reuses them. Such endpoints, and failed branches, are re-solved as the extreme
            # of coordinate j over the confidence region.
            redo = z === nothing ? (e === nothing && st[j] === :Failure) :
                _profile_nuisance_slack(obj_z, z, j, zlb, zub) > 0.01 * threshold
            if redo
                v = _profile_natural_extremum(
                    obj_z, zz -> zz[j], p, loss_crit, threshold, zlb, zub, sense,
                    profile_max_iter, z === nothing ? zeros(p) : z
                )
                if v !== nothing && abs(obj_z(v[2]) - loss_crit) <= 0.01 * threshold &&
                        (z === nothing || sense * v[1] < sense * e)
                    z = v[2]
                    bnd[j] = xhat_active[j] + zscale[j] * v[1]
                    st[j] === :Failure && (st[j] = :Identifiable)
                end
            end
            z === nothing && continue
            zend[j] = z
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

    # Natural coordinates as functions of z. For a coordinate that is not a monotone map of
    # its own transformed coordinate (stick-breaking, matrix scales), pushing the transformed
    # endpoints through the inverse transform is not its profile interval; its endpoints
    # are the extremes of the coordinate over the confidence region instead.
    active_kinds = _flat_transform_kinds_for_free(fe, free_names)[active_idx]
    lie_slot = _structured_lie_slots(fe, free_names)[active_idx]
    natural_at = function (z::AbstractVector)
        x_full = copy(xhat_full)
        x_full[active_idx] .= xhat_active .+ zscale .* z
        θu = _theta_u_from_free_t(x_full, axs_free, θ_const_t, axs_full, free_names, inv_transform)
        return _coords_on_transformed_layout(fe, θu, free_names; natural = true)[active_idx]
    end
    ext_n = _extend_natural_stickbreak(fe, free_names, active_names, active_kinds, est_n, nothing, nothing)
    names_n = ext_n === nothing ? nothing : ext_n[1]
    est_n_use = ext_n === nothing ? est_n : ext_n[2]
    target_at = ext_n === nothing ? natural_at :
        z -> _extend_natural_stickbreak(fe, free_names, active_names, active_kinds, natural_at(z), nothing, nothing)[2]
    n_nat = length(est_n_use)
    nonmono = [!_is_monotone_scalar_kind(k) for k in active_kinds]
    region_bounded = all(endpoint_found[nonmono])

    lower_prof_n = fill(NaN, n_nat)
    upper_prof_n = fill(NaN, n_nat)
    x_work = copy(xhat_full)
    for j in 1:n_nat
        if j <= p && !nonmono[j]
            for (bnd, out) in ((lower_prof_t, lower_prof_n), (upper_prof_t, upper_prof_n))
                isfinite(bnd[j]) || continue
                x_work[active_idx] .= xhat_active
                x_work[active_idx[j]] = bnd[j]
                θu_j = _theta_u_from_free_t(
                    x_work, axs_free, θ_const_t, axs_full, free_names, inv_transform
                )
                coords_u_j = _coords_on_transformed_layout(fe, θu_j, free_names; natural = true)
                out[j] = coords_u_j[active_idx[j]]
            end
            continue
        end
        target_j = z -> target_at(z)[j]
        if j <= p && lie_slot[j] !== :none
            # Slot of a structured RealLiePSDMatrix block. Inside the chart of the block
            # eigendecomposition it is an increasing map of its own coordinate, so each
            # side is searched on its own and an open side stays NaN. The search is local
            # and can stop early: it runs from the estimate and, when that side's profile
            # endpoint point is in the chart, also from there, and the most extreme value
            # is kept. The endpoint point itself counts when it lies in the region.
            for (sense, bnd, zend, rise, out) in (
                    (1.0, lower_prof_t, left_z, left_rise, lower_prof_n),
                    (-1.0, upper_prof_t, right_z, right_rise, upper_prof_n),
                )
                isfinite(bnd[j]) || continue
                # Where a block loses a positive eigenvalue to roundoff its slots cannot be
                # computed (NaN); the search gets the worst value there.
                nat_j = z -> try
                    target_j(z)
                catch err
                    _is_numeric_error(err) || rethrow()
                    NaN
                end
                tgt = z -> (nv = nat_j(z); isnan(nv) ? sense * 1.0e10 : nv)
                z0 = zend[j]
                at_end = z0 === nothing ? NaN : nat_j(z0)
                in_chart = isapprox(
                    at_end, lie_slot[j] === :eigen ? exp(bnd[j]) : bnd[j];
                    rtol = 1.0e-8, atol = 1.0e-8
                )
                # outside the chart a slot is searched only with both endpoints found
                in_chart || endpoint_found[j] || continue
                best = in_chart && rise[j] <= threshold ? at_end : NaN
                for start in (zeros(p), in_chart ? z0 : nothing)
                    start === nothing && continue
                    v = _profile_natural_extremum(
                        obj_z, tgt, p, loss_crit, threshold, zlb, zub, sense,
                        profile_max_iter, start
                    )
                    (v === nothing || isnan(nat_j(v[2])) || sense * v[1] >= sense * best) ||
                        (best = v[1])
                end
                # no search result: the image of the transformed endpoint
                isnan(best) && in_chart && (best = at_end)
                out[j] = best
                isnan(best) &&
                    @warn "Profile UQ: a natural-scale endpoint of $(active_names[j]) could not be located; it is NaN." maxlog = 10
            end
            continue
        end
        (j <= p ? endpoint_found[j] : region_bounded) || continue
        for (sense, out) in ((1.0, lower_prof_n), (-1.0, upper_prof_n))
            v = _profile_natural_extremum(
                obj_z, target_j, p, loss_crit, threshold, zlb, zub, sense, profile_max_iter
            )
            v === nothing || (out[j] = v[1])
        end
        isfinite(lower_prof_n[j]) && isfinite(upper_prof_n[j]) ||
            @warn "Profile UQ: the natural-scale interval of $(names_n === nothing ? active_names[j] : names_n[j]) could not be located; it is NaN." maxlog = 10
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
        names_n,
        est_t,
        est_n_use,
        intervals_t,
        intervals_n,
        nothing,
        nothing,
        nothing,
        nothing,
        diag
    )
end
