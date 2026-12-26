export plot_dv_pred
export plot_dv_ipred
export plot_wres_pred
export plot_shrinkage

using Distributions
using Random

function _get_dm(res, dm::Union{Nothing, DataModel})
    dm !== nothing && return dm
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; pass dm=... explicitly.")
    return dm
end

# Single-observable resolver: `nothing` -> the first observable (warning when several
# exist), otherwise validate the requested scalar. Shares the `nothing` branch with the
# list-valued `_resolve_observables`.
function _get_observable(dm::DataModel, observable)
    observable === nothing && return _resolve_observables(dm, nothing)[1]
    observable = Symbol(observable)
    obs = get_formulas_meta(get_formulas(get_model(dm))).obs_names
    observable in obs || error("Observable $(observable) not found. Available: $(obs).")
    return observable
end

function _time_values(dm::DataModel, ind::Individual, obs_rows::Vector{Int})
    vary = get_vary(get_series(ind))
    if hasproperty(vary, get_time_col(dm))
        vals = getfield(vary, get_time_col(dm))
        vals isa AbstractVector && return vals
    end
    if hasproperty(vary, :t)
        vals = getfield(vary, :t)
        vals isa AbstractVector && return vals
    end
    return get_df(dm)[obs_rows, get_time_col(dm)]
end

function _get_x_values(
        dm::DataModel, ind::Individual, obs_rows::Vector{Int}, x_axis_feature
    )
    if x_axis_feature === nothing
        return _time_values(dm, ind, obs_rows)
    end
    cov = get_covariates(get_model(dm))
    if x_axis_feature == get_time_col(dm)
        return _time_values(dm, ind, obs_rows)
    end
    x_axis_feature in cov.varying ||
        error("x_axis_feature must be a varying covariate. Got $(x_axis_feature).")
    v = getfield(get_vary(get_series(ind)), x_axis_feature)
    if v isa AbstractVector
        return v
    elseif v isa NamedTuple
        if length(keys(v)) == 1
            return getfield(v, first(keys(v)))
        end
        error("x_axis_feature $(x_axis_feature) is a vector covariate; choose a single column.")
    end
    return v
end

function _dense_time_grid(ind::Individual; n::Int = 200)
    t0, t1 = get_tspan(ind)
    base = collect(range(t0, t1; length = n))
    # Include all callback fire times (infusion starts, stops, bolus, resets) so that
    # short infusions whose stop time falls between uniform grid points are not missed.
    # Without this, a 1-day infusion in a 400-day tspan (grid step ~2 days) would be
    # invisible and V would appear to peak at t≈2 instead of t=1.
    # Only times inside the span: an infusion may stop after the last row.
    if get_callbacks(ind) !== nothing && !isempty(get_callbacks(ind).all_times)
        ev = filter(t -> t0 <= t <= t1, get_callbacks(ind).all_times)
        return sort!(unique!(vcat(base, ev)))
    end
    return base
end

function _can_dense_plot(dm::DataModel)
    cov = get_covariates(get_model(dm))
    return all(v -> v == get_time_col(dm), cov.varying)
end

# Varying covariates for a dense evaluation at time `t`, under `t` and the time column name.
_dense_vary(dm::DataModel, t) = merge((t = t,), NamedTuple{(get_time_col(dm),)}((t,)))

# The dense grid starts at t0, so a parameter time `x(t - τ)` falls before the start on its
# first points; there it reads the initial state, as a literal lag on a row with a missing
# outcome does (#512). The likelihood keeps its DomainError.
struct _DEStartClamped{A}
    acc::A
end
@inline function (c::_DEStartClamped)(t)
    t0 = _de_start_time(c.acc.sol)
    return c.acc(t0 !== nothing && _primal(t) < t0 ? oftype(t, _primal(t0)) : t)
end
@inline _de_query_clamped(c::_DEStartClamped, t) = _de_query_clamped(c.acc, t)

_dense_accessors(acc::NamedTuple) =
    map(a -> a isa Union{DEStateAccessor, DESignalAccessor} ? _DEStartClamped(a) : a, acc)
_dense_accessors(acc) = acc

function _stat_from_dist(dist, f)
    try
        return f(dist)
    catch err
        # Only a missing method (e.g. interval-censored distributions without mean or
        # mode) plots as a gap; other errors from a user callback propagate.
        err isa MethodError || rethrow()
        if f === mode
            try
                return Distributions.mode(dist)
            catch err2
                err2 isa MethodError || rethrow()
            end
        end
        return NaN
    end
end

function _is_bernoulli(dist)
    return dist isa Bernoulli
end

function _is_discrete(dist)
    return dist isa DiscreteDistribution
end

# Statistics.quantile treats a mixture as an iterable collection and errors on discrete
# components, so bound a mixture's support by its widest component instead.
function _marginal_quantile(d::Distributions.UnivariateMixture, p)
    qs = [quantile(c, p) for c in Distributions.components(d)]
    return p < 0.5 ? minimum(qs) : maximum(qs)
end
_marginal_quantile(d, p) = quantile(d, p)

function _dist_quantile_bounds(dists, coverage)
    qlo = (1 - coverage) / 2
    qhi = 1 - qlo
    lows = Float64[]
    highs = Float64[]
    for d in dists
        applicable(quantile, d, 0.5) || return nothing
        push!(lows, _marginal_quantile(d, qlo))
        push!(highs, _marginal_quantile(d, qhi))
    end
    return (minimum(lows), maximum(highs))
end

function _density_grid_continuous(dists, coverage, n_points; bounds = nothing)
    if bounds !== nothing
        y_min, y_max = bounds
    else
        b = _dist_quantile_bounds(dists, coverage)
        b === nothing && return nothing
        y_min, y_max = b
    end
    y = range(y_min, y_max; length = n_points)
    z = zeros(length(y), length(dists))
    for (j, d) in enumerate(dists)
        z[:, j] = pdf.(Ref(d), y)
    end
    return (y = y, z = z)
end

function _density_grid_discrete(dist, coverage)
    qlo = (1 - coverage) / 2
    qhi = 1 - qlo
    applicable(quantile, dist, 0.5) || return nothing
    lo = floor(Int, _marginal_quantile(dist, qlo))
    hi = ceil(Int, _marginal_quantile(dist, qhi))
    if lo > hi
        lo, hi = hi, lo
    end
    vals = collect(lo:hi)
    probs = pdf.(Ref(dist), vals)
    return (vals = vals, probs = probs)
end

function _pad_limits(lo, hi; frac = 0.05)
    lo == hi && return (lo - 1, hi + 1)
    pad = (hi - lo) * frac
    return (lo - pad, hi + pad)
end

function _merge_limits(lims, vals)
    vals === nothing && return lims
    iter = vals isa Number || vals === missing ? (vals,) : vals
    lo = Inf
    hi = -Inf
    has_finite = false
    for v in iter
        v === missing && continue
        v isa Real || continue
        x = float(v)
        isfinite(x) || continue
        has_finite = true
        lo = min(lo, x)
        hi = max(hi, x)
    end
    has_finite || return lims
    return lims === nothing ? (lo, hi) : (min(lims[1], lo), max(lims[2], hi))
end

function _float_if_real(x)
    return x isa Real ? float(x) : x
end

function _obs_multivariate_info(dm::DataModel, obs_name::Symbol)
    for ind in get_individuals(dm)
        y = getfield(get_obs(get_series(ind)), obs_name)
        for val in y
            val === missing && continue
            return val isa AbstractVector ? (true, length(val)) : (false, 1)
        end
    end
    return (false, 1)
end

function _marginal_label(obs_name::Symbol, idx::Int)
    return "$(obs_name)[$idx]"
end

function _marginal_colors(n::Int, style::PlotStyle)
    base = [
        style.color_secondary, style.color_primary, style.color_accent,
        style.color_dark, style.color_density, style.color_reference,
    ]
    return [base[mod1(i, length(base))] for i in 1:n]
end

function _collect_multivariate_series(
        x, y, n_marginals; marginal_idx::Union{Nothing, Int} = nothing
    )
    xs = [Vector{Any}() for _ in 1:n_marginals]
    ys = [Vector{Any}() for _ in 1:n_marginals]
    for (xi, yi) in zip(x, y)
        yi === missing && continue
        for m in 1:n_marginals
            val = yi[m]
            val === missing && continue
            push!(xs[m], xi)
            push!(ys[m], val)
        end
    end
    if marginal_idx === nothing
        return xs, ys
    end
    return xs[marginal_idx], ys[marginal_idx]
end

function _collect_scalar_series(x, y)
    xs = Vector{Any}()
    ys = Vector{Any}()
    for (xi, yi) in zip(x, y)
        (xi === missing || yi === missing) && continue
        push!(xs, xi)
        push!(ys, yi)
    end
    return xs, ys
end

function _resolve_emission_row(
        dm::DataModel,
        obs_rows::Vector{Int},
        time_idx::Union{Nothing, Int},
        time_point,
        time_col::Symbol
    )
    length(obs_rows) == 0 && error("No observation rows found.")
    if time_idx !== nothing
        (1 <= time_idx <= length(obs_rows)) ||
            error("time_idx must be between 1 and $(length(obs_rows)).")
        return obs_rows[time_idx]
    end
    if time_point !== nothing
        vals = get_df(dm)[obs_rows, time_col]
        numeric = [ismissing(v) ? missing : float(v) for v in vals]
        has_missing = any(ismissing, numeric)
        has_missing &&
            error("Time column $(time_col) contains missing values for individual observations.")
        distances = abs.(numeric .- float(time_point))
        idx = argmin(distances)
        return obs_rows[idx]
    end
    return obs_rows[1]
end

function _state_emission_marginals(emission)
    if emission isa Tuple
        return collect(emission)
    elseif emission isa Distribution{Multivariate}
        m = _product_marginals(emission)
        m === nothing || return m
        emission isa MvNormal ||
            error("Emission distributions must be MvNormal when joint.")
        return _mvnormal_marginals(emission)
    else
        error("Unsupported emission element type: $(typeof(emission)).")
    end
end

# `var` reads only the covariance diagonal, so no dense d x d matrix is built (#711).
_mvnormal_marginals(d) = [Normal(μ, sqrt(max(v, zero(v)))) for (μ, v) in zip(mean(d), var(d))]

_emission_marginals_or_nothing(e) =
    (e isa Tuple || e isa MvNormal) ? _state_emission_marginals(e) : _product_marginals(e)

# Components of a `product_distribution` of univariate distributions.
_product_marginals(e) = nothing
_product_marginals(e::Distributions.Product) = collect(e.v)
_product_marginals(e::Distributions.ProductDistribution{1}) =
    all(d -> d isa UnivariateDistribution, e.dists) ? collect(e.dists) : nothing
_product_marginals(e::CategoricalLogitsSequence) = _positions(e)

# Scalar component marginals of a (possibly multivariate) observation distribution.
# MV HMMs mix each state's component marginal by the prior hidden-state probabilities.
# Returns `nothing` when no component decomposition is available.
function _dist_marginals(dist)
    if dist isa MVDiscreteTimeDiscreteStatesHMM ||
            dist isa MVContinuousTimeDiscreteStatesHMM
        w = Float64.(collect(probabilities_hidden_states(dist)))
        per_state = map(_emission_marginals_or_nothing, collect(dist.emission_dists))
        any(isnothing, per_state) && return nothing
        return [
            MixtureModel([ps[m] for ps in per_state], w) for m in 1:dist.n_outcomes
        ]
    end
    dist isa Distribution{Multivariate} && return _emission_marginals_or_nothing(dist)
    return [dist]
end

function _mv_plot_unsupported(fn::AbstractString, obs_name::Symbol, dist)
    return ArgumentError(
        "$(fn) does not support multivariate observations of type $(typeof(dist)) " *
            "for observable :$(obs_name): no component marginals are available."
    )
end

# Component marginals for one observation distribution, validated against the number of
# components detected in the data. Throws the shared limitation error otherwise.
function _obs_marginals_or_throw(
        fn::AbstractString, obs_name::Symbol, dist, n_marginals::Int
    )
    ms = _dist_marginals(dist)
    (ms === nothing || length(ms) != n_marginals) &&
        throw(_mv_plot_unsupported(fn, obs_name, dist))
    return ms
end

function _marginal_obs_dist(
        dist, obs_name::Symbol, marginal::Union{Nothing, Int}, n_marginals::Int;
        fn::AbstractString = "plot_observation_distributions"
    )
    # pdf(coarsed, [s]) equals the base pmf at s, which is what is drawn (#483).
    dist isa CoarsedObservedStatesMarkovModel && return dist.base_dist
    marginal === nothing && return dist
    return _obs_marginals_or_throw(fn, obs_name, dist, n_marginals)[marginal]
end

# Component `m` of an observation value, preserving per-component missingness.
@inline function _obs_component(y, m::Union{Nothing, Int})
    m === nothing && return y
    y === missing && return missing
    y isa AbstractVector || return missing
    return m <= length(y) ? y[m] : missing
end

@inline _as_fit_result_for_plotting(res::FitResult) = res
@inline _as_fit_result_for_plotting(res::MultistartFitResult) = get_multistart_best(res)

function _as_fit_result_for_plotting(res)
    error("plot_fits_comparison expects FitResult or MultistartFitResult entries. Got $(typeof(res)).")
end

function _same_data_model_for_fits(dm1::DataModel, dm2::DataModel)
    dm1 === dm2 && return true

    cfg1 = dm1.config
    cfg2 = dm2.config
    cfg1.primary_id == cfg2.primary_id || return false
    cfg1.time_col == cfg2.time_col || return false
    cfg1.evid_col == cfg2.evid_col || return false
    cfg1.amt_col == cfg2.amt_col || return false
    cfg1.rate_col == cfg2.rate_col || return false
    cfg1.cmt_col == cfg2.cmt_col || return false
    (cfg1.ss_col, cfg1.ii_col, cfg1.addl_col) == (cfg2.ss_col, cfg2.ii_col, cfg2.addl_col) ||
        return false
    cfg1.obs_cols == cfg2.obs_cols || return false
    cfg1.serialization == cfg2.serialization || return false
    cfg1.saveat_mode == cfg2.saveat_mode || return false
    cfg1.t0 == cfg2.t0 || return false

    length(get_individuals(dm1)) == length(get_individuals(dm2)) || return false
    get_obs_rows(get_row_groups(dm1)) == get_obs_rows(get_row_groups(dm2)) || return false
    get_formulas_meta(get_formulas(get_model(dm1))).obs_names ==
        get_formulas_meta(get_formulas(get_model(dm2))).obs_names || return false

    propertynames(get_df(dm1)) == propertynames(get_df(dm2)) || return false
    return isequal(get_df(dm1), get_df(dm2))
end

function _validate_same_data_model_for_comparison(dms::AbstractVector{<:DataModel})
    dm_ref = dms[1]
    for j in 2:length(dms)
        _same_data_model_for_fits(dm_ref, dms[j]) ||
            error("All fit results passed to plot_fits_comparison must use the same DataModel.")
    end
    return dm_ref
end

function _comparison_line_colors(n::Int, style::PlotStyle)
    base = [
        style.color_secondary,
        style.color_primary,
        style.color_accent,
        COLOR_DARK,
        COLOR_ERROR,
        "#56B4E9",
        "#CC79A7",
        "#F0E442",
        "#009E73",
        "#E69F00",
    ]
    return [base[mod1(i, length(base))] for i in 1:n]
end

function _comparison_line_style(label::String, style::PlotStyle)
    return get(style.comparison_line_styles, label, style.comparison_default_linestyle)
end

function _fit_curve_from_cache(
        dm::DataModel,
        cache::PlotCache,
        ind_idx::Int,
        obs_name::Symbol,
        x_axis_feature::Union{Nothing, Symbol},
        plot_func
    )
    ind = get_individuals(dm)[ind_idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[ind_idx]
    use_dense = get_de(get_model(dm)) !== nothing &&
        _can_dense_plot(dm) &&
        (x_axis_feature === nothing || x_axis_feature == get_time_col(dm))
    x_obs = _get_x_values(dm, ind, obs_rows, x_axis_feature)
    x_fit = use_dense ? _dense_time_grid(ind) : x_obs

    θ = cache.params
    η_ind = cache.random_effects[ind_idx]
    sol_accessors = nothing
    if get_de(get_model(dm)) !== nothing
        sol = cache.sols[ind_idx]
        sol_accessors = _sol_accessors_from_cached(dm, ind, sol, θ, η_ind)
    end

    # raw statistics: vectors for multivariate outcomes, split per component by the caller
    preds = Vector{Any}(undef, length(x_fit))
    rowwise_re = _needs_rowwise_random_effects(dm, ind_idx; obs_only = true)
    if use_dense
        for (j, t) in enumerate(x_fit)
            vary = _dense_vary(dm, t)
            obs = calculate_formulas_obs(
                get_model(dm), θ, η_ind, get_const_cov(ind), vary, _dense_accessors(sol_accessors)
            )
            preds[j] = _stat_from_dist(getproperty(obs, obs_name), plot_func)
        end
    else
        y_obs_series_cmp = getfield(get_obs(get_series(ind)), obs_name)
        hmm_priors_cmp = Dict{Symbol, Any}()
        for (j, row) in enumerate(obs_rows)
            vary = _varying_at(dm, ind, j, row)
            η_row = _row_random_effects_at(
                dm, ind_idx, j, η_ind, rowwise_re; obs_only = true
            )
            obs = sol_accessors === nothing ?
                calculate_formulas_obs(
                    get_model(dm), θ, η_row, get_const_cov(ind), vary
                ) :
                calculate_formulas_obs(
                    get_model(dm), θ, η_row, get_const_cov(ind), vary, sol_accessors
                )
            dist = _apply_hmm_filter!(
                hmm_priors_cmp, obs_name, getproperty(obs, obs_name), y_obs_series_cmp[j]
            )
            preds[j] = _stat_from_dist(dist, plot_func)
        end
    end
    # rows need not be sorted by x; the curve is drawn in x order
    p = sortperm(x_fit)
    return (x_obs = x_obs, x_fit = x_fit[p], preds = preds[p])
end

# compute_shrinkage only warns per skipped random effect; report the first reason (#473).
function _shrinkage_empty_reason(res::FitResult, dm, constants_re)
    dm_use = _get_dm(res, dm)
    constants_re_use = _res_constants_re(res, constants_re, dm_use)
    for re in get_re_names(get_random(get_model(dm_use)))
        try
            _re_level_values(
                dm_use, res, re; constants_re = constants_re_use, include_constants = false
            )
        catch e
            return "No shrinkage values computed: random effect $(re) was skipped; $(sprint(showerror, e))"
        end
    end
    return "No shrinkage values computed; shrinkage needs scalar random effects whose distribution has an analytic mean and standard deviation."
end

# Collect (dv, pred[, sigma]) across all non-missing observations. With
# `want_sigma`, also collects the predictive std and keeps only observations whose
# std is finite and positive (population-prediction path); without it, only the
# mean is collected (individual-prediction/EBE path).
function _collect_series(
        dm::DataModel, obs_name::Symbol,
        θ::ComponentArray, η::Vector; want_sigma::Bool,
        marginal::Union{Nothing, Int} = nothing, n_marginals::Int = 1,
        fn::AbstractString = "This diagnostic", need_sigma::Bool = want_sigma,
        ode::NamedTuple = (;)
    )
    dv_all = Float64[]
    pred_all = Float64[]
    sigma_all = Float64[]
    n_no_mean = 0
    n_no_sigma = 0

    for i in eachindex(get_individuals(dm))
        ind = get_individuals(dm)[i]
        obs_rows = get_obs_rows(get_row_groups(dm))[i]
        y_series = getfield(get_obs(get_series(ind)), obs_name)
        η_ind = η[i]
        rowwise_re = _needs_rowwise_random_effects(dm, i; obs_only = true)

        sol_accessors = nothing
        if get_de(get_model(dm)) !== nothing
            sol, compiled = _solve_dense_individual(dm, ind, θ, η_ind; ode...)
            sol_accessors = _sol_accessors_with_crossings(
                get_model(dm), sol, compiled, θ, η_ind, get_const_cov(ind); tend = last(get_tspan(ind))
            )
        end

        hmm_priors = Dict{Symbol, Any}()
        for (j, row) in enumerate(obs_rows)
            yj = _obs_component(y_series[j], marginal)
            y_ok = yj !== missing && yj isa Real && isfinite(Float64(yj))
            # IPRED of an HMM outcome is filtered on the preceding rows, so every row
            # (also unobserved ones) passes through the filter
            filter_hmm = !want_sigma
            (y_ok || filter_hmm) || continue

            vary = _varying_at(dm, ind, j, row)
            η_row = _row_random_effects_at(dm, i, j, η_ind, rowwise_re; obs_only = true)
            obs_nt = sol_accessors === nothing ?
                calculate_formulas_obs(
                    get_model(dm), θ, η_row, get_const_cov(ind), vary
                ) :
                calculate_formulas_obs(
                    get_model(dm), θ, η_row, get_const_cov(ind), vary, sol_accessors
                )
            dist = getproperty(obs_nt, obs_name)
            filter_hmm &&
                (dist = _apply_hmm_filter!(hmm_priors, obs_name, dist, y_series[j]))
            y_ok || continue
            y = Float64(yj)
            if marginal !== nothing
                dist = _obs_marginals_or_throw(fn, obs_name, dist, n_marginals)[marginal]
            end

            pred_val = try
                Float64(mean(dist))
            catch
                NaN
            end
            isfinite(pred_val) || (n_no_mean += 1; continue)
            if need_sigma
                sigma_val = try
                    Float64(std(dist))
                catch
                    NaN
                end
                (isfinite(sigma_val) && sigma_val > 0) || (n_no_sigma += 1; continue)
                push!(sigma_all, sigma_val)
            end

            push!(dv_all, y)
            push!(pred_all, pred_val)
        end
    end
    isempty(dv_all) && n_no_mean > 0 &&
        error("$(fn): the outcome distribution of :$(obs_name) has no finite mean, so PRED/IPRED are undefined.")
    isempty(dv_all) && n_no_sigma > 0 &&
        error("$(fn): the outcome distribution of :$(obs_name) has no finite standard deviation, so WRES is undefined.")
    return dv_all, pred_all, sigma_all
end

# (dv, pred, sigma_pred) using η_pop.
function _collect_pred_series(
        dm::DataModel, obs_name::Symbol,
        θ::ComponentArray, η_pop::Vector; kwargs...
    )
    return _collect_series(dm, obs_name, θ, η_pop; want_sigma = true, kwargs...)
end

# (dv, ipred) using EBEs.
function _collect_ipred_series(
        dm::DataModel, obs_name::Symbol,
        θ::ComponentArray, η_ebe::Vector; kwargs...
    )
    dv_all, ipred_all, _ = _collect_series(
        dm, obs_name, θ, η_ebe; want_sigma = false, kwargs...
    )
    return dv_all, ipred_all
end

# Panel specs for a possibly multivariate observable: `(marginal_idx, label)` pairs.
# Scalar observables yield a single `(nothing, "y")` panel.
function _marginal_panels(dm::DataModel, obs_name::Symbol)
    (is_mv, n) = _obs_multivariate_info(dm, obs_name)
    is_mv || return [(nothing, string(obs_name))], 1
    return [(m, _marginal_label(obs_name, m)) for m in 1:n], n
end
