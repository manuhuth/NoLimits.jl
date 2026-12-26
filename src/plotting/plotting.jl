export PlotCache
export PlotStyle
export build_plot_cache
export plot_data
export plot_observed_profiles
export plot_fits
export plot_fits_comparison
export plot_multistart_waterfall
export plot_multistart_fixed_effect_variability
export plot_em_trajectories
export plot_hidden_states
export plot_emission_distributions

using ComponentArrays
using Distributions
using MCMCChains
using OrdinaryDiffEq
using Random
using SciMLBase
using Statistics

"""
    PlotStyle(; color_primary, color_secondary, color_accent, color_dark,
               color_density, color_reference, font_family,
               font_size_title, font_size_label, font_size_tick, font_size_legend,
               font_size_annotation, line_width_primary, line_width_secondary,
               comparison_default_linestyle, comparison_line_styles, marker_size,
               marker_size_small, marker_alpha, marker_stroke_width,
               marker_size_pmf, marker_stroke_width_pmf,
               base_subplot_width, base_subplot_height, figure_padding)

Visual style configuration for all NoLimits plotting functions.

All plotting functions accept a `style::PlotStyle` keyword argument. Construct a
`PlotStyle()` with the defaults and override individual fields as needed.

# Keyword Arguments
- `color_primary::String`: main series color (default: `"#0072B2"` — blue).
- `color_secondary::String`: secondary series color (default: `"#E69F00"` — orange).
- `color_accent::String`: accent color (default: `"#009E73"` — green).
- `color_dark::String`: dark foreground color (default: `"#2C3E50"`).
- `color_density::String`: color for density bands (default: `"#E69F00"`).
- `color_reference::String`: reference line color (default: `"#2C3E50"`).
- `font_family::String`: font family for all text (default: `"Helvetica"`).
- `font_size_title`, `font_size_label`, `font_size_tick`, `font_size_legend`,
  `font_size_annotation`: font sizes in points, applied uniformly across all plots
  (defaults: 16, 14, 12, 11, 10).
- `line_width_primary`, `line_width_secondary`: line widths in pixels.
- `comparison_default_linestyle`, `comparison_line_styles`: line style overrides for
  `plot_fits_comparison`.
- `marker_size`, `marker_size_small`, `marker_alpha`, `marker_stroke_width`: marker
  appearance for continuous outcomes. Sizes are in Makie screen units (px at
  `px_per_unit = 1`).
- `marker_size_pmf`, `marker_stroke_width_pmf`: marker appearance for discrete outcomes,
  in the same Makie screen units.
- `figure_padding::Int`: outer padding around the figure in px (default: `10`).
"""
Base.@kwdef struct PlotStyle
    color_primary::String = "#0072B2"
    color_secondary::String = "#E69F00"
    color_accent::String = "#009E73"
    color_dark::String = "#2C3E50"
    color_density::String = "#E69F00"
    color_reference::String = "#2C3E50"

    font_family::String = "Helvetica"
    font_size_title::Int = 16
    font_size_label::Int = 14
    font_size_tick::Int = 12
    font_size_legend::Int = 11
    font_size_annotation::Int = 10

    line_width_primary::Float64 = 2.0
    line_width_secondary::Float64 = 1.5
    comparison_default_linestyle::Symbol = :solid
    comparison_line_styles::Dict{String, Symbol} = Dict{String, Symbol}()
    marker_size::Int = 10
    marker_size_small::Int = 6
    marker_alpha::Float64 = 0.7
    marker_stroke_width::Float64 = 0.5
    marker_size_pmf::Int = 12
    marker_stroke_width_pmf::Float64 = 1.2

    base_subplot_width::Int = 350
    base_subplot_height::Int = 280

    figure_padding::Int = 10
end

const COLOR_PRIMARY = "#0072B2"
const COLOR_SECONDARY = "#E69F00"
const COLOR_ACCENT = "#009E73"
const COLOR_DARK = "#2C3E50"
const COLOR_ERROR = "#D55E00"
const COLOR_CI = "#56B4E9"
const COLOR_REFERENCE = "#2C3E50"

const DEFAULT_PLOT_COLS = 3
const MIN_FIGURE_WIDTH = 400
const MAX_FIGURE_WIDTH = 1800
const MIN_FIGURE_HEIGHT = 300
const MAX_FIGURE_HEIGHT = 2400
const DEFAULT_DPI = 300

# Shared option validators. Boundary values used to surface as InexactError / invalid
# GenericMemory size / empty-reduction errors from deep inside layout, histogram and KDE
# helpers (#210, #216).
function _check_positive_int(v, name::AbstractString)
    (v isa Integer && v >= 1) ||
        error("$(name) must be an integer >= 1; got $(v).")
    return nothing
end

function _check_positive(v, name::AbstractString)
    (v isa Real && isfinite(v) && v > 0) ||
        error("$(name) must be a finite positive number; got $(v).")
    return nothing
end

function _check_unit_interval(v, name::AbstractString)
    (v isa Real && isfinite(v) && 0 <= v <= 1) ||
        error("$(name) must be a finite number in [0, 1]; got $(v).")
    return nothing
end

# Sorted percentiles for VPC bands and MCMC quantile bands; duplicates are rejected (#545).
function _sorted_percent_levels(v, name::AbstractString)
    q = sort(Float64.(collect(v)))
    (length(q) >= 2 && allunique(q) && all(0 .<= q .<= 100)) ||
        error("$(name) must be at least two distinct values in [0,100]; got $(v).")
    return q
end

# Smallest default share of `base_subplot_width/height` a panel gets: the MAX_FIGURE_*
# caps must not squeeze many rows/columns into unreadable strips (e.g. 50 individuals at
# `ncols = 1` gave 2400 / 50 = 48 px per panel including its title).
const MIN_PANEL_SCALE = 0.5

# Ticks of a [0, 1] axis (PIT values, uniform quantiles). Short end labels ("0", "1")
# keep the labels of neighbouring facets, whose x ranges end and start at the shared
# column edge, from running into each other ("1.00.0").
const UNIT_INTERVAL_TICKS = ([0.0, 0.5, 1.0], ["0", "0.5", "1"])

"""
    calculate_plot_size(nplots, ncols, style = PlotStyle()) -> (width, height)

Default figure size for `nplots` panels on an `ncols`-wide grid: each panel gets
`base_subplot_width x base_subplot_height` of `style`, scaled down for many panels, and
the figure is clamped to `MIN/MAX_FIGURE_WIDTH/HEIGHT`. The maximum yields where it would
make a panel smaller than `MIN_PANEL_SCALE` of the base size, so a long panel column grows
instead of shrinking each panel. Explicit sizes (`kwargs_layout = (; size = ...)`) are
used as given. Fonts of figures larger than `FONT_REFERENCE_EXTENT` units are enlarged
by `_font_scale` so they stay readable when the figure is viewed scaled down.
"""
function calculate_plot_size(nplots::Int, ncols::Int, style::PlotStyle = PlotStyle())
    _check_positive_int(nplots, "nplots")
    _check_positive_int(ncols, "ncols")
    ncols = min(ncols, nplots)
    nrows = ceil(Int, nplots / ncols)
    scale = nplots <= 4 ? 1.0 :
        nplots <= 9 ? 0.95 : nplots <= 16 ? 0.85 : nplots <= 25 ? 0.75 : 0.65
    width = round(Int, ncols * style.base_subplot_width * scale)
    height = round(Int, nrows * style.base_subplot_height * scale)
    width = clamp(width, MIN_FIGURE_WIDTH, MAX_FIGURE_WIDTH)
    height = clamp(height, MIN_FIGURE_HEIGHT, MAX_FIGURE_HEIGHT)
    width = max(width, round(Int, ncols * style.base_subplot_width * MIN_PANEL_SCALE))
    height = max(height, round(Int, nrows * style.base_subplot_height * MIN_PANEL_SCALE))
    return (width, height)
end

# Font scaling of large figures. A figure is usually viewed scaled to fit a screen or a
# page column, so the style's font sizes (meant for a figure of about
# FONT_REFERENCE_EXTENT units) shrink with its largest dimension. `_font_scale` enlarges
# them for larger figures, by the square root of the size ratio and at most
# MAX_FONT_SCALE, so text and legends stay readable without crowding small panels.
const FONT_REFERENCE_EXTENT = 800
const MAX_FONT_SCALE = 1.5

"""
    _font_scale(width, height) -> Float64

Factor applied to the style's font sizes (and legend patches) of a `width x height`
figure: `clamp(sqrt(max(width, height) / FONT_REFERENCE_EXTENT), 1, MAX_FONT_SCALE)`.
"""
_font_scale(width::Real, height::Real) =
    clamp(sqrt(max(Float64(width), Float64(height)) / FONT_REFERENCE_EXTENT), 1.0, MAX_FONT_SCALE)

function default_axis_kwargs(style::PlotStyle = PlotStyle())
    return (
        xgridvisible = false,
        ygridvisible = true,
        ygridcolor = (:gray, 0.3),
        ygridwidth = 0.5,
        titlesize = style.font_size_title,
        xlabelsize = style.font_size_label,
        ylabelsize = style.font_size_label,
        xticklabelsize = style.font_size_tick,
        yticklabelsize = style.font_size_tick,
    )
end

# Uniform-bin histogram (centers/heights/width) so the drawing layer can size axes
# without reading rendered series back; normalization ∈ (:probability, :pdf, :none).
# The bins span the data range, or the fixed interval `range = (lo, hi)` (e.g. (0, 1) for
# PIT values); values outside a fixed range fall into the first/last bin.
function _histogram_xy(
        vals::AbstractVector{<:Real}; bins::Int, normalization::Symbol, range = nothing
    )
    _check_positive_int(bins, "bins")
    vals = filter(isfinite, vals)
    n = length(vals)
    n == 0 &&
        error("Cannot build a histogram: no finite values remain after dropping missing/NaN/Inf entries.")
    lo, hi = range === nothing ? extrema(vals) : (Float64(range[1]), Float64(range[2]))
    if lo == hi
        lo -= 0.5
        hi += 0.5
    end
    edges = Base.range(lo, hi; length = bins + 1)
    binwidth = step(edges)
    counts = zeros(Int, bins)
    for v in vals
        k = searchsortedlast(edges, v)
        k = clamp(k, 1, bins)
        counts[k] += 1
    end
    heights = if normalization == :probability
        counts ./ n
    elseif normalization == :pdf
        counts ./ (n * binwidth)
    elseif normalization == :none
        float.(counts)
    else
        throw(ArgumentError("normalization must be :probability, :pdf, or :none, got $(normalization)"))
    end
    centers = [(edges[i] + edges[i + 1]) / 2 for i in 1:bins]
    return (centers = centers, heights = heights, width = binwidth)
end

function _axis_label(label)
    s = strip(string(label))
    isempty(s) && return s
    s = replace(s, "_" => " ")
    low = lowercase(s)
    if low == "t" || low == "time"
        return "Time"
    elseif low == "id"
        return "ID"
    end
    words = Base.split(s, ' ')
    words = [isempty(w) ? w : uppercasefirst(w) for w in words]
    return join(words, " ")
end

const _SAVE_EXTENSIONS = (".png", ".pdf", ".svg", ".eps")

function _ensure_save_path(save_path::Union{Nothing, String})
    save_path === nothing && return nothing
    isempty(save_path) && throw(ArgumentError("save_path is empty; pass a file name ending in one of $(join(_SAVE_EXTENSIONS, ", "))."))
    root, ext = splitext(save_path)
    if isempty(ext)
        save_path = root * ".png"
        ext = ".png"
    end
    lowercase(ext) in _SAVE_EXTENSIONS ||
        throw(ArgumentError("save_path extension $(ext) is not supported; use one of $(join(_SAVE_EXTENSIONS, ", "))."))
    # FileIO only recognises lower-case extensions (#472).
    save_path = root * lowercase(ext)
    dir = dirname(save_path)
    # An empty dirname means a bare filename in the current directory.
    isempty(dir) || isdir(dir) || error("save_path directory does not exist: $(dir)")
    return save_path
end

function _normalize_top_level_parameter_selection(sel, argname::String)
    sel === nothing && return nothing
    out = Symbol[]
    if sel isa Symbol
        push!(out, sel)
    elseif sel isa AbstractString
        push!(out, Symbol(sel))
    elseif sel isa AbstractVector
        for x in sel
            if x isa Symbol
                push!(out, x)
            elseif x isa AbstractString
                push!(out, Symbol(x))
            else
                error("$(argname) entries must be Symbol or String. Got $(typeof(x)).")
            end
        end
    else
        error("$(argname) must be a Symbol, String, vector of Symbol/String, or nothing.")
    end
    return Set(out)
end

function _flatten_param_with_labels(name::Symbol, val)
    labels = String[]
    vals = Float64[]

    if val isa Number
        push!(labels, string(name))
        push!(vals, float(val))
        return labels, vals
    end
    if val isa AbstractMatrix
        for r in axes(val, 1)
            for c in axes(val, 2)
                push!(labels, string(name, "[", r, ",", c, "]"))
                push!(vals, float(val[r, c]))
            end
        end
        return labels, vals
    end
    if val isa AbstractVector
        for j in eachindex(val)
            push!(labels, string(name, "[", j, "]"))
            push!(vals, float(val[j]))
        end
        return labels, vals
    end
    error("Unsupported parameter container for $(name): $(typeof(val)).")
end

# A cache fixes params, constants_re, the DataModel and the ODE solutions; passing them
# next to it was silently ignored (#475). Posterior-draw fits do not read the cache.
function _check_cache_overrides(
        fn::AbstractString, cache, params, constants_re, dm_conflict::Bool = false;
        ode_args = nothing, ode_kwargs = nothing
    )
    cache === nothing && return nothing
    bad = String[]
    isempty(params) || push!(bad, "params")
    isempty(constants_re) || push!(bad, "constants_re")
    dm_conflict && push!(bad, "dm")
    isempty(something(ode_args, ())) || push!(bad, "ode_args")
    isempty(something(ode_kwargs, ())) || push!(bad, "ode_kwargs")
    isempty(bad) || throw(
        ArgumentError(
            "$(fn): $(join(bad, ", ")) cannot be combined with cache, which fixes them; pass them to build_plot_cache instead."
        )
    )
    return nothing
end

_cache_dm_conflict(dm, cache) = cache !== nothing && dm !== nothing && dm !== cache.dm

# Without `dm`, a call with a cache uses the data the cache was built for.
_cache_dm(res::FitResult, dm, cache) = _get_dm(
    res, dm === nothing && cache !== nothing && !_is_posterior_draw_fit(res) ? cache.dm : dm
)

function _warn_unused_cache(fn::AbstractString, res::FitResult, cache)
    cache !== nothing && _is_posterior_draw_fit(res) &&
        @warn "$(fn): a posterior-draw fit does not use `cache`, nor its `params`, `constants_re`, `dm`, `mcmc_draws` and `mcmc_warmup`; pass these to $(fn) itself."
    return nothing
end

# Solver options of the fit, for the solves of the diagnostics.
_fit_ode_options(res::FitResult) = (;
    ode_args = _fit_kw(res, :ode_args, ()),
    ode_kwargs = _as_namedtuple(_fit_kw(res, :ode_kwargs, NamedTuple())),
)

# Component name `b_k` (as in UQ results: the k-th entry of vec(b)) split into
# (:b, k), or `nothing`. Shared by the plot parameter selections (#475).
function _split_component_name(s::Symbol)
    m = match(r"^(.+)_(\d+)$", string(s))
    return m === nothing ? nothing : (Symbol(m.captures[1]), parse(Int, m.captures[2]))
end

# Block name => component indices (`nothing` = whole block) for a selection of block
# names (`b`) and component names (`b_k`); `nothing` when `sel` is `nothing`.
# `blocklen(b)`, when given, bounds k so that `b_9` of a 2-element block is rejected.
function _resolve_component_selection(
        sel, blocks::AbstractVector{Symbol}, argname::String, blocklen = nothing
    )
    sel === nothing && return nothing
    out = Dict{Symbol, Union{Nothing, Vector{Int}}}()
    unknown = Symbol[]
    for s in sel
        if s in blocks
            out[s] = nothing
            continue
        end
        bk = _split_component_name(s)
        if bk === nothing || !(bk[1] in blocks) ||
                (blocklen !== nothing && !(1 <= bk[2] <= blocklen(bk[1])))
            push!(unknown, s)
        elseif !haskey(out, bk[1])
            out[bk[1]] = [bk[2]]
        elseif out[bk[1]] !== nothing
            push!(out[bk[1]], bk[2])
        end
    end
    isempty(unknown) ||
        error("Unknown $(argname) names: $(unknown). Known names: $(collect(blocks)), or b_k for the k-th component of a block b.")
    return out
end

# vec() index of each entry in `_flatten_param_with_labels` order.
_flat_linear_indices(val) = val isa AbstractMatrix ?
    [LinearIndices(val)[r, c] for r in axes(val, 1) for c in axes(val, 2)] :
    collect(1:length(val))

function _multistart_data_model(res::MultistartFitResult, dm::Union{Nothing, DataModel})
    dm !== nothing && return dm
    dm_res = get_data_model(res)
    dm_res === nothing &&
        error("This multistart result does not store a DataModel; pass dm=... explicitly.")
    return dm_res
end

"""
    PlotCache{S, O, P, R}

Pre-computed plotting cache for efficient repeated rendering of model predictions.

Create via [`build_plot_cache`](@ref) and pass to `plot_fits` via the `cache` keyword
argument to avoid re-solving the ODE or re-evaluating formulas on each call.
"""
struct PlotCache{S, O, P, R}
    sols::Vector{S}
    obs_dists::O
    params::P
    random_effects::R
    dm::DataModel
end

# Apply HMM forward-filter step for one observable column.
# Updates hmm_priors[col] in-place and returns the distribution conditioned on past observations.
function _apply_hmm_filter!(hmm_priors::Dict{Symbol, Any}, col::Symbol, dist, y_val)
    _is_hmm_dist(dist) || return dist
    prior = get(hmm_priors, col, nothing)
    dist_filtered = _hmm_with_prior(dist, prior)
    if y_val === missing
        hmm_priors[col] = probabilities_hidden_states(dist_filtered)
    else
        hmm_priors[col] = posterior_hidden_states(dist_filtered, y_val)
    end
    return dist_filtered
end

# Outcome distribution of row `j` from `dist_at(k)` (row k). An HMM outcome is filtered
# on the observations of rows 1..j-1, as in the plot cache and the residuals.
function _hmm_filtered_row_dist(dist_at, j::Int, yvals, obs_name::Symbol)
    d = dist_at(j)
    _is_hmm_dist(d) || return d
    hmm_priors = Dict{Symbol, Any}()
    for k in 1:(j - 1)
        _apply_hmm_filter!(hmm_priors, obs_name, dist_at(k), yvals[k])
    end
    return _apply_hmm_filter!(hmm_priors, obs_name, d, yvals[j])
end

@inline function _plot_with_infusion(f!, infusion_rates)
    infusion_rates === nothing && return f!
    return function (du, u, p, t)
        f!(du, u, p, t)
        @inbounds for i in eachindex(infusion_rates)
            du[i] += infusion_rates[i]
        end
        return nothing
    end
end

function _apply_param_overrides(θ::ComponentArray, overrides::NamedTuple)
    isempty(keys(overrides)) && return θ
    θ_use = deepcopy(θ)
    for name in keys(overrides)
        hasproperty(θ_use, name) ||
            error("Parameter override includes unknown fixed effect $(name).")
        setproperty!(θ_use, name, getfield(overrides, name))
    end
    return θ_use
end

@inline _is_posterior_draw_fit(res::FitResult) = (
    get_result(res) isa MCMCResult ||
        get_result(res) isa VIResult
)

function _with_posterior_warmup(res::FitResult, mcmc_warmup::Union{Nothing, Int})
    mcmc_warmup === nothing && return res
    # A negative warmup produced a BoundsError when the draws were sliced, and one larger
    # than the chain was accepted silently (#223).
    mcmc_warmup >= 0 ||
        error("mcmc_warmup must be >= 0; got $(mcmc_warmup).")
    get_result(res) isa MCMCResult || return res
    let n_iter = size(get_chain(res), 1)
        mcmc_warmup < n_iter ||
            error("mcmc_warmup=$(mcmc_warmup) leaves no post-warmup draws: the chain has $(n_iter) iterations. Use a warmup below $(n_iter).")
    end
    conv = get_diagnostics(res).convergence
    conv = merge(conv, (n_adapt = mcmc_warmup,))
    return FitResult(
        get_method(res), get_result(res), get_summary(res),
        FitDiagnostics(
            get_diagnostics(res).timing, get_diagnostics(res).optimizer, conv,
            get_diagnostics(res).notes
        ),
        get_data_model(res), get_fit_args(res), get_fit_kwargs(res)
    )
end

function _solve_dense_individual(
        dm::DataModel,
        ind::Individual,
        θ::ComponentArray,
        η_ind::ComponentArray;
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple()
    )
    sol, compiled = _solve_dense_individual(dm, ind, θ, η_ind, get_tspan(ind); ode_args, ode_kwargs)
    # A parameter-dependent formula time (`x(t + τ)`) past the span end would raise a
    # DomainError on the dense grid; solve up to the end it needs instead (#533).
    _needs_offset_probe(get_model(dm)) || return sol, compiled
    acc = _sol_accessors_with_crossings(get_model(dm), sol, compiled, θ, η_ind, get_const_cov(ind); tend = last(get_tspan(ind)))
    t1 = _formula_offset_end(dm, ind, θ, η_ind, acc)
    t1 === nothing && return sol, compiled
    tspan = promote(first(get_tspan(ind)), t1)
    return _solve_dense_individual(dm, ind, θ, η_ind, tspan; ode_args, ode_kwargs)
end

function _solve_dense_individual(
        dm::DataModel,
        ind::Individual,
        θ::ComponentArray,
        η_ind::ComponentArray,
        tspan::Tuple;
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple()
    )
    model = get_model(dm)
    pre = calculate_prede(model, θ, η_ind, get_const_cov(ind))
    events = _private_event_callbacks(get_callbacks(ind))
    compiled, u0, cb, infusion_rates = _solve_preamble(
        dm, ind, θ, η_ind, pre, get_helper_funs(model), get_model_funs(model), events
    )
    f! = get_de_f!(get_de(model))
    infusion_rates === nothing || (f! = _plot_with_infusion(f!, infusion_rates))
    if _has_ss(events)
        i = findfirst(x -> x === ind, get_individuals(dm))
        u0 = _ss_start_output(dm, i, compiled, u0, events, ode_args, ode_kwargs)
    end
    plan = get_closed_form_plan(dm)
    if is_cf_eligible(plan) && _de_states(compiled) === nothing &&
            (_cf_is_whole(plan) || cb === nothing) && !_has_ss(events)
        solver_cfg = get_solver_config(model)
        cf_alg = _resolve_ode_alg(solver_cfg.alg, dm)
        sol = _cf_dispatch_solve(
            model, compiled, u0, tspan, nothing, plan,
            events, cf_alg, solver_cfg.args,
            _ode_solve_kwargs(solver_cfg.kwargs, ode_kwargs, NamedTuple()), solver_cfg;
            tstops = get_tstops(ind), knots = _get_knots(ind)
        )
        sol !== nothing && return sol, compiled
    end
    # Dynamic-covariate knots as problem-level tstops, as in the likelihood solve (#309).
    prob = ODEProblem(f!, u0, tspan, compiled; tstops = get_tstops(ind), maxiters = _ode_maxiters(ind))
    solver_cfg = get_solver_config(model)
    alg = _resolve_ode_alg(solver_cfg.alg, dm)
    solve_kwargs = _ode_solve_kwargs(solver_cfg.kwargs, ode_kwargs, (dense = true,))
    fb = solver_cfg.fallback_alg
    if infusion_rates !== nothing
        alg = _eager_interpolant(alg)
        fb === nothing || (fb = _eager_interpolant(fb))
    end
    sc = solver_cfg.stiffness_check
    reset! = events === nothing ? nothing :
        _CrossingReset((), Base.RefValue{Bool}[], (), events)
    if cb === nothing
        sol = _solve_with_fallback(
            prob, alg, fb, (solver_cfg.args..., ode_args...), reset!;
            stiffness_check = sc, fallback_kwargs = solver_cfg.fallback_kwargs, solve_kwargs...
        )
    else
        sol = _solve_with_fallback(
            prob, alg, fb, (solver_cfg.args..., ode_args...), reset!;
            stiffness_check = sc, fallback_kwargs = solver_cfg.fallback_kwargs, solve_kwargs..., callback = cb
        )
    end
    SciMLBase.successful_retcode(sol) ||
        _nan_if_failed!(sol, findfirst(x -> x === ind, get_individuals(dm)))
    return sol, compiled
end

# Rebuild the compiled DE parameters for a cached (dense) solution and wrap it in
# crossing-aware solution accessors. Callers guard on `get_de(...) !== nothing` before
# fetching the cached solution, so this assumes the model has a DE.
function _sol_accessors_from_cached(dm::DataModel, ind::Individual, sol, θ, η_ind)
    compiled = get_de_compiler(get_de(get_model(dm)))(
        (;
            fixed_effects = θ,
            random_effects = η_ind,
            constant_covariates = get_const_cov(ind),
            varying_covariates = merge(
                (t = get_vary(get_series(ind)).t[1],), get_dyn(get_series(ind))
            ),
            helpers = get_helper_funs(get_model(dm)),
            model_funs = get_model_funs(get_model(dm)),
            preDE = calculate_prede(get_model(dm), θ, η_ind, get_const_cov(ind)),
        )
    )
    return _sol_accessors_with_crossings(
        get_model(dm), sol, compiled, θ, η_ind, get_const_cov(ind); tend = last(get_tspan(ind))
    )
end

function _mcmc_param_means(
        chain::Chains;
        n_adapt::Int = 0,
        max_draws::Int = typemax(Int),
        rng::AbstractRNG = _default_rng(),
        draw_idxs = nothing
    )
    max_draws >= 1 || error("max_draws must be >= 1.")
    names_all = _chain_param_names(chain)
    vals = _chain_array3(chain)
    draw_idxs === nothing && (draw_idxs = _mcmc_draw_indices(chain, n_adapt, max_draws, rng))
    isempty(draw_idxs) && error("No MCMC draws available after warmup.")
    means = zeros(Float64, length(names_all))
    for (it, c) in draw_idxs
        means .+= view(vals, it, :, c)
    end
    means ./= length(draw_idxs)
    return Dict{Symbol, Float64}((names_all[i] => means[i]) for i in eachindex(names_all))
end

# Probe `lookup` with every accepted spelling of a coordinate key (see
# `_chain_key_variants`), so MCMCChains' "name[1, 1]" matches the flat "name[1,1]".
@inline function _lookup_coord(lookup, key::AbstractString)
    for k in _chain_key_variants(key)
        v = lookup(k)
        v === nothing || return v
    end
    return nothing
end

function _missing_posterior_coord(source::AbstractString, key::AbstractString)
    throw(
        ArgumentError(
            "$(source) has no coordinate `$(key)`. Substituting the model's initial " *
                "value would mix posterior and initial parameters silently. Pass the " *
                "parameter through `constants=` if it was pinned during the fit."
        )
    )
end

# A structured RealLiePSDMatrix is sampled on its free coordinates `name[1..d]` (#532):
# rebuild the matrix from them. `nothing` for other blocks, or when the coordinates are
# absent (a chain saved before that change holds the dense entries instead).
function _structured_lie_from_coords(spec::TransformSpec, name::Symbol, lookup)
    (spec.kind === :lie && spec.lie !== nothing) || return nothing
    d = length(spec.lie.free_idx)
    z = Vector{Float64}(undef, d)
    for k in 1:d
        v = _lookup_coord(lookup, string(name, "[", k, "]"))
        v === nothing && return nothing
        z[k] = v
    end
    return _liepsd_inverse_layout(z, spec.lie)
end

# Posterior mean of each structured RealLiePSDMatrix block: the mean of the matrices Σ(z_i)
# over the draws (#561), mapped back into the structured set when eigenvalues are pinned.
# Σ at the mean of z is not a posterior mean. `col(key)` is the column of coordinate `key`
# (or `nothing`), `row(i)` is draw i; names in `skip` and blocks whose coordinates are
# absent (a chain saved before #532) are left out.
function _structured_lie_means(dm::DataModel, col, row, n::Int, skip::NamedTuple)
    fe = get_fixed(get_model(dm))
    spec_map = _spec_map(fe)
    out = Pair{Symbol, Any}[]
    for name in get_names(fe)
        spec = spec_map[name]
        lay = spec.lie
        (spec.kind === :lie && lay !== nothing && !haskey(skip, name)) || continue
        cols = [_lookup_coord(col, string(name, "[", k, "]")) for k in eachindex(lay.free_idx)]
        any(isnothing, cols) && continue
        Σ = sum(i -> _liepsd_inverse_layout(Float64.(row(i)[Int.(cols)]), lay), 1:n) ./ n
        any(<=(lay.n), lay.fixed_idx) &&
            (Σ = _liepsd_inverse_layout(_liepsd_forward_layout(Σ, lay), lay))
        push!(out, name => Σ)
    end
    return NamedTuple(out)
end

# Reconstruct a fixed-effect ComponentArray coordinate-by-coordinate. `lookup(key)`
# maps a coordinate key string ("name" for scalars, "name[i,j]" for array elements) to
# its value, or `nothing` when absent. Names in `overrides` bypass the lookup (constants
# are pinned, not sampled, so they never appear in a chain); anything else missing is a
# name/layout mismatch and raises. Shared by the MCMC/VI mean and draw paths.
function _coordwise_fixed_from_means(
        dm::DataModel, source::AbstractString, lookup;
        overrides::NamedTuple = NamedTuple()
    )
    fe_names = get_names(get_fixed(get_model(dm)))
    θ0_u = get_θ0_untransformed(get_fixed(get_model(dm)))
    spec_map = _spec_map(get_fixed(get_model(dm)))
    pairs = Pair{Symbol, Any}[]
    for name in fe_names
        if haskey(overrides, name)
            push!(pairs, name => getfield(overrides, name))
            continue
        end
        v = _lookup_coord(lookup, string(name))
        Σ = v === nothing ? _structured_lie_from_coords(spec_map[name], name, lookup) : nothing
        if v !== nothing
            push!(pairs, name => v)
        elseif Σ !== nothing
            push!(pairs, name => Σ)
        else
            val0 = getproperty(θ0_u, name)
            if val0 isa AbstractArray
                vals = similar(val0, Float64)
                for idx in CartesianIndices(val0)
                    idx_txt = join(Tuple(idx), ",")
                    ve = _lookup_coord(lookup, string(name, "[", idx_txt, "]"))
                    ve === nothing && _missing_posterior_coord(
                        source, string(name, "[", idx_txt, "]")
                    )
                    vals[idx] = ve
                end
                push!(pairs, name => vals)
            else
                _missing_posterior_coord(source, string(name))
            end
        end
    end
    return ComponentArray(NamedTuple(pairs))
end

# Per-RE metadata for the plotting posterior/default-mean reconstructions: the free
# grouping levels (those not pinned by `fixed_maps`), the RE dimension, and `dists`, the
# distribution of each free level built from the constant covariates of the level's first
# individual. `dist` is the first level's. RE with no free levels get dim 1 and `nothing`.
function _re_free_meta(
        dm::DataModel, θ::ComponentArray, fixed_maps, re_names,
        dists_builder, model_funs, helpers
    )
    re_values = get_re_values(get_re_group_info(dm))
    meta = Dict{Symbol, NamedTuple}()
    for re in re_names
        levels_all = getfield(re_values, re)
        fixed = haskey(fixed_maps, re) ? getfield(fixed_maps, re) : Dict{Any, Any}()
        levels_free = Any[]
        for lvl in levels_all
            haskey(fixed, lvl) && continue
            push!(levels_free, lvl)
        end
        if isempty(levels_free)
            meta[re] = (levels_free = levels_free, dim = 1, dist = nothing, dists = Dict{Any, Any}())
            continue
        end
        free_set = Set{Any}(levels_free)
        dists = Dict{Any, Any}()
        for ind in get_individuals(dm)
            g = getfield(get_re_groups(ind), re)
            for lvl in (g isa AbstractVector ? g : (g,))
                (lvl in free_set && !haskey(dists, lvl)) || continue
                dists[lvl] = getproperty(
                    dists_builder(θ, get_const_cov(ind), model_funs, helpers), re
                )
            end
        end
        dist = dists[first(levels_free)]
        dim = dist isa Distributions.UnivariateDistribution ? 1 : length(dist)
        meta[re] = (levels_free = levels_free, dim = dim, dist = dist, dists = dists)
    end
    return meta
end

function _mcmc_fixed_means(
        res::FitResult,
        dm::DataModel;
        max_draws::Int = typemax(Int),
        rng::AbstractRNG = _default_rng(),
        overrides::NamedTuple = NamedTuple()
    )
    chain = get_chain(res)
    n_adapt = _mcmc_warmup(res)
    max_draws >= 1 || error("max_draws must be >= 1.")
    draw_idxs = _mcmc_draw_indices(chain, n_adapt, max_draws, rng)
    means = _mcmc_param_means(chain; draw_idxs = draw_idxs)
    vals = _chain_array3(chain)
    col_of = _mcmc_param_index_map(chain)
    lie = _structured_lie_means(
        dm, key -> get(col_of, Symbol(key), nothing),
        i -> view(vals, draw_idxs[i][1], :, draw_idxs[i][2]), length(draw_idxs), overrides
    )
    θ = _coordwise_fixed_from_means(
        dm, "MCMC chain",
        key -> (sym = Symbol(key); haskey(means, sym) ? means[sym] : nothing);
        overrides = merge(lie, overrides)
    )
    return θ, chain
end

function _vi_param_means(
        res::FitResult;
        max_draws::Int = typemax(Int),
        rng::AbstractRNG = _default_rng()
    )
    n_draws = max_draws == typemax(Int) ? 1000 : Int(max_draws)
    n_draws >= 1 || error("max_draws must be >= 1.")
    raw = sample_posterior(res; n_draws = n_draws, rng = rng, return_names = true)
    draws = raw.draws
    names = raw.names
    means = vec(mean(draws; dims = 1))
    return Dict{Symbol, Float64}(
            (Symbol(string(names[i])) => Float64(means[i]))
            for i in eachindex(names)
        ), raw
end

function _vi_fixed_means(
        res::FitResult,
        dm::DataModel;
        max_draws::Int = typemax(Int),
        rng::AbstractRNG = _default_rng(),
        overrides::NamedTuple = NamedTuple()
    )
    means, raw = _vi_param_means(res; max_draws = max_draws, rng = rng)
    col_of = Dict(Symbol(string(n)) => i for (i, n) in enumerate(raw.names))
    lie = _structured_lie_means(
        dm, key -> get(col_of, Symbol(key), nothing),
        i -> view(raw.draws, i, :), size(raw.draws, 1), overrides
    )
    θ = _coordwise_fixed_from_means(
        dm, "VI posterior",
        key -> (sym = Symbol(key); haskey(means, sym) ? means[sym] : nothing);
        overrides = merge(lie, overrides)
    )
    return θ, nothing
end

# Constants were pinned during the fit and never sampled, so they default to the overrides.
function _posterior_fixed_means(
        res::FitResult,
        dm::DataModel;
        max_draws::Int = typemax(Int),
        rng::AbstractRNG = _default_rng(),
        overrides::NamedTuple = _fit_kw(res, :constants, NamedTuple())
    )
    if get_result(res) isa MCMCResult
        return _mcmc_fixed_means(
            res, dm; max_draws = max_draws, rng = rng, overrides = overrides
        )
    elseif get_result(res) isa VIResult
        return _vi_fixed_means(
            res, dm; max_draws = max_draws, rng = rng, overrides = overrides
        )
    end
    return get_params(res; scale = :untransformed), nothing
end

function _mcmc_warmup(res::FitResult)
    diag = get_diagnostics(res)
    conv = hasproperty(diag, :convergence) ? getproperty(diag, :convergence) : NamedTuple()
    return hasproperty(conv, :n_adapt) ? getproperty(conv, :n_adapt) : 0
end

# Post-warmup `(iteration, chain)` pairs; the warmup is dropped from every chain.
function _mcmc_draw_indices(chain::Chains, n_adapt::Int, max_draws::Int, rng::AbstractRNG)
    n_iter = size(chain, 1)
    n_chains = size(chain, 3)
    n_adapt < n_iter || throw(
        ArgumentError(
            "The stored MCMC chain has $(n_iter) iteration(s) of which $(n_adapt) are " *
                "warmup, so no posterior draw is available. Reduce the warmup or store " *
                "more iterations."
        )
    )
    idxs = [(it, c) for c in 1:n_chains for it in (n_adapt + 1):n_iter]
    n_keep = min(length(idxs), max_draws)
    n_keep == length(idxs) && return idxs
    return idxs[Random.randperm(rng, length(idxs))[1:n_keep]]
end

# Name -> column of `_chain_array3(chain)`.
function _mcmc_param_index_map(chain::Chains)
    nms = _chain_param_names(chain)
    return Dict{Symbol, Int}((nms[i] => i) for i in eachindex(nms))
end

function _mcmc_param_value(vals, iter_idx::Int, var_idx::Int, chain_idx::Int)
    return vals[iter_idx, var_idx, chain_idx]
end

# Levels without a fixed value, per random effect, in the order of the chain columns `η_vals[i]`.
function _fit_re_levels(dm::DataModel, constants_re)
    fixed = _normalize_constants_re(dm, _as_namedtuple(constants_re); strict = false)
    values = get_re_values(get_re_group_info(dm))
    names = Tuple(get_re_names(get_random(get_model(dm))))
    return NamedTuple{names}(
        map(n -> [l for l in getfield(values, n) if !(haskey(fixed, n) && haskey(fixed[n], l))], names)
    )
end

function _mcmc_notes(dm::DataModel, notes, fit_kwargs)
    notes isa NamedTuple || return notes
    cre = get(fit_kwargs, :constants_re, NamedTuple())
    return merge((; re_levels = _fit_re_levels(dm, cre)), notes)
end

# The column of a level is that of the fit, not of the DataModel or `constants_re` of the call.
function _chain_re_levels(res::FitResult, dm::DataModel)
    notes = get_result(res).notes
    notes isa NamedTuple && haskey(notes, :re_levels) && return notes.re_levels
    # A result without stored levels: only the data of the fit give them.
    fp = _fit_kw(res, :data_fingerprint, nothing)
    dm_fit = get_data_model(res)
    of_fit(d) = d !== nothing && (fp === nothing ? d === dm_fit : fp == _data_fingerprint(d))
    of_fit(dm_fit) || (dm_fit = of_fit(dm) ? dm : nothing)
    dm_fit === nothing && error(
        "This MCMC result does not store the levels of its random effects, and the data of the fit are not available. Pass the DataModel of the fit, or refit."
    )
    return _fit_re_levels(dm_fit, _fit_kw(res, :constants_re, NamedTuple()))
end

_chain_columns(levels) = Dict{Any, Int}(l => i for (i, l) in enumerate(levels))

# Fixed levels of a call: those of the fit, which have no chain column, and those of the call.
function _chain_fixed_re(res::FitResult, dm::DataModel, constants_re::NamedTuple)
    a = _normalize_constants_re(dm, _as_namedtuple(_fit_kw(res, :constants_re, NamedTuple())); strict = false)
    b = _normalize_constants_re(dm, constants_re)
    return merge(a, NamedTuple(k => merge(get(a, k, Dict{Any, Any}()), v) for (k, v) in Base.pairs(b)))
end

function _mcmc_random_effects_means(
        res::FitResult,
        dm::DataModel,
        constants_re::NamedTuple,
        θ::ComponentArray;
        max_draws::Int = typemax(Int),
        rng::AbstractRNG = _default_rng()
    )
    chain = get_chain(res)
    n_adapt = _mcmc_warmup(res)
    means = _mcmc_param_means(chain; n_adapt = n_adapt, max_draws = max_draws, rng = rng)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return Vector{ComponentArray}(undef, length(get_individuals(dm)))

    fixed_maps = _chain_fixed_re(res, dm, constants_re)
    fit_levels = _chain_re_levels(res, dm)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))

    re_meta = _re_free_meta(dm, θ, fixed_maps, re_names, dists_builder, model_funs, helpers)
    level_means = Dict{Symbol, Dict{Any, Any}}()
    level_dims = Dict{Symbol, Int}()
    for re in re_names
        levels_free = re_meta[re].levels_free
        if isempty(levels_free)
            level_means[re] = Dict{Any, Any}()
            level_dims[re] = 1
            continue
        end
        dim = re_meta[re].dim
        level_dims[re] = dim
        re_map = Dict{Any, Any}()
        columns = _chain_columns(getfield(fit_levels, re))
        for lvl in levels_free
            i = get(columns, lvl, 0)
            i == 0 && error("The MCMC fit holds no draws of random effect $(re) for level $(lvl): it was not a level of the fit.")
            if dim == 1
                name = Symbol(string(re), "_vals[", i, "]")
                # A length-1 multivariate RE is sampled as a vector: `η_vals[i][1]`.
                name_mv = Symbol(string(re), "_vals[", i, "][1]")
                haskey(means, name) || (name = name_mv)
                haskey(means, name) || error("MCMC chain is missing random effect $(name).")
                re_map[lvl] = means[name]
            else
                vals = Vector{Float64}(undef, dim)
                for j in 1:dim
                    name = Symbol(string(re), "_vals[", i, ",", j, "]")
                    if !haskey(means, name)
                        name = Symbol(string(re), "_vals[", i, "][", j, "]")
                    end
                    haskey(means, name) ||
                        error("MCMC chain is missing random effect $(name).")
                    vals[j] = means[name]
                end
                re_map[lvl] = vals
            end
        end
        level_means[re] = re_map
    end

    η_vec = Vector{ComponentArray}(undef, length(get_individuals(dm)))
    for (i, ind) in enumerate(get_individuals(dm))
        nt_pairs = Pair{Symbol, Any}[]
        for re in re_names
            g = getfield(get_re_groups(ind), re)
            fixed = haskey(fixed_maps, re) ? getfield(fixed_maps, re) : Dict{Any, Any}()
            dim = get(level_dims, re, 1)
            if g isa AbstractVector
                if length(g) == 1
                    lvl = g[1]
                    if haskey(fixed, lvl)
                        v = fixed[lvl]
                    else
                        v = level_means[re][lvl]
                    end
                    push!(nt_pairs, re => (dim == 1 ? v : Vector{Float64}(v)))
                else
                    vals = dim == 1 ? Vector{Float64}(undef, length(g)) :
                        Vector{Vector{Float64}}(undef, length(g))
                    for (gi, lvl) in pairs(g)
                        if haskey(fixed, lvl)
                            v = fixed[lvl]
                        else
                            v = level_means[re][lvl]
                        end
                        vals[gi] = dim == 1 ? v : Vector{Float64}(v)
                    end
                    push!(nt_pairs, re => vals)
                end
            else
                if haskey(fixed, g)
                    v = fixed[g]
                else
                    v = level_means[re][g]
                end
                push!(nt_pairs, re => (dim == 1 ? v : Vector{Float64}(v)))
            end
        end
        η_vec[i] = ComponentArray(NamedTuple(nt_pairs))
    end
    return η_vec
end

# Assemble one individual's random-effects ComponentArray from its RE grouping
# values. `dims[re]` is the RE dimension; a level present in `fixed_maps[re]` is pinned
# to that value, otherwise `get_free_value(re, lvl, dim)` supplies it. Shared by the
# MCMC/VI posterior-draw reconstructions and the DataModel default-mean path.
function _assemble_individual_eta(ind, re_names, dims, fixed_maps, get_free_value)
    nt_pairs = Pair{Symbol, Any}[]
    for re in re_names
        fixed = haskey(fixed_maps, re) ? getfield(fixed_maps, re) : Dict{Any, Any}()
        dim = get(dims, re, 1)
        g = getfield(get_re_groups(ind), re)
        if g isa AbstractVector
            if length(g) == 1
                lvl = g[1]
                v = haskey(fixed, lvl) ? fixed[lvl] : get_free_value(re, lvl, dim)
                push!(nt_pairs, re => (dim == 1 ? v : Vector{Float64}(v)))
            else
                vals_re = dim == 1 ? Vector{Float64}(undef, length(g)) :
                    Vector{Vector{Float64}}(undef, length(g))
                for (gi, lvl) in pairs(g)
                    v = haskey(fixed, lvl) ? fixed[lvl] : get_free_value(re, lvl, dim)
                    vals_re[gi] = dim == 1 ? v : Vector{Float64}(v)
                end
                push!(nt_pairs, re => vals_re)
            end
        else
            v = haskey(fixed, g) ? fixed[g] : get_free_value(re, g, dim)
            push!(nt_pairs, re => (dim == 1 ? v : Vector{Float64}(v)))
        end
    end
    return ComponentArray(NamedTuple(nt_pairs))
end

# Per-RE map from a free level to its index within `levels_free` (used to look up the
# posterior coordinate for that level).
function _lvl_to_idx_by_re(re_names, re_meta)
    return Dict{Symbol, Dict{Any, Int}}(
        re => Dict{Any, Int}(
                re_meta[re].levels_free[i] => i
                for i in eachindex(re_meta[re].levels_free)
            )
            for re in re_names
    )
end

function _mcmc_drawn_params(
        res::FitResult,
        dm::DataModel,
        constants_re::NamedTuple,
        overrides::NamedTuple,
        max_draws::Int,
        rng::AbstractRNG
    )
    chain = get_chain(res)
    n_adapt = _mcmc_warmup(res)
    draw_idxs = _mcmc_draw_indices(chain, n_adapt, max_draws, rng)
    # Constants were pinned during the fit, so they are absent from the chain by design.
    consts = _fit_kw(res, :constants, NamedTuple())
    idx_map = _mcmc_param_index_map(chain)
    vals = _chain_array3(chain)

    re_names = get_re_names(get_random(get_model(dm)))
    fixed_maps = _chain_fixed_re(res, dm, constants_re)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))
    isempty(draw_idxs) && error("No MCMC draws available after warmup.")
    rep_iter, rep_chain = first(draw_idxs)
    θ_rep = _apply_param_overrides(
        _coordwise_fixed_from_means(
            dm, "MCMC chain",
            key -> (
                sym = Symbol(key);
                haskey(idx_map, sym) ?
                    _mcmc_param_value(vals, rep_iter, idx_map[sym], rep_chain) : nothing
            );
            overrides = consts
        ),
        overrides
    )

    re_meta = _re_free_meta(
        dm, θ_rep, fixed_maps, re_names, dists_builder, model_funs, helpers
    )

    function _get_re_value(re, li, dim, iter_idx, chain_idx)
        if dim == 1
            name = Symbol(string(re), "_vals[", li, "]")
            if !haskey(idx_map, name)
                name = Symbol(string(re), "[", li, "]")
            end
            if !haskey(idx_map, name)
                name = Symbol(string(re), "_vals[", li, "][1]")
            end
            if !haskey(idx_map, name)
                name = Symbol(string(re), "[", li, "][1]")
            end
            if !haskey(idx_map, name)
                @warn "MCMC chain is missing random effect; using 0.0." name = Symbol(
                    string(re), "_vals[", li, "]"
                )
                return nothing
            end
            return _mcmc_param_value(vals, iter_idx, idx_map[name], chain_idx)
        end
        out = Vector{Float64}(undef, dim)
        for j in 1:dim
            name = Symbol(string(re), "_vals[", li, ",", j, "]")
            if !haskey(idx_map, name)
                name = Symbol(string(re), "_vals[", li, "][", j, "]")
            end
            if !haskey(idx_map, name)
                name = Symbol(string(re), "[", li, ",", j, "]")
            end
            if !haskey(idx_map, name)
                name = Symbol(string(re), "[", li, "][", j, "]")
            end
            if !haskey(idx_map, name)
                @warn "MCMC chain is missing random effect element; using 0.0." name = name
                return nothing
            end
            out[j] = _mcmc_param_value(vals, iter_idx, idx_map[name], chain_idx)
        end
        return out
    end

    dims = Dict{Symbol, Int}(re => re_meta[re].dim for re in re_names)
    fit_levels = _chain_re_levels(res, dm)
    lvl_to_idx_by_re = Dict{Symbol, Dict{Any, Int}}(re => _chain_columns(getfield(fit_levels, re)) for re in re_names)

    θ_draws = Vector{ComponentArray}(undef, length(draw_idxs))
    η_draws = Vector{Vector{ComponentArray}}(undef, length(draw_idxs))
    for (k, (iter_idx, chain_idx)) in enumerate(draw_idxs)
        θ = _apply_param_overrides(
            _coordwise_fixed_from_means(
                dm, "MCMC chain",
                key -> (
                    sym = Symbol(key);
                    haskey(idx_map, sym) ?
                        _mcmc_param_value(vals, iter_idx, idx_map[sym], chain_idx) :
                        nothing
                );
                overrides = consts
            ),
            overrides
        )
        θ_draws[k] = θ

        get_free_value = function (re, lvl, dim)
            li = get(lvl_to_idx_by_re[re], lvl, 0)
            li == 0 && error("Missing random effect value for $(re) level $(lvl).")
            v = _get_re_value(re, li, dim, iter_idx, chain_idx)
            return v === nothing ? (dim == 1 ? 0.0 : zeros(dim)) : v
        end
        η_vec = Vector{ComponentArray}(undef, length(get_individuals(dm)))
        for (i, ind) in enumerate(get_individuals(dm))
            η_vec[i] = _assemble_individual_eta(
                ind, re_names, dims, fixed_maps, get_free_value
            )
        end
        η_draws[k] = η_vec
    end
    return θ_draws, η_draws, chain
end

function _vi_drawn_params(
        res::FitResult,
        dm::DataModel,
        constants_re::NamedTuple,
        overrides::NamedTuple,
        max_draws::Int,
        rng::AbstractRNG
    )
    max_draws >= 1 || error("mcmc_draws must be >= 1.")
    raw = sample_posterior(res; n_draws = max_draws, rng = rng, return_names = true)
    draws = raw.draws
    coord_names = raw.names
    size(draws, 1) >= 1 || error("No VI posterior draws available.")

    idx_map = Dict{String, Int}()
    for (i, n) in enumerate(coord_names)
        idx_map[string(n)] = i
    end

    re_names = get_re_names(get_random(get_model(dm)))
    fixed_maps = _normalize_constants_re(dm, constants_re)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))
    consts = _fit_kw(res, :constants, NamedTuple())

    rep_row = @view draws[1, :]
    θ_rep = _apply_param_overrides(
        _coordwise_fixed_from_means(
            dm, "VI posterior",
            key -> (
                idx = _lookup_chain_index(idx_map, key);
                idx != 0 ? Float64(rep_row[idx]) : nothing
            );
            overrides = consts
        ),
        overrides
    )

    re_meta = _re_free_meta(
        dm, θ_rep, fixed_maps, re_names, dists_builder, model_funs, helpers
    )

    function _get_re_value(re, li, dim, row)
        if dim == 1
            k = string(re, "_vals[", li, "]")
            idx = _lookup_chain_index(idx_map, k)
            idx == 0 && (idx = _lookup_chain_index(idx_map, string(re, "[", li, "]")))
            idx == 0 &&
                (idx = _lookup_chain_index(idx_map, string(re, "_vals[", li, "][1]")))
            idx == 0 && (idx = _lookup_chain_index(idx_map, string(re, "[", li, "][1]")))
            if idx == 0
                @warn "VI posterior is missing random effect; using 0.0." name = Symbol(
                    string(re), "_vals[", li, "]"
                )
                return nothing
            end
            return Float64(row[idx])
        end
        out = Vector{Float64}(undef, dim)
        for j in 1:dim
            k = string(re, "_vals[", li, ",", j, "]")
            idx = _lookup_chain_index(idx_map, k)
            idx == 0 &&
                (idx = _lookup_chain_index(idx_map, string(re, "_vals[", li, "][", j, "]")))
            idx == 0 &&
                (idx = _lookup_chain_index(idx_map, string(re, "[", li, ",", j, "]")))
            idx == 0 &&
                (idx = _lookup_chain_index(idx_map, string(re, "[", li, "][", j, "]")))
            if idx == 0
                @warn "VI posterior is missing random effect element; using 0.0." name = Symbol(k)
                return nothing
            end
            out[j] = Float64(row[idx])
        end
        return out
    end

    dims = Dict{Symbol, Int}(re => re_meta[re].dim for re in re_names)
    lvl_to_idx_by_re = _lvl_to_idx_by_re(re_names, re_meta)

    n_draws = size(draws, 1)
    θ_draws = Vector{ComponentArray}(undef, n_draws)
    η_draws = Vector{Vector{ComponentArray}}(undef, n_draws)
    for k in 1:n_draws
        row = @view draws[k, :]
        θ = _apply_param_overrides(
            _coordwise_fixed_from_means(
                dm, "VI posterior",
                key -> (
                    idx = _lookup_chain_index(idx_map, key);
                    idx != 0 ? Float64(row[idx]) : nothing
                );
                overrides = consts
            ),
            overrides
        )
        θ_draws[k] = θ

        get_free_value = function (re, lvl, dim)
            li = get(lvl_to_idx_by_re[re], lvl, 0)
            li == 0 && error("Missing random effect value for $(re) level $(lvl).")
            v = _get_re_value(re, li, dim, row)
            return v === nothing ? (dim == 1 ? 0.0 : zeros(dim)) : v
        end
        η_vec = Vector{ComponentArray}(undef, length(get_individuals(dm)))
        for (i, ind) in enumerate(get_individuals(dm))
            η_vec[i] = _assemble_individual_eta(
                ind, re_names, dims, fixed_maps, get_free_value
            )
        end
        η_draws[k] = η_vec
    end
    return θ_draws, η_draws, nothing
end

function _posterior_drawn_params(
        res::FitResult,
        dm::DataModel,
        constants_re::NamedTuple,
        overrides::NamedTuple,
        max_draws::Int,
        rng::AbstractRNG
    )
    if get_result(res) isa MCMCResult
        return _mcmc_drawn_params(res, dm, constants_re, overrides, max_draws, rng)
    elseif get_result(res) isa VIResult
        return _vi_drawn_params(res, dm, constants_re, overrides, max_draws, rng)
    end
    error("Posterior draws are supported only for MCMC and VI fit results.")
end

# Posterior draws of the FIXED effects only. `_posterior_drawn_params` also assembles a
# per-individual η from the training levels, which cannot be resolved for unseen subjects;
# `predict(:population)` integrates the fixed effects while the random effects stay at
# their prior location, so it needs the θ draws alone (#339).
function _posterior_theta_draws(
        res::FitResult, dm::DataModel, max_draws::Int, rng::AbstractRNG
    )
    max_draws >= 1 || error("marginal_draws (plots: mcmc_draws) must be >= 1.")
    consts = _fit_kw(res, :constants, NamedTuple())
    if get_result(res) isa MCMCResult
        chain = get_chain(res)
        draw_idxs = _mcmc_draw_indices(chain, _mcmc_warmup(res), max_draws, rng)
        isempty(draw_idxs) && error("No MCMC draws available after warmup.")
        idx_map = _mcmc_param_index_map(chain)
        vals = _chain_array3(chain)
        return [
            _coordwise_fixed_from_means(
                    dm, "MCMC chain",
                    key -> (
                        sym = Symbol(key);
                        haskey(idx_map, sym) ?
                        _mcmc_param_value(vals, iter_idx, idx_map[sym], chain_idx) :
                        nothing
                    );
                    overrides = consts
                ) for (iter_idx, chain_idx) in draw_idxs
        ]
    elseif get_result(res) isa VIResult
        raw = sample_posterior(res; n_draws = max_draws, rng = rng, return_names = true)
        draws = raw.draws
        size(draws, 1) >= 1 || error("No VI posterior draws available.")
        idx_map = Dict{String, Int}(
            string(n) => i for (i, n) in enumerate(raw.names)
        )
        return [
            _coordwise_fixed_from_means(
                    dm, "VI posterior",
                    key -> (
                        idx = _lookup_chain_index(idx_map, key);
                        idx != 0 ? Float64(draws[k, idx]) : nothing
                    );
                    overrides = consts
                ) for k in 1:size(draws, 1)
        ]
    elseif _is_bayesvem_fit(res)
        # the draws of `sample_posterior` hold only the free entries of a matrix or simplex
        q, θt = get_notes(res).theta_q, get_params(res; scale = :transformed)
        base, free_idx = Vector{Float64}(ComponentArrays.getdata(θt)), _bv_free_idx(θt, q.free_names)
        Z = q.mean .+ q.scale * randn(rng, length(q.mean), max_draws)
        inv_transform = get_inverse_transform(get_fixed(get_model(dm)))
        return [inv_transform(_merge_free_into_full(base, free_idx, Z[:, k], getaxes(θt))) for k in 1:max_draws]
    end
    error("Posterior draws are supported only for MCMC and VI fit results.")
end

function _default_random_effects(
        res::FitResult,
        dm::DataModel,
        constants_re::NamedTuple,
        θ::ComponentArray,
        rng::AbstractRNG,
        mcmc_draws::Int
    )
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) &&
        return fill(ComponentArray(NamedTuple()), length(get_individuals(dm)))

    # Laplace/GHQ/MCEM/SAEM all resolve EB modes identically to the estimation-side
    # switchboard — delegate to it (θ/rng threaded through for plotting param-overrides).
    if get_result(res) isa FrequentistREResult || get_result(res) isa GHQuadratureResult ||
            get_result(res) isa MCEMResult || get_result(res) isa SAEMResult
        bstars, batch_infos, _, _, _, cre = _resolve_bstars_for_re(
            dm, res, constants_re; θ = θ, rng = rng
        )
        return _eta_from_eb(dm, batch_infos, bstars, cre, θ)
    end

    if get_result(res) isa MCMCResult
        return _mcmc_random_effects_means(
            res, dm, constants_re, θ; max_draws = mcmc_draws, rng = rng
        )
    end
    # NB: VI is rejected for random-effects models at fit time, so a VIResult can
    # never reach here with non-empty `re_names`; no VI branch is needed.

    if get_result(res) isa PooledResult
        return _pooled_eta_vec(dm, res)
    end

    return fill(ComponentArray(NamedTuple()), length(get_individuals(dm)))
end

# Monte Carlo population mean, the last resort for RE distributions that have neither a
# `mean` nor a quadrature rule in `_foce_re_mean`. Fixed seed so predictions stay
# reproducible across calls.
function _mc_mean(dist, dim::Int; n::Int = 2000)
    draws = rand(Xoshiro(0), dist, n)
    m = draws isa AbstractMatrix ? vec(mean(draws; dims = 2)) : [mean(draws)]
    return dim == 1 ? m[1] : m
end

# The one population value of a RE prior: `predict(re_mode = :population)` and
# `complete_data_loglikelihood(eta = :mean)`. Keeps the Dual element type of `dist`.
# `LatentClass`: the most probable class, for start values and probes. What is returned to the user
# stops before (`_check_class_mean`).
function _re_population_mean(re::Symbol, dist, dim::Int)
    _is_latent_class(dist) && return float(argmax(Distributions.probs(dist)))
    return try
        _foce_re_mean(dist)
    catch
        @warn "Random effect $(re): its distribution has no analytic mean; " *
            "using a Monte Carlo estimate of the population value." maxlog = 1
        _mc_mean(dist, dim)
    end
end

# `class_ok(re, level)`: the value of a `LatentClass` level is not used or only a probe.
function _default_random_effects_from_dm(
        dm::DataModel,
        constants_re::NamedTuple,
        θ::ComponentArray;
        class_ok = Returns(false)
    )
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) &&
        return fill(ComponentArray(NamedTuple()), length(get_individuals(dm)))

    fixed_maps = _normalize_constants_re(dm, constants_re)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))

    re_meta = _re_free_meta(dm, θ, fixed_maps, re_names, dists_builder, model_funs, helpers)
    level_vals = Dict{Symbol, Dict{Any, Any}}()
    level_dims = Dict{Symbol, Int}()
    for re in re_names
        levels_free = re_meta[re].levels_free
        if isempty(levels_free)
            level_vals[re] = Dict{Any, Any}()
            level_dims[re] = 1
            continue
        end
        dim = re_meta[re].dim
        level_dims[re] = dim
        # Levels share a mean when their distributions are equal (covariate-free priors),
        # so a possibly expensive mean is computed once per distinct distribution.
        means = Dict{Any, Any}()
        re_map = Dict{Any, Any}()
        for lvl in levels_free
            d = re_meta[re].dists[lvl]
            class_ok(re, lvl) || _check_class_mean(
                re, d, "A prediction for the population or for a new level",
                "`re_mode = :marginal` in `predict`, or `re_mode = :ebe` for levels of the fit"
            )
            v0 = get!(() -> _re_population_mean(re, d, dim), means, d)
            re_map[lvl] = dim == 1 ? v0 : Vector{Float64}(v0)
        end
        level_vals[re] = re_map
    end

    η_vec = Vector{ComponentArray}(undef, length(get_individuals(dm)))
    get_free_value = (re, lvl, dim) -> level_vals[re][lvl]
    for (i, ind) in enumerate(get_individuals(dm))
        η_vec[i] = _assemble_individual_eta(
            ind, re_names, level_dims, fixed_maps, get_free_value
        )
    end
    return η_vec
end

"""
    build_plot_cache(res::FitResult; dm, params, constants_re, cache_obs_dists,
                     ode_args, ode_kwargs, mcmc_draws, mcmc_warmup, rng) -> PlotCache

    build_plot_cache(res::MultistartFitResult; kwargs...) -> PlotCache

    build_plot_cache(dm::DataModel; params, constants_re, cache_obs_dists,
                     ode_args, ode_kwargs, rng) -> PlotCache

Pre-compute ODE solutions and (optionally) observation distributions for fast repeated
plotting. Pass the returned [`PlotCache`](@ref) to `plot_fits` via the `cache` keyword.

# Keyword Arguments
- `dm::Union{Nothing, DataModel} = nothing`: data model (inferred from `res` by default).
- `params::NamedTuple = NamedTuple()`: fixed-effect overrides applied before caching.
- `constants_re::NamedTuple = NamedTuple()`: random-effect constants.
- `cache_obs_dists::Bool = false`: also pre-compute observation distributions.
- `ode_args::Tuple`, `ode_kwargs::NamedTuple`: forwarded to the ODE solver. With a fit
  result they default to the values the fit used, otherwise to `()` and `NamedTuple()`.
- `mcmc_draws::Int = 1000`: number of MCMC draws to use for chain-based fits.
- `mcmc_warmup::Union{Nothing, Int} = nothing`: warm-up count override for MCMC.
- `rng::AbstractRNG = Xoshiro(42)`: random-number generator. A fresh generator with
  this fixed seed is created per call, so repeated calls draw the same values.
"""
function build_plot_cache(
        res::FitResult;
        dm::Union{Nothing, DataModel} = nothing,
        params::Union{NamedTuple, AbstractDict} = NamedTuple(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        cache_obs_dists::Bool = false,
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        mcmc_draws::Int = 1000,
        mcmc_warmup::Union{Nothing, Int} = nothing,
        rng::AbstractRNG = _default_rng()
    )
    params = _as_namedtuple(params)
    constants_re = _as_namedtuple(constants_re)
    ode_args = _resolve_fit_kw(res, ode_args, :ode_args, ())
    ode_kwargs = _as_namedtuple(_resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple()))
    dm === nothing && (dm = get_data_model(res))
    dm === nothing &&
        error("This fit result does not store a DataModel; pass dm=... to build_plot_cache.")
    constants_re = _res_constants_re(res, constants_re, dm)

    if _is_posterior_draw_fit(res)
        mcmc_draws >= 1 || error("mcmc_draws must be >= 1.")
        res = _with_posterior_warmup(res, mcmc_warmup)
    end

    θ_chain = _is_posterior_draw_fit(res) ?
        _posterior_fixed_means(res, dm; max_draws = mcmc_draws, rng = rng) : nothing
    θ = _is_posterior_draw_fit(res) ? θ_chain[1] : get_params(res; scale = :untransformed)
    θ = _apply_param_overrides(θ, params)
    η_vec = _default_random_effects(res, dm, constants_re, θ, rng, mcmc_draws)
    return _fill_plot_cache(
        dm, θ, η_vec, constants_re, cache_obs_dists,
        ode_args, ode_kwargs
    )
end

# Shared body of the two build_plot_cache methods: dense-solve each individual (if
# the model has a DE), optionally pre-compute (HMM-filtered) observation distributions,
# and package everything into a PlotCache. Callers differ only in how θ/η_vec are obtained.
function _fill_plot_cache(
        dm::DataModel, θ::ComponentArray, η_vec,
        constants_re::NamedTuple, cache_obs_dists::Bool, ode_args::Tuple,
        ode_kwargs::NamedTuple
    )
    sols = Vector{Any}(undef, length(get_individuals(dm)))
    compiled_cache = Vector{Any}(undef, length(get_individuals(dm)))
    if get_de(get_model(dm)) !== nothing
        for i in eachindex(get_individuals(dm))
            ind = get_individuals(dm)[i]
            η_ind = η_vec[i] isa ComponentArray ? η_vec[i] : ComponentArray(η_vec[i])
            sol, compiled = _solve_dense_individual(
                dm, ind, θ, η_ind; ode_args = ode_args, ode_kwargs = ode_kwargs
            )
            sols[i] = sol
            compiled_cache[i] = compiled
        end
    end

    obs_dists = nothing
    if cache_obs_dists
        obs_names_all = get_formulas_meta(get_formulas(get_model(dm))).obs_names
        obs_dists = Vector{Vector{NamedTuple}}(undef, length(get_individuals(dm)))
        for i in eachindex(get_individuals(dm))
            ind = get_individuals(dm)[i]
            obs_rows = get_obs_rows(get_row_groups(dm))[i]
            η_ind = η_vec[i] isa ComponentArray ? η_vec[i] : ComponentArray(η_vec[i])
            rowwise_re = _needs_rowwise_random_effects(dm, i; obs_only = true)
            sol_accessors = get_de(get_model(dm)) === nothing ? nothing :
                _sol_accessors_with_crossings(
                    get_model(dm), sols[i], compiled_cache[i], θ, η_ind, get_const_cov(ind); tend = last(get_tspan(ind))
                )
            dists_i = Vector{NamedTuple}(undef, length(obs_rows))
            hmm_priors = Dict{Symbol, Any}()
            for (j, row) in enumerate(obs_rows)
                vary = _varying_at(dm, ind, j, row)
                η_row = _row_random_effects_at(dm, i, j, η_ind, rowwise_re; obs_only = true)
                obs = sol_accessors === nothing ?
                    calculate_formulas_obs(
                        get_model(dm), θ, η_row, get_const_cov(ind), vary
                    ) :
                    calculate_formulas_obs(
                        get_model(dm), θ, η_row, get_const_cov(ind), vary, sol_accessors
                    )
                filtered_pairs = Pair{Symbol, Any}[]
                for col in obs_names_all
                    d = getproperty(obs, col)
                    if _is_hmm_dist(d)
                        y_val = getfield(get_obs(get_series(ind)), col)[j]
                        push!(
                            filtered_pairs,
                            col => _apply_hmm_filter!(hmm_priors, col, d, y_val)
                        )
                    end
                end
                dists_i[j] = isempty(filtered_pairs) ? obs :
                    merge(obs, NamedTuple(filtered_pairs))
            end
            obs_dists[i] = dists_i
        end
    end

    return PlotCache(sols, obs_dists, θ, η_vec, dm)
end

function build_plot_cache(res::MultistartFitResult; kwargs...)
    return build_plot_cache(get_multistart_best(res); kwargs...)
end

function build_plot_cache(
        dm::DataModel;
        params::Union{NamedTuple, AbstractDict} = NamedTuple(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        cache_obs_dists::Bool = false,
        ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        rng::AbstractRNG = _default_rng()
    )
    params = _as_namedtuple(params)
    constants_re = _as_namedtuple(constants_re)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    θ = get_θ0_untransformed(get_fixed(get_model(dm)))
    θ = _apply_param_overrides(θ, params)
    η_vec = _default_random_effects_from_dm(dm, constants_re, θ)
    return _fill_plot_cache(
        dm, θ, η_vec, constants_re, cache_obs_dists,
        ode_args, ode_kwargs
    )
end
