# plot_uq_distributions on the AlgebraOfGraphics layer: one AoGPanel per parameter (own x
# limits, own density scale), laid out by `combine_plots` with a single figure legend.
#
# Series of one panel (label => color); the labels are also the legend entries.
const _UQ_ESTIMATE = "Estimate"

_uq_interval_label(level::Real) = "$(round(Int, 100 * level))% Interval"

# Long table of one panel's series (x, y, lo, hi share the table so every layer uses the
# same `color = :series` scale).
_uq_df() = DataFrame(x = Float64[], y = Float64[], lo = Float64[], hi = Float64[], series = String[])

function _uq_push!(df::DataFrame, series::AbstractString; x = NaN, y = NaN, lo = NaN, hi = NaN)
    push!(df, (Float64(x), Float64(y), Float64(lo), Float64(hi), String(series)))
    return df
end

function _uq_push_xy!(df::DataFrame, series::AbstractString, xs, ys)
    for (x, y) in zip(xs, ys)
        _uq_push!(df, series; x = x, y = y)
    end
    return df
end

# Area under a density curve between the interval endpoints (Band from 0 to the curve).
function _uq_interval_band!(df::DataFrame, label, x, y, lo::Real, hi::Real)
    sliced = _density_interval_slice(x, y, lo, hi)
    sliced === nothing && return false
    xs, ys = sliced
    for (xi, yi) in zip(xs, ys)
        _uq_push!(df, label; x = xi, lo = 0.0, hi = yi)
    end
    return true
end

"""
    plot_uq_distributions(uq::UQResult;
                          scale=:natural,
                          parameters=nothing,
                          interval_alpha=0.22,
                          histogram_alpha=0.45,
                          show_estimate=true,
                          show_interval=true,
                          show_legend=false,
                          bins=:auto,
                          plot_type=:density,
                          kde_bandwidth=nothing,
                          ncols=3,
                          style=PlotStyle(),
                          kwargs_subplot=NamedTuple(),
                          kwargs_layout=NamedTuple(),
                          save_path=nothing)

Plot marginal parameter distributions from a `UQResult`, one panel per parameter, each
with its own x and y range.

For `:chain`, `:importance` and `:mcmc_refit` backends, draws are shown as a KDE or histogram. For the
`:wald` backend, analytic Gaussian approximations are plotted where the parameter is on
a transformed scale; otherwise KDE is used. Point estimates and credible/confidence
intervals are overlaid as vertical lines and shaded regions. The `:profile` backend
stores no distribution: its panels show the profile-likelihood interval as a shaded
span and the estimate (the y axis carries no scale), and `plot_type = :histogram` is
unavailable.

# Arguments
- `uq::UQResult` - Uncertainty quantification result from `compute_uq`.

# Keyword Arguments
- `scale::Symbol` - Parameter scale for display: `:natural` (default) or `:transformed`.
- `parameters` - `Symbol`, vector of `Symbol`s, or `nothing` (all parameters, default).
- `interval_alpha::Float64` - Opacity of the shaded interval region (default: `0.22`).
- `histogram_alpha::Float64` - Opacity of histogram bars (default: `0.45`).
- `show_estimate::Bool` - Show point estimate as a vertical line (default: `true`).
- `show_interval::Bool` - Shade the credible/confidence interval (default: `true`).
- `show_legend::Bool` - Show the figure legend below the panels (default: `false`).
- `bins` - Histogram bin count or `:auto` (default, Sturges' rule).
- `plot_type::Symbol` - `:density` (KDE, default) or `:histogram`.
- `kde_bandwidth::Union{Nothing, Float64}` - KDE bandwidth; `nothing` uses automatic
  selection (default).
- `ncols::Int` - Number of subplot columns (default: `3`).
- `style::PlotStyle` - Visual style configuration.
- `kwargs_subplot` - additional Makie `Axis` attributes forwarded to each subplot.
- `kwargs_layout` - additional Makie `Figure` attributes forwarded to the combined layout.
- `save_path::Union{Nothing, String}` - File path to save the plot, or `nothing`.

# Returns
A `Makie.Figure` showing one panel per selected parameter.
"""
function plot_uq_distributions(
        uq::UQResult;
        scale::Symbol = :natural,
        parameters = nothing,
        interval_alpha::Float64 = 0.22,
        histogram_alpha::Float64 = 0.45,
        show_estimate::Bool = true,
        show_interval::Bool = true,
        show_legend::Bool = false,
        bins = :auto,
        plot_type::Symbol = :density,
        kde_bandwidth::Union{Nothing, Float64} = nothing,
        ncols::Int = DEFAULT_PLOT_COLS,
        style::PlotStyle = PlotStyle(),
        kwargs_subplot = NamedTuple(),
        kwargs_layout = NamedTuple(),
        save_path::Union{Nothing, String} = nothing,
    )
    _check_unit_interval(interval_alpha, "interval_alpha")
    _check_unit_interval(histogram_alpha, "histogram_alpha")
    _check_positive_int(ncols, "ncols")
    bins === :auto || _check_positive_int(bins, "bins")
    kde_bandwidth === nothing || _check_positive(kde_bandwidth, "kde_bandwidth")
    plot_type in (:density, :histogram) ||
        error("plot_type must be :density or :histogram.")
    backend = get_uq_backend(uq)
    if backend == :profile
        plot_type == :histogram && error(
            "Profile UQ stores no parameter draws, so plot_type = :histogram is unavailable. " *
                "Use plot_type = :density to plot the profile-likelihood intervals and estimates."
        )
        (show_interval || show_estimate) || error(
            "Profile UQ has no distribution to plot; with show_interval = false and " *
                "show_estimate = false nothing is left to draw."
        )
    end
    draws = get_uq_draws(uq; scale = scale)
    vcov_t = backend == :wald ? get_uq_vcov(uq; scale = :transformed) : nothing
    est_t = backend == :wald ?
        get_uq_estimates(uq; scale = :transformed, as_component = false) : nothing
    coord_transforms = backend == :wald ? _uq_wald_coord_transforms(uq) : nothing

    if plot_type == :histogram && draws === nothing
        error("Histogram plotting requires UQ draws for scale=$(scale). This backend/scale pair does not provide draws.")
    end

    est = get_uq_estimates(uq; scale = scale, as_component = false)
    ints = get_uq_intervals(uq; scale = scale, as_component = false)
    names = get_uq_parameter_names(uq; scale = scale)
    idx = _uq_param_indices(uq, parameters; scale = scale)
    pidx = length(idx)
    pidx >= 1 || error("No parameters selected for UQ plotting.")
    closed_form_kinds = [
        plot_type == :density ?
            _wald_closed_form_kind(
                backend, scale, j, vcov_t, coord_transforms
            ) : :none
            for j in idx
    ]
    n_closed = count(!=(:none), closed_form_kinds)
    analytic_wald_all = backend == :wald && plot_type == :density && n_closed == pidx
    mixed_wald = backend == :wald && plot_type == :density && n_closed > 0 &&
        n_closed < pidx
    if backend != :profile && plot_type == :density && draws === nothing && n_closed < pidx
        error("UQ backend $(backend) does not store parameter draws for scale=$(scale). At least one selected parameter requires sampling + KDE.")
    end

    y_label = backend == :profile ? "" :
        _uq_density_ylabel(
            backend; analytic_wald = analytic_wald_all,
            mixed_wald = mixed_wald, plot_type = plot_type
        )
    # Profile panels have no density: hide the meaningless y scale (user kwargs still win).
    y_axis = backend == :profile ?
        (; yticklabelsvisible = false, yticksvisible = false, ygridvisible = false) :
        NamedTuple()
    interval_label = ints === nothing ? "" : _uq_interval_label(ints.level)
    panels = Vector{Any}(undef, pidx)
    kde_fallback_params = Symbol[]
    undefined_params = Symbol[]
    for (k, j) in enumerate(idx)
        pname = string(names[j])
        df = _uq_df()
        band_df = _uq_df()
        span_df = _uq_df()
        bar_df = _uq_df()
        vline_df = _uq_df()
        est_df = _uq_df()
        curve_label = ""
        bar_width = 1.0
        xlims_param = nothing
        interval_ok(lo, hi) = show_interval && isfinite(lo) && isfinite(hi)

        # No drawable Wald distribution (NaN, Inf or overflowing variance or draws, #602):
        # the panel shows the estimate only. A near-zero variance still draws a spike.
        kind = closed_form_kinds[k]
        xy = kind === :none ? nothing : _wald_density_xy(kind, est_t[j], vcov_t[j, j])
        undefined = backend == :wald && (
            kind === :none ?
                (plot_type == :histogram ? !any(isfinite, @view(draws[:, j])) : !all(isfinite, @view(draws[:, j]))) :
                xy === nothing && !(vcov_t[j, j] <= eps(Float64))
        )

        if undefined
            push!(undefined_params, names[j])
        elseif backend == :profile
            if ints !== nothing && interval_ok(ints.lower[j], ints.upper[j])
                lo, hi = ints.lower[j], ints.upper[j]
                _uq_push!(span_df, interval_label; lo = lo, hi = hi)
                xlims_param = _uq_merge_limits(xlims_param, lo, hi)
            end
        elseif plot_type == :histogram
            x = draws[:, j]
            xlims_param = _uq_merge_limits(xlims_param, minimum(x), maximum(x))
            if ints !== nothing && interval_ok(ints.lower[j], ints.upper[j])
                lo, hi = ints.lower[j], ints.upper[j]
                _uq_push!(span_df, interval_label; lo = lo, hi = hi)
                xlims_param = _uq_merge_limits(xlims_param, lo, hi)
            end
            # Resolve :auto to a Sturges bin count (Plots' former default engine).
            bins_int = bins === :auto ?
                max(1, ceil(Int, log2(max(length(x), 2))) + 1) : Int(bins)
            h = _histogram_xy(collect(float.(x)); bins = bins_int, normalization = :pdf)
            curve_label = "Histogram"
            bar_width = h.width
            _uq_push_xy!(bar_df, curve_label, h.centers, h.heights)
        else
            if kind in (:normal, :lognormal, :lie_lognormal, :logitnormal) || kind isa Logit
                curve_label = "Approx. Density"
                if xy !== nothing && ints !== nothing && interval_ok(ints.lower[j], ints.upper[j])
                    lo, hi = ints.lower[j], ints.upper[j]
                    _uq_interval_band!(band_df, interval_label, xy[1], xy[2], lo, hi)
                    xlims_param = _uq_merge_limits(xlims_param, lo, hi)
                end
                if xy === nothing
                    # Degenerate variance: the density collapses to the estimate.
                    _uq_push!(vline_df, curve_label; x = est[j])
                    xlims_param = _uq_merge_limits(xlims_param, est[j], est[j])
                else
                    _uq_push_xy!(df, curve_label, xy[1], xy[2])
                    xlims_param = _uq_merge_limits(
                        xlims_param, minimum(xy[1]), maximum(xy[1])
                    )
                end
            else
                curve_label = "KDE"
                x = draws[:, j]
                xk, yk = _uq_kde_xy(x; bandwidth = kde_bandwidth)
                xlims_param = _uq_merge_limits(xlims_param, minimum(xk), maximum(xk))
                if ints !== nothing && interval_ok(ints.lower[j], ints.upper[j])
                    lo, hi = ints.lower[j], ints.upper[j]
                    _uq_interval_band!(band_df, interval_label, xk, yk, lo, hi)
                    xlims_param = _uq_merge_limits(xlims_param, lo, hi)
                end
                _uq_push_xy!(df, curve_label, xk, yk)
                push!(kde_fallback_params, names[j])
            end
        end

        if show_estimate && isfinite(est[j])
            _uq_push!(est_df, _UQ_ESTIMATE; x = est[j])
            xlims_param = _uq_merge_limits(xlims_param, est[j], est[j])
        end

        palette = Pair{String, Any}[]
        nrow(band_df) + nrow(span_df) > 0 && push!(palette, interval_label => COLOR_CI)
        nrow(df) + nrow(vline_df) + nrow(bar_df) > 0 && push!(palette, curve_label => style.color_primary)
        nrow(est_df) > 0 && push!(palette, _UQ_ESTIMATE => style.color_dark)

        m_x = AoG.mapping(:x; color = :series)
        layers = _layers(
            _layer(span_df, AoG.mapping(:lo, :hi; color = :series), AoG.visual(Makie.VSpan; alpha = interval_alpha)),
            _layer(band_df, AoG.mapping(:x, :lo, :hi; color = :series), AoG.visual(Makie.Band; alpha = interval_alpha)),
            _layer(
                bar_df, AoG.mapping(:x, :y; color = :series),
                AoG.visual(
                    Makie.BarPlot; gap = 0, width = bar_width, alpha = histogram_alpha,
                    strokecolor = style.color_primary, strokewidth = 0.5
                )
            ),
            _layer(df, AoG.mapping(:x, :y; color = :series), _line_visual(style)),
            _layer(vline_df, m_x, AoG.visual(Makie.VLines; linewidth = style.line_width_primary)),
            _layer(
                est_df, m_x,
                AoG.visual(Makie.VLines; linestyle = :dash, linewidth = style.line_width_secondary)
            ),
        )
        xlim = xlims_param === nothing ? nothing : _pad_limits(xlims_param[1], xlims_param[2])
        post = Any[]
        xlim === nothing || push!(post, ax -> xlims!(ax, xlim...))
        backend == :profile && push!(post, ax -> ylims!(ax, 0, 1))
        panels[k] = AoGPanel(
            layers;
            scales = isempty(palette) ? NamedTuple() : (; Color = _series_palette(palette)),
            axis = _aog_axis(
                style, merge(y_axis, _nt(kwargs_subplot));
                title = pname, xlabel = pname, ylabel = y_label
            ),
            post = post,
            legend = show_legend
        )
    end
    isempty(undefined_params) ||
        @warn "plot_uq_distributions: no finite Wald distribution exists for $(join(undefined_params, ", ")) (non-finite standard error, variance or draws); only the estimate is drawn." parameters = undefined_params
    if plot_type == :density && !isempty(kde_fallback_params)
        @info "plot_uq_distributions used sampling + KDE because no closed-form density is available." backend = backend scale = scale parameters = kde_fallback_params
    end

    fig = combine_plots(panels; ncols = ncols, style = style, _nt(kwargs_layout)...)
    return _save_plot!(fig, save_path)
end
