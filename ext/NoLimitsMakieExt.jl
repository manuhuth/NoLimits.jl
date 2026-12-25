module NoLimitsMakieExt

# Makie/AlgebraOfGraphics drawing layer. Loads when NoLimits, Makie and AlgebraOfGraphics
# are all present; users get it via `using CairoMakie, AlgebraOfGraphics` (any Makie
# backend pulls in Makie). This extension may only reference Makie and AlgebraOfGraphics —
# never a specific backend.
# The Makie-free core (PlotStyle, PlotCache, get_residuals, build_plot_cache and their
# helpers) lives in NoLimits proper; this module only adds the plot_* methods plus the
# AlgebraOfGraphics core layer in plotting/plotting.jl (facet figures, composable panels,
# legend/linking policy, PlotStyle mapping).

using Makie: Makie, Figure, Axis, GridLayout, Legend, lines!, scatter!, barplot!, heatmap!,
    poly!, band!, hlines!, vlines!, vspan!, text!, axislegend, xlims!,
    ylims!, Rect2f
using AlgebraOfGraphics: AlgebraOfGraphics
using KernelDensity
using Distributions
using Random
using Statistics
using StatsFuns
using ComponentArrays
using MCMCChains
using OrdinaryDiffEq
using SciMLBase
using DataFrames

# Extend the core stub generics with the actual drawing methods.
import NoLimits: plot_data, plot_dv_ipred, plot_dv_pred, plot_em_trajectories,
    plot_emission_distributions, plot_fits, plot_fits_comparison,
    plot_hidden_states, plot_multistart_fixed_effect_variability,
    plot_multistart_waterfall, plot_observation_distributions,
    plot_observed_profiles, plot_random_effect_distributions,
    plot_random_effect_pairplot, plot_random_effect_pit,
    plot_random_effect_standardized, plot_random_effect_standardized_scatter,
    plot_random_effects_pdf, plot_random_effects_scatter, plot_residual_acf,
    plot_residual_distribution, plot_residual_pit, plot_residual_qq,
    plot_residuals, plot_shrinkage, plot_uq_distributions, plot_vpc,
    plot_wres_pred, combine_plots

# Makie-free helpers/types/accessors/consts the drawing code reads from core.
using NoLimits: _check_re_correlation, COLOR_ACCENT, COLOR_CI, COLOR_PRIMARY, COLOR_REFERENCE, COLOR_SECONDARY,
    DEFAULT_DPI, DEFAULT_PLOT_COLS, DataModel, FitDiagnostics, FitParameters,
    FitResult,
    FitSummary, Individual, InverseTransform, MAX_FIGURE_HEIGHT, UNIT_INTERVAL_TICKS, MCEM, MCEMMAP, MCMC,
    MIN_FIGURE_HEIGHT, MLE, FrequentistResult, MVContinuousTimeDiscreteStatesHMM,
    MVDiscreteTimeDiscreteStatesHMM,
    Model,
    Multistart,
    MultistartFitResult, NormalizingPlanarFlow, PlotCache, PlotStyle, SAEM, SAEMMAP,
    UQResult,
    _acf_for_series, _apply_hmm_filter!, _apply_param_overrides,
    _as_fit_result_for_plotting, _assign_bins, _axis_label, _bin_edges_quantile,
    _can_dense_plot, _check_positive, _check_positive_int,
    _check_unit_interval, _sorted_percent_levels, _collect_ipred_series, _default_rng, _collect_multivariate_series,
    _collect_observed_xy, _collect_pred_series, _collect_scalar_series,
    _comparison_line_colors, _comparison_line_style, _default_random_effects,
    _default_random_effects_from_dm, _dense_accessors, _dense_time_grid, _dense_vary, _density_grid_continuous,
    _density_grid_discrete, _density_interval_slice, _ebe_by_level,
    _ebe_by_level_mcmc,
    _ensure_save_path, _eta_vec_from_levels, _bin_centers, _extend_bin_series,
    _filter_re_without_covariates, _fit_constants_re, _fit_curve_from_cache,
    _flatten_param_with_labels, _float_if_real, _get_dm, _get_observable,
    _get_x_values,
    _histogram_xy, _hmm_filtered_row_dist, _hmm_with_prior, _individual_id, _interp_linear, _is_bernoulli,
    _is_bayesvem_fit, _is_discrete, _is_hmm_dist,
    _is_posterior_draw_fit,
    _kde_xy, _kernel_quantiles, _level_to_individual, _level_values_from_eta, _re_diag_coords, _re_diag_ebe, _re_diag_names, _marginal_colors,
    _marginal_label,
    _marginal_normal, _marginal_obs_dist, _marginal_panels, _mean_pmf_support, _merge_limits, _multistart_data_model,
    _mv_n_outcomes, _needs_rowwise_random_effects,
    _normalize_top_level_parameter_selection,
    _obs_component, _obs_marginals_or_throw, _obs_multivariate_info, _pad_limits, _pit_value, _posterior_drawn_params,
    _posterior_fixed_means, _posterior_theta_draws, _compute_pooled_etas, PooledResult, get_result, _representative_dist,
    _require_re_supported, _require_varying_covariate, _res_constants_re,
    _residual_metric_column, _residual_metric_label, _resolve_emission_row,
    _resolve_individuals, _resolve_levels, _resolve_n_bins, _resolve_obs_rows,
    _resolve_observables, _resolve_re_names,
    _row_random_effects_at,
    _sample_random_effects_levels, _simulate_obs, _solve_dense_individual,
    _sol_accessors_with_crossings, _standardize_re,
    _stat_from_dist, _state_emission_marginals, _uq_density_ylabel, _uq_kde_xy,
    _uq_merge_limits, _uq_param_indices,
    _uq_wald_coord_transforms,
    _validate_plot_metric, _validate_same_data_model_for_comparison,
    _varying_at,
    _wald_closed_form_kind, _wald_density_xy, _with_posterior_warmup, Logit,
    build_plot_cache,
    calculate_formulas_obs, calculate_plot_size, _font_scale, calculate_prede,
    compute_shrinkage,
    compute_uq, default_axis_kwargs, flatten_re_names,
    create_random_effect_distribution, build_re_dists, get_data_model,
    get_de_accessors_builder,
    get_de_compiler, get_formulas_meta, get_helper_funs, get_inverse_transform,
    get_method,
    get_model_funs, get_names, get_notes, get_objective, get_params,
    get_re_groups, get_fixed, get_random, get_de, get_prede, get_initial,
    get_formulas, get_covariates, get_time_col, get_obs_cols, get_evid_col,
    get_series, get_const_cov, get_callbacks, get_tspan, get_saveat, get_obs,
    get_vary, get_dyn, get_re_names, get_obs_rows, get_rows, get_re_values,
    get_index_by_row, get_index_by_individual, get_representative_row_by_level,
    get_laplace_cache, get_dims, get_is_scalar, get_ind_level_ids, get_re_index,
    get_eta_template, get_eb_modes, get_eta_vec, get_model, get_df,
    get_individuals, get_individual,
    get_batches, get_batch_ids, get_primary_id, get_row_groups,
    get_re_group_info, get_closed_form_plan, get_solver_config,
    get_residuals, get_uq_backend, get_uq_draws, get_uq_estimates,
    get_uq_intervals,
    get_uq_parameter_names, get_uq_vcov, get_θ0_untransformed,
    posterior_hidden_states,
    probabilities_hidden_states, transform

include("plotting/plotting.jl")
include("plotting/plotting_fits.jl")
include("plotting/plots.jl")
include("plotting/plotting_hmm.jl")
include("plotting/plotting_multistart_em.jl")
include("plotting/plotting_vpc.jl")
include("plotting/plotting_observation_distributions.jl")
include("plotting/plotting_residuals.jl")
include("plotting/plotting_random_effects.jl")
include("plotting/plotting_uq.jl")

# Plotting a multistart result plots its best run (#295); the plot_multistart_* functions
# are multistart-specific and stay out of this list.
for f in (
        :plot_data, :plot_dv_ipred, :plot_dv_pred, :plot_em_trajectories,
        :plot_emission_distributions, :plot_fits, :plot_hidden_states,
        :plot_observation_distributions, :plot_observed_profiles,
        :plot_random_effect_distributions, :plot_random_effect_pairplot,
        :plot_random_effect_pit, :plot_random_effect_standardized,
        :plot_random_effect_standardized_scatter, :plot_random_effects_pdf,
        :plot_random_effects_scatter, :plot_residual_acf, :plot_residual_distribution,
        :plot_residual_pit, :plot_residual_qq, :plot_residuals, :plot_shrinkage,
        :plot_vpc, :plot_wres_pred,
    )
    @eval function $f(res::MultistartFitResult, args...; kwargs...)
        return $f(_as_fit_result_for_plotting(res), args...; kwargs...)
    end
end

include("plotting/precompile.jl")

end # module NoLimitsMakieExt
