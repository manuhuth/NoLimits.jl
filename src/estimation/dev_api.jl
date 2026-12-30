# Public method-developer API: composable primitives for building new NLME
# estimators. Every function here is a thin cover over an internal kernel and
# obeys the two boundary contracts: θ and η are natural-scale (PSD blocks are
# symmetrized once here), and the batch RE argument `b` is a flat natural-scale
# vector of length `get_batch_re_dim(batch)`. The private per-batch/per-individual
# kernels keep the pre-symmetrized `θ_re` contract, so the hot fitting paths never
# route through these covers.
#
# Stability: the names exported below are the semver-stable method-developer API.
# Underscore-prefixed symbols (and the `_oldname = newname` migration aliases) are
# internal and may change at any release.

import Bijectors: logabsdetjac

# ── Public exports (method-developer API) ─────────────────────────────────────
# Scaffolding / contracts / transforms
export symmetrize_psd_parameters, apply_constants!, penalty_value, validate_constant_names,
    resolve_optimizer_bounds, free_parameter_indices, merge_free_parameters, logabsdetjac
# RE-batching currency
export build_re_batch_infos, REBatchInfo, REConstantsCache, RELevelInfo,
    get_batch_individuals, get_batch_re_info, get_batch_re_dim, get_re_levels,
    get_re_ranges,
    get_re_reps, get_re_dim, get_re_is_scalar, build_eta_individual, random_effect_value,
    eta_from_modes, LikelihoodCache, build_likelihood_cache, BatchThetaContext,
    build_batch_theta_context
# Evaluation primitives
export solve_individual, obs_distributions, hmm_filter_step!, conditional_loglikelihood,
    complete_data_loglikelihood, re_logprior, complete_data_loglikelihood_gradient,
    complete_data_loglikelihood_hessian
# Posterior / empirical Bayes / marginal / sampling
export empirical_bayes, empirical_bayes_covariance, laplace_marginal,
    laplace_marginal_gradient, ghq_marginal,
    sample_random_effect_draws,
    RandomEffectPosteriorSample, get_draws, get_log_weights, get_ess, EBEOptions
# Fisher-information registry
export expected_information, outcome_parameters, dispersion_indices,
    has_expected_information
# Quadrature nodes
export GHQuadratureNodes, build_sparse_grid, get_sparse_grid, build_tensor_product_grid,
    get_anisotropic_grid, n_ghq_points, get_nodes, get_logweights, get_signs,
    get_dimension,
    get_level
# Curvature seam
export AbstractCurvature, ExactHessianCurvature, FisherInformationCurvature,
    inner_curvature,
    CurvatureWorkspace
# Fitting-method protocol drivers
export fit_method, fit_fixed_effects, fit_laplace_family, objective_and_gradient
# MCEM M-step Q primitives + state-threaded E-step
export mcem_q_partition, mcem_q_objective_and_gradient, mcem_e_step
# SAEM closed-form M-step primitives (federation)
export saem_closed_form_eligibility, saem_sufficient_statistics, saem_closed_form_mstep
# SAEM/MCEM centering step primitives (federation)
export em_centering_pairs, em_centering_sums, em_centering_step, em_center!

# Resolve a single-thread evaluation cache for the per-item primitives.
@inline _dev_ll_cache(::DataModel, cache::LikelihoodCache) = cache
@inline _dev_ll_cache(::DataModel, cache::AbstractVector) = first(cache)
_dev_ll_cache(dm::DataModel, ::Nothing) = build_likelihood_cache(dm; force_saveat = true)
# A FOCE curvature evaluates the FOCE log-joint (#457), so its cache carries the flag.
_dev_ll_cache(dm::DataModel, cache, curvature) = _with_foce(_dev_ll_cache(dm, cache), _foce_of(curvature))

# O(1) argument checks of the public covers (#533). The kernels read `b` through the level
# ranges of the batch, so a wrong length would be silently truncated or raise a raw BoundsError.
@noinline function _dev_b_length_error(fname::Symbol, n::Int, n_b::Int)
    throw(DimensionMismatch("$(fname): the random-effect vector has length $(n); the batch has get_batch_re_dim(batch) = $(n_b)."))
end
@inline function _dev_check_b(fname::Symbol, batch::REBatchInfo, b)
    length(b) == get_batch_re_dim(batch) || _dev_b_length_error(fname, length(b), get_batch_re_dim(batch))
    return nothing
end
# Every simplex level of the natural batch vector b (chart layout `cbatch`) has entries >= 0
# that sum to 1.
function _dev_check_simplex(fname::Symbol, dm::DataModel, cbatch::REBatchInfo, b)
    names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    pos = 0
    for (ri, rinfo) in enumerate(get_re_info(cbatch)), _ in rinfo.ranges
        n = rinfo.nat_dim
        if rinfo.chart === :alr
            x = [Float64(_scalar_value(b[pos + k])) for k in 1:n]
            tol = max(1.0e-6, n * Float64(eps(typeof(_scalar_value(b[pos + 1])))))
            (all(>=(0), x) && abs(sum(x) - 1) <= tol) || throw(
                ArgumentError("$(fname): the value $(x) of the simplex-valued random effect $(names[ri]) is not on the simplex (entries >= 0 that sum to 1; the sum is $(sum(x)))."),
            )
        end
        pos += n
    end
    return nothing
end
# Draws laid out for another `constants_re` would be read row by row against this layout.
function _dev_check_draws(fname::Symbol, infos, draws)
    length(draws) == length(infos) ||
        throw(DimensionMismatch("$(fname): got $(length(draws)) draw batches but the model has $(length(infos)); draws must come from the same `dm`/`constants_re`."))
    for (k, d) in enumerate(draws)
        n = size(get_draws(d), 1)
        n == get_batch_re_dim(infos[k]) ||
            throw(DimensionMismatch("$(fname): draws of batch $(k) have $(n) rows; the batch has get_batch_re_dim = $(get_batch_re_dim(infos[k])). Draws must come from the same `dm`/`constants_re`."))
    end
    return nothing
end
@inline function _dev_check_index(fname::Symbol, what::String, idx::Integer, n::Int)
    1 <= idx <= n ||
        throw(ArgumentError("$(fname): $(what) index $(idx) is out of range 1:$(n)."))
    return Int(idx)
end
@inline _dev_check_idx(fname::Symbol, dm::DataModel, idx::Integer) =
    _dev_check_index(fname, "individual", idx, length(get_individuals(dm)))
@inline function _dev_check_n_samples(fname::Symbol, n_samples::Integer)
    n_samples >= 1 || throw(ArgumentError("$(fname): n_samples must be ≥ 1. Got: $(n_samples)"))
    return nothing
end

# No random effects (no batches): nothing to integrate, the marginal is log p(y | θ).
_dev_marginal_no_re(dm::DataModel, θ::ComponentArray, cache) = loglikelihood(
    dm, θ, ComponentArray(); cache = _dev_ll_cache(dm, cache), serialization = EnsembleSerial()
)

"""
    solve_individual(dm, idx, θ, η; cache=nothing, dense=false) -> Union{Nothing, NamedTuple}

Solve individual `idx`'s differential equation at natural-scale `(θ, η)` and return the
solution accessors (state/signal getters callable at a time). Returns `NamedTuple()` for
algebraic (non-DE) models and `nothing` when the solve fails. `dense=true` returns a dense
(interpolating) solution; the default reuses the fit `saveat` grid.
"""
function solve_individual(
        dm::DataModel, idx::Integer, θ::ComponentArray, η;
        cache = nothing, dense::Bool = false
    )
    _dev_check_idx(:solve_individual, dm, idx)
    model = get_model(dm)
    get_de(model) === nothing && return NamedTuple()
    θ_re = symmetrize_psd_parameters(θ, get_fixed(model))
    η_ca = η isa NamedTuple ? ComponentArray(η) : η
    if dense
        acc = _simulate_sol_accessors(dm, Int(idx), θ_re, η_ca)
        return acc isa _FailedSolve ? nothing : acc
    end
    c = _dev_ll_cache(dm, cache)
    const_cov = get_const_cov(get_individuals(dm)[Int(idx)])
    pre = calculate_prede(model, θ_re, η_ca, const_cov)
    return _ll_solve_de(dm, Int(idx), θ_re, η_ca, c, pre)
end

"""
    conditional_loglikelihood(dm, θ, η; kwargs...) -> Real                 # population
    conditional_loglikelihood(dm, idx::Integer, θ, η; cache=nothing)       # one individual
    conditional_loglikelihood(dm, batch::REBatchInfo, θ, b; const_cache, cache=nothing)  # one batch

Observation log-likelihood `log p(y | θ, η)` (no random-effect prior). The population form
sums over individuals (this is `loglikelihood`); the batch form sums over the batch's
individuals with η built from the flat vector `b`. θ is natural-scale and symmetrized here.
With likelihood weights (`DataModel(...; likelihood_weights)`) the per-individual form
returns `v_i * log p(y_i | θ, η_i)`.
Returns `-Inf` on solve failure or non-finite density.

Without `cache` the forms for one individual or one batch build a new cache for the whole
`DataModel` at every call. In a loop build it once:

```julia
cache = build_likelihood_cache(dm; force_saveat = true)
ll = sum(conditional_loglikelihood(dm, i, θ, η[i]; cache = cache) for i in eachindex(η))
```
"""
conditional_loglikelihood(dm::DataModel, θ::ComponentArray, η; kwargs...) = loglikelihood(
    dm, θ, η; kwargs...
)

function conditional_loglikelihood(
        dm::DataModel, idx::Integer, θ::ComponentArray, η;
        cache = nothing
    )
    _dev_check_idx(:conditional_loglikelihood, dm, idx)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    η_ca = η isa NamedTuple ? ComponentArray(η) : η
    return _loglikelihood_individual(dm, Int(idx), θ_re, η_ca, _dev_ll_cache(dm, cache))
end

function conditional_loglikelihood(
        dm::DataModel, batch::REBatchInfo, θ::ComponentArray, b;
        const_cache::REConstantsCache, cache = nothing
    )
    _dev_check_b(:conditional_loglikelihood, batch, b)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    c = _dev_ll_cache(dm, cache)
    T = promote_type(eltype(θ), eltype(b))
    ll = zero(T)
    for i in get_batch_individuals(batch)
        η_ind = build_eta_individual(dm, i, batch, b, const_cache, θ_re)
        lli = _loglikelihood_individual(dm, i, θ_re, η_ind, c)
        isfinite(lli) || return convert(T, -Inf)::T
        ll += lli
    end
    return convert(T, ll)::T
end

"""
    re_logprior(dm, idx::Integer, θ, η; cache=nothing)                                  # one individual
    re_logprior(dm, batch::REBatchInfo, θ, b; const_cache, cache=nothing, anneal_sds=NamedTuple())  # one batch

Random-effect prior log-density `log p(η | θ)`. The batch form sums over the free grouping
levels of the batch, deduplicated per level. Levels fixed through `constants_re` are
conditioned on: they add no density, only a support check (0, or -Inf when a fixed value lies
outside the support), done once in the batch of the level's first individual. The
per-individual form evaluates the density of every level in the given η, fixed or not.
No ODE. θ is natural-scale and symmetrized here.
`complete_data_loglikelihood == conditional_loglikelihood + re_logprior` at batch scale.

For a simplex-valued random effect (`MvLogitNormal`, `Dirichlet`) with `d + 1` components the
batch form returns the density in the `d` additive-log-ratio coordinates
`u_k = log(x_k / x_{d+1})`, `log p(u | θ) = log p(x | θ) + Σ_k log x_k`; `b` is passed on the
natural scale. The per-individual form returns `log p(x | θ)`, the density with respect to
`x_1, ..., x_d`.

For a `LogNormal` or `MvLogNormal` random effect all forms return the density of `b` itself. `Laplace`
and `FOCEI` expand such effects in `u = log(b)`: [`empirical_bayes`](@ref) returns `exp` of the mode of
`log p(u | θ) = log p(b | θ) + Σ_k log b_k` plus the log-likelihood, and
[`empirical_bayes_covariance`](@ref) refers to `u`.
"""
function re_logprior(
        dm::DataModel, batch::REBatchInfo, θ::ComponentArray, b;
        const_cache::REConstantsCache, cache = nothing,
        anneal_sds::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    _check_re_correlation(dm, "re_logprior")
    _dev_check_b(:re_logprior, batch, b)
    anneal_sds = _as_namedtuple(anneal_sds)
    if _has_chart(dm)
        cbatch, u = _dev_chart(:re_logprior, dm, batch, b; logs = false)
        return _re_logpdf_batch(
            dm, cbatch, θ, u, const_cache, _dev_ll_cache(dm, cache); anneal_sds = anneal_sds
        )::promote_type(eltype(θ), eltype(b))
    end
    return _re_logpdf_batch(
        dm, batch, θ, b, const_cache, _dev_ll_cache(dm, cache); anneal_sds = anneal_sds
    )
end

function re_logprior(dm::DataModel, idx::Integer, θ::ComponentArray, η; cache = nothing)
    _check_re_correlation(dm, "re_logprior")
    _dev_check_idx(:re_logprior, dm, idx)
    model = get_model(dm)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(model))
    η_ca = η isa NamedTuple ? ComponentArray(η) : η
    const_cov = get_const_cov(get_individuals(dm)[Int(idx)])
    dists = build_re_dists(model, θ_re, const_cov)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    (re_cache === nothing || get_eta_template(re_cache) !== nothing) &&
        return get_re_logpdf(get_random(model))(dists, η_ca)
    return _re_logprior_levels(dists, η_ca, re_cache, Int(idx), eltype(θ_re))
end

# Individual with several levels of a random effect: η holds one value per level.
# Constant covariates are constant within an individual, so its own `dists` apply to each.
function _re_logprior_levels(dists, η_ca, re_cache, idx::Int, ::Type{Tθ}) where {Tθ}
    level_ids = get_ind_level_ids(re_cache)[idx]
    lp = zero(promote_type(Tθ, eltype(η_ca)))
    for (ri, re) in enumerate(get_re_names(re_cache))
        dist = getproperty(dists, re)
        v = getproperty(η_ca, re)
        if length(level_ids[ri]) == 1
            lp += _re_value_logpdf(dist, v)
        else
            for vk in v
                lp += _re_value_logpdf(dist, vk)
            end
        end
    end
    return lp
end

"""
    complete_data_loglikelihood(dm, idx::Integer, θ, η; cache=nothing)            # one individual
    complete_data_loglikelihood(dm, batch::REBatchInfo, θ, b; const_cache, cache=nothing, anneal_sds=NamedTuple(), tctx=nothing)  # one batch

Complete-data log-joint `log p(y, η | θ) = log p(y | θ, η) + log p(η | θ)` at one individual or
one batch. The batch form is canonical (the object an empirical-Bayes solver maximizes); the
per-individual form double-counts a shared grouping level's prior in crossed designs, so prefer
the batch form for fitting. θ is symmetrized here. The population form (summing over all
individuals, with η supplied or resolved from a fit) is documented above.

For a simplex-valued random effect (`MvLogitNormal`, `Dirichlet`) with `d + 1` components the
batch form, its gradient and its Hessian refer to the `d` additive-log-ratio coordinates
`u_k = log(x_k / x_{d+1})`: the value is `log p(y, u | θ) = log p(y, x | θ) + Σ_k log x_k`,
the density an empirical-Bayes solver maximizes and `laplace_marginal` expands. `b` is passed
on the natural scale. The per-individual and population forms return `log p(y, x | θ)`.
"""
function complete_data_loglikelihood(
        dm::DataModel, batch::REBatchInfo, θ::ComponentArray, b;
        const_cache::REConstantsCache, cache = nothing,
        anneal_sds::Union{NamedTuple, AbstractDict} = NamedTuple(), tctx = nothing
    )
    _dev_check_b(:complete_data_loglikelihood, batch, b)
    anneal_sds = _as_namedtuple(anneal_sds)
    if _has_chart(dm)
        cbatch, u = _dev_chart(:complete_data_loglikelihood, dm, batch, b; logs = false)
        return _laplace_logf_batch(
            dm, cbatch, θ, u, const_cache, _dev_ll_cache(dm, cache);
            anneal_sds = anneal_sds, tctx = tctx
        )::promote_type(eltype(θ), eltype(b))
    end
    return _laplace_logf_batch(
        dm, batch, θ, b, const_cache, _dev_ll_cache(dm, cache);
        anneal_sds = anneal_sds, tctx = tctx
    )
end

function complete_data_loglikelihood(
        dm::DataModel, idx::Integer, θ::ComponentArray, η; cache = nothing
    )
    _dev_check_idx(:complete_data_loglikelihood, dm, idx)
    c = _dev_ll_cache(dm, cache)
    return conditional_loglikelihood(dm, idx, θ, η; cache = c) +
        re_logprior(dm, idx, θ, η; cache = c)
end

"""
    complete_data_loglikelihood_gradient(dm, batch::REBatchInfo, θ, b; const_cache, cache=nothing) -> Vector

`∇_b log p(y, η | θ)` at the natural-scale batch RE vector `b`, via ForwardDiff. For a single
independent subject, build a singleton batch with `build_re_batch_infos`.

For a simplex-valued random effect (`MvLogitNormal`, `Dirichlet`) with `d + 1` components the
gradient is taken with respect to the `d` additive-log-ratio coordinates
`u_k = log(x_k / x_{d+1})` of each level, of `log p(y, u | θ)` (the batch form of
[`complete_data_loglikelihood`](@ref)), at `u(b)`: `d` entries per simplex level instead of
`d + 1`. `b` is passed on the natural scale.
"""
function complete_data_loglikelihood_gradient(
        dm::DataModel, batch::REBatchInfo, θ::ComponentArray, b;
        const_cache::REConstantsCache, cache = nothing
    )
    _dev_check_b(:complete_data_loglikelihood_gradient, batch, b)
    if _has_chart(dm)
        cbatch, u = _dev_chart(:complete_data_loglikelihood_gradient, dm, batch, b; logs = false)
        return _dev_logf_gradient(
            dm, cbatch, θ, u, const_cache, _dev_ll_cache(dm, cache)
        )::Vector{promote_type(eltype(θ), eltype(b))}
    end
    return _dev_logf_gradient(dm, batch, θ, b, const_cache, _dev_ll_cache(dm, cache))
end

function _dev_logf_gradient(dm, batch, θ, b, const_cache, c)
    f = _LaplaceLogfBatch(dm, batch, θ, const_cache, c)
    # Own the result buffer: the chunk size is chosen at run time, so `gradient` infers `Any`.
    g = Vector{promote_type(eltype(θ), eltype(b))}(undef, length(b))
    ForwardDiff.gradient!(g, f, b)
    return g
end

"""
    complete_data_loglikelihood_hessian(dm, batch::REBatchInfo, θ, b; const_cache, cache=nothing, curvature=ExactHessianCurvature()) -> Matrix

Hessian `H = ∇²_b log p(y, η | θ)` (negative-definite near a mode; the posterior precision is
`-H`). The caller owns `-H`/Cholesky/logdet. `curvature` selects the approximation:
`ExactHessianCurvature()` (default, full second-order AD) or `FisherInformationCurvature(interaction)`
(FOCEI/FOCE Gauss-Newton). Implement `inner_curvature(::YourCurvature, …)` to add your own.

For a simplex-valued random effect (`MvLogitNormal`, `Dirichlet`) with `d + 1` components the
log-joint has no curvature across the simplex, so `H` is returned in the `d`
additive-log-ratio coordinates `u_k = log(x_k / x_{d+1})` of each such level: the Hessian of
`log p(y, u | θ) = log p(y, x(u) | θ) + Σ_k log x_k(u)` at `u(b)`, a square matrix of the
chart dimension (`d` instead of `d + 1` per simplex level, other random effects unchanged).
`b` is still passed on the natural scale. This is the curvature `laplace_marginal` and
[`empirical_bayes_covariance`](@ref) use, and the Hessian of the batch form of
[`complete_data_loglikelihood`](@ref).
"""
function complete_data_loglikelihood_hessian(
        dm::DataModel, batch::REBatchInfo, θ::ComponentArray, b;
        const_cache::REConstantsCache, cache = nothing,
        curvature::AbstractCurvature = ExactHessianCurvature()
    )
    _check_re_correlation(dm, "complete_data_loglikelihood_hessian")
    _dev_check_b(:complete_data_loglikelihood_hessian, batch, b)
    batch, b = _dev_chart(:complete_data_loglikelihood_hessian, dm, batch, b; logs = false)
    return inner_curvature(
        curvature, dm, batch, θ, b, const_cache,
        _dev_ll_cache(dm, cache, curvature), CurvatureWorkspace()
    )
end

"""
    hmm_filter_step!(hmm_priors::Dict{Symbol,Any}, outcome::Symbol, dist, y) -> Distribution

One HMM forward-filter step: condition `dist` on the running `hmm_priors[outcome]`, then
update that entry with the posterior after observing `y` (or the predicted hidden-state
distribution when `y === missing`). Non-HMM distributions pass through unchanged and leave
`hmm_priors` untouched.
"""
hmm_filter_step!(hmm_priors::Dict{Symbol, Any}, outcome::Symbol, dist, y) = _apply_hmm_filter!(
    hmm_priors, outcome, dist, y
)

"""
    obs_distributions(dm, idx, θ, η; cache=nothing, sol_accessors=nothing, hmm_filter=true) -> Vector{<:NamedTuple}

Per-observation-row predicted distributions for individual `idx` at natural-scale `(θ, η)`:
one `NamedTuple{outcome => Distribution}` per row of `get_obs_rows(dm)[idx]`. Solves the ODE
once (or reuses a passed `sol_accessors`). With `hmm_filter=true` (default) HMM outcomes are
forward-filtered in sequence, matching `plot_fits`/`build_plot_cache`. Returns an empty vector
on solve failure.
"""
function obs_distributions(
        dm::DataModel, idx::Integer, θ::ComponentArray, η;
        cache = nothing, sol_accessors = nothing, hmm_filter::Bool = true
    )
    _dev_check_idx(:obs_distributions, dm, idx)
    model = get_model(dm)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(model))
    η_ca = η isa NamedTuple ? ComponentArray(η) : η
    ind = get_individuals(dm)[Int(idx)]
    obs_rows = get_obs_rows(get_row_groups(dm))[Int(idx)]
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    obs_cols = get_obs_cols(dm)
    has_de = get_de(model) !== nothing
    if has_de && sol_accessors === nothing
        c = _dev_ll_cache(dm, cache)
        pre = calculate_prede(model, θ_re, η_ca, const_cov)
        sol_accessors = _ll_solve_de(dm, Int(idx), θ_re, η_ca, c, pre)
        sol_accessors === nothing && return NamedTuple[]
    end
    rowwise_re = _needs_rowwise_random_effects(dm, Int(idx); obs_only = true)
    time_vec = _get_col(get_df(dm), get_time_col(dm))[obs_rows]
    hmm_priors = hmm_filter ? Dict{Symbol, Any}() : nothing
    out = Vector{NamedTuple}(undef, length(obs_rows))
    for i in eachindex(obs_rows)
        vary = _varying_at(dm, ind, i, time_vec)
        η_row = _row_random_effects_at(dm, Int(idx), i, η_ca, rowwise_re; obs_only = true)
        obs = has_de ?
            calculate_formulas_obs(model, θ_re, η_row, const_cov, vary, sol_accessors) :
            calculate_formulas_obs(model, θ_re, η_row, const_cov, vary)
        prs = Pair{Symbol, Any}[]
        for col in obs_cols
            dist = getproperty(obs, col)
            hmm_filter && (
                dist = _apply_hmm_filter!(
                    hmm_priors, col, dist,
                    getfield(obs_series, col)[i]
                )
            )
            push!(prs, col => dist)
        end
        out[i] = NamedTuple(prs)
    end
    return out
end

# ── Posterior / empirical Bayes / marginal ───────────────────────────────────

# Laplace batch forms take a natural-layout batch and mode; simplex REs are evaluated in
# the ALR chart and log-normal ones in log b (see re_batch.jl). The identity for every other model. The chart map is
# invariant under scaling, so a value off the simplex is rejected here.
function _dev_chart(fname::Symbol, dm::DataModel, batch::REBatchInfo, b_star; logs::Bool = true)
    any(_is_chart, get_re_info(batch)) && return batch, b_star     # already converted, and so is b_star
    cbatch = _chart_batch_info(dm, batch; logs)
    cbatch === batch && return batch, b_star
    _dev_check_simplex(fname, dm, cbatch, b_star)
    return cbatch, _chart_from_natural(cbatch, b_star)
end

# A caller's mode: a coordinate on a support edge of finite RE density, up to rounding, moves
# to the value the one-sided term expects (`_edge_held`); outside the support it throws (#589).
function _dev_edge_mode(fname::Symbol, dm::DataModel, batch::REBatchInfo, θ::ComponentArray, b, cache)
    (get_n_b(batch) > 0 && cache.re_support) || return b
    tctx = _safe_theta_ctx(dm, batch, _laplace_floatize(θ), cache)
    tctx === nothing && return b
    bs = float.(collect(b))
    _edge_foreach_coord(dm, batch, tctx.dists) do j, re, d
        v = _laplace_value(bs[j])
        sup = _edge_support(d)
        for (e, s) in zip(sup, (-1, 1))
            isfinite(e) || continue
            tol = 1.0e-12 * max(1.0, abs(e))
            s * (v - e) > tol && throw(
                ArgumentError("$(fname): the value $(v) of the random effect $(re) is outside the support $(sup) of its distribution."),
            )
            abs(v - e) <= tol && _edge_density_finite(d, e) &&
                (bs[j] = (bs[j] - v) + _edge_held(d, e, s))
        end
        return nothing
    end
    return bs
end

# Natural-layout modes at θ_re, one per batch of `infos`. Modes on a support edge are solved as
# the Laplace/FOCEI objective does (#525).
function _dev_bstars(dm::DataModel, infos, θ_re::ComponentArray, constants_re, cache, ebe_options, rng, rescue)
    T = eltype(θ_re)
    ebe_cache = _init_laplace_eval_cache(length(infos), T)
    ebe_cache.edge = _edge_possible(dm)
    bstars, _ = _compute_bstars(
        dm, θ_re, constants_re, cache, ebe_options, rng; rescue = rescue, ebe_cache = ebe_cache,
        logs = true
    )
    return bstars::Vector{Vector{T}}
end

# Modes + aligned batch structure at natural-scale θ. Batch order matches a fresh
# build_re_batch_infos(dm, constants_re), so bstars[bi] pairs with infos[bi]/cc.
function _empirical_bayes_batches(
        dm::DataModel, θ::ComponentArray;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ebe_options::EBEOptions = EBEOptions(), rescue = nothing, ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(), foce::Bool = false
    )
    constants_re = _as_namedtuple(constants_re)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    cache = _with_foce(
        build_likelihood_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true
        ), foce
    )
    _, infos, cc = build_re_batch_infos(dm, constants_re)
    bstars = _dev_bstars(dm, infos, θ_re, constants_re, cache, ebe_options, rng, rescue)
    return bstars, infos, cc, θ_re, cache
end

"""
    empirical_bayes(dm, θ; constants_re=NamedTuple(), ebe_options=EBEOptions(), rescue=nothing, ode_args=(), ode_kwargs=NamedTuple(), serialization=EnsembleThreads(), rng=Xoshiro(42)) -> Vector{Vector{Float64}}
    empirical_bayes(dm, θ, idx::Integer; kwargs...) -> ComponentArray

Empirical-Bayes (posterior-mode) random effects at an arbitrary natural-scale `θ`. The
population form returns the per-batch mode vectors `b*` in `build_re_batch_infos(dm, constants_re)`
order; the per-individual form returns that subject's η as a `ComponentArray`. A mode on the
support edge of a bounded random effect is returned one floating-point number inside the
support (`1e-50` inside for an edge at 0), as the `Laplace` objective holds it. NOT
differentiable in `θ` (the inner mode solver floatizes `θ`); for a θ-gradient of the marginal
use the Laplace fit's analytic gradient.
"""
empirical_bayes(dm::DataModel, θ::ComponentArray; kwargs...) = _empirical_bayes_batches(
    dm, θ; kwargs...
)[1]

function empirical_bayes(dm::DataModel, θ::ComponentArray, idx::Integer; kwargs...)
    _dev_check_idx(:empirical_bayes, dm, idx)
    bstars, infos, cc, θ_re, _ = _empirical_bayes_batches(dm, θ; kwargs...)
    return eta_from_modes(dm, infos, bstars, cc, θ_re)[Int(idx)]
end

"""
    empirical_bayes_covariance(dm, θ, batch, b_star; const_cache, cache=nothing, curvature=ExactHessianCurvature(), jitter=1e-6, max_tries=6, adaptive=false, scale_factor=0.0) -> Union{Matrix, Nothing}
    empirical_bayes_covariance(dm, θ, bstars::AbstractVector; constants_re=NamedTuple(), kwargs...) -> Vector

Curvature-based covariance `Σ = (−H)⁻¹` (natural b-space) of the random effects at an
empirical-Bayes mode, with `H = ∇²_b log p(y, b | θ)`. Together with the mode from
[`empirical_bayes`](@ref) this defines the Laplace (Gaussian) approximation `N(b*, Σ)` to the
random-effect posterior `p(b | y, θ)` - exact when the model is linear in `b` with Gaussian
noise. The batch form takes one mode `b_star` and returns its `Σ`; the vector form takes the
per-batch modes (aligned with `build_re_batch_infos` order) and returns one `Σ` per batch.
Call [`empirical_bayes`](@ref) alone when only the modes are needed - the Hessian is never
computed there. `Σ` is `nothing` when `−H` is not positive definite after jitter, and a 0×0
matrix for a batch whose random effects are all fixed through `constants_re`.
For a simplex-valued random effect (`MvLogitNormal`, `Dirichlet`) with `d + 1` components `H`
and `Σ` refer to its `d` additive-log-ratio coordinates `u_k = log(x_k / x_{d+1})`: `Σ` is the
inverse of the negative [`complete_data_loglikelihood_hessian`](@ref), with `d` rows per
simplex level instead of `d + 1`. For a `LogNormal` or `MvLogNormal` random effect they refer to
`log(b)`, while [`complete_data_loglikelihood_hessian`](@ref) refers to `b`: do not combine the two
without a change of scale. `b_star` is passed on the natural scale. A value outside the support of its random effect
raises an `ArgumentError`.
"""
function empirical_bayes_covariance(
        dm::DataModel, θ::ComponentArray, batch::REBatchInfo, b_star;
        const_cache::REConstantsCache, cache = nothing,
        curvature::AbstractCurvature = ExactHessianCurvature(), jitter = 1.0e-6,
        max_tries::Int = 6, adaptive::Bool = false, scale_factor = 0.0
    )
    _check_re_correlation(dm, "empirical_bayes_covariance")
    _dev_check_b(:empirical_bayes_covariance, batch, b_star)
    T = promote_type(Float64, eltype(θ), eltype(b_star))
    get_batch_re_dim(batch) == 0 && return zeros(T, 0, 0)
    c = _dev_ll_cache(dm, cache, curvature)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    b_star = _dev_edge_mode(:empirical_bayes_covariance, dm, batch, θ_re, b_star, c)
    batch, b_star = _dev_chart(:empirical_bayes_covariance, dm, batch, b_star)
    _, _, chol = _laplace_logdet_negH(
        dm, batch, θ_re, b_star, const_cache, c, nothing, 1;
        jitter = jitter, max_tries = max_tries, adaptive = adaptive,
        scale_factor = scale_factor, hmode = curvature
    )
    (chol === nothing || chol.info != 0) && return nothing
    return convert(Matrix{T}, Matrix(inv(chol)))::Matrix{T}
end

function empirical_bayes_covariance(
        dm::DataModel, θ::ComponentArray, bstars::AbstractVector;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(), ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(), kwargs...
    )
    constants_re = _as_namedtuple(constants_re)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    cache = build_likelihood_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        force_saveat = true
    )
    _, infos, cc = build_re_batch_infos(dm, constants_re)
    length(bstars) == length(infos) ||
        throw(DimensionMismatch("empirical_bayes_covariance: got $(length(bstars)) modes for $(length(infos)) batches."))
    return [
        empirical_bayes_covariance(
                dm, θ, infos[bi], bstars[bi]; const_cache = cc,
                cache = cache, kwargs...
            ) for bi in eachindex(infos)
    ]
end

"""
    laplace_marginal(dm, θ, batch, b_star; const_cache, cache=nothing, jitter=1e-6, max_tries=6, adaptive=false, scale_factor=0.0) -> Real
    laplace_marginal(dm, θ; kwargs...) -> Float64

Laplace-approximate marginal log-likelihood
`log p(y | θ) ≈ log f(b*) + ½·n_b·log(2π) − ½·log det(−H)`. The batch form uses a supplied mode
`b_star`; the population form finds the modes and sums over batches. A mode on or near the
support edge of a bounded univariate random effect gets the one-sided term of the `Laplace`
objective (see the Laplace documentation); the population form solves modes that are pushed
against an edge on the edge. A coordinate of `b_star` within rounding (`1e-12`) of an edge is
taken as a mode on the edge, and a value outside the support raises an `ArgumentError`. In a batch
with a `Gamma`, `Weibull` or `Beta` random effect the density of the random effect is kept exact and
only the rest is expanded, at the mean of the approximating density (see the Laplace
documentation); `b_star` is then only a starting value. A simplex-valued random effect (`MvLogitNormal`, `Dirichlet`)
with `d + 1` components enters through its `d` additive-log-ratio coordinates (`f`, `H` and
`n_b` refer to them); `b_star` is still passed on the natural scale. For a θ-gradient of the
marginal use [`laplace_marginal_gradient`](@ref) (the Laplace fit's analytic envelope +
trace-estimator gradient); naive AD through the recomputed mode is not supported.
At a mode at (or within 8.3 posterior SD of) the location of a `Distributions.Laplace` random
effect (also a truncated one), where its log density has a kink, the integral is split there
into one piece per side, as in the `Laplace` objective (see the Laplace documentation). A
mixture distribution with such a component is integrated by component. Several coupled
coordinates (individuals nested in a site) are integrated along their nested structure. Without
one, e.g. for crossed random effects, a mode at or near a kink gives a warning.
In a batch with a `Distributions.Laplace` outcome `H` is the Fisher-information curvature
`FisherInformationCurvature(true)` where every outcome family of the batch has a closed-form
Fisher information, also when `curvature = ExactHessianCurvature()` is passed: the exact
Hessian at a mode on a kink of that outcome (an observation with zero residual) is one-sided.
[`laplace_marginal_gradient`](@ref) does the same; [`empirical_bayes_covariance`](@ref) and
[`complete_data_loglikelihood_hessian`](@ref) return the curvature that is asked for.
For a model without random effects the population forms (here, in [`ghq_marginal`](@ref),
[`laplace_marginal_gradient`](@ref) and `objective_and_gradient`) return the exact
`log p(y | θ)`, the log-likelihood, and its gradient.
"""
function laplace_marginal(
        dm::DataModel, θ::ComponentArray, batch::REBatchInfo, b_star;
        const_cache::REConstantsCache, cache = nothing,
        curvature::AbstractCurvature = ExactHessianCurvature(), jitter = 1.0e-6,
        max_tries::Int = 6, adaptive::Bool = false, scale_factor = 0.0
    )
    _dev_check_b(:laplace_marginal, batch, b_star)
    c = _dev_ll_cache(dm, cache, curvature)
    b_star = _dev_edge_mode(:laplace_marginal, dm, batch, θ, b_star, c)
    _dev_laplace_kink_warn(:laplace_marginal, dm, (batch,), θ, (b_star,), const_cache, c)
    return _laplace_marginal_batch(
        dm, θ, batch, b_star;
        const_cache, cache = c, curvature, jitter, max_tries, adaptive, scale_factor
    )
end

# Warns once for the batches with a mode at or near a kink of the random-effect density that
# the Laplace value does not split (#607).
function _dev_laplace_kink_warn(fname, dm::DataModel, infos, θ::ComponentArray, bstars, cc, c)
    (c isa AbstractVector ? c[1] : c).re_kink || return nothing
    charts = [_chart_batch_info(dm, info; logs = true) for info in infos]
    # batches of the population form are in the chart layout already, and so are their modes
    bs = [charts[bi] === infos[bi] ? bstars[bi] : _chart_from_natural(charts[bi], bstars[bi]) for bi in eachindex(charts)]
    _warn_re_kink(string(fname), _re_kink_count(dm, charts, θ, bs, cc, c; ghq = false)[2]; ghq = false)
    _warn_mix_unsplit(string(fname), dm, charts, θ, bs, cc, c; ghq = false)
    return nothing
end

function _laplace_marginal_batch(
        dm::DataModel, θ::ComponentArray, batch::REBatchInfo, b_star;
        const_cache::REConstantsCache, cache = nothing,
        curvature::AbstractCurvature = ExactHessianCurvature(), jitter = 1.0e-6,
        max_tries::Int = 6, adaptive::Bool = false, scale_factor = 0.0
    )
    _check_re_correlation(dm, "laplace_marginal")
    T = promote_type(Float64, eltype(θ), eltype(b_star))
    c = _dev_ll_cache(dm, cache, curvature)
    batch, b_star = _dev_chart(:laplace_marginal, dm, batch, b_star)
    h = _batch_hmode(curvature, dm, batch, θ, b_star, const_cache, c)
    hess = (; jitter, max_tries, growth = 10.0, adaptive, scale_factor)
    mix = _kink_mixture(dm, batch, θ, const_cache, c)
    r = mix === nothing ? _power_term(dm, batch, θ, b_star, const_cache, c, 1; hmode = h, grad = false) : _kink_mixture_term(
            dm, batch, θ, b_star, const_cache, c, mix; hessian = hess, hmode = h, grad = false
        )
    (r === nothing && c.re_edge) &&
        (r = _edge_obj_term(dm, batch, θ, b_star, const_cache, c, 1; hessian = hess, hmode = h))
    lf, ld = if r === nothing
        lf = _laplace_logf_batch(dm, batch, θ, b_star, const_cache, c)
        ld, _, _ = _laplace_logdet_negH(
            dm, batch, θ, b_star, const_cache, c, nothing, 1;
            jitter = jitter, max_tries = max_tries, adaptive = adaptive,
            scale_factor = scale_factor, hmode = h
        )
        (lf, ld)
    else
        (r.logf, r.logdet)
    end
    logf = convert(T, lf)::T
    logdet_negH = convert(T, ld)::T
    # `_laplace_logdet_negH` already returns Inf for a degenerate or non-factorizable -H,
    # which makes the result -Inf; warn here (a reporting path) rather than in the hot loop.
    if isinf(logdet_negH)
        @warn "laplace_marginal: the Laplace expansion is invalid at b* (-H degenerate or " *
            "not factorizable; b* may not be a true mode). Returning -Inf."
        return convert(T, -Inf)
    end
    n_b = get_batch_re_dim(batch)
    return logf + (n_b / 2) * log(2 * pi) - logdet_negH / 2
end

function laplace_marginal(
        dm::DataModel, θ::ComponentArray;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        curvature::AbstractCurvature = ExactHessianCurvature(), jitter = 1.0e-6,
        max_tries::Int = 6, adaptive::Bool = false, scale_factor = 0.0, kwargs...
    )
    constants_re = _as_namedtuple(constants_re)
    bstars, infos, cc, θ_re, cache = _empirical_bayes_batches(
        dm, θ; constants_re = constants_re, foce = _foce_of(curvature), kwargs...
    )
    return _laplace_marginal_sum(
        dm, infos, bstars, θ_re, cc, cache; curvature, jitter, max_tries, adaptive, scale_factor
    )
end

# Σ_b w_b log p(y_b | θ) at the modes `bstars`, for the dm and ctx forms.
function _laplace_marginal_sum(dm::DataModel, infos, bstars, θ_re::ComponentArray, cc, cache; kwargs...)
    T = promote_type(Float64, eltype(θ_re))
    isempty(infos) && return convert(T, _dev_marginal_no_re(dm, θ_re, cache))::T
    _dev_laplace_kink_warn(:laplace_marginal, dm, infos, θ_re, bstars, cc, cache)
    total = zero(T)
    for bi in eachindex(infos)
        w = _batch_weight(dm, get_inds(infos[bi]))
        iszero(w) && continue
        lm = _laplace_marginal_batch(
            dm, θ_re, infos[bi], bstars[bi]; const_cache = cc, cache = cache, kwargs...
        )
        total += convert(T, w * lm)::T
    end
    return total
end

# Move a natural-scale θ-gradient onto the transformed scale with the same Jacobian
# the Laplace fit applies to its analytic gradient (laplace.jl `obj_grad`).
function _dev_gradient_scale(dm::DataModel, θ::ComponentArray, grad::ComponentArray, scale::Symbol)
    scale === :untransformed && return grad
    scale === :transformed ||
        throw(ArgumentError("gradient scale must be :untransformed or :transformed, got :$scale."))
    fe = get_fixed(get_model(dm))
    θ_re = symmetrize_psd_parameters(θ, fe)
    return apply_inv_jacobian_T(get_inverse_transform(fe), get_transform(fe)(θ_re), grad)
end

"""
    laplace_marginal_gradient(dm, θ, batch, b_star; const_cache, cache=nothing, scale=:untransformed, curvature=ExactHessianCurvature(), jitter=1e-6, max_tries=6, growth=10.0, adaptive=false, scale_factor=0.0, use_trace_logdet_grad=true, use_hutchinson=false, hutchinson_n=8, rng=Xoshiro(42)) -> (value, gradient)
    laplace_marginal_gradient(dm, θ; constants_re=NamedTuple(), scale=:untransformed, kwargs...) -> (value, gradient)
    laplace_marginal_gradient(ctx::FitContext, θ; scale=:untransformed, kwargs...) -> (value, gradient)

Value AND analytic θ-gradient of the Laplace-approximate marginal log-likelihood
[`laplace_marginal`](@ref) - the exact gradient the `Laplace` fit optimizes, including the
implicit `db*/dθ` envelope correction, so naive AD through the re-optimized mode is not
needed. `value` is identical to `laplace_marginal` at the same arguments. The batch form
takes one supplied mode `b_star`; the population form finds the modes and sums both value and
gradient over batches (subjects are independent, so per-site sums are exact - this is the
federation property; the batch form is unweighted, so with `DataModel(...; weights)` multiply
each batch pair by its batch weight before summing). The population form runs the fit's own objective kernel (including the
block-arrow path for crossed random effects); its modes follow `ebe_options` (default
`EBEOptions()`, plus `rescue`), while `objective_and_gradient(Laplace()/FOCEI(), …)` uses the
method's inner solver settings and so returns the fit's objective and gradient. The `FitContext` form is the same population computation with the
context's caches reused instead of rebuilt per call; kwargs frozen by the context
(`constants_re`, `ode_args`, `ode_kwargs`, the caches) error rather than silently diverge.

Scale contract: `θ` is natural-scale (as everywhere in this API) and `scale` selects the
scale of the RETURNED gradient. `:untransformed` (default) is `∂/∂θ` on the natural scale;
`:transformed` applies the fixed-effects transform Jacobian and returns `∂/∂θ_t` on the
optimizer's transformed scale (`:log`, `:logit`, `Logit(a, b)`, Cholesky, ... - see
`get_transform`). The gradient is a `ComponentArray` on `θ`'s axes for
`:untransformed` and on the transformed-θ axes for `:transformed`.

`use_hutchinson` and `hutchinson_n` are deprecated, to be removed in the next breaking
release (see [`Laplace`](@ref)).
"""
function laplace_marginal_gradient(
        dm::DataModel, θ::ComponentArray, batch::REBatchInfo, b_star;
        const_cache::REConstantsCache, cache = nothing,
        scale::Union{Symbol, AbstractString} = :untransformed,
        curvature::AbstractCurvature = ExactHessianCurvature(), jitter = 1.0e-6,
        max_tries::Int = 6, growth = 10.0, adaptive::Bool = false, scale_factor = 0.0,
        use_trace_logdet_grad::Bool = true, use_hutchinson::Bool = false,
        hutchinson_n::Int = 8, rng::AbstractRNG = _default_rng()
    )
    _check_re_correlation(dm, "laplace_marginal_gradient of one batch")
    _dev_check_b(:laplace_marginal_gradient, batch, b_star)
    _depwarn_hutchinson(use_hutchinson, hutchinson_n)
    scale = _dev_check_scale(scale)
    c = _dev_ll_cache(dm, cache, curvature)
    b_star = _dev_edge_mode(:laplace_marginal_gradient, dm, batch, θ, b_star, c)
    _dev_laplace_kink_warn(:laplace_marginal_gradient, dm, (batch,), θ, (b_star,), const_cache, c)
    batch, b_star = _dev_chart(:laplace_marginal_gradient, dm, batch, b_star)
    h = _batch_hmode(curvature, dm, batch, θ, b_star, const_cache, c)
    hess = (; jitter, max_tries, growth, adaptive, scale_factor)
    mix = _kink_mixture(dm, batch, θ, const_cache, c)
    res = mix === nothing ? _power_term(dm, batch, θ, b_star, const_cache, c, 1; hmode = h, grad = true) : _kink_mixture_term(
            dm, batch, θ, b_star, const_cache, c, mix; hessian = hess, hmode = h, grad = true
        )
    (res === nothing && c.re_edge) &&
        (res = _edge_grad_batch(dm, batch, θ, b_star, const_cache, c, 1; hessian = hess, hmode = h))
    res === nothing && (
        res = _laplace_grad_batch(
            dm, batch, θ, b_star, const_cache, c, nothing, 1;
            jitter = jitter, max_tries = max_tries, growth = growth, adaptive = adaptive,
            scale_factor = scale_factor, use_trace_logdet_grad = use_trace_logdet_grad,
            use_hutchinson = use_hutchinson, hutchinson_n = hutchinson_n, rng = rng,
            hmode = h
        )
    )
    if isinf(res.logdet)
        @warn "laplace_marginal_gradient: the Laplace expansion is invalid at b* (-H " *
            "degenerate or not factorizable; b* may not be a true mode). Returning -Inf."
    end
    n_b = get_batch_re_dim(batch)
    # Pin types: the kernel's fields infer abstractly (its branches build them differently).
    T = promote_type(eltype(θ), eltype(b_star))
    value = convert(T, res.logf + (n_b / 2) * log(2 * pi) - res.logdet / 2)::T
    grad = ComponentArray(convert(Vector{T}, ComponentArrays.getdata(res.grad))::Vector{T}, getaxes(θ))
    return (value, _dev_gradient_scale(dm, θ, grad, scale))
end

function laplace_marginal_gradient(
        dm::DataModel, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, kwargs...
    )
    scale = _dev_check_scale(scale)
    value, grad = _dev_laplace_population(dm, θ; kwargs...)
    return (value, _dev_gradient_scale(dm, θ, grad, scale))
end

function _dev_laplace_setup(dm::DataModel, constants_re, ode_args, ode_kwargs, serialization)
    constants_re = _as_namedtuple(constants_re)
    _, infos, cc = _build_re_chart_batch_infos(dm, constants_re; logs = true)
    cache = build_likelihood_cache(
        dm; ode_args = ode_args, ode_kwargs = _as_namedtuple(ode_kwargs),
        serialization = serialization, force_saveat = true
    )
    return dm, infos, cc, cache, constants_re, serialization
end

# Population value + natural-scale θ-gradient through the fit's own
# `_laplace_objective_and_grad` on a fresh EBE cache: same inner mode solve, block-arrow path
# and batch threading as `fit_model`. Without `inner`, the modes follow `ebe_options`. A
# `rescue` pre-solves the modes into that cache, which then serves them at this θ.
function _dev_laplace_population(
        target, θ::ComponentArray;
        inner = nothing, multistart = nothing, ebe_options::EBEOptions = EBEOptions(),
        rescue = nothing, batch_threading::Bool = false,
        curvature::AbstractCurvature = ExactHessianCurvature(), jitter = 1.0e-6,
        max_tries::Int = 6, growth = 10.0, adaptive::Bool = false, scale_factor = 0.0,
        use_trace_logdet_grad::Bool = true, use_hutchinson::Bool = false,
        hutchinson_n::Int = 8, rng::AbstractRNG = _default_rng(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(), ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(), kink_check::Bool = true,
        outer_ad = nothing
    )
    outer_ad === nothing || _require_enzyme_backend(outer_ad)
    dm, infos, cc, cache0, constants_re, serialization = _dev_laplace_setup(
        target, constants_re, ode_args, ode_kwargs, serialization
    )
    cache = _with_foce(cache0, _foce_of(curvature))
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    zero_grad = ComponentArray(zeros(eltype(θ_re), length(θ_re)), getaxes(θ_re))
    if isempty(infos)
        f = _DevNoREObjective(dm, _dev_ll_cache(dm, cache0), EnsembleSerial(), NamedTuple(), false, nothing)
        return _dev_sweep(f, dm, θ_re, :untransformed, false)
    end
    if inner === nothing
        e = _resolve_ebe_options(ebe_options, dm)
        inner = LaplaceInnerOptions(e.optimizer, e.optim_kwargs, e.adtype, e.grad_tol)
        multistart = LaplaceMultistartOptions(
            e.multistart_n, e.multistart_k, e.grad_tol, e.max_rounds, e.sampling
        )
    end
    inner = _resolve_inner_options(inner, dm)
    multistart = _resolve_multistart_options(multistart, inner)
    _depwarn_hutchinson(use_hutchinson, hutchinson_n)
    j, g, sf = promote(jitter, growth, scale_factor)
    hess = LaplaceHessianOptions(
        j, max_tries, g, adaptive, sf, use_trace_logdet_grad, use_hutchinson, hutchinson_n
    )
    # Float64 as in the fit and the Wald Hessian: the modes are solved at the values of θ,
    # also under an outer ForwardDiff pass
    ebe = _init_laplace_eval_cache(length(infos), Float64)
    ebe.batch_threading = batch_threading
    if rescue !== nothing
        ebe_opts = EBEOptions(
            inner.optimizer, inner.kwargs, inner.adtype, inner.grad_tol, multistart.n,
            multistart.k, multistart.max_rounds, multistart.sampling
        )
        _compute_bstars(
            dm, θ_re, constants_re, cache, ebe_opts, rng; rescue = rescue, ebe_cache = ebe, logs = true
        )
    end
    obj, grad, bstars = _laplace_objective_and_grad(
        dm, infos, θ_re, cc, cache, ebe;
        inner = inner, hessian = hess, cache_opts = LaplaceCacheOptions(0.0),
        multistart = multistart, rng = rng, serialization = serialization, hmode = curvature,
        outer_ad = outer_ad
    )
    kink_check && _dev_laplace_kink_warn(:laplace_marginal_gradient, dm, infos, θ_re, bstars, cc, cache)
    if !isfinite(obj)
        @warn "laplace_marginal_gradient: the Laplace expansion is invalid at b* (-H " *
            "degenerate or not factorizable; b* may not be a true mode). Returning -Inf."
        return (convert(eltype(θ_re), -Inf), zero_grad)
    end
    return (-obj, -grad)
end

# `level` of the GHQ primitives: a positive integer, a NamedTuple of positive per-RE levels,
# or `:auto` (resolved per batch by `_ghq_batch_ll`, as `GHQuadrature()` passes it).
function _dev_ghq_level(level)
    level === :auto && return level
    level = _as_namedtuple(level)
    pos(l) = l isa Integer && l >= 1
    if level isa NamedTuple
        (!isempty(level) && all(pos, values(level))) &&
            return NamedTuple{keys(level)}(map(Int, Tuple(level)))
    elseif pos(level)
        return Int(level)
    end
    throw(ArgumentError("ghq_marginal: `level` must be a positive integer, a NamedTuple of positive per-random-effect levels, or :auto. Got: $(repr(level))"))
end

"""
    ghq_marginal(dm, θ, batch::REBatchInfo; level=3, const_cache, cache=nothing) -> Real
    ghq_marginal(dm, θ; level=3, constants_re=NamedTuple(), ode_args=(), ode_kwargs=NamedTuple()) -> Float64

Gauss-Hermite (Smolyak sparse-grid) marginal log-likelihood `log p(y | θ)` with the adaptive
rule the `GHQuadrature` estimator uses: for each batch the empirical-Bayes mode is solved at
`θ` with the default inner solver of `GHQuadrature()`, and the nodes are centered and scaled
there (in the transport reference space for bounded-support random effects, in the
additive-log-ratio coordinates for a simplex-valued `MvLogitNormal` random effect; `batch` is
the natural-layout batch of `build_re_batch_infos` in every case). `level` is an
`Int` (isotropic) or a `NamedTuple` mapping RE name → level (anisotropic), or `:auto` (the
per-batch level `GHQuadrature(level = :auto)` starts from). The `ForwardDiff` gradient
differentiates the mode and
curvature as well, so it is the gradient of this value. Batches of weight 0 are skipped.
A mode at (or within 8.3 posterior SD of) the location of a `Distributions.Laplace` random
effect (also a truncated one), where its log density has a kink, gets the rule split there
into one piece per side, and a mixture distribution with such a component is integrated by
component. The GHQuadrature documentation lists the batches that keep the unsplit rule, with a
warning for a mode at or near a kink.
"""
function ghq_marginal(
        dm::DataModel, θ::ComponentArray, batch::REBatchInfo;
        level = 3, const_cache::REConstantsCache, cache = nothing
    )
    _ghq_validate_re_distributions(dm, "ghq_marginal", (batch,))
    return _ghq_marginal_batch(dm, θ, _chart_batch_info(dm, batch), level, const_cache, cache, true)
end

# `batch` in the chart layout.
function _ghq_marginal_batch(
        dm::DataModel, θ::ComponentArray, batch::REBatchInfo, level,
        const_cache::REConstantsCache, cache, kink_check::Bool
    )
    level = _dev_ghq_level(level)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    T = eltype(θ_re)
    c = _dev_ll_cache(dm, cache)
    inner = _ghq_inner_kwargs(GHQuadrature(), dm)
    b = _dev_ghq_kink_modes(dm, (batch,), θ_re, const_cache, c, inner, kink_check)[1]
    n_prior = kink_check ? Ref(0) : nothing
    v = _ghq_batch_ll(dm, batch, θ_re, const_cache, c, level, b; inner = inner, n_prior = n_prior)
    n_prior === nothing || _ghq_warn_prior_rule("ghq_marginal", n_prior[])
    return convert(T, v)::T
end

function ghq_marginal(
        dm::DataModel, θ::ComponentArray;
        level = 3, constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    return _ghq_marginal_population(dm, θ, true; level, constants_re, ode_args, ode_kwargs)
end

# `kink_check = false` for the rule check of the `GHQuadrature(level = :auto)` fit, which
# reports modes at a Laplace kink itself.
function _ghq_marginal_population(
        dm::DataModel, θ::ComponentArray, kink_check::Bool;
        level = 3, constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        scale::NamedTuple = NamedTuple()
    )
    level = _dev_ghq_level(level)
    constants_re = _as_namedtuple(constants_re)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    c = build_likelihood_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = EnsembleSerial(), force_saveat = true
    )
    _, infos, cc = _build_re_chart_batch_infos(dm, constants_re)
    return _ghq_marginal_sum(dm, infos, θ_re, cc, c, level, kink_check; scale = scale)
end

# Σ_b w_b log p(y_b | θ) over the chart-layout batches `infos`, for the dm and ctx forms.
function _ghq_marginal_sum(
        dm::DataModel, infos, θ_re::ComponentArray, cc, c, level, kink_check::Bool;
        scale::NamedTuple = NamedTuple()
    )
    T = promote_type(Float64, eltype(θ_re))
    isempty(infos) && return convert(T, _dev_marginal_no_re(dm, θ_re, c))::T
    _ghq_validate_re_distributions(dm, "ghq_marginal", infos)
    total = zero(T)
    inner = _ghq_inner_kwargs(GHQuadrature(), dm)
    bs = _dev_ghq_kink_modes(dm, infos, θ_re, cc, c, inner, kink_check)
    n_prior = kink_check ? Ref(0) : nothing
    for bi in eachindex(infos)
        w = _batch_weight(dm, get_inds(infos[bi]))
        iszero(w) && continue
        total += convert(T, w * _ghq_batch_ll(dm, infos[bi], θ_re, cc, c, level, bs[bi]; inner = inner, n_prior = n_prior, scale = scale))::T
    end
    n_prior === nothing || _ghq_warn_prior_rule("ghq_marginal", n_prior[])
    return total
end

# EB modes for the kink check of the GHQ primitives (#595), solved as `_ghq_batch_ll` would
# solve them and passed on to it, so the value is unchanged; `nothing` entries without a
# Laplace random effect. Warns once for the batches with a mode at or near a kink that the
# rule does not split.
function _dev_ghq_kink_modes(dm::DataModel, infos, θ_re, cc, c, inner, kink_check::Bool)
    bs = Vector{Any}(nothing, length(infos))
    (kink_check && c.re_kink) || return bs
    θf = _laplace_floatize(θ_re)
    for bi in eachindex(infos)
        (get_n_b(infos[bi]) == 0 || iszero(_batch_weight(dm, get_inds(infos[bi])))) && continue
        bs[bi] = _ghq_bstar_batch(dm, infos[bi], θf, cc, c; inner = inner)
    end
    _warn_re_kink("ghq_marginal", _re_kink_count(dm, infos, θf, bs, cc, c; ghq = true)[2]; ghq = true)
    _warn_mix_unsplit("ghq_marginal", dm, infos, θf, bs, cc, c; ghq = true)
    return bs
end

"""
    RandomEffectPosteriorSample{D, W, E}

Posterior draws of a batch's random effects. `draws` is an `n_b × n_samples` matrix (columns
are natural-scale `b` draws); `log_weights` are importance log-weights (`nothing` for
unweighted draws); `ess` is the effective sample size. Access with `get_draws`,
`get_log_weights`, `get_ess`.
"""
struct RandomEffectPosteriorSample{D, W, E}
    draws::D
    log_weights::W
    ess::E
    method::Symbol
end
"""
    get_draws(s::RandomEffectPosteriorSample) -> AbstractMatrix

Natural-scale random-effect draws of one batch, an `n_b × n_samples` matrix with one draw per
column.
"""
@inline get_draws(s::RandomEffectPosteriorSample) = s.draws

"""
    get_log_weights(s::RandomEffectPosteriorSample) -> Union{Nothing, AbstractVector}

Importance log-weights of the draws (one per column of [`get_draws`](@ref)), or `nothing`
for unweighted draws such as MCMC samples.
"""
@inline get_log_weights(s::RandomEffectPosteriorSample) = s.log_weights

"""
    get_ess(s::RandomEffectPosteriorSample)

Effective sample size of the draws.
"""
@inline get_ess(s::RandomEffectPosteriorSample) = s.ess

"""
    sample_random_effect_draws(dm, θ, batch::REBatchInfo, b_star; method=:importance, sampler=nothing, n_samples=100, n_adapt=50, const_cache, cache=nothing, rng=Random.default_rng()) -> RandomEffectPosteriorSample
    sample_random_effect_draws(dm, θ; method=:importance, sampler=nothing, n_samples=100, constants_re=NamedTuple(), rng=Random.default_rng(), ...) -> Vector{RandomEffectPosteriorSample}

Draw from the random-effect posterior `p(η | y, θ)`. `likelihood_weights` of the `DataModel`
are ignored here, as in the SAEM/MCEM E-step.

- `method=:importance` (default, Turing-free): Laplace-Gaussian importance sampling - a Gaussian
  proposal centered at the mode `b_star` with covariance `(−H)⁻¹`
  ([`empirical_bayes_covariance`](@ref)),
  reweighted by `log p(y, η | θ) − log q(η)` (exact/uniform weights for linear-Gaussian models).
  Populates `log_weights`/`ess`. For a simplex-valued random effect (`MvLogitNormal`,
  `Dirichlet`) the proposal is Gaussian in the additive-log-ratio coordinates
  `u_k = log(x_k / x_{d+1})` around `u(b_star)` and the weights are
  `log p(y, u | θ) − log q(u)`, both densities in `u`; the returned draws are the images on
  the simplex (natural scale, `d + 1` rows per level), with `b_star` passed on the natural
  scale. Where `−H` is not positive definite, e.g. at a mode on the edge of the support, there
  is no such proposal and the batch gets no draws (0 columns, `ess` 0); use `:mcmc` for it.
- `method=:mcmc`: draws directly from the exact posterior with a Turing `sampler` (required, e.g.
  `MH()`, `NUTS()`) via the same batch model the MCEM E-step uses; `log_weights`/`ess` are
  `nothing`. `b_star` is unused for `:mcmc`: the chain starts at a draw from the random-effect
  distribution, and its first `n_adapt` steps are discarded.

The population form finds the modes (for `:importance`) and returns one sample per batch.
"""
function sample_random_effect_draws(
        dm::DataModel, θ::ComponentArray, batch::REBatchInfo, b_star;
        method::Symbol = :importance, sampler = nothing, n_samples::Int = 100,
        n_adapt::Int = 50, const_cache::REConstantsCache, cache = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    _check_re_correlation(dm, "sample_random_effect_draws")
    _dev_check_n_samples(:sample_random_effect_draws, n_samples)
    method === :mcmc || _dev_check_b(:sample_random_effect_draws, batch, b_star)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    c = _dev_ll_cache(dm, cache)
    n_b = get_batch_re_dim(batch)
    if method === :mcmc
        sampler === nothing &&
            error("sample_random_effect_draws(method=:mcmc) requires a Turing `sampler`, e.g. MH() or NUTS().")
        n_b == 0 &&
            return RandomEffectPosteriorSample(
            zeros(eltype(θ_re), 0, 0), nothing, nothing, :mcmc
        )
        re_names = get_re_names(get_random(get_model(dm)))
        # the chain starts at a prior draw; NUTS leaves out its n_adapt adaptation steps itself
        burn = _mcmc_sampler_kind(sampler) === :nuts ? 0 : n_adapt
        tkw = (n_samples = burn + n_samples, n_adapt = n_adapt, progress = false)
        samples, _, _ = _mcem_sample_batch(
            _sampling_dm(dm), batch, θ_re, const_cache, c, sampler, tkw, rng, re_names, false, nothing
        )
        return RandomEffectPosteriorSample(samples[:, max(end - n_samples + 1, 1):end], nothing, nothing, :mcmc)
    elseif method === :importance
        n_b == 0 &&
            return RandomEffectPosteriorSample(
            zeros(0, n_samples), zeros(n_samples),
            Float64(n_samples), :importance
        )
        # Simplex REs: proposal and weights in the ALR chart (identity otherwise).
        cbatch, u_star = _dev_chart(:sample_random_effect_draws, dm, batch, b_star)
        Σ = empirical_bayes_covariance(
            _sampling_dm(dm), θ_re, cbatch, u_star; const_cache = const_cache, cache = c
        )
        Σ === nothing &&
            return RandomEffectPosteriorSample(zeros(n_b, 0), Float64[], 0.0, :importance)
        q = MvNormal(collect(float.(u_star)), Symmetric(Matrix(Σ)))
        draws = Matrix{Float64}(undef, n_b, n_samples)
        logw = Vector{Float64}(undef, n_samples)
        for r in 1:n_samples
            u_r = rand(rng, q)
            @inbounds draws[:, r] = _natural_from_chart(cbatch, u_r)
            # chart batch and chart vector: the chart density log p(y, u | θ)
            logp = complete_data_loglikelihood(
                _sampling_dm(dm), cbatch, θ_re, u_r; const_cache = const_cache, cache = c
            )
            @inbounds logw[r] = logp - logpdf(q, u_r)
        end
        w = exp.(logw .- maximum(logw))
        sw = sum(w)
        ess = sw > 0 ? sw^2 / sum(abs2, w) : 0.0
        return RandomEffectPosteriorSample(draws, logw, ess, :importance)
    end
    error("Unknown sample_random_effect_draws method $(method); use :importance or :mcmc.")
end

function sample_random_effect_draws(
        dm::DataModel, θ::ComponentArray;
        method::Symbol = :importance, sampler = nothing, n_samples::Int = 100,
        n_adapt::Int = 50, constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        ebe_options::EBEOptions = EBEOptions(), rescue = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    constants_re = _as_namedtuple(constants_re)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    _dev_check_n_samples(:sample_random_effect_draws, n_samples)
    if method === :mcmc
        θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
        c = build_likelihood_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = EnsembleSerial(), force_saveat = true
        )
        _, infos, cc = build_re_batch_infos(dm, constants_re)
        return [
            sample_random_effect_draws(
                    dm, θ_re, infos[bi], eltype(θ_re)[]; method = :mcmc,
                    sampler = sampler, n_samples = n_samples, n_adapt = n_adapt,
                    const_cache = cc, cache = c, rng = rng
                ) for bi in eachindex(infos)
        ]
    end
    bstars, infos, cc, θ_re, cache = _empirical_bayes_batches(
        dm, θ;
        constants_re = constants_re, ebe_options = ebe_options, rescue = rescue,
        ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization,
        rng = rng
    )
    return [
        sample_random_effect_draws(
                dm, θ_re, infos[bi], bstars[bi]; method = :importance,
                n_samples = n_samples, const_cache = cc, cache = cache, rng = rng
            )
            for bi in eachindex(infos)
    ]
end

# ── Fitting-method protocol: the drivers a new estimator plugs into ───────────

"""
    fit_method(dm, method, args...; kwargs...) -> FitResult

The single method a new `FittingMethod` implements. `fit_model` (which layers on pooled-init
and multistart) dispatches here, so defining `fit_method(dm, ::MyMethod, …)` makes
`fit_model(dm, MyMethod(...))` and `Multistart` work automatically. Implementations usually
delegate to [`fit_fixed_effects`](@ref) (no random effects) or [`fit_laplace_family`](@ref)
(marginal random-effects).
"""
const fit_method = _fit_model

"""
    fit_fixed_effects(dm, method; objective_term=θu->0.0, constants=NamedTuple(),
                      penalty=NamedTuple(), extra_objective=nothing, ode_args=(),
                      ode_kwargs=NamedTuple(), serialization=EnsembleThreads(), rng,
                      theta_0_untransformed=nothing, store_data_model=true, fit_args=()) -> FitResult

Shared driver for fixed-effects-only methods: minimizes `−loglikelihood + penalty +
objective_term(θu) + extra_objective(θu)` over the free parameters, with
constants/bounds/transform/result-packaging handled. `objective_term` is a natural-scale add-on
(e.g. a ridge penalty or a log-prior; MAP passes its prior term here). The fit keywords are
stored in the result as for `MLE`, so downstream uncertainty quantification inherits
`constants`, `penalty` and `extra_objective`. Requires the method to carry
`optimizer`/`optim_kwargs`/`adtype`/`lb`/`ub`/`ignore_model_bounds`.
"""
function fit_fixed_effects(
        dm::DataModel, method; objective_term = _NoOpTerm(),
        constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        extra_objective = nothing, ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true, fit_args::Tuple = ()
    )
    constants = _as_namedtuple(constants)
    penalty = _as_namedtuple(penalty)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    fit_kwargs = (;
        constants, penalty, ode_args, ode_kwargs, serialization, rng,
        theta_0_untransformed, store_data_model, extra_objective,
    )
    return _fit_no_re(
        dm, method; add_term = _combine_add_terms(objective_term, extra_objective),
        constants, penalty, ode_args, ode_kwargs, serialization, rng,
        theta_0_untransformed, store_data_model, fit_args, fit_kwargs
    )
end

"""
    fit_laplace_family(dm, method, curvature::AbstractCurvature, args, fit_kwargs, validate_post_transform; kwargs...) -> FitResult

Shared driver for marginal random-effects methods (Laplace/FOCEI and any custom curvature):
finds the EB modes, assembles the Laplace marginal with the supplied `curvature`, and optimizes
it with the analytic (envelope + trace-estimator) θ-gradient. Swap only the `curvature`
([`AbstractCurvature`](@ref)/[`inner_curvature`](@ref)) to define a new marginal method.
Keywords default to the values `fit_model` uses.
"""
function fit_laplace_family(
        dm::DataModel, method, curvature, args, fit_kwargs, validate_post_transform;
        nan_recovery::Symbol = hasproperty(method, :nan_recovery) ? method.nan_recovery : :backtrack,
        allow_bbo::Bool = true, constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true, extra_objective = nothing
    )
    constants = _as_namedtuple(constants)
    constants_re = _as_namedtuple(constants_re)
    penalty = _as_namedtuple(penalty)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    return _fit_laplace_family(
        dm, method, curvature, args, fit_kwargs, validate_post_transform;
        nan_recovery, allow_bbo, constants, constants_re, penalty, ode_args, ode_kwargs,
        serialization, rng, theta_0_untransformed, store_data_model, extra_objective
    )
end

# ── Joint objective value + θ-gradient (method-dispatched) ────────────────────
# One entry point per estimator family, each reusing the exact route its own fit
# differentiates, so the gradient a caller gets is the gradient the optimizer consumed.

const _DiffResults = ForwardDiff.DiffResults

# Normalizes `scale` (Symbol or string, per the #256 convention) and validates it.
@inline function _dev_check_scale(scale::Union{Symbol, AbstractString})
    s = _as_symbol(scale)
    s in (:untransformed, :transformed) ||
        throw(ArgumentError("gradient scale must be :untransformed or :transformed, got :$s."))
    return s
end

# The penalty enters the log-objective negatively (the fits minimize `-ll + penalty`).
@inline function _dev_penalty_term(θ::ComponentArray, include_penalty::Bool, penalty::NamedTuple)
    (!include_penalty || isempty(keys(penalty))) && return zero(eltype(θ))
    return -penalty_value(θ, penalty)
end

# ∂/∂θ of `-penalty_value(θ, penalty)`, added to an analytic gradient in place.
function _dev_penalty_gradient!(g::ComponentArray, θ::ComponentArray, penalty::NamedTuple)
    for name in keys(penalty)
        w = getfield(penalty, name)
        setproperty!(g, name, getproperty(g, name) .- 2 .* w .* getproperty(θ, name))
    end
    return g
end

# Objective wrappers for the AD sweep: the differentiated argument is the flat coordinate
# vector of the requested scale; `:transformed` differentiates through the inverse
# transform, which is what every fit's optimizer-scale objective does.
struct _DevObjNatural{F, A}
    f::F
    axs::A
end
@inline (o::_DevObjNatural)(x) = o.f(ComponentArray(x, o.axs))

struct _DevObjTransformed{F, I, E, A}
    f::F
    inv_transform::I
    fe::E
    axs::A
end
@inline function (o::_DevObjTransformed)(x)
    return o.f(symmetrize_psd_parameters(o.inv_transform(ComponentArray(x, o.axs)), o.fe))
end

# Single ForwardDiff/DiffResults sweep of a natural-scale objective `f(θ::ComponentArray)`:
# value and gradient (and the Hessian when asked) come out of the one sweep. Another
# `adtype` (MLE/MAP) takes the gradient through DifferentiationInterface, as the fit does.
function _dev_sweep(
        f, dm::DataModel, θ::ComponentArray, scale::Symbol, hessian::Bool; adtype = nothing
    )
    _dev_check_scale(scale)
    fe = get_fixed(get_model(dm))
    θ_re = symmetrize_psd_parameters(θ, fe)
    if scale === :untransformed
        axs = getaxes(θ_re)
        x0 = collect(ComponentArrays.getdata(θ_re))
        g = _DevObjNatural(f, axs)
    else
        θt = get_transform(fe)(θ_re)
        axs = getaxes(θt)
        x0 = collect(ComponentArrays.getdata(θt))
        g = _DevObjTransformed(f, get_inverse_transform(fe), fe, axs)
    end
    if hessian
        res = ForwardDiff.hessian!(_DiffResults.HessianResult(x0), g, x0)
        H = _DiffResults.hessian(res)
        return (
            _DiffResults.value(res),
            ComponentArray(_DiffResults.gradient(res), axs),
            (H .+ H') ./ 2,
        )
    end
    if !(adtype === nothing || adtype isa Optimization.AutoForwardDiff)
        _require_enzyme_backend(adtype)
        DI = Optimization.OptimizationBase.DifferentiationInterface
        # `Duplicated`: the objective captures mutable likelihood caches.
        v, gr = DI.value_and_gradient(g, _normalize_adtype(adtype; duplicated = true), x0)
        return (v, ComponentArray(gr, axs))
    end
    res = ForwardDiff.gradient!(_DiffResults.GradientResult(x0), g, x0)
    return (_DiffResults.value(res), ComponentArray(_DiffResults.gradient(res), axs))
end

# Central FD Jacobian of an analytic gradient, symmetrized: the Laplace/FOCEI Hessian.
function _dev_fd_hessian(g_of_x, x0::Vector{Float64}, step::Real)
    p = length(x0)
    H = Matrix{Float64}(undef, p, p)
    for j in 1:p
        h = step * max(1.0, abs(x0[j]))
        xp = copy(x0)
        xm = copy(x0)
        xp[j] += h
        xm[j] -= h
        H[:, j] .= (g_of_x(xp) .- g_of_x(xm)) ./ (2h)
    end
    return (H .+ H') ./ 2
end

"""
    objective_and_gradient(method, dm, θ; scale=:untransformed, hessian=false, include_penalty=false, penalty=NamedTuple(), kwargs...)
        -> (value, gradient) | (value, gradient, hessian)
    objective_and_gradient(method, ctx::FitContext, θ; same kwargs) -> same

Value AND θ-gradient of `method`'s log-objective at natural-scale `θ`, computed together the
way the corresponding `fit_model` computes them - the shared analytic kernel for
`Laplace`/`FOCEI`, a single ForwardDiff/DiffResults sweep elsewhere. `value` is the method's
core LOG-objective (higher is better, matching the scalar covers `laplace_marginal`,
`ghq_marginal`, `loglikelihood`); the optimizer-side negation, preconditioning and
free/constant merging are not part of the primitive. The gradient is a `ComponentArray` on
`θ`'s axes (`scale = :untransformed`) or on the transformed axes (`:transformed`).

`hessian = true` additionally returns the symmetric Hessian as a plain `Matrix` in the flat
coordinate order of the returned gradient. Per family: `Laplace`/`FOCEI` use central finite
differences over the ANALYTIC gradient (2p gradient evaluations), everything else a
second-order ForwardDiff sweep. Expect ~5-6 digits from the FD-based Hessian and full
precision from the AD one.

`penalty` is excluded by default; pass `include_penalty = true` together with the fit's
`penalty` named tuple to reproduce a penalized fit's objective. `MAP`'s log-priors are not a
penalty and are always part of the `MAP` objective.

Shipped dispatches, and the finer-grained forms:

  - `Laplace`, `FOCEI`: the population [`laplace_marginal_gradient`](@ref) with the method's own
    curvature (exact inner Hessian / Fisher information), Hessian options, inner mode solver
    and `batch_threading`; an explicit `ebe_options` replaces the inner solver. Per-batch form
    `objective_and_gradient(method, dm, θ, batch, b_star; const_cache, …)`; the batch pairs,
    each multiplied by its batch weight, add up to the population pair (the federation property).
  - `GHQuadrature`: sweeps [`ghq_marginal`](@ref); the gradient differentiates the adaptive
    centers and scale as well (they move with `θ`), as the fit does, so the returned gradient
    is the one `fit_model(dm, GHQuadrature())` optimizes.
    Per-batch form `objective_and_gradient(method, dm, θ, batch; const_cache, …)`.
  - `Pooled`: sweeps the plug-in objective `loglikelihood(dm, θ, η(θ))` with AD flowing through
    `η(θ)`, as the pooled fit does. The plug-in `strategies` are derived from the method and `θ`
    unless supplied (`strategies = get_result(res).strategies` reproduces a fit exactly), and
    `eta = …` freezes η instead. Population form only: the plug-in strategies are calibrated on
    the whole data set.
  - `MLE`, `MAP`: sweeps `loglikelihood` (plus `logprior` for `MAP`). `MLE` also has the
    per-individual form `objective_and_gradient(MLE(), dm, θ, idx)`. Like `fit_model`, these
    require a model WITHOUT random effects; use `Laplace`, `SAEM` or `MCMC` otherwise. The
    gradient uses the method's `adtype` (for example `MLE(; adtype = AutoEnzyme())` with Enzyme
    loaded, evaluated serially as in the fit); `hessian = true` is always ForwardDiff. The other
    families differentiate with ForwardDiff whatever their `adtype`.

Per-batch and per-individual pairs are unweighted: with `DataModel(...; weights)`, multiply
each by its batch (individual) weight before summing to obtain the population pair.

The `FitContext` form (`Laplace`, `FOCEI`, `GHQuadrature`, `MLE`, `MAP`, `Pooled`) returns
identical results and reuses the context's batch infos, constant-RE cache and likelihood cache
instead of rebuilding them per call - the form to use inside an iterating (e.g. federated)
loop. `Pooled`/`MLE`/`MAP` reuse only the likelihood cache (they have no free random effects to
batch, and `Pooled` recalibrates its plug-in `strategies` at every θ by construction). Options
frozen at `build_fit_context` time (`constants_re`, `ode_args`, `ode_kwargs`, and the caches
themselves) are not accepted per call and error if passed.

A user-defined `FittingMethod` plugs into downstream tooling (federated aggregation,
uncertainty workflows) by adding its own `objective_and_gradient` method.
"""
function objective_and_gradient(method::FittingMethod, dm::DataModel, θ::ComponentArray; kwargs...)
    return error(
        "objective_and_gradient is not defined for $(typeof(method)). It ships for Laplace, " *
            "FOCEI, GHQuadrature, Pooled, MLE and MAP; sampling-based methods (SAEM/MCEM/MCMC/VI) " *
            "have no deterministic θ-objective. Add a method for your own FittingMethod."
    )
end

for f in (:fit_fixed_effects, :fit_laplace_family)
    @eval $f(::DataModel, ::_MethodChain, args...; kwargs...) =
        throw(ArgumentError($("$(f) takes one method. A chain of methods is fitted with fit_model.")))
end
objective_and_gradient(::_MethodChain, args...; kwargs...) =
    throw(ArgumentError("objective_and_gradient takes one method, not a chain of methods."))

# ── Laplace / FOCEI: the shared analytic kernel ───────────────────────────────

_dev_curvature(::Laplace) = ExactHessianCurvature()
_dev_curvature(method::FOCEI) = FisherInformationCurvature(method.interaction)

# The method's own Laplace-Hessian block (jitter, trace estimator, ...), so the primitive is
# configured like the fit; explicit kwargs win.
function _dev_laplace_kwargs(method, kwargs)
    h = method.hessian
    opts = NamedTuple(n => getfield(h, n) for n in fieldnames(typeof(h)))
    return merge((; curvature = _dev_curvature(method)), opts, NamedTuple(kwargs))
end

# `target` is a `DataModel` or a `FitContext` (defined below); dispatch picks the route.
_dev_dm(dm::DataModel) = dm

# Population form: also the method's inner mode solve and batch threading; an explicit
# `ebe_options` replaces the inner solve.
function _dev_laplace_pop_kwargs(method, kwargs)
    base = _dev_laplace_kwargs(method, kwargs)
    bt = (; batch_threading = _batch_threading(method))
    haskey(kwargs, :ebe_options) && return merge((; outer_ad = _laplace_outer_ad(method.adtype)), bt, base)
    return merge(
        (; inner = method.inner, multistart = method.multistart, outer_ad = _laplace_outer_ad(method.adtype)),
        bt, base
    )
end

function _dev_laplace_pair(target, θ::ComponentArray, call_kwargs, include_penalty, penalty)
    v, g = _dev_laplace_population(target, θ; call_kwargs...)
    if include_penalty && !isempty(keys(penalty))
        v += _dev_penalty_term(θ, true, penalty)
        g = _dev_penalty_gradient!(g, θ, penalty)
    end
    return (v, g)
end

# `invokelatest` as in `fit_model`: the helpers of a model that was built in the same call are
# newer than the caller.
function objective_and_gradient(
        method::Union{Laplace, FOCEI, GHQuadrature, Pooled, MLE, MAP}, dm::DataModel, θ::ComponentArray;
        kwargs...
    )
    return Base.invokelatest(_dev_og, method, dm, θ; kwargs...)
end

_dev_og(method::Union{Laplace, FOCEI}, dm::DataModel, θ; kwargs...) = _dev_laplace_og(method, dm, θ; kwargs...)

# Shared body for the `dm` and `FitContext` forms (`target` is either).
function _dev_laplace_og(
        method::Union{Laplace, FOCEI}, target, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false,
        include_penalty::Bool = false,
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        fd_step::Real = 1.0e-5, kwargs...
    )
    scale = _dev_check_scale(scale)
    penalty = _as_namedtuple(penalty)
    call_kwargs = _dev_laplace_pop_kwargs(method, kwargs)
    dm = _dev_dm(target)
    fe = get_fixed(get_model(dm))
    θ_re = symmetrize_psd_parameters(θ, fe)
    value, grad = _dev_laplace_pair(target, θ_re, call_kwargs, include_penalty, penalty)
    scaled = _dev_gradient_scale(dm, θ_re, grad, scale)
    hessian || return (value, scaled)
    # FD over the analytic gradient, in the coordinates of the requested scale. The call
    # above has checked the modes for kinks.
    fd_kwargs = merge(call_kwargs, (; kink_check = false))
    if scale === :untransformed
        axs = getaxes(θ_re)
        x0 = collect(ComponentArrays.getdata(θ_re))
        g_of_x = function (xv)
            θx = ComponentArray(xv, axs)
            _, gx = _dev_laplace_pair(target, θx, fd_kwargs, include_penalty, penalty)
            return collect(gx)
        end
    else
        θt = get_transform(fe)(θ_re)
        axs = getaxes(θt)
        x0 = collect(ComponentArrays.getdata(θt))
        it = get_inverse_transform(fe)
        g_of_x = function (xv)
            θx = symmetrize_psd_parameters(it(ComponentArray(xv, axs)), fe)
            _, gx = _dev_laplace_pair(target, θx, fd_kwargs, include_penalty, penalty)
            return collect(_dev_gradient_scale(dm, θx, gx, :transformed))
        end
    end
    return (value, scaled, _dev_fd_hessian(g_of_x, x0, fd_step))
end

function objective_and_gradient(
        method::Union{Laplace, FOCEI}, dm::DataModel, θ::ComponentArray,
        batch::REBatchInfo, b_star; scale::Union{Symbol, AbstractString} = :untransformed, kwargs...
    )
    scale = _dev_check_scale(scale)
    return laplace_marginal_gradient(
        dm, θ, batch, b_star; scale = scale, _dev_laplace_kwargs(method, kwargs)...
    )
end

# ── GHQuadrature: the fit's fixed-center quadrature sum ───────────────────────

struct _DevGHQObjective{D, B, C, K, L, P}
    dm::D
    infos::B
    const_cache::C
    cache::K
    level::L
    penalty::P
    include_penalty::Bool
    weighted::Bool
end

@inline function (o::_DevGHQObjective)(θ::ComponentArray)
    total = _dev_penalty_term(θ, o.include_penalty, o.penalty)
    isempty(o.infos) && return total + _dev_marginal_no_re(o.dm, θ, o.cache)
    for bi in eachindex(o.infos)
        w = o.weighted ? _batch_weight(o.dm, get_inds(o.infos[bi])) : 1.0
        iszero(w) && continue
        total += w * _ghq_marginal_batch(
            o.dm, θ, o.infos[bi], o.level, o.const_cache, o.cache, false
        )
    end
    return total
end

# The kink check of the GHQ objective (#595), once per call and outside the AD sweep.
function _dev_ghq_kink_warn(o::_DevGHQObjective, θ::ComponentArray)
    _re_kink_possible(o.dm) || return nothing
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(o.dm)))
    _dev_ghq_kink_modes(
        o.dm, o.infos, θ_re, o.const_cache, _dev_ll_cache(o.dm, o.cache),
        _ghq_inner_kwargs(GHQuadrature(), o.dm), true
    )
    return nothing
end

function _dev_og(
        method::GHQuadrature, dm::DataModel, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false,
        include_penalty::Bool = false,
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        level = method.level, constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        cache = nothing
    )
    scale = _dev_check_scale(scale)
    _, infos, cc = _build_re_chart_batch_infos(dm, _as_namedtuple(constants_re))
    _ghq_validate_re_distributions(dm, "GHQuadrature", infos)
    c = cache === nothing ?
        build_likelihood_cache(
            dm; ode_args = ode_args, ode_kwargs = _as_namedtuple(ode_kwargs),
            serialization = EnsembleSerial(), force_saveat = true
        ) : cache
    f = _DevGHQObjective(
        dm, infos, cc, c, level, _as_namedtuple(penalty), include_penalty, true
    )
    _dev_ghq_kink_warn(f, θ)
    return _dev_sweep(f, dm, θ, scale, hessian)
end

function objective_and_gradient(
        method::GHQuadrature, dm::DataModel, θ::ComponentArray, batch::REBatchInfo;
        const_cache::REConstantsCache, cache = nothing, scale::Union{Symbol, AbstractString} = :untransformed,
        hessian::Bool = false, level = method.level
    )
    scale = _dev_check_scale(scale)
    _ghq_validate_re_distributions(dm, "GHQuadrature", (batch,))
    f = _DevGHQObjective(
        dm, [_chart_batch_info(dm, batch)], const_cache, _dev_ll_cache(dm, cache), level, NamedTuple(), false, false
    )
    _dev_ghq_kink_warn(f, θ)
    return _dev_sweep(f, dm, θ, scale, hessian)
end

# ── Pooled: AD through the plug-in η(θ) ──────────────────────────────────────

struct _DevPooledObjective{D, K, S, T, E, P}
    dm::D
    cache::K
    serialization::S
    strategies::T
    eta::E
    penalty::P
    include_penalty::Bool
end

@inline function (o::_DevPooledObjective)(θ::ComponentArray)
    η = o.eta === nothing ? _compute_pooled_etas(o.dm, θ, o.strategies) : o.eta
    ll = loglikelihood(
        o.dm, θ, η; cache = o.cache, serialization = o.serialization
    )
    return ll + _dev_penalty_term(θ, o.include_penalty, o.penalty)
end

# The plug-in strategies the pooled fit derives before optimizing (`_fit_pooled`).
function _dev_pooled_strategies(dm::DataModel, θ::ComponentArray, method, rng::AbstractRNG)
    fe = get_fixed(get_model(dm))
    strategies = _pooled_plugin_strategies(dm, θ; mc_draws = method.mc_draws, rng = rng)
    return _pooled_dual_safe_strategies(
        dm, θ, get_transform(fe)(θ), get_inverse_transform(fe),
        strategies, method.mc_draws, rng
    )
end

function _dev_og(
        method::Pooled, dm::DataModel, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false,
        include_penalty::Bool = false,
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        strategies = nothing, eta = nothing,
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(), cache = nothing,
        rng::AbstractRNG = _default_rng()
    )
    scale = _dev_check_scale(scale)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    strat = strategies === nothing ?
        _dev_pooled_strategies(dm, θ_re, method, rng) : strategies
    c = cache === nothing ?
        build_likelihood_cache(
            dm; ode_args = ode_args, ode_kwargs = _as_namedtuple(ode_kwargs),
            serialization = serialization, force_saveat = true
        ) : cache
    f = _DevPooledObjective(
        dm, c, serialization, strat, eta, _as_namedtuple(penalty), include_penalty
    )
    return _dev_sweep(f, dm, θ, scale, hessian)
end

# ── MLE / MAP: the fixed-effects log-likelihood (plus MAP's log-priors) ───────

struct _DevNoREObjective{D, K, S, P, F}
    dm::D
    cache::K
    serialization::S
    penalty::P
    include_penalty::Bool
    fe::F     # `nothing` for MLE; the fixed-effects block (log-priors) for MAP
end

@inline function (o::_DevNoREObjective)(θ::ComponentArray)
    ll = loglikelihood(
        o.dm, θ, ComponentArray(); cache = o.cache, serialization = o.serialization
    )
    lp = o.fe === nothing ? zero(ll) : logprior(o.fe, θ)
    return ll + lp + _dev_penalty_term(θ, o.include_penalty, o.penalty)
end

function _dev_og(
        method::Union{MLE, MAP}, dm::DataModel, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false,
        include_penalty::Bool = false,
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(), cache = nothing
    )
    scale = _dev_check_scale(scale)
    _require_no_random_effects(dm)
    serialization = _ad_serialization(method.adtype, serialization)
    fe = get_fixed(get_model(dm))
    c = cache === nothing ?
        build_likelihood_cache(
            dm; ode_args = ode_args, ode_kwargs = _as_namedtuple(ode_kwargs),
            serialization = serialization, force_saveat = true
        ) : cache
    f = _DevNoREObjective(
        dm, c, serialization, _as_namedtuple(penalty), include_penalty,
        method isa MAP ? fe : nothing
    )
    return _dev_sweep(f, dm, θ, scale, hessian; adtype = method.adtype)
end

struct _DevIndividualObjective{D, K}
    dm::D
    idx::Int
    cache::K
end

@inline function (o::_DevIndividualObjective)(θ::ComponentArray)
    return conditional_loglikelihood(o.dm, o.idx, θ, ComponentArray(); cache = o.cache)
end

function objective_and_gradient(
        method::MLE, dm::DataModel, θ::ComponentArray, idx::Integer;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false, cache = nothing
    )
    scale = _dev_check_scale(scale)
    _require_no_random_effects(dm)
    f = _DevIndividualObjective(dm, Int(idx), _dev_ll_cache(dm, cache))
    return _dev_sweep(f, dm, θ, scale, hessian; adtype = method.adtype)
end

# ── MCEM M-step Q primitives ──────────────────────────────────────────────────
# The Monte-Carlo Q(θ) = Σ_b (1/M) Σ_m log f(y_b, η_b^m | θ) at FIXED posterior draws,
# split (as the MCEM fit is) into a Q1 part (full complete-data loglik, needs the ODE)
# and a Q2 part (RE-prior only). Both reuse the exact fit kernels `_mcem_Q`/`_mcem_Q2`,
# so the returned value is bit-identical to the fit's M-step Q at the same arguments.

"""
    mcem_q_partition(dm; constants=NamedTuple()) -> (q1, q2)

Partition the free (non-`constants`) fixed-effect names into the MCEM M-step's two
independent sub-problems: `q1` (names appearing in observation-side blocks, whose Q term
needs the ODE/likelihood) and `q2` (names appearing only in `@randomEffects` distribution
expressions, no ODE). Public wrapper over the partition the MCEM fit uses internally.
"""
function mcem_q_partition(
        dm::DataModel; constants::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    constants = _as_namedtuple(constants)
    fe = get_fixed(get_model(dm))
    free = [n for n in get_names(fe) if !(n in keys(constants))]
    return _partition_q1_q2_names(get_model(dm), free)
end

# Default free set for a part: partition ALL fixed-effect names (callers freeze a
# complement by passing an explicit `free_names` subset).
function _mcem_resolve_free_names(dm::DataModel, part::Symbol, free_names)
    free_names !== nothing && return collect(Symbol, free_names)
    p = _partition_q1_q2_names(get_model(dm), collect(Symbol, get_names(get_fixed(get_model(dm)))))
    return part === :q1 ? p.q1 : p.q2
end

# Per-batch weights: `nothing` (uniform/MCMC) when every batch is unweighted, else
# per-batch self-normalized weights (matching `_mcem_Q_core`'s sum-to-one convention).
function _mcem_weights_from_draws(draws)
    all(get_log_weights(d) === nothing for d in draws) && return nothing
    return map(draws) do d
        n = size(get_draws(d), 2)
        lw = get_log_weights(d)
        lw === nothing && return fill(1.0 / max(n, 1), n)
        isempty(lw) && return Float64[]     # no draws: the Q kernel reports the batch
        w = exp.(lw .- maximum(lw))
        return w ./ sum(w)
    end
end

# Build the fit's exact caches + per-batch sample/weight matrices from a draw vector.
function _mcem_q_setup(
        dm::DataModel, draws, constants_re, serialization::SciMLBase.EnsembleAlgorithm, cache
    )
    _check_re_correlation(dm, "mcem_q_objective_and_gradient")
    constants_re = _as_namedtuple(constants_re)
    _, batch_infos, const_cache = build_re_batch_infos(dm, constants_re)
    _dev_check_draws(:mcem_q_objective_and_gradient, batch_infos, draws)
    ll_cache = cache === nothing ?
        build_ll_cache(dm; serialization = serialization, force_saveat = true) : cache
    samples_by_batch = [get_draws(d) for d in draws]
    weights_by_batch = _mcem_weights_from_draws(draws)
    return batch_infos, const_cache, ll_cache, samples_by_batch, weights_by_batch
end

# θ_u (natural) -> scalar Q, reusing the fit's Q1/Q2 kernels verbatim.
struct _MCEMQObjective{D, B, C, L, S, W, E}
    dm::D
    batch_infos::B
    const_cache::C
    ll_cache::L
    samples_by_batch::S
    weights_by_batch::W
    serialization::E
    part::Symbol
end
@inline function (o::_MCEMQObjective)(θu::ComponentArray)
    q = if o.part === :q1
        _mcem_Q(
            o.dm, o.batch_infos, θu, o.const_cache, o.ll_cache,
            o.samples_by_batch, o.weights_by_batch; serialization = o.serialization
        )
    else
        _mcem_Q2(
            o.dm, o.batch_infos, θu, o.const_cache, o.ll_cache,
            o.samples_by_batch, o.weights_by_batch; serialization = o.serialization
        )
    end
    # The fit kernels flag an invalid Q with +Inf (the minimized sign); Q is maximized.
    return isfinite(q) ? q : oftype(q, -Inf)
end

# Free-subset reconstruction: differentiate only the coordinates `free_idx`, freezing the
# complement at the template — the M-step's per-part reparametrization.
struct _MCEMFreeObj{F, I, T, A}
    f::F
    to_natural::I
    tmpl::T
    axs_full::A
    free_idx::Vector{Int}
end
@inline (o::_MCEMFreeObj)(x) =
    o.f(o.to_natural(_merge_free_into_full(o.tmpl, o.free_idx, x, o.axs_full)))

# Value and gradient over the coordinates `free_idx` of `θ_at` (θ at the working scale).
function _mcem_free_sweep(f::F, to_natural::I, θ_at::ComponentArray, free_idx::Vector{Int}) where {F, I}
    T = eltype(θ_at)
    tmpl = collect(ComponentArrays.getdata(θ_at))
    x0 = tmpl[free_idx]
    g = _MCEMFreeObj(f, to_natural, tmpl, getaxes(θ_at), free_idx)
    res = ForwardDiff.gradient!(_DiffResults.GradientResult(x0), g, x0)
    return (_DiffResults.value(res)::T, _DiffResults.gradient(res)::Vector{T})
end

# Single DiffResults sweep of `qf(θ_u)` over the `free_names` subset (mirror of
# `_dev_sweep`, but freezing the complement at `θ`). Returns (Q, gradient on free axes).
# The names are run-time values, so they enter only the gradient's axes: the sweep itself
# works on positions and infers.
function _mcem_dev_sweep(qf, dm::DataModel, θ::ComponentArray, free_names::Vector{Symbol}, scale::Symbol)
    scale = _dev_check_scale(scale)
    fe = get_fixed(get_model(dm))
    θ_re = symmetrize_psd_parameters(θ, fe)
    T = eltype(θ_re)
    θ_at = scale === :untransformed ? θ_re : get_transform(fe)(θ_re)
    pos = ComponentArray(collect(1:length(θ_at)), getaxes(θ_at))
    free = ComponentArray(NamedTuple{Tuple(free_names)}(Tuple(getproperty(pos, n) for n in free_names)))
    Q, grad = if isempty(free_names)
        (convert(T, qf(θ_re))::T, T[])
    else
        free_idx = ComponentArrays.getdata(free)::Vector{Int}
        scale === :untransformed ? _mcem_free_sweep(qf, identity, θ_at, free_idx) :
            _mcem_free_sweep(qf, get_inverse_transform(fe), θ_at, free_idx)
    end
    return (Q::T, ComponentArray(grad::Vector{T}, getaxes(free))::ComponentVector{T, Vector{T}})
end

"""
    mcem_q_objective_and_gradient(dm, θ, draws; part=:q1, free_names=nothing, scale=:transformed, constants_re=NamedTuple(), serialization=EnsembleThreads(), cache=nothing) -> (Q, gradient)
    mcem_q_objective_and_gradient(dm, θ, draws, idx; ...) -> (Q, gradient)

Value and θ-gradient of one MCEM M-step Q-function at FIXED posterior `draws`
(`Vector{RandomEffectPosteriorSample}`, one per batch, e.g. from
[`sample_random_effect_draws`](@ref) or [`mcem_e_step`](@ref)).

`part=:q1` evaluates the full complete-data Q (reuses `_mcem_Q`); `part=:q2` evaluates the
RE-prior-only Q (reuses `_mcem_Q2`), so the returned value is bit-identical to the fit's
M-step Q at the same arguments. `free_names` selects the differentiated subset (defaults to
the `part`'s partition over all fixed effects; the complement is frozen at `θ`); `gradient`
is a `ComponentArray` on those free axes at `scale` (`:transformed` or `:untransformed`).

The per-batch form (`idx`) returns batch `idx`'s Q contribution; summing over `idx` equals
the population form (the per-subject seam for DP clipping / federation).

Where Q is undefined (a draw or observation with zero density, or a batch without retained
draws), `Q` is `-Inf` and the gradient is zero.
"""
function mcem_q_objective_and_gradient(
        dm::DataModel, θ::ComponentArray,
        draws::AbstractVector{<:RandomEffectPosteriorSample};
        part::Symbol = :q1,
        free_names::Union{Nothing, AbstractVector} = nothing,
        scale::Union{Symbol, AbstractString} = :transformed,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        cache = nothing
    )
    part in (:q1, :q2) || error("mcem_q_objective_and_gradient: `part` must be :q1 or :q2, got :$part.")
    fnames = _mcem_resolve_free_names(dm, part, free_names)
    bi, cc, llc, sbb, wbb = _mcem_q_setup(dm, draws, constants_re, serialization, cache)
    qf = _MCEMQObjective(dm, bi, cc, llc, sbb, wbb, serialization, part)
    return _mcem_dev_sweep(qf, dm, θ, fnames, _as_symbol(scale))
end

function mcem_q_objective_and_gradient(
        dm::DataModel, θ::ComponentArray,
        draws::AbstractVector{<:RandomEffectPosteriorSample}, idx::Integer;
        part::Symbol = :q1,
        free_names::Union{Nothing, AbstractVector} = nothing,
        scale::Union{Symbol, AbstractString} = :transformed,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        cache = nothing
    )
    part in (:q1, :q2) || error("mcem_q_objective_and_gradient: `part` must be :q1 or :q2, got :$part.")
    fnames = _mcem_resolve_free_names(dm, part, free_names)
    bi, cc, llc, sbb, wbb = _mcem_q_setup(dm, draws, constants_re, serialization, cache)
    idx = _dev_check_index(:mcem_q_objective_and_gradient, "batch", idx, length(bi))
    wbb_i = wbb === nothing ? nothing : wbb[idx:idx]
    qf = _MCEMQObjective(dm, bi[idx:idx], cc, llc, sbb[idx:idx], wbb_i, serialization, part)
    return _mcem_dev_sweep(qf, dm, θ, fnames, _as_symbol(scale))
end

# ── MCEM E-step primitive (state-threaded) ────────────────────────────────────
# One outer-iteration E-step, faithful to the MCEM fit loop's sampling: correct
# sampler dispatch (SaemixMH/Turing MCMC or importance sampling), `sample_schedule`,
# warm-start, and prior-mean first-iteration seeding. The per-batch draws are
# deterministic in the per-batch RNGs (independent of thread scheduling), so this
# serial replication is bit-identical to the fit's E-step at the same `θ`/`rng`.

const _MCEMLastParams = Union{Nothing, NamedTuple, AbstractVector, _AdaptiveMHState, _SaemixMHState}

# Fresh state (iter 1): build caches, spawn per-batch RNGs, seed warm-start from the
# prior mean exactly as the fit's pre-loop does (`_em_seed_batch_b`/`_b_to_last_params`).
# Only Turing samplers start there; the native samplers draw their first start from the prior.
function _mcem_estep_init(dm::DataModel, θ::ComponentArray, method::MCEM, rng::AbstractRNG, constants_re)
    _check_re_correlation(dm, "mcem_e_step")
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && error("mcem_e_step requires random effects; MLE/MAP are for fixed-effects models.")
    re_types = get_re_types(get_random(get_model(dm)))
    constants_re = _normalize_constants_re(dm, _as_namedtuple(constants_re))
    const_cache = _build_constants_cache(dm, constants_re)
    _, batch_infos, _ = _build_re_batch_infos(dm, constants_re)
    ll_cache = build_ll_cache(dm; serialization = EnsembleSerial(), force_saveat = true)
    cache1 = ll_cache isa Vector ? ll_cache[1] : ll_cache
    nb = length(batch_infos)
    batch_rngs = _mcem_thread_rngs(rng, nb)
    last_params = Vector{_MCEMLastParams}(undef, nb)
    fill!(last_params, nothing)
    for bi in 1:nb
        info = batch_infos[bi]
        get_n_b(info) == 0 && continue
        b_init = _em_seed_batch_b(dm, info, θ, const_cache, cache1, rng, re_names, bi, "MCEM")
        last_params[bi] = _b_to_last_params(b_init, info, re_names)
    end
    proposal_blocks = method.e_step isa MCEM_IS ?
        [_is_init_proposal_blocks(dm, batch_infos[bi], θ, cache1, re_names, re_types) for bi in 1:nb] :
        nothing
    return (
        iter = 1, prev_use_mcmc = nothing, last_params = last_params, batch_rngs = batch_rngs,
        proposal_blocks = proposal_blocks, constants_re = constants_re,
        const_cache = const_cache, ll_cache = ll_cache,
        cache1 = cache1, batch_infos = batch_infos, re_names = re_names, re_types = re_types,
        samples_by_batch = Vector{Matrix{Float64}}(undef, nb),
        weights_store = Vector{Union{Nothing, Vector{Float64}}}(nothing, nb),
        ess_store = fill(NaN, nb), batches_buf = Int[], ramp_full = true,
    )
end

"""
    mcem_e_step(dm, θ, method::MCEM, state; rng=Random.default_rng(), constants_re=NamedTuple())
        -> (draws::Vector{RandomEffectPosteriorSample}, new_state)

Run ONE MCEM E-step at `θ`, exactly as one iteration of the MCEM fit loop does: it draws
`p(η_b | y_b, θ)` per batch with the method's sampler (`method.e_step`; `likelihood_weights`
are ignored, as in the fit), honoring
`sample_schedule` and warm-start (every batch is refreshed). Pass `state === nothing` on the first
call (reproduces the fit's prior-mean seeding); thread the returned `new_state` into the
next call so warm-start / IS-proposal adaptation / per-batch RNGs persist across iterations.
`constants_re` is fixed by the first call; a later call may omit it, and a different one is an
`ArgumentError`.

With `MCEM_IS(ramp = true)` the number of draws per batch follows the fit's ramp, which
depends on `state.iter` and the method's `maxiters`. `new_state.ramp_full` is `false` while that
number is below `n_samples`; the fit does not stop on its convergence test in such an
iteration, and a driver should not either. It is `true` for MCMC E-steps.

Returns the per-batch posterior draws (feed directly to [`mcem_q_objective_and_gradient`](@ref))
and the updated state. Draws are deterministic in the per-batch RNGs, so a fixed `rng` on the
first call reproduces the fit's E-step draws.
"""
function mcem_e_step(
        dm::DataModel, θ::ComponentArray, method::_MCEMLike, state;
        rng::AbstractRNG = Random.default_rng(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    _em_no_map(method, "mcem_e_step", "MCEM")
    # draws target the unweighted conditional posterior (likelihood weights act on the M-step)
    dm_s = _sampling_dm(dm)
    st = state === nothing ? _mcem_estep_init(dm_s, θ, method, rng, constants_re) : state
    # the state's batch layout and caches are built for its own constants_re
    if state !== nothing && !isempty(constants_re) &&
            _normalize_constants_re(dm_s, _as_namedtuple(constants_re)) != st.constants_re
        throw(ArgumentError("mcem_e_step: constants_re differs from the one the state was built with; pass it with `state = nothing` to start a new state."))
    end
    batch_infos = st.batch_infos
    nb = length(batch_infos)
    iter = st.iter
    use_mcmc = _use_mcmc_this_iter(iter, method.e_step)
    # Force a full refresh on iter 1 and on the MCMC-warmup -> IS switch (matches the fit).
    sched = st.prev_use_mcmc === use_mcmc ? method.update_schedule : :all
    updated = copy(_schedule_batches!(st.batches_buf, sched, nb, iter, rng))
    ramp_full = true

    if use_mcmc
        mcmc_es = _mcmc_e_step(method.e_step)
        S = _mcem_schedule(mcmc_es.sample_schedule, iter)
        mcmc_es.sample_schedule === nothing && (S = get(mcmc_es.turing_kwargs, :n_samples, 100))
        S >= 1 || error("mcem_e_step: sample_schedule returned $S at iteration $iter; it must be ≥ 1.")
        tkwargs = merge(mcmc_es.turing_kwargs, (n_samples = S,))
        for bi in updated
            info = batch_infos[bi]
            samples, lastp, _ = _mcem_sample_batch(
                dm_s, info, θ, st.const_cache, st.cache1, mcmc_es.sampler, tkwargs,
                st.batch_rngs[bi], st.re_names, mcmc_es.warm_start, st.last_params[bi];
                outer_iter = iter
            )
            # same draw thinning as the fit_model driver (MCEM_MCMC(thin))
            st.samples_by_batch[bi] = _mcem_thin(samples, _mcem_thin_of(mcmc_es))
            st.last_params[bi] = lastp
            st.weights_store[bi] = nothing
        end
        # Seed IS proposal blocks at the end of the MCMC warm-up (MCEM_IS.adapt).
        if method.e_step isa MCEM_IS && iter == method.e_step.warm_start_mcmc_iters && method.e_step.adapt
            for bi in 1:nb
                _is_update_blocks!(
                    st.proposal_blocks[bi], st.samples_by_batch[bi], batch_infos[bi],
                    st.re_names, st.re_types, 2, 1.0e-6
                )
            end
        end
    else
        is_es = method.e_step
        n_iter = is_es.ramp ? _mcem_is_ramp(iter, is_es.n_samples, method.em.maxiters) : is_es.n_samples
        ramp_full = n_iter == is_es.n_samples
        for bi in updated
            info = batch_infos[bi]
            samps, log_ws, ess = _is_sample_batch(
                dm_s, info, θ, st.const_cache, st.cache1, st.batch_rngs[bi],
                st.re_names, st.re_types, is_es, st.proposal_blocks[bi]; n_samples = n_iter
            )
            st.samples_by_batch[bi] = samps
            st.weights_store[bi] = log_ws
            st.ess_store[bi] = ess
            is_es.adapt && _is_update_blocks!(
                st.proposal_blocks[bi], samps, info, st.re_names, st.re_types, 2, 1.0e-6; log_ws = log_ws
            )
        end
    end

    draws = Vector{RandomEffectPosteriorSample}(undef, nb)
    for bi in 1:nb
        S_bi = st.samples_by_batch[bi]
        if use_mcmc
            draws[bi] = RandomEffectPosteriorSample(S_bi, nothing, nothing, :mcmc)
        else
            draws[bi] = RandomEffectPosteriorSample(S_bi, st.weights_store[bi], st.ess_store[bi], :importance)
        end
    end
    new_state = merge(st, (iter = iter + 1, prev_use_mcmc = use_mcmc, ramp_full = ramp_full))
    return draws, new_state
end

# ── SAEM closed-form M-step primitives (federation) ──────────────────────────
# The SAEM hybrid M-step splits free fixed effects into a closed-form-eligible block
# (Gaussian RE covariances/means, residual σ, supported HMM emission) updated from
# per-subject-additive sufficient statistics, and a numerical block optimized with the
# same Q kernels as MCEM (`mcem_q_objective_and_gradient`). These primitives expose the
# closed-form half, reusing the fit's `_saem_resolve_closed_form_config` /
# `_saem_builtin_collect_current_stats` / `_saem_builtin_smooth_stats` /
# `_saem_builtin_updates_from_smoothed_stats` verbatim so the routing and updates are
# bit-identical to those of `fit_model(dm, SAEM())`, up to its scale step (`_saem_scale!`) and
# its centering step (exposed as `em_centering_pairs` / `em_centering_sums` /
# `em_centering_step` / `em_center!` below).

"""
    saem_closed_form_eligibility(dm; constants=NamedTuple(), method=SAEM(), extra_objective=nothing) -> (closed_form, numerical)

Partition the FREE (non-`constants`) fixed-effect names into the SAEM hybrid M-step's two
routes: `closed_form` (RE covariance/mean parameters, the residual σ, and supported HMM
emission parameters — resolved exactly as `fit_model(dm, SAEM())` does) and `numerical`
(everything else, e.g. structural/mean parameters entering the observation model, optimized
via [`mcem_q_objective_and_gradient`](@ref)). The federated driver routes each parameter accordingly.

Pass the same `extra_objective` as to `fit_model`. With an extra term the M-step is no longer
separable, the fit disables all closed-form updates, and every free parameter is reported as
`numerical`.
"""
function saem_closed_form_eligibility(
        dm::DataModel;
        constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        method::_SAEMLike = SAEM(),
        extra_objective = nothing
    )
    _check_re_correlation(dm, "saem_closed_form_eligibility")
    _em_no_map(method, "saem_closed_form_eligibility", "SAEM")
    constants = _as_namedtuple(constants)
    fe = get_fixed(get_model(dm))
    free = [n for n in get_names(fe) if !(n in keys(constants))]
    cfg = _saem_resolve_closed_form_config(
        dm, method.saem, extra_objective; constants = constants
    )
    cf_syms = Symbol[]
    for v in values(cfg.re_cov_params)
        _saem_collect_target_symbols!(cf_syms, v)
    end
    for v in values(cfg.re_mean_params)
        _saem_collect_target_symbols!(cf_syms, v)
    end
    _saem_collect_target_symbols!(cf_syms, cfg.resid_var_param)
    for col in keys(cfg.hmm_emission_params)
        info = getfield(cfg.hmm_emission_params, col)
        hasproperty(info, :target) &&
            _saem_collect_target_symbols!(cf_syms, getproperty(info, :target))
    end
    cf_set = cfg.builtin_stats_mode == :none ? Set{Symbol}() : Set(cf_syms)
    closed_form = [n for n in free if n in cf_set]
    numerical = [n for n in free if !(n in cf_set)]
    return (closed_form = closed_form, numerical = numerical)
end

# draws (Matrix{Float64} per batch, n_b × S) -> the b_chains[bi][c] / n_chains shape the
# fit's `_saem_builtin_collect_current_stats` expects. A shared sample schedule gives every
# batch the same S; guard against a short batch just in case. The third value is `nothing`
# for unweighted draws; weighted draws are handled by `_saem_weighted_chains`.
function _saem_draws_to_chains(draws::AbstractVector{<:RandomEffectPosteriorSample})
    nb = length(draws)
    S = 0
    for d in draws
        c = size(get_draws(d), 2)
        c > 0 && (S = S == 0 ? c : min(S, c))
    end
    S == 0 && error("saem_sufficient_statistics: draws contain no samples.")
    any(d -> get_log_weights(d) !== nothing, draws) && return _saem_weighted_chains(draws, S)
    b_chains = Vector{Vector{Vector{Float64}}}(undef, nb)
    for bi in 1:nb
        m = get_draws(draws[bi])
        b_chains[bi] = [Float64.(@view m[:, c]) for c in 1:min(S, size(m, 2))]
        for _ in (size(m, 2) + 1):S
            push!(b_chains[bi], Float64[])
        end
    end
    return b_chains, fill(S, nb), nothing
end

# Weighted draws keep every draw of every batch, as in `mcem_q_objective_and_gradient`. The
# weights of a batch sum to `S`, so equal weights are exactly 1 and all batches count alike.
function _saem_weighted_chains(draws::AbstractVector{<:RandomEffectPosteriorSample}, S::Int)
    b_chains = Vector{Vector{Vector{Float64}}}(undef, length(draws))
    draw_weights = Vector{Vector{Float64}}(undef, length(draws))
    for (bi, d) in enumerate(draws)
        m, lw = get_draws(d), get_log_weights(d)
        n = size(m, 2)
        if n == 0 && size(m, 1) == 0   # every level pinned by `constants_re`
            b_chains[bi] = [Float64[] for _ in 1:S]
            draw_weights[bi] = ones(S)
            continue
        end
        n == 0 && throw(ArgumentError("saem_sufficient_statistics: batch $(bi) has no draws (its E-step failed)."))
        b_chains[bi] = [Float64.(@view m[:, c]) for c in 1:n]
        if lw === nothing
            draw_weights[bi] = fill(S / n, n)
            continue
        end
        length(lw) == n ||
            throw(DimensionMismatch("saem_sufficient_statistics: batch $(bi) has $(n) draws but $(length(lw)) log-weights."))
        # the importance sampler reports a batch without any draw of positive density as ESS 0
        (isfinite(maximum(lw)) && get_ess(d) != 0) ||
            throw(ArgumentError("saem_sufficient_statistics: batch $(bi) has no draw with a finite log-weight (the importance-sampling E-step failed)."))
        w = exp.(lw .- maximum(lw))
        draw_weights[bi] = w .* (S / sum(w))
    end
    return b_chains, length.(b_chains), draw_weights
end

function _saem_stats_setup(dm::DataModel, draws, constants_re, cache)
    _check_re_correlation(dm, "saem_sufficient_statistics")
    constants_re = _as_namedtuple(constants_re)
    _, batch_infos, const_cache = build_re_batch_infos(dm, constants_re)
    _dev_check_draws(:saem_sufficient_statistics, batch_infos, draws)
    ll_cache = cache === nothing ?
        build_ll_cache(dm; serialization = EnsembleSerial(), force_saveat = true) : cache
    llc = ll_cache isa Vector ? ll_cache[1] : ll_cache
    return batch_infos, const_cache, llc
end

function _saem_stats_collect(dm::DataModel, batch_infos, b_chains, n_chains, draw_weights, θ, const_cache, llc, method::SAEM, rng, constants)
    cfg = _saem_resolve_closed_form_config(dm, method.saem; constants = _as_namedtuple(constants))
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    return _saem_builtin_collect_current_stats(
        dm, batch_infos, b_chains, n_chains, θ_re, const_cache,
        cfg.resid_var_param, cfg.hmm_emission_params,
        cfg.re_cov_params, cfg.re_mean_params, cfg.re_family_map, llc, rng;
        re_mean_offsets = cfg.re_mean_offsets, draw_weights = draw_weights
    )
end

"""
    saem_sufficient_statistics(dm, θ, draws; constants_re=NamedTuple(), constants=NamedTuple(), method=SAEM(), cache=nothing, rng=Random.default_rng()) -> stats
    saem_sufficient_statistics(dm, θ, draws, idx; ...) -> stats

Per-subject-additive SAEM sufficient statistics at natural-scale `θ` and FIXED posterior
`draws` (`Vector{RandomEffectPosteriorSample}`, one per batch, e.g. from [`mcem_e_step`](@ref) or
[`sample_random_effect_draws`](@ref)).
Reuses the fit's `_saem_builtin_collect_current_stats`, so for unweighted draws the population
form (all batches) is bit-identical to the SAEM fit's per-iteration current statistics. The
result plugs straight into [`saem_closed_form_mstep`](@ref).

`stats` is a NamedTuple `(re, outcome, hmm)`:
- `re[name] = (family, mean, second, n, known_mean)`: RE moments, `mean = Σx/n`,
  `second = Σxx'/n` over the `n` draw contributions (`x` is η; `log η` for lognormal
  families; the ALR transform for `MvLogitNormal`). When the random effect's declared mean
  is structured, the level's own mean is subtracted from `x` first; `known_mean` is `true`
  when that mean has no closed-form update (for example because it carries no fixed effect, or
  only fixed effects held by `constants`). `second` is then the second moment about the mean at
  the given `θ`, and the closed-form variance update uses it directly.
- `outcome[col] = (family, s1, s2, ss, n)`: additive residual sufficient statistics. With
  likelihood weights `v` each observation counts with `w * v` (batch weight times
  likelihood weight), so `n` is the weighted count.
- `hmm[col] = (family, target, sum_w, sum_wy)`: additive HMM emission statistics.

Federated aggregation: `outcome`/`hmm` fields are plain sums (add directly across sites);
`re` moments are additive after de-normalizing (`Σx = mean*n`, `Σxx' = second*n`), summing,
then re-dividing by the pooled `n`. The `idx` form returns batch `idx`'s contribution; summed
this way over batches it equals the population form (the per-subject seam for DP / federation).

Draws with importance weights (`sample_random_effect_draws` with its default
`method = :importance`, or `mcem_e_step` with `MCEM_IS`) enter every statistic with their
self-normalized weights, as in [`mcem_q_objective_and_gradient`](@ref). The weights of a batch
are scaled to sum to its number of draws (to the smallest number over the batches if these
differ), so equal weights give the statistics of unweighted draws, and `n` is the summed
weight, not an effective sample size. The sites of a federated fit must therefore use the same
number of draws per batch, as for unweighted draws. A batch without draws of positive weight
raises an `ArgumentError`.

Pass the fit's fixed-effect `constants` (as to [`saem_closed_form_mstep`](@ref)) so that a random
effect whose mean is fixed by them gets its moments about that known mean, as in the fit.
With batch weights ([`get_weights`](@ref)) every contribution is multiplied by its
batch weight and `n` is the summed weight, so the aggregation rule above is unchanged.
"""
function saem_sufficient_statistics(
        dm::DataModel, θ::ComponentArray,
        draws::AbstractVector{<:RandomEffectPosteriorSample};
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        method::_SAEMLike = SAEM(), cache = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    _em_no_map(method, "saem_sufficient_statistics", "SAEM")
    batch_infos, const_cache, llc = _saem_stats_setup(dm, draws, constants_re, cache)
    b_chains, n_chains, dw = _saem_draws_to_chains(draws)
    return _saem_stats_collect(dm, batch_infos, b_chains, n_chains, dw, θ, const_cache, llc, method, rng, constants)
end

function saem_sufficient_statistics(
        dm::DataModel, θ::ComponentArray,
        draws::AbstractVector{<:RandomEffectPosteriorSample}, idx::Integer;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        method::_SAEMLike = SAEM(), cache = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    _em_no_map(method, "saem_sufficient_statistics", "SAEM")
    batch_infos, const_cache, llc = _saem_stats_setup(dm, draws, constants_re, cache)
    idx = _dev_check_index(:saem_sufficient_statistics, "batch", idx, length(batch_infos))
    b_chains, n_chains, dw = _saem_draws_to_chains(draws)
    return _saem_stats_collect(
        dm, batch_infos[idx:idx], b_chains[idx:idx], n_chains[idx:idx],
        dw === nothing ? nothing : dw[idx:idx], θ, const_cache, llc, method, rng, constants
    )
end

"""
    saem_closed_form_mstep(dm, aggregated_stats, smoothed_state, θ, γ; constants=NamedTuple(), method=SAEM()) -> (θ_updates, new_smoothed_state)

One coordinator-side SAEM closed-form M-step, bit-identical to the SAEM fit's closed-form
update. Stochastic-approximation-smooths `aggregated_stats` (the summed per-site population
sufficient statistics from [`saem_sufficient_statistics`](@ref)) against the carried
`smoothed_state` with step size `γ` (limited for the random-effect statistics as in the fit, see
`builtin_stats` in [`SAEM`](@ref)), then closed-form updates the eligible parameters.

Pass `smoothed_state === nothing` on the first iteration (the SA state initializes to the
current stats); thread the returned `new_smoothed_state` into the next call. `θ_updates` is a
NamedTuple of natural-scale values for the closed-form-eligible parameters, inside their declared
bounds (keys in `constants` are dropped — user constants win, as in the fit; `θ` must hold the
constant values, because the spread is taken about a constant mean). Reuses `_saem_builtin_smooth_stats`
and `_saem_builtin_updates_from_smoothed_stats` verbatim; annealing/SA floors are the
federated driver's responsibility (control them through `γ`). The fit then also rescales the
random effects and, while the step size is 1, moves their means together with the draws (see
`builtin_stats` in [`SAEM`](@ref)); these steps need the draws of all batches and are not part of
the developer API, so a loop over these primitives has the fixed points of the
fit but not its iterates. The centering step of the fit is available through
[`em_centering_sums`](@ref) and [`em_centering_step`](@ref).
"""
function saem_closed_form_mstep(
        dm::DataModel, aggregated_stats, smoothed_state,
        θ::ComponentArray, γ::Real;
        constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        method::_SAEMLike = SAEM()
    )
    _check_re_correlation(dm, "saem_closed_form_mstep")
    _em_no_map(method, "saem_closed_form_mstep", "SAEM")
    constants = _as_namedtuple(constants)
    cfg = _saem_resolve_closed_form_config(dm, method.saem; constants = constants)
    new_state = _saem_builtin_smooth_stats(smoothed_state, aggregated_stats, γ)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(dm)))
    updates = _saem_builtin_updates_from_smoothed_stats(
        dm, θ_re, new_state, cfg.resid_var_param, cfg.hmm_emission_params,
        cfg.re_cov_params, cfg.re_mean_params; constants = constants
    )
    for k in keys(constants)
        haskey(updates, k) &&
            (updates = Base.structdiff(updates, NamedTuple{(k,)}((nothing,))))
    end
    updates = _saem_clamp_constants_to_bounds(updates, get_fixed(get_model(dm)))
    return (θ_updates = updates, new_smoothed_state = new_state)
end

# ── EM centering primitives (federation) ─────────────────────────────────────
# After each M-step the SAEM/MCEM fits move every paired fixed effect along its a + η ridge
# (centering section in saem.jl, `_saem_center!` / `_mcem_center!`). These primitives split
# that step into additive site sums, a coordinator solve and a site-side shift of the draws.

"""
    em_centering_pairs(dm; method=SAEM(), constants=NamedTuple(), constants_re=NamedTuple(), penalty=NamedTuple(), extra_objective=nothing) -> Vector{NamedTuple}

The `(fe, re, k, mode)` pairs that `fit_model(dm, method)` centers after each M-step, except those
with a `penalty` or finite bounds on `fe`, whose shift is not a sum over sites (SAEM and MCEM detect identically): `fe` is a free fixed
effect, `re` the random effect it is paired with (`k = 0` for a scalar one, else the component),
and `mode` is `:add` (`fe + η`), `:mul` (`fe * exp(η)`, log-scale `fe`) or `:lnmul` (`fe * η`
with a log-normal `η`). Pass the fit's `constants`, `constants_re`, `penalty`, `extra_objective`
and `method` (its `lb`/`ub` disable centering of a bounded `fe`). A random effect with a level
whose individuals have different `likelihood_weights` is not paired; this depends on the data
of each site, so every site of a federated fit should detect the same pairs.

The pairs feed [`em_centering_sums`](@ref), [`em_centering_step`](@ref) and [`em_center!`](@ref).
"""
function em_centering_pairs(
        dm::DataModel; method::Union{SAEM, MCEM} = SAEM(),
        constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(), extra_objective = nothing
    )
    _check_re_correlation(dm, "em_centering_pairs")
    constants = _as_namedtuple(constants)
    fe = get_fixed(get_model(dm))
    free = [n for n in get_names(fe) if !(n in keys(constants))]
    θt = get_transform(fe)(get_θ0_untransformed(fe))
    label = method isa SAEM ? "SAEM" : "MCEM"
    return _saem_detect_centering_pairs(
        dm, free; lognormal = true, penalty = _as_namedtuple(penalty), extra_objective = extra_objective,
        lb = _em_named_bounds(method.lb, θt, free, label), ub = _em_named_bounds(method.ub, θt, free, label),
        constants_re = _normalize_constants_re(dm, _as_namedtuple(constants_re)),
        skip_res = _cs_mixed_weight_res(dm), sums = _em_nested_sums(method)
    )
end

# Precision-weighted sums of `_cs_shift` (its general branch) over the batches `bis`.
function _em_centering_sums(dm::DataModel, θ::ComponentArray, draws, pairs, constants_re, cache, bis)
    _, batch_infos, _ = build_re_batch_infos(dm, constants_re)
    _dev_check_draws(:em_centering_sums, batch_infos, draws)
    llc = _dev_ll_cache(dm, cache === nothing ? build_ll_cache(dm; serialization = EnsembleSerial(), force_saveat = true) : cache)
    re_names = get_re_names(get_random(get_model(dm)))
    out = Pair{Symbol, NamedTuple{(:N, :D), Tuple{Vector{Float64}, Matrix{Float64}}}}[]
    for ps in _cs_groups(pairs)
        re, lnm, d = first(ps).re, first(ps).mode === :lnmul, length(ps)
        ri = findfirst(==(re), re_names)
        N, D = zeros(d), zeros(d, d)
        for bi in bis
            info = batch_infos[bi]
            wb = _batch_weight(dm, get_inds(info))
            (get_n_b(info) == 0 || iszero(wb)) && continue
            m, lw = get_draws(draws[bi]), get_log_weights(draws[bi])
            nS = size(m, 2)
            nS == 0 && continue
            # draw weights of `_mcem_center!`: wb / nS, or wb times the self-normalized IS weights
            w = lw === nothing ? fill(wb / nS, nS) : (ew = exp.(lw .- maximum(lw)); wb .* ew ./ sum(ew))
            moms = map(_saem_re_moments, getproperty(_re_dists_for_info(dm, info, θ, llc), re))
            ix = [[p.k == 0 ? first(r) : r[p.k] for p in ps] for r in get_ranges(get_re_info(info)[ri])]
            c = _cs_level_weights(dm, info, re_names, re)
            P = [inv(Symmetric(mo[2])) for mo in moms]
            for (s, b) in enumerate(eachcol(m)), li in eachindex(ix)
                x, loc = view(b, ix[li]), moms[li][1]
                lnm && !(x[1] > 0 && isfinite(loc[1])) && continue
                e = (lnm ? log.(x) : x) .- loc
                wl = w[s] * c[li]
                N .+= wl .* (P[li] * e)
                D .+= wl .* P[li]
            end
        end
        push!(out, re => (N = N, D = D))
    end
    return NamedTuple(out)
end

"""
    em_centering_sums(dm, θ, draws, pairs; constants_re=NamedTuple(), cache=nothing) -> NamedTuple
    em_centering_sums(dm, θ, draws, pairs, idx; ...) -> NamedTuple

Site side of the centering step: additive sums for the [`em_centering_pairs`](@ref) `pairs`,
at natural-scale `θ` (the parameters after the M-step) and the `draws` of the preceding E-step
(from [`mcem_e_step`](@ref), one `RandomEffectPosteriorSample` per batch). Returns one entry per
paired random effect, `(; re = (N = Vector{Float64}, D = Matrix{Float64}))`, one row/column per
paired component (in the order of `pairs`):

    N = Σ w c_k P_k e_k,   D = Σ w c_k P_k

over batches, draws and levels `k`, with `e_k = η_k - μ_k` (`log η_k - μ_k` for `:lnmul`), `P_k`
the prior precision of level `k` at `θ`, `c_k` its likelihood weight and `w` the draw weight:
batch weight over the number of draws, or batch weight times the self-normalized importance
weight. Sums of several sites add up to the sums of the pooled data; pass the sum to
[`em_centering_step`](@ref). The `idx` form returns the contribution of batch `idx`.
"""
function em_centering_sums(
        dm::DataModel, θ::ComponentArray, draws::AbstractVector{<:RandomEffectPosteriorSample}, pairs;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(), cache = nothing
    )
    return _em_centering_sums(dm, θ, draws, pairs, constants_re, cache, eachindex(draws))
end

function em_centering_sums(
        dm::DataModel, θ::ComponentArray, draws::AbstractVector{<:RandomEffectPosteriorSample}, pairs, idx::Integer;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(), cache = nothing
    )
    idx = _dev_check_index(:em_centering_sums, "batch", idx, length(draws))
    return _em_centering_sums(dm, θ, draws, pairs, constants_re, cache, idx:idx)
end

"""
    em_centering_step(pairs, θ, sums; γ=1, smoothed_state=nothing) -> (θ, shifts, smoothed_state)

Coordinator side of the centering step, the update of `_saem_center!` / `_mcem_center!`. `sums`
are the summed [`em_centering_sums`](@ref) of all sites; per random effect the shift of its pairs
is `δ = D \\ (γ N)` (none when `D` is zero). `γ` is the SA step size for SAEM and 1 for MCEM.
Returns the natural-scale `θ` with `fe + δ` (`:add`) or `fe * exp(δ)` (`:mul`, `:lnmul`), the
`shifts` as a NamedTuple `fe => δ` (0 for a pair that is not shifted), to be sent to the sites
for [`em_center!`](@ref), and the smoothed SAEM closed-form statistics (`new_smoothed_state` of
[`saem_closed_form_mstep`](@ref), or `nothing`) with the moments of each `:lnmul` random effect
moved by `-δ`, as in the fit. Keying `shifts` by `fe` is unambiguous: every fixed effect occurs in
at most one pair, since the detector of [`em_centering_pairs`](@ref) skips a fixed effect that
is already paired (also across the components of a vector random effect).

The SAEM fit skips the centering step while `γ = 0`, while it anneals (`anneal_to_fixed`) and
when the M-step was skipped; a federated driver should do the same.
"""
function em_centering_step(pairs, θ::ComponentArray, sums; γ::Real = 1, smoothed_state = nothing)
    θn = copy(θ)
    stats = smoothed_state
    shifts = Pair{Symbol, Float64}[p.fe => 0.0 for p in pairs]
    for ps in _cs_groups(pairs)
        s = getproperty(sums, first(ps).re)
        δs = all(iszero, s.D) ? Float64[] : s.D \ (γ .* s.N)
        for (p, δ) in zip(ps, δs)
            (isfinite(δ) && δ != 0) || continue
            lnm = p.mode === :lnmul
            setproperty!(
                θn, p.fe, p.mode === :mul || lnm ? getproperty(θn, p.fe) * exp(δ) :
                    getproperty(θn, p.fe) + δ
            )
            if lnm && stats !== nothing && haskey(stats.re, p.re)
                st = getfield(stats.re, p.re)
                st = merge(st, (; mean = st.mean .- δ, second = st.second .- 2δ .* st.mean .+ δ^2))
                stats = merge(stats, (; re = merge(stats.re, NamedTuple{(p.re,)}((st,)))))
            end
            shifts[findfirst(q -> first(q) === p.fe, shifts)] = p.fe => δ
        end
    end
    return (θ = θn, shifts = NamedTuple(shifts), smoothed_state = stats)
end

"""
    em_center!(draws, state, pairs, shifts) -> (draws, state)

Site side: apply the [`em_centering_step`](@ref) `shifts` to the paired random effects, as the
fit does after each M-step: `η - δ` (`η e^{-δ}` for `:lnmul`) in every draw of `draws` and, in
the [`mcem_e_step`](@ref) `state`, in the stored samples, the importance-sampling proposal means
and the warm starts of the samplers, so the next `mcem_e_step(dm, θ, method, state)` continues
from the centered state. `draws` and `state` must come from the same `mcem_e_step` call; draws
that share their matrix with the state are shifted once. Both are changed in place.
"""
function em_center!(
        draws::AbstractVector{<:RandomEffectPosteriorSample}, state::NamedTuple, pairs, shifts
    )
    batch_infos, re_names = state.batch_infos, state.re_names
    _dev_check_draws(:em_center!, batch_infos, draws)
    samples, last_params, blocks = state.samples_by_batch, state.last_params, state.proposal_blocks
    for p in pairs
        δ = Float64(getproperty(shifts, p.fe))
        (isfinite(δ) && δ != 0) || continue
        lnm = p.mode === :lnmul
        shift(x) = lnm ? x * exp(-δ) : x - δ
        ri = findfirst(==(p.re), re_names)
        kk = p.k == 0 ? 1 : p.k
        for (bi, info) in enumerate(batch_infos)
            idx = _cs_batch_indices(info, re_names, p.re, p.k)
            isempty(idx) && continue
            m = get_draws(draws[bi])
            for i in idx
                m[i, :] .= shift.(view(m, i, :))
            end
            if isassigned(samples, bi) && samples[bi] !== m
                for i in idx
                    samples[bi][i, :] .= shift.(view(samples[bi], i, :))
                end
            end
            # proposal blocks live in the bijected space (log η for log-normal REs)
            if blocks !== nothing && ri !== nothing
                blk = blocks[bi][ri]
                length(blk.μ_run) >= kk && (blk.μ_run[kk] -= δ)
            end
            st = last_params[bi]
            if st isa _AdaptiveMHState
                for i in idx
                    st.b_current[i] = shift(st.b_current[i])
                end
            elseif st isa _SaemixMHState
                for i in idx
                    st.b[i] = shift(st.b[i])
                end
            elseif st isa AbstractVector
                v = copy(st)
                for i in idx
                    v[i] = shift(v[i])
                end
                last_params[bi] = v
            elseif st isa NamedTuple && isassigned(samples, bi)
                last_params[bi] = _b_to_last_params(samples[bi][:, end], info, re_names)
            end
        end
    end
    return draws, state
end

# ── Objective factory: shared fit setup/teardown ─────────────────────────────

"""
    NLFreeLayout

Per-fit parameter bookkeeping shared by the optimization drivers: the free (non-constant)
fixed-effect names, the transform/inverse-transform, the constants-applied transformed vector,
and the free↔full index map. Build with [`free_parameter_layout`](@ref); consume with
[`resolve_fitted_parameters`](@ref) and the transformed-scale objective helpers.
"""
struct NLFreeLayout{FN, TR, IT, TC, V, AF, F0, AX}
    free_names::FN
    transform::TR
    inv_transform::IT
    θ_const_t::TC
    θ_const_t_vec::V
    axs_full::AF
    θ0_free_t::F0
    free_idx::Vector{Int}
    axs::AX
end

"""
    free_parameter_layout(fe::FixedEffects; constants=NamedTuple(), theta0_untransformed=nothing) -> NLFreeLayout

Resolve the free fixed effects (those not in `constants`), the transform pair, the
constants-applied transformed vector, the free parameters' initial transformed values, and the
free→full index map. `theta0_untransformed` overrides the model's initial natural-scale values.
"""
@once function free_parameter_layout(
        fe::FixedEffects; constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        theta0_untransformed = nothing
    )
    constants = _as_namedtuple(constants)
    validate_constant_names(fe, constants)
    fixed_names = get_names(fe)
    free_names = [n for n in fixed_names if !(n in keys(constants))]
    θ0_u = get_θ0_untransformed(fe)
    if theta0_untransformed !== nothing
        for n in fixed_names
            hasproperty(theta0_untransformed, n) ||
                error("theta_0_untransformed is missing parameter $(n).")
        end
        θ0_u = theta0_untransformed
    end
    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ0_t = transform(θ0_u)
    θ_const_u = deepcopy(θ0_u)
    apply_constants!(θ_const_u, constants)
    θ_const_t = transform(θ_const_u)
    θ0_free_t = ComponentArray(
        NamedTuple{Tuple(free_names)}(
            Tuple(getproperty(θ0_t, n) for n in free_names)
        )
    )
    return NLFreeLayout(
        free_names, transform, inv_transform, θ_const_t,
        collect(θ_const_t), getaxes(θ_const_t), θ0_free_t,
        free_parameter_indices(θ_const_t, θ0_free_t), getaxes(θ0_free_t)
    )
end

"""
    resolve_fitted_parameters(layout::NLFreeLayout, θ_hat_free_t) -> FitParameters

Overlay the optimizer's free-parameter solution onto the constants and return the fitted
`FitParameters` (transformed + natural scale).
"""
function resolve_fitted_parameters(layout::NLFreeLayout, θ_hat_free_t)
    n_free = length(layout.θ0_free_t)
    length(θ_hat_free_t) == n_free || throw(
        DimensionMismatch("resolve_fitted_parameters: got $(length(θ_hat_free_t)) values for $(n_free) free parameter coordinates.")
    )
    θ_hat_t_free = θ_hat_free_t isa ComponentArray ? θ_hat_free_t :
        ComponentArray(θ_hat_free_t, layout.axs)
    T = eltype(θ_hat_t_free)
    θ_hat_t = ComponentArray(T.(layout.θ_const_t), layout.axs_full)
    for name in layout.free_names
        setproperty!(θ_hat_t, name, getproperty(θ_hat_t_free, name))
    end
    return FitParameters(θ_hat_t, layout.inv_transform(θ_hat_t))
end

export NLFreeLayout, free_parameter_layout, resolve_fitted_parameters, build_fit_result

# ── Change-of-variables (unconstrained ↔ natural) ────────────────────────────

"""
    logabsdetjac(it::InverseTransform, θt) -> Real

Log absolute determinant of the Jacobian of the inverse parameter transform (unconstrained →
natural) at the transformed point `θt` - the change-of-variables correction for a density
placed on the unconstrained optimizer scale. Summed block-by-block over fixed effects: scalar
scales (`:identity`/`:log`/`:logit`/`Logit(a, b)`/`:elementwise`) use their closed form, and the structured
matrix/simplex scales (`:cholesky`/`:cholesky_sinh`/`:partial_correlation`/`:expm`/`:stickbreak`/`:stickbreakrows`/`:lograterows`/`:lie`)
differentiate their minimal square inverse map. ForwardDiff-safe, including nested AD.

For `:lie` with fixed eigenvalues the matrices form a curved set of dimension `d` (the number
of free coordinates `z`) and no square map exists. The term is then the volume element of that
set, `log(det(J' * J)) / 2` with `J` the Jacobian of the lower triangle of the matrix with
respect to `z`, as in the restricted prior of `MCMC`. It is `-Inf` where `J` loses rank.
"""
function logabsdetjac(it::InverseTransform, θt::ComponentArray)
    v = ComponentArrays.getdata(θt)
    isempty(v) && return zero(eltype(v))
    total = zero(eltype(v))
    for spec in it.specs
        total += _block_logabsdetjac(spec, getproperty(θt, spec.name))
    end
    return total
end

# ── FitContext: the convenience tier over the explicit primitives ────────────────
# Thin covers only - every context method forwards to the cache-explicit primitive
# above with the context's stored caches, so results are identical and the explicit
# API remains the full-control path.

export FitContext, build_fit_context, initial_parameters, get_batch_infos,
    optimize_parameters

"""
    FitContext

Reusable workspace for writing a custom estimator without threading caches by hand. Holds the
`DataModel`, the random-effect batch descriptors, the constant-RE cache, and one likelihood
evaluation cache. Build it once per fit with [`build_fit_context`](@ref); every context method
forwards to the corresponding cache-explicit primitive with these stored objects, so results
are identical to the explicit calls.
"""
struct FitContext{D, B, C, K}
    dm::D
    batch_infos::B
    const_cache::C
    cache::K
    constants_re::NamedTuple
end

# FOCE modes are those of the FOCE log-joint (#457).
_dev_foce_ctx(ctx::FitContext, method) = method isa FOCEI && !method.interaction ?
    FitContext(ctx.dm, ctx.batch_infos, ctx.const_cache, _with_foce(ctx.cache, true), ctx.constants_re) :
    ctx

"""
    build_fit_context(dm; constants_re=NamedTuple(), ode_args=(), ode_kwargs=NamedTuple())
        -> FitContext

Build the workspace a custom estimator iterates on. This performs, once, the setup every
hand-written fitting loop needs:

  - `build_re_batch_infos(dm, constants_re)` - the random-effect batch descriptors and the
    cache of levels fixed through `constants_re`;
  - `build_likelihood_cache(dm; force_saveat=true)` - the solver/template cache the density
    primitives reuse instead of rebuilding state on every call.

The context is θ-independent: build it once per fit and reuse it across all iterations (the
population primitives called with a bare `dm`, e.g. `empirical_bayes(dm, θ)`, rebuild these
caches on every call - inside a loop, prefer the context forms). Rebuild the context only when
`dm` or `constants_re` change. It does not store parameters; θ flows through every call.

With a context, the primitives lose their cache arguments and address batches by index:

    ctx = build_fit_context(dm)
    θ   = initial_parameters(ctx)
    complete_data_loglikelihood(ctx, bi, θ, b)          # == complete_data_loglikelihood(dm, batches[bi], θ, b;
                                                #      const_cache=cc, cache=cache)
    empirical_bayes(ctx, θ)                     # per-batch modes b* (no Hessian computed)
    empirical_bayes_covariance(ctx, θ, modes)   # per-batch Σ = (−H)⁻¹ at the modes
    laplace_marginal(ctx, θ)                    # marginal log-likelihood at θ
    laplace_marginal_gradient(ctx, θ)           # value + analytic θ-gradient of the marginal
    objective_and_gradient(Laplace(), ctx, θ)   # method-dispatched value + gradient
    sample_random_effect_draws(ctx, θ)          # posterior draws per batch
    θ̂, sol = optimize_parameters(f, ctx)        # natural-scale objective, handled transforms
    build_fit_result(ctx, method, θ̂; kind=:frequentist_re, objective=...)  # eb_modes=:auto

The evaluation cache is single-threaded (`ponytail:` serial cache; pass the explicit primitives
your own per-thread caches when parallelising a custom loop).
"""
function build_fit_context(
        dm::DataModel;
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (), ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    constants_re = _as_namedtuple(constants_re)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    _, infos, cc = build_re_batch_infos(dm, constants_re)
    cache = build_likelihood_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        force_saveat = true
    )
    return FitContext(dm, infos, cc, cache, constants_re)
end

"""
    get_batch_infos(ctx::FitContext) -> Vector{REBatchInfo}

The context's random-effect batch descriptors; batch indices `bi` passed to the context
primitives index into this vector.
"""
@inline get_batch_infos(ctx::FitContext) = ctx.batch_infos

@inline get_data_model(ctx::FitContext) = ctx.dm
@inline _dev_dm(ctx::FitContext) = ctx.dm

# Everything the context froze at build time. Accepting these per call would silently diverge
# from the cached state, so the context methods reject them.
const _CTX_FIXED_KWARGS = (
    :constants_re, :ode_args, :ode_kwargs, :const_cache, :cache, :serialization,
)

function _ctx_check_kwargs(fname::Symbol, kwargs)
    for k in keys(kwargs)
        k in _CTX_FIXED_KWARGS && error(
            "$fname(ctx, ...): `$k` is fixed by the FitContext and cannot be passed per call. " *
                "Set constants_re/ode_args/ode_kwargs in build_fit_context, or use the explicit " *
                "`dm` form for per-call control."
        )
    end
    return nothing
end

"""
    initial_parameters(ctx::FitContext) -> ComponentArray

A fresh copy of the model's natural-scale initial fixed effects - the conventional starting
point of a fitting loop (replace it with `theta_0_untransformed` when the caller supplies one).
"""
initial_parameters(ctx::FitContext) = copy(get_θ0_untransformed(get_fixed(get_model(ctx.dm))))

# Batch-index covers over the density primitives.
@inline _dev_ctx_batch(fname::Symbol, ctx::FitContext, bi::Integer) =
    ctx.batch_infos[_dev_check_index(fname, "batch", bi, length(ctx.batch_infos))]

for f in (
        :conditional_loglikelihood, :re_logprior, :complete_data_loglikelihood,
        :complete_data_loglikelihood_gradient, :complete_data_loglikelihood_hessian,
    )
    @eval @inline function $f(ctx::FitContext, bi::Integer, θ::ComponentArray, b; kwargs...)
        return $f(
            ctx.dm, _dev_ctx_batch($(QuoteNode(f)), ctx, bi), θ, b;
            const_cache = ctx.const_cache, cache = ctx.cache, kwargs...
        )
    end
end

@inline function ghq_marginal(ctx::FitContext, bi::Integer, θ::ComponentArray; level = 3)
    return ghq_marginal(
        ctx.dm, θ, _dev_ctx_batch(:ghq_marginal, ctx, bi); level = level,
        const_cache = ctx.const_cache, cache = ctx.cache
    )
end

function ghq_marginal(ctx::FitContext, θ::ComponentArray; level = 3)
    return _ghq_marginal_sum(
        ctx.dm, _chart_batch_infos(ctx.dm, ctx.batch_infos),
        symmetrize_psd_parameters(θ, get_fixed(get_model(ctx.dm))), ctx.const_cache,
        _dev_ll_cache(ctx.dm, ctx.cache), _dev_ghq_level(level), true
    )
end

# Population forms reusing the context caches (the bare-`dm` forms rebuild them per call).
function empirical_bayes(
        ctx::FitContext, θ::ComponentArray;
        ebe_options::EBEOptions = EBEOptions(), rescue = nothing,
        rng::AbstractRNG = _default_rng()
    )
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(ctx.dm)))
    return _dev_bstars(
        ctx.dm, ctx.batch_infos, θ_re, ctx.constants_re, ctx.cache, ebe_options, rng, rescue
    )
end

@inline function empirical_bayes_covariance(
        ctx::FitContext, bi::Integer, θ::ComponentArray, b_star; kwargs...
    )
    return empirical_bayes_covariance(
        ctx.dm, θ, _dev_ctx_batch(:empirical_bayes_covariance, ctx, bi), b_star;
        const_cache = ctx.const_cache, cache = ctx.cache, kwargs...
    )
end

function empirical_bayes_covariance(
        ctx::FitContext, θ::ComponentArray, bstars::AbstractVector; kwargs...
    )
    length(bstars) == length(ctx.batch_infos) ||
        throw(DimensionMismatch("empirical_bayes_covariance: got $(length(bstars)) modes for $(length(ctx.batch_infos)) batches."))
    return [
        empirical_bayes_covariance(ctx, bi, θ, bstars[bi]; kwargs...)
            for bi in eachindex(ctx.batch_infos)
    ]
end

function laplace_marginal(
        ctx::FitContext, θ::ComponentArray;
        curvature::AbstractCurvature = ExactHessianCurvature(),
        ebe_options::EBEOptions = EBEOptions(), rescue = nothing,
        rng::AbstractRNG = _default_rng(), kwargs...
    )
    cache = _with_foce(ctx.cache, _foce_of(curvature))
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(ctx.dm)))
    bstars = _dev_bstars(
        ctx.dm, ctx.batch_infos, θ_re, ctx.constants_re, cache, ebe_options, rng, rescue
    )
    return _laplace_marginal_sum(
        ctx.dm, ctx.batch_infos, bstars, θ_re, ctx.const_cache, cache; curvature, kwargs...
    )
end

# Batch-index cover, mirroring `ghq_marginal(ctx, bi, θ)`.
@inline function laplace_marginal(
        ctx::FitContext, bi::Integer, θ::ComponentArray, b_star; kwargs...
    )
    return laplace_marginal(
        ctx.dm, θ, _dev_ctx_batch(:laplace_marginal, ctx, bi), b_star;
        const_cache = ctx.const_cache, cache = ctx.cache, kwargs...
    )
end

_dev_laplace_setup(ctx::FitContext, _...) = (
    ctx.dm, _chart_batch_infos(ctx.dm, ctx.batch_infos; logs = true), ctx.const_cache, ctx.cache,
    ctx.constants_re, EnsembleSerial(),
)

function laplace_marginal_gradient(
        ctx::FitContext, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, kwargs...
    )
    _ctx_check_kwargs(:laplace_marginal_gradient, kwargs)
    scale = _dev_check_scale(scale)
    value, grad = _dev_laplace_population(ctx, θ; kwargs...)
    return (value, _dev_gradient_scale(ctx.dm, θ, grad, scale))
end

# Context forms of the joint value+gradient primitive: same results, caches reused.
function objective_and_gradient(
        method::Union{Laplace, FOCEI}, ctx::FitContext, θ::ComponentArray; kwargs...
    )
    _ctx_check_kwargs(:objective_and_gradient, kwargs)
    return _dev_laplace_og(method, ctx, θ; kwargs...)
end

function objective_and_gradient(
        method::GHQuadrature, ctx::FitContext, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false,
        include_penalty::Bool = false,
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        level = method.level, kwargs...
    )
    _ctx_check_kwargs(:objective_and_gradient, kwargs)
    scale = _dev_check_scale(scale)
    _ghq_validate_re_distributions(ctx.dm, "GHQuadrature", ctx.batch_infos)
    f = _DevGHQObjective(
        ctx.dm, _chart_batch_infos(ctx.dm, ctx.batch_infos), ctx.const_cache, ctx.cache, level,
        _as_namedtuple(penalty), include_penalty, true
    )
    _dev_ghq_kink_warn(f, θ)
    return _dev_sweep(f, ctx.dm, θ, scale, hessian)
end

function objective_and_gradient(
        method::Union{MLE, MAP}, ctx::FitContext, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false,
        include_penalty::Bool = false,
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(), kwargs...
    )
    _ctx_check_kwargs(:objective_and_gradient, kwargs)
    scale = _dev_check_scale(scale)
    _require_no_random_effects(ctx.dm)
    f = _DevNoREObjective(
        ctx.dm, ctx.cache, EnsembleSerial(), _as_namedtuple(penalty), include_penalty,
        method isa MAP ? get_fixed(get_model(ctx.dm)) : nothing
    )
    return _dev_sweep(f, ctx.dm, θ, scale, hessian; adtype = method.adtype)
end

function objective_and_gradient(
        method::MLE, ctx::FitContext, θ::ComponentArray, idx::Integer;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false
    )
    scale = _dev_check_scale(scale)
    _require_no_random_effects(ctx.dm)
    f = _DevIndividualObjective(ctx.dm, Int(idx), ctx.cache)
    return _dev_sweep(f, ctx.dm, θ, scale, hessian; adtype = method.adtype)
end

function objective_and_gradient(
        method::Pooled, ctx::FitContext, θ::ComponentArray;
        scale::Union{Symbol, AbstractString} = :untransformed, hessian::Bool = false,
        include_penalty::Bool = false,
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        strategies = nothing, eta = nothing, rng::AbstractRNG = _default_rng(),
        kwargs...
    )
    _ctx_check_kwargs(:objective_and_gradient, kwargs)
    scale = _dev_check_scale(scale)
    θ_re = symmetrize_psd_parameters(θ, get_fixed(get_model(ctx.dm)))
    strat = strategies === nothing ?
        _dev_pooled_strategies(ctx.dm, θ_re, method, rng) : strategies
    f = _DevPooledObjective(
        ctx.dm, ctx.cache, EnsembleSerial(), strat, eta, _as_namedtuple(penalty),
        include_penalty
    )
    return _dev_sweep(f, ctx.dm, θ, scale, hessian)
end

function sample_random_effect_draws(
        ctx::FitContext, θ::ComponentArray;
        method::Symbol = :importance, sampler = nothing, n_samples::Int = 100,
        n_adapt::Int = 50, ebe_options::EBEOptions = EBEOptions(), rescue = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    _dev_check_n_samples(:sample_random_effect_draws, n_samples)
    if method === :mcmc
        return [
            sample_random_effect_draws(
                    ctx.dm, θ, ctx.batch_infos[bi], eltype(θ)[]; method = :mcmc,
                    sampler = sampler, n_samples = n_samples, n_adapt = n_adapt,
                    const_cache = ctx.const_cache, cache = ctx.cache, rng = rng
                )
                for bi in eachindex(ctx.batch_infos)
        ]
    end
    bstars = empirical_bayes(ctx, θ; ebe_options = ebe_options, rescue = rescue, rng = rng)
    return [
        sample_random_effect_draws(
                ctx.dm, θ, ctx.batch_infos[bi], bstars[bi]; method = method,
                n_samples = n_samples, const_cache = ctx.const_cache, cache = ctx.cache,
                rng = rng
            ) for bi in eachindex(ctx.batch_infos)
    ]
end

"""
    optimize_parameters(f_natural, ctx::FitContext;
                        θ_start=initial_parameters(ctx),
                        optimizer=LBFGS(linesearch=BackTracking(maxstep=1.0)),
                        adtype=AutoForwardDiff(), optim_kwargs=NamedTuple())
        -> (θ̂::ComponentArray, sol)

Minimise an objective written purely in **natural-scale** parameters. `f_natural(θ)` receives a
symmetrised natural-scale `ComponentArray` and returns the value to minimise (a negative
log-likelihood, negative Q-function, ...). The unconstrained-scale round trip - transform,
`ComponentArray` reassembly, PSD symmetrisation, and the back-transform of the optimum - is
handled here, so bounded parameters (`scale=:log`, `:logit`, `Logit(a, b)`, matrix scales) need no attention
in `f_natural`. Do-block friendly:

    θ̂, sol = optimize_parameters(ctx; θ_start=θ) do θn
        -sum(complete_data_loglikelihood(ctx, bi, θn, modes[bi]) for bi in eachindex(get_batch_infos(ctx)))
    end

The returned `sol` carries the optimizer's verdict: pass
`converged = SciMLBase.successful_retcode(sol)` to [`build_fit_result`](@ref) instead of
letting it default to `missing`.

`ponytail:` optimizes all fixed effects; apply `constants`/bounds via the explicit
`free_parameter_layout`/`resolve_optimizer_bounds` path when needed.
"""
function optimize_parameters(
        f_natural, ctx::FitContext;
        θ_start::ComponentArray = initial_parameters(ctx),
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        adtype = Optimization.AutoForwardDiff(),
        optim_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    optim_kwargs = _as_namedtuple(optim_kwargs)
    dm = ctx.dm
    fe = get_fixed(get_model(dm))
    inv_transform = get_inverse_transform(fe)
    θt0 = get_transform(fe)(θ_start)
    axs = getaxes(θt0)
    obj = (θt_vec, _) -> f_natural(
        symmetrize_psd_parameters(
            dm, inv_transform(ComponentArray(θt_vec, axs))
        )
    )
    _require_enzyme_backend(adtype)
    _check_enzyme_reverse_param_times(dm, adtype)
    prob = OptimizationProblem(
        OptimizationFunction(
            obj, _normalize_adtype(adtype); hess_prototype = _hess_prototype(optimizer)
        ), collect(θt0)
    )
    sol = Optimization.solve(prob, optimizer; optim_kwargs...)
    θ̂ = symmetrize_psd_parameters(dm, inv_transform(ComponentArray(sol.u, axs)))
    return θ̂, sol
end

"""
    build_fit_result(ctx::FitContext, method, θ; kind=:frequentist, objective,
                     eb_modes=:auto, kwargs...) -> FitResult

Context form of [`build_fit_result`](@ref). `eb_modes = :auto` computes the per-batch
empirical-Bayes modes via `empirical_bayes(ctx, θ)` for random-effect kinds (and stores
`nothing` for fixed-effects kinds), so the common case needs no extra call.
"""
function build_fit_result(
        ctx::FitContext, method::FittingMethod, θ::ComponentArray;
        kind::Symbol = :frequentist, eb_modes = :auto, fit_kwargs = NamedTuple(), kwargs...
    )
    # the post-fit accessors take the pinned levels from fit_kwargs
    if !isempty(ctx.constants_re) && !haskey(fit_kwargs, :constants_re)
        fit_kwargs = merge(fit_kwargs, (constants_re = ctx.constants_re,))
    end
    modes = eb_modes === :auto ?
        (
            kind in (:frequentist_re, :ghquadrature, :saem, :mcem) ?
            empirical_bayes(_dev_foce_ctx(ctx, method), θ) : nothing
        ) : eb_modes
    return build_fit_result(ctx.dm, method, θ; kind = kind, eb_modes = modes, fit_kwargs = fit_kwargs, kwargs...)
end
