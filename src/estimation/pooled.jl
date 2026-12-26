export Pooled
export PooledMap
export PooledResult

using Optimization
using OptimizationOptimJL
using SciMLBase
using ComponentArrays
using Random
using LineSearches
using ForwardDiff
using LinearAlgebra
using Statistics

"""
    Pooled(; optimizer, optim_kwargs, adtype, lb, ub, ignore_model_bounds,
           force_free, refreeze_check, identifiable_only, n_probes, mc_draws,
           precondition) <: FittingMethod

Pooled estimation for models with random effects. Each individual's random effects are
set to the **plug-in value of their RE distribution** (mean, falling back to median, which
`LogitNormal` uses; a Gauss-Hermite mean for `MvLogitNormal`; a fixed-draw Monte-Carlo mean
for normalizing flows), then the data log-likelihood alone is
optimized over the free fixed effects. The plug-in is a function of the fixed effects and
is recomputed at every objective evaluation, so parameters that shift the plug-in (e.g. a
population mean inside the RE distribution) are estimated.

Pooled can hold two kinds of random-effect distribution parameters constant at their
initial values:
- *dispersion-only* parameters whose plug-in sensitivity (mean-Jacobian) is zero at the
  start and at jittered probe points, cross-checked against a spread measure (variance /
  IQR) and an end-to-end objective-invariance test;
- *collinear* parameters whose plug-in effect is redundant at every probe point, either
  with other plug-in parameters (e.g. the shapes of `Beta(α, β)`) or with structural
  parameters in the outcome distribution (e.g. an additive intercept and RE mean). Among
  plug-in parameters the one that changes the spread most per change of the plug-in is held,
  e.g. `ω` of `LogNormal(log(V), ω)`, also with a `penalty` or prior, and so is the `ω` of
  `V * LogNormal(0, ω)`. One that only shifts the random effect, or only scales a random effect of
  one sign, is held only if structural parameters without `penalty` or prior
  ([`PooledMap`](@ref)) compensate it, it has none itself, and `extra_objective` does not tell it
  from them.

The freeze classification is reported in `get_notes(res)`. The RE prior is never
evaluated.

# Keyword Arguments
- `optimizer`: Optimization.jl-compatible optimizer. Defaults to `LBFGS` with backtracking.
- `optim_kwargs::NamedTuple = NamedTuple()`: forwarded to `Optimization.solve`.
- `adtype`: AD backend. Defaults to `AutoForwardDiff()`. Any `adtype` other than
  ForwardDiff or FiniteDiff evaluates the objective serially.
- `lb`/`ub`: bounds on the transformed scale, or `nothing` to use model-declared bounds.
  A plain vector has one entry per fixed-effect coordinate not fixed by `constants`,
  including auto-frozen ones.
- `ignore_model_bounds::Bool = false`: ignore bounds declared in `@fixedEffects`
  (explicit `lb`/`ub` still apply).
- `precondition::Bool = true`: optimize the scaled offset `z` with
  `θ_transformed = θ0 + s .* z`, so every fit starts at `z = 0` and no coordinate can be
  frozen by an unlucky starting value. `s` is 1 for any coordinate already in log/logit
  space and `max(abs(θ0), 1)` for a genuinely natural-scale `:identity` coordinate. Set
  `false` to optimize the transformed vector directly. Note that with preconditioning on, the
  optimizer object behind [`get_raw`](@ref) works in `z`; [`get_params`](@ref) always returns
  the usual scales.
- `force_free::Vector{Symbol} = Symbol[]`: parameter names exempt from auto-freezing.
- `refreeze_check::Symbol = :warn`: post-fit re-check at the optimum. A violation is a
  frozen parameter that shifts the plug-in there and that no free parameter can compensate
  any more, for example because it ended on a bound (an `ω` stays held even then). `:warn` names
  violations in a warning and in the notes, `:refit` unfreezes them and continues the
  optimization from the current optimum, with parameters on a bound back at their start value.
- `identifiable_only::Bool = true`: freeze plug-in-collinear parameters (pivoted
  redundancy elimination); `false` keeps all contributing parameters free.
- `n_probes::Int = 3`: number of probe points (start + jittered) for the sensitivity
  analysis on the transformed scale.
- `mc_draws::Int = 256`: fixed base draws for the Monte-Carlo plug-in mean of
  normalizing-flow random effects.
"""
struct Pooled{O, K, A, L, U} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    lb::L
    ub::U
    ignore_model_bounds::Bool
    force_free::Vector{Symbol}
    refreeze_check::Symbol
    identifiable_only::Bool
    n_probes::Int
    mc_draws::Int
    precondition::Bool
end

function Pooled(;
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        optim_kwargs = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        lb = nothing,
        ub = nothing,
        ignore_model_bounds = false,
        force_free::Vector{Symbol} = Symbol[],
        refreeze_check::Union{Symbol, AbstractString} = :warn,
        identifiable_only::Bool = true,
        n_probes::Int = 3,
        mc_draws::Int = 256,
        precondition::Bool = true
    )
    refreeze_check = _as_symbol(refreeze_check)
    refreeze_check in (:warn, :refit) || error("refreeze_check must be :warn or :refit.")
    n_probes >= 1 || error("n_probes must be >= 1.")
    mc_draws >= 1 || error("mc_draws must be >= 1.")
    return Pooled(
        optimizer, _optim_kwargs_nt("Pooled", optim_kwargs), _normalize_adtype(adtype), lb, ub, ignore_model_bounds,
        force_free, refreeze_check, identifiable_only, n_probes, mc_draws, precondition
    )
end

"""
    PooledMap(; optimizer, optim_kwargs, adtype, lb, ub, ignore_model_bounds,
              force_free, refreeze_check, identifiable_only, n_probes, mc_draws,
              precondition) <: FittingMethod

Like [`Pooled`](@ref), but adds the log-prior of the fixed effects to the objective
(MAP on the data likelihood with RE plugged in at their distributional means). Requires
priors on at least one fixed effect. The finite support of a univariate prior on a scalar
parameter, and of each univariate element prior of a `RealVector`, is added to the optimizer
box (as for [`MAP`](@ref), also with `ignore_model_bounds = true`); a warning names an
estimate that lies on an edge of the prior support.

Auto-frozen parameters (see [`Pooled`](@ref)) are held constant; their priors contribute
a constant offset to the reported objective.
"""
struct PooledMap{O, K, A, L, U} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    lb::L
    ub::U
    ignore_model_bounds::Bool
    force_free::Vector{Symbol}
    refreeze_check::Symbol
    identifiable_only::Bool
    n_probes::Int
    mc_draws::Int
    precondition::Bool
end

function PooledMap(;
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        optim_kwargs = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        lb = nothing,
        ub = nothing,
        ignore_model_bounds = false,
        force_free::Vector{Symbol} = Symbol[],
        refreeze_check::Union{Symbol, AbstractString} = :warn,
        identifiable_only::Bool = true,
        n_probes::Int = 3,
        mc_draws::Int = 256,
        precondition::Bool = true
    )
    refreeze_check = _as_symbol(refreeze_check)
    refreeze_check in (:warn, :refit) || error("refreeze_check must be :warn or :refit.")
    n_probes >= 1 || error("n_probes must be >= 1.")
    mc_draws >= 1 || error("mc_draws must be >= 1.")
    return PooledMap(
        optimizer, _optim_kwargs_nt("PooledMap", optim_kwargs), _normalize_adtype(adtype), lb, ub, ignore_model_bounds,
        force_free, refreeze_check, identifiable_only, n_probes, mc_draws, precondition
    )
end

# PooledResult is a StandardOptimizationResult{:pooled} alias + constructor (see common.jl).

# ─── plug-in strategies ───────────────────────────────────────────────────────────
#
# Each RE gets one strategy, probed once at setup so the per-iteration path is
# branch-stable and free of try/catch:
#   :mean    closed-form mean(dist)             (Beta, Gamma, LogNormal, MvNormal, …);
#            Gauss-Hermite mean for MvLogitNormal
#   :median  closed-form median(dist)           (Cauchy, heavy-tailed t, LogitNormal, …)
#   MC mean  fixed-base-draw reparameterized mean for normalizing flows
#   :zero    fallback — plug-in is constant zero

struct _PooledMCPlugin{Z}
    z::Z   # Vector of fixed base draws, shared across iterations and probe points
end

_pooled_plugin_label(s::Symbol) = s
_pooled_plugin_label(::_PooledMCPlugin) = :mc_mean

# Evaluate `f()`, returning its value only when it is finite throughout; `nothing`
# on throw or non-finite. Probes which plug-in statistics a RE distribution supports.
function _pooled_finite_or_nothing(f)
    v = try
        f()
    catch
        nothing
    end
    return v !== nothing && all(isfinite, v) ? v : nothing
end

function _pooled_plugin_strategies(
        dm::DataModel, θ::ComponentArray;
        mc_draws::Int = 256, rng::AbstractRNG = _default_rng()
    )
    model = get_model(dm)
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    lp_cache === nothing && error("Pooled() requires a model with random effects.")
    re_names = get_re_names(lp_cache)
    isempty(re_names) && error("Pooled() requires at least one random effect.")
    dists_builder = create_random_effect_distribution(get_random(model))
    model_funs = get_model_funs(model)
    helpers = get_helper_funs(model)
    ind = first(get_individuals(dm))
    θs = _symmetrize_psd_params(θ, get_fixed(model))
    dists = dists_builder(θs, get_const_cov(ind), model_funs, helpers)
    strategies = Any[]
    for re in re_names
        dist = getproperty(dists, re)
        _check_class_mean(re, dist, "Pooled", "Laplace, FOCEI, GHQuadrature, SAEM or MCEM")
        # Flows are checked before the generic mean probe: a flow's `mean` (added for
        # direct API use) re-samples fresh draws every call, which would break the
        # branch-stable, iteration-stable plug-in this loop is supposed to fix once.
        strat = if dist isa NormalizingPlanarFlow
            _PooledMCPlugin([rand(rng, dist.base.dist) for _ in 1:mc_draws])
        elseif _pooled_finite_or_nothing(() -> _re_mean(dist)) !== nothing
            :mean
        elseif _pooled_finite_or_nothing(() -> _re_median(dist)) !== nothing
            :median
        elseif _pooled_finite_or_nothing(() -> _foce_re_mean(dist)) !== nothing
            :mean  # quadrature mean (MvLogitNormal); LogitNormal has a median and keeps it
        else
            :zero
        end
        push!(strategies, strat)
    end
    return Tuple(strategies)
end

function _pooled_eta_value(dist, dim::Int, strategy, ::Type{T}) where {T}
    dim == 1 && return _pooled_eta_scalar(dist, strategy, T)
    return _pooled_eta_vector(dist, dim, strategy, T)
end

function _pooled_eta_scalar(dist, strategy, ::Type{T}) where {T}
    strategy === :zero && return zero(T)
    v = _pooled_eta_raw(dist, strategy)
    return T(v isa AbstractVector ? first(v) : v)
end

function _pooled_eta_vector(dist, dim::Int, strategy, ::Type{T}) where {T}
    strategy === :zero && return zeros(T, dim)
    return Vector{T}(_pooled_eta_raw(dist, strategy))
end

# `_foce_re_mean` is the value of `_re_population_mean` without its try/catch and Monte
# Carlo fallback, so the plug-in stays a smooth function of θ (#603).
_pooled_eta_raw(dist, strategy::Symbol) = strategy === :mean ? _foce_re_mean(dist) : _re_median(dist)

function _pooled_eta_raw(dist, strategy::_PooledMCPlugin)
    zs = strategy.z
    f = dist.base.transform
    acc = f(zs[1])
    for k in 2:length(zs)
        acc = acc .+ f(zs[k])
    end
    return acc ./ length(zs)
end

# Walks the builder's NamedTuple values (keys in `re_names` order) by position, so no
# runtime-Symbol `getproperty` reaches the AD backend (#527). RE `ri` fills `nlev[ri]`
# copies of its plug-in (crossed designs: one per grouping level of the individual); with
# `reuse[ri]` its segment is copied from `ref` (the first individual) instead.
@inline _pooled_fill_tuple!(vals, pos, ::Tuple{}, ::Tuple{}, dims, nlev, reuse, ref, ::Type{T}, ri::Int) where {T} = pos
@inline function _pooled_fill_tuple!(
        vals, pos, ds::Tuple, ss::Tuple, dims, nlev, reuse, ref, ::Type{T}, ri::Int
    ) where {T}
    d = dims[ri]
    if reuse[ri]
        copyto!(vals, pos, ref, pos, d)
        pos += d
    else
        pos = _pooled_fill_rep!(vals, pos, first(ds), d, first(ss), T, nlev[ri])
    end
    return _pooled_fill_tuple!(
        vals, pos, Base.tail(ds), Base.tail(ss), dims, nlev, reuse, ref, T, ri + 1
    )
end

# The scalar/vector split keeps the plug-in value concrete (#527).
function _pooled_fill_rep!(vals, pos::Int, dist, dim::Int, strategy, ::Type{T}, k::Int) where {T}
    if dim == 1
        v = _pooled_eta_scalar(dist, strategy, T)
        for _ in 1:k
            vals[pos] = v
            pos += 1
        end
    else
        v = _pooled_eta_vector(dist, dim, strategy, T)
        for _ in 1:k
            pos = _pooled_fill_eta!(vals, pos, v)
        end
    end
    return pos
end

# Plug-in η layout, fixed per DataModel (#527). `axs`/`len`: axes and length of the η of
# every individual; `nlev`: grouping levels per RE (all 1 outside crossed designs); `reuse`:
# REs whose plug-in does not depend on the individual and is copied from the first one.
struct _PooledEtaLayout{AX}
    axs::AX
    len::Int
    nlev::Vector{Int}
    reuse::Vector{Bool}
end

# Crossed designs in which individuals span different numbers of levels: one typed
# `_PooledEtaLayout` per level-count pattern and the individuals of each pattern (#527).
struct _PooledVaryingLayout{L <: Tuple}
    lays::L
    groups::Vector{Vector{Int}}
end

# The layout for a call with individual `i` alone.
_pooled_ind_layout(lay::_PooledEtaLayout, ::Int) = lay
_pooled_ind_layout(lay::_PooledVaryingLayout, i::Int) = lay.lays[findfirst(g -> i in g, lay.groups)]

# η of one individual with the plug-in values filled in place: `vals` has `lay.len`
# entries; `ref` holds the first individual's values for `lay.reuse`.
function _pooled_fill_ind!(
        vals::Vector{T}, lay::_PooledEtaLayout, reuse, ref, dists_builder, θs, const_cov,
        model_funs, helpers, dims, strategies
    ) where {T}
    dists = dists_builder(θs, const_cov, model_funs, helpers)
    _pooled_fill_tuple!(
        vals, 1, values(dists), strategies, dims, lay.nlev, reuse, ref, T, 1
    )
    return vals
end

# Typed loop behind a function barrier: a comprehension closure capturing `T::Type` and the
# axes made Enzyme fail on its type lowering (#527).
function _pooled_etas_fill(
        lay::_PooledEtaLayout{AX}, dists_builder, θs, individuals, model_funs, helpers, dims,
        strategies, ::Type{T}, stab = nothing
    ) where {AX, T}
    n = length(individuals)
    out = Vector{ComponentVector{T, Vector{T}, AX}}(undef, n)
    noreuse = fill(false, length(lay.reuse))
    ref = Vector{T}(undef, lay.len)
    all_reuse = all(lay.reuse)
    for i in 1:n
        vals = Vector{T}(undef, lay.len)
        if i > 1 && all_reuse
            copyto!(vals, ref)
        else
            _pooled_fill_ind!(
                vals, lay, i == 1 ? noreuse : lay.reuse, ref, dists_builder, θs,
                get_const_cov(individuals[i]), _tab_mf(model_funs, stab, i), helpers, dims, strategies
            )
        end
        i == 1 && copyto!(ref, vals)
        out[i] = ComponentArray(vals, lay.axs)
    end
    return out
end

# (`stab` unused: these layouts call the networks directly)
function _pooled_etas_fill(
        lay::_PooledVaryingLayout, dists_builder, θs, individuals, model_funs, helpers,
        dims, strategies, ::Type{T}, stab = nothing
    ) where {T}
    out = Vector{ComponentVector{T, Vector{T}}}(undef, length(individuals))
    return _pooled_fill_groups!(
        out, lay.lays, lay.groups, 1, dists_builder, θs, individuals, model_funs, helpers,
        dims, strategies, T
    )
end

_pooled_fill_groups!(
    out, ::Tuple{}, groups, j, dists_builder, θs, individuals, model_funs, helpers, dims,
    strategies, ::Type{T}
) where {T} = out
function _pooled_fill_groups!(
        out, lays::Tuple, groups, j, dists_builder, θs, individuals, model_funs, helpers,
        dims, strategies, ::Type{T}
    ) where {T}
    lay = first(lays)
    for i in groups[j]
        vals = Vector{T}(undef, lay.len)
        _pooled_fill_ind!(
            vals, lay, lay.reuse, vals, dists_builder, θs, get_const_cov(individuals[i]),
            model_funs, helpers, dims, strategies
        )
        out[i] = ComponentArray(vals, lay.axs)
    end
    return _pooled_fill_groups!(
        out, Base.tail(lays), groups, j + 1, dists_builder, θs, individuals, model_funs,
        helpers, dims, strategies, T
    )
end

# Axes of a plug-in η: per RE a scalar (dim 1) or a `dim`-vector, repeated per level.
function _pooled_shape_axes(re_names, dims, nlev)
    shape(d, k) = d == 1 ? (k == 1 ? 0.0 : zeros(k)) :
        (k == 1 ? zeros(d) : [zeros(d) for _ in 1:k])
    proto = ComponentArray(
        NamedTuple{Tuple(re_names)}(Tuple(shape(dims[ri], nlev[ri]) for ri in eachindex(re_names)))
    )
    return getaxes(proto), length(proto)
end

# Fixed per DataModel: the Pooled objective takes it once, so its AD backend compiles only
# the path in use (#527).
function _pooled_eta_layout(dm::DataModel)
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    lp_cache === nothing && error("Pooled() requires a model with random effects.")
    re_names = get_re_names(lp_cache)
    isempty(re_names) && error("Pooled() requires at least one random effect.")
    template = get_eta_template(lp_cache)
    dims = get_dims(lp_cache)
    nr = length(re_names)
    # An RE distribution can only vary across individuals through CONSTANT covariates
    # (validated at DataModel construction). When a RE's distribution expression references
    # none, its plug-in value is individual-invariant and the first individual's value is
    # reused: it can be expensive (NPF: one flow evaluation per stored draw; MvLogitNormal:
    # a tensor quadrature).
    model = get_model(dm)
    re_syms = get_re_syms(get_random(model))
    const_names = get_covariates(model).constants
    reuse = [isempty(intersect(getfield(re_syms, re), const_names)) for re in re_names]
    # The pooled plug-in yields a SCALAR for every dim-1 RE, while the template
    # axes keep vector-valued dim-1 REs (e.g. a 1-input planar flow) as
    # 1-element vector components — formulas written against the scalar shape
    # (`sat(η)`) would break. Only use the template axes when the shapes agree
    # (one RE level per group per individual, same trick as `_build_eta_ind_fast`).
    template_compatible = template !== nothing &&
        all(ri -> (dims[ri] == 1) == get_is_scalar(lp_cache)[ri], eachindex(re_names))
    template_compatible &&
        return _PooledEtaLayout(getaxes(template), length(template), ones(Int, nr), reuse)
    # Crossed designs: an individual can span several levels of a grouping column, so
    # the η shape follows its level counts.
    level_ids = get_ind_level_ids(lp_cache)
    n = length(get_individuals(dm))
    if any(i -> any(ids -> length(ids) > 1, level_ids[i]), 1:n)
        nlevs = [collect(Int, map(length, level_ids[i])) for i in 1:n]
        pats = unique(nlevs)
        lays = Tuple(
            _PooledEtaLayout(_pooled_shape_axes(re_names, dims, nl)..., nl, fill(false, nr))
                for nl in pats
        )
        length(lays) == 1 && return only(lays)
        return _PooledVaryingLayout(lays, [findall(==(nl), nlevs) for nl in pats])
    end
    # Heterogeneous shapes (e.g. a dim-1 NPF RE kept as a 1-vector in the template): axes
    # from the plug-in shapes.
    axs, len = _pooled_shape_axes(re_names, dims, ones(Int, nr))
    return _PooledEtaLayout(axs, len, ones(Int, nr), reuse)
end

function _compute_pooled_etas(
        dm::DataModel, θ::ComponentArray, strategies, layout = _pooled_eta_layout(dm), stab = nothing,
        individuals = get_individuals(dm)
    )
    model = get_model(dm)
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    lp_cache === nothing && error("Pooled() requires a model with random effects.")
    dists_builder = create_random_effect_distribution(get_random(model))
    θs = _symmetrize_psd_params(θ, get_fixed(model))
    # Runs once per objective evaluation, per individual: fill a flat vector and wrap it
    # with the layout's axes.
    return _pooled_etas_fill(
        layout, dists_builder, θs, individuals, get_model_funs(model),
        get_helper_funs(model), get_dims(lp_cache), Tuple(strategies), eltype(θs), stab
    )
end

@inline function _pooled_fill_eta!(vals::Vector, pos::Int, val::Number)
    vals[pos] = val
    return pos + 1
end
@inline function _pooled_fill_eta!(vals::Vector, pos::Int, val)
    for k in eachindex(val)
        vals[pos + k - 1] = val[k]
    end
    return pos + length(val)
end

# Flat vector of all plug-in values across individuals — the function of θ that
# actually enters the pooled likelihood through η. `slots` receives a label for each value;
# values with the same label have the same unit.
function _pooled_stacked_means(dm::DataModel, θ::ComponentArray, strategies, slots = Tuple{Symbol, Int}[])
    η_vec = _compute_pooled_etas(dm, θ, strategies)
    for η in η_vec, re in propertynames(η)
        append!(slots, ((re, k) for k in 1:sum(length, getproperty(η, re))))   # maybe one vector per level
    end
    T = eltype(θ)
    out = Vector{T}(undef, sum(length, η_vec; init = 0))
    k = 1
    for i in 1:length(η_vec)
        for x in η_vec[i]
            out[k] = x
            k += 1
        end
    end
    return out
end

_pooled_append_params!(out, x::Real) = push!(out, x)
function _pooled_append_params!(out, xs::Union{Tuple, AbstractArray})
    for x in xs
        _pooled_append_params!(out, x)
    end
    return out
end
_pooled_append_params!(out, dist::Distribution) =
    _pooled_append_params!(out, Distributions.params(dist))

# Outcome parameters capture both the structural and plug-in paths, including scale.
function _pooled_stacked_outcomes(dm::DataModel, θ::ComponentArray, strategies, cache, slots = Tuple{Symbol, Int}[])
    model = get_model(dm)
    η = _compute_pooled_etas(dm, θ, strategies)
    out = eltype(θ)[]
    obs_rows = get_obs_rows(get_row_groups(dm))
    for (i, ind) in enumerate(get_individuals(dm))
        isempty(obs_rows[i]) && continue
        cc = get_const_cov(ind)
        sol = nothing
        if get_de(model) !== nothing
            pre = calculate_prede(model, θ, η[i], cc)
            sol = _ll_solve_de(dm, i, θ, η[i], cache, pre)
            sol === nothing && error("Pooled: could not evaluate the ODE at an identifiability probe.")
        end
        vary_rows = cache.vary_cache[i]
        rowwise = _needs_rowwise_random_effects(dm, i; obs_only = true)
        observations = get_obs(get_series(ind))
        for j in eachindex(vary_rows)
            η_row = _row_random_effects_at(dm, i, j, η[i], rowwise; obs_only = true)
            outcomes = sol === nothing ?
                calculate_formulas_obs(model, θ, η_row, cc, vary_rows[j]) :
                calculate_formulas_obs(model, θ, η_row, cc, vary_rows[j], sol)
            for col in get_obs_cols(dm)
                outcome = getproperty(outcomes, col)
                if !_obs_is_missing(getproperty(observations, col)[j])
                    _pooled_append_params!(out, outcome)
                elseif _is_hmm_dist(outcome)
                    # the likelihood uses the transition of such a row, but not its emissions
                    for p in Distributions.params(outcome)
                        k = length(out)
                        _pooled_append_params!(out, p)
                        hasproperty(outcome, :emission_dists) && p === outcome.emission_dists && (out[(k + 1):end] .= 0)
                    end
                end
                append!(slots, ((col, k) for k in 1:(length(out) - length(slots))))
            end
        end
    end
    return out
end

# Plug-in values of a single RE across individuals — used to test each RE's
# strategy for ForwardDiff-safety in isolation.
function _pooled_stacked_means_single(dm::DataModel, θ::ComponentArray, strategy, ri::Int)
    model = get_model(dm)
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    re = get_re_names(lp_cache)[ri]
    dists_builder = create_random_effect_distribution(get_random(model))
    model_funs = get_model_funs(model)
    helpers = get_helper_funs(model)
    individuals = get_individuals(dm)
    θs = _symmetrize_psd_params(θ, get_fixed(model))
    T = eltype(θs)
    out = T[]
    for i in 1:length(individuals)
        dists = dists_builder(θs, get_const_cov(individuals[i]), model_funs, helpers)
        val = _pooled_eta_value(getproperty(dists, re), get_dims(lp_cache)[ri], strategy, T)
        val isa AbstractVector ? append!(out, val) : push!(out, val)
    end
    return out
end

# Demotion ladder: :mean → :median → MC mean (flows) → :zero. Used when a
# strategy's plug-in is not ForwardDiff-differentiable at the start values
# (e.g. the median of a truncated Gamma: its quantile does not accept Duals).
# `dists` holds the RE's distribution for EVERY individual: with covariate-dependent
# distributions a median can exist for one individual and not for another, and the
# plug-in has to work for all of them (#229).
function _pooled_demote_strategy(strategy, dists, mc_draws::Int, rng::AbstractRNG)
    dist = first(dists)
    is_flow = dist isa NormalizingPlanarFlow
    if strategy === :mean
        med_ok = all(dists) do d
            med = try
                median(d)
            catch
                nothing
            end
            return med !== nothing && all(isfinite, med)
        end
        med_ok && return :median
        return is_flow ? _PooledMCPlugin([rand(rng, dist.base.dist) for _ in 1:mc_draws]) :
            :zero
    elseif strategy === :median
        return is_flow ? _PooledMCPlugin([rand(rng, dist.base.dist) for _ in 1:mc_draws]) :
            :zero
    end
    return :zero  # MC failed too
end

# Demote each RE's strategy until its plug-in has finite ForwardDiff derivatives
# at the start values (or reaches :zero).
function _pooled_dual_safe_strategies(
        dm::DataModel, θ_user_u::ComponentArray,
        θ_user_t::ComponentArray, inv_transform,
        strategies_in, mc_draws::Int, rng::AbstractRNG
    )
    model = get_model(dm)
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(lp_cache)
    dists_builder = create_random_effect_distribution(get_random(model))
    θs = _symmetrize_psd_params(θ_user_u, get_fixed(model))
    dists_all = [
        dists_builder(
                θs, get_const_cov(ind), get_model_funs(model), get_helper_funs(model)
            ) for ind in get_individuals(dm)
    ]
    axs = getaxes(θ_user_t)
    θ0_vec = _pooled_flat(θ_user_t)
    idx_all = collect(1:length(θ0_vec))
    strategies = Any[strategies_in...]
    for (ri, re) in enumerate(re_names)
        while strategies[ri] !== :zero
            ok = try
                f = θu -> _pooled_stacked_means_single(dm, θu, strategies[ri], ri)
                J = _pooled_coord_jacobian(f, θ0_vec, axs, inv_transform, idx_all)
                all(isfinite, J)
            catch
                false
            end
            ok && break
            old = _pooled_plugin_label(strategies[ri])
            strategies[ri] = _pooled_demote_strategy(
                strategies[ri], [getproperty(d, re) for d in dists_all],
                mc_draws, rng
            )
            new = _pooled_plugin_label(strategies[ri])
            @warn "Pooled: plug-in for random effect $(re) demoted from :$(old) to " *
                ":$(new) — :$(old) is not ForwardDiff-differentiable at the start " *
                "values." *
                (
                strategies[ri] === :zero ?
                    " The plug-in is now constant zero; its distribution parameters " *
                    "cannot be estimated by Pooled()." : ""
            )
        end
    end
    return Tuple(strategies)
end

# ─── spread measures (verification A) ─────────────────────────────────────────────

function _pooled_spread_kinds(dm::DataModel, θ::ComponentArray)
    model = get_model(dm)
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(lp_cache)
    dists_builder = create_random_effect_distribution(get_random(model))
    model_funs = get_model_funs(model)
    helpers = get_helper_funs(model)
    θs = _symmetrize_psd_params(θ, get_fixed(model))
    # The spread measure is evaluated for every individual later on, so it has to exist
    # for every individual — a covariate-dependent RE distribution can have a finite
    # variance for the first individual and none for another (#229).
    dists_all = [
        dists_builder(θs, get_const_cov(ind), model_funs, helpers)
            for ind in get_individuals(dm)
    ]
    ok(f, re) = all(
        d -> _pooled_finite_or_nothing(() -> f(getproperty(d, re))) !== nothing,
        dists_all
    )
    kinds = Symbol[]
    for (ri, re) in enumerate(re_names)
        kind = if get_dims(lp_cache)[ri] == 1
            if ok(var, re)
                :var
            elseif ok(d -> quantile(d, 0.75) - quantile(d, 0.25), re)
                :iqr
            else
                :none
            end
        else
            ok(d -> vec(Matrix(cov(d))), re) ? :cov : :none
        end
        push!(kinds, kind)
    end
    return Tuple(kinds)
end

function _pooled_spread_value(dist, kind::Symbol, ::Type{T}) where {T}
    if kind === :var
        v = var(dist)
        v isa AbstractVector && return Vector{T}(v)
        return T[v]
    elseif kind === :cov
        return Vector{T}(vec(Matrix(cov(dist))))
    elseif kind === :sd
        return Vector{T}(sqrt.(dist isa UnivariateDistribution ? [var(dist)] : diag(cov(dist))))
    elseif kind === :iqr
        return T[quantile(dist, 0.75) - quantile(dist, 0.25)]
    end
    return T[]
end

# Can each component be negative and positive? `plugin`: a point in the support.
function _pooled_both_signs(dist, plugin)
    dist isa UnivariateDistribution && return [minimum(dist) < 0 < maximum(dist) for _ in plugin]
    return map(eachindex(plugin)) do k
        x = ifelse.(eachindex(plugin) .== k, -floatmin(), plugin)
        # also true for a distribution without `insupport`, for example a flow
        _pooled_finite_or_nothing(() -> !insupport(dist, plugin) || insupport(dist, x)) !== false
    end
end

_pooled_stacked_spreads(dm::DataModel, θ::ComponentArray, kinds) =
    _pooled_stacked_effects((ri, dist, T) -> _pooled_spread_value(dist, kinds[ri], T), dm, θ)

# The values `f(ri, dist, T)` of every random effect `ri` of every individual.
function _pooled_stacked_effects(f, dm::DataModel, θ::ComponentArray)
    model = get_model(dm)
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(lp_cache)
    dists_builder = create_random_effect_distribution(get_random(model))
    model_funs = get_model_funs(model)
    helpers = get_helper_funs(model)
    individuals = get_individuals(dm)
    θs = _symmetrize_psd_params(θ, get_fixed(model))
    T = eltype(θs)
    out = T[]
    for i in 1:length(individuals)
        dists = dists_builder(θs, get_const_cov(individuals[i]), model_funs, helpers)
        for (ri, re) in enumerate(re_names)
            append!(out, f(ri, getproperty(dists, re), T))
        end
    end
    return out
end

# ─── structural usage and coordinate bookkeeping ──────────────────────────────────

# Fixed-effect names with a direct likelihood path outside the RE distributions
# (formulas, DE, initial conditions, preDE). Built as a superset — anything here is
# kept free, so over-collection only errs toward not freezing.
function _pooled_structural_syms(model)
    syms = Set{Symbol}()
    ir = get_formulas_ir(get_formulas(model))
    union!(syms, ir.var_syms)
    union!(syms, ir.prop_syms)
    de = get_de(model)
    if de !== nothing
        m = get_de_meta(de)
        union!(syms, m.var_syms)
        union!(syms, m.fun_syms)
    end
    initial = get_initial(model)
    if initial !== nothing
        ir_init = initial.ir
        union!(syms, ir_init.var_syms)
        union!(syms, ir_init.prop_syms)
        union!(syms, ir_init.call_syms)
    end
    prede = get_prede(model)
    if prede !== nothing
        union!(syms, get_prede_meta(prede).syms)
    end
    return syms
end

function _pooled_re_dist_syms(model)
    re_syms_nt = get_re_syms(get_random(model))
    return reduce((s, v) -> union(s, v), values(re_syms_nt); init = Set{Symbol}())
end

# Flat coordinate ranges of each parameter inside the transformed ComponentArray.
function _pooled_param_ranges(θt::ComponentArray, names)
    ranges = Dict{Symbol, UnitRange{Int}}()
    off = 0
    for n in names
        l = length(getproperty(θt, n))
        ranges[n] = (off + 1):(off + l)
        off += l
    end
    off == length(θt) || error("Internal error: parameter ranges do not cover θ.")
    return ranges
end

# Jacobian of f_stack(inv_transform(θt)) w.r.t. the coordinates `idx` of the flat
# transformed vector, holding all other coordinates at `θ_probe_vec`.
function _pooled_coord_jacobian(
        f_stack, θ_probe_vec::Vector{Float64}, axs,
        inv_transform, idx::Vector{Int}
    )
    g = function (x)
        full = Vector{eltype(x)}(θ_probe_vec)
        full[idx] .= x
        θt = ComponentArray(full, axs)
        return f_stack(inv_transform(θt))
    end
    return ForwardDiff.jacobian(g, θ_probe_vec[idx])
end

const _POOLED_ZERO_RTOL = 1.0e-10
const _POOLED_RANK_RTOL = 1.0e-8
const _POOLED_REDUNDANT_RTOL = 1.0e-6

# Plain flat Vector{Float64} copy of a ComponentArray (collect preserves the CA type).
_pooled_flat(ca) = copyto!(Vector{Float64}(undef, length(ca)), ca)

# Jacobian of `stack`, as it is (`J`) and without units (`K`, column norms `c`).
function _pooled_jacobians(stack, θ_probe_vec::Vector{Float64}, axs, inv_transform, idx::Vector{Int})
    J = _pooled_coord_jacobian(stack, θ_probe_vec, axs, inv_transform, idx)
    slots = Tuple{Symbol, Int}[]
    values = stack(inv_transform(ComponentArray(θ_probe_vec, axs)), slots)
    return (; J, _pooled_unit_free(J, values, slots)...)
end

# Every row relative to the largest value in its slot, every column with norm 1 unless it is of
# rounding size.
function _pooled_unit_free(J::AbstractMatrix, values, slots)
    top = Dict{eltype(slots), Float64}()
    for (s, v) in zip(slots, values)
        top[s] = max(get(top, s, 0.0), isfinite(v) ? abs(v) : 0.0)
    end
    K = J ./ [iszero(top[s]) ? 1.0 : top[s] for s in slots]
    c = map(k -> (r = norm(k); r > _POOLED_ZERO_RTOL ? r : 1.0), eachcol(K))
    return (; K = K ./ c', c)
end

# Is the column block Jn (numerically) inside the column span of Jo? Least-squares
# residual test — robust to the small row-to-row noise that breaks exact rank
# comparisons for nearly-collinear Jacobians.
function _pooled_block_redundant(Jo::AbstractMatrix, Jn::AbstractMatrix)
    (size(Jo, 2) == 0 || !all(isfinite, Jo) || !all(isfinite, Jn)) && return false
    coef = pinv(Jo; rtol = _POOLED_RANK_RTOL) * Jn
    resid = norm(Jn .- Jo * coef)
    return resid <= _POOLED_REDUNDANT_RTOL * norm(Jn)   # relative: Jn has the unit of the data
end

# Redundant at every probe, with and without units: in `J` photon counts hide a concentration
# and the intercept hides behind a covariate of 1e6, in `K` a value next to 0 hides the others.
function _pooled_redundant(Js, cols, partners)
    redundant(J) = _pooled_block_redundant(J[:, partners], J[:, cols])
    return all(j -> redundant(j.J) && redundant(j.K), Js)
end

_pooled_zero_tol(J::AbstractMatrix) = _POOLED_ZERO_RTOL * max(1.0, norm(J))

# Per parameter `leverage`, how much it changes the spread of the random effects per change of the
# plug-ins. Of collinear parameters the one with the largest value is held (the ω of a LogNormal,
# not its median), so that the free one can reach the data. The scale of the parameter cancels.
# `scales`: per component of the random effects of an individual the relative change of the spread
# per relative change of the plug-in, 0 for a location, 1 for the V of LogNormal(log(V), ω), above 2
# for its ω. It says nothing for a component of both signs (Normal(-ω^2 / 2, ω)) or an unknown
# spread (a flow) and is Inf there.
function _pooled_spread_leverage(dm, strategies, θ_vec, axs, inv_transform, cand_idx, rel)
    re_syms_nt = get_re_syms(get_random(get_model(dm)))
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    dims = get_dims(get_laplace_cache(get_re_group_info(dm)))
    return try
        θ0 = inv_transform(ComponentArray(θ_vec, axs))
        kinds = map(k -> k in (:var, :cov) ? :sd : k, _pooled_spread_kinds(dm, θ0))
        means = θu -> _pooled_stacked_means(dm, θu, strategies)
        spreads = θu -> _pooled_stacked_spreads(dm, θu, kinds)
        # aligned with `spreads`, while `means` has a value for each level of an individual
        plugin(ri, dist, T) = kinds[ri] === :none ? T[] : vcat(_pooled_eta_value(dist, dims[ri], strategies[ri], T))
        plugins = θu -> _pooled_stacked_effects(plugin, dm, θu)
        jac(f) = _pooled_coord_jacobian(f, θ_vec, axs, inv_transform, cand_idx)
        differences(f) = stack(cand_idx) do i
            h = 1.0e-5 * max(1.0, abs(θ_vec[i]))
            at(x) = f(inv_transform(ComponentArray(θ_vec .+ x .* (eachindex(θ_vec) .== i), axs)))
            (at(h) .- at(-h)) ./ 2h
        end
        J, P = jac(means), jac(plugins)
        # the variance of a truncated Normal has no ForwardDiff derivative
        S = @something _pooled_finite_or_nothing(() -> jac(spreads)) differences(spreads)
        p, s = plugins(θ0), spreads(θ0)
        both_signs = _pooled_stacked_effects((ri, d, T) -> _pooled_both_signs(d, plugin(ri, d, T)), dm, θ0)
        # rounding: `differences` give the location of a mixture a small change of the spread
        scale(i, k) = abs(S[i, k]) <= _POOLED_REDUNDANT_RTOL * abs(P[i, k]) ? 0.0 :
            isone(both_signs[i]) || iszero(P[i, k]) ? Inf : (S[i, k] / s[i]) / (P[i, k] / p[i])
        Dict(
            map(collect(rel)) do (n, cols)
                dJ, dS = J[:, cols], S[:, cols]
                r = norm(dS) / norm(dJ)
                leverage = r > 1.0e-8 ? round(r; sigdigits = 6) : 0.0   # NaN or rounding: 0
                unknown = any(((re, kind),) -> kind === :none && n in re_syms_nt[re], zip(re_names, kinds))
                n => (; leverage, scales = unknown ? [Inf] : [scale(i, k) for i in eachindex(p) for k in cols])
            end
        )
    catch err
        err isa InterruptException && rethrow()
        Dict(n => (; leverage = 0.0, scales = [Inf]) for n in keys(rel))
    end
end

# Only a parameter that shifts or scales the random effects may be freed next to a tied partner:
# the ω of LogNormal(-ω^2, ω) can change the mean more than the spread. The tolerance is for rounding.
_pooled_is_spread((; scales)) =
    !all(s -> iszero(s) || isapprox(s, 1; rtol = _POOLED_REDUNDANT_RTOL), scales)

# Per probe the Jacobians of the outcomes and the gradient `g` of extra_objective (0 where it
# has none).
function _pooled_outcome_jacobians(
        dm, strategies, cache, probes, axs, inv_transform, candidate_idx, structural_idx, extra
    )
    isempty(structural_idx) && return nothing
    ll_local = cache isa AbstractVector ? first(cache) : cache
    outcome_stack = (θu, slots...) -> _pooled_stacked_outcomes(dm, θu, strategies, ll_local, slots...)
    idx = vcat(candidate_idx, structural_idx)
    function gradient(p)
        extra === nothing && return zeros(length(idx))
        g = _pooled_finite_or_nothing(
            () -> vec(_pooled_coord_jacobian(θu -> [extra(θu)], p, axs, inv_transform, idx))
        )
        return g === nothing ? zeros(length(idx)) : g
    end
    return try
        Js = [
            (; _pooled_jacobians(outcome_stack, p, axs, inv_transform, idx)..., g = gradient(p))
                for p in probes
        ]
        all(j -> all(isfinite, j.J), Js) ? Js : nothing
    catch err
        err isa InterruptException && rethrow()
        # Some outcomes cannot expose numeric parameters to ForwardDiff.
        nothing
    end
end

# Can structural parameters compensate the outcomes? With `is_spread` all of them count:
# otherwise a prior on V turns the ω of V * LogNormal(0, ω) into a parameter of the mean. For
# another one those `tied` by a prior, penalty or bound (one entry per column) do not count, it
# must not be tied itself, and extra_objective must not tell it from the others.
function _pooled_structurally_redundant(Js, cols, structural_cols, tied, is_spread)
    Js === nothing && return false
    any(j -> norm(j.J[:, cols]) > _pooled_zero_tol(j.J), Js) || return false
    is_spread && return _pooled_redundant(Js, cols, structural_cols)
    partners = filter(k -> !tied[k], structural_cols)
    return !any(tied[cols]) && _pooled_redundant(Js, cols, partners) &&
        !any(j -> _pooled_told_apart(j, cols, partners), Js)
end

# Does extra_objective change when the partners compensate `cols` in the data?
function _pooled_told_apart((; K, c, g), cols, partners)
    iszero(g) && return false
    coef = pinv(K[:, partners]; rtol = _POOLED_RANK_RTOL) * K[:, cols]
    coef[abs.(coef) .<= _POOLED_ZERO_RTOL] .= 0.0   # rounding
    gk = g ./ c
    total = abs.(gk[cols]) .+ abs.(coef)' * abs.(gk[partners])
    return any(abs.(gk[cols] .- coef' * gk[partners]) .> _POOLED_REDUNDANT_RTOL .* total)
end

# Transformed coordinates that a penalty or a prior pulls; a flat prior does not. By name, not by
# the gradient of the log prior: a probe can leave the support of a prior.
function _pooled_pulled(fe, ranges, penalty::NamedTuple, with_prior::Bool)
    pulled = fill(false, sum(length, values(ranges); init = 0))
    for (n, r) in ranges
        prior = with_prior ? getfield(get_priors(fe), n) : Priorless()
        flat = map(p -> p isa Union{Priorless, Uniform, Flat}, something(_element_priors(prior), [prior]))
        acts = .!flat .| (get(penalty, n, 0) .> 0)
        pulled[r] .= length(acts) == length(r) ? acts : any(acts)
    end
    return pulled
end

# ─── probe points ─────────────────────────────────────────────────────────────────

# Probe points on the transformed scale: the start point plus jittered points.
# Jitter every non-user-constant coordinate; retry with shrinking magnitude if the
# jittered point cannot evaluate the plug-ins (e.g. invalid distribution parameters
# on :identity scales).
function _pooled_probe_points(
        dm::DataModel, θ0_vec::Vector{Float64}, axs,
        inv_transform, strategies, jitter_idx::Vector{Int},
        n_probes::Int, rng::AbstractRNG
    )
    evaluable = function (vec)
        return try
            m = _pooled_stacked_means(
                dm, inv_transform(ComponentArray(vec, axs)), strategies
            )
            all(isfinite, m)
        catch
            false
        end
    end
    evaluable(θ0_vec) ||
        error(
        "Pooled: random-effect plug-in values cannot be evaluated at the initial " *
            "fixed effects. Check the @randomEffects distributions at the start values."
    )
    probes = [copy(θ0_vec)]
    for _ in 2:n_probes
        found = false
        for scale in (1.0, 0.5, 0.1, 0.01)
            cand = copy(θ0_vec)
            cand[jitter_idx] .+= scale .* (2 .* rand(rng, length(jitter_idx)) .- 1)
            if evaluable(cand)
                push!(probes, cand)
                found = true
                break
            end
        end
        # A failed jitter used to append a copy of the start point; duplicate rows make
        # the rank/collinearity tests see fewer distinct probes than they think (#229).
        found || continue
    end
    length(probes) == n_probes ||
        @warn "Pooled: only $(length(probes)) of $(n_probes) identifiability probe points could be evaluated; parameters are classified from fewer probes than requested."
    return probes
end

# ─── partition: free vs frozen ────────────────────────────────────────────────────
#
# A fixed effect appearing in an RE distribution is frozen only when it has no
# detectable likelihood contribution:
#  - structural use (formulas/DE/initialDE/preDE) → always free;
#  - nonzero plug-in mean-Jacobian at any probe   → free (it shifts η);
#  - zero mean-Jacobian at every probe            → dispersion candidate, frozen,
#    cross-checked against a spread measure (verification A);
#  - redundant given the kept set at every probe  → collinear, frozen (pivoted
#    greedy elimination in the order of `_pooled_spread_leverage`, on ties the parameter
#    declared later first), and so is one of the others that structural parameters compensate.
# Ties go to free: wrong-free is a flat direction, wrong-frozen is a silent bias.

function _pooled_partition(
        dm::DataModel, method, θ_user_t::ComponentArray,
        inv_transform, constants::NamedTuple, strategies,
        rng::AbstractRNG, cache, pulled, extra; quiet::Bool
    )
    model = get_model(dm)
    fe_names = get_names(get_fixed(model))
    re_syms = _pooled_re_dist_syms(model)
    structural = _pooled_structural_syms(model)
    force_free = Set(method.force_free)
    in_re = [n for n in fe_names if n in re_syms]
    structural_in_re = [n for n in in_re if n in structural]
    structural_free = [n for n in fe_names if n in structural && !haskey(constants, n)]
    candidates = [
        n
            for n in in_re
            if !(n in structural) && !haskey(constants, n) && !(n in force_free)
    ]

    base = (;
        candidates = Symbol[], frozen_dispersion = Symbol[], frozen_collinear = Symbol[],
        frozen_inert = Symbol[], frozen_unverified = Symbol[], weakly_identified = Symbol[],
        structural_in_re = structural_in_re, structural_free = structural_free, probe_failed = false,
        spread = nothing,
    )
    isempty(candidates) && return base

    axs = getaxes(θ_user_t)
    ranges = _pooled_param_ranges(θ_user_t, fe_names)
    θ0_vec = _pooled_flat(θ_user_t)
    jitter_idx = vcat([collect(ranges[n]) for n in fe_names if !haskey(constants, n)]...)
    probes = _pooled_probe_points(
        dm, θ0_vec, axs, inv_transform, strategies,
        jitter_idx, method.n_probes, rng
    )
    cand_idx = vcat([collect(ranges[n]) for n in candidates]...)
    rel = Dict{Symbol, UnitRange{Int}}()
    off = 0
    for n in candidates
        l = length(ranges[n])
        rel[n] = (off + 1):(off + l)
        off += l
    end

    mean_stack = (θu, slots...) -> _pooled_stacked_means(dm, θu, strategies, slots...)
    Js_mean = try
        all_J = [
            _pooled_jacobians(mean_stack, p, axs, inv_transform, cand_idx)
                for p in probes
        ]
        usable = [j for j in all_J if all(isfinite, j.J)]
        isempty(usable) ? nothing : usable
    catch
        nothing
    end
    if Js_mean === nothing
        # Plug-in not ForwardDiff-probeable (e.g. a numerically-inverted median).
        # Conservatively freeze all candidates; the objective-invariance check
        # (value-level, no duals) rescues any that do reach the likelihood.
        return (;
            candidates = candidates, frozen_dispersion = copy(candidates),
            frozen_collinear = Symbol[], frozen_inert = Symbol[],
            frozen_unverified = copy(candidates), weakly_identified = Symbol[],
            structural_in_re = structural_in_re, structural_free = structural_free, probe_failed = true,
            spread = nothing,
        )
    end

    # zero-block detection: dead at EVERY probe → dispersion candidate
    Js = [j.J for j in Js_mean]
    frozen_dispersion = Symbol[]
    for n in candidates
        dead = all(norm(J[:, rel[n]]) <= _pooled_zero_tol(J) for J in Js)
        dead && push!(frozen_dispersion, n)
    end

    # verification A: a frozen candidate should provably move a spread measure
    frozen_inert = Symbol[]
    frozen_unverified = Symbol[]
    if !isempty(frozen_dispersion)
        kinds = _pooled_spread_kinds(dm, inv_transform(θ_user_t))
        spread_stack = θu -> _pooled_stacked_spreads(dm, θu, kinds)
        frozen_idx = vcat([collect(ranges[n]) for n in frozen_dispersion]...)
        rel_frozen = Dict{Symbol, UnitRange{Int}}()
        off = 0
        for n in frozen_dispersion
            l = length(ranges[n])
            rel_frozen[n] = (off + 1):(off + l)
            off += l
        end
        Js_spread = try
            all_J = [
                _pooled_coord_jacobian(
                        spread_stack, p, axs, inv_transform, frozen_idx
                    )
                    for p in probes
            ]
            usable = [J for J in all_J if all(isfinite, J)]
            isempty(usable) ? nothing : usable
        catch
            nothing
        end
        if Js_spread === nothing || all(size(J, 1) == 0 for J in Js_spread)
            append!(frozen_unverified, frozen_dispersion)
        else
            re_syms_nt = get_re_syms(get_random(model))
            re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
            for n in frozen_dispersion
                moves_spread = any(
                    norm(J[:, rel_frozen[n]]) > _pooled_zero_tol(J)
                        for J in Js_spread
                )
                moves_spread && continue
                # parameter moves neither plug-in nor spread — inert if some RE
                # using it has an available spread measure, otherwise unverified
                has_measure = any(
                    kinds[ri] !== :none && n in re_syms_nt[re]
                        for (ri, re) in enumerate(re_names)
                )
                push!(has_measure ? frozen_inert : frozen_unverified, n)
            end
        end
        if !isempty(frozen_inert)
            @warn "Pooled: parameter(s) $(join(frozen_inert, ", ")) have no detectable " *
                "influence on the random-effect distributions (neither plug-in value " *
                "nor spread). They are held constant — check the model specification."
        end
    end

    # collinearity: greedy redundancy elimination over the remaining candidates
    nonzero = [n for n in candidates if !(n in frozen_dispersion)]
    frozen_collinear = Symbol[]
    spread = isempty(nonzero) ? nothing :
        _pooled_spread_leverage(dm, strategies, probes[1], axs, inv_transform, cand_idx, rel)
    if method.identifiable_only && !isempty(nonzero)
        kept = nonzero
        redundant(n, others) = _pooled_redundant(Js_mean, rel[n], reduce(vcat, (rel[k] for k in others); init = Int[]))
        if any(n -> redundant(n, setdiff(kept, (n,))), kept)
            for n in sort(reverse(kept); by = n -> spread[n].leverage, rev = true)
                others = setdiff(kept, (n,))
                redundant(n, others) || continue
                push!(frozen_collinear, n)
                kept = others
            end
        end
        structural_idx = reduce(vcat, (ranges[n] for n in structural_free); init = Int[])
        Js_outcome = _pooled_outcome_jacobians(
            dm, strategies, cache, probes, axs, inv_transform, cand_idx, structural_idx, extra
        )
        structural_cols = (length(cand_idx) + 1):(length(cand_idx) + length(structural_idx))
        tied = pulled[vcat(cand_idx, structural_idx)]
        compensated = filter(kept) do n
            _pooled_structurally_redundant(Js_outcome, rel[n], structural_cols, tied, _pooled_is_spread(spread[n]))
        end
        # A typical value held for a parameter outside 0 <= scale <= 1, as the V of LogNormal(log(V) - ω^2, ω)
        # from ω = 0.84 on. Not reversed: the order would then also change for Gamma(α, θ).
        for n in frozen_collinear, m in setdiff(kept, compensated)
            quiet && break   # pre-fit of pooled_init
            (_pooled_is_spread(spread[n]) || all(s -> 0 <= s <= 1 + _POOLED_REDUNDANT_RTOL, spread[m].scales)) && continue
            redundant(n, setdiff(kept, (m,))) && continue
            @warn "Pooled: $(n) is held at its start value and $(m) is fitted to the mean of the random " *
                "effects instead, although it also changes their spread. The estimate of $(m) is then no " *
                "measure of the spread, and the fit can be poor. Fix $(m) with `constants` to estimate $(n)."
        end
        prepend!(frozen_collinear, compensated)
    end

    # multi-coordinate blocks that stay free but are internally rank-deficient at
    # every probe (e.g. flow parameters identified only through a d-dim mean)
    weakly_identified = Symbol[]
    for n in nonzero
        n in frozen_collinear && continue
        ncoords = length(rel[n])
        ncoords > 1 || continue
        max_rank = maximum(rank(J[:, rel[n]]; rtol = _POOLED_RANK_RTOL) for J in Js)
        max_rank < ncoords && push!(weakly_identified, n)
    end

    return (;
        candidates = candidates, frozen_dispersion = frozen_dispersion,
        frozen_collinear = frozen_collinear, frozen_inert = frozen_inert,
        frozen_unverified = frozen_unverified, weakly_identified = weakly_identified,
        structural_in_re = structural_in_re, structural_free = structural_free, probe_failed = false,
        spread = spread,
    )
end

# ─── verification B: end-to-end objective invariance ─────────────────────────────
#
# Ground truth for "no likelihood contribution": perturb all dispersion-frozen
# coordinates jointly (random signs, two magnitudes, transformed scale) and assert
# the data log-likelihood is unchanged. Catches both coincidental zero sensitivities
# and bugs in the detection chain. Collinear-frozen parameters are excluded — they
# legitimately move the objective and are frozen for redundancy, not deadness.
function _pooled_invariance_filter(
        nll_recompute, θ0_vec::Vector{Float64},
        ranges, frozen::Vector{Symbol}, rng::AbstractRNG
    )
    isempty(frozen) && return frozen, Symbol[]
    base = nll_recompute(θ0_vec)
    isfinite(base) || return frozen, Symbol[]   # cannot verify at a non-finite start
    tol = 1.0e-8 * max(1.0, abs(base))
    coords = vcat([collect(ranges[n]) for n in frozen]...)
    invariant = function (idx)
        for δ in (1.0e-3, 0.5)
            pert = copy(θ0_vec)
            signs = ifelse.(rand(rng, length(idx)) .< 0.5, -1.0, 1.0)
            pert[idx] .+= δ .* signs
            v = nll_recompute(pert)
            (isfinite(v) && abs(v - base) <= tol) || return false
        end
        return true
    end
    invariant(coords) && return frozen, Symbol[]
    # the joint check tripped — test parameters individually
    culprits = Symbol[]
    for n in frozen
        invariant(collect(ranges[n])) || push!(culprits, n)
    end
    isempty(culprits) && (culprits = copy(frozen))  # joint-only effect: unfreeze all
    return setdiff(frozen, culprits), culprits
end

# ─── post-fit sensitivity re-check ────────────────────────────────────────────────

function _pooled_on_bound(θ_vec, fit_bounds)
    return map(_pooled_flat(fit_bounds.lb), _pooled_flat(fit_bounds.ub), θ_vec) do lo, hi, x
        any(b -> isapprox(x, b; atol = 1.0e-6, rtol = 1.0e-6), (lo, hi))
    end
end

function _pooled_postfit_violations(
        dm::DataModel, θ_hat_t::ComponentArray,
        inv_transform, strategies, ranges, part,
        frozen_dispersion::Vector{Symbol},
        frozen_collinear::Vector{Symbol}, cache, pulled, extra, fit_bounds
    )
    (isempty(frozen_dispersion) && isempty(frozen_collinear)) && return Symbol[]
    candidates = part.candidates
    axs = getaxes(θ_hat_t)
    θhat_vec = _pooled_flat(θ_hat_t)
    cand_idx = vcat([collect(ranges[n]) for n in candidates]...)
    rel = Dict{Symbol, UnitRange{Int}}()
    off = 0
    for n in candidates
        l = length(ranges[n])
        rel[n] = (off + 1):(off + l)
        off += l
    end
    mean_stack = (θu, slots...) -> _pooled_stacked_means(dm, θu, strategies, slots...)
    Js_mean = try
        [_pooled_jacobians(mean_stack, θhat_vec, axs, inv_transform, cand_idx)]
    catch
        return Symbol[]
    end
    J = only(Js_mean).J
    all(isfinite, J) || return Symbol[]
    tol = _pooled_zero_tol(J)
    viol = Symbol[]
    for n in frozen_dispersion
        norm(J[:, rel[n]]) > tol && push!(viol, n)
    end
    if !isempty(frozen_collinear)
        kept = [
            n
                for n in candidates
                if !(n in frozen_dispersion) && !(n in frozen_collinear)
        ]
        # A partner on its bound cannot compensate any more. The ω of LogNormal(log(V), ω) stays held even
        # so: V scales the random effect, ω does not. Of Beta(α, β) neither does, so the held one matters
        # (its scale is at most 1, for the ω of a truncated Normal(μ, ω) with μ > 0 it is larger).
        on_bound = _pooled_on_bound(θhat_vec, fit_bounds)
        is_spread(n) = _pooled_is_spread(part.spread[n])
        function redundant(n)
            matters(m) = !is_spread(n) || is_spread(m) && all(<=(1 + _POOLED_REDUNDANT_RTOL), part.spread[n].scales)
            cols = [k for m in kept for k in rel[m] if !(on_bound[cand_idx[k]] && matters(m))]
            return _pooled_redundant(Js_mean, rel[n], cols)
        end
        needs_outcome = filter(!redundant, frozen_collinear)
        isempty(needs_outcome) && return viol
        structural_idx = reduce(vcat, (ranges[n] for n in part.structural_free); init = Int[])
        structural_cols = (length(cand_idx) + 1):(length(cand_idx) + length(structural_idx))
        tied = vcat(pulled[cand_idx], (pulled .| on_bound)[structural_idx])
        Js_outcome = _pooled_outcome_jacobians(
            dm, strategies, cache, [θhat_vec], axs, inv_transform, cand_idx, structural_idx, extra
        )
        # of parameters collinear with each other test the typical value, not its ω
        for n in sort(needs_outcome; by = n -> part.spread[n].leverage)
            redundant(n) && continue
            push!(kept, n)
            _pooled_structurally_redundant(Js_outcome, rel[n], structural_cols, tied, is_spread(n)) ||
                push!(viol, n)
        end
    end
    return viol
end

# Stored plug-in η of a Pooled fit for the individuals of `dm`, matched by individual ID.
# Fits that store no IDs (saved before they were, or from `build_fit_result`) take them from
# the attached DataModel, else match by position.
function _pooled_eta_vec(dm::DataModel, res::FitResult)
    r = get_result(res)
    η = get_eta_vec(r)
    notes = get_notes(r)
    dm_fit = get_data_model(res)
    ids = if notes isa NamedTuple && haskey(notes, :individual_ids)
        notes.individual_ids
    elseif dm_fit !== nothing
        [_individual_id(dm_fit, i) for i in eachindex(get_individuals(dm_fit))]
    else
        nothing
    end
    n = length(get_individuals(dm))
    if ids === nothing
        length(η) == n || throw(
            ArgumentError("The Pooled fit stores random effects for $(length(η)) individuals, but the DataModel has $(n), and the fit stores no individual IDs to match them.")
        )
        return η
    end
    pos = Dict(zip(ids, eachindex(η)))
    return map(1:n) do i
        id = _individual_id(dm, i)
        j = get(pos, id, 0)
        j == 0 && throw(
            ArgumentError("Individual $(repr(id)) of the DataModel was not in the data of the Pooled fit, so the fit stores no random effects for it.")
        )
        η[j]
    end
end

# ─── convert per-individual η to per-level DataFrames ────────────────────────────

function _pooled_re_dataframes(
        dm::DataModel, η_vec::Vector{<:ComponentArray};
        flatten::Bool = true
    )
    lp_cache = get_laplace_cache(get_re_group_info(dm))
    lp_cache === nothing && return NamedTuple()
    re_names = get_re_names(lp_cache)
    isempty(re_names) && return NamedTuple()
    re_groups = get_re_groups(get_random(get_model(dm)))

    # (ri, lvl_id) → (first individual with that level, its position within that
    # individual's levels — crossed designs put several levels on one individual)
    level_to_ind = Dict{Tuple{Int, Int}, Tuple{Int, Int}}()
    for i in 1:length(η_vec)
        for ri in 1:length(re_names)
            for (pos, lvl) in enumerate(get_ind_level_ids(lp_cache)[i][ri])
                key = (ri, lvl)
                haskey(level_to_ind, key) || (level_to_ind[key] = (i, pos))
            end
        end
    end

    out_pairs = Pair{Symbol, Any}[]
    for (ri, re) in enumerate(re_names)
        col = getfield(re_groups, re)
        levels_all = get_re_index(lp_cache)[ri].levels
        dim = get_dims(lp_cache)[ri]

        rows = Any[]
        vals_flat = Vector{Vector{Any}}()
        for (lvl_id, lvl_val) in enumerate(levels_all)
            i, pos = get(level_to_ind, (ri, lvl_id), (0, 0))
            i == 0 && continue
            comp = getproperty(η_vec[i], re)
            nlev = length(get_ind_level_ids(lp_cache)[i][ri])
            val = nlev == 1 ? comp : comp[pos]
            push!(rows, lvl_val)
            if flatten
                push!(vals_flat, val isa Number ? [val] : collect(vec(val)))
            else
                push!(vals_flat, [val])
            end
        end

        if flatten
            names = flatten_re_names(re, zeros(dim))
            df = DataFrame(col => rows)
            for j in 1:length(names)
                df[!, names[j]] = [vals_flat[k][j] for k in 1:length(vals_flat)]
            end
            push!(out_pairs, re => df)
        else
            push!(
                out_pairs,
                re => DataFrame(col => rows, :value => [v[1] for v in vals_flat])
            )
        end
    end
    return NamedTuple(out_pairs)
end

# ─── shared inner fit ─────────────────────────────────────────────────────────────

function _fit_pooled(
        dm::DataModel, method;
        constants::NamedTuple,
        penalty::NamedTuple,
        ode_args::Tuple,
        ode_kwargs::NamedTuple,
        serialization::SciMLBase.EnsembleAlgorithm,
        add_term,
        rng::AbstractRNG,
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true,
        fit_args::Tuple = (),
        extra_objective = nothing,
        freeze_on_data_only::Bool = false,
        twin = nothing
    )
    serialization = _ad_serialization(method.adtype, serialization)
    model = get_model(dm)
    fe = get_fixed(model)
    fixed_names = get_names(fe)
    isempty(fixed_names) && error("This method requires at least one fixed effect.")
    fixed_set = Set(fixed_names)
    _validate_constant_names(fixed_set, constants)
    for name in method.force_free
        name in fixed_set || error("Unknown force_free parameter $(name).")
        haskey(constants, name) &&
            error("Parameter $(name) cannot be both in constants and force_free.")
    end
    all(name in keys(constants) for name in fixed_names) &&
        error("Pooled() has no free fixed effects to optimize.")

    θ0_u = get_θ0_untransformed(fe)
    if theta_0_untransformed !== nothing
        for n in fixed_names
            hasproperty(theta_0_untransformed, n) ||
                error("theta_0_untransformed is missing parameter $(n).")
        end
        θ0_u = theta_0_untransformed
    end

    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ_user_u = deepcopy(θ0_u)
    _apply_constants!(θ_user_u, constants)
    θ_user_t = transform(θ_user_u)
    axs_full = getaxes(θ_user_t)
    ranges = _pooled_param_ranges(θ_user_t, fixed_names)

    re_dist_syms = _pooled_re_dist_syms(model)
    strategies = _pooled_plugin_strategies(
        dm, θ_user_u;
        mc_draws = method.mc_draws, rng = rng
    )
    for (re, strat) in zip(get_re_names(get_laplace_cache(get_re_group_info(dm))), strategies)
        strat === :zero &&
            @warn "Pooled: the distribution of random effect $(re) has neither a finite mean nor a " *
            "finite median at the start values. The plug-in is constant zero; its distribution " *
            "parameters cannot be estimated by Pooled()."
    end
    strategies = _pooled_dual_safe_strategies(
        dm, θ_user_u, θ_user_t, inv_transform,
        strategies, method.mc_draws, rng
    )
    cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true
    )
    # `precision = Float32` (#412): only the optimization runs on the Float32 twin; the
    # freezing analysis compares values below Float32 resolution and stays in Float64.
    fit_cache = twin === nothing ? cache : build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true, _twin = twin
        )
    # the pooled_init pre-fit freezes on the data only
    pulled = _pooled_pulled(
        fe, ranges, freeze_on_data_only ? NamedTuple() : penalty, method isa PooledMap && !freeze_on_data_only
    )
    extra = freeze_on_data_only ? nothing : extra_objective
    part = _pooled_partition(
        dm, method, θ_user_t, inv_transform, constants,
        strategies, rng, cache, pulled, extra; quiet = freeze_on_data_only
    )

    # data nll with η recomputed from θ — used by verification B (always the
    # recompute path, so frozen parameters are genuinely exercised through η)
    nll_recompute = function (θt_vec::Vector{Float64})
        θt = ComponentArray(θt_vec, axs_full)
        θu = inv_transform(θt)
        ηv = try
            _compute_pooled_etas(dm, θu, strategies)
        catch
            return Inf
        end
        ll = loglikelihood(dm, θu, ηv; cache = cache, serialization = serialization)
        ll == -Inf && return Inf
        freeze_on_data_only && return -ll
        # user terms on a dispersion parameter keep it free; the PooledMap prior does not
        # (documented constant offset)
        user = _penalty_value(θu, penalty) +
            (extra_objective === nothing ? 0.0 : extra_objective(θu))
        return -ll + user
    end

    frozen_dispersion, unfrozen_by_invariance = _pooled_invariance_filter(
        nll_recompute, _pooled_flat(θ_user_t), ranges,
        part.frozen_dispersion, rng
    )
    frozen_inert = [n for n in part.frozen_inert if n in frozen_dispersion]
    frozen_unverified = [n for n in part.frozen_unverified if n in frozen_dispersion]
    frozen_collinear = copy(part.frozen_collinear)

    # A plain-vector bound is ordered over the free parameters before the auto-freeze, which
    # the user cannot predict; the post-freeze length is still accepted.
    user_lb = _pooled_vector_bound(dm, method.lb, constants)
    user_ub = _pooled_vector_bound(dm, method.ub, constants)

    # ── optimization (with optional post-fit unfreeze-and-continue rounds) ──
    max_rounds = method.refreeze_check === :refit ? 3 : 1
    θ_round_u = θ0_u
    unfrozen_postfit = Symbol[]
    postfit_violations = Symbol[]
    local sol, θ_hat_t, θ_hat_u, merged_constants, fit_bounds, post
    for round in 1:max_rounds
        auto_constants = NamedTuple(
            n => getproperty(θ0_u, n)
                for n in vcat(frozen_dispersion, frozen_collinear)
        )
        merged_constants = merge(auto_constants, constants)  # user constants win
        all(name in keys(merged_constants) for name in fixed_names) &&
            error(
            "Pooled() has no free fixed effects to optimize (all are RE " *
                "distribution parameters with no likelihood contribution). Add at " *
                "least one fixed effect in @formulas or @DifferentialEquation."
        )
        sol, θ_hat_t, θ_hat_u, fit_bounds, post = _pooled_solve(
            dm, method, θ_round_u, merged_constants,
            penalty, add_term, fit_cache, serialization,
            strategies, re_dist_syms, fe,
            transform, inv_transform;
            info_bounds = (round == 1) && !isempty(keys(constants)),
            lb = user_lb, ub = user_ub
        )
        postfit_violations = _pooled_postfit_violations(
            dm, θ_hat_t, inv_transform,
            strategies, ranges, part,
            frozen_dispersion,
            frozen_collinear, cache, pulled, extra, fit_bounds
        )
        (isempty(postfit_violations) || method.refreeze_check === :warn) && break
        round == max_rounds && break
        # :refit — unfreeze violators and continue from the current optimum
        append!(unfrozen_postfit, postfit_violations)
        frozen_dispersion = setdiff(frozen_dispersion, postfit_violations)
        frozen_collinear = setdiff(frozen_collinear, postfit_violations)
        frozen_inert = setdiff(frozen_inert, postfit_violations)
        frozen_unverified = setdiff(frozen_unverified, postfit_violations)
        # Fminbox hardly leaves a bound: coordinates that ended there continue from their start value
        θ_hat_vec = _pooled_flat(θ_hat_t)
        θ_next = ifelse.(_pooled_on_bound(θ_hat_vec, fit_bounds), _pooled_flat(θ_user_t), θ_hat_vec)
        θ_round_u = inv_transform(ComponentArray(θ_next, axs_full))
    end
    # not from the pooled_init pre-fit: its estimate is only a start, and the advice is for Pooled
    if !isempty(postfit_violations) && method.refreeze_check === :warn && !freeze_on_data_only
        @warn "Pooled: frozen parameter(s) $(join(postfit_violations, ", ")) matter at the " *
            "optimum: no free parameter can compensate them there, for example because it " *
            "lies on a bound. The estimates can be far from the best fit. Consider refitting " *
            "with refreeze_check=:refit or force_free."
    end

    # The up-front gate only sees user `constants`; auto-freezing can demote the last
    # prior-bearing parameter, leaving the MAP term a constant offset (a plain Pooled fit).
    if method isa PooledMap && !_has_fixed_priors(fe, merged_constants)
        @warn "PooledMap: every prior-bearing fixed effect was frozen, so the MAP " *
            "penalty is constant and this fit is equivalent to Pooled(). Use " *
            "force_free to keep a prior-bearing parameter free."
    end

    # The prior support is part of the optimizer box (#525): name an estimate on its edge.
    if method isa PooledMap
        free = [n for n in fixed_names if !(n in keys(merged_constants))]
        for (name, side, edge) in _prior_edge_estimates(fe, free, θ_hat_t, θ_hat_u; ignore_model_bounds = method.ignore_model_bounds)
            @warn "PooledMap: the estimate of $(name) lies on the $(side) edge ($(edge)) of the support of its prior. The posterior mode is on the boundary of the prior support, so the gradient is not zero there."
        end
    end

    η_hat = _compute_pooled_etas(dm, θ_hat_u, strategies)

    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    notes = (;
        plugin = NamedTuple{Tuple(re_names)}(Tuple(map(_pooled_plugin_label, strategies))),
        structural_in_re = Tuple(part.structural_in_re),
        frozen_dispersion = Tuple(frozen_dispersion),
        frozen_collinear = Tuple(frozen_collinear),
        frozen_inert = Tuple(frozen_inert),
        frozen_unverified = Tuple(frozen_unverified),
        weakly_identified = Tuple(part.weakly_identified),
        unfrozen_by_invariance = Tuple(unfrozen_by_invariance),
        unfrozen_postfit = Tuple(unfrozen_postfit),
        postfit_violations = Tuple(postfit_violations),
        probe_failed = part.probe_failed,
        individual_ids = [_individual_id(dm, i) for i in eachindex(get_individuals(dm))],
    )

    isfinite(sol.objective) ||
        _warn_nonfinite_fit(dm, θ_hat_u, string(nameof(typeof(method))))
    niter = hasproperty(sol, :stats) && hasproperty(sol.stats, :iterations) ?
        sol.stats.iterations : missing
    converged = sol.retcode == SciMLBase.ReturnCode.Success
    # Not on the pooled_init pre-fit, which returns only its estimate. No θt_start/θt_hat:
    # dispersion parameters are frozen by design, which the RE-scale rule would flag.
    if !freeze_on_data_only
        obj_z = z -> post.obj(z, nothing)
        converged = _postfit_converged(
            converged, string(nameof(typeof(method))), dm, post.opt;
            niter = niter, f = obj_z, g = z -> _objective_gradient(post.obj, z), z = sol.u,
            lb = post.use_bounds ? post.lb : nothing, ub = post.use_bounds ? post.ub : nothing
        )
    end
    summary = FitSummary(
        sol.objective, converged, FitParameters(θ_hat_t, θ_hat_u), NamedTuple()
    )
    diag = FitDiagnostics(
        (;), (optimizer = method.optimizer,), (retcode = sol.retcode,), NamedTuple()
    )
    raw = hasproperty(sol, :original) ? sol.original : sol
    result = PooledResult(sol, sol.objective, niter, raw, notes, η_hat, strategies)
    # A frozen start as the fit used it: the transform gives a covariance its declared structure.
    used = NamedTuple(n => getproperty(θ_hat_u, n) for n in keys(merged_constants) if !haskey(constants, n))
    fit_kwargs = (
        constants = merge(merged_constants, used),
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model,
        extra_objective = extra_objective,
        fit_bounds = fit_bounds,
    )
    return FitResult(
        method, result, summary, diag,
        store_data_model ? dm : nothing, fit_args, fit_kwargs
    )
end

# One optimization pass over the free fixed effects, with η either recomputed from θ
# at every objective evaluation (when a free parameter feeds an RE distribution) or
# precomputed once (fast path — plug-ins cannot move).
function _pooled_solve(
        dm::DataModel, method, θ_start_u::ComponentArray,
        merged_constants::NamedTuple, penalty::NamedTuple, add_term,
        cache, serialization, strategies, re_dist_syms, fe,
        transform, inv_transform; info_bounds::Bool = true,
        lb = method.lb, ub = method.ub
    )
    fixed_names = get_names(fe)
    free_names = [n for n in fixed_names if !(n in keys(merged_constants))]

    θ_const_u = deepcopy(θ_start_u)
    _apply_constants!(θ_const_u, merged_constants)
    _check_add_term_at_start(add_term, θ_const_u)
    θ_const_t = transform(θ_const_u)
    θ0_t = transform(θ_start_u)

    recompute_eta = any(n in re_dist_syms for n in free_names)
    layout = _pooled_eta_layout(dm)
    η_fixed = recompute_eta ? nothing : _compute_pooled_etas(dm, θ_const_u, strategies, layout)

    θ0_free_t = ComponentArray(
        NamedTuple{Tuple(free_names)}(
            Tuple(getproperty(θ0_t, n) for n in free_names)
        )
    )
    axs = getaxes(θ0_free_t)

    free_idx = _free_idx(θ_const_t, θ0_free_t)
    θ_const_t_vec = collect(θ_const_t)
    axs_full = getaxes(θ_const_t)
    # Built here, not in `_fit_pooled`: the refit loop re-derives the free set each round, so a
    # hoisted scale vector would be stale from round 2 and silently misaligned against the
    # coordinates. The frozen-set DETECTION above stays on raw transformed coordinates - scaling
    # it would change which parameters get frozen, which is a semantic change, not a port.
    θ0_pc, s_pc, _θt_from_z, _z_from_θt = _precondition_maps(
        get_model(dm), free_names, θ0_free_t, axs, _precondition_on(method)
    )
    function obj(z, p)
        θt_full = _merge_free_into_full(θ_const_t_vec, free_idx, θ0_pc, s_pc, z, axs_full)
        T = eltype(θt_full)
        infT = convert(T, Inf)
        θu = inv_transform(θt_full)
        add = add_term(θu)
        isinf(add) && return infT
        η_loc = if recompute_eta
            try
                _compute_pooled_etas(dm, θu, strategies, layout, _split_tab(p))
            catch
                return infT
            end
        else
            η_fixed
        end
        ll = _loglikelihood_indices(
            dm, θu, η_loc, Base.OneTo(length(get_individuals(dm)));
            cache = cache, serialization = serialization, stab = _split_tab(p)
        )
        ll == -Inf && return infT
        return -ll + _penalty_value(θu, penalty) + add
    end

    _require_enzyme_backend(method.adtype)
    θu_of(z) = inv_transform(_merge_free_into_full(θ_const_t_vec, free_idx, θ0_pc, s_pc, z, axs_full))
    optf = _xsplit_optf(
        obj, method.adtype,
        _xsplit_setup(
            θu_of, dm, cache, Returns(eachindex(get_individuals(dm))), method.adtype, length(θ0_free_t)
        );
        hess_prototype = _hess_prototype(method.optimizer)
    )
    lb, ub, use_bounds, θ0_init = _resolve_optim_bounds(
        fe, free_names, θ0_free_t, method.optimizer, lb, ub, merged_constants;
        ignore_model_bounds = method.ignore_model_bounds, emit_info = info_bounds,
        method_label = string(nameof(typeof(method))), prior_support = method isa PooledMap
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
    sol = Optimization.solve(prob, opt_use; method.optim_kwargs...)

    θ_hat_t_raw = _θt_from_z(sol.u)
    θ_hat_t_free = θ_hat_t_raw isa ComponentArray ?
        θ_hat_t_raw : ComponentArray(θ_hat_t_raw, axs)
    T = eltype(θ_hat_t_free)
    θ_hat_t = ComponentArray(T.(θ_const_t), getaxes(θ_const_t))
    for name in free_names
        setproperty!(θ_hat_t, name, getproperty(θ_hat_t_free, name))
    end
    θ_hat_u = inv_transform(θ_hat_t)
    post = (; obj = obj, opt = opt_use, lb = lb_z, ub = ub_z, use_bounds = use_bounds)
    return sol, θ_hat_t, θ_hat_u, fit_bounds, post
end

# ─── pooled warm-start initialization (fit_model's pooled_init option) ────────────

_default_pooled_init_method() = Pooled(; optim_kwargs = (; maxiters = 50))

# The default pre-fit searches the same box as the main fit: the main method's `lb`/`ub`
# and `ignore_model_bounds`, when it has them. A plain-vector bound is ordered over the
# main fit's free parameters, and the pre-fit frees fewer (it freezes dispersion
# parameters), so it is re-keyed by name first. With a box, Optimization.jl wraps LBFGS
# in Fminbox, where `maxiters` counts barrier rounds of up to 1000 LBFGS iterations each,
# so the budget of 50 LBFGS iterations is split as 5 rounds of 10.
function _default_pooled_init_method(dm::DataModel, method, constants::NamedTuple)
    lb = hasproperty(method, :lb) ? method.lb : nothing
    ub = hasproperty(method, :ub) ? method.ub : nothing
    ignore = hasproperty(method, :ignore_model_bounds) && method.ignore_model_bounds
    lo, hi = get_bounds_transformed(get_fixed(get_model(dm)))
    boxed = lb !== nothing || ub !== nothing ||
        (!ignore && !(all(isinf, lo) && all(isinf, hi)))
    return Pooled(;
        optim_kwargs = boxed ? (; maxiters = 5, local_maxiters = 10) : (; maxiters = 50),
        ignore_model_bounds = ignore,
        lb = _bound_by_name(dm, lb, constants), ub = _bound_by_name(dm, ub, constants)
    )
end

function _bound_by_name(dm::DataModel, b, constants::NamedTuple)
    (b === nothing || b isa ComponentArray || b isa NamedTuple) && return b
    fe = get_fixed(get_model(dm))
    free = [n for n in get_names(fe) if !haskey(constants, n)]
    θt = _ca_subset(get_transform(fe)(get_θ0_untransformed(fe)), free)
    v = b isa Number ? [b] : collect(b)
    # other orderings are not known here: the pre-fit then uses the declared bounds, and
    # the main fit clamps its start into its own box
    length(v) == length(θt) || return nothing
    return ComponentArray(v, getaxes(θt))
end

function _pooled_vector_bound(dm::DataModel, b, constants::NamedTuple)
    (b isa AbstractVector && !(b isa ComponentArray)) || return b
    named = _bound_by_name(dm, b, constants)
    return named === nothing ? b : named
end

# Resolve fit_model's `pooled_init` option: run a quick Pooled pre-fit and return its
# untransformed estimate as the starting point for the actual fit. The pre-fit
# inherits the shared fit keywords from the main call; `fit_options` overrides them.
# A failing pre-fit falls back to the unmodified starting point with a warning.
function _pooled_init_theta(
        dm::DataModel, method, pooled_init,
        fit_options::NamedTuple, kwargs_nt::NamedTuple
    )
    (method isa Pooled || method isa PooledMap) &&
        error("pooled_init is not supported when the fitted method is Pooled/PooledMap.")
    isempty(get_re_names(get_random(get_model(dm)))) &&
        error("pooled_init requires a model with random effects.")
    pooled_method = if pooled_init === true
        _default_pooled_init_method(dm, method, get(kwargs_nt, :constants, NamedTuple()))
    elseif pooled_init isa Pooled || pooled_init isa PooledMap || pooled_init isa SAEM
        pooled_init
    else
        error("pooled_init must be false, true, or a Pooled/PooledMap/SAEM instance.")
    end
    base = (;
        constants = get(kwargs_nt, :constants, NamedTuple()),
        penalty = get(kwargs_nt, :penalty, NamedTuple()),
        extra_objective = get(kwargs_nt, :extra_objective, nothing),
        ode_args = get(kwargs_nt, :ode_args, ()),
        ode_kwargs = get(kwargs_nt, :ode_kwargs, NamedTuple()),
        serialization = get(kwargs_nt, :serialization, EnsembleThreads()),
        theta_0_untransformed = get(kwargs_nt, :theta_0_untransformed, nothing),
        store_data_model = false,
        # A penalty on a dispersion parameter would otherwise unfreeze it, and the pooled
        # data term carries no information on it: the pre-fit drives it towards 0, a
        # stationary point of the marginal likelihood of the main fit.
        _freeze_on_data_only = true,
    )
    haskey(kwargs_nt, :rng) && (base = merge(base, (rng = kwargs_nt.rng,)))
    # an SAEM pre-fit estimates the random-effect parameters itself: nothing to freeze
    pooled_method isa SAEM && (base = Base.structdiff(base, NamedTuple{(:_freeze_on_data_only,)}))
    pooled_kwargs = merge(base, fit_options)
    res = try
        _fit_model(dm, pooled_method; pooled_kwargs...)
    catch err
        err isa InterruptException && rethrow()
        @warn "pooled_init pre-fit failed; starting the fit from the unmodified " *
            "initial values." exception = err
        return base.theta_0_untransformed
    end
    return get_params(res; scale = :untransformed)
end

# ─── fit_model dispatches ────────────────────────────────────────────────────────

function _fit_model(
        dm::DataModel, method::Pooled, args...;
        constants::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true,
        _freeze_on_data_only::Bool = false,
        _float32_twin = nothing
    )
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && error(
        "Pooled() requires a model with random effects. " *
            "Use MLE() for fixed-effects-only models."
    )
    return _fit_pooled(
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
        extra_objective = extra_objective,
        freeze_on_data_only = _freeze_on_data_only,
        twin = _float32_twin
    )
end

function _fit_model(
        dm::DataModel, method::PooledMap, args...;
        constants::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true,
        _freeze_on_data_only::Bool = false,
        _float32_twin = nothing
    )
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && error(
        "PooledMap() requires a model with random effects. " *
            "Use MAP() for fixed-effects-only models."
    )

    fe = get_fixed(get_model(dm))
    has_prior = _has_fixed_priors(fe, constants)
    has_prior ||
        error(
        "PooledMap() requires priors on free fixed effects. Define priors in " *
            "@fixedEffects (e.g. RealNumber(...; prior=Normal(...))) or use Pooled() instead."
    )
    _warn_unbounded_prior_at_bounds(fe; ignore_model_bounds = method.ignore_model_bounds)

    return _fit_pooled(
        dm, method;
        constants = constants,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        add_term = _combine_add_terms(_MAPTerm(fe), extra_objective),
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model,
        fit_args = args,
        extra_objective = extra_objective,
        freeze_on_data_only = _freeze_on_data_only,
        twin = _float32_twin
    )
end
