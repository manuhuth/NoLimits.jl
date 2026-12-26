# ghquadrature.jl
# GHQuadrature <: FittingMethod: Smolyak sparse-grid quadrature for NLME.

export GHQuadrature
export GHQuadratureResult

using Optimization
using OptimizationOptimJL
using SciMLBase
using ComponentArrays
using Random
using LineSearches
using Logging: Logging

# ---------------------------------------------------------------------------
# Fitting method struct
# ---------------------------------------------------------------------------

"""
    GHQuadrature(; level, optimizer, optim_kwargs, adtype,
                 inner_options, inner_optimizer, inner_kwargs, inner_adtype,
                 inner_grad_tol, multistart_options, multistart_n, multistart_k,
                 multistart_grad_tol, multistart_max_rounds, multistart_sampling,
                 lb, ub, ignore_model_bounds, precondition, scale_fallback,
                 jitter, max_tries, jitter_growth, adaptive_jitter, jitter_scale,
                 laplace_start) <: FittingMethod

Sparse-grid (Smolyak) quadrature for NLME marginal likelihood estimation.

Approximates the batch marginal likelihood via

    log L_batch ≈ signed_logsumexp_r [ log|W_r| + Σᵢ ℓᵢ(μ + Lzᵣ, θ) ]

where `{(zᵣ, Wᵣ)}` are Smolyak–Gauss-Hermite quadrature nodes/weights at the
requested `level`.  The rule is *adaptive*.  When every random effect of a batch has
support ℝ (`Normal`, `MvNormal`, `TDist`, copulas with ℝ marginals), it solves for the
empirical-Bayes mode of the batch, like `Laplace`, then centers and whitens the nodes
there (by the Fisher-information curvature of `FOCEI` in a batch with a
`Distributions.Laplace` outcome, where the exact Hessian is one-sided at a mode on a kink of
the log-density).  A simplex-valued `MvLogitNormal` random effect with `d + 1` components is handled
the same way in its `d` additive-log-ratio coordinates `u_k = log(x_k / x_{d+1})`, in which
its prior is `MvNormal`: mode, curvature and nodes live in `u` (as in `Laplace`), and the
reported empirical-Bayes modes are the images on the simplex.  A batch with a bounded-support random effect (`LogNormal`, `Gamma`, `Beta`,
`Weibull`, ...) or a `NormalizingPlanarFlow` random effect gets the rule adaptive in the
standard-normal reference space of the transport map (for a flow, the input space of
the flow): nodes centered at the mode of the integrand in that space
(warm-started from the empirical-Bayes mode) and scaled by its curvature there; it needs
a higher `level` for the same accuracy.  For `Gamma`, `Exponential`, `Weibull` and `Beta`
random effects and affine maps of them, the nodes are placed by an approximation of the
integrand with the exact prior terms, and an integer `level` L gives their coordinates
one-dimensional rules of up to `4L - 3` nodes (one such coordinate in the batch) or `2L - 1`
nodes (several).  The prior-centered transport-map rule is used
only when that mode or curvature is not available.
For the mode-centered rule `level = 1` is a single-node rule whose value is the
Laplace approximation; `Laplace()` computes it faster, so use `level ≥ 3` here.

# Keyword Arguments
- `level = :auto`: error-controlled. Each random-effect coordinate gets the `L`-point
  Gauss-Hermite rule (the one-dimensional rule of Smolyak level `L`), with `L = 5` when some
  random effect has a distribution other than `Normal`, `MvNormal`, `TDist` or
  `NormalizingPlanarFlow` (bounded support such as `LogNormal` or `Beta`, but also, for
  example, `Cauchy` or `Logistic`) and every batch has at most 3 RE dimensions (the
  transport-space rule for such REs needs the higher level), else `L = 3`; with a `Gamma`,
  `Exponential`, `Weibull` or `Beta` random effect `L = 7` when the largest batch has 2
  dimensions and `L = 4` when it has 4. A batch of `d ≥ 2` random effects uses the full tensor
  grid of these rules when it has at most 2000 nodes (`L^d`; the coordinates of `Gamma`,
  `Exponential`, `Weibull` and `Beta` random effects take their finer rules, see below), and
  the Smolyak grid of level `L` otherwise. When every batch is scalar, the
  marginal log-likelihood at the estimate is recomputed with the next finer rule
  (level `2L + 1`) and, while the two differ by more than 0.01 (whole data set), the fit is
  refined from the estimate at the finer level (at most 4 refinements; a warning is issued
  when the last refined rule still misses the tolerance). Refinement applies
  to models whose random-effect batches are scalar (one random effect per batch). May also be:
  - `Int` (isotropic): same level for all RE groups.
  - `NamedTuple` (anisotropic): per-RE-group level, e.g.
    `level = (η_id = 3, η_site = 2)`.  RE groups not mentioned default to
    level 1.  The batch grid is the tensor product of per-group Smolyak grids.
  - `Vector{Int}` (progressive): fit at each level in turn, each fit started from the
    estimate of the previous one; the result is the fit at the last level, e.g.
    `level = [1, 3, 5]`.
  A fit that ends near a point where an empirical Bayes mode splits into several modes is
  marked as not converged, and the next level then starts from the starting values.
  The Smolyak weights are signed and the weight at the mode grows with the
  number of random effects `d` (−(d−1) at level 2, e.g. −7 for d = 8). A batch
  whose integrand is far from Gaussian can therefore get a negative signed sum;
  that batch then falls back to the level-1 (Laplace) value with a warning. A positive
  sum can be inaccurate as well, and the error need not decrease monotonically in the
  level. For batches with two or more random effects the fit therefore compares, at
  the estimate, the marginal log-likelihood under `level` with the next finer rule
  (`level + 2`, for `:auto` the rules of `L + 2`) and warns when they differ by more than 0.5; the values and the
  batches that fell back to level 1 are stored in `get_notes(res).rule_check`. When the
  finer rule needs more than 2000 nodes per batch, the check is skipped with a warning.
  The ForwardDiff outer gradient differentiates the mode and curvature that place the
  nodes (implicit function theorem), so it is the exact gradient of this objective
  wherever the objective is differentiable.
- `optimizer`: outer Optimization.jl-compatible optimizer.  Defaults to LBFGS
  with backtracking line search. For mini-batching wrap the method in
  [`MiniBatch`](@ref).
- `optim_kwargs = nothing`: forwarded to `Optimization.solve`; `nothing` = `NamedTuple()`, plus `reltol = 1e-12` for an Optim.jl optimizer (as [`Laplace`](@ref))
  (e.g. `maxiters`, `reltol`).
- `adtype`: AD backend for the outer gradient.  Defaults to
  `AutoForwardDiff()`, the only supported backend, whose cost grows with the number of
  free parameters; for networks with many weights use `Laplace` or `FOCEI` with
  `adtype = AutoEnzyme()`.
- `inner_options / inner_optimizer / inner_kwargs / inner_adtype / inner_grad_tol`:
  configure the Laplace-style inner optimizer for the empirical-Bayes modes. It runs
  on every objective evaluation (the modes center the adaptive rule, or warm-start the
  reference-space mode search for bounded-support random effects) and again at the
  optimum for `get_random_effects`.
- `multistart_options / multistart_n / multistart_k / multistart_grad_tol /
  multistart_max_rounds / multistart_sampling`: multistart settings for the
  EB mode finder.
- `lb`, `ub`: box bounds on the transformed fixed-effect scale.  `nothing`
  falls back to model-declared bounds.
- `ignore_model_bounds::Bool = false`: if `true`, model-declared parameter
  bounds are ignored (user-supplied `lb`/`ub` still apply).
- `precondition::Bool = true`: optimize the scaled offset `z` with
  `θ_transformed = θ0 + s .* z`, so every fit starts at `z = 0` and no coordinate can be
  frozen by an unlucky starting value. `s` is 1 for any coordinate already in log/logit
  space and for an `:identity` parameter that the model exponentiates (also as the mean of a random
  effect), and `max(abs(θ0), 1)` for any other `:identity` coordinate. Set
  `false` to optimize the transformed vector directly. Note that with preconditioning on, the
  optimizer object behind [`get_raw`](@ref) works in `z`; [`get_params`](@ref) always returns
  the usual scales.
- `scale_fallback = :prior`: node scale of a batch whose `-H` at the empirical-Bayes mode is
  not positive definite (all random effects with support ℝ). `:prior` uses the
  prior-centered rule for that batch. `:jitter` keeps the nodes at the mode and scales them
  by `(-H + jI)^{-1}`, with `j` from the jitter keywords below (as in [`Laplace`](@ref)).
  `:gauss_newton` scales them by the Gauss-Newton (Fisher-information) curvature plus the
  prior precision, the curvature `FOCEI` uses, with the same jitter if that is not
  definite either. If no jittered matrix factorizes, both use the prior covariance
  (Gaussian random effects only) and otherwise the prior-centered rule. The change of
  variables `b = b* + S z` is exact for every invertible `S` (the correction contains
  `log|det S|` of the `S` used), so the rule still approximates the same integral; only
  its accuracy changes, and the level-1 value of such a batch is no longer the Laplace
  approximation. The outer gradient differentiates the scale as built.
- `jitter = 1e-6`, `max_tries = 6`, `jitter_growth = 10.0`, `adaptive_jitter = true`,
  `jitter_scale = 1e-6`: the diagonal jitter of `scale_fallback = :jitter` and
  `:gauss_newton`, with the meaning they have in [`Laplace`](@ref). Unused with `:prior`.
- `laplace_start = false`: if `true`, first fit [`Laplace`](@ref) (same optimizer, inner options, bounds,
  constants, penalty and start) and start the quadrature fit from its estimate. If the
  Laplace fit fails or ends at a non-finite objective, the quadrature fit starts from the
  given start instead. `get_notes(res).laplace_start` holds `used` (whether the Laplace
  estimate was the start), `laplace_objective` and `laplace_iterations` (`NaN` and `missing`
  when the Laplace fit failed). Its warnings are not shown. With [`Multistart`](@ref) each
  start has its own Laplace fit; with `level = :auto` or a vector `level` it runs once,
  before the first level. Skipped for `level = 1` (the Laplace approximation itself) and with
  mini-batching. It can help ODE models whose quadrature fit does not reach the
  optimum from the given start. When the Laplace estimate is close to the quadrature optimum,
  the quadrature optimizer may stop after one or two iterations and report that it did not
  converge.
"""
struct GHQuadrature{LV, O, K, A, IO, MS, L, U, US, RB} <: FittingMethod
    level::LV   # Int (isotropic) or NamedTuple (anisotropic per-RE-group)
    optimizer::O
    optim_kwargs::K
    adtype::A
    inner::IO
    multistart::MS
    lb::L
    ub::U
    ignore_model_bounds::Bool
    precondition::Bool
    update_schedule::US
    robust::RB   # NamedTuple: scale_fallback, hess (jitter options), laplace_start
end

# `level` is an Int, a Vector{Int} (level continuation), or a NamedTuple of per-RE levels.
# Returns the normalized level: any `Integer` (Int8, UInt, ...) becomes `Int`, so the
# `level isa Int` dispatch below cannot mistake an isotropic level for an anisotropic one.
function _check_ghq_level(level)
    (level === :auto || level isa _TensorLevel) && return level
    bad(l) = !(l isa Integer) || l < 1
    if level isa NamedTuple
        isempty(level) && throw(ArgumentError("GHQuadrature: anisotropic `level` must not be empty."))
        for (k, l) in Base.pairs(level)
            bad(l) &&
                throw(ArgumentError("GHQuadrature: level for `$k` must be a positive integer. Got: $(repr(l))"))
        end
        return NamedTuple{keys(level)}(map(Int, Tuple(level)))
    elseif level isa AbstractVector
        isempty(level) && throw(ArgumentError("GHQuadrature: `level` vector must not be empty."))
        all(!bad, level) ||
            throw(ArgumentError("GHQuadrature: all entries in `level` must be positive integers. Got: $level"))
        return Int[Int(l) for l in level]
    end
    bad(level) &&
        throw(ArgumentError("GHQuadrature: `level` must be a positive integer. Got: $(repr(level))"))
    return Int(level)
end

_update_schedule(m::GHQuadrature) = m.update_schedule

# `level = :auto` (default): 5 when some random effect has bounded support (LogNormal, Beta,
# Gamma, ...) and every batch has at most 3 RE dimensions, else 3. The transport-space
# adaptive rule for bounded REs needs a higher level for the same accuracy (M05, two bounded
# REs: per-batch error ~3e-2 at level 3 vs 1e-3..1e-2 at level 5, against a 60x60 tensor
# rule; summed over 150 subjects that biased the estimates); Gaussian REs use the
# mode-centered rule, which is accurate at level 3. Resolved once per fit. Batches of several
# effects with a Gamma, Weibull or Beta one take the levels that keep the error of a batch
# below 0.02 (#617): 7, 5, 4 for 2, 3, 4 dimensions.
const _GHQ_UNBOUNDED_RE_TYPES = (:Normal, :MvNormal, :TDist, :NormalizingPlanarFlow)
_ghq_has_bounded_re(dm::DataModel) =
    any(t -> !(t in _GHQ_UNBOUNDED_RE_TYPES), values(get_re_types(get_random(get_model(dm)))))
# Per-batch resolution, for code paths that evaluate the objective outside `fit_model`
# (developer API, grid checks): same rule with the batch's own dimension.
_ghq_auto_level(dm::DataModel, info::REBatchInfo) = _ghq_auto_level(dm, get_n_b(info))
function _ghq_auto_level(dm::DataModel, dim::Int)
    _ghq_has_bounded_re(dm) || return 3
    dim in (2, 4) && _has_power_edge(dm) && return dim == 2 ? 7 : 4
    return dim <= 3 ? 5 : 3
end
function _ghq_resolve_auto_level(method::GHQuadrature, dm::DataModel, batch_infos)
    method.level === :auto || return method
    maxdim = maximum((get_n_b(info) for info in batch_infos); init = 0)
    L = _ghq_auto_level(dm, maxdim)
    return _with_fields(method, (; level = maxdim >= 2 ? _GHQTensorLevel(L) : L))
end
_ghq_auto_batch_level(dm::DataModel, info::REBatchInfo) =
    (L = _ghq_auto_level(dm, info); get_n_b(info) >= 2 ? _GHQTensorLevel(L) : L)

# Densities that end at an edge of their support. Not LogNormal: its transport is exact.
function _has_support_edge(d)
    d isa Distributions.LogNormal && return false
    d isa Distributions.MixtureModel && return any(_has_support_edge, Distributions.components(d))
    d isa Distributions.ContinuousUnivariateDistribution &&
        return isfinite(Distributions.minimum(d)) || isfinite(Distributions.maximum(d))
    return any(_has_support_edge, something(_re_marginals(d), ()))
end

# With such random effects the Smolyak grid of an integer level can be less accurate than Laplace.
# Batches of one random effect are accurate at any level with the node map of `PowerEdgeRE`.
# shortcut: with other effects of this kind, one per batch, no warning from level 5 on, because `:auto`
# arrives here as such a level; tell the two apart if fits at level 5 to 9 turn out too inaccurate.
function _ghq_warn_edge_level(dm::DataModel, batch_infos, level)
    level isa Int || return nothing
    maxdim = maximum(get_n_b, batch_infos; init = 0)
    maxdim <= 1 && level >= 5 && return nothing
    names = [
        re for (re, d) in Base.pairs(_start_re_dists(dm))
            if _has_support_edge(d) && (maxdim > 1 || _power_edge(d) === nothing)
    ]
    isempty(names) || @warn "GHQuadrature: level = $level can be inaccurate, less accurate than Laplace, " *
        "for random effects of bounded support ($(join(names, ", "))), and a higher integer level need not " *
        "be better. Use level = :auto (the default)."
    return nothing
end

# `level = :auto` with batches of several random effects: per coordinate the 1-D rule of the
# Smolyak level L (L nodes, more on the coordinates with finer rules, `build_sparse_grid`), as
# the full tensor grid where it has at most `_max_tensor_nodes` nodes, else the Smolyak grid
# of level L. In one dimension the two agree. `_GHQTensorLevel` is stored in saved fits, so its
# fields must not change; `_QuadTensorLevel` has the node budget of `get_marginal_likelihood`.
abstract type _TensorLevel end
struct _GHQTensorLevel <: _TensorLevel
    level::Int
end
struct _QuadTensorLevel <: _TensorLevel
    level::Int
end
_max_tensor_nodes(::_GHQTensorLevel) = _GHQ_AUTO_MAX_NODES
_max_tensor_nodes(::_QuadTensorLevel) = _QUAD_AUTO_MAX_NODES
Base.show(io::IO, l::_TensorLevel) = print(io, l.level, " (tensor)")

# Node counts per coordinate of the tensor grid of level L.
_ghq_tensor_counts(m, n::Int, L::Int) = fill(L, n)
function _ghq_tensor_counts(m::PowerEdgeRE, n::Int, L::Int)
    fine = m.order[1:length(m.dev)]
    step = length(fine) == 1 ? 4 : 2
    return [k in fine ? step * (L - 1) + 1 : L for k in 1:n]
end
function _ghq_tensor_grid(m, n::Int, L::Int, max_nodes::Int = _GHQ_AUTO_MAX_NODES)
    c = _ghq_tensor_counts(m, n, L)
    prod(Float64, c) <= max_nodes || return nothing
    return get_anisotropic_grid(ones(Int, n), c)
end
function _ghq_grid(m::AbstractREMeasure, dm, info, level::_TensorLevel)
    g = _ghq_tensor_grid(m, get_n_b(info), level.level, _max_tensor_nodes(level))
    return g === nothing ? _ghq_grid(m, dm, info, level.level) : g
end

function GHQuadrature(;
        level = :auto,  # :auto, Int, Vector{Int} or NamedTuple for anisotropic levels
        optimizer = nothing,
        optim_kwargs = nothing,
        adtype = Optimization.AutoForwardDiff(),
        inner_options = nothing,
        inner_optimizer = NewtonInner(x_abstol = 1.0e-8),
        inner_kwargs = NamedTuple(),
        inner_adtype = Optimization.AutoForwardDiff(),
        inner_grad_tol = :auto,
        multistart_options = nothing,
        multistart_n = 50,
        multistart_k = 10,
        multistart_grad_tol = inner_grad_tol,
        multistart_max_rounds = 1,
        multistart_sampling = :lhs,
        lb = nothing,
        ub = nothing,
        ignore_model_bounds = false,
        precondition = true,
        scale_fallback = :prior,
        jitter = 1.0e-6,
        max_tries = 6,
        jitter_growth = 10.0,
        adaptive_jitter = true,
        jitter_scale = 1.0e-6,
        laplace_start::Bool = false
    )
    scale_fallback = _as_symbol(scale_fallback)
    scale_fallback in (:prior, :jitter, :gauss_newton) || throw(
        ArgumentError("GHQuadrature: scale_fallback must be :prior, :jitter or :gauss_newton; got $(repr(scale_fallback)).")
    )
    hess = _laplace_hessian_options(
        jitter, max_tries, jitter_growth, adaptive_jitter, jitter_scale, true, false, 8
    )
    _validate_laplace_hessian_options(hess, "GHQuadrature")
    optimizer = _resolve_outer_optimizer(optimizer)
    level = _check_ghq_level(_as_namedtuple(level))
    inner = inner_options === nothing ?
        LaplaceInnerOptions(
            inner_optimizer, _as_namedtuple(inner_kwargs), inner_adtype, inner_grad_tol
        ) :
        inner_options
    ms = multistart_options === nothing ?
        LaplaceMultistartOptions(
            multistart_n, multistart_k, multistart_grad_tol,
            multistart_max_rounds, _as_symbol(multistart_sampling)
        ) :
        multistart_options
    optim_kwargs === nothing &&
        (optim_kwargs = _outer_default_optim_kwargs(optimizer, NamedTuple()))
    return GHQuadrature(
        level, optimizer, _optim_kwargs_nt("GHQuadrature", optim_kwargs), _normalize_adtype(adtype), inner, ms, lb, ub,
        ignore_model_bounds, precondition, :all, (; scale_fallback, hess, laplace_start)
    )
end

# ---------------------------------------------------------------------------
# Result struct
# ---------------------------------------------------------------------------

# GHQuadratureResult is a StandardOptimizationResult{:ghquadrature} alias (see common.jl).

# ---------------------------------------------------------------------------
# Internal: evaluate sparse-grid marginal log-likelihood for one batch
# ---------------------------------------------------------------------------

"""
    _ghq_batch_ll(dm, info, θu_re, const_cache, ll_cache, level, b_star = nothing) -> T

Evaluate the batch marginal log-likelihood using the sparse grid at `level`.

- `level::Int`: isotropic — same Smolyak level for all RE dimensions.
- `level::NamedTuple`: anisotropic — maps RE name to level; RE groups not
  mentioned default to level 1.  The batch grid is the tensor product of
  per-RE-group Smolyak grids.
- `b_star`: precomputed empirical-Bayes mode for this batch (adaptive
  quadrature).  `nothing` solves for it here, with the inner solver given by
  `inner` (`_ghq_inner_kwargs` of the method; the hard-coded LBFGS default when
  empty); pass a warm-started mode when the caller already runs an EBE pass over
  all batches.

For batches with `n_b == 0` (all RE are constant), returns the sum of
individual conditional log-likelihoods directly.
"""
function _ghq_batch_ll(
        dm::DataModel,
        info::REBatchInfo,
        θu_re::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache::_LLCache,
        level,   # Int, NamedTuple or :auto
        b_star = nothing,
        H_star = nothing;   # exact ∇²_b log f at b_star (Float64 θ), when known
        fallback::Bool = true, inner::NamedTuple = NamedTuple(),
        n_prior::Union{Nothing, Base.RefValue{Int}} = nothing,   # counts batches whose rule misses the mode
        scale::NamedTuple = NamedTuple(),   # `_ghq_scale_kwargs` of the method
        fisher::Bool = false,   # scale the nodes by the expected curvature
        xtab = nothing   # `_refree_table` at θu_re (#406)
    )
    level === :auto && (level = _ghq_auto_batch_level(dm, info))
    T = eltype(θu_re)
    # A stored (natural-scale) mode of a simplex RE on the chart layout of `info`.
    b_star === nothing || (b_star = _chart_from_natural(info, b_star))
    if get_n_b(info) == 0
        # All RE are constant — no integration needed.
        total = zero(T)
        empty_b = T[]
        for i in get_inds(info)
            η_i = _build_eta_ind(dm, i, info, empty_b, const_cache, θu_re)
            lli = _loglikelihood_individual(dm, i, θu_re, η_i, ll_cache, _tab_rf(xtab, i))
            !isfinite(lli) && return T(-Inf)
            total += convert(T, lli)
        end
        const_ll = _const_re_prior_logf(dm, info, θu_re, const_cache, ll_cache)
        !isfinite(const_ll) && return T(-Inf)
        return convert(T, total + T(const_ll))::T
    end

    # mixtures with a kinked component: the sum over the components (laplace_kink.jl)
    mix = _kink_mixture(dm, info, θu_re, const_cache, ll_cache)
    if mix !== nothing
        v = Base.invokelatest(
            _ghq_kink_mixture_ll, dm, info, θu_re, const_cache, ll_cache, level, b_star, mix, fallback, n_prior, scale
        )
        v === nothing || return convert(T, v)::T
    end

    # build_re_measure_from_batch may throw when distribution parameters hit numerical
    # limits (e.g. Beta with α→0 due to underflow, or a non-PD covariance). Treat these
    # as invalid parameter regions and return -Inf, as the Laplace path does.
    re_measure = try
        m = build_re_measure_from_batch(info, θu_re, const_cache, dm, ll_cache)
        mc = _ghq_adaptive_measure(
            dm, info, θu_re, const_cache, ll_cache, m, b_star, H_star; inner = inner, scale = scale, fisher = fisher
        )
        mc === nothing && n_prior !== nothing &&
            _ghq_misses_mode(dm, info, θu_re, const_cache, ll_cache, b_star, inner) && (n_prior[] += 1)
        mc === nothing ? m : mc
    catch e
        _is_numeric_error(e) && return T(-Inf)
        rethrow(e)
    end
    # isotropic (Int) or anisotropic (NamedTuple)
    re_measure, sgrid = _ghq_checked_rule(re_measure, dm, info, level)
    return _ghq_measure_ll(
        dm, info, θu_re, re_measure, sgrid, const_cache, ll_cache, fallback, xtab
    )::T
end

function _ghq_kink_mixture_ll(dm, info, θ, const_cache, ll_cache, level, b_star, mix, fallback, n_prior, scale)
    _kink_const_ok(dm, info, θ, const_cache, ll_cache) || return -Inf
    v = _kink_foreach_part(dm, info, θ, const_cache, ll_cache, b_star, mix) do dmc, ebe, cc
        bc = ebe.bstar_cache.b_star[1]
        _kink_leaves(mix) ? _ghq_mix_ll(dm, dmc, info, θ, cc, ll_cache, level, bc, mix, fallback) :
            _ghq_batch_ll(
                dmc, info, θ, cc, ll_cache, level, bc; fallback = fallback, n_prior = n_prior, scale = scale,
                fisher = _kink_has_fisher(dmc, info, θ, bc, cc, ll_cache)
            )
    end
    any(isnothing, v) && return nothing
    lw = _kink_logweights(dm, info, θ, ll_cache, mix)
    any(k -> v[k] == -Inf && _kink_weighs(lw[k]), eachindex(v)) && return -Inf
    return _kink_lse(lw, v)
end

# One combination of components of a batch with mixtures that have several levels (#607): the
# conditional rule with a leaf per level. `dmc` has Normal distributions in their place, with the
# mode b. `nothing`: there is no such rule.
function _ghq_mix_ll(dm, dmc, info, θ, const_cache, ll_cache, level, b, mix, fallback)
    r = _ghq_mix_measure(dm, dmc, info, θ, const_cache, ll_cache, b, mix)
    r === nothing && return nothing
    v = _ghq_tree_ll(dm, dmc, info, θ, first(r.pieces), const_cache, ll_cache, level, mix)
    v === nothing || return v + _const_re_prior_logf(dmc, info, θ, const_cache, ll_cache)
    return _ghq_measure_ll(dmc, info, θ, r, _ghq_grid(r, dm, info, level), const_cache, ll_cache, fallback)
end
function _ghq_mix_measure(dm, dmc, info, θ, const_cache, ll_cache, b_star, mix)
    length(b_star) == get_n_b(info) || return nothing
    θf = _laplace_floatize(θ)
    b = Float64[_scalar_value(x) for x in b_star]
    tctx = _safe_theta_ctx(dmc, info, θf, ll_cache)
    tctx === nothing && return nothing
    if any(
            !_re_unbounded(getproperty(d, re), rinfo) for (ds, re, rinfo) in
                zip(tctx.dists, get_re_names(get_laplace_cache(get_re_group_info(dm))), get_re_info(info)) for d in ds
        )
        b = _ghq_box_mode(dmc, info, θf, const_cache, ll_cache, b)
        b === nothing && return nothing
    end
    coords = something(_edge_coords(dmc, info, θf, b, ll_cache), (Int[], Int[], Bool[]))
    ef = _edge_values(dmc, info, θf, ll_cache, coords)
    b = Vector{Float64}(_edge_snap(b, coords, ef))
    F = _LaplaceLogfBatch(dmc, info, θ, const_cache, ll_cache)
    dual = eltype(θ) <: ForwardDiff.Dual
    lvf = _nest_mix_leaves(dm, info, θf, ll_cache, mix)
    all(l -> _nest_mix_possible(l[2]), lvf) || return nothing     # log-normal components, for example
    lv = dual ? _nest_mix_leaves(dm, info, θ, ll_cache, mix) : lvf
    e = dual ? _edge_values(dmc, info, θ, ll_cache, coords) : ef
    prior = _NestMixPrior(_CenteredPriorLogf(dmc, info, θ, ll_cache), lv)
    leaves(v) = v === ef ? lvf : lv
    rule(H0) = _ghq_kink_rule(F, b, H0, coords, ef, e, prior; leaves = leaves)
    pieces = rule(_laplace_hessian_b(dmc, info, θf, b, const_cache, ll_cache, nothing, 1))
    # with the exact curvature, a component that the data contradict can have no integral
    pieces === nothing && _kink_has_fisher(dmc, info, θf, b, const_cache, ll_cache) && (
        pieces = rule(-Matrix{Float64}(_focei_negH_batch(dmc, info, θf, b, const_cache, ll_cache; interaction = true)))
    )
    return pieces === nothing ? nothing : _KinkSplitREs(pieces)
end

# The batch value by one-dimensional rules along the tree of the nested integral: given the
# coordinates above it, the likelihood of the individuals of a leaf is integrated on its own, per
# piece of its density. A sparse grid over all leaves converges slowly next to a narrow mixture
# component. `nothing` unless all coordinates are in the tree, with scalar random effects, and
# every individual depends on one path of it only.
_ghq_tree_ll(dm, dmc, info, θ, re, const_cache, ll_cache, level, mix) = nothing
function _ghq_tree_ll(dm, dmc, info, θ, re::KinkNestRE{T}, const_cache, ll_cache, level, mix) where {T}
    isempty(re.N) || return nothing
    rc = get_laplace_cache(get_re_group_info(dm))
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    pri, rules = Vector{Any}(nothing, length(re.R)), Vector{Any}(undef, length(re.R))
    _edge_foreach_coord(dmc, info, _batch_re_dists(dmc, info, θ_re, ll_cache)) do j, name, d
        k = findfirst(==(j), re.R)
        pri[k] = d
        rules[k] = get_sparse_grid(
            1, level isa Int ? level : level isa _TensorLevel ? level.level : get(level, name, 1)
        )
        return nothing
    end
    any(isnothing, pri) && return nothing
    for (j, _, _) in _nest_mix_leaves(dm, info, θ, ll_cache, mix)
        pri[findfirst(==(j), re.R)] = nothing   # the pieces hold the whole density
    end
    # the individuals at the deepest coordinate they depend on
    paths = Dict{Int, Vector{Int}}()
    walk(nd) = (paths[nd.v] = vcat(nd.anc, nd.v); foreach(walk, nd.kids))
    foreach(walk, re.nodes)
    own, rest = [Int[] for _ in re.R], Int[]
    for i in get_inds(info)
        ks = Int[]
        for (ri, rinfo) in enumerate(get_re_info(info)), id in get_ind_level_ids(rc)[i][ri]
            const_cache.is_const[ri][id] && continue
            append!(ks, findfirst(==(j), re.R) for j in get_ranges(rinfo)[get_level_to_index(get_re_map(rinfo))[id]])
        end
        isempty(ks) && (push!(rest, i); continue)
        v = argmax(k -> length(paths[k]), ks)
        issubset(ks, paths[v]) || return nothing
        push!(own[v], i)
    end
    b, ts = Vector{T}(re.o), zeros(T, length(re.R))
    b[re.R] = re.o
    function cond(is)
        out = zero(T)
        for i in is
            out += _loglikelihood_individual(dmc, i, θ_re, _build_eta_ind(dmc, i, info, b, const_cache, θ_re), ll_cache)
        end
        return isnan(out) ? convert(T, -Inf) : out
    end
    function place!(v, t)
        ts[v] = t
        return b[re.R[v]] = _kink_inside(re.o[v] + t, re.support[v])
    end
    function value(nd)
        v, G, terms = nd.v, _nest_slope(re.p, nd, ts), T[]
        z, lw = rules[v].nodes, rules[v].logweights
        if isempty(nd.kids)
            for pc in re.p.pcs[v], k in eachindex(lw)
                t, lq = _nest_map([pc], G, re.p.Q[v, v], z[1, k])
                x = place!(v, t)
                lp = pri[v] === nothing ? pc[5] + pc[3] * t - pc[4] * t^2 / 2 : _logpdf_ad(pri[v], x)
                push!(terms, lw[k] - lq + lp + cond(own[v]))
            end
        else
            c = _nest_cdf(re.p, nd, ts, G)
            c === nothing && return convert(T, NaN)
            for k in eachindex(lw)
                t, lq = _nest_quantile(c, z[1, k])
                x = place!(v, t)
                lp = pri[v] === nothing ? _nest_logdensity(re.p.pcs[v], t) : _logpdf_ad(pri[v], x)
                push!(terms, lw[k] - lq + lp + cond(own[v]) + sum(value, nd.kids))
            end
        end
        return _edge_lse(terms)
    end
    out = cond(rest) + sum(value, re.nodes)
    return isnan(out) ? nothing : out
end

# log p(b | θ) with the mixtures `leaves` in place of their Normal distributions.
struct _NestMixPrior{P, L}
    prior::P
    leaves::L
end
(f::_NestMixPrior)(b) = f.prior(b) + sum(_nest_mix_logpdf(d, b[j]) - logpdf(s, b[j]) for (j, d, s) in f.leaves)
# by component: the derivative of `logpdf` of the mixture in a weight of 0 is NaN
function _nest_mix_logpdf(d, x)
    v = [lw + logpdf(c, x) for (lw, c) in _kink_parts(d)]
    return any(l -> _laplace_value(l) > -Inf, v) ? _edge_lse(v) : first(v)
end

# Function barrier (#515): the measure is one of several types (prior-centered or adaptive),
# so everything after its construction runs here with all types known.
function _ghq_measure_ll(
        dm::DataModel, info::REBatchInfo, θu_re::ComponentArray, re_measure::AbstractREMeasure,
        sgrid, const_cache::REConstantsCache, ll_cache::_LLCache, fallback::Bool, xtab = nothing
    )
    T = eltype(θu_re)
    # A negative signed Smolyak sum falls back to the level-1 rule inside batch_loglik_ghq.
    ghq_ll = batch_loglik_ghq(
        dm, info, θu_re, re_measure, sgrid, const_cache, ll_cache; fallback = fallback, tab = xtab
    )
    const_ll = _const_re_prior_logf(dm, info, θu_re, const_cache, ll_cache)
    (!isfinite(ghq_ll) || !isfinite(const_ll)) && return T(-Inf)
    return convert(T, ghq_ll + T(const_ll))::T
end

# For a batch that keeps the prior-centered rule: its mode is more than one reference SD from
# the center of the rule, or has no preimage under the transport (#619).
function _ghq_misses_mode(dm, info, θu_re, const_cache, ll_cache, b_star, inner)
    θ = _laplace_floatize(θu_re)
    b = b_star === nothing ? _ghq_bstar_batch(dm, info, θ, const_cache, ll_cache; inner = inner) : b_star
    b === nothing && return true
    m = build_re_measure_from_batch(info, θ, const_cache, dm, ll_cache)
    u = m isa CompositeRE ? _transport_inverse(m, b) : m.L \ (b .- m.μ)
    return u === nothing || any(x -> !(abs(x) <= 1), u)
end

function _ghq_warn_prior_rule(label::String, n::Int)
    n > 0 && @warn "$(label): the quadrature rule of $(n) batch(es) could not be centered at the mode of the integrand and has its nodes around the prior, away from the mode. The marginal likelihood can be far off there. Use Laplace or SAEM/MCEM to check the result."
    return nothing
end

# Empirical-Bayes mode of one batch, standalone (own single-slot EBE cache, cold start),
# with the inner solver keywords `inner` (see `_ghq_inner_kwargs`).
function _ghq_bstar_batch(
        dm::DataModel, info::REBatchInfo, θ_val::ComponentArray,
        const_cache::REConstantsCache, ll_cache::_LLCache; inner::NamedTuple = NamedTuple()
    )
    cache = _init_laplace_eval_cache(1, Float64)
    _laplace_compute_bstar_batch!(cache, 1, dm, info, θ_val, const_cache, ll_cache; inner...)
    b = cache.bstar_cache.b_star[1]
    return isempty(b) ? nothing : b
end

# The inner-solve keywords of `_laplace_compute_bstar_batch!` that a GHQuadrature fit uses
# (its `inner_optimizer`, `inner_kwargs`, tolerances and multistart), for the evaluations
# that solve the EB modes per batch (log-likelihood, Wald, profile, dev API; #529).
function _ghq_inner_kwargs(method::GHQuadrature, dm::DataModel)
    io = _resolve_inner_options(method.inner, dm)
    return (;
        optimizer = io.optimizer, optim_kwargs = io.kwargs, adtype = io.adtype,
        grad_tol = io.grad_tol, multistart = _resolve_multistart_options(method.multistart, io),
    )
end
# A fit loaded from disk keeps no method options: the defaults of `_laplace_compute_bstar_batch!`.
_ghq_inner_kwargs(::Any, ::DataModel) = NamedTuple()

# `scale_fallback` of a GHQuadrature fit for `_ghq_batch_ll`; empty for `:prior` (the default
# rule) and for a fit without method options.
_ghq_scale_kwargs(method::GHQuadrature) = method.robust.scale_fallback === :prior ? NamedTuple() :
    (; fallback = method.robust.scale_fallback, hess = method.robust.hess)
_ghq_scale_kwargs(::Any) = NamedTuple()

"""
    _ghq_adaptive_measure(dm, info, θu_re, const_cache, ll_cache, prior_measure, b_star)

Upgrade a prior-centered batch measure to the adaptive (AGHQ) one: nodes centered
at the empirical-Bayes mode and whitened by the posterior curvature there.

This is what makes the rule usable. Centered on the prior, the integrand is a
likelihood bump far narrower than the prior, and the signed Smolyak weights make
the estimate oscillate and drift *away* from the true integral as the level rises,
regularly turning the batch marginal negative (issue #98). Centered on the mode it
converges at level 1-3.

When some RE in the batch has bounded support, b-space centering is invalid
(`CenteredREMeasure` places nodes anywhere in ℝ^n_b), so the rule is made adaptive in
the transport reference space instead ([`AdaptiveTransportRE`](@ref)): same integral,
nodes at the u-space mode. Returns `nothing` (keep the prior-centered measure) when the
mode/curvature is unavailable.
"""
function _ghq_adaptive_measure(
        dm::DataModel, info::REBatchInfo,
        θu_re::ComponentArray, const_cache::REConstantsCache, ll_cache::_LLCache,
        prior_measure::AbstractREMeasure, b_star, H_star = nothing;
        inner::NamedTuple = NamedTuple(), scale::NamedTuple = NamedTuple(), fisher::Bool = false
    )
    # The center and scale are found at Float64 θ; under ForwardDiff they are then lifted
    # to the outer Duals (`_ghq_lift_mode`), so the gradient is that of the rule's value.
    prior_measure isa CompositeRE && !prior_measure.unbounded && return Base.invokelatest(
        _ghq_bounded_measure, dm, info, θu_re, const_cache, ll_cache, prior_measure, b_star, inner
    )
    prior_measure isa GaussianRE ||
        (prior_measure isa CompositeRE && prior_measure.unbounded) || return nothing
    # `θ_prior` keeps the RE-prior term of the correction differentiable in θ.
    θ_val = _laplace_floatize(θu_re)
    b = b_star === nothing ?
        _ghq_bstar_batch(dm, info, θ_val, const_cache, ll_cache; inner = inner) : b_star
    (b === nothing || length(b) != get_n_b(info)) && return nothing
    mk = _ghq_kink_measure(dm, info, θu_re, const_cache, ll_cache, b)
    mk === nothing || return mk
    H = fisher ? -Matrix{Float64}(
            _rare(_focei_negH_batch)(dm, info, θ_val, Vector{Float64}(b), const_cache, ll_cache; interaction = true)
        ) : b_star === nothing ? nothing : H_star
    mc = build_centered_re_measure(
        b, info, 1, θ_val, const_cache, dm, ll_cache; θ_prior = θu_re, H_star = H
    )
    mc === nothing && !isempty(scale) && return _ghq_fallback_measure(
        dm, info, θu_re, const_cache, ll_cache, prior_measure, b, scale
    )
    (mc === nothing || !(eltype(θu_re) <: ForwardDiff.Dual)) && return mc
    cls = fisher ? Int8(1) : _nonsmooth_class(dm, info, θ_val, mc.b_star, const_cache, ll_cache)
    if cls != 0
        kinked = Base.invokelatest(_ghq_lift_nonsmooth, dm, info, θu_re, mc.b_star, const_cache, ll_cache, cls == 1)
        return kinked === nothing ? mc : CenteredREMeasure(kinked..., mc.re_prior_logf, mc.n_b)
    end
    F = _LaplaceLogfBatch(dm, info, θu_re, const_cache, ll_cache)
    lifted = _ghq_lift_mode(F, mc.b_star, mc.S, ll_cache.re_kink)
    lifted === nothing && return mc
    return CenteredREMeasure(lifted..., mc.re_prior_logf, mc.n_b)
end

# The rule of a batch with a bounded-support random effect, adaptive in the reference space of
# its transport.
function _ghq_bounded_measure(dm, info, θu_re, const_cache, ll_cache, prior_measure, b_star, inner)
    θ_val = _laplace_floatize(θu_re)
    # Warm start from the EB mode as in the fit; a cold start at u = 0 can miss the mode.
    b = b_star === nothing ?
        _ghq_bstar_batch(dm, info, θ_val, const_cache, ll_cache; inner = inner) : b_star
    mk = _ghq_kink_measure(dm, info, θu_re, const_cache, ll_cache, b; unbounded = false)
    mk === nothing || return mk
    mt = build_adaptive_transport_measure(
        prior_measure, dm, info, θ_val, const_cache, ll_cache; b_star = b
    )
    mt === nothing && return nothing
    θ_re = _symmetrize_psd_params(θu_re, get_fixed(get_model(dm)))
    F = u -> _transport_logintegrand(u, prior_measure, dm, info, θ_re, const_cache, ll_cache)
    eltype(θu_re) <: ForwardDiff.Dual || return _power_edge_measure(mt, F)
    lifted = _ghq_lift_mode(F, mt.û, mt.S, ll_cache.re_kink)
    lifted === nothing && return _power_edge_measure(mt, F)
    return _power_edge_measure(AdaptiveTransportRE(prior_measure, lifted..., mt.n_b), F)
end

# At most this many Laplace random-effect coordinates are split jointly (2^K pieces for K kinks
# near the mode).
const _GHQ_MAX_KINKS = 6

# The mode-centered rule split at the kinks of `Distributions.Laplace` random effects (#595),
# truncated ones included (#607): for a batch whose mode `b_star` is held at the location μ of
# such a coordinate, or within 8.3 posterior SD of it, one piece per side of each such kink
# (`_ghq_kink_pieces`), or fewer by conditional independence (`_ghq_kink_cond`). `unbounded`: every random effect of the batch has support ℝ; with other
# random effects of bounded support the rule is split in the reference space of their transport
# (`_ghq_kink_transport`). `nothing`: no such coordinate, too many coupled ones,
# or -H not definite.
function _ghq_kink_measure(
        dm::DataModel, info::REBatchInfo, θu_re::ComponentArray,
        const_cache::REConstantsCache, ll_cache::_LLCache, b_star; unbounded::Bool = true
    )
    ll_cache.re_kink || return nothing
    return Base.invokelatest(_ghq_kink_measure_split, dm, info, θu_re, const_cache, ll_cache, b_star, unbounded)
end
function _ghq_kink_measure_split(dm, info, θu_re, const_cache, ll_cache, b_star, unbounded::Bool)
    θf = _laplace_floatize(θu_re)
    if !unbounded
        b_star === nothing && return nothing
        bb = _ghq_box_mode(dm, info, θf, const_cache, ll_cache, b_star)
        bb === nothing && return _ghq_kink_transport(dm, info, θu_re, const_cache, ll_cache, b_star)
        b_star = bb
    end
    coords = _edge_coords(dm, info, θf, b_star, ll_cache)
    coords === nothing && return nothing
    any(==(0), coords[2]) || return nothing
    ef = _edge_values(dm, info, θf, ll_cache, coords)
    b = Vector{Float64}(_edge_snap(Vector{Float64}(map(_laplace_value, b_star)), coords, ef))
    H0 = _laplace_hessian_b(dm, info, θf, b, const_cache, ll_cache, nothing, 1)
    F = _LaplaceLogfBatch(dm, info, θu_re, const_cache, ll_cache)
    e = eltype(θu_re) <: ForwardDiff.Dual ? _edge_values(dm, info, θu_re, ll_cache, coords) : ef
    pieces = _ghq_kink_rule(F, b, H0, coords, ef, e, _CenteredPriorLogf(dm, info, θu_re, ll_cache))
    return pieces === nothing ? nothing : _KinkSplitREs(pieces)
end

# One piece per side of each kink within 8.3 posterior SD of the Float64 center b of F
# ([`KinkSplitRE`](@ref)); H0: Hessian of F at b, `ef`/`e`: `_edge_values` at Float64 θ and at
# the θ of F. The slopes of the two branches at the center are g_s ∓ 1/s (`_edge_kink_pieces`).
# A truncated Laplace always has its support as outer bounds. Under ForwardDiff the center
# follows μ, or its support edge, on held coordinates and the restricted implicit-function
# derivative on the others (`_ghq_lift_center`); scale and slopes are recomputed there, so the
# gradient is that of the rule's value. `prior`: the part of F that is not the likelihood.
# `centered`: one unsplit piece instead of `nothing` when no kink is that close.
function _ghq_kink_pieces(
        F, b::Vector{Float64}, H0::AbstractMatrix, coords, ef, e, prior; centered::Bool = false
    )
    js, sg, act = coords
    nb = length(b)
    all(isfinite, H0) || return nothing
    C0 = cholesky(Symmetric(-H0); check = false)
    # a singular -H0 can pass the factorization by rounding
    (issuccess(C0) && all(j -> abs2(C0.L[j, j]) > -1.0e-10 * H0[j, j], 1:nb)) || return nothing
    Σ0 = inv(C0)
    entry(m, s) = findfirst(k -> js[k] == js[m] && sg[k] == s, eachindex(js))
    near(m) = act[m] || abs(b[js[m]] - ef[m]) <= _EDGE_FAR_Z * sqrt(Σ0[js[m], js[m]])
    ks = [
        m for m in eachindex(js) if sg[m] == 0 &&
            (near(m) || entry(m, -1) !== nothing || entry(m, 1) !== nothing)
    ]
    isempty(ks) && !centered && return nothing
    # a coordinate with a support edge but no kink has one piece, its support
    for m in eachindex(js)
        abs(sg[m]) == 1 && entry(m, 0) === nothing && !any(k -> js[k] == js[m], ks) && push!(ks, m)
    end
    xHg = _ghq_kink_center(F, b, H0, coords, ef, e)
    xHg === nothing && return nothing
    x, H, g = xHg
    C = cholesky(Symmetric(-H); check = false)
    issuccess(C) || return nothing
    K = length(ks)
    kc = js[ks]
    π = vcat(kc, setdiff(1:nb, kc))
    Σ = inv(C)
    Cp = cholesky(Symmetric(Σ[π, π]); check = false)
    issuccess(Cp) || return nothing
    T = promote_type(eltype(x), eltype(H), eltype(e), eltype(g))
    S = convert(Matrix{T}, Matrix(Cp.L))
    xT = convert(Vector{T}, x)
    ldS = convert(T, -sum(log, diag(C.L)))
    support = NTuple{2, Float64}[]
    # per coordinate its pieces (lower bound, upper bound, slope of the branch at the center)
    sides = map(ks) do m
        j = js[m]
        l, u = entry(m, -1), entry(m, 1)
        lo, hi = (k === nothing ? convert(T, s) : convert(T, e[k] - x[j]) for (k, s) in ((l, -Inf), (u, Inf)))
        push!(support, (l === nothing ? -Inf : _edge_inside(ef[l], -1), u === nothing ? Inf : _edge_inside(ef[u], 1)))
        sg[m] == 0 || return [(lo, hi, any(k -> k !== nothing && act[k], (l, u)) ? convert(T, g[j]) : zero(T))]
        r = e[entry(m, 2)]
        xk = x[j] - e[m]
        up = _laplace_value(xk) >= 0
        gs = act[m] ? g[j] + r : (up ? r : -r)
        any(k -> k !== nothing && act[k], (l, u)) && (gs += g[j])   # on a support edge
        near(m) || return [(lo, hi, convert(T, up ? gs - r : gs + r))]
        σ = sqrt(Σ0[j, j])
        _kink_gap(lo / σ, -xk / σ) && return [(lo, hi, convert(T, gs - r))]
        _kink_gap(-xk / σ, hi / σ) && return [(lo, hi, convert(T, gs + r))]
        return [(convert(T, -xk), hi, convert(T, gs - r)), (lo, convert(T, -xk), convert(T, gs + r))]
    end
    prod(length, sides; init = 1) > 2^_GHQ_MAX_KINKS && return nothing
    pieces = map(vec(collect(Iterators.product(sides...)))) do p
        β = convert(Vector{T}, transpose(S[1:K, 1:K]) * T[s[3] for s in p])
        KinkSplitRE(xT, S, π, K, T[s[1] for s in p], T[s[2] for s in p], β, support, ldS, prior, nb)
    end
    return pieces
end

# The center b of `_ghq_kink_pieces` at the θ of F, with the Hessian and gradient of F there.
function _ghq_kink_center(F, b, H0, coords, ef, e)
    js, _, act = coords
    dual = eltype(e) <: ForwardDiff.Dual
    held = [m for m in eachindex(js) if act[m]]
    x = dual ? _nest_center(F, b, -H0, js[held], [e[m] + (b[js[m]] - ef[m]) for m in held]) : b
    H = dual ? _logfb_hessian(F, x) : H0
    g = _logfb_gradient(F, x)
    (all(v -> isfinite(_laplace_value(v)), H) && all(v -> isfinite(_laplace_value(v)), g)) ||
        return nothing
    return x, H, g
end

# The density is finite and positive at every finite support edge (truncated, Exponential,
# Uniform, Gamma with shape 1): next to a kink such a coordinate takes its support as the range
# of its nodes.
function _ghq_box_dist(d)
    d isa Distributions.ContinuousUnivariateDistribution || return false
    return all(e -> isinf(e) || _edge_density_finite(d, e), _edge_support(d))
end

# The mode of a batch whose random effects with bounded support are all of this kind
# (`nothing` for other batches and without a kink). The inner solve of
# GHQuadrature does not hold modes on a support edge, so this is done here from its result.
function _ghq_box_mode(
        dm::DataModel, info::REBatchInfo, θf::ComponentArray,
        const_cache::REConstantsCache, ll_cache::_LLCache, b_star
    )
    tctx = _safe_theta_ctx(dm, info, θf, ll_cache)
    tctx === nothing && return nothing
    for (ri, re) in enumerate(get_re_names(get_laplace_cache(get_re_group_info(dm))))
        rinfo = get_re_info(info)[ri]
        for li in eachindex(get_levels(get_re_map(rinfo)))
            d = getproperty(tctx.dists[ri][li], re)
            _re_unbounded(d, rinfo) || (get_is_scalar(rinfo) && _ghq_box_dist(d)) || return nothing
        end
    end
    bounds = _edge_bounds(dm, info, tctx; pin = true)
    (bounds === nothing || _edge_kinks(dm, info, tctx) === nothing) && return nothing
    lo, hi = bounds
    f = _LaplaceLogfBatch(dm, info, θf, const_cache, ll_cache, tctx)
    b = Float64[clamp(_laplace_value(b_star[j]), lo[j], hi[j]) for j in eachindex(lo)]
    tol = 1.0e-6
    r = _re_kink_snap(dm, info, θf, const_cache, ll_cache, tctx, bounds, b, f(b), tol)
    if r === nothing
        g = _logfb_gradient(f, b)
        all(isfinite, g) || return nothing
        (maximum(abs, g) <= tol && !_edge_reached(b, bounds)) && return b
        r = _edge_pin_kinks(f, b, g, lo, hi, tol, _edge_kinks(dm, info, tctx), nothing)
    end
    return r === nothing ? b : r.b
end

# The Float64 center x̂ lifted to the outer Duals of F (which closes over the Dual θ): the
# coordinates `idx` take the Dual values `v` (a kink location μ(θ)); the others take the
# restricted Newton step with the Float64 curvature P0 = -H, so their partials are the
# implicit-function derivative of the mode with the coordinates `idx` held at `v`. Nested
# Duals (outer Hessians) take a second step.
function _ghq_lift_center(F, x̂::AbstractVector, P0::AbstractMatrix, idx::Vector{Int}, v::AbstractVector)
    g0 = _logfb_gradient(F, Vector{Float64}(x̂))
    T = promote_type(eltype(g0), eltype(v))
    x = convert(Vector{T}, x̂)
    for (k, j) in enumerate(idx)
        x[j] = v[k]
    end
    free = setdiff(eachindex(x̂), idx)
    isempty(free) && return x
    cf = cholesky(Symmetric(P0[free, free]); check = false)
    issuccess(cf) || return x
    for it in 1:(T <: ForwardDiff.Dual{<:Any, <:ForwardDiff.Dual} ? 2 : 1)
        g = (it == 1 && isempty(idx)) ? g0 : _logfb_gradient(F, x)
        x[free] .+= cf \ g[free]
    end
    return x
end

# Mode-centered measure for `scale_fallback` when -H at the mode b is not positive definite.
# Any invertible S gives the same integral (b = b* + S z with log|det S| of that S in the
# correction; AghqLean `integral_whitened`), so only the accuracy of the rule changes. The
# scale is built in Float64 and again under the outer Duals with the same construction
# (`_ghq_fallback_scale`), so the gradient is that of the evaluated rule; the jitter, adaptive
# or not, is recomputed from the Dual matrix. `nothing`: no such scale.
function _ghq_fallback_measure(
        dm::DataModel, info::REBatchInfo, θu_re::ComponentArray, const_cache, ll_cache::_LLCache,
        prior::AbstractREMeasure, b, scale::NamedTuple
    )
    b = Vector{Float64}(map(_laplace_value, b))
    θ_val = _laplace_floatize(θu_re)
    F = _LaplaceLogfBatch(dm, info, θ_val, const_cache, ll_cache)
    sc = _ghq_fallback_scale(F, b, dm, info, θ_val, const_cache, ll_cache, prior, scale)
    sc === nothing && return nothing
    prior_logf = _CenteredPriorLogf(dm, info, θu_re, ll_cache)
    if eltype(θu_re) <: ForwardDiff.Dual
        Fd = _LaplaceLogfBatch(dm, info, θu_re, const_cache, ll_cache)
        x = _ghq_lift_stationary(Fd, b)
        scd = _ghq_fallback_scale(Fd, x, dm, info, θu_re, const_cache, ll_cache, prior, scale)
        if scd !== nothing
            T = promote_type(eltype(x), eltype(scd[1]))
            return CenteredREMeasure(
                convert(Vector{T}, x), LowerTriangular(convert(Matrix{T}, scd[1])),
                convert(T, scd[2]), prior_logf, get_n_b(info)
            )
        end
    end
    return CenteredREMeasure(b, sc..., prior_logf, get_n_b(info))
end

# (S, log|det S|) at x for `scale.fallback`, generic in the element type: (-M + jI)^{-1} = S S'
# with M the Hessian of F (`:jitter`) or minus the Gauss-Newton curvature with the prior
# precision (`:gauss_newton`), j = 0 when -M is definite, else the jitter ladder of
# `_laplace_cholesky_negH`; failing that S S' = the prior covariance of a `GaussianRE` prior.
function _ghq_fallback_scale(F, x, dm, info, θ, const_cache, ll_cache, prior, scale)
    h = scale.hess
    negM = scale.fallback === :gauss_newton ?
        _focei_negH_batch(dm, info, θ, x, const_cache, ll_cache; interaction = true) :
        -_fd(ForwardDiff.hessian, F, x)
    if all(v -> isfinite(_laplace_value(v)), negM)
        chol, _ = _laplace_cholesky_negH(
            -negM; jitter = h.jitter, max_tries = h.max_tries, growth = h.growth,
            adaptive = h.adaptive, scale_factor = h.scale_factor
        )
        if issuccess(chol)
            Linv = inv(chol.L)
            cS = cholesky(Symmetric(Linv' * Linv); check = false)
            issuccess(cS) && return (cS.L, -sum(log, diag(chol.L)))
        end
    end
    prior isa GaussianRE || return nothing
    Lp = eltype(θ) <: ForwardDiff.Dual ? Matrix(prior.L) : map(_laplace_value, Matrix(prior.L))
    cP = cholesky(Symmetric(Lp * Lp'); check = false)
    issuccess(cP) || return nothing
    return (cP.L, sum(log, diag(cP.L)))
end

# Float64 point b of F (closing over the Dual θ) lifted to the Duals as the solution x(θ) of
# ∇F(x, θ) = ∇F(b, θ₀), by Newton steps with P = (-H)⁻¹ at b: x keeps the value b, so the Dual
# rule is the Float64 one, and has the implicit-function partials P ∂θ∇F also when b is not
# stationary (a loose inner tolerance). Nested Duals (outer Hessians) take a second step.
# `strict`: a point that is not stationary keeps the center fixed. Used with Laplace random
# effects or a nonsmooth outcome, whose kinks can pin the mode, and with an indefinite H, where
# b is no maximizer.
function _ghq_lift_point(F, b::Vector{Float64}, P::AbstractMatrix, strict::Bool)
    g = _fd(ForwardDiff.gradient, F, b)
    r = map(_laplace_value, g)
    strict && maximum(abs, P * r; init = 0.0) > 1.0e-6 && return b
    x = b .+ P * (g .- r)
    eltype(x) <: ForwardDiff.Dual{<:Any, <:ForwardDiff.Dual} &&
        (x = x .+ P * (_fd(ForwardDiff.gradient, F, x) .- r))
    return x
end

# `_ghq_lift_point` (strict) with the exact, possibly indefinite, Hessian at b; a singular H
# keeps the center fixed.
function _ghq_lift_stationary(F, b::Vector{Float64})
    H = map(_laplace_value, _fd(ForwardDiff.hessian, F, b))
    f = lu(-H; check = false)
    issuccess(f) || return b
    return _ghq_lift_point(F, b, inv(f), true)
end

# Mode x̂ (Float64) of F, which closes over the Dual θ, lifted to the Duals by
# `_ghq_lift_point` with P = S0 S0' = (-H)⁻¹: its partials are dx̂/dθ = (-H)⁻¹ ∂θ∇F, the
# implicit-function sensitivity Laplace uses (`dbdθ`). The Hessian at the lifted mode then
# carries ∂θH + ∂ₓH·dx̂/dθ. Returns (x, S, log|det S|) with S S' = (-H)⁻¹, or `nothing` (then
# the caller keeps the Float64 center and scale).
function _ghq_lift_mode(F, x̂::AbstractVector, S0::AbstractMatrix, strict::Bool)
    x = _ghq_lift_point(F, Vector{Float64}(x̂), S0 * S0', strict)
    return _ghq_lifted_rule(x, -_fd(ForwardDiff.hessian, F, x))
end

# (x, S, log|det S|) with S S' = negH⁻¹, or `nothing`.
function _ghq_lifted_rule(x::AbstractVector, negH::AbstractMatrix)
    all(h -> isfinite(_laplace_value(h)), negH) || return nothing
    L = cholesky(Symmetric(negH); check = false)
    issuccess(L) || return nothing
    Linv = inv(L.L)
    cS = cholesky(Symmetric(Linv' * Linv); check = false)
    issuccess(cS) || return nothing
    return convert.(eltype(negH), x), cS.L, -sum(log, diag(L.L))
end

# `_ghq_lift_mode` for a batch with a nonsmooth outcome (#665). A mode on a kink of the
# outcome density is not stationary; its partials are those of the mode held on the kinks
# (`_kink_sensitivity`). The scale is that of `build_centered_re_measure` at the lifted mode
# and the Dual θ: the Fisher-information curvature (`fisher`), else the exact Hessian.
function _ghq_lift_nonsmooth(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, x̂::AbstractVector,
        const_cache::REConstantsCache, cache::_LLCache, fisher::Bool
    )
    F = _LaplaceLogfBatch(dm, info, θ, const_cache, cache)
    ks = _kink_active_set(dm, info, θ, x̂, const_cache, cache)[2]
    x = if ks === nothing
        H = _laplace_hessian_b(dm, info, _laplace_floatize(θ), x̂, const_cache, cache, nothing, 1)
        C = cholesky(Symmetric(-H); check = false)
        issuccess(C) || return nothing
        _ghq_lift_point(F, Vector{Float64}(x̂), inv(C), true)
    else
        _ghq_kink_center(dm, info, θ, x̂, const_cache, cache, ks)
    end
    x === nothing && return nothing
    negH = fisher ? _focei_negH_batch(dm, info, θ, x, const_cache, cache; interaction = true) :
        -_fd(ForwardDiff.hessian, F, x)
    return _ghq_lifted_rule(x, negH)
end

# Mode x̂ on the kinks `ks` with its θ-partials, one Dual level at a time: the sensitivity
# of the level below multiplies the partials of this one, so nested Duals stay exact.
_ghq_kink_center(dm, info, θ, x̂, const_cache, cache, ks) = x̂
function _ghq_kink_center(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray{<:ForwardDiff.Dual}, x̂,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet
    )
    θd = ComponentArrays.getdata(θ)
    θv = ComponentArray(map(ForwardDiff.value, θd), getaxes(θ))
    xv = _ghq_kink_center(dm, info, θv, x̂, const_cache, cache, ks)
    xv === nothing && return nothing
    s = _kink_sensitivity(dm, info, θv, xv, const_cache, cache, ks)
    s === nothing && return nothing
    return xv .+ s.dbdθ * (θd .- ComponentArrays.getdata(θv))
end

# Warns (once per fit) about the batches with a `Distributions.Laplace` outcome whose rule
# keeps the exact-Hessian scale (#665): those of `_warn_nonsmooth_fallback`, and those with a
# bounded-support random effect, whose rule is scaled in the reference space.
function _ghq_warn_nonsmooth(dm::DataModel, batch_infos, θu, const_cache, ll_cache)
    _warn_nonsmooth_fallback(dm, batch_infos, θu, const_cache, ll_cache, "GHQuadrature")
    c = ll_cache isa AbstractVector ? first(ll_cache) : ll_cache
    θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
    any(batch_infos) do info
        get_n_b(info) > 0 || return false
        m = try
            build_re_measure_from_batch(info, θ_re, const_cache, dm, c)
        catch err   # a scale that is invalid at the start: the fit moves the start later
            _is_numeric_error(err) || rethrow()
            return false
        end
        (m isa CompositeRE && !m.unbounded) || return false
        b0 = _laplace_default_b0(dm, info, θ_re, const_cache, c)
        return _nonsmooth_class(dm, info, θ_re, b0, const_cache, c) == 1
    end || return nothing
    @warn "GHQuadrature: an outcome is Distributions.Laplace, in a batch with a bounded-support " *
        "random effect. The rule of such a batch is scaled by the exact Hessian in the " *
        "reference space of the random effects. At a mode on a kink of the log-density (an " *
        "observation with zero residual) that Hessian is one-sided, so the objective can jump " *
        "between neighbouring parameter values, and its value converges only slowly as the " *
        "level rises. Use Laplace, SAEM or MCEM for this model."
    return nothing
end

"""
    _build_anisotropic_batch_grid(dm, info, level::NamedTuple) -> GHQuadratureNodes

Build (or retrieve from cache) the tensor-product anisotropic grid for this
batch.  `level` is a NamedTuple mapping RE name → Int level.  RE groups not
present in `level` default to level 1.

Returns the concatenated tensor-product grid over all RE groups that have
free levels (non-zero dimension) in this batch.
"""
function _anisotropic_dims_levels(dm::DataModel, info::REBatchInfo, level::NamedTuple)
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    unknown = setdiff(collect(keys(level)), re_names)
    isempty(unknown) ||
        error("GHQuadrature: unknown random effect(s) in `level`: $(join(unknown, ", ")). Declared random effects: $(join(re_names, ", ")).")
    dims = Int[]
    levels = Int[]
    for (ri, re_name) in enumerate(re_names)
        re_info = get_re_info(info)[ri]
        # Total free RE dimension for this RE group in this batch
        total_dim = sum(length(r) for r in get_ranges(re_info); init = 0)
        total_dim == 0 && continue
        l = haskey(level, re_name) ? getproperty(level, re_name) : 1
        push!(dims, total_dim)
        push!(levels, l)
    end
    return dims, levels
end

function _build_anisotropic_batch_grid(
        dm::DataModel, info::REBatchInfo, level::NamedTuple
    )
    dims, levels = _anisotropic_dims_levels(dm, info, level)
    isempty(dims) && error("_build_anisotropic_batch_grid: no free RE dimensions found")
    return get_anisotropic_grid(dims, levels)
end

# ---------------------------------------------------------------------------
# Cache pre-population helpers
# ---------------------------------------------------------------------------

# Pre-build all grids needed for this fit so concurrent use is thread-safe.
function _prepopulate_ghq_cache(dm::DataModel, batch_infos, level)
    if level === :auto || level isa _TensorLevel
        for info in batch_infos
            n = get_n_b(info)
            n > 0 || continue
            lv = level === :auto ? _ghq_auto_batch_level(dm, info) : level
            lv isa Int && (get_sparse_grid(n, lv); continue)
            _ghq_tensor_grid(nothing, n, lv.level, _max_tensor_nodes(lv)) === nothing && get_sparse_grid(n, lv.level)
        end
        return nothing
    end
    return if level isa Int
        for d in unique(get_n_b(info) for info in batch_infos)
            d > 0 && get_sparse_grid(d, level)
        end
    else
        # Anisotropic: build the per-batch tensor-product grids
        for info in batch_infos
            get_n_b(info) > 0 && _build_anisotropic_batch_grid(dm, info, level)
        end
    end
end

# Node-count upper bound for a batch grid, without building it.
function _batch_grid_bound(dm::DataModel, info::REBatchInfo, level)
    level === :auto && (level = _ghq_auto_batch_level(dm, info))
    if level isa _TensorLevel
        t = Float64(level.level)^get_n_b(info)
        return t <= _max_tensor_nodes(level) ? t : ghq_points_bound(get_n_b(info), level.level)
    end
    level isa Int && return ghq_points_bound(get_n_b(info), level)
    dims, levels = _anisotropic_dims_levels(dm, info, level)
    return prod(ghq_points_bound(d, l) for (d, l) in zip(dims, levels); init = 1.0)
end

# Hard ceiling: above this the grid cannot be built (it is one likelihood
# evaluation per node, and the grid itself runs into tens of GB).
const GHQ_MAX_NODES = 1_000_000

# Warn above `threshold` nodes, refuse above `GHQ_MAX_NODES`. Must run BEFORE any
# grid is built — building the grid is what exhausts memory on oversized batches.
function _check_batch_grid_sizes(
        dm::DataModel, batch_infos, level, threshold::Int,
        ctx::AbstractString
    )
    for (bi, info) in enumerate(batch_infos)
        get_n_b(info) == 0 && continue
        npts = _batch_grid_bound(dm, info, level)
        if npts > GHQ_MAX_NODES
            error(
                "$ctx: RE batch $bi has joint random-effect dimension " *
                    "$(get_n_b(info)) and needs ~$(round(npts, sigdigits = 3)) " *
                    "quadrature nodes at level $level (limit $GHQ_MAX_NODES). " *
                    "Reduce `level`, split the batch, or use Laplace/FOCEI/SAEM."
            )
        end
        npts > threshold &&
            @warn "$ctx: RE batch $bi needs ~$(round(Int, npts)) quadrature nodes. " *
            "Consider reducing `level` or checking your RE batch structure."
    end
    return nothing
end

# ---------------------------------------------------------------------------
# _fit_model dispatch
# ---------------------------------------------------------------------------

function _fit_model_scalar(
        dm::DataModel, method::GHQuadrature, args...;
        constants::NamedTuple = NamedTuple(),
        constants_re::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_data_model::Bool = true
    )
    fit_kwargs = (
        constants = constants,
        constants_re = constants_re,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model,
        extra_objective = extra_objective,
    )

    # ── Validate ────────────────────────────────────────────────────────────
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) &&
        error("GHQuadrature requires random effects. Use MLE/MAP for fixed-effects-only models.")

    _ghq_validate_re_distributions(dm)

    fe = get_fixed(get_model(dm))
    fixed_names = get_names(fe)
    isempty(fixed_names) && error("GHQuadrature requires at least one fixed effect.")
    fixed_set = Set(fixed_names)
    _validate_constant_names(fixed_set, constants)
    all(name in keys(constants) for name in fixed_names) &&
        error("GHQuadrature requires at least one free fixed effect.")

    layout = free_parameter_layout(
        fe; constants = constants,
        theta0_untransformed = theta_0_untransformed
    )
    free_names = layout.free_names
    inv_transform = layout.inv_transform

    inner_opts = _resolve_inner_options(method.inner, dm)
    multistart_opts = _resolve_multistart_options(method.multistart, inner_opts)

    # ── Infrastructure ───────────────────────────────────────────────────────
    # Simplex REs are integrated in their ALR chart, as in the Laplace family (#509).
    pairing, batch_infos, const_cache = _build_re_chart_batch_infos(dm, constants_re)
    method = _ghq_resolve_auto_level(method, dm, batch_infos)

    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true
    )

    _ghq_warn_nonsmooth(
        dm, batch_infos,
        theta_0_untransformed === nothing ? get_θ0_untransformed(fe) : theta_0_untransformed,
        const_cache, ll_cache
    )
    _ghq_warn_edge_level(dm, batch_infos, method.level)

    # Pre-populate sparse-grid cache for all unique free-RE dimensions.
    _check_batch_grid_sizes(dm, batch_infos, method.level, 10_000, "GHQuadrature")
    _prepopulate_ghq_cache(dm, batch_infos, method.level)

    # EB-mode cache (used post-hoc for get_random_effects).
    n_batches = length(batch_infos)
    Tθ = eltype(layout.θ0_free_t)
    ebe_cache = _init_laplace_eval_cache(n_batches, Tθ)
    mb = _minibatch_state(_update_schedule(method), n_batches, rng)
    # The ref lets the post-solve full-data evaluation switch mini-batching off.
    mb_ref = Ref{Union{Nothing, typeof(mb)}}(mb)

    # ── Objective ────────────────────────────────────────────────────────────
    θ0_free_t = layout.θ0_free_t
    axs_free = layout.axs
    axs_full = layout.axs_full
    free_idx = layout.free_idx
    θ_const_t_vec = layout.θ_const_t_vec

    # The optimizer works on the preconditioned offset z; everything below stays on θt.
    # `true`: step 1 for the means of exponentiated random effects. Only here: with it, Laplace and
    # FOCEI lost good fits from starts near the optimum, and the other methods were not tested enough.
    scale_kw = _ghq_scale_kwargs(method)
    θ0_pc, s_pc, _θt_from_z, _z_from_θt = _precondition_maps(
        get_model(dm), free_names, θ0_free_t, axs_free, _precondition_on(method), true
    )

    bstars_at!(θu_re, active = nothing) = _laplace_get_bstar!(
        ebe_cache, dm, batch_infos,
        _laplace_floatize(θu_re), const_cache, ll_cache;
        optimizer = inner_opts.optimizer,
        optim_kwargs = inner_opts.kwargs,
        adtype = inner_opts.adtype,
        grad_tol = inner_opts.grad_tol,
        multistart = multistart_opts,
        rng = rng,
        serialization = serialization,
        active_batches = active
    )
    θu_re_of(z) = _symmetrize_psd_params(
        inv_transform(
            _merge_free_into_full(
                θ_const_t_vec, free_idx, ComponentArrays.getdata(_θt_from_z(z)), axs_full
            )
        ),
        get_fixed(get_model(dm))
    )

    function obj(z, p)
        st = _minibatch_current!(mb_ref[])
        active = _minibatch_active(st)
        θt_free = _θt_from_z(z)
        T = eltype(θt_free)
        infT = convert(T, Inf)

        θt_full = _merge_free_into_full(
            θ_const_t_vec, free_idx, ComponentArrays.getdata(θt_free), axs_full
        )
        θu = inv_transform(θt_full)
        θu_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))

        # One warm-started EBE pass per θ feeds the adaptive quadrature centers; the
        # per-batch fallback inside `_ghq_batch_ll` would cold-start every solve.
        bstars = bstars_at!(θu_re, active)
        xtab = _batches_refree_table(dm, batch_infos, θu_re, ll_cache, active)

        # Both branches fill the same per-batch vector and reduce it with the same
        # `sum`, so the objective is bit-identical under `EnsembleSerial` and
        # `EnsembleThreads` instead of differing by the accumulation order (#151).
        results = Vector{T}(undef, length(batch_infos))
        if ll_cache isa AbstractVector
            bad = Threads.Atomic{Bool}(false)
            # Each task owns cache slot `c` — `Threads.threadid()` indexing is
            # unsafe under task migration (two tasks could share one cache slot).
            _greedy_foreach(length(batch_infos), length(ll_cache)) do bi, c
                active !== nothing && !(bi in active) && return
                # Weight 0 is removal: skip before evaluating (invalid data there gives -Inf).
                if bad[] || iszero(_batch_weight(dm, get_inds(batch_infos[bi])))
                    results[bi] = zero(T)
                    return
                end
                bll = _ghq_batch_ll(
                    dm, batch_infos[bi], θu_re, const_cache,
                    ll_cache[c], method.level, bstars[bi],
                    _laplace_mode_hess(ebe_cache.hess_cache, bi, bstars[bi]); scale = scale_kw, xtab = xtab
                )
                if bll == -Inf
                    Threads.atomic_or!(bad, true)
                    results[bi] = zero(T)
                else
                    # `convert`, not `T(bll)`: when `T` is a Dual and `bll` is the same
                    # Dual type, the constructor tries `Float64(::Dual)` and throws.
                    results[bi] = _batch_weight(dm, get_inds(batch_infos[bi])) * convert(T, bll)
                end
            end
            bad[] && return infT
        else
            for (bi, info) in enumerate(batch_infos)
                active !== nothing && !(bi in active) && continue
                if iszero(_batch_weight(dm, get_inds(info)))
                    results[bi] = zero(T)
                    continue
                end
                bll = _ghq_batch_ll(
                    dm, info, θu_re, const_cache, ll_cache,
                    method.level, bstars[bi],
                    _laplace_mode_hess(ebe_cache.hess_cache, bi, bstars[bi]); scale = scale_kw, xtab = xtab
                )
                bll == -Inf && return infT
                results[bi] = _batch_weight(dm, get_inds(info)) * convert(T, bll)
            end
        end
        total = st === nothing ? sum(results) : st.scale * sum(results[bi] for bi in st.selected)
        return -total + convert(T, _penalty_value(θu, penalty)) +
            (extra_objective === nothing ? zero(T) : convert(T, extra_objective(θu)))
    end

    # ── Bounds ───────────────────────────────────────────────────────────────
    optf = OptimizationFunction(obj, method.adtype; hess_prototype = _hess_prototype(method.optimizer))
    lb, ub, use_bounds, θ0_init = _resolve_optim_bounds(
        fe, free_names, θ0_free_t, method.optimizer, method.lb, method.ub, constants;
        ignore_model_bounds = method.ignore_model_bounds, method_label = "GHQuadrature"
    )
    fit_bounds = _fit_bounds_by_name(fe, free_names, lb, ub, use_bounds, method.ignore_model_bounds)

    z0 = _z_from_θt(θ0_init)
    # Start repair (as in Laplace/SAEM): a start with a non-finite objective (e.g. an RE
    # scale that is invalid at θ0) ends the fit at once; move it along the transformed
    # segment toward the declared initial values to the first feasible point.
    let f0 = obj(z0, nothing)
        if !isfinite(f0)
            θd = free_parameter_layout(fe; constants = constants).θ0_free_t
            use_bounds && (θd = _clamp_inside.(θd, lb, ub))
            for λ in (0.5 .^ (1:8)..., 0.0)
                zλ = _z_from_θt(λ .* θ0_init .+ (1 - λ) .* θd)
                if isfinite(obj(zλ, nothing))
                    @warn "GHQuadrature: the objective is not finite at the given start; moved the start toward the model's declared initial values (λ = $(λ))."
                    z0 = zλ
                    break
                end
            end
        end
    end
    lb_z = _z_from_θt(lb)
    ub_z = _z_from_θt(ub)
    opt_use, use_bounds = _bounded_optimizer(method.optimizer, use_bounds, lb_z, ub_z)
    prob = use_bounds ? OptimizationProblem(optf, z0; lb = lb_z, ub = ub_z) :
        OptimizationProblem(optf, z0)
    invalidate! = _LaplaceMinibatchInvalidate(nothing, ebe_cache)
    solve_kwargs = _minibatch_solve_kwargs(method.optim_kwargs, opt_use, mb, invalidate!)
    _probe_forwarddiff_objective(obj, method.adtype, z0, method)
    # Warm-start the EB modes only from accepted iterates (as AcceptedWarmStarts), so the
    # objective depends on θ alone: warm starts from a far rejected trial made the line
    # search fail near the start (#456).
    if mb === nothing
        ebe_cache.warm = [Float64[] for _ in 1:n_batches]
        bstars_at!(θu_re_of(z0))
        _commit_warm!(ebe_cache)
        function at_accepted!(state, _)
            bstars_at!(θu_re_of(state.u))
            _commit_warm!(ebe_cache)
            return false
        end
        solve_kwargs = merge(
            solve_kwargs,
            (;
                callback = _AcceptedWarmCallback(
                    at_accepted!, get(solve_kwargs, :callback, nothing)
                ),
            )
        )
    end
    sol = Optimization.solve(prob, opt_use; solve_kwargs...)

    # Mini-batched objectives are per-minibatch; re-evaluate on all batches at the fitted θ.
    final_obj = sol.objective
    if mb !== nothing
        mb_ref[] = nothing
        invalidate!()
        final_obj = obj(sol.u, nothing)
    end

    # ── Extract solution ─────────────────────────────────────────────────────
    # Mapped back here so both consumers below (the post-hoc EB modes and `FitParameters`) see θt.
    θ_hat_t_raw = _θt_from_z(sol.u)
    θ_hat_t_free = θ_hat_t_raw isa ComponentArray ?
        θ_hat_t_raw : ComponentArray(θ_hat_t_raw, axs_free)
    θ_hat_t = _merge_free_into_full(
        θ_const_t_vec, free_idx, ComponentArrays.getdata(θ_hat_t_free), axs_full
    )
    θ_hat_u = inv_transform(θ_hat_t)
    niter = hasproperty(sol, :stats) && hasproperty(sol.stats, :iterations) ?
        sol.stats.iterations : missing
    # Before the cold EB re-solve below, which discards the probe's warm state.
    obj_z(z) = obj(z, nothing)
    converged = _postfit_converged(
        sol.retcode == SciMLBase.ReturnCode.Success, string(nameof(typeof(method))), dm,
        opt_use; niter = niter, f = mb === nothing ? obj_z : nothing,
        g = z -> _objective_gradient(obj, z), z = sol.u,
        lb = use_bounds ? lb_z : nothing, ub = use_bounds ? ub_z : nothing,
        θt_start = θ0_free_t, θt_hat = θ_hat_t
    )

    # ── Post-hoc EB mode finding (for get_random_effects) ────────────────────
    # Cold-solve the modes at θ̂: a warm start returns the stale residual of whichever θ
    # the optimizer tried last (same warm-start issue as the Laplace family).
    invalidate!()
    fill!(ebe_cache.bstar_cache.has_bstar, false)
    ebe_cache.warm = nothing
    _laplace_get_bstar!(
        ebe_cache, dm, batch_infos, θ_hat_u, const_cache, ll_cache;
        optimizer = inner_opts.optimizer,
        optim_kwargs = inner_opts.kwargs,
        adtype = inner_opts.adtype,
        grad_tol = inner_opts.grad_tol,
        multistart = multistart_opts,
        rng = rng,
        serialization = serialization,
        # modes held on a support edge count as converged in the EBE check (#594)
        edge = _edge_possible(dm)
    )

    # Post-hoc EBE diagnostic (#311), same check as the Laplace family.
    _warn_ebe_grad_tol(
        ebe_cache, dm, batch_infos, θ_hat_u, const_cache, ll_cache,
        inner_opts.grad_tol; label = string(nameof(typeof(method)))
    )
    # Modes at a kink of a random-effect density (#595, #607): a note where the rule is split,
    # a warning where it is not.
    _re_kink_postfit(
        string(nameof(typeof(method))), dm, batch_infos, θ_hat_u, ebe_cache.bstar_cache.b_star,
        const_cache, ll_cache; ghq = true
    ) && (converged = false)
    # Where a mode splits the nodes are spread far too wide, and the fit can end there as a
    # Laplace fit does. Batches with bounded random effects use another rule.
    singular = isfinite(final_obj) && !_edge_possible(dm) && _warn_singular_modes(
        ebe_cache, dm, batch_infos, θ_hat_u, const_cache, ll_cache,
        string(nameof(typeof(method))); ghq = true
    )
    singular && (converged = false)

    n_prior = Ref(0)
    let c = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache,
            θ_re = _symmetrize_psd_params(θ_hat_u, get_fixed(get_model(dm)))
        for (bi, info) in enumerate(batch_infos)
            iszero(_batch_weight(dm, get_inds(info))) && continue
            _ghq_batch_ll(dm, info, θ_re, const_cache, c, 1, ebe_cache.bstar_cache.b_star[bi]; n_prior = n_prior, scale = scale_kw)
        end
    end
    _ghq_warn_prior_rule(string(nameof(typeof(method))), n_prior[])

    rule_check = _ghq_rule_check(
        dm, batch_infos, θ_hat_u, const_cache, ll_cache, method.level,
        ebe_cache.bstar_cache.b_star, scale_kw
    )

    # ── Build result ─────────────────────────────────────────────────────────
    isfinite(final_obj) ||
        _warn_nonfinite_fit(dm, θ_hat_u, string(nameof(typeof(method))))
    summary = FitSummary(
        final_obj,
        converged,
        FitParameters(θ_hat_t, θ_hat_u),
        NamedTuple()
    )
    diagnostics = FitDiagnostics(
        (;), (optimizer = method.optimizer,),
        (retcode = sol.retcode,), NamedTuple()
    )
    raw = hasproperty(sol, :original) ? sol.original : sol
    # EB modes are stored on the natural scale (simplex REs are solved in the ALR chart).
    _best_part_modes!(ebe_cache, dm, batch_infos, θ_hat_u, const_cache, ll_cache)
    eb_modes = ebe_cache.bstar_cache.b_star
    any(info -> any(_is_chart, get_re_info(info)), batch_infos) && (
        eb_modes = [
            _natural_from_chart(batch_infos[bi], eb_modes[bi]) for bi in eachindex(batch_infos)
        ]
    )
    notes = singular ?
        merge(rule_check, (; not_converged = ["an empirical Bayes mode is near a point where it splits (-H close to singular)"])) :
        rule_check
    result = GHQuadratureResult(sol, final_obj, niter, raw, notes, eb_modes)
    return FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, args,
        _with_data_fingerprint(merge(fit_kwargs, (; fit_bounds = fit_bounds)), dm, store_data_model)
    )
end

# ---------------------------------------------------------------------------
# `level = :auto`: error-controlled level
# ---------------------------------------------------------------------------
# Fit at the dimension-based base level (`_ghq_resolve_auto_level`), then compare the
# marginal log-likelihood at θ̂ under that rule and the next finer one; while they differ
# by more than _GHQ_AUTO_TOL nats (whole data set), refit from θ̂ at the finer level.
# 1e-2 nats (#456): at 0.5 a Poisson GLMM stopped at a level whose ω was 5 % off the MLE.
# Refinement is limited to scalar batches, where finer rules are nearly free.
# A fixed level cannot serve every model: binary outcomes with a large RE variance
# (toenail data, RE sd ~4) need ~15 nodes per dimension — level 3 there moves the
# estimates by many standard errors — while most models are exact at level 3.
const _GHQ_AUTO_TOL = 1.0e-2
# multi-dimensional batches: warn when the next finer rule differs by more than this
const _GHQ_RULE_CHECK_TOL = 0.5
const _GHQ_AUTO_MAX_REFINE = 4
const _GHQ_AUTO_MAX_NODES = 2_000
_ghq_next_level(level::Int, maxdim::Int) = maxdim <= 1 ? 2level + 1 : level + 2
_ghq_next_level(level::_GHQTensorLevel, maxdim::Int) = _GHQTensorLevel(level.level + 2)

# Post-fit accuracy check for multi-RE batches (#424), which `:auto` does not refine: the
# marginal at θ̂ under the fitted rule and the next finer one, and the batches whose signed
# sum fell back to the level-1 rule. Stored in the result notes; warns when they disagree.
function _ghq_rule_check(dm, batch_infos, θu, const_cache, ll_cache, level, bstars, scale = NamedTuple())
    level isa Union{Int, _GHQTensorLevel} || return NamedTuple()
    maxdim = maximum(get_n_b, batch_infos; init = 0)
    maxdim >= 2 || return NamedTuple()
    L2 = _ghq_next_level(level, maxdim)
    finer = all(
        info -> get_n_b(info) == 0 || _batch_grid_bound(dm, info, L2) <= _GHQ_AUTO_MAX_NODES,
        batch_infos
    )
    if !finer
        nmax = maximum(info -> get_n_b(info) == 0 ? 0 : _batch_grid_bound(dm, info, L2), batch_infos)
        @warn "GHQuadrature: the post-fit rule check was skipped: the level-$L2 rule needs " *
            "up to $(nmax < 1.0e15 ? round(Int, nmax) : nmax) nodes per batch, above the limit of $_GHQ_AUTO_MAX_NODES, so the " *
            "accuracy of the level-$level rule at the estimate is not checked " *
            "(`get_notes(res).rule_check.loglikelihood_finer` is NaN)."
    end
    c = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
    ll, ll2 = 0.0, finer ? 0.0 : NaN
    fallback_batches = Int[]
    for (bi, info) in enumerate(batch_infos)
        w = _batch_weight(dm, get_inds(info))
        (get_n_b(info) == 0 || iszero(w)) && continue
        b = bstars[bi]
        v = _ghq_batch_ll(dm, info, θ_re, const_cache, c, level, b; fallback = false, scale = scale)
        if !isfinite(v)
            v = _ghq_batch_ll(dm, info, θ_re, const_cache, c, 1, b; scale = scale)
            isfinite(v) && push!(fallback_batches, bi)
        end
        ll += w * v
        finer && (ll2 += w * _ghq_batch_ll(dm, info, θ_re, const_cache, c, L2, b; scale = scale))
    end
    isempty(fallback_batches) || @warn "GHQuadrature: at the estimate the level-$level sum " *
        "of RE batch(es) $fallback_batches is not positive and uses the level-1 rule; the " *
        "estimates are not reliable. Use a higher `level`, Laplace, or SAEM/MCEM."
    if isfinite(ll) && isfinite(ll2) && abs(ll2 - ll) > _GHQ_RULE_CHECK_TOL
        @warn "GHQuadrature: at the estimate the marginal log-likelihood is " *
            "$(round(ll; sigdigits = 6)) at level $level and $(round(ll2; sigdigits = 6)) at " *
            "level $L2. The rule is not accurate for these multi-dimensional random-effect " *
            "batches, so the estimates may be off; use a higher `level`."
    end
    return (
        rule_check = (
            level = level, loglikelihood = ll, finer_level = L2,
            loglikelihood_finer = ll2, fallback_batches = fallback_batches,
        ),
    )
end

# Holds the warnings of a fit whose level may still be discarded (`:auto`, vector
# `level`), so that only the returned fit reports them; lower levels pass through.
struct _GHQHeldLogs <: Logging.AbstractLogger
    parent::Logging.AbstractLogger
    records::Vector{Any}
    lock::ReentrantLock
end
Logging.min_enabled_level(l::_GHQHeldLogs) = Logging.min_enabled_level(l.parent)
Logging.shouldlog(l::_GHQHeldLogs, args...) = Logging.shouldlog(l.parent, args...)
Logging.catch_exceptions(l::_GHQHeldLogs) = Logging.catch_exceptions(l.parent)
function Logging.handle_message(l::_GHQHeldLogs, level, args...; kwargs...)
    level >= Logging.Warn || return Logging.handle_message(l.parent, level, args...; kwargs...)
    lock(() -> push!(l.records, (level, args, kwargs)), l.lock)
    return nothing
end

function _ghq_held(f)
    logs = _GHQHeldLogs(Logging.current_logger(), Any[], ReentrantLock())
    v = try
        Logging.with_logger(f, logs)
    catch
        _ghq_replay(logs)
        rethrow()
    end
    return v, logs
end

function _ghq_replay(logs::_GHQHeldLogs)
    for (level, args, kwargs) in logs.records
        Logging.handle_message(Logging.current_logger(), level, args...; kwargs...)
    end
    return nothing
end

# Start of the next finer fit: the estimate, but the start of the fit where a mode splits at
# the estimate, which would hold the next fit as well.
_ghq_next_start(res, θ0) =
    haskey(get_notes(res), :not_converged) ? θ0 : get_params(res; scale = :untransformed)

function _ghq_fit_auto(
        dm::DataModel, method::GHQuadrature, args...;
        theta_0_untransformed = nothing, kwargs...
    )
    constants_re = _normalize_constants_re(dm, get(kwargs, :constants_re, NamedTuple()))
    _, infos, _ = _build_re_chart_batch_infos(dm, constants_re)
    m = _ghq_resolve_auto_level(method, dm, infos)
    res, logs = _ghq_held(
        () -> _fit_model_scalar(dm, m, args...; theta_0_untransformed = theta_0_untransformed, kwargs...)
    )
    # Refinement only for scalar random effects (1-D batches): there the finer rules are
    # nearly free and the base level is most often too coarse (binary data with a large RE
    # variance). Multi-dimensional/bounded batches keep the base rule: on M05 (two bounded
    # REs) the level-5 error hovers around the tolerance, so starts refined differently
    # (objectives at different levels) and the fit cost rose 4x without better estimates.
    maxdim = maximum((get_n_b(info) for info in infos); init = 0)
    maxdim == 1 || (_ghq_replay(logs); return res)
    ode = (
        ode_args = get(kwargs, :ode_args, ()), ode_kwargs = get(kwargs, :ode_kwargs, NamedTuple()),
        scale = _ghq_scale_kwargs(method),
    )
    # one comparison more than refinements, so the last refined rule is checked as well
    for k in 0:_GHQ_AUTO_MAX_REFINE
        L, L2 = m.level, _ghq_next_level(m.level, maxdim)
        maximum(info -> get_n_b(info) == 0 ? 0 : _batch_grid_bound(dm, info, L2), infos) >
            _GHQ_AUTO_MAX_NODES && break
        θ̂ = get_params(res; scale = :untransformed)
        ll1 = _ghq_marginal_population(dm, θ̂, false; level = L, constants_re = constants_re, ode...)
        ll2 = _ghq_marginal_population(dm, θ̂, false; level = L2, constants_re = constants_re, ode...)
        (isfinite(ll1) && isfinite(ll2)) || break
        abs(ll2 - ll1) <= _GHQ_AUTO_TOL && break
        if k == _GHQ_AUTO_MAX_REFINE
            @warn "GHQuadrature: level = :auto stopped after $_GHQ_AUTO_MAX_REFINE " *
                "refinements; at the estimate the marginal log-likelihood is " *
                "$(round(ll1; sigdigits = 8)) at level $L and $(round(ll2; sigdigits = 8)) at " *
                "level $L2, which differ by more than $_GHQ_AUTO_TOL. Pass a larger `level` " *
                "explicitly for a more accurate fit."
            break
        end
        m = _with_fields(method, (; level = L2))
        θ0 = _ghq_next_start(res, theta_0_untransformed)
        res, logs = _ghq_held(
            () -> _fit_model_scalar(dm, m, args...; theta_0_untransformed = θ0, kwargs...)
        )
    end
    _ghq_replay(logs)
    return res
end

# ---------------------------------------------------------------------------
# Progressive refinement interceptor (level::Vector{Int})
# ---------------------------------------------------------------------------
# The struct is now defined, so this method can reference it safely.

@once function _fit_model(
        dm::DataModel, method::GHQuadrature, args...;
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        kwargs...
    )
    # Enzyme cannot differentiate the objective (threaded batches, ForwardDiff-lifted
    # node placement); fail here instead of with an internal compiler error.
    method.adtype isa Optimization.AutoEnzyme && throw(
        ArgumentError(
            "GHQuadrature does not support adtype = AutoEnzyme(): its node placement is " *
                "differentiated with ForwardDiff. Use AutoForwardDiff() (the default) or AutoFiniteDiff()."
        )
    )
    θ0, lnote = _ghq_laplace_start(dm, method, args, theta_0_untransformed, kwargs)
    res = _ghq_fit_levels(dm, method, args...; theta_0_untransformed = θ0, kwargs...)
    isempty(lnote) && return res
    r = res.result
    result = GHQuadratureResult(r.solution, r.objective, r.iterations, r.raw, merge(r.notes, lnote), r.eb_modes)
    return _with_fields(res, (; result))
end

# `laplace_start`: the Laplace estimate as the start of the quadrature fit, and its note.
function _ghq_laplace_start(dm::DataModel, method::GHQuadrature, args, θ0, kwargs)
    level = method.level
    (
        method.robust.laplace_start && method.update_schedule === :all &&
            (level === :auto || level isa _TensorLevel || !all(==(1), level))
    ) || return θ0, NamedTuple()
    lap = Laplace(;
        optimizer = method.optimizer, optim_kwargs = method.optim_kwargs, adtype = method.adtype,
        inner_options = method.inner, multistart_options = method.multistart,
        hessian_options = method.robust.hess, lb = method.lb, ub = method.ub,
        ignore_model_bounds = method.ignore_model_bounds, precondition = method.precondition
    )
    # its warnings are dropped: the stage only supplies a start
    quiet = _GHQHeldLogs(Logging.current_logger(), Any[], ReentrantLock())
    lres = try
        Logging.with_logger(quiet) do
            _rare(_fit_model)(dm, lap, args...; (; kwargs..., store_data_model = false, theta_0_untransformed = θ0)...)
        end
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    obj = lres === nothing ? NaN : Float64(get_objective(lres))
    θL = lres === nothing ? nothing : get_params(lres; scale = :untransformed)
    used = isfinite(obj) && all(isfinite, θL)
    note = (;
        laplace_start = (;
            used, laplace_objective = obj,
            laplace_iterations = lres === nothing ? missing : get_iterations(lres),
        ),
    )
    return used ? θL : θ0, note
end

function _ghq_fit_levels(
        dm::DataModel, method::GHQuadrature, args...;
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        kwargs...
    )
    level = method.level
    level === :auto && return _ghq_fit_auto(
        dm, method, args...; theta_0_untransformed = theta_0_untransformed, kwargs...
    )
    level isa Vector{Int} || return _fit_model_scalar(
        dm, method, args...;
        theta_0_untransformed = theta_0_untransformed,
        kwargs...
    )
    isempty(level) && error("GHQuadrature: `level` vector must not be empty.")
    all(>(0), level) ||
        error("GHQuadrature: all entries in `level` must be positive integers.")

    θ0 = theta_0_untransformed
    local res, logs
    for lv in level
        inner = _with_fields(method, (; level = lv))
        res, logs = _ghq_held(
            () -> _fit_model_scalar(dm, inner, args...; theta_0_untransformed = θ0, kwargs...)
        )
        θ0 = _ghq_next_start(res, theta_0_untransformed)
    end
    _ghq_replay(logs)
    return res
end
