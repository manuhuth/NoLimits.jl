export FOCEI
export FOCE
export evaluate_objective

using Optimization
using OptimizationOptimJL
using SciMLBase
using ComponentArrays
using Random
using LineSearches
using ForwardDiff
using LinearAlgebra
using Distributions
using SpecialFunctions: trigamma, digamma

# =====================================================================================
# FOCEI / FOCE estimation.
#
# FOCEI is the Laplace approximation with the inner negative Hessian of the log-joint
# replaced by the Gauss-Newton / expected-information form
#
#     𝓗_i  =  Σ_j Jᵢⱼᵀ ℐ(φᵢⱼ) Jᵢⱼ  −  ∇²_η log π_i(η̂_i)
#
# where
#   * φᵢⱼ           are the parameters of observation j's outcome distribution,
#   * Jᵢⱼ = ∂φᵢⱼ/∂η is obtained by one (first-order) ForwardDiff Jacobian through the
#                    formula evaluation (and the ODE solve, if any),
#   * ℐ(φ)          is the closed-form Fisher information of the outcome family
#                    (the "expected information"), evaluated in Distributions.jl's
#                    native parameterization, and
#   * −∇²_η log π   is the exact curvature of the random-effects prior (= Ω⁻¹ for
#                    Normal/MvNormal random effects).
#
# Everything else — the empirical-Bayes inner solve, batching, the (q/2)·log(2π)
# constant, the Cholesky/log-det, caching and the result accessors — is shared with the
# Laplace implementation.  Only the Hessian builder differs, which drops the per-subject
# Hessian from second-order to first-order AD.
#
# FOCE (no interaction) evaluates the dispersion-type parameters at the random-effects
# prior mean mᵢ = mean(πᵢ) (= 0 for centered Normal random effects, the classical case)
# and the location/structural parameters at η. This defines its log-joint (the data term
# of log f, its inner mode and its Laplace curvature alike, #457), so the dispersion
# parameters have no η-sensitivity anywhere.
# =====================================================================================

# -------------------------------------------------------------------------------------
# 1. Fisher-information registry
#
# For each supported outcome family we provide
#   _focei_params(d)                -> Vector of the distribution parameters (flat reals)
#   _focei_expected_information(d)  -> Matrix, the Fisher information ℐ(φ) in params order
#   _focei_dispersion_indices(d)    -> indices of _focei_params that FOCE freezes
#   _focei_is_supported(d)          -> Bool
#
# The Jacobian carries every link / transform / ODE dependence, so ℐ is stored purely in
# the native parameterization.  Distributions without a registered ℐ are rejected up
# front (no numeric fallback by design).
# -------------------------------------------------------------------------------------

_focei_is_supported(::Any) = false
_focei_dispersion_indices(::Any) = Int[]
function _focei_params(d)
    error("FOCEI: distribution $(typeof(d)) is not supported (no closed-form Fisher information). Use Laplace instead, or remove this outcome.")
end
function _focei_expected_information(d)
    error("FOCEI: no closed-form Fisher information for $(typeof(d)). Use Laplace instead.")
end
_focei_paramcount(d) = length(_focei_params(d))

# Public names for the closed-form Fisher-information registry: a reusable asset for any
# first-order / FOCE-style method and for analytic uncertainty quantification.
"""
    expected_information(d::Distribution) -> Matrix

Closed-form Fisher information of the outcome distribution `d` per observation, in the
order of [`outcome_parameters`](@ref)`(d)` and in the native parameterization of
Distributions.jl. Defined for the families for which
[`has_expected_information`](@ref) is `true` (`Normal`, `LogNormal`, `Laplace`, `Cauchy`,
`Exponential`, `Poisson`, `Bernoulli`, `Binomial`, `Geometric`, `Gamma`, `Beta`,
`MvNormal`); other distributions throw an error. For an `MvNormal` with isotropic or
diagonal covariance it is a `Diagonal` matrix. `FOCEI`, `FOCE` and
[`FisherInformationCurvature`](@ref) use it.
"""
const expected_information = _focei_expected_information

"""
    outcome_parameters(d::Distribution) -> Vector

Parameters of the outcome distribution `d` as a flat vector, in the order used by
[`expected_information`](@ref): for example `[μ, σ]` for `Normal`, `[p]` for `Bernoulli`,
`[α, θ]` (shape, scale) for `Gamma`, and for `MvNormal` the mean followed by the
column-major upper triangle of the covariance, or by the common variance (isotropic
covariance, e.g. `MvNormal(μ, σ)`) or the variances (diagonal covariance). Throws an error
for unsupported distributions.
"""
const outcome_parameters = _focei_params

"""
    dispersion_indices(d::Distribution) -> Vector{Int}

Indices into [`outcome_parameters`](@ref)`(d)` of the dispersion parameters that `FOCE`
(`FOCEI(interaction = false)`) evaluates at the random-effect prior mean: `σ` of `Normal`,
`LogNormal` and `Cauchy`, the scale of `Laplace`, and the covariance (or variance) block of
`MvNormal`.
Empty for all other distributions.
"""
const dispersion_indices = _focei_dispersion_indices

"""
    has_expected_information(d::Distribution) -> Bool

`true` if [`expected_information`](@ref) has a closed form for `d`, i.e. if `d` can be an
outcome of a `FOCEI` fit. `false` for an `MvNormal` with a dense covariance of dimension
above 32, whose information grows like k⁴.
"""
const has_expected_information = _focei_is_supported

# Full (diagonal) Fisher information assembled from the per-element weights in
# `_focei_diag_information`, so those values live in one place. Returns a fresh
# mutable matrix.
function _focei_diag_matrix(w::Tuple)
    n = length(w)
    M = zeros(eltype(w), n, n)
    for k in 1:n
        M[k, k] = w[k]
    end
    return M
end

# --- location-scale families with a frozen dispersion parameter (the "I" in FOCEI) ---

# Normal(μ, σ): ℐ = diag(1/σ², 2/σ²)
_focei_is_supported(::Normal) = true
_focei_params(d::Normal) = [d.μ, d.σ]
_focei_paramcount(::Normal) = 2
_focei_dispersion_indices(::Normal) = [2]
_focei_expected_information(d::Normal) = _focei_diag_matrix(_focei_diag_information(d))

# LogNormal(μ, σ): same information as Normal in (μ, σ) — invariant to the y↦exp data map.
_focei_is_supported(::LogNormal) = true
_focei_params(d::LogNormal) = [d.μ, d.σ]
_focei_paramcount(::LogNormal) = 2
_focei_dispersion_indices(::LogNormal) = [2]
_focei_expected_information(d::LogNormal) = _focei_diag_matrix(_focei_diag_information(d))

# Laplace(μ, b): ℐ = diag(1/b², 1/b²)   (Distributions stores the scale as field θ)
_focei_is_supported(::Distributions.Laplace) = true
_focei_params(d::Distributions.Laplace) = [d.μ, d.θ]
_focei_paramcount(::Distributions.Laplace) = 2
_focei_dispersion_indices(::Distributions.Laplace) = [2]
function _focei_expected_information(d::Distributions.Laplace)
    return _focei_diag_matrix(_focei_diag_information(d))
end

# Cauchy(μ, σ): ℐ = diag(1/2σ², 1/2σ²)
_focei_is_supported(::Cauchy) = true
_focei_params(d::Cauchy) = [d.μ, d.σ]
_focei_paramcount(::Cauchy) = 2
_focei_dispersion_indices(::Cauchy) = [2]
_focei_expected_information(d::Cauchy) = _focei_diag_matrix(_focei_diag_information(d))

# --- single-parameter families (FOCE ≡ FOCEI; no dispersion to freeze) ---

# Exponential(θ) [scale]: ℐ = 1/θ²
_focei_is_supported(::Exponential) = true
_focei_params(d::Exponential) = [d.θ]
_focei_paramcount(::Exponential) = 1
function _focei_expected_information(d::Exponential)
    return _focei_diag_matrix(_focei_diag_information(d))
end

# Poisson(λ): ℐ = 1/λ
_focei_is_supported(::Poisson) = true
_focei_params(d::Poisson) = [d.λ]
_focei_paramcount(::Poisson) = 1
_focei_expected_information(d::Poisson) = _focei_diag_matrix(_focei_diag_information(d))

# Bernoulli(p): ℐ = 1/(p(1-p))
_focei_is_supported(::Bernoulli) = true
_focei_params(d::Bernoulli) = [d.p]
_focei_paramcount(::Bernoulli) = 1
function _focei_expected_information(d::Bernoulli)
    return _focei_diag_matrix(_focei_diag_information(d))
end

# Binomial(n, p): n fixed; ℐ_pp = n/(p(1-p)).  Only p is a differentiated parameter.
_focei_is_supported(::Binomial) = true
_focei_params(d::Binomial) = [d.p]
_focei_paramcount(::Binomial) = 1
function _focei_expected_information(d::Binomial)
    return _focei_diag_matrix(_focei_diag_information(d))
end

# Geometric(p): ℐ = 1/(p²(1-p))
_focei_is_supported(::Geometric) = true
_focei_params(d::Geometric) = [d.p]
_focei_paramcount(::Geometric) = 1
function _focei_expected_information(d::Geometric)
    return _focei_diag_matrix(_focei_diag_information(d))
end

# --- two-parameter families without a clean location/dispersion split (FOCE ≡ FOCEI) ---

# Gamma(α, θ) [shape, scale]: ℐ = [[ψ'(α), 1/θ], [1/θ, α/θ²]]
_focei_is_supported(::Gamma) = true
_focei_params(d::Gamma) = [d.α, d.θ]
_focei_paramcount(::Gamma) = 2
function _focei_expected_information(d::Gamma)
    a = d.α
    θ = d.θ
    iθ = inv(θ)
    return [trigamma(a) iθ; iθ a * iθ * iθ]
end

# Beta(α, β): ℐ = [[ψ'(α)-ψ'(α+β), -ψ'(α+β)], [-ψ'(α+β), ψ'(β)-ψ'(α+β)]]
_focei_is_supported(::Beta) = true
_focei_params(d::Beta) = [d.α, d.β]
_focei_paramcount(::Beta) = 2
function _focei_expected_information(d::Beta)
    tab = trigamma(d.α + d.β)
    iaa = trigamma(d.α) - tab
    ibb = trigamma(d.β) - tab
    return [iaa -tab; -tab ibb]
end

# --- multivariate normal outcome ---

# MvNormal(μ, Σ): mean block Σ⁻¹, covariance block ½·tr(Σ⁻¹ Eₐ Σ⁻¹ E_b) in vech(Σ)
# coordinates, zero cross block.  The vech ordering matches `_vech` (column-major upper
# triangle).
function _focei_params(d::MvNormal)
    # `cov` already materialises a dense matrix and `_vech` only reads it — a
    # converting `Matrix(...)` copy here doubled the allocation per observation.
    return vcat(collect(mean(d)), _vech(cov(d)))
end
function _focei_paramcount(d::MvNormal)
    k = length(d)
    return k + k * (k + 1) ÷ 2
end
# The vech(Σ) block is the dispersion FOCE freezes; `_focei_params` orders the k mean
# entries first, so the covariance coordinates start at k+1.
function _focei_dispersion_indices(d::MvNormal)
    k = length(d)
    return collect((k + 1):(k + k * (k + 1) ÷ 2))
end
function _focei_expected_information(d::MvNormal)
    # Covariance block in closed form. With B_a = E_ij + E_ji (i<j) or E_ii (i==j),
    # tr(P E_rs P E_uv) = P[v,r]·P[s,u], so
    #   Fcov[a,b] = ½ Σ P-products over the 1–4 (r,s)×(u,v) combinations.
    # This replaces the previous per-call basis-matrix construction + nv² matrix
    # triple products (measured 18.7 KB / 3.2 μs per call at k=3, invoked once per
    # observation inside the Hessian assembly).
    # `Matrix(...)` is load-bearing: `cov(::MvNormal)` returns the AbstractPDMat
    # itself, and `inv(::PDMat)` is a Cholesky-based inverse — a different
    # algorithm (ulp-level different values) from the dense-LU `inv(::Matrix)`
    # this closed form was verified against.
    Σ = Matrix(cov(d))
    P = inv(Σ)
    k = size(Σ, 1)
    nv = k * (k + 1) ÷ 2
    T = eltype(P)
    F = zeros(T, k + nv, k + nv)
    @inbounds for j in 1:k, i in 1:k
        F[i, j] = P[i, j]
    end
    half = T(0.5)
    a = 0
    @inbounds for j1 in 1:k, i1 in 1:j1
        a += 1
        b = 0
        for j2 in 1:k, i2 in 1:j2
            b += 1
            s = P[j2, i1] * P[j1, i2]
            if i2 != j2
                s += P[i2, i1] * P[j1, j2]
            end
            if i1 != j1
                s += P[j2, j1] * P[i1, i2]
                if i2 != j2
                    s += P[i2, j1] * P[i1, j2]
                end
            end
            F[k + a, k + b] = half * s
        end
    end
    return F
end

# Isotropic (`ScalMat`, Σ = v·I) and diagonal (`PDiagMat`, Σ = diag(s)) covariances: the
# parameters are the k means and the variance(s), with diagonal information 1/v and
# k/(2v²), or 1/sᵢ and 1/(2sᵢ²) (#718). The dense (μ, vech Σ) path pulled back through
# Σ = v·I or diag(s) gives the same Jᵀ ℐ J and Jᵀ s (Lean: FoceiMvnormal.focei_iso_eq and
# focei_diag_eq), at O(k) instead of O(k⁴) per observation.
_focei_params(d::_ScalMvNormal) = vcat(d.μ, d.Σ.value)
_focei_params(d::_DiagMvNormal) = vcat(d.μ, d.Σ.diag)
_focei_paramcount(d::_ScalMvNormal) = length(d) + 1
_focei_paramcount(d::_DiagMvNormal) = 2 * length(d)
_focei_dispersion_indices(d::_ScalMvNormal) = [length(d) + 1]
_focei_dispersion_indices(d::_DiagMvNormal) = collect((length(d) + 1):(2 * length(d)))
_focei_expected_information(d::Union{_ScalMvNormal, _DiagMvNormal}) =
    Diagonal(_focei_diag_information(d))

# Dense covariance: ℐ has (k + k(k+1)/2)² entries per observation, about k⁴/4 (313,600 at
# k = 32, 22 GiB allocated per gradient in #718's reproducer), so larger k are refused.
const _FOCEI_DENSE_MVN_MAX_DIM = 32
_focei_dense_too_large(d) = false
_focei_dense_too_large(d::MvNormal) = length(d) > _FOCEI_DENSE_MVN_MAX_DIM
_focei_dense_too_large(::Union{_ScalMvNormal, _DiagMvNormal}) = false
function _focei_dense_mvn_error(d)
    k = length(d)
    return ArgumentError(
        "FOCEI: an MvNormal outcome of dimension $k with a dense covariance has " *
            "$(k + k * (k + 1) ÷ 2) parameters per observation and an expected information " *
            "that grows like k^4; FOCEI allows dense covariances up to dimension " *
            "$(_FOCEI_DENSE_MVN_MAX_DIM). Use Laplace, or an isotropic `MvNormal(μ, σ)` or " *
            "diagonal `MvNormal(μ, Diagonal(s))` covariance, which FOCEI handles at any dimension."
    )
end
_focei_is_supported(d::MvNormal) = !_focei_dense_too_large(d)

# -------------------------------------------------------------------------------------
# 2. Per-observation distribution collection (mirrors `_loglikelihood_individual`,
#    returning the distribution objects instead of summing log-densities).
# -------------------------------------------------------------------------------------

# Shared per-individual scaffolding for the FOCEI observation collectors:
# solve the DE (if any) reusing the precomputed `pre`, hoist the row-constant
# formula context, and hand the row loop to `rows_f!` behind a function barrier
# (mirrors `_loglikelihood_individual`). `rows_f!` is called as
# `rows_f!(out, obs_f, ctx, sol_acc, const_cov, obs_series, vrows, cols)` with the
# outcome columns as a type-level tuple `cols = Val((obs_cols...,))` (see
# `_focei_push_cols!`).
function _focei_collect_obs!(
        rows_f!::RF, out::Vector, dm::DataModel, idx::Int,
        θ, η_ind, cache::_LLCache, rf = nothing
    ) where {RF}
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    vary_cache = cache.vary_cache === nothing ? nothing : cache.vary_cache[idx]
    if η_ind isa NamedTuple
        η_ind = ComponentArray(η_ind)
    end

    sol_accessors = nothing
    pre = nothing
    if get_de(model) !== nothing
        pre = calculate_prede(model, θ, η_ind, const_cov)
        sol_accessors = _ll_solve_de(dm, idx, θ, η_ind, cache, pre)
        sol_accessors === nothing && return false
    end

    obs_cols = get_obs_cols(dm)
    vrows = vary_cache !== nothing ? vary_cache :
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)),
            _get_col(get_df(dm), get_time_col(dm))[obs_rows],
            length(obs_rows)
        )
    sol_acc = sol_accessors === nothing ? NamedTuple() : sol_accessors
    if _needs_rowwise_random_effects(dm, idx; obs_only = true)
        # Per-row η selection (rare; non-DE only).
        isempty(obs_rows) && return true
        row_tmpl = _row_re_template(dm, idx, 1, η_ind; obs_only = true)
        st = nothing
        for i in eachindex(obs_rows)
            η_row = _row_random_effects_fill(dm, idx, i, η_ind, row_tmpl; obs_only = true)
            ctx = (;
                fixed_effects = θ, random_effects = η_row, prede = calculate_prede(model, θ, η_row, const_cov),
                helpers = cache.helpers, model_funs = cache.model_funs,
            )
            obs, st = _row_obs(
                promote_type(eltype(θ), eltype(η_ind)), st, model.formulas.obs, ctx,
                sol_acc, const_cov, obs_series, vrows, i
            )
            for col in obs_cols
                y = getfield(obs_series, col)[i]
                _obs_is_missing(y) && continue
                _focei_collect_push!(out, _focei_obs_dist(getproperty(obs, col), y, col, i))
            end
        end
        return true
    end

    pre === nothing && (pre = calculate_prede(model, θ, η_ind, const_cov, _refree_static(rf)))
    ctx = (;
        fixed_effects = θ, random_effects = η_ind, prede = pre,
        helpers = cache.helpers, model_funs = cache.model_funs,
    )
    rows_f!(
        out, model.formulas.obs, ctx, sol_acc, const_cov, obs_series, vrows,
        _focei_cols_val(obs_cols), _refree_rows(rf)
    )
    return true
end

# Outcome column names as a type parameter. Indexing the row's NamedTuples with a Symbol
# taken from `get_obs_cols(dm)::Vector{Symbol}` is a runtime field lookup: a `getfield`
# builtin call that boxes the NamedTuple and its field, per observation and pass (dual
# typed in the Φ Jacobian and the one-pass kernel). With the names in `Val`, the
# recursion below unrolls over the columns and every field access is static.
@inline _focei_cols_val(cols::AbstractVector{Symbol}) = Val((cols...,))

# A masked cell (#719) enters as the marginal of its observed elements, an array cell by `vec`.
@inline _focei_obs_dist(d, y, col, i) = d
@inline function _focei_obs_dist(d::MvNormal, y::_MaskedCell, col, i)
    o = _observed_dist(d, y, col, i)
    return o === nothing ? d : o
end
@inline _focei_obs_y(y) = y
@inline _focei_obs_y(y::AbstractArray) = vec(y)
@inline _focei_obs_y(y::_MaskedCell) = y.obsvals

# Push the (non-missing) outcome distributions of one row, in column order.
@inline _focei_push_cols!(out, obs, obs_series, i, ::Val{()}) = nothing
@inline function _focei_push_cols!(out, obs, obs_series, i, ::Val{C}) where {C}
    col = first(C)
    y = getfield(obs_series, col)[i]
    _obs_is_missing(y) || _focei_collect_push!(out, _focei_obs_dist(getproperty(obs, col), y, col, i))
    return _focei_push_cols!(out, obs, obs_series, i, Val(Base.tail(C)))
end

# Push the (non-missing) observed values of one row, in column order.
@inline _focei_push_ys!(out, obs_series, i, ::Val{()}) = nothing
@inline function _focei_push_ys!(out, obs_series, i, ::Val{C}) where {C}
    y = getfield(obs_series, first(C))[i]
    _obs_is_missing(y) || push!(out, _focei_obs_y(y))
    return _focei_push_ys!(out, obs_series, i, Val(Base.tail(C)))
end

# All rows of one individual behind a function barrier (`obs_series` concrete).
function _focei_push_ys_ind!(out::Vector{Any}, obs_series::OS, n::Int, cols::Val) where {OS}
    for r in 1:n
        _focei_push_ys!(out, obs_series, r, cols)
    end
    return nothing
end

@inline _focei_collect_push!(out::Vector{Any}, dist) = push!(out, dist)

# `append!(out, _focei_params(d))` without the per-observation temporary vector for the
# scalar families (same values, same order as `_focei_params`).
_focei_push_params!(out, d) = append!(out, _focei_params(d))
_focei_push_params!(out, d::Union{Normal, LogNormal, Cauchy}) = push!(out, d.μ, d.σ)
_focei_push_params!(out, d::Distributions.Laplace) = push!(out, d.μ, d.θ)
_focei_push_params!(out, d::Exponential) = push!(out, d.θ)
_focei_push_params!(out, d::Poisson) = push!(out, d.λ)
_focei_push_params!(out, d::Union{Bernoulli, Binomial, Geometric}) = push!(out, d.p)
_focei_push_params!(out, d::Gamma) = push!(out, d.α, d.θ)
_focei_push_params!(out, d::Beta) = push!(out, d.α, d.β)
function _focei_push_params!(out, d::MvNormal)
    _focei_dense_too_large(d) && throw(_focei_dense_mvn_error(d))
    return append!(out, _focei_params(d))
end
_focei_push_params!(out, d::_ScalMvNormal) = push!(append!(out, d.μ), d.Σ.value)
_focei_push_params!(out, d::_DiagMvNormal) = append!(append!(out, d.μ), d.Σ.diag)

function _focei_rows_push!(
        out::Vector, obs_f::F, ctx::C, sol_acc::SA, const_cov::CC,
        obs_series::OS, vrows::Vector{V}, cols::Val, rb = nothing
    ) where {F, C, SA, CC, OS, V}
    T = promote_type(eltype(ctx.fixed_effects), eltype(ctx.random_effects))
    st = nothing
    for i in eachindex(vrows)
        obs, st = _row_obs(T, st, obs_f, _row_ctx(ctx, rb, i), sol_acc, const_cov, obs_series, vrows, i)
        _focei_push_cols!(out, obs, obs_series, i, cols)
    end
    return nothing
end

function _focei_collect_obs_dists!(
        out::Vector, dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache, rf = nothing
    )
    return _focei_collect_obs!(_focei_rows_push!, out, dm, idx, θ, η_ind, cache, rf)
end

# Largest number of distinct concrete element types `_focei_narrow` keeps as a `Union`
# (Julia's union splitting limit, `InferenceParams.max_union_splitting`).
const _FOCEI_MAX_UNION = 4

# `Vector{T}(out)` if every element is a `T`, else `nothing`; one dispatch instead of one per element.
function _focei_narrow_one(out::Vector{Any}, ::T) where {T}
    v = Vector{T}(undef, length(out))
    for i in eachindex(out)
        x = out[i]
        x isa T || return nothing
        v[i] = x
    end
    return v
end

# Narrow a boxed `Vector{Any}` for the per-observation loops. One element type: the
# concrete vector of `map(identity, out)`. Two to `_FOCEI_MAX_UNION` types (models with
# several outcome families, e.g. Normal + Poisson + Bernoulli): a `Vector` of their
# `Union`, so the score and information loops union-split into static calls;
# `map(identity, out)` would give their abstract `typejoin` (e.g.
# `UnivariateDistribution`) and one dynamic dispatch per observation and call.
function _focei_narrow(out::Vector{Any})
    isempty(out) && return map(identity, out)
    # one outcome family (the usual model): no scan for further types (#641)
    one = _focei_narrow_one(out, first(out))
    one === nothing || return one
    types = Any[]
    for x in out
        t = typeof(x)
        any(s -> s === t, types) || push!(types, t)
        length(types) > _FOCEI_MAX_UNION && return map(identity, out)
    end
    length(types) == 1 && return map(identity, out)
    return Vector{Union{types...}}(out)
end

# Returns a Vector of the outcome distributions for every (non-missing) observation in
# the batch, in a fixed order. Collected into `Vector{Any}`, then narrowed via
# `_focei_narrow`: for the (typical) single-family model this yields a concretely
# typed vector, so every downstream `_focei_paramcount` / `_focei_diag_information` /
# `_focei_expected_information` call in the Hessian assembly dispatches statically —
# measured ~50× on `_focei_data_term` vs iterating the boxed `Vector{Any}`; with a few
# families a small-`Union` vector, on which these calls union-split.
function _focei_obs_dists_batch(
        dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        b, const_cache::REConstantsCache, cache::_LLCache
    )
    dists = _focei_obs_dists_or_nothing(dm, batch_info, θ_re, b, const_cache, cache)
    return dists === nothing ? Vector{Any}() : dists
end

# `_focei_obs_dists_batch`, but `nothing` when the model fails to evaluate (an empty vector
# then means: no observations).
function _focei_obs_dists_or_nothing(
        dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        b, const_cache::REConstantsCache, cache::_LLCache, refree = nothing
    )
    out = Vector{Any}()
    for (k, i) in enumerate(get_inds(batch_info))
        η_ind = _build_eta_ind(dm, i, batch_info, b, const_cache, θ_re)
        ok = _focei_collect_obs_dists!(out, dm, i, θ_re, η_ind, cache, _refree_at(refree, k, i))
        ok || return nothing
    end
    return _focei_narrow(out)
end

# Stacked outcome-distribution parameters Φ(b), the Jacobian target. The distributions of
# the last evaluation are kept in `dists`, so the Jacobian pass also yields the outcome
# distributions at b (their primal) without a second model evaluation (#529).
struct _FOCEIPhi{DM, INFO, TH, CC, CA, RF}
    dm::DM
    info::INFO
    θ::TH
    const_cache::CC
    cache::CA
    dists::Base.RefValue{Any}
    refree::RF
end
_FOCEIPhi(dm, info, θ, const_cache, cache, refree = nothing) =
    _FOCEIPhi(dm, info, θ, const_cache, cache, Base.RefValue{Any}(nothing), refree)
function (f::_FOCEIPhi)(b)
    dists = _focei_obs_dists_or_nothing(f.dm, f.info, f.θ, b, f.const_cache, f.cache, f.refree)
    f.dists[] = dists
    T = promote_type(eltype(f.θ), eltype(b))
    dists === nothing && return Vector{T}()
    return _focei_stack_params(dists, T)
end
function _focei_stack_params(dists, ::Type{T}) where {T}
    out = Vector{T}()
    for d in dists
        _focei_push_params!(out, d)
    end
    return out
end

# Primal (outcome) distributions of the dual-typed ones of a Jacobian pass with tag `TG`:
# the values the same model gives in Float64 (outer θ partials kept).
_focei_primal_dists(::Nothing, ::Type) = nothing
_focei_primal_dists(dists, ::Type{TG}) where {TG} =
    _focei_narrow(Any[_focei_primal(TG, d) for d in dists])
@inline _fv(::Type{TG}, x) where {TG} = ForwardDiff.value(TG, x)
_focei_primal(::Type, d) = d
_focei_primal(::Type{TG}, d::Normal) where {TG} = Normal(_fv(TG, d.μ), _fv(TG, d.σ); check_args = false)
_focei_primal(::Type{TG}, d::LogNormal) where {TG} = LogNormal(_fv(TG, d.μ), _fv(TG, d.σ); check_args = false)
_focei_primal(::Type{TG}, d::Cauchy) where {TG} = Cauchy(_fv(TG, d.μ), _fv(TG, d.σ); check_args = false)
_focei_primal(::Type{TG}, d::Distributions.Laplace) where {TG} =
    Distributions.Laplace(_fv(TG, d.μ), _fv(TG, d.θ); check_args = false)
_focei_primal(::Type{TG}, d::Exponential) where {TG} = Exponential(_fv(TG, d.θ); check_args = false)
_focei_primal(::Type{TG}, d::Poisson) where {TG} = Poisson(_fv(TG, d.λ); check_args = false)
_focei_primal(::Type{TG}, d::Bernoulli) where {TG} = Bernoulli(_fv(TG, d.p); check_args = false)
_focei_primal(::Type{TG}, d::Binomial) where {TG} = Binomial(d.n, _fv(TG, d.p); check_args = false)
_focei_primal(::Type{TG}, d::Geometric) where {TG} = Geometric(_fv(TG, d.p); check_args = false)
_focei_primal(::Type{TG}, d::Gamma) where {TG} = Gamma(_fv(TG, d.α), _fv(TG, d.θ); check_args = false)
_focei_primal(::Type{TG}, d::Beta) where {TG} = Beta(_fv(TG, d.α), _fv(TG, d.β); check_args = false)
function _focei_primal(::Type{TG}, d::MvNormal) where {TG}
    (_has_tag(eltype(d.μ), TG) || _has_tag(eltype(d.Σ), TG)) || return d
    return MvNormal(map(x -> _fv(TG, x), d.μ), _focei_primal_cov(TG, d.Σ))
end
_focei_primal_cov(::Type{TG}, Σ::Distributions.PDMats.PDMat) where {TG} =
    Distributions.PDMats.PDMat(map(x -> _fv(TG, x), Σ.mat))
_focei_primal_cov(::Type{TG}, Σ::Distributions.PDMats.PDiagMat) where {TG} =
    Distributions.PDMats.PDiagMat(map(x -> _fv(TG, x), Σ.diag))
_focei_primal_cov(::Type{TG}, Σ::Distributions.PDMats.ScalMat) where {TG} =
    Distributions.PDMats.ScalMat(Σ.dim, _fv(TG, Σ.value))
_focei_primal_cov(::Type{TG}, Σ) where {TG} = map(x -> _fv(TG, x), Matrix(Σ))

# `tctx`: a θ-context built from `θ`, `own`: a single individual's builder output at `θ`
# (read instead of rebuilt), or nothing.
struct _FOCEIPriorLogf{DM, INFO, TH, CC, CA, TC, OW}
    dm::DM
    info::INFO
    θ::TH
    const_cache::CC
    cache::CA
    tctx::TC
    own::OW
end
_FOCEIPriorLogf(dm, info, θ, const_cache, cache, tctx = nothing) =
    _FOCEIPriorLogf(dm, info, θ, const_cache, cache, tctx, nothing)
@inline (f::_FOCEIPriorLogf)(b) = _re_prior_logf_batch(
    f.dm, f.info, f.θ, b, f.const_cache, f.cache; tctx = f.tctx, own = f.own
)

# Compact tags (#408, see `_TagLogfB` in laplace.jl); default chunks.
@inline _prior_hess_cfg(f::_FOCEIPriorLogf, b) = _fd(
    ForwardDiff.HessianConfig, f, b, ForwardDiff.Chunk(b), _nl_tag(_TagPriorLogfB(), b, f.θ)
)
_prior_neg_hess(lp, b, cfg) = -_fd(ForwardDiff.hessian, lp, b, cfg, Val(false))
@inline _prior_grad_cfg(f::_FOCEIPriorLogf, b) = _fd(
    ForwardDiff.GradientConfig, f, b, ForwardDiff.Chunk(b), _nl_tag(_TagPriorLogfB(), b, f.θ)
)
@inline _phi_jac_cfg(f::_FOCEIPhi, b) = _fd(
    ForwardDiff.JacobianConfig, f, b, ForwardDiff.Chunk(b), _nl_tag(_TagFOCEIPhiB(), b, f.θ)
)
@inline _cfg_tag(::ForwardDiff.JacobianConfig{TG}) where {TG} = TG

# Memoized `build()` under `key` in the cache slot's FOCEI memo: ForwardDiff configs depend
# only on the function type, eltype and length of b, so a Gauss-Newton step reuses them
# instead of rebuilding them (#529). A slot is owned by one task at a time.
@inline _focei_memo!(build, cache::_LLCache, key) = get!(build, cache.focei_memo, key)
@inline _focei_cfg!(build, cache::_LLCache, kind::Symbol, f, b) =
    _focei_memo!(build, cache, (kind, typeof(f), eltype(b), length(b)))

# `tctx` when it was built from exactly this θ_re (so its distributions carry the same θ
# partials), else nothing.
@inline _focei_ctx_for(tctx, θ_re) = tctx !== nothing && tctx.θ_re === θ_re ? tctx : nothing


# -------------------------------------------------------------------------------------
# 3. Prior mean mᵢ in b-space (FOCE freezes dispersion parameters here).
# -------------------------------------------------------------------------------------

# Robustness wrapper: distribution construction can throw on a numerically
# degenerate θ the outer optimizer steps into (e.g. a singular Ω) — fall back to
# the zero vector so the subsequent evaluations return -Inf and the optimizer
# backtracks instead of crashing the fit (mirrors `_laplace_logf_batch`).
function _focei_prior_mean_b(
        dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        const_cache::REConstantsCache, cache::_LLCache; tctx = nothing, own = nothing,
        shared_means = nothing
    )
    try
        return _focei_prior_mean_b_impl(
            dm, batch_info, θ_re, const_cache, cache, tctx, own, shared_means
        )
    catch err
        if _is_numeric_error(err)
            return zeros(eltype(θ_re), get_n_b(batch_info))
        end
        rethrow(err)
    end
end

function _focei_prior_mean_b_impl(
        dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        const_cache::REConstantsCache, cache::_LLCache, tctx = nothing, own = nothing,
        shared_means = nothing
    )
    nb = get_n_b(batch_info)
    T = eltype(θ_re)
    m = zeros(T, nb)
    # a single individual without a context: its own levels from `own`, the shared levels
    # of a block-arrow sub-batch from their representatives (through `shared_means`)
    inds = get_inds(batch_info)
    single = tctx === nothing && length(inds) == 1 ? first(inds) : 0
    shared = tctx !== nothing ? tctx.dists :
        single == 0 ? _shared_re_dists(dm, batch_info, θ_re, cache) : nothing
    re_cache = get_laplace_cache(get_re_group_info(dm))
    for (ri, re) in enumerate(get_re_names(re_cache))
        info = get_re_info(batch_info)[ri]
        isempty(get_levels(get_re_map(info))) && continue
        for (li, level_id) in enumerate(get_levels(get_re_map(info)))
            idx = get_level_to_index(get_re_map(info))[level_id]
            idx == 0 && continue
            rep = get_reps(info)[li]
            r = get_ranges(info)[idx]
            # chart layout: the centre of the ALR coordinates
            fmean = _is_chart(info) ? _alr_center : _foce_re_mean
            mv = if single == 0
                fmean(getproperty(_level_re_dists(shared, dm, info, ri, li, θ_re, cache), re))
            elseif rep == single
                own === nothing && (own = _own_re_dists(dm, single, θ_re, cache))
                v = fmean(getproperty(own, re))
                _focei_store_mean!(shared_means, ri, level_id, θ_re, v)
                v
            else
                _focei_shared_mean(shared_means, dm, ri, level_id, rep, re, θ_re, cache, fmean)
            end
            if get_is_scalar(info)
                m[first(r)] = mv isa AbstractVector ? mv[1] : mv
            else
                for (k, rr) in enumerate(r)
                    m[rr] = mv[k]
                end
            end
        end
    end
    return m
end

# Prior means of a structured batch's levels in the one-pass Jacobians of its sub-batches,
# per (RE, level id). A level's distribution is built from θ and its representative's
# covariates, and DataModel requires a group-level RE's covariates to be constant_on that
# group, so the mean is reused whenever θ_re matches bit for bit (same dual type and partials).
struct _SharedMeans
    lock::ReentrantLock
    d::Dict{Tuple{Int, Int}, Tuple{Any, Any}}
end
_SharedMeans() = _SharedMeans(ReentrantLock(), Dict{Tuple{Int, Int}, Tuple{Any, Any}}())

function _bits_equal(a::ComponentArray, b)
    b isa typeof(a) || return false
    x, y = ComponentArrays.getdata(a), ComponentArrays.getdata(b)
    length(x) == length(y) || return false
    return all(i -> x[i] === y[i], eachindex(x))
end

_focei_store_mean!(::Nothing, ri, level_id, θ_re, mv) = nothing
function _focei_store_mean!(sm::_SharedMeans, ri, level_id, θ_re, mv)
    lock(sm.lock) do
        sm.d[(ri, level_id)] = (θ_re, mv)
    end
    return nothing
end

function _focei_shared_mean(sm, dm::DataModel, ri, level_id, rep, re, θ_re, cache::_LLCache, fmean = _foce_re_mean)
    if sm !== nothing
        hit = lock(() -> get(sm.d, (ri, level_id), nothing), sm.lock)
        hit !== nothing && _bits_equal(θ_re, hit[1]) && return hit[2]
    end
    mv = fmean(getproperty(_own_re_dists(dm, rep, θ_re, cache), re))
    _focei_store_mean!(sm, ri, level_id, θ_re, mv)
    return mv
end

# -------------------------------------------------------------------------------------
# 4. The FOCEI / FOCE negative Hessian of the log-joint at (θ, b).
#    Returns the positive-(semi)definite precision 𝓗 = Σ Jⱼᵀ ℐ(φⱼ) Jⱼ − ∇²_b log π.
# -------------------------------------------------------------------------------------

# Diagonal Fisher information for the families where ℐ(φ) is diagonal — all the
# registered scalar families except Gamma and Beta, and MvNormal with an isotropic or
# diagonal covariance (not a dense one). For these the data term Σⱼ Jⱼᵀ ℐⱼ Jⱼ collapses to Jᵀ(w .* J) with
# one weight per stacked parameter row: a single broadcast + GEMM instead of
# per-observation slices and matrix temporaries.
_focei_diag_information(d::Normal) = (iv = inv(d.σ * d.σ); (iv, 2iv))
_focei_diag_information(d::LogNormal) = (iv = inv(d.σ * d.σ); (iv, 2iv))
_focei_diag_information(d::Distributions.Laplace) = (ib = inv(d.θ * d.θ); (ib, ib))
_focei_diag_information(d::Cauchy) = (ih = inv(2 * d.σ * d.σ); (ih, ih))
_focei_diag_information(d::Exponential) = (inv(d.θ * d.θ),)
_focei_diag_information(d::Poisson) = (inv(d.λ),)
_focei_diag_information(d::Bernoulli) = (inv(d.p * (one(d.p) - d.p)),)
_focei_diag_information(d::Binomial) = (d.n * inv(d.p * (one(d.p) - d.p)),)
_focei_diag_information(d::Geometric) = (inv(d.p * d.p * (one(d.p) - d.p)),)
function _focei_diag_information(d::_ScalMvNormal)
    iv = inv(d.Σ.value)
    k = length(d)
    w = fill(iv, k + 1)
    w[k + 1] = k * iv * iv / 2
    return w
end
function _focei_diag_information(d::_DiagMvNormal)
    is = inv.(d.Σ.diag)
    return vcat(is, is .* is ./ 2)
end
_focei_diag_information(::Any) = nothing

# Per-observation likelihood weights in `_focei_obs_values_batch` order (the individual's
# v_i, repeated over its observations), or `nothing` for an unweighted DataModel. The
# expected information and the score of v·log p are v·ℐ and v·s.
@inline _focei_obs_weights_batch(dm::DataModel, batch_info::REBatchInfo) =
    _focei_obs_weights_batch(get_likelihood_weights(dm), dm, batch_info)
_focei_obs_weights_batch(::Nothing, dm::DataModel, batch_info::REBatchInfo) = nothing
function _focei_obs_weights_batch(w::AbstractVector, dm::DataModel, batch_info::REBatchInfo)
    out = Float64[]
    ys = Any[]
    cols = _focei_cols_val(get_obs_cols(dm))
    for i in get_inds(batch_info)
        obs_series = get_obs(get_series(get_individuals(dm)[i]))
        _focei_push_ys_ind!(ys, obs_series, length(get_obs_rows(get_row_groups(dm))[i]), cols)
        append!(out, Iterators.repeated(w[i], length(ys) - length(out)))
    end
    return out
end
@inline _focei_obs_scale(::Nothing, j::Int, x) = x
# H += α Jjᵀ Tj; a zero weight skips the product (its information may be non-finite)
@inline _focei_accum!(H, Jj, Tj, ::Nothing) = mul!(H, transpose(Jj), Tj, true, true)
@inline _focei_accum!(H, Jj, Tj, α) = iszero(α) ? H : mul!(H, transpose(Jj), Tj, α, true)
@inline _focei_obs_scale(v::AbstractVector, j::Int, x) = iszero(v[j]) ? zero(x) : v[j] * x
# `nothing` keeps the literal `true` scale in `_focei_accum!` (a Bool argument would not)
@inline _focei_obs_alpha(::Nothing, j::Int) = nothing
@inline _focei_obs_alpha(v::AbstractVector, j::Int) = v[j]

# w·x with 0 for x == 0: an infinite information (Poisson rate 0, Bernoulli p ∈ {0, 1}) on a
# parameter that does not depend on b contributes nothing.
@inline _focei_wmul(w, x) = iszero(x) ? zero(w) * x : w * x

# `dists`/`J` as `_focei_dists_jacobian` returns them (for FOCE: dispersion at the prior
# mean, its rows of J zero), so FOCEI and FOCE share this assembly.
function _focei_data_term(J, dists::Vector, T::Type, vobs = nothing)
    nb = size(J, 2)
    isempty(dists) && return zeros(T, nb, nb)
    # Diagonal-ℐ fast path: Σⱼ Jⱼᵀ ℐⱼ Jⱼ = Jᵀ (w .* J) with one weight per stacked row.
    w = Vector{T}(undef, size(J, 1))
    diag_ok = true
    offset = 0
    for (j, d) in enumerate(dists)
        di = _focei_diag_information(d)
        if di === nothing
            diag_ok = false
            break
        end
        for k in eachindex(di)
            w[offset + k] = _focei_obs_scale(vobs, j, T(di[k]))
        end
        offset += length(di)
    end
    if diag_ok && offset == size(J, 1)
        return transpose(J) * _focei_wmul.(w, J)
    end
    # Non-diagonal fallback (Gamma/Beta/dense MvNormal):
    # accumulate Σⱼ Jⱼᵀ ℐⱼ Jⱼ into one preallocated buffer via 5-arg mul! over views —
    # no per-observation slice copies, no `push!`-and-`sum` of matrix temporaries.
    # The per-observation work lives in `_focei_data_term_obs!` so that mixed-family
    # batches (whose `dists` is abstractly typed) pay one runtime dispatch per
    # observation instead of one per field access / information call / matmul.
    H = zeros(T, nb, nb)
    tmp = Matrix{T}(undef, size(J, 1), nb)
    offset = 0
    for (j, d) in enumerate(dists)
        offset = _focei_data_term_obs!(H, tmp, J, offset, d, _focei_obs_alpha(vobs, j))
    end
    return H
end

# Containers cross the dynamic boundary as concrete Matrix/Int arguments — views
# are built inside, where every type is known (boxing a SubArray through dynamic
# dispatch costs more than the dispatch itself).
function _focei_data_term_obs!(H::Matrix, tmp::Matrix, J::Matrix, offset::Int, d, α = nothing)
    dj = _focei_paramcount(d)
    Jj = view(J, (offset + 1):(offset + dj), :)
    iszero(Jj) && return offset + dj   # no b-dependence; its information may be infinite
    Tj = view(tmp, 1:dj, :)
    mul!(Tj, _focei_expected_information(d), Jj)
    _focei_accum!(H, Jj, Tj, α)
    return offset + dj
end

# Robustness wrapper (mirrors `_laplace_logf_batch`): an ODE solve or distribution
# construction that throws on an unstable parameter region the optimizer steps into
# (e.g. a negative state driving a fractional power, or a negative scale) is turned into
# a NaN Hessian. That makes the Cholesky/log-det fail and the marginal -Inf, so the outer
# optimizer backtracks instead of crashing the whole fit — matching Laplace's behavior.
function _focei_negH_batch(
        dm::DataModel, batch_info::REBatchInfo, θ, b,
        const_cache::REConstantsCache, cache::_LLCache;
        interaction::Bool, tctx = nothing
    )
    try
        return _focei_negH_batch_impl(
            dm, batch_info, θ, b, const_cache, cache;
            interaction = interaction, tctx = tctx
        )
    catch err
        if _is_numeric_error(err)
            nb = get_n_b(batch_info)
            return fill(convert(promote_type(eltype(θ), eltype(b)), NaN), nb, nb)
        end
        rethrow(err)
    end
end

function _focei_negH_batch_impl(
        dm::DataModel, batch_info::REBatchInfo, θ, b,
        const_cache::REConstantsCache, cache::_LLCache;
        interaction::Bool, tctx = nothing
    )
    θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) :
        tctx.θ_re
    nb = get_n_b(batch_info)
    T = promote_type(eltype(θ_re), eltype(b))
    nb == 0 && return zeros(T, 0, 0)
    # without a caller context (also at dual θ): one builder pass for the prior mean and
    # curvature below; FOCEI has no prior mean, so a single individual needs only its own
    own = nothing
    tctx === nothing &&
        ((tctx, own) = _prior_dists(dm, batch_info, θ_re, cache))

    if interaction
        st = _focei_stream(dm, batch_info, θ_re, b, const_cache, cache, T)
        st === nothing || return st[2] .+ _focei_prior_negH(dm, batch_info, θ_re, b, const_cache, cache, tctx, own)
    end
    parts = _focei_dists_jacobian(
        dm, batch_info, θ_re, b, const_cache, cache, interaction, tctx, own
    )
    parts === nothing && return fill(convert(T, NaN), nb, nb)
    dists, J = parts
    Hdata = J === nothing ? zeros(T, nb, nb) :
        _focei_data_term(J, dists, T, _focei_obs_weights_batch(dm, batch_info))
    return Hdata .+ _focei_prior_negH(dm, batch_info, θ_re, b, const_cache, cache, tctx, own)
end

# Outcome distributions of the log-joint at b and the Jacobian J = ∂Φ/∂b of their stacked
# parameters (`nothing` without observations). FOCE (`!interaction` or a FOCE cache): the
# dispersion parameters are taken at the prior mean (`_foce_mix`) and their rows of J are
# zero, exactly as in the FOCE log f (`_foce_data_logf`). Returns `nothing` when the model
# fails to evaluate under the AD seed or at the prior mean; the callers turn that into a
# non-finite result.
function _focei_dists_jacobian(
        dm::DataModel, batch_info::REBatchInfo, θ_re, b,
        const_cache::REConstantsCache, cache::_LLCache, interaction::Bool, tctx = nothing,
        own = nothing, shared_means = nothing
    )
    # Without an ODE solve the outcome distributions at b are the primal of the Jacobian pass
    # (one model evaluation, #529). An adaptive ODE solve under duals takes the partials into
    # its error norm, so there its primal is not the Float64 solution: a separate pass.
    ode = get_de(get_model(dm)) !== nothing
    dists_b = ode ? _foce_b_dists(
            _foce_memo(tctx, dm, batch_info, θ_re, const_cache), dm, batch_info, θ_re, b,
            const_cache, cache
        ) : nothing
    ode && isempty(dists_b) && return (dists_b, nothing)
    # the table values of a context at this θ (#406)
    Φ = _FOCEIPhi(
        dm, batch_info, θ_re, const_cache, cache,
        tctx isa BatchThetaContext && tctx.θ_re === θ_re ? tctx.refree : nothing
    )
    cfg = _focei_cfg!(() -> _phi_jac_cfg(Φ, b), cache, :phi_jac, Φ, b)
    J = _fd(ForwardDiff.jacobian, Φ, b, cfg, Val(false))
    ode || (dists_b = _focei_primal_dists(Φ.dists[], _cfg_tag(cfg)))
    if dists_b === nothing
        # no evaluation under the AD seed: as before, failure unless the model gives no
        # observations in Float64 either
        dists_b = _focei_obs_dists_batch(dm, batch_info, θ_re, b, const_cache, cache)
        return isempty(dists_b) ? (dists_b, nothing) : nothing
    end
    isempty(dists_b) && return (dists_b, nothing)
    # Guard against an ODE solve that succeeds at the base point but reports failure
    # under the AD seed (length mismatch): signal a non-finite Hessian so the marginal
    # becomes -Inf and the outer optimizer backtracks out of the unstable region.
    size(J, 1) == sum(_focei_paramcount, dists_b; init = 0) || return nothing
    (interaction && !_is_foce(cache)) && return (dists_b, J)
    dists = _foce_mixed_dists(
        dists_b, dm, batch_info, θ_re, const_cache, cache, tctx, own, shared_means
    )
    dists === nothing && return nothing
    _foce_zero_dispersion_rows!(J, dists_b)
    return (dists, J)
end

# Behind a function barrier: `dists_b` is typed only at runtime (#641).
function _foce_zero_dispersion_rows!(J::Matrix, dists_b::Vector)
    offset = 0
    for d in dists_b
        for k in _focei_dispersion_indices(d)
            J[offset + k, :] .= zero(eltype(J))
        end
        offset += _focei_paramcount(d)
    end
    return J
end

# The FOCE memo of `tctx` for (dm, batch, constants), or nothing: only for a context built
# from this Float64 θ (under a dual θ the distributions at m(θ) carry its partials).
function _foce_memo(tctx, dm::DataModel, batch_info::REBatchInfo, θ_re, const_cache::REConstantsCache)
    (tctx === nothing || tctx.θ_re !== θ_re || eltype(θ_re) !== Float64) && return nothing
    memo = tctx.foce
    k = memo.key
    if !(k isa Tuple && k[1] === dm && k[2] === batch_info && k[3] === const_cache)
        memo.key = (dm, batch_info, const_cache)
        memo.mean_dists = nothing
        memo.b_dists = nothing
    end
    return memo
end

# `_focei_obs_dists_batch` at a Float64 b, kept in the memo for the next call at the same b.
function _foce_b_dists(
        memo, dm::DataModel, batch_info::REBatchInfo, θ_re, b, const_cache::REConstantsCache,
        cache::_LLCache
    )
    (memo === nothing || !(b isa Vector{Float64})) &&
        return _focei_obs_dists_batch(dm, batch_info, θ_re, b, const_cache, cache)
    memo.b_dists !== nothing && memo.b == b && return memo.b_dists
    dists = _focei_obs_dists_batch(dm, batch_info, θ_re, b, const_cache, cache)
    memo.b = copy(b)
    memo.b_dists = dists
    return dists
end

# FOCE outcome distributions: location parameters from `dists_b` (at b), dispersion
# parameters from the distributions at the random-effects prior mean m(θ). `nothing` when
# the model fails to evaluate at m(θ).
function _foce_mixed_dists(
        dists_b, dm::DataModel, batch_info::REBatchInfo, θ_re, const_cache::REConstantsCache,
        cache::_LLCache, tctx, own = nothing, shared_means = nothing
    )
    any(d -> !isempty(_focei_dispersion_indices(d)), dists_b) || return dists_b
    memo = _foce_memo(tctx, dm, batch_info, θ_re, const_cache)
    dists_m = memo === nothing ? nothing : memo.mean_dists
    if dists_m === nothing
        :CAR1 in get_formulas_ir(get_formulas(get_model(dm))).call_heads &&
            error("FOCE does not support CAR1 outcomes: with the dispersion at the prior mean of the random effects, the rows do not multiply to a normal density. Use FOCEI() or Laplace().")
        m_b = _focei_prior_mean_b(
            dm, batch_info, θ_re, const_cache, cache; tctx = _focei_ctx_for(tctx, θ_re),
            own = own, shared_means = shared_means
        )
        dists_m = _focei_obs_dists_batch(dm, batch_info, θ_re, m_b, const_cache, cache)
        memo === nothing || (memo.mean_dists = dists_m)
    end
    length(dists_m) == length(dists_b) || return nothing
    return _foce_mix_all(dists_b, dists_m)
end

# One outcome family in both vectors: a typed map instead of a boxed vector that is
# narrowed again (#641, about 40 % of a FOCE fit without an ODE).
function _foce_mix_all(dists_b::Vector{D}, dists_m::Vector{M}) where {D, M}
    isconcretetype(D) && isconcretetype(M) && return map(_foce_mix, dists_b, dists_m)
    return _focei_narrow(Any[_foce_mix(d, m) for (d, m) in zip(dists_b, dists_m)])
end

_foce_mix(d, ::Any) = d
_foce_mix(d::Normal, m::Normal) = Normal(d.μ, m.σ)
_foce_mix(d::LogNormal, m::LogNormal) = LogNormal(d.μ, m.σ)
_foce_mix(d::Distributions.Laplace, m::Distributions.Laplace) = Distributions.Laplace(d.μ, m.θ)
_foce_mix(d::Cauchy, m::Cauchy) = Cauchy(d.μ, m.σ)
_foce_mix(d::MvNormal, m::MvNormal) = MvNormal(mean(d), m.Σ)

# FOCE data term of log f (#457): Σⱼ vⱼ log p(yⱼ | location at b, dispersion at m(θ)).
# Its b-gradient and Gauss-Newton curvature are what `_focei_grad_negH_batch` returns for
# FOCE, so the inner mode, the objective and the analytic gradient describe one function.
function _foce_data_logf(
        dm::DataModel, batch_info::REBatchInfo, θ_re, b, const_cache::REConstantsCache,
        cache::_LLCache, tctx, ::Type{T}
    ) where {T}
    ys = _focei_obs_values_batch(dm, batch_info, cache)
    isempty(ys) && return zero(T)
    dists_b = _foce_b_dists(
        _foce_memo(tctx, dm, batch_info, θ_re, const_cache), dm, batch_info, θ_re, b,
        const_cache, cache
    )
    length(dists_b) == length(ys) || return T(-Inf)
    dists = _foce_mixed_dists(dists_b, dm, batch_info, θ_re, const_cache, cache, tctx)
    dists === nothing && return T(-Inf)
    return _foce_sum_logpdf(dists, ys, _focei_obs_weights_batch(dm, batch_info), T)::T
end

function _foce_sum_logpdf(dists, ys, vobs, ::Type{T}) where {T}
    ll = zero(T)
    for j in eachindex(dists)
        ll += convert(T, _focei_obs_scale(vobs, j, _outcome_logpdf(dists[j], ys[j])))
    end
    return isfinite(ll) ? ll : T(-Inf)
end

# Prior curvature: for all-Gaussian REs it is constant in b and arrives
# precomputed in the θ-context (its ∂/∂b is exactly zero either way, so the
# cached Float64 matrix reproduces the per-call dual result bit-for-bit on
# the b-differentiated paths). θ-dual callers pass tctx without a cached Λ
# (or none at all), keeping ∂Λ/∂θ exact.
function _focei_prior_negH(
        dm::DataModel, batch_info::REBatchInfo, θ_re, b,
        const_cache::REConstantsCache, cache::_LLCache, tctx, own = nothing
    )
    tctx !== nothing && tctx.prior_hess !== nothing && return tctx.prior_hess
    lp = _FOCEIPriorLogf(
        dm, batch_info, θ_re, const_cache, cache, _focei_ctx_for(tctx, θ_re), own
    )
    cfg = _focei_cfg!(() -> _prior_hess_cfg(lp, b), cache, :prior_hess, lp, b)
    return _prior_neg_hess(lp, b, cfg)
end

# Score ∂ log p(y | φ)/∂φ in the `_focei_params` order, for every family with a registered
# Fisher information; `nothing` otherwise (the Newton step then takes the gradient by AD).
_focei_score(::Any, y) = nothing
function _focei_score(d::Union{Normal, LogNormal}, y)
    z = ((d isa LogNormal ? log(y) : y) - d.μ) / d.σ
    return (z / d.σ, (z * z - 1) / d.σ)
end
function _focei_score(d::Distributions.Laplace, y)
    r = y - d.μ
    return (sign(r) / d.θ, (abs(r) / d.θ - 1) / d.θ)
end
function _focei_score(d::Cauchy, y)
    z = (y - d.μ) / d.σ
    q = d.σ * (1 + z * z)
    return (2z / q, (z * z - 1) / q)
end
_focei_score(d::Exponential, y) = ((y / d.θ - 1) / d.θ,)
_focei_score(d::Poisson, y) = (y / d.λ - 1,)
_focei_score(d::Bernoulli, y) = (y / d.p - (1 - y) / (1 - d.p),)
_focei_score(d::Binomial, y) = (y / d.p - (d.n - y) / (1 - d.p),)
_focei_score(d::Geometric, y) = (1 / d.p - y / (1 - d.p),)       # y failures before the first success
_focei_score(d::Gamma, y) = (log(y) - log(d.θ) - digamma(d.α), (y / d.θ - d.α) / d.θ)
function _focei_score(d::Beta, y)
    ψ = digamma(d.α + d.β)
    return (log(y) - digamma(d.α) + ψ, log1p(-y) - digamma(d.β) + ψ)
end
# MvNormal: ∂/∂μ = P r and ∂/∂Σ = G = ½ (P r rᵀ P − P) with P = Σ⁻¹, r = y − μ. A vech
# coordinate (i, j) moves Σ[i, j] and Σ[j, i] together, so it collects G[i, j] + G[j, i].
function _focei_score(d::MvNormal, y)
    P = inv(Matrix(cov(d)))
    Pr = P * (y .- mean(d))
    k = length(d)
    s = Vector{eltype(Pr)}(undef, k + k * (k + 1) ÷ 2)
    s[1:k] .= Pr
    a = k
    @inbounds for j in 1:k, i in 1:j
        a += 1
        G = (Pr[i] * Pr[j] - P[i, j]) / 2
        s[a] = i == j ? G : 2G
    end
    return s
end
# Isotropic: ∂/∂μ = r/v, ∂/∂v = Σᵢ (rᵢ²/v² - 1/v)/2; diagonal: rᵢ/sᵢ and (rᵢ²/sᵢ² - 1/sᵢ)/2.
function _focei_score(d::_ScalMvNormal, y)
    iv = inv(d.Σ.value)
    z = (y .- d.μ) .* iv
    return vcat(z, (sum(abs2, z) - length(d) * iv) / 2)
end
function _focei_score(d::_DiagMvNormal, y)
    is = inv.(d.Σ.diag)
    z = (y .- d.μ) .* is
    return vcat(z, (z .* z .- is) ./ 2)
end

# Observed values in the order of `_focei_obs_dists_batch`: individual, observation row,
# outcome column, missing values skipped. Concrete eltype (e.g. Vector{Float64}) for the
# score loop. Scalar columns of mixed number types (Float64 next to Int64 counts or 0/1
# outcomes) are promoted to Float64 when exactly representable (every closed-form
# score converts y to the float type of the distribution parameters anyway): their
# `typejoin` `Real` would make every score call a dynamic dispatch, and the product of
# value and distribution unions too large to split.
function _focei_obs_values_batch(dm::DataModel, batch_info::REBatchInfo)
    out = Any[]
    cols = _focei_cols_val(get_obs_cols(dm))
    for i in get_inds(batch_info)
        obs_series = get_obs(get_series(get_individuals(dm)[i]))
        _focei_push_ys_ind!(out, obs_series, length(get_obs_rows(get_row_groups(dm))[i]), cols)
    end
    ys = map(identity, out)
    isconcretetype(eltype(ys)) && return ys
    all(y -> y isa Float64 || (y isa Integer && Float64(y) == y), ys) &&
        return Vector{Float64}(ys)
    return ys
end

# The observed values of a batch are data: built once per cache slot (#529), keyed by the
# batch's individuals and checked against the DataModel's individuals vector (which holds
# the observations; a cache built for another DataModel then rebuilds them).
function _focei_obs_values_batch(dm::DataModel, batch_info::REBatchInfo, cache::_LLCache)
    inds = get_individuals(dm)
    key = (:obs_values, get_inds(batch_info))
    entry = _focei_memo!(() -> (inds, _focei_obs_values_batch(dm, batch_info)), cache, key)
    entry[1] === inds && return entry[2]
    ys = _focei_obs_values_batch(dm, batch_info)
    cache.focei_memo[key] = (inds, ys)
    return ys
end

# grad += Σⱼ Jⱼᵀ sⱼ; `false` when a family has no closed-form score. Function barrier: the
# caller sees `ys` and `grad` abstractly typed, which made every per-observation score and
# broadcast a dynamic dispatch with heap allocations (dual-typed in the one-pass kernel).
function _focei_add_scores!(grad, dists_b, ys, J, vobs = nothing)
    offset = 0
    for j in eachindex(dists_b)
        s = _focei_score(dists_b[j], ys[j])
        s === nothing && return false
        for k in eachindex(s)
            Jk = view(J, offset + k, :)
            iszero(Jk) && continue   # the score may be NaN there (Poisson rate 0)
            grad .+= _focei_obs_scale(vobs, j, s[k]) .* Jk
        end
        offset += length(s)
    end
    return true
end

# Gradient of the batch log-joint and the negative FOCEI curvature from ONE Jacobian pass:
# ∇_b log f = Σⱼ Jⱼᵀ sⱼ + ∇_b log π with the closed-form scores sⱼ, so a Gauss-Newton inner
# step costs one AD solve instead of two (gradient and Jacobian separately). Returns
# `(grad, negH, logf)`; `grad` is `nothing` when a family has no closed-form score (the caller
# then takes the gradient by AD and keeps negH), `logf` (the log-joint) is `nothing` without
# `with_logf`. `nothing` when the evaluation fails.
function _focei_grad_negH_batch(
        dm::DataModel, batch_info::REBatchInfo, θ, b,
        const_cache::REConstantsCache, cache::_LLCache;
        interaction::Bool, tctx = nothing, shared_means = nothing, with_logf::Bool = false
    )
    try
        θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) :
            tctx.θ_re
        T = promote_type(eltype(θ_re), eltype(b))
        nb = get_n_b(batch_info)
        own = nothing
        tctx === nothing &&
            ((tctx, own) = _prior_dists(dm, batch_info, θ_re, cache))
        st = interaction ? _focei_stream(dm, batch_info, θ_re, b, const_cache, cache, T) : nothing
        parts = st !== nothing ? (nothing, nothing) : _focei_dists_jacobian(
                dm, batch_info, θ_re, b, const_cache, cache, interaction, tctx, own, shared_means
            )
        parts === nothing && return nothing
        dists, J = parts
        lp = _FOCEIPriorLogf(
            dm, batch_info, θ_re, const_cache, cache, _focei_ctx_for(tctx, θ_re), own
        )
        cfg = _focei_cfg!(() -> _prior_grad_cfg(lp, b), cache, :prior_grad, lp, b)
        grad = _fd(ForwardDiff.gradient, lp, b, cfg, Val(false))
        logf = with_logf ?
            _re_logpdf_batch(dm, batch_info, θ_re, b, const_cache, cache; tctx = tctx, own = own) : nothing
        Hdata = zeros(T, nb, nb)
        if st !== nothing
            grad = grad .+ st[1]
            Hdata = st[2]
            with_logf && (logf += st[3])
        elseif J !== nothing
            ys = _focei_obs_values_batch(dm, batch_info, cache)
            length(ys) == length(dists) || return nothing
            vobs = _focei_obs_weights_batch(dm, batch_info)
            with_logf && (logf += _foce_sum_logpdf(dists, ys, vobs, T))
            _focei_add_scores!(grad, dists, ys, J, vobs) || (grad = nothing)
            Hdata = _focei_data_term(J, dists, T, vobs)
        end
        return (grad, Hdata .+ _focei_prior_negH(dm, batch_info, θ_re, b, const_cache, cache, tctx, own), logf)
    catch err
        _is_numeric_error(err) && return nothing
        rethrow(err)
    end
end


# -------------------------------------------------------------------------------------
# 5. Hessian-builder plug-in for the shared Laplace objective/gradient machinery.
#
# FOCEI reuses Laplace's optimized marginal objective and trace-estimator gradient
# (config/buffer caching, the implicit db*/dθ term, batching, threading) verbatim,
# swapping only the inner Hessian via `_build_hess_b`.  The builder returns H = ∇²_b log f
# so that the downstream `negH = -H`; FOCEI's negH IS 𝓗 = Σ Jᵀ ℐ(φ) J − ∇²log π, hence it
# returns -𝓗.  Differentiating this first-order-AD Hessian for the log-determinant
# gradient is one AD order cheaper than Laplace's exact second-order Hessian, so the
# FOCEI marginal and its gradient are computed through the same fast code path.
# -------------------------------------------------------------------------------------

"""
    FisherInformationCurvature(interaction::Bool) <: AbstractCurvature

Curvature that replaces the inner Hessian with the expected-information (Gauss-Newton) form
`Σ Jᵀ ℐ(φ) J − ∇²log π` - one AD order lower than the exact Hessian, and positive definite
for `Normal` and `MvNormal` random effects (the prior term of other densities can be negative).
`interaction=true` gives FOCEI, `false` gives FOCE. See also `FOCEI`.
"""
struct FisherInformationCurvature <: AbstractCurvature
    interaction::Bool
end
const _FOCEIHess = FisherInformationCurvature

# Whether a curvature belongs to the FOCE log-joint; entry points that evaluate a FOCE
# objective set the cache flag from it (`_with_foce`, common.jl).
_foce_of(::Any) = false
_foce_of(c::FisherInformationCurvature) = !c.interaction

@inline function inner_curvature(
        m::FisherInformationCurvature, dm::DataModel,
        batch_info::REBatchInfo, θ, b, const_cache::REConstantsCache, cache::_LLCache,
        ws::CurvatureWorkspace; ctx::AbstractString = "", tctx = nothing
    )
    return -_focei_negH_batch(
        dm, batch_info, θ, b, const_cache, cache;
        interaction = m.interaction, tctx = tctx
    )
end

# FOCEI method of `_onepass_logdet_derivatives` (laplace.jl): F(θ, b) = [log f; ∇_b log f;
# vech(H)] from one Jacobian pass with the closed-form scores (without log f for the FOCE
# curvature on a FOCEI/Laplace log-joint). `nothing` when a family has no closed-form score or
# the evaluation fails at (θ, b).
function _onepass_logdet_derivatives(
        c::FisherInformationCurvature, dm::DataModel, batch_info::REBatchInfo, θ, b,
        const_cache::REConstantsCache, cache::_LLCache, tctx; split = nothing,
        shared_means = nothing, prior_cols::Bool = true, ysplit = nothing
    )
    # laplace_netode.jl checks the derivatives themselves (NaN) instead of a pass at (θ, b)
    if !(ysplit isa NamedTuple && ysplit.ctx isa _NSYCtx)
        r = _focei_grad_negH_batch(
            dm, batch_info, θ, b, const_cache, cache; interaction = c.interaction, tctx = tctx
        )
        (r === nothing || r[1] === nothing) && return nothing
    end
    nv = _ntri(length(b))
    # FOCE: H depends on θ through the prior mean too (dispersion at m(θ)), so no fixed
    # effect is prior-only and all of θ is differentiated through F (#423).
    (c.interaction && !_is_foce(cache)) || (split = (collect(1:length(θ)), Int[]))
    with_logf = c.interaction || _is_foce(cache)
    function F(θv, bv, tc, _)
        s = _focei_grad_negH_batch(
            dm, batch_info, θv, bv, const_cache, cache; interaction = c.interaction, tctx = tc,
            shared_means = shared_means, with_logf = with_logf
        )
        T = promote_type(eltype(θv), eltype(bv))
        # the caller reads the partials only, and those of `T(NaN)` are 0: a gradient of 0
        (s === nothing || s[1] === nothing) && return fill(NaN * T(NaN), with_logf + length(bv) + nv)
        return with_logf ? vcat(s[3], s[1], _vech(-s[2])) : vcat(s[1], _vech(-s[2]))
    end
    return _onepass_from_F(
        F, dm, batch_info, θ, b, const_cache, cache, tctx; with_logf = with_logf, split = split,
        prior_cols = prior_cols, ysplit = ysplit
    )
end

# Newton-step hook (laplace.jl `_newton_grad_hess!`): gradient and curvature in one pass.
function _newton_grad_hess!(
        g, c::FisherInformationCurvature, f, cfg, dm, batch_info, θ, b,
        const_cache, cache, tctx
    )
    r = _focei_grad_negH_batch(
        dm, batch_info, θ, b, const_cache, cache; interaction = c.interaction, tctx = tctx
    )
    # FOCE score (dispersion frozen at the prior mean) on a FOCEI/Laplace log-joint: the
    # curvature is the Newton step only, the gradient must be the one of `f`.
    if r === nothing || r[1] === nothing || !(c.interaction || _is_foce(cache))
        ForwardDiff.gradient!(g, f, b, cfg, Val(false))
        return r === nothing ? nothing : -r[2]
    end
    copyto!(g, r[1])
    return -r[2]
end

# -------------------------------------------------------------------------------------
# 6. Method types.
# -------------------------------------------------------------------------------------

"""
    FOCEI(; interaction=true, optimizer, optim_kwargs, adtype, inner_*, multistart_*,
            jitter, max_tries, jitter_growth, adaptive_jitter, jitter_scale, theta_tol,
            lb, ub, ignore_model_bounds, precondition, warm_starts,
            batch_threading) <: FittingMethod

First-Order Conditional Estimation with Interaction for random-effects models.

`FOCEI` is the Laplace approximation with the inner negative Hessian of the log-joint
replaced by the expected-information form `Σ Jᵀ ℐ(φ) J − ∇²log π`, where `J = ∂φ/∂η` is a
first-order Jacobian of the outcome-distribution parameters and `ℐ(φ)` is the closed-form
Fisher information of the outcome family.  This drops the per-subject Hessian from
second-order to first-order automatic differentiation. The first term is positive
semidefinite by construction, so the curvature is positive definite for `Normal` and
`MvNormal` random effects; the prior term of other densities, such as a wide `LogNormal`, can
be negative.

Set `interaction=false` for FOCE, which evaluates dispersion-type parameters (e.g. a
residual-error standard deviation) at the random-effects prior mean in the conditional
log-likelihood, the empirical Bayes modes and the curvature alike; the location parameters
are evaluated at the random effects.

Supported outcome families: `Normal`, `LogNormal`, `Laplace`, `Cauchy`, `Exponential`,
`Poisson`, `Bernoulli`, `Binomial`, `Geometric`, `Gamma`, `Beta`, `MvNormal`.  Hidden
Markov / Markov outcome models and any family without a registered Fisher information are
not supported — use [`Laplace`](@ref) for those.

A gradient-based outer optimizer must cap its line-search step; see the `optimizer` entry in
[`Laplace`](@ref) for why and for the measured numbers.

Keyword arguments mirror [`Laplace`](@ref) (including `precondition`, `multistart_progress`
(a progress bar for the inner EBE multistart), `warm_starts`,
see [`AcceptedWarmStarts`](@ref), and `batch_threading`, which threads over the individuals
of a nested or crossed random-effects batch for every `inner_optimizer`, default `false`; such a
batch ignores `inner_adtype`, see [`Laplace`](@ref)); the only
addition is `interaction::Bool=true`. The `optimizer` default is LBFGS with backtracking
(for mini-batching wrap the method in [`MiniBatch`](@ref)). The `inner_optimizer` default
differs from Laplace: a Gauss-Newton [`NewtonInner`](@ref) with the same Fisher-information
curvature (`NewtonInner(curvature = FisherInformationCurvature(true), x_abstol = 1e-8)`),
which needs first-order AD only and falls back to LBFGS where it stalls. Pass
`inner_optimizer = LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0))` for the
previous default; give any user-supplied Optim.jl inner optimizer such a bounded first step.
As in `Laplace`, `adtype = AutoEnzyme()` takes the θ-derivatives of the analytic outer
gradient in reverse mode (see `adtype` there); the default is forward mode.
The convergence flag is defined in [`Laplace`](@ref). If the empirical Bayes modes solved
afresh at the estimate give a lower objective than the modes the optimizer tracked, the estimate
is not an optimum of the reported objective; the optimizer is then restarted from the estimate
with the fresh modes, at most 3 times, and a restart that ends at a higher objective is
discarded (not with `warm_starts` or mini-batching).
`theta_tol` is deprecated, to be removed in the next breaking release; see [`Laplace`](@ref).
"""
struct FOCEI{O, K, A, IO, HO, CO, MS, L, U, US, WS} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    inner::IO
    hessian::HO
    cache::CO
    multistart::MS
    lb::L
    ub::U
    ignore_model_bounds::Bool
    precondition::Bool
    interaction::Bool
    update_schedule::US
    warm_starts::WS
    batch_threading::Bool
end

_update_schedule(m::FOCEI) = m.update_schedule

function FOCEI(;
        interaction::Bool = true,
        optimizer = nothing,
        optim_kwargs = nothing,
        adtype = Optimization.AutoForwardDiff(),
        inner_options = nothing,
        hessian_options = nothing,
        cache_options = nothing,
        multistart_options = nothing,
        inner_optimizer = NewtonInner(curvature = FisherInformationCurvature(true), x_abstol = 1.0e-8),
        inner_kwargs = NamedTuple(),
        inner_adtype = Optimization.AutoForwardDiff(),
        inner_grad_tol = :auto,
        multistart_n = 50,
        multistart_k = nothing,
        multistart_grad_tol = inner_grad_tol,
        multistart_max_rounds = 1,
        multistart_sampling = :lhs,
        multistart_progress = false,
        jitter = 1.0e-6,
        max_tries = 6,
        jitter_growth = 10.0,
        adaptive_jitter = true,
        jitter_scale = 1.0e-6,
        theta_tol = 0.0,
        lb = nothing,
        ub = nothing,
        ignore_model_bounds = false,
        precondition = true,
        warm_starts::Union{Nothing, AcceptedWarmStarts} = nothing,
        batch_threading::Bool = false
    )
    optimizer = _resolve_outer_optimizer(optimizer)
    inner = inner_options === nothing ?
        LaplaceInnerOptions(
            inner_optimizer, _as_namedtuple(inner_kwargs), inner_adtype, inner_grad_tol
        ) : inner_options
    hess = hessian_options === nothing ?
        _laplace_hessian_options(
            jitter, max_tries, jitter_growth, adaptive_jitter, jitter_scale, true, false, 8
        ) :
        hessian_options
    label = interaction ? "FOCEI" : "FOCE"
    _validate_laplace_hessian_options(hess, label)
    _validate_laplace_keywords(
        label, inner_grad_tol, multistart_n, multistart_k, multistart_max_rounds, :backtrack,
        multistart_grad_tol
    )
    multistart_k = something(multistart_k, 10)
    cache = cache_options === nothing ? LaplaceCacheOptions(theta_tol) : cache_options
    ms = multistart_options === nothing ?
        LaplaceMultistartOptions(
            multistart_n, multistart_k, multistart_grad_tol,
            multistart_max_rounds, _as_symbol(multistart_sampling), Bool(multistart_progress)
        ) : multistart_options
    optim_kwargs === nothing &&
        (optim_kwargs = _outer_default_optim_kwargs(optimizer, (; maxiters = 1000)))
    return FOCEI(
        optimizer, _optim_kwargs_nt("FOCEI", optim_kwargs), _normalize_adtype(adtype), inner, hess, cache,
        ms, lb, ub, ignore_model_bounds, precondition, interaction, :all,
        warm_starts, batch_threading
    )
end

"""
    FOCE(; kwargs...) -> FOCEI

First-Order Conditional Estimation without interaction: an alias for
`FOCEI(; interaction = false, kwargs...)`. Dispersion-type parameters (e.g. a residual-error
standard deviation) are evaluated at the random-effects prior mean, in the conditional
log-likelihood as well as in the curvature. Accepts every keyword of
[`FOCEI`](@ref) except `interaction`, which raises an `ArgumentError`.
"""
function FOCE(; kwargs...)
    haskey(kwargs, :interaction) &&
        throw(ArgumentError("FOCE() has no interaction keyword; use FOCEI(interaction = ...) instead."))
    return FOCEI(; interaction = false, kwargs...)
end

# -------------------------------------------------------------------------------------
# 7. Distribution guard.
# -------------------------------------------------------------------------------------

function _focei_validate_distributions(
        dm::DataModel; ode_args::Tuple, ode_kwargs::NamedTuple, foce::Bool = false
    )
    d = _focei_unsupported_dist(dm; ode_args = ode_args, ode_kwargs = ode_kwargs)
    d isa MvNormal && throw(_focei_dense_mvn_error(d))
    d === nothing ||
        error(
        "FOCEI does not support outcome distribution $(typeof(d)). " *
            "Supported families: Normal, LogNormal, Laplace, Cauchy, Exponential, " *
            "Poisson, Bernoulli, Binomial, Geometric, Gamma, Beta, MvNormal. " *
            "Use Laplace for hidden-Markov / unsupported outcomes."
    )
    foce && _foce_validate_prior_means(dm; ode_args = ode_args, ode_kwargs = ode_kwargs)
    return nothing
end

# FOCE evaluates dispersion parameters at the random-effects prior mean, so it must be finite.
function _foce_validate_prior_means(dm::DataModel; ode_args::Tuple, ode_kwargs::NamedTuple)
    fe = get_fixed(get_model(dm))
    θ_re = _symmetrize_psd_params(get_θ0_untransformed(fe), fe)
    _, batch_infos, const_cache = _build_re_chart_batch_infos(dm, NamedTuple(); logs = true)
    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs, force_saveat = true
    )
    for info in batch_infos
        nb = get_n_b(info)
        nb == 0 && continue
        dists = _focei_obs_dists_at_start(dm, info, θ_re, const_cache, ll_cache)
        dists === nothing && continue
        any(d -> !isempty(_focei_dispersion_indices(d)), dists) || continue
        m = try
            _focei_prior_mean_b(dm, info, θ_re, const_cache, ll_cache)
        catch err
            err isa MethodError || rethrow(err)
            throw(
                ArgumentError(
                    "FOCE evaluates dispersion parameters at the random-effects prior mean, " *
                        "which is not available for this random-effects distribution " *
                        "($(sprint(showerror, err; context = :limit => true))). " *
                        "Use FOCEI or Laplace instead."
                )
            )
        end
        all(isfinite, m) || throw(
            ArgumentError(
                "FOCE evaluates dispersion parameters at the random-effects prior mean, " *
                    "which is not finite here (e.g. a Cauchy random effect has no mean). " *
                    "Use FOCEI or Laplace instead."
            )
        )
    end
    return nothing
end

# Default random-effects approximation of Wald UQ (MCEM/SAEM fits) and identifiability:
# FOCEI, or Laplace when an outcome family has no closed-form Fisher information.
function _default_re_approx(dm::DataModel; ode_args::Tuple = (), ode_kwargs::NamedTuple = NamedTuple())
    return _focei_unsupported_dist(dm; ode_args = ode_args, ode_kwargs = ode_kwargs) === nothing ?
        FOCEI() : Laplace()
end

# First outcome distribution FOCEI cannot handle (at the initial values and the default
# inner start), or nothing.
@light function _focei_unsupported_dist(dm::DataModel; ode_args::Tuple, ode_kwargs::NamedTuple)
    fe = get_fixed(get_model(dm))
    θ0 = get_θ0_untransformed(fe)
    θ_re = _symmetrize_psd_params(θ0, fe)
    _, batch_infos, const_cache = _build_re_chart_batch_infos(dm, NamedTuple(); logs = true)
    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs, force_saveat = true
    )
    for info in batch_infos
        get_n_b(info) == 0 && continue
        dists = _focei_obs_dists_at_start(dm, info, θ_re, const_cache, ll_cache)
        (dists === nothing || isempty(dists)) && continue
        for d in dists
            _focei_is_supported(d) || return d
        end
    end
    return nothing
end

# Outcome distributions of a batch at the default inner start (the prior mean, inside the
# random-effects support, unlike b = 0 for e.g. a LogNormal random effect); `nothing` when
# they cannot be built there.
function _focei_obs_dists_at_start(dm::DataModel, info::REBatchInfo, θ_re, const_cache, ll_cache)
    b0 = _laplace_default_b0(dm, info, θ_re, const_cache, ll_cache)
    return try
        _focei_obs_dists_batch(dm, info, θ_re, b0, const_cache, ll_cache)
    catch err
        _is_numeric_error(err) || rethrow(err)
        nothing
    end
end

# -------------------------------------------------------------------------------------
# 8. Fit drivers.
# -------------------------------------------------------------------------------------

@once function _fit_model(
        dm::DataModel, method::FOCEI, args...;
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
        constants = constants, constants_re = constants_re, penalty = penalty,
        ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization,
        rng = rng, theta_0_untransformed = theta_0_untransformed, store_data_model = store_data_model,
        extra_objective = extra_objective,
    )
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) &&
        error("FOCEI requires random effects. Use MLE/MAP for fixed-effects models.")
    fe = get_fixed(get_model(dm))
    fixed_names = get_names(fe)
    isempty(fixed_names) && error("FOCEI requires at least one fixed effect.")
    fixed_set = Set(fixed_names)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name).")
    end

    # Shared driver (laplace.jl): FOCEI is Laplace with the Gauss-Newton /
    # Fisher-information inner Hessian, a hard NaN-backtrack policy, and the
    # closed-form-information outcome check. BlackBoxOptim is allowed on the same
    # terms as Laplace: it is derivative-free and only needs the objective, so the
    # finite-bounds validation and start clamping in `resolve_optimizer_bounds` apply.
    return _fit_laplace_family(
        dm, method, _FOCEIHess(method.interaction), args,
        fit_kwargs,
        d -> _focei_validate_distributions(
            d; ode_args = ode_args,
            ode_kwargs = ode_kwargs, foce = !method.interaction
        );
        nan_recovery = :backtrack, allow_bbo = true,
        constants = constants, constants_re = constants_re, penalty = penalty,
        ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization,
        rng = rng, theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model, extra_objective = extra_objective
    )
end

"""
    evaluate_objective(dm::DataModel, method::Union{Laplace, FOCEI}; theta, kwargs...) -> Real

Objective of `method` at the fixed-effect values `theta`, including the inner empirical-Bayes
solve, without optimizing. The value is on the scale of [`get_objective`](@ref) (the negative
approximate marginal log-likelihood, plus `extra_objective` when given), so it
equals `get_objective(fit_model(dm, method; kwargs...))` at that fit's estimate. An individual
with several modes can be an exception: they are searched here afresh, from the prior mean and, where
that ends at an improbable mode, once more from several starts, but not from the modes of the fit. A
worse mode gives a higher value.

`theta` is on the natural scale: a `ComponentArray` (e.g. `get_params(res; scale = :untransformed)`),
a `FitParameters`, or a `NamedTuple`/`Dict` as for `theta_0_untransformed`, where fixed effects
it does not name keep their declared values. The remaining keywords (`constants_re`,
`extra_objective`, `ode_args`, `ode_kwargs`, `serialization`, `rng`) are those of
[`fit_model`](@ref). Supported for `Laplace`, `FOCEI` and `FOCE`.

The same evaluation runs when `fit_model` is called with every fixed effect in `constants`; it
returns a `FitResult` with the empirical Bayes estimates, `get_converged` `missing` and zero
iterations.
"""
function evaluate_objective(dm::DataModel, method::Union{Laplace, FOCEI}; theta, kwargs...)
    haskey(kwargs, :constants) &&
        error("evaluate_objective: pass all fixed-effect values through `theta`, not `constants`.")
    theta isa FitParameters && (theta = theta.untransformed)
    theta = _as_namedtuple(theta)
    theta isa Union{NamedTuple, ComponentArray} ||
        error("evaluate_objective: `theta` must be a ComponentArray, FitParameters, NamedTuple or Dict of natural-scale fixed effects; got $(typeof(theta)).")
    names = get_names(get_fixed(get_model(dm)))
    absent = theta isa ComponentArray ? [n for n in names if !hasproperty(theta, n)] : Symbol[]
    isempty(absent) || error("evaluate_objective: `theta` is missing fixed effect(s) $(join(absent, ", ")).")
    _validate_theta_override(dm, theta, "theta")
    θ = _coerce_theta_0(dm, theta)
    constants = NamedTuple{Tuple(names)}(Tuple(copy(getproperty(θ, n)) for n in names))
    res = fit_model(dm, method; constants = constants, store_data_model = false, kwargs...)
    return get_objective(res)
end
