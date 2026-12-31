export Laplace
export FrequentistREResult
export NewtonInner
export AcceptedWarmStarts

using ForwardDiff
using LinearAlgebra
using Optimization
using OptimizationOptimJL
using LineSearches
using SciMLBase
using ComponentArrays
using Random
using Distributions
using StaticArrays
using ProgressMeter

struct LaplaceADCache{G, H, O, B}
    grad_cfg::G
    hess_cfg::H
    optf::O
    buffers::B
end

struct _LaplaceLogfBatch{DM, INFO, TH, CC, CA, CX}
    dm::DM
    info::INFO
    θ::TH
    const_cache::CC
    cache::CA
    tctx::CX   # _LaplaceThetaCtx built from θ, or nothing
end

function _LaplaceLogfBatch(dm, info, θ, const_cache, cache)
    return _LaplaceLogfBatch(dm, info, θ, const_cache, cache, nothing)
end

@inline function (f::_LaplaceLogfBatch)(b)
    return _laplace_logf_batch(f.dm, f.info, f.θ, b, f.const_cache, f.cache; tctx = f.tctx)
end

# Compact ForwardDiff tags (#408). The default tag `Tag{typeof(f), eltype(x)}` embeds the
# closure type (DataModel, caches) in every Dual type and in every signature the Duals
# reach. The Laplace/FOCEI AD sites use one small tag type per differentiated function
# instead. Invariants that keep nested passes free of perturbation confusion:
# 1. a tag type stands for one differentiated function role (as `typeof(f)` did); a pass is
#    never nested in a pass with the same tag (a Hessian's two levels share it, as usual);
# 2. its value type is the promoted eltype of x and of every captured input that can carry
#    duals (θ, b; contexts are built from θ), so a pass inside an outer AD pass gets a tag
#    whose value type contains the outer tag, and `≺` below orders them by that containment.
# The tags no longer match `typeof(f)`, so these calls pass `Val(false)` (no tag check).
struct _TagLogfB end        # _LaplaceLogfBatch in b (inner Newton, b-Hessian, block-arrow); u-passes of VEM
struct _TagLogfTheta end    # _LaplaceLogfTheta in θ (envelope term); every θ-pass of VEM
struct _TagPriorLogfB end   # _FOCEIPriorLogf in b (prior gradient/Hessian)
struct _TagFOCEIPhiB end    # _FOCEIPhi in b (FOCEI outcome-parameter Jacobian)
struct _TagOnePassX end     # one-pass Jacobian over x = (θ[o], b) (`_onepass_kernel`)
struct _TagOnePassFb end    # its inner b-Hessian of log f (exact-Hessian F)
struct _TagOnePassP end     # one-pass Jacobian over the prior-only θ[p]
struct _TagJxA end          # `_onepass_J_x_inner`: outer Jacobian over β (A)
struct _TagJxGx end         # middle Jacobian over β (Gx); both also in `_onepass_dir_kernel`
struct _TagJxG end          # innermost gradient over x (g)
struct _TagRevB end         # single-partial b-levels of the reverse outer gradient (#709) and of
# `_curvature_scalar`: inner one
struct _TagRevBB end        # its outer b-level
struct _SAEMScaleTag end    # SAEM: log scale factors of the scale step
struct _TagHessX end        # both levels of the Hessians in laplace_hess.jl
struct _TagStX end          # laplace_static.jl: outer pass over (θ[o], b)
struct _TagStB end          # laplace_static.jl: both b-levels
struct _TagStP end          # laplace_static.jl: random-effect parameters in θ
struct _TagSolve end        # every level within an ODE solve (`_solve_retag`)

@inline _tag_eltype(x::AbstractArray) = eltype(x)
@inline _nl_tag(t, x, ctx...) =
    ForwardDiff.Tag(t, promote_type(_tag_eltype(x), map(_tag_eltype, ctx)...))

# Calls `f(args...)` without inferring it, for ForwardDiff calls whose chunk size is chosen at run
# time and for the kernels that take it. Their dispatch is dynamic anyway, but inference would
# follow them through the whole likelihood with an unknown chunk size, for code that never runs.
@inline _fd(f::F, args::Vararg{Any, N}) where {F, N} = Base.inferencebarrier(f)(args...)

# ForwardDiff orders tags by a creation counter, but a package image can cache counter values
# from its own precompile session, which can put an outer tag after the inner one. A pair with
# a NoLimits tag is ordered by type instead: the tag whose value type contains the other is inner.
const _NLTag = Union{
    _TagLogfB, _TagLogfTheta, _TagPriorLogfB, _TagFOCEIPhiB, _TagOnePassX, _TagOnePassFb,
    _TagOnePassP, _TagJxA, _TagJxGx, _TagJxG, _TagRevB, _TagRevBB, _SAEMScaleTag, _TagHessX, _TagSolve,
    _TagStX, _TagStB, _TagStP,
}
@inline _has_tag(::Type, ::Type) = false
@inline _has_tag(::Type{ForwardDiff.Dual{S, V, N}}, ::Type{T}) where {S, V, N, T} =
    S === T || _has_tag(S, T) || _has_tag(V, T)
@inline _has_tag(::Type{ForwardDiff.Tag{F, V}}, ::Type{T}) where {F, V, T} = _has_tag(V, T)
@inline _nl_prec(a, b) = _has_tag(b, a) ? true :
    _has_tag(a, b) ? false : ForwardDiff.tagcount(a) < ForwardDiff.tagcount(b)
@inline ForwardDiff.:≺(a::Type{ForwardDiff.Tag{F1, V1}}, b::Type{ForwardDiff.Tag{F2, V2}}) where {F1 <: _NLTag, V1, F2, V2} =
    _nl_prec(a, b)
@inline ForwardDiff.:≺(a::Type{ForwardDiff.Tag{F1, V1}}, b::Type{ForwardDiff.Tag{F2, V2}}) where {F1, V1, F2 <: _NLTag, V2} =
    _nl_prec(a, b)
@inline ForwardDiff.:≺(a::Type{ForwardDiff.Tag{F1, V1}}, b::Type{ForwardDiff.Tag{F2, V2}}) where {F1 <: _NLTag, V1, F2 <: _NLTag, V2} =
    _nl_prec(a, b)

# f: `_LaplaceLogfBatch`, or another function of b that replaces it in the split quadrature rule
@inline _logfb_ctx(f) = f.θ
@inline _logfb_tag(f, b) = _nl_tag(_TagLogfB(), b, _logfb_ctx(f))
@inline _logfb_grad_cfg(f, b) =
    _fd(ForwardDiff.GradientConfig, f, b, ForwardDiff.Chunk(b), _logfb_tag(f, b))
@inline _logfb_hess_cfg(f, b) =
    _fd(ForwardDiff.HessianConfig, f, b, ForwardDiff.Chunk(b), _logfb_tag(f, b))
@inline _logfb_hess_cfg(f, res, b) =
    _fd(ForwardDiff.HessianConfig, f, res, b, ForwardDiff.Chunk(b), _logfb_tag(f, b))
_logfb_gradient(f, b) = _fd(ForwardDiff.gradient, f, b, _logfb_grad_cfg(f, b), Val(false))
_logfb_hessian(f, b) = _fd(ForwardDiff.hessian, f, b, _logfb_hess_cfg(f, b), Val(false))

struct _LaplaceLogfBatchParam{DM, INFO, CC, CA}
    dm::DM
    info::INFO
    const_cache::CC
    cache::CA
end

# `p` is either θ itself or a `(θ, tctx)` tuple (the θ-context is θ-only work
# hoisted out of the inner solve's many objective evaluations; see
# `_LaplaceThetaCtx`). The branch is resolved at compile time per p-type.
@inline function (f::_LaplaceLogfBatchParam)(b, p)
    if p isa Tuple
        return -_laplace_logf_batch(
            f.dm, f.info, p[1], b, f.const_cache, f.cache; tctx = p[2]
        )
    end
    return -_laplace_logf_batch(f.dm, f.info, p, b, f.const_cache, f.cache)
end

struct _LaplaceLogfTheta{DM, INFO, B, CC, CA}
    dm::DM
    info::INFO
    b::B
    const_cache::CC
    cache::CA
end

@inline function (f::_LaplaceLogfTheta)(θ)
    return _laplace_logf_batch(f.dm, f.info, θ, f.b, f.const_cache, f.cache)
end

@inline _logftheta_grad_cfg(f::_LaplaceLogfTheta, θ) = _fd(
    ForwardDiff.GradientConfig, f, θ, ForwardDiff.Chunk(θ), _nl_tag(_TagLogfTheta(), θ, f.b)
)
_logftheta_gradient(f::_LaplaceLogfTheta, θ) =
    _fd(ForwardDiff.gradient, f, θ, _logftheta_grad_cfg(f, θ), Val(false))

struct _LaplaceLogdetTheta{DM, INFO, B, CC, CA, H, A, HM}
    dm::DM
    info::INFO
    b::B
    const_cache::CC
    cache::CA
    hess::H
    ad_cache::A
    bi::Int
    hmode::HM
end

@inline function (f::_LaplaceLogdetTheta)(θ)
    return _laplace_logdet_negH(
        f.dm, f.info, θ, f.b, f.const_cache, f.cache, f.ad_cache, f.bi;
        jitter = f.hess.jitter,
        max_tries = f.hess.max_tries,
        growth = f.hess.growth,
        adaptive = f.hess.adaptive,
        scale_factor = f.hess.scale_factor,
        ctx = "grad_logdet_θ",
        hmode = f.hmode
    )[1]
end

struct _LaplaceLogdetB{DM, INFO, TH, CC, CA, H, A, HM, TC}
    dm::DM
    info::INFO
    θ::TH
    const_cache::CC
    cache::CA
    hess::H
    ad_cache::A
    bi::Int
    hmode::HM
    tctx::TC
end

@inline function (f::_LaplaceLogdetB)(b)
    return _laplace_logdet_negH(
        f.dm, f.info, f.θ, b, f.const_cache, f.cache, f.ad_cache, f.bi;
        jitter = f.hess.jitter,
        max_tries = f.hess.max_tries,
        growth = f.hess.growth,
        adaptive = f.hess.adaptive,
        scale_factor = f.hess.scale_factor,
        ctx = "grad_logdet_b",
        hmode = f.hmode,
        tctx = f.tctx
    )[1]
end

# `_is_numeric_error` lives in utils/GeneralUtils.jl (needed by common.jl too).

# ── SAEM anneal-to-fixed helpers ─────────────────────────────────────────────

function _saem_anneal_names(res::FitResult)
    get_result(res) isa SAEMResult || return ()
    if get_method(res) isa _SavedFittingMethod
        notes = res.result.notes
        if notes isa NamedTuple && hasproperty(notes, :anneal_to_fixed)
            return notes.anneal_to_fixed
        end
        return ()
    end
    return get_method(res).saem.anneal_to_fixed
end

# For each annealed RE, compute the prior-distribution mean per group level at
# the final θu, and pin those levels via constants_re so the EBE optimizer
# excludes them entirely.  Levels the user pins in constants_re keep the user value.
function _saem_anneal_constants_re(
        dm::DataModel,
        θu::ComponentArray,
        anneal_names,
        constants_re::NamedTuple
    )
    isempty(anneal_names) && return constants_re
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    helpers = get_helper_funs(get_model(dm))
    model_funs = get_model_funs(get_model(dm))

    level_means = Dict{Symbol, Dict{Any, Any}}()
    for name in anneal_names
        level_means[Symbol(name)] = Dict{Any, Any}()
    end

    for ind in get_individuals(dm)
        for name in anneal_names
            sym = Symbol(name)
            # re_groups stores a Vector of unique levels for that individual
            gvec = getfield(get_re_groups(ind), sym)
            for gv in gvec
                haskey(level_means[sym], gv) && continue
                dists = dists_builder(θu, get_const_cov(ind), model_funs, helpers)
                dist = getfield(dists, sym)
                level_means[sym][gv] = _re_mean(dist)
            end
        end
    end

    pairs = Pair{Symbol, Any}[k => v for (k, v) in Base.pairs(constants_re)]
    for name in anneal_names
        sym = Symbol(name)
        i = findfirst(p -> first(p) === sym, pairs)
        if i === nothing
            push!(pairs, sym => level_means[sym])
        else
            # user-pinned levels win; the other levels keep their mean (#578)
            user = _normalize_constants_re(dm, NamedTuple{(sym,)}((last(pairs[i]),)))
            pairs[i] = sym => merge(level_means[sym], getfield(user, sym))
        end
    end
    return NamedTuple(pairs)
end

struct _LaplaceBStarCache{T, B}
    b_star::Vector{Vector{T}}
    has_bstar::B
    # First-order predictor of the mode, b*(θ) ≈ pred_b + pred_db (θ - pred_θ), from the
    # implicit-function derivative db*/dθ of the last gradient evaluation (per batch; empty
    # = none). Only a warm start for the inner solve, never a result.
    pred_θ::Vector{Vector{Float64}}
    pred_b::Vector{Vector{Float64}}
    pred_db::Vector{Matrix{Float64}}
    # after a split gradient (`_xsplit_table`) the network weights enter through the table
    # values: `(; y, dbdy, re)`, `re`: with those of `@randomEffects`; else `nothing`
    pred_y::Vector{Any}
end
_LaplaceBStarCache(b_star, has_bstar) = _LaplaceBStarCache(
    b_star, has_bstar, [Float64[] for _ in b_star], [Float64[] for _ in b_star],
    [zeros(0, 0) for _ in b_star], fill!(Vector{Any}(undef, length(b_star)), nothing)
)

function _laplace_store_predictor!(bc::_LaplaceBStarCache, bi::Int, θ, b, dbdθ, y = nothing)
    eltype(dbdθ) <: ForwardDiff.Dual && return nothing
    bc.pred_y[bi] = y
    (all(isfinite, dbdθ) && all(isfinite, b)) || (empty!(bc.pred_θ[bi]); return nothing)
    bc.pred_θ[bi] = collect(Float64, θ)
    bc.pred_b[bi] = collect(Float64, b)
    bc.pred_db[bi] = Matrix{Float64}(dbdθ)
    return nothing
end
_laplace_store_predictor!(::Nothing, bi::Int, θ, b, dbdθ, y = nothing) = nothing

function _laplace_predict_bstar(bc::_LaplaceBStarCache, bi::Int, θ, nb::Int, xtab = nothing, inds = nothing)
    θ0 = bc.pred_θ[bi]
    (length(θ0) == length(θ) && length(bc.pred_b[bi]) == nb) || return nothing
    pred = bc.pred_b[bi] .+ bc.pred_db[bi] * (collect(Float64, θ) .- θ0)
    s = bc.pred_y[bi]
    s === nothing || !_tab_has_rf(xtab, θ, inds) ||
        (pred .+= s.dbdy * (_xpack_batch(s.re ? xtab : (; xtab..., re = nothing), inds) .- s.y))
    return all(isfinite, pred) ? pred : nothing
end

struct _LaplaceGradCache{T, L, G, V}
    last_b::L
    last_logf::Vector{T}
    last_gradb::G
    last_valid::V
end

# Typed key→config stores for the per-batch ForwardDiff config caches. Iterating
# the old `Vector{Any}` of `(key, cfg)` pairs boxed every key on retrieval
# (measured ~270 B / 180 ns per warm hit, with several hits per
# `_laplace_grad_batch` call). With concretely-typed keys the scan is
# allocation-free; the config itself stays `Any` because its concrete type
# depends on the runtime chunk size — its single dynamic use site is the
# ForwardDiff entry call, which is the specializing barrier anyway.
const _FDCfgStore = Vector{Tuple{Tuple{DataType, DataType, Int}, Any}}
const _FDHessCfgStore = Vector{Tuple{Tuple{DataType, DataType}, Any}}

mutable struct _LaplaceGradBuffers{T}
    grad_logf::Vector{T}
    Gθ::Matrix{T}
    grad_logdet_θ::Vector{T}
    grad_logdet_b::Vector{T}
    Jθ::Matrix{T}
    Jb::Matrix{T}
    nθ::Int
    nb::Int
    gradb_tmp::Vector{T}
    grad_logf_cfg::_FDCfgStore
    Gθ_cfg::_FDCfgStore
    gθ_grad_cfg::_FDCfgStore
    logdet_θ_cfg::_FDCfgStore
    logdet_b_cfg::_FDCfgStore
    Jθ_cfg::_FDCfgStore
    Jb_cfg::_FDCfgStore
    # memo of `_theta_split_obs_re` (see `_onepass_split!`): key (nothing = unset), (o, p)
    split_key::Any
    split::Tuple{Vector{Int}, Vector{Int}}
end

struct _LaplaceHessCache{T, L, H, C, V}
    last_b::L
    last_logdet::Vector{T}
    last_H::H
    last_chol::C
    last_valid::V
    last_logf::Vector{T}   # log f at last_b when the inner solve left it, else NaN
    # curvature of a seeded entry's H (the inner Newton solve's `curvature`), else nothing
    last_seed::Vector{Any}
end
_LaplaceHessCache(last_b, last_logdet, last_H, last_chol, last_valid) = _LaplaceHessCache(
    last_b, last_logdet, last_H, last_chol, last_valid,
    fill(eltype(last_logdet)(NaN), length(last_logdet)),
    Any[nothing for _ in eachindex(last_logdet)]
)

# Exact Hessian ∇²_b log f at b left by the inner Newton solve at the current θ (seeded
# entry, `last_chol === nothing`, from an exact-Hessian solve; see
# `_laplace_store_mode_hess!`), else `nothing`.
function _laplace_mode_hess(hc, bi::Int, b)
    (hc !== nothing && hc.last_valid[bi] && hc.last_chol[bi] === nothing) || return nothing
    hc.last_seed[bi] isa ExactHessianCurvature || return nothing
    hc.last_b[bi] == b || return nothing
    return hc.last_H[bi]
end

# log f(b) left by the inner solve at this θ (see `_laplace_store_mode_hess!`), else NaN.
function _laplace_cached_logf(hc, bi::Int, b, use_cache::Bool)
    (use_cache && hc !== nothing && hc.last_valid[bi]) || return NaN
    hc.last_b[bi] == b || return NaN
    return hc.last_logf[bi]
end

mutable struct _LaplaceCache{T, B, G, A, H}
    θ_cache::Union{Nothing, AbstractVector{T}}
    bstar_cache::B
    grad_cache::G
    ad_cache::A
    hess_cache::H
    # Committed warm starts of `AcceptedWarmStarts` (one vector per batch, empty until the
    # first commit); `nothing` = default rule (warm start from the last evaluated θ).
    warm::Union{Nothing, Vector{Vector{Float64}}}
    # Per-thread likelihood caches `(dm, ll_cache, caches)` of `_laplace_thread_caches`,
    # built once per EBE cache instead of on every objective call (they hold no θ).
    thread_caches::Any
    # `(batch_infos, structures)` of `_ba_structures!` (block_arrow.jl), or nothing
    structures::Any
    # thread over the individuals of a structured batch (`batch_threading` of the method)
    batch_threading::Bool
    # `(batch_infos, codes)` of `_kink_memo!` (laplace_kink.jl), or nothing
    nonsmooth::Any
    # modes are solved with the support-edge treatment of laplace_edge.jl (Laplace/FOCEI)
    edge::Bool
    # curvature for which `b_star` holds the expansion points of laplace_power.jl, or nothing
    # (modes), and the last solve per batch (`missing`: failed)
    power_mode::Any
    power::Vector{Any}
    # what the last gradient call with `keep_hess` left for the Hessian (`_laplace_outer_hess`)
    hess_state::Any
    # per batch: the modes of its mixture components at the last gradient (`_kink_mixture_term`)
    part_modes::Vector{Any}
    # `(batch_infos, axes of θ, plan)` of laplace_static.jl
    static::Any
    # `_laplace_modes!` searches again where a cold search ended at an improbable mode; not at
    # the start of a Laplace or FOCEI fit, `cold_obj!` does it at the end and restarts from there
    recheck::Bool
    # modes of other batches as candidates of that second search, empty in every other search
    others::Vector{Vector{Float64}}
    # explicit inner ctor: the auto outer ctor leaves T unbound for θ_cache=nothing (Aqua, 1.10)
    function _LaplaceCache{T, B, G, A, H}(θ_cache, bstar_cache, grad_cache, ad_cache, hess_cache) where {T, B, G, A, H}
        return new{T, B, G, A, H}(
            θ_cache, bstar_cache, grad_cache, ad_cache, hess_cache, nothing, nothing, nothing, false,
            nothing, false, nothing, Any[nothing for _ in bstar_cache.b_star], nothing,
            Any[nothing for _ in bstar_cache.b_star], nothing, true, Vector{Float64}[]
        )
    end
end

function _LaplaceCache(
        θ_cache::AbstractVector{T},
        bstar_cache::_LaplaceBStarCache{T, B},
        grad_cache::_LaplaceGradCache{T, L, G, V},
        ad_cache::A,
        hess_cache::Union{Nothing, _LaplaceHessCache}
    ) where {T, B, L, G, V, A}
    return _LaplaceCache{
        T, typeof(bstar_cache), typeof(grad_cache), typeof(ad_cache), typeof(hess_cache),
    }(
        θ_cache, bstar_cache, grad_cache, ad_cache, hess_cache
    )
end

function _LaplaceCache(
        θ_cache::Nothing,
        bstar_cache::_LaplaceBStarCache{T, B},
        grad_cache::_LaplaceGradCache{T, L, G, V},
        ad_cache::A,
        hess_cache::Union{Nothing, _LaplaceHessCache}
    ) where {T, B, L, G, V, A}
    return _LaplaceCache{
        T, typeof(bstar_cache), typeof(grad_cache), typeof(ad_cache), typeof(hess_cache),
    }(
        θ_cache, bstar_cache, grad_cache, ad_cache, hess_cache
    )
end

function _init_laplace_ad_cache(n::Int)
    grad_cfg = Vector{Any}(undef, n)
    hess_cfg = Vector{Any}(undef, n)
    optf = Vector{Any}(undef, n)
    buffers = Vector{Any}(undef, n)
    fill!(grad_cfg, nothing)
    fill!(hess_cfg, nothing)
    fill!(optf, nothing)
    fill!(buffers, nothing)
    return LaplaceADCache(grad_cfg, hess_cfg, optf, buffers)
end

function _get_fd_cfg!(store::_FDCfgStore, f, x, builder::Function)
    key = (typeof(f), eltype(x), length(x))
    cfg = nothing
    if isempty(store)
        cfg = builder()
        push!(store, (key, cfg))
        return cfg
    end
    for (k, c) in store
        if k == key
            return c
        end
    end
    cfg = builder()
    push!(store, (key, cfg))
    return cfg
end

_ntri(n::Int) = n * (n + 1) ÷ 2

function _vech!(out::AbstractVector, H::AbstractMatrix)
    n = size(H, 1)
    idx = 1
    @inbounds for j in 1:n
        for i in 1:j
            out[idx] = H[i, j]
            idx += 1
        end
    end
    return out
end

function _vech(H::AbstractMatrix)
    out = Vector{eltype(H)}(undef, _ntri(size(H, 1)))
    return _vech!(out, H)
end

function _vech_weights!(out::AbstractVector, Ainv::AbstractMatrix)
    n = size(Ainv, 1)
    idx = 1
    @inbounds for j in 1:n
        for i in 1:j
            out[idx] = i == j ? Ainv[i, i] : 2 * Ainv[i, j]
            idx += 1
        end
    end
    return out
end

function _get_grad_buffers!(
        ad_cache::LaplaceADCache, bi::Int, T::Type, nθ::Int, nb::Int, use_trace::Bool
    )
    entry = ad_cache.buffers[bi]
    if entry === nothing || !(entry isa _LaplaceGradBuffers) || entry.nθ != nθ ||
            entry.nb != nb || !(eltype(entry.grad_logf) === T)
        grad_logf = Vector{T}(undef, nθ)
        Gθ = Matrix{T}(undef, nb, nθ)
        grad_logdet_θ = Vector{T}(undef, nθ)
        grad_logdet_b = Vector{T}(undef, nb)
        ntri = _ntri(nb)
        Jθ = use_trace ? Matrix{T}(undef, ntri, nθ) : Matrix{T}(undef, 0, 0)
        Jb = use_trace ? Matrix{T}(undef, ntri, nb) : Matrix{T}(undef, 0, 0)
        gradb_tmp = Vector{T}(undef, nb)
        entry = _LaplaceGradBuffers(
            grad_logf, Gθ, grad_logdet_θ, grad_logdet_b, Jθ, Jb,
            nθ, nb, gradb_tmp,
            _FDCfgStore(), _FDCfgStore(), _FDCfgStore(), _FDCfgStore(),
            _FDCfgStore(), _FDCfgStore(), _FDCfgStore(), nothing, (Int[], Int[])
        )
        ad_cache.buffers[bi] = entry
    elseif use_trace && (size(entry.Jθ, 1) == 0 || size(entry.Jb, 1) == 0)
        ntri = _ntri(nb)
        entry.Jθ = Matrix{T}(undef, ntri, nθ)
        entry.Jb = Matrix{T}(undef, ntri, nb)
    end
    # The slot is an untyped `Vector{Any}` element — assert the concrete buffer
    # type here so every downstream field access dispatches statically.
    return entry::_LaplaceGradBuffers{T}
end

function _init_laplace_hess_cache(T::Type, n::Int)
    last_b = [Vector{T}() for _ in 1:n]
    last_logdet = fill(T(NaN), n)
    last_H = [Matrix{T}(undef, 0, 0) for _ in 1:n]
    last_chol = Vector{Any}(undef, n)
    fill!(last_chol, nothing)
    last_valid = fill(false, n)
    return _LaplaceHessCache(last_b, last_logdet, last_H, last_chol, last_valid)
end

# Fresh full EBE cache (b*/gradient/AD/Hessian sub-caches) — shared by every
# fit entry point that runs the Laplace-family inner problem.
# The validity flags are `Vector{Bool}`, not `BitVector`: this cache is written
# concurrently by the per-batch tasks, and a BitVector packs 64 flags per word, so
# two tasks setting different batch indices lose one of the two updates.
# `::Type{T}` keeps the comprehensions typed when they are empty (no batches): with an
# unspecialised `T::Type`, Julia 1.10 infers their element type as `Any`.
function _init_laplace_eval_cache(n_batches::Int, ::Type{T}) where {T <: Real}
    bstar_cache = _LaplaceBStarCache([Vector{T}() for _ in 1:n_batches], fill(false, n_batches))
    grad_cache = _LaplaceGradCache(
        [Vector{T}() for _ in 1:n_batches],
        fill(T(NaN), n_batches),
        [Vector{T}() for _ in 1:n_batches],
        fill(false, n_batches)
    )
    ad_cache = _init_laplace_ad_cache(n_batches)
    hess_cache = _init_laplace_hess_cache(T, n_batches)
    return _LaplaceCache(nothing, bstar_cache, grad_cache, ad_cache, hess_cache)
end

function _re_start_value(dist, dim::Int, T)
    if dim == 1
        v = 0.0
        ok = false
        try
            v = _re_mean(dist)
            # Cauchy and TDist(ν<=1) have a NaN mean; a NaN start poisons the whole
            # mode search, so treat it as unusable and fall through to the median.
            ok = all(isfinite, v)
        catch
        end
        if !ok
            try
                v = median(dist)
                ok = all(isfinite, v)
            catch
            end
        end
        # A length-1 multivariate distribution (e.g. 1-D MvNormal) returns a
        # length-1 vector mean/median; the flat b-vector slot is scalar, so
        # reduce it to its single element.
        ok && v isa AbstractVector && (v = first(v))
        return ok ? T(v) : T(0.0)
    else
        v = nothing
        ok = false
        try
            v = _re_mean(dist)
            ok = all(isfinite, v)
        catch
        end
        if !ok
            try
                v = median(dist)
                ok = all(isfinite, v)
            catch
            end
        end
        if ok && v isa AbstractVector && length(v) == dim
            return T.(v)
        else
            return zeros(T, dim)
        end
    end
end

# ALR chart (see re_batch.jl) of a simplex random-effect prior: density in u, including the
# Jacobian Σ log x_k of x = softmax([u; 0]), and the centre used as inner start.
_logpdf_alr(d::Distributions.MvLogitNormal, u) = _logpdf_ad(d.normal, u)
function _logpdf_alr(d::Distributions.Dirichlet, u)
    lx = _alr_logx(u)
    α = d.alpha
    length(α) == length(lx) ||
        throw(DimensionMismatch("Dirichlet of length $(length(α)) against $(length(u)) ALR coordinates."))
    return sum(k -> α[k] * lx[k], eachindex(lx)) - d.lmnB
end
function _logpdf_alr(d, u)
    x = _alr_inverse(u)
    return _logpdf_ad(d, x) + sum(log, x)
end

# Log chart: log b is Normal(μ, σ) or MvNormal(μ, Σ), and the density of log b is p(b) b.
# `_logpdf_log`: other random effects of the model compile to nothing here, not to the generic `_logpdf_alr`.
@inline _logpdf_log(d::Union{LogNormal, Distributions.MvLogNormal}, u) = _logpdf_alr(d, u)
_logpdf_log(d, u) = throw(ArgumentError("a $(nameof(typeof(d))) random effect has no log chart"))
_logpdf_alr(d::LogNormal, u::Real) = _logpdf_ad(Normal(d.μ, d.σ; check_args = false), u)
_logpdf_alr(d::LogNormal, u::AbstractVector) = _logpdf_alr(d, only(u))
_logpdf_alr(d::Distributions.MvLogNormal, u::AbstractVector) = _logpdf_ad(d.normal, u)
_alr_center(d::LogNormal) = d.μ
_alr_center(d::Distributions.MvLogNormal) = Distributions.mean(d.normal)

_alr_center(d::Distributions.MvLogitNormal) = Distributions.mean(d.normal)
_alr_center(d::Distributions.Dirichlet) = _alr_forward(d.alpha)
_alr_center(d) = _alr_forward(_re_mean(d))

@inline function _re_chart_prior_lp(chart::Symbol, dists, re::Symbol, u, has_anneal::Bool, anneal_sds, ::Type{T}) where {T}
    chart === :log && return _re_chart_lp(_logpdf_log, dists, re, u, has_anneal, anneal_sds, T)
    return _rare(_re_chart_lp)(_logpdf_alr, dists, re, u, has_anneal, anneal_sds, T)::T
end
@inline function _re_chart_lp(lpf::F, dists, re::Symbol, u, has_anneal::Bool, anneal_sds, ::Type{T}) where {F, T}
    if has_anneal && haskey(anneal_sds, re)
        dist = _saem_apply_anneal_dist(getproperty(dists, re), getfield(anneal_sds, re))
        return convert(T, lpf(dist, u))
    end
    return _re_static_lp(lpf, dists, re, u, T)
end

@inline function _laplace_lhs_unit(n::Int, rng::AbstractRNG)
    n <= 0 && return Float64[]
    u = ((0:(n - 1)) .+ rand(rng, n)) ./ n
    return u[Random.randperm(rng, n)]
end

@inline function _laplace_lhs_draws_univariate(dist, n::Int, rng::AbstractRNG)
    n <= 0 && return Any[]
    dist isa Distributions.UnivariateDistribution || return nothing
    try
        Distributions.quantile(dist, 0.5)
    catch
        return nothing
    end
    u = _laplace_lhs_unit(n, rng)
    out = Vector{Any}(undef, n)
    @inbounds for i in eachindex(u)
        out[i] = Distributions.quantile(dist, u[i])
    end
    return out
end

@inline function _laplace_marginal_mvnormal(dist, i::Int)
    marg = _re_marginals(dist)
    if marg !== nothing
        return i <= length(marg) ? marg[i] : nothing
    end
    if dist isa Distributions.AbstractMvNormal
        μ = Distributions.mean(dist)
        Σ = Distributions.cov(dist)
        return Normal(μ[i], sqrt(Σ[i, i]))
    elseif dist isa Distributions.MvLogNormal
        μ = Distributions.mean(dist.normal)
        Σ = Distributions.cov(dist.normal)
        return LogNormal(μ[i], sqrt(Σ[i, i]))
    elseif dist isa Distributions.MvLogitNormal
        # MvLogitNormal: outer dim = d+1 (simplex), inner MvNormal dim = d.
        # The i-th ALR coordinate (for i ≤ d) is Normal(μ[i], sqrt(Σ[i,i])).
        # The reference category (i = d+1) has no simple marginal.
        i <= length(dist.normal) || return nothing
        μ = Distributions.mean(dist.normal)
        Σ = Distributions.cov(dist.normal)
        return Normal(μ[i], sqrt(Σ[i, i]))
    end
    return nothing
end

function _laplace_lhs_draws_mvnormal(dist, n::Int, rng::AbstractRNG, dim::Int)
    n <= 0 && return Any[]
    first_m = _laplace_marginal_mvnormal(dist, 1)
    first_m === nothing && return nothing
    draws_by_dim = Vector{Vector{Any}}(undef, dim)
    for j in 1:dim
        mj = _laplace_marginal_mvnormal(dist, j)
        mj === nothing && return nothing
        dj = _laplace_lhs_draws_univariate(mj, n, rng)
        dj === nothing && return nothing
        draws_by_dim[j] = dj
    end
    out = Vector{Vector{Any}}(undef, n)
    for i in 1:n
        vi = Vector{Any}(undef, dim)
        for j in 1:dim
            vi[j] = draws_by_dim[j][i]
        end
        out[i] = vi
    end
    return out
end

# Robustness wrapper: RE-distribution construction can throw on a numerically
# degenerate θ the outer optimizer steps into (e.g. a singular Ω, even on the
# cholesky scale via exp-underflow). Fall back to a zero start — the subsequent
# logf evaluation returns -Inf and the optimizer backtracks instead of the whole
# fit crashing (mirrors the `_laplace_logf_batch` exception policy).
function _laplace_default_b0(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache;
        tctx = nothing
    )
    try
        return _laplace_default_b0_impl(dm, batch_info, θ, const_cache, cache; tctx = tctx)
    catch err
        if _is_numeric_error(err)
            return zeros(eltype(θ), max(get_n_b(batch_info), 0))
        end
        rethrow(err)
    end
end

function _laplace_default_b0_impl(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache;
        tctx = nothing
    )
    nb = get_n_b(batch_info)
    nb == 0 && return Float64[]
    T = eltype(θ)
    b0 = zeros(T, nb)
    model_funs = cache.model_funs
    helpers = cache.helpers
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) :
        tctx.θ_re
    cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(cache)
    for (ri, re) in enumerate(re_names)
        info = get_re_info(batch_info)[ri]
        isempty(get_levels(get_re_map(info))) && continue
        for (li, _) in enumerate(get_levels(get_re_map(info)))
            rep_idx = get_reps(info)[li]
            dists = tctx === nothing ?
                dists_builder(
                    θ_re, get_const_cov(get_individuals(dm)[rep_idx]), model_funs, helpers
                ) :
                tctx.dists[ri][li]
            dist = getproperty(dists, re)
            start = _is_chart(info) ? T.(_alr_center(dist)) :
                _re_start_value(dist, get_dim(info), T)
            r = get_ranges(info)[li]
            if _is_chart(info)
                b0[r] .= start
            elseif get_is_scalar(info) || get_dim(info) == 1
                b0[first(r)] = start
            else
                b0[r] .= start
            end
        end
    end
    return b0
end

function _laplace_sample_b0s(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        n::Int,
        sampling::Symbol;
        tctx = nothing
    )
    n <= 0 && return Vector{Vector{eltype(θ)}}()
    _resolve_multistart_sampling(sampling, "inner multistart sampling")
    T = eltype(θ)
    nb = get_n_b(batch_info)
    nb == 0 && return [T[] for _ in 1:n]
    # On a numerically degenerate θ (see `_laplace_default_b0`) keep the zero
    # candidates instead of crashing — the logf screening discards bad starts.
    try
        return _laplace_sample_b0s_impl(
            dm, batch_info, θ, const_cache, cache, rng, n, sampling; tctx = tctx
        )
    catch err
        if _is_numeric_error(err)
            return [zeros(T, nb) for _ in 1:n]
        end
        rethrow(err)
    end
end

function _laplace_sample_b0s_impl(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        n::Int,
        sampling::Symbol;
        tctx = nothing
    )
    T = eltype(θ)
    nb = get_n_b(batch_info)
    b0s = [zeros(T, nb) for _ in 1:n]
    model_funs = cache.model_funs
    helpers = cache.helpers
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) :
        tctx.θ_re
    cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(cache)
    for (ri, re) in enumerate(re_names)
        info = get_re_info(batch_info)[ri]
        isempty(get_levels(get_re_map(info))) && continue
        for (li, _) in enumerate(get_levels(get_re_map(info)))
            rep_idx = get_reps(info)[li]
            dists = tctx === nothing ?
                dists_builder(
                    θ_re, get_const_cov(get_individuals(dm)[rep_idx]), model_funs, helpers
                ) :
                tctx.dists[ri][li]
            dist = getproperty(dists, re)
            r = get_ranges(info)[li]
            dim = length(r)
            if get_is_scalar(info)
                draws = sampling === :lhs ? _laplace_lhs_draws_univariate(dist, n, rng) :
                    nothing
                draws === nothing && (draws = [rand(rng, dist) for _ in 1:n])
                for i in 1:n
                    v = draws[i]
                    if v isa AbstractVector
                        length(v) == 1 ||
                            error("Expected scalar random effect for $(re), got vector of length $(length(v)).")
                        v = v[1]
                    end
                    b0s[i][first(r)] = convert(T, info.chart === :log ? log(v) : v)
                end
            else
                draws = (
                        sampling === :lhs &&
                        (
                            dist isa Distributions.AbstractMvNormal ||
                            dist isa Distributions.MvLogNormal ||
                            dist isa Distributions.MvLogitNormal
                        )
                    ) ?
                    _laplace_lhs_draws_mvnormal(dist, n, rng, dim) : nothing
                draws === nothing && (
                    draws = info.chart === :alr ? [_alr_forward(rand(rng, dist)) for _ in 1:n] :
                        [rand(rng, dist) for _ in 1:n]
                )
                info.chart === :log && (draws = [log.(v) for v in draws])
                for i in 1:n
                    v = draws[i]
                    if v isa Number
                        b0s[i][r] .= convert(T, v)
                    else
                        vv = vec(v)
                        length(vv) == dim ||
                            error("Expected random effect draw for $(re) with length $(dim), got $(length(vv)).")
                        b0s[i][r] .= T.(vv)
                    end
                end
            end
        end
    end
    return b0s
end

@inline function _laplace_gradb_cached!(
        cache::_LaplaceCache,
        bi::Int,
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache::_LLCache,
        b;
        tctx = nothing
    )
    # Callers use this gradient only for convergence checks, so it is taken at the values.
    (eltype(θ) === Float64 && eltype(b) === Float64) || return _laplace_gradb_cached!(
        cache, bi, dm, info, _laplace_floatize(θ), const_cache, ll_cache,
        Float64[_laplace_value(x) for x in b]
    )
    grad_cache = cache.grad_cache
    # A Dual-typed cache (built under an outer ForwardDiff pass) cannot hold it.
    use_cache = eltype(grad_cache.last_gradb[bi]) === Float64
    if use_cache && grad_cache.last_valid[bi]
        b_last = grad_cache.last_b[bi]
        if length(b_last) == length(b)
            same = true
            @inbounds for i in eachindex(b_last)
                if b_last[i] != b[i]
                    same = false
                    break
                end
            end
            if same
                return (grad_cache.last_gradb[bi], grad_cache.last_logf[bi])
            end
        end
    end
    f = _LaplaceLogfBatch(dm, info, θ, const_cache, ll_cache, tctx)
    logf = f(b)
    entry = cache.ad_cache.grad_cfg[bi]
    if entry === nothing
        entry = _FDCfgStore()
        cache.ad_cache.grad_cfg[bi] = entry
    end
    entry = entry::_FDCfgStore
    cfg = _get_fd_cfg!(entry, f, b, () -> _logfb_grad_cfg(f, b))
    gradb = use_cache ? grad_cache.last_gradb[bi] : similar(b)
    if length(gradb) != length(b)
        resize!(gradb, length(b))   # in place: the cache must keep the buffer it returns
    end
    _fd(ForwardDiff.gradient!, gradb, f, b, cfg, Val(false))
    use_cache || return (gradb, logf)
    b_last = grad_cache.last_b[bi]
    if length(b_last) != length(b)
        resize!(b_last, length(b))
    end
    copyto!(b_last, b)
    grad_cache.last_logf[bi] = logf
    grad_cache.last_valid[bi] = true
    return (gradb, logf)
end

# Outcomes whose log-density is piecewise linear in the location (Distributions.Laplace, also
# inside a censored, truncated, mixture or product distribution): their data Hessian is 0 almost
# everywhere, so the Laplace objective grows without bound in the RE scale and an exact-Hessian
# AGHQ rule is badly scaled (#468).
_is_nonsmooth_outcome(d) = d isa Distributions.Laplace
_is_nonsmooth_outcome(d::_OutcomeContainer) = any(_is_nonsmooth_outcome, _outcome_parts(d))

# Outcome families of a batch (#628): 0 without a nonsmooth outcome, 1 with one and a
# closed-form Fisher information for every family, 2 with one next to a family without.
function _nonsmooth_class(dists)
    any(_is_nonsmooth_outcome, dists) || return Int8(0)
    return all(_focei_is_supported, dists) ? Int8(1) : Int8(2)
end

# A property of the model, so it is kept in the cache slot once the model evaluated.
function _nonsmooth_class(dm::DataModel, info::REBatchInfo, θ, b, const_cache, cache::_LLCache)
    key = (:nonsmooth_class, get_inds(info))
    v = get(cache.focei_memo, key, nothing)
    v === nothing || return v::Int8
    θ_re = _symmetrize_psd_params(_laplace_floatize(θ), get_fixed(get_model(dm)))
    dists = try
        bf = Float64[_laplace_value(x) for x in b]
        _focei_obs_dists_or_nothing(dm, info, θ_re, bf, const_cache, cache)
    catch err
        err isa InterruptException && rethrow(err)
        nothing
    end
    dists === nothing && return Int8(0)   # the model did not evaluate here: asked again
    return cache.focei_memo[key] = _nonsmooth_class(dists)
end

# A nonsmooth outcome puts kinks into the marginal objective, where no Hessian exists: AD takes
# one side, finite differences average over the kink. The latter stay in use there (#670).
@once function _any_nonsmooth_outcome(dm::DataModel, batch_infos, θu, const_cache, ll_cache)
    c = ll_cache isa AbstractVector ? first(ll_cache) : ll_cache
    return any(batch_infos) do info
        get_n_b(info) > 0 &&
            _nonsmooth_class(dm, info, θu, zeros(get_n_b(info)), const_cache, c) != 0
    end
end

# Warns (once per fit) when a batch keeps the exact Hessian next to a nonsmooth outcome
# (`_batch_hmode`).
@once function _warn_nonsmooth_fallback(dm::DataModel, batch_infos, θu, const_cache, ll_cache, label)
    c = ll_cache isa AbstractVector ? first(ll_cache) : ll_cache
    any(batch_infos) do info
        get_n_b(info) > 0 &&
            _nonsmooth_class(dm, info, θu, zeros(get_n_b(info)), const_cache, c) == 2
    end || return nothing
    @warn "$label: an outcome is Distributions.Laplace (also censored, truncated, or in a mixture " *
        "or product), in a batch with an outcome family that " *
        "has no closed-form Fisher information. $label uses the Fisher-information curvature " *
        "for a Distributions.Laplace outcome; it is not available here, so the exact Hessian is " *
        "kept. At an empirical Bayes mode on a kink of the log-density (an observation with " *
        "zero residual) that Hessian is one-sided, so the objective can jump between " *
        "neighbouring parameter values and can grow without bound in the random-effect scale. " *
        "Use SAEM or MCEM for this model."
    return nothing
end

# Support check of the constant RE levels owned by the batch: 0 when every fixed level
# lies in the support of its prior, else -Inf. Fixed levels are conditioned on (#480):
#   log p(y, b | θ) = Σ_batches [log p(y_b | b, θ) + log p(b_free | θ)],
# their prior density is not added (it is unbounded as the RE scale -> 0). A level fixed
# through `constants_re` can sit in several batches; only its owner's batch checks it.
function _const_re_prior_logf(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ_re::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache;
        anneal_sds::NamedTuple = NamedTuple()
    )
    isempty(const_cache.is_const) && return zero(eltype(θ_re))
    T = eltype(θ_re)
    ll = zero(T)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    has_anneal = !isempty(anneal_sds)
    for (ri, re) in enumerate(get_re_names(re_cache))
        owner = const_cache.owner[ri]
        isempty(owner) && continue   # no fixed level; a look at the mask of all levels costs N per batch
        const_mask = const_cache.is_const[ri]
        for i in get_inds(batch_info)
            for id in get_ind_level_ids(re_cache)[i][ri]
                (const_mask[id] && owner[id] == i) || continue
                dists = dists_builder(
                    θ_re, get_const_cov(get_individuals(dm)[i]),
                    cache.model_funs, cache.helpers
                )
                v = get_is_scalar(re_cache)[ri] ?
                    T(const_cache.scalar_vals[ri][id]) :
                    T.(const_cache.vector_vals[ri][id])
                lp = if has_anneal && haskey(anneal_sds, re)
                    dist = _saem_apply_anneal_dist(
                        getproperty(dists, re),
                        getfield(anneal_sds, re)
                    )
                    convert(T, _logpdf_ad(dist, v))
                else
                    _logpdf_re_static(dists, re, v, T)
                end
                # #480: a pinned level is conditioned on, so its prior density is not
                # part of the objective (it is unbounded as the RE scale -> 0); only
                # its support is checked.
                isfinite(lp) || return T(-Inf)
            end
        end
    end
    return ll
end

# Wrapper around the batch log-density. An invalid RE covariance — e.g. a degenerate
# matrix-exp (`:expm`) draw the optimizer/UQ steps into — makes distribution construction
# throw (`PosDefException` etc.) rather than return a finite density. Treat such numeric
# failures as a -Inf log-density so callers backtrack instead of crashing. The try/catch is
# free on the non-throwing path, so the hot-path performance of the impl is preserved.
function _laplace_logf_batch(
        dm::DataModel, batch_info::REBatchInfo, θ::ComponentArray,
        b, const_cache::REConstantsCache, cache::_LLCache;
        anneal_sds::NamedTuple = NamedTuple(), tctx = nothing
    )
    T = promote_type(eltype(θ), eltype(b))
    try
        # The RE-prior terms box through the RE-distribution RGF (`dists_builder` returns
        # `Any`, a codegen-level limit shared with `calculate_prede`), so the impl infers
        # `Any`. Pin the batch log-density to `T` here so the differentiated M-step Q
        # objective (`acc += w*logf` in the Q-core) stays concrete. AD-safe: `convert` is
        # identity when the value is already `T`, an AD-correct zero-partial lift otherwise.
        return convert(
            T,
            _laplace_logf_batch_impl(
                dm, batch_info, θ, b, const_cache,
                cache; anneal_sds = anneal_sds, tctx = tctx
            )
        )::T
    catch err
        if _is_numeric_error(err)
            return convert(T, -Inf)::T
        end
        rethrow(err)
    end
end

# Type-stable logpdf for one RE picked out of the dists NamedTuple by name.
# `getproperty(dists, re)` with a runtime Symbol makes the subsequent `logpdf` a
# dynamic call, which routes Enzyme through its runtime-activity rules — and those
# have no forward-mode implementation for the BLAS/LAPACK kernels inside e.g.
# MvNormal's logpdf (`trtrs`: "Runtime Activity not yet implemented for
# Forward-Mode BLAS calls"). A chain of `getfield` with constant indices keeps every
# logpdf call statically dispatched without copying the distributions into a tuple:
# `values(dists)` of a NamedTuple loaded from a table was a copy Enzyme's type analysis
# could not follow (EnzymeNoTypeError, #527).
@inline _logpdf_re_static(dists::NamedTuple, re::Symbol, v, ::Type{T}) where {T} =
    _re_static_lp(_logpdf_ad, dists, re, v, T)
@generated function _re_static_lp(lpf::F, dists::NamedTuple{K}, re::Symbol, v, ::Type{T}) where {F, K, T}
    ex = :(throw(ArgumentError(string("Random effect ", re, " not found in distributions NamedTuple."))))
    for i in length(K):-1:1
        ex = :(re === $(QuoteNode(K[i])) ? convert(T, lpf(getfield(dists, $i), v)) : $ex)
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

# FOCE at a Float64 θ (#641): the outcome distributions at the prior mean m(θ), which no b
# changes, and those at the last Float64 b evaluated (the accepted trial of a Newton step
# is the point of its next Jacobian pass). `key`: the (dm, batch, constants) they belong to.
mutable struct _FOCEMemo
    key::Any
    mean_dists::Any   # nothing: not evaluated
    b::Vector{Float64}
    b_dists::Any      # nothing: not evaluated
end
_FOCEMemo() = _FOCEMemo(nothing, nothing, Float64[], nothing)

# θ-only work shared across the many b-evaluations of one batch at a fixed θ:
# the symmetrized parameter vector and the per-(RE, free-level) distribution
# NamedTuples (full builder outputs, so `_logpdf_re_static` keeps its static
# dispatch). Optionally carries the prior Hessian Λ = -∇²_b log π(b), which is
# constant in b when every RE distribution is Gaussian — FOCEI reuses it across
# its negH builds (b-paths only; θ-dual paths rebuild so ∂Λ/∂θ stays exact).
#
# Correctness contract: a context is valid only for the θ it was built from and
# must not cross a θ change — every use below builds it locally inside a scope
# where θ is fixed (one inner solve, one gradient, one Hessian, one batch term).
struct BatchThetaContext{TH, D, L, R}
    θ_re::TH
    dists::D          # Vector (per RE) of Vector (per free level) of builder NamedTuples
    prior_hess::L     # nothing, or cached Λ (all-Gaussian REs only)
    foce::_FOCEMemo   # FOCE outcome distributions that stay valid at this θ (focei.jl)
    # RE-free model-function values per individual of the batch (`_batch_refree`, #406)
    refree::R
end
BatchThetaContext(θ_re, dists, prior_hess) = BatchThetaContext(θ_re, dists, prior_hess, _FOCEMemo(), nothing)
BatchThetaContext(θ_re, dists, prior_hess, foce::_FOCEMemo) = BatchThetaContext(θ_re, dists, prior_hess, foce, nothing)
_tctx_refree(::Nothing, k, i) = nothing
_tctx_refree(t::BatchThetaContext, k, i) = _refree_at(t.refree, k, i)
_refree_at(::Nothing, k, i) = nothing
# a context used with another batch than it was built for falls back to the per-call path
_refree_at(r::NamedTuple, k, i) = (k <= length(r.inds) && r.inds[k] == i) ? r.vals[k] : nothing
const _LaplaceThetaCtx = BatchThetaContext

function build_batch_theta_context(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        cache::_LLCache;
        tab = nothing
    )
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    return _LaplaceThetaCtx(
        θ_re, _batch_re_dists(dm, batch_info, θ_re, cache, tab), nothing, _FOCEMemo(),
        _batch_refree(dm, batch_info, θ_re, cache, tab)
    )
end

# Values per individual of a batch, for a `BatchThetaContext` at θ_re; `nothing` without
# RE-free calls or at a numerically degenerate θ (the per-call path then reports -Inf).
# `tab`: a `_refree_table` at θ_re covering the batch, sliced instead of evaluated (#406).
function _batch_refree(dm::DataModel, batch_info::REBatchInfo, θ_re, cache::_LLCache, tab = nothing)
    _tab_has_rf(tab, θ_re, get_inds(batch_info)) &&
        return (; inds = collect(get_inds(batch_info)), vals = [_tab_rf(tab, i) for i in get_inds(batch_info)])
    rb = get_model(dm).formulas.rowbatch
    (rb === nothing || !_ROWBATCH[]) && return nothing
    try
        inds = collect(get_inds(batch_info))
        return (; inds, vals = [_refree_values(rb, dm, i, θ_re, cache) for i in inds])
    catch err
        _is_numeric_error(err) || rethrow(err)
        return nothing
    end
end

# Builder outputs per (RE, free level). The builder returns the distributions of all REs at
# once, so it runs once per representative individual and is shared across the REs (#401).
function _batch_re_dists(dm::DataModel, batch_info::REBatchInfo, θ_re, cache::_LLCache, tab = nothing)
    builder = create_random_effect_distribution(get_random(get_model(dm)))
    re_info = get_re_info(batch_info)
    t = tab !== nothing && _tab_has_re(tab, θ_re, _batch_reps(re_info)) ? tab : nothing
    build(rep) = builder(
        θ_re, get_const_cov(get_individuals(dm)[rep]), _tab_mf(cache.model_funs, t, rep), cache.helpers
    )
    length(re_info) == 1 && return [[build(rep) for rep in get_reps(re_info[1])]]
    # ponytail: linear scans, O(levels × reps) per batch; a rep→slot map if huge nested batches matter
    reps = _batch_reps(re_info)
    built = [build(rep) for rep in reps]
    return [[built[findfirst(==(rep), reps)] for rep in get_reps(rinfo)] for rinfo in re_info]
end
function _batch_reps(re_info)
    reps = Int[]
    for rinfo in re_info, rep in get_reps(rinfo)
        rep in reps || push!(reps, rep)
    end
    return reps
end
const _build_theta_ctx = build_batch_theta_context

# Hot-path variant for per-evaluation callers: `nothing` for a single RE, where every builder
# call is already needed and the nested vectors would only allocate; `_level_re_dists` then
# calls the builder per level directly. Also `nothing` under dual θ: storing and reloading
# nested-dual distributions blows up LLVM optimization of the prior (minutes per type).
@inline _shared_re_dists(dm::DataModel, batch_info::REBatchInfo, θ_re, cache::_LLCache) =
    _shared_re_dists_used(batch_info, θ_re) ? _batch_re_dists(dm, batch_info, θ_re, cache) :
    nothing
@inline _shared_re_dists_used(batch_info::REBatchInfo, θ_re) =
    !(length(get_re_info(batch_info)) == 1 || eltype(θ_re) <: ForwardDiff.Dual)

@inline function _level_re_dists(shared, dm::DataModel, rinfo, ri::Int, li::Int, θ_re, cache::_LLCache)
    shared === nothing || return shared[ri][li]
    return create_random_effect_distribution(get_random(get_model(dm)))(
        θ_re, get_const_cov(get_individuals(dm)[get_reps(rinfo)[li]]), cache.model_funs, cache.helpers
    )
end

# Every random effect has a Gaussian prior in the coordinates of the batch.
@inline function _re_all_gaussian(dm::DataModel, info::REBatchInfo)
    types = values(get_re_types(get_random(get_model(dm))))
    return all(ri -> types[ri] in (:Normal, :MvNormal) || get_re_info(info)[ri].chart === :log, eachindex(types))
end

# Attach the (b-constant, Gaussian-RE) prior Hessian to a context. Computed at
# `b` via the same ForwardDiff path FOCEI uses, so the cached matrix is
# bit-identical to a per-call evaluation; for Gaussian REs the prior is
# quadratic in b, hence the Hessian is the same at every b and its ∂/∂b is
# exactly zero — matching the dual partials the per-call path would produce.
function _ctx_with_prior_hess(
        tctx::_LaplaceThetaCtx,
        dm::DataModel,
        batch_info::REBatchInfo,
        const_cache::REConstantsCache,
        cache::_LLCache,
        b
    )
    _re_all_gaussian(dm, batch_info) || return tctx
    lp = _FOCEIPriorLogf(dm, batch_info, tctx.θ_re, const_cache, cache, tctx)
    cfg = _focei_cfg!(() -> _prior_hess_cfg(lp, b), cache, :prior_hess, lp, b)
    Λ = _prior_neg_hess(lp, b, cfg)
    return _LaplaceThetaCtx(tctx.θ_re, tctx.dists, Λ, tctx.foce, tctx.refree)
end

# Exception-safe variant of `_build_theta_ctx`: a degenerate θ falls back to
# `nothing` (the per-call path, whose logf wrapper turns the same exceptions
# into -Inf), instead of letting the throw escape a path that was previously
# protected only inside the evaluation.
function _safe_theta_ctx(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        cache::_LLCache;
        tab = nothing
    )
    try
        return _build_theta_ctx(dm, batch_info, θ, cache; tab)
    catch err
        if _is_numeric_error(err)
            return nothing
        end
        rethrow(err)
    end
end

# Context for a Gauss-Newton inner solve (`FisherInformationCurvature`) at a fixed Float64
# θ: the b-constant Gaussian-RE prior Hessian attached once per solve, so the Newton
# iterations (`_focei_prior_negH`) stop re-running ForwardDiff.hessian of the prior at
# every step. Same matrix bit for bit (see `_ctx_with_prior_hess`); a non-Gaussian RE
# prior, an existing Λ, another curvature or a failed evaluation leave `tctx` unchanged.
function _newton_curvature_ctx(
        curvature, tctx, dm::DataModel, batch_info::REBatchInfo,
        const_cache::REConstantsCache, cache::_LLCache, b
    )
    (curvature isa _FOCEIHess && tctx isa _LaplaceThetaCtx && tctx.prior_hess === nothing) ||
        return tctx
    return try
        _ctx_with_prior_hess(tctx, dm, batch_info, const_cache, cache, b)
    catch err
        _is_numeric_error(err) ? tctx : rethrow(err)
    end
end

# Context for one objective/gradient batch term; FOCEI additionally gets the
# cached prior Hessian when the REs are all Gaussian. `tctx`: a prebuilt context. (`hmode` is untyped here
# because `_HessMode` is defined further down this file.)
function _objective_theta_ctx(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        b,
        hmode;
        tctx = _safe_theta_ctx(dm, batch_info, θ, cache)
    )
    tctx === nothing && return nothing
    hmode isa _FOCEIHess || return tctx
    return try
        _ctx_with_prior_hess(tctx, dm, batch_info, const_cache, cache, b)
    catch err
        if _is_numeric_error(err)
            tctx
        else
            rethrow(err)
        end
    end
end

# Free-level RE prior term log p(η_free | θ_re) for a batch. Shared by the Laplace/FOCEI/SAEM
# joint (`_laplace_logf_batch_impl`), the Q2 M-step (`_re_logpdf_batch`), and the AGHQ
# logcorrection (`_re_prior_logf_batch`). Uses `_logpdf_re_static` so the logpdf stays
# statically dispatched (Enzyme forward-mode BLAS safe); the anneal branch keeps dynamic
# getproperty, matching the previous per-function behaviour.
@inline function _re_prior_lp(dists, re::Symbol, v, has_anneal::Bool, anneal_sds, ::Type{T}) where {T}
    if has_anneal && haskey(anneal_sds, re)
        dist = _saem_apply_anneal_dist(getproperty(dists, re), getfield(anneal_sds, re))
        return convert(T, _logpdf_ad(dist, v))
    end
    return _logpdf_re_static(dists, re, v, T)
end

# Builder output of each counted level of `_re_free_prior_logf`: per level from a table
# (`nothing`: one builder call per level), or one output for a single-individual batch.
struct _PriorLevelDists{S}
    shared::S
end
struct _PriorOwnDists{O}
    own::O
end
@inline _prior_level_dists(s::_PriorLevelDists, dm, info, ri, li, θ_re, cache) =
    _level_re_dists(s.shared, dm, info, ri, li, θ_re, cache)
@inline _prior_level_dists(s::_PriorOwnDists, dm, info, ri, li, θ_re, cache) = s.own

# `own`: a single-individual batch's own builder output at θ_re, when already built.
# The source of the distributions is chosen before the level loop, so no local changes type
# inside it (a `Union{Nothing, ...}` there failed Enzyme's type analysis).
function _re_free_prior_logf(
        dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        b, cache::_LLCache; anneal_sds::NamedTuple = NamedTuple(), tctx = nothing,
        own = nothing
    )
    # single-individual batch: a level whose representative is another individual is a
    # shared level of a block-arrow sub-batch (block_arrow.jl), its prior counted there
    inds = get_inds(batch_info)
    single = length(inds) == 1 ? first(inds) : 0
    if tctx !== nothing
        src = _PriorLevelDists(tctx.dists)
        return _re_free_prior_sum(dm, batch_info, θ_re, b, cache, anneal_sds, single, src)
    elseif single != 0
        # every counted level has that individual as representative, so one builder call
        # serves them all; none when no level is counted
        own === nothing && _prior_counts_rep(batch_info, single) &&
            return _re_free_prior_sum(
            dm, batch_info, θ_re, b, cache, anneal_sds, single,
            _PriorOwnDists(_own_re_dists(dm, single, θ_re, cache))
        )
        return _re_free_prior_sum(dm, batch_info, θ_re, b, cache, anneal_sds, single, _PriorOwnDists(own))
    elseif _shared_re_dists_used(batch_info, θ_re)
        src = _PriorLevelDists(_batch_re_dists(dm, batch_info, θ_re, cache))
        return _re_free_prior_sum(dm, batch_info, θ_re, b, cache, anneal_sds, single, src)
    end
    return _re_free_prior_sum(dm, batch_info, θ_re, b, cache, anneal_sds, single, _PriorLevelDists(nothing))
end

_prior_counts_rep(batch_info::REBatchInfo, single::Int) = any(
    info -> any(li -> get_reps(info)[li] == single, eachindex(get_levels(get_re_map(info)))),
    get_re_info(batch_info)
)

function _re_free_prior_sum(
        dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray, b, cache::_LLCache,
        anneal_sds::NamedTuple, single::Int, src
    )
    T_ll = promote_type(eltype(θ_re), eltype(b))
    ll = zero(T_ll)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(re_cache)
    has_anneal = !isempty(anneal_sds)
    for (ri, re) in enumerate(re_names)
        info = get_re_info(batch_info)[ri]
        isempty(get_levels(get_re_map(info))) && continue
        for (li, level_id) in enumerate(get_levels(get_re_map(info)))
            rep_idx = get_reps(info)[li]
            single == 0 || rep_idx == single || continue
            dists = _prior_level_dists(src, dm, info, ri, li, θ_re, cache)
            # Branch on scalar-ness here instead of taking `_re_value_from_b`'s
            # Union{Nothing, scalar, view}: each branch hands a concretely typed value to
            # logpdf, which Enzyme's type analysis needs (EnzymeNoTypeError on MvNormal REs).
            idx = get_re_map(info).level_to_index[level_id]
            idx == 0 && continue
            r = get_ranges(info)[idx]
            lp = _is_chart(info) ?
                _re_chart_prior_lp(info.chart, dists, re, view(b, r), has_anneal, anneal_sds, T_ll) :
                get_is_scalar(info) ?
                _re_prior_lp(dists, re, b[first(r)], has_anneal, anneal_sds, T_ll) :
                _re_prior_lp(dists, re, view(b, r), has_anneal, anneal_sds, T_ll)
            isfinite(lp) || return T_ll(-Inf)
            ll += lp
        end
    end
    return ll
end

function _laplace_logf_batch_impl(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        b,
        const_cache::REConstantsCache,
        cache::_LLCache;
        anneal_sds::NamedTuple = NamedTuple(),
        tctx = nothing,
        const_prior::Bool = true
    )
    T_ll = promote_type(eltype(θ), eltype(b))
    θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) :
        tctx.θ_re
    # random-effects prior term (free levels)
    ll = _re_free_prior_logf(
        dm, batch_info, θ_re, b, cache;
        anneal_sds = anneal_sds, tctx = tctx
    )
    !isfinite(ll) && return T_ll(-Inf)
    # not in the single-individual parts of a block-arrow batch, which adds the term once itself
    _re_corr(dm) === nothing || length(get_inds(batch_info)) == 1 ||
        (ll += _corr_value(_corr_terms(dm, batch_info, θ_re, cache), b))
    # constant-RE prior term (`const_prior = false`: VEM adds it with its θ-only terms)
    if const_prior
        const_ll = _const_re_prior_logf(
            dm, batch_info, θ_re, const_cache, cache; anneal_sds = anneal_sds
        )
        !isfinite(const_ll) && return T_ll(-Inf)
        ll += const_ll
    end
    # likelihood term; pinned to T_ll: an `Any` sum here made Enzyme's type analysis fail (#527)
    _is_foce(cache) &&
        return convert(T_ll, ll + _rare(_foce_data_logf)(dm, batch_info, θ_re, b, const_cache, cache, tctx, T_ll)::T_ll)::T_ll
    for (k, i) in enumerate(get_inds(batch_info))
        η_ind = _build_eta_ind(dm, i, batch_info, b, const_cache, θ_re)
        lli = _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tctx_refree(tctx, k, i))
        !isfinite(lli) && return T_ll(-Inf)
        ll += convert(T_ll, lli)::T_ll
    end
    return convert(T_ll, ll)::T_ll
end

# RE-prior-only counterpart to _laplace_logf_batch.
# Evaluates log p(η | θ_re) for all free RE levels in the batch — no ODE, no observation
# likelihood.  Used by the Q2 M-step optimizer to update parameters that appear only in
# random-effect distribution expressions.
# The likelihood's numeric-error guard (`_loglikelihood_individual`) does not cover this: the
# RE prior is evaluated outside it, and an invertible-flow prior can legitimately fail on a bad
# proposal — `Bijectors.find_alpha` raises when its bracket degenerates. That is a point worth
# `-Inf` and rejecting, not an exception that kills the fit, which is what the SAEM/MCEM E-step
# has no handler for. Thin wrapper, as in `_loglikelihood_individual`, so the hot path is
# untouched.
function _re_logpdf_batch(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        b,
        const_cache::REConstantsCache,
        cache::_LLCache;
        anneal_sds::NamedTuple = NamedTuple(),
        tctx = nothing,
        own = nothing
    )
    try
        return __re_logpdf_batch(
            dm, batch_info, θ, b, const_cache, cache;
            anneal_sds = anneal_sds, tctx = tctx, own = own
        )
    catch err
        _is_numeric_error(err) || rethrow(err)
        if !Threads.atomic_cas!(_WARNED_NUMERIC_ERROR, false, true)
            @warn "A numeric error ($(nameof(typeof(err)))) was raised while evaluating " *
                "the random-effect prior; treating this point as -Inf. The error was: " *
                "$(_brief_error_message(err)). Warned once per fit."
        end
        return convert(promote_type(eltype(θ), eltype(b)), -Inf)
    end
end

function __re_logpdf_batch(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        b,
        const_cache::REConstantsCache,
        cache::_LLCache;
        anneal_sds::NamedTuple = NamedTuple(),
        tctx = nothing,
        own = nothing
    )
    T_ll = promote_type(eltype(θ), eltype(b))
    θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) :
        tctx.θ_re
    ll = _re_free_prior_logf(
        dm, batch_info, θ_re, b, cache;
        anneal_sds = anneal_sds, tctx = tctx, own = own
    )
    !isfinite(ll) && return T_ll(-Inf)
    const_ll = _const_re_prior_logf(
        dm, batch_info, θ_re, const_cache, cache; anneal_sds = anneal_sds
    )
    !isfinite(const_ll) && return T_ll(-Inf)
    # Pin to `T_ll`: the prior terms box through the RE-distribution RGF (`Any`), and the
    # Q2 M-step optimizer differentiates this objective. AD-safe convert (see above).
    return convert(T_ll, ll + const_ll)::T_ll
end

# Returns only the RE prior log-density term for a batch (no observation likelihood).
# Used by build_centered_re_measure for the AGHQ logcorrection.
function _re_prior_logf_batch(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        b,
        const_cache::REConstantsCache,
        ll_cache::_LLCache;
        tctx = nothing,
        own = nothing
    )
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    return _re_free_prior_logf(dm, batch_info, θ_re, b, ll_cache; tctx = tctx, own = own)
end

# Builder output of individual `i` at θ_re.
_own_re_dists(dm::DataModel, i::Int, θ_re, cache::_LLCache) =
    create_random_effect_distribution(get_random(get_model(dm)))(
    θ_re, get_const_cov(get_individuals(dm)[i]), cache.model_funs, cache.helpers
)

# RE distributions for the prior terms of one evaluation at θ_re, built once:
# `(nothing, own)` for a single individual whose prior is all that is read (its prior
# reads only the levels it represents), else `(context, nothing)`.
function _prior_dists(
        dm::DataModel, batch_info::REBatchInfo, θ_re, cache::_LLCache; own_only::Bool = true
    )
    inds = get_inds(batch_info)
    own_only && length(inds) == 1 &&
        return (nothing, _own_re_dists(dm, only(inds), θ_re, cache))
    return (_LaplaceThetaCtx(θ_re, _batch_re_dists(dm, batch_info, θ_re, cache), nothing), nothing)
end

"""
    NewtonInner(; max_dim=32, maxiters=100, g_abstol=1e-8, alpha_min=1e-4,
                curvature=ExactHessianCurvature(), x_abstol=0.0,
                globalization=:linesearch)

Inner-EBE optimizer for [`Laplace`](@ref), [`FOCEI`](@ref) and [`GHQuadrature`](@ref)
(and the `ebe_optimizer` options): a damped Newton ascent on the batch log-joint, built
on the same AD gradient/Hessian the Laplace approximation already uses. Where `-H` is
not positive definite the step takes the absolute eigenvalues of `-H` in the coordinates
scaled by its diagonal, so it does not depend on the units of the random effects, and is
at most one unit long in those coordinates (block-arrow batches with more than `max_dim`
random effects: a diagonal shift of `-H`, which stays cheap for many of them).

It is the default inner optimizer of `Laplace` and `GHQuadrature`
(`NewtonInner(x_abstol = 1e-8)`); FOCEI defaults to its Gauss-Newton variant
(`curvature = FisherInformationCurvature(true)`). A stalled solve falls back to LBFGS
(see `alpha_min` below), as does a solve that reaches `maxiters` unconverged. Pass `inner_optimizer = OptimizationOptimJL.LBFGS(linesearch =
LineSearches.BackTracking(maxstep = 1.0))` for the previous default; a different optimizer
can reach a (numerically) different conditional mode on hard problems. Newton converges
quadratically from the warm starts the outer optimization provides and avoids the
per-solve `OptimizationProblem` setup overhead (in profiles of a GHQ fit on a 1-D RE model
the LBFGS inner solves with their backtracking line search were ~2/3 of the time).

- `max_dim`: batches with more than `max_dim` random-effect dimensions fall
  back to the default LBFGS path. For a batch solved through its block-arrow structure
  (see `batch_threading` in [`Laplace`](@ref)) the bound applies to the random effects of one
  individual instead.
- `maxiters`: maximum Newton iterations.
- `g_abstol`: gradient sup-norm convergence tolerance (matches the Optim.jl
  default of `1e-8`). The gradient has the inverse units of the random effects and is small
  far from the mode when their spread is a large number. The Newton decrement `g' (-H)^{-1} g`,
  which has no units, must therefore be at most `1e4 g_abstol^2 (1 + |log f|)` as well.
- `alpha_min`: smallest backtracking step before the solve is declared stalled
  (a stalled or failed Newton solve automatically falls back to the default
  LBFGS path from the best point found, so robustness is never worse than the
  default).
- `curvature`: the Hessian of the Newton step. `ExactHessianCurvature()` (default) is full
  second-order AD. `FisherInformationCurvature(true)` is the Gauss-Newton /
  expected-information Hessian from first-order AD only, which can be cheaper per step for ODE
  models. A matrix that is not negative definite is handled as described above.
- `x_abstol`: step convergence tolerance (as Optim.jl's `x_abstol`). The solve has
  converged when a step, accepted or backtracked, moves `b` by at most `x_abstol` in every
  coordinate and the Newton decrement is at most `1e-8 (1 + |log f|)`. With ODE solutions the gradient of the log-joint has a noise floor, where the
  backtracking cannot see a gain any more and the solve would otherwise stall at the mode.
  `0.0` (default) disables the test.
- `globalization`: `:linesearch` (default) is the damped Newton ascent with Armijo
  backtracking described above. `:trust_region` runs Optim.jl's `NewtonTrustRegion()` on
  `-log f` with the `curvature` Hessian, `Optim.Options(; x_abstol, g_abstol, iterations =
  maxiters)` (`alpha_min` unused; a solve Optim does not report converged falls back to
  LBFGS); gradient and Hessian at a point come from one pass, the
  value of a trial point from a plain evaluation. With
  `curvature = FisherInformationCurvature(true)` this is the Gauss-Newton trust-region
  inner solve of MEMOIR-style FOCEI codes.
"""
struct NewtonInner{C}
    max_dim::Int
    maxiters::Int
    g_abstol::Float64
    alpha_min::Float64
    curvature::C
    x_abstol::Float64
    globalization::Symbol
end

function NewtonInner(;
        max_dim::Int = 32, maxiters::Int = 100, g_abstol::Float64 = 1.0e-8,
        alpha_min::Float64 = 1.0e-4, curvature = ExactHessianCurvature(),
        x_abstol::Float64 = 0.0, globalization::Symbol = :linesearch
    )
    # Invalid limits used to be accepted and only misbehave inside the inner solver (#220).
    max_dim >= 0 ||
        error("NewtonInner: max_dim must be >= 0 (0 always uses the fallback path); got $(max_dim).")
    maxiters >= 1 || error("NewtonInner: maxiters must be >= 1; got $(maxiters).")
    (isfinite(g_abstol) && g_abstol > 0) ||
        error("NewtonInner: g_abstol must be finite and > 0; got $(g_abstol).")
    (isfinite(alpha_min) && alpha_min > 0) ||
        error("NewtonInner: alpha_min must be finite and > 0; got $(alpha_min).")
    curvature isa AbstractCurvature ||
        error("NewtonInner: curvature must be an AbstractCurvature; got $(repr(curvature)).")
    (isfinite(x_abstol) && x_abstol >= 0) ||
        error("NewtonInner: x_abstol must be finite and >= 0; got $(x_abstol).")
    globalization in (:linesearch, :trust_region) ||
        error("NewtonInner: globalization must be :linesearch or :trust_region; got $(repr(globalization)).")
    return NewtonInner(max_dim, maxiters, g_abstol, alpha_min, curvature, x_abstol, globalization)
end

# Minimal solution wrapper for the Newton path, duck-typed for the accessors
# `_laplace_sol_logf` / `_laplace_sol_grad_norm` and the `sol.u` reads in
# `_laplace_compute_bstar_batch!`.
struct _NewtonSol{U, H}
    u::U
    logf::Float64
    g_norm::Float64
    converged::Bool
    H::H   # exact ∇²_b log f at `u` when the solve computed it there, else `nothing`
end
_NewtonSol(u, logf, g_norm, converged) = _NewtonSol(u, logf, g_norm, converged, nothing)
const _InnerNewtonSol = Union{Nothing, _NewtonSol{Vector{Float64}, Nothing}, _NewtonSol{Vector{Float64}, Matrix{Float64}}}

# Newton direction Δ = M⁻¹ g, M = -H when that is positive definite. Otherwise the
# eigenvalues of -H are replaced by their absolute values in the coordinates scaled by
# |diag(-H)|, so the step does not depend on the units of the random effects: a shift λI in
# raw coordinates leaves no step along a direction of small curvature (#650). The step is
# at most one unit long in the scaled coordinates: a longer one along a direction of small
# or negative curvature can land on another stationary point (#678).
function _newton_direction(H::AbstractMatrix, g::AbstractVector)
    Hneg = Symmetric(-H)
    chol = _small_cholesky(Hneg)
    chol.info == 0 && return _small_ldiv(chol, g)
    all(isfinite, Hneg) || return nothing
    d = [(a = abs(Hneg[i, i]); a > 0 ? inv(sqrt(a)) : one(a)) for i in axes(Hneg, 1)]
    E = eigen(Symmetric(d .* Hneg .* d'))
    λ = abs.(E.values)
    λ .= max.(λ, 1.0e-6 * max(maximum(λ), floatmin(eltype(λ))))
    z = E.vectors * ((E.vectors' * (d .* g)) ./ λ)
    nz = norm(z)
    nz > 1 && (z ./= nz)
    return d .* z
end

# The gradient has the inverse units of the random effects: in large units it passes the
# tolerance `gtol` far from the mode. The Newton decrement g'Δ, twice the gain in log f that the
# step Δ promises, has no units and must be small as well. It fails only where the gradient test
# is too loose: at a posterior SD above about 100.
_newton_at_mode(gtol::Float64, g, Δ, fval) =
    Δ === nothing || !(dot(g, Δ) > 1.0e4 * gtol^2 * (1 + abs(fval)))

# A step of at most x_abstol ends the solve. In small units every step is that short, so the gain
# that Δ promises (`slope` = g'Δ, no units) must be at the noise level of log f as well.
_newton_small_step(newton::NewtonInner, step, slope, fval) =
    step <= newton.x_abstol && slope <= 1.0e-8 * (1 + abs(fval))

# No step along Δ raises log f. Where the gradient passes the tolerance all the same (large units),
# the L-BFGS fallback would stop at once: log f is noise there, or b is next to a support edge or a
# kink. The root of the decrement `slope` = g'Δ, which has no units, tells these apart as the
# gradient norm does in ordinary units.
_newton_stalled(newton::NewtonInner, b, fval::Float64, gn, slope) = gn <= newton.g_abstol ?
    _NewtonSol(b, fval, sqrt(slope), true) : _NewtonSol(b, fval, gn, false)

# Damped Newton ascent on b ↦ logf(b) at fixed (Float64) θ. Direction
# Δ from `_newton_direction`, Armijo backtracking on
# logf. Returns a `_NewtonSol`; `converged=false` signals the caller to fall
# back to the default quasi-Newton path.
function _newton_inner_solve(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ_val::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        ad_cache::LaplaceADCache,
        bi::Int,
        b0::Vector{Float64},
        newton::NewtonInner;
        tctx = nothing,
        f0_min::Union{Nothing, Float64} = nothing
    )
    # Exception-safe: a degenerate θ falls back to the per-call path inside the
    # logf wrapper (-Inf) instead of throwing out of the inner solve.
    tctx === nothing && (tctx = _safe_theta_ctx(dm, batch_info, θ_val, cache))
    f = _LaplaceLogfBatch(dm, batch_info, θ_val, const_cache, cache, tctx)
    newton.curvature isa ExactHessianCurvature &&
        return _newton_exact_solve(f, b0, newton; f0_min = f0_min, ad_cache = ad_cache, bi = bi)
    tctx = _newton_curvature_ctx(newton.curvature, tctx, dm, batch_info, const_cache, cache, b0)
    b = copy(b0)
    fval = f(b)
    isfinite(fval) || return _NewtonSol(b, -Inf, Inf, false)
    entry = ad_cache.grad_cfg[bi]
    if entry === nothing
        entry = _FDCfgStore()
        ad_cache.grad_cfg[bi] = entry
    end
    cfg = _get_fd_cfg!(entry::_FDCfgStore, f, b, () -> _logfb_grad_cfg(f, b))
    # `cfg` comes out of the untyped store: run the loop behind a function barrier so its
    # AD calls and the work on their results dispatch statically.
    return _fd(
        _newton_inner_loop, f, cfg, newton, dm, batch_info, θ_val, const_cache, cache, ad_cache, bi, b,
        fval, tctx
    )::_NewtonSol{Vector{Float64}}
end

function _newton_inner_loop(
        f::FF, cfg, newton::NewtonInner, dm, batch_info, θ_val, const_cache, cache,
        ad_cache, bi, b, fval, tctx
    ) where {FF}
    g = Vector{Float64}(undef, length(b))
    b_try = similar(b)
    for _ in 1:(newton.maxiters)
        H = _newton_grad_hess!(
            g, newton.curvature, f, cfg, dm, batch_info, θ_val, b, const_cache, cache, tctx
        )
        gn = maximum(abs, g)
        isfinite(gn) || return _NewtonSol(b, Float64(fval), Inf, false)
        H === nothing && (
            H = _build_hess_b(
                newton.curvature, dm, batch_info, θ_val, b, const_cache, cache, ad_cache, bi;
                ctx = "newton_inner", tctx = tctx
            )
        )
        Δ = _newton_direction(H, g)
        # H is the curvature at this b: returned for the log-determinant (see
        # `_laplace_store_mode_hess!`).
        gn <= newton.g_abstol && _newton_at_mode(newton.g_abstol, g, Δ, fval) &&
            return _NewtonSol(b, Float64(fval), gn, true, H)
        Δ === nothing && return _NewtonSol(b, Float64(fval), gn, false)
        slope = dot(g, Δ)
        (isfinite(slope) && slope > 0) || return _NewtonSol(b, Float64(fval), gn, false)
        α = 1.0
        accepted = false
        Δmax = maximum(abs, Δ)
        while α >= newton.alpha_min
            # step below the tolerance: b is at the mode up to x_abstol
            _newton_small_step(newton, α * Δmax, slope, fval) && return _NewtonSol(b, Float64(fval), gn, true, H)
            @. b_try = b + α * Δ
            f_try = f(b_try)
            if isfinite(f_try) && f_try >= fval + 1.0e-4 * α * slope
                b, b_try = b_try, b
                fval = f_try
                accepted = true
                break
            end
            α /= 2
        end
        accepted || return _newton_stalled(newton, b, Float64(fval), gn, slope)
    end
    _newton_grad_hess!(g, ExactHessianCurvature(), f, cfg, dm, batch_info, θ_val, b, const_cache, cache, tctx)
    gn = maximum(abs, g)
    return _NewtonSol(b, Float64(fval), isfinite(gn) ? gn : Inf, false)
end

# `_newton_inner_solve` with the exact Hessian: value, gradient and Hessian of log f come
# from ONE nested-dual pass (DiffResults) instead of a gradient pass plus a Hessian pass.
# The full step (α = 1) is evaluated with that pass too, so an accepted full step - the
# rule near the mode - already carries the derivatives for the next iteration, and a
# converged solve returns the Hessian at the mode (reused for the log-determinant).
# Same iterates, tests and fallback signal as the generic loop.
# `f0_min`: return `nothing` (no solve) unless log f(b0) is finite and > f0_min - lets the caller screen a
# start against an alternative with the first pass of the solve itself.
function _newton_exact_solve(
        f, b0::Vector{Float64}, newton::NewtonInner; f0_min::Union{Nothing, Float64} = nothing,
        ad_cache::Union{Nothing, LaplaceADCache} = nothing, bi::Int = 0
    )
    b = copy(b0)
    rc = ForwardDiff.DiffResults.HessianResult(b)
    # ForwardDiff picks the chunk, hence the type of `cfg`, from length(b) at runtime: run
    # the loop behind a function barrier so every hessian! call in it dispatches statically.
    return _fd(_newton_exact_loop, f, b, rc, _newton_exact_cfg!(ad_cache, bi, f, rc, b), newton, f0_min)::_InnerNewtonSol
end

# The exact-Newton HessianConfig (sized for a DiffResults buffer) of batch `bi`, cached in
# `ad_cache.hess_cfg[bi]` like the plain one of `_laplace_hessian_b`, under its own key
# `(Tuple{typeof(f)}, eltype(b))` (#529).
function _newton_exact_cfg!(ad_cache::LaplaceADCache, bi::Int, f, rc, b)
    key = (Tuple{typeof(f)}, eltype(b))
    entry = ad_cache.hess_cfg[bi]
    if entry === nothing
        entry = _FDHessCfgStore()
        ad_cache.hess_cfg[bi] = entry
    end
    for (k, c) in entry::_FDHessCfgStore
        k == key && return c
    end
    cfg = _logfb_hess_cfg(f, rc, b)
    push!(entry::_FDHessCfgStore, (key, cfg))
    return cfg
end
_newton_exact_cfg!(::Nothing, bi::Int, f, rc, b) = _logfb_hess_cfg(f, rc, b)

function _newton_exact_loop(
        f::FF, b::Vector{Float64}, rc, cfg::ForwardDiff.HessianConfig, newton::NewtonInner,
        f0_min::Union{Nothing, Float64}
    ) where {FF}
    b_try = similar(b)
    rt = ForwardDiff.DiffResults.HessianResult(b)
    rc = ForwardDiff.hessian!(rc, f, b, cfg, Val(false))
    fval = Float64(ForwardDiff.DiffResults.value(rc))
    f0_min === nothing || (isfinite(fval) && fval > f0_min) || return nothing
    isfinite(fval) || return _NewtonSol(b, -Inf, Inf, false)
    for _ in 1:(newton.maxiters)
        g = ForwardDiff.DiffResults.gradient(rc)
        H = ForwardDiff.DiffResults.hessian(rc)
        gn = maximum(abs, g)
        isfinite(gn) || return _NewtonSol(b, fval, Inf, false)
        Δ = _newton_direction(H, g)
        gn <= newton.g_abstol && _newton_at_mode(newton.g_abstol, g, Δ, fval) &&
            return _NewtonSol(b, fval, gn, true, copy(H))
        Δ === nothing && return _NewtonSol(b, fval, gn, false)
        slope = dot(g, Δ)
        (isfinite(slope) && slope > 0) || return _NewtonSol(b, fval, gn, false)
        α = 1.0
        accepted = false
        Δmax = maximum(abs, Δ)
        while α >= newton.alpha_min
            # step below the tolerance: b is at the mode up to x_abstol
            _newton_small_step(newton, α * Δmax, slope, fval) && return _NewtonSol(b, fval, gn, true, copy(H))
            @. b_try = b + α * Δ
            if α == 1.0
                rt = ForwardDiff.hessian!(rt, f, b_try, cfg, Val(false))
                f_try = Float64(ForwardDiff.DiffResults.value(rt))
            else
                f_try = f(b_try)
            end
            # A full step that lands where the gradient test passes is the mode even when
            # the sufficient-decrease test fails by solver noise in log f (else the step
            # would be halved down to x_abstol, one model solve per halving).
            if α == 1.0 && isfinite(f_try) && f_try >= fval - 1.0e-8 * (1 + abs(fval))
                g_try, H_try = ForwardDiff.DiffResults.gradient(rt), ForwardDiff.DiffResults.hessian(rt)
                gn_try = maximum(abs, g_try)
                gn_try <= newton.g_abstol &&
                    _newton_at_mode(newton.g_abstol, g_try, _newton_direction(H_try, g_try), f_try) &&
                    return _NewtonSol(b_try, f_try, gn_try, true, copy(H_try))
            end
            if isfinite(f_try) && f_try >= fval + 1.0e-4 * α * slope
                b, b_try = b_try, b
                if α == 1.0
                    rc, rt = rt, rc
                else
                    rc = ForwardDiff.hessian!(rc, f, b, cfg, Val(false))
                end
                fval = f_try
                accepted = true
                break
            end
            α /= 2
        end
        accepted || return _newton_stalled(newton, b, fval, gn, slope)
    end
    gn = maximum(abs, ForwardDiff.DiffResults.gradient(rc))
    return _NewtonSol(b, fval, isfinite(gn) ? gn : Inf, false)
end

# Trust-region variant (`globalization = :trust_region`): Optim.jl's NewtonTrustRegion on
# -log f. Optim asks for the value of a trial point alone and for gradient and Hessian of an
# accepted point; the last two share one pass (`_newton_grad_hess!`), cached per point.
# A non-converged or non-finite result signals the LBFGS fallback (#426).
# `structure`: a block-arrow batch, whose value and derivatives are taken per individual
# (on `pool`) and assembled into the dense trust-region model.
function _newton_tr_inner_solve(
        dm::DataModel, batch_info::REBatchInfo, θ_val::ComponentArray,
        const_cache::REConstantsCache, cache::_LLCache, ad_cache::LaplaceADCache,
        bi::Int, b0::Vector{Float64}, newton::NewtonInner; tctx = nothing,
        structure = nothing, pool = nothing
    )
    nb = length(b0)
    tctx === nothing && (tctx = _safe_theta_ctx(dm, batch_info, θ_val, cache))
    st = structure
    ctxs = st === nothing ? nothing :
        _ba_theta_ctxs(st, newton.curvature, dm, θ_val, const_cache, cache, pool, b0; pctx = tctx)
    f = _LaplaceLogfBatch(dm, batch_info, θ_val, const_cache, cache, tctx)
    b_v, f_v = fill(NaN, nb), Ref(NaN)                   # value cache
    b_d, g_d, H_d = fill(NaN, nb), zeros(nb), zeros(nb, nb)   # gradient/Hessian cache (log f)
    function value_at(b)
        b == b_v && return f_v[]
        f_v[] = st === nothing ? f(b) : _ba_logf(st, dm, θ_val, b, const_cache, cache, pool, ctxs)
        copyto!(b_v, b)
        return f_v[]
    end
    isfinite(value_at(b0)) || return _NewtonSol(copy(b0), -Inf, Inf, false)
    if st !== nothing
        function ba_derivs_at!(b)
            b == b_d && return nothing
            _, g, Hs = _ba_grad_hess(st, newton.curvature, dm, θ_val, b, const_cache, cache, pool, ctxs)
            copyto!(g_d, g)
            fill!(H_d, 0)
            for k in eachindex(Hs)
                @views H_d[st.maps[k], st.maps[k]] .+= Hs[k]
            end
            copyto!(b_d, b)
            return nothing
        end
        return _newton_tr_optimize(value_at, ba_derivs_at!, g_d, H_d, b0, newton)
    end
    tctx = _newton_curvature_ctx(newton.curvature, tctx, dm, batch_info, const_cache, cache, b0)
    entry = ad_cache.grad_cfg[bi]
    if entry === nothing
        entry = _FDCfgStore()
        ad_cache.grad_cfg[bi] = entry
    end
    cfg = _get_fd_cfg!(entry::_FDCfgStore, f, b0, () -> _logfb_grad_cfg(f, b0))
    function derivs_at!(b)
        b == b_d && return nothing
        H = _newton_grad_hess!(
            g_d, newton.curvature, f, cfg, dm, batch_info, θ_val, b, const_cache, cache, tctx
        )
        H === nothing && (
            H = _build_hess_b(
                newton.curvature, dm, batch_info, θ_val, b, const_cache, cache, ad_cache, bi;
                ctx = "newton_inner", tctx = tctx
            )
        )
        copyto!(H_d, H)
        copyto!(b_d, b)
        return nothing
    end
    return _newton_tr_optimize(value_at, derivs_at!, g_d, H_d, b0, newton)
end

# Optim's NewtonTrustRegion on -log f; `derivs_at!(b)` fills `g_d`/`H_d` (log f) at b.
function _newton_tr_optimize(value_at, derivs_at!, g_d, H_d, b0::Vector{Float64}, newton::NewtonInner)
    function fgh!(F, G, H, b)
        if G !== nothing || H !== nothing
            derivs_at!(b)
            G === nothing || (G .= .-g_d)
            H === nothing || (H .= .-H_d)
        end
        return F === nothing ? nothing : -value_at(b)
    end
    res = try
        Optim.optimize(
            Optim.NLSolversBase.only_fgh!(fgh!), copy(b0), Optim.NewtonTrustRegion(),
            Optim.Options(;
                x_abstol = newton.x_abstol, g_abstol = newton.g_abstol,
                iterations = newton.maxiters
            )
        )
    catch err
        _is_numeric_error(err) || err isa DomainError || err isa ArgumentError ||
            err isa LinearAlgebra.PosDefException || rethrow(err)
        return _NewtonSol(copy(b0), -Inf, Inf, false)
    end
    b = collect(Float64, Optim.minimizer(res))
    fval = -Optim.minimum(res)
    isfinite(fval) || return _NewtonSol(b, -Inf, Inf, false)
    derivs_at!(b)
    gn = maximum(abs, g_d)
    ok = Optim.converged(res) &&
        (gn > newton.g_abstol || _newton_at_mode(newton.g_abstol, g_d, _newton_direction(H_d, g_d), fval))
    return _NewtonSol(b, Float64(fval), isfinite(gn) ? gn : Inf, ok)
end

# Gradient of the Newton step into `g`. Returns the Hessian when the curvature yields it in
# the same pass (FisherInformationCurvature, focei.jl), else `nothing`: the caller builds it
# only if the gradient test does not stop the solve.
function _newton_grad_hess!(
        g, curvature, f, cfg, dm, batch_info, θ, b, const_cache, cache, tctx
    )
    ForwardDiff.gradient!(g, f, b, cfg, Val(false))
    return nothing
end

@inline _laplace_sol_logf(sol::_NewtonSol) = sol.logf
@inline _laplace_sol_grad_norm(sol::_NewtonSol) = sol.g_norm

function _laplace_solve_batch!(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        ad_cache::LaplaceADCache,
        bi::Int,
        b0;
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        optim_kwargs::NamedTuple = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        tctx = nothing,
        f0_min::Union{Nothing, Float64} = nothing,
        structure = nothing,
        pool = nothing
    )
    nb = get_n_b(batch_info)
    nb == 0 && return Float64[]
    θ_val = _laplace_floatize(θ)
    T = eltype(θ_val)
    b0_use = if b0 isa AbstractVector
        if length(b0) == nb && eltype(b0) === T
            b0
        else
            out = Vector{T}(undef, nb)
            @inbounds for i in 1:nb
                out[i] = b0[i]
            end
            out
        end
    else
        zeros(T, nb)
    end
    optimizer_use = optimizer
    pctx = structure === nothing ? nothing :
        tctx isa _LaplaceThetaCtx ? tctx : _safe_theta_ctx(dm, batch_info, θ_val, cache)
    if optimizer isa NewtonInner
        # block-arrow batch: `max_dim` bounds the sub-batch dimension
        fits = structure === nothing ? nb <= optimizer.max_dim :
            structure.max_dim <= optimizer.max_dim
        if fits && structure !== nothing && optimizer.globalization === :linesearch
            nsol = _ba_newton_solve(
                structure, dm, θ_val, const_cache, cache, pool, collect(Float64, b0_use),
                optimizer; f0_min = f0_min, pctx = pctx
            )
            nsol === nothing && return nothing
            nsol.converged && return nsol
            b0_use = nsol.u
        elseif fits
            args = (dm, batch_info, θ_val, const_cache, cache, ad_cache, bi, collect(Float64, b0_use), optimizer)
            kw = (;
                tctx = structure === nothing ? tctx : pctx,
                (structure === nothing ? (;) : (; structure = structure, pool = pool))...,
                (f0_min === nothing ? (;) : (; f0_min = f0_min))...,
            )
            nsol = optimizer.globalization === :trust_region ?
                Base.invokelatest(_newton_tr_inner_solve, args...; kw...)::_InnerNewtonSol :
                _newton_inner_solve(args...; kw...)
            nsol === nothing && return nothing   # start screened out (`f0_min`)
            nsol.converged && return nsol
            # Stalled/failed Newton: continue into the default quasi-Newton path
            # from the best point found, so the option is never less robust
            # than the default.
            b0_use = nsol.u
        end
        optimizer_use = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0))
    end
    # block-arrow batch: per-individual objective and derivatives, whatever `batch_threading`
    structure === nothing || return _newton_finish(
        _ba_optim_solve(
            structure, dm, θ_val, const_cache, cache, pool, collect(Float64, b0_use),
            optimizer_use, optim_kwargs, pctx
        ), optimizer, dm, batch_info, θ_val, const_cache, cache, ad_cache, bi, tctx, structure, pool
    )
    # The tag of the Newton path, so its compiled dual code is reused here
    adtype isa Optimization.AutoForwardDiff{nothing, Nothing} && eltype(θ_val) === Float64 &&
        (adtype = Optimization.AutoForwardDiff(; tag = ForwardDiff.Tag(_TagLogfB(), Float64)))
    # A Hessian-based optimizer needs a SecondOrder adtype; OptimizationBase otherwise
    # builds one itself and warns on every inner solve (#471).
    DI = Optimization.OptimizationBase.DifferentiationInterface
    if SciMLBase.requireshessian(optimizer_use) && !(adtype isa DI.SecondOrder)
        adtype = DI.SecondOrder(adtype, adtype)
    end
    hp = _hess_prototype(optimizer_use)
    opt_entry = ad_cache.optf[bi]
    if opt_entry === nothing || opt_entry[1] != (typeof(adtype), typeof(hp))
        f = _LaplaceLogfBatchParam(dm, batch_info, const_cache, cache)
        optf = OptimizationFunction(f, adtype; hess_prototype = hp)
        opt_entry = ((typeof(adtype), typeof(hp)), optf)
        ad_cache.optf[bi] = opt_entry
    end
    optf = opt_entry[2]
    p = tctx === nothing ? θ_val : (θ_val, tctx)
    prob = OptimizationProblem(optf, b0_use, p)
    sol = solve(prob, optimizer_use; optim_kwargs...)
    return _newton_finish(
        sol, optimizer, dm, batch_info, θ_val, const_cache, cache, ad_cache, bi, tctx, structure, pool
    )
end

# L-BFGS steps are capped in raw units and scale all random effects alike, so the search can stop
# far from the mode when units are large or one spread is much smaller than the others. Newton,
# whose steps do not depend on units, then finishes it (compiled only when used). The size of b
# says nothing about the units of effects centered at 0, so their prior spread is asked as well.
function _newton_finish(
        sol, optimizer, dm, batch_info, θ_val, const_cache, cache, ad_cache, bi, tctx, structure, pool
    )
    (optimizer isa NewtonInner && optimizer.globalization === :linesearch) && return sol
    (eltype(θ_val) !== Float64 || !all(isfinite, sol.u)) && return sol
    gn = _laplace_sol_grad_norm(sol)
    (
        gn * max(1.0, maximum(abs, sol.u)) > 1.0e-2 ||
            gn * _laplace_prior_spread(dm, batch_info, θ_val, cache, tctx) > 1.0e-2
    ) || return sol
    # the caller stores the returned Hessian as one of `optimizer.curvature`
    curvature = optimizer isa NewtonInner ? optimizer.curvature : ExactHessianCurvature()
    return Base.invokelatest(
        _laplace_solve_batch!, dm, batch_info, θ_val, const_cache, cache, ad_cache, bi, sol.u;
        optimizer = NewtonInner(; x_abstol = 1.0e-8, curvature = curvature), tctx = tctx,
        structure = structure, pool = pool
    )
end

@inline function _laplace_sol_logf(sol)
    hasproperty(sol, :objective) || return NaN
    f = -getproperty(sol, :objective)
    return f isa Real ? Float64(f) : NaN
end

@inline function _laplace_sol_grad_norm(sol)
    SciMLBase.successful_retcode(sol) || return Inf
    hasproperty(sol, :original) || return NaN
    raw = getproperty(sol, :original)
    hasproperty(raw, :g_residual) || return NaN
    gres = getproperty(raw, :g_residual)
    if gres isa Real
        g = abs(gres)
        return isfinite(g) ? Float64(g) : Inf
    elseif gres isa AbstractArray
        g = maximum(abs, gres)
        return isfinite(g) ? Float64(g) : Inf
    end
    return NaN
end

@inline function _laplace_store_bstar!(cache::_LaplaceCache, bi::Int, b)
    slot = cache.bstar_cache.b_star[bi]
    nb = length(b)
    if length(slot) == nb
        copyto!(slot, b)
    else
        cache.bstar_cache.b_star[bi] = collect(b)
    end
    cache.bstar_cache.has_bstar[bi] = true
    return cache.bstar_cache.b_star[bi]
end

# Calls `f` with the block-arrow structure of the batch as last argument, or with `nothing`.
# The call with a structure is dynamic: models without such batches do not compile it.
# `Vararg{Any, N}`: Julia does not specialize on forwarded arguments otherwise.
function _ba_split(
        f::F, cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, args::Vararg{Any, N}; kwargs...
    ) where {F, N}
    st = _ba_get(cache, bi, info)
    return st === nothing ? f(cache, bi, dm, info, args..., nothing; kwargs...) :
        Base.invokelatest(f, cache, bi, dm, info, args..., st; kwargs...)
end

_laplace_compute_bstar_batch!(args::Vararg{Any, N}; kwargs...) where {N} =
    _ba_split(_laplace_compute_bstar_batch_st!, args...; kwargs...)
function _laplace_compute_bstar_batch_st!(
        cache::_LaplaceCache,
        bi::Int,
        dm::DataModel,
        info::REBatchInfo,
        θ_val::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache::_LLCache,
        st;
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        optim_kwargs::NamedTuple = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        grad_tol = 1.0e-6,
        multistart = LaplaceMultistartOptions(0, 0, grad_tol, 5, :lhs),
        rng::AbstractRNG = _default_rng(),
        mcmc_candidates::Union{Nothing, AbstractMatrix} = nothing,
        pool = nothing,
        edge::Bool = false,
        warm_saddle_check::Symbol = :none,
        power = nothing,
        xtab = nothing
    )
    nb = get_n_b(info)
    if nb == 0
        b_slot = cache.bstar_cache.b_star[bi]
        if !isempty(b_slot)
            resize!(b_slot, 0)
        end
        cache.bstar_cache.has_bstar[bi] = true
        return nothing
    end
    # θ-only work (symmetrize + RE-distribution table) hoisted once per batch
    # per θ-evaluation — every logf/gradient/Hessian/solve below reuses it.
    tctx = try
        _build_theta_ctx(dm, info, θ_val, ll_cache; tab = xtab)
    catch err
        if _is_numeric_error(err)
            nothing   # degenerate θ: fall back to the per-call path (returns -Inf downstream)
        else
            rethrow(err)
        end
    end
    # density with a power at a support edge: expansion point instead of the mode (#609)
    power !== nothing && Base.invokelatest(
        _power_solve!,
        cache, bi, dm, info, θ_val, const_cache, ll_cache, st, pool, tctx, power, rng, multistart.k
    )::Bool && return nothing
    # block-arrow batch: per-individual values (on `pool`), whatever `batch_threading`
    ctxs = st === nothing ? nothing : _ba_sub_ctxs(st, dm, θ_val, tctx, ll_cache)
    logf(b) = st === nothing ?
        _laplace_logf_batch(dm, info, θ_val, b, const_cache, ll_cache; tctx = tctx) :
        _ba_logf(st, dm, θ_val, b, const_cache, ll_cache, pool, ctxs)
    ebounds = edge ? _edge_bounds(dm, info, tctx; pin = true) : nothing
    # the empirical Bayes estimates (not the objective) are also held at edges of infinite density
    hold(b) = edge && power === nothing ? _edge_hold_bounds(dm, info, tctx, ebounds, b) : ebounds
    edge && power === nothing && ebounds === nothing && Base.invokelatest(
        _power_joint_mode!,
        cache, bi, dm, info, θ_val, const_cache, ll_cache, st, pool, tctx, grad_tol
    )::Bool && return nothing
    ebounds !== nothing && Base.invokelatest(
        _edge_pin_warm!,
        cache, bi, dm, info, θ_val, const_cache, ll_cache, tctx, ebounds, grad_tol
    )::Bool && return nothing
    b0_default = _laplace_default_b0(dm, info, θ_val, const_cache, ll_cache; tctx = tctx)
    if _re_corr(dm) !== nothing &&
            (cache.warm !== nothing ? length(cache.warm[bi]) != nb : !cache.bstar_cache.has_bstar[bi])
        b_own = _corr_own_start(
            st, dm, θ_val, const_cache, ll_cache, b0_default, tctx;
            optimizer = optimizer, optim_kwargs = optim_kwargs, adtype = adtype
        )
        logf(b_own) > logf(b0_default) && (b0_default = b_own)
    end
    # the second search of `_recheck_improbable!` goes on from the mode of the first
    b_start = isempty(cache.others) ? b0_default : copy(cache.bstar_cache.b_star[bi])
    presolved = nothing   # inner solve already run from b_start (screened predictor start)
    f_start = NaN   # log f(b_start), NaN = not evaluated yet
    warm_start_usable = false
    b_warm = nothing   # the previous mode (or committed warm start) of this batch
    if cache.warm !== nothing
        # AcceptedWarmStarts: start from the warm start committed at the last accepted
        # outer iterate, so b* at θ does not depend on earlier trial points.
        w = cache.warm[bi]
        if length(w) == nb
            b_warm = w
            f_w = logf(w)
            if isfinite(f_w)
                b_start = copy(w)
                f_start = f_w
                warm_start_usable = true
            end
        end
    elseif cache.bstar_cache.has_bstar[bi]
        b_prev = cache.bstar_cache.b_star[bi]
        if length(b_prev) == nb
            b_warm = b_prev
            f_def = logf(b0_default)
            # First choice: the mode extrapolated along db*/dθ from the last gradient
            # evaluation; the previous mode when there is none or it does not beat the
            # default start.
            pred = _laplace_predict_bstar(cache.bstar_cache, bi, θ_val, nb, xtab, get_inds(info))
            if pred !== nothing && _newton_screens_start(optimizer, nb)
                # the exact Newton solve screens the start with its own first pass
                presolved = _laplace_try_solve(
                    dm, info, θ_val, const_cache, ll_cache, cache.ad_cache, bi, pred;
                    optimizer = optimizer, optim_kwargs = optim_kwargs, adtype = adtype,
                    tctx = tctx, f0_min = f_def, structure = st, pool = pool
                )
                f_pred = presolved === nothing ? -Inf : _laplace_sol_logf(presolved)
                isfinite(f_pred) || (presolved = nothing)
            else
                f_pred = pred === nothing ? -Inf :
                    logf(pred)
            end
            if isfinite(f_pred) && f_pred > f_def
                b_start = pred
                f_start = f_pred
                warm_start_usable = true
            else
                presolved = nothing
                f_prev = logf(b_prev)
                warm_start_usable = isfinite(f_prev)
                if f_prev > f_def
                    b_start = b_prev
                    f_start = f_prev
                else
                    f_start = f_def
                end
            end
        end
    end
    isnan(f_start) && (
        f_start = logf(b_start)
    )
    if !isfinite(f_start)
        best_f = -Inf
        best_b = b_start
        n_try = multistart.n > 0 ? multistart.n : 0
        b_tries = _laplace_sample_b0s(
            dm, info, θ_val, const_cache, ll_cache, rng,
            n_try, multistart.sampling; tctx = tctx
        )
        for b_try in b_tries
            f_try = logf(b_try)
            if f_try > best_f
                best_f = f_try
                best_b = b_try
            end
        end
        if isfinite(best_f)
            b_start = best_b
        end
    end
    b_best = b_start
    best_f = isfinite(f_start) ? f_start : -Inf
    g_best_norm = Inf   # the gradient at b_start is needed only when the solve fails (below)
    sol_best = presolved !== nothing ? presolved : _laplace_try_solve(
            dm, info, θ_val, const_cache, ll_cache, cache.ad_cache, bi, b_start;
            optimizer = optimizer, optim_kwargs = optim_kwargs, adtype = adtype, tctx = tctx,
            structure = st, pool = pool
        )
    H_best = nothing   # exact Hessian at b_best when the inner solve returned it
    if sol_best !== nothing
        b_best = sol_best.u
        H_best = _laplace_sol_hess(sol_best)
        best_f = _laplace_sol_logf(sol_best)
        if !isfinite(best_f)
            best_f = logf(b_best)
            isfinite(best_f) || (best_f = -Inf)
        end
        g_best_norm = _laplace_sol_grad_norm(sol_best)
        if !isfinite(g_best_norm)
            g_best, _ = _laplace_gradb_cached!(
                cache, bi, dm, info, θ_val, const_cache, ll_cache, b_best; tctx = tctx
            )
            g_best_norm = maximum(abs, g_best)
        end
        if !isfinite(g_best_norm)
            g_best_norm = Inf
        end
    else
        g0, _ = _laplace_gradb_cached!(
            cache, bi, dm, info, θ_val, const_cache, ll_cache, b_start; tctx = tctx
        )
        g0_norm = maximum(abs, g0)
        g_best_norm = isfinite(g0_norm) ? g0_norm : Inf
    end
    # mode on a support edge or at a kink of a random effect (laplace_edge.jl)
    pinned = _edge_kink_finish(
        cache, bi, dm, info, θ_val, const_cache, ll_cache, tctx, hold(b_best), b_best, best_f,
        g_best_norm, grad_tol
    )
    pinned_here = pinned !== nothing
    if pinned !== nothing
        b_best, best_f, g_best_norm, H_best = pinned.b, pinned.logf, pinned.g_norm, nothing
    end
    use_mcmc = mcmc_candidates !== nothing && size(mcmc_candidates, 2) > 0
    # The inner multistart fires on cold starts (no usable previous mode for this
    # batch), on failed/non-finite solves, or when MCMC candidates were explicitly
    # provided. With a finite warm start the LBFGS refinement tracks the
    # conditional mode as θ moves through the outer line search; prior-drawn
    # candidates were measured to consume the bulk of every ODE objective
    # evaluation without improving the result (the gradient tolerance often sits
    # at the ODE solver-noise floor). The thorough multistart still runs wherever
    # no warm start exists — the first outer evaluation, the final-EBE pass,
    # rescue passes, and `reestimate_ebes` (all of which build fresh b*-caches).
    multistart_allowed = use_mcmc || !warm_start_usable ||
        !isfinite(best_f) || !isfinite(g_best_norm)
    # A warm start can stay a stationary point after it stopped being the mode (log f even
    # in η): such a batch gets the saddle check below, but no multistart otherwise (#586).
    # `:stationary` (Laplace) checks every stationary warm solve; `:unmoved` (FOCEI/FOCE, whose
    # curvature cannot see the saddle) only one that returned the previous mode unchanged, as a
    # point held by symmetry does. Not every solve that stops at its start: the db*/dθ
    # extrapolated start is often already within tolerance (measured: +18 % fit time).
    warm_check = warm_saddle_check !== :none && !multistart_allowed && !pinned_here &&
        (warm_saddle_check === :stationary || (b_warm !== nothing && b_best == b_warm))
    ms_possible = (multistart_allowed || warm_check) && multistart.k > 0 &&
        (multistart.n > 0 || use_mcmc)
    # A stationary point with an indefinite -H (e.g. log f even in η at the prior mean) is a
    # saddle or minimum, not the mode: it must not stop the multistart.
    indefinite = ms_possible && g_best_norm <= multistart.grad_tol && isfinite(best_f) && (
        st === nothing ? _laplace_mode_indefinite(
                optimizer, H_best, dm, info, θ_val, b_best, const_cache, ll_cache,
                cache.ad_cache, bi, tctx
            ) :
            _ba_mode_indefinite(st, dm, θ_val, b_best, const_cache, ll_cache, pool, tctx, H_best)
    )
    stats = nothing   # summary only when a multistart ran: no return value on the hot path
    if ms_possible && ((multistart_allowed && g_best_norm > multistart.grad_tol) || indefinite)
        g_before, f_before, n_starts, rounds = g_best_norm, best_f, 0, 0
        n_mcmc_stored = use_mcmc ? size(mcmc_candidates, 2) : 0
        n = use_mcmc ? max(multistart.n, n_mcmc_stored) : multistart.n
        k = multistart.k
        max_rounds = use_mcmc ? 1 : max(1, multistart.max_rounds)
        min_gain = isempty(cache.others) ? 0.0 : 1.0e-3   # finding the improbable mode again is no gain
        for round in 1:max_rounds
            k = min(k, n)
            if use_mcmc
                mcmc_b0s = [mcmc_candidates[:, i] for i in 1:n_mcmc_stored]
                n_lhs = max(0, multistart.n - n_mcmc_stored)
                lhs_b0s = n_lhs > 0 ?
                    _laplace_sample_b0s(
                        dm, info, θ_val, const_cache, ll_cache, rng,
                        n_lhs, multistart.sampling; tctx = tctx
                    ) :
                    Vector{Vector{eltype(θ_val)}}()
                b0s = vcat(mcmc_b0s, lhs_b0s)
                n = length(b0s)
                k = min(k, n)
            else
                b0s = _laplace_sample_b0s(
                    dm, info, θ_val, const_cache, ll_cache,
                    rng, n, multistart.sampling; tctx = tctx
                )
                for (s, b) in enumerate(cache.others)
                    length(b) == nb && (b0s[s] = copy(b))
                end
            end
            n_starts += n
            rounds = round
            vals = Vector{Tuple{Float64, Vector{eltype(θ_val)}}}(undef, n)
            for s in 1:n
                b0 = b0s[s]
                f0 = logf(b0)
                isfinite(f0) || (f0 = -Inf)
                vals[s] = (f0, b0)
            end
            idxs = k < n ? partialsortperm(vals, 1:k; by = x -> x[1], rev = true) : (1:n)
            best_after = b_best
            best_after_f = best_f
            best_after_g_norm = g_best_norm
            best_after_H = H_best
            for s in idxs
                b0 = vals[s][2]
                sol_try = try
                    _laplace_solve_batch!(
                        dm, info, θ_val, const_cache, ll_cache, cache.ad_cache, bi, b0;
                        optimizer = optimizer,
                        optim_kwargs = optim_kwargs,
                        adtype = adtype,
                        tctx = tctx,
                        structure = st,
                        pool = pool
                    )
                catch err
                    if err isa DomainError || err isa ArgumentError ||
                            err isa ErrorException
                        nothing
                    else
                        rethrow(err)
                    end
                end
                sol_try === nothing && continue
                b_try = sol_try.u
                f_try = _laplace_sol_logf(sol_try)
                if !isfinite(f_try)
                    f_try = logf(b_try)
                end
                isfinite(f_try) || (f_try = -Inf)
                if f_try > best_after_f + min_gain
                    best_after = b_try
                    best_after_f = f_try
                    best_after_H = _laplace_sol_hess(sol_try)
                    g_try_norm = _laplace_sol_grad_norm(sol_try)
                    if !isfinite(g_try_norm)
                        g_try, _ = _laplace_gradb_cached!(
                            cache, bi, dm, info, θ_val, const_cache,
                            ll_cache, b_try; tctx = tctx
                        )
                        g_try_norm = maximum(abs, g_try)
                    end
                    best_after_g_norm = isfinite(g_try_norm) ? g_try_norm : Inf
                end
            end
            if best_after !== b_best
                pinned = _edge_kink_finish(
                    cache, bi, dm, info, θ_val, const_cache, ll_cache, tctx, hold(best_after),
                    best_after, best_after_f, best_after_g_norm, grad_tol
                )
                if pinned !== nothing
                    best_after, best_after_f = pinned.b, pinned.logf
                    best_after_g_norm, best_after_H = pinned.g_norm, nothing
                end
            end
            b_best = best_after
            best_f = best_after_f
            g_best_norm = best_after_g_norm
            H_best = best_after_H
            if g_best_norm <= multistart.grad_tol
                break
            end
            use_mcmc && break
            n *= 2
            k = min(k * 2, n)
        end
        stats = (;
            ran = true, g_before = Float64(_laplace_value(g_before)),
            g_after = Float64(_laplace_value(g_best_norm)),
            f_before = Float64(f_before), f_after = Float64(best_f), n_starts, rounds,
        )
    end
    _laplace_store_bstar!(cache, bi, b_best)
    _laplace_store_mode_hess!(
        cache.hess_cache, bi, b_best, H_best, best_f,
        optimizer isa NewtonInner ? optimizer.curvature : nothing
    )
    return stats
end

# Layout of the multistart summary returned by `_laplace_compute_bstar_batch!` (`nothing` when
# no multistart ran).
const _NO_MS_STATS = (;
    ran = false, g_before = NaN, g_after = NaN, f_before = NaN, f_after = NaN,
    n_starts = 0, rounds = 0,
)

# Running totals behind the `multistart_progress` bar. The bar is created at the first batch
# whose multistart ran, so evaluations without one print nothing.
mutable struct _MSProgressTally
    lock::ReentrantLock
    n_batches::Int
    total::Int
    n_ms::Int
    gain::Float64
    max_g::Float64
    last_bi::Int
    last::typeof(_NO_MS_STATS)
    grad_tol::Float64
    done::Int
    bar::Union{Nothing, ProgressMeter.Progress}
end
_MSProgressTally(n_batches, total, grad_tol) = _MSProgressTally(
    ReentrantLock(), n_batches, total, 0, 0.0, 0.0, 0, _NO_MS_STATS, Float64(grad_tol), 0, nothing
)

_ms_fmt(x) = string(round(x; sigdigits = 4))

function _ms_showvalues(t::_MSProgressTally)
    s = t.last
    return [
        ("batches multistarted", "$(t.n_ms) of $(t.n_batches)"),
        ("last batch", t.last_bi),
        ("grad norm before -> after", "$(_ms_fmt(s.g_before)) -> $(_ms_fmt(s.g_after)) (tol $(_ms_fmt(t.grad_tol)))"),
        ("log f before -> after", "$(_ms_fmt(s.f_before)) -> $(_ms_fmt(s.f_after))"),
        ("starts evaluated, rounds", "$(s.n_starts), $(s.rounds)"),
        ("total log f gain", _ms_fmt(t.gain)),
        ("max grad norm after", _ms_fmt(t.max_g)),
    ]
end

# Individuals of a batch for the EBE progress bars; batches without random effects count 0.
_progress_n_inds(info) = get_n_b(info) > 0 ? length(get_inds(info)) : 0

# `nbi`: individuals of batch `bi`; counted under the lock, so the 100% update comes last.
function _ms_progress_update!(t::_MSProgressTally, nbi, bi, stats)
    lock(t.lock) do
        before = t.done
        t.done += nbi
        if stats !== nothing
            t.n_ms += 1
            t.gain += stats.f_after - stats.f_before
            t.max_g = max(t.max_g, stats.g_after)
            t.last_bi = bi
            t.last = stats
            if t.bar === nothing
                # forced first print, so the final 100% line is printed too
                t.bar = ProgressMeter.Progress(t.total; desc = "EBE multistart", start = before)
                ProgressMeter.update!(t.bar, before; force = true, showvalues = _ms_showvalues(t))
            end
        end
        t.bar === nothing || ProgressMeter.update!(t.bar, t.done; showvalues = () -> _ms_showvalues(t))
    end
    return nothing
end

# `_laplace_solve_batch!` with the inner-solve failures of `_laplace_compute_bstar_batch!`
# mapped to `nothing`. Explicit arguments: a splatted `args...` tuple holding the DataModel
# was heap-allocated on every call (#529).
function _laplace_try_solve(
        dm::DataModel, info::REBatchInfo, θ_val::ComponentArray,
        const_cache::REConstantsCache, ll_cache::_LLCache, ad_cache::LaplaceADCache, bi::Int,
        b0; optimizer, optim_kwargs::NamedTuple, adtype, tctx,
        f0_min::Union{Nothing, Float64} = nothing, structure, pool
    )
    return try
        _laplace_solve_batch!(
            dm, info, θ_val, const_cache, ll_cache, ad_cache, bi, b0;
            optimizer = optimizer, optim_kwargs = optim_kwargs, adtype = adtype,
            tctx = tctx, f0_min = f0_min, structure = structure, pool = pool
        )
    catch err
        if err isa DomainError || err isa ArgumentError || err isa ErrorException
            nothing
        else
            rethrow(err)
        end
    end
end

# Whether the inner optimizer is the exact-Hessian line-search Newton solve (which can
# screen its start, `f0_min`) for this batch size.
@inline _newton_screens_start(opt, nb::Int) = opt isa NewtonInner &&
    opt.curvature isa ExactHessianCurvature && opt.globalization === :linesearch &&
    nb <= opt.max_dim

@inline _laplace_sol_hess(sol::_NewtonSol) = sol.H
@inline _laplace_sol_hess(sol) = nothing

# Which warm-started inner solves get the saddle check (#586): FOCEI's curvature is positive
# definite at a saddle, so only a solve that returned at its start pays for the exact Hessian.
_warm_saddle_mode(hmode) = hmode isa _ExactHess ? :stationary : :unmoved

# Is -∇²_b log f not positive definite at b? Reuses the Newton solve's Hessian when it is
# exact (FOCEI's Gauss-Newton curvature is PD by construction, so it cannot tell).
# Block-arrow batches: `_ba_mode_indefinite`.
function _laplace_mode_indefinite(
        optimizer, H, dm, info, θ_val, b, const_cache, ll_cache, ad_cache, bi, tctx
    )
    exact = optimizer isa NewtonInner && optimizer.curvature isa ExactHessianCurvature
    if !exact || H === nothing
        H = try
            _laplace_hessian_b(
                dm, info, θ_val, b, const_cache, ll_cache, ad_cache, bi;
                ctx = "mode_check", tctx = tctx
            )
        catch err
            _is_numeric_error(err) || rethrow(err)
            return false
        end
    end
    return !negH_definite_without_jitter(H)
end

# The b*-solve at a new θ invalidates the batch's log-determinant cache (keyed by b only)
# and, when the Newton solve returned its curvature at b*, seeds it with that matrix
# (`last_chol = nothing` marks such an entry: the factorization is still to be done).
# `curv` is the curvature that produced H (exact Hessian, or the Gauss-Newton /
# Fisher-information form of FOCEI); only a log-determinant of the same curvature may
# use the seed (see `_laplace_logdet_negH`), and only an exact one `_laplace_mode_hess`.
function _laplace_store_mode_hess!(hc::_LaplaceHessCache, bi::Int, b, H, logf, curv)
    if H === nothing || length(b) != size(H, 1) || !(H isa eltype(hc.last_H))
        hc.last_valid[bi] = false
        return nothing
    end
    b_last = hc.last_b[bi]
    length(b_last) == length(b) || resize!(b_last, length(b))
    copyto!(b_last, b)
    hc.last_H[bi] = H
    hc.last_chol[bi] = nothing
    hc.last_seed[bi] = curv
    hc.last_logdet[bi] = NaN
    hc.last_logf[bi] = isfinite(logf) ? logf : NaN
    hc.last_valid[bi] = true
    return nothing
end
_laplace_store_mode_hess!(::Nothing, bi::Int, b, H, logf, curv) = nothing

# Function barrier: `batch_infos` narrowed to its concrete element type, so the per-batch
# calls of the impls dispatch statically instead of boxing their arguments (#529). The
# block-arrow structures stay keyed by the caller's vector.
@inline _concrete_batch_infos(v::Vector{REBatchInfo}) = isempty(v) ? v : identity.(v)

function _laplace_get_bstar!(
        cache::_LaplaceCache, dm::DataModel, batch_infos::Vector{REBatchInfo},
        θ::ComponentArray, const_cache::REConstantsCache, ll_cache; kwargs...
    )
    _ba_structures!(cache, dm, batch_infos, const_cache)
    return _laplace_modes!(
        cache, dm, _concrete_batch_infos(batch_infos), θ, const_cache, ll_cache; kwargs...
    )
end

# The modes of all batches; cold searches that ended at an improbable mode are repeated.
function _laplace_modes!(cache::_LaplaceCache, dm::DataModel, infos, θ, const_cache, ll_cache; kwargs...)
    cold = cache.recheck ? findall(!, cache.bstar_cache.has_bstar) : Int[]
    _laplace_get_bstar_impl!(cache, dm, infos, θ, const_cache, ll_cache; kwargs...)
    isempty(cold) || _recheck_improbable!(cache, dm, infos, θ, const_cache, ll_cache, cold; kwargs...)
    return cache.bstar_cache.b_star
end

# A cold search can end at a second solution that fits the data as well as the mode, for example
# with the absorption and elimination rate of an individual exchanged. Only the prior tells the
# two apart: a mode is improbable when the drop of log p(b) from the center of the distribution
# has a probability below 0.1 for normal random effects.
# shortcut: judges the whole batch, so one level of a large batch is diluted; judge each level
# when crossed effects need it.
function _improbable_mode(dm::DataModel, info::REBatchInfo, θ, b, const_cache, llc)
    tctx = _safe_theta_ctx(dm, info, θ, llc)
    (isempty(b) || tctx === nothing) && return false
    lprior(x) = _re_prior_logf_batch(dm, info, θ, x, const_cache, llc; tctx = tctx)
    center = _laplace_default_b0(dm, info, θ, const_cache, llc; tctx = tctx)
    return 2 * (lprior(center) - lprior(b)) >
        Distributions.quantile(Distributions.Chisq(length(b)), 0.9)
end

# Repeats the searches of `cold` that ended at an improbable mode, with the multistart: up to half
# of its candidates are modes of other batches, the rest draws. The highest log f is kept.
# Searches with candidates from the caller had their multistart already.
function _recheck_improbable!(
        cache::_LaplaceCache, dm::DataModel, infos, θ, const_cache, ll_cache, cold;
        multistart = nothing, mcmc_candidates_by_batch = nothing, kwargs...
    )
    (multistart === nothing || min(multistart.n, multistart.k) < 1 || mcmc_candidates_by_batch !== nothing) &&
        return nothing
    has, modes = cache.bstar_cache.has_bstar, cache.bstar_cache.b_star
    llc = ll_cache isa AbstractVector ? first(ll_cache) : ll_cache
    θ_val = _laplace_floatize(θ)
    # `cache.power`: an expansion point instead of a mode (laplace_power.jl)
    again = filter(cold) do bi
        has[bi] && cache.power[bi] === nothing && _improbable_mode(dm, infos[bi], θ_val, modes[bi], const_cache, llc)
    end
    isempty(again) && return nothing
    cache.others = copy.(modes[1:cld(length(modes), max(1, multistart.n ÷ 2)):end])
    has[again] .= false
    cache.θ_cache = nothing
    # tolerance -1: the multistart runs although the search from the kept mode converges
    _laplace_get_bstar_impl!(
        cache, dm, infos, θ, const_cache, ll_cache; kwargs..., progress = false, active_batches = Set(again),
        multistart = LaplaceMultistartOptions(multistart.n, multistart.k, -one(multistart.grad_tol), 1, multistart.sampling)
    )
    empty!(cache.others)
    return nothing
end

function _laplace_get_bstar_impl!(
        cache::_LaplaceCache,
        dm::DataModel,
        batch_infos::AbstractVector{<:REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache;
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        optim_kwargs::NamedTuple = NamedTuple(),
        adtype = Optimization.AutoForwardDiff(),
        grad_tol = 1.0e-6,
        theta_tol = 0.0,
        multistart = LaplaceMultistartOptions(0, 0, grad_tol, 5, :lhs),
        rng::AbstractRNG = _default_rng(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        progress::Bool = false,
        progress_desc::AbstractString = "EBE",
        mcmc_candidates_by_batch::Union{Nothing, Vector} = nothing,
        active_batches::Union{Nothing, AbstractSet{Int}} = nothing,
        edge::Bool = cache.edge,
        warm_saddle_check::Symbol = :none,
        power = nothing
    )
    θ_vec = θ
    # modes are cached in place of expansion points, or the other way round
    if cache.power_mode !== power
        cache.power_mode = power
        cache.θ_cache = nothing
        fill!(cache.power, nothing)
        foreach(empty!, cache.bstar_cache.pred_θ)
    end
    # modes cached without the edge treatment are solved again
    if edge && !cache.edge
        cache.edge = true
        cache.θ_cache = nothing
    end
    if cache.θ_cache !== nothing && length(cache.θ_cache) == length(θ_vec)
        maxdiff = _maxabsdiff(θ_vec, cache.θ_cache)
        if isfinite(maxdiff) && maxdiff <= theta_tol
            return cache.bstar_cache.b_star
        end
    end
    if cache.grad_cache.last_valid !== nothing
        fill!(cache.grad_cache.last_valid, false)
    end
    total_inds = sum(
        _progress_n_inds(info)
            for (bi, info) in enumerate(batch_infos)
            if active_batches === nothing || bi ∈ active_batches;
        init = 0
    )
    p = ProgressMeter.Progress(
        total_inds; desc = progress_desc, enabled = progress && total_inds > 0
    )
    # single assignment: `tally` is captured by the threaded closure below
    tally = !progress && multistart.progress ? _MSProgressTally(
            count(
                bi -> get_n_b(batch_infos[bi]) > 0 &&
                (active_batches === nothing || bi ∈ active_batches), eachindex(batch_infos)
            ), total_inds, multistart.grad_tol
        ) : nothing
    θ_val = _laplace_floatize(θ)
    batch_rngs = _batch_label_rngs(rng, dm, batch_infos)
    xtab = _batches_refree_table(dm, batch_infos, θ_val, ll_cache, active_batches)
    use_threaded = serialization isa SciMLBase.EnsembleThreads ||
        ll_cache isa AbstractVector
    if use_threaded
        nthreads = Threads.maxthreadid()
        caches = _laplace_thread_caches(dm, ll_cache, nthreads, cache)
        ind_counter = Threads.Atomic{Int}(0)
        # Each task owns cache slot `c` for its whole life. Indexing by
        # `Threads.threadid()` is unsafe under task migration (the inner `solve(...)`
        # yields, so two tasks could share one slot and race on its mutable buffers).
        _laplace_foreach_batch(cache, length(batch_infos), caches) do bi, cache_c, pool
            active_batches !== nothing && !(bi ∈ active_batches) && return
            info = batch_infos[bi]
            stats = _laplace_compute_bstar_batch!(
                cache, bi, dm, info, θ_val, const_cache, cache_c;
                pool = pool,
                optimizer = optimizer,
                optim_kwargs = optim_kwargs,
                adtype = adtype,
                grad_tol = grad_tol,
                multistart = multistart,
                rng = batch_rngs[bi],
                mcmc_candidates = mcmc_candidates_by_batch === nothing ? nothing :
                    mcmc_candidates_by_batch[bi],
                edge = edge,
                warm_saddle_check = warm_saddle_check,
                power = power,
                xtab = xtab
            )
            n_ind = _progress_n_inds(info)
            new_count = Threads.atomic_add!(ind_counter, n_ind) + n_ind
            ProgressMeter.update!(p, new_count)
            tally === nothing || _ms_progress_update!(tally, n_ind, bi, stats)
        end
    else
        ll_cache_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
        ind_done = 0
        for (bi, info) in enumerate(batch_infos)
            active_batches !== nothing && !(bi ∈ active_batches) && continue
            stats = _laplace_compute_bstar_batch!(
                cache, bi, dm, info, θ_val, const_cache, ll_cache_local;
                optimizer = optimizer,
                optim_kwargs = optim_kwargs,
                adtype = adtype,
                grad_tol = grad_tol,
                multistart = multistart,
                rng = batch_rngs[bi],
                mcmc_candidates = mcmc_candidates_by_batch === nothing ? nothing :
                    mcmc_candidates_by_batch[bi],
                edge = edge,
                warm_saddle_check = warm_saddle_check,
                power = power,
                xtab = xtab
            )
            ind_done += _progress_n_inds(info)
            ProgressMeter.update!(p, ind_done)
            tally === nothing || _ms_progress_update!(tally, _progress_n_inds(info), bi, stats)
        end
    end
    ProgressMeter.finish!(p)
    tally === nothing || tally.bar === nothing ||
        ProgressMeter.finish!(tally.bar; showvalues = _ms_showvalues(tally))
    cache.θ_cache = copy(θ_val)   # also after a Dual θ: the stored modes belong to its value
    return cache.bstar_cache.b_star
end

function _laplace_hessian_b(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        b,
        const_cache::REConstantsCache,
        cache::_LLCache,
        ad_cache::Union{Nothing, LaplaceADCache},
        bi::Int;
        ctx::AbstractString = "",
        tctx = nothing
    )
    # The θ-context is used only when the caller passes one (from a call site
    # that amortizes it over many evaluations — the inner solve, the
    # objective/gradient batch terms, Q sample loops). Building one here
    # unconditionally was measured to cost more than it saves for the common
    # single-level batch, where the Hessian re-evaluates f only a couple of
    # times.
    f = _LaplaceLogfBatch(dm, batch_info, θ, const_cache, cache, tctx)
    H = Matrix{promote_type(eltype(θ), eltype(b))}(undef, length(b), length(b))
    cfg = nothing
    if ad_cache === nothing
        cfg = _logfb_hess_cfg(f, b)
    else
        entry = ad_cache.hess_cfg[bi]
        ftype = typeof(f)
        if entry === nothing
            cfg = _logfb_hess_cfg(f, b)
            ad_cache.hess_cfg[bi] = _FDHessCfgStore([((ftype, eltype(b)), cfg)])
        else
            entry = entry::_FDHessCfgStore
            found = false
            for (k, c) in entry
                if k == (ftype, eltype(b))
                    cfg = c
                    found = true
                    break
                end
            end
            if !found
                cfg = _logfb_hess_cfg(f, b)
                push!(entry, ((ftype, eltype(b)), cfg))
            end
        end
    end
    _fd(ForwardDiff.hessian!, H, f, b, cfg, Val(false))
    return H
end

# Pluggable curvature for the inner Hessian of the log-joint - the public method-developer
# seam. A curvature returns `H = ∇²_b log f` (typically negative-definite); the downstream
# `negH = -H` / Cholesky / trace-gradient machinery is identical for every curvature.
# `ExactHessianCurvature` is the full second-order AD Hessian (Laplace default);
# `FisherInformationCurvature` (focei.jl) plugs in the Gauss-Newton / expected-information
# Hessian. Add a new curvature by implementing `inner_curvature(::YourCurvature, …)`.
"""
    AbstractCurvature

Curvature seam for marginal-likelihood methods. A curvature supplies the inner Hessian
`H = ∇²_b log f(b)` used to assemble the Laplace/FOCEI marginal; everything else (the
empirical-Bayes solve, the log-determinant, the θ-gradient, threading) is shared.
`ExactHessianCurvature` is the Laplace default; `FisherInformationCurvature` is the FOCEI/FOCE
expected-information form. Define a new marginal method by subtyping this and implementing
`inner_curvature`, then delegating `fit_method` to `fit_laplace_family`.
"""
abstract type AbstractCurvature end
const _HessMode = AbstractCurvature

"""
    ExactHessianCurvature() <: AbstractCurvature

Curvature that uses the full second-order automatic-differentiation Hessian `H = ∇²_b log f` -
the exact Laplace approximation, and the default curvature. In a batch with a
`Distributions.Laplace` outcome the `Laplace` objective and the Laplace primitives use
`FisherInformationCurvature(true)` instead (see the Laplace documentation).
"""
struct ExactHessianCurvature <: AbstractCurvature end
const _ExactHess = ExactHessianCurvature

"""
    CurvatureWorkspace(; ad_cache=nothing, bi=1)

Opaque handle passed to `inner_curvature`, bundling the internal AD cache and the batch index.
It is kept off the public signature so the API does not commit to those caching
representations; a custom curvature forwards it unchanged when delegating to the built-in
`inner_curvature(ExactHessianCurvature(), …)`.
"""
struct CurvatureWorkspace{A}
    ad_cache::A
    bi::Int
end
CurvatureWorkspace(; ad_cache = nothing, bi::Int = 1) = CurvatureWorkspace(ad_cache, bi)

"""
    inner_curvature(curvature, dm, batch_info, θ, b, const_cache, cache, ws;
                    ctx="", tctx=nothing) -> Matrix

Return the inner Hessian `H = ∇²_b log f(b)` for one batch under `curvature` (negative-definite
near a mode; the posterior precision is `-H`). This is the single method a new
`AbstractCurvature` implements; `ExactHessianCurvature` and `FisherInformationCurvature` are the
reference implementations. `ws` is an opaque `CurvatureWorkspace`.
"""
@inline function inner_curvature(
        ::ExactHessianCurvature, dm::DataModel,
        batch_info::REBatchInfo, θ, b, const_cache::REConstantsCache, cache::_LLCache,
        ws::CurvatureWorkspace; ctx::AbstractString = "", tctx = nothing
    )
    return _laplace_hessian_b(
        dm, batch_info, θ, b, const_cache, cache,
        ws.ad_cache, ws.bi; ctx = ctx, tctx = tctx
    )
end

# Internal shim: the fit machinery calls `_build_hess_b(mode, …, ad_cache, bi)`; route it
# through the public `inner_curvature` seam so third-party curvatures are picked up too.
@inline _build_hess_b(
    mode::AbstractCurvature, dm::DataModel, batch_info::REBatchInfo, θ, b,
    const_cache::REConstantsCache, cache::_LLCache,
    ad_cache::Union{Nothing, LaplaceADCache}, bi::Int;
    ctx::AbstractString = "", tctx = nothing
) = inner_curvature(
    mode, dm, batch_info, θ, b, const_cache, cache,
    CurvatureWorkspace(ad_cache, bi); ctx = ctx, tctx = tctx
)

function _laplace_cholesky_negH(
        H::AbstractMatrix; jitter = 1.0e-6, max_tries = 6, growth = 10.0,
        adaptive = false, scale_factor = 0.0
    )
    Hneg = Symmetric(-H)
    # Un-jittered first. Any jitter surviving into the returned factor makes the
    # log-determinant a function of `jit` as well as of θ and b, while
    # `_laplace_grad_batch` differentiates logdet(-H + jit*I) as if `jit` were constant
    # and uses the same factor for db*/dθ, which needs the unregularised Hessian. With
    # the adaptive jitter (jit ≈ scale_factor·mean|diag(-H)|) that error is large enough
    # to break a gradient-based outer optimizer. Regularisation stays as a fallback for a
    # genuinely indefinite -H, where the alternative is no factor at all.
    chol = _small_cholesky(Hneg)
    chol.info == 0 && return (chol, zero(jitter))
    jit = jitter
    if adaptive
        scale = mean(abs.(diag(Hneg)))
        scale = isfinite(scale) ? scale : one(real(eltype(Hneg)))
        jit = max(jit, scale_factor * scale)
    end
    for _ in 1:max_tries
        chol = _small_cholesky(Hneg + jit * I)
        chol.info == 0 && return (chol, jit)
        jit *= growth
    end
    return (chol, jit)
end

"""
    negH_definite_without_jitter(H) -> Bool

Does `-H` factorize without the diagonal jitter `_laplace_cholesky_negH` adds to force a
Cholesky? Validity precondition for a Laplace/AGHQ marginal: when a direction carries no
curvature, the `-½·logdet(-H)` term measures the regularisation (posterior variance
`~1/jitter`) rather than the data, and inflates the marginal past its exact ceiling
`-n/2·log(2πσ²)`. An un-jittered Cholesky is exactly that question, and it is the same
criterion `remeasure.jl` already applies to the AGHQ scaling.

It replaced a relative eigenvalue test (`λmin > 1e-8·λmax`), which rejected *well-posed*
batches for being merely ill-conditioned: a single-observation individual at a large time
has `-H = xxᵀ/σ² + Ω⁻¹` with condition number `~t²`, entirely legitimate. Worse, the
rejection is a hard `-Inf`, so the outer optimizer climbed until the worst-conditioned
individual sat exactly on the threshold and then stalled ~1800 nats short of the optimum
(issue #157). Applied to primal values so the objective and its gradient agree on
admissibility.
"""
function negH_definite_without_jitter(H::AbstractMatrix)
    size(H, 1) == 0 && return true
    Hneg = -_scalar_value.(H)
    all(isfinite, Hneg) || return false
    return _small_cholesky(Symmetric(Hneg)).info == 0
end

function _laplace_logdet_negH(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        b,
        const_cache::REConstantsCache,
        cache::_LLCache,
        ad_cache::Union{Nothing, LaplaceADCache},
        bi::Int;
        jitter = 1.0e-6,
        max_tries = 6,
        growth = 10.0,
        adaptive = false,
        scale_factor = 0.0,
        ctx::AbstractString = "",
        hess_cache::Union{Nothing, _LaplaceHessCache} = nothing,
        use_cache::Bool = false,
        hmode::_HessMode = _ExactHess(),
        tctx = nothing
    )
    if get_n_b(batch_info) == 0
        T = eltype(θ)
        H = zeros(T, 0, 0)
        return (zero(T), H, nothing)
    end
    H_seed = nothing
    if use_cache && hess_cache !== nothing
        if hess_cache.last_valid[bi]
            b_last = hess_cache.last_b[bi]
            if length(b_last) == length(b)
                same = true
                @inbounds for i in eachindex(b_last)
                    if b_last[i] != b[i]
                        same = false
                        break
                    end
                end
                if same
                    hess_cache.last_chol[bi] === nothing ||
                        return (
                        hess_cache.last_logdet[bi],
                        hess_cache.last_H[bi], hess_cache.last_chol[bi],
                    )
                    # curvature left by the inner Newton solve at this b*, when it is
                    # the curvature of this log-determinant (`===`: same type and fields)
                    hess_cache.last_seed[bi] === hmode &&
                        eltype(hess_cache.last_H[bi]) === eltype(θ) &&
                        (H_seed = hess_cache.last_H[bi])
                end
            end
        end
    end
    H = H_seed !== nothing ? H_seed : _build_hess_b(
            hmode, dm, batch_info, θ, b, const_cache,
            cache, ad_cache, bi; ctx = ctx, tctx = tctx
        )
    infT = convert(eltype(H), Inf)
    # Inf here makes the marginal -Inf, so the optimizer backtracks out of a degenerate
    # region instead of climbing the jitter artifact.
    negH_definite_without_jitter(H) || return (infT, H, nothing)
    chol, _ = _laplace_cholesky_negH(
        H; jitter = jitter, max_tries = max_tries, growth = growth,
        adaptive = adaptive, scale_factor = scale_factor
    )
    chol === nothing && return (infT, H, nothing)
    chol.info == 0 || return (infT, H, chol)
    logdet = 2 * sum(log, diag(chol.U))
    if use_cache && hess_cache !== nothing
        b_last = hess_cache.last_b[bi]
        if length(b_last) != length(b)
            resize!(b_last, length(b))
        end
        copyto!(b_last, b)
        hess_cache.last_logdet[bi] = logdet
        hess_cache.last_H[bi] = H
        hess_cache.last_chol[bi] = chol
        H_seed === nothing && (hess_cache.last_logf[bi] = NaN)
        hess_cache.last_valid[bi] = true
    end
    return (logdet, H, chol)
end

function _laplace_grad_batch(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        b,
        const_cache::REConstantsCache,
        cache::_LLCache,
        ad_cache::Union{Nothing, LaplaceADCache},
        bi::Int;
        jitter = 1.0e-6,
        max_tries = 6,
        growth = 10.0,
        adaptive = false,
        scale_factor = 0.0,
        use_trace_logdet_grad::Bool = true,
        use_hutchinson::Bool = false,
        hutchinson_n::Int = 8,
        rng::AbstractRNG = _default_rng(),
        hmode::_HessMode = _ExactHess(),
        hess_cache::Union{Nothing, _LaplaceHessCache} = nothing,
        use_cache::Bool = false,
        bstar_cache::Union{Nothing, _LaplaceBStarCache} = nothing,
        kink = missing,
        outer_ad = nothing,
        rev_full::Bool = true,
        xtab = nothing,
        xsplit = nothing,
        hess_sink = Any[]
    )
    nb = get_n_b(batch_info)
    if nb == 0
        logf = _laplace_logf_batch(dm, batch_info, θ, b, const_cache, cache)
        grad = _fd(
            ForwardDiff.gradient, θv -> _laplace_logf_batch(dm, batch_info, θv, b, const_cache, cache), θ
        )
        grad = grad isa ComponentArray ? grad : ComponentArray(grad, getaxes(θ))
        isempty(hess_sink) || (
            hess_sink[bi] = (;
                hmode, st = nothing, b = Float64[], W = zeros(0, 0), λ = Float64[],
            )
        )
        return (logf = logf, logdet = 0.0, grad = grad)
    end
    # Dual θ: the Float64 caches hold no partials, and b* needs its θ-derivative
    use_cache = use_cache && !(eltype(θ) <: ForwardDiff.Dual)
    b = _laplace_lift_bstar(
        dm, batch_info, θ, b, const_cache, cache;
        jitter = jitter, max_tries = max_tries, growth = growth, adaptive = adaptive,
        scale_factor = scale_factor
    )

    # θ is the evaluation point (Float64 unless in an outer AD pass) for everything below except the
    # explicitly θ-differentiated closures (logf_θ, gθ!, fθ — those see dual θ
    # and rebuild their own context). For FOCEI with all-Gaussian REs the prior
    # Hessian Λ is constant in b, so it is computed once here and reused by the
    # b-paths (base logdet and the fb Jacobian); its ∂/∂b contribution is
    # exactly zero either way.
    tctx0 = try
        _build_theta_ctx(dm, batch_info, θ, cache; tab = xtab)
    catch err
        if _is_numeric_error(err)
            nothing
        else
            rethrow(err)
        end
    end
    tctx = if tctx0 !== nothing && hmode isa _FOCEIHess
        try
            _ctx_with_prior_hess(tctx0, dm, batch_info, const_cache, cache, b)
        catch err
            if _is_numeric_error(err)
                tctx0
            else
                rethrow(err)
            end
        end
    else
        tctx0
    end
    logf = _laplace_cached_logf(hess_cache, bi, b, use_cache)
    isnan(logf) &&
        (logf = _laplace_logf_batch(dm, batch_info, θ, b, const_cache, cache; tctx = tctx))
    logdet, H, chol = _laplace_logdet_negH(
        dm, batch_info, θ, b, const_cache, cache, ad_cache, bi;
        jitter = jitter, max_tries = max_tries, growth = growth,
        adaptive = adaptive, scale_factor = scale_factor, ctx = "logdet", hmode = hmode, tctx = tctx,
        hess_cache = hess_cache, use_cache = use_cache
    )
    infT = convert(eltype(θ), Inf)
    logdet == Inf && return (
        logf = -Inf, logdet = infT, grad = ComponentArray(zeros(length(θ)), getaxes(θ)),
    )

    axs = getaxes(θ)
    θ_vec = θ
    nθ = length(θ_vec)
    nb = length(b)
    buf = ad_cache === nothing ?
        _LaplaceGradBuffers(
            Vector{eltype(θ_vec)}(undef, nθ),
            Matrix{eltype(θ_vec)}(undef, nb, nθ),
            Vector{eltype(θ_vec)}(undef, nθ),
            Vector{eltype(θ_vec)}(undef, nb),
            use_trace_logdet_grad ? Matrix{eltype(θ_vec)}(undef, _ntri(nb), nθ) :
            Matrix{eltype(θ_vec)}(undef, 0, 0),
            use_trace_logdet_grad ? Matrix{eltype(θ_vec)}(undef, _ntri(nb), nb) :
            Matrix{eltype(θ_vec)}(undef, 0, 0),
            nθ, nb,
            Vector{eltype(θ_vec)}(undef, nb),
            _FDCfgStore(), _FDCfgStore(), _FDCfgStore(), _FDCfgStore(),
            _FDCfgStore(), _FDCfgStore(), _FDCfgStore(), nothing, (Int[], Int[])
        ) :
        _get_grad_buffers!(ad_cache, bi, eltype(θ_vec), nθ, nb, use_trace_logdet_grad)
    # ODE solves need SciMLSensitivity under reverse mode, so DE models keep forward mode.
    if outer_ad !== nothing && eltype(θ_vec) === Float64 && use_trace_logdet_grad &&
            !use_hutchinson && !_is_foce(cache) && !_foce_of(hmode) &&
            get_model(dm).de.de === nothing
        kink === missing &&
            (kink = _kink_active_set(dm, batch_info, θ, b, const_cache, cache)[2])
        g = kink === nothing ? _laplace_grad_batch_rev(
                outer_ad, hmode, dm, batch_info, θ_vec, b, const_cache, cache, tctx, buf, chol;
                jitter, max_tries, growth, adaptive, scale_factor, full = rev_full
            ) : nothing
        if g !== nothing
            bstar_cache === nothing || empty!(bstar_cache.pred_θ[bi])
            return (logf = logf, logdet = logdet, grad = ComponentArray(g, axs))
        end
    end
    # g = ∂ logf / ∂b and the curvature H from one pass (`_onepass_logdet_derivatives`), so
    # Gθ with ∂H/∂θ, and the exact Hessian with ∂H/∂b, each take one nested AD pass, and
    # RE-only fixed effects no model solve. `nothing` (e.g. a third-party curvature): the
    # separate passes below.
    # chain-rule split (#406): the batch differentiated in its table values y instead of the
    # network weights; the y columns are appended to the θ columns and returned via the sink
    ysplit = nothing
    if xsplit !== nothing && eltype(θ_vec) === Float64 &&
            (hmode isa _ExactHess || (hmode isa _FOCEIHess && hmode.interaction && !_is_foce(cache))) &&
            use_trace_logdet_grad && !use_hutchinson && get_de(get_model(dm)) === nothing &&
            _tab_has_rf(xtab, θ_vec, get_inds(batch_info)) &&
            !any(i -> _needs_rowwise_random_effects(dm, i; obs_only = true), get_inds(batch_info))
        kink === missing &&
            (kink = _kink_active_set(dm, batch_info, θ, b, const_cache, cache)[2])
        # fixed ratio from the measured crossover (ForwardDiff pullback: Laplace ~16, FOCEI ~6
        # weights per output, Dense nets); a per-curvature cost model if this misjudges other networks
        kink === nothing && _xsplit_pays(xsplit, get_inds(batch_info)) && (
            ysplit = (;
                w = xsplit.w, y = _xpack_batch(xsplit.tab, get_inds(batch_info)),
                ctx = _XSplitCtx(dm, batch_info, cache, xsplit.tab),
            )
        )
    end
    # networks inside the ODE: their weights through one augmented solve (laplace_netode.jl)
    fast = nothing
    if ysplit === nothing && isempty(hess_sink) && eltype(θ_vec) === Float64 && eltype(b) === Float64 &&
            use_trace_logdet_grad && !use_hutchinson && get_de(get_model(dm)) !== nothing &&
            (hmode isa _ExactHess || (hmode isa _FOCEIHess && hmode.interaction)) &&
            _ns_applies(cache, nb, hmode isa _ExactHess)
        kink === missing &&
            (kink = _kink_active_set(dm, batch_info, θ, b, const_cache, cache)[2])
        kink === nothing && (
            fast = _ns_onepass(
                hmode, dm, batch_info, θ_vec, b, const_cache, cache, _onepass_split!(buf, dm, θ_vec)
            )
        )
    end
    # DE models: tr(A⁻¹ ∂H) alone, A = U'U (nb = 1: nothing to save); the exact Hessian needs all
    # of ∂H, which the same compiled code gives for an empty U
    U = fast === nothing && hmode isa _ExactHess && nb > 1 && eltype(θ_vec) === Float64 && eltype(b) === Float64 &&
        get_de(get_model(dm)) !== nothing ?
        (isempty(hess_sink) ? Matrix{Float64}(chol.U) : zeros(0, 0)) : nothing
    fast = if fast !== nothing
        fast
    elseif !use_trace_logdet_grad || use_hutchinson
        nothing
    elseif U !== nothing
        _onepass_trace_derivatives(
            dm, batch_info, θ_vec, b, const_cache, cache, U, _onepass_split!(buf, dm, θ_vec)
        )
    else
        _onepass_logdet_derivatives(
            hmode, dm, batch_info, θ_vec, b, const_cache, cache, tctx;
            split = _onepass_split!(buf, dm, θ_vec), ysplit = ysplit
        )
    end
    # no one-pass derivatives (e.g. a family without a closed-form score): no split
    fast === nothing && (ysplit = nothing)
    # envelope term (from the one-pass θ derivatives when they carry it)
    grad_logf = if fast !== nothing && fast.grad_logf !== nothing
        fast.grad_logf
    else
        logf_θ = _LaplaceLogfTheta(dm, batch_info, b, const_cache, cache)
        cfg = _get_fd_cfg!(
            buf.grad_logf_cfg, logf_θ, θ_vec, () -> _logftheta_grad_cfg(logf_θ, θ_vec)
        )
        _fd(ForwardDiff.gradient!, buf.grad_logf, logf_θ, θ_vec, cfg, Val(false))
        buf.grad_logf
    end
    Gθ = if fast === nothing
        # g(b, θ) = ∂ logf / ∂b
        function gθ!(out, θv)
            fb = bv -> _laplace_logf_batch(dm, batch_info, θv, bv, const_cache, cache)
            cfg = _get_fd_cfg!(buf.gθ_grad_cfg, fb, b, () -> ForwardDiff.GradientConfig(fb, b))
            _fd(ForwardDiff.gradient!, out, fb, b, cfg)
            return out
        end
        cfg = _get_fd_cfg!(
            buf.Gθ_cfg, gθ!, θ_vec, () -> ForwardDiff.JacobianConfig(gθ!, buf.gradb_tmp, θ_vec)
        )
        _fd(ForwardDiff.jacobian!, buf.Gθ, gθ!, buf.gradb_tmp, θ_vec, cfg)
        buf.Gθ
    else
        fast.Gθ
    end

    # logdet(-H) gradients w.r.t θ and b (b fixed)
    if fast !== nothing && U !== nothing && !isempty(U)
        grad_logdet_θ = -vec(fast.Jθ)
        grad_logdet_b = -vec(fast.Jb)
    elseif fast !== nothing
        Ainv = _small_ldiv(chol, Matrix{eltype(H)}(I, nb, nb))
        weights = Vector{eltype(H)}(undef, _ntri(nb))
        _vech_weights!(weights, Ainv)
        grad_logdet_θ = -(fast.Jθ' * weights)
        grad_logdet_b = -(fast.Jb' * weights)
    elseif use_hutchinson
        n = nb
        Ainv = chol \ Matrix{eltype(H)}(I, n, n)
        ns = max(1, hutchinson_n)
        grad_logdet_θ = zeros(eltype(θ_vec), nθ)
        grad_logdet_b = zeros(eltype(θ_vec), nb)
        for s in 1:ns
            z = rand(rng, (-1, 1), n)
            Az = Ainv * z
            fθ = θv -> begin
                Hθ = _build_hess_b(
                    hmode, dm, batch_info, θv, b, const_cache,
                    cache, nothing, bi; ctx = "hutch_dH_dθ"
                )
                Hθ * Az
            end
            cfg = _get_fd_cfg!(
                buf.logdet_θ_cfg, fθ, θ_vec, () -> ForwardDiff.JacobianConfig(fθ, θ_vec)
            )
            Jθv = _fd(ForwardDiff.jacobian, fθ, θ_vec, cfg)
            grad_logdet_θ .+= -(Jθv' * z)
            fb = bv -> begin
                Hb = _build_hess_b(
                    hmode, dm, batch_info, θ, bv, const_cache, cache,
                    nothing, bi; ctx = "hutch_dH_db", tctx = tctx
                )
                Hb * Az
            end
            cfg = _get_fd_cfg!(
                buf.logdet_b_cfg, fb, b, () -> ForwardDiff.JacobianConfig(fb, b)
            )
            Jbv = _fd(ForwardDiff.jacobian, fb, b, cfg)
            grad_logdet_b .+= -(Jbv' * z)
        end
        grad_logdet_θ ./= ns
        grad_logdet_b ./= ns
    elseif use_trace_logdet_grad
        n = nb
        Ainv = chol \ Matrix{eltype(H)}(I, n, n)
        weights = Vector{eltype(H)}(undef, _ntri(n))
        _vech_weights!(weights, Ainv)
        fθ = θv -> begin
            Hθ = _build_hess_b(
                hmode, dm, batch_info, θv, b, const_cache,
                cache, nothing, bi; ctx = "trace_dH_dθ"
            )
            _vech(Hθ)
        end
        cfg = _get_fd_cfg!(
            buf.Jθ_cfg, fθ, θ_vec, () -> ForwardDiff.JacobianConfig(fθ, θ_vec)
        )
        _fd(ForwardDiff.jacobian!, buf.Jθ, fθ, θ_vec, cfg)
        grad_logdet_θ = -(buf.Jθ' * weights)

        fb = bv -> begin
            Hb = _build_hess_b(
                hmode, dm, batch_info, θ, bv, const_cache, cache,
                nothing, bi; ctx = "trace_dH_db", tctx = tctx
            )
            _vech(Hb)
        end
        cfg = _get_fd_cfg!(buf.Jb_cfg, fb, b, () -> ForwardDiff.JacobianConfig(fb, b))
        _fd(ForwardDiff.jacobian!, buf.Jb, fb, b, cfg)
        grad_logdet_b = -(buf.Jb' * weights)
    else
        logdet_θ = _LaplaceLogdetTheta(
            dm,
            batch_info,
            b,
            const_cache,
            cache,
            (;
                jitter = jitter, max_tries = max_tries, growth = growth,
                adaptive = adaptive, scale_factor = scale_factor,
            ),
            ad_cache, bi, hmode
        )
        cfg = _get_fd_cfg!(
            buf.logdet_θ_cfg, logdet_θ, θ_vec,
            () -> ForwardDiff.GradientConfig(logdet_θ, θ_vec)
        )
        _fd(ForwardDiff.gradient!, buf.grad_logdet_θ, logdet_θ, θ_vec, cfg)
        grad_logdet_θ = buf.grad_logdet_θ

        logdet_b = _LaplaceLogdetB(
            dm,
            batch_info,
            θ,
            const_cache,
            cache,
            (;
                jitter = jitter, max_tries = max_tries, growth = growth,
                adaptive = adaptive, scale_factor = scale_factor,
            ),
            ad_cache, bi, hmode, tctx
        )
        cfg = _get_fd_cfg!(
            buf.logdet_b_cfg, logdet_b, b, () -> ForwardDiff.GradientConfig(logdet_b, b)
        )
        _fd(ForwardDiff.gradient!, buf.grad_logdet_b, logdet_b, b, cfg)
        grad_logdet_b = buf.grad_logdet_b
    end

    # db*/dθ = (-H_exact)^{-1} ∂g/∂θ. The implicit function theorem differentiates the
    # stationarity condition ∇_b logf(b*, θ) = 0, which is a property of logf alone, so the
    # EXACT inner Hessian is required even when the logdet term uses a surrogate curvature.
    # FOCEI's Fisher information is within ~1% of the exact Hessian on pheno, but the
    # correction it feeds below is a difference of large nearly-cancelling terms, so that 1%
    # showed up as a 240% error in the outer gradient — enough to make a gradient-based outer
    # optimizer diverge while the derivative-free default was unaffected.
    # A mode pinned at kinks of log f (`kink`: a `_KinkSet`, `nothing` = none, `missing` =
    # detect here) is not stationary: mode derivative and envelope term of the active set.
    kink === missing &&
        (kink = _kink_active_set(dm, batch_info, θ, b, const_cache, cache)[2])
    ksens = kink === nothing ? nothing : _restate_sens(
            Base.invokelatest(_kink_sensitivity, dm, batch_info, θ, b, const_cache, cache, kink), eltype(θ)
        )
    if ksens !== nothing
        _laplace_store_predictor!(bstar_cache, bi, θ_vec, b, ksens.dbdθ)
        corr = vec(grad_logdet_b' * ksens.dbdθ)
        grad = ksens.grad_logf .- 0.5 .* (grad_logdet_θ .+ corr)
        return (logf = logf, logdet = logdet, grad = ComponentArray(grad, axs))
    end
    chol_b = chol
    if !(hmode isa _ExactHess)
        H_ex = fast !== nothing ? fast.Hex : try
                _laplace_hessian_b(
                    dm, batch_info, θ, b, const_cache, cache, ad_cache, bi;
                    ctx = "dbdtheta", tctx = tctx0
                )
        catch err
                _is_numeric_error(err) ? nothing : rethrow(err)
        end
        chol_b = _laplace_exact_factor(
            chol, H_ex; jitter, max_tries, growth, adaptive, scale_factor
        )
    end
    dbdθ = _small_ldiv(chol_b, Gθ)
    # split: the weight columns are zero, the predictor takes the table values instead
    ysplit === nothing ? _laplace_store_predictor!(bstar_cache, bi, θ_vec, b, dbdθ) :
        _laplace_store_predictor!(
            bstar_cache, bi, θ_vec, b, dbdθ[:, 1:nθ], !xsplit.dense ? nothing :
            (; ysplit.y, dbdy = Matrix{Float64}(dbdθ[:, (nθ + 1):end]), re = xsplit.tab.re !== nothing)
        )
    corr = vec(grad_logdet_b' * dbdθ)
    grad = grad_logf .- 0.5 .* (grad_logdet_θ .+ corr)
    # b is the mode only up to the step tolerance of the inner solve. When a random-effect SD is
    # not large against that tolerance, ∇_b log f(b) is not negligible: first-order term of
    # ∂θ log f at the exact mode b + (-H)⁻¹∇_b log f(b).
    g_b = fast === nothing ? buf.gradb_tmp : fast.g
    g_b === nothing || mul!(grad, dbdθ', g_b, true, true)
    if ysplit !== nothing
        xsplit.sink[bi] = grad[(nθ + 1):end]
        grad = grad[1:nθ]
    end
    isempty(hess_sink) || fast === nothing || (
        hess_sink[bi] = (;
            hmode, st = nothing, b = copy(b), W = Ainv, Hs = (Matrix{Float64}(H),), ds = (fast,),
            db = G -> chol_b \ G, λ = 0.5 .* (chol_b \ grad_logdet_b),
        )
    )
    return (logf = logf, logdet = logdet, grad = ComponentArray(grad, axs))
end

# θ-context of a split pass: the batch's table rebuilt from y (`_xunpack_tab`)
struct _XSplitCtx{D, I, C, T}
    dm::D
    info::I
    cache::C
    tab::T
end
(c::_XSplitCtx)(θv, yv) = _build_theta_ctx(
    c.dm, c.info, θv, c.cache; tab = _xunpack_tab(c.tab, get_inds(c.info), yv)
)

# `adtype` of Laplace/FOCEI: AutoEnzyme selects the reverse-mode outer gradient (#709), any
# other backend the forward-mode one.
_laplace_outer_ad(ad) = nothing
_laplace_outer_ad(ad::Optimization.AutoEnzyme) = ad

# Factor of -H_ex for the mode sensitivity when the log-det curvature is a surrogate:
# Cholesky if definite, else the saddle LU; `chol` when neither is usable.
function _laplace_exact_factor(chol, H_ex; jitter, max_tries, growth, adaptive, scale_factor)
    if H_ex !== nothing && negH_definite_without_jitter(H_ex)
        c, _ = _laplace_cholesky_negH(
            H_ex; jitter = jitter, max_tries = max_tries,
            growth = growth, adaptive = adaptive, scale_factor = scale_factor
        )
        (c === nothing || c.info != 0) || return c
    elseif H_ex !== nothing
        c = _laplace_saddle_lu(H_ex)
        c === nothing || return c
    end
    return chol
end

# Reverse-mode outer gradient (#709), the formula of `_laplace_grad_batch` with its θ
# Jacobians replaced by vector-Jacobian products:
#   grad = ∂θ log f - ½ (grad_logdet_θ + corr),  grad_logdet_θ = -Jθ' w,
#   corr = grad_logdet_b' (chol_b \ Gθ) = Gθ' u,  u = chol_b' \ grad_logdet_b.
# FOCEI: the θ[o] columns of Jθ and Gθ come from the forward one-pass derivatives over
# (θ[o], b); the θ[p] columns (prior-only fixed effects: the one-pass kernel takes them from
# the prior alone) and ∂θ log f from one reverse pass of `_laplace_rev_scalar`. Laplace
# (exact Hessian): the forward pass runs over b alone and all of θ comes from the reverse
# pass, with log f in place of the prior. Not for FOCEI: its H is not ∇²_b log f.
# `nothing`: use the forward path.
function _laplace_grad_batch_rev(
        ad, hmode, dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, tctx, buf, chol;
        jitter, max_tries, growth, adaptive, scale_factor, full::Bool = true
    )
    full = full && hmode isa _ExactHess
    o, p = full ? (Int[], collect(eachindex(θ))) : _onepass_split!(buf, dm, θ)
    fast = _onepass_logdet_derivatives(
        hmode, dm, info, θ, b, const_cache, cache, tctx; split = (o, p), prior_cols = false
    )
    fast === nothing && return nothing
    nb = length(b)
    C = chol.U \ Matrix{Float64}(I, nb, nb)   # A⁻¹ = C C'
    w = Vector{Float64}(undef, _ntri(nb))
    _vech_weights!(w, C * C')
    grad_logdet_b = -(fast.Jb' * w)
    chol_b = hmode isa _ExactHess ? chol : _laplace_exact_factor(
            chol, fast.Hex; jitter, max_tries, growth, adaptive, scale_factor
        )
    # the second term: inexact mode, as in `_laplace_grad_batch`
    u = chol_b' \ grad_logdet_b .- 2 .* (chol_b \ fast.g)
    lp = full ? _laplace_logf_batch : _re_prior_logf_batch
    g = _laplace_rev_gradient(ad, dm, info, θ, b, const_cache, cache, C, u, p, lp)
    full && return g
    return g .- 0.5 .* (fast.Gθ' * u .- fast.Jθ' * w)
end

# ∂θ of `_laplace_rev_scalar` with `ad` (DifferentiationInterface); the cache is the
# function's scratch state.
function _laplace_rev_gradient(ad, dm, info, θ, b, const_cache, cache, C, u, p, lp)
    DI = Optimization.OptimizationBase.DifferentiationInterface
    return DI.gradient(
        _laplace_rev_scalar, ad, Vector{Float64}(θ), DI.Constant(θ), DI.Constant(p),
        DI.Constant(dm), DI.Constant(info), DI.Constant(b), DI.Constant(const_cache),
        DI.Cache(cache), DI.Constant(C), DI.Constant(u), DI.Constant(lp)
    )
end

# log f(θ, b) + ½ tr(C'(∇²_b log p)C) - ½ uᵀ ∇_b log p, log p = `lp` (the batch RE prior, or
# log f itself) evaluated at θ with only the θ[p] entries taken from x, so that the prior
# rows reach θ[p] alone. One evaluation of `lp` per column of C, the u term in the mixed seed
# of the first. Single-partial duals: Enzyme cannot type the multi-partial nested duals of
# `ForwardDiff.hessian` (EnzymeNoTypeError).
function _laplace_rev_scalar(x, θ0, p, dm, info, b, const_cache, cache, C, u, lp::LP) where {LP}
    θ = ComponentArray(x, getaxes(θ0))
    full = lp === _laplace_logf_batch && !isempty(p)   # log f then comes with the first pass
    lf = full ? zero(eltype(x)) : _laplace_logf_batch(dm, info, θ, b, const_cache, cache)
    isempty(p) && return lf
    θp = _theta_with(θ0, p, x[p])
    nb = length(b)
    TI = ForwardDiff.Tag{_TagRevB, Float64}
    TO = ForwardDiff.Tag{_TagRevBB, ForwardDiff.Dual{TI, Float64, 1}}
    acc = zero(eltype(x))
    for k in 1:nb
        bh = [
            ForwardDiff.Dual{TO}(
                    ForwardDiff.Dual{TI}(b[l], C[l, k]),
                    ForwardDiff.Dual{TI}(C[l, k], k == 1 ? -u[l] : 0.0)
                ) for l in 1:nb
        ]
        y = lp(dm, info, θp, bh, const_cache, cache)
        full && k == 1 && (lf += ForwardDiff.value(ForwardDiff.value(y)))
        acc += ForwardDiff.partials(ForwardDiff.partials(y, 1), 1)
    end
    return lf + 0.5 * acc
end

# LU of -H, H the exact Hessian of log f at a stationary point where it is not negative
# definite (a saddle: FOCEI/FOCE inner solves can stop at one, their curvature is positive
# definite there). db*/dθ = (-H)⁻¹ ∂∇_b log f/∂θ needs H invertible only (#632), so no jitter.
# `nothing`: H singular up to rounding or not finite.
function _laplace_saddle_lu(H::AbstractMatrix)
    all(isfinite, H) || return nothing
    F = lu(-H; check = false)
    issuccess(F) || return nothing
    tol = 16 * size(H, 1) * eps(Float64) * maximum(abs ∘ _scalar_value, H)
    return all(j -> abs(_scalar_value(F.factors[j, j])) > tol, axes(H, 1)) ? F : nothing
end

# An outer ForwardDiff pass over the gradient (Dual θ) sees the mode b*, solved in Float64,
# as a constant. Give it the partials db*/dθ·dθ, with db*/dθ = (-H)⁻¹ ∂²log f/∂b∂θ (implicit
# function theorem, exact H as for the gradient's own correction): Δ = (-H)⁻¹ ∇_b log f(θ, b*)
# has value ≈ 0 and exactly these partials, so b* + (Δ - value(Δ)) keeps the value b*. Exact
# for the first derivative of the gradient; Dual-over-Dual gets no second-order mode term.
_laplace_lift_bstar(dm, info, θ, b, const_cache, cache; kwargs...) = b
function _laplace_lift_bstar(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray{<:ForwardDiff.Dual}, b,
        const_cache::REConstantsCache, cache::_LLCache; jitter, max_tries, growth,
        adaptive, scale_factor
    )
    bv = map(_laplace_value, b)
    ks = _kink_active_set(dm, info, θ, bv, const_cache, cache)[2]
    if ks !== nothing
        lifted = _kink_lift_bstar(dm, info, θ, bv, const_cache, cache, ks)
        lifted === nothing || return lifted
    end
    H = _laplace_hessian_b(dm, info, _laplace_floatize(θ), bv, const_cache, cache, nothing, 1)
    chol = if negH_definite_without_jitter(H)
        _laplace_cholesky_negH(
            H; jitter = jitter, max_tries = max_tries, growth = growth, adaptive = adaptive,
            scale_factor = scale_factor
        )[1]
    else
        _laplace_saddle_lu(H)
    end
    (chol === nothing || chol.info != 0) && return b
    f = _LaplaceLogfBatch(dm, info, θ, const_cache, cache)
    Δ = chol \ _logfb_gradient(f, bv)
    return bv .+ (Δ .- ForwardDiff.value.(Δ))
end

struct LaplaceInnerOptions{O, K, A, T}
    optimizer::O
    kwargs::K
    adtype::A
    grad_tol::T
end

struct LaplaceMultistartOptions{T}
    n::Int
    k::Int
    grad_tol::T
    max_rounds::Int
    sampling::Symbol
    progress::Bool
end
LaplaceMultistartOptions(n, k, grad_tol, max_rounds, sampling) =
    LaplaceMultistartOptions(n, k, grad_tol, max_rounds, sampling, false)

struct LaplaceHessianOptions{T}
    jitter::T
    max_tries::Int
    growth::T
    adaptive::Bool
    scale_factor::T
    use_trace_logdet_grad::Bool
    use_hutchinson::Bool
    hutchinson_n::Int
end

struct LaplaceCacheOptions{T}
    theta_tol::T

    # A negative tolerance makes every cache-reuse comparison fail, silently disabling
    # the EBE/Hessian cache instead of tightening it (#229).
    function LaplaceCacheOptions(theta_tol::T) where {T}
        (isfinite(theta_tol) && theta_tol >= 0) ||
            error("LaplaceCacheOptions: theta_tol must be a finite number ≥ 0. Got: $theta_tol")
        iszero(theta_tol) || Base.depwarn(
            "`theta_tol` is deprecated and will be removed in the next breaking release. " *
                "A positive value reuses objective and gradient values within the tolerance, " *
                "so the fit cannot resolve θ below it; use the default `theta_tol = 0.0`.",
            :Laplace
        )
        return new{T}(theta_tol)
    end
end

# A re-solve of the same mode gains up to about 1e-7 in log f on ODE models, so a gain counts
# as another mode only above this value, well over the inner-solve noise (#731).
const _MODE_GAIN_TOL = 1.0e-3
# Rise of the objective at an accepted iterate after which the outer solve starts again there.
# Inner-solve noise in the objective is up to 3e-5 on ODE models (#731).
const _MODE_RAISE_TOL = 1.0e-4
# Raises per batch after which its mode is kept; bounds the number of restarts (#731).
const _MAX_MODE_RAISES = 2

"""
    AcceptedWarmStarts(; multistart_every = nothing, n_draw = 25, n_local = 3,
                       d_min = 2.0, u_min = 1e-3, seed = 0,
                       initial_multistart = false, refresh = true)

Inner-mode strategy for [`Laplace`](@ref) and [`FOCEI`](@ref), passed as
`warm_starts = AcceptedWarmStarts(...)`.

The inner optimizations start from warm starts that change only at accepted outer
iterates. The first warm starts are the modes at the start point (solved from the default
start). Each time the outer optimizer accepts an iterate (each call of the Optimization.jl
callback), the modes at that iterate become the new warm starts. Trial points never change
them, so the objective at θ depends only on θ and the committed warm starts, not on which
trial points were evaluated before. The default (`warm_starts = nothing`) warm-starts from
the last evaluated θ.

`multistart_every = k` additionally runs an inner multistart at every k-th accepted
iterate (iteration count `state.iter`, `nothing` = never), per batch of random effects:
1. `n_draw` Latin-hypercube draws from the random-effect prior at θ, the uniform
   coordinates mapped to `[u_min, 1 - u_min]` and through the quantile of each
   coordinate's prior marginal (RNG seeded by `seed` and a stable hash of the ID labels of
   the batch's individuals, so a batch keeps its draws when individuals are reordered,
   renamed or added elsewhere in the data),
2. the inner objective at every draw,
3. greedy selection by objective of up to `n_local` draws whose distance to the warm start
   and to every draw taken so far, scaled by the prior standard deviations, exceeds `d_min`,
4. local inner optimizations from the taken draws; the best mode (the current one included)
   becomes the mode and the warm start.

`initial_multistart = true` also runs this multistart at the start point θ0, before the
first warm starts are committed. There the distances of step 3 are measured to the default
start of the inner optimization instead of to the mode.

A mode is replaced only if log f gains more than $(_MODE_GAIN_TOL); smaller gains come from
solving the same mode again.

The mode with the higher log f can have the larger objective term (-log f + 1/2 logdet(-H)),
so a replacement can raise the objective at the accepted iterate. The value the optimizer
holds there is then too low, and its line search would fail at every step length. What
happens depends on the optimizer:
- `InteriorPointBFGS.IPBFGS` ≥ 0.2 (not released yet): the callback returns `:refresh` after
  every replacement, and the optimizer re-evaluates value and gradient.
- Other optimizers: if the objective rose by more than $(_MODE_RAISE_TOL), the solve stops and
  a new one starts from that iterate with the new modes. Iterations, `maxiters`, `maxtime` and
  `multistart_every` count over all these solves, and a user callback sees `state.iter`
  continue (the iterate of the restart is passed to it twice). If the objective did not rise by
  that much, the run continues with the old value and gradient.

A batch whose mode was replaced in two such raises keeps its mode for the rest of the fit, so
an individual cannot switch between two modes at every multistart. Modes at which the
objective is not finite are not taken over.

`refresh = false` turns all of this off: no `:refresh`, no new solve and no limit per batch;
the optimizer always continues with the stale values, as MEMOIR's legacy fits did.

Requires an outer optimizer whose callback is called once per accepted iterate (Optim.jl
methods, `IPBFGS`), and no mini-batching ([`MiniBatch`](@ref) with `schedule = :all` only).
"""
struct AcceptedWarmStarts
    multistart_every::Union{Nothing, Int}
    n_draw::Int
    n_local::Int
    d_min::Float64
    u_min::Float64
    seed::Int
    initial_multistart::Bool
    refresh::Bool
end

function AcceptedWarmStarts(;
        multistart_every = nothing, n_draw::Integer = 25, n_local::Integer = 3,
        d_min::Real = 2.0, u_min::Real = 1.0e-3, seed::Integer = 0,
        initial_multistart::Bool = false, refresh::Bool = true
    )
    multistart_every === nothing ||
        (multistart_every isa Integer && !(multistart_every isa Bool) && multistart_every >= 1) ||
        error("AcceptedWarmStarts: multistart_every must be an integer ≥ 1 or nothing; got $(repr(multistart_every)).")
    n_draw >= 1 && n_local >= 1 ||
        error("AcceptedWarmStarts: n_draw and n_local must be ≥ 1.")
    0 < u_min < 0.5 || error("AcceptedWarmStarts: u_min must lie in (0, 0.5); got $(u_min).")
    d_min >= 0 || error("AcceptedWarmStarts: d_min must be ≥ 0; got $(d_min).")
    return AcceptedWarmStarts(
        multistart_every, n_draw, n_local, d_min, u_min, seed, initial_multistart, refresh
    )
end

@inline _default_inner_grad_tol(dm::DataModel) = get_de(get_model(dm)) === nothing ? 1.0e-8 :
    1.0e-2

@inline function _resolve_inner_options(inner::LaplaceInnerOptions, dm::DataModel)
    _check_enzyme_reverse_param_times(dm, inner.adtype)
    gt = inner.grad_tol
    if gt isa Symbol
        gt === :auto || error("inner_grad_tol must be numeric or :auto.")
        return LaplaceInnerOptions(
            inner.optimizer, inner.kwargs, inner.adtype, _default_inner_grad_tol(dm)
        )
    end
    return inner
end

@inline function _resolve_multistart_options(
        multistart::LaplaceMultistartOptions, inner::LaplaceInnerOptions
    )
    gt = multistart.grad_tol
    sampling = _resolve_multistart_sampling(multistart.sampling, "multistart_sampling")
    if gt isa Symbol
        gt === :auto || error("multistart_grad_tol must be numeric or :auto.")
        return LaplaceMultistartOptions(
            multistart.n, multistart.k, inner.grad_tol, multistart.max_rounds, sampling,
            multistart.progress
        )
    end
    return LaplaceMultistartOptions(
        multistart.n, multistart.k, gt, multistart.max_rounds, sampling, multistart.progress
    )
end

"""
    Laplace(; optimizer, optim_kwargs, adtype, inner_options, hessian_options,
              cache_options, multistart_options, inner_optimizer, inner_kwargs,
              inner_adtype, inner_grad_tol, multistart_n, multistart_k,
              multistart_grad_tol, multistart_max_rounds, multistart_sampling,
              multistart_progress, jitter, max_tries, jitter_growth, adaptive_jitter, jitter_scale,
              use_trace_logdet_grad, use_hutchinson, hutchinson_n, theta_tol,
              lb, ub, precondition, batch_threading, second_start) <: FittingMethod

Laplace approximation with Empirical Bayes Estimates (EBE) for random-effects models.
The outer optimizer maximizes the Laplace-approximated marginal likelihood over the
fixed effects, while the inner optimizer computes per-individual MAP estimates of the
random effects.

# Convergence flag
[`get_converged`](@ref) is `true` for a `Laplace` or [`FOCEI`](@ref) fit when both hold:

1. The outer optimizer stopped by one of its own convergence tests, or (Optim.jl optimizers)
   because its line search found no step that decreases the objective, also after a reset to
   the steepest-descent direction. A stop at `maxiters`, at a time or evaluation limit, or on
   a non-finite gradient is not convergence.
2. The post-fit checks at the estimate pass. The gradient is finite. With `f` the objective
   (the negative log-likelihood), no decrease of more than `1e-3 + 1e-8 |f|` is found along
   any coordinate of the optimizer scale (steps `1e-4` to `1e7`; skipped for more than 50
   free parameters) and, after a failed line search, along the negative gradient (largest
   coordinate step `1e-6` to `1`); with likelihood weights of mean below 1, `1e-3` is
   multiplied by that mean. The objective with the empirical Bayes modes solved afresh at the
   estimate agrees with the one the optimizer tracked, and no mode lies on a point where it
   splits, on a kink or on a support edge that the approximation does not handle. A check
   that fails is named in a warning.

The objective is computed through inner mode solves (and ODE solves), so it is determined
only up to their tolerances. Near an optimum a line search can therefore fail before a
gradient or objective tolerance of the optimizer is met; such a stop counts as convergence
only when the checks of item 2 find no further decrease.

If the empirical Bayes modes solved afresh at the estimate give a lower objective than the
modes the optimizer tracked, the optimizer is restarted from the estimate with the fresh
modes, at most 3 times. A restart is discarded when it ends at a higher objective or at an
estimate with a mode near a point where it splits (not with `warm_starts` or mini-batching).

The flag does not assess identifiability. Where the objective is flat along a combination of
parameters (for example two parameters that enter only through their product), an estimate
far out in that direction can be flagged as converged; [`compute_uq`](@ref) then reports a
Hessian that is not positive definite.

# Keyword Arguments
- `optimizer`: outer Optimization.jl optimizer. Defaults to
  `OptimizationOptimJL.LBFGS(m = 20, linesearch = LineSearches.BackTracking(maxstep = 1.0))`, which uses
  the analytic marginal gradient. A second-order optimizer, for example
  `OptimizationOptimJL.NewtonTrustRegion()`, also gets the exact Hessian of the marginal
  objective. For mini-batching wrap the method in [`MiniBatch`](@ref).

  **The `maxstep` cap is load-bearing, not decoration.** The gradient is exact, but its
  coordinates can span four orders of magnitude at a poorly scaled start - on `pheno_sd`, where
  `add_err` starts at 0.1 against data in the 5-50 range, the `add_err` coordinate is ~4e4
  against 6-49 for the rest. An uncapped unit first step overflows into the region where the
  marginal is not finite and the fit fails (`-2LL` 6038 against 973.44 with the cap). Keep the
  cap if you swap the line search. Two things that do *not* work: combining the cap with a
  shrunken `alphaguess`, and `alphaguess = InitialStatic(scaled = true)` on its own - the latter
  terminates after 6 iterations on `warfarin`, 378 `-2LL` units short.

  Measured against the previous `NLopt.LN_BOBYQA()` default across six published tutorial models
  x both methods (12 fits, AGHQ marginal `-2LL`, warm timings): **better or equal likelihood on
  11 of 12 cells, net 573 units better, and 1.8-5.9x faster on 11 of 12** (median 2.9x, total
  939 s -> 470 s). The gains concentrate on the hardest models - `warfarin` Laplace by 522 units,
  `mavoglurant` Laplace by 24, `nimo` by 9-20 - which is where a derivative-free search over many
  correlated coordinates struggles most. The one cell where the old default wins is `mavoglurant`
  FOCEI, by 7.9 units, and it is 3.6x slower there.

  `NLopt.LN_BOBYQA()` remains a reasonable fallback if a fit misbehaves, being derivative-free
  and needing no step control; it requires a stopping criterion, supplied by the default
  `maxiters`. `OptimizationOptimJL.NelderMead()` and `NLopt.LN_SBPLX()` are also available but
  neither is safe as a blanket choice: on the same benchmark NelderMead lost ~800 `-2LL` units on
  a 16-compartment PBPK model and diverged on a joint PK/PD fit, and SBPLX ran a
  proportional-error parameter away to a degenerate optimum on a myelosuppression model. Compare
  candidates with [`get_marginal_likelihood`](@ref), which is method-independent.
- `optim_kwargs = nothing`: keyword arguments for the outer `solve` call; `nothing` = `(; maxiters = 1000)`, plus `reltol = 1e-12` (stop after two successive iterations that change the objective by <= 1e-12 relative) for an Optim.jl optimizer, and `x_abstol = 1e-8` for `KrylovTrustRegion`.
- `adtype`: backend for the θ-derivatives of the analytic outer gradient. The default
  `AutoForwardDiff()` runs the model about (number of free parameters)/12 times per batch and
  gradient. `AutoEnzyme()` (requires `using Enzyme`) takes them in reverse mode instead: one
  reverse pass per batch for all fixed effects, plus a forward pass over the random effects,
  so a network in a random-effect mean or in `@formulas` no longer adds model evaluations.
  Where Enzyme cannot differentiate the observation model this way, the fixed effects that
  enter `@formulas` move to the forward pass (as in `FOCEI`) with one warning. Use it for large networks; it
  is slower for small models. It applies to Float64 gradients with the default trace log-determinant gradient
  (`use_hutchinson = false`); batches handled by the nested (block-arrow; not crossed designs
  whose shared random effects are more than half of the batch), kink, support-edge
  or mixture paths, FOCE (`interaction = false`), models with a differential equation, Wald
  Hessians and other backends use the forward-mode gradient. Enzyme cannot differentiate
  SimpleChains networks. The reverse passes run on one task, whatever `serialization` is,
  since concurrent Enzyme reverse passes can crash Julia 1.12 (#375). If Enzyme cannot
  differentiate the random-effects distributions, the fit warns once and uses the forward-mode
  gradient. A second-order outer optimizer uses the forward-mode gradient either way, because
  its Hessian needs the same derivatives.
- `inner_optimizer`: inner optimizer for computing EBE modes. Defaults to [`NewtonInner`](@ref)
  (damped Newton, falls back to LBFGS when a solve stalls). Give a user-supplied Optim.jl
  optimizer a bounded first step, e.g. `LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0))`:
  the default line search can try random-effect values far from the mode (and fail ODE solves).
  Where such an optimizer stops at a point that is not stationary, `NewtonInner` finishes the solve.
- `inner_kwargs::NamedTuple = NamedTuple()`: keyword arguments for the inner `solve` call.
- `inner_adtype`: AD backend for the inner optimizer. Defaults to `AutoForwardDiff()`.
  `inner_kwargs` and `inner_adtype` apply to Optimization.jl inner optimizers and to the LBFGS
  fallback of `NewtonInner`; `NewtonInner` itself uses its own `maxiters`, `g_abstol` and `x_abstol`.
- `inner_grad_tol`: EB-mode gradient threshold (`:auto`: `1e-8`, or `1e-2` for ODE models).
  It does not stop the inner solve (`NewtonInner` uses its own `g_abstol`/`x_abstol`); it
  is the default of `multistart_grad_tol` and the threshold of the post-fit EB gradient warning.
- `multistart_n::Int = 50`: number of random starts for the inner EBE multistart.
- `multistart_k::Int = 10`: number of best starts to refine in the inner multistart. The
  default is capped at the number of starts; an explicit value must be `<= multistart_n`.
- `multistart_grad_tol`: gradient tolerance for multistart refinement.
- `multistart_max_rounds::Int = 1`: maximum multistart refinement rounds.
- `multistart_sampling::Symbol = :lhs`: inner multistart sampling strategy (`:lhs` or `:random`).
- `multistart_progress::Bool = false`: show a progress bar over the individuals for each
  objective evaluation in which an inner EBE multistart can run (batches without a usable warm
  start, e.g. the first evaluation, and the multistarts of [`AcceptedWarmStarts`](@ref)). Below
  the bar: batches multistarted, gradient norm and `log f` of the last multistarted batch before
  and after its multistart, starts evaluated, rounds used, total `log f` gain and the largest
  gradient norm after a multistart. Does not change results. A `multistart_options` object, when
  given, overrides all `multistart_*` keywords.
- `jitter::Float64 = 1e-6`: diagonal jitter used to rescue a Cholesky of `-H` that fails
  without it. A positive-definite `-H` is always factorized untouched, so on a healthy
  problem none of the jitter keywords has any effect: a jitter that survived into the
  factor would bias `logdet(-H)` and make the analytic outer gradient inconsistent with
  the objective, since the gradient treats the jitter as constant. In the marginal objective
  a `-H` that is not positive definite without jitter scores the batch `-Inf` (#157); the
  jitter retry acts in the inner Newton steps and helper paths.
- `max_tries::Int = 6`: maximum attempts to regularize the Hessian.
- `jitter_growth::Float64 = 10.0`: multiplicative growth factor for jitter on each retry.
- `adaptive_jitter::Bool = true`: scale the rescue jitter by `mean|diag(-H)|` so it is
  unit-invariant. Only consulted when the un-jittered Cholesky has already failed.
- `jitter_scale::Float64 = 1e-6`: proportionality factor for the adaptive jitter.
- `use_trace_logdet_grad::Bool = true`: use trace estimator for log-determinant gradient.
- `use_hutchinson::Bool = false`: deprecated, to be removed in the next breaking release.
  Estimates the trace in the gradient of the log-determinant from `hutchinson_n` Rademacher
  probes; the value and the Cholesky factor stay exact. With ForwardDiff this is slower than
  the default for every `hutchinson_n` and makes the gradient stochastic.
- `hutchinson_n::Int = 8`: deprecated; number of Rademacher probes for `use_hutchinson`.
- `theta_tol::Float64 = 0.0`: deprecated, to be removed in the next breaking release.
  Tolerance (max abs change of θ) within which stored objective, gradient and mode values
  are reused. A positive value makes the fit unable to resolve θ below it, so it ends at a
  less accurate estimate. Part of the comparison is on natural-scale θ, so the effect depends
  on the units of the data. `0.0` is exact.
- `nan_recovery::Symbol = :backtrack`: handling of a NaN in the outer gradient at a point
  where the objective is finite (for example a derivative of `sqrt(x)` at `x = 0`, or an ODE
  solve that fails only with the derivatives of the gradient).
  `:backtrack` reports the point as infeasible with a zero gradient; an optimizer whose line
  search evaluates the objective only (the default) then stops there and the fit is marked as
  not converged. `:fd` replaces the gradient at that point by central differences of the
  objective (two objective evaluations per free parameter). `:nan` passes the NaN gradient to
  the optimizer.
- `warm_starts = nothing`: inner-mode warm-start strategy. `nothing` warm-starts from the
  modes of the last evaluated θ. [`AcceptedWarmStarts`](@ref) warm-starts from the modes of
  the last accepted outer iterate, optionally with a periodic prior-LHS inner multistart.
- `batch_threading::Bool = false`: thread over the individuals inside one random-effects
  batch. With nested random effects (e.g. subject-level REs inside experiment-level REs)
  all individuals sharing a level form one batch, and batches are otherwise the unit of
  threading. A batch with at least two individuals is always solved through its block-arrow
  structure where the shared random effects, or the random effects of each individual (as in
  crossed designs), make up at most half of its random-effect dimension: its log-joint, gradient and
  Hessian are assembled from per-individual terms (Schur complement on the shared random
  effects in the Newton step and the log-determinant). This holds for every
  `inner_optimizer`: `NewtonInner` (whose `max_dim` then bounds the random effects of one
  individual) and any other optimizer, which gets
  the assembled objective, gradient and Hessian, so `inner_adtype` is not used for such a
  batch. With this option the per-individual work runs on all threads. Only active with
  `serialization = EnsembleThreads()`. Results are bitwise identical to `false`.
- `lb`, `ub`: bounds on the transformed fixed-effect scale, or `nothing`.
- `precondition::Bool = true`: optimize the scaled offset `z` with
  `θ_transformed = θ0 + s .* z`, where `s` is 1 for every coordinate that already lives in
  log/logit space (`:log`, `:logit`, `:cholesky`, `:cholesky_sinh`, `:partial_correlation`, `:expm`, `:lie`, the diagonal-log,
  stick-breaking and log-rate coordinates, and any `:identity` parameter the model itself
  exponentiates, as `tcl` in `cl = exp(tcl + η)`) and `max(abs(θ0), 1)` for any other `:identity`
  coordinate, also for `tcl` in `cl = exp(η)` with `η ~ Normal(tcl, ω)`, so every coordinate gets
  a first step of at least 1. Without it the derivative-free optimizers size each coordinate's first step by that coordinate's own value, which
  freezes a coordinate that starts near zero (a `:log` parameter at 1, a Cholesky
  diagonal at 1 with a small off-diagonal). Set `false` to restore the raw behaviour.
  Note that with preconditioning on, the optimizer object behind [`get_raw`](@ref) works
  in `z`; the fitted parameters from [`get_params`](@ref) are on the usual scales.
- `second_start::Bool = false`: with `true`, a fit that ends with `converged = false` is repeated once from its
  start, moved at random by up to `log(5)` in every coordinate of the transformed scale (a factor
  of at most 5 for a `:log` parameter), and the fit with the lower objective is returned. The move is
  drawn from `rng`, so the result is reproducible. `get_notes(res).second_start` holds the
  start, objectives, convergence and iterations of both fits; it is absent where no second fit
  ran. Fits that converge are not changed. There is no second fit after `maxiters` or a time limit,
  for models with a network, soft tree, spline or normalizing flow, and inside
  [`Multistart`](@ref) and [`MiniBatch`](@ref).
"""
struct Laplace{O, K, A, IO, HO, CO, MS, L, U, US, WS} <: FittingMethod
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
    nan_recovery::Symbol   # :backtrack (default; NaN grad → infeasible point), :fd (finite-difference gradient fallback), or :nan (propagate NaN to the optimizer)
    update_schedule::US
    warm_starts::WS
    batch_threading::Bool
    second_start::Bool
end

# Invalid retry counts and jitter used to be accepted and deferred to the Hessian
# fallback path, where they only show up as a failed factorization (#220).
# Default outer `solve` keywords (Laplace, FOCEI, GHQuadrature: `base` plus the rule below).
# For an Optim.jl optimizer the fit also stops after two
# successive iterations that change the objective by <= 1e-12 relative (Optim's
# `f_reltol`, `successive_f_tol = 1`): the marginal is evaluated through inner mode solves
# and ODE solves whose own tolerances put a noise floor on it (with an ODE often above this
# tolerance), so iterations below it only chase that noise (measured: the last ~30% of an ODE
# fit moved the objective by < 1e-9). `KrylovTrustRegion` rejects the steps there, and after a rejected step
# it stops only for a trust region smaller than `x_abstol`.
function _outer_default_optim_kwargs(optimizer, base::NamedTuple)
    optimizer isa Optim.AbstractOptimizer || return base
    kw = merge(base, (; reltol = 1.0e-12))
    return optimizer isa Optim.KrylovTrustRegion ? merge(kw, (; x_abstol = 1.0e-8)) : kw
end

function _validate_laplace_hessian_options(h, label = "Laplace")
    h.max_tries >= 1 || error("$label: max_tries must be >= 1; got $(h.max_tries).")
    (isfinite(h.jitter) && h.jitter >= 0) ||
        error("$label: jitter must be finite and non-negative; got $(h.jitter).")
    (isfinite(h.growth) && h.growth > 1) ||
        error("$label: jitter_growth must be finite and > 1; got $(h.growth).")
    (isfinite(h.scale_factor) && h.scale_factor > 0) ||
        error("$label: jitter_scale must be finite and > 0; got $(h.scale_factor).")
    h.hutchinson_n >= 1 ||
        error("$label: hutchinson_n must be >= 1; got $(h.hutchinson_n).")
    _depwarn_hutchinson(h.use_hutchinson, h.hutchinson_n)
    return nothing
end

function _depwarn_hutchinson(use_hutchinson, hutchinson_n)
    (use_hutchinson || hutchinson_n != 8) || return nothing
    Base.depwarn(
        "`use_hutchinson` and `hutchinson_n` are deprecated and will be removed in the next " *
            "breaking release. With ForwardDiff the Hutchinson trace estimate is slower than " *
            "the exact default for every `hutchinson_n` and makes the gradient stochastic.",
        :Laplace
    )
    return nothing
end

# Jitter keywords of any real type (`jitter = 0`): the options struct takes one float type.
function _laplace_hessian_options(
        jitter, max_tries, growth, adaptive, scale_factor, use_trace, use_hutchinson, hutchinson_n
    )
    j, g, sf = float.(promote(jitter, growth, scale_factor))
    return LaplaceHessianOptions(
        j, max_tries, g, adaptive, sf, use_trace, use_hutchinson, hutchinson_n
    )
end

# Keyword checks shared by the Laplace and FOCEI constructors.
function _validate_laplace_keywords(
        label, inner_grad_tol, n, k, max_rounds, nan_recovery = :backtrack,
        multistart_grad_tol = :auto
    )
    (inner_grad_tol === :auto || (inner_grad_tol isa Real && isfinite(inner_grad_tol) && inner_grad_tol > 0)) ||
        throw(ArgumentError("$label: inner_grad_tol must be :auto or a finite number > 0; got $(repr(inner_grad_tol))."))
    (n isa Integer && n >= 0) ||
        throw(ArgumentError("$label: multistart_n must be an integer >= 0; got $(repr(n))."))
    # k === nothing: the default 10, which the inner multistart caps at the number of starts.
    (k === nothing || (k isa Integer && k >= 0)) ||
        throw(ArgumentError("$label: multistart_k must be an integer >= 0; got $(repr(k))."))
    # n = 0 switches the multistart off, whatever k is.
    (n == 0 || k === nothing || k <= n) ||
        throw(ArgumentError("$label: multistart_k must be <= multistart_n; got multistart_k = $k, multistart_n = $n."))
    (max_rounds isa Integer && max_rounds >= 1) ||
        throw(ArgumentError("$label: multistart_max_rounds must be an integer >= 1; got $(repr(max_rounds))."))
    (multistart_grad_tol === :auto || (multistart_grad_tol isa Real && isfinite(multistart_grad_tol) && multistart_grad_tol >= 0)) ||
        throw(ArgumentError("$label: multistart_grad_tol must be :auto or a finite number >= 0; got $(repr(multistart_grad_tol))."))
    (nan_recovery isa Union{Symbol, AbstractString} && _as_symbol(nan_recovery) in (:backtrack, :fd, :nan)) ||
        throw(ArgumentError("$label: nan_recovery must be :backtrack, :fd or :nan; got $(repr(nan_recovery))."))
    return nothing
end

_update_schedule(m::Laplace) = m.update_schedule

function Laplace(;
        optimizer = nothing,
        optim_kwargs = nothing,
        adtype = Optimization.AutoForwardDiff(),
        inner_options = nothing,
        hessian_options = nothing,
        cache_options = nothing,
        multistart_options = nothing,
        inner_optimizer = NewtonInner(x_abstol = 1.0e-8),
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
        use_trace_logdet_grad = true,
        use_hutchinson = false,
        hutchinson_n = 8,
        theta_tol = 0.0,
        lb = nothing,
        ub = nothing,
        ignore_model_bounds = false,
        precondition = true,
        nan_recovery = :backtrack,
        warm_starts::Union{Nothing, AcceptedWarmStarts} = nothing,
        batch_threading::Bool = false,
        second_start::Bool = false
    )
    optimizer = _resolve_outer_optimizer(optimizer)
    inner = inner_options === nothing ?
        LaplaceInnerOptions(
            inner_optimizer, _as_namedtuple(inner_kwargs), inner_adtype, inner_grad_tol
        ) : inner_options
    hess = hessian_options === nothing ?
        _laplace_hessian_options(
            jitter, max_tries, jitter_growth, adaptive_jitter, jitter_scale,
            use_trace_logdet_grad, use_hutchinson, hutchinson_n
        ) : hessian_options
    _validate_laplace_hessian_options(hess)
    _validate_laplace_keywords(
        "Laplace", inner_grad_tol, multistart_n, multistart_k, multistart_max_rounds, nan_recovery,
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
    return Laplace(
        optimizer, _optim_kwargs_nt("Laplace", optim_kwargs), _normalize_adtype(adtype), inner, hess, cache,
        ms, lb, ub, ignore_model_bounds, precondition, _as_symbol(nan_recovery),
        :all, warm_starts, batch_threading, second_start
    )
end

# FrequentistREResult is a StandardOptimizationResult{:frequentist_re} alias + constructor (see common.jl).

mutable struct _LaplaceObjCache{T, G}
    θ::Union{Nothing, AbstractVector{T}}
    obj::T
    grad::G
    has_grad::Bool
end

@inline function _laplace_obj_cache_set_obj!(cache::_LaplaceObjCache{T}, θ, obj) where {T}
    eltype(θ) === T || return nothing
    cache.θ = copy(θ)
    cache.obj = obj
    cache.has_grad = false
    return nothing
end

@inline function _laplace_obj_cache_set_obj_grad!(
        cache::_LaplaceObjCache{T}, θ, obj, grad
    ) where {T}
    eltype(θ) === T || return nothing
    cache.θ = copy(θ)
    cache.obj = obj
    cache.grad = grad
    cache.has_grad = true
    return nothing
end

@inline function _laplace_obj_cache_lookup(
        cache::_LaplaceObjCache{T}, θ, theta_tol
    ) where {T}
    eltype(θ) === T || return nothing
    cache.θ === nothing && return nothing
    cache.has_grad || return nothing
    maxdiff = _maxabsdiff(θ, cache.θ)
    if isfinite(maxdiff) && maxdiff <= theta_tol
        return (cache.obj, cache.grad)
    end
    return nothing
end

@inline function _laplace_obj_cache_lookup_obj(
        cache::_LaplaceObjCache{T}, θ, theta_tol
    ) where {T}
    eltype(θ) === T || return nothing
    cache.θ === nothing && return nothing
    maxdiff = _maxabsdiff(θ, cache.θ)
    if isfinite(maxdiff) && maxdiff <= theta_tol
        return cache.obj
    end
    return nothing
end

@inline function _laplace_thread_caches(dm::DataModel, ll_cache, nthreads::Int)
    if ll_cache isa Vector
        return ll_cache
    end
    caches = if ll_cache isa _LLCache
        build_ll_cache(
            dm;
            ode_args = ll_cache.ode_args,
            ode_kwargs = ll_cache.ode_kwargs,
            force_saveat = ll_cache.saveat_cache !== nothing,
            nthreads = nthreads, _twin = _twin_dm(ll_cache)
        )
    else
        build_ll_cache(dm; nthreads = nthreads)
    end
    caches = caches isa Vector ? caches : [deepcopy(caches) for _ in 1:nthreads]
    return _with_foce(caches, _is_foce(ll_cache))
end

# Memoized in the EBE cache, keyed by the DataModel, the source cache and the thread count.
# The thread caches hold only θ-independent data (vary rows, saveat, interpolants, event
# callbacks, problem templates) — the state the serial path already reuses across calls
# through its single `ll_cache`; every slot stays owned by one task at a time.
function _laplace_thread_caches(dm::DataModel, ll_cache, nthreads::Int, ebe::_LaplaceCache)
    ll_cache isa Vector && return ll_cache
    tc = ebe.thread_caches
    if tc !== nothing && tc[1] === dm && tc[2] === ll_cache && length(tc[3]) == nthreads
        return tc[3]
    end
    caches = _laplace_thread_caches(dm, ll_cache, nthreads)
    ebe.thread_caches = (dm, ll_cache, caches)
    return caches
end

# Curvature of one batch term (#628). The exact Hessian of a `Distributions.Laplace` outcome at
# a mode on a kink is one-sided, on the side that rounding picks, so such a batch takes the
# Fisher information (FOCEI) where every outcome family has one.
_batch_hmode(hmode::_HessMode, dm, info, θ, b, const_cache, cache) = hmode
function _batch_hmode(hmode::_ExactHess, dm, info, θ, b, const_cache, cache)
    fisher = get_n_b(info) > 0 && _nonsmooth_class(dm, info, θ, b, const_cache, cache) == 1
    return fisher ? _FOCEIHess(true) : hmode
end

# One batch term of the objective and gradient: the block-arrow path (block_arrow.jl) for a
# structured batch at a Float64 θ with the one-pass trace gradient, the dense one otherwise.
function _laplace_grad_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ebe_cache::_LaplaceCache, bi::Int,
        pool; hessian::LaplaceHessianOptions, rng::AbstractRNG, hmode::_HessMode,
        use_cache::Bool, outer_ad = nothing, xtab = nothing, xsplit = nothing, hess_sink = Any[]
    )
    # one individual with scalar Normal effects: fixed-size arrays (laplace_static.jl)
    if ebe_cache.static !== nothing && use_cache && hmode isa _ExactHess && eltype(θ) === Float64 &&
            outer_ad === nothing && xsplit === nothing && isempty(hess_sink) &&
            hessian.use_trace_logdet_grad && !hessian.use_hutchinson
        r = _st_grad_term(ebe_cache.static[3], dm, info, θ, b, cache, ebe_cache, bi)
        r === nothing || return _restate_grad(r, θ)
    end
    # another curvature than the method's is rare: compiled only where it occurs
    h = _batch_hmode(hmode, dm, info, θ, b, const_cache, cache)
    h === hmode || return _restate_grad(
        Base.invokelatest(
            _laplace_grad_term, dm, info, θ, b, const_cache, cache, ebe_cache, bi, pool;
            hessian, rng, hmode = h, use_cache, outer_ad, xtab, xsplit, hess_sink
        ), θ
    )
    # mixtures with a kinked component (laplace_kink.jl)
    mix = _kink_mixture(dm, info, θ, const_cache, cache)
    r = mix === nothing ? nothing : Base.invokelatest(
            _kink_mixture_term, dm, info, θ, b, const_cache, cache, mix, ebe_cache.part_modes, bi;
            hessian = hessian, hmode, grad = true
        )
    r === nothing || return _restate_grad(r, θ)
    # one-sided term near a support edge of a bounded random effect (laplace_edge.jl)
    if ebe_cache.edge
        res = Base.invokelatest(
            _power_term, dm, info, θ, b, const_cache, cache, bi; hmode, grad = true, ebe = ebe_cache, pool = pool
        )
        res === nothing || return _restate_grad(res, θ)
        res = Base.invokelatest(
            _edge_grad_batch, dm, info, θ, b, const_cache, cache, bi;
            hessian = hessian, hmode, bstar_cache = ebe_cache.bstar_cache,
            hess_cache = ebe_cache.hess_cache, use_cache = use_cache && eltype(θ) === Float64,
            ebe = ebe_cache
        )
        res === nothing || return _restate_grad(res, θ)
    end
    st = _ba_get(ebe_cache, bi, info)
    # a mode at a kink: active-set derivative (laplace_kink.jl)
    kink = _kink_detect!(ebe_cache, bi, dm, info, θ, b, const_cache, cache)
    corr = _re_corr(dm) !== nothing
    corr && kink !== nothing && _corr_unsupported()
    # crossed designs keep the dense batch for reverse mode and for the network split
    dense = !corr && st !== nothing && 2 * length(st.shared) > get_n_b(info) && (
        outer_ad !== nothing || (
            xsplit !== nothing && _tab_has_rf(xtab, θ, get_inds(info)) &&
                _xsplit_pays(xsplit, get_inds(info))
        )
    )
    if st !== nothing && !dense && eltype(θ) === Float64 &&
            hessian.use_trace_logdet_grad && !hessian.use_hutchinson
        res = Base.invokelatest(
            _ba_grad_batch, st, dm, θ, b, const_cache, cache, pool, bi;
            hmode, bstar_cache = ebe_cache.bstar_cache, kink = kink, hess_sink = hess_sink
        )
        res === nothing || return _restate_grad(res, θ)
    end
    corr && _corr_unsupported()
    grad_batch(oa, full = false) = _laplace_grad_batch(
        dm, info, θ, b, const_cache, cache, ebe_cache.ad_cache, bi;
        jitter = hessian.jitter,
        max_tries = hessian.max_tries,
        growth = hessian.growth,
        adaptive = hessian.adaptive,
        scale_factor = hessian.scale_factor,
        use_trace_logdet_grad = hessian.use_trace_logdet_grad,
        use_hutchinson = hessian.use_hutchinson,
        hutchinson_n = hessian.hutchinson_n,
        rng = rng,
        hmode,
        hess_cache = ebe_cache.hess_cache,
        use_cache = use_cache,
        bstar_cache = ebe_cache.bstar_cache,
        kink = kink,
        outer_ad = oa,
        rev_full = full,
        xtab = xtab,
        xsplit = xsplit,
        hess_sink = hess_sink
    )
    if outer_ad !== nothing
        # Laplace: all of θ in reverse mode; after an Enzyme error θ[o] in forward mode, and
        # after a second one forward mode only.
        for full in (hmode isa _ExactHess, false)
            _rev_failed(dm, outer_ad, full) && continue
            try
                return grad_batch(outer_ad, full)
            catch e
                _is_enzyme_error(e) || rethrow()
                _rev_failed!(dm, outer_ad, full)
                @warn (
                    full ? "Reverse mode could not differentiate the observation model; the " *
                        "fixed effects that enter `@formulas` use the slower forward pass for this " *
                        "model and backend in this Julia session." :
                        "Reverse mode could not differentiate this model; the forward-mode " *
                        "gradient is used for this model and backend in this Julia session."
                ) error = nameof(typeof(e))
            end
        end
    end
    return grad_batch(nothing)
end

# Enzyme failures per DataModel type, backend and pass (`full`: all of θ; `:split`: see
# `_xsplit_try`), kept for the session so that a failed compile (several seconds) is not
# retried on every gradient call.
const _REV_FAILED = Set{Tuple{DataType, DataType, Union{Bool, Symbol}}}()
const _REV_FAILED_LOCK = ReentrantLock()
_rev_key(dm, ad, full) = (typeof(dm), typeof(ad), full)
_rev_failed(dm, ad, full) = lock(() -> _rev_key(dm, ad, full) in _REV_FAILED, _REV_FAILED_LOCK)
_rev_failed!(dm, ad, full) = lock(() -> push!(_REV_FAILED, _rev_key(dm, ad, full)), _REV_FAILED_LOCK)

# Only the block-arrow gradient has the correlation term of `re_correlation` in every curvature.
_corr_unsupported() = throw(
    ArgumentError(
        "`re_correlation` is not supported for outcomes with a kink (Distributions.Laplace), for a " *
            "numeric type other than Float64, and with the options use_trace_logdet_grad = false or " *
            "use_hutchinson = true of Laplace."
    )
)

_is_enzyme_error(e) = startswith(string(parentmodule(typeof(e))), "Enzyme")

# One batch term (log f, logdet(-H)) of the objective; logf = -Inf or logdet = Inf flags an
# infeasible point. `ad_cache`: the dense log-determinant's config cache (or nothing).
function _laplace_obj_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ebe_cache::_LaplaceCache, bi::Int,
        pool, ad_cache; hessian::LaplaceHessianOptions, hmode::_HessMode, use_cache::Bool,
        xtab = nothing
    )
    h = _batch_hmode(hmode, dm, info, θ, b, const_cache, cache)
    h === hmode || return _restate_obj(
        Base.invokelatest(
            _laplace_obj_term, dm, info, θ, b, const_cache, cache, ebe_cache, bi, pool, ad_cache;
            hessian, hmode = h, use_cache, xtab
        ), eltype(θ)
    )
    mix = _kink_mixture(dm, info, θ, const_cache, cache)
    r = mix === nothing ? nothing : Base.invokelatest(
            _kink_mixture_term, dm, info, θ, b, const_cache, cache, mix, ebe_cache.part_modes, bi;
            hessian = hessian, hmode, grad = false
        )
    r === nothing || return _restate_obj(r, eltype(θ))
    # one-sided term near a support edge of a bounded random effect (laplace_edge.jl)
    if ebe_cache.edge
        r = Base.invokelatest(
            _power_term, dm, info, θ, b, const_cache, cache, bi; hmode, grad = false, ebe = ebe_cache, pool = pool
        )
        r === nothing || return _restate_obj(r, eltype(θ))
        r = Base.invokelatest(
            _edge_obj_term, dm, info, θ, b, const_cache, cache, bi; hessian = hessian, hmode,
            hess_cache = ebe_cache.hess_cache, use_cache = use_cache, ad_cache = ad_cache,
            ebe = ebe_cache
        )
        r === nothing || return _restate_obj(r, eltype(θ))
    end
    st = _ba_get(ebe_cache, bi, info)
    if st !== nothing && eltype(θ) === Float64
        return _restate_obj(Base.invokelatest(_ba_objective_batch, st, dm, θ, b, const_cache, cache, pool, hmode), eltype(θ))
    end
    _re_corr(dm) === nothing || _corr_unsupported()
    tctx = _objective_theta_ctx(
        dm, info, θ, const_cache, cache, b, hmode; tctx = _safe_theta_ctx(dm, info, θ, cache; tab = xtab)
    )
    logf = _laplace_cached_logf(ebe_cache.hess_cache, bi, b, use_cache)
    isnan(logf) &&
        (logf = _laplace_logf_batch(dm, info, θ, b, const_cache, cache; tctx = tctx))
    logf == -Inf && return (logf = logf, logdet = convert(eltype(θ), Inf))
    logdet, _, _ = _laplace_logdet_negH(
        dm, info, θ, b, const_cache, cache, ad_cache, bi;
        jitter = hessian.jitter,
        max_tries = hessian.max_tries,
        growth = hessian.growth,
        adaptive = hessian.adaptive,
        scale_factor = hessian.scale_factor,
        hess_cache = ebe_cache.hess_cache,
        use_cache = use_cache,
        hmode,
        tctx = tctx
    )
    return (logf = logf, logdet = logdet)
end

# Threaded loop over the batches: `f(bi, cache, pool)` with `cache` the task's own slot of
# `caches` and `pool` the slots a block-arrow batch threads over (nothing: serial). With
# `batch_threading`, the structured batches run after the others, one at a time, each
# owning all of `caches` for its per-individual work, so no slot is ever shared by two
# tasks.
function _laplace_foreach_batch(f, ebe::_LaplaceCache, n::Int, caches; ntasks::Int = length(caches))
    inner = ebe.batch_threading && length(caches) > 1 && ebe.structures !== nothing
    sts = inner ? ebe.structures[2] : nothing
    _greedy_foreach(n, ntasks) do bi, c
        inner && sts[bi] !== nothing && return
        f(bi, caches[c], nothing)
    end
    if inner
        for bi in 1:n
            # `invokelatest`: compile the threaded variant only when a batch needs it
            sts[bi] === nothing || Base.invokelatest(f, bi, caches[1], caches)
        end
    end
    return nothing
end

_batch_threading(method) = hasproperty(method, :batch_threading) && method.batch_threading

function _laplace_objective_and_grad(
        dm::DataModel, batch_infos::Vector{REBatchInfo}, θ::ComponentArray,
        const_cache::REConstantsCache, ll_cache, ebe_cache::_LaplaceCache;
        keep_hess::Bool = false, kwargs...
    )
    _ba_structures!(ebe_cache, dm, batch_infos, const_cache)
    _kink_memo!(ebe_cache, batch_infos)
    _st_plan!(ebe_cache, dm, batch_infos, θ, const_cache, ll_cache)
    # empty for none: the same types with and without it, so that the Hessian compiles no second gradient
    sink = keep_hess ? Vector{Any}(nothing, length(batch_infos)) : Any[]
    obj, grad, bstars = _laplace_objective_and_grad_impl(
        dm, _concrete_batch_infos(batch_infos), θ, const_cache, ll_cache, ebe_cache;
        hess_sink = sink, kwargs...
    )
    keep_hess && (ebe_cache.hess_state = (; θ = copy(θ), obj, sink))
    # the barrier hides the impl's return type from inference: restate it
    T = eltype(θ)
    return (convert(T, obj)::T, grad::ComponentVector{T, Vector{T}, typeof(getaxes(θ))}, bstars)
end

function _laplace_objective_and_grad_impl(
        dm::DataModel,
        batch_infos::AbstractVector{<:REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        ebe_cache::_LaplaceCache;
        inner::LaplaceInnerOptions,
        hessian::LaplaceHessianOptions,
        cache_opts::LaplaceCacheOptions,
        multistart::LaplaceMultistartOptions,
        rng::AbstractRNG,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        hmode::_HessMode = _ExactHess(),
        minibatch = nothing,
        outer_ad = nothing,
        hess_sink = Any[]
    )
    # the Hessian needs the forward derivatives in all of θ
    isempty(hess_sink) || (outer_ad = nothing)
    inner_opts = _resolve_inner_options(inner, dm)
    multistart_opts = _resolve_multistart_options(multistart, inner_opts)
    active = _minibatch_active(minibatch)

    bstars = _laplace_modes!(
        ebe_cache, dm, batch_infos, θ, const_cache, ll_cache;
        optimizer = inner_opts.optimizer,
        optim_kwargs = inner_opts.kwargs,
        adtype = inner_opts.adtype,
        grad_tol = inner_opts.grad_tol,
        theta_tol = cache_opts.theta_tol,
        multistart = multistart_opts,
        rng = rng,
        serialization = serialization,
        active_batches = active,
        edge = _edge_possible(dm),
        warm_saddle_check = _warm_saddle_mode(hmode),
        power = _edge_possible(dm) ? hmode : nothing
    )
    # b* (and the log-determinant cache keyed by it) belong to this θ
    use_cache = ebe_cache.θ_cache !== nothing && length(ebe_cache.θ_cache) == length(θ) &&
        _maxabsdiff(θ, ebe_cache.θ_cache) <= cache_opts.theta_tol

    infT = convert(eltype(θ), Inf)
    grad = zeros(eltype(θ), length(θ))
    axs = getaxes(θ)
    batch_rngs = _batch_label_rngs(rng, dm, batch_infos)
    xtab, xsplit = _xsplit_table(
        dm, batch_infos, θ, const_cache, ll_cache, active;
        split = eltype(θ) === Float64 && _XSPLIT[] && isempty(hess_sink)
    )
    if serialization isa SciMLBase.EnsembleThreads
        nthreads = Threads.maxthreadid()
        caches = _laplace_thread_caches(dm, ll_cache, nthreads, ebe_cache)
        obj_by_batch = Vector{eltype(θ)}(undef, length(batch_infos))
        grad_by_batch = Matrix{eltype(θ)}(undef, length(θ), length(batch_infos))
        bad = Threads.Atomic{Bool}(false)
        # Each task owns cache slot `c` (see _laplace_get_bstar!); per-batch results are
        # reduced below in batch order. Enzyme reverse passes on several tasks at once
        # crash Julia 1.12 (#375): they run on one task.
        ntasks = outer_ad === nothing || _rev_failed(dm, outer_ad, false) ? length(caches) : 1
        _laplace_foreach_batch(ebe_cache, length(batch_infos), caches; ntasks) do bi, cache_c, pool
            bad[] && return
            active !== nothing && !(bi in active) && return
            info = batch_infos[bi]
            # Weight 0 is removal: skip before evaluating (invalid data there gives -Inf).
            if iszero(_batch_weight(dm, get_inds(info)))
                obj_by_batch[bi] = 0.0
                @views grad_by_batch[:, bi] .= 0.0
                return
            end
            # barrier: field access through the inferred type, a union of abstract types, is slow
            res = Base.inferencebarrier(_laplace_grad_term)(
                dm, info, θ, bstars[bi], const_cache, cache_c, ebe_cache, bi, pool;
                hessian = hessian, rng = batch_rngs[bi], hmode = hmode, use_cache = use_cache,
                outer_ad = outer_ad, xtab = xtab, xsplit = xsplit, hess_sink = hess_sink
            )
            if res.logf == -Inf
                bad[] = true
                return
            end
            w = _batch_weight(dm, get_inds(info))
            obj_by_batch[bi] = w * (
                res.logf + 0.5 * get_n_b(info) * log(2π) -
                    0.5 * res.logdet
            )
            @views grad_by_batch[:, bi] .= w .* res.grad
        end
        bad[] && return (infT, ComponentArray(grad, axs), bstars)
        total = 0.0
        @inbounds for bi in (minibatch === nothing ? eachindex(batch_infos) : minibatch.selected)
            total += obj_by_batch[bi]
            @views grad .+= grad_by_batch[:, bi]
        end
        xsplit === nothing || _xsplit_vjp!(
            grad, dm, batch_infos, θ, ll_cache, xsplit,
            minibatch === nothing ? eachindex(batch_infos) : minibatch.selected
        )
        if minibatch !== nothing
            total *= minibatch.scale
            grad .*= minibatch.scale
        end
        return (-total, ComponentArray(-grad, axs), bstars)
    else
        total = 0.0
        for (bi, info) in enumerate(batch_infos)
            active !== nothing && !(bi in active) && continue
            iszero(_batch_weight(dm, get_inds(info))) && continue
            res = Base.inferencebarrier(_laplace_grad_term)(
                dm, info, θ, bstars[bi], const_cache, ll_cache, ebe_cache, bi, nothing;
                hessian = hessian, rng = batch_rngs[bi], hmode = hmode, use_cache = use_cache,
                outer_ad = outer_ad, xtab = xtab, xsplit = xsplit, hess_sink = hess_sink
            )
            res.logf == -Inf && return (infT, ComponentArray(grad, axs), bstars)
            w = _batch_weight(dm, get_inds(info))
            total += w * (res.logf + 0.5 * get_n_b(info) * log(2π) - 0.5 * res.logdet)
            grad .+= w .* res.grad
        end
        xsplit === nothing || _xsplit_vjp!(grad, dm, batch_infos, θ, ll_cache, xsplit, eachindex(batch_infos))
        if minibatch !== nothing
            total *= minibatch.scale
            grad .*= minibatch.scale
        end
        return (-total, ComponentArray(-grad, axs), bstars)
    end
end

function _laplace_objective_only(
        dm::DataModel, batch_infos::Vector{REBatchInfo}, θ::ComponentArray,
        const_cache::REConstantsCache, ll_cache, ebe_cache::_LaplaceCache; kwargs...
    )
    _ba_structures!(ebe_cache, dm, batch_infos, const_cache)
    T = eltype(θ)
    return convert(
        T, _laplace_objective_only_impl(
            dm, _concrete_batch_infos(batch_infos), θ, const_cache, ll_cache, ebe_cache; kwargs...
        )
    )::T
end

function _laplace_objective_only_impl(
        dm::DataModel,
        batch_infos::AbstractVector{<:REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        ebe_cache::_LaplaceCache;
        inner::LaplaceInnerOptions,
        hessian::LaplaceHessianOptions,
        cache_opts::LaplaceCacheOptions,
        multistart::LaplaceMultistartOptions,
        rng::AbstractRNG,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        hmode::_HessMode = _ExactHess(),
        minibatch = nothing
    )
    inner_opts = _resolve_inner_options(inner, dm)
    multistart_opts = _resolve_multistart_options(multistart, inner_opts)
    active = _minibatch_active(minibatch)

    bstars = _laplace_modes!(
        ebe_cache, dm, batch_infos, θ, const_cache, ll_cache;
        optimizer = inner_opts.optimizer,
        optim_kwargs = inner_opts.kwargs,
        adtype = inner_opts.adtype,
        grad_tol = inner_opts.grad_tol,
        theta_tol = cache_opts.theta_tol,
        multistart = multistart_opts,
        rng = rng,
        serialization = serialization,
        active_batches = active,
        edge = _edge_possible(dm),
        warm_saddle_check = _warm_saddle_mode(hmode),
        power = _edge_possible(dm) ? hmode : nothing
    )
    infT = convert(eltype(θ), Inf)
    use_cache = false
    if ebe_cache.θ_cache !== nothing && length(ebe_cache.θ_cache) == length(θ)
        maxdiff = _maxabsdiff(θ, ebe_cache.θ_cache)
        # the cached log-determinant has no partials
        use_cache = !(eltype(θ) <: ForwardDiff.Dual) && isfinite(maxdiff) && maxdiff <= cache_opts.theta_tol
    end
    xtab = _batches_refree_table(dm, batch_infos, θ, ll_cache, active)
    if serialization isa SciMLBase.EnsembleThreads
        nthreads = Threads.maxthreadid()
        caches = _laplace_thread_caches(dm, ll_cache, nthreads, ebe_cache)
        obj_by_batch = Vector{eltype(θ)}(undef, length(batch_infos))
        bad = Threads.Atomic{Bool}(false)
        # Each task owns cache slot `c` (see _laplace_get_bstar!).
        _laplace_foreach_batch(ebe_cache, length(batch_infos), caches) do bi, cache_c, pool
            bad[] && return
            active !== nothing && !(bi in active) && return
            info = batch_infos[bi]
            if iszero(_batch_weight(dm, get_inds(info)))
                obj_by_batch[bi] = 0.0
                return
            end
            r = _laplace_obj_term(
                dm, info, θ, bstars[bi], const_cache, cache_c, ebe_cache, bi, pool, nothing;
                hessian = hessian, hmode = hmode, use_cache = use_cache, xtab = xtab
            )
            (r.logf == -Inf || r.logdet == Inf) && (bad[] = true; return)
            obj_by_batch[bi] = _batch_weight(dm, get_inds(info)) *
                (r.logf + 0.5 * get_n_b(info) * log(2π) - 0.5 * r.logdet)
        end
        bad[] && return infT
        total = 0.0
        @inbounds for bi in (minibatch === nothing ? eachindex(batch_infos) : minibatch.selected)
            total += obj_by_batch[bi]
        end
    else
        # `ll_cache` may be a vector of per-thread caches even on this serial path (e.g.
        # the Wald-UQ forces a serial logdet/Hessian for reproducibility while keeping the
        # EB solve threaded via the vector cache). Use a single cache slot here.
        ll_cache_use = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
        total = 0.0
        for (bi, info) in enumerate(batch_infos)
            active !== nothing && !(bi in active) && continue
            iszero(_batch_weight(dm, get_inds(info))) && continue
            r = _laplace_obj_term(
                dm, info, θ, bstars[bi], const_cache, ll_cache_use, ebe_cache, bi, nothing,
                ebe_cache.ad_cache; hessian = hessian, hmode = hmode, use_cache = use_cache, xtab = xtab
            )
            (r.logf == -Inf || r.logdet == Inf) && return infT
            total += _batch_weight(dm, get_inds(info)) *
                (r.logf + 0.5 * get_n_b(info) * log(2π) - 0.5 * r.logdet)
        end
    end
    minibatch !== nothing && (total *= minibatch.scale)
    return -total
end

@once function _fit_model(
        dm::DataModel, method::Laplace, args...;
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
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) &&
        error("Laplace requires random effects. Use MLE/MAP for fixed-effects models.")
    fe = get_fixed(get_model(dm))
    fixed_names = get_names(fe)
    isempty(fixed_names) && error("Laplace requires at least one fixed effect.")
    fixed_set = Set(fixed_names)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name).")
    end

    return _fit_laplace_family(
        dm, method, _ExactHess(), args, fit_kwargs,
        _ -> nothing;
        nan_recovery = method.nan_recovery, allow_bbo = true,
        constants = constants, constants_re = constants_re, penalty = penalty,
        ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization,
        rng = rng, theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model, extra_objective = extra_objective
    )
end

# Advancing the minibatch schedule must drop every θ-keyed memo: a batch skipped for a
# few iterations still holds `last_b`/`last_logdet` from an older θ, and a bit-exact `b`
# match would otherwise return that stale logdet.
struct _LaplaceMinibatchInvalidate{C, E}
    obj_cache::C
    ebe_cache::E
end

# GHQuadrature has no outer objective cache and passes `nothing` here.
_reset_obj_cache!(::Nothing) = nothing
function _reset_obj_cache!(c)
    c.θ = nothing
    c.has_grad = false
    return nothing
end

function (f::_LaplaceMinibatchInvalidate)()
    _reset_obj_cache!(f.obj_cache)
    f.ebe_cache.θ_cache = nothing
    hc = f.ebe_cache.hess_cache
    hc !== nothing && fill!(hc.last_valid, false)
    gc = f.ebe_cache.grad_cache
    gc.last_valid !== nothing && fill!(gc.last_valid, false)
    return nothing
end

# ── AcceptedWarmStarts ───────────────────────────────────────────────────────────

function _check_warm_starts(ws, schedule, label)
    ws === nothing && return nothing
    schedule === :all ||
        error("$(label): warm_starts = AcceptedWarmStarts(...) requires schedule = :all.")
    return nothing
end

_warm_starts(method) = hasproperty(method, :warm_starts) ? method.warm_starts : nothing

# Optimizers whose callback may return `:refresh` (re-evaluate f and g at the current
# point). ponytail: name/version check instead of a package extension, InteriorPointBFGS
# is not registered; make it an extension once it is.
function _supports_refresh(opt)
    T = typeof(opt)
    mod = parentmodule(T)
    nameof(T) === :IPBFGS && nameof(mod) === :InteriorPointBFGS || return false
    v = pkgversion(mod)
    return v !== nothing && v >= v"0.2.0"
end

function _commit_warm!(ebe_cache::_LaplaceCache)
    for bi in eachindex(ebe_cache.warm)
        ebe_cache.warm[bi] = collect(Float64, ebe_cache.bstar_cache.b_star[bi])
    end
    return nothing
end

# Log-normal effects are searched in log b.
_chart_marginal(d, info) = info.chart === :log ? Normal(Distributions.params(d)...) : d

# Prior marginal of every coordinate of a batch's b, or `nothing` when one has none.
function _laplace_prior_marginals(dm::DataModel, batch_info::REBatchInfo, θ, cache::_LLCache, tctx)
    nb = get_n_b(batch_info)
    out = Vector{Any}(undef, nb)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    θ_re = tctx === nothing ? _symmetrize_psd_params(θ, get_fixed(get_model(dm))) : tctx.θ_re
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    for (ri, re) in enumerate(re_names)
        info = get_re_info(batch_info)[ri]
        for (li, _) in enumerate(get_levels(get_re_map(info)))
            rep_idx = get_reps(info)[li]
            dists = tctx === nothing ?
                dists_builder(
                    θ_re, get_const_cov(get_individuals(dm)[rep_idx]), cache.model_funs, cache.helpers
                ) : tctx.dists[ri][li]
            dist = getproperty(dists, re)
            r = get_ranges(info)[li]
            if get_is_scalar(info)
                dist isa Distributions.UnivariateDistribution || return nothing
                out[first(r)] = _chart_marginal(dist, info)
            else
                for (j, k) in enumerate(r)
                    m = _laplace_marginal_mvnormal(dist, j)
                    m === nothing && return nothing
                    out[k] = _chart_marginal(m, info)
                end
            end
        end
    end
    return out
end

# Largest prior spread of a coordinate of b (half of its central 68 %), 0 where it is not known.
function _laplace_prior_spread(dm::DataModel, batch_info::REBatchInfo, θ, cache::_LLCache, tctx)
    margs = _laplace_prior_marginals(dm, batch_info, θ, cache, tctx)
    margs === nothing && return 0.0
    return maximum(margs; init = 0.0) do m
        applicable(Distributions.quantile, m, 0.5) || return 0.0
        s = try
            Float64(Distributions.quantile(m, 0.84) - Distributions.quantile(m, 0.16)) / 2
        catch err   # the quantile search of a mixture with a tiny weight
            _is_numeric_error(err) || rethrow()
            0.0
        end
        return isfinite(s) ? s : 0.0   # a truncated tail: Inf - Inf
    end
end

# RNG of the multistart draws of a batch: keyed by its individuals' ID labels (#532).
_aws_rng(ws::AcceptedWarmStarts, dm::DataModel, info::REBatchInfo) =
    Random.Xoshiro(_batch_stream_seed(dm, info, ws.seed % UInt64))

# Latin-hypercube draws from the prior marginals `margs`: per coordinate one point per
# stratum ((i - 1) / n, i / n], strata in random order, mapped to [u_min, 1 - u_min] and
# through the marginal's quantile.
function _aws_draws(rng, margs, n::Int, u_min::Float64)
    nb = length(margs)
    U = Matrix{Float64}(undef, nb, n)
    for k in 1:nb
        U[k, :] .= (Random.randperm(rng, n) .- rand(rng, n)) ./ n
    end
    return [
        [Float64(Distributions.quantile(margs[k], u_min + (1 - 2u_min) * U[k, m])) for k in 1:nb]
            for m in 1:n
    ]
end

# Prior-LHS multistart of one batch at the accepted θ (see `AcceptedWarmStarts`). The
# current mode `b_star[bi]` is the warm-start run. `from_default`: the distances of the
# greedy selection are measured to the default inner start instead of to the mode (the
# initial multistart, where the mode was solved from the default start). Returns the gain in
# log f, positive when a better mode was found (stored in `b_star[bi]`), else 0.0.
# ponytail: the pre-screen uses the fit's solver settings, no separate reduced step budget.
_laplace_accepted_multistart_batch!(args::Vararg{Any, N}; kwargs...) where {N} =
    _ba_split(_laplace_accepted_multistart_batch_st!, args...; kwargs...)::Float64
function _laplace_accepted_multistart_batch_st!(
        cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ_val,
        const_cache::REConstantsCache, ll_cache::_LLCache, inner::LaplaceInnerOptions,
        ws::AcceptedWarmStarts, st; from_default::Bool = false, pool = nothing
    )
    nb = get_n_b(info)
    # laplace_power.jl: the expansion point is no mode
    (nb == 0 || cache.power[bi] !== nothing) && return 0.0
    tctx = _safe_theta_ctx(dm, info, θ_val, ll_cache)
    margs = try
        _laplace_prior_marginals(dm, info, θ_val, ll_cache, tctx)
    catch err
        _is_numeric_error(err) || rethrow(err)
        nothing
    end
    margs === nothing && return 0.0
    sd = [Distributions.std(m) for m in margs]
    # block-arrow batch: per-individual values (on `pool`), whatever `batch_threading`
    ctxs = st === nothing ? nothing : _ba_sub_ctxs(st, dm, θ_val, tctx, ll_cache)
    logf(b) = st === nothing ?
        _laplace_logf_batch(dm, info, θ_val, b, const_cache, ll_cache; tctx = tctx) :
        _ba_logf(st, dm, θ_val, b, const_cache, ll_cache, pool, ctxs)
    b_warm = collect(Float64, cache.bstar_cache.b_star[bi])
    f_warm = logf(b_warm)
    isfinite(f_warm) || (f_warm = -Inf)
    # 1. stratified prior draws
    draws = _aws_draws(_aws_rng(ws, dm, info), margs, ws.n_draw, ws.u_min)
    # 2. pre-screen; 3. greedy selection of distant draws by objective
    J = [(f = logf(b); isfinite(f) ? -f : Inf) for b in draws]
    starts = [
        from_default ?
            collect(Float64, _laplace_default_b0(dm, info, θ_val, const_cache, ll_cache; tctx = tctx)) :
            b_warm,
    ]
    for m in sortperm(J)
        (isfinite(J[m]) && length(starts) <= ws.n_local) || break
        all(b -> sqrt(sum(abs2, (draws[m] .- b) ./ sd)) > ws.d_min, starts) &&
            push!(starts, draws[m])
    end
    # 4. local runs from the taken draws, keep the best
    ebounds = cache.edge ? _edge_bounds(dm, info, tctx; pin = true) : nothing
    best_b, best_f = b_warm, f_warm
    for b0 in @view starts[2:end]
        sol = try
            _laplace_solve_batch!(
                dm, info, θ_val, const_cache, ll_cache, cache.ad_cache, bi, b0;
                optimizer = inner.optimizer, optim_kwargs = inner.kwargs,
                adtype = inner.adtype, tctx = tctx, structure = st, pool = pool
            )
        catch err
            err isa DomainError || err isa ArgumentError || err isa ErrorException ||
                rethrow(err)
            nothing
        end
        sol === nothing && continue
        b_new = collect(Float64, sol.u)
        f = logf(b_new)
        # a run that ends at a support edge or a kink is held there, as in the inner solve (#525)
        pinned = _edge_kink_finish(
            cache, bi, dm, info, θ_val, const_cache, ll_cache, tctx, ebounds, b_new, f, Inf,
            inner.grad_tol
        )
        pinned === nothing || ((b_new, f) = (pinned.b, pinned.logf))
        # A smaller gain is the same mode solved again, not a changed one (#426, #731).
        if isfinite(f) && f > max(best_f, f_warm + _MODE_GAIN_TOL)
            best_b, best_f = b_new, f
        end
    end
    best_b === b_warm && return 0.0
    _laplace_store_bstar!(cache, bi, best_b)
    return Float64(best_f - f_warm)
end

# `raises[bi]`: raises of the objective batch `bi` took part in; at the limit it is skipped.
function _laplace_accepted_multistart!(
        cache::_LaplaceCache, dm::DataModel, batch_infos::Vector{REBatchInfo}, θ,
        const_cache::REConstantsCache, ll_cache, inner::LaplaceInnerOptions,
        ws::AcceptedWarmStarts; from_default::Bool = false, progress::Bool = false,
        raises::Vector{Int} = zeros(Int, length(batch_infos))
    )
    _ba_structures!(cache, dm, batch_infos, const_cache)
    θ_val = _laplace_floatize(θ)
    caches = _laplace_thread_caches(dm, ll_cache, Threads.maxthreadid(), cache)
    nbat = length(batch_infos)
    gains = zeros(nbat)
    p = ProgressMeter.Progress(nbat; desc = "EBE multistart (accepted iterate)", enabled = progress)
    progress && ProgressMeter.update!(p, 0; force = true)
    plock = ReentrantLock()
    n_done = Ref(0)
    # as in `_laplace_get_bstar!`: block-arrow batches solve per individual, on `pool`
    # with `batch_threading`
    _laplace_foreach_batch(cache, nbat, caches) do bi, cache_c, pool
        g = raises[bi] >= _MAX_MODE_RAISES ? 0.0 : _laplace_accepted_multistart_batch!(
                cache, bi, dm, batch_infos[bi], θ_val, const_cache, cache_c, inner, ws;
                from_default = from_default, pool = pool
            )
        if progress
            lock(plock) do   # all reads and writes of `gains` under the lock
                gains[bi] = g
                n_done[] += 1
                sv = [
                    ("batches improved", count(>(0), gains)),
                    ("total log f gain", _ms_fmt(sum(gains))),
                ]
                ProgressMeter.update!(p, n_done[]; showvalues = sv)
            end
        else
            gains[bi] = g
        end
    end
    return any(>(0), gains)
end

# Optimization.jl callback of `AcceptedWarmStarts`: called once per accepted iterate. A fit is
# a chain of solves: where `at_accepted!` asks for it, the solve stops and the next one starts
# from `restart` (#731). `state.iter` is passed on counted over the whole chain.
mutable struct _AcceptedWarmCallback{F, U}
    # (state, iterations done) -> false, :refresh or true (solve again from this iterate)
    const at_accepted!::F
    const user_cb::U
    restart::Any       # start point of the next solve, or nothing
    new_solve::Bool    # the next call is the first one of a solve
    iter::Int          # `state.iter` of the last call, over the chain
    offset::Int        # added to the `state.iter` of the current solve
    first::Int         # number of the start point: 1 for Optim.jl, 0 for IPBFGS
end
_AcceptedWarmCallback(f, user_cb) = _AcceptedWarmCallback(f, user_cb, nothing, true, 0, 0, -1)

_shift_iter(state, k::Int) = k == 0 ? state : Optimization.OptimizationBase.OptimizationState(;
        iter = state.iter + k, state.u, state.objective, state.grad, state.hess, state.original, state.p
    )

function (cb::_AcceptedWarmCallback)(state, args...)
    if cb.new_solve   # called at the start point, the iterate the last solve stopped at
        cb.first < 0 ? (cb.first = state.iter) : (cb.offset = cb.iter - state.iter)
        cb.new_solve = false
    end
    state = _shift_iter(state, cb.offset)
    cb.iter = state.iter
    action = cb.at_accepted!(state, cb.iter - cb.first)
    halt = cb.user_cb === nothing ? false : cb.user_cb(state, args...)
    halt === true && return true
    action === false && return halt
    action === true && (cb.restart = copy(state.u); cb.new_solve = true)
    return action
end

# Solve keywords for the next solve of a chain: the limits hold for the whole chain.
function _chain_kwargs(kw::NamedTuple, iter_keys, used, seconds)
    for (ks, u, lo) in ((iter_keys, used, 1), ((:maxtime, :time_limit), seconds, 1.0e-3)), k in ks
        get(kw, k, nothing) === nothing || (kw = merge(kw, NamedTuple{(k,)}((max(kw[k] - u, lo),))))
    end
    return kw
end

# Shared optimizer driver for the Laplace family: exact-Hessian Laplace and
# FOCEI/FOCE run the same marginal-likelihood machinery and differ only in the
# inner Hessian mode (`hmode`), the gradient NaN-recovery policy, BlackBoxOptim
# support, and an optional post-transform validation hook (FOCEI's closed-form
# Fisher-information outcome check). Method-specific validation and error
# messages stay in the `_fit_model` wrappers.
# FOCE evaluates dispersion at the RE prior mean, so an RE entering only a dispersion term
# drops out and its variance parameter is flat (#457). Exact zeros at start and estimate.
function _warn_foce_flat(g, z0, z, θ0_free_t)
    g0, g1 = try
        with_logger(NullLogger()) do
            g(z0), g(z)
        end
    catch
        return nothing
    end
    flat = [
        l for (l, a, b) in zip(ComponentArrays.labels(θ0_free_t), g0, g1)
            if iszero(a) && iszero(b)
    ]
    isempty(flat) && return nothing
    @warn "FOCE: the objective does not depend on $(join(flat, ", ")) (zero gradient at the start and at the estimate), so the returned value is the start value. FOCE evaluates dispersion parameters at the random-effects prior mean, which removes random effects that enter only a dispersion parameter; use FOCEI or Laplace for such models."
    return nothing
end

# The optimizer saw the objective through warm-started EB modes; the reported one is solved
# cold at θ̂ (#322). A gap means it followed modes the cold solve does not find, e.g. a
# stationary point that stopped being the mode (#586). Tolerance of the descent probe plus
# `noise` for modes solved only to the inner tolerance (measured: ODE models, inner_grad_tol
# 1e-2, differ by ~5e-6 per batch; the caller allows n_batches * inner_grad_tol^2).
_warm_cold_tol(cold, dm::DataModel, noise) = _warm_cold_tol(cold, _weight_scale(dm), noise)
_warm_cold_tol(cold, scale::Real, noise) = 1.0e-3 * scale + 1.0e-8 * abs(cold) + noise

# The fresh modes give a lower objective than the tracked ones: the optimizer was held at
# stationary points that are no longer the modes, and θ̂ need not be stationary for the
# reported objective (#640). A restart from θ̂ with the fresh modes continues the descent.
const _STALE_MODE_RESTARTS = 3
_stale_modes(warm, cold, dm::DataModel; noise = 0.0) =
    isfinite(warm) && isfinite(cold) && warm - cold > _warm_cold_tol(cold, dm, noise)

# Restart check of the random-effect covariances, for every covariance scale. The slope of a log-type
# coordinate of an SD is proportional to the SD, so a fit with an SD far too small looks converged
# although a larger one is better. And with Σ = L Lᵀ, L[p, p] < 0 is the same covariance as -L[p, p]
# with the entries below it negated, so a fit that wants to go through zero stops there. The check works
# on Σ: the gradient `G` with respect to Σ gives the first-order effect 2 (G L)[p, p] δ + G[p, p] δ²
# of a change of L[p, p] by δ. If a larger |L[p, p]| lowers the objective, the fit goes on from there.
const _COV_RESTART_ROUNDS = 3
const _FULL_COV_KINDS = (:cholesky, :expm, :lie, _VECH_KINDS...)

_entry(x, i) = x isa Number ? x : x[i]

# The covariance of each random effect that is normal on its own or the log scale: the name of a full
# matrix, or for each dimension of a diagonal one (parameter, index, holds an SD); else `nothing`.
@once function _cov_targets(dm::DataModel, θu, kinds)
    re = get_random(get_model(dm))
    exprs = get_re_dist_exprs(re)
    return map(get_re_names(re)) do n
        ex = hasproperty(exprs, n) ? getproperty(exprs, n) : nothing
        m = _saem_parse_re_gaussian_mapping(ex, Set(keys(kinds)))
        (m === nothing || m.cov === nothing) && return nothing
        m.family in (:normal, :lognormal) && return [(m.cov, 1, true)]
        m.family in (:mvnormal, :mvlognormal) || return nothing
        m.cov isa Symbol || return [(c, 1, false) for c in m.cov]
        bare = ex.args[3] isa Symbol
        kinds[m.cov] in _FULL_COV_KINDS && return bare ? m.cov : nothing
        # MvNormal(μ, ω) with a vector takes SDs, MvNormal(μ, Diagonal(v)) variances
        return [(m.cov, i, bare) for i in eachindex(getproperty(θu, m.cov))]
    end
end

function _cov_factor(t::Symbol, θu)
    Σ = Symmetric(Matrix(getproperty(θu, t)))
    ch = cholesky(Σ; check = false)
    issuccess(ch) || (ch = cholesky(Σ + 1.0e-12 * Diagonal(diag(Σ))))   # singular up to rounding
    return Matrix(ch.L)
end
_cov_factor(t, θu) = Matrix(Diagonal([(v = _entry(getproperty(θu, n), i); sd ? v : sqrt(v)) for (n, i, sd) in t]))

# Information about effect p with the other columns of L held fixed: M[p, p] of
# M = H - H L₀ (I + L₀' H L₀)⁻¹ L₀' H, with L₀ = L without column p and H the information of the data.
# For Gaussian outcomes with a linear mean the likelihood depends on L[p, p] on the scale 1 / √M[p, p].
function _col_info(H, L, p)
    L0 = copy(L)
    L0[:, p] .= 0
    HL = H * L0
    return H[p, p] - dot(HL[p, :], (I + L0' * HL) \ HL[p, :])
end

# (parameter, p) => the size of L[p, p] that the data can just resolve, 1 / √(mean over the levels of M[p, p]).
# FOCEI has the curvature of every batch in `hess_cache` from its last gradient.
@once function _cov_resolution(dm::DataModel, targets, batch_infos, bstars, θu, const_cache, llc, hmode, hess_cache)
    info = Dict{Tuple{Symbol, Int}, Vector{Float64}}()
    fim = FisherInformationCurvature(true)
    curvature(bi, mode) = try
        ch = _laplace_logdet_negH(
            dm, batch_infos[bi], θu, bstars[bi], const_cache, llc, nothing, bi;
            hmode = mode, hess_cache, use_cache = mode === hmode
        )[3]
        ch === nothing || ch.info != 0 ? nothing : ch
    catch err
        err isa InterruptException && rethrow()
        nothing   # no Fisher information for an outcome
    end
    factors = map(t -> t === nothing ? nothing : _cov_factor(t, θu), targets)
    for (bi, batch) in enumerate(batch_infos)
        res = [
            (targets[ri], factors[ri], rinfo) for (ri, rinfo) in enumerate(get_re_info(batch))
                if targets[ri] !== nothing && !isempty(rinfo.ranges) && rinfo.chart in (:none, :log)
        ]
        isempty(res) && continue
        ch = @something curvature(bi, fim) curvature(bi, hmode) Some(nothing)
        ch === nothing && continue
        C = Matrix(inv(ch))
        for (t, L, rinfo) in res
            Pinv = inv(cholesky(Symmetric(L * L')))
            for r in rinfo.ranges
                # C[r, r]: the other effects of the batch are integrated out
                H = inv(Symmetric(C[r, r])) - Pinv
                for p in axes(L, 1)
                    v = get!(() -> [0.0, 0.0], info, t isa Symbol ? (t, p) : t[p][1:2])
                    v .+= (max(_col_info((H + H') / 2, L, p), 0.0), 1.0)
                end
            end
        end
    end
    return Dict(k => 1 / sqrt(s / n) for (k, (s, n)) in info)
end

# The transformed parameters `θt` with every L[p, p] that is far too small moved to the best of a few
# larger sizes of either sign, or `nothing` where that does not lower the objective by more than `tol`.
# Far too small is below 1 % of its SD, or below 10 % of the size that the data can resolve.
# `resolution` is a function: it is called only when the gradient allows a gain. `project` moves
# transformed parameters into the bounds. With `stuck`, for a fit that did not converge, an entry of a full
# matrix near zero moves without a gain: next to a singular Σ the errors of the modes dominate `G`.
@once function _cov_restart(specs, targets, resolution, ft, it, project, θt, θu, grad_u, tol, stuck = false)
    full = [
        begin
                g = getproperty(grad_u, s.name)
                (s, _cov_factor(s.name, θu), Matrix((g .+ g') ./ 2))
            end for s in specs if s.kind in _FULL_COV_KINDS
    ]
    free = Set(s.name for s in specs)
    # with respect to the variance; an SD ω has dF/dω = 2ω dF/dω²
    diagonal = [
        begin
                v, g = _entry(getproperty(θu, n), i), _entry(getproperty(grad_u, n), i)
                sd ? (n, i, true, v, g / 2v) : (n, i, false, sqrt(v), g)
            end for (n, i, sd) in unique(Iterators.flatten(Iterators.filter(t -> t isa Vector, targets))) if n in free
    ]
    # the lowest value of a δ + g δ² over all δ
    can_gain(a, g) = g < 0 || a^2 > 4 * g * tol
    slope(G, L, p) = 2 * dot(view(G, p, :), view(L, :, p))
    kick(L, p) = stuck && L[p, p] < 0.01 * norm(view(L, p, 1:p))
    any(((_, L, G),) -> any(p -> can_gain(slope(G, L, p), G[p, p]) || kick(L, p), axes(L, 1)), full) ||
        any(((_, _, _, ω, g),) -> can_gain(2 * g * ω, g), diagonal) || return nothing
    res = resolution()
    # the best change of an entry `l` in a row with SD `sd`, and its effect
    function best(l, sd, r, a, g)
        sizes = Float64[]
        l < 0.01 * sd && append!(sizes, (0.01, 0.03, 0.1) .* sd)
        isfinite(r) && l < 0.1 * r && push!(sizes, 0.1 * r)
        isempty(sizes) && return 0.0, 0.0
        δs = (a > 0 ? -1 : 1) .* sizes .- l
        effect, k = findmin(δ -> a * δ + g * δ^2, δs)
        return δs[k], effect
    end
    θnew = copy(θu)
    changed = Set{Symbol}()
    kicked = false
    for (s, L, G) in full
        for p in axes(L, 1)
            sd = norm(view(L, p, 1:p))
            a = slope(G, L, p)
            δ, effect = best(L[p, p], sd, get(res, (s.name, p), Inf), a, G[p, p])
            if !(effect < -tol)
                kick(L, p) || continue
                δ = (a > 0 ? -1 : 1) * 0.1 * sd - L[p, p]
                kicked = true
            end
            L[p, p] += δ
            L[p, p] < 0 && (L[p:end, p] .*= -1)
            push!(changed, s.name)
        end
        s.name in changed && setproperty!(θnew, s.name, L * L')
    end
    for (n, i, sd, ω, g) in diagonal
        δ, effect = best(ω, ω, get(res, (n, i), Inf), 2 * g * ω, g)
        effect < -tol || continue
        v = sd ? abs(ω + δ) : (ω + δ)^2
        x = getproperty(θnew, n)
        x isa Number ? setproperty!(θnew, n, v) : (x[i] = v)
        push!(changed, n)
    end
    isempty(changed) && return nothing
    moved = ft(θnew)
    out = copy(θt)
    foreach(n -> setproperty!(out, n, getproperty(moved, n)), changed)
    out = project(out)
    # Bounds, blocks, and fixed SDs or eigenvalues can undo a move: the effect at the point that is left
    θout = it(out)
    total = sum((dot(G, getproperty(θout, s.name) - getproperty(θu, s.name)) for (s, _, G) in full); init = 0.0)
    for (n, i, sd, ω, g) in diagonal
        v = _entry(getproperty(θout, n), i)
        total += g * ((sd ? v^2 : v) - ω^2)
    end
    return total < -tol || kicked ? out : nothing
end

# The cold solve can end at a local mode of log f (#646). A batch whose tracked mode has the
# higher log f, by more than `tol(log f)`, gets it back as the start of the next solve.
# `tracked[bi] === nothing`: no tracked mode. Returns whether any batch did.
@once function _keep_better_modes!(b_star, tracked, logf, tol)
    kept = false
    for bi in eachindex(b_star)
        bt = tracked[bi]
        (bt === nothing || isempty(bt) || length(bt) != length(b_star[bi])) && continue
        lc, lt = logf(bi, b_star[bi]), logf(bi, bt)
        (isfinite(lt) && !(lt - lc <= tol(lc))) || continue   # lc is not finite after a failed solve
        copyto!(b_star[bi], bt)
        kept = true
    end
    return kept
end

# The outer solve in rounds: while the tracked modes are stale, solve again from the cold
# ones; a restart that does not end lower, or is not `usable`, is dropped for the round it
# began from. `tie(new, r)`: one that ends at the same objective and is still the better end.
@once function _stale_mode_rounds(evaluate, resolve, stale, restore, sol, niter, usable = _ -> true, tie = (new, r) -> false)
    r = evaluate(sol, niter)
    for _ in 1:_STALE_MODE_RESTARTS
        stale(r) || break
        new = evaluate(resolve(r)...)
        ((new.final_obj < r.final_obj || tie(new, r)) && usable(new)) || return restore(r, new.niter)
        r = new
    end
    return r
end

function _warn_warm_cold_gap(warm, cold, dm::DataModel, label::AbstractString; noise = 0.0)
    (isfinite(warm) && isfinite(cold)) || return false
    abs(warm - cold) <= _warm_cold_tol(cold, dm, noise) && return false
    @warn "$(label): the objective at the estimate is $(cold) with the empirical Bayes modes solved afresh there, but $(warm) with the modes the optimizer tracked during the fit. The optimizer therefore followed modes that are not the reported ones (for example a stationary point that stopped being the mode), and the estimate need not be an optimum of the reported objective. The fit is marked as not converged; refit from the estimate or from other starting values."
    return true
end

# Smallest generalized eigenvalue of (-H, P) at the mode, P = -∇² log p(b | θ) the prior
# precision, allowed before a mode counts as singular. These eigenvalues are 1 + λ(P⁻¹J) for
# the data curvature J, so they are >= 1 for a log-concave likelihood and fall to 0 only where
# the data cancel the prior curvature, i.e. where the mode splits (#586). Scale-free: invariant
# to any linear change of b and to the data units. At 1e-4 the Laplace term -1/2 log det(-H)
# exceeds the prior's own by 4.6 nats in that direction alone.
const _SINGULAR_MODE_TOL = 1.0e-4
# Below this value the mode is nearly flat: no error of the fit, but more than the curvature at the
# mode is needed for an accurate integral.
const _FLAT_MODE_TOL = 0.2

# -∇² log p(b | θ). On a structured batch the sum over its sub-batches, which count every
# level once: one Hessian over all effects of a crossed design took most of the fit.
function _prior_precision(dm::DataModel, info::REBatchInfo, θu, b, const_cache, llc, st)
    P = zeros(length(b), length(b))
    for (sub, m) in (st === nothing ? ((info, eachindex(b)),) : zip(st.subs, st.maps))
        P[m, m] .-= _fd(ForwardDiff.hessian, x -> _re_prior_logf_batch(dm, sub, θu, x, const_cache, llc), b[m])
    end
    corr = st === nothing ? nothing : _ba_corr(st, dm, θu, llc)
    corr === nothing || (P[st.shared, st.shared] .-= corr.H)
    return P
end

@once function _mode_singular(
        dm::DataModel, info::REBatchInfo, θu, b, negH, const_cache, llc, edge::Bool, st = nothing,
        tol::Float64 = _SINGULAR_MODE_TOL
    )
    P = _prior_precision(dm, info, θu, b, const_cache, llc, st)
    (all(isfinite, negH) && all(isfinite, P)) || return false
    ok(N) = cholesky(Symmetric(negH[N, N] .- tol .* P[N, N]); check = false).info == 0
    ok(eachindex(b)) && return false
    # coordinates of a nested integral may have no curvature (laplace_nest.jl)
    R = edge ? _nest_coords(dm, info, θu, b, -negH, const_cache, llc) : nothing
    return R === nothing || !ok(setdiff(eachindex(b), R))
end

# Post-fit (#586): the Laplace objective is +Inf on every surface where an EB mode splits
# (-H singular there), so the optimizer can end on one. Tests -H - τP ≻ 0 per batch at the
# cold modes; P need not be definite (then the test is close to -H ≻ 0). Returns true when
# a batch fails. `flat`: also a message about the batches that fail only for τ = _FLAT_MODE_TOL.
@once function _warn_singular_modes(
        ebe_cache, dm::DataModel, batch_infos, θu::ComponentArray, const_cache, ll_cache,
        label::AbstractString; ghq::Bool = false, flat::Bool = false
    )
    llc = ll_cache isa AbstractVector ? first(ll_cache) : ll_cache
    edge = _edge_possible(dm)
    ids, flat_ids = String[], String[]
    for (bi, info) in enumerate(batch_infos)
        nb = get_n_b(info)
        b = ebe_cache.bstar_cache.b_star[bi]
        (nb == 0 || length(b) != nb || iszero(_batch_weight(dm, get_inds(info)))) && continue
        tctx = _safe_theta_ctx(dm, info, θu, llc)
        _power_batch(dm, info, θu, const_cache, llc, tctx) === nothing || continue
        # the Fisher curvature has no singular surface
        _batch_hmode(_ExactHess(), dm, info, θu, b, const_cache, llc) isa _ExactHess || continue
        if edge   # modes on a support edge are `_edge_postfit`'s
            eb = _edge_bounds(dm, info, tctx; pin = true)
            eb !== nothing && _edge_reached(b, eb) && continue
        end
        negH = try
            _mode_negH(ebe_cache, bi, dm, info, θu, b, const_cache, llc, _ExactHess(), tctx)
        catch err
            _is_numeric_error(err) || rethrow(err)
            continue
        end
        singular_at(tol) = _mode_singular(dm, info, θu, b, negH, const_cache, llc, edge, _ba_get(ebe_cache, bi, info), tol)
        info_ids() = string.(_individual_id.(Ref(dm), get_inds(info)))
        if flat
            singular_at(_FLAT_MODE_TOL) || continue
            if !singular_at(_SINGULAR_MODE_TOL)
                _kink_mixture(dm, info, θu, const_cache, llc) === nothing && append!(flat_ids, info_ids())
                continue
            end
        else
            singular_at(_SINGULAR_MODE_TOL) || continue
        end
        # of a mixture with a kinked component only the parts are expanded (laplace_kink.jl)
        mix = _kink_mixture(dm, info, θu, const_cache, llc)
        if mix !== nothing
            singular = (dmc, ebe, cc) -> begin
                bc = ebe.bstar_cache.b_star[1]
                H = _laplace_hessian_b(dmc, info, θu, bc, cc, llc, nothing, 1)
                _mode_singular(dmc, info, θu, bc, -H, cc, llc, edge)
            end
            bad = Base.invokelatest(_kink_foreach_part, singular, dm, info, θu, const_cache, llc, b, mix)
            any(bad) || continue
        end
        append!(ids, info_ids())
    end
    who(ids) = "$(length(ids)) individual(s) ($(get_primary_id(dm)): $(join(first(ids, 10), ", "))$(length(ids) > 10 ? ", ..." : ""))"
    isempty(flat_ids) ||
        @warn "$(label): at the estimate the log joint density of $(who(flat_ids)) is nearly flat at the empirical Bayes mode in some direction of the random effects (smallest eigenvalue of -H relative to the random-effect prior precision below $(_FLAT_MODE_TOL)). The Gaussian approximation can be inaccurate there, and with it the objective and the estimates. With few random effects per individual, quadrature is an option: `fit_model(dm, GHQuadrature(); theta_0_untransformed = get_params(res; scale = :untransformed))` goes on from this estimate."
    isempty(ids) && return false
    why = ghq ?
        "The quadrature nodes are spread by this curvature, so no `level` is accurate near such points, and the optimizer can stop on one." :
        "The Laplace objective grows without bound towards such points, so the optimizer can stop on one, and the Gaussian approximation is not reliable near it. GHQuadrature spreads its nodes by the same curvature and does not help there."
    @warn "$(label): at the estimate the empirical Bayes mode of $(who(ids)) is at or near a point where it splits into several modes: its curvature is almost cancelled there (smallest eigenvalue of -H relative to the random-effect prior precision below $(_SINGULAR_MODE_TOL)). $(why) The fit is marked as not converged; refit from other starting values or with SAEM."
    return true
end

@once function _fit_laplace_family(
        dm::DataModel, method, hmode::_HessMode, args, fit_kwargs,
        validate_post_transform::V;
        nan_recovery::Symbol,
        allow_bbo::Bool,
        constants::NamedTuple, constants_re::NamedTuple, penalty::NamedTuple,
        ode_args::Tuple, ode_kwargs::NamedTuple,
        serialization::SciMLBase.EnsembleAlgorithm, rng::AbstractRNG,
        theta_0_untransformed::Union{Nothing, ComponentArray},
        store_data_model::Bool, extra_objective = nothing
    ) where {V}
    _validate_re_ad_compatible(dm, string(nameof(typeof(method))))
    cells = _update_schedule(method) === :all ? _cell_data_model(dm, hmode) : nothing
    # hidden from inference: this function would be compiled for the cells too, 2 s in every first fit
    cells === nothing || return _rare(_fit_cells)(
        cells, dm, method, hmode, args, fit_kwargs, validate_post_transform; nan_recovery, allow_bbo, constants,
        constants_re, penalty, ode_args, ode_kwargs, serialization, rng, theta_0_untransformed,
        store_data_model, extra_objective
    )::FitResult
    fe = get_fixed(get_model(dm))
    layout = free_parameter_layout(
        fe; constants = constants,
        theta0_untransformed = theta_0_untransformed
    )
    free_names = layout.free_names
    inv_transform = layout.inv_transform

    validate_post_transform(dm)
    outer_ad = _laplace_outer_ad(method.adtype)
    outer_ad === nothing || _require_enzyme_backend(outer_ad)

    inner_opts = _resolve_inner_options(method.inner, dm)
    multistart_opts = _resolve_multistart_options(method.multistart, inner_opts)

    _, batch_infos, const_cache = _build_re_chart_batch_infos(dm, constants_re; logs = true)
    ll_cache = _with_foce(
        build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true
        ), _foce_of(hmode)
    )
    n_batches = length(batch_infos)
    method isa Laplace && _warn_nonsmooth_fallback(
        dm, batch_infos,
        theta_0_untransformed === nothing ? get_θ0_untransformed(fe) : theta_0_untransformed,
        const_cache, ll_cache, "Laplace"
    )
    isempty(free_names) && return _laplace_family_evaluate(
        dm, method, hmode, args, fit_kwargs, batch_infos, const_cache, ll_cache,
        inner_opts, multistart_opts; extra_objective, rng, serialization, store_data_model
    )
    Tθ = eltype(layout.θ0_free_t)
    ebe_cache = _init_laplace_eval_cache(n_batches, Tθ)
    ebe_cache.batch_threading = _batch_threading(method)
    ebe_cache.recheck = false
    ws = _warm_starts(method)
    ws === nothing || (ebe_cache.warm = [Float64[] for _ in 1:n_batches])
    mb = _minibatch_state(_update_schedule(method), n_batches, rng)
    # The ref lets the post-solve full-data evaluation switch mini-batching off.
    mb_ref = Ref{Union{Nothing, typeof(mb)}}(mb)

    θ0_free_t = layout.θ0_free_t
    axs_free = layout.axs
    axs_full = layout.axs_full
    θ_const_t_vec = layout.θ_const_t_vec
    free_idx = layout.free_idx
    has_penalty = !isempty(keys(penalty))
    # Optional user-supplied objective term, a function of the natural-scale θu.
    # Mirrors `penalty` exactly: added to both obj_only and obj_grad, no-op when
    # `extra_objective === nothing` (default) so existing fits are unaffected.
    has_extra = extra_objective !== nothing
    T0 = eltype(θ0_free_t)
    obj_cache = _LaplaceObjCache{T0, ComponentArray}(
        nothing,
        T0(Inf),
        ComponentArray(zeros(T0, length(θ0_free_t)), axs_free),
        false
    )

    # #674: the modes of the lowest objective evaluated, kept with its θ, so the post-fit
    # check can start from the modes the optimizer accepted (not with warm starts or mini-batches).
    recording = Ref(ws === nothing && mb === nothing)
    best_obj = Ref(Inf)
    best_θ = Ref(Float64[])
    best_modes = Ref{Any}(nothing)
    function record_best!(θt_free, obj)
        (recording[] && obj isa Float64 && obj < best_obj[]) || return nothing
        bsc = ebe_cache.bstar_cache
        best_obj[] = obj
        best_θ[] = Vector{Float64}(θt_free)
        best_modes[] = [bsc.has_bstar[bi] ? copy(bsc.b_star[bi]) : nothing for bi in eachindex(bsc.b_star)]
        return nothing
    end

    # Infeasible points are reported as a large FINITE value, not `Inf`. A line search cannot
    # interpolate through a non-finite function value - `BackTracking(order = 3)` fits a cubic
    # through its trial values - so it abandons the search instead of shrinking the step, and the
    # optimizer stops at iteration 1 with a descent step still available. Measured on pheno: the
    # `Inf` return stops five different gradient optimizers dead, while a finite wall reaches
    # BOBYQA's optimum exactly. Anchored on the last feasible objective so it is always well
    # above anything attainable, whatever the model's scale.
    wall_ref = Ref{Union{Nothing, T0}}(nothing)
    finite_seen = Ref(false)     # also by a gradient call, which leaves the wall alone
    function _infeasible(::Type{T}) where {T}
        return wall_ref[] === nothing ? T(1.0e10) :
            T(wall_ref[] + abs(wall_ref[]) + 1.0e6)
    end

    # The optimizer works on the preconditioned offset z; everything downstream of these two
    # maps stays on the transformed θ scale.
    θ0_pc, s_pc, _θt_from_z, _z_from_θt = _precondition_maps(
        get_model(dm), free_names, θ0_free_t, axs_free, _precondition_on(method)
    )

    function obj_only(z, p)
        θt_free = _θt_from_z(z)
        cached_obj = _laplace_obj_cache_lookup_obj(
            obj_cache, θt_free, method.cache.theta_tol
        )
        cached_obj !== nothing && return cached_obj
        T = eltype(θt_free)
        θt_full = _merge_free_into_full(θ_const_t_vec, free_idx, θt_free, axs_full)
        θu = inv_transform(θt_full)
        obj = _laplace_objective_only(
            dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
            inner = inner_opts,
            hessian = method.hessian,
            cache_opts = method.cache,
            multistart = multistart_opts,
            rng = rng,
            serialization = serialization,
            hmode = hmode,
            minibatch = _minibatch_current!(mb_ref[])
        )
        isfinite(obj) && has_penalty && (obj += _penalty_value(θu, penalty))
        isfinite(obj) && has_extra && (obj += extra_objective(θu))
        !isfinite(obj) && return _infeasible(T)
        finite_seen[] = true
        obj isa T0 && (wall_ref[] = obj)
        _laplace_obj_cache_set_obj!(obj_cache, θt_free, obj)
        record_best!(θt_free, obj)
        return obj
    end

    # A second-order optimizer asks for the Hessian where it has just had the gradient, so the
    # gradient keeps its modes, factors and first derivatives for it (laplace_hess.jl). Only from
    # the first such request on: NLopt marks gradient methods as second-order too.
    second_order = SciMLBase.requireshessian(method.optimizer)
    keep_hess = Ref(false)
    # for the restart check after the solve: the last gradient on the natural scale and its point
    last_grad_u = Ref{Any}(nothing)

    function obj_grad(z, p)
        θt_free = _θt_from_z(z)
        θt_vec = θt_free
        cached = _laplace_obj_cache_lookup(obj_cache, θt_vec, method.cache.theta_tol)
        if cached !== nothing
            return cached
        end
        T = eltype(θt_free)
        infT = convert(T, Inf)
        θt_full = _merge_free_into_full(θ_const_t_vec, free_idx, θt_free, axs_full)
        θu = inv_transform(θt_full)
        obj, grad_full, bstars = _laplace_objective_and_grad(
            dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
            inner = inner_opts,
            hessian = method.hessian,
            cache_opts = method.cache,
            multistart = multistart_opts,
            rng = rng,
            serialization = serialization,
            hmode = hmode,
            minibatch = _minibatch_current!(mb_ref[]),
            outer_ad = outer_ad,
            keep_hess = keep_hess[]
        )
        !isfinite(obj) && return (infT, ComponentArray(zeros(T, length(θt_free)), axs_free))
        grad_u = grad_full
        if has_penalty
            # The objective includes the penalty, so the analytic gradient must too
            # (mirrors focei.jl; the :fd recovery below already differentiates
            # `obj_only`, which is penalized).
            obj += _penalty_value(θu, penalty)
            grad_u = grad_u .+ ForwardDiff.gradient(x -> _penalty_value(x, penalty), θu)
        end
        if has_extra
            # Same treatment as the penalty: value into both objectives, gradient
            # into the analytic gradient (the :fd recovery differentiates obj_only,
            # which already includes the extra term).
            obj += extra_objective(θu)
            isfinite(obj) || return (infT, ComponentArray(zeros(T, length(θt_free)), axs_free))
            grad_u = grad_u .+ ForwardDiff.gradient(extra_objective, θu)
        end
        last_grad_u[] = (θt_free, grad_u)
        finite_seen[] = true
        grad_t_ca = apply_inv_jacobian_T(inv_transform, θt_full, grad_u)
        grad_free = similar(θt_free)
        for name in free_names
            setproperty!(grad_free, name, getproperty(grad_t_ca, name))
        end
        any(isnan, grad_free) || record_best!(θt_free, obj)   # :fd below moves the modes
        if any(isnan, grad_free)
            if nan_recovery === :fd
                for i in eachindex(grad_free)
                    ε = max(1.0e-5, 1.0e-5 * abs(θt_free[i]))
                    θp = copy(θt_free)
                    θp[i] += ε
                    θm = copy(θt_free)
                    θm[i] -= ε
                    # one-sided next to an infeasible point (`obj_only` returns the wall there)
                    fp = obj_only(_z_from_θt(θp), nothing)
                    okp = fp < _infeasible(T)
                    fm = obj_only(_z_from_θt(θm), nothing)
                    okm = fm < _infeasible(T)
                    grad_free[i] = okp && okm ? (fp - fm) / (2ε) : okp ? (fp - obj) / ε :
                        okm ? (obj - fm) / ε : zero(T)
                end
            elseif nan_recovery !== :nan
                # :backtrack (default): report the point as infeasible, with a zero gradient
                return (infT, ComponentArray(zeros(T, length(θt_free)), axs_free))
            end
            # :nan — no recovery; the NaN gradient is passed to the optimizer unchanged
        end
        _laplace_obj_cache_set_obj_grad!(obj_cache, θt_free, obj, grad_free)
        return (obj, grad_free)
    end

    # Hessian for a second-order optimizer, exact as in Wald UQ. Finite differences of the
    # gradient for mini-batches, for outcomes with a kink, and where the exact one is missing.
    θu_from_z(z) = inv_transform(_merge_free_into_full(θ_const_t_vec, free_idx, _θt_from_z(z), axs_full))
    hess_extra = has_penalty || has_extra ?
        θu -> (has_penalty ? _penalty_value(θu, penalty) : 0.0) + (has_extra ? extra_objective(θu) : 0.0) : nothing
    use_fd = Ref{Union{Nothing, Bool}}(mb_ref[] === nothing ? nothing : true)
    told_hess = Ref(false)
    function outer_hess(z, p)
        x = collect(Float64, z)
        use_fd[] === nothing &&
            (use_fd[] = _any_nonsmooth_outcome(dm, batch_infos, θu_from_z(x), const_cache, ll_cache))
        if !use_fd[]
            keep_hess[] = true
            # The gradient at x leaves what the Hessian needs. Its cached result does not serve
            # when an infeasible trial point has replaced that state.
            st = ebe_cache.hess_state
            st !== nothing && st.θ == θu_from_z(x) || (obj_cache.has_grad = false)
            obj_grad(x, p)
            H, reason = _laplace_outer_hess(
                hess_extra, θu_from_z, x, dm, batch_infos, const_cache, ll_cache, ebe_cache;
                serialization = serialization, hmode = hmode
            )
            H === nothing || return H
            told_hess[] || @info "Laplace/FOCEI: no exact Hessian for the optimizer at a point; finite differences of the gradient are used there. Reported once per fit." reason
            told_hess[] = true
            keep_hess[] = false
        end
        return _hessian_fd_from_grad(
            zz -> s_pc .* collect(obj_grad(zz, p)[2]), x;
            abs_step = 1.0e-4, rel_step = 1.0e-3, max_tries = 8
        )
    end
    # `KrylovTrustRegion` asks for products with the Hessian, several at one point
    hess_at = Ref((Float64[], zeros(0, 0)))
    function hess_vec(Hv, z, v, p)
        z == hess_at[][1] || (hess_at[] = (collect(Float64, z), outer_hess(z, p)))
        return mul!(Hv, hess_at[][2], v)
    end

    optf = OptimizationFunction(
        _ErasedObjective(obj_only),
        method.adtype;
        grad = _ErasedGradient(
            (G, z, p) -> begin
                # chain rule for θt = θt0 + s .* z
                G .= s_pc .* obj_grad(z, p)[2]
            end
        ),
        # A second-order optimizer would otherwise get the AD Hessian of `obj_only`, which
        # holds the EB modes fixed. Only for such optimizers, so the default
        # OptimizationFunction type matches the precompile workload (#408).
        hess = second_order ?
            _ErasedGradient((H, z, p) -> (H .= outer_hess(z, p))) : nothing,
        hv = second_order ? _ErasedGradient(hess_vec) : nothing,
        # Without `fg`, Optimization.jl builds a fused AD `fg!` by differentiating
        # `obj_only` and ignores `grad` (Optim's line search and every Optimisers rule
        # call it), so the analytic marginal gradient would go unused.
        fg = _ErasedValueGradient(
            (G, z, p) -> begin
                obj, g = obj_grad(z, p)
                G .= s_pc .* g
                # `obj_grad` reports infeasibility as `Inf`; return the same finite wall as
                # `obj_only` so the line search backtracks instead of giving up.
                return isfinite(obj) ? obj : _infeasible(typeof(obj))
            end
        ),
        hess_prototype = _hess_prototype(method.optimizer)
    )
    lb, ub, use_bounds, θ0_init = _resolve_optim_bounds(
        fe, free_names, θ0_free_t, method.optimizer, method.lb, method.ub, constants;
        ignore_model_bounds = method.ignore_model_bounds, allow_bbo = allow_bbo,
        method_label = "Laplace"
    )
    fit_bounds = _fit_bounds_by_name(fe, free_names, lb, ub, use_bounds, method.ignore_model_bounds)
    z0 = _z_from_θt(θ0_init)
    # Start repair (as in SAEM): at an infeasible start (e.g. an RE scale that is invalid
    # at θ0) every evaluation returns the wall and the fit ends at once. Move the start
    # along the transformed-scale segment toward the model's declared initial values,
    # θ(λ) = λ θ0 + (1 - λ) θ_decl for λ = 1/2, ..., 2^-8, 0, and use the first feasible
    # point. Feasible starts are untouched. Not with `warm_starts = AcceptedWarmStarts(...)`,
    # whose initial multistart is the user's chosen mechanism for a start that is not usable.
    ws === nothing && let f0 = obj_only(z0, nothing)
        if !isfinite(f0) || f0 >= _infeasible(typeof(f0))
            θd = free_parameter_layout(fe; constants = constants).θ0_free_t
            use_bounds && (θd = _clamp_inside.(θd, lb, ub))
            for λ in (0.5 .^ (1:8)..., 0.0)
                zλ = _z_from_θt(λ .* θ0_init .+ (1 - λ) .* θd)
                fλ = obj_only(zλ, nothing)
                if isfinite(fλ) && fλ < _infeasible(typeof(fλ))
                    @warn "Laplace: the objective is not finite at the given start; moved the start toward the model's declared initial values (λ = $(λ))."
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
    drop_caches! = _LaplaceMinibatchInvalidate(obj_cache, ebe_cache)
    function invalidate!()
        hess_at[] = (Float64[], zeros(0, 0))   # the Hessian of the old modes or mini-batch
        return drop_caches!()
    end
    solve_kwargs = _minibatch_solve_kwargs(
        method.optim_kwargs, opt_use, mb, invalidate!
    )
    chain_cb = nothing
    # Optimization.jl wraps Optim.jl methods without native bounds in Fminbox, where `maxiters`
    # limits the barrier rounds.
    fminbox = opt_use isa OptimizationOptimJL.Optim.Fminbox || (
        use_bounds && opt_use isa OptimizationOptimJL.Optim.AbstractOptimizer && !(
            opt_use isa Union{
                OptimizationOptimJL.Optim.AbstractConstrainedOptimizer, OptimizationOptimJL.Optim.ParticleSwarm,
            }
        )
    )
    fminbox_rounds = Ref(1)
    last_z = Ref{Any}(nothing)
    iter_keys = fminbox ? (:maxiters, :outer_iterations) : (:maxiters, :iterations)
    maxit = get(solve_kwargs, :maxiters, get(solve_kwargs, :iterations, nothing))
    if ws !== nothing
        θu_of(z) = inv_transform(
            _merge_free_into_full(θ_const_t_vec, free_idx, _θt_from_z(z), axs_full)
        )
        function drop_bstar_derived!()   # b* moved at the cached θ
            _reset_obj_cache!(obj_cache)
            hc = ebe_cache.hess_cache
            hc !== nothing && fill!(hc.last_valid, false)
            gc = ebe_cache.grad_cache
            gc.last_valid !== nothing && fill!(gc.last_valid, false)
            ebe_cache.hess_state = nothing
            hess_at[] = (Float64[], zeros(0, 0))
            return nothing
        end
        # First warm starts: the modes at the start point, from the default start.
        obj_only(z0, nothing)
        if ws.initial_multistart && _laplace_accepted_multistart!(
                ebe_cache, dm, batch_infos, θu_of(z0), const_cache, ll_cache, inner_opts, ws;
                from_default = true, progress = multistart_opts.progress
            )
            drop_bstar_derived!()
        end
        _commit_warm!(ebe_cache)
        last_ms = Ref(0)
        raises = zeros(Int, n_batches)
        refresh_ok = _supports_refresh(opt_use)
        function at_accepted!(state, iters_done)
            z = state.u
            θu = θu_of(z)
            θc = ebe_cache.θ_cache
            if fminbox   # a round starts at the end point of the one before
                fminbox_rounds[] += z == last_z[]
                last_z[] = copy(z)
            end
            # The optimizer may accept a point other than the last evaluated one.
            if θc === nothing || length(θc) != length(θu) || _maxabsdiff(θu, θc) != 0
                _reset_obj_cache!(obj_cache)
                obj_only(z, nothing)
            end
            k = ws.multistart_every
            action = false
            if k !== nothing && state.iter > 0 && state.iter % k == 0 && state.iter != last_ms[]
                last_ms[] = state.iter
                # not `state.objective`: under Fminbox it includes the barrier term
                f_old = ws.refresh ? obj_only(z, nothing) : NaN
                b_star = ebe_cache.bstar_cache.b_star
                b_old = copy.(b_star)
                changed = _laplace_accepted_multistart!(
                    ebe_cache, dm, batch_infos, θu, const_cache, ll_cache, inner_opts, ws;
                    progress = multistart_opts.progress, raises = raises
                )
                changed && drop_bstar_derived!()
                if changed && ws.refresh
                    f_new = obj_only(z, nothing)
                    wall = _infeasible(T0)
                    raised = f_new - f_old > _MODE_RAISE_TOL * _weight_scale(dm)
                    # ponytail: every batch changed here counts, not only those whose own term rose
                    raised && (raises .+= b_star .!= b_old)
                    if f_new >= wall && f_old < wall
                        foreach(bi -> _laplace_store_bstar!(ebe_cache, bi, b_old[bi]), eachindex(b_old))
                        drop_bstar_derived!()
                    elseif refresh_ok
                        action = :refresh
                    elseif raised && (fminbox || maxit === nothing || iters_done < maxit)
                        action = true
                        last_z[] = nothing
                    end
                end
            end
            _commit_warm!(ebe_cache)
            return action
        end
        chain_cb = _AcceptedWarmCallback(at_accepted!, get(solve_kwargs, :callback, nothing))
        solve_kwargs = merge(solve_kwargs, (; callback = chain_cb))
    end
    solve_lbfgs(p, kw) = try
        Optimization.solve(p, opt_use; kw...)
    catch err
        e = _nl_unwrap_exception(err)   # threaded batches wrap it in a TaskFailedException
        _is_forwarddiff_dual_methoderror(e) || rethrow(err)
        # #465: the analytic outer gradient is ForwardDiff-based whatever `adtype` is.
        throw(_not_forwarddiff_error(method, e))
    end
    # The two phases of newton_end.jl belong to the default; an optimizer or solve keywords of the
    # user run as they are. A quadratic model does not hold at a kink.
    two_phase = method.optimizer === _default_lbfgs() &&
        method.optim_kwargs == _outer_default_optim_kwargs(method.optimizer, (; maxiters = 1000)) &&
        !use_bounds && mb === nothing && ws === nothing && length(z0) <= _NE_MAX_DIM &&
        !_re_kink_possible(dm) && !_any_nonsmooth_outcome(dm, batch_infos, θu_from_z(z0), const_cache, ll_cache)
    hessians = Ref(_NE_HESSIANS)
    # the second phase also evaluates points for its Hessian and steps that it rejects
    function fg_trial(G, z)
        recording[] = false
        return try
            optf.fg(G, z, nothing)
        finally
            recording[] = true
        end
    end
    solve_once(p, kw) = two_phase ? _newton_end_solve(
            (cb, u) -> solve_lbfgs(SciMLBase.remake(p; u0 = u), merge(kw, (; callback = cb))),
            fg_trial, Vector{Float64}(p.u0), kw.maxiters, hessians[],
            (z, f) -> record_best!(_θt_from_z(z), f), _weight_scale(dm)
        ) : solve_lbfgs(p, kw)
    _iters = _outer_iterations
    # The outer solve and its iterations, with the restarts `AcceptedWarmStarts` asks for (#731).
    function solve_from(p)
        t0 = time()
        s = solve_once(p, solve_kwargs)
        n = _iters(s)
        while chain_cb !== nothing && chain_cb.restart !== nothing
            z = chain_cb.restart
            chain_cb.restart = nothing
            used = fminbox ? fminbox_rounds[] - 1 : coalesce(n, 0)   # the round goes on
            s = solve_once(
                SciMLBase.remake(p; u0 = z), _chain_kwargs(solve_kwargs, iter_keys, used, time() - t0)
            )
            n += _iters(s)
        end
        return s, n
    end
    sol, niter = solve_from(prob)

    # Final full-data evaluation at θ̂ (#322). The optimizer's last evaluation need not be
    # at `sol.u` (Optim keeps the state of a rejected line-search trial), and a
    # warm-started inner solve returns as soon as it meets its own stopping tolerance
    # (often at iteration 0), so the cached EB modes carry the residual of whichever θ was
    # tried last. Dropping the warm state re-solves the modes cold at θ̂, so `eb_modes`,
    # the reported objective and the diagnostic below all describe the fitted model. It
    # also covers mini-batched objectives (per-selection) and optimizers that only call
    # the fused AD objective (Optimisers.jl rules), which never evaluate it in Float64 and
    # would otherwise look like an infeasible fit.
    mb_ref[] = nothing
    obj_z(z) = obj_only(z, nothing)
    function grad_z(z)
        o, gr = obj_grad(z, nothing)
        # `obj_grad` reports a NaN gradient (:backtrack) as Inf where `obj_only` is finite.
        return isfinite(o) ? s_pc .* gr : fill(NaN, length(gr))
    end
    gap_noise = n_batches * Float64(inner_opts.grad_tol)^2
    # The wall that `obj_only` returns at an infeasible point is for the line search only.
    feasible(o) = o < _infeasible(T0)
    function cold_obj!(z, accepted = nothing)
        bsc = ebe_cache.bstar_cache
        tracked = [bsc.has_bstar[bi] ? copy(bsc.b_star[bi]) : nothing for bi in eachindex(bsc.b_star)]
        invalidate!()
        fill!(bsc.has_bstar, false)
        ebe_cache.warm = nothing   # AcceptedWarmStarts: the final solve is cold too
        ebe_cache.recheck = true
        o = obj_only(z, nothing)
        all(isnothing, ebe_cache.power) || return feasible(o) ? o : T0(Inf)
        # The mode is the maximizer of log f: where the cold solve ended below the mode the
        # optimizer tracked, solve again from that one (#646).
        θu = resolve_fitted_parameters(layout, _θt_from_z(z)).untransformed
        llc = ll_cache isa AbstractVector ? first(ll_cache) : ll_cache
        lf(bi, b) = _laplace_logf_batch(dm, batch_infos[bi], θu, b, const_cache, llc)
        scale = _weight_scale(dm)   # loops over all individuals: once, not per batch
        tol(lc) = _warm_cold_tol(lc, scale, 0.0)
        kept = if feasible(o)
            ka = accepted !== nothing && _keep_better_modes!(bsc.b_star, accepted, lf, tol)
            _keep_better_modes!(bsc.b_star, tracked, lf, tol) || ka
        else   # not finite with the cold modes: from all those of the optimizer
            _keep_better_modes!(bsc.b_star, something(accepted, tracked), lf, Returns(-Inf))
        end
        if kept
            foreach(empty!, bsc.pred_θ)   # start from these modes, not from an extrapolated one
            invalidate!()
            o = obj_only(z, nothing)
        end
        return feasible(o) ? o : T0(Inf)
    end
    function evaluate(sol, niter)
        local seen, fitted, warm_obj, held, converged, reasons, accepted   # not the variables of the enclosing function
        recording[] = false   # the probes below are not iterates
        # false: the optimizer saw a constant, also if the solve from new modes below is finite
        seen = finite_seen[]
        accepted = best_θ[] == Vector{Float64}(_θt_from_z(sol.u)) ? best_modes[] : nothing
        fitted = resolve_fitted_parameters(layout, _θt_from_z(sol.u))
        # the objective the optimizer saw at θ̂, before the probes below move the warm state
        warm_obj = mb === nothing && wall_ref[] !== nothing ? obj_only(sol.u, nothing) : NaN
        # Runs before the cold re-solve below, which discards the probe's warm EB state.
        held = _HeldLogs()   # a round that a restart replaces does not warn
        reasons = String[]   # why `converged` is false (#646), kept with the round
        converged = Logging.with_logger(held) do
            c = seen && sol.retcode == SciMLBase.ReturnCode.Success
            wall_ref[] === nothing || (
                c = _postfit_converged(
                    c, string(nameof(typeof(method))), dm, opt_use; niter = niter,
                    f = mb === nothing ? obj_z : nothing, g = grad_z, z = sol.u,
                    lb = use_bounds ? lb_z : nothing, ub = use_bounds ? ub_z : nothing,
                    θt_start = θ0_free_t, θt_hat = fitted.transformed, stalled = _ls_stalled(sol),
                    reasons = reasons
                )
            )
            _foce_of(hmode) && wall_ref[] !== nothing && _warn_foce_flat(grad_z, z0, sol.u, θ0_free_t)
            c
        end
        converged || sol.retcode == SciMLBase.ReturnCode.Success || pushfirst!(
            reasons, "optimizer return code $(sol.retcode)" *
                (_ls_stalled(sol) ? " (the line search found no step)" : "")
        )
        seen || push!(reasons, "the objective was infeasible at every parameter the optimizer tried")
        return (; sol, niter, seen, fitted, converged, warm_obj, held, reasons, accepted, final_obj = cold_obj!(sol.u, accepted))
    end
    # An end of the second phase that the check after the fit does not accept: LBFGS goes on alone.
    unfinished(r) = two_phase && hessians[] > 0 && r.seen && !r.converged && r.sol.retcode == SciMLBase.ReturnCode.Success
    # the optimizer saw no finite value, and the new modes give one
    late(r) = mb === nothing && !r.seen && isfinite(r.final_obj)
    stale(r) = ws === nothing && (unfinished(r) || late(r) || _stale_modes(r.warm_obj, r.final_obj, dm; noise = gap_noise))
    # Laplace (#639): the exact-Hessian objective falls without bound towards modes that
    # split, so a lower value is kept only where no mode of the round is near such a point
    # (the modes in `ebe_cache` are those of the round just evaluated).
    function usable(r)
        hmode isa _ExactHess || return true
        singular = with_logger(NullLogger()) do
            _warn_singular_modes(
                ebe_cache, dm, batch_infos, r.fitted.untransformed, const_cache, ll_cache, ""
            )
        end
        return !singular
    end
    function resolve(r)
        unfinished(r) && (hessians[] = 0)
        recording[] = true
        best_obj[] = Inf
        local s, n = solve_from(SciMLBase.remake(prob; u0 = r.sol.u))
        return s, r.niter + n
    end
    # equal up to the noise of the objective, and only the new round is converged
    tie(new, r) = new.converged && !r.converged &&
        new.final_obj - r.final_obj <= _warm_cold_tol(r.final_obj, dm, gap_noise)
    # the modes at the kept estimate again, and the objective at them
    restore(r, niter) = merge(r, (; niter, final_obj = cold_obj!(r.sol.u, r.accepted)))
    cov_specs = filter(s -> s.name in free_names, inv_transform.specs)
    cov_targets = Ref{Any}(nothing)
    function cov_restart_start(r)
        isfinite(r.final_obj) || return nothing
        r.sol.retcode in (SciMLBase.ReturnCode.MaxIters, SciMLBase.ReturnCode.MaxTime) && return nothing
        θt, θu = r.fitted.transformed, r.fitted.untransformed
        cov_targets[] === nothing &&
            (cov_targets[] = _cov_targets(dm, θu, Dict(s.name => s.kind for s in inv_transform.specs)))
        any(s -> s.kind in _FULL_COV_KINDS, cov_specs) || any(t -> t isa Vector, cov_targets[]) || return nothing
        # the check of convergence has mostly left the gradient at the estimate
        θt_free = _θt_from_z(r.sol.u)
        if last_grad_u[] === nothing || last_grad_u[][1] != θt_free
            obj_cache.has_grad = false
            isfinite(obj_grad(r.sol.u, nothing)[1]) || return nothing
        end
        function project(θ)
            use_bounds || return θ
            out = copy(θ)
            free = copy(θt_free)
            foreach(n -> setproperty!(free, n, getproperty(θ, n)), free_names)
            free .= _clamp_inside.(free, lb, ub)
            foreach(n -> setproperty!(out, n, getproperty(free, n)), free_names)
            return out
        end
        resolution() = _cov_resolution(
            dm, cov_targets[], batch_infos, ebe_cache.bstar_cache.b_star, θu, const_cache,
            ll_cache isa AbstractVector ? first(ll_cache) : ll_cache, hmode, ebe_cache.hess_cache
        )
        θnew = try
            _cov_restart(
                cov_specs, cov_targets[], resolution, layout.transform, inv_transform, project, θt, θu,
                last_grad_u[][2], 0.01 * _weight_scale(dm), !r.converged
            )
        catch err
            _is_numeric_error(err) || rethrow()
            nothing   # a covariance without a Cholesky factor: the fit stays as it is
        end
        θnew === nothing && return nothing
        foreach(n -> setproperty!(θt_free, n, getproperty(θnew, n)), free_names)
        return _z_from_θt(θt_free)
    end
    # Solve again from the moved covariances, as long as that lowers the objective.
    function cov_restart_rounds(r)
        for _ in 1:_COV_RESTART_ROUNDS
            local modes = copy.(ebe_cache.bstar_cache.b_star)   # of `r`, for a restart that is dropped
            local z = cov_restart_start(r)
            z === nothing && break
            hessians[] = _NE_HESSIANS
            recording[] = true
            best_obj[] = Inf
            local s, n = solve_from(SciMLBase.remake(prob; u0 = z))
            local new = _stale_mode_rounds(evaluate, resolve, stale, restore, s, r.niter + n, usable, tie)
            # an equal objective can belong to an SD that ran away in a flat direction
            local gain = r.final_obj - new.final_obj
            local clear = gain > 0.005 * _weight_scale(dm)
            (clear || (gain > 0 && new.converged && !r.converged)) && usable(new) ||
                return restore(merge(r, (; accepted = modes)), new.niter)
            r = new
            clear || break
        end
        return r
    end
    fit_end = _stale_mode_rounds(evaluate, resolve, stale, restore, sol, niter, usable, tie)
    ws !== nothing || mb !== nothing || (fit_end = cov_restart_rounds(fit_end))
    (; sol, niter, seen, fitted, converged, warm_obj, final_obj, held, reasons) = fit_end
    _release_logs(held)
    unconverged(r) = (push!(reasons, r); converged = false)

    # No feasible point was ever reached, so `sol.objective` is the infeasibility wall
    # and not a fit; the flat wall otherwise lets the optimizer report success (#247).
    infeasible_fit = wall_ref[] === nothing
    infeasible_fit || isfinite(final_obj) || unconverged("the objective is not finite at the estimate")
    # laplace_power.jl expands at a mean; the empirical Bayes estimates are modes.
    if any(!isnothing, ebe_cache.power)
        fill!(ebe_cache.bstar_cache.has_bstar, false)
        _laplace_get_bstar!(
            ebe_cache, dm, batch_infos, fitted.untransformed, const_cache, ll_cache;
            optimizer = inner_opts.optimizer, optim_kwargs = inner_opts.kwargs, adtype = inner_opts.adtype,
            grad_tol = inner_opts.grad_tol, multistart = multistart_opts, rng = rng,
            serialization = serialization, edge = true
        )
    end
    # Post-hoc EBE diagnostic (#311): the whole approximation rests on these modes.
    infeasible_fit || _warn_ebe_grad_tol(
        ebe_cache, dm, batch_infos, fitted.untransformed, const_cache, ll_cache,
        inner_opts.grad_tol; label = string(nameof(typeof(method))), hmode = hmode
    )
    (!seen || !isfinite(final_obj)) &&
        _warn_nonfinite_fit(dm, fitted.untransformed, string(nameof(typeof(method))); moved = seen)
    # Modes on a support edge (#525): a note where the one-sided approximation is used,
    # not converged where it could not be applied.
    no_edge = infeasible_fit || !_edge_possible(dm)
    no_edge || !Base.invokelatest(
        _edge_postfit, ebe_cache, dm, batch_infos, fitted.untransformed, const_cache, ll_cache,
        inner_opts.grad_tol, string(nameof(typeof(method)))
    ) || unconverged("an empirical Bayes mode lies on a support edge where the one-sided approximation does not apply")
    # Modes near an edge where the density is a power with exponent near 0 (#609).
    no_edge || Base.invokelatest(
        _warn_edge_power, ebe_cache, dm, batch_infos, fitted.untransformed, const_cache, ll_cache, hmode,
        string(nameof(typeof(method)))
    )
    # Modes at a kink of a random-effect density (#595, #607): a note where the integral is
    # split, a warning where it is not.
    infeasible_fit || !_re_kink_possible(dm) || !Base.invokelatest(
        _re_kink_postfit, string(nameof(typeof(method))), dm, batch_infos, fitted.untransformed,
        ebe_cache.bstar_cache.b_star, const_cache, ll_cache; ghq = false
    ) || unconverged("an empirical Bayes mode lies at a kink of a random-effect density, or a mixture random effect is not integrated by component")
    _warn_warm_cold_gap(
        warm_obj, final_obj, dm, string(nameof(typeof(method))); noise = gap_noise
    ) && unconverged("the objective differs between the empirical Bayes modes tracked during the fit and those solved afresh at the estimate")
    # FOCEI/FOCE: the Fisher curvature has no singular surface
    hmode isa _ExactHess && !infeasible_fit && isfinite(final_obj) && _warn_singular_modes(
        ebe_cache, dm, batch_infos, fitted.untransformed, const_cache, ll_cache,
        string(nameof(typeof(method))); flat = true
    ) && unconverged("an empirical Bayes mode is near a point where it splits (-H close to singular)")
    summary = FitSummary(
        final_obj,
        !infeasible_fit && converged,
        fitted,
        infeasible_fit ?
            "The Laplace objective was infeasible at every parameter tried. Check starting values, and whether a bounded-support random-effect distribution puts empirical Bayes estimates outside its support." :
            NamedTuple()
    )
    diagnostics = FitDiagnostics(
        (;), (optimizer = method.optimizer,), (retcode = sol.retcode,), NamedTuple()
    )
    raw = hasproperty(sol, :original) ? sol.original : sol
    # `sol.u` is the preconditioned offset z, not θ (provenance only — the fitted
    # parameters live in `summary`, and serialization keeps just this vector).
    # EB modes are stored on the natural scale (simplex and log-normal REs are solved in a chart).
    infeasible_fit || _best_part_modes!(ebe_cache, dm, batch_infos, fitted.untransformed, const_cache, ll_cache)
    eb_modes = ebe_cache.bstar_cache.b_star
    any(info -> any(_is_chart, get_re_info(info)), batch_infos) && (
        eb_modes = [
            _natural_from_chart(batch_infos[bi], eb_modes[bi]) for bi in eachindex(batch_infos)
        ]
    )
    result = FrequentistREResult(sol, final_obj, niter, raw, (; not_converged = reasons), eb_modes)
    ebe_cache.hess_state = nothing   # `sol` holds the cache
    return FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, args,
        _with_data_fingerprint(merge(fit_kwargs, (; fit_bounds = fit_bounds)), dm, store_data_model)
    )
end

# The second start of `Laplace` (`second_start`): one more fit from the start of `first`, moved.
@once function _laplace_second_start(dm::DataModel, method::Laplace, args, kw::NamedTuple, first::FitResult)
    fe = get_fixed(get_model(dm))
    θ0 = get(kw, :theta_0_untransformed, nothing)
    layout = free_parameter_layout(fe; constants = get(kw, :constants, NamedTuple()), theta0_untransformed = θ0)
    # Not where an iteration or time limit ended the fit (Optim.jl's return code does not say so), and
    # not for learned functions: their weights have no such neighbourhood of good starts, and a
    # second fit is long.
    raw = get_raw(first)
    limited = get_diagnostics(first).convergence.retcode in (SciMLBase.ReturnCode.MaxIters, SciMLBase.ReturnCode.MaxTime) ||
        coalesce(get_iterations(first), 0) >= get(method.optim_kwargs, :maxiters, Inf) ||
        (hasproperty(raw, :stopped_by) && get(raw.stopped_by, :time_limit, false) === true)
    skip = isempty(layout.free_names) || limited ||
        any(p -> p isa Union{NNParameters, SoftTreeParameters, SplineParameters, NPFParameter}, values(get_params(fe)))
    skip && return first
    # after the first fit, so that a fit that converges draws as without this option
    u = rand(get(kw, :rng, _default_rng()), length(layout.θ0_free_t))
    θt = layout.θ0_free_t .+ log(5) .* (2 .* u .- 1)
    θ1 = layout.inv_transform(_merge_free_into_full(layout.θ_const_t_vec, layout.free_idx, θt, layout.axs_full))
    second, logs = try
        _ghq_held(() -> Base.invokelatest(_fit_model, dm, method, args...; kw..., theta_0_untransformed = θ1))
    catch err
        err isa InterruptException && rethrow()
        @info "Laplace: the fit did not converge, and a second fit from a moved start failed. The first fit is returned." exception = err
        return first
    end
    o1, o2, conv = get_objective(first), get_objective(second), get_converged(second)
    # an equal end that is converged is the better one
    used = isfinite(o2) && (!isfinite(o1) || o2 < o1 || (conv && o2 - o1 <= _warm_cold_tol(o1, dm, 0.0)))
    @info "Laplace: the fit did not converge (objective $(o1)), so it was repeated once from a moved start (objective $(o2), $(conv ? "converged" : "not converged")). The fit with the lower objective, the $(used ? "second" : "first") one, is returned; see `get_notes(res).second_start`."
    used && _ghq_replay(logs)
    res = used ? second : first
    second_start = (;
        used, theta_0 = θ1, objectives = (o1, o2), converged = (false, conv),
        iterations = (get_iterations(first), get_iterations(second)),
    )
    return _with_fields(
        res, (;
            result = _with_result(get_result(res); notes = merge(get_notes(res), (; second_start))),
            fit_kwargs = merge(get_fit_kwargs(res), (; theta_0_untransformed = θ0)),
        )
    )
end

# Every fixed effect in `constants` (#645): the fit's objective at those values (cold inner
# modes, `extra_objective` included; fit_model drops penalties on constants), no optimizer.
function _laplace_family_evaluate(
        dm::DataModel, method, hmode::_HessMode, args, fit_kwargs, batch_infos,
        const_cache, ll_cache, inner_opts, multistart_opts;
        extra_objective, rng::AbstractRNG,
        serialization::SciMLBase.EnsembleAlgorithm, store_data_model::Bool
    )
    θ0 = copy(get_θ0_untransformed(get_fixed(get_model(dm))))
    θu = symmetrize_psd_parameters(dm, apply_constants!(θ0, fit_kwargs.constants))
    label = string(nameof(typeof(method)))
    ebe_cache = _init_laplace_eval_cache(length(batch_infos), Float64)
    ebe_cache.batch_threading = _batch_threading(method)
    obj = _laplace_objective_only(
        dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
        inner = inner_opts, hessian = method.hessian, cache_opts = method.cache,
        multistart = multistart_opts, rng = rng, serialization = serialization, hmode = hmode
    )
    extra_objective === nothing || (obj += extra_objective(θu))
    # laplace_power.jl expands at a mean; the empirical Bayes estimates are modes.
    if any(!isnothing, ebe_cache.power)
        fill!(ebe_cache.bstar_cache.has_bstar, false)
        _laplace_get_bstar!(
            ebe_cache, dm, batch_infos, θu, const_cache, ll_cache;
            optimizer = inner_opts.optimizer, optim_kwargs = inner_opts.kwargs, adtype = inner_opts.adtype,
            grad_tol = inner_opts.grad_tol, multistart = multistart_opts, rng = rng,
            serialization = serialization, edge = true
        )
    end
    isfinite(obj) ? _warn_ebe_grad_tol(
            ebe_cache, dm, batch_infos, θu, const_cache, ll_cache, inner_opts.grad_tol; label = label, hmode = hmode
        ) : _warn_nonfinite_fit(dm, θu, label)
    isfinite(obj) && _re_kink_possible(dm) && Base.invokelatest(
        _warn_mix_unsplit, label, dm, batch_infos, θu, ebe_cache.bstar_cache.b_star, const_cache, ll_cache; ghq = false
    )
    isfinite(obj) && _best_part_modes!(ebe_cache, dm, batch_infos, θu, const_cache, ll_cache)
    eb_modes = [
        _natural_from_chart(batch_infos[bi], ebe_cache.bstar_cache.b_star[bi])
            for bi in eachindex(batch_infos)
    ]
    return build_fit_result(
        dm, method, θu; kind = :frequentist_re, objective = obj, iterations = 0,
        eb_modes = eb_modes, optimizer = method.optimizer,
        store_data_model = store_data_model, fit_args = args, fit_kwargs = fit_kwargs
    )
end

@inline _laplace_value(x) = x
# Recursive: a Hessian pass hands down Dual-over-Dual, and peeling one level only
# still leaves a `Float64(::Dual)` for the caller.
@inline _laplace_value(x::ForwardDiff.Dual) = _laplace_value(ForwardDiff.value(x))

function _laplace_floatize(θ::ComponentArray)
    eltype(θ) === Float64 && return θ
    vals = map(_laplace_value, θ)
    return ComponentArray(Float64.(vals), getaxes(θ))
end

function _with_eb_modes(result::FrequentistREResult, eb_modes)
    return FrequentistREResult(
        result.solution, result.objective, result.iterations,
        result.raw, result.notes, eb_modes
    )
end

# -------------------------------------------------------------------------------------
# One-pass derivatives of the log-determinant gradient (`_laplace_grad_batch`).
# -------------------------------------------------------------------------------------

# θ- and b-derivatives of F(θ, b) = [∇_b log f; vech(H)] for the curvature H of the
# Laplace expansion (H as `inner_curvature` returns it), from ONE nested AD pass each.
# Returns (Gθ = ∂∇_b log f/∂θ, Jθ = ∂vech(H)/∂θ, Hex = exact Hessian ∂∇_b log f/∂b
# (symmetrized), Jb = ∂vech(H)/∂b), or `nothing`, and then `_laplace_grad_batch`
# differentiates gradient and curvature separately. Methods: exact Hessian here,
# FisherInformationCurvature in focei.jl; other curvatures take the separate passes.
_onepass_logdet_derivatives(::AbstractCurvature, args...; kwargs...) = nothing

function _onepass_logdet_derivatives(
        ::ExactHessianCurvature, dm::DataModel, batch_info::REBatchInfo, θ, b,
        const_cache::REConstantsCache, cache::_LLCache, tctx; split = nothing,
        prior_cols::Bool = true, ysplit = nothing
    )
    # value, gradient and Hessian of log f in b from one second-order pass; the value row
    # gives the envelope term ∂ log f/∂θ from the same θ pass (`with_logf`). `cb` is the
    # (default) ForwardDiff chunk for b, passed in so the config type is static.
    function F(θv, bv, tc, cb)
        T = promote_type(eltype(θv), eltype(bv))
        f = bw -> _laplace_logf_batch(dm, batch_info, θv, bw, const_cache, cache; tctx = tc)
        res = ForwardDiff.DiffResults.HessianResult(similar(bv, T))
        cfg_b = ForwardDiff.HessianConfig(f, res, bv, cb, _nl_tag(_TagOnePassFb(), bv, θv))
        res = ForwardDiff.hessian!(res, f, bv, cfg_b, Val(false))
        return vcat(
            ForwardDiff.DiffResults.value(res), ForwardDiff.DiffResults.gradient(res),
            _vech(ForwardDiff.DiffResults.hessian(res))
        )
    end
    # DE models: the (θ[o], b) level innermost in the call order (`_onepass_J_x_inner`),
    # so the ODE solve can compress it (`_ode_dual_compress`, common.jl)
    Jx = (
            get_de(get_model(dm)) === nothing || eltype(θ) !== Float64 ||
            eltype(b) !== Float64
        ) ? nothing :
        o -> _onepass_J_x_inner(dm, batch_info, θ, b, const_cache, cache, o)
    return _onepass_from_F(
        F, dm, batch_info, θ, b, const_cache, cache, tctx; with_logf = true, split = split,
        Jx = Jx, prior_cols = prior_cols, ysplit = ysplit
    )
end

# `_onepass_logdet_derivatives` of a DE model with ∂H contracted: `Jθ` and `Jb` have the one
# row tr(W ∂H), W = (U'U)⁻¹; with an empty `U` they have all rows vech ∂H.
function _onepass_trace_derivatives(
        dm::DataModel, batch_info::REBatchInfo, θ, b, const_cache, cache, U::Matrix{Float64}, split
    )
    w = Float64[]
    if !isempty(U)
        V = inv(UpperTriangular(U))
        w = _vech_weights!(resize!(w, _ntri(length(b))), V * V')
    end
    return _onepass_from_F(
        nothing, dm, batch_info, θ, b, const_cache, cache, nothing; with_logf = true, split = split,
        Jx = o -> _onepass_J_x_inner(dm, batch_info, θ, b, const_cache, cache, o, U, w), w = w
    )
end

# J = ∂[log f; ∇_b log f; vech ∇²_b log f]/∂(θ[o], b), the matrix `_onepass_from_F` gets
# from `ForwardDiff.jacobian` of F, with the nesting reversed: two outer passes over a
# shift β of b (second order in b) around an inner gradient over x = (θ[o], b). The
# innermost call is the outermost dual level, so the ODE solve sees the n = no + nb
# partials of x on its OUTER level, where `_ode_dual_compress` reduces them to the few DE
# parameters that depend on x (e.g. n = 8 -> 3); in the original order that level is the
# innermost one and cannot be compressed. Same function (log f at θ(x), x_b + (β - b);
# x_b + (β - b) == b exactly in Float64), same derivatives, one model solve.
# With `U` and `w`: the one row w'vech(∇²_b log f) instead of vech ∇²_b log f, from the columns
# of U⁻¹ (w = vech weights of (U'U)⁻¹) or, when a solve along one of them fails, from the array.
# With both empty: all rows, from one solve per entry of vech ∇²_b log f.
function _onepass_J_x_inner(
        dm::DataModel, batch_info::REBatchInfo, θ, b, const_cache, cache, o, U = nothing, w = nothing
    )
    try
        nb = length(b)
        k = 1 + nb
        if U !== nothing
            all_rows = isempty(U)
            V1 = V2 = all_rows ? Matrix(1.0I, nb, nb) : Matrix(inv(UpperTriangular(U)))
            if all_rows   # `_vech` order
                V1 = V1[:, [a for c in 1:nb for a in 1:c]]
                V2 = V2[:, [c for c in 1:nb for _ in 1:c]]
            end
            Jd = _fd(
                _onepass_dir_kernel, dm, batch_info, θ, b, const_cache, cache, o, V1, V2,
                ForwardDiff.Chunk(length(o) + nb)
            )::Union{Nothing, Matrix{Float64}}
            m = size(V1, 2)
            if Jd !== nothing
                VtG, D = Jd[2:(1 + m), :], Jd[(2 + m):end, :]
                all_rows && return vcat(Jd[1:1, :], VtG[[_ntri(a) for a in 1:nb], :], D)
                return vcat(Jd[1:1, :], U' * VtG, sum(D; dims = 1))
            end
        end
        J = __onepass_J_x_inner(dm, batch_info, θ, b, const_cache, cache, o)
        return w === nothing || isempty(w) ? J : vcat(J[1:k, :], w' * J[(k + 1):end, :])
    catch err
        _is_forwarddiff_dual_methoderror(err) || rethrow(err)
        alg = get_solver_config(get_model(dm)).alg
        throw(
            ArgumentError(
                "Laplace needs third-order ForwardDiff derivatives through the ODE solve, " *
                    "which failed with ODE solver $(nameof(typeof(alg))) ($(_brief_error_message(err))). " *
                    "Some solvers do not support this (e.g. Rosenbrock23, whose Jacobian reuse is Float64-typed); " *
                    "if the solver is the cause, use Rodas5P() or AutoTsit5(Rodas5P(); dtfac = 1) via set_solver_config, or FOCEI."
            )
        )
    end
end

__onepass_J_x_inner(dm::DataModel, batch_info::REBatchInfo, θ, b, const_cache, cache, o) = _fd(
    _onepass_J_x_kernel, dm, batch_info, θ, b, const_cache, cache, o,
    ForwardDiff.Chunk(length(o) + length(b)), ForwardDiff.Chunk(b)
)::Matrix{Float64}

function _onepass_J_x_kernel(
        dm::DataModel, batch_info::REBatchInfo, θ, b, const_cache, cache, o,
        cx::ForwardDiff.Chunk, cb::ForwardDiff.Chunk
    )
    no, nb = length(o), length(b)
    n = no + nb
    m1 = n + 1
    x0 = vcat(θ[o], b)
    function Gx(β)      # [log f; ∇_x log f] at the shift β
        δ = β .- b
        g = x -> _laplace_logf_batch(
            dm, batch_info, _theta_with(θ, o, view(x, 1:no)), view(x, (no + 1):n) .+ δ,
            const_cache, cache; tctx = nothing
        )
        xT = convert(Vector{eltype(β)}, x0)
        cfg_g = ForwardDiff.GradientConfig(
            g, xT, cx, _nl_tag(_TagJxG(), xT, θ, b)
        )
        r = ForwardDiff.gradient!(
            ForwardDiff.DiffResults.GradientResult(similar(xT)), g, xT, cfg_g, Val(false)
        )
        return vcat(ForwardDiff.DiffResults.value(r), ForwardDiff.DiffResults.gradient(r))
    end
    function A(β)       # [Gx; vec ∂_β Gx]
        cfg_gx = ForwardDiff.JacobianConfig(
            Gx, β, cb, _nl_tag(_TagJxGx(), β, θ, b)
        )
        r = ForwardDiff.jacobian!(
            ForwardDiff.DiffResults.JacobianResult(similar(β, m1), β), Gx, β, cfg_gx,
            Val(false)
        )
        return vcat(ForwardDiff.DiffResults.value(r), vec(ForwardDiff.DiffResults.jacobian(r)))
    end
    bv = Vector{Float64}(b)
    cfg_a = ForwardDiff.JacobianConfig(
        A, bv, cb, _nl_tag(_TagJxA(), bv, θ)
    )
    res = ForwardDiff.jacobian!(
        ForwardDiff.DiffResults.JacobianResult(zeros(m1 * (nb + 1)), bv), A, bv, cfg_a,
        Val(false)
    )
    Av = ForwardDiff.DiffResults.value(res)
    # A solve that fails with these Duals has the value -Inf and no partials: the gradient is
    # unknown (`nan_recovery`), not zero.
    isfinite(Av[1]) || return fill(NaN, 1 + nb + _ntri(nb), n)
    B = ForwardDiff.DiffResults.jacobian(res)
    # Av[m1*a + 1 + i] = ∂²log f/∂β_a∂x_i;  B[m1*a + 1 + i, c] = ∂³log f/∂β_c∂β_a∂x_i
    J = Matrix{Float64}(undef, 1 + nb + _ntri(nb), n)
    @inbounds for i in 1:n
        J[1, i] = Av[1 + i]
        for a in 1:nb
            J[1 + a, i] = Av[m1 * a + 1 + i]
        end
        r = 1 + nb
        for c in 1:nb, a in 1:c          # `_vech` order: H[a, c], a <= c
            r += 1
            J[r, i] = B[m1 * a + 1 + i, c]
        end
    end
    return J
end

# ∂[log f; u_k'∇_b log f; u_k'(∇²_b log f)v_k]/∂(θ[o], b) for the columns u_k of V1 and v_k of V2:
# one gradient over x = (θ[o], b) of log f(θ(x), x_b + ε₁ u_k + ε₂ v_k) per k. Its ε₁ part is
# ∂(u_k'∇_b log f)/∂x, its ε₁ε₂ part ∂(u_k'(∇²_b log f)v_k)/∂x. The dual numbers have
# 4(n + 1) entries instead of (nb + 1)²(n + 1) and x is again the outer level of the solve.
function _onepass_dir_kernel(
        dm::DataModel, batch_info::REBatchInfo, θ, b, const_cache, cache, o, V1, V2,
        cx::ForwardDiff.Chunk
    )
    no, nb, m = length(o), length(b), size(V1, 2)
    n = no + nb
    x0 = vcat(θ[o], b)
    T1 = typeof(_nl_tag(_TagJxA(), x0, θ))
    D1 = ForwardDiff.Dual{T1, Float64, 1}
    T2 = typeof(ForwardDiff.Tag(_TagJxGx(), D1))
    ε1 = ForwardDiff.Dual{T2}(ForwardDiff.Dual{T1}(0.0, 1.0), ForwardDiff.Dual{T1}(0.0, 0.0))
    ε2 = ForwardDiff.Dual{T2}(ForwardDiff.Dual{T1}(0.0, 0.0), ForwardDiff.Dual{T1}(1.0, 0.0))
    xT = convert(Vector{typeof(ε1)}, x0)
    J = zeros(1 + 2m, n)
    for k in 1:m
        δ = ε1 .* view(V1, :, k) .+ ε2 .* view(V2, :, k)
        g = x -> _laplace_logf_batch(
            dm, batch_info, _theta_with(θ, o, view(x, 1:no)), view(x, (no + 1):n) .+ δ,
            const_cache, cache; tctx = nothing
        )
        cfg = ForwardDiff.GradientConfig(g, xT, cx, _nl_tag(_TagJxG(), xT, θ, b))
        res = ForwardDiff.gradient!(
            ForwardDiff.DiffResults.GradientResult(similar(xT)), g, xT, cfg, Val(false)
        )
        # a failed solve has zero partials: its term would be missing without a trace
        isfinite(ForwardDiff.DiffResults.value(res)) || return nothing
        G = ForwardDiff.DiffResults.gradient(res)
        for i in 1:n
            v, d2 = ForwardDiff.value(G[i]), ForwardDiff.partials(G[i], 1)
            J[1, i] = ForwardDiff.value(v)
            J[1 + k, i] = ForwardDiff.partials(v, 1)
            J[1 + m + k, i] = ForwardDiff.partials(d2, 1)
        end
    end
    return J
end

# Result of `_onepass_from_F` (concrete field types, so `_laplace_grad_batch` stays
# statically dispatched behind the kernel's function barrier).
struct _OnePassDerivs
    Gθ::Matrix{Float64}
    Jθ::Matrix{Float64}
    Hex::Matrix{Float64}
    Jb::Matrix{Float64}
    grad_logf::Union{Nothing, Vector{Float64}}
    g::Union{Nothing, Vector{Float64}}   # ∇_b log f at b
end

# The θ pass gets no θ-context: a cached prior Hessian is constant in θ only at the
# Float64 point. Fixed effects that appear only in random-effects distributions (not in
# `@formulas`, `@preDifferentialEquation`, `@DifferentialEquation`, `@initialDE`) move F
# only through the prior, so their columns come from the prior terms alone, without a
# model solve.
# `with_logf = true`: F's first row is log f itself, and `grad_logf` = ∂ log f/∂θ comes
# from the same θ pass (for the RE-only fixed effects from the RE prior, constant levels
# included); otherwise `grad_logf = nothing`. `split`: `(o, p)` of `_theta_split_obs_re`
# when the caller has it memoized. F is called as `F(θv, bv, tc, cb)` with `cb` the
# ForwardDiff chunk for b.
# `Jx`: `nothing`, or `o -> J` returning the (θ[o], b) Jacobian of F's rows directly
# (DE models, `_onepass_J_x_inner`); it is passed through the barrier and replaces the
# outer `ForwardDiff.jacobian` over F, so `cx` is then unused.
# `w`: with `Jx` only; its last row is w'vech(H) instead of vech(H).
# `prior_cols = false`: the θ[p] columns are left zero.
#
# ForwardDiff picks its default chunk from the input length at runtime, so configs built
# inside this kernel would make every AD call, and all the work on its results, a
# dynamic dispatch with boxed values. The default chunks are picked here and the kernel
# is entered once through a function barrier: same chunks, tags and arithmetic.
function _onepass_from_F(
        F, dm::DataModel, batch_info::REBatchInfo, θ, b, const_cache, cache, tctx;
        with_logf::Bool = false, split = nothing, Jx = nothing, prior_cols::Bool = true,
        ysplit = nothing, w = nothing
    )
    # Dual θ or b (an outer AD pass): the caller's eltype-generic separate passes
    (eltype(θ) === Float64 && eltype(b) === Float64) || return nothing
    o, p = split === nothing ? _theta_split_obs_re(dm, θ) : split
    ysplit === nothing || (o = setdiff(o, ysplit.w); p = setdiff(p, ysplit.w))
    ny = ysplit === nothing ? 0 : length(ysplit.y)
    cx = ForwardDiff.Chunk(length(o) + ny + length(b))
    cp = isempty(p) ? nothing : ForwardDiff.Chunk(length(p))
    return _fd(
        _onepass_kernel, F, dm, batch_info, θ, b, const_cache, cache, o, p,
        cx, ForwardDiff.Chunk(b), cp, with_logf, Jx, prior_cols, ysplit, w
    )::_OnePassDerivs
end

function _onepass_kernel(
        F::FF, dm::DataModel, batch_info::REBatchInfo, θ, b, const_cache, cache, o, p,
        cx::ForwardDiff.Chunk, cb::ForwardDiff.Chunk, cp, with_logf::Bool, Jx::JX,
        prior_cols::Bool = true, ys::YS = nothing, w = nothing
    ) where {FF, JX, YS}
    nb = length(b)
    nv = w === nothing || isempty(w) ? _ntri(nb) : 1
    k = with_logf ? 1 : 0
    # split (#406): x = (θ[o], y, b) with the weights (`ys.w`) out of `o`; the y columns
    # follow the θ columns
    ny = ys === nothing ? 0 : length(ys.y)
    nθ = length(θ)
    Jθ = Matrix{Float64}(undef, k + nb + nv, nθ + ny)
    # outcome-side θ and b differentiated together: one model solve instead of two
    no = length(o)
    J = if ys !== nothing
        gy = x -> begin
            θv = _theta_with(θ, o, view(x, 1:no))
            F(θv, x[(no + ny + 1):end], ys.ctx(θv, x[(no + 1):(no + ny)]), cb)
        end
        xy = vcat(θ[o], ys.y, b)
        cfg_y = ForwardDiff.JacobianConfig(gy, xy, cx, _nl_tag(_TagOnePassX(), xy, θ, b))
        ForwardDiff.jacobian(gy, xy, cfg_y, Val(false))
    elseif Jx === nothing
        gx = x -> F(_theta_with(θ, o, view(x, 1:no)), x[(no + 1):end], nothing, cb)
        xo = vcat(θ[o], b)
        cfg_x = ForwardDiff.JacobianConfig(gx, xo, cx, _nl_tag(_TagOnePassX(), xo, θ, b))
        ForwardDiff.jacobian(gx, xo, cfg_x, Val(false))
    else
        Jx(o)::Matrix{Float64}
    end
    Jθ[:, o] = view(J, :, 1:no)
    if ys !== nothing
        Jθ[:, ys.w] .= 0
        Jθ[:, (nθ + 1):end] = view(J, :, (no + 1):(no + ny))
        J = J[:, vcat(1:no, (no + ny + 1):size(J, 2))]
    end
    # `prior_cols = false`: the caller takes the θ[p] columns from reverse mode (#709)
    prior_cols || (Jθ[:, p] .= 0)
    if !isempty(p) && prior_cols
        prior(θv) = begin
            θr = _symmetrize_psd_params(θv, get_fixed(get_model(dm)))
            # one builder pass for the prior gradient, curvature and log-density
            tc, own = _prior_dists(dm, batch_info, θr, cache)
            lp = _FOCEIPriorLogf(dm, batch_info, θr, const_cache, cache, tc, own)
            tg = _nl_tag(_TagPriorLogfB(), b, θr)
            gcfg = ForwardDiff.GradientConfig(lp, b, cb, tg)
            hcfg = ForwardDiff.HessianConfig(lp, b, cb, tg)
            gh = vcat(
                ForwardDiff.gradient(lp, b, gcfg, Val(false)),
                _vech(ForwardDiff.hessian(lp, b, hcfg, Val(false)))
            )
            with_logf ? vcat(
                    _re_logpdf_batch(
                        dm, batch_info, θv, b, const_cache, cache; tctx = tc, own = own
                    ), gh
                ) : gh
        end
        gp = x -> prior(_theta_with(θ, p, x))
        xp = θ[p]
        cfg_p = ForwardDiff.JacobianConfig(gp, xp, cp, _nl_tag(_TagOnePassP(), xp, θ, b))
        Jp = ForwardDiff.jacobian(gp, xp, cfg_p, Val(false))
        Jθ[:, p] = w === nothing || isempty(w) ? Jp :
            vcat(Jp[1:(k + nb), :], w' * view(Jp, (k + nb + 1):size(Jp, 1), :))
    end
    Jb = J[:, (no + 1):end]
    Hex = Jb[(k + 1):(k + nb), :]
    return _OnePassDerivs(
        Jθ[(k + 1):(k + nb), :], Jθ[(k + nb + 1):end, :],
        (Hex + Hex') / 2, Jb[(k + nb + 1):end, :],
        with_logf ? Jθ[1, :] : nothing, with_logf ? Jb[1, :] : nothing
    )
end

# `_theta_split_obs_re(dm, θ)` memoized in a batch's gradient buffers: it depends only on
# the model and θ's axes (the key, compared with `===`), but rebuilds name sets and a
# ComponentArray, once per batch and gradient call without the memo.
function _onepass_split!(buf::_LaplaceGradBuffers, dm::DataModel, θ::ComponentArray)
    key = (get_model(dm), getaxes(θ))
    buf.split_key === key && return buf.split
    buf.split = _theta_split_obs_re(dm, θ)
    buf.split_key = key
    return buf.split
end

# Positions in θ of the outcome-side fixed effects (`o`) and of those that enter only
# random-effects distributions (`p`).
function _theta_split_obs_re(dm::DataModel, θ::ComponentArray)
    o = _flat_positions(θ, _compute_obs_fe_syms(get_model(dm)))
    return o, setdiff(1:length(θ), o)
end

# θ with the entries at `idx` replaced by `x` (element type promoted to that of `x`).
function _theta_with(θ::ComponentArray, idx, x)
    θc = ComponentArray(convert.(promote_type(eltype(θ), eltype(x)), collect(θ)), getaxes(θ))
    θc[idx] = x
    return θc
end
