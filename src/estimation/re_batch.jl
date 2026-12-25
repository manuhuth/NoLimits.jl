# Shared random-effects batching, constant-RE caching, and per-individual η
# assembly. Used by every random-effects estimator (Laplace, FOCEI, SAEM, MCEM,
# GHQuadrature, the MH samplers, kernel) plus CV, prediction, and plotting — hence
# its own file rather than living inside laplace.jl.

using ComponentArrays

# `owner[ri][id]` is the individual that carries the support check of fixed level `id`
# (the first individual with that level; 0 for free levels). Fixed levels do not link
# batches, so one fixed level can sit in several batches; checking it only in the batch
# of its owner makes every sum over batches check it once.
struct REConstantsCache{M, S, V, O}
    is_const::M
    scalar_vals::S
    vector_vals::V
    owner::O
end
function _normalize_constants_re(
        dm::DataModel, constants_re::NamedTuple;
        strict::Bool = true, label::AbstractString = "constants_re"
    )
    isempty(constants_re) && return NamedTuple()
    re_names = get_re_names(dm.model.random.random)
    for k in keys(constants_re)
        k in re_names ||
            error("Unknown random effect $(k) in $(label). Random effects of this model: $(join(re_names, ", ")).")
    end
    isempty(re_names) && return NamedTuple()
    values = dm.re_group_info.values
    pairs = Pair{Symbol, Any}[]
    for re in re_names
        haskey(constants_re, re) || continue
        spec = getfield(constants_re, re)
        if spec isa NamedTuple || spec isa AbstractDict
            # Keep as-is; Base.pairs works for any key type. Avoid (; spec...)
            # which fails when keys are not Symbols (e.g. integer group levels).
        elseif spec isa Base.Iterators.Pairs
            spec = NamedTuple(spec)
        elseif spec isa Pair
            spec = NamedTuple((spec,))
        else
            error("$(label) for $(re) must be a NamedTuple of level => value.")
        end
        vals = getfield(values, re)
        dict = Dict{Any, Any}()
        col = getfield(get_re_groups(dm.model.random.random), re)
        for (k, v) in Base.pairs(spec)
            (v isa Number || v isa AbstractArray{<:Number}) && !all(isfinite, v) &&
                error("$(label) for $(re) level $(k) must be finite; got $(v).")
            matched = false
            for gv in vals
                if gv == k ||
                        (gv isa AbstractString && k isa Symbol && Symbol(gv) == k) ||
                        (gv isa Symbol && k isa AbstractString && Symbol(k) == gv)
                    dict[gv] = v
                    matched = true
                    break
                end
            end
            # `strict = false` (constants inherited from a fit, applied to other data)
            # skips a level this data lacks; the constant simply has nothing to pin.
            if !matched
                strict &&
                    error("$(label) for $(re) includes level $(k) not found in column $(col). The value must be present in that column.")
                @warn "$(label) for $(re) includes level $(k), which is absent from column $(col); ignoring it." maxlog = 1
            end
        end
        push!(pairs, re => dict)
    end
    return NamedTuple(pairs)
end

function _build_constants_cache(dm::DataModel, constants_re::NamedTuple)
    # Normalize here (idempotent) so callers holding the raw user-facing
    # `constants_re` — level keys as Symbols, data levels as Strings — still match.
    constants_re = _normalize_constants_re(dm, constants_re)
    cache = dm.re_group_info.laplace_cache
    cache === nothing && return REConstantsCache(
        BitVector[], Vector{Vector{Float64}}(), Vector{Vector{Vector{Float64}}}(),
        Vector{Vector{Int}}()
    )
    re_names = cache.re_names
    nre = length(re_names)
    is_const = Vector{BitVector}(undef, nre)
    scalar_vals = Vector{Vector{Float64}}(undef, nre)
    vector_vals = Vector{Vector{Vector{Float64}}}(undef, nre)
    for (ri, re) in enumerate(re_names)
        levels = cache.re_index[ri].levels
        is_const[ri] = falses(length(levels))
        if cache.is_scalar[ri]
            scalar_vals[ri] = Vector{Float64}(undef, length(levels))
            vector_vals[ri] = Vector{Vector{Float64}}(undef, 0)
        else
            scalar_vals[ri] = Float64[]
            vector_vals[ri] = Vector{Vector{Float64}}(undef, length(levels))
        end
    end
    for (ri, re) in enumerate(re_names)
        haskey(constants_re, re) || continue
        cmap = getfield(constants_re, re)
        idx_map = cache.re_index[ri].level_to_index
        for (k, v) in pairs(cmap)
            idx = get(idx_map, k, 0)
            idx == 0 &&
                error("constants_re for $(re) includes level $(k) not found in column $(getfield(get_re_groups(dm.model.random.random), re)). The value must be present in that column.")
            is_const[ri][idx] = true
            if cache.is_scalar[ri]
                v isa Number ||
                    error("constants_re for $(re) level $(k) must be a scalar number.")
                scalar_vals[ri][idx] = Float64(v)
            else
                v isa AbstractVector ||
                    error("constants_re for $(re) level $(k) must be a vector.")
                length(v) == cache.dims[ri] ||
                    error("constants_re for $(re) level $(k) must have length $(cache.dims[ri]).")
                vector_vals[ri][idx] = Float64.(v)
            end
        end
    end
    owner = [zeros(Int, any(m) ? length(m) : 0) for m in is_const]   # empty without a fixed level
    for i in eachindex(cache.ind_level_ids), ri in 1:nre
        for id in cache.ind_level_ids[i][ri]
            is_const[ri][id] && owner[ri][id] == 0 && (owner[ri][id] = i)
        end
    end
    return REConstantsCache(is_const, scalar_vals, vector_vals, owner)
end
@light function _build_re_batches(dm::DataModel, const_cache::REConstantsCache)
    cache = dm.re_group_info.laplace_cache
    cache === nothing && return dm.pairing
    re_names = cache.re_names
    isempty(re_names) && return dm.pairing
    n = length(dm.individuals)
    n == 0 && return PairingInfo(Int[], Vector{Vector{Int}}())
    uf = UnionFind(n)
    for ri in eachindex(re_names)
        const_mask = const_cache.is_const[ri]
        if cache.re_corr !== nothing && haskey(cache.re_corr, re_names[ri])
            any(const_mask) &&
                throw(ArgumentError("constants_re cannot fix levels of $(re_names[ri]): its levels are correlated (`re_correlation` of the DataModel)."))
            foreach(i -> _uf_union!(uf, i, 1), 2:n)
        end
        seen = zeros(Int, length(const_mask))
        for i in 1:n
            ids = cache.ind_level_ids[i][ri]
            for id in ids
                const_mask[id] && continue
                first = seen[id]
                if first != 0
                    _uf_union!(uf, i, first)
                else
                    seen[id] = i
                end
            end
        end
    end
    batch_ids = [_uf_find(uf, i) for i in 1:n]
    batches_dict = Dict{Int, Vector{Int}}()
    for i in 1:n
        push!(get!(batches_dict, batch_ids[i], Int[]), i)
    end
    batches = collect(values(batches_dict))
    sort!(batches, by = b -> length(b))
    return PairingInfo(_batch_positions!(batch_ids, batches), batches)
end

struct _REMap{L, M}
    levels::L
    level_to_index::M
end

# `dim`/`ranges` describe the coordinates of the flat batch vector, `nat_dim` the natural
# dimension of the random effect. They differ only in the ALR chart layout of the Laplace
# family (`_chart_batch_infos`), where a simplex RE takes `nat_dim - 1` coordinates.
struct RELevelInfo{A, R, P}
    map::A
    ranges::R
    reps::P
    dim::Int
    is_scalar::Bool
    nat_dim::Int
    chart::Symbol     # :none, :alr (simplex effects) or :log (LogNormal, MvLogNormal)
end
RELevelInfo(map, ranges, reps, dim::Int, is_scalar::Bool) =
    RELevelInfo(map, ranges, reps, dim, is_scalar, dim, :none)
const _REInfo = RELevelInfo
@inline _is_chart(info::RELevelInfo) = info.chart !== :none

"""
    REBatchInfo

Descriptor for one random-effect *batch* - the group of individuals tied together by shared
random-effect levels (transitive union-find). It carries the member individual indices, the
per-random-effect level structure, and the flat natural-scale batch dimension `n_b`. Build the
vector of batches with `build_re_batch_infos`; read one with `get_batch_individuals`,
`get_batch_re_info`, and `get_batch_re_dim`.
"""
struct REBatchInfo{B, R}
    inds::B
    re_info::R
    n_b::Int
end

"""
    build_re_batch_infos(dm, constants_re) -> (pairing, batch_infos, const_cache)

Group the individuals of `dm` into independent random-effect *batches* and return the batch
descriptors. Individuals sharing any random-effect level are placed in the same batch by a
transitive union-find, so distinct batches are statistically independent given the fixed
effects. `batch_infos` is a `Vector{REBatchInfo}`; `const_cache` is the `REConstantsCache` of
levels fixed through `constants_re` (pass `NamedTuple()` for none). This is the entry point for
walking the random-effect structure when assembling a custom estimator.
"""
@light function build_re_batch_infos(dm::DataModel, constants_re::Union{NamedTuple, AbstractDict})
    constants_re = _normalize_constants_re(dm, _as_namedtuple(constants_re))
    const_cache = _build_constants_cache(dm, constants_re)
    pairing = _build_re_batches(dm, const_cache)
    cache = dm.re_group_info.laplace_cache
    cache === nothing && return pairing, REBatchInfo[], const_cache
    re_names = cache.re_names
    isempty(re_names) && return pairing, REBatchInfo[], const_cache
    batch_infos = Vector{REBatchInfo}(undef, length(pairing.batches))
    # ponytail: one shared level→batch-local-index map per RE instead of a fresh
    # length-nlevels array per batch. Level ids partition across batches (union-find
    # groups every individual sharing a level), so batches fill disjoint slots and
    # never collide. Drops construction from O(n_batches × nlevels) to O(nlevels).
    shared_lti = [
        zeros(Int, length(cache.re_index[ri].levels))
            for ri in eachindex(re_names)
    ]
    for (bi, inds) in enumerate(pairing.batches)
        total_dim = 0
        re_info = Vector{_REInfo}(undef, length(re_names))
        for (ri, re) in enumerate(re_names)
            level_to_index = shared_lti[ri]
            levels = Int[]
            reps = Int[]
            for i in inds
                ids = cache.ind_level_ids[i][ri]
                for id in ids
                    const_cache.is_const[ri][id] && continue
                    if level_to_index[id] == 0
                        push!(levels, id)
                        push!(reps, i)
                        level_to_index[id] = length(levels)
                    end
                end
            end
            ranges = Vector{UnitRange{Int}}(undef, length(levels))
            dim = cache.dims[ri]
            is_scalar = cache.is_scalar[ri]
            for li in eachindex(levels)
                ranges[li] = (total_dim + 1):(total_dim + dim)
                total_dim += dim
            end
            map = _REMap(levels, level_to_index)
            re_info[ri] = _REInfo(map, ranges, reps, dim, is_scalar)
        end
        # Narrow `re_info` to a concrete eltype before storing it. The `undef`
        # scratch buffer above has the abstract `_REInfo` eltype, which makes
        # `REBatchInfo.re_info` abstract — so every `batch_info.re_info[ri]`
        # field access on the per-row EBE hot path (`_build_eta_ind_fast`,
        # `_laplace_logf_batch`, the grad/Hessian assembly) boxes and dynamic-
        # dispatches. All entries share one concrete type, so `identity.` narrows
        # the eltype with no data copy (same element objects); it auto-falls back to
        # an abstract eltype if a future config ever mixes element types. The outer
        # `batch_infos::Vector{REBatchInfo}` stays abstract on purpose (the
        # per-batch dispatch is amortized once per batch, and ~25 signatures across
        # the estimators annotate `::Vector{REBatchInfo}`).
        batch_infos[bi] = REBatchInfo(inds, identity.(re_info), total_dim)
    end
    return pairing, batch_infos, const_cache
end
const _build_re_batch_infos = build_re_batch_infos

# ── ALR chart of simplex random effects (Laplace family) ─────────────────────
# u_k = log(x_k / x_{d+1}), x = softmax([u; 0]). The Laplace-family inner problem runs in u;
# every other consumer of a batch vector keeps the natural layout.

# Writes x(u) for u = b[r] into vals[pos:(pos + length(r))]. Called through `_rare`:
# it compiles slowly for nested duals, and only simplex random effects need it.
function _alr_inverse!(vals::AbstractVector, pos::Int, b, r::UnitRange{Int})
    d = length(r)
    m = zero(eltype(vals))
    @inbounds for k in r
        m = max(m, b[k])
    end
    e0 = exp(-m)
    s = e0
    @inbounds for (j, k) in enumerate(r)
        e = exp(b[k] - m)
        vals[pos + j - 1] = e
        s += e
    end
    @inbounds for j in 1:d
        vals[pos + j - 1] /= s
    end
    @inbounds vals[pos + d] = e0 / s
    return vals
end

function _alr_inverse(u::AbstractVector)
    x = Vector{eltype(u)}(undef, length(u) + 1)
    return _alr_inverse!(x, 1, u, 1:length(u))
end

# log x(u), without forming x.
function _alr_logx(u::AbstractVector)
    m = max(zero(eltype(u)), maximum(u; init = zero(eltype(u))))
    lse = m + log(exp(-m) + sum(v -> exp(v - m), u; init = zero(eltype(u))))
    lx = Vector{typeof(lse)}(undef, length(u) + 1)
    @inbounds for k in eachindex(u)
        lx[k] = u[k] - lse
    end
    lx[end] = -lse
    return lx
end

_alr_forward(x::AbstractVector) = [log(x[k]) - log(x[end]) for k in 1:(length(x) - 1)]

const _SIMPLEX_RE_TYPES = (:MvLogitNormal, :Dirichlet)

# Chart dimension per random effect: natural dimension minus one for simplex REs.
function _chart_dims(dm::DataModel)
    cache = dm.re_group_info.laplace_cache
    types = get_re_types(dm.model.random.random)
    return [
        (!cache.is_scalar[ri] && cache.dims[ri] >= 2 && getfield(types, re) in _SIMPLEX_RE_TYPES) ?
            cache.dims[ri] - 1 : cache.dims[ri]
            for (ri, re) in enumerate(cache.re_names)
    ]
end

const _LOG_RE_TYPES = (:LogNormal, :MvLogNormal)
_has_log_chart(dm::DataModel) = any(in(_LOG_RE_TYPES), values(get_re_types(dm.model.random.random)))

# Whether some random effect is simplex-valued. Log-normal effects: `_has_log_chart`.
function _has_chart(dm::DataModel)
    cache = dm.re_group_info.laplace_cache
    cache === nothing && return false
    types = get_re_types(dm.model.random.random)
    for (ri, re) in enumerate(cache.re_names)
        !cache.is_scalar[ri] && cache.dims[ri] >= 2 &&
            getfield(types, re) in _SIMPLEX_RE_TYPES && return true
    end
    return false
end

# Chart per random effect. `logs`: LogNormal and MvLogNormal effects in log b, where their prior is
# Gaussian. For everything that belongs to the objective of Laplace and FOCEI; quadrature, VEM and
# the EM methods keep b.
function _chart_kinds(dm::DataModel, logs::Bool)
    cache = dm.re_group_info.laplace_cache
    types = get_re_types(dm.model.random.random)
    cdims = _chart_dims(dm)
    return Symbol[
        cdims[ri] != cache.dims[ri] ? :alr :
            logs && getfield(types, re) in _LOG_RE_TYPES ? :log : :none
            for (ri, re) in enumerate(cache.re_names)
    ]
end

# Writes the natural value of the chart coordinates u[r] into vals[pos:...].
@inline function _chart_inverse!(vals, pos::Int, u, r::UnitRange{Int}, chart::Symbol)
    if chart === :log
        @inbounds for (j, k) in enumerate(r)
            vals[pos + j - 1] = exp(u[k])
        end
    else
        _rare(_alr_inverse!)(vals, pos, u, r)
    end
    return vals
end

# Chart layout of a natural-layout batch: same levels and order, simplex REs on `nat_dim - 1`
# coordinates. Returns `info` itself when nothing changes.
function _chart_batch_info(info::REBatchInfo, cdims::Vector{Int}, kinds::Vector{Symbol})
    all(ri -> info.re_info[ri].chart === kinds[ri], eachindex(kinds)) && return info
    pos = 0
    re_info = map(eachindex(cdims)) do ri
        ninfo = info.re_info[ri]
        d = cdims[ri]
        ranges = Vector{UnitRange{Int}}(undef, length(ninfo.ranges))
        for li in eachindex(ranges)
            ranges[li] = (pos + 1):(pos + d)
            pos += d
        end
        RELevelInfo(ninfo.map, ranges, ninfo.reps, d, ninfo.is_scalar, ninfo.nat_dim, kinds[ri])
    end
    return REBatchInfo(info.inds, identity.(re_info), pos)
end

@once function _chart_batch_infos(dm::DataModel, infos::AbstractVector; logs::Bool = false)
    cache = dm.re_group_info.laplace_cache
    (cache === nothing || isempty(infos)) && return infos
    cdims, kinds = _chart_dims(dm), _chart_kinds(dm, logs)
    all(==(:none), kinds) && return infos
    return REBatchInfo[_chart_batch_info(info, cdims, kinds) for info in infos]
end
_chart_batch_info(dm::DataModel, info::REBatchInfo; logs::Bool = false) =
    only(_chart_batch_infos(dm, REBatchInfo[info]; logs))

# Chart-layout batch infos of the Laplace family (as `build_re_batch_infos`).
@once function _build_re_chart_batch_infos(dm::DataModel, constants_re; logs::Bool = false)
    pairing, infos, const_cache = build_re_batch_infos(dm, constants_re)
    return pairing, _chart_batch_infos(dm, infos; logs), const_cache
end

_natural_n_b(info::REBatchInfo) =
    sum(ri -> length(ri.ranges) * ri.nat_dim, info.re_info; init = 0)

# Batch vector of the chart layout `cinfo` on the natural layout (levels in the same order).
function _natural_from_chart(cinfo::REBatchInfo, u::AbstractVector)
    any(_is_chart, cinfo.re_info) || return u
    isempty(u) && return u
    b = Vector{eltype(u)}(undef, _natural_n_b(cinfo))
    pos = 0
    for ri in cinfo.re_info, r in ri.ranges
        if _is_chart(ri)
            _chart_inverse!(b, pos + 1, u, r, ri.chart)
        else
            copyto!(b, pos + 1, u, first(r), ri.nat_dim)
        end
        pos += ri.nat_dim
    end
    return b
end

# Inverse of `_natural_from_chart`. A vector that already has the chart length is returned.
function _chart_from_natural(cinfo::REBatchInfo, b::AbstractVector)
    any(_is_chart, cinfo.re_info) || return b
    # a log chart has the natural length: the caller must know the layout of b
    (isempty(b) || (length(b) == get_n_b(cinfo) && !any(ri -> ri.chart === :log, cinfo.re_info))) && return b
    length(b) == _natural_n_b(cinfo) ||
        error("Random-effect vector of length $(length(b)) does not match the batch (natural length $(_natural_n_b(cinfo))).")
    u = Vector{eltype(b)}(undef, get_n_b(cinfo))
    pos = 0
    for ri in cinfo.re_info, r in ri.ranges
        if ri.chart === :log
            for (j, k) in enumerate(r)
                u[k] = log(max(b[pos + j], zero(eltype(b))))   # outside the support: -Inf
            end
        elseif _is_chart(ri)
            lref = log(b[pos + ri.nat_dim])
            for (j, k) in enumerate(r)
                u[k] = log(b[pos + j]) - lref
            end
        else
            copyto!(u, first(r), b, pos + 1, ri.nat_dim)
        end
        pos += ri.nat_dim
    end
    return u
end

@inline function random_effect_value(info::RELevelInfo, level_id::Int, b)
    idx = info.map.level_to_index[level_id]
    idx == 0 && return nothing
    r = info.ranges[idx]
    # Only genuinely univariate REs collapse to a scalar value. A length-1
    # multivariate RE (e.g. 1-D MvNormal) must stay a 1-vector so that its
    # logpdf/mean operate on a vector.
    if info.is_scalar
        return b[first(r)]
    else
        return view(b, r)
    end
end
const _re_value_from_b = random_effect_value

"""
    build_eta_individual(dm, ind_idx, batch_info, b, const_cache, θ) -> ComponentArray

Assemble the natural-scale random-effect `ComponentArray` `η` for individual `ind_idx` from the
flat per-batch vector `b` (length `get_batch_re_dim(batch_info)`); levels fixed through
`const_cache` are spliced in. Use it to evaluate per-individual quantities from a batch-level
random-effect vector.
"""
function build_eta_individual(
        dm::DataModel,
        ind_idx::Int,
        batch_info::REBatchInfo,
        b,
        const_cache::REConstantsCache,
        θ::ComponentArray
    )
    cache = dm.re_group_info.laplace_cache
    template = cache.eta_template
    if template !== nothing
        return _build_eta_ind_fast(template, ind_idx, batch_info, b, const_cache, cache)
    end
    return _build_eta_ind_het(
        cache.eta_templates[ind_idx], ind_idx, batch_info, b, const_cache, cache
    )
end
const _build_eta_ind = build_eta_individual

# In-place variant for hot loops that evaluate many η per batch (e.g. one per
# quadrature node): writes into a caller-owned buffer and wraps it with the
# template axes. The returned ComponentArray aliases `vals`, so callers must
# consume it before the next call reuses the buffer.
function _build_eta_ind_fast!(
        vals::Vector{T},
        template::ComponentArray{Float64},
        ind_idx::Int,
        batch_info::REBatchInfo,
        b,
        const_cache::REConstantsCache,
        cache
    ) where {T}
    re_names = cache.re_names
    out_pos = 1
    for (ri, re) in enumerate(re_names)
        info = batch_info.re_info[ri]
        id = cache.ind_level_ids[ind_idx][ri][1]
        const_mask = const_cache.is_const[ri]
        if const_mask[id]
            if info.is_scalar
                @inbounds vals[out_pos] = T(const_cache.scalar_vals[ri][id])
                out_pos += 1
            else
                cv = const_cache.vector_vals[ri][id]
                d = info.nat_dim
                @inbounds for k in 1:d
                    vals[out_pos + k - 1] = T(cv[k])
                end
                out_pos += d
            end
        else
            b_idx = info.map.level_to_index[id]
            b_idx == 0 &&
                error("Missing random effect value for $(re) level $(cache.re_index[ri].levels[id]).")
            r = info.ranges[b_idx]
            if info.is_scalar
                @inbounds vals[out_pos] = info.chart === :log ? exp(b[first(r)]) : b[first(r)]
                out_pos += 1
            elseif _is_chart(info)
                _chart_inverse!(vals, out_pos, b, r, info.chart)
                out_pos += info.nat_dim
            else
                d = info.dim
                r_start = first(r)
                @inbounds for k in 1:d
                    vals[out_pos + k - 1] = b[r_start + k - 1]
                end
                out_pos += d
            end
        end
    end
    return ComponentArray(vals, getaxes(template))
end

# Fast path for `_build_eta_ind`: used when every individual has exactly one RE level
# per RE group (the common case, e.g. `column=:ID`). Avoids Pair{Symbol,Any}[] boxing
# by filling a flat Vector{T} and wrapping it with pre-computed axes.
function _build_eta_ind_fast(
        template::ComponentArray{Float64},
        ind_idx::Int,
        batch_info::REBatchInfo,
        b,
        const_cache::REConstantsCache,
        cache
    )
    vals = Vector{eltype(b)}(undef, length(template))
    return _build_eta_ind_fast!(
        vals, template, ind_idx, batch_info, b, const_cache, cache
    )
end

# Heterogeneous case (some individuals have several levels of an RE group, #582): fills
# the levels of each RE in `ind_level_ids` order into a flat buffer and wraps it with the
# individual's template, whose axes match the NamedTuple layout of one value per level.
function _build_eta_ind_het(
        template::ComponentArray{Float64},
        ind_idx::Int,
        batch_info::REBatchInfo,
        b,
        const_cache::REConstantsCache,
        cache
    )
    T = eltype(b)
    vals = Vector{T}(undef, length(template))
    pos = 1
    for (ri, re) in enumerate(cache.re_names)
        info = batch_info.re_info[ri]
        const_mask = const_cache.is_const[ri]
        for id in cache.ind_level_ids[ind_idx][ri]
            if const_mask[id]
                if info.is_scalar
                    vals[pos] = T(const_cache.scalar_vals[ri][id])
                    pos += 1
                else
                    cv = const_cache.vector_vals[ri][id]
                    for k in eachindex(cv)
                        vals[pos] = T(cv[k])
                        pos += 1
                    end
                end
            else
                b_idx = info.map.level_to_index[id]
                b_idx == 0 &&
                    error("Missing random effect value for $(re) level $(cache.re_index[ri].levels[id]).")
                r = info.ranges[b_idx]
                if info.is_scalar
                    vals[pos] = info.chart === :log ? exp(b[first(r)]) : b[first(r)]
                    pos += 1
                elseif _is_chart(info)
                    _chart_inverse!(vals, pos, b, r, info.chart)
                    pos += info.nat_dim
                else
                    for k in r
                        vals[pos] = b[k]
                        pos += 1
                    end
                end
            end
        end
    end
    return ComponentArray(vals, getaxes(template))
end

# ── Accessors for the RE-batch structs (used across the estimators) ───────────
@inline get_inds(info::REBatchInfo) = info.inds
@inline get_re_info(info::REBatchInfo) = info.re_info
@inline get_n_b(info::REBatchInfo) = info.n_b

@inline get_re_map(ri::_REInfo) = ri.map
@inline get_ranges(ri::_REInfo) = ri.ranges
@inline get_reps(ri::_REInfo) = ri.reps
@inline get_dim(ri::_REInfo) = ri.dim
@inline get_is_scalar(ri::_REInfo) = ri.is_scalar

@inline get_levels(m::_REMap) = m.levels
@inline get_level_to_index(m::_REMap) = m.level_to_index

# ── Public batch/level accessors (developer API; thin covers over the internals) ──
"""
    get_batch_individuals(batch_info) -> individual indices

Indices (into `get_individuals(dm)`) of the individuals belonging to `batch_info`.
"""
@inline get_batch_individuals(info::REBatchInfo) = get_inds(info)

"""
    get_batch_re_info(batch_info) -> Vector{RELevelInfo}

Per-random-effect level descriptors for `batch_info` (one `RELevelInfo` per random-effect name).
"""
@inline get_batch_re_info(info::REBatchInfo) = get_re_info(info)

"""
    get_batch_re_dim(batch_info) -> Int

Length of the flat natural-scale random-effect vector `b` for `batch_info`.
"""
@inline get_batch_re_dim(info::REBatchInfo) = get_n_b(info)
@inline get_re_levels(li::RELevelInfo) = get_levels(get_re_map(li))
@inline get_re_ranges(li::RELevelInfo) = get_ranges(li)
@inline get_re_reps(li::RELevelInfo) = get_reps(li)
@inline get_re_dim(li::RELevelInfo) = get_dim(li)
@inline get_re_is_scalar(li::RELevelInfo) = get_is_scalar(li)

# Lay per-batch candidate draws (`n_b × n` matrices, one per batch of `src_infos`) out on
# the batching `dst_infos`, whose free levels are a subset of those of `src_infos` (e.g. the
# SAEM final EBE pass, where `anneal_to_fixed` pins levels that linked individuals). Every
# free level is copied from the source batch that owns it. Source batches are independent
# given θ, so column `c` of the source batches covering one `dst` batch is a joint draw. A
# `dst` batch with a level that is fixed in `src` gets no candidates (empty matrix).
function _remap_batch_candidates(
        dm::DataModel, src_infos::Vector{REBatchInfo}, candidates::Vector,
        dst_infos::Vector{REBatchInfo}
    )
    src_batch = zeros(Int, length(get_individuals(dm)))
    for (s, info) in enumerate(src_infos), i in get_inds(info)
        src_batch[i] = s
    end
    out = Vector{Matrix{Float64}}(undef, length(dst_infos))
    for (d, info) in enumerate(dst_infos)
        out[d] = _remap_batch_candidate(info, src_batch, src_infos, candidates)
    end
    return out
end

function _remap_batch_candidate(info::REBatchInfo, src_batch, src_infos, candidates)
    none = Matrix{Float64}(undef, 0, 0)
    get_n_b(info) == 0 && return none
    ncols = typemax(Int)
    for (ri, li_info) in enumerate(get_re_info(info)), (li, id) in enumerate(get_re_levels(li_info))
        s = src_batch[get_re_reps(li_info)[li]]
        get_level_to_index(get_re_map(get_re_info(src_infos[s])[ri]))[id] == 0 && return none
        ncols = min(ncols, size(candidates[s], 2))
    end
    ncols == 0 && return none
    M = Matrix{Float64}(undef, get_n_b(info), ncols)
    for (ri, li_info) in enumerate(get_re_info(info)), (li, id) in enumerate(get_re_levels(li_info))
        s = src_batch[get_re_reps(li_info)[li]]
        src = get_re_info(src_infos[s])[ri]
        src_rows = get_re_ranges(src)[get_level_to_index(get_re_map(src))[id]]
        M[get_re_ranges(li_info)[li], :] .= view(candidates[s], src_rows, 1:ncols)
    end
    return M
end

export build_re_dists

# One-shot: build the RE distribution NamedTuple for one (θ, const_cov). For loops that build
# many dists at a fixed θ, hoist `create_random_effect_distribution(get_random(model))` once
# instead of calling this per iteration.
@inline function build_re_dists(model, θ, const_cov)
    return create_random_effect_distribution(get_random(model))(
        θ, const_cov, get_model_funs(model), get_helper_funs(model)
    )
end
