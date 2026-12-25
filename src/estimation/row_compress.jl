# FOCEI: log f, score and expected information of formula models summed row by row. A row is
# evaluated with one derivative direction per quantity it reads (`FormulasBundle.row_inputs`, a
# minimum cut found by `_row_cut`); the sums are expanded to the random effects by the chain rule
# once per individual. Same algebra as the compression of ODE solves (`_dual_seed`,
# `_dual_expand`, common.jl), but every count is known from types.
# shortcut: scalar row inputs, no ODE, no weights, at most 12 effects per batch; other models take
# the default path (`nothing`).
const _ROWC_RATIO = 0.8               # least reduction of the number of carried components

# 1: carries derivatives, 0: free of them, -1: not supported
_rowc_kind(::Type) = -1
_rowc_kind(::Type{<:ForwardDiff.Dual}) = 1
_rowc_kind(::Type{<:Union{AbstractFloat, Integer, AbstractString, Symbol, Nothing}}) = 0
_rowc_kind(::Type{<:AbstractArray{<:Union{AbstractFloat, Integer, AbstractString}}}) = 0

_rowc_levels(::Type) = ()
_rowc_levels(::Type{ForwardDiff.Dual{T, V, N}}) where {T, V, N} = ((T, N), _rowc_levels(V)...)
_rowc_on(::Type, ::Type) = false
_rowc_on(::Type{ForwardDiff.Dual{S, V, N}}, ::Type{T}) where {S, V, N, T} = S === T || _rowc_on(V, T)

# Per level (outermost first, down to the deepest that shrinks): (position of each input among the
# active ones or 0, number of active ones); `nothing` where the default is kept.
function _rowc_plan(T, X)
    ts = collect(X.parameters)
    kinds = map(_rowc_kind, ts)
    (any(==(-1), kinds) || !any(==(1), kinds)) && return nothing
    lv = _rowc_levels(T)
    pos = map(lv) do (tg, _)
        c = 0
        Tuple(k == 1 && _rowc_on(t, tg) ? (c += 1) : 0 for (t, k) in zip(ts, kinds))
    end
    m = map(p -> max(maximum(p), 1), pos)
    L = findlast(l -> m[l] < lv[l][2], eachindex(lv))
    L === nothing && return nothing
    full = prod(1 + lv[l][2] for l in 1:L)
    prod(1 + m[l] for l in 1:L) <= _ROWC_RATIO * full || return nothing
    return ntuple(l -> (pos[l], m[l]), L)
end

# (compressed inputs, level partials for `_dual_expand`) or `nothing`
@generated function _rowc_seed(xs::X, ::Type{T}) where {X <: Tuple, T}
    plan = _rowc_plan(T, X)
    plan === nothing && return :(nothing)
    dual = [_rowc_kind(t) == 1 for t in X.parameters]
    Ps = Any[]
    Tl = T
    for (l, (pos, _)) in enumerate(plan)
        val(j) = foldl((e, _) -> :(ForwardDiff.value($e)), 1:(l - 1); init = :(xT[$j]))
        act = findall(>(0), collect(pos))
        push!(
            Ps, isempty(act) ? :((zero(ForwardDiff.Partials{$(ForwardDiff.npartials(Tl)), $(ForwardDiff.valtype(Tl))}),)) :
                Expr(:tuple, [:(ForwardDiff.partials($(val(j)))) for j in act]...)
        )
        Tl = ForwardDiff.valtype(Tl)
    end
    return quote
        xT = ($([dual[j] ? :(convert(T, xs[$j])) : :(xs[$j]) for j in eachindex(dual)]...),)
        Ps = ($(Ps...),)
        lv = ($([:(($(plan[l][1]), Ps[$l])) for l in eachindex(plan)]...),)
        ms = ($([:(Val($(plan[l][2]))) for l in eachindex(plan)]...),)
        return (($([dual[j] ? :(_dual_seed(xT[$j], lv, ms, $j)) : :(xs[$j]) for j in eachindex(dual)]...),), Ps)
    end
end

# Values of the cut at (θ, η), `pre` the preDE values
@inline function _rowc_gather(ri::_RowInputs, θ, η, pre, const_cov, cache)
    h = ri.first === nothing ? (;) : ri.first(θ, η, pre, const_cov, cache.model_funs, cache.helpers)
    return __rowc_gather(ri, θ, η, pre, h)
end
@generated function __rowc_gather(::_RowInputs{RI}, θ, η, pre, h) where {RI}
    fe, re, pr, ho = RI
    q = QuoteNode
    return Expr(
        :tuple, [:(getproperty(θ, $(q(s)))) for s in fe]..., [:(_re_bind(η, Val($(q(s))))) for s in re]...,
        [:(getproperty(pre, $(q(s)))) for s in pr]..., [:(getproperty(h, $(q(s)))) for s in ho]...
    )
end

# Formula context with the inputs `xc`: the other values a row reads are recomputed from them, those that
# no row reads are `nothing`
@generated function _rowc_ctx(ri::_RowInputs{RI}, xc, ctx, const_cov) where {RI}
    fe, re, pr, ho, hall, again = RI
    nt(names, vals) = :(NamedTuple{$(Tuple(names))}(($(vals...),)))
    k = 0
    take(names) = [:(xc[$(k += 1)]) for _ in names]
    f, r, p, h = take(fe), take(re), take(pr), take(ho)
    stored = map(hall) do s
        (i = findfirst(==(s), ho)) === nothing || return h[i]
        return s in again ? :(getproperty(again, $(QuoteNode(s)))) : nothing
    end
    return quote
        fixed, random, pre = $(nt(fe, f)), $(nt(re, r)), $(nt(pr, p))
        $(isempty(again) ? nothing : :(again = ri.hoist(fixed, random, merge(pre, $(nt(ho, h))), const_cov, ctx.model_funs, ctx.helpers)))
        return (;
            fixed_effects = fixed, random_effects = random,
            prede = $(isempty(hall) ? :pre : :(merge(pre, (; __hoisted = $(nt(hall, stored)))))),
            helpers = ctx.helpers, model_funs = ctx.model_funs,
        )
    end
end

_rowc_eltype(x::Tuple{ForwardDiff.Dual, Vararg{Any}}) = typeof(x[1])
_rowc_eltype(x::Tuple) = _rowc_eltype(Base.tail(x))

# Scalar outcomes with diagonal information; `nothing`: not covered.
_rowc_params(::Any) = nothing
_rowc_params(d::Union{Normal, LogNormal, Cauchy}) = (d.μ, d.σ)
_rowc_params(d::Distributions.Laplace) = (d.μ, d.θ)
_rowc_params(d::Exponential) = (d.θ,)
_rowc_params(d::Poisson) = (d.λ,)
_rowc_params(d::Union{Bernoulli, Binomial, Geometric}) = (d.p,)

@inline _rowc_add!(g, H, x, s, w, ::Type) = nothing          # parameter without b-dependence
@inline function _rowc_add!(g, H, x::ForwardDiff.Dual{TG, V, M}, s, w, ::Type{TG}) where {TG, V, M}
    J = ForwardDiff.partials(x)
    iszero(J) && return nothing                             # its information may be infinite
    @inbounds for j in 1:M
        g[j] += s * J[j]
        wj = w * J[j]
        for i in 1:j
            H[i, j] += J[i] * wj
        end
    end
    return nothing
end
@inline _rowc_add_all!(g, H, ::Tuple{}, s, w, ::Type) = nothing
@inline function _rowc_add_all!(g, H, ps::Tuple, s, w, ::Type{TG}) where {TG}
    _rowc_add!(g, H, ps[1], s[1], w[1], TG)
    return _rowc_add_all!(g, H, Base.tail(ps), Base.tail(s), Base.tail(w), TG)
end

@inline _focei_stream_cols!(g, H, ll, obs, os, i, ::Type, ::Val{()}) = ll
@inline function _focei_stream_cols!(g, H, ll::V, obs, os, i, ::Type{TG}, ::Val{C}) where {V, TG, C}
    y = getfield(os, first(C))[i]
    if !_obs_is_missing(y)
        d = getproperty(obs, first(C))
        ps = _rowc_params(d)
        (ps === nothing || !(y isa Real)) && return nothing
        d0 = _focei_primal(TG, d)
        ll += convert(V, _outcome_logpdf(d0, y))
        _rowc_add_all!(g, H, ps, _focei_score(d0, y), _focei_diag_information(d0), TG)
    end
    return _focei_stream_cols!(g, H, ll, obs, os, i, TG, Val(Base.tail(C)))
end

function _focei_stream_rows(
        obs_f::F, ctx::C, const_cov, os::NamedTuple{K}, vrows, ::Type{ForwardDiff.Dual{TG, V, M}}
    ) where {F, C, K, TG, V, M}
    g, H, ll = zeros(V, M), zeros(V, M, M), zero(V)
    for i in eachindex(vrows)
        l = _focei_stream_cols!(g, H, ll, obs_f(ctx, NamedTuple(), const_cov, vrows[i]), os, i, TG, Val(K))
        l === nothing && return nothing
        ll = l
    end
    return g, H, ll
end

# adds P' g and P' H P (H: upper triangle) of one individual; `Ps === nothing`: P is the identity
function _focei_stream_expand!(gb, Hb, ::Type, ::Nothing, g, H)
    gb .+= g
    for j in eachindex(g), i in 1:j
        Hb[i, j] += H[i, j]
    end
    return nothing
end
function _focei_stream_expand!(gb, Hb, ::Type{V}, Ps::Tuple, g, H) where {V}
    P, rest = first(Ps), Base.tail(Ps)
    M, nb = length(g), length(gb)
    ge = [_dual_expand(V, rest, x) for x in g]
    He = [_dual_expand(V, rest, H[min(i, j), max(i, j)]) for i in 1:M, j in 1:M]
    @inbounds for k in 1:M, a in 1:nb
        gb[a] += P[k][a] * ge[k]
    end
    HP = [sum(He[i, k] * P[k][a] for k in 1:M) for i in 1:M, a in 1:nb]
    @inbounds for c in 1:nb, a in 1:c, i in 1:M
        Hb[a, c] += P[i][a] * HP[i, c]
    end
    return nothing
end

function _focei_stream(dm::DataModel, info::REBatchInfo, θ_re, b, const_cache, cache::_LLCache, ::Type{T}) where {T}
    m = get_model(dm)
    (
        get_de(m) === nothing && m.formulas.row_inputs !== nothing && !_is_foce(cache) &&
            get_likelihood_weights(dm) === nothing && cache.vary_cache !== nothing && 1 <= length(b) <= 12 &&
            !_has_recursion(cache.helpers)
    ) || return nothing
    any(i -> _needs_rowwise_random_effects(dm, i; obs_only = true), get_inds(info)) && return nothing
    return _focei_stream_nb(Val(length(b)), _nl_tag(_TagFOCEIPhiB(), b, θ_re), m, dm, info, θ_re, b, const_cache, cache, T)
end
function _focei_stream_nb(::Val{NB}, ::TG, m, dm, info, θ_re, b, const_cache, cache, ::Type{T}) where {NB, TG, T}
    V = eltype(b)
    bd = [ForwardDiff.Dual{TG}(b[i], ForwardDiff.Partials(ntuple(k -> k == i ? one(V) : zero(V), Val(NB)))) for i in 1:NB]
    gb, Hb, ll = zeros(T, NB), zeros(T, NB, NB), zero(T)
    ri = m.formulas.row_inputs
    for i in get_inds(info)
        ind = get_individuals(dm)[i]
        const_cov = get_const_cov(ind)
        η = _build_eta_ind(dm, i, info, bd, const_cache, θ_re)
        η isa NamedTuple && (η = ComponentArray(η))
        r = _focei_stream_ind!(gb, Hb, ri, m, θ_re, η, cache, const_cov, get_obs(get_series(ind)), cache.vary_cache[i], promote_type(eltype(θ_re), eltype(η)), T)
        r === nothing && return nothing
        ll += r
    end
    for j in 1:NB, i in 1:(j - 1)
        Hb[j, i] = Hb[i, j]
    end
    return gb, Hb, isfinite(ll) ? ll : convert(T, -Inf)
end
function _focei_stream_ind!(gb, Hb, ri, m, θ, η, cache, const_cov, os, vrows, ::Type{D}, ::Type{T}) where {D, T}
    obs_f = m.formulas.obs
    pre = _get_prede_builder_or_default(m)(θ, η, const_cov, cache.model_funs, cache.helpers)
    s = _rowc_seed(_rowc_gather(ri, θ, η, pre, const_cov, cache), D)
    if s === nothing
        ctx = (;
            fixed_effects = θ, random_effects = η, prede = calculate_prede(m, θ, η, const_cov),
            helpers = cache.helpers, model_funs = cache.model_funs,
        )
        r = _focei_stream_rows(obs_f, ctx, const_cov, os, vrows, D)
        r === nothing && return nothing
        _focei_stream_expand!(gb, Hb, D, nothing, r[1], r[2])
        return convert(T, r[3])
    end
    xc, Ps = s
    r = _focei_stream_rows(obs_f, _rowc_ctx(ri, xc, (; helpers = cache.helpers, model_funs = cache.model_funs), const_cov), const_cov, os, vrows, _rowc_eltype(xc))
    r === nothing && return nothing
    # A Poisson rate z₁z₂ with z₁ = 0 has no finite score. It counts only where the Jacobian in the
    # effects is not 0, which the inputs do not show: the default path decides.
    (all(isfinite, r[1]) && all(isfinite, r[2])) || return nothing
    V = ForwardDiff.valtype(D)      # number type below the direction of the row inputs
    _focei_stream_expand!(gb, Hb, V, Ps, r[1], r[2])
    return convert(T, _dual_expand(V, Base.tail(Ps), r[3]))
end
