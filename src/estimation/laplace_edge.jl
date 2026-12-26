# One-sided Laplace approximation near the support edge of a bounded univariate random
# effect (#525). Laplace and FOCEI only.
#
# The Laplace formula integrates the Gaussian expansion of log f over all of R^q. For a
# coordinate j of the batch vector b with a finite support edge e_j at which the RE density
# is finite and positive, the integral is restricted to the support side of the edge. With
# P = -H (the curvature of the method), σ_j² = (P⁻¹)_jj, z_j the distance of the mode from
# the edge in units of σ_j, and u_j the outward slope of log f times σ_j when the mode sits
# on the edge (ACTIVE coordinate, z_j ≈ 0; u_j = 0 otherwise), the batch value for one
# one-sided coordinate is
#     log f(b̂) + q/2 log 2π - 1/2 logdet P + u_j²/2 + log Φ(z_j - u_j).
# In general the term is the log Gaussian probability of the support box (both edges of a
# coordinate together, #596) under the tilted expansion; exact for up to two coordinates
# within 8.3 SD of an edge. More of them are integrated along their nested structure
# (laplace_nest.jl), or, without one, as a sum of one-dimensional terms. Edges farther than
# 8.3 SD contribute exactly 0 in Float64, and such batches take the interior code path.
#
# A `Distributions.Laplace(μ, s)` random effect has a kink of log f at μ (#595): the slope
# jumps by 2/s there, which the Gaussian expansion ignores. Within 8.3 SD of the mode the
# integral is split at μ into one half-line per side, each integrated under the expansion
# of its own smooth branch (log f + |b_j - μ|/s ∓ (b_j - μ)/s) at the mode: the same tilted
# half-line terms, combined by log-sum-exp. The pieces of a truncated Laplace with μ inside
# its support end at the support edges (#607). A mode held at μ (`act`) is set to μ exactly; it
# moves with μ in the gradient, as a mode held on an edge moves with the edge. Coordinate
# entries: side `sg` -1/+1 for an edge, 0 for the kink location and 2 for 1/s.

# RE distribution constructors without a finite support edge of finite log density or kink.
const _EDGE_FREE_RE_TYPES = (
    :Normal, :MvNormal, :LogNormal, :MvLogNormal, :TDist, :MvTDist, :Cauchy, :Logistic,
    :Gumbel, :SkewNormal, :NormalizingPlanarFlow,
)

# Code for rare cases (modes at a support edge, a power or a kink, block-arrow batches) is called
# through `invokelatest`, so that only models with such effects or outcomes compile it. The call
# hides the result type from inference: restate it.
const _HeldMode = Union{Nothing, @NamedTuple{b::Vector{Float64}, logf::Float64, g_norm::Float64}}
_restate_obj(r, ::Type{T}) where {T} = (logf = convert(T, r.logf)::T, logdet = convert(T, r.logdet)::T)
_restate_grad(r, θ::ComponentArray{T}) where {T} =
    (; _restate_obj(r, T)..., grad = ComponentArray(convert(Vector{T}, ComponentArrays.getdata(r.grad))::Vector{T}, getaxes(θ)))
_restate_sens(::Nothing, ::Type) = nothing
_restate_sens(r, ::Type{T}) where {T} =
    (grad_logf = convert(Vector{T}, r.grad_logf)::Vector{T}, dbdθ = convert(Matrix{T}, r.dbdθ)::Matrix{T})

# Distance (in posterior standard deviations) beyond which log Φ(z) == 0.0.
const _EDGE_FAR_Z = 8.3

function _edge_possible(dm::DataModel)
    types = get_re_types(get_random(get_model(dm)))
    return any(s -> !(s in _EDGE_FREE_RE_TYPES), values(types))
end

function _edge_support(d)
    return try
        (Float64(_laplace_value(minimum(d))), Float64(_laplace_value(maximum(d))))
    catch
        (-Inf, Inf)
    end
end

# The RE density is finite and positive at the edge e (Exponential, Uniform, truncated;
# not LogNormal or Gamma with shape != 1).
function _edge_density_finite(d, e)
    return try
        isfinite(_laplace_value(logpdf(d, e)))
    catch
        false
    end
end

# f(j, re, d) for every free scalar level of the batch: coordinate j of b, RE name, distribution.
function _edge_foreach_coord(f::F, dm::DataModel, info::REBatchInfo, dists) where {F}
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    for (ri, re) in enumerate(re_names)
        rinfo = get_re_info(info)[ri]
        (get_is_scalar(rinfo) && !_is_chart(rinfo)) || continue   # log b has no edge
        map = get_re_map(rinfo)
        for (li, level_id) in enumerate(get_levels(map))
            idx = map.level_to_index[level_id]
            idx == 0 && continue
            d = getproperty(dists[ri][li], re)
            d isa Distributions.UnivariateDistribution || continue
            f(first(get_ranges(rinfo)[idx]), re, d)
        end
    end
    return nothing
end

# A mode on an edge is held just inside the support: ForwardDiff orders Duals by value, then
# partials, so at the exact edge a seed that points outward leaves the support. One float,
# but at least 1e-50: at an edge at 0 the partials of (k - 1) log(x), k = 1, divide by powers
# of x (up to x⁴ in outer Hessians), which underflow at nextfloat(0.0) and give NaN (#601).
const _EDGE_MIN_OFFSET = 1.0e-50
_edge_inside(e, s::Int) =
    s == -1 ? max(nextfloat(e), e + _EDGE_MIN_OFFSET) : min(prevfloat(e), e - _EDGE_MIN_OFFSET)

# (lo, hi) support edges per coordinate of b, or `nothing` when no coordinate has one. With
# `pin` the values a mode is held at (`_edge_held`), only for edges of finite log density.
function _edge_bounds(dm::DataModel, info::REBatchInfo, tctx; pin::Bool = false)
    tctx === nothing && return nothing
    nb = get_n_b(info)
    lo = Float64[]
    hi = Float64[]
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        l, h = _edge_support(d)
        if pin
            l = isfinite(l) && _edge_density_finite(d, l) ? _edge_held(d, l, -1) : -Inf
            h = isfinite(h) && _edge_density_finite(d, h) ? _edge_held(d, h, 1) : Inf
        end
        (isfinite(l) || isfinite(h)) || return nothing
        if isempty(lo)
            append!(lo, fill(-Inf, nb))
            append!(hi, fill(Inf, nb))
        end
        lo[j] = l
        hi[j] = h
        return nothing
    end
    return isempty(lo) ? nothing : (lo, hi)
end

# At an edge of infinite density (a Gamma, Weibull or Beta shape below 1) the joint density has
# its supremum, and a local mode can exist besides it. `_edge_bounds(pin = true)` at a point b,
# with such an edge where the solve ran into it (within 1e-6 of the scale of the distribution).
_edge_density_infinite(d, e) = isfinite(e) && logpdf(d, e) == Inf
_edge_hold_distance(d, e) = 1.0e-6 * abs(quantile(d, 0.5) - e)
function _edge_hold_bounds(dm::DataModel, info::REBatchInfo, tctx, bounds, b)
    tctx === nothing && return bounds
    nb = get_n_b(info)
    bounds = bounds === nothing ? bounds : copy.(bounds)
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        for (e, s) in zip(_edge_support(d), (-1, 1))
            _edge_density_infinite(d, e) || continue
            abs(b[j] - e) <= _edge_hold_distance(d, e) || continue
            bounds === nothing && (bounds = (fill(-Inf, nb), fill(Inf, nb)))
            bounds[s == -1 ? 1 : 2][j] = _edge_held(d, e, s)
        end
        return nothing
    end
    return bounds
end

# g without the slopes of the coordinates held there.
function _edge_hold_project(g, dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, cache::_LLCache)
    tctx = _safe_theta_ctx(dm, info, θ, cache)
    tctx === nothing && return g
    g = copy(g)
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        any(((e, s),) -> _edge_density_infinite(d, e) && b[j] == _edge_held(d, e, s), zip(_edge_support(d), (-1, 1))) &&
            (g[j] = 0)
        return nothing
    end
    return g
end

# Edges that enter the one-sided term at the mode b: coordinate `js[m]`, side `sg[m]` (-1
# lower, +1 upper edge) and whether the mode is held on the edge (`act[m]`, as `_edge_pin`
# leaves it). A Laplace kink gives the entries `sg` 0 (held when b_j is within
# `_RE_KINK_TOL` of μ) and 2 (1/s, never held). `nothing` when the batch has none.
function _edge_coords(dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, cache::_LLCache)
    get_n_b(info) == 0 && return nothing
    tctx = _safe_theta_ctx(dm, info, _laplace_floatize(θ), cache)
    tctx === nothing && return nothing
    js = Int[]
    sg = Int[]
    act = Bool[]
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        bj = Float64(_laplace_value(b[j]))
        l, h = _edge_support(d)
        μ = _split_kink(d)
        if μ !== nothing
            append!(js, (j, j))
            append!(sg, (0, 2))
            # at most one held entry per coordinate: a mode on an edge is held there
            append!(act, (_at_re_kink(bj, μ) && bj != _edge_inside(l, -1) && bj != _edge_inside(h, 1), false))
        end
        for (e, s) in ((l, -1), (h, 1))
            (isfinite(e) && _edge_density_finite(d, e)) || continue
            push!(js, j)
            push!(sg, s)
            push!(act, bj == _edge_held(d, e, s))
        end
        return nothing
    end
    return isempty(js) ? nothing : (js, sg, act)
end

# Location of the kink at which the integral over a coordinate with distribution d is split
# (Float64), or nothing.
_split_kink(d) = nothing
_split_kink(d::Distributions.Laplace) = Float64(_laplace_value(Distributions.location(d)))
function _split_kink(d::Truncated{<:Distributions.Laplace})
    μ = _split_kink(d.untruncated)
    return _kink_inside(μ, _edge_support(d)...) ? μ : nothing
end
# A kink inside the support (l, h) leaves room for the values held at it and at the edges; one
# within two floats of an edge counts as lying on the edge.
_kink_inside(μ, l, h) = _edge_inside(l, -1) < μ && _kink_up(μ) < _edge_inside(h, 1)

# Value at which a mode on the edge e (side s) of d is held: one float inside, and for a kink
# that counts as lying on the edge on the side of the kink that has the mass.
_edge_held(d, e, s::Int) = _edge_inside(e, s)
function _edge_held(d::Truncated{<:Distributions.Laplace}, e, s::Int)
    v = _edge_inside(e, s)
    μ = Float64(_laplace_value(Distributions.location(d.untruncated)))
    s == -1 && return v == μ ? _kink_up(μ) : v
    return μ <= v <= _kink_up(μ) ? prevfloat(μ) : v
end
_kink_laplace(d::Distributions.Laplace) = d
_kink_laplace(d::Truncated) = d.untruncated

# A held kink coordinate sits one ulp above the location μ: at x = μ exactly, nested
# ForwardDiff passes take different sides of |x - μ| in the value and in its θ-partials, so
# the slope there is the upper-branch one g_s - 1/s at every nesting level.
_kink_up(v) = v + (nextfloat(Float64(_laplace_value(v))) - Float64(_laplace_value(v)))

# Kink coordinates held at the location are set to `_kink_up` of it (`e`: `_edge_values`).
function _edge_snap(b, coords, e)
    js, sg, act = coords
    bs = b
    for m in eachindex(js)
        (sg[m] == 0 && act[m]) || continue
        v = _kink_up(Float64(_laplace_value(e[m])))
        _laplace_value(bs[js[m]]) == v && continue
        bs === b && (bs = copy(b))
        bs[js[m]] = v
    end
    return bs
end

# G7-K15 rule on [-1, 1] (QUADPACK qk15): nodes of the upper half, Kronrod and Gauss weights.
const _EDGE_XGK = (
    0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
    0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
    0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
    0.207784955007898467600689403773245, 0.0,
)
const _EDGE_WGK = (
    0.02293532201052922496373200805897, 0.063092092629978553290700663189204,
    0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
    0.16900472663926790282658342659855, 0.190350578064785409913256402421014,
    0.204432940075298892414161999234649, 0.209482141084727828012999174891714,
)
const _EDGE_WG = (
    0.129484966168869693270611432679082, 0.27970539148927666790146777142378,
    0.381830050505118944950369775488975, 0.417959183673469387755102040816327,
)

# Short interval: the difference of Φ values cancels, so integrate directly (K15 rule; the
# log integrand varies by at most 1 over [a, b]).
function _edge_logint_short(a, b, β)
    c = (a + b) / 2
    h = (b - a) / 2
    q(t) = β * t - t^2 / 2
    m = q(c)
    acc = _EDGE_WGK[8] * one(m)
    for i in 1:7
        x = h * _EDGE_XGK[i]
        acc += _EDGE_WGK[i] * (exp(q(c - x) - m) + exp(q(c + x) - m))
    end
    return log(h * acc) + m - log(2π) / 2
end

# log erfcx(x). ForwardDiff's erfcx' = 2x erfcx - 2/√π cancels by a factor x² per derivative
# order, so large x takes the asymptotic series (relative error below 1e-14).
function _logerfcx(x)
    _laplace_value(x) > 25 || return log(erfcx(x))
    u = inv(2 * x^2)
    return log1p(-u * evalpoly(u, (1, -3, 15, -105, 945))) - log(x) - log(π) / 2
end

# log ∫_a^b φ(t) exp(βt) dt = β²/2 + log(Φ(b - β) - Φ(a - β)) for a < b, stable in both
# tails. An infinite bound must carry zero partials (erfcx' is NaN at Inf).
function _edge_logint(a, b, β)
    if !isinf(a) && !isinf(b) && _laplace_value((b - a) * (abs(β) + max(-a, b) + 1)) <= 1
        return _edge_logint_short(a, b, β)
    end
    A = a - β
    B = b - β
    if A >= 0
        isinf(b) && return a * (2β - a) / 2 + _logerfcx(A / sqrt(2)) - log(2)
        # log Φc(A) + log(1 - Φc(B)/Φc(A))
        lA = _logerfcx(A / sqrt(2))
        # b - a, not B - A: a large β rounds the length away
        lr = _logerfcx(B / sqrt(2)) - lA - (b - a) * (B + A) / 2
        return a * (2β - a) / 2 + lA - log(2) + log(-expm1(lr))
    elseif B <= 0
        return _edge_logint(-b, -a, -β)
    end
    eb = isinf(b) ? one(B) : erf(B / sqrt(2))
    ea = isinf(a) ? one(A) : erf(-A / sqrt(2))
    return β^2 / 2 + log((eb + ea) / 2)
end

# t ↦ log of the integrand of the outer integral in `_edge_logrect`, minus `shift`.
struct _EdgeRectOuter{T}
    γ::T
    ρ::T
    s::T
    a2::T
    b2::T
    β2s::T
    shift::Float64
end

@inline _edge_cond_bound(c, ρ, t, s) = isinf(c) ? c : (c - ρ * t) / s

function (f::_EdgeRectOuter)(t)
    a = _edge_cond_bound(f.a2, f.ρ, t, f.s)
    b = _edge_cond_bound(f.b2, f.ρ, t, f.s)
    return -t^2 / 2 - log(2π) / 2 + f.γ * t + _edge_logint(a, b, f.β2s) - f.shift
end

function _edge_gk15(f::F, lo, hi) where {F}
    c = (lo + hi) / 2
    h = (hi - lo) / 2
    fc = exp(f(c))
    k = _EDGE_WGK[8] * fc
    gs = _EDGE_WG[4] * fc
    for i in 1:7
        x = h * _EDGE_XGK[i]
        fs = exp(f(c - x)) + exp(f(c + x))
        k += _EDGE_WGK[i] * fs
        iseven(i) && (gs += _EDGE_WG[i ÷ 2] * fs)
    end
    return k * h, abs(_laplace_value((k - gs) * h))
end

# Globally adaptive G7-K15 over the pieces of `pts`: bisect the piece with the largest error
# estimate (primal) until the summed estimate is below `rtol` of the integral; at most
# `maxseg` pieces.
function _edge_gk_integrate(f::F, pts, rtol::Float64; maxseg::Int = 200) where {F}
    segs = [(pts[i], pts[i + 1]) for i in 1:(length(pts) - 1)]
    vals = [_edge_gk15(f, lo, hi) for (lo, hi) in segs]
    while length(segs) < maxseg
        sum(last, vals) <= rtol * abs(sum(v -> _laplace_value(first(v)), vals)) && break
        k = argmax(map(last, vals))
        lo, hi = segs[k]
        m = (lo + hi) / 2
        segs[k] = (lo, m)
        vals[k] = _edge_gk15(f, lo, m)
        push!(segs, (m, hi))
        push!(vals, _edge_gk15(f, m, hi))
    end
    return sum(first, vals)
end

# Truncation of the outer integral: the integrand is below e^-K of its bound beyond it.
const _EDGE_RECT_K = 50.0

# Two contributing coordinates: log of the integral of φ₂(t; ρ) exp(β't) over the box
# [a1, b1] × [a2, b2] in standardized coordinates, computed as a one-dimensional integral
# over t1 of the stable inner interval term in t2.
function _edge_logrect(a1, b1, β1, a2, b2, β2, ρ)
    if abs(_laplace_value(β2)) > abs(_laplace_value(β1))
        a1, b1, β1, a2, b2, β2 = a2, b2, β2, a1, b1, β1
    end
    s = sqrt(1 - ρ^2)
    # β't <= 0 on the box, so the 2-D integrand is at most exp(min(-t1²/2, β1 t1))
    βv = abs(_laplace_value(β1))
    T = βv > 0 ? min(sqrt(2 * _EDGE_RECT_K), _EDGE_RECT_K / βv) : sqrt(2 * _EDGE_RECT_K)
    # counted from the point of [a1, b1] next to 0: the far piece of a kink excludes 0
    lT, hT = min(_laplace_value(b1), 0.0) - T, max(_laplace_value(a1), 0.0) + T
    lo = _laplace_value(a1) > lT ? a1 : oftype(a1, lT)
    hi = _laplace_value(b1) < hT ? b1 : oftype(b1, hT)
    f0 = _EdgeRectOuter(β1 + ρ * β2, ρ, s, a2, b2, s * β2, 0.0)
    t0 = oftype(ρ, clamp(0.0, _laplace_value(lo), _laplace_value(hi)))
    f = _EdgeRectOuter(f0.γ, ρ, s, a2, b2, f0.β2s, _laplace_value(f0(t0)))
    # split where the inner bounds cross the conditional mean (with and without tilt); the
    # inner term changes over a width s/|ρ| there, so grade the pieces geometrically around
    # these points (a sharp step next to a long piece is invisible to its nodes)
    lv, hv = _laplace_value(lo), _laplace_value(hi)
    ρv, sv, β2v = _laplace_value(ρ), _laplace_value(s), _laplace_value(β2)
    cuts = Float64[0.0]
    for c in (a2, b2)
        (isinf(c) || ρv == 0) && continue
        for x in (_laplace_value(c) / ρv, (_laplace_value(c) - sv^2 * β2v) / ρv)
            push!(cuts, x)
            d = sv / abs(ρv)
            while d < hv - lv
                push!(cuts, x - d, x + d)
                d *= 4
            end
        end
    end
    cuts = unique!(sort!(filter!(x -> lv < x < hv, cuts)))
    pts = vcat(lo, oftype.(Ref(lo), cuts), hi)
    # |K15 - G7| bounds the G7 error; the K15 value is far more accurate
    return log(_edge_gk_integrate(f, pts, 1.0e-10)) + f.shift
end

# Coordinates within this many posterior SD of an edge (or held on it) enter the edge term.
_edge_near(a, b) = min(-_laplace_value(a), _laplace_value(b)) <= _EDGE_FAR_Z

# log Σ exp(x) for a few terms (one Float64 shift, so Duals keep their partials).
function _edge_lse(xs)
    m = maximum(x -> _laplace_value(x), xs)
    isfinite(m) || return first(xs) + 0 * m
    return m + log(sum(x -> exp(x - m), xs))
end

# Edge term of the batch: log of the Gaussian expansion integrated over the support box,
# relative to the integral over R^q. Per coordinate j: σ_j² = (P⁻¹)_jj, bounds
# (e - b_j)/σ_j, tilt β_j = g_j σ_j on active coordinates. A Laplace kink coordinate has
# two pieces (`_edge_kink_pieces`), summed. One or two contributing coordinates: exact;
# more: the sum of the one-dimensional terms.
function _edge_corr_chol(g, C, b, e, coords, ::Type{T}) where {T}
    js, sg, act = coords
    cs = unique(js[m] for m in eachindex(js) if sg[m] != 2)
    nc = length(cs)
    n = size(C, 1)
    cols = map(cs) do j
        ej = zeros(T, n)
        ej[j] = one(T)
        C \ ej
    end
    σ = [sqrt(cols[i][cs[i]]) for i in 1:nc]
    lo = fill(convert(T, -Inf), nc)
    hi = fill(convert(T, Inf), nc)
    β = zeros(T, nc)
    pcs = Vector{Union{Nothing, Vector{NTuple{4, T}}}}(nothing, nc)
    for m in eachindex(js)
        sg[m] == 2 && continue
        i = findfirst(==(js[m]), cs)
        j = js[m]
        sg[m] == 0 && continue
        t = (e[m] - b[j]) / σ[i]
        sg[m] == -1 ? (lo[i] = t) : (hi[i] = t)
        act[m] || continue
        # a kink next to the edge can hold the mode there against an inward slope
        β[i] = _edge_kink_entry(coords, j) === nothing ? sg[m] * max(sg[m] * g[j], zero(T)) * σ[i] : g[j] * σ[i]
    end
    for m in eachindex(js)
        sg[m] == 0 || continue
        i = findfirst(==(js[m]), cs)
        pcs[i] = _edge_kink_pieces(g, b, e, coords, m, σ[i], lo[i], hi[i], β[i], T)
    end
    pieces(i) = pcs[i] === nothing ? ((lo[i], hi[i], β[i], zero(T)),) : pcs[i]
    near = [
        i for i in 1:nc if _edge_near(lo[i], hi[i]) || pcs[i] !== nothing &&
            (act[_edge_kink_entry(coords, cs[i])] || abs(_laplace_value(pcs[i][1][1])) <= _EDGE_FAR_Z)
    ]
    if length(near) == 2
        i, k = near
        ρ = cols[i][cs[k]] / (σ[i] * σ[k])
        terms = [
            p[4] + q[4] + _edge_logrect(p[1], p[2], p[3], q[1], q[2], q[3], ρ)
                for p in pieces(i) for q in pieces(k)
        ]
        return convert(T, _edge_lse(terms))
    end
    acc = zero(T)
    for i in near
        acc += _edge_lse([p[4] + _edge_logint(p[1], p[2], p[3]) for p in pieces(i)])
    end
    return acc
end

_edge_kink_entry(coords, j) = findfirst(m -> coords[1][m] == j && coords[2][m] == 0, eachindex(coords[1]))

# The two pieces of a Laplace kink coordinate (entry `m`, location e[m] = μ, 1/s in the
# entry `sg` 2 of the same coordinate), as (lo, hi, tilt, log offset) in units of σ: branch
# ± of log f, -(b_j - μ)/s above and +(b_j - μ)/s below μ, expanded at the mode. They end at
# the support bounds `lo`, `hi` of a truncated Laplace, with the tilt `βe` of a mode held on
# one of them added (±Inf and 0 otherwise). Held mode (x = b_j - μ = 0, `_kink_up`): slopes
# g_s ∓ 1/s from the kink-free slope g_s = g_j + 1/s. Otherwise the mode is a stationary point
# of its own branch (slope 0) and the other branch lies 2|x|/s above it at the mode with slope
# ±2/s.
function _edge_kink_pieces(g, b, e, coords, m, σ, lo, hi, βe, ::Type{T}) where {T}
    js, sg, act = coords
    j = js[m]
    r = e[findfirst(k -> js[k] == j && sg[k] == 2, eachindex(js))]
    x = b[j] - e[m]
    gs = act[m] ? g[j] + r : (x >= 0 ? r : -r)
    t = -x / σ
    up = (convert(T, t), hi, convert(T, (gs - r) * σ + βe), convert(T, (abs(x) - x) * r))
    dn = (lo, convert(T, t), convert(T, (gs + r) * σ + βe), convert(T, (abs(x) + x) * r))
    _kink_gap(lo, t) && return [(lo, up[2:4]...)]
    _kink_gap(t, hi) && return [(dn[1], hi, dn[3:4]...)]
    return [up, dn]
end

# A piece [a, b] between a kink and a support edge that is at most this long (posterior SD)
# is joined to the other piece, whose branch differs from its own there by at most 2(b - a)
# times the slope 1/s. Far from the mode its length can round to 0, where the partials of the
# log integral are NaN.
const _KINK_GAP = 1.0e-12
_kink_gap(a, b) = _laplace_value(b) - _laplace_value(a) <= _KINK_GAP

# No active coordinate and every edge farther than `_EDGE_FAR_Z` standard deviations: the
# one-sided term is exactly zero.
function _edge_far(g, C, b, e, coords)
    js, sg, act = coords
    any(act) && return false
    T = promote_type(eltype(g), eltype(C), eltype(b), eltype(e))
    for m in eachindex(js)
        sg[m] == 2 && continue
        j = js[m]
        ej = zeros(T, size(C, 1))
        ej[j] = one(T)
        σ = sqrt((C \ ej)[j])
        z = (sg[m] == 0 ? abs(b[j] - e[m]) : sg[m] == -1 ? b[j] - e[m] : e[m] - b[j]) / σ
        _laplace_value(z) > _EDGE_FAR_Z || return false
    end
    return true
end

# -H factorizes and no Cholesky pivot is zero up to rounding (16·nb·eps of its diagonal entry:
# the ratio does not depend on the units of b). Additive Exponential REs make log f linear along
# a direction of b, so P = -H is exactly singular and the one-sided formula has no value (#598).
function _edge_full_rank(H::AbstractMatrix)
    P = -_scalar_value.(H)
    all(isfinite, P) || return false
    C = cholesky(Symmetric(P); check = false)
    issuccess(C) || return false
    tol = 16 * size(P, 1) * eps(Float64)
    return all(j -> C.U[j, j]^2 > tol * P[j, j], axes(P, 1))
end

# -H singular up to rounding, and not indefinite.
function _edge_singular(H::AbstractMatrix)
    P = -_scalar_value.(H)
    all(isfinite, P) || return false
    λ = eigvals(Symmetric(P))
    return abs(first(λ)) <= 16 * length(λ) * eps(Float64) * last(λ)
end

function _edge_warn_singular(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache)
    tctx = _safe_theta_ctx(dm, info, _laplace_floatize(θ), cache)
    names = Symbol[]
    tctx === nothing || _edge_foreach_coord(dm, info, tctx.dists) do _, re, d
        l, h = _edge_support(d)
        (isfinite(l) || isfinite(h) || _split_kink(d) !== nothing) && !(re in names) && push!(names, re)
        return nothing
    end
    @warn "Laplace/FOCEI: the curvature -H of the random effect(s) $(join(names, ", ")) is singular at the empirical Bayes mode (for example crossed random effects with a log density linear on the support, such as Exponential, or linear on each side of a kink, such as `Distributions.Laplace`), so the Laplace approximation is undefined. The objective is -Inf there. Use GHQuadrature or a random effect with curvature (e.g. a Normal random effect, on the log scale for a positive one)." maxlog = 1
    return nothing
end

function _edge_unvech(h, nb::Int)
    H = Matrix{eltype(h)}(undef, nb, nb)
    idx = 1
    @inbounds for j in 1:nb, i in 1:j
        H[i, j] = h[idx]
        H[j, i] = h[idx]
        idx += 1
    end
    return H
end

# ψ(g, vech H, b, e) = -1/2 logdet(-H) + Σ_m τ(z_m, u_m); x = [g; vech H; b; e].
function _edge_psi(x, nb::Int, coords)
    nv = _ntri(nb)
    C = cholesky(Symmetric(-_edge_unvech(view(x, (nb + 1):(nb + nv)), nb)))
    b = view(x, (nb + nv + 1):(2nb + nv))
    e = view(x, (2nb + nv + 1):length(x))
    return -logdet(C) / 2 + _edge_corr_chol(view(x, 1:nb), C, b, e, coords, eltype(x))
end

# Support edges `coords` as a function of θ (kink entries: location and 1/scale).
function _edge_values(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache, coords)
    js, sg, _ = coords
    out = zeros(eltype(θ), length(js))
    tctx = _build_theta_ctx(dm, info, θ, cache)
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        for m in eachindex(js)
            js[m] == j || continue
            out[m] = sg[m] == -1 ? minimum(d) : sg[m] == 1 ? maximum(d) :
                sg[m] == 0 ? Distributions.location(_kink_laplace(d)) : inv(scale(_kink_laplace(d)))
        end
        return nothing
    end
    return out
end

# Batch value with the one-sided term: (log f + Σ τ, logdet(-H)), same calls as the interior
# term. `nothing` when no edge of the batch contributes (the caller takes the interior path).
function _edge_obj_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, bi::Int;
        hessian, hmode::_HessMode, hess_cache = nothing, use_cache::Bool = false,
        ad_cache = nothing, coords = _edge_coords(dm, info, θ, b, cache), ebe = nothing,
        kink = missing
    )
    coords === nothing && return nothing
    infT = convert(eltype(θ), Inf)
    b = _edge_snap(b, coords, _edge_values(dm, info, _laplace_floatize(θ), cache, coords))
    tctx = _objective_theta_ctx(dm, info, θ, const_cache, cache, b, hmode)
    logdet, H, _ = _laplace_logdet_negH(
        dm, info, θ, b, const_cache, cache, ad_cache, bi;
        jitter = hessian.jitter, max_tries = hessian.max_tries, growth = hessian.growth,
        adaptive = hessian.adaptive, scale_factor = hessian.scale_factor,
        hmode = hmode, tctx = tctx, hess_cache = hess_cache, use_cache = use_cache
    )
    # three or more coupled coordinates, or -H singular (laplace_nest.jl)
    nested = _nest_obj_term(dm, info, θ, b, const_cache, cache, bi, logdet, H, coords; tctx = tctx, ebe = ebe)
    nested === nothing || return nested
    # infeasible, not `nothing`: the block-arrow path factorizes the same matrix separately
    if logdet == Inf
        _edge_singular(H) && _edge_warn_singular(dm, info, θ, cache)
        return (logf = -infT, logdet = infT)
    end
    C = cholesky(Symmetric(-H); check = false)
    C.info == 0 || return nothing
    if !_edge_full_rank(H)
        _edge_warn_singular(dm, info, θ, cache)
        return (logf = -infT, logdet = infT)
    end
    e = _edge_values(dm, info, θ, cache, coords)
    bv = map(_laplace_value, b)
    f = _LaplaceLogfBatch(dm, info, θ, const_cache, cache, tctx)
    if any(coords[3])
        g = ForwardDiff.gradient(f, bv, _logfb_grad_cfg(f, bv), Val(false))
        kink === missing &&
            (kink = _edge_kink_set(dm, info, θ, b, const_cache, cache, bi, ebe, coords))
        kink === nothing || kink.ecoords === nothing || (g = _kink_edge_tilt(g, kink))
    else
        g = zeros(eltype(θ), length(bv))   # no active coordinate: the slope is not used
        _edge_far(g, C, bv, e, coords) && return nothing
    end
    logf = _laplace_logf_batch(dm, info, θ, b, const_cache, cache; tctx = tctx)
    logf == -Inf && return (logf = logf, logdet = infT)
    corr = _edge_corr_chol(g, C, bv, e, coords, promote_type(eltype(g), eltype(H), eltype(e)))
    isfinite(corr) || return (logf = -infT, logdet = infT)
    return (logf = logf + corr, logdet = logdet)
end

# An outer ForwardDiff pass (Dual θ) sees the Float64 mode as a constant: give the active
# coordinates the partials of their edge and the free ones those of the restricted
# implicit-function derivative (as `_laplace_lift_bstar` does for interior modes).
_edge_lift_bstar(dm, info, θ, b, const_cache, cache, coords, pinned, free, kink) = b
function _edge_lift_bstar(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray{<:ForwardDiff.Dual}, b,
        const_cache::REConstantsCache, cache::_LLCache, coords, pinned, free, kink
    )
    bv = map(_laplace_value, b)
    if kink !== nothing
        lifted = _kink_lift_bstar(dm, info, θ, bv, const_cache, cache, kink)
        lifted === nothing || return lifted
    end
    bl = convert(Vector{eltype(θ)}, bv)
    e = _edge_values(dm, info, θ, cache, coords)
    for m in pinned
        k = coords[1][m]
        bl[k] = bv[k] + (e[m] - ForwardDiff.value(e[m]))
    end
    isempty(free) && return bl
    H = _laplace_hessian_b(dm, info, _laplace_floatize(θ), bv, const_cache, cache, nothing, 1)
    _edge_full_rank(H[free, free]) || return bl   # the caller returns infeasible
    g = ForwardDiff.gradient(bw -> _laplace_logf_batch(dm, info, θ, bw, const_cache, cache), bl)
    Δ = (-H[free, free]) \ g[free]
    bl[free] .= bv[free] .+ (Δ .- ForwardDiff.value.(Δ))
    return bl
end

# Kinks of log f at the mode (laplace_kink.jl) with the active edges of `coords` stacked as
# constraint rows (#597); `nothing` without kinks. `ebe`: EBE cache with the kink memo.
function _edge_kink_set(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, bi::Int, ebe, coords
    )
    ks = ebe === nothing ? _kink_active_set(dm, info, θ, b, const_cache, cache)[2] :
        _kink_detect!(ebe, bi, dm, info, θ, b, const_cache, cache)
    ks === nothing && return nothing
    return _kink_with_edges(ks, coords, findall(coords[3]), length(b))
end

# Value and θ-gradient of the batch term with the one-sided term, or `nothing` (interior
# path). Ψ = ψ(log f, g, vech H, b, e) with the total derivative
# dΨ/dθ = ∂Ψ/∂θ + (db̂/dθ)' ∂Ψ/∂b: active coordinates move with their edge, the free ones by
# db̂_F/dθ = (-H_FF)⁻¹ (∂g_F/∂θ + H_FA de_A/dθ) with the exact Hessian. A mode on kinks of
# log f takes d log f/dθ and db̂/dθ of the kink active set (laplace_kink.jl, #597), with the
# active edges as constraint rows; the slope on those edges is then the edge multiplier
# (`_kink_edge_tilt`), with its θ-derivative from the same system. `ebe`: the EBE cache
# holding the kink memo, or nothing.
function _edge_grad_batch(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, bi::Int;
        hessian, hmode::_HessMode, bstar_cache = nothing, hess_cache = nothing,
        use_cache::Bool = false, ebe = nothing
    )
    coords = _edge_coords(dm, info, θ, b, cache)
    coords === nothing && return nothing
    b = _edge_snap(b, coords, _edge_values(dm, info, _laplace_floatize(θ), cache, coords))
    kink = any(coords[3]) ?
        _edge_kink_set(dm, info, θ, b, const_cache, cache, bi, ebe, coords) : missing
    val = _edge_obj_term(
        dm, info, θ, b, const_cache, cache, bi; hessian = hessian, hmode = hmode,
        hess_cache = hess_cache, use_cache = use_cache, coords = coords, kink = kink
    )
    val === nothing && return nothing
    haskey(val, :nest) &&
        return _nest_grad_term(dm, info, θ, b, const_cache, cache, bi, coords, val; hmode = hmode, bstar_cache = bstar_cache)
    kink === missing &&
        (kink = _edge_kink_set(dm, info, θ, b, const_cache, cache, bi, ebe, coords))
    nb = length(b)
    nθ = length(θ)
    nv = _ntri(nb)
    axs = getaxes(θ)
    infT = convert(eltype(θ), Inf)
    infeasible = (logf = -infT, logdet = infT, grad = ComponentArray(zeros(nθ), axs))
    (val.logf == -Inf || val.logdet == Inf) && return infeasible
    js, _, act = coords
    pinned = findall(act)
    A = js[pinned]
    free = setdiff(1:nb, A)
    dE = ForwardDiff.jacobian(θv -> _edge_values(dm, info, θv, cache, coords), θ)
    e0 = _edge_values(dm, info, θ, cache, coords)
    b = _edge_lift_bstar(dm, info, θ, b, const_cache, cache, coords, pinned, free, kink)
    ksens = kink === nothing ? nothing :
        _kink_sensitivity(dm, info, θ, b, const_cache, cache, kink)
    logf_at(θv, bv) = _laplace_logf_batch(dm, info, θv, bv, const_cache, cache)
    grad_at(θv, bv) = ForwardDiff.gradient(bw -> logf_at(θv, bw), bv)
    curv_at(θv, bv) = _vech(
        _build_hess_b(hmode, dm, info, θv, bv, const_cache, cache, nothing, bi; ctx = "edge")
    )
    Fθ = θv -> vcat(logf_at(θv, b), grad_at(θv, b), curv_at(θv, b))
    Fb = bv -> vcat(grad_at(θ, bv), curv_at(θ, bv))
    v0 = Fθ(θ)
    Jθ = ForwardDiff.jacobian(Fθ, θ)
    Jb = ForwardDiff.jacobian(Fb, b)
    g0 = v0[2:(nb + 1)]
    h0 = v0[(nb + 2):end]
    _edge_full_rank(_edge_unvech(h0, nb)) || return infeasible
    # the slope enters only through the active coordinates
    kedge = kink !== nothing && kink.ecoords !== nothing
    ktilt = kedge && ksens !== nothing
    gA = zero(g0)
    gA[A] .= (kedge ? _kink_edge_tilt(g0, kink) : g0)[A]
    w = ForwardDiff.gradient(x -> _edge_psi(x, nb, coords), vcat(gA, h0, b, e0))
    wg = zero(g0)
    wg[A] .= w[A]
    wh = w[(nb + 1):(nb + nv)]
    wb = w[(nb + nv + 1):(2nb + nv)]
    we = w[(2nb + nv + 1):end]
    Gθ = Jθ[2:(nb + 1), :]
    env = ksens === nothing ? Jθ[1, :] : ksens.grad_logf   # d log f(b̂(θ), θ)/dθ at a kink
    tθ = ktilt ? transpose(ksens.dtilt) * wg[js[kink.em]] : Gθ' * wg
    dθ = env .+ tθ .+ Jθ[(nb + 2):end, :]' * wh .+ dE' * we
    Hex = Jb[1:nb, :]
    Hex = (Hex .+ Hex') ./ 2
    db = (ksens === nothing ? g0 : zero(g0)) .+ (ktilt ? zero(g0) : Hex * wg) .+
        Jb[(nb + 1):end, :]' * wh .+ wb
    dbdθ = zeros(promote_type(eltype(Jθ), eltype(Jb), eltype(dE)), nb, nθ)
    dEA = dE[pinned, :]
    dbdθ[A, :] .= dEA
    if ksens !== nothing
        dbdθ .= ksens.dbdθ
    elseif !isempty(free)
        Pff = -Hex[free, free]
        _edge_full_rank(-Pff) || return infeasible
        dbdθ[free, :] .= Pff \ (Gθ[free, :] .+ Hex[free, A] * dEA)
    end
    _laplace_store_predictor!(bstar_cache, bi, θ, b, dbdθ)
    grad = dθ .+ dbdθ' * db
    return (logf = val.logf, logdet = val.logdet, grad = ComponentArray(grad, axs))
end

# Gradient norm of log f over the free coordinates `free` of a constrained mode b, with the
# rows of the outcome kinks active at b projected out (#597): a free coordinate on a kink
# keeps a one-sided slope.
struct _EdgeKinkNorm{D, I, T, C, L}
    dm::D
    info::I
    θ::T
    const_cache::C
    cache::L
end
function (k::_EdgeKinkNorm)(b, g, free)
    gf = g[free]
    ks = _kink_active_set(k.dm, k.info, k.θ, b, k.const_cache, k.cache)[2]
    ks === nothing && return maximum(abs, gf)
    Jt = transpose(ks.J[:, free])
    return maximum(abs, gf .- Jt * (Jt \ gf))
end

# Primal active-set Newton ascent of log f over the box [lo, hi] (`_edge_bounds` with `pin`)
# from b0 (Float64 θ). Coordinates on an edge (or, with the gradient `g0` of a failed
# interior solve, pushed toward one) start active and are set to the edge; a free coordinate that reaches
# an edge becomes active, an active one whose slope points inward is released. Returns
# (b, logf, g_norm) with g_norm the gradient norm over the free coordinates, or `nothing`
# when the iteration fails. `kinks` (`_edge_kinks`): a step across a kink stops there, and the
# coordinate is held while the slopes on its two sides have opposite signs.
function _edge_pin(
        f::F, b0, g0, lo, hi, gtol::Float64; maxiters::Int = 100, gnorm = nothing, kinks = nothing,
        interior::Bool = false
    ) where {F}
    nb = length(b0)
    b = Float64[clamp(_laplace_value(b0[j]), lo[j], hi[j]) for j in 1:nb]
    act = zeros(Int, nb)   # 2: fixed (lo == hi, a Laplace kink), 3: held at a kink of `kinks`
    μ, drop = kinks === nothing ? (fill(NaN, nb), zeros(nb)) : kinks
    for j in 1:nb
        if lo[j] == hi[j]
            act[j] = 2
        elseif _at_re_kink(b[j], μ[j]) && b[j] != lo[j] && b[j] != hi[j]
            act[j] = 3
            b[j] = μ[j]
        elseif b[j] == lo[j] || (g0 !== nothing && isfinite(lo[j]) && g0[j] < -gtol)
            act[j] = -1
            b[j] = lo[j]
        elseif b[j] == hi[j] || (g0 !== nothing && isfinite(hi[j]) && g0[j] > gtol)
            act[j] = 1
            b[j] = hi[j]
        end
    end
    (any(!=(0), act) || kinks !== nothing || interior) || return nothing
    tight = min(gtol, 1.0e-8)
    rc = ForwardDiff.DiffResults.HessianResult(b)
    cfg = _logfb_hess_cfg(f, rc, b)
    b_try = similar(b)
    grow = 1.0
    for _ in 1:maxiters
        rc = ForwardDiff.hessian!(rc, f, b, cfg, Val(false))
        fval = Float64(ForwardDiff.DiffResults.value(rc))
        g = ForwardDiff.DiffResults.gradient(rc)
        H = ForwardDiff.DiffResults.hessian(rc)
        (isfinite(fval) && all(isfinite, g) && all(isfinite, H)) || return nothing
        for j in 1:nb
            (act[j] == -1 && g[j] > 0) && (act[j] = 0)
            (act[j] == 1 && g[j] < 0) && (act[j] = 0)
            if act[j] == 3 && !(-drop[j] <= g[j] <= 0)   # g: slope on the upper side
                act[j] = 0
                g[j] < 0 && (g[j] += drop[j]; b[j] = prevfloat(μ[j], 2))
            end
        end
        free = findall(==(0), act)
        gf = g[free]
        maximum(abs, gf; init = 0.0) <= tight &&
            (isempty(free) || _newton_at_mode(tight, gf, _newton_direction(H[free, free], gf), fval)) && break
        Δ = Float64[]
        while true
            isempty(free) && break
            d = _newton_direction(H[free, free], g[free])
            d === nothing && break
            Δ = d
            # a coordinate just released that the joint step moves back across its kink or
            # edge stays there in this step: no step length would increase f
            back = [g[j] * d < 0 && (b[j] in (lo[j], hi[j], μ[j]) || b[j] == prevfloat(μ[j], 2)) for (j, d) in zip(free, Δ)]
            any(back) || break
            for j in free[back]
                b[j] == prevfloat(μ[j], 2) && (b[j] = μ[j])
                act[j] = b[j] == μ[j] ? 3 : b[j] == lo[j] ? -1 : 1
            end
            free = free[.!back]
            Δ = Float64[]
        end
        isempty(Δ) && break
        # where log f is not concave a step is at most one local unit long: double it while it holds
        α = grow = isposdef(Symmetric(-H[free, free])) ? 1.0 : grow
        moved = false
        clamped = false
        while α >= 1.0e-8
            copyto!(b_try, b)
            pred = 0.0
            clamped = false
            for (i, j) in enumerate(free)
                b_try[j] = clamp(b[j] + α * Δ[i], lo[j], hi[j])
                # a step can also end on the location itself, one float below μ
                (b[j] < μ[j] <= nextfloat(b_try[j]) || b_try[j] < μ[j] < b[j]) && (b_try[j] = μ[j])
                clamped |= b_try[j] == lo[j] || b_try[j] == hi[j] || b_try[j] == μ[j]
                pred += g[j] * (b_try[j] - b[j])
            end
            b_try == b && break
            f_try = f(b_try)
            # the last Newton steps change f by less than its rounding error
            if isfinite(f_try) && pred > 0 && f_try >= fval + 1.0e-4 * pred - 1.0e-13 * (1 + abs(fval))
                b, b_try = b_try, b
                moved = true
                break
            end
            α /= 2
        end
        grow = α == grow ? 2 * α : max(α, 1.0)
        (moved || clamped) || break
        for j in free
            b[j] == lo[j] && (act[j] = -1)
            b[j] == hi[j] && (act[j] = 1)
            b[j] == μ[j] && (act[j] = 3)
        end
    end
    # the loop can end right after a step: test the returned point itself
    g = ForwardDiff.gradient(f, b, _logfb_grad_cfg(f, b), Val(false))
    fval = Float64(f(b))
    (isfinite(fval) && all(isfinite, g)) || return nothing
    for j in 1:nb
        act[j] in (-1, 1) && (act[j] * g[j] >= 0 || return nothing)
        act[j] == 3 && (-drop[j] <= g[j] <= 0 || return nothing)
    end
    free = findall(==(0), act)
    gn = maximum(abs, view(g, free); init = 0.0)
    # without a held coordinate the interior solve finds modes on kinks more accurately
    (gn > gtol && gnorm !== nothing && any(!=(0), act)) && (gn = gnorm(b, g, free))
    if gn > gtol   # in small units rounding errors of g exceed the tolerance; the decrement has no units
        rc = ForwardDiff.hessian!(rc, f, b, cfg, Val(false))
        Hf = ForwardDiff.DiffResults.hessian(rc)[free, free]
        _edge_full_rank(Hf) || return nothing   # the decrement misses a flat direction
        Δ = _newton_direction(Hf, g[free])
        (Δ !== nothing && 0 <= dot(g[free], Δ) <= 1.0e-10 * (1 + abs(fval))) || return nothing
        gn = gtol
    end
    return (b = b, logf = fval, g_norm = gn)
end

# Split kinks of the batch per coordinate of b: locations (held values, `_kink_up`; NaN
# without one) and slope drops, or `nothing`.
function _edge_kinks(dm::DataModel, info::REBatchInfo, tctx)
    μ = fill(NaN, get_n_b(info))
    drop = zeros(length(μ))
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        m = _split_kink(d)
        if m === nothing   # a mixture with one kink
            ks = _re_kinks(d)
            length(ks) == 1 && ((μ[j], drop[j]) = (_kink_up(ks[1][1]), ks[1][2]))
            return nothing
        end
        μ[j] = _kink_up(m)
        drop[j] = 2 / Float64(_laplace_value(scale(_kink_laplace(d))))
        return nothing
    end
    return all(isnan, μ) ? nothing : (μ, drop)
end

# `_edge_pin` for a batch that can have kinks next to its edges: an edge on one coordinate
# and a kink on another, or both on one (a truncated Laplace). Without a bounded kink
# coordinate the smooth solve is tried first.
function _edge_pin_kinks(f::F, b, g, lo, hi, gtol, kinks, gnorm) where {F}
    bounded = kinks !== nothing && any(j -> !isnan(kinks[1][j]) && (isfinite(lo[j]) || isfinite(hi[j])), eachindex(lo))
    if !bounded
        r = _edge_pin(f, b, g, lo, hi, gtol; gnorm = gnorm, interior = kinks === nothing)
        (r !== nothing || kinks === nothing) && return r
    end
    return _edge_pin(f, b, g, lo, hi, gtol; gnorm = gnorm, kinks = kinks)
end

function _edge_store!(cache::_LaplaceCache, bi::Int, r)
    _laplace_store_bstar!(cache, bi, r.b)
    _laplace_store_mode_hess!(cache.hess_cache, bi, r.b, nothing, r.logf, nothing)
    return nothing
end

# A coordinate of b on its edge (or on the exact support edge, just beyond), or within
# 1e-8 (relative) of it: an interior solve can stop there with the slope pointing out.
function _edge_reached(b, bounds)
    lo, hi = bounds
    near(v, e) = isfinite(e) && abs(v - e) <= 1.0e-8 * max(1.0, abs(e))
    return any(eachindex(lo)) do j
        v = Float64(_laplace_value(b[j]))
        v <= lo[j] || v >= hi[j] || near(v, lo[j]) || near(v, hi[j])
    end
end

# Warm start with coordinates on an edge (the previous constrained mode): solve the
# constrained problem from it directly. Returns true when the batch is done.
function _edge_pin_warm!(
        cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ_val,
        const_cache::REConstantsCache, ll_cache::_LLCache, tctx, bounds, grad_tol
    )
    w = cache.warm !== nothing ? cache.warm[bi] :
        cache.bstar_cache.has_bstar[bi] ? cache.bstar_cache.b_star[bi] : nothing
    lo, hi = bounds
    (w !== nothing && length(w) == length(lo)) || return false
    _edge_reached(w, bounds) || return false
    f = _LaplaceLogfBatch(dm, info, θ_val, const_cache, ll_cache, tctx)
    r = _edge_pin_kinks(
        f, w, nothing, lo, hi, Float64(grad_tol), ll_cache.re_kink ? _edge_kinks(dm, info, tctx) : nothing,
        _EdgeKinkNorm(dm, info, θ_val, const_cache, ll_cache)
    )
    r === nothing && return false
    _edge_store!(cache, bi, r)
    return true
end

# After an interior solve that did not reach the gradient tolerance or ended on an edge: the
# constrained mode, when a coordinate is pushed against a support edge and the result is not
# worse.
function _edge_pin_solved(
        cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ_val,
        const_cache::REConstantsCache, ll_cache::_LLCache, tctx, bounds, b, logf_b, grad_tol
    )
    lo, hi = bounds
    length(b) == length(lo) || return nothing
    f = _LaplaceLogfBatch(dm, info, θ_val, const_cache, ll_cache, tctx)
    bc = Float64[clamp(_laplace_value(b[j]), lo[j], hi[j]) for j in eachindex(lo)]
    g = ForwardDiff.gradient(f, bc, _logfb_grad_cfg(f, bc), Val(false))
    all(isfinite, g) || return nothing
    kinks = ll_cache.re_kink ? _edge_kinks(dm, info, tctx) : nothing
    gnorm = _EdgeKinkNorm(dm, info, θ_val, const_cache, ll_cache)
    not_worse(fa, fb) = fa >= fb - 1.0e-8 * (1 + abs(fb))
    # The size of a slope depends on the units and does not say whether the mode is on the edge.
    # Start on each edge that a slope points to and where log f is not lower; if that fails, on
    # all edges that a slope points to.
    be = copy(bc)
    fe = f(be)
    for j in eachindex(lo)
        e = g[j] < 0 ? lo[j] : hi[j]
        (g[j] == 0 || !isfinite(e) || be[j] == e) && continue
        be[j] = e
        f_try = f(be)
        not_worse(f_try, fe) ? (fe = f_try) : (be[j] = bc[j])
    end
    for (b0, g0) in ((be, nothing), (bc, sign.(g) .* Inf))
        r = _edge_pin_kinks(f, b0, g0, lo, hi, Float64(grad_tol), kinks, gnorm)
        r !== nothing && not_worse(r.logf, logf_b) && return r
    end
    return nothing
end

# After an interior solve that ended within `_RE_KINK_TOL` of the location of a Laplace random
# effect, or missed the gradient tolerance (it can stall where a step crosses a kink): the mode
# of the active-set solve from there, which releases a coordinate when the slopes on both sides
# of its kink have one sign (`_edge_pin` with `kinks`; edges of `bounds` as there). `nothing`
# without such a random effect, when the solve fails or the result is worse.
function _re_kink_snap(
        dm::DataModel, info::REBatchInfo, θ_val, const_cache::REConstantsCache,
        ll_cache::_LLCache, tctx, bounds, b, logf_b, grad_tol, g_norm = 0.0
    )
    tctx === nothing && return nothing
    nb = length(b)
    nb == get_n_b(info) || return nothing
    kinks = _edge_kinks(dm, info, tctx)
    kinks === nothing && return nothing
    lo = bounds === nothing ? fill(-Inf, nb) : bounds[1]
    hi = bounds === nothing ? fill(Inf, nb) : bounds[2]
    # a mode on a support edge next to the kink stays there
    hit(j) = _at_re_kink(b[j], kinks[1][j]) && _laplace_value(b[j]) != lo[j] && _laplace_value(b[j]) != hi[j]
    (g_norm > grad_tol || any(hit, 1:nb)) || return nothing
    f = _LaplaceLogfBatch(dm, info, θ_val, const_cache, ll_cache, tctx)
    r = _edge_pin(
        f, b, nothing, lo, hi, Float64(grad_tol); maxiters = max(50, 2 * nb),
        gnorm = _EdgeKinkNorm(dm, info, θ_val, const_cache, ll_cache), kinks = kinks
    )
    r === nothing && return nothing
    r.logf >= logf_b - 1.0e-8 * (1 + abs(logf_b)) || return nothing
    for j in 1:nb   # stored at the location itself
        r.b[j] == kinks[1][j] && (r.b[j] = prevfloat(r.b[j]))
    end
    return r
end

# The two steps after an interior solve that ended at b: the constrained mode on a support
# edge, then the mode at the kink of a Laplace random effect (#595). `nothing`: b stays.
function _edge_kink_finish(
        cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ_val,
        const_cache::REConstantsCache, ll_cache::_LLCache, tctx, bounds, b, logf_b, g_norm,
        grad_tol
    )
    isfinite(logf_b) || return nothing
    r = nothing
    # in large units a point far from the mode can pass `grad_tol`
    if bounds !== nothing && (
            g_norm > grad_tol || _edge_reached(b, bounds) ||
                g_norm * _laplace_prior_spread(dm, info, θ_val, ll_cache, tctx) > 1.0e-2
        )
        r = Base.invokelatest(
            _edge_pin_solved,
            cache, bi, dm, info, θ_val, const_cache, ll_cache, tctx, bounds, b, logf_b, grad_tol
        )::_HeldMode
    end
    ll_cache.re_kink || return r
    bk, fk, gk = r === nothing ? (b, logf_b, g_norm) : (r.b, r.logf, r.g_norm)
    k = Base.invokelatest(
        _re_kink_snap, dm, info, θ_val, const_cache, ll_cache, tctx, bounds, bk, fk, grad_tol, gk
    )::_HeldMode
    return k === nothing ? r : k
end

# Gradient norm of a stored mode over the coordinates that are not held on an edge by an
# outward slope (`coords`: `_edge_coords` at the mode, or nothing). `_re_kink_project` has set
# the slope of a coordinate held at a kink to 0.
function _edge_projected_norm(g, coords)
    coords === nothing && return maximum(abs, g)
    js, sg, act = coords
    gn = zero(eltype(g))
    for j in eachindex(g)
        held = any(m -> js[m] == j && act[m] && sg[m] * g[j] > 0, eachindex(js))
        held || (gn = max(gn, abs(g[j])))
    end
    return gn
end

# A mode value b near the support edge e, for the post-fit messages.
_edge_close(b, e) = isfinite(e) && abs(b - e) <= 1.0e-3 * max(1.0, abs(e), abs(b))

# REs with a stored mode near a finite support edge in the batches `bis`.
function _edge_near_res(ebe_cache, dm::DataModel, batch_infos, θu::ComponentArray, ll_cache, bis)
    ll_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    out = Symbol[]
    for bi in bis
        info = batch_infos[bi]
        b = ebe_cache.bstar_cache.b_star[bi]
        tctx = _safe_theta_ctx(dm, info, θu, ll_local)
        (tctx === nothing || length(b) != get_n_b(info)) && continue
        _edge_foreach_coord(dm, info, tctx.dists) do j, re, d
            any(e -> _edge_close(b[j], e), _edge_support(d)) && !(re in out) && push!(out, re)
            return nothing
        end
    end
    return out
end

# Post-fit summary of edge modes at the estimate: REs and level counts with a mode on the
# edge and the one-sided term applied (`handled`), and with a mode pushed against an edge
# that was not solved on it (`unhandled`: log density not finite at the edge, or the
# constrained solve failed).
function _edge_report(
        ebe_cache::_LaplaceCache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, grad_tol
    )
    handled = Dict{Symbol, Int}()
    unhandled = Dict{Symbol, Int}()
    (ebe_cache.edge && eltype(θu) <: AbstractFloat) || return (handled, unhandled)
    ll_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    tol = 100 * Float64(grad_tol)
    for (bi, info) in enumerate(batch_infos)
        get_n_b(info) == 0 && continue
        b = ebe_cache.bstar_cache.b_star[bi]
        length(b) == get_n_b(info) || continue
        tctx = _safe_theta_ctx(dm, info, θu, ll_local)
        bounds = _edge_bounds(dm, info, tctx)
        (bounds === nothing || _power_batch(dm, info, θu, const_cache, ll_local, tctx) !== nothing) && continue
        lo, hi = bounds
        g, _ = _laplace_gradb_cached!(ebe_cache, bi, dm, info, θu, const_cache, ll_local, b)
        _edge_foreach_coord(dm, info, tctx.dists) do j, re, d
            for (e, s) in ((lo[j], -1), (hi[j], 1))
                isfinite(e) || continue
                out = s * g[j]
                if _laplace_value(b[j]) == _edge_held(d, e, s) && _edge_density_finite(d, e)
                    out > 0 && (handled[re] = get(handled, re, 0) + 1)
                elseif isfinite(out) && out > tol && _edge_close(b[j], e)
                    unhandled[re] = get(unhandled, re, 0) + 1
                end
            end
            return nothing
        end
    end
    return (handled, unhandled)
end

_edge_count_text(d) = join(("$(re) ($(n) level$(n == 1 ? "" : "s"))" for (re, n) in sort!(collect(d); by = first)), ", ")

# Emits the edge-mode note (one-sided approximation applied) or warning (not applied) and
# returns whether the fit has to be marked not converged.
function _edge_postfit(
        ebe_cache::_LaplaceCache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, grad_tol, label::AbstractString
    )
    handled, unhandled = _edge_report(ebe_cache, dm, batch_infos, θu, const_cache, ll_cache, grad_tol)
    isempty(handled) ||
        @info "$(label): empirical Bayes modes lie on the support edge of the random effect(s) $(_edge_count_text(handled)) at the estimate. The one-sided Laplace approximation is used for these levels. GHQuadrature or an unbounded reparameterisation (e.g. a Normal random effect on the log scale) does not depend on it."
    isempty(unhandled) && return false
    @warn "$(label): empirical Bayes modes are pushed against the support edge of the random effect(s) $(_edge_count_text(unhandled)) at the estimate, and the one-sided Laplace approximation could not be applied there (the log density is not finite at the edge, or the constrained mode was not found). The interior Laplace formula was used for these levels, which is biased at an edge. Use GHQuadrature or an unbounded reparameterisation (e.g. a Normal random effect on the log scale). The fit is marked as not converged."
    return true
end

# A density that behaves like |x - e|^κ, κ != 0, at a support edge e (Gamma, Weibull and Beta
# with shape κ + 1) has no one-sided term: the interior formula is used, and its error grows
# as κ goes to 0 (#609). A level is reported when the estimated error exceeds this many nats;
# for κ >= 1 (shape 2 or more) the estimate stays below 0.082 at every distance.
const _EDGE_POWER_TOL = 0.1

# Log integrand in v = log(t), t = |x - e| / |b̂ - e|, relative to its value at the mode t = 1.
struct _EdgePowerLogf
    κ::Float64
    c::Float64
end
(f::_EdgePowerLogf)(v) = (f.κ + 1) * v - f.κ * expm1(v) - f.c * expm1(v)^2 / 2

# Laplace minus exact log integral over one coordinate with the power factor t^κ exact and the
# rest of log f expanded to second order at the mode, z posterior SD from the edge (z2 = z²).
function _edge_power_error(κ::Float64, z2::Float64)
    f = _EdgePowerLogf(κ, max(z2 - κ, 0.0))
    hi = 1.0
    while f(hi) > -45 && hi < 100
        hi += 1
    end
    pts = [-45 / (κ + 1), -5.0, 0.0, hi / 2, hi]
    return log(2π / z2) / 2 - log(_edge_gk_integrate(f, pts, 1.0e-6))
end

# κ of the density of `d` at its edge e on side s, from two scales below the distance h of the
# mode (but resolved in floating point next to e); NaN when the density is no power there.
function _edge_exponent(d, e::Float64, s::Int, h::Float64)
    κ(δ) = Float64(logpdf(d, e - 2 * s * δ) - logpdf(d, e - s * δ)) / log(2)
    δ = max(1.0e-4 * h, 1.0e6 * eps(e))
    κ1 = κ(δ)
    return abs(κ1 - κ(δ / 10)) <= 0.01 ? κ1 : NaN
end

# Where the batch is expanded: at its mode, or at the mode with Normal densities in place of the
# mixtures when the levels of all mixtures are integrated (`_nest_mix_term`).
function _edge_power_point(ebe_cache, bi, dm, info, θu, const_cache, cache, b, tctx)
    mix = _kink_mixture(dm, info, θu, const_cache, cache)
    (mix === nothing || length(_kink_combos(mix)) > 1) && return ebe_cache, bi, dm, const_cache, b, tctx
    dmc, ebe, cc = only(_kink_foreach_part(tuple, dm, info, θu, const_cache, cache, b, mix))
    return ebe, 1, dmc, cc, ebe.bstar_cache.b_star[1], _safe_theta_ctx(dmc, info, θu, cache)
end

# Post-fit: individuals per RE with a level whose estimated error exceeds `_EDGE_POWER_TOL`.
function _edge_power_report(
        ebe_cache::_LaplaceCache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, hmode::_HessMode
    )
    out = Dict{Symbol, Vector{Int}}()
    (ebe_cache.edge && eltype(θu) <: AbstractFloat) || return out
    llc = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    lc = get_laplace_cache(get_re_group_info(dm))
    for (bi, info) in enumerate(batch_infos)
        b0 = ebe_cache.bstar_cache.b_star[bi]
        (get_n_b(info) == 0 || length(b0) != get_n_b(info) || iszero(_batch_weight(dm, get_inds(info)))) && continue
        tctx0 = _safe_theta_ctx(dm, info, θu, llc)
        (tctx0 === nothing || _power_batch(dm, info, θu, const_cache, llc, tctx0) !== nothing) && continue
        ebe, i, dmx, cc, b, tctx = _edge_power_point(ebe_cache, bi, dm, info, θu, const_cache, llc, b0, tctx0)
        tctx === nothing && continue
        hits = Tuple{Int, Symbol, Float64, Float64}[]   # coordinate, RE, κ, distance from the edge
        _edge_foreach_coord(dm, info, tctx.dists) do j, re, d
            for (e, s) in zip(_edge_support(d), (-1, 1))
                h = s * (e - b[j])
                (isfinite(e) && h > 0 && !_edge_density_finite(d, e)) || continue
                κ = _edge_exponent(d, e, s, h)
                -1 < κ < 1 && push!(hits, (j, re, κ, h))
            end
            return nothing
        end
        isempty(hits) && continue
        P = try
            _mode_negH(ebe, i, dmx, info, θu, b, cc, llc, _batch_hmode(hmode, dmx, info, θu, b, cc, llc), tctx)
        catch err
            _is_numeric_error(err) || rethrow(err)
            continue
        end
        _edge_full_rank(-P) || continue
        Σ = inv(cholesky(Symmetric(P)))
        for (j, re, κ, h) in hits
            z2 = h^2 / Σ[j, j]
            (z2 <= _EDGE_FAR_Z^2 && abs(_edge_power_error(κ, z2)) > _EDGE_POWER_TOL) || continue
            ri = findfirst(==(re), get_re_names(lc))
            rinfo = get_re_info(info)[ri]
            lti = get_re_map(rinfo).level_to_index
            uses(i) = any(get_ind_level_ids(lc)[i][ri]) do id
                lti[id] != 0 && first(get_ranges(rinfo)[lti[id]]) == j
            end
            union!(get!(out, re, Int[]), filter(uses, get_inds(info)))
        end
    end
    return out
end

# Warns about the levels of `_edge_power_report`. `converged` is left to the optimizer: the
# estimate is an optimum of the Laplace objective, which itself is inaccurate.
function _warn_edge_power(
        ebe_cache::_LaplaceCache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, hmode::_HessMode, label::AbstractString
    )
    rep = _edge_power_report(ebe_cache, dm, batch_infos, θu, const_cache, ll_cache, hmode)
    isempty(rep) && return nothing
    txt = join(("$(re) ($(length(v)) individual$(length(v) == 1 ? "" : "s"))" for (re, v) in sort!(collect(rep); by = first)), ", ")
    @warn "$(label): the distribution of the random effect(s) $(txt) has a density that behaves like a power of the distance to a support edge with an exponent near 0 at the estimate (a Gamma, Weibull or Beta shape parameter near, but not equal to, 1), and the empirical Bayes modes of these individuals lie near that edge. The $(label) approximation is inaccurate there: the objective, and likelihood ratios and AIC computed from it, can be wrong, and the estimates can be affected. Refit with GHQuadrature at its default level = :auto."
    return nothing
end
