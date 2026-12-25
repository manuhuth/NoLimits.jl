# Batches with several coupled random effects near kinks or support edges, e.g. individuals with
# `Distributions.Laplace` effects nested in a site (#618, #607). Laplace and FOCEI only.
#
# log f is expanded to second order at the mode, without the piecewise linear or quadratic log
# densities of the coordinates J near a kink or an edge, which stay exact. Coordinates of J are
# independent given the few that couple them (the site effect), so the integral of
# exp(expansion) is a product of one-dimensional integrals, in closed form per piece, inside an
# integral over each coupling coordinate (adaptive Gauss-Kronrod). The other coordinates are
# Gaussian and eliminated first. This takes no further model evaluation, and -H may be singular,
# as for Laplace effects on both levels. The coupling is read from the zeros of H.

# At most this many nested one-dimensional quadratures.
const _NEST_MAX_DEPTH = 2

# A coordinate `v` of the reduced problem, integrated given its ancestors `anc`: in closed form
# without `kids`, else numerically, with the subtrees `kids` independent given v and `anc`.
struct _NestNode
    v::Int
    anc::Vector{Int}
    kids::Vector{_NestNode}
end

# Piece of a log density in t = b_j - o_j: ρ t - κ t²/2 + off on [lo, hi].
const _NestPiece{T} = NTuple{5, T}

# The reduced problem: c + h't - t'Q t/2 + Σ_j log Σ_pieces exp(...) in t = b_R - o. `pcs[k]` is
# empty for a coordinate without pieces; `t0` is the mode, `prim` the problem at the Float64
# values, which places the nodes.
struct _NestProblem{T, P}
    c::T
    h::Vector{T}
    Q::Matrix{T}
    pcs::Vector{Vector{_NestPiece{T}}}
    t0::Vector{Float64}
    prim::P
end

# Connected components of the coordinates D in the graph of the non-zeros of H.
function _nest_components(H::AbstractMatrix, D::Vector{Int})
    left, out = copy(D), Vector{Int}[]
    while !isempty(left)
        comp = [pop!(left)]
        k = 1
        while k <= length(comp)
            new = filter(j -> !iszero(H[j, comp[k]]), left)
            append!(comp, new)
            setdiff!(left, new)
            k += 1
        end
        push!(out, sort!(comp))
    end
    return out
end

# Nodes for the coordinates D of the batch given `anc`: in a component with two or more
# coordinates of J the one coupled to most others is taken out (from J if tied). `nothing` when
# more than `depth` nested quadratures are needed.
function _nest_tree(H::AbstractMatrix, J::Vector{Int}, D::Vector{Int}, anc::Vector{Int}, depth::Int)
    out = _NestNode[]
    for comp in _nest_components(H, D)
        Jc = filter(in(J), comp)
        isempty(Jc) && continue
        if length(Jc) == 1
            push!(out, _NestNode(only(Jc), anc, _NestNode[]))
            continue
        end
        depth == 0 && return nothing
        v = argmax(j -> (count(i -> i != j && !iszero(H[i, j]), comp), j in J), comp)
        kids = _nest_tree(H, J, setdiff(comp, v), vcat(anc, v), depth - 1)
        kids === nothing && return nothing
        push!(out, _NestNode(v, anc, kids))
    end
    return out
end

_nest_coords!(out, nodes) = foreach(n -> (push!(out, n.v); _nest_coords!(out, n.kids)), nodes)
_nest_relabel(nodes, R) =
    [_NestNode(findfirst(==(n.v), R), [findfirst(==(a), R) for a in n.anc], _nest_relabel(n.kids, R)) for n in nodes]

# The coordinates R of the nodes and the nodes with indices into R, or `nothing`.
function _nest_structure(H::AbstractMatrix, J::Vector{Int})
    all(isfinite, H) || return nothing
    nodes = _nest_tree(H, J, collect(axes(H, 1)), Int[], _NEST_MAX_DEPTH)
    nodes === nothing && return nothing
    R = Int[]
    _nest_coords!(R, nodes)
    return (R = R, nodes = _nest_relabel(nodes, R))
end

# The structure for a batch whose edge term (`_edge_corr_chol`) is a sum over three or more
# contributing coordinates, or whose -H is singular (`full` false); `nothing` otherwise. All
# arguments Float64 (`coords`, `e`: `_edge_coords`, `_edge_values`). `mixed`: coordinates with
# a mixture distribution, always integrated here.
function _nest_plan(H::AbstractMatrix, b, e, coords, full::Bool, mixed::Vector{Int} = Int[])
    js, sg, act = coords
    J = union(js, mixed)
    few(J) = full && isempty(mixed) && length(J) <= 2
    few(J) && return nothing
    if full
        C = cholesky(Symmetric(-H); check = false)
        issuccess(C) || return nothing
        Σ = inv(C)
        near(m) = sg[m] != 2 && (act[m] || abs(e[m] - b[js[m]]) <= _EDGE_FAR_Z * sqrt(Σ[js[m], js[m]]))
        J = union(js[filter(near, eachindex(js))], mixed)
        few(J) && return nothing
    end
    return _nest_structure(H, J)
end

# Expansion (logf, g, H) at x reduced to the coordinates of `st`: the Gaussian ones integrated
# out, and the others counted from the origins o. `nothing` when those have no curvature.
function _nest_reduce(logf, g, H, x, o, pcs, st, ::Type{T}) where {T}
    R = st.R
    N = setdiff(eachindex(g), R)
    Q = Matrix{T}(-H[R, R])
    h = Vector{T}(g[R])
    c = convert(T, logf)
    if !isempty(N)
        C = cholesky(Symmetric(Matrix{T}(-H[N, N])); check = false)
        issuccess(C) || return nothing
        B = Matrix{T}(-H[N, R])
        m = C \ Vector{T}(g[N])
        Q -= transpose(B) * (C \ B)
        h -= transpose(B) * m
        c += dot(g[N], m) / 2 - logdet(C) / 2 + length(N) * log(2π) / 2
    end
    κ = T[o[k] - x[j] for (k, j) in enumerate(R)]
    c += dot(h, κ) - dot(κ, Q * κ) / 2
    h -= Q * κ
    (isfinite(_laplace_value(c)) && all(v -> isfinite(_laplace_value(v)), Q) && all(v -> isfinite(_laplace_value(v)), h)) ||
        return nothing
    t0 = Float64[-_scalar_value(k) for k in κ]
    T === Float64 && return _NestProblem(c, h, Q, pcs, t0, nothing)
    val(v) = Float64(_scalar_value(v))
    prim = _NestProblem(val(c), map(val, h), map(val, Q), [map(p -> map(val, p), q) for q in pcs], t0, nothing)
    return _NestProblem(c, h, Q, pcs, t0, prim)
end

# log ∫_l^u exp(G t - P t²/2 + piece) dt. Without curvature (an individual without data) the
# slope of the piece bounds the integral; P is then set to a value that does not change it.
function _nest_mass(p::_NestPiece, G, P, l = p[1], u = p[2])
    _, _, ρ, κ, off = p
    q, β = P + κ, G + ρ
    tiny = 1.0e-18 * (abs2(_scalar_value(β)) + (isinf(p[1]) || isinf(p[2]) ? 0.0 : inv(_scalar_value(p[2] - p[1]))^2))
    if !(_scalar_value(q) > tiny)
        # no slope bounds it either: the integral is infinite (the data contradict the piece)
        ((isinf(l) && _scalar_value(β) <= 0) || (isinf(u) && _scalar_value(β) >= 0)) && return oftype(off + q + β, Inf)
        q = oftype(q, tiny)
    end
    s = sqrt(q)
    return off + (log(2π) - log(q)) / 2 +
        _edge_logint(isinf(l) ? l * one(s) : l * s, isinf(u) ? u * one(s) : u * s, β / s)
end
_nest_leaf(pcs, G, P) = length(pcs) == 1 ? _nest_mass(pcs[1], G, P) :
    length(pcs) == 2 ? _edge_lse((_nest_mass(pcs[1], G, P), _nest_mass(pcs[2], G, P))) :
    _edge_lse([_nest_mass(p, G, P) for p in pcs])

# Log density of the pieces at t (0 without pieces).
function _nest_logdensity(pcs::Vector{_NestPiece{T}}, t) where {T}
    isempty(pcs) && return zero(promote_type(T, typeof(t)))
    tv = _scalar_value(t)
    out = convert(promote_type(T, typeof(t)), -Inf)
    for (lo, hi, ρ, κ, off) in pcs
        _scalar_value(lo) <= tv <= _scalar_value(hi) || continue
        v = off + ρ * t - κ * t^2 / 2
        # two adjacent pieces meet in one point, where their values agree
        (tv == _scalar_value(lo) || tv == _scalar_value(hi)) && out > -Inf && v ≈ out && continue
        out = out == -Inf ? v : _edge_lse((out, v))
    end
    return out
end

# t ↦ log integrand of the numerical integral over the coordinate of `nd`, minus `shift`.
struct _NestIntegrand{T, P}
    p::_NestProblem{T, P}
    nd::_NestNode
    ts::Vector{T}
    G::T
    shift::Float64
end
function (f::_NestIntegrand{T})(t) where {T}
    p, v = f.p, f.nd.v
    out = f.G * t - p.Q[v, v] * t^2 / 2 + _nest_logdensity(p.pcs[v], t) - f.shift
    _scalar_value(out) == -Inf && return out
    f.ts[v] = t
    for k in f.nd.kids
        out += _nest_log(p, k, f.ts)
    end
    return out
end

function _nest_slope(p::_NestProblem, nd::_NestNode, ts)
    G = p.h[nd.v]
    for a in nd.anc
        G -= p.Q[nd.v, a] * ts[a]
    end
    return G
end

# log of the integral over the subtree of `nd` given the ancestors in `ts`; NaN on failure.
function _nest_log(p::_NestProblem{T}, nd::_NestNode, ts::Vector{T})::T where {T}
    G = _nest_slope(p, nd, ts)
    isempty(nd.kids) && return _nest_leaf(p.pcs[nd.v], G, p.Q[nd.v, nd.v])
    if T === Float64
        r = _nest_segments(_NestIntegrand(p, nd, ts, G, 0.0))
        return r === nothing ? NaN : log(r[4]) + r[3]
    end
    c = _nest_cdf(p, nd, ts, G)
    return c === nothing ? convert(T, NaN) : log(sum(c.mass)) + c.f.shift
end

# The numerical integral over the coordinate of `nd` given the ancestors in `ts`, as segments
# [lo, hi] in ascending order with their masses; f0 is the integrand f at the Float64 values.
struct _NestCDF{T, F, F0}
    f::F
    f0::F0
    lo::Vector{T}
    hi::Vector{T}
    mass::Vector{T}
end
function _nest_cdf(p::_NestProblem{T}, nd::_NestNode, ts::Vector{T}, G::T) where {T}
    p0 = T === Float64 ? p : p.prim
    ts0 = Float64[_scalar_value(t) for t in ts]
    r = _nest_segments(_NestIntegrand(p0, nd, ts0, Float64(_scalar_value(G)), 0.0))
    r === nothing && return nothing
    pts, segs, shift = r
    sort!(segs)
    # the same nodes at the Dual values; a breakpoint that is a piece bound moves with it
    bounds = T[x for q in p.pcs[nd.v] for x in (q[1], q[2])]
    ptsT = map(pts) do x
        k = findfirst(y -> _scalar_value(y) == x, bounds)
        k === nothing ? convert(T, x) : bounds[k]
    end
    f = _NestIntegrand(p, nd, copy(ts), G, shift)
    lo = T[ptsT[i] + u0 * (ptsT[i + 1] - ptsT[i]) for (i, u0, _) in segs]
    hi = T[ptsT[i] + u1 * (ptsT[i + 1] - ptsT[i]) for (i, _, u1) in segs]
    mass = T[_edge_gk15(f, l, h)[1] for (l, h) in zip(lo, hi)]
    return _NestCDF(f, _NestIntegrand(p0, nd, ts0, Float64(_scalar_value(G)), shift), lo, hi, mass)
end

# The normal node z mapped to the density of `_NestCDF`: t and its log density. Mass is counted
# from the nearer end; safeguarded Newton, then two steps in the type of the parameters.
function _nest_quantile(c::_NestCDF{T}, z::Float64) where {T}
    m = Float64[_scalar_value(x) for x in c.mass]
    s = z <= 0 ? 1 : -1
    q = max(exp(_logccdf_std(abs(z))), 1.0e-16)
    ks = s > 0 ? (1:length(m)) : (length(m):-1:1)
    i, acc, goal = 1, 0.0, q * sum(m)
    while i < length(m) && acc + m[ks[i]] < goal
        acc += m[ks[i]]
        i += 1
    end
    k = ks[i]
    part(f, t, lo, hi) = _edge_gk15(f, s > 0 ? lo : t, s > 0 ? t : hi)[1]
    l, h = Float64(_scalar_value(c.lo[k])), Float64(_scalar_value(c.hi[k]))
    a, b = l, h
    t = (a + b) / 2
    for _ in 1:100
        r = s * (acc + part(c.f0, t, l, h) - goal)
        r > 0 ? (b = t) : (a = t)
        tn = t - r * exp(-c.f0(t))
        a <= tn <= b || (tn = (a + b) / 2)
        done = abs(tn - t) <= 1.0e-14 * (h - l) + eps(t)
        t = tn
        done && break
    end
    M = sum(c.mass)
    tT = convert(T, t)
    if T <: ForwardDiff.Dual
        accT = sum(c.mass[ks[1:(i - 1)]]; init = zero(T))
        for _ in 1:2
            tT -= s * (accT + part(c.f, tT, c.lo[k], c.hi[k]) - q * M) * exp(-c.f(tT))
        end
    end
    return tT, c.f(tT) - log(M)
end

# Drop of the log integrand beyond which it is cut off, and the relative tolerance for
# |K15 - G7|, the error of the less accurate of the two rules.
const _NEST_DROP = 42.0
const _NEST_RTOL = 1.0e-7

# The point at which f has dropped by `_NEST_DROP`, or the bound `lim`, searched from x in
# direction `dir` with doubling steps; the largest value seen and where; success.
function _nest_reach(f, x::Float64, dir::Int, lim::Float64, step::Float64, best::Float64, tb::Float64)
    for _ in 1:200
        x == lim && return x, best, tb, true
        y = dir < 0 ? max(x - step, lim) : min(x + step, lim)
        fy = f(y)
        isnan(fy) && break
        fy > best && ((best, tb) = (fy, y))
        if fy < best - _NEST_DROP
            for _ in 1:3
                mid = (x + y) / 2
                f(mid) < best - _NEST_DROP ? (y = mid) : (x = mid)
            end
            return y, best, tb, true
        end
        x = y
        step *= 2
    end
    return x, best, tb, false
end

# Breakpoints, segments (interval, relative start and end), shift and value of the adaptive rule
# for a Float64 integrand; `nothing` when the integrand does not fall off or the rule fails.
function _nest_segments(f::_NestIntegrand{Float64})
    v = f.nd.v
    pcs, P = f.p.pcs[v], f.p.Q[v, v]
    lo = isempty(pcs) ? -Inf : minimum(first, pcs)
    hi = isempty(pcs) ? Inf : maximum(p -> p[2], pcs)
    r = maximum(p -> abs(p[3]), pcs; init = 0.0)
    κ = maximum(p -> p[4], pcs; init = 0.0)
    # the integrand has no feature narrower than w besides its kinks
    w = P + κ > 0 ? inv(sqrt(P + κ)) : Inf
    step = min(w, r > 0 ? inv(r) : Inf, isfinite(hi - lo) ? hi - lo : Inf)
    isfinite(step) || return nothing
    cen = _nest_centers(f, lo, hi)
    vals = map(f, cen)
    best, kb = findmax(x -> isnan(x) ? -Inf : x, vals)
    isfinite(best) || return nothing
    tb = cen[kb]
    left, best, tb, okl = _nest_reach(f, minimum(cen), -1, lo, step, best, tb)
    right, best, tb, okr = _nest_reach(f, maximum(cen), 1, hi, step, best, tb)
    (okl && okr && left < right) || return nothing
    pts = [left, right, tb]
    for p in pcs
        append!(pts, (p[1], p[2]))
    end
    pts = unique!(sort!(filter!(x -> left <= x <= right, pts)))
    segs = Tuple{Int, Float64, Float64}[]
    for i in 1:(length(pts) - 1)
        n = clamp(ceil((pts[i + 1] - pts[i]) / (32 * w)), 1, 100)
        append!(segs, [(i, (k - 1) / n, k / n) for k in 1:Int(n)])
    end
    g = _NestIntegrand(f.p, f.nd, f.ts, f.G, best)
    rule((i, u0, u1)) = _edge_gk15(g, pts[i] + u0 * (pts[i + 1] - pts[i]), pts[i] + u1 * (pts[i + 1] - pts[i]))
    res = map(rule, segs)
    while true
        tot, err = sum(first, res), sum(last, res)
        isfinite(tot) || return nothing
        if err <= _NEST_RTOL * tot
            keep = findall(x -> first(x) > 1.0e-18 * tot, res)
            return pts, segs[keep], best, tot
        end
        length(segs) < 1000 || return nothing
        k = argmax(map(last, res))
        i, u0, u1 = segs[k]
        m = (u0 + u1) / 2
        segs[k] = (i, u0, m)
        push!(segs, (i, m, u1))
        res[k] = rule(segs[k])
        push!(res, rule(segs[end]))
    end
    return
end

# Points from which the range of the integrand is searched: the mode, and with mixture leaves
# (several maxima) also the points at which a piece of a leaf is centered.
function _nest_centers(f::_NestIntegrand{Float64}, lo, hi)
    p, nd = f.p, f.nd
    cen = [p.t0[nd.v]]
    for p1 in p.pcs[nd.v]
        p1[4] > 0 && push!(cen, p1[3] / p1[4])
    end
    for k in nd.kids
        (length(p.pcs[k.v]) > 2 && !iszero(p.Q[k.v, nd.v])) || continue
        G = p.h[k.v]
        for a in k.anc
            a == nd.v || (G -= p.Q[k.v, a] * f.ts[a])
        end
        for (l, u, ρ, κ, _) in p.pcs[k.v]
            # unconstrained mean of the leaf equal to the center of the piece
            c = κ > 0 ? ρ / κ : isfinite(l) ? l : u
            isfinite(c) && push!(cen, (G - p.Q[k.v, k.v] * c) / p.Q[k.v, nd.v])
        end
    end
    return unique!(map(x -> clamp(x, lo, hi), cen))
end

# log of the integral of exp(expansion) over all coordinates; NaN on failure.
function _nest_integral(p::_NestProblem{T}, nodes) where {T}
    ts = zeros(T, length(p.h))
    return p.c + sum(nd -> _nest_log(p, nd, ts), nodes; init = zero(T))
end

# The pieces of a kink or edge coordinate j of `coords` and their origin: the kink, where the
# slopes ∓1/s stay exact, or the mode.
function _nest_kink_pieces(j::Int, x, coords, e, ::Type{T}) where {T}
    js, sg, _ = coords
    at(s) = findfirst(m -> js[m] == j && sg[m] == s, eachindex(js))
    k, l, u = at(0), at(-1), at(1)
    o = convert(T, k === nothing ? x[j] : e[k])
    lo = l === nothing ? convert(T, -Inf) : convert(T, e[l] - o)
    hi = u === nothing ? convert(T, Inf) : convert(T, e[u] - o)
    z = zero(T)
    k === nothing && return [(lo, hi, z, z, z)], o
    r = convert(T, e[at(2)])
    _kink_gap(lo * r, z) && return [(lo, hi, -r, z, z)], o
    _kink_gap(z, hi * r) && return [(lo, hi, r, z, z)], o
    return [(z, hi, -r, z, z), (lo, z, r, z, z)], o
end

# The reduced problem and the origins o from the expansion (logf, g, H) at x, or `nothing`.
# `st`: `_nest_plan`, `leaves`: `_nest_mix_leaves`.
function _nest_problem(logf, g, H, x, e, coords, st, leaves = ())
    T = promote_type(typeof(logf), eltype(g), eltype(H), eltype(x), eltype(e))
    js, sg, _ = coords
    gs = Vector{T}(g)
    c = convert(T, logf)
    pcs = [_NestPiece{T}[] for _ in st.R]
    o = Vector{T}(x[st.R])
    for (k, j) in enumerate(st.R)
        j in js || continue
        pcs[k], o[k] = _nest_kink_pieces(j, x, coords, e, T)
        m = findfirst(m -> js[m] == j && sg[m] == 2, eachindex(js))
        m === nothing && continue
        # the linear branch at x is part of log f
        s = _laplace_value(x[j] - o[k]) >= 0 ? 1 : -1
        gs[j] += s * e[m]
        c += s * e[m] * (x[j] - o[k])
    end
    isempty(leaves) || (H = Matrix{T}(H))
    for (j, d, s) in leaves
        k = findfirst(==(j), st.R)
        o[k] = _nest_origin(d)
        q = _nest_mix_pieces(d, o[k], T)
        q === nothing && return nothing
        pcs[k] = q
        # the Normal distribution of the expansion is taken out of log f
        c -= logpdf(s, x[j])
        gs[j] += (x[j] - s.μ) / s.σ^2
        H[j, j] += inv(s.σ^2)
    end
    p = _nest_reduce(c, gs, H, x, o, pcs, st, T)
    return p === nothing ? nothing : (p, o)
end

# The batch value (arguments as `_nest_problem`); NaN on failure.
function _nest_value(args...)
    r = _nest_problem(args...)
    r === nothing && return convert(promote_type(typeof(args[1]), eltype(args[5])), NaN)
    return _nest_integral(r[1], args[7].nodes)
end

# The mode b (Float64) at the Dual θ of F: the coordinates `idx` take the values v, the others
# the implicit-function derivative with the curvature P0 of F (minimum norm if it is singular:
# the value then does not depend on the direction without curvature).
function _nest_center(F, b::Vector{Float64}, P0::AbstractMatrix, idx::Vector{Int}, v)
    free = setdiff(eachindex(b), idx)
    (isempty(free) || _edge_full_rank(-P0[free, free])) && return _ghq_lift_center(F, b, P0, idx, v)
    T = promote_type(eltype(F.θ), eltype(v))
    x = convert(Vector{T}, b)
    x[idx] .= v
    Pinv = pinv(Symmetric(P0[free, free]); rtol = 1.0e-10)
    for _ in 1:(T <: ForwardDiff.Dual{<:Any, <:ForwardDiff.Dual} ? 2 : 1)
        x[free] .+= Pinv * _logfb_gradient(F, x)[free]
    end
    return x
end

# θ-gradient of the batch value of `_edge_obj_term` with structure `st`, by one ForwardDiff pass
# through the expansion at the mode that moves with θ.
function _nest_grad(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, const_cache::REConstantsCache,
        cache::_LLCache, bi::Int, coords, st; hmode::_HessMode, leaves = _ -> ()
    )
    θf = _laplace_floatize(θ)
    bf = Float64[_scalar_value(x) for x in b]
    js, _, act = coords
    held = findall(act)
    ef = _edge_values(dm, info, θf, cache, coords)
    P0 = -_laplace_hessian_b(dm, info, θf, bf, const_cache, cache, nothing, bi)
    function value(θv)
        e = _edge_values(dm, info, θv, cache, coords)
        F = _LaplaceLogfBatch(dm, info, θv, const_cache, cache)
        x = _nest_center(F, bf, P0, js[held], [e[m] + (bf[js[m]] - ef[m]) for m in held])
        H = _build_hess_b(hmode, dm, info, θv, x, const_cache, cache, nothing, bi; ctx = "nest")
        return _nest_value(F(x), _logfb_gradient(F, x), H, x, e, coords, st, leaves(θv))
    end
    cfg = ForwardDiff.GradientConfig(value, θ, ForwardDiff.Chunk(θ), _nl_tag(_TagLogfTheta(), θ))
    return ForwardDiff.gradient(value, θ, cfg, Val(false))
end

# The coordinates that `_nest_obj_term` integrates numerically or by pieces for the mode b with
# Hessian H, or `nothing` when the batch does not take that path.
function _nest_coords(dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, H, const_cache, cache::_LLCache)
    coords = _edge_coords(dm, info, θ, b, cache)
    coords === nothing && return nothing
    st = _nest_plan(H, b, _edge_values(dm, info, θ, cache, coords), coords, _edge_full_rank(H))
    (st === nothing || _kink_active_set(dm, info, θ, b, const_cache, cache)[2] !== nothing) && return nothing
    return st.R
end

# The batch term of `_edge_obj_term` as a nested integral, or `nothing` (the caller goes on).
# The value is returned in `logf`, so `logdet` cancels the constant the callers add; `nest` is
# the structure, for the gradient.
function _nest_obj_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, const_cache::REConstantsCache,
        cache::_LLCache, bi::Int, logdet, H, coords; tctx = nothing, ebe = nothing
    )
    full = logdet != Inf && _edge_full_rank(H)
    full && length(unique(coords[1])) <= 2 && return nothing
    bf = Float64[_scalar_value(x) for x in b]
    ef = _edge_values(dm, info, _laplace_floatize(θ), cache, coords)
    st = _nest_plan(map(_scalar_value, H), bf, ef, coords, full)
    st === nothing && return nothing
    # kinks of the outcome are not part of the expansion
    ks = ebe === nothing ? _kink_active_set(dm, info, θ, b, const_cache, cache)[2] :
        _kink_detect!(ebe, bi, dm, info, θ, b, const_cache, cache)
    ks === nothing || return nothing
    F = _LaplaceLogfBatch(dm, info, θ, const_cache, cache, tctx)
    logf = F(bf)
    isfinite(logf) || return nothing
    e = _edge_values(dm, info, θ, cache, coords)
    v = _nest_value(logf, _logfb_gradient(F, bf), H, bf, e, coords, st)
    isfinite(v) || return nothing
    return (logf = v - length(b) * log(2π) / 2, logdet = zero(v), nest = st)
end

function _nest_grad_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, const_cache::REConstantsCache,
        cache::_LLCache, bi::Int, coords, val; hmode::_HessMode, bstar_cache = nothing
    )
    g = _nest_grad(dm, info, θ, b, const_cache, cache, bi, coords, val.nest; hmode = hmode)
    return (
        logf = _kink_value_partials(val.logf, g, θ), logdet = val.logdet,
        grad = ComponentArray(collect(g), getaxes(θ)),
    )
end

# Mixtures with a Laplace component and several levels in the batch (#607). Given the other
# random effects the levels are independent, so the sum over the components is taken per level,
# not over all combinations. The likelihood is expanded at the mode of the model with a Normal
# distribution in place of each mixture, which is taken out again: one smooth, concave problem,
# and for a Gaussian outcome the result does not depend on it.

# Mean and variance of a component, for a truncated one a rough value (it only places the mode).
_nest_moments(d) = (mean(d), var(d))
function _nest_moments(d::Truncated)
    m, v = _nest_moments(d.untruncated)
    l, u = d.lower, d.upper
    m = l !== nothing && m < l ? oftype(m, l) : u !== nothing && m > u ? oftype(m, u) : m
    (l === nothing || u === nothing || isinf(u - l)) && return (m, v)
    return (m, min(v, (u - l)^2 / 4))
end
function _nest_surrogate(d)
    ps = _kink_parts(d)
    mv = [_nest_moments(p[2]) for p in ps]
    m = sum(exp(p[1]) * x[1] for (p, x) in zip(ps, mv))
    v = sum(exp(p[1]) * (x[2] + (x[1] - m)^2) for (p, x) in zip(ps, mv))
    return Normal(m, sqrt(v))
end

# Location of the steepest kink of d, the origin of its pieces; its mean without a kink.
function _nest_origin(d)
    ls = [_kink_laplace(p[2]) for p in _kink_parts(d) if _re_kink_splits(p[2])]
    isempty(ls) && return _nest_surrogate(d).μ
    return Distributions.location(ls[argmin([_scalar_value(scale(l)) for l in ls])])
end

# Pieces of the density of a mixture component in t = b - o, or `nothing` for a family whose log
# density is not piecewise quadratic.
_nest_pieces(d, o, ::Type{T}) where {T} = nothing
_nest_piece(::Type{T}, lo, hi, ρ, κ, off) where {T} =
    (convert(T, lo), convert(T, hi), convert(T, ρ), convert(T, κ), convert(T, off))
function _nest_pieces(d::Normal, o, ::Type{T}) where {T}
    κ = inv(d.σ^2)
    return [_nest_piece(T, -Inf, Inf, (d.μ - o) * κ, κ, logpdf(d, o))]
end
function _nest_pieces(d::Distributions.Laplace, o, ::Type{T}) where {T}
    r, k = inv(d.θ), d.μ - o
    c = -log(2 * d.θ)
    return [_nest_piece(T, k, Inf, -r, 0, c + k * r), _nest_piece(T, -Inf, k, r, 0, c - k * r)]
end
_nest_pieces(d::Uniform, o, ::Type{T}) where {T} = [_nest_piece(T, d.a - o, d.b - o, 0, 0, -log(d.b - d.a))]
_nest_pieces(d::Exponential, o, ::Type{T}) where {T} = [_nest_piece(T, -o, Inf, -inv(d.θ), 0, -log(d.θ) - o / d.θ)]
function _nest_pieces(d::Truncated, o, ::Type{T}) where {T}
    ps = _nest_pieces(d.untruncated, o, T)
    ps === nothing && return nothing
    l = d.lower === nothing ? convert(T, -Inf) : convert(T, d.lower - o)
    u = d.upper === nothing ? convert(T, Inf) : convert(T, d.upper - o)
    lm = convert(T, _trunc_logmass(d))
    out = _NestPiece{T}[]
    for (lo, hi, ρ, κ, off) in ps
        lo < l && (lo = l)
        hi > u && (hi = u)
        _scalar_value(lo) < _scalar_value(hi) && push!(out, (lo, hi, ρ, κ, off - lm))
    end
    return out
end

_nest_mix_possible(d) = all(p -> _nest_pieces(p[2], 0.0, Float64) !== nothing, _kink_parts(d))
function _nest_mix_pieces(d, o, ::Type{T}) where {T}
    out = _NestPiece{T}[]
    for (lw, c) in _kink_parts(d)
        ps = _nest_pieces(c, o, T)
        ps === nothing && return nothing
        for (lo, hi, ρ, κ, off) in ps
            push!(out, (lo, hi, ρ, κ, off + convert(T, lw)))
        end
    end
    return isempty(out) ? nothing : out
end

# (coordinate, mixture, Normal distribution in its place) for the levels that are leaves.
function _nest_mix_leaves(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache, mix)
    names = [m[2] for m in mix if m[3] == 0]
    out = Any[]
    dists = _batch_re_dists(dm, info, _symmetrize_psd_params(θ, get_fixed(get_model(dm))), cache)
    _edge_foreach_coord(dm, info, dists) do j, re, d
        (re in names && _kink_composite(d)) && push!(out, (j, d, _nest_surrogate(d)))
        return nothing
    end
    return identity.(out)
end

# Coordinates, structure and Float64 expansion of a batch with mixture leaves at the mode b of
# `dmc`, the model with the Normal distributions; `nothing` when it is not separable.
function _nest_mix_plan(dm, dmc, info, θf, b, const_cache, cache, mix; hmode)
    (length(b) == get_n_b(info) && _kink_active_set(dmc, info, θf, b, const_cache, cache)[2] === nothing) || return nothing
    lv = _nest_mix_leaves(dm, info, θf, cache, mix)
    any(l -> _nest_mix_pieces(l[2], _nest_origin(l[2]), Float64) === nothing, lv) && return nothing
    coords = something(_edge_coords(dmc, info, θf, b, cache), (Int[], Int[], Bool[]))
    e = _edge_values(dmc, info, θf, cache, coords)
    bs = Vector{Float64}(_edge_snap(b, coords, e))
    H = _build_hess_b(hmode, dmc, info, θf, bs, const_cache, cache, nothing, 1; ctx = "nest")
    st = _nest_plan(H, bs, e, coords, _edge_full_rank(H), Int[l[1] for l in lv])
    return st === nothing ? nothing : (; coords, b = bs, st)
end

function _nest_mix_value(dm, dmc, info, θ, pl, const_cache, cache, mix; hmode)
    F = _LaplaceLogfBatch(dmc, info, θ, const_cache, cache)
    e = _edge_values(dmc, info, θ, cache, pl.coords)
    H = _build_hess_b(hmode, dmc, info, θ, pl.b, const_cache, cache, nothing, 1; ctx = "nest")
    return _nest_value(
        F(pl.b), _logfb_gradient(F, pl.b), H, pl.b, e, pl.coords, pl.st,
        _nest_mix_leaves(dm, info, θ, cache, mix)
    )
end

# The term of one combination of components in `_kink_mixture_term`, as `_laplace_obj_term`.
function _nest_mix_term(
        dm::DataModel, dmc::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, mix; hmode::_HessMode, grad::Bool
    )
    θf = _laplace_floatize(θ)
    ex = _mix_plan(dm, dmc, info, θf, b, const_cache, cache, mix)
    pl = ex !== nothing && _mix_first(ex, hmode) ? nothing : _nest_mix_plan(dm, dmc, info, θf, b, const_cache, cache, mix; hmode = hmode)
    if pl === nothing
        return ex === nothing ? nothing : _mix_term(dm, dmc, info, θ, ex, const_cache, cache, mix; hmode = hmode, grad = grad)
    end
    v = _nest_mix_value(dm, dmc, info, θ, pl, const_cache, cache, mix; hmode = hmode)
    isfinite(v) || return nothing
    out = (logf = v - length(b) * log(2π) / 2, logdet = zero(v))
    grad || return out
    g = _nest_grad(
        dmc, info, θ, pl.b, const_cache, cache, 1, pl.coords, pl.st; hmode = hmode,
        leaves = θv -> _nest_mix_leaves(dm, info, θv, cache, mix)
    )
    return merge(out, (; grad = g))
end

# Mixtures whose components are all smooth on ℝ, or all log-normal (then in log b). One quadratic for a
# person is wrong for all components but one when the outcome is not linear in the effects, so every
# component gets its own. Given the shared effects s the persons are independent, and the batch is
#     ∫ Π_i Σ_k w_ik ∫ f_ik(u, s) du ds,
# with f_ik(u, s) the joint density of person i and its own effects u for component k. log f_ik is
# expanded to second order at the mode of u given s0, the shared effects of the mode with Normal
# distributions in place of the mixtures. Integrated over u this leaves exp(c + h'δ - δ'Q δ/2),
# δ = s - s0, with Q ⪰ 0 (`_mix_psd`). The rest is a sum of Gaussian terms in δ, one per combination of the
# components of all persons, and can have several distant modes (`_mix_integral`).
# shortcut: with three or more shared effects, and for outcomes without an expected curvature, a nested batch
# takes the one quadratic of `_nest_mix_plan`, which is exact for linear normal models only (`_mix_first`).
_nest_log_normal(d) = all(p -> p[2] isa LogNormal, _kink_parts(d))
_nest_smooth(d) = all(_kink_parts(d)) do p
    p[2] isa Distributions.ContinuousUnivariateDistribution && _edge_support(p[2]) == (-Inf, Inf) &&
        isempty(_re_kinks(p[2])) && all(isfinite, map(_scalar_value, _nest_moments(p[2])))
end
# All levels of a random effect can be integrated by component.
_nest_mix_levels(ds) = all(_nest_mix_possible, ds) || all(_nest_smooth, ds) || all(_nest_log_normal, ds)

# Mode of F in the coordinates `own` from x, or `nothing`.
function _mix_own_mode(F::_LaplaceLogfBatch, x::Vector{Float64}, own::Vector{Int})
    f = F(x)
    isfinite(f) || return nothing
    isempty(own) && return x
    for _ in 1:100
        g = _logfb_gradient(F, x)[own]
        H = _laplace_hessian_b(F.dm, F.info, F.θ, x, F.const_cache, F.cache, nothing, 1)[own, own]
        (all(isfinite, g) && all(isfinite, H)) || return nothing
        Δ = _newton_direction(H, g)
        Δ === nothing && return nothing
        t, y, fy = 1.0, x, -Inf
        while t > 1.0e-10
            y = copy(x)
            y[own] .+= t .* Δ
            fy = F(y)
            fy >= f + 1.0e-4 * t * dot(g, Δ) - 1.0e-13 * abs(f) && break
            t /= 2
        end
        t > 1.0e-10 || return nothing
        x, f = y, fy
        maximum(abs, t .* Δ) <= 1.0e-9 * (1 + maximum(abs, x)) && return x
    end
    return nothing
end

# Float64 part: per person its batch, the positions of its own and of the shared effects, and per
# combination of its components the model with these components and the mode. `nothing` outside the scope.
function _mix_plan(dm, dmc, info, θf, b, const_cache, cache, mix)
    (length(b) == get_n_b(info) && !_is_foce(cache) && _edge_coords(dmc, info, θf, b, cache) === nothing) || return nothing
    _nonsmooth_class(dmc, info, θf, b, const_cache, cache) == 0 || return nothing
    θ_re = _symmetrize_psd_params(θf, get_fixed(get_model(dm)))
    levels(i, ri, re) = [getproperty(d, re) for d in _batch_re_dists(dm, i, θ_re, cache)[ri]]
    charts = [rinfo.chart for rinfo in get_re_info(info)]
    for (ri, re, n) in mix
        n == 0 || continue
        ds = levels(info, ri, re)
        all(_nest_log_normal, ds) ? (charts[ri] = :log) : all(_nest_smooth, ds) || return nothing
    end
    built = [_ba_sub_batch(dm, info, i, const_cache) for i in get_inds(info)]
    count = zeros(Int, length(b))
    foreach(x -> count[x[2]] .+= 1, built)
    shared = findall(>=(2), count)
    part0 = create_random_effect_distribution(get_random(get_model(dmc))).part
    dms = Dict{Any, Any}()
    persons = map(built) do (sub, map0, _)
        own, shl = findall(j -> count[j] < 2, map0), findall(j -> count[j] >= 2, map0)
        ks = [m for (m, x) in enumerate(mix) if x[3] == 0 && !isempty(get_ranges(get_re_info(sub)[x[1]]))]
        all(m -> length(get_ranges(get_re_info(sub)[mix[m][1]])) == 1 && first(only(get_ranges(get_re_info(sub)[mix[m][1]]))) in own, ks) ||
            return nothing
        sub = _chart_batch_info(sub, [get_dim(r) for r in get_re_info(sub)], charts)
        ns = [length(_kink_parts(only(levels(sub, mix[m][1], mix[m][2])))) for m in ks]
        prod(ns) <= _KINK_MAX_PARTS || return nothing
        # the mode of the batch in the coordinates of the person
        x0 = Float64[b[j] for j in map0]
        for (rinfo, chart) in zip(get_re_info(info), charts), r in get_ranges(rinfo)
            chart === rinfo.chart && continue
            foreach(k -> map0[k] in r && (x0[k] = log(max(x0[k], 0.0))), eachindex(map0))
        end
        jm = [first(only(get_ranges(get_re_info(sub)[mix[m][1]]))) for m in ks]
        parts = map(vec(collect(Iterators.product((1:n for n in ns)...)))) do c
            part = map(k -> max(k, 1), collect(part0))
            part[ks] .= c
            dmk = get!(() -> _kink_part_dm(dm, mix, Tuple(part)), dms, part)
            F = _LaplaceLogfBatch(dmk, sub, θf, const_cache, cache)
            center = _laplace_default_b0(dmk, sub, θf, const_cache, cache)
            center[shl] = x0[shl]
            near = copy(x0)
            near[jm] = center[jm]
            fs = map(x -> (f = all(isfinite, x) ? F(x) : -Inf; isnan(f) ? -Inf : f), (center, near, x0))
            x = _mix_own_mode(F, (center, near, x0)[argmax(fs)], own)
            return x === nothing ? nothing : (; c, dm = dmk, x, P = -_laplace_hessian_b(dmk, sub, θf, x, const_cache, cache, nothing, 1))
        end
        any(isnothing, parts) && return nothing
        concave = all(q -> all(ds -> all(d -> all(_mix_log_concave, values(d)), ds), _batch_re_dists(q.dm, sub, θ_re, cache)), parts)
        return (; concave, info = sub, ks, shl, map = map0[shl], shg = [searchsortedfirst(shared, j) for j in map0[shl]], parts)
    end
    any(isnothing, persons) && return nothing
    return (; b = Vector{Float64}(b), ns = length(shared), shared, persons)
end

_mix_log_concave(d) = d isa Union{Normal, MvNormal, LogNormal, Distributions.MvLogNormal}     # the latter two in log b

# The symmetric matrix M without its negative eigenvalues, (M + |M|) / 2. In the eigenvectors V of the values,
# S = |V'M V| solves S² = (V'M V)²; from the values |λ| every step makes one more order of the partials right.
function _mix_psd(M::AbstractMatrix)
    λ, V = eigen(Symmetric(map(Float64 ∘ _scalar_value, M)))
    (isempty(λ) || λ[1] >= 0) && return M
    A = V' * M * V
    S = Matrix{eltype(A)}(Diagonal(abs.(λ)))
    d = [iszero(λ[i]) && iszero(λ[j]) ? Inf : abs(λ[i]) + abs(λ[j]) for i in eachindex(λ), j in eachindex(λ)]
    for _ in 1:_dual_order(eltype(A))
        S += (A * A - S * S) ./ d
    end
    return V * ((A + S) / 2) * V'
end
_dual_order(::Type) = 0
_dual_order(::Type{ForwardDiff.Dual{T, V, N}}) where {T, V, N} = 1 + _dual_order(V)

# Per person and combination (c, h, Q) and the places of its shared effects in δ, or `nothing`.
function _mix_quadratics(dm, dmc, info, θ::ComponentArray, pl, const_cache, cache, mix; hmode)
    T = eltype(θ)
    dual = T <: ForwardDiff.Dual
    x0 = Vector{T}(pl.b)
    if dual
        P0 = -_laplace_hessian_b(dmc, info, _laplace_floatize(θ), pl.b, const_cache, cache, nothing, 1)
        x0 = _nest_center(_LaplaceLogfBatch(dmc, info, θ, const_cache, cache), pl.b, P0, Int[], T[])
    end
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    out = map(pl.persons) do p
        ds = _batch_re_dists(dm, p.info, θ_re, cache)
        lw = [first.(_kink_parts(getproperty(only(ds[mix[m][1]]), mix[m][2]))) for m in p.ks]
        qs = map(p.parts) do q
            F = _LaplaceLogfBatch(q.dm, p.info, θ, const_cache, cache)
            x = dual ? Vector{T}(_ghq_lift_center(F, q.x, q.P, p.shl, x0[p.map])) : q.x
            H = _build_hess_b(hmode, q.dm, p.info, θ, x, const_cache, cache, nothing, 1; ctx = "mixture")
            if hmode isa ExactHessianCurvature || !p.concave
                # No expected curvature: the exact one of the outcomes (or a density with heavy tails) can be
                # negative where the data contradict the component, and the term far too large. Without its
                # negative part Q is positive semidefinite, as with the expected curvature.
                P = -_fd(ForwardDiff.hessian, z -> _re_prior_logf_batch(q.dm, p.info, θ, z, const_cache, cache), x)
                H = -(_mix_psd(P) + _mix_psd(-H - P))
            end
            r = _nest_reduce(F(x), _logfb_gradient(F, x), H, x, x[p.shl], [_NestPiece{T}[] for _ in p.shl], (; R = p.shl), T)
            return r === nothing ? nothing : (convert(T, r.c + sum(lw[j][q.c[j]] for j in eachindex(lw); init = zero(T))), r.h, r.Q)
        end
        return any(isnothing, qs) ? nothing : (p.shg, qs)
    end
    return any(isnothing, out) ? nothing : out
end

# Φ(δ) = Σ_i log Σ_k exp(c + h'δ - δ'Q δ/2), and with `deriv` its gradient and negative Hessian
#     Σ_i Σ_k π_ik v_ik  and  Σ_i [Σ_k π_ik (Q_ik - v_ik v_ik') + v̄_i v̄_i'],  v_ik = h_ik - Q_ik δ, v̄_i = Σ_k π_ik v_ik.
function _mix_phi(quads, δ::AbstractVector, deriv::Bool = false)
    T = promote_type(eltype(δ), typeof(first(first(quads)[2])[1]))
    Φ, G, N = zero(T), zeros(T, length(δ)), zeros(T, length(δ), length(δ))
    for (at, qs) in quads
        d = δ[at]
        l = T[c + dot(h, d) - dot(d, Q * d) / 2 for (c, h, Q) in qs]
        L = _edge_lse(l)
        Φ += L
        deriv || continue
        v̄ = zeros(T, length(at))
        for (lk, (_, h, Q)) in zip(l, qs)
            π_k, v = exp(lk - L), h - Q * d
            v̄ += π_k * v
            N[at, at] += π_k * (Q - v * v')
        end
        G[at] += v̄
        N[at, at] += v̄ * v̄'
    end
    return Φ, G, N
end

# Local maximum of Φ from δ (Float64), or `nothing`.
function _mix_maximum(quads, δ::Vector{Float64})
    for _ in 1:200
        Φ, G, N = _mix_phi(quads, δ, true)
        (isfinite(Φ) && all(isfinite, N)) || return nothing
        Δ = _newton_direction(-N, G)
        Δ === nothing && return nothing
        t = 1.0
        while t > 1.0e-10 && !(first(_mix_phi(quads, δ .+ t .* Δ)) >= Φ + 1.0e-4 * t * dot(G, Δ) - 1.0e-13 * abs(Φ))
            t /= 2
        end
        t > 1.0e-10 || return nothing
        δ += t .* Δ
        maximum(abs, t .* Δ) <= 1.0e-10 * (1 + maximum(abs, δ)) && return δ
    end
    return nothing
end

# The smallest and the largest derivative of a term of exp Φ in δ_j, over all combinations of components.
function _mix_slopes(quads, δ, j::Int)
    lo, hi = 0.0, 0.0
    for (at, qs) in quads
        m = findfirst(==(j), at)
        m === nothing && continue
        v = [h[m] - dot(view(Q, m, :), view(δ, at)) for (_, h, Q) in qs]
        lo += minimum(v)
        hi += maximum(v)
    end
    return lo, hi
end

# Largest h'd - d'Q d, d = (x, y), over all combinations of components and x in [xa, xb]: the derivative of a term along the
# ray through (x, y), at y > 0 with the sign of its slope there and beyond.
function _mix_ray(quads, xa, xb, y)
    return sum(quads) do (at, qs)
        i, j = findfirst(==(1), at), findfirst(==(2), at)
        maximum(qs) do (_, h, Q)
            a, b, c = 0.0, 0.0, 0.0      # c + b x - a x²
            j === nothing || (c = (h[j] - Q[j, j] * y) * y)
            if i !== nothing
                a, b = Q[i, i], h[i]
                j === nothing || (b -= 2 * Q[i, j] * y)
            end
            x = a > 0 ? clamp(b / (2 * a), xa, xb) : b > 0 ? xb : xa
            c + b * x - a * x^2
        end
    end
end

# f(j): log value at the lattice point j, and bounds of the slopes of all terms there. Both ways from 0, until
# the value is exp(-`_NEST_DROP`) below the largest one AND every term falls: no term has its center beyond.
# Returns the points with their values, and two points that enclose the centers of all terms.
function _mix_march(f, left::Base.RefValue{Int})
    out, best, a, b = Tuple{Int, Float64}[], -Inf, typemin(Int), typemax(Int)
    for s in (1, -1)
        j = s == 1 ? 0 : -1
        while true
            v, lo, hi = f(j)
            (isnan(v) || (left[] -= 1) < 0) && return nothing
            best = max(best, v)
            push!(out, (j, v))
            lo > 0 && (a = max(a, j))
            hi < 0 && (b = min(b, j))
            v < best - _NEST_DROP && (s == 1 ? hi < 0 : lo > 0) && break
            j += s
        end
    end
    return out, a, b
end

# Points of a lattice for ∫ exp Φ (one or two shared effects) and the log of its cell volume. In z = U δ
# with U'U = Σ_ik Q_ik every term of exp Φ has a covariance ≥ I, because Q_ik ⪰ 0, so the sum over the whole lattice with
# step a is off by a factor of at most 1 ± 2n exp(-2π²/a²) (3e-13 for a = 0.8). Points left out are
# exp(-`_NEST_DROP`) below the maximum. With two effects the second one is the outer coordinate: a term integrated over
# the first has the slope of the term at its conditional center, which lies between the points that
# `_mix_march` returns, and the bounds are convex and concave in between. Far out these bounds can move away with the
# second effect; the one along the ray from 0 (`_mix_ray`) then ends the sum. `nothing`: too many points.
const _MIX_STEP = 0.8
function _mix_lattice(quads, n::Int)
    P = zeros(n, n)
    for (at, qs) in quads, (_, _, Q) in qs
        P[at, at] += Q
    end
    C = cholesky(Symmetric(P); check = false)
    issuccess(C) || return nothing
    U, left = C.U, Ref(100_000)
    pts = Tuple{Float64, Vector{Float64}}[]
    function line(rest)      # the first coordinate, given the others
        point(j) = vcat((_MIX_STEP * j - dot(U[1, 2:end], rest)) / U[1, 1], rest)
        r = _mix_march(j -> (x = point(j); (first(_mix_phi(quads, x)), _mix_slopes(quads, x, 1)...)), left)
        r === nothing && return nothing
        append!(pts, [(v, point(j)) for (j, v) in r[1]])
        return _edge_lse(last.(r[1])), point(r[2]), point(r[3])
    end
    ok = n == 1 ? line(Float64[]) : _mix_march(left) do j
            y = _MIX_STEP * j / U[2, 2]
            r = line([y])
            r === nothing && return (NaN, 0.0, 0.0)
            v, xa, xb = r
            (la, ha), (lb, hb) = _mix_slopes(quads, xa, 2), _mix_slopes(quads, xb, 2)
            lo, hi, ray = min(la, lb), max(ha, hb), _mix_ray(quads, xa[1], xb[1], y)
            return v, y < 0 ? max(lo, -ray) : lo, y > 0 ? min(hi, ray) : hi
    end
    ok === nothing && return nothing
    best = maximum(first, pts)
    return [x for (v, x) in pts if v >= best - _NEST_DROP], n * log(_MIX_STEP) - logdet(C) / 2
end

# The integral as the sum over the combinations of the components of all persons, each a Gaussian integral
#     (2π)^(n/2) det(Q)^(-1/2) exp(c + h'Q⁻¹h/2),  c = Σ_i c_ik, h = Σ_i h_ik, Q = Σ_i Q_ik.
const _MIX_MAX_COMBOS = 4096
function _mix_combinations(quads, qf, n::Int)
    ns = [length(qs) for (_, qs) in quads]
    function term(quads, m, ::Type{T}) where {T}
        c, h, Q = zero(T), zeros(T, n), zeros(T, n, n)
        for (at, qs) in quads
            m, k = divrem(m, length(qs))
            c += qs[k + 1][1]
            h[at] += qs[k + 1][2]
            Q[at, at] += qs[k + 1][3]
        end
        C = cholesky(Symmetric(Q); check = false)
        return issuccess(C) ? c + dot(h, C \ h) / 2 + (n * log(2π) - logdet(C)) / 2 : convert(T, NaN)
    end
    v = [term(qf, m, Float64) for m in 0:(prod(ns) - 1)]
    all(isfinite, v) || return nothing
    T = typeof(first(first(quads)[2])[1])
    return _edge_lse([term(quads, m - 1, T) for m in findall(>=(maximum(v) - _NEST_DROP), v)])
end

_mix_float(quads) = [(at, [(Float64(_scalar_value(c)), map(Float64 ∘ _scalar_value, h), map(Float64 ∘ _scalar_value, Q)) for (c, h, Q) in qs]) for (at, qs) in quads]
# Starts for the modes of exp Φ: 0 and the centers with the same component for all persons.
_mix_starts(quads, n::Int) = map(0:maximum(q -> length(q[2]), quads)) do k
    k == 0 && return zeros(n)
    _, G, N = _mix_phi([(at, [qs[min(k, end)]]) for (at, qs) in quads], zeros(n), true)
    return Vector{Float64}(pinv(Symmetric(N)) * G)
end

# log ∫ exp Φ dδ, or `nothing`: up to two shared effects and up to `_MIX_MAX_COMBOS` combinations without
# approximation, else the sum of the Laplace approximations at the modes of exp Φ.
# shortcut: these modes are searched from 0 and from the centers with the same component for all persons; another
# mode is missed. More starts if crossed designs with many persons need them.
function _mix_integral(quads, n::Int)
    n == 0 && return first(_mix_phi(quads, Float64[]))
    qf = _mix_float(quads)
    if n <= 2
        r = _mix_lattice(qf, n)
        r === nothing || return _edge_lse([first(_mix_phi(quads, x)) for x in r[1]]) + r[2]
    end
    prod(q -> float(length(q[2])), qf) <= _MIX_MAX_COMBOS && return _mix_combinations(quads, qf, n)
    T = typeof(first(first(quads)[2])[1])
    modes, out = Vector{Float64}[], T[]
    for start in _mix_starts(qf, n)
        δ = _mix_maximum(qf, start)
        (δ === nothing || any(m -> maximum(abs, m - δ) <= 1.0e-6 * (1 + maximum(abs, δ)), modes)) && continue
        C = cholesky(Symmetric(_mix_phi(qf, δ, true)[3]); check = false)
        issuccess(C) || continue
        push!(modes, δ)
        x = Vector{T}(δ)
        for _ in 1:(T <: ForwardDiff.Dual{<:Any, <:ForwardDiff.Dual} ? 2 : T <: ForwardDiff.Dual ? 1 : 0)
            x += C \ _mix_phi(quads, x, true)[2]      # moves with θ (implicit function theorem)
        end
        Φ, _, N = _mix_phi(quads, x, true)
        push!(out, Φ + n * log(2π) / 2 - logdet(cholesky(Symmetric(N))) / 2)
    end
    return isempty(out) ? nothing : _edge_lse(out)
end

# The term of one combination of components of the batch, as `_nest_mix_term`.
function _mix_term(dm, dmc, info, θ::ComponentArray, pl, const_cache, cache, mix; hmode, grad::Bool)
    function value(θv)
        q = _mix_quadratics(dm, dmc, info, θv, pl, const_cache, cache, mix; hmode)
        v = q === nothing ? nothing : _mix_integral(q, pl.ns)
        return v === nothing ? convert(eltype(θv), NaN) : convert(eltype(θv), v)
    end
    v = value(θ)
    isfinite(v) || return nothing
    out = (logf = v - length(pl.b) * log(2π) / 2, logdet = zero(v))
    grad || return out
    cfg = ForwardDiff.GradientConfig(value, θ, ForwardDiff.Chunk(θ), _nl_tag(_TagLogfTheta(), θ))
    return merge(out, (; grad = ForwardDiff.gradient(value, θ, cfg, Val(false))))
end

# Error estimate for the expansions of `_mix_plan` at s0: the change of the batch value when the persons are
# expanded at the highest mode of Φ instead. For outcomes without an expected curvature, where a component that
# the data contradict can pull the shared effects far from s0; 0 elsewhere. In 400 simulated sites with gamma and t
# outcomes it found 43 of 48 errors above 0.5.
const _MIX_ERROR = 0.5
function _mix_error(dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, const_cache, cache::_LLCache)
    (cache.re_kink && get_n_b(info) > 0 && length(b) == get_n_b(info)) || return 0.0
    mix = _kink_mixture(dm, info, θ, const_cache, cache)
    (mix === nothing || !_kink_leaves(mix)) && return 0.0
    rs = _kink_foreach_part(dm, info, θ, const_cache, cache, b, mix) do dmc, ebe, cc
        bc = ebe.bstar_cache.b_star[1]
        hmode = ExactHessianCurvature()
        # With the expected curvature the error stayed below 0.5 per site in simulations.
        _kink_has_fisher(dmc, info, θ, bc, cc, cache) && return (-Inf, 0.0)
        function quads(x)
            pl = _mix_plan(dm, dmc, info, θ, x, cc, cache, mix)
            return pl === nothing || pl.ns == 0 ? nothing : (_mix_quadratics(dm, dmc, info, θ, pl, cc, cache, mix; hmode), pl)
        end
        r = quads(bc)
        (r === nothing || r[1] === nothing) && return (-Inf, 0.0)
        q, pl = r
        !_mix_first(pl, hmode) && _nest_mix_plan(dm, dmc, info, θ, bc, cc, cache, mix; hmode) !== nothing && return (-Inf, 0.0)
        v = _mix_integral(q, pl.ns)
        modes = filter(!isnothing, [_mix_maximum(q, δ) for δ in _mix_starts(q, pl.ns)])
        (v === nothing || isempty(modes)) && return (-Inf, 0.0)
        x = copy(pl.b)
        x[pl.shared] .+= argmax(δ -> first(_mix_phi(q, δ)), modes)
        r = quads(x)
        v2 = r === nothing || r[1] === nothing ? nothing : _mix_integral(r[1], pl.ns)
        return v2 === nothing ? (-Inf, 0.0) : (v, abs(v - v2))
    end
    best = maximum(first, rs)
    return maximum(r -> r[1] >= best - 5 ? r[2] : 0.0, rs)
end

# Several levels of a mixture in the batch that are not integrated by component: the ordinary single
# expansion then takes the whole mixture.
function _mix_unsplit(dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, const_cache, cache::_LLCache; ghq::Bool)
    (cache.re_kink && get_n_b(info) > 0 && length(b) == get_n_b(info)) || return false
    tctx = _safe_theta_ctx(dm, info, θ, cache)
    tctx === nothing && return false
    mix = _kink_mixture(dm, info, θ, const_cache, cache)
    split = mix === nothing ? Int[] : first.(mix)
    any(enumerate(get_re_names(get_laplace_cache(get_re_group_info(dm))))) do (ri, re)
        length(tctx.dists[ri]) > 1 && !(ri in split) && any(d -> _kink_composite(getproperty(d, re)), tctx.dists[ri])
    end && return true
    (mix === nothing || !_kink_leaves(mix)) && return false
    r = ghq ? _ghq_kink_mixture_ll(dm, info, θ, const_cache, cache, 1, b, mix, true, nothing, (;)) :
        _kink_mixture_term(dm, info, θ, b, const_cache, cache, mix; hessian = Laplace().hessian, hmode = ExactHessianCurvature(), grad = false)
    return r === nothing
end

# Warns about such batches; returns whether it did.
function _warn_mix_unsplit(label::AbstractString, dm::DataModel, infos, θ::ComponentArray, bstars, const_cache, cache; ghq::Bool, fit::Bool = false)
    c = cache isa AbstractVector ? cache[1] : cache
    c.re_kink || return false
    n = count(zip(infos, bstars)) do (info, b)
        b !== nothing && !iszero(_batch_weight(dm, get_inds(info))) &&
            _mix_unsplit(dm, info, _laplace_floatize(θ), b, const_cache, c; ghq)
    end
    bad = 0
    if !ghq
        err = [
            b === nothing || iszero(_batch_weight(dm, get_inds(info))) ? 0.0 :
                _mix_error(dm, info, _symmetrize_psd_params(_laplace_floatize(θ), get_fixed(get_model(dm))), b, const_cache, c) for (info, b) in zip(infos, bstars)
        ]
        bad = count(>(_MIX_ERROR), err)
        bad > 0 && @warn "$(label): in $(_re_kink_batches(bad)) with several levels of a mixture random effect the value depends on the point at which the components are expanded (largest difference $(round(maximum(err); digits = 2))), so it can be off by as much or more. This happens where the data contradict a component, for outcomes without a closed-form expected information (such as Gamma or TDist). GHQuadrature (for normal components), SAEM and MCEM do not depend on this point.$(fit ? " The fit is marked as not converged." : "")"
    end
    n == 0 && return bad > 0
    @warn "$(label): in $(_re_kink_batches(n)) several levels of a mixture random effect share another random effect, and their components cannot be integrated separately. The whole mixture is approximated around one mode there, so the value can be far off. Use $(ghq ? "" : "GHQuadrature (for normal components), ")SAEM or MCEM$(ghq ? ", or Laplace for normal or log-normal components" : "").$(fit ? " The fit is marked as not converged." : "")"
    return true
end

# Whether the expansions by component go before the one quadratic of `_nest_mix_plan`. Not for outcomes without an
# expected curvature: the exact one at a component that the data contradict says little about the likelihood
# farther away, and the value was up to 27 too high in simulated sites with t outcomes (one quadratic: 1.7 off).
_mix_first(ex, hmode) = ex.ns <= 2 && !(hmode isa ExactHessianCurvature)

# The levels of the mixtures are integrated separately.
function _nest_mix_covered(dm, dmc, info, θf, b, const_cache, cache, mix; ghq::Bool)
    if ghq
        mk = _ghq_mix_measure(dm, dmc, info, θf, const_cache, cache, b, mix)
        return mk !== nothing && _kink_rule_error(mk, dmc, info, θf, const_cache, cache) <= _KINK_RULE_TOL
    end
    hmode = _kink_has_fisher(dmc, info, θf, b, const_cache, cache) ? _FOCEIHess(true) : _ExactHess()
    pl = _nest_mix_plan(dm, dmc, info, θf, b, const_cache, cache, mix; hmode = hmode)
    return pl !== nothing && isfinite(_nest_mix_value(dm, dmc, info, θf, pl, const_cache, cache, mix; hmode = hmode))
end

# The normal node z mapped to the density q(t) ∝ exp(G t - P t²/2) Σ_pieces exp(...): t and
# log q(t). The quantile lies between those of the pieces; safeguarded Newton on the log of the
# smaller tail, with two final steps in the type of the parameters for the partials.
function _nest_map(pcs, G, P, z::Float64)
    side = z <= 0 ? -1 : 1
    lz = _logccdf_std(side * z)
    function tail(t, pcs, G, P)   # log mass beyond t
        m = [
            side < 0 ? _nest_mass(p, G, P, p[1], p[2] < t ? p[2] : t) : _nest_mass(p, G, P, p[1] > t ? p[1] : t, p[2])
                for p in pcs if side < 0 ? p[1] < t : p[2] > t
        ]
        return isempty(m) ? oftype(G * t, -Inf) : _edge_lse(m)
    end
    dens(t, pcs, G, P) = G * t - P * t^2 / 2 + _nest_logdensity(pcs, t)
    pv = [map(_scalar_value, p) for p in pcs]
    Gv, Pv = _scalar_value(G), _scalar_value(P)
    Mv = _nest_leaf(pv, Gv, Pv)
    qs = map(pv) do (l, u, ρ, κ, _)
        s = sqrt(max(Pv + κ, 1.0e-18 * (abs2(Gv + ρ) + (isinf(u - l) ? 0.0 : inv(u - l)^2))))
        first(_tn_map((Gv + ρ) / s, l * s, u * s, z)) / s
    end
    a, b = extrema(qs)
    t = a
    for k in 1:100
        (b - a) <= 1.0e-14 * (abs(a) + abs(b)) && break
        t = k == 1 ? (a + b) / 2 : t
        h = tail(t, pv, Gv, Pv) - Mv - lz
        (side * h < 0) ? (b = t) : (a = t)
        tn = t + side * h * exp(tail(t, pv, Gv, Pv) - dens(t, pv, Gv, Pv))
        a < tn < b || (tn = (a + b) / 2)
        done = abs(tn - t) <= 1.0e-13 * abs(tn)
        t = tn
        done && break
    end
    M = _nest_leaf(pcs, G, P)
    tT = convert(typeof(M), t)
    if typeof(M) <: ForwardDiff.Dual
        for _ in 1:2
            lt = tail(tT, pcs, G, P)
            tT += side * (lt - M - lz) * exp(lt - dens(tT, pcs, G, P))
        end
    end
    return tT, dens(tT, pcs, G, P) - M
end

# Mean and variance of the density of `_nest_map` by a 9-point rule.
function _nest_mean_var(pcs, G, P)
    z, lw = _LOGITNORMAL_MEAN_RULES[9]
    ts = [_nest_map(pcs, G, P, zk)[1] for zk in z]
    m = sum(exp.(lw) .* ts)
    return m, sum(exp.(lw) .* abs2.(ts .- m))
end

# Gaussian sites exp(ν t - τ t²/2) in place of the piecewise densities of the coordinates with
# pieces: a fixed number of damped sweeps of expectation propagation for exp(h't - t'Q t/2), so
# the sites are a differentiable function of h, Q and the pieces. They only place nodes.
const _KINK_SITE_SWEEPS = 8
function _kink_sites(h::Vector{T}, Q::Matrix{T}, pcs) where {T}
    ks = findall(!isempty, pcs)
    τ, ν = zeros(T, length(h)), zeros(T, length(h))
    for k in ks
        m, v = _nest_mean_var(pcs[k], h[k], Q[k, k])
        (isfinite(_laplace_value(m)) && _laplace_value(v) > 0) || return nothing
        # a mixture can be wider than the Gaussian factor alone
        τ[k] = _laplace_value(inv(v) - Q[k, k]) > 0 ? inv(v) - Q[k, k] : inv(v)
        ν[k] = m * (τ[k] + Q[k, k]) - h[k]
    end
    for _ in 1:_KINK_SITE_SWEEPS
        C = cholesky(Symmetric(Q + Diagonal(τ)); check = false)
        issuccess(C) || return nothing
        Σ = inv(C)
        μ = Σ * (h + ν)
        for k in ks
            Pc, Gc = inv(Σ[k, k]) - τ[k], μ[k] / Σ[k, k] - ν[k]
            m, v = _nest_mean_var(pcs[k], Gc, Pc)
            (isfinite(_laplace_value(m)) && _laplace_value(v) > 0 && _laplace_value(inv(v) - Pc) > 0) || continue
            τ[k] = (τ[k] + inv(v) - Pc) / 2
            ν[k] = (ν[k] + m / v - Gc) / 2
        end
    end
    return (; τ, ν)
end
