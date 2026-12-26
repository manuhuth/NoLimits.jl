# Laplace/FOCEI value of batches with a random effect whose density is a power of the distance
# to a support edge: Gamma, Weibull, Beta and relatives, shifted, scaled or truncated (#609).
#
# No Gaussian describes such a density near its edge, so only ℓ(b), the data log likelihood plus
# the log densities of the other random effects, is expanded to second order, and the densities
# p_j of the coordinates S stay exact:
#     Z = ∫ Π_S p_j(b_j) exp(ℓ(m) + g'(b - m) - (b - m)'P(b - m)/2) db,
# g = ∇ℓ(m), P the curvature of the method for ℓ. The other coordinates integrate in closed form
# and one coordinate in S needs a one-dimensional rule without model evaluations. Several are
# combined by expectation propagation: a Gaussian factor exp(ν_j u - λ_j u²/2), u = b_j - m_j,
# per coordinate that matches mean and variance of the exact one-dimensional marginal; exact when
# P does not couple them. The expansion point m is the mean of the approximating density (the
# fixed point m = E[b]); without S it is the mode, and it exists for every shape.

# Canonical form of a coordinate: b = loc + σ z with z = exp(t), z^κ ~ Gamma(a/κ) (`beta` false),
# or z = logistic(t) ~ Beta(a, κ); `c` = (a, κ, log constant of the density of t, loc, σ, tl, tu)
# with the truncation bounds tl, tu of t.
struct _PowerCoord{T}
    beta::Bool
    c::SVector{7, T}
end

_power_base(d) = nothing
_power_base(d::Union{Gamma, Erlang}) =
    (a = float(d.α); (false, (a, 1, -loggamma(a), 0, d.θ)))
_power_base(d::Chisq) = (a = d.ν / 2; (false, (a, 1, -loggamma(a), 0, 2)))
_power_base(d::Chi) = (false, (d.ν, 2, log(2) - loggamma(d.ν / 2), 0, sqrt(2)))
_power_base(d::Weibull) = (false, (d.α, d.α, log(d.α), 0, d.θ))
_power_base(d::Rayleigh) = (false, (2, 2, log(2), 0, sqrt(2) * d.σ))
_power_base(d::Beta) = (true, (d.α, d.β, -logbeta(d.α, d.β), 0, 1))
# finite density at the edge: one-sided term (laplace_edge.jl) unless the batch is treated here
_power_base(d::Exponential) = (false, (1, 1, 0, 0, d.θ))
_power_base(d::Uniform) = (true, (1, 1, 0, d.a, d.b - d.a))
_power_strict(d) = true
_power_strict(::Union{Exponential, Uniform}) = false
_power_strict(d::Distributions.AffineDistribution) = _power_strict(d.ρ)
_power_strict(d::Truncated) = _power_strict(d.untruncated)

_power_t(beta, z) = beta ? (z <= 0 ? -oftype(z, Inf) : z >= 1 ? oftype(z, Inf) : log(z) - log1p(-z)) :
    (z <= 0 ? -oftype(z, Inf) : log(z))

_power_coord(d) = nothing
function _power_coord(d::Distributions.ContinuousUnivariateDistribution)
    r = _power_base(d)
    r === nothing && return nothing
    return _PowerCoord(r[1], SVector(promote(float.(r[2])..., -Inf, Inf)))
end
function _power_coord(d::Distributions.AffineDistribution)
    p = _power_coord(d.ρ)
    p === nothing && return nothing
    a, κ, C, loc, σ, tl, tu = p.c
    return _PowerCoord(p.beta, SVector(promote(a, κ, C, d.μ + d.σ * loc, d.σ * σ, tl, tu)))
end
function _power_coord(d::Truncated)
    p = _power_coord(d.untruncated)
    p === nothing && return nothing
    a, κ, C, loc, σ, tl, tu = p.c
    lo = d.lower === nothing ? -Inf : d.lower
    hi = d.upper === nothing ? Inf : d.upper
    σ < 0 && ((lo, hi) = (hi, lo))
    t1 = isinf(lo) ? tl : max(tl, _power_t(p.beta, (lo - loc) / σ))
    t2 = isinf(hi) ? tu : min(tu, _power_t(p.beta, (hi - loc) / σ))
    return _PowerCoord(p.beta, SVector(promote(a, κ, C - _trunc_logmass(d), loc, σ, t1, t2)))
end

# Families without an edge of finite density or a kink: their log density is expanded.
_power_smooth(d) = d isa Union{
    Normal, LogNormal, LogitNormal, TDist, Cauchy, Logistic, Gumbel, SkewNormal, InverseGamma,
    InverseGaussian, Frechet,
}
_power_smooth(d::Distributions.AffineDistribution) = _power_smooth(d.ρ)

# (coordinate, canonical form) of the coordinates in S, or `nothing` for a batch that keeps the
# other formulas: none of the families above, or a coordinate with another edge of finite
# density or a kink. Decided by the distribution types, never by θ.
function _power_coords(dm::DataModel, info::REBatchInfo, dists, ::Type{T}) where {T}
    out = Tuple{Int, _PowerCoord{T}}[]
    strict = false
    other = false
    _edge_foreach_coord(dm, info, dists) do j, _, d
        p = _power_coord(d)
        if p !== nothing
            push!(out, (j, _PowerCoord{T}(p.beta, SVector{7, T}(p.c))))
            strict |= _power_strict(d)
        else
            other |= !_power_smooth(d)
        end
        return nothing
    end
    return strict && !other ? out : nothing
end

_power_valid(p::_PowerCoord) = all(i -> isfinite(p.c[i]), 1:5) && p.c[1] > 0 && p.c[2] > 0 &&
    !iszero(p.c[5]) && p.c[6] < p.c[7]
function _power_inside(p::_PowerCoord, x)
    z = (x - p.c[4]) / p.c[5]
    return z > 0 && (!p.beta || z < 1) && p.c[6] < _power_t(p.beta, z) < p.c[7]
end

# log density of b at x with its first two x-derivatives; `barrier`: those of the Jacobian term
# |dx/dt| alone, which turns the density of b into the one of t (unimodal for every shape).
function _power_logp(beta::Bool, c, x; barrier::Bool = false)
    a, κ, C, loc, σ = c[1], c[2], c[3], c[4], c[5]
    z = (x - loc) / σ
    if beta
        e1, e2 = barrier ? (one(a), one(a)) : (a - 1, κ - 1)
        return SVector(
            e1 * log(z) + e2 * log1p(-z) + (barrier ? zero(C) : C - log(abs(σ))),
            (e1 / z - e2 / (1 - z)) / σ, -(e1 / z^2 + e2 / (1 - z)^2) / σ^2
        )
    end
    barrier && return SVector(log(z), 1 / (σ * z), -1 / (σ * z)^2)
    w = z^κ
    return SVector(
        (a - 1) * log(z) - w + C - log(abs(σ)), ((a - 1) - κ * w) / (σ * z),
        -((a - 1) + κ * (κ - 1) * w) / (σ * z)^2
    )
end

_log1pexp(t) = t > 0 ? t + log1p(exp(-t)) : log1p(exp(t))

# Integrand p(t) exp(r u - τ u²/2), u = b - m, in t. A curvature τ < 0 of the data term has no
# finite integral against an exponential tail: there the parabola is replaced by a function of
# the same value, slope and curvature at m that grows like the tail, u ↦ z^κ (`mode` 1, and 2
# where also the slope term would win over the tail). Both agree with the parabola at τ = 0.
# The density bears this for -τ h² < κ² z(m)^κ (upper tail) and < a κ (towards the edge); from 0.9
# of these on, the rest `E` of the curvature goes to the bounded 1 - exp(-s²/2), s = t - t(m).
struct _PowerIntegrand{T}
    p::_PowerCoord{T}
    tm::T
    h::T    # m - loc
    R::T    # r h (beta: r σ)
    Q::T    # τ h² (beta: τ σ²)
    E::T
    mode::Int
end
_power_limits(c, tm) = (c[2]^2 * exp(c[2] * tm), c[1] * c[2])
function _PowerIntegrand(p::_PowerCoord, m, r, τ)
    c = p.c
    h = m - c[4]
    s = p.beta ? c[5] : h
    R, Q = r * s, τ * s^2
    mode = (p.beta || τ >= 0 || isfinite(c[7])) ? 0 : (c[2] < 1 && R > 0) ? 2 : 1
    T = promote_type(eltype(c), typeof(R), typeof(Q))
    tm = _power_t(p.beta, h / c[5])
    Q, E = convert(T, Q), zero(T)
    if mode > 0
        for lim in _power_limits(c, tm)
            x = -Q / lim - 0.9
            x > 0 || continue
            e = lim * (x + 0.05 * expm1(-x / 0.05))   # zero with zero slope at x = 0
            Q += e
            E += e
        end
    end
    return _PowerIntegrand{T}(_PowerCoord{T}(p.beta, SVector{7, T}(c)), tm, h, R, Q, E, mode)
end
# curvature beyond the limits of the density
function _power_over(p::_PowerCoord, m, τ)
    (p.beta || τ >= 0 || isfinite(p.c[7])) && return false
    h = m - p.c[4]
    return -τ * h^2 >= minimum(_power_limits(p.c, _power_t(false, h / p.c[5])))
end
# (log integrand, u) at t
@inline function (f::_PowerIntegrand)(t)
    a, κ, C = f.p.c[1], f.p.c[2], f.p.c[3]
    if f.p.beta
        v = (z = inv(1 + exp(-t)); z - f.h / f.p.c[5])
        return C - a * _log1pexp(-t) - κ * _log1pexp(t) + f.R * v - f.Q * v^2 / 2, f.p.c[5] * v
    end
    s = t - f.tm
    v = expm1(s)
    tilt = if f.mode == 0
        f.R * v - f.Q * v^2 / 2
    elseif f.mode == 1
        f.R * v - f.Q / κ^2 * (expm1(κ * s) - κ * s)
    else
        B = (f.R - f.Q) / κ
        (f.R - B) * s + B * expm1(κ * s) / κ
    end
    iszero(f.E) || (tilt -= f.E * expm1(-s^2 / 2))
    return C + a * t - exp(κ * t) + tilt, f.h * v
end

# Float64 rule in t for the integrand, scaled with exp(-M). `n0` > 0: trapezoidal rule whose first
# n0 nodes are the rule of twice the step, which checks it without further evaluations.
struct _PowerRule
    ts::Vector{Float64}
    ws::Vector{Float64}
    M::Float64
    n0::Int
end

# the moments of steps 2h (z, weights of step h) and h agree; the finer ones are then far better
function _power_agree(z0, z1, z2, s0, s1, s2)
    (z0 > 0 && s0 > 0) || return false
    v = s2 / s0 - (s1 / s0)^2
    sd = sqrt(abs(v))
    return abs(s0 / (2 * z0) - 1) < 1.0e-5 && abs(s1 / s0 - z1 / z0) < 1.0e-5 * sd &&
        abs(s2 / s0 - z2 / z0) < 1.0e-5 * (sd^2 + abs(s1 / s0) * sd)
end

const _POWER_CUT = 42.0   # log size at which the tails are cut
const _POWER_C = 0.3      # node spacing grows like cosh(_POWER_C s) away from the peak
function _power_trapezoid(f::_PowerIntegrand{Float64}, M, t0, w, lo, hi)
    ts = Float64[]
    ws = Float64[]
    sl, sh = (asinh(_POWER_C * (x - t0) / w) / _POWER_C for x in (lo, hi))
    s0 = s1 = s2 = 0.0
    h = 1.0
    for level in 0:5
        z0, z1, z2 = s0, s1, s2
        n0 = length(ts)
        # new nodes: all multiples of h on level 0, then the odd ones
        for k in ceil(Int, sl / h):floor(Int, sh / h)
            level > 0 && iseven(k) && continue
            e = exp(_POWER_C * k * h)
            t = t0 + w * (e - inv(e)) / (2 * _POWER_C)
            v, u = f(t)
            g = w * (e + inv(e)) / 2
            push!(ts, t)
            push!(ws, g)
            p = g * exp(v - M)
            isfinite(p) && isfinite(u) || continue
            s0 += p
            s1 += p * u
            s2 += p * u^2
        end
        _power_agree(z0, z1, z2, s0, s1, s2) && return _PowerRule(ts, h .* ws, M, n0)
        h /= 2
    end
    return nothing
end

# `nothing` when the integral does not converge
function _power_rule(f::_PowerIntegrand{Float64})
    a, κ, _, _, σ, tl, tu = f.p.c
    # weighted with the square of b - loc, so that the variance is resolved too
    l(t) = (v = f(t)[1] + (f.p.beta ? 0.0 : 2 * max(t - f.tm, 0.0)); isnan(v) ? -Inf : v)
    cand = (f.p.beta ? log(a / κ) : log(a / κ) / κ, f.tm, f.tm, f.tm)
    if f.Q > 0 && f.mode == 0   # center of the data term
        z = f.p.beta ? f.h / σ + f.R / f.Q : (f.h / σ) * (1 + f.R / f.Q)
        tc = _power_t(f.p.beta, z)
        isfinite(tc) && (cand = (cand[1], f.tm, tc, (cand[1] + tc) / 2))
    end
    cand = map(t -> clamp(t, tl, tu), cand)
    ls = map(l, cand)
    M, k = findmax(ls)
    isfinite(M) || return nothing
    t0 = cand[k]
    # climb to the peak next to the best candidate
    w = 1.0
    for _ in 1:60
        up, dn = l(min(t0 + w, tu)), l(max(t0 - w, tl))
        if max(up, dn) > M
            t0 = up >= dn ? min(t0 + w, tu) : max(t0 - w, tl)
            M = max(up, dn)
        elseif min(M - up, M - dn) > 0.5 && w > 1.0e-12
            w /= 2
        else
            break
        end
    end
    lo, hi = minimum(cand), maximum(cand)
    lo = min(lo, t0)
    hi = max(hi, t0)
    d = w
    while lo > tl && l(lo) > M - _POWER_CUT
        lo = max(lo - d, tl)
        d *= 1.5
        d > 1.0e6 && return nothing
    end
    d = w
    while hi < tu && l(hi) > M - _POWER_CUT
        hi = min(hi + d, tu)
        d *= 1.5
        d > 1.0e6 && return nothing
    end
    # an untruncated integrand is analytic and decays on both sides: trapezoidal rule in s,
    # t = t0 + w sinh(c s)/c, halved until the moments agree
    if lo > tl && hi < tu || (isinf(tl) && isinf(tu))
        w = min(w, 1 / max(κ, f.p.beta ? a : κ))
        r = _power_trapezoid(f, M, t0, w, lo, hi)
        r === nothing || return r
    end
    # else adaptive G7-K15
    pts = Float64[lo, hi, t0]
    d = 2w
    while d < hi - lo
        t0 - d > lo && push!(pts, t0 - d)
        t0 + d < hi && push!(pts, t0 + d)
        d *= 3
    end
    sort!(unique!(pts))
    ts = Float64[]
    ws = Float64[]
    stack = [(pts[i], pts[i + 1]) for i in 1:(length(pts) - 1)]
    total = 0.0
    n = 0
    buf_t = Vector{Float64}(undef, 15)
    buf_w = Vector{Float64}(undef, 15)
    while !isempty(stack)
        (x0, x1) = pop!(stack)
        c, h = (x0 + x1) / 2, (x1 - x0) / 2
        K = G = 0.0
        for i in 1:15
            ii = i <= 8 ? i : 16 - i
            t = i <= 8 ? c - h * _EDGE_XGK[ii] : c + h * _EDGE_XGK[ii]
            e = exp(l(t) - M)
            buf_t[i] = t
            buf_w[i] = h * _EDGE_WGK[ii]
            K += buf_w[i] * e
            iseven(ii) && (G += h * _EDGE_WG[ii ÷ 2] * e)
        end
        n += 1
        # the mass near the peak is of order w
        if abs(K - G) > 1.0e-8 * max(total, w) && n < 400 && h > 1.0e-13 * max(1.0, abs(c))
            push!(stack, (x0, c), (c, x1))
            continue
        end
        isfinite(K) || return nothing
        total += K
        K > 1.0e-18 * w || continue
        append!(ts, buf_t)
        append!(ws, buf_w)
    end
    return total > 0 ? _PowerRule(ts, ws, M, 0) : nothing
end

# log Z, mean and variance of u under the integrand, on the Float64 nodes `rule`; the nodes move
# with finite truncation bounds.
function _power_moments(p::_PowerCoord, m, r, τ, rule::_PowerRule)
    f = _PowerIntegrand(p, m, r, τ)
    ts, ws, M = rule.ts, rule.ws, rule.M
    tl, tu = f.p.c[6], f.p.c[7]
    vl, vu = _laplace_value(tl), _laplace_value(tu)
    bl, bu = isfinite(vl), isfinite(vu)
    T = typeof(f.tm)
    q = bl && bu ? (tu - tl) / (vu - vl) : one(T)
    s0 = s1 = s2 = zero(T)
    for i in eachindex(ts)
        l, u = if bl || bu
            f(bl ? tl + (ts[i] - vl) * q : tu + (ts[i] - vu))
        else
            f(ts[i])
        end
        _laplace_value(l) - M > -200 || continue   # partials 0 * Inf of an underflowing term
        e = ws[i] * exp(l - M)
        s0 += e
        s1 += e * u
        s2 += e * u^2
    end
    μ = s1 / s0
    return SVector(log(s0 * q) + M, μ, s2 / s0 - μ^2)
end

# Jacobian of the moments in (c, m, r, τ); C only shifts log Z.
function _power_moments_jac(p::_PowerCoord{Float64}, m, r, τ, rule::_PowerRule)
    c = p.c
    J = zeros(MMatrix{3, 10})
    J[1, 3] = 1
    if isinf(c[6]) && isinf(c[7])
        J[:, SVector(1, 2, 4, 5, 8, 9, 10)] .= ForwardDiff.jacobian(SVector(c[1], c[2], c[4], c[5], m, r, τ)) do y
            c2 = SVector(promote(y[1], y[2], c[3], y[3], y[4], c[6], c[7]))
            _power_moments(_PowerCoord(p.beta, c2), y[5], y[6], y[7], rule)
        end
    else
        J .= ForwardDiff.jacobian(SVector(c..., m, r, τ)) do y
            _power_moments(_PowerCoord(p.beta, SVector(ntuple(k -> y[k], Val(7)))), y[8], y[9], y[10], rule)
        end
    end
    return SMatrix(J)
end

# (rule, moments), from the rule `old` of a nearby integrand where it still resolves this one.
function _power_integrate(p::_PowerCoord{Float64}, m::Float64, r::Float64, τ::Float64, old)
    f = _PowerIntegrand(p, m, r, τ)
    if old isa _PowerRule && old.n0 > 0 && isinf(p.c[6]) && isinf(p.c[7])
        ts, ws, M = old.ts, old.ws, old.M
        s0 = s1 = s2 = z0 = z1 = z2 = ends = 0.0
        for i in eachindex(ts)
            if i == old.n0 + 1
                z0, z1, z2 = s0, s1, s2
            end
            l, u = f(ts[i])
            e = ws[i] * exp(l - M)
            s0 += e
            s1 += e * u
            s2 += e * u^2
            (i == old.n0 + 1 || i == length(ts)) && (ends += e * (1 + u^2 / f.h^2))
        end
        # both tails are still outside the range of the rule, and its scale M is near enough for
        # `_power_moments`, which drops terms below M - 200
        isfinite(s2) && s0 > 1.0e-60 && ends < 1.0e-13 * s0 && _power_agree(z0, z1, z2, s0, s1, s2) &&
            return old, SVector(log(s0) + M, s1 / s0, s2 / s0 - (s1 / s0)^2)
    end
    rule = _power_rule(f)
    rule === nothing && return nothing
    return rule, _power_moments(p, m, r, τ, rule)
end
function _power_integrate(p::_PowerCoord, m, r, τ, old)
    x = _power_integrate(
        _PowerCoord{Float64}(p.beta, map(_laplace_value, p.c)), Float64(_laplace_value(m)),
        Float64(_laplace_value(r)), Float64(_laplace_value(τ)), old
    )
    return x === nothing ? nothing : (x[1], _power_moments(p, m, r, τ, x[1]))
end

# Expansion of ℓ at b from that of log f: g, P without the densities of the coordinates S.
function _power_strip(coords, b, logf, g, H)
    T = promote_type(eltype(g), eltype(H), eltype(b))
    gl = Vector{T}(g)
    P = Matrix{T}(-H)
    ℓ = logf
    for (j, p) in coords
        lp = _power_logp(p.beta, p.c, b[j])
        ℓ -= lp[1]
        gl[j] -= lp[2]
        P[j, j] += lp[3]
    end
    return ℓ, gl, P
end

# Expectation propagation for the expansion (g, P) at m: factors (ν, λ), inverse Σ of P + Λ,
# mean μ = E[b] - m of the approximating density and the batch value minus ℓ(m). One pass is
# exact when P does not couple the coordinates S. `nothing`: P + Λ not positive definite;
# `diverged` names a coordinate whose one-dimensional integral does not converge. `rules` holds
# the rules of the coordinates, reused between calls. `strict`: curvature beyond the limits of a
# density counts as diverged.
_power_rules(n) = Vector{Union{Nothing, _PowerRule}}(nothing, n)
function _power_ep(coords, m, g::Vector{T}, P::Matrix{T}, rules = _power_rules(length(coords)); strict::Bool = false) where {T}
    n, q = length(coords), length(m)
    λ = T[(h = m[j] - p.c[4]; p.c[1] / h^2 + max(-P[j, j], zero(T))) for (j, p) in coords]
    ν = T[-g[j] for (j, _) in coords]
    local Σ, μ, ld
    mom = Vector{SVector{3, T}}(undef, n)
    cav = Vector{Tuple{T, T}}(undef, n)
    needed = typemax(Int)
    for it in 1:500
        W = copy(P)
        for (i, (j, _)) in enumerate(coords)
            W[j, j] += λ[i]
        end
        C = cholesky(Symmetric(W); check = false)
        if !issuccess(C) && it == 1
            for _ in 1:60   # coupled coordinates: larger starting factors
                for (i, (j, _)) in enumerate(coords)
                    W[j, j] += λ[i]
                    λ[i] *= 2
                end
                C = cholesky(Symmetric(W); check = false)
                issuccess(C) && break
            end
        end
        issuccess(C) || return nothing
        Σ = inv(C)
        h = copy(g)
        for (i, (j, _)) in enumerate(coords)
            h[j] += ν[i]
        end
        μ = Σ * h
        ld = logdet(C)
        change = 0.0
        for (i, (j, _)) in enumerate(coords)
            s = Σ[j, j]
            τ, r = inv(s) - λ[i], μ[j] / s - ν[i]
            it > 1 && (
                change = max(
                    change, _laplace_value(abs(τ - cav[i][2]) * s), _laplace_value(abs(r - cav[i][1]) * sqrt(s))
                )
            )
            cav[i] = (r, τ)
        end
        # partials converge at the rate of the values: as many passes again
        if it > 1 && needed == typemax(Int) && (change <= 1.0e-12 || (it > 100 && change <= 1.0e-9))
            needed = T <: ForwardDiff.Dual && n > 1 ? 2it : it
        end
        it >= needed && break
        for (i, (j, p)) in enumerate(coords)
            r, τ = cav[i]
            strict && _power_over(p, m[j], τ) && return (; diverged = j)
            x = _power_integrate(p, m[j], r, τ, rules[i])
            x === nothing && return (; diverged = j)
            rules[i], mom[i] = x
            _, M1, C2 = mom[i]
            (isfinite(_laplace_value(M1)) && _laplace_value(C2) > 0) || return (; diverged = j)
            λ[i], ν[i] = inv(C2) - τ, M1 / C2 - r
        end
        it == 500 && return nothing
    end
    h = copy(g)
    for (i, (j, _)) in enumerate(coords)
        h[j] += ν[i]
    end
    V = dot(h, μ) / 2 - ld / 2 + q * log(2π) / 2
    for (i, (j, _)) in enumerate(coords)
        s = Σ[j, j]
        V += mom[i][1] - log(2π * s) / 2 - μ[j]^2 / (2s)
    end
    return (; diverged = 0, V, μ, Σ, λ, cav)
end

# log f, gradient and curvature of one batch at b, per individual on a block-arrow batch.
struct _PowerEval{H, D, I, TH, CC, LC, AC, ST, PO, CX, F, CF}
    hmode::H
    dm::D
    info::I
    θ::TH
    const_cache::CC
    cache::LC
    ad_cache::AC
    bi::Int
    st::ST
    pool::PO
    ctxs::CX
    f::F
    cfg::CF
end

function _power_eval(hmode, dm, info, θ, const_cache, cache, ad_cache, bi, st, pool, tctx, b)
    if st !== nothing
        ctxs = _ba_theta_ctxs(st, hmode, dm, θ, const_cache, cache, pool, b; pctx = tctx)
        return _PowerEval(hmode, dm, info, θ, const_cache, cache, ad_cache, bi, st, pool, ctxs, nothing, nothing)
    end
    f = _LaplaceLogfBatch(dm, info, θ, const_cache, cache, tctx)
    cfg = hmode isa ExactHessianCurvature ?
        _newton_exact_cfg!(ad_cache, bi, f, ForwardDiff.DiffResults.HessianResult(b), b) :
        _logfb_grad_cfg(f, b)
    return _PowerEval(hmode, dm, info, θ, const_cache, cache, ad_cache, bi, st, pool, tctx, f, cfg)
end

# (logf, g, H), or `nothing` where the model does not evaluate.
function (e::_PowerEval)(b::Vector{Float64})
    logf, g, H = try
        if e.st !== nothing
            logf, g, Hs = _ba_grad_hess(e.st, e.hmode, e.dm, e.θ, b, e.const_cache, e.cache, e.pool, e.ctxs)
            H = zeros(length(b), length(b))
            for (mk, Hk) in zip(e.st.maps, Hs)
                @views H[mk, mk] .+= Hk
            end
            logf, g, H
        elseif e.hmode isa ExactHessianCurvature
            rc = ForwardDiff.hessian!(ForwardDiff.DiffResults.HessianResult(b), e.f, b, e.cfg, Val(false))
            ForwardDiff.DiffResults.value(rc), ForwardDiff.DiffResults.gradient(rc), ForwardDiff.DiffResults.hessian(rc)
        else
            g = similar(b)
            H = _newton_grad_hess!(
                g, e.hmode, e.f, e.cfg, e.dm, e.info, e.θ, b, e.const_cache, e.cache, e.ctxs
            )
            H === nothing && (
                H = _build_hess_b(
                    e.hmode, e.dm, e.info, e.θ, b, e.const_cache, e.cache, nothing, e.bi; ctx = "power",
                    tctx = e.ctxs
                )
            )
            e.f(b), g, H
        end
    catch err
        _is_numeric_error(err) || err isa DomainError || err isa ArgumentError || rethrow(err)
        return nothing
    end
    (isfinite(logf) && all(isfinite, g) && all(isfinite, H)) || return nothing
    return (; logf = Float64(logf), g, H)
end

_power_all_inside(coords, b) = all(((j, p),) -> _power_inside(p, b[j]), coords)

# Damped Newton ascent on log f plus the Jacobian terms of the coordinates S (the mode in t),
# which is bounded for every shape: the cold start of the fixed point.
function _power_mode(ev::E, coords, b::Vector{Float64}) where {E}
    _power_all_inside(coords, b) || return nothing
    function full(b)
        _power_all_inside(coords, b) || return nothing
        r = ev(b)
        r === nothing && return nothing
        J, g, H = r.logf, copy(r.g), copy(r.H)
        for (j, p) in coords
            q = _power_logp(p.beta, p.c, b[j]; barrier = true)
            J += q[1]
            g[j] += q[2]
            H[j, j] += q[3]
        end
        return J, g, H
    end
    cur = full(b)
    cur === nothing && return nothing
    for _ in 1:100
        J, g, H = cur
        C, _ = _laplace_cholesky_negH(
            H; jitter = 1.0e-6, max_tries = 30, growth = 10.0, adaptive = true, scale_factor = 1.0e-6
        )
        issuccess(C) || return b
        Δ = C \ g
        slope = dot(g, Δ)
        slope > 1.0e-6 || return b
        α = 1.0
        next = nothing
        while α > 1.0e-10
            next = full(b .+ α .* Δ)
            next !== nothing && next[1] >= J + 1.0e-4 * α * slope && break
            next = nothing
            α /= 2
        end
        next === nothing && return b
        b = b .+ α .* Δ
        cur = next
    end
    return b
end

# Fixed point m = E[b] from the start b: steps of the fixed-point map with a Broyden update of
# the inverse Jacobian (-I without third derivatives of ℓ, which is Newton's method in the
# coordinates outside S). `nothing` when it does not converge.
const _POWER_TOL = 1.0e-9
struct _PowerState
    b::Vector{Float64}
    logf::Float64   # log f, gradient and curvature at b
    g::Vector{Float64}
    H::Matrix{Float64}
    gl::Vector{Float64}   # ∇ℓ
    V::Float64
    Σ::Matrix{Float64}
    cav::Vector{Tuple{Float64, Float64}}
    K::Matrix{Float64}
    rules::Vector{Union{Nothing, _PowerRule}}
    coords::Vector{Tuple{Int, _PowerCoord{Float64}}}
end
function _power_fixed_point(
        ev::E, coords, b::Vector{Float64}; last = nothing, damp::Float64 = 1.0, maxit::Int = 60, strict::Bool = false
    ) where {E}
    _power_all_inside(coords, b) || return nothing
    q = length(b)
    K = last === nothing ? Matrix{Float64}(damp * I, q, q) : copy(last.K)   # step = K * μ
    rules = last === nothing ? _power_rules(length(coords)) : copy(last.rules)
    μ0 = zeros(0)
    step = zeros(0)
    best = Inf
    for it in 1:maxit
        r = ev(b)
        ep = nothing
        if r !== nothing
            ℓ, g, P = _power_strip(coords, b, r.logf, r.g, r.H)
            ep = _power_ep(coords, b, g, P, rules; strict)
        end
        if ep === nothing   # outside the region where the expansion is integrable: step back
            (isempty(step) || maximum(abs, step) < 1.0e-12) && return nothing
            step = step ./ 2
            b = b .- step
            continue
        end
        if ep.diverged > 0   # infinite mean: the fixed point lies further out
            i = findfirst(c -> c[1] == ep.diverged, coords)
            p = coords[i][2]
            # so far out that the expansion is rounding error
            p.beta || p.c[2] * _power_t(false, (b[ep.diverged] - p.c[4]) / p.c[5]) < 20 || return nothing
            step = zeros(q)
            step[ep.diverged] = b[ep.diverged] - p.c[4]
            b = b .+ step
            μ0 = zeros(0)
            _power_all_inside(coords, b) || return nothing
            continue
        end
        μ = ep.μ
        err = maximum(i -> abs(μ[i]) / sqrt(ep.Σ[i, i]), 1:q)
        isfinite(err) || return nothing
        # solver noise of log f can keep the error above the tolerance
        (err <= _POWER_TOL || (err <= 1.0e-6 && err > best / 2)) &&
            return _PowerState(b, r.logf, r.g, r.H, g, ℓ + ep.V, ep.Σ, ep.cav, K, rules, coords)
        if !isempty(μ0)
            y = μ0 .- μ
            Ky = K * y
            den = dot(step, Ky)
            abs(den) > 1.0e-12 * norm(step) * norm(Ky) && (K .+= (step .- Ky) * (step' * K) ./ den)
        end
        best = min(best, err)
        step = K * μ
        if !(_power_all_inside(coords, b .+ step) && norm(step) <= 5 * norm(μ) && dot(step, μ) > 0)
            copyto!(K, damp * I)
            step = damp .* μ
        end
        μ0 = μ
        b = b .+ step
    end
    return nothing
end

# Batch value at an outer Dual θ: the Float64 fixed point gets its partials from Newton steps of
# the fixed-point equation in Dual arithmetic, with the Float64 Jacobian by central differences.
_dual_depth(::Type) = 0
_dual_depth(::Type{<:ForwardDiff.Dual{<:Any, V}}) where {V} = 1 + _dual_depth(V)
function _power_value_dual(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray{T}, s::_PowerState, coords, ev, const_cache, cache, bi, hmode
    ) where {T}
    q = length(s.b)
    function ep_at(b, r)
        ℓ, g, P = _power_strip(coords, b, r.logf, r.g, r.H)
        return _power_ep(coords, b, g, P)
    end
    J = zeros(q, q)
    for i in 1:q
        h = 1.0e-5 * sqrt(s.Σ[i, i])
        bp, bm = copy(s.b), copy(s.b)
        bp[i] += h
        bm[i] -= h
        rp, rm = ev(bp), ev(bm)
        (rp === nothing || rm === nothing) && return T(NaN)
        J[:, i] .= (ep_at(bp, rp).μ .- ep_at(bm, rm).μ) ./ (2h)
    end
    K = -inv(J)
    tctx = _build_theta_ctx(dm, info, θ, cache)
    cd = _power_coords(dm, info, tctx.dists, T)
    function expand(b)
        f = _LaplaceLogfBatch(dm, info, θ, const_cache, cache, tctx)
        H = _build_hess_b(hmode, dm, info, θ, b, const_cache, cache, nothing, bi; ctx = "power", tctx = tctx)
        ℓ, g, P = _power_strip(cd, b, f(b), _logfb_gradient(f, b), H)
        return ℓ, _power_ep(cd, b, Vector{T}(g), Matrix{T}(P))
    end
    b = convert(Vector{T}, s.b)
    for _ in 1:(_dual_depth(T) + 1)
        _, ep = expand(b)
        (ep === nothing || ep.diverged > 0) && return T(NaN)
        b = b .+ K * ep.μ
    end
    ℓ, ep = expand(b)
    return ℓ + ep.V
end

# First-order pieces of (log f, g, H) at (θ, b), one per individual of a block-arrow batch.
function _power_pieces(dm::DataModel, info::REBatchInfo, θ, b, const_cache, cache, st, pool, hmode)
    (eltype(θ) === Float64) || return nothing
    subs = st === nothing ? (info,) : st.subs
    maps = st === nothing ? (collect(1:length(b)),) : st.maps
    split = _theta_split_obs_re(dm, θ)
    pctx = _safe_theta_ctx(dm, info, θ, cache)
    ds = Vector{Union{Nothing, _OnePassDerivs}}(nothing, length(subs))
    gls = Vector{Vector{Float64}}(undef, length(subs))
    okw = _foce_of(hmode) || _is_foce(cache) ? (; shared_means = _SharedMeans()) : (;)
    _ba_foreach(length(subs), cache, pool) do k, c
        sub = subs[k]
        bk = b[maps[k]]
        tctx = _objective_theta_ctx(
            dm, sub, θ, const_cache, c, bk, hmode; tctx = st === nothing ? pctx : _ba_sub_ctx(st, pctx, k)
        )
        d = _onepass_logdet_derivatives(hmode, dm, sub, θ, bk, const_cache, c, tctx; split = split, okw...)
        ds[k] = d
        d === nothing && return
        gls[k] = d.grad_logf !== nothing ? d.grad_logf :
            _logftheta_gradient(_LaplaceLogfTheta(dm, sub, bk, const_cache, c), θ)
    end
    any(isnothing, ds) && return nothing
    return (; maps, ds, gls)
end

# θ-gradient of the batch value at the fixed point s.b, and dm/dθ. The value depends on
# (θ, m, λ); (m, λ) solve g_G = 0, E_j[u] = 0 and Var_j[u] = Σ_jj for the coordinates j in S.
function _power_grad(dm::DataModel, info::REBatchInfo, θ::ComponentArray, s::_PowerState, coords, pieces, cache)
    b = s.b
    q, n, nθ = length(b), length(coords), length(θ)
    S = first.(coords)
    g, Σ = s.gl, s.Σ
    function flat(θv)
        tc = _build_theta_ctx(dm, info, θv, cache)
        return reduce(vcat, [p.c for (_, p) in _power_coords(dm, info, tc.dists, eltype(θv))])
    end
    Cθ = Matrix(ComponentArrays.getdata(ForwardDiff.jacobian(flat, θ)))
    # expansion of ℓ: gradient in θ, mixed derivatives Gθ and Hessian Hex of ∇ℓ
    grad = zeros(nθ)
    Gθ = zeros(q, nθ)
    Hex = zeros(q, q)
    for (mk, d, gl) in zip(pieces.maps, pieces.ds, pieces.gls)
        grad .+= gl
        @views Gθ[mk, :] .+= d.Gθ
        @views Hex[mk, mk] .+= d.Hex
    end
    Dp = map(coords) do (j, p)   # d(log p, p', p'')/d(c, x)
        ForwardDiff.jacobian(
            y -> _power_logp(p.beta, pop(y), last(y)), SVector(p.c..., b[j])
        )
    end
    for (i, (j, p)) in enumerate(coords)
        D = Dp[i]
        for l in 1:nθ, k in 1:5
            grad[l] -= D[1, k] * Cθ[7i - 7 + k, l]
            Gθ[j, l] -= D[2, k] * Cθ[7i - 7 + k, l]
        end
        Hex[j, j] -= _power_logp(p.beta, p.c, b[j])[3]
    end
    # tr(M dP) as a row in θ and in m
    function trP(M)
        rθ, rb = zeros(nθ), zeros(q)
        for (mk, d) in zip(pieces.maps, pieces.ds)
            w = _vech_weights!(Vector{Float64}(undef, _ntri(length(mk))), M[mk, mk])
            mul!(rθ, d.Jθ', w, -1.0, 1.0)
            @views rb[mk] .-= d.Jb' * w
        end
        for (i, (j, _)) in enumerate(coords)
            D = Dp[i]
            for k in 1:5
                @views rθ .+= (M[j, j] * D[3, k]) .* Cθ[7i - 7 + k, :]
            end
            rb[j] += M[j, j] * D[3, 8]
        end
        return rθ, rb
    end
    # rows of dΣ_jj and dτ_j in (θ, m, λ), τ_j = 1/Σ_jj - λ_j
    A = zeros(q + n, q + n)
    B = zeros(q + n, nθ)
    dVb = copy(g)
    dVλ = zeros(n)
    t0θ, t0b = trP(Σ)
    grad .-= t0θ ./ 2
    dVb .-= t0b ./ 2
    G = setdiff(1:q, S)
    A[G, 1:q] .= Hex[G, :]
    B[G, :] .= Gθ[G, :]
    for (i, (j, p)) in enumerate(coords)
        σj = Σ[:, j]
        sj = σj[j]
        rθ, rb = trP(σj * σj')
        sθ, sb, sλ = -rθ, -rb, -(σj[S] .^ 2)
        τθ, τb, τλ = -sθ ./ sj^2, -sb ./ sj^2, -sλ ./ sj^2
        τλ[i] -= 1
        r, τ = s.cav[i]
        rule = s.rules[i]
        Jm = _power_moments_jac(p, b[j], r, τ, rule)
        # total row of moment k (log Z, mean, variance) in (θ, m, λ)
        function row(k)
            ρθ = Jm[k, 9] .* Gθ[j, :] .+ Jm[k, 10] .* τθ
            for l in 1:7
                iszero(Jm[k, l]) || (@views ρθ .+= Jm[k, l] .* Cθ[7i - 7 + l, :])
            end
            ρb = Jm[k, 9] .* Hex[j, :] .+ Jm[k, 10] .* τb
            ρb[j] += Jm[k, 8]
            return ρθ, ρb, Jm[k, 10] .* τλ
        end
        zθ, zb, zλ = row(1)
        grad .+= zθ .- sθ ./ (2sj)
        dVb .+= zb .- sb ./ (2sj)
        dVλ .+= zλ .- sλ ./ (2sj)
        dVλ[i] -= sj / 2
        eθ, eb, eλ = row(2)
        B[j, :] .= eθ
        A[j, 1:q] .= eb
        A[j, (q + 1):end] .= eλ
        vθ, vb, vλ = row(3)
        B[q + i, :] .= vθ .- sθ
        A[q + i, 1:q] .= vb .- sb
        A[q + i, (q + 1):end] .= vλ .- sλ
    end
    F = lu(A; check = false)
    issuccess(F) || return fill(NaN, nθ), zeros(q, nθ)
    X = -(F \ B)
    dmθ = X[1:q, :]
    grad .+= dmθ' * dVb .+ view(X, (q + 1):(q + n), :)' * dVλ
    return grad, dmθ
end

# The batch has an outcome with a kink in b (laplace_kink.jl); a property of the model, so it is
# kept in the cache slot once the model evaluated.
function _kink_outcome(dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache, cache::_LLCache, tctx)
    key = (:nonsmooth, get_inds(info))
    v = get(cache.focei_memo, key, nothing)
    v === nothing || return v::Bool
    b = _laplace_default_b0(dm, info, θ, const_cache, cache; tctx = tctx)
    dists = try
        _focei_obs_dists_batch(dm, info, tctx.θ_re, b, const_cache, cache)
    catch err
        err isa InterruptException && rethrow(err)
        return false
    end
    return cache.focei_memo[key] = any(d -> d isa Distributions.Laplace, dists)
end

# Coordinates S of a batch at a Float64 θ, or `nothing`: not treated here.
function _power_batch(dm::DataModel, info::REBatchInfo, θf::ComponentArray, const_cache, cache::_LLCache, tctx)
    (cache.re_edge && get_n_b(info) > 0 && tctx !== nothing) || return nothing
    coords = _power_coords(dm, info, tctx.dists, Float64)
    coords === nothing && return nothing
    # outcomes with a kink keep the kink treatment (laplace_kink.jl)
    _kink_outcome(dm, info, θf, const_cache, cache, tctx) && return nothing
    return coords
end

# Fixed point of a batch with one coordinate by a sign change of E[b] - m, searched in t from b
# and closed by the Illinois rule: for maps on which `_power_fixed_point` is too slow.
function _power_bracket(ev::E, coords, b::Vector{Float64}) where {E}
    p = coords[1][2]
    rules = _power_rules(1)
    at(t) = [_power_step(p, b[1], t)]
    function res(t)
        x = at(t)
        _power_all_inside(coords, x) || return NaN
        r = ev(x)
        r === nothing && return NaN
        _, g, P = _power_strip(coords, x, r.logf, r.g, r.H)
        ep = _power_ep(coords, x, g, P, rules)
        ep === nothing && return NaN
        return ep.diverged > 0 ? 1.0 : ep.μ[1] / (x[1] - p.c[4])
    end
    t0, f0 = 0.0, res(0.0)
    t1, f1 = t0, f0
    d = 0.5
    for _ in 1:100
        isnan(f0) && return nothing
        t1 = t0 + copysign(d, f0)
        f1 = res(t1)
        isnan(f1) && (d /= 4; continue)
        f0 * f1 <= 0 && break
        t0, f0 = t1, f1
        d *= 1.5
    end
    f0 * f1 <= 0 || return nothing
    for _ in 1:200
        (abs(f1) <= 1.0e-13 || abs(t1 - t0) <= 1.0e-15) && break
        t = t1 - f1 * (t1 - t0) / (f1 - f0)
        f = res(t)
        isnan(f) && return nothing
        f * f1 < 0 ? ((t0, f0) = (t1, f1)) : (f0 /= 2)
        t1, f1 = t, f
    end
    return _power_fixed_point(ev, coords, at(t1))
end

# Fixed point of one batch at a Float64 θ from the warm start `b_warm` (or nothing). Else, and
# with `cold`, the one of largest value among several starts: the prior means, and the
# coordinates S at common quantiles; prior draws when all of them fail.
function _power_solve(
        ev::E, coords, dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache, cache, tctx, b_warm;
        last = nothing, cold::Bool = false, rng::AbstractRNG = Random.Xoshiro(0), n::Int = 10
    ) where {E}
    all(c -> _power_valid(c[2]), coords) || return nothing
    best = nothing
    if b_warm !== nothing
        best = _power_fixed_point(ev, coords, collect(Float64, b_warm); last = last)
        best === nothing || cold || return best
    end
    b0 = collect(Float64, _laplace_default_b0(dm, info, θ, const_cache, cache; tctx = tctx))
    starts = [b0]
    for p in (0.5, 0.1, 0.95)
        b = copy(b0)
        _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
            any(c -> c[1] == j, coords) && (b[j] = quantile(d, p))
            return nothing
        end
        push!(starts, b)
    end
    # first only solutions within the limits of the densities: a start beyond them moves outwards,
    # where the main peak can lie
    for (k, strict) in ((1, true), (2, true), (1, false))
        k == 2 && n <= 0 && continue
        seen = Vector{Float64}[]
        draws = k == 1 ? starts : _laplace_sample_b0s(dm, info, θ, const_cache, cache, rng, n, :lhs; tctx = tctx)
        for b in draws
            bm = _power_mode(ev, coords, b)
            (bm === nothing || any(x -> isapprox(x, bm; rtol = 1.0e-2), seen)) && continue
            push!(seen, bm)
            s = _power_fixed_point(ev, coords, bm; strict)
            s === nothing && (s = _power_fixed_point(ev, coords, bm; damp = 0.3, maxit = 300, strict))
            s === nothing || (best !== nothing && s.V <= best.V) || (best = s)
        end
        best === nothing || break
    end
    return best === nothing && length(b0) == 1 ? _power_bracket(ev, coords, b0) : best
end

# The inner solve of a treated batch: stores the fixed point in place of the mode. Returns false
# for a batch that is not treated here.
function _power_solve!(
        ebe::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache,
        cache::_LLCache, st, pool, tctx, hmode, rng::AbstractRNG, n::Int
    )
    coords = _power_batch(dm, info, θ, const_cache, cache, tctx)
    coords === nothing && return false
    nb = get_n_b(info)
    bc = ebe.bstar_cache
    prev = ebe.warm !== nothing ? ebe.warm[bi] : bc.has_bstar[bi] ? bc.b_star[bi] : Float64[]
    b_warm = length(prev) == nb ? collect(Float64, prev) : nothing
    if b_warm !== nothing && ebe.warm === nothing
        pred = _laplace_predict_bstar(bc, bi, θ, nb)
        pred === nothing || !_power_all_inside(coords, pred) || (b_warm = pred)
    end
    b0 = b_warm === nothing ? collect(Float64, _laplace_default_b0(dm, info, θ, const_cache, cache; tctx = tctx)) : b_warm
    ev = _power_eval(hmode, dm, info, θ, const_cache, cache, ebe.ad_cache, bi, st, pool, tctx, b0)
    # AcceptedWarmStarts: nothing carries over from trial points
    last = ebe.warm === nothing && ebe.power[bi] isa _PowerState ? ebe.power[bi]::_PowerState : nothing
    s = _power_solve(ev, coords, dm, info, θ, const_cache, cache, tctx, b_warm; last = last, rng = rng, n = n)
    ebe.power[bi] = s === nothing ? missing : s
    _laplace_store_bstar!(ebe, bi, s === nothing ? b0 : s.b)
    ebe.hess_cache === nothing || (ebe.hess_cache.last_valid[bi] = false)
    return true
end

# x after a step Δ of t, and the first two derivatives dx/dt, d²x/dt².
function _power_step(p::_PowerCoord, x, Δ)
    h = x - p.c[4]
    p.beta || return p.c[4] + h * exp(Δ)
    z = h / p.c[5]
    return p.c[4] + p.c[5] * z * exp(Δ) / (1 + z * expm1(Δ))
end
function _power_dx(p::_PowerCoord, x)
    h = x - p.c[4]
    p.beta || return h, h
    z = h / p.c[5]
    return h * (1 - z), h * (1 - z) * (1 - 2z)
end

# Empirical Bayes mode of a treated batch with an edge of infinite density: Newton's method in t
# from the mode of the density of t stops at the local mode next to it or runs into the edge,
# where the coordinate is held. Returns false when it does not apply or fails.
function _power_joint_mode!(
        ebe::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache,
        cache::_LLCache, st, pool, tctx, grad_tol
    )
    coords = _power_batch(dm, info, θ, const_cache, cache, tctx)
    (coords === nothing || !all(c -> _power_valid(c[2]), coords)) && return false
    edges = Tuple{Int, Float64, Float64, Float64}[]   # coordinate, edge, held value, distance
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        for (e, s) in zip(_edge_support(d), (-1, 1))
            _edge_density_infinite(d, e) &&
                push!(edges, (j, e, _edge_held(d, e, s), _edge_hold_distance(d, e)))
        end
        return nothing
    end
    isempty(edges) && return false
    b0 = collect(Float64, _laplace_default_b0(dm, info, θ, const_cache, cache; tctx = tctx))
    ev = _power_eval(
        ExactHessianCurvature(), dm, info, θ, const_cache, cache, ebe.ad_cache, bi, st, pool, tctx, b0
    )
    b = _power_mode(ev, coords, b0)
    b === nothing && return false
    nb = length(b)
    free = trues(nb)
    for _ in 1:200
        for (j, e, v, dist) in edges
            free[j] && abs(b[j] - e) <= dist && (b[j] = v; free[j] = false)
        end
        r = ev(b)
        r === nothing && return false
        if maximum(j -> free[j] ? abs(r.g[j]) : 0.0, 1:nb) <= grad_tol
            _laplace_store_bstar!(ebe, bi, b)
            ebe.hess_cache === nothing || (ebe.hess_cache.last_valid[bi] = false)
            return true
        end
        D = ones(nb)
        H = copy(r.H)
        for (j, p) in coords
            D[j], d2 = _power_dx(p, b[j])
            H[j, j] += r.g[j] * d2 / D[j]^2
        end
        F = findall(free)
        g = D[F] .* r.g[F]
        C, _ = _laplace_cholesky_negH(
            (D .* H .* D')[F, F]; jitter = 1.0e-6, max_tries = 30, growth = 10.0, adaptive = true,
            scale_factor = 1.0e-6
        )
        issuccess(C) || return false
        Δ = zeros(nb)
        Δ[F] .= C \ g
        slope = dot(g, Δ[F])
        α = min(1.0, 3 / maximum(c -> abs(Δ[c[1]]), coords))
        while true
            bn = b .+ α .* Δ
            for (j, p) in coords
                free[j] ? (bn[j] = _power_step(p, b[j], α * Δ[j])) : (bn[j] = b[j])
            end
            rn = ev(bn)
            if rn !== nothing && rn.logf >= r.logf + 1.0e-4 * α * slope - 1.0e-12 * abs(r.logf)
                b = bn
                break
            end
            α /= 2
            α > 1.0e-10 || return false
        end
    end
    return false
end

# Batch term of the objective (`grad`: and gradient) of a treated batch, as (logf, logdet[, grad])
# with logdet = 0; `nothing` for any other batch. `b`: the fixed point of the inner solve, or a
# start for it when `ebe` holds none (method-developer API).
function _power_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray{T}, b, const_cache, cache::_LLCache, bi::Int;
        hmode::_HessMode, grad::Bool, ebe = nothing, pool = nothing
    ) where {T}
    cache.re_edge || return nothing
    θf = _laplace_floatize(θ)
    bf = Float64[_laplace_value(x) for x in b]
    s = ebe === nothing ? nothing : ebe.power[bi]
    tctx = nothing
    if !(s isa _PowerState && s.b == bf)
        tctx = _safe_theta_ctx(dm, info, θf, cache)
        coords = _power_batch(dm, info, θf, const_cache, cache, tctx)
        coords === nothing && return nothing
        infeasible = (logf = T(-Inf), logdet = T(Inf), grad = ComponentArray(zeros(T, length(θ)), getaxes(θ)))
        s === missing && return infeasible
        s = nothing
    end
    st = ebe === nothing ? nothing : _ba_get(ebe, bi, info)
    ad_cache = ebe === nothing ? nothing : ebe.ad_cache
    evaluator(tctx) = _power_eval(hmode, dm, info, θf, const_cache, cache, ad_cache, bi, st, pool, tctx, bf)
    if s === nothing
        s = _power_solve(
            evaluator(tctx), coords, dm, info, θf, const_cache, cache, tctx, bf; cold = true
        )
        s === nothing && return infeasible
    end
    c0 = length(bf) * log(2π) / 2
    function value(θv)
        eltype(θv) === Float64 && return s.V
        e = evaluator(_safe_theta_ctx(dm, info, θf, cache))
        return _power_value_dual(dm, info, θv, s, s.coords, e, const_cache, cache, bi, hmode)
    end
    grad || return (logf = value(θ) - c0, logdet = zero(T))
    pieces = _power_pieces(dm, info, θ, s.b, const_cache, cache, st, pool, hmode)
    if pieces === nothing
        gr = ForwardDiff.gradient(value, θ)
    else
        gr, dmdθ = _power_grad(dm, info, θ, s, s.coords, pieces, cache)
        ebe === nothing || _laplace_store_predictor!(ebe.bstar_cache, bi, θ, s.b, dmdθ)
    end
    return (logf = value(θ) - c0, logdet = zero(T), grad = ComponentArray(collect(gr), getaxes(θ)))
end
