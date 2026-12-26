# CDFs of Gamma, Beta, t, Poisson, Binomial and NegativeBinomial that accept nested Duals in
# every parameter. Two functions carry all six: the regularized incomplete gamma function
# (Gamma, Poisson) and the regularized incomplete beta function (the others).

using StatsFuns: log1pexp

# Whether all partials vanish (a constant that was promoted to a Dual). Within Enzyme a plain number
# can be a parameter.
@inline _cdf_const(x::Real) = !_nl_within_enzyme(nothing)
@inline _cdf_const(x::ForwardDiff.Dual) =
    _cdf_const(ForwardDiff.value(x)) && all(_all_zero, ForwardDiff.partials(x).values)
_dual_order(::Type) = 0
_dual_order(::Type{<:ForwardDiff.Dual{T, V}}) where {T, V} = 1 + _dual_order(V)
@inline _log1m(l) = l > -0.6931471805599453 ? log(-expm1(l)) : log1p(-exp(l))   # log(1 - exp(l))

# ---- series and continued fractions, generic in the number type -------------------------------

# Σ xⁿ / ((a + 1)...(a + n)). The factor (n + 1)^3 covers the derivatives up to order 3.
function _gamma_series(a, x)
    a0, x0 = _primal(a), _primal(x)
    t = one(a) * one(x)
    s = t
    for n in 1:1_000_000
        t *= x / (a + n)
        s += t
        x0 < a0 + n && _primal(t) * float(n + 1)^3 < 1.0e-17 * _primal(s) && break
    end
    return s
end

# Value and number of terms of a continued fraction den(0) + num(1) / (den(1) + ...) (Lentz).
function _cf_lentz(num::N, den::D) where {N, D}
    tiny = 1.0e-300
    f = max(den(0), tiny)
    c, d = f, 0.0
    for n in 1:100_000
        u, v = num(n), den(n)
        d = v + u * d
        c = v + u / c
        d = inv(abs(d) < tiny ? tiny : d)
        abs(c) < tiny && (c = tiny)
        f *= c * d
        abs(c * d - 1) < 1.0e-16 && return f, n
    end
    return f, 100_000
end
# An error ρⁿ grows by nᵏ in the k-th derivative.
_cf_margin(n, k) = n + (n * k) ÷ 6 + 4

# 1 / (Γ(a, x) x^-a e^x), Legendre's fraction, for x > a + 1. With an integer shape the
# fraction ends early in value but not in the derivative with respect to the shape, so the
# number of terms is counted at the next half-integer.
_gamma_cf(a::Float64, x::Float64) = _cf_lentz(n -> n * (a - n), n -> x + 2n + 1 - a)[1]
function _gamma_cf(a, x)
    a1, x0 = floor(_primal(a)) + 0.5, _primal(x)
    N = _cf_margin(_cf_lentz(n -> n * (a1 - n), n -> x0 + 2n + 1 - a1)[2], _dual_order(typeof(a)))
    f = x + (2N + 1) - a
    for n in N:-1:1
        f = x + (2n - 1) - a - n * (n - a) / f
    end
    return f
end

# 1 / (I_x(a, b) a B(a, b) x^-a (1 - x)^-b), for x < (a + 1) / (a + b + 2)
@inline function _beta_num(a, b, x, n)
    m = n ÷ 2
    return isodd(n) ? -(a + m) * (a + b + m) * x / ((a + 2m) * (a + 2m + 1)) : m * (b - m) * x / ((a + 2m - 1) * (a + 2m))
end
_beta_cf(a::Float64, b::Float64, x::Float64) = _cf_lentz(n -> _beta_num(a, b, x, n), n -> 1.0)[1]
function _beta_cf(a, b, x)
    a0, b1, x0 = _primal(a), floor(_primal(b)) + 0.5, _primal(x)
    o = one(a) * one(b) * one(x)
    N = _cf_margin(_cf_lentz(n -> _beta_num(a0, b1, x0, n), n -> 1.0)[2], _dual_order(typeof(o)))
    f = o
    for n in N:-1:1
        f = 1 + _beta_num(a, b, x, n) / f
    end
    return f
end

# Finite sums for a small integer shape n (counts): Q(n, x) e^x and I_x(a, n) x^-a.
_short(n) = n isa Float64 && n <= 30 && isinteger(n)
function _gamma_sum(n::Float64, x)
    t = s = one(x)
    for j in 1:(Int(n) - 1)
        t *= x / j
        s += t
    end
    return s
end
function _beta_sum(a, n::Float64, x1)
    t = s = one(a) * one(x1)
    for j in 1:(Int(n) - 1)
        t *= (a + (j - 1)) * (x1 / j)
        s += t
    end
    return s
end

# ---- (log F, log(1 - F), log density) by these formulas ----------------------------------------
# The density is taken in the argument y: log x (gamma), logit x (beta), t itself (t).

function _gamma_pq(a, y)
    x = exp(y)
    l = a * y - x - loggamma(a)
    if _short(a)
        q = log(_gamma_sum(a, x)) - x
        _primal(q) < -0.1 && return _log1m(q), q, l       # else 1 - F needs its own formula
    end
    if _primal(x) < _primal(a) + 1
        p = l - log(a) + log(_gamma_series(a, x))
        return p, _log1m(p), l
    end
    q = l - log(_gamma_cf(a, x))
    return _log1m(q), q, l
end
_gamma_dl(a, y) = (x = exp(y); (a - x, -x, -x))          # derivatives 1 to 3 of the log density in y

function _beta_pq(a, b, y)
    lx, l1x = -log1pexp(-y), -log1pexp(y)
    l = a * lx + b * l1x - logbeta(a, b)
    if _short(b)
        p = a * lx + log(_beta_sum(a, b, exp(l1x)))
        _primal(p) < -0.1 && return p, _log1m(p), l
    end
    x = exp(lx)
    if _primal(x) * (_primal(a) + _primal(b) + 2) < _primal(a) + 1
        p = l - log(a) - log(_beta_cf(a, b, x))
        return p, _log1m(p), l
    end
    q = l - log(b) - log(_beta_cf(b, a, exp(l1x)))
    return _log1m(q), q, l
end
function _beta_dl(a, b, y)
    x, x1 = exp(-log1pexp(-y)), exp(-log1pexp(y))
    c = -(a + b) * x * x1
    return a * x1 - b * x, c, c * (x1 - x)
end

function _t_pq(ν, t)
    t2 = t^2 / ν
    c = -logbeta(ν / 2, one(ν) / 2)
    l = c - log(ν) / 2 - (ν + 1) / 2 * log1p(t2)
    if _primal(t2) * (_primal(ν) + 2) < 3          # 1/2 + t f(t²), smooth at t = 0
        z = t2 / (1 + t2)
        h = t / sqrt(ν + t^2) * exp(c - ν / 2 * log1p(t2)) / _beta_cf(one(z) / 2, ν / 2, z)
        return log(0.5 + h), log(0.5 - h), l
    end
    p = _beta_pq(ν / 2, one(ν) / 2, log(ν) - 2log(abs(t)))[1] - log(2)
    return _primal(t) < 0 ? (p, _log1m(p), l) : (_log1m(p), p, l)
end
function _t_dl(ν, t)
    r = 1 / (ν + t^2)
    return -(ν + 1) * t * r, -(ν + 1) * (ν - t^2) * r^2, 2 * (ν + 1) * t * (3ν - t^2) * r^3
end

# ---- composition with the Duals of the model --------------------------------------------------

# The formulas run in small Duals with one partial per shape on Float64. The derivatives in
# the argument y follow from the density: G1 = dG/dy = ±exp(l - G), and Leibniz' rule. The
# result is composed with the model's Duals by its Taylor polynomial, which is exact because
# the increments x - primal(x) are nilpotent.
struct _CdfTag{L} end

@inline _cdf_seed(x::Float64, i, ::Val{K}, ::Val{0}) where {K} = x
@inline function _cdf_seed(x::Float64, i, ::Val{K}, ::Val{L}) where {K, L}
    v = _cdf_seed(x, i, Val(K), Val(L - 1))
    return ForwardDiff.Dual{_CdfTag{L}}(v, ntuple(j -> j == i ? one(v) : zero(v), Val(K)))
end
# Taylor polynomial of degree M in the shape increments δ; n is the running factorial.
@inline _cdf_taylor(c, δ::Tuple, n, ::Val{0}) = _primal(c)
@inline _cdf_taylor(c, δ::Tuple{}, n, ::Val{0}) = _primal(c)
@inline _cdf_taylor(c, δ::Tuple{}, n, ::Val) = _primal(c)
@inline _cdf_taylor(c, δ::Tuple, n, ::Val{M}) where {M} =
    _primal(c) + sum(ntuple(i -> δ[i] * _cdf_taylor(ForwardDiff.partials(c, i), δ, n + 1, Val(M - 1)), Val(length(δ)))) / n

# Horner's scheme in δy; the coefficient of δyʲ needs degree L - j in the shapes.
@inline _cdf_side(G::Tuple{Any}, δ, δy, ::Val{L}) where {L} = _cdf_taylor(G[1], δ, 1, Val(L))
@inline _cdf_side(G::Tuple, δ, δy, ::Val{L}) where {L} =
    _cdf_taylor(G[1], δ, 1, Val(L)) + δy * _cdf_side(Base.tail(G), δ, δy, Val(L - 1))
# G and its derivatives in y, divided by the factorials
@inline function _cdf_y(G, l, dl, sgn, ::Val{L}) where {L}
    L == 0 && return (G,)
    l1, l2, l3 = dl
    G1 = sgn * exp(l - G)
    L == 1 && return (G, G1)
    H = l1 - G1
    G2 = G1 * H
    L == 2 && return (G, G1, G2 / 2)
    H1 = l2 - G2
    G3 = G2 * H + G1 * H1
    L == 3 && return (G, G1, G2 / 2, G3 / 6)
    L == 4 && return (G, G1, G2 / 2, G3 / 6, (G3 * H + 2 * G2 * H1 + G1 * (l3 - G3)) / 24)
    error("derivatives of a CDF are available up to order 4")
end

# `W`: 1 for log F, 2 for log(1 - F)
function _cdf_compose(pq::F, dlog::D, shapes::NTuple{K, Real}, y::Real, ::Val{W}) where {F, D, K, W}
    T = promote_type(map(typeof, shapes)..., typeof(y), Float64)
    L = Val(_dual_order(T))
    s0, y0 = map(z -> Float64(_primal(z)), shapes), Float64(_primal(y))
    # an impossible count, or an outcome at the end of its support; NaN must not enter the loops
    isfinite(y0) || return convert(T, isnan(y0) ? NaN : (y0 < 0) == (W == 1) ? -Inf : 0.0)
    s = ntuple(i -> _cdf_seed(s0[i], i, Val(K), L), Val(K))
    r = pq(s..., y0)
    δ = map((z, z0) -> convert(T, z) - z0, shapes, s0)
    y isa ForwardDiff.Dual && !_all_zero(y - y0) || return convert(T, _cdf_taylor(r[W], δ, 1, L))
    G = _cdf_y(r[W], r[3], dlog(s..., y0), W == 1 ? 1 : -1, L)
    return convert(T, _cdf_side(G, δ, convert(T, y) - y0, L))
end

# Enzyme has no right derivative of the incomplete gamma and beta functions in a shape, and the
# formulas above count terms and take shortcuts for an integer shape. So it gets the slopes of the
# Dual formulas, constants for it (NoLimitsEnzymeCoreExt), times `p - p0 = 0`.
_plain(p...) = _nl_within_enzyme(nothing) && !_any_dual(p...)
struct _CdfSlopeTag end
@noinline function _cdf_slopes(f::F, p::NTuple{K, Float64}, w) where {F, K}
    r = f(ntuple(i -> ForwardDiff.Dual{_CdfSlopeTag}(p[i], ntuple(j -> Float64(i == j), Val(K))), Val(K))..., w)
    return ForwardDiff.value(r), ForwardDiff.partials(r).values, p
end
@inline function _cdf_linear(f::F, p::Tuple, w) where {F}
    v, g, p0 = _cdf_slopes(f, map(Float64, p), w)
    return v + sum(map((s, x, x0) -> isfinite(x) ? s * (x - x0) : 0.0, g, map(Float64, p), p0))
end

# Shapes that are constant do not enter as arguments.
@inline _gamma_log(a, y, w) = _plain(a, y) ? _cdf_linear(_gamma_log_dual, (a, y), w) : _gamma_log_dual(a, y, w)
@inline _beta_log(a, b, y, w) = _plain(a, b, y) ? _cdf_linear(_beta_log_dual, (a, b, y), w) : _beta_log_dual(a, b, y, w)
@inline _t_log(ν, t, w) = _plain(ν, t) ? _cdf_linear(_t_log_dual, (ν, t), w) : _t_log_dual(ν, t, w)
function _gamma_log_dual(a, y, w)
    _primal(y) > 709.78 && (y = oftype(y, Inf))      # exp(y) overflows
    _cdf_const(a) || return _cdf_compose(_gamma_pq, _gamma_dl, (a,), y, w)
    a0 = Float64(_primal(a))
    return _cdf_compose(y -> _gamma_pq(a0, y), y -> _gamma_dl(a0, y), (), y, w)
end
function _beta_log_dual(a, b, y, w)
    a0, b0 = Float64(_primal(a)), Float64(_primal(b))
    _cdf_const(a) && _cdf_const(b) && return _cdf_compose(y -> _beta_pq(a0, b0, y), y -> _beta_dl(a0, b0, y), (), y, w)
    _cdf_const(b) && return _cdf_compose((a, y) -> _beta_pq(a, b0, y), (a, y) -> _beta_dl(a, b0, y), (a,), y, w)
    return _cdf_compose(_beta_pq, _beta_dl, (a, b), y, w)
end
function _t_log_dual(ν, t, w)
    _cdf_const(ν) || return _cdf_compose(_t_pq, _t_dl, (ν,), t, w)
    ν0 = Float64(_primal(ν))
    return _cdf_compose(t -> _t_pq(ν0, t), t -> _t_dl(ν0, t), (), t, w)
end

# ---- distributions ----------------------------------------------------------------------------

const _OwnCdf = Union{
    Gamma, Beta, TDist, Poisson, Binomial, NegativeBinomial,
    Distributions.AffineDistribution{<:Any, Distributions.Continuous, <:Union{Gamma, Beta, TDist}},
}
_other(::Val{W}) where {W} = Val(3 - W)
_below(::Val{W}) where {W} = W == 1 ? -Inf : 0.0        # x below the support
_above(w) = _below(_other(w))

# log I_x(a, n) at x = 1 for an integer n (a count that stays possible at a probability of 0 or 1),
# where logit x is infinite: 5 terms of the finite sum hold the derivatives up to order 4.
_beta_log_at_one(a, n, x) = a * log(x) + log(_beta_sum(a, min(n, 5.0), 1 - x))

# `_cdf_log(d, x, Val(1))` = log P(X ≤ x), `Val(2)`: log P(X > x)
_cdf_log(d::Gamma, x, w) = _primal(x) <= 0 ? _below(w) : _gamma_log(d.α, log(x) - log(d.θ), w)
_cdf_log(d::Beta, x, w) = _primal(x) <= 0 ? _below(w) : _primal(x) >= 1 ? _above(w) : _beta_log(d.α, d.β, log(x) - log1p(-x), w)
_cdf_log(d::TDist, x, w) = _t_log(d.ν, x, w)
_cdf_log(d::Distributions.AffineDistribution, x, w) = _cdf_log(d.ρ, (x - d.μ) / d.σ, d.σ > 0 ? w : _other(w))
function _cdf_log(d::Poisson, x, w)
    k = floor(Float64(_primal(x)))
    k < 0 && return _below(w)
    k == Inf && return _above(w)
    w isa Val{1} && iszero(_primal(d.λ)) && return log(_gamma_sum(min(k + 1, 5.0), d.λ)) - d.λ
    return _gamma_log(k + 1, log(d.λ), _other(w))
end
function _cdf_log(d::Binomial, x, w)
    k = floor(Float64(_primal(x)))
    k < 0 && return _below(w)
    k >= d.n && return _above(w)
    w isa Val{1} && iszero(_primal(d.p)) && return _beta_log_at_one(d.n - k, k + 1, 1 - d.p)
    w isa Val{2} && isone(_primal(d.p)) && return _beta_log_at_one(k + 1, d.n - k, d.p)
    return _beta_log(d.n - k, k + 1, log1p(-d.p) - log(d.p), w)
end
function _cdf_log(d::NegativeBinomial, x, w)
    k = floor(Float64(_primal(x)))
    k < 0 && return _below(w)
    k == Inf && return _above(w)
    w isa Val{1} && isone(_primal(d.p)) && return _beta_log_at_one(d.r, k + 1, d.p)
    return _beta_log(d.r, k + 1, log(d.p) - log1p(-d.p), w)
end

# `_cdf_log` for the likelihood. Plain numbers take the functions of Distributions, which are up to
# three times faster for large shapes. Where the mass is below 1e-300 these can stop with an
# ArgumentError, underflow or be wrong.
function _mass_log(d, x, w)
    (_has_dual(d) || x isa ForwardDiff.Dual) && return _cdf_log(d, x, w)
    R = float(promote_type(Distributions.partype(d), typeof(x)))
    _nl_within_enzyme(nothing) && return R(_cdf_log(d, x, w))
    v = try
        R(w isa Val{1} ? logcdf(d, x) : logccdf(d, x))
    catch err
        err isa ArgumentError || rethrow()
        R(NaN)
    end
    return v > -690 ? v : R(_cdf_log(d, x, w))
end

# The largest value below the bound l: P(X < l) = P(X ≤ _before(d, l))
_before(d, l) = Distributions.value_support(typeof(d)) === Distributions.Discrete ? ceil(_primal(l)) - 1 : l

# `truncated` computes its normalizer in the constructor, so formulas build it through here. For
# plain numbers it comes from Distributions unless it is so small that 1 - F has lost digits.
_outcome_truncated(d, l, u) = _nl_enzyme_reverse() && d isa ContinuousUnivariateDistribution && !(d isa Truncated) ?
    _truncated_enzyme(d, l, u) : truncated(d, l, u)
# At a bound without effect (±Inf, or the edge of the support) the derivative of the mass can be
# infinite, and 0 * Inf is NaN in Enzyme's reverse mode. The mass is taken at a finite number next
# to it instead; `_logpdf_ad` does not read it.
function _truncated_enzyme(d, l, u)
    a = l === nothing ? nothing : l <= minimum(d) ? max(nextfloat(float(minimum(d))), -1.0e100) : l
    b = u === nothing ? nothing : u >= maximum(d) ? min(prevfloat(float(maximum(d))), 1.0e100) : u
    t = truncated(d, a, b)
    t isa Truncated || return t       # no bounds
    T = typeof(t.logtp)
    c(x) = x === nothing ? nothing : T(x)
    return Truncated(t.untruncated, c(l), c(u), t.loglcdf, t.lcdf, t.ucdf, t.tp, t.logtp)
end
_outcome_truncated(d; lower = nothing, upper = nothing) = _outcome_truncated(d, lower, upper)
function _outcome_truncated(d::_OwnCdf, l, u)
    l === nothing && u === nothing && return d
    plain = !(_has_dual(d) || _any_dual(l, u))
    if plain && !_nl_within_enzyme(nothing)
        t = try
            truncated(d, l, u)
        catch err
            err isa ArgumentError || rethrow()
            nothing
        end
        t !== nothing && t.tp > 1.0e-5 && return t
    end
    R = plain ? float(promote_type(Distributions.partype(d), _bound_type(l), _bound_type(u))) : Union{}
    if u === nothing
        logtp = _cdf_log(d, _before(d, l), Val(2))
        return _truncated_own(R, d, l, u, _log1m(logtp), zero(logtp), logtp)
    end
    pl = l === nothing ? -Inf : _cdf_log(d, _before(d, l), Val(1))
    pu = _cdf_log(d, u, Val(1))
    logtp = if _primal(pl) == -Inf
        pu
    elseif _primal(pl) > -0.69             # both bounds in the upper half
        ql = _cdf_log(d, _before(d, l), Val(2))
        ql + _log1m(_cdf_log(d, u, Val(2)) - ql)
    else
        pu + _log1m(pl - pu)
    end
    return _truncated_own(R, d, l, u, pl, pu, logtp)
end
_bound_type(::Nothing) = Union{}
_bound_type(x) = typeof(x)
# `R`: number type of the result, `Union{}` for that of the masses
function _truncated_own(::Type{R}, d, l, u, pl, pu, logtp) where {R}
    T = R === Union{} ? promote_type(typeof(logtp), typeof(pl), typeof(pu)) : R
    c(x) = x === nothing ? nothing : T(x)
    return Truncated(d, c(l), c(u), T(pl), T(exp(pl)), T(exp(pu)), T(exp(logtp)), T(logtp))
end

# At a bound these are scored by `_container_logpdf` for plain numbers, too (see `_mass_log`).
@inline _has_dual(::Distributions.Censored{<:Union{_OwnCdf, Truncated{<:_OwnCdf}}}) = true

# Mass at a censoring bound; `nothing` leaves other distributions to `logpdf`.
_censored_mass(d, l, u, y) = nothing
function _censored_mass(d::_OwnCdf, l, u, y)
    l !== nothing && y == l && return u !== nothing && l == u ? 0.0 : _mass_log(d, l, Val(1))
    return u !== nothing && y == u ? _mass_log(d, _before(d, u), Val(2)) : -Inf
end
# Truncated to [a, b]: P(X ≤ l | a ≤ X ≤ b) is the mass of [a, l] over that of [a, b].
function _censored_mass(d::Truncated{<:_OwnCdf}, l, u, y)
    a, b, d0 = d.lower, d.upper, d.untruncated
    if l !== nothing && y == l
        (l == u || b !== nothing && l >= b) && return 0.0
        a !== nothing && l < a && return -Inf
        return _outcome_truncated(d0, a, l).logtp - d.logtp
    end
    u !== nothing && y == u || return -Inf
    a !== nothing && u <= a && return 0.0
    b !== nothing && u > b && return -Inf
    return _outcome_truncated(d0, u, b).logtp - d.logtp
end
