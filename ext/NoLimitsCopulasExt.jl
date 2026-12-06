module NoLimitsCopulasExt

# Copulas.jl interop. Loads when NoLimits and Copulas are both present. A
# `SklarDist` exposes its marginals, which is all the generic RE machinery
# needs: marginal-quantile transports (GHQuadrature), linked MCMC sampling,
# and exact plug-in means (a copula never shifts its marginals).

using NoLimits: NoLimits
using Copulas: Copulas, SklarDist
using Distributions: Distributions, ContinuousUnivariateDistribution,
    DiscreteUnivariateDistribution

NoLimits._re_marginals(d::SklarDist) = d.m

# Copulas' logpdf adds marginal logpdfs to the copula log-density, which is a density
# only for continuous margins. With discrete margins the likelihood is the copula mass
# of the cell (F(y - 1), F(y)] (#484).
function NoLimits._fast_logpdf(d::SklarDist, y::AbstractVector{<:Real})
    ms = d.m
    all(m -> m isa ContinuousUnivariateDistribution, ms) && return nothing
    all(m -> m isa DiscreteUnivariateDistribution, ms) ||
        throw(ArgumentError("SklarDist outcomes must have either all continuous or all discrete marginals; mixed marginals are not supported."))
    C = d.C
    gauss2 = C isa Copulas.GaussianCopula && length(ms) == 2
    C isa Copulas.EllipticalCopula && !gauss2 &&
        throw(ArgumentError("SklarDist outcomes with discrete marginals need a copula with a deterministic cdf; Copulas.jl evaluates elliptical copula cdfs such as that of $(nameof(typeof(C))) in $(length(ms)) dimensions numerically, by randomized quasi-Monte Carlo for GaussianCopula. Use a bivariate GaussianCopula or an Archimedean copula such as ClaytonCopula, GumbelCopula or FrankCopula."))
    length(y) == length(ms) ||
        throw(DimensionMismatch("SklarDist of length $(length(ms)) evaluated at a vector of length $(length(y))"))
    all(i -> Distributions.insupport(ms[i], y[i]), eachindex(ms)) || return -Inf
    # Under independence the cell mass is the product of the pmfs; the inclusion-exclusion
    # sum of cdf products cancels for cells in the upper tails.
    C isa Copulas.IndependentCopula && return sum(i -> Distributions.logpdf(ms[i], y[i]), eachindex(ms))
    lo = [_discrete_cdf(ms[i], y[i] - 1) for i in eachindex(ms)]
    hi = [_discrete_cdf(ms[i], y[i]) for i in eachindex(ms)]
    if !gauss2
        p = _cell_measure(C, lo, hi)
        if C isa Copulas.ArchimedeanCopula{2} && _primal(p) < _CELL_QUAD_BELOW
            lp = _archimedean2_cell_logmass(C.G, lo, hi)
            (lp === nothing || !isfinite(_primal(lp))) || return lp
        end
        return log(p)
    end
    r = C.Σ[1, 2]
    h0, h1, k0, k1 = _normquantile(lo[1]), _normquantile(hi[1]), _normquantile(lo[2]), _normquantile(hi[2])
    p = _bvncdf(h1, k1, r) - _bvncdf(h0, k1, r) - _bvncdf(h1, k0, r) + _bvncdf(h0, k0, r)
    if _primal(p) < _CELL_QUAD_BELOW
        lp = _gauss2_cell_logmass(h0, h1, k0, k1, r)
        (lp === nothing || !isfinite(_primal(lp))) || return lp
    end
    return log(max(p, zero(p)))
end

# The four-term cell mass cancels to round-off once the cell mass is far below the corner
# cdf values (#484 follow-up). Below this mass, the cell is integrated directly.
const _CELL_QUAD_BELOW = 1.0e-6

_primal(x) = NoLimits._ct_hmm_primal(x)
_finite_or_neg_inf(x) = isfinite(x) ? Float64(x) : -Inf
_log1mexp(x) = x < -log(2) ? log1p(-exp(x)) : log(-expm1(x))

# log ∫_lo^hi exp(g(x)) dx for a unimodal g whose mass may sit in a small part of [lo, hi].
# A midpoint grid narrows the range to where g > max(g) - 40, then 4 panels of 20-point
# Gauss-Legendre integrate. Nodes are placed on primal values, `g` carries the Duals, and an
# unchanged end keeps its own derivative. Returns nothing when g is nowhere finite.
function _log_integral(g, lo, hi)
    n = 64
    L, U = Float64(_primal(lo)), Float64(_primal(hi))
    L < U || return nothing
    for _ in 1:12
        Δ = (U - L) / n
        gs = [_finite_or_neg_inf(_primal(g(L + (i - 0.5) * Δ))) for i in 1:n]
        gmax = maximum(gs)
        gmax == -Inf && return nothing
        i1 = findfirst(>(gmax - 40), gs)
        i2 = findlast(>(gmax - 40), gs)
        L, U = L + max(i1 - 2, 0) * Δ, L + min(i2 + 1, n) * Δ
        i2 - i1 >= 8 && break
    end
    a = L == _primal(lo) ? lo : L
    b = U == _primal(hi) ? hi : U
    W, X = _BVN_W[3], _BVN_X[3]
    panels = 4
    hw = (b - a) / (2 * panels)
    terms = [
        log(W[i]) + g(a + hw * (2k + 1 + j * X[i])) for k in 0:(panels - 1) for i in eachindex(W) for j in (-1, 1)
    ]
    m = maximum(t -> _finite_or_neg_inf(_primal(t)), terms)
    m == -Inf && return nothing
    return log(hw) + m + log(sum(t -> isfinite(_primal(t)) ? exp(t - m) : zero(t), terms))
end

# Gaussian cell mass = ∫_{h0}^{h1} φ(x) P(k0 < Y <= k1 | X = x) dx, the conditional mass
# taken from the tail that avoids cancellation.
struct _Gauss2CellLogIntegrand{K0, K1, R}
    k0::K0
    k1::K1
    r::R
    s::R
end

function (f::_Gauss2CellLogIntegrand)(x)
    N = Distributions.Normal()
    lx = Distributions.logpdf(N, x)
    lo_inf, hi_inf = f.k0 == -Inf, f.k1 == Inf
    lo_inf && hi_inf && return lx
    lo_inf && return lx + Distributions.logcdf(N, (f.k1 - f.r * x) / f.s)
    a = (f.k0 - f.r * x) / f.s
    hi_inf && return lx + Distributions.logccdf(N, a)
    b = (f.k1 - f.r * x) / f.s
    if _primal(a) > 0
        la = Distributions.logccdf(N, a)
        return lx + la + _log1mexp(Distributions.logccdf(N, b) - la)
    end
    lb = Distributions.logcdf(N, b)
    return lx + lb + _log1mexp(Distributions.logcdf(N, a) - lb)
end

function _gauss2_cell_logmass(h0, h1, k0, k1, r)
    (_primal(h0) < _primal(h1) && _primal(k0) < _primal(k1)) || return nothing
    s = sqrt((1 - r) * (1 + r))
    g = _Gauss2CellLogIntegrand(k0, k1, promote(r, s)...)
    # φ(±40) underflows, so infinite ends are cut there.
    return _log_integral(g, isinf(h0) ? -40.0 : h0, isinf(h1) ? 40.0 : h1)
end

# Archimedean cell mass = ∫_{u0}^{u1} ∂C/∂u(u, v1) - ∂C/∂u(u, v0) du with
# ∂C/∂u(u, v) = ϕ'(ϕ⁻¹(u) + ϕ⁻¹(v)) / ϕ'(ϕ⁻¹(u)); v0 = 0 drops the second term.
struct _Arch2CellLogIntegrand{G, B1, B0}
    G::G
    b1::B1
    b0::B0
end

function (f::_Arch2CellLogIntegrand)(u)
    a = Copulas.ϕ⁻¹(f.G, u)
    num = _neg_dϕ(f.G, a + f.b1)
    f.b0 === nothing || (num -= _neg_dϕ(f.G, a + f.b0))
    den = _neg_dϕ(f.G, a)
    # A generator derivative can still overflow or lose its sign, so such nodes count as
    # empty and a cell without valid nodes falls back to the four-term mass.
    (isfinite(_primal(num)) && _primal(num) > 0 && isfinite(_primal(den)) && _primal(den) > 0) ||
        return oftype(num / den, -Inf)
    return log(num) - log(den)
end

# -ϕ'(t). Copulas.jl's derivatives of the Joe and Frank generators cancel near t = 0, which
# strong dependence reaches for cells near u = 1; those two get cancellation-free forms.
_neg_dϕ(G, t) = -Copulas.ϕ⁽¹⁾(G, t)
_neg_dϕ(G::Copulas.JoeGenerator, t) = (-expm1(-t))^(1 / G.θ) / (G.θ * expm1(t))
function _neg_dϕ(G::Copulas.FrankGenerator, t)
    iszero(G.θ) && return exp(-t)
    e = exp(-t)
    return -expm1(-G.θ) * e / (G.θ * (exp(-t - G.θ) - expm1(-t)))
end

# BB3, BB6 and BB7: Copulas.jl's Float64 generator inverse, derivative and cdf overflow,
# underflow or cancel for strong dependence (cells -Inf or off by percent). Their cdf and
# cell integrand are evaluated in log space on a reparametrised generator argument
# r = _ls_rep(G, u): log1p(ϕ⁻¹(u)) for BB3 and BB7, log(ϕ⁻¹(u)) for BB6.
const _LogSpaceGenerator = Union{Copulas.BB3Generator, Copulas.BB6Generator, Copulas.BB7Generator}

# log(1 - (1 - u)^θ)
_log1m_pow1m(u, θ) = _log1mexp(θ * log1p(-u))

# log(exp(x) + exp(y) - 1) for x, y >= 0, i.e. log1p(s + t) from x = log1p(s), y = log1p(t).
function _log1p_add(x, y)
    _primal(x) < _primal(y) && ((x, y) = (y, x))
    return x + log1p(exp(y - x) * -expm1(-y))
end

function _logaddexp(x, y)
    _primal(x) < _primal(y) && ((x, y) = (y, x))
    _primal(y) == -Inf && return x
    return x + log1p(exp(y - x))
end

_ls_rep(G::Copulas.BB3Generator, u) = G.δ * (-log(u))^G.θ
_ls_rep(G::Copulas.BB6Generator, u) = G.δ * log(-_log1m_pow1m(u, G.θ))
_ls_rep(G::Copulas.BB7Generator, u) = -G.δ * _log1m_pow1m(u, G.θ)
# ϕ⁻¹(1) = 0, set directly: log1p(-u) has an infinite derivative at u = 1.
_ls_rep_at_one(::Copulas.BB6Generator, u) = oftype(float(u), -Inf)
_ls_rep_at_one(::_LogSpaceGenerator, u) = zero(float(u))
_ls_rep_bounded(G, u) = isone(_primal(u)) ? _ls_rep_at_one(G, u) : _ls_rep(G, u)

_ls_add(::Copulas.BB6Generator, r, q) = _logaddexp(r, q)
_ls_add(::_LogSpaceGenerator, r, q) = _log1p_add(r, q)

# log C(u, v) from the summed representation s of ϕ⁻¹(u) + ϕ⁻¹(v).
_ls_logcdf(G::Copulas.BB3Generator, s) = -(s / G.δ)^(1 / G.θ)
_ls_logcdf(G::Copulas.BB6Generator, s) = _log1mexp(_log1mexp(-exp(s / G.δ)) / G.θ)
_ls_logcdf(G::Copulas.BB7Generator, s) = _log1mexp(_log1mexp(-s / G.δ) / G.θ)

function _ls_cdf(G, u, v)
    T = typeof(float(u * v * G.θ))
    (iszero(_primal(u)) || iszero(_primal(v))) && return zero(T)
    isone(_primal(u)) && return convert(T, v)
    isone(_primal(v)) && return convert(T, u)
    return convert(T, exp(_ls_logcdf(G, _ls_add(G, _ls_rep(G, u), _ls_rep(G, v)))))
end

# Copulas.measure, with the log-space cdf for these families.
_cell_measure(C, lo, hi) = Copulas.measure(C, lo, hi)
function _cell_measure(C::Copulas.ArchimedeanCopula{2, <:_LogSpaceGenerator}, lo, hi)
    u0, v0, u1, v1 = map(x -> _primal(x) > 1 ? one(x) : x, (lo[1], lo[2], hi[1], hi[2]))
    G = C.G
    p = _ls_cdf(G, u1, v1) - _ls_cdf(G, u0, v1) - _ls_cdf(G, u1, v0) + _ls_cdf(G, u0, v0)
    return max(p, zero(p))
end

# log(-ϕ'(s)) at the representation r of s.
function _ls_log_neg_dϕ(G::Copulas.BB3Generator, r)
    A = r / G.δ
    return -A^(1 / G.θ) + (1 / G.θ - 1) * log(A) - log(G.θ * G.δ) - r
end
function _ls_log_neg_dϕ(G::Copulas.BB6Generator, r)
    q = exp(r / G.δ)
    return (1 / G.θ - 1) * _log1mexp(-q) - q + (1 / G.δ - 1) * r - log(G.θ * G.δ)
end
_ls_log_neg_dϕ(G::Copulas.BB7Generator, r) =
    (1 / G.θ - 1) * _log1mexp(-r / G.δ) - (1 / G.δ + 1) * r - log(G.θ * G.δ)

struct _Arch2CellLogSpaceIntegrand{G, B1, B0}
    G::G
    b1::B1
    b0::B0
end

function (f::_Arch2CellLogSpaceIntegrand)(u)
    r = _ls_rep(f.G, u)
    l1 = _ls_log_neg_dϕ(f.G, _ls_add(f.G, r, f.b1))
    if f.b0 !== nothing
        # -ϕ' decreases, so the v0 term is the smaller one.
        l0 = _ls_log_neg_dϕ(f.G, _ls_add(f.G, r, f.b0))
        l1 = _primal(l0) < _primal(l1) ? l1 + _log1mexp(l0 - l1) : oftype(l1, -Inf)
    end
    v = l1 - _ls_log_neg_dϕ(f.G, r)
    return isfinite(_primal(v)) ? v : oftype(v, -Inf)
end

_cell_integrand(G, v1, v0) =
    _Arch2CellLogIntegrand(G, Copulas.ϕ⁻¹(G, v1), iszero(_primal(v0)) ? nothing : Copulas.ϕ⁻¹(G, v0))
_cell_integrand(G::_LogSpaceGenerator, v1, v0) =
    _Arch2CellLogSpaceIntegrand(G, _ls_rep_bounded(G, v1), iszero(_primal(v0)) ? nothing : _ls_rep(G, v0))

function _archimedean2_cell_logmass(G, lo, hi)
    # Summed pmf values can exceed 1 by round-off, outside the domain of ϕ⁻¹.
    u0, v0, u1, v1 = map(x -> _primal(x) > 1 ? one(x) : x, (lo[1], lo[2], hi[1], hi[2]))
    # The copula is exchangeable: integrate along the margin whose cell starts higher. The
    # partner cell then starts lower, so its two conditional cdfs are not both close to 1
    # (cancellation), and a partner cell starting at 0 gives a single-term integrand.
    if _primal(v0) > _primal(u0)
        u0, v0, u1, v1 = v0, u0, v1, u1
    end
    # A cell at the origin has mass C(u1, v1); the integrand varies too fast near u = 0.
    G isa _LogSpaceGenerator && iszero(_primal(u0)) &&
        return _ls_logcdf(G, _ls_add(G, _ls_rep_bounded(G, u1), _ls_rep_bounded(G, v1)))
    return _log_integral(_cell_integrand(G, v1, v0), u0, u1)
end

# Copulas.jl's Gaussian copula cdf is randomized QMC, so d = 2 uses a deterministic
# bivariate normal cdf. The boundaries avoid the infinite quantile derivative at 0 and 1.
_normquantile(u) = u <= 0 ? -Inf : u >= 1 ? Inf : Distributions.quantile(Distributions.Normal(), u)
_normcdf(x) = Distributions.cdf(Distributions.Normal(), x)

function _bvncdf(h, k, r)
    (h == -Inf || k == -Inf) && return zero(r)
    h == Inf && return _normcdf(k) + zero(r)
    k == Inf && return _normcdf(h) + zero(r)
    return _bvnu(-h, -k, r)
end

# Generic-type port of StatsFuns.bvnuppercdf (Genz's Drezner-Wesolowsky variant),
# P(X > h, Y > k) for finite h, k. Differences: no r == 0 shortcut, so the
# derivative in r survives at 0, and abs(h - k) instead of sqrt((h - k)^2).
const _BVN_W = (
    (0.1713244923791705, 0.3607615730481384, 0.4679139345726904),
    (
        0.04717533638651177, 0.1069393259953183, 0.1600783285433464,
        0.2031674267230659, 0.2334925365383547, 0.2491470458134029,
    ),
    (
        0.01761400713915212, 0.04060142980038694, 0.06267204833410906,
        0.08327674157670475, 0.1019301198172404, 0.1181945319615184,
        0.1316886384491766, 0.1420961093183821, 0.1491729864726037, 0.1527533871307259,
    ),
)
const _BVN_X = (
    (-0.9324695142031522, -0.6612093864662647, -0.238619186083197),
    (
        -0.9815606342467191, -0.904117256370475, -0.769902674194305,
        -0.5873179542866171, -0.3678314989981802, -0.1252334085114692,
    ),
    (
        -0.9931285991850949, -0.9639719272779138, -0.9122344282513259,
        -0.8391169718222188, -0.7463319064601508, -0.636053680726515,
        -0.5108670019508271, -0.3737060887154196, -0.2277858511416451, -0.07652652113349733,
    ),
)

function _bvnu(h, k, r)
    ng = abs(r) < 0.3 ? 1 : abs(r) < 0.75 ? 2 : 3
    W, X = _BVN_W[ng], _BVN_X[ng]
    hk = h * k
    bvn = zero(h * k * r)
    if abs(r) < 0.925
        hs = (h * h + k * k) / 2
        asr = asin(r)
        for i in eachindex(W), j in (-1, 1)
            sn = sin(asr * (j * X[i] + 1) / 2)
            bvn += W[i] * exp((sn * hk - hs) / (1 - sn * sn))
        end
        return bvn * asr / (4pi) + _normcdf(-h) * _normcdf(-k)
    end
    if r < 0
        k = -k
        hk = -hk
    end
    if abs(r) < 1
        as = (1 - r) * (1 + r)
        a = sqrt(as)
        b = abs(h - k)
        bs = b^2
        c = (4 - hk) / 8
        d = (12 - hk) / 16
        asr = -(bs / as + hk) / 2
        if asr > -100
            bvn = a * exp(asr) * (1 - c * (bs - as) * (1 - d * bs / 5) / 3 + c * d * as * as / 5)
        end
        if -hk < 100
            bvn -= exp(-hk / 2) * sqrt(2pi) * _normcdf(-b / a) * b * (1 - c * bs * (1 - d * bs / 5) / 3)
        end
        a /= 2
        for i in eachindex(W), j in (-1, 1)
            xs = (a * (j * X[i] + 1))^2
            rs = sqrt(1 - xs)
            asr = -(bs / xs + hk) / 2
            if asr > -100
                bvn += a * W[i] * exp(asr) * (exp(-hk * (1 - rs) / (2 * (1 + rs))) / rs - (1 + c * xs * (1 + d * xs)))
            end
        end
        bvn /= -2pi
    end
    if r > 0
        return bvn + _normcdf(-max(h, k))
    end
    bvn = -bvn
    k > h && (bvn += _normcdf(k) - _normcdf(h))
    return bvn
end

# Summing the pmf keeps ForwardDiff working: the incomplete gamma/beta cdfs of
# Poisson, Binomial or NegativeBinomial have no Dual methods.
# ponytail: O(y) per margin, switch to cdf once those have Dual rules.
function _discrete_cdf(m, k)
    lo = minimum(m)
    isfinite(lo) || return Distributions.cdf(m, k)
    k < lo && return float(zero(Distributions.partype(m)))
    return sum(j -> Distributions.pdf(m, j), lo:floor(Int, k))
end

end
