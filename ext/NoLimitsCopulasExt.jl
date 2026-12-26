module NoLimitsCopulasExt

# Copulas.jl interop. Loads when NoLimits and Copulas are both present. A
# `SklarDist` exposes its marginals, which is all the generic RE machinery
# needs: marginal-quantile transports (GHQuadrature), linked MCMC sampling,
# and exact plug-in means (a copula never shifts its marginals).

using NoLimits: NoLimits
using Copulas: Copulas, SklarDist
using SpecialFunctions: loggamma
using NoLimits.ForwardDiff: Dual
using Distributions: Distributions, ContinuousUnivariateDistribution,
    DiscreteUnivariateDistribution

# without truncation bounds at ±Inf, which make partials NaN
NoLimits._re_marginals(d::SklarDist) = map(NoLimits._trunc_finite, d.m)

# `logpdf` of Copulas for Duals: with these marginals, and with the cdf of NoLimits for the
# families that have none.
function NoLimits._logpdf_ad(d::SklarDist, x::AbstractVector{<:Real})
    own = any(m -> m isa Union{NoLimits._OwnCdf, Distributions.Truncated}, d.m) &&
        (NoLimits._has_dual(d) || any(v -> v isa Dual, x))
    own && length(x) == length(d) || return Distributions.logpdf(d, x)
    ms, xs = NoLimits._re_marginals(d), ntuple(i -> x[i], Val(length(d.m)))
    lp = sum(map(Distributions.logpdf, ms, xs))
    isfinite(lp) || return lp
    return lp + Distributions.logpdf(d.C, collect(promote(map(_margin_cdf, ms, xs)...)))
end
_margin_cdf(m, x) = clamp(Distributions.cdf(m, x), 0, 1)
_margin_cdf(m::NoLimits._OwnCdf, x) = exp(NoLimits._cdf_log(m, x, Val(1)))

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
        throw(ArgumentError("SklarDist outcomes with discrete marginals need a copula with a deterministic cdf; Copulas.jl evaluates elliptical copula cdfs such as that of $(nameof(typeof(C))) in $(length(ms)) dimensions numerically, by randomized quasi-Monte Carlo for GaussianCopula. $_DISCRETE_SUPPORTED"))
    # Other classes have no evaluator of small cells, where inclusion-exclusion cancels (#557).
    (
        C isa Copulas.IndependentCopula || gauss2 || C isa Copulas.ArchimedeanCopula{2} ||
            C isa Copulas.FGMCopula || C isa Copulas.ClaytonCopula
    ) || throw(ArgumentError("SklarDist outcomes with discrete marginals are not supported for $(_copula_name(C)) in $(length(ms)) dimensions: its small cell probabilities cannot be evaluated accurately. $_DISCRETE_SUPPORTED"))
    C isa Copulas.ClaytonCopula && length(ms) > 2 && _primal(C.G.θ) < 0 &&
        throw(ArgumentError("SklarDist outcomes with discrete marginals need θ >= 0 for a ClaytonCopula in more than two dimensions (got θ = $(_primal(C.G.θ))). $_DISCRETE_SUPPORTED"))
    length(y) == length(ms) ||
        throw(DimensionMismatch("SklarDist of length $(length(ms)) evaluated at a vector of length $(length(y))"))
    if !all(_whole_support, ms)
        cells = map(_whole_cell, ms, Tuple(y))
        return NoLimits._fast_logpdf(SklarDist(C, map(first, cells)), [last(c) for c in cells])
    end
    all(i -> Distributions.insupport(ms[i], y[i]), eachindex(ms)) || return -Inf
    # Under independence the cell mass is the product of the pmfs; the inclusion-exclusion
    # sum of cdf products cancels for cells in the upper tails.
    C isa Copulas.IndependentCopula && return sum(i -> NoLimits._outcome_logpdf(ms[i], y[i]), eachindex(ms))
    lo = [_discrete_cdf(ms[i], y[i] - 1) for i in eachindex(ms)]
    hi = [_discrete_cdf(ms[i], y[i]) for i in eachindex(ms)]
    C isa Copulas.FGMCopula && return _fgm_cell_logmass(C, ms, y, lo, hi)
    if !gauss2
        p = _cell_measure(C, lo, hi)
        if !(_primal(p) >= _CELL_QUAD_BELOW)
            lp = if C isa Copulas.ArchimedeanCopula{2}
                _archimedean2_cell_logmass(C.G, _cell_bounds(ms[1], y[1], lo[1], hi[1]), _cell_bounds(ms[2], y[2], lo[2], hi[2]))
            else
                _clayton_cell_logmass(C.G.θ, [_cell_bounds(ms[i], y[i], lo[i], hi[i]) for i in eachindex(ms)], [_discrete_pdf(ms[i], y[i]) for i in eachindex(ms)])
            end
            (lp === nothing || !isfinite(_primal(lp))) || return lp
        end
        return log(p)
    end
    r = C.Σ[1, 2]
    h0, h1, k0, k1 = _normquantile(lo[1]), _normquantile(hi[1]), _normquantile(lo[2]), _normquantile(hi[2])
    p = _bvncdf(h1, k1, r) - _bvncdf(h0, k1, r) - _bvncdf(h1, k0, r) + _bvncdf(h0, k0, r)
    if !(_primal(p) >= _CELL_QUAD_BELOW)
        h0, h1 = _normbounds(_cell_bounds(ms[1], y[1], lo[1], hi[1]))
        k0, k1 = _normbounds(_cell_bounds(ms[2], y[2], lo[2], hi[2]))
        lp = _gauss2_cell_logmass(h0, h1, k0, k1, r)
        (lp === nothing || !isfinite(_primal(lp))) || return lp
    end
    return log(max(p, zero(p)))
end

# The cells are built in steps of 1. A copula does not change when a margin is relabelled in
# increasing order, so a DiscreteNonParametric on any other grid is scored on 1, 2, ....
_whole_support(m) = true
_whole_support(m::Union{Distributions.DiscreteNonParametric, Distributions.Dirac}) = all(isinteger, Distributions.support(m))
_whole_support(m::NoLimits._OutcomeContainer) = all(_whole_support, NoLimits._outcome_parts(m))
_whole_support(m::NoLimits._DiscreteAffine) = isinteger(m.μ) && isinteger(m.σ) && _whole_support(m.ρ)
_whole_support(m::Distributions.Censored) = _whole_support(m.uncensored) &&
    all(b -> b === nothing || isinf(b) || isinteger(b), (m.lower, m.upper))
function _whole_cell(m, y)
    _whole_support(m) && return m, y
    m isa Distributions.DiscreteNonParametric ||
        throw(ArgumentError("SklarDist outcomes with discrete marginals need marginals on whole numbers or of type DiscreteNonParametric; got $(nameof(typeof(m))) with other values. Rescale the outcome to whole numbers."))
    return Distributions.Categorical(Distributions.probs(m); check_args = false),
        something(findfirst(==(y), Distributions.support(m)), 0)
end

const _DISCRETE_SUPPORTED = "Supported with discrete marginals: IndependentCopula, a bivariate GaussianCopula, bivariate Archimedean copulas (for example ClaytonCopula, GumbelCopula, FrankCopula, JoeCopula, AMHCopula, BB3Copula), FGMCopula and ClaytonCopula with θ >= 0 in any dimension."
_copula_name(C) = C isa Copulas.ArchimedeanCopula ? "ArchimedeanCopula with $(nameof(typeof(C.G)))" : string(nameof(typeof(C)))

# FGM cell mass in closed form: C(u) = ∏ u_i [1 + Σ_S θ_S ∏_{i∈S} (1 - u_i)] and
# Δ[u(1 - u)] = (hi - lo)(1 - lo - hi) give ∏ pmf_i [1 + Σ_S θ_S ∏_{i∈S} (1 - lo_i - hi_i)].
function _fgm_cell_logmass(C, ms, y, lo, hi)
    w = map(eachindex(ms)) do i
        up, x0, x1 = _cell_bounds(ms[i], y[i], lo[i], hi[i])
        up ? x0 + x1 - 1 : 1 - x0 - x1
    end
    # ponytail: the bracket cancels only at the parameter boundary (some θ_S = ±1).
    return sum(i -> NoLimits._outcome_logpdf(ms[i], y[i]), eachindex(ms)) + log1p(Copulas._fgm_red(C.θ, w))
end

# Clayton (θ > 0) in any dimension as a gamma frailty mixture: with Γ ~ Gamma(1/θ, θ) and
# a(u) = ϕ⁻¹(u) = (u^-θ - 1)/θ, the cell mass is E ∏_i [exp(-Γ a(hi_i)) - exp(-Γ a(lo_i))],
# a one-dimensional integral of a nonnegative integrand, here in x = log Γ (log-concave).
# Margin i enters through log a(hi_i) and log(a(lo_i) - a(hi_i)), the latter from the pmf.
struct _ClaytonFrailtyLogIntegrand{T, V}
    θ::T
    c::T             # -loggamma(1/θ) - log(θ)/θ
    la_hi::V         # log a(hi_i), -Inf for hi_i = 1
    ldelta::V        # log(a(lo_i) - a(hi_i)), Inf for lo_i = 0
end

# log(1 - exp(-exp(z)))
_log1mexp_exp(z) = _primal(z) < -20 ? z - exp(z) / 2 : log(-expm1(-exp(z)))

function (f::_ClaytonFrailtyLogIntegrand)(x)
    v = x / f.θ - exp(x) / f.θ + f.c
    for i in eachindex(f.la_hi)
        _primal(f.la_hi[i]) == -Inf || (v -= exp(x + f.la_hi[i]))
        _primal(f.ldelta[i]) == Inf || (v += _log1mexp_exp(x + f.ldelta[i]))
    end
    return v
end

# log ϕ⁻¹(u) from log u: (u^-θ - 1)/θ = u^-θ (1 - u^θ)/θ
_clayton_log_a(θ, logu) = -θ * logu + log(-expm1(θ * logu)) - log(θ)

function _clayton_cell_logmass(θ, cells, pmfs)
    iszero(_primal(θ)) && return sum(log, pmfs)
    T = typeof(float(θ * prod(pmfs)))
    la_hi = Vector{T}(undef, length(cells))
    ldelta = similar(la_hi)
    for (i, (up, x0, x1)) in enumerate(cells)
        logu_hi = up ? log1p(-x1) : log(x1)
        la_hi[i] = iszero(_primal(logu_hi)) ? convert(T, -Inf) : _clayton_log_a(θ, logu_hi)
        if !up && iszero(_primal(x0))
            ldelta[i] = convert(T, Inf)
        else
            # a(lo) - a(hi) = lo^-θ (1 - (lo/hi)^θ)/θ with hi/lo = 1 + pmf/lo
            loglo, lo = up ? (log1p(-x0), 1 - x0) : (log(x0), x0)
            ldelta[i] = -θ * loglo + log(-expm1(-θ * log1p(pmfs[i] / lo))) - log(θ)
        end
    end
    finite_la = [l for l in la_hi if _primal(l) > -Inf]
    lsum = isempty(finite_la) ? convert(T, -Inf) : reduce(_logaddexp, finite_la)
    # All cells start at 0: the mass is the cdf C(hi) = (1 + θ Σ a(hi_i))^(-1/θ).
    all(l -> _primal(l) == Inf, ldelta) && return -_logaddexp(zero(T), log(θ) + lsum) / θ
    # The integrand peaks near Γ = 1/(1/θ + Σ a(hi)) times O(1/θ + d) and decays at least
    # like Γ^(1/θ) below and like exp(-Γ/θ) above.
    k = 1 / _primal(θ)
    xc = -Float64(_primal(_logaddexp(-log(θ), lsum)))
    d = length(cells)
    U = log(_primal(θ)) + log(k + d + 20 * sqrt(k + d) + 100)
    L = min(xc, U) + log(k / 2) - 100 * _primal(θ) - 50
    f = _ClaytonFrailtyLogIntegrand(θ, -loggamma(1 / θ) - log(θ) / θ, la_hi, ldelta)
    return _log_integral(f, L, U; panel_width = 2.0)
end

# The four-term cell mass cancels to round-off once the cell mass is far below the corner
# cdf values (#484 follow-up). Below this mass, or for a NaN mass (Dual quantiles of bounds
# that round to 1), the cell is integrated directly.
const _CELL_QUAD_BELOW = 1.0e-6

# Cell of one margin in the coordinate the guarded evaluators work in: (up, x0, x1) with
# (x0, x1] = (F(y - 1), F(y)], or for cells in the upper half up = true and the survival
# values x0 = 1 - F(y - 1) > x1 = 1 - F(y), which stay resolved where F rounds to 1.
function _cell_bounds(m, y, lo, hi)
    if _primal(lo) > 0.5
        s0, s1 = _discrete_ccdf(m, y - 1), _discrete_ccdf(m, y)
        # The upper sum stops early at gaps or a second mode of the pmf: use it only where it
        # matches the cdf to round-off.
        abs(_primal(s0) + _primal(lo) - 1) <= 1.0e-12 && abs(_primal(s1) + _primal(hi) - 1) <= 1.0e-12 &&
            return (true, s0, s1)
    end
    # Summed pmf values can exceed 1 by round-off, outside the domain of ϕ⁻¹.
    return (false, lo, _primal(hi) > 1 ? one(hi) : hi)
end

_primal(x) = NoLimits._ct_hmm_primal(x)
_finite_or_neg_inf(x) = isfinite(x) ? Float64(x) : -Inf
_log1mexp(x) = x < -log(2) ? log1p(-exp(x)) : log(-expm1(x))

# log ∫_lo^hi exp(g(x)) dx for a unimodal g whose mass may sit in a small part of [lo, hi].
# A midpoint grid narrows the range to where g > max(g) - 40, then 4 panels of 20-point
# Gauss-Legendre integrate. Nodes are placed on primal values, `g` carries the Duals, and an
# unchanged end keeps its own derivative. Returns nothing when g is nowhere finite.
function _log_integral(g, lo, hi; panel_width = Inf)
    n = 64
    L, U = Float64(_primal(lo)), Float64(_primal(hi))
    L < U || return nothing
    hi_kept = true
    for _ in 1:12
        Δ = (U - L) / n
        gs = [_finite_or_neg_inf(_primal(g(L + (i - 0.5) * Δ))) for i in 1:n]
        gmax = maximum(gs)
        gmax == -Inf && return nothing
        i1 = findfirst(>(gmax - 40), gs)
        i2 = findlast(>(gmax - 40), gs)
        hi_kept &= i2 + 1 >= n
        L, U = L + max(i1 - 2, 0) * Δ, L + min(i2 + 1, n) * Δ
        i2 - i1 >= 8 && break
    end
    a = L == _primal(lo) ? lo : L
    # A kept upper end is recomputed as L + n * Δ and equals `hi` only up to rounding, so
    # it is recognised by the flag; it keeps the value U and takes the partials of `hi`.
    b = hi_kept ? U + (hi - _primal(hi)) : U
    W, X = _BVN_W[3], _BVN_X[3]
    # Ranges much wider than the integrand's features (long log-linear tails) need narrower panels.
    panels = clamp(ceil(Int, (_primal(b) - _primal(a)) / panel_width), 4, 500)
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
# With up = true the variable is s = 1 - u.
struct _Arch2CellLogIntegrand{G, B1, B0}
    G::G
    b1::B1
    b0::B0
    up::Bool
end

function (f::_Arch2CellLogIntegrand)(x)
    a = f.up ? _ϕ⁻¹_1m(f.G, x) : Copulas.ϕ⁻¹(f.G, x)
    num = f.b0 === nothing ? _neg_dϕ(f.G, a + f.b1) : _neg_dϕ_diff(f.G, a, f.b1, f.b0)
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
    return -expm1(-G.θ) * e / (G.θ * _frank_1mw(G.θ, t))
end
# 1 - w(t) with w(t) = -expm1(-θ) exp(-t), so that -ϕ'(t) = w / (θ (1 - w)).
_frank_1mw(θ, t) = exp(-t - θ) - expm1(-t)

# -ϕ'(a + b1) + ϕ'(a + b0) for b1 < b0. -ϕ' is nearly constant, so the two terms cancel, when
# both cells lie near u = 1 (a, b small and ϕ'(0) finite) and for Frank with θ << 0. These
# families get forms -ϕ'(t1) (1 - exp(Δ)), Δ = log(-ϕ'(t0)) - log(-ϕ'(t1)) computed from δ = b0 - b1.
_neg_dϕ_diff(G, a, b1, b0) = _neg_dϕ(G, a + b1) - _neg_dϕ(G, a + b0)
function _neg_dϕ_diff(G::Copulas.FrankGenerator, a, b1, b0)
    t1, δ = a + b1, b0 - b1
    iszero(G.θ) && return exp(-t1) * -expm1(-δ)
    # w(t1) - w(t0) = w(t1) (1 - exp(-δ))
    return _neg_dϕ(G, t1) * -expm1(-δ) / _frank_1mw(G.θ, a + b0)
end
const _DiffGenerator = Union{Copulas.ClaytonGenerator, Copulas.GumbelGenerator, Copulas.JoeGenerator, Copulas.AMHGenerator}
_neg_dϕ_diff(G::_DiffGenerator, a, b1, b0) = _neg_dϕ(G, a + b1) * -expm1(_neg_dϕ_logratio(G, a + b1, b0 - b1))
# -ϕ'(t) = (1 + θt)^(-1 - 1/θ), zero for 1 + θt <= 0 (θ < 0).
function _neg_dϕ_logratio(G::Copulas.ClaytonGenerator, t, δ)
    iszero(G.θ) && return -δ
    x = G.θ * δ / (1 + G.θ * t)
    return _primal(x) <= -1 ? oftype(x, -Inf) : -(1 + 1 / G.θ) * log1p(x)
end
# -ϕ'(t) = t^(1/θ - 1) exp(-t^(1/θ)) / θ
function _neg_dϕ_logratio(G::Copulas.GumbelGenerator, t, δ)
    l = log1p(δ / t)
    return (1 / G.θ - 1) * l - t^(1 / G.θ) * expm1(l / G.θ)
end
# -ϕ'(t) = (1 - exp(-t))^(1/θ - 1) exp(-t) / θ
_neg_dϕ_logratio(G::Copulas.JoeGenerator, t, δ) = (1 / G.θ - 1) * log1p(exp(-t) * -expm1(-δ) / -expm1(-t)) - δ
# -ϕ'(t) = (1 - θ) x / (1 - θx)^2 with x = exp(-t); 1 - θx = (1 - θ) - θ expm1(-t).
function _neg_dϕ_logratio(G::Copulas.AMHGenerator, t, δ)
    θ = G.θ
    return -δ + 2 * log1p(θ * exp(-t) * expm1(-δ) / ((1 - θ) - θ * expm1(-t - δ)))
end

# ϕ⁻¹(1 - s), resolved for small s (cells of upper-tail counts). s = 0 is set directly, as
# s^θ and (-log1p(-s))^θ have no finite θ-derivative there.
_ϕ⁻¹_1m(G, s) = Copulas.ϕ⁻¹(G, 1 - s)
_ϕ⁻¹_1m(G::Copulas.ClaytonGenerator, s) = iszero(G.θ) ? -log1p(-s) : expm1(-G.θ * log1p(-s)) / G.θ
_ϕ⁻¹_1m(G::Copulas.GumbelGenerator, s) = (-log1p(-s))^G.θ
_ϕ⁻¹_1m(G::Copulas.JoeGenerator, s) = -log1p(-s^G.θ)
_ϕ⁻¹_1m(G::Copulas.AMHGenerator, s) = log1p((1 - G.θ) * s / (1 - s))
function _ϕ⁻¹_1m(G::Copulas.FrankGenerator, s)
    θ = G.θ
    iszero(θ) && return -log1p(-s)
    # expm1(θs) / expm1(θ), written without overflow for large θ
    q = θ > 0 ? exp(θ * (s - 1)) * expm1(-θ * s) / expm1(-θ) : expm1(θ * s) / expm1(θ)
    _primal(q) <= 0.5 && return -log1p(-q)
    # q rounds to 1 for θ << 0: 1 - q = exp(θs) expm1(θ(1 - s)) / expm1(θ)
    return -θ * s - log(expm1(θ * (1 - s)) / expm1(θ))
end
_ϕ⁻¹_1m_bounded(G, s) = iszero(_primal(s)) ? zero(float(s)) : _ϕ⁻¹_1m(G, s)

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
# _ls_rep at u = 1 - s
_ls_rep_1m(G::Copulas.BB3Generator, s) = G.δ * (-log1p(-s))^G.θ
_ls_rep_1m(G::Copulas.BB6Generator, s) = G.δ * log(-log1p(-s^G.θ))
_ls_rep_1m(G::Copulas.BB7Generator, s) = -G.δ * log1p(-s^G.θ)
_ls_rep_1m_bounded(G, s) = iszero(_primal(s)) ? _ls_rep_at_one(G, s) : _ls_rep_1m(G, s)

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
    up::Bool
end

function (f::_Arch2CellLogSpaceIntegrand)(x)
    r = f.up ? _ls_rep_1m(f.G, x) : _ls_rep(f.G, x)
    l1 = _ls_log_neg_dϕ(f.G, _ls_add(f.G, r, f.b1))
    if f.b0 !== nothing
        # -ϕ' decreases, so the v0 term is the smaller one.
        l0 = _ls_log_neg_dϕ(f.G, _ls_add(f.G, r, f.b0))
        l1 = _primal(l0) < _primal(l1) ? l1 + _log1mexp(l0 - l1) : oftype(l1, -Inf)
    end
    v = l1 - _ls_log_neg_dϕ(f.G, r)
    return isfinite(_primal(v)) ? v : oftype(v, -Inf)
end

# Partner cell (vup, v0, v1) in generator coordinates: v0 = 0 drops the second term.
function _cell_integrand(G, up, (vup, v0, v1))
    vup && return _Arch2CellLogIntegrand(G, _ϕ⁻¹_1m_bounded(G, v1), _ϕ⁻¹_1m_bounded(G, v0), up)
    return _Arch2CellLogIntegrand(G, Copulas.ϕ⁻¹(G, v1), iszero(_primal(v0)) ? nothing : Copulas.ϕ⁻¹(G, v0), up)
end
function _cell_integrand(G::_LogSpaceGenerator, up, (vup, v0, v1))
    vup && return _Arch2CellLogSpaceIntegrand(G, _ls_rep_1m_bounded(G, v1), _ls_rep_1m_bounded(G, v0), up)
    return _Arch2CellLogSpaceIntegrand(G, _ls_rep_bounded(G, v1), iszero(_primal(v0)) ? nothing : _ls_rep(G, v0), up)
end

# Whether cell c (from _cell_bounds) starts above cell d.
function _starts_higher(c, d)
    c[1] == d[1] || return c[1]
    return c[1] ? _primal(c[2]) < _primal(d[2]) : _primal(c[2]) > _primal(d[2])
end

function _archimedean2_cell_logmass(G, cu, cv)
    # The copula is exchangeable: integrate along the margin whose cell starts higher. The
    # partner cell then starts lower, so its two conditional cdfs are not both close to 1
    # (cancellation), and a partner cell starting at 0 gives a single-term integrand.
    _starts_higher(cv, cu) && ((cu, cv) = (cv, cu))
    up, u0, u1 = cu
    # A cell at the origin has mass C(u1, v1); the integrand varies too fast near u = 0.
    G isa _LogSpaceGenerator && !up && iszero(_primal(u0)) &&
        return _ls_logcdf(G, _ls_add(G, _ls_rep_bounded(G, u1), _ls_rep_bounded(G, cv[3])))
    f = _cell_integrand(G, up, cv)
    up || return _log_integral(f, u0, u1)
    # In survival coordinates the cell is [1 - F(y), 1 - F(y - 1)]. A cell at the top of the
    # support reaches s = 0, where the integrand of tail-dependent families is singular unless
    # the partner cell reaches its top as well: integrate in z = log(s).
    iszero(_primal(u1)) && !(cv[1] && iszero(_primal(cv[3]))) &&
        return _log_integral(_ExpVarLogIntegrand(f), min(-700.0, log(u0) - 40), log(u0))
    return _log_integral(f, u1, u0)
end

# log integrand in z = log(s)
struct _ExpVarLogIntegrand{F}
    f::F
end
(g::_ExpVarLogIntegrand)(z) = g.f(exp(z)) + z

# Copulas.jl's Gaussian copula cdf is randomized QMC, so d = 2 uses a deterministic
# bivariate normal cdf. The boundaries avoid the infinite quantile derivative at 0 and 1.
_normquantile(u) = u <= 0 ? -Inf : u >= 1 ? Inf : Distributions.quantile(Distributions.Normal(), u)
_normcdf(x) = Distributions.cdf(Distributions.Normal(), x)
# Normal-scale cell bounds; quantile(1 - s) = -quantile(s) for survival values.
_normbounds((up, x0, x1)) = up ? (-_normquantile(x0), -_normquantile(x1)) : (_normquantile(x0), _normquantile(x1))

function _bvncdf(h, k, r)
    (h == -Inf || k == -Inf) && return zero(r)
    h == Inf && return _normcdf(k) + zero(r)
    k == Inf && return _normcdf(h) + zero(r)
    return _bvnu(-h, -k, r)
end

# Generic-type port of StatsFuns.bvnuppercdf (Genz's Drezner-Wesolowsky variant),
# P(X > h, Y > k) for finite h, k. Differences: no r == 0 shortcut, so the
# derivative in r survives at 0, and one comparison `h >= k` orders h and k for |h - k|,
# max(h, k) and the r < 0 correction: their kinks at h == k cancel, and abs, max and a
# second comparison would pick different sides for a Dual at a tie.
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
    hgek = h >= k
    if abs(r) < 1
        as = (1 - r) * (1 + r)
        a = sqrt(as)
        b = hgek ? h - k : k - h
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
        return bvn + _normcdf(-(hgek ? h : k))
    end
    bvn = -bvn
    hgek || (bvn += _normcdf(k) - _normcdf(h))
    return bvn
end

# StatsFuns scores a Dual Binomial at p = 1 as 0 (#604). At p = 0 or 1 the pmf is a polynomial
# with a zero factor to the power k; from k = 4 on all derivatives in use vanish.
_discrete_pdf(m, j) = Distributions.pdf(m, j)
function _discrete_pdf(m::Distributions.Binomial{<:Dual}, j)
    n, p = Distributions.params(m)
    0 < _primal(p) < 1 && return Distributions.pdf(m, j)
    k = iszero(_primal(p)) ? j : n - j
    return 0 <= k <= 3 && k <= n && isinteger(k) ? binomial(n, Int(k)) * p^Int(j) * (1 - p)^Int(n - j) : zero(p)
end
_discrete_pdf(m::Distributions.MixtureModel, j) = NoLimits._has_dual(m) ?
    sum(w * _discrete_pdf(c, j) for (w, c) in zip(Distributions.probs(m), Distributions.components(m))) :
    Distributions.pdf(m, j)

# Summing the pmf keeps ForwardDiff working: the incomplete gamma/beta cdfs of
# Poisson, Binomial or NegativeBinomial have no Dual methods.
# ponytail: O(y) per margin, switch to cdf once those have Dual rules.
function _discrete_cdf(m, k)
    lo = ceil(minimum(m))          # a truncation bound need not be whole
    isfinite(lo) || return Distributions.cdf(m, k)
    k < lo && return float(zero(Distributions.partype(m)))
    return sum(j -> _discrete_pdf(m, j), lo:floor(Int, k))
end

# 1 - F(k) as an upper pmf sum (accurate where F(k) rounds to 1). It stops once the terms
# decrease and fall below 1e-20 of the sum, or after 10^6 terms; _cell_bounds checks it.
function _discrete_ccdf(m, k)
    isfinite(minimum(m)) || return Distributions.ccdf(m, k)
    j0 = max(floor(Int, k) + 1, ceil(minimum(m)))
    hi = floor(maximum(m))
    s = float(zero(Distributions.partype(m)))
    prev = Inf
    for j in j0:(isfinite(hi) ? min(Int(hi), j0 + 10^6) : j0 + 10^6)
        p = _discrete_pdf(m, j)
        s += p
        q = _primal(p)
        q <= prev && q <= 1.0e-20 * _primal(s) && break
        prev = q
    end
    return s
end

end
