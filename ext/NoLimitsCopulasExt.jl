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
    lo = [_discrete_cdf(ms[i], y[i] - 1) for i in eachindex(ms)]
    hi = [_discrete_cdf(ms[i], y[i]) for i in eachindex(ms)]
    gauss2 || return log(Copulas.measure(C, lo, hi))
    r = C.Σ[1, 2]
    h0, h1, k0, k1 = _normquantile(lo[1]), _normquantile(hi[1]), _normquantile(lo[2]), _normquantile(hi[2])
    p = _bvncdf(h1, k1, r) - _bvncdf(h0, k1, r) - _bvncdf(h1, k0, r) + _bvncdf(h0, k0, r)
    return log(max(p, zero(p)))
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
