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
    d.C isa Copulas.EllipticalCopula &&
        throw(ArgumentError("SklarDist outcomes with discrete marginals need a copula with a deterministic cdf; Copulas.jl evaluates elliptical copula cdfs such as that of $(nameof(typeof(d.C))) numerically, by randomized quasi-Monte Carlo for GaussianCopula. Use an Archimedean copula such as ClaytonCopula, GumbelCopula or FrankCopula."))
    length(y) == length(ms) ||
        throw(DimensionMismatch("SklarDist of length $(length(ms)) evaluated at a vector of length $(length(y))"))
    all(i -> Distributions.insupport(ms[i], y[i]), eachindex(ms)) || return -Inf
    lo = [_discrete_cdf(ms[i], y[i] - 1) for i in eachindex(ms)]
    hi = [_discrete_cdf(ms[i], y[i]) for i in eachindex(ms)]
    return log(Copulas.measure(d.C, lo, hi))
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
