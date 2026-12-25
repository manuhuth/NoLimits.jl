using Distributions

export LatentClass

const _CLASS_SD = 0.1

"""
    LatentClass(p)

Random effect for a hidden class of each level: class `k` has probability `p[k]`. `@formulas` and
`@preDifferentialEquation` read the class as `round(Int, z)` or, with two classes, `z < 1.5`.

It is a mixture of very narrow normal distributions at 1, 2, ..., `length(p)`, so Laplace, FOCEI and
GHQuadrature sum over the classes. SAEM and MCEM accept it, too. VEM and BayesVEM can end at a wrong
solution, because their normal approximation cannot change the class of a level.
"""
LatentClass(p::AbstractVector{<:Real}) = MixtureModel([Normal(float(k), _CLASS_SD) for k in eachindex(p)], collect(p))
_is_class_code(d) = d isa Normal && std(d) == _CLASS_SD && isinteger(mean(d))
_is_latent_class(d) = d isa MixtureModel && all(k -> component(d, k) == Normal(float(k), _CLASS_SD), 1:ncomponents(d))
