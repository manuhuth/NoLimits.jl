export Multistart
export MultistartFitResult
export get_multistart_results
export get_multistart_errors
export get_multistart_starts
export get_multistart_failed_results
export get_multistart_failed_starts
export get_multistart_best_index
export get_multistart_best

using ComponentArrays
using Distributions
using LinearAlgebra
using ProgressMeter
using Random
using SciMLBase

"""
    Multistart(; dists, n_draws_requested, n_draws_used, sampling, serialization, rng,
               progress, screening, ebe_maxiters)

Multistart wrapper that runs any optimization-based fitting method from multiple initial
parameter vectors and returns the best result.

Starting points are drawn either from the fixed-effect priors or from user-supplied
`dists`; the top-`n_draws_used` candidates (by a cheap objective evaluation) are then
fully optimized.

# Keyword Arguments
- `dists::NamedTuple = NamedTuple()`: per-parameter sampling distributions, keyed by
  fixed-effect name. Parameters without an entry use their prior, if available. Both are
  bounded to the parameter's declared natural-scale bounds before sampling (truncation,
  or per-coordinate truncated marginals for a multivariate distribution), with a warning.
- `n_draws_used::Int = 10`: number of starting points to fully optimize.
- `n_draws_requested::Int = n_draws_used`: number of candidate starting points, including the
  model's initial values (candidate 1), so `n_draws_requested - 1` candidates are sampled. With
  more candidates than `n_draws_used` the best ones are chosen by `screening`; by default all
  candidates are optimized without screening.
- `sampling::Symbol = :random`: sampling strategy for starting points: `:random` or `:lhs`
  (Latin hypercube sampling).
- `serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads()`: parallelisation
  strategy for running multiple starts: `EnsembleThreads()` or `EnsembleSerial()`; any
  other ensemble raises an `ArgumentError`.
- `rng::Union{Nothing, AbstractRNG} = nothing`: random-number generator for sampling the
  starts and seeding the per-start fits. `nothing` creates a fresh `Xoshiro(42)` at each
  `fit_model` call, so a multistart fit is reproducible by default, also when the same
  `Multistart` object is reused. A `rng` passed to `fit_model` seeds the per-start fits.
- `progress::Bool = true`: whether to display progress bars for the screening and fitting phases.
- `screening::Symbol = :prior_mean`: objective used for pre-selecting starting points.
  - `:prior_mean` - evaluates the observation log-likelihood with random effects fixed at
    their prior means under each candidate θ. Fast but ignores RE adaptability.
  - `:ebe` - for each candidate θ, first computes the Empirical Bayes Estimates (EBEs) by
    maximizing the joint log-density (observation ll + RE prior), then scores the Laplace
    approximation of the marginal log-likelihood at the EBEs: per batch (individuals that
    share random-effect levels; a single individual without shared levels) the joint
    log-density plus `n_b/2 · log(2π) - ½ log det(-H)`, with `H` the Hessian of the joint
    log-density (one Hessian per batch and candidate). Support edges of bounded random
    effects and simplex-valued random effects are treated as in [`Laplace`](@ref). More
    accurate but slower. A candidate whose EBE solve fails or whose `-H` does not factor
    scores `-Inf`.
  Without random effects both screenings score the observation log-likelihood. Screening
  ignores `penalty`, `constants_re`, priors and `extra_objective`; `constants` are applied.
- `ebe_maxiters::Int = 30`: maximum iterations of each inner optimization (one per
  individual or batch) when `screening = :ebe`. Lower values trade accuracy for speed.

With `penalty = (; ζ = :auto)` the penalty differs between the runs, and they are ranked by the
approximate evidence (see [`fit_model`](@ref)). Runs of a network without a penalty give a warning:
the lowest objective is often the run that overfits most.

Runs are ranked by `get_objective`, lowest first; VI reports the final ELBO, which is
negated for the ranking, and BayesVEM runs are ranked by their bound. Laplace, FOCEI, SAEM, MCEM
and VEM runs are ranked by the marginal log-likelihood at each run's estimate minus `penalty` and
`extra_objective` (SAEMMAP and MCEMMAP: plus the log-prior), highest first. Their own objective is
not enough: the final complete-data Q of SAEM and MCEM is not comparable across estimates, and of
many Laplace or FOCEI runs the one with the lowest objective is often one whose approximation error
is large. The value is computed by importance sampling with the same random seeds for all runs, with
more draws only where runs are close. Models with a simplex-valued random effect (`MvLogitNormal`,
`Dirichlet`) or with `re_correlation` keep the ranking by the approximate value. Runs that end at the same estimate share it, and it is not computed
when all of them do. A warning says when the approximate value (for SAEM, MCEM and VEM the Laplace
approximation) prefers a run that is more than 1 worse, and when the objective of the returned Laplace or FOCEI run
is more than 1 away from its marginal log-likelihood. `get_objective` still returns the objective of the method. A run
whose value fails or is not finite, or whose objective cannot be computed at its estimate, is ranked last.
"""
struct Multistart{D, S, R}
    dists::D
    n_draws_requested::Int
    n_draws_used::Int
    sampling::Symbol
    serialization::S
    rng::R
    progress::Bool
    screening::Symbol
    ebe_maxiters::Int
end

"""
    MultistartFitResult{M, R, RE, S, E, B}

Result from a [`Multistart`](@ref) run. Stores all successful and failed per-start
results together with the index of the best successful start (lowest objective; for VI,
whose objective is maximized, the highest; for Laplace, FOCEI, SAEM, MCEM and VEM the highest
marginal log-likelihood at the estimate, minus `penalty` and `extra_objective`). The `solution`
of each run is the optimizer's final point in its own coordinates, not its solution object; read
the estimates with [`get_params`](@ref).

Use the accessor functions to retrieve individual components:
[`get_multistart_results`](@ref), [`get_multistart_errors`](@ref),
[`get_multistart_starts`](@ref), [`get_multistart_failed_results`](@ref),
[`get_multistart_failed_starts`](@ref), [`get_multistart_best_index`](@ref),
[`get_multistart_best`](@ref).

Post-processing (`summarize`, `compute_uq`, `get_residuals`, `predict`,
`complete_data_loglikelihood`, `get_marginal_likelihood`, `compute_shrinkage`,
`compare_parameters`, every `plot_*` function, ...) accepts a `MultistartFitResult`
directly, also in the `f(dm, res)` form, and acts on the best run. [`get_multistart_best`](@ref) is still available when the underlying
[`FitResult`](@ref) itself is needed.
"""
struct MultistartFitResult{M, R, RE, S, E, B}
    method::M
    results_ok::R
    results_err::RE
    starts_ok::S
    starts_err::S
    errors_err::E
    best_idx::Int
    scores_ok::B
end

function Multistart(;
        dists = NamedTuple(),
        n_draws_used::Int = 10,
        n_draws_requested::Int = n_draws_used,
        sampling::Union{Symbol, AbstractString} = :random,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::Union{Nothing, AbstractRNG} = nothing,
        progress::Bool = true,
        screening::Union{Symbol, AbstractString} = :prior_mean,
        ebe_maxiters::Int = 30
    )
    sampling = _as_symbol(sampling)
    screening = _as_symbol(screening)
    dists = _as_namedtuple(dists)
    dists isa NamedTuple ||
        error("Multistart: dists must be a NamedTuple (or Dict) keyed by fixed-effect name; got $(typeof(dists)).")
    for (k, d) in Base.pairs(dists)
        _valid_ms_dist(d) ||
            error("Multistart: dists entry $(k) must be a Distribution or an array of univariate Distributions (entries may be `nothing`); got $(repr(d)).")
    end
    n_draws_used < 1 && error("n_draws_used must be ≥ 1.")
    # `0` used to be accepted and then silently expanded to `n_draws_used` (#220).
    n_draws_requested < 1 &&
        error("n_draws_requested must be >= 1 (it is the number of candidate starting points to sample); got $(n_draws_requested).")
    (sampling == :random || sampling == :lhs) || error("sampling must be :random or :lhs.")
    (screening == :prior_mean || screening == :ebe) ||
        error("screening must be :prior_mean or :ebe.")
    ebe_maxiters < 1 && error("ebe_maxiters must be ≥ 1.")
    _check_serialization(serialization)
    return Multistart(
        dists, n_draws_requested, n_draws_used, sampling, serialization, rng,
        progress, screening, ebe_maxiters
    )
end

_valid_ms_dist(d) = d isa Distribution ||
    (d isa AbstractArray && all(x -> x === nothing || x isa UnivariateDistribution, d))

function _lhs_unit(n::Int, rng::AbstractRNG)
    u = ((0:(n - 1)) .+ rand(rng, n)) ./ n
    return u[Random.randperm(rng, n)]
end

function _lhs_draws_univariate(dist, n::Int, rng::AbstractRNG)
    applicable(Distributions.quantile, dist, 0.5) || return nothing
    u = _lhs_unit(n, rng)
    return [Distributions.quantile(dist, ui) for ui in u]
end

function _lhs_draws_array(dist, n::Int, rng::AbstractRNG, size_hint)
    total = length(size_hint)
    dist isa MultivariateDistribution && length(dist) != total && return nothing
    # Stratify standard-normal scores and map them through the Cholesky factor, so the
    # correlation is kept.
    if dist isa Distributions.AbstractMvNormal && length(dist) == total
        L = cholesky(Symmetric(Matrix(cov(dist)))).L
        z = [_lhs_draws_univariate(Normal(), n, rng) for _ in 1:total]
        μ = mean(dist)
        return Any[reshape(μ .+ L * [z[j][i] for j in 1:total], size(size_hint)) for i in 1:n]
    end
    m1 = _laplace_marginal_mvnormal(dist, 1)
    m1 === nothing && return nothing
    draws = [Vector{Any}(undef, n) for _ in 1:total]
    for j in 1:total
        mj = _laplace_marginal_mvnormal(dist, j)
        mj === nothing && return nothing
        dj = _lhs_draws_univariate(mj, n, rng)
        dj === nothing && return nothing
        draws[j] = dj
    end
    out = Vector{Any}(undef, n)
    for i in 1:n
        v = similar(size_hint)
        for j in 1:total
            v[j] = draws[j][i]
        end
        out[i] = reshape(v, size(size_hint))
    end
    return out
end

# NaN compares false against both bounds, so the finiteness test is what keeps a NaN or
# Inf draw from reaching the optimizer as a start value (#229).
function _check_bounds(name::Symbol, v, lower, upper)
    if v isa Number
        if !(isfinite(v) && v >= lower && v <= upper)
            error("Multistart start for $(name) is not finite or violates bounds (got $(v)). Use a truncated distribution for sampling.")
        end
        return
    end
    bad = findall(@. !isfinite(v) | (v < lower) | (v > upper))
    return isempty(bad) ||
        error("Multistart start for $(name) is not finite or violates bounds at indices $(bad). Use a truncated distribution for sampling.")
end

function _multistart_sample_value(name::Symbol, sample, value, param, lower, upper)
    size(sample) == size(value) ||
        error("Multistart start for $(name) has size $(size(sample)); expected $(size(value)).")
    _check_bounds(name, sample, lower, upper)
    if param isa ProbabilityVector
        return ProbabilityVector(sample; name, param.scale).value
    elseif param isa DiscreteTransitionMatrix
        return DiscreteTransitionMatrix(sample; name, param.scale).value
    elseif param isa ContinuousTransitionMatrix
        generator = ContinuousTransitionMatrix(sample; name, param.scale)
        for i in axes(sample, 1)
            isapprox(sample[i, i], generator.value[i, i]; atol = 1.0e-6) ||
                error("Multistart start for $(name) must have transition rates that sum to zero in row $(i).")
            for j in axes(sample, 2)
                i == j && continue
                sample[i, j] > 0 ||
                    error("Multistart start for $(name) must have strictly positive off-diagonal transition rates.")
            end
        end
        return generator.value
    elseif param isa RealDiagonalMatrix
        RealDiagonalMatrix(sample; name, param.scale)
    end
    return sample
end

function _sample_param(
        name::Symbol, value, dist, n::Int, sampling::Symbol, rng::AbstractRNG;
        repair_psd::Bool = false
    )
    # PSD parameter blocks must be symmetric positive-definite to be transformable at
    # all, so a sampled matrix is repaired rather than rejected: symmetrized, then
    # jittered until it factors. The repair is deliberate — a start that cannot be
    # transformed is not a usable start (#229).
    function _fix_matrix(v)
        if repair_psd && v isa AbstractMatrix && size(v, 1) == size(v, 2)
            v = 0.5 .* (v .+ transpose(v))
            for k in 0:6
                try
                    cholesky(Symmetric(v))
                    return v
                catch
                    v = v + (1.0e-6 * (10.0^k)) .* I(size(v, 1))
                end
            end
        end
        return v
    end

    if dist isa AbstractArray
        size(dist) == size(value) ||
            error("Multistart sampling for $(name): the distribution array has size $(size(dist)) but the parameter has size $(size(value)).")
        # `copy`, not `similar`: coordinates whose distribution is `nothing` keep the
        # model start value instead of holding uninitialized memory (#226).
        samples = [copy(value) for _ in 1:n]
        for idx in eachindex(dist)
            d = dist[idx]
            d === nothing && continue
            if sampling == :lhs
                lhs = _lhs_draws_univariate(d, n, rng)
                lhs === nothing && (lhs = [rand(rng, d) for _ in 1:n])
                for i in 1:n
                    samples[i][idx] = lhs[i]
                end
            else
                for i in 1:n
                    samples[i][idx] = rand(rng, d)
                end
            end
        end
        for i in 1:n
            samples[i] = _fix_matrix(samples[i])
        end
        return samples
    end

    if sampling == :lhs
        if value isa AbstractArray
            lhs = _lhs_draws_array(dist, n, rng, value)
            if lhs === nothing
                lhs = Vector{Any}(undef, n)
                for i in 1:n
                    s = rand(rng, dist)
                    if s isa Number
                        v = similar(value)
                        for idx in eachindex(v)
                            v[idx] = rand(rng, dist)
                        end
                        lhs[i] = _fix_matrix(v)
                    else
                        lhs[i] = _fix_matrix(s)
                    end
                end
            end
            return lhs
        else
            lhs = _lhs_draws_univariate(dist, n, rng)
            lhs === nothing && (lhs = [rand(rng, dist) for _ in 1:n])
            return lhs
        end
    end
    if value isa AbstractArray
        out = Vector{Any}(undef, n)
        for i in 1:n
            s = rand(rng, dist)
            if s isa Number
                v = similar(value)
                for idx in eachindex(v)
                    v[idx] = rand(rng, dist)
                end
                out[i] = _fix_matrix(v)
            else
                out[i] = _fix_matrix(s)
            end
        end
        return out
    end
    return [_fix_matrix(rand(rng, dist)) for _ in 1:n]
end

_bound_at(b, idx) = b isa Number ? b : b[idx]

function _mass_outside(d, lo, hi)
    below = isfinite(lo) ? cdf(d, lo) : 0.0
    above = isfinite(hi) ? ccdf(d, hi) : 0.0
    return below + above
end

function _truncate_to_bounds(name::Symbol, d, lo, hi)
    (d isa UnivariateDistribution && (isfinite(lo) || isfinite(hi))) || return d
    outside = _mass_outside(d, lo, hi)
    outside <= 1.0e-10 && return d
    outside >= 1.0 &&
        error(
        "Multistart sampling for $(name): the sampling distribution $(d) has no " *
            "probability mass inside the declared bounds [$(lo), $(hi)]. Pass a `dists` " *
            "entry that overlaps the bounds."
    )
    return truncated(
        d; lower = isfinite(lo) ? lo : nothing,
        upper = isfinite(hi) ? hi : nothing
    )
end

function _warn_bounded(
        warn::Bool, name::Symbol, source::AbstractString, lo, hi,
        marginalised::Bool
    )
    warn || return nothing
    extra = marginalised ?
        " Draws are taken from per-coordinate truncated marginals, so the joint correlation is dropped." :
        ""
    return @warn "Multistart: the $(source) sampling distribution for $(name) puts mass outside the declared bounds; draws are truncated to the bounds.$(extra)" parameter = name lower = lo upper = hi
end

# Keep draws inside the parameter's declared range (a :log coordinate must stay
# positive). A multivariate distribution degrades to per-coordinate truncated marginals
# only when its bounds actually bind; otherwise the joint distribution is kept.
function _bound_dist(name::Symbol, p, value, lo, hi, source::AbstractString, warn::Bool)
    if p isa AbstractArray
        size(p) == size(value) || return p  # Report the mismatch in _sample_param.
        out = [
            _truncate_to_bounds(name, p[j], _bound_at(lo, j), _bound_at(hi, j))
                for j in eachindex(p)
        ]
        any(j -> out[j] !== p[j], eachindex(p)) || return p
        _warn_bounded(warn, name, source, lo, hi, false)
        # keep the array shape: a matrix parameter needs a matrix of distributions
        return reshape(out, size(p))
    end
    if value isa Number
        out = _truncate_to_bounds(name, p, lo, hi)
        out === p || _warn_bounded(warn, name, source, lo, hi, false)
        return out
    end
    (value isa AbstractVector && (any(isfinite, lo) || any(isfinite, hi))) || return p
    p isa MultivariateDistribution && length(p) != length(value) && return p
    marg = [_laplace_marginal_mvnormal(p, j) for j in eachindex(value)]
    any(isnothing, marg) && return p
    out = [
        _truncate_to_bounds(name, marg[j], _bound_at(lo, j), _bound_at(hi, j))
            for j in eachindex(value)
    ]
    any(j -> out[j] !== marg[j], eachindex(out)) || return p
    _warn_bounded(warn, name, source, lo, hi, true)
    return out
end

# Parameters fixed by `constants` are not sampled (#426).
function _collect_param_dists(
        dm::DataModel, ms::Multistart; warn::Bool = true, constants::NamedTuple = NamedTuple()
    )
    fe = get_fixed(get_model(dm))
    priors = get_priors(fe)
    names = get_names(fe)
    for k in keys(ms.dists)
        k in names ||
            error("Multistart: dists key $(k) is not a fixed-effect name; fixed effects are $(join(names, ", ")).")
    end
    θ0_u = get_θ0_untransformed(fe)
    lower, upper = get_bounds_untransformed(fe)
    pairs = Pair{Symbol, Any}[]
    for name in names
        haskey(constants, name) && continue
        user = haskey(ms.dists, name)
        p = user ? getfield(ms.dists, name) :
            (hasproperty(priors, name) ? getfield(priors, name) : Priorless())
        p isa Priorless && continue
        source = user ? "supplied" : "prior-derived"
        user && getproperty(θ0_u, name) isa Number && !(p isa UnivariateDistribution) &&
            error("Multistart: dists entry $(name) is for a scalar parameter and must be a univariate Distribution; got $(typeof(p)).")
        push!(
            pairs,
            name => _bound_dist(
                name, p, getproperty(θ0_u, name), getproperty(lower, name),
                getproperty(upper, name), source, warn
            )
        )
    end
    return NamedTuple(pairs)
end

function _multistart_initials(
        dm::DataModel, ms::Multistart,
        rng::AbstractRNG = something(ms.rng, _default_rng());
        constants::NamedTuple = NamedTuple()
    )
    fe = get_fixed(get_model(dm))
    θ0_u = get_θ0_untransformed(fe)
    # Screening must score candidates with the values the fit will use (#426).
    if !isempty(constants)
        θ0_u = deepcopy(θ0_u)
        for (k, v) in Base.pairs(constants)
            setproperty!(θ0_u, k, v)
        end
    end
    dists = _collect_param_dists(dm, ms; constants = constants)
    bounds = get_bounds_untransformed(fe)
    lower = bounds[1]
    upper = bounds[2]

    n_req = ms.n_draws_requested
    n_used = ms.n_draws_used
    if n_used > n_req
        @warn "n_draws_used > n_draws_requested; increasing requested draws to match." n_draws_used = n_used n_draws_requested = n_req
        n_req = n_used
    end
    n_req = max(n_req, 1)   # always at least θ0_u itself

    n_sampled = n_req - 1   # θ0_u occupies slot 1
    samples_by_param = Dict{Symbol, Vector{Any}}()
    params = get_params(fe)
    for name in get_names(fe)
        haskey(dists, name) || continue
        dist = getfield(dists, name)
        value = getproperty(θ0_u, name)
        param = getproperty(params, name)
        samples = _sample_param(
            name, value, dist, n_sampled, ms.sampling, rng;
            repair_psd = param isa Union{RealPSDMatrix, RealLiePSDMatrix}
        )
        lb = getproperty(lower, name)
        ub = getproperty(upper, name)
        for i in eachindex(samples)
            samples[i] = _multistart_sample_value(name, samples[i], value, param, lb, ub)
        end
        samples_by_param[name] = samples
    end

    # Materialise ALL n_req starts
    all_starts = Vector{ComponentArray}(undef, n_req)
    all_starts[1] = θ0_u
    for i in 2:n_req
        θi = deepcopy(θ0_u)
        for (name, samples) in samples_by_param
            setproperty!(θi, name, samples[i - 1])
        end
        all_starts[i] = θi
    end
    return all_starts
end

# Prior-mean plug-in η of individual `i` as a ComponentArray: each RE at the population value
# of `predict(re_mode = :population)`. `means` holds the values already computed at this θ,
# one per RE and value of the constant covariates in its distribution: a flow needs a Monte
# Carlo mean. Crossed individuals need one entry per level, the same layout the likelihood
# path uses (#226).
function _prior_mean_eta(dm::DataModel, dists, i::Int, means::Dict)
    model = get_model(dm)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    re_syms = get_re_syms(get_random(model))
    const_names = get_covariates(model).constants
    const_cov = get_const_cov(get_individuals(dm)[i])
    pairs = Pair{Symbol, Any}[]
    for (ri, re) in enumerate(get_re_names(re_cache))
        dim = get_dims(re_cache)[ri]
        ref = get_is_scalar(re_cache)[ri] || dim == 1 ? 0.0 : zeros(dim)
        key = (re, [getproperty(const_cov, c) for c in intersect(getfield(re_syms, re), const_names)])
        v = get!(() -> _cv_prior_mean(re, getproperty(dists, re), ref), means, key)
        n = length(get_ind_level_ids(re_cache)[i][ri])
        rep = if n == 1
            v
        elseif v isa AbstractArray
            [copy(v) for _ in 1:n]
        else
            fill(v, n)
        end
        push!(pairs, re => rep)
    end
    return ComponentArray(NamedTuple(pairs))
end

function _build_mean_eta(dm::DataModel, θu::ComponentArray)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    (re_cache === nothing || isempty(get_re_names(re_cache))) && return ComponentArray()
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))
    n = length(get_individuals(dm))
    etas = Vector{ComponentArray}(undef, n)
    means = Dict{Any, Any}()
    for i in 1:n
        const_cov = get_const_cov(get_individuals(dm)[i])
        dists = dists_builder(θu, const_cov, model_funs, helpers)
        etas[i] = _prior_mean_eta(dm, dists, i, means)
    end
    return etas
end

# ½ log det of the Hessian of `f` (the negative joint log-density) at `x`, with the
# jitter retries of the Laplace fits; `NaN` when it does not factor.
function _ms_half_logdet(f, x::AbstractVector{Float64})
    H = ForwardDiff.hessian(f, x)
    all(isfinite, H) || return NaN
    Hs = Symmetric((H .+ transpose(H)) ./ 2)
    for k in 0:6
        jit = k == 0 ? 0.0 : 1.0e-6 * 10.0^(k - 1)
        F = cholesky(Hs + jit * I; check = false)
        issuccess(F) && return logdet(F) / 2
    end
    return NaN
end

# Compute per-individual EBEs by maximizing the joint log-density (obs ll + RE prior)
# for each candidate θu.  Returns (etas, score) where score is the Laplace approximation
# of the marginal log-likelihood at the EBEs (used as the screening score). Only valid under
# `_ebe_screen_per_individual`.
function _build_ebe_eta(dm::DataModel, θu::ComponentArray, ll_cache; maxiters::Int = 30)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    (re_cache === nothing || isempty(get_re_names(re_cache))) &&
        return (ComponentArray(), 0.0)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    re_logpdf_fn = get_re_logpdf(get_random(get_model(dm)))
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))
    re_names = get_re_names(re_cache)
    re_names_tuple = Tuple(re_names)
    optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0))
    n = length(get_individuals(dm))
    etas = Vector{ComponentArray}(undef, n)
    means = Dict{Any, Any}()
    joint_score = 0.0
    for i in 1:n
        const_cov = get_const_cov(get_individuals(dm)[i])
        dists = dists_builder(θu, const_cov, model_funs, helpers)
        # Prior mean as the inner-optimization starting point.
        η0_i = _prior_mean_eta(dm, dists, i, means)
        axs = getaxes(η0_i)
        η0_flat = Vector(η0_i)
        # Weight 0 is removal: no EBE solve, no score term.
        if isempty(η0_flat) || iszero(_ind_weight(dm, i))
            etas[i] = η0_i
            continue
        end
        # Closure: negative joint log-density to minimize
        neg_logf = let dm = dm, i = i, θu = θu, ll_cache = ll_cache, axs = axs,
                dists = dists, re_logpdf_fn = re_logpdf_fn, re_names = re_names,
                re_names_tuple = re_names_tuple

            (η_flat, _) -> begin
                η_i = ComponentArray(η_flat, axs)
                ll = _loglikelihood_individual(dm, i, θu, η_i, ll_cache)
                !isfinite(ll) && return eltype(η_flat)(Inf)
                re_v = NamedTuple{re_names_tuple}(
                    Tuple([getproperty(η_i, re) for re in re_names])
                )
                lp = re_logpdf_fn(dists, re_v)
                !isfinite(lp) && return eltype(η_flat)(Inf)
                return -(ll + lp)
            end
        end
        try
            prob = OptimizationProblem(
                OptimizationFunction(
                    neg_logf, Optimization.AutoForwardDiff();
                    hess_prototype = _hess_prototype(optimizer)
                ),
                η0_flat
            )
            sol = solve(prob, optimizer; maxiters = maxiters)
            etas[i] = ComponentArray(sol.u, axs)
            f_sol = sol.objective  # = -(joint log-density at EBE)
            # Laplace correction (#531): without it the score grows without bound as a
            # random-effect scale goes to 0 and the screen keeps the worst candidates.
            half_logdet = isfinite(f_sol) ? _ms_half_logdet(η -> neg_logf(η, nothing), sol.u) : NaN
            joint_score += isfinite(half_logdet) ?
                _ind_weight(dm, i) * (-f_sol + length(sol.u) / 2 * log(2π) - half_logdet) : -Inf
        catch err
            err isa InterruptException && rethrow()
            # A failed EBE must not score better than a valid (negative) joint density,
            # and a partial sum must not be compared against complete ones (#226).
            etas[i] = η0_i
            joint_score = -Inf
        end
        !isfinite(joint_score) && break
    end
    return etas, joint_score
end

# True when any individual spans more than one level of some grouping column.
function _has_crossed_individuals(dm::DataModel)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    re_cache === nothing && return false
    return any(ids -> any(x -> length(x) > 1, ids), get_ind_level_ids(re_cache))
end

# The per-individual score of `_build_ebe_eta` is the Laplace marginal only when no two
# individuals share a level and no random effect is simplex-valued or can have a support
# edge (`_edge_possible` covers both) (#550).
_ebe_screen_per_individual(dm::DataModel) =
    all(b -> length(b) == 1, get_batches(dm)) && !_edge_possible(dm)

# `:ebe` score of every other design: the batch-level Laplace marginal, with the inner solve
# of the `Laplace` fit capped at `maxiters`. Invalid candidates are expected here and score
# -Inf, so the per-batch warnings are dropped.
function _ebe_screen_batch_score(
        dm::DataModel, θu::ComponentArray, ode_args::Tuple, ode_kwargs::NamedTuple, maxiters::Int
    )
    ebe = EBEOptions(;
        optimizer = NewtonInner(; maxiters = maxiters, x_abstol = 1.0e-8),
        optim_kwargs = (; maxiters = maxiters)
    )
    return try
        with_logger(NullLogger()) do
            Float64(
                laplace_marginal(
                    dm, θu; ebe_options = ebe, ode_args = ode_args, ode_kwargs = ode_kwargs,
                    serialization = EnsembleSerial()
                )
            )
        end
    catch err
        err isa InterruptException && rethrow()
        -Inf
    end
end

function _multistart_screen(
        dm::DataModel,
        candidates::Vector{ComponentArray},
        n_used::Int,
        ode_args::Tuple,
        ode_kwargs::NamedTuple,
        serialization::SciMLBase.EnsembleAlgorithm,
        screening::Symbol,
        ebe_maxiters::Int;
        progress::Bool = true
    )
    # The EBE screen optimizes one η per individual, which cannot represent an
    # individual that spans several levels of a grouping column; fall back to the
    # prior-mean screen there instead of scoring a different model (#226).
    # Without random effects the EBE score has no observation term; the prior-mean
    # screen is the observation log-likelihood, which is what :ebe means there.
    screening == :ebe && !_has_random_effects(dm) && (screening = :prior_mean)
    if screening == :ebe && _has_crossed_individuals(dm)
        @warn "Multistart: screening=:ebe does not support crossed random-effect designs (an individual spans several levels); using prior-mean screening instead."
        screening = :prior_mean
    end
    # EBE inner optimization is serial per individual; use EnsembleSerial for that path.
    cache_serialization = screening == :ebe ? EnsembleSerial() : serialization
    cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = cache_serialization, force_saveat = true
    )
    per_individual = screening == :ebe && _ebe_screen_per_individual(dm)
    scores = Vector{Float64}(undef, length(candidates))
    screen_p = progress ?
        Progress(
            length(candidates); desc = "Multistart screening: ", showspeed = true
        ) : nothing
    for (i, θu) in enumerate(candidates)
        if screening == :ebe
            joint_score = per_individual ?
                last(_build_ebe_eta(dm, θu, cache; maxiters = ebe_maxiters)) :
                _ebe_screen_batch_score(dm, θu, ode_args, ode_kwargs, ebe_maxiters)
            scores[i] = isfinite(joint_score) ? -joint_score : Inf
        else
            η0 = _build_mean_eta(dm, θu)
            ll = loglikelihood(dm, θu, η0; cache = cache, serialization = serialization)
            scores[i] = isfinite(ll) ? -ll : Inf
        end
        progress && next!(screen_p)
    end
    idxs = partialsortperm(scores, 1:min(n_used, length(candidates)))
    # Return selected candidates and their scores (sign-flipped back from minimization scores)
    selected_scores = [-scores[j] for j in idxs]
    return candidates[idxs], selected_scores
end

# SAEM/MCEM store the maximized Q and VI the final ELBO; ranking is lower-is-better.
_multistart_sign(_) = 1
_multistart_sign(::Union{_SAEMLike, _MCEMLike, VI}) = -1

# The approximate value of SAEM/MCEM runs is the Laplace marginal at their estimate instead (#531). So it is for
# VEM runs: where the quadrature of a run fails, its objective is far too low. Not BayesVEM: its bound
# includes the priors.
_multistart_rank_by_laplace(_) = false
_multistart_rank_by_laplace(::Union{_SAEMLike, _MCEMLike, HMMEM, VEM}) = true
_multistart_rank_by_laplace(m::MiniBatch) = _multistart_rank_by_laplace(m.method)

# These runs are compared by the marginal log-likelihood itself (`_marginal_race!`): of many runs, the one with the best
# approximate value is often one whose approximation error is large.
_multistart_rank_by_marginal(m) = _multistart_rank_by_laplace(m) || _base_method(m) isa Union{Laplace, FOCEI}

# Scores (lower is better) of the runs after the comparison, and the marginal log-likelihood of the best one with its standard
# error; `nothing` when all runs end at the same estimate, where nothing is evaluated. Runs without a finite value get Inf.
@once function _multistart_marginal_scores(dm::DataModel, results, own, serialization)
    xs = [collect(Float64, get_params(r; scale = :transformed)) for r in results]
    first_of = collect(eachindex(results))   # runs at the same estimate share one evaluation
    ids = Int[]
    # Laplace and FOCEI report a value more than 1e6 above any other when the objective cannot be computed at the estimate.
    limit = minimum(filter(isfinite, own)) + 1.0e6
    for i in eachindex(results)
        own[i] < limit || continue
        j = findfirst(j -> abs(own[j] - own[i]) <= 1.0e-2 && maximum(abs, xs[j] .- xs[i]; init = 0.0) <= 1.0e-2, ids)
        j === nothing ? push!(ids, i) : (first_of[i] = ids[j])
    end
    length(ids) > 1 || return nothing
    ode_args, ode_kwargs = _fit_ode_settings(results[first(ids)], nothing, nothing)
    caches = build_ll_cache(dm; ode_args, ode_kwargs, serialization, force_saveat = true)
    cands, kept = Any[], Int[]
    for i in ids
        c, err = try
            _marginal_is(dm, results[i]; ll_cache = caches, volume = _auto_log_volume(results[i])), nothing
        catch err
            err isa InterruptException && rethrow()
            nothing, err
        end
        if c === nothing || !isfinite(_marginal_value(c))
            @warn "Multistart: the marginal log-likelihood of run $(i) is not finite or failed; the run is ranked last." exception = err
        else
            push!(cands, c)
            push!(kept, i)
        end
    end
    isempty(cands) && return nothing
    best, lls, open = _marginal_race!(map(identity, cands), -own[kept])
    isempty(open) || @warn "Multistart: the sampled marginal log-likelihoods are too rough to tell whether run $(join(kept[open], ", ")) or the returned run $(kept[best]) is better."
    ll = Dict(zip(kept, lls))
    return [-get(ll, first_of[i], -Inf) for i in eachindex(results)],
        kept[best], _marginal_value(cands[best]), _marginal_se(cands[best])
end

# SAEMMAP/MCEMMAP runs maximize the marginal plus the log-prior, so the prior joins the score.
function _multistart_laplace_score(dm::DataModel, res)
    ll, err = _multistart_laplace_ll(dm, res)
    notes = get_notes(res)
    return hasproperty(notes, :log_prior) ? (ll + notes.log_prior, err) : (ll, err)
end

# Some random-effect density is finite at a support edge at θ, so modes can lie on it.
_multistart_has_edges(dm::DataModel, θ, infos, cache) = _edge_possible(dm) && any(infos) do info
    _edge_bounds(dm, info, _safe_theta_ctx(dm, info, θ, cache); pin = true) !== nothing
end

# EB modes of the Laplace objective at a SAEM/MCEM/VEM estimate, solved from the stored modes
# `bstars`. Those ignore `likelihood_weights` (#434), are not held on support edges (#550), and
# for log-normal effects they are the modes in b, not in log b.
function _multistart_laplace_modes(dm::DataModel, θ, bstars, infos, constants_re, ll_cache)
    ebe_cache = _init_laplace_eval_cache(length(infos), eltype(θ))
    ebe_cache.edge = _edge_possible(dm)
    cinfos = _chart_batch_infos(dm, infos; logs = true)
    for bi in eachindex(infos)
        _laplace_store_bstar!(ebe_cache, bi, _chart_from_natural(cinfos[bi], bstars[bi]))
    end
    return first(
        _compute_bstars(
            dm, θ, constants_re, ll_cache, EBEOptions(), _default_rng(); ebe_cache = ebe_cache, logs = true
        )
    )
end

# Approximate value of a SAEM/MCEM/VEM run: the Laplace marginal log-likelihood at its estimate minus
# `penalty` and `extra_objective`, the negated objective of a Laplace fit;
# `(value, nothing)` or `(NaN, error)`. `_multistart_marginal_scores` then compares the runs.
function _multistart_laplace_ll(dm::DataModel, res::FitResult)
    return try
        bstars, infos, θu, cc, ll_cache, constants_re = _resolve_bstars_for_re(dm, res, NamedTuple())
        θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
        cache = _dev_ll_cache(dm, ll_cache)
        if get_likelihood_weights(dm) !== nothing || _has_log_chart(dm) ||
                _multistart_has_edges(dm, θ_re, infos, cache)
            bstars = _multistart_laplace_modes(dm, θ_re, bstars, infos, constants_re, ll_cache)
        end
        _dev_laplace_kink_warn("Multistart (ranking by the Laplace marginal)", dm, infos, θ_re, bstars, cc, cache)
        total = 0.0
        for bi in eachindex(infos)
            w = _batch_weight(dm, get_inds(infos[bi]))
            iszero(w) && continue
            total += w * _laplace_marginal_batch(
                dm, θ_re, infos[bi],
                _dev_edge_mode(:laplace_marginal, dm, infos[bi], θ_re, bstars[bi], cache);
                const_cache = cc, cache = cache
            )
            isfinite(total) || break
        end
        total -= _penalty_value(θu, _fit_kw(res, :penalty, NamedTuple()))
        extra = _fit_kw(res, :extra_objective, nothing)
        extra === nothing || (total -= extra(θu))
        total -= _auto_log_volume(res)
        (Float64(total), nothing)
    catch err
        err isa InterruptException && rethrow()
        (NaN, err)
    end
end

# Runs are ranked by their own objective. A non-finite objective means the run failed;
# it used to fall back to -loglikelihood, which drops priors/penalties and could rank a
# degenerate MAP or penalized fit ahead of a valid one (#229).
function _multistart_score(res::FitResult)
    obj = try
        get_objective(res)
    catch err
        err isa InterruptException && rethrow()
        NaN
    end
    return isfinite(obj) ? _multistart_sign(get_method(res)) * obj + _auto_log_volume(res) : Inf
end

"""
    get_multistart_results(res::MultistartFitResult) -> Vector{FitResult}

Return the `FitResult` objects for all successful multistart runs.
"""
get_multistart_results(res::MultistartFitResult) = res.results_ok

"""
    get_multistart_errors(res::MultistartFitResult) -> Vector

Return the error objects thrown by failed multistart runs.
"""
get_multistart_errors(res::MultistartFitResult) = res.errors_err

"""
    get_multistart_starts(res::MultistartFitResult) -> Vector

Return the starting parameter vectors (on the untransformed scale) for all
successful multistart runs.
"""
get_multistart_starts(res::MultistartFitResult) = res.starts_ok

"""
    get_multistart_failed_results(res::MultistartFitResult) -> Vector

Return one `nothing` per failed multistart run (no partial result is kept), aligned with
[`get_multistart_failed_starts`](@ref) and [`get_multistart_errors`](@ref).
"""
get_multistart_failed_results(res::MultistartFitResult) = res.results_err

"""
    get_multistart_failed_starts(res::MultistartFitResult) -> Vector

Return the starting parameter vectors for all failed multistart runs.
"""
get_multistart_failed_starts(res::MultistartFitResult) = res.starts_err

"""
    get_multistart_best_index(res::MultistartFitResult) -> Int

Return the index (into `get_multistart_results`) of the best run: the lowest objective
value, the highest for VI, whose objective is maximized, and for Laplace, FOCEI, SAEM, MCEM and VEM
the highest marginal log-likelihood at the estimate, minus `penalty` and
`extra_objective` (see [`Multistart`](@ref)).
"""
get_multistart_best_index(res::MultistartFitResult) = res.best_idx

"""
    get_multistart_best(res::MultistartFitResult) -> FitResult

Return the `FitResult` of the best successful multistart run (see
[`get_multistart_best_index`](@ref)).
"""
get_multistart_best(res::MultistartFitResult) = res.results_ok[res.best_idx]

function fit_model(ms::Multistart, dm::DataModel, method::FittingMethod, args...; kwargs...)
    kw_nt = _normalize_fit_options(NamedTuple(kwargs))
    # An explicit start is kept as candidate 1 (it bypasses screening) rather than
    # discarded, so a deterministic start can be compared against sampled ones (#226).
    theta_0_user = get(kw_nt, :theta_0_untransformed, nothing)
    if theta_0_user !== nothing
        # A NamedTuple start must share the sampled starts' ComponentArray layout (#399).
        theta_0_user = _coerce_theta_0(dm, theta_0_user)
        kw_nt = Base.structdiff(kw_nt, (theta_0_untransformed = nothing,))
    end

    progress = ms.progress
    ode_args = get(kw_nt, :ode_args, ())
    ode_kwargs_inner = get(kw_nt, :ode_kwargs, NamedTuple())
    serialization = get(kw_nt, :serialization, EnsembleThreads())

    isempty(_auto_penalty_names(get(kw_nt, :penalty, NamedTuple()), :cv)) ||
        throw(ArgumentError("Multistart: with penalty = :cv every run would choose its own penalty. Fit once with :cv and pass NoLimits.get_fit_kwargs(res).penalty."))
    auto = _auto_penalty_names(get(kw_nt, :penalty, NamedTuple()))
    _check_auto_penalty(dm, auto)
    _validate_fit_overrides(
        dm, isempty(auto) ? kw_nt : merge(kw_nt, (; penalty = Base.structdiff(kw_nt.penalty, NamedTuple{auto})))
    )
    _warn_unpenalized_ranking(dm, method, kw_nt)
    _check_serialization(serialization)
    # Checked before any start runs, not as "All N multistart runs failed" (#465).
    _check_fit_kwargs(
        dm, method, args,
        Base.structdiff(kw_nt, NamedTuple{(:store_data_model, :pooled_init, :fit_options_pooled_init, :precision, :float32_polish)})
    )
    _check_enzyme_param_times(dm, _base_method(method))
    constants = get(kw_nt, :constants, NamedTuple())
    _hint_reverse_mode(dm, method, constants)
    ms_rng = something(ms.rng, _default_rng())
    all_starts = _multistart_initials(dm, ms, ms_rng; constants = constants)
    n_req = length(all_starts)
    n_used = min(ms.n_draws_used, n_req)
    varied = collect(keys(_collect_param_dists(dm, ms; warn = false, constants = constants)))
    varied_str = isempty(varied) ? "none" : join(string.(varied), ", ")
    isempty(varied) && n_req > 1 &&
        @warn "Multistart: no parameter has a sampling distribution (dists or prior), so all $(n_req) candidates equal the initial values."

    if n_req > n_used
        starts, screen_scores = _multistart_screen(
            dm, all_starts, n_used, ode_args,
            ode_kwargs_inner, serialization,
            ms.screening, ms.ebe_maxiters;
            progress = progress
        )
        finite_scores = filter(isfinite, screen_scores)
        if isempty(finite_scores)
            if ms.screening == :ebe
                @info "Multistart" candidates = n_req selected = n_used varying = varied_str screening = ms.screening best_screening_laplace_ll = "all -Inf"
            else
                @info "Multistart" candidates = n_req selected = n_used varying = varied_str screening = ms.screening best_screening_ll = "all -Inf"
            end
        elseif ms.screening == :ebe
            @info "Multistart" candidates = n_req selected = n_used varying = varied_str screening = ms.screening best_screening_laplace_ll = maximum(finite_scores) worst_screening_laplace_ll = minimum(finite_scores)
        else
            @info "Multistart" candidates = n_req selected = n_used varying = varied_str screening = ms.screening best_screening_ll = maximum(finite_scores) worst_screening_ll = minimum(finite_scores)
        end
    else
        starts = all_starts
        @info "Multistart" candidates = n_req selected = n_used varying = varied_str
    end
    if theta_0_user !== nothing
        # Sampled starts are bounds- and finiteness-checked in `_multistart_initials`;
        # the explicit one goes through the same gate rather than a second path (#229).
        bounds = get_bounds_untransformed(get_fixed(get_model(dm)))
        for name in get_names(get_fixed(get_model(dm)))
            hasproperty(theta_0_user, name) || continue
            _check_bounds(
                name, getproperty(theta_0_user, name),
                getproperty(bounds[1], name), getproperty(bounds[2], name)
            )
        end
        starts = vcat([theta_0_user], starts)
        @info "Multistart: explicit theta_0_untransformed kept as start 1."
    end
    n_starts = length(starts)
    results = Vector{Union{FitResult, Nothing}}(undef, n_starts)
    errors = Vector{Any}(undef, n_starts)
    by_laplace = _multistart_rank_by_laplace(method)
    laplace_lls = Vector{Tuple{Float64, Any}}(undef, n_starts)
    # Every start gets its own forked rng: a shared rng object would be raced by the
    # threaded starts (mini-batch draws call `randperm!` on it).
    seed_rng = get(kw_nt, :rng, ms_rng)
    rngs = [Random.Xoshiro(rand(seed_rng, UInt)) for _ in 1:n_starts]
    fit_p = progress ?
        Progress(n_starts; desc = "Multistart fitting:  ", showspeed = true) : nothing

    # An interrupt inside a start stops the run; under threads the other running starts finish.
    interrupted = Threads.Atomic{Bool}(false)
    function run_one(i)
        interrupted[] && return nothing
        try
            local_kwargs = merge(kw_nt, (rng = rngs[i],))
            results[i] = fit_model(
                dm, method, args...; theta_0_untransformed = starts[i], _ad_hint = false, local_kwargs...
            )
            by_laplace && (laplace_lls[i] = _multistart_laplace_score(dm, results[i]))
            # The solution's `cache` holds the objective with the likelihood and EB caches.
            r = results[i].result
            r isa StandardOptimizationResult &&
                (results[i] = _with_fields(results[i], (; result = _with_result(r; solution = _strip_solution(r.solution)))))
        catch err
            if err isa InterruptException
                interrupted[] = true
                return nothing
            end
            errors[i] = err
            results[i] = nothing
        end
        return progress && next!(fit_p)
    end

    if ms.serialization isa EnsembleThreads
        _greedy_foreach((i, _) -> run_one(i), n_starts, Threads.nthreads())
    else
        for i in 1:n_starts
            run_one(i)
        end
    end
    interrupted[] && throw(InterruptException())

    results_ok = FitResult[]
    results_err = Any[]
    starts_ok = ComponentArray[]
    starts_err = ComponentArray[]
    errors_err = Any[]
    scores_ok = Float64[]
    lap_failed = Int[]
    lap_errors = Any[]
    for i in 1:n_starts
        res = results[i]
        if res === nothing
            push!(starts_err, starts[i])
            push!(results_err, nothing)
            push!(errors_err, errors[i])
        else
            push!(results_ok, res)
            push!(starts_ok, starts[i])
            if by_laplace
                ll, lerr = laplace_lls[i]
                isfinite(ll) || (push!(lap_failed, length(results_ok)); push!(lap_errors, lerr))
                push!(scores_ok, isfinite(ll) ? -ll : Inf)
            else
                push!(scores_ok, _multistart_score(res))
            end
        end
    end
    if isempty(results_ok)
        msgs = unique(first(sprint(showerror, e), 300) for e in errors_err)
        error("All $(n_starts) multistart runs failed. Distinct errors:\n" * join(msgs, "\n"))
    end
    isempty(errors_err) ||
        @warn "Multistart: $(length(errors_err)) of $(n_starts) starts threw an error; see get_multistart_errors."
    if !isempty(lap_failed)
        msgs = unique(lerr === nothing ? "not finite" : first(sprint(showerror, lerr), 300) for lerr in lap_errors)
        @warn "Multistart: the Laplace marginal log-likelihood used to rank SAEM/MCEM/VEM runs could not be evaluated for $(length(lap_failed)) of $(length(results_ok)) successful runs (indices $(lap_failed) of get_multistart_results); they are ranked last. Reasons:\n" * join(msgs, "\n")
    end
    all(!isfinite, scores_ok) && !by_laplace &&
        @warn "Multistart: no start reached a finite objective; the returned best run is not an estimate."
    # not with known correlations (the sampler treats the levels of a random effect as independent), and not with a
    # simplex-valued random effect: its draws can miss the posterior without a sign (`_marginal_is`)
    if _multistart_rank_by_marginal(method) && _re_corr(dm) === nothing && !_has_simplex_re(dm) && count(isfinite, scores_ok) > 1
        ranked = _multistart_marginal_scores(dm, results_ok, scores_ok, ms.serialization)
        if ranked !== nothing
            own_best = findmin(scores_ok)[2]
            own_scores = scores_ok
            scores_ok, best, ll, se = ranked
            gain = scores_ok[own_best] - scores_ok[best]
            gain > 1 && @warn "Multistart: the approximate likelihood ranks run $(own_best) first, but the marginal log-likelihood of run $(best) is $(round(gain; digits = 1)) higher; run $(best) is returned."
            bias = -own_scores[best] - ll
            _base_method(method) isa Union{Laplace, FOCEI} && abs(bias) > max(1, 3 * se) &&
                @warn "Multistart: the objective of the returned run is a log-likelihood $(round(abs(bias); digits = 1)) $(bias > 0 ? "above" : "below") the marginal log-likelihood (standard error $(round(se; sigdigits = 2))); compare models with get_marginal_likelihood, not with the objective."
        end
    end
    best_idx = findmin(scores_ok)[2]
    return MultistartFitResult(
        method, results_ok, results_err, starts_ok,
        starts_err, errors_err, best_idx, scores_ok
    )
end

# Post-processing on a multistart result acts on the best run (#295). One list instead of
# per-function forwarders, so the accessor surface cannot drift out of sync again.
# `get_method` and the `get_multistart_*` accessors are deliberately not in it.
const MULTISTART_FORWARDED_FUNCTIONS = (
    :get_summary, :get_diagnostics, :get_result, :get_objective, :get_converged,
    :get_data_model, :get_params, :get_chain, :get_iterations, :get_raw, :get_notes,
    :get_observed, :get_sampler, :get_n_samples, :get_random_effects,
    :get_laplace_random_effects, :get_loglikelihood, :get_loglikelihood_quadrature,
    :get_fit_args, :get_fit_kwargs, :get_closed_form_mstep_used,
    :get_variational_posterior, :get_vi_state, :get_vi_trace, :get_residuals,
    :get_variational_distributions,
    :summarize, :compute_uq, :compute_shrinkage, :complete_data_loglikelihood,
    :predict, :reestimate_ebes, :sample_random_effects, :sample_posterior,
    :identifiability_report, :complete_data_loglikelihood_per_individual,
    :get_random_effect_distribution, :get_re_covariate_usage,
)

for f in MULTISTART_FORWARDED_FUNCTIONS
    @eval function $f(res::MultistartFitResult, args...; kwargs...)
        return $f(get_multistart_best(res), args...; kwargs...)
    end
end

get_method(res::MultistartFitResult) = res.method

# Forms that take the DataModel first and the fit second.
for f in (
        :complete_data_loglikelihood, :get_loglikelihood_quadrature, :get_random_effects,
        :get_loglikelihood, :get_laplace_random_effects, :sample_random_effects,
        :reestimate_ebes, :complete_data_loglikelihood_per_individual,
        :get_variational_distributions,
    )
    @eval function $f(dm::DataModel, res::MultistartFitResult, args...; kwargs...)
        return $f(dm, get_multistart_best(res), args...; kwargs...)
    end
end

_ms_best(res::FitResult) = res
_ms_best(res::MultistartFitResult) = get_multistart_best(res)
function compare_parameters(
        f1::Union{FitResult, MultistartFitResult},
        frest::Union{FitResult, MultistartFitResult}...; kwargs...
    )
    return compare_parameters(_ms_best(f1), map(_ms_best, frest)...; kwargs...)
end

function Base.show(io::IO, res::MultistartFitResult)
    best = _nl_fmt_compact_value(get_objective(get_multistart_best(res)))
    return print(
        io, "MultistartFitResult(method=$(_nl_method_name(res.method)), runs_ok=$(length(res.results_ok)), ",
        "runs_failed=$(length(res.errors_err)), best_index=$(res.best_idx), best_objective=$(best))"
    )
end
