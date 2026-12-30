# Turing-free core of the sampling estimators. `MCMC`/`VI` and their result types are
# referenced all over the package (uq, serialization, cv, plotting, summaries), so they
# live here; everything that actually talks to Turing/DynamicPPL/AdvancedVI lives in
# NoLimitsTuringExt and is reached through the `_require_ext` gates at the bottom.

import MCMCChains
using SciMLBase
using ComponentArrays
using Distributions
using Bijectors
using Random

export MCMC
export MCMCResult
export VI
export VIResult

function _warn_if_scaled_params(fe::FixedEffects; method_name::AbstractString = "MCMC")
    specs = get_transforms(fe).forward.specs
    ignored = Symbol[]
    for spec in specs
        if spec.kind != :identity
            push!(ignored, spec.name)
        end
    end
    isempty(ignored) ||
        @debug "$(method_name) uses priors on the natural scale; parameter scale settings are ignored during sampling." ignored_parameters = ignored
    # Draws outside a scale's domain have no transformed value (#422).
    priors = get_priors(fe)
    for spec in specs
        k = spec.kind
        (k === :log || _is_logit_scale(k)) || continue
        pr = haskey(priors, spec.name) ? getfield(priors, spec.name) : nothing
        pr isa UnivariateDistribution || continue
        a, b = k === :log ? (0.0, Inf) : _logit_domain(k)
        (minimum(pr) < a || maximum(pr) > b) &&
            @warn "$(method_name): the prior of $(spec.name) has support [$(minimum(pr)), $(maximum(pr))] beyond the domain ($(a), $(b)) of its scale $(repr(k)). Sampling ignores the scale, so draws can leave the domain; use a prior restricted to it, e.g. truncated(prior, $(a), $(b))."
    end
    # Sampling draws from the prior unrestricted, so declared bounds are not enforced.
    lo_all, hi_all = get_bounds_untransformed(fe)
    for spec in specs
        k = spec.kind
        (k === :identity || k === :log || k === :elementwise) || continue
        name = spec.name
        (haskey(priors, name) && hasproperty(lo_all, name)) || continue
        pr = getfield(priors, name)
        pr isa Priorless && continue
        lo, hi = getproperty(lo_all, name), getproperty(hi_all, name)
        (lo isa Union{Real, AbstractVector{<:Real}}) || continue
        (any(isfinite, lo) || any(isfinite, hi)) || continue
        _prior_exceeds_bounds(pr, lo, hi) &&
            @warn "$(method_name) ignores the declared bounds of $(name) (lower = $(lo), upper = $(hi)): sampling uses its prior, whose support extends beyond them. Use a prior restricted to the bounds, e.g. truncated(prior, lower, upper)."
    end
    # Bounds on eigenvalues and SDs exist only on the transformed scale.
    lo_t, hi_t = get_bounds_transformed(fe)
    for spec in specs
        name = spec.name
        (spec.kind in (:lie, :partial_correlation) && haskey(priors, name)) || continue
        getfield(priors, name) isa Priorless && continue
        (any(isfinite, getproperty(lo_t, name)) || any(isfinite, getproperty(hi_t, name))) &&
            @warn "$(method_name) ignores $(spec.kind === :lie ? "eigenvalue_lower and eigenvalue_upper" : "sd_lower and sd_upper") of $(name): sampling uses its prior, so draws and the posterior mean can have $(spec.kind === :lie ? "eigenvalues" : "SDs") outside these bounds. Choose a prior with little mass outside them, or use a method that enforces them, e.g. MAP, Laplace or FOCEI."
    end
    return nothing
end

_prior_exceeds_bounds(pr::UnivariateDistribution, lo::Real, hi::Real) =
    minimum(pr) < lo || maximum(pr) > hi
function _prior_exceeds_bounds(
        pr::AbstractVector{<:Distribution}, lo::AbstractVector, hi::AbstractVector
    )
    return any(map(_prior_exceeds_bounds, pr, lo, hi))
end
function _prior_exceeds_bounds(pr::MultivariateDistribution, lo, hi)
    a, b = try
        minimum(pr), maximum(pr)
    catch err
        err isa MethodError || rethrow()
        return true     # Distributions.jl knows no extrema (e.g. MvTDist): assume an unbounded support
    end
    return any(a .< lo) || any(b .> hi)
end
# a matrix prior belongs to a RealDiagonalMatrix here, whose entries are positive (`_RestrictedPrior`)
_prior_exceeds_bounds(::Union{MvLogNormal, MatrixDistribution}, lo, hi) = any(>(0), lo) || any(isfinite, hi)

# The `:parameters` section as an iterations x parameters x chains array, with columns
# named by `_chain_param_names`. `Array(chain)` would append the chains row-wise, and the
# section order of `names(chain, :parameters)` need not match the column order.
# `concretize` drops the `Missing` of the stored eltype, as `Array(chain)` does.
_chain_param_names(chain) = MCMCChains.names(MCMCChains.Chains(chain, :parameters))
_chain_array3(chain) = MCMCChains.concretize(Array(MCMCChains.Chains(chain, :parameters).value.data))

"""
    MCMC(; sampler, turing_kwargs, adtype, progress) <: FittingMethod

Bayesian sampling for models with or without random effects.
All free fixed effects and random effects must have prior distributions.

# Keyword Arguments
- `sampler`: Turing-compatible sampler, or `:bayesvem`. `nothing` (the default) is Turing's
  `NUTS(0.75)`. `:bayesvem` samples a model with random effects by NUTS in the coordinates of a
  [`BayesVEM`](@ref) fit; the MCMC page of the documentation lists the models and options for which
  it raises an `ArgumentError`.
- `turing_kwargs::NamedTuple = NamedTuple()`: `n_samples` (draws kept per chain), `n_adapt`
  (warm-up iterations) and `n_chains` (alias `nchains`; default 1, or 4 with `sampler = :bayesvem`).
  Everything else is forwarded to `Turing.sample`, with `parallel` (default `MCMCSerial()`, e.g.
  `MCMCThreads()`) as the ensemble algorithm of its chains.
- `adtype`: automatic-differentiation backend of the default `NUTS(0.75)`. `nothing` (the default) keeps Turing's `AutoForwardDiff()`. A gradient-based `sampler` carries its own
  backend; a different `adtype` raises an error.
- `progress::Bool = false`: whether to display a progress bar during sampling.
"""
struct MCMC{S, K, A, P} <: FittingMethod
    sampler::S
    turing_kwargs::K
    adtype::A
    progress::P
end

# `n_samples`/`n_adapt` are forwarded verbatim to the sampler, where a non-positive
# value either errors late or silently produces an empty chain (#229).
function _check_turing_kwargs(what::AbstractString, turing_kwargs)
    turing_kwargs isa NamedTuple || return nothing
    if haskey(turing_kwargs, :n_samples)
        n = turing_kwargs.n_samples
        (n isa Integer && n >= 1) ||
            error("$what: turing_kwargs.n_samples must be an integer ≥ 1. Got: $(repr(n))")
    end
    if haskey(turing_kwargs, :n_adapt)
        n = turing_kwargs.n_adapt
        (n isa Integer && n >= 0) ||
            error("$what: turing_kwargs.n_adapt must be an integer ≥ 0. Got: $(repr(n))")
    end
    for k in (:n_chains, :nchains)
        haskey(turing_kwargs, k) || continue
        n = turing_kwargs[k]
        (n isa Integer && n >= 1) ||
            error("$what: turing_kwargs.$k must be an integer ≥ 1. Got: $(repr(n))")
    end
    return nothing
end

function _edit_distance(a::AbstractString, b::AbstractString)
    a, b = collect(a), collect(b)
    d = collect(0:length(b))
    for i in eachindex(a)
        prev, d[1] = d[1], i
        for j in eachindex(b)
            prev, d[j + 1] = d[j + 1], min(d[j + 1] + 1, d[j] + 1, prev + (a[i] != b[j]))
        end
    end
    return d[end]
end

# Unknown keys are forwarded to Turing, whose kwargs... swallow them; flag likely typos (#495).
function _warn_turing_kwargs_typos(what::AbstractString, turing_kwargs, targets, accepted = ())
    turing_kwargs isa NamedTuple || return nothing
    for k in keys(turing_kwargs)
        (k in targets || k in accepted) && continue
        for t in targets
            _edit_distance(string(k), string(t)) <= 2 || continue
            @warn "$what: turing_kwargs key $(k) is not recognised and is passed on unused; did you mean $(t)?"
            break
        end
    end
    return nothing
end

function MCMC(;
        sampler = nothing,
        turing_kwargs = NamedTuple(),
        adtype = nothing,
        progress = false
    )
    sampler isa AbstractString && (sampler = Symbol(sampler))
    sampler isa Symbol && sampler !== :bayesvem &&
        throw(ArgumentError("MCMC: sampler must be a Turing sampler, :bayesvem or nothing (Turing's NUTS(0.75)); got $(repr(sampler))."))
    turing_kwargs = _as_namedtuple(turing_kwargs)
    _check_turing_kwargs("MCMC", turing_kwargs)
    _warn_turing_kwargs_typos(
        "MCMC", turing_kwargs, (:n_samples, :n_adapt, :n_chains, :progress), (:nadapts, :nchains)
    )
    return MCMC(sampler, turing_kwargs, adtype, progress)
end

"""
    MCMCResult{C, S, A, N, O} <: MethodResult

Method-specific result from a [`MCMC`](@ref) fit. Stores the MCMCChains chain,
sampler, number of samples, optional notes, and observed data columns.
"""
struct MCMCResult{C, S, A, N, O} <: MethodResult
    chain::C
    sampler::S
    n_samples::A
    notes::N
    observed::O
end

get_chain(res::MCMCResult) = res.chain

"""
    build_fit_result(dm, method, chain::MCMCChains.Chains; sampler, n_samples, n_adapt=0,
                     observed=<observed columns of dm>, notes=NamedTuple(),
                     store_data_model=true, fit_args=(), fit_kwargs=NamedTuple()) -> FitResult

Bayesian counterpart of [`build_fit_result`](@ref): package a posterior `chain` from a custom
Bayesian estimator into the same first-class `FitResult` a built-in `MCMC` fit returns, so
`get_chain`, `get_observed`, chain-based uncertainty (`compute_uq(res; method=:chain)`),
posterior-predictive plotting, and `summarize` (which reports `inference: bayesian`) all work.
The estimator brings its own `chain`; this only packages it - it does not run a sampler.

Mirrors the built-in MCMC path exactly: the point-estimate slot is filled with the
posterior mean of the fixed effects (richer posterior summaries come from the chain via
`summarize`/`compute_uq`), and `observed` defaults to the model's observed-outcome
columns. Pass `n_adapt` when the chain still contains adaptation draws - summaries and
chain UQ drop that many warm-up rows by default. `fit_kwargs` (e.g. `(constants = …,)`) is stored on the result so `compute_uq`
resolves the same settings the fit used. Dispatch is on the `chain` argument, so the
frequentist `build_fit_result(dm, method, θ; kind=…)` is unaffected.
"""
function build_fit_result(
        dm::DataModel, method::FittingMethod, chain::MCMCChains.Chains;
        sampler, n_samples::Integer, n_adapt::Integer = 0,
        observed = get_df(dm)[:, get_obs_cols(dm)],
        notes = NamedTuple(),
        store_data_model::Bool = true,
        fit_args::Tuple = (), fit_kwargs = NamedTuple()
    )
    n_samples >= 1 ||
        throw(ArgumentError("build_fit_result: `n_samples` must be ≥ 1. Got: $(n_samples)"))
    n_adapt >= 0 ||
        throw(ArgumentError("build_fit_result: `n_adapt` must be ≥ 0. Got: $(n_adapt)"))
    n_adapt < size(chain, 1) ||
        throw(ArgumentError("build_fit_result: `n_adapt` = $(n_adapt) discards every one of the $(size(chain, 1)) draws in `chain`; it must be smaller."))
    notes = _mcmc_notes(dm, notes, fit_kwargs)
    result = MCMCResult(chain, sampler, n_samples, notes, observed)
    summary = FitSummary(
        _mcmc_objective(chain, n_adapt), missing,
        FitParameters(ComponentArray(), ComponentArray()), notes
    )
    diagnostics = FitDiagnostics(
        (;), (sampler = sampler,), (n_samples = n_samples, n_adapt = n_adapt), notes
    )
    res = FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, fit_args, fit_kwargs
    )
    return _with_posterior_params(res, dm; rng = _default_rng())
end

# Objective for a posterior chain: the mean negative log posterior density over the
# post-warmup draws, so `get_objective` keeps the "lower is better" sign convention of
# the optimization methods. NaN when the sampler records no log-density column.
function _mcmc_objective(chain::MCMCChains.Chains, n_adapt::Integer)
    internals = haskey(chain.name_map, :internals) ? MCMCChains.names(chain, :internals) :
        Symbol[]
    key = :lp in internals ? :lp : (:logjoint in internals ? :logjoint : nothing)
    key === nothing && return NaN
    arr = Array(getfield(MCMCChains.get(chain, key), key))
    vals = ndims(arr) == 1 ? reshape(arr, :, 1) : arr
    n_iter = size(vals, 1)
    rows = (min(Int(n_adapt), n_iter - 1) + 1):n_iter
    finite = filter(isfinite, vec(vals[rows, :]))
    return isempty(finite) ? NaN : -mean(finite)
end

# Turing's `~` takes a single distribution, so a per-element prior vector (accepted on
# NN/SoftTree/NPF blocks) has to become one product distribution -- the same conversion
# `_logprior_eval` already does on the MAP path.
_turing_prior(prior, name::Symbol) = prior
function _turing_prior(prior::AbstractVector{<:Distribution}, name::Symbol)
    return product_distribution(prior)
end
_turing_prior(prior::MatrixDistribution, name::Symbol) = _SafeMatrixPrior(prior, name)

# A proposal can push a matrix-variate prior's argument onto the positive-definite
# boundary, where Distributions' `logpdf` throws a factorization error instead of
# returning -Inf and kills the sampler. Wrapping keeps the throw inside NoLimits and
# scores the draw -Inf so it is rejected — the same contract as `_mcmc_re_dist`.
struct _SafeMatrixPrior{D <: MatrixDistribution} <: ContinuousMatrixDistribution
    d::D
    name::Symbol
end

Base.size(p::_SafeMatrixPrior) = size(p.d)
Distributions.insupport(p::_SafeMatrixPrior, x::AbstractMatrix{<:Real}) = insupport(p.d, x)
function Distributions._rand!(rng::AbstractRNG, p::_SafeMatrixPrior, x::AbstractMatrix)
    return Distributions._rand!(rng, p.d, x)
end
Bijectors.bijector(p::_SafeMatrixPrior) = Bijectors.bijector(p.d)

# Linking is the one thing the wrapper cannot inherit: Bijectors dispatches the
# constrained↔unconstrained maps on the concrete distribution type. `VectorBijectors` is
# the Bijectors 0.16 interface; on 0.15 `bijector` above is the whole story.
if isdefined(Bijectors, :VectorBijectors)
    for f in (:from_linked_vec, :to_linked_vec, :linked_vec_length, :linked_optic_vec)
        @eval function Bijectors.VectorBijectors.$f(p::_SafeMatrixPrior)
            return Bijectors.VectorBijectors.$f(p.d)
        end
    end
end

function Distributions._logpdf(p::_SafeMatrixPrior, x::AbstractMatrix{<:Real})
    try
        return logpdf(p.d, x)
    catch err
        _is_numeric_error(err) || rethrow(err)
        if !Threads.atomic_cas!(_WARNED_NUMERIC_ERROR, false, true)
            @warn "A numeric error ($(nameof(typeof(err)))) was raised while evaluating " *
                "the prior of $(p.name) (a $(nameof(typeof(p.d)))); rejecting this " *
                "proposal. The error was: $(_brief_error_message(err)). Warned once per fit."
        end
        return convert(float(eltype(x)), -Inf)
    end
end

# A structured RealLiePSDMatrix (`blocks`, `fix_eigenvalues`) is sampled on its d free
# coordinates z, the transformed scale of the optimisers (#532). The matrix prior `prior`
# is restricted to the structured set S = {Σ(z)}: density log p(Σ(z)) + ½ log det(JᵀJ)
# in z (J = ∂vech Σ/∂z), i.e. p normalised over S with respect to its surface measure.
# Turing samples z from `base` and the difference to the restricted density is added with
# `@addlogprob!`, so the target is exact and `MH()` proposals stay valid.
#
# Σ(z) is periodic in the rotation coefficients, so on all of R^d the density is not
# integrable (#561). The rotation of each block is restricted to a domain on which every
# Σ in S has the same finite number of preimages: a 2x2 block's coefficient to an interval
# of length π around its start (a bounded `base` component, which Turing links), the
# generator of a larger block to spectral norm at most π (`_liepsd_in_domain`, -Inf
# outside). Eigenvalue coordinates keep the base N(z0_k, 1).
struct _StructuredLiePrior{D, B}
    prior::D
    layout::LiePSDLayout
    base::B
    name::Symbol
end

# Block size of each free coordinate's block for rotation coordinates, 0 for eigenvalues.
function _liepsd_rotation_block_sizes(layout::LiePSDLayout)
    pairs = _lie_pairs(layout.n)
    return [
        idx <= layout.n ? 0 : count(==(layout.blocks[pairs[idx - layout.n][1]]), layout.blocks)
            for idx in layout.free_idx
    ]
end

# Generators of blocks with 3 or more dimensions have spectral norm at most π. The 2x2
# blocks are bounded by `base`.
function _liepsd_in_domain(z::AbstractVector, layout::LiePSDLayout)
    n = layout.n
    pairs = _lie_pairs(n)
    for b in unique(layout.blocks)
        dims = findall(==(b), layout.blocks)
        length(dims) >= 3 || continue
        A = zeros(Float64, n, n)
        for (k, idx) in enumerate(layout.free_idx)
            idx > n || continue
            i, j = pairs[idx - n]
            layout.blocks[i] == b || continue
            A[i, j] = _primal(z[k])
            A[j, i] = -A[i, j]
        end
        opnorm(A[dims, dims]) <= π || return false
    end
    return true
end

# With a group of equal pinned eigenvalues (#630) the spectral-norm domain covers the
# structured set twice, uniformly, when the block is a sphere chart. For a group with two
# or more other dimensions a Monte Carlo check on 4x4 and 5x5 blocks found a varying
# number of preimages (PR #648); several groups are not established.
function _check_liepsd_rotation_domain(layout::LiePSDLayout, name::Symbol)
    for b in unique(layout.blocks)
        dims = findall(==(b), layout.blocks)
        clusters = _liepsd_clusters(dims, layout)
        (isempty(clusters) || _liepsd_sphere_chart(clusters, length(dims))) && continue
        error(
            "MCMC, VI and mcmc_refit do not support the RealLiePSDMatrix $(name): a block " *
                "holds equal fixed eigenvalues together with two or more other dimensions, or " *
                "several groups of equal fixed eigenvalues. The rotation domain of the " *
                "restricted prior is not known to cover these matrices uniformly. Fix these " *
                "eigenvalues at distinct values, or split the block with `blocks`."
        )
    end
    return nothing
end

function _structured_lie_base(layout::LiePSDLayout, z0::AbstractVector)
    sizes = _liepsd_rotation_block_sizes(layout)
    return product_distribution(
        Union{Normal{Float64}, Uniform{Float64}}[
            sizes[k] == 2 ? Uniform(z0[k] - π / 2, z0[k] + π / 2) : Normal(z0[k], 1.0)
                for k in eachindex(z0)
        ]
    )
end

function _structured_lie_logprior(p::_StructuredLiePrior, z::AbstractVector)
    _liepsd_in_domain(z, p.layout) || return convert(float(eltype(z)), -Inf)
    Σ = _liepsd_inverse_layout(z, p.layout)
    lp = logpdf(p.prior, Σ)
    isfinite(lp) || return lp
    return lp + _liepsd_log_volume(z, p.layout)
end

# Turing would draw some priors off the set of their parameter: a vector of univariate priors of a
# ProbabilityVector gives entries that do not sum to 1, a matrix prior of a RealDiagonalMatrix a full
# matrix. The parameter is then sampled from `base`, a distribution on its set, and the prior enters
# through the correction. The target is that of BayesVEM: the density of the prior at the parameter, with
# respect to the first k - 1 probabilities or to the diagonal entries.
struct _RestrictedPrior{D, B}
    prior::D
    base::B
end

# The prior each free fixed effect gets in the Turing model; structured Lie blocks get a
# `_StructuredLiePrior` centred at the free coordinates of their initial value.
function _turing_priors(fe::FixedEffects, free_names)
    priors = get_priors(fe)
    spec_map = _spec_map(fe)
    θ0, θ0_t = get_θ0_untransformed(fe), get_θ0_transformed(fe)
    vals = map(Tuple(free_names)) do n
        pr = _turing_prior(getfield(priors, n), n)
        spec, v = spec_map[n], getproperty(θ0, n)
        spec.kind === :stickbreak && !(pr isa Union{Dirichlet, MvLogitNormal}) &&
            return _RestrictedPrior(pr, Dirichlet(ones(length(v))))
        pr isa MatrixDistribution && v isa AbstractVector &&
            return _RestrictedPrior(pr, product_distribution([LogNormal(log(x), 1.0) for x in v]))
        spec.kind === :partial_correlation && !isempty(spec.lie.fixed_idx) && throw(
            ArgumentError("MCMC, VI and mcmc_refit do not support the RealSDCorrelationMatrix $(n) with fix_sds: the prior covers all covariance matrices. Use MAP, Laplace or FOCEI.")
        )
        (spec.kind === :lie && spec.lie !== nothing && pr isa MatrixDistribution) || return pr
        _check_liepsd_rotation_domain(spec.lie, n)
        z0 = collect(Float64, getproperty(θ0_t, n))
        return _StructuredLiePrior(pr, spec.lie, _structured_lie_base(spec.lie, z0), n)
    end
    return NamedTuple{Tuple(free_names)}(vals)
end

# Turing would also draw every entry of a transition matrix freely, unless the prior is a distribution
# on transition matrices, which Distributions.jl does not have. BayesVEM and its sampler stay on them.
function _check_transition_matrix_priors(fe::FixedEffects, free_names, label::AbstractString)
    priors, spec_map = get_priors(fe), _spec_map(fe)
    for n in free_names
        kind = spec_map[n].kind
        kind in (:stickbreakrows, :lograterows) || continue
        total = kind === :stickbreakrows ? 1 : 0
        all(s -> isapprox(s, total; atol = 1.0e-8), sum(rand(Random.Xoshiro(0), getfield(priors, n)); dims = 2)) ||
            throw(ArgumentError("$(label): draws from the prior of $(n) are not transition matrices (rows that sum to $(total)), and $(label) would sample all entries of $(n) freely. Use MCMC(; sampler = :bayesvem) or BayesVEM, which need random effects, or MAP."))
    end
    return nothing
end

# Hooks used by the generated Turing model: the distribution of the `~` statement, the
# log-density correction added on top of it, and the natural-scale parameter value.
_mcmc_sampling_dist(p) = p
_mcmc_sampling_dist(p::Union{_StructuredLiePrior, _RestrictedPrior}) = p.base
_mcmc_prior_correction(p, x) = false
function _mcmc_prior_correction(p::_RestrictedPrior, x)
    lb = logpdf(p.base, x)
    return isfinite(lb) ? _logprior_eval(p.prior, x) - lb : lb
end
function _mcmc_prior_correction(p::_StructuredLiePrior, z)
    lb = logpdf(p.base, z)
    isfinite(lb) || return lb  # outside the rotation domain: -Inf, not Inf - Inf
    return _structured_lie_logprior(p, z) - lb
end
_mcmc_prior_corrections(priors::NamedTuple, vals::Tuple) =
    sum(map(_mcmc_prior_correction, values(priors), vals); init = false)
_mcmc_natural_value(p, x) = x
_mcmc_natural_value(p::_StructuredLiePrior, z) = _liepsd_inverse_layout(z, p.layout)
# A natural-scale start value as the sampled variable (free coordinates for structured Lie).
_mcmc_sampling_value(p, v) = v
_mcmc_sampling_value(::MatrixDistribution, v::AbstractMatrix) = Matrix(v)   # not a view of the parameter vector: `insupport` has no method for it
function _mcmc_sampling_value(p::_StructuredLiePrior, Σ)
    z = _liepsd_forward_layout(Σ, p.layout)
    # Σ is unchanged by a shift of a 2x2 rotation coefficient by π: move it into the domain.
    for (k, d) in enumerate(p.base.v)
        d isa Uniform && (z[k] = mean(d) + rem(z[k] - mean(d), π, RoundNearest))
    end
    return z
end

"""
    VI(; turing_kwargs=NamedTuple()) <: FittingMethod

Variational inference via Turing/AdvancedVI for **fixed-effects-only** models.
All free fixed effects must have prior distributions.

`turing_kwargs` controls VI behavior and is forwarded to `Turing.vi` after removing
NoLimits-managed keys:
- `max_iter::Int` (default: `1000`)
- `family::Symbol` (`:meanfield` or `:fullrank`, default: `:meanfield`)
- `q_init` (optional custom variational family)
- `adtype` (default: `Turing.AutoForwardDiff()`)
- `progress` / `show_progress` (default: `false`)
- `convergence_window`, `convergence_rtol`, `convergence_atol`, `convergence_qtol`
  (NoLimits convergence rule)
- `callback` (optional, called after every iteration; still called when NoLimits records q)

The convergence flag is `true` when the run stops before `max_iter`, or when, over the last
`convergence_window` iterations (default `20`), both the ELBO trace (`convergence_rtol = 0`,
`convergence_atol = 1e-6`) and the marginal means and standard deviations of the variational
distribution are stationary. The second test allows a drift of `convergence_qtol` (default
`0.05`) marginal standard deviations between the two halves of the window;
`convergence_qtol = Inf` turns it off. The flag certifies stationarity over the last window,
not that the variational distribution is at its optimum.

!!! note
    VI is not supported for models with random effects. Use `MCMC` for full Bayesian
    inference on mixed-effects models, or `BayesVEM` for a fast variational approximation.
"""
struct VI{K} <: FittingMethod
    turing_kwargs::K
end

function VI(; turing_kwargs = NamedTuple())
    turing_kwargs = _as_namedtuple(turing_kwargs)
    _check_turing_kwargs("VI", turing_kwargs)
    _warn_turing_kwargs_typos(
        "VI", turing_kwargs,
        (
            :max_iter, :family, :q_init, :algorithm, :adtype, :progress, :show_progress,
            :convergence_window, :convergence_rtol, :convergence_atol, :convergence_qtol,
            :callback,
        )
    )
    return VI(turing_kwargs)
end

"""
    VIResult{Q, T, S, N, O, C, M} <: MethodResult

Method-specific result from a [`VI`](@ref) fit. Stores the variational posterior,
optimization trace/state, ELBO summary, and observed data.
"""
struct VIResult{Q, T, S, N, O, C, M} <: MethodResult
    posterior::Q
    trace::T
    state::S
    n_iter::Int
    max_iter::Int
    final_elbo::Float64
    converged::Bool
    notes::N
    observed::O
    coord_names::C
    model::M       # DynamicPPL model used for VI; needed to unlink posterior draws to
    # natural space. `load_fit` rebuilds it from the DataModel (`nothing` only when
    # that is impossible; draws then stay linked).
end

get_variational_posterior(res::VIResult) = res.posterior
get_vi_trace(res::VIResult) = res.trace
get_vi_state(res::VIResult) = res.state

# Sampler kind is recorded when a fit is serialized; the Turing sampler types that
# refine this live in the extension.
@inline _mcmc_sampler_kind(sampler) = :other

# Filled in by NoLimitsTuringExt.
function _mcmc_fit_impl end
function _vi_fit_impl end
function _vi_unlink_draws end

"""
    sample_posterior(res::VIResult; n_draws, rng, return_names)

Draw `n_draws` parameter vectors from a variational posterior, mapped back to the
natural (constrained) scale. `load_fit` rebuilds the model of a reloaded fit from its
DataModel; only when that is impossible (no DataModel, Turing not loaded) does the result
carry no model, and its draws are then returned on the linked scale unchanged.
"""
function sample_posterior(
        res::VIResult; n_draws::Int = 1000,
        rng::AbstractRNG = Random.default_rng(), return_names::Bool = false
    )
    n_draws >= 1 || error("n_draws must be >= 1.")
    raw = rand(rng, res.posterior, n_draws)
    mat = raw isa AbstractVector ? reshape(raw, :, 1) : Matrix(raw)
    linked = Matrix(permutedims(mat))
    draws = if res.model === nothing
        linked
    else
        _require_ext(:NoLimitsTuringExt, :Turing, "Unlinking variational draws")
        _vi_unlink_draws(res, linked)
    end
    if return_names
        return (draws = draws, names = res.coord_names)
    end
    return draws
end

function _fit_model(dm::DataModel, method::MCMC, args...; kwargs...)
    get_likelihood_weights(dm) === nothing ||
        throw(
        ArgumentError(
            "MCMC does not support likelihood_weights. They are " *
                "supported by Laplace, FOCEI/FOCE, GHQuadrature, MLE/MAP/Pooled, VEM/VI and " *
                "SAEM/MCEM (weighted M-step). Rebuild the DataModel without likelihood_weights."
        )
    )
    _require_ext(:NoLimitsTuringExt, :Turing, "Fitting with `MCMC`")
    return _mcmc_fit_impl(dm, method, args...; kwargs...)
end

function _fit_model(dm::DataModel, method::VI, args...; kwargs...)
    _require_ext(:NoLimitsTuringExt, :Turing, "Fitting with `VI`")
    return _vi_fit_impl(dm, method, args...; kwargs...)
end
