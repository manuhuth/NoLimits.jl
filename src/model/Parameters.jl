using LinearAlgebra
using Distributions
using Optimisers
using Random
using Bijectors: PlanarLayer
using FunctionChains

"""
    Flat()

Improper flat prior on ℝ: `logpdf ≡ 0`, unbounded support. Used for the unbounded
elements of a partially bounded `RealVector` prior. Behaviourally identical to
`Turing.Flat` (which is only a `minimum`/`maximum`/`logpdf`/`rand` shell — neither
DynamicPPL nor Bijectors special-cases it), defined here so the model-definition path
does not need Turing loaded.
"""
struct Flat <: ContinuousUnivariateDistribution end

Base.minimum(::Flat) = -Inf
Base.maximum(::Flat) = Inf
Base.rand(rng::Random.AbstractRNG, ::Flat) = rand(rng)
Distributions.logpdf(::Flat, x::Real) = zero(x)

export AbstractParameterBlock
export RealNumber, RealVector, RealPSDMatrix, RealLiePSDMatrix, RealSDCorrelationMatrix, RealDiagonalMatrix,
    NNParameters, NPFParameter, SoftTreeParameters, SplineParameters
export ProbabilityVector, DiscreteTransitionMatrix, ContinuousTransitionMatrix
export Priorless

"""
    Logit(lower = 0.0, upper = 1.0)

Scaled logit scale for [`RealNumber`](@ref) and [`RealVector`](@ref) parameters that live
in the open interval `(lower, upper)`. The optimizer works on
`z = logit((x - lower) / (upper - lower))` and maps back with
`x = lower + (upper - lower) * logistic(z)`. Both bounds must be finite with
`lower < upper`. `Logit(0, 1)` is the same as `scale = :logit`.
"""
struct Logit
    lower::Float64
    upper::Float64
    function Logit(lower::Real = 0.0, upper::Real = 1.0)
        (isfinite(lower) && isfinite(upper) && lower < upper) || throw(
            ArgumentError(
                "Logit(lower, upper) requires finite bounds with lower < upper; got lower=$(lower), upper=$(upper)."
            )
        )
        return new(Float64(lower), Float64(upper))
    end
end

export Logit

Base.broadcastable(s::Logit) = Ref(s)
Base.show(io::IO, s::Logit) = print(io, "Logit(", s.lower, ", ", s.upper, ")")

const _ScaleKind = Union{Symbol, Logit}

# `Logit(0, 1)` is stored as `:logit` so it runs the plain logit path bit for bit.
_normalize_scale(s::Logit) = (s.lower == 0 && s.upper == 1) ? :logit : s
_normalize_scale(s) = s

_is_logit_scale(s) = s === :logit || s isa Logit
_logit_domain(::Symbol) = (0.0, 1.0)
_logit_domain(s::Logit) = (s.lower, s.upper)
_scale_label(s) = repr(s)

# The logit transform clamps to ±LOGIT_CLAMP, so a value or finite bound whose log-odds
# exceed that limit cannot be represented: the forward transform saturates and the inverse
# maps back to a different number. Say so at declaration instead of corrupting it silently
# (issue #167).
function _warn_logit_unrepresentable(name, what, x, scale = :logit)
    a, b = _logit_domain(scale)
    y = (x - a) / (b - a)
    (y <= 0 || y >= 1 || abs(log(y / (1 - y))) <= LOGIT_CLAMP) && return nothing
    @warn "Parameter $(name): $(what) $(x) is outside the range representable on the " *
        "$(_scale_label(scale)) scale (|logit((x - $(a)) / ($(b) - $(a)))| ≤ $(LOGIT_CLAMP)); " *
        "it saturates at $(sign(y - 0.5) * LOGIT_CLAMP) and will not round-trip to $(x)."
    return nothing
end

# Value must lie in the open domain (a, b); finite extra box bounds must lie in [a, b].
function _check_logit_scale(name, where, scale, value, lower, upper)
    a, b = _logit_domain(scale)
    label = _scale_label(scale)
    dom = scale === :logit ? "(0, 1)" : "($(a), $(b))"
    (value > a && value < b) ||
        error("Invalid initial value for parameter $(name)$(where). Expected value ∈ $(dom) for scale $(label); got value=$(value).")
    _warn_logit_unrepresentable(name, "initial value$(where)", value, scale)
    for (what, x) in (("lower", lower), ("upper", upper))
        isfinite(x) || continue
        (a <= x <= b) ||
            error("Invalid $(what) bound for parameter $(name)$(where): $(what)=$(x) lies outside the domain [$(a), $(b)] of scale $(label). Finite bounds of a logit-scaled parameter must lie in that domain; leave the bound at its default to use the whole domain.")
        _warn_logit_unrepresentable(name, "$(what) bound$(where)", x, scale)
    end
    return nothing
end

# The stick-breaking transform is defined on the OPEN simplex: a zero weight (or a
# probability of exactly 1) empties the stick and leaves the later logits undefined. The
# blocks used to accept those and hand the optimizer NaN coordinates (#336).
function _check_simplex_interior(name, what, p::AbstractVector{<:Real})
    for i in eachindex(p)
        (p[i] > 0 && p[i] < 1) && continue
        throw(
            ArgumentError(
                "Parameter $(name): $(what) has entry $(i) equal to $(p[i]). The :stickbreak transform is defined on the open simplex, so every probability must be strictly between 0 and 1 (a structural zero or an absorbing transition cannot be estimated with this parameterization). Use a small positive weight instead."
            )
        )
    end
    return nothing
end

"""
    Priorless()

Sentinel type indicating that no prior distribution is assigned to a parameter.
Used as the default `prior` value in all parameter block constructors.
"""
struct Priorless end

"""
    AbstractParameterBlock

Abstract base type for all parameter block types used in `@fixedEffects`.

Concrete subtypes: [`RealNumber`](@ref), [`RealVector`](@ref),
[`RealPSDMatrix`](@ref), [`RealLiePSDMatrix`](@ref), [`RealSDCorrelationMatrix`](@ref),
[`RealDiagonalMatrix`](@ref), [`ProbabilityVector`](@ref), [`DiscreteTransitionMatrix`](@ref),
[`ContinuousTransitionMatrix`](@ref), [`NNParameters`](@ref),
[`SoftTreeParameters`](@ref), [`SplineParameters`](@ref),
[`NPFParameter`](@ref).
"""
abstract type AbstractParameterBlock end

"""
    RealNumber(value; name, scale, lower, upper, prior, calculate_se) -> RealNumber

A scalar real-valued fixed-effect parameter block.

# Arguments
- `value::Real`: initial value on the natural (untransformed) scale.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale = :identity`: reparameterization applied during optimization. One of
  `REAL_SCALES` (`:identity`, `:log`, `:logit`) or a [`Logit`](@ref)`(a, b)` for values
  in `(a, b)`. For `:logit`/`Logit(a, b)` the initial value must lie in the open domain and
  finite `lower`/`upper` must lie in the closed domain (`[0, 1]` for `:logit`).
- `lower::Real = -Inf`: lower bound on the natural scale (defaults to `EPSILON` when `scale=:log`
  and to `a` for `Logit(a, b)`, `0` for `:logit`).
- `upper::Real = Inf`: upper bound on the natural scale (defaults to `b` for `Logit(a, b)`, `1`
  for `:logit`).
- `prior = Priorless()`: a univariate distribution or `Priorless()`.
  If left `Priorless()` while BOTH `lower` and `upper` are explicitly finite, the prior
  defaults to `Uniform(lower, upper)` on the natural scale. The `EPSILON` lower auto-applied
  for `scale=:log` does NOT count as explicit and does not trigger this.
- `calculate_se::Bool = true`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct RealNumber{T <: Real} <: AbstractParameterBlock
    name::Symbol
    value::T
    scale::_ScaleKind
    lower::T
    upper::T
    prior
    calculate_se::Bool
end

RealNumber(; value, kwargs...) = RealNumber(value; kwargs...)

function RealNumber(
        value::Real; name::Symbol = :unnamed, scale::_ScaleKind = :identity,
        lower::Real = -Inf, upper::Real = Inf, prior = Priorless(), calculate_se::Bool = true
    )
    _check_scalar_prior(prior, name)
    isfinite(value) ||
        error("Invalid initial value for parameter $(name). Expected a finite number; got $(value).")
    explicit_bounds = isfinite(lower) && isfinite(upper)
    scale = _normalize_scale(scale)
    (scale isa Logit || scale in REAL_SCALES) ||
        error("Invalid scale for parameter $(name). Expected one of $(REAL_SCALES) or Logit(lower, upper); got $(scale).")
    scale == :log && lower == -Inf && (lower = EPSILON)
    lower < upper ||
        error("Invalid bounds for parameter $(name). Expected lower < upper; got lower=$(lower), upper=$(upper).")
    if scale == :log
        lower >= 0 ||
            error("Invalid lower bound for parameter $(name). Expected lower > 0 for scale :log; got lower=$(lower).")
    end
    if _is_logit_scale(scale)
        _check_logit_scale(name, "", scale, value, lower, upper)
        # the open domain (a, b) is the default box, so every bound check sees it (#422)
        a, b = _logit_domain(scale)
        lower, upper = max(lower, a), min(upper, b)
    end
    T = value isa AbstractFloat ? typeof(value) : Float64
    v = T(value)
    l = T(lower)
    u = T(upper)
    v >= l && v <= u ||
        error("Initial value out of bounds for parameter $(name). Expected $(l) ≤ value ≤ $(u); got value=$(v).")
    prior = _default_uniform_prior(prior, explicit_bounds, l, u)
    return RealNumber{T}(name, v, scale, l, u, prior, calculate_se)
end

"""
    RealVector(value; name, scale, lower, upper, prior, calculate_se) -> RealVector

A vector of real-valued fixed-effect parameters with per-element scale options.

# Arguments
- `value::AbstractVector{<:Real}`: initial values on the natural scale.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale`: per-element scales. A single scale or a vector of the same length as `value`.
  Each element is in `REAL_SCALES` (`:identity`, `:log`, `:logit`) or a
  [`Logit`](@ref)`(a, b)`, e.g. `[:log, Logit(0, 5)]`. Defaults to all `:identity`.
- `lower`: lower bounds per element. Defaults to `-Inf` (`EPSILON` for `:log` elements, the
  domain edge `a` for `Logit(a, b)` and `0` for `:logit` elements).
- `upper`: upper bounds per element. Defaults to `Inf` (`b` for `Logit(a, b)`, `1` for `:logit`).
- `prior = Priorless()`: a multivariate distribution, a vector of univariate distributions
  of matching length, or `Priorless()`. If left `Priorless()` while at least one element has
  BOTH an explicitly finite `lower` and `upper`, the prior defaults to a product
  distribution: each explicitly bounded element gets `Uniform(lower, upper)` (natural scale)
  and every other element gets an improper flat prior `Flat` (logpdf ≡ 0 over ℝ).
  The `EPSILON` lower auto-applied for `:log` elements does NOT count as explicit.
- `calculate_se::Bool = true`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct RealVector{T <: Real, VT <: AbstractVector{T}} <: AbstractParameterBlock
    name::Symbol
    value::VT
    scale::Vector{_ScaleKind}
    lower::VT
    upper::VT
    prior
    calculate_se::Bool
end

RealVector(; value, kwargs...) = RealVector(value; kwargs...)

function RealVector(
        value::AbstractVector{<:Real};
        name::Symbol = :unnamed,
        scale = fill(:identity, length(value)),
        lower = fill(-Inf, length(value)),
        upper = fill(Inf, length(value)),
        prior = Priorless(),
        calculate_se::Bool = true
    )
    _check_nn_prior(prior, name, length(value))
    # The docstring allows a single Symbol for `scale`; broadcasting it here keeps that
    # promise instead of failing with `no method matching iterate(::Symbol)` (#221).
    scale isa _ScaleKind && (scale = fill(scale, length(value)))
    length(scale) == length(value) ||
        error("Invalid scale for parameter $(name). Expected one scale per element ($(length(value))); got $(length(scale)).")
    let bad = findfirst(!isfinite, value)
        bad === nothing ||
            error("Invalid initial value for parameter $(name) at index $(bad). Expected a finite number; got $(value[bad]).")
    end
    # Capture explicit finiteness from the raw bounds, before the :log EPSILON default below
    # turns an unset lower into a finite EPSILON (which must NOT count as user-specified).
    explicit_lower = isfinite.(lower)
    explicit_upper = isfinite.(upper)
    all(s -> s isa Logit || s in REAL_SCALES, scale) ||
        error("Invalid scale for parameter $(name). Expected each scale in $(REAL_SCALES) or a Logit(lower, upper); got $(scale).")
    s = _ScaleKind[_normalize_scale(x) for x in scale]
    if any(s .== :log)
        lower = map((l, sc) -> (sc == :log && l == -Inf) ? EPSILON : l, lower, s)
    end
    for (idx, (sc, vi)) in enumerate(zip(s, value))
        _is_logit_scale(sc) || continue
        li = lower isa AbstractVector ? lower[idx] : lower
        ui = upper isa AbstractVector ? upper[idx] : upper
        _check_logit_scale(name, " at index $(idx)", sc, vi, li, ui)
    end
    if any(_is_logit_scale, s)
        dom = map(sc -> _is_logit_scale(sc) ? _logit_domain(sc) : (-Inf, Inf), s)
        lower = max.(lower, first.(dom))
        upper = min.(upper, last.(dom))
    end

    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = T.(value)
    l = T.(lower)
    u = T.(upper)

    length(v) == length(s) ||
        error("Scale length mismatch for parameter $(name). Expected length $(length(v)); got $(length(s)).")
    length(v) == length(l) ||
        error("Lower bound length mismatch for parameter $(name). Expected length $(length(v)); got $(length(l)).")
    length(v) == length(u) ||
        error("Upper bound length mismatch for parameter $(name). Expected length $(length(v)); got $(length(u)).")
    all(l .< u) ||
        error("Invalid bounds for parameter $(name). Expected all lower < upper; got lower=$(l), upper=$(u).")
    for (idx, (sc, lb)) in enumerate(zip(s, l))
        if sc == :log && lb < 0
            error("Invalid lower bound for parameter $(name) at index $(idx). Expected lower > 0 for scale :log; got lower=$(lb).")
        end
    end
    if !all((v .>= l) .& (v .<= u))
        bad = findall(.!((v .>= l) .& (v .<= u)))
        error("Initial values out of bounds for parameter $(name). Expected l ≤ value ≤ u. Violations at indices $(bad); value=$(v), lower=$(l), upper=$(u).")
    end
    explicit_bounds = collect(explicit_lower .& explicit_upper)
    prior = _default_uniform_prior(prior, explicit_bounds, l, u)
    return RealVector{T, typeof(v)}(name, v, s, l, u, prior, calculate_se)
end

"""
    RealPSDMatrix(value; name, scale, sinh_width, prior, calculate_se) -> RealPSDMatrix

A symmetric positive semi-definite (PSD) matrix parameter block, typically used
to parameterize covariance matrices of random-effect distributions.

The matrix is reparameterized during optimization to ensure PSD constraints are
automatically satisfied.

# Arguments
- `value::AbstractMatrix{<:Real}`: initial symmetric PSD matrix.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale::Symbol = :cholesky`: reparameterization. Must be one of `PSD_SCALES`
  (`:cholesky`, `:cholesky_sinh`, `:expm`).
- `sinh_width::Real = 0.1`: only for `:cholesky_sinh`. The scale stores the diagonal of the Cholesky factor
  as `sqrt((w * sinh(t))^2 + (w / 1000)^2)` with `w = sinh_width`: close to linear in `t` below `w` and
  logarithmic above it, so that a vanishing standard deviation (SD) is reached in few steps. `w` is in the units of the
  SDs and should not be larger than them; it also sets the smallest diagonal entry, `w / 1000`.
- `prior = Priorless()`: a matrix-variate distribution (e.g. `Wishart`) of matching size or `Priorless()`.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct RealPSDMatrix{T <: Real, MT <: AbstractMatrix{T}} <:
    AbstractParameterBlock
    name::Symbol
    value::MT
    scale::Symbol
    prior
    calculate_se::Bool
    sinh_width::T
end

RealPSDMatrix(; value, kwargs...) = RealPSDMatrix(value; kwargs...)

function _validated_psd_value(v::AbstractMatrix{<:Real}, name::Symbol)
    msg = "Invalid initial value for parameter $(name). Expected symmetric positive semi-definite matrix"
    size(v, 1) == size(v, 2) ||
        error("$(msg); got a non-square $(size(v, 1))x$(size(v, 2)) matrix.")
    isempty(v) && error("$(msg); got an empty matrix.")
    all(isfinite, v) || error("$(msg); got a matrix with non-finite entries.")
    if !issymmetric(v)
        vt = transpose(v)
        isapprox(v, vt; rtol = sqrt(eps(Float64))) ||
            error("$(msg); got a non-symmetric matrix with maximum asymmetry $(maximum(abs, v - vt)).")
        v = v / 2 + vt / 2
    end
    λmin = eigmin(Symmetric(v))
    λmin >= -EPSILON || error("$(msg); got matrix with min eigenvalue $(λmin).")
    return v
end

function RealPSDMatrix(
        value::AbstractMatrix{<:Real}; name::Symbol = :unnamed,
        scale::Symbol = :cholesky, prior = Priorless(), calculate_se::Bool = false,
        sinh_width::Real = 0.1
    )
    _check_matrix_prior(prior, name, size(value))
    scale in PSD_SCALES ||
        error("Invalid scale for parameter $(name). Expected one of $(PSD_SCALES); got $(scale).")
    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = _validated_psd_value(T.(value), name)
    isfinite(sinh_width) && sinh_width > 0 ||
        error("sinh_width for parameter $(name) must be positive and finite; got $(sinh_width).")
    if scale === :cholesky_sinh && isposdef(Symmetric(v))
        d, floor = minimum(diag(cholesky(Symmetric(v)).L)), _SINH_FLOOR * sinh_width
        d > floor ||
            error("The initial value of parameter $(name) has a Cholesky factor with diagonal entry $(d), but scale = :cholesky_sinh with sinh_width = $(sinh_width) holds only entries above $(floor). Use a smaller sinh_width or another start.")
    end
    return RealPSDMatrix{T, typeof(v)}(name, v, scale, prior, calculate_se, sinh_width)
end

"""
    RealLiePSDMatrix(value; blocks, fix_eigenvalues, eigenvalue_lower, eigenvalue_upper, name, scale, prior, calculate_se)
    RealLiePSDMatrix(; log_eigenvalues, angles, blocks, fix_eigenvalues, eigenvalue_lower, eigenvalue_upper, name, prior, calculate_se)

A symmetric positive-definite matrix parameter block using the Lie-algebraic
parameterization of Stapor (2020, PhD thesis, §5.3). The matrix is described by its
eigendecomposition `Σ = U * diag(exp(2μ)) * Uᵀ` with `U = exp(A)` and `A = Σₘ αₘ Aₘ`
antisymmetric. The free parameters are the `n` eigenvalue coordinates
`μ = log(eigenvalue) / 2`, the logs of the square roots of the eigenvalues (optimized on
ℝ, so eigenvalues stay strictly positive), and the `nA = n*(n-1)/2` rotation coefficients
`α` (one per index pair `(i, j)`, `i < j`).

Unlike [`RealPSDMatrix`](@ref) (`:cholesky`/`:expm`), the eigenvalues are exposed
directly, so box bounds on the spectrum are supported through
`eigenvalue_lower`/`eigenvalue_upper`. Constraining the eigenvalues keeps the matrix
well-conditioned at optimization start points, which reduces ODE-integration failure
when the matrix parameterizes a random-effect covariance. The eigenpairs of the start
value are ordered so that eigenvalue `i` belongs to dimension `i` (the eigenvector closest
to the `i`-th coordinate axis), which is what the per-dimension bounds and
`fix_eigenvalues` refer to. Optimizer convergence is slower when eigenvalues are nearly
equal, because the rotation coefficients then have little effect on the matrix, so
`RealPSDMatrix(...; scale = :cholesky)` is preferable when eigenvalue bounds or block
structure are not needed.

## Structured covariances (block-diagonal / fixed eigenvalues)

Because each rotation coefficient `αₘ` couples exactly one pair of dimensions, setting the
cross-block coefficients to zero makes `A` — and hence `exp(A)` and `Σ` — block-diagonal.
Passing `blocks` therefore enforces a block-diagonal covariance *without constrained
optimization*: the cross-block coefficients are removed from the optimizer entirely. Fixed
eigenvalues (`fix_eigenvalues`) are likewise dropped from the optimizer and pinned at their
initial values. The transformed (optimizer) vector then contains only the free
`(μ, α)` entries. Rotations between dimensions of one block whose fixed eigenvalues are
equal (to a relative difference of about `sqrt(eps())`, which are then set to one value) leave the
matrix unchanged, so the coefficients `αₘ` of these pairs are dropped as well.

`MCMC`, `VI` and `mcmc_refit` sample a structured block on these free coordinates (chain
columns `name[1]`, ..., `name[d]`), with `prior` restricted to the structured matrices: the
prior density on the structured set, normalised with respect to its surface measure. With
`blocks` this is `prior` conditioned on zero cross-block entries, not its marginal. They
raise an error for a block that holds equal fixed eigenvalues together with two or more
other dimensions, or several groups of equal fixed eigenvalues. See the MCMC documentation
page.

# Arguments
- `value::AbstractMatrix{<:Real}`: initial symmetric positive-definite matrix. When
  `blocks` is given, `value` must be block-diagonal (cross-block entries ≈ 0).

# Keyword Arguments
- `log_eigenvalues::AbstractVector{<:Real}`, `angles::AbstractVector{<:Real}`:
  alternative to `value`: build the matrix directly from the `n` logs of the eigenvalues
  (natural log of the eigenvalue, not the transformed coordinate `μ`) and
  the `n*(n-1)/2` rotation coefficients. Cross-block angles are zeroed if `blocks` is set.
- `blocks::Union{Nothing, AbstractVector{<:Integer}} = nothing`: length-`n` block membership
  labels. Dimensions sharing a label form one covariance block; cross-block correlations are
  fixed to zero. `nothing` (or a single label) means a full covariance.
- `fix_eigenvalues = Int[]`: dimension indices `1:n` whose eigenvalue is held fixed at its
  initial value (the eigenvalue whose eigenvector is closest to that dimension's axis; for a
  block that is diagonal in `value`, the diagonal entry of that dimension). Removed from the
  optimizer.
- `eigenvalue_lower`, `eigenvalue_upper`: box bounds on the eigenvalues (a scalar, broadcast
  to all `n`, or a length-`n` vector), indexed by dimension. `eigenvalue_lower` defaults to
  `0.0` (unbounded below) and `eigenvalue_upper` to `Inf` (unbounded above).
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale::Symbol = :lie`: reparameterization. Must be in `LIE_PSD_SCALES` (`:lie`).
- `prior = Priorless()`: a matrix-variate distribution (e.g. `InverseWishart`) of matching size,
  evaluated on the natural-scale matrix, or `Priorless()`.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error
  calculations. Wald and profile UQ hold a block with `calculate_se = false` at its
  estimate, so the standard errors and intervals of the other parameters are conditional
  on it, not marginal.
"""
struct RealLiePSDMatrix{T <: Real, MT <: AbstractMatrix{T}} <: AbstractParameterBlock
    name::Symbol
    value::MT
    scale::Symbol
    prior::Any
    calculate_se::Bool
    eigenvalue_lower::Vector{Float64}
    eigenvalue_upper::Vector{Float64}
    blocks::Vector{Int}
    fixed_eigenvalues::Vector{Int}
end

# Normalize scalar-or-vector eigenvalue (or SD) bounds to length-n Float64 vectors and validate.
# `lower` of 0 means "unbounded below" (maps to log(EPSILON) = -Inf); `upper` of Inf
# means "unbounded above". Bounds live on the natural (eigenvalue) scale.
function _normalize_eig_bounds(lower, upper, n::Int, name::Symbol, what = "eigenvalue")
    lo = lower isa AbstractVector ? collect(Float64, lower) : fill(Float64(lower), n)
    up = upper isa AbstractVector ? collect(Float64, upper) : fill(Float64(upper), n)
    length(lo) == n ||
        error("$(what)_lower for $(name) must have length $(n); got $(length(lo)).")
    length(up) == n ||
        error("$(what)_upper for $(name) must have length $(n); got $(length(up)).")
    for i in 1:n
        (isfinite(lo[i]) && lo[i] >= 0) ||
            error("$(what)_lower[$(i)] for $(name) must be finite and ≥ 0; got $(lo[i]).")
        up[i] >= lo[i] ||
            error("$(what)_upper[$(i)] for $(name) must be ≥ $(what)_lower[$(i)]; got upper=$(up[i]), lower=$(lo[i]).")
    end
    return lo, up
end

# Normalize `blocks` to a length-n Int vector and validate `fix_eigenvalues` indices.
function _normalize_lie_structure(blocks, fix_eigenvalues, n::Int, name::Symbol)
    blk = if blocks === nothing
        ones(Int, n)
    else
        length(blocks) == n ||
            error("blocks for $(name) must have length $(n); got $(length(blocks)).")
        collect(Int, blocks)
    end
    fixed = collect(Int, fix_eigenvalues)
    for i in fixed
        (1 <= i <= n) ||
            error("fix_eigenvalues index $(i) for $(name) is out of range 1:$(n).")
    end
    return blk, sort(unique(fixed))
end

# When `blocks` groups dimensions, the initial matrix (or a constant) must be block-diagonal so
# that its recovered cross-block rotation coefficients are zero.
function _validate_block_diagonal(v::AbstractMatrix, blk::Vector{Int}, label::AbstractString)
    n = size(v, 1)
    scale = maximum(abs, v) + one(eltype(v))
    for i in 1:n, j in 1:n
        if blk[i] != blk[j] && abs(v[i, j]) > sqrt(eps(Float64)) * scale
            error("$(label) must be block-diagonal for the given `blocks`; entry ($(i),$(j)) couples different blocks but is $(v[i, j]).")
        end
    end
    return nothing
end

function RealLiePSDMatrix(
        value::AbstractMatrix{<:Real}; name::Symbol = :unnamed,
        scale::Symbol = :lie, prior = Priorless(), calculate_se::Bool = false,
        eigenvalue_lower = 0.0, eigenvalue_upper = Inf, blocks = nothing,
        fix_eigenvalues = Int[]
    )
    _check_matrix_prior(prior, name, size(value))
    scale in LIE_PSD_SCALES ||
        error("Invalid scale for parameter $(name). Expected one of $(LIE_PSD_SCALES); got $(scale).")
    size(value, 1) == size(value, 2) ||
        error("Invalid value for parameter $(name). Expected a square matrix; got size $(size(value)).")
    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = _validated_psd_value(T.(value), name)
    lo, up = _normalize_eig_bounds(eigenvalue_lower, eigenvalue_upper, size(v, 1), name)
    blk, fixed = _normalize_lie_structure(blocks, fix_eigenvalues, size(v, 1), name)
    blocks !== nothing && _validate_block_diagonal(v, blk, "RealLiePSDMatrix($(name)): `value`")
    return RealLiePSDMatrix{T, typeof(v)}(
        name, v, scale, prior, calculate_se, lo, up, blk, fixed
    )
end

function RealLiePSDMatrix(;
        log_eigenvalues::AbstractVector{<:Real},
        angles::AbstractVector{<:Real} = Float64[], name::Symbol = :unnamed,
        prior = Priorless(), calculate_se::Bool = false,
        eigenvalue_lower = 0.0, eigenvalue_upper = Inf, blocks = nothing,
        fix_eigenvalues = Int[]
    )
    n = length(log_eigenvalues)
    n >= 1 ||
        error("RealLiePSDMatrix($(name)): requires at least one log-eigenvalue.")
    nA = n * (n - 1) ÷ 2
    length(angles) == nA ||
        error("RealLiePSDMatrix($(name)): expected $(nA) angles for n=$(n); got $(length(angles)).")
    ang = Float64.(collect(angles))
    # Zero any cross-block angles so the constructed matrix is exactly block-diagonal.
    if blocks !== nothing
        blk, = _normalize_lie_structure(blocks, Int[], n, name)
        for (k, (i, j)) in enumerate(_lie_pairs(n))
            blk[i] != blk[j] && (ang[k] = 0.0)
        end
    end
    # the transformed eigenvalue slot is log(eigenvalue) / _LIE_EIG_RATE
    t = vcat(Float64.(collect(log_eigenvalues)) ./ _LIE_EIG_RATE, ang)
    value = liepsd_inverse(t)
    return RealLiePSDMatrix(
        value; name = name, scale = :lie, prior = prior,
        calculate_se = calculate_se, eigenvalue_lower = eigenvalue_lower,
        eigenvalue_upper = eigenvalue_upper, blocks = blocks,
        fix_eigenvalues = fix_eigenvalues
    )
end

"""
    RealSDCorrelationMatrix(value; fix_sds, sd_lower, sd_upper, name, scale, prior, calculate_se)

A symmetric positive-definite covariance matrix whose standard deviations (SDs) can be held fixed or
bounded, with free correlations. The matrix is `Diagonal(ω) * C * Diagonal(ω)`. The optimizer works on
`log(ω[i])` and on `atanh` of the partial correlation of `i` and `j` given the dimensions before `j`,
so every value of the free coordinates gives a valid matrix. A fixed SD is dropped from the optimizer.

Without such a constraint use [`RealPSDMatrix`](@ref), which needs fewer iterations.

`MCMC`, `VI` and `mcmc_refit` do not support `fix_sds` and ignore the bounds, with a warning.

# Arguments
- `value::AbstractMatrix{<:Real}`: initial symmetric positive-definite covariance matrix.

# Keyword Arguments
- `fix_sds = Int[]`: dimensions whose SD `sqrt(value[i, i])` is held fixed.
- `sd_lower`, `sd_upper`: bounds on the SDs (a scalar for all dimensions, or a vector). They default to
  `0.0` and `Inf`. The SDs of `value` must lie within them.
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale::Symbol = :partial_correlation`: reparameterization. Must be in `SD_CORRELATION_SCALES`.
- `prior = Priorless()`: a matrix-variate distribution (e.g. `InverseWishart`) of matching size,
  evaluated on the covariance matrix, or `Priorless()`.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error calculations. Wald and
  profile UQ hold a block with `calculate_se = false` at its estimate, so the standard errors and intervals
  of the other parameters are conditional on it, not marginal.
"""
struct RealSDCorrelationMatrix{T <: Real, MT <: AbstractMatrix{T}} <: AbstractParameterBlock
    name::Symbol
    value::MT
    scale::Symbol
    prior::Any
    calculate_se::Bool
    sd_lower::Vector{Float64}
    sd_upper::Vector{Float64}
    fixed_sds::Vector{Int}
end

function RealSDCorrelationMatrix(
        value::AbstractMatrix{<:Real}; name::Symbol = :unnamed,
        scale::Symbol = :partial_correlation, prior = Priorless(), calculate_se::Bool = false,
        sd_lower = 0.0, sd_upper = Inf, fix_sds = Int[]
    )
    _check_matrix_prior(prior, name, size(value))
    scale in SD_CORRELATION_SCALES ||
        error("Invalid scale for parameter $(name). Expected one of $(SD_CORRELATION_SCALES); got $(scale).")
    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = _validated_psd_value(T.(value), name)
    n = size(v, 1)
    lo, up = _normalize_eig_bounds(sd_lower, sd_upper, n, name, "sd")
    fixed = sort(unique(collect(Int, fix_sds)))
    for i in 1:n
        sd = sqrt(v[i, i])
        lo[i] * (1 - 1.0e-10) <= sd <= up[i] * (1 + 1.0e-10) ||
            error("The initial value of parameter $(name) has SD $(sd) in dimension $(i), outside [sd_lower, sd_upper] = [$(lo[i]), $(up[i])].")
    end
    issubset(fixed, 1:n) || error("fix_sds for $(name) must contain dimensions from 1 to $(n); got $(fixed).")
    return RealSDCorrelationMatrix{T, typeof(v)}(name, v, scale, prior, calculate_se, lo, up, fixed)
end
RealSDCorrelationMatrix(; value, kwargs...) = RealSDCorrelationMatrix(value; kwargs...)

# Blocks whose value is a full covariance matrix.
const _PSDBlock = Union{RealPSDMatrix, RealLiePSDMatrix, RealSDCorrelationMatrix}

"""
    RealDiagonalMatrix(value; name, scale, prior, calculate_se) -> RealDiagonalMatrix

A diagonal positive-definite matrix parameter block, stored as a vector of the
diagonal entries. Useful for diagonal covariance matrices.

In the model blocks the value is the **vector** of diagonal entries, not a matrix. Wrap it
where a covariance matrix is expected: `MvNormal(μ, Diagonal(Ω))`. The bare form
`MvNormal(μ, Ω)` uses the entries as standard deviations, and `@Model` warns about it;
`MvNormal(μ, Diagonal(Ω .^ 2))` is the explicit spelling of that model. The warning does
not cover a value that reaches the distribution through a helper function or an expression.

All diagonal entries must be strictly positive. They are stored and optimized on the
log scale.

# Arguments
- `value`: initial diagonal entries as an `AbstractVector{<:Real}` or a diagonal
  `AbstractMatrix`. If a matrix is provided, off-diagonal entries are ignored with a warning.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale::Symbol = :log`: reparameterization. Must be in `DIAGONAL_SCALES` (`:log`).
- `prior = Priorless()`: `Priorless()`, a multivariate distribution, or a vector of univariate
  distributions matching the number of diagonal entries, or an `n x n` matrix-variate
  distribution evaluated on the diagonal matrix.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct RealDiagonalMatrix{T <: Real, VT <: AbstractVector{T}} <:
    AbstractParameterBlock
    name::Symbol
    value::VT
    scale::Symbol
    prior
    calculate_se::Bool
end

RealDiagonalMatrix(; value, kwargs...) = RealDiagonalMatrix(value; kwargs...)

function RealDiagonalMatrix(
        value::AbstractVector{<:Real}; name::Symbol = :unnamed,
        scale::Symbol = :log, prior = Priorless(), calculate_se::Bool = false
    )
    # A matrix-variate prior is scored on the n x n diagonal matrix (#168).
    prior isa MatrixDistribution ?
        _check_matrix_prior(prior, name, (length(value), length(value))) :
        _check_nn_prior(prior, name, length(value))
    scale in DIAGONAL_SCALES ||
        error("Invalid scale for parameter $(name). Expected one of $(DIAGONAL_SCALES); got $(scale).")
    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = T.(value)
    all(isfinite, v) ||
        error("Invalid diagonal values for parameter $(name). Expected all entries to be finite; got values=$(v).")
    all(v .> 0) ||
        error("Invalid diagonal values for parameter $(name). Expected all entries > 0 for scale :log; got values=$(v).")
    return RealDiagonalMatrix{T, typeof(v)}(name, v, scale, prior, calculate_se)
end

function RealDiagonalMatrix(
        value::AbstractMatrix{<:Real}; name::Symbol = :unnamed,
        scale::Symbol = :log, prior = Priorless(), calculate_se::Bool = false
    )
    diag_only = Diagonal(value)
    if !isapprox(
            Matrix(diag_only), Matrix(value);
            atol = zero(eltype(value)), rtol = zero(eltype(value))
        )
        @warn "RealDiagonalMatrix received a matrix with non-zero off-diagonals for parameter $(name). Using diagonal entries only."
    end
    return RealDiagonalMatrix(
        diag(value); name = name, scale = scale, prior = prior, calculate_se = calculate_se
    )
end

"""
    NNParameters(chain; name, function_name, seed, prior, calculate_se) -> NNParameters

A parameter block that wraps the flattened parameters of a neural-network chain — either a
Lux.jl `Chain` or a SimpleChains.jl `SimpleChain`.

The resulting parameter is optimized as a flat real vector. Inside model blocks
(`@randomEffects`, `@preDifferentialEquation`, `@formulas`) the network is called
as `function_name(input, θ_slice)`, where `θ_slice` is the corresponding slice of
the fixed-effects `ComponentArray`.

# Arguments
- `chain`: the neural-network architecture, either a `Lux.Chain` or a
  `SimpleChains.SimpleChain`. The `SimpleChain` backend is written for small CPU MLPs; its
  `Float64` forward pass does not allocate. It works with every ForwardDiff-based fitting
  method (MLE/MAP/Laplace/FOCEI/SAEM/MCEM/…), but not with `adtype = AutoEnzyme()`, which
  `fit_model` rejects for a `SimpleChain`. SimpleChains' own nested-`Dual` support stops
  short of the depth a Laplace or FOCEI marginal gradient reaches under an implicit ODE
  solver, so deeper element types are evaluated through an equivalent plain-Julia pass over
  the same flat parameters; that covers `TurboDense` and `Activation` chains, and any other
  SimpleChains layer must use a `Lux.Chain` for those fits. Output shape and the call
  convention are identical for both backends, so a `SimpleChain` is a drop-in replacement
  for a `Lux.Chain`.

  The initial parameters of a `Lux.Chain` are converted to `Float64` (Lux initialises in
  `Float32`), so they match the `Float64` covariates and avoid NNlib's slow mixed-precision
  fallbacks. Layer states are built in test mode (`Lux.testmode`): `Dropout` acts as the
  identity and normalisation layers such as `BatchNorm` use their fixed running statistics,
  so the network is a deterministic function. A warning names such layers at construction.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `function_name::Symbol`: the name used to call the network in model blocks.
- `seed::Integer = 0`: random seed for initializing the network parameters.
- `prior = Priorless()`: `Priorless()`, a vector of univariate distributions, or a multivariate
  distribution matching the number of parameters.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct NNParameters{T <: Real, VT <: AbstractVector{T}, C, R} <:
    AbstractParameterBlock
    name::Symbol
    function_name::Symbol
    chain::C
    value::VT
    reconstructor::R
    lower::VT
    upper::VT
    prior
    calculate_se::Bool
end

NNParameters(; chain, kwargs...) = NNParameters(chain; kwargs...)

# Both backends' constructors live in package extensions (NoLimitsLuxExt,
# NoLimitsSimpleChainsExt): the struct is generic in the chain type, only building one
# needs Lux or SimpleChains. Reached only when neither is loaded.
function NNParameters(
        chain; name::Symbol = :unnamed, function_name::Symbol, seed::Integer = 0,
        prior = Priorless(), calculate_se::Bool = false
    )
    # A backend is loaded and still did not match, so the chain type is simply wrong.
    (
        Base.get_extension(@__MODULE__, :NoLimitsLuxExt) !== nothing ||
            Base.get_extension(@__MODULE__, :NoLimitsSimpleChainsExt) !== nothing
    ) &&
        error("Invalid chain for parameter $(name). Expected a `Lux.Chain` or a `SimpleChains.SimpleChain`; got $(typeof(chain)).")
    return error(
        """
        NNParameters (parameter $(name)) needs a network backend: a `Lux.Chain` or a \
        `SimpleChains.SimpleChain`. Both are optional dependencies of NoLimits, so \
        neither is installed or loaded for you.

            using Pkg; Pkg.add("Lux")   # or Pkg.add("SimpleChains")
            using Lux                   # or using SimpleChains

        Load one alongside NoLimits and retry. (Got a chain of type $(typeof(chain)).)"""
    )
end

"""
    NPFParameter(n_input, n_layers; name, seed, init, base_dist, prior, calculate_se) -> NPFParameter

A parameter block for a Normalizing Planar Flow (NPF), enabling flexible non-Gaussian
distributions in `@randomEffects` via `RandomEffect(NormalizingPlanarFlow(ψ); column=:ID)`.

The flow is composed of `n_layers` planar transformations on an `n_input`-dimensional
base distribution. Parameters are stored as a flat real vector.

# Arguments
- `n_input::Integer`: dimensionality of the latent space (typically 1 for scalar random effects).
- `n_layers::Integer`: number of planar flow layers.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `seed::Integer = 0`: random seed for initialization.
- `init::Function`: weight initialization function; defaults to `x -> sqrt(1/n_input) .* x`.
- `base_dist`: base distribution for the flow. Defaults to `MvNormal(zeros(n_input), I)`.
  Can be any continuous multivariate distribution (e.g. `MvTDist(3, zeros(1), ones(1,1))`).
  For ForwardDiff compatibility, `MvNormal` base distributions are automatically re-parameterized
  with the correct element type; other distributions are used as-is.
- `prior = Priorless()`: `Priorless()`, a vector of univariate distributions, or a multivariate
  distribution matching the number of parameters.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct NPFParameter{T <: Real, VT <: AbstractVector{T}, R, BD} <:
    AbstractParameterBlock
    name::Symbol
    n_input::Int
    n_layers::Int
    seed::Int
    init::Function
    value::VT
    reconstructor::R
    base_dist::BD
    lower::VT
    upper::VT
    prior
    calculate_se::Bool
end

NPFParameter(; n_input, n_layers, kwargs...) = NPFParameter(n_input, n_layers; kwargs...)

function NPFParameter(
        n_input::Integer, n_layers::Integer; name::Symbol = :unnamed, seed::Integer = 0,
        init::Function = x -> sqrt((1 / n_input)) .* x, base_dist = nothing,
        weights::Union{AbstractVector, Nothing} = nothing,
        prior = Priorless(), calculate_se::Bool = false
    )
    n_input > 0 ||
        error("Invalid n_input for parameter $(name). Expected n_input > 0; got $(n_input).")
    n_layers > 0 ||
        error("Invalid n_layers for parameter $(name). Expected n_layers > 0; got $(n_layers).")
    d = Int(n_input)
    # Seeded initialization: Bijectors' `PlanarLayer(d, init)` draws w/u/b from the
    # GLOBAL RNG, which made `seed` inert and construction non-reproducible. Draw
    # from Xoshiro(seed) in the same per-layer (w, u, b) order with the same
    # wrapper semantics.
    rng = Xoshiro(seed)
    Ls = [
        PlanarLayer(init(randn(rng, d)), init(randn(rng, d)), init(randn(rng, 1)))
            for _ in 1:Int(n_layers)
    ]
    ts = fchain(Ls)
    flat, reconstructor = Optimisers.destructure(ts)
    T = eltype(flat) <: AbstractFloat ? eltype(flat) : Float64
    if !isnothing(weights)
        length(weights) == length(flat) ||
            error("Provided weights length ($(length(weights))) does not match expected flat parameter length ($(length(flat))) for parameter $(name).")
        let bad = findfirst(!isfinite, weights)
            bad === nothing ||
                error("Invalid weights for parameter $(name) at index $(bad). Expected finite numbers; got $(weights[bad]).")
        end
        v = T.(weights)
    else
        v = T.(flat)
    end
    l = fill(T(-Inf), length(v))
    u = fill(T(Inf), length(v))
    _check_nn_prior(prior, name, length(v))
    resolved_base = isnothing(base_dist) ? MvNormal(zeros(T, d), I) : base_dist
    # The flow layers are sized by n_input; a base of a different dimension used to slip
    # through and only fail when the chain was rebuilt from the flat parameters.
    length(resolved_base) == d ||
        error("Invalid base_dist for parameter $(name). Expected dimension $(d); got $(length(resolved_base)).")
    return NPFParameter{T, typeof(v), typeof(reconstructor), typeof(resolved_base)}(
        name, d, Int(n_layers), Int(seed), init, v,
        reconstructor, resolved_base, l, u, prior, calculate_se
    )
end

"""
    SplineParameters(knots; name, function_name, degree, prior, calculate_se) -> SplineParameters

A parameter block for a B-spline function whose coefficients are optimized as fixed effects.

The number of coefficients is determined by `length(knots) - degree - 1`. All coefficients
are initialized to zero. Inside model blocks the spline is evaluated as
`function_name(x, θ_slice)`.

# Arguments
- `knots::AbstractVector{<:Real}`: B-spline knot vector (including boundary knots). Use
  clamped knots, repeating each boundary knot `degree + 1` times, e.g.
  `vcat(zeros(d), collect(range(0.0, 1.0; length = 4)), ones(d))` for degree `d`. With
  unclamped knots the spline evaluates the partial B-spline sum near either end of the knot
  range, where the basis functions may sum to less than one.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `function_name::Symbol`: the name used to call the spline in model blocks.
- `degree::Integer = 3`: polynomial degree of the B-spline (e.g. `2` for quadratic, `3` for cubic).
- `prior = Priorless()`: `Priorless()`, a vector of univariate distributions, or a multivariate
  distribution matching the number of parameters.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct SplineParameters{T <: Real, VT <: AbstractVector{T}} <:
    AbstractParameterBlock
    name::Symbol
    function_name::Symbol
    knots::Vector{T}
    degree::Int
    value::VT
    lower::VT
    upper::VT
    prior
    calculate_se::Bool
end

SplineParameters(; knots, kwargs...) = SplineParameters(knots; kwargs...)

function SplineParameters(
        knots::AbstractVector{<:Real}; name::Symbol = :unnamed,
        function_name::Symbol, degree::Integer = 3, prior = Priorless(), calculate_se::Bool = false
    )
    degree >= 0 ||
        error("Invalid degree for parameter $(name). Expected degree >= 0; got $(degree).")
    n = length(knots) - Int(degree) - 1
    n > 0 ||
        error("Invalid knots/degree for parameter $(name). Expected length(knots) > degree+1; got length(knots)=$(length(knots)), degree=$(degree).")
    # Knot properties are static, so they are checked here rather than surfacing from
    # inside an AD-typed objective evaluation (#206, #215).
    let bad = findfirst(!isfinite, knots)
        bad === nothing ||
            error("Invalid knots for parameter $(name): knot $(bad) is $(knots[bad]). All knots must be finite.")
    end
    issorted(knots) ||
        error("Invalid knots for parameter $(name): knots must be sorted non-decreasing; got $(knots).")
    first(knots) < last(knots) ||
        error("Invalid knots for parameter $(name): the boundary knots must span a non-empty interval; got [$(first(knots)), $(last(knots))].")
    T = eltype(knots) <: AbstractFloat ? eltype(knots) : Float64
    k = T.(knots)
    v = zeros(T, n)
    l = fill(T(-Inf), n)
    u = fill(T(Inf), n)
    _check_nn_prior(prior, name, n)
    return SplineParameters{T, typeof(v)}(
        name, function_name, collect(k), Int(degree), v, l, u, prior, calculate_se
    )
end
"""
    SoftTreeParameters(input_dim, depth; name, function_name, n_output, seed, prior, calculate_se) -> SoftTreeParameters

A parameter block for a soft decision tree whose parameters are optimized as fixed effects.

The tree takes a real-valued vector of length `input_dim` and produces a vector of
length `n_output`. Parameters are stored as a flat real vector. Inside model blocks
the tree is called as `function_name(x, θ_slice)`.

# Arguments
- `input_dim::Integer`: number of input features.
- `depth::Integer`: depth of the tree (number of internal split levels, between 1 and 20).

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `function_name::Symbol`: the name used to call the tree in model blocks.
- `n_output::Integer = 1`: number of output values.
- `seed::Integer = 0`: random seed for initialization.
- `prior = Priorless()`: `Priorless()`, a vector of univariate distributions, or a multivariate
  distribution matching the number of parameters.
- `calculate_se::Bool = false`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct SoftTreeParameters{T <: Real, VT <: AbstractVector{T}, R} <:
    AbstractParameterBlock
    name::Symbol
    function_name::Symbol
    input_dim::Int
    depth::Int
    n_output::Int
    seed::Int
    value::VT
    reconstructor::R
    lower::VT
    upper::VT
    prior
    calculate_se::Bool
end

SoftTreeParameters(; input_dim, depth, kwargs...) = SoftTreeParameters(input_dim, depth; kwargs...)

function SoftTreeParameters(
        input_dim::Integer, depth::Integer; name::Symbol = :unnamed,
        function_name::Symbol, n_output::Integer = 1, seed::Integer = 0,
        prior = Priorless(), calculate_se::Bool = false
    )
    input_dim > 0 ||
        error("Invalid input_dim for parameter $(name). Expected input_dim > 0; got $(input_dim).")
    depth > 0 ||
        error("Invalid depth for parameter $(name). Expected depth > 0; got $(depth).")
    n_output > 0 ||
        error("Invalid n_output for parameter $(name). Expected n_output > 0; got $(n_output).")

    tree = SoftTree(Int(input_dim), Int(depth), Int(n_output))
    params = init_params(tree, Xoshiro(seed))
    flat, recon = destructure_params(params)
    T = eltype(flat) <: AbstractFloat ? eltype(flat) : Float64
    v = T.(flat)
    l = fill(T(-Inf), length(v))
    u = fill(T(Inf), length(v))
    _check_nn_prior(prior, name, length(v))
    return SoftTreeParameters{T, typeof(v), typeof(recon)}(
        name, function_name, Int(input_dim), Int(depth),
        Int(n_output), Int(seed), v, recon, l, u, prior, calculate_se
    )
end

"""
    ProbabilityVector(value; name, scale, prior, calculate_se) -> ProbabilityVector

A probability vector parameter block: a vector of `k ≥ 2` strictly positive entries
summing to 1. Optimized via the logistic stick-breaking reparameterization, which
maps the simplex to `k-1` unconstrained reals.

# Arguments
- `value::AbstractVector{<:Real}`: initial probability vector. All entries must be
  strictly between 0 and 1 and sum to 1 (within tolerance); if the sum differs by less
  than `atol=1e-6`, the vector is silently normalized. Zero entries are rejected because
  the stick-breaking transform is defined on the open simplex; a structural zero needs a
  fixed vector in `@formulas`.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale::Symbol = :stickbreak`: reparameterization. Must be in `PROBABILITY_SCALES`.
- `prior = Priorless()`: `Priorless()`, a multivariate distribution, or a vector of univariate
  distributions matching the length of the probability vector. A prior that is not defined on the
  simplex, such as a vector of `Beta` distributions, is restricted to it.
- `calculate_se::Bool = true`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct ProbabilityVector{T <: Real, VT <: AbstractVector{T}} <:
    AbstractParameterBlock
    name::Symbol
    value::VT
    scale::Symbol
    prior
    calculate_se::Bool
end

ProbabilityVector(; value, kwargs...) = ProbabilityVector(value; kwargs...)

function ProbabilityVector(
        value::AbstractVector{<:Real};
        name::Symbol = :unnamed,
        scale::Symbol = :stickbreak,
        prior = Priorless(),
        calculate_se::Bool = true
    )
    _check_nn_prior(prior, name, length(value))
    scale in PROBABILITY_SCALES ||
        error("Invalid scale for parameter $(name). Expected one of $(PROBABILITY_SCALES); got $(scale).")
    length(value) >= 2 ||
        error("ProbabilityVector for parameter $(name) requires at least 2 elements; got $(length(value)).")
    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = T.(value)
    all(v .>= 0) ||
        error("All entries of ProbabilityVector for parameter $(name) must be non-negative.")
    s = sum(v)
    atol = T(1.0e-6)
    abs(s - one(T)) <= atol ||
        error("ProbabilityVector for parameter $(name) must sum to 1 (within 1e-6); got sum=$(s).")
    v = v ./ s   # silent normalization
    _check_simplex_interior(name, "initial value", v)
    return ProbabilityVector{T, typeof(v)}(name, v, scale, prior, calculate_se)
end

"""
    DiscreteTransitionMatrix(value; name, scale, prior, calculate_se) -> DiscreteTransitionMatrix

A square row-stochastic matrix parameter block of size `n×n` (`n ≥ 2`). Each row
is a probability vector and is independently reparameterized via the logistic
stick-breaking transform, yielding `n*(n-1)` unconstrained reals.

# Arguments
- `value::AbstractMatrix{<:Real}`: initial row-stochastic matrix. Each entry must be
  strictly between 0 and 1 and each row must sum to 1 (within tolerance); rows are
  silently normalized if needed. Zero entries (structural zeros, absorbing states) are
  rejected because the stick-breaking transform is defined on the open simplex; such a
  matrix needs to be fixed in `@formulas`.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale::Symbol = :stickbreakrows`: reparameterization. Must be in `TRANSITION_SCALES`.
- `prior = Priorless()`: a matrix-variate distribution of matching size, restricted to transition
  matrices, or `Priorless()`. [`MCMC`](@ref) needs `sampler = :bayesvem` for it, and [`VI`](@ref) rejects it.
- `calculate_se::Bool = true`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct DiscreteTransitionMatrix{T <: Real, MT <: AbstractMatrix{T}} <:
    AbstractParameterBlock
    name::Symbol
    value::MT
    scale::Symbol
    prior
    calculate_se::Bool
end

DiscreteTransitionMatrix(; value, kwargs...) = DiscreteTransitionMatrix(value; kwargs...)

function DiscreteTransitionMatrix(
        value::AbstractMatrix{<:Real};
        name::Symbol = :unnamed,
        scale::Symbol = :stickbreakrows,
        prior = Priorless(),
        calculate_se::Bool = true
    )
    _check_matrix_prior(prior, name, size(value))
    scale in TRANSITION_SCALES ||
        error("Invalid scale for parameter $(name). Expected one of $(TRANSITION_SCALES); got $(scale).")
    n, m = size(value)
    n == m ||
        error("DiscreteTransitionMatrix for parameter $(name) must be square; got $(n)×$(m).")
    n >= 2 ||
        error("DiscreteTransitionMatrix for parameter $(name) requires at least 2 states; got $(n).")
    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = T.(value)
    all(v .>= 0) ||
        error("All entries of DiscreteTransitionMatrix for parameter $(name) must be non-negative.")
    row_sums = sum(v; dims = 2)
    atol = T(1.0e-6)
    all(abs.(row_sums .- one(T)) .<= atol) ||
        error("Each row of DiscreteTransitionMatrix for parameter $(name) must sum to 1 (within 1e-6); got row sums=$(vec(row_sums)).")
    v = v ./ row_sums   # silent row-wise normalization
    for i in 1:n
        _check_simplex_interior(name, "initial value in row $(i)", v[i, :])
    end
    return DiscreteTransitionMatrix{T, typeof(v)}(name, v, scale, prior, calculate_se)
end

"""
    ContinuousTransitionMatrix(value; name, scale, prior, calculate_se) -> ContinuousTransitionMatrix

An `n×n` rate matrix (Q-matrix) parameter block for continuous-time Markov chains (`n ≥ 2`).

The Q-matrix has:
- Off-diagonal entries `Q[i,j] > 0` (transition rates from state `i` to state `j`, `i ≠ j`).
- Diagonal entries `Q[i,i] = -∑_{j≠i} Q[i,j]` (rows sum to zero).

The `n*(n-1)` off-diagonal rates are optimized on the log scale (`:lograterows`), mapping
each rate to an unconstrained real via `log`. The diagonal is recomputed from the off-diagonals
and is not an independent free parameter.

# Arguments
- `value::AbstractMatrix{<:Real}`: initial `n×n` Q-matrix. Off-diagonal entries must be
  strictly positive, because the rates are optimized on the log scale; a zero rate throws
  an `ArgumentError` that names the entry `Q[i,j]`. Structural zeros and absorbing states
  need a fixed Q-matrix in `@formulas`. The diagonal is always silently recomputed as
  `-rowsum` of the off-diagonals, so any diagonal values provided in `value` are ignored.

# Keyword Arguments
- `name::Symbol = :unnamed`: parameter name (injected automatically by `@fixedEffects`).
- `scale::Symbol = :lograterows`: reparameterization. Must be in `RATE_MATRIX_SCALES`.
- `prior = Priorless()`: a matrix-variate distribution of matching size, restricted to transition
  matrices, or `Priorless()`. [`MCMC`](@ref) needs `sampler = :bayesvem` for it, and [`VI`](@ref) rejects it.
- `calculate_se::Bool = true`: whether to include this parameter in standard-error calculations. Wald and profile UQ hold a block with
  `calculate_se = false` at its estimate, so the standard errors and intervals of the
  other parameters are conditional on it, not marginal.
"""
struct ContinuousTransitionMatrix{T <: Real, MT <: AbstractMatrix{T}} <:
    AbstractParameterBlock
    name::Symbol
    value::MT
    scale::Symbol
    prior
    calculate_se::Bool
end

ContinuousTransitionMatrix(; value, kwargs...) = ContinuousTransitionMatrix(value; kwargs...)

function ContinuousTransitionMatrix(
        value::AbstractMatrix{<:Real};
        name::Symbol = :unnamed,
        scale::Symbol = :lograterows,
        prior = Priorless(),
        calculate_se::Bool = true
    )
    _check_matrix_prior(prior, name, size(value))
    scale in RATE_MATRIX_SCALES ||
        error("Invalid scale for parameter $(name). Expected one of $(RATE_MATRIX_SCALES); got $(scale).")
    n, m = size(value)
    n == m ||
        error("ContinuousTransitionMatrix for parameter $(name) must be square; got $(n)×$(m).")
    n >= 2 ||
        error("ContinuousTransitionMatrix for parameter $(name) requires at least 2 states; got $(n).")
    T = eltype(value) <: AbstractFloat ? eltype(value) : Float64
    v = T.(value)
    # Validate off-diagonals: must be strictly positive (log rates).
    for i in 1:n
        for j in 1:n
            i == j && continue
            isfinite(v[i, j]) ||
                error("ContinuousTransitionMatrix for parameter $(name): off-diagonal entry Q[$(i),$(j)] must be finite; got $(v[i, j]).")
            v[i, j] >= zero(T) ||
                error("ContinuousTransitionMatrix for parameter $(name): off-diagonal entry Q[$(i),$(j)] must be non-negative; got $(v[i, j]).")
            iszero(v[i, j]) && throw(
                ArgumentError(
                    "ContinuousTransitionMatrix for parameter $(name): off-diagonal entry Q[$(i),$(j)] is zero. The :lograterows transform optimizes the logarithm of each rate, so every off-diagonal rate must be strictly positive; structural zeros and absorbing states need a fixed Q-matrix in @formulas. Use a small positive rate instead."
                )
            )
        end
    end
    # Always recompute diagonal from off-diagonals (diagonal is a derived quantity).
    for i in 1:n
        v[i, i] = -sum(v[i, j] for j in 1:n if j != i)
    end
    return ContinuousTransitionMatrix{T, typeof(v)}(name, v, scale, prior, calculate_se)
end

function _check_scalar_prior(prior, name::Symbol)
    prior isa Union{Priorless, UnivariateDistribution} ||
        throw(ArgumentError("Invalid prior for parameter $(name). Expected Priorless() or a univariate distribution; got $(typeof(prior))."))
    return nothing
end

function _check_matrix_prior(prior, name::Symbol, dims::Tuple{Int, Int})
    prior isa Priorless && return nothing
    prior isa MatrixDistribution ||
        throw(ArgumentError("Invalid prior for parameter $(name). Expected Priorless() or a matrix-variate distribution of size $(dims); got $(typeof(prior))."))
    size(prior) == dims ||
        throw(ArgumentError("Invalid prior for parameter $(name). Expected a matrix-variate distribution of size $(dims); got size $(size(prior))."))
    return nothing
end

# When a parameter declares BOTH a finite lower and upper bound but no prior, default to a
# Uniform prior over those bounds on the natural scale. `explicit` reflects whether the
# bounds were *explicitly* finite, so the EPSILON lower auto-applied for `:log` scale (and
# the implicit (0, 1) of `:logit`) does NOT trigger this. A prior that is already set is
# returned unchanged.
function _default_uniform_prior(prior, explicit::Bool, lower::Real, upper::Real)
    (prior isa Priorless && explicit) || return prior
    return Uniform(lower, upper)
end

# Element-wise version for RealVector: each element with explicitly finite bounds gets a
# Uniform(lower, upper); the remaining elements get an improper flat prior `Flat()`
# (logpdf ≡ 0 over the whole real line). Only triggers when no prior is set and at least one
# element is explicitly bounded; the result is a single multivariate prior of matching length.
# `Flat` is handled by Turing's samplers (NUTS samples it directly and `rand` is defined), so
# it is safe in both MAP and MCMC; being improper, it simply contributes nothing to the log
# posterior for those elements.
function _default_uniform_prior(
        prior, explicit::AbstractVector{Bool},
        lower::AbstractVector, upper::AbstractVector
    )
    (prior isa Priorless && any(explicit)) || return prior
    dists = [explicit[i] ? Uniform(lower[i], upper[i]) : Flat() for i in eachindex(lower)]
    return product_distribution(dists)
end

function _check_nn_prior(prior, name::Symbol, n::Integer)
    prior isa Priorless && return nothing
    univariate_vec = prior isa AbstractVector{<:Distribution} &&
        all(d -> d isa UnivariateDistribution, prior)
    univariate_vec || prior isa MultivariateDistribution ||
        throw(ArgumentError("Invalid prior for parameter $(name). Expected Priorless(), a vector of univariate distributions, or a multivariate distribution, with length $(n); got $(typeof(prior))."))
    length(prior) == n ||
        throw(ArgumentError("Invalid prior for parameter $(name). Expected prior length $(n); got $(length(prior))."))
    return nothing
end
