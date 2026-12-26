# remeasure.jl
# Random-effects measure abstraction for sparse-grid quadrature.
#
# Each subtype of AbstractREMeasure maps the standard-normal reference variable
# z ~ N(0, I) to the RE natural space η = transform(re, z), together with a
# log-correction factor log c(z) that accounts for any mismatch between the
# push-forward measure and the target RE prior.
#
# For GaussianRE (η = μ + Lz), the push-forward of N(0,I) IS the prior exactly,
# so logcorrection = 0 and the GH weights alone account for the prior measure.
#
# For NormalizingPlanarFlow RE (η = F(z), base q0):
#   p(η) * |det J_F(z)| = q0(z) / |det J_F(z)| * |det J_F(z)| = q0(z)
# The Jacobian cancels exactly, so logcorrection = log q0(z) - log N(z;0,I), which is 0
# for the default base N(0,I).

using LinearAlgebra
using Distributions
using Bijectors
using SpecialFunctions: loggamma

# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

abstract type AbstractREMeasure end

"""
    transform(re::AbstractREMeasure, z::AbstractVector) -> η::AbstractVector

Map standard-normal reference variable z → RE natural space η.
Must be ForwardDiff-compatible (non-mutating, no in-place operations on
argument arrays).
"""
function transform end

"""
    logcorrection(re::AbstractREMeasure, z::AbstractVector) -> scalar

Log correction term arising from the change of measure. For GaussianRE this
is zero; for transport maps it carries the log-Jacobian adjustment.
"""
function logcorrection end

# ---------------------------------------------------------------------------
# Phase 1: Gaussian RE measure  (η = μ + L z,  z ~ N(0, I))
# ---------------------------------------------------------------------------

"""
    GaussianRE{T, MT}

Batch-level Gaussian RE measure for Smolyak quadrature.

Fields:
- `μ`:   Concatenated prior means for all free RE levels in the batch, length n_b.
- `L`:   Block-diagonal lower-Cholesky factor (n_b × n_b) assembled from the
         individual per-level Cholesky factors. `LowerTriangular` wrapper.
- `n_b`: Total RE dimension of the batch.

The change of variables b = μ + L z with z ~ N(0,I) reproduces the joint
prior exactly, so the GH weights already account for the prior measure and
no correction factor is needed.
"""
struct GaussianRE{T <: Number, MT <: AbstractMatrix{T}} <: AbstractREMeasure
    μ::Vector{T}
    L::MT
    n_b::Int
end

transform(re::GaussianRE, z::AbstractVector) = re.μ + re.L * z
logcorrection(::GaussianRE, z::AbstractVector) = zero(eltype(z))
Base.eltype(::GaussianRE{T}) where {T} = T

# In-place transform for hot per-node loops (one fresh vector per quadrature node
# otherwise). Equal to `transform` up to rounding (bitwise for n_b = 1, see
# `_node_lmul!`). The generic fallback ignores the buffer.
function transform!(out::AbstractVector, re::GaussianRE, z::AbstractVector)
    _node_lmul!(out, re.L, z)
    out .+= re.μ
    return out
end

# out = L z for a quadrature node z. A plain loop for Float64: BLAS `trmv!` heap-allocates
# its scalar ccall arguments (96 B per node) unless that method was compiled with
# optimization, which depends on the package images loaded (the test suite runs at -O0).
function _node_lmul!(
        out::Vector{Float64}, L::LowerTriangular{Float64, Matrix{Float64}},
        z::AbstractVector{Float64}
    )
    A = parent(L)
    n = length(out)
    (length(z) == n && size(A, 1) == n) || throw(DimensionMismatch("node and factor sizes differ"))
    @inbounds for i in 1:n
        acc = A[i, 1] * z[1]
        for j in 2:i
            acc += A[i, j] * z[j]
        end
        out[i] = acc
    end
    return out
end
_node_lmul!(out::AbstractVector, L, z::AbstractVector) = mul!(out, L, z)
transform!(out::AbstractVector, re::AbstractREMeasure, z::AbstractVector) = transform(
    re, z
)

# Buffer length needed by `transform!` (0 = fallback path, buffer unused).
_transform_buffer_len(re::GaussianRE) = re.n_b
_transform_buffer_len(::AbstractREMeasure) = 0

# ---------------------------------------------------------------------------
# Cholesky helper for Gaussian RE covariances
# ---------------------------------------------------------------------------

# Lower-Cholesky factor of a covariance. PDMat stores the pre-computed Cholesky —
# extract it instead of recomputing (also the Dual-compatible route when `Σ.chol`
# exists). A diagonal covariance (PDiagMat, ScalMat) has the SDs as factor; only a variance
# of 0 gets the jitter, which is not small against the variance of an effect in small units.
# Fallback: jittered Cholesky of the raw matrix; this path fails when θ
# carries ForwardDiff.Dual tags and the covariance was built via PDMat (LAPACK) —
# Phase 2 will add a custom Cholesky rule.
function _lower_chol_from_cov(Σ)
    if Σ isa Distributions.PDMats.PDMat && isdefined(Σ, :chol)
        return Matrix(Σ.chol.L)
    end
    isdiag(Σ) &&
        return Matrix(Diagonal(map(v -> sqrt(iszero(_laplace_value(v)) ? v + 1.0e-12 : v), diag(Σ))))
    Σ_mat = Σ isa AbstractMatrix ? Σ : Matrix(Σ)
    return Matrix(cholesky(Symmetric(Σ_mat + 1.0e-12 * I)).L)
end

# ---------------------------------------------------------------------------
# CompositeRE: general segment-by-segment transform for mixed RE batches
# ---------------------------------------------------------------------------

"""
    CompositeRE{T<:Number} <: AbstractREMeasure

General RE measure for batches that contain a mix of Gaussian and
NormalizingPlanarFlow (NPF) random effects, or pure-NPF batches.

Each free RE level in the batch is assigned a segment function
`segment_fns[k]` that maps `z[ranges[k]] → η_k`.  The full transform
concatenates the per-segment outputs:

    transform(re, z) = vcat(f_1(z[r_1]), f_2(z[r_2]), ..., f_K(z[r_K]))

`logcorrection = 0` unless a flow segment has a non-standard base:
- Gaussian (`f_k(z_k) = μ_k + L_k z_k`): GH weights absorb `N(z_k; 0, I)` exactly.
- NPF (`f_k(z_k) = F_k(z_k)`) with base `N(0,I)`: flow Jacobian cancels prior ratio.
- NPF with another base `q0`: the segment adds `log q0(z_k) - log N(z_k; 0, I)`.

The type parameter `T` tracks the element type of the accumulator (may be a
`ForwardDiff.Dual` when `θ` carries gradient tags).
"""
struct CompositeRE{T <: Number, SF <: Tuple, CF <: Tuple, RG <: Tuple, EG <: Tuple} <: AbstractREMeasure
    # Tuples (not Vector{Any}), so every segment map/correction has a concrete type and
    # `transform`/`logcorrection` compile to straight-line code.
    segment_fns::SF                   # f_k : ℝ^dk → ℝ^dk
    correction_fns::CF                # c_k : ℝ^dk → scalar, or nothing for zero correction
    ranges::RG                        # z-index range (UnitRange{Int}) for each segment
    n_b::Int
    has_correction::Bool              # fast-path flag: false if all corrections are nothing
    unbounded::Bool                   # true iff every RE segment has support ℝ^dk, making
    # b-space mode-centered AGHQ valid; false for bounded-support segments, which are
    # centered in the transport reference space instead (`AdaptiveTransportRE`)
    edges::EG                         # `_power_edge` of each segment, or nothing
end

function CompositeRE{T}(
        segment_fns::Tuple, correction_fns::Tuple, ranges::Tuple,
        n_b::Int, has_correction::Bool, unbounded::Bool,
        edges::Tuple = map(_ -> nothing, ranges)
    ) where {T}
    return CompositeRE{T, typeof(segment_fns), typeof(correction_fns), typeof(ranges), typeof(edges)}(
        segment_fns, correction_fns, ranges, n_b, has_correction, unbounded, edges
    )
end

function transform(re::CompositeRE, z::AbstractVector)
    parts = map((f, r) -> f(z[r]), re.segment_fns, re.ranges)
    return vcat(parts...)
end

# Σ_k c_k(z[r_k]) over the non-`nothing` corrections, unrolled over the tuples.
_composite_corr(::Tuple{}, ::Tuple{}, z, acc) = acc
function _composite_corr(cf::Tuple, rs::Tuple, z, acc)
    c = first(cf)
    acc2 = c === nothing ? acc : acc + c(z[first(rs)])
    return _composite_corr(Base.tail(cf), Base.tail(rs), z, acc2)
end

function logcorrection(re::CompositeRE, z::AbstractVector)
    re.has_correction || return zero(eltype(z))
    return _composite_corr(re.correction_fns, re.ranges, z, zero(eltype(z)))
end

Base.eltype(::CompositeRE{T}) where {T} = T

# ---------------------------------------------------------------------------
# build_re_measure_from_batch: handles Normal, MvNormal, and NormalizingPlanarFlow
# ---------------------------------------------------------------------------

# Base-to-marginal transport Q(Φ(z)). Normal marginals use the exact affine form;
# the generic cdf/quantile roundtrip clamps u away from 0/1 so far quadrature nodes
# (where Φ(z) rounds to exactly 1.0) map to finite values instead of ±Inf.
@inline _marginal_transport(m::Distributions.Normal, z) = m.μ + m.σ * z
@inline function _marginal_transport(m, z)
    u = Distributions.cdf(Distributions.Normal(), z)
    u = clamp(u, floatmin(Float64), prevfloat(1.0))
    return Distributions.quantile(m, u)
end
# These families have a quantile for plain numbers only. Its partials follow from F(x) = u: every
# step with the slope at the values makes one more order of them right.
const _OwnQuantile = Union{Distributions.Gamma, Distributions.Beta, Distributions.TDist}
function _marginal_transport(m::_OwnQuantile, z)
    u = clamp(Distributions.cdf(Distributions.Normal(), z), floatmin(Float64), prevfloat(1.0))
    T = promote_type(Distributions.partype(m), typeof(u))
    T <: ForwardDiff.Dual || return Distributions.quantile(m, u)
    m0 = Base.typename(typeof(m)).wrapper(map(_primal, Distributions.params(m))...; check_args = false)
    x0 = Distributions.quantile(m0, _primal(u))
    x, slope = convert(T, x0), Distributions.pdf(m0, x0)
    slope > 0 || return x
    for _ in 1:_dual_order(T)
        r = exp(_cdf_log(m, x, Val(1))) - u
        x -= (r - _primal(r)) / slope
    end
    return x
end
_marginal_transport(m::Distributions.AffineDistribution{<:Any, Distributions.Continuous, <:_OwnQuantile}, z) =
    m.μ + m.σ * _marginal_transport(m.ρ, m.σ > 0 ? z : -z)

# The random effect `dist` with the level info `info` has support ℝ^d.
function _re_unbounded(dist, info)
    marg = _re_marginals(dist)
    marg === nothing ||
        return all(d -> Distributions.minimum(d) == -Inf && Distributions.maximum(d) == Inf, marg)
    # by value: a Dual scale times Inf has NaN partials, which ForwardDiff's == compares
    dist isa Distributions.ContinuousUnivariateDistribution &&
        return _laplace_value(Distributions.minimum(dist)) == -Inf && _laplace_value(Distributions.maximum(dist)) == Inf
    return dist isa Distributions.MvNormal || (dist isa Distributions.MvLogitNormal && _is_chart(info))
end

"""
    build_re_measure_from_batch(batch_info, θ, const_cache, dm, ll_cache) -> AbstractREMeasure

Construct the batch-level RE measure for sparse-grid quadrature.

- Pure `Normal`/`MvNormal` batches → returns a [`GaussianRE`](@ref) (fast path).
- Any non-Gaussian RE (pure or mixed) → returns a [`CompositeRE`](@ref) where each
  segment uses the appropriate change-of-variables transport.

**Change-of-variables summary (by support):**

*Support ℝ — identity transport T(z) = z:*
- `Normal`/`MvNormal`: correction = 0 (GH weights absorb N(z;0,I) exactly).
- `MvLogitNormal` on a chart-layout batch (`_chart_batch_infos`): the segment is the `d`
  additive-log-ratio coordinates with the inner `MvNormal`, correction = 0. On a
  natural-layout batch it is the softmax transport of the inner normal (`d + 1` slots).
- `TDist(ν)`: correction = logpdf(TDist(ν),z) + z²/2 + log(2π)/2.
- Any `ContinuousUnivariateDistribution` with ℝ support: same formula.

*Support (0,∞) — exp transport T(z) = exp(z):*
- `LogNormal(μ,σ)`: correction = 0 (push-forward of identity-scaled normal IS LogNormal).
- `Gamma(α,θ)`: correction = logpdf(Gamma,exp(z)) + z + z²/2 + log(2π)/2.
- `Exponential(θ)`: same as Gamma(1,θ), correction simplified accordingly.
- `Weibull(α,θ)`: correction = logpdf(Weibull,exp(z)) + z + z²/2 + log(2π)/2.
- Any `ContinuousUnivariateDistribution` with (0,∞) support: same formula.

*Support (a,b) finite — scaled-logistic transport T(z) = a + (b-a)σ(z):*
- `Beta(α,β)`: correction = logpdf(Beta,σ(z)) + log σ(z) + log(1-σ(z)) + z²/2 + log(2π)/2.
- Any `ContinuousUnivariateDistribution` with finite (a,b) support: same formula.

*Flows:*
- `NormalizingPlanarFlow`: correction = 0 (flow Jacobian cancels prior ratio) for the
  default base `N(0, I)`, else `log q0(z) - log N(z; 0, I)` for the base `q0`.

**Generic fallback:** Any `ContinuousUnivariateDistribution` not matched by the explicit
branches above is handled via the generic transport, with `Distributions.logpdf` called
inside the correction closure. ForwardDiff compatibility depends on the distribution's
own logpdf implementation (works for all standard Distributions.jl types).

**ForwardDiff compatibility:** All segment types support Dual θ. `MvNormal` has the
same `PDMat` caveat as `_lower_chol_from_cov`.
"""
function build_re_measure_from_batch(
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        dm::DataModel,
        ll_cache::_LLCache
    )
    n_b = get_n_b(batch_info)
    n_b == 0 &&
        error("build_re_measure_from_batch: batch has n_b == 0 (no free RE levels).")

    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    all_dists = _batch_re_dists(dm, batch_info, θ_re, ll_cache)
    re_cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(re_cache)

    # Accumulators shared with GaussianRE fast path
    μ_segs = Vector{Any}()
    L_diags = Vector{Any}()
    all_ranges = UnitRange{Int}[]
    segment_fns = Any[]
    correction_fns = Any[]
    edges = Any[]
    has_npf = false
    has_correction = false
    all_unbounded = true

    for (ri, re) in enumerate(re_names)
        info = get_re_info(batch_info)[ri]
        isempty(get_levels(get_re_map(info))) && continue
        for (li, _) in enumerate(get_levels(get_re_map(info)))
            dist = getproperty(all_dists[ri][li], re)
            range = get_ranges(info)[li]
            push!(all_ranges, range)

            # ℝ-supported segments allow b-space mode-centered AGHQ: CenteredREMeasure
            # places nodes anywhere in ℝ^n_b and scores them with the prior logpdf at
            # b, so support ℝ is the only requirement (issue #286). Bounded-support
            # segments (LogNormal, Gamma, Beta, ...) are centered in the transport
            # reference space instead (`AdaptiveTransportRE`).
            all_unbounded &= _re_unbounded(dist, info)
            push!(edges, _power_edge(dist))

            if dist isa Distributions.Normal
                μ_k = [Distributions.mean(dist)]
                L_k = reshape([Distributions.std(dist)], 1, 1)
                push!(μ_segs, μ_k)
                push!(L_diags, L_k)
                let μ = μ_k, L = L_k
                    push!(segment_fns, z_k -> μ .+ L * z_k)
                end
                push!(correction_fns, nothing)

            elseif dist isa Distributions.MvNormal
                μ_k = Vector(Distributions.mean(dist))
                L_k = _lower_chol_from_cov(dist.Σ)
                push!(μ_segs, μ_k)
                push!(L_diags, L_k)
                let μ = μ_k, L = L_k
                    push!(segment_fns, z_k -> μ .+ L * z_k)
                end
                push!(correction_fns, nothing)

            elseif dist isa Distributions.MvLogNormal
                # η = exp(μ_log + L*z), z ~ N(0,I).  Push-forward IS MvLogNormal, correction = 0.
                has_npf = true
                d_inner = dist.normal
                μ_k = Vector(Distributions.mean(d_inner))
                L_k = _lower_chol_from_cov(d_inner.Σ)
                push!(μ_segs, μ_k)
                push!(L_diags, L_k)
                let μ = μ_k, L = L_k
                    push!(segment_fns, z_k -> exp.(μ .+ L * z_k))
                end
                push!(correction_fns, nothing)

            elseif dist isa Distributions.MvLogitNormal && _is_chart(info)
                # Chart layout (#509): the segment holds the d ALR coordinates, whose prior
                # is the inner normal; `_build_eta_ind` maps them to the simplex.
                μ_k = Vector(Distributions.mean(dist.normal))
                L_k = _lower_chol_from_cov(dist.normal.Σ)
                push!(μ_segs, μ_k)
                push!(L_diags, L_k)
                let μ = μ_k, L = L_k
                    push!(segment_fns, z_k -> μ .+ L * z_k)
                end
                push!(correction_fns, nothing)

            elseif dist isa Distributions.MvLogitNormal
                # Natural layout (VEM, samplers).
                # MvLogitNormal: length(dist) = d+1 (simplex), inner normal has dim d.
                # z ~ MvNormal(μ, Σ) (d-dim), η = softmax(vcat(μ+L*z, 0)) (d+1-dim simplex).
                has_npf = true
                d_inner = dist.normal
                μ_k = Vector(Distributions.mean(d_inner))
                L_k = _lower_chol_from_cov(d_inner.Σ)
                push!(μ_segs, μ_k)
                push!(L_diags, L_k)
                let μ = μ_k, L = L_k, d = length(μ_k)
                    # The z segment is laid out on the NATURAL simplex dimension d+1 while
                    # the transport needs only d normal coordinates, so `L * z_k` used to
                    # throw a DimensionMismatch (#342). Consume the first d and leave the
                    # trailing coordinate unused.
                    # ponytail: the unused coordinate costs grid nodes, not accuracy — a
                    # Smolyak rule of level L in n dims restricted to a factor that is
                    # constant in one coordinate is exactly the level-L rule in n-1 dims.
                    # Upgrade path: carry reference-space ranges separately from the
                    # natural RE layout (LaplaceRECache.dims / _REInfo.ranges).
                    push!(
                        segment_fns, z_k -> begin
                            u = μ .+ L * view(z_k, 1:d)
                            unnorm = vcat(exp.(u), one(eltype(u)))
                            unnorm ./ sum(unnorm)
                        end
                    )
                end
                push!(correction_fns, nothing)

            elseif dist isa Distributions.LogNormal
                # η = exp(μ_log + σ_log * z), z ~ N(0,1).  The exp transport needs the
                # CompositeRE segment_fn (has_npf); the linear GaussianRE fast path would
                # otherwise apply μ + L z. Push-forward IS LogNormal, correction = 0.
                has_npf = true
                μ_log, σ_log = Distributions.params(dist)
                push!(μ_segs, [μ_log])
                push!(L_diags, reshape([σ_log], 1, 1))
                let μ = μ_log, σ = σ_log
                    push!(segment_fns, z_k -> [exp(μ + σ * z_k[1])])
                end
                push!(correction_fns, nothing)

            elseif dist isa Distributions.Beta
                # η = logistic(z), z ~ N(0,1) reference.
                # p(η) = Beta(α,β); Jacobian = η(1-η).
                # logcorrection = logpdf(Beta(α,β),η) + log η + log(1-η) + z²/2 + log(2π)/2
                has_npf = true   # forces CompositeRE path
                has_correction = true
                α_k, β_k = Distributions.params(dist)
                let a = α_k, b = β_k
                    push!(
                        segment_fns, z_k -> begin
                            T_z = eltype(z_k)
                            [one(T_z) / (one(T_z) + exp(-z_k[1]))]
                        end
                    )
                    push!(
                        correction_fns,
                        z_k -> begin
                            zz = z_k[1]
                            T_z = promote_type(eltype(z_k), typeof(a), typeof(b))
                            p = one(T_z) / (one(T_z) + exp(-convert(T_z, zz)))
                            lp = log(p)
                            lmp = log(one(T_z) - p)
                            (
                                a * lp + b * lmp
                                    -
                                    (loggamma(a) + loggamma(b) - loggamma(a + b))
                                    + zz^2 / 2
                                    + log(convert(T_z, 2π)) / 2
                            )
                        end
                    )
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            elseif dist isa Distributions.Gamma
                # η = exp(z), z ~ N(0,1).  Transport: ℝ → (0,∞).
                # logcorrection = logpdf(Gamma(α,θ), exp(z)) + z + z²/2 + log(2π)/2
                #                = (α-1)z - exp(z)/θ - loggamma(α) - α log θ + z + z²/2 + log(2π)/2
                has_npf = true
                has_correction = true
                α_k, θ_k = Distributions.params(dist)   # shape, scale
                let a = α_k, b = θ_k
                    push!(segment_fns, z_k -> [exp(z_k[1])])
                    push!(
                        correction_fns,
                        z_k -> begin
                            zz = z_k[1]
                            T_z = promote_type(eltype(z_k), typeof(a), typeof(b))
                            η = exp(convert(T_z, zz))
                            (convert(T_z, a) - one(T_z)) * convert(T_z, zz) -
                                η / convert(T_z, b) -
                                loggamma(convert(T_z, a)) -
                                convert(T_z, a) * log(convert(T_z, b)) +
                                convert(T_z, zz) + convert(T_z, zz)^2 / 2 +
                                log(convert(T_z, 2π)) / 2
                        end
                    )
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            elseif dist isa Distributions.Exponential
                # η = exp(z), z ~ N(0,1).  Exponential(θ) = Gamma(1, θ).
                # logcorrection = -exp(z)/θ - log θ + z + z²/2 + log(2π)/2
                has_npf = true
                has_correction = true
                θ_k = Distributions.scale(dist)
                let b = θ_k
                    push!(segment_fns, z_k -> [exp(z_k[1])])
                    push!(
                        correction_fns,
                        z_k -> begin
                            zz = z_k[1]
                            T_z = promote_type(eltype(z_k), typeof(b))
                            η = exp(convert(T_z, zz))
                            -η / convert(T_z, b) - log(convert(T_z, b)) +
                                convert(T_z, zz) + convert(T_z, zz)^2 / 2 +
                                log(convert(T_z, 2π)) / 2
                        end
                    )
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            elseif dist isa Distributions.Weibull
                # η = exp(z), z ~ N(0,1).  Transport: ℝ → (0,∞).
                # logcorrection = logpdf(Weibull(α,θ), exp(z)) + z + z²/2 + log(2π)/2
                #                = log α - α log θ + (α-1)z - (exp(z)/θ)^α + z + z²/2 + log(2π)/2
                has_npf = true
                has_correction = true
                α_k, θ_k = Distributions.params(dist)   # shape, scale
                let a = α_k, b = θ_k
                    push!(segment_fns, z_k -> [exp(z_k[1])])
                    push!(
                        correction_fns,
                        z_k -> begin
                            zz = z_k[1]
                            T_z = promote_type(eltype(z_k), typeof(a), typeof(b))
                            log(convert(T_z, a)) - convert(T_z, a) * log(convert(T_z, b)) +
                                (convert(T_z, a) - one(T_z)) * convert(T_z, zz) -
                                (exp(convert(T_z, zz)) / convert(T_z, b))^convert(T_z, a) +
                                convert(T_z, zz) + convert(T_z, zz)^2 / 2 +
                                log(convert(T_z, 2π)) / 2
                        end
                    )
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            elseif dist isa Distributions.TDist
                # η = z (identity), z ~ N(0,1) reference.  Support: ℝ.
                # logcorrection = logpdf(TDist(ν), z) + z²/2 + log(2π)/2
                #                = loggamma((ν+1)/2) - loggamma(ν/2) - log(νπ)/2
                #                  - (ν+1)/2 * log(1 + z²/ν)  + z²/2 + log(2π)/2
                has_npf = true
                has_correction = true
                ν_k = Distributions.dof(dist)
                let ν = ν_k
                    push!(segment_fns, z_k -> [z_k[1]])
                    push!(
                        correction_fns,
                        z_k -> begin
                            zz = z_k[1]
                            T_z = promote_type(eltype(z_k), typeof(ν))
                            nν = convert(T_z, ν)
                            loggamma((nν + one(T_z)) / 2) - loggamma(nν / 2) -
                                log(nν * convert(T_z, π)) / 2 -
                                (nν + one(T_z)) / 2 * log(one(T_z) + convert(T_z, zz)^2 / nν) +
                                convert(T_z, zz)^2 / 2 + log(convert(T_z, 2π)) / 2
                        end
                    )
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            elseif dist isa Distributions.ContinuousUnivariateDistribution
                # Generic fallback for any continuous univariate distribution.
                # Transport is chosen by support:
                #   ℝ         → identity   (T(z) = z,        log|T'| = 0)
                #   (a,∞)     → shift-exp  (T(z) = a+exp(z), log|T'| = z)
                #   (-∞,b)    → shift-exp  (T(z) = b-exp(z), log|T'| = z)
                #   (a,b) fin → scaled σ   (T(z) = a+(b-a)σ(z), log|T'| = log(b-a)+log σ+log(1-σ))
                # logcorrection = logpdf(dist, T(z)) + log|T'(z)| + z²/2 + log(2π)/2
                # _logpdf_ad: Dual-safe truncation normalizer; otherwise Distributions.jl logpdf
                # for the specific distribution type (works for most built-in types).
                has_npf = true
                has_correction = true
                lo, hi = Distributions.minimum(dist), Distributions.maximum(dist)
                # compared by value, see `_re_unbounded`
                lo_v, hi_v = _laplace_value(lo), _laplace_value(hi)
                if lo_v == -Inf && hi_v == Inf
                    # Identity transport
                    let d = dist
                        push!(segment_fns, z_k -> [z_k[1]])
                        push!(
                            correction_fns,
                            z_k -> begin
                                zz = z_k[1]
                                T_z = eltype(z_k)
                                _logpdf_ad(d, zz) +
                                    convert(T_z, zz)^2 / 2 + log(convert(T_z, 2π)) / 2
                            end
                        )
                    end
                elseif isfinite(lo_v) && hi_v == Inf
                    # Shifted exp transport; a == 0 is the plain exp case.
                    let d = dist, a = lo
                        push!(segment_fns, z_k -> [a + exp(z_k[1])])
                        push!(
                            correction_fns,
                            z_k -> begin
                                zz = z_k[1]
                                T_z = eltype(z_k)
                                η = a + exp(zz)
                                _logpdf_ad(d, η) +
                                    convert(T_z, zz) + convert(T_z, zz)^2 / 2 +
                                    log(convert(T_z, 2π)) / 2
                            end
                        )
                    end
                elseif lo_v == -Inf && isfinite(hi_v)
                    # Mirrored shifted exp transport; same log-Jacobian z.
                    let d = dist, b_hi = hi
                        push!(segment_fns, z_k -> [b_hi - exp(z_k[1])])
                        push!(
                            correction_fns,
                            z_k -> begin
                                zz = z_k[1]
                                T_z = eltype(z_k)
                                η = b_hi - exp(zz)
                                _logpdf_ad(d, η) +
                                    convert(T_z, zz) + convert(T_z, zz)^2 / 2 +
                                    log(convert(T_z, 2π)) / 2
                            end
                        )
                    end
                elseif isfinite(lo_v) && isfinite(hi_v)
                    # Scaled logistic transport
                    let d = dist, a = lo, b_hi = hi
                        push!(
                            segment_fns,
                            z_k -> [a + (b_hi - a) / (1 + exp(-z_k[1]))]
                        )
                        push!(
                            correction_fns,
                            z_k -> begin
                                zz = z_k[1]
                                T_z = eltype(z_k)
                                σz = one(T_z) / (one(T_z) + exp(-convert(T_z, zz)))
                                η = a + (b_hi - a) * σz
                                _logpdf_ad(d, η) +
                                    log(b_hi - a) + log(σz) + log(one(T_z) - σz) +
                                    convert(T_z, zz)^2 / 2 + log(convert(T_z, 2π)) / 2
                            end
                        )
                    end
                else
                    error(
                        "build_re_measure_from_batch: unsupported support for distribution " *
                            "$(typeof(dist)) (lo=$lo, hi=$hi). " *
                            "GHQuadrature supports any interval support with " *
                            "finite or infinite bounds."
                    )
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            elseif dist isa AbstractNormalizingFlow
                has_npf = true
                # push N(0, I) forward through F; `Bijectors.bijector(dist)` is F⁻¹
                bij = _flow_forward(dist)
                let b = bij
                    push!(segment_fns, z_k -> b(z_k))
                end
                # A base q0 other than N(0, I) enters as the density ratio q0(z) / φ(z).
                q0 = _flow_base(dist)
                if _is_std_mvnormal(q0)
                    push!(correction_fns, nothing)
                else
                    has_correction = true
                    let q0 = q0
                        push!(
                            correction_fns,
                            z_k -> Distributions.logpdf(q0, z_k) + sum(abs2, z_k) / 2 +
                                length(z_k) * log(2π) / 2
                        )
                    end
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            elseif _re_marginals(dist) !== nothing
                # Generic multivariate with known marginals (e.g. Copulas.SklarDist):
                # componentwise η_i = Q_i(Φ(z_i)) pushes N(0,I) forward to the product
                # of the marginals, so the correction is exactly the log copula density.
                has_npf = true
                has_correction = true
                let d = dist, ms = _re_marginals(dist)
                    # one number type for all marginals: only some may carry Duals of θ
                    transport = z_k -> collect(
                        promote(ntuple(i -> _marginal_transport(ms[i], z_k[i]), length(ms))...)
                    )
                    push!(segment_fns, transport)
                    push!(
                        correction_fns,
                        z_k -> begin
                            η = transport(z_k)
                            c = _logpdf_ad(d, η) -
                                sum(
                                Distributions.logpdf(ms[i], η[i])
                                    for i in eachindex(ms)
                            )
                            # Far tail nodes can overflow the copula density to
                            # NaN/Inf; drop the node instead of poisoning the sum.
                            isfinite(c) ? c : oftype(c, -Inf)
                        end
                    )
                end
                push!(μ_segs, nothing)
                push!(L_diags, nothing)

            else
                error(
                    "build_re_measure_from_batch: unsupported RE distribution type " *
                        "$(typeof(dist)) for RE '$(re)'. " *
                        "Supported: Normal, MvNormal, MvLogNormal, MvLogitNormal, LogNormal, Beta, " *
                        "NormalizingPlanarFlow, univariate continuous distributions, and " *
                        "multivariate distributions with known marginals (e.g. Copulas.SklarDist)."
                )
            end
        end
    end

    if !has_npf
        # Fast path: all Gaussian → GaussianRE (single matrix multiply)
        T = mapreduce(eltype, promote_type, μ_segs; init = Float64)
        T = mapreduce(eltype, promote_type, L_diags; init = T)
        μ_full = Vector{T}(undef, n_b)
        L_full = zeros(T, n_b, n_b)
        for (range, μ_k, L_k) in zip(all_ranges, μ_segs, L_diags)
            μ_full[range] .= μ_k
            L_full[range, range] = L_k
        end
        return GaussianRE{T, LowerTriangular{T, Matrix{T}}}(
            μ_full, LowerTriangular(L_full), n_b
        )
    end

    # CompositeRE path: determine element type from non-nothing segments + θ_re
    non_nothing_μ = filter(!isnothing, μ_segs)
    non_nothing_L = filter(!isnothing, L_diags)
    T = isempty(non_nothing_μ) ? eltype(θ_re) :
        mapreduce(eltype, promote_type, non_nothing_μ; init = eltype(θ_re))
    T = isempty(non_nothing_L) ? T :
        mapreduce(eltype, promote_type, non_nothing_L; init = T)
    return CompositeRE{T}(
        Tuple(segment_fns), Tuple(correction_fns), Tuple(all_ranges), n_b,
        has_correction, all_unbounded, Tuple(edges)
    )
end

# Base N(0, I) of a flow segment: the push-forward needs no correction.
_is_std_mvnormal(q0) = q0 isa Distributions.AbstractMvNormal &&
    all(iszero, Distributions.mean(q0)) && Distributions.cov(q0) == I

# ---------------------------------------------------------------------------
# CenteredREMeasure: AGHQ measure centered at EBE mode b* with local curvature
# ---------------------------------------------------------------------------

"""
    CenteredREMeasure{T, LT, F} <: AbstractREMeasure

Adaptive Gauss-Hermite Quadrature (AGHQ) measure for a batch of random effects.

Unlike `GaussianRE` (which centers nodes at the prior mean μ), this measure
centers nodes at the empirical-Bayes mode **b***, scaled by
**S**, the lower Cholesky factor of (-H)⁻¹ (S S' = (-H)⁻¹), where H is the Hessian of
log p(b | y, θ) at b*.

The change-of-variables correction is

    logcorrection(z) = log p(b* + Sz | θ) + log|det(S)| + ½‖z‖² + ½d·log(2π)

which accounts for the RE prior density, the Jacobian of the mapping, and
the division by the N(0,I) quadrature measure.

It is zero only when b* and S S' equal the prior mean and covariance. Outside a fit **S** is
shortened where it is more than two prior SDs wide (`bounded` in `build_centered_re_measure`).
"""
struct CenteredREMeasure{T <: Number, LT <: LowerTriangular{T, Matrix{T}}, F} <:
    AbstractREMeasure
    b_star::Vector{T}    # EBE mode (free RE space)
    S::LT           # chol((-H)^{-1}).L, so S*S' = posterior covariance (unless shortened)
    log_det_S::T            # log|det(S)|
    re_prior_logf::F            # closure: b -> Σ_levels log p(b_level | θ)
    n_b::Int
end

transform(re::CenteredREMeasure, z::AbstractVector) = re.b_star + re.S * z
logcorrection(re::CenteredREMeasure, z::AbstractVector) = _logcorrection_at(re, z, transform(re, z))
# `b = transform(re, z)` already computed by the caller (per-node kernel loop); `buf` is
# the node buffer `transform!` wrote.
_logcorrection_at(re::AbstractREMeasure, z::AbstractVector, b) = logcorrection(re, z)
_logcorrection_at(re::AbstractREMeasure, z::AbstractVector, b, buf) = _logcorrection_at(re, z, b)
function _logcorrection_at(re::CenteredREMeasure, z::AbstractVector, b)
    lp = re.re_prior_logf(b)
    # A spread below the rounding of b* puts every node on b*, where the prior does not decay in z.
    # Its density at the exact node needs more digits (compiled only when used).
    if any(k -> _primal(re.S[k, k]) < 1.0e-10 * abs(_primal(re.b_star[k])), eachindex(re.b_star))
        o = big(1.0)
        lp = convert(typeof(lp), Base.invokelatest(re.re_prior_logf, o .* re.b_star .+ re.S * (o .* z)))::typeof(lp)
    end
    return lp + re.log_det_S + 0.5 * sum(abs2, z) + 0.5 * length(z) * log(2π)
end
Base.eltype(::CenteredREMeasure{T}) where {T} = T

function transform!(out::AbstractVector, re::CenteredREMeasure, z::AbstractVector)
    _node_lmul!(out, re.S, z)
    out .+= re.b_star
    return out
end
_transform_buffer_len(re::CenteredREMeasure) = re.n_b

@inline _is_nested_dual(::Type) = false
@inline _is_nested_dual(::Type{<:ForwardDiff.Dual{<:Any, V}}) where {V} = V <: ForwardDiff.Dual

# Batch RE prior log p(b | θ) with the θ-only work (symmetrized θ, prior distributions)
# done once per measure instead of once per quadrature node. Multi-individual batches keep
# all level distributions, also for a single RE and under dual θ (#515); only nested duals
# take the per-call `_shared_re_dists` route (see there).
# Mutable so the measure holds a pointer: an inline DataModel made every dynamically
# dispatched kernel call copy ~1 kB to the heap.
mutable struct _CenteredPriorLogf{D, I, R, C, X, O}
    dm::D
    info::I
    θ_re::R
    cache::C
    tctx::X
    own::O
end
function _CenteredPriorLogf(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache)
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    inds = get_inds(info)
    own = length(inds) == 1 ? _own_re_dists(dm, only(inds), θ_re, cache) : nothing
    shared = length(inds) == 1 ? nothing :
        _is_nested_dual(eltype(θ_re)) ? _shared_re_dists(dm, info, θ_re, cache) :
        _batch_re_dists(dm, info, θ_re, cache)
    tctx = shared === nothing ? nothing : _LaplaceThetaCtx(θ_re, shared, nothing)
    return _CenteredPriorLogf(dm, info, θ_re, cache, tctx, own)
end
@inline (f::_CenteredPriorLogf)(b) =
    _re_free_prior_logf(f.dm, f.info, f.θ_re, b, f.cache; tctx = f.tctx, own = f.own)

# Halve each column s of S until the prior falls by at most 2 on average from b to b ± s, as over
# two SDs of a normal prior. Steps below the rounding of b are left alone.
function _shorten_to_prior!(S::AbstractMatrix, b::AbstractVector, prior_logf)
    p0 = prior_logf(b)
    for s in eachcol(S)
        all(k -> abs(s[k]) <= 1.0e-8 * abs(b[k]), eachindex(b)) && continue
        while 2p0 - prior_logf(b + s) - prior_logf(b - s) > 4
            s ./= 2
        end
    end
    return S
end

"""
    build_centered_re_measure(b_star, batch_info, bi, θu, const_cache, dm, ll_cache; θ_prior, H_star, bounded)

Build a `CenteredREMeasure` for AGHQ, centering the quadrature nodes at `b_star`
and scaling by the inverse Cholesky of the negative log-posterior Hessian at b* (of the
Fisher-information curvature in a batch with a nonsmooth outcome, `_nonsmooth_class` 1).

Returns `nothing` if `-H` is not positive definite (`b_star` is not a mode); no jitter is
added here, `GHQuadrature(scale_fallback = :jitter)` scales such a batch instead.
Ill-conditioning alone is fine — `S` only places the nodes.
The caller handles `nothing`: the `GHQuadrature` objective (via `_ghq_adaptive_measure`)
keeps the prior-centered rule for that batch; `get_loglikelihood_quadrature` uses its
`fallback` Monte Carlo integrator, or throws when none is given.

`θ_prior` supplies the parameters used inside the prior term of the correction. It
defaults to `θu` and only differs on the AD path, where `θu` is the Float64 value
(b*, H and S are built in Float64 and lifted to the Duals by the caller) while
`θ_prior` still carries the `Dual` tags the gradient has to flow through.

`bounded = true` shortens `S` where it is more than two prior SDs wide. Where `-H` nearly
vanishes at `b_star`, every node but the center would otherwise miss the integrand. Not for a
fit, whose gradient assumes `S * S' = (-H)⁻¹`.
"""
function build_centered_re_measure(
        b_star::AbstractVector,
        batch_info::REBatchInfo,
        bi::Int,
        θu::ComponentArray,
        const_cache,
        dm::DataModel,
        ll_cache::_LLCache;
        θ_prior::ComponentArray = θu,
        H_star::Union{Nothing, AbstractMatrix} = nothing,
        bounded::Bool = false
    )
    # Always work in Float64: SAEM stores eb_modes as Float32, and the Hessian
    # computation promotes to Float64 regardless, so T must be Float64.
    b_star = Vector{Float64}(b_star)
    T = Float64
    # A nonsmooth outcome has a data Hessian of 0 almost everywhere, one-sided at a mode on a
    # kink: scale by the FOCEI (Fisher-information) curvature where the batch has one
    # (#468, #665; the GHQ fit lifts the same scale, `_ghq_lift_nonsmooth`).
    # `H_star`: the exact Hessian at b_star (same θu) when the caller already has it.
    H = if _nonsmooth_class(dm, batch_info, θu, b_star, const_cache, ll_cache) == 1
        -Matrix{Float64}(
            _focei_negH_batch(
                dm, batch_info, θu, b_star, const_cache, ll_cache; interaction = true
            )
        )
    elseif H_star !== nothing && size(H_star) == (length(b_star), length(b_star))
        Matrix{Float64}(H_star)
    else
        _laplace_hessian_b(dm, batch_info, θu, b_star, const_cache, ll_cache, nothing, bi)
    end
    # S only places the nodes — the change-of-variables correction compensates any
    # invertible scaling exactly — so the admissibility test is plain definiteness of -H,
    # which is also what `negH_definite_without_jitter` now applies to the Laplace *value*
    # (jitter would let 1/jitter masquerade as a posterior variance there). Rejecting a
    # merely ill-conditioned -H sent well-behaved batches back to the prior-centered rule
    # of issue #98, whose signed sum turns negative, which makes the objective jump to
    # +Inf for those θ (issue #151).
    chol = cholesky(Symmetric(-H); check = false)
    issuccess(chol) || return nothing
    L = chol.L  # lower triangular, L*L' = -H
    # The struct's invariant is S*S' = (-H)^{-1}, which is what whitens the integrand
    # (S'(-H)S = I). That is the lower Cholesky factor of the INVERSE, not inv(L):
    # inv(L) is also lower triangular and has the same determinant, so it kept the
    # Laplace term exact (level 1 has its single node at z = 0, where S is irrelevant)
    # while every multi-node rule integrated a sheared integrand. AGHQ then failed to
    # converge in the quadrature level — on pheno it read 895.9 at level 3 against a
    # true 972.79, and wandered non-monotonically with level.
    Σ = inv(chol)
    cS = cholesky(Symmetric(Σ); check = false)
    issuccess(cS) || return nothing
    S = LowerTriangular(Matrix(cS.L))
    # LAPACK reports success for a matrix with NaN, and `_shorten_to_prior!` would never end.
    all(isfinite, S) || return nothing
    log_det_S = -sum(log, diag(L))  # |det S| = 1/sqrt(det(-H)) either way
    re_prior_logf = _CenteredPriorLogf(dm, batch_info, θ_prior, ll_cache)
    if bounded
        _shorten_to_prior!(S.data, b_star, re_prior_logf)
        log_det_S = sum(log, diag(S))
    end
    return CenteredREMeasure(b_star, S, T(log_det_S), re_prior_logf, get_n_b(batch_info))
end

# ---------------------------------------------------------------------------
# Adaptive rule in the transport reference space (bounded-support REs)
# ---------------------------------------------------------------------------

"""
    AdaptiveTransportRE <: AbstractREMeasure

Mode-centered (adaptive) quadrature for batches whose random effects have bounded
support (LogNormal, Gamma, Beta, ...), where b-space centering is invalid because nodes
would leave the support. The prior transport measure `base` maps the reference variable
u ∈ ℝ^n_b to η = T(u) with correction c(u), so the batch integral is

    ∫ p(y | T(u)) e^{c(u)} φ(u) du.

The nodes are placed at u = û + S x, where û is the mode of the integrand in u-space and
S S' the inverse negative Hessian there. For x ~ N(0, I) the change of variables gives the
correction

    log c̃(x) = c(u) - |u|²/2 + |x|²/2 + log|det S|,

which is exact for any invertible S, so this is the same integral; only the node placement
changes. Centered at the prior (û = 0, S = I) a narrow likelihood bump is missed by the
nodes and the estimate is badly off at any practical level.

`û` and `S` are found in Float64 and lifted to the outer Duals by `_ghq_lift_mode`;
`base` carries the θ-dependence of T and c.
"""
struct AdaptiveTransportRE{M <: AbstractREMeasure, V <: AbstractVector, LT <: LowerTriangular, R <: Real} <: AbstractREMeasure
    base::M
    û::V
    S::LT
    log_det_S::R
    n_b::Int
end

transform(re::AdaptiveTransportRE, x::AbstractVector) = transform(re.base, re.û .+ re.S * x)
function logcorrection(re::AdaptiveTransportRE, x::AbstractVector)
    u = re.û .+ re.S * x
    return _transport_logcorrection(re, x, u)
end
@inline _transport_logcorrection(re::AdaptiveTransportRE, x, u) =
    logcorrection(re.base, u) - sum(abs2, u) / 2 + sum(abs2, x) / 2 + re.log_det_S

# In place for the per-node kernel loop (#515): u = û + S x is formed once, into the node
# buffer, and the correction reads it there.
function transform!(out::AbstractVector, re::AdaptiveTransportRE, x::AbstractVector)
    _node_lmul!(out, re.S, x)
    out .+= re.û
    return transform(re.base, out)
end
_transform_buffer_len(re::AdaptiveTransportRE) = re.n_b
_logcorrection_at(re::AdaptiveTransportRE, x::AbstractVector, b, u) =
    _transport_logcorrection(re, x, u)
Base.eltype(re::AdaptiveTransportRE) = promote_type(eltype(re.base), eltype(re.û))

# log of the u-space integrand of one batch (up to the constant -n_b/2 log 2π):
# Σᵢ ℓᵢ(T(u)) + c(u) - |u|²/2. Generic in eltype(u) for ForwardDiff.
function _transport_logintegrand(
        u::AbstractVector, base::AbstractREMeasure, dm::DataModel, info::REBatchInfo,
        θ_re::ComponentArray, const_cache, ll_cache::_LLCache, tab = nothing
    )
    b = transform(base, u)
    total = logcorrection(base, u) - sum(abs2, u) / 2
    for i in get_inds(info)
        η_i = _build_eta_ind(dm, i, info, b, const_cache, θ_re)
        lli = _loglikelihood_individual(dm, i, θ_re, η_i, ll_cache, _tab_rf(tab, i))
        isfinite(lli) || return oftype(total, -Inf)
        total += lli
    end
    return total
end

# `_transport_logintegrand` as a function of u.
struct _TransportLogf{B, DM, INFO, TH, CC, CA}
    base::B
    dm::DM
    info::INFO
    θ::TH
    const_cache::CC
    cache::CA
end
(f::_TransportLogf)(u) = _transport_logintegrand(u, f.base, f.dm, f.info, f.θ, f.const_cache, f.cache)

# Reference point u with transform(base, u) ≈ b, segment by segment: a warm start for the
# u-space mode from the b-space EB mode. Univariate segments (all bounded transports are
# monotone) use safeguarded Newton/bisection on [-40, 40]; multivariate segments Newton on
# the segment map (one step for the affine Gaussian case). Returns `nothing` on failure.
function _transport_inverse(base::CompositeRE, b::AbstractVector{<:Real})
    u = zeros(Float64, base.n_b)
    for k in eachindex(base.segment_fns)
        r = base.ranges[k]
        f = base.segment_fns[k]
        target = Float64.(b[r])
        if length(r) == 1
            lo, hi = -40.0, 40.0
            # an upper support edge has the decreasing transport b - exp(z) (#619)
            sgn = f([lo])[1] <= f([hi])[1] ? 1.0 : -1.0
            g = x -> sgn * (f([x])[1] - target[1])
            (g(lo) <= 0 <= g(hi)) || return nothing
            x = 0.0
            for _ in 1:100
                gx = g(x)
                abs(gx) <= 1.0e-12 * max(1.0, abs(target[1])) && break
                gx > 0 ? (hi = x) : (lo = x)
                d = ForwardDiff.derivative(g, x)
                xn = d > 0 ? x - gx / d : (lo + hi) / 2
                x = (lo < xn < hi) ? xn : (lo + hi) / 2
            end
            u[first(r)] = x
        else
            x = zeros(Float64, length(r))
            for _ in 1:50
                res = f(x) .- target
                maximum(abs, res) <= 1.0e-12 * max(1.0, maximum(abs, target)) && break
                J = ForwardDiff.jacobian(f, x)
                size(J, 1) == size(J, 2) || return nothing
                step = try
                    J \ res
                catch
                    return nothing
                end
                x .-= step
                all(isfinite, x) || return nothing
            end
            u[r] .= x
        end
    end
    return u
end

"""
    build_adaptive_transport_measure(base, dm, info, θ_val, const_cache, ll_cache; maxiter, gtol)

Find the u-space mode û by Levenberg-Marquardt-damped Newton ascent from u = 0 (value,
gradient and Hessian from one ForwardDiff pass; damping λI added until -H + λI is positive
definite; Armijo backtracking) and return an [`AdaptiveTransportRE`](@ref) around `base`.
`θ_val` is the Float64 parameter vector.

The change of variables is exact for ANY center and invertible scale, so an unconverged
search still yields a valid rule as long as -H is positive definite at the final point -
only the node placement (accuracy) suffers, and a near-mode center is far better than the
prior center. Returns `nothing` only when the integrand is not finite at u = 0 or -H at
the final point is not positive definite; the caller then keeps the prior-centered rule.
"""
function build_adaptive_transport_measure(
        base::AbstractREMeasure, dm::DataModel, info::REBatchInfo,
        θ_val::ComponentArray, const_cache, ll_cache::_LLCache;
        maxiter::Int = 100, gtol::Float64 = 1.0e-8, b_star = nothing
    )
    n = get_n_b(info)
    θ_re = _symmetrize_psd_params(θ_val, get_fixed(get_model(dm)))
    base_val = build_re_measure_from_batch(info, θ_val, const_cache, dm, ll_cache)
    F = u -> _transport_logintegrand(u, base_val, dm, info, θ_re, const_cache, ll_cache)
    # warm start from the b-space EB mode when available (the u-space mode differs from
    # its preimage only by the transport Jacobian term), else from the prior center u = 0
    u0 = (b_star === nothing || !(base_val isa CompositeRE) || length(b_star) != n) ? nothing :
        _transport_inverse(base_val, b_star)
    dr = ForwardDiff.DiffResults.HessianResult(zeros(Float64, n))
    eval! = v -> _fd(ForwardDiff.hessian!, dr, F, v)
    # Damped Newton ascent from u (in place); returns (F(u), converged).
    function ascend!(u)
        local Fu, g, A, C, λ, d, t, slope, moved, Fn
        eval!(u)
        Fu = ForwardDiff.DiffResults.value(dr)
        isfinite(Fu) || return (Fu, false)
        plain = 0
        for _ in 1:maxiter
            g = copy(ForwardDiff.DiffResults.gradient(dr))
            A = -Matrix(ForwardDiff.DiffResults.hessian(dr))
            (all(isfinite, g) && all(isfinite, A)) || break
            maximum(abs, g) <= gtol * max(1.0, abs(Fu)) && return (Fu, true)
            λ = 0.0
            C = cholesky(Symmetric(A); check = false)
            while !issuccess(C)
                λ = λ == 0 ? 1.0e-6 * max(1.0, maximum(abs, A)) : 10λ
                λ > 1.0e12 && break
                C = cholesky(Symmetric(A + λ * I); check = false)
            end
            issuccess(C) || break
            d = C \ g
            t, slope, moved = 1.0, dot(g, d), false
            if λ == 0 && slope / 2 <= 1.0e-8 * max(1.0, abs(Fu))
                # Below the error of an ODE solve a line search only compares noise: at most three
                # plain Newton steps, to the stationarity `_ghq_lift_point` needs for the gradient.
                (maximum(abs, d) <= 1.0e-7 || (plain += 1) > 3) && return (Fu, true)
                u .+= d
                moved = true
            end
            while !moved && t > 1.0e-10
                Fn = F(u .+ t .* d)
                if isfinite(Fn) && Fn >= Fu + 1.0e-4 * t * slope
                    u .+= t .* d
                    moved = true
                    break
                end
                t /= 2
            end
            moved || break
            eval!(u)
            Fu = ForwardDiff.DiffResults.value(dr)
        end
        return (Fu, false)
    end
    warm = u0 !== nothing && all(isfinite, u0) && isfinite(F(u0))
    u = warm ? u0 : zeros(Float64, n)
    Fu, conv = ascend!(u)
    # A warm start at the preimage of a boundary mode (u ≈ -28 for b* ≈ 0) sits on a flat
    # region where Newton stalls (#456): retry from the prior center, keep the better.
    if warm && !conv
        uc = zeros(Float64, n)
        Fc, _ = ascend!(uc)
        if isfinite(Fc) && !(Fc <= Fu)
            u, Fu = uc, Fc
        else
            eval!(u)
        end
    end
    isfinite(Fu) || return nothing   # `dr` holds the derivatives at u
    A = -Matrix(ForwardDiff.DiffResults.hessian(dr))
    all(isfinite, A) || return nothing
    C = cholesky(Symmetric(A); check = false)
    issuccess(C) || return nothing
    cS = cholesky(Symmetric(inv(C)); check = false)
    issuccess(cS) || return nothing
    return AdaptiveTransportRE(
        base, u, LowerTriangular(Matrix(cS.L)), -sum(log, diag(C.L)), n
    )
end

# ---------------------------------------------------------------------------
# Rule split at the kink of a Laplace random effect (#595)
# ---------------------------------------------------------------------------

# log Φc(z) for a Float64 node z, stable in both tails.
_logccdf_std(z::Float64) = z > 0 ? log(erfcx(z / sqrt(2)) / 2) - z^2 / 2 : log(erfc(z / sqrt(2)) / 2)

# u >= 0 with Φc(A + u) = Φc(A) e^lz for A > 0, through log erfcx (no underflow as A grows):
# h(u) = log erfcx((A+u)/√2) - log erfcx(A/√2) - A u - u²/2 - lz is concave and decreasing,
# h' = -√(2/π)/erfcx((A+u)/√2), so Newton from 0 converges monotonically after one step.
# Two final Newton steps in the type of A give the partials.
function _tn_tail(A, lz::Real)
    Av, lv = Float64(_laplace_value(A)), Float64(_laplace_value(lz))
    h(u, a, l) = _logerfcx((a + u) / sqrt(2)) - _logerfcx(a / sqrt(2)) - a * u - u^2 / 2 - l
    dh(u, a) = -sqrt(2 / π) / erfcx((a + u) / sqrt(2))
    u = 0.0
    for _ in 1:200
        Δ = h(u, Av, lv) / dh(u, Av)
        u -= Δ
        abs(Δ) <= 1.0e-15 * (1 + u) && break
    end
    ut = convert(promote_type(typeof(A), typeof(lz)), max(u, 0.0))
    for _ in 1:2
        ut -= h(ut, A, lz) / dh(ut, A)
    end
    return ut
end

# w ~ N(β, 1) truncated to [c, ∞) (`side` 1) or (-∞, c] (`side` -1) as the increasing image of
# a standard normal node z (Φc(w - β) = Φc(c - β) Φc(z) for side 1), and log q(w), its density.
function _tn_map(β, c, side::Int, z::Float64)
    if side == -1
        w, lq = _tn_map(-β, -c, 1, -z)
        return (-w, lq)
    end
    A = c - β
    if _laplace_value(A) > 0
        u = _tn_tail(A, _logccdf_std(z))
        return (c + u, -A * u - u^2 / 2 - log(2π) / 2 - _logerfcx(A / sqrt(2)) + log(2))
    end
    # Φc(A) >= 1/2: p = Φc(A) Φc(z), and 1 - p = Φ(A) + Φc(A) Φ(z) without cancellation
    pA = erfc(A / sqrt(2)) / 2
    p = pA * exp(_logccdf_std(z))
    y = p <= 0.5 ? sqrt(2) * erfcinv(2 * p) :
        -sqrt(2) * erfcinv(2 * (erfc(-A / sqrt(2)) / 2 + pA * exp(_logccdf_std(-z))))
    return (β + y, -y^2 / 2 - log(2π) / 2 - log(pA))
end

# The same for w ~ N(β, 1) truncated to [lo, hi], with q the normal density over its integral:
# Φ(z) ∫_lo^hi q = ∫_lo^w q. For z <= 0 (else mirrored) w = lo + u with u from bracketed
# Newton on the log of both sides (concave in u) and two final steps in the type of the
# bounds; short u take the expansion of the integral at lo, which needs no difference of
# nearly equal bounds.
function _tn_map(β, lo, hi, z::Float64)
    isinf(hi) && return isinf(lo) ? (β + z, oftype(β, -z^2 / 2 - log(2π) / 2)) : _tn_map(β, lo, 1, z)
    isinf(lo) && return _tn_map(β, hi, -1, z)
    if z > 0
        w, lq = _tn_map(-β, -hi, -lo, -z)
        return (-w, lq)
    end
    lq0(t, b) = b * t - t^2 / 2 - log(2π) / 2
    lZ = _edge_logint(lo, hi, β)
    lp = _logccdf_std(-z)
    A = lo - β
    u = exp(lp + lZ - lq0(lo, β))
    if _laplace_value(u) * (1 + abs(_laplace_value(A))) <= 1.0e-6
        w = lo + u * (1 + A * u / 2)
        return (w, lq0(w, β) - lZ)
    end
    h(t, l, b, Z) = _edge_logint(l, t, b) - Z - lp
    dh(t, l, b) = exp(lq0(t, b) - _edge_logint(l, t, b))
    lv, βv, Zv = Float64(_laplace_value(lo)), Float64(_laplace_value(β)), Float64(_laplace_value(lZ))
    u0, u1 = 0.0, Float64(_laplace_value(hi)) - lv
    uv = min(u1, inv(max(_laplace_value(A), inv(u1)))) * exp(lp)
    for _ in 1:200
        hv = h(lv + uv, lv, βv, Zv)
        hv > 0 ? (u1 = uv) : (u0 = uv)
        un = uv - hv / dh(lv + uv, lv, βv)
        u0 < un < u1 || (un = (u0 + u1) / 2)
        done = abs(un - uv) <= 1.0e-15 * (abs(lv) + uv)
        uv = un
        done && break
    end
    w = lo + uv
    for _ in 1:2
        w -= h(w, lo, β, lZ) / dh(w, lo, β)
    end
    return (w, lq0(w, β) - lZ)
end

"""
    KinkSplitRE <: AbstractREMeasure

One piece of the rule split at the kinks of `Distributions.Laplace` random effects (#595),
truncated ones included (#607): coordinate `π[k]`, k <= K, lies between `lo[k]` and `hi[k]`,
counted from the center `x`: its location μ_k on one side, ±Inf or a support edge on the
other. With S S' = (-H)⁻¹ (H at x) factorized in the
order `π` (kink coordinates first) and b = x + S w, the expansion of log f on this piece is
log f(x) + Σ_k β_k w_k - |w|²/2, with β = S' g of the branch slopes g. The nodes map z to w
sequentially: w_k ~ N(β_k, 1) truncated to the interval of the piece given w_1..w_{k-1}, the
other coordinates w_k = z_k. The correction log p(b | θ) + log|det S| - log q(w) makes this
an exact change of variables; for K = 1 the rule is exact for an integrand equal to the
expansion. The pieces of a batch sum to its integral ([`_KinkSplitREs`](@ref)).
"""
struct KinkSplitRE{T <: Number, F} <: AbstractREMeasure
    x::Vector{T}
    S::Matrix{T}        # lower triangular, rows/columns in the order π
    π::Vector{Int}
    K::Int
    lo::Vector{T}
    hi::Vector{T}
    β::Vector{T}
    support::Vector{NTuple{2, Float64}}   # natural-scale range of b[π[k]]
    log_det_S::T
    re_prior_logf::F
    n_b::Int
end
Base.eltype(::KinkSplitRE{T}) where {T} = T
_transform_buffer_len(re::KinkSplitRE) = re.n_b

# w(z) into `w`, and log q(w).
function _kink_w!(w::AbstractVector, re::KinkSplitRE, z::AbstractVector)
    S = re.S
    lq = zero(eltype(w))
    for k in 1:(re.K)
        lo, hi = re.lo[k], re.hi[k]
        for l in 1:(k - 1)
            isinf(lo) || (lo -= S[k, l] * w[l])
            isinf(hi) || (hi -= S[k, l] * w[l])
        end
        isinf(lo) || (lo /= S[k, k])
        isinf(hi) || (hi /= S[k, k])
        wk, lqk = _tn_map(re.β[k], lo, hi, Float64(z[k]))
        w[k] = wk
        lq += lqk
    end
    for k in (re.K + 1):(re.n_b)
        w[k] = z[k]
        lq += -z[k]^2 / 2 - log(2π) / 2
    end
    return lq
end

function _kink_b(re::KinkSplitRE, w::AbstractVector)
    t = LowerTriangular(re.S) * w
    b = copy(re.x)
    for i in eachindex(re.π)
        b[re.π[i]] += t[i]
    end
    for k in 1:(re.K)   # rounding must not leave the support
        j = re.π[k]
        v = _laplace_value(b[j])
        b[j] += clamp(v, re.support[k]...) - v
    end
    return b
end

function transform!(out::AbstractVector, re::KinkSplitRE, z::AbstractVector)
    _kink_w!(out, re, z)
    return _kink_b(re, out)
end
transform(re::KinkSplitRE, z::AbstractVector) = transform!(similar(re.x), re, z)
function logcorrection(re::KinkSplitRE, z::AbstractVector)
    w = similar(re.x)
    lq = _kink_w!(w, re, z)
    return re.re_prior_logf(_kink_b(re, w)) + re.log_det_S - lq
end
_logcorrection_at(re::KinkSplitRE, z::AbstractVector, b, w) =
    re.re_prior_logf(b) + re.log_det_S - _kink_w!(similar(re.x), re, z)

"""
    _KinkSplitREs <: AbstractREMeasure

The 2^K pieces ([`KinkSplitRE`](@ref)) of a batch whose mode is within 8.3 posterior SD of
the kinks of K `Distributions.Laplace` random effects; the batch integral is their sum. A
truncated Laplace with its kink farther away has one piece, its support.
"""
struct _KinkSplitREs{M <: AbstractREMeasure} <: AbstractREMeasure
    pieces::Vector{M}
end
Base.eltype(re::_KinkSplitREs) = eltype(first(re.pieces))

# τ >= 0 with ∫_τ^∞ q = e^lz ∫_0^∞ q for q = N(β, 1), lz <= 0.
function _tn_upper(β, lz)
    _laplace_value(β) < 0 && return _tn_tail(-β, lz)
    pA = erfc(-β / sqrt(2)) / 2
    p = pA * exp(lz)
    return β + (
        _laplace_value(p) <= 0.5 ? sqrt(2) * erfcinv(2 * p) :
            -sqrt(2) * erfcinv(2 * (erfc(β / sqrt(2)) / 2 - pA * expm1(lz)))
    )
end

# log ∫ φ(τ) exp(β τ) dτ over both sides of a kink at 0, with slope βu above and βl below it.
_kink_logmass(βu, βl) =
    _edge_lse((_edge_logint(zero(βu), oftype(βu, Inf), βu), _edge_logint(oftype(βl, -Inf), zero(βl), βl)))

# The normal node z mapped to the density proportional to φ(τ) exp(β τ) with these slopes:
# τ and its log density.
function _kink_map(βu, βl, z::Float64)
    lu = _edge_logint(zero(βu), oftype(βu, Inf), βu)
    ll = _edge_logint(oftype(βl, -Inf), zero(βl), βl)
    lt = _edge_lse((lu, ll))
    below = _logccdf_std(-z) < _laplace_value(ll - lt)
    τ = below ? -_tn_upper(-βl, _logccdf_std(-z) + lt - ll) : _tn_upper(βu, _logccdf_std(z) + lt - lu)
    return τ, (below ? βl : βu) * τ - τ^2 / 2 - log(2π) / 2 - lt
end

"""
    KinkCondRE <: AbstractREMeasure

One piece of the conditional rule for batches with two or more Laplace random effects (#595).
The coordinates `L` are Laplace random effects that are conditionally independent given the
others, `C`: for the second-order expansion of the log joint density at x, each has a
one-dimensional conditional density with a kink at `μ`, so its node is mapped through both
sides of the kink (`_kink_map`) and needs no piece of its own. `piece` places the coordinates
`C` by their marginal density under the same expansion (`_KinkMarginal`), split at their own
kinks. This is an exact change of variables, like [`KinkSplitRE`](@ref).
"""
struct KinkCondRE{T <: Number, P <: KinkSplitRE, M, F} <: AbstractREMeasure
    piece::P
    marginal::M
    ldS::T
    re_prior_logf::F
    n_b::Int
end
Base.eltype(::KinkCondRE{T}) where {T} = T
_transform_buffer_len(re::KinkCondRE) = re.n_b + 1   # the last entry holds log|det S| - log q

# The log density of the coordinates C (up to a constant) after integrating the coordinates L
# out of the expansion: gC' a - a' PCC a / 2 + Σ_i log ∫ (...) dτ_i at a = c - xC, with slope
# G_i = gL_i - PLC[i, :]' a of the smooth part at the kink of i, posterior SD s_i given C, and
# the Laplace densities with location μC and inverse scale rC (0: none) of C itself. `pcs[i]`:
# the pieces of the log density of i around μ_i for a truncated or mixture distribution
# (laplace_nest.jl), empty for a Laplace distribution with inverse scale r_i.
struct _KinkMarginal{T <: Number}
    C::Vector{Int}
    L::Vector{Int}
    xC::Vector{T}
    gC::Vector{T}
    PCC::Matrix{T}
    PLC::Matrix{T}
    gL::Vector{T}
    μ::Vector{T}
    r::Vector{T}
    s::Vector{T}
    μC::Vector{T}
    rC::Vector{T}
    pcs::Vector{Vector{_NestPiece{T}}}
    support::Vector{NTuple{2, Float64}}   # range of b[L[i]]
end
_kink_slope(m::_KinkMarginal, i, a) =
    m.gL[i] - sum(m.PLC[i, k] * a[k] for k in eachindex(a); init = zero(eltype(m.gL)))
_logfb_ctx(m::_KinkMarginal) = m.xC
function (m::_KinkMarginal)(c)
    a = c .- m.xC
    out = dot(m.gC, a) - dot(a, m.PCC * a) / 2
    for k in eachindex(c)
        iszero(m.rC[k]) || (out -= m.rC[k] * abs(c[k] - m.μC[k]))
    end
    for i in eachindex(m.L)
        G = _kink_slope(m, i, a)
        out += isempty(m.pcs[i]) ? _kink_logmass(m.s[i] * (G - m.r[i]), m.s[i] * (G + m.r[i])) :
            _nest_leaf(m.pcs[i], G, inv(m.s[i]^2)) - log(m.s[i]) - log(2π) / 2
    end
    return out
end
# The node z on the conditional density of leaf i with slope G: the offset from μ_i and its log
# density in units of s_i.
function _kink_leaf_map(m::_KinkMarginal, i, G, z::Float64)
    if isempty(m.pcs[i])
        τ, lq = _kink_map(m.s[i] * (G - m.r[i]), m.s[i] * (G + m.r[i]), z)
        return m.s[i] * τ, lq
    end
    t, lq = _nest_map(m.pcs[i], G, inv(m.s[i]^2), z)
    return t, lq + log(m.s[i])
end
# b with its value moved into the range r: rounding must not leave the support.
_kink_inside(b, r::NTuple{2, Float64}) = (v = _laplace_value(b); r[1] <= v <= r[2] ? b : b + (clamp(v, r...) - v))

function transform!(out::AbstractVector, re::KinkCondRE, z::AbstractVector)
    m, p = re.marginal, re.piece
    b = similar(out, re.n_b)
    corr = re.ldS
    w = similar(out, length(m.C))
    if !isempty(m.C)
        corr -= _kink_w!(w, p, z[m.C[p.π]])
        w = _kink_b(p, w)
        b[m.C] .= w
        w .-= m.xC
    end
    for i in eachindex(m.L)
        G = _kink_slope(m, i, w)
        t, lq = _kink_leaf_map(m, i, G, Float64(z[m.L[i]]))
        b[m.L[i]] = _kink_inside(m.μ[i] + t, m.support[i])
        corr -= lq
    end
    out[end] = corr
    return b
end
transform(re::KinkCondRE, z::AbstractVector) = transform!(Vector{eltype(re)}(undef, re.n_b + 1), re, z)
_logcorrection_at(re::KinkCondRE, z::AbstractVector, b, out) = re.re_prior_logf(b) + out[end]
function logcorrection(re::KinkCondRE, z::AbstractVector)
    out = Vector{eltype(re)}(undef, re.n_b + 1)
    return _logcorrection_at(re, z, transform!(out, re, z), out)
end

"""
    KinkSeqRE <: AbstractREMeasure

Rule for batches in which more kinks are coupled than can be split jointly (#595), e.g. crossed
Laplace random effects. The coordinates `order` are placed one after the other: t = b - o of
coordinate i has the density proportional to exp(G_i t - P_i t²/2 + pieces_i(t)) with slope
G_i = G[i] - Σ_{a<i} B[i, a] t_a. This is the conditional density given the earlier coordinates
under the second-order expansion of the log joint density, with a Gaussian in place of the kinked
densities of the later ones (`_kink_sites`). Its own kink and edges stay exact, and the
correction makes the rule an exact change of variables.
"""
struct KinkSeqRE{T <: Number, F} <: AbstractREMeasure
    order::Vector{Int}
    o::Vector{T}
    pcs::Vector{Vector{_NestPiece{T}}}
    support::Vector{NTuple{2, Float64}}
    P::Vector{T}
    G::Vector{T}
    B::Matrix{T}
    re_prior_logf::F
end
Base.eltype(::KinkSeqRE{T}) where {T} = T
_transform_buffer_len(re::KinkSeqRE) = length(re.order) + 1   # the last entry holds -log q
function transform!(out::AbstractVector, re::KinkSeqRE, z::AbstractVector)
    n = length(re.order)
    b, lq = similar(out, n), zero(eltype(out))
    for i in 1:n
        G = re.G[i]
        for a in 1:(i - 1)
            G -= re.B[i, a] * out[a]
        end
        zi = Float64(z[re.order[i]])
        if isempty(re.pcs[i])
            out[i] = G / re.P[i] + zi / sqrt(re.P[i])
            lq += (log(re.P[i]) - log(2π) - zi^2) / 2
        else
            t, l = _nest_map(re.pcs[i], G, re.P[i], zi)
            out[i] = t
            lq += l
        end
        b[re.order[i]] = _kink_inside(re.o[i] + out[i], re.support[i])
    end
    out[end] = -lq
    return b
end
transform(re::KinkSeqRE, z::AbstractVector) = transform!(Vector{eltype(re)}(undef, length(re.order) + 1), re, z)
_logcorrection_at(re::KinkSeqRE, z::AbstractVector, b, out) = re.re_prior_logf(b) + out[end]
function logcorrection(re::KinkSeqRE, z::AbstractVector)
    out = Vector{eltype(re)}(undef, length(re.order) + 1)
    return _logcorrection_at(re, z, transform!(out, re, z), out)
end

"""
    KinkNestRE <: AbstractREMeasure

Rule for batches with several coupled kinks or support edges whose second-order expansion is a
nested integral (laplace_nest.jl), e.g. individuals nested in sites (#595, #607, #618). Each node
is mapped through the conditional distribution functions of the expansion with its exact kinked
densities: the coordinates `R` along the tree `nodes`, then the Gaussian ones `N` given them. The
correction is the log ratio of the joint density to the expansion, constant if the outcome is
Gaussian with a linear mean. `cdfs` and `memo` keep values that several nodes share.
"""
struct KinkNestRE{T <: Number, P <: _NestProblem{T}, F} <: AbstractREMeasure
    p::P
    nodes::Vector{_NestNode}
    R::Vector{Int}
    N::Vector{Int}
    o::Vector{T}
    support::Vector{NTuple{2, Float64}}
    xN::Vector{T}   # mean of N at t = 0
    B::Matrix{T}    # and its slope in t
    U::Matrix{T}    # b_N = mean + U z_N
    ldU::T
    re_prior_logf::F
    cdfs::Dict{Tuple{Int, Vector{Float64}}, Any}
    memo::Dict{Tuple{Int, Vector{Float64}}, NTuple{2, T}}
end
Base.eltype(::KinkNestRE{T}) where {T} = T
_transform_buffer_len(re::KinkNestRE) = length(re.R) + length(re.N) + 1   # the last entry holds -log q
function _kink_nest_place!(ts, re::KinkNestRE{T}, nd::_NestNode, z) where {T}
    v = nd.v
    za = Float64[z[re.R[a]] for a in nd.anc]
    t, lq = get!(re.memo, (v, push!(copy(za), z[re.R[v]]))) do
        G = _nest_slope(re.p, nd, ts)
        isempty(nd.kids) && return _nest_map(re.p.pcs[v], G, re.p.Q[v, v], Float64(z[re.R[v]]))
        c = get!(() -> _nest_cdf(re.p, nd, ts, G), re.cdfs, (v, za))
        c === nothing && return (zero(T), convert(T, NaN))
        return _nest_quantile(c, Float64(z[re.R[v]]))
    end
    ts[v] = t
    for k in nd.kids
        lq += _kink_nest_place!(ts, re, k, z)
    end
    return lq
end
function transform!(out::AbstractVector, re::KinkNestRE{T}, z::AbstractVector) where {T}
    ts, b = zeros(T, length(re.R)), similar(out, length(out) - 1)
    lq = -re.ldU - length(re.N) * log(2π) / 2
    for nd in re.nodes
        lq += _kink_nest_place!(ts, re, nd, z)
    end
    for (k, j) in enumerate(re.R)
        b[j] = _kink_inside(re.o[k] + ts[k], re.support[k])
    end
    if !isempty(re.N)
        zN = z[re.N]
        b[re.N] = re.xN + re.B * ts + re.U * zN
        lq -= sum(abs2, zN) / 2
    end
    out[end] = -lq
    return b
end
transform(re::KinkNestRE, z::AbstractVector) = transform!(Vector{eltype(re)}(undef, _transform_buffer_len(re)), re, z)
_logcorrection_at(re::KinkNestRE, z::AbstractVector, b, out) = re.re_prior_logf(b) + out[end]
function logcorrection(re::KinkNestRE, z::AbstractVector)
    out = Vector{eltype(re)}(undef, _transform_buffer_len(re))
    return _logcorrection_at(re, z, transform!(out, re, z), out)
end

# One piece of the split rule in the reference space of a transport (`_ghq_kink_transport`):
# `piece` places u, with `_TransportPriorLogf` as its prior term, and b = T(u).
struct _KinkTransportRE{P <: AbstractREMeasure, M <: CompositeRE} <: AbstractREMeasure
    piece::P
    base::M
end
Base.eltype(re::_KinkTransportRE) = promote_type(eltype(re.piece), eltype(re.base))
_transform_buffer_len(re::_KinkTransportRE) = _transform_buffer_len(re.piece)
transform(re::_KinkTransportRE, z::AbstractVector) = transform(re.base, transform(re.piece, z))
transform!(out::AbstractVector, re::_KinkTransportRE, z::AbstractVector) =
    transform(re.base, transform!(out, re.piece, z))
logcorrection(re::_KinkTransportRE, z::AbstractVector) = logcorrection(re.piece, z)

# log of the random-effect density in u, e^{c(u)} φ(u).
struct _TransportPriorLogf{M <: CompositeRE}
    base::M
end
(f::_TransportPriorLogf)(u) = logcorrection(f.base, u) - sum(abs2, u) / 2 - length(u) * log(2π) / 2

# `base` with the identity instead of the logistic map on the segments of truncated Laplace
# random effects (`ds`: coordinate => distribution), whose kink and edges are split explicitly.
function _kink_transport_base(base::CompositeRE{T}, ds::AbstractDict) where {T}
    isempty(ds) && return base
    own(r) = length(r) == 1 ? get(ds, first(r), nothing) : nothing
    seg = map((f, r) -> own(r) === nothing ? f : (z -> [z[1]]), base.segment_fns, base.ranges)
    cor = map(base.correction_fns, base.ranges) do c, r
        d = own(r)
        d === nothing ? c : (z -> _logpdf_ad(d, z[1]) + z[1]^2 / 2 + log(2π) / 2)
    end
    return CompositeRE{T}(seg, cor, base.ranges, base.n_b, true, false)
end

# ---------------------------------------------------------------------------
# Pre-validation: check all RE distributions are supported
# ---------------------------------------------------------------------------

"""
    _AD_INCOMPATIBLE_RE_TYPES

Continuous univariate `Distributions.jl` types whose `logpdf` is a `ccall` into the
Rmath C library (`StatsFuns.RFunctions`), so it converts its argument to `Float64`
and cannot be differentiated by ForwardDiff. Random effects with these distributions
are rejected up front by the AD-based marginal estimators.
"""
const _AD_INCOMPATIBLE_RE_TYPES = (
    :NoncentralT, :NoncentralF, :NoncentralChisq, :NoncentralBeta, :StudentizedRange,
)

"""
    _validate_re_ad_compatible(dm::DataModel, method_label::AbstractString)

Throw an `ArgumentError` if any random effect uses a distribution whose `logpdf` is
not ForwardDiff-compatible (see [`_AD_INCOMPATIBLE_RE_TYPES`](@ref)). Without this the
failure surfaces deep in the AD path as an opaque `MethodError: no method matching
Float64(::ForwardDiff.Dual{...})` (issue #247). `names`: the random effects to check.
"""
function _validate_re_ad_compatible(
        dm::DataModel, method_label::AbstractString,
        names = keys(get_re_types(get_random(get_model(dm))))
    )
    re_t = get_re_types(get_random(get_model(dm)))
    bad = [n for (n, dtype) in Base.pairs(re_t) if n in names && dtype in _AD_INCOMPATIBLE_RE_TYPES]
    isempty(bad) && return nothing
    types_str = join([string(re_t[n]) for n in bad], ", ")
    throw(
        ArgumentError(
            "$(method_label) cannot use random effect(s) $(join(string.(bad), ", ")) " *
                "with distribution type(s) $(types_str): their `Distributions.logpdf` " *
                "calls the Rmath C library, which is not ForwardDiff-compatible. " *
                "Use a derivative-free sampler (SAEM/MCMC) or a different random-effect " *
                "distribution."
        )
    )
end

# Random effects with at least one level that is not fixed through `constants_re`.
function _free_re_names(dm::DataModel, infos)
    cache = get_laplace_cache(get_re_group_info(dm))
    cache === nothing && return Symbol[]
    return Symbol[
        re for (ri, re) in enumerate(get_re_names(cache))
            if any(info -> !isempty(get_ranges(get_re_info(info)[ri])), infos)
    ]
end

const _DISCRETE_RE_TYPES = (
    :Bernoulli, :Binomial, :Categorical, :DiscreteUniform, :Geometric,
    :Hypergeometric, :NegativeBinomial, :Poisson, :Skellam, :Multinomial,
    :CategoricalLogits, :CategoricalLogitsSequence,
)

# Every estimator except MCMC treats random effects as continuous (inner modes, Gaussian
# proposals, quadrature), so a discrete RE distribution gives a meaningless fit.
function _validate_re_continuous(dm::DataModel, method_label::AbstractString)
    re_t = get_re_types(get_random(get_model(dm)))
    bad = [name for (name, dtype) in Base.pairs(re_t) if dtype in _DISCRETE_RE_TYPES]
    isempty(bad) && return nothing
    types_str = join([string(re_t[n]) for n in bad], ", ")
    throw(
        ArgumentError(
            "$(method_label) does not support discrete random-effect distributions: " *
                "$(join(string.(bad), ", ")) (type(s): $(types_str)). Random effects must " *
                "have continuous support."
        )
    )
end

"""
    _ghq_validate_re_distributions(dm::DataModel, method_label = "GHQuadrature", infos = nothing)

Throw an informative error if the model contains random effects whose
distribution type cannot be handled by GHQuadrature (or VEM, which uses the same
transport maps).

GHQuadrature supports all `ContinuousUnivariateDistribution` types (via explicit
or generic transport maps) plus `MvNormal`, `MvLogNormal`, `MvLogitNormal`, and
`NormalizingPlanarFlow`. Discrete distributions and unsupported multivariate
types are rejected here.

Called once at the start of `_fit_model(::GHQuadrature, ...)` and `_fit_model(::VEM, ...)`
before any expensive computation, and by `ghq_marginal` and `get_loglikelihood_quadrature`
with the batches `infos`: a random effect without a free level there is not integrated and
not checked.
"""
function _ghq_validate_re_distributions(
        dm::DataModel, method_label::AbstractString = "GHQuadrature", infos = nothing
    )
    _check_re_correlation(dm, method_label)
    re = get_random(get_model(dm))
    re_t = get_re_types(re)
    isempty(re_t) && return
    checked = infos === nothing ? collect(keys(re_t)) : _free_re_names(dm, infos)
    _validate_re_ad_compatible(dm, method_label, checked)

    # Distributions known to be unsupported (discrete or multivariate non-Gaussian).
    # Continuous univariate distributions not in this list are handled by the
    # generic fallback in build_re_measure_from_batch.
    explicitly_unsupported = (_DISCRETE_RE_TYPES..., :Dirichlet)
    bad = Symbol[]
    for (name, dtype) in Base.pairs(re_t)
        if name in checked && dtype in explicitly_unsupported
            push!(bad, name)
        end
    end
    return if !isempty(bad)
        names_str = join(string.(bad), ", ")
        types_str = join([string(get_re_types(re)[n]) for n in bad], ", ")
        error(
            "$(method_label) does not support discrete or unsupported multivariate " *
                "RE distributions.\n" *
                "Unsupported RE(s): $(names_str) (type(s): $(types_str)).\n" *
                "$(method_label) supports all continuous univariate distributions " *
                "(e.g. LogNormal, Beta), MvNormal, MvLogNormal, MvLogitNormal, " *
                "and NormalizingPlanarFlow."
        )
    end
end
