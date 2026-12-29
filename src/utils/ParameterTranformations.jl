using LinearAlgebra
# Explicit, module-wide: these five StatsFuns names are used unqualified across src/
# (cv.jl, mcem.jl, adaptive_mh.jl, remeasure.jl, Parameters.jl) - a bare `using StatsFuns`
# looked dead per file and was not.
using StatsFuns: logistic, logit, logsumexp, logaddexp, softmax
import ForwardDiff

using ComponentArrays

export ForwardTransform
export TransformSpec
export InverseTransform
export log_forward
export log_inverse
export logit_forward
export logit_inverse
export cholesky_forward
export cholesky_inverse
export expm_forward
export expm_inverse
export stickbreak_forward
export stickbreak_inverse
export lograterows_forward
export lograterows_inverse
export liepsd_forward
export liepsd_inverse
export apply_inv_jacobian_T

# Layout for a structured (block-diagonal and/or fixed-eigenvalue) Lie PSD matrix.
# `free_idx`/`fixed_idx` partition the positions `1:L` of the full parameter vector
# `[μ (n); α (nA)]` (L = n(n+1)/2, μ = log(eigenvalue) / 2); the transformed (optimizer) vector holds the free
# entries in `free_idx` order, while `fixed_idx` entries are pinned to `fixed_val`
# (eigenvalue slots μ for fixed eigenvalues, `0` for cross-block rotation coefficients).
struct LiePSDLayout
    n::Int
    blocks::Vector{Int}
    free_idx::Vector{Int}
    fixed_idx::Vector{Int}
    fixed_val::Vector{Float64}
end

# `lie` is also the layout of the :partial_correlation scale: `free_idx`/`fixed_idx` are then
# positions in `_vech_lower` order and `fixed_val` holds the logs of the fixed SDs.
# `width` belongs to the :cholesky_sinh scale.
struct TransformSpec
    name::Symbol
    kind::_ScaleKind
    size::Tuple{Int, Int}
    mask::Union{Nothing, Vector{_ScaleKind}}
    lie::Union{Nothing, LiePSDLayout}
    width::Float64
end
TransformSpec(name, kind, size, mask, lie) = TransformSpec(name, kind, size, mask, lie, NaN)
# Backward-compatible 4-arg constructor (all non-Lie specs carry no layout).
function TransformSpec(
        name::Symbol, kind::_ScaleKind, size::Tuple{Int, Int},
        mask::Union{Nothing, AbstractVector}
    )
    m = mask === nothing ? nothing : convert(Vector{_ScaleKind}, mask)
    return TransformSpec(name, kind, size, m, nothing)
end

# `out_axes`/`n_out` (when provided) describe the output ComponentArray layout and
# enable a type-stable assembly path: the legacy `ComponentArray(NamedTuple{...})`
# construction is dynamic (runtime `names`) and routes through ComponentArrays'
# `make_idx`, whose IdDict lookups (`jl_eqtable_get`) have no Enzyme forward-mode
# rule. The 2-arg constructors keep the legacy dynamic path for ad-hoc transforms
# (e.g. restricted transforms in plotting/UQ).
"""
    ForwardTransform

Map from natural-scale to transformed-scale (unconstrained) fixed effects, applied per
parameter according to its `scale`. Called as `ft(θ)` on a natural-scale `ComponentArray`;
returns a new `ComponentArray` on the transformed scale. Obtain it from a `FixedEffects` with
`get_transform`; `InverseTransform` is its inverse.
"""
struct ForwardTransform{A}
    names::Vector{Symbol}
    specs::Vector{TransformSpec}
    out_axes::A
    n_out::Int
end
ForwardTransform(names, specs) = ForwardTransform(names, specs, nothing, -1)

"""
    InverseTransform

Map from transformed-scale to natural-scale fixed effects, the inverse of
`ForwardTransform`. Called as `it(θt)` on a transformed-scale `ComponentArray`;
returns a new `ComponentArray` on the natural scale. Obtain it from a `FixedEffects` with
`get_inverse_transform`.
"""
struct InverseTransform{A}
    names::Vector{Symbol}
    specs::Vector{TransformSpec}
    out_axes::A
    n_out::Int
end
InverseTransform(names, specs) = InverseTransform(names, specs, nothing, -1)

function (ft::ForwardTransform)(θ::ComponentArray)
    if ft.out_axes === nothing
        vals = _transform_vals(θ, ft.names, ft.specs)
        return _assemble_ca(vals, ft.names, ft.out_axes, ft.n_out, eltype(θ))
    end
    # Axes path: write each parameter's transformed values straight into the flat
    # output buffer. The legacy route collected per-parameter results in a boxed
    # `Vector{Any}` (the `map` closure's branches return heterogeneous types) and
    # then re-walked it — measurably hot, since the inverse runs inside the ODE RHS
    # and both run once per objective evaluation.
    flat = Vector{eltype(θ)}(undef, ft.n_out)
    k = 1
    @inbounds for i in eachindex(ft.names)
        k = _write_forward_spec!(flat, k, ft.specs[i], getproperty(θ, ft.names[i]))
    end
    k == ft.n_out + 1 ||
        error("Transform output length mismatch: expected $(ft.n_out), got $(k - 1).")
    return ComponentArray(flat, ft.out_axes)
end

function (it::InverseTransform)(θ::ComponentArray)
    if it.out_axes === nothing
        vals = _inverse_vals(θ, it.names, it.specs)
        return _assemble_ca(vals, it.names, it.out_axes, it.n_out, eltype(θ))
    end
    flat = Vector{eltype(θ)}(undef, it.n_out)
    k = 1
    @inbounds for i in eachindex(it.names)
        k = _write_inverse_spec!(flat, k, it.specs[i], getproperty(θ, it.names[i]))
    end
    k == it.n_out + 1 ||
        error("Transform output length mismatch: expected $(it.n_out), got $(k - 1).")
    return ComponentArray(flat, it.out_axes)
end

# Direct flat-buffer writers for the axes path. Branch-for-branch identical math to
# `_transform_vals` / `_inverse_vals` (which remain as the legacy no-axes route):
# scalar kinds write elementwise with no temporaries; matrix/simplex kinds reuse the
# shared helpers and copy their (small) results in the same element order
# (`for x in M` is column-major, matching the legacy `vec`-based writes).
function _write_forward_spec!(flat::Vector, k::Int, spec::TransformSpec, val)
    kind = spec.kind
    if kind === :log
        if val isa Number
            flat[k] = log(val)
            return k + 1
        end
        for x in val
            flat[k] = log(x)
            k += 1
        end
        return k
    elseif kind === :logit
        if val isa Number
            flat[k] = logit_forward(val)
            return k + 1
        end
        for x in val
            flat[k] = logit_forward(x)
            k += 1
        end
        return k
    elseif kind isa Logit
        if val isa Number
            flat[k] = _scalar_forward(kind, val)
            return k + 1
        end
        for x in val
            flat[k] = _scalar_forward(kind, x)
            k += 1
        end
        return k
    elseif kind === :elementwise
        for j in eachindex(val)
            flat[k] = _scalar_forward(spec.mask[j], val[j])
            k += 1
        end
        return k
    elseif kind === :cholesky
        # Only the lower triangle is free (`_vech_lower` order); the strict upper
        # triangle of a Cholesky factor is structurally zero, so storing it would
        # hand the optimizer n(n-1)/2 exactly-flat directions.
        M = cholesky_forward(val)
        n = size(M, 1)
        for j in 1:n, i in j:n
            flat[k] = M[i, j]
            k += 1
        end
        return k
    elseif kind in _VECH_KINDS
        return _write_flat!(flat, _vech_kind_forward(spec, val), k)
    elseif kind === :expm
        M = expm_forward(val)
        n = size(M, 1)
        for j in 1:n, i in 1:j
            flat[k] = M[i, j]
            k += 1
        end
        return k
    elseif kind === :stickbreak
        return _write_flat!(flat, stickbreak_forward(val), k)
    elseif kind === :stickbreakrows
        n = size(val, 1)
        for i in 1:n
            k = _write_flat!(flat, stickbreak_forward(view(val, i, :)), k)
        end
        return k
    elseif kind === :lograterows
        return _write_flat!(flat, lograterows_forward(val), k)
    elseif kind === :lie
        fwd = spec.lie === nothing ? liepsd_forward(val) :
            _liepsd_forward_layout(val, spec.lie)
        return _write_flat!(flat, fwd, k)
    else
        return _write_flat!(flat, val, k)
    end
end

function _write_inverse_spec!(flat::Vector, k::Int, spec::TransformSpec, val)
    kind = spec.kind
    if kind === :log
        if val isa Number
            flat[k] = exp(val)
            return k + 1
        end
        for x in val
            flat[k] = exp(x)
            k += 1
        end
        return k
    elseif kind === :logit
        if val isa Number
            flat[k] = logit_inverse(val)
            return k + 1
        end
        for x in val
            flat[k] = logit_inverse(x)
            k += 1
        end
        return k
    elseif kind isa Logit
        if val isa Number
            flat[k] = _scalar_inverse(kind, val)
            return k + 1
        end
        for x in val
            flat[k] = _scalar_inverse(kind, x)
            k += 1
        end
        return k
    elseif kind === :elementwise
        for j in eachindex(val)
            flat[k] = _scalar_inverse(spec.mask[j], val[j])
            k += 1
        end
        return k
    elseif kind === :cholesky
        n1, _ = spec.size
        return _write_flat!(flat, cholesky_inverse(_lower_from_free(val, n1)), k)
    elseif kind in _VECH_KINDS
        return _write_flat!(flat, _vech_kind_inverse(spec, val), k)
    elseif kind === :expm
        n1, _ = spec.size
        return _write_flat!(flat, expm_inverse(_sym_from_upper(val, n1)), k)
    elseif kind === :stickbreak
        return _write_flat!(flat, stickbreak_inverse(val), k)
    elseif kind === :stickbreakrows
        n = spec.size[1]
        return _write_flat!(flat, _stickbreakrow_inverse(val, n), k)
    elseif kind === :lograterows
        n = spec.size[1]
        return _write_flat!(flat, lograterows_inverse(val, n), k)
    elseif kind === :lie
        inv = spec.lie === nothing ? liepsd_inverse(val) :
            _liepsd_inverse_layout(val, spec.lie)
        return _write_flat!(flat, inv, k)
    else
        return _write_flat!(flat, val, k)
    end
end

# Legacy dynamic assembly (runtime names; ForwardDiff-compatible, not Enzyme-forward).
function _assemble_ca(
        vals, names::Vector{Symbol}, ::Nothing, n_out::Int, ::Type{T}
    ) where {T}
    return ComponentArray(NamedTuple{Tuple(names)}(Tuple(vals)))
end

# Type-stable assembly: write the heterogeneous per-parameter values into one flat
# vector (single up-front allocation, assigned-once slots) and wrap it with the
# precomputed axes.
function _assemble_ca(
        vals, names::Vector{Symbol}, out_axes::Tuple, n_out::Int, ::Type{T}
    ) where {T}
    flat = Vector{T}(undef, n_out)
    k = 1
    for v in vals
        k = _write_flat!(flat, v, k)
    end
    k == n_out + 1 ||
        error("Transform output length mismatch: expected $(n_out), got $(k - 1).")
    return ComponentArray(flat, out_axes)
end

_write_flat!(flat::Vector, v::Number, k::Int) = (flat[k] = v; k + 1)

function _write_flat!(flat::Vector, v::AbstractArray, k::Int)
    for x in vec(v)
        flat[k] = x
        k += 1
    end
    return k
end

function log_forward(x::Real)
    return log(x)
end

function log_inverse(x::Real)
    return exp(x)
end

function logit_forward(x::Real)
    return clamp(log(x / (1 - x)), -LOGIT_CLAMP, LOGIT_CLAMP)
end

function logit_inverse(x::Real)
    return logistic(clamp(x, -LOGIT_CLAMP, LOGIT_CLAMP))
end

@inline function _logit_inv_jacobian(x::Real)
    abs(x) >= LOGIT_CLAMP && return zero(x)
    s = logit_inverse(x)
    return s * (one(s) - s)
end

# Safe log-scale inverse Jacobian: g * exp(t), but returns 0 when g == 0 and exp(t) = Inf.
# Without this guard, 0 * Inf = NaN in IEEE arithmetic, which corrupts gradients when
# a parameter is driven to an extreme transformed value by the optimizer.
@inline function _safe_log_inv_jac(g::Real, t::Real)
    e = exp(t)
    isinf(e) && iszero(g) && return zero(typeof(g * e))
    return g * e
end

"""
    stickbreak_forward(p) -> Vector

Map a k-probability vector `p` (summing to 1, all ≥ 0) to a k-1 vector of
unconstrained reals via the logistic stick-breaking transform:

    ν_i = p_i / (1 - Σ_{j<i} p_j),   t_i = logit(ν_i),  i = 1, ..., k-1

The last probability is determined and is not stored.
"""
function stickbreak_forward(p::AbstractVector{<:Real})
    k = length(p)
    k >= 2 || error("stickbreak_forward requires at least 2 elements.")
    T = promote_type(eltype(p), Float64)
    # `remaining` is 1 - Σ_{j<i} p_j as the sum of the entries from i on: differences of
    # rounded numbers can be too small or negative when the last entries are nearly 0.
    # A simple mutating loop suffices here: the forward transform runs at parameter
    # setup and is not differentiated by the optimizer, so it need not be non-mutating.
    t = Vector{T}(undef, k - 1)
    remaining = T(p[k])
    for i in (k - 1):-1:1
        pi = T(p[i])
        remaining += pi
        # An exhausted stick (remaining == 0 at a simplex vertex / absorbing row) makes
        # pi / remaining a 0/0 NaN. Say what is wrong instead: `_forward_or_argerror`
        # turns a DomainError into the declaration-level message (#336, same policy as #249).
        remaining > 0 || throw(
            DomainError(
                p,
                "stickbreak_forward: the probability vector is on the boundary of the simplex (no mass is left from index $(i) on). The :stickbreak transform is defined on the open interior only; move every entry strictly between 0 and 1."
            )
        )
        t[i] = logit_forward(pi / remaining)
    end
    return t
end

"""
    stickbreak_inverse(t) -> Vector

Map a k-1 vector of unconstrained reals to a k-probability vector via the
inverse logistic stick-breaking transform. Recovers a valid probability vector
summing to 1 with all entries in [0, 1].

Single-allocation sequential fill. `remaining` carries the running product
`∏_{j<i}(1-σ_j)` — the same left-to-right multiplication order as the historical
`cumprod` formulation, so results are bit-identical. ForwardDiff/Enzyme-forward
compatible (plain index assignment into a locally allocated, promoted-eltype
vector); a reverse-mode backend that cannot differentiate mutation would need the
old non-mutating `cumprod` form.
"""
function stickbreak_inverse(t::AbstractVector{<:Real})
    k1 = length(t)
    T = typeof(logit_inverse(one(eltype(t))))
    out = Vector{T}(undef, k1 + 1)
    remaining = one(T)
    @inbounds for i in 1:k1
        σi = logit_inverse(t[i])
        out[i] = σi * remaining
        remaining *= one(T) - σi
    end
    out[k1 + 1] = remaining
    return out
end

# Apply stickbreak_forward row-wise to an n×n matrix; returns n*(n-1) flat vector.
function _stickbreakrow_forward(P::AbstractMatrix{<:Real})
    n = size(P, 1)
    r1 = stickbreak_forward(view(P, 1, :))
    out = Vector{eltype(r1)}(undef, n * (n - 1))
    copyto!(out, 1, r1, 1, n - 1)
    for i in 2:n
        ri = stickbreak_forward(view(P, i, :))
        copyto!(out, (i - 1) * (n - 1) + 1, ri, 1, n - 1)
    end
    return out
end

# Apply stickbreak_inverse row-wise; reconstructs n×n row-stochastic matrix.
function _stickbreakrow_inverse(t::AbstractVector{<:Real}, n::Int)
    k1 = n - 1
    r1 = stickbreak_inverse(view(t, 1:k1))
    M = Matrix{eltype(r1)}(undef, n, n)
    for j in 1:n
        M[1, j] = r1[j]
    end
    for i in 2:n
        ri = stickbreak_inverse(view(t, ((i - 1) * k1 + 1):(i * k1)))
        for j in 1:n
            M[i, j] = ri[j]
        end
    end
    return M
end

"""
    lograterows_forward(Q) -> Vector

Map an `n×n` Q-matrix (off-diagonal entries ≥ 0, rows sum to 0) to an `n*(n-1)`
unconstrained vector by taking the element-wise logarithm of the off-diagonal entries,
traversed in row-major order (row 1: columns 1..n skipping diagonal, then row 2, etc.).
"""
function lograterows_forward(Q::AbstractMatrix{<:Real})
    n = size(Q, 1)
    T = promote_type(eltype(Q), Float64)
    out = Vector{T}(undef, n * (n - 1))
    idx = 1
    for i in 1:n
        for j in 1:n
            i == j && continue
            out[idx] = log(T(Q[i, j]))
            idx += 1
        end
    end
    return out
end

"""
    lograterows_inverse(t, n) -> Matrix

Map an `n*(n-1)` unconstrained vector (log off-diagonal rates) back to an `n×n` Q-matrix.
Off-diagonal entries are `exp(t[k])`; diagonal entries are `-rowsum`.
"""
function lograterows_inverse(t::AbstractVector{<:Real}, n::Int)
    T = promote_type(eltype(t), Float64)
    Q = zeros(T, n, n)
    idx = 1
    for i in 1:n
        # Accumulate the row sum inline (same j-ascending order as the previous
        # filtered-generator `sum`, so results are bit-identical) instead of
        # re-walking the row through a lazy generator.
        rowsum = zero(T)
        for j in 1:n
            i == j && continue
            qij = exp(T(t[idx]))
            Q[i, j] = qij
            rowsum += qij
            idx += 1
        end
        Q[i, i] = -rowsum
    end
    return Q
end

# Compute J^T * g for stick-breaking inverse: maps k-vector g to k-1-vector.
# Uses the O(k) backward recurrence:
#   Forward pass: r[i] = remaining probability before step i, p[i] = σ(t[i])*r[i]
#   Backward pass: g_t[j] = σ'(t[j]) * r[j] * (g[j] - S / r[j+1])
#                  S accumulates Σ_{i≥j+1} p[i] * g[i]
function _stickbreak_inv_jacobian_T(t::AbstractVector{<:Real}, g::AbstractVector{<:Real})
    k1 = length(t)
    k = k1 + 1
    length(g) == k || error("Gradient length $(length(g)) must equal k=$(k).")
    T = promote_type(eltype(t), eltype(g), Float64)
    # Forward pass: compute r and p on natural scale
    r = Vector{T}(undef, k)
    p = Vector{T}(undef, k)
    r[1] = one(T)
    for i in 1:k1
        σi = logit_inverse(T(t[i]))
        p[i] = σi * r[i]
        r[i + 1] = r[i] - p[i]
    end
    p[k] = r[k]
    # Backward pass
    g_t = Vector{T}(undef, k1)
    S = T(g[k]) * p[k]  # = g[k] * r[k]
    for j in k1:-1:1
        # The clamped inverse is locally constant beyond ±LOGIT_CLAMP, so the pullback
        # must use the clamped derivative too (#337).
        σj_prime = _logit_inv_jacobian(T(t[j]))
        rj1 = r[j + 1]
        g_t[j] = σj_prime * r[j] * (T(g[j]) - S / rj1)
        S += T(g[j]) * p[j]
    end
    return g_t
end

@inline function _scalar_forward(kind::Symbol, x::Real)
    kind === :log && return log(x)
    kind === :logit && return logit_forward(x)
    return x
end

@inline function _scalar_inverse(kind::Symbol, x::Real)
    kind === :log && return exp(x)
    kind === :lie_eigen && return _lie_eig_inverse(x)
    kind === :logit && return logit_inverse(x)
    return x
end

@inline function _scalar_inv_jacobian(kind::Symbol, g::Real, x::Real)
    kind === :log && return _safe_log_inv_jac(g, x)
    kind === :logit && return g * _logit_inv_jacobian(x)
    return g
end

# Scaled logit on (a, b): x = a + (b - a) * logistic(z).
@inline _scalar_forward(s::Logit, x::Real) = logit_forward((x - s.lower) / (s.upper - s.lower))
@inline _scalar_inverse(s::Logit, x::Real) = s.lower + (s.upper - s.lower) * logit_inverse(x)
@inline _scalar_inv_jacobian(s::Logit, g::Real, x::Real) = g * (s.upper - s.lower) * _logit_inv_jacobian(x)

function cholesky_forward(A::AbstractMatrix{<:Real})
    Asym = Symmetric((A + A') / 2)
    L = cholesky(Asym).L
    T = Matrix(L)
    d = diag(T)
    return T - Diagonal(d) + Diagonal(log.(d))
end

function cholesky_inverse(T::AbstractMatrix{<:Real})
    L = Matrix(LowerTriangular(T))
    d = diag(L)
    Lexp = L - Diagonal(d) + Diagonal(exp.(d))
    return Lexp * Lexp'
end

# Covariance scales whose coordinates keep the `_vech_lower` order of the matrix entries.
const _VECH_KINDS = (:cholesky_sinh, :partial_correlation)

# :cholesky_sinh: Σ = L Lᵀ with free entries below the diagonal and
# L[i, i] = √((w sinh t)² + f²), linear in t below the width w and logarithmic above it. A
# vanishing SD is a few steps away, not at t = -∞. The floor f = _SINH_FLOOR w keeps Σ
# positive definite.
const _SINH_FLOOR = 1.0e-3
_sinh_diag(t, w) = hypot(w * sinh(t), _SINH_FLOOR * w)
_sinh_diag_deriv(t, w) = w * sinh(t) / _sinh_diag(t, w) * w * cosh(t)
function _sinh_diag_inverse(d, w)
    f = _SINH_FLOOR * w
    return d <= f ? zero(d) : asinh(sqrt(d - f) * sqrt(d + f) / w)
end

function _sinh_factor(t::AbstractVector{<:Real}, n::Int, w)
    L = _lower_from_free(t, n)
    for i in 1:n
        L[i, i] = _sinh_diag(L[i, i], w)
    end
    return L
end
# Inverse of `_sinh_factor`.
_sinh_coords(L::AbstractMatrix, w) =
    [i == j ? _sinh_diag_inverse(L[i, i], w) : L[i, j] for j in axes(L, 2) for i in j:size(L, 1)]

# :partial_correlation: Σ = Diag(ω) C Diag(ω) with t[i, i] = log ω[i] and t[i, j] = atanh of the
# canonical partial correlation of i and j given 1, ..., j - 1. Row i of the Cholesky factor of C is
# (tanh t[i, 1], sech t[i, 1] tanh t[i, 2], ..., Π sech t[i, j]), of length 1.
function _partial_correlation_inverse(t::AbstractVector{<:Real}, n::Int)
    K = _lower_from_free(t, n)
    ω = exp.(diag(K))
    for i in 1:n
        r = ω[i]
        for j in 1:(i - 1)
            z = K[i, j]
            K[i, j] = r * tanh(z)
            r *= sech(z)
        end
        K[i, i] = r
    end
    Σ = K * K'
    for i in 1:n
        Σ[i, i] = ω[i]^2   # a fixed SD without rounding
    end
    return Σ
end
function _partial_correlation_forward(Σ::AbstractMatrix{<:Real})
    K = Matrix(cholesky(Symmetric((Σ + Σ') / 2)).L)
    n = size(K, 1)
    return [
        i == j ? log(norm(view(K, i, 1:i))) : asinh(K[i, j] / norm(view(K, i, (j + 1):i)))
            for j in 1:n for i in j:n
    ]
end

function _vech_kind_inverse(spec::TransformSpec, t::AbstractVector{<:Real})
    n = spec.size[1]
    if spec.kind === :cholesky_sinh
        L = _sinh_factor(t, n, spec.width)
        return L * L'
    end
    return _partial_correlation_inverse(_liepsd_scatter(t, spec.lie), n)
end
_vech_kind_forward(spec::TransformSpec, Σ::AbstractMatrix{<:Real}) = spec.kind === :cholesky_sinh ?
    _sinh_coords(cholesky(Symmetric((Σ + Σ') / 2)).L, spec.width) :
    _partial_correlation_forward(Σ)[spec.lie.free_idx]

# Entries of a `_vech_lower` vector that are free: not the variances with a fixed SD.
_vech_free(v, spec::TransformSpec) = spec.kind === :partial_correlation ? v[spec.lie.free_idx] : v

function expm_forward(A::AbstractMatrix{<:Real})
    Asym = Symmetric((A + A') / 2)
    return Matrix(log(Asym))
end

function expm_inverse(T::AbstractMatrix{<:Real})
    # `exp(Symmetric(T))` is symmetric in value, but under ForwardDiff its derivative
    # (Fréchet) partials can come back slightly asymmetric. Since Ω(T) is symmetric for
    # every T, the true derivative is symmetric too, so re-wrapping the result in
    # `Symmetric` before densifying both fixes the partials and guarantees an exactly
    # Hermitian matrix — required by the (stricter) `cholesky` inside MvNormal/PDMats.
    return Matrix(Symmetric(exp(Symmetric(T))))
end

# Recursively strip ForwardDiff.Dual levels to the underlying float (used only for the
# non-differentiated scaling-and-squaring count in `_matexp`).
_scalar_value(x::Real) = float(x)
_scalar_value(x::ForwardDiff.Dual) = _scalar_value(ForwardDiff.value(x))

# Matrix exponential dispatched on eltype: BLAS-exact `exp` for Blas floats (keeps the
# value and single-level Fréchet paths bit-identical), and a Dual-generic scaling-and-
# squaring Padé (Higham degree 13; only +, *, \, I) for Dual eltypes, which arise only at
# 2nd+ ForwardDiff order (nested Hessian) where `exp(::Matrix{Dual})` has no BLAS method.
_matexp(M::AbstractMatrix{<:LinearAlgebra.BlasFloat}) = (_matexp_checked_norm(M); exp(M))
_matexp(M::AbstractMatrix{<:Real}) = _matexp_pade(M)

# Plain-loop matrix product and 1-norm (no BLAS/LAPACK), so that Enzyme forward mode can
# differentiate the Padé path; meant for small dense matrices.
function _matmul_loops(A::AbstractMatrix, B::AbstractMatrix)
    n, k = size(A)
    m = size(B, 2)
    C = zeros(promote_type(eltype(A), eltype(B)), n, m)
    @inbounds for j in 1:m, l in 1:k
        b = B[l, j]
        for i in 1:n
            C[i, j] += A[i, l] * b
        end
    end
    return C
end

# 1-norm of the primal values (only selects the number of squarings).
function _opnorm1_value(M::AbstractMatrix)
    nrm = 0.0
    @inbounds for j in axes(M, 2)
        c = 0.0
        for i in axes(M, 1)
            c += abs(_scalar_value(M[i, j]))
        end
        nrm = max(nrm, c)
    end
    return nrm
end

# Scaling and squaring takes `ceil(Int, log2(norm))`, which throws `InexactError` when the
# 1-norm overflows even though every entry is finite. A `DomainError` is a numeric error,
# so the likelihood scores the point -Inf like other failed solves.
@inline function _matexp_checked_norm(M::AbstractMatrix)
    nrm = _opnorm1_value(M)
    isinf(nrm) && throw(DomainError(nrm, "matrix exponential: the 1-norm of the argument is not finite."))
    return nrm
end

# Solve A X = B by Gaussian elimination with partial pivoting in plain loops: no LAPACK
# call, so Enzyme forward mode can differentiate it (meant for small dense matrices).
function _gepp_solve(A::AbstractMatrix, B::AbstractVecOrMat)
    X = _gepp_solve_or_nothing(A, B)
    X === nothing && throw(LinearAlgebra.SingularException(0))
    return X
end

# As `_gepp_solve`, but returns `nothing` for an exactly singular `A` (no try/catch needed).
function _gepp_solve_or_nothing(A::AbstractMatrix, B::AbstractVecOrMat)
    n = LinearAlgebra.checksquare(A)
    T = promote_type(eltype(A), eltype(B))
    M = Matrix{T}(A)
    X = B isa AbstractVector ? Vector{T}(B) : Matrix{T}(B)
    m = size(X, 2)
    @inbounds for k in 1:n
        p = k
        amax = abs(M[k, k])
        for i in (k + 1):n
            a = abs(M[i, k])
            if a > amax
                amax = a
                p = i
            end
        end
        iszero(amax) && return nothing
        if p != k
            for j in 1:n
                M[k, j], M[p, j] = M[p, j], M[k, j]
            end
            for j in 1:m
                X[k, j], X[p, j] = X[p, j], X[k, j]
            end
        end
        r = inv(M[k, k])   # operation order of LAPACK getf2/getrs
        for i in (k + 1):n
            l = M[i, k] * r
            for j in (k + 1):n
                M[i, j] -= l * M[k, j]
            end
            for j in 1:m
                X[i, j] -= l * X[k, j]
            end
        end
    end
    @inbounds for j in 1:m, k in n:-1:1
        X[k, j] /= M[k, k]
        for i in 1:(k - 1)
            X[i, j] -= X[k, j] * M[i, k]
        end
    end
    return X
end

# The generic Padé path for any real eltype, Float64 included (no LAPACK `exp`).
function _matexp_pade(M::AbstractMatrix{<:Real})
    b = (
        64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
        1187353796428800.0, 129060195264000.0, 10559470521600.0, 670442572800.0,
        33522128640.0, 1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0,
    )
    nrm = _matexp_checked_norm(M)
    s = nrm > 5.371920351148152 ? ceil(Int, log2(nrm / 5.371920351148152)) : 0
    A = M ./ 2.0^s
    mm = _matmul_loops
    A2 = mm(A, A)
    A4 = mm(A2, A2)
    A6 = mm(A2, A4)
    Uodd = mm(
        A,
        mm(A6, b[14] * A6 + b[12] * A4 + b[10] * A2) + b[8] * A6 + b[6] * A4 + b[4] * A2 +
            b[2] * I
    )
    Veven = mm(A6, b[13] * A6 + b[11] * A4 + b[9] * A2) +
        b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * I
    P = _gepp_solve(Veven - Uodd, Veven + Uodd)
    for _ in 1:s
        P = mm(P, P)
    end
    return P
end

function _expm_frechet(A::AbstractMatrix{<:Real}, E::AbstractMatrix{<:Real})
    n = size(A, 1)
    size(A, 2) == n || error("A must be square.")
    size(E, 1) == n && size(E, 2) == n || error("E must match A size.")
    TT = promote_type(eltype(A), eltype(E))
    Z = zeros(TT, n, n)
    M = [Matrix{TT}(A) Matrix{TT}(E); Z Matrix{TT}(A)]
    EM = _matexp(M)
    return EM[1:n, 1:n], EM[1:n, (n + 1):(2n)]
end

# ForwardDiff-aware matrix exponential of a symmetric matrix (single-level Dual).
# The generic eigen-based `exp(Symmetric)` has NaN / asymmetric ForwardDiff derivatives at
# repeated eigenvalues (e.g. Ω = I, the typical optimization/UQ point — the derivative of an
# eigen-based matrix function divides by eigenvalue gaps), and the Padé `exp(::Matrix)` has no
# `Dual` method. So compute the value with the eigen-exp of the (Float64) symmetric value, and
# each partial direction with the AD-safe block-2×2 Padé Fréchet derivative (`_expm_frechet`,
# which has no eigengaps), then reassemble the `Dual`. This matches the reverse-mode Jacobian
# the transform already uses and yields finite, exactly-symmetric derivatives, so the
# reconstructed covariance is accepted by the (stricter) `cholesky` inside MvNormal/PDMats.
# Single-level Duals only; second-order ForwardDiff (Hessian) falls back to finite
# differences.
function expm_inverse(
        T::AbstractMatrix{
            ForwardDiff.Dual{
                Tg, V, N,
            },
        }
    ) where {Tg, V <: AbstractFloat, N}
    n = size(T, 1)
    Tv = ForwardDiff.value.(T)
    Sv = 0.5 .* (Tv .+ Tv')                          # symmetric value
    Mv = Matrix(Symmetric(exp(Symmetric(Sv))))       # value (eigen ok — no AD here)
    dMs = ntuple(N) do k
        Pk = ForwardDiff.partials.(T, k)
        Ek = 0.5 .* (Pk .+ Pk')                      # symmetric seed direction
        _, F = _expm_frechet(Sv, Ek)
        Matrix(Symmetric(F))                          # symmetric Fréchet derivative
    end
    out = Matrix{ForwardDiff.Dual{Tg, V, N}}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        out[i, j] = ForwardDiff.Dual{Tg}(Mv[i, j], ntuple(k -> dMs[k][i, j], N)...)
    end
    return out
end

# Nested Duals (2nd+-order ForwardDiff, e.g. a Hessian through the transform): recurse on
# the value (bottoming out at the Float64 eigen leaf, so the value stays bit-identical) and
# take each partial via the Padé Fréchet derivative, whose inner matrix-exp routes through
# the Dual-generic `_matexp`. Removes the finite-difference Hessian fallback for `:expm`.
function expm_inverse(
        T::AbstractMatrix{
            ForwardDiff.Dual{
                Tg, V, N,
            },
        }
    ) where {Tg, V <: ForwardDiff.Dual, N}
    n = size(T, 1)
    Tv = ForwardDiff.value.(T)
    Sv = 0.5 .* (Tv .+ Tv')
    Mv = expm_inverse(Tv)
    dMs = ntuple(N) do k
        Pk = ForwardDiff.partials.(T, k)
        Ek = 0.5 .* (Pk .+ Pk')
        _, F = _expm_frechet(Sv, Ek)
        Matrix(Symmetric(F))
    end
    out = Matrix{ForwardDiff.Dual{Tg, V, N}}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        out[i, j] = ForwardDiff.Dual{Tg}(Mv[i, j], ntuple(k -> dMs[k][i, j], N)...)
    end
    return out
end

function _upper_tri_vec(T::AbstractMatrix{<:Real})
    n = size(T, 1)
    return [T[i, j] for j in 1:n for i in 1:j]
end

function _sym_from_upper(v::AbstractVector{<:Real}, n::Int)
    idx = 1
    return [
        begin
                if i <= j
                    val = v[idx]
                    idx += 1
                    val
            else
                    # mirror element T[j,i] (j<i) is upper-tri, packed at this index
                    v[(i - 1) * i ÷ 2 + j]
            end
            end
            for i in 1:n, j in 1:n
    ]
end

function _upper_tri_vec_grad(G::AbstractMatrix{<:Real})
    n = size(G, 1)
    out = Vector{eltype(G)}(undef, n * (n + 1) ÷ 2)
    idx = 1
    for j in 1:n
        for i in 1:j
            out[idx] = i == j ? G[i, j] : (G[i, j] + G[j, i])
            idx += 1
        end
    end
    return out
end

# ── Lie-algebraic PSD parameterization (Stapor 2020, §5.3) ────────────────────
# A symmetric positive-definite matrix is written via its eigendecomposition
#   Σ = U · diag(exp 2μ) · Uᵀ,   U = exp(A),   A = Σₘ αₘ Aₘ  (antisymmetric),
# so the transformed vector is [μ (n) ; α (nA)] with nA = n(n-1)/2 (total n(n+1)/2).
# μ = log(eigenvalue) / 2, the log of the square roots of the eigenvalues (same scaling
# as the log-diagonal of a Cholesky factor); μ lives on ℝ and can be box-bounded;
# the rotation coefficients α are unbounded. `exp(A)` for antisymmetric A is a general
# (non-symmetric) matrix exponential with no eigengap issue (unlike the symmetric `:expm`
# scale); its single- and nested-Dual derivatives are built from the Padé Fréchet block
# below (`_expm_frechet`, routed through the Dual-generic `_matexp`).

# Eigenvalue slot convention of the :lie scale: slot μ ↔ eigenvalue exp(2μ). The only
# place the factor lives.
const _LIE_EIG_RATE = 2
_lie_eig_inverse(μ) = exp(_LIE_EIG_RATE * μ)
_lie_eig_forward(v) = log(v) / _LIE_EIG_RATE

# Recover n from the packed length L = n(n+1)/2.
function _lie_dim(L::Int)
    n = (isqrt(8L + 1) - 1) ÷ 2
    n * (n + 1) ÷ 2 == L ||
        error("Invalid Lie-parameter length $(L); not of the form n(n+1)/2.")
    return n
end

# Antisymmetric matrix from angle coefficients in lexicographic (i<j) order.
function _lie_antisym(α::AbstractVector, n::Int)
    A = zeros(eltype(α), n, n)
    k = 1
    for i in 1:n
        for j in (i + 1):n
            A[i, j] = α[k]
            A[j, i] = -α[k]
            k += 1
        end
    end
    return A
end

# Ordered list of index pairs (i, j), i < j — the enumeration used for the angle block
# (and matching `_lie_antisym`). Angle k in `1:nA` maps to `_lie_pairs(n)[k]`.
function _lie_pairs(n::Int)
    pairs = Tuple{Int, Int}[]
    for i in 1:n
        for j in (i + 1):n
            push!(pairs, (i, j))
        end
    end
    return pairs
end

"""
    liepsd_inverse(t::AbstractVector{<:Real}) -> Matrix

Map the packed vector `t = [μ (n); α (n(n-1)/2)]` to the symmetric positive-definite
matrix `Σ = exp(A) · diag(exp(2μ)) · exp(A)ᵀ`, `A` antisymmetric built from `α`. The
eigenvalue slots `μ` are the logs of the square roots of the eigenvalues.
"""
function liepsd_inverse(t::AbstractVector{<:Real})
    L = length(t)
    n = _lie_dim(L)
    λ = @view t[1:n]
    α = @view t[(n + 1):L]
    A = _lie_antisym(α, n)
    U = exp(A)
    Σ = U * Diagonal(_lie_eig_inverse.(λ)) * U'
    # Wrap in `Symmetric` before densifying to guarantee an exactly Hermitian matrix
    # (value and ForwardDiff partials) for the stricter `cholesky` inside MvNormal/PDMats.
    return Matrix(Symmetric(Σ))
end

# ForwardDiff-aware `liepsd_inverse` (single-level Dual). LinearAlgebra's `exp!` only has
# a BLAS method, so `exp(::Matrix{Dual})` errors; mirror the `:expm` treatment and build
# the partials from the block-2×2 Padé Fréchet derivative of the matrix exponential
# (`_expm_frechet`, general-matrix, no eigengaps). The value is computed with LAPACK on the
# Float64 antisymmetric matrix. Single-level Duals only; second-order ForwardDiff
# (Hessian) falls back to finite differences.
function liepsd_inverse(
        t::AbstractVector{
            ForwardDiff.Dual{
                Tg, V, N,
            },
        }
    ) where {
        Tg, V <: AbstractFloat, N,
    }
    L = length(t)
    n = _lie_dim(L)
    tv = ForwardDiff.value.(t)
    λv = tv[1:n]
    αv = tv[(n + 1):L]
    Av = _lie_antisym(αv, n)
    Uv = exp(Av)                                   # value (LAPACK — no AD here)
    Dv = Diagonal(_lie_eig_inverse.(λv))
    Σv = Matrix(Symmetric(Uv * Dv * Uv'))
    dΣs = ntuple(N) do k
        p = ForwardDiff.partials.(t, k)            # length-L seed direction
        dλ = @view p[1:n]
        dα = @view p[(n + 1):L]
        dAk = _lie_antisym(dα, n)
        _, dUk = _expm_frechet(Av, dAk)            # ∂exp(A)[dA]
        dDk = Diagonal(_LIE_EIG_RATE .* Dv.diag .* dλ)
        dΣ = dUk * Dv * Uv' + Uv * dDk * Uv' + Uv * Dv * dUk'
        Matrix(Symmetric(dΣ))
    end
    out = Matrix{ForwardDiff.Dual{Tg, V, N}}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        out[i, j] = ForwardDiff.Dual{Tg}(Σv[i, j], ntuple(k -> dΣs[k][i, j], N)...)
    end
    return out
end

# Nested Duals (2nd+-order ForwardDiff): recurse on the value (bottoming out at the Float64
# LAPACK leaf) and build each partial via the Padé Fréchet derivative through `_matexp`.
function liepsd_inverse(
        t::AbstractVector{
            ForwardDiff.Dual{
                Tg, V, N,
            },
        }
    ) where {Tg, V <: ForwardDiff.Dual, N}
    L = length(t)
    n = _lie_dim(L)
    tv = ForwardDiff.value.(t)
    Σv = liepsd_inverse(tv)
    λv = @view tv[1:n]
    αv = @view tv[(n + 1):L]
    Av = _lie_antisym(αv, n)
    Uv = _matexp(Av)
    Dv = Diagonal(_lie_eig_inverse.(λv))
    dΣs = ntuple(N) do k
        p = ForwardDiff.partials.(t, k)
        dλ = @view p[1:n]
        dα = @view p[(n + 1):L]
        dAk = _lie_antisym(dα, n)
        _, dUk = _expm_frechet(Av, dAk)
        dDk = Diagonal(_LIE_EIG_RATE .* Dv.diag .* dλ)
        dΣ = dUk * Dv * Uv' + Uv * dDk * Uv' + Uv * Dv * dUk'
        Matrix(Symmetric(dΣ))
    end
    out = Matrix{ForwardDiff.Dual{Tg, V, N}}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        out[i, j] = ForwardDiff.Dual{Tg}(Σv[i, j], ntuple(k -> dΣs[k][i, j], N)...)
    end
    return out
end

"""
    liepsd_forward(Σ::AbstractMatrix{<:Real}) -> Vector

Inverse of [`liepsd_inverse`](@ref): recover `[μ; α]` from a symmetric positive-definite
`Σ` via its eigendecomposition, `μ = log(eigenvalue) / 2`. Eigenpair `i` is the one whose
eigenvector is closest to dimension `i`. Runs at model construction on `Float64`.
"""
function liepsd_forward(Σ::AbstractMatrix{<:Real})
    n = size(Σ, 1)
    Σsym = Matrix(Symmetric((Σ + Σ') / 2))
    nA = n * (n - 1) ÷ 2
    # Diagonal fast path: the eigenvector rotation is the identity, so α = 0.
    if isdiag(Σsym)
        λ = [_lie_eig_forward(Σsym[i, i]) for i in 1:n]
        return vcat(λ, zeros(nA))
    end
    F = eigen(Σsym)
    Λ, U = _liepsd_near_identity(F.values, Matrix(F.vectors))
    λ = _lie_eig_forward.(Λ)
    _, As = _liepsd_skewlog(U)
    α = [As[i, j] for i in 1:n for j in (i + 1):n]
    return vcat(λ, α)
end

# U and the antisymmetric A with exp(A) = U. A rotation with the eigenvalue -1 (half turns, as
# for two pairs of swapped axes) has no real principal logarithm; its columns, whose signs do
# not change Σ, then get other signs.
function _liepsd_skewlog(U::AbstractMatrix{<:Real})
    for signs in (identity, _liepsd_avoid_half_turns)
        U = signs(U)
        X = real.(log(U))
        A = (X .- X') ./ 2
        isapprox(exp(A), U; atol = sqrt(eps(eltype(U)))) && return U, A
    end
    error("RealLiePSDMatrix: found no real logarithm of the rotation to the eigenvectors of the matrix.")
end

# Elimination of I + U without row exchanges, where each column of U gets the sign of its
# reduced diagonal entry first: every pivot is 1 + |W[k, k]|, so det(I + U) ≥ 1 and U has no
# eigenvalue -1.
function _liepsd_avoid_half_turns(U::AbstractMatrix{<:Real})
    U, W = copy(U), copy(U)
    for k in axes(U, 1)
        if W[k, k] < 0
            U[:, k] .= .-U[:, k]
            W[:, k] .= .-W[:, k]
        end
        r = (k + 1):size(U, 1)
        W[r, r] .-= W[r, k] .* W[k, r]' ./ (1 + W[k, k])
    end
    return U
end

# Eigenpair p[i] of every dimension i that has none (p[i] = 0): the greedy matching on
# |U[i, j]|, a heuristic for the rotation nearest the identity (ties: first in column-major order).
function _liepsd_match_axes!(p::Vector{Int}, U::AbstractMatrix)
    m = size(U, 1)
    for _ in 1:count(iszero, p)
        best, bi, bj = -1.0, 0, 0
        for j in 1:m, i in 1:m
            (p[i] == 0 && !(j in p) && abs(U[i, j]) > best) || continue
            best, bi, bj = abs(U[i, j]), i, j
        end
        p[bi] = bj
    end
    return p
end

# Reorder and sign the eigenpairs so that U ∈ SO(n) is near the identity: eigenpair p[i]
# belongs to dimension i. Any choice leaves Σ unchanged.
function _liepsd_near_identity(
        vals::AbstractVector, U::AbstractMatrix,
        p::Vector{Int} = _liepsd_match_axes!(zeros(Int, length(vals)), U)
    )
    m = size(U, 1)
    vals = vals[p]
    U = U[:, p]
    # `eigen` can return vectors of a repeated eigenvalue that are not orthogonal
    isapprox(U'U, I; atol = sqrt(eps(eltype(U)))) || (U = Matrix(qr(U).Q))
    for k in 1:m
        U[k, k] < 0 && (U[:, k] .= .-U[:, k])
    end
    if det(U) < 0
        k = argmin(abs.(diag(U)))
        U[:, k] .= .-U[:, k]
    end
    return vals, U
end

# Block-aware forward: recover the full `[μ; α]` vector for a block-diagonal `Σ` by
# eigendecomposing each block separately. Global `eigen` would mix eigenvectors across
# blocks and yield nonzero cross-block angles; the block-wise route guarantees the
# cross-block coefficients are exactly zero (so `Σ` stays block-diagonal under `liepsd_inverse`).
function _liepsd_forward_blocks(
        Σ::AbstractMatrix{<:Real}, blocks::Vector{Int},
        layout::Union{Nothing, LiePSDLayout} = nothing
    )
    n = size(Σ, 1)
    Σsym = Matrix(Symmetric((Σ + Σ') / 2))
    pairs = _lie_pairs(n)
    pair_index = Dict(pairs[k] => k for k in eachindex(pairs))
    λ = zeros(Float64, n)
    α = zeros(Float64, length(pairs))
    for b in unique(blocks)
        dims = findall(==(b), blocks)
        if length(dims) == 1
            λ[dims[1]] = _lie_eig_forward(Σsym[dims[1], dims[1]])
            continue
        end
        sub = Matrix(Symmetric(Σsym[dims, dims]))
        if isdiag(sub)
            vals = diag(sub)
            order = _liepsd_fixed_order(vals, I(length(dims)), dims, layout)
            if order === nothing || order == 1:length(order)
                for (loc, d) in enumerate(dims)
                    λ[d] = _lie_eig_forward(vals[loc])
                end
                continue
            end
            # a pinned eigenvalue sits at another diagonal position: permute it into place
            vals = vals[order]
            U = _liepsd_signed_permutation(order)
        else
            F = eigen(sub)
            vals = F.values
            U = Matrix(F.vectors)
            order = _liepsd_fixed_order(vals, U, dims, layout)
            vals, U = order === nothing ? _liepsd_near_identity(vals, U) : _liepsd_near_identity(vals, U, order)
        end
        for (loc, d) in enumerate(dims)
            λ[d] = _lie_eig_forward(vals[loc])
        end
        As = _liepsd_gauge_log(U, _liepsd_clusters(dims, layout))
        nb = length(dims)
        for a in 1:nb, c in (a + 1):nb
            α[pair_index[(dims[a], dims[c])]] = As[a, c]
        end
    end
    return vcat(λ, α)
end

# One group of equal pinned eigenvalues and at most one other dimension k in a block of m:
# Σ depends on ±U[:, k] only, a point of a sphere.
_liepsd_sphere_chart(clusters, m::Int) = length(clusters) == 1 && length(clusters[1]) >= m - 1

# Antisymmetric A with exp(A) = U up to the rotations that leave Σ unchanged. The columns
# of a group of equal pinned eigenvalues are defined up to a rotation among themselves;
# it is chosen so that the group's block of A is zero, the coefficients dropped from the
# layout (#630). Without groups this is the plain matrix logarithm.
function _liepsd_gauge_log(U::AbstractMatrix{<:Real}, clusters::Vector{Vector{Int}})
    isempty(clusters) && return _liepsd_skewlog(U)[2]
    m = size(U, 1)
    if _liepsd_sphere_chart(clusters, m)
        # rotation in the plane of e_k and u = ±U[:, k], by the angle between them
        C = clusters[1]
        A = zeros(float(eltype(U)), m, m)
        length(C) == m && return A
        k = only(setdiff(1:m, C))
        u = U[k, k] < 0 ? -U[:, k] : U[:, k]
        s = norm(u[C])
        s > 0 || return A
        A[C, k] .= atan(s, u[k]) .* u[C] ./ s
        A[k, C] .= .-A[C, k]
        return A
    end
    # General case: rotate within the groups until their blocks of log(U) vanish, as in
    # the Stiefel-logarithm iteration of Zimmermann (2017). Locally convergent.
    U, A = _liepsd_skewlog(U)
    for _ in 1:1000
        H = zero(A)
        for C in clusters
            H[C, C] .= A[C, C]
        end
        norm(H) <= 1.0e-12 && return A .- H
        U, A = _liepsd_skewlog(U * exp(-H))
    end
    error("RealLiePSDMatrix: the forward transform of a block with equal fixed eigenvalues did not converge.")
end

# Eigenpair order for a block with pinned eigenvalues: each pinned dimension takes the
# eigenvalue closest to its pinned value, the free dimensions those of the rest whose
# eigenvectors are closest to their axes. Among equal eigenvalues a pinned dimension keeps the
# eigenpair that it has without pins, or else takes the one closest to its axis: another one
# turns the start by up to 90 degrees. `nothing` when no dimension is pinned.
function _liepsd_fixed_order(vals::AbstractVector, U::AbstractMatrix, dims::Vector{Int}, layout)
    layout === nothing && return nothing
    fixed = Dict(
        layout.fixed_idx[k] => layout.fixed_val[k]
            for k in eachindex(layout.fixed_idx) if layout.fixed_idx[k] <= layout.n
    )
    any(d -> haskey(fixed, d), dims) || return nothing
    plain = _liepsd_match_axes!(zeros(Int, length(dims)), U)
    order = zeros(Int, length(dims))
    for (loc, d) in enumerate(dims)
        haskey(fixed, d) || continue
        left = setdiff(eachindex(vals), order)
        # equal: also a pinned zero, whose slot is -Inf
        dist = [v == fixed[d] ? 0.0 : abs(v - fixed[d]) for v in _lie_eig_forward.(vals[left])]
        near = left[dist .<= minimum(dist) + sqrt(eps(Float64))]
        order[loc] = plain[loc] in near ? plain[loc] : near[argmax(abs.(U[loc, near]))]
    end
    return _liepsd_match_axes!(order, U)
end

# Rotation with column `loc` equal to ±e_order[loc]. One sign flip per even-length cycle
# gives det = 1 and no eigenvalue -1, so the principal matrix log is real.
function _liepsd_signed_permutation(order::Vector{Int})
    m = length(order)
    U = zeros(Float64, m, m)
    for loc in 1:m
        U[order[loc], loc] = 1.0
    end
    seen = falses(m)
    for start in 1:m
        seen[start] && continue
        len = 0
        k = start
        while !seen[k]
            seen[k] = true
            k = order[k]
            len += 1
        end
        iseven(len) && (U[:, start] .= .-U[:, start])
    end
    return U
end

# Pinned eigenvalue slots of one block that agree to rounding get one value: `eigen`
# returns a repeated eigenvalue with rounding differences.
function _liepsd_snap_equal!(vals::Vector{Float64}, dims::Vector{Int}, blocks::Vector{Int})
    for a in eachindex(vals), b in (a + 1):length(vals)
        blocks[dims[a]] == blocks[dims[b]] || continue
        abs(vals[a] - vals[b]) <= sqrt(eps(Float64)) && (vals[b] = vals[a])
    end
    return vals
end

# Whether dimensions i and j are both pinned, at the same eigenvalue.
function _liepsd_equal_pins(fixed_idx::Vector{Int}, fixed_val::Vector{Float64}, i::Int, j::Int)
    a = findfirst(==(i), fixed_idx)
    b = findfirst(==(j), fixed_idx)
    return a !== nothing && b !== nothing && fixed_val[a] == fixed_val[b]
end

# Local positions in `dims` (one block) of each group of two or more equal pinned
# eigenvalues. Rotations within a group leave Σ unchanged (#630).
function _liepsd_clusters(dims::Vector{Int}, layout)
    out = Vector{Int}[]
    layout === nothing && return out
    for (loc, d) in enumerate(dims)
        any(C -> loc in C, out) && continue
        C = [
            l for l in loc:length(dims) if
                _liepsd_equal_pins(layout.fixed_idx, layout.fixed_val, d, dims[l])
        ]
        length(C) >= 2 && push!(out, C)
    end
    return out
end

# Build the structured layout from an initial matrix, block labels and fixed-eigenvalue
# dimension indices. Returns `nothing` for the unstructured full case (single block, no
# fixed eigenvalues), which keeps the plain `liepsd_forward`/`liepsd_inverse` fast path.
function _build_lie_layout(
        Σ0::AbstractMatrix{<:Real}, blocks::Vector{Int},
        fixed_eigenvalues::Vector{Int}
    )
    n = size(Σ0, 1)
    L = n * (n + 1) ÷ 2
    single_block = all(==(blocks[1]), blocks)
    if single_block && isempty(fixed_eigenvalues)
        return nothing
    end
    p_full = _liepsd_forward_blocks(Σ0, blocks)
    pairs = _lie_pairs(n)
    fixed_set = Set{Int}()
    fixed_idx = Int[]
    fixed_val = Float64[]
    # Fixed eigenvalues (positions 1:n) pinned at their initial slot value.
    for i in fixed_eigenvalues
        push!(fixed_idx, i)
        push!(fixed_val, p_full[i])
        push!(fixed_set, i)
    end
    _liepsd_snap_equal!(fixed_val, fixed_idx, blocks)
    # Rotation coefficients (positions n+1:L) pinned at 0: the cross-block ones, and those
    # between equal pinned eigenvalues of one block, which leave Σ unchanged (#630).
    for (k, (i, j)) in enumerate(pairs)
        if blocks[i] != blocks[j] || _liepsd_equal_pins(fixed_idx, fixed_val, i, j)
            pos = n + k
            push!(fixed_idx, pos)
            push!(fixed_val, 0.0)
            push!(fixed_set, pos)
        end
    end
    free_idx = [pos for pos in 1:L if !(pos in fixed_set)]
    order = sortperm(fixed_idx)
    return LiePSDLayout(n, blocks, free_idx, fixed_idx[order], fixed_val[order])
end

# Scatter the free transformed vector into the full `[μ; α]` layout (fixed entries pinned)
# and map to `Σ`. ForwardDiff-transparent: the element type follows `t`, so the pinned
# Float64 values are promoted to `Dual` (with zero partials) on the AD path.
_liepsd_inverse_layout(t::AbstractVector, layout::LiePSDLayout) =
    liepsd_inverse(_liepsd_scatter(t, layout))

function _liepsd_scatter(t::AbstractVector, layout::LiePSDLayout)
    L = layout.n * (layout.n + 1) ÷ 2
    p = Vector{eltype(t)}(undef, L)
    @inbounds for k in eachindex(layout.free_idx)
        p[layout.free_idx[k]] = t[k]
    end
    @inbounds for k in eachindex(layout.fixed_idx)
        p[layout.fixed_idx[k]] = eltype(t)(layout.fixed_val[k])
    end
    return p
end

# Jᵀ vec(G) for the Jacobian J of the :lie inverse map in one pass. With S = (G + Gᵀ)/2,
# U = exp(A) and D = diag(exp 2μ): <G, dΣ> = Σₖ 2 Dₖₖ (UᵀSU)ₖₖ dμₖ + <W, dA>, where W is the
# Fréchet derivative of exp at Aᵀ in direction E = 2 S U D (the adjoint of the one at A).
function _liepsd_inv_jacobian_T(t::Vector{Float64}, G::Matrix{Float64}, layout)
    p = layout === nothing ? t : _liepsd_scatter(t, layout)
    n = size(G, 1)
    A = _lie_antisym(view(p, (n + 1):length(p)), n)
    U = exp(A)
    E = (G + G') * U * Diagonal(_lie_eig_inverse.(view(p, 1:n)))
    c = maximum(abs, E)
    isfinite(c) || return fill(NaN, length(t))  # `exp` throws on NaN and Inf
    iszero(c) && return zeros(length(t))
    g = zeros(length(p))
    for k in 1:n
        g[k] = _LIE_EIG_RATE * dot(view(U, :, k), view(E, :, k)) / 2
    end
    # W is linear in E: scaling E to size 1 keeps the scaling and squaring of `exp` accurate.
    _, W = _expm_frechet(A', E ./ c)
    for (k, (i, j)) in enumerate(_lie_pairs(n))
        g[n + k] = c * (W[i, j] - W[j, i])
    end
    return layout === nothing ? g : g[layout.free_idx]
end

# Forward for the structured case: recover the full block-wise `[μ; α]` and keep the free
# entries in `free_idx` order.
function _liepsd_forward_layout(Σ::AbstractMatrix{<:Real}, layout::LiePSDLayout)
    p_full = _liepsd_forward_blocks(Σ, layout.blocks, layout)
    return p_full[layout.free_idx]
end

# ── Change-of-variables: per-block log|det ∂(natural)/∂(free)| ────────────────

_block_eltype(block) = block isa Number ? typeof(float(block)) : eltype(block)
_block_scalars(block) = block isa Number ? (block,) : block
_sum_block(block) = sum(_block_scalars(block))

# vech: lower-triangular entries, column-major (n(n+1)/2 of them).
_vech_lower(M::AbstractMatrix) = [M[i, j] for j in axes(M, 2) for i in j:size(M, 1)]

# ½ log det(JᵀJ), J = ∂vech Σ/∂z: the volume element of the structured set in vech coordinates.
function _liepsd_log_volume(z::AbstractVector, layout::LiePSDLayout)
    isempty(z) && return zero(float(eltype(z)))
    J = ForwardDiff.jacobian(t -> _vech_lower(_liepsd_inverse_layout(t, layout)), z)
    C = cholesky(Symmetric(J' * J); check = false)
    issuccess(C) || return convert(eltype(J), -Inf)
    return logdet(C) / 2
end

# Dispatch one TransformSpec's block to its correction. Scalar scales use closed
# forms; structured scales differentiate their minimal (square) inverse map.
function _block_logabsdetjac(spec::TransformSpec, block)
    kind = spec.kind
    if kind === :identity
        return zero(_block_eltype(block))
    elseif kind === :log
        return _sum_block(block)
    elseif kind === :logit
        return _logabsdetjac_logit(block)
    elseif kind isa Logit
        s = zero(_block_eltype(block))
        for z in _block_scalars(block)
            s += _logabsdetjac_scalar(kind, z)
        end
        return s
    elseif kind === :elementwise
        return _logabsdetjac_elementwise(spec, block)
    elseif kind === :cholesky
        return _logabsdetjac_cholesky(block)
    elseif kind in _VECH_KINDS
        f = z -> _vech_free(_vech_lower(_vech_kind_inverse(spec, z)), spec)
        return logabsdet(ForwardDiff.jacobian(f, collect(block)))[1]
    elseif kind === :expm
        return _logabsdetjac_expm(block)
    elseif kind === :stickbreak
        return _logabsdetjac_stickbreak(block)
    elseif kind === :stickbreakrows
        return _logabsdetjac_stickbreakrows(block)
    elseif kind === :lograterows
        return _logabsdetjac_lograterows(block)
    elseif kind === :lie
        return _logabsdetjac_liepsd(spec, block)
    else
        error("logabsdetjac: unhandled scale :$(kind).")
    end
end

# log|d logit_inverse / dz|. The inverse clamps at ±LOGIT_CLAMP, so outside that interval
# the map is constant and the determinant is singular, not merely small (#337).
@inline function _logabsdetjac_logit_scalar(z::Real)
    abs(z) >= LOGIT_CLAMP && return typeof(float(z))(-Inf)
    sig = logit_inverse(z)
    return log(sig) + log(one(sig) - sig)
end

@inline _logabsdetjac_scalar(s::Logit, z::Real) = log(s.upper - s.lower) + _logabsdetjac_logit_scalar(z)

# Scalar / diagonal closed forms. :log -> sum z (dexp/dz = exp z); :logit -> sum log sigma(1-sigma).
function _logabsdetjac_logit(block)
    s = zero(_block_eltype(block))
    for z in _block_scalars(block)
        s += _logabsdetjac_logit_scalar(z)
    end
    return s
end

function _logabsdetjac_elementwise(spec::TransformSpec, block)
    mask = spec.mask
    s = zero(_block_eltype(block))
    @inbounds for j in eachindex(block)
        m = mask[j]
        if m === :log
            s += block[j]
        elseif m === :logit
            s += _logabsdetjac_logit_scalar(block[j])
        elseif m isa Logit
            s += _logabsdetjac_scalar(m, block[j])
        end
    end
    return s
end

# Rebuild a lower-triangular matrix from its column-major free coords (i >= j).
function _lower_from_free(zf::AbstractVector{S}, n::Int) where {S}
    T = zeros(S, n, n)
    k = 1
    @inbounds for j in 1:n
        for i in j:n
            T[i, j] = zf[k]
            k += 1
        end
    end
    return T
end

# :cholesky block is the lower triangle of the log-Cholesky factor (n(n+1)/2 free
# coords); minimal natural = vech(Sigma). Square d x d map, differentiated with ForwardDiff.
function _logabsdetjac_cholesky(block)
    zf = collect(block)
    n = _lie_dim(length(zf))
    f = z -> _vech_lower(cholesky_inverse(_lower_from_free(z, n)))
    return logabsdet(ForwardDiff.jacobian(f, zf))[1]
end

# :expm block is the upper-tri vector of the symmetric matrix log Sigma; minimal
# natural = vech(Sigma). Square map z -> vech(exp(sym T)), differentiated with ForwardDiff.
function _logabsdetjac_expm(block)
    zf = collect(block)
    n = _lie_dim(length(zf))
    f = z -> _upper_tri_vec(expm_inverse(_sym_from_upper(z, n)))
    return logabsdet(ForwardDiff.jacobian(f, zf))[1]
end

# :stickbreak block is k-1 logits. The inverse map is lower-triangular, so the
# correction has the closed form sum_i [log sigma_i + log(1-sigma_i) + sum_{j<i} log(1-sigma_j)].
function _logabsdetjac_stickbreak(block)
    T = promote_type(eltype(block), Float64)
    total = zero(T)
    logrem = zero(T)
    @inbounds for i in eachindex(block)
        sig = logit_inverse(T(block[i]))
        total += _logabsdetjac_logit_scalar(T(block[i])) + logrem
        logrem += log(one(T) - sig)
    end
    return total
end

# :stickbreakrows block is n independent k=n simplex rows (row i at
# ((i-1)(n-1)+1):(i(n-1))). Block-diagonal Jacobian -> sum of per-row stickbreak terms.
function _logabsdetjac_stickbreakrows(block)
    z = collect(block)
    L = length(z)
    n = round(Int, (1 + sqrt(1 + 4L)) / 2)
    n * (n - 1) == L ||
        error("stickbreakrows block length $L is not of the form n(n-1).")
    k1 = n - 1
    total = zero(promote_type(eltype(z), Float64))
    @inbounds for i in 1:n
        total += _logabsdetjac_stickbreak(view(z, ((i - 1) * k1 + 1):(i * k1)))
    end
    return total
end

# :lograterows block IS the free vector of n(n-1) log off-diagonal rates; the minimal
# natural coords are exp.(block), Jacobian Diagonal(exp.(block)) -> correction = sum(block).
_logabsdetjac_lograterows(block) = _sum_block(block)

# The vech indices of the within-block entries: the minimal natural coordinates of a block
# without fixed eigenvalues (d of them), for which z -> selected vech is square.
function _liepsd_minimal_sel(n::Int, d::Int, layout)
    layout === nothing && return collect(1:d)
    within = Int[]
    k = 1
    for j in 1:n, i in j:n
        layout.blocks[i] == layout.blocks[j] && push!(within, k)
        k += 1
    end
    return within
end

# :lie block. `spec.lie` carries the optional layout. Unstructured and block-diagonal: the
# square map z -> within-block vech(Sigma), differentiated with ForwardDiff. With fixed
# eigenvalues the matrices form a curved set of dimension d in vech space, and the term is
# its volume element, as in the restricted MCMC prior (#633).
function _logabsdetjac_liepsd(spec::TransformSpec, block)
    layout = spec.lie
    z = collect(block)
    invmap = layout === nothing ? liepsd_inverse :
        (t -> _liepsd_inverse_layout(t, layout))
    n = layout === nothing ? _lie_dim(length(z)) : layout.n
    d = length(z)
    sel = _liepsd_minimal_sel(n, d, layout)
    length(sel) == d || return _liepsd_log_volume(z, layout)
    f = t -> _vech_lower(invmap(t))[sel]
    J = ForwardDiff.jacobian(f, z)
    size(J, 1) == size(J, 2) ||
        error("_logabsdetjac_liepsd: non-square minimal Jacobian $(size(J)).")
    return logabsdet(J)[1]
end

"""
    apply_inv_jacobian_T(it::InverseTransform, θt::ComponentArray, grad_u::ComponentArray)
        -> ComponentArray

Chain rule from the natural to the transformed scale: return `J(θt)ᵀ grad_u`, where `J` is
the Jacobian of `it` at the transformed-scale point `θt` and `grad_u` is a gradient with
respect to the natural-scale parameters `it(θt)`. The result is the gradient with respect
to `θt` and has the axes of `θt`.
"""
function apply_inv_jacobian_T(
        it::InverseTransform, θt::ComponentArray, grad_u::ComponentArray
    )
    names = it.names
    specs = it.specs
    # Sequential flat fill on the θt layout. The previous `map` collected the
    # heterogeneous per-parameter results into a boxed `Vector{Any}` and then wrote
    # them back through a `setproperty!` loop — both boxing-heavy on a per-gradient
    # path (FOCEI / identifiability). Per-spec math is unchanged (`_inv_jac_spec_val`).
    flat = Vector{eltype(θt)}(undef, length(θt))
    k = 1
    for i in eachindex(names)
        v = _inv_jac_spec_val(
            specs[i], getproperty(θt, names[i]), getproperty(grad_u, names[i])
        )
        k = _write_flat!(flat, v, k)
    end
    k == length(θt) + 1 ||
        error("apply_inv_jacobian_T length mismatch: expected $(length(θt)), got $(k - 1).")
    return ComponentArray(flat, getaxes(θt))
end

function _inv_jac_spec_val(spec::TransformSpec, θti, gu)
    return begin
        if spec.kind == :log
            return _safe_log_inv_jac.(gu, θti)
        elseif spec.kind == :logit
            return gu .* _logit_inv_jacobian.(θti)
        elseif spec.kind isa Logit
            return _scalar_inv_jacobian.(spec.kind, gu, θti)
        elseif spec.kind == :elementwise
            return [
                _scalar_inv_jacobian(spec.mask[j], gu[j], θti[j])
                    for j in eachindex(θti)
            ]
        elseif spec.kind == :cholesky
            n1, n2 = spec.size
            T = _lower_from_free(θti, n1)
            L = Matrix(LowerTriangular(T))
            d = diag(L)
            Lexp = L - Diagonal(d) + Diagonal(exp.(d))
            G = gu
            Gsym = G + G'
            grad_Lexp = Gsym * Lexp
            grad_T = zeros(eltype(grad_Lexp), n1, n2)
            for j in 1:n2
                for i in j:n1
                    if i == j
                        grad_T[i, j] = grad_Lexp[i, j] * exp(d[i])
                    else
                        grad_T[i, j] = grad_Lexp[i, j]
                    end
                end
            end
            return _vech_lower(grad_T)
        elseif spec.kind === :cholesky_sinh
            n = spec.size[1]
            grad_L = (gu + gu') * _sinh_factor(θti, n, spec.width)
            for (i, t) in enumerate(diag(_lower_from_free(θti, n)))
                grad_L[i, i] *= _sinh_diag_deriv(t, spec.width)
            end
            return _vech_lower(grad_L)
        elseif spec.kind === :partial_correlation
            return ForwardDiff.gradient(t -> dot(gu, _vech_kind_inverse(spec, t)), collect(θti))
        elseif spec.kind == :expm
            n1, n2 = spec.size
            T = _sym_from_upper(θti, n1)
            S = Symmetric(T)
            G = gu
            Gsym = Symmetric((G + G') / 2)
            _, F = _expm_frechet(S, Gsym)
            return _upper_tri_vec_grad(F)
        elseif spec.kind == :stickbreak
            # θti: k-1 transformed; gu: k natural gradient → k-1 output
            return _stickbreak_inv_jacobian_T(θti, gu)
        elseif spec.kind == :stickbreakrows
            # θti: n*(n-1) transformed; gu: n×n natural gradient → n*(n-1) output
            n = spec.size[1]
            T_acc = promote_type(eltype(θti), eltype(gu), Float64)
            out = Vector{T_acc}(undef, n * (n - 1))
            for i in 1:n
                chunk_t = @view θti[((i - 1) * (n - 1) + 1):(i * (n - 1))]
                g_row = vec(gu[i, :])
                g_t_row = _stickbreak_inv_jacobian_T(chunk_t, g_row)
                out[((i - 1) * (n - 1) + 1):(i * (n - 1))] .= g_t_row
            end
            return out
        elseif spec.kind == :lograterows
            # θti: n*(n-1) log off-diagonal rates; gu: n×n natural gradient → n*(n-1) output
            # Q[i,j] = exp(t[k]) for off-diagonal (i,j), Q[i,i] = -sum_row
            # ∂Q[i,j]/∂t[k] = exp(t[k]), ∂Q[i,i]/∂t[k] = -exp(t[k])
            # So g_t[k] = exp(t[k]) * (g_u[i,j] - g_u[i,i])
            n = spec.size[1]
            T_acc = promote_type(eltype(θti), eltype(gu), Float64)
            out = Vector{T_acc}(undef, n * (n - 1))
            idx = 1
            for i in 1:n
                g_ii = T_acc(gu[i, i])
                for j in 1:n
                    i == j && continue
                    out[idx] = _safe_log_inv_jac(T_acc(gu[i, j]) - g_ii, T_acc(θti[idx]))
                    idx += 1
                end
            end
            return out
        elseif spec.kind == :lie
            # θti: free transformed vector; gu: n×n natural gradient w.r.t. Σ. The transform is
            # Float64 on every gradient path that calls this (Laplace/FOCEI, identifiability).
            return _liepsd_inv_jacobian_T(collect(Float64, θti), collect(Float64, gu), spec.lie)
        else
            return gu
        end
    end
end

function _transform_vals(
        θ::ComponentArray, names::Vector{Symbol}, specs::Vector{TransformSpec}
    )
    return map(1:length(names)) do i
        name = names[i]
        spec = specs[i]
        val = θ[name]
        if spec.kind == :log
            return log.(val)
        elseif spec.kind == :logit
            return logit_forward.(val)
        elseif spec.kind isa Logit
            return _scalar_forward.(spec.kind, val)
        elseif spec.kind == :elementwise
            return [_scalar_forward(spec.mask[j], val[j]) for j in eachindex(val)]
        elseif spec.kind == :cholesky
            return _vech_lower(cholesky_forward(val))
        elseif spec.kind in _VECH_KINDS
            return _vech_kind_forward(spec, val)
        elseif spec.kind == :expm
            T = expm_forward(val)
            return _upper_tri_vec(T)
        elseif spec.kind == :stickbreak
            return stickbreak_forward(val)
        elseif spec.kind == :stickbreakrows
            return _stickbreakrow_forward(val)
        elseif spec.kind == :lograterows
            return lograterows_forward(val)
        elseif spec.kind == :lie
            return spec.lie === nothing ? liepsd_forward(val) :
                _liepsd_forward_layout(val, spec.lie)
        else
            return val
        end
    end
end

function _inverse_vals(
        θ::ComponentArray, names::Vector{Symbol}, specs::Vector{TransformSpec}
    )
    return map(1:length(names)) do i
        name = names[i]
        spec = specs[i]
        val = θ[name]
        if spec.kind == :log
            return exp.(val)
        elseif spec.kind == :logit
            return logit_inverse.(val)
        elseif spec.kind isa Logit
            return _scalar_inverse.(spec.kind, val)
        elseif spec.kind == :elementwise
            return [_scalar_inverse(spec.mask[j], val[j]) for j in eachindex(val)]
        elseif spec.kind == :cholesky
            n1, _ = spec.size
            return cholesky_inverse(_lower_from_free(val, n1))
        elseif spec.kind in _VECH_KINDS
            return _vech_kind_inverse(spec, val)
        elseif spec.kind == :expm
            n1, n2 = spec.size
            T = _sym_from_upper(val, n1)
            return expm_inverse(T)
        elseif spec.kind == :stickbreak
            return stickbreak_inverse(val)
        elseif spec.kind == :stickbreakrows
            n = spec.size[1]
            return _stickbreakrow_inverse(val, n)
        elseif spec.kind == :lograterows
            n = spec.size[1]
            return lograterows_inverse(val, n)
        elseif spec.kind == :lie
            return spec.lie === nothing ? liepsd_inverse(val) :
                _liepsd_inverse_layout(val, spec.lie)
        else
            return val
        end
    end
end
