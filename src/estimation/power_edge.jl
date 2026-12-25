# power_edge.jl
# Quadrature map for random effects whose density is a power of the distance to a support
# edge: Gamma, Weibull, Beta and affine maps of them (#617).

# Such a random effect in the coordinate s of its transport, x = edge ± exp(s) or
# lo + (hi - lo) logistic(s). `kind` 1: Gamma(p, q), 2: Weibull(p, q), 3: Beta(p, q).
struct _PowerEdge{T <: Real}
    kind::Int
    p::T
    q::T
end
_PowerEdge(kind::Int, p, q) = _PowerEdge(kind, promote(p, q)...)

_power_edge(::Any) = nothing
_power_edge(d::Distributions.Gamma) = _PowerEdge(1, Distributions.params(d)...)
_power_edge(d::Distributions.Erlang) = _PowerEdge(1, float(Distributions.shape(d)), Distributions.scale(d))
_power_edge(d::Distributions.Exponential) = _PowerEdge(1, one(Distributions.scale(d)), Distributions.scale(d))
_power_edge(d::Distributions.Chisq) = _PowerEdge(1, Distributions.dof(d) / 2, 2.0)
_power_edge(d::Distributions.Weibull) = _PowerEdge(2, Distributions.params(d)...)
_power_edge(d::Distributions.Beta) = _PowerEdge(3, Distributions.params(d)...)
function _power_edge(d::Distributions.AffineDistribution)
    e = _power_edge(d.ρ)
    e === nothing && return nothing
    e.kind == 3 && return d.σ < 0 ? _PowerEdge(3, e.q, e.p) : e
    return _PowerEdge(e.kind, e.p, e.q * abs(d.σ))
end

# Does the model have such a random effect? Read at the initial values.
_has_power_edge(dm::DataModel) = any(d -> _power_edge(d) !== nothing, values(_start_re_dists(dm)))
function _start_re_dists(dm::DataModel)
    model = get_model(dm)
    return create_random_effect_distribution(get_random(model))(
        get_θ0_untransformed(get_fixed(model)), get_const_cov(first(get_individuals(dm))),
        get_model_funs(model), get_helper_funs(model)
    )
end

# log logistic(s)
_log_logistic(s) = s < 0 ? s - log1p(exp(s)) : -log1p(exp(-s))

# log density of s, evaluated without x, which can round to the edge.
function _power_logpdf(e::_PowerEdge, s)
    e.kind == 1 && return e.p * (s - log(e.q)) - exp(s) / e.q - loggamma(e.p)
    e.kind == 2 && return log(e.p) + e.p * (s - log(e.q)) - exp(e.p * (s - log(e.q)))
    return e.p * _log_logistic(s) + e.q * _log_logistic(-s) -
        (loggamma(e.p) + loggamma(e.q) - loggamma(e.p + e.q))
end

# Its correction in the rule, without the rounding of x.
struct _EdgeCorrection{E <: _PowerEdge}
    e::E
end
(c::_EdgeCorrection)(z) = _power_logpdf(c.e, z[1]) + z[1]^2 / 2 + log(2π) / 2

# D(δ), minus the log density of s = ŝ + δ relative to its mode ŝ: the prior, and the rest of
# the log joint density as linear plus quadratic in y, the displacement of x in units of dx/ds:
# D = c (prior terms, slope 0 at δ = 0) + λ y + ρ y² / 2. One edge: prior terms
# -k δ + w (exp(k δ) - 1) / k + (k - w) y, with w = 0 for Gamma, and y = τ / (1 + ν τ),
# τ = exp(δ) - 1; ν > 0 for likelihoods that level off in x (`_edge_saturation`). Two edges
# (Beta): -k log(p/p̂) - w log((1 - p)/(1 - p̂)) - g y with p = logistic(s).
struct _EdgeDeviance{T <: Real}
    two::Bool
    k::T
    w::T
    ŝ::T
    ν::T
    c::T
    ρ::T
end
_deviance_floatize(d::_EdgeDeviance) =
    _EdgeDeviance{Float64}(d.two, map(_laplace_value, (d.k, d.w, d.ŝ, d.ν, d.c, d.ρ))...)

# P is the curvature of the log integrand at ŝ. The prior terms get at most 0.999 P, so that
# D'' = P at 0 and ρ > 0.
function _EdgeDeviance{T}(e::_PowerEdge, ŝ, P, ν = zero(T)) where {T}
    w = e.kind == 1 ? zero(e.q) : e.kind == 2 ? e.p * min(one(e.p), exp(e.p * (ŝ - log(e.q)))) : e.q
    κ = _deviance(_EdgeDeviance{T}(e.kind == 3, e.p, w, ŝ, ν, one(T), zero(T)), zero(T), zero(T))[3]
    c = min(one(T), 0.999 * P / κ)
    return _EdgeDeviance{T}(e.kind == 3, e.p, w, ŝ, ν, c, P - c * κ)
end

# y, y' and y'' at δ
function _edge_shift(d::_EdgeDeviance, δ)
    if d.two
        s = d.ŝ + δ
        dy = exp(_log_logistic(s) + _log_logistic(-s) - _log_logistic(d.ŝ) - _log_logistic(-d.ŝ))
        return -expm1(-δ) * exp(_log_logistic(s) - _log_logistic(d.ŝ)), dy, dy * (1 - 2 * logistic(s))
    end
    τ, q = expm1(δ), exp(δ)
    h = 1 + d.ν * τ
    return τ / h, q / h^2, q / h^2 * (1 - 2 * d.ν * q / h)
end

# D, D' and D'' at δ
function _deviance(d::_EdgeDeviance, λ, δ)
    y, dy, ddy = _edge_shift(d, δ)
    if d.two
        s = d.ŝ + δ
        p = logistic(s)
        g = (d.k + d.w) * logistic(d.ŝ) - d.k
        a = -d.k * (_log_logistic(s) - _log_logistic(d.ŝ)) -
            d.w * (_log_logistic(-s) - _log_logistic(-d.ŝ)) - g * y
        da = (d.k + d.w) * p - d.k - g * dy
        dda = (d.k + d.w) * p * (1 - p) - g * ddy
    else
        q = exp(d.k * δ)
        a = -d.k * δ + d.w * expm1(d.k * δ) / d.k + (d.k - d.w) * y
        da = -d.k + d.w * q + (d.k - d.w) * dy
        dda = d.k * d.w * q + (d.k - d.w) * ddy
    end
    return d.c * a + λ * y + d.ρ * y^2 / 2,
        d.c * da + (λ + d.ρ * y) * dy,
        d.c * dda + (λ + d.ρ * y) * ddy + d.ρ * dy^2
end

# The Weibull density can fall so slowly in x that a likelihood that levels off (e.g. binary
# data) decides where the mass ends. ν in [0, 1/2] compares the log integrand F at the node
# z = 1.5 of the map for ν = 0 with D for ν = 0 and for ν = 1/2.
function _edge_saturation(::Type{T}, e::_PowerEdge, F, û, j::Int, A) where {T}
    e.kind == 2 || return zero(T)
    d0 = _EdgeDeviance{T}(e, û[j], A)
    δ, _ = _deviance_point(d0, zero(T), 1.5)
    u = T.(û)   # a copy
    u[j] += δ
    drop = F(û) - F(u)
    isfinite(drop) || return zero(T)
    D0 = _deviance(d0, zero(T), δ)[1]
    D1 = _deviance(_EdgeDeviance{T}(e, û[j], A, T(0.5)), zero(T), δ)[1]
    # 0.02: no sudden changes where both forms agree
    return clamp((D0 - drop) / (max(D0 - D1, zero(T)) + 0.02), zero(T), one(T)) / 2
end

# Root of f (increasing through it; f returns value and derivative) by Newton's method from x,
# safeguarded by a bracket.
function _increasing_root(f, x::Float64, lo::Float64, hi::Float64)
    for _ in 1:200
        v, dv = f(x)
        v > 0 ? (hi = x) : (lo = x)
        xn = x - v / dv
        # an infinite bracket end: at most double the distance plus 1
        l = lo == -Inf ? x - 1 - abs(x) : lo
        h = hi == Inf ? x + 1 + abs(x) : hi
        xn = l <= xn <= h ? xn : (lo == -Inf && v > 0) ? l : (hi == Inf && !(v > 0)) ? h : (l + h) / 2
        abs(xn - x) <= 1.0e-14 * max(1.0, abs(x)) && return xn
        x = xn
    end
    return x
end

_newton_lifts(::Type) = 0
_newton_lifts(::Type{<:ForwardDiff.Dual{<:Any, V}}) where {V} = 1 + _newton_lifts(V)

# δ with sign(δ - δ₀) sqrt(2 (D(δ) - D(δ₀))) = z, δ₀ the minimum of D for this λ, and
# log dδ/dz. The partials come from Newton steps in the type of D.
function _deviance_point(d::_EdgeDeviance{T}, λ::T, z::Float64) where {T}
    df, λf = _deviance_floatize(d), Float64(_laplace_value(λ))
    δ0 = convert(T, iszero(λf) ? 0.0 : _increasing_root(x -> _deviance(df, λf, x)[2:3], 0.0, -Inf, Inf))
    for _ in 1:_newton_lifts(T)
        _, g, h = _deviance(d, λ, δ0)
        δ0 -= g / h
    end
    D0, _, h0 = _deviance(d, λ, δ0)
    iszero(z) && return δ0, -log(h0) / 2
    x0, Df, sg = Float64(_laplace_value(δ0)), Float64(_laplace_value(D0)), sign(z)
    f = x -> (v = _deviance(df, λf, x); (sg * (v[1] - Df - z^2 / 2), sg * v[2]))
    δ = convert(
        T, _increasing_root(
            f, x0 + z / sqrt(Float64(_laplace_value(h0))), z > 0 ? x0 : -Inf, z > 0 ? Inf : x0
        )
    )
    for _ in 1:_newton_lifts(T)
        v, g, _ = _deviance(d, λ, δ)
        δ -= (v - D0 - z^2 / 2) / g
    end
    return δ, log(z / _deviance(d, λ, δ)[2])
end

# D' = y' (ψ + λ) with ψ = D'/y' at λ = 0, and y' > 0: D has one minimum, and the node map
# is one-to-one, iff ψ crosses -λ once (#631). ψ rises from -∞ to ∞; returns its values at its interior
# extrema in order, none when it is increasing: always for Gamma and Beta, and for Weibull
# shapes ≥ 1 without saturation (both proved in Lean, #631).
function _deviance_turns(d::_EdgeDeviance{Float64})
    (d.two || (iszero(d.ν) && (iszero(d.w) || d.k >= 1))) && return Float64[]
    iszero(d.ν) && return _weibull_turns(d)
    ψ(δ) = _deviance(d, zero(δ), δ)[2] / _edge_shift(d, δ)[2]
    dψ(δ) = ForwardDiff.derivative(ψ, δ)
    # Saturated Weibull (ν > 0) has no closed form: a scan of ψ' over |δ| <= L. It misses a pair
    # of extrema closer together than the step 2L/160, and extrema beyond L.
    L = 40 / max(1, d.k)
    δs = range(-L, L; length = 161)
    turns = Float64[]
    for i in 1:(length(δs) - 1)
        a, b = δs[i], δs[i + 1]
        sa = dψ(a) > 0
        sa == (dψ(b) > 0) && continue
        for _ in 1:40
            m = (a + b) / 2
            (dψ(m) > 0) == sa ? (a = m) : (b = m)
        end
        push!(turns, ψ((a + b) / 2))
    end
    return turns
end

# Weibull, shape k < 1, ν = 0. In q = exp(δ), ψ = c (w q^(k-1) - k/q + k - w) + ρ (q - 1) and
# q² dψ/dq = g(q) = ρ q² - A q^k + c k, A = c w (1 - k). g is smallest at q* with
# 2ρ q* = A k q*^(k-1); ψ is increasing if g(q*) > 0, else its extrema are the roots of g.
function _weibull_turns(d::_EdgeDeviance{Float64})
    c, k, w, ρ = d.c, d.k, d.w, d.ρ
    A = c * w * (1 - k)
    g(q) = ρ * q^2 - A * q^k + c * k
    ψ(q) = c * (w * q^(k - 1) - k / q + k - w) + ρ * (q - 1)
    qs = (A * k / (2ρ))^(1 / (2 - k))
    g(qs) > 0 && return Float64[]
    # g > 0 at the bracket ends: A q^k <= c k / 2 below, ρ q² >= A q^k above
    lo = max((c * k / (2A))^(1 / k), floatmin(Float64))
    hi = max(qs, (A / ρ)^(1 / (2 - k)))
    function root(a, b)     # bisection in log q
        for _ in 1:200
            m = sqrt(a * b)
            (m == a || m == b) && break
            (g(m) > 0) == (g(a) > 0) ? (a = m) : (b = m)
        end
        return sqrt(a * b)
    end
    return [ψ(root(lo, qs)), ψ(root(qs, hi))]
end

# Does ψ (`_deviance_turns`) cross -λ once?
function _single_minimum(turns, λ)
    n, below = 0, true      # ψ + λ < 0 at -∞
    for v in turns
        b = v + λ < 0
        n += b != below
        below = b
    end
    return n + below <= 1   # ψ + λ > 0 at ∞
end

"""
    PowerEdgeRE <: AbstractREMeasure

The rule of [`AdaptiveTransportRE`](@ref) for batches with Gamma, Weibull or Beta random
effects (#617). In the transport coordinate s = log(x - edge) the log integrand is linear on
the side of the edge and exponential on the other, so an affine node map needs many nodes.
Here the node z is mapped to s by D(s) = z²/2, with D minus the log density built from the
exact prior terms and a quadratic expansion of the rest in x (`_EdgeDeviance`). The
coordinates follow each other in `order`, the edge coordinates first, each conditional on the
ones before it: the shift is linear in x, and the precisions `P` and couplings `C` come from
the curvature at the mode û. The correction contains the exact Jacobian, so only the node
placement changes.
"""
struct PowerEdgeRE{M <: AbstractREMeasure, T <: Real, A <: AbstractREMeasure} <: AbstractREMeasure
    base::M
    û::Vector{T}
    order::Vector{Int}
    dev::Vector{_EdgeDeviance{T}}   # of the first length(dev) coordinates in `order`
    P::Vector{T}
    C::Matrix{T}
    n_b::Int
    memo::Dict{Float64, NTuple{3, T}}   # (δ, log dδ/dz, y) of the first coordinate by z
    plain::A    # the affine map, for grids where this one is not one-to-one
end
Base.eltype(::PowerEdgeRE{M, T}) where {M, T} = T

_edge_corrections(b::CompositeRE{T}) where {T} = CompositeRE{T}(
    b.segment_fns, map((c, e) -> e === nothing ? c : _EdgeCorrection(e), b.correction_fns, b.edges),
    b.ranges, b.n_b, b.has_correction, b.unbounded, b.edges
)

# The rule `m` with the map above, or `m` itself without such a random effect. `F`: the log
# integrand in the transport space.
_power_edge_measure(m, F) = m
function _power_edge_measure(m::AdaptiveTransportRE{<:CompositeRE}, F)
    es = [e for e in m.base.edges if e !== nothing]
    isempty(es) && return m
    js = [first(r) for (r, e) in zip(m.base.ranges, m.base.edges) if e !== nothing]
    T = promote_type(eltype(m), eltype(m.S), map(e -> typeof(e.p), es)...)
    order = vcat(js, setdiff(1:m.n_b, js))
    Si = inv(m.S)
    A = convert(Matrix{T}, (Si' * Si)[order, order])
    B, P, C = copy(A), zeros(T, m.n_b), zeros(T, m.n_b, m.n_b)
    for j in m.n_b:-1:1
        P[j] = B[j, j]
        _laplace_value(P[j]) > 0 || return m
        for i in 1:(j - 1)
            C[j, i] = B[j, i]
        end
        for i in 1:(j - 1), l in 1:(j - 1)
            B[i, l] -= C[j, i] * C[j, l] / P[j]
        end
    end
    dev = map(eachindex(js)) do i
        ν = _edge_saturation(T, es[i], F, m.û, js[i], A[i, i])
        _EdgeDeviance{T}(es[i], convert(T, m.û[js[i]]), P[i], ν)
    end
    return PowerEdgeRE(_edge_corrections(m.base), convert(Vector{T}, m.û), order, dev, P, C, m.n_b, Dict{Float64, NTuple{3, T}}(), m)
end

# The rule `m` and its grid for `level`, or the affine map and its grid when `m` is not
# one-to-one on that grid (#631).
function _ghq_checked_rule(m, dm, info, level)
    grid = _ghq_grid(m, dm, info, level)
    c = _power_edge_checked(m, grid)
    return c === m ? (m, grid) : (c, _ghq_grid(c, dm, info, level))
end

# `re`, or its affine map when D of a Weibull coordinate has several minima at a node of
# `grid`: the map of that coordinate is then not one-to-one.
_power_edge_checked(m, grid) = m
function _power_edge_checked(re::PowerEdgeRE, grid)
    devs = map(_deviance_floatize, re.dev)
    turns = map(_deviance_turns, devs)
    J = findlast(!isempty, turns)
    J === nothing && return re
    C = map(_laplace_value, re.C)
    y = zeros(J)
    for z in eachcol(grid.nodes)
        for j in 1:J
            λ = 0.0
            for i in 1:(j - 1)
                λ += C[j, i] * y[i]
            end
            _single_minimum(turns[j], λ) || return re.plain
            y[j] = _edge_node(devs[j], λ, Float64(z[re.order[j]]))[3]
        end
    end
    return re
end

function _edge_node(d::_EdgeDeviance, λ, z::Float64)
    δ, l = _deviance_point(d, λ, z)
    return δ, l, _edge_shift(d, δ)[1]
end

# u into out[1:n_b], the log Jacobian of z -> u into out[n_b + 1], then the shifts y.
function _power_edge_point!(out, re::PowerEdgeRE{M, T}, z) where {M, T}
    n = re.n_b
    lj = zero(T)
    for j in 1:n
        λ = zero(T)
        for i in 1:(j - 1)
            λ += re.C[j, i] * out[n + 1 + i]
        end
        k = re.order[j]
        zk = Float64(z[k])
        δ, l, y = if j == 1     # few distinct values in a grid
            get!(() -> _edge_node(re.dev[1], zero(T), zk), re.memo, zk)
        elseif j <= length(re.dev)
            _edge_node(re.dev[j], λ, zk)
        else
            v = -λ / re.P[j] + zk / sqrt(re.P[j])
            v, -log(re.P[j]) / 2, v
        end
        lj += l
        out[k] = re.û[k] + δ
        out[n + 1 + j] = y
    end
    out[n + 1] = lj
    return out
end

_transform_buffer_len(re::PowerEdgeRE) = 2 * re.n_b + 1
transform!(out::AbstractVector, re::PowerEdgeRE, z::AbstractVector) =
    transform(re.base, view(_power_edge_point!(out, re, z), 1:re.n_b))
function _logcorrection_at(re::PowerEdgeRE, z::AbstractVector, b, out)
    u = view(out, 1:re.n_b)
    return logcorrection(re.base, u) - sum(abs2, u) / 2 + sum(abs2, z) / 2 + out[re.n_b + 1]
end
transform(re::PowerEdgeRE, z::AbstractVector) =
    transform!(Vector{eltype(re)}(undef, _transform_buffer_len(re)), re, z)
logcorrection(re::PowerEdgeRE, z::AbstractVector) =
    _logcorrection_at(re, z, nothing, _power_edge_point!(Vector{eltype(re)}(undef, _transform_buffer_len(re)), re, z))

# Grid of an integer `level` for the rule `m`: the coordinates of Gamma, Weibull and Beta random
# effects take finer 1-D rules (`build_sparse_grid`).
_ghq_grid(m::AbstractREMeasure, dm, info, level::Int) = get_sparse_grid(get_n_b(info), level)
_ghq_grid(m::AbstractREMeasure, dm, info, level) = _build_anisotropic_batch_grid(dm, info, level)
_ghq_grid(m::PowerEdgeRE, dm, info, level::Int) =
    get_sparse_grid(m.n_b, level, sort(m.order[1:length(m.dev)]))
