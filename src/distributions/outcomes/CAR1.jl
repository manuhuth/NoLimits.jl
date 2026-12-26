using Distributions, Random

export CAR1

"""
    CAR1(μ, σ, τ, t; noise = 0)

Normal outcome with autocorrelated residuals: two rows of one individual at distance `Δt` have
residual correlation `exp(-Δt / τ)` (a continuous-time autoregressive process of order 1).

# Arguments
- `μ`: mean of the row.
- `σ`: standard deviation of the autocorrelated part.
- `τ`: time after which the correlation has fallen to `exp(-1)`; the same in all rows of one individual.
- `t`: time of the row, usually the time column itself.
- `noise`: standard deviation of an additional independent part. Rows at the same time need it.

The rows of an individual must be in time order. Rows with a missing outcome are skipped; the
correlation then spans the longer distance. `FOCEI` uses the expected information of each row given
the earlier rows. `FOCE` (no interaction) is not supported.
"""
struct CAR1{T <: Real}
    μ::T
    σ::T
    τ::T
    s::T
    t::Float64
end
CAR1(μ::Real, σ::Real, τ::Real, t::Real; noise::Real = 0) = CAR1(promote(μ, σ, τ, noise)..., Float64(t))

# A row alone has no likelihood: loops that do not carry the state of the rows stop here.
_car1_alone() = error("The outcome distribution CAR1 depends on the rows before. This function evaluates each row alone and does not support it.")
for f in (:logpdf, :pdf, :cdf, :quantile)
    @eval Distributions.$f(::CAR1, ::Real) = _car1_alone()
end
Base.rand(::Random.AbstractRNG, ::CAR1) = _car1_alone()
for f in (:censored, :truncated)
    @eval Distributions.$f(::CAR1, args...; kwargs...) = error("CAR1 cannot be censored or truncated: the likelihood of a censored row would need an integral over the rows around it. Use a censored outcome without autocorrelation, or declare two outcomes.")
end
Distributions.mean(d::CAR1) = d.μ
Distributions.var(d::CAR1) = d.σ^2 + d.s^2
Distributions.std(d::CAR1) = sqrt(var(d))

# Scalar Kalman filter with one slot per outcome column: mean `e` and variance `P` of the unit
# process after the last observed row, and the time and `τ` of that row.
_car1_state(n::Int, ::Type{T}) where {T} = (e = zeros(T, n), P = ones(T, n), t = fill(-Inf, n), τ = fill(NaN, n))

# Mean and variance of the unit process in the row of `d`, given the rows before.
@inline function _car1_predict(d::CAR1{T}, st, j) where {T}
    Δ = convert(_base_float(float(T)), d.t - st.t[j])   # Float32 for a fit in Float32
    isfinite(Δ) || return zero(d.μ), one(d.μ)
    Δ > 0 || iszero(Δ) && _primal(d.s) > 0 ||
        throw(ArgumentError("CAR1: two rows of one individual are at the same time or not in time order. Rows at the same time need `noise` > 0."))
    isequal(_primal(d.τ), st.τ[j]) || throw(ArgumentError("CAR1: `τ` must be the same in all rows of one individual."))
    return exp(-Δ / d.τ) * st.e[j], exp(-2 * Δ / d.τ) * st.P[j] - expm1(-2 * Δ / d.τ)
end

@inline _car1_given(d::CAR1, (m, P)) = Normal(d.μ + d.σ * m, sqrt(d.σ^2 * P + d.s^2); check_args = false)

@inline function _car1_push!(st, d::CAR1, (m, P), y, j)
    v = d.σ^2 * P + d.s^2
    st.e[j] = m + P * d.σ / v * (y - d.μ - d.σ * m)
    st.P[j] = P * d.s^2 / v
    st.t[j] = d.t
    st.τ[j] = _primal(d.τ)
    return nothing
end

# Distribution of `y` given the rows before; takes `y` into the state.
@inline _car1_next(d, y, st, j) = d
@inline function _car1_next(d::CAR1, y, st, j)
    p = _car1_predict(d, st, j)
    ismissing(y) || _car1_push!(st, d, p, y, j)
    return _car1_given(d, p)
end

@generated function _row_has_car1(obs, ::NamedTuple{C}) where {C}
    ex = false
    for col in C
        ex = :($ex || getproperty(obs, $(QuoteNode(col))) isa CAR1)
    end
    return ex
end

# Outcome columns of row `i` with every `CAR1` replaced by its conditional `Normal`.
@generated function _car1_row(obs, obs_series::NamedTuple{C}, i, st) where {C}
    vals = [:(_car1_next(getproperty(obs, $(QuoteNode(c))), getfield(obs_series, $(QuoteNode(c)))[i], st, $j)) for (j, c) in enumerate(C)]
    return :(NamedTuple{$C}(($(vals...),)))
end
