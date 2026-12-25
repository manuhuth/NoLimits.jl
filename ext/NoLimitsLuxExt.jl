module NoLimitsLuxExt

# Lux backend for NNParameters: building the parameter block and its forward pass. The
# NNParameters struct itself is generic in the chain type and stays in NoLimits, so only
# users who actually put a network in a model pay for Lux.

using Lux: Lux
using ComponentArrays
using Functors
using Optimisers
using Random: Xoshiro
import NoLimits: NNParameters, _nn_model_fun, _nn_axes_template, _to_type, _value_type,
    _check_nn_prior, Priorless, _check_param_length, _nl_within_enzyme
import NoLimits: _model_fun_stacked, _dense_layers

function NNParameters(
        chain::Lux.Chain; name::Symbol = :unnamed, function_name::Symbol,
        seed::Integer = 0, prior = Priorless(), calculate_se::Bool = false
    )
    rng = Xoshiro(seed)
    # Lux initialises in Float32; Float32 weights with Float64 inputs send conv layers to
    # NNlib's slow generic fallback (#405).
    init_params = Lux.f64(Lux.initialparameters(rng, chain))
    flat, reconstructor = Optimisers.destructure(init_params)
    T = Float64
    v = T.(flat)
    all(isfinite, v) ||
        throw(ArgumentError("NN parameter $(name) has non-finite initial parameters. Check the layer initializers and any zero-width layers."))
    l = fill(T(-Inf), length(v))
    u = fill(T(Inf), length(v))
    _check_nn_prior(prior, name, length(v))
    _warn_stateful_layers(chain, name)
    return NNParameters{T, typeof(v), typeof(chain), typeof(reconstructor)}(
        name, function_name, chain, v, reconstructor, l, u, prior, calculate_se
    )
end

# A likelihood needs a deterministic mean function, so Dropout, BatchNorm and other layers
# with a `training` state are evaluated in test mode (#403).
_nn_states(chain) = Lux.testmode(Lux.initialstates(Xoshiro(0), chain))

function _stateful_layers!(out, layer, st::NamedTuple, path)
    if haskey(st, :training)
        push!(out, "$(nameof(typeof(layer))) ($(path))")
        return out
    end
    for k in keys(st)
        sub = if hasproperty(layer, :layers) && layer.layers isa NamedTuple && haskey(layer.layers, k)
            layer.layers[k]
        else
            hasproperty(layer, k) ? getproperty(layer, k) : nothing
        end
        _stateful_layers!(out, sub, st[k], isempty(path) ? string(k) : "$(path).$(k)")
    end
    return out
end
_stateful_layers!(out, layer, st, path) = out

function _warn_stateful_layers(chain, name)
    layers = _stateful_layers!(String[], chain, Lux.initialstates(Xoshiro(0), chain), "")
    isempty(layers) && return nothing
    @warn "NN parameter $(name): stateful layer(s) $(join(layers, ", ")) are frozen in test mode (Dropout acts as the identity, normalisation layers use their fixed running statistics), because the likelihood needs a deterministic mean function."
    return nothing
end

# Positional rebuild plan of the per-layer parameter arrays: leaves hold the flat range and
# the array shape, so `_nn_take` infers for any chain (the recursive ComponentArray walk it
# replaces widened to `Any` for nested containers, #402).
struct _NNLeaf{N}
    range::UnitRange{Int}
    dims::NTuple{N, Int}
end

_nn_plan(ax::ComponentArrays.Axis, off::Int) = map(v -> _nn_plan(v, off), ComponentArrays.indexmap(ax))
_nn_plan(i::Int, off::Int) = i + off
function _nn_plan(v::ComponentArrays.ViewAxis, off::Int)
    r = ComponentArrays.viewindex(v)
    v.ax isa ComponentArrays.Axis && return _nn_plan(v.ax, off + first(r) - 1)
    return _NNLeaf(r .+ off, applicable(size, v.ax) ? size(v.ax) : (length(r),))
end

# Under Enzyme, layers get fresh arrays, not reshaped views of the flat vector or the input:
# Enzyme reverse mode through LuxLib's fused_dense! rule with aliased arrays corrupted the GC
# heap once the gradient ran on more than one thread (#375). Elsewhere views avoid copying
# every weight on each call (#708); the branch is a compile-time constant.
_nn_flat(θ::ComponentArray) = getdata(θ)
_nn_flat(θ) = θ
_nn_take(::Type{T}, θ, l::_NNLeaf) where {T} = reshape(T.(view(θ, l.range)), l.dims)
_nn_take(::Type{T}, θ, i::Int) where {T} = convert(T, θ[i])
_nn_take(::Type{T}, θ, plan::NamedTuple) where {T} = map(l -> _nn_take(T, θ, l), plan)
_nn_view(θ, l::_NNLeaf) = reshape(view(θ, l.range), l.dims)
_nn_view(θ, i::Int) = θ[i]
_nn_view(θ, plan::NamedTuple) = map(l -> _nn_view(θ, l), plan)
_nn_params(::Type{T}, θ, plan) where {T} = _nl_within_enzyme(nothing) ? _nn_take(T, θ, plan) : _nn_view(θ, plan)

# Vector inputs go in as one column: Lux's reshape(x, :, 1) would alias them, and BatchNorm
# needs a batch dimension. `l` is the first layer: token ids reach an Embedding
# unconverted, and a conv input without the trailing batch dimension gets it (#707).
_nn_input(::Type{T}, x::AbstractVector, l) where {T} = copyto!(Matrix{T}(undef, length(x), 1), x)
_nn_input(::Type{T}, x, l) where {T} = _to_type(T, x)
_nn_input(::Type, x::AbstractArray{<:Integer}, ::Lux.Embedding) = x
_nn_input(::Type, x::AbstractVector{<:Integer}, ::Lux.Embedding) = x
_nn_input(::Type{T}, x::AbstractArray, l::Lux.Conv) where {T} = _nn_conv_input(T, x, l)
_nn_input(::Type{T}, x::AbstractVector, l::Lux.Conv) where {T} = _nn_conv_input(T, x, l)
# Outside Enzyme a vector input of type T goes in as an aliasing column (#708). Before Julia
# 1.11 a reshape made the caller's vector non-resizable for good, so it is copied there.
_nn_input_alias(::Type{T}, x::Vector{T}, l) where {T} =
    _nl_within_enzyme(nothing) || l isa Lux.Conv || VERSION < v"1.11" ? _nn_input(T, x, l) :
    reshape(x, :, 1)
_nn_input_alias(::Type{T}, x, l) where {T} = _nn_input(T, x, l)
function _nn_conv_input(::Type{T}, x, l) where {T}
    N = length(l.kernel_size) + 2
    ndims(x) == N && return _to_type(T, x)
    ndims(x) == N - 1 && return reshape(_to_type(T, x), size(x)..., 1)
    throw(DimensionMismatch("The first Conv layer takes an input of rank $(N - 1) (spatial dimensions..., channels), e.g. (W, H, C) for a 2-D convolution, or of rank $(N) with a trailing batch dimension of 1; got size $(size(x))."))
end
_nn_first_layer(chain::Lux.Chain) = isempty(chain.layers) ? nothing : first(chain.layers)
_nn_output(::AbstractVector, y::AbstractMatrix, l) = y[:, 1]
_nn_output(::AbstractVector{<:Integer}, y::AbstractMatrix, ::Lux.Embedding) = y
_nn_output(x, y, l) = y

struct _LuxModelFun{T, C, S, A, P}
    chain::C
    st::S
    axes::A
    plan::P
    name::Symbol
    fname::Symbol
    n_par::Int
end

function _nn_model_fun(chain::Lux.Chain, p::NNParameters, ::Type{T}) where {T}
    st = Functors.fmap(y -> _to_type(T, y), _nn_states(chain))
    ps_axes = _nn_axes_template(p, T)
    plan = _nn_plan(only(ps_axes), 0)
    return _LuxModelFun{T, typeof(chain), typeof(st), typeof(ps_axes), typeof(plan)}(
        chain, st, ps_axes, plan, p.name, p.function_name, length(p.value)
    )
end

# Stacked form of `_model_fun_batch` (#406): samples without a batch dimension (vectors,
# token-id vectors for an Embedding, conv inputs of rank N - 1) of equal size go through
# the chain in one call, stacked in a trailing batch dimension; each output slice is shaped
# as the per-sample call returns it.
function _model_fun_stacked(f::_LuxModelFun, xs::AbstractVector, θ)
    isempty(xs) && return nothing
    l = _nn_first_layer(f.chain)
    x1 = first(xs)
    _nn_stackable(x1, l) || return nothing
    all(x -> typeof(x) == typeof(x1) && size(x) == size(x1), xs) || return nothing
    y = f(stack(xs), θ)
    y isa AbstractArray && ndims(y) >= 1 && size(y, ndims(y)) == length(xs) || return nothing
    return [_nn_unstack(x1, y, i, l) for i in eachindex(xs)]
end
function _dense_layers(f::_LuxModelFun)
    ls = values(f.chain.layers)
    all(l -> l isa Lux.Dense, ls) || return nothing
    return map(collect(zip(ls, values(f.plan)))) do (l, p)
        (; W = p.weight.range, p.weight.dims, b = haskey(p, :bias) ? p.bias.range : nothing, act = l.activation)
    end
end
_nn_stackable(x, l) = false
_nn_stackable(x::AbstractVector{<:Number}, l) = l !== nothing
_nn_stackable(x::AbstractArray{<:Number}, l::Lux.Conv) = ndims(x) == length(l.kernel_size) + 1
_nn_stackable(x::AbstractVector{<:Number}, l::Lux.Conv) = ndims(x) == length(l.kernel_size) + 1
_nn_unstack(x, y, i, l) = _nn_output(x, y[ntuple(_ -> Colon(), ndims(y) - 1)..., i:i], l)
_nn_unstack(::AbstractVector{<:Integer}, y, i, ::Lux.Embedding) = y[ntuple(_ -> Colon(), ndims(y) - 1)..., i]

function (f::_LuxModelFun)(x, θ)
    _check_param_length("NN", f.name, f.fname, θ, f.n_par)
    return _lux_forward(f, x, θ, promote_type(eltype(θ), _value_type(x)))
end

function _lux_forward(f::_LuxModelFun{T}, x, θ, ::Type{T}) where {T}
    ps = _nn_params(T, _nn_flat(θ), f.plan)
    l = _nn_first_layer(f.chain)
    return _nn_output(x, first(Lux.apply(f.chain, _nn_input_alias(T, x, l), ps, f.st)), l)
end

# Mixed element types (Float64 weights with dual inputs, e.g. the inner random-effect
# solves of Laplace, or the reverse): Lux layers promote internally, so the weights
# are NOT copied into the promoted type - converting all of them on every call (one
# call per observation row) was ~64% of the network time of a Lux latent-variable model
# (hard suite N03). Only the (small) input is converted.
function _lux_forward(f::_LuxModelFun, x, θ, ::Type{TT}) where {TT}
    l = _nn_first_layer(f.chain)
    return _nn_output(x, first(Lux.apply(f.chain, _nn_input(TT, x, l), ComponentArray(θ, f.axes), f.st)), l)
end

end
