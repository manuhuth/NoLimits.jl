#Functions from NoLimits dont have to be imported

using ComponentArrays
using Distributions
using LinearAlgebra
using Random
using Functors
import ForwardDiff
import StaticArrays

export @fixedEffects
export get_collect_names
export FixedEffects
export logprior
export get_transforms
export get_names
export get_flat_names
export get_θ0_untransformed
export get_θ0_transformed
export get_bounds_untransformed
export get_bounds_transformed
export get_transform
export get_inverse_transform
export get_priors
export get_se_mask
export get_se_names
export get_model_funs
export get_params

struct FixedEffectsMeta
    names::Vector{Symbol}
    flat_names::Vector{Symbol}
end

struct FixedEffectsValues
    θ0_untransformed::ComponentArray
    θ0_transformed::ComponentArray
end

struct FixedEffectsBounds
    untransformed::Tuple{ComponentArray, ComponentArray}
    transformed::Tuple{ComponentArray, ComponentArray}
end

struct FixedEffectsTransforms{F <: ForwardTransform, I <: InverseTransform}
    forward::F
    inverse::I
end

struct FixedEffectsExtras{P <: NamedTuple, MF <: NamedTuple, PA <: NamedTuple}
    priors::P
    se_mask_transformed::Vector{Bool}
    se_names_transformed::Vector{Symbol}
    model_funs::MF
    params::PA
end

"""
    FixedEffects

Compiled representation of a `@fixedEffects` block. Contains initial parameter values,
bounds, forward/inverse transforms, priors, SE masks, and model functions (NNs, splines,
soft trees, NPFs).

Use accessor functions rather than accessing fields directly.
"""
struct FixedEffects{E <: FixedEffectsExtras, TR <: FixedEffectsTransforms}
    meta::FixedEffectsMeta
    values::FixedEffectsValues
    bounds::FixedEffectsBounds
    transforms::TR
    extras::E
end

"""
    get_transforms(fe::FixedEffects) -> FixedEffectsTransforms

Return the `ForwardTransform` / `InverseTransform` pair for this parameter block.
"""
get_transforms(fe::FixedEffects) = fe.transforms

"""
    get_names(fe::FixedEffects) -> Vector{Symbol}

Return the top-level parameter names as declared in `@fixedEffects`.
"""
get_names(fe::FixedEffects) = fe.meta.names

"""
    get_flat_names(fe::FixedEffects) -> Vector{Symbol}

Return the flattened parameter names on the transformed scale (e.g. matrix entries
and vector elements are expanded element-wise).
"""
get_flat_names(fe::FixedEffects) = fe.meta.flat_names

"""
    get_θ0_untransformed(fe::FixedEffects) -> ComponentArray

Return a copy of the initial parameter vector on the natural (untransformed) scale.
"""
get_θ0_untransformed(fe::FixedEffects) = copy(fe.values.θ0_untransformed)

"""
    get_θ0_transformed(fe::FixedEffects) -> ComponentArray

Return a copy of the initial parameter vector on the transformed (optimization) scale.
"""
get_θ0_transformed(fe::FixedEffects) = copy(fe.values.θ0_transformed)

"""
    get_bounds_untransformed(fe::FixedEffects) -> Tuple{ComponentArray, ComponentArray}

Return copies of the `(lower, upper)` bounds on the natural scale.
"""
get_bounds_untransformed(fe::FixedEffects) = map(copy, fe.bounds.untransformed)

"""
    get_bounds_transformed(fe::FixedEffects) -> Tuple{ComponentArray, ComponentArray}

Return copies of the `(lower, upper)` bounds on the transformed scale.
"""
get_bounds_transformed(fe::FixedEffects) = map(copy, fe.bounds.transformed)

"""
    get_transform(fe::FixedEffects) -> ForwardTransform

Return the callable `ForwardTransform` that maps a natural-scale `ComponentArray`
to the optimization scale.
"""
get_transform(fe::FixedEffects) = fe.transforms.forward

"""
    get_inverse_transform(fe::FixedEffects) -> InverseTransform

Return the callable `InverseTransform` that maps an optimization-scale `ComponentArray`
back to the natural scale.
"""
get_inverse_transform(fe::FixedEffects) = fe.transforms.inverse

"""
    get_priors(fe::FixedEffects) -> NamedTuple

Return a `NamedTuple` mapping each parameter name to its prior distribution
(or `Priorless()` if none was specified).
"""
get_priors(fe::FixedEffects) = fe.extras.priors

"""
    get_se_mask(fe::FixedEffects) -> Vector{Bool}

Return a Boolean mask over the flattened transformed parameter vector indicating
which elements should be included in standard-error calculations.
"""
get_se_mask(fe::FixedEffects) = fe.extras.se_mask_transformed

"""
    get_se_names(fe::FixedEffects) -> Vector{Symbol}

Return the flat parameter names for which `calculate_se = true`.
"""
get_se_names(fe::FixedEffects) = fe.extras.se_names_transformed

"""
    get_model_funs(fe::FixedEffects) -> NamedTuple

Return a `NamedTuple` of callable model functions derived from `NNParameters`,
`SoftTreeParameters`, `SplineParameters`, and `NPFParameter` blocks.
Each function has the signature matching its block type's `function_name`.
"""
get_model_funs(fe::FixedEffects) = fe.extras.model_funs

"""
    get_params(fe::FixedEffects) -> NamedTuple

Return the raw parameter block structs as a `NamedTuple` keyed by parameter name.
"""
get_params(fe::FixedEffects) = fe.extras.params

"""
    get_collect_names(fe::FixedEffects) -> Vector{Symbol}

Return the names of fixed-effect parameters whose untransformed values must be
materialised (via `collect`) before use in formula functions.

`ComponentArray` returns `SubArray` views for multi-element parameters. For
`ProbabilityVector` and `DiscreteTransitionMatrix` parameters the probability
values must be a concrete `Vector` or `Matrix` (not a view) so that
`Distributions.Categorical(p)` and similar constructors work correctly under
both `Float64` and `ForwardDiff.Dual` element types.
"""
function get_collect_names(fe::FixedEffects)
    params = get_params(fe)
    names = Symbol[]
    for name in get_names(fe)
        p = getfield(params, name)
        if p isa ProbabilityVector || p isa DiscreteTransitionMatrix ||
                p isa ContinuousTransitionMatrix
            push!(names, name)
        end
    end
    return names
end

"""
    logprior(fe::FixedEffects, θ_untransformed::ComponentArray) -> Real

Compute the total log-prior of all parameters with assigned priors, evaluated at
the natural-scale parameter vector `θ_untransformed`. Returns `0.0` if all priors
are `Priorless()`.
"""
function logprior(fe::FixedEffects, θ_untransformed::ComponentArray)
    return logprior(fe.extras.priors, θ_untransformed)
end

# Subset a name-keyed ComponentArray (or any property container) to `names` in
# order — the standard free-parameter extraction used across the fit entry points.
@inline function _ca_subset(x, names)
    return ComponentArray(
        NamedTuple{Tuple(names)}(
            Tuple(
                getproperty(x, n)
                    for n in names
            )
        )
    )
end

# Accumulator type of sums over terms of eltype `T`: Float32 for Float32 values and their
# duals (#412), Float64 otherwise.
_acc_real(::Type{T}) where {T} = ForwardDiff.valtype(T) === Float32 ? Float32 : Float64

function logprior(priors::NamedTuple, θ::ComponentArray)
    # getproperty (a view), not θ[name] (which copies array-valued components) —
    # logpdf is evaluated on identical values either way, and this runs per
    # MAP/profile/wald objective evaluation. Typed zero keeps the accumulator
    # concrete under Dual-θ gradient sweeps. The names are unrolled as constants:
    # a runtime Symbol makes both lookups dynamic and boxes the accumulator.
    total = zero(promote_type(eltype(θ), _acc_real(eltype(θ))))
    return _logprior_sum(total, priors, θ)
end

# Sums in key order, as the former loop over `keys(priors)`.
@generated function _logprior_sum(total, priors::NamedTuple{N, TT}, θ) where {N, TT}
    ex = Expr(:block, :(acc = total))
    for (k, name) in enumerate(N)
        P = fieldtype(TT, k)
        P <: Priorless && continue
        q = QuoteNode(name)
        term = :(acc += _logprior_eval(p, getproperty(θ, $q)))
        # an abstractly typed field may still hold a Priorless at run time
        push!(
            ex.args, :(p = getfield(priors, $q)),
            isconcretetype(P) ? term : :(p isa Priorless || $term)
        )
    end
    push!(ex.args, :(return acc))
    return ex
end

function _with_name_kw(rhs::Expr, name::Symbol)
    if rhs.head != :call
        return rhs
    end
    has_params = !isempty(rhs.args) && rhs.args[2] isa Expr &&
        rhs.args[2].head == :parameters
    if has_params
        params = rhs.args[2]
        for arg in params.args
            if arg isa Expr && arg.head == :(=) && arg.args[1] == :name
                return rhs
            end
        end
        push!(params.args, Expr(:(=), :name, QuoteNode(name)))
        return rhs
    else
        params = Expr(:parameters, Expr(:(=), :name, QuoteNode(name)))
        return Expr(:call, rhs.args[1], params, rhs.args[2:end]...)
    end
end

# Parameter-block constructors owned by NoLimits. The macro resolves these call heads
# to this module so models build even when another loaded package (e.g. Makie, which
# exports `RealVector`) puts a same-named binding into the caller's namespace.
const _PARAM_BLOCK_CTORS = (
    :RealNumber, :RealVector, :RealPSDMatrix, :RealLiePSDMatrix, :RealSDCorrelationMatrix,
    :RealDiagonalMatrix, :ProbabilityVector, :DiscreteTransitionMatrix,
    :ContinuousTransitionMatrix, :NNParameters, :FFNNParameters, :SoftTreeParameters,
    :SplineParameters, :NPFParameter,
)

# Last symbol of a call head (`f`, `Mod.f`, or a GlobalRef), or `nothing`.
function _fe_call_head_symbol(fn)
    fn isa Symbol && return fn
    fn isa GlobalRef && return fn.name
    if fn isa Expr && fn.head == :.
        last = fn.args[end]
        last isa QuoteNode && (last = last.value)
        last isa Symbol && return last
    end
    return nothing
end

# A parameter block is a type, so its constructor is capitalized. Operators and ordinary
# functions (`a = 1 + 2`) must not get a `name =` kwarg spliced in (#313); user-defined
# blocks are allowed, hence the capitalization rule rather than the allowlist.
function _fe_is_param_block_call(rhs::Expr)
    sym = _fe_call_head_symbol(rhs.args[1])
    sym === nothing && return false
    sym in _PARAM_BLOCK_CTORS && return true
    return isuppercase(first(string(sym)))
end

function _qualify_ctor_head(ex::Expr)
    head = ex.args[1]
    if head isa Symbol && head in _PARAM_BLOCK_CTORS
        return Expr(:call, GlobalRef(@__MODULE__, head), ex.args[2:end]...)
    end
    return ex
end

function _parse_fixed_effects(block::Expr)
    block.head == :block || error("@fixedEffects expects a begin ... end block.")
    names = Symbol[]
    exprs = Expr[]
    ln = nothing
    for stmt in block.args
        if stmt isa LineNumberNode
            ln = stmt
            continue
        end
        stmt isa Expr || error("Invalid statement in @fixedEffects block." * _stmt_loc(ln, stmt))
        stmt.head == :(=) || error("Only assignments are allowed in @fixedEffects block." * _stmt_loc(ln, stmt))
        lhs, rhs = stmt.args
        lhs isa Symbol || error("Left-hand side must be a symbol in @fixedEffects block." * _stmt_loc(ln, stmt))
        lhs in names &&
            error("Duplicate fixed effect $(lhs) in @fixedEffects block; parameter names must be unique." * _stmt_loc(ln, stmt))
        rhs isa Expr && rhs.head == :call ||
            error("Right-hand side must be a constructor call in @fixedEffects block." * _stmt_loc(ln, stmt))
        _fe_is_param_block_call(rhs) ||
            error("Right-hand side of `$(lhs) = ...` in @fixedEffects must be a parameter-block constructor call such as RealNumber(...); got `$(rhs)`." * _stmt_loc(ln, stmt))
        push!(names, lhs)
        push!(exprs, _qualify_ctor_head(_with_name_kw(rhs, lhs)))
    end
    return names, exprs
end

"""
    @fixedEffects begin
        name = ParameterBlockType(...)
        ...
    end

Compile a block of fixed-effect parameter declarations into a [`FixedEffects`](@ref) struct.

Each statement must be an assignment `name = constructor(...)` where the right-hand side
is a parameter block constructor: [`RealNumber`](@ref), [`RealVector`](@ref),
[`RealPSDMatrix`](@ref), [`RealLiePSDMatrix`](@ref), [`RealSDCorrelationMatrix`](@ref), [`RealDiagonalMatrix`](@ref),
[`ProbabilityVector`](@ref), [`DiscreteTransitionMatrix`](@ref),
[`ContinuousTransitionMatrix`](@ref), [`NNParameters`](@ref), [`FFNNParameters`](@ref),
[`SoftTreeParameters`](@ref), [`SplineParameters`](@ref), or [`NPFParameter`](@ref).
The macro also accepts any other call whose function name starts with an uppercase letter
(for example a user-defined parameter block type).

The LHS symbol becomes the parameter name and is automatically injected as the `name`
keyword argument into each constructor.

The `@fixedEffects` block is typically used inside `@Model`. It can also be used
standalone to construct a `FixedEffects` object directly.
"""
macro fixedEffects(block)
    names, exprs = _parse_fixed_effects(block)
    isempty(names) && return :(build_fixed_effects(NamedTuple()))
    assigns = [:($(names[i]) = $(esc(exprs[i]))) for i in eachindex(names)]
    nt = Expr(:tuple, (Expr(:(=), names[i], names[i]) for i in eachindex(names))...)
    return quote
        $(assigns...)
        build_fixed_effects($nt)
    end
end

function _value_type(val)
    val isa Number && return typeof(val)
    val isa AbstractArray && return eltype(val)
    return Float64
end

function _infer_scalar_type(values)
    T = Float64
    for v in values
        T = promote_type(T, _value_type(v))
    end
    return T
end

function _to_type(::Type{T}, x) where {T}
    x isa Number && return T(x)
    x isa AbstractArray && return T.(x)
    return x
end

# Batched model-function evaluation (#406). `_model_fun_batch(f, xs, w, stacked)` returns
# what `map(x -> f(x, w), xs)` returns. A model function that can evaluate stacked inputs
# in one call (Lux chains, NoLimitsLuxExt) adds a `_model_fun_stacked` method; `nothing`
# means no stacked form for these inputs. `stacked` is the verdict of
# `_model_fun_stack_ok` on the same inputs.
_model_fun_stacked(f, xs, w) = nothing

# Layers `act.(W x .+ b)` of a dense network in the order of evaluation: `W` and `b` positions
# in the flat parameters (`b`: `nothing` without a bias), `dims` the size of the weight matrix.
# With a method the gradient of the network is backpropagated by hand (`_dense_vjp`).
_dense_layers(f) = nothing

struct _ApplyModelFun{F, W}
    f::F
    w::W
end
@inline (a::_ApplyModelFun)(x) = a.f(x, a.w)
_model_fun_loop(f, xs, w) = map(_ApplyModelFun(f, w), xs)

function _model_fun_batch(f, xs, w, stacked::Bool)
    stacked || return _model_fun_loop(f, xs, w)
    y = _model_fun_stacked(f, xs, w)
    return y === nothing ? _model_fun_loop(f, xs, w) : y
end

# A chain need not act on each sample of a batch separately (e.g. a function reducing over
# the last dimension), so the stacked result is compared with the per-sample one once.
function _model_fun_stack_ok(f, xs, w; rtol::Real = 1.0e-10)
    length(xs) < 2 && return false
    y = _model_fun_stacked(f, xs, w)
    y === nothing && return false
    ref = _model_fun_loop(f, xs, w)
    typeof(y) == typeof(ref) || return false
    return all(eachindex(ref)) do i
        a, b = y[i], ref[i]
        tol = eltype(b) === Float32 ? sqrt(eps(Float32)) : rtol   # Float32 fits (#412)
        size(a) == size(b) && LinearAlgebra.norm(a .- b) <= tol * max(LinearAlgebra.norm(b), 1)
    end
end

# Parameter blocks validate the *closed* natural-scale constraint, but every transform
# needs the open interior: 0 on :log, a singular PSD matrix, a zero simplex weight or
# zero off-diagonal rate all map to -Inf/NaN. Those become an optimizer start the fit
# reports as an immediate "converged" optimum, so they are rejected here (#249).
function _check_transformed_finite(θt, flat_names, what::AbstractString)
    for i in eachindex(θt)
        isfinite(θt[i]) && continue
        label = length(flat_names) == length(θt) ? string(flat_names[i]) : "flat index $(i)"
        throw(
            ArgumentError(
                "$(what) for $(label) maps to $(θt[i]) on the transformed scale. The value sits on the boundary of its transform's domain (e.g. 0 on a :log scale, a singular matrix on :cholesky/:expm, a zero probability on :stickbreak, a zero rate on :lograterows). Move it strictly inside the domain."
            )
        )
    end
    return nothing
end

function _forward_or_argerror(transform, θu)
    return try
        transform(θu)
    catch e
        (e isa PosDefException || e isa DomainError) || rethrow(e)
        throw(
            ArgumentError(
                "Declared starting values could not be transformed: $(e). The scale of a covariance matrix needs a strictly positive definite matrix, not merely positive semi-definite."
            )
        )
    end
end

@once function build_fixed_effects(params::NamedTuple; scalar_type::Union{Nothing, Type} = nothing)
    names = Symbol[collect(keys(params))...]

    if isempty(names)
        empty_nt = NamedTuple()
        θ0 = ComponentArray(empty_nt)
        bounds = (ComponentArray(empty_nt), ComponentArray(empty_nt))
        specs = TransformSpec[]
        transform = ForwardTransform(Symbol[], specs, getaxes(θ0), 0)
        inverse_transform = InverseTransform(Symbol[], specs, getaxes(θ0), 0)
        meta = FixedEffectsMeta(Symbol[], Symbol[])
        values = FixedEffectsValues(θ0, θ0)
        bounds_obj = FixedEffectsBounds(bounds, bounds)
        transforms = FixedEffectsTransforms(transform, inverse_transform)
        extras = FixedEffectsExtras(NamedTuple(), Bool[], Symbol[], NamedTuple(), empty_nt)
        return FixedEffects(meta, values, bounds_obj, transforms, extras)
    end

    value_pairs = Pair{Symbol, Any}[]
    lower_pairs = Pair{Symbol, Any}[]
    upper_pairs = Pair{Symbol, Any}[]
    specs = TransformSpec[]
    priors = Pair{Symbol, Any}[]
    se_flags = Dict{Symbol, Bool}()
    model_fun_pairs = Pair{Symbol, Any}[]

    for name in names
        p = getfield(params, name)
        push!(value_pairs, name => _param_value(p))
        push!(lower_pairs, name => _param_lower(p))
        push!(upper_pairs, name => _param_upper(p))
        push!(specs, _param_spec(name, p))
        push!(priors, name => p.prior)
        se_flags[name] = p.calculate_se
    end

    scalar_T = scalar_type === nothing ? _infer_scalar_type(last.(value_pairs)) : scalar_type
    for name in names
        p = getfield(params, name)
        _collect_model_fun!(p, model_fun_pairs, scalar_T)
    end
    # A shared `function_name` used to resolve to the last block silently.
    fun_names = first.(model_fun_pairs)
    dup_funs = unique(s for s in fun_names if count(==(s), fun_names) > 1)
    isempty(dup_funs) ||
        error("Parameter blocks share the function_name $(join(string.(dup_funs), ", ")). Each approximator needs a unique function_name.")

    θ0_untransformed = ComponentArray(NamedTuple{Tuple(first.(value_pairs))}(Tuple(last.(value_pairs))))
    bounds_untransformed = (
        ComponentArray(NamedTuple{Tuple(first.(lower_pairs))}(Tuple(last.(lower_pairs)))),
        ComponentArray(NamedTuple{Tuple(first.(upper_pairs))}(Tuple(last.(upper_pairs)))),
    )

    # Bootstrap with the legacy (dynamic) transform to learn the output layout, then
    # rebuild the transforms with precomputed axes so applications use the type-stable
    # assembly path (required for Enzyme; see ParameterTranformations.jl).
    transform0 = ForwardTransform(names, specs)
    θ0_transformed = _forward_or_argerror(transform0, θ0_untransformed)
    _check_transformed_finite(
        θ0_transformed, _flatten_by_specs(θ0_transformed, names, specs),
        "Declared starting value"
    )
    transform = ForwardTransform(
        names, specs, getaxes(θ0_transformed), length(θ0_transformed)
    )
    inverse_transform = InverseTransform(
        names, specs, getaxes(θ0_untransformed), length(θ0_untransformed)
    )
    bounds_transformed = _transform_bounds(
        bounds_untransformed, names, specs; params = params
    )
    _check_lie_start_in_bounds(θ0_transformed, bounds_transformed, names, specs)

    flat_names = _flatten_by_specs(θ0_transformed, names, specs)
    _check_component_name_clash(names, specs, θ0_transformed, θ0_untransformed)

    # Keep untransformed values/bounds in top-level (name -> value) shape.

    se_mask = _se_mask(θ0_transformed, names, specs, se_flags)
    se_names = [flat_names[i] for i in eachindex(se_mask) if se_mask[i]]

    model_funs = NamedTuple(model_fun_pairs)
    priors_nt = NamedTuple{Tuple(first.(priors))}(Tuple(last.(priors)))

    meta = FixedEffectsMeta(names, flat_names)
    values = FixedEffectsValues(θ0_untransformed, θ0_transformed)
    bounds = FixedEffectsBounds(bounds_untransformed, bounds_transformed)
    transforms = FixedEffectsTransforms(transform, inverse_transform)
    extras = FixedEffectsExtras(priors_nt, se_mask, se_names, model_funs, params)

    return FixedEffects(meta, values, bounds, transforms, extras)
end

# Every parameter block stores its (initial) value in `.value`.
_param_value(p::AbstractParameterBlock) = p.value

# Blocks with explicit user-settable bounds store them in `.lower`/`.upper`;
# the constrained blocks (PSD/diagonal/simplex/transition) derive theirs below.
const _ExplicitBoundsBlock = Union{
    RealNumber, RealVector, NNParameters, NPFParameter,
    SoftTreeParameters, SplineParameters,
}
_param_lower(p::_ExplicitBoundsBlock) = p.lower
_param_upper(p::_ExplicitBoundsBlock) = p.upper

# Natural-scale bounds on the matrix entries are unbounded; the bounds on eigenvalues and SDs
# are applied on the transformed slots in `_transform_bounds`.
function _param_lower(p::_PSDBlock)
    return fill(-Inf, size(p.value))
end

function _param_lower(p::RealDiagonalMatrix)
    return fill(-Inf, length(p.value))
end

function _param_lower(p::ProbabilityVector)
    return fill(zero(eltype(p.value)), length(p.value))
end

function _param_lower(p::DiscreteTransitionMatrix)
    return fill(zero(eltype(p.value)), size(p.value))
end

function _param_lower(p::ContinuousTransitionMatrix)
    # Off-diagonal entries must be ≥ 0; diagonal has no lower bound (it's derived).
    n = size(p.value, 1)
    T = eltype(p.value)
    lb = fill(zero(T), n, n)
    for i in 1:n
        lb[i, i] = T(-Inf)
    end
    return lb
end

function _param_upper(p::_PSDBlock)
    return fill(Inf, size(p.value))
end

function _param_upper(p::RealDiagonalMatrix)
    return fill(Inf, length(p.value))
end

function _param_upper(p::ProbabilityVector)
    return fill(one(eltype(p.value)), length(p.value))
end

function _param_upper(p::DiscreteTransitionMatrix)
    return fill(one(eltype(p.value)), size(p.value))
end

function _param_upper(p::ContinuousTransitionMatrix)
    return fill(Inf, size(p.value))
end
function _param_spec(name::Symbol, p::RealNumber)
    return TransformSpec(name, p.scale, (1, 1), nothing)
end

function _param_spec(name::Symbol, p::RealVector)
    scales = p.scale  # Vector{_ScaleKind}
    n = length(p.value)
    first_scale = scales[1]
    if all(s -> s === first_scale, scales)
        return TransformSpec(name, first_scale, (n, 1), nothing)
    else
        return TransformSpec(name, :elementwise, (n, 1), collect(scales))
    end
end

function _param_spec(name::Symbol, p::RealPSDMatrix)
    return TransformSpec(name, p.scale, size(p.value), nothing, nothing, p.sinh_width)
end

function _param_spec(name::Symbol, p::RealSDCorrelationMatrix)
    n = size(p.value, 1)
    ij = [(i, j) for j in 1:n for i in j:n]
    isfixed((i, j)) = i == j && i in p.fixed_sds
    fixed = findall(isfixed, ij)
    logsd = [log(p.value[i, i]) / 2 for (i, _) in ij[fixed]]
    layout = LiePSDLayout(n, ones(Int, n), findall(!isfixed, ij), fixed, logsd)
    return TransformSpec(name, p.scale, size(p.value), nothing, layout)
end

function _param_spec(name::Symbol, p::RealLiePSDMatrix)
    layout = _build_lie_layout(p.value, p.blocks, p.fixed_eigenvalues)
    return TransformSpec(name, :lie, size(p.value), nothing, layout)
end

function _param_spec(name::Symbol, p::RealDiagonalMatrix)
    return TransformSpec(name, :log, (length(p.value), 1), nothing)
end

function _param_spec(name::Symbol, p::NNParameters)
    return TransformSpec(name, :identity, (length(p.value), 1), nothing)
end

function _param_spec(name::Symbol, p::NPFParameter)
    return TransformSpec(name, :identity, (length(p.value), 1), nothing)
end

function _param_spec(name::Symbol, p::SoftTreeParameters)
    return TransformSpec(name, :identity, (length(p.value), 1), nothing)
end

function _param_spec(name::Symbol, p::SplineParameters)
    return TransformSpec(name, :identity, (length(p.value), 1), nothing)
end

function _param_spec(name::Symbol, p::ProbabilityVector)
    k = length(p.value)
    return TransformSpec(name, :stickbreak, (k, 1), nothing)
end

function _param_spec(name::Symbol, p::DiscreteTransitionMatrix)
    n = size(p.value, 1)
    return TransformSpec(name, :stickbreakrows, (n, n), nothing)
end

function _param_spec(name::Symbol, p::ContinuousTransitionMatrix)
    n = size(p.value, 1)
    return TransformSpec(name, :lograterows, (n, n), nothing)
end
# NN parameters are rebuilt from the flat vector via ComponentArray axes instead of
# the Optimisers.Restructure closure: Restructure goes through Functors.fmap, whose
# IdDict cache lookups (`jl_eqtable_get`) have no Enzyme forward-mode rule. The
# ComponentArray construction is also type-stable and skips the per-call fmap
# conversion the old path always performed (`eltype(::NamedTuple)` is never `=== T`).
# Layout equality with the destructure order used for `p.value` is asserted at
# model-build time via `_check_nn_flat_layout`.
function _nn_axes_template(p::NNParameters, ::Type{T}) where {T}
    ps_template = Functors.fmap(y -> _to_type(T, y), p.reconstructor(p.value))
    ps_ca = ComponentArray(ps_template)
    _check_nn_flat_layout(p, ps_ca, T)
    return getaxes(ps_ca)
end

function _check_nn_flat_layout(p::NNParameters, ps_ca::ComponentArray, ::Type{T}) where {T}
    collect(ps_ca) == _to_type(T, p.value) ||
        error("NN parameter $(p.name): ComponentArray flat layout does not match the Optimisers.destructure order of the stored value. Cannot build $(p.function_name).")
    return nothing
end

# Network and tree model functions check the parameter length on every call, because a
# random-effect vector used as weights has a length known only at run time (#533).
@noinline function _param_length_error(kind::String, name::Symbol, fname::Symbol, n::Integer, expected::Integer)
    throw(DimensionMismatch("$(kind) parameter $(name): $(fname) was called with a parameter vector of length $(n); it expects $(expected)."))
end
@inline function _check_param_length(kind::String, name::Symbol, fname::Symbol, θ, expected::Int)
    length(θ) == expected || _param_length_error(kind, name, fname, length(θ), expected)
    return nothing
end

function _collect_model_fun!(p::NNParameters, model_fun_pairs, ::Type{T}) where {T}
    push!(model_fun_pairs, p.function_name => _nn_model_fun(p.chain, p, T))
    return nothing
end

# Backend-specific forward pass. Methods live in NoLimitsLuxExt and
# NoLimitsSimpleChainsExt; dispatch is on the chain object rather than on NNParameters'
# chain type parameter, so neither extension has to name the other's types (and so the
# free `Type{T}` cannot interfere with specificity).
function _nn_model_fun(chain, p::NNParameters, ::Type{T}) where {T}
    return error("NN parameter $(p.name): no forward pass is defined for a chain of type $(typeof(chain)). A `Lux.Chain` needs `using Lux` and a `SimpleChains.SimpleChain` needs `using SimpleChains`; both are optional dependencies of NoLimits.")
end

# NoLimitsSimpleChainsExt returns `true` for a `SimpleChain`.
_is_simplechain(chain) = false

# SoftTree parameters are rebuilt positionally from the flat vector
# (`softtree_params_from_flat`) instead of via the Optimisers.Restructure closure —
# same Enzyme rationale as for NNParameters above. Layout equality with the
# destructure order is asserted at model-build time.
function _check_softtree_flat_layout(p::SoftTreeParameters, tree::SoftTree)
    p_pos = softtree_params_from_flat(p.value, tree)
    p_ref = p.reconstructor(p.value)
    (
        p_pos.node_weights == p_ref.node_weights &&
            p_pos.node_biases == p_ref.node_biases &&
            p_pos.leaf_values == p_ref.leaf_values
    ) ||
        error("SoftTree parameter $(p.name): positional flat layout does not match the Optimisers.destructure order of the stored value. Cannot build $(p.function_name).")
    return nothing
end

function _collect_model_fun!(p::SoftTreeParameters, model_fun_pairs, ::Type{T}) where {T}
    tree = SoftTree(p.input_dim, p.depth, p.n_output)
    _check_softtree_flat_layout(p, tree)
    name, fname, n_par = p.name, p.function_name, length(p.value)
    return push!(
        model_fun_pairs,
        p.function_name => (x, θ) -> begin
            _check_param_length("SoftTree", name, fname, θ, n_par)
            TT = promote_type(eltype(θ), _value_type(x))
            if TT === T
                return tree(_to_type(T, x), softtree_params_from_flat(_to_type(T, θ), tree))
            end
            return tree(_to_type(TT, x), softtree_params_from_flat(_to_type(TT, θ), tree))
        end
    )
end

function _collect_model_fun!(p::SplineParameters, model_fun_pairs, ::Type{T}) where {T}
    return push!(
        model_fun_pairs,
        p.function_name => (x, θ) -> begin
            TT = promote_type(eltype(θ), _value_type(x))
            if TT === T
                return bspline_eval(_to_type(T, x), _to_type(T, θ), p.knots, p.degree)
            end
            return bspline_eval(_to_type(TT, x), _to_type(TT, θ), p.knots, p.degree)
        end
    )
end
# The NormalizingPlanarFlow flat-θ constructor rebuilds the planar chain
# positionally (`_planar_chain_from_flat`) instead of via the stored
# Optimisers.Restructure — same Enzyme rationale as for NNParameters/SoftTree
# above. Layout equality with the destructure order is asserted at model-build time.
function _check_npf_flat_layout(p::NPFParameter)
    bij = _planar_chain_from_flat(p.value, p.n_input)
    flat_ref, _ = Optimisers.destructure(bij)
    flat_ref == p.value ||
        error("NPF parameter $(p.name): positional flat layout does not match the Optimisers.destructure order of the stored value. Cannot build NPF_$(p.name).")
    return nothing
end

function _collect_model_fun!(p::NPFParameter, model_fun_pairs, ::Type{T}) where {T}
    key = Symbol("NPF_", p.name)
    q0T = _adapt_base_dist(p.base_dist, T)
    _check_npf_flat_layout(p)
    return push!(
        model_fun_pairs,
        key => (θ) -> begin
            TT = eltype(θ)
            if TT === T
                return NormalizingPlanarFlow(_to_type(T, θ), p.reconstructor, q0T)
            end
            q0 = _adapt_base_dist(p.base_dist, TT)
            return NormalizingPlanarFlow(_to_type(TT, θ), p.reconstructor, q0)
        end
    )
end

# Adapt base distribution element type for ForwardDiff compatibility.
# MvNormal is re-parameterized with typed mean/cov; other distributions are used as-is.
# The covariance STRUCTURE is preserved: densifying a ScalMat/PDiagMat to a full
# PDMat would route logpdf through a LAPACK triangular solve (`trtrs`), which
# Enzyme forward mode cannot handle under runtime activity ("Runtime Activity not
# yet implemented for Forward-Mode BLAS calls"); the scalar/diagonal forms use
# plain dot/loops instead.
function _adapt_base_dist(
        d::MvNormal{<:Real, <:Distributions.PDMats.ScalMat}, ::Type{T}
    ) where {T}
    return MvNormal(T.(mean(d)), Distributions.PDMats.ScalMat(length(d), T(d.Σ.value)))
end
function _adapt_base_dist(
        d::MvNormal{<:Real, <:Distributions.PDMats.PDiagMat}, ::Type{T}
    ) where {T}
    return MvNormal(T.(mean(d)), Distributions.PDMats.PDiagMat(T.(d.Σ.diag)))
end
function _adapt_base_dist(d::MvNormal, ::Type{T}) where {T}
    return MvNormal(T.(mean(d)), Matrix{T}(cov(d)))
end
_adapt_base_dist(d, ::Type{T}) where {T} = d
function _collect_model_fun!(p, model_fun_pairs, ::Type{T}) where {T}
    return nothing
end

function _logprior_eval(prior::Distribution, val)
    return logpdf(prior, val)
end

# An edge of the support can come back from the transformed scale just outside it
# (`exp(log(10.0)) > 10.0`), and a Dual on the edge with an outward seed compares as outside
# (`_edge_inside`); the density is 0 there. On the edge itself the derivative can be NaN
# (`Gamma(1, 2)` at 0). Such a value is shifted just inside the edge, which keeps its derivative.
_ad_finite(x::Real) = isfinite(x)
_ad_finite(x::ForwardDiff.Dual) = _ad_finite(ForwardDiff.value(x)) && all(_ad_finite, ForwardDiff.partials(x).values)

function _logprior_eval(prior::UnivariateDistribution, val::Real)
    lp = logpdf(prior, val)
    _ad_finite(lp) && return lp
    x = float(_primal(val))
    for (edge, s) in zip(_edge_support(prior), (-1, 1))
        isfinite(edge) && isapprox(x, edge; rtol = 1000 * eps(typeof(x))) && _edge_density_finite(prior, edge) &&
            return logpdf(prior, val - oftype(val, x - _edge_inside(oftype(x, edge), s)))
    end
    return lp
end

# The same for each element of a product of univariate priors.
function _logprior_eval(prior::MultivariateDistribution, val::AbstractVector)
    lp = logpdf(prior, val)
    _ad_finite(lp) && return lp
    ps = _element_priors(prior)
    return ps === nothing ? lp : oftype(lp, sum(map(_logprior_eval, ps, val)))
end

# RealDiagonalMatrix stores only the diagonal; matrix-variate priors need the n x n form.
function _logprior_eval(prior::MatrixDistribution, val::AbstractVector)
    return logpdf(prior, Matrix(Diagonal(val)))
end

function _logprior_eval(prior::AbstractVector{<:Distribution}, val::AbstractVector)
    length(prior) == length(val) ||
        error("Prior length mismatch. Expected $(length(val)); got $(length(prior)).")
    return _logprior_eval(product_distribution(prior), val)
end

# A scalar named like a generated component (beta_1 of beta) would duplicate summary rows.
@once function _check_component_name_clash(names, specs, θ0_transformed, θ0_untransformed)
    scalars = Set(n for n in names if getproperty(θ0_untransformed, n) isa Number)
    isempty(scalars) && return nothing
    for (name, spec) in zip(names, specs)
        name in scalars && continue
        comps = _flatten_by_specs(θ0_transformed, [name], [spec])
        # Natural-scale summaries append the derived last components by linear index.
        if spec.kind in (:stickbreak, :stickbreakrows)
            n = length(getproperty(θ0_untransformed, name))
            append!(comps, Symbol(name, "_", j) for j in (length(comps) + 1):n)
        end
        clash = findfirst(in(scalars), comps)
        clash === nothing || error(
            "Fixed effect `$(comps[clash])` has the name of a generated component of `$(name)`; rename it."
        )
    end
    return nothing
end

function _flatten_by_specs(
        θ::ComponentArray, names::Vector{Symbol}, specs::Vector{TransformSpec}
    )
    flat_names = Symbol[]

    for (i, name) in enumerate(names)
        spec = specs[i]
        val = θ[name]
        if spec.kind == :cholesky || spec.kind in _VECH_KINDS
            # Lower triangle only, column-major -- must match `_vech_lower`.
            append!(flat_names, _vech_free([Symbol(name, "_", r, "_", c) for c in 1:spec.size[2] for r in c:spec.size[1]], spec))
        elseif spec.kind == :expm
            # Upper triangle, column by column -- must match `_upper_tri_vec` and the
            # natural-scale `:expm` branch of `_coords_for_param`. `:lie` keeps linear
            # indices: its coordinates are [eigenvalue slots; rotation coefficients],
            # not matrix entries.
            for c in 1:spec.size[2]
                for r in 1:c
                    push!(flat_names, Symbol(name, "_", r, "_", c))
                end
            end
        elseif val isa AbstractMatrix
            for r in 1:size(val, 1)
                for c in 1:size(val, 2)
                    push!(flat_names, Symbol(name, "_", r, "_", c))
                end
            end
        elseif val isa AbstractVector
            for j in eachindex(val)
                push!(flat_names, Symbol(name, "_", j))
            end
        else
            push!(flat_names, name)
        end
    end

    return flat_names
end

# A natural bound at or beyond the logit domain edge is no extra box: map it to ∓Inf.
function _logit_lower_bound_t(sk, x)
    a, _ = _logit_domain(sk)
    return (isinf(x) || x <= a) ? -Inf : _scalar_forward(sk, x)
end
function _logit_upper_bound_t(sk, x)
    _, b = _logit_domain(sk)
    return (isinf(x) || x >= b) ? Inf : _scalar_forward(sk, x)
end

# Bounds of the free :partial_correlation coordinates: `log(sd)` for the SDs, `other` for the rest.
_sd_slot_bounds(sd, other, spec::TransformSpec) =
    _vech_free([i == j ? log(sd[i]) : other for j in eachindex(sd) for i in j:length(sd)], spec)

@once function _transform_bounds(
        bounds::Tuple{ComponentArray, ComponentArray},
        names::Vector{Symbol}, specs::Vector{TransformSpec}; params = NamedTuple()
    )
    lower, upper = bounds
    lower_pairs = Pair{Symbol, Any}[]
    upper_pairs = Pair{Symbol, Any}[]

    for (i, name) in enumerate(names)
        spec = specs[i]
        l = lower[name]
        u = upper[name]
        if spec.kind == :log
            if l isa AbstractArray
                l2 = map(x -> x == -Inf ? log(EPSILON) : log(x), l)
                u2 = map(x -> x == Inf ? Inf : log(x), u)
                push!(lower_pairs, name => l2)
                push!(upper_pairs, name => u2)
            else
                l2 = l == -Inf ? log(EPSILON) : log(l)
                u2 = u == Inf ? Inf : log(u)
                push!(lower_pairs, name => l2)
                push!(upper_pairs, name => u2)
            end
        elseif _is_logit_scale(spec.kind)
            sk = spec.kind
            if l isa AbstractArray
                l2 = map(x -> _logit_lower_bound_t(sk, x), l)
                u2 = map(x -> _logit_upper_bound_t(sk, x), u)
                push!(lower_pairs, name => l2)
                push!(upper_pairs, name => u2)
            else
                push!(lower_pairs, name => _logit_lower_bound_t(sk, l))
                push!(upper_pairs, name => _logit_upper_bound_t(sk, u))
            end
        elseif spec.kind == :elementwise
            mask = spec.mask
            l2 = copy(collect(l))
            u2 = copy(collect(u))
            for j in eachindex(mask)
                if mask[j] === :log
                    l2[j] = l2[j] == -Inf ? log(EPSILON) : log(l2[j])
                    u2[j] = u2[j] == Inf ? Inf : log(u2[j])
                elseif _is_logit_scale(mask[j])
                    l2[j] = _logit_lower_bound_t(mask[j], l2[j])
                    u2[j] = _logit_upper_bound_t(mask[j], u2[j])
                end
            end
            push!(lower_pairs, name => l2)
            push!(upper_pairs, name => u2)
        elseif spec.kind == :partial_correlation
            p = hasproperty(params, name) ? getproperty(params, name) : nothing
            sd_lo, sd_up = p isa RealSDCorrelationMatrix ? (p.sd_lower, p.sd_upper) : (fill(0.0, spec.size[1]), fill(Inf, spec.size[1]))
            push!(lower_pairs, name => _sd_slot_bounds(sd_lo, -Inf, spec))
            push!(upper_pairs, name => _sd_slot_bounds(sd_up, Inf, spec))
        elseif spec.kind == :cholesky || spec.kind == :cholesky_sinh
            n1, _ = spec.size
            n = n1 * (n1 + 1) ÷ 2
            push!(lower_pairs, name => fill(-Inf, n))
            push!(upper_pairs, name => fill(Inf, n))
        elseif spec.kind == :expm
            n1, n2 = spec.size
            n = n1 * (n1 + 1) ÷ 2
            push!(lower_pairs, name => fill(-Inf, n))
            push!(upper_pairs, name => fill(Inf, n))
        elseif spec.kind == :stickbreak
            k = spec.size[1]
            push!(lower_pairs, name => fill(-Inf, k - 1))
            push!(upper_pairs, name => fill(Inf, k - 1))
        elseif spec.kind == :stickbreakrows
            n = spec.size[1]
            push!(lower_pairs, name => fill(-Inf, n * (n - 1)))
            push!(upper_pairs, name => fill(Inf, n * (n - 1)))
        elseif spec.kind == :lograterows
            n = spec.size[1]
            push!(lower_pairs, name => fill(-Inf, n * (n - 1)))
            push!(upper_pairs, name => fill(Inf, n * (n - 1)))
        elseif spec.kind == :lie
            # Transformed layout is `[μ (n); α (nA)]` (or, when structured, only the free
            # entries). Eigenvalue box bounds map through `_lie_eig_forward` to bounds on the
            # μ slots (0 → -Inf, Inf → Inf); rotation-coefficient (α) slots are unbounded.
            n = spec.size[1]
            p = hasproperty(params, name) ? getproperty(params, name) : nothing
            lo_eig = p isa RealLiePSDMatrix ? p.eigenvalue_lower : fill(0.0, n)
            up_eig = p isa RealLiePSDMatrix ? p.eigenvalue_upper : fill(Inf, n)
            _lie_lo(i) = i > n ? -Inf : (lo_eig[i] <= 0 ? -Inf : _lie_eig_forward(lo_eig[i]))
            _lie_up(i) = i > n ? Inf : (isinf(up_eig[i]) ? Inf : _lie_eig_forward(up_eig[i]))
            slots = spec.lie === nothing ? (1:(n * (n + 1) ÷ 2)) : spec.lie.free_idx
            l2 = [_lie_lo(i) for i in slots]
            u2 = [_lie_up(i) for i in slots]
            push!(lower_pairs, name => l2)
            push!(upper_pairs, name => u2)
        else
            push!(lower_pairs, name => l)
            push!(upper_pairs, name => u)
        end
    end

    return (
        ComponentArray(NamedTuple{Tuple(first.(lower_pairs))}(Tuple(last.(lower_pairs)))),
        ComponentArray(NamedTuple{Tuple(first.(upper_pairs))}(Tuple(last.(upper_pairs)))),
    )
end

# Free eigenvalue slots of a `:lie` start must lie in their bounds; the optimizer would
# otherwise start from an infeasible point.
function _check_lie_start_in_bounds(θt, bounds, names::Vector{Symbol}, specs::Vector{TransformSpec})
    lo, up = bounds
    for (i, name) in enumerate(names)
        spec = specs[i]
        spec.kind == :lie || continue
        n = spec.size[1]
        slots = spec.lie === nothing ? (1:(n * (n + 1) ÷ 2)) : spec.lie.free_idx
        t, l, u = θt[name], lo[name], up[name]
        for (k, d) in enumerate(slots)
            d <= n || continue
            tol = 1.0e-10 * max(1.0, abs(t[k]))
            below = t[k] < l[k] - tol
            (below || t[k] > u[k] + tol) || continue
            bound = below ? "eigenvalue_lower[$(d)] = $(_lie_eig_inverse(l[k]))" :
                "eigenvalue_upper[$(d)] = $(_lie_eig_inverse(u[k]))"
            error("RealLiePSDMatrix $(name): the starting value has eigenvalue $(_lie_eig_inverse(t[k])) at dimension $(d), outside $(bound). Change the starting matrix or the bounds.")
        end
    end
    return nothing
end

function _se_mask(
        θ::ComponentArray, names::Vector{Symbol},
        specs::Vector{TransformSpec}, flags::Dict{Symbol, Bool}
    )
    mask = Bool[]
    for (i, name) in enumerate(names)
        spec = specs[i]
        val = θ[name]
        n = val isa AbstractMatrix ? length(val) :
            (val isa AbstractVector ? length(val) : 1)
        append!(mask, fill(flags[name], n))
    end
    return mask
end
