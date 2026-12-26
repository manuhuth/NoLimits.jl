export @randomEffects
export get_re_dist_exprs
export RandomEffects
export RandomEffect
export get_re_names
export get_re_groups
export get_re_types
export get_re_syms
export create_random_effect_distribution
export get_re_logpdf

using ComponentArrays
using Distributions
using LinearAlgebra
using RuntimeGeneratedFunctions

RuntimeGeneratedFunctions.init(@__MODULE__)

struct RandomEffectsMeta
    re_names::Vector{Symbol}
    re_groups::NamedTuple
    re_types::NamedTuple
    re_syms::NamedTuple
    re_dist_exprs::NamedTuple
end

struct RandomEffectsBuilders{C, L}
    create_random_effect_distribution::C
    logpdf::L
end

# Callable structs instead of per-expansion closures/named methods: two byte-identical
# `@randomEffects` blocks must produce the same `RandomEffects` type regardless of the
# module they expand in (issue #327).
# `lits` carries the Float literals hoisted out of the distribution body, so changing
# only a literal (an RE sd, say) leaves the generated expression - and therefore the
# `Model` type - untouched.
# Array-valued fixed effects (covariance matrices, mean vectors) enter the RE distributions
# as plain Arrays, not as ComponentArray views: Enzyme cannot deduce the type of the view
# structs built from the axis constants (EnzymeNoTypeError in the MvNormal prior, M03).
# A copy of a few entries per distribution build.
_re_materialize(x) = x
_re_materialize(x::AbstractArray) = Array(x)
# A block passed only to model functions (network weights) is not copied outside Enzyme (#708).
_re_bind_model_arg(x, model_arg::Bool) = model_arg && !_nl_within_enzyme(nothing) ? x : _re_materialize(x)

# Symbols used only as bare arguments of calls with a Symbol head, mapped to those heads.
function _re_model_arg_syms(exs)
    heads = Dict{Symbol, Set{Symbol}}()
    other = Set{Symbol}()
    for ex in exs
        _macro_collect_var_symbols(_re_strip_call_args(ex, heads), other)
    end
    return Dict(s => h for (s, h) in heads if !(s in other))
end
function _re_strip_call_args(ex, heads)
    ex isa Expr || return ex
    args = Any[_re_strip_call_args(a, heads) for a in ex.args]
    if ex.head == :call && ex.args[1] isa Symbol
        for i in 2:length(args)
            ex.args[i] isa Symbol || continue
            push!(get!(Set{Symbol}, heads, ex.args[i]), ex.args[1])
            args[i] = nothing
        end
    end
    return Expr(ex.head, args...)
end

# `sites`: `(f, x, w)` of each two-argument model-function call, for `_refree_table` (#406);
# the builder then reads a precomputed value from `model_funs.__refree` when present.
struct _REDistBuilder{F, L <: Tuple, S}
    f::F
    lits::L
    sites::S
end
_REDistBuilder(f, lits::Tuple) = _REDistBuilder(f, lits, nothing)

# Two-argument calls `f(x, w)` of candidate model functions (`fs`), outside scopes with local
# binders and not fed by another such call, rewritten to `_refree_or_call` (#406).
function _re_rowbatch_sites!(ex, fs, sites, assigned = _hoist_assigned(ex))
    ex isa Expr || return ex
    (ex.head in _ROWBATCH_SCOPE_HEADS || _hoist_local_block(ex)) && return ex
    if ex.head == :call && ex.args[1] isa Symbol && ex.args[1] in fs && length(ex.args) == 3 &&
            !any(a -> a isa Expr && a.head in (:parameters, :kw, :...), ex.args) &&
            !any(a -> _re_has_site(a, fs), ex.args[2:3]) && _hoist_movable(ex, assigned)
        push!(sites, ex)
        k = QuoteNode(Symbol("__nl_re_", length(sites)))
        return :(_refree_or_call(model_funs, Val($k), $(ex.args...)))
    end
    return Expr(ex.head, (_re_rowbatch_sites!(a, fs, sites, assigned) for a in ex.args)...)
end
_re_has_site(ex, fs) = ex isa Expr && (
    (ex.head == :call && ex.args[1] isa Symbol && ex.args[1] in fs) || any(a -> _re_has_site(a, fs), ex.args)
)

function (b::_REDistBuilder)(
        fixed_effects::ComponentArray,
        constant_features_i::NamedTuple,
        model_funs::NamedTuple
    )
    return b.f(fixed_effects, constant_features_i, model_funs, NamedTuple(), b.lits)
end

function (b::_REDistBuilder)(
        fixed_effects::AbstractArray,
        constant_features_i::NamedTuple,
        model_funs::NamedTuple
    )
    return b.f(
        _re_componentize(fixed_effects), constant_features_i, model_funs, NamedTuple(),
        b.lits
    )
end

function (b::_REDistBuilder)(
        fixed_effects::ComponentArray,
        constant_features_i::NamedTuple,
        model_funs::NamedTuple,
        helper_functions::NamedTuple
    )
    return b.f(
        fixed_effects, constant_features_i, model_funs, helper_functions, b.lits
    )
end

function (b::_REDistBuilder)(
        fixed_effects::AbstractArray,
        constant_features_i::NamedTuple,
        model_funs::NamedTuple,
        helper_functions::NamedTuple
    )
    return b.f(
        _re_componentize(fixed_effects), constant_features_i, model_funs, helper_functions,
        b.lits
    )
end

# Replace Float literals by indexed reads from the `__re_lits` argument. Integer literals
# are left alone: they are usually dimensions or type parameters.
function _hoist_re_float_literals(ex, lits::Vector{Any})
    if ex isa Float64 || ex isa Float32
        push!(lits, ex)
        return :(__re_lits[$(length(lits))])
    elseif ex isa Expr
        return Expr(ex.head, (_hoist_re_float_literals(a, lits) for a in ex.args)...)
    end
    return ex
end

# Density of one RE value. A one-dimensional multivariate RE is stored as a scalar in some
# η layouts (prior means, predictions).
@inline _re_value_logpdf(d, v) = logpdf(d, v)
@inline _re_value_logpdf(d::MultivariateDistribution, v::Real) = logpdf(d, [v])

struct _RELogpdf{names} end

@generated function (::_RELogpdf{names})(dists, re_values) where {names}
    ex = :(0.0)
    for n in names
        ex = :(
            $ex + _re_value_logpdf(
                getproperty(dists, $(QuoteNode(n))), getproperty(re_values, $(QuoteNode(n)))
            )
        )
    end
    return ex
end

"""
    RandomEffects

Compiled representation of a `@randomEffects` block. Stores metadata (names, grouping
columns, distribution types, symbol dependencies) and runtime builder functions for
constructing distributions and evaluating log-densities.

Use accessor functions rather than accessing fields directly.
"""
struct RandomEffects{B <: RandomEffectsBuilders}
    meta::RandomEffectsMeta
    builders::B
end

"""
    get_re_names(re::RandomEffects) -> Vector{Symbol}

Return the names of all declared random effects (in declaration order).
"""
get_re_names(re::RandomEffects) = re.meta.re_names

"""
    get_re_groups(re::RandomEffects) -> NamedTuple

Return a `NamedTuple` mapping each random-effect name to its grouping column `Symbol`.
"""
get_re_groups(re::RandomEffects) = re.meta.re_groups

"""
    get_re_types(re::RandomEffects) -> NamedTuple

Return a `NamedTuple` mapping each random-effect name to the `Symbol` of its
distribution constructor (e.g. `:Normal`, `:MvNormal`).
"""
get_re_types(re::RandomEffects) = re.meta.re_types

"""
    get_re_syms(re::RandomEffects) -> NamedTuple

Return a `NamedTuple` mapping each random-effect name to the `Vector{Symbol}` of
symbols that appear in its distribution expression.
"""
get_re_syms(re::RandomEffects) = re.meta.re_syms

"""
    get_re_dist_exprs(re::RandomEffects) -> NamedTuple

Return a `NamedTuple` mapping each random-effect name to the quoted distribution
expression as parsed from the `@randomEffects` block.
"""
get_re_dist_exprs(re::RandomEffects) = re.meta.re_dist_exprs

"""
    create_random_effect_distribution(re::RandomEffects) -> Function

Return the distribution-builder function with signature:

    (θ::ComponentArray, const_cov::NamedTuple, model_funs::NamedTuple,
     helpers::NamedTuple) -> NamedTuple

The returned `NamedTuple` maps each random-effect name to its instantiated distribution.
"""
function create_random_effect_distribution(re::RandomEffects)
    return re.builders.create_random_effect_distribution
end

"""
    get_re_logpdf(re::RandomEffects) -> Function

Return the log-density function with signature:

    (dists::NamedTuple, re_values::NamedTuple) -> Real

Evaluates the sum of `logpdf(dist, value)` over all random effects.
"""
get_re_logpdf(re::RandomEffects) = re.builders.logpdf

function _is_component_axes(axs)
    axs isa Tuple || return false
    for ax in axs
        ax isa ComponentArrays.AbstractAxis || return false
    end
    return true
end

function _component_axes_from(x)
    x isa ComponentArray && return axes(x)
    if hasfield(typeof(x), :parent)
        axs = _component_axes_from(getfield(x, :parent))
        axs === nothing || return axs
    end
    if hasfield(typeof(x), :value)
        axs = _component_axes_from(getfield(x, :value))
        axs === nothing || return axs
    end
    return nothing
end

function _re_componentize(fixed_effects)
    fixed_effects isa ComponentArray && return fixed_effects
    axs = _component_axes_from(fixed_effects)
    if axs !== nothing
        _is_component_axes(axs) ||
            error("RandomEffects expects ComponentArray-compatible fixed effects.")
        return ComponentArray(fixed_effects, axs...)
    end
    if fixed_effects isa AbstractArray
        axs = axes(fixed_effects)
        if _is_component_axes(axs)
            return ComponentArray(fixed_effects, axs...)
        elseif hasproperty(fixed_effects, :parent)
            parent = getproperty(fixed_effects, :parent)
            axs = axes(parent)
            _is_component_axes(axs) ||
                error("RandomEffects expects ComponentArray-compatible fixed effects.")
            return ComponentArray(fixed_effects, axs...)
        end
    end
    error("RandomEffects expects ComponentArray-compatible fixed effects.")
end

struct RandomEffectDecl
    dist::Any
    column::Symbol
end

"""
    RandomEffect(dist; column::Symbol) -> RandomEffectDecl

Declare a random effect with the given distribution and grouping column.

Used exclusively inside `@randomEffects`:
```julia
@randomEffects begin
    η = RandomEffect(Normal(0.0, σ); column=:ID)
end
```

# Arguments
- `dist`: a distribution expression (evaluated at model construction time). May reference
  fixed effects, constant covariates, helper functions, and model functions.
  The symbols `t` and `ξ` are forbidden (random effects are time-constant).

# Keyword Arguments
- `column::Symbol`: the data-frame column that defines the grouping for this random effect.
"""
RandomEffect(dist; column::Symbol) = RandomEffectDecl(dist, column)

function _re_ctor_name(fn)
    if fn === :RandomEffect
        return :RandomEffect
    end
    if fn isa GlobalRef && fn.name === :RandomEffect
        return :RandomEffect
    end
    if fn isa Expr && fn.head == :.
        last = fn.args[end]
        last isa QuoteNode && (last = last.value)
        last === :RandomEffect && return :RandomEffect
    end
    return nothing
end

function _re_parse_call_args(rhs::Expr, lhs::Symbol)
    positional = Any[]
    kwargs = Dict{Symbol, Any}()
    for arg in rhs.args[2:end]
        if arg isa Expr && arg.head == :parameters
            for kw in arg.args
                if !(
                        kw isa Expr && (kw.head == :(kw) || kw.head == :(=)) &&
                            kw.args[1] isa Symbol
                    )
                    error("Invalid keyword argument in RandomEffect for $(lhs). Use RandomEffect(dist; column=:group).")
                end
                key = kw.args[1]
                haskey(kwargs, key) &&
                    error("Duplicate keyword $(key) in RandomEffect for $(lhs).")
                kwargs[key] = kw.args[2]
            end
        elseif arg isa Expr && arg.head == :kw
            key = arg.args[1]
            key isa Symbol || error("Invalid keyword argument in RandomEffect for $(lhs).")
            haskey(kwargs, key) &&
                error("Duplicate keyword $(key) in RandomEffect for $(lhs).")
            kwargs[key] = arg.args[2]
        else
            push!(positional, arg)
        end
    end

    length(positional) == 1 ||
        error("RandomEffect for $(lhs) expects exactly one positional argument (the distribution). Use RandomEffect(dist; column=:group).")
    haskey(kwargs, :column) ||
        error("RandomEffect for $(lhs) requires keyword column=:group.")

    bad_keys = sort([k for k in keys(kwargs) if k != :column])
    isempty(bad_keys) ||
        error("Unsupported keyword(s) $(bad_keys) in RandomEffect for $(lhs). Allowed keywords: column.")

    column = kwargs[:column]
    if column isa QuoteNode
        column = column.value
    elseif column isa Expr && column.head == :quote
        column = column.args[1]
    end
    column isa Symbol || error("RandomEffect column for $(lhs) must be a Symbol.")

    return positional[1], column
end

function _parse_random_effects(block::Expr)
    block.head == :block || error("@randomEffects expects a begin ... end block.")
    re_names = Symbol[]
    dist_exprs = Expr[]
    columns = Symbol[]
    ln = nothing
    for stmt in block.args
        if stmt isa LineNumberNode
            ln = stmt
            continue
        end
        stmt isa Expr || error("Invalid statement in @randomEffects block." * _stmt_loc(ln, stmt))
        stmt.head == :(=) || error("Only assignments are allowed in @randomEffects block." * _stmt_loc(ln, stmt))
        lhs, rhs = stmt.args
        lhs isa Symbol || error("Left-hand side must be a symbol in @randomEffects block." * _stmt_loc(ln, stmt))
        lhs in re_names &&
            error("Duplicate random effect $(lhs) in @randomEffects block; random-effect names must be unique." * _stmt_loc(ln, stmt))
        rhs isa Expr && rhs.head == :call ||
            error("Right-hand side must be a RandomEffect(...) call." * _stmt_loc(ln, stmt))
        _re_ctor_name(rhs.args[1]) === :RandomEffect ||
            error("Right-hand side must be a RandomEffect(...) call." * _stmt_loc(ln, stmt))

        dist, column = _re_parse_call_args(rhs, lhs)
        # A bare symbol/number/`nothing` here used to leak `Cannot convert Symbol to Expr`
        # from the `Expr[]` push below (#219).
        (dist isa Expr && dist.head == :call) ||
            error("RandomEffect $(lhs) needs a distribution, e.g. RandomEffect(Normal(0.0, 1.0); column=:ID); got `$(dist)`." * _stmt_loc(ln, stmt))

        forbidden = _macro_forbidden_symbol(dist)
        forbidden === nothing ||
            error("RandomEffect $(lhs) uses forbidden symbol $(forbidden)." * _stmt_loc(ln, stmt))

        push!(re_names, lhs)
        push!(dist_exprs, dist)
        push!(columns, column)
    end
    return re_names, dist_exprs, columns
end

function _dist_type_symbol(dist_expr)
    if dist_expr isa Expr && dist_expr.head == :call
        callee = dist_expr.args[1]
        callee isa Symbol && return callee
        # Module-qualified constructor, e.g. `Distributions.Normal(...)`.
        if callee isa Expr && callee.head == :. && callee.args[2] isa QuoteNode &&
                callee.args[2].value isa Symbol
            return callee.args[2].value
        end
    end
    return :unknown
end

"""
    @randomEffects begin
        name = RandomEffect(dist; column=:GroupCol)
        ...
    end

Compile random-effect declarations into a [`RandomEffects`](@ref) struct.

Each statement must be an assignment `name = RandomEffect(dist; column=:Col)`. The
distribution expression `dist` may reference fixed effects, constant covariates,
helper functions, and model functions (NNs, splines, soft trees). The symbols `t`
and `ξ` are forbidden. The names that a `begin ... end` block in `dist` assigns must not be names
that another line uses or defines.

When using `NormalizingPlanarFlow(ψ)` in a distribution, it is automatically rewritten
to call `model_funs.NPF_ψ(ψ)`, where the NPF callable is registered automatically
from the corresponding `NPFParameter` in `@fixedEffects`.

The `@randomEffects` block is typically used inside `@Model`.
"""
macro randomEffects(block, declared = (), called = ())
    RuntimeGeneratedFunctions.init(__module__)
    re_names, dist_exprs, columns = _parse_random_effects(block)
    dist_exprs_rewritten = _rewrite_npf_calls.(dist_exprs)
    _nl_check_locals("@randomEffects", re_names, dist_exprs_rewritten)
    call_syms = Set{Symbol}()
    var_syms = Set{Symbol}()
    prop_syms = Set{Symbol}()
    re_syms = Vector{Vector{Symbol}}(undef, length(dist_exprs_rewritten))
    for (i, ex) in enumerate(dist_exprs_rewritten)
        local_call = Set{Symbol}()
        local_var = Set{Symbol}()
        local_prop = Set{Symbol}()
        _macro_collect_call_symbols(ex, local_call)
        _macro_collect_var_symbols(ex, local_var)
        _macro_collect_property_bases(ex, local_prop)

        _macro_collect_call_symbols(ex, call_syms)
        _macro_collect_var_symbols(ex, var_syms)
        _macro_collect_property_bases(ex, prop_syms)

        delete!(local_var, :fixed_effects)
        delete!(local_var, :constant_features_i)
        delete!(local_var, :model_funs)
        delete!(local_var, :helper_functions)
        delete!(local_var, :__re_lits)

        local_var = Set([s for s in local_var if Base.isidentifier(s)])
        skip_vars = Set([:Inf, :NaN, :nothing, :missing, :true, :false])
        local_var = Set([s for s in local_var if !(s in skip_vars)])
        local_var = Set(
            [
                s
                    for s in local_var
                    if !(
                        isdefined(@__MODULE__, s) &&
                        getfield(@__MODULE__, s) isa Module
                    )
            ]
        )
        local_var = Set(
            [
                s
                    for s in local_var
                    if !(isdefined(Base, s) && getfield(Base, s) isa Module)
            ]
        )

        re_syms[i] = sort(collect(union(local_var, local_prop)))
    end

    delete!(var_syms, :fixed_effects)
    delete!(var_syms, :constant_features_i)
    delete!(var_syms, :model_funs)
    delete!(var_syms, :helper_functions)
    delete!(var_syms, :__re_lits)

    call_syms = Set(
        [
            s
                for s in call_syms
                if s in called || !(
                    isdefined(Base, s) || isdefined(Distributions, s) ||
                    isdefined(@__MODULE__, s)
                )
        ]
    )
    var_syms = Set([s for s in var_syms if Base.isidentifier(s)])
    # Keep symbols even if Base defines them (e.g., μ, σ), but skip a few literals.
    skip_vars = Set([:Inf, :NaN, :nothing, :missing, :true, :false])
    var_syms = Set([s for s in var_syms if !(s in skip_vars)])
    var_syms = Set(
        [
            s
                for s in var_syms
                if !(isdefined(@__MODULE__, s) && getfield(@__MODULE__, s) isa Module)
        ]
    )
    var_syms = Set(
        [
            s
                for s in var_syms
                if !(isdefined(Base, s) && getfield(Base, s) isa Module)
        ]
    )

    # `sym in prop_syms` is decidable at macro-expansion time — emit the chosen
    # branch directly. (The old code carried the membership test into the
    # generated function as `sym in Set([...])`, allocating a fresh Set on every
    # builder invocation — and the builder runs per RE level per log-density
    # evaluation in the estimation hot paths.)
    #
    # A speculative `hasproperty` bind makes the symbol local, so it escapes the
    # caller-global rewrite below. Fall back to the caller module (user types, `Copulas`, ...)
    # or NoLimits (`abs2` in `sum(abs2, x)`, #427) when no branch hits.
    _caller_ref = s -> _macro_global_fallback(__module__, s, nothing)
    _var_ref = s -> s in declared ? nothing : _caller_ref(s)

    model_args = _re_model_arg_syms(dist_exprs_rewritten)
    _fixed_bind(sym) = haskey(model_args, sym) ?
        :(
            _re_bind_model_arg(
                getproperty(fixed_effects, $(QuoteNode(sym))),
                $(foldl((a, b) -> :($a && $b), [:(hasproperty(model_funs, $(QuoteNode(h)))) for h in model_args[sym]]))
            )
        ) :
        :(_re_materialize(getproperty(fixed_effects, $(QuoteNode(sym)))))
    binds_vars = [
        if sym in prop_syms
                quote
                    if hasproperty(constant_features_i, $(QuoteNode(sym)))
                        $(sym) = getproperty(constant_features_i, $(QuoteNode(sym)))
                else
                        $(_var_ref(sym))
                end
                end
        else
                quote
                    if hasproperty(constant_features_i, $(QuoteNode(sym)))
                        $(sym) = getproperty(constant_features_i, $(QuoteNode(sym)))
                elseif hasproperty(fixed_effects, $(QuoteNode(sym)))
                        $(sym) = $(_fixed_bind(sym))
                else
                        $(_var_ref(sym))
                end
                end
        end
            for sym in var_syms
    ]

    binds_funs = [
        _helper_unmarker(sym) !== nothing ?
            :($(sym) = getproperty(helper_functions, $(QuoteNode(_helper_unmarker(sym))))) :
            quote
                if hasproperty(model_funs, $(QuoteNode(sym)))
                    $(sym) = getproperty(model_funs, $(QuoteNode(sym)))
            elseif hasproperty(helper_functions, $(QuoteNode(sym)))
                    $(sym) = getproperty(helper_functions, $(QuoteNode(sym)))
            else
                    $(_caller_ref(sym))
            end
            end
            for sym in call_syms
    ]

    lits = Any[]
    dist_bodies = [_hoist_re_float_literals(ex, lits) for ex in dist_exprs_rewritten]
    re_sites = Expr[]
    dist_bodies = [_re_rowbatch_sites!(ex, call_syms, re_sites) for ex in dist_bodies]
    dist_assigns = [
        :($(re_names[i]) = $(dist_bodies[i]))
            for i in eachindex(re_names)
    ]
    ret_expr = Expr(
        :tuple, (Expr(:(=), re_names[i], re_names[i]) for i in eachindex(re_names))...
    )

    mod = @__MODULE__
    sites_expr = isempty(re_sites) ? nothing : :(
            function (
                    fixed_effects::ComponentArray,
                    constant_features_i::NamedTuple,
                    model_funs::NamedTuple,
                    helper_functions::NamedTuple,
                    __re_lits::Tuple,
                )
                $(binds_vars...)
                $(binds_funs...)
                return $(
                    Expr(
                        :call, Expr(:curly, :NamedTuple, Expr(:tuple, [QuoteNode(Symbol("__nl_re_", k)) for k in eachindex(re_sites)]...)),
                        Expr(:tuple, [Expr(:tuple, ex.args...) for ex in re_sites]...)
                    )
                )
        end
        )
    func_expr = :(
        function (
                fixed_effects::ComponentArray,
                constant_features_i::NamedTuple,
                model_funs::NamedTuple,
                helper_functions::NamedTuple,
                __re_lits::Tuple,
            )
            $(binds_vars...)
            $(binds_funs...)
            $(dist_assigns...)
            $ret_expr
        end
    )

    re_names_expr = Expr(:vect, QuoteNode.(re_names)...)
    groups_values = Expr(:tuple, (QuoteNode.(columns))...)
    type_values = Expr(:tuple, (QuoteNode.(_dist_type_symbol.(dist_exprs)))...)
    re_syms_expr = Expr(
        :call, Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(re_names)...)),
        Expr(:tuple, [Expr(:vect, QuoteNode.(syms)...) for syms in re_syms]...)
    )
    dist_expr_values = Expr(:tuple, (QuoteNode.(dist_exprs))...)

    # RGF tag is NoLimits itself, so the function type does not carry the caller module.
    # Construction stays inside the quote: the body must be re-registered in the RGF
    # cache in every fresh session.
    func_expr = _rewrite_filtered_generators(_qualify_context_globals(func_expr, __module__))
    sites_expr === nothing ||
        (sites_expr = _rewrite_filtered_generators(_qualify_context_globals(sites_expr, __module__)))
    sites_rgf = sites_expr === nothing ? nothing :
        :(RuntimeGeneratedFunction($mod, $mod, $(QuoteNode(sites_expr))))
    return quote
        create_dist = RuntimeGeneratedFunction($mod, $mod, $(QuoteNode(func_expr)))
        meta = RandomEffectsMeta(
            $re_names_expr,
            NamedTuple{($(QuoteNode.(re_names)...),)}($groups_values),
            NamedTuple{($(QuoteNode.(re_names)...),)}($type_values),
            $re_syms_expr,
            NamedTuple{($(QuoteNode.(re_names)...),)}($dist_expr_values)
        )
        builders = RandomEffectsBuilders(
            _REDistBuilder(create_dist, $(Expr(:tuple, lits...)), $sites_rgf),
            _RELogpdf{$(Expr(:tuple, QuoteNode.(re_names)...))}()
        )
        RandomEffects(meta, builders)
    end
end
