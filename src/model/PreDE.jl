export @preDifferentialEquation
export get_prede_builder
export PreDifferentialEquation
export get_prede_meta
export get_prede_names
export get_prede_syms
export get_prede_lines

using ComponentArrays
using Distributions
using RuntimeGeneratedFunctions

RuntimeGeneratedFunctions.init(@__MODULE__)

struct PreDEMeta
    names::Vector{Symbol}
    syms::Vector{Symbol}
    lines::Vector{Expr}
end

struct PreDEBuilder{F}
    build::F
end

# Callable builder around the generated function: a concrete type, so `calculate_prede`
# infers (an abstract `Function` field returned `Any`).
struct _PreDEFn{F}
    f::F
end
@inline (b::_PreDEFn)(fe::ComponentArray, re::ComponentArray, consts::NamedTuple, model_funs::NamedTuple) =
    b.f(fe, re, consts, model_funs, NamedTuple())
@inline (b::_PreDEFn)(fe::ComponentArray, re::ComponentArray, consts::NamedTuple, model_funs::NamedTuple, helpers::NamedTuple) =
    b.f(fe, re, consts, model_funs, helpers)

"""
    PreDifferentialEquation

Compiled representation of a `@preDifferentialEquation` block. Stores derived variable
names, symbol dependencies, raw expression lines, and a runtime builder function.

Pre-DE variables are time-constant quantities computed from fixed effects, random
effects, and constant covariates before the ODE is solved. They are available inside
`@DifferentialEquation` and `@initialDE`.
"""
struct PreDifferentialEquation{B <: PreDEBuilder}
    meta::PreDEMeta
    builder::B
end

"""
    get_prede_meta(p::PreDifferentialEquation) -> PreDEMeta

Return the metadata struct (names, symbol dependencies, expression lines).
"""
get_prede_meta(p::PreDifferentialEquation) = p.meta

"""
    get_prede_builder(p::PreDifferentialEquation)

Return the callable builder with signature:

    (θ::ComponentArray, η::ComponentArray, const_cov::NamedTuple,
     model_funs::NamedTuple, helpers::NamedTuple) -> NamedTuple

Returns a `NamedTuple` of computed pre-DE variable values.
"""
get_prede_builder(p::PreDifferentialEquation) = p.builder.build

"""
    get_prede_names(p::PreDifferentialEquation) -> Vector{Symbol}

Return the names of all variables defined in the `@preDifferentialEquation` block.
"""
get_prede_names(p::PreDifferentialEquation) = p.meta.names

"""
    get_prede_syms(p::PreDifferentialEquation) -> Vector{Symbol}

Return the symbols from fixed effects, random effects, and covariates that appear
in the pre-DE expressions.
"""
get_prede_syms(p::PreDifferentialEquation) = p.meta.syms

"""
    get_prede_lines(p::PreDifferentialEquation) -> Vector{Expr}

Return the raw assignment expressions from the `@preDifferentialEquation` block.
"""
get_prede_lines(p::PreDifferentialEquation) = p.meta.lines

function _warn_if_mutating_prede(name::Symbol, ex::Expr)
    _macro_contains_mutation(ex) || return nothing
    @warn "Possible mutation detected in @preDifferentialEquation for $(name). ForwardDiff usually handles mutation but it can increase compile time and runtime for large models, and may break some reverse-mode AD backends. Consider a non-mutating form."
    return nothing
end

function _parse_prede(block::Expr)
    block.head == :block || error("@preDifferentialEquation expects a begin ... end block.")
    names = Symbol[]
    exprs = Expr[]
    lines = Expr[]
    ln = nothing
    for stmt in block.args
        if stmt isa LineNumberNode
            ln = stmt
            continue
        end
        stmt isa Expr || error("Invalid statement in @preDifferentialEquation block." * _stmt_loc(ln, stmt))
        stmt.head == :(=) ||
            error("Only assignments are allowed in @preDifferentialEquation block." * _stmt_loc(ln, stmt))
        lhs, rhs = stmt.args
        lhs isa Symbol ||
            error("Left-hand side must be a symbol in @preDifferentialEquation block." * _stmt_loc(ln, stmt))
        rhs isa LineNumberNode &&
            error("Invalid right-hand side in @preDifferentialEquation block." * _stmt_loc(ln, stmt))
        forbidden = _macro_forbidden_symbol(rhs)
        forbidden === nothing ||
            error("preDifferentialEquation uses forbidden symbol $(forbidden)." * _stmt_loc(ln, stmt))
        rhs isa Expr && _warn_if_mutating_prede(lhs, rhs)
        push!(names, lhs)
        push!(exprs, rhs isa Expr ? rhs : Expr(:call, :identity, rhs))
        push!(lines, Expr(:(=), lhs, rhs))
    end
    # A forward reference used to fail with an UndefVarError at the first evaluation.
    for i in eachindex(names)
        later = Set(names[i:end])
        fwd = sort([s for s in _nl_collect_free_syms!(Set{Symbol}(), exprs[i]) if s in later])
        isempty(fwd) ||
            error("@preDifferentialEquation node `$(names[i])` references $(join(string.(fwd), ", ")), which is defined later in the same block. Move the definition above `$(names[i])`.")
    end
    return names, exprs, lines
end

"""
    @preDifferentialEquation begin
        name = expr
        ...
    end

Compile time-constant derived quantities into a [`PreDifferentialEquation`](@ref) struct.

Each statement must be an assignment `name = expr`. The right-hand side may reference:
- fixed effects and random effects by name,
- constant covariates (including vector fields `x.field`),
- helper functions,
- model functions (NNs, splines, soft trees),
- globals of the calling module.

A variable name resolves from constant covariates, random effects and fixed effects first,
then from a global of the calling module, then from a NoLimits global. A function name in
call position resolves from the model functions and helper functions of the `@Model`. Another
name must be one that NoLimits sees: it calls the NoLimits function, or the calling module's
function if the module defines the name differently (its own `norm`).

The symbols `t` and `ξ` are forbidden (pre-DE variables are time-constant).
DE state names are rejected by `@Model`: pre-DE variables are computed before the ODE is
solved, so a state has no value there (a same-named global of the calling module is not used).

Pre-DE variables are computed once per individual before the ODE is integrated and
are available inside `@DifferentialEquation` and `@initialDE`.

Mutating operations trigger a warning since they may break some reverse-mode AD backends.
"""
macro preDifferentialEquation(block, declared = (), called = ())
    RuntimeGeneratedFunctions.init(__module__)
    names, exprs, lines = _parse_prede(block)
    call_syms = Set{Symbol}()
    var_syms = Set{Symbol}()
    prop_syms = Set{Symbol}()
    for ex in exprs
        free = _nl_collect_free_syms!(Set{Symbol}(), ex)
        union!(call_syms, intersect!(_macro_collect_call_symbols(ex, Set{Symbol}()), free))
        union!(var_syms, intersect!(_macro_collect_var_symbols(ex, Set{Symbol}()), free))
        union!(prop_syms, intersect!(_macro_collect_property_bases(ex, Set{Symbol}()), free))
    end

    delete!(var_syms, :fixed_effects)
    delete!(var_syms, :random_effects)
    delete!(var_syms, :constant_features_i)
    delete!(var_syms, :model_funs)
    delete!(var_syms, :helper_functions)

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
    var_syms = _macro_filter_var_syms(var_syms)

    # `sym in prop_syms` is decidable at macro-expansion time — emit the chosen
    # branch directly. (The old code carried the membership test into the generated
    # function as `sym in Set([...])`, allocating a fresh Set on every builder
    # invocation; `calculate_prede` runs per individual per objective evaluation.
    # Mirrors the identical fix in RandomEffects.jl.)
    # An unresolvable symbol used to fall through to a bare `UndefVarError` at the first
    # objective evaluation (#309). Pre-DE variables assigned in this same block resolve
    # from the generated assignments below, so they keep the fall-through.
    # Last resort: a caller-module or NoLimits global, e.g. `abs2` in `sum(abs2, x)` (#427).
    _unknown_sym = function (sym)
        sym in names && return :()
        err = :(error($("Unknown symbol $(sym) in preDifferentialEquation.")))
        return sym in declared ? err : _macro_global_fallback(__module__, sym, err)
    end
    binds_vars = [
        if sym in prop_syms
                quote
                    if hasproperty(constant_features_i, $(QuoteNode(sym)))
                        $(sym) = getproperty(constant_features_i, $(QuoteNode(sym)))
                else
                        $(_unknown_sym(sym))
                end
                end
        else
                quote
                    if hasproperty(constant_features_i, $(QuoteNode(sym)))
                        $(sym) = getproperty(constant_features_i, $(QuoteNode(sym)))
                elseif hasproperty(random_effects, $(QuoteNode(sym)))
                        $(sym) = getproperty(random_effects, $(QuoteNode(sym)))
                elseif hasproperty(fixed_effects, $(QuoteNode(sym)))
                        $(sym) = getproperty(fixed_effects, $(QuoteNode(sym)))
                else
                        $(_unknown_sym(sym))
                end
                end
        end
            for sym in var_syms
    ]

    # Same fall-through as the variable chain above (#314); a pre-DE variable holding a
    # function can legitimately be the call head, so those names keep it.
    _unknown_fun = sym -> sym in names ? :() :
        :(error($("Unknown function $(sym) in preDifferentialEquation.")))
    binds_funs = [
        _helper_unmarker(sym) !== nothing ?
            :($(sym) = getproperty(helper_functions, $(QuoteNode(_helper_unmarker(sym))))) :
            quote
                if hasproperty(model_funs, $(QuoteNode(sym)))
                    $(sym) = getproperty(model_funs, $(QuoteNode(sym)))
            elseif hasproperty(helper_functions, $(QuoteNode(sym)))
                    $(sym) = getproperty(helper_functions, $(QuoteNode(sym)))
            else
                    $(_unknown_fun(sym))
            end
            end
            for sym in call_syms
    ]

    assigns = [:($(names[i]) = $(exprs[i])) for i in eachindex(names)]
    ret_expr = Expr(:tuple, (Expr(:(=), names[i], names[i]) for i in eachindex(names))...)

    func_expr = :(
        function (
                fixed_effects::ComponentArray,
                random_effects::ComponentArray,
                constant_features_i::NamedTuple,
                model_funs::NamedTuple,
                helper_functions::NamedTuple,
            )
            $(binds_vars...)
            $(binds_funs...)
            $(assigns...)
            $ret_expr
        end
    )

    names_expr = Expr(:vect, QuoteNode.(names)...)
    syms_expr = Expr(:vect, QuoteNode.(collect(var_syms))...)
    lines_expr = Expr(:vect, QuoteNode.(lines)...)
    # As in the other blocks: the RGF lives in NoLimits (NoLimits-visible names resolve, and
    # the type does not carry the caller module); caller-only globals are qualified.
    mod = @__MODULE__
    func_expr = _rewrite_filtered_generators(_qualify_context_globals(func_expr, __module__))
    return quote
        prede_fn = RuntimeGeneratedFunction($mod, $mod, $(QuoteNode(func_expr)))
        meta = PreDEMeta($names_expr, $syms_expr, $lines_expr)
        PreDifferentialEquation(meta, PreDEBuilder(_PreDEFn(prede_fn)))
    end
end
