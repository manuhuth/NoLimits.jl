export @helpers

struct HelperDef
    name::Symbol
    args::Vector{Symbol}
    body::Expr
    source::Expr
end

# A helper bound to the helper tuple. `Base.Fix1` accepts only one argument before Julia 1.12.
struct _HelperFn{F, T} <: Function
    f::F
    helpers::T
end
@inline (h::_HelperFn)(args...) = h.f(h.helpers, args...)

_helper_free_syms(def::HelperDef) =
    _nl_collect_free_syms!(Set{Symbol}(), def.body, Set(def.args))

function _warn_if_mutating_helper(def::HelperDef)
    _macro_contains_mutation(def.body) || return nothing
    @warn "Possible mutation detected in @helpers for $(def.name). ForwardDiff usually handles mutation but it can increase compile time and runtime for large models, and may break some reverse-mode AD backends. Consider a non-mutating form."
    return nothing
end

function _helper_arg_name(arg::Any)::Symbol
    if arg isa Symbol
        return arg
    elseif arg isa Expr && arg.head == :(::) && arg.args[1] isa Symbol
        return arg.args[1]
    else
        error("Helper arguments must be simple symbols (optionally typed).")
    end
end

function _parse_helper(stmt::Expr)::HelperDef
    if stmt.head == :(=)
        lhs, rhs = stmt.args
        lhs isa Expr && lhs.head == :call ||
            error("Helper definitions must be function-like: f(x)=... or function f(x) ... end")
        name = lhs.args[1]
        name isa Symbol || error("Helper name must be a Symbol.")
        args = [_helper_arg_name(a) for a in lhs.args[2:end]]
        return HelperDef(name, args, rhs, stmt)
    elseif stmt.head == :function
        sig, body = stmt.args
        sig isa Expr && sig.head == :call ||
            error("Helper definitions must be function-like: f(x)=... or function f(x) ... end")
        name = sig.args[1]
        name isa Symbol || error("Helper name must be a Symbol.")
        args = [_helper_arg_name(a) for a in sig.args[2:end]]
        return HelperDef(name, args, body, stmt)
    else
        error("Only helper function definitions are allowed in @helpers blocks.")
    end
end

function parse_helpers(block::Expr)::Vector{HelperDef}
    block.head == :block || error("@helpers expects a begin ... end block.")
    defs = HelperDef[]
    seen = Set{Symbol}()
    ln = nothing
    for stmt in block.args
        if stmt isa LineNumberNode
            ln = stmt
            continue
        end
        stmt isa Expr || error("Invalid statement in @helpers block." * _stmt_loc(ln, stmt))
        def = _parse_helper(stmt)
        if def.name in seen
            error("Duplicate helper name: $(def.name). Helper names must be unique within @helpers." * _stmt_loc(ln, stmt))
        end
        _warn_if_mutating_helper(def)
        push!(seen, def.name)
        push!(defs, def)
    end
    return defs
end

"""
    @helpers begin
        f(x) = ...
        g(x, y) = ...
    end

Define user-provided helper functions that are available inside `@randomEffects`,
`@preDifferentialEquation`, `@DifferentialEquation`, `@initialDE`, and `@formulas` blocks.

Each statement must be a function definition using short (`f(x) = expr`) or long
(`function f(x) ... end`) form. Helper names must be unique within the block.

Helpers may call one another, including recursively. Pass model values as arguments.
Returns a `NamedTuple` mapping each function name to its callable.
The helpers `NamedTuple` is stored in the `Model` and passed automatically at
evaluation time via `get_helper_funs`.

Mutating operations (calls ending in `!`, indexed assignment) trigger a warning since
they may break some reverse-mode automatic differentiation backends.
"""
macro helpers(block)
    defs = parse_helpers(block)
    if isempty(defs)
        return esc(:(NamedTuple()))
    end
    names = Set(def.name for def in defs)
    self = gensym(:helpers)
    impls = Expr[]
    # Each helper takes the helper tuple as first argument, so sibling and recursive
    # calls need no captured (boxed) variables.
    for def in defs
        siblings = sort!(collect(intersect!(_helper_free_syms(def), names)))
        binds = [:($s = $(_HelperFn)($self.$s, $self)) for s in siblings]
        dbody = _rewrite_prob_ctors(def.body, s -> GlobalRef(@__MODULE__, s))
        body = isempty(binds) ? dbody : Expr(:let, Expr(:block, binds...), dbody)
        push!(impls, Expr(:(=), def.name, Expr(:->, Expr(:tuple, self, def.args...), body)))
    end
    entries = [Expr(:(=), d.name, :($(_HelperFn)($self.$(d.name), $self))) for d in defs]
    return esc(
        :(
            let $self = $(Expr(:tuple, impls...))
                $(Expr(:tuple, entries...))
            end
        )
    )
end
