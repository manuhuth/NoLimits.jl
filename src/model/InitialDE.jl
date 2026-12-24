export @initialDE
export InitialDE
export get_initialde_builder

using ComponentArrays
using RuntimeGeneratedFunctions
using StaticArrays

RuntimeGeneratedFunctions.init(@__MODULE__)

struct InitialDEMeta
    names::Vector{Symbol}
end

struct InitialDEIR
    names::Vector{Symbol}
    exprs::Vector{Expr}
    call_syms::Vector{Symbol}
    var_syms::Vector{Symbol}
    prop_syms::Vector{Symbol}
    # globals of the defining module referenced by the block (e.g. `zeros(NSTATE)`);
    # used only when the symbol is no model name.
    globals::Vector{Expr}
end
InitialDEIR(names, exprs, call_syms, var_syms, prop_syms) =
    InitialDEIR(names, exprs, call_syms, var_syms, prop_syms, Expr[])

"""
    InitialDE

Compiled representation of an `@initialDE` block. Stores state names and the
intermediate representation (IR) of initial-condition expressions. A runtime builder
function is produced lazily via [`get_initialde_builder`](@ref).
"""
struct InitialDE
    meta::InitialDEMeta
    ir::InitialDEIR
end

function _parse_initialde(block::Expr)
    block.head == :block || error("@initialDE expects a begin ... end block.")
    names = Symbol[]
    exprs = Expr[]
    seen = Set{Symbol}()

    ln = nothing
    for stmt in block.args
        if stmt isa LineNumberNode
            ln = stmt
            continue
        end
        stmt isa Expr || error("Invalid statement in @initialDE block." * _stmt_loc(ln, stmt))
        stmt.head == :(=) || error("Only assignments are allowed in @initialDE block." * _stmt_loc(ln, stmt))
        lhs, rhs = stmt.args
        lhs isa Symbol || error("Left-hand side must be a symbol in @initialDE block." * _stmt_loc(ln, stmt))
        lhs in seen && error("Duplicate initial DE name: $(lhs)." * _stmt_loc(ln, stmt))
        rhs isa LineNumberNode && error("Invalid right-hand side in @initialDE block." * _stmt_loc(ln, stmt))
        forbidden = _macro_forbidden_symbol(rhs)
        forbidden === nothing || error("@initialDE uses forbidden symbol $(forbidden)." * _stmt_loc(ln, stmt))
        push!(seen, lhs)
        push!(names, lhs)
        push!(exprs, rhs isa Expr ? rhs : Expr(:call, :identity, rhs))
    end
    return names, exprs
end

"""
    @initialDE begin
        state = expr
        ...
    end

Compile initial-condition declarations for an ODE system into an [`InitialDE`](@ref) struct.

Each statement must assign a scalar or vector expression to a state name matching one
declared with `D(state) ~ ...` in the paired `@DifferentialEquation` block. A vector value
(e.g. `x = zeros(4)`) makes `x` a vector-valued state: inside `@DifferentialEquation`, `x`
is then a vector and `D(x) ~ ...` must return a vector of the same length; inside
`@formulas`, `x(t)` returns the vector. Every state must have exactly one initial
condition. The symbols `t` and `ξ` are forbidden.

Right-hand sides may reference fixed effects, random effects, constant covariates,
pre-DE variables, model functions, and helper functions, and (when the name is none of
these) global constants of the module the block is written in, e.g.
`x = zeros(NSTATE)` with `const NSTATE = 4`. A function name NoLimits also sees, but which
that module defines differently (its own `norm`), calls the module's function.
A DE state name on a right-hand side, including another initial value of the block
(`B = A + 1.0`), is rejected by `@Model`, also when the calling module has a global of
that name. A right-hand side may hold block-local statements, e.g.
`x = begin w = a + 0.2; 2w end`; names assigned there are local and must not be names
another right-hand side of the block uses.

The values are concatenated, in `@DifferentialEquation` state order, into the one flat
initial state vector the solver integrates.
"""
macro initialDE(block, declared = ())
    names, exprs = _parse_initialde(block)
    call_syms = Set{Symbol}()
    var_syms = Set{Symbol}()
    prop_syms = Set{Symbol}()
    # Names bound inside a right-hand side (`begin w = a + 0.2; 2w end`) are locals,
    # as in @preDifferentialEquation (#549). They share the builder's scope, so a local
    # must not be a name another right-hand side reads.
    frees = Set{Symbol}[]
    locals = Set{Symbol}[]
    for ex in exprs
        bound = Set{Symbol}()
        free = _nl_collect_free_syms!(Set{Symbol}(), ex, bound)
        push!(frees, free)
        push!(locals, bound)
        union!(call_syms, intersect!(_macro_collect_call_symbols(ex, Set{Symbol}()), free))
        union!(var_syms, intersect!(_macro_collect_var_symbols(ex, Set{Symbol}()), free))
        union!(prop_syms, intersect!(_macro_collect_property_bases(ex, Set{Symbol}()), free))
    end
    for (i, loc) in enumerate(locals), (j, free) in enumerate(frees)
        i == j && continue
        clash = sort!(collect(intersect(loc, free)))
        isempty(clash) ||
            error("@initialDE: the right-hand side of `$(names[i])` assigns the local name(s) $(join(string.(clash), ", ")), which the right-hand side of `$(names[j])` also uses. Rename the local.")
    end

    delete!(var_syms, :fixed_effects)
    delete!(var_syms, :random_effects)
    delete!(var_syms, :constant_covariates)
    delete!(var_syms, :model_funs)
    delete!(var_syms, :helpers)
    delete!(var_syms, :preDE)

    # A NoLimits-visible name the calling module redefines (its own `norm`) calls the
    # caller's function, as in the other blocks.
    caller_funs = [
        s for s in call_syms
            if (isdefined(Base, s) || isdefined(@__MODULE__, s)) && _nl_caller_redefines(__module__, s)
    ]
    call_syms = Set(
        [
            s
                for s in call_syms
                if !(isdefined(Base, s) || isdefined(@__MODULE__, s)) || s in caller_funs
        ]
    )
    var_syms = _macro_filter_var_syms(var_syms)

    meta = InitialDEMeta(collect(names))
    ir = InitialDEIR(
        collect(names),
        exprs,
        collect(call_syms),
        collect(var_syms),
        collect(prop_syms),
        Expr[
            _nl_global_ref(__module__, s)
                for s in union(setdiff(var_syms, declared), caller_funs) if isdefined(__module__, s)
        ]
    )
    return :(InitialDE($meta, $ir))
end

"""
    get_initialde_builder(i::InitialDE, state_names::Vector{Symbol}; static=false) -> Function

Build and return the initial-condition function for the ODE system.

The returned function has signature:

    (θ::ComponentArray, η::ComponentArray, const_cov::NamedTuple,
     model_funs::NamedTuple, helpers::NamedTuple, preDE::NamedTuple) -> Vector

It returns the initial state vector ordered to match `state_names`.

# Arguments
- `i::InitialDE`: the compiled initial-condition block.
- `state_names::Vector{Symbol}`: ordered state names from the `@DifferentialEquation` block.

# Keyword Arguments
- `static::Bool = false`: if `true`, returns a `StaticArrays.SVector` for allocation-free
  ODE solving with small state dimensions.
"""
function get_initialde_builder(
        i::InitialDE,
        state_names::Vector{Symbol};
        static::Bool = false
    )
    init_names = i.ir.names
    name_set = Set(init_names)
    state_set = Set(state_names)
    missing = [s for s in state_names if !(s in name_set)]
    extra = [s for s in init_names if !(s in state_set)]
    isempty(missing) ||
        error("@initialDE is missing initial values for states: $(missing).")
    isempty(extra) || error("@initialDE includes unknown state(s): $(extra).")

    expr_by_name = Dict{Symbol, Expr}(
        (init_names[idx] => i.ir.exprs[idx])
            for idx in eachindex(init_names)
    )
    ordered_exprs = [expr_by_name[s] for s in state_names]

    call_syms = Set(i.ir.call_syms)
    var_syms = Set(i.ir.var_syms)
    prop_syms = Set(i.ir.prop_syms)
    globals = Dict{Symbol, Expr}(g.args[3].value => g for g in i.ir.globals)

    fun_syms = Set(
        [
            s
                for s in call_syms
                if !(isdefined(Base, s) || isdefined(@__MODULE__, s)) || haskey(globals, s)
        ]
    )

    # `sym in prop_syms` is decidable at generation time — emit the chosen branch
    # directly. (The old code carried the membership test into the generated function
    # as `sym in Set([...])`, allocating a fresh Set per symbol on every builder call;
    # the initial-state builder runs per individual per objective evaluation. Mirrors
    # the identical fix in PreDE.jl and RandomEffects.jl.)
    binds_vars = [
        if sym in prop_syms
                quote
                    if hasproperty(constant_covariates, $(QuoteNode(sym)))
                        $(sym) = getproperty(constant_covariates, $(QuoteNode(sym)))
                else
                        error("Unknown symbol $(string($(QuoteNode(sym)))) in initialDE.")
                end
                end
        else
                quote
                    if hasproperty(preDE, $(QuoteNode(sym)))
                        $(sym) = getproperty(preDE, $(QuoteNode(sym)))
                elseif hasproperty(random_effects, $(QuoteNode(sym)))
                        $(sym) = getproperty(random_effects, $(QuoteNode(sym)))
                elseif hasproperty(fixed_effects, $(QuoteNode(sym)))
                        $(sym) = getproperty(fixed_effects, $(QuoteNode(sym)))
                elseif hasproperty(constant_covariates, $(QuoteNode(sym)))
                        $(sym) = getproperty(constant_covariates, $(QuoteNode(sym)))
                else
                        $(
                            haskey(globals, sym) ? :($(sym) = $(globals[sym])) :
                            :(error($("Unknown symbol $(sym) in initialDE.")))
                        )
                end
                end
        end
            for sym in var_syms
    ]

    binds_funs = [
        _helper_unmarker(sym) !== nothing ?
            :($(sym) = getproperty(helpers, $(QuoteNode(_helper_unmarker(sym))))) :
            quote
                if hasproperty(model_funs, $(QuoteNode(sym)))
                    $(sym) = getproperty(model_funs, $(QuoteNode(sym)))
            elseif hasproperty(helpers, $(QuoteNode(sym)))
                    $(sym) = getproperty(helpers, $(QuoteNode(sym)))
            else
                    $(
                        haskey(globals, sym) ? :($(sym) = $(globals[sym])) :
                        :(error($("Unknown function $(sym) in initialDE.")))
                    )
            end
            end
            for sym in fun_syms
    ]

    # Scalar-only states give the same Vector/SVector as before; with any vector-valued
    # initial value the values are concatenated into one flat Vector returned with its
    # state layout (see `_de_initial_state`).
    vec_expr = Expr(
        :call, _caller_global(@__MODULE__, :_de_initial_state),
        Val(Tuple(state_names)), Val(static), Expr(:tuple, ordered_exprs...)
    )

    func_expr = :(
        function (
                fixed_effects::ComponentArray,
                random_effects::ComponentArray,
                constant_covariates::NamedTuple,
                model_funs::NamedTuple,
                helpers::NamedTuple,
                preDE::NamedTuple,
            )
            $(binds_vars...)
            $(binds_funs...)
            return $vec_expr
        end
    )

    init_rgf = RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, _rewrite_filtered_generators(func_expr))
    return init_rgf
end
