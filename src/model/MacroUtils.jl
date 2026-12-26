# Shared expression-walker utilities for the model-block macros.
#
# `@helpers`, `@randomEffects`, `@preDifferentialEquation`, `@initialDE`, and
# `@DifferentialEquation` all analyse user expressions the same way (collecting
# called/variable/property symbols, rejecting mutation and reserved time symbols).
# These walkers used to be copy-pasted per macro file with a per-file prefix; they
# live here once. (`@formulas` keeps its own `_formulas_*` variants on purpose —
# they differ semantically: no identifier filter and no call-head skip.)

function _macro_is_identifier(sym::Symbol)
    return Base.isidentifier(sym)
end

function _macro_call_name(f)
    if f isa Symbol
        return f
    elseif f isa GlobalRef
        return f.name
    elseif f isa Expr && f.head == :.
        last = f.args[end]
        last isa QuoteNode && (last = last.value)
        return last isa Symbol ? last : nothing
    end
    return nothing
end

function _macro_is_mutating_assign(ex::Expr)
    if ex.head == :(=)
        lhs = ex.args[1]
        return lhs isa Expr && (lhs.head == :ref || lhs.head == :.)
    end
    head_str = string(ex.head)
    return startswith(head_str, ".") && endswith(head_str, "=")
end

function _macro_contains_mutation(ex)
    ex isa Expr || return false
    _macro_is_mutating_assign(ex) && return true
    if ex.head == :call
        fname = _macro_call_name(ex.args[1])
        fname !== nothing && endswith(String(fname), "!") && return true
    end
    for arg in ex.args
        _macro_contains_mutation(arg) && return true
    end
    return false
end

function _macro_collect_call_symbols(ex, out::Set{Symbol})
    ex isa Expr || return out
    if ex.head == :call || _macro_is_broadcast(ex)
        f = ex.args[1]
        if f isa Symbol && _macro_is_identifier(f)
            push!(out, f)
        end
        f isa Expr && _macro_collect_call_symbols(f, out)
        args = ex.head == :call ? ex.args[2:end] : ex.args[2].args
        for arg in args
            _macro_collect_call_symbols(arg, out)
        end
        return out
    else
        for arg in ex.args
            _macro_collect_call_symbols(arg, out)
        end
        return out
    end
end

# Broadcast call `f.(args...)`, as opposed to property access `x.p`.
_macro_is_broadcast(ex) = ex isa Expr && ex.head == :. && length(ex.args) == 2 &&
    ex.args[2] isa Expr && ex.args[2].head == :tuple

# Names bound by `->`, `function`, `let` and generator `for` clauses (#427).
function _macro_scope_bound(ex::Expr)
    bound = Set{Symbol}()
    if ex.head == :-> || ex.head == :function
        _nl_collect_bound_syms!(bound, ex.args[1])
    elseif ex.head == :let || ex.head == :generator
        specs = ex.head == :let ? Any[ex.args[1]] : ex.args[2:end]
        while !isempty(specs)
            a = popfirst!(specs)
            if a isa Symbol
                push!(bound, a)
            elseif a isa Expr && a.head == :(=)
                _nl_collect_bound_syms!(bound, a.args[1])
            elseif a isa Expr && (a.head == :block || a.head == :filter)
                append!(specs, a.head == :block ? a.args : a.args[2:end])
            end
        end
    end
    return bound
end

# Each part of a `let` or generator with the names bound around it: binding values see the
# earlier bindings only, iterators none of the generator's own names.
function _nl_scoped_parts(ex::Expr)
    bound = _macro_scope_bound(ex)
    parts = Tuple{Any, Set{Symbol}}[]
    if ex.head == :generator
        push!(parts, (ex.args[1], bound))
        for a in ex.args[2:end]
            filtered = a isa Expr && a.head == :filter
            filtered && push!(parts, (a.args[1], bound))
            foreach(s -> push!(parts, (s.args[2], Set{Symbol}())), filtered ? a.args[2:end] : (a,))
        end
    else
        spec = ex.args[1]
        seen = Set{Symbol}()
        for b in (spec isa Expr && spec.head == :block ? spec.args : (spec,))
            if b isa Expr && b.head == :(=)
                lhs = b.args[1]
                if _nl_is_call(lhs)   # local function: its name and arguments are bound in the body
                    push!(seen, _nl_unwhere(lhs).args[1])
                    args = _nl_collect_bound_syms!(Set{Symbol}(), _nl_signature_args(lhs))
                    push!(parts, (b.args[2], union(seen, args)))
                else
                    push!(parts, (b.args[2], copy(seen)))
                    _nl_collect_bound_syms!(seen, lhs)
                end
            else
                _nl_collect_bound_syms!(seen, b)
            end
        end
        push!(parts, (ex.args[2], bound))
    end
    return parts
end

# Names that `ex` assigns in the scope around it (`begin` opens none) with `=`, `+=`, `.=` and the
# like, also in loops, `let` bodies and closures: these reach an outer variable of the same name.
function _nl_assigned_syms!(out::Set{Symbol}, ex)
    ex isa Expr || return out
    if ex.head in (:let, :for, :generator)
        for (part, own) in _nl_scoped_parts(ex.head == :for ? Expr(:let, ex.args...) : ex)
            union!(out, setdiff!(_nl_assigned_syms!(Set{Symbol}(), part), own))
        end
        return out
    elseif ex.head in (:->, :function) || ex.head == :(=) && _nl_is_call(ex.args[1])
        sig = ex.args[1]
        _nl_is_call(sig) && _nl_collect_bound_syms!(out, _nl_unwhere(sig).args[1])
        own = _nl_collect_bound_syms!(Set{Symbol}(), _nl_signature_args(sig))
        return union!(out, setdiff!(_nl_assigned_syms!(Set{Symbol}(), ex.args[2]), own))
    elseif ex.head == :tuple   # keys of a named tuple are no variables
        foreach(a -> _nl_assigned_syms!(out, Meta.isexpr(a, :(=), 2) ? a.args[2] : a), ex.args)
        return out
    elseif endswith(string(ex.head), "=")
        lhs = ex.args[1]
        while lhs isa Expr && lhs.head in (:ref, :.)   # `v[i] = ` changes `v`
            lhs = lhs.args[1]
        end
        _nl_collect_bound_syms!(out, lhs)
    end
    foreach(a -> _nl_assigned_syms!(out, a), ex.args)
    return out
end

# The right-hand sides of a block run in one function, so a name that one of them assigns must not
# be one that another uses (`used[j]`, by default with the name that line j defines).
function _nl_check_locals(
        block, names, exprs,
        used = [push!(_nl_collect_free_syms!(Set{Symbol}(), ex), n) for (n, ex) in zip(names, exprs)]
    )
    for (i, ex) in enumerate(exprs)
        assigned = delete!(_nl_assigned_syms!(Set{Symbol}(), ex), names[i])   # the others read its final value
        for (j, syms) in enumerate(used)
            clash = sort!(collect(intersect(assigned, syms)))
            i == j || isempty(clash) ||
                error("$(block): the right-hand side of `$(names[i])` assigns the local name(s) $(join(clash, ", ")), which the line of `$(names[j])` also uses. Use `let $(clash[1]) = ...` instead.")
        end
    end
    return nothing
end

function _macro_collect_var_symbols(ex, out::Set{Symbol})
    ex isa Symbol && return (push!(out, ex); out)
    ex isa Expr || return out
    if ex.head == :call
        # A call head that is itself an expression (`(u -> u + a)(0.0)`) is scanned (#427).
        # Dotted heads (`w.a(t)`, `Mod.f(x)`) name functions, not variables.
        f = ex.args[1]
        f isa Expr && f.head != :. && _macro_collect_var_symbols(f, out)
        for arg in ex.args[2:end]
            _macro_collect_var_symbols(arg, out)
        end
        return out
    elseif ex.head in (:let, :generator)
        for (part, local_names) in _nl_scoped_parts(ex)
            union!(out, setdiff!(_macro_collect_var_symbols(part, Set{Symbol}()), local_names))
        end
        return out
    elseif ex.head in (:->, :function)
        inner = Set{Symbol}()
        foreach(arg -> _macro_collect_var_symbols(arg, inner), ex.args)
        return union!(out, setdiff!(inner, _macro_scope_bound(ex)))
    elseif ex.head == :(=) && length(ex.args) == 2
        # Named-tuple keys and `let`/`for` targets are not variables.
        return _macro_collect_var_symbols(ex.args[2], out)
    elseif _macro_is_broadcast(ex)
        # `f.(x)`: `f` is a function, the arguments hold the variables.
        ex.args[1] isa Expr && _macro_collect_var_symbols(ex.args[1], out)
        foreach(arg -> _macro_collect_var_symbols(arg, out), ex.args[2].args)
        return out
    elseif ex.head == :ref
        # Index symbols are variables too (#404); `begin`/`end` are index keywords.
        _macro_collect_var_symbols(ex.args[1], out)
        idx = Set{Symbol}()
        foreach(arg -> _macro_collect_var_symbols(arg, idx), ex.args[2:end])
        return union!(out, setdiff!(idx, (:begin, :end)))
    elseif ex.head == :kw && length(ex.args) == 2
        # Keyword names are not variables (#407).
        _macro_collect_var_symbols(ex.args[2], out)
        return out
    elseif ex.head == :.
        _macro_collect_var_symbols(ex.args[1], out)
        return out
    else
        for arg in ex.args
            _macro_collect_var_symbols(arg, out)
        end
        return out
    end
end

function _macro_collect_property_bases(ex, out::Set{Symbol})
    ex isa Expr || return out
    if ex.head == :. && !_macro_is_broadcast(ex)
        base = ex.args[1]
        base isa Symbol && push!(out, base)
        _macro_collect_property_bases(base, out)
        return out
    end
    for arg in ex.args
        _macro_collect_property_bases(arg, out)
    end
    return out
end

# Trailing var-symbol filter shared verbatim by @preDifferentialEquation,
# @DifferentialEquation, @initialDE, and @formulas: drop non-identifiers and the
# literal keyword symbols. The preceding delete!/call-symbol filters differ per
# macro and stay inline at each call site.
function _macro_filter_var_syms(var_syms::Set{Symbol})
    var_syms = Set([s for s in var_syms if Base.isidentifier(s)])
    skip_vars = Set([:Inf, :NaN, :nothing, :missing, :true, :false])
    var_syms = Set([s for s in var_syms if !(s in skip_vars)])
    return var_syms
end

# A Distributions type shadowed by a NoLimits export (`Laplace` is also the estimator).
# Inside model blocks the name means the distribution.
function _nl_shadowed_distribution(s::Symbol)
    (isdefined(Distributions, s) && isdefined(@__MODULE__, s)) || return false
    d = getfield(Distributions, s)
    return d isa Type && d <: Distribution && getfield(@__MODULE__, s) !== d
end

# Binding for a name no model namespace provides: a global of the calling module, else of
# NoLimits (Base functions passed as arguments, `sum(abs2, x)`), else `err` (#427).
function _macro_global_fallback(mod::Module, sym::Symbol, err)
    _nl_shadowed_distribution(sym) &&
        return :($(sym) = $(_caller_global(Distributions, sym)))
    (isdefined(mod, sym) || isdefined(@__MODULE__, sym)) &&
        return :($(sym) = $(_nl_global_ref(mod, sym)))
    return err
end

# The calling module binds `sym` to something other than what NoLimits sees under that name
# (its own `norm`); same rule as `_qcg_sym` in the other blocks.
_nl_caller_redefines(mod::Module, sym::Symbol) = isdefined(mod, sym) &&
    !(isdefined(@__MODULE__, sym) && getglobal(mod, sym) === getglobal(@__MODULE__, sym))

# A reference to the calling module makes the type of the model depend on that module.
_nl_global_ref(mod::Module, sym::Symbol) =
    _caller_global(_nl_caller_redefines(mod, sym) ? mod : @__MODULE__, sym)

function _macro_forbidden_symbol(ex)
    ex isa Symbol && (ex == :t || ex == :ξ) && return ex
    ex isa Expr || return nothing
    for arg in ex.args
        found = _macro_forbidden_symbol(arg)
        found === nothing || return found
    end
    return nothing
end

# Convenience rewrite shared by @randomEffects and @formulas: `NormalizingPlanarFlow(ψ)`
# becomes a call to the generated `NPF_ψ(ψ)` model function registered from the
# corresponding `NPFParameter`. Only the exact one-argument call on a bare symbol is
# rewritten; every other spelling is left untouched.
function _rewrite_npf_calls(ex)
    ex isa Expr || return ex
    if ex.head == :call && ex.args[1] == :NormalizingPlanarFlow && length(ex.args) == 2
        arg = ex.args[2]
        if arg isa Symbol
            return Expr(:call, Symbol("NPF_", arg), arg)
        end
    end
    return Expr(ex.head, map(_rewrite_npf_calls, ex.args)...)
end

# RuntimeGeneratedFunctions turns a generator body into an opaque closure but cannot handle an
# `if` filter, and pairs the iterators of several clauses like `zip`. Lower such generators, and
# those with a tuple target, as Julia does, to
# `Base.Generator(((x, y),) -> body, Iterators.filter(((x, y),) -> c, Iterators.product(A, B)))`
# (no `product` for one clause, `Iterators.flatten` for nested `for` clauses; a comprehension
# becomes `collect`). Its closures are then ordinary call arguments, which
# RuntimeGeneratedFunctions converts.
function _nl_needs_lowering(ex)
    ex isa Expr || return false
    ex.head == :flatten && return true
    ex.head == :generator || return false
    length(ex.args) > 2 && return true
    spec = ex.args[2]
    return spec.head == :filter || (spec.args[1] isa Expr && spec.args[1].head == :tuple)
end

_rewrite_filtered_generators(ex) = ex
function _rewrite_filtered_generators(ex::Expr)
    args = map(_rewrite_filtered_generators, ex.args)
    iters_mod = Expr(:., :Base, QuoteNode(:Iterators))
    if ex.head in (:comprehension, :typed_comprehension) && _nl_needs_lowering(ex.args[end])
        return Expr(:call, Expr(:., :Base, QuoteNode(:collect)), args...)
    elseif ex.head == :flatten
        return Expr(:call, Expr(:., iters_mod, QuoteNode(:flatten)), args...)
    elseif _nl_needs_lowering(ex)
        filtered = ex.args[2].head == :filter
        specs = filtered ? args[2].args[2:end] : args[2:end]
        if length(specs) == 1
            lhs, iter = specs[1].args
        else
            lhs = Expr(:tuple, (sp.args[1] for sp in specs)...)
            iter = Expr(:call, Expr(:., iters_mod, QuoteNode(:product)), (sp.args[2] for sp in specs)...)
        end
        filtered && (
            iter = Expr(:call, Expr(:., iters_mod, QuoteNode(:filter)), _nl_iteration_lambda(lhs, args[2].args[1]), iter)
        )
        return Expr(:call, Expr(:., :Base, QuoteNode(:Generator)), _nl_iteration_lambda(lhs, args[1]), iter)
    end
    return Expr(ex.head, args...)
end

# RuntimeGeneratedFunctions compile a comprehension body to an opaque closure whose result
# is inferred as Any, so every call on the resulting vector dispatches at run time. A
# one-clause comprehension over a literal range (a:b or a:s:b) is lowered to a loop
# instead; the element type is the first value's, widened like collect does. An empty
# range gives Any[] (collect would infer the element type).
_nl_is_range_expr(ex) = ex isa Expr && ex.head == :call && ex.args[1] == :(:) && length(ex.args) in (3, 4)

_lower_range_comprehensions(ex) = ex
function _lower_range_comprehensions(ex::Expr)
    ex.head == :quote && return ex
    args = map(_lower_range_comprehensions, ex.args)
    if ex.head == :comprehension && length(args) == 1
        g = args[1]
        if g isa Expr && g.head == :generator && length(g.args) == 2 &&
                g.args[2] isa Expr && g.args[2].head == :(=) && g.args[2].args[1] isa Symbol &&
                _nl_is_range_expr(g.args[2].args[2])
            body, var, iter = g.args[1], g.args[2].args[1], g.args[2].args[2]
            # Fixed names, no `gensym`: the type of the model must not change with every expansion.
            it, out, i, v = :__nl_it__, :__nl_out__, :__nl_i__, :__nl_v__
            widen = GlobalRef(@__MODULE__, :_nl_widen_setindex)
            return quote
                let $it = $iter
                    if Base.isempty($it)
                        Any[]
                    else
                        local $out
                        local $i = 0
                        for $var in $it
                            $i += 1
                            local $v = $body
                            if $i == 1
                                $out = Base.Vector{Base.typeof($v)}(undef, Base.length($it))
                                $out[1] = $v
                            elseif $v isa Base.eltype($out)
                                $out[$i] = $v
                            else
                                $out = $widen($out, $i, $v)
                            end
                        end
                        $out
                    end
                end
            end
        end
    end
    return Expr(ex.head, args...)
end

function _nl_widen_setindex(out::Vector, i::Int, v)
    new = Vector{Base.promote_typejoin(eltype(out), typeof(v))}(undef, length(out))
    copyto!(new, 1, out, 1, i - 1)
    new[i] = v
    return new
end

# `x -> body`, or for a tuple target `it -> let x = it[1], y = it[2]; body end`: the opaque
# closures RuntimeGeneratedFunctions builds lose destructuring arguments.
function _nl_iteration_lambda(lhs, body)
    lhs isa Symbol && return Expr(:->, Expr(:tuple, lhs), body)
    binds = Any[]
    _nl_destructure_binds!(binds, lhs, :__nl_it__)
    return Expr(:->, Expr(:tuple, :__nl_it__), Expr(:let, Expr(:block, binds...), body))
end
function _nl_destructure_binds!(binds, lhs, src)
    if lhs isa Expr && lhs.head == :tuple
        for (i, a) in enumerate(lhs.args)
            _nl_destructure_binds!(binds, a, Expr(:call, Expr(:., :Base, QuoteNode(:getindex)), src, i))
        end
    else
        push!(binds, Expr(:(=), lhs, src))
    end
    return binds
end

# Source location suffix for block-parser errors: the offending statement and the line
# of the last `LineNumberNode` seen before it (#313).
function _stmt_loc(ln, stmt)
    loc = ln isa LineNumberNode ? "$(ln.file):$(ln.line)" : "unknown location"
    txt = replace(string(stmt), "\n" => " ")
    length(txt) > 120 && (txt = first(txt, 117) * "...")
    return " (at $(loc): $(txt))"
end
