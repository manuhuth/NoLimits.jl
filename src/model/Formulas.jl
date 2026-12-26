export @formulas
export get_formulas_ir
export Formulas
export get_formulas_meta
export get_formulas_builders
export get_formulas_time_offsets
export get_formulas_lines

using RuntimeGeneratedFunctions
using Distributions

RuntimeGeneratedFunctions.init(@__MODULE__)

# Scalar random effects are read through a static index: the bounds-checked `getproperty`
# path breaks Enzyme's reverse loop caching (#709). Vector random effects keep `getproperty`.
_re_bind(x, ::Val{s}) where {s} = getproperty(x, s)
@generated function _re_bind(x::ComponentArrays.ComponentVector{T, A, Tuple{Ax}}, ::Val{s}) where {T, A, Ax, s}
    i = getproperty(ComponentArrays.indexmap(Ax), s)
    i isa Int && return :(@inbounds ComponentArrays.getdata(x)[$i])
    return :(getproperty(x, $(QuoteNode(s))))
end

struct FormulasMeta
    obs_names::Vector{Symbol}
end

struct FormulasIR
    det_names::Vector{Symbol}
    det_exprs::Vector{Any}
    obs_names::Vector{Symbol}
    obs_exprs::Vector{Any}
    call_heads::Vector{Symbol}
    var_syms::Vector{Symbol}
    prop_syms::Vector{Symbol}
    time_call_syms::Vector{Symbol}
    lines::Vector{Expr}
    crossings::Vector{CrossingSpec}
end

"""
    Formulas

Compiled representation of a `@formulas` block. Stores deterministic-node and
observation-node names and expressions in an intermediate representation (`FormulasIR`).

Builder functions are produced via [`get_formulas_builders`](@ref).
"""
struct Formulas
    meta::FormulasMeta
    ir::FormulasIR
end

"""
    get_formulas_meta(f::Formulas) -> FormulasMeta

Return the metadata struct with `obs_names` (observation names only).
"""
get_formulas_meta(f::Formulas) = f.meta

"""
    get_formulas_ir(f::Formulas) -> FormulasIR

Return the intermediate representation containing parsed expression lists and
collected symbol sets.
"""
get_formulas_ir(f::Formulas) = f.ir

"""
    get_formulas_lines(f::Formulas) -> Vector{Expr}

Return the raw statement expressions from the `@formulas` block (both `=` and `~` forms).
"""
get_formulas_lines(f::Formulas) = f.ir.lines

function _parse_numeric_literal(ex)
    ex isa Number && return Float64(ex)
    if ex isa Expr && ex.head == :call && ex.args[1] == :/ && length(ex.args) == 3
        a = ex.args[2]
        b = ex.args[3]
        if a isa Number && b isa Number
            return Float64(a / b)
        end
    end
    if ex isa Expr && ex.head == :call && ex.args[1] == :- && length(ex.args) == 2
        ex.args[2] isa Number || return nothing
        return -Float64(ex.args[2])
    end
    return nothing
end

function _extract_time_offset(arg)
    if arg == :t || arg == :ξ
        return 0.0
    end
    if arg isa Expr && arg.head == :call && length(arg.args) == 3
        op = arg.args[1]
        a = arg.args[2]
        b = arg.args[3]
        if op == :+
            if a == :t
                return _parse_numeric_literal(b)
            elseif b == :t
                return _parse_numeric_literal(a)
            end
        elseif op == :-
            if a == :t
                val = _parse_numeric_literal(b)
                val === nothing && return nothing
                return -val
            end
        end
    end
    return nothing
end

function _collect_time_offsets(
        ex, name_set::Set{Symbol}, offsets::Vector{Float64},
        requires_dense::Base.RefValue{Bool}; skip_guarded::Bool = false
    )
    ex isa Expr || return
    # Branches of `?:`/`if`, `&&` and `||` may never run; only their conditions always do.
    if skip_guarded && ex.head in (:if, :elseif, :&&, :||)
        _collect_time_offsets(ex.args[1], name_set, offsets, requires_dense; skip_guarded)
        return
    end
    if ex.head == :call
        f = ex.args[1]
        if f isa Symbol && f in name_set && length(ex.args) == 2
            off = _extract_time_offset(ex.args[2])
            if off === nothing
                requires_dense[] = true
            else
                push!(offsets, off)
            end
        end
    end
    for arg in ex.args
        _collect_time_offsets(arg, name_set, offsets, requires_dense; skip_guarded)
    end
    return
end

"""
    get_formulas_time_offsets(f::Formulas, state_names, signal_names) -> (Vector{Float64}, Bool)

Scan the formula expressions for state/signal calls with constant time offsets
(e.g. `x1(t - 0.5)`) and return `(offsets, requires_dense)`.

- `offsets`: sorted unique numerical offsets found (including `0.0` for plain `x(t)` calls).
- `requires_dense`: `true` if any non-constant time argument is found, requiring a dense
  ODE solution (`saveat_mode=:dense`).

# Arguments
- `f::Formulas`: the compiled formulas block.
- `state_names::Vector{Symbol}`: ODE state names.
- `signal_names::Vector{Symbol}`: derived signal names.
"""
function get_formulas_time_offsets(
        f::Formulas, state_names::Vector{Symbol}, signal_names::Vector{Symbol}
    )
    name_set = Set(vcat(state_names, signal_names))
    isempty(name_set) && return (Float64[], false)
    offsets = Float64[]
    requires_dense = Ref(false)
    for ex in vcat(f.ir.det_exprs, f.ir.obs_exprs)
        _collect_time_offsets(ex, name_set, offsets, requires_dense)
    end
    return (unique(offsets), requires_dense[])
end

function _formulas_collect_call_symbols(ex, out)
    ex isa Expr || return out
    if ex.head == :call
        f = ex.args[1]
        f isa Symbol && push!(out, f)
    end
    for arg in ex.args
        _formulas_collect_call_symbols(arg, out)
    end
    return out
end

function _formulas_collect_var_symbols(ex, out)
    ex isa Symbol && push!(out, ex)
    ex isa Expr || return out
    # Keyword names are not variables (#407).
    ex.head == :kw && length(ex.args) == 2 && return _formulas_collect_var_symbols(ex.args[2], out)
    for arg in ex.args
        _formulas_collect_var_symbols(arg, out)
    end
    return out
end

function _formulas_collect_property_bases(ex, out)
    ex isa Expr || return out
    if ex.head == :.
        base = ex.args[1]
        base isa Symbol && push!(out, base)
        _formulas_collect_property_bases(base, out)
        return out
    end
    for arg in ex.args
        _formulas_collect_property_bases(arg, out)
    end
    return out
end

function _formulas_collect_time_calls(ex, out)
    ex isa Expr || return out
    if ex.head == :call
        f = ex.args[1]
        if f isa Symbol && length(ex.args) == 2 && _formulas_arg_uses_time(ex.args[2])
            push!(out, f)
        end
        for arg in ex.args
            _formulas_collect_time_calls(arg, out)
        end
        return out
    else
        for arg in ex.args
            _formulas_collect_time_calls(arg, out)
        end
        return out
    end
end

function _formulas_arg_uses_time(ex)
    ex == :t && return true
    ex == :ξ && return true
    ex isa Expr || return false
    for arg in ex.args
        _formulas_arg_uses_time(arg) && return true
    end
    return false
end

function _formulas_state_used_bare(ex, state::Symbol)
    ex isa Symbol && ex == state && return true
    ex isa Expr || return false
    if ex.head == :call && ex.args[1] == state
        return false
    end
    for arg in ex.args
        _formulas_state_used_bare(arg, state) && return true
    end
    return false
end

# A state/signal time argument whose value `DataModel` can compute per row: built from `t`,
# numbers, covariates (`known`: constant and non-dynamic varying covariates) and Base
# functions that are no helper or model function (`excl`). `DataModel` checks these times
# per outcome on its observed rows and extends the integration span to cover them; other
# arguments depend on parameters and are checked at evaluation (#512, #533).
function _formula_time_known(ex, known::Set{Symbol}, excl::Set{Symbol})
    ex isa Number && return true
    ex isa Symbol && return ex === :t || ex in known
    ex isa Expr || return false
    if ex.head === :call
        f = ex.args[1]
        (f isa Symbol && !(f in excl) && isdefined(Base, f)) || return false
        return all(a -> _formula_time_known(a, known, excl), @view ex.args[2:end])
    elseif ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        return ex.args[1] isa Symbol && ex.args[1] in known
    end
    return false
end

# The state of a recursion replaces varying covariates row by row, so with `recursion_update` among
# the helpers their column does not give the time.
function _formula_time_known_syms(const_cov_names, varying_cov_names, dynamic_cov_names, helper_names)
    :recursion_update in helper_names && return Set{Symbol}(const_cov_names)
    return setdiff(Set{Symbol}(vcat(const_cov_names, varying_cov_names)), dynamic_cov_names)
end

# `outcomes`: the outcomes whose likelihood uses `ex` (through deterministic nodes too).
function _formulas_replace_state_calls(
        ex, state_syms::Set{Symbol},
        vc_time_syms::Set{Symbol} = Set{Symbol}(),
        known::Set{Symbol} = Set{Symbol}(), excl::Set{Symbol} = Set{Symbol}(),
        outcomes::Tuple = ()
    )
    ex isa Expr || return ex
    if ex.head == :call
        f = ex.args[1]
        if f isa Symbol && f in state_syms && length(ex.args) == 2
            arg = ex.args[2]
            if _formulas_arg_uses_time(arg) || (arg isa Symbol && arg in vc_time_syms)
                acc = Expr(:., :sol_accessors, QuoteNode(f))
                # `t` itself always lies in the span; other construction-time times are
                # clamped into it, which matters only on rows where their outcome is missing
                arg === :t && return Expr(:call, acc, arg)
                _formula_time_known(arg, known, excl) &&
                    return Expr(:call, _de_query_clamped, acc, arg)
                # parameter times: clamped only on rows where none of `outcomes` is scored
                isempty(outcomes) && return Expr(:call, acc, arg)
                return Expr(:call, _de_query_param, acc, arg, :varying_covariates, Val(outcomes))
            end
        end
    end
    return Expr(
        ex.head,
        map(
            arg -> _formulas_replace_state_calls(arg, state_syms, vc_time_syms, known, excl, outcomes),
            ex.args
        )...
    )
end

# Indices of the deterministic nodes that each outcome uses, directly or through other
# nodes, in the order of `ir.obs_names`.
function _formulas_outcome_dets(ir)
    det_index = Dict(n => i for (i, n) in enumerate(ir.det_names))
    return map(ir.obs_exprs) do ex
        seen = Int[]
        stack = Any[ex]
        while !isempty(stack)
            for d in _nl_collect_free_syms!(Set{Symbol}(), pop!(stack))
                k = get(det_index, d, 0)
                (k == 0 || k in seen) && continue
                push!(seen, k)
                push!(stack, ir.det_exprs[k])
            end
        end
        seen
    end
end

# Shifted dynamic-covariate calls `w(t - 1.0)` outside guarded branches (the ones `DataModel`
# checks per outcome on its scored rows) clamp their time into the covariate support, which
# matters only on rows where the outcome is missing (#567).
function _formulas_clamp_dyn_calls(ex, dyn::Set{Symbol})
    ex isa Expr || return ex
    ex.head in (:if, :elseif, :&&, :||) &&
        return Expr(ex.head, _formulas_clamp_dyn_calls(ex.args[1], dyn), ex.args[2:end]...)
    if ex.head == :call && ex.args[1] isa Symbol && ex.args[1] in dyn && length(ex.args) == 2
        off = _extract_time_offset(ex.args[2])
        off !== nothing && !iszero(off) &&
            return Expr(:call, _dyn_query_clamped, ex.args[1], ex.args[2])
    end
    return Expr(ex.head, map(a -> _formulas_clamp_dyn_calls(a, dyn), ex.args)...)
end

function _formulas_state_called(ex, s::Symbol)
    ex isa Expr || return false
    ex.head == :call && ex.args[1] === s && return true
    return any(a -> _formulas_state_called(a, s), ex.args)
end

# Scan for S(vc) calls where S is a state/signal and vc is a varying covariate.
# Populates `found_states` with state/signal names and `found_vc` with the vc symbols.
function _formulas_collect_vc_state_calls!(
        ex, state_syms::Set{Symbol}, vc_syms::Set{Symbol},
        found_states::Set{Symbol}, found_vc::Set{Symbol}
    )
    ex isa Expr || return
    if ex.head == :call
        f = ex.args[1]
        if f isa Symbol && f in state_syms && length(ex.args) == 2
            arg = ex.args[2]
            if arg isa Symbol && arg in vc_syms
                push!(found_states, f)
                push!(found_vc, arg)
            end
        end
    end
    for arg in ex.args
        _formulas_collect_vc_state_calls!(arg, state_syms, vc_syms, found_states, found_vc)
    end
    return
end

function _formulas_rewrite_all(ex, fun_syms::Set{Symbol})
    ex isa Expr || return ex
    if ex.head == :call
        f = ex.args[1]
        new_args = [_formulas_rewrite_all(arg, fun_syms) for arg in ex.args[2:end]]
        if f isa Symbol && f in fun_syms
            return Expr(:call, Expr(:., :funs, QuoteNode(f)), new_args...)
        end
        return Expr(:call, f, new_args...)
    elseif ex.head == :.
        base = _formulas_rewrite_all(ex.args[1], fun_syms)
        return Expr(:., base, ex.args[2])
    else
        return Expr(ex.head, map(arg -> _formulas_rewrite_all(arg, fun_syms), ex.args)...)
    end
end

# Built through `_outcome_dist` so a Dual probability (or Poisson rate) is range-checked on its primal value:
# `X(...)`, `Distributions.X(...)`, `X.(...)` and `map`/`broadcast(X, ...)` (#593). Calls
# with keyword arguments keep the user's `check_args`.
const _PROB_CHECKED_DISTS = (:Bernoulli, :Binomial, :Geometric, :NegativeBinomial, :Poisson, :Categorical, :MixtureModel)

_is_prob_ctor(f) = f isa Symbol ? f in _PROB_CHECKED_DISTS :
    f isa Expr && f.head == :. && length(f.args) == 2 && f.args[2] isa QuoteNode &&
    f.args[2].value in _PROB_CHECKED_DISTS
_has_kw(args) = any(a -> a isa Expr && a.head in (:parameters, :kw), args)

# One node, children already rewritten. `ref` maps a NoLimits name to its reference in the
# generated code: the bare symbol in @formulas, a GlobalRef in @helpers bodies.
function _prob_ctor_rewrite(ex::Expr, ref)
    a = ex.args
    if ex.head == :call && a[1] === :^ && length(a) == 3 && !(a[3] isa Number)
        return Expr(:call, ref(:_pow), a[2], a[3])   # a literal exponent keeps `literal_pow`
    elseif ex.head == :call && a[1] in (:truncated, :(Distributions.truncated))
        return Expr(:call, ref(:_outcome_truncated), a[2:end]...)
    elseif ex.head == :call && _is_prob_ctor(a[1]) && !_has_kw(a)
        return Expr(:call, ref(:_outcome_dist), a...)
    elseif ex.head == :. && length(a) == 2 && _is_prob_ctor(a[1]) && a[2] isa Expr &&
            a[2].head == :tuple && !_has_kw(a[2].args)
        return Expr(:., ref(:_outcome_dist), Expr(:tuple, a[1], a[2].args...))
    elseif ex.head == :call && a[1] in (:map, :broadcast) && length(a) >= 2 && _is_prob_ctor(a[2])
        return Expr(:call, a[1], Expr(:call, Expr(:curly, ref(:_OutcomeCtor), a[2])), a[3:end]...)
    end
    return ex
end

_rewrite_prob_ctors(ex, ref) = ex isa Expr ?
    _prob_ctor_rewrite(Expr(ex.head, map(x -> _rewrite_prob_ctors(x, ref), ex.args)...), ref) : ex

function _formulas_rewrite_calls(ex, helper_syms::Set{Symbol}, model_fun_syms::Set{Symbol})
    ex isa Expr || return ex
    rw(arg) = _formulas_rewrite_calls(arg, helper_syms, model_fun_syms)
    if ex.head == :call
        f = ex.args[1]
        if f isa Symbol && f in helper_syms
            return Expr(:call, Expr(:., :helpers, QuoteNode(f)), map(rw, ex.args[2:end])...)
        elseif f isa Symbol && f in model_fun_syms
            return Expr(:call, Expr(:., :model_funs, QuoteNode(f)), map(rw, ex.args[2:end])...)
        end
    end
    return _prob_ctor_rewrite(Expr(ex.head, map(rw, ex.args)...), identity)
end

function _parse_formulas(block::Expr)
    block.head == :block || error("@formulas expects a begin ... end block.")
    det_names = Symbol[]
    det_exprs = Any[]
    obs_names = Symbol[]
    obs_exprs = Any[]
    lines = Expr[]

    det_set = Set{Symbol}()
    obs_set = Set{Symbol}()

    ln = nothing
    for stmt in block.args
        if stmt isa LineNumberNode
            ln = stmt
            continue
        end
        stmt isa Expr || error("Invalid statement in @formulas block." * _stmt_loc(ln, stmt))
        if stmt.head == :(=)
            lhs, rhs = stmt.args
            lhs isa Symbol || error("Left-hand side must be a symbol in @formulas block." * _stmt_loc(ln, stmt))
            lhs == :t && error("Left-hand side cannot be t in @formulas block." * _stmt_loc(ln, stmt))
            lhs == :ξ && error("Left-hand side cannot be ξ in @formulas block." * _stmt_loc(ln, stmt))
            lhs in det_set &&
                error("Duplicate deterministic name $(lhs) in @formulas block." * _stmt_loc(ln, stmt))
            lhs in obs_set &&
                error("Name $(lhs) is already used for an observation in @formulas block." * _stmt_loc(ln, stmt))
            push!(det_names, lhs)
            push!(det_exprs, rhs)
            push!(det_set, lhs)
            push!(lines, Expr(:(=), lhs, rhs))
        elseif stmt.head == :call && stmt.args[1] == :~
            lhs, rhs = stmt.args[2], stmt.args[3]
            lhs isa Symbol || error("Left-hand side must be a symbol in @formulas block." * _stmt_loc(ln, stmt))
            lhs == :t && error("Left-hand side cannot be t in @formulas block." * _stmt_loc(ln, stmt))
            lhs == :ξ && error("Left-hand side cannot be ξ in @formulas block." * _stmt_loc(ln, stmt))
            lhs in obs_set && error("Duplicate observation name $(lhs) in @formulas block." * _stmt_loc(ln, stmt))
            # `y ~ a` / `y ~ 1.0` / `y ~ nothing` used to leak an internal
            # `Cannot convert Symbol to Expr` from the `Expr[]` push below (#219).
            (rhs isa Expr && rhs.head == :call) ||
                error("Observation $(lhs) in @formulas must be a distribution, e.g. $(lhs) ~ Normal(mu, sigma); got `$(rhs)`." * _stmt_loc(ln, stmt))
            lhs in det_set &&
                error("Name $(lhs) is already used for a deterministic in @formulas block." * _stmt_loc(ln, stmt))
            push!(obs_names, lhs)
            push!(obs_exprs, rhs)
            push!(obs_set, lhs)
            push!(lines, Expr(:call, :~, lhs, rhs))
        else
            error("Only assignments and ~ observations are allowed in @formulas block." * _stmt_loc(ln, stmt))
        end
    end

    return det_names, det_exprs, obs_names, obs_exprs, lines
end

# Recognize a crossing deterministic node
# `name = crossing_time(:state, :threshold; tmax = T)` or
# `name = crossing_rootval(:state, :threshold; tmax = T)` and return
# `(name, state, threshold, tmax_expr, kind)`, or `nothing` if `rhs` is not one.
function _formulas_crossing_spec(name::Symbol, rhs)
    (
        rhs isa Expr && rhs.head == :call &&
            (rhs.args[1] === :crossing_time || rhs.args[1] === :crossing_rootval)
    ) ||
        return nothing
    kind = rhs.args[1] === :crossing_rootval ? :rootval : :time
    tmax = :nothing
    pos = Any[]
    fname = rhs.args[1]
    function _kw!(kw)
        (kw isa Expr && kw.head in (:kw, :(=)) && kw.args[1] isa Symbol) ||
            error("$(fname): keyword arguments must be written `tmax = T`; got `$(kw)`.")
        kw.args[1] === :tmax ||
            error("$(fname): unknown keyword `$(kw.args[1])`; the only accepted keyword is `tmax`.")
        tmax === :nothing || error("$(fname): keyword `tmax` given more than once.")
        return tmax = kw.args[2]
    end
    for a in rhs.args[2:end]
        if a isa Expr && a.head == :parameters
            foreach(_kw!, a.args)
        elseif a isa Expr && a.head == :kw && a.args[1] === :tmax
            _kw!(a)
        else
            push!(pos, a)
        end
    end
    length(pos) == 2 ||
        error("$(rhs.args[1]) expects `$(rhs.args[1])(:state, :threshold; tmax = T)`.")
    function _sym(x)
        return x isa QuoteNode ? x.value :
            (
                x isa Symbol ? x :
                error("$(rhs.args[1]) arguments must be symbol literals, e.g. :state.")
            )
    end
    # A statically numeric horizon is checkable now; a symbolic one is resolved at solve
    # time and left alone (#222).
    # `NaN`/`Inf` are globals, so they reach the macro as Symbols rather than Numbers.
    let v = tmax === :NaN ? NaN : tmax === :Inf ? Inf : _parse_numeric_literal(tmax)
        v === nothing || isfinite(v) && v > 0 ||
            error("$(rhs.args[1]) for `$(name)`: tmax must be a finite positive time; got $(v).")
    end
    return (name, _sym(pos[1]), _sym(pos[2]), tmax, kind)
end

# Deterministic nodes are emitted in declaration order, so a node referencing a name
# defined further down the block used to fail with a bare UndefVarError at the first
# evaluation (#314). The shared symbol check cannot see this: its `known` set is
# unordered.
function _formulas_check_det_order(ir::FormulasIR, known_names)
    known = Set{Symbol}(known_names)
    det_set = Set{Symbol}(ir.det_names)
    defined = Set{Symbol}()
    for i in eachindex(ir.det_names)
        syms = _nl_collect_free_syms!(Set{Symbol}(), ir.det_exprs[i])
        forward = sort(
            [s for s in syms if s in det_set && !(s in defined) && !(s in known)]
        )
        isempty(forward) ||
            error("@formulas node `$(ir.det_names[i])` references $(join(string.(forward), ", ")), which is defined later in the same block. Move the definition above `$(ir.det_names[i])`.")
        push!(defined, ir.det_names[i])
    end
    return nothing
end

# Every symbol (including those quoted in property access) in an expression.
function _hoist_collect!(s::Set{Symbol}, ex)
    ex isa Symbol && return push!(s, ex)
    ex isa QuoteNode && return _hoist_collect!(s, ex.value)
    ex isa Expr && foreach(a -> _hoist_collect!(s, a), ex.args)
    return s
end

# Name of a plain `name = getproperty(...)` / `name = collect(...)` bind, else nothing.
_hoist_bind_name(b) =
    b isa Expr && b.head == :(=) && b.args[1] isa Symbol && b.args[1] != :t ? b.args[1] : nothing

# Indices of deterministic nodes that do not change between the rows of an individual:
# they reference no time symbol, varying/dynamic covariate, DE state/signal accessor,
# random-number call, or non-hoisted node (transitively, since det order is topological).
function _formulas_hoistable(det_names, det_exprs, obs_exprs, blocked::Set{Symbol})
    hoisted = Int[]
    nonh = Set{Symbol}()
    for i in eachindex(det_names)
        s = _hoist_collect!(Set{Symbol}(), det_exprs[i])
        if isdisjoint(s, blocked) && isdisjoint(s, nonh)
            push!(hoisted, i)
        else
            push!(nonh, det_names[i])
        end
    end
    # observation nodes: the distribution RHS is built once and shared by all rows
    hoisted_obs = Int[]
    for j in eachindex(obs_exprs)
        s = _hoist_collect!(Set{Symbol}(), obs_exprs[j])
        isdisjoint(s, blocked) && isdisjoint(s, nonh) && push!(hoisted_obs, j)
    end
    return hoisted, hoisted_obs
end

# A block that assigns names must run in order: a call lifted out of it would miss the assignment.
_hoist_local_block(ex::Expr) = ex.head == :block && !isempty(_nl_assigned_syms!(Set{Symbol}(), ex))
# So would a call beside the block that reads such a name. It is taken out of the expression only if
# it holds all or none of the uses of each name (`assigned`: name => number of its uses).
_hoist_assigned(ex) = Dict(s => _expr_count(ex, s) for s in _nl_assigned_syms!(Set{Symbol}(), ex))
_hoist_movable(ex, assigned) = all(((s, n),) -> _expr_count(ex, s) in (0, n), assigned)

# `begin`/`end` of an index expression mean nothing outside it.
_hoist_index_kw(ex) = ex === :end || ex === :begin ||
    ex isa Expr && ex.head != :ref && any(_hoist_index_kw, ex.args)

# Scope-aware lifting of row-invariant subexpressions (calls, comprehensions, array and
# tuple literals) out of a per-row node. `bound` holds the names bound by enclosing
# generators/lambdas, which must not leave their scope. `Val` calls stay in place: lifting
# them would turn a compile-time constant into a runtime value.
const _HOIST_LIFT_HEADS = (:call, :comprehension, :vect, :tuple, :vcat, :hcat, :ncat)

function _hoist_binders(ex::Expr)
    out = Set{Symbol}()
    if ex.head == :->
        _hoist_collect!(out, ex.args[1])
    elseif ex.head == :generator
        for a in ex.args[2:end]
            if a isa Expr && a.head == :(=)
                _hoist_collect!(out, a.args[1])
            elseif a isa Expr && a.head == :filter
                for f in a.args[2:end]
                    f isa Expr && f.head == :(=) && _hoist_collect!(out, f.args[1])
                end
            end
        end
    end
    return out
end

function _hoist_lift(ex, blocked::Set{Symbol}, bound::Set{Symbol}, names, exprs, memo, taken, assigned = _hoist_assigned(ex))
    ex isa Expr || return ex
    # `for`/`let`/function definitions, `do`, `try` and macro calls stay untouched
    ex.head in (:for, :let, :function, :do, :try, :macrocall, :quote, :$, :local, :global) && return ex
    _hoist_local_block(ex) && return ex
    if ex.head in _HOIST_LIFT_HEADS && !(ex.head == :call && ex.args[1] === :Val)
        s = _hoist_collect!(Set{Symbol}(), ex)
        if isdisjoint(s, blocked) && isdisjoint(s, bound) && _hoist_movable(ex, assigned)
            return get!(memo, ex) do
                k = length(names) + 1
                n = Symbol("__nl_hoist_", k)
                while n in taken
                    k += 1
                    n = Symbol("__nl_hoist_", k)
                end
                push!(taken, n)
                push!(names, n)
                push!(exprs, ex)
                n
            end
        end
    end
    lift(a) = _hoist_lift(a, blocked, bound, names, exprs, memo, taken, assigned)
    # Only the condition always runs: a call lifted out of a branch would lose its guard.
    ex.head in (:if, :&&, :||) && return Expr(ex.head, lift(ex.args[1]), ex.args[2:end]...)
    ex.head == :ref &&
        return Expr(:ref, lift(ex.args[1]), (_hoist_index_kw(a) ? a : lift(a) for a in ex.args[2:end])...)
    # the argument tuple of a broadcast is syntax: lifted, `f.(args)` would read `f.name`
    _macro_is_broadcast(ex) && return Expr(:., ex.args[1], Expr(:tuple, map(lift, ex.args[2].args)...))
    inner = ex.head in (:->, :generator) ? union(bound, _hoist_binders(ex)) : bound
    out = Any[]
    for (i, a) in enumerate(ex.args)
        keep = (ex.head == :call && i == 1) || (ex.head in (:->, :(=)) && i == 1)
        push!(out, keep ? a : _hoist_lift(a, blocked, inner, names, exprs, memo, taken, assigned))
    end
    return Expr(ex.head, out...)
end

# RE-free model-function calls (#406): they depend on no random effect, preDE value, DE
# state or RNG, so they can be evaluated once per θ and individual (`_refree_values`), and
# Laplace-type estimators reuse them across all inner evaluations at that θ
# (`BatchThetaContext`). Two kinds:
# - row sites `F(x, w)` whose input `x` changes between rows: evaluated for all rows of an
#   individual in one call, read per row from `ctx.__rowbatch` (set by `_ll_rows_obs`).
#   `rowx` gives the inputs of one row, `static` the `(F, w)` pairs.
# - row-invariant calls: `refree` evaluates them, read from `prede.__refree`; `refreex`
#   returns each call's `(f, args...)`, so `_refree_table` can stack them across individuals.
# Every other caller (no such field) evaluates the original call. `wcover`: symbols that
# occur in `@formulas` only as the weight argument of two-argument sites.
struct _FormulasRowBatch{X, S, R, RX}
    rowx::X
    static::S
    refree::R
    refreex::RX
    wcover::Vector{Symbol}
end

# Not entered: calls there are conditional or bound to local names.
const _ROWBATCH_SCOPE_HEADS = (
    :->, :generator, :comprehension, :let, :for, :while, :if, :elseif, :&&, :||, :try,
    :do, :function, :macrocall, :quote, :$, :local, :global,
)

_expr_count(ex, s) = ex === s ? 1 : ex isa Expr ? sum(a -> _expr_count(a, s), ex.args; init = 0) : 0
_is_mf_call(ex) = ex isa Expr && ex.head == :call && ex.args[1] isa Expr &&
    ex.args[1].head == :. && ex.args[1].args[1] === :model_funs
_has_mf_call(ex) = ex isa Expr && (_is_mf_call(ex) || any(_has_mf_call, ex.args))

# The precomputed value of a row-invariant site, else the call itself. One call node, so
# the hoister lifts it whole; no closure, since an RGF turns closures into opaque closures,
# which Enzyme cannot differentiate.
@inline _refree_or_call(pre::NamedTuple, ::Val{k}, f::F, args...) where {k, F} =
    haskey(pre, :__refree) ? getfield(getfield(pre, :__refree), k) : f(args...)
@inline _refree_or_call(pre, ::Val, f::F, args...) where {F} = f(args...)

function _formulas_rowbatch!(det_exprs, obs_exprs, det_names, binds, bind_names, not_free, per_row)
    # nodes an input may use: RE-free and without model-function calls (computed per row)
    xblocked = copy(not_free)
    row_dets = Set{Symbol}()
    for i in eachindex(det_names)
        s = _hoist_collect!(Set{Symbol}(), det_exprs[i])
        if !isdisjoint(s, xblocked) || _has_mf_call(det_exprs[i])
            push!(xblocked, det_names[i])
        elseif !isdisjoint(s, per_row) || !isdisjoint(s, row_dets)
            push!(row_dets, det_names[i])
        end
    end
    row_syms = union(per_row, row_dets)
    sites = Expr[]
    rsites = Expr[]
    memo = Dict{Expr, Expr}()
    whits = Dict{Symbol, Int}()
    hit(ex) = (length(ex.args) == 3 && ex.args[3] isa Symbol && (whits[ex.args[3]] = get(whits, ex.args[3], 0) + 1); nothing)
    function rw(ex, assigned = _hoist_assigned(ex))
        ex isa Expr || return ex
        (ex.head in _ROWBATCH_SCOPE_HEADS || _hoist_local_block(ex)) && return ex
        if _is_mf_call(ex) && _hoist_movable(ex, assigned) &&
                !any(a -> a isa Expr && a.head in (:parameters, :kw, :...), ex.args)
            haskey(memo, ex) && (hit(ex); return memo[ex])
            args = ex.args[2:end]
            sa = _hoist_collect!(Set{Symbol}(), Expr(:tuple, args...))
            if isdisjoint(sa, xblocked) && !any(_has_mf_call, args)
                if length(args) == 2 && !isdisjoint(_hoist_collect!(Set{Symbol}(), args[1]), row_syms) &&
                        isdisjoint(_hoist_collect!(Set{Symbol}(), args[2]), row_syms)
                    push!(sites, ex)
                    hit(ex)
                    n = QuoteNode(Symbol("__nl_rb_", length(sites)))
                    return memo[ex] = :(haskey(ctx, :__rowbatch) ? getproperty(getproperty(ctx, :__rowbatch), $(n)) : $(ex))
                elseif isdisjoint(sa, row_syms)
                    push!(rsites, ex)
                    hit(ex)
                    n = QuoteNode(Symbol("__nl_rs_", length(rsites)))
                    return memo[ex] = :(_refree_or_call(prede, Val($(n)), $(ex.args[1]), $(args...)))
                end
            end
        end
        return Expr(ex.head, map(a -> rw(a, assigned), ex.args)...)
    end
    orig_det = copy(det_exprs)
    orig_all = vcat(orig_det, obs_exprs)
    map!(rw, det_exprs, det_exprs)
    map!(rw, obs_exprs, obs_exprs)
    isempty(sites) && isempty(rsites) && return nothing

    # binds and (transitively) the deterministic nodes the given expressions read
    function needed(exprs)
        need = Set{Symbol}()
        foreach(ex -> _hoist_collect!(need, ex), exprs)
        idx = Int[]
        for i in reverse(eachindex(det_names))
            det_names[i] in need || continue
            pushfirst!(idx, i)
            _hoist_collect!(need, orig_det[i])
        end
        bs = [binds[k] for k in eachindex(binds) if bind_names[k] in need]
        return vcat(bs, [:($(det_names[i]) = $(orig_det[i])) for i in idx])
    end
    nt(prefix, vals) = Expr(
        :call, Expr(:curly, :NamedTuple, Expr(:tuple, [QuoteNode(Symbol(prefix, k)) for k in eachindex(vals)]...)),
        Expr(:tuple, vals...)
    )
    rowx = static = refree = refreex = nothing
    if !isempty(sites)
        xs = Any[s.args[2] for s in sites]
        fw = Any[Expr(:tuple, s.args[1], s.args[3]) for s in sites]
        rowx = :(
            function (fixed_effects, constant_covariates_i, varying_covariates, model_funs, helpers)
                $(needed(vcat(xs, :t))...)
                return $(nt("__nl_rb_", xs))
            end
        )
        static = :(
            function (fixed_effects, constant_covariates_i, model_funs, helpers)
                $(needed(fw)...)
                return $(nt("__nl_rb_", fw))
            end
        )
    end
    if !isempty(rsites)
        refree = :(
            function (fixed_effects, constant_covariates_i, model_funs, helpers)
                $(needed(rsites)...)
                return $(nt("__nl_rs_", rsites))
            end
        )
        refreex = :(
            function (fixed_effects, constant_covariates_i, model_funs, helpers)
                $(needed(rsites)...)
                return $(nt("__nl_rs_", [Expr(:tuple, s.args...) for s in rsites]))
            end
        )
    end
    wcover = Symbol[s for (s, n) in whits if n == sum(ex -> _expr_count(ex, s), orig_all; init = 0)]
    return (rowx, static, refree, refreex, wcover)
end

# Names of the values a row depends on (`RI`), the function that computes the hoisted ones among them
# and the one that recomputes the other row-invariant values from them.
struct _RowInputs{RI, F, H}
    first::F
    hoist::H
end
_RowInputs(::Val{RI}, f::F, h::H) where {RI, F, H} = _RowInputs{RI, F, H}(f, h)

_indexed(ex, s) = ex isa Expr && ((ex.head == :ref && ex.args[1] === s) || any(a -> _indexed(a, s), ex.args))

# Minimum vertex cut between the parameters `srcs` and the row function, over the row-invariant values
# `names` (`deps[i]`: symbols of value i), the one closest to the parameters: unit-capacity maximum
# flow on the graph with split vertices. Vector-valued parameters (`whole`), which no row reads, are
# not cut.
function _row_cut(srcs, names, deps, row_used, whole)
    vs = vcat(srcs, names)
    id = Dict(s => i for (i, s) in enumerate(vs))
    n = length(vs)
    s, t = 2n + 1, 2n + 2                          # vertex v: v (in) -> n + v (out)
    cap = zeros(Int, 2n + 2, 2n + 2)
    for v in 1:n
        cap[v, n + v] = vs[v] in whole ? n + 1 : 1
        v <= length(srcs) && (cap[s, v] = n + 1)
        vs[v] in row_used && (cap[n + v, t] = n + 1)
    end
    for (i, d) in enumerate(deps), x in d
        haskey(id, x) && id[x] != length(srcs) + i && (cap[n + id[x], length(srcs) + i] = n + 1)
    end
    while true                                     # one more unit along a shortest path
        prev = zeros(Int, 2n + 2)
        prev[s] = s
        queue = [s]
        while !isempty(queue) && prev[t] == 0
            u = popfirst!(queue)
            for w in 1:(2n + 2)
                (cap[u, w] > 0 && prev[w] == 0) && (prev[w] = u; push!(queue, w))
            end
        end
        prev[t] == 0 && break
        w = t
        while w != s
            cap[prev[w], w] -= 1
            cap[w, prev[w]] += 1
            w = prev[w]
        end
    end
    reach = falses(2n + 2)                         # vertices with a residual path from the parameters
    reach[s] = true
    queue = [s]
    while !isempty(queue)
        u = popfirst!(queue)
        for w in 1:(2n + 2)
            (cap[u, w] > 0 && !reach[w]) && (reach[w] = true; push!(queue, w))
        end
    end
    return Set{Symbol}(vs[v] for v in 1:n if reach[v] && !reach[n + v])
end

function _formulas_build_formulas_expr(
        ir::FormulasIR,
        fixed_names::Vector{Symbol},
        re_names::Vector{Symbol},
        prede_names::Vector{Symbol},
        const_cov_names::Vector{Symbol},
        varying_cov_names::Vector{Symbol},
        helper_names::Vector{Symbol},
        model_fun_names::Vector{Symbol},
        state_names::Vector{Symbol},
        signal_names::Vector{Symbol},
        index_sym::Symbol,
        collect_fixed_names::Vector{Symbol} = Symbol[];
        dynamic_cov_names::Vector{Symbol} = Symbol[],
        vector_names::Vector{Symbol} = Symbol[],
        hoist::Bool = true
    )
    _formulas_check_det_order(
        ir,
        vcat(
            fixed_names, re_names, prede_names, const_cov_names, varying_cov_names,
            helper_names, model_fun_names, state_names, signal_names
        )
    )
    det_exprs = copy(ir.det_exprs)
    # crossing-time nodes are computed by the solver event callback and merged into
    # `sol_accessors`; rewrite them to read that value. Done before the bare-state
    # guard (crossing_time takes symbol-literal args, not x(t) calls).
    if !isempty(ir.crossings)
        cross_names = Set(spec.name for spec in ir.crossings)
        for i in eachindex(ir.det_names)
            if ir.det_names[i] in cross_names
                det_exprs[i] = Expr(
                    :call, :getproperty, :sol_accessors,
                    QuoteNode(ir.det_names[i])
                )
            end
        end
    end
    obs_exprs = copy(ir.obs_exprs)
    all_exprs = vcat(det_exprs, obs_exprs)

    var_syms = Set(ir.var_syms)
    prop_syms = Set(ir.prop_syms)
    time_call_syms = Set(ir.time_call_syms)

    for s in vcat(state_names, signal_names)
        if _formulas_state_used_bare.(all_exprs, s) |> any
            error("State or derived signal $(s) must be called as $(s)(t) in @formulas.")
        end
    end

    # `ξ` is not a time symbol in @formulas: it binds only when the model declares a name ξ,
    # otherwise it fails with UndefVarError at the first evaluation.
    if :ξ in var_syms && !(
            :ξ in fixed_names || :ξ in re_names || :ξ in prede_names ||
                :ξ in const_cov_names || :ξ in varying_cov_names || :ξ in helper_names ||
                :ξ in model_fun_names
        )
        error("`ξ` is used in @formulas but the model declares no name ξ; it is not a time symbol there. Use `t`, e.g. `x(t)`.")
    end

    # Also recognize S(vc) as a state-time call when vc is a varying covariate.
    vc_time_args = Set{Symbol}()
    let all_state_syms = Set(vcat(state_names, signal_names)),
            vc_syms_early = Set(varying_cov_names)

        for ex in all_exprs
            _formulas_collect_vc_state_calls!(
                ex, all_state_syms, vc_syms_early, time_call_syms, vc_time_args
            )
        end
    end

    required_states = [s for s in state_names if s in time_call_syms]
    required_signals = [s for s in signal_names if s in time_call_syms]

    state_call_syms = Set(vcat(required_states, required_signals))
    expr_outcomes = [Symbol[] for _ in ir.det_names]
    for (j, dets) in enumerate(_formulas_outcome_dets(ir))
        foreach(k -> push!(expr_outcomes[k], ir.obs_names[j]), dets)
    end
    append!(expr_outcomes, [[y] for y in ir.obs_names])
    known_syms = _formula_time_known_syms(const_cov_names, varying_cov_names, dynamic_cov_names, helper_names)
    excl_syms = Set{Symbol}(vcat(helper_names, model_fun_names))
    all_exprs = [
        _formulas_replace_state_calls(
                ex, state_call_syms, vc_time_args, known_syms, excl_syms, Tuple(expr_outcomes[i])
            )
            for (i, ex) in enumerate(all_exprs)
    ]
    isempty(dynamic_cov_names) ||
        (all_exprs = [_formulas_clamp_dyn_calls(ex, Set(dynamic_cov_names)) for ex in all_exprs])
    det_exprs = all_exprs[1:length(det_exprs)]
    obs_exprs = all_exprs[(length(det_exprs) + 1):end]
    # Calls left unrewritten (`x(1.0)`, `x(tt)`) used to fail with an UndefVarError.
    for s in vcat(state_names, signal_names)
        any(ex -> _formulas_state_called(ex, s), all_exprs) &&
            error("State or derived signal $(s) must be called with the time variable, as $(s)(t) or $(s)(t - c), in @formulas.")
    end

    helper_syms = Set(helper_names)
    model_fun_syms = Set(model_fun_names)
    all_exprs = [
        _formulas_rewrite_calls(ex, helper_syms, model_fun_syms)
            for ex in all_exprs
    ]
    det_exprs = all_exprs[1:length(det_exprs)]
    obs_exprs = all_exprs[(length(det_exprs) + 1):end]

    # Locals of the generated function; a model name equal to one rebinds it.
    reserved = sort(
        [
            s for s in (
                    :fixed_effects, :random_effects, :helpers, :model_funs, :prede,
                    :varying_covariates, :constant_covariates_i, :sol_accessors,
                )
                if s in var_syms || s in prop_syms
        ]
    )
    isempty(reserved) ||
        error("$(join(string.(reserved), ", ")) may not be used as a model name in @formulas: the name is reserved for internal use. Rename it.")
    fixed_set = Set(fixed_names)
    re_set = Set(re_names)
    prede_set = Set(prede_names)
    const_cov_set = Set(const_cov_names)
    varying_cov_set = Set(varying_cov_names)

    # Every namespace a bare name resolves from. Outcome, deterministic-node, helper,
    # model-function, state and signal names used to be omitted, so an outcome sharing
    # a name with a fixed effect silently used the fixed effect (#312).
    let namespaces = (
            fixed_set, re_set, prede_set, const_cov_set, varying_cov_set,
            Set(helper_names), Set(model_fun_names), Set(state_names),
            Set(signal_names), Set(ir.det_names), Set(ir.obs_names),
        )
        for sym in union(namespaces...)
            Base.count(ns -> sym in ns, namespaces) > 1 &&
                error("Symbol $(sym) is ambiguous in @formulas (appears in multiple namespaces).")
        end
    end

    fixed_used = [s for s in fixed_names if s in var_syms]
    re_used = [s for s in re_names if s in var_syms]
    prede_used = [s for s in prede_names if s in var_syms]

    prop_const = [s for s in prop_syms if s in const_cov_set]
    prop_var = [s for s in prop_syms if s in varying_cov_set]

    bare_const = [s for s in var_syms if s in const_cov_set && !(s in prop_syms)]
    bare_var = [s for s in var_syms if s in varying_cov_set && !(s in prop_syms)]

    explicit_var = [s for s in bare_var if s in time_call_syms]
    implicit_var = [s for s in bare_var if !(s in time_call_syms)]

    collect_fixed_set = Set(collect_fixed_names)
    binds = Expr[]
    push!(binds, :(t = getproperty(varying_covariates, $(QuoteNode(index_sym)))))

    for s in fixed_used
        if s in collect_fixed_set
            push!(binds, :($(s) = collect(getproperty(fixed_effects, $(QuoteNode(s))))))
        else
            push!(binds, :($(s) = getproperty(fixed_effects, $(QuoteNode(s)))))
        end
    end
    for s in re_used
        push!(binds, :($(s) = _re_bind(random_effects, Val($(QuoteNode(s))))))
    end
    # Helpers and model functions outside call heads (`h.(v)`, `map(h, v)`) need a local.
    for s in helper_names
        s in var_syms && push!(binds, :($(s) = getproperty(helpers, $(QuoteNode(s)))))
    end
    for s in model_fun_names
        s in var_syms && push!(binds, :($(s) = getproperty(model_funs, $(QuoteNode(s)))))
    end
    for s in prede_used
        push!(binds, :($(s) = getproperty(prede, $(QuoteNode(s)))))
    end
    for s in prop_const
        push!(binds, :($(s) = getproperty(constant_covariates_i, $(QuoteNode(s)))))
    end
    for s in prop_var
        push!(binds, :($(s) = getproperty(varying_covariates, $(QuoteNode(s)))))
    end
    for s in bare_const
        push!(binds, :($(s) = getproperty(constant_covariates_i, $(QuoteNode(s)))))
    end
    for s in explicit_var
        push!(binds, :($(s) = getproperty(varying_covariates, $(QuoteNode(s)))))
    end
    for s in implicit_var
        push!(
            binds, quote
                local __nl_val__ = getproperty(varying_covariates, $(QuoteNode(s)))
                if __nl_val__ isa Function
                    $(s) = __nl_val__(t)
                else
                    $(s) = __nl_val__
                end
            end
        )
    end
    bind_names = Symbol[something(_hoist_bind_name(b), :t) for b in binds]
    bind_names[(end - length(implicit_var) + 1):end] .= implicit_var

    rowbatch_expr = nothing
    # the state of a recursion replaces covariates row by row: nothing is known in advance
    if hoist && !(:recursion_update in helper_names)
        not_free = Set{Symbol}(
            vcat(
                re_names, prede_names, state_names, signal_names, dynamic_cov_names,
                [:sol_accessors, :random_effects, :prede, :ctx, :ξ, :rand, :randn, :randexp, :rand!, :randn!, :shuffle, :shuffle!, :sample]
            )
        )
        per_row = Set{Symbol}(vcat(varying_cov_names, [index_sym, :t, :varying_covariates]))
        rowbatch_expr = _formulas_rowbatch!(
            det_exprs, obs_exprs, ir.det_names, binds, bind_names, not_free, per_row
        )
    end

    # Row-invariant deterministic nodes are evaluated once per individual in
    # `calculate_prede` (stored as `prede.__hoisted`); the fallback branch recomputes them
    # for contexts whose prede carries no hoisted values.
    blocked = Set{Symbol}(
        vcat(
            varying_cov_names, dynamic_cov_names, state_names, signal_names,
            [
                index_sym, :t, :ξ, :sol_accessors, :varying_covariates, :ctx, :rand, :randn,
                :randexp, :rand!, :randn!, :shuffle, :shuffle!, :sample,
            ]
        )
    )
    hoisted_idx, hoisted_obs_idx = hoist ?
        _formulas_hoistable(ir.det_names, det_exprs, obs_exprs, blocked) : (Int[], Int[])
    hoisted_names = vcat(ir.det_names[hoisted_idx], ir.obs_names[hoisted_obs_idx])
    hoisted_exprs = vcat(det_exprs[hoisted_idx], obs_exprs[hoisted_obs_idx])
    rest_idx = setdiff(eachindex(ir.det_names), hoisted_idx)
    rest_obs_idx = setdiff(eachindex(obs_exprs), hoisted_obs_idx)
    # Row-invariant subexpressions of the remaining nodes become auto-named hoisted values
    # (not part of `hoisted_names`, never in the all/obs outputs).
    lifted_names = Symbol[]
    lifted_exprs = Any[]
    if hoist
        lift_blocked = union(blocked, Set(ir.det_names[rest_idx]))
        taken = Set{Symbol}(vcat(ir.det_names, ir.obs_names))
        foreach(ex -> _hoist_collect!(taken, ex), vcat(det_exprs, obs_exprs))
        memo = Dict{Any, Symbol}()
        for i in rest_idx
            det_exprs[i] = _hoist_lift(det_exprs[i], lift_blocked, Set{Symbol}(), lifted_names, lifted_exprs, memo, taken)
        end
        for j in rest_obs_idx
            obs_exprs[j] = _hoist_lift(obs_exprs[j], lift_blocked, Set{Symbol}(), lifted_names, lifted_exprs, memo, taken)
        end
    end
    store_names = vcat(hoisted_names, lifted_names)
    store_exprs = vcat(hoisted_exprs, lifted_exprs)
    hoist_expr = nothing
    all_binds = copy(binds)
    if isempty(store_names)
        det_assigns = [:($(ir.det_names[i]) = $(det_exprs[i])) for i in eachindex(ir.det_names)]
    else
        hoisted_assigns = [:($(n) = $(ex)) for (n, ex) in zip(store_names, store_exprs)]
        hoist_used = Set{Symbol}()
        foreach(ex -> _hoist_collect!(hoist_used, ex), store_exprs)
        rest_used = Set{Symbol}()
        foreach(i -> _hoist_collect!(rest_used, det_exprs[i]), rest_idx)
        foreach(j -> _hoist_collect!(rest_used, obs_exprs[j]), rest_obs_idx)
        hbinds = [b for b in binds if _hoist_bind_name(b) in hoist_used]
        # binds only the hoisted nodes use (e.g. `collect(P)`) leave the per-row function
        binds = [
            b for b in binds
                if (n = _hoist_bind_name(b)) === nothing || !(n in hoist_used) || n in rest_used
        ]
        hoist_bind = [
            :($(n) = getproperty(__nl_hv__, $(QuoteNode(n)))) for n in store_names
        ]
        hoist_stmt = :(
            if haskey(prede, :__hoisted)
                __nl_hv__ = getproperty(prede, :__hoisted)
                $(hoist_bind...)
            else
                $(hbinds...)
                $(hoisted_assigns...)
            end
        )
        det_assigns = Any[hoist_stmt]
        append!(det_assigns, [:($(ir.det_names[i]) = $(det_exprs[i])) for i in rest_idx])
        # hoisted observation nodes are read back by name
        obs_exprs = Any[j in hoisted_obs_idx ? ir.obs_names[j] : obs_exprs[j] for j in eachindex(obs_exprs)]
        hoist_expr = :(
            function (fixed_effects, random_effects, prede, constant_covariates_i, model_funs, helpers)
                $(hbinds...)
                $(hoisted_assigns...)
                return $(Expr(:call, Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(store_names)...)), Expr(:tuple, store_names...)))
            end
        )
    end
    # Smallest set of values through which the parameters reach a row (`_row_cut`), by source: (fixed,
    # random, preDE, hoisted, all stored hoisted names, those recomputed from the set by `cut_expr`);
    # `nothing` where rows read something else that may carry derivatives.
    row_inputs = nothing
    if hoist && rowbatch_expr === nothing && isempty(state_call_syms) && isempty(ir.crossings)
        row_used = Set{Symbol}()
        foreach(i -> _hoist_collect!(row_used, det_exprs[i]), isempty(store_names) ? eachindex(ir.det_names) : rest_idx)
        foreach(ex -> _hoist_collect!(row_used, ex), obs_exprs)
        srcs = vcat(fixed_used, re_used, prede_used)
        whole = Symbol[s for s in srcs if s in vector_names || any(ex -> _indexed(ex, s), ir.det_exprs) || any(ex -> _indexed(ex, s), ir.obs_exprs)]
        # not covered: rows that read all of a parameter block or a vector, or a parameter with an index
        if isdisjoint(row_used, (:fixed_effects, :random_effects, :prede, :ctx, :sol_accessors)) && isdisjoint(row_used, whole)
            deps = [_hoist_collect!(Set{Symbol}(), ex) for ex in store_exprs]
            cut = _row_cut(srcs, store_names, deps, row_used, whole)
            need = copy(row_used)
            again = Symbol[]
            for i in reverse(eachindex(store_names))
                (store_names[i] in need && !(store_names[i] in cut)) || continue
                pushfirst!(again, store_names[i])
                union!(need, deps[i])
            end
            pick(names) = Tuple(s for s in names if s in cut)
            ids = (pick(fixed_used), pick(re_used), pick(prede_used), pick(store_names), Tuple(store_names), Tuple(again))
            # the hoisted values of the set alone, from the parameters
            first_expr = nothing
            if !isempty(ids[4])
                up = Set{Symbol}(ids[4])
                for i in reverse(eachindex(store_names))
                    store_names[i] in up && union!(up, deps[i])
                end
                first_expr = :(
                    function (fixed_effects, random_effects, prede, constant_covariates_i, model_funs, helpers)
                        $([b for b in all_binds if _hoist_bind_name(b) in up]...)
                        $([:($(n) = $(ex)) for (n, ex) in zip(store_names, store_exprs) if n in up]...)
                        return $(Expr(:call, Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(ids[4])...)), Expr(:tuple, ids[4]...)))
                    end
                )
            end
            cut_expr = nothing
            if !isempty(again)
                cut_expr = :(
                    function (fixed_effects, random_effects, prede, constant_covariates_i, model_funs, helpers)
                        $([b for b in all_binds if _hoist_bind_name(b) in need && !(_hoist_bind_name(b) in setdiff(vcat(fixed_used, re_used, prede_used), cut))]...)
                        $([:($(s) = getproperty(prede, $(QuoteNode(s)))) for s in ids[4]]...)
                        $([:($(n) = $(ex)) for (n, ex) in zip(store_names, store_exprs) if n in again]...)
                        return $(Expr(:call, Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(again)...)), Expr(:tuple, again...)))
                    end
                )
            end
            row_inputs = (ids, first_expr, cut_expr)
        end
    end
    all_vals = vcat([:($(name)) for name in ir.det_names], obs_exprs)

    all_nt = Expr(
        :call,
        Expr(
            :curly, :NamedTuple,
            Expr(:tuple, QuoteNode.(vcat(ir.det_names, ir.obs_names))...)
        ),
        Expr(:tuple, all_vals...)
    )

    obs_nt = Expr(
        :call,
        Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(ir.obs_names)...)),
        Expr(:tuple, obs_exprs...)
    )

    all_expr = :(
        function (ctx, sol_accessors, constant_covariates_i, varying_covariates)
            fixed_effects = ctx.fixed_effects
            random_effects = ctx.random_effects
            prede = ctx.prede
            helpers = ctx.helpers
            model_funs = ctx.model_funs
            $(binds...)
            $(det_assigns...)
            return $all_nt
        end
    )

    obs_expr = :(
        function (ctx, sol_accessors, constant_covariates_i, varying_covariates)
            fixed_effects = ctx.fixed_effects
            random_effects = ctx.random_effects
            prede = ctx.prede
            helpers = ctx.helpers
            model_funs = ctx.model_funs
            $(binds...)
            $(det_assigns...)
            return $obs_nt
        end
    )

    return (all_expr, obs_expr, required_states, required_signals, hoist_expr, hoisted_names, rowbatch_expr, row_inputs)
end

# Rewrite call heads and dot-path bases that the @Model caller's module defines but
# NoLimits does not (user-loaded modules/types) into `getglobal` calls, so the generated
# functions can use them while all NoLimits-visible names keep their old resolution.
# Names bound inside the generated function (arguments, covariate/node binds) are
# excluded so same-named globals at the call site cannot hijack them.
function _qualify_context_globals(ex, mod::Module)
    (mod === @__MODULE__) && return ex
    locals = Set{Symbol}()
    _collect_assigned_syms!(locals, ex)
    if ex isa Expr && ex.head == :function
        _collect_arg_syms!(locals, ex.args[1])
    end
    return _qcg(ex, mod, locals)
end
# Argument names, including a lone `f(p)` arg and typed `x::T` args.
_collect_arg_syms!(::Set{Symbol}, ::Any) = nothing
_collect_arg_syms!(s::Set{Symbol}, a::Symbol) = (push!(s, a); nothing)
function _collect_arg_syms!(s::Set{Symbol}, ex::Expr)
    if ex.head === :(::) || ex.head === :kw
        _collect_arg_syms!(s, ex.args[1])
    else
        foreach(a -> _collect_arg_syms!(s, a), ex.args)
    end
    return nothing
end
_collect_assigned_syms!(::Set{Symbol}, ex) = nothing
function _collect_assigned_syms!(s::Set{Symbol}, ex::Expr)
    ex.head == :(=) && _nl_collect_bound_syms!(s, ex.args[1])
    foreach(a -> _collect_assigned_syms!(s, a), ex.args)
    return nothing
end
_qcg(ex, ::Module, ::Set{Symbol}) = ex
# A bare value (`b * REFWT`) defined only by the caller.
_qcg(s::Symbol, mod::Module, locals::Set{Symbol}) = _qcg_sym(s, mod, locals)
@inline function _qcg_sym(s::Symbol, mod::Module, locals::Set{Symbol})
    s in locals && return s
    _nl_shadowed_distribution(s) && return _caller_global(Distributions, s)
    isdefined(mod, s) || return s
    # A caller definition wins over a different function NoLimits happens to see (`norm`).
    isdefined(@__MODULE__, s) && getglobal(mod, s) === getglobal(@__MODULE__, s) && return s
    return _caller_global(mod, s)
end
# `getglobal(mod, :s)`, not a `GlobalRef`: a GlobalRef in a stored body holds a `Core.Binding`,
# which Enzyme's `make_zero` cannot copy (#432).
_caller_global(mod::Module, s::Symbol) = Expr(:call, :getglobal, mod, QuoteNode(s))
_qcg_index(ex, mod::Module, locals::Set{Symbol}) = _qcg(ex, mod, locals)
function _qcg_index(s::Symbol, mod::Module, locals::Set{Symbol})
    (s === :end || s === :begin) && return s
    return _qcg_sym(s, mod, locals)
end
function _qcg_index(ex::Expr, mod::Module, locals::Set{Symbol})
    ex.head == :ref && return _qcg(ex, mod, locals)
    return Expr(ex.head, map(a -> _qcg_index(a, mod, locals), ex.args)...)
end
function _qcg(ex::Expr, mod::Module, locals::Set{Symbol})
    if ex.head in (:quote, :line)
        return ex
    elseif ex.head == :macrocall
        return Expr(:macrocall, ex.args[1], map(a -> _qcg(a, mod, locals), ex.args[2:end])...)
    elseif ex.head == :kw
        return Expr(:kw, ex.args[1], map(a -> _qcg(a, mod, locals), ex.args[2:end])...)
    elseif ex.head in (:->, :function)
        inner = union(locals, _macro_scope_bound(ex))
        return Expr(ex.head, map(a -> _qcg(a, mod, inner), ex.args)...)
    elseif ex.head == :call && ex.args[1] isa Symbol
        return Expr(
            :call, _qcg_sym(ex.args[1], mod, locals),
            map(a -> _qcg(a, mod, locals), ex.args[2:end])...
        )
    elseif ex.head == :. && ex.args[1] isa Symbol
        return Expr(
            :., _qcg_sym(ex.args[1], mod, locals),
            map(a -> _qcg(a, mod, locals), ex.args[2:end])...
        )
    elseif ex.head == :ref
        # bare globals used as indices, e.g. `x(t)[NSTATE]`
        return Expr(
            :ref, _qcg(ex.args[1], mod, locals),
            map(a -> _qcg_index(a, mod, locals), ex.args[2:end])...
        )
    end
    return Expr(ex.head, map(a -> _qcg(a, mod, locals), ex.args)...)
end

"""
    get_formulas_builders(f::Formulas; fixed_names, random_names, prede_names,
                          const_cov_names, varying_cov_names, dynamic_cov_names,
                          helper_names, model_fun_names, state_names, signal_names,
                          index_sym) -> (all_fn, obs_fn, req_states, req_signals)

Compile the formula expressions into two runtime-generated functions and return them
together with lists of required DE states and signals.

# Returns
- `all_fn`: function `(ctx, sol_accessors, const_cov_i, vary_cov) -> NamedTuple`
  evaluating all deterministic and observation nodes.
- `obs_fn`: function `(ctx, sol_accessors, const_cov_i, vary_cov) -> NamedTuple`
  evaluating observation nodes only.
- `req_states::Vector{Symbol}`: DE state names that are accessed in the formulas.
- `req_signals::Vector{Symbol}`: derived signal names that are accessed in the formulas.

# Keyword Arguments
- `fixed_names`, `random_names`, `prede_names`, `const_cov_names`, `varying_cov_names`:
  symbol lists from each model namespace. `dynamic_cov_names` lists the dynamic covariates
  among `varying_cov_names`.
- `helper_names`, `model_fun_names`: callable symbol lists.
- `state_names`, `signal_names`: DE state and signal names for time-call rewriting.
- `index_sym::Symbol = :t`: the varying-covariates key used to extract the current time.
"""
function get_formulas_builders(
        f::Formulas;
        fixed_names::Vector{Symbol} = Symbol[],
        collect_fixed_names::Vector{Symbol} = Symbol[],
        random_names::Vector{Symbol} = Symbol[],
        prede_names::Vector{Symbol} = Symbol[],
        const_cov_names::Vector{Symbol} = Symbol[],
        varying_cov_names::Vector{Symbol} = Symbol[],
        dynamic_cov_names::Vector{Symbol} = Symbol[],
        helper_names::Vector{Symbol} = Symbol[],
        model_fun_names::Vector{Symbol} = Symbol[],
        state_names::Vector{Symbol} = Symbol[],
        signal_names::Vector{Symbol} = Symbol[],
        index_sym::Symbol = :t,
        context_module::Module = @__MODULE__,
        vector_names::Vector{Symbol} = Symbol[],
        hoist::Bool = true
    )
    (form_all_expr, form_obs_expr, req_states, req_signals, hoist_expr, hoisted_names, rowbatch_expr, row_inputs) = _formulas_build_formulas_expr(
        f.ir,
        fixed_names, random_names, prede_names,
        const_cov_names, varying_cov_names,
        helper_names, model_fun_names,
        state_names, signal_names,
        index_sym,
        collect_fixed_names;
        dynamic_cov_names, vector_names, hoist
    )

    # Globals only the @Model call site defines (e.g. Copulas.SklarDist) are
    # qualified to `context_module`; everything else keeps resolving in NoLimits,
    # so formulas relying on NoLimits-visible names (logistic, ...) still work.
    form_all_expr = _lower_range_comprehensions(_rewrite_filtered_generators(_qualify_context_globals(form_all_expr, context_module)))
    form_obs_expr = _lower_range_comprehensions(_rewrite_filtered_generators(_qualify_context_globals(form_obs_expr, context_module)))
    form_all_rgf = RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, form_all_expr)
    form_obs_rgf = RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, form_obs_expr)

    hoist_rgf = if hoist_expr === nothing
        nothing
    else
        RuntimeGeneratedFunction(
            @__MODULE__, @__MODULE__,
            _lower_range_comprehensions(_rewrite_filtered_generators(_qualify_context_globals(hoist_expr, context_module)))
        )
    end
    rowbatch = rowbatch_expr === nothing ? nothing : _FormulasRowBatch(
            map(rowbatch_expr[1:4]) do ex
                ex === nothing ? nothing : RuntimeGeneratedFunction(
                    @__MODULE__, @__MODULE__,
                    _lower_range_comprehensions(_rewrite_filtered_generators(_qualify_context_globals(ex, context_module)))
                )
        end..., rowbatch_expr[5]
        )
    rgf(ex) = ex === nothing ? nothing : RuntimeGeneratedFunction(
            @__MODULE__, @__MODULE__,
            _lower_range_comprehensions(_rewrite_filtered_generators(_qualify_context_globals(ex, context_module)))
        )
    row_ri = row_inputs === nothing ? nothing : _RowInputs(Val(row_inputs[1]), rgf(row_inputs[2]), rgf(row_inputs[3]))
    return (form_all_rgf, form_obs_rgf, req_states, req_signals, hoist_rgf, hoisted_names, rowbatch, row_ri)
end

"""
    @formulas begin
        name = expr          # deterministic node
        outcome ~ dist(...)  # observation node
        ...
    end

Compile the observation model into a [`Formulas`](@ref) struct.

Two statement forms are supported:
- `name = expr` — a deterministic intermediate variable. May reference any previously
  defined deterministic name or any model symbol.
- `outcome ~ dist(...)` — an observation distribution. The right-hand side must be a
  `Distributions.Distribution` constructor.

Symbols are resolved from (in order): fixed effects, random effects, pre-DE variables,
constant covariates, varying covariates, helper functions, model functions, and DE
state/signal accessors. State and signal names must be called with a time argument:
`x1(t)` or `x1(t - offset)`.

Dynamic covariates must be called as `w(t)`; a bare reference is rejected.

As in `@randomEffects`, `NormalizingPlanarFlow(ψ)` is rewritten to the generated
`NPF_ψ(ψ)` model function, so a flow can be used directly as an outcome distribution.
The flow is multivariate, so the observation column must hold vectors.

A right-hand side can be a `begin ... end` block. The names it assigns must not be names that
another line of `@formulas` uses or defines.

The `@formulas` block is required in every `@Model`.
"""
macro formulas(block)
    det_names, det_exprs, obs_names, obs_exprs, line_exprs = _parse_formulas(block)
    # `NormalizingPlanarFlow(ψ)` is sugar for the generated `NPF_ψ(ψ)` model function,
    # in @formulas as well as in @randomEffects (#288). `line_exprs` keeps the original
    # spelling for display.
    det_exprs = _rewrite_npf_calls.(det_exprs)
    obs_exprs = _rewrite_npf_calls.(obs_exprs)
    all_exprs = vcat(det_exprs, obs_exprs)
    _nl_check_locals("@formulas", vcat(det_names, obs_names), all_exprs)
    det_set = Set(det_names)

    call_heads = Set{Symbol}()
    var_syms = Set{Symbol}()
    prop_syms = Set{Symbol}()
    time_call_syms = Set{Symbol}()
    for ex in all_exprs
        _formulas_collect_call_symbols(ex, call_heads)
        _formulas_collect_var_symbols(ex, var_syms)
        _formulas_collect_property_bases(ex, prop_syms)
        _formulas_collect_time_calls(ex, time_call_syms)
    end

    delete!(var_syms, :t)
    # A bare ξ stays: it binds only when the model declares a name ξ (#467).
    for name in det_names
        delete!(var_syms, name)
    end

    fun_syms = Set(
        [
            s
                for s in call_heads
                if !(
                    isdefined(Base, s) || isdefined(Distributions, s) ||
                    isdefined(@__MODULE__, s)
                )
        ]
    )
    var_syms = _macro_filter_var_syms(var_syms)

    crossing_specs = Expr[]
    for i in eachindex(det_names)
        cs = _formulas_crossing_spec(det_names[i], det_exprs[i])
        cs === nothing && continue
        push!(
            crossing_specs,
            :(
                CrossingSpec(
                    $(QuoteNode(cs[1])), $(QuoteNode(cs[2])),
                    $(QuoteNode(cs[3])), $(cs[4]), $(QuoteNode(cs[5]))
                )
            )
        )
    end

    return quote
        meta = FormulasMeta($(Expr(:vect, QuoteNode.(obs_names)...)))
        ir = FormulasIR(
            $(Expr(:vect, QuoteNode.(det_names)...)),
            $(Expr(:vect, QuoteNode.(det_exprs)...)),
            $(Expr(:vect, QuoteNode.(obs_names)...)),
            $(Expr(:vect, QuoteNode.(obs_exprs)...)),
            $(Expr(:vect, QuoteNode.(collect(call_heads))...)),
            $(Expr(:vect, QuoteNode.(collect(var_syms))...)),
            $(Expr(:vect, QuoteNode.(collect(prop_syms))...)),
            $(Expr(:vect, QuoteNode.(collect(time_call_syms))...)),
            $(Expr(:vect, QuoteNode.(line_exprs)...)),
            $(Expr(:vect, crossing_specs...))
        )
        Formulas(meta, ir)
    end
end
