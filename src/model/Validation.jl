# Model-build validation shared by @Model: catches undefined/typo'd symbols, reserved
# names and structurally empty observation models at construction time instead of
# letting them surface as UndefVarError deep inside a fitted objective.

# Time symbols that may not be shadowed by an effect name. `ξ` is a legal effect name.
# Individual model blocks may reserve it for their own syntax.
const _NL_RESERVED_EFFECT_NAMES = (:t,)
# Symbols that are always bound at evaluation time and are never "undefined".
const _NL_TIME_SYMBOLS = (:t, :ξ)

# Symbols that resolve to an actual binding at formula-evaluation time (Base/Distributions/
# NoLimits names, plus anything defined in the module where @Model was written).
# Distributions re-exports SpecialFunctions, so `eta`, `beta`, `gamma`, `zeta` and
# `digamma` -- common parameter names -- used to pass as defined (#312). A name the
# user's own module resolves (e.g. via `using SpecialFunctions`) still counts.
function _nl_resolvable_reexport(m::Module, s::Symbol)
    isdefined(m, s) || return false
    b = getfield(m, s)
    return !(b isa Function && nameof(parentmodule(b)) === :SpecialFunctions)
end

function _nl_symbol_resolvable(s::Symbol, mod::Module)
    return isdefined(Base, s) || _nl_resolvable_reexport(Distributions, s) ||
        _nl_resolvable_reexport(@__MODULE__, s) || isdefined(mod, s)
end

# Names an expression binds locally: anonymous-function arguments, `do` arguments, and
# comprehension/generator iteration variables. `ntuple(s -> ntuple(j -> ..., 2), 2)` inside
# @formulas binds `s` and `j`, which are not undefined symbols.
function _nl_collect_bound_syms!(out::Set{Symbol}, ex)
    ex isa Symbol && (push!(out, ex); return out)
    ex isa Expr || return out
    if ex.head == :tuple || ex.head == :parameters || ex.head == :block   # `(y; k = 1) ->` is a block
        for a in ex.args
            _nl_collect_bound_syms!(out, a)
        end
    elseif ex.head == :(::) || ex.head == :kw
        _nl_collect_bound_syms!(out, ex.args[1])
    elseif ex.head == :(=) && length(ex.args) == 2   # `for i in ...` inside a generator
        _nl_collect_bound_syms!(out, ex.args[1])
    elseif ex.head == :filter   # `for i in ... if cond`: the specs follow the condition
        for a in ex.args[2:end]
            _nl_collect_bound_syms!(out, a)
        end
    end
    return out
end

_nl_unwhere(ex) = ex isa Expr && ex.head == :where ? _nl_unwhere(ex.args[1]) : ex
_nl_is_call(ex) = (ex = _nl_unwhere(ex); ex isa Expr && ex.head == :call)
# Argument names and `where` type parameters of a signature.
function _nl_signature_args(sig)
    params = Any[]
    while sig isa Expr && sig.head == :where
        append!(params, (p isa Expr && p.head in (:<:, :>:) ? p.args[1] : p for p in sig.args[2:end]))
        sig = sig.args[1]
    end
    return Expr(:tuple, (_nl_is_call(sig) ? sig.args[2:end] : Any[sig])..., params...)
end

# Default values of the signatures bound since #549 (`where`, `(y; k = 1) ->`) are free;
# positional defaults of the other forms are not scanned.
function _nl_collect_default_syms!(out::Set{Symbol}, sig, bound::Set{Symbol})
    sig isa Expr || return out
    if sig.head in (:kw, :(=)) && length(sig.args) == 2
        _nl_collect_free_syms!(out, sig.args[2], bound)
    elseif sig.head in (:tuple, :parameters, :block, :where, :call)
        args = sig.head == :call ? sig.args[2:end] : sig.head == :where ? sig.args[1:1] : sig.args
        foreach(a -> _nl_collect_default_syms!(out, a, bound), args)
    end
    return out
end
_nl_scan_defaults(sig) = sig isa Expr && sig.head in (:where, :block)

# Free symbols of a user expression: call heads included; property names, keyword-argument
# names and locally bound names excluded (`x.Age` contributes `x`, `Normal(; σ = s)`
# contributes `s`, `j -> f(j)` contributes neither).
function _nl_collect_free_syms!(out::Set{Symbol}, ex, bound::Set{Symbol} = Set{Symbol}())
    # `begin`/`end` are index keywords (#427).
    ex isa Symbol && (ex in bound || ex === :begin || ex === :end || push!(out, ex); return out)
    ex isa Expr || return out
    if _macro_is_broadcast(ex)
        _nl_collect_free_syms!(out, ex.args[1], bound)
        return _nl_collect_free_syms!(out, ex.args[2], bound)
    elseif ex.head == :.
        return _nl_collect_free_syms!(out, ex.args[1], bound)
    elseif ex.head == :block
        for stmt in ex.args
            _nl_collect_free_syms!(out, stmt, bound)
            stmt isa Expr || continue
            if stmt.head in (:(=), :function) && _nl_is_call(stmt.args[1])
                push!(bound, _nl_unwhere(stmt.args[1]).args[1])   # local function name
            elseif stmt.head == :(=) || stmt.head == :local
                foreach(a -> _nl_collect_bound_syms!(bound, a), stmt.head == :local ? stmt.args : stmt.args[1:1])
            end
        end
        return out
    elseif ex.head == :if || ex.head == :elseif
        _nl_collect_free_syms!(out, ex.args[1], bound)
        branches = [copy(bound) for _ in ex.args[2:end]]
        for (body, inner) in zip(ex.args[2:end], branches)
            _nl_collect_free_syms!(out, body, inner)
        end
        union!(bound, branches...)
        return out
    elseif ex.head == :(=) && length(ex.args) == 2
        lhs = ex.args[1]
        if _nl_is_call(lhs)   # short function definition
            inner = union(bound, _nl_collect_bound_syms!(Set{Symbol}(), _nl_signature_args(lhs)))
            _nl_scan_defaults(lhs) && _nl_collect_default_syms!(out, lhs, inner)
            return _nl_collect_free_syms!(out, ex.args[2], inner)
        elseif lhs isa Expr && lhs.head in (:ref, :.)
            _nl_collect_free_syms!(out, lhs, bound)
        end
        # Named-tuple keys and `let` targets are not free.
        return _nl_collect_free_syms!(out, ex.args[2], bound)
    elseif ex.head == :let
        inner = union(bound, _macro_scope_bound(ex))
        foreach(a -> _nl_collect_free_syms!(out, a, inner), ex.args)
        return out
    elseif ex.head == :kw && length(ex.args) == 2
        return _nl_collect_free_syms!(out, ex.args[2], bound)
    elseif ex.head == :-> || ex.head == :function
        inner = union(bound, _nl_collect_bound_syms!(Set{Symbol}(), _nl_signature_args(ex.args[1])))
        _nl_scan_defaults(ex.args[1]) && _nl_collect_default_syms!(out, ex.args[1], inner)
        return _nl_collect_free_syms!(out, ex.args[2], inner)
    elseif ex.head == :local
        foreach(a -> a isa Expr && _nl_collect_free_syms!(out, a, bound), ex.args)
        return out
    elseif ex.head == :try
        _nl_collect_free_syms!(out, ex.args[1], bound)
        inner = ex.args[2] isa Symbol ? union(bound, (ex.args[2],)) : bound
        foreach(a -> _nl_collect_free_syms!(out, a, inner), ex.args[3:end])
        return out
    elseif ex.head == :for
        inner = copy(bound)
        spec = ex.args[1]
        iterators = spec.head == :block ? spec.args : (spec,)
        for iter in iterators
            iter isa LineNumberNode && continue
            _nl_collect_free_syms!(out, iter.args[2], inner)
            _nl_collect_bound_syms!(inner, iter.args[1])
        end
        return _nl_collect_free_syms!(out, ex.args[2], inner)
    elseif ex.head == :generator || ex.head == :comprehension ||
            ex.head == :typed_comprehension
        inner = copy(bound)
        for a in ex.args[2:end]
            _nl_collect_bound_syms!(inner, a)
        end
        for a in ex.args
            _nl_collect_free_syms!(out, a, inner)
        end
        return out
    end
    for a in ex.args
        _nl_collect_free_syms!(out, a, bound)
    end
    return out
end

function _nl_unknown_syms(exprs, known::Set{Symbol}, mod::Module)
    syms = Set{Symbol}()
    for ex in exprs
        _nl_collect_free_syms!(syms, ex)
    end
    return sort(
        [
            s
                for s in syms
                if Base.isidentifier(s) && !(s in known) && !(s in _NL_TIME_SYMBOLS) &&
                !_nl_symbol_resolvable(s, mod)
        ]
    )
end

function _validate_helper_symbols(block, helper_names, context_module)
    block === nothing && return nothing
    for stmt in block.args
        stmt isa Expr || continue
        def = _parse_helper(stmt)
        unknown = sort(
            [
                s for s in _helper_free_syms(def)
                    if Base.isidentifier(s) && !(s in helper_names) && !_nl_symbol_resolvable(s, context_module)
            ]
        )
        isempty(unknown) ||
            error("@helpers function $(def.name) references undefined symbol(s) $(join(string.(unknown), ", ")). Helpers cannot read model parameters directly. Pass model values as arguments.")
    end
    return nothing
end

# A state has no value before the solve. A state name that is no model name on these
# right-hand sides would otherwise bind to a same-named global of the calling module (#533).
function _nl_check_state_refs(names, exprs, state_names, known::Set{Symbol}, block::String, what::String)
    states = setdiff(Set{Symbol}(state_names), known)
    isempty(states) && return nothing
    for (name, ex) in zip(names, exprs)
        bad = sort!([s for s in _nl_collect_free_syms!(Set{Symbol}(), ex) if s in states])
        isempty(bad) && continue
        error("$(block): the right-hand side of `$(name)` references the DE state $(join(string.(bad), ", ")). $(what) A same-named global of the calling module is not used; write the value directly or rename the global.")
    end
    return nothing
end

function _validate_initialde_symbols(
        initial; fixed_names, re_names, prede_names, const_cov_names,
        helper_names, model_fun_names, state_names = Symbol[]
    )
    initial === nothing && return nothing
    ir = initial.ir
    known_vars = Set{Symbol}(vcat(fixed_names, re_names, prede_names, const_cov_names))
    _nl_check_state_refs(
        ir.names, ir.exprs, state_names, known_vars, "@initialDE",
        "Initial values cannot depend on states, including other initial values of the block."
    )
    globals = Set(g.args[3].value for g in ir.globals)
    for sym in sort(ir.var_syms)
        resolved = sym in ir.prop_syms ? sym in const_cov_names : sym in known_vars || sym in globals
        resolved || error("Unknown symbol $(sym) in initialDE.")
    end
    known_funs = Set{Symbol}(vcat(helper_names, model_fun_names))
    for sym in sort(ir.call_syms)
        something(_helper_unmarker(sym), sym) in known_funs || sym in globals ||
            error("Unknown function $(sym) in initialDE.")
    end
    return nothing
end

function _validate_prede_state_refs(prede; fixed_names, re_names, const_cov_names, state_names)
    prede === nothing && return nothing
    names = get_prede_names(prede)
    known = Set{Symbol}(vcat(fixed_names, re_names, const_cov_names, names))
    return _nl_check_state_refs(
        names, [l.args[2] for l in get_prede_lines(prede)], state_names, known,
        "@preDifferentialEquation", "Pre-DE variables are computed before the ODE is solved, so states have no value there."
    )
end

function _nl_check_reserved_names(names, what::AbstractString)
    bad = [s for s in names if s in _NL_RESERVED_EFFECT_NAMES]
    isempty(bad) && return nothing
    error("$(what) may not be named $(join(string.(bad), ", ")): `t` is reserved for the time variable used in @DifferentialEquation and @formulas.")
end

"""
    _validate_model_symbols(...)

Run at the end of `@Model`. Rejects reserved names, an observation-free `@formulas`
block, constant covariates called as functions, and symbols in `@formulas` /
`@randomEffects` that resolve against no model namespace and no visible binding.
"""
function _nl_collect_field_accesses!(out::Vector{Pair{Symbol, Symbol}}, ex)
    ex isa Expr || return out
    if ex.head == :. && ex.args[1] isa Symbol && ex.args[2] isa QuoteNode &&
            ex.args[2].value isa Symbol
        push!(out, ex.args[1] => ex.args[2].value)
    end
    for a in ex.args
        _nl_collect_field_accesses!(out, a)
    end
    return out
end

# `x.age` when the covariate declares `[:Age]` used to surface as a ComponentArrays
# FieldError from inside the objective (#206).
function _nl_check_covariate_fields(exprs, covariates)
    accesses = Pair{Symbol, Symbol}[]
    for ex in exprs
        _nl_collect_field_accesses!(accesses, ex)
    end
    for (base, field) in accesses
        hasproperty(covariates.params, base) || continue
        p = getproperty(covariates.params, base)
        hasproperty(p, :columns) || continue
        field in p.columns ||
            error("Covariate `$(base)` has no column `$(field)`. Declared columns: $(join(string.(p.columns), ", ")).")
    end
    return nothing
end

# Declared input width / output width of a model-function parameter block, or `nothing`
# when it cannot be determined statically (duck-typed so no Lux/SimpleChains dependency).
_nl_fun_in_dim(p) = nothing
_nl_fun_in_dim(p::SoftTreeParameters) = p.input_dim
_nl_fun_in_dim(p::SplineParameters) = 1
function _nl_fun_in_dim(p::NNParameters)
    p.chain isa FFNN && return p.chain.sizes[1]
    hasproperty(p.chain, :layers) || return nothing
    layers = p.chain.layers
    isempty(layers) && return nothing
    l = first(layers)
    # Embedding's `in_dims` is the vocabulary size, not an input length.
    nameof(typeof(l)) === :Embedding && return nothing
    return hasproperty(l, :in_dims) ? l.in_dims : nothing
end

_nl_fun_out_dim(p) = nothing
_nl_fun_out_dim(p::SoftTreeParameters) = p.n_output
_nl_fun_out_dim(p::NNParameters) = p.chain isa FFNN ? p.chain.sizes[end] : nothing

# Collect `f(arg, θ)` and `f(arg, θ)[k]` for model-function names `f`.
function _nl_collect_fun_calls!(
        out::Vector{Tuple{Symbol, Any, Union{Nothing, Int}}},
        ex, fun_syms::Set{Symbol}, idx::Union{Nothing, Int} = nothing
    )
    ex isa Expr || return out
    if ex.head == :ref && length(ex.args) == 2 && ex.args[2] isa Integer
        _nl_collect_fun_calls!(out, ex.args[1], fun_syms, Int(ex.args[2]))
        return out
    end
    if ex.head == :call && ex.args[1] isa Symbol && ex.args[1] in fun_syms &&
            length(ex.args) == 3
        push!(out, (ex.args[1], ex.args[2], idx))
    end
    for a in ex.args
        _nl_collect_fun_calls!(out, a, fun_syms, nothing)
    end
    return out
end

# Call-shape mistakes on NN / soft-tree / spline model functions used to surface as a raw
# DimensionMismatch/MethodError/BoundsError from inside the AD-typed objective (#206,
# #209, #214, #215). The check is static, so it costs nothing at fit time.
# Statically known input length, or `nothing` (splats, `vcat` of possible vectors).
function _nl_fun_arg_len(arg, scalar_syms)
    arg isa Expr || return nothing
    if arg.head == :vect
        any(a -> a isa Expr && a.head == :..., arg.args) && return nothing
        return length(arg.args)
    elseif arg.head == :call && arg.args[1] === :vcat
        parts = arg.args[2:end]
        all(a -> a isa Number || a in scalar_syms, parts) || return nothing
        return length(parts)
    end
    return nothing
end

# Names known to hold a scalar: time and `RealNumber` fixed effects. `Covariate` cells may
# be arrays; DataModel checks them against the data (#707).
function _nl_scalar_syms(fixed)
    out = Set{Symbol}(_NL_TIME_SYMBOLS)
    params = get_params(fixed)
    for n in keys(params)
        getproperty(params, n) isa RealNumber && push!(out, n)
    end
    return out
end

function _nl_check_model_fun_calls(exprs, fixed, scalar_syms = Set{Symbol}(_NL_TIME_SYMBOLS))
    params = get_params(fixed)
    by_fun = Dict{Symbol, Any}()
    for name in keys(params)
        p = getproperty(params, name)
        hasproperty(p, :function_name) && (by_fun[p.function_name] = p)
    end
    isempty(by_fun) && return nothing

    calls = Tuple{Symbol, Any, Union{Nothing, Int}}[]
    for ex in exprs
        _nl_collect_fun_calls!(calls, ex, Set(keys(by_fun)))
    end
    for (fun, arg, idx) in calls
        p = by_fun[fun]
        want_in = _nl_fun_in_dim(p)
        if want_in !== nothing
            got = _nl_fun_arg_len(arg, scalar_syms)
            if got === nothing
                # Only splines take a scalar. Other symbols may hold a vector.
                (arg isa Number || arg in scalar_syms) && !(p isa SplineParameters) &&
                    error("$(fun) (parameter $(p.name)) expects a length-$(want_in) input vector; got the scalar `$(arg)`. Write $(fun)([$(want_in == 1 ? string(arg) : "a, b, ...")], $(p.name)).")
            elseif got != want_in
                error("$(fun) (parameter $(p.name)) expects a length-$(want_in) input vector; got length $(got).")
            end
            want_in == 1 && p isa SplineParameters && arg isa Expr &&
                arg.head == :vect &&
                error("$(fun) (parameter $(p.name)) takes a scalar input; got a length-$(length(arg.args)) vector.")
        end
        want_out = _nl_fun_out_dim(p)
        want_out === nothing || idx === nothing || idx <= want_out ||
            error("$(fun) (parameter $(p.name)) returns $(want_out) output(s); index [$(idx)] is out of range.")
    end
    return nothing
end

# Constructors that read a vector as last argument as standard deviations.
const _NL_SD_VECTOR_DISTS = (:MvNormal, :MvLogNormal, :MvLogitNormal, :DiagTDist, :mvtdist)

# `param => constructor` for each call in `ex` whose last argument is a key of `diag_names`.
function _nl_collect_sd_diagonals!(out::Dict{Symbol, Symbol}, ex, diag_names::Dict{Symbol, Symbol})
    ex isa Expr || return out
    ctor = _dist_type_symbol(ex)
    if ctor in _NL_SD_VECTOR_DISTS && length(ex.args) > 1 && haskey(diag_names, ex.args[end])
        get!(out, diag_names[ex.args[end]], ctor)
    end
    foreach(a -> _nl_collect_sd_diagonals!(out, a, diag_names), ex.args)
    return out
end

# A `RealDiagonalMatrix` value is a vector in the model blocks, so `MvNormal(μ, Ω)` reads
# variances as standard deviations (#502). Renaming lines (`S = Ω`) are followed. A value
# passed through a helper is not: `Diagonal(Ω .^ 2)` builds the same distribution.
function _nl_warn_sd_diagonals(fixed, re_exprs, formula_exprs, lines)
    params = get_params(fixed)
    diag_names = Dict{Symbol, Symbol}(n => n for n in keys(params) if getproperty(params, n) isa RealDiagonalMatrix)
    isempty(diag_names) && return nothing
    found = Dict{Symbol, Symbol}()
    foreach(ex -> _nl_collect_sd_diagonals!(found, ex, diag_names), re_exprs)
    for (name, rhs) in lines
        haskey(diag_names, rhs) && (diag_names[name] = diag_names[rhs])
    end
    foreach(ex -> _nl_collect_sd_diagonals!(found, ex, diag_names), formula_exprs)
    for (name, ctor) in sort!(collect(found))
        @warn "The RealDiagonalMatrix parameter $(name) is passed to $(ctor) as a vector, so its entries are used as standard deviations, not as variances. Write Diagonal($(name)) if the entries are variances, or Diagonal($(name) .^ 2) to keep the present results."
    end
    return nothing
end

@once function _validate_model_symbols(
        formulas, random, covariates, fixed;
        fixed_names, re_names, prede_names, const_cov_names, varying_cov_names,
        helper_names, model_fun_names, state_names, signal_names, context_module,
        de = nothing, prede = nothing, initial = nothing
    )
    _nl_check_reserved_names(fixed_names, "Fixed effects")
    _nl_check_reserved_names(re_names, "Random effects")
    # Covariates are exempt: `t = Covariate()` is how the time column is declared.

    # A pre-DE output silently shadowed a same-named effect or covariate inside
    # @DifferentialEquation and @initialDE (#312).
    for (other, what) in (
            (fixed_names, "fixed effect"), (re_names, "random effect"),
            (const_cov_names, "constant covariate"),
        )
        clash = sort([s for s in prede_names if s in other])
        isempty(clash) ||
            error("@preDifferentialEquation output(s) $(join(string.(clash), ", ")) collide with the $(what)(s) of the same name and would shadow them inside @DifferentialEquation and @initialDE. Rename the pre-DE variable.")
    end

    ir = get_formulas_ir(formulas)
    isempty(ir.obs_names) &&
        error("@formulas defines no observation: add at least one `outcome ~ Distribution(...)` line. (A line written with `=` defines a deterministic node, not an observation.)")

    for i in eachindex(ir.det_names)
        rhs = ir.det_exprs[i]
        rhs isa Expr && rhs.head == :call && rhs.args[1] isa Symbol &&
            isdefined(Distributions, rhs.args[1]) &&
            getfield(Distributions, rhs.args[1]) isa Type &&
            getfield(Distributions, rhs.args[1]) <: Distribution &&
            error("@formulas node `$(ir.det_names[i])` assigns a distribution with `=`. Use `~` to declare an observation: `$(ir.det_names[i]) ~ $(rhs.args[1])(...)`.")
    end

    # A parameter named like a function used in the block shadowed it at evaluation.
    shadowing = sort([s for s in ir.call_heads if s in fixed_names || s in re_names])
    isempty(shadowing) ||
        error("Parameter(s) $(join(string.(shadowing), ", ")) shadow a function of the same name called in @formulas. Rename the parameter.")

    # The differential-equation check (#314) had no @formulas counterpart.
    bare_dyn = sort(
        [
            # `t` is the row time in @formulas even when the time column is declared dynamic.
            s for s in covariates.dynamic
                if s !== :t && !(s in ir.prop_syms) &&
                any(ex -> _formulas_state_used_bare(ex, s), vcat(ir.det_exprs, ir.obs_exprs))
        ]
    )
    isempty(bare_dyn) ||
        error("Dynamic covariate(s) $(join(string.(bare_dyn), ", ")) are used without (t) in @formulas. Call them as w(t) or make them constant.")
    (:t in covariates.dynamic && :t in ir.call_heads) &&
        error("t is the time variable in @formulas and cannot be called as t(t), also when the time column is declared as t = DynamicCovariate(). Use t.")

    const_cov_set = Set(const_cov_names)
    called_consts = sort([s for s in ir.call_heads if s in const_cov_set])
    isempty(called_consts) ||
        error("Constant covariate(s) $(join(string.(called_consts), ", ")) are called like functions in @formulas. Use them as variables (e.g. `x` or `x.field`), or declare them as DynamicCovariate and call `w(t)`.")

    known = Set{Symbol}(
        vcat(
            fixed_names, re_names, prede_names, const_cov_names,
            varying_cov_names, helper_names, model_fun_names, state_names, signal_names,
            ir.det_names, ir.obs_names
        )
    )
    _nl_check_covariate_fields(vcat(ir.det_exprs, ir.obs_exprs), covariates)
    # Model functions are also called in @DifferentialEquation, @preDifferentialEquation
    # and @randomEffects; those failed only at fit time.
    fun_exprs = Any[ir.det_exprs..., ir.obs_exprs..., values(get_re_dist_exprs(random))...]
    de === nothing || append!(fun_exprs, get_de_lines(de))
    prede === nothing || append!(fun_exprs, get_prede_lines(prede))
    scalar_syms = _nl_scalar_syms(fixed)
    # A state with a scalar initial value (`x1 = 1.0`) is a scalar in @DifferentialEquation.
    if initial !== nothing
        for (n, e) in zip(initial.ir.names, initial.ir.exprs)
            e.head == :call && e.args[1] === :identity &&
                (e.args[2] isa Number || e.args[2] in scalar_syms) && push!(scalar_syms, n)
        end
    end
    _nl_check_model_fun_calls(fun_exprs, fixed, scalar_syms)

    unknown = _nl_unknown_syms(
        vcat(ir.det_exprs, ir.obs_exprs), known, context_module
    )
    if !isempty(unknown)
        # `NPF_x` can only come from the `NormalizingPlanarFlow(x)` rewrite -- point back
        # at the spelling the user actually wrote.
        npf_hint = any(startswith(string(s), "NPF_") for s in unknown) ?
            " `NormalizingPlanarFlow(x)` requires `x` to be an `NPFParameter` in @fixedEffects." : ""
        error("@formulas references undefined symbol(s) $(join(string.(unknown), ", ")). They are not a fixed effect, random effect, pre-DE variable, covariate, helper, model function or DE state/signal.$(npf_hint)")
    end

    # Varying covariates in an RE distribution are rejected later, by DataModel, with a
    # message about `constant_on` -- do not pre-empt it here.
    re_known = Set{Symbol}(
        vcat(
            fixed_names, const_cov_names, varying_cov_names,
            helper_names, _helper_marker.(helper_names), model_fun_names
        )
    )
    re_syms = get_re_syms(random)
    re_dist_exprs = get_re_dist_exprs(random)
    # Model names a distribution cannot read; a same-named global would be used instead (#533).
    # A state `I` (SIR) leaves `I` the identity matrix, unless the caller has its own global `I`.
    others = vcat(state_names, signal_names, ir.det_names, ir.obs_names)
    _nl_caller_redefines(context_module, :I) || filter!(!=(:I), others)
    hidden = setdiff(Set{Symbol}(vcat(re_names, prede_names, others)), re_known)
    for name in re_names
        used = sort([s for s in getproperty(re_syms, name) if s in hidden])
        isempty(used) ||
            error("RandomEffect `$(name)` references $(join(string.(used), ", ")). The distribution of a random effect can use fixed effects, constant covariates, helpers and model functions, but no other random effect, pre-DE variable, DE state or signal, and no name defined in @formulas. To nest two random effects, center `$(name)` at zero and use their sum in @formulas or @preDifferentialEquation. To use a global with such a name, write its module too, as in `LinearAlgebra.I`.")
        bad = sort(
            [
                s
                    for s in getproperty(re_syms, name)
                    if !(s in re_known) && !_nl_symbol_resolvable(s, context_module)
            ]
        )
        isempty(bad) ||
            error("RandomEffect `$(name)` references undefined symbol(s) $(join(string.(bad), ", ")). They are not a fixed effect, constant covariate, helper or model function.")
        heads = _macro_collect_call_symbols(
            getproperty(re_dist_exprs, name), Set{Symbol}()
        )
        bad_calls = sort(
            [
                s
                    for s in heads
                    if !(s in re_known) && !_nl_symbol_resolvable(s, context_module)
            ]
        )
        isempty(bad_calls) ||
            error("RandomEffect `$(name)` calls undefined function(s) $(join(string.(bad_calls), ", ")): check for a typo or a missing package extension (e.g. `using Copulas`).")
    end
    lines = Pair{Symbol, Any}[n => ex for (n, ex) in zip(ir.det_names, ir.det_exprs)]
    prede === nothing || prepend!(lines, [l.args[1] => l.args[2] for l in get_prede_lines(prede)])
    _nl_warn_sd_diagonals(fixed, values(re_dist_exprs), vcat(ir.det_exprs, ir.obs_exprs), lines)
    return nothing
end
