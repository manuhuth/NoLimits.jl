export @Model
export Model
export ODESolverConfig
export get_model_funs
export get_helper_funs
export get_solver_config
export set_solver_config
export get_source
export get_fixed
export get_random
export get_de
export get_prede
export get_initial
export get_formulas
export calculate_prede
export calculate_initial_state
export calculate_formulas_all
export calculate_formulas_obs

using RuntimeGeneratedFunctions

"""
    HelpersBundle{F}

Internal wrapper that stores the `NamedTuple` of compiled helper functions produced by
`@helpers`.
"""
struct HelpersBundle{F}
    funcs::F
end

"""
    CovariatesBundle{C}

Internal wrapper that stores the compiled [`Covariates`](@ref) struct produced by
`@covariates`.
"""
struct CovariatesBundle{C}
    covariates::C
end

"""
    FixedBundle{F, T, IT}

Internal wrapper grouping the [`FixedEffects`](@ref) struct with its forward and inverse
transforms for convenient access inside `Model`.
"""
struct FixedBundle{F, T, IT}
    fixed::F
    transform::T
    inverse_transform::IT
end

"""
    RandomBundle{R}

Internal wrapper that stores the compiled [`RandomEffects`](@ref) struct produced by
`@randomEffects`.
"""
struct RandomBundle{R}
    random::R
end

"""
    ODESolverConfig{A, K, T, F}

Configuration for the ODE solver used when integrating the `@DifferentialEquation` block.

# Fields
- `alg`: ODE algorithm (e.g. `Tsit5()`, `Rodas5P()`). `nothing` solves with `Tsit5()`, which
  gets a fifth of the step budget `maxiters` (default: 5000 steps, and 500 more for each event
  and covariate knot), and repeats a failed solve with `AutoTsit5(Rodas5P(); dtfac = 1)`, which
  switches to the stiff method when the problem needs it. A model whose solves are stiff at its
  start values uses this pair directly, as do gradients with `AutoEnzyme()`. Pass `Tsit5()` for a
  non-stiff model that should never switch.
- `kwargs::NamedTuple`: keyword arguments forwarded to `solve` (e.g. `abstol`, `reltol`).
- `args::Tuple`: positional arguments forwarded to `solve`.
- `saveat_mode::Symbol`: one of `:dense`, `:saveat`, or `:auto`.
  - `:dense` — full dense solution (required for non-constant time offsets in formulas).
  - `:saveat` — save only at observation + event + formula-offset times.
  - `:auto` — resolves to `:saveat` unless non-constant time offsets require `:dense`.
- `closed_form::Symbol`: closed-form linear-ODE fast path (see [`ClosedFormPlan`](@ref)).
  Eligibility is proven symbolically (exact, over all parameters).
  - `:auto` (default) — use the closed form for a whole-system constant-coefficient linear ODE
    that is diagonal, has two states (e.g. 1-cmt oral, 2-cmt IV), or has three to eight states
    without larger or one-way loops (e.g. 2-cmt oral, 3-cmt IV, transit chains). Dynamic covariates
    with `ConstantInterpolation` may enter it. Integrate numerically otherwise.
  - `:off` — always integrate numerically.
  - `:all` — additionally use the closed form for all other linear systems and
    linear/nonlinear splits. Exact, but for small dense systems not necessarily faster than
    the numerical solver on the gradient — opt in when exactness matters.
  - `:diagonal` — require a whole-system diagonal linear ODE; error otherwise.
- `fallback_alg`: ODE algorithm used to re-solve the same problem (same `kwargs`/`args`)
  when the solve with `alg` does not return a successful retcode, e.g. `Tsit5()` as `alg`
  with a step budget in `kwargs` and `AutoVern7(Rodas5P(); dtfac = 1)` as fallback. The failed first
  attempt is silent. `nothing` (default) means no second attempt.
- `stiffness_check`: threshold for solving with `fallback_alg` directly, skipping the
  attempt with `alg` (default `2.0e4`, `nothing` disables it; no effect without a
  `fallback_alg`). A problem goes to the fallback directly when the spectral radius ρ of
  the state Jacobian ∂f/∂u at `(u0, p, t0)` (primal values) satisfies
  `ρ · (t_end − t0) > stiffness_check`, or, for a solve with ForwardDiff dual numbers,
  when a Float64 solve of the primal problem with `alg` fails.
- `fallback_kwargs`: keyword arguments merged over `kwargs` for the solves with
  `fallback_alg` only, e.g. `(; maxiters = 10^5)` for a larger step budget of the stiff
  fallback. `NamedTuple()` (default) means the fallback uses `kwargs` unchanged.

Constructed by the `@Model` macro with defaults and updated via [`set_solver_config`](@ref).
"""
struct ODESolverConfig{A, K, T, F, S, FK}
    alg::A
    kwargs::K
    args::T
    saveat_mode::Symbol
    closed_form::Symbol
    fallback_alg::F
    stiffness_check::S
    fallback_kwargs::FK
end

const _DEFAULT_STIFFNESS_CHECK = 2.0e4

function ODESolverConfig(alg, kwargs, args, saveat_mode, closed_form, fallback_alg = nothing)
    return ODESolverConfig(
        alg, kwargs, args, saveat_mode, closed_form, fallback_alg, _DEFAULT_STIFFNESS_CHECK
    )
end
function ODESolverConfig(alg, kwargs, args, saveat_mode, closed_form, fallback_alg, stiffness_check)
    return ODESolverConfig(
        alg, kwargs, args, saveat_mode, closed_form, fallback_alg, stiffness_check, NamedTuple()
    )
end
ODESolverConfig() = ODESolverConfig(nothing, NamedTuple(), (), :dense, :auto)

"""
    DEBundle{D, I, P, S, B}

Internal wrapper grouping all ODE-related components: the compiled
[`DifferentialEquation`](@ref), [`InitialDE`](@ref), [`PreDifferentialEquation`](@ref),
[`ODESolverConfig`](@ref), and the compiled initial-condition builder function.

Fields are `nothing` when no `@DifferentialEquation` block is present.
"""
struct DEBundle{D, I, P, S, B}
    de::D
    initial::I
    prede::P
    solver::S
    initial_builder::B
end

function _validate_de_covariate_usage(de, covariates)
    de === nothing && return
    meta = get_de_meta(de)
    vars = Set(meta.var_syms)
    funs = Set(meta.fun_syms)

    varying = Set(covariates.varying)
    dynamic = Set(covariates.dynamic)
    constants = Set(covariates.constants)

    bad_vary = intersect(setdiff(varying, dynamic), union(vars, funs))
    if !isempty(bad_vary)
        bad = join(sort(collect(bad_vary)), ", ")
        error("Varying covariate(s) $(bad) are used in @DifferentialEquation. Only constant or dynamic covariates are allowed in DEs. Use ConstantCovariate/ConstantCovariateVector or DynamicCovariate/Vector (called as w(t)).")
    end

    bad_dyn = intersect(dynamic, vars)
    if !isempty(bad_dyn)
        bad = join(sort(collect(bad_dyn)), ", ")
        error("Dynamic covariate(s) $(bad) are used without (t) in @DifferentialEquation. Call them as w(t) or make them constant.")
    end

    bad_const = intersect(constants, funs)
    if !isempty(bad_const)
        bad = join(sort(collect(bad_const)), ", ")
        error("Constant covariate(s) $(bad) are called like functions in @DifferentialEquation. Use them as variables (e.g., x or x.field) or make them dynamic and call w(t).")
    end

    return nothing
end

# The generated DE parameter compiler raises the same two errors, but only on the first
# ODE solve (#314). The namespaces are known once @Model has assembled its blocks, so
# mirror the checks (and the messages) here.
function _validate_de_symbols(
        de; fixed_names, re_names, prede_names, const_cov_names, dynamic_cov_names,
        helper_names, model_fun_names, context_module::Union{Nothing, Module} = nothing
    )
    de === nothing && return nothing
    meta = get_de_meta(de)
    known_vars = Set{Symbol}(vcat(prede_names, re_names, fixed_names, const_cov_names))
    for sym in sort(collect(meta.var_syms))
        # globals of the defining module (e.g. a state dimension) resolve last
        sym in known_vars ||
            (context_module !== nothing && isdefined(context_module, sym)) ||
            error("Unknown symbol $(sym) in DifferentialEquation.")
    end
    known_funs = Set{Symbol}(vcat(dynamic_cov_names, model_fun_names, helper_names))
    for sym in sort(collect(meta.fun_syms))
        something(_helper_unmarker(sym), sym) in known_funs ||
            error("Unknown function $(sym) in DifferentialEquation.")
    end
    return nothing
end

_de_inline(ex, d) = ex isa Symbol ? get(d, ex, ex) : ex isa Expr ? Expr(ex.head, (_de_inline(a, d) for a in ex.args)...) : ex

# `t / λ > 0` switches at t = 0 for every λ: in a product, only the factor with the time moves it.
function _de_time_factor(ex)
    ex isa Expr && ex.head === :call && ex.args[1] in (:*, :/) || return ex
    timed = filter(a -> !isdisjoint(_nl_collect_free_syms!(Set{Symbol}(), a), (:t, :ξ)), ex.args[2:end])
    return length(timed) == 1 ? _de_time_factor(timed[1]) : ex
end

# Walks `ex`, helper calls included: `smooth` gets the symbols that reach its value other than
# through a comparison, `switch` those in a comparison with the time.
function _de_split_syms!(smooth::Set{Symbol}, switch::Set{Symbol}, ex, helpers::Vector{HelperDef})
    ex isa Symbol && return push!(smooth, ex)
    ex isa Expr || return smooth
    if ex.head === :generator   # in `t > q for q in T`, `q` stands for `T`; not in `q in 1:length(T)`
        specs = (s for a in ex.args[2:end] for s in (a.head === :filter ? a.args[2:end] : (a,)) if s.args[1] isa Symbol)
        ex = _de_inline(ex, Dict{Symbol, Any}(s.args[1] => Meta.isexpr(s.args[2], :call) ? nothing : s.args[2] for s in specs))
    end
    f = ex.head === :call && ex.args[1] isa Symbol ? ex.args[1] : nothing
    if ex.head === :comparison || f === :sign || f !== nothing && Base.operator_precedence(f) == Base.operator_precedence(:<)
        # not in a chain: `0 < t / λ < 1` also compares with 1
        f !== nothing && any(a -> a isa Number && iszero(a), ex.args) && (ex = Expr(:call, map(_de_time_factor, ex.args)...))
        syms = _nl_collect_free_syms!(Set{Symbol}(), ex)
        isdisjoint(syms, (:t, :ξ)) || union!(switch, syms)
        return smooth
    end
    args = f === nothing ? ex.args : ex.args[2:end]
    i = f === nothing ? nothing : findfirst(h -> h.name === something(_helper_unmarker(f), f), helpers)
    if i !== nothing && length(helpers[i].args) == length(args)
        body = _de_inline(helpers[i].body, Dict{Symbol, Any}(zip(helpers[i].args, args)))
        # without the helper itself, so that a recursive one ends
        return _de_split_syms!(smooth, switch, body, helpers[eachindex(helpers) .!= i])
    end
    foreach(a -> _de_split_syms!(smooth, switch, a, helpers), args)
    return smooth
end

# The derivative of a comparison is 0: AD misses that a parameter moves the switch `t > T1`.
function _warn_switch_parameters(de, prede, helpers_block, params)
    de === nothing && return nothing
    helpers = helpers_block === nothing ? HelperDef[] : [_parse_helper(s) for s in helpers_block.args if s isa Expr]
    params = Set{Symbol}(params)
    for ln in (prede === nothing ? () : get_prede_lines(prede))
        isdisjoint(_nl_collect_free_syms!(Set{Symbol}(), ln.args[2]), params) || push!(params, ln.args[1])
    end
    smooth, switch = Set{Symbol}(), Set{Symbol}()
    # `t > T1` written in the equations has a derivative (`_de_extract_switches!`)
    meta = get_de_meta(de)
    vars, funs, taus = Set(meta.var_syms), Set(meta.fun_syms), Any[]
    lines = [_de_extract_switches!(ln.args[end], vars, funs, taus) for ln in get_de_lines(de)]
    foreach(tau -> _nl_collect_free_syms!(smooth, tau), taus)
    foreach(ex -> _de_split_syms!(smooth, switch, ex, helpers), lines)
    names = sort!([s for s in get_de_meta(de).var_syms if s in params && (s in switch || !(s in smooth))])
    isempty(names) || @warn "@DifferentialEquation uses $(join(names, ", ")) in comparisons such as `t > $(names[1])`, whose derivative is 0. Unless the right-hand side is continuous at the switch, the gradient is wrong: fits that use it stop at the start values or away from the optimum and may still report convergence. The derivative is right when the condition is written in the equation itself, not in a helper, with `t` alone on one side of >, <, >= or <= and on the other side a scalar parameter, an element with a literal index (`T[1]`), or an expression of these with +, -, *, /, ^, exp, log or sqrt. Otherwise write a lag time as a shifted time in @formulas (`x(max(t - $(names[1]), 0.0))`), use a smooth switch, or fix the parameter with `constants`."
    return nothing
end

# Same messages as the per-individual runtime checks in `_ll_solve_de` /
# `_crossing_threshold`, raised once at build time (#314).
function _validate_crossings(formulas; state_names, fixed_names, prede_names)
    crossings = get_formulas_crossings(formulas)
    isempty(crossings) && return nothing
    states = Set{Symbol}(state_names)
    levels = Set{Symbol}(vcat(fixed_names, prede_names))
    for spec in crossings
        spec.state in states ||
            error("crossing state `$(spec.state)` is not a DE state.")
        spec.threshold in levels ||
            error("crossing_time threshold `$(spec.threshold)` was not found among the fixed effects or preDifferentialEquation variables.")
    end
    return nothing
end

"""
    FormulasBundle{F, A, O}

Internal wrapper grouping the compiled [`Formulas`](@ref) struct (and its optional
once-per-individual `hoist` function for row-invariant nodes) with its two
runtime-generated evaluation functions (`all` and `obs`) and the lists of DE states
and signals that the formulas require.
"""
struct FormulasBundle{F, A, O, H, RB, RI}
    formulas::F
    all::A
    obs::O
    required_states::Vector{Symbol}
    required_signals::Vector{Symbol}
    hoist::H
    hoisted_names::Vector{Symbol}
    # row-batched model-function calls (`_FormulasRowBatch`, #406) or `nothing`
    rowbatch::RB
    # names of the values the rows depend on (`_RowInputs`) or `nothing`
    row_inputs::RI
end

"""
    Model{F, R, C, D, H, O, S}

Top-level model struct produced by the `@Model` macro. Bundles all model components:
fixed effects, random effects, covariates, ODE system, helper functions, and observation
formulas.

# Fields
- `fixed::FixedBundle`: fixed-effects data (parameters, transforms, model functions).
- `random::RandomBundle`: random-effects data (distributions, logpdf).
- `covariates::CovariatesBundle`: covariate metadata.
- `de::DEBundle`: ODE system components (may hold `nothing` when no DE is defined).
- `helpers::HelpersBundle`: user-defined helper functions.
- `formulas::FormulasBundle`: observation model (deterministic + observation nodes).
- `source::S`: `NamedTuple` of the source expression for each `@Model` sub-block (or
  `nothing` for blocks not present), used by the model-extension form
  `@Model base begin ... end`. Is `nothing` for models built by other means.

Use accessor functions [`get_model_funs`](@ref), [`get_helper_funs`](@ref),
[`get_solver_config`](@ref), etc. rather than accessing fields directly.
"""
struct Model{F, R, C, D, H, O, S}
    fixed::F
    random::R
    covariates::C
    de::D
    helpers::H
    formulas::O
    source::S
end

# Backwards-compatible constructor: models built without stored source carry `nothing`.
function Model(fixed, random, covariates, de, helpers, formulas)
    return Model(fixed, random, covariates, de, helpers, formulas, nothing)
end

"""
    get_source(m::Model) -> Union{NamedTuple, Nothing}

Return the `NamedTuple` of stored sub-block source expressions used by the model-extension
form `@Model base begin ... end`, or `nothing` when the model carries no stored source.
"""
get_source(m::Model) = m.source

function _nl_short_join_symbols(v::AbstractVector{Symbol}; max_items::Int = 3)
    n = length(v)
    n == 0 && return "[]"
    if n <= max_items
        return "[" * join(string.(v), ", ") * "]"
    end
    head = join(string.(v[1:max_items]), ", ")
    return "[" * head * ", ... (+$(n - max_items))]"
end

function _nl_model_show_line(m::Model)
    fixed_names = get_names(m.fixed.fixed)
    re_names = get_re_names(m.random.random)
    outcomes = get_formulas_meta(m.formulas.formulas).obs_names
    ode = m.de.de === nothing ? :non_ode : :ode
    n_helpers = length(keys(m.helpers.funcs))
    return "Model(ode=$(ode), n_fixed=$(length(fixed_names)), n_random=$(length(re_names)), n_outcomes=$(length(outcomes)), n_helpers=$(n_helpers), outcomes=$(_nl_short_join_symbols(outcomes)))"
end

Base.show(io::IO, m::Model) = print(io, _nl_model_show_line(m))
Base.show(io::IO, ::MIME"text/plain", m::Model) = print(io, _nl_model_show_line(m))

function _model_find_block(block::Expr, head::Symbol)
    for stmt in block.args
        stmt isa LineNumberNode && continue
        stmt isa Expr || continue
        stmt.head == :macrocall || continue
        name = stmt.args[1]
        if name === Symbol("@", head)
            return stmt
        elseif name isa GlobalRef && name.name == Symbol("@", head)
            return stmt
        end
    end
    return nothing
end

# The @randomEffects, @preDifferentialEquation, @DifferentialEquation and @initialDE macros
# resolve a call name Base, Distributions or NoLimits defines there, before helpers. @Model
# renames calls of such helpers (`logistic`) to a marker that those blocks bind to the helper.
_helper_marker(f::Symbol) = Symbol("__nl_helper__", f)
function _helper_unmarker(s::Symbol)
    str = String(s)
    startswith(str, "__nl_helper__") || return nothing
    return Symbol(chopprefix(str, "__nl_helper__"))
end

# Undo the renaming for display.
_unmark_helper_calls(ex) = ex
_unmark_helper_calls(s::Symbol) = something(_helper_unmarker(s), s)
_unmark_helper_calls(ex::Expr) = Expr(ex.head, map(_unmark_helper_calls, ex.args)...)

function _model_colliding_helpers(helpers_expr)
    names = Set{Symbol}()
    helpers_expr isa Expr && helpers_expr.head == :macrocall || return names
    body = helpers_expr.args[end]
    body isa Expr && body.head == :block || return names
    for stmt in body.args
        stmt isa Expr && stmt.head in (:(=), :function) || continue
        sig = stmt.args[1]
        sig isa Expr && sig.head == :call && sig.args[1] isa Symbol || continue
        f = sig.args[1]
        (isdefined(Base, f) || isdefined(Distributions, f) || isdefined(@__MODULE__, f)) &&
            push!(names, f)
    end
    return names
end

# The other names that a model calls as functions: dynamic covariates (`length(t)`) and the
# `function_name` of a parameter. The blocks get these to put them before Base and NoLimits names.
_model_function_names!(names, ex) = names
function _model_function_names!(names, ex::Expr)
    if ex.head === :kw && ex.args[1] === :function_name
        ex.args[2] isa QuoteNode && push!(names, ex.args[2].value)
    elseif ex.head === :(=) && ex.args[2] isa Expr && ex.args[2].head === :call &&
            _macro_call_name(ex.args[2].args[1]) === :DynamicCovariate
        push!(names, ex.args[1])
    end
    foreach(a -> _model_function_names!(names, a), ex.args)
    return names
end

_rename_helper_calls(ex, ::Set{Symbol}) = ex
function _rename_helper_calls(ex::Expr, names::Set{Symbol})
    args = map(a -> _rename_helper_calls(a, names), ex.args)
    f = isempty(args) ? nothing : args[1]
    if f isa Symbol && f in names && (ex.head == :call || _macro_is_broadcast(ex))
        args[1] = _helper_marker(f)
    end
    return Expr(ex.head, args...)
end

# Rename helper calls on the right-hand sides of a block macrocall.
function _model_rename_helper_calls(blk, names::Set{Symbol})
    (isempty(names) || !(blk isa Expr && blk.head == :macrocall)) && return blk
    body = blk.args[end]
    body isa Expr && body.head == :block || return blk
    new_body = Expr(:block)
    for stmt in body.args
        if stmt isa Expr && stmt.head == :(=) && length(stmt.args) == 2
            stmt = Expr(:(=), stmt.args[1], _rename_helper_calls(stmt.args[2], names))
        elseif stmt isa Expr && stmt.head == :call && length(stmt.args) == 3 && stmt.args[1] === :~
            stmt = Expr(:call, :~, stmt.args[2], _rename_helper_calls(stmt.args[3], names))
        end
        push!(new_body.args, stmt)
    end
    return Expr(:macrocall, blk.args[1:(end - 1)]..., new_body)
end

function _model_macro_name(stmt::Expr)
    stmt.head == :macrocall || return nothing
    name = stmt.args[1]
    if name isa Symbol
        return name
    elseif name isa GlobalRef
        return name.name
    end
    return nothing
end

function _model_validate_blocks(block::Expr)
    block.head == :block || error("@Model expects a begin ... end block.")
    allowed = Set(
        Symbol.(
            [
                "@helpers",
                "@fixedEffects",
                "@covariates",
                "@randomEffects",
                "@preDifferentialEquation",
                "@DifferentialEquation",
                "@initialDE",
                "@formulas",
            ]
        )
    )
    counts = Dict{Symbol, Int}()
    ln = nothing
    for stmt in block.args
        if stmt isa LineNumberNode
            ln = stmt
            continue
        end
        stmt isa Expr ||
            error("Invalid statement in @Model; only macro blocks are allowed." * _stmt_loc(ln, stmt))
        stmt.head == :macrocall ||
            error("Invalid statement in @Model; only macro blocks are allowed." * _stmt_loc(ln, stmt))
        name = _model_macro_name(stmt)
        name === nothing && error("Invalid macro call in @Model." * _stmt_loc(ln, stmt))
        name in allowed ||
            error("Unknown block $(name) in @Model. Allowed blocks: $(collect(allowed))." * _stmt_loc(ln, stmt))
        counts[name] = get(counts, name, 0) + 1
        counts[name] > 1 &&
            error("Duplicate $(name) block in @Model. Each block can appear at most once." * _stmt_loc(ln, stmt))
    end
    return nothing
end

"""
    get_model_funs(m::Model) -> NamedTuple

Return the `NamedTuple` of callable model functions derived from `NNParameters`,
`SoftTreeParameters`, `SplineParameters`, and `NPFParameter` blocks in `@fixedEffects`.
"""
function get_model_funs(m::Model)
    return get_model_funs(m.fixed.fixed)
end

"""
    get_helper_funs(m::Model) -> NamedTuple

Return the `NamedTuple` of user-defined helper functions from the `@helpers` block.
"""
function get_helper_funs(m::Model)
    return m.helpers.funcs
end

"""
    get_solver_config(m::Model) -> ODESolverConfig

Return the [`ODESolverConfig`](@ref) controlling how the ODE is solved.
"""
get_solver_config(m::Model) = m.de.solver

@inline get_alg(c::ODESolverConfig) = c.alg
@inline get_solver_kwargs(c::ODESolverConfig) = c.kwargs
@inline get_solver_args(c::ODESolverConfig) = c.args
@inline get_saveat_mode(c::ODESolverConfig) = c.saveat_mode
@inline get_closed_form(c::ODESolverConfig) = c.closed_form

"""
    get_fixed(m::Model) -> FixedEffects

Return the fixed-effects block (the parsed `@fixedEffects` definitions).
"""
@inline get_fixed(m::Model) = m.fixed.fixed

"""
    get_random(m::Model) -> RandomEffects

Return the random-effects block (the parsed `@randomEffects` definitions).
"""
@inline get_random(m::Model) = m.random.random

"""
    get_de(m::Model)

Return the differential-equation block, or `nothing` for a non-ODE model.
"""
@inline get_de(m::Model) = m.de.de

"""
    get_prede(m::Model)

Return the pre-differential-equation block (the `@preDifferentialEquation` definitions).
"""
@inline get_prede(m::Model) = m.de.prede

"""
    get_initial(m::Model)

Return the initial-condition block (the `@initialDE` definitions).
"""
@inline get_initial(m::Model) = m.de.initial

"""
    get_formulas(m::Model) -> Formulas

Return the formulas block (the parsed `@formulas` definitions).
"""
@inline get_formulas(m::Model) = m.formulas.formulas

"""
    get_covariates(m::Model) -> Covariates

Return the covariates block. See also `get_covariates(dm::DataModel, name)` for
per-individual constant-covariate values.
"""
@inline get_covariates(m::Model) = m.covariates.covariates

const _SAVEAT_MODES = (:dense, :saveat, :auto)
const _CLOSED_FORM_MODES = (:auto, :off, :all, :diagonal)

# These fields used to be stored verbatim, so a typo'd mode or a non-NamedTuple kwargs
# container only failed much later inside the ODE solve (#222).
function _validate_solver_config(cfg::ODESolverConfig)
    cfg.saveat_mode in _SAVEAT_MODES ||
        error("Invalid saveat_mode $(repr(cfg.saveat_mode)). Use one of $(_SAVEAT_MODES).")
    cfg.closed_form in _CLOSED_FORM_MODES ||
        error("Invalid closed_form $(repr(cfg.closed_form)). Use one of $(_CLOSED_FORM_MODES).")
    cfg.kwargs isa NamedTuple ||
        error("Solver kwargs must be a NamedTuple such as (; abstol = 1e-8); got $(typeof(cfg.kwargs)).")
    cfg.fallback_kwargs isa NamedTuple ||
        error("fallback_kwargs must be a NamedTuple such as (; maxiters = 10^5); got $(typeof(cfg.fallback_kwargs)).")
    cfg.args isa Tuple ||
        error("Solver args must be a Tuple; got $(typeof(cfg.args)).")
    # A non-algorithm `alg` used to reach `solve` unchecked, and on the closed-form path
    # was never exercised at all (#314).
    if !(cfg.alg === nothing || cfg.alg isa SciMLBase.AbstractODEAlgorithm)
        hint = cfg.alg isa Union{Symbol, AbstractString} ?
            " Did you mean $(cfg.alg)()?" : ""
        error("alg must be an OrdinaryDiffEq algorithm such as Tsit5(); got $(typeof(cfg.alg)).$(hint)")
    end
    cfg.fallback_alg === nothing || cfg.fallback_alg isa SciMLBase.AbstractODEAlgorithm ||
        error("fallback_alg must be an OrdinaryDiffEq algorithm such as Rodas5P() or nothing; got $(typeof(cfg.fallback_alg)).")
    cfg.stiffness_check === nothing ||
        (cfg.stiffness_check isa Real && !(cfg.stiffness_check isa Bool) && cfg.stiffness_check > 0) ||
        error("stiffness_check must be a positive number or nothing; got $(repr(cfg.stiffness_check)).")
    return nothing
end

"""
    set_solver_config(m::Model, cfg::ODESolverConfig) -> Model
    set_solver_config(m::Model; alg, fallback_alg, stiffness_check, fallback_kwargs, kwargs, args, saveat_mode, closed_form) -> Model

Return a new `Model` with the ODE solver configuration replaced by `cfg`.
The keyword form constructs a new [`ODESolverConfig`](@ref) from the given keyword
arguments and replaces the existing configuration.

# Keyword Arguments
- `alg`: ODE algorithm (e.g. `Tsit5()`). `nothing` solves with `Tsit5()` and uses
  `AutoTsit5(Rodas5P(); dtfac = 1)` for stiff models and failed solves (see [`ODESolverConfig`](@ref)).
- `kwargs = NamedTuple()`: keyword arguments forwarded to `solve`.
- `args = ()`: positional arguments forwarded to `solve`.
- `saveat_mode::Symbol = :dense`: save-time mode (`:dense`, `:saveat`, or `:auto`).
- `closed_form::Symbol = :auto`: closed-form linear-ODE fast path. `:auto` uses it for a whole
  diagonal system, for a whole two-state constant-coefficient linear system (such as
  1-cmt oral or 2-cmt IV) and for most of three to eight states (such as 2-cmt oral, see
  [`ODESolverConfig`](@ref)); `:all` also for the other linear systems and
  linear/nonlinear splits; `:diagonal` requires a
  diagonal system and errors otherwise; `:off` always solves numerically.
- `fallback_alg = nothing`: algorithm for a second solve of the same problem when the solve
  with `alg` fails (non-successful retcode, e.g. `MaxIters` of a non-stiff method on a stiff
  stretch). Same `kwargs`/`args`; a step budget in `kwargs` applies to both attempts.
  Applies to every numerical solve (estimation incl. dual-number solves and crossing
  models, simulation, plotting, and the numerical part of a `closed_form = :all` split),
  not to an analytic closed-form solve.
- `stiffness_check = 2.0e4`: with a `fallback_alg`, solve with the fallback directly,
  without the attempt with `alg`, when the problem is stiff at its start:
  `ρ · (t_end − t0) > stiffness_check`, where ρ is the spectral radius of the state
  Jacobian ∂f/∂u at `(u0, p, t0)`, evaluated on primal (Float64) values. A solve with
  ForwardDiff dual numbers that passes this test first solves the primal problem with
  `alg` in Float64 (same `kwargs`, so the same step budget) and goes to the fallback
  directly when that fails. Both checks cost a small fraction of a failed attempt with
  `alg`, which runs the whole step budget (at dual cost for gradients) before the
  fallback starts. `nothing` disables the routing; without a `fallback_alg` it has no
  effect.
- `fallback_kwargs = NamedTuple()`: keyword arguments merged over `kwargs` for the solves
  with `fallback_alg` only, e.g. `(; maxiters = 10^5)` to give the stiff fallback a larger
  step budget than `alg`. The default keeps the shared `kwargs`.

Every keyword call rebuilds the whole configuration from these defaults, so pass every
setting you want in one call.
"""
function set_solver_config(m::Model, cfg::ODESolverConfig)
    _validate_solver_config(cfg)
    de_bundle = DEBundle(m.de.de, m.de.initial, m.de.prede, cfg, m.de.initial_builder)
    return Model(
        m.fixed, m.random, m.covariates, de_bundle, m.helpers, m.formulas, m.source
    )
end

function set_solver_config(
        m::Model; alg = nothing, fallback_alg = nothing,
        stiffness_check = _DEFAULT_STIFFNESS_CHECK, fallback_kwargs = NamedTuple(),
        kwargs = NamedTuple(),
        args = (), saveat_mode::Union{Symbol, AbstractString} = :dense,
        closed_form::Union{Symbol, AbstractString} = :auto
    )
    return set_solver_config(
        m,
        ODESolverConfig(
            alg, _as_namedtuple(kwargs), args,
            _as_symbol(saveat_mode), _as_symbol(closed_form), fallback_alg,
            stiffness_check, _as_namedtuple(fallback_kwargs)
        )
    )
end

function _default_prede_builder()
    return (fe, re, consts, model_funs, helpers) -> NamedTuple()
end

function _get_prede_builder_or_default(m::Model)
    m.de.prede === nothing && return _default_prede_builder()
    return get_prede_builder(m.de.prede)
end

function _require_accessors(m::Model)
    return !isempty(m.formulas.required_states) || !isempty(m.formulas.required_signals)
end

"""
    calculate_prede(m::Model, θ::ComponentArray, η::ComponentArray,
                    const_covariates_i::NamedTuple) -> NamedTuple

Evaluate the `@preDifferentialEquation` block for a single individual.

Returns a `NamedTuple` of time-constant derived quantities. If no `@preDifferentialEquation`
block was defined, returns `NamedTuple()`.

# Arguments
- `m::Model`: the compiled model.
- `θ::ComponentArray`: fixed-effects on the natural scale.
- `η::ComponentArray`: random effects.
- `const_covariates_i::NamedTuple`: constant-covariate values for one individual.
"""
function calculate_prede(
        m::Model,
        θ::ComponentArray,
        η::ComponentArray,
        const_covariates_i::NamedTuple,
        refree = nothing
    )
    builder = _get_prede_builder_or_default(m)
    model_funs = get_model_funs(m)
    helpers = get_helper_funs(m)
    pre = _prede_with_refree(builder(θ, η, const_covariates_i, model_funs, helpers), refree)
    return _prede_with_hoisted(m.formulas.hoist, pre, θ, η, const_covariates_i, model_funs, helpers)
end

# Precomputed RE-free model-function values (`_refree_values`, #406) ride along as
# `pre.__refree`, read by the formulas instead of calling the function.
_prede_with_refree(pre, ::Nothing) = pre
_prede_with_refree(pre, refree::NamedTuple) = merge(pre, (; __refree = refree))

# Row-invariant @formulas nodes ride along as `pre.__hoisted` (see `_formulas_hoistable`).
_prede_with_hoisted(::Nothing, pre, θ, η, cc, model_funs, helpers) = pre
@inline function _prede_with_hoisted(hoist, pre, θ, η, cc, model_funs, helpers)
    return merge(pre, (; __hoisted = hoist(θ, η, pre, cc, model_funs, helpers)))
end

"""
    calculate_initial_state(m::Model, θ::ComponentArray, η::ComponentArray,
                            const_covariates_i::NamedTuple; static=false) -> Vector

Evaluate the `@initialDE` block and return the initial ODE state vector. Vector-valued
states are concatenated in state order into this one flat vector (scalar `a`, then
`x[1]`, ..., `x[n]`, ...).

Requires both `@DifferentialEquation` and `@initialDE` blocks to be present.

# Arguments
- `m::Model`: the compiled model.
- `θ::ComponentArray`: fixed effects on the natural scale.
- `η::ComponentArray`: random effects.
- `const_covariates_i::NamedTuple`: constant-covariate values for one individual.

# Keyword Arguments
- `static::Bool = false`: if `true`, returns a `StaticArrays.SVector` (all-scalar
  states only; with vector states the flat `Vector` is returned).
"""
function calculate_initial_state(
        m::Model,
        θ::ComponentArray,
        η::ComponentArray,
        const_covariates_i::NamedTuple;
        static::Bool = false
    )
    m.de.de === nothing &&
        error("calculate_initial_state requires a @DifferentialEquation block.")
    m.de.initial_builder === nothing &&
        error("calculate_initial_state requires a @initialDE block.")
    pre = calculate_prede(m, θ, η, const_covariates_i)
    model_funs = get_model_funs(m)
    helpers = get_helper_funs(m)
    builder = static ?
        get_initialde_builder(m.de.initial, get_de_states(m.de.de); static = true) :
        m.de.initial_builder
    return first(_de_split_init(builder(θ, η, const_covariates_i, model_funs, helpers, pre)))
end

# ---------------------------------------------------------------------------
# State-layout probe: evaluates `@initialDE` once at the initial fixed effects and the
# random-effect means to learn which states are vectors and how long they are (state
# dimensions are structural, so one evaluation fixes the flat layout). Used where the
# layout is needed before any solve: dosing (CMT) mapping, closed-form eligibility and
# summaries. Returns `nothing` if the probe cannot be evaluated.
# ---------------------------------------------------------------------------
function _probe_random_effects(m::Model, θ::ComponentArray, const_cov::NamedTuple)
    names = get_re_names(m.random.random)
    isempty(names) && return ComponentArray(NamedTuple())
    dists = create_random_effect_distribution(m.random.random)(
        θ, const_cov, get_model_funs(m), get_helper_funs(m)
    )
    vals = map(Tuple(names)) do n
        d = getproperty(dists, n)
        v = try
            Distributions.mean(d)
        catch
            rand(Random.MersenneTwister(0), d)
        end
        v isa Number ? float(v) : collect(float.(v))
    end
    return ComponentArray(NamedTuple{Tuple(names)}(vals))
end

function _de_state_layout(m::Model, const_cov::NamedTuple = NamedTuple())
    (m.de.de === nothing || m.de.initial_builder === nothing) && return nothing
    # `invokelatest`: the model's generated functions may be newer than the caller's
    # world (a model defined via `eval` in a running function); one probe call per
    # DataModel, so the dynamic call costs nothing measurable.
    u0 = try
        Base.invokelatest(_probe_initial_state, m, const_cov)
    catch
        return nothing
    end
    return _de_layout_from_init(u0, get_de_states(m.de.de))
end

@once function _probe_initial_state(m::Model, const_cov::NamedTuple)
    θ = get_θ0_untransformed(m.fixed.fixed)
    η = _probe_random_effects(m, θ, const_cov)
    return _initial_state_with_pre(m, θ, η, const_cov, calculate_prede(m, θ, η, const_cov))
end

# State layout (or `nothing` for all-scalar states) at given (θ, η, covariates).
function _de_states_at(m::Model, θ, η, const_cov::NamedTuple)
    raw = _initial_state_with_pre(m, θ, η, const_cov, calculate_prede(m, θ, η, const_cov))
    return last(_de_split_init(raw))
end

# Internal pre-aware twin of `calculate_initial_state`: the estimation hot paths
# compute the preDE NamedTuple once per individual evaluation and reuse it for the
# initial state, the DE compile context, and every formula row, instead of
# re-deriving it inside each call. Returns the raw builder output: the flat initial
# vector, or an `_DEInitialState` (flat vector + state layout) with vector states —
# split it with `_de_split_init`.
function _initial_state_with_pre(
        m::Model,
        θ::ComponentArray,
        η::ComponentArray,
        const_covariates_i::NamedTuple,
        pre
    )
    m.de.de === nothing &&
        error("calculate_initial_state requires a @DifferentialEquation block.")
    m.de.initial_builder === nothing &&
        error("calculate_initial_state requires a @initialDE block.")
    return m.de.initial_builder(
        θ, η, const_covariates_i, get_model_funs(m), get_helper_funs(m), pre
    )
end

"""
    calculate_formulas_all(m::Model, θ, η, const_covariates_i, varying_covariates,
                           sol_accessors=NamedTuple()) -> NamedTuple

Evaluate all `@formulas` nodes (deterministic and observation) for a single time point
and return a `NamedTuple` mapping every defined name to its value.

# Arguments
- `m::Model`: the compiled model.
- `θ::ComponentArray`: fixed effects on the natural scale.
- `η::ComponentArray`: random effects.
- `const_covariates_i::NamedTuple`: constant-covariate values for one individual.
- `varying_covariates::NamedTuple`: row-specific covariate values (including time `t`).
- `sol_accessors::NamedTuple = NamedTuple()`: state/signal accessors from
  [`get_de_accessors_builder`](@ref). Required when formulas reference DE states or signals.
"""
function calculate_formulas_all(
        m::Model,
        θ::ComponentArray,
        η::ComponentArray,
        const_covariates_i::NamedTuple,
        varying_covariates::NamedTuple,
        sol_accessors::NamedTuple = NamedTuple()
    )
    _require_accessors(m) && isempty(keys(sol_accessors)) &&
        error("Formulas require DE accessors ($(m.formulas.required_states), $(m.formulas.required_signals)). Pass sol_accessors from get_de_accessors_builder.")
    model_funs = get_model_funs(m)
    helpers = get_helper_funs(m)
    _rec_check(helpers, varying_covariates)
    pre = calculate_prede(m, θ, η, const_covariates_i)
    ctx = (;
        fixed_effects = θ, random_effects = η, prede = pre,
        helpers = helpers, model_funs = model_funs,
    )
    return m.formulas.all(ctx, sol_accessors, const_covariates_i, varying_covariates)
end

"""
    calculate_formulas_obs(m::Model, θ, η, const_covariates_i, varying_covariates,
                           sol_accessors=NamedTuple()) -> NamedTuple

Evaluate only the observation nodes (`y ~ dist`) of `@formulas` and return a
`NamedTuple` mapping each outcome name to its distribution.

Arguments are the same as [`calculate_formulas_all`](@ref).
"""
function calculate_formulas_obs(
        m::Model,
        θ::ComponentArray,
        η::ComponentArray,
        const_covariates_i::NamedTuple,
        varying_covariates::NamedTuple,
        sol_accessors::NamedTuple = NamedTuple()
    )
    _require_accessors(m) && isempty(keys(sol_accessors)) &&
        error("Formulas require DE accessors ($(m.formulas.required_states), $(m.formulas.required_signals)). Pass sol_accessors from get_de_accessors_builder.")
    model_funs = get_model_funs(m)
    helpers = get_helper_funs(m)
    _rec_check(helpers, varying_covariates)
    pre = calculate_prede(m, θ, η, const_covariates_i)
    ctx = (;
        fixed_effects = θ, random_effects = η, prede = pre,
        helpers = helpers, model_funs = model_funs,
    )
    return m.formulas.obs(ctx, sol_accessors, const_covariates_i, varying_covariates)
end

"""
    @Model begin
        @helpers begin ... end           # optional
        @fixedEffects begin ... end      # optional if @randomEffects present
        @covariates begin ... end        # optional
        @randomEffects begin ... end     # optional if @fixedEffects present
        @preDifferentialEquation begin ... end  # optional
        @DifferentialEquation begin ... end     # optional; requires @initialDE
        @initialDE begin ... end                # optional; requires @DifferentialEquation
        @formulas begin ... end          # required
    end

Compose all model blocks into a [`Model`](@ref) struct.

Each block is optional except `@formulas`. At least one of `@fixedEffects` or
`@randomEffects` must be non-empty. `@DifferentialEquation` and `@initialDE` must
appear together.

After assembling the blocks, `@Model`:
1. Calls [`finalize_covariates`](@ref) to resolve `constant_on` defaults.
2. Validates that DE covariates are used correctly
   (no varying covariates, dynamic covariates must be called as `w(t)`).
3. Compiles formula builder functions and validates state/signal usage.
4. Returns a fully constructed `Model` ready for use with [`DataModel`](@ref).
"""
macro Model(block)
    RuntimeGeneratedFunctions.init(__module__)
    _model_validate_blocks(block)

    helpers_expr = _model_find_block(block, :helpers)
    fixed_expr = _model_find_block(block, :fixedEffects)
    cov_expr = _model_find_block(block, :covariates)
    random_expr = _model_find_block(block, :randomEffects)
    prede_expr = _model_find_block(block, :preDifferentialEquation)
    de_expr = _model_find_block(block, :DifferentialEquation)
    initial_expr = _model_find_block(block, :initialDE)
    formulas_expr = _model_find_block(block, :formulas)

    formulas_expr === nothing && error("@Model requires a @formulas block.")
    _use_stored_code(
        (helpers_expr, fixed_expr, cov_expr, random_expr, prede_expr, de_expr, initial_expr, formulas_expr)
    )

    de_expr !== nothing && initial_expr === nothing &&
        error("@Model requires an @initialDE block when @DifferentialEquation is provided.")
    initial_expr !== nothing && de_expr === nothing &&
        error("@Model has @initialDE but no @DifferentialEquation. Add a DE block or remove @initialDE.")

    helpers_block = helpers_expr === nothing ? :(NamedTuple()) : helpers_expr
    fixed_block = fixed_expr === nothing ? :(@fixedEffects begin end) : fixed_expr
    cov_block = cov_expr === nothing ? :(@covariates begin end) : cov_expr
    random_block = random_expr === nothing ? :(@randomEffects begin end) : random_expr
    prede_block = prede_expr === nothing ? :(nothing) : prede_expr
    de_block = de_expr === nothing ? :(nothing) : de_expr
    initial_block = initial_expr === nothing ? :(nothing) : initial_expr
    helper_clash = _model_colliding_helpers(helpers_expr)
    # The blocks read these names from the model. A fallback to a same-named global of the
    # calling module would tie the type of the model to that module.
    declared = Set{Any}(
        _block_line_key(ln) for ex in (fixed_expr, cov_expr, random_expr, prede_expr)
            if ex !== nothing for ln in _block_body(ex).args
    )
    funs = _model_function_names!(Set{Any}(), fixed_expr)
    # a covariate only if an equation calls it with `t`, so that `max(x, 0.0)` stays the function of Base
    timed = _de_collect_time_calls(de_expr, Set{Symbol}())
    de_funs = union(funs, intersect(_model_function_names!(Set{Any}(), cov_expr), timed))
    random_block, prede_block, de_block, initial_block =
        map((random_block, prede_block, de_block, initial_block), (funs, funs, de_funs, funs)) do blk, called
        blk = _model_rename_helper_calls(blk, helper_clash)
        blk isa Expr && blk.head == :macrocall ? Expr(:macrocall, blk.args..., declared, called) : blk
    end

    helpers_var = gensym(:helpers)
    fixed_var = gensym(:fixed)
    covariates_var = gensym(:covariates)
    random_var = gensym(:random)
    prede_var = gensym(:prede)
    de_var = gensym(:de)
    initial_var = gensym(:initial)
    formulas_var = gensym(:formulas)
    fixed_bundle_var = gensym(:fixed_bundle)
    random_bundle_var = gensym(:random_bundle)
    cov_bundle_var = gensym(:cov_bundle)
    helpers_bundle_var = gensym(:helpers_bundle)
    solver_config_var = gensym(:solver_config)
    initial_builder_var = gensym(:initial_builder)
    de_bundle_var = gensym(:de_bundle)
    fixed_names_var = gensym(:fixed_names)
    collect_fixed_names_var = gensym(:collect_fixed_names)
    random_names_var = gensym(:random_names)
    prede_names_var = gensym(:prede_names)
    const_cov_names_var = gensym(:const_cov_names)
    varying_cov_names_var = gensym(:varying_cov_names)
    helper_names_var = gensym(:helper_names)
    model_fun_names_var = gensym(:model_fun_names)
    state_names_var = gensym(:state_names)
    signal_names_var = gensym(:signal_names)
    form_all_var = gensym(:form_all)
    form_obs_var = gensym(:form_obs)
    req_states_var = gensym(:req_states)
    req_signals_var = gensym(:req_signals)
    hoist_var = gensym(:hoist)
    hoisted_names_var = gensym(:hoisted_names)
    rowbatch_var = gensym(:rowbatch)
    row_inputs_var = gensym(:row_inputs)
    formulas_bundle_var = gensym(:formulas_bundle)
    source_var = gensym(:source)

    # `let`: the variables of the block macros would otherwise be globals of the calling module,
    # and models built in parallel tasks would overwrite each other's blocks.
    model_expr = quote
        local $(helpers_var) = $(esc(helpers_block))
        local $(fixed_var) = $(esc(fixed_block))
        local $(covariates_var) = $(esc(cov_block))
        local $(random_var) = $(esc(random_block))
        $(covariates_var) = finalize_covariates($(covariates_var), $(random_var))
        local $(prede_var) = $(esc(prede_block))
        local $(de_var) = $(esc(de_block))
        local $(initial_var) = $(esc(initial_block))
        local $(formulas_var) = $(esc(formulas_expr))

        local $(fixed_bundle_var) = FixedBundle(
            $(fixed_var), get_transform($(fixed_var)), get_inverse_transform($(fixed_var))
        )
        local $(random_bundle_var) = RandomBundle($(random_var))
        local $(cov_bundle_var) = CovariatesBundle($(covariates_var))
        local $(helpers_bundle_var) = HelpersBundle($(helpers_var))

        if isempty(get_names($(fixed_var))) && isempty(get_re_names($(random_var)))
            error("@Model requires at least one fixed effect or random effect. Add a @fixedEffects or @randomEffects block with parameters.")
        end

        local $(solver_config_var) = ODESolverConfig()
        local $(initial_builder_var) = $(de_var) === nothing ? nothing :
            get_initialde_builder(
                $(initial_var), get_de_states($(de_var))
            )
        local $(de_bundle_var) = DEBundle(
            $(de_var), $(initial_var), $(prede_var),
            $(solver_config_var), $(initial_builder_var)
        )
        _validate_de_covariate_usage($(de_var), $(covariates_var))

        local $(fixed_names_var) = get_names($(fixed_var))
        local $(collect_fixed_names_var) = get_collect_names($(fixed_var))
        local $(random_names_var) = get_re_names($(random_var))
        local $(prede_names_var) = $(prede_var) === nothing ? Symbol[] :
            get_prede_names($(prede_var))
        local $(const_cov_names_var) = $(covariates_var).constants
        local $(varying_cov_names_var) = $(covariates_var).varying
        local $(helper_names_var) = Symbol[collect(keys($(helpers_var)))...]
        local $(model_fun_names_var) = Symbol[collect(keys(get_model_funs($(fixed_var))))...]
        local $(state_names_var) = $(de_var) === nothing ? Symbol[] :
            get_de_states($(de_var))
        local $(signal_names_var) = $(de_var) === nothing ? Symbol[] :
            get_de_signals($(de_var))

        _validate_helper_symbols(
            $(QuoteNode(helpers_expr === nothing ? nothing : helpers_expr.args[end])),
            $(helper_names_var), $(__module__)
        )
        _validate_initialde_symbols(
            $(initial_var);
            fixed_names = $(fixed_names_var),
            re_names = $(random_names_var),
            prede_names = $(prede_names_var),
            const_cov_names = $(const_cov_names_var),
            helper_names = $(helper_names_var),
            model_fun_names = $(model_fun_names_var),
            state_names = $(state_names_var)
        )
        _validate_prede_state_refs(
            $(prede_var);
            fixed_names = $(fixed_names_var),
            re_names = $(random_names_var),
            const_cov_names = $(const_cov_names_var),
            state_names = $(state_names_var)
        )
        _validate_model_symbols(
            $(formulas_var), $(random_var), $(covariates_var), $(fixed_var);
            fixed_names = $(fixed_names_var),
            re_names = $(random_names_var),
            prede_names = $(prede_names_var),
            const_cov_names = $(const_cov_names_var),
            varying_cov_names = $(varying_cov_names_var),
            helper_names = $(helper_names_var),
            model_fun_names = $(model_fun_names_var),
            state_names = $(state_names_var),
            signal_names = $(signal_names_var),
            context_module = $(__module__),
            de = $(de_var), prede = $(prede_var), initial = $(initial_var)
        )
        _validate_de_symbols(
            $(de_var);
            fixed_names = $(fixed_names_var),
            re_names = $(random_names_var),
            prede_names = $(prede_names_var),
            const_cov_names = $(const_cov_names_var),
            dynamic_cov_names = $(covariates_var).dynamic,
            helper_names = $(helper_names_var),
            model_fun_names = $(model_fun_names_var),
            context_module = $(__module__)
        )
        _warn_switch_parameters(
            $(de_var), $(prede_var), $(QuoteNode(helpers_expr === nothing ? nothing : helpers_expr.args[end])),
            vcat($(fixed_names_var), $(random_names_var))
        )
        _validate_crossings(
            $(formulas_var);
            state_names = $(state_names_var),
            fixed_names = $(fixed_names_var),
            prede_names = $(prede_names_var)
        )

        local (
            $(form_all_var), $(form_obs_var), $(req_states_var),
            $(req_signals_var), $(hoist_var), $(hoisted_names_var), $(rowbatch_var), $(row_inputs_var),
        ) = get_formulas_builders(
            $(formulas_var);
            fixed_names = $(fixed_names_var),
            collect_fixed_names = $(collect_fixed_names_var),
            random_names = $(random_names_var),
            prede_names = $(prede_names_var),
            const_cov_names = $(const_cov_names_var),
            varying_cov_names = $(varying_cov_names_var),
            dynamic_cov_names = $(covariates_var).dynamic,
            helper_names = $(helper_names_var),
            model_fun_names = $(model_fun_names_var),
            state_names = $(state_names_var),
            signal_names = $(signal_names_var),
            context_module = $(__module__),
            vector_names = Symbol[n for n in $(fixed_names_var) if !(getproperty(get_θ0_untransformed($(fixed_var)), n) isa Number)]
        )

        local $(formulas_bundle_var) = FormulasBundle(
            $(formulas_var), $(form_all_var), $(form_obs_var),
            $(req_states_var), $(req_signals_var), $(hoist_var), $(hoisted_names_var),
            $(rowbatch_var), $(row_inputs_var)
        )
        local $(source_var) = (
            helpers = $(QuoteNode(helpers_expr)),
            fixed = $(QuoteNode(fixed_expr)),
            covariates = $(QuoteNode(cov_expr)),
            random = $(QuoteNode(random_expr)),
            prede = $(QuoteNode(prede_expr)),
            de = $(QuoteNode(de_expr)),
            initial = $(QuoteNode(initial_expr)),
            formulas = $(QuoteNode(formulas_expr)),
        )
        Model(
            $(fixed_bundle_var), $(random_bundle_var), $(cov_bundle_var), $(de_bundle_var),
            $(helpers_bundle_var), $(formulas_bundle_var), $(source_var)
        )
    end
    return Expr(:let, Expr(:block), model_expr)
end

# ---------------------------------------------------------------------------
# Model extension: `@Model base begin ... end`
# ---------------------------------------------------------------------------

# Ordered sub-block keys (must match the order @Model expects) and their macro heads.
const _MODEL_BLOCK_ORDER = (
    :helpers, :fixed, :covariates, :random, :prede, :de, :initial, :formulas,
)
const _MODEL_BLOCK_HEADS = (
    helpers = :helpers,
    fixed = :fixedEffects,
    covariates = :covariates,
    random = :randomEffects,
    prede = :preDifferentialEquation,
    de = :DifferentialEquation,
    initial = :initialDE,
    formulas = :formulas,
)

# Body (inner begin...end block) of a `@head begin ... end` macrocall expression.
function _block_body(macrocall::Expr)
    body = macrocall.args[end]
    (body isa Expr && body.head == :block) ||
        error("Malformed @Model sub-block; expected a begin ... end body.")
    return body
end

# Merge key for a block line. Returns `nothing` for unkeyed lines (kept positionally).
function _block_line_key(ln)
    ln isa Expr || return nothing
    if ln.head == :(=)
        return _lhs_key(ln.args[1])
    elseif ln.head == :function   # long-form helper, keyed like `g(x) = ...`
        sig = ln.args[1]
        while sig isa Expr && sig.head in (:where, :(::)) && length(sig.args) == 2
            sig = sig.args[1]
        end
        return _lhs_key(sig)
    elseif ln.head == :call && length(ln.args) == 3 && ln.args[1] === :~
        return _lhs_key(ln.args[2])
    end
    return nothing
end

function _lhs_key(lhs)
    lhs isa Symbol && return lhs
    # element of a vector state, `x[k]` in `D(x[k]) ~ ...`
    lhs isa Expr && lhs.head == :ref && return Tuple(lhs.args)
    if lhs isa Expr && lhs.head == :call && !isempty(lhs.args)
        f = lhs.args[1]
        # D(x1) ~ ...  -> state x1 ; signal s(t) = ... -> :s
        if f === :D && length(lhs.args) >= 2
            inner = lhs.args[2]
            return (:D, inner isa Symbol ? inner : _lhs_key(inner))
        end
        return f isa Symbol ? f : nothing
    end
    return nothing
end

# A line `name = nothing` removes `name` from the merged block. The literal `nothing`
# on a right-hand side parses to the Symbol `:nothing` (not the value `nothing`).
function _is_removal(ln)
    ln isa Expr || return false
    rhs = ln.head == :(=) && length(ln.args) == 2 ? ln.args[2] :
        ln.head == :call && length(ln.args) == 3 && ln.args[1] === :~ ? ln.args[3] : missing
    return rhs === :nothing || rhs === nothing
end

# `x` also names the equation `D(x) ~ ...` and the elements `x[k]` of a vector state.
function _removes(k, q)
    name = q isa Tuple && q[1] === :D ? q[2] : q
    return name === k || (name isa Tuple && name[1] === k)
end

_removal_error(ln, head) = error("`$(ln)` in @$(head) removes nothing: the base model has no entry of this name.")

# Rebuild a `@head begin body end` macrocall from a body block.
function _wrap_block(head::Symbol, body::Expr)
    return Expr(:macrocall, Symbol("@", head), LineNumberNode(0, Symbol("@", head)), body)
end

# Drop removal sentinels from a freshly-introduced block (no base to merge against).
function _strip_removals(macrocall::Expr, head::Symbol)
    body = Expr(:block)
    for ln in _block_body(macrocall).args
        ln isa LineNumberNode && continue
        _is_removal(ln) && _removal_error(ln, head)
        push!(body.args, ln)
    end
    return _wrap_block(head, body)
end

# Merge a base block with an override block by left-hand-side name, preserving order.
function _merge_model_block(base_blk, new_blk, head::Symbol)
    new_blk === nothing && return base_blk
    base_blk === nothing && return _strip_removals(new_blk, head)

    entries = Tuple{Any, Any}[]      # (key, line); line === nothing marks a removal
    index = Dict{Any, Int}()
    pos = Ref(0)

    function upsert!(ln)
        k = _block_line_key(ln)
        k === nothing && (k = (:__pos__, pos[] += 1))   # unkeyed: stable, never replaced
        return if haskey(index, k)
            entries[index[k]] = (k, ln)
        else
            push!(entries, (k, ln))
            index[k] = length(entries)
        end
    end

    for ln in _block_body(base_blk).args
        ln isa LineNumberNode && continue
        upsert!(ln)
    end
    base_keys = Set(keys(index))
    new_order = Dict{Any, Int}()     # override position of each line the override sets
    for ln in _block_body(new_blk).args
        ln isa LineNumberNode && continue
        if _is_removal(ln)
            k = _block_line_key(ln)
            ks = haskey(index, k) ? Any[k] : Any[q for q in keys(index) if _removes(k, q)]
            isempty(ks) && _removal_error(ln, head)
            foreach(q -> entries[index[q]] = (q, nothing), ks)
            continue
        end
        upsert!(ln)
        k = _block_line_key(ln)
        k === nothing || (new_order[k] = length(new_order) + 1)
    end
    head in (:formulas, :preDifferentialEquation) &&
        _place_new_dependencies!(entries, base_keys, new_order)

    body = Expr(:block)
    for (_, ln) in entries
        ln === nothing && continue
        push!(body.args, ln)
    end
    return _wrap_block(head, body)
end

# A replaced node keeps its base slot and a new node is appended, so `s = 3a; mu = s + 1`
# overriding `mu` would put `mu` before `s`. Move each new node in front of the earliest
# override node (written after it) that references it, so the override order is kept.
function _place_new_dependencies!(entries, base_keys, new_order)
    new_keys = sort([k for k in keys(new_order) if !(k in base_keys)]; by = k -> -new_order[k])
    for k in new_keys
        k isa Symbol || continue
        pos = findfirst(e -> e[1] == k, entries)
        target = findfirst(entries) do (ek, ln)
            ln isa Expr && ln.head == :(=) && get(new_order, ek, 0) > new_order[k] &&
                k in _nl_collect_free_syms!(Set{Symbol}(), ln.args[2])
        end
        (pos === nothing || target === nothing || target > pos) && continue
        insert!(entries, target, popat!(entries, pos))
    end
    return entries
end

# Runtime worker for `@Model base begin ... end`.
function _extend_model(base, new_src::NamedTuple, mod::Module)
    base isa Model ||
        error("@Model base begin ... end: `base` must be a Model built by @Model, got $(typeof(base)).")
    base_src = get_source(base)
    base_src === nothing &&
        error("@Model base begin ... end: `base` carries no stored source. Only models built by @Model can be extended.")

    combined = Expr(:block)
    for key in _MODEL_BLOCK_ORDER
        head = getfield(_MODEL_BLOCK_HEADS, key)
        merged = _merge_model_block(getfield(base_src, key), getfield(new_src, key), head)
        merged === nothing || push!(combined.args, merged)
    end
    full = Expr(:macrocall, Symbol("@Model"), LineNumberNode(0, Symbol("@Model")), combined)
    return set_solver_config(Core.eval(mod, full), get_solver_config(base))
end

"""
    @Model base begin ... end

Extension form of [`@Model`](@ref): build a new model from an existing `base` model,
overriding only the sub-blocks supplied in the `begin ... end` body. Sub-blocks not
mentioned are inherited verbatim from `base`, as is its solver configuration
([`set_solver_config`](@ref)).

Within an overridden block, entries are merged **by name** (the left-hand side of each
declaration):

- an entry whose name matches one in the base block **replaces** it (in place),
- a new name is **appended**; in `@formulas` and `@preDifferentialEquation` blocks it is
  instead placed just before the first replacing `=` entry written after it in the override
  that uses it, if there is one, and
- assigning a name to `nothing` (e.g. `sigma_k = nothing`) **removes** it.

The merged model is rebuilt through the full single-argument `@Model` pipeline, so all
normal validation applies. `base` must be a model produced by `@Model` (its block sources
are stored and retrieved via [`get_source`](@ref)).

!!! note "Self-contained blocks"
    Inherited and overriding blocks are re-evaluated in the module where the extension
    call occurs. Any variable they reference (e.g. a `Chain`, a `knots` vector) must be a
    global in that module — locals captured at the base model's original call site are not
    available.

# Example
```julia
model_flow = @Model model_gauss begin
    @fixedEffects begin
        sigma_k = nothing                                   # drop the Gaussian scale
        psi = NPFParameter(1, 4; seed = 42, calculate_se = false)
    end
    @randomEffects begin
        eta_k = RandomEffect(NormalizingPlanarFlow(psi); column = :fishid)
    end
    @formulas begin
        length ~ Normal(
            exp(log(L_inf_pop) + eta_L) *
                (1 - exp(-exp(log(k_pop) + eta_k[1]) * age)),
            sigma_y)
    end
end
```
"""
macro Model(base, block)
    (block isa Expr && block.head == :block) ||
        error("@Model base begin ... end expects a begin ... end block as the second argument.")
    _model_validate_blocks(block)
    new_src = (
        helpers = _model_find_block(block, :helpers),
        fixed = _model_find_block(block, :fixedEffects),
        covariates = _model_find_block(block, :covariates),
        random = _model_find_block(block, :randomEffects),
        prede = _model_find_block(block, :preDifferentialEquation),
        de = _model_find_block(block, :DifferentialEquation),
        initial = _model_find_block(block, :initialDE),
        formulas = _model_find_block(block, :formulas),
    )
    return :(_extend_model($(esc(base)), $(QuoteNode(new_src)), $(QuoteNode(__module__))))
end
