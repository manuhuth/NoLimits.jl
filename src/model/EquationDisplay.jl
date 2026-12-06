export get_equation_lines
export show_equations

# LaTeX rendering, implemented in NoLimitsLatexifyExt. `latex = false` needs neither.
function _eq_latexraw end
function _eq_latexify end

@inline _eq_clean_expr(ex::Expr) = Base.remove_linenums!(deepcopy(ex))

@inline _eq_is_tilde(ex::Expr) = ex.head == :call && length(ex.args) == 3 && ex.args[1] == :~

@inline function _eq_assignment_expr(ex::Expr)
    if _eq_is_tilde(ex) && _eq_derivative_state(ex.args[2]) !== nothing
        return Expr(:(=), ex.args[2], ex.args[3])
    end
    # short function definition `s(t) = body` carries its body as a one-statement block
    if ex.head == :(=) && length(ex.args) == 2 && ex.args[2] isa Expr &&
            ex.args[2].head == :block && length(ex.args[2].args) == 1
        return Expr(:(=), ex.args[1], ex.args[2].args[1])
    end
    return ex
end

# `x(t)[k]` -> `x_k(t)`; Latexify would wrap the call in `\mathrm`.
_eq_state_ref_to_call(x) = x
function _eq_state_ref_to_call(ex::Expr)
    args = Any[_eq_state_ref_to_call(a) for a in ex.args]
    if ex.head == :ref && length(args) == 2 && args[2] isa Integer &&
            args[1] isa Expr && args[1].head == :call && args[1].args[1] isa Symbol
        c = args[1]
        return Expr(:call, Symbol(c.args[1], "_", args[2]), c.args[2:end]...)
    end
    return Expr(ex.head, args...)
end

@inline function _eq_derivative_state(lhs)
    if lhs isa Expr && lhs.head == :call && length(lhs.args) == 2 && lhs.args[1] == :D
        st = lhs.args[2]
        st isa Symbol && return st
        # element-wise derivative of a vector state: D(x[k])
        st isa Expr && st.head == :ref && length(st.args) == 2 && st.args[1] isa Symbol &&
            return st
    end
    return nothing
end

# Plain / LaTeX derivative heads: `ẋ` for `x`, `ẋ[k]` for the element `x[k]`.
_eq_dot_plain(st::Symbol) = string(st, "̇")
_eq_dot_plain(st::Expr) = string(st.args[1], "̇[", st.args[2], "]")
_eq_dot_latex(st::Symbol) = "\\dot{" * _eq_show_latex_piece(st) * "}"
_eq_dot_latex(st::Expr) = "\\dot{" * _eq_show_latex_piece(st.args[1]) * "}_{" *
    string(st.args[2]) * "}"

@inline function _eq_show_plain_piece(x)
    io = IOBuffer()
    if x isa Expr
        Base.show_unquoted(io, x)
    else
        show(io, x)
    end
    return String(take!(io))
end

@inline function _eq_show_latex_piece(x)
    try
        return String(_eq_latexraw(x))
    catch
        return _eq_show_plain_piece(x)
    end
end

@inline function _eq_collect_vector_component_pairs!(
        pairs::Vector{Tuple{String, String}},
        x
    )
    if x isa Expr
        if x.head == :ref && length(x.args) == 2
            base = x.args[1]
            idx = x.args[2]
            if idx isa Integer
                push!(pairs, (_eq_show_latex_piece(base), string(idx)))
            end
        end
        for a in x.args
            _eq_collect_vector_component_pairs!(pairs, a)
        end
    end
    return pairs
end

@inline function _eq_regex_escape(s::String)
    return replace(s, r"([\\.^$|?*+(){}\[\]])" => s"\\\1")
end

function _eq_apply_vector_component_notation(line::String, ex::Expr)
    pairs = Tuple{String, String}[]
    _eq_collect_vector_component_pairs!(pairs, ex)
    isempty(pairs) && return line

    seen = Set{Tuple{String, String}}()
    out = line
    for pair in pairs
        pair in seen && continue
        push!(seen, pair)
        base_tex, idx_tex = pair
        base_pat = _eq_regex_escape(base_tex)
        idx_pat = _eq_regex_escape(idx_tex)
        pat = Regex(
            raw"(?<![A-Za-z0-9\\])" * base_pat * raw"\\left\(\s*" * idx_pat *
                raw"\s*\\right\)"
        )
        repl = base_tex * raw"^{\left(" * idx_tex * raw"\right)}"
        out = replace(out, pat => repl)
    end
    return out
end

function _eq_plain_string(ex::Expr)
    ex_clean = _eq_assignment_expr(_eq_clean_expr(ex))
    if ex_clean.head == :(=)
        lhs = ex_clean.args[1]
        rhs = ex_clean.args[2]
        st = _eq_derivative_state(lhs)
        if st !== nothing
            return string(_eq_dot_plain(st), "(t) = ", _eq_show_plain_piece(rhs))
        end
    end
    return _eq_show_plain_piece(ex_clean)
end

# LaTeX for a derivative-state assignment `D(x) ~ rhs` -> `\dot{x}(t) = rhs`, or
# `nothing` when `ex_clean` is not such an assignment.
function _eq_derivative_latex_line(ex_clean::Expr)
    ex_clean.head == :(=) || return nothing
    lhs = ex_clean.args[1]
    rhs = ex_clean.args[2]
    st = _eq_derivative_state(lhs)
    st === nothing && return nothing
    rhs_tex = _eq_show_latex_piece(rhs)
    line = _eq_dot_latex(st) * "(t) = " * rhs_tex
    return _eq_apply_vector_component_notation(line, ex_clean)
end

function _eq_latex_string(ex::Expr)
    ex_clean = _eq_state_ref_to_call(_eq_assignment_expr(_eq_clean_expr(ex)))
    dl = _eq_derivative_latex_line(ex_clean)
    dl === nothing || return dl
    try
        line = String(_eq_latexify(ex_clean))
        return _eq_apply_vector_component_notation(line, ex_clean)
    catch
        return _eq_plain_string(ex_clean)
    end
end

function _eq_latex_line(ex::Expr)
    ex_clean = _eq_state_ref_to_call(_eq_assignment_expr(_eq_clean_expr(ex)))
    dl = _eq_derivative_latex_line(ex_clean)
    dl === nothing || return dl
    if _eq_is_tilde(ex_clean)
        lhs = _eq_show_latex_piece(ex_clean.args[2])
        rhs = _eq_show_latex_piece(ex_clean.args[3])
        return _eq_apply_vector_component_notation(lhs * " &\\sim " * rhs, ex_clean)
    end
    try
        line = String(_eq_latexraw(ex_clean))
        return _eq_apply_vector_component_notation(line, ex_clean)
    catch
        s = _eq_latex_string(ex_clean)
        return strip(s, ['$', ' '])
    end
end

function _eq_align_at_equals(line::String)
    (occursin("&=", line) || occursin("&\\sim", line)) && return line
    i = findfirst(==('='), line)
    i === nothing && return line
    left = rstrip(line[1:prevind(line, i)])
    right = lstrip(line[nextind(line, i):end])
    return left * " &= " * right
end

function _eq_latex_block(lines::Vector{Expr}; numbered::Bool = false)
    tex_lines = String[]
    for (i, ex) in enumerate(lines)
        line = _eq_align_at_equals(_eq_latex_line(ex))
        if numbered
            line = "\\text{$(i). } " * line
        end
        push!(tex_lines, line)
    end
    body = join(tex_lines, " \\\\\n")
    return _eq_latexraw(
        "\$\\begin{aligned}\n" * body * "\n\\end{aligned}\$"; parse = false
    )
end

function get_equation_lines(m::Model)
    lines = Expr[]

    if m.de.prede !== nothing
        append!(lines, _unmark_helper_calls.(get_prede_lines(m.de.prede)))
    end

    if m.de.de !== nothing
        append!(lines, _unmark_helper_calls.(get_de_lines(m.de.de)))
    end

    f = m.formulas.formulas
    f_lines = get_formulas_lines(f)
    if !isempty(f_lines)
        append!(lines, f_lines)
    else
        ir = get_formulas_ir(f)
        for i in eachindex(ir.det_names)
            push!(lines, Expr(:(=), ir.det_names[i], ir.det_exprs[i]))
        end
        for i in eachindex(ir.obs_names)
            push!(lines, Expr(:call, :~, ir.obs_names[i], ir.obs_exprs[i]))
        end
    end

    return [_eq_clean_expr(ex) for ex in lines]
end

_resolve_latex(latex::Bool) = latex
_resolve_latex(::Nothing) = Base.get_extension(@__MODULE__, :NoLimitsLatexifyExt) !== nothing

"""
    show_equations([io::IO], m::Model; latex::Union{Nothing, Bool} = nothing, numbered::Bool = false)

Display a model's preDE assignments, differential equations, and formula nodes.
With `latex = true`, both forms render a LaTeX block and require Latexify to be loaded.
With `latex = false`, both forms render plain text. The default `latex = nothing`
uses LaTeX when Latexify is loaded and plain text otherwise.
Set `numbered = true` to number the equations.
"""
function show_equations(
        io::IO, m::Model; latex::Union{Nothing, Bool} = nothing, numbered::Bool = false
    )
    latex = _resolve_latex(latex)
    latex &&
        _require_ext(:NoLimitsLatexifyExt, :Latexify, "show_equations(...; latex = true)")
    lines = get_equation_lines(m)
    isempty(lines) && return nothing
    if latex
        print(io, _eq_latex_block(lines; numbered = numbered))
        return nothing
    end

    for (i, ex) in enumerate(lines)
        line = _eq_plain_string(ex)
        if numbered
            print(io, i, ". ", line)
        else
            print(io, line)
        end
        i < length(lines) && print(io, '\n')
    end
    return nothing
end

function show_equations(
        m::Model; latex::Union{Nothing, Bool} = nothing, numbered::Bool = false
    )
    latex = _resolve_latex(latex)
    latex &&
        _require_ext(:NoLimitsLatexifyExt, :Latexify, "show_equations(...; latex = true)")
    lines = get_equation_lines(m)
    isempty(lines) && return nothing

    if !latex
        return sprint(io -> show_equations(io, m; latex = false, numbered = numbered))
    end

    block = _eq_latex_block(lines; numbered = numbered)
    return block
end
