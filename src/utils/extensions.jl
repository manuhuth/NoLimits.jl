# Optional dependencies. Features that pull in heavy or rarely-needed packages live in
# package extensions, so a plain `using NoLimits` does not pay for them. Each such feature
# calls `_require_ext` at its public entry point, which turns "the extension is not loaded"
# into one actionable sentence instead of a MethodError from somewhere inside the call.

"""
    _require_ext(ext::Symbol, pkgs, what::AbstractString; mod::Module = NoLimits)

Return `nothing` when the `ext` extension of `mod` is loaded; otherwise throw an error naming
the package(s) the user has to add and load. `pkgs` is a `Symbol` or a tuple of `Symbol`s.
"""
@noinline function _require_ext(ext::Symbol, pkgs, what::AbstractString; mod::Module = @__MODULE__)
    Base.get_extension(mod, ext) === nothing || return nothing
    names = pkgs isa Symbol ? (pkgs,) : pkgs
    adds = join(("\"$(p)\"" for p in names), ", ")
    uses = join(names, ", ")
    plural = length(names) == 1 ? "an optional dependency" : "optional dependencies"
    error(
        """
        $what requires $(join(string.(names) .* ".jl", ", ", " and ")), \
        which NoLimits declares as $plural and therefore does not install or load for you.

            using Pkg; Pkg.add([$adds])
            using $uses

        Load $(length(names) == 1 ? "it" : "them") alongside NoLimits and retry."""
    )
end

# Code around the hot loops takes longer to compile for a new model than to run. `@once` marks a method
# that Julia interprets (code that runs once per fit), `@light` one that it compiles without
# optimization (loops, and code that runs in some iterations). Not for functions that create functions
# for a solver or an optimizer: these would be slow as well. The exception is
# `_fit_laplace_family`, which saves more compile time than its functions for the outer optimizer lose. The end of NoLimits.jl defines the methods.
const _ONCE_METHODS = Pair{Symbol, Expr}[]
const _LIGHT_METHODS = Pair{Symbol, Expr}[]
macro once(ex)
    return _define_later!(_ONCE_METHODS, __module__, ex)
end
macro light(ex)
    return _define_later!(_LIGHT_METHODS, __module__, ex)
end
function _define_later!(methods, mod, ex)
    Base.invokelatest(isdefined, mod, :_Light) && return esc(ex)   # a change while NoLimits is loaded (Revise)
    f = ex
    while f isa Expr
        f = f.args[1]
    end
    push!(methods, f => ex)
    return Base.invokelatest(isdefined, mod, f) ? esc(f) : Expr(:function, esc(f))
end

# `true` while Enzyme differentiates the caller. NoLimitsEnzymeCoreExt adds the `::Nothing`
# method (`EnzymeCore.within_autodiff()`); without it the answer is always `false`.
_nl_within_enzyme(::Any) = false

# The function `f` of a rare branch, hidden from inference so that it is compiled only when it
# runs. Not within Enzyme, whose type analysis fails on calls that are not inferred.
@inline _rare(f) = _nl_within_enzyme(nothing) ? f : Base.inferencebarrier(f)

# `true` only in Enzyme reverse mode, where a rule in NoLimitsEnzymeCoreExt replaces
# `_nl_reverse_probe`. The `Ref` load keeps the probe from being constant-folded; outside
# Enzyme the first test is a compile-time `false`.
const _ENZYME_REVERSE = Ref(false)
@noinline _nl_reverse_probe() = _ENZYME_REVERSE[]
@inline _nl_enzyme_reverse() = _nl_within_enzyme(nothing) && _nl_reverse_probe()
