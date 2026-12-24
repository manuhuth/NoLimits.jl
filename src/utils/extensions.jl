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
