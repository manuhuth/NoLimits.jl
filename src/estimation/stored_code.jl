export store_compiled

import PrecompileTools
using Serialization: serialize, deserialize

# Compiled code of one model and one fitting method, kept on disk for later sessions.
# `store_compiled` writes a small package that builds the model and runs the fit while Julia
# precompiles it; `@Model` loads this package when it meets the same model again. The name only
# decides which package is loaded. Whether its code is used is decided by Julia: `isprecompiled`
# compares the build of NoLimits and of all other packages, the version of Julia and the
# processor, and calls find stored code by the types of the model. Outdated or unsuitable code
# therefore costs time, but never changes a result.

_stored_root() = joinpath(first(DEPOT_PATH), "nolimits_code")
_stored_uuid(text) = Base.uuid5(Base.PkgId(@__MODULE__).uuid, text)
_stored_hash(text) = first(replace(string(_stored_uuid(text)), "-" => ""), 12)
_stored_id(name) = Base.PkgId(_stored_uuid(name), name)

# `blocks` in the order of `get_source`. Without line numbers, equal models give equal texts.
_without_lines(x) = x isa LineNumberNode ? nothing : x
_without_lines(ex::Expr) = Expr(
    ex.head, Any[_without_lines(a) for a in ex.args if !(a isa LineNumberNode) || ex.head === :macrocall]...
)
_model_text(blocks) = string(
    Expr(:macrocall, Symbol("@Model"), nothing, _without_lines(Expr(:block, filter(!isnothing, collect(Any, blocks))...)))
)
_stored_prefix(blocks) = string("NLC_", _stored_hash(_model_text(blocks)), "_")
_model_type_text(m) = repr(typeof(m); context = :module => @__MODULE__)

# Compiled code runs with the rights of the user, so it is only read from a folder that belongs
# to the user and that nobody else can open.
function _is_private(dir)
    Sys.iswindows() && return true   # shortcut: relies on the default rights of the home folder there, check them when shared depots are used on Windows
    s = stat(dir)
    return s.uid == Libc.getuid() && s.mode & 0o077 == 0
end

function _with_stored_packages(f, root)
    push!(LOAD_PATH, root)
    pushfirst!(DEPOT_PATH, root)   # first: Julia writes compiled code there
    try
        return f()
    finally
        deleteat!(LOAD_PATH, findlast(==(root), LOAD_PATH))
        deleteat!(DEPOT_PATH, findfirst(==(root), DEPOT_PATH))
    end
end

# Called while `@Model` is expanded, so that the code is there before the model is built.
function _use_stored_code(blocks)
    root = _stored_root()
    (VERSION >= v"1.11" && isdir(root) && ccall(:jl_generating_output, Cint, ()) == 0) || return nothing
    if !_is_private(root)   # checked first: the folder of another user cannot be listed
        @warn "Stored code is not used, because $root belongs to another user or is open to other users." maxlog = 1
        return nothing
    end
    names = filter(startswith(_stored_prefix(blocks)), readdir(root))
    isempty(names) && return nothing
    try
        _with_stored_packages(root) do
            for id in _stored_id.(names)
                haskey(Base.loaded_modules, id) && continue
                deps = Base.parsed_toml(joinpath(root, id.name, "Project.toml"))["deps"]
                absent = [n for (n, u) in deps if !haskey(Base.loaded_modules, Base.PkgId(Base.UUID(u), n))]
                if !isempty(absent)
                    @info "Stored code for this model is not used: load $(join(absent, ", ")) before `@Model`, as when it was stored."
                elseif Base.isprecompiled(id)
                    Base.require(id)
                else
                    @info "Stored code for this model is out of date, because Julia, its options, NoLimits or another package has changed. Call `store_compiled` again."
                end
            end
        end
    catch err
        @warn "Stored code could not be loaded. The fit is not affected, but it has to compile." exception = err
    end
    return nothing
end

# Packages that the script has loaded; loading them later must not make the stored code invalid. Not the tools of a terminal
# or an editor: a batch job does not load them, and some lie in an environment that is active only while they load.
_script_packages() = [
    id for (id, m) in Base.loaded_modules
        if id.uuid !== nothing && !(id.name in ("NoLimits", "Revise", "OhMyREPL", "IJulia", "Pluto")) &&
        isdefined(Main, nameof(m)) && getfield(Main, nameof(m)) === m && Base.locate_package(id) !== nothing
]

# Runs in the process that compiles the stored package `mod`.
function _stored_fit(mod::Module, dir)
    s = Base.invokelatest(deserialize, joinpath(dir, "fit.jls"))
    # the expressions, not their text: a printed `a ? b : c` is read back as an `if` block, which gives another type
    model = Core.eval(mod, Expr(:macrocall, Symbol("@Model"), LineNumberNode(1), s.source))
    model = Base.invokelatest(set_solver_config, model, s.solver)
    dm = Base.invokelatest(_reconstruct_data_model, s.df, s.config, model)
    s.scaled && (dm = Base.invokelatest(scale_inputs, dm))
    Base.invokelatest(_model_type_text, Base.invokelatest(get_model, dm)) == s.type || error(
        "the model uses functions or constants of your script. Define them in a package and load it before the model."
    )
    Base.invokelatest(fit_model, dm, s.method; s.kwargs...)
    return nothing
end

"""
    store_compiled(dm::DataModel, method; kwargs...) -> String

Store the compiled code of `fit_model(dm, method; kwargs...)` on disk. Later sessions with the
same packages load it as soon as they build the same model with [`@Model`](@ref), so that the first fit
does not have to compile. `method` can be a chain of methods, as in [`fit_model`](@ref). Needs Julia 1.11 or newer. Load the packages of your script before you call this function. Returns
the folder with the code.

Storing runs the fit once in a new Julia process and takes one to several minutes. A
`DataModel` with a few individuals is enough, if it has the structure of the full data. The data
are deleted from the folder when the code is stored.

The code is no longer used when Julia, NoLimits or one of the loaded packages changes; then call
the function again. A model that has a `@helpers` block or uses functions or constants of your script cannot be stored.
The 20 newest entries are kept in the folder `nolimits_code` of the first Julia depot. It may be deleted
at any time.
"""
function store_compiled(dm::DataModel, methods::Union{FittingMethod, _MethodChain}; kwargs...)
    VERSION >= v"1.11" || error("store_compiled needs Julia 1.11 or newer.")
    method = _method_or_chain(methods)
    model = get_model(dm)
    get_source(model) === nothing && error("store_compiled needs a model that was built with @Model.")
    isempty(get_helper_funs(model)) || error("store_compiled does not support models with @helpers, because every @Model with this block gets a new type. Write the helpers into the other blocks, or define the model in a package.")
    root = _stored_root()
    mkpath(root; mode = 0o700)
    _is_private(root) || error("$root belongs to another user or is open to other users. Restrict it to yourself (chmod 700) or use a depot of your own.")
    name = _stored_prefix(values(get_source(model))) * _stored_hash(string(typeof(method), typeof(values(kwargs))))
    dir = joinpath(root, name)
    used = _script_packages()
    deps = [used; Base.PkgId(@__MODULE__); Base.PkgId(PrecompileTools)]
    mkpath(joinpath(dir, "src"); mode = 0o700)
    write(
        joinpath(dir, "Project.toml"), "name = \"$name\"\nuuid = \"$(_stored_id(name).uuid)\"\nversion = \"1.0.0\"\n\n[deps]\n",
        join(sort!(unique!(["$(id.name) = \"$(id.uuid)\"" for id in deps])), "\n"), "\n"
    )
    write(
        joinpath(dir, "src", name * ".jl"), """
        module $name
        using NoLimits, PrecompileTools
        $(isempty(used) ? "" : "@recompile_invalidations using " * join(sort!([id.name for id in used]), ", "))
        @compile_workload NoLimits._stored_fit(@__MODULE__, dirname(@__DIR__))
        end
        """
    )
    data = joinpath(dir, "fit.jls")
    out = IOBuffer()
    try
        serialize(
            data, (;
                source = Expr(:block, filter(!isnothing, collect(Any, values(get_source(model))))...),
                type = _model_type_text(model), solver = model.de.solver,
                scaled = any(f -> f isa _ScaledInputs, values(get_model_funs(model))),
                df = get_df(dm), config = _build_saved_config(dm), method, kwargs = values(kwargs),
            )
        )
        _with_stored_packages(root) do
            Base.compilecache(_stored_id(name), out, out; flags = `-t$(Threads.nthreads())`)
        end
    catch
        rm(dir; recursive = true, force = true)
        error("The code could not be stored. End of the output of the compilation:\n", last(String(take!(out)), 3000))
    finally
        rm(data; force = true)
    end
    entries = sort!(filter(d -> startswith(basename(d), "NLC_"), readdir(root; join = true)); by = mtime, rev = true)
    for old in entries[21:end]
        rm(old; recursive = true, force = true)
        rm(joinpath(root, "compiled", "v$(VERSION.major).$(VERSION.minor)", basename(old)); recursive = true, force = true)
    end
    return dir
end
