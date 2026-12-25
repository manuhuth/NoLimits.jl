export flatten_re_names
export flatten_re_values
export rowsoftmax

using ForwardDiff
import DiffEqBase
import Roots
using LinearSolve: LUFactorization
import DataFrames
import DataInterpolations

# Module-level get-or-build cache that is safe under concurrent tasks. Readers take the
# current immutable snapshot without locking; an insert copies the Dict under the lock and
# publishes the copy, so a reader never sees a Dict that is being rehashed. Values are
# shared between callers and must not be mutated.
mutable struct _SharedCache{K, V}
    @atomic snapshot::Dict{K, V}
    const lock::ReentrantLock
end
_SharedCache{K, V}() where {K, V} = _SharedCache{K, V}(Dict{K, V}(), ReentrantLock())

@inline _cache_snapshot(c::_SharedCache) = @atomic :acquire c.snapshot

# `build()` runs at most once per key (under the lock). `store_key(key)` is what gets
# stored, so a lookup can use a caller-owned key (e.g. a vector) and insert a copy.
function _cache_get!(build, c::_SharedCache{K, V}, key; store_key = identity) where {K, V}
    v = get(_cache_snapshot(c), key, nothing)
    v === nothing || return v::V
    return @lock c.lock begin
        d = _cache_snapshot(c)
        hit = get(d, key, nothing)
        if hit === nothing
            val = build()::V
            nd = copy(d)
            nd[store_key(key)] = val
            @atomic :release c.snapshot = nd
            val
        else
            hit::V
        end
    end
end

function Base.empty!(c::_SharedCache{K, V}) where {K, V}
    @lock c.lock begin
        @atomic :release c.snapshot = Dict{K, V}()
    end
    return c
end
Base.haskey(c::_SharedCache, key) = haskey(_cache_snapshot(c), key)
Base.length(c::_SharedCache) = length(_cache_snapshot(c))

# Public symbol-valued options also accept the string spelling, so the Python/R
# bindings (and serialized federated options) can pass them through unchanged.
# New public symbol options normalize through this at their entry point.
@inline _as_symbol(x::AbstractString) = Symbol(x)
@inline _as_symbol(x::Symbol) = x
@inline _as_symbol(x) = x   # nothing, NamedTuples, functions, ... pass through

# Public tabular inputs accept any Tables.jl table (CSV.File, column NamedTuple, an R
# data.frame through JuliaConnectoR, ...). Non-tables pass through so the existing
# schema validation still reports them. A DataFrame is copied so later in-place edits of
# the caller's frame cannot reach a stored DataModel (parts of it are re-read lazily).
# Container cells (multivariate outcomes, vector covariates) are copied too.
_as_dataframe(df::DataFrames.DataFrame) = _copy_array_cells!(copy(df))
_as_dataframe(x) = DataFrames.Tables.istable(x) ? _copy_array_cells!(DataFrames.DataFrame(x)) : x

# Each distinct array is copied once, so cells shared between rows stay shared (#713).
function _copy_array_cells!(df::DataFrames.DataFrame)
    copies = IdDict{Any, Any}()
    for col in DataFrames.eachcol(df)
        isbitstype(nonmissingtype(eltype(col))) && continue
        for i in eachindex(col)
            x = col[i]
            x isa AbstractArray && (col[i] = get!(() -> deepcopy(x), copies, x))
        end
    end
    return df
end

# Same idea for the NamedTuple-shaped options: a Python dict arrives as a `PyDict`
# (an `AbstractDict`), which has no NamedTuple literal on the binding side. Values are
# recursed so nested option groups convert too, and keys go through `String` so both
# `"a" => 1` and `:a => 1` work. Field order from a dict is arbitrary, so only
# name-matched options may be normalized this way.
@inline _as_namedtuple(x::NamedTuple) = x
function _as_namedtuple(d::AbstractDict)
    # A dict keyed by anything else has no NamedTuple spelling; `constants_re` group
    # levels are the live case (integer ids, matched by value) and must survive as-is.
    all(k -> k isa Union{Symbol, AbstractString}, keys(d)) || return d
    return (; (Symbol(String(k)) => _as_namedtuple(v) for (k, v) in Base.pairs(d))...)
end
@inline _as_namedtuple(x) = x   # nothing, ComponentArrays, ... pass through

# Estimator constructors normalise `optim_kwargs` here, so a non-NamedTuple value fails at
# construction instead of deep inside the fit (#533).
function _optim_kwargs_nt(method::String, optim_kwargs)
    kw = _as_namedtuple(optim_kwargs)
    kw isa NamedTuple ||
        throw(ArgumentError("$(method): optim_kwargs must be a NamedTuple (or a Dict with Symbol or String keys). Got a value of type $(typeof(optim_kwargs))."))
    return kw
end

"""
    rowsoftmax(L::AbstractMatrix) -> AbstractMatrix

Row-wise softmax. Returns a row-stochastic matrix whose `i`-th row is the softmax of
`L[i, :]`, that is `P[i, j] = exp(L[i, j]) / sum_k exp(L[i, k])`, so every row sums to
one.

This is meant for use inside an `@formulas` block to turn a matrix of unnormalized
transition logits (for example the reshaped output of a neural network, optionally
shifted by random or covariate effects) into a valid transition matrix in one call,
replacing a hand-written exponentiate-and-normalize construction. Each row's maximum is
subtracted before exponentiating for numerical stability, which leaves the result
unchanged, and the function is automatic-differentiation safe.
"""
function rowsoftmax(L::AbstractMatrix)
    m = maximum(L; dims = 2)
    E = exp.(L .- m)
    return E ./ sum(E; dims = 2)
end

# OrdinaryDiffEq / DiffEqBase v7 no longer accept a `Bool` for the solver `verbose`
# keyword — it must be a SciMLLogging verbosity (e.g. `None()` for silent). v6 still
# requires a `Bool`. Resolve the right "silent"/"loud" values once for the installed
# DiffEqBase version. On v6 the `DiffEqBase.SciMLLogging` branch is never evaluated.
const _ODE_VERBOSE_SILENT = pkgversion(DiffEqBase) >= v"7" ?
    DiffEqBase.SciMLLogging.None() : false
const _ODE_VERBOSE_LOUD = pkgversion(DiffEqBase) >= v"7" ?
    DiffEqBase.SciMLLogging.Standard() : true
@inline _ode_verbose(v::Bool) = v ? _ODE_VERBOSE_LOUD : _ODE_VERBOSE_SILENT
@inline _ode_verbose(v) = v   # already a verbosity object — pass through unchanged

function flatten_re_names(name::Symbol, val)
    if val isa Number
        return Symbol[name]
    end
    vals = vec(collect(val))
    return [Symbol(name, "_", i) for i in 1:length(vals)]
end

function flatten_re_values(val)
    if val isa Number
        return [val]
    end
    return collect(vec(val))
end

@inline function _with_infusion(f!, infusion_rates)
    infusion_rates === nothing && return f!
    return function (du, u, p, t)
        f!(du, u, p, t)
        @inbounds for i in eachindex(infusion_rates)
            du[i] += infusion_rates[i]
        end
        return nothing
    end
end

# Lazy (Vern) interpolants evaluate extra RHS stages after the solve, when the
# callback-mutated infusion rates hold their final values (#479): dense solves with
# infusions use the eager interpolant. Composite (auto-switch) algorithms are rebuilt.
function _eager_interpolant(alg)
    T = typeof(alg)
    if hasfield(T, :algs) && hasfield(T, :choice_function)
        return T.name.wrapper(map(_eager_interpolant, alg.algs), alg.choice_function)
    end
    (hasfield(T, :lazy) && (alg.lazy === true || alg.lazy isa Val{true})) || return alg
    kw = NamedTuple{fieldnames(T)}(ntuple(i -> getfield(alg, i), fieldcount(T)))
    return T.name.wrapper(; kw..., lazy = false)
end

# Translate any `Bool` verbose (the v6 default, or user-supplied via ode_kwargs) into
# the value the installed solver accepts. A verbosity object passes through unchanged.
# Dispatch instead of an `isa Bool` branch: the branch makes the return type a Union of
# two NamedTuple types, which survives into LLVM and breaks Enzyme forward mode
# (invalid phi node); dispatch resolves to a single concrete return type per input.
@inline _ode_normalize_verbose(kw::NamedTuple, v::Bool) = merge(
    kw, (verbose = _ode_verbose(v),)
)
@inline _ode_normalize_verbose(kw::NamedTuple, v) = kw

@inline function _ode_solve_kwargs(
        base::NamedTuple,
        extra::NamedTuple = NamedTuple(),
        overrides::NamedTuple = NamedTuple()
    )
    # Estimation-grade default tolerances; model kwargs and ode_kwargs still take priority.
    # The step budget is an option of the problem (`_ode_maxiters`).
    merged = merge((verbose = _ODE_VERBOSE_SILENT, abstol = 1.0e-8, reltol = 1.0e-6), base, extra, overrides)
    return _ode_normalize_verbose(merged, merged.verbose)
end

# The integrator used when a model declares no `alg`. Auto-switching rather than plain
# `Tsit5()`: on a stiff stretch (TMDD quasi-steady-state, PBPK) an explicit method needs
# more steps than the budget allows, and the solve is then dropped to a -Inf likelihood.
# Measured over the six nlmixr2 benchmark models: 2.4x faster in aggregate than Tsit5
# (mavoglurant 3.7x) at a relative log-likelihood difference of ~1e-7, and it removes
# nimo's MaxIters failures entirely. `Rodas5P` rather than `Rosenbrock23` as the stiff
# partner — same speed, three orders of magnitude more accurate here.
#
# The pair is used only where it pays: its stiff partner costs compile time, a cache per solve
# and, with dual numbers, false switches (the stiffness estimate includes the partials). Other
# solves use `Tsit5` and repeat a failed solve with the pair. `stiff`: the solves are stiff at
# the start values (`_ode_stiff_at_start`), so the attempt with `Tsit5` is skipped.
struct _DefaultODEAlg
    stiff::Bool
    probe::Union{Nothing, Vector{Int}}    # counts all steps and those `Tsit5` finds stiff
end
# `dtfac = 1`: OrdinaryDiffEqCore < 4.20 saves the states of a step that ends at a stop time (an event)
# at a wrong time when the pair changes the step size there while it switches the method.
# `LUFactorization`: the default linear solver holds all linear solvers and compiles three times as long.
_stiff_pair() = AutoTsit5(Rodas5P(; autodiff = AutoForwardDiff(; chunksize = 1), linsolve = LUFactorization()); dtfac = 1)

_resolve_ode_alg(alg, dm) = alg
_resolve_ode_alg(::Nothing, dm) = _DefaultODEAlg(_ode_stiff_at_start(dm), nothing)

_ode_solve(prob, alg, args, reset!; kw...) = solve(prob, alg, args...; kw...)
# The barriers keep the two rare solves out of inference: only models that need them compile them.
function _ode_solve(prob, alg::_DefaultODEAlg, args, reset!; kw...)
    # one solution type within Enzyme, for its type analysis
    _nl_within_enzyme(nothing) && return solve(prob, _stiff_pair(), args...; kw...)
    if alg.probe !== nothing
        # the pair's stiffness test without its stiff partner
        sol = Base.inferencebarrier(solve)(_ll_erase(prob), AutoTsit5(Tsit5()), args...; kw..., save_everystep = true)
        alg.probe .+= (length(sol.alg_choice), count(==(2), sol.alg_choice))
        return sol
    elseif !alg.stiff
        # give up early: a solve that needs the stiff method runs out of any budget
        budget = get(kw, :maxiters, get(prob.kwargs, :maxiters, 5000))
        sol = solve(prob, Tsit5(), args...; kw..., maxiters = budget ÷ 5)
        SciMLBase.successful_retcode(sol) && return sol
        reset! === nothing || reset!()
    end
    return Base.inferencebarrier(solve)(_ll_erase(prob), _stiff_pair(), args...; kw...)
end

# Solve with `alg`; when that attempt fails and a `fallback` algorithm is configured
# (`ODESolverConfig.fallback_alg`), re-solve the same problem with it. `reset!` restores
# state that callbacks recorded during the failed attempt (crossing times). The first
# attempt stays silent; only a failed fallback reaches the caller's drop/warning path.
# With `fallback === nothing` the second branch is dead code and the return type is the
# primary solution type.
#
# Stiffness routing (`stiffness_check`, a threshold; `nothing` disables it). With a
# fallback configured, a problem is solved with the fallback directly when
#   1. ρ(∂f/∂u at (u0, p, t0)) · |t_end − t0| > stiffness_check (primal values; a
#      non-finite Jacobian counts as stiff), or
#   2. the problem carries dual numbers and a Float64 solve of the primal problem with
#      `alg` (same kwargs, hence the same step budget) fails.
# Both cost a small fraction of a failed primary attempt, which on a stiff problem runs
# the whole step budget (for duals at the full dual cost) before the fallback starts.
# `fallback_kwargs` (`ODESolverConfig.fallback_kwargs`) are merged over `kw` for the
# fallback solves only; the primary solve and the dual probe use `kw`.
function _solve_with_fallback(
        prob, alg, fallback, args::Tuple, reset! = nothing;
        stiffness_check = nothing, fallback_kwargs = NamedTuple(), kw...
    )
    if fallback !== nothing && stiffness_check !== nothing &&
            _route_to_fallback(prob, alg, args, reset!, stiffness_check; kw...)
        return solve(prob, fallback, args...; kw..., fallback_kwargs...)
    end
    sol = _ode_solve(prob, alg, args, reset!; kw...)
    (fallback === nothing || SciMLBase.successful_retcode(sol)) && return sol
    reset! === nothing || reset!()
    return solve(prob, fallback, args...; kw..., fallback_kwargs...)
end

# Simulation, prediction and plotting: a failed solve becomes NaN states (the likelihood
# scores it -Inf) instead of the partial trajectory. Warned once per simulate_data call.
const _WARNED_FAILED_SOLVE = Threads.Atomic{Bool}(false)
function _nan_if_failed!(sol, i)
    SciMLBase.successful_retcode(sol) && return sol
    if !Threads.atomic_cas!(_WARNED_FAILED_SOLVE, false, true)
        @warn "ODE solve failed (retcode $(sol.retcode)) for individual $(i); its states and simulated outcomes are NaN. Raise maxiters or use a stiff solver via set_solver_config."
    end
    _nanfill!(sol.u)
    sol.k === nothing || _nanfill!(sol.k)
    return sol
end
_nanfill!(x::AbstractArray{<:Number}) = fill!(x, NaN)
_nanfill!(x::AbstractArray) = foreach(_nanfill!, x)

# OpenBLAS takes one global lock in every `potrf` and `potrs` call, also for a 3 x 3 matrix, so
# threads that factorize one small matrix per individual wait for each other.
# `_small_cholesky(A)` = `cholesky(A; check = false)` and `_small_ldiv(C, B)` = `C \ B`, in
# plain Julia up to this dimension. As in OpenBLAS, NaN does not set `info`.
const _SMALL_CHOLESKY_DIM = 16
_small_cholesky(A) = cholesky(A; check = false)
function _small_cholesky(A::Symmetric{Float64, Matrix{Float64}})
    n = size(A, 1)
    A.uplo == 'U' && n <= _SMALL_CHOLESKY_DIM || return cholesky(A; check = false)
    U = copy(parent(A))
    @inbounds for j in 1:n
        for i in 1:j
            t = U[i, j]
            for k in 1:(i - 1)
                t -= U[k, i] * U[k, j]
            end
            if i < j
                U[i, j] = t / U[i, i]
            else
                t <= 0 && return Cholesky(U, 'U', j)
                U[j, j] = sqrt(t)
            end
        end
    end
    return Cholesky(U, 'U', 0)
end

_small_ldiv(C, B) = C \ B
function _small_ldiv(C::Cholesky{Float64, Matrix{Float64}}, B::VecOrMat{Float64})
    U = C.factors
    n = size(U, 1)
    C.uplo == 'U' && n <= _SMALL_CHOLESKY_DIM && size(B, 1) == n || return C \ B
    X = copy(B)
    @inbounds for c in axes(X, 2)
        for i in 1:n
            t = X[i, c]
            for k in 1:(i - 1)
                t -= U[k, i] * X[k, c]
            end
            X[i, c] = t / U[i, i]
        end
        for i in n:-1:1
            t = X[i, c]
            for k in (i + 1):n
                t -= U[i, k] * X[k, c]
            end
            X[i, c] = t / U[i, i]
        end
    end
    return X
end

# Primal (Float64) value of a possibly nested ForwardDiff dual, elementwise for arrays.
@inline _primal(x::ForwardDiff.Dual) = _primal(ForwardDiff.value(x))
@inline _primal(x::AbstractArray{<:ForwardDiff.Dual}) = _primal.(x)
@inline _primal(x) = x

function _route_to_fallback(prob, alg, args, reset!, threshold; kw...)
    dual = eltype(prob.u0) <: ForwardDiff.Dual
    # ponytail: duals are stripped from array parameters only (the estimation path packs
    # a flat Vector); a dual-carrying struct `p` skips the routing.
    dual && !(prob.p isa AbstractArray) && return false
    u0 = _primal(prob.u0)
    p = _primal(prob.p)
    t0, t1 = _primal(prob.tspan[1]), _primal(prob.tspan[2])
    _stiff_at_start(prob.f, SciMLBase.isinplace(prob), u0, p, t0) * abs(t1 - t0) >
        threshold && return true
    dual || return false
    probe = remake(prob; u0 = u0, p = p)
    ok = SciMLBase.successful_retcode(
        _ode_solve(probe, alg, args, reset!; kw..., save_everystep = false, dense = false)
    )
    reset! === nothing || reset!()   # callbacks of the probe recorded state
    return !ok
end

# Spectral radius of the state Jacobian at (u0, p, t0), `Inf` when it is not finite.
# A RHS that rejects dual numbers (Float64-only helpers) counts as not stiff (#428).
function _stiff_at_start(f, iip::Bool, u0, p, t0)
    J = try
        iip ? ForwardDiff.jacobian((du, u) -> f(du, u, p, t0), similar(u0), u0) :
            ForwardDiff.jacobian(u -> f(u, p, t0), u0)
    catch e
        e isa MethodError && any(a -> a isa Union{ForwardDiff.Dual, AbstractArray{<:ForwardDiff.Dual}}, e.args) || rethrow()
        return 0.0
    end
    all(isfinite, J) || return Inf
    return maximum(abs, eigvals(J))
end

# Exception classes that signal a numerically-degenerate point (rather than a
# programming error): callers treat these as objective = Inf / likelihood = -Inf
# during optimizer exploration instead of rethrowing.
# `ArgumentError` is the workhorse exception of half of Julia, so classifying all of them
# as numeric degeneracy masked genuine programming errors as `-Inf` (#326). Only messages
# that actually signal a numeric failure count: Distributions' `check_args` (a scale
# driven negative by an optimizer step), LAPACK/BLAS finite checks, and Roots' bracketing
# methods, which reject a non-bracketing interval with a plain `ArgumentError`.
# `Bijectors.find_alpha` hands Roots `[wᵗy - 2|wᵗû|, wᵗy + 2|wᵗû|]`, which brackets the
# root for every finite input, so a rejection means a non-finite `wᵗy`: a degenerate flow
# proposal, e.g. a planar layer whose `w` hit exactly zero, at which `get_u_hat` returns
# `û = NaN` while `wᵗû` stays finite. That is a -Inf point for the optimizer to back off
# from, not a programming error.
# Word boundaries matter: a bare "Inf" substring also matches "Information missing".
const _NUMERIC_ARGUMENT_ERROR_RE =
    r"is not satisfied|Infs or NaNs|not a bracketing interval|\bNaN\b|\bInf\b"

@inline function _is_numeric_argument_error(err::ArgumentError)
    return occursin(_NUMERIC_ARGUMENT_ERROR_RE, string(err.msg))
end

@inline function _is_numeric_error(err)
    return err isa LinearAlgebra.PosDefException ||
        err isa LinearAlgebra.SingularException ||
        err isa DomainError ||
        (err isa ArgumentError && _is_numeric_argument_error(err)) ||
        # a NaN solver time reaches the interval lookup of a stepwise covariate as `Int64(NaN)`
        (err isa InexactError && occursin(r"\bNaN\b|\bInf\b", sprint(showerror, err))) ||
        err isa Roots.ConvergenceFailed ||
        err isa DataInterpolations.LeftExtrapolationError ||
        err isa DataInterpolations.RightExtrapolationError
end

# An exception's own message, flattened to one line. The type name alone hides what the
# model actually complained about (#313); the cap keeps a long message out of the log.
function _brief_error_message(err; maxlen::Int = 200)
    msg = replace(sprint(showerror, err), '\n' => ' ')
    return length(msg) > maxlen ? first(msg, maxlen - 3) * "..." : msg
end
