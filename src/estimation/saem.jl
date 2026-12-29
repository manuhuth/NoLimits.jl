export SAEM
export SAEMMAP
export SAEMResult

using Optimization
using OptimizationOptimJL
using SciMLBase
using ComponentArrays
using Random
using LineSearches
using Distributions
using LinearAlgebra
using ProgressMeter
import ForwardDiff

struct SAEMOptions{
        S, K, U, W, V, P, F1, F2, F3, B, M, R, C, RM, EO, EK, EA, EG, ER, AF, SF, AT, ANF,
    }
    sampler::S
    turing_kwargs::K
    update_schedule::U
    warm_start::W
    verbose::V
    progress::P
    mcmc_steps::Int
    q_store_max::Int
    q_store_epsilon::Float64
    q_store_min::Int
    t0::Int
    kappa::Float64
    maxiters::Int
    rtol_theta::Float64
    atol_theta::Float64
    rtol_Q::Float64
    atol_Q::Float64
    consecutive_params::Int
    convergence_window::Int
    suffstats::F1
    q_from_stats::F2
    mstep_closed_form::F3
    builtin_stats::B
    builtin_mean::M
    resid_var_param::R
    re_cov_params::C
    re_mean_params::RM
    ebe_optimizer::EO
    ebe_optim_kwargs::EK
    ebe_adtype::EA
    ebe_grad_tol::EG
    ebe_multistart_n::Int
    ebe_multistart_k::Int
    ebe_multistart_max_rounds::Int
    ebe_multistart_sampling::Symbol
    ebe_rescue::ER
    anneal_to_fixed::AF
    anneal_schedule::Symbol
    anneal_min_sd::Float64
    anneal_iters::Int
    mstep_sa_on_params::Bool
    sa_schedule::Symbol
    sa_burnin_iters::Int
    sa_phase1_iters::Int
    sa_phase2_kappa::Float64
    sa_schedule_fn::SF
    n_chains::Int
    auto_small_n_chains::Union{Nothing, Bool}
    small_n_chain_target::Int
    sa_anneal_targets::AT
    sa_anneal_schedule::Symbol
    sa_anneal_iters::Int
    sa_anneal_alpha::Float64
    sa_anneal_fn::ANF
    auto_var_lb::Bool
    var_lb_value::Float64
    max_estep_retries::Int
    retry_mcmc_steps::Int
    store_obsLL::Bool
    obsLL_every::Int
    store_diagnostics::Bool
    diagnostics_every::Int
    louis::Symbol
    louis_draws::Int
    laplace_finish::Bool
    refinements::Vector{Symbol}
    location_step::Symbol
end

struct _SAEMQCache{T}
    partial_obj::Vector{T}
    batches_buf::Vector{Int}
end

function _init_saem_q_cache(::Type{T}, nbatches::Int, serialization) where {T}
    partial = Vector{T}()
    batches_buf = Vector{Int}(undef, nbatches)
    return _SAEMQCache{T}(partial, batches_buf)
end

# O2+O4+O5: ring buffer for SA sample history — avoids push!/deleteat! and Matrix wrappers
# head: 1-based index of the oldest active entry.
# next_idx: 1-based next-write position (= head when buffer is full).
# Invariant: active slots in age order are head, head+1, ..., head+len-1 (all mod capacity,
# 1-based). After each push, entries whose SA weight falls below q_epsilon are pruned from
# the oldest end (subject to the q_min floor). Retained weights are normalized in _saem_Q.
# Each E-step chain is stored as its OWN entry with weight γ/n_chains. Never store the
# average of the chains' η: second moments of an average are deflated by the within-
# posterior variance, which makes RE variance estimates decay geometrically to zero.
mutable struct _SAEMSampleStore
    weights::Vector{Float64}                          # [slot] weight, preallocated
    snaps::Vector{Vector{Vector{Float64}}}            # [slot][batch] re-values, preallocated
    head::Int                                         # 1-based oldest active slot
    next_idx::Int                                     # 1-based next-write slot (wraps)
    len::Int                                          # active entry count (0..capacity)
    capacity::Int
    q_epsilon::Float64                                # weight pruning threshold
    q_min::Int                                        # minimum retained entry count
end

function _init_saem_sample_store(
        capacity::Int, q_epsilon::Float64, q_min::Int,
        batch_infos::Vector{REBatchInfo}
    )
    weights = zeros(Float64, capacity)
    snaps = [[zeros(Float64, get_n_b(info)) for info in batch_infos] for _ in 1:capacity]
    return _SAEMSampleStore(weights, snaps, 1, 1, 0, capacity, q_epsilon, q_min)
end

function _saem_store_push!(store::_SAEMSampleStore, b_chains, γ::Float64, n_chains::Int)
    γ == 0.0 && return store
    one_minus_γ = 1.0 - γ
    # Scale all active weights in-place, iterating from head (wrapping)
    h = store.head
    @inbounds for _ in 1:(store.len)
        store.weights[h] *= one_minus_γ
        h = h == store.capacity ? 1 : h + 1
    end
    # Write one entry per chain, splitting this iteration's SA weight evenly
    γ_chain = γ / n_chains
    for c in 1:n_chains
        # If full, evict oldest by advancing head (len stays at capacity)
        if store.len == store.capacity
            store.head = store.head == store.capacity ? 1 : store.head + 1
        else
            store.len += 1
        end
        idx = store.next_idx
        store.weights[idx] = γ_chain
        snaps_slot = store.snaps[idx]
        @inbounds for bi in eachindex(b_chains)
            snap = snaps_slot[bi]
            isempty(snap) || copyto!(snap, b_chains[bi][c])
        end
        store.next_idx = store.next_idx == store.capacity ? 1 : store.next_idx + 1
    end
    # Prune entries below q_epsilon from the oldest end (subject to q_min floor)
    @inbounds while store.len > store.q_min &&
            store.weights[store.head] < store.q_epsilon
        store.head = store.head == store.capacity ? 1 : store.head + 1
        store.len -= 1
    end
    return store
end

# ── persistent curvature for the numeric M-step ─────────────────────────────
# The numeric M-step runs a few quasi-Newton iterations on an objective that changes only
# by Monte-Carlo noise between SAEM iterations, yet every solve used to start from an
# identity inverse Hessian: the first step was a raw gradient step (capped by the line
# search's `maxstep`) that the backtracking line search then shrank through several extra
# objective evaluations (each a full pass of model solves). The gradients the optimizer
# evaluates are recorded here (from the ForwardDiff duals the objective already sees), a
# BFGS approximation of the objective's Hessian is carried across SAEM iterations in the
# transformed (θt) coordinates, and the next M-step's LBFGS uses it as its preconditioner
# (initial inverse Hessian), so its first step is a quasi-Newton step. This changes only
# how the M-step optimizer moves, not the M-step objective.
mutable struct _SAEMMStepCurvature
    names::Vector{Symbol}          # free names the approximation belongs to
    B::Matrix{Float64}             # BFGS Hessian approximation of the objective in θt
    n_updates::Int
    zs::Vector{Vector{Float64}}    # z-points of the current solve's gradient evaluations
    gs::Vector{Vector{Float64}}    # the gradients there (z coordinates)
    from::Int                      # M-step whose gradients are the first to be carried
    guard::Bool                    # keep rejected trial points and a matrix that is not positive definite out
    n_solves::Int
    f::Float64                     # objective at the last recorded point
end
_SAEMMStepCurvature(names, B, n, zs, gs; from::Int = 1, guard::Bool = false) =
    _SAEMMStepCurvature(names, B, n, zs, gs, from, guard, 0, Inf)
_SAEMMStepCurvature(; kw...) =
    _SAEMMStepCurvature(Symbol[], zeros(0, 0), 0, Vector{Float64}[], Vector{Float64}[]; kw...)
# The curvature of the first M-steps, far from the solution, sent a few SAEM fits hundreds of
# log-likelihood units away without return.
const _SAEM_CURV_FROM = 20
_em_mstep_curvature(refinements) = _SAEMMStepCurvature(;
    from = :curvature in refinements ? _SAEM_CURV_FROM : 1, guard = :curvature_guard in refinements
)

_saem_mstep_record!(::_SAEMMStepCurvature, z, obj) = nothing
function _saem_mstep_record!(
        c::_SAEMMStepCurvature, z::AbstractVector{ForwardDiff.Dual{Tg, Float64, N}},
        obj::ForwardDiff.Dual{Tg, Float64, N}
    ) where {Tg, N}
    # Only a full gradient (one chunk, identity seeds) is a usable record.
    N == length(z) || return nothing
    @inbounds for j in 1:N
        ForwardDiff.partials(z[j])[j] == 1.0 || return nothing
    end
    # guard: a rejected trial point can lie so far away that its gradient (up to 1e70 for an
    # exponential growth model) ruins the approximation.
    f = ForwardDiff.value(obj)
    (isfinite(f) && (!c.guard || f < c.f)) || return nothing
    g = Float64[ForwardDiff.partials(obj)[j] for j in 1:N]
    all(isfinite, g) || return nothing
    c.f = f
    push!(c.zs, Float64[ForwardDiff.value(zj) for zj in z])
    push!(c.gs, g)
    return nothing
end

function _saem_mstep_curv_reset!(c::_SAEMMStepCurvature, names::Vector{Symbol})
    c.n_solves += 1
    if c.names != names || c.n_solves <= c.from
        c.names = copy(names)
        c.B = zeros(0, 0)
        c.n_updates = 0
    end
    empty!(c.zs)
    empty!(c.gs)
    c.f = Inf
    return c
end

# BFGS updates of `c.B` from consecutive recorded gradient evaluations of the last solve.
# z and θt are related by θt = θ0 + s_pc .* z, so the pair maps to θt as (s_pc .* Δz,
# Δg ./ s_pc). Pairs violating the curvature condition are skipped (B stays PD), and so are the
# last trial points of a long backtracking: over such short steps the gradients differ by rounding
# and ODE solver noise, which made B so large that the next M-steps hardly moved.
function _saem_mstep_curv_update!(c::_SAEMMStepCurvature, s_pc::AbstractVector)
    n, before = length(s_pc), c.n_updates
    longest = maximum(k -> norm(c.zs[k + 1] .- c.zs[k]), 1:(length(c.zs) - 1); init = 0.0)
    for k in 1:(length(c.zs) - 1)
        sz = c.zs[k + 1] .- c.zs[k]
        norm(sz) >= 1.0e-3 * longest || continue
        yz = c.gs[k + 1] .- c.gs[k]
        sy = dot(sz, yz)
        (isfinite(sy) && sy > 1.0e-10 * norm(sz) * norm(yz) && sy > 0) || continue
        sθ = s_pc .* sz
        yθ = yz ./ s_pc
        if size(c.B, 1) != n
            # Standard initial scaling (Nocedal & Wright eq. 6.20), taken in z coordinates.
            γ0 = dot(yz, yz) / sy
            c.B = Matrix(Diagonal(γ0 ./ (s_pc .^ 2)))
        end
        Bs = c.B * sθ
        sBs = dot(sθ, Bs)
        (isfinite(sBs) && sBs > 0) || continue
        c.B .+= (yθ * yθ') ./ sy .- (Bs * Bs') ./ sBs
        c.n_updates += 1
    end
    # Without positive definiteness (rounding) no later M-step could use it: start again. The same if the solve
    # hardly moved: the approximation (up to 1e88 after a far first trial point) has locked it in, and over such
    # steps no difference of the gradients can correct it.
    if (c.guard && !(all(isfinite, c.B) && isposdef(Symmetric(c.B)))) || (length(c.zs) > 1 && c.n_updates == before && longest < 1.0e-8)
        c.B, c.n_updates = zeros(0, 0), 0
    end
    empty!(c.zs)
    empty!(c.gs)
    return c
end

# The M-step optimizer for this solve: the default-style unconstrained LBFGS (no user
# preconditioner) gets the carried Hessian approximation, mapped to z, as preconditioner.
function _saem_mstep_optimizer(opt, c::_SAEMMStepCurvature, s_pc::AbstractVector)
    opt isa OptimizationOptimJL.LBFGS || return opt
    opt.P === nothing || return opt
    (c.n_updates > 0 && size(c.B, 1) == length(s_pc)) || return opt
    Bz = c.B .* (s_pc * s_pc')
    all(isfinite, Bz) || return opt
    C = cholesky(Symmetric(Bz); check = false)
    issuccess(C) || return opt
    return OptimizationOptimJL.LBFGS(
        opt.m, opt.alphaguess!, opt.linesearch!, C, opt.precondprep!, opt.manifold, false
    )
end

# ── value-and-gradient objective for the numeric M-step ─────────────────────
# A ForwardDiff pass of the M-step objective costs little more than a Float64 pass (both
# are dominated by per-solve overhead of the model's ODE/likelihood evaluation), but the
# line search used to evaluate trial points with a Float64 pass and then, once a trial was
# accepted, re-evaluate the same point with a dual pass for its gradient. Here every Float64
# evaluation runs the single-chunk dual pass and keeps the gradient, which the optimizer's
# gradient request at the accepted point then reuses: one pass per trial point instead of
# two per accepted point. Same objective and gradient (ForwardDiff, one chunk).
mutable struct _SAEMFGCache
    z::Vector{Float64}
    val::Float64
    g::Vector{Float64}
    valid::Bool
end
_SAEMFGCache(n::Int) = _SAEMFGCache(zeros(n), NaN, zeros(n), false)

function _saem_fg_pass!(c::_SAEMFGCache, f::F, z::AbstractVector{Float64}, p, ::Val{N}) where {F, N}
    Tg = typeof(_nl_tag(_TagLogfTheta(), z))   # not of `f`: its type holds the model, and the likelihood would compile again
    zd = Vector{ForwardDiff.Dual{Tg, Float64, N}}(undef, N)
    @inbounds for i in 1:N
        zd[i] = ForwardDiff.Dual{Tg}(z[i], ntuple(j -> Float64(i == j), Val(N)))
    end
    r = f(zd, p)
    copyto!(c.z, z)
    if r isa ForwardDiff.Dual
        c.val = Float64(ForwardDiff.value(r))
        @inbounds for j in 1:N
            c.g[j] = ForwardDiff.partials(r)[j]
        end
    else
        c.val = Float64(r)
        fill!(c.g, NaN)
    end
    c.valid = true
    return c
end

@inline function _saem_fg_ensure!(c::_SAEMFGCache, f::F, z::AbstractVector{Float64}, p) where {F}
    (c.valid && c.z == z) || _fd(_saem_fg_pass!, c, f, z, p, Val(length(z)))
    return c
end

_saem_fg_value(c::_SAEMFGCache, f::F, z, p) where {F} = f(z, p)
function _saem_fg_value(c::_SAEMFGCache, f::F, z::AbstractVector{Float64}, p) where {F}
    return _saem_fg_ensure!(c, f, z, p).val
end
function _saem_fg_grad!(c::_SAEMFGCache, f::F, G, z::AbstractVector{Float64}, p) where {F}
    copyto!(G, _saem_fg_ensure!(c, f, z, p).g)
    return c.val
end

# The numeric M-step's OptimizationFunction: the value-and-gradient form above for
# ForwardDiff with a single-chunk gradient (n <= 12, ForwardDiff's default chunk limit),
# else the plain objective differentiated by `adtype`.
function _saem_mstep_optf(obj::F, adtype, n::Int; hess_prototype = nothing, split = nothing, curv = nothing) where {F}
    if adtype isa Optimization.AutoForwardDiff && 1 <= n <= 12
        fgc = _SAEMFGCache(n)
        # Erased wrappers (#408): `obj` captures the DataModel. The dual pass inside
        # `_saem_fg_pass!` still sees the concrete `obj`.
        return OptimizationFunction(
            _ErasedObjective((z, p) -> _saem_fg_value(fgc, obj, z, p)), adtype;
            grad = _ErasedGradient((G, z, p) -> (_saem_fg_grad!(fgc, obj, G, z, p); nothing)),
            fg = _ErasedValueGradient((G, z, p) -> _saem_fg_grad!(fgc, obj, G, z, p)),
            hess_prototype
        )
    end
    optf = _mstep_plain_optf(obj, adtype; hess_prototype, split)
    # shortcut: dense matrix, limited-memory pairs needed above 512 coordinates
    return curv === nothing || n > 512 ? optf : _mstep_recorded_optf(optf, adtype, n, curv)
end

# Gradients in several chunks or in reverse mode never pass through the objective as one full
# set of partials (`_saem_mstep_record!`), so they are recorded where the optimizer asks for them.
function _mstep_recorded_optf(optf, adtype, n::Int, c::_SAEMMStepCurvature)
    f = Optimization.OptimizationBase.instantiate_function(
        optf, zeros(n), adtype, SciMLBase.NullParameters(); g = true, fg = true
    )
    # rejected trial points of the line search stay out, as in `_saem_mstep_record!`
    record(v, G, z) = (!c.guard || v < c.f) && all(isfinite, G) && (c.f = v; push!(c.zs, copy(z)); push!(c.gs, copy(G)))
    return OptimizationFunction(
        optf.f, adtype; hess_prototype = optf.hess_prototype,
        grad = _ErasedGradient((G, z, p) -> (f.grad(G, z, p); record(optf.f(z, p), G, z))),
        fg = _ErasedValueGradient((G, z, p) -> (v = f.fg(G, z, p); record(v, G, z); v))
    )
end

# On a flat objective, as for a parameter that the data do not determine, the optimizer goes as far as its line search
# allows, 4 units per SAEM M-step in any direction. A coordinate that moved by more than `_EM_FREE_STEP` is put back when
# the objective is then less than `_EM_FREE_GAIN` worse than at the solution `u` and not worse than at the start `z0` of
# the M-step.
# shortcut: one coordinate at a time, so two parameters can still run off along a ridge on which only their product counts
const _EM_FREE_STEP = 1.0
const _EM_FREE_GAIN = 0.1
function _em_hold_undetermined(f, z0, sol)
    far(j) = abs(sol.u[j] - z0[j]) > _EM_FREE_STEP
    (all(isfinite, sol.u) && any(far, eachindex(z0))) || return sol
    u = Vector{Float64}(sol.u)
    fsol = fu = f(u)
    f0 = f(Vector{Float64}(z0))
    for j in filter(far, eachindex(z0))
        moved, u[j] = u[j], z0[j]
        fj = f(u)
        fj - fsol < _EM_FREE_GAIN && fj <= f0 ? (fu = fj) : (u[j] = moved)
    end
    return (; u, objective = fu)
end

# Float64 return asserted for backends that differentiate the Float64 primal call (Enzyme
# reverse needs an inferable scalar return).
struct _MStepTypedObjective{F}
    f::F
end
(o::_MStepTypedObjective)(z::AbstractVector{Float64}, p) = o.f(z, p)::Float64
(o::_MStepTypedObjective)(z, p) = o.f(z, p)

_mstep_plain_optf(obj, adtype::Optimization.AutoForwardDiff; hess_prototype = nothing, split = nothing) =
    OptimizationFunction(obj, adtype; hess_prototype)
function _mstep_plain_optf(obj, adtype; hess_prototype = nothing, split = nothing)
    _require_enzyme_backend(adtype)
    return _xsplit_optf(_MStepTypedObjective(obj), adtype, split; hess_prototype)
end

# Network split (#406) of an M-step objective with natural-scale parameters `θu_of(z)`.
function _mstep_split(θu_of, dm::DataModel, batch_infos, const_cache, ll_cache, adtype, n::Int)
    adtype isa Optimization.AutoEnzyme || return nothing
    inds = Int[i for info in batch_infos if get_n_b(info) > 0 for i in get_inds(info)]
    return _xsplit_setup(θu_of, dm, ll_cache, Returns(inds), adtype, n; const_cache)
end

# The M-step objectives cache their last Float64 value. Only safe where a Float64 call is
# never differentiated: a backend tracing the primal call (Enzyme) would get a constant.
_mstep_value_cache_on(adtype) =
    adtype isa Union{Optimization.AutoForwardDiff, Optimization.AutoFiniteDiff}

# The SAEM numeric (Q1) M-step objective. A functor, not a closure: the closure's `θt_full`
# was the enclosing function's variable (a `Core.Box`, like `s`), so each call stored the
# active parameters in captured memory. OptimizationBase passes the objective to Enzyme as
# `Const`, which drops derivatives through such stores: zero gradient, and LBFGS stayed at
# the start values without an error (#527, #715).
struct _SAEMQ1Objective{FZ, IT, TC, AX, D, CC, LC, BC, SS, QC, AS, SE, QF, ST, P, X, OC, LS}
    θt_from_z::FZ
    inv_transform::IT
    θ_const_t::TC
    axs_full::AX
    free_names::Vector{Symbol}
    dm::D
    batch_infos::Vector{REBatchInfo}
    const_cache::CC
    ll_cache::LC
    b_chains::BC
    n_chains::Int
    store::SS
    q_cache::QC
    anneal_sds::AS
    serialization::SE
    q_from_stats::QF   # `nothing` unless custom sufficient statistics are set
    s::ST
    sa_on_params::Bool
    penalty::P
    extra_objective::X
    curv::_SAEMMStepCurvature
    obj_cache::OC
    cache_on::Bool
    locs::LS           # `nothing` without a location step
end

function _saem_q1_θu(o::_SAEMQ1Objective, θt_free_loc)
    θt_full = ComponentArray(eltype(θt_free_loc).(o.θ_const_t), o.axs_full)
    for name in o.free_names
        setproperty!(θt_full, name, getproperty(θt_free_loc, name))
    end
    return o.inv_transform(θt_full)
end
struct _SAEMQ1Theta{O}
    o::O
end
(t::_SAEMQ1Theta)(z) = _saem_q1_θu(t.o, t.o.θt_from_z(z))

function (o::_SAEMQ1Objective)(z, p)
    any(isnan, z) && return eltype(z)(Inf)
    θt_free_loc = o.θt_from_z(z)
    θt_vec = θt_free_loc
    use_cache = o.cache_on && eltype(θt_free_loc) === Float64
    cached_θ = o.obj_cache.θ[]
    if use_cache && cached_θ !== nothing && length(cached_θ) == length(θt_vec)
        _maxabsdiff(θt_vec, cached_θ) == 0.0 && return o.obj_cache.obj[]
    end
    T = eltype(θt_free_loc)
    θu = _saem_q1_θu(o, θt_free_loc)
    tab = _split_tab(p)
    θq = _xreduce(θu, tab)
    dm = o.dm
    Q = if o.q_from_stats !== nothing
        o.q_from_stats(o.s, θu, dm)
    elseif o.sa_on_params
        loc = _saem_locations(o.locs, dm, θu, o.ll_cache)
        b_chains = _saem_moved_draws(o.locs, loc, o.b_chains)
        _saem_move_logjac(o.locs, loc, dm, o.batch_infos) + _saem_Q_current(
            dm, o.batch_infos, θq, o.const_cache, o.ll_cache, b_chains, o.n_chains;
            serialization = o.serialization, anneal_sds = o.anneal_sds, stab = tab
        )
    else
        _saem_Q(
            dm, o.batch_infos, θq, o.const_cache, o.ll_cache, o.store;
            serialization = o.serialization, q_cache = o.q_cache, anneal_sds = o.anneal_sds,
            stab = tab
        )
    end
    !isfinite(Q) && return T(Inf)
    obj = -Q + _penalty_value(θu, o.penalty)
    o.extra_objective === nothing || (obj += o.extra_objective(θu))
    !isfinite(obj) && return T(Inf)
    _saem_mstep_record!(o.curv, z, obj)
    if use_cache
        o.obj_cache.θ[] = copyto!(Vector{Float64}(undef, length(θt_vec)), θt_vec)
        o.obj_cache.obj[] = obj
    end
    return obj
end

# ── anneal_to_fixed helpers ──────────────────────────────────────────────────

function _saem_validate_anneal(anneal_to_fixed, anneal_schedule, dm, θ_const_u)
    isempty(anneal_to_fixed) && return NamedTuple()
    anneal_schedule in (:exponential, :linear, :gamma) ||
        error("anneal_schedule must be :exponential, :linear, or :gamma. Got: $(anneal_schedule)")
    re = get_random(get_model(dm))
    re_names_set = Set(get_re_names(re))
    re_dist_exprs = get_re_dist_exprs(re)
    names = Symbol[]
    sds = Float64[]
    # Precompute initial distributions — needed to extract sd0 for MvNormal entries.
    # The distribution builder expects natural (untransformed) parameters.
    dists_ref = let
        dists_builder = create_random_effect_distribution(re)
        model_funs = get_model_funs(get_model(dm))
        helpers = get_helper_funs(get_model(dm))
        dists_builder(θ_const_u, get_const_cov(get_individuals(dm)[1]), model_funs, helpers)
    end
    for name in anneal_to_fixed
        name isa Symbol || error("anneal_to_fixed: entries must be Symbols. Got: $name")
        name in re_names_set ||
            error("anneal_to_fixed: unknown RE name :$name. Available: $(sort(collect(re_names_set)))")
        expr = getproperty(re_dist_exprs, name)
        # expr is like Expr(:call, :Normal, mu_expr, sd_expr)
        dist_name = expr.args[1]
        if dist_name == :Normal
            sd_expr = expr.args[3]
            sd_expr isa Number ||
                error(
                "anneal_to_fixed: RE :$name has SD `$sd_expr` which is not a plain numeric " *
                    "literal. `anneal_to_fixed` with Normal requires the SD to be a hardcoded " *
                    "number, e.g. Normal(a, 0.5) where 0.5 is a literal. Got: $(expr)"
            )
            push!(names, name)
            push!(sds, Float64(sd_expr))
        elseif dist_name == :MvNormal
            dist = getproperty(dists_ref, name)
            sd0 = sqrt(maximum(diag(cov(dist))))
            push!(names, name)
            push!(sds, sd0)
        else
            error(
                "anneal_to_fixed: RE :$name must have a Normal or MvNormal distribution. " *
                    "Found: $(expr). Supported: Normal(μ, σ_literal) and MvNormal(μ, Σ)."
            )
        end
    end
    return NamedTuple{Tuple(names)}(Tuple(sds))
end

# Prior SD of an annealed RE at `iter`. The schedule ends at `anneal_iters` and keeps its
# final value afterwards (#540).
function _saem_anneal_sd(
        sd0::Float64, min_sd::Float64, iter::Int, anneal_iters::Int,
        schedule::Symbol, t0::Int, kappa::Float64
    )
    iter = min(iter, anneal_iters)
    iter == 1 && return sd0
    frac = (iter - 1) / max(1, anneal_iters - 1)
    result = if schedule === :exponential
        λ = log(sd0 / min_sd)
        sd0 * exp(-λ * frac)
    elseif schedule === :linear
        sd0 - (sd0 - min_sd) * frac
    else  # :gamma, decaying from min(t0, anneal_iters ÷ 2) so it shrinks inside the window
        tg = min(t0, anneal_iters ÷ 2)
        γ1 = _saem_gamma(1, tg, kappa)
        γi = _saem_gamma(iter, tg, kappa)
        max(min_sd, sd0 * γi / γ1)
    end
    return clamp(result, min_sd, sd0)
end

@inline _saem_apply_anneal_dist(d::Normal, sd::Real) = Normal(mean(d), sd)
@inline function _saem_apply_anneal_dist(d::AbstractMvNormal, sd::Real)
    return MvNormal(mean(d), sd^2 * I)
end

# Byte-identical twin of MCEM's per-thread cache fan-out — one shared
# implementation (mcem.jl), aliased under the SAEM-side name.
const _saem_thread_caches = _mcem_thread_caches

# Calls `f(k, cache)` for k in 1:n. Under `EnsembleThreads` the items are pulled greedily
# and each task owns one cache slot (`caches[Threads.threadid()]` is unsafe under task
# migration); otherwise they run in order on one cache. `f` must write its result by `k`
# and the caller reduces in index order, so both paths give the same number.
function _saem_foreach_batch(f, dm::DataModel, ll_cache, n::Int, serialization)
    # one thread: the serial path, which builds no new caches
    if serialization isa SciMLBase.EnsembleThreads && Threads.maxthreadid() > 1
        caches = _saem_thread_caches(dm, ll_cache, Threads.maxthreadid())
        _greedy_foreach((k, c) -> f(k, caches[c]), n, length(caches))
    else
        cache = ll_cache isa Vector ? ll_cache[1] : ll_cache
        for k in 1:n
            f(k, cache)
        end
    end
    return nothing
end

# With the automatic number of sweeps one is enough for a chain whose learned proposals replace kernel 3.
_saem_sweeps(kw, state) = haskey(kw, :auto_sweeps) && state isa _SaemixMHState && state.all_learned ? merge(kw, (n_samples = 1,)) : kw

function _saem_sample_batches!(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        batches::AbstractVector{Int},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        sampler,
        turing_kwargs,
        batch_rngs,
        re_names::Vector{Symbol},
        warm_start,
        last_chain_params,
        b_chains,
        effective_n_chains::Int,
        serialization::SciMLBase.EnsembleAlgorithm;
        anneal_sds::NamedTuple = NamedTuple(),
        outer_iter::Int = 1
    )
    isempty(batches) && return nothing
    # RE-free model-function values of the sampled batches, stacked (#406)
    xtab = _batches_refree_table(dm, batch_infos, θ, ll_cache, batches)
    if serialization isa SciMLBase.EnsembleThreads
        caches = _saem_thread_caches(dm, ll_cache, Threads.maxthreadid())
        # Each task owns cache slot `slot`: `caches[Threads.threadid()]` is unsafe under
        # task migration (two tasks may share a slot and race on its buffers).
        _greedy_foreach(length(batches), length(caches)) do k, slot
            bi = batches[k]
            info = batch_infos[bi]
            for c in 1:effective_n_chains
                _, lastp, lastb = _mcem_sample_batch(
                    dm, info, θ, const_cache, caches[slot],
                    sampler, _saem_sweeps(turing_kwargs, last_chain_params[bi][c]), batch_rngs[bi],
                    re_names, warm_start, last_chain_params[bi][c];
                    anneal_sds = anneal_sds, outer_iter = outer_iter, xtab = xtab
                )
                b_chains[bi][c] = lastb
                last_chain_params[bi][c] = lastp
            end
        end
    else
        for bi in batches
            info = batch_infos[bi]
            for c in 1:effective_n_chains
                _, lastp, lastb = _mcem_sample_batch(
                    dm, info, θ, const_cache, ll_cache,
                    sampler, _saem_sweeps(turing_kwargs, last_chain_params[bi][c]), batch_rngs[bi],
                    re_names, warm_start, last_chain_params[bi][c];
                    anneal_sds = anneal_sds, outer_iter = outer_iter, xtab = xtab
                )
                b_chains[bi][c] = lastb
                last_chain_params[bi][c] = lastp
            end
        end
    end
    return nothing
end

@inline function _saem_thread_rngs(rng::AbstractRNG, nthreads::Int)
    return _spawn_child_rngs(rng, nthreads)
end

"""
    SAEM(; optimizer, optim_kwargs, adtype, sampler, turing_kwargs,
           warm_start, verbose, progress, mcmc_steps, q_store_max, q_store_epsilon,
           q_store_min, t0, kappa, maxiters,
           rtol_theta, atol_theta, rtol_Q, atol_Q, consecutive_params,
           convergence_window, suffstats,
           q_from_stats, mstep_closed_form, builtin_stats, builtin_mean,
           resid_var_param, re_cov_params, re_mean_params, ebe_optimizer,
           ebe_optim_kwargs, ebe_adtype, ebe_grad_tol, ebe_multistart_n,
           ebe_multistart_k, ebe_multistart_max_rounds, ebe_multistart_sampling,
           ebe_rescue_on_high_grad, ebe_rescue_multistart_n, ebe_rescue_multistart_k,
           ebe_rescue_max_rounds, ebe_rescue_grad_tol, ebe_rescue_multistart_sampling,
           lb, ub, auto_var_lb, var_lb_value, anneal_to_fixed, anneal_schedule,
           anneal_min_sd, anneal_iters, store_obsLL, obsLL_every, store_diagnostics,
           diagnostics_every, precondition, ...) <: FittingMethod

Stochastic Approximation Expectation-Maximization for random-effects models. SAEM
maintains a stochastic approximation of the sufficient statistics using a decreasing
step-size sequence; the M-step updates the fixed effects via gradient-based optimization
or closed-form updates (when `builtin_stats` is enabled). With
`DataModel(...; likelihood_weights)` the E-step stays unweighted and each individual's
conditional log-likelihood in the Q-function and outcome sufficient statistics is multiplied by
its weight: a weighted complete-data EM, which differs from the weighted marginal likelihood
that `Laplace`/`FOCEI`/`GHQuadrature` maximize.

# Keyword Arguments
- `optimizer`: M-step Optimization.jl optimizer. Defaults to `LBFGS` with backtracking.
- `optim_kwargs::NamedTuple = (; iterations=4, g_abstol=1e-4, f_reltol=0.0, f_abstol=1e-3)`: keyword
  arguments for the M-step `solve`. The defaults cap the inner LBFGS at 4 iterations
  and convergence tolerances (max-norm gradient < 1e-4, improvement of the log-likelihood
  < 1e-3) appropriate for the approximate M-step in SAEM — tight convergence is
  unnecessary since the SA step-size γ already limits how far θ moves. A relative limit would
  stop too early when the outcome is measured in small units, where the log-likelihood is large.
- `adtype`: AD backend for the numeric M-step. Defaults to `AutoForwardDiff()`, whose
  gradient costs one model evaluation per 12 numerically optimized parameters, for each
  sample the M-step averages over (the current chains, or up to `q_store_max` snapshots
  with `mstep_sa_on_params = false`). For network weights this cost grows with the number
  of weights; fewer chains or snapshots and a smaller M-step `maxiters` in `optim_kwargs`
  reduce it. `AutoEnzyme()` (reverse mode, after `using Enzyme`) evaluates the model a
  fixed number of times per gradient whatever the number of parameters; the
  differentiated M-step objectives then run serially, whatever `serialization` is.
  Enzyme does not differentiate SimpleChains networks.
- `sampler`: Sampler for the E-step. Defaults to `SaemixMH(n_learned = 4)` (saemix-style 3-kernel MH
  with proposals learned from the past draws, no Turing overhead). Pass `AdaptiveNoLimitsMH()` (native as well) or a Turing.jl sampler
  such as `MH()` or `NUTS()` (needs `import Turing`).
- `turing_kwargs::NamedTuple = NamedTuple()`: keyword arguments for `Turing.sample`. The
  native samplers `SaemixMH` and `AdaptiveNoLimitsMH` read only its `n_samples`, the number
  of sweeps or steps per E-step. `n_samples` is set from `mcmc_steps` (default 80 for
  samplers other than `SaemixMH`); a value given here is ignored.
- Mini-batching (E-step on a subset of batches per iteration): wrap the method in
  [`MiniBatch`](@ref).
- `warm_start::Bool = true`: initialize the sampler from the previous iteration's modes. With `false` every
  E-step after the first starts a new chain from a prior draw; with `SaemixMH` that chain
  first runs `cold_start_sweeps` (default 50) burn-in sweeps that are discarded, so each
  E-step costs that many sweeps more.
- `verbose::Bool = false`: print per-iteration diagnostics.
- `progress::Bool = true`: show a progress bar.
- `mcmc_steps`: number of MCMC sweeps per E-step. Defaults for `SaemixMH` to one sweep per
  3 random-effect dimensions of the largest batch, `max(1, cld(n_b, 3))`, and to one sweep for a chain whose
  learned proposals have replaced kernel 3; when all individuals share all levels of a second grouping column, only
  the effects that belong to the same individuals count (one sweep runs all kernels), and
  `80` for `AdaptiveNoLimitsMH` and Turing samplers (`MH`, `NUTS`). Override explicitly
  when needed.
- `q_store_max::Int = 50`: ring buffer capacity — maximum number of snapshots retained.
- `q_store_epsilon::Float64 = 1e-10`: weight threshold for the adaptive memory policy.
  After each push, snapshots whose SA weight falls below this value are pruned from the
  oldest end of the buffer (subject to `q_store_min`). The retained weights are
  renormalized to sum to 1 before evaluating Q, so Q is scale-invariant to pruning.
  During the γ=1 stabilization phase all previous snapshots are immediately pruned,
  keeping only the current iteration's sample. Only applies to the numeric Q path;
  if `suffstats` is provided this parameter has no effect (a warning is emitted if set
  to a non-default value).
- `q_store_min::Int = 0`: guaranteed minimum number of retained snapshots. When epsilon
  pruning would reduce the active count below this floor, the most-recent snapshots are
  kept unconditionally regardless of their weight.
- `t0`: burn-in iterations before stochastic approximation averaging begins. Defaults to
  `maxiters ÷ 2` (300 with the default `maxiters=600`). An explicit `t0` that leaves no
  decreasing-step phase (`t0 >= maxiters - sa_burnin_iters - 1` under `:robbins_monro`)
  gives a warning.
- `kappa::Float64 = 0.65`: step-size decay exponent for the Robbins-Monro schedule.
- `maxiters::Int = 600`: maximum number of SAEM iterations.
- `sa_schedule = :robbins_monro`: step-size schedule, `:robbins_monro`, `:two_phase` or
  `:custom`. `sa_burnin_iters::Int = 6` iterations with γ = 0 (no SA update, no M-step) come
  first in every built-in schedule.
- `sa_phase1_iters::Int = 200`, `sa_phase2_kappa::Float64 = -1.0`: `:two_phase` schedule,
  γ = 1 for `sa_phase1_iters` iterations, then `k2^sa_phase2_kappa`. `sa_phase2_kappa` must
  be negative.
- `sa_schedule_fn = nothing`: for `:custom`, a callable `(iter, opts) -> γ ∈ [0, 1]`.
- `n_chains::Int = 1`: MCMC chains per batch and iteration; the draws of all chains enter
  the statistics. `auto_small_n_chains = true` raises `n_chains` so that
  `n_batches * n_chains` reaches `small_n_chain_target::Int = 50`. The default `nothing`
  means `true`, except for models with a numerically integrated ODE (the extra chains
  double the E-step solves without a measured gain there), where it means `false`. Use more chains, for
  example 5, when a random-effect SD on the numeric M-step is weakly identified.
- `sa_anneal_targets = NamedTuple()`, `sa_anneal_schedule = :exponential`,
  `sa_anneal_iters = nothing` (resolves to `t0`, so `t0 = 0` gives no floor), `sa_anneal_alpha::Float64 = 0.95`: decaying
  lower floor on RE variance parameters, starting at `alpha` times the initial value. Empty
  `sa_anneal_targets` detects the targets from the Gaussian random effects.
  `sa_anneal_fn` is reserved; passing any value other than `nothing` throws an error.
- `rtol_theta = 0.0`, `atol_theta = 5e-3`: convergence tolerances on fixed effects
  (transformed scale). A relative tolerance would depend on the units of the data through the
  largest log-parameter. Each coordinate's drift between the two half-window means of the
  last `convergence_window` iterates must satisfy
  `drift ≤ max(atol, rtol * scale, 2 * mc_se)`, where `scale` is the max-abs older-half
  mean (floored at 1) and `mc_se` is the Monte-Carlo standard error of the half-mean
  difference estimated from the window itself — drift indistinguishable from sampling
  noise passes. Set both tolerances to `0` to disable early stopping.
- `rtol_Q = 1e-3`, `atol_Q = 1e-4`: same windowed drift test applied to the Q-function
  history; any non-finite Q in the window fails the check.
- `consecutive_params::Int = 4`: consecutive iterations on which both the θ and the Q
  drift tests must pass before the fit stops early. A fit also stops early when a check of
  the likelihood score at the mean of the last `h = convergence_window ÷ 2` iterates puts them
  close to the maximum, and with them the mean of the iterates `3h` iterations earlier; it runs
  at the end of stabilization and `h`, `2h`, `4h`, ... iterations later (iterations 307, 331,
  356, 406 and 506 by default). A terminal phase follows, up to `convergence_window` more iterations after
  the drift tests and `convergence_window + h` after the check (fewer if `maxiters` is reached),
  with step size `γ_j = 1/j`, where `j` starts at `⌈1/γ⌉` for the `γ` of the iteration at which
  the tests passed. The fit returns the last iterate.
- `convergence_window::Int = 50`: window length (≥ 4; compared halves have length
  `convergence_window ÷ 2`) for the drift tests and the check. The window collects only
  post-stabilization iterates (after burn-in plus `t0` for `:robbins_monro`, after
  phase 1 for `:two_phase`) outside any active SA-anneal clamp and, with `anneal_to_fixed`,
  after `anneal_iters`. The check can first pass in the first such iteration and the drift
  tests after `convergence_window + consecutive_params - 1`; the terminal phase follows (the
  earliest stop is at iteration 382 by default).
- `suffstats`: custom sufficient statistics function, or `nothing` to use the built-in. It
  receives the `DataModel` and must apply `get_weights(dm)` itself; it cannot be combined
  with `likelihood_weights` (nor can `q_from_stats` or `mstep_closed_form`). With
  `likelihood_weights` the E-step stays unweighted and the weights enter the M-step, the
  centering shift and the Louis information (a weighted complete-data EM); see the
  data-model documentation.
- `q_from_stats`: custom Q-function from sufficient statistics, or `nothing`.
- `mstep_closed_form`: custom closed-form M-step function, or `nothing`.
- `builtin_stats = :auto`: closed-form M-step from built-in sufficient statistics.
  `:auto` infers the eligible blocks from the model, `:closed_form` (alias `:gaussian_re`)
  uses the maps below without inference, and `:none` optimizes every free parameter
  numerically. Routing is hybrid: parameters that are not eligible stay on the numeric
  M-step. The statistics of a multivariate normal RE (mean and covariance) are averaged with
  an SA step of at most 0.1, also while γ = 1: resetting a full covariance to the moments of
  one draw per subject drove its correlation to the rank-1 boundary. A full covariance on the
  numeric M-step has the same limit if the rescaling below applies to it. For all other REs the step is at most `clamp(n / 1000, 0.3, 1)`, with `n` the number of RE
  levels times chains, so that a weakly identified SD does not collapse. After each M-step
  the deviations of a (multivariate) normal or log-normal RE from its mean and its SD or
  covariance are rescaled jointly by a factor chosen from the outcome log-likelihood
  (parameter expansion, Lavielle and Meza 2007), so that an SD that starts too small can grow.
  While γ = 1, the numeric M-step also moves the mean of a (multivariate) normal or log-normal RE
  together with its draws (location step), so `optimizer` and `adtype` are used in these
  iterations even if every update is closed-form. A mean with finite bounds is not moved.
- `builtin_mean = :none`: `:glm` adds a numerical generalized-linear sub-step for the
  outcome fixed effects that are not residual, RE-covariance or RE-mean targets. `:none`
  leaves them to the closed-form or numeric M-step.
- `resid_var_param::Symbol = :σ`: fixed-effect name for the residual standard deviation.
- `re_cov_params::NamedTuple = NamedTuple()`: mapping of RE name to covariance parameter.
- `re_mean_params::NamedTuple = NamedTuple()`: mapping of RE name to mean parameter.
- `ebe_optimizer`, `ebe_optim_kwargs`, `ebe_adtype`, `ebe_grad_tol`: EBE inner optimizer.
  After the fit, a warning names scalar random effects with a shrinkage above 90 %.
- `ebe_multistart_n`, `ebe_multistart_k` (default 1), `ebe_multistart_max_rounds`,
  `ebe_multistart_sampling`: multistart settings for EBE mode computation.
- `ebe_rescue_on_high_grad` (default `false`), `ebe_rescue_*`: rescue multistart settings
  when an EBE mode has a high gradient norm. Disabled by default.
- `lb`, `ub`: bounds on the transformed fixed-effect scale, or `nothing`. They apply to the
  numeric M-step only, not to closed-form updates (use `builtin_stats = :none` for those).
  A finite bound on a fixed effect disables the automatic centering of that fixed effect.
- `auto_var_lb::Bool = true`, `var_lb_value::Float64 = 1e-5`: lower bound on the natural
  scale for variance and SD parameters. The effective bound is
  `min(var_lb_value, anneal_min_sd)`, so raising the floor needs both values raised. The default
  goes down to 1 % of the smallest start value of these parameters (outcomes in small units).
- `anneal_to_fixed = ()`, `anneal_schedule = :exponential`, `anneal_min_sd = 1e-5`,
  `anneal_iters = nothing`: shrink the prior SD of the named random effects over iterations
  `1:anneal_iters` and keep the final SD afterwards. `:exponential` and `:linear` end at
  `anneal_min_sd`; `:gamma` keeps the start SD for `iter ≤ tg = min(t0, anneal_iters ÷ 2)`
  and then decays as `sd0 * (iter - tg)^(-kappa)`, floored at `anneal_min_sd`, so it ends at
  `sd0 * (anneal_iters - tg)^(-kappa)`. `anneal_iters = nothing` resolves to `maxiters ÷ 2`.
  The drift stopping test uses only iterations after `anneal_iters`.
- `store_obsLL::Bool = false`, `obsLL_every::Int = 1`: store the observed-data
  log-likelihood every `obsLL_every`-th iteration in the diagnostics. `obsLL_every` also
  sets how often the value is computed for `verbose` and the progress bar (one extra pass
  over the data).
- `store_diagnostics::Bool = false`, `diagnostics_every::Int = 1`: store the transformed
  parameter vector every `diagnostics_every`-th iteration (`θ_hist`), as used by
  [`plot_em_trajectories`](@ref).
- `precondition::Bool = true`: optimize the scaled offset `z` with
  `θ_transformed = θ0 + s .* z`, so every fit starts at `z = 0` and no coordinate can be
  frozen by an unlucky starting value. `s` is 1 for any coordinate already in log/logit
  space and `max(abs(θ0), 1)` for a genuinely natural-scale `:identity` coordinate. Set
  `false` to optimize the transformed vector directly. Note that with preconditioning on, the
  optimizer object behind [`get_raw`](@ref) works in `z`; [`get_params`](@ref) always returns
  the usual scales.
- `mstep_sa_on_params::Bool = true`: if `true`, the numerical M-step uses only the
  current iteration's random-effect samples (not the ring buffer) as the objective,
  and applies a Robbins-Monro parameter update
  `θ_new = θ_old + γ*(θ̂ − θ_old)` rather than setting `θ_new = θ̂` directly. The SDs of
  normal and log-normal outcomes, e.g. of a combined error model, average their variances
  with a step of at most 0.3, so that they do not collapse to zero (not with
  `builtin_mean = :glm`).
  Works with any sampler; see `max_estep_retries` for robustness against non-finite
  objectives early in training. Set to `false` to revert to the ring-buffer M-step.
- `max_estep_retries::Int = 3`: when `mstep_sa_on_params=true`, maximum number of
  additional E-step rounds to attempt when one or more batches produce a non-finite
  log-likelihood at the current RE sample. Each retry re-runs the MCMC sampler for
  the offending batches only (using `retry_mcmc_steps` steps), then overwrites the
  capacity-1 ring buffer slot. If all retries are exhausted the M-step is skipped for
  that iteration (existing behavior). Has no effect when `mstep_sa_on_params=false`.
- `retry_mcmc_steps::Int = 1`: number of MCMC steps per retry attempt. Kept small
  (default 1) since the goal is merely to escape the bad RE value, not to fully mix.
- `louis = :deferred`: observed Fisher information for Wald UQ, estimated with Louis'
  identity (Louis 1982) from posterior draws of the random effects.
  `compute_uq(res; method = :wald)` uses it in place of the FOCEI/Laplace marginal Hessian
  (diagnostic `approximation_method = :louis`); an explicit `re_approx`,
  `re_approx_method`, `constants` or `constants_re` in `compute_uq` selects the marginal
  Hessian again. Values:
  - `:deferred` (default): the `:posterior` phase below runs at the first such
    `compute_uq` call instead of in the fit, from copies of the fit's final chains and
    random-number streams, so it gives bitwise the information of `:posterior`; the result is
    cached in the fit. Until then `get_notes(res).louis.status` is `:deferred`. A fit with
    `store_data_model = false` needs `compute_uq(res; dm)` with the fitted data (other data:
    marginal Hessian, with a warning). `save_fit` does not keep the deferred state, and
    `converged` is decided as with `louis = false`.
  - `:posterior`: a post-fit phase of `louis_draws` iterations, the stochastic
    approximation of the information of Kuhn and Lavielle (2005). θ is frozen at the
    estimate, copies of the last chains continue with forked per-batch random-number
    generators (no new burn-in), and the Louis integrand of every iteration enters an
    equal-weight average. Since θ is fixed, each chain runs in one call of the fit's
    `sampler` per batch (`louis_draws` E-steps of the same length as in the fit, the last
    step of each kept), so a Turing sampler is set up once per batch and chain. This
    resembles nlmixr2's `covMethod = "sa"` without claiming identical numerics. The phase is decoupled from the cooling schedule: averaging with
    the step sizes γ_k of the parameter updates would leave an effective sample size of
    about 22 iterations at `maxiters = 600` under the default schedule, and about 76 or 51
    at the earliest early stop by the score check (iteration 382) or the drift tests
    (iteration 409), too few for the score cross-products.
  - `:online`: equal-weight averaging over the decreasing-step iterations of the fit itself,
    at no extra cost (resembles nlmixr2's `covMethod = "fim"`). With fewer than 20 such
    iterations no information is stored and `compute_uq` falls back to the marginal Hessian
    with a warning.
  - `false`: no Louis information; Wald UQ uses the marginal Hessian. Under `MiniBatch` it also leaves out the
    convergence check described below, and the fit is then always marked as not converged.
  With `:posterior` the draws also decide on `converged`: their mean score and the
  information give the distance of the estimate from the maximum of the likelihood in
  standard errors (`get_notes(res).score_check`). A fit that ran to `maxiters` is converged
  when this distance is small, and a fit that stopped early is not when it is large. With
  `:deferred`, `:online` and `false` a sample of 50 E-steps, which is not stored, serves the
  same purpose.
  The limits are stricter for a random-effect spread without a scale step.
  Louis draws no random numbers from the fit's streams, so the estimates are bitwise
  identical for every value. No information is stored under `MiniBatch` or
  `anneal_to_fixed`. A fit restored with `load_fit` keeps `get_notes(res).louis`, but Wald
  UQ of a restored SAEM fit needs a refit (`load_fit` does not keep the method options).
  `get_notes(res).louis` also stores a batch-means estimate of the Monte Carlo error of
  the Louis standard errors under `:posterior` (`se_mc`, `se_mc_rel`); when a relative error
  exceeds 10 %, `compute_uq` warns and falls back to the marginal Hessian. Standard errors
  with an estimated error of 5 to 10 % are compared with the curvature of the Laplace
  marginal likelihood (`curvature`); a difference above 15 % has the same effect. The error
  is large for the SD of a random effect with few levels.
- `louis_draws::Int = 500`: E-step iterations of the `:posterior` (and `:deferred`) phase, and of
  the convergence check with `louis = :deferred`, `false` or `:online` when the spread of a random
  effect has no full scale step.
- `laplace_finish::Bool = false`: `true` ends with a [`Laplace`](@ref) fit from the SAEM estimate. Monte Carlo
  noise leaves SAEM short of the maximum along flat directions. The Laplace estimate is kept if the
  marginal likelihood, sampled with the same random numbers at both estimates, is not lower;
  otherwise the SAEM estimate stays. The fit also counts as converged if the Laplace fit converged and its
  sampled -2 log-likelihood is at most 1 above that of the SAEM estimate; both values are in
  `get_notes(res).laplace_finish`. Skipped for mini-batches, conditional-likelihood weights,
  `suffstats`, `anneal_to_fixed`, `MixtureModel` and simplex-valued random effects and more than 200 free parameters.
- `location_step = :optimize`: how the location step (see the documentation page) finds the shift of the means in a model
  whose other updates all have a closed form. `:newton` takes one damped Newton step per iteration instead of a numeric
  optimization, which needs fewer passes over the data. Other models, and those with more than 12 shifted means, always optimize.
- `refinements`: symbols of the parts below. All but `:mixture_start` are on by default and change seeded results; leave one out to switch it
  off, `refinements = ()` for all of them. The learned proposals and the shift between grouping levels belong to the
  sampler: `sampler = SaemixMH(level_shift = false)` has neither.
  - `:nested_sums`: the automatic centering also finds a fixed effect in nested sums and products, as in
    `a * exp(η + κ)` or `(a + η) + κ`.
  - `:mixtures`: closed-form updates for `MixtureModel` random effects with `Normal` or `LogNormal` components.
  - `:mixture_start` (off by default, needs `:mixtures`): start values for these mixtures from a [`Laplace`](@ref) fit
    with equal components and a few EM steps on draws from it.
  - `:small_units`: the default lower bound of the SDs follows small start values, and the default tolerances do not depend
    on the unit of the outcome (without it `rtol_theta = 1e-3`, `atol_theta = 1e-4`, `f_reltol = 1e-6` and `f_abstol = 0`).
  - `:curvature_guard`: rejected trial points stay out of the curvature that the numeric M-step carries to the next
    iteration, and a matrix that is not positive definite is dropped.
  - `:curvature`: that curvature is also carried above 12 parameters, and from the 20th M-step on only.
  - `:step_limit`: a parameter that the data do not determine cannot run off. A move of more than 1 on the transformed scale
    (on the `:identity` scale of more than `max(1, |θ|)`, unless the parameter stands inside `exp`) in one numeric M-step is taken back if the M-step objective (a log-likelihood) is less than 0.1 worse without it
    and not worse than at the start of the M-step.
"""
struct SAEM{O, K, A, SO, L, U} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    saem::SO
    lb::L
    ub::U
    precondition::Bool
end

const _EM_REFINEMENTS = (:nested_sums, :mixtures, :mixture_start, :small_units, :curvature_guard, :curvature, :step_limit)
const _EM_REFINEMENTS_ON = filter(!=(:mixture_start), _EM_REFINEMENTS)    # the default of SAEM; no estimator runs another one by default
const _MCEM_REFINEMENTS_ON = (:nested_sums, :mixtures)    # the others gained no good fits with MCEM (#753)
_em_names(x) = x isa Union{Symbol, AbstractString} ? [Symbol(x)] : Symbol[Symbol(s) for s in x]
_em_has(x, name::Symbol) = name in _em_names(x)
function _em_refinements(label, x)
    names = _em_names(x)
    issubset(names, _EM_REFINEMENTS) ||
        throw(ArgumentError("$label: refinements must contain only $(join(repr.(_EM_REFINEMENTS), ", ")). Got: $(repr(x))"))
    return names
end

function SAEM(;
        refinements = _EM_REFINEMENTS_ON,
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        optim_kwargs = _em_has(refinements, :small_units) ?
            (; iterations = 4, g_abstol = 1.0e-4, f_reltol = 0.0, f_abstol = 1.0e-3) :
            (; iterations = 4, g_abstol = 1.0e-4, f_reltol = 1.0e-6, f_abstol = 0.0),
        adtype = Optimization.AutoForwardDiff(),
        sampler = SaemixMH(n_learned = 4),
        turing_kwargs = NamedTuple(),
        warm_start = true,
        verbose = false,
        progress = true,
        mcmc_steps = nothing,
        q_store_max::Int = 50,
        q_store_epsilon::Real = 1.0e-10,
        q_store_min::Int = 0,
        maxiters = 600,
        t0 = nothing,
        kappa = 0.65,
        rtol_theta = _em_has(refinements, :small_units) ? 0.0 : 1.0e-3,
        atol_theta = _em_has(refinements, :small_units) ? 5.0e-3 : 1.0e-4,
        rtol_Q = 1.0e-3,
        atol_Q = 1.0e-4,
        consecutive_params = 4,
        convergence_window::Int = 50,
        suffstats = nothing,
        q_from_stats = nothing,
        mstep_closed_form = nothing,
        builtin_stats = :auto,
        builtin_mean = :none,
        resid_var_param = :σ,
        re_cov_params = NamedTuple(),
        re_mean_params = NamedTuple(),
        ebe_optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        ebe_optim_kwargs = NamedTuple(),
        ebe_adtype = Optimization.AutoForwardDiff(),
        ebe_grad_tol = :auto,
        ebe_multistart_n = 50,
        ebe_multistart_k = 1,
        ebe_multistart_max_rounds = 5,
        ebe_multistart_sampling = :lhs,
        ebe_rescue_on_high_grad = false,
        ebe_rescue_multistart_n = 128,
        ebe_rescue_multistart_k = 32,
        ebe_rescue_max_rounds = 8,
        ebe_rescue_grad_tol = ebe_grad_tol,
        ebe_rescue_multistart_sampling = ebe_multistart_sampling,
        lb = nothing,
        ub = nothing,
        anneal_to_fixed = (),
        anneal_schedule = :exponential,
        anneal_min_sd = 1.0e-5,
        anneal_iters::Union{Nothing, Integer} = nothing,
        mstep_sa_on_params::Bool = true,
        sa_schedule::Union{Symbol, AbstractString} = :robbins_monro,
        sa_burnin_iters::Int = 6,
        sa_phase1_iters::Int = 200,
        sa_phase2_kappa::Real = -1.0,
        sa_schedule_fn = nothing,
        n_chains::Int = 1,
        auto_small_n_chains::Union{Nothing, Bool} = nothing,
        small_n_chain_target::Int = 50,
        sa_anneal_targets::Union{NamedTuple, AbstractDict} = NamedTuple(),
        sa_anneal_schedule::Union{Symbol, AbstractString} = :exponential,
        sa_anneal_iters = nothing,
        sa_anneal_alpha::Real = 0.95,
        sa_anneal_fn = nothing,
        auto_var_lb::Bool = true,
        var_lb_value::Real = 1.0e-5,
        max_estep_retries::Int = 3,
        retry_mcmc_steps::Int = 1,
        store_obsLL::Bool = false,
        obsLL_every::Int = 1,
        store_diagnostics::Bool = false,
        diagnostics_every::Int = 1,
        precondition::Bool = true,
        louis::Union{Bool, Symbol} = :deferred,
        louis_draws::Int = _LOUIS_DRAWS,
        laplace_finish::Bool = false,
        location_step::Union{Symbol, AbstractString} = :optimize
    )
    refinements = _em_refinements("SAEM", refinements)
    location_step = _as_symbol(location_step)
    location_step in (:optimize, :newton) ||
        throw(ArgumentError("SAEM: location_step must be :optimize or :newton. Got: $(repr(location_step))"))
    q_store_epsilon = Float64(q_store_epsilon)
    sa_phase2_kappa = Float64(sa_phase2_kappa)
    sa_anneal_alpha = Float64(sa_anneal_alpha)
    var_lb_value = Float64(var_lb_value)
    sa_schedule = _as_symbol(sa_schedule)
    ebe_multistart_sampling = _as_symbol(ebe_multistart_sampling)
    builtin_stats = _as_symbol(builtin_stats)
    builtin_mean = _as_symbol(builtin_mean)
    sa_anneal_schedule = _as_symbol(sa_anneal_schedule)
    anneal_schedule = _as_symbol(anneal_schedule)
    resid_var_param = _as_symbol(resid_var_param)
    optim_kwargs = _optim_kwargs_nt("SAEM", optim_kwargs)
    turing_kwargs = _as_namedtuple(turing_kwargs)
    ebe_optim_kwargs = _as_namedtuple(ebe_optim_kwargs)
    # Values name a fixed effect, so a dict spelling brings them in as strings.
    re_cov_params = map(_as_symbol, _as_namedtuple(re_cov_params))
    re_mean_params = map(_as_symbol, _as_namedtuple(re_mean_params))
    sa_anneal_targets = _as_namedtuple(sa_anneal_targets)
    q_store_max >= 1 ||
        error("SAEM: q_store_max must be ≥ 1. Got: $q_store_max")
    0 <= q_store_min <= q_store_max ||
        error("SAEM: q_store_min must satisfy 0 ≤ q_store_min ≤ q_store_max. Got: q_store_min=$q_store_min, q_store_max=$q_store_max")
    0 < q_store_epsilon < 1 ||
        error("SAEM: q_store_epsilon must be in (0, 1). Got: $q_store_epsilon")
    if suffstats !== nothing && q_store_epsilon != 1.0e-10
        @warn "SAEM: q_store_epsilon has no effect when suffstats is provided. The adaptive Q memory policy only applies to the numeric Q path."
    end
    max_estep_retries >= 0 ||
        error("SAEM: max_estep_retries must be ≥ 0. Got: $max_estep_retries")
    retry_mcmc_steps >= 1 ||
        error("SAEM: retry_mcmc_steps must be ≥ 1. Got: $retry_mcmc_steps")
    obsLL_every >= 1 ||
        error("SAEM: obsLL_every must be ≥ 1. Got: $obsLL_every")
    diagnostics_every >= 1 ||
        error("SAEM: diagnostics_every must be ≥ 1. Got: $diagnostics_every")
    louis = _louis_mode("SAEM", louis, louis_draws)
    convergence_window >= 4 ||
        error("SAEM: convergence_window must be ≥ 4. Got: $convergence_window")
    maxiters >= 1 ||
        error("SAEM: maxiters must be ≥ 1. Got: $maxiters")
    consecutive_params >= 1 ||
        error("SAEM: consecutive_params must be ≥ 1. Got: $consecutive_params")
    n_chains >= 1 ||
        error("SAEM: n_chains must be ≥ 1. Got: $n_chains")
    kappa > 0 ||
        error("SAEM: kappa must be > 0. Got: $kappa")
    sa_burnin_iters >= 0 ||
        error("SAEM: sa_burnin_iters must be ≥ 0. Got: $sa_burnin_iters")
    sa_phase1_iters >= 0 ||
        error("SAEM: sa_phase1_iters must be ≥ 0. Got: $sa_phase1_iters")
    isnothing(t0) || t0 >= 0 ||
        error("SAEM: t0 must be ≥ 0. Got: $t0")
    isnothing(mcmc_steps) || mcmc_steps >= 1 ||
        error("SAEM: mcmc_steps must be ≥ 1. Got: $mcmc_steps")
    _check_turing_kwargs("SAEM", turing_kwargs)
    _em_check_options(
        "SAEM", builtin_stats, maxiters, convergence_window, 50;
        rtol_theta, atol_theta, rtol_Q, atol_Q
    )
    builtin_mean in (:none, :glm) ||
        throw(ArgumentError("SAEM: builtin_mean must be :none or :glm. Got: $(repr(builtin_mean))"))
    _em_check_sampler("SAEM", sampler)
    sa_schedule in (:robbins_monro, :two_phase, :custom) ||
        error("SAEM: sa_schedule must be :robbins_monro, :two_phase or :custom. Got: :$sa_schedule")
    sa_schedule !== :custom || sa_schedule_fn !== nothing ||
        error("SAEM: sa_schedule=:custom requires sa_schedule_fn.")
    # γ = k^sa_phase2_kappa with k ≥ 1, so only a negative exponent decays; anything else
    # is clamped to a constant step, which is not a stochastic-approximation schedule.
    isfinite(sa_phase2_kappa) && sa_phase2_kappa < 0 ||
        error("SAEM: sa_phase2_kappa must be a finite negative number. Got: $sa_phase2_kappa")
    small_n_chain_target >= 1 ||
        error("SAEM: small_n_chain_target must be ≥ 1. Got: $small_n_chain_target")
    anneal_min_sd > 0 ||
        error("SAEM: anneal_min_sd must be > 0. Got: $anneal_min_sd")
    var_lb_value > 0 ||
        error("SAEM: var_lb_value must be > 0. Got: $var_lb_value")
    # 0 is the documented way to disable the annealing floor entirely.
    isfinite(sa_anneal_alpha) && 0 <= sa_anneal_alpha <= 1 ||
        error("SAEM: sa_anneal_alpha must be in [0, 1]. Got: $sa_anneal_alpha")
    sa_anneal_schedule in (:exponential, :linear) ||
        error("SAEM: sa_anneal_schedule must be :exponential or :linear. Got: :$sa_anneal_schedule")
    isnothing(sa_anneal_iters) || sa_anneal_iters >= 1 ||
        error("SAEM: sa_anneal_iters must be ≥ 1. Got: $sa_anneal_iters")
    isnothing(sa_anneal_fn) ||
        error("SAEM: sa_anneal_fn is reserved for future use and is not active; passing it would silently do nothing.")
    resolved_t0 = isnothing(t0) ? (maxiters ÷ 2) : t0
    # Under :robbins_monro the last iteration has γ = 0, so fewer than two iterations after
    # burn-in plus t0 leave no decreasing-step phase (#581). maxiters <= sa_burnin_iters
    # is warned about at fit time.
    !isnothing(t0) && sa_schedule === :robbins_monro && maxiters > sa_burnin_iters &&
        maxiters - sa_burnin_iters - t0 <= 1 &&
        @warn "SAEM: t0 = $t0 >= maxiters - sa_burnin_iters - 1 = $(maxiters - sa_burnin_iters - 1), so there is no decreasing-step phase and the estimate is a single γ = 1 iterate without stochastic-approximation averaging. Lower t0 or raise maxiters."
    resolved_sa_anneal_iters = isnothing(sa_anneal_iters) ? resolved_t0 : sa_anneal_iters
    resolved_anneal_iters = isnothing(anneal_iters) ? max(1, maxiters ÷ 2) : Int(anneal_iters)
    1 <= resolved_anneal_iters <= max(1, maxiters) || throw(
        ArgumentError("SAEM: anneal_iters must be in 1:maxiters ($(maxiters)). Got: $(resolved_anneal_iters)")
    )
    ebe_rescue = EBERescueOptions(
        ebe_rescue_on_high_grad, ebe_rescue_multistart_n, ebe_rescue_multistart_k,
        ebe_rescue_max_rounds, ebe_rescue_grad_tol, ebe_rescue_multistart_sampling
    )
    # SaemixMH default 0 = automatic: resolved at fit time from the RE batch dimension
    resolved_mcmc_steps = isnothing(mcmc_steps) ? (sampler isa SaemixMH ? 0 : 80) :
        mcmc_steps
    saem = SAEMOptions(
        sampler, turing_kwargs, :all, warm_start, verbose, progress,
        resolved_mcmc_steps, q_store_max, q_store_epsilon, q_store_min, resolved_t0, Float64(kappa),
        maxiters, Float64(rtol_theta), Float64(atol_theta), Float64(rtol_Q), Float64(atol_Q),
        consecutive_params,
        convergence_window,
        suffstats, q_from_stats, mstep_closed_form,
        builtin_stats, builtin_mean, resid_var_param, re_cov_params, re_mean_params,
        ebe_optimizer, ebe_optim_kwargs, ebe_adtype, ebe_grad_tol,
        ebe_multistart_n, ebe_multistart_k, ebe_multistart_max_rounds,
        ebe_multistart_sampling,
        ebe_rescue,
        anneal_to_fixed, anneal_schedule, anneal_min_sd, resolved_anneal_iters, mstep_sa_on_params,
        sa_schedule, sa_burnin_iters, sa_phase1_iters, sa_phase2_kappa, sa_schedule_fn,
        n_chains, auto_small_n_chains, small_n_chain_target,
        sa_anneal_targets, sa_anneal_schedule, resolved_sa_anneal_iters, sa_anneal_alpha,
        sa_anneal_fn,
        auto_var_lb, var_lb_value, max_estep_retries, retry_mcmc_steps,
        store_obsLL, obsLL_every, store_diagnostics, diagnostics_every, louis, louis_draws, laplace_finish,
        refinements, location_step
    )
    return SAEM(optimizer, optim_kwargs, _normalize_adtype(adtype), saem, lb, ub, precondition)
end

"""
    SAEMMAP(; kwargs...) <: FittingMethod

Prior-aware [`SAEM`](@ref): estimates the mode of the marginal posterior of the fixed
effects, `argmax_θ log p(y | θ) + log p(θ)`, with the fixed-effect priors declared in
`@fixedEffects`. Takes the same keyword arguments as [`SAEM`](@ref) and requires priors on
at least one free fixed effect, like [`MAP`](@ref).

The E-step is unchanged; the log-prior is added once to the M-step objective, on the natural
(untransformed) scale with no Jacobian, as in [`MAP`](@ref). Closed-form M-step updates
ignore the prior, so parameters with a prior are updated numerically; the others keep them. The reported objective,
`get_loglikelihood` and information criteria exclude the prior; `get_notes(res).log_prior`
holds the log-prior at the estimate. Wald UQ adds the curvature of the log-prior to the
information (posterior-mode standard errors). User `suffstats`, `q_from_stats` and
`mstep_closed_form` are rejected. Under [`MiniBatch`](@ref) the log-prior is not scaled.
"""
struct SAEMMAP{O, K, A, SO, L, U} <: FittingMethod
    optimizer::O
    optim_kwargs::K
    adtype::A
    saem::SO
    lb::L
    ub::U
    precondition::Bool
end

SAEMMAP(; kwargs...) = _as_map_method(SAEMMAP, SAEM(; kwargs...))

const _SAEMLike = Union{SAEM, SAEMMAP}
_is_em_map(::SAEMMAP) = true
_em_nested_sums(m::_SAEMLike) = :nested_sums in m.saem.refinements

# SAEMResult is a StandardOptimizationResult{:saem} alias (see common.jl).

function get_closed_form_mstep_used(res::SAEMResult)
    notes = res.notes
    if notes isa NamedTuple && hasproperty(notes, :closed_form_mstep_used)
        return Bool(getproperty(notes, :closed_form_mstep_used))
    end
    return false
end

mutable struct _SAEMDiagnostics{T}
    θ_hist::Vector{AbstractVector{T}}
    Q_hist::Vector{T}
    dθ_abs::Vector{T}
    dθ_rel::Vector{T}
    dQ_abs::Vector{T}
    dQ_rel::Vector{T}
    drift_θ::Vector{T}
    drift_Q::Vector{T}
    gamma::Vector{T}
    batches::Vector{Vector{Int}}
    schedule_phase::Vector{Symbol}
    n_chains_used::Vector{Int}
    anneal_active::Vector{Bool}
    obsLL_hist::Vector{T}
end

const _EM_BUILTIN_STATS = (:auto, :closed_form, :gaussian_re, :none)

# Constructor checks shared by SAEM and MCEM (#469).
function _em_check_options(label, builtin_stats, maxiters, convergence_window, default_window; tols...)
    builtin_stats in _EM_BUILTIN_STATS ||
        throw(ArgumentError("$label: builtin_stats must be one of $(join(repr.(_EM_BUILTIN_STATS), ", ")). Got: $(repr(builtin_stats))"))
    for (k, v) in pairs(tols)
        # Inf is allowed: it makes the drift test always pass
        (v isa Real && !isnan(v) && v >= 0) ||
            throw(ArgumentError("$label: $k must be a number ≥ 0. Got: $(repr(v))"))
    end
    # the default window with a short maxiters is a common, deliberate setting
    convergence_window != default_window && convergence_window > maxiters &&
        @warn "$label: convergence_window = $convergence_window exceeds maxiters = $maxiters, so the fit cannot stop early."
    return nothing
end

# Native samplers, or a Turing sampler once NoLimitsTuringExt is loaded.
function _em_check_sampler(label, sampler)
    sampler isa Union{SaemixMH, AdaptiveNoLimitsMH} && return nothing
    ext = Base.get_extension(@__MODULE__, :NoLimitsTuringExt)
    ext !== nothing && sampler isa ext.Turing.AbstractMCMC.AbstractSampler && return nothing
    throw(ArgumentError("$label: sampler must be SaemixMH(), AdaptiveNoLimitsMH() or a Turing.jl sampler such as MH() or NUTS() (requires `using Turing`). Got: $(repr(sampler))"))
end

# Fit-start check of the user parameter maps against the model (#469).
function _saem_check_param_maps(dm::DataModel, saem::SAEMOptions, label::String)
    fixed = get_names(get_fixed(get_model(dm)))
    re_model = get_random(get_model(dm))
    re_names = get_re_names(re_model)
    function check_fixed(opt, target)
        for s in _saem_collect_target_symbols!(Symbol[], target)
            s in fixed ||
                throw(ArgumentError("$label: $opt = :$s is not a fixed effect. Fixed effects: $(join(fixed, ", "))."))
        end
        return nothing
    end
    for (opt, nt) in (("re_cov_params", saem.re_cov_params), ("re_mean_params", saem.re_mean_params))
        for (re, target) in pairs(nt)
            re in re_names ||
                throw(ArgumentError("$label: $opt has key :$re, which is not a random effect. Random effects: $(join(re_names, ", "))."))
            check_fixed("$opt.$re", target)
        end
    end
    # A mean target must enter the RE distribution's mean argument.
    dists = get_re_dist_exprs(re_model)
    for (re, target) in pairs(saem.re_mean_params)
        hasproperty(dists, re) || continue
        ex = getproperty(dists, re)
        (ex isa Expr && ex.head === :call && length(ex.args) >= 2) || continue
        syms = Set(_saem_collect_target_symbols!(Symbol[], target))
        _saem_expr_has_fixed_symbol(ex.args[2], syms) ||
            @warn "$label: re_mean_params.$re = $(repr(target)) does not appear in the mean of $re's distribution ($(ex.args[2])); its closed-form update is then not a mean estimate."
    end
    rv = saem.resid_var_param
    rv isa NamedTuple ? check_fixed("resid_var_param", rv) :
        (rv === :σ || check_fixed("resid_var_param", rv))
    for k in keys(saem.sa_anneal_targets)
        k in fixed ||
            throw(ArgumentError("$label: sa_anneal_targets has key :$k, which is not a fixed effect. Fixed effects: $(join(fixed, ", "))."))
    end
    return nothing
end

@inline function _saem_normalize_builtin_stats_mode(mode)
    mode == :gaussian_re && return :closed_form
    return mode
end

@inline function _saem_gamma(t::Int, t0::Int, kappa::Float64)
    t <= t0 && return 1.0
    return (t - t0)^(-kappa)
end

function _saem_gamma_schedule(iter::Int, opts::SAEMOptions)
    if opts.sa_schedule === :custom
        γ = opts.sa_schedule_fn(iter, opts)
        # γ weights the new sufficient statistics against the stored ones; outside [0, 1]
        # it amplifies Monte-Carlo noise instead of averaging it away (#229).
        (γ isa Real && isfinite(γ) && 0 <= γ <= 1) ||
            error("SAEM: sa_schedule_fn returned $(repr(γ)) at iteration $iter; it must be a finite number in [0, 1].")
        return Float64(γ)
    end
    if opts.sa_schedule === :robbins_monro
        iter <= opts.sa_burnin_iters && return 0.0
        iter <= opts.sa_burnin_iters + opts.t0 && return 1.0
        phase3_total = opts.maxiters - opts.sa_burnin_iters - opts.t0
        phase3_total <= 0 && return 0.0
        k3 = iter - opts.sa_burnin_iters - opts.t0
        k3 >= phase3_total && return 0.0
        return ((phase3_total - k3) / phase3_total)^opts.kappa
    else  # :two_phase
        iter <= opts.sa_burnin_iters && return 0.0
        iter <= opts.sa_burnin_iters + opts.sa_phase1_iters && return 1.0
        k2 = iter - opts.sa_burnin_iters - opts.sa_phase1_iters
        return clamp(Float64(k2)^opts.sa_phase2_kappa, 0.0, 1.0)
    end
end

function _saem_schedule_phase(iter::Int, opts::SAEMOptions)
    opts.sa_schedule === :custom && return :custom
    if opts.sa_schedule === :robbins_monro
        iter <= opts.sa_burnin_iters && return :burnin
        iter <= opts.sa_burnin_iters + opts.t0 && return :robbins_monro
        return :robbins_monro_decay
    else  # :two_phase
        iter <= opts.sa_burnin_iters && return :burnin
        iter <= opts.sa_burnin_iters + opts.sa_phase1_iters && return :phase1
        return :phase2
    end
end

function _saem_past_stabilization_phase(iter::Int, opts::SAEMOptions)
    opts.sa_schedule === :custom && return iter > 1
    if opts.sa_schedule === :robbins_monro
        return iter > opts.sa_burnin_iters + opts.t0
    else  # :two_phase
        return iter > opts.sa_burnin_iters + opts.sa_phase1_iters
    end
end

# `nothing`: no automatic chain increase when the model integrates an ODE numerically (#684), and none
# for the Newton form and stepwise covariates: their number of chains was chosen for numerical solutions.
_saem_resolve_auto_chains(auto::Bool, ::DataModel) = auto
function _saem_resolve_auto_chains(::Nothing, dm::DataModel)
    model = get_model(dm)
    de = get_de(model)
    de === nothing && return true
    _cf_is_whole(get_closed_form_plan(dm)) || return false
    plan = _cf_plan(get_de_states(de), get_de_lines(de), get_de_signals(de))     # without stepwise covariates
    return _cf_is_whole(plan) && (plan.mode !== :newton || get_solver_config(model).closed_form === :all)
end

function _saem_effective_chains(n_chains::Int, auto::Bool, target::Int, n_batches::Int)
    if auto && n_batches < target
        n_batches_eff = max(1, n_batches)
        auto_n = cld(target, n_batches_eff)
        return max(n_chains, auto_n)
    end
    return n_chains
end

# True when every level of a grouping column shares an individual with every level of the others
# (all persons see all items) and the sampler shifts the effects of every two columns against each other.
function _saem_fully_crossed(dm::DataModel, batch_infos, re_names, sampler)
    _level_shift(sampler) || return false
    cols = get_re_groups(get_random(get_model(dm)))
    firsts = unique(ri -> getproperty(cols, re_names[ri]), eachindex(re_names))   # one random effect per column
    (length(firsts) > 1 && !isempty(batch_infos)) || return false
    shifted = [Set((getproperty(cols, p[1]), getproperty(cols, p[3]))) for p in _saemixmh_sum_pairs(dm, collect(Symbol, re_names))]
    all(Set(getproperty(cols, re_names[ri]) for ri in (i, j)) in shifted for j in firsts for i in firsts if i < j) || return false
    return all(batch_infos) do info
        levels = _saemixmh_build_levels(dm, info, re_names)
        sets = [[BitSet(lv.group_pos) for lv in levels if lv.ri == ri] for ri in firsts]
        all(s -> length(s) > 1, sets) &&
            all(!isdisjoint(a, b) for j in 2:length(sets) for i in 1:(j - 1) for a in sets[i] for b in sets[j])
    end
end

# Independent units behind the automatic chains of a crossed design, whose levels all are in one
# batch: the smallest number of levels of a random effect.
function _saem_n_units(batch_infos)
    counts = map(eachindex(get_re_info(first(batch_infos)))) do ri
        sum(info -> length(get_levels(get_re_map(get_re_info(info)[ri]))), batch_infos)
    end
    return max(length(batch_infos), minimum(filter(>(0), counts); init = typemax(Int)))
end

# Automatic SaemixMH sweeps (mcmc_steps = 0): one sweep per 3 RE dimensions of the largest batch - a
# single sweep mixed too slowly for network-weight REs (13-dim: held-out accuracy 1/10 starts vs 5/10
# with 5 sweeps); batches with <= 3 REs keep 1. In a crossed design a sweep visits every level, so only
# the effects that belong to the same individuals count.
function _saem_auto_sweeps(dm::DataModel, batch_infos, re_names, crossed::Bool)
    crossed || return max(1, cld(maximum(get_n_b, batch_infos; init = 1), 3))
    dim = maximum(batch_infos) do info
        dims = Dict{Tuple{Vector{Int}, Int}, Int}()   # the items have the same individuals, but each is a level of its own
        for lv in _saemixmh_build_levels(dm, info, re_names)
            key = (lv.group_pos, length(lv.group_pos) > 1 ? lv.li : 0)
            dims[key] = get(dims, key, 0) + lv.dim
        end
        maximum(values(dims))
    end
    return max(1, cld(dim, 3))
end

# b_current is a point summary (chain 1's sample) used only for display (_saem_obsLL)
# and the GLM support check. Sufficient statistics and Q evaluations must consume every
# chain via b_chains: averaging the chains' η before computing second moments deflates
# RE variances by the within-posterior variance and collapses them geometrically to zero.
function _saem_update_b_current!(
        b_current::Vector, b_chains::Vector,
        batch_indices::AbstractVector{Int}
    )
    @inbounds for bi in batch_indices
        b_current[bi] = b_chains[bi][1]
    end
    return b_current
end

function _saem_sa_anneal_floor_scalar(
        init_val::Float64, alpha::Float64,
        frac::Float64, schedule::Symbol
    )
    base = alpha * abs(init_val)
    schedule === :exponential && return base * exp(-3.0 * frac)
    return base * (1.0 - frac)   # :linear
end

function _saem_build_sa_anneal_targets(
        user_targets::NamedTuple, re_cov_params::NamedTuple,
        re_family_map::NamedTuple, alpha::Float64
    )
    !isempty(keys(user_targets)) && return user_targets
    seen = Set{Symbol}()
    pairs = Pair{Symbol, Float64}[]
    for re_name in keys(re_cov_params)
        haskey(re_family_map, re_name) || continue
        family = getproperty(re_family_map, re_name)
        family in (:normal, :lognormal, :mvnormal, :mvlognormal, :mvlogitnormal) ||
            continue
        cov_sym = getproperty(re_cov_params, re_name)
        cov_sym isa Symbol || continue
        cov_sym in seen && continue
        push!(seen, cov_sym)
        push!(pairs, cov_sym => alpha)
    end
    return NamedTuple(pairs)
end

# Matrix targets are covariances: only the diagonal (variances) gets a floor.
_saem_sa_anneal_idx(v::AbstractMatrix) = diagind(v)
_saem_sa_anneal_idx(v) = eachindex(v)

function _saem_apply_sa_anneal_clamp(
        θu::ComponentArray, active::NamedTuple,
        initial::NamedTuple, iter::Int, anneal_iters::Int,
        alpha::Float64, schedule::Symbol, fe::Union{Nothing, FixedEffects} = nothing
    )
    isempty(keys(active)) && return θu
    iter > anneal_iters && return θu
    # alpha = 0 gives a zero floor: no annealing
    all(iszero, values(active)) && return θu
    frac = anneal_iters <= 1 ? 0.0 : Float64(iter - 1) / Float64(anneal_iters - 1)
    # First pass: check if any clamping needed
    needs_clamp = false
    for sym in keys(active)
        hasproperty(θu, sym) || continue
        init_v = getproperty(initial, sym)
        curr_v = getproperty(θu, sym)
        if curr_v isa Number
            floor_v = _saem_sa_anneal_floor_scalar(
                Float64(init_v), Float64(getproperty(active, sym)), frac, schedule
            )
            Float64(curr_v) < floor_v && (needs_clamp = true; break)
        else
            α = Float64(getproperty(active, sym))
            for i in _saem_sa_anneal_idx(curr_v)
                floor_v = _saem_sa_anneal_floor_scalar(
                    Float64(init_v[i]), α, frac, schedule
                )
                Float64(curr_v[i]) < floor_v && (needs_clamp = true; break)
            end
            needs_clamp && break
        end
    end
    needs_clamp || return θu
    # Second pass: apply clamp
    new_θu = copy(θu)
    for sym in keys(active)
        hasproperty(new_θu, sym) || continue
        init_v = getproperty(initial, sym)
        curr_v = getproperty(new_θu, sym)
        α = Float64(getproperty(active, sym))
        if curr_v isa Number
            floor_v = _saem_sa_anneal_floor_scalar(Float64(init_v), α, frac, schedule)
            Float64(curr_v) < floor_v && setproperty!(new_θu, sym, floor_v)
        else
            for i in _saem_sa_anneal_idx(curr_v)
                floor_v = _saem_sa_anneal_floor_scalar(
                    Float64(init_v[i]), α, frac, schedule
                )
                Float64(curr_v[i]) < floor_v && (curr_v[i] = floor_v)
            end
            # raising a variance can lift an eigenvalue above its bound; the bound wins
            fe === nothing || !(curr_v isa AbstractMatrix) ||
                setproperty!(new_θu, sym, _em_project_lie(fe, sym, curr_v))
        end
    end
    return new_θu
end

function _saem_build_var_lb_target_set(
        re_cov_params::NamedTuple, re_family_map::NamedTuple,
        resid_var_param, θ0_u::ComponentArray
    )
    targets = Symbol[]
    for re_name in keys(re_cov_params)
        haskey(re_family_map, re_name) || continue
        family = getproperty(re_family_map, re_name)
        family in (:normal, :lognormal, :mvnormal, :mvlognormal, :mvlogitnormal) || continue
        cov_sym = getproperty(re_cov_params, re_name)
        cov_sym isa Symbol || continue
        hasproperty(θ0_u, cov_sym) || continue
        val = getproperty(θ0_u, cov_sym)
        val isa AbstractMatrix && continue
        cov_sym in targets || push!(targets, cov_sym)
    end
    if resid_var_param isa Symbol
        hasproperty(θ0_u, resid_var_param) &&
            (resid_var_param in targets || push!(targets, resid_var_param))
    elseif resid_var_param isa NamedTuple
        for t in values(resid_var_param)
            sym = _saem_is_prop_target(t) ? t.σ : t
            sym isa Symbol || continue
            hasproperty(θ0_u, sym) && (sym in targets || push!(targets, sym))
        end
    end
    return Tuple(targets)
end

# Default floor of the spreads that a closed-form update sets. With an outcome in small units the estimate itself can
# lie below 1e-5, so the start values lower it.
const _EM_VAR_LB = 1.0e-5
_em_var_lb(θ0, targets) = min(_EM_VAR_LB, 0.01 * minimum((Float64(v) for s in targets for v in getproperty(θ0, s) if v > 0); init = Inf))

function _saem_apply_var_lb(θu::ComponentArray, targets, lb_value::Float64)
    isempty(targets) && return θu
    needs_clamp = false
    for sym in targets
        hasproperty(θu, sym) || continue
        val = getproperty(θu, sym)
        if val isa Number
            Float64(val) < lb_value && (needs_clamp = true; break)
        else
            any(v -> Float64(v) < lb_value, val) && (needs_clamp = true; break)
        end
    end
    needs_clamp || return θu
    new_θu = copy(θu)
    for sym in targets
        hasproperty(new_θu, sym) || continue
        val = getproperty(new_θu, sym)
        if val isa Number
            Float64(val) < lb_value && setproperty!(new_θu, sym, lb_value)
        else
            for i in eachindex(val)
                Float64(val[i]) < lb_value && (val[i] = lb_value)
            end
        end
    end
    return new_θu
end

function _saem_apply_var_lb_to_constants(constants::NamedTuple, targets, lb_value::Float64)
    isempty(targets) && return constants
    pairs = Pair{Symbol, Any}[]
    changed = false
    for name in keys(constants)
        val = getfield(constants, name)
        if name in targets
            if val isa Number && Float64(val) < lb_value
                push!(pairs, name => lb_value)
                changed = true
                continue
            elseif val isa AbstractArray
                needs_clamp = any(v -> Float64(v) < lb_value, val)
                if needs_clamp
                    new_val = copy(val)
                    for i in eachindex(new_val)
                        Float64(new_val[i]) < lb_value && (new_val[i] = lb_value)
                    end
                    push!(pairs, name => new_val)
                    changed = true
                    continue
                end
            end
        end
        push!(pairs, name => val)
    end
    changed || return constants
    return NamedTuple(pairs)
end

function _saem_stats_update(s, s_new, γ)
    # Seed before the γ gate: burn-in iterations (γ = 0) must not leave s = nothing,
    # the M-step objective and Q evaluation consume it from iteration 1.
    s === nothing && return s_new
    γ == 0.0 && return s
    if s isa NamedTuple && s_new isa NamedTuple
        keys(s) == keys(s_new) || error("sufficient statistics keys mismatch.")
        vals = map((a, b) -> a + γ * (b - a), s, s_new)
        return NamedTuple{keys(s)}(vals)
    elseif s isa AbstractArray && s_new isa AbstractArray
        return s .+ γ .* (s_new .- s)
    else
        return s + γ * (s_new - s)
    end
end

@inline function _saem_call_name(ex)
    ex isa Expr && ex.head == :call || return nothing
    fn = ex.args[1]
    if fn isa Symbol
        return fn
    elseif fn isa GlobalRef
        return fn.name
    elseif fn isa Expr && fn.head == :.
        last = fn.args[end]
        last isa QuoteNode && (last = last.value)
        return last isa Symbol ? last : nothing
    end
    return nothing
end

const _SAEM_HMM_CALL_NAMES = (
    :DiscreteTimeDiscreteStatesHMM,
    :ContinuousTimeDiscreteStatesHMM,
    :MVDiscreteTimeDiscreteStatesHMM,
    :MVContinuousTimeDiscreteStatesHMM,
)

@inline _saem_is_hmm_call_name(name) = name !== nothing && (name in _SAEM_HMM_CALL_NAMES)

const _SAEM_HMM_SCALAR_EMISSION_CALL_NAMES = (
    :Bernoulli,
    :Poisson,
    :Normal,
    :LogNormal,
    :Exponential,
)

@inline _saem_is_hmm_scalar_emission_call_name(name) = name !== nothing &&
    (name in _SAEM_HMM_SCALAR_EMISSION_CALL_NAMES)

@inline function _saem_symbol_tuple_from_vector_expr(ex)
    ex isa Expr && ex.head == :vect || return nothing
    vals = ex.args
    all(v -> v isa Symbol, vals) || return nothing
    return tuple(Symbol.(vals)...)
end

@inline function _saem_number_vector_expr(ex)
    ex isa Expr && ex.head == :vect || return false
    return all(v -> v isa Number, ex.args)
end

@inline function _saem_formulas_assignment_map(ir)
    pairs = Pair{Symbol, Union{Symbol, Expr}}[]
    for (nm, ex) in zip(ir.det_names, ir.det_exprs)
        ex isa Union{Symbol, Expr} && push!(pairs, nm => ex)     # `mu = m` is a use of `m`
    end
    return Dict{Symbol, Union{Symbol, Expr}}(pairs)
end

function _saem_collect_expr_calls!(out::Vector{Expr}, ex, pred::Function)
    if ex isa Expr
        cname = _saem_call_name(ex)
        if pred(cname)
            push!(out, ex)
            return out
        end
        for a in ex.args
            _saem_collect_expr_calls!(out, a, pred)
        end
    end
    return out
end

function _saem_resolve_to_fixed_symbol(
        ex, assign_map::AbstractDict, fixed_set::Set{Symbol};
        seen::Set{Symbol} = Set{Symbol}()
    )
    if ex isa Symbol
        ex in fixed_set && return ex
        haskey(assign_map, ex) || return nothing
        ex in seen && return nothing
        push!(seen, ex)
        return _saem_resolve_to_fixed_symbol(
            assign_map[ex], assign_map, fixed_set; seen = seen
        )
    end

    ex isa Expr || return nothing
    if ex.head == :ref
        return _saem_resolve_to_fixed_symbol(ex.args[1], assign_map, fixed_set; seen = seen)
    elseif ex.head == :call
        cname = _saem_call_name(ex)
        if cname in (:reshape, :vec, :collect, :copy, :identity, :transpose, :permutedims)
            length(ex.args) >= 2 || return nothing
            return _saem_resolve_to_fixed_symbol(
                ex.args[2], assign_map, fixed_set; seen = seen
            )
        elseif cname == :getindex
            length(ex.args) >= 2 || return nothing
            return _saem_resolve_to_fixed_symbol(
                ex.args[2], assign_map, fixed_set; seen = seen
            )
        end
    end
    return nothing
end

@inline function _saem_hmm_transition_status(
        hmm_outcomes::Tuple, has_direct_transition_target::Bool
    )
    isempty(hmm_outcomes) && return :not_applicable
    return has_direct_transition_target ? :ineligible : :covered_by_re_or_external
end

function _saem_parse_hmm_emission_target_expr(
        em_expr, assign_map::AbstractDict, fixed_set::Set{Symbol}
    )
    ex = em_expr
    if em_expr isa Symbol && haskey(assign_map, em_expr)
        ex = assign_map[em_expr]
    end

    calls = Expr[]
    _saem_collect_expr_calls!(calls, ex, _saem_is_hmm_scalar_emission_call_name)
    isempty(calls) && return nothing

    family = nothing
    target = nothing
    for (pos, c) in enumerate(calls)
        cname = _saem_call_name(c)
        fam = get(_SAEM_HMM_CF_FAMILIES, cname, nothing)
        fam === nothing && return nothing
        length(c.args) == (fam === :normal ? 3 : 2) || return nothing
        _saem_hmm_state_index_ok(c.args[2], pos, length(calls)) || return nothing
        t = _saem_resolve_to_fixed_symbol(c.args[2], assign_map, fixed_set)
        if t === nothing && fam === :normal
            # μ[k] + offset with an offset free of fixed effects (random effects, data):
            # the update uses y - offset, read off the evaluated emission at stats time.
            t = _saem_hmm_additive_target(c.args[2], pos, length(calls), assign_map, fixed_set)
        end
        t === nothing && return nothing
        if fam === :normal
            # σ: a fixed effect (scalar shared by all states, or indexed per state) is
            # updated too; anything else stays with the numeric M-step.
            sd = _saem_hmm_state_index_ok(c.args[3], pos, length(calls)) ?
                _saem_resolve_to_fixed_symbol(c.args[3], assign_map, fixed_set) : nothing
            t = sd === nothing ? t : (t, sd)
        end
        if family === nothing
            family = fam
            target = t
        else
            (family == fam && target == t) || return nothing
        end
    end
    return (family = family, target = target)
end

function _saem_hmm_additive_target(ex, pos, n, assign_map, fixed_set)
    ex isa Expr && ex.head == :call && _saem_call_name(ex) === :+ || return nothing
    target = nothing
    for a in ex.args[2:end]
        if a isa Expr && a.head == :ref && _saem_hmm_state_index_ok(a, pos, n) &&
                (t = _saem_resolve_to_fixed_symbol(a, assign_map, fixed_set)) !== nothing
            target === nothing || return nothing
            target = t
        elseif !isdisjoint(_saem_expr_syms!(Set{Symbol}(), a, assign_map), fixed_set)
            return nothing
        end
    end
    return target
end

const _SAEM_HMM_CF_FAMILIES = Dict(:Bernoulli => :bernoulli, :Poisson => :poisson, :Normal => :normal)

# A state's emission argument `x[i]` with a literal index must use index `pos` (state
# order); symbolic indices (comprehension/ntuple variables) and plain symbols pass.
function _saem_hmm_state_index_ok(ex, pos::Int, n::Int)
    ex isa Expr && ex.head == :ref && length(ex.args) == 2 || return true
    i = ex.args[2]
    return i isa Integer ? (n == 1 || i == pos) : true
end

function _saem_autodetect_hmm_emission_params(dm::DataModel, fixed_set::Set{Symbol})
    ir = get_formulas_ir(get_formulas(get_model(dm)))
    assign_map = _saem_formulas_assignment_map(ir)
    pairs = Pair{Symbol, Any}[]

    for (obs, ex) in zip(ir.obs_names, ir.obs_exprs)
        cname = _saem_call_name(ex)
        _saem_is_hmm_call_name(cname) || continue
        ex isa Expr || continue
        length(ex.args) >= 4 || continue
        em_expr = ex.args[3]
        parsed = _saem_parse_hmm_emission_target_expr(em_expr, assign_map, fixed_set)
        parsed === nothing && continue
        all(
            s -> _saem_hmm_symbol_exclusive(dm, ir, assign_map, s, obs, 3),
            _saem_collect_target_symbols!(Symbol[], parsed.target)
        ) || continue
        _saem_hmm_target_matches_update(dm, obs, parsed.family, parsed.target) || continue
        hmm_type = cname === :DiscreteTimeDiscreteStatesHMM ? :discrete_time :
            cname === :MVDiscreteTimeDiscreteStatesHMM ? :discrete_time_mv :
            cname === :ContinuousTimeDiscreteStatesHMM ? :continuous_time : :continuous_time_mv
        info = (family = parsed.family, target = parsed.target, hmm_type = hmm_type)
        # one mapping without statistics would switch off the updates of all HMM outcomes
        _saem_hmm_emission_mapping_supported(info) && push!(pairs, obs => info)
    end
    _saem_autodetect_hmm_transition_params!(pairs, dm, ir, assign_map, fixed_set)
    _saem_autodetect_hmm_rate_params!(pairs, dm, ir, assign_map, fixed_set)
    return NamedTuple(pairs)
end

# True when the update of an emission target is the maximizer. It weights all rows equally and writes entry
# `k + K * (m - 1)` of a target into state k, item m: checked at two values with unequal steps, for a draw of the
# random effects.
function _saem_hmm_target_matches_update(dm::DataModel, obs::Symbol, family::Symbol, target)
    fixed_maps = _normalize_constants_re(dm, NamedTuple())
    const_cache = _build_constants_cache(dm, fixed_maps)
    cache = build_ll_cache(dm; force_saveat = true)
    cache isa Vector && (cache = cache[1])
    infos = _build_re_batch_infos(dm, fixed_maps)[2]
    θ0 = _saem_near_start_rows(dm, infos, const_cache, cache)
    θ, syms = copy(θ0), _saem_collect_target_symbols!(Symbol[], target)
    for s in syms
        v = getproperty(θ0, s)
        steps = reshape(0.05 .* sin.(1:length(v)), size(v))
        location = family === :normal && s === syms[1]
        setproperty!(θ, s, location ? v .+ (1 .+ abs.(v)) .* (0.5 .+ steps) : v .* (0.9 .+ steps))
    end
    par(d, j) = [Distributions.params(e isa Tuple ? e[m] : e)[j] for m in 1:length(first(d.emission_dists)) for e in d.emission_dists]
    same(x, v) = length(x) == length(v) && isapprox(x, vec(collect(v)); rtol = 1.0e-6)
    scalar(e) = all(x -> x isa Union{Normal, Bernoulli, Poisson}, e isa Tuple ? e : (e,))
    rng, sd0, compared = _default_rng(), nothing, false
    for info in infos
        b = only(_laplace_sample_b0s(dm, info, θ0, const_cache, cache, rng, 1, :random))
        for i in get_inds(info)
            η = _build_eta_ind(dm, i, info, b, const_cache, θ0)
            for (r, r0) in zip(_saem_trial_rows(dm, i, θ, η, cache), _saem_trial_rows(dm, i, θ0, η, cache))
                d, d0 = r[obs], r0[obs]
                compared = true
                # a joint or mixture emission has no closed form
                all(scalar, d.emission_dists) || return false
                same(par(d, 1) .- par(d0, 1), getproperty(θ, syms[1]) .- getproperty(θ0, syms[1])) || return false
                family === :normal || continue
                sd0 === nothing && (sd0 = par(d0, 2))
                sd = length(syms) == 1 ? sd0 : getproperty(θ, syms[2])
                same(par(d, 2), sd isa Number ? fill(sd, length(sd0)) : sd) || return false
            end
        end
    end
    return compared
end

# Baum–Welch transition update P_ij = Σ_t ξ_t(i, j) / Σ_t γ_{t-1}(i): eligible when the
# transition argument of a discrete-time HMM is a `DiscreteTransitionMatrix` fixed effect
# used nowhere else (its own rows are then the only thing the HMM term depends on).
# Keyed `<obs>__transition`, with the outcome column in `obs`.
# Continuous time, under the same conditions on a `ContinuousTransitionMatrix`:
# q_ij = E[jumps i → j] / E[time in i] (family `:generator`).
function _saem_autodetect_hmm_transition_params!(pairs, dm, ir, assign_map, fixed_set)
    fe = get_fixed(get_model(dm))
    blocks = get_params(fe)
    for (obs, ex) in zip(ir.obs_names, ir.obs_exprs)
        cname = _saem_call_name(ex)
        ct = cname === :ContinuousTimeDiscreteStatesHMM
        (ct || cname === :DiscreteTimeDiscreteStatesHMM) || continue
        length(ex.args) >= 4 || continue
        P = _saem_resolve_plain_fixed_symbol(ex.args[2], assign_map, fixed_set)
        P === nothing && continue
        hasproperty(blocks, P) || continue
        getproperty(blocks, P) isa (ct ? ContinuousTransitionMatrix : DiscreteTransitionMatrix) || continue
        _saem_hmm_symbol_exclusive(dm, ir, assign_map, P, obs, 2) || continue
        push!(
            pairs, Symbol(obs, :__transition) => (
                family = ct ? :generator : :transition, target = P,
                hmm_type = ct ? :continuous_time : :discrete_time, obs = obs,
            )
        )
    end
    return pairs
end

# Like `_saem_resolve_to_fixed_symbol`, but through value-preserving wrappers only
# (a transposed or reshaped matrix would map the counts onto the wrong entries).
function _saem_resolve_plain_fixed_symbol(ex, assign_map, fixed_set; seen = Set{Symbol}())
    if ex isa Symbol
        ex in fixed_set && return ex
        (haskey(assign_map, ex) && !(ex in seen)) || return nothing
        push!(seen, ex)
        return _saem_resolve_plain_fixed_symbol(assign_map[ex], assign_map, fixed_set; seen)
    end
    ex isa Expr && ex.head == :call && length(ex.args) == 2 &&
        _saem_call_name(ex) in (:collect, :copy, :identity) || return nothing
    return _saem_resolve_plain_fixed_symbol(ex.args[2], assign_map, fixed_set; seen)
end

function _saem_expr_syms!(out::Set{Symbol}, ex, assign_map, seen = Set{Symbol}())
    if ex isa Symbol
        push!(out, ex)
        if haskey(assign_map, ex) && !(ex in seen)
            push!(seen, ex)
            _saem_expr_syms!(out, assign_map[ex], assign_map, seen)
        end
    elseif ex isa Expr
        for a in ex.args
            _saem_expr_syms!(out, a, assign_map, seen)
        end
    end
    return out
end

# `s` appears in argument `argpos` of outcome `obs` only: not in its other arguments, other
# outcomes, random-effect distributions or the differential equation.
function _saem_hmm_symbol_exclusive(dm, ir, assign_map, s::Symbol, obs::Symbol, argpos::Int)
    s in _compute_de_fe_syms(get_model(dm)) && return false
    for (o, ex) in zip(ir.obs_names, ir.obs_exprs)
        args = o === obs ? (ex isa Expr ? [a for (k, a) in enumerate(ex.args) if k != 1 && k != argpos] : Any[]) : Any[ex]
        for a in args
            s in _saem_expr_syms!(Set{Symbol}(), a, assign_map) && return false
        end
    end
    for (_, syms) in Base.pairs(get_re_syms(get_random(get_model(dm))))
        s in syms && return false
    end
    return true
end

function _saem_hmm_has_direct_transition_target(dm::DataModel, fixed_set::Set{Symbol})
    ir = get_formulas_ir(get_formulas(get_model(dm)))
    assign_map = _saem_formulas_assignment_map(ir)
    for ex in ir.obs_exprs
        cname = _saem_call_name(ex)
        _saem_is_hmm_call_name(cname) || continue
        ex isa Expr || continue
        length(ex.args) >= 3 || continue
        trans_expr = ex.args[2]
        t = _saem_resolve_to_fixed_symbol(trans_expr, assign_map, fixed_set)
        t === nothing || return true
    end
    return false
end

@inline function _saem_hmm_emission_mapping_supported(info)
    hasproperty(info, :family) || return false
    hasproperty(info, :target) || return false
    hasproperty(info, :hmm_type) || return false
    info.hmm_type == :discrete_time &&
        return info.family in (:bernoulli, :poisson, :normal, :transition)
    info.hmm_type == :discrete_time_mv && return info.family == :bernoulli
    return info.hmm_type == :continuous_time && info.family in (:poisson, :normal, :generator, :lograte)
end

# `true` when `ex` mentions any fixed effect. Used to certify that a random-effect mean
# offset is data-only, so it can be subtracted from the sufficient statistics.
function _saem_expr_has_fixed_symbol(ex, fixed_set::Set{Symbol})
    ex isa Symbol && return ex in fixed_set
    ex isa Expr || return false
    args = ex.head === :call ? (@view ex.args[2:end]) : (@view ex.args[1:end])
    return any(a -> _saem_expr_has_fixed_symbol(a, fixed_set), args)
end

# True when `ex` is built only from fixed effects, literals and Base/LinearAlgebra
# functions, so it takes the same value in every group. A closed-form RE mean is the plain
# average of the draws only under such a scale; a scale that varies between groups
# (covariates, other REs, helpers) makes the M-step a precision-weighted mean, so the
# mean target is left to the numeric M-step.
# ponytail: syntactic check, a helper of fixed effects only is also rejected (stays numeric).
function _saem_expr_group_invariant(ex, fixed_set::Set{Symbol})
    ex isa Number && return true
    ex isa Symbol && return ex in fixed_set
    ex isa Expr || return false
    if ex.head === :call
        f = ex.args[1]
        # `LinearAlgebra.Diagonal(...)` / `Base.exp(...)`
        if f isa Expr && f.head === :. && f.args[1] in (:Base, :LinearAlgebra) &&
                f.args[2] isa QuoteNode
            f = f.args[2].value
        end
        (
            f isa Symbol && !(f in fixed_set) &&
                (isdefined(Base, f) || isdefined(LinearAlgebra, f))
        ) || return false
        return all(a -> _saem_expr_group_invariant(a, fixed_set), @view ex.args[2:end])
    end
    ex.head in (:vect, :tuple, :vcat, :hcat, :row) || return false
    return all(a -> _saem_expr_group_invariant(a, fixed_set), ex.args)
end

# Mean slot of a scalar Normal/LogNormal random effect -> (target, mean_offset).
# `mean_offset = true` means the level's own mean is subtracted from the moments before
# they are formed, so the covariance update centers on the model's mean rather than on the
# pooled empirical one. Three cases:
#   * bare fixed-effect symbol -> that symbol is the target, no offset needed.
#   * `β + offset` / `offset + β` with `β` a fixed effect and `offset` free of fixed
#     effects -> `β` is the target and `offset` is the per-level shift. The
#     fixed-effect-free requirement is what keeps `β` recoverable from the moments alone;
#     `μ0 + β * x` has two fixed effects in the mean and stays numeric.
#   * anything with no fixed effect at all (`0.0`, `log(wt)`) -> the mean is KNOWN. There
#     is no target, and the exact conditional maximizer of the variance is the second
#     moment about that known mean, with no empirical-mean correction.
function _saem_parse_re_mean_target(μarg, fixed_set::Set{Symbol})
    μarg isa Symbol && return (μarg in fixed_set) ? (μarg, false) : (nothing, true)
    if μarg isa Expr && μarg.head === :call && length(μarg.args) == 3 &&
            μarg.args[1] === :+
        lhs, rhs = μarg.args[2], μarg.args[3]
        for (β, offset) in ((lhs, rhs), (rhs, lhs))
            if β isa Symbol && β in fixed_set &&
                    !_saem_expr_has_fixed_symbol(offset, fixed_set)
                return (β, true)
            end
        end
    end
    return (nothing, !_saem_expr_has_fixed_symbol(μarg, fixed_set))
end

function _saem_parse_re_gaussian_mapping(dist_expr, fixed_set::Set{Symbol})
    cname = _saem_call_name(dist_expr)
    cname === nothing && return nothing

    if cname == :Normal
        (dist_expr isa Expr && length(dist_expr.args) == 3) || return nothing
        μarg = dist_expr.args[2]
        σarg = dist_expr.args[3]
        σ_target = (σarg isa Symbol && σarg in fixed_set) ? σarg : nothing
        mean_target, mean_offset = _saem_parse_re_mean_target(μarg, fixed_set)
        _saem_expr_group_invariant(σarg, fixed_set) ||
            ((mean_target, mean_offset) = (nothing, false))
        return (
            family = :normal, mean = mean_target, cov = σ_target,
            mean_offset = mean_offset,
        )
    end

    if cname == :LogNormal
        (dist_expr isa Expr && length(dist_expr.args) == 3) || return nothing
        μarg = dist_expr.args[2]
        σarg = dist_expr.args[3]
        mean_target, mean_offset = _saem_parse_re_mean_target(μarg, fixed_set)
        _saem_expr_group_invariant(σarg, fixed_set) ||
            ((mean_target, mean_offset) = (nothing, false))
        cov_target = (σarg isa Symbol && σarg in fixed_set) ? σarg : nothing
        return (
            family = :lognormal, mean = mean_target, cov = cov_target,
            mean_offset = mean_offset,
        )
    end

    if cname == :Exponential
        (dist_expr isa Expr && length(dist_expr.args) == 2) || return nothing
        θarg = dist_expr.args[2]
        cov_target = (θarg isa Symbol && θarg in fixed_set) ? θarg : nothing
        return (
            family = :exponential, mean = nothing, cov = cov_target,
            mean_offset = false,
        )
    end

    if cname == :MvNormal
        (dist_expr isa Expr && length(dist_expr.args) == 3) || return nothing
        μarg = dist_expr.args[2]
        Σarg = dist_expr.args[3]

        mean_target = nothing
        if μarg isa Symbol
            μarg in fixed_set && (mean_target = μarg)
        else
            μ_tuple = _saem_symbol_tuple_from_vector_expr(μarg)
            if μ_tuple !== nothing
                all(s -> s in fixed_set, μ_tuple) && (mean_target = μ_tuple)
            elseif _saem_number_vector_expr(μarg)
                mean_target = nothing
            end
        end

        cov_target = nothing
        if Σarg isa Symbol
            Σarg in fixed_set && (cov_target = Σarg)
        else
            cname_cov = _saem_call_name(Σarg)
            if cname_cov == :Diagonal && Σarg isa Expr && length(Σarg.args) == 2
                darg = Σarg.args[2]
                if darg isa Symbol
                    darg in fixed_set && (cov_target = darg)
                else
                    d_tuple = _saem_symbol_tuple_from_vector_expr(darg)
                    if d_tuple !== nothing
                        all(s -> s in fixed_set, d_tuple) && (cov_target = d_tuple)
                    end
                end
            end
        end
        # a literal or covariate-only mean is known: Ω is the second moment about it (#421)
        known = mean_target === nothing && !_saem_expr_has_fixed_symbol(μarg, fixed_set)
        _saem_expr_group_invariant(Σarg, fixed_set) || ((mean_target, known) = (nothing, false))
        return (
            family = :mvnormal, mean = mean_target, cov = cov_target,
            mean_offset = known,
        )
    end

    if cname == :MvLogNormal || cname == :MvLogitNormal
        (dist_expr isa Expr && length(dist_expr.args) == 3) || return nothing
        μarg = dist_expr.args[2]
        Σarg = dist_expr.args[3]

        mean_target = nothing
        if μarg isa Symbol
            μarg in fixed_set && (mean_target = μarg)
        else
            μ_tuple = _saem_symbol_tuple_from_vector_expr(μarg)
            if μ_tuple !== nothing
                all(s -> s in fixed_set, μ_tuple) && (mean_target = μ_tuple)
            elseif _saem_number_vector_expr(μarg)
                mean_target = nothing
            end
        end

        cov_target = nothing
        if Σarg isa Symbol
            Σarg in fixed_set && (cov_target = Σarg)
        else
            cname_cov = _saem_call_name(Σarg)
            if cname_cov == :Diagonal && Σarg isa Expr && length(Σarg.args) == 2
                darg = Σarg.args[2]
                if darg isa Symbol
                    darg in fixed_set && (cov_target = darg)
                else
                    d_tuple = _saem_symbol_tuple_from_vector_expr(darg)
                    if d_tuple !== nothing
                        all(s -> s in fixed_set, d_tuple) && (cov_target = d_tuple)
                    end
                end
            end
        end
        fam = cname == :MvLogNormal ? :mvlognormal : :mvlogitnormal
        known = mean_target === nothing && !_saem_expr_has_fixed_symbol(μarg, fixed_set)
        _saem_expr_group_invariant(Σarg, fixed_set) || ((mean_target, known) = (nothing, false))
        return (
            family = fam, mean = mean_target, cov = cov_target,
            mean_offset = known,
        )
    end

    return nothing
end

@inline function _saem_censored_inner_dist_expr(ex::Expr)
    for arg in @view ex.args[2:end]
        arg isa Expr && arg.head in (:parameters, :kw) && continue
        return arg
    end
    return nothing
end

const _SAEMDiagNormal = Union{_ScalMvNormal, _DiagMvNormal}
const _SAEMScalarOutcome = Union{Normal, LogNormal, Exponential, Bernoulli, Poisson}

function _saem_parse_outcome_builtin_target(dist_expr, fixed_set::Set{Symbol})
    cname = _saem_call_name(dist_expr)
    cname === nothing && return nothing
    dist_expr isa Expr || return nothing

    if cname == :censored
        inner = _saem_censored_inner_dist_expr(dist_expr)
        inner === nothing && return nothing
        return _saem_parse_outcome_builtin_target(inner, fixed_set)
    end

    if cname == :Normal
        length(dist_expr.args) == 3 || return nothing
        σarg = dist_expr.args[3]
        σarg isa Symbol && return σarg in fixed_set ? σarg : nothing
        # sd `σ * g` (proportional error): one bare fixed effect among the factors
        if σarg isa Expr && σarg.head === :call && σarg.args[1] === :*
            s = filter(a -> a isa Symbol && a in fixed_set, σarg.args[2:end])
            length(s) == 1 && return (; σ = s[1], prop = true)
        end
        return nothing
    elseif cname == :LogNormal
        length(dist_expr.args) == 3 || return nothing
        μarg = dist_expr.args[2]
        σarg = dist_expr.args[3]
        μ_target = (μarg isa Symbol && μarg in fixed_set) ? μarg : nothing
        σ_target = (σarg isa Symbol && σarg in fixed_set) ? σarg : nothing
        # the μ update averages the logs unweighted: only with one sd for all rows
        _saem_expr_group_invariant(σarg, fixed_set) || (μ_target = nothing)

        # For closed-form LogNormal updates, if only σ is free we require μ to be scalar or a fixed symbol.
        if μ_target === nothing && σ_target !== nothing
            ((μarg isa Number) || (μarg isa Symbol && μarg in fixed_set)) || return nothing
            return σ_target
        end
        if μ_target !== nothing && σ_target !== nothing
            return (; μ = μ_target, σ = σ_target)
        elseif μ_target !== nothing
            return (; μ = μ_target)
        else
            return nothing
        end
    elseif cname == :Exponential
        length(dist_expr.args) == 2 || return nothing
        θarg = dist_expr.args[2]
        return (θarg isa Symbol && θarg in fixed_set) ? θarg : nothing
    elseif cname == :Bernoulli
        length(dist_expr.args) == 2 || return nothing
        parg = dist_expr.args[2]
        return (parg isa Symbol && parg in fixed_set) ? parg : nothing
    elseif cname == :Poisson
        length(dist_expr.args) == 2 || return nothing
        λarg = dist_expr.args[2]
        return (λarg isa Symbol && λarg in fixed_set) ? λarg : nothing
    elseif cname == :product_distribution
        # components of one family that share the scalar targets (#719)
        length(dist_expr.args) == 2 || return nothing
        comp = _saem_product_component(dist_expr.args[2])
        comp === nothing && return nothing
        call, loopvars = comp
        target = _saem_parse_outcome_builtin_target(call, fixed_set)
        (target === nothing || _saem_is_prop_target(target)) && return nothing
        # the `LogNormal` μ update averages the logs unweighted: the sd must be shared too
        if target isa NamedTuple && haskey(target, :μ)
            σarg = call.args[3]
            (σarg isa Number || (σarg isa Symbol && σarg in fixed_set)) || return nothing
        end
        isdisjoint(_saem_collect_target_symbols!(Symbol[], target), loopvars) || return nothing
        return target
    elseif cname == :MvNormal
        # isotropic covariance with one scalar sd, or the deprecated `MvNormal(μ, σ)`
        # (scalar checked in the autodetection, #719)
        length(dist_expr.args) == 3 || return nothing
        σarg = _saem_iso_sd_symbol(dist_expr.args[3])
        return (σarg isa Symbol && σarg in fixed_set) ? σarg : nothing
    end
    return nothing
end

# The scalar component of `F.(args...)` or `[F(args...) for i in r]` with the loop variables.
function _saem_product_component(ex)
    ex isa Expr || return nothing
    loopvars = Symbol[]
    if ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        call = Expr(:call, ex.args[1], ex.args[2].args...)
    elseif ex.head === :comprehension && Meta.isexpr(ex.args[1], :generator)
        gen = ex.args[1]
        for it in @view gen.args[2:end]
            (Meta.isexpr(it, :(=)) && it.args[1] isa Symbol) || return nothing
            push!(loopvars, it.args[1])
        end
        call = gen.args[1]
    else
        return nothing
    end
    _saem_call_name(call) in (:Normal, :LogNormal, :Exponential, :Bernoulli, :Poisson) || return nothing
    any(a -> Meta.isexpr(a, (:parameters, :kw)), call.args) && return nothing
    return call, loopvars
end

# `σ` from the deprecated sd `σ`, from `σ^2 * I` (also `I(n)`, `abs2(σ)`), or from a
# `Diagonal` that repeats `σ^2`; anything else gives `nothing`.
function _saem_iso_sd_symbol(ex)
    ex isa Symbol && return ex
    Meta.isexpr(ex, :call) || return nothing
    _saem_call_name(ex) === :Diagonal && length(ex.args) == 2 && return _saem_const_diag_sd(ex.args[2])
    (ex.args[1] === :* && length(ex.args) == 3) || return nothing
    a, b = ex.args[2], ex.args[3]
    # `I(n)` only with a literal or `length` size: a model may name something else `I`
    isI(x) = x === :I || x == :(LinearAlgebra.I) ||
        (
        Meta.isexpr(x, :call, 2) && x.args[1] === :I &&
            (x.args[2] isa Integer || _saem_call_name(x.args[2]) === :length)
    )
    return isI(a) ? _saem_squared_sd(b) : isI(b) ? _saem_squared_sd(a) : nothing
end

function _saem_squared_sd(ex)
    Meta.isexpr(ex, :call) || return nothing
    ex.args[1] === :^ && length(ex.args) == 3 && ex.args[3] == 2 && ex.args[2] isa Symbol && return ex.args[2]
    ex.args[1] === :abs2 && length(ex.args) == 2 && ex.args[2] isa Symbol && return ex.args[2]
    return nothing
end

# `σ` from the diagonal `fill(σ^2, n)`, `fill(σ, n) .^ 2` or `σ^2 .* ones(n)`.
function _saem_const_diag_sd(ex)
    Meta.isexpr(ex, :call) || return nothing
    isfill(x) = _saem_call_name(x) === :fill && length(x.args) >= 3
    isfill(ex) && return _saem_squared_sd(ex.args[2])
    length(ex.args) == 3 || return nothing
    op, a, b = ex.args
    op === :.^ && b == 2 && isfill(a) && a.args[2] isa Symbol && return a.args[2]
    op === :.* || return nothing
    _saem_call_name(a) === :ones && return _saem_squared_sd(b)
    _saem_call_name(b) === :ones && return _saem_squared_sd(a)
    return nothing
end

# Target of a Normal outcome with sd `σ * g`: the update is σ² = mean((y - μ)² / g²), as for the
# proportional error model in saemix. The statistic is free of θ only while no parameter of the
# numeric M-step enters the outcome side, so otherwise (or when another target shares σ) the
# target is dropped and σ stays numeric.
_saem_is_prop_target(t) = t isa NamedTuple && get(t, :prop, false) === true
function _saem_drop_prop_targets(
        dm::DataModel, resid_var_param, re_cov_params::NamedTuple, re_mean_params::NamedTuple,
        hmm_emission_params::NamedTuple, constants::NamedTuple
    )
    (resid_var_param isa NamedTuple && any(_saem_is_prop_target, values(resid_var_param))) ||
        return resid_var_param
    free = [n for n in get_names(get_fixed(get_model(dm))) if !haskey(constants, n)]
    numeric = _saem_numeric_mstep_names(
        re_cov_params, re_mean_params, resid_var_param, hmm_emission_params, false, free
    )
    exact = isdisjoint(numeric, _compute_obs_fe_syms(get_model(dm)))
    targets = collect(values(resid_var_param))
    syms_of(t) = _saem_collect_target_symbols!(Symbol[], t)
    alone(t) = all(u -> u == t || isdisjoint(syms_of(u), syms_of(t)), targets)
    # a dropped σ is used elsewhere for every other target that holds it
    dropped = reduce(vcat, [syms_of(t) for t in targets if _saem_is_prop_target(t) && !(exact && alone(t))]; init = Symbol[])
    return NamedTuple(k => t for (k, t) in Base.pairs(resid_var_param) if isdisjoint(syms_of(t), dropped))
end
# Per target column: the current σ of a proportional target, else `nothing`.
_saem_prop_scales(::Val{K}, targets::NamedTuple, θ, ::Type{T}) where {K, T} =
    map(t -> _saem_is_prop_target(t) ? T(getproperty(θ, t.σ)) : nothing, NamedTuple{K}(targets))

function _saem_autodetect_resid_var_param(dm::DataModel, fixed_set::Set{Symbol})
    ir = get_formulas_ir(get_formulas(get_model(dm)))
    obs_names = ir.obs_names
    obs_exprs = ir.obs_exprs
    pairs = Pair{Symbol, Any}[]

    θ0 = get_θ0_untransformed(get_fixed(get_model(dm)))
    for (obs, ex) in zip(obs_names, obs_exprs)
        target = _saem_parse_outcome_builtin_target(ex, fixed_set)
        target === nothing && continue
        # a covariance matrix or a parameter vector (one per component) has no closed form here
        _saem_call_name(ex) in (:MvNormal, :product_distribution) &&
            !all(s -> getproperty(θ0, s) isa Number, _saem_collect_target_symbols!(Symbol[], target)) && continue
        push!(pairs, obs => target)
    end

    isempty(pairs) && return NamedTuple()
    if length(pairs) == length(obs_names)
        vals = last.(pairs)
        if all(v -> v isa Symbol, vals)
            unique_syms = unique(Symbol.(vals))
            length(unique_syms) == 1 && return unique_syms[1]
        end
    end
    return NamedTuple(pairs)
end

function _saem_hmm_outcome_names(dm::DataModel)
    ir = get_formulas_ir(get_formulas(get_model(dm)))
    hmm = Symbol[]
    for (obs, ex) in zip(ir.obs_names, ir.obs_exprs)
        _saem_is_hmm_call_name(_saem_call_name(ex)) && push!(hmm, obs)
    end
    return hmm
end

@inline function _saem_target_is_shared(target, shared::Set{Symbol})
    isempty(shared) && return false
    syms = _saem_collect_target_symbols!(Symbol[], target)
    return any(in(shared), syms)
end

# Drop residual-variance targets whose parameter is also used elsewhere (issue #289).
function _saem_drop_shared_resid_targets(resid_var_param, shared::Set{Symbol})
    isempty(shared) && return resid_var_param
    if resid_var_param isa NamedTuple
        isempty(keys(resid_var_param)) && return resid_var_param
        kept = Pair{Symbol, Any}[
            k => v
                for (k, v) in Base.pairs(resid_var_param)
                if !_saem_target_is_shared(v, shared)
        ]
        return NamedTuple(kept)
    end
    return _saem_target_is_shared(resid_var_param, shared) ? NamedTuple() : resid_var_param
end

"""
    _saem_shared_closed_form_targets(dm, fixed_names) -> Set{Symbol}

Fixed effects that autodetection would claim as closed-form targets but that occur more
than once in the model: an RE mean/covariance parameter that also enters an outcome-side
block (`@formulas`, `@preDifferentialEquation`, `@DifferentialEquation`, `@initialDE`),
another random effect's distribution or its own one a second time (`MvNormal([μ, μ], Ω)`),
or a residual-variance parameter that also enters a random-effect distribution. The
closed-form update would discard the likelihood information carried through the other
place, so these fall back to the numeric M-step.
"""
function _saem_shared_closed_form_targets(dm::DataModel, fixed_names::Vector{Symbol})
    model = get_model(dm)
    re_model = get_random(model)
    re_names = get_re_names(re_model)
    shared = Set{Symbol}()
    isempty(re_names) && return shared
    fixed_set = Set(fixed_names)
    re_dists = get_re_dist_exprs(re_model)
    re_fe_syms = Set{Symbol}()
    for (_, syms) in Base.pairs(get_re_syms(re_model))
        union!(re_fe_syms, filter(∈(fixed_set), syms))
    end

    for re in re_names
        hasproperty(re_dists, re) || continue
        mapping = _saem_parse_re_gaussian_mapping(getproperty(re_dists, re), fixed_set)
        mapping === nothing && continue
        for target in (mapping.cov, mapping.mean)
            target === nothing || union!(shared, _saem_re_target_used_elsewhere(model, target))
        end
    end

    resid = _saem_autodetect_resid_var_param(dm, fixed_set)
    resid_syms = _saem_collect_target_symbols!(Symbol[], resid)
    for s in resid_syms
        s in re_fe_syms && push!(shared, s)
    end
    _saem_mark_resid_used_elsewhere!(shared, model, resid, unique(resid_syms))
    return shared
end

# The symbols of a random-effect target whose value is used at a second place: outcome-side, by
# another random effect or twice in the same distribution. `length(μ)` in
# `Diagonal(ones(length(μ)))` does not read the value of μ. With `own`, the random effect of a
# user's map, its distribution is left to `_saem_target_matches_update`: it may be written in any
# form, for example `[m[1], m[2]]`.
const _SAEM_VALUE_FREE = (:length, :size, :axes, :eachindex, :ndims, :eltype, :zero, :one)
function _saem_re_target_used_elsewhere(model, target, own = nothing)
    obs_fe = _compute_obs_fe_syms(model)
    dists, fe = get_re_dist_exprs(get_random(model)), get_re_syms(get_random(model))
    # `fe` leaves out keyword names and loop variables
    n_uses(s) = sum(keys(dists); init = 0) do re
        re === own ? 1 : s in fe[re] ? _cs_count_sym(dists[re], s; skip = _SAEM_VALUE_FREE) : 0
    end
    syms = _saem_collect_target_symbols!(Symbol[], target)
    return filter(s -> s in obs_fe || n_uses(s) > 1 || count(==(s), syms) > 1, syms)
end

# A residual/outcome target must occur only as the bare parameter of the outcomes mapped
# to it; any other use (another outcome's expression, a formula line, a DE block) carries
# likelihood information the closed-form update would discard.
function _saem_mark_resid_used_elsewhere!(shared::Set{Symbol}, model, resid, syms)
    isempty(syms) && return shared
    ir = get_formulas_ir(get_formulas(model))
    exprs = Any[ir.det_exprs; ir.obs_exprs]
    excluded = Set{Symbol}(c.threshold for c in get_formulas_crossings(get_formulas(model)))
    de = model.de
    if de !== nothing
        de.prede !== nothing && append!(exprs, de.prede.meta.lines)
        de.de !== nothing && union!(excluded, de.de.meta.var_syms, de.de.meta.fun_syms)
        de.initial !== nothing &&
            union!(excluded, de.initial.ir.var_syms, de.initial.ir.prop_syms)
    end
    targets = resid isa NamedTuple ? collect(values(resid)) :
        fill(resid, length(ir.obs_names))
    for s in syms
        n_mapped = sum(t -> count(==(s), _saem_collect_target_symbols!(Symbol[], t)), targets; init = 0)
        n_all = sum(ex -> _cs_count_sym(ex, s), exprs; init = 0)
        (s in excluded || n_all > n_mapped) && push!(shared, s)
    end
    return shared
end

# What the closed-form update writes into a target: standard deviations for the scalar
# Gaussian families (the variance for a 1x1 matrix), variances for the multivariate ones (the
# covariance for a matrix), the mean for an exponential. `location` selects the mean target.
_saem_update_writes(family::Symbol, location::Bool, matrix::Bool) = location || family === :exponential ? "mean" :
    !(family in (:normal, :lognormal)) ? "variances" : matrix ? "variance" : "standard deviation"
function _saem_update_writes(d, family::Symbol, location::Bool, matrix::Bool)
    location && return _saem_re_location(d)
    family === :exponential && return Distributions.mean(d)
    sd = family in (:normal, :lognormal) ? Distributions.params(d)[2] : nothing
    return sd === nothing ? Distributions.cov(family === :mvnormal ? d : d.normal) : matrix ? abs2(sd) : sd
end

# The start values moved a little away on the transformed scale: the first of four steps at which the model works.
function _saem_near_start(works, fe, constants::NamedTuple)
    θt = get_θ0_transformed(fe)
    near(h) = _apply_constants!(get_inverse_transform(fe)(θt .+ h .* (1 .+ abs.(θt)) .* (1 .+ 0.5 .* sin.(1:length(θt)))), constants)
    hs = (0.01, -0.01, 1.0e-4, 0.0)
    k = findfirst(works ∘ near, hs)
    return k === nothing ? nothing : near(hs[k])
end

# True when the target holds what the update writes and sets nothing else in the distribution.
# `MvNormal(μ, v)` reads `v` as standard deviations, `Normal(μ, sqrt(v))` as a variance, so the
# target is compared with the distributions built from it (#453, #502, #621).
function _saem_target_matches_update(
        dm::DataModel, re::Symbol, target, family::Symbol; location::Bool = false, constants::NamedTuple = NamedTuple()
    )
    family in (:normal, :lognormal, :mvnormal, :mvlognormal, :mvlogitnormal) ||
        (family === :exponential && !location) || return true
    syms = _saem_collect_target_symbols!(Symbol[], target)
    model = get_model(dm)
    fe = get_fixed(model)
    builder = create_random_effect_distribution(get_random(model))
    # one distribution per individual, `nothing` if the model fails at θ: a trial value must not stop the fit
    dists(θ) = try
        map(get_individuals(dm)) do ind
            getproperty(builder(θ, get_const_cov(ind), get_model_funs(model), get_helper_funs(model)), re)
        end
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    # relative and tight, because the parameters can have any units
    same(a, b; rtol = 1.0e-12) = length(a) == length(b) && all(isapprox.(a, b; rtol, atol = 1.0e-14 * maximum(abs, b)))
    rest(d) = _saem_update_writes(d, family, !location, true)
    # a little away from the start, where `β = 0` hides that `μ + β * x` is not `μ`
    θ0 = _saem_near_start(θ -> dists(θ) !== nothing, fe, constants)
    θ0 === nothing && return false
    before = dists(θ0)
    # two values away from the start: at 1 a variance and a standard deviation agree
    return all((0.9, 0.8)) do c
        # unequal steps, so that another order of the elements shows
        steps(n) = c .+ 0.05 .* sin.(1:n)
        step = ComponentArray(steps(length(θ0)), getaxes(θ0))
        θ = copy(θ0)
        for s in unique(syms)
            v = getproperty(θ0, s)
            δ = v isa AbstractMatrix ? sqrt.(steps(size(v, 1)) .* steps(size(v, 1))') : getproperty(step, s)
            setproperty!(θ, s, location ? v .+ δ : v .* δ)
        end
        value = length(syms) == 1 ? getproperty(θ, syms[1]) : reduce(vcat, [getproperty(θ, s) for s in syms])
        matrix = value isa AbstractMatrix
        # variances stand for a diagonal covariance
        location || matrix || family in (:normal, :lognormal, :exponential) || (value = Diagonal(vcat(value)))
        after = dists(θ)
        # a mean of all levels is the maximizer only if they have the same spread
        return after !== nothing && all(zip(after, before)) do (d, d0)
            # a covariance may have a jitter
            same(_saem_update_writes(d, family, location, matrix), value; rtol = location ? 1.0e-12 : 1.0e-6) &&
                (family === :exponential || same(rest(d), rest(location ? first(before) : d0)))
        end
    end
end

# Positions of an outcome target's symbols in the parameters of `d`, as the update writes them.
function _saem_outcome_target_pos(d, target)
    parts = _saem_product_parts(d)
    parts === nothing || return _saem_outcome_target_pos(first(parts), target)
    d isa LogNormal && return [s => i for (i, s) in enumerate(_saem_lognormal_targets(target)) if s !== nothing]
    gauss = d isa Union{Normal, _SAEMDiagNormal}
    names = gauss ? (:σ, :sigma, :scale) : d isa Exponential ? (:θ, :scale, :theta) :
        d isa Bernoulli ? (:p,) : (:λ, :lambda)
    s = target isa NamedTuple ? _saem_named_target_value(target, names) : target
    return [s => (gauss ? 2 : 1) for s in _saem_collect_target_symbols!(Symbol[], s)]
end

# Parameters as the closed-form update writes them: an isotropic or diagonal `MvNormal` by its
# sd, a product by the parameters of its components; a value shared by all of them as a scalar.
function _saem_written_params(d)
    parts = _saem_product_parts(d)
    parts === nothing && return Distributions.params(d)
    ps = map(Distributions.params, vec(collect(parts)))
    return ntuple(k -> _saem_shared_value(map(p -> p[k], ps)), length(first(ps)))
end
_saem_written_params(d::_ScalMvNormal) = (d.μ, sqrt(d.Σ.value))
_saem_written_params(d::_DiagMvNormal) = (d.μ, _saem_shared_value(sqrt.(d.Σ.diag)))
_saem_shared_value(v) = all(==(first(v)), v) ? first(v) : v
_saem_same_param(p, want) = size(p) == size(want) && isapprox(p, want; rtol = 1.0e-6, atol = 1.0e-12)

# The components of a product of one closed-form family, else `nothing`.
_saem_product_parts(d) = nothing
function _saem_product_parts(d::_UnivariateProduct)
    parts = _outcome_parts(d)
    family = _saem_outcome_family(first(parts))
    same(p) = p isa _SAEMScalarOutcome && _saem_outcome_family(p) === family
    return all(same, parts) ? parts : nothing
end

# Outcome distributions of individual i at a trial value, where a failing model must not stop the fit.
function _saem_trial_rows(dm::DataModel, i::Int, θ, η, cache)
    return try
        obs_distributions(dm, i, θ, η; cache, hmm_filter = false)
    catch err
        err isa InterruptException && rethrow()
        NamedTuple[]
    end
end

# `_saem_near_start` where the outcome distributions of some individual exist at a draw of its random effects.
function _saem_near_start_rows(dm::DataModel, infos, const_cache, cache, constants::NamedTuple = NamedTuple())
    fe = get_fixed(get_model(dm))
    works(θ) = any(infos) do info
        b = try
            only(_laplace_sample_b0s(dm, info, θ, const_cache, cache, _default_rng(), 1, :random))
        catch err
            err isa InterruptException && rethrow()
            return false
        end
        any(i -> !isempty(_saem_trial_rows(dm, i, θ, _build_eta_ind(dm, i, info, b, const_cache, θ), cache)), get_inds(info))
    end
    return something(_saem_near_start(works, fe, constants), _apply_constants!(copy(get_θ0_untransformed(fe)), constants))
end

# Splits the outcome targets into those that hold what the closed-form update writes and the
# columns where they do not (#621), such as `Normal(μ, sqrt(s))` or an `s` that is also used
# elsewhere. Compares the outcome distributions of all rows for two values of each target, a little
# away from the start and at a draw of the random effects: `β = 0` and `η = 0` hide that
# `σ * exp(β * x + η)` is not `σ`. A single Symbol applies to the columns that use it.
function _saem_check_outcome_targets(dm::DataModel, resid_var_param; constants::NamedTuple = NamedTuple())
    model = get_model(dm)
    targets = _saem_outcome_targets(get_obs_cols(dm), resid_var_param)
    syms_of(t) = _saem_collect_target_symbols!(Symbol[], t)
    syms = filter!(in(get_names(get_fixed(model))), unique!(syms_of(targets)))
    isempty(syms) && return resid_var_param, Symbol[]
    fixed_maps = _normalize_constants_re(dm, NamedTuple())
    const_cache = _build_constants_cache(dm, fixed_maps)
    cache = build_ll_cache(dm; force_saveat = true)
    cache isa Vector && (cache = cache[1])
    infos = _build_re_batch_infos(dm, fixed_maps)[2]
    θ0 = _saem_near_start_rows(dm, infos, const_cache, cache, constants)
    base(d) = d isa Distributions.Censored ? d.uncensored : d
    wrong, used = Set{Symbol}(), Set{Symbol}()      # symbols, columns
    for s in syms
        (getproperty(θ0, s) isa Number && !any(x -> s in x, values(get_re_syms(get_random(model))))) || push!(wrong, s)
    end
    _saem_mark_resid_used_elsewhere!(wrong, model, resid_var_param, syms)
    rng = _default_rng()
    for info in infos
        b = only(_laplace_sample_b0s(dm, info, θ0, const_cache, cache, rng, 1, :random))
        for i in get_inds(info), s in syms
            s in wrong && continue
            η = _build_eta_ind(dm, i, info, b, const_cache, θ0)
            rows(θ) = _saem_trial_rows(dm, i, θ, η, cache)
            ref = rows(θ0)
            for c in (0.9, 0.8)      # at 1 a variance and a standard deviation agree
                θ = copy(θ0)
                setproperty!(θ, s, c * getproperty(θ0, s))
                for (r, r0) in zip(rows(θ), ref), col in keys(r)
                    d, d0 = base(r[col]), base(r0[col])
                    _saem_outcome_family(d) === :unsupported && continue
                    p, p0 = _saem_written_params(d), _saem_written_params(d0)
                    p == p0 && continue
                    push!(used, col)
                    pos = haskey(targets, col) ? _saem_outcome_target_pos(d, targets[col]) : Pair{Symbol, Int}[]
                    prop = haskey(targets, col) && _saem_is_prop_target(targets[col])
                    want = ntuple(k -> (s => k) in pos ? (prop ? c * p0[k] : getproperty(θ, s)) : p0[k], length(p))
                    all(map(_saem_same_param, p, want)) || push!(wrong, s)
                end
            end
        end
    end
    bad = [c for (c, t) in Base.pairs(targets) if any(in(wrong), syms_of(t)) || (resid_var_param isa NamedTuple && !(c in used))]
    keep = [c for c in keys(targets) if c in used && !(c in bad)]
    length(keep) == length(targets) && return resid_var_param, bad
    return NamedTuple(c => targets[c] for c in keep), bad
end

# Detected outcome targets: bare parameters of the outcome distribution that occur nowhere else.
_saem_sound_outcome_targets(dm::DataModel, fixed_names) = _saem_drop_shared_resid_targets(
    _saem_autodetect_resid_var_param(dm, Set(fixed_names)), _saem_shared_closed_form_targets(dm, fixed_names)
)

function _saem_autodetect_gaussian_re(dm::DataModel, fixed_names::Vector{Symbol})
    re_model = get_random(get_model(dm))
    re_names = get_re_names(re_model)
    isempty(re_names) && return nothing
    fixed_set = Set(fixed_names)
    re_dists = get_re_dist_exprs(re_model)
    shared = _saem_shared_closed_form_targets(dm, fixed_names)

    cov_pairs = Pair{Symbol, Any}[]
    mean_pairs = Pair{Symbol, Any}[]
    mean_offset_pairs = Pair{Symbol, Bool}[]
    family_pairs = Pair{Symbol, Symbol}[]
    for re in re_names
        hasproperty(re_dists, re) || continue
        mapping = _saem_parse_re_gaussian_mapping(getproperty(re_dists, re), fixed_set)
        mapping === nothing && continue
        push!(family_pairs, re => mapping.family)
        # The covariance update is the second moment about the mean, so it needs a mean that
        # is mapped or known; a covariate-dependent mean such as μ + γ * w is neither.
        # A shared mean moves in the numeric M-step, so the draws' own mean is not the model's.
        centered = mapping.family === :exponential || (
            mapping.mean !== nothing ? !_saem_target_is_shared(mapping.mean, shared) :
                mapping.mean_offset
        )
        if mapping.cov !== nothing && centered &&
                !_saem_target_is_shared(mapping.cov, shared) &&
                _saem_target_matches_update(dm, re, mapping.cov, mapping.family)
            push!(cov_pairs, re => mapping.cov)
        end
        if mapping.mean !== nothing && !_saem_target_is_shared(mapping.mean, shared)
            push!(mean_pairs, re => mapping.mean)
            mapping.mean_offset && push!(mean_offset_pairs, re => true)
        elseif mapping.mean === nothing && mapping.mean_offset
            # Known mean: no target, but still centered on it (see the parser).
            push!(mean_offset_pairs, re => true)
        end
    end

    resid_var_param = _saem_drop_shared_resid_targets(
        _saem_autodetect_resid_var_param(dm, fixed_set), shared
    )
    has_outcome_updates = resid_var_param isa NamedTuple ? !isempty(keys(resid_var_param)) :
        true
    hmm_emission_params = _saem_autodetect_hmm_emission_params(dm, fixed_set)
    has_hmm_emission_updates = !isempty(keys(hmm_emission_params))
    isempty(cov_pairs) && isempty(mean_pairs) && !has_outcome_updates &&
        !has_hmm_emission_updates && return nothing
    hmm_outcomes = Tuple(_saem_hmm_outcome_names(dm))
    has_direct_transition_target = _saem_hmm_has_direct_transition_target(dm, fixed_set)
    hmm_emission_all_supported = !isempty(hmm_outcomes) &&
        all(
        col -> haskey(hmm_emission_params, col) &&
            _saem_hmm_emission_mapping_supported(getfield(hmm_emission_params, col)),
        hmm_outcomes
    )
    hmm_emission_status = isempty(hmm_outcomes) ? :not_applicable :
        (hmm_emission_all_supported ? :eligible : :ineligible)
    return (
        re_cov_params = NamedTuple(cov_pairs),
        re_mean_params = NamedTuple(mean_pairs),
        re_mean_offsets = NamedTuple(mean_offset_pairs),
        re_families = NamedTuple(family_pairs),
        resid_var_param = resid_var_param,
        hmm_emission_params = hmm_emission_params,
        hmm_outcomes = hmm_outcomes,
        hmm_transition_closed_form = _saem_hmm_transition_status(
            hmm_outcomes, has_direct_transition_target
        ),
        hmm_emission_closed_form = hmm_emission_status,
    )
end

@once function _saem_builtin_closed_form_eligibility(
        dm::DataModel,
        re_cov_params::NamedTuple,
        re_mean_params::NamedTuple,
        resid_var_param,
        hmm_emission_params::NamedTuple = NamedTuple()
    )
    re_targets = _saem_builtin_re_targets(re_cov_params, re_mean_params)
    obs_targets = _saem_outcome_targets(get_obs_cols(dm), resid_var_param)
    all_outcome_targets = Symbol[collect(keys(obs_targets))...]
    hmm_outcomes_vec = _saem_hmm_outcome_names(dm)
    hmm_set = Set{Symbol}(hmm_outcomes_vec)

    outcome_targets_hmm = Symbol[]
    outcome_targets_non_hmm = Symbol[]
    for col in all_outcome_targets
        if col in hmm_set
            push!(outcome_targets_hmm, col)
        else
            push!(outcome_targets_non_hmm, col)
        end
    end

    reasons = Symbol[]
    !isempty(outcome_targets_hmm) && push!(reasons, :hmm_outcome_targets_ignored)
    hmm_emission_targets_supported = Symbol[]
    hmm_emission_targets_unsupported = Symbol[]
    for col in hmm_outcomes_vec
        if haskey(hmm_emission_params, col) &&
                _saem_hmm_emission_mapping_supported(getfield(hmm_emission_params, col))
            push!(hmm_emission_targets_supported, col)
        else
            push!(hmm_emission_targets_unsupported, col)
        end
    end
    !isempty(hmm_outcomes_vec) && isempty(hmm_emission_targets_supported) &&
        push!(reasons, :hmm_latent_state_suffstats_not_available_builtin)
    !isempty(hmm_emission_targets_unsupported) &&
        push!(reasons, :hmm_emission_mapping_not_supported_builtin)
    has_direct_transition_target = _saem_hmm_has_direct_transition_target(
        dm, Set(get_names(get_fixed(get_model(dm))))
    )
    has_direct_transition_target &&
        push!(reasons, :hmm_transition_mapping_not_supported_builtin)

    re_block_eligible = !isempty(re_targets)
    outcome_block_eligible = !isempty(outcome_targets_non_hmm)
    hmm_emission_block_eligible = !isempty(hmm_emission_targets_supported)
    has_any_closed_form_block = re_block_eligible || outcome_block_eligible ||
        hmm_emission_block_eligible
    hmm_outcomes = Tuple(hmm_outcomes_vec)
    hmm_emission_status = isempty(hmm_outcomes) ? :not_applicable :
        (
            isempty(hmm_emission_targets_unsupported) &&
            !isempty(hmm_emission_targets_supported) ?
            :eligible :
            (
                !isempty(hmm_emission_targets_supported) ? :partial :
                :ineligible
            )
        )

    return (
        re_block_eligible = re_block_eligible,
        outcome_block_eligible = outcome_block_eligible,
        hmm_emission_block_eligible = hmm_emission_block_eligible,
        has_any_closed_form_block = has_any_closed_form_block,
        re_targets = Tuple(re_targets),
        outcome_targets_non_hmm = Tuple(outcome_targets_non_hmm),
        outcome_targets_hmm = Tuple(outcome_targets_hmm),
        hmm_emission_targets = Tuple(hmm_emission_targets_supported),
        hmm_emission_targets_unsupported = Tuple(hmm_emission_targets_unsupported),
        hmm_emission_params = hmm_emission_params,
        hmm_outcomes = hmm_outcomes,
        hmm_transition_closed_form = _saem_hmm_transition_status(
            hmm_outcomes, has_direct_transition_target
        ),
        hmm_emission_closed_form = hmm_emission_status,
        reasons = Tuple(reasons),
    )
end

function _saem_prune_hmm_outcome_targets(dm::DataModel, resid_var_param, hmm_outcomes)
    isempty(hmm_outcomes) && return resid_var_param
    obs_targets = _saem_outcome_targets(get_obs_cols(dm), resid_var_param)
    isempty(keys(obs_targets)) && return NamedTuple()

    hmm_set = Set{Symbol}(Symbol.(collect(hmm_outcomes)))
    kept = Pair{Symbol, Any}[]
    for (col, target) in pairs(obs_targets)
        col in hmm_set && continue
        push!(kept, col => target)
    end

    if isempty(kept)
        return NamedTuple()
    end
    if resid_var_param isa Symbol && length(kept) == length(get_obs_cols(dm))
        return resid_var_param
    end
    return NamedTuple(kept)
end

# ---------------------------------------------------------------------------
# Automatic centering ("mu-referencing") of additive fixed effects
# ---------------------------------------------------------------------------
#
# When a fixed effect `a` enters the model ONLY as `a + η` (or `a + η[k]`) and that RE
# term enters only through the same sums, the likelihood depends on (a, η) only through
# a + η: shifting a → a + δ, η → η - δ for every level leaves it unchanged. Plain SAEM
# then crawls along this ridge (the M-step moves a given η, the E-step moves η given a);
# on a linear random intercept-slope model it needs thousands of iterations. After each
# M-step we move toward the best point on the ridge: δ maximizes the Gaussian RE prior along
# the shift, Σ_k w_k P_k (η_k - μ_k - δ) = 0 over levels and chains with P_k the prior
# precision of level k (for a vector RE only when every component is centered, then it is the
# exact joint optimum), and the applied shift is γ·δ. Same estimand; only the path changes.
# With one scale for all levels δ is the batch-weighted mean of η - μ. A scale that differs
# between levels (Normal(0, ω * x.c)) needs the precisions: the score in a is
# Σ_k w_k P_k E[η_k - μ_k], and the plain mean does not vanish at its root (#660).
#
# Likelihood weights (#626): the M-step in a solves Σ_i v_i E[∂log p(y_i | a + η)/∂a] = 0 under
# the unweighted posterior. When all individuals on level k share one weight v_k, the level's
# term equals v_k E[η_k - μ_k] / ω² (posterior stationarity in η_k), so δ weights level k by
# v_k and vanishes exactly at the solution; the unweighted mean does not. A random effect with
# a level on which the weights differ has no such form in the draws and is not paired.

# One way of writing for the counts below: nested sums and products flat, `exp(a) * exp(b) * c` as
# `c * exp(a + b)`.
function _cs_normal_form(ex)
    ex isa Expr || return ex
    ex = Expr(ex.head, map(_cs_normal_form, ex.args)...)
    (ex.head === :call && ex.args[1] in (:+, :*)) || return ex
    flat(as, op) = reduce(vcat, [Meta.isexpr(a, :call) && a.args[1] === op ? a.args[2:end] : Any[a] for a in as]; init = Any[])
    args = flat(ex.args[2:end], ex.args[1])
    isexp(a) = Meta.isexpr(a, :call, 2) && a.args[1] === :exp
    es = filter(isexp, args)
    (ex.args[1] === :+ || length(es) < 2) && return Expr(:call, ex.args[1], args...)
    return Expr(:call, :*, filter(!isexp, args)..., Expr(:call, :exp, Expr(:call, :+, flat([a.args[2] for a in es], :+)...)))
end

# `tv = a + b * x; v = exp(tv + eta)`: the lines with the names of `let` and `begin` blocks as lines of their own,
# and the names that can be replaced by what they stand for: assigned once, not the name of something else and
# not used by a differential equation (`excluded`).
function _cs_unfold(model, lines, excluded)
    assigned = Dict{Symbol, Int}()
    add(ex, n) = ex isa Symbol ? (assigned[ex] = get(assigned, ex, 0) + n) : ex isa Expr ? foreach(a -> add(a, n), ex.args) : nothing
    function scan(ex)
        ex isa Expr || return nothing
        if ex.head === :(=)
            add(ex.args[1], ex.args[1] isa Symbol ? 1 : 2)
        elseif ex.head in (:->, :function, :local, :global) || endswith(string(ex.head), "=")
            add(ex.args[1], 2)
        elseif Meta.isexpr(ex, :call, 3) && ex.args[1] === :~
            add(ex.args[2], 2)
        elseif ex.head === :call && ex.args[1] isa Symbol
            add(ex.args[1], 2)      # the counts do not look at the name of a called function
        end
        return foreach(scan, ex.args)
    end
    foreach(scan, lines)
    cov = get_covariates(model)
    reserved = Set{Symbol}([:t; excluded...; get_names(get_fixed(model)); get_re_names(get_random(model))...; cov.names; cov.flat_names])
    single(s) = s isa Symbol && get(assigned, s, 0) == 1 && !(s in reserved)
    isdef(ex) = Meta.isexpr(ex, :(=), 2) && single(ex.args[1])
    out = Any[]
    function lift(ex)
        # what stands in a loop or an anonymous function has no single value
        (ex isa Expr && !(ex.head in (:->, :function, :generator, :for, :while))) || return ex
        ex.head in (:let, :block) || return Expr(ex.head, map(lift, ex.args)...)
        parts = ex.head === :let ? reduce(vcat, [Meta.isexpr(a, :block) ? a.args : Any[a] for a in ex.args]; init = Any[]) : ex.args
        parts = filter(a -> !(a isa LineNumberNode), parts)
        # a name of Base is something else outside the block
        !isempty(parts) && all(a -> isdef(a) && !isdefined(Base, a.args[1]), parts[1:(end - 1)]) &&
            !(Meta.isexpr(last(parts), :(=)) && !isdef(last(parts))) || return ex
        foreach(a -> push!(out, Expr(:(=), a.args[1], lift(a.args[2]))), parts[1:(end - 1)])
        return lift(isdef(last(parts)) ? last(parts).args[2] : last(parts))
    end
    for l in lines
        push!(out, Meta.isexpr(l, :(=), 2) ? Expr(:(=), l.args[1], lift(l.args[2])) : lift(l))
    end
    return out, Set{Symbol}(l.args[1] for l in out if isdef(l))
end

_cs_size(ex) = ex isa Expr ? 1 + sum(_cs_size, ex.args; init = 0) : 1

function _cs_replace(ex, s::Symbol, by)
    ex === s && return by
    ex isa Expr || return ex
    from = ex.head === :call && ex.args[1] isa Symbol ? 2 : 1
    return Expr(ex.head, ex.args[1:(from - 1)]..., [_cs_replace(a, s, by) for a in ex.args[from:end]]...)
end

# The lines without the names in `defs` that hold only one of `fe` and the RE term. Both stand in one sum if
# the counts below find them together everywhere.
function _cs_inline(lines, defs, fe::Symbol, re::Symbol, k::Int)
    partial(l) = Meta.isexpr(l, :(=), 2) && l.args[1] in defs && (_cs_count_sym(l, fe) > 0) != (_cs_count_term(l, re, k) > 0)
    while any(partial, lines)
        i = findfirst(partial, lines)
        s, rhs = lines[i].args
        rest = lines[eachindex(lines) .!= i]
        # a definition that is left in place keeps the fixed effect or the RE term out of the pairs
        n = sum(l -> _cs_count_sym(l, s), rest; init = 0)
        (_cs_count_sym(rhs, s) > 0 || n * _cs_size(rhs) > 10_000) && return lines
        lines = Any[_cs_replace(l, s, rhs) for l in rest]
    end
    return lines
end

_cs_is_term(ex, re::Symbol, k::Int) =
    k == 0 ? ex === re : (
        ex isa Expr && ex.head === :ref && length(ex.args) == 2 &&
        ex.args[1] === re && ex.args[2] == k
    )

# occurrences of symbol `s` (as a value, not as the name of a called function)
function _cs_count_sym(ex, s::Symbol; skip = ())
    ex === s && return 1
    ex isa Expr || return 0
    ex.head === :call && ex.args[1] in skip && return 0
    args = ex.head === :call && ex.args[1] isa Symbol ? ex.args[2:end] : ex.args
    return sum((_cs_count_sym(a, s; skip) for a in args); init = 0)
end

function _cs_count_term(ex, re::Symbol, k::Int)
    _cs_is_term(ex, re, k) && return 1
    ex isa Expr || return 0
    args = ex.head === :call ? ex.args[2:end] : ex.args
    return sum((_cs_count_term(a, re, k) for a in args); init = 0)
end

# number of `+` calls having both `fe` and the RE term as direct arguments
function _cs_count_pairs(ex, fe::Symbol, re::Symbol, k::Int)
    ex isa Expr || return 0
    n = 0
    if ex.head === :call && ex.args[1] === :+
        args = ex.args[2:end]
        n += (count(==(fe), args) == 1 && count(a -> _cs_is_term(a, re, k), args) == 1)
    end
    args = ex.head === :call ? ex.args[2:end] : ex.args
    return n + sum((_cs_count_pairs(a, fe, re, k) for a in args); init = 0)
end

# number of `*` calls having `fe` and `exp` of the RE term (`sums`: or of a sum with it) as direct arguments
# (log-scale fe: fe * exp(η + x) = exp(log fe + η + x), the additive ridge on the transformed scale)
function _cs_count_mul_pairs(ex, fe::Symbol, re::Symbol, k::Int, sums::Bool)
    ex isa Expr || return 0
    n = 0
    if ex.head === :call && ex.args[1] === :*
        args = ex.args[2:end]
        insum(a) = _cs_is_term(a, re, k) ||
            (sums && Meta.isexpr(a, :call) && a.args[1] === :+ && count(b -> _cs_is_term(b, re, k), a.args[2:end]) == 1)
        isexpterm(a) = Meta.isexpr(a, :call, 2) && a.args[1] === :exp && insum(a.args[2])
        n += (count(==(fe), args) == 1 && count(isexpterm, args) == 1)
    end
    args = ex.head === :call ? ex.args[2:end] : ex.args
    return n + sum((_cs_count_mul_pairs(a, fe, re, k, sums) for a in args); init = 0)
end

# number of `*` calls having `fe` and the (scalar) RE symbol as direct arguments
# (fe * η with η log-normal: fe * η = fe e^δ * η e^{-δ}, a ridge in log η)
function _cs_count_prod_pairs(ex, fe::Symbol, re::Symbol)
    ex isa Expr || return 0
    n = 0
    if ex.head === :call && ex.args[1] === :*
        args = ex.args[2:end]
        n += (count(==(fe), args) == 1 && count(==(re), args) == 1)
    end
    args = ex.head === :call ? ex.args[2:end] : ex.args
    return n + sum((_cs_count_prod_pairs(a, fe, re) for a in args); init = 0)
end

"""
    _saem_detect_centering_pairs(dm, free_names) -> Vector{NamedTuple}

Pairs `(fe, re, k)` (k = 0 for a scalar RE, else the component) such that the free
fixed effect `fe` (scalar, identity scale, unbounded, absent from every RE distribution)
and the RE term occur in `@formulas`/`@preDifferentialEquation` only as two direct
arguments of the same `+` call, never in `@DifferentialEquation`/`@initialDE`, for a
`Normal`/`MvNormal` RE. Vector REs qualify only when every component is paired. With `sums = true`
nested sums and products of `exp` count as one sum, also when a part of it has a name of its own.
`limited = true` keeps fixed effects with a penalty or bounds, for a caller whose step respects them.
"""
function _saem_detect_centering_pairs(
        dm::DataModel, free_names::Vector{Symbol}; sums::Bool = :nested_sums in _EM_REFINEMENTS_ON, kw...
    )
    pairs = _cs_detect_pairs(dm, free_names; sums, kw...)
    # names only for what is left, so that they never change a pair found without them
    return sums ? _cs_detect_pairs(dm, free_names; sums, named = true, pairs, kw...) : pairs
end

@once function _cs_detect_pairs(
        dm::DataModel, free_names::Vector{Symbol}; lognormal::Bool = false,
        penalty::NamedTuple = NamedTuple(), extra_objective = nothing,
        lb = nothing, ub = nothing, constants_re::NamedTuple = NamedTuple(), skip_res = (),
        last_res = (), sums::Bool = true, limited::Bool = false, named::Bool = false,
        pairs = NamedTuple{(:fe, :re, :k, :mode), Tuple{Symbol, Symbol, Int, Symbol}}[]
    )
    # The shift after each M-step would undo an extra objective, and a penalty or bound unless it knows them (#421).
    # A pinned level of the RE would not be shifted, so a + η would change for it.
    pinned(re) = haskey(constants_re, re) && !isempty(getfield(constants_re, re))
    extra_objective === nothing || return pairs
    model = get_model(dm)
    fe = get_fixed(model)
    lines = Any[]
    append!(lines, get_formulas_ir(get_formulas(model)).lines)
    excluded = union!(Set{Symbol}(skip_res), _cs_read_elsewhere(model))
    # random effects in `last_res` are paired only with what the others leave
    re_order = let n = get_re_names(get_random(model))
        vcat(filter(!in(last_res), n), filter(in(last_res), n))
    end
    de = model.de
    if de !== nothing
        de.prede !== nothing && append!(lines, de.prede.meta.lines)
        de.de !== nothing && union!(excluded, de.de.meta.var_syms, de.de.meta.fun_syms)
        de.initial !== nothing && union!(excluded, de.initial.ir.var_syms, de.initial.ir.prop_syms)
    end
    defs = Set{Symbol}()
    named && ((lines, defs) = _cs_unfold(model, lines, excluded))
    unnamed = lines
    sums && (lines = map(_cs_normal_form, lines))
    function lines_for(a, re, k)
        named || return lines
        ls = _cs_inline(unnamed, defs, a, re, k)
        return ls === unnamed ? lines : map(_cs_normal_form, ls)
    end
    re_syms_map = get_re_syms(get_random(model))
    in_re_dists = Set{Symbol}()
    for (_, syms) in Base.pairs(re_syms_map)
        union!(in_re_dists, syms)
    end
    family = _saem_re_family_map(dm)
    θ0 = get_θ0_untransformed(fe)
    lo, hi = get_bounds_untransformed(fe)
    kinds = Dict(s.name => s.kind for s in get_transform(fe).specs)
    count_all(f, ls = lines) = sum((f(l) for l in ls); init = 0)
    candidates = Pair{Symbol, Symbol}[]      # fe => :add (identity) | :mul (log)
    unlimited = Set{Symbol}()
    for a in free_names
        a in in_re_dists && continue
        a in excluded && continue
        getproperty(θ0, a) isa Real || continue
        l, h = getproperty(lo, a), getproperty(hi, a)
        kind = get(kinds, a, nothing)
        kind in (:identity, :log) || continue
        free = !haskey(penalty, a) && !_em_user_bound_finite(lb, a) && !_em_user_bound_finite(ub, a) &&
            !isfinite(h) && (kind === :log ? 0 <= l <= EPSILON : !isfinite(l))
        free && push!(unlimited, a)
        (free || limited) && push!(candidates, a => kind === :log ? :mul : :add)
    end
    sort!(candidates; by = c -> !(first(c) in unlimited))
    for re in re_order
        fam = hasproperty(family, re) ? getproperty(family, re) : :unsupported
        fam in (:normal, :mvnormal) || continue
        (re in excluded || pinned(re) || any(p -> p.re === re, pairs)) && continue
        rc = get_laplace_cache(get_re_group_info(dm))
        ri = findfirst(==(re), get_re_names(rc))
        ri === nothing && continue
        dim = rc.is_scalar[ri] ? 0 : rc.dims[ri]
        ks = dim == 0 ? (0,) : Tuple(1:dim)
        # vector RE used unindexed anywhere -> not shiftable component-wise
        if dim > 0
            n_bare = count_all(l -> _cs_count_sym(l, re))
            n_ref = sum(k -> count_all(l -> _cs_count_term(l, re, k)), ks)
            n_bare == n_ref || continue      # every use of `re` is an indexed component
        end
        found = NamedTuple{(:fe, :re, :k, :mode), Tuple{Symbol, Symbol, Int, Symbol}}[]
        for k in ks
            for (a, mode) in candidates
                (any(p -> p.fe === a, pairs) || any(p -> p.fe === a, found)) && continue
                ls = lines_for(a, re, k)
                np = mode === :add ? count_all(l -> _cs_count_pairs(l, a, re, k), ls) :
                    count_all(l -> _cs_count_mul_pairs(l, a, re, k, sums), ls)
                np >= 1 || continue
                np == count_all(l -> _cs_count_sym(l, a), ls) || continue
                np == count_all(l -> _cs_count_term(l, re, k), ls) || continue
                push!(found, (fe = a, re = re, k = k, mode = mode))
                break                    # next component
            end
        end
        length(found) == length(ks) && append!(pairs, found)
    end
    lognormal || return pairs
    # Scale centering for a scalar log-normal RE entering only as a factor `fe * η`
    # (opt-in, MCEM): the shift is applied to log η, so `fe` may be on any scale.
    for re in re_order
        fam = hasproperty(family, re) ? getproperty(family, re) : :unsupported
        fam === :lognormal || continue
        (re in excluded || pinned(re) || any(p -> p.re === re, pairs)) && continue
        rc = get_laplace_cache(get_re_group_info(dm))
        ri = findfirst(==(re), get_re_names(rc))
        (ri === nothing || !rc.is_scalar[ri]) && continue
        for (a, mode) in candidates
            (any(p -> p.fe === a, pairs) || (mode === :add && !(a in unlimited))) && continue
            ls = lines_for(a, re, 0)
            np = count_all(l -> _cs_count_prod_pairs(l, a, re), ls)
            np >= 1 || continue
            np == count_all(l -> _cs_count_sym(l, a), ls) || continue
            np == count_all(l -> _cs_count_term(l, re, 0), ls) || continue
            push!(pairs, (fe = a, re = re, k = 0, mode = :lnmul))
            break
        end
    end
    return pairs
end

_em_user_bound_finite(::Nothing, ::Symbol) = false
_em_user_bound_finite(b::Number, ::Symbol) = isfinite(b)
function _em_user_bound_finite(b, a::Symbol)
    has = b isa NamedTuple ? haskey(b, a) : hasproperty(b, a)
    return has && any(isfinite, getproperty(b, a))
end

# Whether a declared bound can hold a parameter of the target. The log scale's own lower bound
# `EPSILON` does not count.
function _saem_target_is_bounded(dm::DataModel, target)
    fe = get_fixed(get_model(dm))
    lo, hi = get_bounds_untransformed(fe)
    syms = _saem_collect_target_symbols!(Symbol[], target)
    return any(get_transform(fe).specs) do spec
        spec.name in syms || return false
        islog = spec.mask === nothing ? spec.kind === :log : spec.mask .=== :log
        l, h = getproperty(lo, spec.name), getproperty(hi, spec.name)
        return any(isfinite.(h) .| (isfinite.(l) .& .!(islog .& (l .== EPSILON))))
    end
end

# A bound on one component of a vector mean moves the others, unless the covariance is diagonal.
function _saem_mean_partly_bounded(dm::DataModel, target, cov)
    θ0 = get_θ0_untransformed(get_fixed(get_model(dm)))
    sum(s -> length(getproperty(θ0, s)), _saem_collect_target_symbols!(Symbol[], target)) > 1 || return false
    diagonal = cov isa Tuple || (cov isa Symbol && !(getproperty(θ0, cov) isa AbstractMatrix))
    return !diagonal && _saem_target_is_bounded(dm, target)
end

# Fixed effects updated by the built-in closed-form M-step.
function _em_closed_form_targets(cfg)
    syms = Symbol[]
    cfg.builtin_stats_mode === :closed_form || return syms
    _saem_collect_target_symbols!(syms, cfg.re_cov_params)
    _saem_collect_target_symbols!(syms, cfg.re_mean_params)
    _saem_collect_target_symbols!(syms, cfg.resid_var_param)
    for v in values(cfg.hmm_emission_params)
        hasproperty(v, :target) && _saem_collect_target_symbols!(syms, v.target)
    end
    return unique!(syms)
end

# Closed-form updates use only the declared bounds; say so when a user bound is ignored.
# `cf_targets`: the parameters the closed-form M-step actually updates.
function _em_warn_closed_form_bounds(cf_targets, lb, ub, label::AbstractString)
    hit = filter(a -> _em_user_bound_finite(lb, a) || _em_user_bound_finite(ub, a), cf_targets)
    isempty(hit) ||
        @warn "$(label): lb/ub do not apply to closed-form M-step updates; ignored for $(join(hit, ", ")). Use builtin_stats = :none to enforce them."
    return nothing
end

# SAEM/MCEM `fit_bounds` (see `_fit_bounds_by_name`, #507): the user lb/ub bound the
# numeric M-step; closed-form targets and non-free parameters keep the declared bounds.
@once function _em_fit_bounds(fe, free_names, cf_targets, lb, ub, label::AbstractString)
    numeric = setdiff(free_names, cf_targets)
    lower_t, upper_t = get_bounds_transformed(fe)
    side = function (b, decl, opt)
        out = ComponentArray(Float64.(collect(decl)), getaxes(decl))
        b === nothing && return out
        if b isa Number
            v = Float64(b)
            b = NamedTuple(n => (d = getproperty(out, n); d isa Number ? v : fill(v, length(d))) for n in numeric)
        end
        return _merge_named_bound(fe, b, out, numeric, opt, label)
    end
    return (; lb = side(lb, lower_t, "lb"), ub = side(ub, upper_t, "ub"))
end

# SAEM/MCEM user lb/ub: a full-length plain vector is named over the free coordinates once,
# so each M-step sub-problem can take its own subset (#421).
@once function _em_named_bounds(b, θt::ComponentArray, free_names, label::AbstractString)
    (b === nothing || b isa Number || b isa NamedTuple || b isa ComponentArray) && return b
    ref = _ca_subset(θt, free_names)
    length(b) == length(ref) ||
        error("$(label): a plain-vector lb/ub has $(length(b)) entries but the model has $(length(ref)) free parameter coordinate(s) ($(join(string.(free_names), ", "))). Pass one bound per free coordinate, or name them with a NamedTuple.")
    return ComponentArray(collect(promote_type(eltype(b), Float64), b), getaxes(ref))
end

# Flat-b indices of every level of (re, k) in one batch.
function _cs_batch_indices(info::REBatchInfo, re_names, re::Symbol, k::Int)
    ri = findfirst(==(re), re_names)
    meta = get_re_info(info)[ri]
    return [k == 0 ? first(r) : r[k] for r in get_ranges(meta)]
end

# Random effects with a level whose individuals differ in their likelihood weight.
function _cs_mixed_weight_res(dm::DataModel)
    v = get_likelihood_weights(dm)
    rc = get_laplace_cache(get_re_group_info(dm))
    (v === nothing || rc === nothing) && return Symbol[]
    ids = get_ind_level_ids(rc)
    function mixed(ri)
        seen = Dict{Int, Float64}()
        return any(get!(seen, id, v[i]) != v[i] for i in eachindex(v) for id in ids[i][ri])
    end
    return Symbol[re for (ri, re) in enumerate(get_re_names(rc)) if mixed(ri)]
end

# Likelihood weight of every level of `re` in one batch, in the order of `_cs_batch_indices`
# (1 without likelihood weights; the levels of a paired RE carry one weight each).
function _cs_level_weights(dm::DataModel, info::REBatchInfo, re_names, re::Symbol)
    ri = findfirst(==(re), re_names)
    return Float64[_ind_lik_weight(dm, i) for i in get_reps(get_re_info(info)[ri])]
end

# Replace entry ix[j] of every stored and chain RE value of batch `bi` by f(value, j).
function _saem_map_b!(
        f::F, ix, bi::Int, info, b_current, b_chains, last_chain_params, sample_store, re_names
    ) where {F}
    isempty(ix) && return nothing
    function map_b!(v)
        for (j, i) in enumerate(ix)
            v[i] = f(v[i], j)
        end
        return v
    end
    cur = b_current[bi]
    # after sampling b_current[bi] is chain 1 itself; move it once
    any(b -> b === cur, b_chains[bi]) || map_b!(cur)
    foreach(map_b!, b_chains[bi])
    for snap in sample_store.snaps
        length(snap) >= bi && length(snap[bi]) >= maximum(ix) && map_b!(snap[bi])
    end
    for (c, st) in enumerate(last_chain_params[bi])
        if st isa _AdaptiveMHState
            map_b!(st.b_current)
        elseif st isa _SaemixMHState
            map_b!(st.b)
        elseif st isa NamedTuple
            last_chain_params[bi][c] = _b_to_last_params(b_chains[bi][c], info, re_names)
        elseif st isa AbstractVector
            last_chain_params[bi][c] = map_b!(copy(st))
        end
    end
    return nothing
end

# The pairs of each random effect (all components of a vector RE).
_cs_groups(pairs) = [filter(p -> p.re === re, pairs) for re in unique(p.re for p in pairs)]

# Shifts of the fixed effects paired with one random effect (see the section comment): γ times
# the solution δ of Σ w c_k P_k (e_k - δ) = 0 over draws and levels, with e_k = η_k - μ_k (log η_k
# for a log-normal), P_k the prior precision of level k and c_k its likelihood weight (1 without `lik`:
# the update of the prior mean of an effect has no likelihood weights). Empty when
# there is nothing to average. `draws(bi)` iterates the draws of a batch, `ws(bi)` gives their
# weights (nothing: no draws).
function _cs_shift(ps, dm::DataModel, batch_infos, θu, cache, re_names, γ, draws::F, ws::G; lik = true, kw...) where {F, G}
    re, lnm, d = first(ps).re, first(ps).mode === :lnmul, length(ps)
    ri = findfirst(==(re), re_names)
    dists = _re_dists_by_batch(dm, θu, cache, re)
    moms = [
        get_n_b(info) == 0 ? Tuple{Vector{Float64}, Matrix{Float64}}[] : map(_saem_re_moments, dists(info))
            for info in batch_infos
    ]
    # one covariance for all levels: the plain mean, in the arithmetic used before #660
    plain = allequal(m[2] for mb in moms for m in mb)
    N, D, n = zeros(d), zeros(d, d), 0.0
    for (bi, info) in enumerate(batch_infos)
        (get_n_b(info) == 0 || iszero(_batch_weight(dm, get_inds(info)))) && continue
        w = ws(bi)
        w === nothing && continue
        ix = [[p.k == 0 ? first(r) : r[p.k] for p in ps] for r in get_ranges(get_re_info(info)[ri])]
        c = lik ? _cs_level_weights(dm, info, re_names, re) : ones(length(ix))
        P = plain ? nothing : [inv(Symmetric(m[2])) for m in moms[bi]]
        for (m, b) in enumerate(draws(bi)), li in eachindex(ix)
            x, loc = view(b, ix[li]), moms[bi][li][1]
            lnm && !(x[1] > 0 && isfinite(loc[1])) && continue
            e = (lnm ? log.(x) : x) .- loc
            wl = w[m] * c[li]
            if plain
                N .+= wl .* e
                n += wl
            else
                N .+= wl .* (P[li] * e)
                D .+= wl .* P[li]
            end
        end
    end
    lim = _cs_limits(ps, dm, θu; kw...)
    if lim !== nothing
        if plain
            n == 0 && return Float64[]
            P1 = inv(Symmetric(first(m for mb in moms for m in mb)[2]))
            return _cs_prior_shift(ps, θu, lim.prior, n .* Matrix(P1), P1 * N, γ; lim.lo, lim.hi)
        end
        return all(iszero, D) ? Float64[] : _cs_prior_shift(ps, θu, lim.prior, D, N, γ; lim.lo, lim.hi)
    end
    plain && return n == 0 ? Float64[] : γ .* N ./ n
    return all(iszero, D) ? Float64[] : D \ (γ .* N)
end

# Names that something outside the lines of the formulas reads: a crossing, or the helpers of a recursion.
function _cs_read_elsewhere(model)
    out = Set{Symbol}(c.threshold for c in get_formulas_crossings(get_formulas(model)))
    prede = model.de === nothing ? nothing : model.de.prede
    prede !== nothing && _has_recursion(get_helper_funs(model)) && union!(out, get_prede_names(prede))
    return out
end

# What a shift of the fixed effects in `ps` has to respect: `prior`, -log prior (SAEMMAP, MCEMMAP) plus penalty, which
# changes along the ridge, and the range lo <= δ <= hi in which the fixed effects stay inside `bounds`
# (lb and ub on the transformed scale). `nothing` if there is nothing to respect.
function _cs_limits(ps, dm::DataModel, θu; prior = nothing, penalty = NamedTuple(), bounds = nothing)
    fe = get_fixed(get_model(dm))
    has_prior = prior !== nothing && any(p -> !(getfield(get_priors(fe), p.fe) isa Priorless), ps)
    has_penalty = any(p -> haskey(penalty, p.fe), ps)
    ranges = [bounds === nothing ? (-Inf, Inf) : _cs_range(p, fe, θu, bounds) for p in ps]
    (has_prior || has_penalty || any(r -> any(isfinite, r), ranges)) || return nothing
    neg(θ) = (has_prior ? prior(θ) : 0) + (has_penalty ? _penalty_value(θ, penalty) : 0)
    return (; prior = neg, lo = first.(ranges), hi = last.(ranges))
end

function _cs_range(p, fe, θu, bounds)
    j = max(get(p, :i, 0), 1)
    x, l, h = getproperty(θu, p.fe)[j], getproperty(bounds.lb, p.fe)[j], getproperty(bounds.ub, p.fe)[j]
    scale = only(s for s in get_transform(fe).specs if s.name === p.fe).kind
    if p.mode in (:mul, :lnmul)
        scale === :log || return (-Inf, Inf)
        lo, hi = l - log(x), h - log(x)
    else
        # at most 90 % of the way to the end of a log or logit scale, which is at infinity there
        a, b = _scale_domain(fe, p.fe, j)
        lo = isfinite(l) ? _scalar_inverse(scale, l) - x : 0.9 * (a - x)
        # not on to 0, where the fit has no end if the best value is 0
        scale === :log && !isfinite(l) && (lo = max(lo, 1.0e-8 - x))
        hi = isfinite(h) ? _scalar_inverse(scale, h) - x : 0.9 * (b - x)
    end
    return (min(lo, 0.0), max(hi, 0.0))
end

# argmax_δ N'δ - δ'Dδ/(2γ) + log p(θ(δ)) in the box lo <= δ <= hi, θ(δ) the parameters with the fixed effects of
# `ps` shifted (`prior` returns -log p); Newton from the prior-free shift γ (D \ N), with backtracking. The step size γ
# stands inside, so that a fixed effect that belongs at its bound gets there with γ < 1 as well. A
# coordinate at its bound stays there while its step points outward, and the others still move. The gradient at
# δ = 0 is that of the log-likelihood plus log p, so the step is zero where the usual updates under the bounds are stationary.
function _cs_prior_shift(ps, θu, prior, D, N, γ; lo = fill(-Inf, length(N)), hi = fill(Inf, length(N)), solve::S = \) where {S}
    θ_of(δ) = _cs_slope_step!(ComponentArray(eltype(δ).(collect(θu)), getaxes(θu)), (; cols = ps), δ)
    P = D ./ γ
    F(δ) = dot(N, δ) - dot(δ, P * δ) / 2 - prior(θ_of(δ))
    outward(δ, s) = ((δ .<= lo) .& (s .< 0)) .| ((δ .>= hi) .& (s .> 0))
    function climb(δ)
        for _ in 1:50
            g = ForwardDiff.gradient(F, δ)
            H = ForwardDiff.hessian(F, δ)
            (all(isfinite, g) && all(isfinite, H)) || break
            free, step = .!outward(δ, g), zeros(length(δ))
            while any(free)
                # Newton where F is concave, else a D-preconditioned gradient step
                Hf, gf = H[free, free], g[free]
                step[free] = isposdef(Symmetric(-Hf)) ? -solve(Symmetric(Hf), gf) : solve(P[free, free], gf)
                out = free .& outward(δ, step)
                any(out) || break
                free .&= .!out
                step .= 0
            end
            # up to the first bound
            room = [s > 0 ? (h - d) / s : s < 0 ? (l - d) / s : Inf for (d, s, l, h) in zip(δ, step, lo, hi)]
            at(t) = [t >= r ? (s > 0 ? h : l) : d + t * s for (d, s, l, h, r) in zip(δ, step, lo, hi, room)]
            f0, t0 = F(δ), min(1.0, minimum(room))
            t = t0
            while !(F(at(t)) >= f0) && t > 1.0e-10 * t0
                t /= 2
            end
            t > 1.0e-10 * t0 || break
            δ = at(t)
            maximum(abs, t * step) < 1.0e-12 && break
        end
        return δ
    end
    # A prior that is not log-concave can give several maxima, and lower values on the way to the best one.
    none = zeros(length(N))
    steps = [climb(δ) for δ in (clamp.(solve(P, N), lo, hi), none) if isfinite(F(δ))]
    return argmax(δ -> (f = F(δ); isnan(f) ? oftype(f, -Inf) : f), push!(steps, none))
end

"""
    _saem_center!(pairs, θu, b_current, b_chains, last_chain_params, sample_store, ...)

One centering step (see the section comment): returns the shifted natural-scale θ and the
smoothed statistics; shifts every stored/chain RE value of the paired terms by -δ in place.
For a log-normal η that enters as `a * η` the shift acts on log η.
"""
function _saem_center!(
        pairs, θu, dm::DataModel, batch_infos, b_current, b_chains, last_chain_params,
        sample_store, const_cache, cache, re_names, n_chains::Int, γ::Real = 1, stats = nothing;
        prior = nothing, penalty = NamedTuple(), bounds = nothing
    )
    θn = copy(θu)
    # the RE prior term of each batch carries its batch weight
    # (the prior shift needs the chain mean: per-chain weights then sum to the batch weight)
    nc = prior === nothing && !any(p -> haskey(penalty, p.fe), pairs) ? 1 : n_chains
    ws(bi) = fill(_batch_weight(dm, get_inds(batch_infos[bi])) / nc, n_chains)
    draws(bi) = view(b_chains[bi], 1:n_chains)
    # SA step γ: an undamped shift would carry one iteration's Monte Carlo noise into `fe`
    for ps in _cs_groups(pairs), (p, δ) in zip(ps, _cs_shift(ps, dm, batch_infos, θu, cache, re_names, γ, draws, ws; prior, penalty, bounds))
        lnm = p.mode === :lnmul      # the shift acts on log η
        idx = [_cs_batch_indices(info, re_names, p.re, p.k) for info in batch_infos]
        (isfinite(δ) && δ != 0) || continue
        # :add -> a + δ ; :mul (log-scale a) -> log a + δ
        setproperty!(
            θn, p.fe, p.mode === :mul || lnm ? getproperty(θn, p.fe) * exp(δ) :
                getproperty(θn, p.fe) + δ
        )
        if lnm && stats !== nothing && haskey(stats.re, p.re)
            st = getfield(stats.re, p.re)
            st = merge(st, (; mean = st.mean .- δ, second = st.second .- 2δ .* st.mean .+ δ^2))
            stats = merge(stats, (; re = merge(stats.re, NamedTuple{(p.re,)}((st,)))))
        end
        for bi in eachindex(batch_infos)
            _saem_map_b!(
                (x, _) -> lnm ? x * exp(-δ) : x - δ, idx[bi], bi, batch_infos[bi], b_current, b_chains,
                last_chain_params, sample_store, re_names
            )
        end
    end
    return θn, stats
end

# ---------------------------------------------------------------------------
# Centering on a second grouping level
#
# In `eta + b` with eta ~ N(mu, ω) per person and b ~ N(0, τ) per site, the data fix mu + b but
# not its parts. An EM step then moves mu by only ω² / (ω² + σ² + m τ²) of the distance (balanced linear
# normal model, m persons per site, σ² the noise variance of the mean of a person). mu + δ, eta + δ, b - δ
# leaves the likelihood and the prior of eta unchanged: the best δ is the mean of b, as in the step above,
# and it is zero at the EM fixed points.
# `with = :none`: the mean stands in the same sum, `a + eta + b`; the pairs above center it on
# the first effect only.
# ---------------------------------------------------------------------------
function _saem_level_pairs(
        dm::DataModel, free_names, center_pairs; penalty = NamedTuple(), extra_objective = nothing,
        lb = nothing, ub = nothing, constants_re = NamedTuple(), skip_res = (), map_fit::Bool = false, on::Bool = true
    )
    pairs = @NamedTuple{fe::Symbol, with::Symbol, kw::Int, re::Symbol, k::Int, mode::Symbol}[]
    # shortcut: off for SAEMMAP and MCEMMAP, whose prior changes along the ridge; pass `prior` to `_cs_shift` when they need it
    on && extra_objective === nothing && !map_fit || return pairs
    model = get_model(dm)
    exprs = get_re_dist_exprs(get_random(model))
    re_names = collect(Symbol, get_re_names(get_random(model)))
    lower, upper = get_bounds_untransformed(get_fixed(model))
    q2 = _partition_q1_q2_names(model, collect(Symbol, free_names)).q2
    lines = Any[get_formulas_ir(get_formulas(model)).lines...]
    model.de === nothing || model.de.prede === nothing || append!(lines, model.de.prede.meta.lines)
    lines = map(_cs_normal_form, lines)
    count_all(f) = sum(f, lines; init = 0)
    movable(re) = !(re in skip_res) && !(haskey(constants_re, re) && !isempty(getfield(constants_re, re)))
    # mean of component k of a random effect as written in its distribution
    # shortcut: a mean given as one vector parameter, MvNormal(μ, Ω), is not paired; pairs need its components for that
    function entry(re, k)
        args = getproperty(exprs, re).args
        length(args) > 1 || return 0     # Normal()
        m = args[2]
        k == 0 && return m
        Meta.isexpr(m, :call, 2) && m.args[1] === :zeros && return 0
        return Meta.isexpr(m, :vect) && k <= length(m.args) ? m.args[k] : nothing
    end
    for (r1, k1, r2, k2) in _saemixmh_sum_pairs(dm, re_names), (w, kw, re, k) in ((r1, k1, r2, k2), (r2, k2, r1, k1))
        (movable(w) && movable(re) && entry(re, k) isa Number) || continue
        i = findfirst(p -> p.re === w && p.k == kw && p.mode in (:add, :mul), center_pairs)
        if i === nothing
            a, with, mode = entry(w, kw), w, :add
            (a isa Symbol && a in q2 && sum(r -> _cs_count_sym(getproperty(exprs, r), a), re_names) == 1) || continue
        else
            a, with, mode = center_pairs[i].fe, :none, center_pairs[i].mode
            n = count_all(l -> mode === :add ? _cs_count_pairs(l, a, re, k) : _cs_count_mul_pairs(l, a, re, k, true))
            n == count_all(l -> _cs_count_sym(l, a)) == count_all(l -> _cs_count_term(l, re, k)) || continue
        end
        any(p -> p.re === re && p.k == k, pairs) || any(p -> p.re === re, center_pairs) || haskey(penalty, a) ||
            getproperty(lower, a) > (mode === :mul ? EPSILON : -Inf) || isfinite(getproperty(upper, a)) ||
            _em_user_bound_finite(lb, a) || _em_user_bound_finite(ub, a) || push!(pairs, (; fe = a, with, kw, re, k, mode))
    end
    # a vector effect only when all its components are paired, and in the same way
    dims = get_laplace_cache(get_re_group_info(dm)).dims
    same(p, q) = p.re === q.re && (p.with === :none) == (q.with === :none)
    return filter(p -> p.k == 0 || count(q -> same(p, q), pairs) == dims[findfirst(==(p.re), re_names)], pairs)
end

function _saem_center_levels!(
        pairs, θu, dm::DataModel, batch_infos, b_current, b_chains, last_chain_params,
        sample_store, cache, re_names, n_chains::Int, γ::Real, stats
    )
    θn = copy(θu)
    ws(bi) = fill(_batch_weight(dm, get_inds(batch_infos[bi])), n_chains)
    draws(bi) = view(b_chains[bi], 1:n_chains)
    for ps in _cs_groups(pairs), (p, δ) in zip(ps, _cs_shift(ps, dm, batch_infos, θn, cache, re_names, γ, draws, ws; lik = first(ps).with === :none))
        (isfinite(δ) && δ != 0) || continue
        setproperty!(θn, p.fe, p.mode === :mul ? getproperty(θn, p.fe) * exp(δ) : getproperty(θn, p.fe) + δ)
        for (re, k, s) in ((p.re, p.k, -δ), (p.with, p.kw, δ))
            re === :none && continue
            for (bi, info) in enumerate(batch_infos)
                _saem_map_b!(
                    (x, _) -> x + s, _cs_batch_indices(info, re_names, re, k), bi, info, b_current, b_chains,
                    last_chain_params, sample_store, re_names
                )
            end
            (stats === nothing || !haskey(stats.re, re)) && continue
            st = getfield(stats.re, re)
            # taken about the known mean, which moves with this effect
            re === p.with && st.known_mean && continue
            v = zeros(length(st.mean))
            v[max(k, 1)] = s
            st = merge(st, (; mean = st.mean .+ v, second = st.second .+ v * st.mean' .+ st.mean * v' .+ v * v'))
            stats = merge(stats, (; re = merge(stats.re, NamedTuple{(re,)}((st,)))))
        end
    end
    return θn, stats
end

# MCEM counterpart.
function _mcem_center_levels!(
        pairs, θu, dm::DataModel, batch_infos, samples_by_batch, weights_by_batch, proposal_blocks, last_params, cache, re_names
    )
    θn = copy(θu)
    function ws(bi)
        isassigned(samples_by_batch, bi) || return nothing
        wb, nS = _batch_weight(dm, get_inds(batch_infos[bi])), size(samples_by_batch[bi], 2)
        return weights_by_batch === nothing || !isassigned(weights_by_batch, bi) ?
            fill(wb / nS, nS) : wb .* weights_by_batch[bi] ./ sum(weights_by_batch[bi])
    end
    draws(bi) = eachcol(samples_by_batch[bi])
    for ps in _cs_groups(pairs), (p, δ) in zip(ps, _cs_shift(ps, dm, batch_infos, θn, cache, re_names, 1, draws, ws; lik = first(ps).with === :none))
        (isfinite(δ) && δ != 0) || continue
        setproperty!(θn, p.fe, p.mode === :mul ? getproperty(θn, p.fe) * exp(δ) : getproperty(θn, p.fe) + δ)
        for (re, k, s) in ((p.re, p.k, -δ), (p.with, p.kw, δ)), (bi, info) in enumerate(batch_infos)
            re === :none && continue
            # the running mean of the importance-sampling proposals, as in `_mcem_center!`
            if proposal_blocks !== nothing
                μ_run = proposal_blocks[bi][findfirst(==(re), re_names)].μ_run
                length(μ_run) >= max(k, 1) && (μ_run[max(k, 1)] += s)
            end
            for i in _cs_batch_indices(info, re_names, re, k)
                isassigned(samples_by_batch, bi) && (samples_by_batch[bi][i, :] .+= s)
                # shortcut: moves the warm start of the default sampler only, the others start from the old draw
                last_params[bi] isa _SaemixMHState && (last_params[bi].b[i] += s)
            end
        end
    end
    return θn
end

# ---------------------------------------------------------------------------
# Centering of covariate coefficients
#
# In `a + b * x + eta` with a covariate x that is constant on every level of eta, the draws of eta already contain
# the present b * x, and with precise data an EM step moves b by a tiny part of the distance only.
# a + δ0, b + δ1, eta - δ0 - δ1 * x leaves the likelihood unchanged. The best (δ0, δ1) for the prior of eta is the
# generalized least squares fit of eta - E[eta] on (1, x), over levels and draws. It is zero at the EM fixed points.
# If a is the mean in the distribution of eta, a + δ0 alone takes the place of the shift of eta by δ0.
#
# A covariate that changes within a level (`:vary`) moves with its mean on the level: eta - δ1 * mean(x). The likelihood
# then still depends on δ1, through x - mean(x), so δ maximizes both terms, log p(y | b + δ1, eta - δ1 * mean(x)) and the
# log prior density of eta, over the draws (one damped Newton step). The slope of this sum at δ = 0 has the expectation
# of the score in b, because E[d/d eta log p(y, eta)] = 0, so the expected step is zero at the EM fixed points as well.
# ---------------------------------------------------------------------------
const _CS_COVARIATE_FUNS = (:+, :-, :*, :/, :^, :log, :log2, :log10, :log1p, :exp, :sqrt, :abs, :min, :max, :(==), :(!=), :<, :>, :<=, :>=)

# Value of an expression of constant covariates and numbers for one individual, NaN for every other expression.
function _cs_covariate_value(ex, cov)
    v = if ex isa Symbol
        get(cov, ex, NaN)
    elseif Meta.isexpr(ex, :., 2) && ex.args[1] isa Symbol && ex.args[2] isa QuoteNode && haskey(cov, ex.args[1])
        x = cov[ex.args[1]]
        hasproperty(x, ex.args[2].value) ? getproperty(x, ex.args[2].value) : NaN
    elseif Meta.isexpr(ex, :call) && ex.args[1] in _CS_COVARIATE_FUNS
        as = [_cs_covariate_value(a, cov) for a in ex.args[2:end]]
        any(isnan, as) && return NaN     # NaN != 1 would be true
        try
            getfield(Base, ex.args[1])(as...)
        catch err
            err isa DomainError || rethrow()
            NaN
        end
    else
        ex
    end
    return v isa Real ? Float64(v) : NaN
end

# Differences as sums, `g^b` as `exp(b * log(g))` and a log-normal effect as `exp` of its log, before `_cs_normal_form`.
function _cs_slope_form(ex, coefs, lognormals)
    ex isa Symbol && ex in lognormals && return Expr(:call, :exp, ex)
    ex isa Expr || return ex
    ex.head === :call || return Expr(ex.head, [_cs_slope_form(a, coefs, lognormals) for a in ex.args]...)
    f, as = ex.args[1], [_cs_slope_form(a, coefs, lognormals) for a in ex.args[2:end]]
    f === :- && length(as) == 1 && return Expr(:call, :*, -1, as[1])
    f === :- && length(as) == 2 && return Expr(:call, :+, as[1], Expr(:call, :*, -1, as[2]))
    f === :^ && length(as) == 2 && as[2] in coefs && return Expr(:call, :exp, Expr(:call, :*, as[2], Expr(:call, :log, as[1])))
    return Expr(:call, f, as...)
end

# The factors g of all products `b * g` that stand in one sum with the random effect.
function _cs_slope_factors!(out, ex, b::Symbol, re::Symbol, k::Int)
    # a local name can hide a covariate; the coefficient is then counted without a factor and left out
    (ex isa Expr && !(ex.head in (:let, :block, :->, :function, :generator))) || return out
    args = ex.head === :call ? ex.args[2:end] : ex.args
    if Meta.isexpr(ex, :call) && ex.args[1] === :+ && count(a -> _cs_is_term(a, re, k), args) == 1
        hits = filter(a -> Meta.isexpr(a, :call) && a.args[1] === :* && count(==(b), a.args) == 1, args)
        length(hits) == 1 && push!(out, Expr(:call, :*, filter(!=(b), only(hits).args[2:end])...))
    end
    foreach(a -> _cs_slope_factors!(out, a, b, re, k), args)
    return out
end

# Value of the covariate expression g on every level of a random effect, for a `:vary` one its mean over the rows of the
# level. `nothing` if g has no value, or if more than a fifth of its variance is within the levels: with precise data an EM step
# removes about this share of the error in the coefficient, which is fast enough.
function _cs_level_values(g, covs, dm::DataModel, re::Symbol, ids, n_levels::Int, rows)
    pos = getfield(get_re_group_info(dm).index_by_individual, re).unique_pos_obs
    on = [Float64[] for _ in 1:n_levels]
    for (i, cov) in enumerate(covs)
        v = _cs_covariate_value(g, cov)
        if isnan(v)
            foreach((l, r) -> push!(on[l], _cs_covariate_value(g, r)), ids[i][pos[i]], rows()[i])
        else
            foreach(l -> push!(on[l], v), ids[i])
        end
    end
    all(v -> all(isfinite, v), on) || return nothing
    all(allequal, on) && return (; x = [isempty(v) ? 0.0 : first(v) for v in on], mode = :slope)
    x, x̄ = [isempty(v) ? 0.0 : mean(v) for v in on], mean(Iterators.flatten(on))
    within, between = sum(sum(abs2, v .- m; init = 0.0) for (v, m) in zip(on, x)), sum(length(v) * abs2(m - x̄) for (v, m) in zip(on, x))
    return 4 * within < between ? (; x, mode = :vary) : nothing
end

# Per random effect the columns of the regression: coefficients (`:slope`, `:vary`), centered fixed effects (modes of
# `center_pairs`) and means in its distribution (`:mean`, entry `i` of a vector). `x`: the values per level.
function _saem_slope_terms(
        dm::DataModel, free_names, center_pairs; extra_objective = nothing,
        constants_re = NamedTuple(), skip_res = (), on::Bool = true, label = "SAEM"
    )
    Col = @NamedTuple{fe::Symbol, i::Int, k::Int, mode::Symbol, x::Vector{Float64}}
    terms = @NamedTuple{re::Symbol, lnm::Bool, cols::Vector{Col}, nw::_SAEMNewton}[]
    rc = get_laplace_cache(get_re_group_info(dm))
    (on && extra_objective === nothing && rc !== nothing) || return terms
    model = get_model(dm)
    fe = get_fixed(model)
    lines = Any[get_formulas_ir(get_formulas(model)).lines...]
    excluded = union!(Set{Symbol}(skip_res), _cs_read_elsewhere(model))
    de = model.de
    if de !== nothing
        de.prede !== nothing && prepend!(lines, de.prede.meta.lines)
        de.de !== nothing && union!(excluded, de.de.meta.var_syms, de.de.meta.fun_syms)
        de.initial !== nothing && union!(excluded, de.initial.ir.var_syms, de.initial.ir.prop_syms)
    end
    θ0 = get_θ0_untransformed(fe)
    movable = Set(s.name for s in get_transform(fe).specs if s.name in free_names && s.mask === nothing && (s.kind in (:identity, :log) || _is_logit_scale(s.kind)))
    in_dists = Set{Symbol}(s for (_, syms) in Base.pairs(get_re_syms(get_random(model))) for s in syms)
    coefs = [b for b in free_names if !(b in excluded) && !(b in in_dists) && getproperty(θ0, b) isa Real && b in movable]
    isempty(coefs) && return terms
    q2 = _partition_q1_q2_names(model, collect(Symbol, free_names)).q2
    family, exprs = _saem_re_family_map(dm), get_re_dist_exprs(get_random(model))
    names = collect(Symbol, get_re_names(rc))
    fam(re) = hasproperty(family, re) ? getproperty(family, re) : :unsupported
    lognormals = [re for (ri, re) in enumerate(names) if fam(re) === :lognormal && rc.is_scalar[ri]]
    own = Set{Symbol}((keys(get_helper_funs(model))..., keys(get_model_funs(model))...))     # a helper can be called `max`
    lines, defs = _cs_unfold(model, lines, excluded)
    unnamed = Any[_cs_slope_form(_rename_helper_calls(l, own), coefs, lognormals) for l in lines]
    lines = map(_cs_normal_form, unnamed)
    count_all(f, ls = lines) = sum(f, ls; init = 0)
    ids, rows = get_ind_level_ids(rc), nothing
    # covariates, and names for expressions of them
    named = filter(l -> Meta.isexpr(l, :(=), 2) && l.args[1] in defs, unnamed)
    function with_names(cov, ls = named)
        out = Dict{Symbol, Any}(Base.pairs(cov))
        foreach(l -> out[l.args[1]] = _cs_covariate_value(l.args[2], out), ls)
        return out
    end
    covs = [with_names(get_const_cov(ind)) for ind in get_individuals(dm)]
    function vary_rows()
        rows === nothing || return rows
        # the states of a recursion take the place of the covariates of the same names
        rec = _has_recursion(get_helper_funs(model))
        raw = [[rec ? get_const_cov(ind) : merge(get_const_cov(ind), r) for r in rs] for (ind, rs) in zip(get_individuals(dm), _build_vary_cache(dm))]
        one = with_names(first(Iterators.flatten(raw)))
        ls = filter(l -> !(one[l.args[1]] isa Real && isnan(one[l.args[1]])), named)
        return rows = isempty(ls) ? raw : [with_names.(rs, Ref(ls)) for rs in raw]
    end
    # the mean of component k in the distribution, if it is a parameter of its own
    function mean_column(re, k, dim, n_levels)
        args = getproperty(exprs, re).args
        m = length(args) > 1 ? args[2] : nothing
        i = k > 0 && m isa Symbol ? k : 0
        Meta.isexpr(m, :vect) && k > 0 && (m = k <= length(m.args) ? m.args[k] : nothing)
        # likelihood weights do not enter the update of a mean
        (m isa Symbol && m in q2 && m in movable && get_likelihood_weights(dm) === nothing) || return nothing
        p = getproperty(θ0, m)
        (i > 0 ? length(p) == dim && p isa AbstractVector : p isa Real) || return nothing
        sum(r -> _cs_count_sym(getproperty(exprs, r), m), names) == 1 || return nothing
        return (; fe = m, i, k, mode = :mean, x = ones(n_levels))
    end
    for (ri, re) in enumerate(names)
        (fam(re) in (:normal, :mvnormal) || re in lognormals) && !(re in excluded) || continue
        haskey(constants_re, re) && !isempty(getfield(constants_re, re)) && continue
        ks = rc.is_scalar[ri] ? (0:0) : (1:rc.dims[ri])
        uses = [count_all(l -> _cs_count_term(l, re, k)) for k in ks]
        # a vector effect only if every use names a component
        first(ks) == 0 || count_all(l -> _cs_count_sym(l, re)) == sum(uses) || continue
        cols, n_levels = Col[], length(get_re_index(rc)[ri].levels)
        for (n, k) in zip(uses, ks), b in coefs
            (n >= 1 && !any(c -> c.fe === b, cols)) || continue
            ls = _cs_inline(unnamed, defs, b, re, k)
            ls = ls === unnamed ? lines : map(_cs_normal_form, ls)
            gs = foldl((o, l) -> _cs_slope_factors!(o, l, b, re, k), ls; init = Any[])
            n = count_all(l -> _cs_count_term(l, re, k), ls)
            (n >= 1 && n == length(gs) == count_all(l -> _cs_count_sym(l, b), ls)) || continue
            xs = [_cs_level_values(g, covs, dm, re, getindex.(ids, ri), n_levels, vary_rows) for g in gs]
            first(xs) !== nothing && allequal(xs) || continue
            push!(cols, (; fe = b, i = 0, k, first(xs).mode, first(xs).x))
        end
        isempty(cols) && continue
        for k in ks
            j = findfirst(p -> p.re === re && p.k == k, center_pairs)
            c = j === nothing ? mean_column(re, k, length(ks), n_levels) :
                (; center_pairs[j].fe, i = 0, k, center_pairs[j].mode, x = ones(n_levels))
            c === nothing || push!(cols, c)
        end
        push!(terms, (; re, lnm = re in lognormals, cols, nw = _SAEMNewton()))
    end
    # one exact step per coefficient is enough
    exact = Set(c.fe for t in terms for c in t.cols if c.mode === :slope)
    foreach(t -> filter!(c -> !(c.mode === :vary && c.fe in exact), t.cols), terms)
    filter!(t -> any(c -> c.mode in (:slope, :vary), t.cols), terms)
    for t in terms
        @info "$label: centering covariate coefficients on the random effect $(t.re): $(join([c.fe for c in t.cols if c.mode in (:slope, :vary)], ", "))"
    end
    return terms
end

# A x = v without a step along directions that change nothing (collinear covariates).
function _cs_least_squares(A, v)
    s = [a != 0 ? sqrt(abs(a)) : 1.0 for a in diag(A)]
    return (pinv(A ./ s ./ s'; rtol = 1.0e-10) * (v ./ s)) ./ s
end

# Weighted sum of log p(y | η) over the draws bs of a batch as a function of the shifts u of the coefficients `fe`, with
# the draws moved along: entry ix[j] loses loss[j, :]' * u.
struct _CSVaryLogf{D, I, T, C, L, B}
    dm::D
    info::I
    θ::T
    const_cache::C
    cache::L
    bs::B
    w::Vector{Float64}
    fe::Vector{Symbol}
    ix::Vector{Int}
    loss::Matrix{Float64}
    lnm::Bool
end
function (f::_CSVaryLogf)(u)
    θ = ComponentArray(Vector{promote_type(eltype(f.θ), eltype(u))}(collect(f.θ)), getaxes(f.θ))
    foreach((s, d) -> setproperty!(θ, s, getproperty(θ, s) + d), f.fe, u)
    s, ll = f.loss * u, zero(eltype(θ))
    for (w, b0) in zip(f.w, f.bs)
        iszero(w) && continue
        b = Vector{eltype(u)}(b0)
        foreach((i, d) -> b[i] = f.lnm ? b[i] * exp(-d) : b[i] - d, f.ix, s)
        ll += w * _mcem_obs_logf_batch(f.dm, f.info, θ, b, f.const_cache, f.cache)
    end
    return ll
end

# Value, and with `grad` the gradient, of the outcome log-likelihood over all draws in the shifts u of the `:vary` columns `cols`.
function _cs_vary_outcome(u, grad::Bool, cols, t, dm::DataModel, batch_infos, θu, re_names, draws::F, ws::G, ctx) where {F, G}
    ri, q = findfirst(==(t.re), re_names), length(cols)
    fe, ks = [c.fe for c in cols], unique(max(c.k, 1) for c in cols)
    vals, grads = zeros(length(batch_infos)), zeros(q, length(batch_infos))
    _saem_foreach_batch(dm, ctx.ll_cache, length(batch_infos), ctx.serialization) do bi, cache
        info = batch_infos[bi]
        w = iszero(_batch_weight(dm, get_inds(info))) ? nothing : ws(bi)
        w === nothing && return nothing
        meta = get_re_info(info)[ri]
        ix = Int[r[k] for r in get_ranges(meta) for k in ks]
        at = [(l, k) for l in get_levels(get_re_map(meta)) for k in ks]
        loss = Float64[max(c.k, 1) == k ? c.x[l] : 0.0 for (l, k) in at, c in cols]
        f = _CSVaryLogf(dm, info, θu, ctx.const_cache, cache, draws(bi), convert(Vector{Float64}, w), fe, ix, loss, t.lnm)
        grad || (vals[bi] = f(u); return nothing)
        cfg = ForwardDiff.GradientConfig(_SAEMScaleTag(), u, ForwardDiff.Chunk(q))
        r = _fd(ForwardDiff.gradient!, ForwardDiff.DiffResults.GradientResult(u), f, u, cfg, Val(false))
        vals[bi] = ForwardDiff.DiffResults.value(r)
        grads[:, bi] = ForwardDiff.DiffResults.gradient(r)
        return nothing
    end
    return sum(vals), vec(sum(grads; dims = 2))
end

# γ times the Newton step on outcome(δ of the `:vary` columns vs) + prior_part(δ), where `prior_part` is v'δ - δ'Aδ/2 plus
# the log prior and minus the penalty of the parameters, halved until it does not lower this sum. `shift` maximizes a
# quadratic plus the latter two within the bounds. The Hessian of the outcome part is kept as in
# `_saem_newton_step!`.
function _cs_vary_shift(t, vs, A, v, shift, prior_part, outcome)
    q = length(vs)
    f0, g = try
        outcome(zeros(q), true)
    catch err
        err isa InterruptException && rethrow()
        @warn "The outcome log-likelihood cannot be differentiated in the random effects; the coefficients $([c.fe for c in t.cols[vs]]) are not centered." exception = err maxlog = 1
        NaN, zeros(q)
    end
    ok, nw = isfinite(f0) && all(isfinite, g), t.nw
    if ok && nw.age == 0
        nw.H = zeros(q, q)
        for j in 1:q
            h = 1.0e-4 / maximum(abs, t.cols[vs[j]].x)
            nw.H[:, j] .= (last(outcome([i == j ? h : 0.0 for i in 1:q], true)) .- g) ./ h
        end
        ok = all(isfinite, nw.H)
    end
    A1, v1 = copy(A), copy(v)
    if !ok
        # no usable derivative: these coefficients stay
        A1[vs, :] .= 0.0
        A1[:, vs] .= 0.0
        v1[vs] .= 0.0
        return shift(A1, v1, vs)
    end
    nw.age = mod(nw.age + 1, _SAEM_NEWTON_KEEP + 1)
    E = eigen(Symmetric((nw.H .+ nw.H') ./ 2))
    A1[vs, vs] .+= E.vectors * Diagonal(abs.(E.values)) * E.vectors'     # uphill also where it is not concave
    v1[vs] .+= g
    δ = shift(A1, v1)
    f0 += prior_part(zero(δ))
    for _ in 1:10
        first(outcome(δ[vs], false)) + prior_part(δ) >= f0 && return δ
        δ ./= 2
        nw.age = 0
    end
    return zero(δ)
end

# γ times the generalized least squares fit δ, one value per column (see the section comment). `ctx`: what the outcome
# log-likelihood needs, for `:vary` columns only.
function _cs_slope_shift(t, dm::DataModel, batch_infos, θu, cache, re_names, draws::F, ws::G; γ = 1.0, ctx = nothing, kw...) where {F, G}
    ri, q = findfirst(==(t.re), re_names), length(t.cols)
    dists = _re_dists_by_batch(dm, θu, cache, t.re)
    A, v = zeros(q, q), zeros(q)
    for (bi, info) in enumerate(batch_infos)
        (get_n_b(info) == 0 || iszero(_batch_weight(dm, get_inds(info)))) && continue
        w = ws(bi)
        w === nothing && continue
        meta, ds, c = get_re_info(info)[ri], dists(info), _cs_level_weights(dm, info, re_names, t.re)
        for (li, r) in enumerate(get_ranges(meta))
            μ, Σ = _saem_re_moments(ds[li])
            X = zeros(length(μ), q)
            for (j, col) in enumerate(t.cols)
                X[max(col.k, 1), j] = col.x[get_levels(get_re_map(meta))[li]]
            end
            C = cholesky(Symmetric(Σ); check = false)
            issuccess(C) || continue
            PX = C \ X
            A .+= (sum(w) * c[li]) .* (X' * PX)
            for (wm, b) in zip(w, draws(bi))
                e = view(b, r)
                v .+= (wm * c[li]) .* (PX' * ((t.lnm ? log.(e) : e) .- μ))
            end
        end
    end
    (all(isfinite, A) && all(isfinite, v)) || return zeros(q)
    lim, vs = _cs_limits(t.cols, dm, θu; kw...), findall(c -> c.mode === :vary, t.cols)
    # the maximum of v'δ - δ'Aδ/(2γ) within the limits; the columns in `hold` stay
    function shift(A, v, hold = Int[])
        lim === nothing && return γ .* _cs_least_squares(A, v)
        lo, hi = copy(lim.lo), copy(lim.hi)
        lo[hold] .= hi[hold] .= 0.0
        return _cs_prior_shift(t.cols, θu, lim.prior, A, v, γ; lo, hi, solve = _cs_least_squares)
    end
    isempty(vs) && return shift(A, v)
    prior_part(δ) = dot(v, δ) - dot(δ, A, δ) / 2 - (lim === nothing ? 0.0 : lim.prior(_cs_slope_step!(copy(θu), t, δ)))
    outcome(u, grad) = _cs_vary_outcome(u, grad, t.cols[vs], t, dm, batch_infos, θu, re_names, draws, ws, ctx)
    return _cs_vary_shift(t, vs, A, v, shift, prior_part, outcome)
end

function _cs_slope_step!(θn, t, δ)
    for (c, d) in zip(t.cols, δ)
        p = getproperty(θn, c.fe)
        if get(c, :i, 0) > 0
            p[c.i] += d
        else
            setproperty!(θn, c.fe, c.mode in (:mul, :lnmul) ? p * exp(d) : p + d)
        end
    end
    return θn
end

# What component k of the effect (its log for a log-normal) loses on each level of a batch.
function _cs_slope_loss(t, δ, meta, k::Int)
    return [sum(d * c.x[l] for (c, d) in zip(t.cols, δ) if c.k == k && c.mode !== :mean; init = 0.0) for l in get_levels(get_re_map(meta))]
end

function _saem_center_slopes!(
        terms, θu, dm::DataModel, batch_infos, b_current, b_chains, last_chain_params,
        sample_store, cache, re_names, n_chains::Int, γ::Real, stats;
        prior = nothing, penalty = NamedTuple(), bounds = nothing, ctx = nothing
    )
    θn = copy(θu)
    # as in `_saem_center!`
    nc = prior === nothing && !any(c -> haskey(penalty, c.fe), c for t in terms for c in t.cols) ? 1 : n_chains
    ws(bi) = fill(_batch_weight(dm, get_inds(batch_infos[bi])) / nc, n_chains)
    draws(bi) = view(b_chains[bi], 1:n_chains)
    for t in terms
        δ = _cs_slope_shift(t, dm, batch_infos, θn, cache, re_names, draws, ws; γ, prior, penalty, bounds, ctx)
        all(iszero, δ) && continue
        _cs_slope_step!(θn, t, δ)
        ri, ks = findfirst(==(t.re), re_names), unique(c.k for c in t.cols)
        loss, n = zeros(max(1, maximum(ks))), 0.0
        for (bi, info) in enumerate(batch_infos)
            get_n_b(info) == 0 && continue
            wb, meta = _batch_weight(dm, get_inds(info)), get_re_info(info)[ri]
            n += wb * length(get_reps(meta))
            for k in ks
                s = _cs_slope_loss(t, δ, meta, k)
                loss[max(k, 1)] += wb * sum(s; init = 0.0)
                _saem_map_b!(
                    (x, j) -> t.lnm ? x * exp(-s[j]) : x - s[j], _cs_batch_indices(info, re_names, t.re, k), bi, info,
                    b_current, b_chains, last_chain_params, sample_store, re_names
                )
            end
        end
        (stats === nothing || !haskey(stats.re, t.re) || n == 0) && continue
        # The averaged moments move by the mean shift; what is left is of second order in δ.
        st = getfield(stats.re, t.re)
        u = zeros(length(st.mean))
        u[eachindex(loss)] .= .-loss ./ n
        # moments about the prior mean also change with that mean
        st.known_mean && foreach((c, d) -> c.mode === :mean && (u[max(c.k, 1)] -= d), t.cols, δ)
        st = merge(st, (; mean = st.mean .+ u, second = st.second .+ u * st.mean' .+ st.mean * u' .+ u * u'))
        stats = merge(stats, (; re = merge(stats.re, NamedTuple{(t.re,)}((st,)))))
    end
    return θn, stats
end

# MCEM counterpart.
function _mcem_center_slopes!(
        terms, θu, dm::DataModel, batch_infos, samples_by_batch, weights_by_batch, proposal_blocks, last_params, cache, re_names;
        kw...
    )
    θn = copy(θu)
    function ws(bi)
        isassigned(samples_by_batch, bi) || return nothing
        wb, nS = _batch_weight(dm, get_inds(batch_infos[bi])), size(samples_by_batch[bi], 2)
        return weights_by_batch === nothing || !isassigned(weights_by_batch, bi) ?
            fill(wb / nS, nS) : wb .* weights_by_batch[bi] ./ sum(weights_by_batch[bi])
    end
    draws(bi) = eachcol(samples_by_batch[bi])
    for t in terms
        δ = _cs_slope_shift(t, dm, batch_infos, θn, cache, re_names, draws, ws; kw...)
        all(iszero, δ) && continue
        _cs_slope_step!(θn, t, δ)
        ri = findfirst(==(t.re), re_names)
        for (bi, info) in enumerate(batch_infos), k in unique(c.k for c in t.cols)
            get_n_b(info) == 0 && continue
            s = _cs_slope_loss(t, δ, get_re_info(info)[ri], k)
            if proposal_blocks !== nothing
                # one running mean for the levels of a batch
                μ_run = proposal_blocks[bi][ri].μ_run
                length(μ_run) >= max(k, 1) && (μ_run[max(k, 1)] -= mean(s))
            end
            for (j, i) in enumerate(_cs_batch_indices(info, re_names, t.re, k))
                move(x) = t.lnm ? x * exp(-s[j]) : x - s[j]
                isassigned(samples_by_batch, bi) && (samples_by_batch[bi][i, :] .= move.(samples_by_batch[bi][i, :]))
                st = last_params[bi]     # the start of the next chain
                x = st isa _SaemixMHState ? st.b : st isa _AdaptiveMHState ? st.b_current : st
                x isa AbstractVector{<:Real} && (x[i] = move(x[i]))
            end
        end
        for (bi, info) in enumerate(batch_infos)
            last_params[bi] isa NamedTuple && isassigned(samples_by_batch, bi) &&
                (last_params[bi] = _b_to_last_params(samples_by_batch[bi][:, end], info, re_names))
        end
    end
    return θn
end

# ---------------------------------------------------------------------------
# Scale step of the random effects (#613)
#
# EM moves a small ω only slowly: its step in log ω is (E[δ²] / ω² - 1) / 2 for δ = η - E[η],
# about 0 while the posterior of η is close to its prior, and towards an ML estimate ω = 0 it
# is sublinear. As in parameter-expanded SAEM (Lavielle & Meza, 2007), δ -> α δ and ω -> α ω
# are moved jointly, which leaves the prior of δ / ω unchanged, so only log p(y | η) decides on
# α. Integration by parts gives E[∂ log p(y | E[η] + α δ) / ∂ log α] = n (E[δ²] / ω² - 1) at
# α = 1: the step vanishes at the EM fixed points and nowhere else.
# ---------------------------------------------------------------------------

# One parameter entry (or covariance matrix) that multiplies the SDs of components of a random
# effect: x -> x α^(1/power), or x + log(α) / power for a log SD (`add`), multiplies them by α.
struct _SAEMScaleTerm
    re::Symbol
    target::Symbol
    entry::Int              # 0: a number, k: entry k of a vector, -1: a covariance matrix
    comps::Vector{Int}      # scaled components of the random effect
    add::Bool
    power::Float64
    log::Bool               # log-normal families: δ is taken on the log scale
    u::UnitRange{Int}       # its coordinates among the log scale factors
    shift::Float64          # > 0: a mean instead, moved with its random effect by shift * u
end
# coordinate of the j-th scaled component
_saem_scale_u(t::_SAEMScaleTerm, j::Int) = t.entry == -1 ? t.u[j] : first(t.u)

# log p(y | η) of one draw as a function of the log scale factors u
struct _SAEMScaleLogf{D, I, T, C, L, B}
    dm::D
    info::I
    θ::T
    const_cache::C
    cache::L
    b::B
    ix::Vector{Int}         # scaled entries of b ...
    iu::Vector{Int}         # ... their coordinates in u ...
    islog::Vector{Bool}
    loc::Vector{Float64}    # ... prior locations ...
    shift::Vector{Float64}  # ... and shifts (0: scaled)
end
function (f::_SAEMScaleLogf)(u)
    b = Vector{eltype(u)}(f.b)
    for (j, i) in enumerate(f.ix)
        b[i] = _saem_moved(f.b[i], f.loc[j], u[f.iu[j]], f.islog[j], f.shift[j])
    end
    return _mcem_obs_logf_batch(f.dm, f.info, f.θ, b, f.const_cache, f.cache)
end
_saem_scaled(x, m, a, islog) = islog ? exp(m + a * (log(x) - m)) : m + a * (x - m)
_saem_moved(x, m, u, islog, shift) = iszero(shift) ? _saem_scaled(x, m, exp(u), islog) : x + shift * u

# Location and covariance of a random effect on the scale its δ is taken on.
_saem_re_moments(d::Union{Normal, LogNormal, Distributions.LogitNormal}) = [Distributions.params(d)[1]], fill(abs2(Distributions.params(d)[2]), 1, 1)
_saem_re_moments(d) = collect(Distributions.mean(d)), Matrix(Distributions.cov(d))
_saem_re_moments(d::Union{Distributions.MvLogNormal, Distributions.MvLogitNormal}) = _saem_re_moments(d.normal)

# The random-effect moments at θ, `nothing` where the model cannot evaluate them (#725).
function _saem_try_moments(moments, θ)
    try
        return collect(moments(θ))
    catch err
        _is_numeric_error(err) || rethrow()
        return nothing
    end
end

# Entry k (0: the number) of parameter s of θ lies within its declared bounds.
function _saem_in_bounds(θ, lower, upper, s, k)
    x, lo, hi = getproperty(θ, s), getproperty(lower, s), getproperty(upper, s)
    return k == 0 ? lo <= x <= hi : lo[k] <= x[k] <= hi[k]
end

# Probe moves of the scale-term search, in order of preference: the first that stays inside the
# declared bounds is used. Factors c (or shifts log(c)) for spreads, shifts h for annealed means.
const _SAEM_SCALE_PROBES = ((0.9, 0.8), (1 / 0.9, 1 / 0.8), (0.99, 0.98), (1 / 0.99, 1 / 0.98))
const _SAEM_SHIFT_PROBES = (1.0, -1.0, 0.01, -0.01)

# How the change θ -> θn(c), c in `cs`, scales the random effect: (; comps, power) when it
# multiplies the SDs of `comps` by c^power in all individuals and changes nothing else.
function _saem_scale_effect(moments, θ, θn, cs = (0.9, 0.8))
    found = nothing
    M0 = _saem_try_moments(moments, θ)
    M0 === nothing && return nothing
    for c in cs
        M = _saem_try_moments(moments, θn(c))
        M === nothing && return nothing
        for ((m0, V0), (m, V)) in zip(M0, M)
            (all(isfinite, V) && all(>(0), diag(V)) && all(>(0), diag(V0))) || return nothing
            q = sqrt.(diag(V) ./ diag(V0))
            (isapprox(m, m0; rtol = 1.0e-8, atol = 1.0e-12) && isapprox(V, V0 .* (q * q'); rtol = 1.0e-6)) || return nothing
            comps = findall(x -> abs(x - 1) > 1.0e-6, q)
            isempty(comps) && return nothing
            pw = log.(q[comps]) ./ log(c)
            found === nothing && (found = (; comps, power = round(2pw[1]) / 2))
            (comps == found.comps && found.power != 0 && all(x -> abs(x - found.power) < 1.0e-6, pw)) || return nothing
        end
    end
    return found
end

# Free parameters that scale one normal or log-normal random effect and occur nowhere else. An
# effect annealed to a fixed one (`anneal_sds`, its start SDs) has no spread to estimate, but its
# draws hold its mean in place once their SD is small: there the mean is moved with the draws.
@once function _saem_scale_terms(dm::DataModel, θ, family::NamedTuple, free_names; anneal_sds = NamedTuple())
    terms = _SAEMScaleTerm[]
    model = get_model(dm)
    re_only = _partition_q1_q2_names(model, collect(Symbol, free_names)).q2
    re_syms = get_re_syms(get_random(model))
    builder = create_random_effect_distribution(get_random(model))
    covs = unique(get_const_cov(ind) for ind in get_individuals(dm))
    rc = get_laplace_cache(get_re_group_info(dm))
    lower, upper = get_bounds_untransformed(get_fixed(model))
    n = 0
    for (ri, re) in enumerate(get_re_names(rc))
        fam = getfield(family, re)
        fam in (:normal, :lognormal, :mvnormal, :mvlognormal) || continue
        d = rc.is_scalar[ri] ? 1 : rc.dims[ri]
        moments(θ) = (
            _saem_re_moments(getproperty(builder(θ, cc, get_model_funs(model), get_helper_funs(model)), re))
                for cc in covs
        )
        taken = falses(d)
        for s in getfield(re_syms, re)
            (s in re_only && count(syms -> s in syms, values(re_syms)) == 1) || continue
            v = getproperty(θ, s)
            if haskey(anneal_sds, re)
                (v isa AbstractMatrix || length(v) > d) && continue
                for k in (v isa Number ? (0,) : eachindex(v))
                    trial = _SAEMScaleTerm(re, s, k, Int[], false, 1.0, false, 1:1, 1.0)
                    # probes stay inside the declared bounds: else the reverse direction or a smaller move (#725)
                    i = findfirst(h -> _saem_in_bounds(_saem_scale_theta((trial,), θ, [h]), lower, upper, s, k), _SAEM_SHIFT_PROBES)
                    i === nothing && continue
                    h = _SAEM_SHIFT_PROBES[i]
                    M0, M = _saem_try_moments(moments, θ), _saem_try_moments(moments, _saem_scale_theta((trial,), θ, [h]))
                    (M0 === nothing || M === nothing) && continue
                    Δ = [isapprox(V, V0) ? m - m0 : fill(NaN, d) for ((m0, V0), (m, V)) in zip(M0, M)]
                    comps = findall(!iszero, first(Δ))
                    all(x -> findall(!iszero, x) == comps && all(≈(h), x[comps]), Δ) && !isempty(comps) && !any(taken[comps]) || continue
                    taken[comps] .= true
                    push!(terms, _SAEMScaleTerm(re, s, k, comps, false, 1.0, false, (n + 1):(n + 1), anneal_sds[re]))
                    n += 1
                end
                continue
            end
            if v isa AbstractMatrix
                (size(v) == (d, d) && !any(taken)) || continue
                D = [1 + 0.1i for i in 1:d]
                θn = copy(θ)
                setproperty!(θn, s, v .* (D * D'))
                M0, M = _saem_try_moments(moments, θ), _saem_try_moments(moments, θn)
                (M0 === nothing || M === nothing) && continue
                ok = all(zip(M0, M)) do ((m0, V0), (m, V))
                    isapprox(m, m0; rtol = 1.0e-8, atol = 1.0e-12) && isapprox(V, V0 .* (D * D'); rtol = 1.0e-6)
                end
                ok || continue
                taken .= true
                push!(terms, _SAEMScaleTerm(re, s, -1, collect(1:d), false, 1.0, fam === :mvlognormal, (n + 1):(n + d), 0.0))
                n += d
                continue
            end
            length(v) <= d || continue
            for k in (v isa Number ? (0,) : eachindex(v))
                # a trial term with power 1 gives the two changes of the entry: factor or shift
                for add in (false, true)
                    trial = _SAEMScaleTerm(re, s, k, Int[], add, 1.0, false, 1:1, 0.0)
                    probe(c) = _saem_scale_theta((trial,), θ, [log(c)])
                    # probes stay inside the declared bounds: else the reverse direction or a smaller move (#725)
                    cs = findfirst(cs -> all(c -> _saem_in_bounds(probe(c), lower, upper, s, k), cs), _SAEM_SCALE_PROBES)
                    cs === nothing && continue
                    e = _saem_scale_effect(moments, θ, probe, _SAEM_SCALE_PROBES[cs])
                    (e === nothing || any(taken[e.comps])) && continue
                    taken[e.comps] .= true
                    push!(terms, _SAEMScaleTerm(re, s, k, e.comps, add, e.power, fam in (:lognormal, :mvlognormal), (n + 1):(n + 1), 0.0))
                    n += 1
                    break
                end
            end
        end
    end
    return terms
end

# θ with the spreads of the terms multiplied by exp.(u)
function _saem_scale_theta(terms, θ, u)
    θn = ComponentArray(Vector{promote_type(eltype(θ), eltype(u))}(collect(θ)), getaxes(θ))
    for t in terms
        a = exp.(u[t.u])
        v = getproperty(θ, t.target)
        new(x) = t.shift > 0 ? x + t.shift * u[first(t.u)] : t.add ? x + u[first(t.u)] / t.power : x * a[1]^(1 / t.power)
        if t.entry == -1
            setproperty!(θn, t.target, v .* (a * a'))
        elseif t.entry == 0
            setproperty!(θn, t.target, new(v))
        else
            getproperty(θn, t.target)[t.entry] = new(v[t.entry])
        end
    end
    return θn
end

# Work arrays of the scale step, `nothing` when no random effect qualifies. Entry j of a batch
# is component ic[j] of the random effect of term it[j], at the level carried by individual
# reps[j]. `shared`: the RE distributions use fixed effects only, so all levels have the same
# location. `offset(θ)`: penalty + extra_objective, or `nothing`.
function _saem_scale_init(dm::DataModel, terms, batch_infos, re_names; offset = nothing)
    isempty(terms) && return nothing
    K = last(terms[end].u)
    fixed = get_names(get_fixed(get_model(dm)))
    re_syms = get_re_syms(get_random(get_model(dm)))
    work = map(batch_infos) do info
        ix, iu, it, ic, islog, reps, shift = Int[], Int[], Int[], Int[], Bool[], Int[], Float64[]
        for (ti, t) in enumerate(terms)
            rei = get_re_info(info)[findfirst(==(t.re), re_names)]
            for (li, r) in enumerate(get_ranges(rei)), (j, c) in enumerate(t.comps)
                push!(ix, r[c])
                push!(iu, _saem_scale_u(t, j))
                push!(it, ti)
                push!(ic, c)
                push!(islog, t.log)
                push!(shift, t.shift)
                push!(reps, get_reps(rei)[li])
            end
        end
        (;
            ix, iu, it, ic, islog, reps, shift, loc = zeros(length(ix)), g = zeros(K), h = zeros(K), gc = zeros(K),
            cfg = ForwardDiff.GradientConfig(_SAEMScaleTag(), zeros(K), ForwardDiff.Chunk(K)),
        )
    end
    return (;
        terms, work, K, u0 = zeros(K), offset,
        counts = [sum(w -> count(==(k), w.iu), work) for k in 1:K],
        shared = all(t -> all(in(fixed), getfield(re_syms, t.re)), terms),
    )
end

# Prior locations of η (log η for the log-normal families) per term.
_saem_scale_locations(terms, dists) = [vcat(_saem_re_location(getproperty(dists, t.re))) for t in terms]

function _saem_scale_ctx(sc, dm::DataModel, θu, ll_cache)
    model = get_model(dm)
    θ_re = _symmetrize_psd_params(θu, get_fixed(model))
    builder = create_random_effect_distribution(get_random(model))
    cache = ll_cache isa Vector ? ll_cache[1] : ll_cache
    const_cov = get_const_cov(first(get_individuals(dm)))
    return θ_re, builder, _saem_scale_locations(sc.terms, builder(θ_re, const_cov, cache.model_funs, cache.helpers))
end

# SAEM itself needs no derivative in η, so a model without one only loses the scale step.
function _saem_scale_probe(sc, dm, dm_s, batch_infos, θu, b_chains, const_cache, ll_cache)
    sc === nothing && return nothing
    bi = findfirst(w -> !isempty(w.ix), sc.work)
    bi === nothing && return nothing
    try
        _saem_scale_score!(
            sc.work[bi], sc, dm, dm_s, batch_infos[bi], θu, _saem_scale_ctx(sc, dm, θu, ll_cache)...,
            b_chains[bi], const_cache, ll_cache isa Vector ? ll_cache[1] : ll_cache
        )
        sc.offset === nothing || _saem_scale_offset(sc, θu)
    catch err
        err isa InterruptException && rethrow()
        @warn "SAEM: the outcome log-likelihood (or the penalty and extra_objective) cannot be differentiated in the random effects; the scale and location steps of the random effects are off." exception = err
        return nothing
    end
    return sc
end

# Gradient and curvature of penalty + extra_objective in the log scale factors.
function _saem_scale_offset(sc, θu)
    f(u) = sc.offset(_saem_scale_theta(sc.terms, θu, u))
    return ForwardDiff.gradient(f, sc.u0), max.(diag(ForwardDiff.hessian(f, sc.u0)), 0.0)
end

# Score w.g and its outer product w.h in the log scale factors, over the chains of one batch.
function _saem_scale_score!(w, sc, dm, dm_s, info, θ, θ_re, builder, loc0, b_chain, const_cache, cache)
    fill!(w.g, 0.0)
    fill!(w.h, 0.0)
    wb = _batch_weight(dm, get_inds(info))
    isempty(w.ix) && return nothing
    last_rep = 0
    loc = loc0
    for j in eachindex(w.ix)
        if !sc.shared && w.reps[j] != last_rep
            last_rep = w.reps[j]
            const_cov = get_const_cov(get_individuals(dm)[last_rep])
            loc = _saem_scale_locations(sc.terms, builder(θ_re, const_cov, cache.model_funs, cache.helpers))
        end
        w.loc[j] = loc[w.it[j]][w.ic[j]]
    end
    iszero(wb) && return nothing
    for b in b_chain
        f = _SAEMScaleLogf(dm_s, info, θ, const_cache, cache, b, w.ix, w.iu, w.islog, w.loc, w.shift)
        _fd(ForwardDiff.gradient!, w.gc, f, sc.u0, w.cfg, Val(false))
        all(isfinite, w.gc) || continue
        w.g .+= wb .* w.gc
        w.h .+= wb .* w.gc .^ 2
    end
    return nothing
end

# Keeps the step small when the outcomes carry little information on the scale. The small
# first value, used in the first quarter of `maxiters`, lets a low start value grow.
const _SAEM_SCALE_RIDGE = (1.0, 25.0)

"""
    _saem_scale!(sc, θu, stats, dm, dm_s, batch_infos, ...) -> (θu, stats)

One scale step (see the section comment): a damped scoring step in log α per coordinate.
Rescales every stored/chain RE value in place and returns the natural-scale θ and the smoothed
closed-form statistics (`nothing` without them) on the new scale. The score uses `dm_s`, the
likelihood the E-step samples from, and the batches drawn in this iteration. `rescue`: also try
much larger spreads (`_saem_scale_rescue`).
"""
function _saem_scale!(
        sc, θu, stats, dm::DataModel, dm_s::DataModel, batch_infos, b_current, b_chains,
        last_chain_params, sample_store, const_cache, ll_cache, re_names, re_mean_params,
        n_chains::Int, γ::Real, ridge::Real, serialization;
        batches = eachindex(batch_infos), rescue::Bool = false
    )
    θ_re, builder, loc0 = _saem_scale_ctx(sc, dm, θu, ll_cache)
    active = falses(length(batch_infos))
    active[batches] .= true
    _saem_foreach_batch(dm_s, ll_cache, length(batch_infos), serialization) do bi, cache
        _saem_scale_score!(
            sc.work[bi], sc, dm, dm_s, batch_infos[bi], θu, θ_re, builder, loc0,
            active[bi] ? b_chains[bi] : (), const_cache, cache
        )
    end
    g, h = sum(w -> w.g, sc.work), sum(w -> w.h, sc.work)
    n = sc.counts .* (n_chains * count(active) / length(active))
    # part of the objective the sums above stand for; 1 where the weights make up for the mini-batch
    wbs = [_batch_weight(dm, get_inds(info)) for info in batch_infos]
    share = all(active) ? 1.0 : sum(wbs[active]) / sum(wbs)
    u = zeros(sc.K)
    weak = rescue ? findall(h .< _SAEM_SCALE_WEAK .* n) : Int[]
    if sc.offset !== nothing
        go, ho = _saem_scale_offset(sc, θu)
        g, h = g .- n_chains .* share .* go, h .+ n_chains .* share .* ho
    end
    shifts = zeros(sc.K)
    for t in sc.terms
        shifts[t.u] .= t.shift
    end
    weak = filter(k -> iszero(shifts[k]), weak)
    for k in 1:(sc.K)
        step = iszero(shifts[k]) ? min(γ, _saem_re_stats_gamma_cap(n[k])) * g[k] / (h[k] + ridge) : γ * g[k] / h[k]
        u[k] = isfinite(step) ? clamp(step, -0.5, 0.5) : 0.0
    end
    for k in weak
        c = _saem_scale_rescue(sc, k, θu, dm, dm_s, batch_infos, b_chains, builder, θ_re, const_cache, ll_cache, serialization)
        c > 1 && (u[k] = log(c))
    end
    # A covariance move that breaks an eigenvalue bound or pin is skipped: clipping it afterwards
    # would leave the draws on another scale than the covariance.
    θn = _saem_scale_theta(sc.terms, θu, u)
    for t in sc.terms
        t.entry == -1 || continue
        Ω = getproperty(θn, t.target)
        P = _em_project_lie(get_fixed(get_model(dm)), t.target, Ω)
        P === Ω || isapprox(P, Ω; rtol = 1.0e-8) || (u[t.u] .= 0.0)
    end
    a = exp.(u)
    for (bi, w) in enumerate(sc.work)
        _saem_map_b!(
            (x, j) -> _saem_moved(x, w.loc[j], u[w.iu[j]], w.islog[j], w.shift[j]), w.ix, bi, batch_infos[bi],
            b_current, b_chains, last_chain_params, sample_store, re_names
        )
    end
    θn = _saem_scale_theta(sc.terms, θu, u)
    lower, upper = get_bounds_untransformed(get_fixed(get_model(dm)))
    for t in sc.terms
        t.entry == -1 && continue
        v = getproperty(θn, t.target)
        setproperty!(θn, t.target, _saem_clamp_value_to_bounds(v, getproperty(lower, t.target), getproperty(upper, t.target)))
    end
    stats === nothing && return θn, stats
    for re in unique(t.re for t in sc.terms)
        haskey(stats.re, re) || continue
        st = getfield(stats.re, re)
        at, sh = ones(length(st.mean)), zeros(length(st.mean))
        for t in sc.terms, (j, c) in enumerate(t.comps)
            t.re === re || continue
            k = _saem_scale_u(t, j)
            t.shift > 0 ? (sh[c] = t.shift * u[k]) : (at[c] = a[k])
        end
        μ = haskey(re_mean_params, re) ? getfield(re_mean_params, re) : nothing
        β = st.known_mean ? zero(st.mean) : μ isa Symbol ? collect(Float64, vcat(getproperty(θu, μ))) : st.mean
        m = at .* (st.mean .- β)
        S = (st.second .- st.mean * β' .- β * st.mean' .+ β * β') .* (at * at')
        # with a known mean the statistics are taken about it and do not see the shift
        β = st.known_mean ? β : β .+ sh
        st_new = merge(st, (; mean = β .+ m, second = S .+ m * β' .+ β * m' .+ β * β'))
        stats = merge(stats, (; re = merge(stats.re, NamedTuple{(re,)}((st_new,)))))
    end
    return θn, stats
end

# Below this information per draw on log α the draws follow their prior, and the score has no
# usable signal: a spread far below its ML estimate would stay there.
const _SAEM_SCALE_WEAK = 0.05

"""
    _saem_scale_rescue(sc, k, ...) -> α

Larger spread for coordinate `k`, or 1: the marginal log-likelihood in that random effect, the
others at their current draws, is compared at 13 values α = 1, ..., 1000. Needs one scaled entry per batch, else the integral is not 1-D.
"""
function _saem_scale_rescue(
        sc, k::Int, θu, dm::DataModel, dm_s::DataModel, batch_infos, b_chains, builder, θ_re,
        const_cache, ll_cache, serialization
    )
    js = [findall(==(k), w.iu) for w in sc.work]
    all(j -> length(j) <= 1, js) || return 1.0
    z = -3.0:0.5:3.0
    ll = zeros(length(batch_infos))
    function total(α)
        _saem_foreach_batch(dm_s, ll_cache, length(batch_infos), serialization) do bi, cache
            w, wb = sc.work[bi], _batch_weight(dm, get_inds(batch_infos[bi]))
            ll[bi] = 0.0
            (isempty(js[bi]) || iszero(wb)) && return nothing
            j = only(js[bi])
            t = sc.terms[w.it[j]]
            const_cov = get_const_cov(get_individuals(dm)[w.reps[j]])
            d = getproperty(builder(θ_re, const_cov, cache.model_funs, cache.helpers), t.re)
            sd = α * sqrt(_saem_re_moments(d)[2][w.ic[j], w.ic[j]])
            b = copy(first(b_chains[bi]))
            q = map(z) do zi
                x = w.loc[j] + sd * zi
                b[w.ix[j]] = w.islog[j] ? exp(x) : x
                _mcem_obs_logf_batch(dm_s, batch_infos[bi], θu, b, const_cache, cache) - zi^2 / 2
            end
            m = maximum(q)
            ll[bi] = isfinite(m) ? wb * (m + log(sum(x -> exp(x - m), q))) : -Inf
            return nothing
        end
        s = sum(ll)
        sc.offset === nothing || (s -= sc.offset(_saem_scale_theta(sc.terms, θu, [i == k ? log(α) : 0.0 for i in 1:(sc.K)])))
        return s
    end
    return 10.0^((argmax([total(10.0^(e / 4)) for e in 0:12]) - 1) / 4)
end

# ---------------------------------------------------------------------------
# Location step of the random effects
#
# While ω is small the draws of η stay near the mean μ they were drawn with, so the M-step
# μ = E[η] hardly moves, and ω stays wrong as long as μ is: a fit can stop far from the maximum.
# As in parameter-expanded EM (Liu, Rubin & Wu, 1998) the numeric M-step therefore also moves μ
# by δ together with the draws, η -> η + δ. This leaves the prior of η - μ unchanged, so only
# log p(y | η + δ) decides on δ, jointly with the fixed effects of the outcomes. For a
# differentiable likelihood E[∂ log p(y | η) / ∂η] = E[η - μ] / ω² (integration by parts), so the
# expected step is zero at an EM fixed point.
# ---------------------------------------------------------------------------

# `names`: free parameters that occur only in the locations of the random effects `res`. Entry j
# of a batch is component ic[j] of res[it[j]], at the level carried by individual reps[j]; loc0[j]
# is its location before the step. `shared`: the RE distributions use fixed effects only, so all
# levels have the same location.
struct _SAEMLocationStep{W}
    names::Vector{Symbol}
    res::Vector{Symbol}
    shared::Bool
    work::Vector{W}
end

# `nothing` when no parameter qualifies. `skip`: random effects whose draws must not be moved.
@once function _saem_location_init(dm::DataModel, batch_infos, family::NamedTuple, free_names, lb, ub, skip)
    model = get_model(dm)
    fe, re_model = get_fixed(model), get_random(model)
    exprs, re_names = get_re_dist_exprs(re_model), get_re_names(re_model)
    lower, upper = get_bounds_transformed(fe)
    n_in(ex, s) = _cs_count_sym(ex, s)
    unbounded(s) = all(isinf, getproperty(lower, s)) && all(isinf, getproperty(upper, s)) &&
        !_em_user_bound_finite(lb, s) && !_em_user_bound_finite(ub, s)
    # A mean with bounds is left to its own update, which keeps it within them.
    function movable(re)
        getfield(family, re) in (:normal, :lognormal, :mvnormal, :mvlognormal) && !(re in skip) || return false
        args = getproperty(exprs, re).args
        return length(args) == 3 && all(s -> n_in(args[2], s) == 0 || unbounded(s), free_names)   # name(location, scale)
    end
    names = filter(_partition_q1_q2_names(model, collect(Symbol, free_names)).q2) do s
        getfield(get_params(fe), s) isa Union{RealNumber, RealVector} && all(re_names) do re
            ex = getproperty(exprs, re)
            n_in(ex, s) == 0 || (movable(re) && n_in(ex, s) == n_in(ex.args[2], s))
        end
    end
    isempty(names) && return nothing
    res = filter(re -> any(s -> n_in(getproperty(exprs, re), s) > 0, names), collect(Symbol, re_names))
    work = map(batch_infos) do info
        ix, it, ic, islog, reps = Int[], Int[], Int[], Bool[], Int[]
        for (k, re) in enumerate(res)
            rei = get_re_info(info)[findfirst(==(re), re_names)]
            for (li, r) in enumerate(get_ranges(rei)), (c, i) in enumerate(r)
                push!(ix, i)
                push!(it, k)
                push!(ic, c)
                push!(islog, getfield(family, re) in (:lognormal, :mvlognormal))
                push!(reps, get_reps(rei)[li])
            end
        end
        (; ix, it, ic, islog, reps, loc0 = zeros(length(ix)))
    end
    fixed, re_syms = get_names(fe), get_re_syms(re_model)
    return _SAEMLocationStep(names, res, all(re -> all(in(fixed), getfield(re_syms, re)), res), work)
end

# A derivative in a random effect that is not finite, e.g. of `h * log(t)` at t = 0, would stop the
# numeric M-step at its start for all parameters. The derivatives of the scale step are used where it
# moves the same entries, because they are compiled.
@once function _saem_location_probe(ls, sc, dm, dm_s, batch_infos, θu, b_current, const_cache, ll_cache)
    ls === nothing && return nothing
    cache = ll_cache isa Vector ? ll_cache[1] : ll_cache
    try
        ctx = sc !== nothing && all(issubset(w.ix, v.ix) for (w, v) in zip(ls.work, sc.work)) ?
            _saem_scale_ctx(sc, dm, θu, ll_cache) : nothing
        finite = all(eachindex(ls.work)) do bi
            info, b0 = batch_infos[bi], b_current[bi]
            isempty(ls.work[bi].ix) && return true
            if ctx !== nothing
                _saem_scale_score!(sc.work[bi], sc, dm, dm_s, info, θu, ctx..., [b0], const_cache, cache)
                return all(isfinite, sc.work[bi].gc)
            end
            return isfinite(
                ForwardDiff.derivative(0.0) do δ
                    b = b0 .+ zero(δ)
                    b[ls.work[bi].ix] .+= δ
                    _mcem_obs_logf_batch(dm_s, info, θu, b, const_cache, cache)
                end
            )
        end
        finite && return ls
        @warn "SAEM: a derivative of the outcome log-likelihood in the random effects is not finite; the location step of the random effects is off."
        return nothing
    catch err
        err isa InterruptException && rethrow()
        @warn "SAEM: the outcome log-likelihood cannot be differentiated in the random effects; the location step of the random effects is off." exception = err
        return nothing
    end
end

# What `_saem_locations` keeps of the distributions: Enzyme cannot carry one with a full covariance
# through its loop.
_saem_move_location(d) = nothing
_saem_move_location(d::Union{Normal, LogNormal, MvNormal, Distributions.MvLogNormal}) = _saem_re_location(d)

# Prior location of every entry of the location step at θu, per batch (log scale for the
# log-normal families).
_saem_locations(::Nothing, dm, θu, ll_cache) = nothing
function _saem_locations(ls::_SAEMLocationStep, dm::DataModel, θu, ll_cache)
    T = eltype(θu)
    cache = ll_cache isa Vector ? ll_cache[1] : ll_cache
    θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
    builder = create_random_effect_distribution(get_random(get_model(dm)))
    locs(rep) = map(_saem_move_location, builder(θ_re, get_const_cov(get_individuals(dm)[rep]), cache.model_funs, cache.helpers))
    last_rep = 1
    l = locs(last_rep)
    out = Vector{T}[]
    for w in ls.work
        loc = Vector{T}(undef, length(w.ix))
        for j in eachindex(loc)
            if !ls.shared && w.reps[j] != last_rep
                last_rep = w.reps[j]
                l = locs(last_rep)
            end
            loc[j] = _re_static_lp(getindex, l, ls.res[w.it[j]], w.ic[j], T)
        end
        push!(out, loc)
    end
    return out
end

_saem_shifted(x, δ, islog::Bool) = islog ? x * exp(δ) : x + δ

# Log Jacobian of the move to the locations `loc` for the log-normal families, which keeps their
# prior term constant. Not returned with the draws: Enzyme rejects a tuple of an array and a number.
_saem_move_logjac(::Nothing, loc, dm, batch_infos) = false
_saem_move_logjac(ls::_SAEMLocationStep, loc, dm, batch_infos) = sum(enumerate(ls.work)) do (bi, w)
    _batch_weight(dm, get_inds(batch_infos[bi])) * sum((loc[bi] .- w.loc0)[w.islog]; init = zero(eltype(loc[bi])))
end

# The draws moved to the locations `loc`.
_saem_moved_draws(::Nothing, loc, b_chains) = b_chains
function _saem_moved_draws(ls::_SAEMLocationStep, loc::Vector{Vector{T}}, b_chains) where {T}
    moved = Vector{Vector{T}}[]
    for (bi, w) in enumerate(ls.work)
        chains = Vector{T}[]
        for b in b_chains[bi]
            x = Vector{T}(b)
            for (j, i) in enumerate(w.ix)
                x[i] = _saem_shifted(x[i], loc[bi][j] - w.loc0[j], w.islog[j])
            end
            push!(chains, x)
        end
        push!(moved, chains)
    end
    return moved
end

# After the M-step: move every stored and chain value to the locations at θu, and the smoothed
# closed-form statistics of the random effects (`nothing` without them) with them. Returns these
# and the log Jacobian of the move.
function _saem_move_draws!(
        ls::_SAEMLocationStep, θu, stats, dm::DataModel, batch_infos, b_current, b_chains,
        last_chain_params, sample_store, ll_cache, re_names
    )
    loc = _saem_locations(ls, dm, θu, ll_cache)
    jac = _saem_move_logjac(ls, loc, dm, batch_infos)
    for (bi, w) in enumerate(ls.work)
        _saem_map_b!(
            (x, j) -> _saem_shifted(x, loc[bi][j] - w.loc0[j], w.islog[j]), w.ix, bi, batch_infos[bi],
            b_current, b_chains, last_chain_params, sample_store, re_names
        )
    end
    stats === nothing && return stats, jac
    for (k, re) in enumerate(ls.res)
        haskey(stats.re, re) && !getfield(stats.re, re).known_mean || continue
        # a mean with its own closed-form update moves by the same δ at all levels
        st = getfield(stats.re, re)
        bi = findfirst(w -> k in w.it, ls.work)
        js = findall(==(k), ls.work[bi].it)[1:length(st.mean)]
        δ = loc[bi][js] .- ls.work[bi].loc0[js]
        st = merge(st, (; mean = st.mean .+ δ, second = st.second .+ δ * st.mean' .+ st.mean * δ' .+ δ * δ'))
        stats = merge(stats, (; re = merge(stats.re, NamedTuple{(re,)}((st,)))))
    end
    return stats, jac
end

# `location_step = :newton`: one damped Newton step on the M-step objective. Its Hessian, forward differences of the
# gradient in θt, is kept until a step had to be halved, for at most 10 iterations.
mutable struct _SAEMNewton
    names::Vector{Symbol}
    H::Matrix{Float64}
    age::Int
end
_SAEMNewton() = _SAEMNewton(Symbol[], zeros(0, 0), 0)
const _SAEM_NEWTON_KEEP = 10

# `fg(G, z)` fills the gradient and returns the value. Returns the new point and its value, `nothing` without a usable
# curvature (the optimizer then takes over), or `z0` when no step lowers
# the value: the expected step is zero where the full optimization does not move either.
function _saem_newton_step!(nw::_SAEMNewton, fg, f, z0::Vector{Float64}, s_pc, names)
    n = length(z0)
    G = zeros(n)
    f0 = fg(G, z0)
    (isfinite(f0) && all(isfinite, G)) || return (; u = z0, objective = f0)
    if nw.names != names || nw.age == 0
        H, Gh = zeros(n, n), zeros(n)
        for j in 1:n
            z = copy(z0)
            z[j] += 1.0e-4
            fg(Gh, z)
            H[:, j] .= (Gh .- G) ./ 1.0e-4
        end
        all(isfinite, H) || return nothing
        nw.names, nw.H, nw.age = copy(names), (H .+ H') ./ 2 ./ (s_pc * s_pc'), 1
    end
    E = eigen(Symmetric(nw.H .* (s_pc * s_pc')))
    λ = max.(abs.(E.values), 1.0e-8 * maximum(abs, E.values))   # downhill also where the objective is not convex
    d = -(E.vectors * ((E.vectors' * G) ./ λ))
    all(isfinite, d) || (nw.age = 0; return nothing)            # H = 0
    d .*= min(1.0, 1 / maximum(abs, d))                         # the longest step of the default line search
    nw.age = mod(nw.age + 1, _SAEM_NEWTON_KEEP + 1)
    for k in 0:10
        z = z0 .+ d ./ 2^k
        fz = f(z)
        fz < f0 && return (; u = z, objective = fz)
        nw.age = 0
    end
    return (; u = z0, objective = f0)
end

# ---------------------------------------------------------------------------
# Convergence check at the estimate (#614)
#
# A window of iterates cannot separate slow drift from autocorrelated noise. The draws of the
# check (after the fit those of `louis = :posterior`) are taken at a frozen θ, so by Fisher's
# identity their mean complete-data score is the score s of the observed-data log-likelihood
# there, and with the Louis information A the Newton step A \ s estimates the remaining
# distance to the maximum.
# ---------------------------------------------------------------------------

# penalty + extra_objective as a function of the natural-scale θ
_em_offset(penalty, extra) = θu -> _penalty_value(θu, penalty) + (extra === nothing ? 0.0 : extra(θu))

# Largest distance (in standard errors) of a converged fit, the largest Monte Carlo error with
# which the check decides alone, and the distance from which it overrules the window test.
const _SAEM_SCORE_TOL = 0.75
const _SAEM_SCORE_MC_TOL = 0.5
const _SAEM_SCORE_REJECT = 0.5
# Largest Monte Carlo error where a random-effect spread has no scale step (#613).
const _SAEM_SCORE_MC_STRICT = 0.25

# How far the scale step covers the free spreads of the normal-type random effects: 0, all; 1, all,
# but some without the grid search; 2, not all. A spread that is not covered can stay far below
# its estimate, where the stopping test passes and the information is indefinite.
@once function _saem_spread_level(dm::DataModel, θ, free_names, sc, annealed)
    model = get_model(dm)
    builder = create_random_effect_distribution(get_random(model))
    θn = copy(θ)
    lower, upper = get_bounds_untransformed(get_fixed(model))
    # the moved value stays inside the declared bounds, else it moves the other way (#725)
    move(x, lo, hi) = (y = iszero(x) ? oftype(x, 1.0e-3) : 0.9x; lo <= y <= hi ? y : x / 0.9)
    for s in free_names
        v = getproperty(θ, s)   # a scaled covariance matrix stays positive definite
        setproperty!(θn, s, v isa AbstractMatrix ? 0.9 * v : map(move, v, getproperty(lower, s), getproperty(upper, s)))
    end
    for cc in unique(get_const_cov(ind) for ind in get_individuals(dm))
        d0, d1 = try
            Tuple(builder(x, cc, get_model_funs(model), get_helper_funs(model)) for x in (θ, θn))
        catch err
            _is_numeric_error(err) || rethrow()
            return 2    # not known to be covered
        end
        for re in setdiff(keys(d0), annealed)
            d = getproperty(d0, re)
            d isa Union{Normal, LogNormal, Distributions.LogitNormal, Distributions.AbstractMvNormal, Distributions.MvLogNormal, Distributions.MvLogitNormal} || continue
            v0, v1 = diag(_saem_re_moments(d)[2]), diag(_saem_re_moments(getproperty(d1, re))[2])
            for k in eachindex(v0)
                isapprox(v0[k], v1[k]; rtol = 1.0e-8) && continue
                sc !== nothing && any(t -> t.re === re && k in t.comps, sc.terms) || return 2
            end
        end
    end
    return sc !== nothing && any(w -> !allunique(w.iu), sc.work) ? 1 : 0
end

# Newton step and its Monte Carlo sd (batch means over the segments of the draws) per free
# coordinate, both in standard errors. A coordinate held at a bound by its score, or at a limit of its
# scale (infinite), is left out (distance 0). `target` is the estimated maximum, `se` the standard errors (Inf if left out).
# `nothing` when the draws give no finite value.
# `offset(x)`: penalty + extra_objective, whose gradient and Hessian belong to the fitted objective.
@light function _saem_score_distance(st, A, dm::DataModel, batch_infos, x::Vector{Float64}, lower, upper; offset = nothing)
    W = st.W
    w = Float64[_batch_weight(dm, get_inds(info)) for info in batch_infos]
    J = ForwardDiff.jacobian(y -> collect(st.map(y))[W.posF], x)
    s = st.Δw * w
    if offset !== nothing
        s -= ForwardDiff.gradient(offset, x)
        A = A + ForwardDiff.hessian(offset, x)
        _louis_check(A[isfinite.(x), isfinite.(x)]) === :ok || return nothing
    end
    sseg = J' * reduce(hcat, [view(W.Δwseg, :, c, :) * w for c in 1:(W.K)])
    (all(isfinite, s[isfinite.(x)]) && all(isfinite, sseg[isfinite.(x), :])) || return nothing
    tol = 1.0e-8 .* max.(1.0, abs.(x))
    ix = findall(@. isfinite(x) && !((x <= lower + tol && s < 0) || (x >= upper - tol && s > 0)))
    mc_sd, target, se = zeros(length(x)), copy(x), fill(Inf, length(x))
    if !isempty(ix)
        V = inv(Symmetric((A[ix, ix] + A[ix, ix]') / 2))
        se[ix] .= sqrt.(diag(V))
        target[ix] .+= V * s[ix]
        mc_sd[ix] .= vec(std(V * sseg[ix, :]; dims = 2)) ./ sqrt(W.K) ./ se[ix]
    end
    return _saem_score_at((; mc_sd, target, se), x)
end

# The result of a check for an estimate x near the point of the check.
function _saem_score_at(sc, x)
    # a coordinate that was left out at a limit of its scale says nothing about a finite value, and the other way round
    left_out(t, xi) = isinf(t) == isinf(xi) ? 0.0 : Inf
    distance = [isinf(se) ? left_out(t, xi) : abs(t - xi) / se for (t, se, xi) in zip(sc.target, sc.se, x)]
    return (; distance, sc.mc_sd, sc.target, sc.se)
end

# Parameter coordinates at a limit of their scale, such as a mean of 0 on the log scale. The convergence checks leave them out.
# In x = log θ the score vanishes at θ = 0 whatever the data say. Returns the parameters of `names` for which the score in θ
# itself does not hold them at their limit; `logf(θ)`: expected complete-data log-likelihood at the draws, minus penalties.
function _em_limit_fails(logf, label, fe, θt, θu, names)
    entries(θ, name) = vcat(vec(collect(getproperty(ComponentArray(collect(eachindex(θ)), getaxes(θ)), name))))
    failed = Symbol[]
    for name in names, (k, i) in enumerate(any(isinf, getproperty(θt, name)) ? entries(θt, name) : Int[])
        isinf(θt[i]) || continue
        js = entries(θu, name)
        holds = length(js) == length(entries(θt, name)) && try
            d = ForwardDiff.derivative(0.0) do h
                θ = ComponentArray(typeof(h).(collect(θu)), getaxes(θu))
                θ[js[k]] += h
                logf(θ)
            end
            isfinite(logf(θu)) && (θt[i] < 0 ? d <= 0 : d >= 0)     # the derivative of a value of -Inf is 0
        catch err
            _is_numeric_error(err) || rethrow()
            false
        end
        holds || name in failed || push!(failed, name)
    end
    isempty(failed) ||
        @warn "$label: $(join(failed, ", ")) stands at a limit of its scale, but the likelihood rises away from it. The fit is marked as not converged; use another start value."
    return failed
end

function _em_at_limit(label, fe, θt, names)
    ks = findall(isinf, collect(θt[names]))
    isempty(ks) && return Symbol[]
    at_limit = _flat_names_for_free(fe, names)[ks]
    @info "$label: $(join(at_limit, ", ")) ended at a limit of its scale (0 on the log scale). The convergence checks leave it out, and it has no standard error."
    return at_limit
end

# A check that shows convergence alone; `level`: see `_saem_spread_level`.
_saem_score_passed(sc, level::Int = 0) = sc !== nothing &&
    maximum(sc.distance) <= (level == 2 ? _SAEM_SCORE_REJECT : _SAEM_SCORE_TOL) &&
    maximum(sc.mc_sd) <= (level == 2 ? _SAEM_SCORE_MC_STRICT : _SAEM_SCORE_MC_TOL)

# Final flag from the window test and the check (`nothing`: not available). `level` is 0 when no
# check was attempted.
function _saem_score_converged(window::Bool, sc, level::Int = 0)
    sc === nothing && return window && level == 0
    _saem_score_passed(sc, level) && return true
    level == 2 && return false
    return window && maximum(sc.distance .- 2 .* sc.mc_sd) <= _SAEM_SCORE_REJECT
end

# E-steps of the short check (during the fit, and at the end without `louis = :posterior`) and
# the stride of its outcome Hessians.
const _SAEM_SCORE_DRAWS = 50
const _SAEM_SCORE_THIN = 5
# Largest distance, three half windows earlier, for a check that ends the fit.
const _SAEM_SCORE_PAST_TOL = 1.5
# No short check with more free coordinates: each would cost more than 10 % of a cheap fit.
const _SAEM_SCORE_MAX_COORDS = 30

# The short check at any θ (transformed scale), on copies of the chains and random-number
# streams, so the fit itself is unchanged. Returns `(; sc, outcome, draws)`: `sc` is `nothing`
# unless `outcome === :ok`; a failed check must not lose the fit. A Monte Carlo error of the SEs
# above _LOUIS_MC_RTOL gives `:mc_error`; with `retries` (final check only) the check is first
# repeated with 2 and 4 times the draws. `draws`: a check from that many E-steps instead, used
# like the one of `louis = :posterior`.
@once function _saem_score_check(
        st, θt::ComponentArray, names, inv_transform, lower, upper, dm::DataModel, dm_s::DataModel,
        batch_infos, const_cache, sampler, tkwargs, batch_rngs, re_names, last_chain_params,
        nc::Int, serialization, iter::Int; offset = nothing, draws::Int = 0, retries::Bool = false, burn::Int = 0
    )
    n0 = draws > 0 ? draws : _SAEM_SCORE_DRAWS
    for n in (retries ? (n0, 2n0, 4n0) : (n0,))
        r = try
            with_logger(NullLogger()) do
                draws > 0 ? _louis_reset!(st) : _louis_reset!(st; thin = _SAEM_SCORE_THIN)
                x = Vector{Float64}(collect(θt[names]))
                _saem_louis_postfit!(
                    st, dm, dm_s, batch_infos, inv_transform(θt), x, const_cache, sampler, tkwargs,
                    batch_rngs, re_names, true, last_chain_params, nc, serialization, n, iter; burn
                )
                st.n[] == 0 && return (nothing, :no_draws)
                A = _louis_matrices(st.S, st.Δw, st.Δu, dm, batch_infos)[1]
                free = findall(isfinite, x)   # a parameter at its limit is left out
                Ap = (offset === nothing ? A : A + ForwardDiff.hessian(offset, x))[free, free]
                all(isfinite, Ap) || return (nothing, :not_finite)
                _louis_check(Ap) === :ok || return (nothing, :indefinite)
                if draws == 0
                    mc = _louis_se_mc(Ap, st.Aseg === nothing ? nothing : st.Aseg[free, free, :])
                    mc === nothing && return (nothing, :not_finite)
                    maximum(mc.se_mc_rel) <= _LOUIS_MC_RTOL || return (nothing, :mc_error)
                end
                sc = _saem_score_distance(st, A, dm, batch_infos, x, collect(lower[names]), collect(upper[names]); offset = offset)
                (sc, sc === nothing ? :not_finite : :ok)
            end
        catch e
            e isa InterruptException && rethrow()
            (nothing, :exception)
        end
        (r[2] === :mc_error && draws == 0 && retries && n < 4n0) || return (; sc = r[1], outcome = r[2], draws = n)
    end
    return
end

# Outcome of a check for `notes.score_checks`: `:ok` becomes `:ok_pass` or `:ok_fail`.
_saem_score_record(iter, r, passed::Bool) =
    (; iter, outcome = r.outcome === :ok ? (passed ? :ok_pass : :ok_fail) : r.outcome, r.draws)

function _saem_re_family_map(dm::DataModel)
    re_names = get_re_names(get_random(get_model(dm)))
    re_dists = get_re_dist_exprs(get_random(get_model(dm)))
    pairs = Pair{Symbol, Symbol}[]
    for re in re_names
        family = :unsupported
        if hasproperty(re_dists, re)
            cname = _saem_call_name(getproperty(re_dists, re))
            if cname == :Normal
                family = :normal
            elseif cname == :MvNormal
                family = :mvnormal
            elseif cname == :MvLogNormal
                family = :mvlognormal
            elseif cname == :MvLogitNormal
                family = :mvlogitnormal
            elseif cname == :LogNormal
                family = :lognormal
            elseif cname == :Exponential
                family = :exponential
            end
        end
        push!(pairs, re => family)
    end
    return NamedTuple(pairs)
end

@inline function _saem_push_param_updates!(
        updates::Vector{Pair{Symbol, Any}},
        θ::ComponentArray,
        target,
        value;
        context::AbstractString
    )
    if target isa Symbol
        if hasproperty(θ, target)
            θ_target = getproperty(θ, target)
            val = value
            if θ_target isa Number && !(value isa Number)
                vals = value isa Tuple ? value : Tuple(value)
                length(vals) == 1 ||
                    error("$(context) expects a scalar value for $(target).")
                val = vals[1]
            end
            push!(updates, target => val)
        end
        return nothing
    end
    if target isa Tuple || target isa AbstractVector
        vals = value isa Number ? (value,) : Tuple(value)
        length(target) == length(vals) ||
            error("$(context) expects $(length(target)) values but got $(length(vals)).")
        for (name, val) in zip(target, vals)
            name isa Symbol || error("$(context) must contain Symbols.")
            hasproperty(θ, name) && push!(updates, name => val)
        end
        return nothing
    end
    error("$(context) must be a Symbol or a tuple/vector of Symbols.")
end

@inline _saem_blend(a::Number, b::Number, γ::Real) = a + γ * (b - a)
@inline _saem_blend(a::AbstractArray, b::AbstractArray, γ::Real) = a .+ γ .* (b .- a)

@inline function _saem_builtin_re_targets(
        re_cov_params::NamedTuple, re_mean_params::NamedTuple
    )
    targets = Symbol[]
    append!(targets, collect(keys(re_cov_params)))
    for re in keys(re_mean_params)
        re in targets || push!(targets, re)
    end
    return targets
end

@inline function _saem_outcome_family(dist)
    d = dist isa Distributions.Censored ? dist.uncensored : dist
    parts = _saem_product_parts(d)
    parts === nothing || return _saem_outcome_family(first(parts))
    if d isa Union{Normal, _SAEMDiagNormal}
        return :normal
    elseif d isa LogNormal
        return :lognormal
    elseif d isa Exponential
        return :exponential
    elseif d isa Bernoulli
        return :bernoulli
    elseif d isa Poisson
        return :poisson
    else
        return :unsupported
    end
end

@inline function _impute_censored_y(dist::Distributions.Censored, y, rng)
    base = dist.uncensored
    lo, hi = dist.lower, dist.upper
    if lo !== nothing && y <= lo
        return rand(rng, _outcome_truncated(base; upper = lo)), base
    elseif hi !== nothing && y >= hi
        return rand(rng, _outcome_truncated(base; lower = hi)), base
    else
        return y, base
    end
end
@inline _impute_censored_y(dist, y, _rng) = (y, dist)

@inline function _saem_outcome_targets(obs_cols, resid_var_param)
    if resid_var_param isa NamedTuple
        return resid_var_param
    elseif resid_var_param isa Symbol
        pairs = Pair{Symbol, Any}[]
        for col in obs_cols
            push!(pairs, col => resid_var_param)
        end
        return NamedTuple(pairs)
    else
        return NamedTuple()
    end
end

@inline function _saem_is_hmm_distribution(dist)
    return (dist isa DiscreteTimeDiscreteStatesHMM) ||
        (dist isa ContinuousTimeDiscreteStatesHMM) ||
        (dist isa MVDiscreteTimeDiscreteStatesHMM) ||
        (dist isa MVContinuousTimeDiscreteStatesHMM)
end

@inline function _saem_hmm_state_emission_probs(
        dist::DiscreteTimeDiscreteStatesHMM, y, T::Type
    )
    probs = Vector{T}(undef, dist.n_states)
    if ismissing(y)
        fill!(probs, one(T))
        return probs
    end
    for k in 1:(dist.n_states)
        v = _fast_logpdf(dist.emission_dists[k], y)
        v === nothing && (v = logpdf(dist.emission_dists[k], y))
        probs[k] = isfinite(v) ? exp(T(v)) : zero(T)
    end
    return probs
end

@inline function _saem_hmm_state_emission_probs(
        dist::MVDiscreteTimeDiscreteStatesHMM, y, T::Type
    )
    probs = Vector{T}(undef, dist.n_states)
    if ismissing(y)
        fill!(probs, one(T))
        return probs
    end
    y isa AbstractVector || return nothing
    for k in 1:(dist.n_states)
        v = _mv_emission_logpdf(dist.emission_dists[k], y)
        probs[k] = isfinite(v) ? exp(T(v)) : zero(T)
    end
    return probs
end

@inline _saem_hmm_state_emission_probs(::Any, ::Any, ::Type) = nothing

@inline _saem_hmm_transition_matrix(dist::DiscreteTimeDiscreteStatesHMM, T::Type) = T.(dist.transition_matrix)

@inline _saem_hmm_transition_matrix(dist::MVDiscreteTimeDiscreteStatesHMM, T::Type) = T.(dist.transition_matrix)

function _saem_hmm_smoothed_gamma(dists::Vector, ys::Vector, T::Type)
    n_time = length(dists)
    n_time == length(ys) || return (nothing, false)
    n_time == 0 && return (nothing, false)

    first_dist = dists[1]
    (
        first_dist isa DiscreteTimeDiscreteStatesHMM ||
            first_dist isa MVDiscreteTimeDiscreteStatesHMM
    ) ||
        return (nothing, false)

    K = first_dist.n_states
    alpha = zeros(T, K, n_time)
    beta = ones(T, K, n_time)
    emissions = zeros(T, K, n_time)
    scales = zeros(T, n_time)
    prior = nothing
    for t in 1:n_time
        dist_t = dists[t]
        typeof(dist_t) === typeof(first_dist) || return (nothing, false)
        dist_use = _hmm_with_prior(dist_t, prior)
        b = _saem_hmm_state_emission_probs(dist_use, ys[t], T)
        b === nothing && return (nothing, false)
        pred = T.(probabilities_hidden_states(dist_use))
        unnorm = pred .* b
        c = sum(unnorm)
        (isfinite(c) && c > zero(T)) || return (nothing, false)
        alpha[:, t] .= unnorm ./ c
        emissions[:, t] .= b
        scales[t] = c
        prior = alpha[:, t]
    end

    for t in (n_time - 1):-1:1
        trans_next = _saem_hmm_transition_matrix(dists[t + 1], T)
        beta[:, t] .= trans_next * (emissions[:, t + 1] .* beta[:, t + 1])
        c_next = scales[t + 1]
        (isfinite(c_next) && c_next > zero(T)) || return (nothing, false)
        beta[:, t] ./= c_next
    end

    gamma = alpha .* beta
    for t in 1:n_time
        s = sum(gamma[:, t])
        (isfinite(s) && s > zero(T)) || return (nothing, false)
        gamma[:, t] ./= s
    end
    return (gamma, true)
end

function _saem_hmm_bernoulli_stats_from_sequence(dists::Vector, ys::Vector, target, T::Type)
    gamma, ok = _saem_hmm_smoothed_gamma(dists, ys, T)
    ok || return (nothing, false)
    first_dist = dists[1]
    K = first_dist.n_states

    if first_dist isa DiscreteTimeDiscreteStatesHMM
        all(d -> d isa DiscreteTimeDiscreteStatesHMM, dists) || return (nothing, false)
        all(k -> first_dist.emission_dists[k] isa Bernoulli, 1:K) || return (nothing, false)
        sum_w = zeros(T, K, 1)
        sum_wy = zeros(T, K, 1)
        for t in eachindex(ys)
            y = ys[t]
            if ismissing(y)
                continue
            end
            yy = T(y)
            (yy == zero(T) || yy == one(T)) || return (nothing, false)
            for k in 1:K
                w = gamma[k, t]
                sum_w[k, 1] += w
                sum_wy[k, 1] += w * yy
            end
        end
        return (
            (family = :hmm_bernoulli, target = target, sum_w = sum_w, sum_wy = sum_wy),
            true,
        )
    end

    first_dist isa MVDiscreteTimeDiscreteStatesHMM || return (nothing, false)
    all(d -> d isa MVDiscreteTimeDiscreteStatesHMM, dists) || return (nothing, false)
    all(k -> first_dist.emission_dists[k] isa Tuple, 1:K) || return (nothing, false)
    M = length(first_dist.emission_dists[1])
    all(k -> length(first_dist.emission_dists[k]) == M, 1:K) || return (nothing, false)
    all(k -> all(m -> first_dist.emission_dists[k][m] isa Bernoulli, 1:M), 1:K) ||
        return (nothing, false)

    sum_w = zeros(T, K, M)
    sum_wy = zeros(T, K, M)
    for t in eachindex(ys)
        y = ys[t]
        if ismissing(y)
            continue
        end
        y isa AbstractVector || return (nothing, false)
        length(y) == M || return (nothing, false)
        for m in 1:M
            ym = y[m]
            ismissing(ym) && continue
            yy = T(ym)
            (yy == zero(T) || yy == one(T)) || return (nothing, false)
            for k in 1:K
                w = gamma[k, t]
                sum_w[k, m] += w
                sum_wy[k, m] += w * yy
            end
        end
    end

    return (
        (family = :hmm_bernoulli, target = target, sum_w = sum_w, sum_wy = sum_wy), true,
    )
end

@inline function _saem_merge_hmm_stats(a, b)
    (a.family == b.family && a.target == b.target) || return nothing
    return _saem_hmm_stat_map2(+, a, b)
end

# HMM statistics are (family, target, <numeric arrays>...); these apply `f` to the arrays.
@inline _saem_hmm_stat_fields(st) = filter(k -> k !== :family && k !== :target, keys(st))
function _saem_hmm_stat_map(f, st)
    ks = _saem_hmm_stat_fields(st)
    return merge(st, NamedTuple{ks}(map(k -> f(getfield(st, k)), ks)))
end
function _saem_hmm_stat_map2(f, a, b)
    ks = _saem_hmm_stat_fields(a)
    return merge(a, NamedTuple{ks}(map(k -> f(getfield(a, k), getfield(b, k)), ks)))
end
@inline _saem_hmm_info_obs(info, col::Symbol) = hasproperty(info, :obs) ? info.obs : col

# Exact forward–backward over the hidden states of one individual (discrete time):
# smoothed state probabilities γ (K × n) and the summed two-slice marginals Σ_t ξ_t (K × K),
# including the step from the pinned initial distribution into row 1. Emission densities
# are shifted by their per-row maximum (cancels in γ and ξ); a state so far behind that it
# underflows although a later row needs it is handled in log space (`_hmm_log_filter`).
# Entry from the untyped per-column row stores: narrow both vectors (one concrete HMM type
# per column, usually the very same hoisted object) behind a function barrier.
_saem_hmm_forward_backward(dists::Vector{Any}, ys::Vector{Any}, T::Type) =
    _saem_hmm_forward_backward(identity.(dists), identity.(ys), T)

function _saem_hmm_forward_backward(dists::Vector, ys::Vector, ::Type{T}) where {T}
    n = length(dists)
    (n == 0 || n != length(ys)) && return (nothing, nothing, false)
    d1 = dists[1]
    if d1 isa ContinuousTimeDiscreteStatesHMM
        fb = _saem_hmm_ct_forward_backward(dists, ys, T)
        fb === nothing || return fb     # `nothing`: the generator differs between rows, γ below
    end
    Ps = map(_saem_hmm_step_matrix, dists)
    any(isnothing, Ps) && return (nothing, nothing, false)
    K = d1.n_states
    α = zeros(T, K, n + 1)
    b = ones(T, K, n)
    α[:, 1] .= T.(d1.initial_dist.p)
    lb = Vector{T}(undef, K)
    u = similar(lb)
    lost = _hmm_floor(T)
    ct = d1 isa ContinuousTimeDiscreteStatesHMM
    inlog() = begin
        ξl = zeros(T, K, K)
        ll, _, γl = _hmm_log_filter(
            d1.initial_dist.p, (t, i, j) -> Ps[t][i, j], (k, t) -> logpdf(dists[t].emission_dists[k], ys[t]),
            .!ismissing.(ys), T, (t, i, j, w) -> (ξl[i, j] += Ps[t][i, j] * w)
        )
        isfinite(ll) ? (γl, ct ? nothing : ξl, true) : (nothing, nothing, false)
    end
    for t in 1:n
        d = dists[t]
        y = ys[t]
        if !ismissing(y)
            for k in 1:K
                lb[k] = T(logpdf(d.emission_dists[k], y))
            end
            m = maximum(lb)
            isfinite(m) || return (nothing, nothing, false)
            b[:, t] .= exp.(lb .- m)
        end
        P = Ps[t]
        for j in 1:K
            acc = zero(T)
            for i in 1:K
                acc += T(P[i, j]) * α[i, t]
            end
            u[j] = acc
        end
        α[:, t + 1] .= u .* view(b, :, t)
        c = sum(view(α, :, t + 1))
        # `b` is relative to the best state, which the individual may not be able to reach
        (isfinite(c) && c > 1.0e-290) || return inlog()
        α[:, t + 1] ./= c
        # here a weight is lost relative to the best emission, not to the row's likelihood
        ismissing(y) || (lost = _hmm_lost(lost, u, lb, log(c) + m, _hmm_floor(T) - log(c)))
    end
    lost > _hmm_lost_max(T) && return inlog()
    β = ones(T, K)
    βn = similar(β)
    γ = zeros(T, K, n)
    ξ = zeros(T, K, K)
    ξt = zeros(T, K, K)
    for t in n:-1:1
        g = view(α, :, t + 1) .* β
        γ[:, t] .= g ./ sum(g)
        P = Ps[t]
        for j in 1:K, i in 1:K
            ξt[i, j] = α[i, t] * T(P[i, j]) * b[j, t] * β[j]
        end
        s = sum(ξt)
        (isfinite(s) && s > 1.0e-290) || return inlog()
        ξ .+= ξt ./ s
        for i in 1:K
            acc = zero(T)
            for j in 1:K
                acc += T(P[i, j]) * b[j, t] * β[j]
            end
            βn[i] = acc
        end
        β .= βn ./ sum(βn)
    end
    return (γ, ct ? nothing : ξ, true)
end

# One-step transition matrix of a row for the forward–backward recursion.
_saem_hmm_step_matrix(d::DiscreteTimeDiscreteStatesHMM) = d.transition_matrix
_saem_hmm_step_matrix(d::ContinuousTimeDiscreteStatesHMM) = _ct_hmm_exp(Matrix{Float64}(d.transition_matrix) .* d.Δt)
_saem_hmm_step_matrix(::Any) = nothing

# Continuous time, one generator Q for all rows of the individual (`nothing` otherwise). The
# reverse pass of the filter gives G = ∂ log L / ∂Q (every entry of Q taken as free) and
# ∂ log L / ∂ log b_t(k) = γ_t(k). G_ii is the expected time in state i and q_ij G_ij the
# expected number of jumps i → j given the data, i.e. the endpoint-conditioned integrals
# ∫ exp(Qs)[a, i] exp(Q(Δ - s))[j, b] ds weighted by ξ_t(a, b) / exp(QΔ)[a, b]. Both are
# returned in one matrix (diagonal: times).
function _saem_hmm_ct_forward_backward(dists::Vector, ys::Vector, ::Type{T}) where {T}
    n = length(dists)
    d1 = dists[1]
    K = d1.n_states
    Q = d1.transition_matrix
    x = T[]
    sizehint!(x, K + K * K + n + K * n)
    append!(x, d1.initial_dist.p)
    append!(x, Q)
    observed = Vector{Bool}(undef, n)
    for t in 1:n
        d = dists[t]
        d isa ContinuousTimeDiscreteStatesHMM || return nothing
        (d.transition_matrix === Q || d.transition_matrix == Q) || return nothing
        push!(x, d.Δt)
        observed[t] = !ismissing(ys[t])
    end
    for t in 1:n
        observed[t] || continue
        for k in 1:K
            push!(x, logpdf(dists[t].emission_dists[k], ys[t]))
        end
    end
    ll, _, G, γ = _hmm_ct_filter_values(x, n, K, d1.propagation_mode, observed, T)
    isfinite(ll) || return (nothing, nothing, false)
    S = Matrix{T}(undef, K, K)
    for j in 1:K, i in 1:K
        S[i, j] = i == j ? G[i, i] : x[K + (j - 1) * K + i] * G[i, j]
    end
    return (γ, S, true)
end


# ---- Log-linear generator rates ----------------------------------------------------------
# A generator whose log rates are linear in fixed effects, log q_jk = z_jk' u + offset_jk, with
# the offset free of fixed effects (random effects, covariates, constants). Given the expected
# jump counts N_jk and dwell times R_j the M-step for u is a Poisson regression with counts N
# and exposures exp(offset) R: concave, solved exactly by Newton steps without any filter
# call, and in closed form (rate = Σ N / Σ exp(offset) R) when every rate has its own coordinate.
# Coordinates: the value of an identity-scale RealNumber / RealVector entry, the log of a
# :log-scale one and of an off-diagonal ContinuousTransitionMatrix entry.
function _saem_rate_coords(blocks, syms)
    coords = Tuple{Symbol, Int, Bool}[]     # symbol, linear index, log coordinate
    free(p) = all(==(-Inf), p.lower) && all(==(Inf), p.upper)
    for s in syms
        p = getproperty(blocks, s)
        if p isa ContinuousTransitionMatrix
            K = size(p.value, 1)
            for j in 1:K, i in 1:K
                i == j || push!(coords, (s, (j - 1) * K + i, true))
            end
        elseif p isa RealNumber && p.scale === :identity && free(p)
            push!(coords, (s, 1, false))
        elseif p isa RealNumber && p.scale === :log && p.upper == Inf && p.lower <= 0
            push!(coords, (s, 1, true))
        elseif p isa RealVector && all(==(:identity), p.scale) && free(p)
            append!(coords, [(s, i, false) for i in eachindex(p.value)])
        else
            return nothing
        end
    end
    return coords
end

function _saem_rate_get(θ, c::Tuple{Symbol, Int, Bool})
    v = getproperty(θ, c[1])
    x = v isa Number ? v : v[c[2]]
    return c[3] ? log(x) : x
end

# `θ` with the coordinates set to `u` and generator diagonals recomputed.
function _saem_rate_set(θ, coords, u)
    θn = copy(θ)
    for (c, x) in zip(coords, u)
        v = getproperty(θn, c[1])
        val = c[3] ? exp(x) : x
        v isa Number ? setproperty!(θn, c[1], val) : (v[c[2]] = val)
    end
    for s in unique!(first.(coords))
        Q = getproperty(θn, s)
        Q isa AbstractMatrix || continue
        for i in axes(Q, 1)
            Q[i, i] = zero(eltype(Q))
            Q[i, i] = -sum(view(Q, i, :))
        end
    end
    return θn
end

# Numeric probe of the design: for every individual the log rates must move linearly, with
# slopes `Z` that depend neither on the coordinates nor on the random effects, and the
# generator must be the same on all its rows. Returns the distinct slope rows `Z` and per
# individual the row of every generator entry (0: no coordinate), or `nothing`.
function _saem_rate_design(dm::DataModel, obs::Symbol, coords)
    model = get_model(dm)
    θ0 = get_θ0_untransformed(get_fixed(model))
    fixed_maps = _normalize_constants_re(dm, NamedTuple())
    const_cache = _build_constants_cache(dm, fixed_maps)
    cache = build_ll_cache(dm; force_saveat = true)
    cache isa Vector && (cache = cache[1])
    re_names = get_re_names(get_random(model))
    nc = length(coords)
    u0 = Float64[_saem_rate_get(θ0, c) for c in coords]
    δ1 = [0.2 + 0.6 * (k / (nc + 1)) + 0.013 * sin(k) for k in 1:nc]      # distinct steps
    δ2 = [-0.7 + 0.4 * (k / (nc + 1)) + 0.017 * cos(k) for k in 1:nc]
    θ1, θ2 = _saem_rate_set(θ0, coords, u0 .+ δ1), _saem_rate_set(θ0, coords, u0 .+ δ2)
    tol = 1.0e-8
    rowid = Dict{Vector{Float64}, Int}()
    pat = Vector{Matrix{Int}}(undef, length(get_individuals(dm)))
    function logq(i, info, b, θ)      # log generator of individual i, `nothing` when unusable
        # any failure at a probe point (a rate driven negative, a random effect off its
        # support) only means "not log-linear": the detection must not stop a fit
        rows = try
            obs_distributions(dm, i, θ, _build_eta_ind(dm, i, info, b, const_cache, θ0); cache, hmm_filter = false)
        catch
            return nothing
        end
        isempty(rows) && return nothing
        d1 = getproperty(rows[1], obs)
        d1 isa ContinuousTimeDiscreteStatesHMM || return nothing
        Q = d1.transition_matrix
        all(r -> getproperty(r, obs).transition_matrix == Q, rows) || return nothing
        K = size(Q, 1)
        any(Q[j, k] < 0 for j in 1:K, k in 1:K if j != k) && return nothing
        return [j == k ? 0.0 : log(Float64(Q[j, k])) for j in 1:K, k in 1:K]
    end
    for info in _build_re_batch_infos(dm, fixed_maps)[2]
        b0 = _re_prior_mean_b(dm, info, θ0, const_cache, cache, re_names)
        b1 = b0 .+ 0.37
        for i in get_inds(info)
            L0 = logq(i, info, b0, θ0)
            D1 = logq(i, info, b0, θ1)
            D2 = logq(i, info, b0, θ2)
            Lb, Db = logq(i, info, b1, θ0), logq(i, info, b1, θ1)
            any(isnothing, (L0, D1, D2, Lb, Db)) && return nothing
            K = size(L0, 1)
            D1 .-= L0
            D2 .-= L0
            Db .-= Lb
            Zi = zeros(K, K, nc)
            onehot = true
            for k in 1:K, j in 1:K
                (j == k || L0[j, k] == -Inf) && continue
                isfinite(D1[j, k]) || return nothing
                abs(D1[j, k]) <= tol && continue
                c = findfirst(x -> abs(D1[j, k] - x) <= tol, δ1)
                c === nothing ? (onehot = false) : (Zi[j, k, c] = 1.0)
            end
            if !onehot
                nc <= 32 || return nothing
                for c in 1:nc
                    e = zeros(nc)
                    e[c] = 0.5
                    Dc = logq(i, info, b0, _saem_rate_set(θ0, coords, u0 .+ e))
                    Dc === nothing && return nothing
                    Zi[:, :, c] .= (Dc .- L0) ./ 0.5
                end
            end
            P = zeros(Int, K, K)
            for k in 1:K, j in 1:K
                j == k && continue
                if L0[j, k] == -Inf     # structural zero: stays zero, no coordinate
                    (isnan(D1[j, k]) && isnan(D2[j, k]) && Lb[j, k] == -Inf) || return nothing
                    continue
                end
                z = Zi[j, k, :]
                all(isfinite, z) || return nothing
                for (D, δ) in ((D1, δ1), (D2, δ2), (Db, δ1))
                    abs(D[j, k] - sum(z .* δ)) <= tol || return nothing
                end
                z .= round.(z; digits = 7)
                all(iszero, z) && continue
                P[j, k] = get!(rowid, z, length(rowid) + 1)
            end
            pat[i] = P
        end
    end
    isempty(rowid) && return nothing
    Z = zeros(length(rowid), nc)
    for (z, r) in rowid
        Z[r, :] .= z
    end
    return (Z = Z, pat = pat)
end

function _saem_autodetect_hmm_rate_params!(pairs, dm, ir, assign_map, fixed_set)
    blocks = get_params(get_fixed(get_model(dm)))
    for (obs, ex) in zip(ir.obs_names, ir.obs_exprs)
        _saem_call_name(ex) === :ContinuousTimeDiscreteStatesHMM || continue
        length(ex.args) >= 4 || continue
        key = Symbol(obs, :__transition)
        any(p -> first(p) === key, pairs) && continue      # plain generator
        syms = sort!([s for s in _saem_expr_syms!(Set{Symbol}(), ex.args[2], assign_map) if s in fixed_set])
        isempty(syms) && continue
        all(s -> _saem_hmm_symbol_exclusive(dm, ir, assign_map, s, obs, 2), syms) || continue
        coords = _saem_rate_coords(blocks, syms)
        coords === nothing && continue
        design = Base.invokelatest(_saem_rate_design, dm, obs, coords)
        design === nothing && continue
        push!(
            pairs, key => (
                family = :lograte, target = Tuple(syms), hmm_type = :continuous_time, obs = obs,
                coords = coords, Z = design.Z, pat = design.pat,
            )
        )
    end
    return pairs
end

# Counts and exposures per design row; the exposure exp(offset) R is free of the coordinates.
function _saem_hmm_lograte_stats(dists::Vector, info, idx::Int, ::Type{T}, θ, fb) where {T}
    _, S, ok = fb
    (ok && S !== nothing) || return (nothing, false)
    Q = dists[1].transition_matrix
    P = info.pat[idx]
    lin = info.Z * T[_saem_rate_get(θ, c) for c in info.coords]
    num = zeros(T, length(lin))
    den = zeros(T, length(lin))
    for j in axes(S, 2), i in axes(S, 1)
        p = P[i, j]
        p == 0 && continue
        num[p] += S[i, j]
        den[p] += S[i, i] * T(Q[i, j]) * exp(-lin[p])
    end
    return ((family = :lograte, target = info.target, num = num, den = den), true)
end

# Maximizer of Σ_p num_p z_p'u - den_p exp(z_p'u) by damped Newton steps from the current u.
function _saem_hmm_lograte_updates!(updates, θ, st, info)
    keep = findall(>(eps(Float64)), st.den)      # rows never visited say nothing
    isempty(keep) && return updates
    Z = info.Z[keep, :]
    den = Float64.(st.den[keep])
    num = max.(Float64.(st.num[keep]), 1.0e-10 .* den)      # floor: the log rate stays finite
    u = Float64[_saem_rate_get(θ, c) for c in info.coords]
    f(v) = (l = Z * v; sum(num .* l .- den .* exp.(l)))
    for _ in 1:200
        μ = den .* exp.(Z * u)
        g = Z' * (num .- μ)
        maximum(abs, g) <= 1.0e-10 * max(1.0, sum(num)) && break
        H = Z' * (μ .* Z)
        # ridge: a coordinate that no visited row informs keeps its value
        step = (H + (1.0e-12 * max(tr(H), floatmin(Float64))) * I) \ g
        t, f0 = 1.0, f(u)
        while t > 1.0e-10 && !(f(u .+ t .* step) >= f0)
            t /= 2
        end
        u .+= t .* step
    end
    θn = _saem_rate_set(θ, info.coords, u)
    for s in info.target
        v = getproperty(θn, s)
        push!(updates, s => (v isa Number ? v : copy(v)))
    end
    return updates
end

# Baum–Welch statistics of one individual for a Poisson/Normal emission or a transition target.
function _saem_hmm_bw_stats_from_sequence(dists::Vector, ys::Vector, info, T::Type, θ, fb)
    γ, ξ, ok = fb
    ok || return (nothing, false)
    info.family === :transition && return ((family = :transition, target = info.target, sum_xi = ξ), true)
    info.family === :generator &&
        return ξ === nothing ? (nothing, false) : ((family = :generator, target = info.target, sum_nr = ξ), true)
    K = size(γ, 1)
    dists isa Vector{Any} && return _saem_hmm_bw_stats_from_sequence(identity.(dists), identity.(ys), info, T, θ, fb)
    fam_ok = info.family === :poisson ? (d -> d isa Poisson) : (d -> d isa Normal)
    sum_w = zeros(T, K, 1)
    sum_wy = zeros(T, K, 1)
    sum_wyy = zeros(T, K, 1)
    # Normal: residual about the state mean without its target, y - (μ_k - target[k]);
    # zero offset when the mean is the target itself.
    μ_sym = info.target isa Tuple ? info.target[1] : info.target
    μθ = info.family === :normal ? getproperty(θ, μ_sym) : nothing
    for t in eachindex(ys)
        ems = dists[t].emission_dists
        all(fam_ok, ems) || return (nothing, false)
        y = ys[t]
        ismissing(y) && continue
        yy = T(y)
        isfinite(yy) || return (nothing, false)
        for k in 1:K
            r = μθ === nothing ? yy : yy - (T(ems[k].μ) - T(μθ isa Number ? μθ : μθ[k]))
            w = γ[k, t]
            sum_w[k, 1] += w
            sum_wy[k, 1] += w * r
            sum_wyy[k, 1] += w * r * r
        end
    end
    return ((family = info.family, target = info.target, sum_w = sum_w, sum_wy = sum_wy, sum_wyy = sum_wyy), true)
end

# Value shaped like the current parameter (scalar, vector or matrix).
function _saem_shape_like(cur, v)
    cur isa Number && return v[1]
    cur isa AbstractMatrix && return reshape(v, size(cur))
    return vec(v)
end

function _saem_hmm_bw_updates!(updates, θ, st, col, keep = (name, v) -> v)
    ϵ = eps(Float64)
    if st.family === :transition
        P = getproperty(θ, st.target)
        n = st.sum_xi
        P_hat = similar(n)
        for i in axes(n, 1)
            r = sum(view(n, i, :))
            if r > ϵ
                # 1e-8, not eps: stick-breaking needs entries its ±20 logit can represent
                P_hat[i, :] .= max.(view(n, i, :) ./ r, 1.0e-8)
                P_hat[i, :] ./= sum(view(P_hat, i, :))
            else
                P_hat[i, :] .= view(P, i, :)    # state never visited: keep its row
            end
        end
        push!(updates, st.target => P_hat)
        return updates
    end
    if st.family === :generator
        Q = getproperty(θ, st.target)
        S = st.sum_nr
        Q_hat = similar(S)
        for i in axes(S, 1)
            r = S[i, i]
            for j in axes(S, 2)
                # floor: the log rate stays finite; a state never visited keeps its row
                Q_hat[i, j] = r > ϵ ? max(S[i, j] / r, 1.0e-10) : Q[i, j]
            end
            Q_hat[i, i] = zero(eltype(S))
            Q_hat[i, i] = -sum(view(Q_hat, i, :))
        end
        push!(updates, st.target => Q_hat)
        return updates
    end
    w = max.(vec(st.sum_w), ϵ)
    # a state never visited keeps its values, as it keeps its row of the transition matrix
    visited(name, v) = ifelse.(vec(st.sum_w) .> ϵ, v, vec(collect(getproperty(θ, name))))
    m = vec(st.sum_wy) ./ w
    if st.family === :poisson
        m = visited(st.target, max.(m, ϵ))
        push!(updates, st.target => _saem_shape_like(getproperty(θ, st.target), m))
        return updates
    end
    μ_sym, σ_sym = st.target isa Tuple ? st.target : (st.target, nothing)
    m = visited(μ_sym, m)
    push!(updates, μ_sym => _saem_shape_like(getproperty(θ, μ_sym), m))
    σ_sym === nothing && return updates
    m = vec(collect(keep(μ_sym, _saem_shape_like(getproperty(θ, μ_sym), m))))
    # Σ_t γ (y - μ_k)² per state, from the first and second weighted moments.
    ss = max.(vec(st.sum_wyy) .- 2 .* m .* vec(st.sum_wy) .+ m .^ 2 .* vec(st.sum_w), 0.0)
    σ_cur = getproperty(θ, σ_sym)
    σ_new = !(σ_cur isa Number) ? visited(σ_sym, sqrt.(ss ./ w)) :
        [sum(st.sum_w) > ϵ ? sqrt(sum(ss) / sum(w)) : σ_cur]
    push!(updates, σ_sym => _saem_shape_like(σ_cur, max.(σ_new, sqrt(ϵ))))
    return updates
end

# Shared DE-solve context for the two per-individual SAEM stats collectors.
# Byte-identical to the solve in `_loglikelihood_individual` (the flat-p template
# layout is shared through `cache.prob_templates`, so every user of the templates
# must pack identically). Returns `(sol_accessors, ok)`; `(nothing, true)` for
# non-DE models, `(nothing, false)` on a failed solve.
# SAEM sufficient-statistics solve. Delegates to the shared per-individual DE solve
# (`_ll_solve_de`: closed-form gate + flat-p template solve, shared prob_templates),
# returning `(sol_accessors, ok)`. Equivalent to the previous inline copy — u0 matches
# (`_ll_solve_de` folds the same `pre` via `_initial_state_with_pre`, as
# `calculate_initial_state` does) — and additionally supports crossing models for free.
function _saem_stats_sol_accessors(dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache)
    get_de(get_model(dm)) === nothing && return (nothing, true)
    pre = calculate_prede(
        get_model(dm), θ, η_ind, get_const_cov(get_individuals(dm)[idx])
    )
    sol_accessors = _ll_solve_de(dm, idx, θ, η_ind, cache, pre)
    return sol_accessors === nothing ? (nothing, false) : (sol_accessors, true)
end

function _saem_collect_hmm_stats_individual(
        dm::DataModel,
        idx::Int,
        θ,
        η_ind,
        cache::_LLCache,
        hmm_emission_params::NamedTuple
    )
    isempty(keys(hmm_emission_params)) && return (NamedTuple(), true)

    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    vary_cache = cache.vary_cache === nothing ? nothing : cache.vary_cache[idx]

    sol_accessors, solve_ok = _saem_stats_sol_accessors(dm, idx, θ, η_ind, cache)
    solve_ok || return (NamedTuple(), false)

    # Per-column row sequences: preallocated, index-written vectors keyed by a
    # NamedTuple (the row count and column set are both known up front) — the
    # previous `Dict{Symbol, Vector{Any}}` + per-row `push!` re-hashed the column
    # symbol and grew the vectors on every observation row.
    emi_cols = keys(hmm_emission_params)
    n_rows = length(obs_rows)
    seq_dist = NamedTuple{emi_cols}(
        ntuple(
            _ -> Vector{Any}(undef, n_rows),
            length(emi_cols)
        )
    )
    seq_y = NamedTuple{emi_cols}(
        ntuple(
            _ -> Vector{Any}(undef, n_rows),
            length(emi_cols)
        )
    )

    Tstats = promote_type(eltype(θ), Float64)
    vrows = vary_cache !== nothing ? vary_cache :
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)),
            _get_col(get_df(dm), get_time_col(dm))[obs_rows], n_rows
        )
    rowwise_re = _needs_rowwise_random_effects(dm, idx; obs_only = true)
    η_ind isa NamedTuple && (η_ind = ComponentArray(η_ind))
    row_tmpl = rowwise_re && n_rows > 0 ?
        _row_re_template(dm, idx, 1, η_ind; obs_only = true) : nothing
    rec = nothing   # state of a recursion over the rows; a `CAR1` outcome is not read here
    for i in eachindex(obs_rows)
        vary = vrows[i]
        η_row = rowwise_re ?
            _row_random_effects_fill(dm, idx, i, η_ind, row_tmpl; obs_only = true) :
            η_ind
        if _has_recursion(cache.helpers)
            ctx = (; prede = calculate_prede(model, θ, η_row, const_cov), helpers = cache.helpers)
            rec = _rec_next(Tstats, rec, ctx, const_cov, obs_series, vrows, i)
            vary = _rec_row(vary, rec)
        end
        obs = sol_accessors === nothing ?
            calculate_formulas_obs(model, θ, η_row, const_cov, vary) :
            calculate_formulas_obs(model, θ, η_row, const_cov, vary, sol_accessors)
        for col in emi_cols
            ocol = _saem_hmm_info_obs(getfield(hmm_emission_params, col), col)
            dist = getproperty(obs, ocol)
            _saem_is_hmm_distribution(dist) || return (NamedTuple(), false)
            getfield(seq_dist, col)[i] = dist
            getfield(seq_y, col)[i] = getfield(obs_series, ocol)[i]
        end
    end

    pairs = Pair{Symbol, Any}[]
    fb_memo = Dict{Symbol, Any}()   # one forward–backward per outcome column
    for col in emi_cols
        info = getfield(hmm_emission_params, col)
        _saem_hmm_emission_mapping_supported(info) || return (NamedTuple(), false)
        st, ok = info.family === :bernoulli ?
            _saem_hmm_bernoulli_stats_from_sequence(
                getfield(seq_dist, col), getfield(seq_y, col), info.target, Tstats
            ) : info.family === :lograte ?
            _saem_hmm_lograte_stats(
                getfield(seq_dist, col), info, idx, Tstats, θ,
                get!(
                    () -> _saem_hmm_forward_backward(getfield(seq_dist, col), getfield(seq_y, col), Tstats),
                    fb_memo, _saem_hmm_info_obs(info, col)
                )
            ) :
            _saem_hmm_bw_stats_from_sequence(
                getfield(seq_dist, col), getfield(seq_y, col), info, Tstats, θ,
                get!(
                    () -> _saem_hmm_forward_backward(getfield(seq_dist, col), getfield(seq_y, col), Tstats),
                    fb_memo, _saem_hmm_info_obs(info, col)
                )
            )
        ok || return (NamedTuple(), false)
        push!(pairs, col => st)
    end
    return (NamedTuple(pairs), true)
end

# `sc`: the current σ of a proportional target (sd `σ * g`), else `nothing`.
function _saem_push_outcome_stat(prev, dist, y, T::Type, sc = nothing)
    ismissing(y) && return prev
    dist isa _SAEMDiagNormal && return _saem_push_mvnormal_stat(prev, dist, y, T)
    parts = _saem_product_parts(dist)
    parts === nothing || return _saem_push_product_stat(prev, parts, y, T)
    family = _saem_outcome_family(dist)
    family == :unsupported && return nothing
    yy = T(y)
    isfinite(yy) || return prev

    if family == :normal
        resid = yy - T(dist.μ)
        if sc !== nothing
            # (y - μ) / g with g = sd / σ; a draw with g = 0 gives no statistic in this iteration
            resid *= sc / T(dist.σ)
            isfinite(resid) || return nothing
        end
        s1 = resid * resid
        s2 = zero(T)
        ss = s1
    elseif family == :lognormal
        yy > zero(T) || return nothing
        ly = log(yy)
        μ = T(dist.μ)
        r = ly - μ
        s1 = ly
        s2 = ly * ly
        ss = r * r
    elseif family == :exponential
        (isfinite(yy) && yy >= zero(T)) || return nothing
        s1 = yy
        s2 = zero(T)
        ss = zero(T)
    elseif family == :bernoulli
        (yy == zero(T) || yy == one(T)) || return nothing
        s1 = yy
        s2 = zero(T)
        ss = zero(T)
    else # :poisson
        (isfinite(yy) && yy >= zero(T)) || return nothing
        s1 = yy
        s2 = zero(T)
        ss = zero(T)
    end

    if prev === nothing
        return (family = family, s1 = s1, s2 = s2, ss = ss, n = 1)
    end
    prev.family == family || return nothing
    return (
        family = family,
        s1 = prev.s1 + s1,
        s2 = prev.s2 + s2,
        ss = prev.ss + ss,
        n = prev.n + 1,
    )
end

# Product outcome (#719): the statistics of the components summed over the observed elements.
function _saem_push_product_stat(prev, parts, y, ::Type{T}) where {T}
    (y isa AbstractArray && length(y) == length(parts)) || return nothing
    vals = y isa _MaskedCell ? y.vals : y
    st = prev
    for k in (y isa _MaskedCell ? y.idx : (1:length(vals)))
        v = vals[k]
        (ismissing(v) || !isfinite(T(v))) && continue
        st = _saem_push_outcome_stat(st, parts[k], v, T)
        st === nothing && return nothing
    end
    return st
end

# Isotropic Gaussian vector or array cell (#719), also a diagonal one with equal variances
# (checked by the target detection): the Normal statistic summed over the observed
# elements, each counted in `n`, so σ² = s1 / n is the weighted mean squared residual over the
# observed elements (Lean: SaemVectorScale.wmse_maximises).
function _saem_push_mvnormal_stat(prev, dist, y, ::Type{T}) where {T}
    (y isa AbstractArray && length(y) == length(dist)) || return nothing
    vals = y isa _MaskedCell ? y.vals : y
    μ = dist.μ
    s1 = zero(T)
    n = 0
    for k in (y isa _MaskedCell ? y.idx : (1:length(vals)))
        v = vals[k]
        ismissing(v) && continue
        r = T(v) - T(μ[k])
        isfinite(r) || continue
        s1 += r * r
        n += 1
    end
    n == 0 && return prev
    prev === nothing && return (family = :normal, s1 = s1, s2 = zero(T), ss = s1, n = n)
    prev.family == :normal || return nothing
    return (family = :normal, s1 = prev.s1 + s1, s2 = prev.s2, ss = prev.ss + s1, n = prev.n + n)
end

# Batch and likelihood weights scale an individual's sufficient statistics and its count: the batch
# weight times the individual's conditional-likelihood weight (RE statistics carry only the
# batch weight). `wd` is the draw weight, `nothing` for equally weighted draws.
function _saem_weight_outcome_stat(st, dm::DataModel, i::Int, wd)
    wd === nothing && _no_weights(dm) && return st
    w = _saem_times_draw_weight(_ind_wv(dm, i), wd)
    return (family = st.family, s1 = w * st.s1, s2 = w * st.s2, ss = w * st.ss, n = w * st.n)
end

function _saem_weight_hmm_stat(st, dm::DataModel, i::Int, wd)
    wd === nothing && _no_weights(dm) && return st
    w = _saem_times_draw_weight(_ind_wv(dm, i), wd)
    return _saem_hmm_stat_map(x -> w .* x, st)
end

@inline function _saem_merge_outcome_stats(a, b)
    a.family == b.family || return nothing
    return (
        family = a.family,
        s1 = a.s1 + b.s1,
        s2 = a.s2 + b.s2,
        ss = a.ss + b.ss,
        n = a.n + b.n,
    )
end

const _SAEMOutcomeStat{T} = NamedTuple{(:family, :s1, :s2, :ss, :n), Tuple{Symbol, T, T, T, Int}}

# A draw can be impossible at a new θ, for example with a negative sd: no statistics then, as after a
# failed solve.
function _saem_try_stats(collect_stats::F, args...) where {F}
    return try
        collect_stats(args...)
    catch err
        _is_numeric_error(err) || rethrow()
        (NamedTuple(), false)
    end
end

function _saem_collect_outcome_stats_individual(
        dm::DataModel,
        idx::Int,
        θ,
        η_ind,
        cache::_LLCache,
        obs_targets::NamedTuple,
        rng::AbstractRNG
    )
    isempty(keys(obs_targets)) && return (NamedTuple(), true)

    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    vary_cache = cache.vary_cache === nothing ? nothing : cache.vary_cache[idx]

    sol_accessors, solve_ok = _saem_stats_sol_accessors(dm, idx, θ, η_ind, cache)
    solve_ok || return (NamedTuple(), false)

    Tstats = promote_type(eltype(θ), Float64)
    vrows = vary_cache !== nothing ? vary_cache :
        _build_vary_cache_individual(
            get_vary(get_series(ind)), get_dyn(get_series(ind)),
            _get_col(get_df(dm), get_time_col(dm))[obs_rows], length(obs_rows)
        )
    η_ind isa NamedTuple && (η_ind = ComponentArray(η_ind))
    sol_acc = sol_accessors === nothing ? NamedTuple() : sol_accessors
    cols = _saem_target_cols(obs_series, obs_targets)
    scales = _saem_prop_scales(cols, obs_targets, θ, Tstats)
    # One entry per target column; `n = 0` marks a column without observed rows.
    if isempty(obs_rows) || !_needs_rowwise_random_effects(dm, idx; obs_only = true)
        return _saem_outcome_stats_rows(
            model, model.formulas.obs, θ, η_ind, cache, sol_acc, const_cov, obs_series,
            cols, vrows, nothing, nothing, rng, Tstats, scales
        )
    end
    lay = _row_re_static_layout(dm, idx, η_ind, cache, length(obs_rows))
    lay !== nothing && return _saem_outcome_stats_rows(
        model, model.formulas.obs, θ, η_ind, cache, sol_acc, const_cov, obs_series,
        cols, vrows, lay.axs, lay.row_map, rng, Tstats, scales
    )
    lay_any = _row_re_layout(dm, idx, η_ind, cache, length(obs_rows))
    return _saem_outcome_stats_rows(
        model, model.formulas.obs, θ, η_ind, cache, sol_acc, const_cov, obs_series,
        cols, vrows, lay_any.axs, lay_any.row_map, rng, Tstats, scales
    )
end

# Target columns in outcome-column order (the order in which censored values draw from
# the rng), as compile-time keys.
@generated function _saem_target_cols(::NamedTuple{C}, ::NamedTuple{K}) where {C, K}
    return :(Val{$(Tuple(c for c in C if c in K))}())
end

# Row loop of the outcome-statistics collector behind a function barrier (#529): the
# target columns are compile-time keys, the formula context is hoisted when η does not
# vary across rows, and a column without a statistic yet holds `n = 0`.
function _saem_outcome_stats_rows(
        model::M, obs_f::F, θ, η_ind, cache::_LLCache, sol_acc::SA, const_cov::CC,
        obs_series::NamedTuple, ::Val{K}, vrows::Vector{V}, axs::AX, row_map::RM,
        rng::AbstractRNG, ::Type{T}, scales::SC
    ) where {M, F, SA, CC, K, V, AX, RM, T, SC}
    # (values, scale) per column: a map over four NamedTuples is not unrolled
    ys = map(tuple, NamedTuple{K}(obs_series), scales)
    empty_stat = (family = :none, s1 = zero(T), s2 = zero(T), ss = zero(T), n = 0)
    acc = NamedTuple{K}(ntuple(_ -> empty_stat, length(K)))
    ctx0 = if row_map === nothing
        pre = calculate_prede(model, θ, η_ind, const_cov)
        (;
            fixed_effects = θ, random_effects = η_ind, prede = pre,
            helpers = cache.helpers, model_funs = cache.model_funs,
        )
    else
        nothing
    end
    rec = nothing   # state of a recursion over the rows; a `CAR1` outcome has no statistic
    for i in eachindex(vrows)
        ctx = if row_map === nothing
            ctx0
        else
            η_row = _row_re_gather(η_ind, axs, row_map, i)
            (;
                fixed_effects = θ, random_effects = η_row,
                prede = calculate_prede(model, θ, η_row, const_cov),
                helpers = cache.helpers, model_funs = cache.model_funs,
            )
        end
        vrow = vrows[i]
        if _has_recursion(ctx.helpers)
            rec = _rec_next(T, rec, ctx, const_cov, obs_series, vrows, i)
            vrow = _rec_row(vrow, rec)
        end
        obs = obs_f(ctx, sol_acc, const_cov, vrow)
        res = map(
            (st, d, y) -> _saem_outcome_stat_push(st, d, y[1][i], rng, T, y[2]),
            acc, NamedTuple{K}(obs), ys
        )
        all(last, values(res)) || return (acc, false)
        acc = map(first, res)
    end
    return (acc, true)
end

# Stands in for the shared rng in the threaded statistics pass: the draws for censored values
# are made in order, so such a column is left to the serial loop.
struct _SerialDraws <: Random.AbstractRNG end

# Outcome statistics of every individual and draw, computed over the threads and merged by the
# caller in draw order: the result does not depend on the thread count. `nothing` when a column
# has no statistic or needs draws; the serial loop then decides.
function _saem_threaded_outcome_stats(
        dm, batch_infos, b_chains, n_chains, θ, const_cache, obs_targets, draw_weights,
        ll_cache, serialization
    )
    out = Vector{Vector{Vector{Any}}}(undef, length(batch_infos))
    bad = Threads.Atomic{Bool}(false)
    _saem_foreach_batch(dm, ll_cache, length(batch_infos), serialization) do bi, cache
        info = batch_infos[bi]
        out[bi] = map(1:_saem_n_chains_at(n_chains, bi)) do c
            wd = _saem_draw_weight(draw_weights, bi, c)
            res = Any[]
            (bad[] || iszero(_batch_weight(dm, get_inds(info))) || (wd !== nothing && iszero(wd))) && return res
            for i in get_inds(info)
                η_ind = _build_eta_ind(dm, i, info, b_chains[bi][c], const_cache, θ)
                st, ok = _saem_try_stats(
                    _saem_collect_outcome_stats_individual, dm, i, θ, η_ind, cache, obs_targets, _SerialDraws()
                )
                ok || (bad[] = true)
                push!(res, st)
            end
            return res
        end
    end
    return bad[] ? nothing : out
end

# One row of one target column; `(stat, false)` when the column cannot be pooled.
@inline function _saem_outcome_stat_push(st, dist, y, rng, ::Type{T}, sc) where {T}
    _saem_outcome_family(dist) == :unsupported && return (st, true)
    _obs_is_missing(y) && return (st, true)
    rng isa _SerialDraws && dist isa Distributions.Censored && return (st, false)
    y_use, dist_base = _impute_censored_y(dist, y, rng)
    nxt = _saem_push_outcome_stat(st.n == 0 ? nothing : st, dist_base, y_use, T, sc)
    nxt === nothing && return (st, false)
    return (nxt::_SAEMOutcomeStat{T}, true)
end

# Number of draws contributed by batch `bi`. A mini-batched MCEM E-step can leave batches
# with different draw counts, so the count may be per-batch rather than shared.
@inline _saem_n_chains_at(n_chains::Int, ::Int) = n_chains
@inline _saem_n_chains_at(n_chains::AbstractVector{<:Integer}, bi::Int) = Int(n_chains[bi])

# Weight of draw `c` of batch `bi` in the sufficient statistics; `nothing` when all draws
# count once.
@inline _saem_draw_weight(::Nothing, ::Int, ::Int) = nothing
@inline _saem_draw_weight(draw_weights::AbstractVector, bi::Int, c::Int) = draw_weights[bi][c]
@inline _saem_times_draw_weight(w, ::Nothing) = w
@inline _saem_times_draw_weight(w, wd::Real) = w * wd

# Per-level offsets `c_i` of a random-effect mean `β + c_i`, read off the level's own prior
# distribution as `c_i = μ_i - β`. Random-effect distributions see only constant covariates,
# so `c_i` is genuinely level-constant. `mean_sym === nothing` is the known-mean case, where
# the whole mean is the offset.
function _saem_re_mean_offsets(
        dm::DataModel, batch_infos::Vector{REBatchInfo}, re::Symbol,
        mean_sym::Union{Symbol, Nothing}, θ::ComponentArray, ll_cache::_LLCache,
        ::Type{Tθ}
    ) where {Tθ}
    β = mean_sym === nothing ? zero(Tθ) : Tθ(getproperty(θ, mean_sym))
    dists = _re_dists_by_batch(dm, θ, ll_cache, re)
    return map(info -> [Tθ.(_saem_re_location(d)) .- β for d in dists(info)], batch_infos)
end

# Location of the RE on the scale its moments are formed on (log / ALR space for the
# multivariate log- and logit-normal families).
_saem_re_location(d) = Distributions.params(d)[1]
_saem_re_location(d::Distributions.MvLogNormal) = Distributions.mean(d.normal)
_saem_re_location(d::Distributions.MvLogitNormal) = Distributions.mean(d.normal)

# Adds the first and second moments of one effect at one draw of one batch. A function of its
# own because the batch types are not inferred in the collector: one dynamic call per draw
# instead of several per level.
function _saem_add_re_moments!(
        sum_x::Vector{T}, sum_xx::Matrix{T}, nvals::Int, wsum, rei, b, wb, family::Symbol, offsets
    ) where {T}
    for (li, lvl_id) in enumerate(get_levels(get_re_map(rei)))
        v = _re_value_from_b(rei, lvl_id, b)
        v === nothing && continue
        raw = v isa Number ? T[v] : T.(collect(v))
        x = if family == :lognormal || family == :mvlognormal
            all(raw .> zero(T)) || continue
            log.(raw)
        elseif family == :mvlogitnormal
            # ALR: z_i = log(η_i / η_{d+1}); raw is (d+1)-dim simplex vector
            all(raw .> zero(T)) || continue
            η_ref = raw[end]
            η_ref > zero(T) || continue
            log.(raw[begin:(end - 1)]) .- log(η_ref)
        elseif family == :normal || family == :mvnormal || family == :exponential
            raw
        else
            continue
        end
        offsets === nothing || (x = x .- offsets[li])
        sum_x .+= wb .* x
        # `vector * adjoint` dispatches to `broadcast(*, u, v)`, so this whole
        # accumulation is BLAS-free and bit-reproducible across CPU kernels. Do NOT
        # "optimize" it into `mul!`/`BLAS.syrk!`: that is exactly the dispatch the
        # closed-form M-step exists to avoid.
        sum_xx .+= wb .* (x * x')
        nvals += 1
        wsum += wb
    end
    return nvals, wsum
end

# Adds one individual's outcome statistics to the totals; `false` when a column mixes families.
function _saem_add_outcome_stats!(acc::Dict{Symbol, Any}, stats_i::NamedTuple, dm, i::Int, wd)
    for (col, st0) in pairs(stats_i)
        st0.n == 0 && continue
        st = _saem_weight_outcome_stat(st0, dm, i, wd)
        prev = get(acc, col, nothing)
        merged = prev === nothing ? st : _saem_merge_outcome_stats(prev, st)
        merged === nothing && return false
        acc[col] = merged
    end
    return true
end

# Collect this iteration's sufficient statistics from EVERY chain's sample. Each chain
# is a separate E-step draw: second moments must include the across-chain dispersion,
# so the chains' η are never averaged before the moments are formed (doing so deflates
# RE variance estimates by the within-posterior variance and collapses them to zero).
# `draw_weights[bi][c]` weights the draws (importance sampling); a draw of weight zero is not
# evaluated, since it can lie outside the support.
function _saem_builtin_collect_current_stats(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        b_chains::AbstractVector,
        n_chains::Union{Int, AbstractVector{<:Integer}},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        resid_var_param,
        hmm_emission_params::NamedTuple,
        re_cov_params::NamedTuple,
        re_mean_params::NamedTuple,
        re_family_map::NamedTuple,
        ll_cache::_LLCache,
        rng::AbstractRNG;
        re_mean_offsets::NamedTuple = NamedTuple(),
        draw_weights::Union{Nothing, AbstractVector{<:AbstractVector}} = nothing,
        threads = nothing   # (all caches, serialization)
    )
    Tθ = promote_type(eltype(θ), Float64)
    cache = get_laplace_cache(get_re_group_info(dm))
    re_names = get_re_names(cache)
    re_pairs = Pair{Symbol, Any}[]
    for re in _saem_builtin_re_targets(re_cov_params, re_mean_params)
        ri = findfirst(==(re), re_names)
        ri === nothing && continue

        family = haskey(re_family_map, re) ? getfield(re_family_map, re) : :normal
        mean_sym = haskey(re_mean_params, re) ? getfield(re_mean_params, re) : nothing
        offsets = if haskey(re_mean_offsets, re) && mean_sym isa Union{Symbol, Nothing}
            _saem_re_mean_offsets(dm, batch_infos, re, mean_sym, θ, ll_cache, Tθ)
        else
            nothing
        end
        # The mean is known (a literal or covariate-only expression) when it was centered
        # out and no fixed effect estimates it: the variance maximizer is then the second
        # moment about that mean, with no empirical-mean correction.
        known_mean = offsets !== nothing && mean_sym === nothing
        # The ALR coordinates of a simplex effect are one fewer than its entries.
        dim = get_dims(cache)[ri] - (family == :mvlogitnormal)
        sum_x = zeros(Tθ, dim)
        sum_xx = zeros(Tθ, dim, dim)
        nvals = 0
        wsum = 0.0
        for (bi, info) in enumerate(batch_infos), c in 1:_saem_n_chains_at(n_chains, bi)
            wb = _saem_times_draw_weight(
                _batch_weight(dm, get_inds(info)), _saem_draw_weight(draw_weights, bi, c)
            )
            iszero(wb) && continue
            nvals, wsum = _saem_add_re_moments!(
                sum_x, sum_xx, nvals, wsum, get_re_info(info)[ri], b_chains[bi][c], wb, family,
                offsets === nothing ? nothing : offsets[bi]
            )
        end
        (nvals == 0 || iszero(wsum)) && continue
        mean_x = sum_x ./ wsum
        second_x = sum_xx ./ wsum
        push!(
            re_pairs,
            re => (
                family = family, mean = mean_x, second = second_x,
                # Summed weight under batch or draw weights, so `mean * n` stays additive.
                n = get_weights(dm) === nothing && draw_weights === nothing ? nvals : wsum,
                known_mean = known_mean,
            )
        )
    end
    re_stats = NamedTuple(re_pairs)

    obs_targets = _saem_outcome_targets(get_obs_cols(dm), resid_var_param)
    outcome_pairs = Pair{Symbol, Any}[]
    if !isempty(keys(obs_targets))
        obs_acc = Dict{Symbol, Any}()
        all_supported = true
        pre = threads === nothing || !(threads[2] isa SciMLBase.EnsembleThreads) ? nothing :
            _saem_threaded_outcome_stats(
                dm, batch_infos, b_chains, n_chains, θ, const_cache, obs_targets, draw_weights, threads...
            )
        for (bi, info) in enumerate(batch_infos), c in 1:_saem_n_chains_at(n_chains, bi)
            iszero(_batch_weight(dm, get_inds(info))) && continue
            wd = _saem_draw_weight(draw_weights, bi, c)
            wd !== nothing && iszero(wd) && continue
            b = b_chains[bi][c]
            for (k, i) in enumerate(get_inds(info))
                stats_i, ok = pre !== nothing ? (pre[bi][c][k], true) :
                    _saem_try_stats(
                        _saem_collect_outcome_stats_individual, dm, i, θ,
                        _build_eta_ind(dm, i, info, b, const_cache, θ), ll_cache, obs_targets, rng
                    )
                if !ok
                    all_supported = false
                    break
                end
                all_supported = _saem_add_outcome_stats!(obs_acc, stats_i, dm, i, wd)
                all_supported || break
            end
            all_supported || break
        end
        if all_supported
            for col in get_obs_cols(dm)
                haskey(obs_acc, col) && push!(outcome_pairs, col => obs_acc[col])
            end
        end
    end
    hmm_pairs = Pair{Symbol, Any}[]
    if !isempty(keys(hmm_emission_params))
        hmm_acc = Dict{Symbol, Any}()
        all_supported = true
        for (bi, info) in enumerate(batch_infos), c in 1:_saem_n_chains_at(n_chains, bi)
            iszero(_batch_weight(dm, get_inds(info))) && continue
            wd = _saem_draw_weight(draw_weights, bi, c)
            wd !== nothing && iszero(wd) && continue
            b = b_chains[bi][c]
            for i in get_inds(info)
                η_ind = _build_eta_ind(dm, i, info, b, const_cache, θ)
                stats_i, ok = _saem_try_stats(
                    _saem_collect_hmm_stats_individual, dm, i, θ, η_ind, ll_cache, hmm_emission_params
                )
                if !ok
                    all_supported = false
                    break
                end
                for (col, st0) in pairs(stats_i)
                    st = _saem_weight_hmm_stat(st0, dm, i, wd)
                    prev = get(hmm_acc, col, nothing)
                    if prev === nothing
                        hmm_acc[col] = st
                    else
                        merged = _saem_merge_hmm_stats(prev, st)
                        merged === nothing && (all_supported = false; break)
                        hmm_acc[col] = merged
                    end
                end
                all_supported || break
            end
            all_supported || break
        end
        if all_supported
            for col in keys(hmm_emission_params)
                haskey(hmm_acc, col) && push!(hmm_pairs, col => hmm_acc[col])
            end
        end
    end

    return (re = re_stats, outcome = NamedTuple(outcome_pairs), hmm = NamedTuple(hmm_pairs))
end

# Cap on the SA step of the closed-form statistics of multivariate normal REs (mean and
# second moment). With γ = 1 the full Ω was reset each iteration to the moments of one draw per
# subject; that noise fed back through the posterior draws and drove the correlation to the
# rank-1 boundary, which is absorbing (#441). A ~10-iteration memory removes it at no cost.
const _SAEM_MVN_STATS_GAMMA_CAP = 0.1
# The same feedback acts on a single ω: at γ = 1 and few draws `n` (levels × chains), log ω is a
# noisy recursion with downward drift of order γ / n, which small values leave only slowly (#613).
_saem_re_stats_gamma_cap(n::Real) = clamp(n / 1000, 0.3, 1.0)
# Cap for the outcome SDs of the numeric M-step, see `_saem_sa_step`.
const _SAEM_OUTCOME_SD_GAMMA_CAP = 0.3

# Sorts the symbols of an outcome SD: `sds` gets those it grows with, as sums, products and positive
# powers of them, and `other` the rest, such as a precision.
function _saem_sd_syms!(sds, other, ex, assign_map, seen = Set{Symbol}())
    rec(a) = _saem_sd_syms!(sds, other, a, assign_map, seen)
    positive(x) = x isa Real ? x > 0 : Meta.isexpr(x, :call, 3) && x.args[1] === :/ && all(positive, x.args[2:3])
    name = _saem_call_name(ex)
    if ex isa Symbol
        ex in seen && return nothing
        push!(seen, ex)
        haskey(assign_map, ex) ? rec(assign_map[ex]) : push!(sds, ex)
    elseif name in (:+, :*, :sqrt, :√, :abs, :abs2, :hypot, :max)
        foreach(rec, ex.args[2:end])
    elseif name === :/ || (name === :^ && positive(ex.args[3])) || (ex isa Expr && ex.head === :ref)
        k = ex.head === :ref ? 1 : 2
        rec(ex.args[k])
        foreach(a -> _saem_expr_syms!(other, a, assign_map), ex.args[(k + 1):end])
    else
        _saem_expr_syms!(other, ex, assign_map)
    end
    return nothing
end

# Free fixed effects on the log scale that occur only in the SD of normal or log-normal outcomes and
# that it grows with, such as `s` and `p` in `Normal(f, sqrt(s^2 + (p * f)^2))`.
function _saem_outcome_sds(model, free_names)
    ir = get_formulas_ir(get_formulas(model))
    assign_map = _saem_formulas_assignment_map(ir)
    sds, other = Set{Symbol}(), _compute_de_fe_syms(model)
    foreach(syms -> union!(other, syms), values(get_re_syms(get_random(model))))
    for ex in ir.obs_exprs
        d = _saem_call_name(ex) === :censored ? _saem_censored_inner_dist_expr(ex) : ex
        has_sd = _saem_call_name(d) in (:Normal, :LogNormal) && length(d.args) == 3
        has_sd && _saem_sd_syms!(sds, other, d.args[3], assign_map)
        _saem_expr_syms!(other, has_sd ? d.args[2] : d, assign_map)
        d === ex || foreach(a -> a === d || _saem_expr_syms!(other, a, assign_map), ex.args)
    end
    return filter(free_names) do s
        p = getproperty(get_params(get_fixed(model)), s)
        s in sds && !(s in other) && p isa Union{RealNumber, RealVector} && all(==(:log), vcat(p.scale))
    end
end

# SA step of the numeric M-step from `old` to `new` on the transformed scale. The entries `sds`, log
# SDs of outcomes, average the variances instead, σ² = (1 - γ) σ_old² + γ σ_new²: next to another
# error term an SD can be 0 at the maximum for one set of draws, and since the derivative in log σ
# vanishes there, a step that follows it on the log scale cannot be undone.
function _saem_sa_step(old, new, gain, sds)
    out = old .+ gain .* (new .- old)
    for i in sds
        out[i] = logaddexp(log1p(-gain[i]) + 2 * old[i], log(gain[i]) + 2 * new[i]) / 2
    end
    return out
end

function _saem_builtin_smooth_re_stats(prev_re::NamedTuple, curr_re::NamedTuple, γ0::Real)
    keys_order = Symbol[collect(keys(prev_re))...]
    for re in keys(curr_re)
        re in keys_order || push!(keys_order, re)
    end
    pairs = Pair{Symbol, Any}[]
    for re in keys_order
        if haskey(prev_re, re) && haskey(curr_re, re)
            p = getfield(prev_re, re)
            c = getfield(curr_re, re)
            fam = hasproperty(c, :family) ? c.family : :normal
            cap = fam === :mvnormal ? _SAEM_MVN_STATS_GAMMA_CAP : _saem_re_stats_gamma_cap(c.n)
            γ = min(γ0, cap)
            # The moments are divided by `n`, which differs between scaled mini-batches. Blending
            # them with weight g averages the sums, not the ratios; g = γ when `n` is constant.
            n = _saem_blend(p.n, c.n, γ)
            g = γ * (c.n / n)
            push!(
                pairs,
                re => (
                    family = hasproperty(c, :family) ? c.family :
                        (hasproperty(p, :family) ? p.family : :normal),
                    mean = _saem_blend(p.mean, c.mean, g),
                    second = _saem_blend(p.second, c.second, g),
                    n = n,
                    known_mean = hasproperty(c, :known_mean) ? c.known_mean :
                        (hasproperty(p, :known_mean) && p.known_mean),
                )
            )
        elseif haskey(curr_re, re)
            push!(pairs, re => getfield(curr_re, re))
        else
            push!(pairs, re => getfield(prev_re, re))
        end
    end
    return NamedTuple(pairs)
end

function _saem_builtin_smooth_outcome_stats(
        prev_out::NamedTuple, curr_out::NamedTuple, γ::Real
    )
    keys_order = Symbol[collect(keys(prev_out))...]
    for col in keys(curr_out)
        col in keys_order || push!(keys_order, col)
    end
    pairs = Pair{Symbol, Any}[]
    for col in keys_order
        if haskey(prev_out, col) && haskey(curr_out, col)
            p = getfield(prev_out, col)
            c = getfield(curr_out, col)
            if p.family == c.family
                push!(
                    pairs,
                    col => (
                        family = c.family,
                        s1 = _saem_blend(p.s1, c.s1, γ),
                        s2 = _saem_blend(p.s2, c.s2, γ),
                        ss = _saem_blend(p.ss, c.ss, γ),
                        # differs between scaled mini-batches, so it is averaged like the sums
                        n = _saem_blend(p.n, c.n, γ),
                    )
                )
            else
                push!(pairs, col => c)
            end
        elseif haskey(curr_out, col)
            # A column without a row in one of the two mini-batches has sums of zero there; this matters
            # when columns share a parameter. An empty tuple means that no statistics are available.
            st = getfield(curr_out, col)
            push!(pairs, col => isempty(prev_out) ? st : _saem_scale_outcome_stat(st, γ))
        else
            st = getfield(prev_out, col)
            push!(pairs, col => isempty(curr_out) ? st : _saem_scale_outcome_stat(st, 1 - γ))
        end
    end
    return NamedTuple(pairs)
end

_saem_scale_outcome_stat(st, c::Real) =
    merge(st, (; s1 = c .* st.s1, s2 = c .* st.s2, ss = c .* st.ss, n = c * st.n))

function _saem_builtin_smooth_hmm_stats(prev_hmm::NamedTuple, curr_hmm::NamedTuple, γ::Real)
    keys_order = Symbol[collect(keys(prev_hmm))...]
    for col in keys(curr_hmm)
        col in keys_order || push!(keys_order, col)
    end
    pairs = Pair{Symbol, Any}[]
    for col in keys_order
        if haskey(prev_hmm, col) && haskey(curr_hmm, col)
            p = getfield(prev_hmm, col)
            c = getfield(curr_hmm, col)
            if p.family == c.family && p.target == c.target
                push!(pairs, col => _saem_hmm_stat_map2((a, b) -> _saem_blend(a, b, γ), p, c))
            else
                push!(pairs, col => c)
            end
        elseif haskey(curr_hmm, col)
            push!(pairs, col => getfield(curr_hmm, col))
        else
            push!(pairs, col => getfield(prev_hmm, col))
        end
    end
    return NamedTuple(pairs)
end

function _saem_builtin_smooth_stats(prev_stats, curr_stats, γ::Real)
    prev_stats === nothing && return curr_stats
    re = _saem_builtin_smooth_re_stats(prev_stats.re, curr_stats.re, γ)
    outcome = _saem_builtin_smooth_outcome_stats(prev_stats.outcome, curr_stats.outcome, γ)
    hmm = _saem_builtin_smooth_hmm_stats(prev_stats.hmm, curr_stats.hmm, γ)
    return (; re, outcome, hmm)
end

@inline function _saem_named_target_value(target::NamedTuple, keys::Tuple)
    for k in keys
        haskey(target, k) && return getfield(target, k)
    end
    vals = collect(values(target))
    return length(vals) == 1 ? vals[1] : nothing
end

function _saem_target_hits_param(θ::ComponentArray, target)
    if target isa Symbol
        return hasproperty(θ, target)
    elseif target isa NamedTuple
        for v in values(target)
            _saem_target_hits_param(θ, v) && return true
        end
        return false
    elseif target isa Tuple || target isa AbstractVector
        for v in target
            _saem_target_hits_param(θ, v) && return true
        end
        return false
    else
        return false
    end
end

function _saem_lognormal_targets(target)
    if target isa NamedTuple
        μ_target = _saem_named_target_value(target, (:μ, :mu))
        σ_target = _saem_named_target_value(target, (:σ, :sigma, :scale))
        return μ_target, σ_target
    elseif target isa Tuple || target isa AbstractVector
        vals = collect(target)
        if length(vals) == 2
            return vals[1], vals[2]
        elseif length(vals) == 1
            return nothing, vals[1]
        else
            return nothing, nothing
        end
    elseif target isa Symbol
        return nothing, target
    end
    return nothing, nothing
end

function _saem_outcome_update_from_stat!(
        updates::Vector{Pair{Symbol, Any}},
        θ::ComponentArray,
        target,
        stat,
        col::Symbol,
        keep = (name, v) -> v
    )
    n = stat.n
    if !(n > 0)
        # no row in the mini-batch at step size 1: the values stay, as for a state never visited
        for s in _saem_collect_target_symbols!(Symbol[], target)
            hasproperty(θ, s) && push!(updates, s => copy(getproperty(θ, s)))
        end
        return nothing
    end
    T = promote_type(eltype(θ), typeof(stat.s1))
    if stat.family == :normal
        σ2 = stat.s1 / T(n)
        σ_hat = sqrt(max(σ2, zero(T)))
        t = target isa NamedTuple ? _saem_named_target_value(target, (:σ, :sigma, :scale)) :
            target
        t === nothing ||
            _saem_push_param_updates!(updates, θ, t, σ_hat; context = "outcome.$(col)")
        return nothing
    elseif stat.family == :lognormal
        μ_target, σ_target = _saem_lognormal_targets(target)
        μ_hat = stat.s1 / T(n)
        if μ_target !== nothing
            _saem_push_param_updates!(
                updates, θ, μ_target, μ_hat; context = "outcome.$(col).μ"
            )
        end
        if σ_target !== nothing
            use_free_μ = μ_target !== nothing && _saem_target_hits_param(θ, μ_target)
            var_log = use_free_μ ? max(stat.s2 / T(n) - μ_hat * μ_hat, zero(T)) + (μ_hat - only(keep(μ_target, μ_hat)))^2 :
                max(stat.ss / T(n), zero(T))
            σ_hat = sqrt(var_log)
            _saem_push_param_updates!(
                updates, θ, σ_target, σ_hat; context = "outcome.$(col).σ"
            )
        end
        return nothing
    elseif stat.family == :exponential
        θ_hat = max(stat.s1 / T(n), eps(T))
        t = target isa NamedTuple ? _saem_named_target_value(target, (:θ, :scale, :theta)) :
            target
        t === nothing ||
            _saem_push_param_updates!(updates, θ, t, θ_hat; context = "outcome.$(col)")
        return nothing
    elseif stat.family == :bernoulli
        p_hat = clamp(stat.s1 / T(n), eps(T), one(T) - eps(T))
        t = target isa NamedTuple ? _saem_named_target_value(target, (:p,)) : target
        t === nothing ||
            _saem_push_param_updates!(updates, θ, t, p_hat; context = "outcome.$(col)")
        return nothing
    elseif stat.family == :poisson
        λ_hat = max(stat.s1 / T(n), eps(T))
        t = target isa NamedTuple ? _saem_named_target_value(target, (:λ, :lambda)) : target
        t === nothing ||
            _saem_push_param_updates!(updates, θ, t, λ_hat; context = "outcome.$(col)")
        return nothing
    end
    return nothing
end

function _saem_unique_updates(updates::Vector{Pair{Symbol, Any}})
    seen = Dict{Symbol, Int}()
    out = Pair{Symbol, Any}[]
    for p in updates
        sym = p.first
        if haskey(seen, sym)
            out[seen[sym]] = p
        else
            push!(out, p)
            seen[sym] = length(out)
        end
    end
    return out
end

@inline function _saem_clamp_value_to_bounds(v, lb, ub)
    if v isa Number
        return clamp(v, lb, ub)
    elseif v isa AbstractArray
        return clamp.(v, lb, ub)
    end
    return v
end

function _saem_clamp_constants_to_bounds(constants::NamedTuple, fe::FixedEffects)
    isempty(keys(constants)) && return constants
    lower_u, upper_u = get_bounds_untransformed(fe)
    pairs = Pair{Symbol, Any}[]
    for name in keys(constants)
        val = getfield(constants, name)
        if hasproperty(lower_u, name) && hasproperty(upper_u, name)
            lb = getproperty(lower_u, name)
            ub = getproperty(upper_u, name)
            val = _saem_clamp_value_to_bounds(val, lb, ub)
        end
        push!(pairs, name => val)
    end
    return NamedTuple(pairs)
end

# A covariance with the constraints of its `RealLiePSDMatrix` (block zeros, pinned eigenvalues,
# eigenvalue bounds) or `RealSDCorrelationMatrix` (fixed and bounded SDs) enforced. Without pinned
# eigenvalues and with one eigenvalue interval per block this clips the eigenvalues of each block,
# which is the constrained maximizer of the M-step.
function _em_project_lie(fe::FixedEffects, name::Symbol, Ω::AbstractMatrix)
    spec = get(_spec_map(fe), name, nothing)
    (spec === nothing || !(spec.kind in (:lie, :partial_correlation))) && return Ω
    lb, ub = (getproperty(b, name) for b in get_bounds_transformed(fe))
    layout = spec.lie
    if spec.kind === :partial_correlation
        isempty(layout.fixed_idx) && !any(isfinite, lb) && !any(isfinite, ub) && return Ω
        return _vech_kind_inverse(spec, clamp.(_vech_kind_forward(spec, Ω), lb, ub))
    end
    layout === nothing && !any(isfinite, lb) && !any(isfinite, ub) && return Ω
    t = clamp.(layout === nothing ? liepsd_forward(Ω) : _liepsd_forward_layout(Ω, layout), lb, ub)
    return layout === nothing ? liepsd_inverse(t) : _liepsd_inverse_layout(t, layout)
end

# Whether clipping gives the closed-form M-step of this covariance (see `_em_project_lie`).
function _em_lie_closed_form(fe::FixedEffects, target)
    p = target isa Symbol && hasproperty(get_params(fe), target) ? getproperty(get_params(fe), target) : nothing
    p isa RealSDCorrelationMatrix &&
        return isempty(p.fixed_sds) && all(iszero, p.sd_lower) && all(isinf, p.sd_upper)
    p isa RealLiePSDMatrix || return true
    one_interval(b) = allequal(p.eigenvalue_lower[b]) && allequal(p.eigenvalue_upper[b])
    return isempty(p.fixed_eigenvalues) && all(k -> one_interval(p.blocks .== k), p.blocks)
end

@light function _saem_builtin_updates_from_smoothed_stats(
        dm::DataModel,
        θ::ComponentArray,
        stats,
        resid_var_param,
        hmm_emission_params::NamedTuple,
        re_cov_params::NamedTuple,
        re_mean_params::NamedTuple;
        constants::NamedTuple = NamedTuple()
    )
    stats === nothing && return NamedTuple()
    updates = Pair{Symbol, Any}[]
    # The value a mean ends at: its constant, or its update clamped to the declared bounds. The
    # spread is the second moment about that value, not about the free maximizer.
    fe = get_fixed(get_model(dm))
    keep(name, v) = haskey(constants, name) ? getproperty(θ, name) :
        only(values(_saem_clamp_constants_to_bounds(NamedTuple{(name,)}((v,)), fe)))

    if !isempty(keys(stats.outcome))
        if resid_var_param isa Symbol
            agg = nothing
            mixed = false
            for col in keys(stats.outcome)
                st = getfield(stats.outcome, col)
                if agg === nothing
                    agg = st
                elseif agg.family == st.family
                    agg = _saem_merge_outcome_stats(agg, st)
                else
                    mixed = true
                    break
                end
            end
            if !mixed && agg !== nothing
                _saem_outcome_update_from_stat!(updates, θ, resid_var_param, agg, :all, keep)
            end
        elseif resid_var_param isa NamedTuple
            # columns with the same target are pooled; families that cannot be stay numeric
            cols = filter(c -> haskey(stats.outcome, c), collect(keys(resid_var_param)))
            targets = unique(resid_var_param[c] for c in cols)
            syms_of(t) = _saem_collect_target_symbols!(Symbol[], t)
            for target in targets
                count(t -> !isdisjoint(syms_of(t), syms_of(target)), targets) == 1 || continue
                same = filter(c -> resid_var_param[c] == target, cols)
                st = reduce((a, b) -> a === nothing ? a : _saem_merge_outcome_stats(a, b), (stats.outcome[c] for c in same))
                st === nothing || _saem_outcome_update_from_stat!(updates, θ, target, st, first(same), keep)
            end
        end
    end

    if !isempty(keys(stats.hmm))
        for col in keys(hmm_emission_params)
            haskey(stats.hmm, col) || continue
            st = getfield(stats.hmm, col)
            if st.family in (:poisson, :normal, :transition, :generator)
                _saem_hmm_bw_updates!(updates, θ, st, col, keep)
                continue
            end
            if st.family === :lograte
                _saem_hmm_lograte_updates!(updates, θ, st, getfield(hmm_emission_params, col))
                continue
            end
            st.family == :hmm_bernoulli || continue
            target = st.target
            sum_w = st.sum_w
            sum_wy = st.sum_wy
            p_hat = clamp.(
                sum_wy ./ max.(sum_w, eps(eltype(sum_w))),
                eps(eltype(sum_w)), one(eltype(sum_w)) - eps(eltype(sum_w))
            )
            if target isa Symbol && hasproperty(θ, target)
                θ_target = getproperty(θ, target)
                # a state never visited keeps its probability
                cur = θ_target isa Number ? θ_target :
                    length(θ_target) == length(p_hat) ? reshape(vec(collect(θ_target)), size(p_hat)) : p_hat
                p_hat = ifelse.(sum_w .> eps(eltype(sum_w)), p_hat, cur)
                val = if θ_target isa AbstractVector
                    vec(p_hat)
                elseif θ_target isa AbstractMatrix
                    p_hat
                elseif θ_target isa Number
                    vec(p_hat)[1]
                else
                    vec(p_hat)
                end
                push!(updates, target => val)
            else
                _saem_push_param_updates!(
                    updates, θ, target, vec(p_hat); context = "hmm.$(col)"
                )
            end
        end
    end

    for re in _saem_builtin_re_targets(re_cov_params, re_mean_params)
        haskey(stats.re, re) || continue
        st = getfield(stats.re, re)
        family = hasproperty(st, :family) ? st.family : :normal
        if family == :exponential
            if haskey(re_cov_params, re)
                θ_hat = max.(st.mean, eps(eltype(st.mean)))
                cov_target = getfield(re_cov_params, re)
                if cov_target isa Symbol
                    if hasproperty(θ, cov_target)
                        θ_cov = getproperty(θ, cov_target)
                        if θ_cov isa AbstractVector
                            push!(updates, cov_target => θ_hat)
                        else
                            push!(updates, cov_target => θ_hat[1])
                        end
                    end
                else
                    _saem_push_param_updates!(
                        updates, θ, cov_target, θ_hat;
                        context = "re_cov_params.$(re)"
                    )
                end
            end
            continue
        end

        μ_hat = st.mean
        S2_hat = st.second
        # `vector * adjoint` is a broadcast, not BLAS (see the accumulator). With a known
        # mean the moments are already central, so there is nothing to subtract.
        Σ_hat = (hasproperty(st, :known_mean) && st.known_mean) ? S2_hat :
            S2_hat .- μ_hat * μ_hat'
        if haskey(re_mean_params, re)
            ups = Pair{Symbol, Any}[]
            _saem_push_param_updates!(
                ups, θ, getfield(re_mean_params, re), μ_hat; context = "re_mean_params.$(re)"
            )
            kept = reduce(vcat, [vec(collect(keep(k, v))) for (k, v) in ups]; init = similar(μ_hat, 0))
            length(kept) == length(μ_hat) && (Σ_hat = Σ_hat .+ (μ_hat .- kept) * (μ_hat .- kept)')
        end
        if any(!isfinite, Σ_hat)
            @warn "SAEM closed-form: non-finite covariance estimate for RE :$re; skipping update."
            continue
        end
        Σ_hat = 0.5 .* (Σ_hat .+ Σ_hat')
        var_diag = max.(diag(Σ_hat), zero(eltype(Σ_hat)))
        σ_diag = sqrt.(var_diag)
        cov_diag = (
                family == :mvnormal || family == :mvlognormal ||
                family == :mvlogitnormal
            ) ? var_diag : σ_diag

        if haskey(re_mean_params, re)
            _saem_push_param_updates!(
                updates, θ, getfield(re_mean_params, re), μ_hat;
                context = "re_mean_params.$(re)"
            )
        end
        if haskey(re_cov_params, re)
            cov_target = getfield(re_cov_params, re)
            if cov_target isa Symbol
                if hasproperty(θ, cov_target)
                    θ_cov = getproperty(θ, cov_target)
                    if θ_cov isa AbstractMatrix
                        Ω_hat = copy(Σ_hat)
                        base = mean(diag(Ω_hat))
                        scale = isfinite(base) ? max(abs(base), one(base)) :
                            one(real(eltype(Ω_hat)))
                        jitter = max(sqrt(eps(real(eltype(Ω_hat)))), 1.0e-8 * scale)
                        # At most 1e-6 of each variance: the whole jitter can exceed the variance of an
                        # effect in small units. It is for a covariance without variance in some direction.
                        Ω_rel = Ω_hat + Diagonal(min.(jitter, 1.0e-6 .* var_diag))
                        Ω_hat = isposdef(Ω_rel) ? Ω_rel : Ω_hat + jitter * I
                        push!(updates, cov_target => _em_project_lie(get_fixed(get_model(dm)), cov_target, Ω_hat))
                    elseif θ_cov isa AbstractVector
                        push!(updates, cov_target => cov_diag)
                    else
                        push!(updates, cov_target => cov_diag[1])
                    end
                end
            else
                _saem_push_param_updates!(
                    updates, θ, cov_target, cov_diag;
                    context = "re_cov_params.$(re)"
                )
            end
        end
    end
    return NamedTuple(_saem_unique_updates(updates))
end

# Sum of active snapshot weights (always Float64; used for renormalization in _saem_Q).
function _saem_store_weight_sum(store::_SAEMSampleStore)
    s = 0.0
    h = store.head
    @inbounds for _ in 1:(store.len)
        s += store.weights[h]
        h = h == store.capacity ? 1 : h + 1
    end
    return s
end

# Ring-buffer sample loop of one batch. A function barrier: `batch_infos` has an abstract
# element type, so only here is `info` concrete and the per-sample calls static (#529).
# Returns the weighted sum and `false` at the first non-finite log-density.
function _saem_Q_batch_acc(
        logf_fn::F, dm::DataModel, info::I, θ::ComponentArray,
        const_cache::REConstantsCache, cache::C, store::_SAEMSampleStore, bi::Int,
        h_start::Int, active_len::Int, anneal_sds::NamedTuple, ::Type{T}, tab = nothing
    ) where {F, I, C, T}
    acc = zero(T)
    h = h_start
    cap = store.capacity
    # θ is fixed for this whole Q evaluation — hoist the θ-only work
    # (symmetrize + RE-distribution table) out of the sample loop.
    tctx = _safe_theta_ctx(dm, info, θ, cache; tab)
    @inbounds for _ in 1:active_len
        w = store.weights[h]
        snap = store.snaps[h][bi]
        h = h == cap ? 1 : h + 1
        logf = logf_fn(
            dm, info, θ, snap, const_cache, cache;
            anneal_sds = anneal_sds, tctx = tctx
        )
        isfinite(logf) || return (acc, false)
        acc += w * logf
    end
    return (acc, true)
end

# Weighted ring-buffer average of a per-batch log-density. `logf_fn` selects the
# density: `_laplace_logf_batch` (full log-joint) for Q, `_re_logpdf_batch` (RE
# prior only, no ODE work) for Q2. Julia specializes on the function argument,
# so both wrappers compile to exactly the historical per-density bodies.
# `q_cache` optionally reuses the per-batch accumulator between calls (the Q
# M-step objective); Q2 passes `nothing` and gets a fresh vector.
function _saem_Q_core(
        logf_fn::F, dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        store::_SAEMSampleStore;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        q_cache::Union{Nothing, _SAEMQCache} = nothing,
        anneal_sds::NamedTuple = NamedTuple(), stab = nothing
    ) where {F}
    total = zero(eltype(θ))
    store.len == 0 && return total
    # Compute weight sum once (Float64) for renormalization; guard against degenerate store.
    weight_sum = _saem_store_weight_sum(store)
    weight_sum < 1.0e-300 && return total
    # Capture head/len as locals — they must not change during Q evaluation.
    h_start = store.head
    active_len = store.len
    Tθ = eltype(θ)
    # Constant-RE batches (n_b == 0): logf is independent of snap — evaluate once and add
    # directly to the result, bypassing the weight-normalized average over the ring buffer.
    const_total = zero(Tθ)
    ll_cache_c = ll_cache isa Vector ? ll_cache[1] : ll_cache
    for (bi, info) in enumerate(batch_infos)
        (get_n_b(info) > 0 || iszero(_batch_weight(dm, get_inds(info)))) && continue
        logf = logf_fn(
            dm, info, θ, Tθ[], const_cache, ll_cache_c; anneal_sds = anneal_sds
        )
        !isfinite(logf) && return Tθ(Inf)
        const_total += _batch_weight(dm, get_inds(info)) * logf
    end
    # RE-free model-function values of all sampled batches, stacked (#406; `stab`: of a split pass)
    tab = stab !== nothing ? stab : _batches_refree_table(
            dm, batch_infos, θ, ll_cache_c, findall(info -> get_n_b(info) > 0, batch_infos)
        )
    if serialization isa SciMLBase.EnsembleThreads
        nthreads = Threads.maxthreadid()
        caches = _saem_thread_caches(dm, ll_cache, nthreads)
        use_cache = q_cache !== nothing && eltype(q_cache.partial_obj) === Tθ
        partial_obj = use_cache ? q_cache.partial_obj : Vector{Tθ}()
        if length(partial_obj) != length(batch_infos)
            resize!(partial_obj, length(batch_infos))
        end
        fill!(partial_obj, zero(Tθ))
        bad = Threads.Atomic{Bool}(false)
        # Each task owns cache slot `c`: `caches[Threads.threadid()]` is unsafe under
        # task migration (two tasks may share a slot and race on its buffers).
        _greedy_foreach(length(batch_infos), length(caches)) do bi, c
            bad[] && return
            get_n_b(batch_infos[bi]) == 0 && return
            iszero(_batch_weight(dm, get_inds(batch_infos[bi]))) && return
            info = batch_infos[bi]
            acc::Tθ, ok::Bool = _saem_Q_batch_acc(
                logf_fn, dm, info, θ, const_cache, caches[c], store, bi, h_start,
                active_len, anneal_sds, Tθ, tab
            )
            ok || (bad[] = true; return)
            partial_obj[bi] = _batch_weight(dm, get_inds(info)) * acc
        end
        bad[] && return Tθ(Inf)
        weighted_total = zero(Tθ)
        @inbounds for bi in eachindex(batch_infos)
            weighted_total += partial_obj[bi]
        end
        return const_total + weighted_total / weight_sum
    else
        ll_cache_local = ll_cache isa Vector ? ll_cache[1] : ll_cache
        weighted_total = zero(Tθ)
        for (bi, info) in enumerate(batch_infos)
            (get_n_b(info) == 0 || iszero(_batch_weight(dm, get_inds(info)))) && continue
            acc::Tθ, ok::Bool = _saem_Q_batch_acc(
                logf_fn, dm, info, θ, const_cache, ll_cache_local, store, bi, h_start,
                active_len, anneal_sds, Tθ, tab
            )
            ok || return Tθ(Inf)
            weighted_total += _batch_weight(dm, get_inds(info)) * acc
        end
        return const_total + weighted_total / weight_sum
    end
end

function _saem_Q(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        store::_SAEMSampleStore;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        q_cache::Union{Nothing, _SAEMQCache} = nothing,
        anneal_sds::NamedTuple = NamedTuple(), stab = nothing
    )
    return _saem_Q_core(
        _laplace_logf_batch, dm, batch_infos, θ, const_cache,
        ll_cache, store; serialization = serialization, q_cache = q_cache,
        anneal_sds = anneal_sds, stab = stab
    )
end

# Observation log-likelihood E[log p(y|η,θ)] averaged over the ring buffer.
# Used for progress display only — cheaper than recomputing Q (no RE prior term).
# With `chain_states` the pass also syncs the SaemixMH state of chain 1 to θ on `dm_s`, so
# the E-step at this θ starts without a pass of its own (#642).
function _saem_obsLL(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        b_current::AbstractVector;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        chain_states = nothing,
        dm_s::DataModel = chain_states === nothing ? dm : _sampling_dm(dm)
    )
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    θ_key = chain_states === nothing ? Float64[] :
        copyto!(Vector{Float64}(undef, length(θ_re)), θ_re)
    parts = zeros(Float64, length(batch_infos))
    _saem_foreach_batch(dm, ll_cache, length(batch_infos), serialization) do bi, cache
        info = batch_infos[bi]
        b = b_current[bi]
        st = chain_states === nothing ? nothing : chain_states[bi][1]
        st isa _SaemixMHState &&
            _saemixmh_sync_ll!(st, dm_s, info, θ_re, const_cache, cache, θ_key)
        acc = 0.0
        for (pos, i) in enumerate(get_inds(info))
            lli = if st isa _SaemixMHState
                _lik_weight(dm.likelihood_weights, i, st.indiv_ll[pos])
            else
                η_ind = _build_eta_ind(dm, i, info, b, const_cache, θ_re)
                _loglikelihood_individual(dm, i, θ_re, η_ind, cache)
            end
            isfinite(lli) || continue
            acc += _ind_weight(dm, i) * lli
        end
        parts[bi] = acc
    end
    total = 0.0
    for bi in eachindex(parts)
        total += parts[bi]
    end
    return total
end

# Evaluate Q from only the current iteration's samples (all chains in b_chains).
# Used when mstep_sa_on_params=true: O(N × n_chains) vs O(q_store_max × N) for _saem_Q.
# Shared core, parameterized like `_saem_Q_core` (Q vs Q2 density). Each chain is a
# separate E-step draw, so Q is the chain average of the log-densities.
# Chain loop of one batch for `_saem_Q_current_core`. A function barrier like
# `_saem_Q_batch_acc`: only here is `info` concrete, so `logf` is inferred, which Enzyme
# needs (an abstract `info` made the M-step fail with `EnzymeNoTypeError`, #527/#715).
function _saem_Q_current_batch(
        logf_fn::F, dm::DataModel, info::I, θ::ComponentArray,
        const_cache::REConstantsCache, cache::C, b_bi::B, n_chains::Int, wb, inv_nc,
        anneal_sds::NamedTuple, ::Type{T}, stab = nothing
    ) where {F, I, C, B, T}
    if get_n_b(info) == 0
        # Chain-independent contribution: evaluate once at full weight.
        logf = logf_fn(dm, info, θ, T[], const_cache, cache; anneal_sds = anneal_sds)
        isfinite(logf) || return (zero(T), false)
        return (convert(T, wb * logf), true)
    end
    acc = zero(T)
    tctx = stab === nothing ? nothing : _safe_theta_ctx(dm, info, θ, cache; tab = stab)
    for c in 1:n_chains
        logf = logf_fn(
            dm, info, θ, b_bi[c], const_cache, cache;
            anneal_sds = anneal_sds, tctx = tctx
        )
        isfinite(logf) || return (acc, false)
        acc += wb * (inv_nc * logf)
    end
    return (acc, true)
end

function _saem_Q_current_core(
        logf_fn::F, dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        b_chains::AbstractVector,
        n_chains::Int;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        anneal_sds::NamedTuple = NamedTuple(), stab = nothing
    ) where {F}
    Tθ = eltype(θ)
    inv_nc = one(Tθ) / n_chains
    if !(serialization isa SciMLBase.EnsembleThreads)
        # Plain loop, no closure or atomic: the form Enzyme differentiates. Summed in batch
        # order, so bitwise equal to the threaded branch below.
        cache = ll_cache isa Vector ? ll_cache[1] : ll_cache
        total = zero(Tθ)
        for bi in eachindex(batch_infos)
            info = batch_infos[bi]
            wb = _batch_weight(dm, get_inds(info))
            # zero weight (e.g. a batch outside a scaled MiniBatch subset): skip its stale draws
            iszero(wb) && continue
            part::Tθ, ok::Bool = _saem_Q_current_batch(
                logf_fn, dm, info, θ, const_cache, cache, b_chains[bi], n_chains, wb,
                inv_nc, anneal_sds, Tθ, stab
            )
            ok || return Tθ(Inf)
            total += part
        end
        return total
    end
    # Per-batch parts, summed in batch order below: the result does not depend on the
    # schedule and is bitwise the same under EnsembleSerial and EnsembleThreads.
    parts = Vector{Tθ}(undef, length(batch_infos))
    bad = Threads.Atomic{Bool}(false)
    _saem_foreach_batch(dm, ll_cache, length(batch_infos), serialization) do bi, cache
        bad[] && return
        info = batch_infos[bi]
        wb = _batch_weight(dm, get_inds(info))
        iszero(wb) && (parts[bi] = zero(Tθ); return)
        part::Tθ, ok::Bool = _saem_Q_current_batch(
            logf_fn, dm, info, θ, const_cache, cache, b_chains[bi], n_chains, wb,
            inv_nc, anneal_sds, Tθ
        )
        ok || (bad[] = true; return)
        parts[bi] = part
    end
    bad[] && return Tθ(Inf)
    total = zero(Tθ)
    @inbounds for bi in eachindex(parts)
        total += parts[bi]
    end
    return total
end

function _saem_Q_current(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        b_chains::AbstractVector,
        n_chains::Int;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        anneal_sds::NamedTuple = NamedTuple(), stab = nothing
    )
    return _saem_Q_current_core(
        _laplace_logf_batch, dm, batch_infos, θ,
        const_cache, ll_cache, b_chains, n_chains;
        serialization = serialization, anneal_sds = anneal_sds, stab = stab
    )
end

# Q2 counterpart to _saem_Q: evaluates only log p(η|θ_re), averaged over the ring buffer.
# Used for the Q2 M-step (parameters that appear only in RE distribution expressions).
function _saem_Q2(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        store::_SAEMSampleStore;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        anneal_sds::NamedTuple = NamedTuple(), stab = nothing
    )
    return _saem_Q_core(
        _re_logpdf_batch, dm, batch_infos, θ, const_cache,
        ll_cache, store; serialization = serialization, anneal_sds = anneal_sds, stab = stab
    )
end

# Q2 counterpart to _saem_Q_current: uses only the current iteration's samples.
# Used for the Q2 M-step when mstep_sa_on_params=true.
function _saem_Q2_current(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache,
        b_chains::AbstractVector,
        n_chains::Int;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        anneal_sds::NamedTuple = NamedTuple(), stab = nothing
    )
    return _saem_Q_current_core(
        _re_logpdf_batch, dm, batch_infos, θ,
        const_cache, ll_cache, b_chains, n_chains;
        serialization = serialization, anneal_sds = anneal_sds, stab = stab
    )
end

# Return indices (into batch_infos) from `updated` whose current RE samples give a
# non-finite log-likelihood at θ. A batch is bad if ANY chain's sample is non-finite,
# since Q_current averages over all chains. Used by the E-step retry mechanism.
function _saem_bad_batches(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        updated::AbstractVector{Int},
        θ::ComponentArray,
        b_chains::AbstractVector,
        n_chains::Int,
        const_cache::REConstantsCache,
        ll_cache;
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        anneal_sds::NamedTuple = NamedTuple(),
        chain_states = nothing
    )
    is_bad = zeros(Bool, length(updated))  # not a BitVector: tasks write neighbouring bits
    _saem_foreach_batch(dm, ll_cache, length(updated), serialization) do k, cache
        bi = updated[k]
        chains = b_chains[bi]
        (isempty(chains) || isempty(chains[1])) && return
        # A sampler state that already holds the finite log-density terms of its current
        # sample at this θ (SaemixMH) certifies the batch without re-solving the model.
        chain_states !== nothing &&
            all(c -> _saem_chain_state_finite(chain_states[bi][c]), 1:n_chains) && return
        for c in 1:n_chains
            logf = _laplace_logf_batch(
                dm, batch_infos[bi], θ, chains[c], const_cache, cache;
                anneal_sds = anneal_sds
            )
            if !isfinite(logf)
                is_bad[k] = true
                return
            end
        end
    end
    return Int[updated[k] for k in eachindex(updated) if is_bad[k]]
end

function _saem_collect_target_symbols!(out::Vector{Symbol}, target)
    if target isa Symbol
        push!(out, target)
    elseif target isa NamedTuple
        for v in values(target)
            _saem_collect_target_symbols!(out, v)
        end
    elseif target isa Tuple || target isa AbstractVector
        for v in target
            _saem_collect_target_symbols!(out, v)
        end
    end
    return out
end

# Free parameters left to the numeric M-step (closed-form targets removed).
function _saem_numeric_mstep_names(
        re_cov_params::NamedTuple, re_mean_params::NamedTuple, resid_var_param,
        hmm_emission_params::NamedTuple, has_custom_closed_form::Bool,
        base_free_names::Vector{Symbol}
    )
    cf_syms = Symbol[]
    for v in values(re_cov_params)
        _saem_collect_target_symbols!(cf_syms, v)
    end
    for v in values(re_mean_params)
        _saem_collect_target_symbols!(cf_syms, v)
    end
    _saem_collect_target_symbols!(cf_syms, resid_var_param)
    for col in keys(hmm_emission_params)
        info = getfield(hmm_emission_params, col)
        hasproperty(info, :target) &&
            _saem_collect_target_symbols!(cf_syms, getproperty(info, :target))
    end
    cf_set = Set(cf_syms)
    if has_custom_closed_form
        union!(cf_set, base_free_names)   # custom closed-form handles everything
    end
    return [n for n in base_free_names if !(n in cf_set)]
end

function _saem_log_closed_form_plan(
        requested_mode::Symbol,
        effective_mode::Symbol,
        elig,
        re_cov_params::NamedTuple,
        re_mean_params::NamedTuple,
        resid_var_param,
        hmm_emission_params::NamedTuple,
        has_custom_closed_form::Bool,
        base_free_names::Vector{Symbol},
        q2_base_free_names::Vector{Symbol},
        shared_excluded::Vector{Symbol} = Symbol[];
        label::String = "SAEM"
    )
    numeric_params = _saem_numeric_mstep_names(
        re_cov_params, re_mean_params, resid_var_param, hmm_emission_params,
        has_custom_closed_form, base_free_names
    )
    q2_set = Set(q2_base_free_names)
    q1_numeric = [n for n in numeric_params if n ∉ q2_set]
    q2_numeric = [n for n in numeric_params if n ∈ q2_set]
    if isempty(numeric_params)
        @info "$(label): all parameters handled by closed-form M-step."
    else
        groups = String[]
        !isempty(q1_numeric) && push!(groups, string(q1_numeric))
        !isempty(q2_numeric) && push!(groups, string(q2_numeric) * " (Q2-only)")
        msg = "$(label): numerically optimized parameters: $(join(groups, "  "))"
        excluded = [n for n in shared_excluded if n in numeric_params]
        isempty(excluded) ||
            (msg *= "; $(excluded) excluded from the closed-form M-step because they occur more than once in the model")
        @info msg
    end
    return nothing
end

function _saem_glm_supported(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        b_current::AbstractVector,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        ll_cache::_LLCache
    )
    model = get_model(dm)
    _has_recursion(ll_cache.helpers) && return false

    allowed = Union{Normal, Bernoulli, Poisson, Exponential}
    for (bi, info) in enumerate(batch_infos)
        b = b_current[bi]
        for i in get_inds(info)
            ind = get_individuals(dm)[i]
            obs_rows = get_obs_rows(get_row_groups(dm))[i]
            rowwise_re = _needs_rowwise_random_effects(dm, i; obs_only = true)
            for j in eachindex(obs_rows)
                v = _varying_at(
                    dm, ind, j, _get_col(get_df(dm), get_time_col(dm))[obs_rows]
                )
                η_ind = _build_eta_ind(dm, i, info, b, const_cache, θ)
                η_row = _row_random_effects_at(dm, i, j, η_ind, rowwise_re; obs_only = true)
                obs = calculate_formulas_obs(model, θ, η_row, get_const_cov(ind), v)
                for col in get_obs_cols(dm)
                    dist = getproperty(obs, col)
                    dist isa allowed || return false
                end
            end
        end
    end
    return true
end

function _saem_builtin_mean_updates(
        dm::DataModel,
        batch_infos::Vector{REBatchInfo},
        b_current::AbstractVector,
        θu_curr::ComponentArray,
        const_cache::REConstantsCache,
        mean_params::Vector{Symbol},
        ll_cache::_LLCache,
        sample_store::_SAEMSampleStore,
        transform,
        inv_transform;
        optimizer = OptimizationOptimJL.LBFGS(linesearch = LineSearches.BackTracking(maxstep = 1.0)),
        adtype = Optimization.AutoForwardDiff(),
        optim_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        anneal_sds::NamedTuple = NamedTuple(),
        user_lb = nothing,
        user_ub = nothing,
        sa_step = nothing,
        prior_support::Bool = false
    )
    isempty(mean_params) && return NamedTuple()
    if get_de(get_model(dm)) === nothing
        _saem_glm_supported(dm, batch_infos, b_current, θu_curr, const_cache, ll_cache) ||
            return NamedTuple()
    end
    sample_store.len == 0 && return NamedTuple()

    θt_curr = transform(θu_curr)
    mean_names = [n for n in mean_params if hasproperty(θt_curr, n)]
    isempty(mean_names) && return NamedTuple()

    θt_mean = ComponentArray(
        NamedTuple{Tuple(mean_names)}(
            Tuple(
                getproperty(θt_curr, n)
                    for n in mean_names
            )
        )
    )
    axs_mean = getaxes(θt_mean)
    T0 = eltype(θu_curr)
    q_cache = _init_saem_q_cache(T0, length(batch_infos), serialization)

    function obj_only(θt_vec, p)
        θt_mean_ca = θt_vec isa ComponentArray ? θt_vec : ComponentArray(θt_vec, axs_mean)
        Tloc = eltype(θt_mean_ca)
        θt_full = ComponentArray(Tloc.(θt_curr), getaxes(θt_curr))
        for name in mean_names
            setproperty!(θt_full, name, getproperty(θt_mean_ca, name))
        end
        θu = inv_transform(θt_full)
        Q = _saem_Q(
            dm, batch_infos, θu, const_cache, ll_cache, sample_store;
            serialization = serialization, q_cache = q_cache, anneal_sds = anneal_sds
        )
        !isfinite(Q) && return Inf
        obj = -Q + _penalty_value(θu, penalty)
        extra_objective === nothing || (obj += extra_objective(θu))
        !isfinite(obj) && return Inf
        return obj
    end

    optf = OptimizationFunction(obj_only, adtype; hess_prototype = _hess_prototype(optimizer))
    lb, ub, use_bounds, θ0_init = _resolve_optim_bounds(
        get_fixed(get_model(dm)), mean_names, collect(θt_mean), optimizer,
        user_lb, user_ub, NamedTuple(); allow_bbo = false, method_label = "SAEM", prior_support
    )
    prob = use_bounds ? OptimizationProblem(optf, collect(θ0_init); lb = lb, ub = ub) :
        OptimizationProblem(optf, collect(θ0_init))
    sol = Optimization.solve(prob, optimizer; optim_kwargs...)
    θt_mean_hat = sol.u isa ComponentArray ? sol.u : ComponentArray(sol.u, axs_mean)

    θt_full_hat = deepcopy(θt_curr)
    for name in mean_names
        v = getproperty(θt_mean_hat, name)
        # SA step on the parameters (`mstep_sa_on_params`), as in the numeric M-step
        sa_step === nothing || (v = getproperty(θt_curr, name) .+ sa_step .* (v .- getproperty(θt_curr, name)))
        setproperty!(θt_full_hat, name, v)
    end
    θu_hat = inv_transform(θt_full_hat)
    return NamedTuple{Tuple(mean_names)}(Tuple(getproperty(θu_hat, n) for n in mean_names))
end

# Resolve the builtin closed-form M-step routing exactly as the SAEM fit does: which
# parameters get closed-form updates (RE covariances/means, residual σ, HMM emission),
# the eligibility report, and the RE family map. Shared by `_fit_model(::SAEM)` and the
# dev_api SAEM primitives so their routing is bit-identical. `extra_objective !== nothing`
# disables the closed-form path (the M-step is no longer separable), matching the fit.
@once function _saem_resolve_closed_form_config(
        dm::DataModel, saem::SAEMOptions, extra_objective = nothing;
        label::String = "SAEM", penalty::NamedTuple = NamedTuple(),
        constants::NamedTuple = NamedTuple(), prior_names = Symbol[]
    )
    _saem_check_param_maps(dm, saem, label)
    fixed_names = get_names(get_fixed(get_model(dm)))
    builtin_stats_mode = _saem_normalize_builtin_stats_mode(saem.builtin_stats)
    resid_var_param = saem.resid_var_param
    re_cov_params = saem.re_cov_params
    re_mean_params = saem.re_mean_params
    re_mean_offsets = NamedTuple()
    hmm_emission_params = NamedTuple()
    shared_excluded = Symbol[]
    if builtin_stats_mode == :auto
        shared_excluded = sort!(collect(_saem_shared_closed_form_targets(dm, fixed_names)))
        manual_has_re = !isempty(keys(re_cov_params)) || !isempty(keys(re_mean_params))
        manual_has_resid = !(
            resid_var_param == :σ || (
                resid_var_param isa NamedTuple &&
                    isempty(keys(resid_var_param))
            )
        )
        auto_cfg = _saem_autodetect_gaussian_re(dm, fixed_names)
        if auto_cfg === nothing
            builtin_stats_mode = (manual_has_re || manual_has_resid) ? :closed_form : :none
        else
            builtin_stats_mode = :closed_form
            re_cov_params = isempty(keys(re_cov_params)) ? auto_cfg.re_cov_params :
                merge(auto_cfg.re_cov_params, re_cov_params)
            re_mean_params = isempty(keys(re_mean_params)) ? auto_cfg.re_mean_params :
                merge(auto_cfg.re_mean_params, re_mean_params)
            # An offset belongs to the mean target it was parsed with, so keep the flag only
            # where the effective target is still the autodetected one.
            offset_pairs = Pair{Symbol, Bool}[]
            for re in keys(auto_cfg.re_mean_offsets)
                if !haskey(auto_cfg.re_mean_params, re)
                    push!(offset_pairs, re => true)   # known mean, no target to override
                elseif haskey(re_mean_params, re) &&
                        getfield(re_mean_params, re) ===
                        getfield(auto_cfg.re_mean_params, re)
                    push!(offset_pairs, re => true)
                end
            end
            re_mean_offsets = NamedTuple(offset_pairs)
            hmm_emission_params = auto_cfg.hmm_emission_params
            if resid_var_param isa NamedTuple
                if isempty(keys(resid_var_param))
                    resid_var_param = auto_cfg.resid_var_param
                elseif auto_cfg.resid_var_param isa NamedTuple
                    resid_var_param = merge(auto_cfg.resid_var_param, resid_var_param)
                end
            elseif resid_var_param == :σ
                resid_var_param = auto_cfg.resid_var_param
            end
        end
    end
    if isempty(keys(hmm_emission_params))
        hmm_emission_params = _saem_autodetect_hmm_emission_params(dm, Set(fixed_names))
    end
    if builtin_stats_mode == :closed_form
        family_map = _saem_re_family_map(dm)
        dists = get_re_dist_exprs(get_random(get_model(dm)))
        drop(nt, re) = Base.structdiff(nt, NamedTuple{(re,)}((nothing,)))
        mean_of(re) = _saem_parse_re_gaussian_mapping(getproperty(dists, re), Set(fixed_names)).mean
        for (opt, map) in (("re_cov_params", saem.re_cov_params), ("re_mean_params", saem.re_mean_params)), (re, target) in Base.pairs(map)
            location = opt == "re_mean_params"
            family = get(family_map, re, :unknown)
            # a detected `β + offset`: the offset is subtracted before the update
            holds = location && haskey(re_mean_offsets, re) && mean_of(re) === target ||
                _saem_target_matches_update(dm, re, target, family; location = location, constants = constants)
            elsewhere = holds && !isempty(_saem_re_target_used_elsewhere(get_model(dm), target, re))
            holds && !elsewhere && continue
            matrix = target isa Symbol && getproperty(get_θ0_untransformed(get_fixed(get_model(dm))), target) isa AbstractMatrix
            why = elsewhere ? "occurs more than once in the model, and the closed-form update would use one place only" :
                "does not hold the $(_saem_update_writes(family, location, matrix)) of $(re)'s distribution ($(getproperty(dists, re))) and nothing else$(location ? ", with one spread for all levels" : ""), as the closed-form update assumes"
            @warn "$(label): $(opt).$(re) = $(repr(target)) $(why). It is estimated by the numeric M-step."
            location && (re_mean_params = drop(re_mean_params, re))
            # the covariance is then centered on each level's prior mean if that is known or shared
            location && (elsewhere || haskey(re_mean_offsets, re)) || (re_cov_params = drop(re_cov_params, re))
        end
    end
    if builtin_stats_mode == :closed_form && _saem_sound_outcome_targets(dm, fixed_names) != resid_var_param
        rv = resid_var_param
        resid_var_param, bad = _saem_check_outcome_targets(dm, rv; constants)
        isempty(bad) ||
            @warn "$(label): resid_var_param = $(repr(rv)) does not hold what the closed-form update would write for $(join(bad, ", ")) (the standard deviation of a Normal or log-normal outcome, else the parameter of its distribution), or is also used elsewhere. It is estimated by the numeric M-step."
    end
    # The covariance update needs the draws centered on the model's mean. The mean of the draws
    # is only right for a common free mean; else each level's own prior mean is subtracted (#621).
    if builtin_stats_mode == :closed_form
        dists = get_re_dist_exprs(get_random(get_model(dm)))
        shared = _saem_shared_closed_form_targets(dm, fixed_names)
        for re in keys(re_cov_params)
            (haskey(re_mean_params, re) || haskey(re_mean_offsets, re)) && continue
            get(family_map, re, :unsupported) in (:exponential, :unsupported) && continue
            m = _saem_parse_re_gaussian_mapping(getproperty(dists, re), Set(fixed_names))
            free_common = m !== nothing && m.mean !== nothing && !m.mean_offset && !_saem_target_is_bounded(dm, m.mean) &&
                !_saem_target_is_shared(m.mean, union(shared, keys(constants), keys(penalty), prior_names))
            free_common || (re_mean_offsets = merge(re_mean_offsets, NamedTuple{(re,)}((true,))))
        end
    end
    # Pinned eigenvalues, different eigenvalue bounds within a block, and constrained SDs have no closed form.
    re_cov_params = NamedTuple(re => t for (re, t) in Base.pairs(re_cov_params) if _em_lie_closed_form(get_fixed(get_model(dm)), t))
    # A closed-form update ignores the penalty, so penalized names stay numeric (#421). An RE
    # loses both its mean and covariance update: the covariance is centered on the mean.
    # SAEMMAP/MCEMMAP treat the names with a prior the same way.
    if !isempty(keys(penalty)) || !isempty(prior_names)
        pen = union(Set(keys(penalty)), prior_names)
        hit(nt, re) = haskey(nt, re) && _saem_target_is_shared(getfield(nt, re), pen)
        drop_re = [re for re in union(keys(re_cov_params), keys(re_mean_params)) if hit(re_cov_params, re) || hit(re_mean_params, re)]
        keep_re(nt) = NamedTuple([k => v for (k, v) in Base.pairs(nt) if !(k in drop_re)])
        re_cov_params = keep_re(re_cov_params)
        re_mean_params = keep_re(re_mean_params)
        re_mean_offsets = keep_re(re_mean_offsets)
        resid_var_param = _saem_drop_shared_resid_targets(resid_var_param, pen)
        hmm_emission_params = NamedTuple(
            [
                k => v for (k, v) in Base.pairs(hmm_emission_params)
                    if !(hasproperty(v, :target) && _saem_target_is_shared(v.target, pen))
            ]
        )
    end
    # A mean fixed by `constants` is known: center the covariance on it, not on the draws.
    # If only part of a vector mean is fixed, or can be held by a declared bound, the free part
    # depends on Ω, so the RE's mean and covariance both move to the numeric M-step.
    if !isempty(keys(re_mean_params))
        consts = Set(keys(constants))
        family_map = _saem_re_family_map(dm)
        mean_pairs = Pair{Symbol, Any}[]
        offset_pairs = Pair{Symbol, Bool}[k => v for (k, v) in Base.pairs(re_mean_offsets)]
        drop_cov = Symbol[]
        for (re, target) in Base.pairs(re_mean_params)
            syms = _saem_collect_target_symbols!(Symbol[], target)
            if !any(in(consts), syms) && !_saem_mean_partly_bounded(dm, target, get(re_cov_params, re, nothing))
                push!(mean_pairs, re => target)
            elseif all(in(consts), syms) && hasproperty(family_map, re) &&
                    getproperty(family_map, re) in
                    (:normal, :lognormal, :mvnormal, :mvlognormal, :mvlogitnormal)
                filter!(p -> first(p) !== re, offset_pairs)
                push!(offset_pairs, re => true)
            else
                filter!(p -> first(p) !== re, offset_pairs)
                push!(drop_cov, re)
            end
        end
        re_mean_params = NamedTuple(mean_pairs)
        re_mean_offsets = NamedTuple(offset_pairs)
        re_cov_params = NamedTuple([k => v for (k, v) in Base.pairs(re_cov_params) if !(k in drop_cov)])
    end
    resid_var_param = _saem_drop_prop_targets(
        dm, resid_var_param, re_cov_params, re_mean_params, hmm_emission_params, constants
    )
    # rate coordinates are updated jointly: with one of them constant the generator stays numeric
    hmm_emission_params = NamedTuple(
        k => v for (k, v) in Base.pairs(hmm_emission_params) if
            !(v.family === :lograte && any(s -> haskey(constants, s), v.target))
    )
    builtin_cf_elig = _saem_builtin_closed_form_eligibility(
        dm, re_cov_params, re_mean_params,
        resid_var_param, hmm_emission_params
    )
    if builtin_stats_mode == :closed_form
        resid_var_param = _saem_prune_hmm_outcome_targets(
            dm, resid_var_param, builtin_cf_elig.hmm_outcomes
        )
        builtin_cf_elig = _saem_builtin_closed_form_eligibility(
            dm, re_cov_params, re_mean_params,
            resid_var_param, hmm_emission_params
        )
        if !isempty(builtin_cf_elig.outcome_targets_hmm)
            @info "$(label) builtin_stats ignores HMM outcome targets; applying closed-form updates to eligible non-HMM/re blocks only." hmm_outcomes = builtin_cf_elig.outcome_targets_hmm
        end
        if !builtin_cf_elig.has_any_closed_form_block
            @info "$(label) builtin_stats has no eligible closed-form blocks; falling back to numeric M-step."
            builtin_stats_mode = :none
        end
    end
    # `extra_objective` couples β and D through the ODE ensemble moments, so the M-step
    # objective is no longer separable and the closed-form covariance/Q2 split is no longer
    # exact. Disable the builtin closed-form updates so ω/σ are optimized numerically in the
    # single joint Q1 M-step (which already adds `extra_objective`).
    if extra_objective !== nothing
        if builtin_stats_mode != :none
            @info "$(label): extra_objective present — disabling closed-form M-step; all free parameters (means, σ, ω) optimized numerically in the joint M-step."
            builtin_stats_mode = :none
        end
        re_cov_params = NamedTuple()
        re_mean_params = NamedTuple()
        re_mean_offsets = NamedTuple()
        resid_var_param = NamedTuple()
        hmm_emission_params = NamedTuple()
        # Report what is applied: no closed-form targets.
        builtin_cf_elig = _saem_builtin_closed_form_eligibility(
            dm, re_cov_params, re_mean_params, resid_var_param, hmm_emission_params
        )
    end
    re_family_map = _saem_re_family_map(dm)
    return (
        builtin_stats_mode = builtin_stats_mode,
        re_cov_params = re_cov_params,
        re_mean_params = re_mean_params,
        re_mean_offsets = re_mean_offsets,
        resid_var_param = resid_var_param,
        hmm_emission_params = hmm_emission_params,
        builtin_cf_elig = builtin_cf_elig,
        re_family_map = re_family_map,
        shared_excluded = shared_excluded,
    )
end

# ---------------------------------------------------------------------------
# Normal and log-normal mixtures of random effects
#
# With the component label as hidden variable, count, sum and sum of squares per component are
# sufficient. The labels are not drawn: each draw enters with its component probabilities at the
# current θ. The M-step maximizes a function of these 3K numbers only, so that every
# parameterization of weights, means and SDs is covered (shared SDs, 1 - p, stick breaking).
# ---------------------------------------------------------------------------
struct _SAEMMixture
    re::Symbol
    ri::Int
    names::Vector{Symbol}         # free parameters that occur in this distribution only
    islog::Bool
    stat::Vector{Float64}         # per level: share, sum, sum of squares of every component
    seen::Base.RefValue{Bool}
end

function _saem_mixture_init(dm::DataModel, θ, q2_names)
    out = _SAEMMixture[]
    isempty(q2_names) && return out
    model = get_model(dm)
    syms = get_re_syms(get_random(model))
    d0 = _saem_mixture_dists(dm, θ)
    fixed = get_names(get_fixed(model))
    for (ri, re) in enumerate(get_re_names(get_laplace_cache(get_re_group_info(dm))))
        d = getproperty(d0, re)
        d isa Distributions.UnivariateMixture || continue
        cs = Distributions.components(d)
        islog = all(c -> c isa LogNormal, cs)
        (islog || all(c -> c isa Normal, cs)) && all(in(fixed), getfield(syms, re)) || continue
        names = [s for s in getfield(syms, re) if s in q2_names && count(v -> s in v, values(syms)) == 1]
        isempty(names) || push!(out, _SAEMMixture(re, ri, names, islog, zeros(3 * length(cs)), Ref(false)))
    end
    return out
end

# Parameters that a closed-form update may set: the prior, a penalty and bounds of the user need the numeric M-step.
function _saem_mixture_names(dm::DataModel, free_names, prior_names, penalty, extra_objective, method, refinements)
    :mixtures in refinements && extra_objective === nothing && method.lb === nothing && method.ub === nothing || return Symbol[]
    return filter(n -> !(n in prior_names) && !haskey(penalty, n), _partition_q1_q2_names(get_model(dm), free_names).q2)
end

# shortcut: no covariates in the distribution; with them the statistics are needed per covariate value
function _saem_mixture_dists(dm::DataModel, θ)
    model = get_model(dm)
    builder = create_random_effect_distribution(get_random(model))
    θ_re = _symmetrize_psd_params(θ, get_fixed(model))
    return builder(θ_re, get_const_cov(first(get_individuals(dm))), get_model_funs(model), get_helper_funs(model))
end

# Expected complete-data log-density per level as a function of the statistics
function _saem_mixture_Q(d, s)
    K = Distributions.ncomponents(d)
    q = zero(promote_type(eltype(Distributions.probs(d)), typeof(Distributions.params(Distributions.component(d, 1))[1])))
    for k in 1:K
        μ, σ = Distributions.params(Distributions.component(d, k))
        s[k] > 0 || continue
        q += s[k] * (log(Distributions.probs(d)[k]) - log(σ)) - (s[2K + k] - 2 * μ * s[K + k] + s[k] * μ^2) / (2 * σ^2)
    end
    return q
end

function _saem_mixture_update!(m::_SAEMMixture, dm::DataModel, batch_infos, b_chains, nc::Int, θu, γ, transform, inv_transform)
    d = getproperty(_saem_mixture_dists(dm, θu), m.re)
    K = Distributions.ncomponents(d)
    lw = log.(Distributions.probs(d))
    ps = map(Distributions.params, Distributions.components(d))
    new, wsum, n = zeros(3K), 0.0, 0
    τ = zeros(K)
    for (bi, info) in enumerate(batch_infos), c in 1:nc
        wb = _batch_weight(dm, get_inds(info))
        iszero(wb) && continue
        rei = get_re_info(info)[m.ri]
        for lvl in get_levels(get_re_map(rei))
            v = _re_value_from_b(rei, lvl, b_chains[bi][c])
            v === nothing && continue
            x = m.islog ? log(only(v)) : Float64(only(v))
            isfinite(x) || continue
            for k in 1:K
                τ[k] = lw[k] - log(ps[k][2]) - abs2((x - ps[k][1]) / ps[k][2]) / 2
            end
            τ .= exp.(τ .- maximum(τ))
            τ ./= sum(τ)
            for k in 1:K
                new[k] += wb * τ[k]
                new[K + k] += wb * τ[k] * x
                new[2K + k] += wb * τ[k] * x^2
            end
            wsum += wb
            n += 1
        end
    end
    n == 0 && return NamedTuple()
    new ./= wsum
    g = min(γ, _saem_re_stats_gamma_cap(n))
    m.stat .= m.seen[] ? m.stat .+ g .* (new .- m.stat) : new
    m.seen[] = true
    return _saem_mixture_mstep(m, m.stat, dm, θu, transform, inv_transform)
end

# Weights, means and SDs of the mixture (in the parameters of the model) that maximize Q at the statistics within the
# declared bounds. A coordinate that leaves its bounds is held there and the others are maximized again: an SD belongs
# to the mean that is kept. A held coordinate is set free again when Q rises from its bound into the box. Empty when
# Newton fails or when Q ends below its value at θu; the numeric M-step with bounds then does the update.
function _saem_mixture_mstep(m::_SAEMMixture, stat, dm::DataModel, θu, transform, inv_transform)
    θt = transform(θu)
    axs = getaxes(θt)
    x = Float64.(collect(θt))
    lower, upper = map(collect, get_bounds_transformed(get_fixed(get_model(dm))))
    all_ix = reduce(vcat, [collect(ComponentArrays.label2index(θt, String(s))) for s in m.names])
    x0 = clamp.(x[all_ix], lower[all_ix], upper[all_ix])
    ix = copy(all_ix)     # the free coordinates
    function value(z, jx)
        xz = Vector{eltype(z)}(x)
        xz[jx] .= z
        q = _saem_mixture_Q(getproperty(_saem_mixture_dists(dm, inv_transform(ComponentArray(xz, axs))), m.re), stat)
        return isfinite(q) ? -q : oftype(q, Inf)
    end
    f(z) = value(z, ix)
    Optim = OptimizationOptimJL.Optim
    done = bounded = false
    for _ in 1:(10 * length(all_ix))
        if !isempty(ix)
            z = try
                Optim.minimizer(
                    Optim.optimize(
                        f, (G, z) -> ForwardDiff.gradient!(G, f, z), (H, z) -> ForwardDiff.hessian!(H, f, z), x[ix],
                        Optim.Newton(linesearch = LineSearches.BackTracking()), Optim.Options(iterations = 30, g_abstol = 1.0e-9)
                    )
                )
            catch err
                err isa InterruptException && rethrow()
                return NamedTuple()
            end
            all(isfinite, z) || return NamedTuple()
            x[ix] .= z
            out = filter(i -> !(lower[i] <= x[i] <= upper[i]), ix)
            x[out] .= clamp.(x[out], lower[out], upper[out])
            setdiff!(ix, out)
            isempty(out) || (bounded = true; continue)
        end
        held = setdiff(all_ix, ix)
        done = isempty(held)
        done && break
        g = ForwardDiff.gradient(z -> value(z, held), x[held])
        rise, k = findmax([x[i] == lower[i] ? -gi : gi for (i, gi) in zip(held, g)])     # of Q into the box
        done = rise <= 1.0e-8
        done && break
        push!(ix, held[k])
    end
    done && (!bounded || value(x[all_ix], all_ix) <= value(x0, all_ix) + 1.0e-9) || return NamedTuple()
    θn = inv_transform(ComponentArray(x, axs))
    return NamedTuple{Tuple(m.names)}(Tuple(getproperty(θn, s) for s in m.names))
end

# E-step on a table of draws `x` with log-weights `a` per level: the mean statistics of the components (`h2` is added
# to every second moment) and the log-likelihood.
function _saem_mixture_table!(stat, x, a, w::Vector{Float64}, μ::Vector{Float64}, σ::Vector{Float64}, h2)
    K, n, ll = length(w), length(x), 0.0
    stat .= 0
    for (xi, ai) in zip(x, a)
        L = [ai[r] + log(w[k]) - log(σ[k]) - abs2((xi[r] - μ[k]) / σ[k]) / 2 for r in eachindex(xi), k in 1:K]
        top = maximum(L)
        L .= exp.(L .- top)
        ll += top + log(sum(L))
        L ./= sum(L) * n
        for k in 1:K, r in eachindex(xi)
            p = L[r, k]
            stat[k] += p
            stat[K + k] += p * xi[r]
            stat[2K + k] += p * (xi[r]^2 + h2)
        end
    end
    return ll
end

# Start of the mixtures. The first draws follow the components of the start, so that EM often keeps a poor split. The
# split is therefore found first: a Laplace fit with equal components and weights (by symmetry it stays one normal
# distribution, for which Laplace is accurate), draws at its modes, and EM on the table of their likelihoods from the
# given components and from 10 random splits.
# shortcut: with several levels in one batch every level takes the weights of its batch; the likelihood per level is needed for more
function _saem_mixture_start(
        dm::DataModel, θ0, mix::Vector{_SAEMMixture}, re_0, constants_re, rng;
        constants, penalty, ode_args, ode_kwargs, serialization, schedule = :all
    )
    # with `re_0` the fit goes on from an earlier one; mini-batches are for data too large for a Laplace fit
    (isempty(mix) || re_0 !== nothing || schedule !== :all) && return θ0
    θ0 = copy(θ0)
    _apply_constants!(θ0, constants)
    fe = get_fixed(get_model(dm))
    maps = (get_transform(fe), get_inverse_transform(fe))
    dist(m, θ) = getproperty(_saem_mixture_dists(dm, θ), m.re)
    comps(m, θ) = (d = dist(m, θ); (Distributions.probs(d), map(Distributions.params, Distributions.components(d))))
    with(θ, new) = (θ = copy(θ); foreach(s -> setproperty!(θ, s, getfield(new, s)), keys(new)); θ)
    # one normal distribution with the mean and variance of the mixture at θ
    function merged(m, θ1, θ)
        w, ps = comps(m, θ)
        μ = sum(w .* first.(ps))
        v = sum(w .* (last.(ps) .^ 2 .+ abs2.(first.(ps) .- μ)))
        return with(θ1, _saem_mixture_mstep(m, repeat([1, μ, v + μ^2]; inner = length(w)) ./ length(w), dm, θ1, maps...))
    end
    equal(m, θ) = (ps = comps(m, θ)[2]; all(q -> all(isapprox.(q, first(ps); rtol = 1.0e-4, atol = 1.0e-8)), ps))
    θ1 = θ0
    for m in mix
        θ1 = merged(m, θ1, θ0)
    end
    θs, single = θ1, filter(m -> equal(m, θ1), mix)
    fit = try
        _fit_model(
            dm, Laplace(); theta_0_untransformed = θ1, constants, constants_re, penalty, ode_args, ode_kwargs,
            serialization, rng, store_data_model = false
        )
    catch err
        err isa InterruptException && rethrow()
        return θ0
    end
    θ1 = get_params(fit; scale = :untransformed)
    # with bounds the optimizer does not keep the symmetry, and the components can part, also with an SD of almost 0
    for m in single
        equal(m, θ1) || (θ1 = merged(m, with(θ1, NamedTuple(s => getproperty(θs, s) for s in m.names)), θ1))
    end
    draws = sample_random_effect_draws(dm, θ1; n_samples = 200, constants_re, ode_args, ode_kwargs, serialization, rng)
    _, infos, _ = _build_re_batch_infos(dm, _normalize_constants_re(dm, constants_re))
    θn = θ1
    for m in mix
        x, a = Vector{Float64}[], Vector{Float64}[]      # per level: draws, log-likelihood minus log-density of the draw
        centre = Float64[]                               # posterior means
        d1 = dist(m, θ1)
        for (info, s) in zip(infos, draws), lvl in get_levels(get_re_map(get_re_info(info)[m.ri]))
            isempty(s.log_weights) && continue
            v = [_re_value_from_b(get_re_info(info)[m.ri], lvl, b) for b in eachcol(s.draws)]
            any(isnothing, v) && continue
            z = Float64.(only.(v))
            push!(x, m.islog ? log.(z) : z)
            push!(a, s.log_weights .- logpdf.(d1, z) .- (m.islog ? last(x) : 0.0))
            p = exp.(s.log_weights .- maximum(s.log_weights))
            push!(centre, dot(p, last(x)) / sum(p))
        end
        isempty(x) && continue
        K, n = length(m.stat) ÷ 3, length(x)
        order = sortperm(first.(comps(m, θ0)[2]))        # component k keeps its place among the means of the start
        w, ps = comps(m, θ1)
        h2 = 0.01 * sum(w .* last.(ps) .^ 2)             # added to every variance: a component must not shrink onto one draw
        best, ll_best = θ1, -Inf
        for split in 0:10
            stat = zeros(3K)
            if split > 0
                c = sort!(centre[randperm(rng, n)[1:min(K, n)]])
                for z in centre
                    k = order[argmin(abs.(c .- z))]
                    stat[[k, K + k, 2K + k]] .+= (1, z, z^2 + 25 * h2) ./ n
                end
            end
            θ = split == 0 ? with(θ1, NamedTuple(s => getproperty(θ0, s) for s in m.names)) :
                with(θ1, _saem_mixture_mstep(m, stat, dm, θ1, maps...))
            ll = -Inf
            for _ in 1:200
                w, ps = comps(m, θ)
                now = _saem_mixture_table!(stat, x, a, Float64.(w), Float64.(first.(ps)), Float64.(last.(ps)), h2)
                θ = with(θ, _saem_mixture_mstep(m, stat, dm, θ, maps...))
                now - ll < 1.0e-6 * n && break
                ll = now
            end
            isfinite(ll) && ll > ll_best && ((best, ll_best) = (θ, ll))
        end
        θn = with(θn, NamedTuple(s => getproperty(best, s) for s in m.names))
    end
    return θn
end

@light function _fit_model(
        dm::DataModel, method::_SAEMLike, args...;
        constants::NamedTuple = NamedTuple(),
        constants_re::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        re_0 = nothing,
        store_eb_modes::Bool = true,
        store_data_model::Bool = true,
        _float32_twin = nothing
    )
    fit_kwargs = (
        constants = constants,
        constants_re = constants_re,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_eb_modes = store_eb_modes,
        store_data_model = store_data_model,
        extra_objective = extra_objective,
    )
    get_likelihood_weights(dm) === nothing ||
        (method.saem.suffstats === nothing && method.saem.q_from_stats === nothing && method.saem.mstep_closed_form === nothing) ||
        throw(ArgumentError("SAEM: user `suffstats`/`q_from_stats`/`mstep_closed_form` cannot be combined with `likelihood_weights`; use the built-in statistics (`builtin_stats`), which apply them."))
    method isa SAEMMAP && !(method.saem.suffstats === nothing && method.saem.q_from_stats === nothing && method.saem.mstep_closed_form === nothing) &&
        throw(ArgumentError("SAEMMAP: user `suffstats`/`q_from_stats`/`mstep_closed_form` would bypass the prior; use the built-in M-step."))
    # the E-step draws from the unweighted conditional posterior (weights act on the M-step)
    dm_s = _sampling_dm(dm)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) &&
        error("SAEM requires random effects. Use MLE/MAP for fixed-effects models.")
    fe = get_fixed(get_model(dm))
    priors = get_priors(fe)
    if method isa SAEM && any(!(getfield(priors, k) isa Priorless) for k in keys(priors))
        @info "SAEM ignores fixed-effect priors. Use MAP/MCMC for prior-aware inference."
    end
    # SAEMMAP: the log-prior joins every M-step objective value (`fit_extra`); structural choices
    # (closed-form routing, Q2 split, centering) keep following the user's `extra_objective`
    prior_term = method isa SAEMMAP ? _em_map_term("SAEMMAP", fe, constants) : nothing
    fit_extra = prior_term === nothing ? extra_objective : _combine_add_terms(prior_term, extra_objective)
    prior_names = prior_term === nothing ? Symbol[] : _em_prior_names(fe, constants)

    fixed_names = get_names(fe)
    isempty(fixed_names) && error("SAEM requires at least one fixed effect.")
    fixed_set = Set(fixed_names)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name).")
    end
    all(name in keys(constants) for name in fixed_names) &&
        error("SAEM requires at least one free fixed effect. Remove constants or specify a fixed effect or random effect.")

    base_free_names = [n for n in fixed_names if !(n in keys(constants))]
    louis_names = copy(base_free_names)   # base_free_names shrinks per iteration
    θ0_u = get_θ0_untransformed(fe)
    if theta_0_untransformed !== nothing
        for n in fixed_names
            hasproperty(theta_0_untransformed, n) ||
                error("theta_0_untransformed is missing parameter $(n).")
        end
        # a covariance computed as D * R * D can differ from its transpose in the last digit
        θ0_u = _symmetrize_psd_params(theta_0_untransformed, fe)
    end
    refinements = method.saem.refinements
    mix_st = _saem_mixture_init(
        dm, θ0_u, _saem_mixture_names(dm, base_free_names, prior_names, penalty, extra_objective, method, refinements)
    )
    :mixture_start in refinements && (
        θ0_u = _saem_mixture_start(
            dm, θ0_u, mix_st, re_0, constants_re, rng;
            constants, penalty, ode_args, ode_kwargs, serialization, schedule = method.saem.update_schedule
        )
    )
    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ0_t = transform(θ0_u)
    θ_const_u = deepcopy(θ0_u)
    _apply_constants!(θ_const_u, constants)
    θ_const_t = transform(θ_const_u)

    fixed_maps = _normalize_constants_re(dm, constants_re)
    const_cache = _build_constants_cache(dm, fixed_maps)
    pairing, batch_infos, _ = _build_re_batch_infos(dm, fixed_maps)
    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true, _twin = _float32_twin
    )
    if re_0 === nothing
        # probe θ0_u: that is the point the pre-loop seed below evaluates
        θ0_r = _em_repair_start(
            dm_s, batch_infos, θ0_u, const_cache,
            ll_cache isa Vector ? ll_cache[1] : ll_cache, rng, re_names, "SAEM"
        )
        if θ0_r !== θ0_u
            θ0_u = θ0_r
            θ0_t = transform(θ0_u)
            θ_const_u = deepcopy(θ0_u)
            _apply_constants!(θ_const_u, constants)
            θ_const_t = transform(θ_const_u)
        end
    end

    _cf_cfg = _saem_resolve_closed_form_config(
        dm, method.saem, extra_objective; label = method isa SAEMMAP ? "SAEMMAP" : "SAEM", penalty = penalty,
        constants = constants, prior_names = prior_names
    )
    builtin_stats_mode = _cf_cfg.builtin_stats_mode
    re_cov_params = _cf_cfg.re_cov_params
    re_mean_params = _cf_cfg.re_mean_params
    re_mean_offsets = _cf_cfg.re_mean_offsets
    resid_var_param = _cf_cfg.resid_var_param
    hmm_emission_params = _cf_cfg.hmm_emission_params
    builtin_cf_elig = _cf_cfg.builtin_cf_elig
    has_custom_closed_form = method.saem.suffstats !== nothing &&
        method.saem.mstep_closed_form !== nothing
    # Detect Q2-only free parameters (appear only in RE distributions, never in obs-side blocks).
    # These are optimized in a cheap separate M-step that skips ODE evaluation entirely.
    q2_base_free_names = if extra_objective === nothing
        let p = _partition_q1_q2_names(get_model(dm), base_free_names)
            p.q2
        end
    else
        # With extra_objective the objective is non-separable in (β,σ) vs D, so route the
        # whole Q2 set into the joint Q1 M-step (exact joint maximizer of Q + extra).
        Symbol[]
    end
    _saem_log_closed_form_plan(
        method.saem.builtin_stats, builtin_stats_mode, builtin_cf_elig,
        re_cov_params, re_mean_params, resid_var_param, hmm_emission_params,
        has_custom_closed_form, base_free_names, q2_base_free_names,
        _cf_cfg.shared_excluded
    )
    let obs_targets = _saem_outcome_targets(get_obs_cols(dm), resid_var_param),
            ir = get_formulas_ir(get_formulas(get_model(dm)))

        censored_cols = [
            obs
                for (obs, ex) in zip(ir.obs_names, ir.obs_exprs)
                if haskey(obs_targets, obs) && _saem_call_name(ex) == :censored
        ]
        if !isempty(censored_cols)
            targets = NamedTuple(col => getfield(obs_targets, col) for col in censored_cols)
            @info "SAEM builtin_stats: censored column(s) $(censored_cols) — σ sufficient statistics via truncated sampling." targets = targets
        end
    end
    re_family_map = _cf_cfg.re_family_map
    # automatic centering of additive fixed effects (see _saem_detect_centering_pairs)
    user_lb = _em_named_bounds(method.lb, θ0_t, base_free_names, "SAEM")
    user_ub = _em_named_bounds(method.ub, θ0_t, base_free_names, "SAEM")
    center_pairs = _saem_detect_centering_pairs(
        dm, base_free_names; lognormal = true, penalty = penalty, extra_objective = extra_objective,
        lb = user_lb, ub = user_ub, constants_re = fixed_maps, skip_res = _cs_mixed_weight_res(dm),
        sums = _em_nested_sums(method), limited = true
    )
    level_pairs = _saem_level_pairs(
        dm, base_free_names, center_pairs; penalty = penalty, extra_objective = extra_objective,
        lb = user_lb, ub = user_ub, constants_re = fixed_maps, skip_res = _cs_mixed_weight_res(dm),
        map_fit = _is_em_map(method), on = _level_shift(method.saem.sampler)
    )
    slope_terms = _saem_slope_terms(
        dm, base_free_names, center_pairs; extra_objective = extra_objective,
        constants_re = fixed_maps, skip_res = _cs_mixed_weight_res(dm),
        on = method.saem.suffstats === nothing && isempty(method.saem.anneal_to_fixed)
    )
    cf_targets = _em_closed_form_targets(_cf_cfg)
    _em_warn_closed_form_bounds(cf_targets, user_lb, user_ub, "SAEM")
    fit_bounds = _em_fit_bounds(fe, base_free_names, cf_targets, user_lb, user_ub, "SAEM")
    if !isempty(center_pairs)
        @info "SAEM: centering fixed effects on their additive random effects: " *
            join(["$(p.mode === :mul ? "log " : "")$(p.fe) ↔ $(p.mode === :lnmul ? "log " : "")$(p.k == 0 ? p.re : "$(p.re)[$(p.k)]")" for p in center_pairs], ", ")
    end

    # anneal_to_fixed validation
    anneal_initial_sds = _saem_validate_anneal(
        method.saem.anneal_to_fixed,
        method.saem.anneal_schedule, dm, θ_const_u
    )
    do_anneal = !isempty(anneal_initial_sds)
    anneal_names = do_anneal ? Tuple(keys(anneal_initial_sds)) : ()
    if do_anneal
        # Warn if an annealed RE also has a closed-form cov update (annealing always wins)
        for name in anneal_names
            if haskey(re_cov_params, name)
                @info "SAEM anneal_to_fixed: RE :$name also appears in re_cov_params; " *
                    "annealing overrides the closed-form covariance update."
            end
        end
    end

    θt_free = ComponentArray(
        NamedTuple{Tuple(base_free_names)}(
            Tuple(
                getproperty(θ0_t, n)
                    for n in base_free_names
            )
        )
    )
    axs_free = getaxes(θt_free)
    axs_full = getaxes(θ_const_t)
    T0 = eltype(θt_free)

    diag = _SAEMDiagnostics{T0}(
        Vector{AbstractVector{T0}}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{T0}(),
        Vector{Vector{Int}}(),
        Vector{Symbol}(),
        Vector{Int}(),
        Vector{Bool}(),
        Vector{T0}()
    )

    q_cache = _init_saem_q_cache(T0, length(batch_infos), serialization)
    # the differentiated M-step objectives run serially for non-ForwardDiff backends (#583)
    mstep_serialization = _ad_serialization(method.adtype, serialization)

    crossed = _saem_fully_crossed(dm, batch_infos, re_names, method.saem.sampler)
    effective_n_chains = _saem_effective_chains(
        method.saem.n_chains,
        _saem_resolve_auto_chains(method.saem.auto_small_n_chains, dm),
        method.saem.small_n_chain_target,
        crossed ? _saem_n_units(batch_infos) : length(batch_infos)
    )
    last_chain_params = begin
        _lcp_init = Vector{
            Union{
                Nothing, NamedTuple, AbstractVector, _AdaptiveMHState, _SaemixMHState,
            },
        }(
            undef, effective_n_chains
        )
        fill!(_lcp_init, nothing)
        [copy(_lcp_init) for _ in 1:length(batch_infos)]
    end
    batch_rngs = _saem_thread_rngs(rng, length(batch_infos))
    b_current = [zeros(T0, get_n_b(info)) for info in batch_infos]
    b_chains = [
        [zeros(T0, get_n_b(info)) for _ in 1:effective_n_chains]
            for info in batch_infos
    ]

    # Precompute SA annealing targets (auto or user-provided).
    # Run a separate auto-detection pass independent of builtin_stats so that
    # sa_anneal targets are available even when builtin_stats=:none.
    re_family_map_sa = _saem_re_family_map(dm)
    _sa_re_cov_params = re_cov_params
    if isempty(keys(_sa_re_cov_params)) && isempty(keys(method.saem.sa_anneal_targets))
        _sa_auto_cfg = _saem_autodetect_gaussian_re(dm, fixed_names)
        if _sa_auto_cfg !== nothing
            _sa_re_cov_params = _sa_auto_cfg.re_cov_params
        end
    end
    sa_anneal_targets_eff = _saem_build_sa_anneal_targets(
        method.saem.sa_anneal_targets, _sa_re_cov_params, re_family_map_sa,
        method.saem.sa_anneal_alpha
    )
    # A constant is never estimated, so neither floor may move it.
    sa_anneal_targets_eff = NamedTuple(
        [k => v for (k, v) in Base.pairs(sa_anneal_targets_eff) if !(k in keys(constants))]
    )
    # t0 = 0 resolves to 0: no floor (#581)
    sa_anneal_iters_eff = method.saem.sa_anneal_iters
    sa_anneal_initial_vals = if !isempty(keys(sa_anneal_targets_eff))
        NamedTuple{Tuple(keys(sa_anneal_targets_eff))}(
            Tuple(getproperty(θ0_u, sym) for sym in keys(sa_anneal_targets_eff))
        )
    else
        NamedTuple()
    end
    do_sa_anneal = !isempty(keys(sa_anneal_targets_eff))

    # Precompute var lb targets.
    # Use _sa_re_cov_params (which has independent auto-detection) and
    # the effective resid_var_param (already auto-detected if builtin_stats=:auto).
    var_lb_targets = if method.saem.auto_var_lb
        Tuple(
            filter(
                !in(keys(constants)), _saem_build_var_lb_target_set(
                    _sa_re_cov_params, re_family_map_sa,
                    resid_var_param, θ0_u
                )
            )
        )
    else
        ()
    end
    # Effective lb: min of anneal_min_sd and var_lb_value
    var_lb_eff = min(method.saem.anneal_min_sd, method.saem.var_lb_value)
    :small_units in refinements && var_lb_eff == _EM_VAR_LB && (var_lb_eff = _em_var_lb(θ0_u, var_lb_targets))

    # O2+O4+O5: preallocated ring buffer for SA sample history
    # When mstep_sa_on_params=true the M-step reads only the current iteration's chains,
    # so the ring buffer is never used for optimization — one slot per chain minimizes
    # memory while keeping Q_new valid. Capacity scales with the chain count so the SA
    # memory horizon (in iterations) is independent of effective_n_chains.
    _store_capacity = (method.saem.mstep_sa_on_params ? 1 : method.saem.q_store_max) *
        effective_n_chains
    sample_store = _init_saem_sample_store(
        _store_capacity, method.saem.q_store_epsilon,
        min(method.saem.q_store_min * effective_n_chains, _store_capacity), batch_infos
    )
    s = nothing
    builtin_stats_state = nothing
    closed_form_builtin_used = false
    closed_form_custom_used = false
    numeric_mstep_used = false

    # O3: pre-allocated work buffer for per-iter constants — avoids deepcopy each iter
    θ_const_u_work = deepcopy(θ0_u)

    θ_prev = copy(θt_free)
    θt_full_init = ComponentArray(eltype(θt_free).(θ_const_t), axs_full)
    for name in base_free_names
        setproperty!(θt_full_init, name, getproperty(θt_free, name))
    end
    θ_prev_full = copy(θt_full_init)
    Q_prev = T0(Inf)
    param_streak = 0
    q_streak = 0
    converged = false
    # Terminal phase after the drift test passes (#530): step γ = 1 / terminal_j.
    terminal_j = 0
    terminal_left = 0
    # Post-stabilization trajectory windows for the half-mean drift stopping test.
    conv_window = method.saem.convergence_window
    θ_window = Vector{T0}[]
    Q_window = T0[]
    progress = ProgressMeter.Progress(
        method.saem.maxiters; desc = "SAEM", enabled = method.saem.progress
    )

    # O1: hoist tkwargs construction — values never change during the run
    tkwargs = method.saem.turing_kwargs
    n_samples_saem = method.saem.mcmc_steps > 0 ? method.saem.mcmc_steps :
        method.saem.sampler isa SaemixMH ?
        _saem_auto_sweeps(dm, batch_infos, re_names, crossed) :
        get(tkwargs, :n_samples, 1)
    tkwargs = merge(tkwargs, (n_samples = n_samples_saem,))
    haskey(tkwargs, :n_adapt) || (tkwargs = merge(tkwargs, (n_adapt = 50,)))
    haskey(tkwargs, :progress) || (tkwargs = merge(tkwargs, (progress = false,)))
    haskey(tkwargs, :verbose) || (tkwargs = merge(tkwargs, (verbose = false,)))
    # Retry tkwargs: same as tkwargs but with retry_mcmc_steps steps (kept small to
    # escape bad RE values cheaply — no need for full mixing on each retry).
    retry_tkwargs = merge(tkwargs, (n_samples = method.saem.retry_mcmc_steps,))
    # read by `_saem_sweeps`
    method.saem.sampler isa SaemixMH && method.saem.sampler.n_learned > 0 && method.saem.mcmc_steps == 0 &&
        (tkwargs = merge(tkwargs, (auto_sweeps = true,)))

    # Pre-loop initialization: seed b_current and last_chain_params from the prior mean, a
    # valid, finite-likelihood point. Turing samplers start their first chain there; the
    # native samplers take only a flat start and draw it from the prior instead (#580).
    # A user `re_0` is stored as the flat b itself: every MCMC sampler starts its chain there.
    b0s = re_0 === nothing ? nothing : _em_re_0_bstars(dm, batch_infos, re_0)
    let cache_init = ll_cache isa Vector ? ll_cache[1] : ll_cache
        for bi in 1:length(batch_infos)
            info = batch_infos[bi]
            get_n_b(info) == 0 && continue
            b_init = b0s !== nothing ? b0s[bi] : _em_seed_batch_b(
                    dm_s, info, θ0_u, const_cache, cache_init, rng, re_names, bi, "SAEM"
                )
            b_current[bi] .= b_init
            lp = b0s !== nothing ? b_init : _b_to_last_params(b_init, info, re_names)
            for c in 1:effective_n_chains
                last_chain_params[bi][c] = lp
            end
        end
    end

    # Last computed observed-data log-likelihood, re-shown by the progress bar /
    # verbose log between `obsLL_every`-gated evaluations.
    obsLL_display = T0(NaN)
    if method.saem.sa_schedule !== :custom &&
            method.saem.maxiters <= method.saem.sa_burnin_iters
        @warn "SAEM: maxiters = $(method.saem.maxiters) <= sa_burnin_iters = $(method.saem.sa_burnin_iters), so every iteration is burn-in (γ = 0) and skips the M-step. θ is returned at its start value, up to the variance-floor and sa_anneal clamps. Lower sa_burnin_iters or raise maxiters."
    end
    louis_check = isempty(keys(penalty)) && fit_extra === nothing
    louis_status = method.saem.louis === :off ? :off :
        method.saem.update_schedule !== :all ? :minibatch :
        do_anneal ? :anneal_to_fixed : :ok
    louis_map = _LouisThetaMap(axs_free, θ_const_t, axs_full, louis_names, inv_transform)
    louis_st = louis_status === :ok && method.saem.louis !== :deferred ? _louis_init(
            dm, batch_infos, louis_map, const_cache, Vector{Float64}(collect(θt_full_init[louis_names]));
            ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization,
            segments = method.saem.louis === :posterior ? _LOUIS_MC_SEGMENTS : 0
        ) : nothing
    # The check at the estimate does not depend on `louis`, so neither does the stop of the fit. Under
    # mini-batches, where nothing else needs its memory, `false` switches it off.
    score_x0 = Vector{Float64}(collect(θt_full_init[louis_names]))
    score_short = 0 < length(score_x0) <= _SAEM_SCORE_MAX_COORDS
    minibatch = method.saem.update_schedule !== :all
    score_st = do_anneal || (minibatch && method.saem.louis === :off) ? nothing :
        method.saem.louis === :posterior && !minibatch ? louis_st : !score_short ? nothing : _louis_init(
            dm, batch_infos, louis_map, const_cache, score_x0; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, segments = _LOUIS_MC_SEGMENTS
        )
    score_offset = louis_check || score_st === nothing ? nothing : _em_offset(penalty, fit_extra) ∘ score_st.map
    # atol == rtol == 0 disables early stopping
    score_on = !minibatch && score_short && score_st !== nothing && max(method.saem.atol_theta, method.saem.rtol_theta) > 0 &&
        max(method.saem.atol_Q, method.saem.rtol_Q) > 0
    score_usable = true    # false once a short check gave no usable information
    score_stop = nothing   # the short check that ended the fit
    score_checks = @NamedTuple{iter::Int, outcome::Symbol, draws::Int}[]
    score_half = conv_window ÷ 2
    score_next = 1
    score_terminal = conv_window + score_half
    n_window = 0
    θ_past = Vector{T0}[]   # the last four half windows, also from the stabilization phase
    # With an extra_objective (no Q2 M-step) the spreads come from the user's averaged statistics,
    # which cannot be rescaled.
    scale_terms = method.saem.suffstats !== nothing && extra_objective !== nothing ? _SAEMScaleTerm[] :
        _saem_scale_terms(dm, θ0_u, re_family_map, louis_names; anneal_sds = anneal_initial_sds)
    scale_st = _saem_scale_init(
        dm, scale_terms, batch_infos, re_names;
        offset = isempty(keys(penalty)) && fit_extra === nothing ? nothing : _em_offset(penalty, fit_extra)
    )
    scale_st = _saem_scale_probe(
        scale_st, dm, dm_s, batch_infos, θ0_u, [[copy(b)] for b in b_current], const_cache, ll_cache
    )
    # The location step joins the numeric M-step on the current draws. Without the user's own
    # statistics or objective, which it could not move, and without `likelihood_weights`, which the
    # draws do not see. An annealed mean moves in the scale step. Optimizers that need a box
    # would need bounds for the means.
    loc_st = method.saem.suffstats === nothing && method.saem.mstep_sa_on_params &&
        method.saem.builtin_mean === :none && extra_objective === nothing &&
        get_likelihood_weights(dm) === nothing && (isempty(scale_terms) || scale_st !== nothing) &&
        method.optimizer isa Union{OptimizationOptimJL.Optim.FirstOrderOptimizer, OptimizationOptimJL.Optim.SecondOrderOptimizer} ?
        _saem_location_init(
            dm, batch_infos, re_family_map, louis_names, user_lb, user_ub,
            [re for re in re_names if haskey(anneal_initial_sds, re) || !isempty(get(fixed_maps, re, ()))]
        ) : nothing
    loc_st = _saem_location_probe(
        loc_st, scale_st, dm, dm_s, batch_infos, θ0_u, b_current, const_cache, ll_cache
    )
    loc_st === nothing ||
        @info "SAEM: $(loc_st.names) also move together with the draws of $(loc_st.res) in the numeric M-step while the step size is 1 (location step)."
    spread_level = score_st === nothing ? 0 :
        _saem_spread_level(dm, θ0_u, louis_names, scale_st, keys(anneal_initial_sds))
    # Without the scale step a spread moves slowly, and the terminal phase is too short.
    score_on &= spread_level < 2
    outcome_sds = _saem_outcome_sds(get_model(dm), louis_names)
    # Step sizes of a numeric update: the spreads get the limit of the closed-form statistics, and
    # a smaller one with a mini-batch (`frac` of the batches), whose draws stay longer.
    function scale_gain(θt, γ, frac)
        scale_st === nothing && isempty(outcome_sds) && return γ
        out = ComponentArray(fill(Float64(γ), length(θt)), getaxes(θt))
        for s in outcome_sds
            hasproperty(out, s) && setproperty!(out, s, getproperty(out, s) .* 0 .+ min(γ, _SAEM_OUTCOME_SD_GAMMA_CAP))
        end
        for t in (scale_st === nothing ? () : scale_st.terms)
            hasproperty(out, t.target) || continue
            cap = t.entry == -1 ? _SAEM_MVN_STATS_GAMMA_CAP : _saem_re_stats_gamma_cap(scale_st.counts[first(t.u)] * effective_n_chains) * clamp(frac, 1 / 3, 1)
            setproperty!(out, t.target, getproperty(out, t.target) .* 0 .+ min(γ, cap))
        end
        return collect(out)
    end
    mstep_curv = _em_mstep_curvature(refinements)
    loc_newton = _SAEMNewton()
    # The pass for the progress value also provides the start of the next E-step (chain 1).
    sync_ll = method.saem.sampler isa SaemixMH && method.saem.warm_start &&
        method.saem.update_schedule === :all
    for iter in 1:(method.saem.maxiters)
        γ = terminal_j > 0 ? 1.0 / terminal_j : _saem_gamma_schedule(iter, method.saem)
        sched_phase = terminal_j > 0 ? :terminal : _saem_schedule_phase(iter, method.saem)
        mstep_skipped = false
        # Incremental EM needs a draw of every batch before the first M-step: an unvisited one would
        # enter it at b = 0.
        first_pass = iter <= max(1, method.saem.sa_burnin_iters) && !(method.saem.update_schedule isa _ScaledEMSchedule)
        updated = _schedule_batches!(
            q_cache.batches_buf, first_pass ? :all : method.saem.update_schedule,
            length(batch_infos), iter, rng
        )
        frac = length(updated) / length(batch_infos)

        θt_curr = θ_prev isa ComponentArray ? θ_prev : ComponentArray(θ_prev, axs_free)
        θt_full_curr = ComponentArray(T0.(θ_const_t), axs_full)
        for name in base_free_names
            setproperty!(θt_full_curr, name, getproperty(θt_curr, name))
        end
        θu_curr = inv_transform(θt_full_curr)

        # Compute annealed SDs for this iteration
        anneal_sds = if do_anneal
            NamedTuple{anneal_names}(
                Tuple(
                    _saem_anneal_sd(
                            getfield(anneal_initial_sds, n), method.saem.anneal_min_sd,
                            iter, method.saem.anneal_iters, method.saem.anneal_schedule,
                            method.saem.t0, method.saem.kappa
                        )
                        for n in anneal_names
                )
            )
        else
            NamedTuple()
        end

        _saem_sample_batches!(
            dm_s, batch_infos, updated, θu_curr, const_cache, ll_cache,
            method.saem.sampler, tkwargs, batch_rngs,
            re_names, method.saem.warm_start, last_chain_params, b_chains,
            effective_n_chains, serialization;
            anneal_sds = anneal_sds, outer_iter = iter
        )
        _saem_update_b_current!(b_current, b_chains, updated)

        if method.saem.suffstats !== nothing
            # Average the sufficient STATISTICS over chains (running mean via
            # _saem_stats_update with weight 1/c) — never average the η draws
            # themselves, which deflates second moments.
            s_new = nothing
            for c in 1:effective_n_chains
                b_chain_c = [b_chains[bi][c] for bi in eachindex(batch_infos)]
                s_c = method.saem.suffstats(
                    dm, batch_infos, b_chain_c, θu_curr,
                    fixed_maps
                )
                s_new = _saem_stats_update(s_new, s_c, 1.0 / c)
            end
            s = _saem_stats_update(s, s_new, γ)
        else
            # O2+O4+O5: push into ring buffer in-place (no allocation, no Array shifts)
            _saem_store_push!(sample_store, b_chains, γ, effective_n_chains)
        end

        # E-step retry: when mstep_sa_on_params=true the M-step objective is Q_current,
        # which is Inf if any updated batch has a non-finite log-likelihood. Re-sample
        # only the offending batches (using retry_mcmc_steps steps each) and overwrite
        # the capacity-1 store slot. Retries are skipped for the suffstats path.
        if method.saem.mstep_sa_on_params && method.saem.max_estep_retries > 0 &&
                method.saem.suffstats === nothing
            for _retry in 1:(method.saem.max_estep_retries)
                bad = _saem_bad_batches(
                    dm_s, batch_infos, updated, θu_curr, b_chains,
                    effective_n_chains, const_cache, ll_cache;
                    serialization = serialization, anneal_sds = anneal_sds,
                    chain_states = last_chain_params
                )
                isempty(bad) && break
                if method.saem.verbose
                    @info "SAEM retrying bad batches" iter = iter retry = _retry bad_batches = bad
                end
                _saem_sample_batches!(
                    dm_s, batch_infos, bad, θu_curr, const_cache, ll_cache,
                    method.saem.sampler, retry_tkwargs, batch_rngs,
                    re_names, method.saem.warm_start, last_chain_params, b_chains,
                    effective_n_chains, serialization;
                    anneal_sds = anneal_sds, outer_iter = iter
                )
                _saem_update_b_current!(b_current, b_chains, bad)
                _saem_store_push!(sample_store, b_chains, γ, effective_n_chains)
            end
        end

        # Louis: average the E-step moments over the decreasing-step phase, at the θ the
        # draws target. Equal weights, not γ (see the SAEM docstring).
        if louis_st !== nothing && method.saem.louis === :online && γ > 0 &&
                _saem_past_stabilization_phase(iter, method.saem) &&
                !(do_sa_anneal && iter <= sa_anneal_iters_eff)
            _louis_average!(
                louis_st, dm, batch_infos, Vector{Float64}(collect(θt_full_curr[louis_names])),
                bi -> b_chains[bi], _ -> nothing, serialization
            )
        end

        if γ == 0.0
            # γ = 0 discards the M-step result (θ_old + 0 * (θ̂ − θ_old) = θ_old), so the
            # closed-form updates and the Q2 and numeric M-step solves are skipped and θ is
            # kept; only the sa_anneal / var-lb clamps below can still move it onto their
            # floors. The E-step and the γ-gated sample store / sufficient statistics
            # updates above still run. This happens in the burn-in iterations and, under
            # :robbins_monro, in the final iteration. Before the final iteration it counts as
            # a skipped M-step, so a frozen θ cannot register as converged (#581).
            mstep_skipped = iter < method.saem.maxiters
            θt_free = copy(θt_curr)
            θ_prev_new = copy(θt_curr)
            θt_full = θt_full_curr
            θu_new = θu_curr
            if method.saem.suffstats !== nothing && method.saem.q_from_stats !== nothing
                Q_new = method.saem.q_from_stats(s, θu_new, dm)
            else
                Q_new = _saem_Q(
                    dm, batch_infos, θu_new, const_cache, ll_cache, sample_store;
                    serialization = serialization, q_cache = q_cache, anneal_sds = anneal_sds
                )
            end
            Q_new = Q_new == Inf ? T0(Inf) : Q_new
        else
            # builtin variance updates (optional)
            iter_constants = constants
            if builtin_stats_mode == :closed_form
                cache = ll_cache isa Vector ? ll_cache[1] : ll_cache
                curr_stats = _saem_builtin_collect_current_stats(
                    dm, batch_infos, b_chains,
                    effective_n_chains,
                    ComponentArray(θu_curr, getaxes(θu_curr)), const_cache,
                    resid_var_param, hmm_emission_params,
                    re_cov_params, re_mean_params,
                    re_family_map, cache, rng;
                    re_mean_offsets = re_mean_offsets, threads = (ll_cache, serialization)
                )
                builtin_stats_state = _saem_builtin_smooth_stats(
                    builtin_stats_state, curr_stats, γ
                )
                updates = _saem_builtin_updates_from_smoothed_stats(
                    dm, ComponentArray(θu_curr, getaxes(θu_curr)),
                    builtin_stats_state, resid_var_param, hmm_emission_params,
                    re_cov_params, re_mean_params; constants = constants
                )
                # User-supplied constants always win over builtin closed-form updates.
                for k in keys(constants)
                    haskey(updates, k) &&
                        (updates = Base.structdiff(updates, NamedTuple{(k,)}((nothing,))))
                end
                if !isempty(updates)
                    closed_form_builtin_used = true
                    # annealing always wins: strip cov targets for annealed REs
                    if do_anneal
                        for an in anneal_names
                            if haskey(re_cov_params, an)
                                target_sym = re_cov_params[an]
                                target_sym isa Symbol && haskey(updates, target_sym) &&
                                    (
                                    updates = Base.structdiff(
                                        updates, NamedTuple{(target_sym,)}((nothing,))
                                    )
                                )
                            end
                        end
                    end
                    iter_constants = merge(iter_constants, updates)
                end
            elseif builtin_stats_mode != :none
                @info "Unknown builtin_stats option; using numeric SAEM." option = builtin_stats_mode allowed = (
                    :auto, :closed_form, :gaussian_re, :none,
                )
            end

            # builtin mean updates (optional, GLM)
            if method.saem.builtin_mean == :glm
                resid_params = Symbol[]
                if resid_var_param isa NamedTuple
                    for v in values(resid_var_param)
                        _saem_collect_target_symbols!(resid_params, v)
                    end
                elseif resid_var_param isa Symbol
                    push!(resid_params, resid_var_param)
                end
                re_cov_param_values = Symbol[]
                for v in values(re_cov_params)
                    _saem_collect_target_symbols!(re_cov_param_values, v)
                end
                re_mean_param_values = Symbol[]
                for v in values(re_mean_params)
                    _saem_collect_target_symbols!(re_mean_param_values, v)
                end
                mean_params = [
                    n
                        for n in fixed_names
                        if !(n in keys(iter_constants)) &&
                        !(n in resid_params) &&
                        !(n in re_cov_param_values) &&
                        !(n in re_mean_param_values)
                ]

                if method.saem.suffstats !== nothing
                    @info "builtin_mean=:glm skipped because suffstats path is active."
                else
                    cache = ll_cache isa Vector ? ll_cache[1] : ll_cache
                    mean_updates = _saem_builtin_mean_updates(
                        dm, batch_infos, b_current,
                        ComponentArray(θu_curr, getaxes(θu_curr)), const_cache,
                        mean_params, cache, sample_store, transform, inv_transform;
                        optimizer = method.optimizer, adtype = method.adtype,
                        optim_kwargs = method.optim_kwargs,
                        serialization = serialization, penalty = penalty,
                        extra_objective = fit_extra, prior_support = prior_term !== nothing,
                        anneal_sds = anneal_sds,
                        user_lb = user_lb, user_ub = user_ub,
                        sa_step = (method.saem.mstep_sa_on_params && γ != 1) ? γ : nothing
                    )
                    if !isempty(mean_updates)
                        iter_constants = merge(iter_constants, mean_updates)
                    end
                end
            elseif method.saem.builtin_mean != :none
                @info "Unknown builtin_mean option; using numeric SAEM." option = method.saem.builtin_mean
            end
            for m in mix_st
                iter_constants = merge(
                    iter_constants, _saem_mixture_update!(
                        m, dm, batch_infos, b_chains, effective_n_chains, θu_curr, γ, transform, inv_transform
                    )
                )
            end
            iter_constants = merge(_saem_clamp_constants_to_bounds(iter_constants, fe), constants)
            if !isempty(var_lb_targets)
                iter_constants = _saem_apply_var_lb_to_constants(
                    iter_constants, var_lb_targets, var_lb_eff
                )
            end
            # build per-iteration free set / transforms
            free_names_iter = [n for n in fixed_names if !(n in keys(iter_constants))]
            θt_free = ComponentArray(
                NamedTuple{Tuple(free_names_iter)}(
                    Tuple(
                        getproperty(
                                θt_full_curr,
                                n
                            )
                            for n in free_names_iter
                    )
                )
            )
            axs_free = getaxes(θt_free)
            # O3: reuse pre-allocated buffer instead of deepcopy each iteration
            copyto!(θ_const_u_work, θ0_u)
            _apply_constants!(θ_const_u_work, iter_constants)
            # sa_anneal floor for closed-form constants (the free-param clamp below misses them)
            if do_sa_anneal
                θ_const_u_work = _saem_apply_sa_anneal_clamp(
                    θ_const_u_work,
                    sa_anneal_targets_eff, sa_anneal_initial_vals, iter, sa_anneal_iters_eff,
                    method.saem.sa_anneal_alpha, method.saem.sa_anneal_schedule, fe
                )
            end
            θ_const_t_iter = transform(θ_const_u_work)
            axs_full_iter = getaxes(θ_const_t_iter)
            base_free_names = free_names_iter
            θ_const_t = θ_const_t_iter
            axs_full = axs_full_iter

            # ── Q2 numerical M-step ──────────────────────────────────────────────
            # Optimize parameters that appear only in RE distribution expressions.
            # No ODE calls needed — objective is purely log p(η | θ_Q2).
            let q2_free_now = [n for n in q2_base_free_names if n ∉ keys(iter_constants)]
                if !isempty(q2_free_now)
                    θt_q2 = ComponentArray(
                        NamedTuple{Tuple(q2_free_now)}(
                            Tuple(getproperty(θt_full_curr, n) for n in q2_free_now)
                        )
                    )
                    axs_q2 = getaxes(θt_q2)
                    # Single-assignment aliases: `θt_full_curr`/`axs_full_iter` are
                    # reassigned elsewhere in the iteration, so capturing them directly
                    # would box them (`Core.Box`) inside every objective evaluation.
                    θt_full_q2_base = θt_full_curr
                    axs_full_q2 = axs_full_iter
                    # Anchored at the current iterate: the anchor's job is to put the start at
                    # z = 0, and the free set is not invariant across SAEM iterations.
                    _, _, _q2_from_z, _z_from_q2 = _precondition_maps(
                        get_model(dm), q2_free_now, θt_q2, axs_q2, _precondition_on(method)
                    )
                    function θu_q2_of(z)
                        ψt_ca = _q2_from_z(z)
                        θt_full_q2 = ComponentArray(eltype(ψt_ca).(collect(θt_full_q2_base)), axs_full_q2)
                        for name in q2_free_now
                            setproperty!(θt_full_q2, name, getproperty(ψt_ca, name))
                        end
                        return inv_transform(θt_full_q2)
                    end
                    function obj_q2(z, p)
                        any(isnan, z) && return eltype(z)(Inf)
                        θu_q2 = θu_q2_of(z)
                        T = eltype(θu_q2)
                        tab = _split_tab(p)
                        θq = _xreduce(θu_q2, tab)
                        Q2val = if method.saem.mstep_sa_on_params
                            _saem_Q2_current(
                                dm, batch_infos, θq, const_cache, ll_cache,
                                b_chains, effective_n_chains; serialization = mstep_serialization,
                                anneal_sds = anneal_sds, stab = tab
                            )
                        else
                            _saem_Q2(
                                dm, batch_infos, θq, const_cache, ll_cache,
                                sample_store; serialization = mstep_serialization,
                                anneal_sds = anneal_sds, stab = tab
                            )
                        end
                        isfinite(Q2val) || return T(Inf)
                        obj_q2v = -Q2val + _penalty_value(θu_q2, penalty)
                        return prior_term === nothing ? obj_q2v : obj_q2v + prior_term(θu_q2)
                    end
                    lb_q2, ub_q2, use_bounds_q2, θ0_q2 = _resolve_optim_bounds(
                        fe, q2_free_now, collect(θt_q2), method.optimizer, user_lb,
                        user_ub, NamedTuple(); allow_bbo = false, method_label = "SAEM",
                        prior_support = prior_term !== nothing
                    )
                    optf_q2 = _mstep_plain_optf(
                        obj_q2, method.adtype; hess_prototype = _hess_prototype(method.optimizer),
                        split = _mstep_split(
                            θu_q2_of, dm, batch_infos, const_cache, ll_cache, method.adtype, length(θt_q2)
                        )
                    )
                    z0_q2 = _z_from_q2(θ0_q2)
                    prob_q2 = use_bounds_q2 ?
                        OptimizationProblem(
                            optf_q2, z0_q2;
                            lb = _z_from_q2(lb_q2), ub = _z_from_q2(ub_q2)
                        ) :
                        OptimizationProblem(optf_q2, z0_q2)
                    sol_q2 = Optimization.solve(
                        prob_q2, method.optimizer; method.optim_kwargs...
                    )
                    if all(isfinite, sol_q2.u)
                        # Mapped back before the SA damping below, which must act on θt.
                        θt_q2_opt = _q2_from_z(sol_q2.u)
                        if method.saem.mstep_sa_on_params
                            θt_q2_before = collect(θt_q2)
                            θt_q2_opt = ComponentArray(
                                θt_q2_before .+ scale_gain(θt_q2, γ, frac) .* (collect(θt_q2_opt) .- θt_q2_before),
                                axs_q2
                            )
                        end
                        θt_full_q2_opt = ComponentArray(collect(θt_full_curr), axs_full_iter)
                        for name in q2_free_now
                            setproperty!(θt_full_q2_opt, name, getproperty(θt_q2_opt, name))
                        end
                        θu_q2_opt = inv_transform(θt_full_q2_opt)
                        q2_updates = NamedTuple{Tuple(q2_free_now)}(
                            Tuple(getproperty(θu_q2_opt, n) for n in q2_free_now)
                        )
                        iter_constants = merge(iter_constants, q2_updates)
                        iter_constants = merge(_saem_clamp_constants_to_bounds(iter_constants, fe), constants)
                        if !isempty(var_lb_targets)
                            iter_constants = _saem_apply_var_lb_to_constants(
                                iter_constants, var_lb_targets, var_lb_eff
                            )
                        end
                        # Recompute free names / axes with Q2 params now treated as constants
                        free_names_iter = [n for n in fixed_names if n ∉ keys(iter_constants)]
                        θt_free = ComponentArray(
                            NamedTuple{Tuple(free_names_iter)}(
                                Tuple(getproperty(θt_full_curr, n) for n in free_names_iter)
                            )
                        )
                        axs_free = getaxes(θt_free)
                        copyto!(θ_const_u_work, θ0_u)
                        _apply_constants!(θ_const_u_work, iter_constants)
                        # sa_anneal floor for closed-form constants (Q2 path; mirrors site above)
                        if do_sa_anneal
                            θ_const_u_work = _saem_apply_sa_anneal_clamp(
                                θ_const_u_work,
                                sa_anneal_targets_eff, sa_anneal_initial_vals, iter,
                                sa_anneal_iters_eff, method.saem.sa_anneal_alpha,
                                method.saem.sa_anneal_schedule, fe
                            )
                        end
                        θ_const_t_iter = transform(θ_const_u_work)
                        axs_full_iter = getaxes(θ_const_t_iter)
                        base_free_names = free_names_iter
                        θ_const_t = θ_const_t_iter
                        axs_full = axs_full_iter
                    end
                end
            end

            # Only while γ = 1: a likelihood that jumps in a random effect gives the step a wrong
            # direction, and the later iterations correct this. A mean clamped to 0 on a log scale
            # has no finite coordinate to start from.
            loc_value(n) = getproperty(n in keys(iter_constants) ? θ_const_t : θt_full_curr, n)
            loc_now = loc_st === nothing || γ < 1 || !all(n -> all(isfinite, loc_value(n)), loc_st.names) ? nothing : loc_st
            if loc_now !== nothing
                names = union(free_names_iter, loc_now.names)
                θt_free = ComponentArray(NamedTuple{Tuple(names)}(Tuple(loc_value(n) for n in names)))
                axs_free = getaxes(θt_free)
                free_names_iter = collect(Symbol, keys(θt_free))
                base_free_names = free_names_iter
                θt_ref = copy(θ_const_t)
                for name in base_free_names
                    setproperty!(θt_ref, name, getproperty(θt_free, name))
                end
                for (w, loc) in zip(loc_now.work, _saem_locations(loc_now, dm, inv_transform(θt_ref), ll_cache))
                    copyto!(w.loc0, loc)
                end
            end

            anneal_was_active = false
            all_fixed_by_builtin = isempty(free_names_iter)
            if all_fixed_by_builtin
                θ_prev_new = copy(θt_free)
                θt_full = ComponentArray(T0.(θ_const_t), axs_full)
                θu_new = inv_transform(θt_full)
                if method.saem.suffstats !== nothing && method.saem.q_from_stats !== nothing
                    Q_new = method.saem.q_from_stats(s, θu_new, dm)
                else
                    Q_new = _saem_Q(
                        dm, batch_infos, θu_new, const_cache, ll_cache, sample_store;
                        serialization = serialization, q_cache = q_cache, anneal_sds = anneal_sds
                    )
                end
            else
                obj_cache = (θ = Ref{Union{Nothing, Vector{Float64}}}(nothing), obj = Ref(NaN))
                cache_on = _mstep_value_cache_on(method.adtype)
                obj_at_new = nothing
                # Anchored at the current iterate, as for Q2. The objective cache below is keyed on
                # θt and lives inside this loop; with a per-iteration anchor, z = 0 means a different
                # θt each iteration, so hoisting the cache would make it permanently stale.
                _, s_pc_m, _θt_from_z, _z_from_θt = _precondition_maps(
                    get_model(dm), free_names_iter, θt_free, axs_free, _precondition_on(method)
                )
                obj_only = _SAEMQ1Objective(
                    _θt_from_z, inv_transform, θ_const_t_iter, axs_full_iter, free_names_iter, dm,
                    batch_infos,
                    const_cache, ll_cache, b_chains, effective_n_chains, sample_store, q_cache,
                    anneal_sds, mstep_serialization,
                    method.saem.suffstats !== nothing ? method.saem.q_from_stats : nothing,
                    s, method.saem.mstep_sa_on_params, penalty, fit_extra, mstep_curv,
                    obj_cache, cache_on, loc_now
                )

                optf = _saem_mstep_optf(
                    obj_only, method.adtype, length(θt_free);
                    hess_prototype = _hess_prototype(method.optimizer), curv = :curvature in refinements ? mstep_curv : nothing,
                    split = obj_only.q_from_stats !== nothing ? nothing : _mstep_split(
                            _SAEMQ1Theta(obj_only), dm, batch_infos, const_cache, ll_cache,
                            method.adtype, length(θt_free)
                        )
                )
                lb, ub, use_bounds, θ0_init = _resolve_optim_bounds(
                    fe, free_names_iter, collect(θt_free), method.optimizer,
                    user_lb, user_ub, constants; method_label = "SAEM",
                    prior_support = prior_term !== nothing
                )
                # z-space problem only; `lb`/`ub` stay on the θt scale below, where the closed-form
                # M-step clamps with them directly.
                z0 = _z_from_θt(θ0_init)
                prob = use_bounds ?
                    OptimizationProblem(optf, z0; lb = _z_from_θt(lb), ub = _z_from_θt(ub)) :
                    OptimizationProblem(optf, z0)
                gain = scale_gain(θt_free, γ, frac)
                if method.saem.suffstats !== nothing &&
                        method.saem.mstep_closed_form !== nothing
                    closed_form_custom_used = true
                    θu_new = method.saem.mstep_closed_form(s, dm)
                    θt_full = transform(θu_new)
                    θt_free = ComponentArray(
                        NamedTuple{Tuple(free_names_iter)}(
                            Tuple(
                                getproperty(
                                        θt_full,
                                        n
                                    )
                                    for n in free_names_iter
                            )
                        )
                    )
                    if use_bounds
                        # Closed-form M-step: project onto transformed box bounds.
                        θt_free_vec = collect(θt_free)
                        @inbounds for i in eachindex(θt_free_vec, lb, ub)
                            θt_free_vec[i] = clamp(θt_free_vec[i], lb[i], ub[i])
                        end
                        θt_free = ComponentArray(θt_free_vec, axs_free)
                    end
                else
                    # the location step moves a parameter further, but is not its only update
                    numeric_mstep_used |= loc_now === nothing || !issubset(free_names_iter, loc_now.names)
                    θt_free_before = method.saem.mstep_sa_on_params ? collect(θt_free) : nothing
                    _saem_mstep_curv_reset!(mstep_curv, free_names_iter)
                    mstep_opt = use_bounds ? method.optimizer :
                        _saem_mstep_optimizer(method.optimizer, mstep_curv, s_pc_m)
                    newton = method.saem.location_step === :newton && loc_now !== nothing && !use_bounds &&
                        issubset(free_names_iter, loc_now.names) && length(z0) <= 12 &&
                        method.adtype isa Optimization.AutoForwardDiff
                    step = newton ? _saem_newton_step!(
                            loc_newton, (G, z) -> optf.fg(G, z, SciMLBase.NullParameters()),
                            z -> obj_only(z, SciMLBase.NullParameters()), Vector{Float64}(z0), s_pc_m, free_names_iter
                        ) : nothing
                    sol = step === nothing ? Optimization.solve(prob, mstep_opt; method.optim_kwargs...) : step
                    use_bounds || step !== nothing || _saem_mstep_curv_update!(mstep_curv, s_pc_m)
                    :step_limit in refinements && (
                        sol = _em_hold_undetermined(z -> obj_only(z, SciMLBase.NullParameters()), z0, sol)
                    )
                    if any(!isfinite, sol.u)
                        @warn "SAEM M-step iter $iter: optimizer returned non-finite parameters; skipping update."
                        mstep_skipped = true
                    else
                        # The new iterate is the optimizer's minimizer (no SA damping at
                        # gain 1, none at all on the ring-buffer path), so the M-step
                        # objective the optimizer already evaluated there is -Q(θ_new) up to
                        # the penalty terms: reuse it instead of re-solving the model below.
                        # Unbounded problems only (a box-constrained solver may report a
                        # barrier-augmented value).
                        if !use_bounds && method.saem.suffstats === nothing &&
                                (all(==(1), gain) || !method.saem.mstep_sa_on_params) &&
                                sol.objective isa Real && isfinite(sol.objective)
                            obj_at_new = Float64(sol.objective)
                        end
                        # Mapped back before the SA damping below, which must act on θt.
                        θ_hat_t_free = _θt_from_z(sol.u)
                        if method.saem.mstep_sa_on_params
                            # SA update: θ_new = θ_old + γ*(θ̂ − θ_old)
                            entry = ComponentArray(collect(eachindex(θt_free_before)), axs_free)
                            sds = Int[i for s in outcome_sds if hasproperty(entry, s) for i in getproperty(entry, s)]
                            θt_free = ComponentArray(
                                _saem_sa_step(θt_free_before, collect(θ_hat_t_free), gain, sds), axs_free
                            )
                        else
                            θt_free = θ_hat_t_free
                        end
                    end
                end
                θ_prev_new = copy(θt_free)

                θt_full = ComponentArray(eltype(θt_free).(θ_const_t), axs_full)
                for name in base_free_names
                    setproperty!(θt_full, name, getproperty(θt_free, name))
                end
                θu_new = inv_transform(θt_full)
                loc_jac = 0.0
                loc_now === nothing || (
                    (builtin_stats_state, loc_jac) = _saem_move_draws!(
                        loc_now, θu_new, builtin_stats_state, dm, batch_infos, b_current, b_chains,
                        last_chain_params, sample_store, ll_cache, re_names
                    )
                )
                if method.saem.suffstats !== nothing && method.saem.q_from_stats !== nothing
                    Q_new = method.saem.q_from_stats(s, θu_new, dm)
                elseif obj_at_new !== nothing
                    extra_new = fit_extra === nothing ? 0.0 : fit_extra(θu_new)
                    Q_new = -(obj_at_new - _penalty_value(θu_new, penalty) - extra_new) - loc_jac
                    isfinite(Q_new) || (
                        Q_new = _saem_Q(
                            dm, batch_infos, θu_new, const_cache, ll_cache, sample_store;
                            serialization = serialization, q_cache = q_cache,
                            anneal_sds = anneal_sds
                        )
                    )
                else
                    Q_new = _saem_Q(
                        dm, batch_infos, θu_new, const_cache, ll_cache, sample_store;
                        serialization = serialization, q_cache = q_cache, anneal_sds = anneal_sds
                    )
                end
            end
            Q_new = Q_new == Inf ? T0(Inf) : Q_new
        end

        # Scale step of the random effects (post M-step)
        scale_now = scale_st !== nothing && γ > 0 && !mstep_skipped
        if scale_now
            θu_new, builtin_stats_state = _saem_scale!(
                scale_st, θu_new, builtin_stats_state, dm, dm_s, batch_infos, b_current, b_chains,
                last_chain_params, sample_store, const_cache, ll_cache, re_names, re_mean_params,
                effective_n_chains, γ, _SAEM_SCALE_RIDGE[iter <= method.saem.maxiters ÷ 4 ? 1 : 2],
                serialization; batches = updated,
                rescue = iter in (method.saem.maxiters .* (2, 3, 4) .÷ 8)
            )
            θt_full = transform(θu_new)
            if user_lb !== nothing || user_ub !== nothing
                θt_full = clamp.(θt_full, fit_bounds.lb, fit_bounds.ub)
                θu_new = inv_transform(θt_full)
            end
            if prior_term !== nothing   # the step knows the declared bounds only, not the prior support
                ax = getaxes(_ca_subset(θt_full, prior_names))
                plo, phi = map(v -> ComponentArray(v, ax), _prior_support_bounds_t(fe, prior_names))
                for name in prior_names   # just inside: exp(log(edge)) can overshoot the edge
                    setproperty!(θt_full, name, clamp.(getproperty(θt_full, name), getproperty(plo, name) .+ 1.0e-12, getproperty(phi, name) .- 1.0e-12))
                end
                θu_new = inv_transform(θt_full)
            end
            for name in base_free_names
                setproperty!(θt_free, name, getproperty(θt_full, name))
            end
            θ_prev_new = copy(θt_free)
        end

        # SA annealing clamp (post M-step)
        if do_sa_anneal
            θu_new_clamped = _saem_apply_sa_anneal_clamp(
                θu_new, sa_anneal_targets_eff, sa_anneal_initial_vals,
                iter, sa_anneal_iters_eff, method.saem.sa_anneal_alpha,
                method.saem.sa_anneal_schedule, fe
            )
            if θu_new_clamped !== θu_new
                θu_new = θu_new_clamped
                θt_full = transform(θu_new)
                for name in base_free_names
                    setproperty!(θt_free, name, getproperty(θt_full, name))
                end
                θ_prev_new = copy(θt_free)
            end
        end
        anneal_was_active = do_sa_anneal && iter <= sa_anneal_iters_eff

        # Var lb clamp (post M-step)
        if !isempty(var_lb_targets)
            θu_new_clamped = _saem_apply_var_lb(θu_new, var_lb_targets, var_lb_eff)
            if θu_new_clamped !== θu_new
                θu_new = θu_new_clamped
                θt_full = transform(θu_new)
                for name in base_free_names
                    setproperty!(θt_free, name, getproperty(θt_full, name))
                end
                θ_prev_new = copy(θt_free)
            end
        end

        # Centering step (post M-step): jump to the best point of the a + η ridge.
        if !(isempty(center_pairs) && isempty(level_pairs) && isempty(slope_terms)) && γ > 0 && !mstep_skipped && !do_anneal
            θu_new, builtin_stats_state = _saem_center!(
                center_pairs, θu_new, dm, batch_infos, b_current, b_chains,
                last_chain_params, sample_store, const_cache,
                ll_cache isa Vector ? ll_cache[1] : ll_cache, re_names, effective_n_chains, γ, builtin_stats_state;
                prior = prior_term, penalty, bounds = fit_bounds
            )
            θu_new, builtin_stats_state = _saem_center_levels!(
                level_pairs, θu_new, dm, batch_infos, b_current, b_chains, last_chain_params, sample_store,
                ll_cache isa Vector ? ll_cache[1] : ll_cache, re_names, effective_n_chains, γ, builtin_stats_state
            )
            θu_new, builtin_stats_state = _saem_center_slopes!(
                slope_terms, θu_new, dm, batch_infos, b_current, b_chains, last_chain_params, sample_store,
                ll_cache isa Vector ? ll_cache[1] : ll_cache, re_names, effective_n_chains, γ, builtin_stats_state;
                prior = prior_term, penalty, bounds = fit_bounds, ctx = (; const_cache, ll_cache, serialization)
            )
            θt_full = transform(θu_new)
            for name in base_free_names
                setproperty!(θt_free, name, getproperty(θt_full, name))
            end
            θ_prev_new = copy(θt_free)
        end

        # closed-form targets are carried to the next iteration in θ_const_t
        (scale_now || !isempty(level_pairs) || !isempty(slope_terms)) && (θ_const_t = copy(θt_full))

        θ_full_vec = θt_full
        dθ_abs = _maxabsdiff(θ_full_vec, θ_prev_full)
        dθ_rel = dθ_abs / max(T0(1.0), _maxabs(θ_prev_full))
        dQ_abs = abs(Q_new - Q_prev)
        dQ_rel = dQ_abs / max(T0(1.0), abs(Q_prev))

        if score_on && !mstep_skipped
            push!(θ_past, collect(θ_full_vec))
            length(θ_past) > 4 * score_half && popfirst!(θ_past)
        end

        # Stopping test: drift between half-window means of the post-stabilization
        # trajectory (MC-noise robust, unlike successive differences).
        # The anneal_to_fixed prior changes Q until `anneal_iters`, so those iterates stay out.
        if _saem_past_stabilization_phase(iter, method.saem) && !anneal_was_active &&
                !(do_anneal && iter <= method.saem.anneal_iters)
            push!(θ_window, collect(θ_full_vec))
            push!(Q_window, Q_new)
            n_window += 1
            if length(θ_window) > conv_window
                popfirst!(θ_window)
                popfirst!(Q_window)
            end
        end
        window_full = length(θ_window) == conv_window
        passθ, driftθ, _ = window_full ?
            _half_window_test(
                θ_window, method.saem.atol_theta,
                method.saem.rtol_theta
            ) : (false, T0(NaN), one(T0))
        passQ, driftQ, _ = window_full ?
            _half_window_test(
                Q_window, method.saem.atol_Q,
                method.saem.rtol_Q
            ) : (false, T0(NaN), one(T0))
        pass_θ = passθ && !mstep_skipped
        pass_Q = passQ && !mstep_skipped

        if method.saem.store_diagnostics && iter % method.saem.diagnostics_every == 0
            push!(diag.θ_hist, copy(θt_full))
        end
        push!(diag.Q_hist, Q_new)
        push!(diag.dθ_abs, dθ_abs)
        push!(diag.dθ_rel, dθ_rel)
        push!(diag.dQ_abs, dQ_abs)
        push!(diag.dQ_rel, dQ_rel)
        push!(diag.drift_θ, driftθ)
        push!(diag.drift_Q, driftQ)
        push!(diag.gamma, T0(γ))
        push!(diag.batches, collect(updated))
        push!(diag.schedule_phase, sched_phase)
        push!(diag.n_chains_used, effective_n_chains)
        push!(diag.anneal_active, anneal_was_active)

        # _saem_obsLL is a full-data observed-likelihood sweep (one ODE solve per
        # individual for ODE models). Only evaluate it when something actually consumes
        # the value — the diagnostics history, the verbose log, or the progress bar —
        # and respect `obsLL_every` for the display consumers too (the bar/log re-show
        # the last computed value in between), so users can cut this extra full data
        # pass per iteration without disabling the progress display.
        store_obsLL_now = method.saem.store_obsLL && iter % method.saem.obsLL_every == 0
        display_obsLL_now = (method.saem.verbose || method.saem.progress) &&
            iter % method.saem.obsLL_every == 0
        need_obsLL = store_obsLL_now || display_obsLL_now
        if need_obsLL
            θu_obs = θu_new
            if sync_ll
                # the θ of the next E-step (θu_new up to the rounding of the transform)
                θt_next = ComponentArray(T0.(θ_const_t), axs_full)
                for name in base_free_names
                    setproperty!(θt_next, name, getproperty(θ_prev_new, name))
                end
                θu_obs = inv_transform(θt_next)
            end
            obsLL_display = T0(
                _saem_obsLL(
                    dm, batch_infos, θu_obs, const_cache, ll_cache, b_current;
                    serialization = serialization, dm_s = dm_s,
                    chain_states = sync_ll ? last_chain_params : nothing
                )
            )
        end
        obsLL_new = obsLL_display
        if store_obsLL_now
            push!(diag.obsLL_hist, obsLL_new)
        end
        if method.saem.verbose
            @info "SAEM iteration" iter = iter γ = γ Q = Q_new obsLL = obsLL_new dθ_abs = dθ_abs dθ_rel = dθ_rel dQ_abs = dQ_abs dQ_rel = dQ_rel drift_θ = driftθ drift_Q = driftQ
        end
        ProgressMeter.next!(
            progress;
            showvalues = [(:iter, iter), (:gamma, γ), (:Q, Q_new), (:obsLL, obsLL_new)]
        )

        θ_prev = θ_prev_new
        θ_prev_full = θ_full_vec
        Q_prev = Q_new

        param_streak = pass_θ ? param_streak + 1 : 0
        q_streak = pass_Q ? q_streak + 1 : 0
        if terminal_j > 0
            terminal_left -= 1
            terminal_left == 0 && break
            terminal_j += 1
            continue
        end
        passed = param_streak >= method.saem.consecutive_params &&
            q_streak >= method.saem.consecutive_params
        # Iterates can be too correlated for the drift test: at the end of the stabilization phase
        # and after 1, 2, 4, ... half windows the short check can end the fit as well.
        if !passed && score_on && n_window == score_next
            score_next = max(score_half, 2 * score_next)
            if γ > 0 && !mstep_skipped && iter + score_terminal < method.saem.maxiters &&
                    length(θ_past) == 4 * score_half &&
                    allequal(isinf.(v) for v in last(θ_past, score_half))     # one infinite iterate makes the mean infinite
                half_mean(w) = ComponentArray(sum(w) ./ score_half, axs_full)
                sc_r = _saem_score_check(
                    score_st, half_mean(last(θ_past, score_half)), louis_names, inv_transform, fit_bounds.lb, fit_bounds.ub, dm, dm_s,
                    batch_infos, const_cache, method.saem.sampler, tkwargs, batch_rngs, re_names,
                    last_chain_params, effective_n_chains, serialization, iter; offset = score_offset
                )
                sc = sc_r.sc
                # Monte Carlo error and an indefinite information can change at a later check.
                score_on = score_usable = sc_r.outcome in (:ok, :mc_error, :indefinite)
                # A fit that was far from this maximum three half windows before moves slowly, and
                # the terminal phase would freeze it on the way.
                x_past = Vector{Float64}(collect(half_mean(first(θ_past, score_half))[louis_names]))
                passed = _saem_score_passed(sc, spread_level) &&
                    maximum(_saem_score_at(sc, x_past).distance) <= _SAEM_SCORE_PAST_TOL
                passed && (score_stop = sc)
                push!(score_checks, _saem_score_record(iter, sc_r, passed))
            end
        end
        if passed
            converged = true
            # A test can pass while γ is still large (0.5-0.9 by default), where the
            # iterate carries about twice the Monte Carlo error of the full schedule: finish
            # with γ_j = 1/j (j from ⌈1/γ⌉, so the step does not grow) for up to
            # `convergence_window` iterations.
            # γ = 0 or 1/γ beyond Int: θ is frozen, no terminal phase
            1 / γ < 2.0^62 || break
            terminal_j = ceil(Int, 1 / γ)
            terminal_left = score_stop === nothing ? conv_window : score_terminal
        end
    end
    ProgressMeter.finish!(progress)

    θ_hat_t_free = θ_prev isa ComponentArray ? θ_prev : ComponentArray(θ_prev, axs_free)
    # an all-closed-form fit leaves θ_hat_t_free empty, whose eltype is Float32 (#421)
    θ_hat_t = ComponentArray(promote_type(eltype(θ_hat_t_free), Float64).(θ_const_t), axs_full)
    for name in base_free_names
        setproperty!(θ_hat_t, name, getproperty(θ_hat_t_free, name))
    end
    θ_hat_u = inv_transform(θ_hat_t)

    # user statistics may hold a parameter or replace the objective
    finish = method.saem.laplace_finish && !do_anneal && method.saem.suffstats === nothing &&
        _em_finish_applies(dm, method.saem.update_schedule, length(θ_hat_t[louis_names]), θ_hat_u) ?
        _em_laplace_finish(
            dm, θ_hat_u, ll_cache, "SAEM"; lb = method.lb, ub = method.ub, constants, constants_re = fixed_maps, penalty,
            extra_objective = fit_extra, ode_args, ode_kwargs, serialization, seed = rand(rng, 1:typemax(Int)),
            # the limits of the last iteration
            floor = θ -> _saem_apply_var_lb(
                do_sa_anneal ? _saem_apply_sa_anneal_clamp(
                    θ, sa_anneal_targets_eff, sa_anneal_initial_vals, length(diag.Q_hist), sa_anneal_iters_eff,
                    method.saem.sa_anneal_alpha, method.saem.sa_anneal_schedule, fe
                ) : θ, var_lb_targets, var_lb_eff
            )
        ) : nothing
    # The moments that `:online` averaged and the last draws belong to the estimate before the finish.
    finish_moved = finish !== nothing && finish.accepted
    louis_mode = finish_moved && method.saem.louis === :online ? :deferred : method.saem.louis
    louis_burn = finish_moved ? _LOUIS_BURN : 0
    if finish !== nothing && finish.accepted
        θ_hat_u = finish.θ
        θ_hat_t = transform(θ_hat_u)
        sample_store.len > 0 && (
            Q_prev = _saem_Q(
                dm, batch_infos, θ_hat_u, const_cache, ll_cache, sample_store;
                serialization = serialization, q_cache = q_cache
            )
        )
    end

    louis_coords = _flat_names_for_free(fe, louis_names)
    louis_deferred = nothing
    louis_note = if louis_status === :ok && louis_mode === :deferred
        louis_deferred = _LouisDeferred(
            (;
                map = louis_map, names = copy(louis_names), batch_rngs = deepcopy(batch_rngs),
                chains = deepcopy(last_chain_params), nc = effective_n_chains, iter = length(diag.Q_hist),
                tkwargs = tkwargs, constants_re = fixed_maps, penalty = penalty, extra_objective = fit_extra,
                ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization, check = louis_check, burn = louis_burn,
            )
        )
        _louis_note(:deferred)
    elseif louis_st === nothing
        _louis_note(louis_status)
    elseif method.saem.louis === :posterior
        _louis_reset!(louis_st)   # used by the checks during the fit
        _saem_louis_postfit!(
            louis_st, dm, dm_s, batch_infos, θ_hat_u,
            Vector{Float64}(collect(θ_hat_t[louis_names])), const_cache,
            method.saem.sampler, tkwargs, batch_rngs, re_names, true,
            last_chain_params, effective_n_chains, serialization,
            method.saem.louis_draws, length(diag.Q_hist); burn = louis_burn
        )
        _louis_curvature(
            _louis_finish(louis_st, dm, batch_infos, louis_coords; check = louis_check),
            dm, louis_st.map, Vector{Float64}(collect(θ_hat_t[louis_names]));
            constants_re = fixed_maps, penalty = penalty, extra_objective = fit_extra,
            ode_args = ode_args, ode_kwargs = ode_kwargs, serialization = serialization
        )
    else
        _louis_finish(louis_st, dm, batch_infos, louis_coords; min_n = _LOUIS_MIN_ITERS, check = louis_check)
    end

    # The check uses all batches, not those of the last iteration.
    _schedule_batches!(q_cache.batches_buf, _full_schedule(method.saem.update_schedule), length(batch_infos), 0, rng)
    at_limit = _em_at_limit("SAEM", fe, θ_hat_t, louis_names)
    score_check = if score_st === nothing
        nothing
    elseif method.saem.louis === :posterior && !minibatch && isempty(at_limit)
        sc = louis_note.status !== :ok ? nothing : _saem_score_distance(
                louis_st, louis_note.A, dm, batch_infos, Vector{Float64}(collect(θ_hat_t[louis_names])),
                collect(fit_bounds.lb[louis_names]), collect(fit_bounds.ub[louis_names]);
                offset = score_offset
            )
        ls = louis_note.status
        sc_outcome = ls === :ok ? (sc === nothing ? :not_finite : :ok) : ls === :nonfinite ? :not_finite :
            ls === :too_few_iterations ? :no_draws : :indefinite
        push!(score_checks, _saem_score_record(length(diag.Q_hist), (; outcome = sc_outcome, draws = method.saem.louis_draws), _saem_score_passed(sc, spread_level)))
        sc
    else
        # the short check that ended the fit also gives the distance of the final estimate
        args = (
            score_st, θ_hat_t, louis_names, inv_transform, fit_bounds.lb, fit_bounds.ub, dm, dm_s,
            batch_infos, const_cache, method.saem.sampler, tkwargs, batch_rngs, re_names,
            last_chain_params, effective_n_chains, serialization, length(diag.Q_hist),
        )
        sc = if score_stop !== nothing
            sc_s = _saem_score_at(score_stop, Vector{Float64}(collect(θ_hat_t[louis_names])))
            # no new draws
            push!(score_checks, _saem_score_record(args[end], (; outcome = :ok, draws = 0), _saem_score_passed(sc_s, spread_level)))
            sc_s
        elseif score_usable
            sc_r = _saem_score_check(args...; offset = score_offset, retries = true, burn = louis_burn)
            push!(score_checks, _saem_score_record(args[end], sc_r, _saem_score_passed(sc_r.sc, spread_level)))
            sc_r.sc
        end
        # the drift tests are not sufficient there, so a check that is accurate enough decides
        if spread_level == 0 || _saem_score_passed(sc, spread_level)
            sc
        else
            sc_r = _saem_score_check(args...; offset = score_offset, draws = method.saem.louis_draws, burn = louis_burn)
            push!(score_checks, _saem_score_record(args[end], sc_r, _saem_score_passed(sc_r.sc, spread_level)))
            sc_r.sc
        end
    end
    limit_fails = _em_limit_fails("SAEM", fe, θ_hat_t, θ_hat_u, louis_names) do θ
        _saem_Q_current(dm, batch_infos, θ, const_cache, ll_cache, b_chains, effective_n_chains; serialization) -
            _em_offset(penalty, fit_extra)(θ)
    end
    window_converged = converged && isempty(limit_fails)
    # The noise of small batches passes the stopping test far from the maximum, so only the check counts.
    converged = isempty(limit_fails) && _saem_score_converged(window_converged, score_check, spread_level) && !(minibatch && score_check === nothing)
    no_check = score_st !== nothing ? "the score check at the estimate gave no result" : "there is no score check " *
        (do_anneal ? "under `anneal_to_fixed`" : score_short ? "with `louis = false`" : "with more than $(_SAEM_SCORE_MAX_COORDS) free coordinates")
    # Laplace also stops where the spread of a random effect is stuck near zero. `spread_level` is not known without a check.
    finish_level = finish === nothing ? 0 : _em_at_floor(θ_hat_u, var_lb_targets, var_lb_eff) ? 2 :
        score_st !== nothing ? spread_level : _saem_spread_level(dm, θ0_u, louis_names, scale_st, keys(anneal_initial_sds))
    if finish !== nothing && finish.converged && finish_level == 0 && isempty(limit_fails)
        converged = true
    elseif window_converged && !converged && minibatch && score_check === nothing
        @warn "SAEM: with mini-batches the stopping test alone does not show convergence, and $(no_check). The fit is marked as not converged; to confirm it, start a full-data fit at this estimate."
    elseif window_converged && !converged && (score_check === nothing || spread_level == 2)
        @warn "SAEM: the iterates passed the stopping test, but this does not show convergence here: the spread of a random effect $(spread_level == 2 ? "has no scale step" : "is only partly covered by the scale step"), and the score and information at the estimate do not confirm a maximum. The fit is marked as not converged; compare with a larger start value of the spread, more chains or another estimator."
    elseif window_converged && !converged
        d, k = findmax(score_check.distance)
        @warn "SAEM: the iterates passed the stopping test, but the score at the estimate puts $(louis_coords[k]) about $(round(d; sigdigits = 2)) standard errors from the maximum of the likelihood. The fit is marked as not converged; raise maxiters or start from this estimate."
    end

    not_converged = String[]   # why `converged` is false
    if !converged
        finish === nothing || push!(
            not_converged, finish.converged ?
                "the final Laplace fit does not count: a standard deviation is at its lower limit or has no full scale step" : finish.why
        )
        isempty(limit_fails) || push!(not_converged, "$(join(limit_fails, ", ")) stands at a limit of its scale, but the likelihood rises away from it")
        window_converged || !isempty(limit_fails) || push!(not_converged, "the stopping test did not pass within maxiters")
        minibatch && score_check === nothing && push!(not_converged, "a mini-batch fit needs the score check at the estimate, but $(no_check)")
        k_fail = findlast(c -> c.outcome !== :ok_pass, score_checks)
        if score_check !== nothing
            push!(not_converged, "the score check puts the estimate up to $(round(maximum(score_check.distance; init = 0.0); sigdigits = 2)) standard errors from the maximum (Monte Carlo sd up to $(round(maximum(score_check.mc_sd; init = 0.0); sigdigits = 2)))")
        elseif k_fail !== nothing
            push!(not_converged, "score check at iteration $(score_checks[k_fail].iter): $(score_checks[k_fail].outcome)")
        end
    end

    closed_form_used = closed_form_builtin_used || closed_form_custom_used
    closed_form_sources = Symbol[]
    closed_form_builtin_used && push!(closed_form_sources, :builtin_stats)
    closed_form_custom_used && push!(closed_form_sources, :custom_mstep_closed_form)
    mstep_mode = closed_form_used ? (numeric_mstep_used ? :hybrid : :closed_form_only) :
        :numeric_only
    notes = _em_map_notes(
        method, fe, θ_hat_u, (
            diagnostics = diag,
            closed_form_mstep_used = closed_form_used,
            closed_form_mstep_mode = mstep_mode,
            closed_form_mstep_sources = Tuple(closed_form_sources),
            builtin_stats_mode_requested = method.saem.builtin_stats,
            builtin_stats_mode_effective = builtin_stats_mode,
            builtin_stats_closed_form_eligibility = builtin_cf_elig,
            anneal_to_fixed = method.saem.anneal_to_fixed,
            # stride of `diagnostics.θ_hist` (kept so reloaded fits can plot EM trajectories)
            diagnostics_every = method.saem.diagnostics_every,
            louis = louis_note,
            louis_deferred = louis_deferred,
            score_check = score_check === nothing ? nothing :
                (; coords = louis_coords, score_check.distance, score_check.mc_sd),
            score_checks = score_checks,
            laplace_finish = _em_finish_note(finish),
            not_converged = not_converged,
            at_limit = at_limit,
        )
    )
    # A non-finite Q means the E-step's sample landed where the model cannot be evaluated.
    # Report it as-is: substituting an earlier finite Q would pair an objective from one
    # iteration with the parameters of another (the closed-form M-step keeps updating θ
    # even while Q is non-finite), and callers such as Multistart rely on a non-finite
    # objective to rank such a run last. The count below says how often it happened.
    n_nonfinite_Q = count(!isfinite, diag.Q_hist)
    summary = FitSummary(
        Q_prev, converged,
        FitParameters(θ_hat_t, θ_hat_u),
        notes
    )
    diagnostics = FitDiagnostics(
        (;), (optimizer = method.optimizer,),
        (
            saem_iters = length(diag.Q_hist),
            n_nonfinite_Q = n_nonfinite_Q,
            dθ_abs = diag.dθ_abs[end], dQ_abs = diag.dQ_abs[end],
            drift_θ = diag.drift_θ[end], drift_Q = diag.drift_Q[end],
            gamma = diag.gamma,
            schedule_phase = diag.schedule_phase,
            n_chains_used = diag.n_chains_used,
            anneal_active = diag.anneal_active,
            obsLL_hist = diag.obsLL_hist,
        ),
        notes
    )
    ebe = EBEOptions(
        method.saem.ebe_optimizer, method.saem.ebe_optim_kwargs, method.saem.ebe_adtype,
        method.saem.ebe_grad_tol, method.saem.ebe_multistart_n, method.saem.ebe_multistart_k,
        method.saem.ebe_multistart_max_rounds, method.saem.ebe_multistart_sampling
    )
    ebe_fixed_maps = _saem_anneal_constants_re(
        dm, θ_hat_u, method.saem.anneal_to_fixed,
        fixed_maps
    )
    last_b_candidates = [
        isempty(b_chains[bi]) ? Matrix{Float64}(undef, 0, 0) :
            hcat(b_chains[bi]...)
            for bi in eachindex(batch_infos)
    ]
    if store_eb_modes && !isempty(method.saem.anneal_to_fixed)
        # pinning the annealed levels re-batches the EBE pass (#540)
        _, ebe_batch_infos, _ = _build_re_batch_infos(dm_s, ebe_fixed_maps)
        last_b_candidates = _remap_batch_candidates(
            dm_s, batch_infos, last_b_candidates, ebe_batch_infos
        )
    end
    eb_modes = store_eb_modes ?
        _compute_bstars(
            dm_s, θ_hat_u, ebe_fixed_maps, ll_cache, ebe, rng;
            rescue = method.saem.ebe_rescue,
            progress = method.saem.progress,
            progress_desc = "SAEM Final EBE",
            mcmc_candidates_by_batch = last_b_candidates
        )[1] : nothing
    result = SAEMResult(nothing, Q_prev, length(diag.Q_hist), nothing, notes, eb_modes)
    res = FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, args,
        _with_data_fingerprint(merge(fit_kwargs, (; fit_bounds = fit_bounds)), dm, store_data_model)
    )
    if eb_modes !== nothing
        sched = method.saem.update_schedule
        sched isa _ScaledEMSchedule && (sched.w .= sched.base)   # not the weights of the last mini-batch
        _saem_warn_unsupported_re(res, dm, method.saem.anneal_to_fixed)
    end
    return res
end

# The SD itself is no criterion: SAEM approaches an estimate of zero slowly and stops at a small
# positive value, and what counts as small depends on the scale of the random effect.
const _SAEM_UNSUPPORTED_SHRINKAGE = 0.9

@once function _saem_warn_unsupported_re(res::FitResult, dm::DataModel, annealed)
    # warns about each random effect it skips (multivariate, no analytic SD)
    residuals = with_logger(() -> _shrinkage_residuals(res, dm, NamedTuple()), NullLogger())
    for (re, (etas, sigmas)) in residuals
        z = etas ./ sigmas
        shrinkage = 1 - std(z)
        # A mean held far from all modes gives a large SD, and so also a large shrinkage.
        (re in annealed || !(shrinkage > _SAEM_UNSUPPORTED_SHRINKAGE && abs(mean(z)) < 0.5)) && continue
        @warn "SAEM: the data do not support the random effect $re: all its modes sit near the population mean (shrinkage $(round(100 * shrinkage; digits = 1)) %). It could be dropped from the model."
    end
    return nothing
end

function _with_eb_modes(result::SAEMResult, eb_modes)
    return SAEMResult(
        result.solution, result.objective, result.iterations,
        result.raw, result.notes, eb_modes
    )
end

# ---------------------------------------------------------------------------
# Laplace finish
#
# Monte Carlo noise leaves the estimate short of the maximum along flat directions. A Laplace fit from
# there climbs the rest. Its marginal likelihood is an approximation, so its estimate is kept only if the
# likelihood sampled with the same draws at both estimates is not lower.
# ---------------------------------------------------------------------------
const _FINISH_MAX_PARAMS = 200    # free coordinates; above, a Laplace fit costs more than the EM fit
const _FINISH_CONV_TOL = 1.0      # -2 log-likelihood by which a rejected Laplace estimate may be worse for the flag

# Laplace needs all data and is poor where a person has several modes (mixtures of random effects). Conditional-likelihood
# weights change the objective of EM (see the SAEM docs). For simplex-valued effects the sampler can miss the posterior.
_em_finish_applies(dm::DataModel, schedule, n_free::Int, θ) =
    schedule === :all && dm.likelihood_weights === nothing && n_free <= _FINISH_MAX_PARAMS && !_has_simplex_re(dm) &&
    !any(d -> d isa Distributions.AbstractMixtureModel, values(_saem_mixture_dists(dm, θ)))

# Whether an estimated spread is at the lower limit `lb`.
_em_at_floor(θ, targets, lb) = any(s -> any(<=(lb * (1 + 1.0e-8)), getproperty(θ, s)), targets)

_em_finish_note(::Nothing) = nothing
_em_finish_note(f) = (; f.accepted, f.converged, f.m2ll_em, f.m2ll_laplace)

function _em_laplace_finish(
        dm::DataModel, θ_em::ComponentArray, ll_cache, label::String; lb, ub, constants, constants_re, penalty,
        extra_objective, ode_args, ode_kwargs, serialization, seed::Int, floor = identity
    )
    function sampled(θ)
        offset = -_penalty_value(θ, penalty) - (extra_objective === nothing ? 0.0 : extra_objective(θ))
        return -2 * _marginal_value(_marginal_is(dm, θ; constants_re, ll_cache, offset, seed))
    end
    # everything that calls the model stands in the block: an error here must not lose the finished fit
    lap, θ_lap, m2ll_em, m2ll_laplace = try
        res = _fit_model(
            dm, Laplace(; lb, ub); theta_0_untransformed = ComponentArray(Float64.(θ_em), getaxes(θ_em)), constants,
            constants_re, penalty, extra_objective, ode_args, ode_kwargs, serialization,
            rng = Random.Xoshiro(seed), store_data_model = false
        )
        θ = floor(get_params(res; scale = :untransformed))
        res, θ, sampled(θ_em), sampled(θ)
    catch err
        err isa InterruptException && rethrow()
        msg = first(sprint(showerror, err), 300)
        @warn "$label: the final Laplace fit or its check failed, so the $label estimate is kept and its convergence is judged without it. $msg"
        return nothing
    end
    d = m2ll_laplace - m2ll_em
    accepted = d <= 0
    near = get_converged(lap) && d <= _FINISH_CONV_TOL
    why = near ? "" : get_converged(lap) ?
        "the final Laplace fit ended $(round(d; sigdigits = 2)) above the $label estimate in -2 log-likelihood" :
        "the final Laplace fit did not converge"
    return (; θ = accepted ? θ_lap : θ_em, accepted, converged = near, m2ll_em, m2ll_laplace, why)
end
