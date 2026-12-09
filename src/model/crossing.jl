export crossing_time
export crossing_rootval

# ============================================================================
# Threshold-crossing (first-passage / time-to-event) support for @formulas, via
# solver-native event detection (a DiscreteCallback that locates the root in the step).
#
# Declared as deterministic nodes:
#
#     tstar   = crossing_time(:state, :threshold; tmax = T)
#     rootval = crossing_rootval(:state, :threshold; tmax = T)
#
# where `:state` is an ODE state and `:threshold` is an in-scope symbol (a fixed
# effect or a preDifferentialEquation variable) giving the crossing level.
# `crossing_time` is the first time `state(t)` crosses `threshold` (detected DURING
# integration — no dense solution, one event detection per solve; `tmax`, optional,
# is returned when no crossing occurs by `tmax`, defaulting to the individual's final
# integration time). `crossing_rootval` is the AMICI-style rootvalue: `0` when the
# state crosses by the horizon h = min(tmax, t_end), else `state(h) − threshold`. Pairing
# `zt ~ Normal(tstar, σ)` with `rz ~ Normal(rootval, σ)` reproduces MEMOIR's
# time-to-event likelihood term-for-term and keeps a gradient for non-crossing cells.
#
# Parameter sensitivity is exact under ForwardDiff (the callback root runs on dual
# numbers). Only models that declare a crossing take the event path (see
# `_ll_solve_de`); every other model is unaffected.
# ============================================================================

struct CrossingSpec
    name::Symbol        # deterministic-node name holding the crossing value
    state::Symbol       # ODE state whose crossing is detected
    threshold::Symbol   # in-scope symbol (fixed effect or preDE var) = crossing level
    tmax::Any           # Float64 horizon, or `nothing` (use the individual's tspan end)
    kind::Symbol        # :time (crossing time) or :rootval (root value at the horizon)
end

# Markers recognized and rewritten by @formulas; never actually invoked at runtime.
"""
    crossing_time(:state, :threshold; tmax = T)

First time the ODE state `state` crosses the level `threshold`. Usable only as a
deterministic node inside `@formulas`, e.g. `tc = crossing_time(:x, :thr; tmax = 24.0)`,
whose value can then enter an outcome distribution such as `zt ~ Normal(tc, σ)`.

- `:state` names a state of `@DifferentialEquation`; `:threshold` names a fixed effect or
  a `@preDifferentialEquation` variable that gives the level.
- The crossing is direction-agnostic: the first sign change of `state(t) - threshold`,
  upwards or downwards. A state that starts exactly on the level has crossed at `t0`.
- `tmax` (optional) defaults to the end of the individual's integration span. If the
  state has not crossed by `min(tmax, t_end)`, the node returns `tmax`.
- Detection runs during integration and locates the root on the solver's step interpolant;
  the result is exact under ForwardDiff. Within one solver step only a single interior
  extremum is examined, so two crossings and a return inside one step can be missed.

See also [`crossing_rootval`](@ref).
"""
function crossing_time(args...; kwargs...)
    error(
        "`crossing_time` may only be used as a deterministic node inside @formulas, " *
            "e.g. `tstar = crossing_time(:state, :threshold; tmax = T)`."
    )
end

"""
    crossing_rootval(:state, :threshold; tmax = T)

Root value of a threshold crossing, for a time-to-event likelihood that keeps a gradient
when the event is not observed. Usable only as a deterministic node inside `@formulas`,
e.g. `rv = crossing_rootval(:x, :thr)` paired with `rz ~ Normal(rv, σ)`.

The arguments are as in [`crossing_time`](@ref). The value is `0` if the state crosses
the level by the horizon `h = min(tmax, t_end)` (including a start exactly on the
level), and `state(h) - threshold` otherwise.
"""
function crossing_rootval(args...; kwargs...)
    error(
        "`crossing_rootval` may only be used as a deterministic node inside @formulas, " *
            "e.g. `rootval = crossing_rootval(:state, :threshold; tmax = T)`."
    )
end

get_formulas_crossings(f) = f.ir.crossings

# Resolve the crossing level from the current parameters: a fixed effect or a
# preDifferentialEquation output (both may be dual-typed under ForwardDiff).
@inline function _crossing_threshold(sym::Symbol, θ, pre)
    if hasproperty(θ, sym)
        return getproperty(θ, sym)
    elseif pre !== nothing && hasproperty(pre, sym)
        return getproperty(pre, sym)
    else
        error(
            "crossing_time threshold `$(sym)` was not found among the fixed effects " *
                "or preDifferentialEquation variables."
        )
    end
end

# Callback condition/affect as callable structs (functors) with concretely-typed
# fields — type-stable and inlinable in the integration loop.
#
# Detection uses a DiscreteCallback (checked after each accepted step), NOT a
# ContinuousCallback. A ContinuousCallback repositions the integrator onto the root
# via `change_t_via_interpolation!`, which (a) throws "interpolant only works between
# tprev and t" at step boundaries and (b) couples the result to the observation
# `saveat` grid. The DiscreteCallback never repositions: on the step where the state
# first crosses the level it locates the crossing time WITHIN that step from the
# step's own interpolant (always live during integration — no dense solution, sparse
# `saveat` preserved) and records it. Result is grid-independent and, under
# ForwardDiff, exact: after bisecting on the primal to the root `troot`, the
# implicit-function-theorem Newton step `t1 = troot - g/ġ` (g = state−level,
# ġ = d(state)/dt) carries the exact first-order sensitivity dt*/dθ = −(∂g/∂θ)/(∂g/∂t),
# and further steps at the dual time make the higher-order sensitivities (nested duals of
# the Laplace/FOCEI gradients and Wald Hessians) exact as well (`_crossing_newton2`).
struct _CrossingCondition{C}
    idx::Int                       # ODE state index
    c::C                           # crossing level (Real or ForwardDiff.Dual)
    fired::Base.RefValue{Bool}     # record only the first passage
    below::Base.RefValue{Bool}     # step-end side (`state < level`), read by `_CrossingJump`
end
_CrossingCondition(idx::Int, c, fired::Base.RefValue{Bool}) = _CrossingCondition(idx, c, fired, Ref(false))
@inline function (cc::_CrossingCondition)(u, t, integrator)
    cc.fired[] && return false
    idx = cc.idx
    cv = ForwardDiff.value(cc.c)
    gp = ForwardDiff.value(integrator.uprev[idx]) - cv      # residual at step start
    gn = ForwardDiff.value(u[idx]) - cv                     # residual at step end
    cc.below[] = gn < 0
    (gp < 0) != (gn < 0) && return true                     # sign change across the step
    gp == 0 && integrator.tprev == integrator.sol.prob.tspan[1] && return true  # starts on the level
    return _crossing_excursion(
        s -> ForwardDiff.value(integrator(s; idxs = idx)) - cv,
        s -> ForwardDiff.value(integrator(s, Val{1}; idxs = idx)),
        integrator.tprev, t, gp
    ) !== nothing
end

# Root of the primal residual `g` in [a, b] by bisection, given `g(a) = va`.
function _crossing_bisect(g, a, b, va)
    @inbounds for _ in 1:40
        m = 0.5 * (a + b)
        vm = g(m)
        if (vm < 0) == (va < 0)
            a = m
            va = vm
        else
            b = m
        end
    end
    return 0.5 * (a + b)
end

# Both ends of [a, b] on one side can still hide an excursion past the level (#482).
# Returns the interior extremum time if the slope turns towards the level and the extremum
# reaches it, else `nothing`. Only one extremum per interval is examined.
function _crossing_excursion(g, gdot, a, b, va)
    below = va < 0
    da = gdot(a)
    (below ? da > 0 : da < 0) || return nothing
    db = gdot(b)
    (below ? db < 0 : db > 0) || return nothing
    @inbounds for _ in 1:40                                 # bisection on the slope
        m = 0.5 * (a + b)
        if (gdot(m) > 0) == (da > 0)
            a = m
        else
            b = m
        end
    end
    tm = 0.5 * (a + b)
    return (g(tm) < 0) != below ? tm : nothing
end

struct _CrossingAffect{C, R}
    idx::Int
    c::C
    ref::R                         # Base.RefValue{T} receiving the crossing time
    fired::Base.RefValue{Bool}
end
@inline function (ca::_CrossingAffect)(integrator)
    idx = ca.idx
    c = ca.c
    cv = ForwardDiff.value(c)
    a = integrator.tprev
    b = integrator.t
    # a state starting exactly on the level has crossed at the step start (#482)
    if ForwardDiff.value(integrator.uprev[idx]) == cv
        ca.ref[] = oftype(ca.ref[], a)
        ca.fired[] = true
        return nothing
    end
    g = s -> ForwardDiff.value(integrator(s; idxs = idx)) - cv
    va = g(a)
    vb = g(b)
    if (vb < 0) == (va < 0)
        tm = _crossing_excursion(g, s -> ForwardDiff.value(integrator(s, Val{1}; idxs = idx)), a, b, va)
        # The interpolant does not bracket the sign change seen at the step ends: report
        # the step end, no IFT correction.
        if tm === nothing
            ca.ref[] = oftype(ca.ref[], b)
            ca.fired[] = true
            return nothing
        end
        b = tm
    end
    troot = _crossing_bisect(g, a, b, va)
    ca.ref[] = _crossing_newton2(t -> integrator(t; idxs = idx), t -> integrator(t, Val{1})[idx], troot, c)
    ca.fired[] = true
    return nothing
end

# Jump crossing: a dose or reset applied at the step end moved the state across the level.
# Runs after the event callback; `below` holds the pre-event side recorded by
# `_CrossingCondition`, which runs before it.
struct _CrossingJump{C}
    idx::Int
    c::C
    fired::Base.RefValue{Bool}
    below::Base.RefValue{Bool}
end
@inline function (cj::_CrossingJump)(u, t, integrator)
    cj.fired[] && return false
    return (ForwardDiff.value(u[cj.idx]) - ForwardDiff.value(cj.c) < 0) != cj.below[]
end

struct _CrossingJumpAffect{R}
    ref::R
    fired::Base.RefValue{Bool}
end
@inline function (ja::_CrossingJumpAffect)(integrator)
    ja.ref[] = oftype(ja.ref[], integrator.t)
    ja.fired[] = true
    return nothing
end

# Event callbacks of one crossing node. Order them as `CallbackSet(smooth, events, jump)`:
# `smooth` must see the pre-event state, since after a dose or reset the step interpolant
# no longer describes the trajectory before it.
function _crossing_callbacks(idx::Int, c, ref, fired::Base.RefValue{Bool})
    below = Ref(false)
    smooth = SciMLBase.DiscreteCallback(
        _CrossingCondition(idx, c, fired, below), _CrossingAffect(idx, c, ref, fired);
        save_positions = (false, false)
    )
    jump = SciMLBase.DiscreteCallback(
        _CrossingJump(idx, c, fired, below), _CrossingJumpAffect(ref, fired);
        save_positions = (false, false)
    )
    return smooth, jump
end

# Plotting/diagnostics re-solve without the crossing event callback, so the crossing
# nodes @formulas rewrites to `sol_accessors.<name>` are recovered here from the solved
# trajectory instead. `_crossing_time_from_sol` mirrors `_CrossingAffect` off a completed
# `sol`; `_sol_accessors_with_crossings` merges the values into the accessors.

# First-passage time of state `idx` past level `c`; returns `tmax` if never crossed.
function _crossing_time_from_sol(sol, idx::Int, c, tmax)
    cv = ForwardDiff.value(c)
    ts = sol.t
    n = length(ts)
    n < 2 && return oftype(0.5 * (ts[1] + ts[1]) - cv, tmax)
    g = s -> ForwardDiff.value(sol(s; idxs = idx)) - cv
    gdot = s -> ForwardDiff.value(sol(s, Val{1}; idxs = idx))
    va = ForwardDiff.value(sol.u[1][idx]) - cv
    va == 0 && return oftype(sol.u[1][idx] - c, ts[1])     # starts on the level
    a = ts[1]
    b = ts[1]
    found = false
    @inbounds for k in 2:n
        vk = ForwardDiff.value(sol.u[k][idx]) - cv
        if (va < 0) != (vk < 0)                             # first sign change across saved steps
            a = ts[k - 1]
            b = ts[k]
            found = true
            break
        elseif ts[k] > ts[k - 1]
            tm = _crossing_excursion(g, gdot, ts[k - 1], ts[k], va)
            if tm !== nothing
                a = ts[k - 1]
                b = tm
                found = true
                break
            end
        end
        va = vk
    end
    found || return oftype(0.5 * (ts[1] + ts[1]) - cv, tmax)
    va = g(a)
    vb = g(b)
    # Same rule as `_CrossingAffect`: a sign change the smooth interpolant does not
    # bracket (a duplicated `sol.t` entry) is a jump at `b`.
    if b <= a || (vb < 0) == (va < 0)
        return oftype(sol.u[1][idx] - c, b)
    end
    troot = _crossing_bisect(g, a, b, va)
    return _crossing_newton2(t -> sol(t; idxs = idx), t -> sol(t, Val{1})[idx], troot, c)
end

# Crossing time with exact dual sensitivities from the primal root `troot` of x(t) = c:
# Newton steps on the step interpolant, from the second on at the dual time. Each step doubles
# the order to which the derivatives are exact: one step gives first derivatives only, two
# give up to third order (Laplace/FOCEI gradients, nested duals), three up to seventh, used
# from four nested dual layers on (GHQuadrature Wald Hessian, #634).
function _crossing_newton2(x, xdot, troot, c)
    g = x(troot) - c                                        # dual residual at the primal root
    gdot = xdot(troot)
    abs(ForwardDiff.value(gdot)) > 0 || return oftype(g, troot)
    t1 = troot - g / gdot
    t2 = t1 - (x(t1) - c) / xdot(t1)
    _newton_lifts(typeof(t2)) >= 4 || return t2
    return t2 - (x(t2) - c) / xdot(t2)
end

# AMICI-style rootvalue: 0 if the state crossed level `c` at `tcross <= h`, else
# `state(h) − c` (the shortfall) at the horizon `h = min(tmax, t_end)`. Carries the dual
# sensitivity of the state; zero (with zero gradient) once the state has crossed.
function _crossing_rootval(sol, idx::Int, c, h, tcross)
    r = _de_state_at(sol, idx, min(h, sol.t[end])) - c
    return tcross <= h ? zero(r) : r
end

# A crossing after the horizon `h` counts as not crossed (as in `crossing_rootval`), so
# `tmax` is returned.
_crossing_capped(t, tmax, h = tmax) = t <= h ? t : oftype(t, tmax)

_crossing_horizon(spec, tend) = spec.tmax === nothing ? tend : min(spec.tmax, tend)

# Accessors for plotting, with any crossing node values (time or rootvalue) merged in
# (no-op when the model declares no crossings). `tend`: the end of the individual's span.
# An output-path solve can run past it (formula times after the span end, #567); the node
# values keep the horizon of the likelihood, `min(tmax, tend)`.
function _sol_accessors_with_crossings(model, sol, compiled, θ, η, const_cov; tend)
    # contexts rebuilt for a cached solution carry no state layout yet
    if !haskey(compiled, :states)
        compiled = _de_with_states(compiled, _de_states_at(model, θ, η, const_cov))
    end
    acc = get_de_accessors_builder(model.de.de)(sol, compiled)
    crossings = get_formulas_crossings(model.formulas.formulas)
    isempty(crossings) && return acc
    pre = calculate_prede(model, θ, η, const_cov)
    state_names = get_de_states(model.de.de)
    names = ntuple(k -> crossings[k].name, length(crossings))
    vals = ntuple(length(crossings)) do k
        spec = crossings[k]
        sidx = _de_flat_state_index(_de_states(compiled), state_names, spec.state)
        c = _crossing_threshold(spec.threshold, θ, pre)
        te = min(sol.t[end], tend)
        h = _crossing_horizon(spec, te)
        if spec.kind === :rootval
            _crossing_rootval(sol, sidx, c, h, _crossing_time_from_sol(sol, sidx, c, Inf))
        else
            tmax = spec.tmax === nothing ? te : spec.tmax
            _crossing_capped(_crossing_time_from_sol(sol, sidx, c, tmax), tmax, h)
        end
    end
    return merge(acc, NamedTuple{names}(vals))
end
