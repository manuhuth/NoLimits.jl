export ClosedFormPlan

using Symbolics
import SciMLBase
import ForwardDiff
import Distributions

# ---------------------------------------------------------------------------
# Closed-form linear ODE fast path (Tier 0: diagonal, constant-coefficient A).
#
# When a `@DifferentialEquation` system is provably linear in its states with a
# diagonal, time-constant coefficient matrix and constant forcing, each state
# decouples to a scalar ODE `xᵢ' = aᵢ·xᵢ + bᵢ` with the elementary closed form
#     xᵢ(t) = exp(aᵢΔ)·xᵢ(0) + Δ·bᵢ·φ(aᵢ·Δ),   φ(z) = expm1(z)/z
# (equal to `exp(aᵢΔ)xᵢ(0) + (bᵢ/aᵢ)(exp(aᵢΔ)−1)`, with the aᵢ→0 limit built in).
# Scalar `exp` only: no matrix exponential, no eigendecomposition, no nested AD.
# ---------------------------------------------------------------------------

"""
    ClosedFormPlan

Result of the build-time symbolic analysis of a `@DifferentialEquation` block.
`eligible == true` means the system is constant-coefficient linear in its states
with constant forcing, so numerical integration can be replaced by a closed form.
`mode` records the family: `:diagonal` (decoupled — per-state scalar closed form),
`:bateman` (two-state sequential, e.g. 1-cmt oral — scalar Bateman form), `:linear`
(general/triangular constant `A` — dense matrix exponential), or `:none` when
ineligible. `:newton` is a whole system of three to eight states with real eigenvalues (scalar
Newton form). `n` is the number of states. `:diagonal`, `:bateman` and two-state `:linear`
use scalar formulas; `:linear` with three or more states uses the matrix exponential.
"""
struct ClosedFormPlan
    mode::Symbol
    eligible::Bool
    n::Int
    cf_states::Vector{Int}
end

const _NO_CLOSED_FORM = ClosedFormPlan(:none, false, 0, Int[])

@inline get_cf_mode(p::ClosedFormPlan) = p.mode
@inline is_cf_eligible(p::ClosedFormPlan) = p.eligible
@inline get_cf_n(p::ClosedFormPlan) = p.n
@inline get_cf_states(p::ClosedFormPlan) = p.cf_states

# Whole system solved in closed form (as opposed to a decoupled linear subset).
_cf_is_whole(p::ClosedFormPlan) = p.eligible && length(p.cf_states) == p.n

# `closed_form = :auto` keeps only whole systems with a scalar kernel: diagonal, Bateman, Newton
# form, and two-state `:linear` (`_cf_expv2`); larger matrix-exp systems stay numerical (#675).
_cf_auto_eligible(p::ClosedFormPlan) =
    _cf_is_whole(p) && (p.mode in (:diagonal, :bateman, :newton) || (p.mode === :linear && p.n == 2))

struct _NotClosedForm <: Exception end

# ---------------------------------------------------------------------------
# Symbolic eligibility proof (exact, over all parameter values).
# ---------------------------------------------------------------------------

mutable struct _CFCtx
    k::Int
end
# A fresh opaque symbolic constant standing in for a state/time-free coefficient
# (parameter, constant covariate, or any state-free subexpression).
_cf_fresh(ctx::_CFCtx) = (ctx.k += 1; Symbolics.variable(Symbol("_cf_c", ctx.k)))

function _cf_has(ex, pred::F) where {F}
    ex isa Symbol && return pred(ex)
    ex isa Expr || return false
    for a in ex.args
        _cf_has(a, pred) && return true
    end
    return false
end
_cf_has_state(ex, states::Set{Symbol}) = _cf_has(ex, s -> s in states)
_cf_has_t(ex) = _cf_has(ex, s -> s === :t || s === :ξ)

function _cf_apply_op(op::Symbol, args)
    op === :+ && return sum(args)
    op === :- && return length(args) == 1 ? -args[1] : args[1] - args[2]
    op === :* && return prod(args)
    op === :/ && return args[1] / args[2]
    op === :^ && return args[1]^args[2]
    throw(_NotClosedForm())
end

# Map a raw RHS `Expr` to a Symbolics expression in the state variables. Any
# maximal state-free subexpression collapses to a single opaque constant (or, if
# it depends on time, to a term carrying the time variable so time-dependence is
# detected). A state flowing through a non-arithmetic call, index, or property
# access cannot be proven linear ⇒ ineligible.
function _cf_to_sym(ex, states::Set{Symbol}, smap, tvar, ctx::_CFCtx)
    if !_cf_has_state(ex, states)
        return _cf_has_t(ex) ? _cf_fresh(ctx) * tvar : _cf_fresh(ctx)
    end
    if ex isa Symbol
        haskey(smap, ex) && return smap[ex]
        throw(_NotClosedForm())
    elseif ex isa Expr && ex.head === :call
        op = ex.args[1]
        op isa Symbol && op in (:+, :-, :*, :/, :^) ||
            throw(_NotClosedForm())
        return _cf_apply_op(
            op,
            [_cf_to_sym(a, states, smap, tvar, ctx) for a in ex.args[2:end]]
        )
    end
    throw(_NotClosedForm())
end

# Replace `signal(t)` calls in a state RHS with the signal's defining expression,
# so state-dependence flowing through a derived signal is analysed too.
function _cf_inline_signals(ex, signals::Set{Symbol}, defs, depth::Int)
    depth > 32 && throw(_NotClosedForm())
    ex isa Expr || return ex
    if ex.head === :call && length(ex.args) == 2 && ex.args[1] isa Symbol &&
            ex.args[1] in signals && (ex.args[2] === :t || ex.args[2] === :ξ)
        haskey(defs, ex.args[1]) || throw(_NotClosedForm())
        return _cf_inline_signals(defs[ex.args[1]], signals, defs, depth + 1)
    end
    return Expr(
        ex.head,
        (_cf_inline_signals(a, signals, defs, depth) for a in ex.args)...
    )
end

_cf_is_zero(e) = isequal(Symbolics.expand(e), 0)

function _cf_depends_on(e, svars, tvar)
    for v in Symbolics.get_variables(e)
        (
            isequal(v, Symbolics.value(tvar)) ||
                any(sv -> isequal(v, Symbolics.value(sv)), svars)
        ) && return true
    end
    return false
end

const _CLOSED_FORM_LOCK = ReentrantLock()

"""
    _detect_closed_form(model) -> ClosedFormPlan

Symbolically identify the largest subset of ODE states that forms a self-contained,
constant-coefficient linear system with constant forcing — i.e. states whose RHS is
linear with time-constant coefficients and references only other such states (no
nonlinear term, no time/dynamic-covariate dependence, no coupling to excluded
states). That subset (`cf_states`) is solvable in closed form independently; the
rest are integrated numerically. `mode` is `:diagonal` (the subset's coefficient
matrix is diagonal — scalar closed form) or `:linear` (general/triangular — matrix-
exponential action). `cf_states == 1:n` means the whole system is closed-form.
Anything untraceable is conservatively excluded (numerical is always correct).

Serialized: the Symbolics term caches this drives are process-wide and not thread-safe,
and racing them silently returns a wrong plan. Runs once per `DataModel`, sub-millisecond.
"""
_detect_closed_form(model) = @lock _CLOSED_FORM_LOCK _detect_closed_form_impl(model)

function _detect_closed_form_impl(model)
    de = get_de(model)
    de === nothing && return _NO_CLOSED_FORM
    # Crossing (time-to-event) models need solver-native event detection and
    # derivative interpolation on the trajectory, which the closed-form solution
    # object does not provide — keep them on the numerical path.
    isempty(get_formulas_crossings(get_formulas(model))) || return _NO_CLOSED_FORM
    states = get_de_states(de)
    n = length(states)
    n == 0 && return _NO_CLOSED_FORM
    # Element-wise derivatives `D(x[k]) ~ ...` declare a vector-valued state: closed
    # forms are scalar-per-state, so such systems stay numerical.
    _de_has_elementwise_lines(de) && return _NO_CLOSED_FORM
    any(_de_compares_time, get_de_lines(de)) && return _NO_CLOSED_FORM
    # a dynamic covariate with constant interpolation is constant between its change points
    steps = Symbol[
        k for (k, p) in Base.pairs(get_covariates(model).params)
            if p isa DynamicCovariate && p.interpolation === DataInterpolations.ConstantInterpolation
    ]
    return _cf_plan(states, get_de_lines(de), get_de_signals(de), steps)
end

# The symbolic part of `_detect_closed_form_impl`, on model-independent argument types
# (`Vector{Symbol}`, `Vector{Expr}`, `Vector{Symbol}`) so that its compiled code, and the
# Symbolics code it reaches, can be cached in the package image (src/precompile.jl, #408).
# Callers hold `_CLOSED_FORM_LOCK`.
function _cf_plan(states::Vector{Symbol}, lines::Vector{Expr}, signals::Vector{Symbol}, steps::Vector{Symbol} = Symbol[])
    n = length(states)
    try
        state_rhs = Dict{Symbol, Any}()
        signal_defs = Dict{Symbol, Any}()
        for ln in lines
            if ln isa Expr && ln.head === :call && ln.args[1] === :~
                state_rhs[ln.args[2].args[2]] = ln.args[3]
            elseif ln isa Expr && ln.head === :(=)
                signal_defs[ln.args[1].args[1]] = ln.args[2]
            end
        end
        for w in steps
            signal_defs[w] = Symbol("_cf_step_", w)
        end
        signalset = Set(vcat(signals, steps))
        stateset = Set(states)
        Symbolics.@variables _t_cf
        svars = [Symbolics.variable(Symbol("_cf_x", i)) for i in 1:n]
        smap = Dict(states[i] => svars[i] for i in 1:n)
        subs = Dict(svars[i] => 0 for i in 1:n)
        # Per-state: is the RHS linear with time-constant coefficients and constant
        # forcing? If so record its state dependencies (which svars it uses).
        candidate = falses(n)
        deps = [Int[] for _ in 1:n]
        syms = Vector{Any}(nothing, n)
        for i in 1:n
            haskey(state_rhs, states[i]) || continue
            try
                ctx = _CFCtx(0)
                ex = _cf_inline_signals(state_rhs[states[i]], signalset, signal_defs, 0)
                si = _cf_to_sym(ex, stateset, smap, _t_cf, ctx)
                ok = true
                d = Int[]
                for j in 1:n
                    c = Symbolics.derivative(si, svars[j])
                    _cf_depends_on(c, svars, _t_cf) && (ok = false; break)  # nonlinear/time-varying coeff
                    _cf_is_zero(c) || push!(d, j)
                end
                ok || continue
                _cf_depends_on(Symbolics.substitute(si, subs), svars, _t_cf) && continue  # time-varying forcing
                candidate[i] = true
                deps[i] = d
                syms[i] = si
            catch e
                e isa _NotClosedForm || rethrow(e)
            end
        end
        # Largest self-contained block: drop any candidate that depends on a
        # non-candidate, to a fixpoint.
        inblock = copy(candidate)
        changed = true
        while changed
            changed = false
            for i in 1:n
                inblock[i] || continue
                if any(j -> !inblock[j], deps[i])
                    inblock[i] = false
                    changed = true
                end
            end
        end
        cf_states = findall(inblock)
        isempty(cf_states) && return _NO_CLOSED_FORM
        offdiagonal = any(i -> any(j -> j != i, deps[i]), cf_states)
        mode = offdiagonal ? :linear : :diagonal
        # Bateman special case: whole 2-state system, one state independent (upstream)
        # with zero forcing driving the other — the ubiquitous 1-cmt oral (depot →
        # central). Solved by fast scalar exponentials, so it stays in `:auto`.
        if mode === :linear && length(cf_states) == n == 2
            up = !(2 in deps[1]) ? 1 : (!(1 in deps[2]) ? 2 : 0)
            if up != 0 && _cf_is_zero(Symbolics.substitute(syms[up], subs))
                mode = :bateman
            end
        end
        # Three to eight states whose loops have at most three states: scalar Newton form.
        if mode === :linear && length(cf_states) == n && 3 <= n <= 8
            R = [j in deps[i] for i in 1:n, j in 1:n]
            all(B -> _cf_newton_block(R, B), _cf_blocks(R)) && (mode = :newton)
        end
        return ClosedFormPlan(mode, true, n, cf_states)
    catch e
        e isa _NotClosedForm && return _NO_CLOSED_FORM
        rethrow(e)
    end
end

# ---------------------------------------------------------------------------
# Scalar closed form (ForwardDiff-safe: scalar `exp`/`expm1` only).
# ---------------------------------------------------------------------------

# φ(z) = expm1(z)/z with the smooth z→0 limit. The Taylor branch near 0 avoids
# 0/0 and keeps the value and derivatives continuous for ForwardDiff. Outside of it the n-th
# derivative loses about n!·eps/z^n, and the exact Laplace Hessian takes four.
@inline function _phi_expm1(z)
    abs(z) < 1.0e-2 && return @evalpoly(
        z, 1.0, 0.5, inv(6.0), inv(24.0), inv(120.0), inv(720.0), inv(5040.0), inv(40320.0)
    )
    return expm1(z) / z
end

# x(Δ) = exp(a·Δ)·x0 + Δ·b·φ(a·Δ) — the diagonal scalar closed form, regular as
# a→0. Keeps x0 out of a difference, so decaying tails keep their relative accuracy.
@inline _cf_state_value(a, b, x0, Δ) = exp(a * Δ) * x0 + Δ * b * _phi_expm1(a * Δ)

# sinh(x)/x with the smooth x→0 limit (even Taylor). Underlies the divided
# difference below, which is what makes the ka ≈ ke case numerically stable.
@inline function _sinhc(x)
    abs(x) < 1.0e-2 && return @evalpoly(x * x, 1.0, inv(6.0), inv(120.0), inv(5040.0))
    return sinh(x) / x
end

# Divided difference (exp(pΔ) − exp(qΔ)) / (p − q), evaluated as
# exp(mΔ)·Δ·sinhc(dΔ) with m=(p+q)/2, d=(p−q)/2 — no 1/(p−q) cancellation, so it is
# stable through and at p = q (the confluent limit Δ·exp(pΔ)). The Bateman kernel.
@inline function _cf_expdd(p, q, Δ)
    m = (p + q) / 2
    d = (p - q) / 2
    # Large |dΔ|: exp(mΔ) underflows while sinh overflows (0 * Inf). Factor out the
    # larger exponent instead; expm1 of a nonpositive argument cannot overflow.
    if abs(d * Δ) > 20
        a, b = p * Δ >= q * Δ ? (p, q) : (q, p)
        return exp(a * Δ) * (-expm1((b - a) * Δ)) / (a - b)
    end
    return exp(m * Δ) * Δ * _sinhc(d * Δ)
end

# Augmented matrix `[A b; 0 0]` whose exponential action advances `x' = A x + b`
# (last row 0 keeps the appended constant 1 fixed). Constant within an event-free
# segment, so it is built once per segment and reused across that segment's grid.
function _cf_augmented(A, b)
    n = length(b)
    T = promote_type(eltype(A), eltype(b))
    M = zeros(T, n + 1, n + 1)
    @inbounds M[1:n, 1:n] .= A
    @inbounds M[1:n, n + 1] .= b
    return M
end

# Dense matrix exponential of the small (compartment-sized) augmented matrix,
# stable at confluent/repeated eigenvalues (e.g. ka ≈ ke) — unlike `A⁻¹`/divided-
# difference forms. ForwardDiff-safe: value via the Float64 `exp`, each partial via
# the block-2×2 Padé Fréchet derivative (`_expm_frechet`); a `Dual` specialization
# is needed because `exp(::Matrix{Dual})` has no method. Nested Duals (Laplace/FOCEI
# inner Hessians, Wald UQ) route through the Dual-generic Padé `_matexp`, which
# propagates derivatives at any nesting depth. Used for `:linear` with three or more
# states, which `:auto` keeps numerical (see `_cf_auto_eligible`).
_cf_matexp(M::AbstractMatrix{<:AbstractFloat}) = (_matexp_checked_norm(M); exp(M))
_cf_matexp(M::AbstractMatrix{<:Real}) = _matexp(M)
function _cf_matexp(
        M::AbstractMatrix{
            ForwardDiff.Dual{
                Tg, V, N,
            },
        }
    ) where {
        Tg, V <: AbstractFloat, N,
    }
    Mv = ForwardDiff.value.(M)
    _matexp_checked_norm(Mv)
    Ev = exp(Mv)
    dEs = ntuple(N) do k
        _, F = _expm_frechet(Mv, ForwardDiff.partials.(M, k))
        F
    end
    out = Matrix{ForwardDiff.Dual{Tg, V, N}}(undef, size(M))
    @inbounds for j in axes(M, 2), i in axes(M, 1)
        out[i, j] = ForwardDiff.Dual{Tg}(Ev[i, j], ntuple(k -> dEs[k][i, j], N)...)
    end
    return out
end

# cosh(√z) and sinh(√z)/√z as entire functions of z (cos/sinc for z < 0). Keeping the
# argument squared keeps derivatives finite at repeated eigenvalues (z = 0).
@inline function _cf_coshsq(z)
    abs(z) < 1.0e-6 && return @evalpoly(z, 1.0, 0.5, inv(24.0), inv(720.0), inv(40320.0))
    return z > 0 ? cosh(sqrt(z)) : cos(sqrt(-z))
end
@inline function _cf_sinhcsq(z)
    abs(z) < 1.0e-6 && return @evalpoly(z, 1.0, inv(6.0), inv(120.0), inv(5040.0), inv(362880.0))
    return z > 0 ? sinh(sqrt(z)) / sqrt(z) : sin(sqrt(-z)) / sqrt(-z)
end

# Two-state `x' = A x + b` over `Δ` by scalar formulas (#675). With m = tr(A)/2 and
# N = A - mI, N² = disc·I, so by Sylvester's formula exp(AΔ) = c0·I + c1·N and
# Φ = ∫₀^Δ exp(As) ds = g0·I + g1·N; each coefficient takes a stable branch.
function _cf_expv2(A, b, x0, Δ)
    h = (A[1, 1] - A[2, 2]) / 2
    m = (A[1, 1] + A[2, 2]) / 2
    disc = h * h + A[1, 2] * A[2, 1]
    z = disc * Δ^2
    if z > 400  # large dΔ: per-eigenvalue form avoids exp(mΔ)·cosh overflow
        d = sqrt(disc)
        c0 = (exp((m + d) * Δ) + exp((m - d) * Δ)) / 2
        c1 = _cf_expdd(m + d, m - d, Δ)
    else
        em = exp(m * Δ)
        c0 = em * _cf_coshsq(z)
        c1 = em * Δ * _cf_sinhcsq(z)
    end
    x1 = c0 * x0[1] + c1 * (h * x0[1] + A[1, 2] * x0[2])
    x2 = c0 * x0[2] + c1 * (A[2, 1] * x0[1] - h * x0[2])
    (iszero(b[1]) && iszero(b[2])) && return [x1, x2]
    mΔ = m * Δ
    if abs(_primal(mΔ)) + sqrt(abs(_primal(z))) <= 0.5
        # Both scaled eigenvalues within 0.5: φ1 series; power sums and divided
        # differences of the eigenvalues via the real recurrence in s = tr, P = det.
        s = 2 * mΔ
        P = mΔ^2 - z
        pk_2, pk_1 = 2 * one(s), s
        hk_2, hk_1 = one(s), s
        g0s = pk_2 + pk_1 / 2
        g1s = hk_2 / 2 + hk_1 / 6
        fk = 2.0
        for k in 2:15
            fk *= k + 1
            pk = s * pk_1 - P * pk_2
            hk = s * hk_1 - P * hk_2
            g0s += pk / fk
            g1s += hk / (fk * (k + 2))
            pk_2, pk_1 = pk_1, pk
            hk_2, hk_1 = hk_1, hk
        end
        g0 = Δ * g0s / 2
        g1 = Δ^2 * g1s
    elseif z > 1.0e-4
        # Real distinct eigenvalues: φ1(a) and φ1[a, b] = (exp[a, b] - φ1(b)) / a with
        # the larger |a| (≥ 0.5 here) as divisor.
        d = sqrt(disc)
        a, bb = abs(_primal(m + d)) >= abs(_primal(m - d)) ? (m + d, m - d) : (m - d, m + d)
        φa = _phi_expm1(a * Δ)
        φb = _phi_expm1(bb * Δ)
        g0 = Δ * (φa + φb) / 2
        g1 = Δ * (c1 / Δ - φb) / a
    else
        # det(A)·Δ² ≥ 1/8 here, so solve A·Φ = exp(AΔ) - I for the two coefficients.
        g1 = (m * c1 - (c0 - 1)) / (m^2 - disc)
        g0 = c1 - m * g1
    end
    x1 += g0 * b[1] + g1 * (h * b[1] + A[1, 2] * b[2])
    x2 += g0 * b[2] + g1 * (A[2, 1] * b[1] - h * b[2])
    return [x1, x2]
end

# Propagate a linear system `x' = A x + b` over `Δ` from `x0` via the augmented
# matrix exponential `exp([A b; 0 0]·Δ)·[x0; 1]` (the last row keeps the appended
# 1 fixed); two states take the scalar `_cf_expv2`. Handles general/triangular `A`, repeated eigenvalues, and singular `A`
# with no `A⁻¹`. ForwardDiff-safe (single Dual level: `A`, `b`, `x0` carry Duals).
function _cf_expv(A, b, x0, Δ)
    n = length(x0)
    n == 2 && return _cf_expv2(A, b, x0, Δ)
    v = vcat(x0, one(eltype(x0)))
    return (_cf_matexp(_cf_augmented(A, b) .* Δ) * v)[1:n]
end

# ---------------------------------------------------------------------------
# Newton form for three to eight states (mode `:newton`). With the eigenvalues l₁ ≤ … ≤ lₙ,
#     exp(AΔ)·x0 = Σₖ exp[l₁Δ, …, lₖΔ]·Δᵏ⁻¹·vₖ,   v₁ = x0,  vₖ₊₁ = (A − lₖI)·vₖ,
# where exp[…] are divided differences, regular at repeated eigenvalues. A forcing `b` is the
# eigenvalue 0 of the augmented matrix. Eigenvalues come from the loops of the system.
# ---------------------------------------------------------------------------

# Nonzero in the value or in any derivative: a rate that is 0 today still couples its states.
@inline _cf_nz(x) = !iszero(x)
@inline _cf_nz(x::ForwardDiff.Dual) =
    _cf_nz(ForwardDiff.value(x)) || any(_cf_nz, ForwardDiff.partials(x).values)

# Strongly connected blocks of the coupling pattern (`R[i, j]`: state i depends on state j).
function _cf_blocks(R::AbstractMatrix{Bool})
    n = size(R, 1)
    C = [i == j || R[i, j] for i in 1:n, j in 1:n]
    for k in 1:n, i in 1:n
        C[i, k] || continue
        for j in 1:n
            C[i, j] |= C[k, j]
        end
    end
    blocks = Vector{Int}[]
    for i in 1:n
        any(j -> C[i, j] && C[j, i], 1:(i - 1)) && continue
        push!(blocks, [j for j in i:n if C[i, j] && C[j, i]])
    end
    return blocks
end

# Loops of one or two states, or of three states exchanging through a common one: real eigenvalues
# for rates of the same sign. One-way loops (enterohepatic recycling) can have complex ones.
_cf_newton_block(R, B) = length(B) <= 2 ||
    (length(B) == 3 && all(R[i, j] == R[j, i] for i in B, j in B) && count(R[i, j] for i in B, j in B if i != j) == 4)

# Eigenvalues of a 3x3 block: the largest from the cosine formula, the other two from the remaining
# quadratic (the cosine formula loses them when the rates differ by 1e7 or more), then Newton steps
# in dual arithmetic. k steps are exact for derivatives up to order 2ᵏ − 1; the exact Laplace Hessian
# needs order 4.
function _cf_cubic_nodes!(nodes, a)
    t = a[1, 1] + a[2, 2] + a[3, 3]
    s = a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1] + a[1, 1] * a[3, 3] - a[1, 3] * a[3, 1] +
        a[2, 2] * a[3, 3] - a[2, 3] * a[3, 2]
    g = a[1, 1] * (a[2, 2] * a[3, 3] - a[2, 3] * a[3, 2]) -
        a[1, 2] * (a[2, 1] * a[3, 3] - a[2, 3] * a[3, 1]) +
        a[1, 3] * (a[2, 1] * a[3, 2] - a[2, 2] * a[3, 1])
    newton(x, t, s, g) = x - (((x - t) * x + s) * x - g) / ((3 * x - 2 * t) * x + s)
    t0, s0, g0 = _primal(t), _primal(s), _primal(g)
    p = t0^2 / 3 - s0
    p > 0 || return false
    c = 1.5 * (2 * t0^3 / 27 - t0 * s0 / 3 + g0) / p * sqrt(3 / p)
    abs(c) <= 1 + 1.0e-12 || return false
    φ = acos(clamp(c, -1.0, 1.0)) / 3
    x1 = argmax(abs, ntuple(k -> t0 / 3 + 2 * sqrt(p / 3) * cos(φ - 2 * pi * k / 3), 3))
    for _ in 1:3
        x1 = newton(x1, t0, s0, g0)
    end
    m = g0 / x1               # product and half the sum of the other two, without cancellation
    h = (s0 - m) / (2 * x1)
    d = h^2 - m
    d > 0 || return false
    x2 = h + copysign(sqrt(d), h)
    for x0 in (x1, x2, m / x2)
        for _ in 1:3
            x0 = newton(x0, t0, s0, g0)
        end
        x = newton(x0, t, s, g)
        push!(nodes, newton(newton(x, t, s, g), t, s, g))
    end
    return true
end

# Sorted eigenvalues, or `nothing` if they are complex or two of one block are within 1 %:
# their derivatives are then unbounded and the caller uses the matrix exponential.
function _cf_newton_nodes(A::AbstractMatrix{T}) where {T}
    nodes = T[]
    for B in _cf_blocks(_cf_nz.(A))
        old = length(nodes)
        if length(B) == 1
            push!(nodes, A[B[1], B[1]])
        elseif length(B) == 2
            i, j = B
            m = (A[i, i] + A[j, j]) / 2
            h = (A[i, i] - A[j, j]) / 2
            disc = h * h + A[i, j] * A[j, i]
            _primal(disc) > 0 || return nothing
            r = sqrt(disc)
            push!(nodes, m - r, m + r)
        else
            (length(B) == 3 && _cf_cubic_nodes!(nodes, view(A, B, B))) || return nothing
        end
        l = sort!([_primal(nodes[k]) for k in (old + 1):length(nodes)])
        for k in 2:length(l)
            l[k] - l[k - 1] > 0.005 * abs(l[k] + l[k - 1]) || return nothing
        end
    end
    return sort!(nodes; by = _primal)
end

_cf_nodes(mode::Symbol, A) = mode === :newton ? _cf_newton_nodes(A) : nothing

_cf_size(x) = maximum(abs ∘ _primal, x)

# Nodes (with 0 for a forced segment), the vectors vₖ as columns and a bound of their rounding errors;
# fixed within a segment. Zeros are skipped: chains and single doses leave most of A and of the
# vectors empty.
function _cf_newton_vectors(A, b, x0, nodes)
    T = promote_type(eltype(A), eltype(b), eltype(x0))
    l = Vector{T}(nodes)
    forced = any(_cf_nz, b)
    forced && sort!(push!(l, zero(T)); by = _primal)
    n = length(x0)
    V = Matrix{T}(undef, n, length(l))
    V[:, 1] .= x0
    c = one(T)   # the appended constant 1 of the augmented system
    @inbounds for k in 1:(length(l) - 1)
        for i in 1:n
            v = V[i, k]
            v = _cf_nz(v) ? -(l[k] * v) : zero(T)
            V[i, k + 1] = forced ? v + b[i] * c : v
        end
        for j in 1:n
            v = V[j, k]
            _cf_nz(v) || continue
            for i in 1:n
                a = A[i, j]
                _cf_nz(a) && (V[i, k + 1] += a * v)
            end
        end
        forced && (c *= -l[k])
    end
    a = maximum(i -> sum(abs ∘ _primal, view(A, i, :)), 1:n)
    e = fill(eps() * _cf_size(view(V, :, 1)), length(l))
    for k in 1:(length(l) - 1)
        e[k + 1] = (a + abs(_primal(l[k]))) * (e[k] + eps() * _cf_size(view(V, :, k)))
    end
    return l, V, e
end

struct _CFNewtonWork{T}
    W::Matrix{T}
    h::Vector{T}
    z::Vector{T}
    last::Vector{Int}
end
_CFNewtonWork{T}(n::Int) where {T} =
    _CFNewtonWork{T}(Matrix{T}(undef, n, n), Vector{T}(undef, n), Vector{T}(undef, n), zeros(Int, n))

const _CF_INVFACT = ntuple(k -> Float64(inv(factorial(big(k - 1)))), 40)

# Derivative order that the series must carry: the levels of dual numbers, plus two for Enzyme.
_cf_order(::Type{<:Real}) = 2
_cf_order(::Type{ForwardDiff.Dual{Tg, V, N}}) where {Tg, V, N} = 1 + _cf_order(V)

# Divided differences W[i, j] = exp[zᵢ, …, zⱼ] of the sorted z[1:n]: Taylor series where the
# nodes lie within 1 of each other, the recurrence (which divides by zⱼ − zᵢ > 1) elsewhere.
# Only the first row is read; rows that it does not need are not computed.
function _cf_expdd!(w::_CFNewtonWork, n::Int)
    (; W, h, z, last) = w
    q = _cf_order(eltype(z))
    rows = n
    @inbounds for i in 1:n
        j1 = i
        while j1 < n && _primal(z[j1 + 1]) - _primal(z[i]) <= 1
            j1 += 1
        end
        last[i] = j1
        if j1 == i
            W[i, i] = exp(z[i])
            i == n && break
            continue
        end
        c = (_primal(z[i]) + _primal(z[j1])) / 2
        r = (_primal(z[j1]) - _primal(z[i])) / 2
        # the first omitted term rᵐ/m! is below 3e-17 for derivatives up to order q
        m = r == 0 ? 1 : r <= 0.01 ? 7 : r <= 0.1 ? 10 : r <= 0.25 ? 13 : 16
        for j in i:j1
            h[j] = one(eltype(h))
            W[i, j] = _CF_INVFACT[j - i + 1]
        end
        for k in 1:(m - 1 + q)
            h[i] *= z[i] - c
            W[i, i] += h[i] * _CF_INVFACT[k + 1]
            for j in (i + 1):j1   # h[j]: complete homogeneous polynomial of degree k in zᵢ−c, …, zⱼ−c
                h[j] = h[j - 1] + h[j] * (z[j] - c)
                W[i, j] += h[j] * _CF_INVFACT[k + j - i + 1]
            end
        end
        ec = exp(c)
        for j in i:j1
            W[i, j] *= ec
        end
        j1 == n && (rows = i; break)
    end
    @inbounds for l in 1:(n - 1), i in 1:min(rows, n - l)
        j = i + l
        j > last[i] && (W[i, j] = (W[i + 1, j] - W[i, j - 1]) / (z[j] - z[i]))
    end
    return W
end

# Largest rounding error of the Newton form, relative to the amount in the system; above it (rates that
# differ by orders of magnitude, long chains) the matrix exponential takes over.
const _CF_NEWTON_TOL = 1.0e-11

# The state after Δ into `out`; `false` where the terms cancel too much
function _cf_newton_eval!(out, w::_CFNewtonWork, l, V, e, b, Δ)
    n = length(l)
    @inbounds for k in 1:n
        w.z[k] = l[k] * Δ
    end
    _cf_expdd!(w, n)
    fill!(out, zero(eltype(out)))
    p = one(Δ)
    err = 0.0
    @inbounds for k in 1:n
        f = w.W[1, k] * p
        err += abs(_primal(f)) * e[k]
        for i in eachindex(out)
            v = V[i, k]
            _cf_nz(v) && (out[i] += f * v)
        end
        p *= Δ
    end
    # NaN: a rate is not finite, for the matrix exponential too
    return isnan(err) || err <= _CF_NEWTON_TOL * (_cf_size(view(V, :, 1)) + _cf_size(b) * _primal(Δ))
end

function _cf_newton(A, b, x0, Δ, nodes)
    l, V, e = _cf_newton_vectors(A, b, x0, nodes)
    T = promote_type(eltype(V), typeof(Δ))
    out = Vector{T}(undef, length(x0))
    _cf_newton_eval!(out, _CFNewtonWork{T}(length(l)), l, V, e, b, Δ) || _cf_propagate!(out, :linear, A, b, x0, Δ)
    return out
end

# One column per grid point as in `_cf_materialize`; the vectors vₖ are built once per segment.
function _cf_newton_materialize!(U::Matrix{T}, seg_A, seg_t, seg_x0, seg_b, seg_nodes, grid) where {T}
    w = _CFNewtonWork{T}(size(U, 1) + 1)
    l, V, e = T[], zeros(T, 0, 0), Float64[]
    k0 = 0
    for kk in eachindex(grid)
        k = _cf_seg_index(seg_t, grid[kk])
        nodes = seg_nodes[k]
        Δ = grid[kk] - seg_t[k]
        if nodes !== nothing
            if k != k0
                l, V, e = _cf_newton_vectors(seg_A[k], seg_b[k], seg_x0[k], nodes)
                k0 = k
            end
            _cf_newton_eval!(view(U, :, kk), w, l, V, e, seg_b[k], Δ) && continue
        end
        _cf_propagate!(view(U, :, kk), :linear, seg_A[k], seg_b[k], seg_x0[k], Δ)
    end
    return U
end

# Two-state sequential (Bateman) scalar kernel: one state (`u`) is independent with
# zero forcing (`xu' = au·xu`), the other (`d`) is driven by it
# (`xd' = c·xu + ad·xd + bd`). Returns the indices and scalar values so the out-of-
# place and in-place forms share one op order. `A[1,2] == 0` ⇒ state 1 is upstream.
@inline function _cf_bateman_ud(A, b, x0, Δ)
    u = iszero(A[1, 2]) ? 1 : 2
    d = 3 - u
    au = A[u, u]
    ad = A[d, d]
    xu = _cf_state_value(au, b[u], x0[u], Δ)
    xd = _cf_state_value(ad, b[d], x0[d], Δ) + A[d, u] * x0[u] * _cf_expdd(au, ad, Δ)
    return u, d, xu, xd
end

# Bateman closed form as a vector: scalar exponentials + the stable divided
# difference, fast and exact including ka ≈ ke.
@inline function _cf_bateman(A, b, x0, Δ)
    u, d, xu, xd = _cf_bateman_ud(A, b, x0, Δ)
    return u == 1 ? [xu, xd] : [xd, xu]
end

# The `:bateman` kernel only propagates the upstream state's *initial value* into the
# downstream state, so it is exact only while the upstream state is unforced. Detection
# proves that for the model RHS, but an infusion event adds forcing at run time, so those
# segments fall back to the exact matrix-exponential form.
@inline function _cf_segment_mode(mode::Symbol, A, b)
    mode === :bateman || return mode
    return iszero(b[iszero(A[1, 2]) ? 1 : 2]) ? :bateman : :linear
end

# Advance `x' = A x + b` over `Δ` from `x0`: per-state scalar (:diagonal), the
# two-state sequential scalar form (:bateman), the Newton form (:newton, `nodes` = eigenvalues
# of A), or the matrix-exp action (:linear, and :newton without usable eigenvalues).
function _cf_propagate(mode::Symbol, A, b, x0, Δ, nodes = _cf_nodes(mode, A))
    nodes === nothing || return _cf_newton(A, b, x0, Δ, nodes)
    m = _cf_segment_mode(mode, A, b)
    m === :diagonal &&
        return [_cf_state_value(A[i, i], b[i], x0[i], Δ) for i in eachindex(x0)]
    m === :bateman && return _cf_bateman(A, b, x0, Δ)
    return _cf_expv(A, b, x0, Δ)
end

# In-place `_cf_propagate`: writes the advanced state into `out`. Used by
# `_cf_materialize` to fill a preallocated grid matrix column-by-column, which removes
# the fresh per-grid-point state vector (the dominant closed-form allocation). The
# scalar formulas are identical to `_cf_propagate`/`_cf_bateman`, so results are
# bit-identical; only the storage differs.
function _cf_propagate!(out, mode::Symbol, A, b, x0, Δ)
    m = _cf_segment_mode(mode, A, b)
    if m === :diagonal
        @inbounds for i in eachindex(x0)
            out[i] = _cf_state_value(A[i, i], b[i], x0[i], Δ)
        end
    elseif m === :bateman
        u, d, xu, xd = _cf_bateman_ud(A, b, x0, Δ)
        @inbounds out[u] = xu
        @inbounds out[d] = xd
    else
        out .= _cf_expv(A, b, x0, Δ)  # :linear or forced :bateman
    end
    return out
end

# Segment holding `t`: the last one starting strictly before `t`, so exactly at an event
# time the state is the PRE-event value — the numerical path's convention (its callback
# fires after the save, so `sol(t_event)` is pre-event too). Clamped to the first segment
# at `t == t0`, where initial events are already folded into `x0`. Primal: ForwardDiff
# orders a dual time with positive partials after an equal event time (#568).
@inline _cf_seg_index(seg_t, t) = max(searchsortedfirst(seg_t, _primal(t)) - 1, 1)

# Full state vector at time `t`: locate its segment (event-free interval), then
# propagate from that segment's start state with its constant forcing.
function _cf_state_vector(mode::Symbol, seg_A, seg_t, seg_x0, seg_b, t)
    k = _cf_seg_index(seg_t, t)
    return _cf_propagate(mode, seg_A[k], seg_b[k], seg_x0[k], t - seg_t[k])
end

# Materialize the state on a whole grid into an `m × length(grid)` matrix (state ×
# time), one column per grid point. Storing a matrix (a single allocation) instead of a
# `Vector{Vector}` (one vector per grid point) removes the dominant closed-form
# allocation; `_cf_propagate!` fills each column in place. Segment lookup and the scalar
# formulas are unchanged, so the values are bit-identical to the old comprehension.
function _cf_materialize(mode::Symbol, seg_A, seg_t, seg_x0, seg_b, seg_nodes, grid)
    m = length(seg_x0[1])
    T = eltype(seg_x0[1])
    U = Matrix{T}(undef, m, length(grid))
    mode === :newton && return _cf_newton_materialize!(U, seg_A, seg_t, seg_x0, seg_b, seg_nodes, grid)
    @inbounds for kk in eachindex(grid)
        tk = grid[kk]
        k = _cf_seg_index(seg_t, tk)
        _cf_propagate!(view(U, :, kk), mode, seg_A[k], seg_b[k], seg_x0[k], tk - seg_t[k])
    end
    return U
end

"""
    ClosedFormLinearSolution

Solution-shaped object returned by the closed-form fast path. Not an
`AbstractODESolution`: state access routes through the generic `sol(t; idxs=i)`
accessor. `mode` is `:diagonal` (per-state scalar closed form), `:bateman`
(two-state sequential divided-difference form), `:newton` (three to eight states, scalar Newton
form) or `:linear` (matrix-exponential action). The trajectory is piecewise over segments
(`seg_A`/`seg_t`/`seg_x0`/`seg_b`) between events and changes of stepwise covariates; without
them there is a single segment.
Carries a materialized `t`/`u` grid (state × time matrix) for lookup, inspection,
and plotting.
"""
struct ClosedFormLinearSolution{T}
    mode::Symbol
    t0::Float64
    seg_A::Vector{Matrix{T}}
    seg_t::Vector{Float64}
    seg_x0::Vector{Vector{T}}
    seg_b::Vector{Vector{T}}
    t::Vector{Float64}
    u::Matrix{T}
end

_de_start_time(s::ClosedFormLinearSolution) = s.t0

@inline function (s::ClosedFormLinearSolution)(t; idxs::Integer)
    # Exact-time grid lookup first (every :saveat eval time is on the grid), which
    # avoids recomputing the matrix-exp action per state in :linear mode.
    i = searchsortedfirst(s.t, t)
    (i <= length(s.t) && @inbounds(s.t[i] == t)) && return @inbounds s.u[idxs, i]
    return _cf_state_vector(s.mode, s.seg_A, s.seg_t, s.seg_x0, s.seg_b, t)[idxs]
end

SciMLBase.successful_retcode(::ClosedFormLinearSolution) = true

"""
    _closed_form_solve_de(model, compiled, u0, tspan, saveat, t0, mode; events) ->
        ClosedFormLinearSolution

Shared closed-form solve for all consumers (fit / plotting / simulation / SAEM).
Extracts the (constant) linear system exactly from the out-of-place RHS —
`b = f(0)` and `A[:, j] = f(eⱼ) − b` — keeping θ/η at a single Dual level (the
probes are plain `Float64`). `mode` selects the per-state scalar form
(`:diagonal`) or the matrix-exponential action (`:linear`). `events` (an
`EventCallbacks` or `nothing`) splits the trajectory into event-free
segments with bolus/reset state jumps and infusion folded into the forcing.
Returns `nothing` on non-finite coefficients (mirrors a failed numerical solve).
`saveat === nothing` materializes a dense grid for `.t`/`.u`.
"""
function _closed_form_solve_de(
        model, compiled, u0::AbstractVector, tspan, saveat,
        t0::Real, mode::Symbol; events = nothing, idxs = eachindex(u0), knots = Float64[]
    )
    f = get_de_f(get_de(model))
    n = length(u0)
    t0f = float(t0)
    x0 = [u0[i] for i in idxs]
    A, b = _cf_system(f, compiled, idxs, n, eltype(x0), t0f)
    (_cf_finite(A) && _cf_finite(b) && _cf_finite(x0)) || return nothing
    T = eltype(A)
    segs = _cf_build_segments(
        mode, A, b, convert(Vector{T}, x0), t0f, events, knots,
        t -> _cf_system(f, compiled, idxs, n, T, t)
    )
    segs === nothing && return nothing
    seg_A, seg_t, seg_x0, seg_b, seg_nodes = segs
    grid = saveat === nothing ?
        collect(range(float(tspan[1]), float(tspan[2]); length = 200)) :
        collect(float.(saveat))
    uvals = _cf_materialize(mode, seg_A, seg_t, seg_x0, seg_b, seg_nodes, grid)
    return ClosedFormLinearSolution{T}(mode, t0f, seg_A, seg_t, seg_x0, seg_b, grid, uvals)
end

_cf_finite(x) = all(v -> isfinite(ForwardDiff.value(v)), x)

# The linear system at time `t`: `b = f(0)`, `A[a, j] = f(e_{idxs[j]})[idxs[a]] - b[a]`. For a
# self-contained subset the excluded states are zero in the probe (they don't feed in).
function _cf_system(f::F, compiled, idxs, n::Int, ::Type{X}, t) where {F, X}
    m = length(idxs)
    e = zeros(Float64, n)   # reused across the probes
    b_full = f(e, compiled, t)
    T = promote_type(eltype(b_full), X)
    b = T[b_full[i] for i in idxs]
    A = Matrix{T}(undef, m, m)
    for j in 1:m
        fill!(e, 0.0)
        e[idxs[j]] = 1.0
        col = f(e, compiled, t)
        for a in 1:m
            @inbounds A[a, j] = col[idxs[a]] - b_full[idxs[a]]
        end
    end
    return A, b
end

# Split the trajectory at each mid-trajectory event time (`events`: duck-typed
# `EventCallbacks`, defined after this file, or `nothing`) and at each of the sorted `knots`,
# where a stepwise covariate changes. Initial (t0) events are already folded into
# `x0`/`init_infusion_rates` by `_apply_initial_events!`. Within each segment the matrix and
# the forcing (`b + infusion`) are constant; at each cut we propagate to it, apply resets then
# boluses (state jumps), update the infusion, and read the system again if it is a knot.
# `nothing` on non-finite coefficients.
function _cf_build_segments(
        mode, A::Matrix{T}, b::Vector{T}, x0::Vector{T}, t0f, events, knots, system::S
    ) where {T, S}
    nodes = _cf_nodes(mode, A)
    events === nothing && isempty(knots) &&
        return [A], Float64[t0f], Vector{T}[x0], Vector{T}[b], Union{Nothing, Vector{T}}[nodes]
    # events after the span end too (an infusion stop), so later formula times stay exact (#567)
    cuts = events === nothing ? Float64[] : filter(>(t0f), events.all_times)
    isempty(knots) || (cuts = unique!(vcat(cuts, filter(>(t0f), knots))))
    sort!(cuts)
    infusion = events === nothing ? zeros(length(x0)) : collect(Float64, events.init_infusion_rates)
    seg_A = fill(A, length(cuts) + 1)
    seg_nodes = fill!(Vector{Union{Nothing, Vector{T}}}(undef, length(cuts) + 1), nodes)
    seg_t = Float64[t0f]
    seg_x0 = Vector{T}[x0]
    seg_b = Vector{T}[b .+ infusion]
    for (k, e) in enumerate(cuts)
        xnew = _cf_propagate(mode, seg_A[k], seg_b[k], seg_x0[k], e - seg_t[k], seg_nodes[k])
        if events !== nothing
            if haskey(events.reset_by_time, e)
                for (idx, val) in events.reset_by_time[e]
                    @inbounds xnew[idx] = val
                end
            end
            if haskey(events.bolus_by_time, e)
                delta = events.bolus_by_time[e]
                @inbounds for j in eachindex(delta)
                    delta[j] == 0.0 || (xnew[j] += delta[j])
                end
            end
            if haskey(events.rate_delta_by_time, e)
                d = events.rate_delta_by_time[e]
                @inbounds for j in eachindex(d)
                    infusion[j] += d[j]
                end
            end
        end
        if insorted(e, knots)
            A, b = system(e)::Tuple{Matrix{T}, Vector{T}}   # keeps the loop inferred
            (_cf_finite(A) && _cf_finite(b)) || return nothing
            nodes = _cf_nodes(mode, A)
        end
        seg_A[k + 1] = A
        seg_nodes[k + 1] = nodes
        push!(seg_t, e)
        push!(seg_x0, xnew)
        push!(seg_b, b .+ infusion)
    end
    return seg_A, seg_t, seg_x0, seg_b, seg_nodes
end

# --- Aqua ambiguity disambiguation (SymbolicsDistributionsExt) ---------------
# Symbolics is a dependency, so `SymbolicsDistributionsExt` loads and overloads
# `pdf/logpdf/cdf/logcdf/quantile(::Distribution, ::Num|::Arr)`. Those are
# ambiguous with NoLimits' custom-distribution methods (scalar `::Real`/untyped
# and array overloads). NoLimits never evaluates these distributions on symbolic
# inputs, so the methods below exist only to keep resolution unambiguous; they
# forward (via `invoke`, avoiding self-recursion) to the ordinary handlers. Our
# owned types stay strictly more specific than the foreign abstract signatures,
# so no crossed-specificity ambiguities arise.
# Symbolic scalar types from the two Distributions extensions that load alongside
# Symbolics (`Num` from SymbolicsDistributionsExt, `BasicSymbolic` from
# SymbolicUtilsDistributionsExt).
const _CF_SYM_SCALARS = (Symbolics.Num, Symbolics.SymbolicUtils.BasicSymbolic)

# Untyped-observation distributions (scalar `y::Any`, plus array shapes): their
# methods sit on the exact union/type below, so disambiguation must too. All three
# symbolic argument types (`Num`, `BasicSymbolic`, `Arr`) collide with `::Any`.
for T in (_ObservedStatesMarkovModel, CoarsedObservedStatesMarkovModel),
        f in (:pdf, :logpdf, :cdf, :logcdf, :quantile)

    for S in _CF_SYM_SCALARS
        @eval function Distributions.$f(d::$T, x::$S)
            return invoke(Distributions.$f, Tuple{$T, Any}, d, x)
        end
    end
    @eval function Distributions.$f(d::$T, x::Symbolics.Arr)
        return invoke(Distributions.$f, Tuple{$T, Any}, d, x)
    end
end

# Real-/vector-observation distributions: only `::Num` (<:Real) and `::Arr`
# collide with their `::Real`/`::AbstractVector` methods.
for T in (
            :ContinuousTimeDiscreteStatesHMM, :DiscreteTimeDiscreteStatesHMM,
            :MVContinuousTimeDiscreteStatesHMM, :MVDiscreteTimeDiscreteStatesHMM,
            :NormalizingPlanarFlow,
        ),
        f in (:pdf, :logpdf, :cdf, :logcdf, :quantile)

    @eval function Distributions.$f(d::$T, x::Symbolics.Num)
        return invoke(Distributions.$f, Tuple{$T, Real}, d, x)
    end
    @eval function Distributions.$f(d::$T, x::Symbolics.Arr)
        return invoke(Distributions.$f, Tuple{$T, AbstractArray}, d, x)
    end
end

# `Flat` defines only `logpdf(::Flat, ::Real)`, so `::Num` is its single collision.
function Distributions.logpdf(d::Flat, x::Symbolics.Num)
    return invoke(Distributions.logpdf, Tuple{Flat, Real}, d, x)
end
