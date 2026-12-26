# Default outer optimizer of Laplace and FOCEI, second phase. LBFGS runs until it predicts itself that
# less than _NE_SWITCH of the objective is left. Then a trust region on one Hessian, from forward
# differences of the gradient, with BFGS updates. Once a full step promises less than _NE_TOL, the
# first step that does not do what it promises ends the fit: it met the noise of the ODE solutions.
# LBFGS alone spends many evaluations there on line searches that find no step.
# These amounts are for weights of mean 1 or more; smaller weights scale the objective, and them (`scale`).
# shortcut: up to _NE_MAX_DIM parameters, since the Hessian costs one gradient per parameter.
const _NE_SWITCH = 1.0
const _NE_TOL = 1.0e-4
const _NE_END = 1.0e-8     # without noise the steps go on down to this promise
const _NE_MAX_DIM = 20
const _NE_HESSIANS = 3     # one that did not help came too early

# Callback of the first phase: the last iterate with its gradient, and the steps and gradient changes
mutable struct _NewtonEndSwitch
    x::Vector{Float64}
    g::Vector{Float64}
    f::Float64
    k::Int
    S::Vector{Vector{Float64}}
    Y::Vector{Vector{Float64}}
    switched::Bool
    gain::Float64         # it switches when the predicted gain falls to this
end
_NewtonEndSwitch(gain) = _NewtonEndSwitch(Float64[], Float64[], Inf, -1, Vector{Float64}[], Vector{Float64}[], false, gain)

function (c::_NewtonEndSwitch)(state, args...)
    x, g = Vector{Float64}(state.u), Vector{Float64}(state.grad)
    c.k += 1
    if c.k > 0 && dot(x - c.x, g - c.g) > 0
        push!(c.S, x - c.x)
        push!(c.Y, g - c.g)
        length(c.S) > 20 && (popfirst!(c.S); popfirst!(c.Y))
    end
    last = c.f - state.objective
    c.x, c.g, c.f = x, g, state.objective
    return c.switched = c.k >= 5 && max(last, _lbfgs_gain(c.S, c.Y, g)) <= c.gain
end

# g'Bg / 2 with the inverse Hessian B that LBFGS builds from S and Y (two-loop recursion)
function _lbfgs_gain(S, Y, g)
    isempty(S) && return Inf
    q = copy(g)
    a = zeros(length(S))
    for i in reverse(eachindex(S))
        a[i] = dot(S[i], q) / dot(S[i], Y[i])
        q .-= a[i] .* Y[i]
    end
    q .*= dot(S[end], Y[end]) / dot(Y[end], Y[end])
    for i in eachindex(S)
        q .+= (a[i] - dot(Y[i], q) / dot(S[i], Y[i])) .* S[i]
    end
    return dot(g, q) / 2
end

# Minimizer p of g'p + p'Hp / 2 over |p| <= Δ, the decrease it promises, and whether H is positive definite
function _trust_region_step(H::Matrix{Float64}, g::Vector{Float64}, Δ::Float64, scale::Float64 = 1.0)
    λ, Q = eigen(Symmetric(H))
    a = Q' * g
    # the shift is s - λ[1]: exact also where it is next to -λ[1]
    step(s) = -a ./ ((λ .- λ[1]) .+ s)
    pd = λ[1] > 1.0e-12 * max(scale, abs(λ[end]))
    # a negative curvature that promises less than _NE_TOL over a step of length 1 is noise
    saddle = λ .< -2 * _NE_TOL * scale
    s, inside = λ[1], false
    if !pd || norm(step(s)) > Δ
        lo = max(0.0, λ[1]) + 1.0e-14 * max(scale, abs(λ[1]))
        inside = saddle[1] && norm(step(lo)) < Δ
        hi = lo + norm(a) / Δ
        for _ in 1:100
            s = (lo + hi) / 2
            norm(step(s)) > Δ ? (lo = s) : (hi = s)
        end
        s = hi
    end
    c = step(s)
    # not along a direction that promises nothing: the log of an SD at 0 would drift from its start,
    # and the check after the fit takes a scale that moved for an estimate
    c[.!saddle .& (abs.(a .* c) .< 0.1 * _NE_END * scale)] .= 0
    # (almost) no gradient along the most negative curvature, a saddle: along it to the boundary
    if inside
        c[1] = (a[1] > 0 ? -1 : 1) * sqrt(max(Δ^2 - sum(abs2, @view(c[2:end])), 0.0))
    end
    return Q * c, -(dot(a, c) + sum(λ .* c .^ 2) / 2), pd
end

# lbfgs(callback, u): the optimizer from u; fg!(G, z): value, and gradient in G; accept!(z, f): called
# after each step of the second phase, while the state of fg! is that of z. Not specialized, so that
# the package image holds the code. Without `hessians` it is LBFGS alone.
function _newton_end_solve(
        @nospecialize(lbfgs), @nospecialize(fg!), u::Vector{Float64}, maxiters::Int, hessians::Int = _NE_HESSIANS,
        @nospecialize(accept! = (z, f) -> nothing), scale::Float64 = 1.0
    )
    tol, stop = _NE_TOL * scale, _NE_END * scale
    n, it = length(u), 0
    # an infeasible point has a finite wall as its value, and the gradient 0 or NaN
    usable(f, g) = isfinite(f) && all(isfinite, g) && any(!iszero, g)
    finish(sol, x, f, rc) = SciMLBase.build_solution(
        sol.cache, sol.alg, x, f; retcode = rc, original = sol.original,
        stats = SciMLBase.OptimizationStats(; iterations = it)
    )
    for m in 0:(hessians - 1)
        c = _NewtonEndSwitch(_NE_SWITCH / 10^m * scale)
        sol = lbfgs(c, u)
        # after a failed line search, the usual end in the noise, the trust region goes on too
        (c.switched || (it == 0 && _ls_stalled(sol))) || return it == 0 ? sol : finish(sol, sol.u, sol.objective, sol.retcode)
        it += c.k
        x, g, f, h = c.x, c.g, c.f, 1.0e-3
        H, gt = fill(NaN, n, n), similar(g)
        for j in 1:n
            usable(fg!(gt, x .+ h .* (1:n .== j))::Float64, gt) || break
            H[:, j] = (gt .- g) ./ h
        end
        u = x
        all(isfinite, H) || break
        H = (H .+ H') ./ 2
        Δ, rejected, near = 1.0, 0, false
        while rejected < 2 && (near || Δ > 1.0e-3)
            p, decrease, pd = _trust_region_step(H, g, Δ, scale)
            rest = _trust_region_step(H, g, pd ? Inf : max(Δ, 1.0), scale)[2]
            rest <= stop && return finish(sol, x, f, SciMLBase.ReturnCode.Success)
            near |= rest <= tol
            it >= maxiters && return finish(sol, x, f, SciMLBase.ReturnCode.MaxIters)
            it += 1
            ft = fg!(gt, x + p)::Float64
            ρ = -Inf
            if usable(ft, gt)
                ρ = (f - ft) / decrease
                y, Hp = gt - g, H * p
                r = y - Hp
                if pd && dot(y, p) > 1.0e-8 * norm(y) * norm(p)
                    H = H + y * y' / dot(y, p) - Hp * Hp' / dot(p, Hp)
                elseif abs(dot(r, p)) > 1.0e-8 * norm(r) * norm(p)     # SR1: BFGS needs H > 0
                    H = H + r * r' / dot(r, p)
                end
            end
            ρ < 0.25 ? (Δ = 0.25 * norm(p)) : ρ > 0.75 && norm(p) >= 0.8Δ && (Δ *= 2)
            if ρ > 1.0e-4
                x, f, g, rejected = x + p, ft, copy(gt), 0
                accept!(x, f)
            else
                rejected += 1
            end
            # not `near`: since then the model can have become indefinite, at a saddle
            rest <= tol && ρ < 0.25 && return finish(sol, x, f, SciMLBase.ReturnCode.Success)
        end
        u = x        # the quadratic model does not hold here: LBFGS goes on
    end
    sol = lbfgs(_NewtonEndSwitch(-Inf), u)     # the same type of callback, so one type of result
    s = _outer_iterations(sol)
    it += s === missing ? 0 : s
    return finish(sol, sol.u, sol.objective, sol.retcode)
end

_outer_iterations(s) = hasproperty(s, :stats) && hasproperty(s.stats, :iterations) ? s.stats.iterations : missing
