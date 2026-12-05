# One-sided Laplace approximation for empirical Bayes modes on the support edge of a
# bounded univariate random effect (#525). Laplace and FOCEI only.
#
# A coordinate j of the batch vector b is ACTIVE when the constrained mode sits exactly on
# a finite support edge e_j and the slope of log f points out of the support. With
# P = -H (the curvature of the method) the batch value is
#     log f(b̂) + q/2 log 2π - 1/2 logdet P + Σ_{k active} c(u_k),
#     u_k = (outward slope)_k * sqrt((P⁻¹)_kk),   c(u) = u²/2 + log Φ(-u) - log Φ(u).
# u²/2 + log Φ(-u) is the half-line Gaussian integral (exact for one active coordinate);
# -log Φ(u) mirrors the error of the interior formula at standardized distance u from the
# edge, so c(0) = 0: the value is continuous when a mode reaches the edge and interior
# modes keep their value.

# RE distribution constructors without a finite support edge of finite log density.
const _EDGE_FREE_RE_TYPES = (
    :Normal, :MvNormal, :LogNormal, :MvLogNormal, :TDist, :MvTDist, :Cauchy, :Logistic,
    :Laplace, :Gumbel, :SkewNormal, :NormalizingPlanarFlow,
)

function _edge_possible(dm::DataModel)
    types = get_re_types(get_random(get_model(dm)))
    return any(s -> !(s in _EDGE_FREE_RE_TYPES), values(types))
end

function _edge_support(d)
    return try
        (Float64(_laplace_value(minimum(d))), Float64(_laplace_value(maximum(d))))
    catch
        (-Inf, Inf)
    end
end

# f(j, re, d) for every free scalar level of the batch: coordinate j of b, RE name, distribution.
function _edge_foreach_coord(f::F, dm::DataModel, info::REBatchInfo, dists) where {F}
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    for (ri, re) in enumerate(re_names)
        rinfo = get_re_info(info)[ri]
        get_is_scalar(rinfo) || continue
        map = get_re_map(rinfo)
        for (li, level_id) in enumerate(get_levels(map))
            idx = map.level_to_index[level_id]
            idx == 0 && continue
            d = getproperty(dists[ri][li], re)
            d isa Distributions.UnivariateDistribution || continue
            f(first(get_ranges(rinfo)[idx]), re, d)
        end
    end
    return nothing
end

# (lo, hi) support edges per coordinate of b, or `nothing` when no coordinate has one.
function _edge_bounds(dm::DataModel, info::REBatchInfo, tctx)
    tctx === nothing && return nothing
    nb = get_n_b(info)
    lo = Float64[]
    hi = Float64[]
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        l, h = _edge_support(d)
        (isfinite(l) || isfinite(h)) || return nothing
        if isempty(lo)
            append!(lo, fill(-Inf, nb))
            append!(hi, fill(Inf, nb))
        end
        lo[j] = l
        hi[j] = h
        return nothing
    end
    return isempty(lo) ? nothing : (lo, hi)
end

# Active coordinates and the outward direction (-1 lower edge, +1 upper edge) of a mode b
# at θ, or `nothing`. Pinned coordinates equal the edge exactly (`_edge_pin`).
function _edge_active(dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, cache::_LLCache)
    get_n_b(info) == 0 && return nothing
    bounds = _edge_bounds(dm, info, _safe_theta_ctx(dm, info, _laplace_floatize(θ), cache))
    bounds === nothing && return nothing
    lo, hi = bounds
    act = Int[]
    sgn = Int[]
    for j in eachindex(lo)
        bj = _laplace_value(b[j])
        if bj == lo[j]
            push!(act, j)
            push!(sgn, -1)
        elseif bj == hi[j]
            push!(act, j)
            push!(sgn, 1)
        end
    end
    return isempty(act) ? nothing : (act, sgn)
end

_edge_c(u) = log(erfcx(u / sqrt(2))) - log(erfc(-u / sqrt(2)))

# Σ_k c(u_k) from the gradient g of log f and the Cholesky factor C of P = -H.
function _edge_corr_chol(g, C, act, sgn, ::Type{T}) where {T}
    acc = zero(T)
    n = size(C, 1)
    for (k, s) in zip(act, sgn)
        out = s * g[k]
        out > 0 || continue
        e = zeros(T, n)
        e[k] = one(T)
        acc += _edge_c(out * sqrt((C \ e)[k]))
    end
    return acc
end

function _edge_corr(g, H, act, sgn)
    T = promote_type(eltype(g), eltype(H))
    C = cholesky(Symmetric(-H); check = false)
    C.info == 0 || return convert(T, -Inf)
    return _edge_corr_chol(g, C, act, sgn, T)
end

function _edge_unvech(h, nb::Int)
    H = Matrix{eltype(h)}(undef, nb, nb)
    idx = 1
    @inbounds for j in 1:nb, i in 1:j
        H[i, j] = h[idx]
        H[j, i] = h[idx]
        idx += 1
    end
    return H
end

# ψ(g, vech H) = -1/2 logdet(-H) + Σ_k c(u_k); x = [g; vech H].
function _edge_psi(x, nb::Int, act, sgn)
    C = cholesky(Symmetric(-_edge_unvech(view(x, (nb + 1):length(x)), nb)))
    return -logdet(C) / 2 + _edge_corr_chol(view(x, 1:nb), C, act, sgn, eltype(x))
end

# Batch value at an edge mode: (log f + Σ c, logdet(-H)), same calls as the interior term.
function _edge_obj_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, bi::Int, act, sgn;
        hessian, hmode::_HessMode
    )
    infT = convert(eltype(θ), Inf)
    tctx = _objective_theta_ctx(dm, info, θ, const_cache, cache, b, hmode)
    logf = _laplace_logf_batch(dm, info, θ, b, const_cache, cache; tctx = tctx)
    logf == -Inf && return (logf = logf, logdet = infT)
    logdet, H, _ = _laplace_logdet_negH(
        dm, info, θ, b, const_cache, cache, nothing, bi;
        jitter = hessian.jitter, max_tries = hessian.max_tries, growth = hessian.growth,
        adaptive = hessian.adaptive, scale_factor = hessian.scale_factor,
        hmode = hmode, tctx = tctx
    )
    logdet == Inf && return (logf = logf, logdet = logdet)
    f = _LaplaceLogfBatch(dm, info, θ, const_cache, cache, tctx)
    bv = map(_laplace_value, b)
    g = ForwardDiff.gradient(f, bv, _logfb_grad_cfg(f, bv), Val(false))
    corr = _edge_corr(g, H, act, sgn)
    isfinite(corr) || return (logf = -infT, logdet = infT)
    return (logf = logf + corr, logdet = logdet)
end

# Support edges of the active coordinates as a function of θ.
function _edge_values(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache, act, sgn)
    out = zeros(eltype(θ), length(act))
    tctx = _build_theta_ctx(dm, info, θ, cache)
    _edge_foreach_coord(dm, info, tctx.dists) do j, _, d
        i = findfirst(==(j), act)
        i === nothing && return nothing
        out[i] = sgn[i] == -1 ? minimum(d) : maximum(d)
        return nothing
    end
    return out
end

# An outer ForwardDiff pass (Dual θ) sees the Float64 mode as a constant: give the active
# coordinates the partials of their edge and the free ones those of the restricted
# implicit-function derivative (as `_laplace_lift_bstar` does for interior modes).
_edge_lift_bstar(dm, info, θ, b, const_cache, cache, act, sgn, free) = b
function _edge_lift_bstar(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray{<:ForwardDiff.Dual}, b,
        const_cache::REConstantsCache, cache::_LLCache, act, sgn, free
    )
    bv = map(_laplace_value, b)
    bl = convert(Vector{eltype(θ)}, bv)
    e = _edge_values(dm, info, θ, cache, act, sgn)
    for (i, k) in enumerate(act)
        bl[k] = bv[k] + (e[i] - ForwardDiff.value(e[i]))
    end
    isempty(free) && return bl
    H = _laplace_hessian_b(dm, info, _laplace_floatize(θ), bv, const_cache, cache, nothing, 1)
    g = ForwardDiff.gradient(bw -> _laplace_logf_batch(dm, info, θ, bw, const_cache, cache), bl)
    Δ = (-H[free, free]) \ g[free]
    bl[free] .= bv[free] .+ (Δ .- ForwardDiff.value.(Δ))
    return bl
end

# Value and θ-gradient of the batch term at an edge mode. Ψ = ψ(log f, g, vech H) with the
# total derivative dΨ/dθ = ∂Ψ/∂θ + (db̂/dθ)' ∂Ψ/∂b, db̂_A/dθ = de_A/dθ and
# db̂_F/dθ = (-H_FF)⁻¹ (∂g_F/∂θ + H_FA de_A/dθ) with the exact Hessian.
function _edge_grad_batch(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, bi::Int, act, sgn;
        hessian, hmode::_HessMode, bstar_cache = nothing
    )
    nb = length(b)
    nθ = length(θ)
    axs = getaxes(θ)
    infT = convert(eltype(θ), Inf)
    infeasible = (logf = -infT, logdet = infT, grad = ComponentArray(zeros(nθ), axs))
    val = _edge_obj_term(
        dm, info, θ, b, const_cache, cache, bi, act, sgn; hessian = hessian, hmode = hmode
    )
    (val.logf == -Inf || val.logdet == Inf) && return infeasible
    free = setdiff(1:nb, act)
    dE = ForwardDiff.jacobian(θv -> _edge_values(dm, info, θv, cache, act, sgn), θ)
    b = _edge_lift_bstar(dm, info, θ, b, const_cache, cache, act, sgn, free)
    logf_at(θv, bv) = _laplace_logf_batch(dm, info, θv, bv, const_cache, cache)
    grad_at(θv, bv) = ForwardDiff.gradient(bw -> logf_at(θv, bw), bv)
    curv_at(θv, bv) = _vech(
        _build_hess_b(hmode, dm, info, θv, bv, const_cache, cache, nothing, bi; ctx = "edge")
    )
    Fθ = θv -> vcat(logf_at(θv, b), grad_at(θv, b), curv_at(θv, b))
    Fb = bv -> vcat(grad_at(θ, bv), curv_at(θ, bv))
    v0 = Fθ(θ)
    Jθ = ForwardDiff.jacobian(Fθ, θ)
    Jb = ForwardDiff.jacobian(Fb, b)
    g0 = v0[2:(nb + 1)]
    x0 = v0[2:end]
    negH_definite_without_jitter(_edge_unvech(view(x0, (nb + 1):length(x0)), nb)) ||
        return infeasible
    w = ForwardDiff.gradient(x -> _edge_psi(x, nb, act, sgn), x0)
    wg = w[1:nb]
    wh = w[(nb + 1):end]
    Gθ = Jθ[2:(nb + 1), :]
    dθ = Jθ[1, :] .+ Gθ' * wg .+ Jθ[(nb + 2):end, :]' * wh
    Hex = Jb[1:nb, :]
    Hex = (Hex .+ Hex') ./ 2
    db = g0 .+ Hex * wg .+ Jb[(nb + 1):end, :]' * wh
    dbdθ = zeros(promote_type(eltype(Jθ), eltype(Jb), eltype(dE)), nb, nθ)
    dbdθ[act, :] .= dE
    if !isempty(free)
        Pff = -Hex[free, free]
        negH_definite_without_jitter(-Pff) || return infeasible
        dbdθ[free, :] .= Pff \ (Gθ[free, :] .+ Hex[free, act] * dE)
    end
    _laplace_store_predictor!(bstar_cache, bi, θ, b, dbdθ)
    grad = dθ .+ dbdθ' * db
    return (logf = val.logf, logdet = val.logdet, grad = ComponentArray(grad, axs))
end

# Primal active-set Newton ascent of log f over the box [lo, hi] from b0 (Float64 θ).
# Coordinates on an edge (or, with the gradient `g0` of a failed interior solve, pushed
# toward one) start active and are set exactly to the edge; a free coordinate that reaches
# an edge becomes active, an active one whose slope points inward is released. Returns
# (b, logf, g_norm) with g_norm the gradient norm over the free coordinates, or `nothing`
# when no coordinate stays active or the iteration fails.
function _edge_pin(f::F, b0, g0, lo, hi, gtol::Float64; maxiters::Int = 50) where {F}
    nb = length(b0)
    b = collect(Float64, b0)
    act = zeros(Int, nb)
    for j in 1:nb
        if b[j] == lo[j] || (g0 !== nothing && isfinite(lo[j]) && g0[j] < -gtol)
            act[j] = -1
            b[j] = lo[j]
        elseif b[j] == hi[j] || (g0 !== nothing && isfinite(hi[j]) && g0[j] > gtol)
            act[j] = 1
            b[j] = hi[j]
        end
    end
    any(!=(0), act) || return nothing
    tight = min(gtol, 1.0e-8)
    rc = ForwardDiff.DiffResults.HessianResult(b)
    cfg = _logfb_hess_cfg(f, rc, b)
    b_try = similar(b)
    fval = -Inf
    gn = Inf
    for _ in 1:maxiters
        rc = ForwardDiff.hessian!(rc, f, b, cfg, Val(false))
        fval = Float64(ForwardDiff.DiffResults.value(rc))
        g = ForwardDiff.DiffResults.gradient(rc)
        H = ForwardDiff.DiffResults.hessian(rc)
        (isfinite(fval) && all(isfinite, g) && all(isfinite, H)) || return nothing
        for j in 1:nb
            (act[j] == -1 && g[j] > 0) && (act[j] = 0)
            (act[j] == 1 && g[j] < 0) && (act[j] = 0)
        end
        free = findall(==(0), act)
        gn = isempty(free) ? 0.0 : maximum(abs, view(g, free))
        gn <= tight && break
        chol, _ = _laplace_cholesky_negH(
            H[free, free]; jitter = 1.0e-6, max_tries = 8, growth = 10.0,
            adaptive = true, scale_factor = 1.0e-6
        )
        (chol === nothing || chol.info != 0) && break
        Δ = chol \ g[free]
        α = 1.0
        moved = false
        clamped = false
        while α >= 1.0e-8
            copyto!(b_try, b)
            pred = 0.0
            clamped = false
            for (i, j) in enumerate(free)
                b_try[j] = clamp(b[j] + α * Δ[i], lo[j], hi[j])
                clamped |= b_try[j] == lo[j] || b_try[j] == hi[j]
                pred += g[j] * (b_try[j] - b[j])
            end
            if b_try == b
                break
            end
            f_try = f(b_try)
            if isfinite(f_try) && pred > 0 && f_try >= fval + 1.0e-4 * pred
                b, b_try = b_try, b
                moved = true
                break
            end
            α /= 2
        end
        (moved || clamped) || break
        for j in free
            b[j] == lo[j] && (act[j] = -1)
            b[j] == hi[j] && (act[j] = 1)
        end
    end
    any(!=(0), act) || return nothing
    # the loop can end right after a step: test the returned point itself
    g = ForwardDiff.gradient(f, b, _logfb_grad_cfg(f, b), Val(false))
    fval = Float64(f(b))
    (isfinite(fval) && all(isfinite, g)) || return nothing
    gn = 0.0
    for j in 1:nb
        act[j] == 0 ? (gn = max(gn, abs(g[j]))) : (act[j] * g[j] >= 0 || return nothing)
    end
    gn <= gtol || return nothing
    return (b = b, logf = fval, g_norm = gn)
end

function _edge_store!(cache::_LaplaceCache, bi::Int, r)
    _laplace_store_bstar!(cache, bi, r.b)
    _laplace_store_mode_hess!(cache.hess_cache, bi, r.b, nothing, r.logf, nothing)
    return nothing
end

# Warm start with coordinates on an edge (the previous constrained mode): solve the
# constrained problem from it directly. Returns true when the batch is done.
function _edge_pin_warm!(
        cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ_val,
        const_cache::REConstantsCache, ll_cache::_LLCache, tctx, bounds, grad_tol
    )
    w = cache.warm !== nothing ? cache.warm[bi] :
        cache.bstar_cache.has_bstar[bi] ? cache.bstar_cache.b_star[bi] : nothing
    lo, hi = bounds
    (w !== nothing && length(w) == length(lo)) || return false
    any(j -> w[j] == lo[j] || w[j] == hi[j], eachindex(lo)) || return false
    f = _LaplaceLogfBatch(dm, info, θ_val, const_cache, ll_cache, tctx)
    r = _edge_pin(f, w, nothing, lo, hi, Float64(grad_tol))
    r === nothing && return false
    _edge_store!(cache, bi, r)
    return true
end

# After an interior solve that did not reach the gradient tolerance: the constrained mode,
# when a coordinate is pushed against a support edge and the result is not worse.
function _edge_pin_solved(
        cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ_val,
        const_cache::REConstantsCache, ll_cache::_LLCache, tctx, bounds, b, logf_b, grad_tol
    )
    lo, hi = bounds
    length(b) == length(lo) || return nothing
    g, _ = _laplace_gradb_cached!(cache, bi, dm, info, θ_val, const_cache, ll_cache, b; tctx = tctx)
    all(isfinite, g) || return nothing
    f = _LaplaceLogfBatch(dm, info, θ_val, const_cache, ll_cache, tctx)
    r = _edge_pin(f, b, g, lo, hi, Float64(grad_tol))
    r === nothing && return nothing
    r.logf >= logf_b - 1.0e-8 * (1 + abs(logf_b)) || return nothing
    return r
end

# Gradient norm of a stored mode over the coordinates that are not held on an edge by an
# outward slope.
function _edge_projected_norm(dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, g, cache::_LLCache)
    act = _edge_active(dm, info, θ, b, cache)
    act === nothing && return maximum(abs, g)
    gn = zero(eltype(g))
    for j in eachindex(g)
        i = findfirst(==(j), act[1])
        (i !== nothing && act[2][i] * g[j] > 0) && continue
        gn = max(gn, abs(g[j]))
    end
    return gn
end

# Post-fit summary of edge modes at the estimate: REs and level counts with the one-sided
# approximation applied (`handled`), and with a mode pushed against an edge that was not
# pinned (`unhandled`: log density not finite at the edge, or the edge solve failed).
function _edge_report(
        ebe_cache::_LaplaceCache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, grad_tol
    )
    handled = Dict{Symbol, Int}()
    unhandled = Dict{Symbol, Int}()
    (ebe_cache.edge && eltype(θu) <: AbstractFloat) || return (handled, unhandled)
    ll_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    tol = 100 * Float64(grad_tol)
    for (bi, info) in enumerate(batch_infos)
        get_n_b(info) == 0 && continue
        b = ebe_cache.bstar_cache.b_star[bi]
        length(b) == get_n_b(info) || continue
        tctx = _safe_theta_ctx(dm, info, θu, ll_local)
        bounds = _edge_bounds(dm, info, tctx)
        bounds === nothing && continue
        lo, hi = bounds
        g, _ = _laplace_gradb_cached!(ebe_cache, bi, dm, info, θu, const_cache, ll_local, b)
        _edge_foreach_coord(dm, info, tctx.dists) do j, re, _
            for (e, s) in ((lo[j], -1), (hi[j], 1))
                isfinite(e) || continue
                out = s * g[j]
                if b[j] == e
                    out > 0 && (handled[re] = get(handled, re, 0) + 1)
                elseif isfinite(out) && out > tol && abs(b[j] - e) <= 1.0e-3 * max(1.0, abs(e), abs(b[j]))
                    unhandled[re] = get(unhandled, re, 0) + 1
                end
            end
            return nothing
        end
    end
    return (handled, unhandled)
end

_edge_count_text(d) = join(("$(re) ($(n) level$(n == 1 ? "" : "s"))" for (re, n) in sort!(collect(d); by = first)), ", ")

# Emits the edge-mode note (one-sided approximation applied) or warning (not applied) and
# returns whether the fit has to be marked not converged.
function _edge_postfit(
        ebe_cache::_LaplaceCache, dm::DataModel, batch_infos, θu::ComponentArray,
        const_cache, ll_cache, grad_tol, label::AbstractString
    )
    handled, unhandled = _edge_report(ebe_cache, dm, batch_infos, θu, const_cache, ll_cache, grad_tol)
    isempty(handled) ||
        @info "$(label): empirical Bayes modes lie on the support edge of the random effect(s) $(_edge_count_text(handled)) at the estimate. The one-sided Laplace approximation is used for these levels. GHQuadrature or an unbounded reparameterisation (e.g. a Normal random effect on the log scale) does not depend on it."
    isempty(unhandled) && return false
    @warn "$(label): empirical Bayes modes are pushed against the support edge of the random effect(s) $(_edge_count_text(unhandled)) at the estimate, and the one-sided Laplace approximation could not be applied there (the log density is not finite at the edge, or the constrained mode was not found). The interior Laplace formula was used for these levels, which is biased at an edge. Use GHQuadrature or an unbounded reparameterisation (e.g. a Normal random effect on the log scale). The fit is marked as not converged."
    return true
end
