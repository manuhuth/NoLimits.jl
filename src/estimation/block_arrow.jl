# Block-arrow batches (#408). With nested random effects (e.g. subject-level REs inside
# experiment-level REs) one batch holds all individuals of an experiment, with crossed ones all
# individuals linked through a level. Its log-joint is
# a sum of per-individual terms, each depending on the individual's own levels and the
# shared ones, so -∇²_b log f is block diagonal over the own blocks plus a dense coupling
# to the shared block. Derivatives are taken per individual on single-individual
# sub-batches (the existing batch functions, unchanged) and assembled; the Newton step,
# log-determinant, inverse blocks and db*/dθ go through the Schur complement on the
# shared block. Per-individual results land in their own slots and are reduced serially
# in index order, so the result does not depend on who filled the slots (`pool`).

# A batch is structured when it has >= 2 individuals, a shared block (indices touched by >= 2
# individuals), and either this block or every individual's own dimension is at most half the
# batch dimension; other batches keep the dense path.
struct _BAStructure{I}
    info::REBatchInfo             # parent batch (identity key)
    subs::Vector{I}               # one single-individual sub-batch per individual
    maps::Vector{Vector{Int}}     # sub-batch position -> parent b index
    lidx::Vector{Vector{Vector{Int}}}  # per RE: sub-batch level -> parent level index
    own::Vector{Vector{Int}}      # sub-batch positions of the individual's own indices
    ownglob::Vector{Vector{Int}}  # their parent b indices
    shl::Vector{Vector{Int}}      # sub-batch positions of shared indices
    shg::Vector{Vector{Int}}      # their positions in the shared block
    shared::Vector{Int}           # parent b indices of the shared block
    max_dim::Int                  # largest sub-batch dimension
end

# Sub-batch of individual `i`: every free level `i` touches (so η and the FOCE prior mean
# are complete), with the parent's representative per level. `_re_free_prior_logf` counts
# a level's prior only in the sub-batch of its representative, so the prior terms of all
# sub-batches sum to the parent's. `level_to_index` is a Dict: the parent's array is
# shared across batches and must not be written.
function _ba_sub_batch(dm::DataModel, info::REBatchInfo, i::Int, const_cache::REConstantsCache)
    rc = get_laplace_cache(get_re_group_info(dm))
    glob = Int[]
    pos = 0
    re_info = Vector{Any}(undef, length(get_re_info(info)))
    lidx = Vector{Vector{Int}}(undef, length(re_info))
    for (ri, pinfo) in enumerate(get_re_info(info))
        plti = get_level_to_index(get_re_map(pinfo))
        levels, reps, ranges, pl = Int[], Int[], UnitRange{Int}[], Int[]
        lti = Dict{Int, Int}()
        d = get_dim(pinfo)
        for id in get_ind_level_ids(rc)[i][ri]
            (const_cache.is_const[ri][id] || haskey(lti, id)) && continue
            pidx = plti[id]
            push!(levels, id)
            push!(pl, pidx)
            push!(reps, get_reps(pinfo)[pidx])
            lti[id] = length(levels)
            push!(ranges, (pos + 1):(pos + d))
            pos += d
            append!(glob, get_ranges(pinfo)[pidx])
        end
        re_info[ri] = RELevelInfo(_REMap(levels, lti), ranges, reps, d, get_is_scalar(pinfo), pinfo.nat_dim, pinfo.chart)
        lidx[ri] = pl
    end
    return REBatchInfo([i], identity.(re_info), pos), glob, lidx
end

# Normal random effects whose levels have a known correlation matrix K (`re_correlation` of the
# DataModel): joint prior = independent prior * exp(c) with
# c = -1/2 log det K - 1/2 u'(inv(K) - I)u, u = (b - μ) ./ σ. The coupling is one more term of
# the block-arrow sum: a last block without own effects that touches the whole shared block.

# Per correlated effect: positions in b, means and SDs of the levels at θ, inv(K) - I.
function _corr_terms(dm::DataModel, info::REBatchInfo, θ, cache)
    corr = _re_corr(dm)
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    return map([(ri, re) for (ri, re) in enumerate(names) if haskey(corr, re)]) do (ri, re)
        rinfo = get_re_info(info)[ri]
        ids = get_levels(get_re_map(rinfo))
        c = corr[re]
        ds = [getproperty(_level_re_dists(nothing, dm, rinfo, ri, li, θ_re, cache), re)::Normal for li in eachindex(ids)]
        (; p = [first(r) for r in get_ranges(rinfo)], μ = [d.μ for d in ds], σ = [d.σ for d in ds], K1 = c.K1[ids, ids], c.ld)
    end
end

# The terms at θ and their b-Hessian on the shared block, built once per θ.
function _ba_corr(st, dm::DataModel, θ, cache)
    _re_corr(dm) === nothing && return nothing
    terms = _corr_terms(dm, st.info, θ, cache)
    H = zeros(length(st.shared), length(st.shared))
    for t in terms
        q = [searchsortedfirst(st.shared, j) for j in t.p]
        H[q, q] .= .-t.K1 ./ (t.σ .* t.σ')
    end
    return (; terms, H)
end

_corr_value(terms, b) = sum(terms) do t
    u = (b[t.p] .- t.μ) ./ t.σ
    -(t.ld + dot(u, t.K1, u)) / 2
end
function _corr_grad!(g, terms, b)
    for t in terms
        g[t.p] .-= (t.K1 * ((b[t.p] .- t.μ) ./ t.σ)) ./ t.σ
    end
    return g
end
# θ-derivatives of the coupling: of its value, of its b-gradient and of log det(-H) at fixed b.
function _corr_theta!(grad_logf, Gθ, gld_θ, terms, dm, info, θ, b, cache, Sinv, shared)
    axs = getaxes(θ)
    J = ForwardDiff.jacobian(collect(θ)) do x
        reduce(vcat, [vcat(t.μ, t.σ) for t in _corr_terms(dm, info, ComponentArray(x, axs), cache)])
    end
    pos = 0
    for t in terms
        n = length(t.p)
        dμ, dσ = J[(pos + 1):(pos + n), :], J[(pos + n + 1):(pos + 2n), :]
        pos += 2n
        u = (b[t.p] .- t.μ) ./ t.σ
        Ku = t.K1 * u
        du = .-(dμ .+ u .* dσ) ./ t.σ
        q = [searchsortedfirst(shared, j) for j in t.p]
        grad_logf .-= du' * Ku
        Gθ[t.p, :] .+= Ku ./ t.σ .^ 2 .* dσ .- (t.K1 * du) ./ t.σ
        w = vec(sum(Sinv[q, q] .* t.K1 ./ (t.σ .* t.σ'); dims = 2))
        gld_θ .-= 2 .* (dσ' * (w ./ t.σ))
    end
    return nothing
end

# Cold start of a batch with correlated effects: the mode of every individual alone, averaged
# over the individuals of a level. From the prior means the joint search can end in a worse mode.
function _corr_own_start(st::_BAStructure, dm::DataModel, θ, const_cache, cache, b0, tctx; kwargs...)
    s, n = zero(b0), zero(b0)
    for (k, sub) in enumerate(st.subs)
        m = st.maps[k]
        isempty(m) && continue
        sol = _laplace_try_solve(
            dm, sub, θ, const_cache, cache, _init_laplace_ad_cache(1), 1, b0[m];
            tctx = _ba_sub_ctx(st, tctx, k), structure = nothing, pool = nothing, kwargs...
        )
        s[m] .+= sol === nothing ? b0[m] : sol.u
        n[m] .+= 1
    end
    return s ./ n
end

@once function _ba_structure(dm::DataModel, info::REBatchInfo, const_cache::REConstantsCache)
    inds = get_inds(info)
    nb = get_n_b(info)
    length(inds) >= 2 || return nothing
    built = [_ba_sub_batch(dm, info, i, const_cache) for i in inds]
    subs = [s for (s, _, _) in built]
    maps = [m for (_, m, _) in built]
    count = zeros(Int, nb)
    for m in maps, j in m
        count[j] += 1
    end
    corr = _re_corr(dm)
    if corr !== nothing      # correlated levels are shared, also when one individual touches them
        for (ri, re) in enumerate(get_re_names(get_laplace_cache(get_re_group_info(dm)))), r in get_ranges(get_re_info(info)[ri])
            haskey(corr, re) && (count[r] .+= 1)
        end
    end
    shared = findall(>=(2), count)
    ns = length(shared)
    # The saving is the small sub-batches, also when most effects are shared (crossed groups).
    # Correlated effects always take this path: the dense one leaves K out of FOCEI's curvature.
    corr !== nothing || (ns >= 1 && 2 * min(ns, maximum(length, maps)) <= nb) || return nothing
    shpos = zeros(Int, nb)
    shpos[shared] .= 1:ns
    own = [findall(j -> count[j] == 1, m) for m in maps]
    shl = [findall(j -> count[j] >= 2, m) for m in maps]
    return _BAStructure(
        info, subs, corr === nothing ? maps : vcat(maps, [shared]), [l for (_, _, l) in built], own, [m[o] for (m, o) in zip(maps, own)], shl,
        [shpos[m[s]] for (m, s) in zip(maps, shl)], shared,
        maximum(length, maps)
    )
end

# Structures of `batch_infos`, memoized in the EBE cache (keyed by the batch vector).
@once function _ba_structures!(
        ebe::_LaplaceCache, dm::DataModel, batch_infos::Vector{REBatchInfo},
        const_cache::REConstantsCache
    )
    s = ebe.structures
    s !== nothing && s[1] === batch_infos && return s[2]
    sts = Union{Nothing, _BAStructure}[_ba_structure(dm, info, const_cache) for info in batch_infos]
    ebe.structures = (batch_infos, sts)
    return sts
end

@inline function _ba_get(ebe::_LaplaceCache, bi::Int, info::REBatchInfo)
    s = ebe.structures
    s === nothing && return nothing
    st = (s[2]::Vector{Union{Nothing, _BAStructure}})[bi]
    return st !== nothing && st.info === info ? st : nothing
end

# f(k, cache) for every individual k: serially on `cache`, or on the task-owned slots of
# `pool` (within-batch threading). `f` may write only slot k of its outputs and must not
# assign a name that is also a local of the enclosing function (that local would be one
# variable shared by all tasks).
function _ba_foreach(f, n::Int, cache, pool)
    if pool === nothing
        for k in 1:n
            f(k, cache)
        end
    else
        try
            _greedy_foreach((k, c) -> f(k, pool[c]), n, length(pool))
        catch err
            # rethrow the task's own exception, as the serial loop would raise it
            err isa CompositeException || rethrow()
            e = first(err.exceptions)
            throw(e isa TaskFailedException ? e.task.exception : e)
        end
    end
    return nothing
end

# Factorization of A = -H = [blockdiag(A_oo) B; Bᵀ D]: Cholesky of each own block,
# M_k = A_oo,k \ B_k and of the Schur complement S = D - Σ B_kᵀ M_k. B_k and M_k hold only the
# shared columns that individual k touches.
struct _BAFactor{T, C, SC}
    chols::Vector{C}
    M::Vector{Matrix{T}}
    B::Vector{Matrix{T}}
    S::SC
    logdet::T
end

# `nothing` when A + jit·|diag A| is not positive definite (or not finite): A is positive
# definite iff every own block and the Schur complement are, so this is the un-jittered
# definiteness test of `negH_definite_without_jitter` at jit = 0. The shift is relative to the
# diagonal: a raw one leaves no step along a direction of small curvature (#650).
_ba_shift(jit, d) = Diagonal([jit * (iszero(x) ? one(x) : abs(x)) for x in d])
function _ba_factor(st::_BAStructure, Hs::AbstractVector, jit::Real = 0)
    T = eltype(first(Hs))
    ns = length(st.shared)
    n = length(st.subs)
    # a last block beyond the individuals: the correlation term, on the shared block only
    corr = length(Hs) > n
    corr && !all(isfinite, last(Hs)) && return nothing
    D = corr ? Matrix{T}(-last(Hs)) : zeros(T, ns, ns)
    dD = diag(D)
    chols = Vector{Cholesky{T, Matrix{T}}}(undef, n)
    Ms = Vector{Matrix{T}}(undef, n)
    Bs = Vector{Matrix{T}}(undef, n)
    ld = zero(T)
    for k in 1:n
        H = Hs[k]
        all(isfinite, H) || return nothing
        A = (H .+ H') ./ -2
        o, sl, sg = st.own[k], st.shl[k], st.shg[k]
        Aoo = A[o, o]
        iszero(jit) || (Aoo += _ba_shift(jit, diag(Aoo)))
        c = _small_cholesky(Symmetric(Aoo))
        issuccess(c) || return nothing
        Bk = A[o, sl]
        Mk = _small_ldiv(c, Bk)
        @views D[sg, sg] .+= A[sl, sl] .- Bk' * Mk
        @views dD[sg] .+= diag(A)[sl]
        chols[k], Ms[k], Bs[k] = c, Mk, Bk
        ld += 2 * sum(log, diag(c.U); init = zero(T))
    end
    iszero(jit) || (D += _ba_shift(jit, dD))
    cS = _small_cholesky(Symmetric(D))
    issuccess(cS) || return nothing
    ld += 2 * sum(log, diag(cS.U))
    return _BAFactor(chols, Ms, Bs, cS, ld)
end

# Newton-step factorization: un-jittered first, then the adaptive jitter of the dense
# Newton loops on the whole diagonal, relative to it.
function _ba_factor_jittered(
        st::_BAStructure, Hs::AbstractVector; jitter = 1.0e-6, max_tries = 8,
        growth = 10.0
    )
    F = _ba_factor(st, Hs)
    F === nothing || return F
    jit = jitter
    for _ in 1:max_tries
        F = _ba_factor(st, Hs, jit)
        F === nothing || return F
        jit *= growth
    end
    return nothing
end

# A \ R for a vector or matrix R in parent b coordinates.
function _ba_solve(st::_BAStructure, F::_BAFactor, R::AbstractVecOrMat)
    Rm = R isa AbstractVector ? reshape(R, :, 1) : R
    T = promote_type(eltype(Rm), eltype(F.logdet))
    X = zeros(T, size(Rm))
    rs = Matrix{T}(Rm[st.shared, :])
    ys = Vector{Matrix{T}}(undef, length(F.chols))
    for k in eachindex(F.chols)
        ys[k] = _small_ldiv(F.chols[k], Rm[st.ownglob[k], :])
        rs[st.shg[k], :] .-= F.B[k]' * ys[k]
    end
    xs = _small_ldiv(F.S, rs)
    X[st.shared, :] = xs
    for k in eachindex(F.chols)
        X[st.ownglob[k], :] = ys[k] .- F.M[k] * xs[st.shg[k], :]
    end
    return R isa AbstractVector ? vec(X) : X
end

# Block of A⁻¹ on individual k's sub-batch positions, from A⁻¹_ss = S⁻¹,
# A⁻¹_os = -M S⁻¹ and A⁻¹_oo = A_oo⁻¹ + M S⁻¹ Mᵀ.
function _ba_inverse_block(st::_BAStructure, F::_BAFactor, Sinv::AbstractMatrix, k::Int)
    o, sl, sg = st.own[k], st.shl[k], st.shg[k]
    m = length(st.maps[k])
    W = zeros(eltype(Sinv), m, m)
    MS = F.M[k] * Sinv[sg, sg]
    W[o, o] = _small_ldiv(F.chols[k], Matrix{eltype(W)}(I, length(o), length(o))) .+ MS * F.M[k]'
    W[o, sl] = -MS
    W[sl, o] = -MS'
    W[sl, sl] = Sinv[sg, sg]
    return W
end

# θ-context of sub-batch k: the parent's builder outputs (`pctx`, built once per θ before
# the per-individual loop, so a shared level is built once, not in every sub-batch) indexed
# by the sub-batch's levels. `nothing` when the parent context failed.
function _ba_sub_ctx(st::_BAStructure, pctx, k::Int)
    pctx === nothing && return nothing
    dists = [pctx.dists[ri][l] for (ri, l) in enumerate(st.lidx[k])]
    return _LaplaceThetaCtx(pctx.θ_re, dists, nothing)
end

function _ba_sub_ctxs(st::_BAStructure, dm::DataModel, θ, pctx, cache)
    ctxs = Any[_ba_sub_ctx(st, pctx, k) for k in eachindex(st.subs)]
    _re_corr(dm) === nothing || push!(ctxs, _ba_corr(st, dm, θ, cache))
    return ctxs
end

# Per-individual θ-contexts for one inner solve at fixed θ; `pctx`: the parent's context.
function _ba_theta_ctxs(
        st::_BAStructure, curvature, dm::DataModel, θ, const_cache, cache, pool, b;
        pctx = _safe_theta_ctx(dm, st.info, θ, cache)
    )
    ctxs = Vector{Any}(undef, length(st.subs))
    _ba_foreach(length(st.subs), cache, pool) do k, c
        sub = st.subs[k]
        t = _ba_sub_ctx(st, pctx, k)
        ctxs[k] = _newton_curvature_ctx(curvature, t, dm, sub, const_cache, c, b[st.maps[k]])
    end
    _re_corr(dm) === nothing || push!(ctxs, _ba_corr(st, dm, θ, cache))
    return ctxs
end

function _ba_logf(st::_BAStructure, dm::DataModel, θ, b, const_cache, cache, pool, ctxs)
    n = length(st.subs)
    vals = Vector{Float64}(undef, n)
    _ba_foreach(n, cache, pool) do k, c
        vals[k] = _laplace_logf_batch(
            dm, st.subs[k], θ, b[st.maps[k]], const_cache, c; tctx = ctxs[k]
        )
    end
    fval = 0.0
    for k in 1:n
        fval += vals[k]
    end
    _re_corr(dm) === nothing || (fval += _corr_value(ctxs[n + 1].terms, b))
    return fval
end

# log f, ∇_b log f and the per-individual curvature blocks at b (Float64 θ).
function _ba_grad_hess(
        st::_BAStructure, curvature, dm::DataModel, θ, b, const_cache, cache, pool, ctxs
    )
    n = length(st.subs)
    vals = Vector{Float64}(undef, n)
    gs = Vector{Vector{Float64}}(undef, n)
    Hs = Vector{Matrix{Float64}}(undef, n)
    _ba_foreach(n, cache, pool) do k, c
        sub = st.subs[k]
        bk = b[st.maps[k]]
        f = _LaplaceLogfBatch(dm, sub, θ, const_cache, c, ctxs[k])
        if curvature isa ExactHessianCurvature
            res = ForwardDiff.DiffResults.HessianResult(bk)
            r = ForwardDiff.hessian!(res, f, bk, _logfb_hess_cfg(f, res, bk), Val(false))
            vals[k] = ForwardDiff.DiffResults.value(r)
            gs[k] = copy(ForwardDiff.DiffResults.gradient(r))
            Hs[k] = copy(ForwardDiff.DiffResults.hessian(r))
        else
            vals[k] = f(bk)
            gk = similar(bk)
            Hk = _newton_grad_hess!(
                gk, curvature, f, _logfb_grad_cfg(f, bk), dm, sub, θ, bk,
                const_cache, c, ctxs[k]
            )
            Hk === nothing && (
                Hk = _build_hess_b(
                    curvature, dm, sub, θ, bk, const_cache, c, nothing, 1;
                    ctx = "newton_inner", tctx = ctxs[k]
                )
            )
            gs[k], Hs[k] = gk, Hk
        end
    end
    fval = 0.0
    grad = zeros(length(b))
    for k in 1:n
        fval += vals[k]
        @views grad[st.maps[k]] .+= gs[k]
    end
    if _re_corr(dm) !== nothing
        fval += _corr_value(ctxs[n + 1].terms, b)
        _corr_grad!(grad, ctxs[n + 1].terms, b)
        push!(Hs, ctxs[n + 1].H)
    end
    return fval, grad, Hs
end

# Newton direction from the blocks `Hs` of a structured batch. Not definite: the bounded step of the
# dense path (a growing shift can end in other modes); its cost is cubic in the batch, so batches
# with more than `max_dim` effects keep the shift.
function _ba_newton_direction(st::_BAStructure, Hs, g::Vector{Float64}, max_dim::Int)
    large = length(g) > max_dim
    F = large ? _ba_factor_jittered(st, Hs) : _ba_factor(st, Hs)
    F === nothing || return _ba_solve(st, F, g)
    large && return nothing
    H = zeros(length(g), length(g))
    for k in eachindex(Hs)
        @views H[st.maps[k], st.maps[k]] .+= Hs[k]
    end
    return _newton_direction(H, g)
end

# Damped Newton ascent of `_newton_exact_loop` / `_newton_inner_loop` on a structured
# batch: same tests, backtracking and fallback signal, with the step from the Schur solve.
function _ba_newton_solve(
        st::_BAStructure, dm::DataModel, θ::ComponentArray, const_cache, cache, pool,
        b0::Vector{Float64}, newton::NewtonInner; f0_min::Union{Nothing, Float64} = nothing,
        pctx = _safe_theta_ctx(dm, st.info, θ, cache)
    )
    curv = newton.curvature
    exact = curv isa ExactHessianCurvature   # return the blocks for `_ba_mode_indefinite`
    ctxs = _ba_theta_ctxs(st, curv, dm, θ, const_cache, cache, pool, b0; pctx = pctx)
    gh(b) = _ba_grad_hess(st, curv, dm, θ, b, const_cache, cache, pool, ctxs)
    b = copy(b0)
    fval, g, Hs = gh(b)
    f0_min === nothing || (isfinite(fval) && fval > f0_min) || return nothing
    isfinite(fval) || return _NewtonSol(b, -Inf, Inf, false)
    for _ in 1:(newton.maxiters)
        gn = maximum(abs, g)
        isfinite(gn) || return _NewtonSol(b, fval, Inf, false)
        Δ = _ba_newton_direction(st, Hs, g, newton.max_dim)
        gn <= newton.g_abstol && _newton_at_mode(newton.g_abstol, g, Δ, fval) &&
            return _NewtonSol(b, fval, gn, true, exact ? Hs : nothing)
        Δ === nothing && return _NewtonSol(b, fval, gn, false)
        slope = dot(g, Δ)
        (isfinite(slope) && slope > 0) || return _NewtonSol(b, fval, gn, false)
        α = 1.0
        accepted = false
        Δmax = maximum(abs, Δ)
        while α >= newton.alpha_min
            _newton_small_step(newton, α * Δmax, slope, fval) &&
                return _NewtonSol(b, fval, gn, true, exact ? Hs : nothing)
            b_try = b .+ α .* Δ
            if α == 1.0
                f_try, g_try, H_try = gh(b_try)
                gn_try = maximum(abs, g_try)
                # full step at the mode up to solver noise in log f (see `_newton_exact_loop`)
                isfinite(f_try) && f_try >= fval - 1.0e-8 * (1 + abs(fval)) &&
                    gn_try <= newton.g_abstol && _newton_at_mode(
                    newton.g_abstol, g_try, _ba_newton_direction(st, H_try, g_try, newton.max_dim), f_try
                ) && return _NewtonSol(b_try, f_try, gn_try, true, exact ? H_try : nothing)
            else
                f_try = _ba_logf(st, dm, θ, b_try, const_cache, cache, pool, ctxs)
            end
            if isfinite(f_try) && f_try >= fval + 1.0e-4 * α * slope
                b = b_try
                if α == 1.0
                    fval, g, Hs = f_try, g_try, H_try
                else
                    fval, g, Hs = gh(b)
                end
                accepted = true
                break
            end
            α /= 2
        end
        accepted || return _newton_stalled(newton, b, fval, gn, slope)
    end
    gn = maximum(abs, g)
    return _NewtonSol(b, fval, isfinite(gn) ? gn : Inf, false)
end

# `_laplace_mode_indefinite` on a structured batch: the exact per-individual blocks, tested
# by the block factorization, so no dense Hessian is formed. `Hs`: exact blocks at `b` left
# by `_ba_newton_solve`.
function _ba_mode_indefinite(
        st::_BAStructure, dm::DataModel, θ::ComponentArray, b, const_cache, cache, pool, pctx,
        Hs = nothing
    )
    Hs isa AbstractVector{<:AbstractMatrix} && return _ba_factor(st, Hs) === nothing
    curv = ExactHessianCurvature()
    Hs = try
        ctxs = _ba_theta_ctxs(st, curv, dm, θ, const_cache, cache, pool, b; pctx = pctx)
        _ba_grad_hess(st, curv, dm, θ, b, const_cache, cache, pool, ctxs)[3]
    catch err
        _is_numeric_error(err) || rethrow(err)
        return false
    end
    return _ba_factor(st, Hs) === nothing
end

# log f(b) and logdet(-H(b)) of a structured batch (Float64 θ); logdet = Inf when -H is
# not positive definite without jitter, logf = -Inf when log f is not finite.
function _ba_objective_batch(
        st::_BAStructure, dm::DataModel, θ::ComponentArray, b, const_cache, cache, pool,
        hmode
    )
    n = length(st.subs)
    vals = Vector{Float64}(undef, n)
    Hs = Vector{Matrix{Float64}}(undef, n)
    pctx = _safe_theta_ctx(dm, st.info, θ, cache)
    _ba_foreach(n, cache, pool) do k, c
        sub = st.subs[k]
        bk = b[st.maps[k]]
        tctx = _objective_theta_ctx(
            dm, sub, θ, const_cache, c, bk, hmode; tctx = _ba_sub_ctx(st, pctx, k)
        )
        vals[k] = _laplace_logf_batch(dm, sub, θ, bk, const_cache, c; tctx = tctx)
        isfinite(vals[k]) || return
        Hs[k] = _build_hess_b(
            hmode, dm, sub, θ, bk, const_cache, c, nothing, 1; ctx = "logdet", tctx = tctx
        )
    end
    logf = 0.0
    for k in 1:n
        isfinite(vals[k]) || return (logf = -Inf, logdet = Inf)
        logf += vals[k]
    end
    corr = _ba_corr(st, dm, θ, cache)
    if corr !== nothing
        logf += _corr_value(corr.terms, b)
        push!(Hs, corr.H)
    end
    F = _ba_factor(st, Hs)
    return (logf = logf, logdet = F === nothing ? Inf : F.logdet)
end

# Dense -H of the objective's curvature at the mode `b` (post-fit checks), summed from the
# per-individual blocks on a structured batch.
@once function _mode_negH(
        ebe_cache::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache, cache, hmode::_HessMode, pctx
    )
    negH(sub, bk, i, ctx) = -_build_hess_b(
        hmode, dm, sub, θ, bk, const_cache, cache, nothing, i; ctx = "postfit",
        tctx = _objective_theta_ctx(dm, sub, θ, const_cache, cache, bk, hmode; tctx = ctx)
    )
    st = _ba_get(ebe_cache, bi, info)
    st === nothing && return negH(info, b, bi, pctx)
    M = zeros(length(b), length(b))
    for k in eachindex(st.subs)
        mk = st.maps[k]
        @views M[mk, mk] .+= negH(st.subs[k], b[mk], 1, _ba_sub_ctx(st, pctx, k))
    end
    corr = _ba_corr(st, dm, θ, cache)
    corr === nothing || (M[st.shared, st.shared] .-= corr.H)
    return M
end

# `_laplace_grad_batch` (one-pass trace-gradient branch) on a structured batch. Returns
# `nothing` when a sub-batch has no one-pass derivatives; the caller then takes the dense
# path. `kink`: the active kinks of the mode (`_kink_active_set`), or nothing.
function _ba_grad_batch(
        st::_BAStructure, dm::DataModel, θ::ComponentArray, b, const_cache, cache, pool,
        bi::Int; hmode::_HessMode = _ExactHess(), bstar_cache = nothing, kink = nothing,
        hess_sink = Any[]
    )
    n = length(st.subs)
    nb, nθ = length(b), length(θ)
    axs = getaxes(θ)
    split = _theta_split_obs_re(dm, θ)
    vals = Vector{Float64}(undef, n)
    Hs = Vector{Matrix{Float64}}(undef, n)
    gls = Vector{Vector{Float64}}(undef, n)
    ds = Vector{Union{Nothing, _OnePassDerivs}}(nothing, n)
    pctx = _safe_theta_ctx(dm, st.info, θ, cache)
    # FOCE: the shared levels' dual prior means, reused across the sub-batches
    okw = _foce_of(hmode) || _is_foce(cache) ? (; shared_means = _SharedMeans()) : (;)
    _ba_foreach(n, cache, pool) do k, c
        sub = st.subs[k]
        bk = b[st.maps[k]]
        tctx = _objective_theta_ctx(
            dm, sub, θ, const_cache, c, bk, hmode; tctx = _ba_sub_ctx(st, pctx, k)
        )
        vals[k] = _laplace_logf_batch(dm, sub, θ, bk, const_cache, c; tctx = tctx)
        isfinite(vals[k]) || return
        dk = _onepass_logdet_derivatives(
            hmode, dm, sub, θ, bk, const_cache, c, tctx; split = split, okw...
        )
        ds[k] = dk
        dk === nothing && return
        gls[k] = dk.grad_logf !== nothing ? dk.grad_logf : _logftheta_gradient(
                _LaplaceLogfTheta(dm, sub, bk, const_cache, c), θ
            )
        Hs[k] = hmode isa ExactHessianCurvature ? dk.Hex : _build_hess_b(
                hmode, dm, sub, θ, bk, const_cache, c, nothing, 1;
                ctx = "logdet", tctx = tctx
            )
    end
    fail = (logf = -Inf, logdet = Inf, grad = ComponentArray(zeros(nθ), axs))
    logf = 0.0
    for k in 1:n
        isfinite(vals[k]) || return fail
        ds[k] === nothing && return nothing
        logf += vals[k]
    end
    corr = _ba_corr(st, dm, θ, cache)
    if corr !== nothing
        logf += _corr_value(corr.terms, b)
        push!(Hs, corr.H)
    end
    F = _ba_factor(st, Hs)
    F === nothing && return fail
    grad_logf = zeros(nθ)
    Gθ = zeros(nb, nθ)
    gld_θ = zeros(nθ)
    gld_b = zeros(nb)
    g_b = zeros(nb)
    Sinv = inv(F.S)
    for k in 1:n
        d = ds[k]
        m = st.maps[k]
        grad_logf .+= gls[k]
        @views Gθ[m, :] .+= d.Gθ
        w = _vech_weights!(Vector{Float64}(undef, _ntri(length(m))), _ba_inverse_block(st, F, Sinv, k))
        gld_θ .-= d.Jθ' * w
        @views gld_b[m] .-= d.Jb' * w
        d.g === nothing || (@views g_b[m] .+= d.g)
    end
    if corr !== nothing
        _corr_theta!(grad_logf, Gθ, gld_θ, corr.terms, dm, st.info, θ, b, cache, Sinv, st.shared)
        _corr_grad!(g_b, corr.terms, b)
    end
    # a mode at a kink: active-set derivative (laplace_kink.jl), as on the dense path
    ksens = kink === nothing ? nothing : _restate_sens(
            Base.invokelatest(_ba_kink_sensitivity, st, dm, θ, b, const_cache, cache, pool, kink), eltype(θ)
        )
    if ksens !== nothing
        _laplace_store_predictor!(bstar_cache, bi, θ, b, ksens.dbdθ)
        grad = ksens.grad_logf .- 0.5 .* (gld_θ .+ vec(gld_b' * ksens.dbdθ))
        return (logf = logf, logdet = F.logdet, grad = ComponentArray(grad, axs))
    end
    # db*/dθ needs the exact Hessian (see `_laplace_grad_batch`); at a saddle of log f its
    # dense LU (`_laplace_saddle_lu`)
    Fb = F
    lu_x = nothing
    if !(hmode isa ExactHessianCurvature)
        Fx = _ba_factor(st, corr === nothing ? [d.Hex for d in ds] : vcat([d.Hex for d in ds], [corr.H]))
        if Fx === nothing
            Hx = zeros(nb, nb)
            for k in 1:n
                m = st.maps[k]
                @views Hx[m, m] .+= ds[k].Hex
            end
            corr === nothing || (Hx[st.shared, st.shared] .+= corr.H)
            lu_x = _laplace_saddle_lu(Hx)
        else
            Fb = Fx
        end
    end
    dbdθ = lu_x === nothing ? _ba_solve(st, Fb, Gθ) : lu_x \ Gθ
    _laplace_store_predictor!(bstar_cache, bi, θ, b, dbdθ)
    # last term: inexact mode, as in `_laplace_grad_batch`
    grad = grad_logf .- 0.5 .* (gld_θ .+ vec(gld_b' * dbdθ)) .+ dbdθ' * g_b
    if !isempty(hess_sink)
        db = let Fb = Fb, lu_x = lu_x
            G -> lu_x === nothing ? _ba_solve(st, Fb, G) : lu_x \ G
        end
        hess_sink[bi] = (; hmode, st, b = copy(b), W = Sinv, F, Hs, ds, db, λ = 0.5 .* db(gld_b))
    end
    return (logf = logf, logdet = F.logdet, grad = ComponentArray(grad, axs))
end

# `_kink_sensitivity` on a structured (block-arrow) batch at a Float64 θ: the branch
# quantities are sums of per-individual terms (each active observation belongs to one
# individual), taken on the single-individual sub-batches and assembled. `nothing`: no
# result (the caller keeps the smooth formula, as the dense path does). Batches with modes
# held on an edge take `_edge_grad_batch`, so `ks` has no edge rows here.
function _ba_kink_sensitivity(
        st::_BAStructure, dm::DataModel, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, pool, ks::_KinkSet
    )
    steps = _kink_steps(ks)
    steps === nothing && return nothing
    _, u, p, t = steps
    # active observation r -> individual k and its position in the sub-batch
    n = length(st.subs)
    offs = cumsum(vcat(0, [length(_focei_obs_values_batch(dm, sub, cache)) for sub in st.subs]))
    rows = [Int[] for _ in 1:n]
    lsel = [Int[] for _ in 1:n]
    for (r, j) in enumerate(ks.sel)
        k = searchsortedlast(offs, j - 1)
        1 <= k <= n || return nothing
        push!(rows[k], r)
        push!(lsel[k], j - offs[k])
    end
    # kinks of each individual, on its sub-batch (the residuals and J are not read there)
    subks = [_KinkSet(ks.ys[rows[k]], lsel[k], Float64[], zeros(0, 0)) for k in 1:n]
    s1 = _ba_kink_branch(st, dm, θ, b .- p .+ t .* u, const_cache, cache, pool, ks, rows, subks)
    s1 === nothing && return nothing
    s2 = _ba_kink_branch(st, dm, θ, b .- p .+ (2t) .* u, const_cache, cache, pool, ks, rows, subks)
    s2 === nothing && return nothing
    return (
        grad_logf = 2 .* s1.grad_logf .- s2.grad_logf, dbdθ = 2 .* s1.dbdθ .- s2.dbdθ,
    )
end

# `_kink_branch_sensitivity` assembled from the sub-batches of `st`.
function _ba_kink_branch(
        st::_BAStructure, dm::DataModel, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, pool, ks::_KinkSet, rows, subks
    )
    nθ, nb, m = length(θ), length(b), length(ks.sel)
    n = length(st.subs)
    gs = Vector{Vector{Float64}}(undef, n)
    Jcs = Vector{Matrix{Float64}}(undef, n)
    _ba_foreach(n, cache, pool) do k, c
        gs[k], Jcs[k] = _kink_first_order(
            dm, st.subs[k], θ, b[st.maps[k]], const_cache, c, subks[k]
        )
    end
    gθ = zeros(nθ)
    gb = zeros(nb)
    Cθ = zeros(m, nθ)
    J = zeros(m, nb)
    for k in 1:n
        (all(isfinite, gs[k]) && all(isfinite, Jcs[k])) || return nothing
        mp = st.maps[k]
        gθ .+= view(gs[k], 1:nθ)
        view(gb, mp) .+= view(gs[k], (nθ + 1):length(gs[k]))
        for (q, r) in enumerate(rows[k])
            Cθ[r, :] .= view(Jcs[k], q, 1:nθ)
            J[r, mp] .= view(Jcs[k], q, (nθ + 1):size(Jcs[k], 2))
        end
    end
    W = zeros(nb, nb)
    C = zeros(nb, nθ)
    if m < nb
        Fν = lu(J * transpose(J); check = false)
        issuccess(Fν) || return nothing
        ν = Fν \ (-(J * gb))
        Ms = Vector{Matrix{Float64}}(undef, n)
        _ba_foreach(n, cache, pool) do k, c
            Ms[k] = _kink_second_order(
                dm, st.subs[k], θ, b[st.maps[k]], const_cache, c, subks[k], ν[rows[k]]
            )
        end
        for k in 1:n
            all(isfinite, Ms[k]) || return nothing
            mp = st.maps[k]
            view(C, mp, :) .+= view(Ms[k], :, 1:nθ)
            view(W, mp, mp) .+= view(Ms[k], :, (nθ + 1):size(Ms[k], 2))
        end
        W = (W .+ transpose(W)) ./ 2
    end
    return _kink_kkt(gθ, gb, Cθ, J, W, C, ks)
end

# Inner mode solve of a structured batch with an Optimization.jl optimizer (any inner
# optimizer but the block-arrow Newton): -log f, its gradient and its exact Hessian are
# assembled from the per-individual terms on `pool`, so `inner_adtype` is not used.
function _ba_optim_solve(
        st::_BAStructure, dm::DataModel, θ::ComponentArray, const_cache, cache, pool,
        b0::Vector{Float64}, optimizer, optim_kwargs::NamedTuple, pctx
    )
    curv = ExactHessianCurvature()
    ctxs = _ba_theta_ctxs(st, curv, dm, θ, const_cache, cache, pool, b0; pctx = pctx)
    obj(b, _) = -_ba_logf(st, dm, θ, b, const_cache, cache, pool, ctxs)
    function grad!(G, b, _)
        n = length(st.subs)
        gs = Vector{Vector{Float64}}(undef, n)
        _ba_foreach(n, cache, pool) do k, c
            bk = b[st.maps[k]]
            f = _LaplaceLogfBatch(dm, st.subs[k], θ, const_cache, c, ctxs[k])
            gs[k] = ForwardDiff.gradient(f, bk, _logfb_grad_cfg(f, bk), Val(false))
        end
        fill!(G, 0)
        for k in 1:n
            @views G[st.maps[k]] .-= gs[k]
        end
        _re_corr(dm) === nothing || (G .-= _corr_grad!(zeros(length(b)), ctxs[n + 1].terms, b))
        return G
    end
    function hess!(H, b, _)
        _, _, Hs = _ba_grad_hess(st, curv, dm, θ, b, const_cache, cache, pool, ctxs)
        fill!(H, 0)
        for k in eachindex(Hs)
            @views H[st.maps[k], st.maps[k]] .-= Hs[k]
        end
        return H
    end
    optf = if SciMLBase.requireshessian(optimizer)
        # SecondOrder adtype silences OptimizationBase's per-solve warning (#587); `fg`
        # and `hv` are supplied so no derivative is taken by AD over `obj`.
        fg!(G, b, p) = (grad!(G, b, p); obj(b, p))
        hv!(Hv, b, v, p) = mul!(Hv, hess!(similar(b, length(b), length(b)), b, p), v)
        DI = Optimization.OptimizationBase.DifferentiationInterface
        ad = Optimization.AutoForwardDiff()
        OptimizationFunction(obj, DI.SecondOrder(ad, ad); grad = grad!, hess = hess!, fg = fg!, hv = hv!)
    else
        OptimizationFunction(obj; grad = grad!, hess = hess!)
    end
    return solve(OptimizationProblem(optf, b0), optimizer; optim_kwargs...)
end
