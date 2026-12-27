# Louis (1982) observed information from E-step draws (#441). The information is formed
# on the Wald coordinates (free fixed effects, transformed scale) so compute_uq can use it
# in place of the FOCEI/Laplace marginal Hessian.

# x (free, transformed) -> natural-scale θ, the same map as the Wald path.
struct _LouisThetaMap{AF, TC, AX, IT}
    axs_free::AF
    θ_const_t::TC
    axs_full::AX
    free_names::Vector{Symbol}
    inv_transform::IT
end
(m::_LouisThetaMap)(x) = _theta_u_from_free_t(
    x, m.axs_free, m.θ_const_t, m.axs_full, m.free_names, m.inv_transform
)

# The complete-data log-likelihood of a batch splits into the RE prior log p(b | θ), cheap and
# free of the model, and the observation term log p(y | b, θ). Each part is differentiated
# per draw in the natural parameters it depends on: parameters that enter only the RE
# distributions (the SAEM Q2 set: mu-referenced means, Ω) never reach the model. The chain
# rule to the Wald coordinates x is applied once per E-step to the averaged moments:
# ∇_x = Jᵀ∇_θ and ∇²_x = Jᵀ∇²_θ J + Σ_k ∂ℓ/∂θ_k ∇²_x θ_k, with J = ∂θ/∂x.

# One fixed effect moved into the latent of a random effect: the levels `bidx` hold φ = η + s(θ) x, with s = θ[upos]
# or its log (`mul`), or φ = η exp(s(θ) x) for a log-normal effect (`lnm`). `lw`: likelihood weights of the levels.
const _LouisShift = @NamedTuple{bidx::Vector{Int}, upos::Int, mul::Bool, lw::Vector{Float64}, x::Vector{Float64}, lnm::Bool}

# η -> φ (sg = 1) or φ -> η (sg = -1) in place; returns the log of its Jacobian determinant.
function _louis_move!(b, sh::_LouisShift, u, sg::Int)
    s = sh.mul ? log(u[sh.upos]) : u[sh.upos]
    if sh.lnm
        b[sh.bidx] .*= exp.(sg .* s .* sh.x)
        return sg * s * sum(sh.x)
    end
    b[sh.bidx] .+= sg .* s .* sh.x
    return zero(s)
end

# One part of the batch log-likelihood as a function of the natural coordinates pos of θ.
struct _LouisPartLogf{F, D, C, L, AX}
    fun::F
    dm::D
    info::REBatchInfo
    const_cache::C
    cache::Base.RefValue{L}
    b::Vector{Float64}
    u::Vector{Float64}
    pos::Vector{Int}
    axs::AX
    shifts::Vector{_LouisShift}
end
function (f::_LouisPartLogf)(z)
    uu = eltype(z).(f.u)
    uu[f.pos] .= z
    isempty(f.shifts) &&
        return f.fun(f.dm, f.info, ComponentArray(uu, f.axs), f.b, f.const_cache, f.cache[])
    # b holds φ at θ̂; evaluate at the η of θ
    bb = eltype(z).(f.b)
    lj = zero(eltype(z))
    for sh in f.shifts
        lj += _louis_move!(bb, sh, uu, -1)
    end
    ll = f.fun(f.dm, f.info, ComponentArray(uu, f.axs), bb, f.const_cache, f.cache[])
    # only the density of the random effects changes with the latent
    return f.fun === _re_logpdf_batch ? ll + lj : ll
end

# The RE prior part with one more coordinate t_m per shifted pair, which moves level k of the
# pair by v_k s'(a) t_m: ∂/∂t_m at t = 0 is Σ_k v_k ∂log p(φ_k - s(a))/∂a as a function of θ.
struct _LouisLevelWeighted{P}
    f::P
end
function (g::_LouisLevelWeighted)(zt)
    f = g.f
    np = length(f.pos)
    uu = eltype(zt).(f.u)
    uu[f.pos] .= view(zt, 1:np)
    bb = eltype(zt).(f.b)
    for (m, (bidx, upos, mul, lw)) in enumerate(f.shifts)
        a = uu[upos]
        bb[bidx] .-= (mul ? log(a) : a) .+ lw .* (mul ? zt[np + m] / a : zt[np + m])
    end
    return f.fun(f.dm, f.info, ComponentArray(uu, f.axs), bb, f.const_cache, f.cache[])
end

# Additive fixed-effect/RE pairs (the SAEM centering pairs, #421: a + η, or a * exp(η) with
# a on the log scale) enter the model only through a + η. Louis' integrand is then formed in
# the latent φ = η + s(a) (Jacobian 1, same information): a moves from the observation term,
# where the complete-data information is large and nearly cancels against the score variance,
# into the RE prior, so the Monte Carlo error of the estimate drops sharply.
# With likelihood weights (#627) the weighted score keeps its value in φ only when the row of a
# uses the level-weighted prior Σ_k v_k log p(φ_k - s(a)): E[Σ_i v_i ∂log p(y_i | η)/∂η_k] =
# -v_k E[∂log p(η_k)/∂η_k] when the individuals on level k share the weight v_k (see the
# centering section in saem.jl). The rows of the other parameters keep the unweighted prior,
# so the differentiated field is not a gradient.
# Weights that differ on a level (#661): with the level constants c_k in place of v_k, the row
# of a also takes Σ_i (v_i - c_k) ∂log p(y_i | η)/∂a at η = φ - s(a), and its Jacobian at fixed
# φ (_LouisRemainder). An RE without such a level is shifted first. SAEM and MCEM do not center
# on an RE with such a level; the form in φ does not need that.
function _louis_shift_pairs(dm::DataModel, names::Vector{Symbol})
    pairs = _saem_detect_centering_pairs(dm, names; last_res = _cs_mixed_weight_res(dm), limited = true)
    return [p for p in pairs if p.mode in (:add, :mul)]
end

# Covariate coefficients (`b * x + η`, see _saem_slope_terms) enter through the sum as well, and with precise data the
# cancellation is worse than for a. They are shifted by b x, or on the log scale for a log-normal effect, together with
# an `a * η` of that effect. Every shift is a valid change of the latent, so a coefficient needs one only, and the mean of
# a covariate that changes within the levels will do.
# shortcut: not with likelihood weights, where the row of b needs the level-weighted prior; add x to _LouisLevelWeighted then
function _louis_shift_slopes(dm::DataModel, names::Vector{Symbol})
    out = @NamedTuple{fe::Symbol, re::Symbol, k::Int, mode::Symbol, lnm::Bool, x::Vector{Float64}}[]
    get_likelihood_weights(dm) === nothing || return out
    terms = with_logger(NullLogger()) do      # its message came with the fit
        _saem_slope_terms(dm, names, _saem_detect_centering_pairs(dm, names; lognormal = true, limited = true))
    end
    logs = Set(s.name for s in get_transform(get_fixed(get_model(dm))).specs if s.kind === :log)
    for t in terms, c in t.cols
        (c.mode in (:slope, :vary) || c.mode === :lnmul && c.fe in logs) && !any(o -> o.fe === c.fe, out) &&
            push!(out, (; c.fe, t.re, c.k, c.mode, t.lnm, c.x))
    end
    return out
end

# The observation part under the remainder weights of one shifted pair, with one more coordinate
# t that moves the fixed effect in the model only: ∂/∂t at t = 0 is Σ_i (v_i - c) ∂log p(y_i | η)/∂a
# at fixed η, as a function of θ at fixed φ.
struct _LouisRemainder{P}
    f::P
    upos::Int
end
function (g::_LouisRemainder)(zt)
    f = g.f
    np = length(f.pos)
    uu = eltype(zt).(f.u)
    uu[f.pos] .= view(zt, 1:np)
    bb = eltype(zt).(f.b)
    for (bidx, upos, mul) in f.shifts
        bb[bidx] .-= mul ? log(uu[upos]) : uu[upos]
    end
    uu[g.upos] += zt[np + 1]
    return f.fun(f.dm, f.info, ComponentArray(uu, f.axs), bb, f.const_cache, f.cache[])
end

# Constants c of every level of `re` in one batch (order of `_cs_batch_indices`) and the
# remainders v_i - c of its individuals (order of `get_inds`). Where the individuals of a level
# share one weight, c is that weight and the remainders are exactly 0. Otherwise c is the mean
# of the weights, weighted by the number of observations (any constant gives the same
# expectation; with this one the row of a depends on the draws as with equal weights in the
# linear Gaussian model with one error variance).
function _louis_level_constants(dm::DataModel, info::REBatchInfo, re_names, re::Symbol)
    meta = get_re_info(info)[findfirst(==(re), re_names)]
    inds, nl = get_inds(info), length(get_ranges(meta))
    v = get_likelihood_weights(dm)
    v === nothing && return ones(nl), zeros(length(inds))
    rc = get_laplace_cache(get_re_group_info(dm))
    ids, ri = get_ind_level_ids(rc), findfirst(==(re), get_re_names(rc))
    l2i = get_level_to_index(get_re_map(meta))
    # levels of individual i in this batch (a pinned level has none)
    levels(i) = [l for l in (get(l2i, id, 0) for id in ids[i][ri]) if l != 0]
    nobs = get_obs_rows(get_row_groups(dm))
    cmin, cmax, sv, sn = fill(Inf, nl), zeros(nl), zeros(nl), zeros(nl)
    for i in inds, l in levels(i)
        cmin[l], cmax[l] = min(cmin[l], v[i]), max(cmax[l], v[i])
        sv[l] += length(nobs[i]) * v[i]
        sn[l] += length(nobs[i])
    end
    c = [cmin[l] < cmax[l] && sn[l] > 0 ? sv[l] / sn[l] : cmax[l] for l in 1:nl]
    # an individual takes one constant: on levels that differ in c, the largest of the batch for all
    all(i -> allequal(c[l] for l in levels(i)), inds) || fill!(c, maximum(c))
    return c, Float64[(ls = levels(i); isempty(ls) ? 0.0 : v[i] - c[first(ls)]) for i in inds]
end

# The DataModel with the remainders of `re` as likelihood weights, nothing when all are 0.
function _louis_remainder_dm(dm::DataModel, batch_infos, re_names, re::Symbol)
    v = get_likelihood_weights(dm)
    v === nothing && return nothing
    u = zeros(length(v))
    for info in batch_infos
        get_n_b(info) == 0 || (u[get_inds(info)] .= _louis_level_constants(dm, info, re_names, re)[2])
    end
    any(!iszero, u) || return nothing
    return DataModel(
        getfield(dm, :payload), dm.df, dm.individuals, dm.id_index, dm.weights,
        _LikWeights(_lik_weights_col(dm), u), dm.closed_form_plan, dm.state_layout, dm.ode_stiff
    )
end

# All parts share one tag (see `_nl_tag`): with the default tag, which holds the functor, each of
# them would compile the likelihood again.
_louis_hcfg(f, res, z) = ForwardDiff.HessianConfig(f, res, z, ForwardDiff.Chunk(z), _nl_tag(_TagLogfTheta(), z))
_louis_gcfg(f, z) = ForwardDiff.GradientConfig(f, z, ForwardDiff.Chunk(z), _nl_tag(_TagLogfTheta(), z))
_louis_hessian!(res, f, z, cfg) = ForwardDiff.hessian!(res, f, z, cfg, Val(false))
_louis_gradient!(res, f, z, cfg) = ForwardDiff.gradient!(res, f, z, cfg, Val(false))

# Remainder parts of one batch: functor, row of its fixed effect, buffers and configs.
function _louis_remainders(mk, dms, pairs, upos_of, posF, loc_obs, info::REBatchInfo, bi::Int)
    out = NamedTuple[]
    for (m, p) in enumerate(pairs)
        d = dms[m]
        (d === nothing || !any(!iszero, view(get_likelihood_weights(d), get_inds(info)))) && continue
        f = _LouisRemainder(mk(_mcem_obs_logf_batch, d, bi, loc_obs), upos_of[p.fe])
        z = zeros(length(loc_obs) + 1)
        res = ForwardDiff.DiffResults.HessianResult(z)
        push!(
            out, (;
                f, z, res, row = findfirst(==(upos_of[p.fe]), posF),
                hcfg = _louis_hcfg(f, res, z), gcfg = _louis_gcfg(f, z),
            )
        )
    end
    return out
end

# Adds the remainder part c to the row of its fixed effect in g and H; the Hessian follows
# the thinning of the observation part.
function _louis_add_remainder!(g, H, c, loc_obs, hess::Bool)
    r = hess ? _louis_hessian!(c.res, c.f, c.z, c.hcfg) : _louis_gradient!(c.res, c.f, c.z, c.gcfg)
    gp, Hp = ForwardDiff.DiffResults.gradient(r), ForwardDiff.DiffResults.hessian(r)
    g[c.row] += gp[end]
    @inbounds for (e, j) in enumerate(loc_obs)
        H[c.row, j] += Hp[end, e]
    end
    return nothing
end

function _louis_batch_shifts(dm::DataModel, info::REBatchInfo, re_names, pairs, slopes, upos_of)
    shifts = _LouisShift[]
    get_n_b(info) == 0 && return shifts
    for p in pairs
        bidx = _cs_batch_indices(info, re_names, p.re, p.k)
        lw = _louis_level_constants(dm, info, re_names, p.re)[1]
        push!(shifts, (; bidx, upos = upos_of[p.fe], mul = p.mode === :mul, lw, x = ones(length(bidx)), lnm = false))
    end
    for p in slopes
        bidx = _cs_batch_indices(info, re_names, p.re, p.k)
        x = p.x[get_levels(get_re_map(get_re_info(info)[findfirst(==(p.re), re_names)]))]
        push!(shifts, (; bidx, upos = upos_of[p.fe], mul = p.mode === :lnmul, lw = ones(length(bidx)), x, p.lnm))
    end
    return shifts
end

# Per-batch functors, ForwardDiff configs and buffers (one set per batch, so configs are
# built once and threads never share one). Natural free coordinates F (length q); the RE
# part uses loc_re ⊂ 1:q, the observation part loc_obs ⊂ 1:q (each nothing when empty). fu is
# the unweighted observation part, nothing without likelihood_weights; frv is the RE part with
# the level-weighted rows, nothing when every shifted level has weight 1; fc holds the remainder
# parts of each batch (_louis_remainders). With K > 0 segments
# the draws of each batch are also split into K contiguous segments whose moments give K
# replicate informations Aseg (batch means for the Monte Carlo error, see _louis_se_mc).
# The Hessian of the observation part is evaluated at every thin-th draw and kept in between.
struct _LouisWork{FR, RR, RC, FV, VR, VC, FO, OR, OC, OG, FU, GC, FC}
    posF::Vector{Int}
    loc_re::Vector{Int}
    loc_obs::Vector{Int}
    fr::FR
    rres::RR
    rcfg::RC
    frv::FV
    vres::VR
    vcfg::VC
    fo::FO
    ores::OR
    ocfg::OC
    ogcfg::OG
    thin::Base.RefValue{Int}
    fu::FU
    gcfg::GC
    gbuf::Vector{Vector{Float64}}
    gw::Vector{Vector{Float64}}
    gu::Vector{Vector{Float64}}
    Hw::Vector{Matrix{Float64}}
    Δwn::Matrix{Float64}
    Δun::Matrix{Float64}
    Sbn::Array{Float64, 3}
    Δw::Matrix{Float64}
    Δu::Matrix{Float64}
    ok::Vector{Bool}
    K::Int
    Sseg::Array{Float64, 4}
    Δwseg::Array{Float64, 3}
    Δuseg::Array{Float64, 3}
    Wseg::Matrix{Float64}
    Aseg::Array{Float64, 3}
    fc::FC
end

# natural flat positions of the given fixed effects
function _louis_positions(u::ComponentArray, names)
    ix = ComponentArray(collect(1.0:length(u)), getaxes(u))
    return Int[Int(i) for n in names for i in vec(collect(getproperty(ix, n)))]
end

@once function _louis_work(
        dm::DataModel, batch_infos, map::_LouisThetaMap, const_cache, ll_cache, x::Vector{Float64};
        shift::Bool = true, segments::Int = 0
    )
    c1 = ll_cache isa Vector ? ll_cache[1] : ll_cache
    nb, p = length(batch_infos), length(x)
    model = get_model(dm)
    θu = map(x)
    u, axs = Vector{Float64}(collect(θu)), getaxes(θu)
    names = map.free_names
    re_syms = reduce(union, values(get_re_syms(get_random(model))); init = Set{Symbol}())
    p1 = _partition_q1_q2_names(model, names).q1
    posF = _louis_positions(θu, names)
    loc(ns) = Int[findfirst(==(k), posF) for k in _louis_positions(θu, ns)]
    pairs = shift ? _louis_shift_pairs(dm, names) : NamedTuple[]
    slopes = shift ? _louis_shift_slopes(dm, names) : NamedTuple[]
    shifted = Symbol[p.fe for ps in (pairs, slopes) for p in ps]
    loc_re, loc_obs = loc([n for n in names if n in re_syms || n in shifted]), loc(p1)
    upos_of = Dict{Symbol, Int}(fe => only(_louis_positions(θu, [fe])) for fe in shifted)
    re_names = get_re_names(get_random(model))
    shifts = [_louis_batch_shifts(dm, info, re_names, pairs, slopes, upos_of) for info in batch_infos]
    q = length(posF)
    mk(fun, d, bi, l) = _LouisPartLogf(
        fun, d, batch_infos[bi], const_cache, Ref(c1), zeros(get_n_b(batch_infos[bi])),
        copy(u), posF[l], axs, shifts[bi]
    )
    nbi = eachindex(batch_infos)
    zr, zo = zeros(length(loc_re)), zeros(length(loc_obs))
    has_re = !isempty(loc_re)
    fr = has_re ? [mk(_re_logpdf_batch, dm, bi, loc_re) for bi in nbi] : nothing
    rres = has_re ? [ForwardDiff.DiffResults.HessianResult(zr) for _ in 1:nb] : nothing
    rcfg = has_re ? [_louis_hcfg(fr[bi], rres[bi], zr) for bi in 1:nb] : nothing
    has_v = has_re && any(sh -> any(!=(1.0), sh[4]), Iterators.flatten(shifts))
    zv = has_v ? [zeros(length(zr) + length(shifts[bi])) for bi in 1:nb] : nothing
    frv = has_v ? [_LouisLevelWeighted(fr[bi]) for bi in 1:nb] : nothing
    vres = has_v ? [ForwardDiff.DiffResults.HessianResult(zv[bi]) for bi in 1:nb] : nothing
    vcfg = has_v ? [_louis_hcfg(frv[bi], vres[bi], zv[bi]) for bi in 1:nb] : nothing
    has_obs = !isempty(loc_obs)
    fo = has_obs ? [mk(_mcem_obs_logf_batch, dm, bi, loc_obs) for bi in nbi] : nothing
    ores = has_obs ? [ForwardDiff.DiffResults.HessianResult(zo) for _ in 1:nb] : nothing
    ocfg = has_obs ? [_louis_hcfg(fo[bi], ores[bi], zo) for bi in 1:nb] : nothing
    ogcfg = has_obs ? [_louis_gcfg(fo[bi], zo) for bi in 1:nb] : nothing
    weighted = get_likelihood_weights(dm) !== nothing && has_obs
    fu = weighted ? [mk(_mcem_obs_logf_batch, _sampling_dm(dm), bi, loc_obs) for bi in nbi] : nothing
    gcfg = weighted ? [_louis_gcfg(fu[bi], zo) for bi in 1:nb] : nothing
    dms = [has_obs ? _louis_remainder_dm(dm, batch_infos, re_names, p.re) : nothing for p in pairs]
    fc = [_louis_remainders(mk, dms, pairs, upos_of, posF, loc_obs, batch_infos[bi], bi) for bi in nbi]
    gw = [zeros(q) for _ in 1:nb]
    Δwn, Δw = zeros(q, nb), zeros(p, nb)
    K = segments
    # ponytail: K x the per-batch moment storage; reduce per thread chunk if memory matters
    Δwseg = zeros(q, K, nb)
    return _LouisWork(
        posF, loc_re, loc_obs, fr, rres, rcfg, frv, vres, vcfg, fo, ores, ocfg, ogcfg, Ref(1), fu, gcfg,
        [zeros(length(loc_obs)) for _ in 1:nb], gw, weighted ? [zeros(q) for _ in 1:nb] : gw,
        [zeros(q, q) for _ in 1:nb], Δwn, weighted ? zeros(q, nb) : Δwn, zeros(q, q, nb),
        Δw, weighted ? zeros(p, nb) : Δw, fill(true, nb),
        K, zeros(q, q, K, nb), Δwseg, weighted ? zeros(q, K, nb) : Δwseg, zeros(K, nb), zeros(p, p, K), fc
    )
end

@inline function _louis_add!(g, H, loc, r)
    gp, Hp = ForwardDiff.DiffResults.gradient(r), ForwardDiff.DiffResults.hessian(r)
    @inbounds for (a, i) in enumerate(loc)
        g[i] += gp[a]
        for (c, j) in enumerate(loc)
            H[j, i] += Hp[c, a]
        end
    end
    return nothing
end

# Natural-coordinate moments of batch bi over its draws (weights ws normalized; nothing =
# uniform): E[∇ℓ_w], E[∇ℓ_u], E[∇²ℓ_w + ∇ℓ_w ∇ℓ_uᵀ]. False when any draw is non-finite.
function _louis_batch!(W::_LouisWork, bi::Int, u::Vector{Float64}, draws, ws, cache)
    q = length(W.posF)
    weighted = W.fu !== nothing
    parts = tuple(
        (W.fr === nothing ? () : (W.fr[bi],))..., (W.fo === nothing ? () : (W.fo[bi],))...,
        (weighted ? (W.fu[bi],) : ())..., (c.f.f for c in W.fc[bi])...
    )
    for f in parts
        f.cache[] = cache
        copyto!(f.u, u)
    end
    zr, zo = u[W.posF[W.loc_re]], u[W.posF[W.loc_obs]]
    for c in W.fc[bi]
        c.z .= vcat(zo, 0.0)
    end
    lvl = W.frv !== nothing
    nr = length(zr)
    # level-weighted rows: [zr; t = 0] and the position of each shifted fixed effect in zr
    zv = lvl ? vcat(zr, zeros(length(W.fr[bi].shifts))) : zr
    arow = lvl ? Int[findfirst(==(sh[2]), view(W.posF, W.loc_re)) for sh in W.fr[bi].shifts] : Int[]
    Δw = view(W.Δwn, :, bi)
    Δu = view(W.Δun, :, bi)
    S = view(W.Sbn, :, :, bi)
    fill!(Δw, 0.0)
    fill!(Δu, 0.0)
    fill!(S, 0.0)
    K = W.K
    if K > 0
        W.Sseg[:, :, :, bi] .= 0.0
        W.Δwseg[:, :, bi] .= 0.0
        W.Δuseg[:, :, bi] .= 0.0
        W.Wseg[:, bi] .= 0.0
    end
    g, gu, H = W.gw[bi], W.gu[bi], W.Hw[bi]
    n = length(draws)
    for (s, b) in enumerate(draws)
        fill!(g, 0.0)
        fill!(H, 0.0)
        for f in parts
            copyto!(f.b, b)
            foreach(sh -> _louis_move!(f.b, sh, u, 1), f.shifts)
        end
        if W.fr !== nothing
            r = lvl ? _louis_hessian!(W.vres[bi], W.frv[bi], zv, W.vcfg[bi]) :
                _louis_hessian!(W.rres[bi], W.fr[bi], zr, W.rcfg[bi])
            isfinite(ForwardDiff.DiffResults.value(r)) || return false
            _louis_add!(g, H, W.loc_re, r)
        end
        if W.fo !== nothing
            ro = rem(s - 1, W.thin[]) == 0 ? _louis_hessian!(W.ores[bi], W.fo[bi], zo, W.ocfg[bi]) :
                _louis_gradient!(W.ores[bi], W.fo[bi], zo, W.ogcfg[bi])
            isfinite(ForwardDiff.DiffResults.value(ro)) || return false
            if weighted
                gu .= g
                gou = _louis_gradient!(W.gbuf[bi], W.fu[bi], zo, W.gcfg[bi])
                @inbounds for (a, i) in enumerate(W.loc_obs)
                    gu[i] += gou[a]
                end
            end
            _louis_add!(g, H, W.loc_obs, ro)
            for c in W.fc[bi]
                _louis_add_remainder!(g, H, c, W.loc_obs, rem(s - 1, W.thin[]) == 0)
            end
        end
        if lvl
            # rows of the shifted fixed effects: level-weighted prior in place of the plain one
            gp, Hp = ForwardDiff.DiffResults.gradient(W.vres[bi]), ForwardDiff.DiffResults.hessian(W.vres[bi])
            @inbounds for (m, c) in enumerate(arow)
                i = W.loc_re[c]
                g[i] += gp[nr + m] - gp[c]
                for (e, j) in enumerate(W.loc_re)
                    H[i, j] += Hp[nr + m, e] - Hp[c, e]
                end
            end
        end
        (all(isfinite, g) && all(isfinite, H) && all(isfinite, gu)) || return false
        w = ws === nothing ? 1.0 / n : Float64(ws[s])
        @inbounds for j in 1:q
            weighted && (Δu[j] += w * gu[j])
            Δw[j] += w * g[j]
            for i in 1:q
                S[i, j] += w * (H[i, j] + g[i] * gu[j])
            end
        end
        if K > 0
            c = cld(s * K, n)
            W.Wseg[c, bi] += w
            @inbounds for j in 1:q
                weighted && (W.Δuseg[j, c, bi] += w * gu[j])
                W.Δwseg[j, c, bi] += w * g[j]
                for i in 1:q
                    W.Sseg[i, j, c, bi] += w * (H[i, j] + g[i] * gu[j])
                end
            end
        end
    end
    # segment means (self-normalized within the segment; an empty segment gives NaN)
    for c in 1:K
        ωc = W.Wseg[c, bi]
        W.Sseg[:, :, c, bi] ./= ωc
        W.Δwseg[:, c, bi] ./= ωc
        weighted && (W.Δuseg[:, c, bi] ./= ωc)
    end
    return true
end

# Moments of every batch at x; draws_of(bi) / ws_of(bi) give a batch's draws and weights.
# Returns Σ_b w_b E_b[∇²ℓ_w + ∇ℓ_w∇ℓ_uᵀ] in x and fills W.Δw / W.Δu, or nothing when a
# batch is non-finite.
function _louis_eval!(
        W::_LouisWork, dm::DataModel, batch_infos, map::_LouisThetaMap, x::Vector{Float64},
        draws_of::F, ws_of::G, ll_cache, serialization
    ) where {F, G}
    u = Vector{Float64}(collect(map(x)))
    _saem_foreach_batch(dm, ll_cache, length(batch_infos), serialization) do bi, cache
        info = batch_infos[bi]
        if iszero(_batch_weight(dm, get_inds(info)))
            W.Δwn[:, bi] .= 0.0
            W.Δun[:, bi] .= 0.0
            W.Sbn[:, :, bi] .= 0.0
            W.ok[bi] = true
        else
            draws = get_n_b(info) == 0 ? (Float64[],) : draws_of(bi)
            W.ok[bi] = _louis_batch!(W, bi, u, draws, get_n_b(info) == 0 ? nothing : ws_of(bi), cache)
            # a batch without random effects is exact: the same moments in every segment
            if W.K > 0 && get_n_b(info) == 0
                W.Sseg[:, :, :, bi] .= view(W.Sbn, :, :, bi)
                W.Δwseg[:, :, bi] .= view(W.Δwn, :, bi)
                W.Δuseg[:, :, bi] .= view(W.Δun, :, bi)
            end
        end
    end
    all(W.ok) || return nothing
    q, p = length(W.posF), length(x)
    Sn, dbar = zeros(q, q), zeros(q)
    for (bi, info) in enumerate(batch_infos)
        wb = _batch_weight(dm, get_inds(info))
        Sn .+= wb .* view(W.Sbn, :, :, bi)
        dbar .+= wb .* view(W.Δwn, :, bi)
    end
    θF(y) = collect(map(y))[W.posF]
    J = ForwardDiff.jacobian(θF, x)
    T = reshape(ForwardDiff.jacobian(y -> vec(ForwardDiff.jacobian(θF, y)), x), q, p, p)
    mul!(W.Δw, J', W.Δwn)
    W.Δu === W.Δw || mul!(W.Δu, J', W.Δun)
    S = J' * Sn * J
    for k in 1:q
        S .+= dbar[k] .* view(T, k, :, :)
    end
    for c in 1:W.K
        Snc, dc = zeros(q, q), zeros(q)
        for (bi, info) in enumerate(batch_infos)
            wb = _batch_weight(dm, get_inds(info))
            iszero(wb) && continue
            Snc .+= wb .* view(W.Sseg, :, :, c, bi)
            dc .+= wb .* view(W.Δwseg, :, c, bi)
        end
        Sc = J' * Snc * J
        for k in 1:q
            Sc .+= dc[k] .* view(T, k, :, :)
        end
        Δwc = J' * view(W.Δwseg, :, c, :)
        Δuc = W.Δuseg === W.Δwseg ? Δwc : J' * view(W.Δuseg, :, c, :)
        W.Aseg[:, :, c] .= _louis_matrices(Sc, Δwc, Δuc, dm, batch_infos)[1]
    end
    return S
end

# A = -Σ w_b E[∇²ℓ_w + ∇ℓ_w∇ℓ_uᵀ] + Σ w_b Δw_b Δu_bᵀ (the Louis information when v ≡ 1),
# B = Σ w_b² Δw_b Δw_bᵀ (sandwich meat, same convention as the Wald sandwich).
function _louis_matrices(S::AbstractMatrix, Δw::AbstractMatrix, Δu::AbstractMatrix, dm::DataModel, batch_infos)
    A = -Matrix{Float64}(S)
    B = zeros(size(A))
    for (bi, info) in enumerate(batch_infos)
        wb = _batch_weight(dm, get_inds(info))
        iszero(wb) && continue
        dw = view(Δw, :, bi)
        A .+= wb .* (dw * view(Δu, :, bi)')
        B .+= wb^2 .* (dw * dw')
    end
    return A, B
end

# louis keyword -> :deferred, :posterior, :online or :off.
function _louis_mode(label::AbstractString, louis, louis_draws::Int)
    louis === false && return :off
    (louis isa Symbol && louis in (:deferred, :posterior, :online)) ||
        throw(ArgumentError("$label: louis must be :deferred, :posterior, :online or false. Got: $(repr(louis))"))
    louis in (:deferred, :posterior) && louis_draws < 1 &&
        throw(ArgumentError("$label: louis_draws must be ≥ 1 for louis = :$louis. Got: $louis_draws"))
    return louis
end

# A_segments: the K replicate informations of the batch means; se_mc / se_mc_rel: Monte
# Carlo sd of the SEs sqrt(diag(A⁻¹)) and its ratio to them (nothing when not estimated);
# curvature: see _louis_curvature (nothing when not computed).
function _louis_note(A, B, coords, n, status::Symbol; A_segments = nothing)
    mc = _louis_se_mc(A, A_segments)
    return (;
        A = A, B = B, coords = coords, n = n, status = status, A_segments = A_segments,
        se_mc = mc === nothing ? nothing : mc.se_mc, se_mc_rel = mc === nothing ? nothing : mc.se_mc_rel,
        curvature = nothing,
    )
end
_louis_note(status::Symbol) = (;
    A = nothing, B = nothing, coords = nothing, n = 0, status = status,
    A_segments = nothing, se_mc = nothing, se_mc_rel = nothing, curvature = nothing,
)

# Monte Carlo error of the SEs sqrt(diag(V)), V = A⁻¹, by batch means: the draws of every
# batch are split into K contiguous segments, Aseg[:, :, j] is the information from segment j
# alone, and A ≈ mean_j Aseg[:, :, j]. With dV = -V dA V, V_kk moves by -v_kᵀ dA v_k, so
# Var(V_kk) ≈ Var_j(v_kᵀ Aseg_j v_k) / K, sd(SE_k) = sd(V_kk) / (2 SE_k) and the relative
# error is sd(V_kk) / (2 V_kk).
function _louis_se_mc(A, Aseg)
    Aseg === nothing && return nothing
    As = Symmetric((A + A') / 2)
    isposdef(As) || return nothing
    V = inv(As)
    K = size(Aseg, 3)
    z = [dot(view(V, :, k), view(Aseg, :, :, j), view(V, :, k)) for j in 1:K, k in axes(V, 2)]
    all(isfinite, z) || return nothing
    sdV = vec(std(z; dims = 1)) ./ sqrt(K)
    return (; V = V, se_mc = sdV ./ (2 .* sqrt.(diag(V))), se_mc_rel = sdV ./ (2 .* diag(V)))
end

# Segments of the batch means for the Monte Carlo error (one replicate information each).
const _LOUIS_MC_SEGMENTS = 10

# Above this relative Monte Carlo error of a Louis SE, compute_uq falls back to the marginal
# Hessian, or keeps the Louis information with a warning when that is not positive definite.
const _LOUIS_MC_RTOL = 0.1

# The error estimate uses the same draws as the SEs: draws that miss the tails make both too
# small (#584). SEs with an estimated error above _LOUIS_CHECK_RTOL are therefore compared
# with the Laplace curvature; compute_uq rejects a relative difference above
# _LOUIS_CURVATURE_TOL.
const _LOUIS_CHECK_RTOL = 0.05
const _LOUIS_CURVATURE_TOL = 0.15

# Hessian of penalty + extra_objective in x, which compute_uq adds to the Louis information.
_louis_offset(θu_of, x, penalty, extra) = ForwardDiff.hessian(x) do z
    θu = θu_of(z)
    (isempty(keys(penalty)) ? zero(eltype(z)) : _penalty_value(θu, penalty)) +
        (extra === nothing ? zero(eltype(z)) : extra(θu))
end

# Unit-SE directions d_k = V e_k / sqrt(V_kk) of the coordinates ks.
_louis_directions(V, ks) = V[:, ks] ./ sqrt.(diag(V)[ks])'

# Solver tolerances of the second difference: at the default ones the solver error of the
# objective is as large as the difference itself.
function _louis_ode_kwargs(dm::DataModel, ode_kwargs)
    model = get_model(dm)
    model.de.de === nothing && return ode_kwargs
    kw = merge(model.de.solver.kwargs, ode_kwargs)
    tol(k) = haskey(kw, k) ? min.(kw[k], 1.0e-8) : 1.0e-8
    return merge(ode_kwargs, (; abstol = tol(:abstol), reltol = tol(:reltol)))
end

# Adds curvature = (; k, D, q) to the note of a fit whose SEs pass _LOUIS_MC_RTOL: for each
# coordinate k above _LOUIS_CHECK_RTOL, q = d_kᵀ H d_k with H the Laplace marginal Hessian, from
# a second difference along d_k. q = 1 when Louis and Laplace agree along d_k. Coordinates and
# matrix are those that compute_uq inverts.
function _louis_curvature(
        note, dm::DataModel, θmap::_LouisThetaMap, x::Vector{Float64};
        constants_re, penalty, extra_objective, ode_args, ode_kwargs, serialization
    )
    (note.status === :ok && note.A_segments !== nothing && !_has_likelihood_weights(dm)) || return note
    act = findall(_active_mask_for_free(get_fixed(get_model(dm)), θmap.free_names))
    isempty(act) && return note
    function θu_of(xa)
        xf = eltype(xa).(x)
        xf[act] .= xa
        return θmap(xf)
    end
    # a failed check must not lose the fit
    return try
        with_logger(NullLogger()) do
            A0, xa = note.A[act, act], x[act]
            A = isempty(keys(penalty)) && extra_objective === nothing ? A0 :
                A0 .+ _louis_offset(θu_of, xa, penalty, extra_objective)
            mc = _louis_se_mc(A, note.A_segments[act, act, :] .+ (A .- A0))
            (mc === nothing || maximum(mc.se_mc_rel) > _LOUIS_MC_RTOL) && return note
            ks = findall(>(_LOUIS_CHECK_RTOL), mc.se_mc_rel)
            isempty(ks) && return note
            D = _louis_directions(mc.V, ks)
            _, infos, const_cache = _build_re_chart_batch_infos(dm, constants_re; logs = true)
            ll_cache = _build_ll_cache_uq(dm, ode_args, _louis_ode_kwargs(dm, ode_kwargs), serialization)
            ebe_cache = _init_laplace_eval_cache(length(infos), Float64)
            lap = Laplace()
            obj(z) = _laplace_objective_only(
                dm, infos, θu_of(z), const_cache, ll_cache, ebe_cache;
                inner = lap.inner, hessian = lap.hessian, cache_opts = LaplaceCacheOptions(0.0),
                multistart = lap.multistart, rng = Random.Xoshiro(0), serialization = serialization
            )
            h = 0.1
            f0 = obj(xa)
            # the Laplace value is no reference at a kink that it does not split accurately (#618)
            _re_kink_count(
                dm, infos, θu_of(xa), ebe_cache.bstar_cache.b_star, const_cache, ll_cache; ghq = false
            )[2] > 0 && return note
            q = map(eachcol(D)) do d
                d2 = (obj(xa .+ h .* d) - 2 * f0 + obj(xa .- h .* d)) / h^2
                d2 + dot(d, A .- A0, d)
            end
            merge(note, (; curvature = (; k = ks, D = D, q = q)))
        end
    catch e
        e isa InterruptException && rethrow()
        note
    end
end

# Coordinates whose Louis SE the stored Laplace curvature contradicts. Skipped when V is not the
# matrix the fit checked (another penalty in compute_uq) and for fits saved without it.
function _louis_curvature_rejects(lou, V)
    cur = hasproperty(lou, :curvature) ? lou.curvature : nothing
    (cur === nothing || size(cur.D, 1) != size(V, 1)) && return Int[]
    isapprox(_louis_directions(V, cur.k), cur.D; rtol = 1.0e-6) || return Int[]
    tol = _LOUIS_CURVATURE_TOL
    return [k for (k, q) in zip(cur.k, cur.q) if isfinite(q) && !((1 - tol)^2 <= q <= (1 + tol)^2)]
end

# Fewest averaged SAEM iterations for the Louis information; below it compute_uq falls
# back to the FOCEI/Laplace marginal Hessian.
const _LOUIS_MIN_ITERS = 20

# Default length of the :posterior phase (E-step iterations for SAEM, draws per batch for MCEM).
const _LOUIS_DRAWS = 500
# E-step iterations (SAEM) or kept draws (MCEM) that are dropped when the chains go on at another estimate.
const _LOUIS_BURN = 50

# Louis state of one fit: its own likelihood cache (the fit's caches are never touched),
# work buffers and the running averages of S and the per-batch scores.
@once function _louis_init(
        dm::DataModel, batch_infos, map::_LouisThetaMap, const_cache, x::Vector{Float64};
        ode_args, ode_kwargs, serialization, shift::Bool = true, segments::Int = 0
    )
    cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true
    )
    W = _louis_work(dm, batch_infos, map, const_cache, cache, x; shift = shift, segments = segments)
    p, nb = length(x), length(batch_infos)
    Δw = zeros(p, nb)
    return (;
        cache = cache, W = W, map = map, S = zeros(p, p), Δw = Δw,
        Δu = W.Δu === W.Δw ? Δw : zeros(p, nb), n = Ref(0), nfail = Ref(0),
        Aseg = segments > 0 ? zeros(p, p, segments) : nothing,
    )
end

# Back to the state of _louis_init, so that the next average does not depend on earlier ones.
function _louis_reset!(st; thin::Int = 1)
    st.W.thin[] = thin
    foreach(a -> a === nothing || fill!(a, 0.0), (st.S, st.Δw, st.Δu, st.Aseg))
    st.n[] = st.nfail[] = 0
    return st
end

# Equal-weight running mean over the E-steps passed in (Polyak averaging, see SAEM docs).
function _louis_average!(st, dm::DataModel, batch_infos, x::Vector{Float64}, draws_of, ws_of, serialization)
    S = _fd(_louis_eval!, st.W, dm, batch_infos, st.map, x, draws_of, ws_of, st.cache, serialization)
    S === nothing && (st.nfail[] += 1; return st)
    γ = 1.0 / (st.n[] += 1)
    st.S .+= γ .* (S .- st.S)
    st.Δw .+= γ .* (st.W.Δw .- st.Δw)
    st.Δu === st.Δw || (st.Δu .+= γ .* (st.W.Δu .- st.Δu))
    st.Aseg === nothing || (st.Aseg .+= γ .* (st.W.Aseg .- st.Aseg))
    return st
end

# Monte-Carlo cancellation in E[-H] - Cov(score) (e.g. an RE sd near 0) leaves A
# indefinite or near-singular; the marginal Hessian is then used instead (#485). The
# condition number is taken after scaling to unit diagonal, so units do not matter (#461).
function _louis_check(A::AbstractMatrix)
    As = Symmetric((A + A') / 2)
    isposdef(As) || return :indefinite
    cond(_corr_scale(As)[2]) <= 1.0e12 || return :ill_conditioned
    return :ok
end

# check = false (fits with penalty or extra_objective): compute_uq tests A plus their Hessian,
# the matrix it inverts.
function _louis_finish(
        st, dm::DataModel, batch_infos, coords::Vector{Symbol};
        min_n::Int = 1, check::Bool = true
    )
    if st.n[] < min_n
        return _louis_note(st.n[] == 0 && st.nfail[] > 0 ? :nonfinite : :too_few_iterations)
    end
    A, B = _louis_matrices(st.S, st.Δw, st.Δu, dm, batch_infos)
    (all(isfinite, A) && all(isfinite, B)) || return _louis_note(:nonfinite)
    status = check ? _louis_check(A) : :ok
    status === :ok || return _louis_note(status)
    return _louis_note(A, B, coords, st.n[], :ok; A_segments = st.Aseg)
end

# Every k-th column of s after `burn` E-steps. Without a mark: one copy per E-step, chain and batch.
_keep_draws!(out, s, k, burn) = append!(out, [Vector{Float64}(s[:, j]) for j in ((burn + 1) * k):k:size(s, 2)])

# SAEM post-fit Louis phase (as nlmixr2 covMethod = "sa"): θ frozen at θ̂, so the target is
# fixed and each chain continues in ONE sampler call per batch of n_iter E-steps (k sweeps or
# Turing steps each, the last kept, as in the fit), from copies of the last chain states and
# per-batch RNGs. All draws enter one equal-weight average; the fit's state is untouched.
@once function _saem_louis_postfit!(
        st, dm::DataModel, dm_s::DataModel, batch_infos, θu, x::Vector{Float64}, const_cache,
        sampler, tkwargs, batch_rngs, re_names, warm_start, last_chain_params,
        nc::Int, serialization, n_iter::Int, iter::Int; burn::Int = 0
    )
    draws = Vector{Vector{Vector{Float64}}}(undef, length(batch_infos))
    _saem_foreach_batch(dm_s, st.cache, length(batch_infos), serialization) do bi, cache
        info = batch_infos[bi]
        out = Vector{Vector{Float64}}()
        if get_n_b(info) > 0
            rng = copy(batch_rngs[bi])
            for c in 1:nc
                k = max(1, get(_saem_sweeps(tkwargs, last_chain_params[bi][c]), :n_samples, 1))
                tk = merge(tkwargs, (n_samples = (burn + n_iter) * k,))
                s, _, _ = _mcem_sample_batch(
                    dm_s, info, θu, const_cache, cache, sampler, tk, rng, re_names,
                    warm_start, deepcopy(last_chain_params[bi][c]); outer_iter = iter + 1
                )
                _keep_draws!(out, s, k, burn)
            end
        end
        draws[bi] = out
    end
    _louis_average!(st, dm, batch_infos, x, bi -> draws[bi], _ -> nothing, serialization)
    return st
end

# MCEM: the final draws target p(η | y, θ_{K-1}); self-normalized weights move them to θ̂.
function _louis_reweight(
        dm_s::DataModel, batch_infos, θ_from, θ_to, samples_by_batch, ws_by_batch,
        const_cache, ll_cache, serialization
    )
    out = Vector{Vector{Float64}}(undef, length(batch_infos))
    _saem_foreach_batch(dm_s, ll_cache, length(batch_infos), serialization) do bi, cache
        info = batch_infos[bi]
        smp = samples_by_batch[bi]
        if get_n_b(info) == 0 || size(smp, 2) == 0
            out[bi] = Float64[]
            return
        end
        ws = ws_by_batch === nothing ? nothing : ws_by_batch[bi]
        lw = [
            (ws === nothing ? 0.0 : log(ws[s])) +
                _laplace_logf_batch(dm_s, info, θ_to, view(smp, :, s), const_cache, cache) -
                _laplace_logf_batch(dm_s, info, θ_from, view(smp, :, s), const_cache, cache)
                for s in axes(smp, 2)
        ]
        w = exp.(lw .- maximum(lw))
        out[bi] = w ./ sum(w)
    end
    return out
end

# MCEM louis_draws: fresh draws at θ̂ from copies of the per-batch RNGs and sampler state.
function _mcem_louis_draws(
        dm_s::DataModel, batch_infos, θu, const_cache, ll_cache, serialization, e_step, use_mcmc::Bool,
        batch_rngs, re_names, re_types, last_params, proposal_blocks, n_draws::Int, iter::Int; burn::Int = 0
    )
    nb = length(batch_infos)
    smp = Vector{Matrix{Float64}}(undef, nb)
    ws = use_mcmc ? nothing : Vector{Vector{Float64}}(undef, nb)
    _saem_foreach_batch(dm_s, ll_cache, nb, serialization) do bi, cache
        info = batch_infos[bi]
        rng = copy(batch_rngs[bi])
        if get_n_b(info) == 0
            smp[bi] = zeros(0, 0)
            ws === nothing || (ws[bi] = Float64[])
        elseif use_mcmc
            es = _mcmc_e_step(e_step)
            # one sampler call per batch: the target is fixed at θ̂
            thin = _mcem_thin_of(es)
            tk = merge(es.turing_kwargs, (n_samples = (burn + n_draws) * thin,))
            s, _, _ = _mcem_sample_batch(
                dm_s, info, θu, const_cache, cache, es.sampler, tk, rng, re_names,
                es.warm_start, deepcopy(last_params[bi]); outer_iter = iter
            )
            smp[bi] = _mcem_thin(s[:, (burn * thin + 1):end], thin)
        else
            s, lw, _ = _is_sample_batch(
                dm_s, info, θu, const_cache, cache, rng, re_names, re_types, e_step,
                deepcopy(proposal_blocks[bi]); n_samples = n_draws
            )
            smp[bi] = s
            w = exp.(lw .- maximum(lw))
            ws[bi] = w ./ sum(w)
        end
    end
    return smp, ws
end

# The E-step of MCEM in the place of the SAEM sampler, for `_saem_score_check`.
struct _MCEMDraws{E, R, P}
    e_step::E
    use_mcmc::Bool
    re_types::R
    proposal_blocks::P
end
function _saem_louis_postfit!(
        st, dm::DataModel, dm_s::DataModel, batch_infos, θu, x::Vector{Float64}, const_cache,
        m::_MCEMDraws, tkwargs, batch_rngs, re_names, warm_start, last_params,
        nc::Int, serialization, n_iter::Int, iter::Int; burn::Int = 0
    )
    smp, ws = _mcem_louis_draws(
        dm_s, batch_infos, θu, const_cache, st.cache, serialization, m.e_step, m.use_mcmc,
        batch_rngs, re_names, m.re_types, last_params, m.proposal_blocks, n_iter, iter + 1; burn
    )
    return _louis_average!(st, dm, batch_infos, x, bi -> eachcol(smp[bi]), bi -> ws === nothing ? nothing : ws[bi], serialization)
end

# The final score check of SAEM (`_saem_score_check`) for an MCEM fit whose iterates passed the drift
# tests. No result does not count as converged: nearly all information is missing then, and EM is very slow.
@once function _mcem_score_check(
        dm::DataModel, dm_s::DataModel, batch_infos, θt::ComponentArray, map::_LouisThetaMap, const_cache, bounds,
        e_step::_MCEMDraws, batch_rngs, re_names, last_params, iter::Int, penalty, extra; ode_args, ode_kwargs, serialization
    )
    x = Vector{Float64}(collect(θt[map.free_names]))
    length(x) <= _SAEM_SCORE_MAX_COORDS || return nothing
    st = _louis_init(dm, batch_infos, map, const_cache, x; ode_args, ode_kwargs, serialization, segments = _LOUIS_MC_SEGMENTS)
    return _saem_score_check(
        st, θt, map.free_names, map.inv_transform, bounds.lb, bounds.ub, dm, dm_s, batch_infos, const_cache,
        e_step, nothing, batch_rngs, re_names, last_params, 1, serialization, iter; retries = true,
        offset = isempty(keys(penalty)) && extra === nothing ? nothing : _em_offset(penalty, extra) ∘ map
    )
end

# louis = :deferred (#642): the :posterior phase of a finished fit, run at the first Wald
# compute_uq that uses it. The state holds copies of the fit's final chains and per-batch
# streams, so the result is bitwise that of :posterior; `note` caches it.
mutable struct _LouisDeferred{S}
    const state::S
    note::Any
    const lock::ReentrantLock
end
_LouisDeferred(state) = _LouisDeferred(state, nothing, ReentrantLock())

_louis_deferred_draws!(m::_SAEMLike, st, s, dm, batch_infos, const_cache, θu, x) = _saem_louis_postfit!(
    st, dm, _sampling_dm(dm), batch_infos, θu, x, const_cache, m.saem.sampler, s.tkwargs,
    s.batch_rngs, get_re_names(get_random(get_model(dm))), true, s.chains, s.nc, s.serialization,
    m.saem.louis_draws, s.iter; s.burn
)

function _louis_deferred_draws!(m::_MCEMLike, st, s, dm, batch_infos, const_cache, θu, x)
    return _saem_louis_postfit!(
        st, dm, _sampling_dm(dm), batch_infos, θu, x, const_cache,
        _MCEMDraws(m.e_step, s.use_mcmc, s.re_types, s.proposal_blocks), nothing, s.batch_rngs,
        get_re_names(get_random(get_model(dm))), true, s.chains, 1, s.serialization, m.louis_draws, s.iter - 1; s.burn
    )
end

function _louis_deferred_run(res, s)
    dm = get_data_model(res)
    const_cache = _build_constants_cache(dm, s.constants_re)
    _, batch_infos, _ = _build_re_batch_infos(dm, s.constants_re)
    x = Vector{Float64}(collect(get_params(res; scale = :transformed)[s.names]))
    st = _louis_init(
        dm, batch_infos, s.map, const_cache, x; ode_args = s.ode_args, ode_kwargs = s.ode_kwargs,
        serialization = s.serialization, segments = _LOUIS_MC_SEGMENTS
    )
    _louis_deferred_draws!(get_method(res), st, s, dm, batch_infos, const_cache, get_params(res; scale = :untransformed), x)
    note = _louis_finish(st, dm, batch_infos, _flat_names_for_free(get_fixed(get_model(dm)), s.names); check = s.check)
    return _louis_curvature(
        note, dm, st.map, x; constants_re = s.constants_re, penalty = s.penalty,
        extra_objective = s.extra_objective, ode_args = s.ode_args, ode_kwargs = s.ode_kwargs,
        serialization = s.serialization
    )
end

# The Louis note of a deferred fit, or `nothing` (with a warning) when it cannot be computed.
function _louis_resolve_deferred(res, notes)
    d = get(notes, :louis_deferred, nothing)
    if d === nothing
        @warn "The Louis information of this fit was deferred to compute_uq and not kept; Wald UQ uses the FOCEI/Laplace marginal Hessian instead. Refit to use it." status = :deferred
        return nothing
    end
    fp = _fit_kw(res, :data_fingerprint, nothing)
    if fp !== nothing && fp != _data_fingerprint(get_data_model(res))
        @warn "The Louis information of this fit needs the fitted data, and the DataModel passed to compute_uq differs from it; Wald UQ uses the FOCEI/Laplace marginal Hessian instead." status = :deferred
        return nothing
    end
    return lock(d.lock) do
        d.note === nothing && (d.note = _louis_deferred_run(res, d.state))
        d.note
    end
end

# Stored (or, for louis = :deferred, computed) Louis information of an SAEM/MCEM fit, or
# `nothing` for the marginal-Hessian path: an explicit re_approx / re_approx_method or changed
# constants select that path.
function _louis_for_uq(res, source_method, re_approx, re_approx_method, constants, constants_re, coords)
    source_method isa Union{_SAEMLike, _MCEMLike} || return nothing
    notes = get_notes(res)
    (notes isa NamedTuple && hasproperty(notes, :louis)) || return nothing
    lou = notes.louis
    (re_approx === :auto && re_approx_method === nothing) || return nothing
    (constants === nothing && constants_re === nothing) || return nothing
    if lou.status === :deferred
        lou = _louis_resolve_deferred(res, notes)
        lou === nothing && return nothing
    end
    if lou.status !== :ok
        # the marginal Hessian is that of the declared model (#579)
        anneal_note = lou.status === :anneal_to_fixed ?
            " The standard errors are those of the declared model, in which the annealed random effects keep their declared prior, not of the collapsed model that the fit represents; for final uncertainty quantification refit the model with each annealed random effect replaced by its mean." :
            ""
        lou.status === :off ||
            @warn "Louis information unavailable for this fit ($(lou.status)); Wald UQ uses the FOCEI/Laplace marginal Hessian instead.$(anneal_note)" status = lou.status
        return nothing
    end
    lou.coords == coords || return nothing
    return lou
end
