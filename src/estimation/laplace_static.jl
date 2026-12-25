# Laplace gradient of an individual with 1 to 6 scalar Normal random effects that no other individual
# shares, on fixed-size arrays. Formulas of `_laplace_grad_batch` with the exact Hessian H at the
# mode; trace term as in `_onepass_trace_derivatives`: tr(A⁻¹ ∂H) = Σ_l v_l' ∂H v_l with
# A = -H = U'U and (v_1, ..., v_NB) = U⁻¹, so one pass per random effect.
# shortcut: explicit formulas only; batches with shared effects, other distributions of the random
# effects and FOCEI take `_laplace_grad_batch`.

# O: positions in θ of the fixed effects of the observation model, RN: names of the random effects
struct _StPlan{NB, NT, O, RN, AX, AE, B}
    axθ::AX
    axη::AE
    builder::B
end
_StPlan{NB, NT, O, RN}(axθ::AX, axη::AE, builder::B) where {NB, NT, O, RN, AX, AE, B} =
    _StPlan{NB, NT, O, RN, AX, AE, B}(axθ, axη, builder)

# `nothing`: outside the scope; `missing`: the formula has no value at this θ (start value far
# off), so the next θ has to decide
function _st_plan(dm::DataModel, batch_infos, θ::ComponentArray, const_cache, c::_LLCache)
    model = get_model(dm)
    rc = get_laplace_cache(get_re_group_info(dm))
    (get_de(model) === nothing && model.formulas.rowbatch === nothing && rc !== nothing) || return nothing
    names = Tuple(rc.re_names)
    nb, nt = length(names), length(θ)
    (1 <= nb <= 6 && nt <= 24 && rc.eta_template !== nothing && all(rc.is_scalar)) || return nothing
    all(==(:Normal), values(get_re_types(get_random(model)))) || return nothing
    (any(any, const_cache.is_const) || c.re_kink || _is_foce(c) || _edge_possible(dm)) && return nothing
    (c.twin === nothing && get_likelihood_weights(dm) === nothing) || return nothing
    _symmetrize_psd_params(θ, get_fixed(model)) === θ || return nothing
    all(info -> length(get_inds(info)) == 1 && get_n_b(info) == nb, batch_infos) || return nothing
    # at the default start, not at 0: a formula can be undefined there (ka = CL / V)
    start(info) = _laplace_default_b0(dm, info, θ, const_cache, c)
    all(info -> _nonsmooth_class(dm, info, θ, start(info), const_cache, c) == 0, batch_infos) || return nothing
    d = try
        _focei_obs_dists_or_nothing(dm, first(batch_infos), θ, start(first(batch_infos)), const_cache, c)
    catch err
        _is_numeric_error(err) || rethrow()
        nothing
    end
    d === nothing && return missing
    all(x -> x isa Distributions.UnivariateDistribution && !_is_hmm_dist(x), d) || return nothing
    return _StPlan{nb, nt, Tuple(_theta_split_obs_re(dm, θ)[1]), names}(
        getaxes(θ), getaxes(rc.eta_template), create_random_effect_distribution(get_random(model))
    )
end

# The plan of this fit in `ebe.static`, keyed by the batch vector as the block-arrow structures
function _st_plan!(ebe::_LaplaceCache, dm::DataModel, batch_infos, θ::ComponentArray, const_cache, ll_cache)
    s = ebe.static
    s !== nothing && s[1] === batch_infos && s[2] === getaxes(θ) && return nothing
    isempty(batch_infos) && return nothing
    P = _st_plan(dm, batch_infos, θ, const_cache, ll_cache isa AbstractVector ? first(ll_cache) : ll_cache)
    ebe.static = P === missing ? nothing : (batch_infos, getaxes(θ), P)
    return nothing
end

@inline _st_dual(::Type{G}, x::T, i::Int, ::Val{N}) where {G, T, N} =
    ForwardDiff.Dual{G, T, N}(x, ForwardDiff.Partials{N, T}(ntuple(j -> ifelse(j == i, one(T), zero(T)), Val(N))))

# log p(y_i | θ, b): the generated formula on fixed-size containers
struct _StData{P, D, C, I, V}
    plan::P
    dm::D
    cache::C
    i::Int
    ind::I
    vrows::V
end
@inline function (f::_StData)(θ::SVector, b::SVector)
    model = get_model(f.dm)
    θc, ηc = ComponentArray(θ, f.plan.axθ), ComponentArray(b, f.plan.axη)
    cc = get_const_cov(f.ind)
    ctx = (;
        fixed_effects = θc, random_effects = ηc, prede = calculate_prede(model, θc, ηc, cc),
        helpers = f.cache.helpers, model_funs = f.cache.model_funs,
    )
    return _ll_rows_obs(
        f.dm, f.i, θc, ηc, f.cache, nothing, model.formulas.obs, ctx, NamedTuple(), cc,
        get_obs(get_series(f.ind)), f.vrows, get_obs_cols(f.dm), promote_type(eltype(θ), eltype(b)), nothing
    )
end

# log f along b + r v, r with two single-partial levels: value, first and second derivative in r,
# each with its derivatives in x = (θ[O], b)
@noinline function _st_dir(data::D, θd, bd::SVector{NB, DX}, v::SVector{NB, Float64}) where {D, NB, DX}
    R = ForwardDiff.Tag{_TagStB, DX}
    b = SVector{NB}(
        ntuple(
            j -> ForwardDiff.Dual{R}(ForwardDiff.Dual{R}(bd[j], DX(v[j])), ForwardDiff.Dual{R}(DX(v[j]), zero(DX))), Val(NB)
        )
    )
    y = data(θd, b)
    y1 = ForwardDiff.value(y)
    return ForwardDiff.value(y1), ForwardDiff.partials(y1, 1), ForwardDiff.partials(ForwardDiff.partials(y, 1), 1)
end

# (log f, log det(-H), gradient, db*/dθ) at the mode b; `nothing`: -H not positive definite
@noinline function _st_grad(
        data::D, θ::SVector{NT, Float64}, b::SVector{NB, Float64}, μ, σ, H::SMatrix{NB, NB, Float64}, ::Val{O}
    ) where {D, NT, NB, O}
    C = cholesky(Symmetric(-H); check = false)
    issuccess(C) || return nothing
    U = SMatrix{NB, NB, Float64}(C.U)
    V = SMatrix{NB, NB, Float64}(C.U \ one(H))
    no = length(O)
    n = Val(no + NB)
    X = ForwardDiff.Tag{_TagStX, Float64}
    pos(k) = something(findfirst(==(k), O), 0)
    at(p, k) = (m = pos(k); m == 0 ? 0.0 : p[m])
    θd = SVector{NT}(ntuple(k -> _st_dual(X, θ[k], pos(k), n), Val(NT)))
    bd = SVector{NB}(ntuple(j -> _st_dual(X, b[j], no + j, n), Val(NB)))
    y = ntuple(l -> _st_dir(data, θd, bd, V[:, l]), Val(NB))
    f = y[1][1]
    # the prior, with derivatives in θ
    v = 1 ./ σ .^ 2
    z = b .- μ
    lp = sum(-z .^ 2 .* v ./ 2 .- log.(σ))
    gp = -z .* v
    # rows v_l' ∂∇_b log f; the data part, then the prior
    VG = SMatrix{NB, NT, Float64}(ntuple(q -> at(ForwardDiff.partials(y[mod1(q, NB)][2]), fld1(q, NB)), Val(NB * NT)))
    Gp = SMatrix{NB, NT, Float64}(ntuple(q -> ForwardDiff.partials(gp[mod1(q, NB)], fld1(q, NB)), Val(NB * NT)))
    VGt = VG + V' * Gp
    db = V * VGt
    # ∇_b log f(b): not 0, b is the mode only up to the step tolerance (see `_laplace_grad_batch`)
    Vg = SVector{NB}(ntuple(l -> ForwardDiff.value(y[l][2]), Val(NB))) + V' * map(ForwardDiff.value, gp)
    ld = -sum(ntuple(l -> ForwardDiff.partials(y[l][3]), Val(NB)))
    ldp = sum(ntuple(j -> sum(abs2, V[j, :]) * ForwardDiff.partials(v[j]), Val(NB)))
    ldb = SVector{NB}(ntuple(j -> ld[no + j], Val(NB)))
    grad = SVector{NT}(
        ntuple(
            k -> at(ForwardDiff.partials(f), k) + ForwardDiff.partials(lp, k) -
                (at(ld, k) + ldp[k] + dot(db[:, k], ldb)) / 2 + dot(VGt[:, k], Vg), Val(NT)
        )
    )
    return ForwardDiff.value(f) + ForwardDiff.value(lp) - NB * log(2π) / 2, 2 * sum(log, diag(U)), grad, db
end

# `_laplace_grad_term` of batch bi with the exact Hessian that the mode search or the objective left at
# b; `nothing`: no such Hessian, or no finite result here
_st_grad_term(::Nothing, args...) = nothing
function _st_grad_term(
        P::_StPlan{NB, NT, O, RN}, dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, cache::_LLCache,
        ebe::_LaplaceCache, bi::Int
    ) where {NB, NT, O, RN}
    hc = ebe.hess_cache
    (hc !== nothing && hc.last_valid[bi] && hc.last_b[bi] == b) || return nothing
    hc.last_chol[bi] !== nothing || hc.last_seed[bi] isa ExactHessianCurvature || return nothing
    i = only(get_inds(info))
    ind = get_individuals(dm)[i]
    θs = SVector{NT, Float64}(θ)
    θP = SVector{NT}(ntuple(k -> _st_dual(ForwardDiff.Tag{_TagStP, Float64}, θs[k], k, Val(NT)), Val(NT)))
    T = eltype(θP)
    r = try
        d = P.builder(ComponentArray(θP, P.axθ), get_const_cov(ind), cache.model_funs, cache.helpers)
        μ = SVector(ntuple(k -> convert(T, getfield(d, RN[k]).μ), Val(NB)))
        σ = SVector(ntuple(k -> convert(T, getfield(d, RN[k]).σ), Val(NB)))
        data = _StData(P, dm, cache, i, ind, _xvrows(dm, cache.vary_cache, i))
        _st_grad(data, θs, SVector{NB, Float64}(b), μ, σ, SMatrix{NB, NB, Float64}(hc.last_H[bi]), Val(O))
    catch err
        _is_numeric_error(err) || rethrow()
        nothing
    end
    r === nothing && return nothing
    logf, logdet, grad, db = r
    (isfinite(logf) && all(isfinite, grad)) || return nothing
    _laplace_store_predictor!(ebe.bstar_cache, bi, θ, b, db)
    return (; logf, logdet, grad = ComponentArray(Vector(grad), getaxes(θ)))
end
