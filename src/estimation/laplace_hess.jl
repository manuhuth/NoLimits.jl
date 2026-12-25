# Exact Hessian of the Laplace/FOCEI marginal objective from what its gradient has computed (#737).
#
# One batch contributes φ = log f(θ, b*) - ½ logdet A(θ, b*), A = -H, H the curvature of the
# expansion. With θ = θ(x), x the parameters of the optimizer or of Wald UQ, z = (x, b),
# V = [I; db*/dx] and
#     S(z) = log f(z) - λ'∇_b log f(z) + ½ tr(W H(z)),
# W = A⁻¹ and λ = ½ (-∇²_b log f)⁻¹ ∂_b logdet A held at their values at the mode,
#     ∇²φ = V'(∇²S)V + ½ [tr(W H_a W H_c)]_ac,   H_a = dH/dx_a along the mode.
# λ makes ∂S/∂b = 0, so no second derivative of the mode enters (Eq. 22 of van de Beek et al.
# 2026, doi:10.64898/2026.12.17.774778).
# Modes, W, λ and the first derivatives of the outcome terms are those of the gradient
# (`hess_sink`); only ∇²S is new. S is a sum over the individuals of outcome terms, functions of
# (θ[o], b), and of prior terms, which need no model solve; each depends on the individual's own
# random effects only.
#
# Gaussian random effects b = m(x) + L(x) η, with covariance L L', are replaced by η, which
# changes φ by a constant. In b, terms as large as the inverse covariance cancel, and an almost
# singular covariance matrix leaves no correct digit; in η, all terms stay moderate. With ℓ the
# log-likelihood of the outcomes plus the log density of the other random effects, g and H its
# gradient in b and its curvature, and λ = L κ, W = L Ω L' (L = I for the other effects),
#     S = ℓ - (L κ)'g + ½ tr(L Ω L' H) - ½ η'η + κ'η,   κ and Ω held fixed,
# with the last two terms over the Gaussian effects only.
# The second derivative along (x_a, η_a) is the one of the outcome terms of S at fixed λ and W, as
# without the substitution, plus the terms in the derivatives of L and m (`_hess_batch`,
# `_add_trace_terms!` and `_gauss_prior_hess`), which need no further model evaluation.

# Directions per block and level of this Hessian: one size for every model and every function, so that
# the code around the model evaluation is compiled once, at installation.
const _HESS_BLOCK = ForwardDiff.Chunk{2}()

# For the gradients of MCMC: n coordinates in equal blocks of at most `max`. Larger blocks run faster,
# but take longer to compile.
_hess_chunk(n::Int, max::Int) = ForwardDiff.Chunk{cld(n, cld(n, max))}()

# Dual numbers of the two directions of `_curvature_scalar`, and the tags of the inner and the
# outer level for the Hessian around them. The directions are innermost for the ODE solves:
# `_ode_dual_compress` reseeds every level outside of one that it compresses, which would enlarge
# a single partial. The two levels need different tags: the solvers strip two levels for the type
# of their coefficients, which leaves the inner level in them where FOCEI adds a third.
const _CurvDual1 = ForwardDiff.Dual{ForwardDiff.Tag{_TagRevB, Float64}, Float64, 1}
const _CurvDual = ForwardDiff.Dual{ForwardDiff.Tag{_TagRevBB, _CurvDual1}, _CurvDual1, 1}
const _HessXTag1 = ForwardDiff.Tag{_TagHessX, _CurvDual}
const _HessXTag2 = ForwardDiff.Tag{_TagHessX, ForwardDiff.Dual{_HessXTag1, _CurvDual, 1}}

# Calls `use(g(y), I, J)` for y(u) = y0 + V u + ½ T[u, u] at u = 0 in nested Duals, I the block of
# coordinates of the inner and J of the outer partials. `T[l]`: the curvature of y_l over the
# first columns of V, empty for none. `ForwardDiff.hessian` also evaluates the blocks below the
# diagonal, nearly half of the work when there are many.
function _each_block(@nospecialize(use), @nospecialize(g), y0, V, T, chunk::ForwardDiff.Chunk{N}) where {N}
    T1 = ForwardDiff.Dual{_HessXTag1, Float64, N}
    return _each_block(use, g, y0, V, T, chunk, T1, ForwardDiff.Dual{_HessXTag2, T1, N})
end
# The types are parameters because a closure on Julia 1.10 forgets which type it has captured.
Base.@nospecializeinfer function _each_block(
        @nospecialize(use), @nospecialize(g), y0, V, T, ::ForwardDiff.Chunk{N}, ::Type{T1}, ::Type{T2}
    ) where {N, T1, T2}
    seed(f, ::Type{R}, block) where {R} =
        ForwardDiff.Partials{N, R}(ntuple(k -> k <= length(block) ? R(f(block[k])) : zero(R), Val(N)))
    curv(l, i, j) = max(i, j) <= size(T[l], 1) ? T[l][i, j] : 0.0
    blocks = collect(Iterators.partition(axes(V, 2), N))
    for (a, I) in enumerate(blocks), J in blocks[a:end]
        y = map(eachindex(y0)) do l
            outer = seed(j -> T1(V[l, j], seed(i -> curv(l, i, j), Float64, I)), T1, J)
            T2(T1(y0[l], seed(i -> V[l, i], Float64, I)), outer)
        end
        use(g(y), I, J)
    end
    return nothing
end
_second(y, m, k) = ForwardDiff.partials(ForwardDiff.partials(y, m), k)

# Hessian of u -> g(y(u)) at u = 0, see `_each_block`.
Base.@nospecializeinfer function _block_hessian(@nospecialize(g), y0, V, T, chunk)
    H = zeros(size(V, 2), size(V, 2))
    _each_block(g, y0, V, T, chunk) do y, I, J
        # a constant function has no partials
        y isa ForwardDiff.Dual || return
        for (m, j) in enumerate(J), (k, i) in enumerate(I)
            H[i, j] = H[j, i] = _second(y, m, k)
        end
    end
    return H
end

# dθ/dx and the curvatures of the entries of θ(x), empty for the linear ones.
struct _CollectTheta{F}
    θ_of::F
end
(c::_CollectTheta)(x) = collect(c.θ_of(x))

Base.@nospecializeinfer function _theta_derivs(@nospecialize(θ_of), x)
    n = length(x)
    f = _CollectTheta(θ_of)
    D = ForwardDiff.jacobian(f, x)::Matrix{Float64}
    T = fill(zeros(0, 0), size(D, 1))
    _each_block(f, x, Matrix(1.0I, n, n), fill(zeros(0, 0), n), _HESS_BLOCK) do θ, I, J
        for l in eachindex(θ), (m, j) in enumerate(J), (k, i) in enumerate(I)
            t = _second(θ[l], m, k)
            iszero(t) && continue
            isempty(T[l]) && (T[l] = zeros(n, n))
            T[l][i, j] = T[l][j, i] = t
        end
    end
    return D, T
end

# L⁻¹B, or L⁻ᵀB with trans = 'T': `L \ B` calls LAPACK's `trtrs`, which wakes the BLAS threads for
# matrices of any size.
_lsolve(L, B, trans = 'N') = BLAS.trsm!('L', 'L', trans, 'N', 1.0, parent(L), Matrix(B))

# C with W = C C'; NaN (then finite differences are used) when rounding has made W indefinite.
function _inverse_root(W)
    F = cholesky(Symmetric(W); check = false)
    return issuccess(F) ? Matrix(F.L) : fill(NaN, size(W))
end

# f(b) - D_λ f(b) + ½ Σ_k D²f(b)[c_k, c_k] over the columns c_k of C: one evaluation of f per
# column with two single-partial levels, the λ term in the mixed seed of the first.
function _curvature_scalar(f::F, b, C::Matrix{Float64}, λ::Vector{Float64}) where {F}
    partial(x) = ForwardDiff.Partials((x,))
    return sum(axes(C, 2)) do k
        x = map(eachindex(b)) do l
            mixed = k == 1 ? -2 * λ[l] : 0.0
            b[l] + _CurvDual(_CurvDual1(0.0, partial(C[l, k])), partial(_CurvDual1(C[l, k], partial(mixed))))
        end
        _curvature_part(f(x), k == 1)
    end
end
_curvature_part(y::Real, first::Bool) = (first ? ForwardDiff.value(ForwardDiff.value(y)) : 0.0) +
    ForwardDiff.partials(ForwardDiff.partials(y, 1), 1) / 2
_curvature_part(y::ForwardDiff.Dual{Tg, V, N}, first::Bool) where {Tg <: Union{_HessXTag1, _HessXTag2}, V, N} =
    ForwardDiff.Dual{Tg}(
    _curvature_part(ForwardDiff.value(y), first), ntuple(k -> _curvature_part(ForwardDiff.partials(y, k), first), Val(N))
)

# A failed evaluation has no partials and would count as zero in the Hessian. The error leads to
# finite differences, with this reason.
_no_hess_value(dm::DataModel, info::REBatchInfo) = error(
    "the outcome model of individual $(_individual_id(dm, only(get_inds(info)))) could not be evaluated " *
        "with the derivatives that the Hessian needs, for example because an ODE solve failed"
)

# Outcome terms of S for one individual (`info`: its single-individual batch), W = C C'. For the
# exact Hessian ...
function _hess_outcome_scalar(
        ::ExactHessianCurvature, dm::DataModel, info::REBatchInfo, θ, b, const_cache, cache, λ, W, C
    )
    i = only(get_inds(info))
    return _curvature_scalar(b, C, λ) do bv
        ll = _loglikelihood_individual(dm, i, θ, _build_eta_ind(dm, i, info, bv, const_cache, θ), cache)
        isfinite(ll) ? ll : _no_hess_value(dm, info)
    end
end

# ... and for the Fisher information (FOCEI/FOCE), from the closed-form scores.
function _hess_outcome_scalar(
        c::FisherInformationCurvature, dm::DataModel, info::REBatchInfo, θ, b, const_cache, cache, λ, W, C
    )
    T = promote_type(eltype(θ), eltype(b))
    ys = _focei_obs_values_batch(dm, info, cache)
    isempty(ys) && return zero(T)
    # FOCE takes the dispersion at the prior mean
    tctx, own = c.interaction && !_is_foce(cache) ? (nothing, nothing) : _prior_dists(dm, info, θ, cache)
    parts = _focei_dists_jacobian(dm, info, θ, b, const_cache, cache, c.interaction, tctx, own)
    (parts === nothing || parts[2] === nothing) && _no_hess_value(dm, info)
    dists, J = parts
    vobs = _focei_obs_weights_batch(dm, info)
    g = zeros(T, length(b))
    (length(ys) == length(dists) && _focei_add_scores!(g, dists, ys, J, vobs)) || _no_hess_value(dm, info)
    return convert(
        T, _foce_sum_logpdf(dists, ys, vobs, T) - dot(λ, g) - dot(W, _focei_data_term(J, dists, T, vobs)) / 2
    )::T
end

_hess_re_names(dm::DataModel) = get_re_names(get_laplace_cache(get_re_group_info(dm)))

# Per random effect: is it Gaussian (log-normal ones on their log scale), and so replaced by η?
function _gauss_res(dm::DataModel)
    types = get_re_types(get_random(get_model(dm)))
    return [getproperty(types, re) in (:Normal, :MvNormal, _LOG_RE_TYPES...) for re in _hess_re_names(dm)]
end

# (random effect, positions in b) of the levels whose prior is counted with this individual, as
# in `_re_free_prior_logf`.
_counted_levels(info::REBatchInfo) = [
    (ri, r) for (ri, rinfo) in enumerate(get_re_info(info))
        for (r, rep) in zip(get_ranges(rinfo), get_reps(rinfo)) if rep == only(get_inds(info))
]

# Terms of S from the non-Gaussian priors of one individual, the same for every curvature.
function _hess_prior_scalar(dm::DataModel, info::REBatchInfo, θ, b, cache, λ, W, gauss)
    T = promote_type(eltype(θ), eltype(b))
    S = zero(T)
    dists = _own_re_dists(dm, only(get_inds(info)), θ, cache)
    for (ri, r) in _counted_levels(info)
        gauss[ri] && continue
        re, rinfo = _hess_re_names(dm)[ri], get_re_info(info)[ri]
        scalar, chart = get_is_scalar(rinfo), _is_chart(rinfo)
        S += _curvature_scalar(b[r], _inverse_root(W[r, r]), λ[r]) do v
            chart ? _re_chart_prior_lp(rinfo.chart, dists, re, v, false, NamedTuple(), eltype(v)) :
                _re_prior_lp(dists, re, scalar ? v[1] : v, false, NamedTuple(), eltype(v))
        end
    end
    return S::T
end

# (random effect, positions in b, representative individual) of the levels in a batch.
_levels(info::REBatchInfo) = Tuple{Int, UnitRange{Int}, Int}[
    (ri, r, rep) for (ri, rinfo) in enumerate(get_re_info(info))
        for (r, rep) in zip(get_ranges(rinfo), get_reps(rinfo))
]

# Gaussian random-effect distributions of the individuals `is` at θ[q] = y, individual by individual.
function _gauss_dists(dm::DataModel, is, θ::ComponentArray, q, y, cache)
    θy = _symmetrize_psd_params(_theta_with(θ, q, y), get_fixed(get_model(dm)))
    res = _hess_re_names(dm)[_gauss_res(dm)]
    return [getproperty(d, re) for d in [_own_re_dists(dm, i, θy, cache) for i in is] for re in res]
end

# Gaussian prior of a random effect: the mean m, the factor L of the covariance L L', and the
# columns L⁻¹ dm/dx_a and slices L⁻¹ dL/dx_a for the entries a of x that move them.
const _GaussPrior = @NamedTuple{
    m::Vector{Float64}, L::LowerTriangular{Float64, Matrix{Float64}}, dm::Matrix{Float64},
    dL::Array{Float64, 3},
}

# Gaussian priors, one per random effect, of the levels that the individuals `is` represent; θ[q]
# are the parameters of the distributions, `dirs`: see `_hess_dirs`. If some of them are marked in
# `both`, the derivatives through these alone follow behind the ones through all.
function _gauss_priors(dm::DataModel, is, θ::ComponentArray, cache, dirs)
    (; D, T, q, qc, both) = dirs
    y0, Dq = θ[q], D[q, qc]
    dists(y) = _gauss_dists(dm, is, θ, q, y, cache)
    V = any(both) ? hcat(Dq, Dq .* both) : Dq
    nv = size(V, 2)
    ns = map(length, dists(y0))
    # value and Jacobian from one Dual evaluation: LAPACK's factor of the values alone has other
    # rounding errors, which a nearly singular covariance would amplify
    f(u) = reduce(vcat, map(_gauss_mL, dists(y0 .+ V * u[1:nv])))
    res = ForwardDiff.DiffResults.JacobianResult(zeros(sum(n -> n + n^2, ns)), zeros(nv + 1))
    ForwardDiff.jacobian!(res, f, zeros(nv + 1))
    v, J = ForwardDiff.DiffResults.value(res), ForwardDiff.DiffResults.jacobian(res)
    parts, k = _GaussPrior[], 0
    for n in ns
        rm, rL = k .+ (1:n), (k + n) .+ (1:(n^2))
        k += n + n^2
        L = LowerTriangular(reshape(v[rL], n, n))
        dL = reshape(_lsolve(L, reshape(J[rL, 1:nv], n, :)), n, n, nv)
        push!(parts, (; m = v[rm], L, dm = _lsolve(L, J[rm, 1:nv]), dL))
    end
    return (; y0, Dq, Tq = _sub_curvature(T, q, qc), dists, parts)
end
_gauss_mL(d::Normal) = [d.μ, d.σ]
_gauss_mL(d::MvNormal) = vcat(d.μ, vec(_cov_factor(d.Σ)))
_gauss_mL(d::LogNormal) = [d.μ, d.σ]
_gauss_mL(d::Distributions.MvLogNormal) = _gauss_mL(d.normal)
_cov_factor(Σ::Distributions.PDMats.PDMat) = Matrix(Σ.chol.L)
_cov_factor(Σ) = Matrix(cholesky(Matrix(Σ)).L)
_sub_curvature(T, pos, cols) = [isempty(t) ? t : t[cols, cols] for t in T[pos]]

# Hessian in x[qc] of Σ (L⁻ᵀe)'m + ⟨L⁻ᵀQ, L⟩ over the priors, L⁻ᵀ held fixed; `sums` = [e Q] of
# each.
function _gauss_prior_hess(gp, sums)
    ws = [vec(_lsolve(p.L, s, 'T')) for (p, s) in zip(gp.parts, sums)]
    return _block_hessian(gp.y0, gp.Dq, gp.Tq, _HESS_BLOCK) do y
        sum(((d, w),) -> dot(_gauss_mL(d), w), zip(gp.dists(y), ws))
    end
end

# M += V'(∇²S)V, V = [I; B] and B = db*/dx, for `S(θ, b)` that depends on θ through θ[pos] only;
# `cols`: the entries of x that move θ[pos]. In the coordinates (x[cols], b) or along V,
# whichever are fewer.
struct _ProjectedS{F, A}
    S::F
    θ::A
    pos::Vector{Int}
end
(p::_ProjectedS)(y) = p.S(_theta_with(p.θ, p.pos, view(y, eachindex(p.pos))), y[(length(p.pos) + 1):end])

Base.@nospecializeinfer function _add_projected_hess!(@nospecialize(S), M, @nospecialize(θ::ComponentArray), b, pos, cols, dirs, B)
    (; D, T) = dirs
    n, nb, na = length(cols), length(b), size(M, 1)
    along = na < n + nb
    V = along ? vcat(D[pos, :], B) :
        [D[pos, cols] zeros(length(pos), nb); zeros(nb, n) Matrix(1.0I, nb, nb)]
    isempty(V) && return M
    Tz = vcat(along ? T[pos] : _sub_curvature(T, pos, cols), fill(zeros(0, 0), nb))
    H = _block_hessian(_ProjectedS(S, θ, pos), vcat(Vector{Float64}(θ[pos]), b), V, Tz, _HESS_BLOCK)
    if along
        M .+= H
    else
        U = vcat(Matrix(1.0I, na, na)[cols, :], B)
        M .+= U' * H * U
    end
    return M
end

# dθ/dx and its curvature (`_theta_derivs`), the positions in θ of the fixed effects of the
# outcome side (`o`), of those in the random-effects distributions (`q`) and in the non-Gaussian
# ones (`r`), and the entries of x that move them (`oc`, `qc`, `rc`). FOCE: the prior means enter
# the outcome side. `gauss`: see `_gauss_res`. `Dt`: dθ/dx in the rows whose first derivatives are
# taken from the gradient state, those of the outcome terms and of the non-Gaussian priors; `both`
# marks the ones of θ[q] among them, whose derivatives contain the Gaussian priors too.
Base.@nospecializeinfer function _hess_dirs(@nospecialize(dm::DataModel), @nospecialize(θ::ComponentArray), D, T, foce::Bool, gauss, reps, @nospecialize(cache))
    o, p = _theta_split_obs_re(dm, θ)
    re_syms = get_re_syms(get_random(get_model(dm)))
    of(res) = _flat_positions(θ, unique(n for re in res for n in getproperty(re_syms, re) if hasproperty(θ, n)))
    names = _hess_re_names(dm)
    q = union(p, of(names))
    r = all(gauss) ? Int[] : setdiff(q, setdiff(of(names[gauss]), of(names[.!gauss])))
    first_order = any(gauss) ? union(o, r) : collect(eachindex(θ))
    if foce
        if !isempty(reps)
            means(y) = reduce(vcat, [_gauss_mL(d)[1:length(d)] for d in _gauss_dists(dm, reps, θ, q, y, cache)])
            J = ForwardDiff.jacobian(means, θ[q])
            first_order = union(first_order, q[findall(c -> any(!iszero, c), eachcol(J))])
        end
        o = collect(eachindex(θ))
    end
    # A first derivative can vanish where the second does not (`:lie` scale at equal eigenvalues).
    cols(pos) = findall(axes(D, 2)) do c
        any(!iszero, view(D, pos, c)) || any(t -> !isempty(t) && any(!iszero, view(t, :, c)), T[pos])
    end
    return (;
        D, T, o, oc = cols(o), q, qc = cols(q), r, rc = cols(r), gauss,
        Dt = D .* (axes(D, 1) .∈ Ref(first_order)), both = q .∈ Ref(first_order),
    )
end

# What the individuals of a batch share: `subs`, per individual its single-individual batch and
# the positions in b; B = db*/dx; for η in place of b, `M`, the terms of ∇²φ that are sums over
# the Gaussian levels, with N_a = L⁻¹L_a and e = η - κ,
#     -η_a'η_c + e'(N_a η_c + N_c η_a) - (N_a κ)'(η_c - N_c'η) - (N_c κ)'(η_a - N_a'η),
# and `sums`, the coefficients [e, e η' - η κ'] for `_gauss_prior_hess`.
Base.@nospecializeinfer function _hess_batch(
        @nospecialize(dm::DataModel), @nospecialize(θ::ComponentArray), info::REBatchInfo, s, const_cache, dirs, prior::F
    ) where {F}
    (; Dt, qc, gauss, both) = dirs
    (; st, b, λ) = s
    subs = if st !== nothing
        collect(zip(st.subs, st.maps))
    elseif length(get_inds(info)) == 1
        [(info, collect(eachindex(b)))]
    else
        [_ba_sub_batch(dm, info, i, const_cache)[1:2] for i in get_inds(info)]
    end
    nb, na = length(b), size(Dt, 2)
    G, Y, M = zeros(nb, na), zeros(nb, na), zeros(na, na)
    sums = Tuple{Int, Int, Matrix{Float64}}[]
    nb == 0 && return (; subs, B = G, M, sums)
    maps = st === nothing ? [collect(1:nb)] : st.maps
    for (d, m) in zip(s.ds, maps)
        G[m, :] .+= d.Gθ * Dt
    end
    any(gauss) || return (; subs, B = s.db(G), M, sums)
    # B = Y + L η_a with Y = m_a + L_a η, and
    # -∇²_b log f (L η_a) = ∂g/∂x_a + (∇²_b log f) Y + L⁻ᵀ (N_a'η + L⁻¹Y)
    levels = map(filter(l -> gauss[l[1]], _levels(info))) do (ri, r, rep)
        p = prior(rep, ri)
        η = p.L \ (b[r] .- p.m)
        (; p, r, rep, ri, η, κ = p.L \ λ[r], R = _slices_tmul(p.dL, η))
    end
    nq = length(qc)
    all_q = 1:nq   # the derivatives through all of θ[q], see `_gauss_priors`
    for (; p, r, η, R) in levels
        y = p.dm .+ _slices_mul(p.dL, η)
        g = _lsolve(p.L, R .+ y, 'T')
        G[r, qc] .+= g[:, all_q]
        any(both) && (G[r, qc] .-= g[:, nq .+ all_q])
        Y[r, qc] = p.L * y[:, all_q]
    end
    for (d, m) in zip(s.ds, maps)
        G[m, qc] .+= d.Hex * Y[m, qc]
    end
    X = s.db(G)::Matrix{Float64}
    for (; p, r, rep, ri, η, κ, R) in levels
        N = view(p.dL, :, :, all_q)
        E, e, Nκ = _lsolve(p.L, X[r, :]), η .- κ, _slices_mul(N, κ)
        mul!(M, E', E, -1, 1)
        K = (_slices_tmul(N, e) .- Nκ)' * E
        K[:, qc] .+= Nκ' * R[:, all_q]
        M[qc, :] .+= K
        M[:, qc] .+= K'
        push!(sums, (rep, ri, hcat(e, e * η' .- η * κ')))
    end
    return (; subs, B = X .+ Y, M, sums)
end

# ... and for an individual whose random effects are all fixed (`constants_re`).
function _hess_fixed_scalar(dm::DataModel, info::REBatchInfo, θ, b, const_cache, cache)
    ll = _laplace_logf_batch(dm, info, θ, b, const_cache, cache)
    return isfinite(ll) ? ll : _no_hess_value(dm, info)
end

# The products N_c v and N_c'v with the slices of N, as columns.
_slices_mul(N, v) =
    [sum(N[i, j, c] * v[j] for j in axes(N, 2)) for i in axes(N, 1), c in axes(N, 3)]
_slices_tmul(N, v) =
    [sum(N[i, j, c] * v[i] for i in axes(N, 1)) for j in axes(N, 2), c in axes(N, 3)]

# Contribution of individual k of a batch to ∇²φ: `s` the gradient state of the batch, `x`: see
# `_hess_batch`. The terms in tr(W H) of a dense batch are taken at its first individual.
Base.@nospecializeinfer function _laplace_hess_part(
        @nospecialize(dm::DataModel), @nospecialize(θ::ComponentArray), batch::REBatchInfo, s, x, k, const_cache,
        @nospecialize(cache), dirs, prior::F
    ) where {F}
    (; o, oc, r, rc, gauss) = dirs
    st = s.st
    info, m = x.subs[k]
    fe = get_fixed(get_model(dm))
    λ, b, B = s.λ[m], s.b[m], x.B[m, :]
    M = zeros(size(B, 2), size(B, 2))
    W = st === nothing ? s.W[m, m] : _ba_inverse_block(st, s.F, s.W, k)
    C = _inverse_root(W)
    _add_projected_hess!(M, θ, b, o, oc, dirs, B) do θv, bv
        θs = _symmetrize_psd_params(θv, fe)
        isempty(m) ? _hess_fixed_scalar(dm, info, θs, bv, const_cache, cache) :
            _hess_outcome_scalar(s.hmode, dm, info, θs, bv, const_cache, cache, λ, W, C)
    end
    all(gauss) || _add_projected_hess!(M, θ, b, r, rc, dirs, B) do θv, bv
        _hess_prior_scalar(dm, info, _symmetrize_psd_params(θv, fe), bv, cache, λ, W, gauss)
    end
    if isempty(s.b) || st === nothing && k > 1
        return (; M, G = zeros(0, 0, 0), sums = Tuple{Int, Int, Matrix{Float64}}[])
    end
    whole = st === nothing && length(x.subs) > 1
    return _add_trace_terms!(
        M, whole ? batch : info, s, k, whole ? x.B : B, whole ? _inverse_root(s.W) : C, dirs, prior
    )
end

# The terms of ∇²φ from the change of the curvature H, of a dense batch or of individual k of a
# block-arrow batch: ½ tr(W H_a W H_c), and for η the terms of tr(L Ω L' H). W = C C'.
function _add_trace_terms!(M, info::REBatchInfo, s, k, B, C, dirs, prior::F) where {F}
    (; Dt, qc, gauss, both) = dirs
    st, d = s.st, s.ds[k]
    n, na, nq = size(C, 1), size(M, 1), length(qc)
    S = zeros(n, n, na)
    v = d.Jθ * Dt .+ d.Jb * B   # dH/dx_a along the mode as `_vech`
    for a in 1:na, j in 1:n, i in 1:j
        S[i, j, a] = S[j, i, a] = v[div(j * (j - 1), 2) + i, a]
    end
    A = _congruences(C, S)      # C'H_a C
    sums = Tuple{Int, Int, Matrix{Float64}}[]
    if any(gauss)
        # In η, with C for the root of Ω = L⁻¹W L⁻ᵀ and H for L'HL, H without the Gaussian priors:
        # tr(N_a Ω H_c) + tr(N_c Ω H_a) + tr(N_a Ω N_c'H), and H_a grows by H N_a + N_a'H
        nv = any(both) ? 2nq : nq
        Cη, H, NC = copy(C), (s.Hs[k] .+ s.Hs[k]') ./ 2, zeros(n, n, nv)
        levels = filter(l -> gauss[l[1]], _levels(info))
        for (ri, r, rep) in levels
            (; L, dL) = prior(rep, ri)
            Cη[r, :] = _lsolve(L, Cη[r, :])
            H[r, :] = L' * H[r, :]
            H[:, r] = H[:, r] * L
            for c in 1:nv, j in 1:n, l in eachindex(r), i in eachindex(r)
                NC[r[i], j, c] += dL[i, l, c] * Cη[r[l], j]
            end
            (st === nothing || rep == only(get_inds(info))) || continue
            H[r, r] += I
            for c in (nq + 1):nv
                X = Cη[r, :]' * NC[r, :, c]   # L'(d(-(L L')⁻¹)/dx_a)L = N_a + N_a'
                A[:, :, qc[c - nq]] .-= X .+ X'
            end
        end
        NC = NC[:, :, 1:nq]
        HC = H * Cη
        N = reshape(_lsolve(Cη, reshape(NC, n, :)), n^2, nq)
        HN = reshape(HC' * reshape(NC, n, :), n, n, nq)
        K = N' * reshape(A, n^2, na)
        M[qc, :] .+= K
        M[:, qc] .+= K'
        M[qc, qc] .+= N' * reshape(HN, n^2, nq)
        for (c, a) in enumerate(qc), j in 1:n, i in 1:n
            A[i, j, a] += HN[i, j, c] + HN[j, i, c]
        end
        HΩ = HC * Cη'
        for (ri, r, rep) in levels
            push!(sums, (rep, ri, hcat(zeros(length(r)), HΩ[r, r])))
        end
    end
    _add_gram!(M, A, 0.5)   # ½ tr(W H_a W H_c)
    st === nothing && return (; M, G = zeros(0, 0, 0), sums)
    # A block-arrow batch has W = R + U S⁻¹U', R block diagonal over the individuals and S the
    # Schur complement of the shared block. With G_a = Σ U'H_a U over the individuals, the trace
    # term is the sum of theirs and of -½ tr(S⁻¹U'H_a U S⁻¹U'H_c U), plus ½ tr(S⁻¹G_a S⁻¹G_c),
    # which the caller adds.
    sg, sl = st.shg[k], st.shl[k]
    U = zeros(n, length(sg))
    U[st.own[k], :] = -s.F.M[k]   # M[k] holds only the shared columns sg
    for (j, l) in enumerate(sl)
        U[l, j] = 1
    end
    G = _congruences(_lsolve(C, U), A)
    _add_gram!(M, _congruences(_inverse_root(s.W[sg, sg]), G), -0.5)
    return (; M, G, sums)
end

# C'A C for the symmetric slices A of `As`.
function _congruences(C, As)
    n, k = size(C)
    X = permutedims(reshape(C' * reshape(As, n, :), k, n, :), (2, 1, 3))
    return reshape(C' * reshape(X, n, :), k, k, :)
end

# M += c [⟨A_a, A_c⟩]_ac over the slices of A.
function _add_gram!(M, A, c)
    X = reshape(A, :, size(A, 3))
    return mul!(M, X', X, c, 1)
end

Base.@nospecializeinfer function _hess_foreach(@nospecialize(f), n::Int, nc::Int)
    nc == 1 || return _greedy_foreach(f, n, nc)
    for k in 1:n
        f(k, 1)
    end
    return nothing
end

# ∇²_x of the objective -φ at the point of the gradient state; `nothing` where a batch has no
# state (random effects with an edge or a kink, a kinked mixture, no one-pass derivatives).
Base.@nospecializeinfer function _laplace_state_hess(
        @nospecialize(state), D, T, @nospecialize(dm::DataModel), batch_infos, const_cache, @nospecialize(ll_cache),
        ebe_cache, serialization, foce::Bool
    )
    ws = [_batch_weight(dm, get_inds(info)) for info in batch_infos]
    use = findall(!iszero, ws)
    (isfinite(state.obj) && all(bi -> state.sink[bi] !== nothing, use)) || return nothing
    (; θ, sink) = state
    caches = serialization isa SciMLBase.EnsembleThreads ?
        _laplace_thread_caches(dm, ll_cache, Threads.maxthreadid(), ebe_cache) : [ll_cache]
    nc = length(caches)::Int
    foreach_task(f, n) = _hess_foreach(f, n, nc)
    # The Gaussian priors by representative individual: one set for all if they depend on fixed
    # effects only.
    gauss = _gauss_res(dm)
    fe_names, re_syms = get_names(get_fixed(get_model(dm))), get_re_syms(get_random(get_model(dm)))
    fixed_only = all(re -> getproperty(re_syms, re) ⊆ fe_names, _hess_re_names(dm)[gauss])
    reps = !any(gauss) ? Int[] : fixed_only ? [1] :
        unique(rep for bi in use for (ri, _, rep) in _levels(batch_infos[bi]) if gauss[ri])
    dirs = _hess_dirs(dm, θ, D, T, foce, gauss, reps, first(caches))
    # individuals in groups that share the Dual numbers of θ
    groups = collect(Iterators.partition(reps, 8))
    gps = Vector{Any}(undef, length(groups))
    foreach_task((g, c) -> (gps[g] = _gauss_priors(dm, groups[g], θ, caches[c], dirs)), length(groups))
    parts = reduce(vcat, [gp.parts for gp in gps]; init = _GaussPrior[])
    ng, gi = count(gauss), cumsum(gauss)
    slot = fixed_only ? Dict{Int, Int}() : Dict(zip(reps, 0:(length(reps) - 1)))
    at(rep, ri) = ng * get(slot, rep, 0) + gi[ri]
    prior(rep, ri) = parts[at(rep, ri)]
    na = size(D, 2)
    H = zeros(na, na)
    G = zeros(0, 0, na)
    total = [zeros(length(p.m), length(p.m) + 1) for p in parts]
    function add!(w, x)
        H .-= w .* x.M
        for (rep, ri, v) in x.sums
            total[at(rep, ri)] .+= w .* v
        end
        return
    end
    # in blocks, so that the matrices of all batches or individuals are never held at once
    xs = Vector{Any}(undef, length(batch_infos))
    for block in Iterators.partition(use, 8 * nc)
        foreach_task(length(block)) do k, _
            bi = block[k]
            xs[bi] = _hess_batch(dm, θ, batch_infos[bi], sink[bi], const_cache, dirs, prior)
        end
        for bi in block
            add!(ws[bi], xs[bi])
            xs[bi] = (; xs[bi].subs, xs[bi].B)
        end
    end
    tasks = [(bi, k) for bi in use for k in eachindex(xs[bi].subs)]
    for block in Iterators.partition(tasks, 8 * nc)
        out = Vector{Any}(undef, length(block))
        foreach_task(length(block)) do l, c
            bi, k = block[l]
            out[l] = _laplace_hess_part(
                dm, θ, batch_infos[bi], sink[bi], xs[bi], k, const_cache, caches[c], dirs, prior
            )
        end
        for ((bi, k), x) in zip(block, out)
            w, st, Sinv = ws[bi], sink[bi].st, sink[bi].W
            add!(w, x)
            st === nothing && continue
            k == 1 && (G = zeros(size(Sinv)..., na))
            sg = st.shg[k]
            G[sg, sg, :] .+= x.G
            k == length(st.subs) && _add_gram!(H, _congruences(_inverse_root(Sinv), G), -w / 2)
        end
    end
    if !isempty(gps) && !isempty(dirs.qc)
        Hq = Vector{Matrix{Float64}}(undef, length(gps))
        sums = collect(Iterators.partition(total, 8ng))
        foreach_task((g, _) -> (Hq[g] = _gauss_prior_hess(gps[g], sums[g])), length(gps))
        foreach(h -> H[dirs.qc, dirs.qc] .-= h, Hq)
    end
    # A parameter of the Gaussian priors that the data say nothing about: its terms cancel, and a
    # diagonal of rounding error squared next to a row of rounding error looks like correlations.
    # `full`: its curvature if the random effects were observed, the size of these terms.
    full = zeros(na)
    for bi in use, (ri, _, rep) in _levels(batch_infos[bi])
        gauss[ri] || continue
        p = prior(rep, ri)
        for (a, c) in enumerate(dirs.qc)
            full[c] += ws[bi] * (sum(abs2, view(p.dm, :, a)) + sum(abs2, view(p.dL, :, :, a)))
        end
    end
    s = sqrt.(max.(abs.(diag(H)), full))
    none = [all(abs.(H[:, c]) .<= 1.0e-12 .* s[c] .* s) for c in 1:na]
    H[none, :] .= 0
    H[:, none] .= 0
    return H
end

# Hessian over x of the marginal objective at θ(x) plus `extra(θ(x))` (`nothing` for none), from
# the last gradient call with `keep_hess`, which must have been at x; `nothing` and the reason
# where it is not available.
function _laplace_outer_hess(
        extra::E, θ_of::F, x::Vector{Float64}, dm::DataModel, batch_infos, const_cache, ll_cache,
        ebe_cache::_LaplaceCache; serialization, hmode
    ) where {F, E}
    _re_corr(dm) === nothing || return nothing, "correlated levels of a random effect (`re_correlation`)"
    try
        θ = ebe_cache.hess_state.θ
        D, T = _theta_derivs(θ_of, x)
        H = _laplace_state_hess(
            ebe_cache.hess_state, D, T, dm, batch_infos, const_cache, ll_cache, ebe_cache,
            serialization, _foce_of(hmode)
        )
        if H !== nothing
            extra === nothing || (
                H .+= _block_hessian(collect(θ), D, T, _HESS_BLOCK) do y
                    extra(ComponentArray(y, getaxes(θ)))
                end
            )
            all(isfinite, H) && return (H .+ H') ./ 2, ""
        end
        return nothing, "random effects whose density has an edge or a kink, an option without " *
            "the derivatives that the Hessian needs, or a value that is not finite"
    catch e
        e isa InterruptException && rethrow()
        return nothing, first(sprint(showerror, _nl_unwrap_exception(e)), 500)
    end
end
