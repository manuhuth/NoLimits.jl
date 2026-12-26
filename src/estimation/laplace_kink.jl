# Empirical-Bayes modes at a kink of the log-joint (#510).
#
# A `Distributions.Laplace` outcome contributes -|y - μ(b, θ)|/s to log f, so the mode b* is
# typically pinned at c_k(b, θ) = y_k - μ_k(b, θ) = 0 for some observations k (the active set
# A). There ∇_b log f ≠ 0 and the smooth implicit-function derivative of the mode does not
# apply. On the manifold c_A = 0 the |c_k| terms vanish, so log f equals each of its
# one-sided branches B (the function AD differentiates at c_k ≈ 0) and b*(θ) maximises B
# subject to c_A(b, θ) = 0:
#
#   ∇_b B + Jᵀν = 0,  c_A = 0,   J = ∂c_A/∂b,
#   [W Jᵀ; J 0] [db*/dθ; dν/dθ] = -[C; C_θ],
#   W = ∇²_bb (B + νᵀc_A),  C = ∂_θ ∇_b (B + νᵀc_A),  C_θ = ∂c_A/∂θ,
#   d log f(b*(θ), θ)/dθ = ∂_θ B + (∇_b B)ᵀ db*/dθ.
#
# The multipliers ν absorb the side of the branch, so it is never needed explicitly.
#
# ForwardDiff differentiates |c| at c = 0 (reached exactly by the inner solve) with first
# and second derivatives of different sides. The branch quantities are therefore evaluated
# at two points shifted off the manifold to the same side (c_A > 0, by less than the
# detection tolerance) and extrapolated linearly to the manifold.

# Distance in b below which the mode counts as lying on a kink (100 times the step tolerance
# 1e-10 that the default inner solve had before #683; the default is now 1e-8).
const _KINK_TOL = 1.0e-8

struct _KinkSet{E}
    ys::Vector{Float64}    # observed values of the active observations
    sel::Vector{Int}       # their positions in `_focei_obs_dists_batch` order
    c::Vector{Float64}     # their residuals at the mode, then 0 for each edge row
    J::Matrix{Float64}     # ∂c/∂b at the mode (full row rank), edge rows last
    ecoords::E             # `nothing`, or the batch edges `(js, sg, act)` (laplace_edge.jl)
    em::Vector{Int}        # entries of `ecoords` held on their edge: rows `_edge_row`
end
_KinkSet(ys, sel, c, J) = _KinkSet(ys, sel, c, J, nothing, Int[])
_kink_isempty(ks::_KinkSet) = isempty(ks.sel) && isempty(ks.em)

# Constraint row of a held entry of `_edge_coords`: -sg (b_j - e) >= 0 inside the support
# for an edge, b_j - μ for a Laplace random-effect kink (`sg` 0).
_edge_row(s::Int) = s == 0 ? 1 : -s

# The kink set `ks` with the active support edges `em` of `coords` stacked as constraint
# rows (#597): the kink rows kept are linearly independent on the free coordinates (a row
# in the span of the edge rows is implied by them). `nothing` when no kink row remains.
function _kink_with_edges(ks::_KinkSet, coords, em::Vector{Int}, nb::Int)
    isempty(em) && return ks
    js, sg, _ = coords
    free = setdiff(1:nb, js[em])
    isempty(free) && return nothing
    Jf = ks.J[:, free]
    F = qr(Matrix(transpose(Jf)), ColumnNorm())
    d = abs.(diag(F.R))
    (isempty(d) || d[1] == 0) && return nothing
    rank = count(>(1.0e-10 * d[1]), d)
    keep = sort!(F.p[1:rank])
    E = zeros(length(em), nb)
    for (r, m) in enumerate(em)
        E[r, js[m]] = _edge_row(sg[m])
    end
    return _KinkSet(
        ks.ys[keep], ks.sel[keep], vcat(ks.c[keep], zeros(length(em))),
        vcat(ks.J[keep, :], E), coords, em
    )
end

# The constraints of `ks` at (θ, b): kink residuals, then the rows of the held entries.
function _kink_constraints(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet
    )
    r = _kink_residuals(dm, info, θ, b, const_cache, cache, ks.ys, ks.sel)
    ks.ecoords === nothing && return r
    js, sg, _ = ks.ecoords
    e = _edge_values(dm, info, θ, cache, ks.ecoords)
    return vcat(r, [_edge_row(sg[m]) * (b[js[m]] - e[m]) for m in ks.em])
end

# Slope of log f along the active edge coordinates on the kink manifold (#597): the edge
# multipliers of the stacked system, g + Jᵀν on those coordinates. The one-sided slope
# ForwardDiff returns there depends on the side of the kink.
function _kink_edge_tilt(g::AbstractVector, ks::_KinkSet)
    nk = length(ks.sel)
    F = lu(ks.J * transpose(ks.J); check = false)
    issuccess(F) || return g
    ν = -(F \ (ks.J * g))
    gt = g .+ transpose(ks.J[1:nk, :]) * ν[1:nk]
    out = copy(g)
    js = ks.ecoords[1]
    for m in ks.em
        out[js[m]] = gt[js[m]]
    end
    return out
end

# c_A(θ, b) = y_A - μ_A(θ, b) for the observations `sel`; NaN when the model fails.
function _kink_residuals(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ys, sel
    )
    T = promote_type(eltype(θ), eltype(b))
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    dists = _focei_obs_dists_batch(dm, info, θ_re, b, const_cache, cache)
    (isempty(sel) || maximum(sel) <= length(dists)) || return fill(T(NaN), length(sel))
    out = Vector{T}(undef, length(sel))
    for (k, j) in enumerate(sel)
        d = dists[j]
        out[k] = d isa Distributions.Laplace ? ys[k] - d.μ : T(NaN)
    end
    return out
end

# Active kinks of the batch log-joint at (θ, b): `(code, set)` with `code` 1 when the batch
# has a nonsmooth outcome, 0 when it has none, -1 when the model did not evaluate; `set` is
# a `_KinkSet` of linearly independent active observations, or `nothing`.
function _kink_active_set(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache
    )
    get_n_b(info) == 0 && return (Int8(0), nothing)
    θf = _laplace_floatize(θ)
    bf = Float64[_laplace_value(x) for x in b]
    θ_re = _symmetrize_psd_params(θf, get_fixed(get_model(dm)))
    # any failure (also an outcome family the collector does not handle): no kink handling
    dists = try
        _focei_obs_dists_batch(dm, info, θ_re, bf, const_cache, cache)
    catch err
        err isa InterruptException && rethrow(err)
        return (Int8(-1), nothing)
    end
    isempty(dists) && return (Int8(-1), nothing)
    any(_is_nonsmooth_outcome, dists) || return (Int8(0), nothing)
    ys = _focei_obs_values_batch(dm, info)
    length(ys) == length(dists) || return (Int8(-1), nothing)
    vobs = _focei_obs_weights_batch(dm, info)
    cand = Int[
        j for j in eachindex(dists) if dists[j] isa Distributions.Laplace &&
            (vobs === nothing || !iszero(vobs[j]))
    ]
    isempty(cand) && return (Int8(1), nothing)
    yc = Float64[ys[j] for j in cand]
    r = Float64[yc[k] - dists[j].μ for (k, j) in enumerate(cand)]
    J = try
        cf = bv -> _kink_residuals(dm, info, θf, bv, const_cache, cache, yc, cand)
        cfg = ForwardDiff.JacobianConfig(
            cf, bf, ForwardDiff.Chunk(bf), _nl_tag(_TagLogfB(), bf)
        )
        ForwardDiff.jacobian(cf, bf, cfg, Val(false))
    catch err
        _is_numeric_error(err) ? (return (Int8(-1), nothing)) : rethrow(err)
    end
    all(isfinite, J) || return (Int8(-1), nothing)
    act = Int[]
    for k in eachindex(cand)
        n1 = sum(abs, view(J, k, :))
        n1 > 0 && abs(r[k]) <= _KINK_TOL * n1 + 4 * eps(abs(yc[k])) && push!(act, k)
    end
    isempty(act) && return (Int8(1), nothing)
    # maximal linearly independent subset (duplicated observations give equal rows)
    F = qr(Matrix(transpose(J[act, :])), ColumnNorm())
    d = abs.(diag(F.R))
    rank = count(>(1.0e-10 * d[1]), d)
    keep = sort!(act[F.p[1:rank]])
    return (Int8(1), _KinkSet(yc[keep], cand[keep], r[keep], J[keep, :]))
end

# Steps off and back onto the manifold of `ks`: `(F, u, p, t)` with F the factor of J Jᵀ, u
# a direction that moves every kink residual to c > 0 and keeps the edge rows (u = 0 on
# coordinates held on an edge), p the step back onto the manifold and t the step length
# along u. `nothing` when J Jᵀ is singular.
function _kink_steps(ks::_KinkSet)
    J = ks.J
    nk = length(ks.sel)
    F = lu(J * transpose(J); check = false)
    issuccess(F) || return nothing
    u = transpose(J) *
        (F \ Float64[k <= nk ? sum(abs, view(J, k, :)) : 0.0 for k in axes(J, 1)])
    p = transpose(J) * (F \ ks.c)
    # exactly 0 on held coordinates: a rounding step could leave the support
    if ks.ecoords !== nothing
        for m in ks.em
            u[ks.ecoords[1][m]] = 0.0
            p[ks.ecoords[1][m]] = 0.0
        end
    end
    return F, u, p, _KINK_TOL / (2 * maximum(abs, u))
end

# Derivatives at a mode pinned on the kinks `ks` (eltype-generic in θ and b, so an outer
# ForwardDiff pass differentiates them): `grad_logf` = d log f(b*(θ), θ)/dθ and `dbdθ` =
# db*/dθ. `nothing` when the system is singular or not finite; the caller then keeps the
# smooth formula.
function _kink_sensitivity(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet
    )
    steps = _kink_steps(ks)
    steps === nothing && return nothing
    _, u, p, t = steps
    s1 = _kink_branch_sensitivity(dm, info, θ, b .- p .+ t .* u, const_cache, cache, ks)
    s1 === nothing && return nothing
    s2 = _kink_branch_sensitivity(dm, info, θ, b .- p .+ (2t) .* u, const_cache, cache, ks)
    s2 === nothing && return nothing
    return (
        grad_logf = 2 .* s1.grad_logf .- s2.grad_logf, dbdθ = 2 .* s1.dbdθ .- s2.dbdθ,
        dtilt = 2 .* s1.dtilt .- s2.dtilt,
    )
end

# The same derivatives from the smooth branch of log f at a point `b` beside the kinks.
function _kink_branch_sensitivity(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet
    )
    nθ, nb, m = length(θ), length(b), size(ks.J, 1)
    T = promote_type(eltype(θ), eltype(b))
    g, Jc = _kink_first_order(dm, info, θ, b, const_cache, cache, ks)
    (all(isfinite, g) && all(isfinite, Jc)) || return nothing
    gθ, gb = g[1:nθ], g[(nθ + 1):end]
    Cθ, J = Jc[:, 1:nθ], Jc[:, (nθ + 1):end]
    W = zeros(T, nb, nb)
    C = zeros(T, nb, nθ)
    if m < nb || !isempty(ks.em)
        # free directions remain: second derivatives of the Lagrangian B + νᵀc
        Fν = lu(J * transpose(J); check = false)
        issuccess(Fν) || return nothing
        ν = Fν \ (-(J * gb))
        M = _kink_second_order(dm, info, θ, b, const_cache, cache, ks, ν)
        all(isfinite, M) || return nothing
        C = M[:, 1:nθ]
        Wm = M[:, (nθ + 1):end]
        W = (Wm .+ transpose(Wm)) ./ 2
    end
    return _kink_kkt(gθ, gb, Cθ, J, W, C, ks)
end

# x = (θ, b) and the maps back to θ and b.
function _kink_x(θ::ComponentArray, b)
    nθ, nb = length(θ), length(b)
    x = Vector{promote_type(eltype(θ), eltype(b))}(undef, nθ + nb)
    copyto!(x, 1, θ, 1, nθ)
    copyto!(x, nθ + 1, b, 1, nb)
    axs = getaxes(θ)
    return x, z -> ComponentArray(z[1:nθ], axs), z -> z[(nθ + 1):end]
end

# ∇ₓ log f and ∂c/∂x of the batch at x = (θ, b) for the constraints of `ks` (none: 0 rows).
function _kink_first_order(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet
    )
    x, θof, bof = _kink_x(θ, b)
    logf = z -> _laplace_logf_batch(dm, info, θof(z), bof(z), const_cache, cache)
    tag = _nl_tag(_TagOnePassX(), x)
    chunk = ForwardDiff.Chunk(x)
    g = ForwardDiff.gradient(
        logf, x, ForwardDiff.GradientConfig(logf, x, chunk, tag), Val(false)
    )
    _kink_isempty(ks) && return g, zeros(eltype(x), 0, length(x))
    cfun = z -> _kink_constraints(dm, info, θof(z), bof(z), const_cache, cache, ks)
    Jc = ForwardDiff.jacobian(
        cfun, x, ForwardDiff.JacobianConfig(cfun, x, chunk, tag), Val(false)
    )
    return g, Jc
end

# ∂ₓ ∇_b (log f + νᵀc) of the batch at x = (θ, b): n_b × (n_θ + n_b).
function _kink_second_order(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet, ν
    )
    x, θof, bof = _kink_x(θ, b)
    gbfun = z -> begin
        θz, bz = θof(z), bof(z)
        lag = bw -> _laplace_logf_batch(dm, info, θz, bw, const_cache, cache) +
            _kink_lagrange_term(dm, info, θz, bw, const_cache, cache, ks, ν)
        cfg = ForwardDiff.GradientConfig(
            lag, bz, ForwardDiff.Chunk(bz), _nl_tag(_TagOnePassFb(), bz, θz)
        )
        ForwardDiff.gradient(lag, bz, cfg, Val(false))
    end
    tag = _nl_tag(_TagOnePassX(), x)
    return ForwardDiff.jacobian(
        gbfun, x, ForwardDiff.JacobianConfig(gbfun, x, ForwardDiff.Chunk(x), tag), Val(false)
    )
end

# νᵀc_A(θ, b); zero without constraints.
function _kink_lagrange_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet, ν
    )
    _kink_isempty(ks) && return zero(promote_type(eltype(θ), eltype(b), eltype(ν)))
    return dot(ν, _kink_constraints(dm, info, θ, b, const_cache, cache, ks))
end

# d log f/dθ, db*/dθ and the θ-derivative of the slope on the held coordinates of `ks` from
# the KKT system of the branch quantities.
function _kink_kkt(gθ, gb, Cθ, J, W, C, ks::_KinkSet)
    nb, m, ne = length(gb), size(J, 1), length(ks.em)
    T = promote_type(eltype(W), eltype(J))
    # m == n_b without edge rows: W and C only enter dν/dθ, so zeros give db*/dθ = -J⁻¹ C_θ
    FK = lu([W transpose(J); J zeros(T, m, m)]; check = false)
    issuccess(FK) || return nothing
    sol = -(FK \ [C; Cθ])
    dbdθ = sol[1:nb, :]
    all(isfinite, dbdθ) || return nothing
    # d/dθ of the held-coordinate slope g_j + (Jᵀν)_j = -row λ (`_kink_edge_tilt`)
    sg = ks.ecoords === nothing ? Int[] : ks.ecoords[2][ks.em]
    dtilt = -_edge_row.(sg) .* sol[(nb + m - ne + 1):(nb + m), :]
    return (grad_logf = gθ .+ transpose(dbdθ) * gb, dbdθ = dbdθ, dtilt = dtilt)
end

# `_laplace_lift_bstar` for a mode on the kinks `ks`: the value of b* with the partials
# db*/dθ·dθ. `nothing`: no lift available.
function _kink_lift_bstar(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray{<:ForwardDiff.Dual}, bv,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet
    )
    s = _kink_sensitivity(dm, info, _laplace_floatize(θ), bv, const_cache, cache, ks)
    s === nothing && return nothing
    dθ = [x - ForwardDiff.value(x) for x in θ]
    return bv .+ s.dbdθ * dθ
end

# Stationarity residual of a mode `b` on the kinks `ks` (Float64 θ), for the post-fit EBE
# check: at the kinks ∇_b log f ≠ 0 by construction, and the mode is stationary when
# g₊ + Jᵀν = 0 with 0 ≤ ν ≤ ω, where g₊ (g₋) is the gradient of the branch with every active
# residual positive (negative) and Jᵀω = g₋ - g₊ (ω_k = 2 v_k / s_k). Returns
# ‖g₊ + Jᵀ clamp(ν*, 0, ω)‖∞ with ν* the least-squares multipliers: zero exactly at a
# stationary mode, at least the gradient component along the kink manifold otherwise. The
# rows of coordinates held on a support edge take a multiplier ≥ 0 (outward slope), those of
# a Laplace random-effect kink any multiplier. `nothing` when it cannot be evaluated.
function _kink_stationarity_norm(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache, ks::_KinkSet
    )
    J = ks.J
    steps = _kink_steps(ks)
    steps === nothing && return nothing
    F, u, p, t = steps
    bf = Float64[_laplace_value(x) for x in b]
    f = _LaplaceLogfBatch(dm, info, _laplace_floatize(θ), const_cache, cache, nothing)
    cfg = _logfb_grad_cfg(f, bf)
    grad(x) = ForwardDiff.gradient(f, x, cfg, Val(false))
    # branch gradient on the manifold, extrapolated from two points on one side
    side(s) = 2 .* grad(bf .- p .+ (s * t) .* u) .- grad(bf .- p .+ (2s * t) .* u)
    gp = side(1)
    gm = side(-1)
    (all(isfinite, gp) && all(isfinite, gm)) || return nothing
    ν = -(F \ (J * gp))
    ω = F \ (J * (gm .- gp))
    νc = clamp.(ν, 0.0, max.(ω, 0.0))
    nk = length(ks.sel)
    for (r, m) in enumerate(ks.em)
        νc[nk + r] = ks.ecoords[2][m] == 0 ? ν[nk + r] : max(ν[nk + r], 0.0)
    end
    return maximum(abs, gp .+ transpose(J) * νc)
end

# Per-batch memo (in the EBE cache) of whether a batch has a nonsmooth outcome, so batches
# of smooth models are inspected once. Set up before the batch loop; a missing or stale
# memo only means the batch is inspected again.
function _kink_memo!(ebe::_LaplaceCache, batch_infos::Vector{REBatchInfo})
    s = ebe.nonsmooth
    s !== nothing && s[1] === batch_infos && return nothing
    ebe.nonsmooth = (batch_infos, fill(Int8(-1), length(batch_infos)))
    return nothing
end

# Active kinks of batch `bi` at (θ, b) (a `_KinkSet` or `nothing`), through the memo.
function _kink_detect!(
        ebe::_LaplaceCache, bi::Int, dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache
    )
    s = ebe.nonsmooth
    memo = (s !== nothing && bi <= length(s[1]) && s[1][bi] === info) ?
        s[2]::Vector{Int8} : nothing
    memo !== nothing && memo[bi] == 0 && return nothing
    code, ks = _kink_active_set(dm, info, θ, b, const_cache, cache)
    memo !== nothing && (memo[bi] = code)
    return ks
end

# Kinks of random-effect distributions (#595, #607). The log density of
# `Distributions.Laplace(μ, s)` has a slope drop of 2/s at μ; truncations, mixtures and affine
# maps of it have kinks of the same kind. The Laplace and FOCEI value splits the integral at
# the kink of a `Distributions.Laplace` (`_re_kink_splits`, laplace_edge.jl), and GHQuadrature
# splits its rule (`_ghq_kink_measure`). Mixtures are integrated by component
# (`_kink_mixture`). Fits report modes held at a split kink with a note, and a
# mode at or near a kink that is not split with a warning.
const _RE_KINK_TOL = 1.0e-6
# RE constructors without a kink, besides `_EDGE_FREE_RE_TYPES`. Any other name can return a
# `Distributions.Laplace`, e.g. `ifelse` or a helper function; the distributions decide then.
const _KINK_FREE_RE_TYPES = (
    :Beta, :Chisq, :Dirichlet, :Exponential, :Gamma, :InverseGamma, :InverseGaussian,
    :LogitNormal, :MvLogitNormal, :Rayleigh, :Uniform, :Weibull,
)
function _re_kink_possible(dm::DataModel)
    types = values(get_re_types(get_random(get_model(dm))))
    return any(s -> !(s in _EDGE_FREE_RE_TYPES || s in _KINK_FREE_RE_TYPES), types)
end

# Kinks of the log density of a univariate distribution (Float64 parameters) inside its
# support: (location, slope drop) pairs.
_re_kinks(::Any) = ()
_re_kinks(d::Distributions.Laplace) =
    ((Float64(Distributions.location(d)), 2 / Float64(Distributions.scale(d))),)
_re_kinks(d::Truncated) = filter(k -> _kink_inside(k[1], _edge_support(d)...), _re_kinks(d.untruncated))
_re_kinks(d::Distributions.AffineDistribution) =
    map(k -> (Float64(d.μ + d.σ * k[1]), k[2] / abs(Float64(d.σ))), _re_kinks(d.ρ))
# the slope of the mixture density drops by that of the component, w_k p_k(μ) times its own
function _re_kinks(d::MixtureModel)
    out = Tuple{Float64, Float64}[]
    for (w, c) in zip(probs(d), components(d)), (μ, r) in _re_kinks(c)
        w > 0 && push!(out, (μ, r * exp(log(w) + logpdf(c, μ) - logpdf(d, μ))))
    end
    return [(μ, sum(k[2] for k in out if k[1] == μ)) for μ in unique(first.(out))]
end

# The value splits the integral at the kink of this distribution (`_split_kink`).
_re_kink_splits(d) = d isa Union{Distributions.Laplace, Truncated{<:Distributions.Laplace}}

_at_re_kink(b, μ) = abs(Float64(_laplace_value(b)) - μ) <= _RE_KINK_TOL * max(1.0, abs(μ))

# Univariate marginals of a random-effect distribution, for its kinks per coordinate.
_kink_marginals(d::Distributions.UnivariateDistribution) = (d,)
_kink_marginals(d::Distributions.Product) = d.v
_kink_marginals(d::Distributions.ProductDistribution{1, 0}) = d.dists
_kink_marginals(d) = something(_re_marginals(d), ())

# Kinks of the random-effect density of a batch at θ: coordinate `j` of b, location `μ`,
# slope `drop` and whether the Laplace value splits there.
function _re_batch_kinks(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache)
    out = @NamedTuple{j::Int, μ::Float64, drop::Float64, split::Bool}[]
    get_n_b(info) == 0 && return out
    tctx = _safe_theta_ctx(dm, info, _laplace_floatize(θ), cache)
    tctx === nothing && return out
    for (ri, re) in enumerate(get_re_names(get_laplace_cache(get_re_group_info(dm))))
        rinfo = get_re_info(info)[ri]
        map = get_re_map(rinfo)
        for (li, level_id) in enumerate(get_levels(map))
            idx = map.level_to_index[level_id]
            idx == 0 && continue
            d = getproperty(tctx.dists[ri][li], re)
            for (j, m) in zip(get_ranges(rinfo)[idx], _kink_marginals(d)), (μ, drop) in _re_kinks(m)
                push!(out, (; j, μ, drop, split = get_is_scalar(rinfo) && _re_kink_splits(m)))
            end
        end
    end
    return out
end

# The mode b of the batch is held at a kink of the random-effect density.
_re_kink_held(dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, cache::_LLCache) =
    length(b) == get_n_b(info) && any(k -> _at_re_kink(b[k.j], k.μ), _re_batch_kinks(dm, info, θ, cache))

# A kink that is not split counts as near the mode when ignoring it changes the Laplace value
# of the batch by more than this (nats).
const _RE_KINK_NEAR = 0.01

# That change for a mode z posterior SD from a kink with slope drop δ (per SD): the part of
# the Gaussian expansion beyond the kink that the steeper branch does not have,
# ∫_z^∞ φ(t) (1 - exp(-δ (t - z))) dt. Measured against quadrature split at the kink, it also
# bounds the error the kink causes in the unsplit GHQ rules, which falls only like 1/level.
_re_kink_excess(z, δ) = erfc(z / sqrt(2)) / 2 - exp(δ * z + _edge_logint(z, Inf, -δ))

# The mode b of the batch lies at or near a kink that the Laplace value, or with `ghq` the
# quadrature rule, does not split or not accurately enough.
function _re_kink_unsplit(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache; ghq::Bool
    )
    length(b) == get_n_b(info) || return false
    θf = _laplace_floatize(θ)
    ks = _re_batch_kinks(dm, info, θf, cache)
    isempty(ks) && return false
    mix = _kink_mixture(dm, info, θf, const_cache, cache)
    if mix !== nothing
        bad = _kink_foreach_part(dm, info, θf, const_cache, cache, b, mix) do dmc, ebe, cc
            bc = ebe.bstar_cache.b_star[1]
            _kink_leaves(mix) ? !_nest_mix_covered(dm, dmc, info, θf, bc, cc, cache, mix; ghq = ghq) :
                _re_kink_unsplit(dmc, info, θf, bc, cc, cache; ghq = ghq)
        end
        any(bad) || return false
        _kink_leaves(mix) || return true
    end
    if ghq
        m = build_re_measure_from_batch(info, θf, const_cache, dm, cache)
        unbounded = m isa CompositeRE && m.unbounded
        mk = _ghq_kink_measure(dm, info, θf, const_cache, cache, b; unbounded = unbounded)
        mk === nothing || _kink_rule_error(mk, dm, info, θf, const_cache, cache) <= _KINK_RULE_TOL || return true
        # next to a density that is positive on its support edge, such as Gamma(1, θ), the split
        # rule can still be off by 0.1 or more
        (mk === nothing || _kink_edge_partner(mk, dm, info, θf, b, cache)) || filter!(k -> !k.split, ks)
    else
        _kink_sum_error(dm, info, θf, b, const_cache, cache) > _RE_KINK_NEAR && return true
        filter!(k -> !k.split, ks)
    end
    isempty(ks) && return false
    any(k -> _at_re_kink(b[k.j], k.μ), ks) && return true
    bf = Float64[_laplace_value(x) for x in b]
    H = _laplace_hessian_b(dm, info, θf, bf, const_cache, cache, nothing, 1)
    all(isfinite, H) || return false
    C = cholesky(Symmetric(-H); check = false)
    issuccess(C) || return false
    Σ = inv(C)
    return any(ks) do k
        σ = sqrt(Σ[k.j, k.j])
        _re_kink_excess(abs(bf[k.j] - k.μ) / σ, k.drop * σ) > _RE_KINK_NEAR
    end
end

# Error estimate for the sum of one-dimensional terms that `_edge_corr_chol` takes for three or
# more contributing coordinates: the sum over their pairs of |exact two-dimensional term - sum of
# the two one-dimensional ones|. Zero for uncorrelated coordinates and for one or two.
function _kink_sum_error(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b,
        const_cache::REConstantsCache, cache::_LLCache
    )
    coords = _edge_coords(dm, info, θ, b, cache)
    (coords === nothing || length(unique(coords[1])) < 3) && return 0.0
    e = _edge_values(dm, info, θ, cache, coords)
    bs = _edge_snap(Float64[_laplace_value(x) for x in b], coords, e)
    H = _laplace_hessian_b(dm, info, θ, bs, const_cache, cache, nothing, 1)
    _nest_coords(dm, info, θ, bs, H, const_cache, cache) === nothing || return 0.0   # no sum is taken
    _edge_full_rank(H) || return 0.0   # -Inf, reported by `_edge_warn_singular`
    C = cholesky(Symmetric(-H))
    g = _logfb_gradient(_LaplaceLogfBatch(dm, info, θ, const_cache, cache), bs)
    function term(js...)
        s = findall(in(js), coords[1])
        return _edge_corr_chol(g, C, bs, e[s], map(v -> v[s], coords), Float64)
    end
    js = unique(coords[1])
    t = Dict(j => term(j) for j in js)
    filter!(j -> t[j] != 0, js)   # exactly 0 beyond 8.3 SD
    length(js) < 3 && return 0.0
    return sum(abs(term(i, k) - t[i] - t[k]) for (n, i) in enumerate(js) for k in js[(n + 1):end])
end

# Error estimate for the conditional and the sequential rule, whose nodes only approximate the
# expansion: the difference between levels 2 and 3. Zero for the other rules.
const _KINK_RULE_TOL = 0.05
function _kink_rule_error(mk, dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache, cache)
    p = first(mk.pieces)
    (p isa _KinkTransportRE ? p.piece : p) isa Union{KinkCondRE, KinkSeqRE} || return 0.0
    v(l) = _ghq_measure_ll(dm, info, θ, mk, get_sparse_grid(get_n_b(info), l), const_cache, cache, false)
    d = abs(v(3) - v(2))
    return isnan(d) ? Inf : d
end

function _kink_edge_partner(mk, dm, info, θ, b, cache)
    first(mk.pieces) isa _KinkTransportRE || return false
    js, sg, _ = _edge_coords(dm, info, θ, b, cache)
    kinked = js[sg .== 0]
    return any(m -> abs(sg[m]) == 1 && !(js[m] in kinked), eachindex(js))
end

# Numbers of batches (held, unsplit): with the mode at a kink that is split, and with the mode
# at or near a kink that is not; (0, 0) without such a random effect.
function _re_kink_count(
        dm::DataModel, infos, θ::ComponentArray, bstars, const_cache::REConstantsCache, cache;
        ghq::Bool
    )
    c = cache isa AbstractVector ? cache[1] : cache
    held, unsplit = 0, 0
    c.re_kink || return (held, unsplit)
    for (info, b) in zip(infos, bstars)
        (b === nothing || iszero(_batch_weight(dm, get_inds(info)))) && continue
        if _rare(_re_kink_unsplit)(dm, info, θ, b, const_cache, c; ghq = ghq)::Bool
            unsplit += 1
        elseif _re_kink_held(dm, info, θ, b, c)
            held += 1
        end
    end
    return (held, unsplit)
end

_re_kink_batches(n) = "$(n) batch$(n == 1 ? "" : "es")"

# Warning for batches with a mode at or near a kink that is not split; returns whether it warned.
function _warn_re_kink(label::AbstractString, n::Integer; ghq::Bool, fit::Bool = false)
    n > 0 || return false
    what = ghq ? "quadrature rule" : "Laplace approximation"
    mix = "a mixture distribution with several levels in a batch without a nested structure, e.g. with crossed random effects"
    why = ghq ? "a mode at which the rest of the log joint density is not concave" : mix
    edge = ", or it is split but not accurate enough ($(
        ghq ? "many coupled coordinates without a nested structure, e.g. crossed random effects, or next to a random effect whose density is positive on the edge of its support; a higher level reduces the error" :
            "three or more correlated random-effect coordinates near a kink or a support edge without a nested structure, e.g. crossed random effects, for which one-dimensional terms are added up; GHQuadrature takes their correlation into account"
    ))"
    @warn "$(label): the empirical Bayes modes of $(_re_kink_batches(n)) lie at or near the location of a `Distributions.Laplace` random-effect distribution or component, where the log density has a kink, and the $(what) is not split there ($(why))$(edge). A mode-centered $(what) that is not split does not hold at a kink: its value can exceed the marginal likelihood by an amount that grows without bound as the Laplace scale goes to 0. SAEM, MCEM and MCMC do not use this approximation.$(fit ? " The fit is marked as not converged." : "")"
    return true
end

# Note for fits with modes at a kink where the integral (or rule) was split.
function _note_re_kink(label::AbstractString, n::Integer, what::AbstractString)
    n > 0 || return nothing
    @info "$(label): the empirical Bayes modes of $(_re_kink_batches(n)) lie at the location of a `Distributions.Laplace` random-effect distribution, where its log density has a kink. The $(what) is split there into one piece per side."
    return nothing
end

# Post-fit report of both; returns whether the fit has to be marked not converged.
function _re_kink_postfit(
        label::AbstractString, dm::DataModel, infos, θ::ComponentArray, bstars, const_cache, cache;
        ghq::Bool
    )
    held, unsplit = _re_kink_count(dm, infos, θ, bstars, const_cache, cache; ghq = ghq)
    _note_re_kink(label, held, ghq ? "quadrature rule" : "Laplace approximation")
    return _warn_re_kink(label, unsplit; ghq = ghq, fit = true) |
        _warn_mix_unsplit(label, dm, infos, θ, bstars, const_cache, cache; ghq = ghq, fit = true)
end

# The gradient g of log f at a stored mode b without the coordinates held at a kink by slopes
# of opposite sign on its two sides, for the post-fit EBE check.
function _re_kink_project(g, dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, cache::_LLCache)
    cache.re_kink || return g
    ks = filter(k -> _at_re_kink(b[k.j], k.μ), _re_batch_kinks(dm, info, θ, cache))
    isempty(ks) && return g
    gp = copy(g)
    for k in ks
        abs(gp[k.j]) <= k.drop * (1 + 1.0e-6) && (gp[k.j] = 0)
    end
    return gp
end

# The split rule of `_ghq_kink_measure` for a batch that also has other random effects with
# bounded support (LogNormal, Gamma, ...): the kinks are split in the reference space of the
# transport (`AdaptiveTransportRE`), which leaves the Laplace coordinates unchanged. `nothing`:
# no kink to split, no mode found or -H not definite there.
function _ghq_kink_transport(
        dm::DataModel, info::REBatchInfo, θu_re::ComponentArray,
        const_cache::REConstantsCache, ll_cache::_LLCache, b_star
    )
    θf = _laplace_floatize(θu_re)
    tctx = _safe_theta_ctx(dm, info, θf, ll_cache)
    tctx === nothing && return nothing
    kinks = _edge_kinks(dm, info, tctx)
    kinks === nothing && return nothing
    iskink = map(!isnan, kinks[1])
    function integrand(θ)
        θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
        ds = Dict{Int, Any}()
        _edge_foreach_coord(dm, info, _batch_re_dists(dm, info, θ_re, ll_cache)) do j, _, d
            (iskink[j] && d isa Truncated) && (ds[j] = d)
            return nothing
        end
        base = _kink_transport_base(build_re_measure_from_batch(info, θ, const_cache, dm, ll_cache), ds)
        return base, _TransportLogf(base, dm, info, θ_re, const_cache, ll_cache)
    end
    base0, F0 = integrand(θf)
    nb = get_n_b(info)
    lo, hi = fill(-Inf, nb), fill(Inf, nb)
    bounds = _edge_bounds(dm, info, tctx; pin = true)
    if bounds !== nothing
        lo[iskink] .= bounds[1][iskink]
        hi[iskink] .= bounds[2][iskink]
    end
    # started from the mode b_star and, as in `build_adaptive_transport_measure`, from the prior
    # center: the preimage of a mode on a support edge lies on a flat region
    b = Float64[_laplace_value(x) for x in b_star]
    best = nothing
    for u0 in (_transport_inverse(base0, b), zeros(nb))
        u0 === nothing && continue
        u0[iskink] .= b[iskink]
        isfinite(F0(u0)) || continue
        r = _edge_pin(F0, u0, nothing, lo, hi, 1.0e-6; kinks = kinks)
        r === nothing || (best !== nothing && best.logf >= r.logf) || (best = r)
    end
    best === nothing && return nothing
    found = _edge_coords(dm, info, θf, best.b, ll_cache)
    found === nothing && return nothing   # e.g. a mixture with several levels
    js, sg, act = found
    own = findall(j -> iskink[j], js)
    coords = (js[own], sg[own], act[own])
    ef = _edge_values(dm, info, θf, ll_cache, coords)
    u = Vector{Float64}(_edge_snap(best.b, coords, ef))
    dual = eltype(θu_re) <: ForwardDiff.Dual
    base, F = dual ? integrand(θu_re) : (base0, F0)
    e = dual ? _edge_values(dm, info, θu_re, ll_cache, coords) : ef
    pieces = _ghq_kink_rule(F, u, _logfb_hessian(F0, u), coords, ef, e, _TransportPriorLogf(base))
    return pieces === nothing ? nothing : _KinkSplitREs([_KinkTransportRE(p, base) for p in pieces])
end

# Laplace coordinates `kj` to condition on so that the others are conditionally independent,
# from the zero pattern of the Hessian H: those coupled to most others first.
function _kink_separator(H::AbstractMatrix, kj::Vector{Int})
    rest = copy(kj)
    while true
        deg = [count(i -> i != j && !iszero(H[i, j]), rest) for j in rest]
        all(iszero, deg) && return setdiff(kj, rest)
        deleteat!(rest, argmax(deg))
    end
    return
end

# The split rule of a batch: one coordinate with a kink is split into its two sides. With more
# coordinates with a kink, a support edge or a mixture distribution (`leaves`, see
# `_ghq_kink_cond`) the nodes follow the nested integral of the expansion; without such a
# structure (e.g. crossed random effects) the conditional rule, then the sequential rule.
function _ghq_kink_rule(F, b, H0, coords, ef, e, prior; leaves = _ -> ())
    J = union(coords[1], Int[l[1] for l in leaves(ef)])
    if length(J) > 1 || !isempty(leaves(ef))
        for rule in (_ghq_kink_nest, _ghq_kink_cond, _ghq_kink_seq)
            pieces = rule(F, b, H0, coords, ef, e, prior; leaves = leaves)
            pieces === nothing || return pieces
        end
        isempty(leaves(ef)) || return nothing
    end
    return _ghq_kink_pieces(F, b, H0, coords, ef, e, prior)
end

# The rule along the nested integral of the expansion ([`KinkNestRE`](@ref)), or `nothing`.
function _ghq_kink_nest(F, b::Vector{Float64}, H0::AbstractMatrix, coords, ef, e, prior; leaves = _ -> ())
    st = _nest_structure(H0, union(coords[1], Int[l[1] for l in leaves(ef)]))
    st === nothing && return nothing
    xHg = _ghq_kink_center(F, b, H0, coords, ef, e)
    xHg === nothing && return nothing
    x, H, g = xHg
    r = _nest_problem(zero(eltype(x)), g, H, x, e, coords, st, leaves(e))
    r === nothing && return nothing
    p, o = r
    isfinite(_nest_integral(p.prim === nothing ? p : p.prim, st.nodes)) || return nothing
    T = eltype(p.h)
    R, N = st.R, setdiff(eachindex(b), st.R)
    js = union(coords[1], Int[l[1] for l in leaves(ef)])
    sup = _kink_coord_support(js, coords, ef, leaves(ef))
    support = NTuple{2, Float64}[(k = findfirst(==(j), js); k === nothing ? (-Inf, Inf) : sup[k]) for j in R]
    xN, B, U, ldU = T[], zeros(T, 0, length(R)), zeros(T, 0, 0), zero(T)
    if !isempty(N)
        C = cholesky(Symmetric(Matrix{T}(-H[N, N])); check = false)
        issuccess(C) || return nothing
        B = C \ Matrix{T}(H[N, R])
        xN = Vector{T}(x[N] + C \ Vector{T}(g[N]) + B * (o - x[R]))
        U = Matrix{T}(inv(C.U))
        ldU = -logdet(C) / 2
    end
    return [
        KinkNestRE(
            p, st.nodes, R, N, o, support, xN, B, U, ldU, prior,
            Dict{Tuple{Int, Vector{Float64}}, Any}(), Dict{Tuple{Int, Vector{Float64}}, NTuple{2, T}}()
        ),
    ]
end

# Coordinates with a kink, a support edge or a mixture distribution (`mixed`): the pieces of
# their log density around an origin, and slope and Hessian (gs, Hs) of the expansion (x, H, g)
# without these densities.
function _kink_coord_pieces(x, H, g, e, coords, lv, ::Type{T}) where {T}
    js, sg, _ = coords
    gs, Hs = T.(g), T.(H)   # copies
    kj = Int[]
    pcs, o = Vector{_NestPiece{T}}[], T[]
    for j in unique(js)
        p, oj = _nest_kink_pieces(j, x, coords, e, T)
        push!(kj, j)
        push!(pcs, p)
        push!(o, oj)
        m = findfirst(m -> js[m] == j && sg[m] == 2, eachindex(js))
        m === nothing || (gs[j] += _laplace_value(x[j] - oj) >= 0 ? e[m] : -e[m])
    end
    for (j, d, s) in lv
        oj = convert(T, _nest_origin(d))
        p = _nest_mix_pieces(d, oj, T)
        p === nothing && return nothing
        push!(kj, j)
        push!(pcs, p)
        push!(o, oj)
        gs[j] += (x[j] - s.μ) / s.σ^2
        Hs[j, j] += inv(s.σ^2)
    end
    return (; kj, pcs, o, gs, Hs)
end

# Range of each coordinate of `kj` (`_kink_coord_pieces`), inside its support edges.
function _kink_coord_support(kj, coords, ef, lv)
    js, sg, _ = coords
    return map(kj) do j
        k = findfirst(l -> l[1] == j, lv)
        l, u = k === nothing ? (-Inf, Inf) : _edge_support(lv[k][2])
        for m in eachindex(js)
            js[m] == j && sg[m] == -1 && (l = ef[m])
            js[m] == j && sg[m] == 1 && (u = ef[m])
        end
        (isfinite(l) ? _edge_inside(l, -1) : l, isfinite(u) ? _edge_inside(u, 1) : u)
    end
end

# The conditional rule (arguments as `_ghq_kink_pieces`): only a set of coordinates with at most
# `_GHQ_MAX_KINKS` kinks that separates the others is split jointly ([`KinkCondRE`](@ref)). H0 can be singular, as
# for a Laplace site effect next to Laplace individual effects. `leaves(e)`: coordinates with a
# mixture distribution (`_nest_mix_leaves`) at the θ of e, for which F has a Normal distribution.
# `nothing`: the set has more kinks or contains a mixture, or the others have no curvature.
function _ghq_kink_cond(F, b::Vector{Float64}, H0::AbstractMatrix, coords, ef, e, prior; leaves = _ -> ())
    js, sg, act = coords
    all(isfinite, H0) || return nothing
    at(j, s) = findfirst(m -> js[m] == j && sg[m] == s, eachindex(js))
    mixed = Int[l[1] for l in leaves(ef)]
    # a coordinate with a support edge only separates rather than one with a kink
    kj = vcat(sort(unique(js); by = j -> at(j, 0) !== nothing), mixed)
    sep = _kink_separator(H0, kj)
    (count(j -> at(j, 0) !== nothing, sep) > _GHQ_MAX_KINKS || any(in(mixed), sep)) && return nothing
    L = setdiff(kj, sep)
    C = setdiff(eachindex(b), L)
    all(j -> H0[j, j] <= 0, L) || return nothing
    xHg = _ghq_kink_center(F, b, H0, coords, ef, e)
    xHg === nothing && return nothing
    support = _kink_coord_support(L, coords, ef, leaves(ef))
    function marginal(x, H, g, e)
        T = promote_type(eltype(x), eltype(H), eltype(g), eltype(e))
        k = _kink_coord_pieces(x, H, g, e, coords, leaves(e), T)
        k === nothing && return nothing
        (; gs, Hs) = k
        iL = Int[findfirst(==(j), k.kj) for j in L]
        μ = k.o[iL]
        pcs = map(zip(iL, L)) do (i, j)
            # an untruncated Laplace distribution has its own map
            at(j, 0) !== nothing && at(j, -1) === nothing && at(j, 1) === nothing ? _NestPiece{T}[] : k.pcs[i]
        end
        r = T[
            at(j, 2) !== nothing ? e[at(j, 2)] : isempty(p) ? zero(T) : maximum(q -> abs(gs[j] + q[3]), p)
                for (j, p) in zip(L, pcs)
        ]
        κ = μ .- x[L]
        # an individual without data has no curvature: the Laplace density alone bounds it
        s = T[inv(sqrt(max(-Hs[j, j], 1.0e-12 * r[i]^2))) for (i, j) in enumerate(L)]
        return _KinkMarginal{T}(
            C, L, x[C], gs[C] .+ Hs[C, L] * κ, -Hs[C, C], -Hs[L, C],
            gs[L] .+ diag(Hs)[L] .* κ, μ, r, s,
            T[at(j, 0) === nothing ? x[j] : e[at(j, 0)] for j in C],
            T[at(j, 2) === nothing ? 0 : e[at(j, 2)] for j in C], pcs, support
        )
    end
    m = marginal(xHg..., e)
    (m === nothing || !all(s -> isfinite(_laplace_value(s)), m.s)) && return nothing
    T = eltype(m.xC)
    ldS = sum(log, m.s; init = zero(T))
    if isempty(C)
        pieces = [KinkSplitRE(T[], zeros(T, 0, 0), Int[], 0, T[], T[], T[], NTuple{2, Float64}[], zero(T), nothing, 0)]
    else
        vals(v) = map(x -> Float64(_scalar_value(x)), v)
        m0 = marginal(b, H0, vals(xHg[3]), ef)
        lo, hi, at_kink = fill(-Inf, length(C)), fill(Inf, length(C)), fill(NaN, length(C))
        own = findall(in(C), js)
        for k in own
            c = findfirst(==(js[k]), C)
            sg[k] == 0 && (at_kink[c] = _kink_up(ef[k]))
            sg[k] == -1 && (lo[c] = _edge_inside(ef[k], -1))
            sg[k] == 1 && (hi[c] = _edge_inside(ef[k], 1))
        end
        c = _edge_pin(m0, b[C], nothing, lo, hi, 1.0e-6; kinks = (at_kink, 2 .* m0.rC))
        c === nothing && return nothing
        hold(k, i) = sg[k] == 2 ? false : c.b[i] == (sg[k] == 0 ? at_kink : sg[k] == -1 ? lo : hi)[i]
        pos = Int[findfirst(==(js[k]), C) for k in own]
        pieces = _ghq_kink_pieces(
            m, c.b, _logfb_hessian(m0, c.b), (pos, sg[own], Bool[hold(k, i) for (k, i) in zip(own, pos)]),
            ef[own], e[own], nothing; centered = true
        )
        pieces === nothing && return nothing
    end
    return [KinkCondRE(p, m, ldS + p.log_det_S, prior, length(b)) for p in pieces]
end

# Order of the coordinates for the sequential rule: the one coupled to most of the remaining
# ones first, e.g. a site effect, so that the last ones are independent given the others.
function _kink_order(H::AbstractMatrix)
    rest, out = collect(axes(H, 1)), Int[]
    while true
        deg = [count(i -> i != j && !iszero(H[i, j]), rest) for j in rest]
        all(iszero, deg) && return append!(out, rest)
        push!(out, popat!(rest, argmax(deg)))
    end
    return
end

# The sequential rule ([`KinkSeqRE`](@ref), arguments as `_ghq_kink_cond`) for batches without a
# small separating set, e.g. crossed random effects: one piece for any number of kinks.
function _ghq_kink_seq(F, b::Vector{Float64}, H0::AbstractMatrix, coords, ef, e, prior; leaves = _ -> ())
    all(isfinite, H0) || return nothing
    xHg = _ghq_kink_center(F, b, H0, coords, ef, e)
    xHg === nothing && return nothing
    x, H, g = xHg
    T = promote_type(eltype(x), eltype(H), eltype(g), eltype(e))
    k = _kink_coord_pieces(x, H, g, e, coords, leaves(e), T)
    k === nothing && return nothing
    order = _kink_order(H0)
    n = length(order)
    own = [findfirst(==(j), k.kj) for j in order]
    o = T[i === nothing ? x[j] : k.o[i] for (i, j) in zip(own, order)]
    pcs = [i === nothing ? _NestPiece{T}[] : k.pcs[i] for i in own]
    sup = _kink_coord_support(k.kj, coords, ef, leaves(ef))
    support = NTuple{2, Float64}[i === nothing ? (-Inf, Inf) : sup[i] for i in own]
    Q = -k.Hs[order, order]
    h = k.gs[order] + Q * (x[order] - o)
    sites = _kink_sites(h, Q, pcs)
    sites === nothing && return nothing
    P, G, B = zeros(T, n), zeros(T, n), zeros(T, n, n)
    for i in 1:n   # the later coordinates are integrated out with their Gaussian sites
        l = (i + 1):n
        C = cholesky(Symmetric(Q[l, l] + Diagonal(sites.τ[l])); check = false)
        issuccess(C) || return nothing
        W = C \ Q[l, i]
        P[i] = Q[i, i] - dot(Q[i, l], W)
        G[i] = h[i] - dot(W, h[l] + sites.ν[l])
        for a in 1:(i - 1)
            B[i, a] = Q[i, a] - dot(W, Q[l, a])
        end
        (isempty(pcs[i]) && !(_laplace_value(P[i]) > 0)) && return nothing
    end
    return [KinkSeqRE(order, o, pcs, support, P, G, B, prior)]
end

# Mixtures with a `Distributions.Laplace` component, truncations and affine maps of them (#607).
# The marginal likelihood of a batch is the sum over the mixture components c of
# w_c ∫ p(y | b) p_c(b) db, and each p_c is a Laplace, truncated Laplace or smooth density.
# Every term is computed like a batch with that random-effect distribution, with its own mode,
# so a kink is split and the modes of the mixture density do not share one expansion.

# (log weight, distribution) of the components of a univariate distribution. A component of weight
# 0 stays, with this weight: the derivative in the weight needs its term (`_kink_lse`).
const _KINK_NO_WEIGHT = 1.0e-300
_kink_weighs(lw) = _laplace_value(lw) > log(_KINK_NO_WEIGHT) / 2
_kink_parts(d) = Any[(0.0, d)]
_kink_parts(d::MixtureModel) = Any[
    (log(_laplace_value(w) > 0 ? w : w + _KINK_NO_WEIGHT) + lw, c)
        for (w, m) in zip(probs(d), components(d)) for (lw, c) in _kink_parts(m)
]
# log Σ w_k exp(v_k), where a component of weight 0 adds only the derivative in its weight.
function _kink_lse(lw, v)
    on = map(_kink_weighs, lw)
    V = _edge_lse(lw[on] .+ v[on])
    for k in eachindex(v)
        (on[k] || !isfinite(v[k])) && continue
        e = exp(lw[k] + v[k] - V)
        isfinite(e) && (V += e - _laplace_value(e))
    end
    return V
end
_kink_parts(d::Distributions.AffineDistribution) =
    Any[(lw, _kink_affine(c, d.μ, d.σ)) for (lw, c) in _kink_parts(d.ρ)]
function _kink_parts(d::Truncated)
    lo, hi = something(d.lower, -Inf), something(d.upper, Inf)
    # a component outside the bounds has no mass there, and `truncated` throws for it
    ps = filter(p -> maximum(p[2]) >= lo && minimum(p[2]) <= hi, _kink_parts(d.untruncated))
    cs = map(p -> truncated(p[2], d.lower, d.upper), ps)
    length(ps) == 1 && return Any[(0.0, only(cs))]
    # mass between the bounds under each component, which is normalized on its own bounds (#629)
    lw = map((p, c) -> p[1] + _trunc_logmass(c) - _trunc_logmass(p[2]), ps, cs)
    return Any[(l - _edge_lse(lw), c) for (l, c) in zip(lw, cs) if _laplace_value(l) > -Inf]
end
function _trunc_logmass(d::Truncated)
    lo, hi = _trunc_inert(d)
    return lo && hi ? 0.0 : lo ? logcdf(d.untruncated, d.upper) : hi ? logccdf(d.untruncated, d.lower) : d.logtp
end
_trunc_logmass(::Any) = 0.0

_kink_affine(d, μ, σ) = μ + σ * d   # a Laplace stays a `Laplace`
function _kink_affine(d::Truncated, μ, σ)
    at(x) = x === nothing ? nothing : μ + σ * x
    l, u = σ > 0 ? (at(d.lower), at(d.upper)) : (at(d.upper), at(d.lower))
    return truncated(_kink_affine(d.untruncated, μ, σ), l, u)
end

# d is a mixture, or has a Laplace component that only `_kink_parts` separates.
_kink_composite(::Any) = false
_kink_composite(d::Union{MixtureModel, Distributions.AffineDistribution, Truncated}) =
    !_re_kink_splits(d) && (ps = _kink_parts(d); length(ps) > 1 || any(p -> _re_kink_splits(p[2]), ps))

const _KINK_MAX_PARTS = 64

# The random effects of a batch with such a distribution as (index, name, number of components),
# or `nothing`. One with several free levels in the batch has the number 0: the product over the
# components of all levels is not formed, its levels are leaves of a nested integral
# (laplace_nest.jl), and so are all of them beyond `_KINK_MAX_PARTS` combinations. `check`: stop at
# classes that would be such leaves.
function _kink_mixture(dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache::REConstantsCache, cache::_LLCache; check::Bool = true)
    (cache.re_kink && get_n_b(info) > 0) || return nothing
    return Base.invokelatest(_kink_mixture_parts, dm, info, θ, cache, check)::Union{Nothing, Vector{Tuple{Int, Symbol, Int}}}
end
function _kink_mixture_parts(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache, check::Bool = true)
    tctx = _safe_theta_ctx(dm, info, _laplace_floatize(θ), cache)
    tctx === nothing && return nothing
    out = Tuple{Int, Symbol, Int}[]
    for (ri, re) in enumerate(get_re_names(get_laplace_cache(get_re_group_info(dm))))
        ds = [getproperty(d, re) for d in tctx.dists[ri]]
        any(_kink_composite, ds) || continue
        # several levels: only scalar mixtures that `_nest_mix_term` covers
        length(ds) == 1 || (get_is_scalar(get_re_info(info)[ri]) && _nest_mix_levels(ds)) || continue
        push!(out, (ri, re, length(ds) == 1 ? length(_kink_parts(only(ds))) : 0))
    end
    isempty(out) && return nothing
    prod(m -> max(m[3], 1), out) > _KINK_MAX_PARTS && (out = [(ri, re, 0) for (ri, re, _) in out])
    for (ri, re, n) in out   # a leaf expands the likelihood in the class code, which only jumps
        check && n == 0 && any(d -> _is_latent_class(getproperty(d, re)), tctx.dists[ri]) &&
            error("Laplace, FOCEI and GHQuadrature need the classes `$(re)` of one level at a time: here several levels of a LatentClass share another random effect (such as a site effect), or there are more than $(_KINK_MAX_PARTS) combinations of classes. Use SAEM, or remove the shared random effect.")
    end
    return out
end
_kink_leaves(mix) = any(m -> m[3] == 0, mix)

# All combinations of components (0: not separated), and their log weights at θ.
_kink_combos(mix) = vec(collect(Iterators.product((m[3] == 0 ? (0:0) : (1:m[3]) for m in mix)...)))
function _kink_logweights(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache, mix)
    dists = _batch_re_dists(dm, info, _symmetrize_psd_params(θ, get_fixed(get_model(dm))), cache)
    lw = [n == 0 ? nothing : first.(_kink_parts(getproperty(only(dists[ri]), re))) for (ri, re, n) in mix]
    return eltype(θ)[
        sum((lw[k][c[k]] for k in eachindex(c) if c[k] > 0); init = zero(eltype(θ))) for c in _kink_combos(mix)
    ]
end

# Distribution builder that returns component `part[k]` of the random effect `names[k]`, or a
# Normal distribution in its place for `part[k]` 0 (`_nest_surrogate`).
struct _KinkPartBuilder{B, N}
    f::B
    names::NTuple{N, Symbol}
    part::NTuple{N, Int}
end
function (b::_KinkPartBuilder)(args...)
    d = b.f(args...)
    return merge(d, NamedTuple{b.names}(map((n, k) -> _kink_part(getproperty(d, n), k), b.names, b.part)))
end
function _kink_part(d, k::Int)
    k == 0 && return _kink_composite(d) ? _nest_surrogate(d) : d
    ps = _kink_parts(d)   # a level fixed by `constants_re` can have another distribution
    return k <= length(ps) ? ps[k][2] : d
end

function _kink_part_dm(dm::DataModel, mix, part)
    m = get_model(dm)
    re = get_random(m)
    f = _KinkPartBuilder(create_random_effect_distribution(re), Tuple(x[2] for x in mix), part)
    random = RandomBundle(RandomEffects(re.meta, RandomEffectsBuilders(f, re.builders.logpdf)))
    p = getfield(dm, :payload)
    return DataModel(
        _DataModelPayload(
            Model(m.fixed, random, m.covariates, m.de, m.helpers, m.formulas, m.source),
            p.pairing, p.config, p.row_groups, p.re_group_info, p.id_hashes
        ), dm.df, dm.individuals, dm.id_index, dm.weights, dm.likelihood_weights,
        dm.closed_form_plan, dm.state_layout, dm.ode_stiff
    )
end

# The class (`LatentClass`) of this component in the start b0: the likelihood jumps between the
# classes, and a solve that starts in another one stops at the jump.
function _kink_class_start!(b0, dm::DataModel, info::REBatchInfo, θ, cache)
    dists = _batch_re_dists(dm, info, _symmetrize_psd_params(θ, get_fixed(get_model(dm))), cache)
    for (rinfo, ds, re) in zip(get_re_info(info), dists, get_re_names(get_laplace_cache(get_re_group_info(dm))))
        for (r, d) in zip(get_ranges(rinfo), ds)
            dk = getproperty(d, re)
            _is_class_code(dk) && (b0[r] .= mean(dk))
        end
    end
    return b0
end

# Eval cache with the mode of one component, solved from the best of the prior center, the mode
# b of the mixture and `kept`, the mode of this component at the last gradient. b is often in the
# basin of another component, from where the solve can end in a lower mode.
function _kink_part_mode(dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache, cache, b, kept = nothing)
    ebe = _init_laplace_eval_cache(1, Float64)
    ebe.edge = true
    b0 = b === nothing || length(b) != get_n_b(info) ? nothing : Float64[_laplace_value(x) for x in b]
    b0 === nothing || _kink_class_start!(b0, dm, info, _laplace_floatize(θ), cache)
    if kept !== nothing
        logf(x) = _laplace_logf_batch(dm, info, _laplace_floatize(θ), x, const_cache, cache)
        (b0 === nothing || !(logf(kept) <= logf(b0))) && (b0 = kept)
    end
    b0 === nothing || _laplace_store_bstar!(ebe, 1, b0)
    _laplace_compute_bstar_batch!(
        ebe, 1, dm, info, _laplace_floatize(θ), const_cache, cache; edge = true,
        _ghq_inner_kwargs(GHQuadrature(), dm)...
    )
    return ebe
end

# f(dm of the component, its eval cache, its constants cache) for every combination of
# components. A level fixed by `constants_re` is only checked for its support (#480), which is
# that of the mixture: `_kink_const_ok` does this, and the components skip it (no owner).
function _kink_foreach_part(f::F, dm, info, θ, const_cache, cache, b, mix; kept = nothing) where {F}
    cc = REConstantsCache(
        const_cache.is_const, const_cache.scalar_vals, const_cache.vector_vals, map(zero, const_cache.owner)
    )
    return map(enumerate(_kink_combos(mix))) do (k, part)
        dmc = _kink_part_dm(dm, mix, part)
        f(dmc, _kink_part_mode(dmc, info, θ, cc, cache, b, kept === nothing ? nothing : kept[k]), cc)
    end
end

# The stored modes of batches with a mixture (`LatentClass`, `MixtureModel`): one search ends in one
# component, often not the likely one, so every component is searched and the mode with the highest
# joint density is kept.
# shortcut: not when several levels of the mixture share a batch (`_kink_leaves`), which would need a
# search over all combinations; search level by level if such models need it
_best_part_modes!(ebe_cache, dm::DataModel, infos, θ, const_cache, ll_cache, active = nothing) =
    (ll_cache isa AbstractVector ? first(ll_cache) : ll_cache).re_kink ?
    Base.invokelatest(__best_part_modes!, ebe_cache, dm, infos, θ, const_cache, ll_cache, active) : nothing
function __best_part_modes!(ebe_cache, dm::DataModel, infos, θ, const_cache, ll_cache, active)
    caches = ll_cache isa AbstractVector ? ll_cache : [ll_cache]
    θf = _symmetrize_psd_params(_laplace_floatize(θ), get_fixed(get_model(dm)))
    _greedy_foreach(length(infos), length(caches)) do bi, slot
        (active === nothing || bi in active) || return
        info, cache = infos[bi], caches[slot]
        mix = _kink_mixture(dm, info, θf, const_cache, cache; check = false)
        (mix === nothing || _kink_leaves(mix)) && return
        logf(x) = (v = _laplace_logf_batch(dm, info, θf, x, const_cache, cache); isnan(v) ? -Inf : v)
        mode(ebe) = ebe.bstar_cache.b_star[1]
        b0 = Float64[_laplace_value(x) for x in ebe_cache.bstar_cache.b_star[bi]]
        b, f = b0, logf(b0)
        for (_, ebe, _) in _kink_foreach_part(tuple, dm, info, θf, const_cache, cache, b0, mix)
            x = mode(ebe)
            fx = logf(x)
            fx > f - 1 || continue
            # from the mode of the component to that of the mixture, a small step
            y = mode(_kink_part_mode(dm, info, θf, const_cache, cache, x))
            fy = logf(y)
            fy >= fx - _MODE_GAIN_TOL && ((x, fx) = (y, fy))
            fx > f + _MODE_GAIN_TOL && ((b, f) = (x, fx))
        end
        b === b0 || _laplace_store_bstar!(ebe_cache, bi, b)
    end
    return nothing
end
_kink_const_ok(dm, info, θ, const_cache, cache) = isfinite(
    _const_re_prior_logf(dm, info, _symmetrize_psd_params(_laplace_floatize(θ), get_fixed(get_model(dm))), const_cache, cache)
)

_kink_hess_options(h::LaplaceHessianOptions) = h
_kink_hess_options(h) = LaplaceHessianOptions(
    Float64(h.jitter), h.max_tries, 10.0, h.adaptive, Float64(h.scale_factor), true, false, 8
)

# v with the partials of an outer ForwardDiff pass over θ taken from its gradient g: the value
# terms are evaluated at a mode that is constant for that pass.
_kink_value_partials(v, g, θ) = v
_kink_value_partials(v::ForwardDiff.Dual, g, θ::ComponentArray{<:ForwardDiff.Dual}) =
    isfinite(v) ? ForwardDiff.value(v) + dot(g, θ .- ForwardDiff.value.(θ)) : v

# Where a component contradicts the data of a person, its exact curvature can be almost singular
# and its Laplace term far too large. x: the term with the exact curvature, `fisher(grad)`: with
# the expected curvature at the same mode. x may lie above it by half of `_KINK_MAX_CORRECTION`;
# beyond that the difference is bounded smoothly. A lower x stays: there the expected curvature
# can be the singular one (densities that are not log-concave).
const _KINK_MAX_CORRECTION = 0.5
function _kink_bounded(x, fisher)
    c, a = _KINK_MAX_CORRECTION, _KINK_MAX_CORRECTION / 2
    f = fisher(false)
    (!isfinite(f.v) || (isfinite(x.v) && x.v - f.v <= a)) && return x
    x.g === nothing || (f = fisher(true))
    isfinite(x.v) || return (v = f.v + c, g = f.g)
    t = tanh((x.v - f.v - a) / (c - a))
    s = 1 - t^2   # weight of the gradient of x; that gradient grows without bound next to a singular curvature
    return (v = f.v + a + (c - a) * t, g = x.g === nothing ? nothing : s < 1.0e-12 ? f.g : f.g .+ s .* (x.g .- f.g))
end
function _kink_has_fisher(dm, info, θ, b, const_cache, cache)
    θ_re = _symmetrize_psd_params(_laplace_floatize(θ), get_fixed(get_model(dm)))
    dists = _focei_obs_dists_or_nothing(dm, info, θ_re, b, const_cache, cache)
    return dists !== nothing && all(_focei_is_supported, dists)
end

# The Laplace or FOCEI term of the batch, as `_laplace_obj_term` (`grad`: `_laplace_grad_term`).
# A component without a valid expansion makes the batch infeasible. The value is returned in
# `logf`, so `logdet` cancels the constant the callers add. `nothing`: the levels of a mixture
# cannot be separated (`_nest_mix_term`). `part_modes[bi]`: the modes of the components, kept
# from one gradient to the next.
function _kink_mixture_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, const_cache, cache, mix,
        part_modes = Any[nothing], bi::Int = 1; hessian, hmode, grad::Bool
    )
    hess = _kink_hess_options(hessian)
    c0 = get_n_b(info) * log(2π) / 2
    infT = convert(eltype(θ), Inf)
    bad = (logf = -infT, logdet = infT)
    grad && (bad = merge(bad, (; grad = ComponentArray(zeros(length(θ)), getaxes(θ)))))
    _kink_const_ok(dm, info, θ, const_cache, cache) || return bad
    modes = Vector{Float64}[]
    rs = _kink_foreach_part(dm, info, θ, const_cache, cache, b, mix; kept = part_modes[bi]) do dmc, ebe, cc
        bc = ebe.bstar_cache.b_star[1]
        push!(modes, copy(bc))
        function term(h, grad)
            r = _kink_leaves(mix) ? _nest_mix_term(dm, dmc, info, θ, bc, cc, cache, mix; hmode = h, grad = grad) :
                grad ? _laplace_grad_term(
                    dmc, info, θ, bc, cc, cache, ebe, 1, nothing;
                    hessian = hess, rng = _default_rng(), hmode = h, use_cache = false
                ) : _laplace_obj_term(
                    dmc, info, θ, bc, cc, cache, ebe, 1, nothing, nothing;
                    hessian = hess, hmode = h, use_cache = false
                )
            r === nothing && return nothing
            v = r.logf + c0 - r.logdet / 2
            return grad ? (v = _kink_value_partials(v, r.grad, θ), g = collect(r.grad)) : (v = v, g = nothing)
        end
        (hmode isa _ExactHess && _kink_has_fisher(dmc, info, θ, bc, cc, cache)) || return term(hmode, grad)
        # Several levels: with the exact curvature a component that the data of one level contradict
        # can have no integral.
        _kink_leaves(mix) && return term(_FOCEIHess(true), grad)
        return _kink_bounded(term(hmode, grad), g -> term(_FOCEIHess(true), g))
    end
    any(isnothing, rs) && return nothing
    lws = _kink_logweights(dm, info, θ, cache, mix)
    on = map(_kink_weighs, lws)
    all(k -> isfinite(rs[k].v) || !on[k], eachindex(rs)) || return bad
    grad && (part_modes[bi] = modes)
    v = lws .+ [r.v for r in rs]
    V = _kink_lse(lws, [r.v for r in rs])
    out = (logf = V - c0, logdet = zero(infT))
    grad || return out
    lw(t) = _kink_logweights(dm, info, t, cache, mix)
    cfg = ForwardDiff.JacobianConfig(lw, θ, ForwardDiff.Chunk(θ), _nl_tag(_TagLogfTheta(), θ))
    J = ForwardDiff.jacobian(lw, θ, cfg, Val(false))
    p = exp.(v .- V)
    g = sum(eachindex(p)) do k
        on[k] ? p[k] .* (J[k, :] .+ rs[k].g) : all(iszero, J[k, :]) ? zero(J[k, :]) : p[k] .* J[k, :]
    end
    return merge(out, (; grad = ComponentArray(g, getaxes(θ))))
end
