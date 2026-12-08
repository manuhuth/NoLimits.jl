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

# Distance in b below which the mode counts as lying on a kink: 100 times the step
# tolerance of the default inner solve (`NewtonInner(x_abstol = 1e-10)`).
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
        j for j in eachindex(dists) if _is_nonsmooth_outcome(dists[j]) &&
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
    mix === nothing || return any(
        _kink_foreach_part(dm, info, θf, const_cache, cache, b, mix) do dmc, ebe
            _re_kink_unsplit(dmc, info, θf, ebe.bstar_cache.b_star[1], const_cache, cache; ghq = ghq)
        end
    )
    if ghq
        m = build_re_measure_from_batch(info, θf, const_cache, dm, cache)
        unbounded = m isa CompositeRE && m.unbounded
        mk = _ghq_kink_measure(dm, info, θf, const_cache, cache, b; unbounded = unbounded)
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
        if _re_kink_unsplit(dm, info, θ, b, const_cache, c; ghq = ghq)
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
    mix = "a mixture distribution with several levels, or a level fixed by `constants_re`, in the batch"
    why = ghq ? "$(mix), more than $(_GHQ_MAX_KINKS) coupled Laplace random-effect coordinates, or a mode at which the rest of the log joint density is not concave" : mix
    edge = ", or it is split but not accurate enough ($(
        ghq ? "next to a random effect whose density is positive on the edge of its support" :
            "three or more correlated random-effect coordinates near a kink or a support edge, e.g. individuals nested in a site, for which one-dimensional terms are added up; GHQuadrature takes their correlation into account"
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
    return _warn_re_kink(label, unsplit; ghq = ghq, fit = true)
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
    js, sg, act = _edge_coords(dm, info, θf, best.b, ll_cache)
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

# The split rule of a batch. With two or more Laplace coordinates the conditional rule comes
# first: it needs fewer pieces and is more accurate than the joint split.
function _ghq_kink_rule(F, b, H0, coords, ef, e, prior)
    pieces = count(==(0), coords[2]) > 1 ? _ghq_kink_cond(F, b, H0, coords, ef, e, prior) : nothing
    return pieces === nothing ? _ghq_kink_pieces(F, b, H0, coords, ef, e, prior) : pieces
end

# The conditional rule (arguments as `_ghq_kink_pieces`): only a set of at most
# `_GHQ_MAX_KINKS` Laplace coordinates that separates the others, e.g. the site effect of
# individuals nested in sites, is split jointly ([`KinkCondRE`](@ref)). H0 can be singular, as
# for a Laplace site effect next to Laplace individual effects. `nothing`: the set is larger,
# a Laplace distribution is truncated, or the others have no curvature.
function _ghq_kink_cond(F, b::Vector{Float64}, H0::AbstractMatrix, coords, ef, e, prior)
    js, sg, _ = coords
    all(in((0, 2)), sg) || return nothing
    all(isfinite, H0) || return nothing
    at(j, s) = findfirst(m -> js[m] == j && sg[m] == s, eachindex(js))
    kj = js[findall(==(0), sg)]
    sep = _kink_separator(H0, kj)
    length(sep) > _GHQ_MAX_KINKS && return nothing
    L = setdiff(kj, sep)
    all(j -> H0[j, j] < 0, L) || return nothing
    C = setdiff(eachindex(b), L)
    xHg = _ghq_kink_center(F, b, H0, coords, ef, e)
    xHg === nothing && return nothing
    function marginal(x, H, g, e)
        T = promote_type(eltype(x), eltype(H), eltype(g), eltype(e))
        gs = T.(g)   # slope without the Laplace densities (a copy)
        for j in kj
            gs[j] += x[j] >= e[at(j, 0)] ? e[at(j, 2)] : -e[at(j, 2)]
        end
        μ, r = T[e[at(j, 0)] for j in L], T[e[at(j, 2)] for j in L]
        κ = μ .- x[L]
        return _KinkMarginal{T}(
            C, L, x[C], gs[C] .+ H[C, L] * κ, -H[C, C], -H[L, C],
            gs[L] .+ diag(H)[L] .* κ, μ, r, T[inv(sqrt(-H[j, j])) for j in L],
            T[j in sep ? e[at(j, 0)] : x[j] for j in C], T[j in sep ? e[at(j, 2)] : 0 for j in C]
        )
    end
    m = marginal(xHg..., e)
    T = eltype(m.xC)
    ldS = sum(log, m.s; init = zero(T))
    if isempty(C)
        pieces = [KinkSplitRE(T[], zeros(T, 0, 0), Int[], 0, T[], T[], T[], NTuple{2, Float64}[], zero(T), nothing, 0)]
    else
        vals(v) = map(x -> Float64(_laplace_value(x)), v)
        m0 = marginal(b, H0, vals(xHg[3]), ef)
        pos = findall(in(sep), C)
        at_kink = fill(NaN, length(C))
        at_kink[pos] .= _kink_up.(m0.μC[pos])
        unb = fill(Inf, length(C))
        c = _edge_pin(m0, b[C], nothing, -unb, unb, 1.0e-6; kinks = (at_kink, 2 .* m0.rC))
        c === nothing && return nothing
        cc = (repeat(pos, 2), repeat([0, 2]; inner = length(pos)), vcat(c.b[pos] .== at_kink[pos], falses(length(pos))))
        pieces = _ghq_kink_pieces(
            m, c.b, _logfb_hessian(m0, c.b), cc, vcat(m0.μC[pos], m0.rC[pos]),
            vcat(m.μC[pos], m.rC[pos]), nothing; centered = true
        )
        pieces === nothing && return nothing
    end
    return [KinkCondRE(p, m, ldS + p.log_det_S, prior, length(b)) for p in pieces]
end

# Mixtures with a `Distributions.Laplace` component, truncations and affine maps of them (#607).
# The marginal likelihood of a batch is the sum over the mixture components c of
# w_c ∫ p(y | b) p_c(b) db, and each p_c is a Laplace, truncated Laplace or smooth density.
# Every term is computed like a batch with that random-effect distribution, with its own mode,
# so a kink is split and the modes of the mixture density do not share one expansion.

# (log weight, distribution) of the components of a univariate distribution.
_kink_parts(d) = Any[(0.0, d)]
_kink_parts(d::MixtureModel) = Any[
    (log(w) + lw, c) for (w, m) in zip(probs(d), components(d)) if _laplace_value(w) > 0 for (lw, c) in _kink_parts(m)
]
_kink_parts(d::Distributions.AffineDistribution) =
    Any[(lw, _kink_affine(c, d.μ, d.σ)) for (lw, c) in _kink_parts(d.ρ)]
function _kink_parts(d::Truncated)
    ps = _kink_parts(d.untruncated)
    cs = map(p -> truncated(p[2], d.lower, d.upper), ps)
    length(ps) == 1 && return Any[(0.0, only(cs))]
    lw = map((p, c) -> p[1] + _trunc_logmass(c), ps, cs)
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

# d has a Laplace component that only `_kink_parts` separates.
_kink_composite(::Any) = false
_kink_composite(d::Union{MixtureModel, Distributions.AffineDistribution, Truncated}) =
    !_re_kink_splits(d) && any(p -> _re_kink_splits(p[2]), _kink_parts(d))

const _KINK_MAX_PARTS = 64

# The random effects of a batch that are integrated by component, as (index, level, name,
# number of components), or `nothing`. The distribution builder does not know the level, so
# these have one free level and no level fixed by `constants_re` in the batch.
function _kink_mixture(dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache::REConstantsCache, cache::_LLCache)
    (cache.re_kink && get_n_b(info) > 0) || return nothing
    tctx = _safe_theta_ctx(dm, info, _laplace_floatize(θ), cache)
    tctx === nothing && return nothing
    lc = get_laplace_cache(get_re_group_info(dm))
    out = Tuple{Int, Symbol, Int}[]
    for (ri, re) in enumerate(get_re_names(lc))
        (get_is_scalar(get_re_info(info)[ri]) && length(tctx.dists[ri]) == 1) || continue
        d = getproperty(only(tctx.dists[ri]), re)
        _kink_composite(d) || continue
        any(i -> any(id -> const_cache.is_const[ri][id], lc.ind_level_ids[i][ri]), get_inds(info)) && continue
        push!(out, (ri, re, length(_kink_parts(d))))
    end
    (isempty(out) || prod(last, out) > _KINK_MAX_PARTS) && return nothing
    return out
end

# All combinations of components, and their log weights at θ.
_kink_combos(mix) = vec(collect(Iterators.product((1:m[3] for m in mix)...)))
function _kink_logweights(dm::DataModel, info::REBatchInfo, θ::ComponentArray, cache::_LLCache, mix)
    dists = _batch_re_dists(dm, info, _symmetrize_psd_params(θ, get_fixed(get_model(dm))), cache)
    lw = [first.(_kink_parts(getproperty(only(dists[ri]), re))) for (ri, re, _) in mix]
    return eltype(θ)[sum(lw[k][c[k]] for k in eachindex(c)) for c in _kink_combos(mix)]
end

# Distribution builder that returns component `part[k]` of the random effect `names[k]`.
struct _KinkPartBuilder{B, N}
    f::B
    names::NTuple{N, Symbol}
    part::NTuple{N, Int}
end
function (b::_KinkPartBuilder)(args...)
    d = b.f(args...)
    return merge(d, NamedTuple{b.names}(map((n, k) -> _kink_parts(getproperty(d, n))[k][2], b.names, b.part)))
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
        dm.closed_form_plan, dm.state_layout
    )
end

# Eval cache with the mode of one component, solved from the better of the prior center and b.
function _kink_part_mode(dm::DataModel, info::REBatchInfo, θ::ComponentArray, const_cache, cache, b)
    ebe = _init_laplace_eval_cache(1, Float64)
    ebe.edge = true
    (b === nothing || length(b) != get_n_b(info)) ||
        _laplace_store_bstar!(ebe, 1, Float64[_laplace_value(x) for x in b])
    _laplace_compute_bstar_batch!(
        ebe, 1, dm, info, _laplace_floatize(θ), const_cache, cache; edge = true,
        _ghq_inner_kwargs(GHQuadrature(), dm)...
    )
    return ebe
end

# f(dm of the component, its eval cache) for every combination of components.
function _kink_foreach_part(f::F, dm, info, θ, const_cache, cache, b, mix) where {F}
    return map(_kink_combos(mix)) do part
        dmc = _kink_part_dm(dm, mix, part)
        f(dmc, _kink_part_mode(dmc, info, θ, const_cache, cache, b))
    end
end

_kink_hess_options(h::LaplaceHessianOptions) = h
_kink_hess_options(h) = LaplaceHessianOptions(
    Float64(h.jitter), h.max_tries, 10.0, h.adaptive, Float64(h.scale_factor), true, false, 8
)

# v with the partials of an outer ForwardDiff pass over θ taken from its gradient g: the value
# terms are evaluated at a mode that is constant for that pass.
_kink_value_partials(v, g, θ) = v
_kink_value_partials(v::ForwardDiff.Dual, g, θ::ComponentArray{<:ForwardDiff.Dual}) =
    isfinite(v) ? ForwardDiff.value(v) + dot(g, θ .- ForwardDiff.value.(θ)) : v

# The Laplace or FOCEI term of the batch, as `_laplace_obj_term` (`grad`: `_laplace_grad_term`).
# A component without a valid expansion makes the batch infeasible. The value is returned in
# `logf`, so `logdet` cancels the constant the callers add.
function _kink_mixture_term(
        dm::DataModel, info::REBatchInfo, θ::ComponentArray, b, const_cache, cache, mix;
        hessian, hmode, grad::Bool
    )
    hess = _kink_hess_options(hessian)
    c0 = get_n_b(info) * log(2π) / 2
    rs = _kink_foreach_part(dm, info, θ, const_cache, cache, b, mix) do dmc, ebe
        bc = ebe.bstar_cache.b_star[1]
        r = grad ? _laplace_grad_term(
                dmc, info, θ, bc, const_cache, cache, ebe, 1, nothing;
                hessian = hess, rng = _default_rng(), hmode = hmode, use_cache = false
            ) : _laplace_obj_term(
                dmc, info, θ, bc, const_cache, cache, ebe, 1, nothing, nothing;
                hessian = hess, hmode = hmode, use_cache = false
            )
        v = r.logf + c0 - r.logdet / 2
        grad ? (v = _kink_value_partials(v, r.grad, θ), g = collect(r.grad)) : (v = v, g = nothing)
    end
    infT = convert(eltype(θ), Inf)
    if !all(r -> isfinite(r.v), rs)
        bad = (logf = -infT, logdet = infT)
        return grad ? merge(bad, (; grad = ComponentArray(zeros(length(θ)), getaxes(θ)))) : bad
    end
    v = _kink_logweights(dm, info, θ, cache, mix) .+ [r.v for r in rs]
    V = _edge_lse(v)
    out = (logf = V - c0, logdet = zero(infT))
    grad || return out
    lw(t) = _kink_logweights(dm, info, t, cache, mix)
    cfg = ForwardDiff.JacobianConfig(lw, θ, ForwardDiff.Chunk(θ), _nl_tag(_TagLogfTheta(), θ))
    J = ForwardDiff.jacobian(lw, θ, cfg, Val(false))
    p = exp.(v .- V)
    g = transpose(J) * p .+ sum(p[k] .* rs[k].g for k in eachindex(p))
    return merge(out, (; grad = ComponentArray(g, getaxes(θ))))
end
