using LinearAlgebra
using Random

# Above this condition number `inv(H)` keeps fewer than ~4 significant digits and can
# return a roundoff-SIGNED enormous eigenvalue that the PSD projection clips (#306).
const _WALD_INV_MAX_COND = 1.0e-4 / eps(Float64)

# Parameters loading most on the given (near-)null directions - the ones that are not
# identified by the data.
function _wald_weak_names(V::AbstractMatrix, weak::AbstractVector{Int}, active_names)
    length(active_names) == size(V, 2) || return collect(active_names)
    return unique([active_names[argmax(abs.(view(V, :, j)))] for j in weak])
end

# Pseudo-inverse of the objective Hessian for the Wald "bread" matrix.
#
# `pinv`'s default rank tolerance maps a near-zero singular value to 0 rather than to a
# large reciprocal, so a weakly identified direction came out with near-zero variance -
# falsely precise, the exact opposite of what a standard error must convey (issue #173).
# Keep every nonzero singular value so such a direction yields a LARGE variance, and floor
# the reciprocal of the (near-)singular ones at the conditioning tolerance.
function _wald_pinv(H::AbstractMatrix, active_names)
    # Symmetric H: eigen, not svd. For a roundoff-negative null eigenvalue the svd's U and V
    # columns differ in sign, which turned the large variance into a clipped negative (F10).
    sym = issymmetric(H)
    E = sym ? eigen(Symmetric(H)) : nothing
    F = sym ? nothing : svd(H)
    vals = sym ? E.values : F.S
    V = sym ? E.vectors : F.V
    U = sym ? E.vectors : F.U
    n = length(vals)
    smax = n == 0 ? 0.0 : maximum(abs, vals)
    tol_raw = eps(Float64) * smax * maximum(size(H))
    tol = tol_raw > 0 ? tol_raw : eps(Float64)
    weak = findall(s -> abs(s) <= tol, vals)
    if !isempty(weak)
        @warn "Wald covariance: the objective Hessian is (near-)singular in " *
            "$(length(weak)) direction(s); the standard errors for these parameters are " *
            "large because they are only weakly identified. Consider reparameterizing or " *
            "fixing them via `constants=`." parameters = _wald_weak_names(V, weak, active_names) smallest_singular_value = minimum(abs, vals)
    end
    # An exactly zero singular value is the limit of the near-zero case: flooring at `tol`
    # keeps its variance large instead of zero, as the warning above promises (#306).
    # A negative eigenvalue at the conditioning limit is roundoff, not a saddle.
    Sinv = map(vals) do s
        abs(s) <= tol && return inv(tol)
        s < 0 && -s <= smax / _WALD_INV_MAX_COND && return inv(-s)
        return inv(s)
    end
    return V * Diagonal(Sinv) * U'
end

# `symmetrize = false` keeps the inverse of a non-symmetric bread (weighted Louis A).
function _wald_bread(H::AbstractMatrix, pseudo_inverse::Bool, active_names; symmetrize::Bool = true)
    # Conditioning test and inversion on the correlation-scaled matrix; inv(H) = D^-1/2
    # inv(Hs) D^-1/2. A pure unit spread of the parameters is not singularity (F10).
    dscale, Hs = _corr_scale(H)
    F = svd(Hs)
    smax = isempty(F.S) ? 0.0 : maximum(F.S)
    # Zero curvature is no information, not infinite precision. ForwardDiff returns an
    # exactly zero Hessian whenever the objective short-circuits to `Inf`, and that passes
    # every finiteness guard while inverting to zero standard errors (issue #306).
    smax > 0 ||
        error(
        "Wald covariance unavailable: the objective Hessian at the estimate is zero, so " *
            "the objective carries no curvature (typically a non-finite likelihood that " *
            "short-circuits to a constant). Check the fit converged to a finite objective."
    )
    if !pseudo_inverse
        # `inv` does not throw for a Hessian that is singular only to machine precision; it
        # returns a covariance whose enormous eigenvalue has a roundoff-decided sign. Refuse
        # instead, on the same conditioning test the pseudo-inverse branch uses (#306).
        smin = minimum(F.S)
        smin <= smax / _WALD_INV_MAX_COND &&
            error(
            "Failed to invert Hessian for Wald covariance: it is numerically singular " *
                "(condition number $(smax / smin) after scaling to unit diagonal), so the covariance would be dominated by " *
                "roundoff. Parameter(s) $(join(_wald_weak_names(F.V, findall(<=(smax / _WALD_INV_MAX_COND), F.S), active_names), ", ")) are only weakly " *
                "identified. Consider pseudo_inverse=true, reparameterizing, or fixing them " *
                "via constants."
        )
    end
    bread_s = try
        pseudo_inverse ? _wald_pinv(Hs, active_names) : inv(Hs)
    catch err
        pseudo_inverse ||
            error("Failed to invert Hessian for Wald covariance. Consider pseudo_inverse=true. Original error: $(sprint(showerror, err))")
        @warn "Falling back to pseudo-inverse for Hessian inversion in UQ." error = sprint(
            showerror, err
        )
        _wald_pinv(Hs, active_names)
    end
    bread = bread_s ./ (dscale .* dscale')
    symmetrize || return Matrix{Float64}(bread)
    return Matrix{Float64}(0.5 .* (bread .+ bread'))
end

# A negative eigenvalue of the scaled Hessian above -_WALD_NEG_RTOL times the largest one is
# finite-difference noise. A direction contributing more than _WALD_NEG_SHARE is not negligible.
const _WALD_NEG_RTOL = 1.0e-6
const _WALD_NEG_SHARE = 1.0e-2

# Transformed coordinates without physical units, whose natural scale is 1 (log, logit, ...).
function _wald_unit_free(fe::FixedEffects, free_names::Vector{Symbol})
    spec_map = _spec_map(fe)
    θt = get_θ0_transformed(fe)
    out = Bool[]
    for name in free_names
        spec = spec_map[name]
        if spec.kind == :elementwise
            append!(out, [k !== :identity for k in spec.mask])
        elseif spec.kind == :cholesky || spec.kind == :cholesky_sinh
            n = spec.size[1]
            append!(out, [r == c for c in 1:n for r in c:n])   # log-diagonal
        else
            append!(out, fill(spec.kind !== :identity, length(getproperty(θt, name))))
        end
    end
    return out
end

# Bread of a marginal Hessian and, when it has negative eigenvalues beyond noise, the part
# they contribute (#602). No covariance exists along those directions, and the sandwich
# hides them (`bread * B * bread'` is PSD for every bread), so they are found here and not
# from the covariance. The bread then uses |λ|: finite for the parameters that do not load
# on them, while `_wald_affected` selects the others for NaN. A negative eigenvalue within
# noise becomes a large variance, as in `_wald_pinv`.
function _wald_bread_split(H::AbstractMatrix, pseudo_inverse::Bool, active_names, unit_free)
    isposdef(Symmetric(H)) && return _wald_bread(H, pseudo_inverse, active_names), nothing
    d, _ = _corr_scale(H)
    # a log-type coordinate with curvature below 1 is flat, not in small units
    d[unit_free] .= max.(d[unit_free], 1.0)
    E = eigen(Symmetric(H ./ (d .* d')))
    λ, V = E.values, E.vectors
    λmax = maximum(abs, λ)
    floor_λ = eps(Float64) * λmax * length(λ)
    bad = findall(<(-_WALD_NEG_RTOL * λmax), λ)
    # A singular Hessian is an error (or a pseudo-inverse) only without a saddle: next to one the
    # message would blame the identification. Its flat directions get a large variance here.
    isempty(bad) && _wald_bread(H, pseudo_inverse, active_names)
    flat = isempty(bad) ? -floor_λ : λmax / _WALD_INV_MAX_COND
    weak = findall(l -> -_WALD_NEG_RTOL * λmax <= l < flat, λ)
    isempty(weak) ||
        @warn "Wald covariance: the curvature of the objective is zero up to numerical noise in $(length(weak)) direction(s); the standard errors for these parameters are large because they are only weakly identified." parameters = _wald_weak_names(V, weak, active_names)
    part(idx) = (V[:, idx] * Diagonal(inv.(max.(abs.(λ[idx]), floor_λ))) * V[:, idx]') ./ (d .* d')
    bread = part(eachindex(λ))
    bread = Matrix{Float64}(0.5 .* (bread .+ bread'))
    isempty(bad) && return bread, nothing
    load = abs2.(V[:, bad])
    load = vec(maximum(load ./ maximum(load; dims = 1); dims = 2))
    return bread, (; part = part(bad), load = load, min_eig_rel = λ[1] / λmax)
end

# Sandwich covariance from the scores `G`, one column per cluster. `bread * (G * G') * bread'` would
# multiply the rounding errors of the meat twice by a large variance. The scores carry nothing
# along a direction without curvature, so the product alone gives a small variance there
# (0 * Inf); keep the large one of `_wald_pinv`.
function _wald_sandwich(bread::AbstractMatrix, G::AbstractMatrix, H::AbstractMatrix, unit_free)
    A = bread * G
    M = A * A'
    d, _ = _corr_scale(H)
    d[unit_free] .= max.(d[unit_free], 1.0)   # as in `_wald_bread_split`
    E = eigen(Symmetric(H ./ (d .* d')))
    smax = maximum(abs, E.values)
    flat = findall(<=(smax / _WALD_INV_MAX_COND), abs.(E.values))
    if !isempty(flat)
        V = E.vectors[:, flat] ./ d
        M += V * Diagonal(inv.(max.(abs.(E.values[flat]), eps(Float64) * smax * length(d)))) * V'
    end
    return Matrix{Float64}(0.5 .* (M .+ M'))
end

# Leverage-corrected sandwiches (#743). Column b of `G` and `Hs[b]` are the gradient and the Hessian
# of batch b, A = ΣH_b = LL', M_b = L⁻¹H_bL⁻ᵀ its leverage and
#     ψ_b = L⁻ᵀ(I - M_b)^(-p) L⁻¹g_b,   p = 1/2 (CR2) or 1 (CR3, times (N - 1)/N).
# A batch that alone identifies a parameter has leverage 1, hence the cut.
const _WALD_MAX_LEVERAGE = 0.95
const _WALD_CR = (:cr2, :cr3)
function _wald_leverage_sandwich(G::AbstractMatrix, Hs, vcov::Symbol)
    A = Symmetric(sum(Hs))
    d, As = _corr_scale(A)   # units of the parameters cancel in M_b
    L = cholesky(Symmetric(As)).L
    N, p = length(Hs), vcov === :cr2 ? 1 / 2 : 1.0
    V, top = zeros(size(L)), 0.0
    for (b, H) in enumerate(Hs)
        E = eigen(Symmetric(L \ (H ./ (d .* d')) / L'))
        top = max(top, maximum(E.values))
        u = E.vectors' * (L \ (G[:, b] ./ d))
        ψ = (L' \ (E.vectors * ((1 .- min.(E.values, _WALD_MAX_LEVERAGE)) .^ (-p) .* u))) ./ d
        mul!(V, ψ, ψ', 1, 1)
    end
    vcov === :cr3 && (V .*= (N - 1) / N)
    return V, (; df = N - 1, max_leverage = top)
end

function _wald_check_cr(vcov::Symbol, n_batch::Int, neg)
    n_batch > 1 || error("vcov = :$(vcov) needs at least two independent batches of random effects (individuals without random effects).")
    neg === nothing || error("vcov = :$(vcov) needs a positive definite Hessian at the estimate, but its smallest eigenvalue is $(round(neg.min_eig_rel; sigdigits = 3)) relative to the largest, after scaling. Check that the fit converged, or use vcov = :hessian, which reports NaN for the affected parameters.")
    return nothing
end

# Indices of the parameters without a Wald standard error: they load on a negative direction,
# or it carries a share of their variance. All quantities are invariant to parameter units.
function _wald_affected(bread::AbstractMatrix, neg, B = nothing)
    neg === nothing && return Int[]
    hit = (neg.load .> _WALD_NEG_SHARE) .| (diag(neg.part) .> _WALD_NEG_SHARE .* diag(bread))
    if B !== nothing
        # the parts add before squaring here, so the bound is on the standard deviations
        rest = bread .- neg.part
        sd(M) = sqrt.(max.(diag(M * B * M'), 0.0))
        hit .|= sd(neg.part) .> _WALD_NEG_SHARE .* sd(rest)
    end
    return findall(hit)
end

# Natural coordinates that depend on the transformed coordinates `affected`. A structured
# block mixes its coordinates (Ω_1_1 of a Cholesky block does not depend on L_2_2, Ω_2_2
# does), so the dependence is read off by moving them at a few points near the estimate (at
# the estimate itself a zero off-diagonal would hide it, at wide draws a saturated `exp`).
function _wald_affected_natural(affected::Vector{Int}, active_kinds, est_t, to_natural)
    mask = falses(length(active_kinds))
    for j in affected
        mask[j] = _is_monotone_scalar_kind(active_kinds[j])
    end
    all(mask[affected]) && return mask
    h = 0.1 .* (1 .+ abs.(est_t))
    rng = Random.Xoshiro(0)
    for _ in 1:5
        x = est_t .+ h .* randn(rng, length(h))
        y = copy(x)
        y[affected] .+= h[affected]
        mask .|= .!isapprox.(to_natural(x), to_natural(y); rtol = 1.0e-8)
    end
    return mask
end

# Cluster-robust sandwich meat diagnostics. At a converged optimum the per-cluster scores
# sum to zero, so with one cluster - or near-duplicate clusters - the meat collapses to
# (numerically) zero and the sandwich reports standard errors far TIGHTER than the Hessian
# ones, with nothing in the output to show it (issue #306).
# The corrected variances (`leverage`) stay usable one by one with more parameters than clusters.
function _wald_meat_diag(B::Matrix{Float64}, H::AbstractMatrix, n_cluster::Int, weighted::Bool = false; leverage::Bool = false)
    n_active = size(B, 1)
    # In units of the curvature, so that a wide unit spread is not taken for a lost rank (#608).
    # A coordinate whose meat is negligible against its curvature (an RE sd at zero) adds none.
    d, Hs = _corr_scale(H)
    Bs = B ./ (d .* d')
    keep = diag(Bs) .> 1.0e-8
    meat_rank = any(keep) ? rank(Bs[keep, keep]) : 0
    vanishing = opnorm(Bs) <= 1.0e-8 * opnorm(Hs)
    degenerate = meat_rank < n_active || vanishing
    if leverage && degenerate && !vanishing
        @warn "The leverage-corrected covariance matrix is singular: the scores of $(n_cluster) batch(es) have rank $(meat_rank) for $(n_active) parameter(s). Use the standard errors of single parameters only, not joint tests of many parameters." n_cluster meat_rank
        return (; n_cluster = n_cluster, meat_rank = meat_rank, meat_degenerate = degenerate)
    end
    degenerate &&
        @warn "Sandwich covariance is degenerate for this fit: the cluster-robust meat " *
        "has rank $(meat_rank) for $(n_active) parameter(s) over $(n_cluster) " *
        "cluster(s). Per-cluster scores sum to zero at the optimum, so few or " *
        "near-duplicate clusters collapse the meat and the resulting standard errors " *
        "are unusable (too small). " *
        (weighted ? "Use " * _wald_fallback_methods(:none, true) * "." : "Use vcov = :hessian.") n_cluster meat_rank
    return (; n_cluster = n_cluster, meat_rank = meat_rank, meat_degenerate = degenerate)
end

# Coordinate transforms that are monotone increasing scalar maps, so `_scalar_forward` /
# `_scalar_inverse` apply per coordinate. `:elementwise` masks are already expanded into
# these by `_flat_transform_kinds_for_free`.
@inline function _is_monotone_scalar_kind(kind::Symbol)
    return kind === :identity || kind === :log || kind === :logit || kind === :lie_eigen
end

# Natural = exp(a * transformed) for these kinds; 0 for any other kind.
_exp_rate(kind) = kind === :log ? 1 : kind === :lie_eigen ? _LIE_EIG_RATE : 0
_is_monotone_scalar_kind(::Logit) = true

# Kinds for natural-scale summaries. A slot of a structured RealLiePSDMatrix is its
# eigenvalue exp(2μ) or its rotation coefficient (`_natural_coords_from_free`, #572), so it
# is a `:lie_eigen` or `:identity` coordinate here.
function _natural_kinds_for_free(fe::FixedEffects, free_names::Vector{Symbol})
    kinds = _flat_transform_kinds_for_free(fe, free_names)
    spec_map = _spec_map(fe)
    θt = get_θ0_transformed(fe)
    pos = 0
    for name in free_names
        spec = spec_map[name]
        lay = spec.lie
        if spec.kind === :lie && lay !== nothing
            for (k, idx) in enumerate(lay.free_idx)
                kinds[pos + k] = idx <= lay.n ? :lie_eigen : :identity
            end
        end
        pos += length(getproperty(θt, name))
    end
    return kinds
end

# Exact natural-scale variances where they exist: identity copies the transformed one,
# `:log`/`:lie_eigen` use the lognormal closed form. Rows/columns are rescaled by the same factor so
# the drawn correlations - and with them PSD-ness - are preserved.
function _wald_closed_form_natural_vcov(
        Vn::Matrix{Float64}, est_t::Vector{Float64}, Vt::Matrix{Float64},
        active_kinds::AbstractVector
    )
    p = size(Vn, 1)
    r = ones(Float64, p)
    direct = Pair{Int, Float64}[]
    for j in eachindex(active_kinds)
        j <= p || break
        kind = active_kinds[j]
        s2 = Vt[j, j]
        a = _exp_rate(kind)
        v_new = if kind === :identity
            s2
        elseif a > 0
            expm1(a^2 * s2) * exp(2 * a * est_t[j] + a^2 * s2)
        else
            continue
        end
        v_old = Vn[j, j]
        (isfinite(v_new) && v_new >= 0) || continue
        if v_old > 0
            r[j] = sqrt(v_new / v_old)
        else
            # No empirical spread to rescale (a single usable draw, or a coordinate the
            # draws never moved). The exact variance is known, so write it in rather than
            # reporting zero uncertainty; a PSD matrix with a zero diagonal entry has a
            # zero row/column, so no off-diagonal is lost (#338).
            push!(direct, j => v_new)
        end
    end
    (all(isone, r) && isempty(direct)) &&
        return _wald_closed_form_natural_cov(Vn, est_t, Vt, active_kinds)
    Vn2 = Diagonal(r) * Vn * Diagonal(r)
    for (j, v) in direct
        Vn2[j, j] = v
    end
    Vn2 = Matrix{Float64}(0.5 .* (Vn2 .+ Vn2'))
    return _wald_closed_form_natural_cov(Vn2, est_t, Vt, active_kinds)
end

# Exact covariances between :identity/:log/:lie_eigen coordinates (Gaussian and lognormal moments of
# the transformed normal), replacing the sampled ones. When other kinds remain draw-based,
# the mixed matrix is kept only if it is still PSD.
function _wald_closed_form_natural_cov(
        Vn::Matrix{Float64}, est_t::Vector{Float64}, Vt::Matrix{Float64},
        active_kinds::AbstractVector
    )
    m = min(size(Vn, 1), length(active_kinds), size(Vt, 1))
    exact = [active_kinds[j] === :identity || _exp_rate(active_kinds[j]) > 0 for j in 1:m]
    count(exact) >= 2 || return Vn
    Vc = copy(Vn)
    for i in 1:m, j in (i + 1):m
        (exact[i] && exact[j]) || continue
        ai = _exp_rate(active_kinds[i])
        aj = _exp_rate(active_kinds[j])
        c = if ai == 0 && aj == 0
            Vt[i, j]
        elseif ai > 0 && aj > 0
            exp(ai * est_t[i] + aj * est_t[j] + (ai^2 * Vt[i, i] + aj^2 * Vt[j, j]) / 2) *
                expm1(ai * aj * Vt[i, j])
        else
            # Stein's lemma: Cov(X, exp(aY)) = a Cov(X, Y) E[exp(aY)]
            k, a = ai > 0 ? (i, ai) : (j, aj)
            a * Vt[i, j] * exp(a * est_t[k] + a^2 * Vt[k, k] / 2)
        end
        isfinite(c) || continue
        Vc[i, j] = c
        Vc[j, i] = c
    end
    if !(m == size(Vn, 1) && all(exact))
        all(isfinite, Vc) || return Vn
        d = _cov_scale(Vc)
        eigmin(Symmetric(Vc ./ (d .* d'))) >= -1.0e-10 || return Vn
    end
    return Vc
end

# A :log/:lie_eigen/:logit coordinate whose transformed SE exceeds 10 sits at the boundary of its
# support (e.g. an RE SD estimated near zero). Its natural-scale moments from the draws are
# meaningless (an SE of 1e146 in #461), so they become NaN; the closed-form interval stays.
function _wald_support_boundary!(Vn::Matrix{Float64}, se_t, active_kinds, active_names)
    out = Symbol[]
    for j in eachindex(active_kinds)
        k = active_kinds[j]
        (j <= size(Vn, 1) && (k === :log || k === :lie_eigen || k === :logit || k isa Logit) && se_t[j] > 10) ||
            continue
        push!(out, active_names[j])
        Vn[j, :] .= NaN
        Vn[:, j] .= NaN
    end
    isempty(out) ||
        @warn "Wald UQ: parameter(s) $(join(out, ", ")) sit at the boundary of their support (standard error above 10 on the transformed scale). Their natural-scale variances are set to NaN; use method = :profile for these parameters." parameters = out
    return out
end

# The reported covariance without the directions that have no curvature (standard error above 1e4 in log-type units).
# It cannot be read off the covariance itself: 1e15 along such a direction leaves no digits for the others.
# `kept` and `dropped`: the inverse Hessian over the directions with and without curvature.
function _wald_determined_vcov(H::AbstractMatrix, G, unit_free)
    d, _ = _corr_scale(H)
    d[unit_free] .= max.(d[unit_free], 1.0)   # as in `_wald_bread_split`
    E = eigen(Symmetric(H ./ (d .* d')))
    ok = E.values .> 1.0e-8 * maximum(E.values)
    λ = max.(abs.(E.values), eps(Float64) * maximum(abs, E.values) * length(d))
    part(idx) = (U = E.vectors[:, idx] ./ d; U * Diagonal(inv.(λ[idx])) * U')
    kept, dropped = part(ok), part(.!ok)
    G === nothing && return (; V = kept, kept, dropped)
    A = kept * G
    return (; V = A * A', kept, dropped)
end

# Covariance entries that the data do not determine, or whose variance sits at zero: the delta-method standard
# error, relative to sqrt(Ω_ii Ω_jj), exceeds 10, the limit of `_wald_support_boundary!`, for one of the matrices `Vs`
# (the reported covariance and the inverse Hessian: the sandwich can hide a direction without information); with a
# variance also every covariance of its effect. The draws of such a block overflow (and are dropped) or underflow to
# zero, so their spread read as a standard error of exactly 0, or of 1e138 for a determined entry. NaN for the block, except
# the variances and covariances of its determined entries: delta method with `Vdet`. An entry is not determined
# either when the directions without curvature add more than the share _WALD_NEG_SHARE to its variance.
function _wald_undetermined_cov!(Vn::Matrix{Float64}, ints_n, fe, free_names, active_idx, active_names, est_t, est_n, Vs, Vdet, to_natural)
    spec_map = _spec_map(fe)
    θt = get_θ0_transformed(fe)
    out = Symbol[]
    pos = 0
    for name in free_names
        spec = spec_map[name]
        len = length(getproperty(θt, name))
        k = findall(in((pos + 1):(pos + len)), active_idx)
        pos += len
        length(k) == len || continue
        ij = if spec.kind === :cholesky || spec.kind in _VECH_KINDS
            _vech_free([(r, c) for c in 1:spec.size[1] for r in c:spec.size[1]], spec)
        elseif spec.kind === :expm || (spec.kind === :lie && spec.lie === nothing)
            [(r, c) for c in 1:spec.size[1] for r in 1:c]
        else
            continue
        end
        # fourth order: its error is multiplied by the variance of a direction without curvature
        J = Matrix{Float64}(undef, len, length(est_t))
        for j in eachindex(est_t)
            diff(h) = (e = h .* (eachindex(est_t) .== j); (to_natural(est_t .+ e)[k] .- to_natural(est_t .- e)[k]) ./ 2h)
            J[:, j] = (4 .* diff(1.0e-3) .- diff(2.0e-3)) ./ 3
        end
        var_n(V) = vec(sum((J * V) .* J; dims = 2))
        se = zeros(len)
        for V in Vs
            V === nothing || (se = max.(se, sqrt.(max.(var_n(V), 0.0))))
        end
        sd = Dict(r => sqrt(est_n[k[m]]) for (m, (r, c)) in enumerate(ij) if r == c)
        for i in setdiff(1:spec.size[1], keys(sd))   # fixed SDs, not among the coordinates
            sd[i] = sqrt(get_θ0_untransformed(fe)[name][i, i])
        end
        hit = [!(se[m] <= 10 * sd[r] * sd[c]) for (m, (r, c)) in enumerate(ij)]
        any(hit) || continue
        lost = [r for (m, (r, c)) in enumerate(ij) if r == c && hit[m]]
        gone = [hit[m] || r in lost || c in lost for (m, (r, c)) in enumerate(ij)]
        Vdet === nothing || (gone .|= var_n(Vdet.dropped) .> _WALD_NEG_SHARE .* var_n(Vdet.kept))
        append!(out, active_names[k[gone]])
        Vn[k, :] .= NaN
        Vn[:, k] .= NaN
        Vdet === nothing || (Vn[k[.!gone], k[.!gone]] .= J[.!gone, :] * Vdet.V * J[.!gone, :]')
        ints_n.lower[k] .= NaN
        ints_n.upper[k] .= NaN
    end
    isempty(out) ||
        @warn "Wald UQ: the data do not determine the covariance entries $(join(out, ", ")), or their variance is at zero (standard error above 10 times the size of the entry, or a clear part of it from directions without curvature). Their natural-scale variances and all natural-scale intervals of this covariance matrix are set to NaN; fix the entries via constants, remove the random effect, or use method = :profile." parameters = out
    return out
end

# Coordinates on a finite bound of their domain (#461). The Hessian there is that of the
# unconstrained objective, so the Wald interval ignores the bound and is not valid.
function _wald_at_bound(
        fe, method, free_names, active_idx, active_names, est_t, se_t,
        fit_constants = NamedTuple(), fit_bounds = nothing
    )
    lower_t, upper_t = get_bounds_transformed(fe)
    lo_full = _coords_on_transformed_layout(fe, lower_t, free_names; natural = false)
    hi_full = _coords_on_transformed_layout(fe, upper_t, free_names; natural = false)
    # the fit's own lb/ub, as for the profile scan (#340)
    lo_full, hi_full = _profile_effective_bounds(
        fe, method, free_names, lo_full, hi_full;
        fit_constants = fit_constants, fit_bounds = fit_bounds
    )
    lo = lo_full[active_idx]
    hi = hi_full[active_idx]
    out = Symbol[]
    for j in eachindex(est_t)
        on_lo = isfinite(lo[j]) && est_t[j] - lo[j] <= 1.0e-6 * max(abs(lo[j]), se_t[j])
        on_hi = isfinite(hi[j]) && hi[j] - est_t[j] <= 1.0e-6 * max(abs(hi[j]), se_t[j])
        on = on_lo || on_hi
        on && push!(out, active_names[j])
    end
    isempty(out) ||
        @warn "Wald UQ: parameter(s) $(join(out, ", ")) sit on a bound of their domain. The Wald interval ignores the bound and is not valid there, and it affects the intervals of correlated parameters; use method = :profile." parameters = out
    return out
end

# Coordinates where the gradient of the objective jumps at `x0` (#670): the change of g_j
# across `x0` along coordinate j does not shrink with the step. Warns and returns their names.
function _wald_at_kink(grad, x0::Vector{Float64}, active_names, fallbacks; abs_step::Real, rel_step::Real)
    out = Symbol[]
    for j in eachindex(x0)
        h = max(float(abs_step), float(rel_step) * abs(x0[j]))
        d = map((h, h / 10)) do s
            e = s .* (eachindex(x0) .== j)
            grad(x0 .+ e)[j] - grad(x0 .- e)[j]
        end
        # a smooth gradient gives d[2] = d[1] / 10; 1e-6 is above the noise of the inner solves
        all(isfinite, d) && abs(d[2]) > max(0.3 * abs(d[1]), 1.0e-6) && push!(out, active_names[j])
    end
    isempty(out) ||
        @warn "Wald UQ: the gradient of the objective jumps at the estimate in parameter(s) $(join(out, ", ")), so the estimate is on a kink of the objective (a model with a Distributions.Laplace outcome). The objective has no Hessian there: the standard errors of these parameters depend on how the Hessian is computed (`hessian_backend`, finite-difference step) and are not valid, and those of correlated parameters are affected. Use $(fallbacks) for these parameters." parameters = out
    return out
end

# θ on the natural scale from the active transformed coordinates.
struct _ThetaFromActive{T, A, C, B, N, F}
    x_full::T
    active_idx::Vector{Int}
    axs_free::A
    θ_const_t::C
    axs_full::B
    free_names::N
    inv_transform::F
end
function (f::_ThetaFromActive)(x_active::AbstractVector)
    x_full = eltype(x_active).(f.x_full)
    x_full[f.active_idx] .= x_active
    return _theta_u_from_free_t(x_full, f.axs_free, f.θ_const_t, f.axs_full, f.free_names, f.inv_transform)
end

struct _WaldToNatural{E, F, N}
    fe::E
    θu_from_active::F
    x_i::Vector{Float64}
    active_idx::Vector{Int}
    free_names::N
end
function (f::_WaldToNatural)(x)
    f.x_i[f.active_idx] .= x
    return _natural_coords_from_free(f.fe, f.θu_from_active(x), f.x_i, f.free_names)[f.active_idx]
end
# loops over the draws, outside of the interpreted driver
function _wald_natural_draws(to_natural::F, draws_t) where {F}
    draws_n = Matrix{Float64}(undef, size(draws_t, 1), size(draws_t, 2))
    for i in axes(draws_t, 1)
        draws_n[i, :] .= to_natural(@view(draws_t[i, :]))
    end
    return draws_n
end
_wald_usable_rows(draws, n_draws) = [_wald_usable_draw_row(@view(draws[i, :]), n_draws) for i in axes(draws, 1)]

# Multivariate t draws on the natural scale from the Gaussian ones around `est_t`.
function _wald_t_draws(rng, est_t, draws_t, df, to_natural)
    rows = map(eachrow(draws_t)) do x
        to_natural(est_t .+ (x .- est_t) .* sqrt(df / rand(rng, Chisq(df))))
    end
    keep = filter(x -> _wald_usable_draw_row(x, length(rows)), rows)
    isempty(keep) && error("Wald natural-scale intervals unavailable: all t draws overflowed when mapped to the natural scale.")
    return Matrix{Float64}(permutedims(reduce(hcat, keep)))
end

# Shared Wald finalize tail: project the raw covariance to PSD, draw from the Gaussian
# approximation, map draws back to the natural scale, extend any stickbreak coordinates,
# and assemble the UQResult. `extra_diag` carries method-specific diagnostics (e.g.
# `approximation_method`) inserted between `vcov` and `pseudo_inverse`. The coordinates in
# `affected` (see `_wald_affected`) are NaN in the result.
function _finalize_wald_uqresult(
        fe, θ_hat_t, θ_hat_u, free_names, active_idx,
        active_names, active_kinds, θu_from_active, Vt_raw, backend_used, vcov,
        pseudo_inverse, n_draws, level, rng, method_sym, extra_diag, weighted::Bool = false;
        method = nothing, fit_constants = NamedTuple(), fit_bounds = nothing,
        affected::Vector{Int} = Int[], neg = nothing, bread = nothing, Vdet = nothing, df = nothing
    )
    Vt, vcov_diag = _project_psd_covariance(
        Vt_raw; fallbacks = _wald_fallback_methods(method_sym, weighted)
    )
    # the bound test scales with the standard error, also for the coordinates in `affected`
    se_bound = [sqrt(max(Vt[i, i], 0.0)) for i in axes(Vt, 1)]
    # Held at the estimate until they become NaN below: their spread has no meaning, and wide
    # draws would overflow and discard rows of the other coordinates.
    Vt[affected, :] .= 0
    Vt[:, affected] .= 0

    θ_coords_t = _coords_on_transformed_layout(fe, θ_hat_t, free_names; natural = false)
    θ_coords_u = _natural_coords_from_free(fe, θ_hat_u, θ_coords_t, free_names)
    est_t = θ_coords_t[active_idx]
    est_n = θ_coords_u[active_idx]

    draws_t = _sample_gaussian_draws(rng, est_t, Vt, n_draws)
    to_natural = _WaldToNatural(fe, θu_from_active, Vector{Float64}(θ_coords_t), active_idx, free_names)
    draws_n = _wald_natural_draws(to_natural, draws_t)

    # A Wald draw is Gaussian on the TRANSFORMED scale, so pushing it through the inverse
    # transform can overflow when a coordinate is weakly identified: `exp` of a wide
    # log-Cholesky draw is `Inf`, and `Inf - Inf` is `NaN`. Those rows used to flow straight into
    # the natural-scale covariance and quantiles, so `get_uq_vcov()` returned an all-NaN matrix
    # (its default is `scale = :natural`) and the intervals threw on quantiles of NaN. The
    # transformed-scale covariance is unaffected and stays exact; only the natural-scale
    # summaries drop the offending rows, and the count is reported so it cannot pass unnoticed.
    # `_wald_usable_draw_row` rejects rows that are merely too large to square, not just the
    # non-finite ones - see its definition for why an `isfinite` test alone was not enough.
    finite_rows = _wald_usable_rows(draws_n, n_draws)
    n_nonfinite = count(!, finite_rows)
    n_nonfinite == length(finite_rows) &&
        error(
        "Wald natural-scale summaries unavailable: all $(n_nonfinite) draws overflowed " *
            "when mapped to the natural scale, which means the estimate is only weakly " *
            "identified in at least one coordinate. The transformed-scale covariance is " *
            "still available via get_uq_vcov(uq; scale = :transformed)."
    )
    n_nonfinite > 0 &&
        @warn "Excluding non-finite Wald draws from the natural-scale summaries." n_nonfinite n_total = length(finite_rows)
    # `draws_n` itself is kept whole: `get_uq_draws` should report what was drawn, and a user
    # inspecting the draws should see the overflow rather than find rows silently missing.
    draws_n_fin = n_nonfinite > 0 ? draws_n[finite_rows, :] : draws_n

    # Closed forms replace the draw quantiles wherever they exist (#306): the transformed
    # interval is exactly `est ± z*SE`, and a monotone scalar transform carries those
    # endpoints to the natural scale exactly (quantiles are equivariant). `:identity`,
    # `:log` and `:logit` are all increasing, so the endpoints keep their order. Structured
    # blocks (cholesky/expm/dense lie/stickbreak/lograterows) have no per-coordinate map and
    # stay draw-based; structured RealLiePSDMatrix slots are `:lie_eigen`/`:identity` here.
    z = quantile(df === nothing ? Normal() : TDist(df), 1.0 - (1.0 - level) / 2)
    se_t = [sqrt(max(Vt[i, i], 0.0)) for i in axes(Vt, 1)]
    intervals_t = UQIntervals(level, est_t .- z .* se_t, est_t .+ z .* se_t)
    # Quantiles of t draws for the t intervals. The covariance keeps the Gaussian draws, because t
    # draws have a larger one.
    draws_q = df === nothing || all(_is_monotone_scalar_kind, active_kinds) ? draws_n_fin :
        _wald_t_draws(rng, est_t, draws_t, df, to_natural)
    intervals_n = _intervals_from_draws(draws_q, level)
    for j in eachindex(active_kinds)
        _is_monotone_scalar_kind(active_kinds[j]) || continue
        intervals_n.lower[j] = _scalar_inverse(active_kinds[j], intervals_t.lower[j])
        intervals_n.upper[j] = _scalar_inverse(active_kinds[j], intervals_t.upper[j])
    end

    ext = _extend_natural_stickbreak(
        fe, free_names, active_names, active_kinds,
        est_n, draws_n, intervals_n; active_idx = active_idx
    )
    names_n = ext !== nothing ? ext[1] : nothing
    est_n_use = ext !== nothing ? ext[2] : est_n
    draws_n_use = ext !== nothing ? ext[3] : draws_n
    intervals_n_use = ext === nothing ? intervals_n : df === nothing ? ext[4] :
        _extend_natural_stickbreak(fe, free_names, active_names, active_kinds, est_n, draws_q, intervals_n; active_idx = active_idx)[4]
    # Covariance from the finite rows only, of whatever the stickbreak extension produced.
    Vn_src = draws_n_use !== nothing ? draws_n_use : draws_n
    Vn_rows = _wald_usable_rows(Vn_src, n_draws)
    Vn_use = _cov_from_draws(all(Vn_rows) ? Vn_src : Vn_src[Vn_rows, :])
    Vn_use = _wald_closed_form_natural_vcov(Vn_use, est_t, Vt, active_kinds)
    # The sandwich SE of a collapsed variance stays of order 1 (curvature and scores vanish at the
    # same rate), so the check uses the bread as well, times the mean weight: a common factor of
    # the weights cancels in the sandwich.
    se_check = bread === nothing ? se_t :
        [j in affected ? 0.0 : max(se_t[j], sqrt(max(bread[j, j], 0.0))) for j in eachindex(se_t)]
    at_boundary = _wald_support_boundary!(Vn_use, se_check, active_kinds, active_names)
    undetermined = _wald_undetermined_cov!(Vn_use, intervals_n_use, fe, free_names, active_idx, active_names, est_t, est_n, (Vt, bread), Vdet, to_natural)
    at_bound = _wald_at_bound(fe, method, free_names, active_idx, active_names, est_t, se_bound, fit_constants, fit_bounds)
    # Fewer than two usable draws leaves the sampled moments undefined. The closed forms
    # above still fill the :identity and :log coordinates exactly; the rest would read as
    # zero uncertainty, which is a lack of samples, not certainty (#338).
    n_usable = count(Vn_rows)
    if n_usable < 2 && any(k -> !(k === :identity || _exp_rate(k) > 0), active_kinds)
        @warn "Wald natural-scale covariance built from $(n_usable) usable draw(s): sampled moments are undefined, so only :identity and :log coordinates carry an exact variance and the remaining entries are zero. Use n_draws >= 2."
    end

    if !isempty(affected)
        @warn "Wald UQ: the Hessian of the objective at the estimate is not positive definite (smallest eigenvalue $(round(neg.min_eig_rel; sigdigits = 3)) relative to the largest, after scaling), so the estimate is not an interior local minimum and no Wald standard error exists for $(join(active_names[affected], ", ")). Their standard errors, intervals and draws are set to NaN. Check that the fit converged, or use $(_wald_fallback_methods(method_sym, weighted)) for these parameters." parameters = active_names[affected]
        mask_n = _wald_affected_natural(affected, active_kinds, est_t, to_natural)
        if ext !== nothing
            # a derived last probability is undefined when one of its summands is
            est_mask = ifelse.(mask_n, NaN, est_n)
            mask_n = isnan.(_extend_natural_stickbreak(fe, free_names, active_names, active_kinds, est_mask, nothing, nothing; active_idx = active_idx)[2])
        end
        for (m, V, ints, draws) in (
                (affected, Vt, intervals_t, draws_t),
                (findall(mask_n), Vn_use, intervals_n_use, draws_n_use),
            )
            V[m, :] .= NaN
            V[:, m] .= NaN
            ints.lower[m] .= NaN
            ints.upper[m] .= NaN
            draws[:, m] .= NaN
        end
    end

    diag = merge(
        (;
            hessian_backend = backend_used,
            hessian_reduced = true,
            inactive_fixed_effects_held_constant = true,
            vcov = vcov,
        ),
        extra_diag,
        (;
            pseudo_inverse = pseudo_inverse,
            n_draws = n_draws,
            n_draws_nonfinite_natural = n_nonfinite,
            n_active_parameters = length(active_idx),
            coordinate_transforms = active_kinds,
            at_support_boundary = at_boundary,
            undetermined_covariance = undetermined,
            at_bound = at_bound,
            indefinite_parameters = active_names[affected],
        ),
        vcov_diag
    )

    return UQResult(
        :wald,
        method_sym,
        active_names,
        names_n,
        est_t,
        est_n_use,
        intervals_t,
        intervals_n_use,
        Vt,
        Vn_use,
        draws_t,
        draws_n_use,
        diag
    )
end

@inline function _is_re_laplace_family(method::FittingMethod)
    return method isa Union{Laplace, FOCEI}
end

# dm, ode_args, ode_kwargs: for the default (FOCEI unless an outcome needs Laplace).
function _resolve_wald_re_approx_method(
        source_method::FittingMethod;
        re_approx::Symbol,
        re_approx_method::Union{Nothing, FittingMethod},
        dm::DataModel, ode_args::Tuple = (), ode_kwargs::NamedTuple = NamedTuple()
    )
    if _is_re_laplace_family(source_method) || source_method isa GHQuadrature
        re_approx == :auto ||
            error("re_approx is only used for MCEM/SAEM Wald UQ results.")
        re_approx_method === nothing ||
            error("re_approx_method is only used for MCEM/SAEM Wald UQ results.")
        return source_method
    end

    if !(
            source_method isa _MCEMLike || source_method isa _SAEMLike ||
                uq_family(source_method) == :wald_re
        )
        error(
            "Wald UQ for random-effects models currently supports Laplace, FOCEI, MCEM, " *
                "SAEM, GHQuadrature, or a method with uq_family == :wald_re."
        )
    end

    if re_approx_method !== nothing
        _is_re_laplace_family(re_approx_method) ||
            error("re_approx_method must be a Laplace or FOCEI method instance.")
        return re_approx_method
    end

    re_approx == :auto &&
        return _default_re_approx(dm; ode_args = ode_args, ode_kwargs = ode_kwargs)
    re_approx == :focei && return FOCEI()
    re_approx == :laplace && return Laplace()
    error("For MCEM/SAEM Wald UQ, re_approx must be :auto, :focei or :laplace.")
end

# A `Distributions.Laplace` outcome has a kink at its location μ: the log-likelihood has no Hessian there, and
# elsewhere its Hessian holds nothing about μ. These outcomes enter the Hessian with their Fisher information
# instead, 1/b² for μ and for the scale b. `_wald_kink_rows`: the Laplace outcomes of individual `i` as
# (distribution, observation), including the observed components of a product, whose log-density is the sum over its
# components; `nothing` when the model fails to evaluate. `_wald_kink_term`: swaps their negative log-likelihood
# for a quadratic function with that Hessian at the estimate (distributions `rows0`).
# shortcut: a Laplace inside another distribution (truncated, censored, mixture, HMM) is not seen; needs its Fisher information
function _wald_kink_rows(dm::DataModel, i::Int, θu, η, cache::_LLCache)
    ds = Any[]
    _focei_collect_obs_dists!(ds, dm, i, θu, η isa Vector ? η[i] : η, cache) || return nothing
    obs = get_obs(get_series(get_individuals(dm)[i]))
    ys = [obs[c][r] for r in eachindex(get_obs_rows(get_row_groups(dm))[i]) for c in get_obs_cols(dm) if !_obs_is_missing(obs[c][r])]
    return [
        (p, v) for (d, y) in zip(ds, ys) for (p, v) in (d isa _UnivariateProduct ? zip(_outcome_parts(d), y) : ((d, y),))
            if p isa Distributions.Laplace && !ismissing(v)
    ]
end
function _wald_kink_term(dm::DataModel, inds, θu, η, cache::_LLCache, rows0)
    out = 0.0
    for i in inds
        isempty(rows0[i]) && continue
        rows = _wald_kink_rows(dm, i, θu, η, cache)
        rows === nothing && return Inf
        out += _ind_wv(dm, i) * sum(zip(rows, rows0[i])) do ((d, y), (d0, _))
            logpdf(d, y) + ((d.μ - d0.μ)^2 + (d.θ - d0.θ)^2) / (2 * d0.θ^2)
        end
    end
    return out
end

function _compute_uq_wald_no_re(
        res::FitResult;
        level::Float64,
        vcov::Symbol,
        pseudo_inverse::Bool,
        hessian_backend::Symbol,
        fd_abs_step::Real,
        fd_rel_step::Real,
        fd_max_tries::Int,
        n_draws::Int,
        constants::Union{Nothing, NamedTuple},
        penalty::Union{Nothing, NamedTuple},
        ode_args::Union{Nothing, Tuple},
        ode_kwargs::Union{Nothing, NamedTuple},
        serialization::Union{Nothing, SciMLBase.EnsembleAlgorithm},
        rng::AbstractRNG
    )
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; pass store_data_model=true when fitting, or pass the DataModel to compute_uq via its `dm` keyword.")
    method = get_method(res)
    is_pooled = method isa Pooled || method isa PooledMap
    (method isa MLE || method isa MAP || is_pooled || uq_family(method) == :wald_no_re) ||
        error(
        "This Wald path supports MLE, MAP, Pooled, PooledMap, or a method with " *
            "uq_family == :wald_no_re."
    )
    if is_pooled
        wk = get_notes(res).weakly_identified
        isempty(wk) ||
            @warn "Pooled Wald UQ: weakly identified parameter(s) $(join(wk, ", ")) may " *
            "produce a near-singular Hessian. Consider pseudo_inverse=true or " *
            "fixing them via constants."
    end

    constants_use = _resolve_fit_kw(res, constants, :constants, NamedTuple())
    penalty_use = _resolve_fit_kw(res, penalty, :penalty, NamedTuple())
    ode_args_use = _resolve_fit_kw(res, ode_args, :ode_args, ())
    ode_kwargs_use = _resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple())
    # The fitting objective included `extra_objective`; a covariance built without it
    # inverts a different Hessian (#331).
    extra_use = _fit_kw(res, :extra_objective, nothing)
    serialization_use = _resolve_fit_kw(
        res, serialization, :serialization, EnsembleSerial()
    )

    fe = get_fixed(get_model(dm))
    free_names = _free_fixed_names(fe, constants_use)
    isempty(free_names) &&
        error("No free fixed effects are available for UQ after applying constants.")

    active_mask = _active_mask_for_free(fe, free_names)
    active_idx = findall(identity, active_mask)
    isempty(active_idx) &&
        error("No UQ-eligible fixed-effect coordinates found. Mark parameters with calculate_se=true and ensure they are not fixed via constants.")
    _info_conditional_se(fe, free_names, "wald")

    free_flat_names = _flat_names_for_free(fe, free_names)
    active_names = free_flat_names[active_idx]
    active_kinds = _natural_kinds_for_free(fe, free_names)[active_idx]

    θ_hat_u = get_params(res; scale = :untransformed)
    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ_hat_t = transform(θ_hat_u)

    θ_const_u = deepcopy(θ_hat_u)
    _apply_constants!(θ_const_u, constants_use)
    θ_const_t = transform(θ_const_u)

    θ_hat_free_t = θ_hat_t[free_names]
    axs_free = getaxes(θ_hat_free_t)
    axs_full = getaxes(θ_const_t)

    xhat_full = Float64.(collect(θ_hat_free_t))
    xhat_active = xhat_full[active_idx]
    ll_cache = _build_ll_cache_uq(dm, ode_args_use, ode_kwargs_use, serialization_use)
    use_penalty = !isempty(keys(penalty_use))
    use_prior = method isa MAP || method isa PooledMap
    # Pooled: η is the plug-in value of the RE distributions — a function of θ that
    # must be recomputed inside the objective so the Hessian carries the chain rule.
    pooled_strategies = is_pooled ? get_result(res).strategies : nothing
    pooled_layout = is_pooled ? _pooled_eta_layout(dm) : nothing
    eta_for = function (θu)
        is_pooled || return ComponentArray()
        return _compute_pooled_etas(dm, θu, pooled_strategies, pooled_layout)
    end

    function _θu_from_active(x_active::AbstractVector)
        T = eltype(x_active)
        x_full = T.(xhat_full)
        x_full[active_idx] .= x_active
        return _theta_u_from_free_t(
            x_full, axs_free, θ_const_t, axs_full, free_names, inv_transform
        )
    end

    function obj_active(x_active::AbstractVector)
        θu = _θu_from_active(x_active)
        η = try
            eta_for(θu)
        catch
            return Inf
        end
        ll = loglikelihood(dm, θu, η; cache = ll_cache, serialization = serialization_use)
        ll == -Inf && return Inf

        obj = -ll
        if use_prior
            lp = logprior(fe, θu)
            lp == -Inf && return Inf
            obj += -lp
        end
        use_penalty && (obj += _penalty_value(θu, penalty_use))
        extra_use === nothing || (obj += extra_use(θu))
        return obj
    end

    ll_cache_local = ll_cache isa Vector ? ll_cache[1] : ll_cache
    θ_eta(x) = (θu = _symmetrize_psd_params(_θu_from_active(x), fe); (θu, eta_for(θu)))
    kink_rows = let (θu, η) = θ_eta(xhat_active)
        map(eachindex(get_individuals(dm))) do i
            r = iszero(_ind_wv(dm, i)) ? nothing : _wald_kink_rows(dm, i, θu, η, ll_cache_local)
            r === nothing ? Tuple{Any, Any}[] : r
        end
    end
    kinked = any(!isempty, kink_rows)
    # the objective `obj` of the individuals `inds` for its Hessian
    function smooth(obj, inds)
        kinked || return obj
        return function (x)
            v = obj(x)
            return isfinite(v) ? v + _wald_kink_term(dm, inds, θ_eta(x)..., ll_cache_local, kink_rows) : v
        end
    end
    kinked && vcov !== :hessian &&
        @warn "Wald UQ: with a Distributions.Laplace outcome, vcov = :$(vcov) allows for correlation within individuals, but still assumes that the errors are Laplace distributed: their density at zero enters the Hessian."

    H_active, backend_used = _hessian_from_objective(
        smooth(obj_active, eachindex(kink_rows)), xhat_active;
        backend = hessian_backend,
        fd_abs_step = fd_abs_step,
        fd_rel_step = fd_rel_step,
        fd_max_tries = fd_max_tries
    )
    H_active = 0.5 .* (H_active .+ H_active')
    # `pinv` of a non-finite matrix returns all-NaN without throwing, so without this the caller
    # gets NaN standard errors and no explanation. Same principle as rejecting a jitter-only
    # definite Hessian: report that the covariance is unavailable rather than fabricate one.
    all(isfinite, H_active) ||
        error(
        "Wald covariance unavailable: the objective Hessian at the estimate is not " *
            "finite (backend $(backend_used)). The fit is at a point where the marginal " *
            "is not differentiable - typically a degenerate random-effect covariance or an " *
            "unconverged fit. Check the fit converged, or use " *
            _wald_fallback_methods(_method_symbol(method), _has_likelihood_weights(dm)) * "."
    )

    unit_free = _wald_unit_free(fe, free_names)[active_idx]
    bread, neg = _wald_bread_split(H_active, pseudo_inverse, active_names, unit_free)
    affected = _wald_affected(bread, neg)

    meat_diag = NamedTuple()
    Vdet = nothing     # :cr2 and :cr3 give no value where the data leave a covariance entry open
    Vt_raw = if vcov == :hessian
        Vdet = _wald_determined_vcov(H_active, nothing, unit_free)
        copy(bread)
    elseif vcov == :sandwich || vcov in _WALD_CR
        G = zeros(Float64, length(active_idx), length(get_individuals(dm)))
        Hs = Matrix{Float64}[]
        vcov in _WALD_CR && _wald_check_cr(vcov, length(get_individuals(dm)), neg)
        for i in eachindex(get_individuals(dm))
            iszero(_ind_weight(dm, i)) && continue   # as in the fit: the score may not be finite
            ind_i = view(get_individuals(dm), i:i)
            layout_i = is_pooled ? _pooled_ind_layout(pooled_layout, i) : nothing
            obj_i = function (x_active::AbstractVector)
                θu = _symmetrize_psd_params(_θu_from_active(x_active), fe)
                η_i = try
                    is_pooled ?
                        only(_compute_pooled_etas(dm, θu, pooled_strategies, layout_i, nothing, ind_i)) :
                        ComponentArray()
                catch err
                    _is_numeric_error(err) || rethrow()
                    return Inf
                end
                ll_i = _loglikelihood_individual(dm, i, θu, η_i, ll_cache_local)
                return -ll_i   # Float64(::Dual) would throw and force finite differences
            end
            g = _gradient_from_objective(
                obj_i, xhat_active;
                fd_abs_step = fd_abs_step,
                fd_rel_step = fd_rel_step,
                fd_max_tries = fd_max_tries
            )
            G[:, i] .= _ind_weight(dm, i) .* g
            vcov in _WALD_CR && push!(
                Hs, first(
                    _hessian_from_objective(
                        smooth(obj_i, i:i), xhat_active; backend = hessian_backend, fd_abs_step = fd_abs_step,
                        fd_rel_step = fd_rel_step, fd_max_tries = fd_max_tries
                    )
                )
            )
        end
        B = G * G'
        meat_diag = _wald_meat_diag(
            B, H_active, length(get_individuals(dm)), _has_likelihood_weights(dm); leverage = vcov in _WALD_CR
        )
        affected = _wald_affected(bread, neg, B)
        if vcov in _WALD_CR
            V, cr_diag = _wald_leverage_sandwich(G, Hs, vcov)
            meat_diag = merge(meat_diag, cr_diag)
            V
        else
            Vdet = _wald_determined_vcov(H_active, G, unit_free)
            _wald_sandwich(bread, G, H_active, unit_free)
        end
    else
        error("Unsupported vcov=$(vcov). Use :hessian, :sandwich, :cr2 or :cr3.")
    end

    return _finalize_wald_uqresult(
        fe, θ_hat_t, θ_hat_u, free_names, active_idx,
        active_names, active_kinds, _θu_from_active, Vt_raw, backend_used, vcov,
        pseudo_inverse, n_draws, level, rng, _method_symbol(method), meat_diag,
        _has_likelihood_weights(dm); method = method,
        fit_constants = _fit_kw(res, :constants, NamedTuple()),
        fit_bounds = _fit_kw(res, :fit_bounds, nothing), affected = affected, bread = _mean_weight(dm) .* bread, neg = neg,
        Vdet = Vdet, df = get(meat_diag, :df, nothing)
    )
end

# #683: fits stop the inner Newton solve at a step of 1e-8; differencing gradients would divide
# that mode error by the FD step, so the Hessian's gradients solve to 1e-12.
_wald_tight_inner(io::LaplaceInnerOptions) = io.optimizer isa NewtonInner && io.optimizer.x_abstol > 1.0e-12 ?
    LaplaceInnerOptions(_with_x_abstol(io.optimizer, 1.0e-12), io.kwargs, io.adtype, io.grad_tol) : io
_with_x_abstol(n::NewtonInner, x::Float64) =
    NewtonInner(n.max_dim, n.maxiters, n.g_abstol, n.alpha_min, n.curvature, x, n.globalization)

function _compute_uq_wald_re(
        res::FitResult;
        level::Float64,
        vcov::Symbol,
        re_approx::Symbol,
        re_approx_method::Union{Nothing, FittingMethod},
        pseudo_inverse::Bool,
        hessian_backend::Symbol,
        fd_abs_step::Real,
        fd_rel_step::Real,
        fd_max_tries::Int,
        n_draws::Int,
        constants::Union{Nothing, NamedTuple},
        constants_re::Union{Nothing, NamedTuple},
        penalty::Union{Nothing, NamedTuple},
        ode_args::Union{Nothing, Tuple},
        ode_kwargs::Union{Nothing, NamedTuple},
        serialization::Union{Nothing, SciMLBase.EnsembleAlgorithm},
        rng::AbstractRNG
    )
    dm_fit = get_data_model(res)
    dm_fit === nothing &&
        error("This fit result does not store a DataModel; pass store_data_model=true when fitting, or pass the DataModel to compute_uq via its `dm` keyword.")
    source_method = get_method(res)

    constants_use = _resolve_fit_kw(res, constants, :constants, NamedTuple())
    constants_re_use = _resolve_fit_kw(res, constants_re, :constants_re, NamedTuple())
    penalty_use = _resolve_fit_kw(res, penalty, :penalty, NamedTuple())
    ode_args_use = _resolve_fit_kw(res, ode_args, :ode_args, ())
    ode_kwargs_use = _resolve_fit_kw(res, ode_kwargs, :ode_kwargs, NamedTuple())
    approx_method = _resolve_wald_re_approx_method(
        source_method;
        re_approx = re_approx,
        re_approx_method = re_approx_method,
        dm = dm_fit, ode_args = ode_args_use, ode_kwargs = ode_kwargs_use
    )
    # FOCEI: differentiate the same Fisher-information Laplace objective the
    # optimizer minimized (NONMEM-style FOCEI vcov); otherwise exact inner Hessian.
    hmode_use = approx_method isa FOCEI ? _FOCEIHess(approx_method.interaction) :
        _ExactHess()
    dm = _cells_or_persons(
        dm_fit, approx_method isa GHQuadrature ? nothing : hmode_use, constants_re_use, vcov !== :hessian
    )
    # see the no-RE path (#331); SAEMMAP/MCEMMAP add the log-prior (posterior-mode curvature)
    extra_use = _is_em_map(source_method) ?
        _combine_add_terms(_MAPTerm(_em_priors(get_fixed(get_model(dm)), constants_use)), _fit_kw(res, :extra_objective, nothing)) :
        _fit_kw(res, :extra_objective, nothing)
    # Force SERIAL evaluation of the random-effects Laplace objective (EB solve + inner
    # logdet/Hessian) used to build the covariance. The threaded per-batch inner Hessian
    # is non-deterministic run-to-run (it produces a varying Wald covariance) — the
    # optimizer-driven fit masks this, but UQ reports the covariance directly. Wald UQ is
    # a one-shot post-fit step, so serial is an acceptable cost for a reproducible, correct
    # covariance. (The MLE/MAP/Pooled Wald path is unaffected — it has no inner Laplace
    # Hessian — so it keeps the caller's serialization.)
    serialization_use = SciMLBase.EnsembleSerial()

    fe = get_fixed(get_model(dm))
    free_names = _free_fixed_names(fe, constants_use)
    isempty(free_names) &&
        error("No free fixed effects are available for UQ after applying constants.")

    θ_hat_u = get_params(res; scale = :untransformed)
    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)
    θ_hat_t = transform(θ_hat_u)

    # A coordinate at a limit of its scale (`at_limit` of an SAEM or MCEM fit) has no curvature in it and is held there.
    active_mask = _active_mask_for_free(fe, free_names) .& isfinite.(collect(θ_hat_t[free_names]))
    active_idx = findall(identity, active_mask)
    isempty(active_idx) &&
        error("No UQ-eligible fixed-effect coordinates found. Mark parameters with calculate_se=true and ensure they are not fixed via constants.")
    _info_conditional_se(fe, free_names, "wald")

    free_flat_names = _flat_names_for_free(fe, free_names)
    active_names = free_flat_names[active_idx]
    active_kinds = _natural_kinds_for_free(fe, free_names)[active_idx]

    θ_const_u = deepcopy(θ_hat_u)
    _apply_constants!(θ_const_u, constants_use)
    θ_const_t = transform(θ_const_u)

    θ_hat_free_t = θ_hat_t[free_names]
    axs_free = getaxes(θ_hat_free_t)
    axs_full = getaxes(θ_const_t)
    xhat_full = Float64.(collect(θ_hat_free_t))
    xhat_active = xhat_full[active_idx]

    _, batch_infos, const_cache = _build_re_chart_batch_infos(dm, constants_re_use; logs = !(approx_method isa GHQuadrature))
    ebe_cache = _init_laplace_eval_cache(length(batch_infos), Float64)
    cache_opts = LaplaceCacheOptions(0.0)
    use_penalty = !isempty(keys(penalty_use))
    ll_cache = _with_foce(
        _build_ll_cache_uq(dm, ode_args_use, ode_kwargs_use, serialization_use),
        _foce_of(hmode_use)
    )
    seed = rand(rng, UInt64)

    _θu_from_active = _ThetaFromActive(xhat_full, active_idx, axs_free, θ_const_t, axs_full, free_names, inv_transform)

    lou = _louis_for_uq(
        res, source_method, re_approx, re_approx_method, constants, constants_re,
        free_flat_names
    )
    A = lou === nothing ? nothing : lou.A[active_idx, active_idx]
    if A !== nothing
        # deterministic terms of the Wald objective (no priors there)
        if use_penalty || extra_use !== nothing
            A = A .+ _louis_offset(_θu_from_active, xhat_active, penalty_use, extra_use)
        end
        all(isfinite, A) ||
            error("Wald covariance unavailable: the stored Louis information is not finite.")
        # the fit tests A alone, and only without penalty and extra_objective (#584)
        lou_status = _louis_check(A)
        if lou_status !== :ok
            @warn "Louis information unavailable for this fit ($(lou_status)); Wald UQ uses the FOCEI/Laplace marginal Hessian instead." status = lou_status
            A = nothing
        end
    end
    # Louis information rejected for its Monte Carlo error or by the curvature check: used again
    # below when the marginal Hessian is not positive definite (#584)
    lou_mc = nothing
    if A !== nothing
        # Monte Carlo error of the SEs of the matrix inverted here (segments shifted by the same
        # deterministic penalty/extra_objective Hessian)
        Aseg = hasproperty(lou, :A_segments) ? lou.A_segments : nothing
        mc = Aseg === nothing ? nothing :
            _louis_se_mc(A, Aseg[active_idx, active_idx, :] .+ (A .- lou.A[active_idx, active_idx]))
        mc_rel = mc === nothing ? nothing : mc.se_mc_rel
        if mc_rel !== nothing && maximum(mc_rel) > _LOUIS_MC_RTOL
            big = findall(>(_LOUIS_MC_RTOL), mc_rel)
            lst = join(["$(active_names[k]) $(round(100 * mc_rel[k]; digits = 1)) %" for k in big], ", ")
            lou_mc = (; A = A, mc_rel = mc_rel, msg = "Louis standard errors carry an estimated relative Monte Carlo error above $(round(Int, 100 * _LOUIS_MC_RTOL)) % ($lst)")
            A = nothing
        elseif mc !== nothing
            off = _louis_curvature_rejects(lou, mc.V)
            if !isempty(off)
                lou_mc = (; A = A, mc_rel = mc_rel, msg = "Louis standard errors differ from the curvature of the Laplace marginal likelihood by more than $(round(Int, 100 * _LOUIS_CURVATURE_TOL)) % ($(join(active_names[off], ", "))), which points to Monte Carlo error")
                A = nothing
            end
        end
    end
    function louis_result(A, mc_rel)
        weighted = _has_likelihood_weights(dm)
        meat_diag = (; louis_se_mc_rel = mc_rel)
        Vt_raw = if vcov == :hessian
            _wald_bread(0.5 .* (A .+ A'), pseudo_inverse, active_names)
        else
            B = lou.B[active_idx, active_idx]
            bread = _wald_bread(A, pseudo_inverse, active_names; symmetrize = false)
            meat_diag = merge(meat_diag, _wald_meat_diag(B, A, length(batch_infos), weighted))
            M = bread * B * bread'
            Matrix{Float64}(0.5 .* (M .+ M'))
        end
        return _finalize_wald_uqresult(
            fe, θ_hat_t, θ_hat_u, free_names, active_idx,
            active_names, active_kinds, _θu_from_active, Vt_raw, :louis, vcov,
            pseudo_inverse, n_draws, level, rng, _method_symbol(source_method),
            merge((; approximation_method = :louis), meat_diag), weighted;
            method = source_method, fit_constants = _fit_kw(res, :constants, NamedTuple()),
            fit_bounds = _fit_kw(res, :fit_bounds, nothing)
        )
    end
    A === nothing || return louis_result(A, mc_rel)

    function obj_active(x_active::AbstractVector)
        θu = _θu_from_active(x_active)

        obj = if approx_method isa GHQuadrature
            ll_cache_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
            total = 0.0
            for info in batch_infos
                iszero(_batch_weight(dm, get_inds(info))) && continue
                bll = _ghq_batch_ll(
                    dm, info,
                    _symmetrize_psd_params(θu, fe),
                    const_cache, ll_cache_local, approx_method.level;
                    inner = _ghq_inner_kwargs(approx_method, dm),
                    scale = _ghq_scale_kwargs(approx_method)
                )
                bll == -Inf && return Inf
                total += _batch_weight(dm, get_inds(info)) * bll
            end
            -total
        else
            _laplace_objective_only(
                dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
                inner = approx_method.inner,
                hessian = approx_method.hessian,
                cache_opts = cache_opts,
                multistart = approx_method.multistart,
                rng = Random.Xoshiro(seed),
                serialization = serialization_use,
                hmode = hmode_use
            )
        end
        obj == Inf && return Inf

        use_penalty && (obj += _penalty_value(θu, penalty_use))
        extra_use === nothing || (obj += extra_use(θu))
        return obj
    end

    # Laplace/FOCEI: the objective re-solves the modes b* in Float64, so AD through it is
    # only the partial derivative at fixed b*; the Hessian comes from the analytic gradient
    # (with the implicit db*/dθ term) instead.
    inner_fd = approx_method isa GHQuadrature ? nothing : _wald_tight_inner(approx_method.inner)
    grad_active = approx_method isa GHQuadrature ? nothing : function (x_active; keep_hess = false)
            θu = _θu_from_active(x_active)
            obj, g, _ = _laplace_objective_and_grad(
                dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
                inner = inner_fd,
                hessian = approx_method.hessian,
                cache_opts = cache_opts,
                multistart = approx_method.multistart,
                rng = Random.Xoshiro(seed),
                serialization = serialization_use,
                hmode = hmode_use,
                keep_hess = keep_hess
            )
            isfinite(obj) || return fill(NaN, length(x_active))
            g_u = collect(g)
            axs = getaxes(θu)
            use_penalty && (
                g_u .+= ForwardDiff.gradient(
                    v -> _penalty_value(ComponentArray(v, axs), penalty_use), collect(θu)
                )
            )
            extra_use === nothing || (
                g_u .+= ForwardDiff.gradient(
                    v -> extra_use(ComponentArray(v, axs)), collect(θu)
                )
            )
            J = ForwardDiff.jacobian(_CollectTheta(_θu_from_active), x_active)
            return J' * g_u
    end
    hess_extra = use_penalty || extra_use !== nothing ?
        θu -> (use_penalty ? _penalty_value(θu, penalty_use) : 0.0) + (extra_use === nothing ? 0.0 : extra_use(θu)) :
        nothing
    function hess_active(x_active)
        grad_active(x_active; keep_hess = true)
        return _laplace_outer_hess(
            hess_extra, _θu_from_active, x_active, dm, batch_infos, const_cache, ll_cache, ebe_cache;
            serialization = serialization_use, hmode = hmode_use
        )
    end
    # #670: only a Distributions.Laplace outcome is checked for a kink at the estimate
    kinked = _any_nonsmooth_outcome(dm, batch_infos, _θu_from_active(xhat_active), const_cache, ll_cache)
    hess_backend_use = if hessian_backend != :auto
        hessian_backend
    elseif approx_method isa GHQuadrature
        :forwarddiff
    else
        # the exact Hessian has no term for `re_correlation`
        kinked || _re_corr(dm) !== nothing ? :fd_gradient : :ad_gradient
    end
    H_active, backend_used = _hessian_from_objective(
        obj_active, xhat_active;
        backend = hess_backend_use,
        fd_abs_step = fd_abs_step,
        fd_rel_step = fd_rel_step,
        fd_max_tries = fd_max_tries,
        grad = grad_active,
        hess = hess_active
    )
    backend_used === :ad_gradient && (fd_abs_step, fd_rel_step, fd_max_tries) != (1.0e-4, 1.0e-3, 8) &&
        @warn "fd_abs_step, fd_rel_step and fd_max_tries were not used: the Hessian is exact. Pass hessian_backend = :fd_gradient for finite differences."
    H_active = 0.5 .* (H_active .+ H_active')
    if lou_mc !== nothing
        # An indefinite marginal Hessian would give NaN (#602), a singular one no inverse. Also a
        # negative eigenvalue within noise keeps Louis: its SEs would be set by that noise.
        H_status = _louis_check(H_active)
        if H_status !== :ok
            H_msg = H_status === :indefinite ? "not positive definite" : "numerically singular"
            @warn "$(lou_mc.msg). The marginal Hessian is $(H_msg) at the estimate, so Wald UQ keeps the Louis information. Refit with a larger `louis_draws`." status = :monte_carlo_error
            return louis_result(lou_mc.A, lou_mc.mc_rel)
        end
        @warn "$(lou_mc.msg); Wald UQ uses the FOCEI/Laplace marginal Hessian instead. Refit with a larger `louis_draws` to use the Louis information." status = :monte_carlo_error
    end

    at_kink = kinked ? _wald_at_kink(
            grad_active === nothing ? (x -> ForwardDiff.gradient(obj_active, x)) : grad_active,
            xhat_active, active_names,
            _wald_fallback_methods(_method_symbol(source_method), _has_likelihood_weights(dm));
            abs_step = fd_abs_step, rel_step = fd_rel_step
        ) : Symbol[]

    unit_free = _wald_unit_free(fe, free_names)[active_idx]
    bread, neg = _wald_bread_split(H_active, pseudo_inverse, active_names, unit_free)
    affected = _wald_affected(bread, neg)

    meat_diag = NamedTuple()
    Vdet = nothing     # :cr2 and :cr3 give no value where the data leave a covariance entry open
    Vt_raw = if vcov == :hessian
        Vdet = _wald_determined_vcov(H_active, nothing, unit_free)
        copy(bread)
    elseif vcov == :sandwich || vcov in _WALD_CR
        G = zeros(Float64, length(active_idx), length(batch_infos))
        Hs = Matrix{Float64}[]
        vcov in _WALD_CR && _wald_check_cr(vcov, length(batch_infos), neg)
        for (bi, info) in enumerate(batch_infos)
            iszero(_batch_weight(dm, get_inds(info))) && continue
            info_single = REBatchInfo[info]
            ebe_cache_i = _init_laplace_eval_cache(1, Float64)
            seed_i = seed + UInt64(bi)
            obj_b = function (x_active::AbstractVector)
                θu = _θu_from_active(x_active)
                obj_bi = if approx_method isa GHQuadrature
                    ll_cache_local = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
                    bll = _ghq_batch_ll(
                        dm, info_single[1],
                        _symmetrize_psd_params(θu, fe),
                        const_cache, ll_cache_local, approx_method.level;
                        inner = _ghq_inner_kwargs(approx_method, dm),
                        scale = _ghq_scale_kwargs(approx_method)
                    )
                    # The Laplace branch below is already weighted per batch.
                    bll == -Inf ? Inf : -_batch_weight(dm, get_inds(info)) * bll
                else
                    _laplace_objective_only(
                        dm, info_single, θu, const_cache, ll_cache, ebe_cache_i;
                        inner = approx_method.inner,
                        hessian = approx_method.hessian,
                        cache_opts = cache_opts,
                        multistart = approx_method.multistart,
                        rng = Random.Xoshiro(seed_i),
                        serialization = serialization_use,
                        hmode = hmode_use
                    )
                end
                return obj_bi   # Float64(::Dual) would throw in the batch Hessian
            end
            # per-batch score by AD for Laplace/FOCEI; finite differences only for GHQ
            function grad_b(x_active; keep_hess = false)
                _, g_b, _ = _laplace_objective_and_grad(
                    dm, info_single, _θu_from_active(x_active), const_cache, ll_cache, ebe_cache_i;
                    inner = inner_fd,
                    hessian = approx_method.hessian,
                    cache_opts = cache_opts,
                    multistart = approx_method.multistart,
                    rng = Random.Xoshiro(seed_i),
                    serialization = serialization_use,
                    hmode = hmode_use,
                    keep_hess = keep_hess
                )
                J_b = ForwardDiff.jacobian(_CollectTheta(_θu_from_active), x_active)
                return J_b' * collect(g_b)
            end
            g = if approx_method isa GHQuadrature
                _gradient_fd_from_obj(
                    obj_b, xhat_active;
                    abs_step = fd_abs_step,
                    rel_step = fd_rel_step,
                    max_tries = fd_max_tries
                )
            else
                grad_b(xhat_active)
            end
            G[:, bi] .= g
            vcov in _WALD_CR || continue
            function hess_b(x_active)
                grad_b(x_active; keep_hess = true)
                return _laplace_outer_hess(
                    nothing, _θu_from_active, x_active, dm, info_single, const_cache, ll_cache, ebe_cache_i;
                    serialization = serialization_use, hmode = hmode_use
                )
            end
            H_b, _ = _hessian_from_objective(
                obj_b, xhat_active;
                backend = hess_backend_use, fd_abs_step = fd_abs_step, fd_rel_step = fd_rel_step,
                fd_max_tries = fd_max_tries, grad = approx_method isa GHQuadrature ? nothing : grad_b,
                hess = hess_b
            )
            push!(Hs, H_b)
        end
        B = G * G'
        meat_diag = _wald_meat_diag(
            B, H_active, length(batch_infos), _has_likelihood_weights(dm); leverage = vcov in _WALD_CR
        )
        affected = _wald_affected(bread, neg, B)
        if vcov in _WALD_CR
            V, cr_diag = _wald_leverage_sandwich(G, Hs, vcov)
            meat_diag = merge(meat_diag, cr_diag)
            V
        else
            Vdet = _wald_determined_vcov(H_active, G, unit_free)
            _wald_sandwich(bread, G, H_active, unit_free)
        end
    else
        error("Unsupported vcov=$(vcov). Use :hessian, :sandwich, :cr2 or :cr3.")
    end

    return _finalize_wald_uqresult(
        fe, θ_hat_t, θ_hat_u, free_names, active_idx,
        active_names, active_kinds, _θu_from_active, Vt_raw, backend_used, vcov,
        pseudo_inverse, n_draws, level, rng, _method_symbol(source_method),
        merge((; approximation_method = _method_symbol(approx_method), at_kink = at_kink), meat_diag),
        _has_likelihood_weights(dm); method = source_method,
        fit_constants = _fit_kw(res, :constants, NamedTuple()),
        fit_bounds = _fit_kw(res, :fit_bounds, nothing), affected = affected, bread = _marginal_weight(dm) .* bread, neg = neg,
        Vdet = Vdet, df = get(meat_diag, :df, nothing)
    )
end
