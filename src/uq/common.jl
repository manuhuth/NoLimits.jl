export compute_uq

using ForwardDiff
using LinearAlgebra
using Random
using Statistics

@inline function _method_symbol(method::FittingMethod)
    method isa MLE && return :mle
    method isa MAP && return :map
    method isa MCMC && return :mcmc
    method isa VI && return :vi
    method isa Laplace && return :laplace
    method isa MCEM && return :mcem
    method isa SAEM && return :saem
    return Symbol(lowercase(string(nameof(typeof(method)))))
end

# Which UQ backends can actually replace Wald for a fit produced by `method_sym`. Profile
# UQ is restricted to MLE/MAP/Laplace/GHQuadrature, so recommending it to an MCEM or SAEM
# user sends them into an error instead of an alternative.
@inline function _wald_fallback_methods(method_sym::Symbol, weighted::Bool = false)
    weighted && return "method = :mcmc_refit (batch `weights` only; MCMC rejects `likelihood_weights`)"
    return method_sym in (:mle, :map, :laplace, :ghquadrature) ?
        "method = :profile / :mcmc_refit" : "method = :mcmc_refit"
end

# UQ backends that remain valid for a weighted DataModel (#437). MCMC rejects
# `likelihood_weights`, so the MCMC-based backends apply to batch `weights` only.
const _WEIGHTED_UQ_OPTIONS = "method = :wald with vcov = :sandwich (vcov = :auto selects it), " *
    "or, for batch `weights` only, method = :mcmc_refit (or :chain for an MCMC, VI or BayesVEM fit)"

# With weights the information identity fails (the score covariance scales with w^2, the
# Hessian with w), so the inverse Hessian and the profile cutoff built on it are invalid.
function _weighted_uq_error(what::AbstractString)
    return ArgumentError(
        "$(what) is not available for a DataModel with `weights` or `likelihood_weights`: the inverse " *
            "Hessian of a weighted objective is not a valid covariance, and the profile " *
            "likelihood-ratio cutoff relies on it. Use " * _WEIGHTED_UQ_OPTIONS * "."
    )
end

function _validate_level(level::Real)
    (0.0 < level < 1.0) || error("UQ level must be strictly between 0 and 1. Got $(level).")
    return Float64(level)
end

# Interval aliases accepted per backend. Each backend implements exactly one interval type,
# so the aliases are synonyms; validation happens after backend resolution because the same
# symbol can be valid for one backend and meaningless for another (#239).
const _UQ_BACKEND_INTERVALS = (
    wald = (:auto, :wald, :normal),
    chain = (:auto, :equaltail, :chain),
    importance = (:auto, :equaltail, :chain),
    mcmc_refit = (:auto, :equaltail, :chain),
    profile = (:auto, :profile),
)

function _validate_uq_interval(backend::Symbol, interval::Symbol)
    allowed = get(_UQ_BACKEND_INTERVALS, backend, nothing)
    allowed === nothing && return interval
    interval in allowed && return interval
    return error(
        "interval=:$(interval) is not available for the :$(backend) UQ backend. " *
            "Valid intervals for :$(backend) are $(allowed). Interval types are " *
            "backend-specific: :wald/:normal need method=:wald, :equaltail/:chain need " *
            "method=:chain, :importance or :mcmc_refit, and :profile needs method=:profile."
    )
end

# Boundary/malformed UQ options used to be accepted silently and either changed the
# numerical scheme or were clamped without notice (#211).
function _validate_uq_options(
        res::FitResult; fd_abs_step, fd_rel_step,
        fd_max_tries, mcmc_warmup, mcmc_draws, constants, profile_max_iter,
        profile_ftol_abs, profile_scan_width, penalty = nothing
    )
    for (name, v) in (
            ("fd_abs_step", fd_abs_step), ("fd_rel_step", fd_rel_step),
            ("profile_ftol_abs", profile_ftol_abs),
            ("profile_scan_width", something(profile_scan_width, 1.0)),
        )
        (v isa Real && isfinite(v) && v > 0) ||
            error("$(name) must be finite and > 0. Got $(v).")
    end
    fd_max_tries >= 1 || error("fd_max_tries must be >= 1. Got $(fd_max_tries).")
    profile_max_iter >= 1 ||
        error("profile_max_iter must be >= 1. Got $(profile_max_iter).")
    mcmc_warmup === nothing || mcmc_warmup >= 0 ||
        error("mcmc_warmup must be >= 0. Got $(mcmc_warmup).")
    mcmc_draws === nothing || mcmc_draws >= 1 ||
        error("mcmc_draws must be >= 1. Got $(mcmc_draws).")
    constants === nothing && penalty === nothing && return nothing
    dm = get_data_model(res)
    dm === nothing && return nothing
    fe = get_fixed(get_model(dm))
    _rethrow_as_argerror("compute_uq") do
        _validate_constants_penalty(
            fe, something(constants, NamedTuple()), something(penalty, NamedTuple())
        )
    end
    return nothing
end

# Resolve a UQ fit keyword: use the caller override when given, else the stored fit value.
@inline function _resolve_fit_kw(res::FitResult, val, key::Symbol, default)
    return val === nothing ? _fit_kw(res, key, default) : val
end

# Map each fixed-effect name to its transform spec.
function _spec_map(fe::FixedEffects)
    all_names = get_names(fe)
    specs = get_transforms(fe).forward.specs
    spec_map = Dict{Symbol, TransformSpec}()
    for i in eachindex(all_names)
        spec_map[all_names[i]] = specs[i]
    end
    return spec_map
end

function _free_fixed_names(fe::FixedEffects, constants::NamedTuple)
    fixed_names = get_names(fe)
    fixed_set = Set(fixed_names)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name) in UQ constants.")
    end
    return [n for n in fixed_names if !(n in keys(constants))]
end

function _active_mask_for_free(fe::FixedEffects, free_names::Vector{Symbol})
    θt = get_θ0_transformed(fe)
    params = get_params(fe)
    mask = Bool[]
    for name in free_names
        flag = getfield(params, name).calculate_se
        v = getproperty(θt, name)
        n = v isa Number ? 1 : length(vec(v))
        append!(mask, fill(flag, n))
    end
    return mask
end

# Wald and profile UQ hold blocks with `calculate_se = false` at the estimate, so the other
# SEs and intervals are conditional on them (#532). Marginal SEs would need the full
# Hessian, which is too costly for learned-function blocks.
function _info_conditional_se(fe::FixedEffects, free_names::Vector{Symbol}, backend::AbstractString)
    params = get_params(fe)
    held = [n for n in free_names if !getfield(params, n).calculate_se]
    isempty(held) && return nothing
    @info "compute_uq ($(backend)): $(join(string.(held), ", ")) $(length(held) == 1 ? "has" : "have") calculate_se = false and $(length(held) == 1 ? "is" : "are") held at the estimate, so the standard errors and intervals of the other parameters are conditional on $(length(held) == 1 ? "it" : "them") (not marginal). Set calculate_se = true to include a block in the UQ."
    return nothing
end

function _flat_parent_names(fe::FixedEffects)
    θt = get_θ0_transformed(fe)
    out = Symbol[]
    for name in get_names(fe)
        v = getproperty(θt, name)
        n = v isa Number ? 1 : length(vec(v))
        append!(out, fill(name, n))
    end
    return out
end

function _flat_names_for_free(fe::FixedEffects, free_names::Vector{Symbol})
    parent = _flat_parent_names(fe)
    free_set = Set(free_names)
    flat_all = get_flat_names(fe)
    keep = findall(i -> parent[i] in free_set, eachindex(parent))
    return flat_all[keep]
end

function _flat_transform_kinds_for_free(fe::FixedEffects, free_names::Vector{Symbol})
    θt = get_θ0_transformed(fe)
    spec_map = _spec_map(fe)

    out = _ScaleKind[]
    for name in free_names
        spec = spec_map[name]
        v = getproperty(θt, name)
        if spec.kind == :elementwise
            for j in eachindex(spec.mask)
                push!(out, spec.mask[j])
            end
        else
            n = v isa Number ? 1 : length(vec(v))
            append!(out, fill(spec.kind, n))
        end
    end
    return out
end

@inline function _coords_for_param(value, spec::TransformSpec; natural::Bool)
    if value isa Number
        return Float64[value]
    elseif natural && spec.kind == :lie && spec.lie !== nothing &&
            value isa AbstractMatrix
        # Structured Lie covariance: report per free slot — the eigenvalue for a free
        # eigenvalue slot, the coefficient for a free rotation slot. Count equals the
        # transformed free-parameter count (Wald delta-method stays square). From the
        # matrix this is the canonical chart; UQ uses `_natural_coords_from_free` (#572).
        layout = spec.lie
        p_full = _liepsd_forward_blocks(value, layout.blocks, layout)
        out = Float64[]
        for idx in layout.free_idx
            push!(out, idx <= layout.n ? _lie_eig_inverse(p_full[idx]) : p_full[idx])
        end
        return out
    elseif natural && (
            spec.kind == :expm ||
                (spec.kind == :lie && spec.lie === nothing)
        ) &&
            value isa AbstractMatrix
        n = size(value, 1)
        out = Float64[]
        for j in 1:n
            for i in 1:j
                push!(out, Float64(value[i, j]))
            end
        end
        return out
    elseif natural && (spec.kind == :cholesky || spec.kind in _VECH_KINDS) && value isa AbstractMatrix
        # Lower triangle, column-major -- the `_vech_lower` order the transformed
        # coordinates and `get_flat_names` both use.
        return Float64.(_vech_free(_vech_lower(value), spec))
    elseif natural && spec.kind == :stickbreak && value isa AbstractVector
        # Drop last (determined) probability; return first k-1 components.
        return Float64.(value[1:(end - 1)])
    elseif natural && spec.kind == :stickbreakrows && value isa AbstractMatrix
        # Drop last column from each row; return n*(n-1) components.
        n = size(value, 1)
        out = Float64[]
        for i in 1:n
            for j in 1:(n - 1)
                push!(out, Float64(value[i, j]))
            end
        end
        return out
    elseif natural && spec.kind == :lograterows && value isa AbstractMatrix
        # Return off-diagonal entries in row-major order (same count as transformed).
        n = size(value, 1)
        out = Float64[]
        for i in 1:n
            for j in 1:n
                i == j && continue
                push!(out, Float64(value[i, j]))
            end
        end
        return out
    else
        return Float64.(vec(value))
    end
end

@inline function _as_component_array(θ)
    return θ isa ComponentArray ? θ : ComponentArray(θ)
end

# Rebuild the untransformed ComponentArray from a full free-coordinate vector on the
# transformed scale. Element type comes from the free vector (its Duals); the held
# constant coordinates are overlaid before the inverse transform is applied.
function _theta_u_from_free_t(
        x_free, axs_free, θ_const_t, axs_full, free_names,
        inv_transform
    )
    θt_free = ComponentArray(x_free, axs_free)
    T = eltype(θt_free)
    θt_full = ComponentArray(T.(θ_const_t), axs_full)
    for name in free_names
        setproperty!(θt_full, name, getproperty(θt_free, name))
    end
    return _as_component_array(inv_transform(θt_full))
end

function _coords_on_transformed_layout(
        fe::FixedEffects,
        θ,
        names::Vector{Symbol};
        natural::Bool = false
    )
    spec_map = _spec_map(fe)
    out = Float64[]
    for name in names
        hasproperty(θ, name) || error("Parameter vector is missing $(name).")
        append!(
            out, _coords_for_param(getproperty(θ, name), spec_map[name]; natural = natural)
        )
    end
    return out
end

# Natural coordinates on the transformed layout, for the free transformed vector `x` and
# its natural parameters `θu`. A slot of a structured RealLiePSDMatrix is the eigenvalue
# (`_lie_eig_inverse`) or the identity (rotation) of its own coordinate (#572); recomputing it
# from the matrix through `eigen` orders the eigenvalues and takes the rotation modulo π,
# which is discontinuous.
function _natural_coords_from_free(fe::FixedEffects, θu, x::AbstractVector, names::Vector{Symbol})
    spec_map = _spec_map(fe)
    out = Float64[]
    for name in names
        spec = spec_map[name]
        lay = spec.lie
        if spec.kind === :lie && lay !== nothing
            pos = length(out)
            for (k, idx) in enumerate(lay.free_idx)
                v = Float64(x[pos + k])
                push!(out, idx <= lay.n ? _lie_eig_inverse(v) : v)
            end
        else
            append!(out, _coords_for_param(getproperty(θu, name), spec; natural = true))
        end
    end
    return out
end

# Returns (extended_names_n, extended_est_n, extended_draws_n, extended_intervals_n)
# or nothing if no stickbreak/stickbreakrows parameters are active.
# Appends derived last-probability entries for ProbabilityVector and
# derived last-column entries for DiscreteTransitionMatrix. `active_idx` holds the positions of the
# active coordinates among the free ones: Wald UQ also holds those at a limit of their scale.
function _extend_natural_stickbreak(
        fe::FixedEffects,
        free_names::Vector{Symbol},
        active_names::Vector{Symbol},
        active_kinds::AbstractVector,
        est_n::Vector{Float64},
        draws_n::Union{Nothing, Matrix{Float64}},
        intervals_n::Union{Nothing, UQIntervals};
        active_idx::Vector{Int} = findall(_active_mask_for_free(fe, free_names))
    )
    has_sb = any(k -> k == :stickbreak || k == :stickbreakrows, active_kinds)
    has_sb || return nothing

    spec_map = _spec_map(fe)
    θt = get_θ0_transformed(fe)

    # Build parameter -> contiguous range in active array
    param_active_ranges = Dict{Symbol, UnitRange{Int}}()
    pos = 0
    for name in free_names
        len = length(getproperty(θt, name))
        k = findall(in((pos + 1):(pos + len)), active_idx)
        pos += len
        0 < len == length(k) && (param_active_ranges[name] = first(k):last(k))
    end

    level = intervals_n !== nothing ? intervals_n.level : 0.95
    α = 1.0 - level

    derived_names = Symbol[]
    derived_est = Float64[]
    derived_lower = Float64[]
    derived_upper = Float64[]
    draw_cols = Vector{Float64}[]

    for name in free_names
        haskey(param_active_ranges, name) || continue
        spec = spec_map[name]
        rng = param_active_ranges[name]

        if spec.kind == :stickbreak
            k = spec.size[1]
            push!(derived_names, Symbol(name, "_", k))
            push!(derived_est, 1.0 - sum(est_n[rng]))
            if draws_n !== nothing
                col = 1.0 .- vec(sum(@view(draws_n[:, rng]); dims = 2))
                push!(draw_cols, col)
                push!(derived_lower, quantile(col, α / 2))
                push!(derived_upper, quantile(col, 1 - α / 2))
            end

        elseif spec.kind == :stickbreakrows
            n = spec.size[1]
            base = n * (n - 1)
            for i in 1:n
                row_rng = (rng.start + (i - 1) * (n - 1)):(rng.start + i * (n - 1) - 1)
                push!(derived_names, Symbol(name, "_", base + i))
                push!(derived_est, 1.0 - sum(est_n[row_rng]))
                if draws_n !== nothing
                    col = 1.0 .- vec(sum(@view(draws_n[:, row_rng]); dims = 2))
                    push!(draw_cols, col)
                    push!(derived_lower, quantile(col, α / 2))
                    push!(derived_upper, quantile(col, 1 - α / 2))
                end
            end
        end
    end

    isempty(derived_names) && return nothing

    ext_names = vcat(active_names, derived_names)
    ext_est_n = vcat(est_n, derived_est)

    ext_draws_n = if draws_n !== nothing && !isempty(draw_cols)
        hcat(draws_n, reduce(hcat, draw_cols))
    else
        nothing
    end

    ext_intervals_n = if intervals_n !== nothing
        UQIntervals(
            level,
            vcat(intervals_n.lower, derived_lower),
            vcat(intervals_n.upper, derived_upper)
        )
    else
        nothing
    end

    return (ext_names, ext_est_n, ext_draws_n, ext_intervals_n)
end

function _build_ll_cache_uq(
        dm::DataModel,
        ode_args::Tuple,
        ode_kwargs::NamedTuple,
        serialization::SciMLBase.EnsembleAlgorithm
    )
    # `force_saveat` as in the fits: dense mode would otherwise solve on a full grid.
    if serialization isa SciMLBase.EnsembleThreads
        return build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            nthreads = Threads.maxthreadid(), force_saveat = true
        )
    end
    return build_ll_cache(dm; ode_args = ode_args, ode_kwargs = ode_kwargs, force_saveat = true)
end

# Scale of each coordinate of a covariance matrix: its standard deviation. A variance that is
# not positive has no scale of its own and is judged against the largest one.
function _cov_scale(V::AbstractMatrix)
    vmax = maximum(abs, diag(V); init = 0.0)
    return [sqrt(v > 0 ? v : vmax > 0 ? vmax : 1.0) for v in diag(V)]
end

# Works on the matrix scaled to unit diagonal, like the Hessian checks: in the original units
# the rounding error of the largest variance swamps the small ones (#608). A positive
# definite matrix is returned as it is.
function _project_psd_covariance(
        cov_mat::Matrix{Float64};
        fallbacks::String = "method = :mcmc_refit"
    )
    size(cov_mat, 1) == size(cov_mat, 2) || error("Covariance matrix must be square.")
    V = 0.5 .* (cov_mat .+ cov_mat')
    d = _cov_scale(V)
    eig = eigen(Symmetric(V ./ (d .* d')))
    vals_raw = eig.values
    vals = isposdef(Symmetric(V)) ? vals_raw : max.(vals_raw, 0.0)
    n_clipped = count(vals .!= vals_raw)
    if n_clipped > 0
        V = (eig.vectors * Diagonal(vals) * eig.vectors') .* (d .* d')
        V = 0.5 .* (V .+ V')
    end
    min_raw = isempty(vals_raw) ? 0.0 : minimum(vals_raw)
    min_used = isempty(vals) ? 0.0 : minimum(vals)
    # Clipping shrinks the variance along that direction, so never do it silently (#173),
    # and say so louder when the negative is far beyond roundoff relative to the matrix
    # scale: that is numerical error, not a rounding repair (#306). An indefinite Hessian does
    # not reach this point with negative eigenvalues (`_wald_bread_split`, #602).
    scale = isempty(vals_raw) ? 0.0 : maximum(abs, vals_raw)
    min_rel = scale > 0.0 ? min_raw / scale : 0.0
    if n_clipped > 0
        msg = "Wald covariance was projected to the nearest PSD matrix: $(n_clipped) " *
            "negative eigenvalue(s) clipped to zero (most negative $(min_raw) after scaling to " *
            "unit diagonal, $(abs(min_rel)) of the largest). "
        prefer = "Prefer $(fallbacks) for those parameters."
        if min_rel < -1.0e-8
            @warn msg * "That is far beyond roundoff: the Hessian is (near-)singular, so " *
                "this covariance is dominated by numerical error and its standard errors " *
                "are not usable. " * prefer
        else
            @warn msg * "Standard errors along those directions are shrunk toward zero and " *
                "understate the true uncertainty. " * prefer maxlog = 3
        end
    end
    diag = (;
        vcov_projected = n_clipped > 0,
        vcov_min_eig_raw = min_raw,
        vcov_min_eig_used = min_used,
        vcov_min_eig_rel = min_rel,
        vcov_n_eigs_clipped = n_clipped,
    )
    return V, diag
end

function _sample_gaussian_draws(
        rng::AbstractRNG,
        mean_vec::Vector{Float64},
        cov_mat::Matrix{Float64},
        n_draws::Int
    )
    p = length(mean_vec)
    n_draws >= 1 || error("n_draws must be >= 1.")
    p == 0 && return zeros(Float64, n_draws, 0)
    S = 0.5 .* (cov_mat .+ cov_mat')
    function factor(M)
        eig = eigen(Symmetric(M))
        return eig.vectors * Diagonal(sqrt.(max.(eig.values, 0.0)))
    end
    # Rounding decides the signs of the eigenvectors, and with them the seeded draws. Factoring
    # the rebuilt matrix keeps the draws from before #608.
    eig = eigen(Symmetric(S))
    Sr = eig.vectors * Diagonal(max.(eig.values, 0.0)) * eig.vectors'
    A = factor(0.5 .* (Sr .+ Sr'))
    # This loses small variances to rounding when the units differ widely. Only then factor
    # the matrix scaled to unit diagonal.
    d = _cov_scale(S)
    if any(>(1.0e-8), abs.(A * A' .- S) ./ (d .* d'))
        A = d .* factor(S ./ (d .* d'))
    end
    Z = randn(rng, p, n_draws)
    X = A * Z
    @inbounds for j in 1:p
        X[j, :] .+= mean_vec[j]
    end
    return permutedims(X)
end

# A natural-scale Wald draw need not reach `Inf` to poison the summaries: a finite `1e159`
# squares to `Inf` in the covariance sum, so an `isfinite` test alone still let
# `get_uq_vcov()` return an all-`Inf` matrix (#159). The bound is the largest magnitude
# whose squared deviations still sum over `n_draws` rows without overflowing; `NaN`/`Inf`
# fail the comparison too, so this one predicate subsumes the finiteness test.
function _wald_usable_draw_row(row, n_draws::Int)
    lim = sqrt(floatmax(Float64) / max(n_draws, 1)) / 2
    return all(x -> abs(x) < lim, row)
end

function _cov_from_draws(draws::Matrix{Float64})
    n, p = size(draws)
    p == 0 && return zeros(Float64, 0, 0)
    n >= 2 || return zeros(Float64, p, p)
    μ = vec(mean(draws; dims = 1))
    C = zeros(Float64, p, p)
    for i in 1:n
        row = @view draws[i, :]
        d = row .- μ
        C .+= d * d'
    end
    return C ./ (n - 1)
end

function _intervals_from_draws(draws::Matrix{Float64}, level::Float64)
    n, p = size(draws)
    p == 0 && return UQIntervals(level, Float64[], Float64[])
    n >= 1 || error("Cannot compute intervals from empty draw matrix.")
    α = 1.0 - level
    qlo = α / 2
    qhi = 1.0 - qlo
    lower = Vector{Float64}(undef, p)
    upper = Vector{Float64}(undef, p)
    for j in 1:p
        col = @view draws[:, j]
        lower[j] = quantile(col, qlo)
        upper[j] = quantile(col, qhi)
    end
    return UQIntervals(level, lower, upper)
end

# `hessian_backend = :forwarddiff` for a Laplace/FOCEI objective (Wald, identifiability):
# AD holds the EB modes fixed, so the Hessian misses their θ-dependence.
function _re_forwarddiff_error(method)
    return ArgumentError(
        "hessian_backend = :forwarddiff is not available for $(nameof(typeof(method))): " *
            "automatic differentiation of the Laplace/FOCEI objective holds the empirical " *
            "Bayes modes fixed and misses their dependence on the parameters, so the Hessian " *
            "and the standard errors would be wrong. Use hessian_backend = :auto or " *
            ":fd_gradient (finite differences of the exact marginal gradient, with the modes " *
            "re-solved at every evaluation)."
    )
end

# `grad`: optional analytic gradient of `obj` for the :fd_gradient backend. Needed when AD
# through `obj` is not the total derivative, e.g. a Laplace objective whose inner modes b*
# are re-solved in Float64 (AD at fixed b* misses the implicit db*/dθ term). `hess`: the Hessian
# of the :ad_gradient backend, or `nothing`, and the reason for `nothing`.
function _hessian_from_objective(
        obj::Function,
        x0::Vector{Float64};
        backend::Symbol = :auto,
        fd_abs_step::Real = 1.0e-4,
        fd_rel_step::Real = 1.0e-3,
        fd_max_tries::Int = 8,
        grad = nothing,
        hess = nothing
    )
    backend_use = backend == :auto ? :forwarddiff : backend
    backend_use in (:forwarddiff, :fd_gradient, :ad_gradient) ||
        error("Unsupported Hessian backend $(backend). Use :auto, :forwarddiff, :ad_gradient, or :fd_gradient.")

    if backend_use == :ad_gradient
        H, reason = hess(x0)
        H === nothing || return H, :ad_gradient
        @info "compute_uq: no exact Hessian of the marginal likelihood; using finite differences of its gradient." reason
        backend_use = :fd_gradient
    end

    grad_fun = grad !== nothing ? (x -> Float64.(grad(Float64.(x)))) : x -> begin
            xv = Float64.(x)
            try
                return Float64.(ForwardDiff.gradient(obj, xv))
        catch err
                err isa InterruptException && rethrow()
                # gradient step defaults, not the coarser Hessian ones (#461)
                return _gradient_fd_from_obj(obj, xv; max_tries = fd_max_tries)
        end
        end

    if backend_use == :forwarddiff
        try
            H = ForwardDiff.hessian(obj, x0)
            all(isfinite, H) ||
                error(
                "ForwardDiff Hessian has non-finite entries (e.g. a NaN " *
                    "covariance derivative at repeated eigenvalues)."
            )
            return Matrix{Float64}(0.5 .* (H .+ H')), :forwarddiff
        catch err
            err isa InterruptException && rethrow()
            @warn "ForwardDiff Hessian failed in compute_uq; falling back to finite-difference Hessian from gradients." error = sprint(
                showerror, err
            )
            backend_use = :fd_gradient
        end
    end

    H = _hessian_fd_from_grad(
        grad_fun, x0;
        abs_step = fd_abs_step,
        rel_step = fd_rel_step,
        max_tries = fd_max_tries
    )
    return Matrix{Float64}(0.5 .* (H .+ H')), :fd_gradient
end

function _gradient_from_objective(
        obj::Function,
        x0::Vector{Float64};
        fd_abs_step::Real = 1.0e-6,
        fd_rel_step::Real = 1.0e-6,
        fd_max_tries::Int = 8
    )
    # A value of ±Inf has zero partials, which would pass as a gradient of zero.
    finite(v) = isfinite(v) ? v : throw(DomainError(v))
    g = try
        Float64.(ForwardDiff.gradient(finite ∘ obj, x0))
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    g !== nothing && all(isfinite, g) && return g
    return _gradient_fd_from_obj(
        obj, x0;
        abs_step = fd_abs_step,
        rel_step = fd_rel_step,
        max_tries = fd_max_tries
    )
end

function _uq_mcmc_warmup(res::FitResult)
    diag = get_diagnostics(res)
    conv = hasproperty(diag, :convergence) ? getproperty(diag, :convergence) : NamedTuple()
    return hasproperty(conv, :n_adapt) ? Int(getproperty(conv, :n_adapt)) : 0
end
